from datetime import datetime, timedelta, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.behaviour.profiler import CustomerBehaviourProfiler, HistoricalTxRecord
from app.behaviour.stability import BehaviouralStabilityAnalyzer, StabilityConfig
from app.decision.engine import DecisionControlEngine
from app.ml.uncertainty import UncertaintyEstimator


def _make_history(count: int = 12, base_amount: float = 1000.0, hour: int = 14):
    base_dt = datetime(2026, 11, 1, hour, 0, 0, tzinfo=timezone.utc)
    records = []
    for i in range(count):
        records.append(
            HistoricalTxRecord(
                transaction_uid=f"H_{i}",
                amount=base_amount + (i % 3) * 50.0,
                timestamp=base_dt + timedelta(days=i),
                receiver_id=f"RCV_{i % 3}",
                transaction_type="P2P",
                device_id="DEV_1",
                location="Bengaluru",
            )
        )
    return records


def test_insufficient_history_treated_neutrally():
    profiler = CustomerBehaviourProfiler(min_sufficient_history=5)
    stability_analyzer = BehaviouralStabilityAnalyzer()

    # 0 prior transactions
    ctx_empty = profiler.build_context(
        customer_id="NEW_01",
        prior_transactions=[],
        candidate_amount=1500.0,
        candidate_timestamp=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        candidate_receiver_id="RCV_NEW",
    )
    assert ctx_empty.has_sufficient_history is False
    assert ctx_empty.history_status == "INSUFFICIENT"
    assert ctx_empty.behavioural_deviation_score == 0.0

    stab_empty = stability_analyzer.evaluate(ctx_empty)
    assert stab_empty.has_sufficient_history is False
    assert stab_empty.stability_score is None
    assert stab_empty.stability_band == "INSUFFICIENT_HISTORY"

    # 3 prior transactions (< 5)
    partial_hist = _make_history(count=3)
    ctx_partial = profiler.build_context(
        customer_id="NEW_02",
        prior_transactions=partial_hist,
        candidate_amount=1100.0,
        candidate_timestamp=datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc),
        candidate_receiver_id="RCV_0",
    )
    assert ctx_partial.has_sufficient_history is False
    assert ctx_partial.history_status == "PARTIAL"
    assert stability_analyzer.evaluate(ctx_partial).stability_score is None


def test_no_temporal_leakage_in_profiler():
    profiler = CustomerBehaviourProfiler()
    hist = _make_history(count=10, base_amount=1000.0)
    # Add a future high-amount record that MUST be ignored for an earlier candidate
    future_record = HistoricalTxRecord(
        transaction_uid="FUTURE_TX",
        amount=999999.0,
        timestamp=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
        receiver_id="RCV_FUTURE",
    )
    ctx = profiler.build_context(
        customer_id="CUST_A",
        prior_transactions=hist + [future_record],
        candidate_amount=1050.0,
        candidate_timestamp=datetime(2026, 11, 15, 14, 0, tzinfo=timezone.utc),
        candidate_receiver_id="RCV_FUTURE",
    )
    assert ctx.history_count == 10
    assert ctx.features["is_new_receiver"] == 1.0
    assert ctx.long_window.max_amount < 2000.0


def test_stability_score_distinguishes_stable_vs_shifted():
    profiler = CustomerBehaviourProfiler()
    analyzer = BehaviouralStabilityAnalyzer(StabilityConfig())

    stable_hist = _make_history(count=15, base_amount=1000.0, hour=14)
    ctx_stable = profiler.build_context(
        customer_id="STABLE_CUST",
        prior_transactions=stable_hist,
        candidate_amount=1020.0,
        candidate_timestamp=datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc),
        candidate_receiver_id="RCV_0",
    )
    stab_stable = analyzer.evaluate(ctx_stable)
    assert stab_stable.has_sufficient_history is True
    assert stab_stable.stability_score is not None
    assert stab_stable.stability_score >= 75.0
    assert stab_stable.stability_band == "STABLE"

    # Shift last 5 transactions sharply in amount, hour, frequency, and receivers
    shifted_hist = _make_history(count=10, base_amount=800.0, hour=14)
    base_dt = datetime(2026, 11, 15, 2, 0, 0, tzinfo=timezone.utc)
    for k in range(5):
        shifted_hist.append(
            HistoricalTxRecord(
                transaction_uid=f"SHIFT_{k}",
                amount=12000.0,
                timestamp=base_dt + timedelta(hours=k * 2),
                receiver_id=f"NEW_RCV_{k}",
                device_id="DEV_2",
            )
        )
    ctx_shifted = profiler.build_context(
        customer_id="SHIFT_CUST",
        prior_transactions=shifted_hist,
        candidate_amount=12500.0,
        candidate_timestamp=datetime(2026, 11, 16, 2, 0, 0, tzinfo=timezone.utc),
        candidate_receiver_id="NEW_RCV_X",
    )
    stab_shifted = analyzer.evaluate(ctx_shifted)
    assert stab_shifted.stability_score is not None
    assert stab_shifted.stability_score < stab_stable.stability_score
    assert stab_shifted.stability_score < 55.0


def test_uncertainty_estimator_signals():
    est = UncertaintyEstimator()
    # Confident agreement near 0
    u_low = est.estimate(
        calibrated_probability=0.05,
        per_model_probabilities={"lr": 0.06, "rf": 0.05, "xgb": 0.04},
        anomaly_score=0.10,
        history_count=20,
    )
    assert u_low.uncertainty_level == "LOW"
    assert u_low.confidence_score > 0.70

    # High disagreement + boundary proximity + sparse history
    u_high = est.estimate(
        calibrated_probability=0.49,
        per_model_probabilities={"lr": 0.15, "rf": 0.82, "xgb": 0.50},
        anomaly_score=0.75,
        history_count=1,
    )
    assert u_high.uncertainty_level == "HIGH"
    assert u_high.confidence_score < u_low.confidence_score
    assert len(u_high.uncertainty_reasons) >= 2


def test_decision_control_engine_rules():
    engine = DecisionControlEngine()

    # 1. Confident low risk
    d_low = engine.decide(
        fraud_probability=0.08,
        anomaly_score=0.15,
        behavioural_stability_score=86.0,
        behavioural_deviation_score=0.10,
        uncertainty_score=0.15,
        has_sufficient_history=True,
    )
    assert d_low.final_decision == "LOW RISK"

    # 2. Confident corroborated high risk
    d_high = engine.decide(
        fraud_probability=0.91,
        anomaly_score=0.84,
        behavioural_stability_score=38.0,
        behavioural_deviation_score=0.78,
        uncertainty_score=0.18,
        has_sufficient_history=True,
    )
    assert d_high.final_decision == "HIGH RISK"

    # 3. Insufficient history with moderate risk -> VERIFICATION REQUIRED (never auto-blocked solely for no history)
    d_new = engine.decide(
        fraud_probability=0.35,
        anomaly_score=0.45,
        behavioural_stability_score=None,
        behavioural_deviation_score=0.0,
        uncertainty_score=0.48,
        has_sufficient_history=False,
    )
    assert d_new.final_decision == "VERIFICATION REQUIRED"

    # 4. Low ML prob + severe anomaly/behavioural shock -> VERIFICATION REQUIRED
    d_shock = engine.decide(
        fraud_probability=0.15,
        anomaly_score=0.85,
        behavioural_stability_score=35.0,
        behavioural_deviation_score=0.75,
        uncertainty_score=0.25,
        has_sufficient_history=True,
    )
    assert d_shock.final_decision == "VERIFICATION REQUIRED"


def test_five_behavioural_audit_scenarios():
    """
    Tests all 5 audit scenarios:
    1. Stable behaviour
    2. Sudden increase in amount
    3. Unusual transaction frequency
    4. New receiver
    5. Insufficient history
    """
    profiler = CustomerBehaviourProfiler(min_sufficient_history=5)
    analyzer = BehaviouralStabilityAnalyzer()

    # 1. Stable behaviour
    hist = _make_history(count=15, base_amount=1000.0, hour=14)
    ctx1 = profiler.build_context(
        customer_id="AUDIT_C1",
        prior_transactions=hist,
        candidate_amount=1050.0,
        candidate_timestamp=datetime(2026, 11, 17, 14, 15, tzinfo=timezone.utc),
        candidate_receiver_id="RCV_1",
        candidate_device_id="DEV_1",
        candidate_location="Bengaluru",
    )
    s1 = analyzer.evaluate(ctx1)
    assert s1.stability_score is not None and s1.stability_score >= 75.0
    assert ctx1.features["frequency_deviation"] <= 0.1
    assert ctx1.behavioural_deviation_score < 0.2

    # 2. Sudden increase in transaction amount (10x baseline)
    ctx2 = profiler.build_context(
        customer_id="AUDIT_C1",
        prior_transactions=hist,
        candidate_amount=10500.0,
        candidate_timestamp=datetime(2026, 11, 17, 14, 15, tzinfo=timezone.utc),
        candidate_receiver_id="RCV_1",
        candidate_device_id="DEV_1",
        candidate_location="Bengaluru",
    )
    assert ctx2.features["amount_ratio_to_hist_avg"] >= 9.0
    assert ctx2.features["amount_deviation_z"] >= 5.0
    assert ctx2.behavioural_deviation_score > ctx1.behavioural_deviation_score

    # 3. Unusual transaction frequency (5 rapid txs within 2h before candidate)
    burst_hist = list(hist)
    burst_start = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
    for k in range(5):
        burst_hist.append(
            HistoricalTxRecord(
                transaction_uid=f"BURST_{k}",
                amount=1000.0,
                timestamp=burst_start + timedelta(minutes=20 * k),
                receiver_id="RCV_0",
                device_id="DEV_1",
                location="Bengaluru",
            )
        )
    ctx3 = profiler.build_context(
        customer_id="AUDIT_C1",
        prior_transactions=burst_hist,
        candidate_amount=1000.0,
        candidate_timestamp=burst_start + timedelta(minutes=110),
        candidate_receiver_id="RCV_0",
    )
    s3 = analyzer.evaluate(ctx3)
    assert ctx3.features["frequency_deviation"] >= 3.0
    assert s3.component_instabilities["frequency_shift"] >= 0.7

    # 4. New receiver
    ctx4 = profiler.build_context(
        customer_id="AUDIT_C1",
        prior_transactions=hist,
        candidate_amount=1050.0,
        candidate_timestamp=datetime(2026, 11, 17, 14, 15, tzinfo=timezone.utc),
        candidate_receiver_id="BRAND_NEW_RCV_777",
    )
    assert ctx4.features["is_new_receiver"] == 1.0
    assert ctx4.behavioural_deviation_score > ctx1.behavioural_deviation_score

    # 5. Insufficient history
    ctx5 = profiler.build_context(
        customer_id="AUDIT_NEW",
        prior_transactions=hist[:2],
        candidate_amount=3000.0,
        candidate_timestamp=datetime(2026, 11, 17, 14, 15, tzinfo=timezone.utc),
        candidate_receiver_id="BRAND_NEW_RCV_777",
    )
    s5 = analyzer.evaluate(ctx5)
    assert ctx5.has_sufficient_history is False
    assert s5.stability_score is None

