from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Literal


DecisionOutcome = Literal["LOW RISK", "HIGH RISK", "VERIFICATION REQUIRED"]


@dataclass
class DecisionPolicyConfig:
    """
    Transparent, documented policy thresholds for context-aware decision control.

    Design goals:
    - Separate fraud risk from prediction confidence and behavioural stability.
    - Escalate ambiguous, uncertain, sparse-history-elevated, or conflicting
      signal transactions to VERIFICATION REQUIRED rather than guessing.
    - Reserve HIGH RISK for confident predictions corroborated by strong risk evidence.
    """

    low_risk_prob_max: float = 0.30
    high_risk_prob_min: float = 0.65
    extreme_risk_prob_min: float = 0.85
    max_uncertainty_for_auto_decision: float = 0.52
    high_anomaly_threshold: float = 0.72
    moderate_anomaly_threshold: float = 0.48
    low_stability_threshold: float = 48.0
    high_stability_threshold: float = 75.0
    high_deviation_threshold: float = 0.58
    new_customer_verify_prob: float = 0.22


@dataclass
class DecisionResult:
    final_decision: DecisionOutcome
    risk_score: float  # Summary 0-100 index for dashboard monitoring (not used directly as decision rule)
    decision_reasons: list[str]
    triggered_rule: str
    signal_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DecisionControlEngine:
    """
    Rule-transparent decision controller combining:
    - Calibrated ML fraud probability
    - Isolation Forest anomaly score
    - Behavioural stability score (0-100 or None)
    - Behavioural deviation score (0-1)
    - Prediction uncertainty score (0-1)
    - History sufficiency flag
    """

    def __init__(self, config: DecisionPolicyConfig | None = None) -> None:
        self.config = config or DecisionPolicyConfig()

    def decide(
        self,
        fraud_probability: float,
        anomaly_score: float,
        behavioural_stability_score: float | None,
        behavioural_deviation_score: float,
        uncertainty_score: float,
        has_sufficient_history: bool,
    ) -> DecisionResult:
        cfg = self.config
        p = float(fraud_probability)
        anom = float(anomaly_score)
        dev = float(behavioural_deviation_score)
        unc = float(uncertainty_score)
        stab = float(behavioural_stability_score) if behavioural_stability_score is not None else None

        # Summary 0-100 risk index for charts/triage (strictly descriptive; decisions follow explicit policy rules below)
        stab_risk = (100.0 - stab) / 100.0 if stab is not None else 0.25
        risk_score = round(
            min(100.0, max(0.0, 100.0 * (0.50 * p + 0.25 * anom + 0.15 * dev + 0.10 * stab_risk))),
            2,
        )

        reasons: list[str] = []
        triggered_rule = ""
        decision: DecisionOutcome

        # Rule 1: Insufficient history guardrail (never treat missing history as proof of fraud)
        if not has_sufficient_history:
            if (
                p >= cfg.extreme_risk_prob_min
                and anom >= cfg.high_anomaly_threshold
                and unc <= cfg.max_uncertainty_for_auto_decision
            ):
                decision = "HIGH RISK"
                triggered_rule = "RULE_1A_NEW_CUSTOMER_EXTREME_MULTI_SIGNAL"
                reasons.append(
                    f"Although customer history is limited, calibrated fraud probability ({p:.1%}) and anomaly score ({anom:.2f}) are both critically high with low uncertainty ({unc:.2f})."
                )
            elif p >= cfg.new_customer_verify_prob or anom >= cfg.high_anomaly_threshold:
                decision = "VERIFICATION REQUIRED"
                triggered_rule = "RULE_1B_INSUFFICIENT_HISTORY_GUARDRAIL"
                reasons.append(
                    f"Insufficient customer behavioural history prevents reliable personal baseline verification; elevated risk/anomaly signals (p={p:.1%}, anomaly={anom:.2f}) require verification rather than auto-blocking."
                )
            else:
                decision = "LOW RISK"
                triggered_rule = "RULE_1C_NEW_CUSTOMER_LOW_SIGNAL"
                reasons.append(
                    f"Customer has limited history, and current transaction signals are low (p={p:.1%}, anomaly={anom:.2f}). Missing history is not penalized as fraud."
                )

        # Rule 2: Uncertainty guardrail
        elif unc > cfg.max_uncertainty_for_auto_decision:
            decision = "VERIFICATION REQUIRED"
            triggered_rule = "RULE_2_HIGH_PREDICTION_UNCERTAINTY"
            reasons.append(
                f"Prediction uncertainty ({unc:.2f}) exceeds automated decision ceiling ({cfg.max_uncertainty_for_auto_decision:.2f}); routing for verification."
            )

        # Rule 3: Grey-zone / ambiguous fraud probability
        elif cfg.low_risk_prob_max <= p < cfg.high_risk_prob_min:
            decision = "VERIFICATION REQUIRED"
            triggered_rule = "RULE_3_AMBIGUOUS_PROBABILITY_BAND"
            reasons.append(
                f"Calibrated fraud probability ({p:.1%}) falls in the uncertain intermediate band [{cfg.low_risk_prob_max:.0%}, {cfg.high_risk_prob_min:.0%})."
            )

        # Rule 4: High ML probability branch — check corroboration vs conflicting behavioural stability
        elif p >= cfg.high_risk_prob_min:
            has_corroboration = (
                anom >= cfg.moderate_anomaly_threshold
                or dev >= 0.42
                or (stab is not None and stab < cfg.low_stability_threshold)
                or p >= cfg.extreme_risk_prob_min
            )
            strongly_stable_and_normal = (
                stab is not None
                and stab >= cfg.high_stability_threshold
                and anom < 0.35
                and dev < 0.30
                and p < cfg.extreme_risk_prob_min
            )
            if strongly_stable_and_normal:
                decision = "VERIFICATION REQUIRED"
                triggered_rule = "RULE_4A_CONFLICTING_STABILITY_AND_ML"
                reasons.append(
                    f"Conflicting signals: ML probability is high ({p:.1%}), yet customer behaviour is highly stable (stability={stab:.1f}/100) with low anomaly ({anom:.2f}) and low deviation ({dev:.2f})."
                )
            elif has_corroboration:
                decision = "HIGH RISK"
                triggered_rule = "RULE_4B_CONFIDENT_CORROBORATED_HIGH_RISK"
                reasons.append(
                    f"High calibrated fraud probability ({p:.1%}) with acceptable uncertainty ({unc:.2f}) is corroborated by anomaly/behavioural indicators (anomaly={anom:.2f}, deviation={dev:.2f})."
                )
            else:
                decision = "VERIFICATION REQUIRED"
                triggered_rule = "RULE_4C_UNCORROBORATED_HIGH_PROB"
                reasons.append(
                    f"Elevated ML probability ({p:.1%}) lacks strong anomaly or behavioural corroboration; escalated for verification."
                )

        # Rule 5: Low ML probability branch — check for severe anomaly or behavioural shock
        else:
            severe_anomaly = anom >= cfg.high_anomaly_threshold
            behavioural_shock = (
                stab is not None
                and stab < cfg.low_stability_threshold
                and dev >= cfg.high_deviation_threshold
            )
            if severe_anomaly or behavioural_shock:
                decision = "VERIFICATION REQUIRED"
                triggered_rule = "RULE_5A_BEHAVIOURAL_OR_ANOMALY_OVERRIDE"
                if severe_anomaly:
                    reasons.append(
                        f"Supervised probability is low ({p:.1%}), but Isolation Forest detected a severe structural anomaly ({anom:.2f} >= {cfg.high_anomaly_threshold:.2f})."
                    )
                if behavioural_shock:
                    reasons.append(
                        f"Significant behavioural shift detected (stability={stab:.1f}/100, deviation={dev:.2f}); verifying whether shift is legitimate."
                    )
            else:
                decision = "LOW RISK"
                triggered_rule = "RULE_5B_CONFIDENT_LOW_RISK"
                reasons.append(
                    f"Low fraud probability ({p:.1%}), low uncertainty ({unc:.2f}), and no severe anomaly ({anom:.2f}) or behavioural shock."
                )

        return DecisionResult(
            final_decision=decision,
            risk_score=risk_score,
            decision_reasons=reasons,
            triggered_rule=triggered_rule,
            signal_summary={
                "fraud_probability": round(p, 4),
                "anomaly_score": round(anom, 4),
                "behavioural_stability_score": round(stab, 2) if stab is not None else None,
                "behavioural_deviation_score": round(dev, 4),
                "uncertainty_score": round(unc, 4),
                "has_sufficient_history": has_sufficient_history,
            },
        )
