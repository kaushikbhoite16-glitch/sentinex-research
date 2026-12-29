from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any
import uuid
from sqlalchemy.orm import Session

from app.behaviour.profiler import CustomerBehaviourProfiler, HistoricalTxRecord
from app.behaviour.stability import BehaviouralStabilityAnalyzer
from app.config import settings
from app.decision.engine import DecisionControlEngine
from app.feedback.service import recompute_trusted_profile
from app.ml.pipelines import build_combined_feature_vector, extract_single_tx_base_features
from app.ml.predictor import FraudModelPredictor
from app.ml.uncertainty import UncertaintyEstimator
from app.models.entities import (
    AuditLog,
    Customer,
    FraudAlert,
    Prediction,
    Transaction,
)


class FraudEvaluationService:
    """Orchestrates end-to-end behavioural profiling, stability, ML scoring, uncertainty, and decision control."""

    def __init__(self, predictor: FraudModelPredictor) -> None:
        self.predictor = predictor
        self.profiler = CustomerBehaviourProfiler(
            recent_count=settings.recent_window_count,
            medium_count=settings.medium_window_count,
            long_count=settings.long_window_count,
            min_sufficient_history=settings.min_history_for_profile,
        )
        self.stability_analyzer = BehaviouralStabilityAnalyzer()
        self.uncertainty_estimator = UncertaintyEstimator()
        self.decision_engine = DecisionControlEngine()

    def _load_prior_trusted_records(
        self,
        db: Session,
        customer_id: str,
        before_ts: datetime,
    ) -> list[HistoricalTxRecord]:
        txs = (
            db.query(Transaction)
            .filter(
                Transaction.customer_id == customer_id,
                Transaction.is_trusted_history.is_(True),
                Transaction.timestamp < before_ts,
            )
            .order_by(Transaction.timestamp.asc())
            .all()
        )
        return [
            HistoricalTxRecord(
                transaction_uid=tx.transaction_uid,
                amount=float(tx.amount),
                timestamp=tx.timestamp,
                receiver_id=tx.receiver_id,
                transaction_type=tx.transaction_type,
                device_id=tx.device_id,
                location=tx.location,
            )
            for tx in txs
        ]

    def evaluate_dry_run(
        self,
        db: Session,
        customer_id: str,
        receiver_id: str,
        amount: float,
        transaction_type: str,
        timestamp: datetime,
        device_id: str | None = None,
        location: str | None = None,
        include_explanations: bool = True,
    ) -> dict[str, Any]:
        ts = (
            timestamp.astimezone(timezone.utc)
            if timestamp.tzinfo
            else timestamp.replace(tzinfo=timezone.utc)
        )
        t0 = time.perf_counter()

        prior = self._load_prior_trusted_records(db, customer_id, ts)
        context = self.profiler.build_context(
            customer_id=customer_id,
            prior_transactions=prior,
            candidate_amount=amount,
            candidate_timestamp=ts,
            candidate_receiver_id=receiver_id,
            candidate_device_id=device_id,
            candidate_location=location,
        )
        stability = self.stability_analyzer.evaluate(context)
        base_feats = extract_single_tx_base_features(amount, ts, transaction_type)
        full_feats = build_combined_feature_vector(
            base_feats=base_feats,
            beh_feats=context.features,
            behavioural_deviation_score=context.behavioural_deviation_score,
            stability_score=stability.stability_score,
        )

        ml_out = self.predictor.predict(full_feats, include_explanations=include_explanations)
        uncertainty = self.uncertainty_estimator.estimate(
            calibrated_probability=ml_out["fraud_probability"],
            per_model_probabilities=ml_out["per_model_probabilities"],
            anomaly_score=ml_out["anomaly_score"],
            history_count=context.history_count,
            min_sufficient_history=settings.min_history_for_profile,
        )
        decision = self.decision_engine.decide(
            fraud_probability=ml_out["fraud_probability"],
            anomaly_score=ml_out["anomaly_score"],
            behavioural_stability_score=stability.stability_score,
            behavioural_deviation_score=context.behavioural_deviation_score,
            uncertainty_score=uncertainty.uncertainty_score,
            has_sufficient_history=context.has_sufficient_history,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        combined_reasons = list(decision.decision_reasons)
        for dr in context.deviation_reasons:
            if dr not in combined_reasons:
                combined_reasons.append(dr)

        return {
            "model_version": ml_out["model_version"],
            "fraud_probability": ml_out["fraud_probability"],
            "uncalibrated_probability": ml_out["uncalibrated_probability"],
            "anomaly_score": ml_out["anomaly_score"],
            "behavioural_stability_score": stability.stability_score,
            "behavioural_deviation_score": context.behavioural_deviation_score,
            "uncertainty_score": uncertainty.uncertainty_score,
            "confidence_score": uncertainty.confidence_score,
            "uncertainty_level": uncertainty.uncertainty_level,
            "model_agreement": uncertainty.model_agreement,
            "has_sufficient_history": context.has_sufficient_history,
            "history_count": context.history_count,
            "final_decision": decision.final_decision,
            "risk_score": decision.risk_score,
            "latency_ms": latency_ms,
            "model_breakdown": ml_out["per_model_probabilities"],
            "behavioural_features": context.features,
            "stability_breakdown": stability.to_dict(),
            "uncertainty_reasons": uncertainty.uncertainty_reasons,
            "decision_reasons": combined_reasons,
            "triggered_rule": decision.triggered_rule,
            "feature_explanations": ml_out["feature_explanations"],
        }

    def process_and_persist_transaction(
        self,
        db: Session,
        customer_id: str,
        receiver_id: str,
        amount: float,
        transaction_type: str,
        timestamp: datetime,
        device_id: str | None = None,
        location: str | None = None,
        channel: str = "UPI",
    ) -> Transaction:
        ts = (
            timestamp.astimezone(timezone.utc)
            if timestamp.tzinfo
            else timestamp.replace(tzinfo=timezone.utc)
        )

        customer = db.query(Customer).filter(Customer.customer_id == customer_id).first()
        if customer is None:
            customer = Customer(
                customer_id=customer_id,
                display_name=f"Customer {customer_id}",
                segment="retail_upi",
                home_location=location,
                primary_device_id=device_id,
            )
            db.add(customer)
            db.flush()

        evaluation = self.evaluate_dry_run(
            db=db,
            customer_id=customer_id,
            receiver_id=receiver_id,
            amount=amount,
            transaction_type=transaction_type,
            timestamp=ts,
            device_id=device_id,
            location=location,
        )

        tx_uid = f"TX_{uuid.uuid4().hex[:10].upper()}"
        tx = Transaction(
            transaction_uid=tx_uid,
            customer_id=customer_id,
            receiver_id=receiver_id,
            amount=float(amount),
            transaction_type=transaction_type.upper(),
            timestamp=ts,
            device_id=device_id,
            location=location,
            channel=channel,
            is_simulated=True,
            verification_status="PENDING",
            # Crucial research invariant: new/predicted transactions NEVER become trusted history until verified!
            is_trusted_history=False,
        )
        db.add(tx)
        db.flush()

        pred = Prediction(
            transaction_id=tx.id,
            model_version=evaluation["model_version"],
            fraud_probability=evaluation["fraud_probability"],
            uncalibrated_probability=evaluation["uncalibrated_probability"],
            anomaly_score=evaluation["anomaly_score"],
            behavioural_stability_score=evaluation["behavioural_stability_score"],
            behavioural_deviation_score=evaluation["behavioural_deviation_score"],
            uncertainty_score=evaluation["uncertainty_score"],
            confidence_score=evaluation["confidence_score"],
            uncertainty_level=evaluation["uncertainty_level"],
            model_agreement=evaluation["model_agreement"],
            has_sufficient_history=evaluation["has_sufficient_history"],
            history_count=evaluation["history_count"],
            final_decision=evaluation["final_decision"],
            risk_score=evaluation["risk_score"],
            latency_ms=evaluation["latency_ms"],
            model_breakdown=evaluation["model_breakdown"],
            behavioural_features=evaluation["behavioural_features"],
            stability_breakdown=evaluation["stability_breakdown"],
            uncertainty_reasons=evaluation["uncertainty_reasons"],
            decision_reasons=evaluation["decision_reasons"],
            feature_explanations=evaluation["feature_explanations"],
        )
        db.add(pred)

        if evaluation["final_decision"] in ("HIGH RISK", "VERIFICATION REQUIRED"):
            alert = FraudAlert(
                transaction_id=tx.id,
                customer_id=customer_id,
                severity="HIGH" if evaluation["final_decision"] == "HIGH RISK" else "MEDIUM",
                decision_type=evaluation["final_decision"],
                status="OPEN",
                summary_reason=evaluation["decision_reasons"][0],
            )
            db.add(alert)

        # Ensure customer has an initialized BehaviouralProfile row even if new
        recompute_trusted_profile(db, customer_id, source="TRANSACTION_EVALUATED_NO_PROFILE_MUTATION")

        db.add(
            AuditLog(
                event_type="TRANSACTION_EVALUATED",
                entity_type="transaction",
                entity_id=tx_uid,
                actor="decision_engine",
                source="live_api",
                details={
                    "customer_id": customer_id,
                    "amount": float(amount),
                    "final_decision": evaluation["final_decision"],
                    "fraud_probability": evaluation["fraud_probability"],
                    "uncertainty_score": evaluation["uncertainty_score"],
                    "triggered_rule": evaluation["triggered_rule"],
                },
            )
        )
        db.commit()
        db.refresh(tx)
        return tx
