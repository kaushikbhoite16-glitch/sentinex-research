from __future__ import annotations

from collections import Counter, defaultdict
import json
from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import desc, or_
from sqlalchemy.orm import Session, joinedload

from app.behaviour.profiler import CustomerBehaviourProfiler, HistoricalTxRecord
from app.behaviour.stability import BehaviouralStabilityAnalyzer
from app.config import settings
from app.database.session import check_db_health, get_db
from app.feedback.service import apply_verified_feedback, recompute_trusted_profile
from app.ml.predictor import FraudModelPredictor
from app.models.entities import (
    AuditLog,
    BehaviouralProfile,
    Customer,
    FraudAlert,
    ModelVersion,
    Prediction,
    Transaction,
)
from app.schemas.api import (
    FeedbackRequest,
    LoginRequest,
    RetrainRequest,
    TransactionCreateRequest,
)
from app.services.bootstrap_service import (
    EXPERIMENT_SUMMARY_PATH,
    retrain_controlled_model,
    rollback_model_version,
)
from app.config import settings
from app.services.pipeline_service import FraudEvaluationService
from app.utils.security import (
    AuthenticatedUser,
    authenticate_credentials,
    create_access_token,
    get_current_user,
    require_roles,
)


router = APIRouter(prefix="/api", tags=["fraud-detection"])


def _get_service(request: Request) -> FraudEvaluationService:
    predictor: FraudModelPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Fraud prediction model is not loaded")
    return FraudEvaluationService(predictor=predictor)


def _serialize_transaction(tx: Transaction) -> dict[str, Any]:
    pred = tx.prediction
    return {
        "id": tx.id,
        "transaction_uid": tx.transaction_uid,
        "customer_id": tx.customer_id,
        "receiver_id": tx.receiver_id,
        "amount": tx.amount,
        "transaction_type": tx.transaction_type,
        "timestamp": tx.timestamp.isoformat(),
        "device_id": tx.device_id,
        "location": tx.location,
        "channel": tx.channel,
        "is_simulated": tx.is_simulated,
        "verification_status": tx.verification_status,
        "is_trusted_history": tx.is_trusted_history,
        "prediction": (
            {
                "model_version": pred.model_version,
                "fraud_probability": pred.fraud_probability,
                "uncalibrated_probability": pred.uncalibrated_probability,
                "anomaly_score": pred.anomaly_score,
                "behavioural_stability_score": pred.behavioural_stability_score,
                "behavioural_deviation_score": pred.behavioural_deviation_score,
                "uncertainty_score": pred.uncertainty_score,
                "confidence_score": pred.confidence_score,
                "uncertainty_level": pred.uncertainty_level,
                "model_agreement": pred.model_agreement,
                "has_sufficient_history": pred.has_sufficient_history,
                "history_count": pred.history_count,
                "final_decision": pred.final_decision,
                "risk_score": pred.risk_score,
                "latency_ms": pred.latency_ms,
                "model_breakdown": pred.model_breakdown,
                "behavioural_features": pred.behavioural_features,
                "stability_breakdown": pred.stability_breakdown,
                "uncertainty_reasons": pred.uncertainty_reasons,
                "decision_reasons": pred.decision_reasons,
                "feature_explanations": pred.feature_explanations,
            }
            if pred
            else None
        ),
    }


@router.get("/health")
def health_check(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    db_info = check_db_health(db)
    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    return {
        "status": "ok",
        "environment": settings.environment,
        "database": db_info,
        "model_loaded": hasattr(request.app.state, "predictor"),
        "active_model_version": active_mv.version_tag if active_mv else None,
        "primary_classifier": active_mv.primary_model_name if active_mv else None,
        "total_transactions": db.query(Transaction).count(),
        "simulation_disclaimer": "Research simulation environment only; no real financial transfers are authorized.",
    }


@router.post("/auth/login")
def login(payload: LoginRequest) -> dict[str, Any]:
    user = authenticate_credentials(payload.username, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = create_access_token(user)
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": user.username,
        "role": user.role,
        "expires_in": settings.token_ttl_seconds,
    }


@router.get("/auth/me")
def auth_me(current_user: AuthenticatedUser = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "authenticated": True,
        "username": current_user.username,
        "role": current_user.role,
    }


@router.post("/transactions")
def create_and_evaluate_transaction(
    payload: TransactionCreateRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    service = _get_service(request)
    tx = service.process_and_persist_transaction(
        db=db,
        customer_id=payload.customer_id,
        receiver_id=payload.receiver_id,
        amount=payload.amount,
        transaction_type=payload.transaction_type,
        timestamp=payload.timestamp,
        device_id=payload.device_id,
        location=payload.location,
        channel=payload.channel,
    )
    tx_full = (
        db.query(Transaction)
        .options(joinedload(Transaction.prediction))
        .filter(Transaction.id == tx.id)
        .first()
    )
    return _serialize_transaction(tx_full)


@router.post("/predict")
def predict_dry_run(
    payload: TransactionCreateRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    service = _get_service(request)
    result = service.evaluate_dry_run(
        db=db,
        customer_id=payload.customer_id,
        receiver_id=payload.receiver_id,
        amount=payload.amount,
        transaction_type=payload.transaction_type,
        timestamp=payload.timestamp,
        device_id=payload.device_id,
        location=payload.location,
    )
    return {
        "customer_id": payload.customer_id,
        "receiver_id": payload.receiver_id,
        "amount": payload.amount,
        "transaction_type": payload.transaction_type,
        "timestamp": payload.timestamp.isoformat(),
        "dry_run": True,
        "prediction": result,
    }


@router.get("/transactions")
def list_transactions(
    search: str | None = Query(default=None),
    decision: str | None = Query(default=None),
    verification_status: str | None = Query(default=None),
    customer_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = db.query(Transaction).join(Prediction, Transaction.id == Prediction.transaction_id)

    if search:
        like = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Transaction.transaction_uid.ilike(like),
                Transaction.customer_id.ilike(like),
                Transaction.receiver_id.ilike(like),
                Transaction.location.ilike(like),
            )
        )
    if decision and decision != "ALL":
        query = query.filter(Prediction.final_decision == decision)
    if verification_status and verification_status != "ALL":
        query = query.filter(Transaction.verification_status == verification_status)
    if customer_id:
        query = query.filter(Transaction.customer_id == customer_id)

    total = query.count()
    items = (
        query.options(joinedload(Transaction.prediction))
        .order_by(desc(Transaction.timestamp))
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "total": total,
        "items": [_serialize_transaction(t) for t in items],
    }


@router.get("/transactions/{tx_uid}")
def get_transaction_detail(tx_uid: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    tx = (
        db.query(Transaction)
        .options(
            joinedload(Transaction.prediction),
            joinedload(Transaction.alert),
            joinedload(Transaction.verified_outcome),
        )
        .filter(Transaction.transaction_uid == tx_uid)
        .first()
    )
    if tx is None:
        raise HTTPException(status_code=404, detail=f"Transaction '{tx_uid}' not found")
    data = _serialize_transaction(tx)
    data["alert"] = (
        {
            "id": tx.alert.id,
            "severity": tx.alert.severity,
            "status": tx.alert.status,
            "summary_reason": tx.alert.summary_reason,
            "created_at": tx.alert.created_at.isoformat(),
        }
        if tx.alert
        else None
    )
    data["verified_outcome"] = (
        {
            "outcome": tx.verified_outcome.outcome,
            "reviewer": tx.verified_outcome.reviewer,
            "notes": tx.verified_outcome.notes,
            "profile_updated": tx.verified_outcome.profile_updated,
            "verified_at": tx.verified_outcome.verified_at.isoformat(),
        }
        if tx.verified_outcome
        else None
    )
    return data


@router.get("/dashboard/summary")
def get_dashboard_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    preds = db.query(Prediction).all()
    total = len(preds)
    high_risk = sum(1 for p in preds if p.final_decision == "HIGH RISK")
    low_risk = sum(1 for p in preds if p.final_decision == "LOW RISK")
    verify_req = sum(1 for p in preds if p.final_decision == "VERIFICATION REQUIRED")

    avg_risk = round(sum(p.risk_score for p in preds) / total, 2) if total else 0.0
    fraud_detection_pct = round((high_risk / total) * 100.0, 2) if total else 0.0
    open_alerts = db.query(FraudAlert).filter(FraudAlert.status == "OPEN").count()

    recent_alerts_rows = (
        db.query(FraudAlert)
        .join(Transaction, FraudAlert.transaction_id == Transaction.id)
        .join(Prediction, Transaction.id == Prediction.transaction_id)
        .options(joinedload(FraudAlert.transaction).joinedload(Transaction.prediction))
        .order_by(desc(Transaction.timestamp))
        .limit(6)
        .all()
    )
    recent_alerts = [
        {
            "alert_id": a.id,
            "transaction_uid": a.transaction.transaction_uid,
            "customer_id": a.customer_id,
            "amount": a.transaction.amount,
            "decision_type": a.decision_type,
            "severity": a.severity,
            "status": a.status,
            "fraud_probability": a.transaction.prediction.fraud_probability if a.transaction.prediction else 0.0,
            "uncertainty_score": a.transaction.prediction.uncertainty_score if a.transaction.prediction else 0.0,
            "summary_reason": a.summary_reason,
            "timestamp": a.transaction.timestamp.isoformat(),
        }
        for a in recent_alerts_rows
    ]

    return {
        "total_transactions": total,
        "high_risk_count": high_risk,
        "low_risk_count": low_risk,
        "verification_required_count": verify_req,
        "fraud_detection_percentage": fraud_detection_pct,
        "average_risk_score": avg_risk,
        "open_alerts_count": open_alerts,
        "recent_alerts": recent_alerts,
    }


@router.get("/dashboard/analytics")
def get_dashboard_analytics(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    txs = (
        db.query(Transaction)
        .options(joinedload(Transaction.prediction))
        .order_by(Transaction.timestamp.asc())
        .all()
    )

    daily_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"low_risk": 0, "high_risk": 0, "verification_required": 0, "avg_risk_sum": 0.0, "count": 0}
    )
    decision_counts = Counter()
    pattern_counts = Counter()
    anomaly_bins = [0, 0, 0, 0, 0]  # 0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1.0
    deviation_samples = []

    for tx in txs:
        p = tx.prediction
        if p is None:
            continue
        day_key = tx.timestamp.strftime("%Y-%m-%d")
        b = daily_buckets[day_key]
        b["count"] += 1
        b["avg_risk_sum"] += p.risk_score
        decision_counts[p.final_decision] += 1

        if p.final_decision == "LOW RISK":
            b["low_risk"] += 1
        elif p.final_decision == "HIGH RISK":
            b["high_risk"] += 1
        else:
            b["verification_required"] += 1

        bin_idx = min(4, int(p.anomaly_score * 5))
        anomaly_bins[bin_idx] += 1

        bf = p.behavioural_features or {}
        if bf.get("is_new_receiver", 0) > 0.5:
            pattern_counts["Unseen Receiver"] += 1
        if bf.get("amount_ratio_to_hist_avg", 1.0) >= 2.5:
            pattern_counts["High Spend Ratio (>=2.5x)"] += 1
        if bf.get("time_of_day_deviation", 0) >= 0.42:
            pattern_counts["Unusual Time of Day"] += 1
        if bf.get("is_new_device", 0) > 0.5:
            pattern_counts["New Device"] += 1
        if bf.get("is_new_location", 0) > 0.5:
            pattern_counts["New Location"] += 1
        if p.uncertainty_level == "HIGH":
            pattern_counts["High Prediction Uncertainty"] += 1

        if p.final_decision != "LOW RISK":
            deviation_samples.append(
                {
                    "transaction_uid": tx.transaction_uid,
                    "customer_id": tx.customer_id,
                    "amount": tx.amount,
                    "final_decision": p.final_decision,
                    "fraud_probability": p.fraud_probability,
                    "anomaly_score": p.anomaly_score,
                    "behavioural_deviation_score": p.behavioural_deviation_score,
                    "stability_score": p.behavioural_stability_score,
                    "uncertainty_score": p.uncertainty_score,
                }
            )

    trends = [
        {
            "date": day,
            "low_risk": vals["low_risk"],
            "high_risk": vals["high_risk"],
            "verification_required": vals["verification_required"],
            "avg_risk_score": round(vals["avg_risk_sum"] / max(vals["count"], 1), 2),
        }
        for day, vals in sorted(daily_buckets.items())[-20:]
    ]

    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    global_importance = (
        active_mv.metrics.get("global_feature_importance", [])
        if active_mv and active_mv.metrics
        else []
    )

    return {
        "trends": trends,
        "risk_distribution": {
            "LOW RISK": decision_counts["LOW RISK"],
            "HIGH RISK": decision_counts["HIGH RISK"],
            "VERIFICATION REQUIRED": decision_counts["VERIFICATION REQUIRED"],
        },
        "anomaly_histogram": [
            {"range": "0.0-0.2", "count": anomaly_bins[0]},
            {"range": "0.2-0.4", "count": anomaly_bins[1]},
            {"range": "0.4-0.6", "count": anomaly_bins[2]},
            {"range": "0.6-0.8", "count": anomaly_bins[3]},
            {"range": "0.8-1.0", "count": anomaly_bins[4]},
        ],
        "suspicious_patterns": [
            {"pattern": k, "count": v} for k, v in pattern_counts.most_common(8)
        ],
        "recent_flagged_deviations": deviation_samples[-10:][::-1],
        "global_feature_importance": global_importance,
    }


@router.get("/customers")
def list_customers(db: Session = Depends(get_db)) -> dict[str, Any]:
    customers = db.query(Customer).order_by(Customer.customer_id.asc()).all()
    profiles = {p.customer_id: p for p in db.query(BehaviouralProfile).all()}
    items = []
    for c in customers:
        prof = profiles.get(c.customer_id)
        items.append(
            {
                "customer_id": c.customer_id,
                "display_name": c.display_name,
                "segment": c.segment,
                "home_location": c.home_location,
                "primary_device_id": c.primary_device_id,
                "trusted_tx_count": prof.trusted_tx_count if prof else 0,
                "has_sufficient_history": prof.has_sufficient_history if prof else False,
                "stability_score": prof.stability_score if prof else None,
            }
        )
    return {"customers": items}


@router.get("/customers/{customer_id}/behaviour")
def get_customer_behaviour(customer_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    customer = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if customer is None:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found")

    profile = (
        db.query(BehaviouralProfile)
        .filter(BehaviouralProfile.customer_id == customer_id)
        .first()
    )
    if profile is None:
        profile = recompute_trusted_profile(db, customer_id, source="ON_DEMAND_VIEW")
        db.commit()

    recent_txs = (
        db.query(Transaction)
        .options(joinedload(Transaction.prediction))
        .filter(Transaction.customer_id == customer_id)
        .order_by(desc(Transaction.timestamp))
        .limit(20)
        .all()
    )

    return {
        "customer": {
            "customer_id": customer.customer_id,
            "display_name": customer.display_name,
            "segment": customer.segment,
            "home_location": customer.home_location,
            "primary_device_id": customer.primary_device_id,
        },
        "profile": {
            "trusted_tx_count": profile.trusted_tx_count,
            "has_sufficient_history": profile.has_sufficient_history,
            "recent_summary": profile.recent_summary,
            "medium_summary": profile.medium_summary,
            "long_summary": profile.long_summary,
            "known_receivers": profile.known_receivers,
            "common_hours": profile.common_hours,
            "stability_score": profile.stability_score,
            "stability_breakdown": profile.stability_breakdown,
            "detected_changes": profile.detected_changes,
            "last_updated_source": profile.last_updated_source,
            "updated_at": profile.updated_at.isoformat() if profile.updated_at else None,
        },
        "recent_transactions": [_serialize_transaction(tx) for tx in recent_txs],
    }


@router.get("/alerts")
def list_alerts(
    status: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    query = (
        db.query(FraudAlert)
        .join(Transaction, FraudAlert.transaction_id == Transaction.id)
        .options(joinedload(FraudAlert.transaction).joinedload(Transaction.prediction))
    )
    if status and status != "ALL":
        query = query.filter(FraudAlert.status == status)

    rows = query.order_by(desc(Transaction.timestamp)).all()
    items = []
    for a in rows:
        tx = a.transaction
        pred = tx.prediction
        items.append(
            {
                "alert_id": a.id,
                "transaction_uid": tx.transaction_uid,
                "customer_id": a.customer_id,
                "amount": tx.amount,
                "transaction_type": tx.transaction_type,
                "receiver_id": tx.receiver_id,
                "timestamp": tx.timestamp.isoformat(),
                "severity": a.severity,
                "decision_type": a.decision_type,
                "status": a.status,
                "summary_reason": a.summary_reason,
                "fraud_probability": pred.fraud_probability if pred else 0.0,
                "anomaly_score": pred.anomaly_score if pred else 0.0,
                "behavioural_stability_score": pred.behavioural_stability_score if pred else None,
                "uncertainty_score": pred.uncertainty_score if pred else 0.0,
                "verification_status": tx.verification_status,
                "created_at": a.created_at.isoformat(),
            }
        )
    return {"total": len(items), "items": items}


@router.post("/feedback")
def submit_feedback(
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
    current_user: AuthenticatedUser = Depends(require_roles(["analyst", "admin"])),
) -> dict[str, Any]:
    try:
        return apply_verified_feedback(
            db=db,
            transaction_uid=payload.transaction_uid,
            outcome=payload.outcome,
            reviewer=f"{current_user.username} ({current_user.role})",
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/audit-logs")
def get_audit_logs(
    limit: int = Query(default=40, ge=1, le=200),
    db: Session = Depends(get_db),
    _: AuthenticatedUser = Depends(require_roles(["analyst", "admin"])),
) -> dict[str, Any]:
    logs = db.query(AuditLog).order_by(desc(AuditLog.id)).limit(limit).all()
    return {
        "items": [
            {
                "id": l.id,
                "event_type": l.event_type,
                "entity_type": l.entity_type,
                "entity_id": l.entity_id,
                "actor": l.actor,
                "source": l.source,
                "details": l.details,
                "created_at": l.created_at.isoformat(),
            }
            for l in logs
        ]
    }


@router.get("/model/metrics")
def get_model_metrics(db: Session = Depends(get_db)) -> dict[str, Any]:
    versions = db.query(ModelVersion).order_by(desc(ModelVersion.id)).all()
    active = next((v for v in versions if v.is_active), None)
    if active is None:
        raise HTTPException(status_code=404, detail="No active trained model version found")

    return {
        "active_version": {
            "version_tag": active.version_tag,
            "dataset_name": active.dataset_name,
            "primary_model_name": active.primary_model_name,
            "train_size": active.train_size,
            "test_size": active.test_size,
            "metrics": active.metrics,
            "feature_names": active.feature_names,
            "notes": active.notes,
            "created_at": active.created_at.isoformat(),
        },
        "available_versions": [
            {
                "version_tag": v.version_tag,
                "primary_model_name": v.primary_model_name,
                "is_active": v.is_active,
                "train_size": v.train_size,
                "test_size": v.test_size,
                "pr_auc": (v.metrics or {}).get("primary", {}).get("pr_auc"),
                "roc_auc": (v.metrics or {}).get("primary", {}).get("roc_auc"),
                "notes": v.notes,
                "created_at": v.created_at.isoformat(),
            }
            for v in versions
        ],
    }


@router.get("/experiments")
def get_experiment_results() -> dict[str, Any]:
    if not EXPERIMENT_SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail="Experiment results not yet generated")
    return json.loads(EXPERIMENT_SUMMARY_PATH.read_text(encoding="utf-8"))


@router.get("/model/paysim")
def get_paysim_evaluation_report() -> dict[str, Any]:
    eval_path = settings.datasets_dir / "paysim_evaluation_report.json"
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="PaySim evaluation report not yet generated")
    return json.loads(eval_path.read_text(encoding="utf-8"))


@router.get("/research/phase5")
def get_phase5_validation_report() -> dict[str, Any]:
    p5_path = settings.datasets_dir / "phase5_validation_report.json"
    if not p5_path.exists():
        raise HTTPException(status_code=404, detail="Phase 5 validation report not yet generated")
    return json.loads(p5_path.read_text(encoding="utf-8"))


@router.get("/research/phase6")
def get_phase6_validation_report() -> dict[str, Any]:
    p6_path = settings.datasets_dir / "phase6_validation_report.json"
    if not p6_path.exists():
        raise HTTPException(status_code=404, detail="Phase 6 statistical validation report not yet generated")
    return json.loads(p6_path.read_text(encoding="utf-8"))


@router.post("/model/retrain")
def trigger_controlled_retrain(
    payload: RetrainRequest,
    request: Request,
    db: Session = Depends(get_db),
    current_user: AuthenticatedUser = Depends(require_roles(["admin"])),
) -> dict[str, Any]:
    result = retrain_controlled_model(
        db=db,
        include_verified_feedback=payload.include_verified_feedback,
        actor=current_user.username,
    )
    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    if active_mv:
        request.app.state.predictor = FraudModelPredictor.from_file(active_mv.artifact_path)
    return result


@router.post("/model/rollback/{version_tag}")
def trigger_model_rollback(
    version_tag: str,
    request: Request,
    db: Session = Depends(get_db),
    current_user: AuthenticatedUser = Depends(require_roles(["admin"])),
) -> dict[str, Any]:
    try:
        mv = rollback_model_version(db=db, version_tag=version_tag, actor=current_user.username)
        request.app.state.predictor = FraudModelPredictor.from_file(mv.artifact_path)
        return {
            "status": "rolled_back",
            "active_version": mv.version_tag,
            "primary_model_name": mv.primary_model_name,
        }
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
