from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import pandas as pd
from sqlalchemy.orm import Session

from app.config import settings
from app.feedback.service import recompute_trusted_profile
from app.ml.pipelines import prepare_synthetic_upi_pipeline
from app.ml.predictor import FraudModelPredictor
from app.ml.synthetic_data import generate_synthetic_upi_dataset
from app.ml.trainer import train_fraud_model_suite
from app.models.entities import (
    AuditLog,
    Customer,
    FraudAlert,
    ModelVersion,
    Prediction,
    Transaction,
    VerifiedOutcome,
)
from app.research.experiments import run_comparative_experiments
from app.services.pipeline_service import FraudEvaluationService


EXPERIMENT_SUMMARY_PATH = settings.datasets_dir / "experiment_summary.json"
EXPERIMENT_CSV_PATH = settings.datasets_dir / "experiment_results.csv"
SYNTHETIC_CSV_PATH = settings.datasets_dir / "synthetic_upi_transactions.csv"


def ensure_dataset_and_models(db: Session) -> FraudModelPredictor:
    """
    Ensures synthetic sample dataset, initial trained model suite, comparative
    experiment results, and seeded demo database records exist.
    """
    if not SYNTHETIC_CSV_PATH.exists():
        df = generate_synthetic_upi_dataset(output_path=SYNTHETIC_CSV_PATH, seed=42)
    else:
        df = pd.read_csv(SYNTHETIC_CSV_PATH)

    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    initial_artifact = settings.trained_models_dir / "fraud_bundle_v1_0_initial.joblib"
    if active_mv is not None and Path(active_mv.artifact_path).exists():
        predictor = FraudModelPredictor.from_file(active_mv.artifact_path)
    elif active_mv is None and initial_artifact.exists():
        predictor = FraudModelPredictor.from_file(initial_artifact)
        bundle = predictor.bundle
        mv = ModelVersion(
            version_tag=bundle["version_tag"],
            dataset_name=bundle["dataset_name"],
            primary_model_name=bundle["primary_model_name"],
            artifact_path=str(initial_artifact),
            is_active=True,
            train_size=bundle["train_size"],
            test_size=bundle["test_size"],
            metrics={
                "primary": bundle["primary_metrics"],
                "per_model": bundle["per_model_metrics"],
                "global_feature_importance": bundle["global_feature_importance"],
                "train_fraud_count": bundle["train_fraud_count"],
                "test_fraud_count": bundle["test_fraud_count"],
                "xgboost_available": bundle["xgboost_available"],
                "shap_available": bundle["shap_available"],
            },
            feature_names=bundle["feature_names"],
            notes="Registered prebuilt initial model suite on fresh database.",
        )
        db.add(mv)
        db.add(
            AuditLog(
                event_type="MODEL_REGISTERED",
                entity_type="model_version",
                entity_id=bundle["version_tag"],
                actor="bootstrap",
                source="startup",
                details={"primary_model": bundle["primary_model_name"], "test_size": bundle["test_size"]},
            )
        )
        db.commit()
    else:
        prepared = prepare_synthetic_upi_pipeline(df)
        bundle = train_fraud_model_suite(
            prepared=prepared,
            output_dir=settings.trained_models_dir,
            version_tag="v1_0_initial",
            train_fraction=0.70,
            seed=42,
        )
        mv = db.query(ModelVersion).filter(ModelVersion.version_tag == bundle["version_tag"]).first()
        if mv is None:
            mv = ModelVersion(version_tag=bundle["version_tag"])
            db.add(mv)
        mv.dataset_name = bundle["dataset_name"]
        mv.primary_model_name = bundle["primary_model_name"]
        mv.artifact_path = bundle["artifact_path"]
        mv.is_active = True
        mv.train_size = bundle["train_size"]
        mv.test_size = bundle["test_size"]
        mv.metrics = {
            "primary": bundle["primary_metrics"],
            "per_model": bundle["per_model_metrics"],
            "global_feature_importance": bundle["global_feature_importance"],
            "train_fraud_count": bundle["train_fraud_count"],
            "test_fraud_count": bundle["test_fraud_count"],
            "xgboost_available": bundle["xgboost_available"],
            "shap_available": bundle["shap_available"],
        }
        mv.feature_names = bundle["feature_names"]
        mv.notes = "Initial chronological model suite trained on synthetic UPI dataset."
        db.add(
            AuditLog(
                event_type="MODEL_TRAINED",
                entity_type="model_version",
                entity_id=bundle["version_tag"],
                actor="bootstrap",
                source="startup",
                details={"primary_model": bundle["primary_model_name"], "test_size": bundle["test_size"]},
            )
        )
        db.commit()
        predictor = FraudModelPredictor(bundle=bundle, artifact_path=bundle["artifact_path"])

        if not EXPERIMENT_SUMMARY_PATH.exists() or not EXPERIMENT_CSV_PATH.exists():
            exp_summary = run_comparative_experiments(
                prepared=prepared,
                csv_output_path=EXPERIMENT_CSV_PATH,
                train_fraction=0.70,
                seed=42,
            )
            EXPERIMENT_SUMMARY_PATH.write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")

    if not EXPERIMENT_SUMMARY_PATH.exists() or not EXPERIMENT_CSV_PATH.exists():
        prepared = prepare_synthetic_upi_pipeline(df)
        exp_summary = run_comparative_experiments(
            prepared=prepared,
            csv_output_path=EXPERIMENT_CSV_PATH,
            train_fraction=0.70,
            seed=42,
        )
        EXPERIMENT_SUMMARY_PATH.write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")

    # Seed initial DB transactions if DB has zero transactions
    existing_tx_count = db.query(Transaction).count()
    if existing_tx_count == 0:
        _seed_initial_transactions(db, df, predictor)

    return predictor


def _seed_initial_transactions(
    db: Session,
    df: pd.DataFrame,
    predictor: FraudModelPredictor,
) -> None:
    """
    Seeds the database with realistic historical customers and evaluates the
    most recent slice of transactions through the real pipeline so all
    dashboard pages reflect authentic ML + behavioural outputs.
    """
    work = df.copy()
    work["timestamp_dt"] = pd.to_datetime(work["timestamp"], format="ISO8601", utc=True)
    work = work.sort_values("timestamp_dt").reset_index(drop=True)

    # Select 12 representative customers (including established, shifted, and 2 sparse customers)
    all_custs = sorted(work["customer_id"].unique())
    selected_custs = all_custs[:10] + all_custs[-2:]
    sub = work[work["customer_id"].isin(selected_custs)].copy().reset_index(drop=True)

    # Create Customer rows
    for cid in selected_custs:
        c_rows = sub[sub["customer_id"] == cid]
        first_row = c_rows.iloc[0]
        db.add(
            Customer(
                customer_id=cid,
                display_name=f"Account {cid}",
                segment="new_user" if cid in all_custs[-2:] else "retail_upi",
                home_location=str(first_row.get("location", "Bengaluru")),
                primary_device_id=str(first_row.get("device_id", "AND-PIXEL-01")),
            )
        )
    db.flush()

    # Keep earlier slice as verified historical baseline using fast vectorized
    # leak-free evaluation, and run the final ~40 transactions through the live pipeline.
    cutoff_idx = max(1, len(sub) - 40)
    hist_df = sub.iloc[:cutoff_idx].reset_index(drop=True)
    live_df = sub.iloc[cutoff_idx:].reset_index(drop=True)

    eval_service = FraudEvaluationService(predictor=predictor)

    # Batch-featurize historical slice cleanly (strictly pre-transaction, leak-free)
    prep_hist = prepare_synthetic_upi_pipeline(hist_df)
    X_hist = prep_hist.feature_df[predictor.feature_names].to_numpy(dtype=float)

    per_model_hist = {
        name: cal_m.predict_proba(X_hist)[:, 1]
        for name, cal_m in predictor.bundle["calibrated_models"].items()
    }
    primary_probs = per_model_hist[predictor.primary_model_name]

    iso_scaler = predictor.bundle["isolation_scaler"]
    iso_forest = predictor.bundle["isolation_forest"]
    iso_low = float(predictor.bundle["iso_low"])
    iso_high = float(predictor.bundle["iso_high"])
    iso_denom = max(iso_high - iso_low, 1e-6)
    import numpy as np

    anom_hist = np.clip(
        (-iso_forest.decision_function(iso_scaler.transform(X_hist)) - iso_low) / iso_denom,
        0.0,
        1.0,
    )

    for idx, row in hist_df.iterrows():
        ts = row["timestamp_dt"].to_pydatetime()
        is_fraud = int(row["is_fraud"]) == 1
        meta_row = prep_hist.metadata_df.iloc[idx]
        feat_row = prep_hist.feature_df.iloc[idx].to_dict()
        per_m = {k: round(float(v[idx]), 4) for k, v in per_model_hist.items()}
        p_val = round(float(primary_probs[idx]), 4)
        a_val = round(float(anom_hist[idx]), 4)
        hist_cnt = int(meta_row["history_count"])
        has_hist = bool(meta_row["has_sufficient_history"])
        stab_raw = meta_row["stability_score"]
        stab_val = None if pd.isna(stab_raw) else float(stab_raw)
        dev_val = float(meta_row["behavioural_deviation_score"])

        unc = eval_service.uncertainty_estimator.estimate(
            calibrated_probability=p_val,
            per_model_probabilities=per_m,
            anomaly_score=a_val,
            history_count=hist_cnt,
        )
        dec = eval_service.decision_engine.decide(
            fraud_probability=p_val,
            anomaly_score=a_val,
            behavioural_stability_score=stab_val,
            behavioural_deviation_score=dev_val,
            uncertainty_score=unc.uncertainty_score,
            has_sufficient_history=has_hist,
        )

        tx = Transaction(
            transaction_uid=str(row["transaction_uid"]),
            customer_id=str(row["customer_id"]),
            receiver_id=str(row["receiver_id"]),
            amount=float(row["amount"]),
            transaction_type=str(row["transaction_type"]),
            timestamp=ts,
            device_id=str(row["device_id"]) if pd.notna(row.get("device_id")) else None,
            location=str(row["location"]) if pd.notna(row.get("location")) else None,
            channel="UPI",
            is_simulated=True,
            ground_truth_label=int(row["is_fraud"]),
            verification_status="CONFIRMED_FRAUD" if is_fraud else "VERIFIED_LEGITIMATE",
            is_trusted_history=not is_fraud,
        )
        db.add(tx)
        db.flush()
        db.add(
            Prediction(
                transaction_id=tx.id,
                model_version=predictor.version_tag,
                fraud_probability=p_val,
                uncalibrated_probability=p_val,
                anomaly_score=a_val,
                behavioural_stability_score=stab_val,
                behavioural_deviation_score=dev_val,
                uncertainty_score=unc.uncertainty_score,
                confidence_score=unc.confidence_score,
                uncertainty_level=unc.uncertainty_level,
                model_agreement=unc.model_agreement,
                has_sufficient_history=has_hist,
                history_count=hist_cnt,
                final_decision=dec.final_decision,
                risk_score=dec.risk_score,
                latency_ms=0.8,
                model_breakdown=per_m,
                behavioural_features={k: round(float(v), 4) for k, v in feat_row.items()},
                stability_breakdown={"stability_score": stab_val},
                uncertainty_reasons=unc.uncertainty_reasons,
                decision_reasons=dec.decision_reasons,
                feature_explanations=[],
            )
        )
        db.add(
            VerifiedOutcome(
                transaction_id=tx.id,
                outcome="CONFIRMED_FRAUD" if is_fraud else "VERIFIED_LEGITIMATE",
                reviewer="historical_seed",
                notes=f"Seeded benchmark ground truth ({row.get('pattern_tag', 'historical')}).",
                profile_updated=not is_fraud,
                eligible_for_training=True,
            )
        )
    db.flush()

    # Recompute persisted trusted profiles for all seeded customers
    for cid in selected_custs:
        recompute_trusted_profile(db, cid, source="INITIAL_HISTORICAL_SEED", actor="bootstrap")

    # Evaluate final live slice as PENDING incoming monitored transactions
    for _, row in live_df.iterrows():
        ts = row["timestamp_dt"].to_pydatetime()
        evaluation = eval_service.evaluate_dry_run(
            db=db,
            customer_id=str(row["customer_id"]),
            receiver_id=str(row["receiver_id"]),
            amount=float(row["amount"]),
            transaction_type=str(row["transaction_type"]),
            timestamp=ts,
            device_id=str(row["device_id"]) if pd.notna(row.get("device_id")) else None,
            location=str(row["location"]) if pd.notna(row.get("location")) else None,
            include_explanations=True,
        )
        tx = Transaction(
            transaction_uid=str(row["transaction_uid"]),
            customer_id=str(row["customer_id"]),
            receiver_id=str(row["receiver_id"]),
            amount=float(row["amount"]),
            transaction_type=str(row["transaction_type"]),
            timestamp=ts,
            device_id=str(row["device_id"]) if pd.notna(row.get("device_id")) else None,
            location=str(row["location"]) if pd.notna(row.get("location")) else None,
            channel="UPI",
            is_simulated=True,
            ground_truth_label=int(row["is_fraud"]),
            verification_status="PENDING",
            is_trusted_history=False,
        )
        db.add(tx)
        db.flush()
        db.add(
            Prediction(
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
        )
        if evaluation["final_decision"] in ("HIGH RISK", "VERIFICATION REQUIRED"):
            db.add(
                FraudAlert(
                    transaction_id=tx.id,
                    customer_id=str(row["customer_id"]),
                    severity="HIGH" if evaluation["final_decision"] == "HIGH RISK" else "MEDIUM",
                    decision_type=evaluation["final_decision"],
                    status="OPEN",
                    summary_reason=evaluation["decision_reasons"][0],
                )
            )
    db.commit()


def retrain_controlled_model(
    db: Session,
    include_verified_feedback: bool = True,
    actor: str = "demo_admin",
) -> dict[str, Any]:
    """
    Controlled offline-style retraining triggered explicitly by an operator.
    Incorporates only VERIFIED_LEGITIMATE and CONFIRMED_FRAUD outcomes (never
    UNRESOLVED or unverified predictions) and gates promotion on held-out
    chronological PR-AUC against the currently active model version.
    """
    df = pd.read_csv(SYNTHETIC_CSV_PATH)
    uid_to_idx = {str(uid): idx for idx, uid in enumerate(df["transaction_uid"].astype(str))}

    # Exclude any DB rows that are still PENDING or UNRESOLVED from training ground truth
    unverified_uids = {
        row[0]
        for row in db.query(Transaction.transaction_uid)
        .filter(Transaction.verification_status.in_(["PENDING", "UNRESOLVED"]))
        .all()
    }
    if unverified_uids:
        df = df[~df["transaction_uid"].astype(str).isin(unverified_uids)].reset_index(drop=True)
        uid_to_idx = {str(uid): idx for idx, uid in enumerate(df["transaction_uid"].astype(str))}

    added_feedback_rows = 0
    updated_feedback_rows = 0
    if include_verified_feedback:
        verified_txs = (
            db.query(Transaction)
            .filter(Transaction.verification_status.in_(["VERIFIED_LEGITIMATE", "CONFIRMED_FRAUD"]))
            .all()
        )
        extra_rows = []
        for tx in verified_txs:
            verified_label = 1 if tx.verification_status == "CONFIRMED_FRAUD" else 0
            if tx.transaction_uid in uid_to_idx:
                row_idx = uid_to_idx[tx.transaction_uid]
                if int(df.at[row_idx, "is_fraud"]) != verified_label:
                    df.at[row_idx, "is_fraud"] = verified_label
                    updated_feedback_rows += 1
            else:
                extra_rows.append(
                    {
                        "transaction_uid": tx.transaction_uid,
                        "customer_id": tx.customer_id,
                        "receiver_id": tx.receiver_id,
                        "amount": float(tx.amount),
                        "transaction_type": tx.transaction_type,
                        "timestamp": tx.timestamp.isoformat(),
                        "device_id": tx.device_id,
                        "location": tx.location,
                        "channel": tx.channel,
                        "is_fraud": verified_label,
                        "pattern_tag": "verified_feedback",
                    }
                )
                added_feedback_rows += 1
        if extra_rows:
            df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    prepared = prepare_synthetic_upi_pipeline(df)
    version_tag = f"v_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    bundle = train_fraud_model_suite(
        prepared=prepared,
        output_dir=settings.trained_models_dir,
        version_tag=version_tag,
        train_fraction=0.70,
        seed=42,
    )

    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    active_pr_auc = (
        float((active_mv.metrics or {}).get("primary", {}).get("pr_auc", 0.0))
        if active_mv is not None
        else 0.0
    )
    candidate_pr_auc = float(bundle["primary_metrics"]["pr_auc"])
    promoted = active_mv is None or candidate_pr_auc >= (active_pr_auc - 0.01)

    if promoted:
        db.query(ModelVersion).update({ModelVersion.is_active: False})

    mv = ModelVersion(
        version_tag=bundle["version_tag"],
        dataset_name=bundle["dataset_name"],
        primary_model_name=bundle["primary_model_name"],
        artifact_path=bundle["artifact_path"],
        is_active=promoted,
        train_size=bundle["train_size"],
        test_size=bundle["test_size"],
        metrics={
            "primary": bundle["primary_metrics"],
            "per_model": bundle["per_model_metrics"],
            "global_feature_importance": bundle["global_feature_importance"],
            "train_fraud_count": bundle["train_fraud_count"],
            "test_fraud_count": bundle["test_fraud_count"],
            "xgboost_available": bundle["xgboost_available"],
            "shap_available": bundle["shap_available"],
        },
        feature_names=bundle["feature_names"],
        notes=(
            f"Controlled retrain (+{added_feedback_rows} new, {updated_feedback_rows} updated verified rows). "
            + ("Promoted (passed PR-AUC gate)." if promoted else "Held back (PR-AUC below active gate).")
        ),
    )
    db.add(mv)
    db.add(
        AuditLog(
            event_type="MODEL_RETRAINED",
            entity_type="model_version",
            entity_id=bundle["version_tag"],
            actor=actor,
            source="model_retrain_api",
            details={
                "added_verified_feedback_rows": added_feedback_rows,
                "updated_verified_feedback_rows": updated_feedback_rows,
                "primary_model": bundle["primary_model_name"],
                "candidate_pr_auc": candidate_pr_auc,
                "active_pr_auc": active_pr_auc,
                "promoted": promoted,
                "roc_auc": bundle["primary_metrics"]["roc_auc"],
            },
        )
    )
    db.commit()
    return {
        "version_tag": bundle["version_tag"],
        "primary_model_name": bundle["primary_model_name"],
        "added_verified_feedback_rows": added_feedback_rows,
        "updated_verified_feedback_rows": updated_feedback_rows,
        "promoted": promoted,
        "candidate_pr_auc": candidate_pr_auc,
        "previous_active_pr_auc": active_pr_auc,
        "metrics": mv.metrics,
    }


def rollback_model_version(db: Session, version_tag: str, actor: str = "demo_admin") -> ModelVersion:
    target = db.query(ModelVersion).filter(ModelVersion.version_tag == version_tag).first()
    if target is None:
        raise ValueError(f"Model version '{version_tag}' not found")
    if not Path(target.artifact_path).exists():
        raise FileNotFoundError(f"Artifact file missing for '{version_tag}': {target.artifact_path}")

    db.query(ModelVersion).update({ModelVersion.is_active: False})
    target.is_active = True
    db.add(
        AuditLog(
            event_type="MODEL_ROLLBACK",
            entity_type="model_version",
            entity_id=version_tag,
            actor=actor,
            source="model_rollback_api",
            details={"activated_version": version_tag},
        )
    )
    db.commit()
    db.refresh(target)
    return target
