from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.explainer import SHAP_AVAILABLE, compute_global_feature_importance
from app.ml.pipelines import PreparedDataset

try:
    from xgboost import XGBClassifier  # type: ignore

    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _training_only_rebalance(
    X_train: np.ndarray,
    y_train: np.ndarray,
    target_pos_ratio: float = 0.22,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Training-only oversampling with mild Gaussian jitter on continuous columns
    to address class imbalance without ever touching validation/test data.
    """
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X_train, y_train

    current_ratio = len(pos_idx) / float(len(y_train))
    if current_ratio >= target_pos_ratio:
        return X_train, y_train

    desired_pos = int((target_pos_ratio / (1.0 - target_pos_ratio)) * len(neg_idx))
    extra_needed = max(0, desired_pos - len(pos_idx))
    if extra_needed == 0:
        return X_train, y_train

    rng = np.random.default_rng(seed)
    sampled = rng.choice(pos_idx, size=extra_needed, replace=True)
    X_extra = X_train[sampled].copy()
    stds = np.std(X_train, axis=0)
    noise = rng.normal(0.0, 0.02, size=X_extra.shape) * np.where(stds > 0, stds, 0.0)
    X_extra = X_extra + noise
    y_extra = np.ones(extra_needed, dtype=y_train.dtype)

    X_bal = np.vstack([X_train, X_extra])
    y_bal = np.concatenate([y_train, y_extra])
    perm = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]


def train_fraud_model_suite(
    prepared: PreparedDataset,
    output_dir: Path,
    version_tag: str | None = None,
    train_fraction: float = 0.70,
    feature_subset: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Train Logistic Regression (baseline), Random Forest, optional XGBoost, and
    Isolation Forest using strict chronological train/test splitting and
    training-only imbalance handling + cross-validated probability calibration.
    """
    feature_names = feature_subset or prepared.full_feature_names
    X_all = prepared.feature_df[feature_names].to_numpy(dtype=float)
    y_all = prepared.target.to_numpy(dtype=int)

    n_total = len(X_all)
    if n_total < 40:
        raise ValueError("Dataset must contain at least 40 transactions to train and evaluate.")

    split_idx = int(n_total * train_fraction)
    X_train_raw, X_test = X_all[:split_idx], X_all[split_idx:]
    y_train_raw, y_test = y_all[:split_idx], y_all[split_idx:]

    # Chronological internal split inside training: fit slice (80%) + natural-prior calibration slice (20%)
    cal_split = int(len(X_train_raw) * 0.80)
    if cal_split >= 25 and (len(X_train_raw) - cal_split) >= 15 and len(np.unique(y_train_raw[cal_split:])) > 1:
        X_fit_raw, X_cal_raw = X_train_raw[:cal_split], X_train_raw[cal_split:]
        y_fit_raw, y_cal_raw = y_train_raw[:cal_split], y_train_raw[cal_split:]
    else:
        X_fit_raw, X_cal_raw = X_train_raw, X_train_raw
        y_fit_raw, y_cal_raw = y_train_raw, y_train_raw

    # Training-only medians for perturbation explainer baselines
    feature_medians = np.median(X_train_raw, axis=0).tolist()

    # Training-only imbalance handling on fit slice (never touches calibration prior or X_test / y_test)
    X_train_bal, y_train_bal = _training_only_rebalance(X_fit_raw, y_fit_raw, seed=seed)

    # 1. Logistic Regression baseline (fit on balanced slice, calibrated on natural-prior slice)
    lr_raw = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]
    )
    lr_raw.fit(X_train_bal, y_train_bal)
    lr_cal = CalibratedClassifierCV(FrozenEstimator(lr_raw), method="sigmoid")
    lr_cal.fit(X_cal_raw, y_cal_raw)

    # 2. Random Forest (fit on balanced slice, calibrated on natural-prior slice)
    rf_raw = RandomForestClassifier(
        n_estimators=180,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )
    rf_raw.fit(X_train_bal, y_train_bal)
    rf_cal = CalibratedClassifierCV(FrozenEstimator(rf_raw), method="sigmoid")
    rf_cal.fit(X_cal_raw, y_cal_raw)

    calibrated_models: dict[str, Any] = {
        "logistic_regression": lr_cal,
        "random_forest": rf_cal,
    }
    raw_estimators: dict[str, Any] = {
        "logistic_regression": lr_raw,
        "random_forest": rf_raw,
    }

    # 3. XGBoost (when installed)
    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        neg_cnt = max(1, int(np.sum(y_fit_raw == 0)))
        pos_cnt = max(1, int(np.sum(y_fit_raw == 1)))
        xgb_raw = XGBClassifier(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=neg_cnt / float(pos_cnt),
            eval_metric="logloss",
            n_jobs=1,
            random_state=seed,
        )
        xgb_raw.fit(X_fit_raw, y_fit_raw)
        xgb_cal = CalibratedClassifierCV(FrozenEstimator(xgb_raw), method="sigmoid")
        xgb_cal.fit(X_cal_raw, y_cal_raw)
        calibrated_models["xgboost"] = xgb_cal
        raw_estimators["xgboost"] = xgb_raw

    # 4. Isolation Forest fitted strictly on training legitimate samples
    X_train_legit = X_train_raw[y_train_raw == 0]
    if len(X_train_legit) < 20:
        X_train_legit = X_train_raw

    iso_scaler = StandardScaler()
    X_train_legit_scaled = iso_scaler.fit_transform(X_train_legit)
    iso_forest = IsolationForest(
        n_estimators=160,
        contamination=0.05,
        random_state=seed,
        n_jobs=1,
    )
    iso_forest.fit(X_train_legit_scaled)

    # Reference range on training set to map decision_function cleanly into [0, 1]
    raw_train_scores = -iso_forest.decision_function(X_train_legit_scaled)
    iso_low = float(np.percentile(raw_train_scores, 5))
    iso_high = float(np.percentile(raw_train_scores, 99.5))

    # Evaluate each supervised model on the held-out chronological test set
    per_model_metrics: dict[str, Any] = {}
    best_model_name = "random_forest"
    best_pr_auc = -1.0

    for name, cal_model in calibrated_models.items():
        y_prob_test = cal_model.predict_proba(X_test)[:, 1]
        metrics = compute_classification_metrics(y_test, y_prob_test, threshold=0.50)
        per_model_metrics[name] = metrics
        # Prefer strongest non-baseline model (or highest PR-AUC overall)
        if name != "logistic_regression" and metrics["pr_auc"] >= best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_model_name = name

    if best_pr_auc < 0:
        best_model_name = "logistic_regression"

    primary_metrics = per_model_metrics[best_model_name]

    tag = version_tag or f"v_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"fraud_bundle_{tag}.joblib"

    bundle: dict[str, Any] = {
        "version_tag": tag,
        "dataset_name": prepared.dataset_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "primary_model_name": best_model_name,
        "feature_names": feature_names,
        "feature_medians": feature_medians,
        "calibrated_models": calibrated_models,
        "raw_estimators": raw_estimators,
        "isolation_scaler": iso_scaler,
        "isolation_forest": iso_forest,
        "iso_low": iso_low,
        "iso_high": iso_high,
        "xgboost_available": XGBOOST_AVAILABLE,
        "shap_available": SHAP_AVAILABLE,
        "train_size": int(len(X_train_raw)),
        "train_balanced_size": int(len(X_train_bal)),
        "test_size": int(len(X_test)),
        "train_fraud_count": int(np.sum(y_train_raw == 1)),
        "test_fraud_count": int(np.sum(y_test == 1)),
        "primary_metrics": primary_metrics,
        "per_model_metrics": per_model_metrics,
    }
    bundle["global_feature_importance"] = compute_global_feature_importance(bundle)

    joblib.dump(bundle, artifact_path)
    bundle["artifact_path"] = str(artifact_path)
    return bundle
