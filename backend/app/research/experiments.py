from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.decision.engine import DecisionControlEngine
from app.ml.pipelines import BASE_TX_FEATURES, PreparedDataset
from app.ml.trainer import _training_only_rebalance
from app.ml.uncertainty import UncertaintyEstimator


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
    }


def run_comparative_experiments(
    prepared: PreparedDataset,
    csv_output_path: Path,
    train_fraction: float = 0.70,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Runs Experiments 1 to 4 on a strict chronological split where the held-out
    test set (final 30% of timeline) is never used for training, oversampling,
    or threshold tuning.

    Experiment 1: Traditional supervised fraud detection (base transaction features only).
    Experiment 2: Supervised model + Isolation Forest anomaly signal.
    Experiment 3: Supervised model + Customer Behavioural features.
    Experiment 4: Full proposed approach (Supervised + Behavioural + Stability + Uncertainty Decision Control).
    """
    n_total = len(prepared.feature_df)
    split_idx = int(n_total * train_fraction)

    y_all = prepared.target.to_numpy(dtype=int)
    y_train, y_test = y_all[:split_idx], y_all[split_idx:]
    meta_test = prepared.metadata_df.iloc[split_idx:].reset_index(drop=True)

    base_cols = prepared.base_feature_names
    full_cols = prepared.full_feature_names

    X_base_train = prepared.feature_df[base_cols].iloc[:split_idx].to_numpy(dtype=float)
    X_base_test = prepared.feature_df[base_cols].iloc[split_idx:].to_numpy(dtype=float)

    X_full_train = prepared.feature_df[full_cols].iloc[:split_idx].to_numpy(dtype=float)
    X_full_test = prepared.feature_df[full_cols].iloc[split_idx:].to_numpy(dtype=float)

    cal_split = int(len(y_train) * 0.80)
    Xb_fit, Xb_cal = X_base_train[:cal_split], X_base_train[cal_split:]
    Xf_fit, Xf_cal = X_full_train[:cal_split], X_full_train[cal_split:]
    y_fit, y_cal = y_train[:cal_split], y_train[cal_split:]

    # Training-only balancing on fit slice (calibration uses natural-prior slice)
    Xb_bal, yb_bal = _training_only_rebalance(Xb_fit, y_fit, seed=seed)
    Xf_bal, yf_bal = _training_only_rebalance(Xf_fit, y_fit, seed=seed)

    results: list[dict[str, Any]] = []

    # --- Experiment 1: Traditional Supervised (Base Features Only) ---
    rf_base_raw = RandomForestClassifier(
        n_estimators=160,
        max_depth=9,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    ).fit(Xb_bal, yb_bal)
    rf_base = CalibratedClassifierCV(FrozenEstimator(rf_base_raw), method="sigmoid").fit(Xb_cal, y_cal)

    t0 = time.perf_counter()
    p_exp1 = rf_base.predict_proba(X_base_test)[:, 1]
    t1 = time.perf_counter()
    lat1_ms = ((t1 - t0) * 1000.0) / max(len(X_base_test), 1)
    y_pred1 = (p_exp1 >= 0.50).astype(int)
    m1 = _binary_metrics(y_test, y_pred1, p_exp1)
    results.append(
        {
            "experiment_id": "EXP_1",
            "experiment_name": "Traditional Supervised (Base Features)",
            **m1,
            "verification_required_pct": 0.0,
            "catch_rate_with_verification": m1["recall"],
            "legit_shift_false_positive_rate": _subgroup_fpr(meta_test, y_test, y_pred1, "legit_shifted"),
            "inference_latency_ms": round(lat1_ms, 4),
        }
    )

    # --- Experiment 2: Supervised + Isolation Forest Anomaly Feature ---
    Xb_legit = Xb_fit[y_fit == 0]
    iso_base_scaler = StandardScaler().fit(Xb_legit)
    iso_base = IsolationForest(n_estimators=150, contamination=0.05, random_state=seed, n_jobs=1)
    iso_base.fit(iso_base_scaler.transform(Xb_legit))

    raw_train_legit = -iso_base.decision_function(iso_base_scaler.transform(Xb_legit))
    low_b, high_b = float(np.percentile(raw_train_legit, 5)), float(np.percentile(raw_train_legit, 99.5))
    denom_b = max(high_b - low_b, 1e-6)

    anom_bal = np.clip(
        (-iso_base.decision_function(iso_base_scaler.transform(Xb_bal)) - low_b) / denom_b, 0.0, 1.0
    ).reshape(-1, 1)
    anom_cal = np.clip(
        (-iso_base.decision_function(iso_base_scaler.transform(Xb_cal)) - low_b) / denom_b, 0.0, 1.0
    ).reshape(-1, 1)
    rf_exp2_raw = RandomForestClassifier(
        n_estimators=160,
        max_depth=9,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    ).fit(np.hstack([Xb_bal, anom_bal]), yb_bal)
    rf_exp2 = CalibratedClassifierCV(FrozenEstimator(rf_exp2_raw), method="sigmoid").fit(
        np.hstack([Xb_cal, anom_cal]), y_cal
    )

    t0 = time.perf_counter()
    anom_test = np.clip(
        (-iso_base.decision_function(iso_base_scaler.transform(X_base_test)) - low_b) / denom_b, 0.0, 1.0
    )
    p_exp2 = rf_exp2.predict_proba(np.hstack([X_base_test, anom_test.reshape(-1, 1)]))[:, 1]
    y_pred2 = ((p_exp2 >= 0.50) | ((p_exp2 >= 0.35) & (anom_test >= 0.78))).astype(int)
    t1 = time.perf_counter()
    lat2_ms = ((t1 - t0) * 1000.0) / max(len(X_base_test), 1)
    m2 = _binary_metrics(y_test, y_pred2, p_exp2)
    results.append(
        {
            "experiment_id": "EXP_2",
            "experiment_name": "Supervised + Isolation Forest Anomaly",
            **m2,
            "verification_required_pct": 0.0,
            "catch_rate_with_verification": m2["recall"],
            "legit_shift_false_positive_rate": _subgroup_fpr(meta_test, y_test, y_pred2, "legit_shifted"),
            "inference_latency_ms": round(lat2_ms, 4),
        }
    )

    # --- Experiment 3: Supervised + Behavioural Features (Binary Cutoff) ---
    rf_full_raw = RandomForestClassifier(
        n_estimators=180,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    ).fit(Xf_bal, yf_bal)
    rf_full = CalibratedClassifierCV(FrozenEstimator(rf_full_raw), method="sigmoid").fit(Xf_cal, y_cal)

    t0 = time.perf_counter()
    p_exp3 = rf_full.predict_proba(X_full_test)[:, 1]
    t1 = time.perf_counter()
    lat3_ms = ((t1 - t0) * 1000.0) / max(len(X_full_test), 1)
    y_pred3 = (p_exp3 >= 0.50).astype(int)
    m3 = _binary_metrics(y_test, y_pred3, p_exp3)
    results.append(
        {
            "experiment_id": "EXP_3",
            "experiment_name": "Supervised + Behavioural Features",
            **m3,
            "verification_required_pct": 0.0,
            "catch_rate_with_verification": m3["recall"],
            "legit_shift_false_positive_rate": _subgroup_fpr(meta_test, y_test, y_pred3, "legit_shifted"),
            "inference_latency_ms": round(lat3_ms, 4),
        }
    )

    # --- Experiment 4: Full Proposed System (Stability + Uncertainty Decision Control) ---
    lr_full_raw = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]
    ).fit(Xf_bal, yf_bal)
    lr_full = CalibratedClassifierCV(FrozenEstimator(lr_full_raw), method="sigmoid").fit(Xf_cal, y_cal)

    Xf_legit = X_full_train[y_train == 0]
    iso_full_scaler = StandardScaler().fit(Xf_legit)
    iso_full = IsolationForest(n_estimators=160, contamination=0.05, random_state=seed, n_jobs=1)
    iso_full.fit(iso_full_scaler.transform(Xf_legit))
    raw_full_legit = -iso_full.decision_function(iso_full_scaler.transform(Xf_legit))
    low_f, high_f = float(np.percentile(raw_full_legit, 5)), float(np.percentile(raw_full_legit, 99.5))
    denom_f = max(high_f - low_f, 1e-6)

    uncertainty_est = UncertaintyEstimator()
    decision_engine = DecisionControlEngine()

    t0 = time.perf_counter()
    p_rf_full = rf_full.predict_proba(X_full_test)[:, 1]
    p_lr_full = lr_full.predict_proba(X_full_test)[:, 1]
    anom_full = np.clip(
        (-iso_full.decision_function(iso_full_scaler.transform(X_full_test)) - low_f) / denom_f,
        0.0,
        1.0,
    )

    decisions: list[str] = []
    for i in range(len(X_full_test)):
        hist_cnt = int(meta_test.loc[i, "history_count"]) if "history_count" in meta_test else 10
        has_hist = bool(meta_test.loc[i, "has_sufficient_history"]) if "has_sufficient_history" in meta_test else True
        stab_val = meta_test.loc[i, "stability_score"] if "stability_score" in meta_test else None
        stab_score = None if pd.isna(stab_val) else float(stab_val)
        dev_score = float(meta_test.loc[i, "behavioural_deviation_score"]) if "behavioural_deviation_score" in meta_test else 0.0

        unc = uncertainty_est.estimate(
            calibrated_probability=float(p_rf_full[i]),
            per_model_probabilities={
                "random_forest": float(p_rf_full[i]),
                "logistic_regression": float(p_lr_full[i]),
            },
            anomaly_score=float(anom_full[i]),
            history_count=hist_cnt,
        )
        res = decision_engine.decide(
            fraud_probability=float(p_rf_full[i]),
            anomaly_score=float(anom_full[i]),
            behavioural_stability_score=stab_score,
            behavioural_deviation_score=dev_score,
            uncertainty_score=unc.uncertainty_score,
            has_sufficient_history=has_hist,
        )
        decisions.append(res.final_decision)

    t1 = time.perf_counter()
    lat4_ms = ((t1 - t0) * 1000.0) / max(len(X_full_test), 1)

    decisions_arr = np.array(decisions)
    y_auto_high = (decisions_arr == "HIGH RISK").astype(int)
    y_flagged_or_verify = np.isin(decisions_arr, ["HIGH RISK", "VERIFICATION REQUIRED"]).astype(int)
    verify_pct = round(float(np.mean(decisions_arr == "VERIFICATION REQUIRED") * 100.0), 2)

    m4 = _binary_metrics(y_test, y_auto_high, p_rf_full)
    catch_rate = round(float(recall_score(y_test, y_flagged_or_verify, zero_division=0)), 4)

    results.append(
        {
            "experiment_id": "EXP_4",
            "experiment_name": "Proposed (Stability + Uncertainty Control)",
            **m4,
            "verification_required_pct": verify_pct,
            "catch_rate_with_verification": catch_rate,
            "legit_shift_false_positive_rate": _subgroup_fpr(meta_test, y_test, y_auto_high, "legit_shifted"),
            "inference_latency_ms": round(lat4_ms, 4),
        }
    )

    exp_df = pd.DataFrame(results)
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)
    exp_df.to_csv(csv_output_path, index=False)

    return {
        "dataset_name": prepared.dataset_name,
        "train_size": int(split_idx),
        "test_size": int(n_total - split_idx),
        "test_fraud_count": int(np.sum(y_test == 1)),
        "csv_path": str(csv_output_path),
        "limitations": [
            "Results are measured on a chronological 70/30 split of the synthetic research dataset.",
            "EXP_4 precision/FPR reflect automated HIGH RISK blocks only, while catch_rate_with_verification measures frauds caught across both HIGH RISK and VERIFICATION REQUIRED.",
            "Synthetic fraud prevalence (~5-6%) is higher than real-world UPI fraud rates (<0.1%) to ensure stable metric estimation.",
        ],
        "experiments": results,
    }


def _subgroup_fpr(
    meta_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    pattern_tag: str,
) -> float:
    if "pattern_tag" not in meta_test.columns:
        return 0.0
    mask = (meta_test["pattern_tag"].to_numpy() == pattern_tag) & (y_test == 0)
    if not np.any(mask):
        return 0.0
    return round(float(np.mean(y_pred[mask] == 1)), 4)
