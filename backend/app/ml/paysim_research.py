from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.trainer import (
    XGBOOST_AVAILABLE,
    XGBClassifier,
    _training_only_rebalance,
    compute_classification_metrics,
)
from app.ml.uncertainty import UncertaintyEstimator
from app.decision.engine import DecisionControlEngine


PAYSIM_REQUIRED_COLUMNS = {
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
}

PAYSIM_EXCLUDED_LEAKAGE_COLUMNS = [
    "newbalanceOrig",
    "newbalanceOrg",
    "newbalanceDest",
    "isFlaggedFraud",
]

PAYSIM_BASELINE_FEATURES = [
    "log_amount",
    "amount",
    "hour_sin",
    "hour_cos",
    "is_night_tx",
    "type_payment",
    "type_transfer",
    "type_cash_out",
    "type_cash_in",
    "type_debit",
    "is_merchant_dest",
]

PAYSIM_CONTEXT_FEATURES = PAYSIM_BASELINE_FEATURES + [
    "log_oldbalance_org",
    "log_oldbalance_dest",
    "amount_to_oldbalance_org_ratio",
    "is_zero_oldbalance_orig",
    "is_zero_oldbalance_dest",
    "orig_prior_count",
    "orig_amount_ratio",
    "dest_prior_count",
    "dest_amount_ratio",
    "dest_recent_velocity",
]


def find_paysim_csv(datasets_dir: Path) -> Path | None:
    candidates = [
        datasets_dir / "PS_20174392719_1491204439457_log.csv",
        datasets_dir / "paysim.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    for p in sorted(datasets_dir.glob("PS_*.csv")):
        return p
    for p in sorted(datasets_dir.glob("*paysim*.csv")):
        return p
    return None


def run_paysim_eda_and_cleaning(csv_path: Path, chunksize: int = 500_000) -> dict[str, Any]:
    """
    Streams the full PaySim CSV to compute exact dataset statistics, data cleaning
    counts, class imbalance ratios, transaction-type breakdown, and sender/receiver
    repeat-history density (documenting sparse originator history limitations).
    """
    total_raw_rows = 0
    invalid_amount_rows = 0
    missing_counts: Counter[str] = Counter()
    type_total: Counter[str] = Counter()
    type_fraud: Counter[str] = Counter()
    orig_counts: Counter[str] = Counter()
    dest_counts: Counter[str] = Counter()
    step_min = 10**9
    step_max = -1
    amount_sum = 0.0
    fraud_amount_sum = 0.0
    clean_rows = 0
    clean_fraud = 0
    is_step_monotonic = True
    prev_step = -1

    use_cols = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "nameDest",
        "oldbalanceDest",
        "isFraud",
    ]
    for chunk in pd.read_csv(csv_path, chunksize=chunksize, usecols=use_cols):
        total_raw_rows += len(chunk)
        for col, cnt in chunk.isna().sum().items():
            missing_counts[col] += int(cnt)

        # Verify step chronological monotonicity
        chunk_steps = chunk["step"].to_numpy()
        if len(chunk_steps) > 0:
            if int(chunk_steps[0]) < prev_step or bool(np.any(np.diff(chunk_steps) < 0)):
                is_step_monotonic = False
            prev_step = int(chunk_steps[-1])

        valid_mask = chunk["amount"].notna() & (chunk["amount"] > 0) & chunk["isFraud"].isin([0, 1])
        invalid_amount_rows += int((~valid_mask).sum())
        clean = chunk.loc[valid_mask]

        clean_rows += len(clean)
        fraud_mask = clean["isFraud"] == 1
        clean_fraud += int(fraud_mask.sum())
        amount_sum += float(clean["amount"].sum())
        fraud_amount_sum += float(clean.loc[fraud_mask, "amount"].sum())

        step_min = min(step_min, int(clean["step"].min()))
        step_max = max(step_max, int(clean["step"].max()))

        for t_name, grp in clean.groupby("type"):
            type_total[str(t_name)] += len(grp)
            type_fraud[str(t_name)] += int(grp["isFraud"].sum())

        orig_counts.update(clean["nameOrig"].astype(str).values)
        dest_counts.update(clean["nameDest"].astype(str).values)

    orig_ge2 = sum(1 for v in orig_counts.values() if v >= 2)
    orig_ge5 = sum(1 for v in orig_counts.values() if v >= 5)
    dest_ge2 = sum(1 for v in dest_counts.values() if v >= 2)
    dest_ge5 = sum(1 for v in dest_counts.values() if v >= 5)

    type_breakdown = [
        {
            "type": t,
            "total_count": int(type_total[t]),
            "fraud_count": int(type_fraud[t]),
            "fraud_rate_pct": round((type_fraud[t] / max(type_total[t], 1)) * 100.0, 4),
        }
        for t in sorted(type_total.keys())
    ]

    return {
        "dataset_file": csv_path.name,
        "dataset_size_mb": round(csv_path.stat().st_size / (1024 * 1024), 2),
        "total_raw_rows": int(total_raw_rows),
        "cleaned_rows": int(clean_rows),
        "dropped_invalid_rows": int(invalid_amount_rows),
        "missing_values": {k: int(v) for k, v in missing_counts.items()},
        "is_step_chronological": is_step_monotonic,
        "step_min": int(step_min),
        "step_max": int(step_max),
        "duration_days": round((step_max - step_min + 1) / 24.0, 1),
        "total_fraud": int(clean_fraud),
        "total_legitimate": int(clean_rows - clean_fraud),
        "fraud_rate_pct": round((clean_fraud / max(clean_rows, 1)) * 100.0, 4),
        "mean_tx_amount": round(amount_sum / max(clean_rows, 1), 2),
        "mean_fraud_amount": round(fraud_amount_sum / max(clean_fraud, 1), 2),
        "unique_originators": len(orig_counts),
        "originators_with_ge2_tx": int(orig_ge2),
        "originators_with_ge5_tx": int(orig_ge5),
        "unique_destinations": len(dest_counts),
        "destinations_with_ge2_tx": int(dest_ge2),
        "destinations_with_ge5_tx": int(dest_ge5),
        "type_breakdown": type_breakdown,
        "excluded_leakage_columns": PAYSIM_EXCLUDED_LEAKAGE_COLUMNS,
        "limitations": [
            "PaySim originators (nameOrig) are overwhelmingly single-use: 0 originators have >=5 transactions, so multi-window sender stability cannot activate on PaySim sender IDs.",
            "PaySim fraud occurs exclusively in TRANSFER and CASH_OUT transactions; PAYMENT, CASH_IN, and DEBIT contain zero fraud labels.",
            "Post-transaction balance columns (newbalanceOrg, newbalanceDest) and rule-flag column (isFlaggedFraud) are strictly excluded to prevent target leakage.",
            "PaySim is a simulated mobile-money log (2017 schema) without device_id, IP, or geolocation fields.",
        ],
    }


def _featurize_paysim_step_batch(
    batch_df: pd.DataFrame,
    orig_state: dict[str, tuple[int, float]],
    dest_state: dict[str, tuple[int, float, int, int]],
) -> np.ndarray:
    """
    Vectorized + strictly step-lagged (< current_step) feature builder for PaySim.
    All historical lookup dictionaries reflect ONLY prior non-fraud steps before
    the current step batch, eliminating intra-step and post-transaction leakage.
    """
    steps = batch_df["step"].to_numpy(dtype=np.int64)
    amounts = batch_df["amount"].to_numpy(dtype=np.float64)
    old_org = batch_df["oldbalanceOrg"].to_numpy(dtype=np.float64)
    old_dest = batch_df["oldbalanceDest"].to_numpy(dtype=np.float64)
    types = batch_df["type"].astype(str).to_numpy()
    origs = batch_df["nameOrig"].astype(str).to_numpy()
    dests = batch_df["nameDest"].astype(str).to_numpy()

    n = len(batch_df)
    X = np.zeros((n, len(PAYSIM_CONTEXT_FEATURES)), dtype=np.float32)

    hours = steps % 24
    angles = 2.0 * np.pi * (hours / 24.0)

    X[:, 0] = np.log1p(np.maximum(0.0, amounts))
    X[:, 1] = amounts
    X[:, 2] = np.sin(angles)
    X[:, 3] = np.cos(angles)
    X[:, 4] = ((hours < 6) | (hours >= 23)).astype(np.float32)
    X[:, 5] = (types == "PAYMENT").astype(np.float32)
    X[:, 6] = (types == "TRANSFER").astype(np.float32)
    X[:, 7] = (types == "CASH_OUT").astype(np.float32)
    X[:, 8] = (types == "CASH_IN").astype(np.float32)
    X[:, 9] = (types == "DEBIT").astype(np.float32)
    is_merch = np.fromiter(
        (1.0 if d.startswith("M") else 0.0 for d in dests),
        dtype=np.float32,
        count=n,
    )
    X[:, 10] = is_merch

    # Pre-transaction balance features (strictly oldbalance*, never newbalance*)
    X[:, 11] = np.log1p(np.maximum(0.0, old_org))
    X[:, 12] = np.log1p(np.maximum(0.0, old_dest))
    X[:, 13] = np.minimum(50.0, amounts / np.maximum(old_org, 1.0))
    X[:, 14] = (old_org <= 0.0).astype(np.float32)
    X[:, 15] = (old_dest <= 0.0).astype(np.float32)

    # Strictly pre-step historical context features
    orig_cnt_col = np.zeros(n, dtype=np.float32)
    orig_rat_col = np.ones(n, dtype=np.float32)
    dest_cnt_col = np.zeros(n, dtype=np.float32)
    dest_rat_col = np.ones(n, dtype=np.float32)
    dest_vel_col = np.zeros(n, dtype=np.float32)

    for i in range(n):
        o_rec = orig_state.get(origs[i])
        if o_rec is not None:
            oc, osum = o_rec
            orig_cnt_col[i] = float(oc)
            orig_rat_col[i] = min(50.0, amounts[i] / max(osum / oc, 1.0))

        if is_merch[i] < 0.5:
            d_rec = dest_state.get(dests[i])
            if d_rec is not None:
                dc, dsum, last_s, last_cnt = d_rec
                dest_cnt_col[i] = float(dc)
                dest_rat_col[i] = min(50.0, amounts[i] / max(dsum / dc, 1.0))
                if (steps[i] - last_s) <= 24:
                    dest_vel_col[i] = float(last_cnt)

    X[:, 16] = orig_cnt_col
    X[:, 17] = orig_rat_col
    X[:, 18] = dest_cnt_col
    X[:, 19] = dest_rat_col
    X[:, 20] = dest_vel_col
    return X


def _update_paysim_histories(
    batch_df: pd.DataFrame,
    orig_state: dict[str, tuple[int, float]],
    dest_state: dict[str, tuple[int, float, int, int]],
) -> None:
    """Update prior state dictionaries using non-fraud rows only after step evaluation."""
    legit = batch_df[batch_df["isFraud"] == 0]
    if legit.empty:
        return
    steps = legit["step"].to_numpy(dtype=np.int64)
    amounts = legit["amount"].to_numpy(dtype=np.float64)
    origs = legit["nameOrig"].astype(str).to_numpy()
    dests = legit["nameDest"].astype(str).to_numpy()

    for i in range(len(legit)):
        o_id = origs[i]
        o_prev = orig_state.get(o_id)
        if o_prev is None:
            orig_state[o_id] = (1, float(amounts[i]))
        else:
            orig_state[o_id] = (o_prev[0] + 1, o_prev[1] + float(amounts[i]))

        d_id = dests[i]
        if not d_id.startswith("M"):
            s_cur = int(steps[i])
            d_prev = dest_state.get(d_id)
            if d_prev is None:
                dest_state[d_id] = (1, float(amounts[i]), s_cur, 1)
            else:
                dc, dsum, prev_s, prev_rcnt = d_prev
                new_rcnt = (prev_rcnt + 1) if (s_cur - prev_s) <= 24 else 1
                dest_state[d_id] = (dc + 1, dsum + float(amounts[i]), s_cur, new_rcnt)


def run_paysim_chronological_training(
    csv_path: Path,
    trained_models_dir: Path,
    eda_output_path: Path,
    eval_output_path: Path,
    train_step_end: int = 440,
    val_step_end: int = 595,
    max_train_negatives: int = 120_000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Executes full Phase 4 PaySim workflow:
    1. Full-dataset EDA & cleaning across all ~6.36M rows.
    2. Chronological Train (step <= 440) / Validation (440 < step <= 595) / Test (step > 595) splits.
    3. Training-only class imbalance handling on Train split; true natural prevalence preserved on Val and Test.
    4. Trains & compares Baseline models (transaction-only features) vs Proposed Context-Aware models
       (pre-tx balances + leak-free historical origin/destination context + uncertainty decision control)
       across Logistic Regression, Random Forest, XGBoost, and Isolation Forest.
    5. Persists compact model bundle (`paysim_bundle_v1.joblib`) and evaluation JSON reports.
    """
    t_start = time.perf_counter()
    eda = run_paysim_eda_and_cleaning(csv_path)
    eda_output_path.parent.mkdir(parents=True, exist_ok=True)
    eda_output_path.write_text(json.dumps(eda, indent=2), encoding="utf-8")

    rng = np.random.default_rng(seed)
    orig_state: dict[str, tuple[int, float]] = {}
    dest_state: dict[str, tuple[int, float, int, int]] = {}

    X_train_parts: list[np.ndarray] = []
    y_train_parts: list[np.ndarray] = []
    X_val_parts: list[np.ndarray] = []
    y_val_parts: list[np.ndarray] = []
    X_test_parts: list[np.ndarray] = []
    y_test_parts: list[np.ndarray] = []

    train_total_rows = 0
    train_total_fraud = 0
    val_total_rows = 0
    val_total_fraud = 0
    test_total_rows = 0
    test_total_fraud = 0

    # Estimate sampling rate for majority negatives in Train split only (~3.8M rows -> 120k neg)
    neg_keep_prob = min(1.0, max_train_negatives / 3_800_000.0)

    use_cols = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "nameDest",
        "oldbalanceDest",
        "isFraud",
    ]
    # Process in chunks; group by step boundaries so intra-step transactions never leak into each other
    carry_df: pd.DataFrame | None = None
    for chunk in pd.read_csv(csv_path, chunksize=400_000, usecols=use_cols):
        valid_mask = chunk["amount"].notna() & (chunk["amount"] > 0) & chunk["isFraud"].isin([0, 1])
        clean = chunk.loc[valid_mask]
        if carry_df is not None and not carry_df.empty:
            clean = pd.concat([carry_df, clean], ignore_index=True)

        if clean.empty:
            continue

        last_step = int(clean["step"].iloc[-1])
        # Hold the last partial step for the next chunk unless we're at the tail
        split_mask = clean["step"] < last_step
        if bool(split_mask.any()):
            proc_df = clean.loc[split_mask].reset_index(drop=True)
            carry_df = clean.loc[~split_mask].reset_index(drop=True)
        else:
            proc_df = clean.reset_index(drop=True)
            carry_df = None

        _process_step_grouped_df(
            proc_df,
            orig_state,
            dest_state,
            train_step_end,
            val_step_end,
            neg_keep_prob,
            rng,
            X_train_parts,
            y_train_parts,
            X_val_parts,
            y_val_parts,
            X_test_parts,
            y_test_parts,
        )
        # Track raw counts
        tr_m = proc_df["step"] <= train_step_end
        va_m = (proc_df["step"] > train_step_end) & (proc_df["step"] <= val_step_end)
        te_m = proc_df["step"] > val_step_end
        train_total_rows += int(tr_m.sum())
        train_total_fraud += int(proc_df.loc[tr_m, "isFraud"].sum())
        val_total_rows += int(va_m.sum())
        val_total_fraud += int(proc_df.loc[va_m, "isFraud"].sum())
        test_total_rows += int(te_m.sum())
        test_total_fraud += int(proc_df.loc[te_m, "isFraud"].sum())

    if carry_df is not None and not carry_df.empty:
        _process_step_grouped_df(
            carry_df,
            orig_state,
            dest_state,
            train_step_end,
            val_step_end,
            neg_keep_prob,
            rng,
            X_train_parts,
            y_train_parts,
            X_val_parts,
            y_val_parts,
            X_test_parts,
            y_test_parts,
        )
        tr_m = carry_df["step"] <= train_step_end
        va_m = (carry_df["step"] > train_step_end) & (carry_df["step"] <= val_step_end)
        te_m = carry_df["step"] > val_step_end
        train_total_rows += int(tr_m.sum())
        train_total_fraud += int(carry_df.loc[tr_m, "isFraud"].sum())
        val_total_rows += int(va_m.sum())
        val_total_fraud += int(carry_df.loc[va_m, "isFraud"].sum())
        test_total_rows += int(te_m.sum())
        test_total_fraud += int(carry_df.loc[te_m, "isFraud"].sum())

    X_train_raw = np.vstack(X_train_parts)
    y_train_raw = np.concatenate(y_train_parts)
    X_val = np.vstack(X_val_parts)
    y_val = np.concatenate(y_val_parts)
    X_test = np.vstack(X_test_parts)
    y_test = np.concatenate(y_test_parts)

    # Free historical lookup dictionaries immediately to keep memory low
    orig_state.clear()
    dest_state.clear()

    n_base = len(PAYSIM_BASELINE_FEATURES)
    X_train_bal, y_train_bal = _training_only_rebalance(
        X_train_raw, y_train_raw, target_pos_ratio=0.18, seed=seed
    )

    # --- Train Baseline Models (11 transaction-only features) ---
    baseline_results: dict[str, Any] = {}
    Xb_tr = X_train_bal[:, :n_base]
    Xb_val = X_val[:, :n_base]
    Xb_te = X_test[:, :n_base]

    lr_base_raw = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)),
        ]
    ).fit(Xb_tr, y_train_bal)
    lr_base_cal = CalibratedClassifierCV(FrozenEstimator(lr_base_raw), method="sigmoid").fit(Xb_val, y_val)
    baseline_results["logistic_regression"] = _eval_split_pair(lr_base_cal, Xb_val, y_val, Xb_te, y_test)

    rf_base_raw = RandomForestClassifier(
        n_estimators=90,
        max_depth=11,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    ).fit(Xb_tr, y_train_bal)
    rf_base_cal = CalibratedClassifierCV(FrozenEstimator(rf_base_raw), method="sigmoid").fit(Xb_val, y_val)
    baseline_results["random_forest"] = _eval_split_pair(rf_base_cal, Xb_val, y_val, Xb_te, y_test)

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        neg_cnt = max(1, int(np.sum(y_train_raw == 0)))
        pos_cnt = max(1, int(np.sum(y_train_raw == 1)))
        xgb_base_raw = XGBClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=neg_cnt / float(pos_cnt),
            eval_metric="logloss",
            n_jobs=1,
            random_state=seed,
        ).fit(X_train_raw[:, :n_base], y_train_raw)
        xgb_base_cal = CalibratedClassifierCV(FrozenEstimator(xgb_base_raw), method="sigmoid").fit(Xb_val, y_val)
        baseline_results["xgboost"] = _eval_split_pair(xgb_base_cal, Xb_val, y_val, Xb_te, y_test)

    # --- Train Proposed Context-Aware Models (21 leak-free pre-tx + historical context features) ---
    context_results: dict[str, Any] = {}
    calibrated_models: dict[str, Any] = {}
    raw_estimators: dict[str, Any] = {}

    lr_ctx_raw = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)),
        ]
    ).fit(X_train_bal, y_train_bal)
    lr_ctx_cal = CalibratedClassifierCV(FrozenEstimator(lr_ctx_raw), method="sigmoid").fit(X_val, y_val)
    calibrated_models["logistic_regression"] = lr_ctx_cal
    raw_estimators["logistic_regression"] = lr_ctx_raw
    context_results["logistic_regression"] = _eval_split_pair(lr_ctx_cal, X_val, y_val, X_test, y_test)

    rf_ctx_raw = RandomForestClassifier(
        n_estimators=110,
        max_depth=12,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    ).fit(X_train_bal, y_train_bal)
    rf_ctx_cal = CalibratedClassifierCV(FrozenEstimator(rf_ctx_raw), method="sigmoid").fit(X_val, y_val)
    calibrated_models["random_forest"] = rf_ctx_cal
    raw_estimators["random_forest"] = rf_ctx_raw
    context_results["random_forest"] = _eval_split_pair(rf_ctx_cal, X_val, y_val, X_test, y_test)

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        neg_cnt = max(1, int(np.sum(y_train_raw == 0)))
        pos_cnt = max(1, int(np.sum(y_train_raw == 1)))
        xgb_ctx_raw = XGBClassifier(
            n_estimators=140,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=neg_cnt / float(pos_cnt),
            eval_metric="logloss",
            n_jobs=1,
            random_state=seed,
        ).fit(X_train_raw, y_train_raw)
        xgb_ctx_cal = CalibratedClassifierCV(FrozenEstimator(xgb_ctx_raw), method="sigmoid").fit(X_val, y_val)
        calibrated_models["xgboost"] = xgb_ctx_cal
        raw_estimators["xgboost"] = xgb_ctx_raw
        context_results["xgboost"] = _eval_split_pair(xgb_ctx_cal, X_val, y_val, X_test, y_test)

    # Isolation Forest fitted strictly on training non-fraud samples
    X_train_legit = X_train_raw[y_train_raw == 0]
    iso_scaler = StandardScaler().fit(X_train_legit)
    iso_forest = IsolationForest(
        n_estimators=120,
        contamination=0.01,
        random_state=seed,
        n_jobs=1,
    ).fit(iso_scaler.transform(X_train_legit))

    raw_train_scores = -iso_forest.decision_function(iso_scaler.transform(X_train_legit))
    iso_low = float(np.percentile(raw_train_scores, 5))
    iso_high = float(np.percentile(raw_train_scores, 99.5))
    iso_denom = max(iso_high - iso_low, 1e-6)

    # Evaluate Isolation Forest standalone anomaly detection on held-out Test split
    anom_test = _predict_anomaly_chunked(iso_forest, iso_scaler, X_test, iso_low, iso_denom)
    iso_test_metrics = compute_classification_metrics(y_test, anom_test, threshold=0.72)

    # Select best context-aware supervised model by Validation PR-AUC
    best_model_name = max(
        context_results.keys(),
        key=lambda k: context_results[k]["validation"]["pr_auc"],
    )

    # Evaluate Proposed Uncertainty + Decision Control on Test split
    test_probs_by_model = {
        m_name: _predict_proba_chunked(cal_m, X_test)
        for m_name, cal_m in calibrated_models.items()
    }
    primary_test_probs = test_probs_by_model[best_model_name]
    decision_control_metrics = _evaluate_paysim_decision_control(
        y_test=y_test,
        primary_probs=primary_test_probs,
        per_model_probs=test_probs_by_model,
        anom_scores=anom_test,
        orig_prior_counts=X_test[:, 16],
    )

    # Feature importance of primary context model
    primary_raw = raw_estimators[best_model_name]
    global_importance = []
    if hasattr(primary_raw, "feature_importances_"):
        imps = np.asarray(primary_raw.feature_importances_, dtype=float)
        total_imp = float(np.sum(imps)) or 1.0
        global_importance = [
            {"feature": f, "importance": round(float(v / total_imp), 4)}
            for f, v in sorted(zip(PAYSIM_CONTEXT_FEATURES, imps), key=lambda kv: -kv[1])[:12]
        ]

    # Save compact compressed model bundle
    trained_models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = trained_models_dir / "paysim_bundle_v1.joblib"
    bundle = {
        "version_tag": "paysim_v1",
        "dataset_name": "paysim",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "primary_model_name": best_model_name,
        "feature_names": PAYSIM_CONTEXT_FEATURES,
        "baseline_feature_names": PAYSIM_BASELINE_FEATURES,
        "calibrated_models": calibrated_models,
        "raw_estimators": raw_estimators,
        "isolation_scaler": iso_scaler,
        "isolation_forest": iso_forest,
        "iso_low": iso_low,
        "iso_high": iso_high,
    }
    joblib.dump(bundle, bundle_path, compress=3)
    bundle_size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    report = {
        "dataset_name": "paysim",
        "dataset_file": csv_path.name,
        "version_tag": "paysim_v1",
        "primary_model_name": best_model_name,
        "bundle_path": str(bundle_path),
        "bundle_size_mb": bundle_size_mb,
        "training_duration_sec": elapsed_sec,
        "splits": {
            "chronological_rule": f"Train: step 1..{train_step_end} | Validation: step {train_step_end + 1}..{val_step_end} | Test: step {val_step_end + 1}..{eda['step_max']}",
            "train_raw_rows_in_window": train_total_rows,
            "train_fraud_count": train_total_fraud,
            "train_sampled_fit_rows": int(len(X_train_raw)),
            "train_balanced_fit_rows": int(len(X_train_bal)),
            "validation_rows": int(len(X_val)),
            "validation_fraud_count": int(np.sum(y_val == 1)),
            "test_rows": int(len(X_test)),
            "test_fraud_count": int(np.sum(y_test == 1)),
        },
        "eda_summary": eda,
        "baseline_models": baseline_results,
        "context_aware_models": context_results,
        "isolation_forest_test": iso_test_metrics,
        "proposed_decision_control_test": decision_control_metrics,
        "global_feature_importance": global_importance,
    }
    eval_output_path.parent.mkdir(parents=True, exist_ok=True)
    eval_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _process_step_grouped_df(
    df: pd.DataFrame,
    orig_state: dict[str, tuple[int, float]],
    dest_state: dict[str, tuple[int, float, int, int]],
    train_step_end: int,
    val_step_end: int,
    neg_keep_prob: float,
    rng: np.random.Generator,
    X_train_parts: list[np.ndarray],
    y_train_parts: list[np.ndarray],
    X_val_parts: list[np.ndarray],
    y_val_parts: list[np.ndarray],
    X_test_parts: list[np.ndarray],
    y_test_parts: list[np.ndarray],
) -> None:
    """Featurize chunk step-by-step so `step < current_step` holds strictly."""
    if df.empty:
        return

    # Featurize batch in step groups for strict temporal order
    for _, step_df in df.groupby("step", sort=True):
        s_val = int(step_df["step"].iloc[0])
        X_step = _featurize_paysim_step_batch(step_df, orig_state, dest_state)
        y_step = step_df["isFraud"].to_numpy(dtype=np.int32)

        if s_val <= train_step_end:
            keep = (y_step == 1) | (rng.random(len(y_step)) < neg_keep_prob)
            if np.any(keep):
                X_train_parts.append(X_step[keep])
                y_train_parts.append(y_step[keep])
        elif s_val <= val_step_end:
            X_val_parts.append(X_step)
            y_val_parts.append(y_step)
        else:
            X_test_parts.append(X_step)
            y_test_parts.append(y_step)

        _update_paysim_histories(step_df, orig_state, dest_state)


def _predict_proba_chunked(model: Any, X: np.ndarray, chunk_size: int = 100_000) -> np.ndarray:
    if len(X) <= chunk_size:
        return model.predict_proba(X)[:, 1]
    parts = [
        model.predict_proba(X[i : i + chunk_size])[:, 1]
        for i in range(0, len(X), chunk_size)
    ]
    return np.concatenate(parts)


def _predict_anomaly_chunked(
    iso_forest: IsolationForest,
    iso_scaler: StandardScaler,
    X: np.ndarray,
    iso_low: float,
    iso_denom: float,
    chunk_size: int = 100_000,
) -> np.ndarray:
    parts = []
    for i in range(0, len(X), chunk_size):
        raw = -iso_forest.decision_function(iso_scaler.transform(X[i : i + chunk_size]))
        parts.append(np.clip((raw - iso_low) / iso_denom, 0.0, 1.0))
    return np.concatenate(parts)


def _eval_split_pair(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    val_prob = _predict_proba_chunked(model, X_val)
    test_prob = _predict_proba_chunked(model, X_test)
    return {
        "validation": compute_classification_metrics(y_val, val_prob, threshold=0.50),
        "test": compute_classification_metrics(y_test, test_prob, threshold=0.50),
    }


def _evaluate_paysim_decision_control(
    y_test: np.ndarray,
    primary_probs: np.ndarray,
    per_model_probs: dict[str, np.ndarray],
    anom_scores: np.ndarray,
    orig_prior_counts: np.ndarray,
) -> dict[str, Any]:
    """
    Evaluates the Uncertainty + Decision Control layer on the held-out PaySim Test split.
    Since PaySim senders are overwhelmingly sparse (`orig_prior_counts == 0`), we run the
    uncertainty and decision control policy cleanly over calibrated probs, model spread,
    and Isolation Forest anomaly scores.
    """
    uncertainty_est = UncertaintyEstimator()
    decision_engine = DecisionControlEngine()

    n = len(y_test)
    decisions = np.empty(n, dtype=object)
    model_names = list(per_model_probs.keys())

    # Vectorized pre-filter: rows with very low prob (< 0.15) and low anomaly (< 0.70) and low model spread (< 0.15)
    # resolve deterministically to LOW RISK without per-row Python object overhead (~1.2M rows fast!).
    prob_stack = np.vstack([per_model_probs[m] for m in model_names])
    spread = np.max(prob_stack, axis=0) - np.min(prob_stack, axis=0)
    trivial_low = (primary_probs < 0.15) & (anom_scores < 0.70) & (spread < 0.15)
    decisions[trivial_low] = "LOW RISK"

    eval_indices = np.where(~trivial_low)[0]
    for idx in eval_indices:
        p = float(primary_probs[idx])
        per_m = {m: float(per_model_probs[m][idx]) for m in model_names}
        anom = float(anom_scores[idx])
        hist_cnt = int(orig_prior_counts[idx])
        unc = uncertainty_est.estimate(
            calibrated_probability=p,
            per_model_probabilities=per_m,
            anomaly_score=anom,
            history_count=hist_cnt,
            min_sufficient_history=5,
        )
        res = decision_engine.decide(
            fraud_probability=p,
            anomaly_score=anom,
            behavioural_stability_score=None,
            behavioural_deviation_score=0.0,
            uncertainty_score=unc.uncertainty_score,
            has_sufficient_history=hist_cnt >= 5,
        )
        decisions[idx] = res.final_decision

    y_auto_high = (decisions == "HIGH RISK").astype(int)
    y_flagged_or_verify = np.isin(decisions, ["HIGH RISK", "VERIFICATION REQUIRED"]).astype(int)
    auto_metrics = compute_classification_metrics(y_test, primary_probs, threshold=0.50)
    # Override binary precision/recall/f1/confusion with automated HIGH RISK policy decisions
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    tn, fp, fn, tp = confusion_matrix(y_test, y_auto_high, labels=[0, 1]).ravel()
    catch_with_verify = float(recall_score(y_test, y_flagged_or_verify, zero_division=0))
    verify_pct = float(np.mean(decisions == "VERIFICATION REQUIRED") * 100.0)
    high_pct = float(np.mean(decisions == "HIGH RISK") * 100.0)
    low_pct = float(np.mean(decisions == "LOW RISK") * 100.0)

    return {
        "roc_auc": auto_metrics["roc_auc"],
        "pr_auc": auto_metrics["pr_auc"],
        "automated_high_risk": {
            "precision": round(float(precision_score(y_test, y_auto_high, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_auto_high, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_auto_high, zero_division=0)), 4),
            "fpr": round(float(fp / max(fp + tn, 1)), 6),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "catch_rate_with_verification": round(catch_with_verify, 4),
        "decision_distribution_pct": {
            "LOW RISK": round(low_pct, 2),
            "VERIFICATION REQUIRED": round(verify_pct, 2),
            "HIGH RISK": round(high_pct, 2),
        },
        "evaluated_non_trivial_rows": int(len(eval_indices)),
    }
