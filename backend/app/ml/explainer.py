from __future__ import annotations

from typing import Any
import numpy as np

try:
    import shap  # type: ignore

    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

_TREE_EXPLAINER_CACHE: dict[int, Any] = {}


HUMAN_LABELS: dict[str, str] = {
    "log_amount": "Log Transaction Amount",
    "amount": "Transaction Amount",
    "hour_sin": "Time of Day (Sine)",
    "hour_cos": "Time of Day (Cosine)",
    "is_night_tx": "Late Night / Early Morning Indicator",
    "is_weekend": "Weekend Indicator",
    "tx_type_p2p": "P2P Transfer Type",
    "tx_type_merchant": "Merchant QR Payment Type",
    "tx_type_bill": "Bill Payment Type",
    "tx_type_bank_transfer": "Bank Transfer Type",
    "history_count": "Verified History Count",
    "has_sufficient_history": "Sufficient History Flag",
    "amount_deviation_z": "Amount Z-Score vs Baseline",
    "amount_ratio_to_hist_avg": "Amount Ratio vs Historical Average",
    "amount_ratio_to_medium_median": "Amount Ratio vs Medium-Term Median",
    "frequency_deviation": "Transaction Frequency Deviation",
    "time_of_day_deviation": "Time-of-Day Deviation",
    "is_new_receiver": "New Receiver Indicator",
    "is_new_device": "New Device Indicator",
    "is_new_location": "New Location Indicator",
    "recent_vs_longterm_spend_diff": "Recent vs Long-Term Spend Shift",
    "hours_since_last_tx": "Hours Since Last Transaction",
    "behavioural_deviation_score": "Composite Behavioural Deviation",
    "stability_score_imputed": "Behavioural Stability Score",
}


def explain_single_prediction(
    model_bundle: dict[str, Any],
    feature_vector: dict[str, float],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """
    Generate local feature explanations for a single transaction.
    Uses SHAP TreeExplainer when `shap` is installed and a tree estimator is available;
    otherwise uses baseline-perturbation attribution on the calibrated primary
    classifier so explanations remain faithful to the active model.
    """
    feature_names: list[str] = model_bundle["feature_names"]
    x_vec = np.array([[float(feature_vector.get(f, 0.0)) for f in feature_names]], dtype=float)
    baseline_vec = np.array(
        [model_bundle.get("feature_medians", [0.0] * len(feature_names))], dtype=float
    )

    primary_name = model_bundle["primary_model_name"]
    raw_estimators = model_bundle.get("raw_estimators", {})
    calibrated_models = model_bundle["calibrated_models"]

    # Attempt SHAP if installed and a tree model is primary
    if SHAP_AVAILABLE and primary_name in raw_estimators and primary_name in ("random_forest", "xgboost"):
        try:
            est = raw_estimators[primary_name]
            est_id = id(est)
            explainer = _TREE_EXPLAINER_CACHE.get(est_id)
            if explainer is None:
                explainer = shap.TreeExplainer(est)
                _TREE_EXPLAINER_CACHE[est_id] = explainer
            shap_vals = explainer.shap_values(x_vec)
            if isinstance(shap_vals, list):
                vals = np.asarray(shap_vals[-1])[0]
            elif getattr(shap_vals, "ndim", 0) == 3:
                vals = shap_vals[0, :, 1]
            else:
                vals = np.asarray(shap_vals)[0]

            ranked = sorted(
                zip(feature_names, x_vec[0], vals),
                key=lambda item: abs(float(item[2])),
                reverse=True,
            )[:top_k]
            return [
                {
                    "feature": fname,
                    "label": HUMAN_LABELS.get(fname, fname),
                    "value": round(float(val), 4),
                    "contribution": round(float(contrib), 4),
                    "direction": "increases_risk" if contrib > 0 else "decreases_risk",
                    "method": "shap_tree",
                }
                for fname, val, contrib in ranked
            ]
        except Exception:
            pass

    # Faithful local perturbation attribution against training medians
    primary_model = calibrated_models[primary_name]
    base_prob = float(primary_model.predict_proba(x_vec)[0, 1])

    contributions: list[tuple[str, float, float]] = []
    for idx, fname in enumerate(feature_names):
        perturbed = x_vec.copy()
        perturbed[0, idx] = baseline_vec[0, idx]
        p_without = float(primary_model.predict_proba(perturbed)[0, 1])
        contrib = base_prob - p_without
        contributions.append((fname, float(x_vec[0, idx]), contrib))

    ranked = sorted(contributions, key=lambda item: abs(item[2]), reverse=True)[:top_k]
    return [
        {
            "feature": fname,
            "label": HUMAN_LABELS.get(fname, fname),
            "value": round(val, 4),
            "contribution": round(contrib, 4),
            "direction": "increases_risk" if contrib >= 0 else "decreases_risk",
            "method": "baseline_perturbation",
        }
        for fname, val, contrib in ranked
    ]


def compute_global_feature_importance(model_bundle: dict[str, Any], top_k: int = 12) -> list[dict[str, Any]]:
    feature_names: list[str] = model_bundle["feature_names"]
    raw_estimators = model_bundle.get("raw_estimators", {})
    primary_name = model_bundle["primary_model_name"]

    importances: np.ndarray | None = None
    est = raw_estimators.get(primary_name)
    if est is not None and hasattr(est, "feature_importances_"):
        importances = np.asarray(est.feature_importances_, dtype=float)
    elif "random_forest" in raw_estimators and hasattr(raw_estimators["random_forest"], "feature_importances_"):
        importances = np.asarray(raw_estimators["random_forest"].feature_importances_, dtype=float)
    elif "logistic_regression" in raw_estimators:
        lr = raw_estimators["logistic_regression"]
        if hasattr(lr, "named_steps") and "clf" in lr.named_steps:
            importances = np.abs(lr.named_steps["clf"].coef_[0])

    if importances is None:
        return []

    total = float(np.sum(importances)) or 1.0
    norm = importances / total
    ranked = sorted(zip(feature_names, norm), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [
        {
            "feature": fname,
            "label": HUMAN_LABELS.get(fname, fname),
            "importance": round(float(imp), 4),
        }
        for fname, imp in ranked
    ]
