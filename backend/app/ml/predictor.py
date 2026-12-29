from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib
import numpy as np

from app.ml.explainer import explain_single_prediction


class FraudModelPredictor:
    """Loads a saved model bundle and produces calibrated probabilities, anomaly scores, and explanations."""

    def __init__(self, bundle: dict[str, Any], artifact_path: str | None = None) -> None:
        self.bundle = bundle
        self.artifact_path = artifact_path or bundle.get("artifact_path", "")

    @classmethod
    def from_file(cls, path: str | Path) -> "FraudModelPredictor":
        bundle = joblib.load(path)
        return cls(bundle=bundle, artifact_path=str(path))

    @property
    def version_tag(self) -> str:
        return str(self.bundle["version_tag"])

    @property
    def primary_model_name(self) -> str:
        return str(self.bundle["primary_model_name"])

    @property
    def feature_names(self) -> list[str]:
        return list(self.bundle["feature_names"])

    def predict(self, feature_vector: dict[str, float], include_explanations: bool = True) -> dict[str, Any]:
        x_vec = np.array(
            [[float(feature_vector.get(fname, 0.0)) for fname in self.feature_names]],
            dtype=float,
        )

        per_model_probs: dict[str, float] = {}
        for name, cal_model in self.bundle["calibrated_models"].items():
            prob = float(cal_model.predict_proba(x_vec)[0, 1])
            per_model_probs[name] = round(prob, 4)

        primary_name = self.primary_model_name
        calibrated_prob = per_model_probs[primary_name]

        uncal_prob = calibrated_prob
        raw_est = self.bundle.get("raw_estimators", {}).get(primary_name)
        if raw_est is not None and hasattr(raw_est, "predict_proba"):
            uncal_prob = round(float(raw_est.predict_proba(x_vec)[0, 1]), 4)

        # Isolation Forest anomaly score normalized to [0, 1]
        iso_scaler = self.bundle["isolation_scaler"]
        iso_forest = self.bundle["isolation_forest"]
        raw_anom = float(-iso_forest.decision_function(iso_scaler.transform(x_vec))[0])
        iso_low = float(self.bundle["iso_low"])
        iso_high = float(self.bundle["iso_high"])
        denom = max(iso_high - iso_low, 1e-6)
        anomaly_score = round(float(np.clip((raw_anom - iso_low) / denom, 0.0, 1.0)), 4)

        explanations = (
            explain_single_prediction(self.bundle, feature_vector, top_k=8)
            if include_explanations
            else []
        )

        return {
            "model_version": self.version_tag,
            "primary_model": primary_name,
            "fraud_probability": calibrated_prob,
            "uncalibrated_probability": uncal_prob,
            "per_model_probabilities": per_model_probs,
            "anomaly_score": anomaly_score,
            "feature_explanations": explanations,
        }
