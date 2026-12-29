from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import statistics
from typing import Any


@dataclass
class UncertaintyConfig:
    decision_threshold: float = 0.50
    margin_band: float = 0.30
    disagreement_scale: float = 0.45
    weight_probability_entropy: float = 0.45
    weight_model_disagreement: float = 0.30
    weight_history_sparsity: float = 0.15
    weight_ood_novelty: float = 0.10
    low_threshold: float = 0.30
    high_threshold: float = 0.52


@dataclass
class UncertaintyEstimate:
    fraud_probability: float
    uncertainty_score: float
    confidence_score: float
    uncertainty_level: str  # LOW, MODERATE, HIGH
    model_agreement: float
    model_std: float
    model_spread: float
    margin_distance: float
    uncertainty_reasons: list[str]
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class UncertaintyEstimator:
    """
    Separates prediction confidence/uncertainty from the fraud probability itself.

    Combines:
    1. Calibrated probability entropy and proximity to the decision boundary.
    2. Disagreement across heterogeneous classifiers (Logistic Regression,
       Random Forest, and XGBoost when installed).
    3. Epistemic sparsity (insufficient customer behavioural history).
    4. Out-of-distribution tension (high Isolation Forest anomaly while supervised
       probability stays low/moderate).
    """

    def __init__(self, config: UncertaintyConfig | None = None) -> None:
        self.config = config or UncertaintyConfig()

    def estimate(
        self,
        calibrated_probability: float,
        per_model_probabilities: dict[str, float],
        anomaly_score: float,
        history_count: int,
        min_sufficient_history: int = 5,
    ) -> UncertaintyEstimate:
        cfg = self.config
        p = min(max(float(calibrated_probability), 1e-6), 1.0 - 1e-6)

        # 1. Probability uncertainty (binary entropy + boundary margin)
        entropy = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
        margin_dist = abs(p - cfg.decision_threshold)
        margin_u = max(0.0, 1.0 - (margin_dist / max(cfg.margin_band, 1e-6)))
        prob_u = 0.60 * entropy + 0.40 * margin_u

        # 2. Cross-model disagreement
        probs = [float(v) for v in per_model_probabilities.values()]
        if len(probs) >= 2:
            model_std = statistics.pstdev(probs)
            model_spread = max(probs) - min(probs)
            disagreement_u = min(1.0, model_spread / max(cfg.disagreement_scale, 1e-6))
        else:
            model_std = 0.0
            model_spread = 0.0
            disagreement_u = 0.25  # Single-model epistemic penalty

        model_agreement = max(0.0, 1.0 - disagreement_u)

        # 3. History sparsity uncertainty
        if history_count >= min_sufficient_history:
            history_u = 0.0
        elif history_count == 0:
            history_u = 0.85
        else:
            history_u = 0.85 * (1.0 - (history_count / float(min_sufficient_history)))

        # 4. OOD / anomaly vs supervised tension
        if anomaly_score >= 0.72 and p < 0.45:
            ood_u = 0.85
        elif anomaly_score >= 0.60 and p < 0.35:
            ood_u = 0.50
        else:
            ood_u = 0.0

        uncertainty_score = (
            cfg.weight_probability_entropy * prob_u
            + cfg.weight_model_disagreement * disagreement_u
            + cfg.weight_history_sparsity * history_u
            + cfg.weight_ood_novelty * ood_u
        )
        uncertainty_score = round(min(1.0, max(0.0, uncertainty_score)), 4)
        confidence_score = round(1.0 - uncertainty_score, 4)

        if uncertainty_score >= cfg.high_threshold:
            level = "HIGH"
        elif uncertainty_score >= cfg.low_threshold:
            level = "MODERATE"
        else:
            level = "LOW"

        reasons: list[str] = []
        if margin_dist <= 0.18:
            reasons.append(
                f"Calibrated probability ({p:.2%}) lies close to the {cfg.decision_threshold:.0%} decision boundary."
            )
        if model_spread >= 0.20 and len(probs) >= 2:
            model_str = ", ".join(f"{k}: {v:.1%}" for k, v in sorted(per_model_probabilities.items()))
            reasons.append(
                f"Classifier disagreement detected (spread {model_spread:.1%}; {model_str})."
            )
        if history_count < min_sufficient_history:
            reasons.append(
                f"Limited verified customer history ({history_count}/{min_sufficient_history} transactions) increases epistemic uncertainty."
            )
        if ood_u >= 0.50:
            reasons.append(
                f"Anomaly detector flagged elevated novelty ({anomaly_score:.2f}) despite moderate supervised score ({p:.1%})."
            )
        if not reasons:
            reasons.append(
                "Models agree strongly and prediction lies well away from the decision boundary."
            )

        return UncertaintyEstimate(
            fraud_probability=round(float(calibrated_probability), 4),
            uncertainty_score=uncertainty_score,
            confidence_score=confidence_score,
            uncertainty_level=level,
            model_agreement=round(model_agreement, 4),
            model_std=round(model_std, 4),
            model_spread=round(model_spread, 4),
            margin_distance=round(margin_dist, 4),
            uncertainty_reasons=reasons,
            disclaimer=(
                "Probability is a calibrated statistical model estimate from historical training data, "
                "not a guaranteed real-world likelihood. Confidence reflects prediction reliability."
            ),
        )
