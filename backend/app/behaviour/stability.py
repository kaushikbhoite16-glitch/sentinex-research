from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

from app.behaviour.profiler import BehaviouralContext, circular_hour_distance


@dataclass
class StabilityConfig:
    """Configurable weights and sensitivity parameters for behavioural stability."""

    min_history_for_stability: int = 5
    weight_amount: float = 0.35
    weight_frequency: float = 0.25
    weight_timing: float = 0.20
    weight_receiver: float = 0.20
    alpha_amount: float = 0.90
    alpha_frequency: float = 0.65
    stable_threshold: float = 70.0
    moderate_threshold: float = 45.0


@dataclass
class StabilityAssessment:
    stability_score: float | None
    has_sufficient_history: bool
    stability_band: str  # INSUFFICIENT_HISTORY, STABLE, MODERATELY_SHIFTING, VOLATILE
    component_instabilities: dict[str, float]
    detected_changes: list[str]
    interpretation: str
    formula_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BehaviouralStabilityAnalyzer:
    """
    Measures how stable or variable a customer's behaviour is over time by
    comparing the recent window against medium-term and long-term windows.

    Design principles:
    - Score is bounded in [0, 100]: 100 indicates highly stable behaviour;
      lower values indicate stronger behavioural drift across windows.
    - Evaluated independently of fraud probability: behavioural change may
      reflect legitimate lifestyle/income changes as well as account compromise.
    - New customers below `min_history_for_stability` are marked as having
      insufficient history rather than penalised as unstable.
    """

    def __init__(self, config: StabilityConfig | None = None) -> None:
        self.config = config or StabilityConfig()
        total_w = (
            self.config.weight_amount
            + self.config.weight_frequency
            + self.config.weight_timing
            + self.config.weight_receiver
        )
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"Stability weights must sum to 1.0, got {total_w}")

    def evaluate(self, context: BehaviouralContext) -> StabilityAssessment:
        cfg = self.config
        if context.history_count < cfg.min_history_for_stability or context.recent_window.tx_count == 0:
            return StabilityAssessment(
                stability_score=None,
                has_sufficient_history=False,
                stability_band="INSUFFICIENT_HISTORY",
                component_instabilities={
                    "amount_shift": 0.0,
                    "frequency_shift": 0.0,
                    "timing_shift": 0.0,
                    "receiver_shift": 0.0,
                },
                detected_changes=[
                    f"Insufficient verified history ({context.history_count}/{cfg.min_history_for_stability} required) for stability scoring."
                ],
                interpretation=(
                    "Customer has insufficient verified history; behavioural stability is not penalised."
                ),
                formula_summary=(
                    "Stability = 100 * (1 - [0.35*d_amt + 0.25*d_freq + 0.20*d_time + 0.20*d_recv])"
                ),
            )

        recent = context.recent_window
        medium = context.medium_window
        long_w = context.long_window

        # Blend medium and long term as baseline reference (60% long, 40% medium)
        baseline_mean = 0.6 * long_w.mean_amount + 0.4 * medium.mean_amount
        baseline_scale = max(baseline_mean, long_w.std_amount, 100.0)
        amt_drift_raw = abs(recent.mean_amount - baseline_mean) / baseline_scale
        d_amount = 1.0 - math.exp(-cfg.alpha_amount * amt_drift_raw)

        baseline_freq = max(0.6 * long_w.frequency_per_day + 0.4 * medium.frequency_per_day, 0.2)
        freq_drift_raw = abs(recent.frequency_per_day - baseline_freq) / baseline_freq
        d_frequency = 1.0 - math.exp(-cfg.alpha_frequency * freq_drift_raw)

        hour_dist = circular_hour_distance(recent.circular_mean_hour, long_w.circular_mean_hour)
        d_timing = min(1.0, hour_dist / 12.0)

        # Receiver novelty rate in recent window relative to older historical receivers
        d_receiver = min(1.0, max(0.0, recent.receiver_novelty_rate))

        instability = (
            cfg.weight_amount * d_amount
            + cfg.weight_frequency * d_frequency
            + cfg.weight_timing * d_timing
            + cfg.weight_receiver * d_receiver
        )
        stability_score = round(max(0.0, min(100.0, 100.0 * (1.0 - instability))), 2)

        if stability_score >= cfg.stable_threshold:
            band = "STABLE"
            interpretation = (
                "High behavioural stability: recent spending, timing, frequency, and receiver patterns "
                "are consistent with historical baselines."
            )
        elif stability_score >= cfg.moderate_threshold:
            band = "MODERATELY_SHIFTING"
            interpretation = (
                "Moderate behavioural shift detected: one or more spending or timing patterns have "
                "drifted from baseline. Change alone does not confirm fraud."
            )
        else:
            band = "VOLATILE"
            interpretation = (
                "Low behavioural stability: recent behaviour diverges substantially across multiple "
                "dimensions. Additional verification is warranted when paired with risk signals."
            )

        detected_changes: list[str] = []
        if d_amount >= 0.35:
            detected_changes.append(
                f"Average spend shifted from baseline {baseline_mean:.2f} to recent {recent.mean_amount:.2f}."
            )
        if d_frequency >= 0.35:
            detected_changes.append(
                f"Transaction cadence shifted from {baseline_freq:.2f}/day to {recent.frequency_per_day:.2f}/day."
            )
        if d_timing >= 0.30:
            detected_changes.append(
                f"Typical transaction time shifted by {hour_dist:.1f}h (recent mean {recent.circular_mean_hour:.1f}h vs {long_w.circular_mean_hour:.1f}h)."
            )
        if d_receiver >= 0.40:
            detected_changes.append(
                f"Receiver diversity shifted: {recent.receiver_novelty_rate * 100:.0f}% of recent transactions went to new receivers."
            )
        if not detected_changes:
            detected_changes.append("No significant behavioural drift detected across recent vs long-term windows.")

        return StabilityAssessment(
            stability_score=stability_score,
            has_sufficient_history=True,
            stability_band=band,
            component_instabilities={
                "amount_shift": round(d_amount, 4),
                "frequency_shift": round(d_frequency, 4),
                "timing_shift": round(d_timing, 4),
                "receiver_shift": round(d_receiver, 4),
            },
            detected_changes=detected_changes,
            interpretation=interpretation,
            formula_summary=(
                "Stability = 100 * (1 - [0.35*d_amt + 0.25*d_freq + 0.20*d_time + 0.20*d_recv])"
            ),
        )
