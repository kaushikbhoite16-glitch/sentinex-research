from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import math
import statistics
from typing import Any, Iterable, Sequence


@dataclass
class HistoricalTxRecord:
    """Minimal pre-transaction record used to build leak-free behavioural profiles."""

    transaction_uid: str
    amount: float
    timestamp: datetime
    receiver_id: str
    transaction_type: str = "P2P"
    device_id: str | None = None
    location: str | None = None


@dataclass
class WindowStats:
    tx_count: int
    mean_amount: float
    median_amount: float
    std_amount: float
    min_amount: float
    max_amount: float
    cv_amount: float
    frequency_per_day: float
    circular_mean_hour: float
    common_hours: list[int]
    unique_receivers: int
    receiver_novelty_rate: float
    top_receivers: list[str]
    span_days: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BehaviouralContext:
    customer_id: str
    history_count: int
    has_sufficient_history: bool
    history_status: str  # INSUFFICIENT, PARTIAL, SUFFICIENT
    recent_window: WindowStats
    medium_window: WindowStats
    long_window: WindowStats
    known_receivers: list[str]
    known_devices: list[str]
    known_locations: list[str]
    common_hours: list[int]
    features: dict[str, float]
    behavioural_deviation_score: float
    deviation_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "customer_id": self.customer_id,
            "history_count": self.history_count,
            "has_sufficient_history": self.has_sufficient_history,
            "history_status": self.history_status,
            "recent_window": self.recent_window.to_dict(),
            "medium_window": self.medium_window.to_dict(),
            "long_window": self.long_window.to_dict(),
            "known_receivers": self.known_receivers,
            "known_devices": self.known_devices,
            "known_locations": self.known_locations,
            "common_hours": self.common_hours,
            "features": self.features,
            "behavioural_deviation_score": self.behavioural_deviation_score,
            "deviation_reasons": self.deviation_reasons,
        }


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def circular_hour_mean(hours: Sequence[float]) -> float:
    """Compute circular mean hour in [0, 24)."""
    if not hours:
        return 12.0
    sin_sum = sum(math.sin(2.0 * math.pi * (h / 24.0)) for h in hours)
    cos_sum = sum(math.cos(2.0 * math.pi * (h / 24.0)) for h in hours)
    if abs(sin_sum) < 1e-9 and abs(cos_sum) < 1e-9:
        return float(hours[-1]) % 24.0
    angle = math.atan2(sin_sum, cos_sum)
    if angle < 0:
        angle += 2.0 * math.pi
    return (angle / (2.0 * math.pi)) * 24.0


def circular_hour_distance(h1: float, h2: float) -> float:
    """Shortest distance in hours between two times of day on a 24h clock (0 to 12)."""
    diff = abs((h1 % 24.0) - (h2 % 24.0))
    return min(diff, 24.0 - diff)


def _compute_window_stats(
    records: Sequence[HistoricalTxRecord],
    baseline_receivers: set[str] | None = None,
) -> WindowStats:
    if not records:
        return WindowStats(
            tx_count=0,
            mean_amount=0.0,
            median_amount=0.0,
            std_amount=0.0,
            min_amount=0.0,
            max_amount=0.0,
            cv_amount=0.0,
            frequency_per_day=0.0,
            circular_mean_hour=12.0,
            common_hours=[],
            unique_receivers=0,
            receiver_novelty_rate=0.0,
            top_receivers=[],
            span_days=0.0,
        )

    amounts = [float(r.amount) for r in records]
    mean_amt = statistics.fmean(amounts)
    median_amt = statistics.median(amounts)
    std_amt = statistics.pstdev(amounts) if len(amounts) > 1 else 0.0
    cv_amt = std_amt / max(mean_amt, 1.0)

    timestamps = [_ensure_utc(r.timestamp) for r in records]
    span_seconds = max((max(timestamps) - min(timestamps)).total_seconds(), 3600.0)
    span_days = max(span_seconds / 86400.0, 1.0 if len(records) == 1 else span_seconds / 86400.0)
    freq_per_day = len(records) / max(span_days, 1.0 / 24.0)

    hours_float = [ts.hour + ts.minute / 60.0 for ts in timestamps]
    hour_counts: dict[int, int] = {}
    for ts in timestamps:
        hour_counts[ts.hour] = hour_counts.get(ts.hour, 0) + 1
    common_hours = [
        h for h, _ in sorted(hour_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    ]

    receiver_counts: dict[str, int] = {}
    for r in records:
        receiver_counts[r.receiver_id] = receiver_counts.get(r.receiver_id, 0) + 1
    top_receivers = [
        rid for rid, _ in sorted(receiver_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    ]

    if baseline_receivers is not None and len(baseline_receivers) > 0:
        novel_hits = sum(1 for r in records if r.receiver_id not in baseline_receivers)
        novelty_rate = novel_hits / len(records)
    else:
        novelty_rate = 0.0

    return WindowStats(
        tx_count=len(records),
        mean_amount=round(mean_amt, 2),
        median_amount=round(median_amt, 2),
        std_amount=round(std_amt, 2),
        min_amount=round(min(amounts), 2),
        max_amount=round(max(amounts), 2),
        cv_amount=round(cv_amt, 4),
        frequency_per_day=round(freq_per_day, 4),
        circular_mean_hour=round(circular_hour_mean(hours_float), 2),
        common_hours=common_hours,
        unique_receivers=len(receiver_counts),
        receiver_novelty_rate=round(novelty_rate, 4),
        top_receivers=top_receivers,
        span_days=round(span_days, 2),
    )


class CustomerBehaviourProfiler:
    """
    Builds multi-window customer behavioural profiles and extracts leak-free
    behavioural deviation features prior to evaluating a candidate transaction.
    """

    def __init__(
        self,
        recent_count: int = 5,
        medium_count: int = 25,
        long_count: int = 120,
        min_sufficient_history: int = 5,
    ) -> None:
        self.recent_count = recent_count
        self.medium_count = medium_count
        self.long_count = long_count
        self.min_sufficient_history = min_sufficient_history

    def build_context(
        self,
        customer_id: str,
        prior_transactions: Iterable[HistoricalTxRecord],
        candidate_amount: float,
        candidate_timestamp: datetime,
        candidate_receiver_id: str,
        candidate_device_id: str | None = None,
        candidate_location: str | None = None,
    ) -> BehaviouralContext:
        target_ts = _ensure_utc(candidate_timestamp)

        # Strict temporal guard: only transactions strictly before candidate_timestamp
        ordered_prior = sorted(
            (r for r in prior_transactions if _ensure_utc(r.timestamp) < target_ts),
            key=lambda r: _ensure_utc(r.timestamp),
        )

        history_count = len(ordered_prior)
        if history_count == 0:
            history_status = "INSUFFICIENT"
        elif history_count < self.min_sufficient_history:
            history_status = "PARTIAL"
        else:
            history_status = "SUFFICIENT"

        has_sufficient_history = history_count >= self.min_sufficient_history

        long_records = ordered_prior[-self.long_count :] if ordered_prior else []
        medium_records = ordered_prior[-self.medium_count :] if ordered_prior else []
        recent_records = ordered_prior[-self.recent_count :] if ordered_prior else []

        # Baseline receivers strictly older than recent window when available,
        # otherwise all historical receivers
        older_than_recent = (
            long_records[: -len(recent_records)] if len(long_records) > len(recent_records) else []
        )
        baseline_receivers = {r.receiver_id for r in older_than_recent}

        long_stats = _compute_window_stats(long_records)
        medium_stats = _compute_window_stats(medium_records)
        recent_stats = _compute_window_stats(recent_records, baseline_receivers=baseline_receivers)

        known_receivers = sorted({r.receiver_id for r in ordered_prior})
        known_devices = sorted({r.device_id for r in ordered_prior if r.device_id})
        known_locations = sorted({r.location for r in ordered_prior if r.location})

        candidate_hour = target_ts.hour + target_ts.minute / 60.0

        # Compute leak-free behavioural features
        deviation_reasons: list[str] = []
        if history_count == 0:
            features = {
                "history_count": 0.0,
                "has_sufficient_history": 0.0,
                "amount_deviation_z": 0.0,
                "amount_ratio_to_hist_avg": 1.0,
                "amount_ratio_to_medium_median": 1.0,
                "frequency_deviation": 0.0,
                "time_of_day_deviation": 0.0,
                "is_new_receiver": 0.0,
                "is_new_device": 0.0,
                "is_new_location": 0.0,
                "recent_vs_longterm_spend_diff": 0.0,
                "recent_mean_amount": float(candidate_amount),
                "medium_mean_amount": float(candidate_amount),
                "long_mean_amount": float(candidate_amount),
                "long_std_amount": 0.0,
                "long_cv_amount": 0.0,
                "hours_since_last_tx": 168.0,
            }
            deviation_score = 0.0
            deviation_reasons.append(
                "No prior verified customer history; missing history is treated neutrally, not as fraud."
            )
        else:
            hist_mean = max(long_stats.mean_amount, 1.0)
            med_median = max(medium_stats.median_amount, 1.0)
            # Floor std at 25% of mean (or 100) so near-constant small accounts aren't hyper-sensitive
            effective_std = max(long_stats.std_amount, 0.25 * hist_mean, 100.0)
            amount_z = (float(candidate_amount) - hist_mean) / effective_std
            amount_z_clipped = max(-5.0, min(12.0, amount_z))

            amount_ratio = float(candidate_amount) / hist_mean
            amount_ratio_med = float(candidate_amount) / med_median

            # Frequency deviation: recent rate vs long-term baseline + immediate burst
            last_ts = _ensure_utc(ordered_prior[-1].timestamp)
            hours_since_last = max((target_ts - last_ts).total_seconds() / 3600.0, 0.01)
            recent_24h_count = sum(
                1
                for r in ordered_prior
                if 0 < (target_ts - _ensure_utc(r.timestamp)).total_seconds() <= 86400.0
            )
            hist_freq = max(long_stats.frequency_per_day, 0.1)
            instant_rate = (
                float(recent_24h_count + 1)
                if recent_24h_count > 0
                else min(1.0, 24.0 / max(hours_since_last, 24.0))
            )
            freq_dev = (instant_rate - hist_freq) / hist_freq

            # Time-of-day deviation against common hours or circular mean
            if long_stats.common_hours:
                min_hour_dist = min(
                    circular_hour_distance(candidate_hour, float(ch)) for ch in long_stats.common_hours
                )
            else:
                min_hour_dist = circular_hour_distance(candidate_hour, long_stats.circular_mean_hour)
            time_dev_norm = min(1.0, min_hour_dist / 12.0)

            is_new_receiver = 1.0 if candidate_receiver_id not in known_receivers else 0.0
            is_new_device = (
                1.0
                if (candidate_device_id and known_devices and candidate_device_id not in known_devices)
                else 0.0
            )
            is_new_location = (
                1.0
                if (candidate_location and known_locations and candidate_location not in known_locations)
                else 0.0
            )

            recent_vs_long = (recent_stats.mean_amount - hist_mean) / hist_mean

            # Composite bounded behavioural deviation in [0, 1]
            amt_component = 1.0 - math.exp(-0.35 * max(0.0, amount_z_clipped))
            freq_component = 1.0 - math.exp(-0.30 * max(0.0, freq_dev))
            context_component = (
                0.55 * is_new_receiver + 0.25 * is_new_device + 0.20 * is_new_location
            )
            deviation_score = min(
                1.0,
                round(
                    0.42 * amt_component
                    + 0.23 * time_dev_norm
                    + 0.20 * context_component
                    + 0.15 * freq_component,
                    4,
                ),
            )

            # Dampen deviation magnitude when history is still partial (< min_sufficient_history)
            if not has_sufficient_history:
                dampening = history_count / float(self.min_sufficient_history)
                deviation_score = round(deviation_score * (0.4 + 0.6 * dampening), 4)
                deviation_reasons.append(
                    f"Partial history ({history_count}/{self.min_sufficient_history} verified transactions); deviation dampened."
                )

            if amount_ratio >= 2.5:
                deviation_reasons.append(
                    f"Amount is {amount_ratio:.2f}x higher than historical average ({hist_mean:.2f})."
                )
            if is_new_receiver > 0.5:
                deviation_reasons.append(
                    f"Receiver '{candidate_receiver_id}' has not appeared in prior verified history."
                )
            if time_dev_norm >= 0.42:
                deviation_reasons.append(
                    f"Transaction hour ({int(candidate_hour):02d}:00) is {min_hour_dist:.1f}h away from common hours {long_stats.common_hours}."
                )
            if recent_24h_count >= max(3, int(hist_freq * 2.5)):
                deviation_reasons.append(
                    f"Elevated short-term burst: {recent_24h_count} prior transactions in last 24h vs {hist_freq:.2f}/day baseline."
                )
            if is_new_device > 0.5:
                deviation_reasons.append(f"Unseen device '{candidate_device_id}' used for transaction.")
            if is_new_location > 0.5:
                deviation_reasons.append(f"Unseen location '{candidate_location}' observed.")
            if not deviation_reasons:
                deviation_reasons.append("Transaction aligns closely with historical customer patterns.")

            features = {
                "history_count": float(history_count),
                "has_sufficient_history": 1.0 if has_sufficient_history else 0.0,
                "amount_deviation_z": round(amount_z_clipped, 4),
                "amount_ratio_to_hist_avg": round(min(amount_ratio, 50.0), 4),
                "amount_ratio_to_medium_median": round(min(amount_ratio_med, 50.0), 4),
                "frequency_deviation": round(max(-1.0, min(10.0, freq_dev)), 4),
                "time_of_day_deviation": round(time_dev_norm, 4),
                "is_new_receiver": is_new_receiver,
                "is_new_device": is_new_device,
                "is_new_location": is_new_location,
                "recent_vs_longterm_spend_diff": round(max(-1.0, min(10.0, recent_vs_long)), 4),
                "recent_mean_amount": recent_stats.mean_amount,
                "medium_mean_amount": medium_stats.mean_amount,
                "long_mean_amount": long_stats.mean_amount,
                "long_std_amount": long_stats.std_amount,
                "long_cv_amount": long_stats.cv_amount,
                "hours_since_last_tx": round(min(hours_since_last, 720.0), 2),
            }

        return BehaviouralContext(
            customer_id=customer_id,
            history_count=history_count,
            has_sufficient_history=has_sufficient_history,
            history_status=history_status,
            recent_window=recent_stats,
            medium_window=medium_stats,
            long_window=long_stats,
            known_receivers=known_receivers,
            known_devices=known_devices,
            known_locations=known_locations,
            common_hours=long_stats.common_hours,
            features=features,
            behavioural_deviation_score=deviation_score,
            deviation_reasons=deviation_reasons,
        )
