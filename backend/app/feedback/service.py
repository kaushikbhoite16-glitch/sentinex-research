from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from sqlalchemy.orm import Session

from app.behaviour.profiler import CustomerBehaviourProfiler, HistoricalTxRecord
from app.behaviour.stability import BehaviouralStabilityAnalyzer
from app.models.entities import (
    AuditLog,
    BehaviouralProfile,
    Customer,
    FraudAlert,
    Transaction,
    VerifiedOutcome,
)


def recompute_trusted_profile(
    db: Session,
    customer_id: str,
    source: str,
    actor: str = "system",
) -> BehaviouralProfile:
    """
    Recomputes a customer's persisted BehaviouralProfile strictly from transactions
    marked `is_trusted_history == True` (seeded verified history + VERIFIED_LEGITIMATE).
    Unresolved, pending, or confirmed fraudulent transactions are excluded.
    """
    trusted_txs = (
        db.query(Transaction)
        .filter(
            Transaction.customer_id == customer_id,
            Transaction.is_trusted_history.is_(True),
        )
        .order_by(Transaction.timestamp.asc())
        .all()
    )

    records = [
        HistoricalTxRecord(
            transaction_uid=tx.transaction_uid,
            amount=float(tx.amount),
            timestamp=tx.timestamp,
            receiver_id=tx.receiver_id,
            transaction_type=tx.transaction_type,
            device_id=tx.device_id,
            location=tx.location,
        )
        for tx in trusted_txs
    ]

    profiler = CustomerBehaviourProfiler()
    stability_analyzer = BehaviouralStabilityAnalyzer()

    if records:
        ref_ts = records[-1].timestamp
        if ref_ts.tzinfo is None:
            ref_ts = ref_ts.replace(tzinfo=timezone.utc)
        # Evaluate windows over all trusted records using a sentinel timestamp 1 second after last trusted tx
        from datetime import timedelta

        ctx = profiler.build_context(
            customer_id=customer_id,
            prior_transactions=records,
            candidate_amount=records[-1].amount,
            candidate_timestamp=ref_ts + timedelta(seconds=1),
            candidate_receiver_id=records[-1].receiver_id,
            candidate_device_id=records[-1].device_id,
            candidate_location=records[-1].location,
        )
        stab = stability_analyzer.evaluate(ctx)
        recent_dict = ctx.recent_window.to_dict()
        medium_dict = ctx.medium_window.to_dict()
        long_dict = ctx.long_window.to_dict()
        known_receivers = ctx.known_receivers
        common_hours = ctx.common_hours
        has_suff = ctx.has_sufficient_history
        stab_score = stab.stability_score
        stab_breakdown = stab.to_dict()
        detected_changes = stab.detected_changes
        last_tx_at = records[-1].timestamp
    else:
        recent_dict = {}
        medium_dict = {}
        long_dict = {}
        known_receivers = []
        common_hours = []
        has_suff = False
        stab_score = None
        stab_breakdown = {}
        detected_changes = ["No verified legitimate transactions on record yet."]
        last_tx_at = None

    profile = (
        db.query(BehaviouralProfile)
        .filter(BehaviouralProfile.customer_id == customer_id)
        .first()
    )
    if profile is None:
        profile = BehaviouralProfile(customer_id=customer_id)
        db.add(profile)

    profile.trusted_tx_count = len(records)
    profile.has_sufficient_history = has_suff
    profile.recent_summary = recent_dict
    profile.medium_summary = medium_dict
    profile.long_summary = long_dict
    profile.known_receivers = known_receivers
    profile.common_hours = common_hours
    profile.stability_score = stab_score
    profile.stability_breakdown = stab_breakdown
    profile.detected_changes = detected_changes
    profile.last_trusted_tx_at = last_tx_at
    profile.last_updated_source = source
    db.flush()
    return profile


def apply_verified_feedback(
    db: Session,
    transaction_uid: str,
    outcome: str,
    reviewer: str,
    notes: str | None = None,
) -> dict[str, Any]:
    """
    Records a human-verified outcome and updates trusted customer profiles ONLY
    when the outcome is VERIFIED_LEGITIMATE.

    - VERIFIED_LEGITIMATE -> marks transaction trusted, updates BehaviouralProfile,
      marks eligible_for_training=True, resolves alert.
    - CONFIRMED_FRAUD -> keeps is_trusted_history=False (never pollutes customer
      legitimate baseline), marks eligible_for_training=True, resolves alert.
    - UNRESOLVED -> keeps is_trusted_history=False, eligible_for_training=False,
      keeps alert in UNRESOLVED status.
    """
    tx = (
        db.query(Transaction)
        .filter(Transaction.transaction_uid == transaction_uid)
        .first()
    )
    if tx is None:
        raise ValueError(f"Transaction '{transaction_uid}' not found")

    if outcome not in ("VERIFIED_LEGITIMATE", "CONFIRMED_FRAUD", "UNRESOLVED"):
        raise ValueError(f"Invalid verification outcome: {outcome}")

    prev_status = tx.verification_status
    prev_trusted = tx.is_trusted_history

    profile_before = (
        db.query(BehaviouralProfile)
        .filter(BehaviouralProfile.customer_id == tx.customer_id)
        .first()
    )
    prev_trusted_count = profile_before.trusted_tx_count if profile_before else 0
    prev_stability = profile_before.stability_score if profile_before else None

    tx.verification_status = outcome
    if outcome == "VERIFIED_LEGITIMATE":
        tx.is_trusted_history = True
        profile_updated = True
        eligible_for_training = True
    elif outcome == "CONFIRMED_FRAUD":
        tx.is_trusted_history = False
        profile_updated = False
        eligible_for_training = True
    else:  # UNRESOLVED
        tx.is_trusted_history = False
        profile_updated = False
        eligible_for_training = False

    now = datetime.now(timezone.utc)
    vo = (
        db.query(VerifiedOutcome)
        .filter(VerifiedOutcome.transaction_id == tx.id)
        .first()
    )
    if vo is None:
        vo = VerifiedOutcome(transaction_id=tx.id, outcome=outcome)
        db.add(vo)

    vo.outcome = outcome
    vo.reviewer = reviewer
    vo.notes = notes
    vo.profile_updated = profile_updated
    vo.eligible_for_training = eligible_for_training
    vo.verified_at = now

    alert = db.query(FraudAlert).filter(FraudAlert.transaction_id == tx.id).first()
    if alert is not None:
        if outcome in ("VERIFIED_LEGITIMATE", "CONFIRMED_FRAUD"):
            alert.status = "RESOLVED"
            alert.resolved_at = now
        else:
            alert.status = "UNRESOLVED"
            alert.resolved_at = None

    db.flush()

    new_trusted_count = prev_trusted_count
    new_stability = prev_stability
    if profile_updated:
        updated_profile = recompute_trusted_profile(
            db=db,
            customer_id=tx.customer_id,
            source=f"VERIFIED_LEGITIMATE:{tx.transaction_uid}",
            actor=reviewer,
        )
        new_trusted_count = updated_profile.trusted_tx_count
        new_stability = updated_profile.stability_score
    elif prev_trusted and not tx.is_trusted_history:
        # If an earlier mistakenly trusted record is reversed to fraud/unresolved, rebuild cleanly
        updated_profile = recompute_trusted_profile(
            db=db,
            customer_id=tx.customer_id,
            source=f"REVERSAL:{outcome}:{tx.transaction_uid}",
            actor=reviewer,
        )
        new_trusted_count = updated_profile.trusted_tx_count
        new_stability = updated_profile.stability_score
        profile_updated = True

    audit = AuditLog(
        event_type="FEEDBACK_RECORDED",
        entity_type="transaction",
        entity_id=tx.transaction_uid,
        actor=reviewer,
        source="feedback_api",
        details={
            "customer_id": tx.customer_id,
            "previous_status": prev_status,
            "new_status": outcome,
            "profile_updated": profile_updated,
            "eligible_for_training": eligible_for_training,
            "trusted_tx_count_before": prev_trusted_count,
            "trusted_tx_count_after": new_trusted_count,
            "stability_before": prev_stability,
            "stability_after": new_stability,
            "notes": notes,
        },
    )
    db.add(audit)
    db.commit()

    return {
        "transaction_uid": tx.transaction_uid,
        "customer_id": tx.customer_id,
        "outcome": outcome,
        "profile_updated": profile_updated,
        "eligible_for_training": eligible_for_training,
        "trusted_tx_count": new_trusted_count,
        "stability_score": new_stability,
        "verified_at": now.isoformat(),
    }
