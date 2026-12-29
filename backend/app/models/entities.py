from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Customer(Base):
    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String(64), unique=True, nullable=False, index=True)
    display_name = Column(String(120), nullable=True)
    segment = Column(String(64), nullable=True, default="retail_upi")
    home_location = Column(String(120), nullable=True)
    primary_device_id = Column(String(120), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    transactions = relationship("Transaction", back_populates="customer", cascade="all, delete-orphan")
    behavioural_profile = relationship(
        "BehaviouralProfile",
        back_populates="customer",
        uselist=False,
        cascade="all, delete-orphan",
    )


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    transaction_uid = Column(String(64), unique=True, nullable=False, index=True)
    customer_id = Column(String(64), ForeignKey("customers.customer_id"), nullable=False, index=True)
    receiver_id = Column(String(64), nullable=False, index=True)
    amount = Column(Float, nullable=False)
    transaction_type = Column(String(32), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    device_id = Column(String(120), nullable=True)
    location = Column(String(120), nullable=True)
    channel = Column(String(32), nullable=False, default="UPI")
    is_simulated = Column(Boolean, nullable=False, default=True)
    ground_truth_label = Column(Integer, nullable=True)  # Only from historical benchmark/synthetic ground truth if present
    verification_status = Column(
        String(32),
        nullable=False,
        default="PENDING",
        index=True,
    )  # PENDING, VERIFIED_LEGITIMATE, CONFIRMED_FRAUD, UNRESOLVED
    is_trusted_history = Column(Boolean, nullable=False, default=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    customer = relationship("Customer", back_populates="transactions")
    prediction = relationship("Prediction", back_populates="transaction", uselist=False, cascade="all, delete-orphan")
    alert = relationship("FraudAlert", back_populates="transaction", uselist=False, cascade="all, delete-orphan")
    verified_outcome = relationship(
        "VerifiedOutcome", back_populates="transaction", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_tx_customer_timestamp", "customer_id", "timestamp"),
        Index("ix_tx_trusted_customer_ts", "customer_id", "is_trusted_history", "timestamp"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), unique=True, nullable=False, index=True)
    model_version = Column(String(64), nullable=False, index=True)

    fraud_probability = Column(Float, nullable=False)
    uncalibrated_probability = Column(Float, nullable=True)
    anomaly_score = Column(Float, nullable=False)
    behavioural_stability_score = Column(Float, nullable=True)
    behavioural_deviation_score = Column(Float, nullable=False)
    uncertainty_score = Column(Float, nullable=False)
    confidence_score = Column(Float, nullable=False)
    uncertainty_level = Column(String(24), nullable=False)  # LOW, MODERATE, HIGH
    model_agreement = Column(Float, nullable=True)
    has_sufficient_history = Column(Boolean, nullable=False, default=False)
    history_count = Column(Integer, nullable=False, default=0)

    final_decision = Column(String(32), nullable=False, index=True)  # LOW RISK, HIGH RISK, VERIFICATION REQUIRED
    risk_score = Column(Float, nullable=False)
    latency_ms = Column(Float, nullable=True)

    model_breakdown = Column(JSON, nullable=False, default=dict)
    behavioural_features = Column(JSON, nullable=False, default=dict)
    stability_breakdown = Column(JSON, nullable=False, default=dict)
    uncertainty_reasons = Column(JSON, nullable=False, default=list)
    decision_reasons = Column(JSON, nullable=False, default=list)
    feature_explanations = Column(JSON, nullable=False, default=list)

    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    transaction = relationship("Transaction", back_populates="prediction")


class BehaviouralProfile(Base):
    __tablename__ = "behavioural_profiles"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String(64), ForeignKey("customers.customer_id"), unique=True, nullable=False, index=True)
    trusted_tx_count = Column(Integer, nullable=False, default=0)
    has_sufficient_history = Column(Boolean, nullable=False, default=False)

    recent_summary = Column(JSON, nullable=False, default=dict)
    medium_summary = Column(JSON, nullable=False, default=dict)
    long_summary = Column(JSON, nullable=False, default=dict)
    known_receivers = Column(JSON, nullable=False, default=list)
    common_hours = Column(JSON, nullable=False, default=list)

    stability_score = Column(Float, nullable=True)
    stability_breakdown = Column(JSON, nullable=False, default=dict)
    detected_changes = Column(JSON, nullable=False, default=list)

    last_trusted_tx_at = Column(DateTime(timezone=True), nullable=True)
    last_updated_source = Column(String(64), nullable=False, default="INITIAL_SEED")
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    customer = relationship("Customer", back_populates="behavioural_profile")


class FraudAlert(Base):
    __tablename__ = "fraud_alerts"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), unique=True, nullable=False, index=True)
    customer_id = Column(String(64), nullable=False, index=True)
    severity = Column(String(24), nullable=False, index=True)  # HIGH, MEDIUM
    decision_type = Column(String(32), nullable=False, index=True)  # HIGH RISK, VERIFICATION REQUIRED
    status = Column(String(32), nullable=False, default="OPEN", index=True)  # OPEN, RESOLVED, UNRESOLVED
    summary_reason = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    transaction = relationship("Transaction", back_populates="alert")


class VerifiedOutcome(Base):
    __tablename__ = "verified_outcomes"

    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(Integer, ForeignKey("transactions.id"), unique=True, nullable=False, index=True)
    outcome = Column(String(32), nullable=False, index=True)  # VERIFIED_LEGITIMATE, CONFIRMED_FRAUD, UNRESOLVED
    reviewer = Column(String(64), nullable=False, default="demo_analyst")
    notes = Column(Text, nullable=True)
    profile_updated = Column(Boolean, nullable=False, default=False)
    eligible_for_training = Column(Boolean, nullable=False, default=False)
    verified_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    transaction = relationship("Transaction", back_populates="verified_outcome")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    version_tag = Column(String(64), unique=True, nullable=False, index=True)
    dataset_name = Column(String(64), nullable=False)
    primary_model_name = Column(String(64), nullable=False)
    artifact_path = Column(String(256), nullable=False)
    is_active = Column(Boolean, nullable=False, default=False, index=True)
    train_size = Column(Integer, nullable=False)
    test_size = Column(Integer, nullable=False)
    metrics = Column(JSON, nullable=False, default=dict)
    feature_names = Column(JSON, nullable=False, default=list)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    event_type = Column(String(64), nullable=False, index=True)
    entity_type = Column(String(64), nullable=False, index=True)
    entity_id = Column(String(64), nullable=False, index=True)
    actor = Column(String(64), nullable=False, default="system")
    source = Column(String(64), nullable=False, default="api")
    details = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
