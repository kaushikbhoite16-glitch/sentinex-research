from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


TransactionTypeLiteral = Literal["P2P", "MERCHANT_QR", "BILL_PAY", "BANK_TRANSFER"]
FeedbackOutcomeLiteral = Literal["VERIFIED_LEGITIMATE", "CONFIRMED_FRAUD", "UNRESOLVED"]


class TransactionCreateRequest(BaseModel):
    customer_id: str = Field(..., min_length=2, max_length=64)
    receiver_id: str = Field(..., min_length=2, max_length=64)
    amount: float = Field(..., gt=0, le=10_000_000, allow_inf_nan=False)
    transaction_type: str = Field(..., min_length=2, max_length=32)
    timestamp: datetime
    device_id: str | None = Field(default=None, max_length=120)
    location: str | None = Field(default=None, max_length=120)
    channel: str = Field(default="UPI", max_length=32)

    @field_validator("customer_id", "receiver_id", "transaction_type")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace")
        return cleaned

    @field_validator("transaction_type")
    @classmethod
    def validate_tx_type(cls, value: str) -> str:
        upper = value.strip().upper()
        allowed = {"P2P", "MERCHANT_QR", "BILL_PAY", "BANK_TRANSFER"}
        if upper not in allowed:
            raise ValueError(f"transaction_type must be one of {sorted(allowed)}")
        return upper


class FeedbackRequest(BaseModel):
    transaction_uid: str = Field(..., min_length=2, max_length=64)
    outcome: FeedbackOutcomeLiteral
    reviewer: str | None = Field(default=None, max_length=64)
    notes: str | None = Field(default=None, max_length=500)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class RetrainRequest(BaseModel):
    dataset_name: Literal["synthetic_upi"] = "synthetic_upi"
    include_verified_feedback: bool = True


class FeatureExplanationItem(BaseModel):
    feature: str
    label: str
    value: float
    contribution: float
    direction: str
    method: str


class PredictionDetailSchema(BaseModel):
    model_version: str
    fraud_probability: float
    uncalibrated_probability: float | None
    anomaly_score: float
    behavioural_stability_score: float | None
    behavioural_deviation_score: float
    uncertainty_score: float
    confidence_score: float
    uncertainty_level: str
    model_agreement: float | None
    has_sufficient_history: bool
    history_count: int
    final_decision: str
    risk_score: float
    latency_ms: float | None
    model_breakdown: dict[str, float]
    behavioural_features: dict[str, float]
    stability_breakdown: dict[str, Any]
    uncertainty_reasons: list[str]
    decision_reasons: list[str]
    feature_explanations: list[dict[str, Any]]


class TransactionResponseSchema(BaseModel):
    id: int
    transaction_uid: str
    customer_id: str
    receiver_id: str
    amount: float
    transaction_type: str
    timestamp: datetime
    device_id: str | None
    location: str | None
    channel: str
    is_simulated: bool
    verification_status: str
    is_trusted_history: bool
    prediction: PredictionDetailSchema | None = None


class AlertItemSchema(BaseModel):
    alert_id: int
    transaction_uid: str
    customer_id: str
    amount: float
    transaction_type: str
    receiver_id: str
    timestamp: datetime
    severity: str
    decision_type: str
    status: str
    summary_reason: str
    fraud_probability: float
    anomaly_score: float
    behavioural_stability_score: float | None
    uncertainty_score: float
    verification_status: str
    created_at: datetime
