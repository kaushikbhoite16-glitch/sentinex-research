from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal
import math
import numpy as np
import pandas as pd

from app.behaviour.profiler import CustomerBehaviourProfiler, HistoricalTxRecord
from app.behaviour.stability import BehaviouralStabilityAnalyzer


DatasetKind = Literal["synthetic_upi", "paysim", "banksim", "creditcard"]


BASE_TX_FEATURES = [
    "log_amount",
    "amount",
    "hour_sin",
    "hour_cos",
    "is_night_tx",
    "is_weekend",
    "tx_type_p2p",
    "tx_type_merchant",
    "tx_type_bill",
    "tx_type_bank_transfer",
]

BEHAVIOURAL_FEATURES = [
    "history_count",
    "has_sufficient_history",
    "amount_deviation_z",
    "amount_ratio_to_hist_avg",
    "amount_ratio_to_medium_median",
    "frequency_deviation",
    "time_of_day_deviation",
    "is_new_receiver",
    "is_new_device",
    "is_new_location",
    "recent_vs_longterm_spend_diff",
    "hours_since_last_tx",
    "behavioural_deviation_score",
    "stability_score_imputed",
]


@dataclass
class PreparedDataset:
    dataset_name: DatasetKind
    feature_df: pd.DataFrame
    target: pd.Series
    timestamps: pd.Series
    metadata_df: pd.DataFrame
    base_feature_names: list[str]
    full_feature_names: list[str]


def extract_single_tx_base_features(
    amount: float,
    timestamp: datetime,
    transaction_type: str,
) -> dict[str, float]:
    ts = timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=timezone.utc)
    hour_frac = ts.hour + ts.minute / 60.0
    tx_upper = (transaction_type or "P2P").upper()
    return {
        "log_amount": math.log1p(max(0.0, float(amount))),
        "amount": float(amount),
        "hour_sin": math.sin(2.0 * math.pi * (hour_frac / 24.0)),
        "hour_cos": math.cos(2.0 * math.pi * (hour_frac / 24.0)),
        "is_night_tx": 1.0 if (ts.hour < 6 or ts.hour >= 23) else 0.0,
        "is_weekend": 1.0 if ts.weekday() >= 5 else 0.0,
        "tx_type_p2p": 1.0 if tx_upper in ("P2P", "TRANSFER", "UPI") else 0.0,
        "tx_type_merchant": 1.0 if tx_upper in ("MERCHANT_QR", "PAYMENT", "MERCHANT") else 0.0,
        "tx_type_bill": 1.0 if tx_upper in ("BILL_PAY", "DEBIT") else 0.0,
        "tx_type_bank_transfer": 1.0 if tx_upper in ("BANK_TRANSFER", "CASH_OUT") else 0.0,
    }


def build_combined_feature_vector(
    base_feats: dict[str, float],
    beh_feats: dict[str, float],
    behavioural_deviation_score: float,
    stability_score: float | None,
) -> dict[str, float]:
    combined = dict(base_feats)
    for k in BEHAVIOURAL_FEATURES:
        if k == "behavioural_deviation_score":
            combined[k] = float(behavioural_deviation_score)
        elif k == "stability_score_imputed":
            # Neutral midpoint 50.0 when insufficient history (explicitly paired with has_sufficient_history=0)
            combined[k] = float(stability_score) if stability_score is not None else 50.0
        else:
            combined[k] = float(beh_feats.get(k, 0.0))
    return combined


def _validate_columns(df: pd.DataFrame, required: set[str], dataset_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset '{dataset_name}' is missing required columns: {sorted(missing)}"
        )


def _chronological_behavioural_featurize(
    df: pd.DataFrame,
    dataset_name: DatasetKind,
) -> PreparedDataset:
    """
    Shared leak-free chronological featurization for customer-indexed datasets
    (Synthetic UPI, PaySim, BankSim). Each transaction is featurized strictly
    using prior NON-FRAUD (or prior historical) records with timestamp < current.
    Note: During offline training dataset preparation, only prior non-fraud
    transactions are placed into the customer's trusted profile history to mirror
    production policy (confirmed fraud never updates the trusted customer baseline).
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    profiler = CustomerBehaviourProfiler()
    stability_analyzer = BehaviouralStabilityAnalyzer()

    customer_history: dict[str, list[HistoricalTxRecord]] = defaultdict(list)
    feature_rows: list[dict[str, float]] = []
    meta_rows: list[dict] = []

    for idx, row in df.iterrows():
        cust_id = str(row["customer_id"])
        ts = row["timestamp"].to_pydatetime()
        amount = float(row["amount"])
        recv = str(row["receiver_id"])
        tx_type = str(row["transaction_type"])
        device_id = str(row["device_id"]) if pd.notna(row.get("device_id")) else None
        location = str(row["location"]) if pd.notna(row.get("location")) else None

        prior = customer_history[cust_id]
        context = profiler.build_context(
            customer_id=cust_id,
            prior_transactions=prior,
            candidate_amount=amount,
            candidate_timestamp=ts,
            candidate_receiver_id=recv,
            candidate_device_id=device_id,
            candidate_location=location,
        )
        stability = stability_analyzer.evaluate(context)
        base_feats = extract_single_tx_base_features(amount, ts, tx_type)
        full_feats = build_combined_feature_vector(
            base_feats=base_feats,
            beh_feats=context.features,
            behavioural_deviation_score=context.behavioural_deviation_score,
            stability_score=stability.stability_score,
        )
        feature_rows.append(full_feats)
        meta_rows.append(
            {
                "transaction_uid": str(row.get("transaction_uid", f"{dataset_name}_{idx}")),
                "customer_id": cust_id,
                "receiver_id": recv,
                "amount": amount,
                "transaction_type": tx_type,
                "timestamp": ts,
                "has_sufficient_history": context.has_sufficient_history,
                "history_count": context.history_count,
                "stability_score": stability.stability_score,
                "behavioural_deviation_score": context.behavioural_deviation_score,
                "pattern_tag": str(row.get("pattern_tag", "unknown")),
            }
        )

        # Update trusted customer history ONLY if not labelled fraud
        if int(row["is_fraud"]) == 0:
            customer_history[cust_id].append(
                HistoricalTxRecord(
                    transaction_uid=str(row.get("transaction_uid", f"{dataset_name}_{idx}")),
                    amount=amount,
                    timestamp=ts,
                    receiver_id=recv,
                    transaction_type=tx_type,
                    device_id=device_id,
                    location=location,
                )
            )

    feature_df = pd.DataFrame(feature_rows)
    meta_df = pd.DataFrame(meta_rows)
    return PreparedDataset(
        dataset_name=dataset_name,
        feature_df=feature_df,
        target=df["is_fraud"].astype(int),
        timestamps=df["timestamp"],
        metadata_df=meta_df,
        base_feature_names=list(BASE_TX_FEATURES),
        full_feature_names=list(BASE_TX_FEATURES) + list(BEHAVIOURAL_FEATURES),
    )


def prepare_synthetic_upi_pipeline(df: pd.DataFrame) -> PreparedDataset:
    _validate_columns(
        df,
        {"customer_id", "receiver_id", "amount", "transaction_type", "timestamp", "is_fraud"},
        "synthetic_upi",
    )
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], format="ISO8601", utc=True)
    return _chronological_behavioural_featurize(work, "synthetic_upi")


def prepare_paysim_pipeline(df: pd.DataFrame, max_rows: int = 50000) -> PreparedDataset:
    """
    Separate pipeline for PaySim CSV schema:
    step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
    nameDest, oldbalanceDest, newbalanceDest, isFraud
    """
    _validate_columns(
        df,
        {"step", "type", "amount", "nameOrig", "nameDest", "isFraud"},
        "paysim",
    )
    work = df.iloc[:max_rows].copy()
    base_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    work["timestamp"] = work["step"].apply(lambda s: base_ts + timedelta(hours=int(s)))
    work["customer_id"] = work["nameOrig"].astype(str)
    work["receiver_id"] = work["nameDest"].astype(str)
    work["transaction_type"] = work["type"].astype(str)
    work["is_fraud"] = work["isFraud"].astype(int)
    return _chronological_behavioural_featurize(work, "paysim")


def prepare_banksim_pipeline(df: pd.DataFrame, max_rows: int = 50000) -> PreparedDataset:
    """
    Separate pipeline for BankSim CSV schema:
    step, customer, age, gender, zipcodeOri, merchant, zipMerchant, category, amount, fraud
    """
    _validate_columns(
        df,
        {"step", "customer", "merchant", "category", "amount", "fraud"},
        "banksim",
    )
    work = df.iloc[:max_rows].copy()
    base_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    for col in ("customer", "merchant", "category"):
        work[col] = work[col].astype(str).str.strip("'")
    work["timestamp"] = work["step"].apply(lambda s: base_ts + timedelta(days=int(s)))
    work["customer_id"] = work["customer"]
    work["receiver_id"] = work["merchant"]
    work["transaction_type"] = work["category"]
    work["is_fraud"] = work["fraud"].astype(int)
    return _chronological_behavioural_featurize(work, "banksim")


def prepare_creditcard_pipeline(df: pd.DataFrame, max_rows: int = 50000) -> PreparedDataset:
    """
    Separate pipeline for ULB Credit Card Fraud dataset:
    Time, V1..V28, Amount, Class.
    Since ULB Credit Card data has no customer_id, it cannot support
    per-customer behavioural profiling and runs purely on PCA + temporal/amount features.
    """
    v_cols = [f"V{i}" for i in range(1, 29)]
    _validate_columns(df, {"Time", "Amount", "Class", *v_cols}, "creditcard")
    work = df.iloc[:max_rows].sort_values("Time").reset_index(drop=True)
    base_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    timestamps = work["Time"].apply(lambda sec: base_ts + timedelta(seconds=float(sec)))

    feat_df = work[v_cols].copy()
    feat_df["amount"] = work["Amount"].astype(float)
    feat_df["log_amount"] = np.log1p(np.maximum(0.0, work["Amount"].astype(float)))
    feat_df["hour_sin"] = np.sin(2.0 * np.pi * ((work["Time"] % 86400.0) / 86400.0))
    feat_df["hour_cos"] = np.cos(2.0 * np.pi * ((work["Time"] % 86400.0) / 86400.0))

    feature_names = list(feat_df.columns)
    meta_df = pd.DataFrame(
        {
            "transaction_uid": [f"CC_{i}" for i in range(len(work))],
            "customer_id": ["ANONYMIZED_CC"] * len(work),
            "amount": work["Amount"].astype(float),
            "timestamp": timestamps,
            "has_sufficient_history": [False] * len(work),
            "history_count": [0] * len(work),
        }
    )
    return PreparedDataset(
        dataset_name="creditcard",
        feature_df=feat_df,
        target=work["Class"].astype(int),
        timestamps=timestamps,
        metadata_df=meta_df,
        base_feature_names=feature_names,
        full_feature_names=feature_names,
    )
