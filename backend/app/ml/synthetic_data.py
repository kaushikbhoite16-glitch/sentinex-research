from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import numpy as np
import pandas as pd


TX_TYPES = ("P2P", "MERCHANT_QR", "BILL_PAY", "BANK_TRANSFER")
DEVICES = ("AND-PIXEL-01", "IOS-IPHONE-14", "AND-SAM-A54", "IOS-IPHONE-15", "WEB-CHROME-01")
LOCATIONS = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai", "Kolkata")


def generate_synthetic_upi_dataset(
    output_path: Path | None = None,
    seed: int = 42,
    num_customers: int = 55,
    days_span: int = 75,
) -> pd.DataFrame:
    """
    Generate a reproducible, clearly labelled synthetic UPI / digital payment
    dataset for research experimentation and immediate local testing.

    Limitations (explicitly documented):
    - Data is generated from parametric behavioural archetypes rather than
      real banking logs.
    - Fraud prevalence (~5.5%) is elevated relative to real-world retail UPI
      (<0.1%) so supervised classifiers and PR-AUC comparisons have sufficient
      positive cases in compact local runs.
    - Includes intentional non-fraud behavioural shifts (e.g. lifestyle/income
      change, legitimate large purchases) and borderline ambiguous fraud so
      uncertainty and behavioural stability controls can be meaningfully tested.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    start_dt = datetime(2026, 10, 1, 8, 0, 0, tzinfo=timezone.utc)
    rows: list[dict] = []
    tx_counter = 1

    # 50 established customers + 5 brand-new/sparse customers
    for c_idx in range(1, num_customers + 1):
        customer_id = f"CUST_{c_idx:03d}"
        is_sparse_customer = c_idx > (num_customers - 5)
        has_legit_shift = (not is_sparse_customer) and (c_idx % 7 == 0)

        archetype = rng.choice(["retail_salaried", "student", "small_merchant", "affluent"])
        if archetype == "student":
            base_amt = rng.uniform(180, 650)
            amt_cv = 0.45
            avg_gap_hours = rng.uniform(18, 36)
            preferred_hours = [11, 13, 18, 21]
        elif archetype == "small_merchant":
            base_amt = rng.uniform(1800, 6500)
            amt_cv = 0.50
            avg_gap_hours = rng.uniform(8, 18)
            preferred_hours = [10, 12, 16, 19]
        elif archetype == "affluent":
            base_amt = rng.uniform(3500, 12000)
            amt_cv = 0.40
            avg_gap_hours = rng.uniform(20, 42)
            preferred_hours = [9, 14, 17, 20]
        else:
            base_amt = rng.uniform(700, 2600)
            amt_cv = 0.42
            avg_gap_hours = rng.uniform(14, 28)
            preferred_hours = [9, 13, 18, 20]

        home_loc = LOCATIONS[c_idx % len(LOCATIONS)]
        primary_device = DEVICES[c_idx % len(DEVICES)]
        known_receivers = [f"RCV_{c_idx:03d}_{k}" for k in range(1, rng.randint(5, 10))]
        common_types = ["P2P", "MERCHANT_QR", "BILL_PAY"]

        if is_sparse_customer:
            # New customer with only 1 to 3 historical transactions near the end
            cur_dt = start_dt + timedelta(days=days_span - rng.randint(3, 10))
            n_tx = rng.randint(1, 3)
            for _ in range(n_tx):
                hr = rng.choice(preferred_hours)
                cur_dt = cur_dt.replace(hour=hr, minute=rng.randint(0, 59))
                amt = round(max(50.0, float(np_rng.lognormal(np.log(base_amt), 0.35))), 2)
                rows.append(
                    {
                        "transaction_uid": f"SYN_{tx_counter:06d}",
                        "customer_id": customer_id,
                        "receiver_id": rng.choice(known_receivers[:2]),
                        "amount": amt,
                        "transaction_type": rng.choice(common_types),
                        "timestamp": cur_dt.isoformat(),
                        "device_id": primary_device,
                        "location": home_loc,
                        "channel": "UPI",
                        "is_fraud": 0,
                        "pattern_tag": "new_customer_normal",
                    }
                )
                tx_counter += 1
                cur_dt += timedelta(hours=rng.uniform(12, 36))
            continue

        cur_dt = start_dt + timedelta(hours=rng.uniform(1, 36))
        end_dt = start_dt + timedelta(days=days_span)

        while cur_dt < end_dt:
            progress = (cur_dt - start_dt).total_seconds() / (days_span * 86400.0)
            # Legitimate behavioural shift in final 30% of timeline for selected customers
            shift_multiplier = 2.1 if (has_legit_shift and progress > 0.70) else 1.0
            active_hours = (
                [(h + 3) % 24 for h in preferred_hours]
                if (has_legit_shift and progress > 0.70)
                else preferred_hours
            )

            # Decide whether this event is normal, legitimate-unusual, or fraud
            roll = rng.random()
            # Slightly higher fraud density in later period to test temporal drift
            fraud_rate = 0.042 if progress < 0.7 else 0.068

            if roll < fraud_rate:
                fraud_mode = rng.choice(["takeover_burst", "high_value_mule", "borderline_stealth"])
                if fraud_mode == "takeover_burst":
                    # Unusual late-night hour, high amount, new receiver & device
                    tx_hour = rng.choice([1, 2, 3, 4])
                    tx_dt = cur_dt.replace(hour=tx_hour, minute=rng.randint(0, 59))
                    amt = round(base_amt * rng.uniform(5.2, 11.5), 2)
                    recv = f"MULE_{rng.randint(800, 999)}"
                    dev = rng.choice([d for d in DEVICES if d != primary_device])
                    loc = rng.choice([l for l in LOCATIONS if l != home_loc])
                    tx_type = rng.choice(["P2P", "BANK_TRANSFER"])
                elif fraud_mode == "high_value_mule":
                    tx_hour = rng.choice([0, 2, 5, 23])
                    tx_dt = cur_dt.replace(hour=tx_hour, minute=rng.randint(0, 59))
                    amt = round(base_amt * rng.uniform(6.5, 14.0), 2)
                    recv = f"MULE_{rng.randint(700, 799)}"
                    dev = primary_device if rng.random() < 0.4 else rng.choice(DEVICES)
                    loc = home_loc if rng.random() < 0.35 else rng.choice(LOCATIONS)
                    tx_type = "BANK_TRANSFER"
                else:
                    # Borderline / stealth fraud: moderate spike + new receiver, daytime/evening
                    tx_hour = rng.choice([15, 22, 23, 6])
                    tx_dt = cur_dt.replace(hour=tx_hour, minute=rng.randint(0, 59))
                    amt = round(base_amt * rng.uniform(2.8, 4.8), 2)
                    recv = f"RCV_NEW_{rng.randint(500, 699)}"
                    dev = primary_device
                    loc = home_loc
                    tx_type = "P2P"

                rows.append(
                    {
                        "transaction_uid": f"SYN_{tx_counter:06d}",
                        "customer_id": customer_id,
                        "receiver_id": recv,
                        "amount": amt,
                        "transaction_type": tx_type,
                        "timestamp": tx_dt.isoformat(),
                        "device_id": dev,
                        "location": loc,
                        "channel": "UPI",
                        "is_fraud": 1,
                        "pattern_tag": fraud_mode,
                    }
                )
                tx_counter += 1
                # Short follow-up gap on takeover burst
                if fraud_mode == "takeover_burst" and rng.random() < 0.45:
                    cur_dt += timedelta(minutes=rng.randint(15, 55))
                else:
                    cur_dt += timedelta(hours=rng.uniform(avg_gap_hours * 0.6, avg_gap_hours * 1.4))
            elif roll < fraud_rate + 0.045:
                # Legitimate unusual transaction (tests false-positive control!)
                tx_hour = rng.choice(active_hours)
                tx_dt = cur_dt.replace(hour=tx_hour, minute=rng.randint(0, 59))
                amt = round(base_amt * shift_multiplier * rng.uniform(2.4, 4.2), 2)
                recv = (
                    f"MERCH_LEGIT_{rng.randint(100, 140)}"
                    if rng.random() < 0.65
                    else rng.choice(known_receivers)
                )
                rows.append(
                    {
                        "transaction_uid": f"SYN_{tx_counter:06d}",
                        "customer_id": customer_id,
                        "receiver_id": recv,
                        "amount": amt,
                        "transaction_type": rng.choice(["MERCHANT_QR", "BILL_PAY", "BANK_TRANSFER"]),
                        "timestamp": tx_dt.isoformat(),
                        "device_id": primary_device,
                        "location": home_loc,
                        "channel": "UPI",
                        "is_fraud": 0,
                        "pattern_tag": "legit_high_value_or_new_merchant",
                    }
                )
                tx_counter += 1
                cur_dt += timedelta(hours=rng.uniform(avg_gap_hours * 0.6, avg_gap_hours * 1.5))
            else:
                # Normal routine transaction
                tx_hour = rng.choice(active_hours)
                tx_dt = cur_dt.replace(hour=tx_hour, minute=rng.randint(0, 59))
                sigma = amt_cv * 0.75
                amt = round(
                    max(40.0, float(np_rng.lognormal(np.log(base_amt * shift_multiplier), sigma))),
                    2,
                )
                recv = (
                    rng.choice(known_receivers)
                    if rng.random() < 0.90
                    else f"RCV_OCC_{c_idx}_{rng.randint(1, 4)}"
                )
                rows.append(
                    {
                        "transaction_uid": f"SYN_{tx_counter:06d}",
                        "customer_id": customer_id,
                        "receiver_id": recv,
                        "amount": amt,
                        "transaction_type": rng.choice(common_types),
                        "timestamp": tx_dt.isoformat(),
                        "device_id": primary_device,
                        "location": home_loc,
                        "channel": "UPI",
                        "is_fraud": 0,
                        "pattern_tag": "legit_shifted" if (has_legit_shift and progress > 0.70) else "normal",
                    }
                )
                tx_counter += 1
                cur_dt += timedelta(hours=rng.uniform(avg_gap_hours * 0.55, avg_gap_hours * 1.6))

    df = pd.DataFrame(rows)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"], format="ISO8601", utc=True)
    df = df.sort_values("timestamp_dt").drop(columns=["timestamp_dt"]).reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df
