# Dataset Documentation

## Supported Pipelines (Kept Strictly Separate)

Unrelated datasets are **never merged** into a single training table. Each supported dataset has its own schema validation and preprocessing pipeline in `backend/app/ml/pipelines.py`:

| Pipeline | Key Schema Columns | Behavioural Profiling Supported? |
|---|---|---|
| `synthetic_upi` | `customer_id, receiver_id, amount, transaction_type, timestamp, device_id, location, is_fraud` | Yes (full pre-tx windows) |
| `paysim` | `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud` | Yes (mapped via `nameOrig`) |
| `banksim` | `step, customer, age, gender, zipcodeOri, merchant, zipMerchant, category, amount, fraud` | Yes (mapped via `customer`) |
| `creditcard` | `Time, V1..V28, Amount, Class` | No (anonymized PCA without customer ID; uses PCA + temporal/amount features only) |

## Default Sample Dataset (`backend/datasets/synthetic_upi_transactions.csv`)
Generated deterministically (`seed=42`) by `backend/app/ml/synthetic_data.py` across 55 simulated customers over 75 days:
- **Customer Archetypes**: `retail_salaried`, `student`, `small_merchant`, `affluent`, plus 5 sparse/new customers with 1–3 transactions.
- **Legitimate Edge Cases**:
  - Gradual legitimate spending/timing shifts in the final 30% of the timeline (`legit_shifted`) to test behavioural stability false-positive control.
  - Legitimate occasional high-value payments or new merchants (`legit_high_value_or_new_merchant`).
- **Fraud Patterns**:
  - Account takeover bursts (`takeover_burst`), high-value mule transfers (`high_value_mule`), and subtle borderline stealth attacks (`borderline_stealth`).

### Replacing with a Real / Benchmark Dataset
1. Place a PaySim, BankSim, or ULB Credit Card CSV in `backend/datasets/`.
2. Call `prepare_paysim_pipeline(df)`, `prepare_banksim_pipeline(df)`, or `prepare_creditcard_pipeline(df)` followed by `train_fraud_model_suite(...)` from `app.ml.trainer`.
