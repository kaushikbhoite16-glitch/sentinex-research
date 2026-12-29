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
1. Place `PS_20174392719_1491204439457_log.csv` (PaySim) in `backend/datasets/` (gitignored automatically via `.gitignore`).
2. Run `backend\.venv\Scripts\python.exe backend\train_paysim.py` to execute full-dataset chunked EDA (`paysim_eda_report.json`), chronological Train (`step 1..440`) / Validation (`step 441..595`) / Held-Out Test (`step 596..743`) splitting, and leak-free training (`paysim_bundle_v1.joblib`, `paysim_evaluation_report.json`).

## PaySim Full-Dataset EDA & Limitations (`PS_20174392719_1491204439457_log.csv`)
- **Size**: `470.67 MB`, `6,362,620` raw rows (`6,362,604` cleaned rows after dropping `16` invalid `amount <= 0` rows; `0` missing values).
- **Duration & Fraud Rate**: `743` hourly steps (`31.0` days); `8,197` cleaned fraud transactions (`0.1288%`).
- **Transaction Types**: `CASH_OUT` (`2,237,484` rows, `4,100` fraud), `TRANSFER` (`532,909` rows, `4,097` fraud), `PAYMENT` (`2,151,495`, `0` fraud), `CASH_IN` (`1,399,284`, `0` fraud), `DEBIT` (`41,432`, `0` fraud).
- **Leakage Columns Excluded**: `newbalanceOrg`, `newbalanceDest`, and `isFlaggedFraud` are strictly excluded from all training and inference pipelines.
- **Documented Limitations**:
  - `6,353,291` unique `nameOrig` accounts exist (`9,298` with `>=2` txs, **`0` with `>=5` txs**), meaning PaySim cannot activate per-sender longitudinal behavioural stability (`min_history=5`), whereas `280,200` destinations (`nameDest`) have `>=5` txs for leak-free receiver velocity features.
  - PaySim contains no `device_id`, IP, or geolocation columns.
