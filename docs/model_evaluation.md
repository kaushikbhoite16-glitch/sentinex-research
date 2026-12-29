# Model Evaluation & Experimental Results

All metrics below are directly measured from `backend/run_bootstrap.py` on a strict chronological 70/30 split of `backend/datasets/synthetic_upi_transactions.csv` (`train_size = 3065`, `test_size = 1314`, `test_fraud_count = 93`). The held-out test set was never used for oversampling, probability calibration, or threshold tuning. Probability calibration uses an internal chronological calibration slice (`FrozenEstimator` + sigmoid calibration) preserving the natural class prior.

## Active Production Model Suite (`v1_0_initial`)
- **Primary Classifier**: Calibrated `random_forest`
- **Confusion Matrix (0.50 cutoff)**: `TN = 1221`, `FP = 0`, `FN = 7`, `TP = 86`
- **Metrics**:
  - **PR-AUC**: `0.9947`
  - **ROC-AUC**: `0.9996`
  - **Precision**: `1.0000`
  - **Recall**: `0.9247`
  - **F1-Score**: `0.9609`
  - **Accuracy**: `0.9947` (reported for completeness only; PR-AUC and Precision/Recall are prioritized due to class imbalance)
  - **False Positive Rate (FPR)**: `0.0000`
  - **False Negative Rate (FNR)**: `0.0753`

## Comparative Experiments (Experiments 1–4)
Exported to `backend/datasets/experiment_results.csv` and `backend/datasets/experiment_summary.json`.

| Experiment | Description | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | FNR | Legit-Shift FPR | Verify % | Catch Rate (w/ Verify) | Latency (ms/tx) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `EXP_1` | Traditional Supervised (Base Features) | 0.7040 | 0.9462 | 0.8073 | 0.8242 | 0.9916 | 0.0303 | 0.0538 | 0.1885 | 0.0% | 0.9462 | 0.0210 |
| `EXP_2` | Supervised + Isolation Forest Anomaly | 0.6769 | 0.9462 | 0.7892 | 0.9513 | 0.9957 | 0.0344 | 0.0538 | 0.1990 | 0.0% | 0.9462 | 0.0455 |
| `EXP_3` | Supervised + Behavioural Features | 1.0000 | 0.9247 | 0.9609 | 0.9947 | 0.9996 | 0.0000 | 0.0753 | 0.0000 | 0.0% | 0.9247 | 0.0209 |
| `EXP_4` | Proposed (Stability + Uncertainty Control) | 1.0000 | 0.8495 | 0.9186 | 0.9947 | 0.9996 | 0.0000 | 0.1505 | 0.0000 | 7.61% | 1.0000 | 0.1909 |

### Key Observations
1. **Base Features Struggle Under Behavioural Shift (`EXP_1`, `EXP_2`)**: Without customer-relative behavioural features, legitimate spending shifts trigger an `18.85%`–`19.90%` false positive rate on `legit_shifted` transactions.
2. **Behavioural Context Dramatically Cuts False Positives (`EXP_3`)**: Adding leak-free pre-transaction customer windows raises PR-AUC from `0.8242` to `0.9947` and lowers FPR to `0.0000`, though `7.53%` of subtle frauds still slip past a rigid 0.50 cutoff (`Recall = 0.9247`).
3. **Uncertainty & Stability Control Eliminates Missed Frauds via Verification (`EXP_4`)**: Routing `7.61%` of ambiguous, sparse-history, or conflicting-signal transactions to `VERIFICATION REQUIRED` keeps automated `HIGH RISK` precision at `1.0000` (`FPR = 0.0000`) while capturing `100%` (`1.0000`) of test frauds across `HIGH RISK` + `VERIFICATION REQUIRED` at `<0.2 ms` per transaction.

### Limitations
- Evaluated on synthetic payment streams where fraud prevalence (`~5–7%`) is higher than real-world UPI fraud rates (`<0.1%`).
- `EXP_4` trades `7.61%` analyst/step-up verification volume for zero automated false blocks and complete fraud coverage in this synthetic testbed.

---

## PaySim Benchmark Evaluation (`PS_20174392719_1491204439457_log.csv`, `6,362,604` Cleaned Rows)

Chronological step-based split with zero post-transaction leakage (`newbalanceOrg`, `newbalanceDest`, `isFlaggedFraud` excluded):
- **Train (`step 1..440`)**: `6,009,605` raw rows (`4,943` fraud), sampled to `194,473` fit rows (`231,134` after training-only rebalancing).
- **Validation (`step 441..595`, natural prior)**: `234,861` rows (`1,620` fraud) — used for `FrozenEstimator` probability calibration and model selection.
- **Held-Out Test (`step 596..743`, natural prior)**: `118,138` rows (`1,634` fraud).

### Held-Out Test Comparison: Baseline (11 Tx-Only Features) vs Context-Aware (21 Pre-Tx + Historical Features)

| Pipeline & Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline: Logistic Regression | 0.9863 | 0.5279 | 0.1102 | 0.1823 | 0.9316 | 0.2830 |
| Baseline: Random Forest | 0.9896 | 0.9497 | 0.2656 | 0.4151 | 0.9476 | 0.5182 |
| Baseline: XGBoost | 0.9886 | 0.9360 | 0.1879 | 0.3129 | 0.9473 | 0.4850 |
| Context-Aware: Logistic Regression | 0.9924 | 0.8955 | 0.5141 | 0.6532 | 0.9915 | 0.7685 |
| Context-Aware: Random Forest | 0.9983 | 0.9705 | 0.9070 | 0.9377 | 0.9999 | 0.9951 |
| **Context-Aware: XGBoost (Primary)** | **0.9998** | **0.9897** | **0.9994** | **0.9945** | **1.0000** | **0.9991** |
| Isolation Forest (Anomaly @ 0.72) | 0.9656 | 0.1883 | 0.4492 | 0.2653 | 0.8838 | 0.1621 |

- **Primary PaySim Test Confusion Matrix (`xgboost`)**: `TN = 116,487`, `FP = 17`, `FN = 1`, `TP = 1,633`.
- **Proposed Decision Control on PaySim Test**: `LOW RISK = 95.92%`, `VERIFICATION REQUIRED = 3.45%`, `HIGH RISK = 0.62%`; automated `HIGH RISK` `Precision = 1.0000` (`TN = 116,504`, `FP = 0`, `TP = 734`), **Catch Rate including Verification = `0.9994` (`1,633 / 1,634`)**.
