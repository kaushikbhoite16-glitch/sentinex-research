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
