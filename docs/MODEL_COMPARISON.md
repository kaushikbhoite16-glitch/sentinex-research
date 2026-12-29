# MODEL COMPARISON REPORT

**Seed**: `42` | **Source Artifact**: `backend/datasets/phase5_validation_report.json`

All supervised and unsupervised models were evaluated on **identical chronological Train / Validation / Held-Out Test splits**. Probability calibration (`FrozenEstimator` Platt scaling) and Isolation Forest / Three-Way thresholds were fit strictly on the **Validation** split; **Held-Out Test** remained untouched until final evaluation.

---

## 1. Benchmark A: PaySim Full Context (`6,362,604` Cleaned Rows)

- **Train (`step 1..440`)**: `6,009,605` raw rows (`194,473` fit sample -> `231,134` balanced)
- **Validation (`step 441..595`, natural prior)**: `234,861` rows (`1,620` fraud, `0.6898%`)
- **Held-Out Test (`step 596..743`, natural prior)**: `118,138` rows (`1,634` fraud, `1.3831%`)

### Held-Out Test Results (`118,138` rows)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FP | FN | Train Time (s) | Infer Latency (ms/tx) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Context) | `0.9924` | `0.8955` | `0.5141` | `0.6532` | `0.9915` | `0.7685` | `98` | `794` | `3.421` | `0.00296` |
| Random Forest (Context) | `0.9983` | `0.9705` | `0.9070` | `0.9377` | `0.9999` | `0.9951` | `45` | `152` | `73.889` | `0.02585` |
| **XGBoost (Context — Artifact Caveat\*)** | **`0.9998`** | **`0.9897`** | **`0.9994`** | **`0.9945`** | **`1.0000`** | **`0.9991`** | `17` | `1` | `7.502` | `0.00338` |
| Isolation Forest (Unsupervised @ `0.80`) | `0.9746` | `0.2338` | `0.3421` | `0.2778` | `0.8838` | `0.1621` | `1,831` | `1,075` | `3.416` | `0.01763` |
| **Proposed Three-Way System** | `96.55%` Auto Cov | **`1.0000`** (Auto) | `0.4492` Auto / **`0.9994` w/ Verify** | - | - | - | **`0` (Auto)** | **`1` Missed** | - | `0.08584` |

*\*Note: As proven in `DATA_LEAKAGE_AUDIT.md`, XGBoost's `0.9991` PR-AUC benefits from PaySim's synthetic exact-balance-drain rule (`97.82%` of frauds drain `oldbalanceOrg` cleanly); without pre-tx balance-drain features, XGBoost achieves `PR-AUC = 0.6882` (`Random Forest = 0.6955`).*

### PaySim Calibration & Brier Score Audit (Held-Out Test)

| Model | Brier Score | ECE (10-Bin Uniform) | Notes |
|---|---:|---:|---|
| Uncalibrated XGBoost (`scale_pos_weight`) | `0.000161` | `0.000427` | Overconfident due to class weighting |
| **Calibrated XGBoost (Platt on Validation)** | **`0.000142`** | **`0.000193`** | **54.8% lower ECE** |
| Calibrated Random Forest | `0.000921` | `0.001057` | Well-calibrated secondary tree model |
| Calibrated Logistic Regression | `0.005957` | `0.002386` | Linear baseline boundary |

---

## 2. Benchmark B: Controlled Longitudinal Synthetic UPI (`4,379` Rows, 55 Customers)

*Clearly labelled synthetic benchmark used because PaySim has `0` originators with `>= 5` transactions.*
- **Train (`60%`)**: `2,627` rows (`129` fraud) | **Validation (`15%`)**: `657` rows (`37` fraud) | **Held-Out Test (`25%`)**: `1,095` rows (`75` fraud)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FP | FN | Train Time (s) | Infer Latency (ms/tx) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `0.9945` | `0.9859` | `0.9333` | `0.9589` | `0.9997` | `0.9960` | `1` | `5` | `0.065` | `0.00251` |
| **Random Forest (Primary Selected on Val)** | `0.9927` | **`1.0000`** | `0.8933` | `0.9437` | `0.9996` | `0.9952` | `0` | `8` | `1.408` | `0.02986` |
| XGBoost | `0.9936` | `0.9595` | `0.9467` | `0.9530` | `0.9996` | `0.9949` | `3` | `4` | `0.209` | `0.00400` |
| Isolation Forest (Unsupervised @ `0.80`) | `0.9534` | `0.5984` | `0.9733` | `0.7411` | `0.9888` | `0.7931` | `49` | `2` | `0.388` | `0.03735` |
| **Proposed Three-Way System** | `93.24%` Auto Cov | **`1.0000`** (Auto) | `0.8533` Auto / **`1.0000` w/ Verify** | - | - | - | **`0` (Auto)** | **`0` Missed** | - | `0.08463` |

### Honest Calibration Note on Synthetic Validation Split
- Uncalibrated Random Forest (`brier = 0.004912`, `ece = 0.011709`) slightly outperformed Sigmoid-Calibrated Random Forest (`brier = 0.007576`, `ece = 0.024599`) on Synthetic Test because fitting logistic Platt scaling on a small `657`-row validation split (`37` positives) softens sharp probabilities slightly near `0` and `1`.

---

## 3. Uncertainty Error-Rate Correlation (Held-Out Tests)

| Benchmark | Uncertainty Band | Samples (`%`) | Binary Error Rate | Mean Model Spread | Errors vs Correct Mean Uncertainty |
|---|---|---:|---:|---:|---|
| **PaySim Test (`118,138`)** | `LOW` | `116,633` (`98.73%`) | `0.000%` | `0.0030` | Errors: **`0.5807`** vs Correct: `0.1375` (`4.22x` higher; spread `0.8429` vs `0.0107`) |
| **PaySim Test** | `MODERATE` | `1,373` (`1.16%`) | `0.364%` | `0.5952` | |
| **PaySim Test** | `HIGH` | `132` (`0.11%`) | **`9.848%`** | `0.8413` | |
| **Synthetic Test (`1,095`)** | `LOW` | `1,022` (`93.33%`) | `0.000%` | `0.0155` | Errors: **`0.6258`** vs Correct: `0.0551` (`11.36x` higher; spread `0.5252` vs `0.0283`) |
| **Synthetic Test** | `MODERATE` | `59` (`5.39%`) | `1.695%` | `0.1945` | |
| **Synthetic Test** | `HIGH` | `14` (`1.28%`) | **`50.000%`** | `0.5518` | |

**Key Empirical Proof**: On both real-scale PaySim (`118,138` rows) and Synthetic longitudinal transactions (`1,095` rows), **`LOW` uncertainty rows had `0.000%` binary classification errors**, whereas **`HIGH` uncertainty rows concentrated `9.85%`–`50.00%` error rates**, validating uncertainty-based escalation mathematically.
