# STATISTICAL VALIDATION REPORT (PHASE 6)

**Machine-Readable Output**: `backend/datasets/phase6_validation_report.json` (`32.21 KB`)  
**Total Statistical Execution Time**: `816.05s` (executed locally)

---

## 1. Multi-Seed Reproducibility Tests

### A. Longitudinal Synthetic UPI (`5` Seeds: `7, 21, 42, 84, 128`, Held-Out Test `1,095` Rows)
*Synthetic benchmark used for multi-window customer behavioural stability validation.*

| Model & Metric | Mean ± Std Dev | Min – Max |
|---|---:|---:|
| `Model A` Baseline PR-AUC | `0.8491 ± 0.0488` | `0.7888 – 0.8981` |
| `Model A` Baseline F1 | `0.8427 ± 0.0063` | `0.8333 – 0.8485` |
| `Model A` Legit-Shift FPR | `0.1256 ± 0.0081` | `0.1220 – 0.1402` |
| `Model B` (+Behavioural Stability) PR-AUC | **`0.9955 ± 0.0008`** | `0.9943 – 0.9964` |
| `Model B` (+Behavioural Stability) F1 | `0.9437 ± 0.0000` | `0.9437 – 0.9437` |
| `Model B` Legit-Shift FPR | **`0.0000 ± 0.0000`** | `0.0000 – 0.0000` |
| `Model C` (+Isolation Forest Anomaly) PR-AUC | `0.9306 ± 0.0069` | `0.9207 – 0.9388` |
| `Model C` (+Isolation Forest Anomaly) F1 | `0.8259 ± 0.0107` | `0.8121 – 0.8415` |
| `Model C` Legit-Shift FPR | **`0.1390 ± 0.0100`** | `0.1220 – 0.1463` |
| `Model E` Complete Auto Precision | **`1.0000 ± 0.0000`** | `1.0000 – 1.0000` |
| `Model E` Complete Catch Rate (w/ Verify) | **`1.0000 ± 0.0000`** | `1.0000 – 1.0000` |
| `Model E` Verification Rate | `7.234% ± 0.4525%` | `6.76% – 7.76%` |
| `Model E` Auto FPR | **`0.0000 ± 0.0000`** | `0.0000 – 0.0000` |

### B. PaySim Chronological Test (`3` Seeds: `7, 21, 42`, Held-Out Test `118,138` Rows)

| Variant | PR-AUC (Mean ± Std) | F1-Score (Mean ± Std) |
|---|---:|---:|
| Context XGBoost (With Balance Drain) | `0.9992 ± 0.0001` | `0.9946 ± 0.0002` |
| Hardened XGBoost (No Drain Shortcut) | `0.6880 ± 0.0003` | `0.5219 ± 0.0020` |
| Baseline XGBoost (Tx-Only) | `0.4876 ± 0.0042` | `0.3041 ± 0.0146` |

---

## 2. Stratified 95% Bootstrap Confidence Intervals

### PaySim Held-Out Test (`500` Stratified Bootstrap Resamples, `n = 118,138`)

| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | F1-Score [95% CI] | FPR [95% CI] |
|---|---|---|---|---|
| Context XGBoost | `0.9991 [0.9984, 0.9997]` | `1.0000 [1.0000, 1.0000]` | `0.9944 [0.9918, 0.9966]` | `0.0001 [0.0001, 0.0002]` |
| Context Random Forest | `0.9951 [0.9939, 0.9964]` | `0.9999 [0.9999, 1.0000]` | `0.9377 [0.9290, 0.9452]` | `0.0004 [0.0003, 0.0005]` |
| Context Logistic Regression | `0.7690 [0.7505, 0.7865]` | `0.9915 [0.9906, 0.9924]` | `0.6533 [0.6308, 0.6728]` | `0.0008 [0.0007, 0.0010]` |
| Hardened XGBoost (No Drain) | `0.6876 [0.6665, 0.7075]` | `0.9740 [0.9710, 0.9767]` | `0.5221 [0.4967, 0.5486]` | `0.0002 [0.0001, 0.0003]` |
| Baseline XGBoost (Tx Only) | `0.4844 [0.4608, 0.5079]` | `0.9472 [0.9432, 0.9511]` | `0.3127 [0.2862, 0.3388]` | `0.0002 [0.0001, 0.0003]` |

### Synthetic Longitudinal Held-Out Test (`1,000` Stratified Bootstrap Resamples, `n = 1,095`)

| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | F1-Score [95% CI] | FPR [95% CI] |
|---|---|---|---|---|
| Logistic Regression (Context) | `0.9960 [0.9896, 0.9997]` | `0.9997 [0.9992, 1.0000]` | `0.9587 [0.9231, 0.9865]` | `0.0010 [0.0000, 0.0029]` |
| Random Forest (Context) | `0.9953 [0.9886, 0.9993]` | `0.9996 [0.9991, 0.9999]` | `0.9431 [0.8971, 0.9796]` | `0.0000 [0.0000, 0.0000]` |
| XGBoost (Context) | `0.9950 [0.9874, 0.9996]` | `0.9996 [0.9990, 1.0000]` | `0.9533 [0.9139, 0.9865]` | `0.0029 [0.0000, 0.0069]` |
| Baseline RF (`Model A`) | `0.7926 [0.6838, 0.8999]` | `0.9899 [0.9839, 0.9948]` | `0.8410 [0.7848, 0.8931]` | `0.0197 [0.0118, 0.0285]` |

---

## 3. Exact Statistical Significance Comparisons (McNemar & Paired Bootstrap)

| Benchmark & Pairwise Comparison | Exact McNemar `p` | Significant (`p < 0.05`) | Paired `Δ PR-AUC` [95% CI] |
|---|---:|:---:|---|
| PaySim: Context XGBoost vs Context RF | `0.0` | **Yes** | `+0.0040 [+0.0026, +0.0053]` |
| PaySim: Context XGBoost vs Hardened No-Drain XGBoost | `0.0` | **Yes** | `+0.3115 [+0.2917, +0.3330]` |
| PaySim: Hardened XGBoost (+Step History) vs Baseline XGBoost | `0.0` | **Yes** | `+0.2032 [+0.1895, +0.2179]` |
| Synthetic: `Model B` (Context+Stability) vs `Model A` (Baseline) | `0.000912` | **Yes** | `+0.2027 [+0.0947, +0.3082]` |
| Synthetic: `Model C` (+Anomaly) vs `Model A` (Baseline) | `0.375` | **No** | `+0.1292 [+0.0511, +0.2054]` |
| Synthetic (`legit_shifted`): `Model B` vs `Model A` | `0.000002` | **Yes** | (All legit shift false positives eliminated) |
| Synthetic (`legit_shifted`): `Model C` vs `Model A` | `0.125` | **No** | (No statistically significant improvement; worsened errors) |

---

## 4. Validation Threshold Sensitivity & Verification Trade-Off

Evaluated strictly on **Validation splits** (`PaySim Val = 234,861`; `Synthetic Val = 657`):
- **PaySim Validation**: Across `(0.15, 0.55, 0.42)` to `(0.40, 0.75, 0.62)`, verification load stabilizes at **`3.50%–3.55%`** (`96.45%–96.50%` automatic coverage), keeping **`auto_precision = 1.0000` (`0` FP)** and **`combined_catch_rate = 1.0000`**, while raising `auto_fraud_recall` from `0.3679` (`max_unc = 0.42`) to **`0.4395`** (`max_unc >= 0.52`).
- **Synthetic Validation**: Pareto minimum verification load occurs at `(low_risk_prob_max = 0.25, high_risk_prob_min = 0.60, max_uncertainty = 0.52)` with **`5.48%`** verification workload (`94.52%` automatic coverage), **`0.8649`** auto recall, **`1.0000`** auto precision, **`0` auto FP**, and **`1.0000`** combined catch rate.

---

## 5. Shifting Fraud Prevalence Stress Test (`0.2%` to `10.0%` on PaySim Test)

| Simulated Fraud Prevalence | Binary Precision (`@0.50`) | ROC-AUC | PR-AUC | Three-Way Auto Precision | Three-Way Catch Rate | Verification Rate | Auto FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.2%` (1 in 500) | `0.9365` | `1.0000` | `0.9969` | **`1.0000`** | `1.0000` | `2.87%` | `0.00000` |
| `0.5%` | `0.9736` | `1.0000` | `0.9981` | **`1.0000`** | `1.0000` | `2.95%` | `0.00000` |
| `1.0%` | `0.9842` | `1.0000` | `0.9986` | **`1.0000`** | `0.9992` | `3.19%` | `0.00000` |
| `2.0%` | `0.9908` | `1.0000` | `0.9994` | **`1.0000`** | `0.9996` | `3.81%` | `0.00000` |
| `5.0%` | `0.9971` | `1.0000` | `0.9999` | **`1.0000`** | `0.9995` | `5.36%` | `0.00000` |
| `10.0%` | `0.9984` | `1.0000` | `0.9999` | **`1.0000`** | `0.9995` | `8.00%` | `0.00000` |

**Finding**: Under ultra-low fraud prevalence (`0.2%`), binary classification precision falls to `0.9365` (`6.35%` false blocks) even while ROC-AUC stays `1.0000`, whereas Three-Way Decision Control preserves `1.0000` automated precision (`0.00000` auto FPR) with only `2.87%` verification load.
