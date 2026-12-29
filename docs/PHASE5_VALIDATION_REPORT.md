# PHASE 5 — SCIENTIFIC VALIDATION REPORT

**Project**: Sentinex Research — Context-Aware Financial Fraud Detection Using Behavioural Stability and Uncertainty-Based Decision Control  
**Baseline Commit**: `00e62fe`  
**Random Seed**: `42` | **Total Validation Runtime**: `268.35s` (executed locally)  
**Machine-Readable Report**: `backend/datasets/phase5_validation_report.json` (`83.58 KB`)

---

## 1. Executive Summary

Phase 5 subjected both our **PaySim 6.36M-row benchmark** and our **Controlled Longitudinal Synthetic UPI benchmark** (`4,379` transactions, `55` customers) to rigorous scientific auditing across seven criteria: data leakage, cross-model benchmarking, behavioural stability validation, probability calibration & uncertainty error correlation, validation-tuned three-way decision control, ablation decomposition (`Models A–E`), and innovation honesty.

### Headline Verdicts
1. **Why PaySim XGBoost Achieved `0.9991` PR-AUC**: No post-transaction columns (`newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`), future records, or duplicate rows leaked across splits (`0` exact row duplicates across `6,362,604` rows). However, **PaySim's synthetic fraud generator drains exact originator balance (`|oldbalanceOrg - amount| < 0.01`, `oldbalanceOrg > 0`) in `97.82%` of frauds (`8,018 / 8,197`) versus `1 / 6,354,407` legitimate transactions (`0.000016%`)**. Removing pre-transaction balance-drain features reduces PaySim XGBoost PR-AUC from `0.9991` to `0.6882` (Random Forest `0.6955`), proving that `0.9991` reflects a simulator artifact rather than transferable real-world fraud subtlety.
2. **PaySim Cannot Validate Individual Customer Stability**: `0` out of `6,353,291` PaySim originators have `>= 5` transactions. Individual multi-window behavioural stability validation must therefore use our clearly labelled Controlled Longitudinal Synthetic UPI benchmark (`Train 60% / Val 15% / Held-Out Test 25%`).
3. **Uncertainty Strongly Correlates With Errors**:
   - **PaySim Test (`118,138` rows, `18` binary errors)**: `LOW` uncertainty has `0.000%` error rate vs `HIGH` uncertainty at `9.848%` (`misclassified_mean_uncertainty = 0.5807` vs `0.1375`; `misclassified_mean_spread = 0.8429` vs `0.0107`).
   - **Synthetic UPI Test (`1,095` rows, `8` binary errors)**: `LOW` uncertainty has `0.000%` error rate vs `HIGH` uncertainty at `50.000%` (`misclassified_mean_uncertainty = 0.6258` vs `0.0551`).
4. **Three-Way Decision Control Outperforms Binary `@0.50` on Safety & Operational Precision**:
   - **PaySim Test**: Eliminates all unnecessary automated blocks (`FP`: `17 -> 0`, `automated_false_positive_rate = 0.00000`, `automated_high_risk_precision = 1.0000`) while keeping combined catch rate at `0.9994` (`3.45%` verification load, `96.55%` automatic coverage).
   - **Synthetic Longitudinal Test**: Eliminates all missed borderline frauds (`frauds_missed`: `8 -> 0`, `combined_catch_rate = 1.0000`) and maintains `0.0000` legitimate-shift FPR at `6.76%` verification load (`93.24%` automatic coverage).
5. **Honest Ablation Finding**: Naive integration of Isolation Forest (`Model C`) **hurt precision (`0.7753 -> 0.7447`) and worsened legitimate-shift false positives (`0.1220 -> 0.1463`)** when added without behavioural stability and uncertainty gating (`Model E`).

---

## 2. Reproducible Experiment Configuration

| Parameter | PaySim Benchmark | Controlled Longitudinal Synthetic UPI |
|---|---|---|
| Dataset File | `PS_20174392719_1491204439457_log.csv` (`470.67 MB`) | `synthetic_upi_transactions.csv` (`4,379` rows) |
| Clean Record Count | `6,362,604` (`16` dropped `amount <= 0`) | `4,379` (`55` customers, `75` days) |
| Chronological Split | Train `step 1..440` (`6,009,605` raw / `194,473` fit / `231,134` balanced) \| Val `441..595` (`234,861`) \| Test `596..743` (`118,138`) | Train `60%` (`2,627`) \| Val `15%` (`657`) \| Test `25%` (`1,095`) |
| Seed | `42` | `42` |
| Validation-Only Selection | Platt sigmoid calibration + Decision thresholds tuned strictly on Validation | Platt sigmoid calibration + Decision thresholds tuned strictly on Validation |
| Selected Decision Config | `low_risk_prob_max = 0.25`, `high_risk_prob_min = 0.60`, `max_uncertainty = 0.52` | `low_risk_prob_max = 0.25`, `high_risk_prob_min = 0.60`, `max_uncertainty = 0.52` |

---

## 3. Summary Index of Companion Documents
- [`DATA_LEAKAGE_AUDIT.md`](./DATA_LEAKAGE_AUDIT.md) — Leakage checks, PaySim exact-drain proof (`8,018 / 8,197`), schema typo fix (`newbalanceOrig`), and No-Drain-Shortcut counterfactual (`PR-AUC 0.6882`).
- [`MODEL_COMPARISON.md`](./MODEL_COMPARISON.md) — Full benchmark tables (LR, RF, XGBoost, Isolation Forest, Proposed System), PR curves, Brier scores, ECE, and inference latencies.
- [`ABLATION_STUDY.md`](./ABLATION_STUDY.md) — Controlled `Models A–E` ablation, Three-Way vs Binary comparison, and Behavioural Stability subgroup validation.
- [`RESEARCH_CONTRIBUTIONS.md`](./RESEARCH_CONTRIBUTIONS.md) — Clear separation of standard baselines vs genuine Sentinex architectural contributions.
- [`RESEARCH_LIMITATIONS.md`](./RESEARCH_LIMITATIONS.md) — Unvarnished limitations across PaySim sparsity, synthetic evaluation, prior drift, and patent/paper readiness.
