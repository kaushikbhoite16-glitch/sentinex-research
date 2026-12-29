# DATA LEAKAGE AUDIT REPORT

**Audited Codebase**: `backend/app/ml/paysim_research.py`, `backend/app/ml/pipelines.py`, `backend/app/ml/trainer.py`, `backend/app/research/phase5_validation.py`  
**Audit Status**: `CLEAN_WITH_SIMULATOR_ARTIFACT_WARNING`  
**Seed**: `42`

---

## 1. Why XGBoost Achieved PR-AUC = 0.9991 on PaySim

In Phase 4, Context-Aware XGBoost achieved **PR-AUC = `0.9991`** (`ROC-AUC = 1.0000`, `F1 = 0.9945`, `TN = 116,487`, `FP = 17`, `FN = 1`, `TP = 1,633`) on PaySim's held-out test set (`step 596..743`, `118,138` rows). Phase 5 investigated whether this score reflects target/future leakage or a simulator artifact.

### Forensic Scan Across All 6,362,604 Cleaned PaySim Records
1. **Exact Post-Transaction Balance & Rule Columns Were Never Loaded**:
   - The actual Kaggle PaySim CSV header is:
     `['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig', 'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud', 'isFlaggedFraud']`
   - Both `paysim_research.py` and `phase5_validation.py` enforce `use_cols = ['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'nameDest', 'oldbalanceDest', 'isFraud']`. None of `newbalanceOrig`, `newbalanceDest`, or `isFlaggedFraud` enter the model.
   - **Code Defect Found & Fixed**: `PAYSIM_EXCLUDED_LEAKAGE_COLUMNS` in `backend/app/ml/paysim_research.py` previously spelled `"newbalanceOrg"` instead of the Kaggle CSV's actual spelling `"newbalanceOrig"`. Updated to explicitly exclude both `"newbalanceOrig"` and `"newbalanceOrg"`.
2. **Exact Balance-Depletion Simulator Artifact (`amount_to_oldbalance_org_ratio ≈ 1.0`)**:
   - Although `oldbalanceOrg` is a pre-transaction column (known *before* authorization, so it is **not** post-transaction temporal leakage), PaySim's synthetic agent engine simulates fraud by **emptying the sender's entire account (`|oldbalanceOrg - amount| < 0.01`, `oldbalanceOrg > 0`) almost exclusively on fraud rows**:
     - **Train (`step 1..440`)**: `4,835 / 4,943` fraud rows (`97.82%`) drain exact balance vs **`1` / `6,004,662`** legitimate rows.
     - **Validation (`step 441..595`)**: `1,599 / 1,620` fraud rows (`98.70%`) drain exact balance vs **`0` / `233,241`** legitimate rows.
     - **Held-Out Test (`step 596..743`)**: `1,584 / 1,634` fraud rows (`96.94%`) drain exact balance vs **`0` / `116,504`** legitimate rows.
     - **Total**: **`8,018 / 8,197` (`97.82%`) fraud vs `1 / 6,354,407` (`0.000016%`) legit**.
   - This single simulator pattern (`amount_to_oldbalance_org_ratio`) accounted for `0.7018` normalized feature importance in XGBoost. In real banking/UPI traffic, legitimate users routinely clear full wallet balances (`ratio = 1.0`), whereas attackers frequently drain partially (`ratio < 1.0`). Therefore, `0.9991` PR-AUC on PaySim **does not measure realistic real-world UPI discriminability**.

---

## 2. Seven-Point Leakage Verification Matrix

| Check | Result | Measured Evidence |
|---|---|---|
| 1. Target Leakage | **PASS** | `isFraud`, `isFlaggedFraud`, `is_fraud` never appear in feature matrices (`PAYSIM_CONTEXT_FEATURES`, `BASE_TX_FEATURES`, `BEHAVIOURAL_FEATURES`). |
| 2. Post-Transaction Features | **PASS (Typo Fixed)** | `newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud` excluded at CSV read (`use_cols`). Fixed `newbalanceOrg` -> `newbalanceOrig` spelling in `PAYSIM_EXCLUDED_LEAKAGE_COLUMNS`. |
| 3. Future Information Leakage | **PASS** | PaySim processes chunk-by-chunk sorted by `step`, updating `orig_state`/`dest_state` strictly *after* scoring step `s`. `CustomerBehaviourProfiler` filters `_ensure_utc(r.timestamp) < target_ts`. |
| 4. Cross-Split Duplicate Records | **PASS** | `0` exact duplicate transaction tuples across `6,362,604` PaySim rows and `0` across `4,379` Synthetic UPI rows. |
| 5. Preprocessing & Resampling Leakage | **PASS** | `_training_only_rebalance`, `StandardScaler`, and `IsolationForest` fit only on Train fit slice. Platt sigmoid calibration (`FrozenEstimator`) and thresholds fit strictly on Validation. Held-Out Test untouched. |
| 6. Chronological Splitting | **PASS (Prior Shift Noted)** | PaySim split cleanly by hourly `step` (`1..440` Train, `441..595` Val, `596..743` Test). **Distribution shift noted**: PaySim fraud rate increases `16.8x` from Train (`0.0822%`) -> Val (`0.6898%`) -> Test (`1.3831%`) as simulated legitimate activity slows in later days. |
| 7. Artifact / Shortcut Features | **WARNING — ARTIFACT CONFIRMED** | Pre-tx `oldbalanceOrg` causes `amount == oldbalanceOrg` exact-drain shortcut (`97.82%` of frauds vs `0.000016%` of legit). Counterfactual test run below. |

---

## 3. Corrective Action: Hardened No-Drain-Shortcut Counterfactual (PaySim Test)

To isolate genuine transaction + step-lagged `nameOrig`/`nameDest` velocity signal from the `oldbalance*` simulator balance-drain shortcut, we re-trained Random Forest and XGBoost on **Hardened PaySim Context (`16` features)** excluding `log_oldbalance_org`, `log_oldbalance_dest`, `amount_to_oldbalance_org_ratio`, `is_zero_oldbalance_orig`, and `is_zero_oldbalance_dest`:

| Model (PaySim Held-Out Test, `118,138` rows) | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost (With Pre-Tx Balances — Artifact Present) | `0.9897` | `0.9994` | `0.9945` | `1.0000` | `0.9991` | `17` | `1` |
| **XGBoost (No-Drain-Shortcut Hardened)** | `0.9607` | `0.3592` | `0.5229` | `0.9740` | **`0.6882`** | `24` | `1,047` |
| **Random Forest (No-Drain-Shortcut Hardened)** | `0.9699` | `0.3752` | `0.5410` | `0.9727` | **`0.6955`** | `19` | `1,021` |

**Conclusion**: Without the synthetic exact-balance-drain rule, PaySim PR-AUC drops from `0.9991` to `0.6882–0.6955` (up from `0.4850–0.5182` transaction-only baseline via step-lagged destination velocity). Future research evaluations must report **both** figures whenever PaySim is used.
