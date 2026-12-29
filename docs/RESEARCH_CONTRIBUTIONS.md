# RESEARCH CONTRIBUTIONS & INNOVATION EVALUATION

**Research Title**: *Context-Aware Financial Fraud Detection Using Behavioural Stability and Uncertainty-Based Decision Control*

---

## 1. Separation of Established Techniques vs. Proposed Contributions

To preserve scientific integrity and avoid overstating novelty before peer review or patent screening, we explicitly separate **established methods** from **architectural and algorithmic contributions** evaluated in Sentinex Research:

### Established Techniques Reused
- Binary supervised classifiers (`LogisticRegression`, `RandomForestClassifier`, `XGBClassifier`).
- Unsupervised structural outlier scoring (`IsolationForest`).
- Post-hoc Platt sigmoid probability calibration (`CalibratedClassifierCV` + `FrozenEstimator`) and Brier/ECE measurement.
- Chronological splitting, training-only minority rebalancing, and imbalance-aware PR-AUC / ROC-AUC metrics.

### System & Methodological Contributions Supported by Evidence
1. **Decoupled Multi-Window Behavioural Stability (`0..100`) vs. Instantaneous Risk**:
   - Explicitly separates longitudinal baseline drift (`recent` vs `medium` vs `long` windows across spend, cadence, circular time-of-day, and receiver novelty) from instantaneous fraud prediction, while safeguarding insufficient-history customers (`< 5` verified transactions -> `INSUFFICIENT_HISTORY`, never penalized as fraud).
   - **Empirical Support**: Eliminated legitimate-shift false positives (`legit_shift_fpr`: `12.20% -> 0.00%`) and lifted Synthetic PR-AUC from `0.7888` (`Model A`) to `0.9952` (`Model B`).
2. **Multi-Source Epistemic Uncertainty & Error Stratification**:
   - Combines four orthogonal reliability indicators distinct from raw fraud probability: (i) boundary entropy/margin, (ii) heterogeneous cross-model spread (`LR`, `RF`, `XGBoost`), (iii) history sparsity penalty, and (iv) supervised-vs-anomaly OOD tension.
   - **Empirical Support**: Held-out `LOW` uncertainty had **`0.000%` binary error rate** on **both** PaySim (`116,633` rows) and Synthetic UPI (`1,022` rows), while `HIGH` uncertainty concentrated **`9.85%` (PaySim)** and **`50.00%` (Synthetic)** errors.
3. **Rule-Transparent Three-Way Decision Control (`LOW RISK` / `VERIFICATION REQUIRED` / `HIGH RISK`)**:
   - Uses validation-tuned thresholds to convert ambiguous, sparse-history, stability-conflicting, or high-uncertainty cases into bounded step-up verification rather than hard binary blocking.
   - **Empirical Support**: Eliminated all unnecessary automated blocks on PaySim (`FP`: `17 -> 0`, `automated FPR = 0.00000`, `96.55%` automatic coverage) and eliminated all missed borderline frauds on Synthetic UPI (`FN`: `8 -> 0`, `combined catch rate = 1.0000`, `93.24%` automatic coverage).
4. **Audit-Gated Verified Feedback Isolation**:
   - Enforces RBAC role separation and ensures only analyst-verified legitimate transactions mutate trusted baselines, preventing model-prediction poisoning and self-reinforcing drift.

---

## 2. Innovation Verdict & Readiness Before Paper / Patent Filing

- **Is the proposed architecture supported by evidence?** **Yes, as an operational fraud decision-control system.** Neither unsupervised anomaly detection alone (`Model C`, which worsened false positives) nor uncertainty gating alone (`Model D`, which still misclassified legitimate shifts) matched the combined `Model E` system (`0` false blocks + `100%` fraud catch with `6.76%` verification on Synthetic UPI; `0` false blocks + `99.94%` catch on PaySim).
- **Is it ready for patent filing or top-tier publication today?** **Not without one real-world empirical step.** Existing experiments prove efficacy on offline PaySim (`6.36M` rows, limited by exact-drain artifact and `0` multi-tx senders) and Controlled Longitudinal Synthetic UPI. Before academic peer review or patent prosecution, the team should complete **external validation on a real longitudinal payment/banking log with repeated senders (`>= 5` tx/user), device/IP metadata, and multi-month drift** (e.g., anonymized institutional UPI partner log or IEEE-CIS/BankSim extended evaluation).
