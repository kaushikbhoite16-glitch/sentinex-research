# Context-Aware Financial Fraud Detection Using Decoupled Behavioural Stability and Uncertainty-Based Three-Way Decision Control

**Structured Research Paper Draft — Sentinex Research**

---

## Abstract

Conventional real-time payment fraud detectors rely primarily on binary classifiers trained over single-transaction or short-window features and enforce hard approve/block cutoffs. In operational digital payment networks such as UPI and mobile money, rigid binary thresholding creates two structural failures: (i) gradual legitimate changes in customer spending or schedule trigger elevated false-positive blocks, and (ii) transactions with high epistemic uncertainty—caused by unseen customer histories, classifier disagreement, or out-of-distribution novelty—are forced into error-prone automated decisions. We present **Sentinex**, an open, reproducible fraud decision-control architecture that decouples a multi-window **Behavioural Stability Index (0–100)** from instantaneous fraud probability, quantifies **multi-source epistemic uncertainty** (boundary entropy, cross-classifier spread, verified-history sparsity, and supervised-vs-anomaly tension), and enforces **three-way decision control** (`LOW RISK`, `VERIFICATION REQUIRED`, `HIGH RISK`) gated by audit-logged human verification feedback. Using strict chronological Train/Validation/Held-Out Test splits, we audit both **PaySim (`6,362,604` cleaned rows)** and a clearly labelled **Controlled Longitudinal Synthetic UPI benchmark (`4,379` transactions, `55` customers)**. Our forensic audit uncovers why PaySim XGBoost attains `PR-AUC = 0.9991` (`0.9992 ± 0.0001` across seeds): `97.82%` of PaySim frauds (`8,018 / 8,197`) empty exact `oldbalanceOrg` versus `0.000016%` of legitimate rows; removing this balance-drain shortcut drops PaySim PR-AUC to `0.6880 ± 0.0003`. Across held-out tests on both benchmarks, `LOW` uncertainty predictions yield `0.000%` binary error rate whereas `HIGH` uncertainty concentrates `9.848%` (PaySim) and `50.000%` (Synthetic UPI) error rates. On PaySim, three-way control eliminates all unnecessary automated blocks (`17 -> 0` false positives, `McNemar p = 0.0`) at `3.45%` verification workload; on Synthetic UPI across 5 seeds, the complete system eliminates legitimate-shift false positives (`12.56% ± 0.81% -> 0.00%`, `McNemar p = 2e-6`) and catches `100.0%` of borderline frauds via `7.23% ± 0.45%` verification escalation.

**Keywords:** Financial Fraud Detection, Behavioural Stability, Epistemic Uncertainty, Three-Way Decisions, Selective Classification, Data Leakage Audit, PaySim, Digital Payments.

---

## 1. Introduction

Real-time digital payment rails such as India's Unified Payments Interface (UPI) require sub-second fraud screening under extreme class imbalance (`<0.2%` fraud prevalence in realistic settings) and continuously evolving user habits. Most deployed and academic fraud detection pipelines optimize a scalar risk score $\hat{p}(y=1 \mid x)$ via supervised models (Logistic Regression, Random Forest, XGBoost) and threshold it directly at a binary cutoff. When a salaried user receives an increment, relocates, or transacts with a new merchant, a model trained without explicit baseline stability measures frequently misinterprets normal drift as fraud. Conversely, novel fraud tactics or sparse new accounts produce high predictive uncertainty where forced binary decisions either block genuine users or clear subtle compromises.

---

## 2. Problem Statement

Given an incoming payment $x_t$ for customer $c$ at timestamp $t$, let $\mathcal{H}_{<t}^{(c)}$ denote strictly prior **human-verified legitimate** transactions (`timestamp < t`). A reliable decision controller must answer four operational questions without future data leakage:
1. Does $x_t$ deviate from $\mathcal{H}_{<t}^{(c)}$?
2. Is the customer's baseline shifting gradually across recent, medium, and long-term horizons, or is history too sparse (`|\mathcal{H}_{<t}^{(c)}| < 5`)?
3. How reliable is the ensemble fraud probability $\hat{p}_t$?
4. Should $x_t$ be automatically cleared (`LOW RISK`), held/blocked (`HIGH RISK`), or deferred to human/step-up confirmation (`VERIFICATION REQUIRED`)?

---

## 3. Literature Review & Research Gap

- **Benchmarking & Drift**: Lopez-Rojas et al. introduced **BankSim** (2014) and **PaySim** (2016, ISBN `978-88-97999-76-8`; extended 2018, DOI `10.1504/IJSPM.2018.093756`). Dal Pozzolo et al. (2018, DOI `10.1109/TNNLS.2017.2736643`) formalized realistic credit-card fraud modeling with verification latency, class imbalance, and concept drift, emphasizing that alert feedback and delayed ground truth must be separated.
- **Supervised & Unsupervised Scoring**: Breiman (2001, DOI `10.1023/A:1010933404324`), Chen & Guestrin (2016, DOI `10.1145/2939672.2939785`), and Liu, Ting, & Zhou (2008, DOI `10.1109/ICDM.2008.17`) provide strong classifiers and path-length anomaly detectors, while Platt (1999) and Guo et al. (2017, `arXiv:1706.04599`) show post-hoc probability calibration lowers Expected Calibration Error (ECE).
- **Reject Option, Selective Classification & Three-Way Decisions**: Chow (1970, DOI `10.1109/TIT.1970.1054406`), Yao (2010, DOI `10.1016/j.ins.2009.09.021`; 2011, DOI `10.1016/j.ins.2010.11.019`), Geifman & El-Yaniv (2017, `arXiv:1705.08500`), and Lakshminarayanan et al. (2017) establish error-reject tradeoffs and ensemble disagreement uncertainty.

**Research Gap**: Existing prior art (including patents `US7908645`, `US9185095`, `US10332116B2`, `US11301555B2`) treats behavioural deviation or intermediate risk probabilities monolithically. Few reproducible pipelines simultaneously (i) decouple longitudinal *stability* from instantaneous *fraud risk*, (ii) fuse ensemble disagreement, sparsity, anomaly-vs-supervised tension, and boundary margin into explicit epistemic uncertainty, (iii) audit large benchmarks like PaySim for exact-drain simulator artifacts, and (iv) isolate unverified predictions from polluting customer baselines.

---

## 4. Proposed Methodology

### 4.1 Leak-Free Multi-Window Profiling & Decoupled Stability
For $|\mathcal{H}_{<t}^{(c)}| \ge 5$, `CustomerBehaviourProfiler` computes recent ($N=5$), medium ($N=25$), and long-term ($N=120$) windows strictly before $t$. `BehaviouralStabilityAnalyzer` computes a transparent `0–100` score:
$$\text{Stability} = 100 \times \left(1 - \left[0.35\,d_{\text{amt}} + 0.25\,d_{\text{freq}} + 0.20\,d_{\text{time}} + 0.20\,d_{\text{recv}}\right]\right)$$
Users with `< 5` prior verified transactions receive `INSUFFICIENT_HISTORY` and are never penalized as unstable or fraudulent for missing history.

### 4.2 Epistemic Uncertainty & Three-Way Decision Control
Given calibrated primary probability $p$, per-model spread across Logistic Regression, Random Forest, and XGBoost, normalized Isolation Forest anomaly $a \in [0, 1]$, and verified history count $h$:
$$u = 0.45\,u_{\text{prob}}(p) + 0.30\,u_{\text{disagree}} + 0.15\,u_{\text{sparsity}}(h) + 0.10\,u_{\text{OOD}}(a, p)$$
A rule-transparent policy routes transactions into `LOW RISK`, `VERIFICATION REQUIRED` (when $u > 0.52$, $p \in [0.25, 0.60)$, history is sparse with elevated signals, high ML probability conflicts with high behavioural stability $\ge 75$, or severe anomaly $\ge 0.72$ occurs under low $p$), or `HIGH RISK`. Only human analyst outcomes (`VERIFIED_LEGITIMATE`) update long-term trusted customer baselines.

---

## 5. System Architecture & Datasets

- **Production Stack**: React 18 + Vite + Chart.js (Vercel), FastAPI + Uvicorn + scikit-learn + XGBoost (Render), and PostgreSQL 18 / SQLAlchemy ORM (`8` relational tables including `AuditLog`). Heavy PaySim/Phase 5–6 runs execute offline locally and serve compact JSON reports (`<=84 KB`) without cloud RAM overload.
- **PaySim (`PS_20174392719_1491204439457_log.csv`)**: `6,362,620` raw rows -> `6,362,604` clean rows (`16` dropped `amount <= 0`), `8,197` frauds (`0.1288%`), chronological `Train step 1..440` (`6,009,605` raw; `231,134` training-only balanced), `Validation step 441..595` (`234,861`), `Test step 596..743` (`118,138`).
- **Controlled Longitudinal Synthetic UPI**: `4,379` transactions across `55` customers (`75` days), chronological `Train 60%` (`2,627`) / `Validation 15%` (`657`) / `Test 25%` (`1,095`), generated specifically to evaluate gradual legitimate spending shifts (`legit_shifted`), sparse new accounts, and subtle attacks because PaySim has `0` originators with `>= 5` transactions.

---

## 6. Experimental Results & Discussion

### 6.1 Data Leakage Audit & PaySim `0.9991` Investigation
Although `newbalanceOrig`, `newbalanceDest`, and `isFlaggedFraud` were excluded at CSV load and `0` duplicate rows exist across splits, **`97.82%` of PaySim frauds (`8,018 / 8,197`) empty exact `oldbalanceOrg` versus `1 / 6,354,407` legitimate rows**. Removing `oldbalance*` drain proxies significantly reduces Test XGBoost PR-AUC from `0.9991` (`[0.9984, 0.9997]`) to **`0.6876 [0.6665, 0.7075]`** (`McNemar p = 0.0`, `ΔPR-AUC = +0.3115`), whereas step-lagged destination/sender context still outperforms transaction-only baseline (`0.4844 [0.4608, 0.5079]`, `ΔPR-AUC = +0.2032`, `p = 0.0`).

### 6.2 Model Comparison, Calibration & Uncertainty Correlation
- **PaySim Test (`118,138` rows)**: Calibrated XGBoost achieves `Brier = 0.000142`, `ECE = 0.000193` (54.8% lower ECE than uncalibrated `scale_pos_weight`). Across uncertainty tiers, `LOW` uncertainty (`98.73%`) has `0.000%` binary error vs `HIGH` (`0.11%`) at `9.848%` (`misclassified mean uncertainty = 0.5807` vs `0.1375`). Three-way control reduces automated false positives from `17` to `0` (`automated FPR = 0.00000`, `96.55%` automatic coverage, `3.45%` verification).
- **Synthetic UPI Test (`1,095` rows)**: Random Forest context achieves `PR-AUC = 0.9953 [0.9886, 0.9993]` (note: Platt scaling on the small `657`-row validation split slightly raised Brier `0.004912 -> 0.007576`). `LOW` uncertainty (`93.33%`) yields `0.000%` errors vs `HIGH` (`1.28%`) at `50.000%`.

### 6.3 Ablation Study & Prevalence Shift
Across 5 seeds on Synthetic UPI: `Model A` baseline suffers `0.1256 ± 0.0081` `legit_shifted` FPR; adding behavioural stability (`Model B`) removes all shift errors (`0.0000 ± 0.0000`, `McNemar p = 2e-6`) and improves `PR-AUC` (`0.8491 -> 0.9955`, `p = 0.000912`). Adding Isolation Forest blindly (`Model C`) **hurts precision and worsens shift FPR (`0.1390 ± 0.0100`, `p = 0.375` non-significant)**. Only `Model E` achieves `1.0000 ± 0.0000` automated precision, `0.0000` shift FPR, and `1.0000 ± 0.0000` combined catch rate via `7.234% ± 0.4525%` verification. Under PaySim prevalence resampling from `10.0%` down to `0.2%`, binary precision drops from `0.9984` to `0.9365`, whereas three-way automated precision remains `1.0000` (`2.87%` verification load).

---

## 7. Limitations, Conclusion & Future Work

Limitations include PaySim's lack of repeated senders (`0` with `>= 5` txs) and device/location telemetry, synthetic data clean-distribution bias on longitudinal tests, and small-validation calibration sensitivity. Future work will validate `Model E` on multi-month institutional payment logs containing real device fingerprints, delayed chargeback labels, and adaptive human verification routing.

---

## References (Verified)
1. C. K. Chow, "On optimum recognition error and reject tradeoff," *IEEE Trans. Inf. Theory*, 16(1):41–46, 1970. DOI: `10.1109/TIT.1970.1054406`.
2. J. Platt, "Probabilistic outputs for support vector machines," in *Advances in Large Margin Classifiers*, pp. 61–74, 1999.
3. L. Breiman, "Random Forests," *Machine Learning*, 45(1):5–32, 2001. DOI: `10.1023/A:1010933404324`.
4. F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," *IEEE ICDM*, pp. 413–422, 2008. DOI: `10.1109/ICDM.2008.17`.
5. Y. Yao, "Three-way decisions with probabilistic rough sets," *Information Sciences*, 180(3):341–353, 2010. DOI: `10.1016/j.ins.2009.09.021`.
6. Y. Yao, "The superiority of three-way decisions in probabilistic rough set models," *Information Sciences*, 181(6):1080–1096, 2011. DOI: `10.1016/j.ins.2010.11.019`.
7. E. A. Lopez-Rojas, S. Axelsson, "BankSim: A bank payments simulator for fraud detection research," *EMSS*, pp. 144–152, 2014.
8. E. A. Lopez-Rojas, A. Elmir, S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection," *EMSS*, pp. 249–255, 2016 (ISBN `978-88-97999-76-8`); *IJSPM*, 2018, DOI: `10.1504/IJSPM.2018.093756`.
9. T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *ACM KDD*, pp. 785–794, 2016. DOI: `10.1145/2939672.2939785`.
10. C. Guo et al., "On Calibration of Modern Neural Networks," *ICML*, PMLR 70:1321–1330, 2017. DOI: `10.48550/arXiv.1706.04599`.
11. Y. Geifman, R. El-Yaniv, "Selective Classification for Deep Neural Networks," *NeurIPS*, 2017. DOI: `10.48550/arXiv.1705.08500`.
12. B. Lakshminarayanan et al., "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles," *NeurIPS*, 2017.
13. A. Dal Pozzolo et al., "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy," *IEEE TNNLS*, 29(8):3784–3797, 2018. DOI: `10.1109/TNNLS.2017.2736643`.
