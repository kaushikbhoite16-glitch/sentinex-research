# PRIOR-ART ANALYSIS (ACADEMIC & PATENT LANDSCAPE)

This document objectively compares Sentinex Research against representative granted US patents retrieved from patent databases (USPTO / Google Patents) and peer-reviewed academic work. **No patentability or unrestricted freedom-to-operate claims are made.**

---

## 1. Verified Relevant Patent Prior Art

| Patent ID | Title | Assignee | Grant / Pub Year | Core Mechanism Covered | Overlap & Key Differences vs. Sentinex |
|---|---|---|---|---|---|
| **US7908645** | *System and method for fraud monitoring, detection, and tiered user authentication* | Bharosa, Inc. (Oracle) | `2011` | Tiered / step-up authentication driven by device, location, and user behavioural fingerprinting rules. | **Overlap**: Step-up challenge on risk score / behavioural mismatch. **Difference**: Sentinex explicitly separates multi-window *Behavioural Stability (0–100)* from fraud risk and uses ensemble cross-model disagreement + boundary uncertainty + history-sparsity guardrails. |
| **US9185095** | *Behavioral profiling method and system to authenticate a user* | United Services Automobile Association (USAA) | `2015` | Continuous/passive user behavioural profiling using statistical anomaly detection or neural models to detect fraudulent sessions. | **Overlap**: Building a longitudinal behavioural profile per user. **Difference**: Sentinex enforces strict feedback isolation (`VERIFIED_LEGITIMATE` only) so unverified or flagged transactions cannot contaminate long-term customer baselines, and never penalizes new users (`<5` tx) as unstable. |
| **US10332116B2** | *Systems and methods for fraudulent account detection and management* | Netflix, Inc. | `2019` | Automated account anomaly and device/hardware profile risk mitigation for digital accounts. | **Overlap**: Device/location novelty signals and automated risk scoring. **Difference**: Focuses on subscription/account abuse rather than real-time payment transfer uncertainty and three-way deferred decision control. |
| **US11301555B2** | *Authentication system* | TraitWare, Inc. | `2022` | Device-bound multi-factor authentication workflow minimizing user login friction. | **Overlap**: Step-up verification ergonomics. **Difference**: Focuses on cryptographic authentication protocol mechanics rather than statistical uncertainty calibration (`Brier`/`ECE`) and ML model disagreement gating. |

---

## 2. Separation of Established Prior Art vs. Candidate Engineering Contributions

### Clearly Established in Prior Art (Not Novel Claims)
1. Using Logistic Regression, Random Forest, XGBoost, and Isolation Forest for transaction fraud classification.
2. Comparing a transaction's amount, time, receiver, device, and location against a user's historical averages.
3. Triggering step-up MFA/OTP authentication when a fraud risk score sits in an intermediate grey band (`Chow 1970`; `Yao 2010`; `US7908645`).
4. Separating investigator alerts from delayed ground truth (`Dal Pozzolo et al. 2018`).

### Integrated System Architecture Evaluated in Sentinex
1. **Stability-Risk Decoupling**: Treating gradual legitimate drift (`stability_score` across `recent`/`medium`/`long` windows) independently of immediate fraud classification so shifting legitimate users are routed cleanly (`0.0000` automated FPR on `legit_shifted` in Synthetic UPI vs `0.1220` in traditional baseline).
2. **Heterogeneous Epistemic Uncertainty Gate**: Combining boundary entropy/margin, cross-classifier probability spread (`LR`, `RF`, `XGBoost`), verified-history sparsity (`<5` tx), and supervised-vs-anomaly OOD tension (`Isolation Forest >= 0.72` while calibrated `p < 0.45`).
3. **Audit-Logged Feedback Hygiene**: Enforcing RBAC verification so unverified model predictions (`PENDING`) and confirmed frauds (`CONFIRMED_FRAUD`) never update long-term customer behavioural profiles.

---

## 3. Honest Patent & Novelty Assessment
- Because step-up authentication (`US7908645`), behavioural profiling (`US9185095`), and three-way probabilistic deferment (`Yao 2010`) are well-established prior art, Sentinex's individual building blocks are **not standalone patentable inventions**.
- Any future patent application would require **narrow, concrete software/system claims** around the exact multi-source uncertainty-stability policy coupling and would require real-world institutional validation first. For academic publication, Sentinex represents a **strong empirical systems & reproducibility contribution** highlighting data-leakage pitfalls (`PaySim` `0.9991` balance-drain artifact) and the empirical benefit of uncertainty-gated three-way control.
