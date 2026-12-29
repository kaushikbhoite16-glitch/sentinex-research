# RESEARCH LIMITATIONS

Scientific honesty requires explicitly stating what this prototype and its benchmark datasets **cannot** prove.

---

## 1. PaySim Benchmark Limitations (`PS_20174392719_1491204439457_log.csv`)
1. **Zero Longitudinal Depth per Sender**: Out of `6,353,291` unique `nameOrig` accounts in PaySim, `9,298` appear `>= 2` times and **`0` accounts have `>= 5` transactions**. Therefore, **PaySim CANNOT validate individual multi-window customer behavioural stability** (`min_history_for_stability = 5`). Any claim that PaySim proves individual customer stability would be false.
2. **Exact-Balance-Drain Simulator Artifact**: `97.82%` of PaySim frauds (`8,018 / 8,197`; `96.94%` in Held-Out Test) drain `oldbalanceOrg` to zero (`|oldbalanceOrg - amount| < 0.01`), versus `1 / 6,354,407` legitimate transactions. While `oldbalanceOrg` is known before execution, this deterministic attack rule inflates PaySim XGBoost PR-AUC from `0.6882` (without balance-drain shortcut) to `0.9991`.
3. **Strong Temporal Prior Shift**: PaySim's fraud prevalence climbs `16.8x` from Train (`0.0822%`) to Validation (`0.6898%`) to Held-Out Test (`1.3831%`) because legitimate traffic volume declines sharply after step `440`.
4. **Missing Device & Geolocation Signals**: PaySim (2017 schema) provides no `device_id`, OS fingerprint, IP, or city/geolocation metadata, and zero fraud occurs in `PAYMENT`, `CASH_IN`, or `DEBIT`.

---

## 2. Controlled Longitudinal Synthetic UPI Limitations (`4,379` Rows, 55 Customers)
1. **Synthetic Simulator Bias**: Although designed without target leakage to evaluate multi-window stability, device/location consistency, and gradual spending shifts (`legit_shifted`), synthetic distributions are cleaner than adversarial real-world payment streams.
2. **Higher Fraud Prevalence (`~5.5%`)**: Synthetic traffic contains higher fraud density than real-world UPI networks (`<0.1%`), which elevates absolute PR-AUC baselines compared to real bank feeds.
3. **Small Calibration Slice Sensitivity**: On the `657`-row validation split (`37` positives), Platt sigmoid calibration slightly raised Random Forest Brier score (`0.004912 -> 0.007576`) vs uncalibrated probabilities, demonstrating that small-sample calibration requires care.

---

## 3. Infrastructure & Deployment Constraints
- **Free-Tier Compute Separation**: Production API runs on Render free tier (`512 MB` RAM limit) with PostgreSQL. Full `6.36M`-row training and Phase 5 validation (`~268s` local runtime) must run offline rather than inside web worker RAM.
- **No Real Payment Authorization**: All evaluations, feedback actions, and simulated transfers exist strictly inside a research environment; production banking deployment would require bank-grade KMS/HSM authentication, proprietary streaming Kafka/Flink feature stores, and regulatory model risk sign-off.
