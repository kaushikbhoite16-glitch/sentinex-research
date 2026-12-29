# Research Methodology

## Core Research Mechanism
**Context-Aware Fraud Detection with Behavioural Stability and Uncertainty-Based Decision Control** addresses four operational questions for each transaction:
1. **Deviation**: Is the transaction unusual relative to the customer's own pre-transaction history?
2. **Stability**: Is the customer's baseline behaviour stable or shifting over time?
3. **Confidence**: How certain is the supervised/anomaly ensemble about its risk estimate?
4. **Control**: Should the transaction be cleared (`LOW RISK`), flagged (`HIGH RISK`), or routed for human/step-up verification (`VERIFICATION REQUIRED`)?

## Behavioural Stability Formulation
For customers with at least 5 verified prior transactions, the stability score compares the recent window ($N=5$) against a 60/40 blend of long-term ($N \le 120$) and medium-term ($N \le 25$) baselines across four normalized drift dimensions $d_k \in [0, 1]$:

- **Amount Shift**: $d_{\text{amt}} = 1 - \exp\left(-0.90 \cdot \frac{|\mu_{\text{recent}} - \mu_{\text{base}}|}{\max(\mu_{\text{base}}, \sigma_{\text{long}}, 100)}\right)$
- **Frequency Shift**: $d_{\text{freq}} = 1 - \exp\left(-0.65 \cdot \frac{|f_{\text{recent}} - f_{\text{base}}|}{\max(f_{\text{base}}, 0.2)}\right)$
- **Timing Shift**: $d_{\text{time}} = \min\left(1, \frac{\text{circular\_distance}(\bar{h}_{\text{recent}}, \bar{h}_{\text{long}})}{12}\right)$
- **Receiver Novelty Shift**: $d_{\text{recv}} = \text{fraction of recent transactions sent to previously unseen receivers}$

$$\text{Stability Score} = 100 \times \left(1 - \left(0.35 d_{\text{amt}} + 0.25 d_{\text{freq}} + 0.20 d_{\text{time}} + 0.20 d_{\text{recv}}\right)\right)$$

Customers with fewer than 5 verified transactions receive `stability_score = None` (`INSUFFICIENT_HISTORY`) so lack of history is never mistaken for instability or fraud.

## Uncertainty Quantification
Prediction uncertainty combines:
1. **Calibrated Probability Entropy & Margin**: Binary Shannon entropy $H(p)/\ln 2$ blended with proximity to the 0.50 decision boundary.
2. **Cross-Model Disagreement**: Spread $\max(p_m) - \min(p_m)$ across calibrated Logistic Regression, Random Forest, and XGBoost.
3. **Epistemic History Sparsity**: Penalty when verified history count is below 5.
4. **Out-of-Distribution Tension**: Elevated Isolation Forest anomaly score ($\ge 0.60$) paired with low/moderate supervised fraud probability ($< 0.45$).

## Decision Control Policy
Instead of summing arbitrary weights into a single black-box score, the Decision Control Engine applies an ordered, auditable policy hierarchy (`RULE_1A`–`RULE_5B`) documented in `backend/app/decision/engine.py`.

## Scientific Honesty & Limitations
- This mechanism synthesizes well-established techniques (rolling behavioural aggregation, calibrated ensembles, Isolation Forest anomaly scoring, and abstention/selective classification) rather than claiming patentable novelty.
- Calibrated probabilities reflect empirical frequencies on the training distribution, not guaranteed real-world likelihoods.
- Synthetic data simplifies real-world payment topologies and elevates fraud prevalence for balanced experimental evaluation.
