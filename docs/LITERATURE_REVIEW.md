# LITERATURE REVIEW (VERIFIED SOURCES)

All academic publications listed below were directly verified for exact title, authors, publication year, venue, and identifier (DOI / ISBN / arXiv).

---

## 1. Financial Fraud Benchmarks & Concept Drift Modeling

1. **PaySim Mobile Money Simulator**  
   - **Citation**: E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, *"PaySim: A financial mobile money simulator for fraud detection,"* *Proceedings of the 28th European Modeling and Simulation Symposium (EMSS 2016)*, Larnaca, Cyprus, pp. 249–255, 2016. **ISBN**: `978-88-97999-76-8` (EMSS 2016 proceedings; no Crossref DOI assigned). Extended journal work: E. A. Lopez-Rojas & S. Axelsson, *"Analysis of fraud controls using the PaySim financial simulator,"* *International Journal of Simulation and Process Modelling*, 2018, **DOI**: `10.1504/IJSPM.2018.093756`.  
   - **Methodology**: Agent-based mobile money simulator calibrated from real operator aggregate statistics over 743 hourly steps (`6.36M` transactions).  
   - **Limitations**: Overwhelmingly single-use originator accounts (`0` originators with `>=5` transactions in public release), missing device/geolocation fields, and fraud injection draining `oldbalanceOrg` to zero in `97.82%` of fraudulent rows.  
   - **Relationship to Sentinex**: Used as our large-scale external benchmark (`step 1..440` Train, `441..595` Val, `596..743` Test) with explicit `oldbalance` artifact auditing and hardened counterfactual removal.

2. **BankSim Payments Simulator**  
   - **Citation**: E. A. Lopez-Rojas and S. Axelsson, *"BankSim: A bank payments simulator for fraud detection research,"* *Proceedings of the 26th European Modeling and Simulation Symposium (EMSS 2014)*, pp. 144–152, 2014.  
   - **Methodology**: Synthetic merchant-customer banking simulator benchmarked with supervised tree classifiers.  
   - **Limitations**: Synthetic interaction distributions and lower behavioural richness than real retail banking logs.  
   - **Relationship to Sentinex**: Supported via a strictly separate schema adapter (`prepare_banksim_pipeline` in `backend/app/ml/pipelines.py`) without merging across domains.

3. **Realistic Fraud Modeling, Verification Latency & Concept Drift**  
   - **Citation**: A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, *"Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy,"* *IEEE Transactions on Neural Networks and Learning Systems (TNNLS)*, vol. 29, no. 8, pp. 3784–3797, 2018 (early access 2017). **DOI**: `10.1109/TNNLS.2017.2736643`.  
   - **Methodology**: Separates immediate investigator feedback (biased toward flagged alerts) from delayed ground-truth customer dispute labels under class imbalance and non-stationary concept drift.  
   - **Limitations**: Focuses on separating feedback streams and ensemble updating rather than exposing explicit customer-facing verification abstention or stability indices.  
   - **Relationship to Sentinex**: Directly motivates Sentinex's strict rule against auto-trusting unverified model predictions (`is_trusted_history` updates only on `VERIFIED_LEGITIMATE` analyst outcomes) and motivates chronological splitting.

---

## 2. Classifiers, Anomaly Detection & Probability Calibration

4. **Random Forests**  
   - **Citation**: L. Breiman, *"Random Forests,"* *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. **DOI**: `10.1023/A:1010933404324`.  
   - **Relationship to Sentinex**: Core interpretable tree-ensemble classifier (`class_weight="balanced_subsample"`), top performer on Longitudinal Synthetic UPI (`PR-AUC = 0.9952`).

5. **XGBoost**  
   - **Citation**: T. Chen and C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, pp. 785–794, 2016. **DOI**: `10.1145/2939672.2939785` (`arXiv:1603.02754`).  
   - **Relationship to Sentinex**: Primary scalable gradient-boosted classifier on PaySim (`PR-AUC = 0.9991` full context; `0.6882` hardened no-drain counterfactual).

6. **Isolation Forest**  
   - **Citation**: F. T. Liu, K. M. Ting, and Z.-H. Zhou, *"Isolation Forest,"* *Proceedings of the 8th IEEE International Conference on Data Mining (ICDM 2008)*, pp. 413–422, December 2008. **DOI**: `10.1109/ICDM.2008.17`.  
   - **Methodology**: Unsupervised binary tree path-length isolation isolating rare feature outliers without fraud labels.  
   - **Limitations**: Flags rare legitimate shifts (`Model C` increased `legit_shifted` FPR from `12.20%` to `14.63%` in our ablation).  
   - **Relationship to Sentinex**: Fitted exclusively on non-fraud training vectors; restricted in Sentinex (`Model E`) to escalating novel anomalies for human verification (`VERIFICATION REQUIRED`) rather than triggering automatic blocks.

7. **Platt Sigmoid Calibration & Modern Calibration Analysis**  
   - **Citations**:  
     - J. Platt, *"Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods,"* in *Advances in Large Margin Classifiers*, MIT Press, pp. 61–74, 1999.  
     - C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, *"On Calibration of Modern Neural Networks,"* *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70:1321–1330, 2017. **DOI**: `10.48550/arXiv.1706.04599`.  
   - **Relationship to Sentinex**: Used via `CalibratedClassifierCV(FrozenEstimator(...), method="sigmoid")` on Validation slices and evaluated via Brier score and Expected Calibration Error (ECE); also documented honestly where small validation slices can slightly degrade calibration (`Synthetic RF`).

---

## 3. Selective Classification, Uncertainty & Three-Way Decisions

8. **Reject Option Decision Theory**  
   - **Citation**: C. K. Chow, *"On optimum recognition error and reject tradeoff,"* *IEEE Transactions on Information Theory*, vol. 16, no. 1, pp. 41–46, 1970. **DOI**: `10.1109/TIT.1970.1054406`.  
   - **Methodology**: Formalizes cost-optimal abstention when posterior confidence lies near a threshold.  
   - **Limitations**: Assumes perfectly known class posteriors and stationary distributions.  
   - **Relationship to Sentinex**: Provides theoretical grounding for converting uncertain payments into verification rather than forced accept/reject errors.

9. **Three-Way Decisions Theory**  
   - **Citations**:  
     - Y. Yao, *"Three-way decisions with probabilistic rough sets,"* *Information Sciences*, vol. 180, no. 3, pp. 341–353, 2010. **DOI**: `10.1016/j.ins.2009.09.021`.  
     - Y. Yao, *"The superiority of three-way decisions in probabilistic rough set models,"* *Information Sciences*, vol. 181, no. 6, pp. 1080–1096, 2011. **DOI**: `10.1016/j.ins.2010.11.019`.  
   - **Methodology**: Partitions a universe into Positive (`Accept`), Negative (`Reject`), and Boundary (`Defer`) regions via two cost-aware thresholds $(\alpha, \beta)$.  
   - **Relationship to Sentinex**: Mapped directly to `HIGH RISK`, `LOW RISK`, and `VERIFICATION REQUIRED`, extended beyond scalar rough-set probabilities to combine model uncertainty, history sparsity, anomaly score, and decoupled behavioural stability.

10. **Selective Classification & Ensemble Uncertainty**  
    - **Citations**:  
      - Y. Geifman and R. El-Yaniv, *"Selective Classification for Deep Neural Networks,"* *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, 2017. **DOI**: `10.48550/arXiv.1705.08500`.  
      - B. Lakshminarayanan, A. Pritzel, and C. Blundell, *"Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles,"* *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, 2017.  
    - **Relationship to Sentinex**: Demonstrates risk-coverage trade-offs (measured in our Validation Threshold Trade-off curves) and ensemble disagreement as an empirical proxy for predictive error (verified on PaySim `HIGH` uncertainty errors `9.848%` vs `LOW` `0.000%`, and Synthetic `HIGH` `50.000%` vs `LOW` `0.000%`).
