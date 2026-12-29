# System Architecture

## Overview

The system separates data ingestion, leak-free behavioural profiling, stability analysis, ML inference, uncertainty estimation, decision control, and verified feedback into modular Python components exposed over FastAPI and visualized in a React + Vite dashboard.

```
Incoming Transaction (Simulator / API)
        │
        ▼
[1. Customer Behaviour Profiler]  <-- Strictly prior trusted history (is_trusted_history=True, ts < tx.ts)
        │  Recent / Medium / Long windows + deviation features
        ▼
[2. Behavioural Stability Module]
        │  0-100 stability score across amount, frequency, timing, receiver novelty
        ▼
[3. ML & Anomaly Scoring]
        │  Calibrated LR + RF + XGBoost + Isolation Forest + SHAP/perturbation explainer
        ▼
[4. Uncertainty Estimator]
        │  Entropy/margin + model disagreement + history sparsity + OOD tension
        ▼
[5. Decision Control Engine]
        │  LOW RISK | HIGH RISK | VERIFICATION REQUIRED + triggered rule & reasons
        ▼
[6. SQLite Persistence & Alerts]  <-- Transactions stored PENDING; never trusted until verified
        │
        ▼
[7. Analyst Feedback & Audit Log] <-- Only VERIFIED_LEGITIMATE updates BehaviouralProfile
```

## Database Schema (SQLite + SQLAlchemy)
1. `customers` — Customer metadata, segment, primary device, home location.
2. `transactions` — Raw transactions, ground-truth tag (if benchmark), `verification_status`, and `is_trusted_history`.
3. `predictions` — Calibrated probabilities, anomaly score, stability score, uncertainty score, final decision, and JSON breakdowns.
4. `behavioural_profiles` — Materialized trusted window summaries, known receivers, common hours, and stability status.
5. `fraud_alerts` — Investigation queue items generated for `HIGH RISK` and `VERIFICATION REQUIRED` outcomes.
6. `verified_outcomes` — Analyst feedback records (`VERIFIED_LEGITIMATE`, `CONFIRMED_FRAUD`, `UNRESOLVED`).
7. `model_versions` — Versioned model artifacts, train/test sizes, evaluation metrics, and active flag for rollback.
8. `audit_logs` — Immutable event log for predictions, feedback outcomes, profile updates, retraining, and rollbacks.
