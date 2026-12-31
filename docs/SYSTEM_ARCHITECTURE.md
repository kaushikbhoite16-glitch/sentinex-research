# SYSTEM ARCHITECTURE — SENTINEX RESEARCH

## 1. High-Level Deployment & Runtime Topology

```mermaid
flowchart LR
    U["Researcher / Analyst / User Browser"] -->|"HTTPS + Light/Dark UI"| V["Vercel Frontend (React 18 + Vite + Chart.js)<br/>https://sentinex-research.vercel.app"]
    V -->|"REST JSON + Bearer JWT + CORS"| R["Render FastAPI Backend (Uvicorn)<br/>https://sentinex-research-api.onrender.com"]
    R -->|"SQLAlchemy 2.0 ORM"| PG[("PostgreSQL 18 (Prod) / SQLite (Local Dev)")]
    R -->|"Loads < 5 MB Compact Artifacts"| M["production bundle (.joblib) &<br/>Offline Phase 4/5/6 JSON Reports"]
    OFF["Local Offline ML Workbench<br/>(train_paysim.py / run_phase5.py / run_phase6.py)"] -->|"Commits Compact JSON Reports Only"| M
```

---

## 2. End-to-End Online Transaction Evaluation Pipeline

```mermaid
flowchart TD
    IN["Incoming Payment Event<br/>(Customer, Receiver, Amount, Type, Timestamp, Device, Location)"]
    IN --> P1["1. Customer Behaviour Profiler<br/>Query STRICTLY prior VERIFIED history (ts < tx.ts, is_trusted_history=True)"]
    P1 -->|"Recent (5) / Medium (25) / Long (120) windows"| P2["2. Behavioural Stability Analyzer<br/>Compute 0-100 stability independently of fraud prob<br/>(<5 tx marked INSUFFICIENT_HISTORY, never penalized)"]
    P1 --> P3["3. ML & Anomaly Scoring<br/>Calibrated LR, RF, XGBoost + Isolation Forest + Explainer"]
    P2 --> P4["4. Epistemic Uncertainty Estimator<br/>Boundary Entropy + Cross-Model Spread + History Sparsity + OOD Tension"]
    P3 --> P4
    P4 --> P5["5. Decision Control Engine (Three-Way Policy)"]
    P2 --> P5
    P5 --> D1["LOW RISK (Allow)"]
    P5 --> D2["VERIFICATION REQUIRED (Step-Up Check / Escalate)"]
    P5 --> D3["HIGH RISK (Hold / Flag for Review)"]
    D1 --> DB["6. PostgreSQL Persistence (verification_status=PENDING)<br/>Never mutates trusted customer profile automatically"]
    D2 --> ALERT["FraudAlert Queue (OPEN)"]
    D3 --> ALERT
    ALERT --> RBAC["7. RBAC Analyst Verification (JWT)<br/>VERIFIED_LEGITIMATE updates BehaviouralProfile & AuditLog<br/>CONFIRMED_FRAUD & UNRESOLVED isolated from baseline"]
```

---

## 3. Core Software Modules (`backend/app/`)
- **`api/routes.py`**: FastAPI endpoints (`/api/health`, `/api/auth/login`, `/api/transactions`, `/api/predict`, `/api/dashboard/summary`, `/api/dashboard/analytics`, `/api/customers/{id}/behaviour`, `/api/alerts`, `/api/feedback`, `/api/audit-logs`, `/api/model/metrics`, `/api/experiments`, `/api/model/paysim`, `/api/research/phase5`, `/api/research/phase6`, `/api/model/retrain`, `/api/model/rollback/{version_tag}`).
- **`behaviour/profiler.py` & `stability.py`**: Multi-window feature computation (`timestamp < candidate_timestamp`) and configurable `0–100` stability index (`0.35 * d_amt + 0.25 * d_freq + 0.20 * d_time + 0.20 * d_recv`).
- **`ml/pipelines.py`, `trainer.py`, `predictor.py`, `uncertainty.py`**: Separate schema adapters (`synthetic_upi`, `paysim`, `banksim`, `creditcard`), training-only rebalancing, Platt sigmoid calibration (`FrozenEstimator`), and epistemic uncertainty scoring.
- **`ml/paysim_research.py` & `research/phase5_validation.py` & `research/phase6_validation.py`**: Offline chunked PaySim EDA, leakage audit, hardened counterfactuals, multi-seed reproducibility, stratified bootstrap CIs, McNemar tests, and prevalence shift evaluation.
- **`decision/engine.py`**: Transparent rule hierarchy distinguishing sparse history, epistemic uncertainty, grey-band probabilities, stability conflicts, and severe anomaly overrides.
- **`feedback/service.py` & `utils/security.py`**: HMAC-SHA256 bearer token RBAC (`analyst`, `admin`), sliding-window rate limiter, and immutable `AuditLog` tracking.

---

## 4. Relational Schema (`PostgreSQL` / `SQLAlchemy`)
1. `customers` — Customer metadata, segment, primary device, home location.
2. `transactions` — Transaction details, `verification_status` (`PENDING`, `VERIFIED_LEGITIMATE`, `CONFIRMED_FRAUD`, `UNRESOLVED`), and `is_trusted_history`.
3. `predictions` — Calibrated probabilities, uncalibrated probabilities, anomaly score, stability score, uncertainty score, decision outcome, triggered rule, and JSON breakdowns.
4. `behavioural_profiles` — Materialized trusted window statistics updated solely from verified legitimate history.
5. `fraud_alerts` — Investigation queue entries linked to `HIGH RISK` and `VERIFICATION REQUIRED` transactions.
6. `verified_outcomes` — Reviewer decision records and notes.
7. `model_versions` — Version tags, dataset metadata, train/test sizes, evaluation metrics, and rollback active flags.
8. `audit_logs` — Tamper-evident operational log for evaluations, feedback reviews, profile recomputes, retraining, and rollbacks.
