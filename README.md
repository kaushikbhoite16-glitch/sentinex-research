# Context-Aware Financial Fraud Detection System Using Behavioural Stability and Uncertainty-Based Decision Control

An end-to-end, research-oriented financial transaction fraud detection web application focused on UPI, digital payments, and money transfers.

> **Research Disclaimer**: This system operates exclusively in a simulated research environment using synthetic and benchmark schemas. It does not connect to payment networks or authorize real financial transfers.

## Key Capabilities

1. **Multi-Window Customer Behavioural Profiling** (`backend/app/behaviour/profiler.py`):
   - Separate recent (last 5), medium-term (last 25), and long-term (up to 120) trusted transaction windows.
   - Strict temporal guard (`timestamp < candidate.timestamp`) to prevent data leakage.
   - Graceful handling of new/sparse customers without treating missing history as fraud.
2. **Behavioural Stability Analysis** (`backend/app/behaviour/stability.py`):
   - Evaluates drift across spend amount, frequency, transaction timing, and receiver novelty into a transparent 0–100 score.
   - Evaluated independently of fraud probability so legitimate behavioural shifts are not conflated with fraud.
3. **Machine Learning & Anomaly Pipeline** (`backend/app/ml/`):
   - Calibrated supervised classifiers: Logistic Regression (baseline), Random Forest, and XGBoost (when installed).
   - Unsupervised Isolation Forest fitted strictly on training legitimate samples.
   - Chronological 70/30 split with training-only imbalance handling (`class_weight` + training-only oversampling).
   - SHAP / baseline-perturbation feature explanations.
   - Separate validated pipelines for Synthetic UPI, PaySim, BankSim, and ULB Credit Card datasets.
4. **Uncertainty Estimation** (`backend/app/ml/uncertainty.py`):
   - Combines calibrated probability entropy/margin, cross-model disagreement, history sparsity, and anomaly-vs-supervised OOD tension.
   - Explicitly separates prediction confidence from fraud probability.
5. **Rule-Transparent Decision Control Engine** (`backend/app/decision/engine.py`):
   - Produces `LOW RISK`, `HIGH RISK`, or `VERIFICATION REQUIRED` with explicit triggered rule IDs and human-readable reasons.
6. **Verified Feedback & Controlled Retraining** (`backend/app/feedback/service.py`):
   - Only `VERIFIED_LEGITIMATE` outcomes update trusted customer behavioural profiles.
   - `CONFIRMED_FRAUD` and `UNRESOLVED` never pollute legitimate customer baselines.
   - Full reproducibility audit log (`AuditLog`) and manual controlled retraining with version rollback.
7. **Interactive React + Vite + Chart.js Dashboard** (`frontend/`):
   - 7 complete operational and research pages connected to live FastAPI REST endpoints and SQLite.

## Quick Start

### 1. Backend Setup & Startup
```powershell
cd c:\sas
py -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python.exe backend\run_bootstrap.py
backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup & Startup
```powershell
cd c:\sas\frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser (Vite proxies `/api` requests to `http://127.0.0.1:8000`).

### 3. Run Automated Tests
```powershell
cd c:\sas
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

## Documentation
- [Architecture](docs/architecture.md)
- [Research Methodology](docs/research_methodology.md)
- [Dataset Documentation](docs/dataset_documentation.md)
- [Model Evaluation](docs/model_evaluation.md)
- [Setup Guide](docs/setup_guide.md)
