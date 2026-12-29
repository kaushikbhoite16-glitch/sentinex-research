# Setup Guide

## Prerequisites
- **Python**: 3.11+ (verified on Python 3.14.2)
- **Node.js**: 18+ and npm (verified on Node v20.18.0, npm 10.8.2)

## Step 1: Backend Environment & Bootstrap
```powershell
cd c:\sas
py -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python.exe backend\run_bootstrap.py
```
`run_bootstrap.py` creates `backend/datasets/synthetic_upi_transactions.csv`, trains the initial model suite (`backend/trained_models/fraud_bundle_v1_0_initial.joblib`), executes Experiments 1–4 (`backend/datasets/experiment_results.csv`), and initializes `backend/fraud_detection.db`.

## Step 2: Start the FastAPI Backend
```powershell
cd c:\sas
backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

## Step 3: Start the React Frontend
```powershell
cd c:\sas\frontend
npm install
npm run dev
```
Access the dashboard at `http://localhost:5173`.

## Step 4: Run Tests
```powershell
cd c:\sas
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```
