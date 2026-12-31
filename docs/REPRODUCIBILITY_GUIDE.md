# REPRODUCIBILITY GUIDE

This guide documents exact commands, random seeds, dataset splits, and environment variables required to reproduce all Phase 4, Phase 5, and Phase 6 results locally without incurring cloud compute costs.

---

## 1. Environment & Prerequisites
- **Python**: `3.12+` (local verified venv: `C:\sas\backend\.venv\Scripts\python.exe`)
- **Node.js**: `18+` (for Vite + React 18 frontend)
- **Random Seeds**:
  - Primary deterministic evaluation & bootstrap seed: `42`
  - Multi-seed reproducibility suite: `[7, 21, 42, 84, 128]` (Synthetic Longitudinal UPI) and `[7, 21, 42]` (PaySim)
  - Bootstrap resamples: `1,000` stratified resamples per metric/comparison

---

## 2. Dataset Placement (Never Committed to GitHub)
1. Default synthetic longitudinal dataset is already included at:
   `backend/datasets/synthetic_upi_transactions.csv` (`4,379` rows, `55` customers, `seed=42`).
2. Download the Kaggle PaySim CSV (`PS_20174392719_1491204439457_log.csv`, `470.67 MB`, `6,362,620` raw rows) and place it inside `backend/datasets/`. It is automatically ignored by `.gitignore` and `.vercelignore`.

---

## 3. Exact Chronological Splits

| Benchmark | Train Slice | Validation Slice | Held-Out Test Slice |
|---|---|---|---|
| **PaySim (`6,362,604` cleaned)** | `step 1..440` (`6,009,605` raw; `194,473` fit sample; `231,134` balanced) | `step 441..595` (`234,861` rows; `1,620` frauds; natural prior) | `step 596..743` (`118,138` rows; `1,634` frauds; natural prior) |
| **Synthetic UPI (`4,379` rows)** | First `60%` (`2,627` rows; `129` frauds) | Next `15%` (`657` rows; `37` frauds) | Final `25%` (`1,095` rows; `75` frauds) |
| **Production Bootstrap (`run_bootstrap.py`)** | First `70%` (`3,065` rows; `80/20` internal fit/cal) | Internal 20% cal slice | Final `30%` (`1,314` rows; `93` frauds) |

---

## 4. Exact Execution Commands (Run Locally)

```powershell
# 1. Bootstrap default PostgreSQL/SQLite DB & production model suite (v1_0_initial)
backend\.venv\Scripts\python.exe backend\run_bootstrap.py

# 2. Train PaySim bundle & generate Phase 4 reports (runs locally, ~251s)
backend\.venv\Scripts\python.exe backend\train_paysim.py

# 3. Run Phase 5 Scientific Validation & Leakage Audit (~268s)
backend\.venv\Scripts\python.exe backend\run_phase5.py

# 4. Run Phase 6 Multi-Seed, Bootstrap CI, McNemar & Prevalence Suite
backend\.venv\Scripts\python.exe backend\run_phase6.py

# 5. Run full automated backend test suite
backend\.venv\Scripts\python.exe -m pytest backend\tests -v

# 6. Build frontend production bundle
Push-Location frontend; npm run build; Pop-Location
```

---

## 5. Production Deployment Rules
- Never run `train_paysim.py`, `run_phase5.py`, or `run_phase6.py` on Render's free `512 MB` instance.
- Commit only the compact generated JSON reports (`paysim_eda_report.json`, `paysim_evaluation_report.json`, `phase5_validation_report.json`, `phase6_validation_report.json`). The FastAPI backend serves them directly via `GET /api/model/paysim`, `GET /api/research/phase5`, and `GET /api/research/phase6`.
