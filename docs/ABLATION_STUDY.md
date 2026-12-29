# ABLATION STUDY, THREE-WAY DECISION & BEHAVIOURAL STABILITY REPORT

**Seed**: `42` | **Source Artifact**: `backend/datasets/phase5_validation_report.json`

---

## 1. Controlled Ablation Study (Longitudinal Synthetic UPI Benchmark)

Because PaySim has `0` originators with `>= 5` transactions, individual behavioural stability can only be ablated on our **Controlled Longitudinal Synthetic UPI Benchmark** (`4,379` rows, `55` customers, strict chronological `60%` Train / `15%` Validation / `25%` Held-Out Test).

| Variant | Components Enabled | Precision | Recall (Auto) | F1-Score | PR-AUC | Overall FPR | Legit-Shift FPR (`legit_shifted`) | Verify % | Catch Rate (w/ Verify) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model A** | Traditional ML Baseline (Base Tx Features, `@0.50`) | `0.7753` | `0.9200` | `0.8415` | `0.7888` | `0.0196` | **`0.1220`** (`12.2%`) | `0.0%` | `0.9200` (`6` missed? wait: `6` out of `75`) |
| **Model B** | Baseline + Behavioural Stability & Profiling (`@0.50`) | **`1.0000`** | `0.8933` | **`0.9437`** | **`0.9952`** | **`0.0000`** | **`0.0000`** (`0.0%`) | `0.0%` | `0.8933` (`8` missed) |
| **Model C** | Baseline + Isolation Forest Anomaly | `0.7447` | `0.9333` | `0.8284` | `0.9207` | `0.0235` | **`0.1463`** (`14.6%`) | `0.0%` | `0.9333` |
| **Model D** | Baseline + Model Uncertainty & Three-Way (No Stability) | `0.8548` | `0.7067` | `0.7737` | `0.7888` | `0.00882` | **`0.1220`** | `3.11%` | `0.9600` (`3` missed) |
| **Model E** | **Complete Proposed System** | **`1.0000`** | `0.8533` | `0.9208` | **`0.9952`** | **`0.0000`** | **`0.0000`** | `6.76%` | **`1.0000` (`0` missed)** |

*(Clarification: In `Model A`, `69 / 75` frauds caught = `6` missed; `Model B` catches `67 / 75` = `8` missed because stealthy borderline transactions stay below `0.50` while elimination of all legitimate false positives drives Precision to `1.0000`.)*

### Honest Component-by-Component Assessment
1. **Behavioural Stability & Profiling (`Model A -> Model B`)**: **Strong Positive Gain** — raises PR-AUC from `0.7888` to `0.9952` (`+0.2064`) and eliminates **all** false positives on gradually shifting legitimate customers (`legit_shift_fpr`: `0.1220 -> 0.0000`). However, rigid `@0.50` decision misses `8` subtle stealth frauds (`Recall = 0.8933`).
2. **Isolation Forest Alone (`Model A -> Model C`)**: **Did NOT Improve Operational Precision** — adding raw anomaly without stability/uncertainty gating raised `PR-AUC` (`0.7888 -> 0.9207`) and recall (`0.9200 -> 0.9333`), **but lowered Precision (`0.7753 -> 0.7447`) and worsened legitimate-shift false alarms (`0.1220 -> 0.1463`)**. In `Model E`, anomaly is strictly constrained to trigger verification (`VERIFICATION REQUIRED`) rather than automatic fraud blocks.
3. **Uncertainty + Three-Way Without Stability (`Model A -> Model D`)**: **Partial Gain** — improves catch rate to `0.9600` and cuts automated `FP`, **but cannot distinguish legitimate gradual spending shifts (`legit_shift_fpr = 0.1220` remains)** without customer behavioural context.
4. **Complete System (`Model E`)**: Achieves **both** **`0.0000` automated false positives** (`0` legit customers blocked, `0.0000` shift FPR) **and** **`1.0000` (`75/75`) fraud catch rate** by routing `6.76%` of ambiguous/high-uncertainty transactions to `VERIFICATION REQUIRED` (`93.24%` automated decision coverage).

---

## 2. Three-Way Decision System vs. Binary Cutoff (`0.50`) Comparison

Thresholds (`low_risk_prob_max = 0.25`, `high_risk_prob_min = 0.60`, `max_uncertainty = 0.52`) were selected strictly on the **Validation** split without inspecting Held-Out Test.

| Operational Metric | PaySim Binary (`@0.50`) | PaySim Three-Way | Synthetic Binary (`@0.50`) | Synthetic Three-Way |
|---|---:|---:|---:|---:|
| Automated Fraud Recall (`HIGH RISK`) | `0.9994` | `0.4492` | `0.8933` | `0.8533` |
| **Combined Catch Rate (w/ Verification)** | `0.9994` | **`0.9994`** | `0.8933` | **`1.0000`** |
| **Automated False Positive Rate** | `0.00015` | **`0.00000`** | `0.00000` | **`0.00000`** |
| **Frauds Missed (`LOW RISK`)** | `1` | `1` | **`8`** | **`0`** |
| Legit Unnecessarily Auto-Blocked (`FP`) | **`17`** | **`0`** | `0` | `0` |
| Legit Routed to Verification | `0` | `3,182` (`2.73%` of legit) | `0` | `63` (`6.18%` of legit) |
| Verification Rate | `0.0%` | `3.45%` | `0.0%` | `6.76%` |
| Automatic Decision Coverage | `100.0%` | `96.55%` | `100.0%` | `93.24%` |

---

## 3. Behavioural Stability Validation Across Customer Regimes (Held-Out Synthetic Test)

Strictly using historical records with `timestamp < candidate_timestamp`:

| Customer Regime | Count | Frauds | Mean Stability (`/100`) | Mean Dev Score | Amount Z | New Device | New Location | Baseline FPR (`@0.50`) | Proposed Auto FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `normal` | `800` | `0` | `87.27` | `0.047` | `-0.24` | `0.0` | `0.0` | `0.0000` | `0.0000` |
| `legit_shifted` | `164` | `0` | `80.29` | `0.157` | `0.97` | `0.0` | `0.0` | **`0.1220`** | **`0.0000`** |
| `legit_high_value_or_new_merchant` | `44` | `0` | `86.72` | `0.410` | `4.22` | `0.0` | `0.0` | `0.0000` | `0.0000` |
| `new_customer_normal` (`<5` tx) | `12` | `0` | `INSUFFICIENT` | `0.067` | `-0.04` | `0.0` | `0.0` | `0.0000` | `0.0000` |
| `borderline_stealth` (Fraud) | `27` | `27` | `85.81` | `0.491` | `4.07` | `0.0` | `0.0` | - | - |
| `high_value_mule` (Fraud) | `20` | `20` | `81.70` | `0.663` | `9.75` | `0.600` | `0.650` | - | - |
| `takeover_burst` (Fraud) | `28` | `28` | `85.29` | `0.746` | `9.69` | `1.000` | `1.000` | - | - |
