# UI / UX IMPROVEMENTS REPORT (PHASE 6)

**Live Frontend**: `https://sentinex-research.vercel.app`

---

## 1. Accessibility, Theme & Navigation Enhancements
- **Light & Dark Mode (`theme.css` + `App.jsx`)**:
  - Refactored `frontend/src/styles/theme.css` onto CSS custom properties across `[data-theme="dark"]` and `[data-theme="light"]`, replacing hardcoded dark hex colors (`#0f172a`, `#cbd5e1`, `#94a3b8`, `#34d399`, `#f87171`) across `DashboardPage.jsx`, `SimulatorPage.jsx`, `Phase5ValidationPage.jsx`, `AlertsPage.jsx`, `CustomerProfilePage.jsx`, `HistoryPage.jsx`, and `ModelPerformancePage.jsx`.
  - Theme selection persists automatically via `localStorage` (`sentinex_theme`).
- **Keyboard Navigation & Screen-Reader Accessibility**:
  - Added a keyboard `Skip to main content` link (`.skip-link`), high-contrast `:focus-visible` outlines, `aria-current="page"` on active navigation links, `role="dialog"` / `aria-modal="true"` on the login modal, `Escape` handler to close modals and mobile navigation drawer, and Left/Right Arrow key navigation across the 9 research validation tabs (`role="tablist"` / `role="tab"`).
- **Tooltips & Progressive Disclosure (`InfoTooltip.jsx`)**:
  - Added interactive hover/focus/click tooltips (`InfoTooltip`) explaining technical concepts (`Fraud Probability`, `Composite Risk Score`, `Model Uncertainty`, `Anomaly Score`, `Behavioural Stability`, `PR-AUC`) in plain English for non-technical users, faculty, and students.
  - Added expandable `CollapsibleSection` panels to keep primary screens clean while preserving full technical transparency for researchers.

---

## 2. Page-Specific Usability Upgrades

### Main Dashboard (`DashboardPage.jsx`)
- **Fixed Incorrect Label**: Replaced `"SQLite records"` with dynamic dialect reporting displaying **`PostgreSQL records`** (`health?.database?.dialect`).
- **Clear Metric Organization**: Reordered KPIs to Total Transactions, Low-Risk Transactions (Green), Verification Required (Amber), High-Risk Transactions (Red), and Average Risk Score.
- **Plain-Language Risk Guide & System Health Card**: Added visual Low / Verify / High category definitions alongside real-time System Health (`API Environment`, `Database Engine`, `Active Model Bundle`, `Open Review Alerts`).

### Live Transaction Monitoring (`SimulatorPage.jsx`)
- **Action-First Summary**: Displays Decision Badge, **Recommended Next Action** advice card, plain-language metrics (`Fraud Probability`, `Composite Risk Score`, `Model Uncertainty`, `Anomaly Score`, `Behavioural Stability`), and **Reason for This Decision**.
- **Simulated Decision vs. Completed Human Verification**: Added an explicit info banner separating the simulated policy decision (e.g., `VERIFICATION REQUIRED`, `PENDING_REVIEW`) from an actual analyst-verified outcome (`VERIFIED_LEGITIMATE` / `CONFIRMED_FRAUD`).
- **Progressive Disclosure**: Moved classifier probability spreads (`LR` / `RF` / `XGBoost`), inference latency, and top feature contribution tables into an expandable **Technical Details for Researchers** panel.

### Research Validation Interface (`Phase5ValidationPage.jsx`)
- Upgraded from a single long scrolling view into **9 focused sub-tabs**:
  1. `Research Overview`
  2. `PaySim Benchmark`
  3. `Synthetic UPI Benchmark`
  4. `Data Leakage Audit`
  5. `Model Comparison`
  6. `Ablation Study`
  7. `Uncertainty Analysis`
  8. `Three-Way Decision Evaluation`
  9. `Research Limitations`
- Integrated Phase 6 multi-seed CIs, McNemar significance tests, Threshold Sensitivity Trade-off curves, and Shifting Fraud Prevalence plots, while clearly marking synthetic vs. PaySim simulator evidence.
