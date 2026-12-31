# PHASE 6 RESEARCH REPORT — SCIENTIFIC VALIDATION, LITERATURE REVIEW & USABILITY

**Project**: Sentinex Research (`https://sentinex-research.vercel.app` | `https://sentinex-research-api.onrender.com`)

---

## 1. Executive Achievements in Phase 6
1. **Extended Statistical Validation (`phase6_validation.py` / `run_phase6.py`)**:
   - Multi-seed reproducibility (`5` seeds on Longitudinal Synthetic UPI; `3` seeds on PaySim Context & Hardened pipelines).
   - `500`–`1,000` stratified bootstrap 95% confidence intervals across PR-AUC, ROC-AUC, F1, Precision, Recall, and FPR.
   - Exact McNemar binomial tests + paired bootstrap `Δ PR-AUC` proving statistically significant gains (`p = 0.000912` overall, `p = 2e-6` on legitimate shift) while honestly documenting that naive Isolation Forest integration (`Model C`) failed significance (`p = 0.375`) and degraded shift FPR (`0.1390 ± 0.0100`).
   - Validation-only verification-workload trade-off sweeps and fraud prevalence stress tests (`0.2%` to `10.0%`).
2. **Verified Academic Literature & Patent Prior-Art Review**:
   - Documented 12+ verified publications (Chow 1970, Platt 1999, Breiman 2001, Liu et al. 2008, Yao 2010/2011, Lopez-Rojas 2014/2016/2018, Chen & Guestrin 2016, Guo et al. 2017, Geifman & El-Yaniv 2017, Lakshminarayanan et al. 2017, Dal Pozzolo et al. 2018) and 4 granted US patents (`US7908645`, `US9185095`, `US10332116B2`, `US11301555B2`).
3. **Complete Research Paper Draft (`RESEARCH_PAPER_DRAFT.md`)**:
   - Prepared publication-structured manuscript distinguishing established techniques from integrated engineering contributions and clearly separating PaySim findings from synthetic longitudinal validation.
4. **Accessible, Plain-Language UI Redesign**:
   - Saved Light/Dark theme switcher (`localStorage`), WCAG keyboard navigation, plain-language tooltips, expandable technical disclosures, `PostgreSQL records` correction, System Health card, Recommended Next Action advice, and a 9-tab interactive Research Validation workbench.

---

## 2. Deliverable Document Index (`c:/sas/docs/`)
- [`PHASE6_RESEARCH_REPORT.md`](./PHASE6_RESEARCH_REPORT.md) (this summary)
- [`RESEARCH_PAPER_DRAFT.md`](./RESEARCH_PAPER_DRAFT.md) (complete structured research paper)
- [`LITERATURE_REVIEW.md`](./LITERATURE_REVIEW.md) (verified DOIs/ISBNs/arXiv citations)
- [`PRIOR_ART_ANALYSIS.md`](./PRIOR_ART_ANALYSIS.md) (verified USPTO prior art + novelty boundary)
- [`STATISTICAL_VALIDATION.md`](./STATISTICAL_VALIDATION.md) (multi-seed, bootstrap CIs, McNemar, prevalence sweep)
- [`SYSTEM_ARCHITECTURE.md`](./SYSTEM_ARCHITECTURE.md) (Mermaid architecture + online/offline separation + PostgreSQL schema)
- [`UI_UX_IMPROVEMENTS.md`](./UI_UX_IMPROVEMENTS.md) (accessibility, light/dark mode, progressive disclosure details)
- [`REPRODUCIBILITY_GUIDE.md`](./REPRODUCIBILITY_GUIDE.md) (seeds, chronological splits, local execution runbook)
