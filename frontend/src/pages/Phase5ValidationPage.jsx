import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, FlaskConical, ShieldAlert } from "lucide-react";
import { api } from "../services/api";
import {
  AblationBarChart,
  CalibrationCurveChart,
  PrecisionRecallCurveChart,
  PrevalenceShiftChart,
  ThresholdTradeoffChart,
} from "../charts/DashboardCharts";
import { InfoTooltip } from "../components/InfoTooltip";

const TABS = [
  { id: "overview", label: "Research Overview" },
  { id: "paysim", label: "PaySim Benchmark" },
  { id: "synthetic", label: "Synthetic UPI Benchmark" },
  { id: "leakage", label: "Data Leakage Audit" },
  { id: "models", label: "Model Comparison" },
  { id: "ablation", label: "Ablation Study" },
  { id: "uncertainty", label: "Uncertainty Analysis" },
  { id: "threeway", label: "Three-Way Decision Evaluation" },
  { id: "limitations", label: "Research Limitations" },
];

export default function Phase5ValidationPage() {
  const [report, setReport] = useState(null);
  const [phase6, setPhase6] = useState(null);
  const [activeTab, setActiveTab] = useState("overview");
  const [datasetView, setDatasetView] = useState("paysim"); // 'paysim' | 'synthetic'
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    setLoading(true);
    Promise.all([api.getPhase5Report(), api.getPhase6Report().catch(() => null)])
      .then(([p5, p6]) => {
        setReport(p5);
        setPhase6(p6);
      })
      .catch((err) => setError(err.message || "Failed to load research validation report."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="loading-box">Loading Phase 5 &amp; Phase 6 scientific validation...</div>;
  if (error) return <div className="banner-error">{error}</div>;
  if (!report) return null;

  const audit = report.data_leakage_audit || {};
  const ps = report.paysim_benchmark || {};
  const syn = report.synthetic_longitudinal_benchmark || {};
  const innov = report.research_innovation_assessment || {};

  const activeBenchmark = datasetView === "paysim" ? ps : syn;
  const activeModels = activeBenchmark.model_comparison || [];
  const threeWayObj = activeBenchmark.three_way_and_uncertainty?.decision_comparison || {};
  const binCmp = threeWayObj.binary_threshold_0_50 || {};
  const twCmp = threeWayObj.three_way_decision_control || {};
  const uncAudit = activeBenchmark.three_way_and_uncertainty?.uncertainty_error_audit || {};

  const calibrationSeries =
    datasetView === "paysim"
      ? [
          ps.calibration_and_brier?.calibrated_xgboost && {
            label: "Calibrated XGBoost",
            brier: ps.calibration_and_brier.calibrated_xgboost.brier_score,
            points: ps.calibration_and_brier.calibrated_xgboost.sklearn_points,
          },
          ps.calibration_and_brier?.uncalibrated_xgboost && {
            label: "Uncalibrated XGBoost",
            brier: ps.calibration_and_brier.uncalibrated_xgboost.brier_score,
            points: ps.calibration_and_brier.uncalibrated_xgboost.sklearn_points,
          },
          ps.calibration_and_brier?.calibrated_random_forest && {
            label: "Calibrated RF",
            brier: ps.calibration_and_brier.calibrated_random_forest.brier_score,
            points: ps.calibration_and_brier.calibrated_random_forest.sklearn_points,
          },
        ]
      : [
          syn.calibration_and_brier?.sigmoid_calibrated_rf && {
            label: "Calibrated RF",
            brier: syn.calibration_and_brier.sigmoid_calibrated_rf.brier_score,
            points: syn.calibration_and_brier.sigmoid_calibrated_rf.sklearn_points,
          },
          syn.calibration_and_brier?.uncalibrated_rf && {
            label: "Uncalibrated RF",
            brier: syn.calibration_and_brier.uncalibrated_rf.brier_score,
            points: syn.calibration_and_brier.uncalibrated_rf.sklearn_points,
          },
        ];

  const handleTabKeyDown = (e, idx) => {
    if (e.key === "ArrowRight") {
      setActiveTab(TABS[(idx + 1) % TABS.length].id);
    } else if (e.key === "ArrowLeft") {
      setActiveTab(TABS[(idx - 1 + TABS.length) % TABS.length].id);
    }
  };

  const renderModelComparisonBlock = (bench, labelPrefix) => {
    const models = bench.model_comparison || [];
    const tw = bench.three_way_and_uncertainty?.decision_comparison?.three_way_decision_control || {};
    const bootMap =
      labelPrefix === "PaySim"
        ? phase6?.bootstrap_confidence_intervals?.paysim_test || {}
        : phase6?.bootstrap_confidence_intervals?.synthetic_test || {};
    return (
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <h3 className="card-title">
            Model Comparison — {labelPrefix} Held-Out Test
            <InfoTooltip text="All models evaluated on the same untouched chronological Test split. PR-AUC is preferred over Accuracy due to heavy fraud class imbalance." />
          </h3>
          {labelPrefix.includes("Synthetic") ? (
            <span className="badge badge-amber">Clearly Labelled Synthetic Benchmark</span>
          ) : (
            <span className="badge badge-blue">PaySim Real-Scale Benchmark (6.36M)</span>
          )}
        </div>
        <div className="table-wrap" style={{ marginBottom: 16 }}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>ROC-AUC</th>
                <th>PR-AUC <InfoTooltip text="Area under the Precision-Recall curve. Sensitive to rare fraud classes." /></th>
                <th>FP / FN</th>
                <th>Train (s)</th>
                <th>Infer (ms/tx)</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.model}>
                  <td><strong>{m.model}</strong></td>
                  <td>{m.test.precision}</td>
                  <td>{m.test.recall}</td>
                  <td>{m.test.f1_score}</td>
                  <td>{m.test.roc_auc}</td>
                  <td><strong>{m.test.pr_auc}</strong></td>
                  <td>{m.test.confusion_matrix.fp.toLocaleString()} / {m.test.confusion_matrix.fn.toLocaleString()}</td>
                  <td>{m.train_time_sec}</td>
                  <td>{m.inference_time_ms_per_tx}</td>
                </tr>
              ))}
              {tw.combined_catch_rate_with_verification !== undefined && (
                <tr style={{ background: "var(--accent-blue-soft)" }}>
                  <td><strong>Proposed Three-Way System</strong></td>
                  <td>{tw.automated_high_risk_precision} (Auto)</td>
                  <td>{tw.automated_high_risk_recall} Auto / <strong>{tw.combined_catch_rate_with_verification} w/ Verify</strong></td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>{tw.legit_unnecessarily_blocked} Auto FP / {tw.frauds_missed_as_low_risk} Missed</td>
                  <td>-</td>
                  <td>{tw.inference_time_ms_per_tx}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {Object.keys(bootMap).length > 0 && (
          <div style={{ marginBottom: 16 }}>
            <strong style={{ fontSize: "0.84rem" }}>
              95% Stratified Bootstrap Confidence Intervals ({Object.values(bootMap)[0]?.n_bootstrap || 500} Resamples)
            </strong>
            <div className="table-wrap" style={{ marginTop: 8 }}>
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>PR-AUC [95% CI]</th>
                    <th>ROC-AUC [95% CI]</th>
                    <th>F1 [95% CI]</th>
                    <th>FPR [95% CI]</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(bootMap).map(([key, ci]) => (
                    <tr key={key}>
                      <td><strong>{key}</strong></td>
                      <td>{ci.pr_auc.mean} [{ci.pr_auc.ci_95_low}, {ci.pr_auc.ci_95_high}]</td>
                      <td>{ci.roc_auc.mean} [{ci.roc_auc.ci_95_low}, {ci.roc_auc.ci_95_high}]</td>
                      <td>{ci.f1_score.mean} [{ci.f1_score.ci_95_low}, {ci.f1_score.ci_95_high}]</td>
                      <td>{ci.fpr.mean} [{ci.fpr.ci_95_low}, {ci.fpr.ci_95_high}]</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="grid-2">
          <div className="inset-card">
            <div className="card-header">
              <h4 className="card-title" style={{ fontSize: "0.9rem" }}>Precision-Recall Curves</h4>
            </div>
            <PrecisionRecallCurveChart models={models} />
          </div>
          <div className="inset-card">
            <div className="card-header">
              <h4 className="card-title" style={{ fontSize: "0.9rem" }}>Confusion Matrices</h4>
            </div>
            <div style={{ display: "grid", gap: 8 }}>
              {models.map((m) => (
                <div key={m.model} className="card" style={{ padding: 10 }}>
                  <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: 4 }}>{m.model}</div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 6, fontSize: "0.78rem" }}>
                    <div>TN: <strong style={{ color: "var(--low-green-text)" }}>{m.test.confusion_matrix.tn.toLocaleString()}</strong></div>
                    <div>FP: <strong style={{ color: "var(--verify-amber-text)" }}>{m.test.confusion_matrix.fp.toLocaleString()}</strong></div>
                    <div>FN: <strong style={{ color: "var(--high-red-text)" }}>{m.test.confusion_matrix.fn.toLocaleString()}</strong></div>
                    <div>TP: <strong style={{ color: "var(--accent-blue-text)" }}>{m.test.confusion_matrix.tp.toLocaleString()}</strong></div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div>
      {/* Header Banner */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-header" style={{ marginBottom: 6 }}>
          <div>
            <h2 className="card-title" style={{ fontSize: "1.1rem" }}>
              <FlaskConical size={18} color="var(--accent-blue)" aria-hidden="true" />
              Phase 5 – Research Validation &amp; Phase 6 Statistical Evidence
            </h2>
            <div style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginTop: 4 }}>
              Comparing PaySim (<strong>6,362,604</strong> simulated mobile-money records) against Controlled
              Longitudinal Synthetic UPI (<strong>4,379</strong> synthetic records across 55 customers)
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              className={`btn ${datasetView === "paysim" ? "btn-primary" : ""}`}
              onClick={() => setDatasetView("paysim")}
            >
              PaySim Benchmark (6.36M)
            </button>
            <button
              type="button"
              className={`btn ${datasetView === "synthetic" ? "btn-primary" : ""}`}
              onClick={() => setDatasetView("synthetic")}
            >
              Longitudinal UPI (Synthetic)
            </button>
          </div>
        </div>
        <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
          Active Split: <strong>{activeBenchmark.splits?.chronological_rule}</strong>
          {datasetView === "synthetic" ? (
            <span className="badge badge-amber" style={{ marginLeft: 10 }}>Synthetic Longitudinal Evidence Only</span>
          ) : (
            <span className="badge badge-blue" style={{ marginLeft: 10 }}>PaySim Simulator Evidence (Single-Use Senders)</span>
          )}
        </div>
      </div>

      {/* 9-Tab Sub-Navigation */}
      <div className="tab-strip" role="tablist" aria-label="Research Validation Sections">
        {TABS.map((t, idx) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            id={`tab-${t.id}`}
            aria-selected={activeTab === t.id}
            className={`tab-btn ${activeTab === t.id ? "active" : ""}`}
            onClick={() => setActiveTab(t.id)}
            onKeyDown={(e) => handleTabKeyDown(e, idx)}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* TAB 1: RESEARCH OVERVIEW */}
      {activeTab === "overview" && (
        <div style={{ display: "grid", gap: 18 }}>
          <div className="kpi-grid" style={{ marginBottom: 0 }}>
            <div className="card kpi-card">
              <div className="kpi-label">Leakage Status <InfoTooltip text="Zero target/future/duplicate leakage; PaySim 0.9991 PR-AUC traced to simulator exact-balance-drain rule." /></div>
              <div className="kpi-value" style={{ fontSize: "1.02rem", color: "var(--verify-amber-text)" }}>
                Artifact Identified
              </div>
              <div className="kpi-sub">No-Drain PR-AUC: 0.6882 vs 0.9991</div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">PaySim Multi-Seed (3 Seeds)</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem" }}>
                {phase6?.paysim_multi_seed_reproducibility?.aggregated?.hard_xgb_pr_auc
                  ? `${phase6.paysim_multi_seed_reproducibility.aggregated.hard_xgb_pr_auc.mean} ± ${phase6.paysim_multi_seed_reproducibility.aggregated.hard_xgb_pr_auc.std}`
                  : "0.6882"}
              </div>
              <div className="kpi-sub">Hardened XGBoost PR-AUC (seeds 7, 21, 42)</div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">Synthetic Multi-Seed (5 Seeds)</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem", color: "var(--low-green-text)" }}>
                {phase6?.synthetic_multi_seed_reproducibility?.aggregated?.model_e_catch_rate
                  ? `${phase6.synthetic_multi_seed_reproducibility.aggregated.model_e_catch_rate.mean} ± ${phase6.synthetic_multi_seed_reproducibility.aggregated.model_e_catch_rate.std}`
                  : "1.0000"}
              </div>
              <div className="kpi-sub">Model E Combined Catch Rate (synthetic)</div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">PaySim Auto False Blocks</div>
              <div className="kpi-value" style={{ fontSize: "1.2rem", color: "var(--low-green-text)" }}>
                0 <span style={{ fontSize: "0.85rem", fontWeight: 500 }}>(vs 17 Binary)</span>
              </div>
              <div className="kpi-sub">3.45% verification rate | 96.55% auto coverage</div>
            </div>
          </div>

          {phase6?.statistical_comparisons && (
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">
                  Exact Statistical Comparisons (McNemar Test &amp; Paired Bootstrap 95% CI)
                  <InfoTooltip text="Tests whether error reductions and PR-AUC gains between model variants are statistically significant (p < 0.05)." />
                </h3>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Benchmark &amp; Comparison</th>
                      <th>McNemar Discordant (n10 / n01)</th>
                      <th>Exact p-value</th>
                      <th>Significant (p &lt; 0.05)</th>
                      <th>Δ PR-AUC [95% CI]</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(phase6.statistical_comparisons.paysim_test || []).map((st) => (
                      <tr key={st.comparison}>
                        <td><strong>PaySim:</strong> {st.comparison}</td>
                        <td>{st.b_correct_a_wrong_n10} / {st.a_correct_b_wrong_n01}</td>
                        <td>{st.mcnemar_exact_p_value}</td>
                        <td>
                          <span className={`badge ${st.significant_at_0_05 ? "badge-green" : "badge-neutral"}`}>
                            {st.significant_at_0_05 ? "Yes" : "No"}
                          </span>
                        </td>
                        <td>{st.delta_pr_auc_mean} {st.delta_pr_auc_ci_95 ? `[${st.delta_pr_auc_ci_95[0]}, ${st.delta_pr_auc_ci_95[1]}]` : ""}</td>
                      </tr>
                    ))}
                    {(phase6.statistical_comparisons.synthetic_test || []).map((st) => (
                      <tr key={st.comparison}>
                        <td><strong>Synthetic UPI:</strong> {st.comparison}</td>
                        <td>{st.b_correct_a_wrong_n10} / {st.a_correct_b_wrong_n01}</td>
                        <td>{st.mcnemar_exact_p_value}</td>
                        <td>
                          <span className={`badge ${st.significant_at_0_05 ? "badge-green" : "badge-neutral"}`}>
                            {st.significant_at_0_05 ? "Yes" : "No"}
                          </span>
                        </td>
                        <td>{st.delta_pr_auc_mean} {st.delta_pr_auc_ci_95 ? `[${st.delta_pr_auc_ci_95[0]}, ${st.delta_pr_auc_ci_95[1]}]` : ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title"><CheckCircle2 size={16} color="var(--low-green)" /> Key Research Findings</h3>
              </div>
              <ul className="reason-list" style={{ marginTop: 0 }}>
                {(innov.proposed_system_contributions || []).map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
            <div className="card">
              <div className="card-header">
                <h3 className="card-title"><AlertTriangle size={16} color="var(--verify-amber)" /> Honest Evidence Boundaries</h3>
              </div>
              <ul className="reason-list" style={{ marginTop: 0 }}>
                {(innov.limitations || []).map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: PAYSIM BENCHMARK */}
      {activeTab === "paysim" && (
        <div>
          <div className="banner-info">
            <strong>PaySim Real-Scale Benchmark:</strong> 6,362,604 cleaned records across 31 simulated days.
            Remember: PaySim has 0 originators with &ge;5 transactions, so it evaluates transaction/destination
            risk + uncertainty decision control, NOT personal sender stability.
          </div>
          {renderModelComparisonBlock(ps, "PaySim")}
        </div>
      )}

      {/* TAB 3: SYNTHETIC UPI BENCHMARK */}
      {activeTab === "synthetic" && (
        <div>
          <div className="banner-warning">
            <strong>Clearly Labelled Synthetic Evidence:</strong> Controlled Longitudinal Synthetic UPI
            (4,379 transactions across 55 customers over 75 days) created specifically to evaluate multi-window
            behavioural stability, device/location consistency, and legitimate pattern shifts.
          </div>
          {renderModelComparisonBlock(syn, "Synthetic UPI")}
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Behavioural Stability Validation Across Customer Regimes</h3>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Customer Regime</th>
                    <th>Count</th>
                    <th>Frauds</th>
                    <th>Mean Stability</th>
                    <th>Mean Dev</th>
                    <th>Amount Z</th>
                    <th>New Device / Loc</th>
                    <th>Baseline FPR</th>
                    <th>Proposed Auto FPR</th>
                  </tr>
                </thead>
                <tbody>
                  {(syn.behavioural_subgroups_test || []).map((sg) => (
                    <tr key={sg.pattern_tag}>
                      <td><strong>{sg.pattern_tag}</strong></td>
                      <td>{sg.count}</td>
                      <td>{sg.fraud_count}</td>
                      <td>{sg.mean_stability_score !== null ? `${sg.mean_stability_score} / 100` : "INSUFFICIENT"}</td>
                      <td>{sg.mean_deviation_score}</td>
                      <td>{sg.mean_amount_z}</td>
                      <td>{sg.new_device_rate} / {sg.new_location_rate}</td>
                      <td>{sg.baseline_fpr_at_0_50 !== null ? sg.baseline_fpr_at_0_50 : "-"}</td>
                      <td style={{ color: "var(--low-green-text)", fontWeight: 600 }}>
                        {sg.proposed_auto_fpr !== null ? sg.proposed_auto_fpr : "-"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: DATA LEAKAGE AUDIT */}
      {activeTab === "leakage" && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <ShieldAlert size={17} color="var(--verify-amber)" /> Data Leakage Audit &amp; PaySim PR-AUC 0.9991 Investigation
            </h3>
            <span className="badge badge-amber">{audit.overall_status}</span>
          </div>

          <div className="kpi-grid" style={{ marginBottom: 14 }}>
            <div className="inset-card kpi-card">
              <div className="kpi-label">Exact Row Duplicates</div>
              <div className="kpi-value" style={{ color: "var(--low-green-text)" }}>
                {audit.paysim_split_statistics?.exact_row_duplicates_across_dataset ?? 0}
              </div>
              <div className="kpi-sub">Across Train / Val / Test</div>
            </div>
            <div className="inset-card kpi-card">
              <div className="kpi-label">Fraud Exact Balance Drain</div>
              <div className="kpi-value" style={{ color: "var(--verify-amber-text)" }}>
                {audit.paysim_split_statistics?.paysim_exact_balance_drain_fraud?.toLocaleString()} /{" "}
                {audit.paysim_split_statistics?.paysim_total_fraud?.toLocaleString()}
              </div>
              <div className="kpi-sub">97.82% frauds drain oldbalanceOrg to 0</div>
            </div>
            <div className="inset-card kpi-card">
              <div className="kpi-label">Legit Exact Drain</div>
              <div className="kpi-value">
                {audit.paysim_split_statistics?.paysim_exact_balance_drain_legit} / 6,354,407
              </div>
              <div className="kpi-sub">0 in Val &amp; Test (0.000016%)</div>
            </div>
            <div className="inset-card kpi-card">
              <div className="kpi-label">Prior Drift (Train -&gt; Test)</div>
              <div className="kpi-value" style={{ fontSize: "1.15rem" }}>
                {audit.paysim_split_statistics?.train_fraud_rate_pct}% -&gt;{" "}
                {audit.paysim_split_statistics?.test_fraud_rate_pct}%
              </div>
              <div className="kpi-sub">16.8x higher density in late steps</div>
            </div>
          </div>

          <div className="table-wrap" style={{ marginBottom: 16 }}>
            <table>
              <thead>
                <tr>
                  <th>Audit Dimension</th>
                  <th>Status</th>
                  <th>Empirical Evidence</th>
                </tr>
              </thead>
              <tbody>
                {(audit.checks || []).map((c, idx) => (
                  <tr key={idx}>
                    <td><strong>{c.category}</strong></td>
                    <td>
                      <span className={`badge ${c.status.startsWith("PASS") ? "badge-green" : "badge-amber"}`}>
                        {c.status}
                      </span>
                    </td>
                    <td style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>{c.evidence}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <strong style={{ fontSize: "0.86rem" }}>
            Hardened No-Drain-Shortcut Counterfactual (PaySim Test Without Exact Balance Drain)
          </strong>
          <div className="table-wrap" style={{ marginTop: 8 }}>
            <table>
              <thead>
                <tr>
                  <th>Hardened Model</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                  <th>ROC-AUC</th>
                  <th>PR-AUC</th>
                  <th>FP / FN</th>
                </tr>
              </thead>
              <tbody>
                {(audit.hardened_no_drain_counterfactual || []).map((m) => (
                  <tr key={m.model}>
                    <td><strong>{m.model}</strong></td>
                    <td>{m.test.precision}</td>
                    <td>{m.test.recall}</td>
                    <td>{m.test.f1_score}</td>
                    <td>{m.test.roc_auc}</td>
                    <td><strong>{m.test.pr_auc}</strong></td>
                    <td>{m.test.confusion_matrix.fp} / {m.test.confusion_matrix.fn}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TAB 5: MODEL COMPARISON */}
      {activeTab === "models" && renderModelComparisonBlock(activeBenchmark, datasetView === "paysim" ? "PaySim" : "Synthetic UPI")}

      {/* TAB 6: ABLATION STUDY */}
      {activeTab === "ablation" && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Controlled Ablation Study (Models A–E on Identical Chronological Splits)</h3>
            <span className="badge badge-amber">Longitudinal Synthetic UPI Benchmark</span>
          </div>
          <div className="grid-2">
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Variant</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>PR-AUC</th>
                    <th>Shift FPR</th>
                    <th>Verify %</th>
                    <th>Catch w/ Verify</th>
                  </tr>
                </thead>
                <tbody>
                  {(syn.ablation_study || []).map((r) => (
                    <tr key={r.model_id}>
                      <td>
                        <strong>{r.model_id}</strong>
                        <div style={{ fontSize: "0.74rem", color: "var(--text-secondary)" }}>{r.name}</div>
                      </td>
                      <td>{r.precision}</td>
                      <td>{r.recall}</td>
                      <td>{r.f1_score}</td>
                      <td>{r.pr_auc}</td>
                      <td style={{ color: r.legit_shift_fpr > 0 ? "var(--high-red-text)" : "var(--low-green-text)" }}>
                        {r.legit_shift_fpr}
                      </td>
                      <td>{r.verification_rate_pct}%</td>
                      <td><strong>{r.catch_rate_with_verify}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div>
              <AblationBarChart rows={syn.ablation_study || []} />
            </div>
          </div>

          {phase6?.synthetic_multi_seed_reproducibility?.aggregated && (
            <div style={{ marginTop: 14 }}>
              <strong style={{ fontSize: "0.84rem" }}>Multi-Seed Ablation Summary (Seeds 7, 21, 42, 84, 128)</strong>
              <div className="table-wrap" style={{ marginTop: 8 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Metric Across 5 Seeds</th>
                      <th>Mean ± Std Dev</th>
                      <th>Min – Max</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(phase6.synthetic_multi_seed_reproducibility.aggregated).map(([k, v]) => (
                      <tr key={k}>
                        <td><code>{k}</code></td>
                        <td><strong>{v.mean} ± {v.std}</strong></td>
                        <td>{v.min} – {v.max}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 7: UNCERTAINTY ANALYSIS */}
      {activeTab === "uncertainty" && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              Probability Calibration, Brier Score &amp; Uncertainty Error Audit (
              {datasetView === "paysim" ? "PaySim" : "Synthetic UPI"})
            </h3>
          </div>
          <div className="grid-2">
            <div>
              <CalibrationCurveChart series={calibrationSeries} />
            </div>
            <div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Uncertainty Band</th>
                      <th>Count</th>
                      <th>Share</th>
                      <th>Error Rate</th>
                      <th>Mean Spread</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(uncAudit.uncertainty_bands || []).map((b) => (
                      <tr key={b.uncertainty_level}>
                        <td><strong>{b.uncertainty_level}</strong></td>
                        <td>{b.count.toLocaleString()}</td>
                        <td>{b.share_pct}%</td>
                        <td style={{ color: b.binary_error_rate > 0.01 ? "var(--high-red-text)" : "var(--low-green-text)", fontWeight: 600 }}>
                          {(b.binary_error_rate * 100).toFixed(3)}%
                        </td>
                        <td>{b.mean_spread}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="inset-card" style={{ marginTop: 12, fontSize: "0.81rem" }}>
                Misclassified Mean Uncertainty: <strong>{uncAudit.misclassified_mean_uncertainty}</strong> vs Correct:{" "}
                <strong>{uncAudit.correct_mean_uncertainty}</strong>
                <br />
                Misclassified Mean Classifier Spread: <strong>{uncAudit.misclassified_mean_spread}</strong> vs Correct:{" "}
                <strong>{uncAudit.correct_mean_spread}</strong>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 8: THREE-WAY DECISION EVALUATION */}
      {activeTab === "threeway" && (
        <div style={{ display: "grid", gap: 18 }}>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                Three-Way Decision Control vs Binary Cutoff (@0.50) — {datasetView === "paysim" ? "PaySim" : "Synthetic UPI"}
              </h3>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Operational Metric</th>
                    <th>Binary (@0.50)</th>
                    <th>Proposed Three-Way System</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Automated Fraud Detection (Recall)</td>
                    <td>{binCmp.fraud_detection_rate_recall}</td>
                    <td>{twCmp.automated_high_risk_recall} (Auto)</td>
                  </tr>
                  <tr>
                    <td>Combined Catch Rate (w/ Step-Up Verify)</td>
                    <td>{binCmp.fraud_detection_rate_recall}</td>
                    <td style={{ color: "var(--low-green-text)", fontWeight: 700 }}>{twCmp.combined_catch_rate_with_verification}</td>
                  </tr>
                  <tr>
                    <td>Automated False Positive Rate</td>
                    <td>{binCmp.false_positive_rate}</td>
                    <td style={{ color: "var(--low-green-text)", fontWeight: 700 }}>{twCmp.automated_false_positive_rate}</td>
                  </tr>
                  <tr>
                    <td>Frauds Missed (Cleared Low Risk)</td>
                    <td>{binCmp.frauds_missed}</td>
                    <td><strong>{twCmp.frauds_missed_as_low_risk}</strong></td>
                  </tr>
                  <tr>
                    <td>Verification Workload Rate</td>
                    <td>0.0%</td>
                    <td>{twCmp.verification_rate_pct}%</td>
                  </tr>
                  <tr>
                    <td>Legitimate Transactions Unnecessarily Auto-Blocked</td>
                    <td>{binCmp.legit_unnecessarily_blocked}</td>
                    <td style={{ color: "var(--low-green-text)", fontWeight: 700 }}>{twCmp.legit_unnecessarily_blocked}</td>
                  </tr>
                  <tr>
                    <td>Automatic Decision Coverage</td>
                    <td>100.0%</td>
                    <td>{twCmp.automatic_decision_coverage_pct}%</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {phase6 && (
            <div className="grid-2" style={{ marginBottom: 0 }}>
              <div className="card">
                <div className="card-header">
                  <h3 className="card-title">Validation Threshold Trade-Off (Verification % vs Recall)</h3>
                </div>
                <ThresholdTradeoffChart
                  rows={
                    datasetView === "paysim"
                      ? phase6.threshold_sensitivity_validation?.paysim_validation
                      : phase6.threshold_sensitivity_validation?.synthetic_validation
                  }
                />
              </div>
              <div className="card">
                <div className="card-header">
                  <h3 className="card-title">Evaluation Under Shifting Fraud Prevalence (0.2% – 10%)</h3>
                </div>
                <PrevalenceShiftChart rows={phase6.prevalence_shift_evaluation?.paysim_test_resampled} />
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 9: RESEARCH LIMITATIONS */}
      {activeTab === "limitations" && (
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Established Methods vs. Sentinex Contributions</h3>
            </div>
            <strong style={{ fontSize: "0.84rem", color: "var(--accent-blue-text)" }}>Established ML Techniques Reused</strong>
            <ul className="reason-list" style={{ marginBottom: 12 }}>
              {(innov.established_techniques || []).map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
            <strong style={{ fontSize: "0.84rem", color: "var(--low-green-text)" }}>Architectural Contributions</strong>
            <ul className="reason-list">
              {(innov.proposed_system_contributions || []).map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Documented Research Limitations</h3>
            </div>
            <ul className="reason-list" style={{ marginTop: 0 }}>
              {(innov.limitations || []).map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}
