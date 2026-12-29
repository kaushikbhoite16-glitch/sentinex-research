import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, FlaskConical, ShieldAlert } from "lucide-react";
import { api } from "../services/api";
import {
  AblationBarChart,
  CalibrationCurveChart,
  PrecisionRecallCurveChart,
} from "../charts/DashboardCharts";

export default function Phase5ValidationPage() {
  const [report, setReport] = useState(null);
  const [datasetView, setDatasetView] = useState("paysim"); // 'paysim' | 'synthetic'
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    setLoading(true);
    api
      .getPhase5Report()
      .then(setReport)
      .catch((err) => setError(err.message || "Failed to load Phase 5 validation report."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="loading-box">Loading Phase 5 scientific validation results...</div>;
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

  return (
    <div>
      {/* Header Card */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header" style={{ marginBottom: 8 }}>
          <div>
            <h2 className="card-title" style={{ fontSize: "1.1rem", display: "flex", alignItems: "center", gap: 8 }}>
              <FlaskConical size={18} color="#60a5fa" />
              Phase 5 – Research Validation
            </h2>
            <div style={{ fontSize: "0.82rem", color: "#94a3b8", marginTop: 4 }}>
              Scientifically honest validation across PaySim (<strong>6,362,604</strong> clean records) and
              Controlled Longitudinal Synthetic UPI (<strong>4,379</strong> records, 55 customers) | Seed:{" "}
              <strong>{report.seed}</strong> | Validation Runtime: <strong>{report.duration_sec}s</strong>
            </div>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              className={`btn ${datasetView === "paysim" ? "btn-primary" : ""}`}
              onClick={() => setDatasetView("paysim")}
            >
              PaySim Benchmark (6.36M)
            </button>
            <button
              className={`btn ${datasetView === "synthetic" ? "btn-primary" : ""}`}
              onClick={() => setDatasetView("synthetic")}
            >
              Longitudinal UPI (Synthetic)
            </button>
          </div>
        </div>
        <div style={{ fontSize: "0.8rem", color: "#cbd5e1" }}>
          Active Split: <strong>{activeBenchmark.splits?.chronological_rule}</strong>
          {datasetView === "synthetic" && (
            <span className="badge badge-amber" style={{ marginLeft: 10 }}>
              Clearly Labelled Synthetic Benchmark
            </span>
          )}
        </div>
      </div>

      {/* 1. Data Leakage Audit */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <ShieldAlert size={17} color="#f59e0b" />
            1. Data Leakage Audit &amp; PaySim PR-AUC 0.9991 Investigation
          </h3>
          <span className="badge badge-amber">{audit.overall_status}</span>
        </div>

        <div className="kpi-grid" style={{ marginBottom: 14 }}>
          <div className="card kpi-card">
            <div className="kpi-label">Exact Row Duplicates</div>
            <div className="kpi-value" style={{ color: "#34d399" }}>
              {audit.paysim_split_statistics?.exact_row_duplicates_across_dataset ?? 0}
            </div>
            <div className="kpi-sub">Across Train / Val / Test</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">PaySim Fraud Exact Balance Drain</div>
            <div className="kpi-value" style={{ color: "#fbbf24" }}>
              {audit.paysim_split_statistics?.paysim_exact_balance_drain_fraud?.toLocaleString()} /{" "}
              {audit.paysim_split_statistics?.paysim_total_fraud?.toLocaleString()}
            </div>
            <div className="kpi-sub">97.82% frauds drain oldbalanceOrg exactly</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">PaySim Legit Exact Drain</div>
            <div className="kpi-value">
              {audit.paysim_split_statistics?.paysim_exact_balance_drain_legit} / 6,354,407
            </div>
            <div className="kpi-sub">0 in Val &amp; Test (0.000016% overall)</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">Prior Shift (Train -&gt; Test)</div>
            <div className="kpi-value" style={{ fontSize: "1.15rem" }}>
              {audit.paysim_split_statistics?.train_fraud_rate_pct}% -&gt;{" "}
              {audit.paysim_split_statistics?.test_fraud_rate_pct}%
            </div>
            <div className="kpi-sub">16.8x higher fraud density in late steps</div>
          </div>
        </div>

        <div className="table-wrap" style={{ marginBottom: 14 }}>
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
                  <td style={{ fontSize: "0.82rem", color: "#cbd5e1" }}>{c.evidence}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <strong style={{ fontSize: "0.85rem" }}>
          Corrective Counterfactual: PaySim Without Exact-Balance-Drain Shortcut (Held-Out Test)
        </strong>
        <div className="table-wrap" style={{ marginTop: 8 }}>
          <table>
            <thead>
              <tr>
                <th>Hardened Model (No oldbalance* Ratio)</th>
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
                  <td>{m.test.pr_auc}</td>
                  <td>{m.test.confusion_matrix.fp} / {m.test.confusion_matrix.fn}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 2. Model Comparison + PR Curves + Confusion Matrices */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <h3 className="card-title">
            2. Model Comparison (Identical Chronological Splits —{" "}
            {datasetView === "paysim" ? "PaySim Held-Out Test" : "Longitudinal UPI Synthetic Held-Out Test"})
          </h3>
        </div>
        <div className="table-wrap" style={{ marginBottom: 16 }}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>ROC-AUC</th>
                <th>PR-AUC</th>
                <th>FP</th>
                <th>FN</th>
                <th>Train (s)</th>
                <th>Infer (ms/tx)</th>
              </tr>
            </thead>
            <tbody>
              {activeModels.map((m) => (
                <tr key={m.model}>
                  <td><strong>{m.model}</strong></td>
                  <td>{m.test.accuracy}</td>
                  <td>{m.test.precision}</td>
                  <td>{m.test.recall}</td>
                  <td>{m.test.f1_score}</td>
                  <td>{m.test.roc_auc}</td>
                  <td><strong>{m.test.pr_auc}</strong></td>
                  <td>{m.test.confusion_matrix.fp.toLocaleString()}</td>
                  <td>{m.test.confusion_matrix.fn.toLocaleString()}</td>
                  <td>{m.train_time_sec}</td>
                  <td>{m.inference_time_ms_per_tx}</td>
                </tr>
              ))}
              {twCmp.combined_catch_rate_with_verification !== undefined && (
                <tr style={{ background: "rgba(59, 130, 246, 0.08)" }}>
                  <td><strong>Proposed Context-Aware Three-Way Control</strong></td>
                  <td>-</td>
                  <td>{twCmp.automated_high_risk_precision} (Auto)</td>
                  <td>
                    {twCmp.automated_high_risk_recall} Auto /{" "}
                    <strong>{twCmp.combined_catch_rate_with_verification} w/ Verify</strong>
                  </td>
                  <td>-</td>
                  <td>-</td>
                  <td>-</td>
                  <td>{twCmp.legit_unnecessarily_blocked} (Auto)</td>
                  <td>{twCmp.frauds_missed_as_low_risk} (Missed)</td>
                  <td>-</td>
                  <td>{twCmp.inference_time_ms_per_tx}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="grid-2">
          <div className="card" style={{ background: "rgba(15, 23, 42, 0.45)" }}>
            <div className="card-header">
              <h4 className="card-title" style={{ fontSize: "0.92rem" }}>Precision-Recall Curves (Held-Out Test)</h4>
            </div>
            <PrecisionRecallCurveChart models={activeModels} />
          </div>

          <div className="card" style={{ background: "rgba(15, 23, 42, 0.45)" }}>
            <div className="card-header">
              <h4 className="card-title" style={{ fontSize: "0.92rem" }}>Confusion Matrices (Held-Out Test Models)</h4>
            </div>
            <div style={{ display: "grid", gap: 10 }}>
              {activeModels.map((m) => (
                <div key={m.model} style={{ border: "1px solid rgba(148,163,184,0.16)", borderRadius: 8, padding: 10 }}>
                  <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: 6 }}>{m.model}</div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 8, fontSize: "0.78rem" }}>
                    <div>TN: <strong style={{ color: "#34d399" }}>{m.test.confusion_matrix.tn.toLocaleString()}</strong></div>
                    <div>FP: <strong style={{ color: "#fbbf24" }}>{m.test.confusion_matrix.fp.toLocaleString()}</strong></div>
                    <div>FN: <strong style={{ color: "#f87171" }}>{m.test.confusion_matrix.fn.toLocaleString()}</strong></div>
                    <div>TP: <strong style={{ color: "#93c5fd" }}>{m.test.confusion_matrix.tp.toLocaleString()}</strong></div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* 3. Three-Way Decision Comparison & 4. Model Uncertainty + Calibration */}
      <div className="grid-2" style={{ marginBottom: 18 }}>
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">3. Three-Way Decision Control vs Binary Cutoff (@0.50)</h3>
          </div>
          <div style={{ fontSize: "0.78rem", color: "#94a3b8", marginBottom: 10 }}>
            Thresholds verified strictly on Validation split (Test untouched during tuning).
          </div>
          <div className="table-wrap" style={{ marginBottom: 12 }}>
            <table>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Binary (@0.50)</th>
                  <th>Proposed Three-Way</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Auto Fraud Detection (Recall)</td>
                  <td>{binCmp.fraud_detection_rate_recall}</td>
                  <td>{twCmp.automated_high_risk_recall} (Auto)</td>
                </tr>
                <tr>
                  <td>Catch Rate (w/ Step-Up Verify)</td>
                  <td>{binCmp.fraud_detection_rate_recall}</td>
                  <td><strong style={{ color: "#34d399" }}>{twCmp.combined_catch_rate_with_verification}</strong></td>
                </tr>
                <tr>
                  <td>Auto False Positive Rate</td>
                  <td>{binCmp.false_positive_rate}</td>
                  <td><strong style={{ color: "#34d399" }}>{twCmp.automated_false_positive_rate}</strong></td>
                </tr>
                <tr>
                  <td>Frauds Missed (Cleared Low Risk)</td>
                  <td>{binCmp.frauds_missed}</td>
                  <td><strong>{twCmp.frauds_missed_as_low_risk}</strong></td>
                </tr>
                <tr>
                  <td>Verification Rate</td>
                  <td>0.0%</td>
                  <td>{twCmp.verification_rate_pct}%</td>
                </tr>
                <tr>
                  <td>Legit Unnecessarily Auto-Blocked</td>
                  <td>{binCmp.legit_unnecessarily_blocked}</td>
                  <td><strong style={{ color: "#34d399" }}>{twCmp.legit_unnecessarily_blocked}</strong></td>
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

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">4. Calibration Curve, Brier Score &amp; Uncertainty Audit</h3>
          </div>
          <CalibrationCurveChart series={calibrationSeries} />
          <div className="table-wrap" style={{ marginTop: 12 }}>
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
                    <td><strong style={{ color: b.binary_error_rate > 0.01 ? "#f87171" : "#34d399" }}>{(b.binary_error_rate * 100).toFixed(3)}%</strong></td>
                    <td>{b.mean_spread}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div style={{ fontSize: "0.78rem", color: "#cbd5e1", marginTop: 8 }}>
            Misclassified Mean Uncertainty: <strong>{uncAudit.misclassified_mean_uncertainty}</strong> vs Correct:{" "}
            <strong>{uncAudit.correct_mean_uncertainty}</strong> | Misclassified Spread:{" "}
            <strong>{uncAudit.misclassified_mean_spread}</strong> vs Correct: <strong>{uncAudit.correct_mean_spread}</strong>
          </div>
        </div>
      </div>

      {/* 5. Controlled Ablation Study */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <h3 className="card-title">5. Controlled Ablation Study (Models A–E on Identical Chronological Splits)</h3>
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
                      <div style={{ fontSize: "0.74rem", color: "#94a3b8" }}>{r.name}</div>
                    </td>
                    <td>{r.precision}</td>
                    <td>{r.recall}</td>
                    <td>{r.f1_score}</td>
                    <td>{r.pr_auc}</td>
                    <td style={{ color: r.legit_shift_fpr > 0 ? "#f87171" : "#34d399" }}>{r.legit_shift_fpr}</td>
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
      </div>

      {/* 6. Behavioural Stability Evaluation */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <h3 className="card-title">6. Behavioural Stability Validation (Historical Information Only)</h3>
        </div>
        <div className="banner-info" style={{ marginBottom: 12 }}>
          <strong>Dataset Disclosure:</strong> {ps.sender_history_limitation} Consequently, multi-window individual
          behavioural stability is validated below on our Controlled Longitudinal Synthetic UPI benchmark (4,379 rows, 55 customers).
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
                <th>New Device</th>
                <th>New Loc</th>
                <th>Baseline FPR</th>
                <th>Proposed FPR</th>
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
                  <td>{sg.new_device_rate}</td>
                  <td>{sg.new_location_rate}</td>
                  <td>{sg.baseline_fpr_at_0_50 !== null ? sg.baseline_fpr_at_0_50 : "-"}</td>
                  <td style={{ color: "#34d399" }}>{sg.proposed_auto_fpr !== null ? sg.proposed_auto_fpr : "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 7. Research Findings & Limitations */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <CheckCircle2 size={17} color="#34d399" />
              Key Research Findings &amp; Innovation Scope
            </h3>
          </div>
          <strong style={{ fontSize: "0.84rem", color: "#93c5fd" }}>Established Techniques Reused</strong>
          <ul className="reason-list" style={{ marginBottom: 10 }}>
            {(innov.established_techniques || []).map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
          <strong style={{ fontSize: "0.84rem", color: "#34d399" }}>Proposed System Contributions</strong>
          <ul className="reason-list" style={{ marginBottom: 0 }}>
            {(innov.proposed_system_contributions || []).map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <AlertTriangle size={17} color="#fbbf24" />
              Honest Research Limitations
            </h3>
          </div>
          <ul className="reason-list" style={{ marginBottom: 0 }}>
            {(innov.limitations || []).map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
