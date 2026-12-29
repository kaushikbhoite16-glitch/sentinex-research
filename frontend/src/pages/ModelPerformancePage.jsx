import React, { useEffect, useState } from "react";
import { RefreshCw, RotateCcw } from "lucide-react";
import { api } from "../services/api";
import { ExperimentComparisonChart } from "../charts/DashboardCharts";

export default function ModelPerformancePage({ authUser, onRequestLogin }) {
  const [metricsData, setMetricsData] = useState(null);
  const [experiments, setExperiments] = useState(null);
  const [loading, setLoading] = useState(true);
  const [actionBusy, setActionBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState("");
  const [error, setError] = useState("");

  const loadAll = async () => {
    setLoading(true);
    setError("");
    try {
      const [m, exp] = await Promise.all([api.getModelMetrics(), api.getExperiments()]);
      setMetricsData(m);
      setExperiments(exp);
    } catch (err) {
      setError(err.message || "Failed to load model evaluation metrics.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleRetrain = async () => {
    if (!authUser || authUser.role !== "admin") {
      if (onRequestLogin) onRequestLogin();
      setError("Admin authentication is required for controlled model retraining.");
      return;
    }
    setActionBusy(true);
    setStatusMessage("");
    setError("");
    try {
      const res = await api.retrainModel(true);
      setStatusMessage(
        `Controlled retrain ${res.promoted ? "promoted" : "evaluated & held back"}: ${
          res.version_tag
        } (${res.primary_model_name}), PR-AUC=${res.candidate_pr_auc} vs previous=${
          res.previous_active_pr_auc
        }, incorporating ${res.added_verified_feedback_rows} new verified rows.`
      );
      await loadAll();
    } catch (err) {
      setError(err.message || "Controlled retraining failed.");
    } finally {
      setActionBusy(false);
    }
  };

  const handleRollback = async (versionTag) => {
    if (!authUser || authUser.role !== "admin") {
      if (onRequestLogin) onRequestLogin();
      setError("Admin authentication is required for model version rollback.");
      return;
    }
    setActionBusy(true);
    setStatusMessage("");
    setError("");
    try {
      const res = await api.rollbackModel(versionTag);
      setStatusMessage(`Rolled back active model to ${res.active_version}.`);
      await loadAll();
    } catch (err) {
      setError(err.message || "Rollback failed.");
    } finally {
      setActionBusy(false);
    }
  };

  if (loading) return <div className="loading-box">Loading model evaluation metrics...</div>;
  if (error && !metricsData) return <div className="banner-error">{error}</div>;
  if (!metricsData) return null;

  const active = metricsData.active_version;
  const primary = active.metrics?.primary || {};
  const cm = primary.confusion_matrix || {};
  const perModel = active.metrics?.per_model || {};

  return (
    <div>
      {error && <div className="banner-error">{error}</div>}
      {statusMessage && <div className="banner-info">{statusMessage}</div>}

      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header" style={{ marginBottom: 8 }}>
          <div>
            <h3 className="card-title">
              Active Model Version: <code>{active.version_tag}</code> ({active.primary_model_name})
            </h3>
            <div style={{ fontSize: "0.82rem", color: "#94a3b8", marginTop: 4 }}>
              Dataset: <strong>{active.dataset_name}</strong> | Chronological Train Size:{" "}
              <strong>{active.train_size}</strong> ({active.metrics?.train_fraud_count} fraud) |
              Held-Out Test Size: <strong>{active.test_size}</strong> (
              {active.metrics?.test_fraud_count} fraud)
            </div>
          </div>
          <button className="btn btn-primary" disabled={actionBusy} onClick={handleRetrain}>
            <RefreshCw size={15} />
            {actionBusy ? "Processing..." : "Controlled Retrain (Verified Only)"}
          </button>
        </div>
        <div style={{ fontSize: "0.8rem", color: "#94a3b8" }}>
          Calibrated probability estimates via cross-validated sigmoid calibration on training split
          only. Models do not retrain automatically per transaction.
        </div>
      </div>

      <div className="kpi-grid">
        {[
          { label: "PR-AUC (Primary Imbalanced)", val: primary.pr_auc },
          { label: "ROC-AUC", val: primary.roc_auc },
          { label: "Precision", val: primary.precision },
          { label: "Recall", val: primary.recall },
          { label: "F1-Score", val: primary.f1_score },
          { label: "Accuracy (Context Only)", val: primary.accuracy },
        ].map((m) => (
          <div className="card kpi-card" key={m.label}>
            <div className="kpi-label">{m.label}</div>
            <div className="kpi-value">{m.val !== undefined ? Number(m.val).toFixed(4) : "-"}</div>
          </div>
        ))}
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Confusion Matrix (Held-Out Test Set @ 0.50 Cutoff)</h3>
          </div>
          <div className="cm-grid">
            <div className="cm-cell">
              <div className="val" style={{ color: "#34d399" }}>
                {cm.tn ?? 0}
              </div>
              <div className="lbl">True Negative (Legitimate Cleared)</div>
            </div>
            <div className="cm-cell">
              <div className="val" style={{ color: "#fbbf24" }}>
                {cm.fp ?? 0}
              </div>
              <div className="lbl">False Positive (False Alarm)</div>
            </div>
            <div className="cm-cell">
              <div className="val" style={{ color: "#f87171" }}>
                {cm.fn ?? 0}
              </div>
              <div className="lbl">False Negative (Missed Fraud)</div>
            </div>
            <div className="cm-cell">
              <div className="val" style={{ color: "#93c5fd" }}>
                {cm.tp ?? 0}
              </div>
              <div className="lbl">True Positive (Fraud Caught)</div>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Classifier Comparison (Baseline vs Tree Ensemble)</h3>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Classifier</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>PR-AUC</th>
                  <th>ROC-AUC</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(perModel).map(([name, m]) => (
                  <tr key={name}>
                    <td>
                      <strong>{name}</strong>
                      {name === active.primary_model_name && (
                        <span className="badge badge-blue" style={{ marginLeft: 8 }}>
                          Primary
                        </span>
                      )}
                    </td>
                    <td>{m.precision}</td>
                    <td>{m.recall}</td>
                    <td>{m.f1_score}</td>
                    <td>{m.pr_auc}</td>
                    <td>{m.roc_auc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {experiments && (
        <div className="card" style={{ marginBottom: 20 }}>
          <div className="card-header">
            <h3 className="card-title">Experiments 1–4 Comparative Evaluation</h3>
            <span className="badge badge-blue">Chronological Split</span>
          </div>
          <div className="grid-2">
            <ExperimentComparisonChart experiments={experiments.experiments || []} />
            <div>
              <ul className="reason-list" style={{ marginTop: 0 }}>
                {(experiments.limitations || []).map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
              <div className="table-wrap" style={{ marginTop: 12 }}>
                <table>
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>FPR</th>
                      <th>FNR</th>
                      <th>Legit-Shift FPR</th>
                      <th>Verify %</th>
                      <th>Catch w/ Verify</th>
                      <th>Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(experiments.experiments || []).map((e) => (
                      <tr key={e.experiment_id}>
                        <td>
                          <strong>{e.experiment_id}</strong>
                        </td>
                        <td>{e.fpr}</td>
                        <td>{e.fnr}</td>
                        <td>{e.legit_shift_false_positive_rate}</td>
                        <td>{e.verification_required_pct}%</td>
                        <td>{e.catch_rate_with_verification}</td>
                        <td>{e.inference_latency_ms} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Model Version Registry &amp; Rollback</h3>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Version Tag</th>
                <th>Primary Model</th>
                <th>Train / Test</th>
                <th>PR-AUC</th>
                <th>ROC-AUC</th>
                <th>Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {(metricsData.available_versions || []).map((v) => (
                <tr key={v.version_tag}>
                  <td>
                    <code>{v.version_tag}</code>
                  </td>
                  <td>{v.primary_model_name}</td>
                  <td>
                    {v.train_size} / {v.test_size}
                  </td>
                  <td>{v.pr_auc ?? "-"}</td>
                  <td>{v.roc_auc ?? "-"}</td>
                  <td>
                    {v.is_active ? (
                      <span className="badge badge-low">ACTIVE</span>
                    ) : (
                      <span className="badge badge-neutral">INACTIVE</span>
                    )}
                  </td>
                  <td>
                    {!v.is_active && (
                      <button
                        className="btn"
                        disabled={actionBusy}
                        onClick={() => handleRollback(v.version_tag)}
                      >
                        <RotateCcw size={14} />
                        Rollback
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
