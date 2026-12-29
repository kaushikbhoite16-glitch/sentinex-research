import React, { useEffect, useState } from "react";
import { api } from "../services/api";
import { DecisionBadge, StabilityDisplay } from "../components/DecisionBadge";
import {
  AnomalyHistogramChart,
  ExperimentComparisonChart,
  FeatureImportanceChart,
  RiskDistributionDoughnut,
} from "../charts/DashboardCharts";

export default function FraudAnalysisPage() {
  const [analytics, setAnalytics] = useState(null);
  const [experiments, setExperiments] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([api.getDashboardAnalytics(), api.getExperiments()])
      .then(([ana, exp]) => {
        setAnalytics(ana);
        setExperiments(exp);
      })
      .catch((err) => setError(err.message || "Failed to load fraud analysis data."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="loading-box">Loading fraud analysis and explanations...</div>;
  if (error) return <div className="banner-error">{error}</div>;
  if (!analytics) return null;

  return (
    <div>
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Global Feature Importance (Model / SHAP)</h3>
            <span className="badge badge-blue">Top Predictors</span>
          </div>
          {analytics.global_feature_importance?.length > 0 ? (
            <FeatureImportanceChart items={analytics.global_feature_importance} />
          ) : (
            <div className="empty-state">No global feature importance available.</div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Isolation Forest Anomaly Score Distribution</h3>
            <span className="badge badge-neutral">Unsupervised</span>
          </div>
          <AnomalyHistogramChart histogram={analytics.anomaly_histogram || []} />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Common Suspicious &amp; Context Indicators</h3>
          </div>
          {analytics.suspicious_patterns?.length === 0 ? (
            <div className="empty-state">No suspicious indicators triggered yet.</div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Behavioural / Context Indicator</th>
                    <th>Observed Count</th>
                  </tr>
                </thead>
                <tbody>
                  {analytics.suspicious_patterns.map((p) => (
                    <tr key={p.pattern}>
                      <td>{p.pattern}</td>
                      <td>
                        <span className="badge badge-blue">{p.count}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Decision Distribution</h3>
          </div>
          <RiskDistributionDoughnut distribution={analytics.risk_distribution} />
        </div>
      </div>

      <div className="card" style={{ marginBottom: 20 }}>
        <div className="card-header">
          <h3 className="card-title">Recent Behavioural Deviations &amp; Escalated Transactions</h3>
        </div>
        {analytics.recent_flagged_deviations?.length === 0 ? (
          <div className="empty-state">No flagged behavioural deviations recorded.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Transaction ID</th>
                  <th>Customer</th>
                  <th>Amount</th>
                  <th>Fraud Prob</th>
                  <th>Anomaly</th>
                  <th>Deviation</th>
                  <th>Stability</th>
                  <th>Uncertainty</th>
                  <th>Decision</th>
                </tr>
              </thead>
              <tbody>
                {analytics.recent_flagged_deviations.map((row) => (
                  <tr key={row.transaction_uid}>
                    <td>
                      <code>{row.transaction_uid}</code>
                    </td>
                    <td>{row.customer_id}</td>
                    <td>₹{Number(row.amount).toLocaleString("en-IN")}</td>
                    <td>{(row.fraud_probability * 100).toFixed(1)}%</td>
                    <td>{row.anomaly_score.toFixed(3)}</td>
                    <td>{row.behavioural_deviation_score.toFixed(3)}</td>
                    <td>
                      <StabilityDisplay
                        score={row.stability_score}
                        hasSufficientHistory={row.stability_score !== null}
                      />
                    </td>
                    <td>{row.uncertainty_score.toFixed(3)}</td>
                    <td>
                      <DecisionBadge decision={row.final_decision} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {experiments && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              Research Comparison (Chronological Held-Out Test Set: {experiments.test_size} tx)
            </h3>
            <span className="badge badge-blue">Experiments 1–4</span>
          </div>
          <div className="grid-2">
            <div>
              <ExperimentComparisonChart experiments={experiments.experiments || []} />
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Exp</th>
                    <th>Approach</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>PR-AUC</th>
                    <th>ROC-AUC</th>
                    <th>FPR</th>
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
                      <td>{e.experiment_name}</td>
                      <td>{e.precision}</td>
                      <td>{e.recall}</td>
                      <td>{e.f1_score}</td>
                      <td>{e.pr_auc}</td>
                      <td>{e.roc_auc}</td>
                      <td>{e.fpr}</td>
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
      )}
    </div>
  );
}
