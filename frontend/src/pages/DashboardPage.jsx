import React, { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { api } from "../services/api";
import { DecisionBadge } from "../components/DecisionBadge";
import {
  RiskDistributionDoughnut,
  TransactionTrendChart,
} from "../charts/DashboardCharts";

export default function DashboardPage({ onNavigate }) {
  const [summary, setSummary] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadData = async () => {
    setLoading(true);
    setError("");
    try {
      const [sumData, anaData] = await Promise.all([
        api.getDashboardSummary(),
        api.getDashboardAnalytics(),
      ]);
      setSummary(sumData);
      setAnalytics(anaData);
    } catch (err) {
      setError(err.message || "Failed to load dashboard metrics.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  if (loading) return <div className="loading-box">Loading real-time dashboard metrics...</div>;
  if (error) return <div className="banner-error">{error}</div>;
  if (!summary || !analytics) return null;

  return (
    <div>
      <div className="card-header" style={{ marginBottom: 16 }}>
        <div className="banner-info" style={{ margin: 0, flex: 1 }}>
          Research Simulation Environment: All metrics below come from SQLite records evaluated by the
          calibrated ML + Behavioural Stability + Uncertainty Decision Engine.
        </div>
        <button className="btn" onClick={loadData}>
          <RefreshCw size={15} />
          Refresh
        </button>
      </div>

      <div className="kpi-grid">
        <div className="card kpi-card">
          <div className="kpi-label">Total Transactions</div>
          <div className="kpi-value">{summary.total_transactions}</div>
          <div className="kpi-sub">Processed across monitored accounts</div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">High Risk Flagged</div>
          <div className="kpi-value" style={{ color: "#f87171" }}>
            {summary.high_risk_count}
          </div>
          <div className="kpi-sub">
            {summary.fraud_detection_percentage}% of evaluated traffic
          </div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">Low Risk Cleared</div>
          <div className="kpi-value" style={{ color: "#34d399" }}>
            {summary.low_risk_count}
          </div>
          <div className="kpi-sub">Consistent with customer baseline</div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">Verification Required</div>
          <div className="kpi-value" style={{ color: "#fbbf24" }}>
            {summary.verification_required_count}
          </div>
          <div className="kpi-sub">Uncertain, new history, or shifted behaviour</div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">Average Risk Score</div>
          <div className="kpi-value" style={{ color: "#93c5fd" }}>
            {summary.average_risk_score} <span style={{ fontSize: "0.9rem" }}>/ 100</span>
          </div>
          <div className="kpi-sub">{summary.open_alerts_count} open investigation alerts</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Transaction Decision Trends</h3>
            <span className="badge badge-blue">Chronological</span>
          </div>
          {analytics.trends.length > 0 ? (
            <TransactionTrendChart trends={analytics.trends} />
          ) : (
            <div className="empty-state">No trend data available yet.</div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Risk Decision Distribution</h3>
            <span className="badge badge-neutral">3-Way Control</span>
          </div>
          <RiskDistributionDoughnut distribution={analytics.risk_distribution} />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Recent Alerts &amp; Escalations</h3>
          <button className="btn btn-primary" onClick={() => onNavigate("alerts")}>
            Review All Alerts
          </button>
        </div>
        {summary.recent_alerts.length === 0 ? (
          <div className="empty-state">No recent alerts found.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Transaction ID</th>
                  <th>Customer</th>
                  <th>Amount</th>
                  <th>Fraud Prob</th>
                  <th>Uncertainty</th>
                  <th>Decision</th>
                  <th>Status</th>
                  <th>Primary Reason</th>
                </tr>
              </thead>
              <tbody>
                {summary.recent_alerts.map((a) => (
                  <tr key={a.alert_id}>
                    <td>
                      <code>{a.transaction_uid}</code>
                    </td>
                    <td>{a.customer_id}</td>
                    <td>₹{Number(a.amount).toLocaleString("en-IN", { minimumFractionDigits: 2 })}</td>
                    <td>{(a.fraud_probability * 100).toFixed(1)}%</td>
                    <td>{a.uncertainty_score.toFixed(2)}</td>
                    <td>
                      <DecisionBadge decision={a.decision_type} />
                    </td>
                    <td>
                      <span className="badge badge-neutral">{a.status}</span>
                    </td>
                    <td style={{ maxWidth: 340, color: "#cbd5e1" }}>{a.summary_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
