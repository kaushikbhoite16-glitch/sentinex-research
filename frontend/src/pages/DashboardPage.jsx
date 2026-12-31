import React, { useEffect, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, RefreshCw, Server, ShieldAlert } from "lucide-react";
import { api } from "../services/api";
import { DecisionBadge } from "../components/DecisionBadge";
import { InfoTooltip } from "../components/InfoTooltip";
import {
  RiskDistributionDoughnut,
  TransactionTrendChart,
} from "../charts/DashboardCharts";

export default function DashboardPage({ onNavigate, health }) {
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

  const dbDialect =
    health?.database?.dialect === "postgresql"
      ? "PostgreSQL"
      : health?.database?.dialect === "sqlite"
      ? "SQLite"
      : "PostgreSQL";

  return (
    <div>
      <div className="card-header" style={{ marginBottom: 16 }}>
        <div className="banner-info" style={{ margin: 0, flex: 1 }}>
          <strong>Simulated Research Environment:</strong> All counts and charts below come directly from{" "}
          <strong>{dbDialect} records</strong> evaluated by our calibrated ML + Behavioural Stability +
          Uncertainty Decision Engine. No real banking transfers are authorized.
        </div>
        <button type="button" className="btn" onClick={loadData}>
          <RefreshCw size={15} aria-hidden="true" />
          Refresh
        </button>
      </div>

      {/* Primary KPI Cards */}
      <div className="kpi-grid">
        <div className="card kpi-card">
          <div className="kpi-label">
            Total Transactions
            <InfoTooltip text="Total simulated and historical payment records stored in the active database." />
          </div>
          <div className="kpi-value">{summary.total_transactions}</div>
          <div className="kpi-sub">Evaluated across monitored accounts</div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-label">
            Low-Risk Transactions
            <InfoTooltip text="Green outcome: consistent with normal customer patterns and low prediction uncertainty." />
          </div>
          <div className="kpi-value" style={{ color: "var(--low-green-text)" }}>
            {summary.low_risk_count}
          </div>
          <div className="kpi-sub">Cleared automatically under normal baseline</div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-label">
            Verification Required
            <InfoTooltip text="Amber outcome: model uncertainty is elevated, customer history is new, or recent behaviour shifted." />
          </div>
          <div className="kpi-value" style={{ color: "var(--verify-amber-text)" }}>
            {summary.verification_required_count}
          </div>
          <div className="kpi-sub">Escalated for additional check instead of guessing</div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-label">
            High-Risk Transactions
            <InfoTooltip text="Red outcome: high calibrated fraud probability corroborated by anomaly or behavioural indicators." />
          </div>
          <div className="kpi-value" style={{ color: "var(--high-red-text)" }}>
            {summary.high_risk_count}
          </div>
          <div className="kpi-sub">{summary.fraud_detection_percentage}% of evaluated traffic</div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-label">
            Average Risk Score
            <InfoTooltip text="Composite 0-100 monitoring summary blending probability, anomaly score, deviation, and stability." />
          </div>
          <div className="kpi-value" style={{ color: "var(--accent-blue-text)" }}>
            {summary.average_risk_score} <span style={{ fontSize: "0.9rem" }}>/ 100</span>
          </div>
          <div className="kpi-sub">{summary.open_alerts_count} open investigation alerts</div>
        </div>
      </div>

      {/* Plain-Language Risk Category Guide + System Health */}
      <div className="grid-2" style={{ marginBottom: 20 }}>
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">How Three-Way Decisions Work</h2>
            <span className="badge badge-neutral">Plain-Language Guide</span>
          </div>
          <div style={{ display: "grid", gap: 10 }}>
            <div className="inset-card" style={{ borderLeft: "4px solid var(--low-green)" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, color: "var(--low-green-text)", fontSize: "0.86rem" }}>
                <CheckCircle2 size={15} aria-hidden="true" /> LOW RISK (Allow)
              </div>
              <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 2 }}>
                Transaction matches expected spending, timing, and receiver habits with high model confidence.
              </div>
            </div>
            <div className="inset-card" style={{ borderLeft: "4px solid var(--verify-amber)" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, color: "var(--verify-amber-text)", fontSize: "0.86rem" }}>
                <AlertTriangle size={15} aria-hidden="true" /> VERIFICATION REQUIRED (Step-Up Check)
              </div>
              <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 2 }}>
                Signals disagree, customer history is sparse (&lt;5 transactions), or legitimate behaviour recently shifted. Routed for confirmation rather than unfairly blocked.
              </div>
            </div>
            <div className="inset-card" style={{ borderLeft: "4px solid var(--high-red)" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, color: "var(--high-red-text)", fontSize: "0.86rem" }}>
                <ShieldAlert size={15} aria-hidden="true" /> HIGH RISK (Flag / Hold for Review)
              </div>
              <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 2 }}>
                Strong fraud indicators backed by anomaly or behavioural deviation with confident model agreement.
              </div>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <Server size={16} aria-hidden="true" /> System Health &amp; Runtime Status
            </h2>
            <span className={`badge ${health?.status === "ok" ? "badge-green" : "badge-amber"}`}>
              {health?.status === "ok" ? "Operational" : "Checking"}
            </span>
          </div>
          <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(2, 1fr)", marginBottom: 10 }}>
            <div className="inset-card">
              <div className="kpi-label">API Environment</div>
              <div style={{ fontWeight: 700, fontSize: "0.98rem" }}>{health?.environment || "production"}</div>
              <div className="kpi-sub">FastAPI + Uvicorn</div>
            </div>
            <div className="inset-card">
              <div className="kpi-label">Database Engine</div>
              <div style={{ fontWeight: 700, fontSize: "0.98rem" }}>{dbDialect}</div>
              <div className="kpi-sub">Status: {health?.database?.status || "connected"}</div>
            </div>
            <div className="inset-card">
              <div className="kpi-label">Active Model Bundle</div>
              <div style={{ fontWeight: 700, fontSize: "0.98rem" }}>
                {health?.active_model_version || "v1_0_initial"}
              </div>
              <div className="kpi-sub">Classifier: {health?.primary_classifier || "random_forest"}</div>
            </div>
            <div className="inset-card">
              <div className="kpi-label">Open Review Alerts</div>
              <div style={{ fontWeight: 700, fontSize: "0.98rem" }}>{summary.open_alerts_count}</div>
              <div className="kpi-sub">Awaiting analyst verification</div>
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate("simulator")}>
              <Activity size={14} aria-hidden="true" /> Simulate Transaction
            </button>
            <button type="button" className="btn" onClick={() => onNavigate("phase5")}>
              Open Research Validation
            </button>
          </div>
        </div>
      </div>

      {/* Fraud Risk Trends & Distribution */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Fraud Risk Trends Over Time</h2>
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
            <h2 className="card-title">Risk Decision Distribution</h2>
            <span className="badge badge-neutral">Three-Way Control</span>
          </div>
          <RiskDistributionDoughnut distribution={analytics.risk_distribution} />
        </div>
      </div>

      {/* Recent Alerts */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Recent Alerts &amp; Escalations</h2>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate("alerts")}>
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
                    <td style={{ maxWidth: 340, color: "var(--text-secondary)" }}>{a.summary_reason}</td>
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
