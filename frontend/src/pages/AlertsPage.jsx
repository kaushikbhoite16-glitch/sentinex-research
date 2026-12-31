import React, { useEffect, useState } from "react";
import { Check, HelpCircle, XOctagon } from "lucide-react";
import { api } from "../services/api";
import {
  DecisionBadge,
  StabilityDisplay,
  VerificationBadge,
} from "../components/DecisionBadge";

export default function AlertsPage({ authUser, onRequestLogin }) {
  const [alerts, setAlerts] = useState([]);
  const [auditLogs, setAuditLogs] = useState([]);
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [notesByTx, setNotesByTx] = useState({});
  const [busyUid, setBusyUid] = useState("");
  const [banner, setBanner] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const loadAlerts = async () => {
    setLoading(true);
    setError("");
    try {
      const alertRes = await api.getAlerts(statusFilter);
      setAlerts(alertRes.items || []);
      if (authUser) {
        const logRes = await api.getAuditLogs(25);
        setAuditLogs(logRes.items || []);
      } else {
        setAuditLogs([]);
      }
    } catch (err) {
      setError(err.message || "Failed to load alerts.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAlerts();
  }, [statusFilter, authUser]);

  const handleFeedback = async (txUid, outcome) => {
    if (!authUser) {
      if (onRequestLogin) onRequestLogin();
      setError("Please sign in as an Analyst or Admin to record verification outcomes.");
      return;
    }
    setBusyUid(txUid);
    setBanner("");
    setError("");
    try {
      const res = await api.submitFeedback({
        transaction_uid: txUid,
        outcome,
        notes: notesByTx[txUid] || `Reviewed via Alerts console (${outcome})`,
      });
      setBanner(
        `${res.transaction_uid} marked ${res.outcome}. Trusted profile updated: ${
          res.profile_updated ? "Yes" : "No"
        } | Eligible for future controlled training: ${res.eligible_for_training ? "Yes" : "No"}.`
      );
      await loadAlerts();
    } catch (err) {
      setError(err.message || "Failed to record verification outcome.");
    } finally {
      setBusyUid("");
    }
  };

  return (
    <div>
      <div className="banner-info" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <span>
          Controlled Profile Update Policy: Only <strong>VERIFIED_LEGITIMATE</strong> transactions update
          a customer&apos;s trusted behavioural baseline. <strong>CONFIRMED_FRAUD</strong> and{" "}
          <strong>UNRESOLVED</strong> transactions never pollute trusted profiles.
        </span>
        {!authUser && onRequestLogin && (
          <button className="btn btn-primary" onClick={onRequestLogin}>
            Sign In to Verify Alerts
          </button>
        )}
      </div>

      {banner && <div className="banner-info">{banner}</div>}
      {error && <div className="banner-error">{error}</div>}

      <div className="card" style={{ marginBottom: 20 }}>
        <div className="card-header">
          <h3 className="card-title">Investigation Queue ({alerts.length})</h3>
          <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="ALL">All Alert Statuses</option>
            <option value="OPEN">Open</option>
            <option value="UNRESOLVED">Unresolved</option>
            <option value="RESOLVED">Resolved</option>
          </select>
        </div>

        {loading ? (
          <div className="loading-box">Loading alerts...</div>
        ) : alerts.length === 0 ? (
          <div className="empty-state">No alerts match the selected filter.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Transaction</th>
                  <th>Customer / Receiver</th>
                  <th>Amount</th>
                  <th>Decision &amp; Signals</th>
                  <th>Verification</th>
                  <th>Analyst Note &amp; Actions</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((a) => (
                  <tr key={a.alert_id}>
                    <td>
                      <div>
                        <code>{a.transaction_uid}</code>
                      </div>
                      <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>
                        {new Date(a.timestamp).toLocaleString()}
                      </div>
                    </td>
                    <td>
                      <div>{a.customer_id}</div>
                      <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)" }}>
                        → {a.receiver_id}
                      </div>
                    </td>
                    <td>₹{Number(a.amount).toLocaleString("en-IN")}</td>
                    <td>
                      <DecisionBadge decision={a.decision_type} />
                      <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 6 }}>
                        Prob: {(a.fraud_probability * 100).toFixed(1)}% | Anom:{" "}
                        {a.anomaly_score.toFixed(2)} | Unc: {a.uncertainty_score.toFixed(2)}
                      </div>
                      <div style={{ marginTop: 4 }}>
                        <StabilityDisplay
                          score={a.behavioural_stability_score}
                          hasSufficientHistory={a.behavioural_stability_score !== null}
                        />
                      </div>
                    </td>
                    <td>
                      <VerificationBadge status={a.verification_status} />
                      <div style={{ fontSize: "0.74rem", color: "var(--text-secondary)", marginTop: 4 }}>
                        Alert: {a.status}
                      </div>
                    </td>
                    <td style={{ minWidth: 290 }}>
                      <input
                        style={{ width: "100%", marginBottom: 8, padding: "6px 9px", fontSize: "0.78rem" }}
                        placeholder="Optional review note..."
                        value={notesByTx[a.transaction_uid] || ""}
                        onChange={(e) =>
                          setNotesByTx({ ...notesByTx, [a.transaction_uid]: e.target.value })
                        }
                      />
                      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                        <button
                          className="btn btn-green"
                          disabled={busyUid === a.transaction_uid}
                          onClick={() => handleFeedback(a.transaction_uid, "VERIFIED_LEGITIMATE")}
                        >
                          <Check size={14} /> Legitimate
                        </button>
                        <button
                          className="btn btn-red"
                          disabled={busyUid === a.transaction_uid}
                          onClick={() => handleFeedback(a.transaction_uid, "CONFIRMED_FRAUD")}
                        >
                          <XOctagon size={14} /> Fraud
                        </button>
                        <button
                          className="btn btn-amber"
                          disabled={busyUid === a.transaction_uid}
                          onClick={() => handleFeedback(a.transaction_uid, "UNRESOLVED")}
                        >
                          <HelpCircle size={14} /> Unresolved
                        </button>
                      </div>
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
          <h3 className="card-title">Reproducibility Audit Log</h3>
          <span className="badge badge-neutral">Recent 25 Events</span>
        </div>
        {auditLogs.length === 0 ? (
          <div className="empty-state">No audit log events recorded yet.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Event</th>
                  <th>Entity</th>
                  <th>Actor</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.map((log) => (
                  <tr key={log.id}>
                    <td style={{ whiteSpace: "nowrap" }}>
                      {new Date(log.created_at).toLocaleString()}
                    </td>
                    <td>
                      <span className="badge badge-blue">{log.event_type}</span>
                    </td>
                    <td>
                      <code>{log.entity_id}</code>
                    </td>
                    <td>{log.actor}</td>
                    <td style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                      <code>{JSON.stringify(log.details)}</code>
                    </td>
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
