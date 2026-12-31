import React, { useEffect, useState } from "react";
import { api } from "../services/api";
import {
  DecisionBadge,
  StabilityDisplay,
  VerificationBadge,
} from "../components/DecisionBadge";

export default function CustomerProfilePage() {
  const [customers, setCustomers] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [profileData, setProfileData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .getCustomers()
      .then((res) => {
        const list = res.customers || [];
        setCustomers(list);
        if (list.length > 0) {
          setSelectedId(list[0].customer_id);
        } else {
          setLoading(false);
        }
      })
      .catch((err) => {
        setError(err.message || "Failed to load customer list.");
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setLoading(true);
    setError("");
    api
      .getCustomerBehaviour(selectedId)
      .then((res) => setProfileData(res))
      .catch((err) => setError(err.message || "Failed to load customer behaviour."))
      .finally(() => setLoading(false));
  }, [selectedId]);

  const prof = profileData?.profile;
  const stab = prof?.stability_breakdown;

  return (
    <div>
      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap" }}>
          <div className="form-field" style={{ minWidth: 280 }}>
            <label>Select Monitored Customer</label>
            <select value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
              {customers.map((c) => (
                <option key={c.customer_id} value={c.customer_id}>
                  {c.customer_id} — {c.segment} ({c.trusted_tx_count} verified tx)
                </option>
              ))}
            </select>
          </div>
          {profileData && (
            <div style={{ display: "flex", gap: 18, flexWrap: "wrap", fontSize: "0.84rem" }}>
              <div>
                <div style={{ color: "var(--text-secondary)" }}>Home Location</div>
                <strong>{profileData.customer.home_location || "N/A"}</strong>
              </div>
              <div>
                <div style={{ color: "var(--text-secondary)" }}>Primary Device</div>
                <strong>{profileData.customer.primary_device_id || "N/A"}</strong>
              </div>
              <div>
                <div style={{ color: "var(--text-secondary)" }}>Trusted Profile Source</div>
                <strong>{prof?.last_updated_source || "N/A"}</strong>
              </div>
            </div>
          )}
        </div>
      </div>

      {error && <div className="banner-error">{error}</div>}
      {loading && <div className="loading-box">Loading customer behavioural profile...</div>}

      {!loading && profileData && prof && (
        <>
          <div className="kpi-grid">
            <div className="card kpi-card">
              <div className="kpi-label">Verified History Count</div>
              <div className="kpi-value">{prof.trusted_tx_count}</div>
              <div className="kpi-sub">
                {prof.has_sufficient_history ? "Sufficient baseline (>=5)" : "Insufficient / Sparse (<5)"}
              </div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">Long-Term Avg Spend</div>
              <div className="kpi-value">
                ₹{Number(prof.long_summary?.mean_amount || 0).toLocaleString("en-IN")}
              </div>
              <div className="kpi-sub">
                Median: ₹{Number(prof.medium_summary?.median_amount || 0).toLocaleString("en-IN")}
              </div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">Historical Frequency</div>
              <div className="kpi-value">
                {Number(prof.long_summary?.frequency_per_day || 0).toFixed(2)} / day
              </div>
              <div className="kpi-sub">
                Recent: {Number(prof.recent_summary?.frequency_per_day || 0).toFixed(2)} / day
              </div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">Behavioural Stability Score</div>
              <div style={{ marginTop: 6 }}>
                <StabilityDisplay
                  score={prof.stability_score}
                  hasSufficientHistory={prof.has_sufficient_history}
                />
              </div>
              <div className="kpi-sub" style={{ marginTop: 6 }}>
                Band: {stab?.stability_band || "N/A"}
              </div>
            </div>
          </div>

          <div className="grid-3">
            {[
              { title: "A. Recent Window (Last 5)", win: prof.recent_summary },
              { title: "B. Medium-Term Window (Last 25)", win: prof.medium_summary },
              { title: "C. Long-Term Baseline (Up to 120)", win: prof.long_summary },
            ].map((w) => (
              <div className="card" key={w.title}>
                <div className="card-header">
                  <h3 className="card-title">{w.title}</h3>
                  <span className="badge badge-blue">{w.win?.tx_count || 0} tx</span>
                </div>
                {!w.win || !w.win.tx_count ? (
                  <div className="empty-state">No verified transactions in this window.</div>
                ) : (
                  <div style={{ fontSize: "0.84rem", display: "grid", gap: 6 }}>
                    <div>
                      Mean Amount: <strong>₹{w.win.mean_amount}</strong>
                    </div>
                    <div>
                      Median Amount: <strong>₹{w.win.median_amount}</strong>
                    </div>
                    <div>
                      Std Dev / CV:{" "}
                      <strong>
                        ₹{w.win.std_amount} ({w.win.cv_amount})
                      </strong>
                    </div>
                    <div>
                      Frequency: <strong>{w.win.frequency_per_day} tx/day</strong>
                    </div>
                    <div>
                      Common Hours:{" "}
                      <strong>
                        {(w.win.common_hours || []).map((h) => `${h}:00`).join(", ") || "N/A"}
                      </strong>
                    </div>
                    <div>
                      Unique Receivers: <strong>{w.win.unique_receivers}</strong>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Detected Behavioural Changes &amp; Stability Breakdown</h3>
              </div>
              {stab?.component_instabilities && (
                <div style={{ display: "grid", gap: 10, marginBottom: 14 }}>
                  {Object.entries(stab.component_instabilities).map(([key, val]) => (
                    <div key={key}>
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          fontSize: "0.82rem",
                        }}
                      >
                        <span>{key.replace("_", " ").toUpperCase()}</span>
                        <strong>{(Number(val) * 100).toFixed(1)}% drift</strong>
                      </div>
                      <div className="meter-bar">
                        <div
                          className="meter-fill"
                          style={{
                            width: `${Math.min(100, Number(val) * 100)}%`,
                            background: Number(val) > 0.45 ? "#f59e0b" : "#3b82f6",
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
              <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>{stab?.interpretation}</p>
              <ul className="reason-list">
                {(prof.detected_changes || []).map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Recent Customer Transactions</h3>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>UID</th>
                      <th>Amount</th>
                      <th>Receiver</th>
                      <th>Decision</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(profileData.recent_transactions || []).slice(0, 10).map((tx) => (
                      <tr key={tx.transaction_uid}>
                        <td>
                          <code>{tx.transaction_uid}</code>
                        </td>
                        <td>₹{Number(tx.amount).toLocaleString("en-IN")}</td>
                        <td>{tx.receiver_id}</td>
                        <td>
                          {tx.prediction ? (
                            <DecisionBadge decision={tx.prediction.final_decision} />
                          ) : (
                            "-"
                          )}
                        </td>
                        <td>
                          <VerificationBadge status={tx.verification_status} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
