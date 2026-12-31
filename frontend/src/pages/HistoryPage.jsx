import React, { useEffect, useState } from "react";
import { Search } from "lucide-react";
import { api } from "../services/api";
import {
  DecisionBadge,
  StabilityDisplay,
  VerificationBadge,
} from "../components/DecisionBadge";

export default function HistoryPage() {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [decisionFilter, setDecisionFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadHistory = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.getTransactions({
        search,
        decision: decisionFilter,
        verification_status: statusFilter,
        limit: 120,
      });
      setItems(res.items || []);
      setTotal(res.total || 0);
    } catch (err) {
      setError(err.message || "Failed to load transaction history.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, [decisionFilter, statusFilter]);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    loadHistory();
  };

  return (
    <div>
      <div className="card" style={{ marginBottom: 18 }}>
        <form
          onSubmit={handleSearchSubmit}
          style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}
        >
          <div style={{ flex: "1 1 240px", position: "relative" }}>
            <input
              style={{ width: "100%" }}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search Transaction ID, Customer ID, Receiver, or Location..."
            />
          </div>
          <select value={decisionFilter} onChange={(e) => setDecisionFilter(e.target.value)}>
            <option value="ALL">All Decisions</option>
            <option value="LOW RISK">LOW RISK</option>
            <option value="VERIFICATION REQUIRED">VERIFICATION REQUIRED</option>
            <option value="HIGH RISK">HIGH RISK</option>
          </select>
          <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="ALL">All Verification Statuses</option>
            <option value="PENDING">Pending Review</option>
            <option value="VERIFIED_LEGITIMATE">Verified Legitimate</option>
            <option value="CONFIRMED_FRAUD">Confirmed Fraud</option>
            <option value="UNRESOLVED">Unresolved</option>
          </select>
          <button type="submit" className="btn btn-primary">
            <Search size={15} />
            Search
          </button>
        </form>
      </div>

      {error && <div className="banner-error">{error}</div>}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Transaction History ({total} matching)</h3>
          <span className="badge badge-neutral">Click any row for full explanation</span>
        </div>

        {loading ? (
          <div className="loading-box">Loading transactions...</div>
        ) : items.length === 0 ? (
          <div className="empty-state">No transactions matched your search or filter criteria.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Transaction ID</th>
                  <th>Customer ID</th>
                  <th>Amount</th>
                  <th>Date &amp; Time</th>
                  <th>Fraud Prob</th>
                  <th>Stability Score</th>
                  <th>Uncertainty</th>
                  <th>Final Decision</th>
                  <th>Verification Status</th>
                </tr>
              </thead>
              <tbody>
                {items.map((tx) => {
                  const p = tx.prediction;
                  return (
                    <tr
                      key={tx.transaction_uid}
                      style={{ cursor: "pointer" }}
                      onClick={() => setSelected(tx)}
                    >
                      <td>
                        <code>{tx.transaction_uid}</code>
                      </td>
                      <td>{tx.customer_id}</td>
                      <td>
                        ₹{Number(tx.amount).toLocaleString("en-IN", { minimumFractionDigits: 2 })}
                      </td>
                      <td>{new Date(tx.timestamp).toLocaleString()}</td>
                      <td>{p ? `${(p.fraud_probability * 100).toFixed(1)}%` : "-"}</td>
                      <td>
                        {p ? (
                          <StabilityDisplay
                            score={p.behavioural_stability_score}
                            hasSufficientHistory={p.has_sufficient_history}
                          />
                        ) : (
                          "-"
                        )}
                      </td>
                      <td>
                        {p ? `${p.uncertainty_score.toFixed(2)} (${p.uncertainty_level})` : "-"}
                      </td>
                      <td>{p ? <DecisionBadge decision={p.final_decision} /> : "-"}</td>
                      <td>
                        <VerificationBadge status={tx.verification_status} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selected && selected.prediction && (
        <div className="card" style={{ marginTop: 18 }}>
          <div className="card-header">
            <h3 className="card-title">
              Inspection: <code>{selected.transaction_uid}</code> ({selected.customer_id} →{" "}
              {selected.receiver_id})
            </h3>
            <button className="btn" onClick={() => setSelected(null)}>
              Close
            </button>
          </div>
          <div className="grid-2" style={{ marginBottom: 0 }}>
            <div>
              <strong style={{ fontSize: "0.85rem" }}>Decision Reasons</strong>
              <ul className="reason-list">
                {selected.prediction.decision_reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
              <strong style={{ fontSize: "0.85rem", display: "block", marginTop: 12 }}>
                Uncertainty Factors
              </strong>
              <ul className="reason-list">
                {selected.prediction.uncertainty_reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>
            <div>
              <strong style={{ fontSize: "0.85rem" }}>
                Model Breakdown &amp; Feature Attribution
              </strong>
              <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)", margin: "6px 0 10px" }}>
                Anomaly: {selected.prediction.anomaly_score} | Deviation:{" "}
                {selected.prediction.behavioural_deviation_score} | Latency:{" "}
                {selected.prediction.latency_ms} ms
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Value</th>
                      <th>Contribution</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(selected.prediction.feature_explanations || []).slice(0, 5).map((f) => (
                      <tr key={f.feature}>
                        <td>{f.label}</td>
                        <td>{f.value}</td>
                        <td style={{ color: f.contribution > 0 ? "var(--high-red-text)" : "var(--low-green-text)" }}>
                          {f.contribution > 0 ? "+" : ""}
                          {f.contribution}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
