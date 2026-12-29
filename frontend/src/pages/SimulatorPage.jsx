import React, { useEffect, useState } from "react";
import { Play, Sparkles } from "lucide-react";
import { api } from "../services/api";
import { DecisionBadge, StabilityDisplay } from "../components/DecisionBadge";

function toLocalInputValue(dateObj) {
  const pad = (n) => String(n).padStart(2, "0");
  return `${dateObj.getFullYear()}-${pad(dateObj.getMonth() + 1)}-${pad(
    dateObj.getDate()
  )}T${pad(dateObj.getHours())}:${pad(dateObj.getMinutes())}`;
}

export default function SimulatorPage() {
  const [customers, setCustomers] = useState([]);
  const [form, setForm] = useState({
    customer_id: "CUST_001",
    receiver_id: "RCV_001_1",
    amount: "950",
    transaction_type: "P2P",
    timestamp: toLocalInputValue(new Date()),
    device_id: "IOS-IPHONE-14",
    location: "Mumbai",
  });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [modeNote, setModeNote] = useState("");

  useEffect(() => {
    api
      .getCustomers()
      .then((res) => {
        setCustomers(res.customers || []);
      })
      .catch(() => {});
  }, []);

  const applySample = (preset) => {
    const now = new Date();
    const cid = form.customer_id || "CUST_001";
    const custMeta = customers.find((c) => c.customer_id === cid);
    const knownDevice = custMeta?.primary_device_id || "IOS-IPHONE-14";
    const knownLocation = custMeta?.home_location || "Mumbai";
    const numSuffix = cid.includes("_") ? cid.split("_")[1] : "001";

    if (preset === "normal") {
      const dt = new Date(now);
      dt.setHours(13, 15, 0, 0);
      setForm({
        customer_id: cid,
        receiver_id: `RCV_${numSuffix}_1`,
        amount: "850",
        transaction_type: "MERCHANT_QR",
        timestamp: toLocalInputValue(dt),
        device_id: knownDevice,
        location: knownLocation,
      });
    } else if (preset === "high_value") {
      const dt = new Date(now);
      dt.setHours(16, 20, 0, 0);
      setForm({
        customer_id: cid,
        receiver_id: `RCV_${numSuffix}_2`,
        amount: "24500",
        transaction_type: "BANK_TRANSFER",
        timestamp: toLocalInputValue(dt),
        device_id: knownDevice,
        location: knownLocation,
      });
    } else if (preset === "new_receiver") {
      const dt = new Date(now);
      dt.setHours(18, 40, 0, 0);
      setForm({
        customer_id: cid,
        receiver_id: "MERCH_LEGIT_NEW_991",
        amount: "2200",
        transaction_type: "P2P",
        timestamp: toLocalInputValue(dt),
        device_id: knownDevice,
        location: knownLocation,
      });
    } else if (preset === "unusual_time") {
      const dt = new Date(now);
      dt.setHours(2, 35, 0, 0);
      setForm({
        customer_id: cid,
        receiver_id: `RCV_${numSuffix}_1`,
        amount: "1800",
        transaction_type: "P2P",
        timestamp: toLocalInputValue(dt),
        device_id: knownDevice,
        location: knownLocation,
      });
    } else if (preset === "suspicious") {
      const dt = new Date(now);
      dt.setHours(3, 12, 0, 0);
      setForm({
        customer_id: cid,
        receiver_id: "MULE_904",
        amount: "42000",
        transaction_type: "BANK_TRANSFER",
        timestamp: toLocalInputValue(dt),
        device_id: "WEB-CHROME-UNKNOWN",
        location: "Delhi",
      });
    }
  };

  const handleEvaluate = async (persist) => {
    setError("");
    const parsedAmount = Number(form.amount);
    if (!form.customer_id.trim() || !form.receiver_id.trim()) {
      setError("Customer ID and Receiver ID are required.");
      return;
    }
    if (!Number.isFinite(parsedAmount) || parsedAmount <= 0) {
      setError("Transaction amount must be a positive number.");
      return;
    }
    const isoTs = new Date(form.timestamp);
    if (Number.isNaN(isoTs.getTime())) {
      setError("Please enter a valid transaction timestamp.");
      return;
    }

    setSubmitting(true);
    try {
      const payload = {
        customer_id: form.customer_id.trim(),
        receiver_id: form.receiver_id.trim(),
        amount: parsedAmount,
        transaction_type: form.transaction_type,
        timestamp: isoTs.toISOString(),
        device_id: form.device_id.trim() || null,
        location: form.location.trim() || null,
      };
      const res = persist
        ? await api.submitTransaction(payload)
        : await api.predictDryRun(payload);
      setResult(res);
      setModeNote(
        persist
          ? `Transaction ${res.transaction_uid} persisted as PENDING review (does not mutate trusted profile until verified).`
          : "Dry-run preview completed (database not modified)."
      );
    } catch (err) {
      setError(err.message || "Failed to evaluate transaction.");
    } finally {
      setSubmitting(false);
    }
  };

  const pred = result?.prediction;

  return (
    <div className="grid-2" style={{ alignItems: "start" }}>
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Live Transaction Simulator</h3>
          <span className="badge badge-blue">Simulation Only</span>
        </div>

        <p style={{ fontSize: "0.82rem", color: "#94a3b8", marginTop: 0 }}>
          Quick sample presets represent simulation scenarios for research testing, not claims that any
          single attribute independently proves fraud.
        </p>

        <div className="preset-row">
          <button type="button" className="btn" onClick={() => applySample("normal")}>
            <Sparkles size={14} /> Normal Transaction
          </button>
          <button type="button" className="btn" onClick={() => applySample("high_value")}>
            Unusual High-Value
          </button>
          <button type="button" className="btn" onClick={() => applySample("new_receiver")}>
            New Receiver
          </button>
          <button type="button" className="btn" onClick={() => applySample("unusual_time")}>
            Unusual Timing
          </button>
          <button type="button" className="btn btn-red" onClick={() => applySample("suspicious")}>
            Potential Suspicious Pattern
          </button>
        </div>

        {error && <div className="banner-error">{error}</div>}

        <div className="form-grid">
          <div className="form-field">
            <label>Customer ID (select existing or type a new unseen ID)</label>
            <input
              list="customer-id-list"
              value={form.customer_id}
              onChange={(e) => setForm({ ...form, customer_id: e.target.value })}
              placeholder="e.g. CUST_001 or NEW_CUST_99"
            />
            <datalist id="customer-id-list">
              {customers.map((c) => (
                <option key={c.customer_id} value={c.customer_id}>
                  {c.customer_id} ({c.trusted_tx_count} trusted tx)
                </option>
              ))}
            </datalist>
          </div>

          <div className="form-field">
            <label>Receiver ID</label>
            <input
              value={form.receiver_id}
              onChange={(e) => setForm({ ...form, receiver_id: e.target.value })}
              placeholder="e.g. RCV_001_1"
            />
          </div>

          <div className="form-field">
            <label>Transaction Amount (INR)</label>
            <input
              type="number"
              min="1"
              step="0.01"
              value={form.amount}
              onChange={(e) => setForm({ ...form, amount: e.target.value })}
            />
          </div>

          <div className="form-field">
            <label>Transaction Type</label>
            <select
              value={form.transaction_type}
              onChange={(e) => setForm({ ...form, transaction_type: e.target.value })}
            >
              <option value="P2P">P2P</option>
              <option value="MERCHANT_QR">MERCHANT_QR</option>
              <option value="BILL_PAY">BILL_PAY</option>
              <option value="BANK_TRANSFER">BANK_TRANSFER</option>
            </select>
          </div>

          <div className="form-field">
            <label>Timestamp</label>
            <input
              type="datetime-local"
              value={form.timestamp}
              onChange={(e) => setForm({ ...form, timestamp: e.target.value })}
            />
          </div>

          <div className="form-field">
            <label>Device ID (optional)</label>
            <input
              value={form.device_id}
              onChange={(e) => setForm({ ...form, device_id: e.target.value })}
              placeholder="e.g. IOS-IPHONE-14"
            />
          </div>

          <div className="form-field" style={{ gridColumn: "1 / -1" }}>
            <label>Location (optional)</label>
            <input
              value={form.location}
              onChange={(e) => setForm({ ...form, location: e.target.value })}
              placeholder="e.g. Mumbai"
            />
          </div>
        </div>

        <div style={{ display: "flex", gap: 10, marginTop: 18, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={submitting}
            onClick={() => handleEvaluate(true)}
          >
            <Play size={15} />
            {submitting ? "Evaluating..." : "Submit & Record Transaction"}
          </button>
          <button
            type="button"
            className="btn"
            disabled={submitting}
            onClick={() => handleEvaluate(false)}
          >
            Dry-Run Preview
          </button>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Context-Aware Evaluation Output</h3>
          {pred && <DecisionBadge decision={pred.final_decision} />}
        </div>

        {!pred ? (
          <div className="empty-state">
            Submit or dry-run a transaction on the left to inspect calibrated fraud probability,
            anomaly score, behavioural stability, prediction uncertainty, and rule-based decision
            explanations.
          </div>
        ) : (
          <div>
            {modeNote && <div className="banner-info">{modeNote}</div>}

            <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(2, 1fr)", marginBottom: 14 }}>
              <div className="card" style={{ padding: 12, background: "#0f172a" }}>
                <div className="kpi-label">Calibrated Fraud Prob</div>
                <div className="kpi-value" style={{ fontSize: "1.35rem" }}>
                  {(pred.fraud_probability * 100).toFixed(1)}%
                </div>
                <div className="kpi-sub">Statistical estimate (not certainty)</div>
              </div>

              <div className="card" style={{ padding: 12, background: "#0f172a" }}>
                <div className="kpi-label">Prediction Confidence</div>
                <div className="kpi-value" style={{ fontSize: "1.35rem", color: "#93c5fd" }}>
                  {(pred.confidence_score * 100).toFixed(1)}%
                </div>
                <div className="kpi-sub">
                  Uncertainty: {pred.uncertainty_level} ({pred.uncertainty_score.toFixed(2)})
                </div>
              </div>

              <div className="card" style={{ padding: 12, background: "#0f172a" }}>
                <div className="kpi-label">Isolation Forest Anomaly</div>
                <div className="kpi-value" style={{ fontSize: "1.35rem" }}>
                  {pred.anomaly_score.toFixed(3)}
                </div>
                <div className="kpi-sub">Normalized [0 = normal, 1 = anomalous]</div>
              </div>

              <div className="card" style={{ padding: 12, background: "#0f172a" }}>
                <div className="kpi-label">Behavioural Stability</div>
                <div style={{ marginTop: 6 }}>
                  <StabilityDisplay
                    score={pred.behavioural_stability_score}
                    hasSufficientHistory={pred.has_sufficient_history}
                  />
                </div>
                <div className="kpi-sub" style={{ marginTop: 6 }}>
                  Verified history: {pred.history_count} tx
                </div>
              </div>
            </div>

            <div style={{ marginBottom: 14 }}>
              <strong style={{ fontSize: "0.85rem" }}>Decision Explanation</strong>
              <ul className="reason-list">
                {pred.decision_reasons.map((r, idx) => (
                  <li key={idx}>{r}</li>
                ))}
              </ul>
            </div>

            <div style={{ marginBottom: 14 }}>
              <strong style={{ fontSize: "0.85rem" }}>Uncertainty &amp; Model Agreement</strong>
              <div style={{ fontSize: "0.8rem", color: "#94a3b8", marginTop: 4 }}>
                Model agreement:{" "}
                {pred.model_agreement !== null ? `${(pred.model_agreement * 100).toFixed(1)}%` : "N/A"}{" "}
                | Breakdown:{" "}
                {Object.entries(pred.model_breakdown || {})
                  .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`)
                  .join(" • ")}
              </div>
              <ul className="reason-list">
                {pred.uncertainty_reasons.map((r, idx) => (
                  <li key={idx}>{r}</li>
                ))}
              </ul>
            </div>

            <div>
              <strong style={{ fontSize: "0.85rem" }}>Top Feature Contributions</strong>
              <div className="table-wrap" style={{ marginTop: 8 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Value</th>
                      <th>Impact</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(pred.feature_explanations || []).slice(0, 6).map((f) => (
                      <tr key={f.feature}>
                        <td>{f.label}</td>
                        <td>{f.value}</td>
                        <td
                          style={{
                            color: f.contribution > 0 ? "#f87171" : "#34d399",
                            fontWeight: 600,
                          }}
                        >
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
        )}
      </div>
    </div>
  );
}
