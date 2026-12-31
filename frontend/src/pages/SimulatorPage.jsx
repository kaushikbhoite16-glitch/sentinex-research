import React, { useEffect, useState } from "react";
import { CheckCircle2, Play, ShieldAlert, Sparkles } from "lucide-react";
import { api } from "../services/api";
import { DecisionBadge, StabilityDisplay, VerificationBadge } from "../components/DecisionBadge";
import { CollapsibleSection, InfoTooltip } from "../components/InfoTooltip";

function toLocalInputValue(dateObj) {
  const pad = (n) => String(n).padStart(2, "0");
  return `${dateObj.getFullYear()}-${pad(dateObj.getMonth() + 1)}-${pad(
    dateObj.getDate()
  )}T${pad(dateObj.getHours())}:${pad(dateObj.getMinutes())}`;
}

function getRecommendedAction(decision) {
  if (decision === "LOW RISK") {
    return {
      title: "Recommended Next Action: Allow Simulated Transfer Automatically",
      detail:
        "Signals align with the customer's baseline and model confidence is strong. No friction is needed.",
      cls: "inset-card",
      border: "var(--low-green)",
    };
  }
  if (decision === "HIGH RISK") {
    return {
      title: "Recommended Next Action: Hold Transfer & Flag for Fraud Review",
      detail:
        "Strong suspicious risk corroborated by anomaly or behavioural deviation. Requires analyst confirmation before updating customer status.",
      cls: "inset-card",
      border: "var(--high-red)",
    };
  }
  return {
    title: "Recommended Next Action: Request Step-Up Verification (OTP / Customer Confirmation)",
    detail:
      "The system detected uncertainty, sparse history, or a behavioural shift. A simulated verification decision pauses automatic approval until confirmed as legitimate or fraudulent.",
    cls: "inset-card",
    border: "var(--verify-amber)",
  };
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
  const [isDryRun, setIsDryRun] = useState(false);

  useEffect(() => {
    api
      .getCustomers()
      .then((res) => setCustomers(res.customers || []))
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
      setIsDryRun(!persist);
    } catch (err) {
      setError(err.message || "Failed to evaluate transaction.");
    } finally {
      setSubmitting(false);
    }
  };

  const pred = result?.prediction;
  const actionAdvice = pred ? getRecommendedAction(pred.final_decision) : null;

  return (
    <div className="grid-2" style={{ alignItems: "start" }}>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Live Transaction Simulator</h2>
          <span className="badge badge-blue">Simulation Only</span>
        </div>

        <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)", marginTop: 0 }}>
          Test how Sentinex evaluates digital payments. Preset buttons simulate realistic scenarios and do
          not claim any single feature proves fraud on its own.
        </p>

        <div className="preset-row" role="group" aria-label="Sample Transaction Presets">
          <button type="button" className="btn" onClick={() => applySample("normal")}>
            <Sparkles size={14} aria-hidden="true" /> Normal Transaction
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
            <label htmlFor="sim-cust">Customer ID (select existing or type unseen ID)</label>
            <input
              id="sim-cust"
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
            <label htmlFor="sim-recv">Receiver ID</label>
            <input
              id="sim-recv"
              value={form.receiver_id}
              onChange={(e) => setForm({ ...form, receiver_id: e.target.value })}
              placeholder="e.g. RCV_001_1"
            />
          </div>

          <div className="form-field">
            <label htmlFor="sim-amt">Transaction Amount (INR)</label>
            <input
              id="sim-amt"
              type="number"
              min="1"
              step="0.01"
              value={form.amount}
              onChange={(e) => setForm({ ...form, amount: e.target.value })}
            />
          </div>

          <div className="form-field">
            <label htmlFor="sim-type">Transaction Type</label>
            <select
              id="sim-type"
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
            <label htmlFor="sim-ts">Timestamp</label>
            <input
              id="sim-ts"
              type="datetime-local"
              value={form.timestamp}
              onChange={(e) => setForm({ ...form, timestamp: e.target.value })}
            />
          </div>

          <div className="form-field">
            <label htmlFor="sim-dev">Device ID (optional)</label>
            <input
              id="sim-dev"
              value={form.device_id}
              onChange={(e) => setForm({ ...form, device_id: e.target.value })}
              placeholder="e.g. IOS-IPHONE-14"
            />
          </div>

          <div className="form-field" style={{ gridColumn: "1 / -1" }}>
            <label htmlFor="sim-loc">Location (optional)</label>
            <input
              id="sim-loc"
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
            <Play size={15} aria-hidden="true" />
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
          <h2 className="card-title">Decision Result Summary</h2>
          {pred && <DecisionBadge decision={pred.final_decision} />}
        </div>

        {!pred ? (
          <div className="empty-state">
            Submit or dry-run a transaction on the left to inspect its plain-language decision, risk
            score, behavioural stability, prediction uncertainty, and recommended next action.
          </div>
        ) : (
          <div style={{ display: "grid", gap: 14 }}>
            {/* Simulation vs Completed Human Verification clarity */}
            <div className="banner-info" style={{ marginBottom: 0 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span>
                  {isDryRun ? (
                    <>
                      <strong>Dry-Run Simulation Preview:</strong> Not saved to PostgreSQL.
                    </>
                  ) : (
                    <>
                      <strong>Simulated Policy Decision Recorded</strong> (<code>{result.transaction_uid}</code>) — Human verification status:
                    </>
                  )}
                </span>
                {!isDryRun && <VerificationBadge status={result.verification_status} />}
              </div>
              {!isDryRun && (
                <div style={{ fontSize: "0.76rem", marginTop: 4, opacity: 0.9 }}>
                  A simulated system decision (e.g., VERIFICATION REQUIRED) is not a completed verification.
                  Only an analyst review in Alerts &amp; Verification marks an outcome as verified legitimate or confirmed fraud.
                </div>
              )}
            </div>

            {/* Recommended Next Action */}
            {actionAdvice && (
              <div className={actionAdvice.cls} style={{ borderLeft: `4px solid ${actionAdvice.border}` }}>
                <div style={{ fontWeight: 600, fontSize: "0.88rem", display: "flex", alignItems: "center", gap: 6 }}>
                  {pred.final_decision === "HIGH RISK" ? (
                    <ShieldAlert size={15} aria-hidden="true" />
                  ) : (
                    <CheckCircle2 size={15} aria-hidden="true" />
                  )}
                  {actionAdvice.title}
                </div>
                <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)", marginTop: 4 }}>
                  {actionAdvice.detail}
                </div>
              </div>
            )}

            {/* Plain-Language Metrics Grid */}
            <div className="kpi-grid" style={{ gridTemplateColumns: "repeat(2, 1fr)", marginBottom: 0 }}>
              <div className="inset-card">
                <div className="kpi-label">
                  Fraud Probability
                  <InfoTooltip text="Calibrated statistical estimate (0-100%) from historical training data. Not a certainty." />
                </div>
                <div className="kpi-value" style={{ fontSize: "1.32rem" }}>
                  {(pred.fraud_probability * 100).toFixed(1)}%
                </div>
                <div className="kpi-sub">Statistical likelihood estimate</div>
              </div>

              <div className="inset-card">
                <div className="kpi-label">
                  Composite Risk Score
                  <InfoTooltip text="Summary 0-100 triage index combining probability, anomaly, behavioural deviation, and stability." />
                </div>
                <div className="kpi-value" style={{ fontSize: "1.32rem", color: "var(--accent-blue-text)" }}>
                  {pred.risk_score !== undefined ? `${pred.risk_score} / 100` : "-"}
                </div>
                <div className="kpi-sub">For triage &amp; dashboard prioritization</div>
              </div>

              <div className="inset-card">
                <div className="kpi-label">
                  Model Uncertainty
                  <InfoTooltip text="Measures how reliable the model is (agreement across models, boundary margin, and history depth)." />
                </div>
                <div className="kpi-value" style={{ fontSize: "1.24rem" }}>
                  {pred.uncertainty_level} ({pred.uncertainty_score.toFixed(2)})
                </div>
                <div className="kpi-sub">Confidence: {(pred.confidence_score * 100).toFixed(1)}%</div>
              </div>

              <div className="inset-card">
                <div className="kpi-label">
                  Anomaly Score
                  <InfoTooltip text="Isolation Forest novelty index from 0 (common pattern) to 1 (unusual feature combination)." />
                </div>
                <div className="kpi-value" style={{ fontSize: "1.32rem" }}>
                  {pred.anomaly_score.toFixed(3)}
                </div>
                <div className="kpi-sub">0 = normal baseline, 1 = rare pattern</div>
              </div>

              <div className="inset-card" style={{ gridColumn: "1 / -1" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                  <div>
                    <div className="kpi-label">
                      Behavioural Stability
                      <InfoTooltip text="Measures consistency across recent vs long-term history (0-100). Evaluated separately from fraud risk." />
                    </div>
                    <div className="kpi-sub">
                      Based on {pred.history_count} prior verified transactions ({pred.has_sufficient_history ? "sufficient baseline" : "new/sparse customer"})
                    </div>
                  </div>
                  <StabilityDisplay
                    score={pred.behavioural_stability_score}
                    hasSufficientHistory={pred.has_sufficient_history}
                  />
                </div>
              </div>
            </div>

            {/* Plain-Language Reasons */}
            <div className="inset-card">
              <strong style={{ fontSize: "0.86rem" }}>Reason for This Decision</strong>
              <ul className="reason-list">
                {pred.decision_reasons.map((r, idx) => (
                  <li key={idx}>{r}</li>
                ))}
              </ul>
            </div>

            {/* Expandable Technical Details for Researchers */}
            <CollapsibleSection
              title="Technical Details for Researchers"
              subtitle="Multi-model probabilities, uncertainty breakdown, and top feature contributions"
              badge={`${pred.latency_ms?.toFixed ? pred.latency_ms.toFixed(2) : pred.latency_ms || "-"} ms`}
            >
              <div style={{ display: "grid", gap: 12 }}>
                <div>
                  <strong style={{ fontSize: "0.82rem" }}>Model Disagreement &amp; Uncertainty Reasons</strong>
                  <div style={{ fontSize: "0.79rem", color: "var(--text-secondary)", marginTop: 4 }}>
                    Model agreement:{" "}
                    {pred.model_agreement !== null ? `${(pred.model_agreement * 100).toFixed(1)}%` : "N/A"} |{" "}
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
                  <strong style={{ fontSize: "0.82rem" }}>Top Feature Contributions</strong>
                  <div className="table-wrap" style={{ marginTop: 6 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Feature</th>
                          <th>Value</th>
                          <th>Impact</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(pred.feature_explanations || []).slice(0, 8).map((f) => (
                          <tr key={f.feature}>
                            <td>{f.label}</td>
                            <td>{f.value}</td>
                            <td
                              style={{
                                color: f.contribution > 0 ? "var(--high-red-text)" : "var(--low-green-text)",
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
            </CollapsibleSection>
          </div>
        )}
      </div>
    </div>
  );
}
