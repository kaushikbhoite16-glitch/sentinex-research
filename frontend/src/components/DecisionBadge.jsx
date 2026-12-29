import React from "react";
import { AlertTriangle, CheckCircle2, HelpCircle, ShieldAlert } from "lucide-react";

export function DecisionBadge({ decision }) {
  if (decision === "LOW RISK") {
    return (
      <span className="badge badge-low">
        <CheckCircle2 size={13} />
        LOW RISK
      </span>
    );
  }
  if (decision === "HIGH RISK") {
    return (
      <span className="badge badge-high">
        <ShieldAlert size={13} />
        HIGH RISK
      </span>
    );
  }
  return (
    <span className="badge badge-verify">
      <AlertTriangle size={13} />
      VERIFICATION REQUIRED
    </span>
  );
}

export function VerificationBadge({ status }) {
  if (status === "VERIFIED_LEGITIMATE") {
    return <span className="badge badge-low">Verified Legitimate</span>;
  }
  if (status === "CONFIRMED_FRAUD") {
    return <span className="badge badge-high">Confirmed Fraud</span>;
  }
  if (status === "UNRESOLVED") {
    return (
      <span className="badge badge-verify">
        <HelpCircle size={12} />
        Unresolved
      </span>
    );
  }
  return <span className="badge badge-neutral">Pending Review</span>;
}

export function StabilityDisplay({ score, hasSufficientHistory }) {
  if (score === null || score === undefined || hasSufficientHistory === false) {
    return <span className="badge badge-blue">N/A (New / Sparse)</span>;
  }
  let cls = "badge-low";
  if (score < 48) cls = "badge-high";
  else if (score < 70) cls = "badge-verify";
  return <span className={`badge ${cls}`}>{Number(score).toFixed(1)} / 100</span>;
}
