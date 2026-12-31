import React, { useState } from "react";
import { ChevronDown, ChevronRight, HelpCircle } from "lucide-react";

export function InfoTooltip({ text, label = "Explain metric" }) {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="tooltip-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        className="tooltip-trigger"
        aria-label={label}
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        onBlur={() => setOpen(false)}
      >
        <HelpCircle size={13} aria-hidden="true" />
      </button>
      {open && (
        <span role="tooltip" className="tooltip-bubble">
          {text}
        </span>
      )}
    </span>
  );
}

export function CollapsibleSection({ title, subtitle, defaultOpen = false, badge, children }) {
  const [expanded, setExpanded] = useState(defaultOpen);

  return (
    <div className="collapsible-box">
      <button
        type="button"
        className="collapsible-header"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
      >
        <span style={{ display: "flex", alignItems: "center", gap: 8, textAlign: "left" }}>
          {expanded ? <ChevronDown size={16} aria-hidden="true" /> : <ChevronRight size={16} aria-hidden="true" />}
          <span>
            <span style={{ fontWeight: 600, fontSize: "0.9rem" }}>{title}</span>
            {subtitle && (
              <span style={{ display: "block", fontSize: "0.76rem", color: "var(--text-secondary)", fontWeight: 400 }}>
                {subtitle}
              </span>
            )}
          </span>
        </span>
        {badge && <span className="badge badge-neutral">{badge}</span>}
      </button>
      {expanded && <div className="collapsible-body">{children}</div>}
    </div>
  );
}
