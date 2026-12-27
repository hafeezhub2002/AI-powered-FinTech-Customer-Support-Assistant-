import React, { useState } from "react";
import SourceCard from "./SourceCard.jsx";

const STATUS_META = {
  answered: { label: "Grounded Answer", className: "badge-answered", icon: "✓" },
  not_offered: { label: "Service Not Offered", className: "badge-not-offered", icon: "⊘" },
  not_found: { label: "Not Found in Docs", className: "badge-not-found", icon: "?" },
  error: { label: "Error", className: "badge-error", icon: "!" },
};

const QUICK_FOLLOWUPS = [
  "Are there any GST or extra charges?",
  "Any exceptions or conditions?",
  "Summarize the key numbers.",
];

/** Safe inline formatter (no dangerouslySetInnerHTML): bold + highlighted ₹/%/T+N values. */
function renderInline(text, keyPrefix) {
  // Split on **bold** first
  const boldParts = text.split(/(\*\*[^*]+\*\*)/g);
  return boldParts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={`${keyPrefix}-b-${i}`}>{part.slice(2, -2)}</strong>;
    }
    // Highlight currency amounts, percentages, and T+N SLAs subtly
    const tokenParts = part.split(/(₹[\d,]+(?:\.\d+)?|\b\d+(?:\.\d+)?%|\bT\s*\+\s*\d+\b)/g);
    return tokenParts.map((tok, j) => {
      if (
        tok.startsWith("₹") ||
        /^\d+(?:\.\d+)?%$/.test(tok) ||
        /^T\s*\+\s*\d+$/.test(tok)
      ) {
        return (
          <span key={`${keyPrefix}-t-${i}-${j}`} className="num-pill">
            {tok}
          </span>
        );
      }
      return <React.Fragment key={`${keyPrefix}-p-${i}-${j}`}>{tok}</React.Fragment>;
    });
  });
}

function renderFormattedText(content) {
  const lines = content.split("\n");
  const blocks = [];
  let bullets = [];

  const flushBullets = (idx) => {
    if (bullets.length > 0) {
      blocks.push(
        <ul key={`ul-${idx}`} className="rich-list">
          {bullets.map((b, bi) => (
            <li key={`li-${idx}-${bi}`}>{renderInline(b, `li-${idx}-${bi}`)}</li>
          ))}
        </ul>
      );
      bullets = [];
    }
  };

  lines.forEach((rawLine, idx) => {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushBullets(idx);
      return;
    }
    const bulletMatch = trimmed.match(/^(?:[-•*]|\d+\.)\s+(.*)$/);
    if (bulletMatch) {
      bullets.push(bulletMatch[1]);
    } else {
      flushBullets(idx);
      blocks.push(
        <p key={`p-${idx}`} className="rich-p">
          {renderInline(trimmed, `p-${idx}`)}
        </p>
      );
    }
  });
  flushBullets("end");
  return blocks;
}

export default function ChatMessage({ message, isLatest, onFollowUp, disabled }) {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="msg-row msg-row-user animate-msg-in">
        <div className="bubble bubble-user">
          <p className="msg-text">{message.content}</p>
        </div>
      </div>
    );
  }

  const statusKey = message.status || "answered";
  const badge = STATUS_META[statusKey] || STATUS_META.answered;
  const isRefusal =
    statusKey === "not_found" || statusKey === "not_offered" || statusKey === "error";

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard failures in restricted browsers
    }
  }

  return (
    <div className="msg-row msg-row-assistant animate-msg-in">
      <div className="avatar" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 2 3 7l9 5 9-5-9-5Z" />
          <path d="m3 17 9 5 9-5" />
          <path d="m3 12 9 5 9-5" />
        </svg>
      </div>
      <div className={`bubble bubble-assistant ${isRefusal ? `bubble-${statusKey}` : ""}`}>
        <div className="bubble-top">
          <span className={`status-badge ${badge.className}`}>
            <span className="badge-dot" aria-hidden="true">{badge.icon}</span>
            {badge.label}
          </span>
          <div className="bubble-actions">
            {typeof message.latency_ms === "number" && (
              <span className="latency">{message.latency_ms} ms</span>
            )}
            <button
              type="button"
              className="copy-btn"
              onClick={handleCopy}
              title="Copy answer"
              aria-label="Copy answer"
            >
              {copied ? (
                <span className="copied-label">✓ Copied</span>
              ) : (
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="9" y="9" width="13" height="13" rx="2" />
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                </svg>
              )}
            </button>
          </div>
        </div>

        <div className="msg-rich">{renderFormattedText(message.content)}</div>

        {message.sources && message.sources.length > 0 && (
          <div className="sources-wrap">
            <div className="sources-title">
              <span>Verified Citations</span>
              <span className="sources-count">{message.sources.length}</span>
            </div>
            {message.sources.map((src, idx) => (
              <SourceCard key={`${src.document}-${src.section}-${idx}`} source={src} />
            ))}
          </div>
        )}

        {isLatest && statusKey === "answered" && onFollowUp && (
          <div className="followup-row">
            <span className="followup-lbl">Follow up:</span>
            {QUICK_FOLLOWUPS.map((fq) => (
              <button
                key={fq}
                type="button"
                className="followup-chip"
                disabled={disabled}
                onClick={() => onFollowUp(fq)}
              >
                {fq}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
