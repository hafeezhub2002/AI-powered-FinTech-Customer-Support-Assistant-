import React, { useState } from "react";

export default function SourceCard({ source }) {
  const [open, setOpen] = useState(false);

  return (
    <div className={`source-card ${open ? "is-open" : ""}`}>
      <button
        type="button"
        className="source-header"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
      >
        <div className="source-meta">
          <span className="source-doc-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
              <path d="M14 2v6h6" />
            </svg>
          </span>
          <span className="source-doc">{source.document}</span>
          <span className="source-sec">{source.section}</span>
        </div>
        <div className="source-right">
          <span className="source-page">p.{source.page}</span>
          <span className={`source-chevron ${open ? "rotated" : ""}`} aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d="m6 9 6 6 6-6" />
            </svg>
          </span>
        </div>
      </button>

      {/* Smooth CSS grid-template-rows accordion */}
      <div className={`source-drawer ${open ? "open" : ""}`}>
        <div className="source-drawer-inner">
          <div className="source-snippet">
            <p>{source.snippet}</p>
          </div>
        </div>
      </div>
    </div>
  );
}
