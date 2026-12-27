import React from "react";

const SUGGESTIONS = [
  {
    category: "Fixed Deposits",
    color: "emerald",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6" />
      </svg>
    ),
    question: "What is the senior citizen FD rate for a 1-year deposit?",
  },
  {
    category: "Payments & UPI",
    color: "sky",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M13 2 3 14h9l-1 8 10-12h-9l1-8Z" />
      </svg>
    ),
    question: "My UPI payment failed and money was deducted. When will it be reversed?",
  },
  {
    category: "Credit Cards",
    color: "violet",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <rect x="2" y="5" width="20" height="14" rx="2.5" />
        <path d="M2 10h20" />
      </svg>
    ),
    question: "How is the FinBase Luxe annual fee waived?",
  },
  {
    category: "Savings Accounts",
    color: "indigo",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M3 10h18M5 10V7l7-4 7 4v3M5 10v8M9 10v8M15 10v8M19 10v8M3 20h18" />
      </svg>
    ),
    question: "How much interest do I earn on a ₹5,00,000 savings balance?",
  },
  {
    category: "Personal Loans",
    color: "orange",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" />
        <path d="M14 2v6h6M8 13h8M8 17h5" />
      </svg>
    ),
    question: "What is the foreclosure charge if I close my loan in 18 months?",
  },
  {
    category: "KYC & Security",
    color: "teal",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z" />
        <path d="m9 12 2 2 4-4" />
      </svg>
    ),
    question: "What documents and timings apply for Video KYC?",
  },
  {
    category: "Exclusion Check",
    color: "amber",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="12" cy="12" r="10" />
        <path d="m4.9 4.9 14.2 14.2" />
      </svg>
    ),
    question: "Can I trade Bitcoin or cryptocurrency on FinBase?",
  },
  {
    category: "Refusal Check",
    color: "slate",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="12" cy="12" r="10" />
        <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3M12 17h.01" />
      </svg>
    ),
    question: "Does FinBase offer a 30-year home loan?",
  },
];

export default function SuggestedQuestions({ onPick, disabled }) {
  return (
    <div className="suggestions">
      <p className="suggestions-label">Explore verified policy topics</p>
      <div className="suggestions-grid">
        {SUGGESTIONS.map((item, idx) => (
          <button
            key={item.category}
            type="button"
            className={`suggestion-card accent-${item.color}`}
            style={{ animationDelay: `${120 + idx * 45}ms` }}
            disabled={disabled}
            onClick={() => onPick(item.question)}
          >
            <div className="suggestion-head">
              <span className="suggestion-icon">{item.icon}</span>
              <span className="suggestion-cat">{item.category}</span>
              <span className="suggestion-arrow" aria-hidden="true">→</span>
            </div>
            <span className="suggestion-q">{item.question}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
