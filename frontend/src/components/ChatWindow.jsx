import React, { useEffect, useRef } from "react";
import ChatMessage from "./ChatMessage.jsx";
import SuggestedQuestions from "./SuggestedQuestions.jsx";

export default function ChatWindow({
  messages,
  loading,
  onPickSuggestion,
  activeDoc,
  onClearDoc,
}) {
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  return (
    <main className="chat-window">
      {activeDoc && (
        <div className="doc-banner animate-msg-in">
          <div className="doc-banner-top">
            <span className="doc-banner-dot" style={{ background: activeDoc.color }} />
            <strong>{activeDoc.label}</strong>
            <code className="doc-banner-file">{activeDoc.file}</code>
            <button type="button" className="doc-banner-close" onClick={onClearDoc} aria-label="Dismiss policy suggestions">
              ×
            </button>
          </div>
          <div className="doc-banner-chips">
            {activeDoc.prompts.map((p) => (
              <button
                key={p}
                type="button"
                className="followup-chip"
                disabled={loading}
                onClick={() => {
                  onPickSuggestion(p);
                  onClearDoc();
                }}
              >
                {p}
              </button>
            ))}
          </div>
        </div>
      )}

      {messages.length === 0 ? (
        <div className="welcome">
          <div className="welcome-badge">
            <span className="sparkle-dot" />
            Grounded Hybrid RAG • Verified Citations
          </div>
          <div className="welcome-hero">
            <div className="welcome-icon" aria-hidden="true">₹</div>
            <h2>FinBase Policy Assistant</h2>
            <p className="welcome-sub">
              Instant answers backed strictly by six official FinBase policy PDFs—complete
              with highlighted figures, expandable citations, and safe refusals when facts are missing.
            </p>
          </div>
          <SuggestedQuestions onPick={onPickSuggestion} disabled={loading} />
        </div>
      ) : (
        <div className="messages-list">
          {messages.map((msg, idx) => (
            <ChatMessage
              key={idx}
              message={msg}
              isLatest={idx === messages.length - 1 && !loading}
              onFollowUp={onPickSuggestion}
              disabled={loading}
            />
          ))}
          {loading && (
            <div className="msg-row msg-row-assistant animate-msg-in">
              <div className="avatar avatar-pulse" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 2 3 7l9 5 9-5-9-5Z" />
                  <path d="m3 17 9 5 9-5" />
                  <path d="m3 12 9 5 9-5" />
                </svg>
              </div>
              <div className="bubble bubble-assistant bubble-loading">
                <div className="typing-dots">
                  <span className="dot" />
                  <span className="dot" />
                  <span className="dot" />
                </div>
                <span className="loading-text">Searching policies & verifying figures…</span>
                <div className="shimmer-bars" aria-hidden="true">
                  <span className="shimmer-line w-85" />
                  <span className="shimmer-line w-60" />
                </div>
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      )}
    </main>
  );
}
