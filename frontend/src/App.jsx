import React, { useEffect, useRef, useState } from "react";
import ChatWindow from "./components/ChatWindow.jsx";
import InsightsPanel from "./components/InsightsPanel.jsx";
import { checkHealth, resetConversation, sendMessage } from "./services/api.js";

const DOC_LIBRARY = [
  {
    file: "sample_1.pdf",
    label: "Fixed Deposits & Wealth",
    color: "#10b981",
    prompts: [
      "What happens if I break my FD after 5 days?",
      "Are deposits on FinBase insured?",
    ],
  },
  {
    file: "sample_2.pdf",
    label: "Payments, UPI & Refunds",
    color: "#0ea5e9",
    prompts: [
      "What does UPI response code U69 mean?",
      "What is my UPI limit after resetting my PIN?",
    ],
  },
  {
    file: "sample_3.pdf",
    label: "Credit Cards",
    color: "#8b5cf6",
    prompts: [
      "Compare Neo, Luxe, and Metal credit card fees",
      "What is the late payment fee for an ₹8,000 balance?",
    ],
  },
  {
    file: "sample_4.pdf",
    label: "Savings Accounts",
    color: "#6366f1",
    prompts: [
      "How many free ATM withdrawals do I get per month?",
      "What is the Contactless Tap daily limit?",
    ],
  },
  {
    file: "sample_5.pdf",
    label: "Personal Loans",
    color: "#f97316",
    prompts: [
      "What is the foreclosure charge if I close my loan in 18 months?",
      "What is the personal loan cancellation fee?",
    ],
  },
  {
    file: "sample_6.pdf",
    label: "KYC & Security",
    color: "#14b8a6",
    prompts: [
      "What is my liability if fraud is reported after 5 days?",
      "What documents are accepted for KYC?",
    ],
  },
];

function makeSessionId() {
  if (window.crypto?.randomUUID) return window.crypto.randomUUID();
  return `sess_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [conversationId, setConversationId] = useState(makeSessionId);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [insightsOpen, setInsightsOpen] = useState(false);
  const [activeDoc, setActiveDoc] = useState(null);
  const [theme, setTheme] = useState(() => localStorage.getItem("fb_theme") || "light");
  const [health, setHealth] = useState({ status: "checking", indexed_chunks: null, model: "" });
  const inputRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("fb_theme", theme);
  }, [theme]);

  useEffect(() => {
    checkHealth()
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: "offline", indexed_chunks: null, model: "" }));
  }, []);

  // Keyboard shortcut: Ctrl+K or '/' focuses the chat input
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        inputRef.current?.focus();
      } else if (e.key === "/" && document.activeElement?.tagName !== "INPUT") {
        e.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  async function handleSend(rawText) {
    const question = (rawText ?? input).trim();
    if (!question || loading) return;

    setInput("");
    setActiveDoc(null);
    setMessages((prev) => [...prev, { role: "user", content: question }]);
    setLoading(true);

    try {
      const data = await sendMessage(question, conversationId);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.answer,
          status: data.status,
          sources: data.sources || [],
          latency_ms: data.latency_ms,
        },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            "Could not reach the FinBase backend. Please ensure the server is running and try again.",
          status: "error",
          sources: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  async function handleReset() {
    try {
      await resetConversation(conversationId);
    } catch {
      // Even if reset fails, start a fresh local session ID
    }
    setConversationId(makeSessionId());
    setMessages([]);
    setInput("");
    setActiveDoc(null);
    inputRef.current?.focus();
  }

  function onSubmit(e) {
    e.preventDefault();
    handleSend();
  }

  const toggleTheme = () => setTheme((prev) => (prev === "light" ? "dark" : "light"));

  return (
    <div className="page-bg">
      <div className="ambient-orb orb-1" aria-hidden="true" />
      <div className="ambient-orb orb-2" aria-hidden="true" />

      <div className="workspace">
        {/* Interactive Knowledge-Base Sidebar */}
        <aside className="sidebar" aria-label="Knowledge Base">
          <div className="sidebar-brand">
            <div className="brand-mark">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 2 3 7l9 5 9-5-9-5Z" />
                <path d="m3 17 9 5 9-5" />
                <path d="m3 12 9 5 9-5" />
              </svg>
            </div>
            <div>
              <div className="sidebar-title">FinBase</div>
              <div className="sidebar-sub">Policy Copilot</div>
            </div>
          </div>

          <button type="button" className="new-chat-side" onClick={handleReset}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 5v14M5 12h14" />
            </svg>
            New Conversation
          </button>

          <div className="kb-section">
            <div className="kb-heading">Indexed Policies (6)</div>
            <ul className="kb-list">
              {DOC_LIBRARY.map((doc) => {
                const isSelected = activeDoc?.file === doc.file;
                return (
                  <li key={doc.file}>
                    <button
                      type="button"
                      className={`kb-item kb-btn ${isSelected ? "is-selected" : ""}`}
                      onClick={() => setActiveDoc(isSelected ? null : doc)}
                    >
                      <span className="kb-dot" style={{ background: doc.color }} />
                      <div className="kb-text">
                        <span className="kb-name">{doc.label}</span>
                        <span className="kb-file">{doc.file}</span>
                      </div>
                      <span className="kb-chevron" aria-hidden="true">›</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>

          <button
            type="button"
            className="insights-side-btn"
            onClick={() => setInsightsOpen(true)}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M3 3v18h18" />
              <path d="m19 9-5 5-4-4-3 3" />
            </svg>
            View RAG Metrics
          </button>

          <div className="sidebar-footer">
            <div className="engine-pill">
              <span className="engine-label">Retrieval</span>
              <span className="engine-val">Hybrid RRF</span>
            </div>
            <div className="engine-pill">
              <span className="engine-label">Chunks</span>
              <span className="engine-val">
                {health.indexed_chunks !== null ? health.indexed_chunks : "—"}
              </span>
            </div>
            {health.model && (
              <div className="engine-pill">
                <span className="engine-label">Model</span>
                <span className="engine-val mono">{health.model}</span>
              </div>
            )}
          </div>
        </aside>

        {/* Main Chat Surface */}
        <div className="app-shell">
          <header className="header">
            <div className="header-left">
              <div className="brand-mark mobile-only">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 2 3 7l9 5 9-5-9-5Z" />
                  <path d="m3 17 9 5 9-5" />
                  <path d="m3 12 9 5 9-5" />
                </svg>
              </div>
              <div>
                <h1>FinBase Support</h1>
                <p className="brand-sub">Official policy-grounded assistant</p>
              </div>
            </div>

            <div className="header-actions">
              <span className={`health-pill ${health.status === "ok" ? "health-ok" : "health-warn"}`}>
                <span className="health-dot" />
                {health.status === "ok"
                  ? `${health.indexed_chunks} chunks live`
                  : health.status === "checking"
                  ? "Connecting…"
                  : "Offline"}
              </span>

              <button
                type="button"
                className="insights-header-btn"
                onClick={() => setInsightsOpen(true)}
                title="View measured RAG evaluation metrics"
              >
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M3 3v18h18" />
                  <path d="m19 9-5 5-4-4-3 3" />
                </svg>
                <span>Metrics</span>
              </button>

              <button
                type="button"
                className="icon-btn"
                onClick={toggleTheme}
                title={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}
                aria-label="Toggle color theme"
              >
                {theme === "light" ? (
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" />
                  </svg>
                ) : (
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <circle cx="12" cy="12" r="4" />
                    <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
                  </svg>
                )}
              </button>

              <button type="button" className="reset-btn" onClick={handleReset}>
                New Chat
              </button>
            </div>
          </header>

          <ChatWindow
            messages={messages}
            loading={loading}
            onPickSuggestion={(q) => handleSend(q)}
            activeDoc={activeDoc}
            onClearDoc={() => setActiveDoc(null)}
          />

          <footer className="composer-wrap">
            <form className="composer" onSubmit={onSubmit}>
              <input
                ref={inputRef}
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask about FD rates, UPI refunds, card fees, loans, or KYC…"
                maxLength={1000}
                disabled={loading}
                aria-label="Customer question"
              />
              {input.length === 0 ? (
                <kbd className="kbd-hint" aria-hidden="true">Ctrl+K</kbd>
              ) : (
                <span className="char-count" aria-hidden="true">
                  {input.length}/1000
                </span>
              )}
              <button
                type="submit"
                className="send-btn"
                disabled={loading || !input.trim()}
                aria-label="Send message"
              >
                {loading ? (
                  <span className="spinner" aria-hidden="true" />
                ) : (
                  <>
                    <span>Send</span>
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                      <path d="m22 2-7 20-4-9-9-4Z" />
                      <path d="M22 2 11 13" />
                    </svg>
                  </>
                )}
              </button>
            </form>
            <p className="disclaimer">
              Strictly grounded in FinBase&apos;s 6 official policy PDFs • Click any citation card to verify the source snippet
            </p>
          </footer>
        </div>
      </div>

      <InsightsPanel open={insightsOpen} onClose={() => setInsightsOpen(false)} />
    </div>
  );
}
