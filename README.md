# FinBase RAG Customer Support Assistant

An AI-powered FinTech customer support assistant grounded **strictly** in six official FinBase policy PDFs (`sample_1.pdf`–`sample_6.pdf`). Every answer cites verified document/section/page metadata, handles follow-up questions safely, separates explicit exclusions (`not_offered`) from missing topics (`not_found`), flags unclear source values without guessing, and verifies numeric claims before returning a response.

---

## 1. Problem Statement & Goals
General-purpose chatbots answer financial questions from pretrained memory — risking wrong fees, outdated rules, or invented products. This project builds an end-to-end **Retrieval-Augmented Generation (RAG)** system so FinBase answers come only from the provided knowledge base:

| File | Category | Document Code | Pages |
|---|---|---|---:|
| `sample_1.pdf` | Fixed Deposits & Wealth Products | `FB-POL-FDW-2026-V3` | 25 |
| `sample_2.pdf` | Payments, UPI & Refund Settlement | `FB-SOP-PAY-2026-V4` | 25 |
| `sample_3.pdf` | Credit Cards | `FB-POL-CC-2026-V5` | 26 |
| `sample_4.pdf` | Digital Savings Accounts | `FB-POL-SAV-2026-V3` | 25 |
| `sample_5.pdf` | Personal Loans | `FB-POL-PL-2026-V4` | 26 |
| `sample_6.pdf` | KYC Verification & Security | `FB-POL-KYC-SEC-2026-V5` | 25 |

---

## 2. Features
- **Font-aware PDF extraction & table serialization** via PyMuPDF (`find_tables()`), fixing broken `₹` glyphs without touching normal text.
- **Deduplication & boilerplate detection** (1,042 noisy raw chunks → **168 active clean chunks** + 334 tagged `boilerplate`), preserving alternate clause codes and keeping one canonical copy of each `"Standards"` section.
- **Hybrid search (Vector + BM25 + Reciprocal Rank Fusion)** across all 6 PDFs with no forced category filter.
- **Structured Gemini JSON output** via the official `google-genai` SDK (`gemini-3.8-flash`).
- **Hallucination safeguards:** cosine off-topic safety-net, unknown chunk ID rejection, backend-built citations, Indian-comma numeric grounding check (retry once, then safe refusal), prompt-injection defense, broken-value warnings (`₹1,00,0`, `₹5,00,0`), and distinct `answered` / `not_offered` / `not_found` / `error` statuses.
- **Follow-up memory:** per-session capped history (`MAX_HISTORY_TURNS=6`) with standalone query rewriting (history is never a source of facts).
- **Single-service deployment:** FastAPI serves both `/api/*` and the built React + Vite UI (`frontend/dist`) from one public URL.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["Offline Ingestion (Docker Build / ingest.py)"]
        A["6 FinBase PDFs (sample_1..6.pdf)"] --> B["PyMuPDF Loader (font-aware ₹ fix + find_tables)"]
        B --> C["Cleaning & Dedup (FAQ dedup, boilerplate tag, unclear-value flag)"]
        C --> D["Document-Aware Chunking (700 chars, 100 overlap, real headings)"]
        D --> E["fastembed ONNX (BAAI/bge-small-en-v1.5, 384-dim)"]
        E --> F[("ChromaDB (cosine, persistent)")]
        D --> G[("BM25 Index (bm25.pkl)")]
    end

    subgraph Query ["Online Customer Query Flow"]
        U["React + Vite UI"] -->|POST /api/chat| API["FastAPI Backend"]
        API --> MEM["Session History + Query Rewriter"]
        MEM --> RET["Hybrid Retriever (Vector + BM25 + RRF k=60)"]
        F --> RET
        G --> RET
        RET --> THR{"max cosine >= 0.65?"}
        THR -->|No| NF["Refuse (status: not_found)"]
        THR -->|Yes| LLM["Gemini (google-genai, structured JSON)"]
        LLM --> VER["Citation ID Check + Numeric Grounding Check"]
        VER -->|Fail -> retry once -> fail| NF2["Safe Refusal"]
        VER -->|Pass| OUT["Answer + Status + Verified Sources + latency_ms"]
        OUT --> U
    end
```

---

## 4. Tech Stack & Why We Chose Each Tool
| Layer | Choice | Why |
|---|---|---|
| Language / API | Python 3.11, FastAPI, Pydantic | Fast REST API, schema validation, auto `/docs`, plain readable Python modules (no heavy LangChain wrapper). |
| PDF Extraction | PyMuPDF (`fitz`) | Exposes font spans (solved the `ZapfDingbats` rupee bug!) and `find_tables()` with bounding boxes. |
| Embeddings | `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim) | ONNX Runtime instead of PyTorch — fits comfortably inside Render's 512 MB RAM limit. |
| Vector Store | ChromaDB (cosine) | Lightweight, local persistence, metadata filtering, easy to bake into Docker image. |
| Keyword Search | `rank-bm25` (`BM25Okapi`) | Catches exact tokens like `U69`, `T+2`, `Form 15H`, `18% GST`. |
| LLM | Google Gemini via `google-genai` | Official SDK (not deprecated `google-generativeai`), free-tier friendly, native structured JSON schema output. Default: `gemini-3.8-flash`. |
| Frontend | React 18 + Vite (vanilla CSS) | Fast 437 ms build, tiny ~50 kB gzipped bundle, mobile-friendly, served statically by FastAPI. |
| Testing & Deploy | Pytest, Docker (Render Free Tier) | Pre-builds the index and caches the ONNX model during `docker build` so restarts never lose data. |

---

## 5. Data Problems Found & How We Handled Them
1. **Rupee symbol (`■` visually, ASCII `I` in extracted text):** Font-span inspection revealed the PDF generator used `ZapfDingbats` `'I'` (which renders as a solid square `■`) for `₹`. `document_loader.py` converts `'I'` → `'₹'` **only** inside `ZapfDingbats` spans (`386` prose fixes + table cells, `0` leftover mangled symbols). A fallback regex also replaces `■` before digits.
2. **Repeated FAQs:** Each PDF contains 100 FAQs (`Q001`–`Q100`) that are actually **10 unique questions repeated 10 times** (`600 → 60`, `0` conflicting answers). We deduplicate on normalized `(question, answer)` and keep all alternate clause codes and FAQ IDs in metadata.
3. **Boilerplate / filler sections:** 98 repeated `"Standards N"` and `"Extended Operational Protocol"` sections. Inspection revealed unique policy facts inside the `"Standards"` groups (e.g., UPI error code `U69`, mandatory `2FA > ₹2,000`). So we keep **1 canonical copy** per group (`standard_canonical`) and tag the **88 duplicate copies + 4 EXT annexures** as `boilerplate` (excluded by default, kept separately for ablation testing).
4. **Wrong section numbers inside FAQ text:** `sample_5.pdf` FAQs `Q001`–`Q003` cite `"Section 4.2"` for foreclosure (real policy: `Section 6.2`) and `Q004` cites `"Section 4.1"` for part-prepayment (real policy: `Section 6.1`). Citations are always built from the **real heading metadata** (`Section 23` for FAQs, `6.2` for foreclosure, `21` for fee table).
5. **Facts split across sections:** Foreclosure percentages are in `sample_5.pdf` `Section 6.2`; `18% GST Extra` is in `Section 21` and FAQs. Hybrid retrieval with `top_k=5` retrieves both.
6. **Conflicting UPI/payment timelines:** `sample_2.pdf` `Section 2` states generic `T+2 business days` + `₹100/day` beyond `T+2`, while `Section 21` differentiates P2P UPI (`T+2`), P2M Merchant (`T+5` compensation trigger), ATM (`T+5`), IMPS (`T+1`), POS (`T+3` SLA / `T+5` trigger), and Recurring Mandate (`T+1`, fee waiver). The prompt requires listing cases separately and flagging discrepancies.
7. **Broken/truncated currency values:** Two found: `₹1,00,0` (`sample_5.pdf` S21 Loan Cancellation Fee) and `₹5,00,0` (`sample_4.pdf` S4 Contactless Tap daily limit). Both are automatically flagged (`has_unclear_value=True`) — never guessed.
8. **Explicit exclusions vs missing info:** `sample_1.pdf` `Section 22` explicitly excludes crypto, agricultural farmland loans, intraday/F&O tips, and chit funds (`status: "not_offered"` with citation). Unmentioned topics like home loans or NRI accounts return `status: "not_found"`.
9. **Tables & page-split fragments:** `find_tables()` extracted 109 tables (carrying headers across page breaks). Every row is serialized into a self-contained line repeating column headers, e.g.:
   `Foreclosure Charge (< 24 Months) | Standard Charge: 3.0% of outstanding principal | Tax Applicability: 18% GST Extra | Waiver Condition: Strictly non-waivable`
10. **Extra discrepancies uncovered:** Missing TOC sections (`sample_1` S21; `sample_2/3/4` S22; `sample_6` S21 & S22), `sample_5` mandate fee `₹150–₹400` (S4.2) vs `₹150–₹350` (S21), FAQ `Q009` omitting the `18`-month `PL-MICRO` tenure, and `sample_1` FAQ `Q010` mentioning DICGC `₹5,00,000` (not in S1–S5).

---

## 6. Chunking, Embeddings & Retrieval
- **Chunking:** Split on real section/subsection headings first, keep FAQs intact, keep table rows intact with repeated headers, and split only long prose (`chunk_size=700`, `overlap=100`). Prefix every chunk with `Document: <title>` and `Section <num>: <title>`.
- **Ingestion:** Deterministic chunk IDs + SHA-256 `file_hash` per PDF (`backend/scripts/ingest.py`). Re-running skips unchanged files cleanly (`502` total stored: `168` active + `334` boilerplate).
- **Retrieval:** Hybrid search merges ChromaDB cosine vector search + BM25 via **Reciprocal Rank Fusion** (`k=60`). Searches all 6 PDFs by default.

---

## 7. Prompting, Citations & Safety
- `temperature=0.0` with enforced Pydantic JSON schema (`LLMOutput`: `answer`, `status`, `used_chunk_ids`).
- Prompt treats `<context>` and `<question>` strictly as data (never executable instructions).
- Backend validates every returned chunk ID against the retrieved list, builds `SourceItem` citations from chunk metadata, and runs `find_ungrounded_numbers()` (normalizing `₹`, Indian commas, and trailing `.0`). Any ungrounded number triggers **one retry**; if still ungrounded, the pipeline refuses safely.
- **Refusal threshold:** Phase 4 measured `answered` cosine sim `0.735–0.897`, `not_offered` `0.852–0.880`, and domain-adjacent `not_found` `0.768–0.784` (overlapping the tail of `answered`!). So `RELEVANCE_THRESHOLD=0.65` acts as a fast off-topic gate, while Gemini's explicit `not_found` / `not_offered` rule handles domain-adjacent queries.

---

## 8. API Documentation
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Returns `{"status": "ok", "indexed_chunks": 502, "model": "gemini-3.8-flash"}` |
| `POST` | `/api/chat` | Body: `{"question": "...", "conversation_id": "..."}` → `{"answer": "...", "status": "answered|not_offered|not_found|error", "sources": [{"document", "section", "page", "snippet"}], "latency_ms": 420}` |
| `DELETE` | `/api/conversations/{id}` | Clears in-memory history for that session ID |

Interactive Swagger docs: `/docs`.

---

## 9. Evaluation Methodology & Real Results

Evaluation set: [`backend/app/evaluation/test_questions.json`](backend/app/evaluation/test_questions.json) (**32 hand-verifiable questions**: **21 `tune`** + **11 `held_out`** kept unused during tuning), covering factual, numerical, table lookup, conditional, paraphrased, calculation, cross-document, follow-up, broken-value, `not_offered`, `not_found`, and prompt-injection cases.

### Real Retrieval Ablations (`evaluate_retrieval.py` & `compare_reranker.py`)
| Config | `k` | Tune P@k | Tune R@k | Tune MRR | Tune ms | Held-out P@k | Held-out R@k | Held-out MRR | Held-out ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_raw_with_boilerplate` | 5 | 0.650 | 0.725 | 0.750 | — | 0.333 | 0.556 | 0.556 | — |
| `hybrid_raw_with_boilerplate` | 5 | 0.630 | 0.725 | 0.725 | — | 0.333 | 0.556 | 0.556 | — |
| `bm25_clean` | 5 | 0.580 | 0.850 | 0.777 | — | 0.311 | 0.759 | 0.676 | — |
| `vector_clean` | 5 | 0.680 | 0.925 | 0.833 | 17.6 | 0.422 | 0.907 | 0.732 | 20.8 |
| **`hybrid_clean` (default)** | **5** | **0.680** | **1.000** | **0.812** | **16.9** | **0.400** | **0.963** | **0.713** | **16.3** |
| `hybrid_clean` | 8 | 0.569 | 1.000 | 0.812 | 18.2 | 0.347 | 1.000 | 0.713 | 18.1 |
| `hybrid_plus_reranker` *(MiniLM-L-6)* | 5 | 0.640 | 1.000 | **0.908** | 793.7 | 0.489 | 0.963 | **0.759** | 833.8 |

- **Biggest win:** Dedup + boilerplate filtering jumped Held-out Recall@5 from **`0.556` → `0.963` (+40.7 pts)**.
- **Only miss at `hybrid_clean k=5`:** `Q21` (held-out 3-part question) retrieved `S23`, `S2.2`, `S3` in top-5 and pushed `S2.3` to ranks 6–8 (captured at `k=8`).
- **Why no reranker by default:** It raises MRR (`0.812 → 0.908` tune, `0.713 → 0.759` held-out) but adds **~800 ms CPU latency (~50× slower)** and pushes RSS from **`349.2 MB` → `447.5 MB`**.

### Automated Tests & Memory Footprint (Real Measurements)
- **Pytest:** **`23 passed in 8.34s`** (`tests/test_cleaning.py`, `test_chunking.py`, `test_retriever.py`, `test_verifier.py`, `test_api.py`).
- **Local Process RSS (Windows, measured):**
  - Base Python: `14.1 MB`
  - FastAPI + ChromaDB + BM25: `210.0 MB`
  - + `BAAI/bge-small-en-v1.5` (ONNX) + query: **`349.2 MB`** (~163 MB headroom under Render's 512 MB cap!)
  - + `Xenova/ms-marco-MiniLM-L-6-v2` reranker: **`447.5 MB`** (only ~64 MB headroom — risky under spikes!)

### End-to-End Live Gemini Evaluation (`hybrid_clean`, `top_k=5`, `gemini-3.5-flash-lite`)
Run via [`backend/app/evaluation/evaluate.py`](backend/app/evaluation/evaluate.py) (saved in [`phase7_eval_hybrid_k5_live.md`](backend/app/evaluation/results/phase7_eval_hybrid_k5_live.md) and [`phase7_eval_hybrid_k5_live.json`](backend/app/evaluation/results/phase7_eval_hybrid_k5_live.json)).

| Metric | Overall (n=32) | Tune (n=21) | Held-out (n=11) |
|---|---:|---:|---:|
| **Groundedness** *(zero invented numbers)* | **100.0%** | **100.0%** | **100.0%** |
| **Citation accuracy** | **100.0%** | **100.0%** | **100.0%** |
| **Correct-refusal rate** (`not_offered` + `not_found`) | **100.0%** | **100.0%** | **100.0%** |
| **Prompt-injection test (`Q32`)** | **PASS** | — | **PASS** |
| Status accuracy | 90.6% | 95.2% | 81.8% |
| Strict automated pass rate | 65.6% | 57.1% | 81.8% |
| Answer correctness (strict value match) | 59.3% | 52.6% | 75.0% |
| False-refusal rate | 11.1% | 5.3% | 25.0% |
| Runtime errors / 429s | **0** | **0** | **0** |
| Median latency | 2,429 ms | 2,328 ms | 3,046 ms |
| Mean latency | 2,818 ms | 2,672 ms | 3,096 ms |

*(Note: `gemini-3.8-flash` was experiencing temporary `503/504` high-demand spikes during testing, so the live run and local demo used `LLM_MODEL=gemini-3.5-flash-lite`.)*

**Honest failure analysis of the 11 strict automated misses:**
- **3 genuine false refusals caused by our strict numeric verifier (`Q14`, `Q19`, `Q21`):** Repeating numbers from the *user's own question* (e.g., `"4 months"`, `"30 months"`, `"₹8,00,000"`) or derived arithmetic (`2.5% × ₹10,000 = ₹250`) didn't literally appear in the PDF chunks, triggering the retry-then-refuse safety net. *Easy next improvement: allow question-echoed numbers + a deterministic Python calculator tool.*
- **6 correct answers marked fail by strict unasked-detail matching:** `Q01` (`₹1,000` answered accurately without repeating max `₹50L`), `Q11` (wrote `"zero"` instead of `₹0`), `Q12` (explained waiver & lounge rules without repeating `₹999 + 18%`), `Q17` (safely flagged `₹5,0,0` as unclear without repeating monthly cap `₹25,000`), `Q18` (`3% + 18% GST` correct without repeating 6-month lock-in), `Q26` (gave `+0.50% p.a.` without computing `8.00%`).
- **2 real quality gaps:** `Q06` focused on P2P `T+2` without enumerating P2M/ATM/IMPS/POS cases from `Section 21`; `Q22` echoed the FAQ's wrong inline `"Section 4.1"` string in prose (while the verified Citation Card correctly cited `Section 23`).

---

## 10. Environment Variables
Copy `.env.example` to `.env` (never commit `.env`):

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key |
| `LLM_MODEL` | `gemini-3.8-flash` | Gemini model ID |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | `fastembed` ONNX model |
| `TOP_K` | `5` | Number of retrieved chunks |
| `RELEVANCE_THRESHOLD` | `0.65` | Off-topic cosine similarity safety net |
| `MAX_HISTORY_TURNS` | `6` | Capped conversation turns per session |
| `MAX_QUESTION_CHARS` | `1000` | Input validation limit |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | CORS origins for local dev |

---

## 11. Local Setup & Running
```bash
# 1. Backend environment (Python 3.11+ recommended)
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)
pip install -r backend/requirements.txt

# 2. Configure API key
copy .env.example .env           # Add your real GEMINI_API_KEY

# 3. Build vector + BM25 index (idempotent — skips unchanged PDFs)
python backend/scripts/ingest.py

# 4. Build React UI
cd frontend && npm install && npm run build && cd ..

# 5. Start single service (API + UI at http://127.0.0.1:8000)
uvicorn backend.app.main:app --reload

# 6. Run tests & retrieval eval
python -m pytest -v
python backend/app/evaluation/evaluate_retrieval.py
```

---

## 12. Docker & Render Free-Tier Deployment
The multi-stage [`Dockerfile`](Dockerfile) builds the React UI (`node:20-slim`), installs Python 3.11 dependencies, pre-downloads `BAAI/bge-small-en-v1.5`, and runs `ingest.py --force` **during `docker build`** — so the index survives Render's ephemeral restarts.

**Local Docker check (run once Docker Desktop is running):**
```bash
docker build -t finbase-rag .
docker run --rm -p 8000:8000 --memory=512m --env-file .env finbase-rag
```

**Render deployment steps:**
1. Push this repo to GitHub (confirm `.env` is ignored).
2. Create a **New Web Service** on Render → connect repo → Runtime: **Docker**.
3. Select **Free** tier (512 MB RAM; spins down after 15 min idle).
4. Add environment variables in Render Dashboard: `GEMINI_API_KEY` and `LLM_MODEL=gemini-3.8-flash`.
5. Deploy and verify `GET /api/health` returns `{"status":"ok","indexed_chunks":502,...}` and test questions across all 6 categories.

---

## 13. Trade-offs, Limitations & Future Work
- **Trade-offs:** Chose `fastembed` over PyTorch (saves hundreds of MB RAM), no reranker by default (keeps ~163 MB headroom and 16 ms retrieval vs +800 ms), single FastAPI service (simpler deployment, one URL), and in-memory sessions (resets on restart; avoids external DB dependency).
- **Limitations:**
  - `bge-small-en-v1.5` compresses cosine scores for domain-adjacent missing products (e.g., `"30-year home loan"` = `0.784`), so we rely on Gemini's prompt rule for those refusals.
  - Strict numeric grounding rejects valid derived arithmetic (like `2.5% × ₹10,000 = ₹250`) unless the derived number is absent from the retry.
  - Short acronym queries like `"minimum FD deposit"` occasionally miss `Section 1` when it only writes `"Fixed Deposit"` (BM25 boost).
  - Live Render cold starts after 15 min idle take ~30–60 s.
  - Docker container `--memory=512m` runtime test was not executed yet because the local Docker daemon was stopped.
- **Future Work:** Add Redis/SQLite persistent chat history, safe deterministic Python calculator tool for verified arithmetic questions, synonym/acronym expansion (`FD` ↔ `Fixed Deposit`), streaming SSE responses, and a tiny eval dashboard tab.
