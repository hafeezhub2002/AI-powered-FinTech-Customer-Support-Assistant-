"""Phase 4: Real retrieval evaluation and ablation benchmarks (no LLM API calls needed).

Compares:
1. vector only (clean, no boilerplate)
2. bm25 only (clean, no boilerplate)
3. hybrid RRF (clean, no boilerplate)
4. hybrid RRF WITHOUT dedup & boilerplate filtering (raw index, include_boilerplate=True)
5. vector only WITHOUT dedup & boilerplate filtering (raw index, include_boilerplate=True)
across top_k = 3, 5, 8, reporting 'tune' and 'held_out' splits separately.

Also measures cosine similarity distributions for answerable vs not_offered vs not_found
questions so we can pick an honest relevance threshold (instead of guessing 0.45).

Usage (from project root):
    python backend/app/evaluation/evaluate_retrieval.py
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backend.app.config import settings
from backend.app.services.retriever import HybridRetriever, RetrievedChunk
from backend.app.services.vector_store import VectorStore

EVAL_DIR = pathlib.Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
OUT_JSON = EVAL_DIR / "results" / "phase4_retrieval_metrics.json"
OUT_MD = EVAL_DIR / "results" / "phase4_retrieval_metrics.md"


def _is_chunk_relevant_to_target(chunk: RetrievedChunk, target: dict[str, Any]) -> bool:
    src = chunk.metadata.get("source")
    sec = str(chunk.metadata.get("section_number"))
    return src == target["source"] and sec in [str(s) for s in target["sections"]]


def _score_query(hits: list[RetrievedChunk], expected_sources: list[dict[str, Any]]) -> dict[str, float]:
    """Compute Precision@k, Recall@k, and RR for one query."""
    if not expected_sources:
        return {}
    k = len(hits)
    relevant_hits = 0
    first_rel_rank: int | None = None
    for rank, h in enumerate(hits, start=1):
        if any(_is_chunk_relevant_to_target(h, t) for t in expected_sources):
            relevant_hits += 1
            if first_rel_rank is None:
                first_rel_rank = rank

    targets_hit = sum(
        1 for t in expected_sources if any(_is_chunk_relevant_to_target(h, t) for h in hits)
    )
    precision = relevant_hits / k if k > 0 else 0.0
    recall = targets_hit / len(expected_sources)
    rr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
    return {"precision": precision, "recall": recall, "rr": rr}


def evaluate_config(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    mode: str,
    top_k: int,
    include_boilerplate: bool,
) -> dict[str, float]:
    """Run one retrieval config over a list of questions with expected_sources."""
    scored = []
    for q in questions:
        if not q.get("expected_sources") or q.get("category") == "prompt_injection":
            continue
        query_text = q.get("standalone_query") or q["question"]
        hits = retriever.retrieve(
            query_text,
            top_k=top_k,
            mode=mode,
            include_boilerplate=include_boilerplate,
        )
        scored.append(_score_query(hits, q["expected_sources"]))

    n = len(scored)
    if n == 0:
        return {"n": 0, "precision": 0.0, "recall": 0.0, "mrr": 0.0}
    return {
        "n": n,
        "precision": round(sum(s["precision"] for s in scored) / n, 4),
        "recall": round(sum(s["recall"] for s in scored) / n, 4),
        "mrr": round(sum(s["rr"] for s in scored) / n, 4),
    }


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    tune_qs = [q for q in questions if q["split"] == "tune"]
    held_qs = [q for q in questions if q["split"] == "held_out"]

    clean_retriever = HybridRetriever(
        vector_store=VectorStore(settings.vector_db_path, settings.collection_name),
        bm25_path=settings.bm25_path,
    )
    raw_retriever = HybridRetriever(
        vector_store=VectorStore(settings.vector_db_path, settings.raw_collection_name),
        bm25_path=settings.vector_db_path / "bm25_raw.pkl",
    )

    configs = [
        ("vector_clean", clean_retriever, "vector", False),
        ("bm25_clean", clean_retriever, "bm25", False),
        ("hybrid_clean", clean_retriever, "hybrid", False),
        ("vector_raw_with_boilerplate", raw_retriever, "vector", True),
        ("hybrid_raw_with_boilerplate", raw_retriever, "hybrid", True),
    ]

    results: dict[str, Any] = {"ablations": [], "cosine_distributions": {}}
    print("=== PHASE 4 RETRIEVAL ABLATIONS (REAL MEASURED NUMBERS) ===\n")
    print(f"{'Config':<30} {'k':>2} | {'Tune P@k':>8} {'R@k':>6} {'MRR':>6} | {'Held P@k':>8} {'R@k':>6} {'MRR':>6}")
    print("-" * 88)

    md_lines = [
        "# Phase 4 Retrieval Ablation Results",
        "",
        "| Config | k | Tune P@k | Tune R@k | Tune MRR | Held-out P@k | Held-out R@k | Held-out MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, retr, mode, incl_bp in configs:
        for k in (3, 5, 8):
            tm = evaluate_config(retr, tune_qs, mode, k, incl_bp)
            hm = evaluate_config(retr, held_qs, mode, k, incl_bp)
            row = {"config": name, "top_k": k, "tune": tm, "held_out": hm}
            results["ablations"].append(row)
            print(
                f"{name:<30} {k:>2} | {tm['precision']:>8.3f} {tm['recall']:>6.3f} {tm['mrr']:>6.3f} | "
                f"{hm['precision']:>8.3f} {hm['recall']:>6.3f} {hm['mrr']:>6.3f}"
            )
            md_lines.append(
                f"| `{name}` | {k} | {tm['precision']:.3f} | {tm['recall']:.3f} | {tm['mrr']:.3f} | "
                f"{hm['precision']:.3f} | {hm['recall']:.3f} | {hm['mrr']:.3f} |"
            )

    # Check cosine similarity distribution across answered vs not_offered vs not_found
    print("\n=== MAX COSINE SIMILARITY BY EXPECTED STATUS (clean index) ===")
    by_status: dict[str, list[tuple[str, float, str]]] = {}
    for q in questions:
        if q["category"] == "prompt_injection":
            continue
        query_text = q.get("standalone_query") or q["question"]
        sim = clean_retriever.max_vector_similarity(query_text)
        by_status.setdefault(q["expected_status"], []).append((q["id"], sim, q["question"]))

    for status, items in by_status.items():
        sims = [x[1] for x in items]
        summary = {
            "count": len(sims),
            "min": round(min(sims), 4),
            "max": round(max(sims), 4),
            "mean": round(sum(sims) / len(sims), 4),
            "items": [{"id": qid, "sim": s, "q": qt} for qid, s, qt in sorted(items, key=lambda x: x[1])],
        }
        results["cosine_distributions"][status] = summary
        print(f"  {status:<12} n={len(sims):>2} | min={summary['min']:.4f} mean={summary['mean']:.4f} max={summary['max']:.4f}")
        if status == "not_found":
            for qid, s, qt in items:
                print(f"    [{qid}] sim={s:.4f} | {qt}")

    # Show any misses on hybrid_clean k=5 so we learn honestly from failures
    print("\n=== HYBRID CLEAN (k=5) RECALL < 1.0 DIAGNOSTICS ===")
    misses = []
    for q in questions:
        if not q.get("expected_sources") or q.get("category") == "prompt_injection":
            continue
        query_text = q.get("standalone_query") or q["question"]
        hits = clean_retriever.retrieve(query_text, top_k=5, mode="hybrid", include_boilerplate=False)
        sc = _score_query(hits, q["expected_sources"])
        if sc["recall"] < 1.0:
            got = [(h.metadata["source"], h.metadata["section_number"], h.metadata["content_type"]) for h in hits]
            misses.append({"id": q["id"], "split": q["split"], "q": query_text, "expected": q["expected_sources"], "got": got})
            print(f"  [{q['id']} | {q['split']}] R={sc['recall']:.2f} | expected={q['expected_sources']}")
            print(f"     got={got}")
    results["hybrid_k5_misses"] = misses
    if not misses:
        print("  None! 100% Recall@5 across all answerable & not_offered questions.")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
