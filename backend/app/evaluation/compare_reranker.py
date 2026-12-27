"""Compare (a) vector, (b) hybrid, and (c) hybrid + ONNX cross-encoder reranker.

Also measures average query latency and process RAM delta so we decide honestly
whether to keep the reranker inside Render's 512 MB free-tier memory budget.

Usage (from project root):
    python backend/app/evaluation/compare_reranker.py
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from fastembed.rerank.cross_encoder import TextCrossEncoder

from backend.app.evaluation.evaluate_retrieval import _score_query
from backend.app.services.retriever import HybridRetriever

EVAL_DIR = pathlib.Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
OUT_JSON = EVAL_DIR / "results" / "phase7_reranker_comparison.json"


def _rss_mb() -> float | None:
    try:
        import ctypes
        from ctypes import wintypes
        if os.name == "nt":
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(pmc)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
            return round(pmc.WorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return None


def main() -> None:
    questions = [
        q for q in json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        if q.get("expected_sources") and q.get("category") != "prompt_injection"
    ]
    tune_qs = [q for q in questions if q["split"] == "tune"]
    held_qs = [q for q in questions if q["split"] == "held_out"]

    retriever = HybridRetriever()
    # Warm up embedding model before measuring reranker RAM delta
    retriever.retrieve("warmup query", top_k=5, mode="hybrid")
    ram_before = _rss_mb()

    reranker = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")
    list(reranker.rerank("warmup", ["warmup doc"]))
    ram_after = _rss_mb()

    print(f"Process RAM before reranker: {ram_before} MB | after reranker: {ram_after} MB | delta: {round(ram_after - ram_before, 1) if (ram_before and ram_after) else 'n/a'} MB\n")

    def run_set(qs, mode: str, top_k: int, use_rerank: bool):
        scores = []
        lat_ms = []
        for q in qs:
            qt = q.get("standalone_query") or q["question"]
            t0 = time.perf_counter()
            if use_rerank:
                cands = retriever.retrieve(qt, top_k=15, mode=mode)
                r_scores = list(reranker.rerank(qt, [c.text for c in cands]))
                ranked = [c for _, c in sorted(zip(r_scores, cands), key=lambda x: x[0], reverse=True)][:top_k]
            else:
                ranked = retriever.retrieve(qt, top_k=top_k, mode=mode)
            lat_ms.append((time.perf_counter() - t0) * 1000)
            scores.append(_score_query(ranked, q["expected_sources"]))
        n = len(scores)
        return {
            "n": n,
            "precision": round(sum(s["precision"] for s in scores) / n, 4),
            "recall": round(sum(s["recall"] for s in scores) / n, 4),
            "mrr": round(sum(s["rr"] for s in scores) / n, 4),
            "latency_ms": round(sum(lat_ms) / n, 1),
        }

    print(f"{'Config':<22} {'k':>2} | {'Tune P@k':>8} {'R@k':>6} {'MRR':>6} {'ms':>6} | {'Held P@k':>8} {'R@k':>6} {'MRR':>6} {'ms':>6}")
    print("-" * 100)
    rows = []
    for name, mode, rerank in [
        ("vector_clean", "vector", False),
        ("hybrid_clean", "hybrid", False),
        ("hybrid_plus_reranker", "hybrid", True),
    ]:
        for k in (3, 5, 8):
            tm = run_set(tune_qs, mode, k, rerank)
            hm = run_set(held_qs, mode, k, rerank)
            rows.append({"config": name, "top_k": k, "tune": tm, "held_out": hm})
            print(
                f"{name:<22} {k:>2} | {tm['precision']:>8.3f} {tm['recall']:>6.3f} {tm['mrr']:>6.3f} {tm['latency_ms']:>6.1f} | "
                f"{hm['precision']:>8.3f} {hm['recall']:>6.3f} {hm['mrr']:>6.3f} {hm['latency_ms']:>6.1f}"
            )

    OUT_JSON.write_text(
        json.dumps(
            {
                "reranker_model": "Xenova/ms-marco-MiniLM-L-6-v2",
                "ram_before_mb": ram_before,
                "ram_after_mb": ram_after,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved: {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
