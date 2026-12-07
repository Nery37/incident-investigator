"""Retrieval ablation on retrieval_golden.jsonl: same index, six strategies, doc-level metrics. No LLM, no cost.

    python -m evals.run_retrieval              # all 80 questions, all modes
    python -m evals.run_retrieval --limit 20 --modes bm25,hybrid
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import typer

from investigator.config import DATA, ROOT
from investigator.retrieval.search import MODES, Retriever, unique_docs

RESULTS = ROOT / "evals" / "results"
LABELS = {"bm25": "BM25 only", "dense": "dense only", "colbert": "ColBERT only (full scan)",
          "hybrid": "hybrid (RRF)", "hybrid_cross": "hybrid + cross-encoder",
          "hybrid_colbert": "hybrid + ColBERT rerank", "hybrid_cross_rrf": "hybrid + cross-encoder as a vote (RRF)",
          "hybrid_colbert_rrf": "hybrid + ColBERT as a vote (RRF)"}


def recall_at(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    return next((1 / i for i, d in enumerate(ranked[:k], 1) if d in relevant), 0.0)


def ndcg(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal


def evaluate(retriever: Retriever, golden: list[dict], mode: str) -> dict:
    retriever.search(golden[0]["question"], mode)  # warm-up: model load is not query latency
    rows, lat = [], []
    for g in golden:
        t = time.perf_counter()
        hits = retriever.search(g["question"], mode, limit=30)
        lat.append((time.perf_counter() - t) * 1000)
        ranked, rel = unique_docs(hits), set(g["relevant"])
        rows.append({"id": g["id"], "style": g["style"], "r1": recall_at(ranked, rel, 1),
                     "r5": recall_at(ranked, rel, 5), "mrr": mrr(ranked, rel), "ndcg": ndcg(ranked, rel),
                     "top3": ranked[:3]})
    mean = lambda key, rs=rows: round(statistics.mean(r[key] for r in rs), 3)  # noqa: E731
    by_style = {s: mean("r5", [r for r in rows if r["style"] == s]) for s in sorted({r["style"] for r in rows})}
    return {"mode": mode, "n": len(rows), "recall@1": mean("r1"), "recall@5": mean("r5"), "mrr@10": mean("mrr"),
            "ndcg@10": mean("ndcg"), "p50_ms": round(statistics.median(lat), 1),
            "p95_ms": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 1), "recall@5_by_style": by_style,
            "rows": rows}


def table(results: list[dict]) -> str:
    styles = sorted({s for r in results for s in r["recall@5_by_style"]})
    head = ("| strategy | recall@1 | recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | "
            + " | ".join(f"recall@5 {s}" for s in styles) + " |")
    sep = "|" + "---|" * (7 + len(styles))
    lines = [head, sep]
    for r in results:
        lines.append(f"| {LABELS[r['mode']]} | {r['recall@1']:.3f} | {r['recall@5']:.3f} | {r['mrr@10']:.3f} | "
                     f"{r['ndcg@10']:.3f} | {r['p50_ms']} | {r['p95_ms']} | "
                     + " | ".join(f"{r['recall@5_by_style'].get(s, 0):.3f}" for s in styles) + " |")
    return "\n".join(lines)


def main(limit: int = 0, modes: str = ",".join(MODES), out: Path = RESULTS / "retrieval",
         cross_model: str = "", candidates: int = 0) -> None:
    """--cross-model swaps the cross-encoder (e.g. BAAI/bge-reranker-base) without touching config.yaml."""
    golden = [json.loads(line) for line in (DATA / "golden" / "retrieval_golden.jsonl").read_text("utf-8").splitlines()]
    golden = golden[:limit] if limit else golden
    retriever = Retriever.default()
    if candidates:
        retriever.candidates = candidates
    if cross_model:
        retriever.enc.cfg = {**retriever.enc.cfg, "cross_encoder": cross_model}
        tag = cross_model.split("/")[-1] + (f", top {candidates}" if candidates else "")
        LABELS["hybrid_cross"] = f"hybrid + {tag}"
        LABELS["hybrid_cross_rrf"] = f"hybrid + {tag} as a vote (RRF)"
    results = []
    for mode in modes.split(","):
        r = evaluate(retriever, golden, mode)
        print(f"{mode:15s} recall@5={r['recall@5']:.3f} mrr={r['mrr@10']:.3f} p50={r['p50_ms']}ms")
        results.append(r)
    md = (f"# Retrieval ablation\n\n{len(golden)} questions from `data/golden/retrieval_golden.jsonl`, "
          f"metrics at document level, latency on CPU (embedded Qdrant).\n\n{table(results)}\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n" + table(results))


if __name__ == "__main__":
    typer.run(main)
