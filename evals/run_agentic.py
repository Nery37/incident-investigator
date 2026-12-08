"""Phase 4 eval: fixed RAG vs the best fixed GraphRAG mode vs agentic RAG, on qa_golden.jsonl.

    python -m evals.run_agentic --limit 6     # smoke (a few cents)
    python -m evals.run_agentic               # 53 questions x 3 systems (~$0.30)

Quality (same judge and item recall as phase 3) AND what it costs: dollars, LLM calls and seconds per question,
plus how often the agent retried. "Agentic is better" only counts if it is worth what it costs.
"""
from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import typer

from evals.run_graph import RESULTS, SCORE, TYPES, item_recall, judge
from investigator.budget import BudgetExceeded, BudgetTracker, Ledger
from investigator.config import DATA, load_config, runs_dir
from investigator.llm import chat_model

SYSTEMS = ("fixed_rag", "graph_local_text", "agentic")
LABELS = {"fixed_rag": "fixed RAG (hybrid top 8)", "graph_local_text": "fixed GraphRAG (local + text)",
          "agentic": "agentic RAG (plan, tools, grade, retry)"}


def main(limit: int = 0, systems: str = ",".join(SYSTEMS), workers: int = 4, budget_usd: float = 1.0) -> None:
    from investigator.agentic.graph import Agent
    from investigator.graph.search import GraphIndex, Searcher
    from investigator.retrieval.search import Retriever

    golden = [json.loads(x) for x in (DATA / "golden" / "qa_golden.jsonl").read_text(encoding="utf-8").splitlines()]
    if limit:
        golden = [g for t in TYPES for g in [x for x in golden if x["type"] == t][: max(1, limit // 3)]]
    chosen = tuple(s.strip() for s in systems.split(",") if s.strip())
    cfg = load_config()["budget"]
    ledger = Ledger(runs_dir() / "spend.json")                  # one ledger object: one lock for all threads
    total = BudgetTracker(budget_usd, cfg["project_usd"], None, "agentic-qa")
    main_llm, cheap = chat_model("main", max_tokens=900), chat_model("cheap", max_tokens=700)
    judge_llm = chat_model("main", max_tokens=600)
    retriever, index = Retriever.default(), GraphIndex()

    def one(item: tuple[dict, str]) -> dict:
        q, system = item
        total.check()
        b = BudgetTracker(0.05, cfg["project_usd"], ledger, "agentic-qa")   # per question: its own cost and calls
        t = time.perf_counter()
        try:
            retries = 0
            if system == "agentic":
                out = Agent(main_llm, cheap, retriever, index, b).run(q["question"])
                answer, retries, trace = out["answer"], out.get("retries", 0), out.get("trace", [])
            else:
                s = Searcher(main_llm, cheap, b, retriever=retriever, index=index, reports=[])
                answer = s.run(q["question"], "vector" if system == "fixed_rag" else "local_text").answer
                trace = []
            secs, cost, calls = time.perf_counter() - t, b.spent, b.calls
            v = judge(q, answer, judge_llm, b)
        except BudgetExceeded:
            raise
        except Exception as e:
            return {"id": q["id"], "type": q["type"], "system": system, "error": f"{type(e).__name__}: {e}"}
        total.spent += b.spent
        return {"id": q["id"], "type": q["type"], "system": system, "answer": answer, "reference": q["answer"],
                "judge": SCORE[v.verdict], "judge_reason": v.reason, "item_recall": item_recall(answer, q["answer"]),
                "seconds": round(secs, 2), "usd": round(cost, 6), "llm_calls": calls, "retries": retries,
                "trace": trace}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(q, s) for q in golden for s in chosen]))
    errors = [r for r in rows if "error" in r]
    for r in errors:
        print("error:", r["id"], r["system"], r["error"][:200])
    rows = [r for r in rows if "error" not in r]

    lines = ["| system | " + " | ".join(f"{t} (n={len({r['id'] for r in rows if r['type'] == t})})" for t in TYPES)
             + " | all | item recall | $ / question | LLM calls | p50 s | p95 s |", "|---|" + "---|" * (len(TYPES) + 7)]
    for s in chosen:
        rs = [r for r in rows if r["system"] == s]
        by_type = [statistics.mean(r["judge"] for r in rs if r["type"] == t) if any(r["type"] == t for r in rs)
                   else float("nan") for t in TYPES]
        ir = [r["item_recall"] for r in rs if r["item_recall"] is not None]
        secs = sorted(r["seconds"] for r in rs)
        lines.append(f"| {LABELS[s]} | " + " | ".join(f"{x:.2f}" for x in by_type)
                     + f" | {statistics.mean(r['judge'] for r in rs):.2f} | {statistics.mean(ir):.2f} | "
                     f"{statistics.mean(r['usd'] for r in rs):.4f} | {statistics.mean(r['llm_calls'] for r in rs):.1f}"
                     f" | {statistics.median(secs):.1f} | {secs[int(0.95 * (len(secs) - 1))]:.1f} |")
    agent = [r for r in rows if r["system"] == "agentic"]
    extra = ""
    if agent:
        retried = sum(r["retries"] > 0 for r in agent)
        extra = (f"\n\nThe agent retried (rewrite + new retrieval) on {retried} of {len(agent)} questions. "
                 "Judge: gpt-4.1-mini; costs exclude the judge.")
    table = "\n".join(lines)
    print(table + extra)
    print(f"total ${total.spent:.4f} (including the judge), {len(errors)} errors")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "agentic.md").write_text("# Phase 4: agentic RAG\n\nJudge score by question type (1 correct, 0.5 "
                                        "partial, 0 wrong).\n\n" + table + extra + "\n", encoding="utf-8")
    (RESULTS / "agentic.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
