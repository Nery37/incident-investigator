"""Phase 5 eval: root-cause accuracy of six reasoning methods on rootcause_golden.jsonl (40 new incidents).

    python -m evals.run_rootcause --limit 6       # smoke
    python -m evals.run_rootcause                 # 40 cases x 6 methods (~$0.60)

Accuracy with a 95% Wilson interval (n=40 is small: overlapping intervals mean "not shown to differ").
For self-consistency, also: accuracy when all samples agree vs when they split (is agreement a usable
confidence signal?).
"""
from __future__ import annotations

import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import typer

from evals.run_graph import RESULTS
from investigator.budget import BudgetExceeded, BudgetTracker, Ledger
from investigator.config import load_config, runs_dir
from investigator.llm import chat_model
from investigator.reasoning import METHODS, Reasoner, load_cases

LABELS = {"direct": "direct (zero-shot)", "fewshot": "few-shot, 3 fixed examples",
          "fewshot_sim": "few-shot, 3 similar past incidents", "cot": "Chain-of-Thought",
          "self_consist": "self-consistency (5 CoT samples, vote)", "ensemble": "ensemble (3 judges, vote)"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main(limit: int = 0, methods: str = ",".join(METHODS), workers: int = 6, budget_usd: float = 1.0) -> None:
    from investigator.retrieval.search import Retriever
    cases = load_cases()[: limit or None]
    chosen = tuple(m.strip() for m in methods.split(",") if m.strip())
    cfg = load_config()["budget"]
    ledger = Ledger(runs_dir() / "spend.json")
    main_llm, cheap = chat_model("main", max_tokens=700), chat_model("cheap", max_tokens=700)
    hot = chat_model("main", max_tokens=700, temperature=0.8)
    retriever = Retriever.default() if "fewshot_sim" in chosen else None
    spent = [0.0]

    def one(item):
        case, method = item
        if spent[0] >= budget_usd:
            raise BudgetExceeded(f"eval budget reached: ${spent[0]:.4f}")
        b = BudgetTracker(0.05, cfg["project_usd"], ledger, "rootcause")
        t = time.perf_counter()
        try:
            r = Reasoner(main_llm, cheap, hot, retriever, b).run(case, method)
        except BudgetExceeded:
            raise
        except Exception as e:
            return {"id": case["id"], "method": method, "error": f"{type(e).__name__}: {e}"}
        spent[0] += b.spent
        return {"id": case["id"], "method": method, "cause_ok": r.cause == case["cause"],
                "origin_ok": r.origin == case["origin"], "both_ok": r.cause == case["cause"] and r.origin == case["origin"],
                "pred": [r.cause, r.origin], "gold": [case["cause"], case["origin"]], "agreement": r.agreement,
                "votes": r.votes, "usd": round(b.spent, 6), "calls": r.calls, "seconds": round(time.perf_counter() - t, 2),
                "reasoning": r.reasoning[:600]}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(c, m) for c in cases for m in chosen]))
    errors = [r for r in rows if "error" in r]
    for r in errors:
        print("error:", r["id"], r["method"], r["error"][:200])
    rows = [r for r in rows if "error" not in r]

    lines = ["| method | root cause | origin service | both (95% CI) | $ / incident | LLM calls | p50 s |",
             "|---|---|---|---|---|---|---|"]
    for m in chosen:
        rs = [r for r in rows if r["method"] == m]
        n, k = len(rs), sum(r["both_ok"] for r in rs)
        lo, hi = wilson(k, n)
        lines.append(f"| {LABELS[m]} | {statistics.mean(r['cause_ok'] for r in rs):.2f} | "
                     f"{statistics.mean(r['origin_ok'] for r in rs):.2f} | {k / n:.2f} ({lo:.2f}-{hi:.2f}) | "
                     f"{statistics.mean(r['usd'] for r in rs):.4f} | {statistics.mean(r['calls'] for r in rs):.0f} | "
                     f"{statistics.median(r['seconds'] for r in rs):.1f} |")
    notes = []
    for m in ("self_consist", "ensemble"):
        rs = [r for r in rows if r["method"] == m]
        if rs:
            sure = [r for r in rs if r["agreement"] == 1.0]
            split = [r for r in rs if r["agreement"] < 1.0]
            acc = lambda xs: f"{statistics.mean(r['both_ok'] for r in xs):.2f}" if xs else "-"  # noqa: E731
            notes.append(f"{LABELS[m]}: all votes agree on {len(sure)}/{len(rs)} incidents (accuracy {acc(sure)}); "
                         f"split votes on {len(split)} (accuracy {acc(split)}).")
    table = "\n".join(lines)
    print(table + "\n\n" + "\n".join(notes))
    print(f"total ${spent[0]:.4f}, {len(errors)} errors")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "rootcause.md").write_text(
        "# Phase 5: reasoning methods for root cause\n\n40 new incidents (alert, notes, logs with red herrings). "
        "Model: gpt-4.1-mini (the ensemble also uses gpt-4o-mini).\n\n" + table + "\n\n" + "\n".join(notes) + "\n",
        encoding="utf-8")
    (RESULTS / "rootcause.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
