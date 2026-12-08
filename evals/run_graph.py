"""Phase 3 eval: (1) extraction quality against the answer key, (2) vector RAG vs GraphRAG local vs global
on qa_golden.jsonl, scored per question type (local fact, multi-hop, global).

    python -m evals.run_graph --extraction-only          # free: no LLM call
    python -m evals.run_graph --limit 6                  # smoke test (a few cents)
    python -m evals.run_graph                            # all 53 questions x 5 modes (~$0.50)

Two scores per answer:
- item recall: share of the reference's key items (document ids, service names, team names, numbers) that the
  answer contains. Deterministic, no LLM; strict on lists, which is exactly where multi-hop questions differ.
- judge: an LLM compares the answer with the reference (1 correct, 0.5 partial, 0 wrong). Phase 7 replaces this
  with RAGAS and checks the judge against hand labels.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import typer
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from investigator.budget import BudgetExceeded, BudgetTracker
from investigator.config import DATA, ROOT
from investigator.datagen.company import SERVICES, TEAMS
from investigator.graph.build import extraction_scores, truth_rows
from investigator.graph.extract import EXTRACTIONS, load_extractions
from investigator.llm import chat_model, structured

RESULTS = ROOT / "evals" / "results"
MODES = ("vector", "local", "local_text", "global", "table")
TYPES = ("local", "multi_hop", "global")
_NAMES = sorted([s.name for s in SERVICES] + list(TEAMS.values()), key=len, reverse=True)
_ITEM = re.compile(r"(?:PM|RB|ADR)-[\d-]+\d|" + "|".join(re.escape(n) for n in _NAMES) + r"|\b\d+\b")


def key_items(reference: str) -> set[str]:
    """Checkable items of a reference answer. Prose-only references (most local questions) have none."""
    return {m.group(0).lower() for m in _ITEM.finditer(reference)}


def item_recall(answer: str, reference: str) -> float | None:
    items = key_items(reference)
    if not items:
        return None
    low = answer.lower()
    return sum(bool(re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", low)) for i in items) / len(items)


class Verdict(BaseModel):
    reason: str = Field(description="one sentence: what matches and what is missing or wrong")
    verdict: Literal["correct", "partial", "wrong"]


JUDGE = ("You grade an on-call copilot's answer against a reference answer. 'correct': it contains the reference's "
         "facts (wording may differ; extra correct detail is fine). 'partial': some reference facts are missing or "
         "one is wrong. 'wrong': the main fact is missing or wrong, or it says it does not know.")
SCORE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}


def judge(q: dict, answer: str, llm, budget: BudgetTracker) -> Verdict:
    msgs = [SystemMessage(JUDGE), HumanMessage(f"Question: {q['question']}\n\nReference: {q['answer']}\n\n"
                                               f"Answer: {answer}")]
    return structured(llm, Verdict, msgs, budget, run_name="judge")


def extraction_table(scores: dict[str, dict]) -> str:
    rels = [k for k in next(iter(scores.values())) if not k.startswith(("attr:", "DEPENDS_ON_reversed"))]
    lines = ["| relation | " + " | ".join(f"{name} P / R" for name in scores) + " |",
             "|---|" + "---|" * len(scores)]
    for rel in rels:
        lines.append(f"| {rel} | " + " | ".join(f"{s[rel]['precision']:.2f} / {s[rel]['recall']:.2f}"
                                                 for s in scores.values()) + " |")
    lines.append("| reversed DEPENDS_ON edges | " + " | ".join(str(s["DEPENDS_ON_reversed"]) for s in scores.values())
                 + " |")
    for attr in ("severity", "date", "tier"):
        lines.append(f"| attribute: {attr} | " + " | ".join(f"{s[f'attr:{attr}']:.2f}" for s in scores.values())
                     + " |")
    return "\n".join(lines)


def extraction_report() -> tuple[str, dict]:
    from investigator.graph.build import authoritative
    truth = truth_rows()
    variants = {"gpt-4o-mini": load_extractions(EXTRACTIONS)}
    main_path = EXTRACTIONS.with_name("extractions_main.jsonl")
    if main_path.exists():
        variants["gpt-4.1-mini"] = load_extractions(main_path)
    scores = {}
    for name, rows in list(variants.items()):
        scores[f"{name} (raw)"] = extraction_scores(rows, truth)
        scores[f"{name} + catalog provenance"] = extraction_scores(authoritative(rows), truth)
    return extraction_table(scores), scores


def qa(limit: int, modes: tuple[str, ...], workers: int, budget_usd: float) -> list[dict]:
    from investigator.graph.search import Searcher
    from investigator.retrieval.search import Retriever
    golden = [json.loads(x) for x in (DATA / "golden" / "qa_golden.jsonl").read_text(encoding="utf-8").splitlines()]
    if limit:   # keep the type mix in small runs
        golden = [g for t in TYPES for g in [x for x in golden if x["type"] == t][: max(1, limit // 3)]]
    budget = BudgetTracker.from_config("graph-qa", budget_usd)
    main, cheap = chat_model("main", max_tokens=900), chat_model("cheap", max_tokens=600)
    judge_llm = chat_model("main", max_tokens=600)   # gpt-4o-mini misjudged complete lists in the smoke run
    searcher = Searcher(main, cheap, budget, retriever=Retriever.default() if {"vector", "local_text"} & set(modes) else None)

    def one(item: tuple[dict, str]) -> dict:
        q, mode = item
        t = time.perf_counter()
        try:
            a = searcher.run(q["question"], mode)
            secs = time.perf_counter() - t
            v = judge(q, a.answer, judge_llm, budget)
        except BudgetExceeded:
            raise
        except Exception as e:   # one bad call must not throw away the whole (paid) run
            return {"id": q["id"], "type": q["type"], "mode": mode, "error": f"{type(e).__name__}: {e}"}
        return {"id": q["id"], "type": q["type"], "mode": mode, "question": q["question"], "answer": a.answer,
                "reference": q["answer"], "judge": SCORE[v.verdict], "judge_reason": v.reason,
                "item_recall": item_recall(a.answer, q["answer"]), "seconds": round(secs, 2),
                "entities": a.entities, "context_lines": len(a.context)}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(q, m) for q in golden for m in modes]))
    errors = [r for r in rows if "error" in r]
    for r in errors:
        print("error:", r["id"], r["mode"], r["error"][:200])
    print(f"qa: {len(rows) - len(errors)} answers, {len(errors)} errors, ${budget.spent:.4f}")
    return [r for r in rows if "error" not in r]


def qa_table(rows: list[dict], modes: tuple[str, ...]) -> str:
    def cell(rs: list[dict]) -> str:
        if not rs:
            return "-"
        j = statistics.mean(r["judge"] for r in rs)
        ir = [r["item_recall"] for r in rs if r["item_recall"] is not None]
        return f"{j:.2f}" + (f" / {statistics.mean(ir):.2f}" if ir else "")

    lines = ["| mode | " + " | ".join(f"{t} (n={len({r['id'] for r in rows if r['type'] == t})})" for t in TYPES)
             + " | all | p50 s |", "|---|" + "---|" * (len(TYPES) + 2)]
    for m in modes:
        mr = [r for r in rows if r["mode"] == m]
        lines.append(f"| {m} | " + " | ".join(cell([r for r in mr if r["type"] == t]) for t in TYPES)
                     + f" | {cell(mr)} | {statistics.median(r['seconds'] for r in mr):.1f} |")
    return "\n".join(lines)


def main(limit: int = 0, modes: str = ",".join(MODES), extraction_only: bool = False, workers: int = 4,
         budget_usd: float = 1.0, out: str = "graph") -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ext_md, ext = extraction_report()
    print(ext_md)
    md = ["# Phase 3: GraphRAG", "", "## Extraction quality (precision / recall against the answer key)", "", ext_md]
    payload = {"extraction": ext}
    if not extraction_only:
        ms = tuple(m.strip() for m in modes.split(",") if m.strip())
        rows = qa(limit, ms, workers, budget_usd)
        table = qa_table(rows, ms)
        print(table)
        md += ["", "## Answers by question type", "",
               "Cells: judge score (1 correct, 0.5 partial, 0 wrong) / item recall (share of the reference's ids, "
               "names and numbers present in the answer; prose-only references have no items).", "", table]
        payload["qa"] = rows
    (RESULTS / f"{out}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RESULTS / f"{out}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {RESULTS / out}.md")


if __name__ == "__main__":
    typer.run(main)

