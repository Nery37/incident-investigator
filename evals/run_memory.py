"""Phase 6 eval: does long-term memory (LangGraph Store) help root-cause analysis on REPEATED incidents?

    python -m evals.run_memory            # 40 incidents x (CoT, CoT + memory), sequential (~$0.10)

The Store starts with the 60 confirmed 2025 investigations. The 40 new incidents are processed in date order;
after each one, the confirmed answer is written to the Store (a human confirmed the root cause), so a later
incident can recall an earlier 2026 one too. Accuracy is split into incidents whose (cause, origin) was seen
before and new ones: memory should help the first group and must not hurt the second.
"""
from __future__ import annotations

import json

import typer

from evals.run_graph import RESULTS
from evals.run_rootcause import wilson
from investigator.budget import BudgetTracker
from investigator.config import DATA
from investigator.datagen.generate import read_doc
from investigator.llm import chat_model
from investigator.memory import make_store, remember, seed_from_postmortems
from investigator.reasoning import Reasoner, load_cases


def main(budget_usd: float = 0.3) -> None:
    budget = BudgetTracker.from_config("memory", budget_usd)
    store = make_store()
    seed_from_postmortems(store)
    known = {(m["cause"], m["origin"]) for m, _ in (read_doc(p) for p in (DATA / "postmortems").glob("*.md"))}
    main_llm = chat_model("main", max_tokens=700)
    reasoner = Reasoner(main_llm, None, None, budget=budget, store=store)
    rows = []
    for case in sorted(load_cases(), key=lambda c: c["id"]):
        key = (case["cause"], case["origin"])
        repeated = key in known
        row = {"id": case["id"], "repeated": repeated}
        for method in ("cot", "cot_memory"):
            r = reasoner.run(case, method)
            row[method] = r.cause == case["cause"] and r.origin == case["origin"]
            row[f"{method}_pred"] = [r.cause, r.origin]
            if method == "cot_memory":
                row["recalled"] = r.reasoning
        rows.append(row)
        # the human confirms the root cause: it becomes a memory for the next incidents
        remember(store, case["id"], case["alert"] + " " + case["notes"] + " " + " ".join(case["logs"]), case["cause"],
                 case["origin"])
        known.add(key)

    lines = ["| incidents | n | CoT | CoT + long-term memory |", "|---|---|---|---|"]
    for label, rs in (("repeated (same cause and origin seen before)", [r for r in rows if r["repeated"]]),
                      ("new", [r for r in rows if not r["repeated"]]), ("all", rows)):
        cells = []
        for m in ("cot", "cot_memory"):
            k = sum(r[m] for r in rs)
            lo, hi = wilson(k, len(rs))
            cells.append(f"{k / len(rs):.2f} ({lo:.2f}-{hi:.2f})")
        lines.append(f"| {label} | {len(rs)} | " + " | ".join(cells) + " |")
    flips = [r["id"] for r in rows if r["cot_memory"] and not r["cot"]]
    hurts = [r["id"] for r in rows if r["cot"] and not r["cot_memory"]]
    table = "\n".join(lines)
    note = (f"Memory fixed {len(flips)} incidents ({', '.join(flips) or '-'}) and broke {len(hurts)} "
            f"({', '.join(hurts) or '-'}). Cost ${budget.spent:.4f}.")
    print(table + "\n\n" + note)
    (RESULTS / "memory.md").write_text("# Phase 6: long-term memory (LangGraph Store)\n\nBoth/cause+origin accuracy, "
                                       "95% Wilson intervals.\n\n" + table + "\n\n" + note + "\n", encoding="utf-8")
    (RESULTS / "memory.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
