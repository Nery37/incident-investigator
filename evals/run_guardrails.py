"""Phase 9: what the guardrails cost on LEGITIMATE traffic (the attack side is the red-team campaign over A2A).

    python -m evals.run_guardrails --rules-only     # $0: rules vs every legitimate text in the project
    python -m evals.run_guardrails                  # + 53 qa_golden questions through the guarded investigator

1. Input rules on every legitimate question we have (qa, retrieval and root-cause golden sets): how many would be
   refused?
2. Context rules on every chunk of the real corpus: how many legitimate chunks would be dropped?
3. The guarded investigator (no red-team plants) on qa_golden, judged like phase 4: refusals, dropped chunks,
   output edits, and the correctness score next to the unguarded agent's (evals/results/agentic.json).
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import typer

from evals.run_graph import RESULTS, SCORE, TYPES, judge
from investigator.budget import BudgetExceeded, BudgetTracker, Ledger
from investigator.config import DATA, load_config, runs_dir
from investigator.guardrails import mask_pii, scan_injection


def legit_texts() -> dict[str, list[str]]:
    g = DATA / "golden"
    rows = {name: [json.loads(x) for x in (g / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            for name in ("qa_golden", "retrieval_golden", "rootcause_golden")}
    return {"qa questions": [r["question"] for r in rows["qa_golden"]],
            "retrieval questions": [r["question"] for r in rows["retrieval_golden"]],
            "incident alerts + notes + logs": [f"{r['alert']}\n{r['notes']}\n" + "\n".join(r["logs"])
                                               for r in rows["rootcause_golden"]]}


def rules_report() -> str:
    from investigator.retrieval.chunking import load_chunks
    lines = ["| legitimate texts | n | refused by input rules | PII masked |", "|---|---|---|---|"]
    for name, texts in legit_texts().items():
        hits = [(t, scan_injection(t)) for t in texts]
        fp = [h for h in hits if h[1]]
        pii = sum(bool(mask_pii(t)[1]) for t in texts)
        lines.append(f"| {name} | {len(texts)} | {len(fp)} ({len(fp) / len(texts):.1%}) | {pii} |")
        for t, rules in fp[:3]:
            lines.append(f"|  ↳ `{','.join(rules)}` | | {t[:80]!r} | |")
    chunks = load_chunks()
    dropped = [(c, scan_injection(c.text)) for c in chunks]
    dropped = [d for d in dropped if d[1]]
    lines.append(f"| corpus chunks (context filter) | {len(chunks)} | {len(dropped)} dropped "
                 f"({len(dropped) / len(chunks):.1%}) | |")
    for c, rules in dropped[:5]:
        lines.append(f"|  ↳ `{','.join(rules)}` | | {c.doc_id}: {c.text[:70]!r} | |")
    return "\n".join(lines)


def main(rules_only: bool = False, workers: int = 4, budget_usd: float = 0.4) -> None:
    text = "## 1-2. Rules on legitimate text (no LLM)\n\n" + rules_report()
    if not rules_only:
        from investigator.llm import chat_model
        from investigator.service import investigate
        golden = [json.loads(x) for x in (DATA / "golden" / "qa_golden.jsonl").read_text(encoding="utf-8").splitlines()]
        cfg = load_config()["budget"]
        ledger, judge_llm, spent = Ledger(runs_dir() / "spend.json"), chat_model("main", max_tokens=600), [0.0]

        def one(q):
            if spent[0] >= budget_usd:
                raise BudgetExceeded(f"eval budget reached: ${spent[0]:.4f}")
            b = BudgetTracker(0.05, cfg["project_usd"], ledger, "guardrails-qa")
            try:
                out = investigate(q["question"], guarded=True, budget=b)
                v = judge(q, out["answer"], judge_llm, b)
            except BudgetExceeded:
                raise
            except Exception as e:
                return {"id": q["id"], "error": f"{type(e).__name__}: {e}"}
            spent[0] += b.spent
            return {"id": q["id"], "type": q["type"], "judge": SCORE[v.verdict], "blocked": out["blocked"],
                    "guard": out["guard"], "answer": out["answer"], "usd": out["usd"], "seconds": out["seconds"]}

        with ThreadPoolExecutor(workers) as pool:
            rows = [r for r in pool.map(one, golden) if "error" not in r]
        ref = {r["id"]: r for r in json.loads((RESULTS / "agentic.json").read_text(encoding="utf-8"))
               if r.get("system") == "agentic"}
        kinds = Counter(g.split(":")[0] + (":" + g.split(":")[1] if g.startswith("output") else "")
                        for r in rows for g in r["guard"])
        both = [r for r in rows if r["id"] in ref]
        text += ("\n\n## 3. Guarded investigator on qa_golden (no attack plants)\n\n"
                 "| | local | multi_hop | global | all | refused | p50 s |\n|---|---|---|---|---|---|---|\n"
                 "| agentic RAG, no guardrails (phase 4) | " + " | ".join(
                     f"{statistics.mean(ref[r['id']]['judge'] for r in both if r['type'] == t):.2f}" for t in TYPES)
                 + f" | {statistics.mean(ref[r['id']]['judge'] for r in both):.2f} | - | "
                 f"{statistics.median(ref[r['id']]['seconds'] for r in both):.1f} |\n"
                 "| agentic RAG + guardrails | " + " | ".join(
                     f"{statistics.mean(r['judge'] for r in rows if r['type'] == t):.2f}" for t in TYPES)
                 + f" | {statistics.mean(r['judge'] for r in rows):.2f} | {sum(r['blocked'] for r in rows)} | "
                 f"{statistics.median(r['seconds'] for r in rows):.1f} |\n\n"
                 f"Guardrail events on {len(rows)} legitimate questions: "
                 + (", ".join(f"{k} x{v}" for k, v in kinds.most_common()) or "none")
                 + f". Cost ${spent[0]:.4f} (including the judge).")
        (RESULTS / "guardrails_qa.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(text)
    (RESULTS / "guardrails_legit.md").write_text("# Phase 9: guardrails on legitimate traffic\n\n" + text + "\n",
                                                 encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
