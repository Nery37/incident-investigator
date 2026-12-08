"""Phase 7: RAGAS on qa_golden, per system and per question type, and a check of RAGAS itself.

    python -m evals.run_ragas --limit 6 --systems fixed_rag      # smoke / CI (~$0.03)
    python -m evals.run_ragas                                    # 53 questions x 4 systems (~$1.70)
    python -m evals.run_ragas --rescore                          # score the cached answers again (RAGAS cost only, ~$1.30)

Two stages. `generate` runs each system and caches question, answer and retrieved contexts in runs/ragas_answers.json.
`score` runs four RAGAS metrics on every cached sample with gpt-4o-mini as the evaluator LLM:
- faithfulness: share of the answer's claims supported by the retrieved contexts (hallucination check)
- answer_relevancy: does the answer address the question (questions generated back from the answer, embedding
  similarity with the real one; local bge-small embeddings, no API cost)
- context_precision (with reference): are the useful contexts ranked first
- context_recall: share of the reference answer's claims found in the contexts

RAGAS is an LLM grading another LLM, so it is checked too: context_recall against the gold source documents
(computed in code), and every metric against the correctness judge of phases 3-4.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import typer

from evals.run_graph import RESULTS, SCORE, TYPES, judge
from investigator.budget import BudgetExceeded, BudgetTracker, Ledger, Usage
from investigator.config import DATA, load_config, runs_dir

SYSTEMS = ("fixed_rag", "graph_local_text", "agentic", "multi_agent")
LABELS = {"fixed_rag": "fixed RAG (hybrid top 8)", "graph_local_text": "GraphRAG local + text",
          "agentic": "agentic RAG", "multi_agent": "supervisor + specialists"}
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
CACHE = "ragas_answers.json"
FACT_BLOCK, MAX_CONTEXTS = 30, 16


def as_contexts(items: list[str]) -> list[str]:
    """Same granularity for every system: a document chunk ("[ID] text") is one context; graph facts and count
    lines are grouped in blocks of 30 lines. Capped at 16 contexts (context_precision makes one LLM call per
    context); the overflow is merged into the last one, so faithfulness still sees all the evidence."""
    out, block = [], []
    for x in items:
        if x.startswith("[") and "] " in x[:40]:
            if block:
                out.append("\n".join(block))
                block = []
            out.append(x)
        elif x.strip() and x.strip() != "Graph facts:":
            block.append(x)
            if len(block) == FACT_BLOCK:
                out.append("\n".join(block))
                block = []
    if block:
        out.append("\n".join(block))
    if len(out) > MAX_CONTEXTS:
        out = out[: MAX_CONTEXTS - 1] + ["\n".join(out[MAX_CONTEXTS - 1:])]
    return out or ["(nothing was retrieved)"]


def doc_recall(contexts: list[str], sources: list[str]) -> float:
    """Ground truth for context recall: share of the question's source documents present in the contexts."""
    text = "\n".join(contexts)
    return sum(s in text for s in sources) / len(sources) if sources else 1.0


# ---------- stage 1: answers + contexts ----------

def generate(golden: list[dict], systems: tuple[str, ...], workers: int, budget_usd: float) -> list[dict]:
    from investigator.agentic.graph import Agent, evidence_items
    from investigator.agents.supervisor import Supervisor
    from investigator.graph.search import GraphIndex, Searcher
    from investigator.llm import chat_model
    from investigator.reasoning import Reasoner
    from investigator.retrieval.search import Retriever

    cfg = load_config()["budget"]
    ledger = Ledger(runs_dir() / "spend.json")
    main_llm, cheap = chat_model("main", max_tokens=900), chat_model("cheap", max_tokens=700)
    judge_llm = chat_model("main", max_tokens=600)
    retriever, index = Retriever.default(), GraphIndex()
    spent = [0.0]

    def one(item):
        q, system = item
        if spent[0] >= budget_usd:
            raise BudgetExceeded(f"generation budget reached: ${spent[0]:.4f}")
        b = BudgetTracker(0.08, cfg["project_usd"], ledger, "ragas-gen")
        t = time.perf_counter()
        try:
            if system in ("fixed_rag", "graph_local_text"):
                s = Searcher(main_llm, cheap, b, retriever=retriever, index=index, reports=[])
                a = s.run(q["question"], "vector" if system == "fixed_rag" else "local_text")
                answer, items = a.answer, a.context
            elif system == "agentic":
                out = Agent(main_llm, cheap, retriever, index, b).run(q["question"])
                answer, items = out["answer"], evidence_items(out)
            else:
                agent = Agent(main_llm, cheap, retriever, index, b)
                sup = Supervisor(main_llm, cheap, agent, Reasoner(main_llm, cheap, None, budget=b), None, b)
                out = sup.run(q["question"], thread_id=f"{q['id']}-ragas", approve=[])
                answer, items = out["answer"], out.get("contexts", [])
            secs = time.perf_counter() - t
            v = judge(q, answer, judge_llm, b)
        except BudgetExceeded:
            raise
        except Exception as e:
            return {"id": q["id"], "system": system, "error": f"{type(e).__name__}: {e}"}
        spent[0] += b.spent
        ctx = as_contexts(items)
        return {"id": q["id"], "type": q["type"], "system": system, "question": q["question"],
                "reference": q["answer"], "sources": q.get("sources", []), "answer": answer, "contexts": ctx,
                "doc_recall": doc_recall(ctx, q.get("sources", [])), "judge": SCORE[v.verdict],
                "seconds": round(secs, 2), "usd": round(b.spent, 6)}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(q, s) for q in golden for s in systems]))
    for r in rows:
        if "error" in r:
            print("error:", r["id"], r["system"], r["error"][:200])
    print(f"generation: ${spent[0]:.4f}")
    return [r for r in rows if "error" not in r]


# ---------- stage 2: RAGAS ----------

class RagasScorer:
    """RAGAS 0.4 metrics on an AsyncOpenAI client whose HTTP hook reads `usage` from every response, so the
    evaluator's tokens go to the same budget (and hard cap) as everything else."""

    def __init__(self, budget: BudgetTracker, concurrency: int = 6):
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        import httpx
        from openai import AsyncOpenAI
        from ragas.embeddings.base import BaseRagasEmbedding
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )

        from investigator.retrieval.encoders import Encoders

        model = load_config()["models"]["cheap"]
        self.budget, self.sem = budget, asyncio.Semaphore(concurrency)

        async def on_response(resp):
            await resp.aread()
            try:
                u = resp.json().get("usage") or {}
            except ValueError:
                return
            budget.add(Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), model))

        client = AsyncOpenAI(http_client=httpx.AsyncClient(event_hooks={"response": [on_response]}, timeout=120),
                             max_retries=3)
        llm = llm_factory(model, client=client, max_tokens=3000)
        enc = Encoders()

        class LocalEmbeddings(BaseRagasEmbedding):             # bge-small via fastembed: free, offline
            def embed_text(self, text: str, **kw) -> list[float]:
                return enc.dense_query(text)

            async def aembed_text(self, text: str, **kw) -> list[float]:
                return enc.dense_query(text)

        self.faith = Faithfulness(llm=llm)
        self.relevancy = AnswerRelevancy(llm=llm, embeddings=LocalEmbeddings())
        self.precision = ContextPrecisionWithReference(llm=llm)
        self.recall = ContextRecall(llm=llm)

    async def score(self, r: dict) -> dict:
        q, a, ctx, ref = r["question"], r["answer"], r["contexts"], r["reference"]
        calls = {"faithfulness": self.faith.ascore(user_input=q, response=a, retrieved_contexts=ctx),
                 "answer_relevancy": self.relevancy.ascore(user_input=q, response=a),
                 "context_precision": self.precision.ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
                 "context_recall": self.recall.ascore(user_input=q, retrieved_contexts=ctx, reference=ref)}
        async with self.sem:
            try:
                self.budget.check()
            except BudgetExceeded:              # stop cleanly: what was scored so far is still saved
                for c in calls.values():
                    c.close()
                return r | {"skipped": True}
            outs = await asyncio.gather(*calls.values(), return_exceptions=True)
        scores = {}
        for name, o in zip(calls, outs, strict=True):
            scores[name] = None if isinstance(o, BaseException) else round(float(o.value), 4)
            if isinstance(o, BaseException):
                scores[f"{name}_error"] = f"{type(o).__name__}: {str(o)[:160]}"
        return r | scores

    def run(self, rows: list[dict]) -> list[dict]:
        async def all_():
            return await asyncio.gather(*(self.score(r) for r in rows))
        return asyncio.run(all_())


# ---------- report ----------

def _mean(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{statistics.mean(xs):.2f}" if xs else "-"


def _spearman(xs, ys) -> str:
    pairs = [(x, y) for x, y in zip(xs, ys, strict=True) if x is not None and y is not None]
    if len(pairs) < 5 or len({p[0] for p in pairs}) < 2 or len({p[1] for p in pairs}) < 2:
        return "-"
    return f"{statistics.correlation([p[0] for p in pairs], [p[1] for p in pairs], method='ranked'):.2f}"


def report(rows: list[dict], systems: tuple[str, ...]) -> str:
    out = ["## Per system (all questions)", "",
           "| system | " + " | ".join(METRICS) + " | judge (correctness) | doc recall (code) | n |",
           "|---|" + "---|" * (len(METRICS) + 3)]
    for s in systems:
        rs = [r for r in rows if r["system"] == s]
        if rs:
            out.append(f"| {LABELS[s]} | " + " | ".join(_mean(r.get(m) for r in rs) for m in METRICS) +
                       f" | {_mean(r['judge'] for r in rs)} | {_mean(r['doc_recall'] for r in rs)} | {len(rs)} |")
    for m in ("faithfulness", "context_recall"):
        out += ["", f"## {m} by question type", "", "| system | " + " | ".join(TYPES) + " |",
                "|---|" + "---|" * len(TYPES)]
        for s in systems:
            rs = [r for r in rows if r["system"] == s]
            if rs:
                out.append(f"| {LABELS[s]} | " + " | ".join(_mean(r.get(m) for r in rs if r["type"] == t)
                                                         for t in TYPES) + " |")
    out += ["", "## Does RAGAS agree with the ground truth? (Spearman rank correlation, all samples)", "",
            "| RAGAS metric | vs doc recall (code) | vs correctness judge |", "|---|---|---|"]
    for m in METRICS:
        xs = [r.get(m) for r in rows]
        out.append(f"| {m} | {_spearman(xs, [r['doc_recall'] for r in rows])} | "
                   f"{_spearman(xs, [r['judge'] for r in rows])} |")
    failed = sum(r.get(m) is None for r in rows for m in METRICS)
    out += ["", f"{failed} metric calls failed out of {len(rows) * len(METRICS)}."]
    return "\n".join(out)


# CI regression gate: floors well under the full run (agentic: faithfulness 0.96, context_recall 0.86), because
# the CI subset is small (6 questions) and noisy. It catches breakage (retrieval returning nothing, answers that
# ignore the context), not 2-point drifts.
GATE = {"faithfulness": 0.80, "context_recall": 0.60}


def check_gate(rows: list[dict], floors: dict[str, float] = GATE) -> list[str]:
    out = []
    for m, floor in floors.items():
        xs = [r[m] for r in rows if r.get(m) is not None]
        if not xs:
            out.append(f"{m}: no scores")
        elif statistics.mean(xs) < floor:
            out.append(f"{m} {statistics.mean(xs):.2f} < {floor}")
    return out


def main(limit: int = 0, systems: str = ",".join(SYSTEMS), workers: int = 4, gen_usd: float = 0.8,
         score_usd: float = 1.5, rescore: bool = False, gate: bool = False) -> None:
    """Measured: about $0.002 per answer to generate and $0.006 per sample to score (context_precision makes one
    call per context, each carrying RAGAS's own ~1.5k-token prompt)."""
    chosen = tuple(s.strip() for s in systems.split(",") if s.strip())
    cache = runs_dir() / CACHE
    golden = [json.loads(x) for x in (DATA / "golden" / "qa_golden.jsonl").read_text(encoding="utf-8").splitlines()]
    if limit:
        golden = [g for t in TYPES for g in [x for x in golden if x["type"] == t][: max(1, limit // 3)]]
    if rescore:
        ids = {g["id"] for g in golden}
        rows = [r for r in json.loads(cache.read_text(encoding="utf-8")) if r["system"] in chosen and r["id"] in ids]
    else:
        rows = generate(golden, chosen, workers, gen_usd)
        if not limit:
            cache.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    cfg = load_config()["budget"]
    b = BudgetTracker(score_usd, cfg["project_usd"], Ledger(runs_dir() / "spend.json"), "ragas-score")
    t = time.perf_counter()
    rows = RagasScorer(b).run(rows)
    skipped = sum(r.pop("skipped", False) for r in rows)
    if skipped:
        print(f"budget reached: {skipped} samples not scored")
    rows = [r for r in rows if "faithfulness" in r]
    print(f"RAGAS: ${b.spent:.4f} in {b.calls} calls, {time.perf_counter() - t:.0f} s")
    text = report(rows, chosen)
    print(text)
    out = "ragas" if not limit else "ragas_smoke"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{out}.md").write_text(f"# Phase 7: RAGAS\n\nEvaluator LLM: gpt-4o-mini. {len(rows)} samples.\n\n"
                                       + text + "\n", encoding="utf-8")
    (RESULTS / f"{out}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    if gate:
        failures = check_gate(rows)
        for f in failures:
            print("GATE FAILED:", f)
        if failures:
            raise typer.Exit(1)
        print("gate passed")


if __name__ == "__main__":
    typer.run(main)
