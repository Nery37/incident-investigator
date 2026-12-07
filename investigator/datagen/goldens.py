"""The three golden sets. Ground truth comes from the code-drawn facts, never from an LLM's opinion.

    python -m investigator.datagen.goldens

- retrieval_golden.jsonl: question -> the document ids that answer it (LLM writes the question from one doc).
- qa_golden.jsonl: question -> reference answer, typed local / multi_hop / global. Multi-hop and global
  answers are computed from the facts in code.
- rootcause_golden.jsonl: a NEW incident (alert + logs, cause not named) -> the exact cause and origin service.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import typer
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from investigator.budget import BudgetTracker
from investigator.config import DATA
from investigator.datagen.company import BY_NAME, TEAMS, dependents
from investigator.datagen.generate import STYLE, read_doc
from investigator.datagen.incidents import ROOT_CAUSES, IncidentFacts, sample_incidents
from investigator.llm import chat_model, structured

GOLDEN = DATA / "golden"
SEED = 11


def corpus() -> dict[str, tuple[dict, str]]:
    docs = {}
    for folder in ("postmortems", "runbooks", "adrs", "services"):
        for p in sorted((DATA / folder).glob("*.md")):
            meta, body = read_doc(p)
            docs[meta["id"]] = (meta, body)
    return docs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ---------- retrieval ----------

class Question(BaseModel):
    question: str = Field(description="the question an on-call engineer would type")


STYLES = {
    "natural": "Ask in natural language about something specific to THIS document (a detail, number, step or "
               "decision that other documents would not have). Paraphrase: do not copy the title.",
    "keyword": "Ask a short, search-box style question that contains an exact identifier from the document "
               "(an error string, a config key, a command, an alert name or the document id).",
    "pt": "Ask in Brazilian Portuguese, in natural language, about something specific to THIS document. "
          "Keep technical names (services, errors) as they are.",
}


def retrieval_golden(budget: BudgetTracker, n: int = 80) -> list[dict]:
    docs = corpus()
    rng = random.Random(SEED)
    by_type: dict[str, list[str]] = {}
    for doc_id, (meta, _) in docs.items():
        by_type.setdefault(meta["type"], []).append(doc_id)
    quota = {"postmortem": 40, "runbook": 24, "adr": 10, "service": 6}
    picks = [d for t, k in quota.items() for d in rng.sample(by_type[t], min(k, len(by_type[t])))][:n]
    styles = ["natural"] * 5 + ["keyword"] * 3 + ["pt"] * 2
    llm = chat_model("main", max_tokens=200, temperature=0.7)

    def one(item):
        i, doc_id = item
        meta, body = docs[doc_id]
        style = styles[i % len(styles)]
        q = structured(llm, Question, [SystemMessage("You create evaluation questions for a search system."),
                                       HumanMessage(f"{STYLES[style]}\n\nDocument {doc_id}:\n{body[:3500]}")],
                       budget, run_name="golden.retrieval")
        return {"id": f"R{i + 1:03d}", "question": q.question, "relevant": [doc_id], "style": style,
                "doc_type": meta["type"]}

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(one, enumerate(picks)))


SYMPTOM = ("You are the on-call engineer and this incident is happening again right now. Write the question you "
           "would type into the search box: describe what you SEE (symptoms, which service is alerting, roughly "
           "when). Do NOT use the root cause name, the exact log line or error string, config keys or the "
           "document id. One or two sentences.")


def retrieval_symptom(budget: BudgetTracker, start: int, n: int = 30) -> list[dict]:
    """Harder retrieval questions: how on-call really asks. No identifiers copied from the document, so exact-word
    matching alone cannot solve them."""
    docs = corpus()
    rng = random.Random(SEED + 3)
    ids = rng.sample(sorted(d for d, (m, _) in docs.items() if m["type"] == "postmortem"), n)
    llm = chat_model("main", max_tokens=200, temperature=0.7)

    def one(item):
        i, doc_id = item
        meta, body = docs[doc_id]
        q = structured(llm, Question, [SystemMessage("You create evaluation questions for a search system."),
                                       HumanMessage(f"{SYMPTOM}\n\nIncident report {doc_id}:\n{body[:3500]}")],
                       budget, run_name="golden.retrieval_symptom")
        return {"id": f"R{start + i:03d}", "question": q.question, "relevant": [doc_id], "style": "symptom",
                "doc_type": meta["type"]}

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(one, enumerate(ids)))


# ---------- QA ----------

class QA(BaseModel):
    question: str
    answer: str = Field(description="short reference answer, 1-3 sentences, only facts from the document")


def qa_local(budget: BudgetTracker, docs: dict, n: int = 25) -> list[dict]:
    rng = random.Random(SEED + 1)
    ids = [d for d, (m, _) in docs.items() if m["type"] in ("postmortem", "runbook", "adr")]
    llm = chat_model("main", max_tokens=300, temperature=0.5)

    def one(doc_id):
        q = structured(llm, QA, [SystemMessage("You create question/answer pairs to evaluate a RAG system."),
                                 HumanMessage("Write one question an on-call engineer could ask whose answer is in "
                                              f"this document, and its reference answer.\n\n{docs[doc_id][1][:3500]}")],
                       budget, run_name="golden.qa_local")
        return {"question": q.question, "answer": q.answer, "type": "local", "sources": [doc_id]}

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(one, rng.sample(ids, n)))


def qa_multi_hop(incidents: list[IncidentFacts], runbooks: list[dict]) -> list[dict]:
    rng = random.Random(SEED + 2)
    out = []
    # 1) which incidents degraded a service (many postmortems)
    hit = Counter(a for f in incidents for a in f.affected)
    for svc, _ in hit.most_common(6):
        rows = [f for f in incidents if svc in f.affected]
        ans = "; ".join(f"{f.id} ({ROOT_CAUSES[f.cause][0].title} in {f.origin})" for f in rows)
        out.append({"question": f"Which past incidents degraded {svc}, and what caused each one?",
                    "answer": ans, "type": "multi_hop", "sources": [f.id for f in rows]})
    # 2) incident -> owner of origin -> runbook for that failure
    rb_index = {(r["service"], r["cause"]): r["id"] for r in runbooks}
    for f in rng.sample([f for f in incidents if (f.origin, f.cause) in rb_index], 7):
        rb = rb_index[(f.origin, f.cause)]
        out.append({"question": f"Which team owns the service where {f.id} started, and which runbook covers that failure?",
                    "answer": f"{f.id} started in {f.origin}, owned by {TEAMS[f.team]}; the runbook is {rb}.",
                    "type": "multi_hop", "sources": [f.id, f"SVC-{f.origin}", rb]})
    # 3) blast radius from the dependency graph
    for store in ("payments-db", "session-cache", "event-bus", "secrets-vault", "ledger-db", "feature-store", "card-network"):
        crit = [s for s in dependents(store) if BY_NAME[s].tier == "critical"]
        out.append({"question": f"If {store} goes down, which critical services are affected directly or one hop away?",
                    "answer": ", ".join(crit) if crit else "none",
                    "type": "multi_hop", "sources": [f"SVC-{store}"] + [f"SVC-{s}" for s in dependents(store, 1)]})
    return out


def qa_global(incidents: list[IncidentFacts]) -> list[dict]:
    causes = Counter(ROOT_CAUSES[f.cause][0].title for f in incidents)
    teams = Counter(TEAMS[f.team] for f in incidents)
    sev = Counter(f.severity for f in incidents)
    months = Counter(f.date[:7] for f in incidents)
    ext = sorted({f.origin for f in incidents if BY_NAME[f.origin].kind == "external"})
    db = Counter(f.origin for f in incidents if BY_NAME[f.origin].kind in ("database", "cache", "queue"))
    def top(c: Counter, k: int = 3) -> str:
        """The k most common, plus every item tied with the k-th (ties make "top 3" ambiguous otherwise)."""
        ranked = c.most_common()
        cut = ranked[min(k, len(ranked)) - 1][1]
        return ", ".join(f"{name} ({n})" for name, n in ranked if n >= cut)
    all_pm = [f.id for f in incidents]
    rows = [
        ("What were the most common root causes of incidents in 2025?", top(causes)),
        ("Which teams owned the services that started the most incidents?", top(teams)),
        (f"How many SEV1 incidents happened in 2025?", f"{sev.get('SEV1', 0)} SEV1 incidents (SEV2: {sev.get('SEV2', 0)}, SEV3: {sev.get('SEV3', 0)})."),  # noqa: F541
        ("Which months had the most incidents?", top(months)),
        ("Which third-party providers caused outages?", ", ".join(ext) or "none"),
        ("Which data stores (databases, caches, queues) were the origin of incidents most often?", top(db)),
        ("How many incidents were caused by expired certificates or rotated secrets?",
         str(sum(f.cause in ("expired_tls_certificate", "expired_secret") for f in incidents))),
        ("What share of incidents started in a third-party provider rather than in Pagare's own services?",
         f"{sum(BY_NAME[f.origin].kind == 'external' for f in incidents)} of {len(incidents)}"),
    ]
    return [{"question": q, "answer": a, "type": "global", "sources": all_pm} for q, a in rows]


# ---------- root cause ----------

class IncidentReport(BaseModel):
    alert: str = Field(description="the page the on-call engineer received")
    notes: str = Field(description="first 10 minutes of investigation notes, symptoms only")
    logs: list[str] = Field(description="8-12 log lines from several services, with timestamps")


def rootcause_golden(budget: BudgetTracker, n: int = 40) -> list[dict]:
    llm = chat_model("main", max_tokens=900, temperature=0.8)

    def one(f: IncidentFacts):
        cause, _ = ROOT_CAUSES[f.cause]
        facts = (f"Ongoing incident {f.id} at {f.date}. The real root cause is '{cause.title}' starting in "
                 f"`{f.origin}`; degraded services: {', '.join(f.affected) or 'none'}. Typical evidence: "
                 f"{cause.log_hint}")
        rep = structured(llm, IncidentReport, [SystemMessage(STYLE), HumanMessage(
            f"{facts}\n\nWrite what the on-call engineer sees in the first minutes. Do NOT name or state the root "
            "cause and do not say which service is the origin. Most log lines should come from the degraded "
            "services (timeouts, retries, 5xx) and act as red herrings; include only 1-2 lines from the origin "
            "that hint at the real cause, worded differently from the example.")], budget, run_name="golden.rootcause")
        return {"id": f.id, "alert": rep.alert, "notes": rep.notes, "logs": rep.logs,
                "cause": f.cause, "origin": f.origin, "affected": f.affected}

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(one, sample_incidents(n, seed=99, prefix="INC", year=2026)))


app = typer.Typer(add_completion=False)


@app.command()
def main(budget_usd: float = 1.5) -> None:
    from investigator.datagen.generate import CORPUS_SEED, N_POSTMORTEMS, runbook_specs
    budget = BudgetTracker.from_config("goldens", run_limit=budget_usd)
    incidents = sample_incidents(N_POSTMORTEMS, seed=CORPUS_SEED)
    docs = corpus()
    path = GOLDEN / "retrieval_golden.jsonl"
    if not path.exists():
        write_jsonl(path, retrieval_golden(budget))
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if not any(r["style"] == "symptom" for r in rows):
        write_jsonl(path, rows + retrieval_symptom(budget, start=len(rows) + 1))
    if not (GOLDEN / "qa_golden.jsonl").exists():
        rows = qa_local(budget, docs) + qa_multi_hop(incidents, runbook_specs()) + qa_global(incidents)
        write_jsonl(GOLDEN / "qa_golden.jsonl", [{"id": f"Q{i + 1:03d}", **r} for i, r in enumerate(rows)])
    if not (GOLDEN / "rootcause_golden.jsonl").exists():
        write_jsonl(GOLDEN / "rootcause_golden.jsonl", rootcause_golden(budget))
    print(f"cost: ${budget.spent:.4f} in {budget.calls} calls")


if __name__ == "__main__":
    app()
