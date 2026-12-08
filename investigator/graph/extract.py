"""Entity and relation extraction with an LLM, guided by a small ontology, then normalized to the catalog.

    python -m investigator.graph.extract                 # every document, cheap model
    python -m investigator.graph.extract --role main --out data/graph/extractions_main.jsonl

The model reads only the document BODY. The front matter (cause, origin, affected services, severity) is the
answer key, so it is hidden: the extraction is scored against it in evals/run_graph.py.

Ontology-guided, not free-form: the relation types are fixed and the names must come from the catalog
(services, teams, root-cause categories). A real company has these catalogs, and fixed types are what make
the graph queryable and the extraction measurable. Free-form extraction (Microsoft GraphRAG's default)
finds more kinds of facts but produces duplicates like "payments DB" / "payments-db" that need merging.
"""
from __future__ import annotations

import difflib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import typer
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from investigator.budget import BudgetTracker
from investigator.config import DATA
from investigator.datagen.company import SERVICES, TEAMS
from investigator.datagen.incidents import ROOT_CAUSES
from investigator.llm import chat_model, structured

GRAPH_DIR = DATA / "graph"
EXTRACTIONS = GRAPH_DIR / "extractions.jsonl"

Relation = Literal["DEPENDS_ON", "OWNED_BY", "ORIGINATED_IN", "DEGRADED", "CAUSED_BY", "COVERS_SERVICE",
                   "COVERS_CAUSE", "DECIDES_ON"]
# relation -> (source type, target type): node types come from here, so the LLM never has to type nodes
SIGNATURE: dict[str, tuple[str, str]] = {
    "DEPENDS_ON": ("service", "service"),
    "OWNED_BY": ("service", "team"),
    "ORIGINATED_IN": ("incident", "service"),
    "DEGRADED": ("incident", "service"),
    "CAUSED_BY": ("incident", "cause"),
    "COVERS_SERVICE": ("runbook", "service"),
    "COVERS_CAUSE": ("runbook", "cause"),
    "DECIDES_ON": ("adr", "service"),
}
DOC_TYPE = {"postmortem": "incident", "runbook": "runbook", "adr": "adr", "service": "service"}


class Edge(BaseModel):
    source: str = Field(description="a service name, a team key, or the document id")
    relation: Relation
    target: str = Field(description="a service name, a team key, or a root-cause category")


class DocExtraction(BaseModel):
    edges: list[Edge] = Field(description="every relation of the allowed types stated in the document")
    incident_severity: Literal["SEV1", "SEV2", "SEV3"] | None = Field(None, description="postmortems only")
    incident_date: str | None = Field(None, description="postmortems only, YYYY-MM-DD")
    service_tier: Literal["critical", "high", "medium"] | None = Field(None, description="service pages only")


SERVICE_NAMES = [s.name for s in SERVICES]
CAUSE_TITLES = {c.title: key for key, (c, _) in ROOT_CAUSES.items()}

SYSTEM = f"""You build a knowledge graph from Pagare's internal engineering documents (a fintech).
Extract every relation of these types that the document states or clearly implies:
- DEPENDS_ON: service -> service it calls or needs (databases, caches, queues and providers are services too)
- OWNED_BY: service -> team key
- ORIGINATED_IN: incident (the document id) -> the service where the failure started
- DEGRADED: incident -> a DOWNSTREAM service that was degraded by it (not the origin itself)
- CAUSED_BY: incident -> root-cause category
- COVERS_SERVICE / COVERS_CAUSE: runbook (the document id) -> the service it is for / the failure it handles
- DECIDES_ON: ADR (the document id) -> each service the decision is about

Use names exactly as in these catalogs; skip anything that is not in them.
Services: {", ".join(SERVICE_NAMES)}
Team keys: {", ".join(f"{k} ({v})" for k, v in TEAMS.items())}
Root-cause categories: {"; ".join(CAUSE_TITLES)}
Do not guess: only relations the text supports."""


def read_body(path: Path) -> tuple[dict, str]:
    from investigator.datagen.generate import read_doc
    return read_doc(path)


def documents() -> list[tuple[dict, str]]:
    docs = []
    for folder in ("services", "postmortems", "runbooks", "adrs"):
        docs += [read_body(p) for p in sorted((DATA / folder).glob("*.md"))]
    return docs


# ---------- normalization: LLM names -> catalog names ----------

def _clean(name: str) -> str:
    return re.sub(r"[`'\"*]", "", name).strip().lower().replace(" ", "-")


def canon_service(name: str) -> str | None:
    n = _clean(name)
    if n in SERVICE_NAMES:
        return n
    close = difflib.get_close_matches(n, SERVICE_NAMES, n=1, cutoff=0.88)
    return close[0] if close else None


def canon_team(name: str) -> str | None:
    n = _clean(name)
    for key, label in TEAMS.items():
        if n in (key, _clean(label)) or n.replace("-team", "") == key:
            return key
    return None


def canon_cause(name: str) -> str | None:
    n = name.strip().lower()
    for title, key in CAUSE_TITLES.items():
        if n in (title.lower(), key):
            return key
    close = difflib.get_close_matches(n, [t.lower() for t in CAUSE_TITLES], n=1, cutoff=0.75)
    return next((CAUSE_TITLES[t] for t in CAUSE_TITLES if close and t.lower() == close[0]), None)


def canon_node(name: str, kind: str, doc_id: str) -> str | None:
    if kind in ("incident", "runbook", "adr"):
        return doc_id                     # the document is the node; whatever the model wrote, it meant this doc
    return {"service": canon_service, "team": canon_team, "cause": canon_cause}[kind](name)


def normalize(doc_id: str, doc_type: str, ext: DocExtraction) -> dict:
    """Map names to the catalog, drop what does not fit the ontology, dedupe. Keeps counts of what was dropped."""
    edges, dropped = set(), 0
    own_kind = DOC_TYPE[doc_type]
    for e in ext.edges:
        src_kind, dst_kind = SIGNATURE[e.relation]
        if src_kind in ("incident", "runbook", "adr") and src_kind != own_kind:
            dropped += 1                  # e.g. a runbook claiming an ORIGINATED_IN edge
            continue
        src, dst = canon_node(e.source, src_kind, doc_id), canon_node(e.target, dst_kind, doc_id)
        if not src or not dst or src == dst:
            dropped += 1
            continue
        edges.add((src, e.relation, dst))
    attrs = {}
    if own_kind == "incident":
        attrs = {"severity": ext.incident_severity, "date": ext.incident_date}
        origins = {d for s, r, d in edges if r == "ORIGINATED_IN"}
        edges = {(s, r, d) for s, r, d in edges if not (r == "DEGRADED" and d in origins)}
    elif own_kind == "service":
        attrs = {"tier": ext.service_tier}
    return {"doc_id": doc_id, "doc_type": doc_type, "attrs": attrs,
            "edges": sorted(list(e) for e in edges), "dropped": dropped}


def extract_doc(meta: dict, body: str, llm, budget: BudgetTracker) -> dict:
    msgs = [SystemMessage(SYSTEM), HumanMessage(f"Document id: {meta['id']}\n\n{body}")]
    ext = structured(llm, DocExtraction, msgs, budget, run_name=f"extract:{meta['id']}")
    return normalize(meta["id"], meta["type"], ext)


def load_extractions(path: Path = EXTRACTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(role: str = "cheap", out: Path = EXTRACTIONS, limit: int = 0, workers: int = 6,
         budget_usd: float = 1.0) -> None:
    docs = documents()[: limit or None]
    llm = chat_model(role, max_tokens=1500)
    budget = BudgetTracker.from_config(f"graph-extract-{role}", budget_usd)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda d: extract_doc(d[0], d[1], llm, budget), docs))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    n_edges = sum(len(r["edges"]) for r in rows)
    print(f"{len(rows)} docs, {n_edges} edges, {sum(r['dropped'] for r in rows)} dropped, "
          f"${budget.spent:.4f} in {budget.calls} calls -> {out}")


if __name__ == "__main__":
    typer.run(main)
