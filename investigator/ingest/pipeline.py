"""PDF in, graph row out: parse -> extract (schema chosen by how the text was obtained) -> review flags.

    python -m investigator.ingest.pipeline data/pdfs/scanned/PM-2025-023.pdf

Routing measured in evals/results/extraction.md:
- text layer: nullable schema. Clean text, nothing to verify: quote checks only added false rejections (~5%).
- OCR: nullable schema + verified quotes. Fabricated values fell from 12% to 2% of fields; the price is ~22% of
  fields left empty for a human to fill, which is the right trade for data that feeds on-call answers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import typer

from investigator.budget import BudgetTracker
from investigator.datagen.incidents import ROOT_CAUSES
from investigator.ingest.extract import IncidentRecord, QuotedIncidentRecord, extract_record, verify_quotes
from investigator.ingest.parse import parse_pdf
from investigator.llm import chat_model

CAUSE_KEY = {c.title: k for k, (c, _) in ROOT_CAUSES.items()}


@dataclass
class Ingested:
    doc_id: str
    method: str
    record: IncidentRecord | None
    needs_review: list[str] = field(default_factory=list)   # fields a human must fill or confirm


def ingest_pdf(path: Path, llm, budget: BudgetTracker | None = None) -> Ingested:
    parsed = parse_pdf(path)
    ocr = parsed.method != "text"
    rec, info = extract_record(parsed.text, llm, budget, QuotedIncidentRecord if ocr else IncidentRecord)
    if rec is None:
        return Ingested(parsed.doc_id, parsed.method, None, ["whole document: " + info.get("error", "")])
    review = []
    if ocr:
        rec, review = verify_quotes(rec, parsed.text)
    review += [f for f in ("date", "duration_min", "severity", "root_cause", "detected_by")
               if getattr(rec, f) is None and f not in review]
    return Ingested(parsed.doc_id, parsed.method, rec, review)


def record_to_row(rec: IncidentRecord) -> dict:
    """The same row format as graph extraction, so an ingested PDF can join the knowledge graph."""
    i = rec.incident_id
    edges = [[i, "ORIGINATED_IN", rec.origin_service]] + [[i, "DEGRADED", s] for s in rec.affected_services]
    if rec.root_cause:
        edges.append([i, "CAUSED_BY", CAUSE_KEY[rec.root_cause]])
    attrs = {"severity": rec.severity, "date": rec.date.isoformat() if rec.date else None}
    return {"doc_id": i, "doc_type": "postmortem", "attrs": attrs, "edges": sorted(edges), "dropped": 0}


def main(pdf: Path) -> None:
    budget = BudgetTracker.from_config("ingest", 0.05)
    out = ingest_pdf(pdf, chat_model("cheap", max_tokens=1800), budget)
    print(json.dumps({"doc_id": out.doc_id, "method": out.method, "needs_review": out.needs_review,
                      "record": out.record.model_dump(mode="json", exclude={"timeline"}) if out.record else None,
                      "graph_row": record_to_row(out.record) if out.record else None}, indent=1))
    print(f"${budget.spent:.4f}")


if __name__ == "__main__":
    typer.run(main)
