"""Phase 3b eval: field accuracy of IncidentRecord extraction, by source (markdown / PDF text layer / OCR of a
scan) and by schema (all fields required / uncertain fields nullable). Answer key: the postmortem front matter.

    python -m evals.run_extraction            # 20 digital + 8 scanned PDFs, 3 schemas (~$0.06)

Per field, every value is one of: correct, wrong (a confident wrong value: the dangerous case), null (the model
said "not stated": goes to a human, nothing wrong enters the graph).
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import typer

from investigator.budget import BudgetTracker
from investigator.config import DATA, ROOT
from investigator.datagen.generate import read_doc
from investigator.datagen.incidents import ROOT_CAUSES
from investigator.ingest.extract import (
    IncidentRecord,
    QuotedIncidentRecord,
    StrictIncidentRecord,
    extract_record,
    verify_quotes,
)
from investigator.ingest.parse import parse_pdf
from investigator.ingest.render import PDFS
from investigator.ingest.render import main as render_pdfs
from investigator.llm import chat_model

RESULTS = ROOT / "evals" / "results"
FIELDS = ("date", "start_time", "duration_min", "severity", "origin_service", "root_cause", "affected_services",
          "detected_by")
SCHEMAS = {"required": StrictIncidentRecord, "nullable": IncidentRecord, "nullable + verified quotes": QuotedIncidentRecord}
CAUSE_KEY = {c.title: k for k, (c, _) in ROOT_CAUSES.items()}


def truth(doc_id: str) -> tuple[dict, str]:
    meta, body = read_doc(DATA / "postmortems" / f"{doc_id}.md")
    day, hour = str(meta["date"]).split(" ")
    return {"date": day, "start_time": hour, "duration_min": meta["duration_min"], "severity": meta["severity"],
            "origin_service": meta["origin"], "root_cause": meta["cause"],
            "affected_services": sorted(meta.get("affected") or []), "detected_by": meta["detected_by"]}, body


def grade(record, gold: dict) -> dict[str, str]:
    if record is None:
        return {f: "null" for f in FIELDS}
    got = record.model_dump(mode="json")
    got["root_cause"] = CAUSE_KEY.get(got.get("root_cause"), got.get("root_cause"))
    out = {}
    for f in FIELDS:
        v = got.get(f)
        out[f] = "null" if v is None else ("correct" if v == gold[f] else "wrong")
    return out


def sources() -> list[tuple[str, str, str, float]]:
    """(doc_id, source, text, parse seconds) for every document and every way we can read it."""
    if not (PDFS / "digital").exists():
        render_pdfs()
    rows = []
    for pdf in sorted((PDFS / "digital").glob("*.pdf")):
        _, body = truth(pdf.stem)
        rows.append((pdf.stem, "markdown", body, 0.0))
        p = parse_pdf(pdf)
        rows.append((pdf.stem, "pdf text layer", p.text, p.seconds))
    for pdf in sorted((PDFS / "scanned").glob("*.pdf")):
        p = parse_pdf(pdf)
        assert p.method == "ocr", f"{pdf.name}: the scan should have no text layer"
        rows.append((pdf.stem, "scan (OCR)", p.text, p.seconds))
    return rows


def table(rows: list[dict]) -> str:
    srcs = list(dict.fromkeys(r["source"] for r in rows))
    lines = ["| source | schema | n | correct | wrong (fabricated) | null (to review) | parse s/doc | "
             + " | ".join(FIELDS) + " |", "|" + "---|" * (7 + len(FIELDS))]
    for s in srcs:
        for schema in SCHEMAS:
            rs = [r for r in rows if r["source"] == s and r["schema"] == schema]
            c = Counter(v for r in rs for v in r["grades"].values())
            total = sum(c.values())
            per_field = [f"{sum(r['grades'][f] == 'correct' for r in rs) / len(rs):.2f}" for f in FIELDS]
            lines.append(f"| {s} | {schema} | {len(rs)} | {c['correct'] / total:.2f} | {c['wrong'] / total:.2f} | "
                         f"{c['null'] / total:.2f} | {statistics.mean(r['parse_s'] for r in rs):.1f} | "
                         + " | ".join(per_field) + " |")
    return "\n".join(lines)


def main(workers: int = 6, budget_usd: float = 0.3) -> None:
    llm = chat_model("cheap", max_tokens=1800)
    budget = BudgetTracker.from_config("ingest-extraction", budget_usd)
    docs = sources()

    def one(item):
        (doc_id, source, text, secs), schema = item
        gold, _ = truth(doc_id)
        rec, info = extract_record(text, llm, budget, SCHEMAS[schema])
        if rec is not None and isinstance(rec, QuotedIncidentRecord):
            rec, info["dropped"] = verify_quotes(rec, text)
        return {"doc_id": doc_id, "source": source, "schema": schema, "grades": grade(rec, gold),
                "attempts": info["attempts"], "queued": rec is None, "parse_s": secs,
                "got": rec.model_dump(mode="json", exclude={"timeline"}) if rec else None, "gold": gold}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(d, s) for d in docs for s in SCHEMAS]))
    md = table(rows)
    retried = sum(r["attempts"] > 1 for r in rows)
    queued = sum(r["queued"] for r in rows)
    print(md)
    print(f"{len(rows)} extractions, {retried} needed the repair retry, {queued} went to the human queue, "
          f"${budget.spent:.4f}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "extraction.md").write_text(
        "# Phase 3b: document processing\n\nField-level grades of IncidentRecord extraction (gpt-4o-mini). "
        "'wrong' = a confident wrong value; 'null' = the model said the document does not state it.\n\n"
        + md + f"\n\n{retried} of {len(rows)} extractions needed the repair retry; {queued} went to the human "
        "queue.\n", encoding="utf-8")
    (RESULTS / "extraction.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
