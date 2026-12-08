"""Text of a postmortem -> a validated IncidentRecord (structured output + Pydantic + one repair retry).

The schema does the validation an LLM cannot be trusted to do: catalog names, the cause taxonomy, the id
pattern, a real date. When the model's output fails validation, the error message goes back to the model once
("repair" retry); if it fails again, the document goes to a human queue instead of entering the graph.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError, field_validator

from investigator.budget import BudgetTracker
from investigator.datagen.incidents import DETECTION
from investigator.graph.extract import CAUSE_TITLES, SERVICE_NAMES, canon_service
from investigator.llm import model_name, usage_of

Cause = Literal[tuple(CAUSE_TITLES)]          # the taxonomy, as a closed set
Detection = Literal[tuple(DETECTION)]


class TimelineEntry(BaseModel):
    time: str = Field(description="HH:MM as written")
    event: str


class StrictIncidentRecord(BaseModel):
    """Every field required. Measured on OCR text: when a line is lost, the model fills the field anyway
    (a missing "SEV3" became "SEV2"). Required fields push the model to fabricate."""
    incident_id: str = Field(pattern=r"^PM-\d{4}-\d{3}$")
    date: dt.date
    start_time: str = Field(pattern=r"^\d{2}:\d{2}$", description="HH:MM, local time (UTC-3)")
    duration_min: int = Field(gt=0, lt=24 * 60)
    severity: Literal["SEV1", "SEV2", "SEV3"]
    origin_service: str = Field(description="the service where the failure started")
    root_cause: Cause
    affected_services: list[str] = Field(description="downstream services that were degraded, not the origin")
    detected_by: Detection
    timeline: list[TimelineEntry]

    @field_validator("origin_service")
    @classmethod
    def _known_origin(cls, v: str) -> str:
        name = canon_service(v)
        if not name:
            raise ValueError(f"unknown service {v!r}; use one of the catalog names")
        return name

    @field_validator("affected_services")
    @classmethod
    def _known_affected(cls, v: list[str]) -> list[str]:
        names = [canon_service(x) for x in v]
        unknown = [x for x, n in zip(v, names, strict=True) if not n]
        if unknown:
            raise ValueError(f"unknown services {unknown}; use catalog names")
        return sorted(set(names))


UNKNOWN = "null if the document does not state it; never guess"


class IncidentRecord(StrictIncidentRecord):
    """The production schema: facts that can be missing from a bad scan are nullable, so "not stated" has a
    way out. A null goes to the human review queue; a confident wrong value would enter the graph silently."""
    date: dt.date | None = Field(None, description=UNKNOWN)
    start_time: str | None = Field(None, pattern=r"^\d{2}:\d{2}$", description="HH:MM (UTC-3); " + UNKNOWN)
    duration_min: int | None = Field(None, gt=0, lt=24 * 60, description=UNKNOWN)
    severity: Literal["SEV1", "SEV2", "SEV3"] | None = Field(None, description=UNKNOWN)
    root_cause: Cause | None = Field(None, description=UNKNOWN)
    detected_by: Detection | None = Field(None, description=UNKNOWN)


QUOTE = "the exact words of the document that state this value (copy them), or null"
CHECKED = ("date", "duration_min", "severity", "root_cause", "detected_by")


class QuotedIncidentRecord(IncidentRecord):
    """Nullable record + a supporting quote per uncertain field. `verify_quotes` then keeps a value only if its
    quote really is in the text and contains the value: the model can no longer fill a field from nothing."""
    date_quote: str | None = Field(None, description=QUOTE)
    duration_min_quote: str | None = Field(None, description=QUOTE)
    severity_quote: str | None = Field(None, description=QUOTE)
    root_cause_quote: str | None = Field(None, description=QUOTE)
    detected_by_quote: str | None = Field(None, description=QUOTE)


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())     # OCR glues words: compare without spaces or punctuation


def _value_in_quote(field: str, value, quote: str) -> bool:
    q = _squash(quote)
    if field in ("date", "severity"):
        return _squash(str(value)) in q
    if field == "duration_min":
        return str(value) in re.findall(r"\d+", quote)
    return True                                     # cause and detection are paraphrased: the quote must exist


def verify_quotes(rec: QuotedIncidentRecord, text: str) -> tuple[IncidentRecord, list[str]]:
    """Drop every checked value whose quote is missing, not in the text, or does not contain the value."""
    body, data, dropped = _squash(text), rec.model_dump(), []
    for f in CHECKED:
        quote, value = data.pop(f"{f}_quote"), data[f]
        if value is not None and not (quote and _squash(quote) in body and _value_in_quote(f, value, quote)):
            data[f] = None
            dropped.append(f)
    for f in [k for k in data if k.endswith("_quote")]:
        data.pop(f)
    return IncidentRecord.model_validate(data), dropped


SYSTEM = ("Extract the incident record from this postmortem (it may come from a PDF or an OCR scan: words can be "
          "glued together or lines missing; read through that). Use only what the document says. "
          f"Service names must be from this catalog: {', '.join(SERVICE_NAMES)}.")


def extract_record(text: str, llm, budget: BudgetTracker | None = None,
                   schema: type[StrictIncidentRecord] = IncidentRecord) -> tuple[StrictIncidentRecord | None, dict]:
    """Returns (record or None, info). info: attempts, error (if it ended in the human queue)."""
    msgs = [SystemMessage(SYSTEM), HumanMessage(text)]
    runnable = llm.with_structured_output(schema, include_raw=True)
    error = None
    for attempt in (1, 2):
        if budget:
            budget.check()
        out = runnable.invoke(msgs, config={"run_name": f"extract-record:try{attempt}"})
        if budget:
            budget.add(usage_of(out.get("raw"), model_name(llm)))
        if out.get("parsed") is not None:
            return out["parsed"], {"attempts": attempt}
        error = out.get("parsing_error")
        detail = str(error.errors() if isinstance(error, ValidationError) else error)[:1500]
        raw = out.get("raw")
        args = raw.tool_calls[0]["args"] if getattr(raw, "tool_calls", None) else getattr(raw, "content", "")
        msgs += [AIMessage(str(args)[:4000]),
                 HumanMessage(f"That output failed validation: {detail}\nReturn the corrected record.")]
    return None, {"attempts": 2, "error": str(error)[:500]}
