"""Document processing without network or OCR models: rendering, parsing, quote checks, routing, grading."""
import datetime as dt
from types import SimpleNamespace

from evals.run_extraction import grade
from investigator.ingest.extract import IncidentRecord, QuotedIncidentRecord, verify_quotes
from investigator.ingest.parse import clean, parse_pdf
from investigator.ingest.pipeline import ingest_pdf, record_to_row
from investigator.ingest.render import digital_pdf, to_html

BODY = """# PM-2025-999: Disk full in payouts-db

## Summary
On 2025-03-04 at 09:15 (UTC-3), payouts-db ran out of disk, a SEV2 incident that lasted 47 minutes.
It was detected by an alert on error rate.

## Timeline
- 09:15: Writes start failing with `No space left on device`.
- 09:40: Volume expanded.
"""


class FakeLLM:
    model_name = "fake"

    def __init__(self, parsed):
        self.parsed, self.schemas = parsed, []

    def with_structured_output(self, schema, include_raw=False):
        self.schemas.append(schema)
        return self

    def invoke(self, messages, config=None):
        return {"raw": SimpleNamespace(content="", usage_metadata={}), "parsed": self.parsed}


def record(**over):
    base = dict(incident_id="PM-2025-999", date=dt.date(2025, 3, 4), start_time="09:15", duration_min=47,
                severity="SEV2", origin_service="payouts-db", root_cause="Disk full",
                affected_services=["payouts-service"], detected_by="alert on error rate", timeline=[])
    return base | over


def test_timeline_becomes_a_table():
    html = to_html(BODY)
    assert "<table>" in html and "<td>09:15</td>" in html and "<code>No space left on device</code>" in html


def test_ligatures_are_normalized():
    assert clean("expired certi\ufb01cate\u00a0here\n\n") == "expired certificate here"


def test_digital_pdf_is_read_from_the_text_layer_with_table_rows(tmp_path):
    pdf = tmp_path / "PM-2025-999.pdf"
    pdf.write_bytes(digital_pdf(BODY))
    parsed = parse_pdf(pdf)
    assert parsed.method == "text" and parsed.doc_id == "PM-2025-999"
    assert "SEV2" in parsed.text and "| 09:15 |" in parsed.text


def test_quotes_keep_supported_values_and_drop_invented_ones():
    text = "On2025-03-04 at 09:15,payouts-db ran out of disk,a SEV2 incident. detected by an alert"
    rec = QuotedIncidentRecord(**record(), date_quote="On 2025-03-04 at 09:15", severity_quote="a SEV2 incident",
                               duration_min_quote="lasted 47 minutes",       # not in the (OCR) text: dropped
                               root_cause_quote=None,                         # no quote: dropped
                               detected_by_quote="detected by an alert")
    out, dropped = verify_quotes(rec, text)
    assert isinstance(out, IncidentRecord) and not isinstance(out, QuotedIncidentRecord)
    assert out.date == dt.date(2025, 3, 4) and out.severity == "SEV2" and out.detected_by == "alert on error rate"
    assert out.duration_min is None and out.root_cause is None and dropped == ["duration_min", "root_cause"]
    wrong, dropped = verify_quotes(QuotedIncidentRecord(**record(severity="SEV1"), severity_quote="a SEV2 incident"),
                                   text)
    assert wrong.severity is None and "severity" in dropped                    # quote exists, value does not match


def test_unknown_service_fails_validation():
    import pytest
    with pytest.raises(ValueError):
        IncidentRecord(**record(origin_service="mystery-db"))


def test_text_layer_routes_to_the_nullable_schema(tmp_path):
    pdf = tmp_path / "PM-2025-999.pdf"
    pdf.write_bytes(digital_pdf(BODY))
    llm = FakeLLM(IncidentRecord(**record(detected_by=None)))
    out = ingest_pdf(pdf, llm)
    assert llm.schemas == [IncidentRecord] and out.method == "text" and out.needs_review == ["detected_by"]


def test_record_becomes_a_graph_row():
    row = record_to_row(IncidentRecord(**record()))
    assert row["edges"] == [["PM-2025-999", "CAUSED_BY", "disk_full"], ["PM-2025-999", "DEGRADED", "payouts-service"],
                            ["PM-2025-999", "ORIGINATED_IN", "payouts-db"]]
    assert row["attrs"] == {"severity": "SEV2", "date": "2025-03-04"}


def test_grading_separates_wrong_from_null():
    gold = {"date": "2025-03-04", "start_time": "09:15", "duration_min": 47, "severity": "SEV3",
            "origin_service": "payouts-db", "root_cause": "disk_full", "affected_services": ["payouts-service"],
            "detected_by": "alert on error rate"}
    g = grade(IncidentRecord(**record(duration_min=None)), gold)
    assert g["severity"] == "wrong" and g["duration_min"] == "null" and g["root_cause"] == "correct"
    assert set(grade(None, gold).values()) == {"null"}
