from evals.run_ragas import FACT_BLOCK, MAX_CONTEXTS, _spearman, as_contexts, doc_recall
from investigator.agentic.graph import evidence_items


def test_chunks_stay_whole_and_facts_are_grouped():
    items = ["[RB-001] step one\nstep two", "Graph facts:"] + [f"svc{i} DEPENDS_ON db" for i in range(FACT_BLOCK + 5)]
    ctx = as_contexts(items)
    assert ctx[0] == "[RB-001] step one\nstep two"
    assert len(ctx) == 3                                   # chunk + a full block of facts + the rest
    assert "Graph facts:" not in "\n".join(ctx)


def test_contexts_are_capped_without_losing_text():
    items = [f"[PM-2025-{i:03d}] text {i}" for i in range(40)]
    ctx = as_contexts(items)
    assert len(ctx) == MAX_CONTEXTS
    assert "text 39" in ctx[-1]


def test_empty_retrieval_is_explicit():
    assert as_contexts([]) == ["(nothing was retrieved)"]


def test_doc_recall_counts_gold_sources():
    assert doc_recall(["[RB-001] a", "[PM-2025-002] b"], ["RB-001", "ADR-003"]) == 0.5
    assert doc_recall(["x"], []) == 1.0


def test_evidence_items_split_chunks_and_fact_lines():
    state = {"steps": [
        {"tool": "search_docs", "evidence": "[RB-001] first\nmore\n[PM-2025-002] second"},
        {"tool": "graph", "evidence": "a DEPENDS_ON b\nc OWNS d", "previous": "[ADR-003] old evidence"},
    ]}
    assert evidence_items(state) == ["[RB-001] first\nmore", "[PM-2025-002] second", "[ADR-003] old evidence",
                                     "a DEPENDS_ON b", "c OWNS d"]


def test_spearman_needs_variation():
    assert _spearman([1, 1, 1, 1, 1], [0, 1, 0, 1, 0]) == "-"
    assert _spearman([0.1, 0.2, 0.3, 0.4, 0.5], [0, 0.5, 0.5, 1, 1]) != "-"


def test_gate_flags_a_drop_and_missing_scores():
    from evals.run_ragas import check_gate
    ok = [{"faithfulness": 0.9, "context_recall": 0.8}] * 3
    assert check_gate(ok) == []
    bad = [{"faithfulness": 0.5, "context_recall": None}]
    assert len(check_gate(bad)) == 2
