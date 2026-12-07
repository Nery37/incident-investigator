"""Retrieval logic with fake encoders and in-memory Qdrant: no model downloads, runs in CI."""
import hashlib
import re

import pytest
from qdrant_client import QdrantClient, models

from evals.run_retrieval import mrr, ndcg, recall_at
from investigator.retrieval.chunking import Chunk, chunk_doc
from investigator.retrieval.index import build
from investigator.retrieval.search import MODES, Hit, Retriever, rrf, unique_docs

DIM = 64


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())


def _h(tok: str) -> int:
    return int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM


def _onehot(tok: str) -> list[float]:
    v = [0.0] * DIM
    v[_h(tok)] = 1.0
    return v


class FakeEncoders:
    """Hashing bag-of-words stands in for every model; good enough to check the plumbing and the ordering."""
    cfg = {}
    dense_dim = colbert_dim = DIM

    def _bow(self, t):
        v = [0.0] * DIM
        for tok in _tok(t):
            v[_h(tok)] += 1.0
        return v if any(v) else [1e-6] * DIM

    def _sparse(self, t):
        counts = {}
        for tok in _tok(t):
            counts[_h(tok)] = counts.get(_h(tok), 0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))

    dense_query = _bow
    sparse_query = _sparse

    def colbert_query(self, t):
        return [_onehot(tok) for tok in _tok(t)] or [_onehot("empty")]

    def dense_docs(self, texts):
        return [self._bow(t) for t in texts]

    def sparse_docs(self, texts):
        return [self._sparse(t) for t in texts]

    def colbert_docs(self, texts):
        return [self.colbert_query(t) for t in texts]

    def cross_scores(self, q, texts):
        qt = set(_tok(q))
        return [len(qt & set(_tok(t))) / (1 + len(_tok(t))) for t in texts]


DOCS = [
    ("PM-1", "payments-db connection pool exhausted, HikariPool timeout in payments-service"),
    ("PM-2", "expired tls certificate on payment-gateway, x509 handshake failures"),
    ("PM-3", "kafka consumer lag on settlement-service, events processed late"),
    ("RB-1", "runbook: how to raise the connection pool size of payments-service safely"),
]


@pytest.fixture(scope="module")
def retriever():
    client = QdrantClient(":memory:")
    chunks = [Chunk(i, d, "postmortem", d, "Summary", t) for i, (d, t) in enumerate(DOCS)]
    enc = FakeEncoders()
    build(client, "t", chunks, enc, log=lambda *_: None)
    return Retriever(client, "t", enc, candidates=3)


def test_rrf_rewards_agreement():
    fused = dict(rrf([[1, 2, 3], [2, 1, 4]]))
    assert fused[1] == fused[2] > fused[3] > 0
    assert fused[3] == fused[4]                      # rank 3 in one list = rank 3 in the other
    assert rrf([[7]])[0] == (7, 1 / 61)


def test_unique_docs_keeps_best_rank():
    hits = [Hit(0, "A", 1, ""), Hit(1, "B", 1, ""), Hit(2, "A", 1, ""), Hit(3, "C", 1, "")]
    assert unique_docs(hits) == ["A", "B", "C"]


def test_metrics():
    assert recall_at(["x", "a"], {"a"}, 1) == 0 and recall_at(["x", "a"], {"a"}, 2) == 1
    assert mrr(["x", "a"], {"a"}) == 0.5 and mrr(["x"], {"a"}) == 0
    assert ndcg(["a"], {"a"}) == 1 and 0 < ndcg(["x", "a"], {"a"}) < 1


def test_chunking_prefixes_title_and_merges_small_sections():
    body = "# PM-9: Disk full in ledger-db\n\n## Summary\n\nshort.\n\n## Impact\n\n" + "word " * 80
    chunks = chunk_doc({"id": "PM-9"}, body)
    assert len(chunks) == 1                          # tiny Summary merged into Impact
    assert chunks[0][1].startswith("PM-9: Disk full in ledger-db / Summary + Impact")


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_exact_identifier(retriever, mode):
    hits = retriever.search("HikariPool timeout payments-db", mode, limit=4)
    assert unique_docs(hits)[0] == "PM-1"


def test_unknown_mode(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", "magic")
