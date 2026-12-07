"""Retrieval strategies over the same Qdrant collection, so the ablation compares like with like.

    bm25            sparse only (exact words)
    dense           dense only (meaning)
    colbert         ColBERT MaxSim over the whole collection (late interaction, no first stage)
    hybrid          BM25 + dense, fused with Reciprocal Rank Fusion
    hybrid_cross    hybrid, then the top `candidates` re-scored by a cross-encoder
    hybrid_colbert  hybrid, then the top `candidates` re-scored by ColBERT MaxSim
    *_rrf           same rerankers, but their order is fused (RRF) with the hybrid order instead of replacing it:
                    the reranker becomes one more vote, so it cannot throw away an exact-identifier match
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from investigator.retrieval.encoders import Encoders

MODES = ("bm25", "dense", "colbert", "hybrid", "hybrid_cross", "hybrid_colbert", "hybrid_cross_rrf",
         "hybrid_colbert_rrf")
FIRST_STAGE = 50   # chunks each retriever contributes to the fusion


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    doc_id: str
    score: float
    text: str
    section: str = ""
    doc_type: str = ""


def rrf(rankings: Iterable[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank). Uses ranks only, so BM25 scores
    (unbounded) and cosine scores (-1..1) never need to be put on the same scale."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def unique_docs(hits: Iterable[Hit]) -> list[str]:
    """Chunk ranking -> document ranking (a document ranks where its best chunk ranks)."""
    seen: dict[str, None] = {}
    for h in hits:
        seen.setdefault(h.doc_id, None)
    return list(seen)


class Retriever:
    def __init__(self, client: QdrantClient, collection: str, enc: Encoders, candidates: int = 30):
        self.client, self.collection, self.enc, self.candidates = client, collection, enc, candidates

    @classmethod
    def default(cls) -> Retriever:
        from investigator.config import load_config
        from investigator.retrieval.index import ensure_index
        enc = Encoders()
        client, name = ensure_index(enc=enc)
        return cls(client, name, enc, load_config()["retrieval"]["candidates"])

    def _query(self, query, using: str, limit: int, ids: list[int] | None = None) -> list[Hit]:
        flt = models.Filter(must=[models.HasIdCondition(has_id=ids)]) if ids is not None else None
        res = self.client.query_points(self.collection, query=query, using=using, limit=limit,
                                       query_filter=flt, with_payload=True).points
        return [self._hit(p.id, p.score, p.payload) for p in res]

    @staticmethod
    def _hit(pid, score, payload) -> Hit:
        return Hit(int(pid), payload["doc_id"], float(score), payload["text"], payload.get("section", ""),
                   payload.get("doc_type", ""))

    def bm25(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        return self._query(self.enc.sparse_query(q), "bm25", limit)

    def dense(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        return self._query(self.enc.dense_query(q), "dense", limit)

    def colbert(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        return self._query(self.enc.colbert_query(q), "colbert", limit)

    def hybrid(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        lists = [self.bm25(q), self.dense(q)]
        by_id = {h.chunk_id: h for hits in lists for h in hits}
        fused = rrf([[h.chunk_id for h in hits] for hits in lists])
        return [Hit(cid, by_id[cid].doc_id, s, by_id[cid].text, by_id[cid].section, by_id[cid].doc_type)
                for cid, s in fused[:limit]]

    def _rerank(self, q: str, by: str, fuse: bool, limit: int) -> list[Hit]:
        fused = self.hybrid(q, limit=FIRST_STAGE * 2)
        head, tail = fused[:self.candidates], fused[self.candidates:]
        if by == "cross":
            scores = self.enc.cross_scores(q, [h.text for h in head])
            reranked = [Hit(h.chunk_id, h.doc_id, s, h.text, h.section, h.doc_type)
                        for h, s in sorted(zip(head, scores, strict=True), key=lambda x: -x[1])]
        else:  # ColBERT MaxSim computed by Qdrant, restricted to the candidates
            reranked = self._query(self.enc.colbert_query(q), "colbert", len(head),
                                   ids=[h.chunk_id for h in head])
        if fuse:
            by_id = {h.chunk_id: h for h in head}
            order = rrf([[h.chunk_id for h in head], [h.chunk_id for h in reranked]])
            reranked = [Hit(c, by_id[c].doc_id, s, by_id[c].text, by_id[c].section, by_id[c].doc_type)
                        for c, s in order]
        return (reranked + tail)[:limit]

    def hybrid_cross(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        return self._rerank(q, "cross", False, limit)

    def hybrid_colbert(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        return self._rerank(q, "colbert", False, limit)

    def hybrid_cross_rrf(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        return self._rerank(q, "cross", True, limit)

    def hybrid_colbert_rrf(self, q: str, limit: int = FIRST_STAGE) -> list[Hit]:
        return self._rerank(q, "colbert", True, limit)

    def search(self, q: str, mode: str = "hybrid", limit: int = 10) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        return getattr(self, mode)(q, limit=limit)
