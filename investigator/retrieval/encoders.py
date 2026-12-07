"""The four local models (fastembed, ONNX on CPU), loaded lazily. No API calls, no cost.

- dense:   one 384-d vector per text (bi-encoder). Captures meaning; blind to rare exact strings.
- sparse:  BM25 term weights (Qdrant applies IDF). Exact words: "payments-db", "HikariPool-1", "x509".
- colbert: one 128-d vector PER TOKEN (late interaction). Score = sum over query tokens of the best match.
- cross:   reads (query, chunk) together and outputs one relevance score. Most precise, slowest.
"""
from __future__ import annotations

from functools import cached_property

from qdrant_client import models

from investigator.config import load_config


class Encoders:
    def __init__(self, cfg: dict | None = None):
        self.cfg = (cfg or load_config())["retrieval"]

    @cached_property
    def _dense(self):
        from fastembed import TextEmbedding
        return TextEmbedding(self.cfg["dense"])

    @cached_property
    def _sparse(self):
        from fastembed import SparseTextEmbedding
        return SparseTextEmbedding(self.cfg["sparse"])

    @cached_property
    def _colbert(self):
        from fastembed import LateInteractionTextEmbedding
        return LateInteractionTextEmbedding(self.cfg["colbert"])

    @cached_property
    def _cross(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        return TextCrossEncoder(self.cfg["cross_encoder"])

    @property
    def dense_dim(self) -> int:
        return len(self.dense_query("x"))

    @property
    def colbert_dim(self) -> int:
        return len(self.colbert_query("x")[0])

    # documents
    def dense_docs(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._dense.embed(texts)]

    def sparse_docs(self, texts: list[str]) -> list[models.SparseVector]:
        return [models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
                for e in self._sparse.embed(texts)]

    def colbert_docs(self, texts: list[str]) -> list[list[list[float]]]:
        return [m.tolist() for m in self._colbert.embed(texts)]

    # queries (some models encode queries differently from documents)
    def dense_query(self, q: str) -> list[float]:
        return next(iter(self._dense.query_embed(q))).tolist()

    def sparse_query(self, q: str) -> models.SparseVector:
        e = next(iter(self._sparse.query_embed(q)))
        return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())

    def colbert_query(self, q: str) -> list[list[float]]:
        return next(iter(self._colbert.query_embed(q))).tolist()

    def cross_scores(self, q: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._cross.rerank(q, texts)]
