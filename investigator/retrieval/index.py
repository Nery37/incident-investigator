"""One Qdrant collection, three vectors per chunk: dense, BM25 (sparse) and ColBERT (multivector).

    python -m investigator.retrieval.index            # build if missing or stale
    python -m investigator.retrieval.index --rebuild
"""
from __future__ import annotations

import hashlib
import json
import time

import typer
from qdrant_client import QdrantClient, models

from investigator.config import ROOT, load_config
from investigator.retrieval.chunking import Chunk, load_chunks
from investigator.retrieval.encoders import Encoders


def open_client(cfg: dict | None = None) -> QdrantClient:
    st = (cfg or load_config())["storage"]
    if st.get("qdrant_url"):
        import os
        return QdrantClient(url=st["qdrant_url"], api_key=os.environ.get("QDRANT_API_KEY"))
    path = ROOT / st["qdrant_path"]
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def fingerprint(chunks: list[Chunk], cfg: dict) -> str:
    h = hashlib.sha256(json.dumps(cfg["retrieval"], sort_keys=True).encode())
    for c in chunks:
        h.update(c.text.encode())
    return h.hexdigest()[:16]


def create_collection(client: QdrantClient, name: str, dense_dim: int, colbert_dim: int) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            "dense": models.VectorParams(size=dense_dim, distance=models.Distance.COSINE),
            # Multivector: a matrix per point, compared with MaxSim. No HNSW graph (m=0): ColBERT is used
            # to RE-RANK a short candidate list, never to scan the whole collection.
            "colbert": models.VectorParams(
                size=colbert_dim, distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
                hnsw_config=models.HnswConfigDiff(m=0)),
        },
        # BM25 = term frequency (computed by fastembed) x IDF (computed by Qdrant over the collection).
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )


def build(client: QdrantClient, name: str, chunks: list[Chunk], enc: Encoders, batch: int = 32,
          log=print) -> None:
    create_collection(client, name, enc.dense_dim, enc.colbert_dim)
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        texts = [c.text for c in part]
        dense, sparse, colbert = enc.dense_docs(texts), enc.sparse_docs(texts), enc.colbert_docs(texts)
        client.upsert(name, points=[
            models.PointStruct(id=c.id, payload=c.payload(),
                               vector={"dense": d, "bm25": s, "colbert": m})
            for c, d, s, m in zip(part, dense, sparse, colbert, strict=True)])
        log(f"  indexed {min(i + batch, len(chunks))}/{len(chunks)}")


def ensure_index(rebuild: bool = False, enc: Encoders | None = None, log=print) -> tuple[QdrantClient, str]:
    cfg = load_config()
    name = cfg["storage"]["collection"]
    client = open_client(cfg)
    chunks = load_chunks()
    fp = fingerprint(chunks, cfg)
    stamp = ROOT / cfg["storage"]["qdrant_path"] / f"{name}.fingerprint"
    if rebuild or not client.collection_exists(name) or not stamp.exists() or stamp.read_text() != fp:
        t = time.perf_counter()
        log(f"building '{name}': {len(chunks)} chunks")
        build(client, name, chunks, enc or Encoders(cfg), log=log)
        stamp.write_text(fp)
        log(f"done in {time.perf_counter() - t:.0f}s")
    return client, name


def main(rebuild: bool = False) -> None:
    client, name = ensure_index(rebuild)
    print(name, client.count(name).count, "points")


if __name__ == "__main__":
    typer.run(main)
