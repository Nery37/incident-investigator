"""Long-term memory: confirmed investigations in a LangGraph Store, searched by symptoms.

Two kinds of memory in LangGraph:
- the checkpointer: the state of ONE conversation (thread_id), step by step. Short-term; it is what lets
  `interrupt()` pause and resume. A new thread starts empty.
- the Store: key-value documents shared by ALL threads, organised in namespaces, with optional semantic search.
  Long-term. Here: one item per confirmed investigation, namespace ("investigations",), searched by symptoms.

Episodic memory ("what happened last time and how it was solved"), written only after a human confirms the root
cause, so the agent never learns from its own unconfirmed guesses.
"""
from __future__ import annotations

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from investigator.config import DATA

NAMESPACE = ("investigations",)


def make_store(encoders=None) -> InMemoryStore:
    """In-memory Store with semantic search on the `symptoms` field (local bge-small embeddings, no API cost).
    In production: PostgresStore with the same index config."""
    if encoders is None:
        from investigator.retrieval.encoders import Encoders
        encoders = Encoders()
    return InMemoryStore(index={"embed": encoders.dense_docs, "dims": encoders.dense_dim, "fields": ["symptoms"]})


def remember(store: BaseStore, key: str, symptoms: str, cause: str, origin: str, fix: str = "") -> None:
    store.put(NAMESPACE, key, {"symptoms": symptoms, "cause": cause, "origin": origin, "fix": fix})


def recall(store: BaseStore, symptoms: str, k: int = 3) -> list[dict]:
    return [{"key": it.key, "score": round(it.score or 0, 3), **it.value}
            for it in store.search(NAMESPACE, query=symptoms, limit=k)]


def seed_from_postmortems(store: BaseStore) -> int:
    """The 2025 postmortems as past confirmed investigations (as if the agent had worked them)."""
    from investigator.datagen.generate import read_doc
    n = 0
    for p in sorted((DATA / "postmortems").glob("*.md")):
        meta, body = read_doc(p)
        summary = body.split("## Summary", 1)[-1].split("##", 1)[0].strip()[:700]
        remember(store, meta["id"], summary, meta["cause"], meta["origin"])
        n += 1
    return n


def memory_block(items: list[dict]) -> str:
    if not items:
        return ""
    return "Confirmed past investigations with similar symptoms (from long-term memory):\n" + "\n".join(
        f"- {it['key']} (similarity {it['score']}): {it['symptoms'][:300]} => cause: {it['cause']}; "
        f"origin: {it['origin']}" for it in items)
