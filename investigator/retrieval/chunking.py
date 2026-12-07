"""Split the corpus into chunks: one per `## ` section, merged when tiny, each prefixed with the doc title.

The title prefix ("contextual chunk header") matters: a section called "## Resolution" says nothing on its
own; "PM-2025-014: Expired TLS certificate in payment-gateway / Resolution" does.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from investigator.config import DATA
from investigator.datagen.generate import read_doc

FOLDERS = ("postmortems", "runbooks", "adrs", "services")
MIN_WORDS, MAX_WORDS = 60, 350


@dataclass(frozen=True)
class Chunk:
    id: int               # Qdrant point id
    doc_id: str
    doc_type: str
    title: str
    section: str
    text: str             # what gets embedded: "title / section\n\nbody"

    def payload(self) -> dict:
        return {"doc_id": self.doc_id, "doc_type": self.doc_type, "title": self.title,
                "section": self.section, "text": self.text}


def _sections(body: str) -> tuple[str, list[tuple[str, str]]]:
    title_m = re.match(r"# (.+)\n", body)
    title = title_m.group(1).strip() if title_m else ""
    rest = body[title_m.end():] if title_m else body
    parts = re.split(r"^## (.+)$", rest, flags=re.M)
    out = [("Overview", parts[0].strip())] if parts[0].strip() else []
    out += [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts), 2)]
    return title, out


def _split_long(text: str) -> list[str]:
    words = text.split()
    if len(words) <= MAX_WORDS:
        return [text]
    paras, out, cur = text.split("\n\n"), [], []
    for p in paras:
        if cur and len(" ".join(cur + [p]).split()) > MAX_WORDS:
            out.append("\n\n".join(cur))
            cur = []
        cur.append(p)
    if cur:
        out.append("\n\n".join(cur))
    return out


def chunk_doc(meta: dict, body: str) -> list[tuple[str, str]]:
    """(section, body) pairs for one document, small sections merged into the next one."""
    title, secs = _sections(body)
    merged: list[tuple[str, str]] = []
    pending_name, pending_text = [], []
    for name, text in secs:
        pending_name.append(name)
        pending_text.append(text)
        if len(" ".join(pending_text).split()) >= MIN_WORDS:
            merged.append((" + ".join(pending_name), "\n\n".join(pending_text)))
            pending_name, pending_text = [], []
    if pending_text:
        if merged:
            n, t = merged.pop()
            merged.append((n + " + " + " + ".join(pending_name), t + "\n\n" + "\n\n".join(pending_text)))
        else:
            merged.append((" + ".join(pending_name), "\n\n".join(pending_text)))
    out = []
    for name, text in merged:
        for piece in _split_long(text):
            out.append((name, f"{title} / {name}\n\n{piece}"))
    return out


def load_chunks(data: Path = DATA) -> list[Chunk]:
    chunks: list[Chunk] = []
    for folder in FOLDERS:
        for p in sorted((data / folder).glob("*.md")):
            meta, body = read_doc(p)
            title = _sections(body)[0]
            for section, text in chunk_doc(meta, body):
                chunks.append(Chunk(len(chunks), meta["id"], meta["type"], title, section, text))
    return chunks
