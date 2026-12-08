"""PDF -> text, choosing per page between the text layer and OCR.

A page with a usable text layer is read directly (fast, exact). A page without one (a scan, a photo, a
"print to image") goes through OCR: RapidOCR (PaddleOCR models on ONNX Runtime, CPU, no system install).

Two real problems handled here, both found in these PDFs:
- ligatures: the text layer has "certiﬁcate" with the single character U+FB01; NFKC normalization fixes it,
  or BM25 and exact matching never see the word "certificate";
- tables: the text layer returns a table cell by cell, one per line ("Time\n(UTC-3)\nEvent\n04:45\n..."). The
  table is re-read with PyMuPDF's table finder and rendered as "| 04:45 | event |" rows.
"""
from __future__ import annotations

import time
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf

MIN_TEXT_CHARS = 40      # fewer characters than this on a page: treat it as an image


@dataclass
class Parsed:
    doc_id: str
    text: str
    method: str          # "text" | "ocr" | "mixed"
    pages: int
    seconds: float


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)            # ﬁ -> fi, non-breaking spaces -> spaces
    lines = [ln.rstrip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln.strip())


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def ocr_page(page: pymupdf.Page, dpi: int = 200) -> str:
    """OCR one page. Boxes come back unordered: group them into lines by their vertical centre, then sort each
    line left to right, so a table row reads "10:07 On-call engineer detects ..." on one line."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    result, _ = _ocr_engine()(img)
    if not result:
        return ""
    boxes = sorted(((float(np.mean([p[1] for p in b])), float(min(p[0] for p in b)), t) for b, t, _ in result))
    height = np.median([abs(b[2][1] - b[0][1]) for b, _, _ in result]) or 10
    lines, current, last_y = [], [], None
    for y, x, t in boxes:
        if last_y is not None and y - last_y > height * 0.6:
            lines.append(" ".join(t for _, t in sorted(current)))
            current = []
        current.append((x, t))
        last_y = y
    lines.append(" ".join(t for _, t in sorted(current)))
    return "\n".join(lines)


def text_page(page: pymupdf.Page) -> str:
    """Text layer, with tables re-rendered as rows instead of one cell per line."""
    tables = page.find_tables().tables
    if not tables:
        return page.get_text()
    parts, top = [], 0.0
    for tab in sorted(tables, key=lambda t: t.bbox[1]):
        above = pymupdf.Rect(0, top, page.rect.width, tab.bbox[1])
        parts.append(page.get_text(clip=above))
        rows = [" | ".join((c or "").replace("\n", " ") for c in row) for row in tab.extract()]
        parts.append("\n".join(f"| {r} |" for r in rows))
        top = tab.bbox[3]
    parts.append(page.get_text(clip=pymupdf.Rect(0, top, page.rect.width, page.rect.height)))
    return "\n".join(parts)


def parse_pdf(path: Path, force_ocr: bool = False) -> Parsed:
    t = time.perf_counter()
    doc = pymupdf.open(path)
    texts, methods = [], set()
    for page in doc:
        layer = page.get_text()
        if not force_ocr and len(layer.strip()) >= MIN_TEXT_CHARS:
            texts.append(text_page(page))
            methods.add("text")
        else:
            texts.append(ocr_page(page))
            methods.add("ocr")
    method = methods.pop() if len(methods) == 1 else "mixed"
    return Parsed(path.stem, clean("\n".join(texts)), method, doc.page_count, round(time.perf_counter() - t, 2))
