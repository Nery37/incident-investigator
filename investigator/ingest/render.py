"""Make the PDF corpus for the document-processing phase. No LLM, deterministic.

    python -m investigator.ingest.render

- data/pdfs/digital/PM-*.pdf  20 postmortems as real PDFs (text layer, timeline as a table, two-column header)
- data/pdfs/scanned/PM-*.pdf  8 of them as "scans": the page rasterized at low resolution, slightly rotated,
                               with noise and JPEG compression, so the PDF has NO text layer (needs OCR)

The front matter (the answer key) is not printed: the extractor must find date, severity, cause etc. in the
prose, as with a real postmortem exported from Confluence or scanned from paper.
"""
from __future__ import annotations

import html
import io
import random
import re

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from investigator.config import DATA
from investigator.datagen.generate import read_doc

PDFS = DATA / "pdfs"
N_DIGITAL, N_SCANNED, SEED = 20, 8, 5
CSS = """
body { font-family: sans-serif; font-size: 9.5pt; line-height: 1.35; }
h1 { font-size: 14pt; } h2 { font-size: 11pt; margin-top: 8pt; }
table { border-collapse: collapse; width: 100%; } td, th { border: 0.5pt solid #888; padding: 2pt 4pt; }
th { background: #eee; } code { font-family: monospace; font-size: 8.5pt; }
"""


def pick() -> tuple[list[str], list[str]]:
    ids = sorted(p.stem for p in (DATA / "postmortems").glob("*.md"))
    rng = random.Random(SEED)
    digital = sorted(rng.sample(ids, N_DIGITAL))
    return digital, sorted(rng.sample(digital, N_SCANNED))


def _inline(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)


def to_html(body: str) -> str:
    """Tiny Markdown -> HTML for these documents. Timeline bullets ("- 07:07: text") become a table, the
    layout that trips naive text extraction the most."""
    out, in_list, in_timeline, section = [], False, False, ""

    def close():
        nonlocal in_list, in_timeline
        if in_list:
            out.append("</ul>")
        if in_timeline:
            out.append("</table>")
        in_list = in_timeline = False

    for line in body.splitlines():
        s = line.strip()
        if not s or s == "---":
            close()
            continue
        if s.startswith("#"):
            close()
            level = min(len(s) - len(s.lstrip("#")), 2)
            section = s.lstrip("# ").lower()
            out.append(f"<h{level}>{_inline(s.lstrip('# '))}</h{level}>")
            continue
        m = re.match(r"^[-*]\s+\**(\d{1,2}:\d{2})\**[:\s-]+(.*)$", s)
        if section.startswith("timeline") and m:
            if not in_timeline:
                close()
                out.append("<table><tr><th>Time (UTC-3)</th><th>Event</th></tr>")
                in_timeline = True
            out.append(f"<tr><td>{m.group(1)}</td><td>{_inline(m.group(2))}</td></tr>")
            continue
        if s.startswith(("- ", "* ")):
            if not in_list:
                close()
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(s[2:])}</li>")
            continue
        close()
        out.append(f"<p>{_inline(s)}</p>")
    close()
    return "\n".join(out)


def digital_pdf(body: str) -> bytes:
    story = pymupdf.Story(html=to_html(body), user_css=CSS)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    page, where = pymupdf.paper_rect("a4"), pymupdf.paper_rect("a4") + (48, 48, -48, -48)
    more = True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    doc.subset_fonts()                      # embed only the glyphs used: ~165 KB -> a few KB per file
    return doc.tobytes(garbage=4, deflate=True)


def scan(pdf: bytes, seed: int, dpi: int = 110) -> bytes:
    """Rasterize each page like a cheap office scanner: grey, rotated ~1 degree, noisy, JPEG. No text layer."""
    rng = np.random.default_rng(seed)
    src, out = pymupdf.open(stream=pdf, filetype="pdf"), pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        img = img.rotate(float(rng.uniform(-1.2, 1.2)), expand=True, fillcolor=255, resample=Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 14, (img.height, img.width))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4))
        jpg = io.BytesIO()
        img.save(jpg, "JPEG", quality=55)
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=jpg.getvalue())
    return out.tobytes(garbage=3, deflate=True)


def main() -> None:
    digital, scanned = pick()
    for sub in ("digital", "scanned"):
        (PDFS / sub).mkdir(parents=True, exist_ok=True)
    for i, doc_id in enumerate(digital):
        _, body = read_doc(DATA / "postmortems" / f"{doc_id}.md")
        pdf = digital_pdf(body)
        (PDFS / "digital" / f"{doc_id}.pdf").write_bytes(pdf)
        if doc_id in scanned:
            (PDFS / "scanned" / f"{doc_id}.pdf").write_bytes(scan(pdf, seed=SEED + i))
    print(f"{len(digital)} digital, {len(scanned)} scanned -> {PDFS}")


if __name__ == "__main__":
    main()
