"""Article-level chunking of ``.docx`` law documents.

One article (``modda``) becomes one chunk. Splitting is multi-stage so it
degrades gracefully across the messy variety of real legal ``.docx`` files:

1. **Heading style** — the clean case: each article is a Word heading.
2. **Regex** — ``^<n>-modda`` / ``<n> модда`` (Latin + Cyrillic) when no
   heading styles survive a copy-paste.
3. **Bold + preceding blank line** — last-resort typographic heuristic.

Effective-date / version / domain metadata is joined from the curated sidecar
(``<name>.meta.json``) keyed by heading text; rate tables are lifted
structurally by :mod:`fiscal_rag.ingestion.tables`. Keeping dates in the
sidecar and rates in the parsed table mirrors how the two arrive in practice:
amendment metadata vs the document body.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from fiscal_rag.ingestion.tables import parse_kv_table
from fiscal_rag.schema import OPEN_ENDED, Chunk

# Latin + Cyrillic "modda"/"модда", optionally prefixed by the article number.
_ARTICLE_RE = re.compile(r"^\s*\d+\s*[-.\s]?\s*(modda|модда)\b", re.IGNORECASE)
_HEADING_STYLE_RE = re.compile(r"^Heading [1-9]$")


@dataclass
class ParsedArticle:
    """A single article as recovered from the document, pre-metadata-join."""

    heading: str
    text: str
    table_params: dict[str, float] = field(default_factory=dict)


def _norm(s: str) -> str:
    """Collapse whitespace so sidecar keys join reliably to parsed headings."""
    return " ".join(s.split())


def _style_name(p: Paragraph) -> str:
    """Style name of a paragraph, or "" when the run carries no style."""
    return p.style.name or "" if p.style is not None else ""


def _iter_body(doc: DocxDocument) -> Iterator[tuple[str, Paragraph | Table]]:
    """Yield (kind, obj) for paragraphs and tables in true document order.

    python-docx exposes paragraphs and tables separately; we walk the body XML
    so a rate table stays attached to the article heading that precedes it.
    """
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield "p", Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield "tbl", Table(child, doc)


def _choose_strategy(paragraphs: list[Paragraph]) -> str:
    """Pick the heading-detection strategy this document supports."""
    if any(_HEADING_STYLE_RE.match(_style_name(p)) for p in paragraphs):
        return "style"
    if any(_ARTICLE_RE.match(p.text) for p in paragraphs):
        return "regex"
    return "bold"


def _is_heading(p: Paragraph, strategy: str, prev_blank: bool) -> bool:
    if strategy == "style":
        return bool(_HEADING_STYLE_RE.match(_style_name(p)))
    if strategy == "regex":
        return bool(_ARTICLE_RE.match(p.text))
    # bold + preceding blank line
    runs = p.runs
    return bool(p.text.strip()) and prev_blank and bool(runs) and bool(runs[0].bold)


def _table_rows(table: Table) -> list[list[str]]:
    return [[cell.text for cell in row.cells] for row in table.rows]


def parse_docx(path: str | Path) -> tuple[list[ParsedArticle], str]:
    """Parse one ``.docx`` into articles. Returns ``(articles, strategy_used)``."""
    doc = Document(str(path))
    paragraphs = [p for kind, p in _iter_body(doc) if kind == "p" and isinstance(p, Paragraph)]
    strategy = _choose_strategy(paragraphs)

    articles: list[ParsedArticle] = []
    current: ParsedArticle | None = None
    body_lines: list[str] = []
    prev_blank = True

    def flush() -> None:
        nonlocal current, body_lines
        if current is not None:
            current.text = "\n".join(body_lines).strip()
            articles.append(current)
        body_lines = []

    for kind, obj in _iter_body(doc):
        if kind == "tbl":
            if current is not None and isinstance(obj, Table):
                current.table_params.update(parse_kv_table(_table_rows(obj)))
            continue
        assert isinstance(obj, Paragraph)
        p = obj
        text = p.text.strip()
        # Skip the level-0 document title.
        if _style_name(p) in {"Title"}:
            prev_blank = True
            continue
        if _is_heading(p, strategy, prev_blank):
            flush()
            current = ParsedArticle(heading=_norm(text), text="")
        elif current is not None and text:
            body_lines.append(text)
        prev_blank = not text
    flush()
    return articles, strategy


def _parse_date(s: str) -> date:
    return date.fromisoformat(s) if s and s != OPEN_ENDED.isoformat() else OPEN_ENDED


def load_corpus(docx_dir: str | Path) -> list[Chunk]:
    """Parse every ``.docx`` in ``docx_dir`` into globally-numbered chunks.

    Each document's ``<name>.meta.json`` sidecar supplies the effective-date,
    version, domain and chapter for each article (joined on heading text). An
    article with no sidecar entry still becomes a chunk, with default metadata.
    """
    docx_dir = Path(docx_dir)
    chunks: list[Chunk] = []
    cid = 0
    for docx_path in sorted(docx_dir.glob("*.docx")):
        sidecar_path = docx_path.with_suffix(".meta.json")
        sidecar = (
            json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.exists() else {}
        )
        sidecar = {_norm(k): v for k, v in sidecar.items()}
        articles, _ = parse_docx(docx_path)
        for art in articles:
            meta = sidecar.get(art.heading, {})
            # Recover the article number from sidecar, else from the heading.
            modda = meta.get("modda") or _heading_modda(art.heading)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    modda=modda,
                    title=meta.get("title", art.heading),
                    bob=meta.get("bob", ""),
                    domain=meta.get("domain", "umumiy"),
                    source=docx_path.name,
                    text=f"{art.heading}\n{art.text}".strip(),
                    valid_from=_parse_date(meta.get("valid_from", "")),
                    valid_to=_parse_date(meta.get("valid_to", "")),
                    version=meta.get("version", "v1"),
                    table_params=art.table_params,
                )
            )
            cid += 1
    return chunks


def _heading_modda(heading: str) -> str:
    m = re.match(r"\s*(\d+)", heading)
    return m.group(1) if m else "?"
