"""Ingestion: ``.docx`` law documents -> structured, article-level chunks."""

from fiscal_rag.ingestion.chunker import ParsedArticle, load_corpus, parse_docx
from fiscal_rag.ingestion.quality_gate import QualityReport, check_quality
from fiscal_rag.ingestion.tables import parse_kv_table, parse_value

__all__ = [
    "ParsedArticle",
    "QualityReport",
    "check_quality",
    "load_corpus",
    "parse_docx",
    "parse_kv_table",
    "parse_value",
]
