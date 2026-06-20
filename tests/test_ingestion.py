"""Ingestion: chunking, table extraction, effective-date join, quality gate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fiscal_rag.ingestion import check_quality, parse_kv_table, parse_value

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_chunk_count(corpus_chunks):
    assert len(corpus_chunks) == 20


def test_article_versioning_chain(corpus_chunks):
    v258 = {c.version: c for c in corpus_chunks if c.modda == "258"}
    assert set(v258) == {"v2023", "v2019"}
    # current redaction is 12%, prior is 15%
    assert v258["v2023"].table_params["stavka_foiz"] == 12.0
    assert v258["v2019"].table_params["stavka_foiz"] == 15.0
    # validity windows do not overlap
    assert v258["v2019"].valid_to < v258["v2023"].valid_from


def test_effective_date_membership(corpus_chunks):
    v258 = {c.version: c for c in corpus_chunks if c.modda == "258"}
    assert v258["v2023"].is_in_force(date(2024, 1, 1))
    assert not v258["v2023"].is_in_force(date(2021, 1, 1))
    assert v258["v2019"].is_in_force(date(2021, 1, 1))


def test_quality_gate_passes():
    for name in ("qqs", "ish_haqi"):
        r = check_quality(
            ROOT / "corpus" / "docx" / f"{name}.docx",
            ROOT / "corpus" / "golden" / f"{name}.golden.json",
        )
        assert r.strategy == "style"
        assert r.accuracy == 1.0
        assert r.passed(0.95)
        assert not r.issues


def test_parse_value_formats():
    assert parse_value("12") == 12.0
    assert parse_value("1 000 000") == 1_000_000.0
    assert parse_value("12,5") == 12.5
    assert parse_value("0.1") == 0.1


def test_parse_kv_table_skips_header():
    rows = [
        ["Parametr", "Qiymat", "Izoh"],
        ["stavka_foiz", "12", "QQS"],
        ["royxat_chegarasi_som", "1000000000", "chegara"],
    ]
    params = parse_kv_table(rows)
    assert params == {"stavka_foiz": 12.0, "royxat_chegarasi_som": 1_000_000_000.0}
