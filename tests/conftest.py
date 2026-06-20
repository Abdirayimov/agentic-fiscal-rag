"""Shared fixtures. Tests use the deterministic hashing embedder — no model
download — so the whole suite runs anywhere in well under a second."""

from __future__ import annotations

from pathlib import Path

import pytest

from fiscal_rag.ingestion import load_corpus
from fiscal_rag.storage import build_index, get_embedder, load_index

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def corpus_chunks():
    return load_corpus(ROOT / "corpus" / "docx")


@pytest.fixture(scope="session")
def index(tmp_path_factory, corpus_chunks):
    out = tmp_path_factory.mktemp("index")
    build_index(corpus_chunks, get_embedder("hashing", 256), out)
    return load_index(out)
