"""Retrieval: hybrid search, effective-date post-filter, observable signals."""

from __future__ import annotations

from datetime import date

from fiscal_rag.config import RetrievalConfig
from fiscal_rag.retrieval import Retriever, compute_signals
from fiscal_rag.schema import RetrievalSignals


def _retriever(index):
    return Retriever(index, RetrievalConfig(top_k=10, similarity_cutoff=0.0, over_fetch=20))


def test_effective_date_selects_current_version(index):
    r = _retriever(index)
    out = r.search("QQS stavkasi necha foiz", as_of=date(2024, 1, 1))
    m258 = [rc for rc in out.results if rc.chunk.modda == "258"]
    assert m258, "article 258 should be retrieved"
    assert all(rc.chunk.version == "v2023" for rc in m258)
    assert all(rc.chunk.table_params["stavka_foiz"] == 12.0 for rc in m258)


def test_effective_date_selects_prior_version(index):
    r = _retriever(index)
    out = r.search("QQS stavkasi necha foiz", as_of=date(2021, 1, 1))
    m258 = [rc for rc in out.results if rc.chunk.modda == "258"]
    assert m258
    assert all(rc.chunk.version == "v2019" for rc in m258)
    assert all(rc.chunk.table_params["stavka_foiz"] == 15.0 for rc in m258)


def test_signals_shape(index):
    out = _retriever(index).search("daromad solig'i stavkasi", as_of=date(2024, 1, 1))
    s = out.signals
    assert 0.0 <= s.confidence <= 1.0
    assert s.n_relevant >= 0
    assert isinstance(s.ambiguous, bool)


def test_empty_results_signals():
    s = compute_signals([], similarity_cutoff=0.5, ambiguity_margin=0.05)
    assert s == RetrievalSignals(confidence=0.0, n_relevant=0, ambiguous=False)
