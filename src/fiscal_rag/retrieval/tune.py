"""Threshold tuning by grid search on a small validation set.

The cutoff and ``k`` matter: too loose and extra articles come back, lifting
``ambiguous`` needlessly; too tight and the right article is filtered out. We
grid-search them against a handful of labelled (question -> gold article)
pairs and pick the operating point with the best recall, breaking ties toward
fewer spurious ambiguity flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from fiscal_rag.config import RetrievalConfig
from fiscal_rag.retrieval.retriever import Retriever
from fiscal_rag.storage.index import Index


@dataclass
class ValExample:
    """One labelled validation query."""

    query: str
    gold_modda: str
    as_of: date | None = None


@dataclass
class GridResult:
    """Best operating point found, with its measured behaviour."""

    top_k: int
    similarity_cutoff: float
    recall: float
    ambiguity_rate: float


def grid_search(
    index: Index,
    validation: list[ValExample],
    k_grid: list[int],
    cutoff_grid: list[float],
) -> GridResult:
    """Return the (k, cutoff) that maximises recall, then minimises ambiguity."""
    best: GridResult | None = None
    for k in k_grid:
        for cutoff in cutoff_grid:
            cfg = RetrievalConfig(top_k=k, similarity_cutoff=cutoff)
            r = Retriever(index, cfg)
            hits = 0
            ambig = 0
            for ex in validation:
                out = r.search(ex.query, ex.as_of)
                if any(rc.chunk.modda == ex.gold_modda for rc in out.results):
                    hits += 1
                if out.signals.ambiguous:
                    ambig += 1
            n = max(1, len(validation))
            cand = GridResult(k, cutoff, hits / n, ambig / n)
            if best is None or (cand.recall, -cand.ambiguity_rate) > (
                best.recall,
                -best.ambiguity_rate,
            ):
                best = cand
    assert best is not None
    return best
