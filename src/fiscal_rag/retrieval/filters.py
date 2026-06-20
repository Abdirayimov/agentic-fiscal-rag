"""Effective-date post-filtering.

We over-fetch, then drop any article version not in force on the question's
``as_of`` date. On a narrow corpus this is trivial and needs no versioned
index — the validity window lives in chunk metadata and is checked in Python.
"""

from __future__ import annotations

from datetime import date

from fiscal_rag.schema import RetrievedChunk


def effective_date_filter(
    results: list[RetrievedChunk], as_of: date | None
) -> list[RetrievedChunk]:
    """Keep only results in force on ``as_of`` (all of them if ``as_of`` is None)."""
    if as_of is None:
        return results
    return [r for r in results if r.chunk.is_in_force(as_of)]
