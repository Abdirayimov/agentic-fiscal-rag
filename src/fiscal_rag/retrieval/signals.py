"""The three observable retrieval signals the policy is allowed to see.

Crucially this module does NOT take ground truth. It reports only what an
online system can actually observe — top similarity, how many chunks clear the
cutoff, and whether the top hits conflict. "Was the right article found" is
deliberately absent; it exists only in the training reward.
"""

from __future__ import annotations

from fiscal_rag.schema import RetrievalSignals, RetrievedChunk


def compute_signals(
    results: list[RetrievedChunk],
    similarity_cutoff: float,
    ambiguity_margin: float,
) -> RetrievalSignals:
    """Derive ``{confidence, n_relevant, ambiguous}`` from ranked results.

    Args:
        results: hybrid results, already effective-date filtered, RRF-ranked.
        similarity_cutoff: cosine floor for a chunk to count as relevant.
        ambiguity_margin: if the two strongest hits are within this cosine
            margin but point at different articles/versions, flag ambiguity.
    """
    if not results:
        return RetrievalSignals(confidence=0.0, n_relevant=0, ambiguous=False)

    # Calibrated similarity is the dense cosine; RRF is only for ranking.
    sims = sorted((r.dense_score for r in results), reverse=True)
    confidence = max(0.0, sims[0])
    n_relevant = sum(1 for s in sims if s >= similarity_cutoff)

    ambiguous = False
    if len(results) >= 2:
        by_sim = sorted(results, key=lambda r: r.dense_score, reverse=True)
        a, b = by_sim[0], by_sim[1]
        close = abs(a.dense_score - b.dense_score) <= ambiguity_margin
        both_relevant = b.dense_score >= similarity_cutoff
        conflict = (a.chunk.modda != b.chunk.modda) or (a.chunk.version != b.chunk.version)
        ambiguous = close and both_relevant and conflict

    return RetrievalSignals(
        confidence=round(confidence, 4), n_relevant=n_relevant, ambiguous=ambiguous
    )
