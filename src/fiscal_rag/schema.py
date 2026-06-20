"""Core data structures shared across ingestion, storage and retrieval.

A :class:`Chunk` is one article (``modda``) of a law document. It carries the
metadata the retrieval and compute layers depend on: the effective-date range
that powers versioning, the structured rate table parameters lifted out of the
document, and provenance for the audit trail.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

# A wide-open sentinel for "no end date". Comparisons stay simple if every
# chunk has a concrete upper bound rather than ``None`` sprinkled through the
# filter logic.
OPEN_ENDED = date(9999, 12, 31)


class Chunk(BaseModel):
    """One article of a law document, plus everything downstream layers need.

    Attributes:
        chunk_id: Stable 0-based index into the on-disk arrays (dense/sparse).
        modda: Article number as printed in the source, e.g. ``"258"``.
        title: Article heading.
        bob: Chapter (``bob``) the article belongs to.
        domain: Coarse domain tag used for evaluation splits and the
            transfer-learning story, e.g. ``"qqs"`` or ``"ish_haqi"``.
        source: Source document filename, for provenance.
        text: Article body, the unit that gets embedded.
        valid_from: First date the article version is in force.
        valid_to: Last date in force; :data:`OPEN_ENDED` if still current.
        version: Human label for the version, e.g. ``"v2023"``.
        table_params: Structured ``key -> value`` parameters lifted out of any
            rate table in the article (e.g. ``{"stavka_foiz": 12.0}``). These
            never go through the embedder as prose; they flow to the compute
            layer as arguments.
    """

    chunk_id: int
    modda: str
    title: str
    bob: str = ""
    domain: str = "umumiy"
    source: str = ""
    text: str
    valid_from: date = date(1991, 9, 1)
    valid_to: date = OPEN_ENDED
    version: str = "v1"
    table_params: dict[str, float] = Field(default_factory=dict)

    def is_in_force(self, as_of: date) -> bool:
        """Whether this article version is in force on ``as_of``."""
        return self.valid_from <= as_of <= self.valid_to


class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval, annotated with its fused score."""

    chunk: Chunk
    score: float
    dense_score: float = 0.0
    sparse_score: float = 0.0


class RetrievalSignals(BaseModel):
    """The *only* three observable signals the RL policy is allowed to see.

    Keeping the policy's state restricted to these (never "was the right
    article found") is the central correctness condition: ground truth must
    stay hidden in the reward, surfaced to the policy only as noisy signal.

    Attributes:
        confidence: Top fused similarity in ``[0, 1]``.
        n_relevant: Number of chunks above the similarity cutoff.
        ambiguous: True when two top hits are close in score but conflict
            (different article or different version) — the policy should lean
            toward escalation.
    """

    confidence: float
    n_relevant: int
    ambiguous: bool
