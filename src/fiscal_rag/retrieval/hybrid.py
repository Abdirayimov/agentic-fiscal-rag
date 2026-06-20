"""Hybrid (dense + sparse) retrieval fused with Reciprocal Rank Fusion.

Dense gives semantic recall; sparse (lexical) anchors exact terms like article
numbers and rate keywords. RRF combines the two *rankings* — robust to the fact
that cosine and lexical scores live on different scales.
"""

from __future__ import annotations

import numpy as np

from fiscal_rag.schema import Chunk, RetrievedChunk
from fiscal_rag.storage.embedder import sparse_dot


def _ranks(scores: np.ndarray) -> np.ndarray:
    """0-based rank of each element (highest score -> rank 0)."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(scores))
    return ranks


def hybrid_search(
    chunks: list[Chunk],
    dense: np.ndarray,
    sparse: list[dict[str, float]],
    q_dense: np.ndarray,
    q_sparse: dict[str, float],
    over_fetch: int,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Score every chunk, fuse with RRF, return the top ``over_fetch``.

    ``RetrievedChunk.score`` is the fused RRF score (used for ranking);
    ``dense_score`` is the raw cosine (used downstream as the calibrated
    similarity for confidence/cutoff), ``sparse_score`` the lexical dot.
    """
    cos = dense @ q_dense                                   # (n,) cosine, rows unit-norm
    lex = np.array([sparse_dot(q_sparse, d) for d in sparse], dtype=np.float32)

    rrf = 1.0 / (rrf_k + _ranks(cos)) + 1.0 / (rrf_k + _ranks(lex))
    top = np.argsort(-rrf, kind="stable")[:over_fetch]

    return [
        RetrievedChunk(
            chunk=chunks[i],
            score=float(rrf[i]),
            dense_score=float(cos[i]),
            sparse_score=float(lex[i]),
        )
        for i in top
    ]
