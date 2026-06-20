"""The retrieval entry point used by the CLI and the RL agent.

Wires the layers together: embed the query with the *same* backend that built
the index, hybrid-search, over-fetch, effective-date post-filter, then derive
the observable signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from fiscal_rag.config import RetrievalConfig
from fiscal_rag.retrieval.filters import effective_date_filter
from fiscal_rag.retrieval.hybrid import hybrid_search
from fiscal_rag.retrieval.signals import compute_signals
from fiscal_rag.schema import RetrievalSignals, RetrievedChunk
from fiscal_rag.storage.embedder import Embedder, get_embedder
from fiscal_rag.storage.index import Index


@dataclass
class RetrievalResult:
    """What one retrieval call returns to the orchestrator."""

    results: list[RetrievedChunk]
    signals: RetrievalSignals


class Retriever:
    """Stateful retriever bound to a loaded index and its embedder."""

    def __init__(
        self,
        index: Index,
        config: RetrievalConfig | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.index = index
        self.config = config or RetrievalConfig()
        # Query must be embedded by the backend that built the index.
        self.embedder = embedder or get_embedder(index.embedder_name, index.dim)

    def search(self, query: str, as_of: date | None = None) -> RetrievalResult:
        """Retrieve for ``query`` as of ``as_of`` and compute signals."""
        enc = self.embedder.encode([query])
        q_dense, q_sparse = enc.dense[0], enc.sparse[0]

        fetched = hybrid_search(
            self.index.chunks,
            self.index.dense,
            self.index.sparse,
            q_dense,
            q_sparse,
            over_fetch=self.config.over_fetch,
            rrf_k=self.config.rrf_k,
        )
        filtered = effective_date_filter(fetched, as_of)
        top = filtered[: self.config.top_k]
        signals = compute_signals(
            top, self.config.similarity_cutoff, self.config.ambiguity_margin
        )
        return RetrievalResult(results=top, signals=signals)
