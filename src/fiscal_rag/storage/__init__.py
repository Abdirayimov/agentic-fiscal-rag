"""DB-less storage: BGE-M3 indexes once -> dense .npy + sparse dict + parquet."""

from fiscal_rag.storage.embedder import (
    EncodeResult,
    HashingEmbedder,
    get_embedder,
    sparse_dot,
)
from fiscal_rag.storage.index import Index, build_index, load_index

__all__ = [
    "EncodeResult",
    "HashingEmbedder",
    "Index",
    "build_index",
    "get_embedder",
    "load_index",
    "sparse_dot",
]
