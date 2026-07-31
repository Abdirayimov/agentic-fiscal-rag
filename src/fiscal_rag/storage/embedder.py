"""Embedding backends behind one interface.

The production backend is **BGE-M3**, which gives dense *and* learned sparse
(lexical) weights from a single pass — so no separate ``tsvector``/Postgres
lexical index is needed. For tests and CI a dependency-free
:class:`HashingEmbedder` stands in: it is fully deterministic and needs no
2 GB model download, so the package runs end-to-end on any machine.

Both produce the same :class:`EncodeResult` shape, so the index and retrieval
layers never know which backend ran — only that the index manifest records it.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import Protocol

import numpy as np

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass
class EncodeResult:
    """Output of an embedder over a batch of texts.

    Attributes:
        dense: ``(n, dim)`` float32, L2-normalized so a dot product is cosine.
        sparse: per-text ``{token: weight}`` maps (token space is
            embedder-internal but self-consistent between query and document).
    """

    dense: np.ndarray
    sparse: list[dict[str, float]]


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> EncodeResult: ...


def sparse_dot(a: dict[str, float], b: dict[str, float]) -> float:
    """Lexical matching score: dot product over shared tokens."""
    if len(a) > len(b):
        a, b = b, a
    return float(sum(w * b.get(t, 0.0) for t, w in a.items()))


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


# --------------------------------------------------------------------------- #
# Deterministic, dependency-free fallback.
# --------------------------------------------------------------------------- #
class HashingEmbedder:
    """Hashing embedder: signed char-trigram hashing (dense) + word tf (sparse).

    Deterministic across processes (uses ``zlib.crc32``, not the salted builtin
    ``hash``), so two index builds on the same corpus are byte-identical.
    """

    name = "hashing"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _dense_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        padded = f"  {text.lower()}  "
        for i in range(len(padded) - 2):
            tri = padded[i : i + 3]
            h = zlib.crc32(tri.encode("utf-8"))
            idx = h % self.dim
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def encode(self, texts: list[str]) -> EncodeResult:
        dense = np.vstack([self._dense_one(t) for t in texts]).astype(np.float32)
        sparse: list[dict[str, float]] = []
        for t in texts:
            counts: dict[str, float] = {}
            for tok in _tokenize(t):
                counts[tok] = counts.get(tok, 0.0) + 1.0
            # log-tf damping, the usual lexical weighting
            sparse.append({k: 1.0 + np.log(v) for k, v in counts.items()})
        return EncodeResult(dense=dense, sparse=sparse)


# --------------------------------------------------------------------------- #
# Production backend.
# --------------------------------------------------------------------------- #
class BGEM3Embedder:
    """BGE-M3 dense + learned-sparse, loaded lazily (heavy import + download)."""

    name = "bge-m3"

    def __init__(self, dim: int = 1024, use_fp16: bool = False) -> None:
        self.dim = dim
        self._use_fp16 = use_fp16
        self._model = None

    def _ensure(self) -> None:
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel  # heavy: imported on demand

            self._model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=self._use_fp16)

    def encode(self, texts: list[str]) -> EncodeResult:
        self._ensure()
        model = self._model
        assert model is not None  # _ensure() populated it
        out = model.encode(texts, return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense = np.asarray(out["dense_vecs"], dtype=np.float32)
        # BGE-M3 dense vectors are already unit-norm, but normalize defensively.
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        dense = dense / np.clip(norms, 1e-12, None)
        sparse = [{str(k): float(v) for k, v in d.items()} for d in out["lexical_weights"]]
        return EncodeResult(dense=dense, sparse=sparse)


def get_embedder(name: str, dim: int = 1024) -> Embedder:
    """Factory: ``"hashing"`` (default, no deps) or ``"bge-m3"`` (production)."""
    if name == "bge-m3":
        return BGEM3Embedder(dim=dim)
    if name == "hashing":
        return HashingEmbedder(dim=dim)
    raise ValueError(f"unknown embedder: {name!r}")
