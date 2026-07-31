"""On-disk, DB-less index.

Three sidecar files, all keyed by chunk index, plus a manifest:

* ``dense.npy``     — ``(n, dim)`` float32 dense embeddings.
* ``sparse.json``   — list of ``{token: weight}`` lexical maps.
* ``meta.parquet``  — chunk metadata (modda, dates, version, table params...).
* ``manifest.json`` — which embedder produced it, dims, counts.

On a narrow corpus this is all you need: cosine is one matmul, the lexical
score is a dict dot product. FAISS would be a convenience, not a necessity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from fiscal_rag.schema import Chunk
from fiscal_rag.storage.embedder import Embedder

_META_COLUMNS = [
    "chunk_id",
    "modda",
    "title",
    "bob",
    "domain",
    "source",
    "text",
    "valid_from",
    "valid_to",
    "version",
    "table_params",
]


@dataclass
class Index:
    """An in-memory view of the on-disk index."""

    dense: np.ndarray  # (n, dim) float32, unit-norm rows
    sparse: list[dict[str, float]]
    chunks: list[Chunk]
    embedder_name: str
    dim: int

    def __len__(self) -> int:
        return len(self.chunks)


def build_index(chunks: list[Chunk], embedder: Embedder, index_dir: str | Path) -> Index:
    """Embed ``chunks`` once and persist the four index files."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    texts = [c.text for c in chunks]
    res = embedder.encode(texts)

    np.save(index_dir / "dense.npy", res.dense)
    (index_dir / "sparse.json").write_text(
        json.dumps(res.sparse, ensure_ascii=False), encoding="utf-8"
    )

    rows = [
        {
            "chunk_id": c.chunk_id,
            "modda": c.modda,
            "title": c.title,
            "bob": c.bob,
            "domain": c.domain,
            "source": c.source,
            "text": c.text,
            "valid_from": c.valid_from.isoformat(),
            "valid_to": c.valid_to.isoformat(),
            "version": c.version,
            "table_params": json.dumps(c.table_params, ensure_ascii=False),
        }
        for c in chunks
    ]
    pd.DataFrame(rows, columns=_META_COLUMNS).to_parquet(index_dir / "meta.parquet", index=False)

    (index_dir / "manifest.json").write_text(
        json.dumps(
            {"embedder": embedder.name, "dim": embedder.dim, "n_chunks": len(chunks)},
            indent=2,
        ),
        encoding="utf-8",
    )
    return Index(res.dense, res.sparse, chunks, embedder.name, embedder.dim)


def load_index(index_dir: str | Path) -> Index:
    """Load a previously built index from disk."""
    index_dir = Path(index_dir)
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    dense = np.load(index_dir / "dense.npy")
    sparse = json.loads((index_dir / "sparse.json").read_text(encoding="utf-8"))

    df = pd.read_parquet(index_dir / "meta.parquet")
    chunks: list[Chunk] = []
    for _, r in df.iterrows():
        chunks.append(
            Chunk(
                chunk_id=int(r["chunk_id"]),
                modda=str(r["modda"]),
                title=str(r["title"]),
                bob=str(r["bob"]),
                domain=str(r["domain"]),
                source=str(r["source"]),
                text=str(r["text"]),
                valid_from=date.fromisoformat(r["valid_from"]),
                valid_to=date.fromisoformat(r["valid_to"]),
                version=str(r["version"]),
                table_params=json.loads(r["table_params"]),
            )
        )
    return Index(dense, sparse, chunks, manifest["embedder"], manifest["dim"])
