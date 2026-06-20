"""Typed configuration, loaded from YAML and validated at load time.

Config is YAML, validated with Pydantic — not flag spaghetti. Every layer
takes its slice of :class:`AppConfig`.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class IngestConfig(BaseModel):
    """Ingestion-layer knobs."""

    docx_dir: Path = Path("corpus/docx")
    golden_dir: Path = Path("corpus/golden")
    # Minimum article-parsing accuracy (vs the golden annotation) below which
    # ingestion fails the quality gate and refuses to publish an index.
    min_parse_accuracy: float = 0.95


class StorageConfig(BaseModel):
    """Where the DB-less index artifacts live."""

    index_dir: Path = Path("data/index")
    # "bge-m3" for the production backend, "hashing" for the dependency-free
    # deterministic fallback used by tests/CI.
    embedder: str = "hashing"
    dense_dim: int = 1024


class RetrievalConfig(BaseModel):
    """Hybrid-retrieval and signal-thresholding knobs (grid-search tunable)."""

    over_fetch: int = 20
    top_k: int = 5
    rrf_k: int = 60
    similarity_cutoff: float = 0.45
    # Two top hits within this score margin, on different article/version,
    # count as ``ambiguous``.
    ambiguity_margin: float = 0.06


class RewardConfig(BaseModel):
    """Asymmetric reward shaping for the RL policy.

    A wrong answer must hurt far more than an escalation (~10x), or the policy
    learns to bluff; but over-escalation must still cost something, or it
    collapses onto the "always escalate" deceptive optimum.
    """

    correct_answer: float = 10.0
    wrong_answer: float = -30.0
    correct_escalation: float = 3.0
    needless_escalation: float = -2.0
    step_cost: float = -0.3


class AgentConfig(BaseModel):
    """RL orchestration knobs."""

    max_steps: int = 6
    epsilon: float = 0.3      # initial exploration; annealed during training
    alpha: float = 0.1
    gamma: float = 0.95
    # Production-only hard HITL gate (NOT applied during training).
    hard_gate_min_confidence: float = 0.30
    reward: RewardConfig = Field(default_factory=RewardConfig)


class AppConfig(BaseModel):
    """Top-level config tree."""

    ingest: IngestConfig = Field(default_factory=IngestConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> AppConfig:
        """Load config from ``path``; fall back to all defaults if ``None``."""
        if path is None:
            return cls()
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)
