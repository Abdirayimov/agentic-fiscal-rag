"""Observable-only state encoding — the central correctness condition.

The state is built *strictly* from signals an online system can observe:
``confidence`` (bucketed LOW/MED/HIGH), ``n_relevant`` (0/1/2+), ``tool_ready``
(deterministic: are all formula arguments present?), ``ambiguous``, and the
remaining step budget. "Was the correct article found" is **not** in the state
— it lives only in the training reward as hidden ground truth, surfaced to the
policy through noisy signals. Otherwise the policy would lean on information it
can never see at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass

from fiscal_rag.schema import RetrievalSignals

LOW, MED, HIGH = 0, 1, 2


def bucket_confidence(conf: float, low_thr: float, high_thr: float) -> int:
    """Map a continuous confidence to LOW/MED/HIGH."""
    if conf < low_thr:
        return LOW
    if conf < high_thr:
        return MED
    return HIGH


def bucket_n_relevant(n: int) -> int:
    """Map a relevant-chunk count to {0, 1, 2+}."""
    return 0 if n <= 0 else (1 if n == 1 else 2)


@dataclass(frozen=True)
class State:
    """A discrete, hashable policy state."""

    confidence: int
    n_relevant: int
    tool_ready: int
    ambiguous: int
    steps_left: int

    def as_key(self) -> tuple[int, int, int, int, int]:
        return (self.confidence, self.n_relevant, self.tool_ready, self.ambiguous, self.steps_left)


def encode_state(
    signals: RetrievalSignals,
    tool_ready: bool,
    steps_left: int,
    low_thr: float = 0.45,
    high_thr: float = 0.65,
) -> State:
    """Build the discrete state from observable signals."""
    return State(
        confidence=bucket_confidence(signals.confidence, low_thr, high_thr),
        n_relevant=bucket_n_relevant(signals.n_relevant),
        tool_ready=int(tool_ready),
        ambiguous=int(signals.ambiguous),
        steps_left=max(0, steps_left),
    )
