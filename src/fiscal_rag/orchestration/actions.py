"""The four-action space."""

from __future__ import annotations

from enum import Enum


class Action(str, Enum):
    """What the policy may choose at each step.

    RETRIEVE  — fetch (more) evidence from the index.
    CALCULATE — dispatch a deterministic formula (only sane when tool-ready).
    ANSWER    — commit to an answer from the evidence on hand.
    ESCALATE  — hand off to a human (the learned, and gated, safe exit).
    """

    RETRIEVE = "RETRIEVE"
    CALCULATE = "CALCULATE"
    ANSWER = "ANSWER"
    ESCALATE = "ESCALATE"


ALL_ACTIONS: list[Action] = list(Action)
