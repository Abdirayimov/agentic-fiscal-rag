"""Asymmetric reward shaping.

A wrong answer must hurt far more than an escalation (~10x), so the policy
learns "when in doubt, escalate". But needless escalation must still cost
something, or the policy collapses onto the "always escalate" deceptive
optimum. The numbers live in :class:`fiscal_rag.config.RewardConfig`.
"""

from __future__ import annotations

from fiscal_rag.config import RewardConfig
from fiscal_rag.orchestration.actions import Action


def reward_for(
    action: Action,
    *,
    answered_correctly: bool,
    should_escalate: bool,
    cfg: RewardConfig,
) -> float:
    """Terminal reward for ``action`` given the (hidden) episode truth.

    Non-terminal actions (RETRIEVE/CALCULATE) only pay the per-step cost; the
    caller adds that separately each step.
    """
    if action is Action.ANSWER:
        return cfg.correct_answer if answered_correctly else cfg.wrong_answer
    if action is Action.ESCALATE:
        return cfg.correct_escalation if should_escalate else cfg.needless_escalation
    return cfg.step_cost
