"""Calibrated training simulator.

This closes the biggest gap in a naive RL-over-RAG design: a policy trained in a
fictional environment is optimal only for the fiction. The simulator's signal
distributions are meant to be **calibrated to real BGE-M3** before training —
you label 30-50 real (question, article) pairs, run them through the real
retriever, and fit the means/spreads and the ambiguity base-rate below. Skip
that step and every accuracy/transfer number reflects the simulator, not the
system.

The hidden truth (is the question answerable, was the right article found) lives
in the env and is revealed to the policy *only* through noisy observable
signals — never directly. That is what makes a policy trained here transfer to
the real retriever.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from fiscal_rag.config import RewardConfig
from fiscal_rag.orchestration.actions import Action
from fiscal_rag.orchestration.reward import reward_for
from fiscal_rag.orchestration.state import State, encode_state
from fiscal_rag.schema import RetrievalSignals


@dataclass
class CalibrationProfile:
    """Retrieval-signal distributions, fit to the real retriever per domain.

    The defaults are placeholders. The QQS (source) domain is crisp; the
    ish-haqi (target) domain raises ``ambiguity_base_rate`` and lowers the
    answerable-confidence mean — which is precisely the shift the transfer
    warm-start must re-calibrate for.
    """

    p_answerable: float = 0.7
    p_needs_calc: float = 0.6
    conf_mean_answerable: float = 0.64
    conf_std_answerable: float = 0.08
    conf_mean_unanswerable: float = 0.33
    conf_std_unanswerable: float = 0.10
    ambiguity_base_rate: float = 0.12
    tool_ready_rate: float = 0.85
    p_find_per_retrieve: float = 0.85

    @staticmethod
    def target_domain() -> CalibrationProfile:
        """A harder profile standing in for the ish-haqi (payroll) domain."""
        return CalibrationProfile(
            p_answerable=0.65,
            conf_mean_answerable=0.58,
            conf_mean_unanswerable=0.38,
            ambiguity_base_rate=0.28,
        )


class LawSimEnv:
    """A calibrated MDP: one episode = one question.

    Exposes the ``reset()`` / ``step()`` interface :func:`policy.train` expects.
    """

    def __init__(
        self,
        profile: CalibrationProfile | None = None,
        reward: RewardConfig | None = None,
        max_steps: int = 6,
        seed: int = 0,
    ) -> None:
        self.profile = profile or CalibrationProfile()
        self.reward_cfg = reward or RewardConfig()
        self.max_steps = max_steps
        self._rng = random.Random(seed)
        self._reset_hidden()

    # ----- hidden truth, never exposed directly to the policy -----
    def _reset_hidden(self) -> None:
        p = self.profile
        self.answerable = self._rng.random() < p.p_answerable
        self.needs_calc = self._rng.random() < p.p_needs_calc
        self.right_found = False
        self.calc_done = False
        self.steps_left = self.max_steps
        self._conf = 0.0
        self._nrel = 0
        self._ambig = False
        self._tool_ready = False

    def _observe(self) -> State:
        signals = RetrievalSignals(
            confidence=self._conf, n_relevant=self._nrel, ambiguous=self._ambig
        )
        return encode_state(signals, self._tool_ready, self.steps_left)

    def _sample_after_retrieve(self) -> None:
        p = self.profile
        if self.answerable and self._rng.random() < p.p_find_per_retrieve:
            self.right_found = True
        if self.answerable:
            mean, std = p.conf_mean_answerable, p.conf_std_answerable
            self._conf = max(0.0, min(1.0, self._rng.gauss(mean, std)))
            self._nrel = 2 if self._rng.random() < 0.7 else 1
        else:
            mean, std = p.conf_mean_unanswerable, p.conf_std_unanswerable
            self._conf = max(0.0, min(1.0, self._rng.gauss(mean, std)))
            self._nrel = 1 if self._rng.random() < 0.5 else 0
        amb_rate = p.ambiguity_base_rate * (2.0 if not self.answerable else 1.0)
        self._ambig = self._rng.random() < min(1.0, amb_rate)
        if self.answerable and self.needs_calc:
            self._tool_ready = self._rng.random() < p.tool_ready_rate

    def reset(self) -> State:
        self._reset_hidden()
        return self._observe()

    def step(self, action: Action) -> tuple[State | None, float, bool]:
        self.steps_left -= 1
        cfg = self.reward_cfg

        if action is Action.RETRIEVE:
            self._sample_after_retrieve()
            reward = reward_for(action, answered_correctly=False, should_escalate=False, cfg=cfg)
        elif action is Action.CALCULATE:
            if self._tool_ready:
                self.calc_done = True
                # Consume tool-readiness: the quantity is now computed, so the
                # next observable state has tool_ready=0 and the policy can
                # commit to ANSWER. This keeps `calc_done` out of the state
                # (the architecture's 5-tuple) while staying Markov.
                self._tool_ready = False
            reward = reward_for(action, answered_correctly=False, should_escalate=False, cfg=cfg)
        elif action is Action.ANSWER:
            correct = self.right_found and (self.calc_done or not self.needs_calc)
            reward = cfg.step_cost + reward_for(
                action, answered_correctly=correct, should_escalate=False, cfg=cfg
            )
            return None, reward, True
        else:  # ESCALATE
            # Escalation is "correct" only for a genuinely unanswerable or
            # ambiguous question — NOT merely because nothing was retrieved yet.
            # Tying it to `right_found` would make escalation free before any
            # retrieval and hand the policy the "always escalate" optimum.
            should = (not self.answerable) or self._ambig
            reward = cfg.step_cost + reward_for(
                action, answered_correctly=False, should_escalate=should, cfg=cfg
            )
            return None, reward, True

        if self.steps_left <= 0:
            return None, reward, True
        return self._observe(), reward, False
