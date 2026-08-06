"""Tabular Q-learning — deliberately inspectable.

The Q-table is a plain dict keyed by the discrete state, so you can diff two
policies cell-by-cell. That is what the planned transfer-learning experiment
needs: warm-start on QQS, low-exploration fine-tune on ish-haqi, then diff —
the *expectation* is that the changed cells cluster in the ``ambiguous``
states, but that run has not been done yet, so it is a prediction and not a
result. Swap in a DQN behind the same interface when the state is made
continuous.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Protocol, cast

from fiscal_rag.orchestration.actions import ALL_ACTIONS, Action
from fiscal_rag.orchestration.state import State

StateKey = tuple[int, int, int, int, int]


class Environment(Protocol):
    """What :func:`train` and :func:`evaluate` need from an environment.

    Kept structural so training rigs, replay harnesses and the synthetic
    fixtures in the test suite can all be passed without a shared base class.
    """

    def reset(self) -> State: ...

    def step(self, action: Action) -> tuple[State | None, float, bool]: ...


class QTable:
    """An epsilon-greedy tabular Q-learner."""

    def __init__(
        self,
        alpha: float = 0.4,
        gamma: float = 0.95,
        epsilon: float = 0.2,
        seed: int = 0,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self._rng = random.Random(seed)
        self.q: dict[StateKey, dict[Action, float]] = defaultdict(
            lambda: {a: 0.0 for a in ALL_ACTIONS}
        )

    def best_action(self, state: State) -> Action:
        """Greedy action; ties broken by the fixed action order."""
        row = self.q[state.as_key()]
        return max(ALL_ACTIONS, key=lambda a: row[a])

    def select(self, state: State, explore: bool = True) -> Action:
        """Epsilon-greedy action selection."""
        if explore and self._rng.random() < self.epsilon:
            return self._rng.choice(ALL_ACTIONS)
        return self.best_action(state)

    def update(
        self, state: State, action: Action, reward: float, nxt: State | None, done: bool
    ) -> None:
        """One TD(0) update."""
        key = state.as_key()
        target = reward
        if not done and nxt is not None:
            target += self.gamma * max(self.q[nxt.as_key()].values())
        self.q[key][action] += self.alpha * (target - self.q[key][action])

    def greedy_policy(self) -> dict[StateKey, Action]:
        """The current greedy policy, for inspection / diffing."""
        return {k: max(ALL_ACTIONS, key=lambda a: v[a]) for k, v in self.q.items()}

    def set_exploration(self, epsilon: float) -> None:
        """Lower epsilon for low-exploration transfer fine-tuning."""
        self.epsilon = epsilon

    def save(self, path: str | Path) -> None:
        """Serialise the learned Q-values (plus hyperparameters) to JSON.

        The format is deliberately human-diffable: one ``[state_key, row]``
        pair per cell, actions by name — `diff` on two saved tables is the
        transfer-learning inspection the module docstring describes.
        """
        payload = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "q": [
                [list(key), {action.value: value for action, value in row.items()}]
                for key, row in sorted(self.q.items())
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> QTable:
        """Rebuild a :class:`QTable` from :meth:`save` output, loss-free."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        table = cls(alpha=data["alpha"], gamma=data["gamma"], epsilon=data["epsilon"])
        for raw_key, row in data["q"]:
            key = cast(StateKey, tuple(int(k) for k in raw_key))
            table.q[key] = {Action(name): float(value) for name, value in row.items()}
        return table


def train(
    env: Environment, qtable: QTable, episodes: int, min_epsilon: float = 0.02
) -> list[float]:
    """Run ``episodes`` of Q-learning against ``env``. Returns per-episode return.

    Epsilon is linearly annealed from its initial value down to ``min_epsilon``
    so exploration is high early and the policy settles late. ``env`` must
    expose ``reset() -> State`` and ``step(Action) -> (State | None, float, bool)``.
    """
    start_eps = qtable.epsilon
    returns: list[float] = []
    for i in range(episodes):
        qtable.epsilon = max(min_epsilon, start_eps * (1.0 - i / max(1, episodes)))
        state = env.reset()
        total = 0.0
        done = False
        while not done:
            action = qtable.select(state, explore=True)
            nxt, reward, done = env.step(action)
            qtable.update(state, action, reward, nxt, done)
            total += reward
            if nxt is not None:
                state = nxt
        returns.append(total)
    qtable.epsilon = min_epsilon
    return returns


def evaluate(env: Environment, qtable: QTable, episodes: int) -> float:
    """Mean return of the *greedy* policy (no exploration) over ``episodes``."""
    total = 0.0
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            action = qtable.select(state, explore=False)
            nxt, reward, done = env.step(action)
            total += reward
            if nxt is not None:
                state = nxt
    return total / max(1, episodes)
