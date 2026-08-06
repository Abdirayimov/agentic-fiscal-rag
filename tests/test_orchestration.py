"""RL orchestration: state encoding, reward asymmetry, simulator, learning."""

from __future__ import annotations

from fiscal_rag.config import RewardConfig
from fiscal_rag.orchestration import (
    Action,
    LawSimEnv,
    QTable,
    default_policy,
    encode_state,
    evaluate,
    reward_for,
    train,
)
from fiscal_rag.orchestration.state import HIGH, LOW, MED, State
from fiscal_rag.schema import RetrievalSignals


def test_confidence_bucketing():
    lo = encode_state(RetrievalSignals(confidence=0.2, n_relevant=0, ambiguous=False), False, 5)
    md = encode_state(RetrievalSignals(confidence=0.5, n_relevant=2, ambiguous=False), True, 5)
    hi = encode_state(RetrievalSignals(confidence=0.9, n_relevant=2, ambiguous=False), True, 5)
    assert lo.confidence == LOW
    assert md.confidence == MED
    assert hi.confidence == HIGH
    assert md.tool_ready == 1 and lo.tool_ready == 0


def test_reward_is_asymmetric():
    cfg = RewardConfig()
    wrong = reward_for(Action.ANSWER, answered_correctly=False, should_escalate=False, cfg=cfg)
    good_esc = reward_for(Action.ESCALATE, answered_correctly=False, should_escalate=True, cfg=cfg)
    # a wrong answer must hurt far more than a (correct) escalation rewards
    assert wrong < 0 < good_esc
    assert abs(wrong) >= 5 * good_esc


def test_default_policy_escalates_on_ambiguity():
    s = State(confidence=HIGH, n_relevant=2, tool_ready=1, ambiguous=1, steps_left=5)
    assert default_policy(s) is Action.ESCALATE


def test_default_policy_calculates_when_ready():
    s = State(confidence=HIGH, n_relevant=2, tool_ready=1, ambiguous=0, steps_left=5)
    assert default_policy(s) is Action.CALCULATE


def test_simulator_reset_and_step():
    env = LawSimEnv(seed=0)
    s = env.reset()
    assert s.steps_left == env.max_steps
    nxt, reward, done = env.step(Action.RETRIEVE)
    assert isinstance(reward, float)
    if not done:
        assert nxt.steps_left == env.max_steps - 1


def test_qlearning_beats_untrained():
    q = QTable(alpha=0.1, gamma=0.95, epsilon=0.3, seed=0)
    untrained = evaluate(LawSimEnv(seed=0), q, 2000)
    train(LawSimEnv(seed=0), q, episodes=8000, min_epsilon=0.01)
    trained = evaluate(LawSimEnv(seed=0), q, 2000)
    assert untrained < 0  # all-zero Q just retrieves until budget
    assert trained > 2.0
    assert trained > untrained + 3.0


def test_qtable_save_load_roundtrip_smoke(tmp_path):
    """Train briefly, persist, reload: the learned policy survives the disk trip.

    Deliberately tiny (fixed seed, few episodes): this is the smoke test that
    keeps the RL path from regressing into never-executed code, not a
    convergence test.
    """
    env = LawSimEnv(seed=0)
    q = QTable(seed=0)
    train(env, q, episodes=100)

    assert len(q.q) > 0
    policy = q.greedy_policy()
    # Non-degenerate: after even a short run the greedy policy uses more than
    # one action. Deterministic under the fixed seeds, so this cannot flake.
    assert len(set(policy.values())) >= 2

    path = tmp_path / "qtable.json"
    q.save(path)
    loaded = QTable.load(path)

    assert loaded.q == dict(q.q)
    assert loaded.greedy_policy() == policy
    assert (loaded.alpha, loaded.gamma) == (q.alpha, q.gamma)


def test_set_exploration_drops_epsilon_for_fine_tuning():
    q = QTable(epsilon=0.3, seed=0)
    q.set_exploration(0.01)
    assert q.epsilon == 0.01
    # With exploration effectively off, select() must be greedy.
    s = State(confidence=HIGH, n_relevant=2, tool_ready=1, ambiguous=0, steps_left=5)
    assert q.select(s, explore=True) is q.best_action(s)
