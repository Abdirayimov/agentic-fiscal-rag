"""End-to-end agent: produces an auditable trace; gate forces escalation."""

from __future__ import annotations

from datetime import date

from fiscal_rag.config import AgentConfig, RetrievalConfig
from fiscal_rag.orchestration import FiscalAgent
from fiscal_rag.retrieval import Retriever


def _agent(index, **agent_kwargs):
    retriever = Retriever(index, RetrievalConfig(top_k=5, similarity_cutoff=0.0))
    return FiscalAgent(retriever, AgentConfig(**agent_kwargs))


def test_answer_returns_trace(index):
    trace = _agent(index).answer("QQS stavkasi necha foiz", as_of=date(2024, 1, 1))
    assert trace.steps[0] == "RETRIEVE"      # always grounds before deciding
    assert trace.answer
    assert trace.retrieved                   # evidence captured for the audit


def test_hard_gate_forces_escalation(index):
    # An impossibly high gate must override whatever the policy wants.
    trace = _agent(index, hard_gate_min_confidence=0.99).answer(
        "daromad solig'i stavkasi", as_of=date(2024, 1, 1)
    )
    assert trace.escalated
    assert "ESCALATE" in trace.steps


def test_computational_path_produces_audit(index):
    # A confident, unambiguous query drives the full retrieve->calc->answer path.
    trace = _agent(index, hard_gate_min_confidence=0.0).answer(
        "daromad solig'i stavkasi",
        as_of=date(2024, 1, 1),
        base_amount=5_000_000,
        formula="soliq_summasi",
    )
    assert trace.steps == ["RETRIEVE", "CALCULATE", "ANSWER"]
    assert not trace.escalated
    assert trace.calculation is not None
    assert trace.calculation.function == "soliq_summasi"
    assert trace.calculation.applied_modda == "381"
    assert trace.calculation.value == 600_000.0  # 5,000,000 * 12%
