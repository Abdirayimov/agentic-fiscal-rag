"""The runtime agent: drive the policy over the real retriever + compute layer.

Produces an :class:`fiscal_rag.audit.AnswerTrace` for every question. Ships with
a heuristic :func:`default_policy` so the end-to-end system answers today; pass
a trained :class:`fiscal_rag.orchestration.policy.QTable` to use a learned
policy instead. The production **hard HITL gate** lives here, not in training:
whatever the policy says, very low confidence or flagged ambiguity forces an
escalation.
"""

from __future__ import annotations

from datetime import date

from fiscal_rag.audit import AnswerTrace
from fiscal_rag.compute import REGISTRY, calculate, is_tool_ready
from fiscal_rag.config import AgentConfig
from fiscal_rag.orchestration.actions import Action
from fiscal_rag.orchestration.policy import QTable
from fiscal_rag.orchestration.state import LOW, State, encode_state
from fiscal_rag.retrieval.retriever import Retriever
from fiscal_rag.schema import RetrievalSignals, RetrievedChunk


def default_policy(state: State) -> Action:
    """Heuristic that encodes the behaviour the RL policy is meant to learn."""
    if state.ambiguous:
        return Action.ESCALATE
    if state.confidence == LOW:
        return Action.ESCALATE
    if state.tool_ready:
        return Action.CALCULATE
    return Action.ANSWER


def _default_formula(rc: RetrievedChunk | None) -> str | None:
    """Pick a formula from what the top article exposes."""
    if rc is None:
        return None
    params = rc.chunk.table_params
    if "royxat_chegarasi_som" in params:
        return "royxat_majburiy"
    if "stavka_foiz" in params:
        return "soliq_summasi"
    return None


class FiscalAgent:
    """Answers fiscal questions with an auditable retrieve/compute/answer loop."""

    def __init__(
        self,
        retriever: Retriever,
        config: AgentConfig | None = None,
        qtable: QTable | None = None,
    ) -> None:
        self.retriever = retriever
        self.config = config or AgentConfig()
        self.qtable = qtable

    def _policy(self, state: State) -> Action:
        return self.qtable.best_action(state) if self.qtable else default_policy(state)

    def answer(
        self,
        question: str,
        as_of: date | None = None,
        base_amount: float | None = None,
        formula: str | None = None,
    ) -> AnswerTrace:
        """Run the orchestration loop and return a full trace."""
        cfg = self.config
        trace = AnswerTrace(question=question, as_of=as_of)
        steps_left = cfg.max_steps
        signals = RetrievalSignals(confidence=0.0, n_relevant=0, ambiguous=False)
        results: list[RetrievedChunk] = []
        tool_ready = False
        must_answer = False
        have_retrieved = False

        def available_params(top: RetrievedChunk | None) -> dict[str, float]:
            avail = dict(top.chunk.table_params) if top else {}
            if base_amount is not None:
                avail["baza_som"] = base_amount
            return avail

        while steps_left > 0:
            state = encode_state(signals, tool_ready, steps_left)

            if not have_retrieved:
                action = Action.RETRIEVE
            elif must_answer:
                action = Action.ANSWER
            else:
                action = self._policy(state)
                # Production hard HITL gate (never applied during training).
                gate_trip = signals.confidence < cfg.hard_gate_min_confidence or signals.ambiguous
                if gate_trip and action is not Action.ESCALATE:
                    trace.steps.append("[hard-gate]")
                    action = Action.ESCALATE

            trace.steps.append(action.value)
            steps_left -= 1

            if action is Action.RETRIEVE:
                out = self.retriever.search(question, as_of)
                results, signals = out.results, out.signals
                have_retrieved = True
                top = results[0] if results else None
                chosen = formula or _default_formula(top)
                tool_ready = is_tool_ready(chosen, available_params(top)) if chosen else False
                trace.retrieved = [
                    {
                        "modda": r.chunk.modda,
                        "version": r.chunk.version,
                        "score": round(r.score, 4),
                        "confidence": round(r.dense_score, 4),
                        "table_params": r.chunk.table_params,
                    }
                    for r in results
                ]

            elif action is Action.CALCULATE:
                top = results[0]
                chosen = formula or _default_formula(top)
                if chosen is None:
                    # The policy asked to compute but the retrieved article
                    # exposes no formula we know how to apply. Hand off rather
                    # than guessing at a tax calculation.
                    trace.steps.append("[no-formula]")
                    trace.escalated = True
                    trace.answer = (
                        "Eskalatsiya: topilgan modda uchun hisoblash formulasi "
                        "aniqlanmadi — javob inson tomonidan ko'rib chiqilishi kerak."
                    )
                    return trace
                spec = REGISTRY[chosen]
                avail = available_params(top)
                trace.calculation = calculate(
                    chosen,
                    applied_modda=top.chunk.modda,
                    version=top.chunk.version,
                    source=top.chunk.source,
                    **{p: avail[p] for p in spec.required_params},
                )
                must_answer = True

            elif action is Action.ANSWER:
                trace.answer = _format_answer(results, trace, as_of)
                trace.escalated = False
                return trace

            else:  # ESCALATE
                trace.escalated = True
                trace.answer = (
                    "Eskalatsiya: ishonch past yoki ziddiyatli moddalar — "
                    "javob inson tomonidan ko'rib chiqilishi kerak."
                )
                return trace

        trace.escalated = True
        trace.answer = "Qadam byudjeti tugadi — eskalatsiya."
        return trace


def _format_answer(results: list[RetrievedChunk], trace: AnswerTrace, as_of: date | None) -> str:
    if trace.calculation is not None:
        a = trace.calculation
        return (
            f"Natija: {a.value:g}. Qo'llangan: {a.applied_modda}-modda ({a.version}), "
            f"funksiya `{a.function}`, inputlar {a.inputs}."
        )
    if not results:
        return "Tegishli modda topilmadi."
    top = results[0].chunk
    rate = top.table_params.get("stavka_foiz")
    if rate is not None:
        return f"{top.modda}-modda ({top.version}) bo'yicha stavka: {rate:g}%."
    return f"{top.modda}-modda ({top.version}): {top.title}."
