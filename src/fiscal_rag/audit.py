"""Audit objects.

Every answer carries a reproducible trail: which article and version was
applied, which function ran, with which inputs, to produce which value, plus
the full action sequence the policy took. In accounting this is mandatory, and
it is what lets a human verify the agent rather than trust it.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class AuditRecord(BaseModel):
    """The deterministic compute step, fully reconstructable.

    Mirrors the architecture's audit object:
    ``{value, applied_modda, version, function, inputs}`` plus provenance.
    """

    function: str
    applied_modda: str
    version: str
    source: str
    inputs: dict[str, float]
    value: float


class AnswerTrace(BaseModel):
    """End-to-end trace of how one question was answered."""

    question: str
    as_of: date | None = None
    steps: list[str] = Field(default_factory=list)
    retrieved: list[dict] = Field(default_factory=list)
    calculation: AuditRecord | None = None
    escalated: bool = False
    answer: str = ""
