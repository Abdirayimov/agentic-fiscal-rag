"""Deterministic, test-covered compute layer.

The policy never invents a number. Arithmetic lives here, in registered,
unit-tested functions. ``CALCULATE`` dispatches to one of them; the policy only
fills arguments — which the retrieved article supplies (rate, threshold) and
the user supplies (base).
"""

from fiscal_rag.compute.registry import (
    REGISTRY,
    CalcError,
    FormulaSpec,
    calculate,
    is_tool_ready,
    register,
)

__all__ = [
    "REGISTRY",
    "CalcError",
    "FormulaSpec",
    "calculate",
    "is_tool_ready",
    "register",
]
