"""Formula registry + dispatch.

Each formula is a separate, test-covered function registered with the
arguments it requires. ``calculate`` dispatches by name, validates that every
argument is present, runs the function, and returns an :class:`AuditRecord`
binding the result to the article/version it was computed under.

``is_tool_ready`` is the deterministic check the RL state uses: given the
parameters retrieval surfaced, can the formula actually be called?
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from fiscal_rag.audit import AuditRecord


class CalcError(ValueError):
    """Raised when a formula is dispatched without all required arguments."""


@dataclass
class FormulaSpec:
    """A registered formula and the arguments it needs."""

    name: str
    domain: str
    fn: Callable[..., float]
    required_params: list[str]
    doc: str


REGISTRY: dict[str, FormulaSpec] = {}


def register(
    name: str, domain: str, required_params: list[str], doc: str
) -> Callable[[Callable[..., float]], Callable[..., float]]:
    """Decorator registering ``fn`` under ``name``."""

    def deco(fn: Callable[..., float]) -> Callable[..., float]:
        REGISTRY[name] = FormulaSpec(name, domain, fn, required_params, doc)
        return fn

    return deco


def is_tool_ready(name: str, available: dict[str, float]) -> bool:
    """True iff every argument ``name`` requires is present in ``available``."""
    spec = REGISTRY.get(name)
    if spec is None:
        return False
    return all(p in available for p in spec.required_params)


def calculate(
    name: str,
    *,
    applied_modda: str,
    version: str,
    source: str,
    **params: float,
) -> AuditRecord:
    """Dispatch formula ``name`` and return an audit record of the result."""
    spec = REGISTRY.get(name)
    if spec is None:
        raise CalcError(f"unknown formula: {name!r}")
    missing = [p for p in spec.required_params if p not in params]
    if missing:
        raise CalcError(f"{name}: missing arguments {missing}")
    inputs = {p: float(params[p]) for p in spec.required_params}
    value = spec.fn(**inputs)
    return AuditRecord(
        function=name,
        applied_modda=applied_modda,
        version=version,
        source=source,
        inputs=inputs,
        value=value,
    )


# --------------------------------------------------------------------------- #
# Registered formulas. Rates/thresholds come from the retrieved article's
# table; bases come from the user. Nothing here is invented at answer time.
# --------------------------------------------------------------------------- #
@register(
    "soliq_summasi",
    domain="any",
    required_params=["baza_som", "stavka_foiz"],
    doc="Soliq summasi = baza * stavka / 100 (QQS, daromad solig'i, ijtimoiy soliq).",
)
def soliq_summasi(baza_som: float, stavka_foiz: float) -> float:
    """Generic ``base * rate%`` tax amount, rounded to tiyin."""
    return round(baza_som * stavka_foiz / 100.0, 2)


@register(
    "qqs_ajratish",
    domain="qqs",
    required_params=["summa_qqs_bilan", "stavka_foiz"],
    doc="QQS bilan summadan QQS qismini ajratish (back-out).",
)
def qqs_ajratish(summa_qqs_bilan: float, stavka_foiz: float) -> float:
    """Back out the VAT component already included in a gross amount."""
    return round(summa_qqs_bilan * stavka_foiz / (100.0 + stavka_foiz), 2)


@register(
    "royxat_majburiy",
    domain="qqs",
    required_params=["aylanma_som", "royxat_chegarasi_som"],
    doc="Aylanma chegaradan oshganda majburiy ro'yxat (1.0=ha, 0.0=yo'q).",
)
def royxat_majburiy(aylanma_som: float, royxat_chegarasi_som: float) -> float:
    """Whether turnover crosses the mandatory-registration threshold."""
    return 1.0 if aylanma_som >= royxat_chegarasi_som else 0.0
