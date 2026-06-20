"""Deterministic compute layer: formulas, dispatch, audit, tool-readiness."""

from __future__ import annotations

import pytest

from fiscal_rag.compute import CalcError, calculate, is_tool_ready
from fiscal_rag.compute.registry import qqs_ajratish, royxat_majburiy, soliq_summasi


def test_soliq_summasi():
    assert soliq_summasi(5_000_000, 12.0) == 600_000.0


def test_qqs_back_out():
    # 1,120,000 gross at 12% contains 120,000 of VAT
    assert qqs_ajratish(1_120_000, 12.0) == 120_000.0


def test_registration_threshold():
    assert royxat_majburiy(2_000_000_000, 1_000_000_000) == 1.0
    assert royxat_majburiy(500_000_000, 1_000_000_000) == 0.0


def test_calculate_produces_audit():
    audit = calculate(
        "soliq_summasi",
        applied_modda="258",
        version="v2023",
        source="qqs.docx",
        baza_som=5_000_000,
        stavka_foiz=12.0,
    )
    assert audit.value == 600_000.0
    assert audit.applied_modda == "258"
    assert audit.version == "v2023"
    assert audit.function == "soliq_summasi"
    assert audit.inputs == {"baza_som": 5_000_000.0, "stavka_foiz": 12.0}


def test_calculate_missing_argument_raises():
    with pytest.raises(CalcError):
        calculate("soliq_summasi", applied_modda="258", version="v1", source="x", baza_som=1.0)


def test_tool_ready():
    assert is_tool_ready("soliq_summasi", {"baza_som": 1.0, "stavka_foiz": 12.0})
    assert not is_tool_ready("soliq_summasi", {"stavka_foiz": 12.0})
    assert not is_tool_ready("nonexistent", {})
