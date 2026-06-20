"""Structured extraction of rate tables.

Rates (VAT %, income-tax %, thresholds) usually live in tables, not prose.
Embedding a table as text destroys it; instead we lift it out as structured
``key -> value`` parameters that flow to the deterministic compute layer as
function arguments. This module is the boundary where that happens.
"""

from __future__ import annotations

# Header tokens that mark the first row of a "Parametr | Qiymat | Izoh" table.
_HEADER_KEYS = {"parametr", "ko'rsatkich", "korsatkich", "key", "kalit"}


def parse_value(raw: str) -> float:
    """Parse a numeric cell, tolerating thousands separators and decimal commas.

    ``"1 000 000"`` -> ``1000000.0``; ``"12,5"`` -> ``12.5``; ``"0.1"`` -> ``0.1``.

    Raises:
        ValueError: if the cell is not numeric (e.g. a header cell).
    """
    s = raw.strip().replace(" ", "").replace(" ", "")
    # Treat comma as a decimal separator only when there is no dot present.
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    return float(s)


def parse_kv_table(rows: list[list[str]]) -> dict[str, float]:
    """Turn the rows of a key/value rate table into ``{param: value}``.

    Column 0 is the machine key, column 1 the numeric value; any third column
    (a human note) is ignored. Header rows and non-numeric rows are skipped, so
    a ``"Parametr | Qiymat | Izoh"`` header drops out naturally.
    """
    out: dict[str, float] = {}
    for row in rows:
        if len(row) < 2:
            continue
        key = row[0].strip()
        if not key or key.lower() in _HEADER_KEYS:
            continue
        try:
            out[key] = parse_value(row[1])
        except ValueError:
            # Header or descriptive row — not a parameter.
            continue
    return out
