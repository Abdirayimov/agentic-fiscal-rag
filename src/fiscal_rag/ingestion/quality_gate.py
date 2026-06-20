"""The ingestion quality gate.

Parsing accuracy is measured against a hand-made "gold standard" annotation.
If accuracy falls below the configured floor, ingestion refuses to publish an
index — a silent parsing regression must never reach retrieval. This layer is
where 30-40% of project effort goes, so it gets a real metric, not a vibe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from fiscal_rag.ingestion.chunker import parse_docx


@dataclass
class QualityReport:
    """Outcome of checking parsed articles against the golden annotation."""

    source: str
    expected: int
    parsed: int
    headings_matched: int
    table_params_matched: int
    table_params_expected: int
    strategy: str
    issues: list[str] = field(default_factory=list)

    @property
    def heading_accuracy(self) -> float:
        return self.headings_matched / self.expected if self.expected else 1.0

    @property
    def table_accuracy(self) -> float:
        if not self.table_params_expected:
            return 1.0
        return self.table_params_matched / self.table_params_expected

    @property
    def accuracy(self) -> float:
        """Combined gate score: every expected heading and rate must land."""
        denom = self.expected + self.table_params_expected
        if not denom:
            return 1.0
        return (self.headings_matched + self.table_params_matched) / denom

    def passed(self, threshold: float) -> bool:
        return self.accuracy >= threshold


def check_quality(docx_path: str | Path, golden_path: str | Path) -> QualityReport:
    """Compare parsing of ``docx_path`` against ``golden_path``."""
    golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    articles, strategy = parse_docx(docx_path)

    parsed_by_heading = {a.heading: a for a in articles}
    expected_articles = golden["articles"]

    headings_matched = 0
    tp_matched = 0
    tp_expected = 0
    issues: list[str] = []

    for exp in expected_articles:
        heading = " ".join(exp["heading"].split())
        art = parsed_by_heading.get(heading)
        if art is None:
            issues.append(f"missing article: {heading!r}")
            tp_expected += len(exp.get("table_params", {}))
            continue
        headings_matched += 1
        for key, value in exp.get("table_params", {}).items():
            tp_expected += 1
            got = art.table_params.get(key)
            if got is not None and abs(got - float(value)) < 1e-6:
                tp_matched += 1
            else:
                issues.append(
                    f"{heading!r}: param {key}={value} not recovered (got {got})"
                )

    return QualityReport(
        source=golden["source"],
        expected=len(expected_articles),
        parsed=len(articles),
        headings_matched=headings_matched,
        table_params_matched=tp_matched,
        table_params_expected=tp_expected,
        strategy=strategy,
        issues=issues,
    )
