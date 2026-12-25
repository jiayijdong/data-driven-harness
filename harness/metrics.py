"""Extraction reliability: accuracy, precision, recall and F1 per field category.

Each field verdict falls into one cell of a confusion matrix, decided by the
judge's verdict and by whether the annotator filled the field:

=========  =========  =======================================================
value      verdict    outcome
=========  =========  =======================================================
non-Null   correct    true positive: a reported value extracted correctly
non-Null   incorrect  false positive: a wrong or unsupported value
Null       incorrect  false negative: a value the paper reports was missed
Null       correct    true negative: the paper does not report the value
=========  =========  =======================================================

Counts are pooled over all records and all fields of a category. The metrics
of each judge are computed separately; the reported score is the mean over
judges and the spread is their standard deviation.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .judge import CORRECT
from .schema import CATEGORIES, FIELDS, is_null

OVERALL = "Overall"
METRICS = ("accuracy", "precision", "recall", "f1")


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, value: Any, verdict: str) -> None:
        correct = verdict == CORRECT
        if is_null(value):
            if correct:
                self.tn += 1
            else:
                self.fn += 1
        elif correct:
            self.tp += 1
        else:
            self.fp += 1

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float:
        return _ratio(self.tp + self.tn, self.total)

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)


def count_outcomes(
    judged: Iterable[tuple[Mapping[str, Any], Mapping[str, Mapping[str, str]]]],
) -> dict[str, Counts]:
    """Pool the outcomes of one judge over ``(record, verdicts)`` pairs.

    Returns counts for ``"Overall"`` and for each of the seven categories.
    """
    counts = {name: Counts() for name in (OVERALL, *CATEGORIES)}
    for record, verdicts in judged:
        for field in FIELDS:
            verdict = verdicts[field.name]["verdict"]
            counts[OVERALL].add(record[field.name], verdict)
            counts[field.category].add(record[field.name], verdict)
    return counts


def reliability_table(per_judge: Mapping[str, Mapping[str, Counts]]) -> list[dict[str, Any]]:
    """Mean and standard deviation over judges of each metric, in percent.

    ``per_judge`` maps a judge name to the output of ``count_outcomes``. The
    standard deviation is the population standard deviation over the judges.
    """
    rows: list[dict[str, Any]] = []
    for category in (OVERALL, *CATEGORIES):
        row: dict[str, Any] = {"category": category}
        for metric in METRICS:
            values = [100.0 * getattr(counts[category], metric) for counts in per_judge.values()]
            values = [value for value in values if not math.isnan(value)]
            row[f"{metric}_mean"] = statistics.fmean(values) if values else math.nan
            row[f"{metric}_std"] = statistics.pstdev(values) if values else math.nan
        rows.append(row)
    return rows


def format_reliability_table(rows: list[dict[str, Any]]) -> str:
    header = f"{'Category':<20}" + "".join(f"{metric:>18}" for metric in METRICS)
    lines = [header, "-" * len(header)]
    for row in rows:
        cells = "".join(
            f"{row[f'{metric}_mean']:>10.2f} ± {row[f'{metric}_std']:<5.2f}" for metric in METRICS
        )
        lines.append(f"{row['category']:<20}{cells}")
    return "\n".join(lines)
