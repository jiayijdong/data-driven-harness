import math

import pytest

from harness.metrics import OVERALL, Counts, count_outcomes, reliability_table
from harness.schema import FIELD_NAMES, NULL


def verdicts(incorrect=()):
    return {name: {"verdict": "incorrect" if name in incorrect else "correct", "reason": ""} for name in FIELD_NAMES}


def test_outcome_depends_on_verdict_and_on_whether_the_field_is_filled():
    counts = Counts()
    counts.add("21.3 %", "correct")    # reported value extracted correctly
    counts.add("21.3 %", "incorrect")  # wrong or unsupported value
    counts.add(NULL, "incorrect")      # reported value missed
    counts.add(NULL, "correct")        # value not reported
    assert (counts.tp, counts.fp, counts.fn, counts.tn) == (1, 1, 1, 1)


def test_metrics_follow_the_confusion_matrix():
    counts = Counts(tp=80, fp=10, fn=4, tn=6)
    assert counts.accuracy == pytest.approx(0.86)
    assert counts.precision == pytest.approx(80 / 90)
    assert counts.recall == pytest.approx(80 / 84)
    assert counts.f1 == pytest.approx(2 * 80 / (2 * 80 + 10 + 4))
    assert math.isnan(Counts(tn=5).precision)


def test_counts_are_pooled_per_category_and_averaged_over_judges():
    record = {name: NULL for name in FIELD_NAMES}
    record.update({"Ref_DOI": "10.0000/example", "Ref_title": "A title", "JV_measured_reverse_scan_PCE": "21.3 %"})

    lenient = count_outcomes([(record, verdicts())])
    strict = count_outcomes([(record, verdicts(incorrect={"Ref_title", "Ref_journal"}))])
    assert lenient[OVERALL].total == 97 and lenient["Reference Data"].total == 4
    reference = strict["Reference Data"]
    assert (reference.tp, reference.fp, reference.fn, reference.tn) == (1, 1, 1, 1)

    rows = {row["category"]: row for row in reliability_table({"lenient": lenient, "strict": strict})}
    assert rows["Reference Data"]["accuracy_mean"] == pytest.approx(75.0)
    assert rows["Reference Data"]["accuracy_std"] == pytest.approx(25.0)
    assert rows["Reference Data"]["precision_mean"] == pytest.approx(75.0)
    assert rows["J-V Metrics"]["f1_mean"] == pytest.approx(100.0)
    assert rows["J-V Metrics"]["f1_std"] == pytest.approx(0.0)
