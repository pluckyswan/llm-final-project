"""Tests for the evaluation helpers that do not need a model."""

import artist_scoring as sc
import evaluate

EXAMPLES = [
    {"messages": [], "history": ["A", "B", "B"], "target": "B"},  # repeat
    {"messages": [], "history": ["A", "B", "B"], "target": "C"},  # new
]


def test_run_rules_scores_repeat_and_new_slices_separately():
    results = evaluate.run_rules(EXAMPLES)
    recent = results["rule: most recent artists"]
    assert recent["all"]["n"] == 2
    assert recent["repeat"] == {"n": 1, "hit@1": 1.0, "hit@5": 1.0}
    # A rule that only repeats history can never name a new artist.
    assert recent["new"] == {"n": 1, "hit@1": 0.0, "hit@5": 0.0}


def test_format_table_has_a_row_per_system_and_marks_empty_slices():
    records = [sc.score_example(["B"], ["A", "B"], "B")]
    table = evaluate.format_table({"example system": sc.aggregate(records)})
    lines = table.splitlines()
    assert len(lines) == 3  # header, separator, one row
    assert lines[2].startswith("| example system | 1 | 100.0% | 100.0% | 100.0% | n/a |")
