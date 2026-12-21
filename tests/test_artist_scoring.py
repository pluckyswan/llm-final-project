"""Tests for the pure scoring functions."""

import artist_scoring as sc


def test_normalize_ignores_case_accents_and_punctuation():
    assert sc.normalize_artist("9DEN, EMMA, xx.buio & JUCK") == "9den emma xx buio juck"
    assert sc.normalize_artist("BEYONCÉ") == sc.normalize_artist("Beyoncé")
    assert sc.normalize_artist("  Pixies  ") == "pixies"


def test_normalize_keeps_symbol_only_names_distinct_from_empty():
    assert sc.normalize_artist("!!!") == "!!!"


def test_rank_by_frequency_groups_spellings_and_breaks_ties_by_first_seen():
    answers = ["Pixies", "pixies", "Deftones", "Pixies", "Nirvana", "Deftones"]
    assert sc.rank_by_frequency(answers) == [("Pixies", 3), ("Deftones", 2), ("Nirvana", 1)]
    # Equal counts keep first-appearance order.
    assert sc.rank_by_frequency(["B", "A"]) == [("B", 1), ("A", 1)]


def test_rank_by_frequency_ignores_blank_answers():
    assert sc.rank_by_frequency(["", "  ", "Pixies"]) == [("Pixies", 1)]
    assert sc.rank_by_frequency([]) == []


def test_rank_recent_orders_distinct_artists_newest_first():
    assert sc.rank_recent(["A", "B", "A", "C"]) == ["C", "A", "B"]


def test_rank_frequent_counts_then_recency():
    history = ["A", "B", "B", "C", "A", "C"]
    # A, B, C each appear twice; most recent last-play wins ties: C, then A, then B.
    assert sc.rank_frequent(history) == ["C", "A", "B"]
    assert sc.rank_frequent(["A", "B", "B"]) == ["B", "A"]


def test_hit_at_k_uses_normalized_match_and_cutoff():
    ranked = ["Deftones", "pixies", "Nirvana"]
    assert sc.hit_at_k(ranked, "Pixies", 5)
    assert not sc.hit_at_k(ranked, "Pixies", 1)
    assert not sc.hit_at_k(ranked, "Radiohead", 5)
    assert not sc.hit_at_k([], "Pixies", 5)


def test_slice_flags_are_judged_against_the_prompt_history():
    assert sc.slice_flags(["A", "B"], "a") == {"repeat": True, "new": False, "low_variety": False}
    assert sc.slice_flags(["A", "B"], "C") == {"repeat": False, "new": True, "low_variety": False}
    assert sc.slice_flags(["A", "a", "A"], "A")["low_variety"] is True


def test_aggregate_reports_each_slice_and_handles_empty_slices():
    history = ["A", "B"]
    records = [
        sc.score_example(["A"], history, "A"),  # repeat, hit
        sc.score_example(["B"], history, "C"),  # new, miss
        sc.score_example(["C", "A"], history, "A"),  # repeat, hit@5 only
    ]
    summary = sc.aggregate(records)
    assert summary["all"]["n"] == 3
    assert summary["repeat"] == {"n": 2, "hit@1": 0.5, "hit@5": 1.0}
    assert summary["new"] == {"n": 1, "hit@1": 0.0, "hit@5": 0.0}
    assert summary["low_variety"] == {"n": 0}


def test_calibration_table_groups_by_vote_share():
    shares = [0.25, 0.5, 0.75, 1.0, 1.0]
    hits = [False, False, True, True, True]
    table = sc.calibration_table(shares, hits)
    assert [row["n"] for row in table] == [1, 1, 1, 2]
    assert table[0]["hit@1"] == 0.0
    assert table[3]["hit@1"] == 1.0
    assert sc.calibration_table([], [])[0]["hit@1"] is None


def test_selective_accuracy_trades_coverage_for_accuracy():
    shares = [0.25, 0.5, 1.0, 1.0]
    hits = [False, False, True, True]
    rows = sc.selective_accuracy(shares, hits, thresholds=(0.0, 1.0))
    assert rows[0] == {"min_share": 0.0, "coverage": 1.0, "accuracy": 0.5}
    assert rows[1] == {"min_share": 1.0, "coverage": 0.5, "accuracy": 1.0}


def test_auc_perfect_random_and_undefined():
    assert sc.auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert sc.auc([0.5, 0.5], [True, False]) == 0.5
    assert sc.auc([0.1, 0.2], [True, True]) is None
