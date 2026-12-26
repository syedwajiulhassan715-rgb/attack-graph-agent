"""Tests for eval/metrics.py with hand-checkable literals."""

import pytest

from kgagent.eval.metrics import (
    GroupRow,
    auroc,
    auroc_interval,
    group_scores,
    markdown_table,
    set_scores,
    wilson_interval,
)

# --- set_scores ----------------------------------------------------------------------------


def test_partial_overlap():
    # hits = {b, c}: P = 2/3, R = 2/3, F1 = 2/3
    s = set_scores(["a", "b", "c"], ["b", "c", "d"])
    assert s.precision == pytest.approx(2 / 3)
    assert s.recall == pytest.approx(2 / 3)
    assert s.f1 == pytest.approx(2 / 3)
    assert s.exact_match is False


def test_asymmetric_overlap():
    # pred {a}, gold {a, b}: P = 1, R = 1/2, F1 = 2 * 1 * 0.5 / 1.5 = 2/3
    s = set_scores(["a"], ["a", "b"])
    assert s.precision == pytest.approx(1.0)
    assert s.recall == pytest.approx(0.5)
    assert s.f1 == pytest.approx(2 / 3)
    assert s.exact_match is False


def test_disjoint():
    s = set_scores(["a"], ["b"])
    assert (s.precision, s.recall, s.f1, s.exact_match) == (0.0, 0.0, 0.0, False)


def test_empty_prediction():
    s = set_scores([], ["a", "b"])
    assert (s.precision, s.recall, s.f1, s.exact_match) == (0.0, 0.0, 0.0, False)


def test_empty_gold():
    s = set_scores(["a"], [])
    assert (s.precision, s.recall, s.f1, s.exact_match) == (0.0, 0.0, 0.0, False)


def test_empty_vs_empty_is_perfect():
    s = set_scores([], [])
    assert (s.precision, s.recall, s.f1, s.exact_match) == (1.0, 1.0, 1.0, True)


def test_duplicates_ignored():
    # pred as a set is {a, b}; gold {a}: P = 1/2, R = 1, F1 = 2/3
    s = set_scores(["a", "a", "b", "b"], ["a", "a"])
    assert s.precision == pytest.approx(0.5)
    assert s.recall == pytest.approx(1.0)
    assert s.f1 == pytest.approx(2 / 3)


def test_exact_match_ignores_order_and_duplicates():
    s = set_scores(["b", "a", "a"], ["a", "b"])
    assert (s.precision, s.recall, s.f1, s.exact_match) == (1.0, 1.0, 1.0, True)


def test_accepts_iterators():
    s = set_scores((x for x in "ab"), iter(["a"]))
    assert s.precision == pytest.approx(0.5)


# --- group_scores / markdown_table ---------------------------------------------------------


def _row(set_: str, hops: int, p: float, r: float, f1: float, em: bool) -> dict:
    return {"set": set_, "hops": hops, "precision": p, "recall": r, "f1": f1, "exact_match": em}


ROWS = [
    _row("complete", 2, 1.0, 0.5, 0.6, False),
    _row("complete", 1, 1.0, 1.0, 1.0, True),
    _row("complete", 1, 0.5, 0.0, 0.0, False),
    _row("incomplete", 1, 0.0, 0.0, 0.0, False),
]


def test_group_scores_two_keys_sorted_and_averaged():
    out = group_scores(ROWS, ["set", "hops"])
    assert [r.group for r in out] == [
        {"set": "complete", "hops": 1},
        {"set": "complete", "hops": 2},
        {"set": "incomplete", "hops": 1},
    ]
    assert [r.n for r in out] == [2, 1, 1]
    first = out[0]
    assert first.precision == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert first.recall == pytest.approx(0.5)  # (1.0 + 0.0) / 2
    assert first.f1 == pytest.approx(0.5)  # (1.0 + 0.0) / 2
    assert first.exact_match == pytest.approx(0.5)  # 1 of 2
    assert out[1].f1 == pytest.approx(0.6)
    assert out[2].exact_match == pytest.approx(0.0)


def test_group_scores_overall():
    (overall,) = group_scores(ROWS, [])
    assert overall.group == {}
    assert overall.n == 4
    assert overall.precision == pytest.approx(2.5 / 4)
    assert overall.recall == pytest.approx(1.5 / 4)
    assert overall.f1 == pytest.approx(1.6 / 4)
    assert overall.exact_match == pytest.approx(0.25)


def test_group_scores_empty_rows():
    assert group_scores([], ["set"]) == []


def test_markdown_table_exact():
    rows = [
        GroupRow(group={"hops": 1}, n=2, precision=0.75, recall=0.5, f1=0.5, exact_match=0.5),
        GroupRow(group={"hops": 2}, n=1, precision=1.0, recall=2 / 3, f1=0.8, exact_match=0.0),
    ]
    expected = (
        "| hops | n | P | R | F1 | EM |\n"
        "|---|---|---|---|---|---|\n"
        "| 1 | 2 | 0.75 | 0.50 | 0.50 | 0.50 |\n"
        "| 2 | 1 | 1.00 | 0.67 | 0.80 | 0.00 |\n"
    )
    assert markdown_table(rows, ["hops"], digits=2) == expected


def test_markdown_table_no_keys_default_digits():
    expected = (
        "| n | P | R | F1 | EM |\n|---|---|---|---|---|\n| 4 | 0.625 | 0.375 | 0.400 | 0.250 |\n"
    )
    assert markdown_table(group_scores(ROWS, []), []) == expected


# --- auroc ---------------------------------------------------------------------------------


def test_auroc_perfect():
    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == pytest.approx(1.0)


def test_auroc_inverted():
    assert auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == pytest.approx(0.0)


def test_auroc_all_tied():
    assert auroc([0.5, 0.5, 0.5, 0.5], [True, False, True, False]) == pytest.approx(0.5)


def test_auroc_mixed_by_hand():
    # positives: 0.9, 0.7   negatives: 0.8, 0.6, 0.5   -> 2 * 3 = 6 pairs
    # 0.9 beats 0.8, 0.6, 0.5           -> 3
    # 0.7 loses to 0.8, beats 0.6, 0.5  -> 2
    # AUROC = 5 / 6
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    labels = [True, False, True, False, False]
    assert auroc(scores, labels) == pytest.approx(5 / 6)


def test_auroc_with_tie_by_hand():
    # positives: 0.9, 0.7   negatives: 0.7, 0.3   -> 4 pairs
    # 0.9 beats 0.7, 0.3                 -> 2
    # 0.7 ties 0.7 (0.5), beats 0.3 (1)  -> 1.5
    # AUROC = 3.5 / 4 = 0.875
    assert auroc([0.9, 0.7, 0.7, 0.3], [True, True, False, False]) == pytest.approx(0.875)


def test_auroc_single_class_is_none():
    assert auroc([0.1, 0.2], [True, True]) is None
    assert auroc([0.1, 0.2], [False, False]) is None
    assert auroc([], []) is None


def test_auroc_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        auroc([0.1, 0.2], [True])


# --- intervals -----------------------------------------------------------------------------


def test_auroc_interval_contains_estimate_and_is_seeded():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    labels = [True, True, False, True, False, True, False, False]
    low, high = auroc_interval(scores, labels)
    assert 0.0 <= low < auroc(scores, labels) < high <= 1.0
    assert auroc_interval(scores, labels) == (low, high)


def test_auroc_interval_perfect_separation_and_single_class():
    assert auroc_interval([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == (1.0, 1.0)
    assert auroc_interval([0.9, 0.8], [True, True]) is None


def test_wilson_interval():
    # 5 of 10: textbook value 0.237 to 0.763
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    # 10 of 10: upper end is 1, lower end is n / (n + z^2) = 10 / 13.84
    assert wilson_interval(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson_interval(0, 0) is None
