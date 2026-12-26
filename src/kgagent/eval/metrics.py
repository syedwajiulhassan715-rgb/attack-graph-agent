"""Metrics for set-valued answers: set P/R/F1, grouped means, tables, AUROC and intervals.

Pure Python (no numpy/sklearn) so the numbers can be checked by hand in tests.
"""

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel


class SetScores(BaseModel):
    """Scores of one predicted answer set against one gold answer set."""

    precision: float
    recall: float
    f1: float
    exact_match: bool


def set_scores(predicted: Iterable[str], gold: Iterable[str]) -> SetScores:
    """Score a predicted answer set against the gold set.

    Inputs are treated as sets, so duplicates are ignored. Conventions:

    - empty predicted and empty gold: perfect agreement, P = R = F1 = 1.0 and exact match.
    - empty predicted only: precision 0.0 (and recall 0.0, since no gold item was found).
    - empty gold only: recall 0.0 (and precision 0.0, since every prediction is wrong).
    - F1 is 0.0 when precision + recall == 0.
    - exact_match is ``set(predicted) == set(gold)``.
    """
    pred_set = set(predicted)
    gold_set = set(gold)
    if not pred_set and not gold_set:
        return SetScores(precision=1.0, recall=1.0, f1=1.0, exact_match=True)
    hits = len(pred_set & gold_set)
    precision = hits / len(pred_set) if pred_set else 0.0
    recall = hits / len(gold_set) if gold_set else 0.0
    denom = precision + recall
    f1 = 2 * precision * recall / denom if denom > 0 else 0.0
    return SetScores(precision=precision, recall=recall, f1=f1, exact_match=pred_set == gold_set)


class GroupRow(BaseModel):
    """Macro-averaged scores for one group of result rows."""

    group: dict[str, str | int]
    n: int
    precision: float
    recall: float
    f1: float
    exact_match: float


def _sort_key(values: tuple[str | int, ...]) -> tuple[tuple[bool, str | int], ...]:
    """Sort numbers before strings so mixed-type key values never raise TypeError."""
    return tuple((isinstance(v, str), v) for v in values)


def group_scores(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> list[GroupRow]:
    """Group result rows by the values of ``keys`` and macro-average their scores.

    Each row must contain every key in ``keys`` plus ``precision``, ``recall``, ``f1`` and
    ``exact_match`` (bool or 0/1). ``exact_match`` in the output is the share of exact matches.
    Groups are returned sorted by their key values. ``keys=[]`` gives one overall row; empty
    ``rows`` gives an empty list.
    """
    buckets: dict[tuple[str | int, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(tuple(row[k] for k in keys), []).append(row)

    out: list[GroupRow] = []
    for values in sorted(buckets, key=_sort_key):
        members = buckets[values]
        n = len(members)
        out.append(
            GroupRow(
                group=dict(zip(keys, values, strict=True)),
                n=n,
                precision=sum(float(r["precision"]) for r in members) / n,
                recall=sum(float(r["recall"]) for r in members) / n,
                f1=sum(float(r["f1"]) for r in members) / n,
                exact_match=sum(float(r["exact_match"]) for r in members) / n,
            )
        )
    return out


def markdown_table(rows: Sequence[GroupRow], keys: Sequence[str], digits: int = 3) -> str:
    """Render grouped scores as a GitHub markdown table: keys..., n, P, R, F1, EM.

    The returned string ends with a newline.
    """
    header = [*keys, "n", "P", "R", "F1", "EM"]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in rows:
        cells = [str(row.group[k]) for k in keys]
        cells.append(str(row.n))
        cells.extend(
            f"{v:.{digits}f}" for v in (row.precision, row.recall, row.f1, row.exact_match)
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Area under the ROC curve: P(random positive scores higher than random negative).

    Ties count 0.5. Computed as the Mann-Whitney U statistic from average ranks, O(n log n).
    Returns None if there are no positives or no negatives. Raises ValueError if the two
    sequences differ in length.
    """
    if len(scores) != len(labels):
        raise ValueError(f"length mismatch: {len(scores)} scores vs {len(labels)} labels")
    n_pos = sum(1 for lab in labels if lab)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # ranks are 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    rank_sum_pos = sum(r for r, lab in zip(ranks, labels, strict=True) if lab)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return u / (n_pos * n_neg)


def auroc_interval(
    scores: Sequence[float], labels: Sequence[bool], n_resamples: int = 1000, seed: int = 0
) -> tuple[float, float] | None:
    """95% percentile bootstrap interval for the AUROC, resampling questions.

    Resamples with only one class are skipped. None if the AUROC itself is undefined.
    """
    if auroc(scores, labels) is None:
        return None
    rng = random.Random(seed)
    n = len(scores)
    values = []
    for _ in range(n_resamples):
        idx = rng.choices(range(n), k=n)
        value = auroc([scores[i] for i in idx], [labels[i] for i in idx])
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    last = len(values) - 1
    return values[round(0.025 * last)], values[round(0.975 * last)]


def wilson_interval(successes: int, n: int) -> tuple[float, float] | None:
    """95% Wilson interval for a proportion. Unlike the bootstrap it works at 0% and 100%."""
    if n == 0:
        return None
    z = 1.959964
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denom = 1 + z * z / n
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)
