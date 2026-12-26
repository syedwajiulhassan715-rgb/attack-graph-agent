"""Tests for eval/retry.py: verified-answer rows and retry outcomes, by hand."""

from kgagent.agent.schema import AgentAnswer
from kgagent.eval.retry import gate_row, retry_outcomes
from test_report import record

REACHABLE = {q: {"a", "b"} for q in ("q1", "q2", "q3", "q4", "q5")}


def retried(qid, first, predicted, verify_passed=True):
    r = record(qid, predicted, ["a", "b"], verify_passed=verify_passed)
    r.run.retried = True
    r.run.first_answer = AgentAnswer(answer=first, evidence=[], confidence=0.9, reasoning="")
    return r


RECORDS = [
    record("q1", ["a", "b"], ["a", "b"]),  # verified at once, not a retry
    retried("q2", ["a", "b"], ["a", "b"]),  # right, now has the evidence
    retried("q3", ["a", "b"], ["a"]),  # was right, dropped an answer to pass
    retried("q4", ["a", "x"], ["a", "b"]),  # wrong, fixed
    retried("q5", ["a", "x"], ["a", "x"], verify_passed=False),  # still rejected
]


def test_gate_row():
    g = gate_row("B2R", RECORDS, REACHABLE)
    assert (g.n, g.kept, g.kept_graph_match, g.kept_wrong, g.kept_exact) == (5, 4, 3, 1, 3)
    # F1 of q3 is 2/3 (P = 1, R = 1/2)
    assert round(g.f1_kept, 4) == round((3 + 2 / 3) / 4, 4)
    assert round(g.f1_all, 4) == round((3 + 2 / 3) / 5, 4)


def test_retry_outcomes_split_by_first_answer():
    right, wrong = retry_outcomes(RECORDS, REACHABLE)
    assert (right.n, right.passed, right.passed_right, right.now_right) == (2, 2, 1, 1)
    assert (wrong.n, wrong.passed, wrong.passed_right, wrong.now_right) == (2, 1, 1, 1)
