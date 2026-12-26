"""Tests for eval/retry.py: verified-answer rows and retry outcomes, by hand."""

from kgagent.agent.schema import AgentAnswer
from kgagent.eval.retry import dropped_answers, gate_row, retry_outcomes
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
    out = retry_outcomes(RECORDS, REACHABLE)
    right, wrong = out["right"], out["wrong"]
    assert (right.n, right.verified_right, right.verified_wrong) == (2, 1, 1)
    assert (wrong.n, wrong.verified_right, wrong.rejected_wrong) == (2, 1, 1)
    assert out["empty"].n == 0


def test_retry_outcomes_count_giving_up():
    # An empty answer without evidence passes the verifier, but it is not a verified answer.
    gave_up = retried("q1", ["a", "b"], [])
    gave_up.n_tool_calls = 12
    was_empty = retried("q2", [], [], verify_passed=False)
    out = retry_outcomes([gave_up, was_empty], REACHABLE)
    assert (out["right"].n, out["right"].gave_up, out["right"].gave_up_no_budget) == (1, 1, 1)
    assert out["right"].verified == 0
    assert (out["empty"].n, out["empty"].gave_up, out["empty"].gave_up_no_budget) == (1, 1, 0)


def test_dropped_answers():
    assert dropped_answers(RECORDS, REACHABLE) == 1  # q3
