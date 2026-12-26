"""Tests for eval/report.py: constant guess, coverage curve, verifier catch rates."""

from kgagent.agent.loop import AgentRun
from kgagent.agent.schema import AgentAnswer, Question, Triple
from kgagent.eval.report import (
    at_coverage,
    constant_guesses,
    coverage_curve,
    gnn_evidence_score,
    has_wrong_entity,
    matches_graph,
    reachable_answers,
    signal_table,
    verifier_catch,
)
from kgagent.eval.run import RunRecord


def record(qid, predicted, gold, verify_passed=True, confidence=0.9, evidence=()):
    s_pred, s_gold = set(predicted), set(gold)
    tp = len(s_pred & s_gold)
    p = tp / len(s_pred) if s_pred else 0.0
    r = tp / len(s_gold) if s_gold else 0.0
    answer = AgentAnswer(
        answer=list(predicted), evidence=list(evidence), confidence=confidence, reasoning=""
    )
    return RunRecord(
        question_id=qid,
        template="group_techniques",
        hops=1,
        set="complete",
        baseline="B1",
        model="fake",
        prompt_hash="h",
        gold=list(gold),
        predicted=list(predicted),
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0.0,
        exact_match=s_pred == s_gold,
        confidence=confidence,
        failure=None,
        n_evidence=len(evidence),
        n_invented=0,
        n_invented_heldout=0,
        verify_passed=verify_passed,
        verify_codes=[],
        n_tool_calls=0,
        n_llm_calls=1,
        prompt_tokens=0,
        completion_tokens=0,
        cache_hits=0,
        latency_s=0.0,
        run=AgentRun(question_id=qid, baseline="B1", model="fake", prompt_hash="h", answer=answer),
    )


def test_constant_guess_on_fixture(mini_graph):
    guesses = constant_guesses(mini_graph)
    # group_techniques: G1 -> {T1}, G2 -> {} ; median size of non-empty sets = 1.
    g = guesses["group_techniques"]
    assert g.k == 1
    assert g.answer == ["attack-pattern--t1"]
    # group_software_technique_tactics: G1 -> S1 -> T2 -> TA2 ; G2 -> S2 -> T1.001 -> TA1.
    # Both tactics are reached once; ties break by ID.
    t = guesses["group_software_technique_tactics"]
    assert t.k == 1
    assert t.answer == ["x-mitre-tactic--ta1"]


def test_has_wrong_entity():
    assert has_wrong_entity(record("q", ["a", "x"], ["a", "b"]))
    assert not has_wrong_entity(record("q", ["a"], ["a", "b"]))  # omission only


def test_reachable_answers_exclude_heldout_edges(mini_graph):
    # Alpha -uses-> EvilRAT -uses-> Command Execution -in-tactic-> Execution, with the
    # EvilRAT edge held out: the question keeps its answer but the graph supports none.
    q = Question(
        id="q",
        template="group_software_technique_tactics",
        hops=3,
        set="incomplete",
        entity="intrusion-set--g1",
        entity_name="Alpha",
        text="",
        answer=["x-mitre-tactic--ta2"],
    )
    assert reachable_answers([q], mini_graph) == {"q": {"x-mitre-tactic--ta2"}}
    agent_graph = mini_graph.copy()
    agent_graph.remove_edge("malware--s1", "attack-pattern--t2", key="uses")
    assert reachable_answers([q], agent_graph) == {"q": set()}


def test_matches_graph_ignores_heldout_answers():
    # "b" is a true answer but needs a held-out edge: the graph only supports "a".
    reachable = {"q": {"a"}}
    assert matches_graph(record("q", ["a"], ["a", "b"]), reachable)
    assert not matches_graph(record("q", ["a", "b"], ["a", "b"]), reachable)
    # Leaving out something the graph does support is a real mistake.
    assert not matches_graph(record("q", ["a"], ["a", "b"]), {"q": {"a", "b"}})


def test_signal_table_scores_both_definitions_of_right():
    reachable = {"q1": {"a"}, "q2": {"a"}, "q3": {"a", "b"}}
    records = [
        record("q1", ["a"], ["a"], confidence=0.9),  # right either way
        record("q2", ["a"], ["a", "b"], confidence=0.9),  # misses only a held-out answer
        record("q3", ["a"], ["a", "b"], confidence=0.2),  # misses a reachable answer
    ]
    row = next(
        s
        for s in signal_table(records, FakeScorer({}), reachable)
        if s.baseline == "B1" and s.signal == "agent confidence"
    )
    assert (row.n, row.n_exact, row.n_graph) == (3, 1, 2)
    assert row.auroc_exact == 0.75
    assert row.auroc_graph == 1.0


def test_verifier_catch_counts():
    records = [
        record("q1", ["a", "x"], ["a"], verify_passed=False),  # wrong entity, caught
        record("q2", ["x"], ["a"], verify_passed=True),  # wrong entity, missed
        record("q3", ["a"], ["a"], verify_passed=False),  # correct, false alarm
        record("q4", ["a"], ["a"], verify_passed=True),  # correct, passed
        record("q5", [], ["a"], verify_passed=None),  # no answer: ignored
    ]
    c = verifier_catch(records, has_wrong_entity)
    assert (c.n_unsupported, c.caught, c.n_supported, c.false_alarms) == (2, 1, 2, 1)
    assert c.catch_rate == 0.5
    assert c.false_alarm_rate == 0.5


def test_coverage_curve_by_threshold():
    records = [
        record("q1", ["a"], ["a"]),  # right
        record("q2", ["x"], ["a"]),  # wrong
        record("q3", ["a"], ["a"]),  # right
        record("q4", [], ["a"]),  # no answer: never kept
    ]
    points = coverage_curve(records, [0.9, 0.9, 0.5, 1.0])
    assert [p.threshold for p in points] == [0.9, 0.5]
    assert [p.coverage for p in points] == [0.5, 0.75]
    assert [p.exact_match for p in points] == [0.5, 2 / 3]
    assert at_coverage(points, 0.6).coverage == 0.75
    assert at_coverage(points, 0.5).coverage == 0.5
    assert at_coverage(points, 0.9) is None


class FakeScorer:
    def __init__(self, table):
        self.table = table

    def score(self, head, relation, tail):
        return self.table.get((head, relation, tail))


def test_gnn_weakest_link():
    t1 = Triple(head="g", relation="uses", tail="t1")
    t2 = Triple(head="g", relation="uses", tail="t2")
    scorer = FakeScorer({("g", "uses", "t1"): 0.9, ("g", "uses", "t2"): 0.4})
    assert gnn_evidence_score(record("q", ["t1"], ["t1"], evidence=[t1, t2]), scorer) == 0.4
    # Unscorable triples count as 0; no evidence scores 0.
    t3 = Triple(head="g", relation="uses", tail="nope")
    assert gnn_evidence_score(record("q", ["t1"], ["t1"], evidence=[t1, t3]), scorer) == 0.0
    assert gnn_evidence_score(record("q", ["t1"], ["t1"]), scorer) == 0.0


def test_update_readme_replaces_only_the_block(tmp_path):
    from kgagent.eval.report import README_END, README_START, update_readme

    summary = "\n".join(
        [
            "# Results summary",
            "## Headline",
            "> headline 1",
            "## Baselines",
            "table",
            "## By hops",
            "hops",
            "## Silent failures: which signal knows when B1 is wrong?",
            "### sub",
            "signals",
            "## Verifier-guided retry",
            "retry",
            "## GNN link prediction (held-out `uses` edges)",
            "gnn",
            "## Cost",
            "cost",
            "## Not copied",
            "secret",
        ]
    )
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_START}\nold\n{README_END}\noutro\n", encoding="utf-8")
    assert update_readme(summary, readme)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("intro\n") and text.endswith("outro\n")
    assert "old" not in text and "secret" not in text
    assert "### Headline" in text and "> headline 1" in text and "#### sub" in text
    # Idempotent: a second run gives the same file.
    assert update_readme(summary, readme)
    assert readme.read_text(encoding="utf-8") == text

    missing = tmp_path / "other.md"
    missing.write_text("no markers\n", encoding="utf-8")
    assert not update_readme(summary, missing)
