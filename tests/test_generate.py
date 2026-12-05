"""Tests for questions/templates.py and questions/generate.py on the fixture graph.

Fixture paths (see tests/test_build.py for the full graph):
  Alpha -uses-> Phishing;  Alpha -uses-> EvilRAT -uses-> Command Execution -in-tactic-> Execution
  Beta  -uses-> NetTool -uses-> Spearphishing Attachment -in-tactic-> Initial Access
  User Training -mitigates-> Phishing;  Operation Test (campaign) -uses-> Command Execution

Hand-computed ground truth on the full graph:
  group_techniques                  Alpha -> {Phishing}            Beta -> {} (skipped)
  group_technique_mitigations       Alpha -> {User Training}       Beta -> {} (skipped)
  technique_software_groups         Spearphishing Att. -> {Beta}   Command Exec. -> {Alpha}
                                    Phishing -> {} (no software uses it; skipped)
  group_software_technique_tactics  Alpha -> {Execution}           Beta -> {Initial Access}

Held-out edge used below: EvilRAT -uses-> Command Execution.
"""

import networkx as nx
import pytest

from kgagent.agent.schema import Triple
from kgagent.questions.generate import (
    candidate_questions,
    read_questions,
    sample_questions,
    write_questions,
)
from kgagent.questions.templates import TEMPLATES, TEMPLATES_BY_NAME, follow_path

G1, G2 = "intrusion-set--g1", "intrusion-set--g2"
T1, T1_001, T2 = "attack-pattern--t1", "attack-pattern--t1-001", "attack-pattern--t2"
S1, M1 = "malware--s1", "course-of-action--m1"
TA1, TA2 = "x-mitre-tactic--ta1", "x-mitre-tactic--ta2"

HELDOUT = Triple(head=S1, relation="uses", tail=T2)


@pytest.fixture
def agent_graph(mini_graph):
    graph = mini_graph.copy()
    graph.remove_edge(HELDOUT.head, HELDOUT.tail, key=HELDOUT.relation)
    return graph


def by_id(questions):
    return {q.id: q for q in questions}


def path(name):
    return TEMPLATES_BY_NAME[name].path


# --- templates -------------------------------------------------------------


def test_template_shapes():
    assert [t.hops for t in TEMPLATES] == [1, 2, 2, 3]
    assert len({t.name for t in TEMPLATES}) == len(TEMPLATES)
    for t in TEMPLATES:
        assert "{entity}" in t.text


@pytest.mark.parametrize(
    ("template", "anchor", "expected"),
    [
        ("group_techniques", G1, {T1}),
        ("group_techniques", G2, set()),
        ("group_technique_mitigations", G1, {M1}),
        ("technique_software_groups", T1_001, {G2}),
        ("technique_software_groups", T2, {G1}),
        ("technique_software_groups", T1, set()),
        ("group_software_technique_tactics", G1, {TA2}),
        ("group_software_technique_tactics", G2, {TA1}),
    ],
)
def test_follow_path_on_full_graph(mini_graph, template, anchor, expected):
    assert follow_path(mini_graph, anchor, path(template)) == expected


def test_type_filter_excludes_wrong_node_types(mini_graph):
    # Operation Test (a Campaign) uses Command Execution, but is not Software,
    # so it must not appear as an intermediate node.
    first_step = path("technique_software_groups")[:1]
    assert follow_path(mini_graph, T2, first_step) == {S1}
    # Alpha uses both a Technique and Software; the 1-hop template keeps only Techniques.
    assert follow_path(mini_graph, G1, path("group_techniques")) == {T1}


def test_direction_matters(mini_graph):
    from kgagent.graph.build import NodeType, Relation
    from kgagent.questions.templates import step

    wrong_way = (step(Relation.USES, "in", NodeType.TECHNIQUE),)
    assert follow_path(mini_graph, G1, wrong_way) == set()


# --- candidate generation --------------------------------------------------


def test_candidates_exact_set(mini_graph, agent_graph):
    questions, _ = candidate_questions(mini_graph, agent_graph)
    got = {q.id: (q.answer, q.set) for q in questions}
    assert got == {
        "group_techniques--G0001": ([T1], "complete"),
        "group_technique_mitigations--G0001": ([M1], "complete"),
        "technique_software_groups--T1000.001": ([G2], "complete"),
        "technique_software_groups--T2000": ([G1], "incomplete"),
        "group_software_technique_tactics--G0001": ([TA2], "incomplete"),
        "group_software_technique_tactics--G0002": ([TA1], "complete"),
    }


def test_heldout_answers_marked(mini_graph, agent_graph):
    questions = by_id(candidate_questions(mini_graph, agent_graph)[0])
    assert questions["technique_software_groups--T2000"].heldout_answers == [G1]
    assert questions["group_software_technique_tactics--G0001"].heldout_answers == [TA2]
    assert questions["group_techniques--G0001"].heldout_answers == []


def test_no_heldout_means_all_complete(mini_graph):
    questions, _ = candidate_questions(mini_graph, mini_graph)
    assert {q.set for q in questions} == {"complete"}


def test_question_fields(mini_graph, agent_graph):
    q = by_id(candidate_questions(mini_graph, agent_graph)[0])["group_techniques--G0001"]
    assert q.text == "Which techniques does Alpha Group use?"
    assert q.entity == G1 and q.entity_name == "Alpha Group"
    assert q.hops == 1 and q.template == "group_techniques"


def test_stats_count_filtering(mini_graph, agent_graph):
    _, stats = candidate_questions(mini_graph, agent_graph)
    s = {x.template: x for x in stats}
    assert s["group_techniques"].anchors == 2 and s["group_techniques"].empty == 1
    assert s["technique_software_groups"].anchors == 3  # deprecated T3000 is not a node
    assert s["technique_software_groups"].empty == 1
    assert s["technique_software_groups"].incomplete == 1


def test_max_answers_filter(mini_graph, agent_graph):
    questions, stats = candidate_questions(mini_graph, agent_graph, max_answers=0)
    assert questions == []
    assert sum(x.too_many for x in stats) == 6


def test_partial_heldout_answer_still_incomplete():
    # A -uses-> X, A -uses-> Y; holding out A->Y leaves X reachable.
    g = nx.MultiDiGraph()
    g.add_node("g", type="Group", name="A", external_id="G9")
    for t in ("x", "y"):
        g.add_node(t, type="Technique", name=t, external_id=t)
        g.add_edge("g", t, key="uses", relation="uses")
    agent = g.copy()
    agent.remove_edge("g", "y", key="uses")
    (q,) = candidate_questions(g, agent, templates=(TEMPLATES_BY_NAME["group_techniques"],))[0]
    assert q.answer == ["x", "y"] and q.heldout_answers == ["y"] and q.set == "incomplete"


def test_answer_reachable_by_another_path_is_complete():
    # Group uses two software that both use technique t; holding out one path keeps t reachable.
    g = nx.MultiDiGraph()
    g.add_node("g", type="Group", name="G", external_id="G9")
    g.add_node("t", type="Technique", name="T", external_id="T9")
    g.add_node("ta", type="Tactic", name="TA", external_id="TA9")
    g.add_edge("t", "ta", key="in-tactic", relation="in-tactic")
    for s in ("s1", "s2"):
        g.add_node(s, type="Software", name=s, external_id=s)
        g.add_edge("g", s, key="uses", relation="uses")
        g.add_edge(s, "t", key="uses", relation="uses")
    agent = g.copy()
    agent.remove_edge("s1", "t", key="uses")
    template = TEMPLATES_BY_NAME["group_software_technique_tactics"]
    (q,) = candidate_questions(g, agent, templates=(template,))[0]
    assert q.set == "complete" and q.heldout_answers == []


# --- sampling and IO -------------------------------------------------------


def test_sampling_caps_and_is_deterministic(mini_graph, agent_graph):
    questions, _ = candidate_questions(mini_graph, agent_graph)
    a = sample_questions(questions, per_template_per_set=1, seed=0)
    b = sample_questions(questions, per_template_per_set=1, seed=0)
    assert a == b
    # Groups: 2 single-set templates + 2 templates with both sets -> 6 (template, set) groups.
    assert len(a) == 6
    assert len({(q.template, q.set) for q in a}) == 6
    assert len(sample_questions(questions, per_template_per_set=10)) == len(questions)


def test_questions_roundtrip(mini_graph, agent_graph, tmp_path):
    questions, _ = candidate_questions(mini_graph, agent_graph)
    out = tmp_path / "q.jsonl"
    write_questions(questions, out)
    assert read_questions(out) == questions
