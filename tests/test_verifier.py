"""Tests for verify/verifier.py: every failure mode, on the fixture graph.

Fixture edges (see tests/test_build.py):
  G1 -uses-> T1, G1 -uses-> S1, S1 -uses-> T2, G2 -uses-> S2, S2 -uses-> T1.001,
  C1 -uses-> T2, C1 -attributed-to-> G1, M1 -mitigates-> T1, T1.001 -subtechnique-of-> T1,
  T1 / T1.001 -in-tactic-> TA1, T2 -in-tactic-> TA2.
The agent graph in these tests holds out S1 -uses-> T2.
"""

import pytest

from kgagent.agent.schema import AgentAnswer, Question, Triple
from kgagent.verify.verifier import FailureCode, verify

G1, G2 = "intrusion-set--g1", "intrusion-set--g2"
T1, T1_001, T2 = "attack-pattern--t1", "attack-pattern--t1-001", "attack-pattern--t2"
S1, S2, M1, C1 = "malware--s1", "tool--s2", "course-of-action--m1", "campaign--c1"
TA1, TA2 = "x-mitre-tactic--ta1", "x-mitre-tactic--ta2"


@pytest.fixture
def agent_graph(mini_graph):
    graph = mini_graph.copy()
    graph.remove_edge(S1, T2, key="uses")
    return graph


def question(template, entity, hops=1, gold=()):
    return Question(
        id=f"{template}--x",
        template=template,
        hops=hops,
        text="q",
        entity=entity,
        entity_name="e",
        answer=list(gold),
        set="complete",
    )


def answer(ids, *triples):
    return AgentAnswer(
        answer=list(ids),
        evidence=[Triple(head=h, relation=r, tail=t) for h, r, t in triples],
        confidence=0.9,
        reasoning="",
    )


Q_TECH_G1 = question("group_techniques", G1, gold=[T1])
Q_MITIG_G1 = question("group_technique_mitigations", G1, hops=2, gold=[M1])
Q_TACTICS_G1 = question("group_software_technique_tactics", G1, hops=3, gold=[TA2])


# --- passing cases -------------------------------------------------------------


def test_one_hop_supported_answer_passes(agent_graph):
    result = verify(Q_TECH_G1, answer([T1], (G1, "uses", T1)), agent_graph)
    assert result.passed and result.reasons == []
    assert result.reached_answers == [T1]


def test_two_hop_supported_answer_passes(agent_graph):
    a = answer([M1], (G1, "uses", T1), (M1, "mitigates", T1))
    assert verify(Q_MITIG_G1, a, agent_graph).passed


def test_two_hop_inbound_steps_pass(agent_graph):
    q = question("technique_software_groups", T1_001, hops=2)
    a = answer([G2], (S2, "uses", T1_001), (G2, "uses", S2))
    assert verify(q, a, agent_graph).passed


def test_three_hop_chain_passes_on_graph_that_has_it(mini_graph):
    a = answer([TA2], (G1, "uses", S1), (S1, "uses", T2), (T2, "in-tactic", TA2))
    assert verify(Q_TACTICS_G1, a, mini_graph).passed


def test_abstention_passes(agent_graph):
    result = verify(Q_TECH_G1, answer([]), agent_graph)
    assert result.passed and result.n_triples == 0


def test_verifier_ignores_ground_truth(agent_graph):
    # Gold has two answers; the agent gives one, fully supported -> passes.
    # (Completeness is measured by recall, not by the verifier.)
    q = question("group_techniques", G1, gold=[T1, T2])
    assert verify(q, answer([T1], (G1, "uses", T1)), agent_graph).passed


def test_duplicate_evidence_is_counted_once(agent_graph):
    a = answer([T1], (G1, "uses", T1), (G1, "uses", T1))
    result = verify(Q_TECH_G1, a, agent_graph)
    assert result.passed and result.n_triples == 1


# --- EMPTY_EVIDENCE -----------------------------------------------------------


def test_empty_evidence(agent_graph):
    result = verify(Q_TECH_G1, answer([T1]), agent_graph)
    assert not result.passed
    assert result.codes == [FailureCode.EMPTY_EVIDENCE]
    assert result.unreached_answers == [T1]


# --- MISSING_TRIPLE -------------------------------------------------------------


def test_fabricated_triple_is_missing(agent_graph):
    # G1 does not use T2 in any graph; T1 is still properly supported.
    a = answer([T1, T2], (G1, "uses", T1), (G1, "uses", T2))
    result = verify(Q_TECH_G1, a, agent_graph)
    assert result.codes == [FailureCode.MISSING_TRIPLE, FailureCode.ANSWER_NOT_REACHED]
    assert result.missing_triples == [Triple(head=G1, relation="uses", tail=T2)]
    assert result.reached_answers == [T1] and result.unreached_answers == [T2]


def test_heldout_triple_is_missing_and_breaks_chain(agent_graph):
    # The true fact S1 -uses-> T2 is hidden from the agent: citing it is unsupported.
    a = answer([TA2], (G1, "uses", S1), (S1, "uses", T2), (T2, "in-tactic", TA2))
    result = verify(Q_TACTICS_G1, a, agent_graph)
    assert result.codes == [
        FailureCode.MISSING_TRIPLE,
        FailureCode.BROKEN_CHAIN,
        FailureCode.ANSWER_NOT_REACHED,
    ]
    assert result.missing_triples == [Triple(head=S1, relation="uses", tail=T2)]
    assert "step 2" in result.reasons[1].detail


def test_unknown_ids_kept_verbatim_are_missing(agent_graph):
    # The loop keeps IDs it cannot map (e.g. "T9999") verbatim; they never verify.
    result = verify(Q_TECH_G1, answer(["T9999"], (G1, "uses", "T9999")), agent_graph)
    assert FailureCode.MISSING_TRIPLE in result.codes
    assert result.unreached_answers == ["T9999"]


def test_reversed_triple_is_missing(agent_graph):
    result = verify(Q_TECH_G1, answer([T1], (T1, "uses", G1)), agent_graph)
    assert FailureCode.MISSING_TRIPLE in result.codes
    assert not result.passed


# --- WRONG_RELATION -------------------------------------------------------------


def test_extra_off_path_triple_is_wrong_relation(agent_graph):
    # Answer is supported, but a mitigation triple has nothing to do with a 1-hop
    # "techniques used by" question.
    a = answer([T1], (G1, "uses", T1), (M1, "mitigates", T1))
    result = verify(Q_TECH_G1, a, agent_graph)
    assert result.codes == [FailureCode.WRONG_RELATION]
    assert result.reasons[0].triples == [Triple(head=M1, relation="mitigates", tail=T1)]
    assert result.reached_answers == [T1]


def test_right_relation_wrong_node_type_is_wrong_relation(agent_graph):
    # G1 -uses-> S1 exists, but S1 is Software and the question asks for Techniques.
    result = verify(Q_TECH_G1, answer([S1], (G1, "uses", S1)), agent_graph)
    assert result.codes == [
        FailureCode.WRONG_RELATION,
        FailureCode.BROKEN_CHAIN,
        FailureCode.ANSWER_NOT_REACHED,
    ]


def test_campaign_is_not_software(mini_graph):
    # C1 (a Campaign) uses T2 and is attributed to G1; it must not stand in for Software.
    q = question("technique_software_groups", T2, hops=2)
    a = answer([G1], (C1, "uses", T2), (C1, "attributed-to", G1))
    result = verify(q, a, mini_graph)
    assert FailureCode.WRONG_RELATION in result.codes
    assert FailureCode.BROKEN_CHAIN in result.codes
    assert not result.passed


# --- BROKEN_CHAIN ---------------------------------------------------------------


def test_missing_first_hop_breaks_chain(agent_graph):
    # Only the second hop is cited: nothing connects G1 to T1.
    result = verify(Q_MITIG_G1, answer([M1], (M1, "mitigates", T1)), agent_graph)
    assert result.codes == [FailureCode.BROKEN_CHAIN, FailureCode.ANSWER_NOT_REACHED]
    assert "step 1" in result.reasons[0].detail


def test_chain_from_wrong_entity_breaks(agent_graph):
    # Question is about G2, evidence is about G1 (entity confusion, e.g. same name).
    q = question("group_techniques", G2)
    result = verify(q, answer([T1], (G1, "uses", T1)), agent_graph)
    assert result.codes == [FailureCode.BROKEN_CHAIN, FailureCode.ANSWER_NOT_REACHED]


def test_gap_in_middle_of_three_hop_chain(mini_graph):
    # Hop 2 is skipped: G1 -uses-> S1 and T2 -in-tactic-> TA2, but S1 -uses-> T2 not cited.
    a = answer([TA2], (G1, "uses", S1), (T2, "in-tactic", TA2))
    result = verify(Q_TACTICS_G1, a, mini_graph)
    assert result.codes == [FailureCode.BROKEN_CHAIN, FailureCode.ANSWER_NOT_REACHED]
    assert "step 2" in result.reasons[0].detail


# --- ANSWER_NOT_REACHED ---------------------------------------------------------


def test_answer_not_at_end_of_chain(agent_graph):
    # Valid chain reaches M1; T1 is an intermediate node, not an answer of this template.
    a = answer([M1, T1], (G1, "uses", T1), (M1, "mitigates", T1))
    result = verify(Q_MITIG_G1, a, agent_graph)
    assert result.codes == [FailureCode.ANSWER_NOT_REACHED]
    assert result.reached_answers == [M1] and result.unreached_answers == [T1]


def test_answer_with_no_chain_at_all(agent_graph):
    # One answer supported, another just listed without any evidence.
    a = answer([T1, T1_001], (G1, "uses", T1))
    result = verify(Q_TECH_G1, a, agent_graph)
    assert result.codes == [FailureCode.ANSWER_NOT_REACHED]
    assert result.unreached_answers == [T1_001]


def test_evidence_without_answers_passes_nothing_claimed(agent_graph):
    # Evidence but empty answer: no answer claimed, chain valid -> passes.
    assert verify(Q_TECH_G1, answer([], (G1, "uses", T1)), agent_graph).passed
