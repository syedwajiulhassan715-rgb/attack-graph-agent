"""Tests for graph/build.py against the hand-written fixture in tests/fixtures/mini_bundle.json.

Expected graph (11 nodes, 12 edges):
  Alpha Group  -uses->            Phishing, EvilRAT
  Beta Group   -uses->            NetTool
  EvilRAT      -uses->            Command Execution
  NetTool      -uses->            Spearphishing Attachment
  Operation Test -uses->          Command Execution
  Operation Test -attributed-to-> Alpha Group
  User Training -mitigates->      Phishing
  Spearphishing Attachment -subtechnique-of-> Phishing
  Phishing, Spearphishing Attachment -in-tactic-> Initial Access
  Command Execution -in-tactic->  Execution
"""

from kgagent.graph.build import (
    NodeType,
    Relation,
    build_graph,
    edge_type_counts,
    is_active,
    node_type_counts,
)


def triples(graph):
    return {(h, k, t) for h, t, k in graph.edges(keys=True)}


def test_node_counts_by_type(mini_graph):
    assert node_type_counts(mini_graph) == {
        "Group": 2,
        "Technique": 3,
        "Software": 2,
        "Mitigation": 1,
        "Tactic": 2,
        "Campaign": 1,
    }


def test_deprecated_and_out_of_scope_objects_are_not_nodes(mini_graph):
    assert "attack-pattern--t3" not in mini_graph
    assert "x-mitre-detection-strategy--d1" not in mini_graph
    assert "identity--mitre" not in mini_graph


def test_exact_edge_set(mini_graph):
    assert triples(mini_graph) == {
        ("intrusion-set--g1", "uses", "attack-pattern--t1"),
        ("intrusion-set--g1", "uses", "malware--s1"),
        ("malware--s1", "uses", "attack-pattern--t2"),
        ("intrusion-set--g2", "uses", "tool--s2"),
        ("tool--s2", "uses", "attack-pattern--t1-001"),
        ("campaign--c1", "uses", "attack-pattern--t2"),
        ("campaign--c1", "attributed-to", "intrusion-set--g1"),
        ("course-of-action--m1", "mitigates", "attack-pattern--t1"),
        ("attack-pattern--t1-001", "subtechnique-of", "attack-pattern--t1"),
        ("attack-pattern--t1", "in-tactic", "x-mitre-tactic--ta1"),
        ("attack-pattern--t1-001", "in-tactic", "x-mitre-tactic--ta1"),
        ("attack-pattern--t2", "in-tactic", "x-mitre-tactic--ta2"),
    }


def test_edge_relation_attribute_matches_key(mini_graph):
    for _, _, key, data in mini_graph.edges(keys=True, data=True):
        assert data["relation"] == key
        assert key in {r.value for r in Relation}


def test_build_stats_record_what_was_dropped(mini_graph):
    stats = mini_graph.graph["stats"]
    assert stats["duplicate_relationships"] == 1
    assert stats["dangling_relationships"] == 1  # g1 -uses-> deprecated t3
    assert stats["skipped_relation_types"] == {"detects": 1, "revoked-by": 1}
    assert stats["inactive_objects"] == 2  # deprecated t3 + revoked relationship
    assert stats["unknown_tactic_phases"] == 0


def test_revoked_relationship_is_dropped(mini_graph):
    assert not mini_graph.has_edge("intrusion-set--g2", "attack-pattern--t2")


def test_non_attack_kill_chain_is_ignored(mini_graph):
    assert set(mini_graph.successors("attack-pattern--t2")) == {"x-mitre-tactic--ta2"}


def test_node_attributes(mini_graph):
    g1 = mini_graph.nodes["intrusion-set--g1"]
    assert g1["type"] == NodeType.GROUP
    assert g1["name"] == "Alpha Group"
    assert g1["external_id"] == "G0001"
    assert g1["aliases"] == ["Team Alpha"]  # own name removed from aliases

    s1 = mini_graph.nodes["malware--s1"]
    assert s1["type"] == "Software" and s1["stix_type"] == "malware"
    assert s1["aliases"] == ["ERAT"]  # from x_mitre_aliases
    assert mini_graph.nodes["tool--s2"]["stix_type"] == "tool"

    sub = mini_graph.nodes["attack-pattern--t1-001"]
    assert sub["is_subtechnique"] is True and sub["external_id"] == "T1000.001"
    assert mini_graph.nodes["attack-pattern--t1"]["is_subtechnique"] is False


def test_edge_type_counts(mini_graph):
    counts = edge_type_counts(mini_graph)
    assert counts[("Group", "uses", "Technique")] == 1
    assert counts[("Group", "uses", "Software")] == 2
    assert counts[("Software", "uses", "Technique")] == 2
    assert counts[("Technique", "in-tactic", "Tactic")] == 3
    assert sum(counts.values()) == 12


def test_is_active():
    assert is_active({"type": "x"})
    assert not is_active({"type": "x", "revoked": True})
    assert not is_active({"type": "x", "x_mitre_deprecated": True})


def test_unknown_tactic_phase_is_counted():
    objects = [
        {
            "type": "attack-pattern",
            "id": "attack-pattern--a",
            "name": "A",
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "nowhere"}],
        }
    ]
    graph = build_graph(objects)
    assert graph.number_of_edges() == 0
    assert graph.graph["stats"]["unknown_tactic_phases"] == 1


def test_same_pair_can_have_different_relations():
    objects = [
        {"type": "attack-pattern", "id": "attack-pattern--a", "name": "A"},
        {"type": "attack-pattern", "id": "attack-pattern--b", "name": "B"},
        {
            "type": "relationship",
            "id": "relationship--1",
            "relationship_type": "subtechnique-of",
            "source_ref": "attack-pattern--a",
            "target_ref": "attack-pattern--b",
        },
        {
            "type": "relationship",
            "id": "relationship--2",
            "relationship_type": "uses",
            "source_ref": "attack-pattern--a",
            "target_ref": "attack-pattern--b",
        },
    ]
    graph = build_graph(objects)
    assert graph.number_of_edges("attack-pattern--a", "attack-pattern--b") == 2
