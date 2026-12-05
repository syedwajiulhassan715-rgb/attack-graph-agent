"""Tests for graph/tools.py on the fixture graph with one held-out edge removed.

Agent graph = fixture minus EvilRAT (S0001) -uses-> Command Execution (T2000).
External IDs: G0001 Alpha Group (alias Team Alpha), G0002 Beta Group,
T1000 Phishing, T1000.001 Spearphishing Attachment, T2000 Command Execution,
S0001 EvilRAT (alias ERAT), S0002 NetTool, M1000 User Training,
TA0001 Initial Access, TA0002 Execution, C0001 Operation Test.
"""

import inspect
import json

import pytest

from kgagent.graph.tools import TOOL_SPECS, GraphTools

HELD_OUT = ("malware--s1", "attack-pattern--t2", "uses")


@pytest.fixture
def agent_graph(mini_graph):
    graph = mini_graph.copy()
    graph.remove_edge(*HELD_OUT)
    return graph


@pytest.fixture
def tools(agent_graph):
    return GraphTools(agent_graph)


def ids(result, key="matches"):
    return [r["id"] for r in result[key]]


# ID mapping


def test_to_stix_and_to_external_roundtrip(tools, agent_graph):
    assert tools.to_stix("G0001") == "intrusion-set--g1"
    assert tools.to_stix("  t1000.001 ") == "attack-pattern--t1-001"
    assert tools.to_external("attack-pattern--t1-001") == "T1000.001"
    for node in agent_graph.nodes:
        assert tools.to_stix(tools.to_external(node)) == node


def test_to_stix_unknown(tools):
    assert tools.to_stix("G9999") is None
    assert tools.to_stix("") is None


# find_entity


def test_find_by_external_id(tools):
    result = tools.find_entity("S0001")
    assert result == {
        "query": "S0001",
        "matches": [
            {"id": "S0001", "name": "EvilRAT", "type": "Software", "aliases": ["ERAT"],
             "match": "external_id"}
        ],
        "n_matches": 1,
    }  # fmt: skip


def test_find_by_name_case_insensitive_and_whitespace(tools):
    result = tools.find_entity("  pHiShInG ")
    assert ids(result, "matches") == ["T1000"]
    assert result["matches"][0]["match"] == "name"
    assert result["query"] == "  pHiShInG "


def test_find_by_alias(tools):
    result = tools.find_entity("team alpha")
    assert ids(result, "matches") == ["G0001"]
    assert result["matches"][0]["match"] == "alias"
    assert tools.find_entity("ERAT")["matches"][0]["match"] == "alias"


def test_exact_match_suppresses_partial(tools):
    # "Phishing" is also a substring of "Spearphishing Attachment".
    assert ids(tools.find_entity("phishing"), "matches") == ["T1000"]


def test_partial_fallback_sorted_by_external_id(tools):
    result = tools.find_entity("rat")  # EvilRAT and Ope-rat-ion Test
    assert ids(result, "matches") == ["C0001", "S0001"]
    assert {m["match"] for m in result["matches"]} == {"partial"}
    assert ids(tools.find_entity("phish"), "matches") == ["T1000", "T1000.001"]


def test_partial_matches_alias(tools):
    assert ids(tools.find_entity("team"), "matches") == ["G0001"]


def test_type_filter(tools):
    assert ids(tools.find_entity("rat", entity_type="Software"), "matches") == ["S0001"]
    assert tools.find_entity("S0001", entity_type="Group")["matches"] == []


def test_shared_name_returns_all_types(agent_graph):
    agent_graph.add_node(
        "malware--s3",
        type="Software",
        name="Alpha Group",
        external_id="S0003",
        aliases=[],
        stix_type="malware",
        is_subtechnique=False,
    )
    result = GraphTools(agent_graph).find_entity("alpha group")
    assert [(m["id"], m["type"], m["match"]) for m in result["matches"]] == [
        ("G0001", "Group", "name"),
        ("S0003", "Software", "name"),
    ]


def test_find_limit_keeps_total(tools):
    result = tools.find_entity("group", limit=1)
    assert ids(result, "matches") == ["G0001"]
    assert result["n_matches"] == 2


def test_aliases_capped_at_five(agent_graph):
    agent_graph.nodes["intrusion-set--g1"]["aliases"] = [f"A{i}" for i in range(7)]
    match = GraphTools(agent_graph).find_entity("G0001")["matches"][0]
    assert match["aliases"] == ["A0", "A1", "A2", "A3", "A4"]


def test_find_no_match(tools):
    assert tools.find_entity("zzz") == {"query": "zzz", "matches": [], "n_matches": 0}


def test_find_errors(tools):
    assert "error" in tools.find_entity("x", entity_type="Malware")
    assert "Group" in tools.find_entity("x", entity_type="Malware")["error"]
    assert "error" in tools.find_entity("   ")
    assert "error" in tools.find_entity("x", limit=0)


# get_neighbors


def test_neighbors_single_string_is_one_element_list(tools):
    result = tools.get_neighbors("G0001", "uses", "out")
    assert result == {
        "relation": "uses",
        "direction": "out",
        "triples": [["G0001", "uses", "S0001"], ["G0001", "uses", "T1000"]],
        "names": {"S0001": "EvilRAT", "T1000": "Phishing"},
        "n_triples": 2,
        "truncated": False,
        "unknown_ids": [],
    }
    assert tools.get_neighbors(["G0001"], "uses", "out") == result


def test_neighbors_multiple_ids_merged_and_sorted(tools):
    result = tools.get_neighbors(["G0002", "G0001"], "uses", "out")
    assert result["triples"] == [
        ["G0001", "uses", "S0001"],
        ["G0001", "uses", "T1000"],
        ["G0002", "uses", "S0002"],
    ]
    assert result["names"] == {"S0001": "EvilRAT", "S0002": "NetTool", "T1000": "Phishing"}
    assert result["n_triples"] == 3


def test_neighbors_dedupes_ids(tools):
    result = tools.get_neighbors(["G0002", " g0002", "G0002"], "uses", "out")
    assert result["triples"] == [["G0002", "uses", "S0002"]]
    assert result["unknown_ids"] == []


def test_neighbors_in_direction_keeps_graph_direction(tools):
    result = tools.get_neighbors(["T1000", "T1000.001"], "uses", "in")
    assert result["triples"] == [["G0001", "uses", "T1000"], ["S0002", "uses", "T1000.001"]]
    assert result["names"] == {"G0001": "Alpha Group", "S0002": "NetTool"}
    assert tools.get_neighbors("T1000", "mitigates", "in")["triples"] == [
        ["M1000", "mitigates", "T1000"]
    ]
    assert tools.get_neighbors("G0001", "attributed-to", "in")["triples"] == [
        ["C0001", "attributed-to", "G0001"]
    ]


def test_neighbors_names_only_other_side(tools):
    result = tools.get_neighbors(["TA0001"], "in-tactic", "in")
    assert result["triples"] == [
        ["T1000", "in-tactic", "TA0001"],
        ["T1000.001", "in-tactic", "TA0001"],
    ]
    assert result["names"] == {"T1000": "Phishing", "T1000.001": "Spearphishing Attachment"}
    assert "TA0001" not in result["names"]


def test_neighbors_relation_filtering(tools):
    # T1000 has uses:in, mitigates:in, subtechnique-of:in and in-tactic:out edges.
    assert tools.get_neighbors("T1000", "uses", "in")["triples"] == [["G0001", "uses", "T1000"]]
    assert tools.get_neighbors("T1000", "in-tactic", "out")["triples"] == [
        ["T1000", "in-tactic", "TA0001"]
    ]
    empty = tools.get_neighbors("T1000", "uses", "out")
    assert empty["triples"] == [] and empty["names"] == {} and empty["n_triples"] == 0


def test_neighbors_target_type(tools):
    def tails(target_type):
        result = tools.get_neighbors("G0001", "uses", "out", target_type=target_type)
        return [t[2] for t in result["triples"]]

    assert tails("Technique") == ["T1000"]
    assert tails("Software") == ["S0001"]
    assert tails("Tactic") == []


def test_neighbors_truncation(tools):
    result = tools.get_neighbors("TA0001", "in-tactic", "in", limit=1)
    assert result["triples"] == [["T1000", "in-tactic", "TA0001"]]
    assert result["names"] == {"T1000": "Phishing"}  # only entities in returned triples
    assert result["n_triples"] == 2
    assert result["truncated"] is True


def test_neighbors_partial_unknown_ids(tools):
    result = tools.get_neighbors(["G9999", "G0002", " G9999"], "uses", "out")
    assert result["triples"] == [["G0002", "uses", "S0002"]]
    assert result["unknown_ids"] == ["G9999"]


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        ((["G9999", "X1"], "uses", "out"), "unknown entity_ids"),
        (("G9999", "uses", "out"), "find_entity"),
        (([], "uses", "out"), "at least one"),
        ((["G0001"] * 101, "uses", "out"), "at most 100"),
        (([1, 2], "uses", "out"), "list of ATT&CK ID strings"),
        (("G0001", "targets", "out"), "subtechnique-of"),  # lists valid relations
        (("G0001", "uses", "both"), "unknown direction"),
        (("G0001", "uses", "out", "Malware"), "unknown target_type"),
        (("G0001", "uses", "out", None, 0), "limit"),
    ],
)
def test_neighbors_errors(tools, args, fragment):
    result = tools.get_neighbors(*args)
    assert set(result) == {"error"}
    assert fragment in result["error"]


# Held-out edge never leaks


def test_held_out_edge_is_invisible(tools):
    # Hop 2 of the 3-hop template: software used by the groups -> techniques.
    result = tools.get_neighbors(["S0001", "S0002"], "uses", "out")
    assert result["triples"] == [["S0002", "uses", "T1000.001"]]
    assert tools.get_neighbors("T2000", "uses", "in")["triples"] == [["C0001", "uses", "T2000"]]
    assert "uses:out" not in tools.get_node("S0001")["relation_counts"]
    assert tools.get_node("T2000")["relation_counts"] == {"in-tactic:out": 1, "uses:in": 1}


def test_held_out_fact_absent_from_all_neighbor_queries(tools, agent_graph):
    all_ids = [tools.to_external(n) for n in agent_graph.nodes]
    for relation in ("uses", "mitigates", "subtechnique-of", "attributed-to", "in-tactic"):
        for direction in ("out", "in"):
            result = tools.get_neighbors(all_ids, relation, direction)
            assert ["S0001", "uses", "T2000"] not in result["triples"]
            assert result["unknown_ids"] == []


# get_node


def test_get_node(tools):
    assert tools.get_node("g0001") == {
        "id": "G0001",
        "name": "Alpha Group",
        "type": "Group",
        "aliases": ["Team Alpha"],
        "is_subtechnique": False,
        "relation_counts": {"attributed-to:in": 1, "uses:out": 2},
    }


def test_get_node_counts_and_subtechnique(tools):
    assert tools.get_node("T1000")["relation_counts"] == {
        "in-tactic:out": 1,
        "mitigates:in": 1,
        "subtechnique-of:in": 1,
        "uses:in": 1,
    }
    sub = tools.get_node("T1000.001")
    assert sub["is_subtechnique"] is True
    assert sub["relation_counts"] == {"in-tactic:out": 1, "subtechnique-of:out": 1, "uses:in": 1}


def test_get_node_unknown(tools):
    assert set(tools.get_node("X1")) == {"error"}


# call dispatch


def test_call_dispatch(tools):
    assert tools.call("find_entity", {"query": "EvilRAT"}) == tools.find_entity("EvilRAT")
    assert tools.call(
        "get_neighbors", {"entity_ids": ["G0002"], "relation": "uses", "direction": "out"}
    ) == tools.get_neighbors("G0002", "uses", "out")
    assert tools.call("get_node", {"entity_id": "M1000"})["name"] == "User Training"


def test_call_unknown_tool(tools):
    result = tools.call("delete_graph", {})
    assert set(result) == {"error"}
    assert "get_neighbors" in result["error"]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_node", {}),
        ("get_node", {"entity_id": "G0001", "extra": 1}),
        ("get_neighbors", {"entity_ids": ["G0001"]}),
        ("get_neighbors", {"entity_id": "G0001", "relation": "uses", "direction": "out"}),
        ("find_entity", "EvilRAT"),
    ],
)
def test_call_bad_arguments(tools, name, arguments):
    assert set(tools.call(name, arguments)) == {"error"}


def test_call_results_are_json_serialisable(tools):
    for name, arguments in [
        ("find_entity", {"query": "group"}),
        ("get_neighbors", {"entity_ids": ["G0001"], "relation": "uses", "direction": "out"}),
        ("get_node", {"entity_id": "T1000"}),
    ]:
        json.dumps(tools.call(name, arguments))


# TOOL_SPECS


def test_tool_specs_match_dispatch(tools):
    names = [spec["function"]["name"] for spec in TOOL_SPECS]
    assert names == ["find_entity", "get_neighbors", "get_node"]
    for spec in TOOL_SPECS:
        assert spec["type"] == "function"
        params = spec["function"]["parameters"]
        assert params["type"] == "object"
        assert set(params["required"]) <= set(params["properties"])
        signature = inspect.signature(getattr(tools, spec["function"]["name"]))
        assert set(params["properties"]) == set(signature.parameters)
        required = {
            p.name for p in signature.parameters.values() if p.default is inspect.Parameter.empty
        }
        assert set(params["required"]) == required
    json.dumps(TOOL_SPECS)


def test_tool_specs_enums(tools):
    props = TOOL_SPECS[1]["function"]["parameters"]["properties"]
    assert props["relation"]["enum"] == [
        "uses",
        "mitigates",
        "subtechnique-of",
        "attributed-to",
        "in-tactic",
    ]
    assert props["direction"]["enum"] == ["out", "in"]
    assert props["target_type"]["enum"] == [
        "Group",
        "Technique",
        "Software",
        "Mitigation",
        "Tactic",
        "Campaign",
    ]
