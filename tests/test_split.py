"""Tests for graph/split.py on the fixture graph (6 `uses` edges, 12 edges total)."""

import pytest

from kgagent.agent.schema import Triple
from kgagent.graph.split import read_heldout, split_uses_edges, uses_edges, write_heldout


def test_uses_edges_are_sorted_and_complete(mini_graph):
    edges = uses_edges(mini_graph)
    assert len(edges) == 6
    assert edges == sorted(edges, key=Triple.as_tuple)
    assert all(e.relation == "uses" for e in edges)


def test_split_sizes_and_partition(mini_graph):
    agent_graph, heldout = split_uses_edges(mini_graph, fraction=0.5, seed=0)
    assert len(heldout) == 3
    remaining = set(uses_edges(agent_graph))
    assert remaining.isdisjoint(heldout)
    assert remaining | set(heldout) == set(uses_edges(mini_graph))


def test_only_uses_edges_removed_and_nodes_kept(mini_graph):
    agent_graph, heldout = split_uses_edges(mini_graph, fraction=0.5, seed=0)
    assert set(agent_graph.nodes) == set(mini_graph.nodes)
    assert agent_graph.number_of_edges() == mini_graph.number_of_edges() - len(heldout)
    for h, t, k in mini_graph.edges(keys=True):
        if k != "uses":
            assert agent_graph.has_edge(h, t, key=k)


def test_input_graph_not_modified(mini_graph):
    before = mini_graph.number_of_edges()
    split_uses_edges(mini_graph, fraction=0.5, seed=0)
    assert mini_graph.number_of_edges() == before


def test_split_is_deterministic_per_seed(mini_graph):
    _, a = split_uses_edges(mini_graph, fraction=0.5, seed=0)
    _, b = split_uses_edges(mini_graph, fraction=0.5, seed=0)
    assert a == b
    others = {tuple(split_uses_edges(mini_graph, fraction=0.5, seed=s)[1]) for s in range(10)}
    assert len(others) > 1  # different seeds give different splits


def test_zero_fraction_holds_out_nothing(mini_graph):
    agent_graph, heldout = split_uses_edges(mini_graph, fraction=0.0)
    assert heldout == []
    assert agent_graph.number_of_edges() == mini_graph.number_of_edges()


def test_default_fraction_rounds(mini_graph):
    _, heldout = split_uses_edges(mini_graph)  # 10% of 6 = 0.6 -> 1
    assert len(heldout) == 1


@pytest.mark.parametrize("fraction", [-0.1, 1.0, 1.5])
def test_invalid_fraction(mini_graph, fraction):
    with pytest.raises(ValueError):
        split_uses_edges(mini_graph, fraction=fraction)


def test_split_metadata(mini_graph):
    agent_graph, heldout = split_uses_edges(mini_graph, fraction=0.5, seed=3)
    assert agent_graph.graph["heldout_seed"] == 3
    assert agent_graph.graph["n_heldout"] == len(heldout)


def test_heldout_roundtrip(mini_graph, tmp_path):
    _, heldout = split_uses_edges(mini_graph, fraction=0.5, seed=0)
    path = tmp_path / "heldout.jsonl"
    write_heldout(heldout, path)
    assert read_heldout(path) == heldout
