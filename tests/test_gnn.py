"""Tests for gnn/ (data conversion, negative sampling, ranking, scorer) and eval/invented.py."""

import torch

from kgagent.agent.schema import Triple
from kgagent.eval.invented import classify, edge_schema
from kgagent.gnn.data import (
    KGIndex,
    graph_triples,
    message_graph,
    split_validation,
    to_tensor,
)
from kgagent.gnn.rgcn import GNNConfig, corrupt_tails, filtered_ranks, rank_metrics, train
from kgagent.gnn.score import GNNScorer

G1, G2 = "intrusion-set--g1", "intrusion-set--g2"
T1, T1_001, T2 = "attack-pattern--t1", "attack-pattern--t1-001", "attack-pattern--t2"
S1, S2 = "malware--s1", "tool--s2"
TA1 = "x-mitre-tactic--ta1"


def test_index_is_sorted_and_typed(mini_graph):
    index = KGIndex.from_graph(mini_graph)
    assert index.nodes == sorted(mini_graph.nodes)
    assert index.n_nodes == 11
    assert index.relations == ["attributed-to", "in-tactic", "mitigates", "subtechnique-of", "uses"]
    assert index.node_types[index.node_id()[G1]] == "Group"
    techniques = {index.nodes[i] for i in index.nodes_by_type()["Technique"].tolist()}
    assert techniques == {T1, T1_001, T2}


def test_message_graph_adds_inverse_edges(mini_graph):
    index = KGIndex.from_graph(mini_graph)
    triples = to_tensor(graph_triples(mini_graph), index)
    edge_index, edge_type = message_graph(triples, index.n_relations)
    n = len(triples)
    assert n == 12
    assert edge_index.shape == (2, 2 * n)
    # The inverse of edge i is edge i + n: reversed endpoints, relation shifted by R.
    assert torch.equal(edge_index[0, n:], edge_index[1, :n])
    assert torch.equal(edge_index[1, n:], edge_index[0, :n])
    assert torch.equal(edge_type[n:], edge_type[:n] + index.n_relations)


def test_split_validation_only_uses_and_disjoint(mini_graph):
    triples = graph_triples(mini_graph)
    train_a, val_a = split_validation(triples, fraction=0.4, seed=0)
    train_b, val_b = split_validation(triples, fraction=0.4, seed=0)
    assert (train_a, val_a) == (train_b, val_b)  # seeded
    assert len(val_a) == 2  # round(0.4 * 5 uses edges)
    assert all(t.relation == "uses" for t in val_a)
    assert set(train_a).isdisjoint(val_a)
    assert len(train_a) + len(val_a) == len(triples)


def test_corrupt_tails_keep_node_type(mini_graph):
    index = KGIndex.from_graph(mini_graph)
    triples = to_tensor(graph_triples(mini_graph), index)
    generator = torch.Generator().manual_seed(0)
    negatives = corrupt_tails(triples, 20, index.nodes_by_type(), index.node_types, generator)
    assert negatives.shape == (len(triples), 20)
    for row, tail in enumerate(triples.tail.tolist()):
        wanted = index.node_types[tail]
        assert {index.node_types[n] for n in negatives[row].tolist()} == {wanted}


def test_filtered_rank_by_hand(mini_graph):
    index = KGIndex.from_graph(mini_graph)
    ids = index.node_id()
    # Scores over the three techniques: T1 highest, T2 middle, T1.001 lowest.
    scores = torch.zeros(index.n_nodes)
    scores[ids[T1]], scores[ids[T2]], scores[ids[T1_001]] = 3.0, 2.0, 1.0
    query = Triple(head=G1, relation="uses", tail=T2)

    # Unfiltered: T1 outranks T2 -> rank 2.
    assert filtered_ranks(lambda h, r: scores, [query], index, set()) == [2.0]
    # G1 -uses-> T1 is a known true edge, so it is filtered out -> rank 1.
    known = {(G1, "uses", T1)}
    assert filtered_ranks(lambda h, r: scores, [query], index, known) == [1.0]


def test_ties_count_at_mean_rank(mini_graph):
    index = KGIndex.from_graph(mini_graph)
    constant = torch.zeros(index.n_nodes)
    query = Triple(head=G1, relation="uses", tail=T2)
    # Three techniques all tied: expected rank (1 + 2 + 3) / 3 = 2.
    assert filtered_ranks(lambda h, r: constant, [query], index, set()) == [2.0]


def test_rank_metrics():
    m = rank_metrics([1.0, 2.0, 20.0])
    assert m.n == 3
    assert abs(m.mrr - (1 + 0.5 + 0.05) / 3) < 1e-9
    assert m.hits_at_1 == 1 / 3
    assert m.hits_at_10 == 2 / 3
    assert rank_metrics([]).n == 0


def test_train_and_score_round_trip(mini_graph, tmp_path):
    index = KGIndex.from_graph(mini_graph)
    triples = graph_triples(mini_graph)
    train_t, val_t = split_validation(triples, fraction=0.4)
    known = {t.as_tuple() for t in triples}
    config = GNNConfig(dim=8, num_bases=2, epochs=20, eval_every=5, negatives=2)
    model, log = train(index, train_t, val_t, known, config, log=lambda s: None)
    assert 5 <= log.best_epoch <= 20
    assert len(log.history) >= 1

    scorer = GNNScorer.from_model(model, index, triples)
    p = scorer.score(G1, "uses", T1)
    assert p is not None and 0.0 < p < 1.0
    assert scorer.score("intrusion-set--nope", "uses", T1) is None
    assert scorer.score(G1, "invented-relation", T1) is None
    assert scorer.score_triple(G1, "uses", "x").reason == "unknown tail"

    path = tmp_path / "rgcn.pt"
    scorer.save(path, config)
    loaded = GNNScorer.load(path)
    assert loaded.score(G1, "uses", T1) == p


def test_training_is_deterministic(mini_graph):
    index = KGIndex.from_graph(mini_graph)
    triples = graph_triples(mini_graph)
    train_t, val_t = split_validation(triples, fraction=0.4)
    known = {t.as_tuple() for t in triples}
    config = GNNConfig(dim=8, num_bases=2, epochs=10, eval_every=5, negatives=2)
    a, _ = train(index, train_t, val_t, known, config, log=lambda s: None)
    b, _ = train(index, train_t, val_t, known, config, log=lambda s: None)
    assert torch.equal(a.relation, b.relation)


def test_classify_invented(mini_graph):
    schema = edge_schema(mini_graph)
    heldout = {(G2, "uses", T1)}
    assert classify(Triple(head=G2, relation="uses", tail=T1), mini_graph, heldout, schema) == (
        "heldout"
    )
    # Group uses Technique fits the schema but is not an edge.
    assert classify(Triple(head=G2, relation="uses", tail=T2), mini_graph, set(), schema) == (
        "false_typed"
    )
    # A real edge cited backwards: G1 -uses-> T1 exists.
    assert classify(Triple(head=T1, relation="uses", tail=G1), mini_graph, set(), schema) == (
        "reversed"
    )
    # Technique uses Group never occurs: a schema check catches it.
    assert classify(Triple(head=T2, relation="uses", tail=G1), mini_graph, set(), schema) == (
        "false_untyped"
    )
    assert classify(Triple(head="G9999", relation="uses", tail=T1), mini_graph, set(), schema) == (
        "unscorable"
    )
    assert classify(Triple(head=S1, relation="in-tactic", tail=TA1), mini_graph, set(), schema) == (
        "false_untyped"
    )
    assert S2 in mini_graph
