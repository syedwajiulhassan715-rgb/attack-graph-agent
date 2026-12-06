"""Train the R-GCN on the agent graph and evaluate it on the held-out `uses` edges.

Writes artifacts/rgcn.pt (gitignored) and results/gnn_summary.md (committed).
Usage: uv run python scripts/train_gnn.py [--epochs N]
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from kgagent.agent.schema import Triple
from kgagent.eval.metrics import auroc
from kgagent.gnn.data import KGIndex, graph_triples, split_validation
from kgagent.gnn.rgcn import (
    GNNConfig,
    RankMetrics,
    filtered_ranks,
    rank_metrics,
    train,
)
from kgagent.gnn.score import CHECKPOINT_PATH, GNNScorer
from kgagent.graph.build import build_graph_from_file
from kgagent.graph.split import split_uses_edges
from kgagent.questions.generate import BUNDLE_PATH

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "results" / "gnn_summary.md"

ScoresFor = Callable[[int, int], torch.Tensor]


def popularity_scorer(index: KGIndex, triples: Sequence[Triple]) -> ScoresFor:
    """Baseline: a tail's score is how often it is the tail of relation r (ignores head)."""
    counts = torch.zeros(index.n_relations, index.n_nodes)
    node_id, rel_id = index.node_id(), index.relation_id()
    for t in triples:
        counts[rel_id[t.relation], node_id[t.tail]] += 1
    return lambda h, r: counts[r]


def gnn_scorer(scorer: GNNScorer) -> ScoresFor:
    return lambda h, r: (scorer.z[h] * scorer.relation[r] * scorer.z).sum(dim=-1)


def corrupted_negatives(
    positives: Sequence[Triple], index: KGIndex, known: set[tuple[str, str, str]], seed: int = 0
) -> list[Triple]:
    """One false triple per positive: same head and relation, random tail of the same type."""
    rng = random.Random(seed)
    by_type: dict[str, list[str]] = {}
    for node, node_type in zip(index.nodes, index.node_types, strict=True):
        by_type.setdefault(node_type, []).append(node)
    type_of = dict(zip(index.nodes, index.node_types, strict=True))
    out = []
    for p in positives:
        while True:
            tail = rng.choice(by_type[type_of[p.tail]])
            if (p.head, p.relation, tail) not in known:
                out.append(Triple(head=p.head, relation=p.relation, tail=tail))
                break
    return out


def classification_auroc(
    score: Callable[[Triple], float], positives: Sequence[Triple], negatives: Sequence[Triple]
) -> float | None:
    scores = [score(t) for t in [*positives, *negatives]]
    labels = [True] * len(positives) + [False] * len(negatives)
    return auroc(scores, labels)


def _row(name: str, m: RankMetrics, auc: float | None) -> str:
    auc_text = "n/a" if auc is None else f"{auc:.3f}"
    return (
        f"| {name} | {m.n} | {m.mrr:.3f} | {m.hits_at_1:.3f} | {m.hits_at_10:.3f} | "
        f"{m.mean_rank:.1f} | {auc_text} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=GNNConfig().epochs)
    args = parser.parse_args()
    config = GNNConfig(epochs=args.epochs)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)  # bit-identical results across machines with different cores

    full_graph = build_graph_from_file(BUNDLE_PATH)
    agent_graph, heldout = split_uses_edges(full_graph)
    index = KGIndex.from_graph(full_graph)
    agent_triples = graph_triples(agent_graph)
    train_triples, val_triples = split_validation(agent_triples)
    agent_known = {t.as_tuple() for t in agent_triples}
    full_known = agent_known | {t.as_tuple() for t in heldout}
    print(
        f"nodes {index.n_nodes}  relations {index.relations}  train {len(train_triples)}  "
        f"val {len(val_triples)}  held-out test {len(heldout)}"
    )

    start = time.perf_counter()
    # Validation ranks are filtered with the agent graph only: held-out edges stay unseen.
    model, log = train(index, train_triples, val_triples, agent_known, config)
    train_s = time.perf_counter() - start
    scorer = GNNScorer.from_model(model, index, agent_triples)
    scorer.save(CHECKPOINT_PATH, config, {"best_epoch": log.best_epoch})
    print(f"trained in {train_s:.0f}s, best epoch {log.best_epoch}; saved {CHECKPOINT_PATH}")

    negatives = corrupted_negatives(heldout, index, full_known)
    popularity = popularity_scorer(index, agent_triples)
    node_id, rel_id = index.node_id(), index.relation_id()

    def pop_score(t: Triple) -> float:
        return float(popularity(node_id[t.head], rel_id[t.relation])[node_id[t.tail]])

    def gnn_score(t: Triple) -> float:
        return scorer.logit(t.head, t.relation, t.tail) or 0.0

    methods: list[tuple[str, ScoresFor, Callable[[Triple], float]]] = [
        ("R-GCN + DistMult", gnn_scorer(scorer), gnn_score),
        ("tail popularity", popularity, pop_score),
    ]
    type_of = dict(zip(index.nodes, index.node_types, strict=True))
    pairs = sorted({(type_of[t.head], type_of[t.tail]) for t in heldout})

    lines = [
        "# GNN link prediction",
        "",
        "Generated by `scripts/train_gnn.py`. Do not edit by hand.",
        "",
        f"R-GCN encoder (2 layers, {config.num_bases} bases, dim {config.dim}) with a DistMult "
        f"decoder, trained on the agent graph ({len(train_triples)} triples; "
        f"{len(val_triples)} `uses` triples kept for epoch selection). Best epoch "
        f"{log.best_epoch} (validation MRR {log.best_val_mrr:.3f}), a few minutes on CPU, "
        f"seed {config.seed}. Dropout, weight decay and dim were chosen by validation MRR "
        "over a 2x2x2 grid; the held-out test edges played no part in any choice.",
        "",
        f"Test set: the {len(heldout)} held-out `uses` edges, never seen in training. "
        "Ranking: the true tail among all nodes of its type, filtered (other known true tails "
        "removed), ties at the mean rank. AUROC: held-out edges vs. one corrupted edge each "
        "(same head, random tail of the same type, not a known edge).",
        "",
        "## Held-out `uses` edges",
        "",
        "| scorer | n | MRR | Hits@1 | Hits@10 | mean rank | AUROC true vs corrupted |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, scores_for, score_fn in methods:
        ranks = filtered_ranks(scores_for, heldout, index, full_known)
        auc = classification_auroc(score_fn, heldout, negatives)
        lines.append(_row(name, rank_metrics(ranks), auc))
        print(lines[-1])

    lines += [
        "",
        "## By edge type (head type -> tail type)",
        "",
        "| edge type | scorer | n | MRR | Hits@1 | Hits@10 | mean rank | AUROC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for head_type, tail_type in pairs:
        subset = [
            i
            for i, t in enumerate(heldout)
            if (type_of[t.head], type_of[t.tail]) == (head_type, tail_type)
        ]
        pos = [heldout[i] for i in subset]
        neg = [negatives[i] for i in subset]
        for name, scores_for, score_fn in methods:
            m = rank_metrics(filtered_ranks(scores_for, pos, index, full_known))
            auc = classification_auroc(score_fn, pos, neg)
            lines.append(_row(f"{head_type} -> {tail_type} | {name}", m, auc))

    lines += [
        "",
        "## Training curve",
        "",
        "| epoch | train loss | val MRR |",
        "|---|---|---|",
        *[f"| {e} | {loss:.4f} | {mrr:.4f} |" for e, loss, mrr in log.history],
    ]
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {SUMMARY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
