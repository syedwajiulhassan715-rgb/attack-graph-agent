"""R-GCN encoder + DistMult decoder for link prediction, with training and ranking eval.

Encoder: learned node embeddings -> 2 RGCNConv layers (basis decomposition) over
forward and inverse edges. Decoder: DistMult, score(h, r, t) = <z_h, w_r, z_t>.
Training: full batch, binary cross-entropy against negatives made by corrupting the
tail with a random node of the same type. The epoch is picked by filtered MRR on a
validation split of the agent graph; held-out edges are never seen in training.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn
from torch_geometric.nn import RGCNConv

from kgagent.agent.schema import Triple
from kgagent.gnn.data import KGIndex, TripleTensor, message_graph, to_tensor


class GNNConfig(BaseModel):
    # dim, dropout and weight decay were picked by validation MRR over the grid
    # dropout {0.2, 0.5} x weight_decay {0, 5e-4} x dim {64, 128}; the held-out test
    # edges played no part in the choice.
    dim: int = 128
    num_bases: int = 4
    dropout: float = 0.5
    lr: float = 0.01
    weight_decay: float = 0.0
    epochs: int = 500
    negatives: int = 16
    eval_every: int = 10
    patience: int = 5  # evaluations without validation improvement before stopping
    seed: int = 0


class RGCNLinkPredictor(nn.Module):
    def __init__(self, n_nodes: int, n_relations: int, config: GNNConfig) -> None:
        super().__init__()
        self.n_relations = n_relations
        self.dropout = config.dropout
        self.embedding = nn.Embedding(n_nodes, config.dim)
        # Message passing over 2R edge types: forward relations and their inverses.
        self.conv1 = RGCNConv(config.dim, config.dim, 2 * n_relations, num_bases=config.num_bases)
        self.conv2 = RGCNConv(config.dim, config.dim, 2 * n_relations, num_bases=config.num_bases)
        self.relation = nn.Parameter(torch.empty(n_relations, config.dim))
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.relation)

    def encode(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        x = self.embedding.weight
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index, edge_type)

    def decode(
        self, z: torch.Tensor, head: torch.Tensor, relation: torch.Tensor, tail: torch.Tensor
    ) -> torch.Tensor:
        """DistMult logits for index tensors of equal shape."""
        return (z[head] * self.relation[relation] * z[tail]).sum(dim=-1)


def corrupt_tails(
    triples: TripleTensor,
    n_negatives: int,
    candidates_by_type: dict[str, torch.Tensor],
    node_types: list[str],
    generator: torch.Generator,
) -> torch.Tensor:
    """Random tails of the same node type as each true tail, shape [n, n_negatives]."""
    out = torch.empty(len(triples), n_negatives, dtype=torch.long)
    tail_types = [node_types[i] for i in triples.tail.tolist()]
    for node_type, pool in candidates_by_type.items():
        rows = torch.tensor([i for i, t in enumerate(tail_types) if t == node_type])
        if rows.numel() == 0:
            continue
        picks = torch.randint(len(pool), (rows.numel(), n_negatives), generator=generator)
        out[rows] = pool[picks]
    return out


class RankMetrics(BaseModel):
    n: int
    mrr: float
    hits_at_1: float
    hits_at_10: float
    mean_rank: float


def filtered_ranks(
    scores_for: Callable[[int, int], torch.Tensor],
    queries: Iterable[Triple],
    index: KGIndex,
    known: set[tuple[str, str, str]],
) -> list[float]:
    """Filtered tail rank for each query among all nodes of the true tail's type.

    `scores_for(head_idx, relation_idx)` returns a score for every node. Other true
    tails (any triple in `known`) are removed from the candidates. Ties count at the
    mean rank, so a constant scorer gets the expected random rank, not rank 1.
    """
    node_id, rel_id = index.node_id(), index.relation_id()
    by_type = index.nodes_by_type()
    ranks = []
    for q in queries:
        h, r, t = node_id[q.head], rel_id[q.relation], node_id[q.tail]
        candidates = by_type[index.node_types[t]]
        keep = torch.tensor(
            [
                c == t or (q.head, q.relation, index.nodes[c]) not in known
                for c in candidates.tolist()
            ]
        )
        candidates = candidates[keep]
        scores = scores_for(h, r)[candidates]
        target = scores_for(h, r)[t]
        greater = int((scores > target).sum())
        equal = int((scores == target).sum()) - 1  # minus the true tail itself
        ranks.append(1 + greater + equal / 2)
    return ranks


def rank_metrics(ranks: list[float]) -> RankMetrics:
    n = len(ranks)
    if n == 0:
        return RankMetrics(n=0, mrr=0.0, hits_at_1=0.0, hits_at_10=0.0, mean_rank=0.0)
    return RankMetrics(
        n=n,
        mrr=sum(1 / r for r in ranks) / n,
        hits_at_1=sum(r <= 1 for r in ranks) / n,
        hits_at_10=sum(r <= 10 for r in ranks) / n,
        mean_rank=sum(ranks) / n,
    )


def model_scorer(model: RGCNLinkPredictor, z: torch.Tensor) -> Callable[[int, int], torch.Tensor]:
    """scores_for(h, r) for every candidate tail, memoised per (h, r)."""
    cache: dict[tuple[int, int], torch.Tensor] = {}

    def scores_for(h: int, r: int) -> torch.Tensor:
        if (h, r) not in cache:
            cache[(h, r)] = (z[h] * model.relation[r] * z).sum(dim=-1)
        return cache[(h, r)]

    return scores_for


class TrainLog(BaseModel):
    best_epoch: int
    best_val_mrr: float
    history: list[tuple[int, float, float]]  # (epoch, train loss, val MRR)


def train(
    index: KGIndex,
    train_triples: list[Triple],
    val_triples: list[Triple],
    known: set[tuple[str, str, str]],
    config: GNNConfig,
    log: Callable[[str], None] = print,
) -> tuple[RGCNLinkPredictor, TrainLog]:
    """Train on `train_triples` (also the message graph); select the epoch on val MRR."""
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model = RGCNLinkPredictor(index.n_nodes, index.n_relations, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    positives = to_tensor(train_triples, index)
    edge_index, edge_type = message_graph(positives, index.n_relations)
    by_type = index.nodes_by_type()

    best_state, best_mrr, best_epoch, stale = None, -1.0, 0, 0
    history: list[tuple[int, float, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        z = model.encode(edge_index, edge_type)
        negative_tails = corrupt_tails(
            positives, config.negatives, by_type, index.node_types, generator
        )
        pos = model.decode(z, positives.head, positives.relation, positives.tail)
        neg = model.decode(
            z,
            positives.head.unsqueeze(1).expand_as(negative_tails),
            positives.relation.unsqueeze(1).expand_as(negative_tails),
            negative_tails,
        )
        loss = F.binary_cross_entropy_with_logits(
            pos, torch.ones_like(pos)
        ) + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))
        loss.backward()
        optimizer.step()

        if epoch % config.eval_every == 0 or epoch == config.epochs:
            model.eval()
            with torch.no_grad():
                z = model.encode(edge_index, edge_type)
                val = rank_metrics(
                    filtered_ranks(model_scorer(model, z), val_triples, index, known)
                )
            history.append((epoch, loss.item(), val.mrr))
            log(f"epoch {epoch:4d}  loss {loss.item():.4f}  val MRR {val.mrr:.4f}")
            if val.mrr > best_mrr:
                best_state, best_mrr, best_epoch, stale = (
                    copy.deepcopy(model.state_dict()),
                    val.mrr,
                    epoch,
                    0,
                )
            else:
                stale += 1
                if stale >= config.patience:
                    log(f"early stop: no val improvement in {config.patience} evaluations")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, TrainLog(best_epoch=best_epoch, best_val_mrr=best_mrr, history=history)
