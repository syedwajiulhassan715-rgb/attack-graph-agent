"""NetworkX graph -> tensors for relational link prediction.

Nodes get a stable index (sorted STIX IDs). Every graph edge (h, r, t) becomes a
positive training triple. Message passing additionally runs over inverse edges
(t, r^-1, h), so information flows both ways; the decoder only scores forward
relations.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence

import networkx as nx
import torch
from pydantic import BaseModel, ConfigDict

from kgagent.agent.schema import Triple

VAL_FRACTION = 0.05  # share of the agent graph's `uses` edges used for model selection
VAL_SEED = 0


class KGIndex(BaseModel):
    """Stable mappings between graph IDs and tensor indices."""

    nodes: list[str]  # index -> STIX ID
    node_types: list[str]  # index -> node type
    relations: list[str]  # forward relation index -> name

    @classmethod
    def from_graph(cls, graph: nx.MultiDiGraph) -> KGIndex:
        nodes = sorted(graph.nodes)
        return cls(
            nodes=nodes,
            node_types=[graph.nodes[n]["type"] for n in nodes],
            relations=sorted({k for _, _, k in graph.edges(keys=True)}),
        )

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_relations(self) -> int:
        return len(self.relations)

    def node_id(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.nodes)}

    def relation_id(self) -> dict[str, int]:
        return {r: i for i, r in enumerate(self.relations)}

    def nodes_by_type(self) -> dict[str, torch.Tensor]:
        """Node type -> tensor of node indices of that type (for negative sampling)."""
        groups: dict[str, list[int]] = {}
        for i, node_type in enumerate(self.node_types):
            groups.setdefault(node_type, []).append(i)
        return {t: torch.tensor(ix, dtype=torch.long) for t, ix in sorted(groups.items())}


class TripleTensor(BaseModel):
    """Triples as index tensors: heads, relations, tails (each shape [n])."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    head: torch.Tensor
    relation: torch.Tensor
    tail: torch.Tensor

    def __len__(self) -> int:
        return int(self.head.numel())


def graph_triples(graph: nx.MultiDiGraph) -> list[Triple]:
    """All edges of a graph as triples, sorted for determinism."""
    triples = [Triple(head=h, relation=k, tail=t) for h, t, k in graph.edges(keys=True)]
    return sorted(triples, key=Triple.as_tuple)


def to_tensor(triples: Iterable[Triple], index: KGIndex) -> TripleTensor:
    node_id, rel_id = index.node_id(), index.relation_id()
    rows = [(node_id[t.head], rel_id[t.relation], node_id[t.tail]) for t in triples]
    data = torch.tensor(rows, dtype=torch.long).reshape(-1, 3)
    return TripleTensor(head=data[:, 0], relation=data[:, 1], tail=data[:, 2])


def message_graph(triples: TripleTensor, n_relations: int) -> tuple[torch.Tensor, torch.Tensor]:
    """edge_index [2, 2E] and edge_type [2E] with inverse edges as relation r + R."""
    edge_index = torch.cat(
        [
            torch.stack([triples.head, triples.tail]),
            torch.stack([triples.tail, triples.head]),
        ],
        dim=1,
    )
    edge_type = torch.cat([triples.relation, triples.relation + n_relations])
    return edge_index, edge_type


def split_validation(
    triples: Sequence[Triple], fraction: float = VAL_FRACTION, seed: int = VAL_SEED
) -> tuple[list[Triple], list[Triple]]:
    """(train, val): val is a seeded sample of `uses` triples, used only to pick the epoch."""
    uses = [t for t in triples if t.relation == "uses"]
    n_val = round(fraction * len(uses))
    val = set(random.Random(seed).sample(uses, n_val)) if n_val else set()
    train = [t for t in triples if t not in val]
    return train, sorted(val, key=Triple.as_tuple)
