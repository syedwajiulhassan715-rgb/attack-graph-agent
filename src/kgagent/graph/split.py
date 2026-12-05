"""Seeded hold-out split of `uses` edges.

The held-out edges are removed from the graph the agent queries and the GNN
trains on. They stay in the full graph, which defines the ground truth.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import networkx as nx

from kgagent.agent.schema import Triple
from kgagent.graph.build import Relation

DEFAULT_FRACTION = 0.1
DEFAULT_SEED = 0


def uses_edges(graph: nx.MultiDiGraph) -> list[Triple]:
    """All `uses` edges, sorted so the split does not depend on insertion order."""
    rel = Relation.USES.value
    edges = [Triple(head=h, relation=k, tail=t) for h, t, k in graph.edges(keys=True) if k == rel]
    return sorted(edges, key=Triple.as_tuple)


def split_uses_edges(
    graph: nx.MultiDiGraph, fraction: float = DEFAULT_FRACTION, seed: int = DEFAULT_SEED
) -> tuple[nx.MultiDiGraph, list[Triple]]:
    """Return (agent_graph, heldout). The agent graph keeps every node.

    Exactly round(fraction * n_uses) edges are held out, chosen uniformly at
    random with `random.Random(seed)`. The input graph is not modified.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    candidates = uses_edges(graph)
    n_heldout = round(fraction * len(candidates))
    heldout = sorted(random.Random(seed).sample(candidates, n_heldout), key=Triple.as_tuple)

    agent_graph = graph.copy()
    for triple in heldout:
        agent_graph.remove_edge(triple.head, triple.tail, key=triple.relation)
    agent_graph.graph["heldout_fraction"] = fraction
    agent_graph.graph["heldout_seed"] = seed
    agent_graph.graph["n_heldout"] = n_heldout
    return agent_graph, heldout


def write_heldout(heldout: list[Triple], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for triple in heldout:
            f.write(triple.model_dump_json() + "\n")


def read_heldout(path: Path) -> list[Triple]:
    with path.open(encoding="utf-8") as f:
        return [Triple.model_validate(json.loads(line)) for line in f if line.strip()]
