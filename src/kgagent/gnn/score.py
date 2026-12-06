"""Score claimed triples with a trained R-GCN: score(head, relation, tail) -> probability.

The checkpoint stores the final node embeddings (encoded over the full agent graph)
and the DistMult relation vectors, so scoring needs no graph and no message passing.
"""

from __future__ import annotations

from pathlib import Path

import torch
from pydantic import BaseModel

from kgagent.agent.schema import Triple
from kgagent.gnn.data import KGIndex, message_graph, to_tensor
from kgagent.gnn.rgcn import GNNConfig, RGCNLinkPredictor

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_PATH = ROOT / "artifacts" / "rgcn.pt"


class ScoredTriple(BaseModel):
    head: str
    relation: str
    tail: str
    probability: float | None  # None when the head, tail or relation is unknown
    reason: str | None = None


class GNNScorer:
    def __init__(self, index: KGIndex, z: torch.Tensor, relation: torch.Tensor) -> None:
        self.index = index
        self.z = z
        self.relation = relation
        self._node_id = index.node_id()
        self._rel_id = index.relation_id()

    @classmethod
    def from_model(
        cls, model: RGCNLinkPredictor, index: KGIndex, graph_triples: list[Triple]
    ) -> GNNScorer:
        """Encode over `graph_triples` (the agent graph) and freeze the embeddings."""
        edge_index, edge_type = message_graph(to_tensor(graph_triples, index), index.n_relations)
        model.eval()
        with torch.no_grad():
            z = model.encode(edge_index, edge_type)
        return cls(index, z.detach().clone(), model.relation.detach().clone())

    def save(self, path: Path, config: GNNConfig, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "index": self.index.model_dump(),
                "z": self.z,
                "relation": self.relation,
                "config": config.model_dump(),
                **(extra or {}),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path = CHECKPOINT_PATH) -> GNNScorer:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; train it with `make gnn`")
        data = torch.load(path, weights_only=True)
        return cls(KGIndex.model_validate(data["index"]), data["z"], data["relation"])

    def logit(self, head: str, relation: str, tail: str) -> float | None:
        h, t = self._node_id.get(head), self._node_id.get(tail)
        r = self._rel_id.get(relation)
        if h is None or t is None or r is None:
            return None
        return float((self.z[h] * self.relation[r] * self.z[t]).sum())

    def score(self, head: str, relation: str, tail: str) -> float | None:
        """Probability that (head, relation, tail) is a true edge; None if unscorable."""
        logit = self.logit(head, relation, tail)
        return None if logit is None else float(torch.sigmoid(torch.tensor(logit)))

    def score_triple(self, head: str, relation: str, tail: str) -> ScoredTriple:
        reason = None
        if head not in self._node_id:
            reason = "unknown head"
        elif tail not in self._node_id:
            reason = "unknown tail"
        elif relation not in self._rel_id:
            reason = "unknown relation"
        return ScoredTriple(
            head=head,
            relation=relation,
            tail=tail,
            probability=self.score(head, relation, tail),
            reason=reason,
        )
