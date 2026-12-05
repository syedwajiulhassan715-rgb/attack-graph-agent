"""Question templates. Each template is a typed relation path from an anchor entity.

The path is the single definition of what a template means: the generator walks
it to compute ground truth, and the verifier checks cited evidence against it.
"""

from __future__ import annotations

from typing import Literal

import networkx as nx
from pydantic import BaseModel, ConfigDict

from kgagent.graph.build import NodeType, Relation

Direction = Literal["out", "in"]


class PathStep(BaseModel):
    """Follow `relation` edges in `direction`, keeping only nodes of `target_type`.

    "out" follows head -> tail; "in" follows tail -> head (the anchor side is the tail).
    """

    model_config = ConfigDict(frozen=True)

    relation: Relation
    direction: Direction
    target_type: NodeType


class Template(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    text: str  # format string with {entity}
    anchor_type: NodeType
    path: tuple[PathStep, ...]

    @property
    def hops(self) -> int:
        return len(self.path)

    @property
    def answer_type(self) -> NodeType:
        return self.path[-1].target_type


def step(relation: Relation, direction: Direction, target_type: NodeType) -> PathStep:
    return PathStep(relation=relation, direction=direction, target_type=target_type)


USES, MITIGATES, IN_TACTIC = Relation.USES, Relation.MITIGATES, Relation.IN_TACTIC
GROUP, TECHNIQUE, SOFTWARE = NodeType.GROUP, NodeType.TECHNIQUE, NodeType.SOFTWARE
MITIGATION, TACTIC = NodeType.MITIGATION, NodeType.TACTIC

TEMPLATES: tuple[Template, ...] = (
    Template(
        name="group_techniques",
        text="Which techniques does {entity} use?",
        anchor_type=GROUP,
        path=(step(USES, "out", TECHNIQUE),),
    ),
    Template(
        name="group_technique_mitigations",
        text="Which mitigations address techniques used by {entity}?",
        anchor_type=GROUP,
        path=(step(USES, "out", TECHNIQUE), step(MITIGATES, "in", MITIGATION)),
    ),
    Template(
        name="technique_software_groups",
        text="Which groups use software that {entity} is associated with?",
        anchor_type=TECHNIQUE,
        path=(step(USES, "in", SOFTWARE), step(USES, "in", GROUP)),
    ),
    Template(
        name="group_software_technique_tactics",
        text="Which tactics are covered by techniques used by software that {entity} uses?",
        anchor_type=GROUP,
        path=(
            step(USES, "out", SOFTWARE),
            step(USES, "out", TECHNIQUE),
            step(IN_TACTIC, "out", TACTIC),
        ),
    ),
)

TEMPLATES_BY_NAME: dict[str, Template] = {t.name: t for t in TEMPLATES}


def neighbors_by_step(graph: nx.MultiDiGraph, node: str, path_step: PathStep) -> set[str]:
    """Nodes one step away from `node` along `path_step`."""
    rel = path_step.relation.value
    if path_step.direction == "out":
        candidates = (t for _, t, k in graph.out_edges(node, keys=True) if k == rel)
    else:
        candidates = (h for h, _, k in graph.in_edges(node, keys=True) if k == rel)
    return {n for n in candidates if graph.nodes[n]["type"] == path_step.target_type}


def follow_path(graph: nx.MultiDiGraph, anchor: str, path: tuple[PathStep, ...]) -> set[str]:
    """All nodes reachable from `anchor` by walking `path` step by step."""
    frontier = {anchor}
    for path_step in path:
        frontier = set().union(*(neighbors_by_step(graph, n, path_step) for n in frontier))
        if not frontier:
            break
    return frontier
