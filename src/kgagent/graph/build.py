"""Parse an ATT&CK Enterprise STIX bundle into a typed, directed multigraph.

Nodes are keyed by STIX ID and carry `type` (a NodeType value), `name`,
`external_id` (e.g. T1566, G0016) and `aliases`. Edges are keyed by their
relation (a Relation value), so each (head, relation, tail) triple appears at
most once even if the bundle repeats a relationship.
"""

from __future__ import annotations

import json
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field


class NodeType(StrEnum):
    GROUP = "Group"
    TECHNIQUE = "Technique"
    SOFTWARE = "Software"
    MITIGATION = "Mitigation"
    TACTIC = "Tactic"
    CAMPAIGN = "Campaign"


class Relation(StrEnum):
    USES = "uses"
    MITIGATES = "mitigates"
    SUBTECHNIQUE_OF = "subtechnique-of"
    ATTRIBUTED_TO = "attributed-to"
    IN_TACTIC = "in-tactic"


STIX_TO_NODE_TYPE: dict[str, NodeType] = {
    "intrusion-set": NodeType.GROUP,
    "attack-pattern": NodeType.TECHNIQUE,
    "malware": NodeType.SOFTWARE,
    "tool": NodeType.SOFTWARE,
    "course-of-action": NodeType.MITIGATION,
    "x-mitre-tactic": NodeType.TACTIC,
    "campaign": NodeType.CAMPAIGN,
}

# Relationship types taken from STIX `relationship` objects. Others in the
# bundle (e.g. `detects`, `revoked-by`) are counted and skipped.
STIX_RELATIONS: dict[str, Relation] = {
    "uses": Relation.USES,
    "mitigates": Relation.MITIGATES,
    "subtechnique-of": Relation.SUBTECHNIQUE_OF,
    "attributed-to": Relation.ATTRIBUTED_TO,
}

ATTACK_KILL_CHAIN = "mitre-attack"
ATTACK_SOURCE = "mitre-attack"


class NodeAttrs(BaseModel):
    """Attributes stored on every graph node."""

    type: NodeType
    name: str
    external_id: str | None = None
    aliases: list[str] = Field(default_factory=list)
    stix_type: str
    is_subtechnique: bool = False


class BuildStats(BaseModel):
    """What the builder kept and dropped, for inspection and tests."""

    inactive_objects: int = 0
    skipped_relation_types: dict[str, int] = Field(default_factory=dict)
    dangling_relationships: int = 0
    duplicate_relationships: int = 0
    unknown_tactic_phases: int = 0


def load_bundle(path: Path) -> list[dict[str, Any]]:
    """Load the `objects` list of a STIX bundle."""
    with path.open(encoding="utf-8") as f:
        bundle = json.load(f)
    return bundle["objects"]


def is_active(obj: dict[str, Any]) -> bool:
    """False for revoked or deprecated objects."""
    return not obj.get("revoked", False) and not obj.get("x_mitre_deprecated", False)


def _external_id(obj: dict[str, Any]) -> str | None:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == ATTACK_SOURCE and "external_id" in ref:
            return ref["external_id"]
    return None


def _aliases(obj: dict[str, Any]) -> list[str]:
    raw = obj.get("aliases", []) + obj.get("x_mitre_aliases", [])
    name = obj.get("name")
    seen: list[str] = []
    for alias in raw:
        if alias != name and alias not in seen:
            seen.append(alias)
    return seen


def _node_attrs(obj: dict[str, Any]) -> NodeAttrs:
    return NodeAttrs(
        type=STIX_TO_NODE_TYPE[obj["type"]],
        name=obj["name"],
        external_id=_external_id(obj),
        aliases=_aliases(obj),
        stix_type=obj["type"],
        is_subtechnique=bool(obj.get("x_mitre_is_subtechnique", False)),
    )


def build_graph(objects: list[dict[str, Any]]) -> nx.MultiDiGraph:
    """Build the typed multigraph. Build statistics go in `graph.graph["stats"]`."""
    stats = BuildStats()
    skipped: Counter[str] = Counter()
    graph = nx.MultiDiGraph()

    active = []
    for obj in objects:
        if is_active(obj):
            active.append(obj)
        elif obj["type"] in STIX_TO_NODE_TYPE or obj["type"] == "relationship":
            stats.inactive_objects += 1

    # Nodes first, so relationships can be checked against them.
    for obj in active:
        if obj["type"] in STIX_TO_NODE_TYPE:
            graph.add_node(obj["id"], **_node_attrs(obj).model_dump(mode="json"))

    for obj in active:
        if obj["type"] != "relationship":
            continue
        rel_type = obj["relationship_type"]
        if rel_type not in STIX_RELATIONS:
            skipped[rel_type] += 1
            continue
        head, tail = obj["source_ref"], obj["target_ref"]
        if head not in graph or tail not in graph:
            stats.dangling_relationships += 1
            continue
        relation = STIX_RELATIONS[rel_type]
        if graph.has_edge(head, tail, key=relation.value):
            stats.duplicate_relationships += 1
            continue
        graph.add_edge(head, tail, key=relation.value, relation=relation.value, stix_id=obj["id"])

    # Technique -> Tactic edges from kill_chain_phases.
    tactic_by_shortname = {
        obj["x_mitre_shortname"]: obj["id"]
        for obj in active
        if obj["type"] == "x-mitre-tactic" and obj["id"] in graph
    }
    for obj in active:
        if obj["type"] != "attack-pattern":
            continue
        for phase in obj.get("kill_chain_phases", []):
            if phase.get("kill_chain_name") != ATTACK_KILL_CHAIN:
                continue
            tactic_id = tactic_by_shortname.get(phase["phase_name"])
            if tactic_id is None:
                stats.unknown_tactic_phases += 1
                continue
            key = Relation.IN_TACTIC.value
            if not graph.has_edge(obj["id"], tactic_id, key=key):
                graph.add_edge(obj["id"], tactic_id, key=key, relation=key, stix_id=None)

    stats.skipped_relation_types = dict(sorted(skipped.items()))
    graph.graph["stats"] = stats.model_dump()
    return graph


def build_graph_from_file(path: Path) -> nx.MultiDiGraph:
    return build_graph(load_bundle(path))


def edge_type_counts(graph: nx.MultiDiGraph) -> Counter[tuple[str, str, str]]:
    """Count edges by (head type, relation, tail type)."""
    counts: Counter[tuple[str, str, str]] = Counter()
    for head, tail, relation in graph.edges(keys=True):
        counts[(graph.nodes[head]["type"], relation, graph.nodes[tail]["type"])] += 1
    return counts


def node_type_counts(graph: nx.MultiDiGraph) -> Counter[str]:
    return Counter(data["type"] for _, data in graph.nodes(data=True))
