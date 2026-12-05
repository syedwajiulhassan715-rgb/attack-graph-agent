"""Graph tools exposed to the LLM agent.

The agent only ever sees the graph passed to `GraphTools` (the agent graph, with
held-out edges removed). All IDs the agent reads and writes are ATT&CK external
IDs (G0016, T1566.001, S0001, ...), never STIX IDs; `to_stix` / `to_external`
translate at the boundary. Errors are returned as `{"error": "..."}` dicts, never
raised, so the agent can read them and recover.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel

from kgagent.graph.build import NodeType, Relation

RELATIONS: list[str] = [r.value for r in Relation]
NODE_TYPES: list[str] = [t.value for t in NodeType]
DIRECTIONS: list[str] = ["out", "in"]
MAX_ALIASES = 5
MAX_ENTITY_IDS = 100

MatchKind = Literal["external_id", "name", "alias", "partial"]


class EntityMatch(BaseModel):
    id: str
    name: str
    type: str
    aliases: list[str]
    match: MatchKind


class FindEntityResult(BaseModel):
    query: str
    matches: list[EntityMatch]
    n_matches: int


class NodeRef(BaseModel):
    id: str
    name: str
    type: str


class NeighborsResult(BaseModel):
    relation: str
    direction: str
    triples: list[list[str]]  # [head, relation, tail], graph direction
    names: dict[str, str]  # other-side entity ID -> name
    n_triples: int
    truncated: bool
    unknown_ids: list[str]


class NodeInfo(BaseModel):
    id: str
    name: str
    type: str
    aliases: list[str]
    is_subtechnique: bool
    relation_counts: dict[str, int]


def _error(message: str) -> dict[str, Any]:
    return {"error": message}


def _norm(text: str) -> str:
    return text.strip().casefold()


class GraphTools:
    """Read-only tools over one graph, addressed by ATT&CK external ID."""

    def __init__(self, graph: nx.MultiDiGraph) -> None:
        self.graph = graph
        self._ext_by_stix: dict[str, str] = {}
        self._stix_by_ext: dict[str, str] = {}
        for stix_id, data in graph.nodes(data=True):
            # Nodes without an ATT&CK ID fall back to their STIX ID, so every node
            # stays addressable.
            ext = data.get("external_id") or stix_id
            self._ext_by_stix[stix_id] = ext
            self._stix_by_ext[_norm(ext)] = stix_id

    # ID mapping

    def to_external(self, stix_id: str) -> str:
        """ATT&CK external ID of a node (its STIX ID if it has none)."""
        return self._ext_by_stix[stix_id]

    def to_stix(self, external_id: str) -> str | None:
        """STIX ID for an external ID (case-insensitive), or None if unknown."""
        return self._stix_by_ext.get(_norm(external_id))

    def _ref(self, stix_id: str) -> NodeRef:
        data = self.graph.nodes[stix_id]
        return NodeRef(id=self.to_external(stix_id), name=data["name"], type=data["type"])

    # Tools

    def find_entity(
        self, query: str, entity_type: str | None = None, limit: int = 10
    ) -> dict[str, Any]:
        """Look up entities by external ID, name or alias; substring fallback."""
        if not isinstance(query, str) or not query.strip():
            return _error("query must be a non-empty string")
        if entity_type is not None and entity_type not in NODE_TYPES:
            return _error(f"unknown entity_type {entity_type!r}; valid types: {NODE_TYPES}")
        if not isinstance(limit, int) or limit < 1:
            return _error("limit must be a positive integer")

        q = _norm(query)
        exact: list[tuple[str, MatchKind]] = []
        partial: list[str] = []
        for stix_id, data in self.graph.nodes(data=True):
            if entity_type is not None and data["type"] != entity_type:
                continue
            names = [data["name"], *data.get("aliases", [])]
            if _norm(self.to_external(stix_id)) == q:
                exact.append((stix_id, "external_id"))
            elif _norm(data["name"]) == q:
                exact.append((stix_id, "name"))
            elif any(_norm(a) == q for a in data.get("aliases", [])):
                exact.append((stix_id, "alias"))
            elif any(q in _norm(n) for n in names):
                partial.append(stix_id)

        hits = exact if exact else [(s, "partial") for s in partial]
        hits.sort(key=lambda h: self.to_external(h[0]))
        matches = [
            EntityMatch(
                **self._ref(stix_id).model_dump(),
                aliases=list(self.graph.nodes[stix_id].get("aliases", []))[:MAX_ALIASES],
                match=kind,
            )
            for stix_id, kind in hits[:limit]
        ]
        return FindEntityResult(query=query, matches=matches, n_matches=len(hits)).model_dump()

    def get_neighbors(
        self,
        entity_ids: list[str] | str,
        relation: str,
        direction: str,
        target_type: str | None = None,
        limit: int = 300,
    ) -> dict[str, Any]:
        """Triples linking any of `entity_ids` to other entities by `relation` edges.

        "out" follows entity -relation-> X, "in" follows X -relation-> entity. Triples
        are always written head -relation-> tail in graph direction, so they can be
        cited as evidence unchanged.
        """
        if isinstance(entity_ids, str):
            entity_ids = [entity_ids]
        if not isinstance(entity_ids, list) or not all(isinstance(e, str) for e in entity_ids):
            return _error("entity_ids must be a list of ATT&CK ID strings")
        if not entity_ids:
            return _error("entity_ids must contain at least one ATT&CK ID")
        if len(entity_ids) > MAX_ENTITY_IDS:
            return _error(
                f"too many entity_ids ({len(entity_ids)}); pass at most {MAX_ENTITY_IDS} per call"
            )
        if relation not in RELATIONS:
            return _error(f"unknown relation {relation!r}; valid relations: {RELATIONS}")
        if direction not in DIRECTIONS:
            return _error(
                f"unknown direction {direction!r}; use 'out' (entity -relation-> X) "
                "or 'in' (X -relation-> entity)"
            )
        if target_type is not None and target_type not in NODE_TYPES:
            return _error(f"unknown target_type {target_type!r}; valid types: {NODE_TYPES}")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            return _error("limit must be a positive integer")

        sources: set[str] = set()
        unknown: set[str] = set()
        for entity_id in entity_ids:
            stix_id = self.to_stix(entity_id)
            if stix_id is None:
                unknown.add(entity_id.strip())
            else:
                sources.add(stix_id)
        if not sources:
            return _error(
                f"unknown entity_ids {sorted(unknown)}; use ATT&CK IDs such as G0016 or "
                "T1566 (find_entity resolves names to IDs)"
            )

        found: set[tuple[str, str]] = set()  # (head stix, tail stix), graph direction
        for stix_id in sources:
            if direction == "out":
                edges = self.graph.out_edges(stix_id, keys=True)
            else:
                edges = self.graph.in_edges(stix_id, keys=True)
            for head, tail, key in edges:
                other = tail if direction == "out" else head
                if key != relation:
                    continue
                if target_type is not None and self.graph.nodes[other]["type"] != target_type:
                    continue
                found.add((head, tail))

        triples = sorted((self.to_external(h), relation, self.to_external(t)) for h, t in found)
        kept = triples[:limit]
        other_idx = 2 if direction == "out" else 0
        names = {
            triple[other_idx]: self.graph.nodes[self.to_stix(triple[other_idx])]["name"]
            for triple in kept
        }
        return NeighborsResult(
            relation=relation,
            direction=direction,
            triples=[list(t) for t in kept],
            names=dict(sorted(names.items())),
            n_triples=len(triples),
            truncated=len(triples) > limit,
            unknown_ids=sorted(unknown),
        ).model_dump()

    def get_node(self, entity_id: str) -> dict[str, Any]:
        """Attributes of one entity plus its edge counts per relation and direction."""
        stix_id = self.to_stix(entity_id) if isinstance(entity_id, str) else None
        if stix_id is None:
            return _error(
                f"unknown entity_id {entity_id!r}; use an ATT&CK ID such as G0016 or "
                "T1566 (find_entity resolves names to IDs)"
            )
        counts: Counter[str] = Counter()
        for _, _, k in self.graph.out_edges(stix_id, keys=True):
            counts[f"{k}:out"] += 1
        for _, _, k in self.graph.in_edges(stix_id, keys=True):
            counts[f"{k}:in"] += 1
        data = self.graph.nodes[stix_id]
        return NodeInfo(
            **self._ref(stix_id).model_dump(),
            aliases=list(data.get("aliases", [])),
            is_subtechnique=bool(data.get("is_subtechnique", False)),
            relation_counts=dict(sorted(counts.items())),
        ).model_dump()

    # Dispatch

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run the tool `name` with keyword `arguments`; errors come back as dicts."""
        tools: dict[str, Callable[..., dict[str, Any]]] = {
            "find_entity": self.find_entity,
            "get_neighbors": self.get_neighbors,
            "get_node": self.get_node,
        }
        if name not in tools:
            return _error(f"unknown tool {name!r}; available tools: {sorted(tools)}")
        if not isinstance(arguments, dict):
            return _error("arguments must be a JSON object")
        try:
            return tools[name](**arguments)
        except TypeError as exc:
            return _error(f"bad arguments for {name}: {exc}")


_ID_HINT = "ATT&CK ID, e.g. G0016, T1566, T1566.001, S0002, M1017, TA0001, C0001"

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "find_entity",
            "description": (
                "Find ATT&CK entities by ATT&CK ID, name or alias (case-insensitive). "
                "Falls back to substring match on names and aliases. Returns ATT&CK IDs; "
                "one name can match several entity types."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Name, alias or ATT&CK ID."},
                    "entity_type": {
                        "type": "string",
                        "enum": NODE_TYPES,
                        "description": "Only return entities of this type.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Max matches to return (default 10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_neighbors",
            "description": (
                "Follow one relation from one or more entities. Pass all entities of the "
                "current hop at once. direction 'out' means entity -relation-> X; 'in' "
                "means X -relation-> entity. Edge directions: Group/Software/Campaign "
                "-uses-> Technique/Software, Mitigation -mitigates-> Technique, "
                "sub-technique -subtechnique-of-> Technique, Campaign -attributed-to-> "
                "Group, Technique -in-tactic-> Tactic. Returns [head, relation, tail] "
                "triples in edge direction, which you can cite directly as evidence "
                '(convert each to {"head", "relation", "tail"}), plus names of the '
                "newly reached entities. IDs are ATT&CK IDs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": MAX_ENTITY_IDS,
                        "description": "ATT&CK IDs of every entity in the current hop.",
                    },
                    "relation": {"type": "string", "enum": RELATIONS},
                    "direction": {"type": "string", "enum": DIRECTIONS},
                    "target_type": {
                        "type": "string",
                        "enum": NODE_TYPES,
                        "description": "Only follow edges to entities of this type.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Max triples to return (default 300).",
                    },
                },
                "required": ["entity_ids", "relation", "direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_node",
            "description": (
                "Get one entity by ATT&CK ID: name, type, aliases and edge counts per "
                "relation and direction (e.g. 'uses:out')."
            ),
            "parameters": {
                "type": "object",
                "properties": {"entity_id": {"type": "string", "description": _ID_HINT}},
                "required": ["entity_id"],
            },
        },
    },
]
