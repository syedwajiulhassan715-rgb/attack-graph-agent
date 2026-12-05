"""Print what is in the STIX bundle and in the graph built from it.

Shows the raw relationship types in the file (so nothing is hard-coded blind),
node and edge counts by type, what the builder dropped, and a few sanity checks.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import networkx as nx

from kgagent.graph.build import (
    NodeType,
    Relation,
    build_graph,
    edge_type_counts,
    is_active,
    load_bundle,
    node_type_counts,
)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "data" / "enterprise-attack.json"
VERSION_PATH = ROOT / "data" / "VERSION"


def section(title: str) -> None:
    print(f"\n== {title} ==")


def main() -> None:
    if not BUNDLE_PATH.exists():
        raise SystemExit("data/enterprise-attack.json missing. Run `make data` first.")
    if VERSION_PATH.exists():
        version = json.loads(VERSION_PATH.read_text(encoding="utf-8"))
        print(f"ATT&CK {version['attack_release']}  sha256 {version['sha256'][:16]}...")

    objects = load_bundle(BUNDLE_PATH)

    section("STIX object types (all / active)")
    all_types = Counter(o["type"] for o in objects)
    active_types = Counter(o["type"] for o in objects if is_active(o))
    for stix_type, n in all_types.most_common():
        print(f"  {stix_type:30s} {n:6d} / {active_types[stix_type]:6d}")

    section("Raw relationship types in file (active relationships)")
    rel_counts = Counter(
        (o["source_ref"].split("--")[0], o["relationship_type"], o["target_ref"].split("--")[0])
        for o in objects
        if o["type"] == "relationship" and is_active(o)
    )
    for (src, rel, dst), n in rel_counts.most_common():
        print(f"  {n:6d}  {src} -[{rel}]-> {dst}")

    graph = build_graph(objects)

    section("Graph nodes by type")
    nodes = node_type_counts(graph)
    for node_type in NodeType:
        print(f"  {node_type.value:12s} {nodes[node_type.value]:6d}")
    print(f"  {'TOTAL':12s} {graph.number_of_nodes():6d}")

    section("Graph edges by (head type, relation, tail type)")
    for (h, r, t), n in sorted(edge_type_counts(graph).items(), key=lambda x: -x[1]):
        print(f"  {n:6d}  {h} -[{r}]-> {t}")
    print(f"  {graph.number_of_edges():6d}  TOTAL")

    section("Dropped by builder")
    for key, value in graph.graph["stats"].items():
        print(f"  {key}: {value}")

    section("Sanity checks")
    isolated = [n for n in graph if graph.degree(n) == 0]
    by_type = Counter(graph.nodes[n]["type"] for n in isolated)
    print(f"  isolated nodes: {len(isolated)} {dict(by_type)}")
    missing_ext = sum(1 for _, d in graph.nodes(data=True) if not d["external_id"])
    print(f"  nodes without ATT&CK external ID: {missing_ext}")
    undirected = nx.Graph(graph)
    components = sorted((len(c) for c in nx.connected_components(undirected)), reverse=True)
    print(f"  weakly connected components: {len(components)} (largest {components[0]})")

    section("Most-used techniques (in-degree on `uses`)")
    uses_in = Counter(t for _, t, k in graph.edges(keys=True) if k == Relation.USES.value)
    for node_id, n in uses_in.most_common(5):
        d = graph.nodes[node_id]
        print(f"  {n:4d}  {d['external_id']:10s} {d['name']}")

    section("Example group")
    group = next(
        n for n, d in graph.nodes(data=True) if d["type"] == "Group" and d["external_id"] == "G0016"
    )
    d = graph.nodes[group]
    out = Counter(graph.nodes[t]["type"] for _, t, k in graph.out_edges(group, keys=True))
    print(f"  {d['external_id']} {d['name']} aliases={d['aliases'][:4]} out-edges={dict(out)}")


if __name__ == "__main__":
    main()
