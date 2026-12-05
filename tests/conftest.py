from pathlib import Path

import networkx as nx
import pytest

from kgagent.graph.build import build_graph_from_file

FIXTURE = Path(__file__).parent / "fixtures" / "mini_bundle.json"


@pytest.fixture
def mini_graph() -> nx.MultiDiGraph:
    return build_graph_from_file(FIXTURE)
