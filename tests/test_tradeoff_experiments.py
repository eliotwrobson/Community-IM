import os
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import large_graph_experiments as lg
from tradeoff_experiments import run, shuffle_communities


@pytest.fixture
def graph() -> lg.ArrayGraph:
    return lg.make_graph(np.array(nx.barabasi_albert_graph(200, 3, seed=1).edges()))


def test_shuffle_communities() -> None:
    community = np.repeat(np.arange(4, dtype=np.int32), [10, 20, 30, 40])
    assert (shuffle_communities(community, 0.0, 1) == community).all()
    result = shuffle_communities(community, 0.4, 1)
    assert np.bincount(result).tolist() == [10, 20, 30, 40]
    assert 0 < (result != community).sum() <= 40


def test_single_community(graph: lg.ArrayGraph) -> None:
    """Both algorithms are the same as CELF, and know their influence."""
    result = run(graph, np.zeros(200, dtype=np.int32), [2, 10], 2000, 1)
    assert result["expansion"] == 0.0
    assert result["community-im"] == result["community-im++"]
    data = result["community-im"]
    for k in ("2", "10"):
        assert data["estimate"][k] == pytest.approx(data["influence"][k], rel=0.05)


def test_estimates(graph: lg.ArrayGraph) -> None:
    """Without the bonus, influence on other communities is missing."""
    community = np.arange(200, dtype=np.int32) % 5
    result = run(graph, community, [10, 50], 1000, 1)
    data = result["community-im"]
    for k in ("10", "50"):
        assert data["estimate"][k] < data["influence"][k]
        assert result["community-im++"]["estimate"][k] > data["estimate"][k]
