import os
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import community_im_main as cim
import large_graph_experiments as lg
from adaptive_experiments import Correction, activation_frequencies, select_seeds

COMMUNITY = np.arange(200, dtype=np.int32) % 5


@pytest.fixture
def graph() -> lg.ArrayGraph:
    return lg.make_graph(np.array(nx.barabasi_albert_graph(200, 3, seed=1).edges()))


def test_path_sums(graph: lg.ArrayGraph) -> None:
    weights = np.random.default_rng(1).random(200)
    probs = np.zeros((200, 200))
    probs[graph.sources, graph.neighbors] = graph.out_probs
    expected = np.zeros(200)
    for v in range(200):
        outside = COMMUNITY != COMMUNITY[v]
        first = probs[v] * outside
        expected[v] = first @ weights + first @ probs @ (weights * outside)
    result = Correction(graph, COMMUNITY).get_path_sums(weights)
    assert result == pytest.approx(expected)


def test_payoffs(graph: lg.ArrayGraph) -> None:
    correction = Correction(graph, COMMUNITY)
    zeros, ones = np.zeros(200), np.ones(200)
    initial = correction.get_payoffs(zeros, zeros)
    assert initial == pytest.approx(1.0 + correction.diffusion_degrees)
    # Nothing is left to gain outside of the communities, or at all.
    assert correction.get_payoffs(ones, zeros) == pytest.approx(ones)
    assert correction.get_payoffs(ones, ones) == pytest.approx(zeros)


def test_activation_frequencies(graph: lg.ArrayGraph) -> None:
    model = lg.make_model(graph.starts, graph.neighbors, graph.out_probs, 1)
    result = activation_frequencies(model, [3, 7], 2000, 200)
    assert result[[3, 7]].tolist() == [1.0, 1.0]
    influence, _ = cim.evaluate_influence(model, [3, 7])
    assert result.sum() == pytest.approx(influence, rel=0.05)


def test_static(graph: lg.ArrayGraph) -> None:
    """Without updates, this is Community-IM++."""
    seeds, gains = select_seeds(graph, COMMUNITY, 10, 5000, 1, "static")
    expected_gains: list[float] = []
    lg.community_im(
        graph,
        COMMUNITY,
        10,
        5000,
        1,
        use_diffusion_degree=True,
        gains=expected_gains,
    )
    assert len(set(seeds)) == 10
    assert sum(gains) == pytest.approx(sum(expected_gains), rel=0.02)


@pytest.mark.parametrize("variant", ["local", "full", "cddonly"])
def test_updates(graph: lg.ArrayGraph, variant: str) -> None:
    """Large seed sets are not overestimated as much."""
    model = lg.make_model(graph.starts, graph.neighbors, graph.out_probs, 2)
    errors = []
    for name in ("static", variant):
        seeds, gains = select_seeds(graph, COMMUNITY, 60, 500, 1, name)
        assert len(set(seeds)) == 60
        errors.append(sum(gains) / cim.evaluate_influence(model, seeds)[0] - 1.0)
    assert errors[0] > 0.1
    assert abs(errors[1]) < errors[0]


def test_invalid_variant(graph: lg.ArrayGraph) -> None:
    with pytest.raises(ValueError):
        select_seeds(graph, COMMUNITY, 5, 100, 1, "unknown")
