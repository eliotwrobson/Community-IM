import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gim_extensions import (
    NUM_SEGMENTS,
    REGIMES,
    CascadeLog,
    adopting_communities,
    estimate_responses,
    find_communities,
    regime_parameters,
)


def test_estimate_responses() -> None:
    rng = np.random.default_rng(0)
    a = np.array([0.3, 0.5, 0.7, 0.9, 1.0])
    # The last two responses are capped
    b = np.array([0.0, 0.1, 0.2, 0.2, 0.15])
    segments = np.arange(NUM_SEGMENTS)
    estimate = estimate_responses(segments, a, b, np.ones(5), 1_000_000, rng)
    assert np.allclose(estimate.a, a, atol=0.02)
    assert np.allclose(estimate.b, b, atol=0.02)


def test_cascade_log() -> None:
    graph = nx.gnp_random_graph(300, 0.02, seed=1, directed=True)
    probs = np.random.default_rng(1).uniform(0.05, 0.5, graph.number_of_edges())
    for (_, _, data), prob in zip(graph.edges(data=True), probs, strict=True):
        data["activation_prob"] = prob
    log = CascadeLog(graph)
    log.simulate(3000, np.random.default_rng(2))
    # Every edge is tried at most once in each cascade.
    assert log.attempts.max() <= 3000
    tried = log.attempts > 100
    z = (log.successes - log.attempts * probs)[tried] / np.sqrt(
        log.attempts * probs * (1.0 - probs)
    )[tried]
    assert tried.mean() > 0.5
    assert abs(z.mean()) < 0.15 and 0.85 < z.std() < 1.15


def test_communities() -> None:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(300))
    graph.add_edges_from(
        nx.planted_partition_graph(20, 15, 0.8, 0.005, seed=1).to_directed().edges
    )
    communities = find_communities(graph, 1)
    n = graph.number_of_nodes()
    assert sorted(np.concatenate(communities)) == list(range(n))

    for seed in range(5):
        rng = np.random.default_rng(seed)
        chosen = adopting_communities(communities, n, rng)
        assert 0.3 * n < chosen.sum() <= n / 2
        for community in communities:
            assert len(set(chosen[community])) == 1

    for regime in REGIMES:
        responses = regime_parameters(
            graph, regime, communities, np.random.default_rng(0)
        )
        if regime.startswith("communities"):
            for community in communities:
                assert len(set(responses.b[community])) == 1
        # The costs increase with the degree
        by_degree = {degree: responses.w[node] for node, degree in graph.out_degree()}
        costs = [by_degree[degree] for degree in sorted(by_degree)]
        assert ("cost by degree" in regime) == bool(np.all(np.diff(costs) > 0.0))
