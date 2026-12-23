"""Checks the seed selection algorithms against brute force on small graphs."""

import os
import sys

import networkx as nx
import numpy as np
import pytest
from cynetdiff.models import IncrementalSimulator
from cynetdiff.utils import networkx_to_ic_model, set_activation_weighted_cascade

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import community_im_main as cim


def deterministic_graph(seed: int) -> nx.DiGraph:
    """All edges always activate, so influence is exactly the reachable set."""
    graph = nx.gnp_random_graph(40, 0.03, seed=seed, directed=True)
    nx.set_edge_attributes(graph, 1.0, "activation_prob")
    graph.name = f"test{seed}"
    graph.weighting_scheme = "deterministic"
    return graph


def reach(graph: nx.DiGraph, seeds: list[int]) -> int:
    return len(set(seeds).union(*(nx.descendants(graph, s) for s in seeds)))


@pytest.mark.parametrize("seed", range(10))
def test_celf_matches_brute_force_greedy(seed: int) -> None:
    graph = deterministic_graph(seed)
    budget = 8
    result = cim.celf_runner(graph, budget, 1.0, 5)

    greedy: list[int] = []
    for k in range(1, budget + 1):
        greedy.append(max(graph, key=lambda v: reach(graph, greedy + [v])))
        gain = (
            reach(graph, result.seeds[:k]) - reach(graph, result.seeds[: k - 1])
            if k > 1
            else reach(graph, result.seeds[:1])
        )
        best = max(reach(graph, result.seeds[: k - 1] + [v]) for v in graph)
        # Ties may be broken differently, but each step must be a greedy step.
        assert reach(graph, result.seeds[:k]) == best
        assert gain >= 0


def test_celf_returns_all_nodes_of_small_community() -> None:
    graph = deterministic_graph(0)
    model, _ = networkx_to_ic_model(graph)
    assert sorted(
        v for _, v in cim.celf(IncrementalSimulator(model, 5), 10, [3, 4, 5], 1.0)
    ) == [3, 4, 5]


def test_community_greedy_matches_greedy_on_disconnected_communities() -> None:
    parts = [deterministic_graph(s) for s in range(3)]
    graph = nx.disjoint_union_all(parts)
    partition = {i: list(range(40 * i, 40 * (i + 1))) for i in range(3)}
    _, seeds = cim.get_nested_solutions(graph, partition, 8, 5, 1.0)
    for k in range(1, 9):
        best = max(reach(graph, seeds[: k - 1] + [v]) for v in graph)
        assert reach(graph, seeds[:k]) == best


def test_degree_picks_highest_degree_nodes() -> None:
    graph = nx.barabasi_albert_graph(100, 2, seed=1).to_directed()
    set_activation_weighted_cascade(graph)
    graph.name, graph.weighting_scheme = "ba", "weighted_cascade"
    degrees = [graph.out_degree(v) for v in cim.degree_runner(graph, 10).seeds]
    assert degrees == sorted((d for _, d in graph.out_degree()), reverse=True)[:10]


def test_diffusion_degree(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    # Community {0, 1, 2}, outside {3, 4, 5}.
    edges = [
        (0, 1, 0.9),
        (1, 5, 0.9),
        (0, 3, 0.5),
        (0, 4, 0.2),
        (3, 4, 0.4),
        (3, 2, 0.7),
    ]
    graph = nx.DiGraph()
    graph.add_nodes_from(range(6))
    graph.add_weighted_edges_from(edges, weight="activation_prob")
    graph.name, graph.weighting_scheme = "toy", "toy"
    rev = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    _, res = cim.get_graph_with_diffusion_degree_payoffs(
        graph, "RBConfigurationVertexPartition", 1.0, rev
    )
    # Node 3 directly; node 4 directly or via 3. Not 5 (first hop is internal)
    # and not 2 (back inside the community).
    expected = 1.0 + 0.5 + (1 - (1 - 0.2) * (1 - 0.5 * 0.4))
    assert res.nodes[0]["payoff"] == pytest.approx(expected)
    assert set(res.edges) == {(0, 1), (3, 4)}


def test_evaluate_influence() -> None:
    graph = nx.DiGraph()
    graph.add_edge(0, 1, activation_prob=0.5)
    model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(0))
    mean, std_error = cim.evaluate_influence(model, [0])
    assert mean == pytest.approx(1.5, abs=5 * 0.005)
    assert 0 < std_error < 0.02


def test_evaluate_influence_is_exact_for_large_influence() -> None:
    graph = nx.path_graph(20_000, create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 1.0, "activation_prob")
    model, _ = networkx_to_ic_model(graph)
    assert cim.evaluate_influence(model, [0], num_batches=2) == (20_000.0, 0.0)
