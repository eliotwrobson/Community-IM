"""Checks that the array-based code does the same as the networkx-based code."""

import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from cynetdiff.models import IncrementalSimulator
from cynetdiff.utils import networkx_to_ic_model, set_activation_weighted_cascade

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import community_im_main as cim
import experiment_cache
import large_graph_experiments as lg
from native import diffusion_degrees_csr, imm, imm_csr


@pytest.fixture(params=range(3))
def graphs(request: pytest.FixtureRequest) -> tuple[nx.DiGraph, lg.ArrayGraph]:
    undirected = nx.barabasi_albert_graph(150, 3, seed=request.param)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(150))
    graph.add_edges_from(sorted(undirected.to_directed().edges()))
    set_activation_weighted_cascade(graph)
    graph.name, graph.weighting_scheme = "test", "weighted_cascade"
    # Add repeated and reversed edges, and self-loops, which should be ignored.
    edges = [*undirected.edges(), *[(v, u) for u, v in undirected.edges()], (3, 3)]
    return graph, lg.make_graph(np.array(edges))


@pytest.fixture
def community() -> np.ndarray:
    return np.random.default_rng(1).integers(0, 4, 150).astype(np.int32)


def test_graph(graphs: tuple[nx.DiGraph, lg.ArrayGraph]) -> None:
    graph, arrays = graphs
    edges = zip(arrays.sources.tolist(), arrays.neighbors.tolist(), strict=True)
    out_edges = {e: p for e, p in zip(edges, arrays.out_probs, strict=True)}
    expected = {(u, v): p for u, v, p in graph.edges(data="activation_prob")}
    assert out_edges == pytest.approx(expected)
    in_edges = zip(arrays.neighbors.tolist(), arrays.sources.tolist(), strict=True)
    assert dict(zip(in_edges, arrays.in_probs)) == pytest.approx(expected)


def test_diffusion_degrees(
    graphs: tuple[nx.DiGraph, lg.ArrayGraph], community: np.ndarray
) -> None:
    graph, arrays = graphs
    weighted = cim.add_diffusion_degree_payoffs(graph, dict(enumerate(community)))
    expected = [weighted.nodes[v]["payoff"] - 1.0 for v in range(150)]
    result = diffusion_degrees_csr(
        arrays.starts, arrays.neighbors, arrays.out_probs, community
    )
    assert result == pytest.approx(expected)


def test_degree_discount(graphs: tuple[nx.DiGraph, lg.ArrayGraph]) -> None:
    graph, arrays = graphs
    model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(1))
    # Ties may be broken differently, so compare influence.
    expected, result = (
        model.compute_marginal_gains(seeds, [], num_trials=20_000)[0]
        for seeds in (
            cim.degree_discount_runner(graph, 10).seeds,
            lg.degree_discount(arrays, 10),
        )
    )
    assert result == pytest.approx(expected, rel=0.03)


def test_imm(graphs: tuple[nx.DiGraph, lg.ArrayGraph]) -> None:
    graph, arrays = graphs
    result = imm_csr(
        arrays.starts, arrays.neighbors, arrays.in_probs, 10, 0.2, random_seed=1
    )
    assert result == imm(graph, 10, 0.2, random_seed=1)


@pytest.mark.parametrize("use_diffusion_degree", [False, True])
def test_community_im(
    graphs: tuple[nx.DiGraph, lg.ArrayGraph],
    community: np.ndarray,
    use_diffusion_degree: bool,
) -> None:
    graph, arrays = graphs
    weighted = cim.add_diffusion_degree_payoffs(graph, dict(enumerate(community)))
    if not use_diffusion_degree:
        nx.set_node_attributes(weighted, 1.0, "payoff")
    parts = {i: list(map(int, np.flatnonzero(community == i))) for i in range(4)}
    _, expected = cim.get_nested_solutions(weighted, parts, 10, 500, 1.0, random_seed=1)

    _, _, seeds = lg.community_im(
        arrays, community, 10, 500, 1, use_diffusion_degree=use_diffusion_degree
    )
    # The random numbers are the same, so this is exact.
    assert seeds == expected


@pytest.mark.parametrize("use_diffusion_degree", [False, True])
def test_community_im_threads(
    graphs: tuple[nx.DiGraph, lg.ArrayGraph],
    community: np.ndarray,
    use_diffusion_degree: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cim, "MIN_NODES_FOR_THREADS", 1)
    _, arrays = graphs
    expected, seeds = (
        lg.community_im(
            arrays,
            community,
            10,
            500,
            1,
            use_diffusion_degree=use_diffusion_degree,
            num_threads=num_threads,
        )[2]
        for num_threads in (1, 4)
    )
    assert seeds == expected


def test_cached_partition(
    graphs: tuple[nx.DiGraph, lg.ArrayGraph],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(experiment_cache, "CACHE_FOLDER", str(tmp_path))
    _, arrays = graphs
    weights = np.ones(len(arrays.neighbors))
    for args in ((1,), (2,), (1, 4.0), (1, 1.0, weights)):
        expected, quality = lg.get_partition(arrays, *args)
        for _ in range(2):
            result, cached_quality, _ = lg.get_cached_partition(arrays, *args)
            assert result.tolist() == expected.tolist()
            assert cached_quality == quality
    # The default weights are the activation probabilities, and are in the first entry.
    lg.get_cached_partition(arrays, 1, weights=arrays.out_probs)
    assert len(list(tmp_path.glob("*/*.pickle"))) == 4


def test_celf(graphs: tuple[nx.DiGraph, lg.ArrayGraph]) -> None:
    graph, arrays = graphs
    model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(1))
    expected = cim.celf(IncrementalSimulator(model, 500), 10, list(graph), 1.0)
    _, seeds = lg.celf(arrays, 10, 500, 1)
    # The random numbers are the same, so this is exact.
    assert seeds == [node for _, node in expected]


def test_get_budgets() -> None:
    assert lg.get_budgets(1000, [5, 20], [0.0001, 0.005, 0.05]) == [1, 5, 20, 50]
