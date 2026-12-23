import itertools as it
import os
import sys

import networkx as nx
import numpy as np
import pytest
from cynetdiff.models import IncrementalSimulator
from cynetdiff.utils import networkx_to_ic_model, set_activation_weighted_cascade

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from native import imm


def exact_influence(graph: nx.DiGraph, seeds: tuple[int, ...]) -> float:
    """Sums over all possible sets of active edges."""
    edges = list(graph.edges(data="activation_prob"))
    total = 0.0
    for active in it.product([False, True], repeat=len(edges)):
        prob = float(
            np.prod([p if a else 1 - p for a, (_, _, p) in zip(active, edges)])
        )
        live = nx.DiGraph()
        live.add_nodes_from(graph)
        live.add_edges_from((u, v) for a, (u, v, _) in zip(active, edges) if a)
        reached = set(seeds).union(*(nx.descendants(live, s) for s in seeds))
        total += prob * len(reached)
    return total


@pytest.mark.parametrize("seed", range(8))
def test_matches_exact_greedy(seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Directed, so using edges in the wrong direction gives bad seeds.
    graph = nx.gnm_random_graph(9, 10, seed=seed, directed=True)
    for _, _, data in graph.edges(data=True):
        data["activation_prob"] = rng.uniform(0.1, 0.9)

    # IMM is an approximation of the greedy algorithm, which isn't always optimal.
    greedy: tuple[int, ...] = ()
    for _ in range(2):
        candidates = [(*greedy, v) for v in graph if v not in greedy]
        greedy = max(candidates, key=lambda seeds: exact_influence(graph, seeds))

    seeds = tuple(imm(graph, 2, 0.05, random_seed=seed))
    # Nodes can be almost tied, so compare the influence instead of the seeds.
    assert exact_influence(graph, seeds) >= 0.98 * exact_influence(graph, greedy)


def test_deterministic_components() -> None:
    # The best seeds are the roots of the largest trees, in order of size.
    graph = nx.DiGraph()
    sizes = {"a": 40, "b": 30, "c": 20, "d": 5}
    for root, size in sizes.items():
        nx.add_star(graph, [root, *(f"{root}{i}" for i in range(size))])
    nx.set_edge_attributes(graph, 1.0, "activation_prob")
    assert imm(graph, 3, 0.1, random_seed=1) == ["a", "b", "c"]


def test_matches_greedy_influence() -> None:
    import community_im_main as cim

    graph = nx.barabasi_albert_graph(500, 3, seed=1).to_directed()
    set_activation_weighted_cascade(graph)
    model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(1))
    celf_seeds = [
        v for _, v in cim.celf(IncrementalSimulator(model, 2000), 10, list(graph), 1.0)
    ]
    imm_seeds = imm(graph, 10, 0.1, random_seed=1)
    assert len(set(imm_seeds)) == 10

    celf_influence, imm_influence = (
        model.compute_marginal_gains(seeds, [], num_trials=20_000)[0]
        for seeds in (celf_seeds, imm_seeds)
    )
    assert imm_influence == pytest.approx(celf_influence, rel=0.02)


def test_random_seed() -> None:
    graph = nx.gnp_random_graph(200, 0.03, seed=1).to_directed()
    set_activation_weighted_cascade(graph)
    runs = [imm(graph, 10, 0.5, random_seed=s) for s in (1, 1, 2)]
    assert runs[0] == runs[1] != runs[2]


@pytest.mark.parametrize(("budget", "epsilon"), [(0, 0.1), (4, 0.1), (1, 0.0)])
def test_invalid_arguments(budget: int, epsilon: float) -> None:
    graph = nx.path_graph(3, create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 0.5, "activation_prob")
    with pytest.raises(ValueError):
        imm(graph, budget, epsilon, random_seed=1)
