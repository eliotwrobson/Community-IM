import itertools as it
import os
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import large_graph_experiments as lg
import network_statistics as ns


def random_partition(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 4, n).astype(np.int32)


@pytest.mark.parametrize("seed", range(5))
def test_expansion_bound(seed: int) -> None:
    graph = nx.barabasi_albert_graph(200, 3, seed=seed)
    arrays = lg.make_graph(np.array(graph.edges))
    community = random_partition(200, seed)
    laplacian = nx.normalized_laplacian_matrix(graph, nodelist=range(200)).toarray()
    gap = ns.spectral_gap(arrays)
    assert gap == pytest.approx(np.linalg.eigvalsh(laplacian)[1], abs=1e-3)

    volumes = np.bincount(community, weights=arrays.degrees)
    shares = volumes / volumes.sum()
    # Average conductance, weighted by volume
    parts = [np.flatnonzero(community == i) for i in range(4)]
    cuts = [nx.cut_size(graph, part) for part in parts]
    expansion = ns.expansion(arrays, community)
    assert expansion == pytest.approx(sum(cuts) / volumes.sum())
    # The bound from the paper
    assert expansion >= gap * (1 - (shares**2).sum()) - 1e-6


def test_two_hop_influence() -> None:
    graph = nx.gnm_random_graph(8, 11, seed=2)
    arrays = lg.make_graph(np.array(graph.edges))
    assert len(arrays.starts) == 9
    community = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)

    for partition in (None, community):
        expected = []
        for v in range(8):
            total = 1.0
            for u in set(range(8)) - {v}:
                not_reached = 1.0
                for path in it.chain([(v, u)], ((v, w, u) for w in graph)):
                    steps = list(it.pairwise(path))
                    if all(graph.has_edge(*s) for s in steps) and (
                        partition is None or len(set(partition[list(path)])) == 1
                    ):
                        prob = np.prod([1 / graph.degree(b) for _, b in steps])
                        not_reached *= 1 - prob
                total += 1 - not_reached
            expected.append(total)
        assert ns.two_hop_influence(arrays, partition) == pytest.approx(expected)


def test_misranking() -> None:
    influence = np.array([10.0, 8.0, 6.0, 1.0])
    # Losing the same share everywhere doesn't change the ranking.
    assert ns.misranking(influence, 0.1 * influence, 2) == 0.0
    assert ns.misranking(influence, np.array([1, 5, 4, 0]), 2) == pytest.approx(4 / 18)
