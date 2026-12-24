"""Checks the comparison of random regular graphs to Erdős–Rényi graphs."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random_graph_experiments as rg


def test_two_hop_influence() -> None:
    # 0 reaches 3 directly, and through 1 and 2. The path 0 -> 3 -> 4 has two edges.
    probs = np.zeros((5, 5))
    probs[0, 1] = probs[0, 2] = probs[1, 3] = probs[2, 3] = 0.5
    probs[0, 3], probs[3, 4] = 0.2, 0.4
    expected = 1 + 0.5 + 0.5 + (1 - 0.8 * 0.75**2) + 0.2 * 0.4
    assert rg.two_hop_influence(probs)[0] == pytest.approx(expected)


@pytest.mark.parametrize("family", rg.FAMILIES)
@pytest.mark.parametrize("weighting", rg.WEIGHTINGS)
def test_make_graph(family: str, weighting: str) -> None:
    graph = rg.make_graph(family, weighting, 1)
    assert len(graph) == rg.NODES
    assert graph.number_of_edges() == rg.NODES * rg.DEGREE
    assert all(0 < p <= 1 for _, _, p in graph.edges.data("activation_prob"))


def test_run_graph() -> None:
    regular = rg.run_graph("regular", "weighted_cascade", 1)
    random = rg.run_graph("erdos_renyi", "weighted_cascade", 1)
    assert regular["expansion"] == pytest.approx(random["expansion"], abs=0.03)
    assert regular["misranking"] < 0.02 < random["misranking"]
