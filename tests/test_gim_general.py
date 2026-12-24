import itertools as it
import os
import sys

import networkx as nx
import numpy as np
import pytest
from cynetdiff.models import ReverseReachableSets
from cynetdiff.utils import networkx_to_ic_model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gim_general import (
    ResponseCurves,
    classical_im,
    continuous_greedy,
    coordinate_descent,
    full_discounts_greedy,
    general_greedy,
    unified_discount,
    uniform_discount,
)
from gim_im import Responses, compute_seed_probs, gim_greedy

NUM_USERS = 4
NUM_INTERVALS = 4


def random_instance(
    seed: int, concave: bool
) -> tuple[ReverseReachableSets, ResponseCurves]:
    rng = np.random.default_rng(seed)
    graph = nx.gnm_random_graph(NUM_USERS, 6, seed=seed, directed=True)
    # Different numbers of followers, so that users are not equally valuable
    for user, count in enumerate(rng.integers(0, 6, NUM_USERS)):
        for _ in range(count):
            graph.add_edge(user, graph.number_of_nodes())
    for _, _, data in graph.edges(data=True):
        data["activation_prob"] = rng.uniform(0.1, 1.0)

    n = graph.number_of_nodes()
    values = np.zeros((n, NUM_INTERVALS + 1))
    for user in range(NUM_USERS):
        increases = rng.random(NUM_INTERVALS) ** rng.choice([0.3, 1.0, 4.0])
        if concave:
            increases = np.sort(increases)[::-1]
        b = rng.choice([0.0, 0.2, 0.5])
        shape = np.concatenate([[0.0], np.cumsum(increases) / increases.sum()])
        values[user] = np.minimum(1.0, b + (rng.uniform(b, 1.0) - b) * shape)

    model, _ = networkx_to_ic_model(graph, rng=seed)
    # The guarantee holds for the estimate without any sampling error.
    return ReverseReachableSets(model, 1_000), ResponseCurves(
        values, rng.choice([0.5, 1.0, 1.7], n)
    )


def best_influence(
    rr_sets: ReverseReachableSets, curves: ResponseCurves, budget: float
) -> float:
    """Some optimal allocation has at most one discount between two given ones."""
    n = len(curves.w)
    best = 0.0
    for chosen in it.product(range(NUM_INTERVALS + 1), repeat=NUM_USERS):
        x = np.zeros(n)
        x[:NUM_USERS] = np.array(chosen) / NUM_INTERVALS
        left = budget - float(x @ curves.w)
        if left < -1e-12:
            continue
        best = max(best, rr_sets.compute_influence(curves.seed_probs(x)))
        for user in range(NUM_USERS):
            if chosen[user] < NUM_INTERVALS and left < curves.w[user] / NUM_INTERVALS:
                y = x.copy()
                y[user] += max(left, 0.0) / curves.w[user]
                best = max(best, rr_sets.compute_influence(curves.seed_probs(y)))
    return best


@pytest.mark.parametrize("budget", [0.6, 1.8])
@pytest.mark.parametrize("concave", [True, False])
@pytest.mark.parametrize("seed", range(8))
def test_general_greedy_guarantee(seed: int, concave: bool, budget: float) -> None:
    rr_sets, curves = random_instance(seed, concave)
    result = general_greedy(rr_sets, curves, budget)
    baseline = rr_sets.compute_influence(curves.values[:, 0])
    lift = rr_sets.compute_influence(curves.seed_probs(result.discounts)) - baseline
    best_lift = best_influence(rr_sets, curves, budget) - baseline

    assert result.discounts @ curves.w <= budget + 1e-6
    assert lift <= best_lift + 1e-9
    factor = 1.0 - 1.0 / np.e
    # The guarantee for a single budget assumes that every user is affordable.
    if concave:
        assert lift >= factor * best_lift - 1e-9
    elif budget >= curves.w.max():
        assert lift >= factor / 2.0 * best_lift - 1e-9
    assert np.all(np.diff(result.path_rates) <= 1e-9)

    # At the end of each step, the guarantee does not lose the factor of two.
    for path_budget in result.path_budgets:
        partial = general_greedy(rr_sets, curves, path_budget)
        partial_lift = (
            rr_sets.compute_influence(curves.seed_probs(partial.discounts)) - baseline
        )
        optimum = best_influence(rr_sets, curves, path_budget) - baseline
        assert partial_lift >= factor * optimum - 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_matches_affine_greedy(seed: int) -> None:
    rr_sets, curves = random_instance(seed, True)
    linear = curves.endpoints_only()
    responses = Responses(
        linear.values[:, 1] - linear.values[:, 0], linear.values[:, 0], linear.w
    )
    expected = compute_seed_probs(responses, gim_greedy(rr_sets, responses, 2.0))
    result = general_greedy(rr_sets, linear, 2.0).discounts
    assert rr_sets.compute_influence(linear.seed_probs(result)) == pytest.approx(
        rr_sets.compute_influence(expected)
    )


@pytest.mark.parametrize("concave", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_baselines(seed: int, concave: bool) -> None:
    budget = 1.8
    rr_sets, curves = random_instance(seed, concave)

    def influence(x: np.ndarray) -> float:
        assert np.all((x >= 0.0) & (x <= 1.0))
        assert x @ curves.w <= budget + 1e-6
        return rr_sets.compute_influence(curves.seed_probs(x))

    best = best_influence(rr_sets, curves, budget) + 1e-9
    unified = unified_discount(rr_sets, curves, budget)
    descent = coordinate_descent(rr_sets, curves, unified)
    assert influence(unified) - 1e-9 <= influence(descent) <= best

    for x in (
        full_discounts_greedy(rr_sets, curves, budget),
        classical_im(rr_sets, curves, budget),
        uniform_discount(curves, budget),
        continuous_greedy(rr_sets, curves, budget),
    ):
        assert influence(x) <= best

    if concave:
        baseline = influence(np.zeros(len(curves.w)))
        lift = influence(continuous_greedy(rr_sets, curves, budget)) - baseline
        assert lift >= 0.6 * (best - baseline)


def test_invalid_curves() -> None:
    for values in ([[0.5, 0.4]], [[0.0, 1.1]], [[0.0]]):
        with pytest.raises(ValueError):
            ResponseCurves(np.array(values), np.ones(1))
