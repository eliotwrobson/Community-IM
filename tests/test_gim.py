import itertools as it
import os
import sys

import networkx as nx
import numpy as np
import pytest
from cynetdiff.models import ReverseReachableSets
from cynetdiff.utils import networkx_to_ic_model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gim_im import (
    AllocationStep,
    Responses,
    compute_lift_curve,
    compute_seed_probs,
    gim_degree_discount,
    gim_greedy,
    select_budget,
)
from gim_main import run_graph


def make_rr_sets(
    graph: nx.DiGraph, num_sets: int = 200_000, seed: int = 0
) -> ReverseReachableSets:
    model, _ = networkx_to_ic_model(graph, rng=seed)
    return ReverseReachableSets(model, num_sets)


def random_instance(seed: int) -> tuple[nx.DiGraph, Responses]:
    rng = np.random.default_rng(seed)
    graph = nx.gnm_random_graph(7, 9, seed=seed, directed=True)
    for _, _, data in graph.edges(data=True):
        data["activation_prob"] = rng.uniform(0.1, 1.0)
    return graph, Responses(
        a=rng.choice([0.0, 0.5, 1.0, 2.0], 7),
        b=rng.choice([0.0, 0.0, 0.2, 0.6, 1.0], 7),
        w=rng.choice([0.5, 1.0, 1.7], 7),
    )


def exact_influence(graph: nx.DiGraph, seed_probs: np.ndarray) -> float:
    """Sums over all possible sets of active edges."""
    edges = list(graph.edges(data="activation_prob"))
    total = 0.0
    for active in it.product([False, True], repeat=len(edges)):
        prob = np.prod([p if x else 1 - p for x, (_, _, p) in zip(active, edges)])
        live = nx.DiGraph()
        live.add_nodes_from(graph)
        live.add_edges_from((u, v) for x, (u, v, _) in zip(active, edges) if x)
        for node in graph:
            sources = list(nx.ancestors(live, node) | {node})
            total += float(prob) * (1.0 - float(np.prod(1.0 - seed_probs[sources])))
    return total


def best_influence(
    rr_sets: ReverseReachableSets, responses: Responses, budget: float
) -> float:
    """Some optimal allocation has at most one user with less than the maximum discount."""
    max_discounts = responses.max_discounts()
    nodes = range(len(max_discounts))
    best = 0.0
    for chosen in it.product([False, True], repeat=len(max_discounts)):
        discounts = np.where(chosen, max_discounts, 0.0)
        left = budget - discounts @ responses.w
        if left < 0.0:
            continue
        for node in nodes:
            x = discounts.copy()
            if not chosen[node]:
                x[node] = min(max_discounts[node], left / responses.w[node])
            probs = np.minimum(1.0, responses.a * x + responses.b)
            best = max(best, rr_sets.compute_influence(probs))
    return best


@pytest.mark.parametrize("seed", range(6))
def test_lift_matches_exact_influence(seed: int) -> None:
    graph, responses = random_instance(seed)
    steps = gim_greedy(make_rr_sets(graph), responses, 2.0)
    curve = compute_lift_curve(make_rr_sets(graph, seed=1), responses, steps)

    baseline = exact_influence(graph, responses.b)
    final = exact_influence(graph, compute_seed_probs(responses, steps))
    assert curve.baseline_influence == pytest.approx(baseline, abs=0.05)
    assert curve.lifts[-1] == pytest.approx(final - baseline, abs=0.05)


@pytest.mark.parametrize("seed", range(20))
def test_greedy_guarantee(seed: int) -> None:
    graph, responses = random_instance(seed)
    # The estimate is also the influence for some distribution of live edges, so the
    # guarantee holds for it without any sampling error.
    rr_sets = make_rr_sets(graph, 2_000)
    steps = gim_greedy(rr_sets, responses, 2.0)
    curve = compute_lift_curve(rr_sets, responses, steps)

    best_lift = best_influence(rr_sets, responses, 2.0) - curve.baseline_influence
    assert curve.lifts[-1] <= best_lift + 1e-9
    assert curve.lifts[-1] >= (1.0 - 1.0 / np.e) * best_lift - 1e-9

    # Rates are the slopes of the curve, and never increase.
    rates = np.array([step.rate for step in steps])
    np.testing.assert_allclose(
        np.diff(curve.lifts), rates * np.diff(curve.budgets), atol=1e-6
    )
    assert np.all(np.diff(rates) <= 1e-9)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("algorithm", ["greedy", "ignore-baseline", "degree"])
def test_allocations_are_feasible(seed: int, algorithm: str) -> None:
    graph, responses = random_instance(seed)
    max_cost = float(responses.max_discounts() @ responses.w)

    for budget in (0.7, 2.0, 100.0):
        if algorithm == "degree":
            steps = gim_degree_discount(graph, responses, budget)
        else:
            steps = gim_greedy(
                make_rr_sets(graph, 1_000),
                responses,
                budget,
                ignore_baseline=algorithm == "ignore-baseline",
            )

        nodes = [step.node for step in steps]
        discounts = np.array([step.discount for step in steps])
        assert len(set(nodes)) == len(nodes)
        assert np.all((discounts > 0.0) & (discounts <= 1.0))
        assert discounts @ responses.w[nodes] == pytest.approx(min(budget, max_cost))
        # No money is spent on users that don't respond, or are always seeds.
        assert np.all((responses.a[nodes] > 0.0) & (responses.b[nodes] < 1.0))


def test_baseline_adopters() -> None:
    """
    One user is always a seed and reaches several blocks, so users that reach the same
    blocks are useless. The original algorithm prefers them, since they reach one more node.
    """
    k, n = 3, 50
    graph = nx.DiGraph()
    graph.add_nodes_from(range(1 + 2 * k))
    for i in range(k):
        for size, sources in ((n, (0, 1 + i)), (n - 2, (1 + k + i,))):
            for _ in range(size):
                node = graph.number_of_nodes()
                for source in sources:
                    graph.add_edge(source, node, activation_prob=1.0)

    num_nodes = graph.number_of_nodes()
    b = np.zeros(num_nodes)
    b[0] = 1.0
    responses = Responses(a=np.ones(num_nodes), b=b, w=np.ones(num_nodes))
    rr_sets = make_rr_sets(graph)

    steps = gim_greedy(rr_sets, responses, k)
    assert {step.node for step in steps} == set(range(1 + k, 1 + 2 * k))
    curve = compute_lift_curve(make_rr_sets(graph, seed=1), responses, steps)
    assert curve.lifts[-1] == pytest.approx(k * (n - 1), rel=0.02)

    steps = gim_greedy(rr_sets, responses, k, ignore_baseline=True)
    assert {step.node for step in steps} == set(range(1, 1 + k))


def test_stopping_rule_maximizes_profit() -> None:
    graph, responses = random_instance(3)
    rr_sets = make_rr_sets(graph)
    steps = gim_greedy(rr_sets, responses, 100.0)
    curve = compute_lift_curve(rr_sets, responses, steps)
    grid = np.linspace(0.0, steps[-1].budget, 500)

    for cost in (0.01, 0.5, 1.0, 2.0, 100.0):
        budget = select_budget(steps, 1.0, cost)
        profit = curve.lift_at(budget) - cost * budget
        assert profit >= np.max(curve.lift_at(grid) - cost * grid) - 1e-6

    assert select_budget(steps, 1.0, 100.0) == 0.0


def test_stopping_rule_needs_rates() -> None:
    with pytest.raises(ValueError):
        select_budget([AllocationStep(0, 1.0, 1.0, 0.0, float("nan"))], 1.0, 1.0)


@pytest.mark.parametrize(
    "a, b, w", [(-1.0, 0.0, 1.0), (1.0, 1.1, 1.0), (1.0, 0.0, 0.0)]
)
def test_invalid_responses(a: float, b: float, w: float) -> None:
    with pytest.raises(ValueError):
        Responses(np.array([a]), np.array([b]), np.array([w]))


def test_responses_need_ordered_nodes() -> None:
    graph = nx.DiGraph()
    graph.add_nodes_from([1, 0], a=1.0, b=0.0, w=1.0)
    with pytest.raises(ValueError):
        Responses.from_graph(graph)


def test_run_graph() -> None:
    graph = nx.gnm_random_graph(60, 200, seed=0, directed=True)
    nx.set_edge_attributes(graph, 0.2, "activation_prob")
    graph.name = "test"
    curves, summary, profits = run_graph(
        graph,
        budget=3.0,
        num_draws=2,
        selection_sets=5_000,
        evaluation_sets=5_000,
        num_threads=1,
    )
    assert {row["draw"] for row in curves} == {0, 1}
    assert len(summary) == 3 * 3
    assert all(row["profit"] <= row["best profit"] + 1e-9 for row in profits)
