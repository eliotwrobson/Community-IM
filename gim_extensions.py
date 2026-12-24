"""
Further experiments for BGFIM. Each writes one CSV file and metadata.json:

- shapes: nonlinear responses, compared to algorithms from other papers.
- regimes: value of accounting for baseline adoption for different parameters.
- learning: lift lost if responses or edge probabilities are estimated from data.
"""

import argparse
import json
import os
import time
import typing as t

import networkx as nx
import numpy as np
import pandas as pd
from cynetdiff.models import ReverseReachableSets
from cynetdiff.utils import networkx_to_ic_model

from dataset_manager import get_graph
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
from gim_im import (
    FloatArray,
    Responses,
    compute_seed_probs,
    gim_degree_discount,
    gim_greedy,
)
from gim_main import RANDOM_SEED, get_metadata

Row = dict[str, t.Any]

NUM_INTERVALS = 20
SHAPES: dict[str, t.Callable[[FloatArray], FloatArray]] = {
    "linear": lambda x: x,
    "concave": lambda x: 2.0 * x - x**2,
    "s-shaped": lambda x: 3.0 * x**2 - 2.0 * x**3,
    "convex": lambda x: x**2,
}
# Response shapes and their shares. The last one is from Yang et al. (2016).
POPULATIONS = {
    "linear": {"linear": 1.0},
    "concave": {"concave": 1.0},
    "s-shaped": {"s-shaped": 1.0},
    "mixed": {"concave": 0.85, "linear": 0.1, "convex": 0.05},
}


def sample_sets(
    graph: nx.DiGraph, num_sets: int, rng: np.random.Generator, num_threads: int
) -> ReverseReachableSets:
    model, _ = networkx_to_ic_model(graph, rng=rng)
    return ReverseReachableSets(model, num_sets, num_threads=num_threads)


def random_curves(
    num_nodes: int, population: str, rng: np.random.Generator
) -> ResponseCurves:
    """Responses b + (q - b) * h(x), for random b, q and a random shape h."""
    b = rng.choice([0.0, 0.2], num_nodes)
    q = rng.choice([0.5, 1.0], num_nodes)
    w = rng.choice([0.5, 1.0], num_nodes)
    grid = np.linspace(0.0, 1.0, NUM_INTERVALS + 1)
    shares = POPULATIONS[population]
    shapes = np.stack([SHAPES[name](grid.astype(np.float64)) for name in shares])
    chosen = rng.choice(len(shares), num_nodes, p=list(shares.values()))
    values = b[:, None] + (q - b)[:, None] * shapes[chosen]
    # Only removes rounding errors
    values = np.minimum(np.maximum.accumulate(values, axis=1), 1.0)
    return ResponseCurves(values.astype(np.float64), w)


def run_shapes(graph: nx.DiGraph, args: argparse.Namespace) -> list[Row]:
    selection_rng, evaluation_rng = np.random.default_rng(args.seed).spawn(2)
    selection = sample_sets(graph, args.selection_sets, selection_rng, args.threads)
    evaluation = sample_sets(graph, args.evaluation_sets, evaluation_rng, args.threads)
    budget, threads = args.budget, args.threads
    rows: list[Row] = []

    for population in POPULATIONS:
        for draw in range(args.draws):
            rng = np.random.default_rng([args.seed, draw])
            curves = random_curves(graph.number_of_nodes(), population, rng)
            baseline = evaluation.compute_influence(
                curves.values[:, 0], num_threads=threads
            )
            unified: FloatArray | None = None

            def degree() -> FloatArray:
                b = curves.values[:, 0]
                responses = Responses(curves.values[:, -1] - b, b, curves.w)
                x = np.zeros(len(b))
                for step in gim_degree_discount(graph, responses, budget):
                    x[step.node] = step.discount
                return x

            def descent() -> FloatArray:
                assert unified is not None
                return coordinate_descent(
                    selection, curves, unified, num_threads=threads
                )

            algorithms: dict[str, t.Callable[[], FloatArray]] = {
                "envelope-greedy": lambda: (
                    general_greedy(
                        selection, curves, budget, num_threads=threads
                    ).discounts
                ),
                "full-discounts": lambda: full_discounts_greedy(
                    selection, curves, budget, num_threads=threads
                ),
                "unified-discount": lambda: unified_discount(
                    selection, curves, budget, num_threads=threads
                ),
                "coordinate-descent": descent,
                "continuous-greedy": lambda: continuous_greedy(
                    selection, curves, budget, num_threads=threads
                ),
                "classical-im": lambda: classical_im(
                    selection, curves, budget, num_threads=threads
                ),
                "degree-discount": degree,
                "uniform": lambda: uniform_discount(curves, budget),
            }

            for algorithm, run in algorithms.items():
                start_time = time.perf_counter()
                x = run()
                time_taken = time.perf_counter() - start_time
                if algorithm == "unified-discount":
                    unified = x

                cost = float(x @ curves.w)
                if cost > budget + 1e-6:
                    raise RuntimeError(f"{algorithm} exceeds the budget: {cost}")

                influence = evaluation.compute_influence(
                    curves.seed_probs(x), num_threads=threads
                )
                rows.append(
                    {
                        "graph": graph.name,
                        "population": population,
                        "draw": draw,
                        "algorithm": algorithm,
                        "budget": budget,
                        "cost": cost,
                        "lift": influence - baseline,
                        "baseline influence": baseline,
                        "users with discount": int(np.count_nonzero(x)),
                        "users with partial discount": int(
                            np.count_nonzero((x > 1e-6) & (x < 1.0 - 1e-6))
                        ),
                        "time taken": time_taken,
                    }
                )
    return rows


def find_communities(graph: nx.DiGraph, seed: int) -> list[np.ndarray]:
    """Louvain communities, ignoring the edge probabilities."""
    communities = nx.community.louvain_communities(
        graph.to_undirected(), weight=None, seed=seed
    )
    return [np.array(sorted(community)) for community in communities]


def adopting_communities(
    communities: list[np.ndarray], num_nodes: int, rng: np.random.Generator
) -> np.ndarray:
    """Chooses whole communities at random that have at most half of all users."""
    chosen = np.zeros(num_nodes, dtype=bool)
    for index in rng.permutation(len(communities)):
        community = communities[index]
        if chosen.sum() + len(community) <= num_nodes / 2:
            chosen[community] = True
    return chosen


def regime_parameters(
    graph: nx.DiGraph,
    regime: str,
    communities: list[np.ndarray],
    rng: np.random.Generator,
) -> Responses:
    n = graph.number_of_nodes()
    if list(graph) != list(range(n)):
        raise ValueError("Nodes must be numbered in order.")
    a = rng.choice([0.5, 1.0], n)
    w = rng.choice([0.5, 1.0], n)
    b_max = {"b=0": 0.0, "b=0.05": 0.05, "b=0.5": 0.5}.get(regime, 0.2)
    b = rng.choice([0.0, b_max], n)
    degrees = np.array([degree for _, degree in graph.out_degree()], dtype=float)

    if regime in ("cost by degree", "communities b=0.5, cost by degree"):
        w = np.sqrt(np.maximum(degrees, 1.0) / degrees.mean())
    if regime == "popular adopt":
        # Half of the users with the most neighbors adopt with probability 0.2.
        b = np.where(degrees.argsort(kind="stable").argsort() >= n // 2, 0.2, 0.0)
    elif regime.startswith("communities"):
        level = 0.2 if regime == "communities b=0.2" else 0.5
        b = np.where(adopting_communities(communities, n, rng), level, 0.0)
    return Responses(a, b, w)


REGIMES = (
    "b=0",
    "b=0.05",
    "b=0.2",
    "b=0.5",
    "popular adopt",
    "communities b=0.2",
    "communities b=0.5",
    "cost by degree",
    "communities b=0.5, cost by degree",
)


def run_regimes(graph: nx.DiGraph, args: argparse.Namespace) -> list[Row]:
    selection_rng, evaluation_rng = np.random.default_rng(args.seed).spawn(2)
    selection = sample_sets(graph, args.selection_sets, selection_rng, args.threads)
    evaluation = sample_sets(graph, args.evaluation_sets, evaluation_rng, args.threads)
    communities = find_communities(graph, args.seed)
    rows: list[Row] = []

    for regime in REGIMES:
        for draw in range(args.draws):
            responses = regime_parameters(
                graph, regime, communities, np.random.default_rng([args.seed, draw])
            )
            baseline = evaluation.compute_influence(
                responses.b, num_threads=args.threads
            )
            results = {
                "greedy": gim_greedy(
                    selection, responses, args.budget, num_threads=args.threads
                ),
                "greedy-ignore-baseline": gim_greedy(
                    selection,
                    responses,
                    args.budget,
                    ignore_baseline=True,
                    num_threads=args.threads,
                ),
                "degree-discount": gim_degree_discount(graph, responses, args.budget),
            }
            seed_probs = {
                algorithm: compute_seed_probs(responses, steps)
                for algorithm, steps in results.items()
            }
            # On this grid, the capped responses are exact for all regimes.
            grid = np.linspace(0.0, 1.0, NUM_INTERVALS + 1)
            curves = ResponseCurves(
                np.minimum(1.0, responses.a[:, None] * grid + responses.b[:, None]),
                responses.w,
            )
            seed_probs["continuous-greedy"] = curves.seed_probs(
                continuous_greedy(
                    selection, curves, args.budget, num_threads=args.threads
                )
            )
            for algorithm, probs in seed_probs.items():
                influence = evaluation.compute_influence(
                    probs, num_threads=args.threads
                )
                rows.append(
                    {
                        "graph": graph.name,
                        "regime": regime,
                        "draw": draw,
                        "algorithm": algorithm,
                        "budget": args.budget,
                        "lift": influence - baseline,
                        "baseline influence": baseline,
                        "mean b": responses.b.mean(),
                    }
                )
    return rows


NUM_SEGMENTS = 5
SEGMENT_SAMPLES = (10, 30, 100, 300, 1000, 3000)
NUM_CASCADES = (10, 30, 100, 300, 1000)


def estimate_responses(
    segments: np.ndarray,
    true_a: FloatArray,
    true_b: FloatArray,
    w: FloatArray,
    num_samples: int,
    rng: np.random.Generator,
) -> Responses:
    """
    Simulates a pilot in which some users of each segment get a random discount of 0, 0.5 or
    1, and estimates the response min(1, a * x + b) of the segment using least squares on a
    grid. Linear regression would be biased, because it ignores the maximum of 1.
    """
    levels = np.array([0.0, 0.5, 1.0])
    grid_a, grid_b = np.meshgrid(
        np.linspace(0.0, 2.0, 201), np.linspace(0.0, 1.0, 101), indexing="ij"
    )
    fitted = np.minimum(1.0, grid_a[..., None] * levels + grid_b[..., None])

    a, b = np.zeros(NUM_SEGMENTS), np.zeros(NUM_SEGMENTS)
    for segment in range(NUM_SEGMENTS):
        counts = rng.multinomial(num_samples, np.full(3, 1.0 / 3.0))
        probs = np.minimum(1.0, true_a[segment] * levels + true_b[segment])
        rates = rng.binomial(counts, probs) / np.maximum(counts, 1)
        errors = (counts * (fitted - rates) ** 2).sum(axis=2)
        best = np.unravel_index(int(errors.argmin()), errors.shape)
        a[segment], b[segment] = grid_a[best], grid_b[best]
    return Responses(a[segments], b[segments], w)


class CascadeLog:
    """Counts the attempts and successes of each edge in simulated cascades."""

    def __init__(self, graph: nx.DiGraph) -> None:
        edges = list(graph.edges(data="activation_prob"))
        self.sources = np.array([u for u, _, _ in edges])
        self.targets = np.array([v for _, v, _ in edges])
        self.probs = np.array([p for _, _, p in edges])
        self.num_nodes = graph.number_of_nodes()
        self.attempts = np.zeros(len(edges))
        self.successes = np.zeros(len(edges))

    def simulate(self, num_cascades: int, rng: np.random.Generator) -> None:
        """Every cascade starts at a random 1% of the users."""
        for _ in range(num_cascades):
            active = rng.random(self.num_nodes) < 0.01
            new = active.copy()
            while new.any():
                tried = np.flatnonzero(new[self.sources] & ~active[self.targets])
                worked = tried[rng.random(len(tried)) < self.probs[tried]]
                self.attempts[tried] += 1
                self.successes[worked] += 1
                new = np.zeros(self.num_nodes, dtype=bool)
                new[self.targets[worked]] = True
                active |= new


def run_learning(graph: nx.DiGraph, args: argparse.Namespace) -> list[Row]:
    """The lift is always evaluated using the true parameters."""
    rows: list[Row] = []
    in_degrees = dict(graph.in_degree())
    weighted_cascade = np.array([1.0 / in_degrees[v] for _, v in graph.edges()])
    targets = np.array([v for _, v in graph.edges()])

    def with_probs(probs: FloatArray) -> nx.DiGraph:
        result = nx.DiGraph()
        result.add_nodes_from(graph)
        result.add_edges_from(
            (u, v, {"activation_prob": float(p)})
            for (u, v), p in zip(graph.edges(), probs, strict=True)
        )
        return result

    for draw in range(args.draws):
        rng = np.random.default_rng([args.seed, draw])
        # Heterogeneous edges. The probabilities of the edges to a user sum to one.
        strengths = rng.lognormal(0.0, 1.0, graph.number_of_edges())
        totals = np.bincount(targets, strengths, graph.number_of_nodes())
        true_graph = with_probs(strengths / totals[targets])

        true_a = rng.uniform(0.2, 1.0, NUM_SEGMENTS)
        true_b = rng.uniform(0.0, 0.2, NUM_SEGMENTS)
        segments = rng.integers(NUM_SEGMENTS, size=graph.number_of_nodes())
        w = rng.choice([0.5, 1.0], graph.number_of_nodes())
        truth = Responses(true_a[segments], true_b[segments], w)

        selection = sample_sets(true_graph, args.selection_sets, rng, args.threads)
        evaluation = sample_sets(true_graph, args.evaluation_sets, rng, args.threads)
        baseline = evaluation.compute_influence(truth.b, num_threads=args.threads)

        def add_row(
            study: str, data: int, sets: ReverseReachableSets, responses: Responses
        ) -> None:
            steps = gim_greedy(sets, responses, args.budget, num_threads=args.threads)
            # Estimated responses can stop too early, or suggest discounts that are larger
            # than necessary. Only the discounts matter for the evaluation.
            influence = evaluation.compute_influence(
                compute_seed_probs(truth, steps), num_threads=args.threads
            )
            rows.append(
                {
                    "graph": graph.name,
                    "draw": draw,
                    "study": study,
                    "data": data,
                    "budget": args.budget,
                    "cost": sum(step.discount * w[step.node] for step in steps),
                    "lift": influence - baseline,
                }
            )

        add_row("known", 0, selection, truth)
        # No knowledge of the differences between segments
        average = np.full(len(w), true_a.mean()), np.full(len(w), true_b.mean())
        add_row("average response", 0, selection, Responses(*average, w))
        for num_samples in SEGMENT_SAMPLES:
            responses = estimate_responses(
                segments, true_a, true_b, w, num_samples, rng
            )
            add_row("responses", num_samples, selection, responses)

        log = CascadeLog(true_graph)
        done = 0
        for num_cascades in (0, *NUM_CASCADES):
            log.simulate(num_cascades - done, rng)
            done = num_cascades
            # Shrink towards weighted cascade, with the weight of 10 attempts.
            estimate = (log.successes + 10.0 * weighted_cascade) / (log.attempts + 10.0)
            sets = sample_sets(
                with_probs(estimate), args.selection_sets, rng, args.threads
            )
            add_row("edges", num_cascades, sets, truth)
    return rows


STUDIES = {"shapes": run_shapes, "regimes": run_regimes, "learning": run_learning}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--graphs", nargs="+", required=True)
    parser.add_argument("--budget", type=float, default=10.0)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--selection-sets", type=int, default=1_000_000)
    parser.add_argument("--evaluation-sets", type=int, default=4_000_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", required=True, help="New folder for the results.")
    args = parser.parse_args()

    os.makedirs(args.output)
    with open(os.path.join(args.output, "metadata.json"), "w") as f:
        json.dump(get_metadata(args), f, indent=2)

    rows: list[Row] = []
    for name in args.graphs:
        start_time = time.perf_counter()
        rows += STUDIES[args.study](get_graph(name), args)
        pd.DataFrame(rows).to_csv(
            os.path.join(args.output, f"{args.study}.csv"), index=False
        )
        print(f"Finished {name} in {time.perf_counter() - start_time:.1f} s")


if __name__ == "__main__":
    main()
