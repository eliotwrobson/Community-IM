"""
EXPERIMENTAL: a version of Community-IM++ that shrinks the correction for influence on other
communities as seeds are added. It is not used in the paper. See "Open ideas" in the README.

Nodes that the current seeds probably reach already are discounted, so that they are not
counted several times. There are three variants:
- local: only simulates diffusion within communities, and uses the probabilities of the
  edges between communities.
- full: also simulates diffusion on the whole network. Slower, but more accurate.
- cddonly: same as full, but only discounts the nodes in other communities, and not the
  nodes that are activated within the community.
For comparison, "static" never updates the payoffs, which is the same as Community-IM++.

Usage:
    uv run python adaptive_experiments.py GRAPH OUTPUT_FILE [--seed 1]
        [--resolution 1] [--shuffle 0] [--variants local full]
"""

import argparse
import array
import heapq
import json
import math
import time
import typing as t

import numpy as np
from cynetdiff.models import IncrementalSimulator, IndependentCascadeModel
from tldm import tldm

import community_im_main as cim
import large_graph_experiments as lg
from native import compile_native, diffusion_degrees_csr
from tradeoff_experiments import BUDGET_FRACTIONS, BUDGETS, shuffle_communities

VARIANTS = ["static", "local", "full", "cddonly"]


def activation_frequencies(
    model: IndependentCascadeModel, seeds: list[int], num_trials: int, num_nodes: int
) -> np.ndarray:
    """Estimates the probability of every node to be activated by the seeds."""
    counts = np.zeros(num_nodes)
    model.set_seeds(seeds)
    for _ in range(num_trials):
        model.reset_model()
        model.advance_until_completion()
        counts[np.fromiter(model.get_activated_nodes(), dtype=np.int64)] += 1
    return counts / num_trials


class Correction:
    """Computes the payoffs, given how likely the nodes are to be active already."""

    def __init__(self, graph: lg.ArrayGraph, community: np.ndarray) -> None:
        self.num_nodes = len(community)
        self.sources = graph.sources
        self.neighbors = graph.neighbors
        self.probs = graph.out_probs
        crossing = community[self.sources] != community[self.neighbors]
        self.crossing_sources = self.sources[crossing]
        self.crossing_neighbors = self.neighbors[crossing]
        self.crossing_probs = self.probs[crossing]
        self.diffusion_degrees = diffusion_degrees_csr(
            graph.starts, graph.neighbors, self.probs, community
        )

        # Groups the edges by source and by the community of the neighbor. For an edge from
        # v to w that crosses communities, returns are the edges from w to v's community.
        # There always are some, since every edge has both directions.
        num_communities = int(community.max()) + 1
        groups, self.group = np.unique(
            self.sources.astype(np.int64) * num_communities + community[self.neighbors],
            return_inverse=True,
        )
        self.num_groups = len(groups)
        self.returns = np.searchsorted(
            groups,
            self.crossing_neighbors.astype(np.int64) * num_communities
            + community[self.crossing_sources],
        )
        self.path_sums = self.get_path_sums(np.ones(self.num_nodes))

    def get_path_sums(self, weights: np.ndarray) -> np.ndarray:
        """
        For every node, the sum of the probabilities of all paths used by the diffusion
        degree, multiplied by the weight of their last node.
        """
        values = self.probs * weights[self.neighbors]
        second = np.bincount(self.sources, values, minlength=self.num_nodes)
        returning = np.bincount(self.group, values, minlength=self.num_groups)
        w = self.crossing_neighbors
        return np.bincount(
            self.crossing_sources,
            self.crossing_probs * (weights[w] + second[w] - returning[self.returns]),
            minlength=self.num_nodes,
        )

    def activated_from_outside(self, active_inside: np.ndarray) -> np.ndarray:
        """
        Approximates how likely nodes are to be activated by a neighbor in another
        community, given how likely nodes are to be activated within their community.
        """
        probs = active_inside[self.crossing_sources] * self.crossing_probs
        logs = np.log1p(-np.minimum(probs, 1 - 1e-12))
        return t.cast(
            np.ndarray,
            1.0
            - np.exp(
                np.bincount(self.crossing_neighbors, logs, minlength=self.num_nodes)
            ),
        )

    def get_payoffs(self, active: np.ndarray, outside: np.ndarray) -> np.ndarray:
        """
        active is the probability of each node to be active, and outside is that of being
        activated from other communities if it is not activated within its own.
        """
        # The diffusion degree does not add up the probabilities of paths to the same node,
        # so this is an approximation unless all nodes have the same weight.
        ratio = self.get_path_sums(1.0 - active) / np.maximum(self.path_sums, 1e-300)
        return (1.0 - outside) * (1.0 + self.diffusion_degrees * ratio)


def select_seeds(
    graph: lg.ArrayGraph,
    community: np.ndarray,
    budget: int,
    num_trials: int,
    random_seed: int,
    variant: str,
    *,
    growth: float = 1.25,
    update_trials: int = 200,
) -> tuple[list[int], list[float]]:
    """
    Returns the seeds and their estimated marginal gains. The payoffs are updated whenever
    the number of seeds has grown by the given factor.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Invalid variant: {variant}")

    n = len(community)
    correction = Correction(graph, community)
    is_inside = community[graph.sources] == community[graph.neighbors]
    inside_degrees = np.bincount(graph.sources[is_inside], minlength=n)
    inside = (
        np.concatenate([[0], np.cumsum(inside_degrees)]),
        graph.neighbors[is_inside],
        graph.out_probs[is_inside],
    )

    # The model reads the payoffs from this array, so changing it changes the simulations.
    payoff_array = array.array(
        "f", (1.0 + correction.diffusion_degrees).astype(np.float32).tobytes()
    )
    payoffs = np.frombuffer(payoff_array, dtype=np.float32)
    model = IndependentCascadeModel(
        array.array("I", inside[0][:-1].astype(np.uint32).tobytes()),
        array.array("I", inside[1].astype(np.uint32).tobytes()),
        activation_probs=array.array("f", inside[2].astype(np.float32).tobytes()),
        payoffs=payoff_array,
        rng=np.random.default_rng(random_seed),
    )
    inside_model = lg.make_model(*inside, random_seed + 100)
    full_model = lg.make_model(
        graph.starts, graph.neighbors, graph.out_probs, random_seed + 200
    )

    def update_payoffs() -> None:
        active_inside = activation_frequencies(inside_model, seeds, update_trials, n)
        if variant == "local":
            outside = correction.activated_from_outside(active_inside)
            active = 1.0 - (1.0 - active_inside) * (1.0 - outside)
        else:
            active = activation_frequencies(full_model, seeds, update_trials, n)
            active = np.maximum(active, active_inside)
            outside = np.where(
                active_inside < 1.0,
                (active - active_inside) / np.maximum(1.0 - active_inside, 1e-9),
                0.0,
            )
        if variant == "cddonly":
            outside = np.zeros(n)
        payoffs[:] = correction.get_payoffs(active, outside)

    simulator = IncrementalSimulator(model, num_trials)
    communities = t.cast(list[int], community.tolist())
    num_seeds = [0] * (max(communities) + 1)
    num_updates = 0

    # Entries are (negated gain, node, seeds in its community, number of updates). Payoffs
    # decrease, except for noise, so outdated gains are upper bounds as usual.
    queue = [(-g, v, 0, 0) for v, g in enumerate(simulator.compute_gains(range(n)))]
    heapq.heapify(queue)

    def is_current(entry: tuple[float, int, int, int]) -> bool:
        return entry[2:] == (num_seeds[communities[entry[1]]], num_updates)

    seeds: list[int] = []
    gains: list[float] = []
    next_update = 1

    while len(seeds) < budget:
        if variant != "static" and len(seeds) >= next_update:
            update_payoffs()
            num_updates += 1
            next_update = max(len(seeds) + 1, math.ceil(len(seeds) * growth))

        batch_size = 1
        while not is_current(queue[0]):
            batch: list[int] = []
            while queue and len(batch) < batch_size and not is_current(queue[0]):
                batch.append(heapq.heappop(queue)[1])
            batch_size = min(2 * batch_size, cim.MAX_CELF_BATCH_SIZE)
            for gain, node in zip(simulator.compute_gains(batch), batch, strict=True):
                entry = (-gain, node, num_seeds[communities[node]], num_updates)
                heapq.heappush(queue, entry)

        neg_gain, node, _, _ = heapq.heappop(queue)
        simulator.add_seed(node)
        num_seeds[communities[node]] += 1
        seeds.append(node)
        gains.append(-neg_gain)

    return seeds, gains


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=lg.DATASETS)
    parser.add_argument("output_file")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument(
        "--shuffle",
        type=float,
        default=0.0,
        help="Fraction of the nodes whose communities are exchanged.",
    )
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--simulations", type=int, default=1000)
    args = parser.parse_args()

    compile_native()
    graph = lg.load_graph(args.graph)
    n = len(graph.starts) - 1
    budgets = lg.get_budgets(n, BUDGETS, BUDGET_FRACTIONS)
    community, _, _ = lg.get_cached_partition(graph, args.seed, args.resolution)
    if args.shuffle > 0.0:
        community = shuffle_communities(community, args.shuffle, args.seed)

    result: dict[str, t.Any] = {
        "graph": args.graph,
        "nodes": n,
        "seed": args.seed,
        "resolution": args.resolution,
        "shuffle": args.shuffle,
    }
    variants: list[str] = args.variants
    for variant in tldm(variants, desc=args.graph):
        start_time = time.perf_counter()
        seeds, gains = select_seeds(
            graph, community, max(budgets), args.simulations, args.seed, variant
        )
        time_taken = time.perf_counter() - start_time
        estimates = np.cumsum(gains)
        # The same simulations as in the other experiments
        model = lg.make_model(
            graph.starts, graph.neighbors, graph.out_probs, args.seed + 1
        )
        result[variant] = {
            "time taken": time_taken,
            "influence": {
                str(k): cim.evaluate_influence(model, seeds[:k])[0] for k in budgets
            },
            "estimate": {str(k): float(estimates[k - 1]) for k in budgets},
        }
        with open(args.output_file, "w") as f:
            json.dump(result, f, indent=4)


if __name__ == "__main__":
    main()
