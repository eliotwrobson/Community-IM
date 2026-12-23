"""
Measures how the loss of influence depends on both the budget and the clustering. There
are two ways to change the clustering:
- resolution: a larger resolution gives more and smaller communities.
- shuffle: starting with resolution 1, exchanges the communities of a fraction of the
  nodes. More edges cross communities, but the sizes of the communities are the same.

The estimates are what each algorithm believes its influence is, which is the sum of the
marginal gains. IMM does not use a clustering, so its influence can be taken from
large_graph_experiments.py, which has the same budgets.

Usage:
    uv run python tradeoff_experiments.py GRAPH OUTPUT_FILE [--seed 1]
        [--resolutions 0.1 1 10] [--shuffles 0.1 0.2]
"""

import argparse
import json
import typing as t

import numpy as np
from tldm import tldm

import community_im_main as cim
import large_graph_experiments as lg
from native import compile_native

BUDGETS = [5, 20, 100, 200, 400]
BUDGET_FRACTIONS = [0.001, 0.005, 0.01, 0.02, 0.05]
RESOLUTIONS = [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
SHUFFLES = [0.05, 0.1, 0.2, 0.4]


def shuffle_communities(
    community: np.ndarray, fraction: float, random_seed: int
) -> np.ndarray:
    """Randomly exchanges the communities of a fraction of the nodes."""
    rng = np.random.default_rng(random_seed)
    n = len(community)
    nodes = rng.choice(n, round(fraction * n), replace=False)
    result = community.copy()
    result[nodes] = community[rng.permutation(nodes)]
    return result


def run(
    graph: lg.ArrayGraph,
    community: np.ndarray,
    budgets: list[int],
    num_trials: int,
    random_seed: int,
) -> dict[str, t.Any]:
    """Statistics of the clustering, and the results of both algorithms."""
    sizes = np.bincount(community)
    crossing = community[graph.sources] != community[graph.neighbors]
    result: dict[str, t.Any] = {
        "communities": len(sizes),
        "largest community": float(sizes.max() / len(community)),
        "crossing": float(crossing.mean()),
        "expansion": float(graph.out_probs[crossing].sum() / graph.out_probs.sum()),
    }
    for use_diffusion_degree in (False, True):
        gains: list[float] = []
        _, _, seeds = lg.community_im(
            graph,
            community,
            max(budgets),
            num_trials,
            random_seed,
            use_diffusion_degree=use_diffusion_degree,
            gains=gains,
        )
        estimates = np.cumsum(gains)
        # Every result uses the same simulations as the others, and as IMM.
        model = lg.make_model(
            graph.starts, graph.neighbors, graph.out_probs, random_seed + 1
        )
        result["community-im" + "++" * use_diffusion_degree] = {
            "influence": {
                str(k): cim.evaluate_influence(model, seeds[:k])[0] for k in budgets
            },
            "estimate": {str(k): float(estimates[k - 1]) for k in budgets},
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=lg.DATASETS)
    parser.add_argument("output_file")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resolutions", type=float, nargs="*", default=RESOLUTIONS)
    parser.add_argument("--shuffles", type=float, nargs="*", default=SHUFFLES)
    parser.add_argument("--simulations", type=int, default=1000)
    args = parser.parse_args()

    compile_native()
    graph = lg.load_graph(args.graph)
    n = len(graph.starts) - 1
    budgets = lg.get_budgets(n, BUDGETS, BUDGET_FRACTIONS)
    settings = [("resolution", x) for x in args.resolutions]
    settings += [("shuffle", x) for x in args.shuffles]

    results = []
    for kind, value in tldm(settings, desc=args.graph):
        resolution = value if kind == "resolution" else 1.0
        community, quality, _ = lg.get_cached_partition(graph, args.seed, resolution)
        if kind == "shuffle":
            community = shuffle_communities(community, value, args.seed)
        results.append(
            {
                "graph": args.graph,
                "nodes": n,
                "seed": args.seed,
                "change": kind,
                "value": value,
                # Of the clustering before shuffling
                "modularity": quality,
                **run(graph, community, budgets, args.simulations, args.seed),
            }
        )
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
