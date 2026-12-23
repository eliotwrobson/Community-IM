"""
Compares partitions which are found with different edge weights. The diffusion always
uses the weighted cascade activation probabilities.

Usage:
    uv run python clustering_experiments.py GRAPH [--seeds 1 2 3] [--output FILE]
"""

import argparse
import json
import time
import typing as t

import numpy as np

import community_im_main as cim
import large_graph_experiments as lg
import network_statistics as ns


def get_clustering_weights(graph: lg.ArrayGraph) -> dict[str, np.ndarray]:
    influence = ns.two_hop_influence(graph)
    return {
        "activation": graph.out_probs,
        "unweighted": np.ones(len(graph.neighbors)),
        # Losing an outgoing edge matters more for nodes that are likely to be seeds.
        "sender": graph.out_probs * influence[graph.sources],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=lg.DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--budgets", type=int, nargs="+", default=[5, 20, 100, 400])
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument(
        "--weights", nargs="+", default=["activation", "unweighted", "sender"]
    )
    # Does not change the results, except for the time taken.
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", default="clustering_results.json")
    args = parser.parse_args()

    graph = lg.load_graph(args.graph)
    influence = ns.two_hop_influence(graph)
    all_weights = get_clustering_weights(graph)
    clustering_weights = {name: all_weights[name] for name in args.weights}
    results = []
    for seed in args.seeds:
        model = lg.make_model(graph.starts, graph.neighbors, graph.out_probs, seed + 1)
        for name, weights in clustering_weights.items():
            community, _, partition_time = lg.get_cached_partition(
                graph, seed, weights=weights
            )
            internal_influence = ns.two_hop_influence(graph, community)
            result: dict[str, t.Any] = {
                "graph": args.graph,
                "random seed": seed,
                "clustering weights": name,
                "partition time": partition_time,
                "threads": args.threads,
                "communities": int(community.max()) + 1,
                "largest community": int(np.bincount(community).max()),
                "expansion": ns.expansion(graph, community),
                "misranking": {
                    k: ns.misranking(influence, internal_influence, k)
                    for k in args.budgets
                },
            }
            for use_diffusion_degree in (False, True):
                start_time = time.perf_counter()
                _, _, seeds = lg.community_im(
                    graph,
                    community,
                    max(args.budgets),
                    args.simulations,
                    seed,
                    use_diffusion_degree=use_diffusion_degree,
                    num_threads=args.threads,
                )
                algorithm = "community-im" + "++" * use_diffusion_degree
                result[algorithm] = {
                    "time taken": time.perf_counter() - start_time,
                    "influence": {
                        k: cim.evaluate_influence(
                            model, seeds[:k], num_threads=args.threads
                        )[0]
                        for k in args.budgets
                    },
                }
            results.append(result)
            print(json.dumps(result), flush=True)
            with open(args.output, "w") as f:
                json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
