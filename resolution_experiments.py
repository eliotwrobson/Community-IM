"""
Measures how the resolution of the partition affects Community-IM and Community-IM++,
with weighted cascade edge weights.

Usage:
    uv run python resolution_experiments.py GRAPH [--seeds 1 2 3] [--output FILE]
"""

import argparse
import json

import community_im_main as cim
import large_graph_experiments as lg
import network_statistics as ns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=lg.DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument(
        "--resolutions", type=float, nargs="+", default=[0.25, 0.5, 1, 2, 4]
    )
    parser.add_argument("--output", default="resolution_results.json")
    args = parser.parse_args()

    graph = lg.load_graph(args.graph)
    influence = ns.two_hop_influence(graph)
    results = []
    for seed in args.seeds:
        model = lg.make_model(graph.starts, graph.neighbors, graph.out_probs, seed + 1)
        for resolution in args.resolutions:
            community, _ = lg.get_partition(graph, seed, resolution)
            internal_influence = ns.two_hop_influence(graph, community)
            result = {
                "graph": args.graph,
                "random seed": seed,
                "budget": args.budget,
                "resolution": resolution,
                "communities": int(community.max()) + 1,
                "expansion": ns.expansion(graph, community),
                "misranking": ns.misranking(influence, internal_influence, args.budget),
            }
            for use_diffusion_degree in (False, True):
                _, _, seeds = lg.community_im(
                    graph,
                    community,
                    args.budget,
                    args.simulations,
                    seed,
                    use_diffusion_degree=use_diffusion_degree,
                )
                name = "community-im" + "++" * use_diffusion_degree
                result[name] = cim.evaluate_influence(model, seeds)[0]
            results.append(result)
            print(json.dumps(result), flush=True)
            with open(args.output, "w") as f:
                json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
