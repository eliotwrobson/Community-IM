"""
Computes statistics of networks and their partitions, to explain how much influence
Community-IM loses by ignoring edges between communities.

Usage:
    uv run python network_statistics.py GRAPH [--seeds 1 2 3 4 5] [--output FILE]
"""

import argparse
import json
import typing as t

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

import large_graph_experiments as lg
from native import diffusion_degrees_csr


def spectral_gap(graph: lg.ArrayGraph) -> float:
    """
    Second smallest eigenvalue of the normalized Laplacian of the largest component. A
    large value means that the graph is an expander. The weight of an edge is the sum of
    the activation probabilities in both directions.
    """
    n = len(graph.starts) - 1
    # These graphs have both directions of every edge.
    weights = graph.out_probs + graph.in_probs
    adjacency = sparse.csr_matrix(
        (weights, graph.neighbors, graph.starts), shape=(n, n)
    )
    _, labels = connected_components(adjacency, directed=False)
    largest = np.flatnonzero(labels == np.bincount(labels).argmax())
    adjacency = adjacency[largest][:, largest]

    scale = sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel() ** -0.5)
    eigenvalues = eigsh(
        scale @ adjacency @ scale,
        k=2,
        which="LA",
        tol=1e-4,
        v0=np.ones(len(largest)),
        return_eigenvectors=False,
    )
    return float(1.0 - min(eigenvalues))


def two_hop_influence(
    graph: lg.ArrayGraph, community: np.ndarray | None = None
) -> np.ndarray:
    """
    Expected number of nodes activated by each node through paths with at most two edges,
    including the node itself. If given, only uses edges inside the communities.
    """
    n = len(graph.starts) - 1
    starts, neighbors, probs = graph.starts, graph.neighbors, graph.out_probs
    if community is not None:
        inside = community[graph.sources] == community[neighbors]
        degrees = np.bincount(graph.sources[inside], minlength=n)
        starts = np.concatenate([[0], np.cumsum(degrees)]).astype(np.int64)
        neighbors, probs = neighbors[inside], probs[inside]

    # With every node in its own community, all paths are included.
    singletons = np.arange(n, dtype=np.int32)
    return 1.0 + diffusion_degrees_csr(starts, neighbors, probs, singletons)


def expansion(graph: lg.ArrayGraph, community: np.ndarray) -> float:
    """Fraction of the total activation probability on edges between communities."""
    crossing = community[graph.sources] != community[graph.neighbors]
    return float(graph.out_probs[crossing].sum() / graph.out_probs.sum())


def unweighted_expansion(graph: lg.ArrayGraph, community: np.ndarray) -> float:
    return float((community[graph.sources] != community[graph.neighbors]).mean())


def misranking(influence: np.ndarray, internal_influence: np.ndarray, k: int) -> float:
    """
    Fraction of the total influence of the best k nodes which is lost by selecting the
    k nodes with the largest internal influence instead.
    """

    def total_of_best(ranking: np.ndarray) -> float:
        return float(influence[np.argsort(-ranking, kind="stable")[:k]].sum())

    return 1.0 - total_of_best(internal_influence) / total_of_best(influence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=lg.DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=[5, 20, 100, 200, 400]
    )
    parser.add_argument("--output", default="network_statistics.json")
    args = parser.parse_args()

    graph = lg.load_graph(args.graph)
    influence = two_hop_influence(graph)
    result: dict[str, t.Any] = {
        "graph": args.graph,
        "nodes": len(graph.starts) - 1,
        "edges": len(graph.neighbors) // 2,
        "spectral gap": spectral_gap(graph),
        "partitions": [],
    }

    for seed in args.seeds:
        community, modularity = lg.get_partition(graph, seed)
        internal_influence = two_hop_influence(graph, community)
        result["partitions"].append(
            {
                "random seed": seed,
                "modularity": float(modularity),
                "communities": int(community.max()) + 1,
                "expansion": expansion(graph, community),
                "unweighted expansion": unweighted_expansion(graph, community),
                "misranking": {
                    k: misranking(influence, internal_influence, k)
                    for k in args.budgets
                },
            }
        )

    print(json.dumps(result), flush=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=4)


if __name__ == "__main__":
    main()
