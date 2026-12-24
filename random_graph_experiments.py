"""
Compares random regular graphs to Erdős–Rényi graphs with the same number of edges, using
a random partition. Both have the same expansion, but only the latter have nodes with
different degrees, so that ignoring edges between communities changes their ranking.

Usage:
    uv run python random_graph_experiments.py [--graphs 20] [--output FILE]
"""

import argparse
import json

import networkx as nx
import numpy as np
from cynetdiff.utils import (
    networkx_to_ic_model,
    set_activation_random_sample,
    set_activation_weighted_cascade,
)

import community_im_main as cim
import synthetic_experiments as se
from network_statistics import misranking

NODES = 300
DEGREE = 14
COMMUNITIES = 6
BUDGET = 10
RANDOM_SEED_SETS = 5
FAMILIES = ("regular", "erdos_renyi")
WEIGHTINGS = ("weighted_cascade", "trivalency", "uniform")


def make_graph(family: str, weighting: str, seed: int) -> nx.DiGraph:
    if family == "regular":
        undirected = nx.random_regular_graph(DEGREE, NODES, seed=seed)
    else:
        undirected = nx.gnm_random_graph(NODES, NODES * DEGREE // 2, seed=seed)

    graph = nx.DiGraph()
    graph.add_nodes_from(range(NODES))
    graph.add_edges_from(undirected.to_directed().edges())

    if weighting == "weighted_cascade":
        set_activation_weighted_cascade(graph)
    elif weighting == "trivalency":
        set_activation_random_sample(
            graph, {0.1, 0.01, 0.001}, rng=np.random.default_rng(seed)
        )
    else:
        nx.set_edge_attributes(graph, 0.05, "activation_prob")
    return graph


def two_hop_influence(probs: np.ndarray) -> np.ndarray:
    """Influence of each node within two hops, from a dense matrix of probabilities."""
    not_reached = 1.0 - probs
    for middle in range(len(probs)):
        not_reached *= 1.0 - np.outer(probs[:, middle], probs[middle])
    reached = 1.0 - not_reached
    np.fill_diagonal(reached, 1.0)
    return reached.sum(axis=1)


def spectral_gap(probs: np.ndarray) -> float:
    weights = probs + probs.T
    scale = np.maximum(weights.sum(axis=1), 1e-12) ** -0.5
    laplacian = np.eye(len(probs)) - scale[:, None] * weights * scale
    return float(np.linalg.eigvalsh(laplacian)[1])


def run_graph(family: str, weighting: str, seed: int) -> dict[str, float]:
    graph = make_graph(family, weighting, seed)
    order = [int(node) for node in np.random.default_rng(seed).permutation(NODES)]
    partition = [sorted(order[i::COMMUNITIES]) for i in range(COMMUNITIES)]
    community = np.empty(NODES, dtype=int)
    for i, part in enumerate(partition):
        community[part] = i

    probs = nx.to_numpy_array(graph, nodelist=range(NODES), weight="activation_prob")
    internal = probs * (community[:, None] == community)
    model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(seed + 1))

    def evaluate(seeds: list[int]) -> float:
        return cim.evaluate_influence(
            model,
            seeds,
            num_batches=se.EVALUATION_BATCHES,
            batch_size=se.EVALUATION_BATCH_SIZE,
        )[0]

    influence = {
        algorithm: evaluate(seeds[:BUDGET])
        for algorithm, seeds in se.select_seeds(graph, partition, seed).items()
    }
    random_influence = [
        evaluate(
            [
                int(node)
                for node in np.random.default_rng(1000 * seed + i).choice(
                    NODES, BUDGET, replace=False
                )
            ]
        )
        for i in range(RANDOM_SEED_SETS)
    ]

    return {
        "expansion": float(1.0 - internal.sum() / probs.sum()),
        "spectral gap": spectral_gap(probs),
        "misranking": misranking(
            two_hop_influence(probs), two_hop_influence(internal), BUDGET
        ),
        "gain": influence["community-im++"] / influence["community-im"] - 1.0,
        "random seeds vs celf": float(np.mean(random_influence)) / influence["celf"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=int, default=20)
    parser.add_argument("--output", default="random_graph_results.json")
    args = parser.parse_args()

    results = []
    for family in FAMILIES:
        for weighting in WEIGHTINGS:
            runs = [run_graph(family, weighting, seed) for seed in range(args.graphs)]
            means = {key: float(np.mean([r[key] for r in runs])) for key in runs[0]}
            results.append({"family": family, "weighting": weighting, "runs": runs})
            print(family, weighting, *(f"{k}={v:.3f}" for k, v in means.items()))

    with open(args.output, "w") as f:
        json.dump({"results": results}, f, indent=4)


if __name__ == "__main__":
    main()
