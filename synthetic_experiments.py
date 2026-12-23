"""
Experiments on synthetic graphs with controlled community structure, to find where
accounting for inter-community influence helps.

Condensed from the student experiments sbm_experiment1.py to sbm_experiment5.py in
https://github.com/abhishekumrawal/Community-IM-pp-v2. All algorithms are run on the
same graphs, so differences between them are paired.

Usage:
    uv run python synthetic_experiments.py [--graphs 20] [--output FILE] [SUITE ...]
"""

import argparse
import json
import os
import typing as t
import zlib

import networkx as nx
import numpy as np
from cynetdiff.models import IncrementalSimulator
from cynetdiff.utils import (
    networkx_to_ic_model,
    set_activation_random_sample,
    set_activation_weighted_cascade,
)

# There is one progress bar per community and graph, which hides the actual output.
os.environ.setdefault("TQDM_DISABLE", "1")

import community_im_main as cim  # noqa: E402

Matrix = list[list[float]]
Partition = list[list[int]]

BUDGETS = [5, 10]
SELECTION_SIMULATIONS = 300
EVALUATION_BATCHES = 10
EVALUATION_BATCH_SIZE = 500

# Multipliers of p_out for each ordered pair of the three communities. The diagonal
# always uses p_in.
THREE_BLOCK_STRUCTURES: dict[str, Matrix] = {
    "symmetric": [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    # The second community connects the other two.
    "bridge_middle": [[1, 1, 0.25], [1, 1, 1], [0.25, 1, 1]],
    # The third community is weakly connected to the rest.
    "peripheral_third": [[1, 1, 0.2], [1, 1, 0.2], [0.2, 0.2, 1]],
    # Influence mostly flows from the first to the second to the third community.
    "directed_bridge": [[1, 1.2, 0.05], [0.3, 1, 1], [0.01, 0.2, 1]],
    # The first community mostly sends influence, and the third mostly receives it.
    "source_sink": [[1, 1.1, 0.8], [0.3, 1, 0.9], [0.1, 0.2, 1]],
}


class Setting(t.NamedTuple):
    family: str
    p_in: float
    ratio: float  # p_in / p_out
    weighting: str = "weighted_cascade"
    partition: str = "planted"


SUITES: dict[str, list[Setting]] = {
    # How strong do communities need to be, and does the edge weighting matter?
    "strength": [
        Setting("symmetric", p_in, ratio, weighting)
        for weighting in ("weighted_cascade", "trivalency", "uniform")
        for p_in in (0.05, 0.1, 0.2)
        for ratio in (2, 5, 10, 20)
    ],
    # Does the way in which communities are connected matter?
    "structure": [
        Setting(family, p_in, ratio, weighting)
        for weighting in ("weighted_cascade", "trivalency", "uniform")
        for family in THREE_BLOCK_STRUCTURES
        for p_in, ratio in ((0.08, 8), (0.12, 6))
    ],
    # Nested communities, and expanders without any community structure.
    "topology": [
        Setting(family, 0.12, ratio)
        for family in ("six_block", "hierarchical", "expander")
        for ratio in (2, 3, 5, 8)
    ],
    # Does it matter whether the true communities are known?
    "partition": [
        Setting("symmetric", 0.1, ratio, partition=partition)
        for partition in ("planted", "leiden", "label_propagation")
        for ratio in (2, 5, 10, 20)
    ],
}


def make_graph(setting: Setting, seed: int) -> tuple[nx.DiGraph, Partition]:
    """Returns a graph with 300 nodes, and its planted communities."""
    p_in, p_out = setting.p_in, setting.p_in / setting.ratio

    if setting.family in THREE_BLOCK_STRUCTURES:
        scale = THREE_BLOCK_STRUCTURES[setting.family]
        probs = [
            [p_in if i == j else p_out * scale[i][j] for j in range(3)]
            for i in range(3)
        ]
    elif setting.family in ("six_block", "hierarchical", "expander"):
        # Hierarchical graphs have pairs of communities that are more connected.
        within_pair = 0.4 * p_in if setting.family == "hierarchical" else p_out
        probs = [
            [
                p_in if i == j else within_pair if i // 2 == j // 2 else p_out
                for j in range(6)
            ]
            for i in range(6)
        ]
    else:
        raise ValueError(f"Unknown graph family: {setting.family}")

    size = 300 // len(probs)
    communities = [list(range(i * size, (i + 1) * size)) for i in range(len(probs))]

    if setting.family == "expander":
        # Random regular graph with the same expected degree as the six block graph.
        # The planted communities carry no information here.
        degree = round(size * sum(probs[0]))
        regular = nx.random_regular_graph(degree, 300, seed=seed)
        graph = nx.DiGraph()
        graph.add_nodes_from(range(300))
        graph.add_edges_from(regular.to_directed().edges())
    else:
        block_model = nx.stochastic_block_model(
            [size] * len(probs), probs, directed=True, seed=seed
        )
        graph = nx.DiGraph()
        graph.add_nodes_from(range(300))
        graph.add_edges_from(block_model.edges())

    if setting.weighting == "weighted_cascade":
        set_activation_weighted_cascade(graph)
    elif setting.weighting == "trivalency":
        set_activation_random_sample(
            graph, {0.1, 0.01, 0.001}, rng=np.random.default_rng(seed)
        )
    elif setting.weighting == "uniform":
        nx.set_edge_attributes(graph, 0.05, "activation_prob")
    else:
        raise ValueError(f"Unknown weighting: {setting.weighting}")

    return graph, communities


def get_partition(
    graph: nx.DiGraph, planted: Partition, method: str, seed: int
) -> Partition:
    if method == "planted":
        return planted

    if method == "leiden":
        # Imported here as only this partition needs it.
        import igraph as ig
        import leidenalg as la

        return [
            list(part)
            for part in la.find_partition(
                ig.Graph.from_networkx(graph),
                la.RBConfigurationVertexPartition,
                weights="activation_prob",
                seed=seed,
            )
        ]

    if method == "label_propagation":
        return [
            sorted(part)
            for part in nx.community.label_propagation_communities(
                graph.to_undirected()
            )
        ]

    raise ValueError(f"Unknown partition method: {method}")


def get_properties(graph: nx.DiGraph, partition: Partition) -> dict[str, float]:
    community = {node: i for i, part in enumerate(partition) for node in part}
    undirected = graph.to_undirected()

    # Normalized Laplacian without edge weights, treating isolated nodes as having degree
    # one.
    adjacency = nx.to_numpy_array(undirected, weight=None)
    scale = np.maximum(adjacency.sum(axis=1), 1.0) ** -0.5
    laplacian = np.eye(len(graph)) - scale[:, None] * adjacency * scale

    # Weighted by the activation probabilities
    crossing = total = 0.0
    for u, v, prob in graph.edges(data="activation_prob"):
        total += prob
        crossing += prob * (community[u] != community[v])

    return {
        "communities": len(partition),
        "modularity": nx.community.modularity(undirected, partition),
        "expansion": crossing / total,
        # Second smallest eigenvalue. By Cheeger's inequality, a large value means
        # that the graph has no sparse cut, so no strong community structure.
        "spectral gap": float(np.linalg.eigvalsh(laplacian)[1]),
    }


def select_seeds(
    graph: nx.DiGraph, partition: Partition, seed: int
) -> dict[str, list[int]]:
    budget = max(BUDGETS)
    parts = dict(enumerate(partition))
    community = {node: i for i, part in parts.items() for node in part}

    weighted = cim.add_diffusion_degree_payoffs(graph, community)
    unweighted = weighted.copy()
    nx.set_node_attributes(unweighted, 1.0, "payoff")

    def community_im(community_graph: nx.DiGraph) -> list[int]:
        return cim.get_nested_solutions(
            community_graph,
            parts,
            budget,
            SELECTION_SIMULATIONS,
            1.0,
            random_seed=seed,
        )[1]

    model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(seed))
    celf = cim.celf(
        IncrementalSimulator(model, SELECTION_SIMULATIONS), budget, list(graph), 1.0
    )

    # These only read these attributes to label their results.
    graph.name, graph.weighting_scheme = "synthetic", "synthetic"

    return {
        "community-im": community_im(unweighted),
        "community-im++": community_im(weighted),
        "celf": [node for _, node in celf],
        "degree": cim.degree_runner(graph, budget).seeds,
        "degree-discount": cim.degree_discount_runner(graph, budget).seeds,
    }


def run_setting(setting: Setting, num_graphs: int) -> dict[str, t.Any]:
    properties: list[dict[str, float]] = []
    influences: list[dict[tuple[str, int], float]] = []

    # Python's hash is different in every process, so use a stable one.
    first_seed = zlib.crc32(repr(setting[:4]).encode()) % 1_000_000

    for seed in range(first_seed, first_seed + num_graphs):
        graph, planted = make_graph(setting, seed)
        partition = get_partition(graph, planted, setting.partition, seed)
        properties.append(get_properties(graph, partition))

        model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(seed + 1))
        influences.append(
            {
                (algorithm, budget): cim.evaluate_influence(
                    model,
                    seeds[:budget],
                    num_batches=EVALUATION_BATCHES,
                    batch_size=EVALUATION_BATCH_SIZE,
                )[0]
                for algorithm, seeds in select_seeds(graph, partition, seed).items()
                for budget in BUDGETS
            }
        )

    def summarize(values: list[float]) -> dict[str, float]:
        std_error = float(np.std(values, ddof=1) / len(values) ** 0.5)
        return {"mean": float(np.mean(values)), "std error": std_error}

    algorithms = sorted({algorithm for algorithm, _ in influences[0]})

    return {
        **setting._asdict(),
        "graphs": num_graphs,
        "properties": {
            key: float(np.mean([p[key] for p in properties])) for key in properties[0]
        },
        "influence": {
            str(k): {a: summarize([x[a, k] for x in influences]) for a in algorithms}
            for k in BUDGETS
        },
        # Relative gain of Community-IM++ over each other algorithm on the same graph
        "relative gain": {
            str(k): {
                a: summarize(
                    [x["community-im++", k] / x[a, k] - 1.0 for x in influences]
                )
                for a in algorithms
                if a != "community-im++"
            }
            for k in BUDGETS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="*", metavar="SUITE", help=", ".join(SUITES))
    parser.add_argument("--graphs", type=int, default=20)
    parser.add_argument("--output", default="synthetic_results.json")
    args = parser.parse_args()

    results = []
    for suite in args.suites or SUITES:
        for setting in SUITES[suite]:
            result = {"suite": suite, **run_setting(setting, args.graphs)}
            results.append(result)

            gains = result["relative gain"][str(max(BUDGETS))]
            print(
                *setting,
                f"modularity={result['properties']['modularity']:.2f}",
                *(f"vs {a}: {100 * g['mean']:+.1f}%" for a, g in gains.items()),
                flush=True,
            )

            # Save after every setting, so partial runs are still usable.
            with open(args.output, "w") as f:
                json.dump({"results": results}, f, indent=4)


if __name__ == "__main__":
    main()
