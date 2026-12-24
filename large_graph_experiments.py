"""
Version of community_im_main.py for networks with millions of nodes. It stores graphs as
arrays, since networkx would need too much memory. Only supports weighted cascade.

Usage:
    uv run python large_graph_experiments.py GRAPH [--seed 1] [--budgets 5 20 100]
"""

import argparse
import array
import hashlib
import heapq
import time
import typing as t
import zipfile
from importlib.metadata import version

import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
import pooch
from cynetdiff.models import IndependentCascadeModel
from tldm import tldm

import community_im_main as cim
from experiment_cache import get_or_compute
from native import compile_native, diffusion_degrees_csr, imm_csr

ALGORITHMS = [
    "degree",
    "degree-discount",
    "imm",
    "celf",
    "community-im",
    "community-im++",
]

# URL and SHA-256 of each edge list.
DATASETS: dict[str, tuple[str, str]] = {
    "deezer": (
        "https://snap.stanford.edu/data/deezer_europe.zip",
        "dd66a73f8d8690b5bc300ba378883fb2c2f6316aec8917b6a2428e352fc9e498",
    ),
    "github": (
        "https://snap.stanford.edu/data/git_web_ml.zip",
        "56c0c1c2c460dc4c7bf89357b1fec020f45e2ecebab81d131d073b10e28ec031",
    ),
    "facebook": (
        "https://snap.stanford.edu/data/facebook_combined.txt.gz",
        "125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7",
    ),
    "wikipedia": (
        "https://snap.stanford.edu/data/wiki-Vote.txt.gz",
        "7d3e53626e14b8b09fb3b396bece9d481ad606bd64ceab066349ff57d4ada7fc",
    ),
    "hepph": (
        "https://snap.stanford.edu/data/ca-HepPh.txt.gz",
        "8d679f64ea507834613f4c09e6f692cc8a2405d5a01bfe1ee3b24fbbea1d807f",
    ),
    "condmat": (
        "https://snap.stanford.edu/data/ca-CondMat.txt.gz",
        "11b47db52441ce0140f2ec54999345459fecbc52ff6f9fe3956dc3cad9835872",
    ),
    "gnutella": (
        "https://snap.stanford.edu/data/p2p-Gnutella31.txt.gz",
        "20cf3b0642718e7628c7aa15a41b21e663aea872946878d5b9abc80ee360f869",
    ),
    "enron": (
        "https://snap.stanford.edu/data/email-Enron.txt.gz",
        "55cfead79b1f0161786179a48796c2a119bd7026a246238b257b6be9d8b69b68",
    ),
    "epinions1": (
        "https://snap.stanford.edu/data/soc-Epinions1.txt.gz",
        "69a2dab71fa5e3a0715487599fc16ca17ddc847379325a6c765bbad6e3e36938",
    ),
    "slashdot": (
        "https://snap.stanford.edu/data/soc-Slashdot0902.txt.gz",
        "3224079a19bc363c7f68390375dcc3c7b1866618bd528c1ade6dfb088306ddec",
    ),
    "dblp": (
        "http://snap.stanford.edu/data/bigdata/communities/com-dblp.ungraph.txt.gz",
        "9eb0bd30312ddd04e2624f7c36c0983a2e99b116f0385be5a7fce6d6170f4cb3",
    ),
    "amazon": (
        "http://snap.stanford.edu/data/bigdata/communities/com-amazon.ungraph.txt.gz",
        "bb4b9fcf549c9174049e885e9a0a4057c9724846e7297c4a1ea299b8e92eec34",
    ),
    "youtube": (
        "https://snap.stanford.edu/data/bigdata/communities/com-youtube.ungraph.txt.gz",
        "dff1b97ba7d2fa9c59884b67dcd2275e717ff9501f86ed82ce6582ed4971f3e0",
    ),
    "pokec": (
        "https://snap.stanford.edu/data/soc-pokec-relationships.txt.gz",
        "1a23e0ec8a4e497752125f6b3f01696fea7fcdb696fa61d1e822faf4d0d69b14",
    ),
    "livejournal": (
        "https://snap.stanford.edu/data/bigdata/communities/com-lj.ungraph.txt.gz",
        "e0e8996341b963ecbe0a572c71446c03fd6e93a6c521578eaae7566c68ff608e",
    ),
}


class ArrayGraph(t.NamedTuple):
    """
    An undirected graph with weighted cascade edge weights. The neighbors of node v are
    at positions starts[v] to starts[v + 1]. Since every edge has both directions, these
    are its incoming as well as its outgoing edges.
    """

    starts: np.ndarray
    neighbors: np.ndarray

    @property
    def degrees(self) -> np.ndarray:
        return np.diff(self.starts)

    @property
    def sources(self) -> np.ndarray:
        nodes = np.arange(len(self.starts) - 1, dtype=np.int32)
        return np.repeat(nodes, self.degrees)

    @property
    def out_probs(self) -> np.ndarray:
        """Probability that v activates its neighbor, for each position."""
        return t.cast(np.ndarray, 1.0 / self.degrees[self.neighbors])

    @property
    def in_probs(self) -> np.ndarray:
        """Probability that v is activated by its neighbor, for each position."""
        return np.repeat(1.0 / np.maximum(self.degrees, 1), self.degrees)


def make_graph(edges: np.ndarray) -> ArrayGraph:
    """Ignores directions, repeated edges, and self-loops. Relabels the nodes."""
    edges = edges[edges[:, 0] != edges[:, 1]]
    labels, flat = np.unique(edges, return_inverse=True)
    n = len(labels)
    u, v = flat.reshape(-1, 2).astype(np.int64).T
    # Sorted by source, then target
    keys = np.unique(np.concatenate([u * n + v, v * n + u]))
    sources, targets = keys // n, (keys % n).astype(np.int32)
    degrees = np.bincount(sources, minlength=n)
    starts = np.concatenate([[0], np.cumsum(degrees)]).astype(np.int64)
    return ArrayGraph(starts, targets)


def load_graph(name: str) -> ArrayGraph:
    url, known_hash = DATASETS[name]
    path = pooch.retrieve(url=url, known_hash=known_hash, progressbar=True)

    if url.endswith(".zip"):
        with zipfile.ZipFile(path) as zfile:
            (edge_file,) = [x for x in zfile.namelist() if x.endswith("edges.csv")]
            with zfile.open(edge_file) as f:
                return make_graph(pd.read_csv(f, dtype=np.int64).to_numpy())

    edges = pd.read_csv(
        path, sep=r"\s+", comment="#", header=None, dtype=np.int64, compression="gzip"
    )
    return make_graph(edges.to_numpy())


def make_model(
    starts: np.ndarray,
    neighbors: np.ndarray,
    probs: np.ndarray,
    random_seed: int,
    payoffs: np.ndarray | None = None,
) -> IndependentCascadeModel:
    def convert(typecode: str, dtype: type, values: np.ndarray) -> array.array:
        return array.array(typecode, values.astype(dtype).tobytes())

    return IndependentCascadeModel(
        convert("I", np.uint32, starts[:-1]),
        convert("I", np.uint32, neighbors),
        activation_probs=convert("f", np.float32, probs),
        payoffs=None if payoffs is None else convert("f", np.float32, payoffs),
        rng=np.random.default_rng(random_seed),
    )


def get_partition(
    graph: ArrayGraph,
    random_seed: int,
    resolution: float = 1.0,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Returns the community of every node, and the modularity. By default, the weights of
    the edges are the activation probabilities.
    """
    if weights is None:
        weights = graph.out_probs
    edges = np.column_stack([graph.sources, graph.neighbors])
    partition = la.find_partition(
        ig.Graph(n=len(graph.starts) - 1, edges=edges, directed=True),
        la.RBConfigurationVertexPartition,
        weights=weights.tolist(),
        resolution_parameter=resolution,
        seed=random_seed,
    )
    quality = partition.quality() / weights.sum()
    return np.array(partition.membership, dtype=np.int32), quality


def get_cached_partition(
    graph: ArrayGraph,
    random_seed: int,
    resolution: float = 1.0,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Same as get_partition, but stores the result on disk. Also returns the time it took
    to compute the partition originally.
    """
    if weights is None:
        weights = graph.out_probs

    def compute() -> tuple[np.ndarray, float, float]:
        start_time = time.perf_counter()
        community, quality = get_partition(graph, random_seed, resolution, weights)
        return community, quality, time.perf_counter() - start_time

    key = hashlib.sha256(f"{version('leidenalg')} {random_seed} {resolution}".encode())
    for values in (graph.starts, graph.neighbors, weights):
        key.update(np.ascontiguousarray(values).tobytes())
    return get_or_compute("array_partitions", key.hexdigest(), compute)


def degree_discount(graph: ArrayGraph, budget: int) -> list[int]:
    degrees = graph.degrees
    scores = degrees.astype(np.float64)
    selected_neighbors = np.zeros(len(degrees), dtype=np.int64)
    is_seed = np.zeros(len(degrees), dtype=bool)
    # Entries are (negated score, node). Outdated ones are skipped.
    queue = [(-float(d), v) for v, d in enumerate(degrees)]
    heapq.heapify(queue)

    seeds: list[int] = []
    while len(seeds) < budget:
        score, node = heapq.heappop(queue)
        if is_seed[node] or -score != scores[node]:
            continue
        seeds.append(node)
        is_seed[node] = True

        for v in map(int, graph.neighbors[graph.starts[node] : graph.starts[node + 1]]):
            if is_seed[v]:
                continue
            selected_neighbors[v] += 1
            d, s = int(degrees[v]), int(selected_neighbors[v])
            scores[v] = d - 2 * s - (d - s) * s / d
            heapq.heappush(queue, (-float(scores[v]), v))

    return seeds


def community_im(
    graph: ArrayGraph,
    community: np.ndarray,
    budget: int,
    num_trials: int,
    random_seed: int,
    *,
    use_diffusion_degree: bool,
    num_threads: int = 1,
    gains: list[float] | None = None,
) -> tuple[float, list[float], list[int]]:
    """
    Returns the time for the diffusion degrees, the time until each seed, and the seeds.
    If gains is given, the estimated marginal gain of every seed is appended to it.
    The number of threads does not change the seeds, except for rounding errors.
    """
    start_time = time.perf_counter()
    payoffs = None
    if use_diffusion_degree:
        # TODO These payoffs never change, so nodes that several seeds reach are counted
        # several times. This hurts large budgets. See "Open ideas" in the README.
        payoffs = 1.0 + diffusion_degrees_csr(
            graph.starts, graph.neighbors, graph.out_probs, community
        )
    diffusion_degree_time = time.perf_counter() - start_time

    start_time = time.perf_counter()
    # Rename the nodes, so that every community is contiguous in memory. This is faster
    # for large networks. The order within each community, and thus the result, is the same.
    order = np.argsort(community, kind="stable")
    names = np.empty(len(order), dtype=np.int32)
    names[order] = np.arange(len(order), dtype=np.int32)

    degrees = graph.degrees[order]
    starts = np.concatenate([[0], np.cumsum(degrees)])
    positions = np.repeat(graph.starts[:-1][order] - starts[:-1], degrees)
    positions += np.arange(len(positions))
    sources = np.repeat(np.arange(len(order), dtype=np.int32), degrees)
    neighbors = names[graph.neighbors[positions]]

    community = community[order]
    inside = community[sources] == community[neighbors]
    inside_degrees = np.bincount(sources[inside], minlength=len(order))
    model = make_model(
        np.concatenate([[0], np.cumsum(inside_degrees)]),
        neighbors[inside],
        graph.out_probs[positions[inside]],
        random_seed,
        None if payoffs is None else payoffs[order],
    )
    boundaries = np.cumsum(np.bincount(community))[:-1]
    communities = [
        part.tolist() for part in np.split(np.arange(len(order)), boundaries)
    ]

    times, seeds = cim.select_nested_seeds(
        model,
        communities,
        budget,
        num_trials,
        1.0,
        start_time=start_time,
        labels=t.cast(list[int], order.tolist()),
        num_threads=num_threads,
        gains=gains,
    )
    return diffusion_degree_time, times, seeds


def celf(
    graph: ArrayGraph,
    budget: int,
    num_trials: int,
    random_seed: int,
    *,
    num_threads: int = 1,
) -> tuple[list[float], list[int]]:
    """Returns the time until each seed, and the seeds."""
    start_time = time.perf_counter()
    model = make_model(graph.starts, graph.neighbors, graph.out_probs, random_seed)
    # The whole network is a single community.
    return cim.select_nested_seeds(
        model,
        [list(range(len(graph.starts) - 1))],
        budget,
        num_trials,
        1.0,
        start_time=start_time,
        num_threads=num_threads,
    )


def get_budgets(
    num_nodes: int, budgets: list[int], fractions: list[float]
) -> list[int]:
    relative = {max(1, round(fraction * num_nodes)) for fraction in fractions}
    return sorted(relative.union(budgets))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=DATASETS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=[5, 20, 100, 200, 400]
    )
    parser.add_argument(
        "--budget-fractions",
        type=float,
        nargs="*",
        default=[0.001, 0.005, 0.01, 0.02, 0.05],
        help="Additional budgets, as fractions of the number of nodes.",
    )
    parser.add_argument(
        "--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS
    )
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=0.1)
    # These only make measurements that aren't timed faster.
    parser.add_argument("--evaluation-threads", type=int, default=1)
    # This does not change the seeds, but the runtimes can't be compared to other
    # algorithms, which use one thread.
    parser.add_argument("--selection-threads", type=int, default=1)
    args = parser.parse_args()

    compile_native()
    graph = load_graph(args.graph)
    args.budgets = get_budgets(
        len(graph.starts) - 1, args.budgets, args.budget_fractions
    )
    budget = max(args.budgets)
    eval_model = make_model(
        graph.starts, graph.neighbors, graph.out_probs, args.seed + 1
    )
    common: dict[str, t.Any] = {
        "graph": args.graph,
        "num_nodes": len(graph.starts) - 1,
        "num_edges": len(graph.neighbors),
        "weighting_scheme": "weighted_cascade",
    }
    print(common, flush=True)

    # Every algorithm is evaluated for every budget.
    progress: tldm[t.Any] = tldm(
        total=len(args.algorithms) * len(args.budgets), desc=args.graph
    )

    def evaluate(result: cim.ExperimentResult, budgets: list[int]) -> None:
        for k in budgets:
            influence, std_error = cim.evaluate_influence(
                eval_model, result.seeds[:k], num_threads=args.evaluation_threads
            )
            cim.write_benchmark_result(
                result, k, influence, std_error, args.seed, args.simulations
            )
            seconds = result.times_taken[k - 1] + result.partition_time_taken
            seconds += result.diffusion_degree_time_taken
            name = result.algorithm + "++" * result.use_diffusion_degree
            tldm.write(f"{name} k={k}: {influence:.1f} in {seconds:.1f}s")
            progress.update()

    if "degree" in args.algorithms:
        start_time = time.perf_counter()
        seeds = list(map(int, np.argsort(-graph.degrees, kind="stable")[:budget]))
        times = [time.perf_counter() - start_time] * budget
        evaluate(
            cim.ExperimentResult("degree", times, seeds=seeds, **common), args.budgets
        )

    if "degree-discount" in args.algorithms:
        start_time = time.perf_counter()
        seeds = degree_discount(graph, budget)
        times = [time.perf_counter() - start_time] * budget
        evaluate(
            cim.ExperimentResult("degree-discount", times, seeds=seeds, **common),
            args.budgets,
        )

    if "imm" in args.algorithms:
        for k in args.budgets:
            start_time = time.perf_counter()
            seeds = imm_csr(
                graph.starts,
                graph.neighbors,
                graph.in_probs,
                k,
                args.epsilon,
                random_seed=args.seed,
            )
            times = [time.perf_counter() - start_time] * k
            result = cim.ExperimentResult(
                "imm", times, seeds=seeds, imm_epsilon=args.epsilon, **common
            )
            evaluate(result, [k])

    if "celf" in args.algorithms:
        times, seeds = celf(
            graph,
            budget,
            args.simulations,
            args.seed,
            num_threads=args.selection_threads,
        )
        result = cim.ExperimentResult(
            "celf",
            times,
            seeds=seeds,
            marginal_gain_error=1.0,
            selection_threads=args.selection_threads,
            **common,
        )
        evaluate(result, args.budgets)

    if {"community-im", "community-im++"}.intersection(args.algorithms):
        community, quality, partition_time = get_cached_partition(graph, args.seed)
        crossing = int((community[graph.sources] != community[graph.neighbors]).sum())
        tldm.write(
            f"modularity={quality:.3f} crossing={crossing / len(graph.neighbors):.3f}"
        )

        for use_diffusion_degree in (False, True):
            if "community-im" + "++" * use_diffusion_degree not in args.algorithms:
                continue

            diffusion_degree_time, times, seeds = community_im(
                graph,
                community,
                budget,
                args.simulations,
                args.seed,
                use_diffusion_degree=use_diffusion_degree,
                num_threads=args.selection_threads,
            )
            result = cim.ExperimentResult(
                "community-im",
                times,
                seeds=seeds,
                use_diffusion_degree=use_diffusion_degree,
                partition_method="RBConfigurationVertexPartition",
                partition_time_taken=partition_time,
                diffusion_degree_time_taken=diffusion_degree_time,
                quality=quality,
                num_communities=int(community.max()) + 1,
                num_edges_removed=crossing,
                resolution_parameter=1.0,
                marginal_gain_error=1.0,
                selection_threads=args.selection_threads,
                **common,
            )
            evaluate(result, args.budgets)

    progress.close()


if __name__ == "__main__":
    main()
