"""
Main file for running community IM experiments
"""

import heapq
import itertools as it
import json
import os
import time
import typing as t
from collections import defaultdict
from dataclasses import dataclass
from typing import assert_never

import igraph as ig
import leidenalg as la
import networkx as nx
import numpy as np
from cynetdiff.models import IncrementalSimulator, IndependentCascadeModel
from cynetdiff.utils import networkx_to_ic_model
from depqdict import DepqDict
from tldm import tldm, trange

import dataset_manager as dm
from experiment_cache import get_or_compute
from native import compile_native, imm

DictPartition = dict[int, list[int]]
PartitionMethod = t.Literal["RBConfigurationVertexPartition", "CPMVertexPartition"]

RESULT_FILE_NAME = "benchmark_result.json"
RANDOM_SEED_DEFAULT = 12345

# Largest number of nodes that CELF updates with the same simulations.
MAX_CELF_BATCH_SIZE = 256

# CELF only uses several threads if there are at least this many nodes.
MIN_NODES_FOR_THREADS = 1000


@dataclass
class ExperimentResult:
    algorithm: str
    times_taken: list[float]
    graph: str
    num_nodes: int
    num_edges: int
    weighting_scheme: str
    seeds: list[int]
    marginal_gain_error: float | None = None
    use_diffusion_degree: bool = False
    partition_method: PartitionMethod | None = None
    partition_time_taken: float = 0.0
    diffusion_degree_time_taken: float = 0.0
    quality: float | None = None
    num_communities: int | None = None
    num_edges_removed: int = 0
    resolution_parameter: float | None = None
    imm_epsilon: float | None = None
    selection_threads: int = 1


def write_benchmark_result(
    result: ExperimentResult,
    budget: int,
    influence: float,
    influence_std_error: float,
    random_seed: int,
    num_samples: int,
) -> None:
    time_taken = result.times_taken[budget - 1] + result.partition_time_taken

    if result.use_diffusion_degree:
        time_taken += result.diffusion_degree_time_taken

    # Create file if it doesn't already exist
    if not os.path.exists(RESULT_FILE_NAME):
        with open(RESULT_FILE_NAME, "w") as f:
            json.dump({"results": []}, f)

    # Read file and append results
    with open(RESULT_FILE_NAME, "r") as f:
        data = json.load(f)

    result_dict = {
        "graph": result.graph,
        "num nodes": result.num_nodes,
        "num edges": result.num_edges,
        "algorithm": result.algorithm,
        "time taken": time_taken,
        "partition time": result.partition_time_taken,
        "diffusion degree time": result.diffusion_degree_time_taken,
        "influence": influence,
        "influence std error": influence_std_error,
        "random seed": random_seed,
        "selection simulations": num_samples,
        "budget": budget,
        "weighting scheme": result.weighting_scheme,
        "use diffusion degree": result.use_diffusion_degree,
        "marginal gain error": result.marginal_gain_error,
        "quality": result.quality,
        "partition method": result.partition_method,
        "resolution parameter": result.resolution_parameter,
        "num communities": result.num_communities,
        "num edges removed": result.num_edges_removed,
        "imm epsilon": result.imm_epsilon,
        "selection threads": result.selection_threads,
    }

    data["results"].append(result_dict)

    with open(RESULT_FILE_NAME, "w") as f:
        json.dump(data, f, indent=4)


def get_partition(
    graph: nx.DiGraph,
    partition_method: PartitionMethod,
    resolution_parameter: float | None,
    *,
    random_seed: int = 12345,
) -> tuple[float, DictPartition, dict[int, int], float]:
    """ """
    partition_name = f"{graph.name}_{graph.weighting_scheme}_{partition_method}_{resolution_parameter}_{random_seed}"

    def compute() -> tuple[float, DictPartition, dict[int, int], float]:
        tldm.write(f"Computing partition {partition_method}")

        start_time = time.perf_counter()

        igraph_graph = ig.Graph.from_networkx(graph)

        # https://leidenalg.readthedocs.io/en/latest/reference.html
        if partition_method == "RBConfigurationVertexPartition":
            partition_method_class = la.RBConfigurationVertexPartition
        elif partition_method == "CPMVertexPartition":
            partition_method_class = la.CPMVertexPartition
        else:
            assert_never(partition_method)

        partition = la.find_partition(
            igraph_graph,
            partition_method_class,
            weights="activation_prob",
            resolution_parameter=resolution_parameter,
            seed=random_seed,
        )

        quality = partition.quality()

        # Compute partition and reversal
        result = {}
        rev_dict = {}

        for i, part in enumerate(partition):
            result[i] = part

            for vtx in part:
                rev_dict[vtx] = i

        end_time = time.perf_counter()

        # Assemble into tuple and cache
        return (
            end_time - start_time,
            result,
            rev_dict,
            quality,
        )

    return get_or_compute("partitions", partition_name, compute)


def add_diffusion_degree_payoffs(
    graph: nx.DiGraph, rev_partition_dict: dict[int, int]
) -> nx.DiGraph:
    """
    Returns a graph with inter-community edges removed and payoffs set to be
    the community aware diffusion degree.
    """
    # Next, remove inter-community edges from graph
    # NOTE this is a shallow copy, and that should be ok.
    graph_only_community_edges = nx.subgraph_view(
        graph,
        filter_edge=lambda u, v: rev_partition_dict[u] == rev_partition_dict[v],
    ).copy(as_view=False)

    # Plain dictionaries are much faster than networkx views here.
    out_probs = {
        node: {
            neighbor: data["activation_prob"] for neighbor, data in adjacency.items()
        }
        for node, adjacency in graph.adjacency()
    }

    nodes: list[int] = list(graph)

    for start_node in tldm(nodes, desc="Computing payoffs", leave=False):
        community = rev_partition_dict[start_node]
        route_proba_dict: defaultdict[int, float] = defaultdict(lambda: 1.0)

        # Only follow paths that stay outside of the community after leaving
        # start_node. Nodes inside the community are already accounted for by
        # the simulations within that community.
        for neighbor, first_prob in out_probs[start_node].items():
            if rev_partition_dict[neighbor] == community:
                continue

            route_proba_dict[neighbor] *= 1.0 - first_prob

            for second_neighbor, second_prob in out_probs[neighbor].items():
                if rev_partition_dict[second_neighbor] != community:
                    route_proba_dict[second_neighbor] *= 1.0 - first_prob * second_prob

        node_score = sum(1.0 - route_prod for route_prod in route_proba_dict.values())

        assert node_score >= 0.0

        # Add 1.0 to account for node itself.
        graph_only_community_edges.nodes[start_node]["payoff"] = node_score + 1.0
        assert graph_only_community_edges.nodes[start_node]["payoff"] >= 1.0

    return graph_only_community_edges


def get_graph_with_diffusion_degree_payoffs(
    graph: nx.DiGraph,
    partition_method: PartitionMethod,
    resolution_parameter: float | None,
    rev_partition_dict: dict[int, int],
    *,
    random_seed: int = RANDOM_SEED_DEFAULT,
) -> tuple[float, nx.DiGraph]:
    """
    Returns a graph with inter-community edges removed and payoffs set to be
    the community aware diffusion degree.
    """

    cache_entry_name = f"{graph.name}_{graph.weighting_scheme}_{partition_method}_{resolution_parameter}_{random_seed}"

    def compute() -> tuple[float, nx.DiGraph]:
        tldm.write("Computing community aware diffusion degree")
        start_time = time.perf_counter()

        graph_only_community_edges = add_diffusion_degree_payoffs(
            graph, rev_partition_dict
        )
        end_time = time.perf_counter()
        return end_time - start_time, graph_only_community_edges

    return get_or_compute("diffusion_degrees", cache_entry_name, compute)


def celf(
    simulator: IncrementalSimulator,
    max_budget: int,
    nodes: list[int],
    marginal_gain_error: float,
    *,
    show_progress: bool = False,
    num_threads: int = 1,
) -> t.Generator[tuple[float, int], None, None]:
    """
    Selects seeds from the given nodes, and adds them to the simulator. Its other seeds must
    not be able to influence these nodes.

    marginal_gain_error: The amount of slack allowed in the computation of marginal gain.
    Potentially introduces some small error, but likely worth the runtime gains.

    num_threads: Does not change the result, except for rounding errors.

    Yields (negated marginal gain, node) pairs in the order nodes are selected.
    Code adapted from this blog post:
    https://hautahi.com/im_greedycelf
    """

    if marginal_gain_error < 1.0:
        raise ValueError(
            f"Invalid marg_gain_error {marginal_gain_error}, must be at least 1.0."
        )

    # Starting threads takes longer than the simulations in a small community.
    if len(nodes) < MIN_NODES_FOR_THREADS:
        num_threads = 1

    # First, compute the influence of every node on its own. Entries are
    # (negated gain, node, size of the seed set the gain was computed against).
    gains = simulator.compute_gains(nodes, num_threads=num_threads)
    marg_gain = [(-gain, node, 0) for gain, node in zip(gains, nodes, strict=True)]
    heapq.heapify(marg_gain)

    max_budget = min(max_budget, len(marg_gain))
    budget_iterator = (
        trange(max_budget, desc="Selecting seeds", leave=False)
        if show_progress
        else range(max_budget)
    )

    for num_seeds in budget_iterator:
        batch_size = 1

        while True:
            # If the first gain is current, by submodularity every other (possibly
            # stale) gain is an upper bound, so this node is the greedy choice.
            if marg_gain[0][2] == num_seeds:
                neg_mg, current_node, _ = heapq.heappop(marg_gain)
                break

            # Update several nodes at once, which is faster than separate calls. Double
            # the number of nodes every time, since usually only a few need to be updated.
            batch: list[int] = []
            while (
                marg_gain and len(batch) < batch_size and marg_gain[0][2] != num_seeds
            ):
                batch.append(heapq.heappop(marg_gain)[1])
            batch_size = min(2 * batch_size, MAX_CELF_BATCH_SIZE)

            gains = simulator.compute_gains(batch, num_threads=num_threads)
            neg_mg, current_node = min(zip((-gain for gain in gains), batch))

            for gain, node in zip(gains, batch, strict=True):
                if node != current_node:
                    heapq.heappush(marg_gain, (-gain, node, num_seeds))

            # Accept early if within the allowed slack of the best remaining bound.
            if not marg_gain or neg_mg * marginal_gain_error <= marg_gain[0][0]:
                break

            heapq.heappush(marg_gain, (neg_mg, current_node, num_seeds))

        yield neg_mg, current_node

        # Only needed to select another seed
        simulator.add_seed(current_node, num_threads=num_threads)


def get_nested_solutions(
    graph_only_community_edges: nx.DiGraph,
    partition: DictPartition,
    budget: int,
    num_trials: int,
    marginal_gain_error: float,
    *,
    random_seed: int = RANDOM_SEED_DEFAULT,
) -> tuple[list[float], list[int]]:
    """
    Given the graph with only community edges (no edges across communities),
    a partition of the vertices in each community, a budget, and a dictionary
    of additional vertex weights.

    Returns a list of iterators of the marginal gains in each community, in increasing
    order for each community.
    """

    start_time = time.perf_counter()
    model, _ = networkx_to_ic_model(
        graph_only_community_edges, rng=np.random.default_rng(random_seed)
    )
    return select_nested_seeds(
        model,
        list(partition.values()),
        budget,
        num_trials,
        marginal_gain_error,
        start_time=start_time,
    )


def select_nested_seeds(
    model: IndependentCascadeModel,
    communities: list[list[int]],
    budget: int,
    num_trials: int,
    marginal_gain_error: float,
    *,
    start_time: float,
    labels: list[int] | None = None,
    num_threads: int = 1,
    gains: list[float] | None = None,
) -> tuple[list[float], list[int]]:
    """
    Greedily selects seeds in all communities, for a model without edges between them.
    If the nodes of the model have been renamed, labels contains their original names.
    Returns the time since start_time for every seed, and the seeds. If gains is given,
    the estimated marginal gain of every seed is appended to it.
    """

    def select_in_community(community: list[int]) -> t.Iterator[tuple[float, int]]:
        for gain, node in celf(
            simulator,
            budget,
            community,
            marginal_gain_error,
            num_threads=num_threads,
        ):
            # Rename nodes before merging, since ties are broken by name.
            yield gain, node if labels is None else labels[node]

    # Communities can share a simulator, as their seeds do not influence each other.
    simulator = IncrementalSimulator(model, num_trials)

    # TODO maybe get rid of the stuff from the small communities?
    marg_gain_lists = [select_in_community(community) for community in communities]

    # Lazily merge the communities, always taking the largest marginal gain.
    nodes_iterable = heapq.merge(*marg_gain_lists)

    seeds: list[int] = []
    times: list[float] = []

    for _ in trange(budget, desc="Selecting seeds", leave=False):
        next_node_pair = next(nodes_iterable, None)  # type: ignore[call-overload]

        if next_node_pair is None:
            break  # Exit early if no more nodes.

        end_time = time.perf_counter()

        seeds.append(next_node_pair[1])
        times.append(end_time - start_time)
        if gains is not None:
            gains.append(-next_node_pair[0])

    assert len(seeds) == budget

    return times, seeds


def community_im_runner(
    graph: nx.DiGraph,
    budget: int,
    marginal_gain_error: float,
    partition_method: PartitionMethod,
    resolution_parameter: float | None,
    use_diffusion_degree: bool,
    num_trials: int,
    *,
    random_seed: int = 12345,
) -> ExperimentResult:
    partition_time_taken, parts, rev_partition_dict, quality = get_partition(
        graph, partition_method, resolution_parameter, random_seed=random_seed
    )

    # Compute diffusion degree heuristic if necessary

    if use_diffusion_degree:
        diffusion_degree_time_taken, graph_only_community_edges = (
            get_graph_with_diffusion_degree_payoffs(
                graph,
                partition_method,
                resolution_parameter,
                rev_partition_dict,
                random_seed=random_seed,
            )
        )
    else:
        diffusion_degree_time_taken = 0.0
        graph_only_community_edges = nx.subgraph_view(
            graph,
            filter_edge=lambda u, v: rev_partition_dict[u] == rev_partition_dict[v],
        )

    # Now that we have the dict with weights, do influence max using these weights on each
    # community separately.

    times_taken, seeds = get_nested_solutions(
        graph_only_community_edges,
        parts,
        budget,
        num_trials,
        marginal_gain_error,
        random_seed=random_seed,
    )

    return ExperimentResult(
        algorithm="community-im",
        times_taken=times_taken,
        partition_time_taken=partition_time_taken,
        diffusion_degree_time_taken=diffusion_degree_time_taken,
        graph=graph.name,
        num_nodes=graph.number_of_nodes(),
        num_edges=graph.number_of_edges(),
        weighting_scheme=graph.weighting_scheme,
        marginal_gain_error=marginal_gain_error,
        partition_method=partition_method,
        use_diffusion_degree=use_diffusion_degree,
        seeds=seeds,
        quality=quality,
        num_communities=len(parts),
        num_edges_removed=graph.number_of_edges()
        - graph_only_community_edges.number_of_edges(),
        resolution_parameter=resolution_parameter,
    )


def celf_runner(
    graph: nx.DiGraph,
    budget: int,
    marginal_gain_error: float,
    num_trials: int,
    *,
    random_seed: int = RANDOM_SEED_DEFAULT,
) -> ExperimentResult:
    start_time = time.perf_counter()
    model, _ = networkx_to_ic_model(graph, rng=np.random.default_rng(random_seed))

    times_taken = []
    seeds = []

    celf_iter = celf(
        IncrementalSimulator(model, num_trials),
        budget,
        list(graph.nodes()),
        marginal_gain_error=marginal_gain_error,
        show_progress=True,
    )

    for _, seed in celf_iter:
        end_time = time.perf_counter()

        seeds.append(seed)
        times_taken.append(end_time - start_time)

    assert len(seeds) == budget

    return ExperimentResult(
        algorithm="celf",
        times_taken=times_taken,
        graph=graph.name,
        num_nodes=graph.number_of_nodes(),
        num_edges=graph.number_of_edges(),
        weighting_scheme=graph.weighting_scheme,
        marginal_gain_error=marginal_gain_error,
        seeds=seeds,
    )


def degree_runner(
    graph: nx.DiGraph,
    budget: int,
) -> ExperimentResult:
    start_time = time.perf_counter()

    # Highest out-degree first
    seeds = heapq.nlargest(budget, graph.nodes(), key=graph.out_degree)
    times_taken = [time.perf_counter() - start_time] * len(seeds)

    assert len(seeds) == budget

    return ExperimentResult(
        algorithm="degree",
        times_taken=times_taken,
        graph=graph.name,
        num_nodes=graph.number_of_nodes(),
        num_edges=graph.number_of_edges(),
        weighting_scheme=graph.weighting_scheme,
        seeds=seeds,
    )


def degree_discount_runner(
    graph: nx.DiGraph,
    budget: int,
) -> ExperimentResult:
    start_time = time.perf_counter()

    # Initialize data structures
    t_dict: defaultdict[int, int] = defaultdict(int)
    best_node_dict: DepqDict[int, float] = DepqDict()

    for node, out_degree in graph.out_degree():
        best_node_dict[node] = out_degree

    seeds = []
    times_taken = []

    for i in range(budget):
        node, _ = best_node_dict.pop_max_item()
        end_time = time.perf_counter()

        seeds.append(node)
        times_taken.append(end_time - start_time)

        if i == budget - 1:
            break

        for v in graph.neighbors(node):
            if v not in best_node_dict:
                continue

            t_dict[v] += 1

            d_v = graph.out_degree(v)
            t_v = t_dict[v]

            best_node_dict[v] = (
                d_v - 2 * t_v - (d_v - t_v) * t_v * graph[node][v]["activation_prob"]
            )

    assert len(seeds) == budget

    return ExperimentResult(
        algorithm="degree-discount",
        times_taken=times_taken,
        graph=graph.name,
        num_nodes=graph.number_of_nodes(),
        num_edges=graph.number_of_edges(),
        weighting_scheme=graph.weighting_scheme,
        seeds=seeds,
    )


def imm_runner(
    graph: nx.DiGraph,
    budget: int,
    epsilon: float,
    *,
    random_seed: int = RANDOM_SEED_DEFAULT,
) -> ExperimentResult:
    """
    The number of samples that IMM uses depends on the budget. So unlike the results of
    the other algorithms, this one is only valid for the given budget.
    """
    compile_native()

    start_time = time.perf_counter()
    seeds = imm(graph, budget, epsilon, random_seed=random_seed)
    end_time = time.perf_counter()

    return ExperimentResult(
        algorithm="imm",
        times_taken=[end_time - start_time] * budget,
        graph=graph.name,
        num_nodes=graph.number_of_nodes(),
        num_edges=graph.number_of_edges(),
        weighting_scheme=graph.weighting_scheme,
        seeds=seeds,
        imm_epsilon=epsilon,
    )


def evaluate_influence(
    model: IndependentCascadeModel,
    seeds: list[int],
    *,
    num_batches: int = 40,
    batch_size: int = 250,
    num_threads: int = 1,
) -> tuple[float, float]:
    """
    Returns the mean influence and its Monte Carlo standard error, estimated from
    the spread between batches.
    """
    batches = [
        model.compute_marginal_gains(
            seeds, [], num_trials=batch_size, num_threads=num_threads
        )[0]
        for _ in range(num_batches)
    ]
    return float(np.mean(batches)), float(np.std(batches, ddof=1) / num_batches**0.5)


def main() -> None:
    """
    Method used in experiments consists of three steps.

    1. Get graph and split into communities.
    2. Run greedy selection algorithm on each community
    3. Use progressive budgeting to obtain the final solution.
    """

    with open("benchmark_configs/community_im_settings.json") as f:
        settings_dict = json.load(f)

    budgets = sorted(settings_dict["budgets"])
    max_budget = budgets[-1]
    random_seeds = settings_dict.get("random_seeds", [RANDOM_SEED_DEFAULT])
    skip_celf = settings_dict.get("skip_celf", False)

    experiments = list(
        it.product(
            settings_dict["graphs"], settings_dict["weighting_schemes"], random_seeds
        )
    )

    # Two degree-based algorithms, IMM, the variants of Community-IM, and CELF
    num_algorithms = 2 + len(settings_dict["imm_epsilons"]) * len(budgets)
    num_algorithms += (
        len(settings_dict["marginal_gain_errors"])
        * len(settings_dict["num_samples"])
        * (
            len(settings_dict["use_diffusion_degree"])
            * len(settings_dict["partitioning_methods"])
            + (not skip_celf)
        )
    )
    progress: tldm[t.Any] = tldm(
        total=len(experiments) * num_algorithms, desc="All experiments"
    )

    for graph_name, weighting_scheme, random_seed in experiments:
        graph = dm.get_graph(graph_name, weighting_scheme, random_seed=random_seed)
        eval_model, _ = networkx_to_ic_model(
            graph, rng=np.random.default_rng(random_seed + 1)
        )

        def evaluate(
            result: ExperimentResult,
            num_samples: int = 0,
            result_budgets: list[int] = budgets,
        ) -> None:
            """Write results as they are found, so partial runs are still usable."""
            for budget in result_budgets:
                influence, std_error = evaluate_influence(
                    eval_model, result.seeds[:budget]
                )
                write_benchmark_result(
                    result, budget, influence, std_error, random_seed, num_samples
                )
            progress.update()

        progress.set_postfix_str(
            f"{graph_name}, {weighting_scheme}, seed {random_seed}"
        )
        evaluate(degree_runner(graph, max_budget))
        evaluate(degree_discount_runner(graph, max_budget))

        for epsilon, budget in it.product(settings_dict["imm_epsilons"], budgets):
            imm_result = imm_runner(graph, budget, epsilon, random_seed=random_seed)
            evaluate(imm_result, result_budgets=[budget])

        for marginal_gain_error, num_samples in it.product(
            settings_dict["marginal_gain_errors"], settings_dict["num_samples"]
        ):
            for use_diffusion_degree, partitioning_method in it.product(
                settings_dict["use_diffusion_degree"],
                settings_dict["partitioning_methods"],
            ):
                community_im_result = community_im_runner(
                    graph,
                    max_budget,
                    marginal_gain_error,
                    partitioning_method["partitioning_algorithm"],
                    partitioning_method.get("resolution_parameter"),
                    use_diffusion_degree,
                    num_samples,
                    random_seed=random_seed,
                )
                evaluate(community_im_result, num_samples)

            if not skip_celf:
                celf_result = celf_runner(
                    graph,
                    max_budget,
                    marginal_gain_error,
                    num_samples,
                    random_seed=random_seed,
                )
                evaluate(celf_result, num_samples)

    progress.close()


if __name__ == "__main__":
    main()
