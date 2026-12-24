"""
Experiments for budgeted generalized fractional influence maximization. Writes these files:

- metadata.json: settings and versions.
- curves.csv: every step of each algorithm, for each random draw of the parameters.
- summary.csv: mean lift at fixed budgets, and paired differences to the greedy algorithm.
- profits.csv: budgets selected by the stopping rule, for several prices.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
import typing as t

import networkx as nx
import numpy as np
import pandas as pd
import scipy.stats
from cynetdiff.models import ReverseReachableSets
from cynetdiff.utils import networkx_to_ic_model

from dataset_manager import get_graph
from gim_im import (
    AllocationStep,
    LiftCurve,
    Responses,
    compute_lift_curve,
    gim_degree_discount,
    gim_greedy,
    select_budget,
)

RANDOM_SEED = 12345

GRAPHS = ["facebook", "wikipedia", "deezer", "epinions1", "dblp"]
A_VALS = (1.0, 0.5)
B_VALS = (0.2, 0.0)
W_VALS = (1.0, 0.5)

PRICES = (0.5, 1.0, 2.0, 5.0, 10.0)
COST_PER_UNIT = 80.0

GREEDY = "greedy"


def set_weights_and_labels(
    w_vals: tuple[float, ...],
    a_vals: tuple[float, ...],
    b_vals: tuple[float, ...],
    graph: nx.DiGraph,
    seed: int,
) -> None:
    """
    Randomly assigns weights and labels to the nodes of the graph.
    The weights are assigned from the given weight values, and the labels
    are assigned from the given a and b values.
    """

    # Set the random seed for reproducibility
    random.seed(seed)

    # Assign weights and labels to nodes
    for _, data in graph.nodes(data=True):
        data["w"] = random.choice(w_vals)
        data["a"] = random.choice(a_vals)
        data["b"] = random.choice(b_vals)


def mean_and_error(values: t.Sequence[float]) -> tuple[float, float]:
    """The mean, and half of the width of its 95% confidence interval."""
    if len(values) < 2:
        return float(np.mean(values)), float("nan")
    quantile = scipy.stats.t.ppf(0.975, len(values) - 1)
    return float(np.mean(values)), float(quantile * scipy.stats.sem(values))


def run_graph(
    graph: nx.DiGraph,
    *,
    budget: float,
    num_draws: int,
    selection_sets: int,
    evaluation_sets: int,
    num_threads: int,
    random_seed: int = RANDOM_SEED,
) -> tuple[list[dict[str, t.Any]], list[dict[str, t.Any]], list[dict[str, t.Any]]]:
    """Returns the rows of the curves, summary and profits."""

    selection_rng, evaluation_rng = np.random.default_rng(random_seed).spawn(2)
    selection_model, _ = networkx_to_ic_model(graph, rng=selection_rng)
    evaluation_model, _ = networkx_to_ic_model(graph, rng=evaluation_rng)

    start_time = time.perf_counter()
    selection = ReverseReachableSets(
        selection_model, selection_sets, num_threads=num_threads
    )
    sampling_time = time.perf_counter() - start_time
    evaluation = ReverseReachableSets(
        evaluation_model, evaluation_sets, num_threads=num_threads
    )

    curve_rows: list[dict[str, t.Any]] = []
    profit_rows: list[dict[str, t.Any]] = []
    curves: dict[str, list[LiftCurve]] = {}

    for draw in range(num_draws):
        # The first draw uses the parameters of the original experiments.
        set_weights_and_labels(W_VALS, A_VALS, B_VALS, graph, random_seed + draw)
        responses = Responses.from_graph(graph)

        # Time before the first step that does not depend on the parameters, and the steps
        results: dict[str, tuple[float, list[AllocationStep]]] = {
            GREEDY: (
                sampling_time,
                gim_greedy(selection, responses, budget, num_threads=num_threads),
            ),
            "greedy-ignore-baseline": (
                sampling_time,
                gim_greedy(
                    selection,
                    responses,
                    budget,
                    ignore_baseline=True,
                    num_threads=num_threads,
                ),
            ),
            "degree-discount": (0.0, gim_degree_discount(graph, responses, budget)),
        }

        for algorithm, (setup_time, steps) in results.items():
            curve = compute_lift_curve(
                evaluation, responses, steps, num_threads=num_threads
            )
            curves.setdefault(algorithm, []).append(curve)

            for step, lift in zip(steps, curve.lifts[1:], strict=True):
                curve_rows.append(
                    {
                        "graph": graph.name,
                        "draw": draw,
                        "algorithm": algorithm,
                        "node": step.node,
                        "discount": step.discount,
                        "budget": step.budget,
                        "lift": float(lift),
                        "baseline influence": curve.baseline_influence,
                        "selection rate": step.rate,
                        "sampling time": setup_time,
                        "selection time": step.time_taken,
                    }
                )

        steps, curve = results[GREEDY][1], curves[GREEDY][-1]
        for price in PRICES:
            chosen = select_budget(steps, price, COST_PER_UNIT)
            profits = price * curve.lifts - COST_PER_UNIT * curve.budgets
            profit_rows.append(
                {
                    "graph": graph.name,
                    "draw": draw,
                    "price": price,
                    "cost": COST_PER_UNIT,
                    "budget": chosen,
                    "at max budget": chosen >= steps[-1].budget,
                    "profit": price * float(curve.lift_at(chosen))
                    - COST_PER_UNIT * chosen,
                    # The profit is piecewise linear, so this is the best of all budgets.
                    "best profit": float(profits.max()),
                }
            )

    summary_rows = []
    for algorithm, algorithm_curves in curves.items():
        for grid_budget in np.arange(1.0, budget + 0.5):
            lifts = [float(c.lift_at(grid_budget)) for c in algorithm_curves]
            greedy_lifts = [float(c.lift_at(grid_budget)) for c in curves[GREEDY]]
            mean, error = mean_and_error(lifts)
            diff, diff_error = mean_and_error(
                [g - x for g, x in zip(greedy_lifts, lifts, strict=True)]
            )
            summary_rows.append(
                {
                    "graph": graph.name,
                    "algorithm": algorithm,
                    "budget": grid_budget,
                    "lift": mean,
                    "lift error": error,
                    "greedy advantage": diff,
                    "greedy advantage error": diff_error,
                }
            )

    return curve_rows, summary_rows, profit_rows


def get_metadata(args: argparse.Namespace) -> dict[str, t.Any]:
    def git(*command: str) -> str:
        return subprocess.run(
            ["git", *command],
            capture_output=True,
            text=True,
            check=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip()

    return {
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted changes": bool(git("status", "--porcelain")),
        "cynetdiff": importlib.metadata.version("cynetdiff"),
        "python": platform.python_version(),
        "machine": platform.platform(),
        "a": A_VALS,
        "b": B_VALS,
        "w": W_VALS,
        "settings": vars(args),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", nargs="+", default=GRAPHS)
    parser.add_argument("--budget", type=float, default=50.0)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--selection-sets", type=int, default=4_000_000)
    parser.add_argument("--evaluation-sets", type=int, default=4_000_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--output", required=True, help="Folder for the results, must not exist."
    )
    args = parser.parse_args()

    os.makedirs(args.output)
    with open(os.path.join(args.output, "metadata.json"), "w") as f:
        json.dump(get_metadata(args), f, indent=2)

    all_rows: tuple[list[dict[str, t.Any]], ...] = ([], [], [])

    for name in args.graphs:
        start_time = time.perf_counter()
        graph_rows = run_graph(
            get_graph(name),
            budget=args.budget,
            num_draws=args.draws,
            selection_sets=args.selection_sets,
            evaluation_sets=args.evaluation_sets,
            num_threads=args.threads,
            random_seed=args.seed,
        )
        print(f"Finished {name} in {time.perf_counter() - start_time:.1f} s")

        # Write after every graph, so an interrupted run keeps the finished ones.
        for rows, new_rows, file_name in zip(
            all_rows, graph_rows, ("curves", "summary", "profits"), strict=True
        ):
            rows.extend(new_rows)
            pd.DataFrame(rows).to_csv(
                os.path.join(args.output, f"{file_name}.csv"), index=False
            )


if __name__ == "__main__":
    main()
