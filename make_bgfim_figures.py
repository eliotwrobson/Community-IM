"""
Writes the figures and tables of the BGFIM paper.

The results can be divided into any number of folders written by gim_main.py and
gim_extensions.py. Runtimes are from a separate run of gim_main.py, because they are only
reliable if nothing else is running.

Usage: uv run python make_bgfim_figures.py OUTPUT --timing FOLDER ... --results FOLDER ...
"""

import argparse
import json
import os

import pandas as pd

from gim_main import mean_and_error

GRAPHS = {
    "wikipedia": "Wikipedia",
    "facebook": "Facebook",
    "deezer": "Deezer",
    "epinions1": "Epinions",
    "dblp": "DBLP",
}
ALGORITHMS = {
    "greedy": ("Generalized Discrete Greedy", "blue!70!black, mark=*"),
    "greedy-ignore-baseline": (
        "Greedy ignoring baseline adoption",
        "orange!90!black, mark=triangle*",
    ),
    "degree-discount": ("Generalized Degree Discount", "gray, mark=square*"),
}
PRICES = (0.5, 1.0, 2.0, 5.0)
SHAPE_BASELINES = {
    "continuous-greedy": "Continuous greedy",
    "coordinate-descent": "Coordinate descent",
    "unified-discount": "Unified discount",
    "full-discounts": "Full incentives only",
    "classical-im": "Classical IM",
    "degree-discount": "Degree discount",
    "uniform": "Uniform",
}
REGIMES = {
    "b=0": r"$b_v=0$",
    "b=0.05": r"$b_v\in\{0,0.05\}$",
    "b=0.2": r"$b_v\in\{0,0.2\}$",
    "b=0.5": r"$b_v\in\{0,0.5\}$",
    "popular adopt": "Popular users adopt",
    "communities b=0.2": r"Communities adopt, $b_v=0.2$",
    "communities b=0.5": r"Communities adopt, $b_v=0.5$",
    "cost by degree": "Costs increase with degree",
    "communities b=0.5, cost by degree": r"Communities, $b_v=0.5$, and costs",
}


def lift_plot(summary: pd.DataFrame, graph: str) -> str:
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[height=4.6cm, width=8cm, xlabel={Budget}, ylabel={Lift}, xmin=0, xmax=51.5,",
        r"grid=major, ymin=0, legend style={at={(0.5,1.03)}, anchor=south, font=\small},",
        r"legend cell align={left}]",
    ]
    for algorithm, (label, style) in ALGORITHMS.items():
        rows = summary[(summary.graph == graph) & (summary.algorithm == algorithm)]
        lines += [
            rf"\addplot+[{style}, mark size=1.5pt, mark options={{solid}},",
            r"error bars/.cd, y dir=both, y explicit]",
            r"table[x=x, y=y, y error=e, row sep=\\] {",
            r"x y e\\",
            r"0 0 0\\",
        ]
        lines += [
            rf"{row['budget']:g} {row['lift']:.2f} {row['lift error']:.2f}\\"
            for _, row in rows.sort_values("budget").iterrows()
            if row["budget"] % 5 == 0
        ]
        lines += ["};", rf"\addlegendentry{{{label}}}"]
    lines += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(lines) + "\n"


def lift_table(summary: pd.DataFrame, curves: pd.DataFrame, budget: float) -> str:
    """Rows of the lift at the given budget."""
    lines = []
    for graph, name in GRAPHS.items():
        rows = summary[(summary.budget == budget) & (summary.graph == graph)].set_index(
            "algorithm"
        )
        baseline = (
            curves[curves.graph == graph].groupby("draw")["baseline influence"].first()
        )
        greedy = rows.loc["greedy"]
        cells = [
            name,
            f"{baseline.mean():,.0f}",
            f"${greedy['lift']:.1f} \\pm {greedy['lift error']:.1f}$",
        ]
        for algorithm in ("greedy-ignore-baseline", "degree-discount"):
            row = rows.loc[algorithm]
            cells.append(
                f"${row['greedy advantage']:.1f} \\pm "
                f"{row['greedy advantage error']:.1f}$"
            )
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def runtime_table(curves: pd.DataFrame) -> str:
    """Rows of the mean seconds to spend the whole budget."""
    totals = (
        curves.groupby(["graph", "algorithm", "draw"])[
            ["sampling time", "selection time"]
        ]
        .last()
        .groupby(["graph", "algorithm"])
        .mean()
    )
    lines = []
    # The largest network is only used to measure the runtime.
    for graph, name in {**GRAPHS, "youtube": "YouTube"}.items():
        greedy = totals.loc[graph].loc["greedy"]
        degree = totals.loc[graph].loc["degree-discount"]
        lines.append(
            f"{name} & {greedy['sampling time']:.2f} & {greedy['selection time']:.2f}"
            f" & {degree['selection time']:.2f} \\\\"
        )
    return "\n".join(lines) + "\n"


def profit_table(profits: pd.DataFrame) -> str:
    """Rows of the mean budget and profit for each price."""
    means = profits.groupby(["graph", "price"])[["budget", "profit"]].mean()
    lines = []
    for graph, name in GRAPHS.items():
        cells = [name]
        for price in PRICES:
            row = means.loc[graph].loc[price]
            cells += [f"{row['budget']:.2f}", f"{row['profit']:,.1f}"]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def percentages(rows: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Lift of each algorithm in percent of the reference, with one row for each draw."""
    lifts = rows.pivot(index="draw", columns="algorithm", values="lift")
    return 100.0 * lifts.div(lifts[reference], axis=0)


def shapes_table(shapes: pd.DataFrame, population: str) -> str:
    """The lift of the envelope greedy algorithm, and the others in percent of it."""
    columns = {
        graph: shapes[(shapes.graph == graph) & (shapes.population == population)]
        for graph in GRAPHS
    }
    cells = [
        f"{rows[rows.algorithm == 'envelope-greedy'].lift.mean():.1f}"
        for rows in columns.values()
    ]
    lines = ["Envelope Greedy (lift) & " + " & ".join(cells) + r" \\", r"\midrule"]
    relative = {
        graph: percentages(rows, "envelope-greedy") for graph, rows in columns.items()
    }
    for algorithm, label in SHAPE_BASELINES.items():
        cells = []
        for table in relative.values():
            mean, error = mean_and_error(table[algorithm].tolist())
            cells.append(f"${mean:.1f} \\pm {error:.1f}$")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def regimes_table(regimes: pd.DataFrame) -> str:
    """Percentage of the lift that is lost by ignoring baseline adoption."""
    lines = []
    for regime, label in REGIMES.items():
        cells = []
        for graph in GRAPHS:
            rows = regimes[(regimes.graph == graph) & (regimes.regime == regime)]
            table = percentages(rows, "greedy")
            mean, error = mean_and_error(
                (100.0 - table["greedy-ignore-baseline"]).tolist()
            )
            # Avoids -0.0
            mean = round(mean, 1) + 0.0
            cells.append(f"${mean:.1f} \\pm {error:.1f}$")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def continuous_greedy_range(regimes: pd.DataFrame) -> str:
    """Comment with the lift of continuous greedy, in percent of the greedy algorithm."""
    means = [
        percentages(rows, "greedy")["continuous-greedy"].mean()
        for _, rows in regimes.groupby(["graph", "regime"])
    ]
    return f"% Continuous greedy: {min(means):.1f} to {max(means):.1f}\n"


def learning_plot(learning: pd.DataFrame, study: str, xlabel: str) -> str:
    """Lift in percent of the lift for known parameters."""
    lines = [
        r"\begin{tikzpicture}",
        rf"\begin{{axis}}[height=6cm, width=8cm, xlabel={{{xlabel}}}, xmode=log,",
        r"ylabel={Lift (\% of known parameters)}, grid=major,",
        r"legend style={at={(0.97,0.03)}, anchor=south east, font=\small},",
        r"legend cell align={left}]",
    ]
    styles = (
        "blue!70!black, mark=*",
        "orange!90!black, mark=triangle*",
        "gray, mark=square*",
        "teal, mark=diamond*",
    )
    graphs = [graph for graph in GRAPHS if graph in set(learning.graph)]
    for graph, style in zip(graphs, styles, strict=True):
        rows = learning[learning.graph == graph]
        known = rows[rows.study == "known"].set_index("draw").lift
        rows = rows[(rows.study == study) & (rows["data"] > 0)]
        lines += [
            rf"\addplot+[{style}, mark size=1.5pt, mark options={{solid}},",
            r"error bars/.cd, y dir=both, y explicit]",
            r"table[x=x, y=y, y error=e, row sep=\\] {",
            r"x y e\\",
        ]
        for data, group in rows.groupby("data"):
            percent = 100.0 * group.set_index("draw").lift / known
            mean, error = mean_and_error(percent.tolist())
            lines.append(rf"{data} {mean:.2f} {error:.2f}\\")
        lines += ["};", rf"\addlegendentry{{{GRAPHS[graph]}}}"]
    lines += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(lines) + "\n"


def no_data_table(learning: pd.DataFrame) -> str:
    """Lift without any data, in percent of the lift for known parameters."""
    lines = []
    for graph, name in GRAPHS.items():
        rows = learning[learning.graph == graph]
        if rows.empty:
            continue
        known = rows[rows.study == "known"].set_index("draw").lift
        cells = [name]
        for study in ("average response", "edges"):
            group = rows[(rows.study == study) & (rows["data"] == 0)]
            mean, error = mean_and_error(
                (100.0 * group.set_index("draw").lift / known).tolist()
            )
            cells.append(f"${mean:.1f} \\pm {error:.1f}$")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def read_results(folders: list[str], study: str) -> pd.DataFrame:
    """Combines the results of all folders that contain the study."""
    paths = [os.path.join(folder, f"{study}.csv") for folder in folders]
    tables = [pd.read_csv(path) for path in paths if os.path.exists(path)]
    if not tables:
        raise ValueError(f"There are no results for {study}.")
    return pd.concat(tables, ignore_index=True)


def read_versions(folders: list[str]) -> str:
    """The versions used for the results. Some experiments were added later."""
    versions = set()
    for folder in folders:
        with open(os.path.join(folder, "metadata.json")) as f:
            metadata = json.load(f)
        if metadata["uncommitted changes"]:
            raise ValueError(f"{folder} is from a version with uncommitted changes.")
        versions.add(f"commit {metadata['commit']} (cynetdiff {metadata['cynetdiff']})")
    return ", ".join(sorted(versions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--timing", nargs="+", required=True)
    args = parser.parse_args()

    summary, curves, profits, shapes, regimes, learning = (
        read_results(args.results, study)
        for study in ("summary", "curves", "profits", "shapes", "regimes", "learning")
    )

    files = {f"lift_{graph}": lift_plot(summary, graph) for graph in GRAPHS}
    for budget in (10, 50):
        files[f"table_lift_{budget}"] = lift_table(summary, curves, budget)
    files["table_runtime"] = runtime_table(read_results(args.timing, "curves"))
    files["table_profit"] = profit_table(profits)

    for population in ("concave", "s-shaped", "mixed"):
        files[f"table_shapes_{population}"] = shapes_table(shapes, population)
    files["table_regimes"] = continuous_greedy_range(regimes) + regimes_table(regimes)
    files["learning_responses"] = learning_plot(
        learning, "responses", "Users per segment in the pilot"
    )
    files["learning_edges"] = learning_plot(learning, "edges", "Observed cascades")
    files["table_no_data"] = no_data_table(learning)

    for name in files:
        if name.startswith("table"):
            # LaTeX does not allow rules after \input in a table. Some are combined into one.
            combined = (
                "table_lift_10",
                "table_shapes_concave",
                "table_shapes_s-shaped",
            )
            files[name] += "\\midrule\n" if name in combined else "\\bottomrule\n"

    versions = read_versions([*args.results, *args.timing])
    header = f"% Written by make_bgfim_figures.py from results of {versions}\n"
    os.makedirs(args.output, exist_ok=True)
    for name, content in files.items():
        with open(os.path.join(args.output, f"{name}.tex"), "w") as f:
            f.write(header + content)


if __name__ == "__main__":
    main()
