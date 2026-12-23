"""
Writes the pgfplots figures used in the Community-IM++ paper.

Points are means over random seeds, and error bars are 95% confidence intervals.

Usage:
    uv run python make_paper_figures.py RESULT_FILE FIGURE_FOLDER [SYNTHETIC_FILE ...]

The optional files are the outputs of synthetic_experiments.py.
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np

# Two-sided 95% quantiles of Student's t distribution by degrees of freedom.
T_QUANTILES = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}

# (algorithm, uses diffusion degree) -> (label, color, mark)
SERIES = {
    ("degree", False): ("Degree", "148,103,189", "triangle*"),
    ("degree-discount", False): ("Degree-Discount", "214,39,40", "diamond*"),
    ("imm", False): ("IMM", "140,86,75", "x"),
    ("celf", False): ("CELF", "31,119,180", "square*"),
    ("community-im", False): ("Community-IM", "255,127,14", "o"),
    ("community-im", True): ("Community-IM++", "44,160,44", "*"),
}
# IMM is only shown for this value, if there are results for several.
IMM_EPSILON = 0.1
FOLDERS = {"weighted_cascade": "ic-wc", "trivalency": "ic-tv"}

Values = dict[tuple[str, str], dict[tuple[str, bool], dict[int, list[float]]]]


def load(result_file: str, field: str) -> Values:
    with open(result_file) as f:
        results = json.load(f)["results"]

    values: Values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for result in results:
        if result.get("imm epsilon") not in (None, IMM_EPSILON):
            continue
        setting = (result["graph"], result["weighting scheme"])
        algorithm = (result["algorithm"], result["use diffusion degree"])
        values[setting][algorithm][result["budget"]].append(result[field])

    return values


def confidence_interval(values: list[float]) -> float:
    """Half width of the 95% confidence interval of the mean."""
    if len(values) < 2:
        return 0.0
    std_error = np.std(values, ddof=1) / len(values) ** 0.5
    return float(T_QUANTILES[len(values) - 1] * std_error)


def make_figure(
    data: dict[tuple[str, bool], dict[int, list[float]]],
    ylabel: str,
    *,
    is_runtime: bool,
) -> str:
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        "legend cell align={left}, legend columns=2,",
        "legend style={at={(0.5,1.03)}, anchor=south, draw=none},",
        r"tick align=outside, tick pos=left, xlabel={\Large Budget \(\displaystyle k\)},",
        rf"ylabel={{\Large {ylabel}}}, xmajorgrids, ymajorgrids, xmin=-5, xmax=410,",
        "ymode=log," if is_runtime else "ymin=0,",
        "]",
    ]

    for i, (algorithm, (label, color, mark)) in enumerate(SERIES.items()):
        if algorithm not in data:
            continue

        # pgfplots looks up colors at the end of the axis, so names must be unique.
        lines += [
            rf"\definecolor{{series{i}}}{{RGB}}{{{color}}}",
            rf"\addplot [thick, color=series{i}, mark={mark}, mark size=1.8,",
            "error bars/.cd, y dir=both, y explicit]",
            r"table [x=k, y=mean, y error=ci] {",
            "k mean ci",
            *(
                f"{k} {np.mean(v):.4f} {confidence_interval(v):.4f}"
                for k, v in sorted(data[algorithm].items())
            ),
            "};",
            rf"\addlegendentry{{\large {label}}}",
        ]

    return "\n".join([*lines, r"\end{axis}", r"\end{tikzpicture}", ""])


GRAPHS = {
    "deezer": ("Deezer", "o"),
    "dblp": ("DBLP", "square"),
    "amazon": ("Amazon", "triangle"),
    "youtube": ("YouTube", "diamond"),
}
WEIGHTINGS = {
    "weighted_cascade": ("Weighted cascade", "31,119,180", "*"),
    "trivalency": ("Trivalency", "214,39,40", "square*"),
    "uniform": ("Uniform", "127,127,127", "triangle*"),
}


def make_gain_figure(influence: Values, budgets: list[int]) -> str:
    """Relative gain of Community-IM++ over Community-IM, paired by random seed."""
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=0.95\columnwidth, height=5.2cm, legend cell align={left},",
        "legend style={font=\\scriptsize, at={(0.5,1.03)}, anchor=south, draw=none},",
        "legend columns=3, tick align=outside, tick pos=left,",
        r"xlabel={Budget \(k\)}, ylabel={Relative gain (\%)},",
        "xmode=log, xtick={" + ",".join(map(str, budgets)) + "},",
        "log ticks with fixed point, xmajorgrids, ymajorgrids,",
        r"extra y ticks={0}, extra y tick labels={}, extra y tick style={grid style={black}}]",
    ]
    for scheme, style in (("weighted_cascade", "solid"), ("trivalency", "dashed")):
        color = WEIGHTINGS[scheme][1]
        short = "WC" if scheme == "weighted_cascade" else "TV"
        lines.append(rf"\definecolor{{{scheme.replace('_', '')}}}{{RGB}}{{{color}}}")
        for graph, (label, mark) in GRAPHS.items():
            data = influence.get((graph, scheme), {})
            if ("community-im", True) not in data:
                continue
            lines += [
                rf"\addplot [thick, {style}, color={scheme.replace('_', '')}, mark={mark},",
                "mark options={solid}, error bars/.cd, y dir=both, y explicit]",
                r"table [x=k, y=mean, y error=ci] {",
                "k mean ci",
            ]
            for k in budgets:
                new = data["community-im", True][k]
                old = data["community-im", False][k]
                gains = [100 * (a / b - 1) for a, b in zip(new, old, strict=True)]
                lines.append(
                    f"{k} {np.mean(gains):.4f} {confidence_interval(gains):.4f}"
                )
            lines += ["};", rf"\addlegendentry{{{label} ({short})}}"]

    return "\n".join([*lines, r"\end{axis}", r"\end{tikzpicture}", ""])


def make_structure_figure(synthetic_files: list[str]) -> str:
    """Relative gain of Community-IM++ against how many edges cross communities."""
    points = defaultdict(set)
    for file_name in synthetic_files:
        with open(file_name) as f:
            for r in json.load(f)["results"]:
                # Expanders have no communities, and only planted ones are comparable.
                if r["partition"] != "planted" or r["family"] == "expander":
                    continue
                influence = r["influence"]["10"]
                gain = 100 * (
                    influence["community-im++"]["mean"]
                    / influence["community-im"]["mean"]
                    - 1
                )
                cut = r["properties"]["inter-community edge fraction"]
                points[r["weighting"]].add((round(cut, 4), round(gain, 4)))

    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=0.95\columnwidth, height=5.2cm, legend cell align={left},",
        "legend style={font=\\scriptsize, at={(0.03,0.97)}, anchor=north west},",
        "tick align=outside, tick pos=left, xmajorgrids, ymajorgrids, xmin=0,",
        r"xlabel={Fraction of edges between communities},",
        r"ylabel={Relative gain (\%)}]",
    ]
    for weighting, (label, color, mark) in WEIGHTINGS.items():
        lines += [
            rf"\definecolor{{{weighting.replace('_', '')}}}{{RGB}}{{{color}}}",
            rf"\addplot [only marks, color={weighting.replace('_', '')}, mark={mark}, mark size=1.6]",
            "coordinates {",
            *(f"({x},{y})" for x, y in sorted(points[weighting])),
            "};",
            rf"\addlegendentry{{{label}}}",
        ]

    return "\n".join([*lines, r"\end{axis}", r"\end{tikzpicture}", ""])


def main() -> None:
    result_file, figure_folder, *synthetic_files = sys.argv[1:]

    influence = load(result_file, "influence")
    budgets = sorted({k for d in influence.values() for a in d.values() for k in a})
    with open(os.path.join(figure_folder, "gain-plot.tex"), "w") as f:
        f.write(make_gain_figure(influence, budgets))

    if synthetic_files:
        with open(os.path.join(figure_folder, "structure-plot.tex"), "w") as f:
            f.write(make_structure_figure(synthetic_files))

    for field, name, ylabel in (
        ("influence", "influence", "Influence"),
        ("time taken", "runtime", "Runtime (seconds)"),
    ):
        for (graph, scheme), data in load(result_file, field).items():
            path = os.path.join(
                figure_folder, FOLDERS[scheme], f"{graph}-{name}-plot.tex"
            )
            with open(path, "w") as f:
                f.write(make_figure(data, ylabel, is_runtime=name == "runtime"))


if __name__ == "__main__":
    main()
