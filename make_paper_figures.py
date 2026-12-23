"""
Writes the pgfplots figures used in the Community-IM++ paper.

Points are means over random seeds, and error bars are 95% confidence intervals.

Usage:
    uv run python make_paper_figures.py RESULT_FILE FIGURE_FOLDER
        [--synthetic FILE ...] [--statistics FILE ...]
        [--resolution FILE ...] [--clustering FILE ...] [--tradeoff FILE ...]

The optional files are the outputs of synthetic_experiments.py, network_statistics.py,
resolution_experiments.py, clustering_experiments.py, and tradeoff_experiments.py.
"""

import argparse
import json
import os
import typing as t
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

# The settings of community_im_main.py. The statistics only use the first ones.
SHARED_BUDGETS = [5, 20, 100, 200, 400]
TIMED_BUDGETS = [*SHARED_BUDGETS, 1000, 2000, 5000]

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
        rf"ylabel={{\Large {ylabel}}}, xmajorgrids, ymajorgrids, xmode=log,",
        "log ticks with fixed point, xtick={5,20,100,400,2000},",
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
                if k in TIMED_BUDGETS
            ),
            "};",
            rf"\addlegendentry{{\large {label}}}",
        ]

    return "\n".join([*lines, r"\end{axis}", r"\end{tikzpicture}", ""])


def get_table(points: dict[float, list[float]]) -> list[str]:
    return [
        r"table [x=x, y=mean, y error=ci] {",
        "x mean ci",
        *(
            f"{x:g} {np.mean(v):.4f} {confidence_interval(v):.4f}"
            for x, v in sorted(points.items())
        ),
        "};",
    ]


def make_large_figure(influence: Values, graphs: list[str]) -> str:
    """The influence on every graph, and below it, the influence relative to CELF."""
    lines = [
        # The legend is outside of the picture, so it needs the colors as well.
        *(
            rf"\definecolor{{series{i}}}{{RGB}}{{{color}}}"
            for i, (_, color, _) in enumerate(SERIES.values())
        ),
        r"\begin{tikzpicture}",
        r"\begin{groupplot}[",
        f"group style={{group size={len(graphs)} by 2, horizontal sep=1.1cm,",
        "vertical sep=0.5cm, xticklabels at=edge bottom},",
        r"width=0.35\textwidth, height=4.7cm, xmode=log, tick align=outside,",
        "tick pos=left, xmajorgrids, ymajorgrids, label style={font=\\small},",
        "title style={font=\\small}, tick label style={font=\\footnotesize},",
        "legend columns=6, legend style={draw=none, font=\\small}]",
    ]
    for is_relative in (False, True):
        for column, graph in enumerate(graphs):
            data = influence[graph, "weighted_cascade"]
            options = [r"xlabel={Budget \(k\)}" if is_relative else "ymode=log"]
            if not is_relative:
                options.append(f"title={{{NAMES[graph]}}}")
            if is_relative:
                options.append("ymin=40, ymax=105")
            if column == 0:
                label = r"Influence (\% of CELF)" if is_relative else "Influence"
                options.append(f"ylabel={{{label}}}")
                if not is_relative:
                    options.append("legend to name=largelegend")
            lines.append(rf"\nextgroupplot[{', '.join(options)}]")

            for i, (algorithm, (label, _, mark)) in enumerate(SERIES.items()):
                # Pair the results by random seed.
                points: dict[float, list[float]] = {
                    k: [100 * a / b for a, b in zip(v, data["celf", False][k])]
                    if is_relative
                    else v
                    for k, v in data[algorithm].items()
                }
                lines += [
                    rf"\addplot [thick, color=series{i}, mark={mark}, mark size=1.3,",
                    "error bars/.cd, y dir=both, y explicit]",
                    *get_table(points),
                ]
                if column == 0 and not is_relative:
                    lines.append(rf"\addlegendentry{{{label}}}")
    lines += [r"\end{groupplot}", r"\end{tikzpicture}", ""]
    return "\n".join([*lines, r"\par\smallskip\ref{largelegend}", ""])


def make_fraction_figure(
    influence: Values, statistics: dict[str, dict[str, t.Any]]
) -> str:
    """Loss compared to IMM against the fraction of nodes that are seeds."""
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{groupplot}[",
        "group style={group size=2 by 1, horizontal sep=0.35cm,",
        "yticklabels at=edge left, ylabels at=edge left},",
        r"width=0.57\columnwidth, height=5cm, xmode=log, tick align=outside,",
        "tick pos=left, xmajorgrids, ymajorgrids, ymin=-3, ymax=55,",
        r"xlabel={Seeds (\% of nodes)}, ylabel={Loss (\%)}, xtick={0.001,0.1,10},",
        r"xticklabels={$10^{-3}$,$0.1$,$10$}, title style={font=\small, yshift=-0.1cm},",
        "label style={font=\\small}, tick label style={font=\\footnotesize}]",
    ]
    for is_plus in (False, True):
        label, color, _ = SERIES["community-im", is_plus]
        lines.insert(0, rf"\definecolor{{loss{int(is_plus)}}}{{RGB}}{{{color}}}")
        lines += [
            rf"\nextgroupplot[title={{{label}}}]",
        ]
        for graph in usable_networks(influence, statistics):
            data = influence[graph, "weighted_cascade"]
            budgets = set(data["imm", False]).intersection(data["community-im", True])
            lines += [
                rf"\addplot [color=loss{int(is_plus)}, opacity=0.6, mark=*, mark size=0.8]",
                "coordinates {",
                *(
                    f"({100 * k / statistics[graph]['nodes']:.5g},"
                    f"{mean_loss(data, is_plus, k):.3f})"
                    for k in sorted(budgets)
                ),
                "};",
            ]
    return "\n".join([*lines, r"\end{groupplot}", r"\end{tikzpicture}", ""])


# These have separate plots.
LARGE_GRAPHS = ["youtube", "pokec", "livejournal"]
MAIN_GRAPHS = {
    "deezer": ("Deezer", "o"),
    "dblp": ("DBLP", "square"),
    "amazon": ("Amazon", "triangle"),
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
        for graph, (label, mark) in MAIN_GRAPHS.items():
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
                cut = r["properties"]["expansion"]
                points[r["weighting"]].add((round(cut, 4), round(gain, 4)))

    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=0.95\columnwidth, height=5.2cm, legend cell align={left},",
        "legend style={font=\\scriptsize, at={(0.03,0.97)}, anchor=north west},",
        "tick align=outside, tick pos=left, xmajorgrids, ymajorgrids, xmin=0,",
        r"xlabel={Expansion},",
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


def mean_gain(data: dict[tuple[str, bool], dict[int, list[float]]], k: int) -> float:
    """Relative gain of Community-IM++ over Community-IM, in percent."""
    new, old = data["community-im", True][k], data["community-im", False][k]
    gains = [100 * (a / b - 1) for a, b in zip(new, old, strict=True)]
    return float(np.mean(gains))


def mean_loss(
    data: dict[tuple[str, bool], dict[int, list[float]]], is_plus: bool, k: int
) -> float:
    """Influence lost relative to IMM, in percent."""
    result = np.mean(data["community-im", is_plus][k])
    return float(100 * (1 - result / np.mean(data["imm", False][k])))


def load_statistics(files: list[str]) -> dict[str, dict[str, t.Any]]:
    """Averages the statistics over the partitions with different random seeds."""
    statistics = {}
    for file_name in files:
        with open(file_name) as f:
            data = json.load(f)
        parts = data["partitions"]
        statistics[data["graph"]] = {
            "nodes": data["nodes"],
            "edges": data["edges"],
            "spectral gap": data["spectral gap"],
            "modularity": np.mean([p["modularity"] for p in parts]),
            "expansion": np.mean([p["expansion"] for p in parts]),
            "unweighted expansion": np.mean([p["unweighted expansion"] for p in parts]),
            "misranking": {
                int(k): 100 * np.mean([p["misranking"][k] for p in parts])
                for k in parts[0]["misranking"]
            },
        }
    return statistics


NAMES = {
    "facebook": "Facebook",
    "wikipedia": "Wikipedia votes",
    "hepph": "HepPh",
    "condmat": "CondMat",
    "deezer": "Deezer",
    "enron": "Enron",
    "github": "GitHub",
    "gnutella": "Gnutella",
    "epinions1": "Epinions",
    "slashdot": "Slashdot",
    "dblp": "DBLP",
    "amazon": "Amazon",
    "youtube": "YouTube",
    "pokec": "Pokec",
    "livejournal": "LiveJournal",
}
EXPLANATION_BUDGET = 100


def usable_networks(
    influence: Values, statistics: dict[str, dict[str, t.Any]]
) -> list[str]:
    needed = [("community-im", True), ("community-im", False), ("imm", False)]
    return [
        graph
        for graph in NAMES
        if graph in statistics
        and all(a in influence[graph, "weighted_cascade"] for a in needed)
    ]


def make_table(influence: Values, statistics: dict[str, dict[str, t.Any]]) -> str:
    k = EXPLANATION_BUDGET
    lines = []
    for graph in usable_networks(influence, statistics):
        x, data = statistics[graph], influence[graph, "weighted_cascade"]
        gain = mean_gain(data, k)
        cells = [
            NAMES[graph],
            f"{x['nodes']:,}",
            f"{x['edges']:,}",
            f"{x['modularity']:.2f}",
            f"{x['spectral gap']:.3f}",
            f"{x['expansion']:.2f}",
            f"{x['misranking'][k]:.1f}",
            f"{mean_loss(data, False, k):.1f}",
            f"{mean_loss(data, True, k):.1f}",
            f"${gain:+.1f}$",
        ]
        lines.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join([*lines, ""])


def group_results(
    files: list[str], key: str
) -> dict[str, dict[t.Any, list[dict[str, t.Any]]]]:
    groups: dict[str, t.Any] = defaultdict(lambda: defaultdict(list))
    for file_name in files:
        with open(file_name) as f:
            for result in json.load(f):
                groups[result["graph"]][result[key]].append(result)
    return {graph: groups[graph] for graph in NAMES if graph in groups}


def make_resolution_table(files: list[str]) -> str:
    lines = []
    for graph, by_resolution in group_results(files, "resolution").items():
        for i, (resolution, results) in enumerate(sorted(by_resolution.items())):
            old = np.array([r["community-im"] for r in results])
            new = np.array([r["community-im++"] for r in results])
            cells = [
                NAMES[graph] if i == 0 else "",
                f"{resolution:g}",
                f"{np.mean([r['expansion'] for r in results]):.2f}",
                f"{100 * np.mean([r['misranking'] for r in results]):.1f}",
                f"{old.mean():,.0f}",
                f"{new.mean():,.0f}",
                f"${100 * (new / old - 1).mean():+.1f}$",
            ]
            lines.append(" & ".join(cells) + r" \\")
        lines[-1] += r" \hline"
    return "\n".join([*lines, ""])


def make_clustering_table(files: list[str]) -> str:
    """Compares clustering weights: activation probabilities, and sender influence."""
    k = str(EXPLANATION_BUDGET)
    lines = []
    for graph, by_weights in group_results(files, "clustering weights").items():
        cells = [NAMES[graph]]
        pair = [by_weights[name] for name in ("activation", "sender")]
        for get, scale, form in (
            (lambda r: r["expansion"], 1, ".2f"),
            (lambda r: r["misranking"][k], 100, ".1f"),
            (lambda r: r["community-im"]["influence"][k], 1, ",.0f"),
            (lambda r: r["community-im++"]["influence"][k], 1, ",.0f"),
        ):
            cells += [
                format(scale * np.mean([get(r) for r in results]), form)
                for results in pair
            ]
        lines.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join([*lines, ""])


HEATMAP_FRACTIONS = [0.001, 0.005, 0.01, 0.02, 0.05]

# The change of the clustering, and its value
Setting = tuple[str, float]


def load_tradeoff(files: list[str]) -> dict[Setting, dict[str, list[dict[str, t.Any]]]]:
    """The results for every setting and graph."""
    settings: dict[Setting, t.Any] = defaultdict(lambda: defaultdict(list))
    for file_name in files:
        with open(file_name) as f:
            for result in json.load(f):
                setting = (result["change"], result["value"])
                settings[setting][result["graph"]].append(result)
    # Resolution 1 is also the clustering without any exchanged nodes.
    settings["shuffle", 0.0] = settings["resolution", 1.0]
    if len({frozenset(graphs) for graphs in settings.values()}) != 1:
        raise ValueError("Every setting needs results for the same graphs.")
    return dict(settings)


def tradeoff_loss(
    influence: Values,
    graphs: dict[str, list[dict[str, t.Any]]],
    algorithm: str,
    fraction: float,
) -> float:
    """Loss compared to IMM in percent, averaged over the graphs."""
    losses = []
    for graph, results in graphs.items():
        k = round(fraction * results[0]["nodes"])
        imm = np.mean(influence[graph, "weighted_cascade"]["imm", False][k])
        value = np.mean([r[algorithm]["influence"][str(k)] for r in results])
        losses.append(100 * (1 - value / imm))
    return float(np.mean(losses))


def make_heatmap(influence: Values, files: list[str]) -> str:
    """
    The loss of both algorithms and their difference, for every budget and clustering.
    """
    settings = load_tradeoff(files)
    lines = [
        r"\pgfplotsset{colormap={loss}{rgb255=(255,255,255) rgb255=(127,59,8)},",
        "colormap={difference}{rgb255=(230,97,1) rgb255=(255,255,255)",
        "rgb255=(27,120,55)}}",
        r"\begin{tikzpicture}",
        r"\begin{groupplot}[",
        "group style={group size=3 by 2, horizontal sep=0.3cm, vertical sep=1.3cm,",
        "yticklabels at=edge left, ylabels at=edge left},",
        r"width=0.37\textwidth, height=4.4cm, enlargelimits=false, axis on top,",
        "tick style={draw=none}, title style={font=\\small, yshift=-0.15cm},",
        "label style={font=\\small}, tick label style={font=\\footnotesize},",
        r"ylabel={Seeds (\% of nodes)}, ytick={0,...,4},",
        "yticklabels={"
        + ",".join(f"{100 * x:g}" for x in HEATMAP_FRACTIONS)
        + "}, nodes near coords style={font=\\scriptsize, anchor=center,",
        "color=black, /pgf/number format/.cd, fixed, precision=1, zerofill}]",
    ]
    for change, xlabel, scale in (
        ("resolution", "Resolution", 1),
        ("shuffle", r"Exchanged nodes (\%)", 100),
    ):
        values = sorted(x for kind, x in settings if kind == change)
        losses = {
            algorithm: [
                [
                    tradeoff_loss(influence, settings[change, x], algorithm, fraction)
                    for x in values
                ]
                for fraction in HEATMAP_FRACTIONS
            ]
            for algorithm in ("community-im", "community-im++")
        }
        old, new = (np.array(x) for x in losses.values())
        for title, matrix, colors in (
            (r"Loss of Community-IM (\%)", old, "loss, point meta min=0"),
            (r"Loss of Community-IM++ (\%)", new, "loss, point meta min=0"),
            (
                "Advantage of Community-IM++",
                old - new,
                "difference, point meta min=-15",
            ),
        ):
            labels = ",".join(f"{scale * x:g}" for x in values)
            options = (
                f"xlabel={{{xlabel}}}, xtick={{0,...,{len(values) - 1}}},"
                f"xticklabels={{{labels}}}, colormap name={colors},"
                f"point meta max={15 if 'difference' in colors else 40}"
            )
            if change == "resolution":
                options += f", title={{{title}}}"
            lines += [
                rf"\nextgroupplot[{options}]",
                rf"\addplot [matrix plot*, mesh/cols={len(values)},",
                "point meta=explicit, nodes near coords]",
                "table [meta=loss] {",
                "x y loss",
                *(
                    # Avoid "-0.0"
                    f"{x} {y} {round(value, 1) + 0.0:.1f}"
                    for (y, x), value in np.ndenumerate(matrix)
                ),
                "};",
            ]
    return "\n".join([*lines, r"\end{groupplot}", r"\end{tikzpicture}", ""])


def make_estimate_figure(files: list[str]) -> str:
    """
    How far the influence that Community-IM++ believes it has is from its influence.
    """
    settings = load_tradeoff(files)
    lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=0.95\columnwidth, height=5cm, legend cell align={left},",
        "legend style={font=\\scriptsize, at={(0.5,1.03)}, anchor=south, draw=none},",
        "legend columns=2, tick align=outside, tick pos=left, xmode=log,",
        r"xlabel={Seeds (\% of nodes)}, ylabel={Error of the estimate (\%)},",
        "xtick={" + ",".join(f"{100 * x:g}" for x in HEATMAP_FRACTIONS) + "},",
        "log ticks with fixed point, xmajorgrids, ymajorgrids,",
        r"extra y ticks={0}, extra y tick labels={}, extra y tick style={grid style={black}}]",
    ]
    for i, (setting, label, color, mark) in enumerate(
        (
            (("resolution", 0.1), "Resolution 0.1", "31,119,180", "square*"),
            (("resolution", 1.0), "Resolution 1", "44,160,44", "*"),
            (("resolution", 100.0), "Resolution 100", "255,127,14", "triangle*"),
            (("shuffle", 0.4), r"40\% exchanged", "148,103,189", "diamond*"),
        )
    ):
        lines += [
            rf"\definecolor{{estimate{i}}}{{RGB}}{{{color}}}",
            rf"\addplot [thick, color=estimate{i}, mark={mark}, mark size=1.6]",
            "coordinates {",
        ]
        for fraction in HEATMAP_FRACTIONS:
            errors = []
            for results in settings[setting].values():
                k = str(round(fraction * results[0]["nodes"]))
                data = [r["community-im++"] for r in results]
                errors.append(
                    np.mean(
                        [100 * (d["estimate"][k] / d["influence"][k] - 1) for d in data]
                    )
                )
            lines.append(f"({100 * fraction:g},{np.mean(errors):.3f})")
        lines += ["};", rf"\addlegendentry{{{label}}}"]
    return "\n".join([*lines, r"\end{axis}", r"\end{tikzpicture}", ""])


def rank_correlation(x: list[float], y: list[float]) -> float:
    """Spearman's correlation. Tied values get their average rank."""

    def ranks(values: list[float]) -> list[float]:
        return [
            sum(b < a for b in values) + sum(b == a for b in values) / 2 for a in values
        ]

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def make_explanation_figure(
    influence: Values, statistics: dict[str, dict[str, t.Any]]
) -> str:
    """The gain on each network against its expansion, and against its misranking."""
    k = EXPLANATION_BUDGET
    graphs = usable_networks(influence, statistics)
    gains = [mean_gain(influence[g, "weighted_cascade"], k) for g in graphs]
    lines = [r"\begin{tikzpicture}", r"\begin{groupplot}["]
    lines += [
        "group style={group size=2 by 1, horizontal sep=0.35cm,",
        "yticklabels at=edge left, ylabels at=edge left},",
        r"width=0.57\columnwidth, height=4.6cm, tick align=outside, tick pos=left,",
        r"xmajorgrids, ymajorgrids, ylabel={Relative gain (\%)}, xmin=0,",
        "title style={font=\\small, yshift=-0.1cm}, label style={font=\\small},",
        "tick label style={font=\\footnotesize}]",
    ]
    for label, values in (
        ("Expansion", [100 * statistics[g]["expansion"] for g in graphs]),
        ("Misranking", [statistics[g]["misranking"][k] for g in graphs]),
    ):
        correlation = rank_correlation(values, gains)
        lines += [
            rf"\nextgroupplot[xlabel={{{label} (\%)}}, title={{$\rho = {correlation:.2f}$}}]",
            r"\addplot [only marks, mark=*, mark size=1.6, color=blue!60!black]",
            "coordinates {",
            *(f"({x:.3f},{y:.3f})" for x, y in zip(values, gains, strict=True)),
            "};",
        ]
    return "\n".join([*lines, r"\end{groupplot}", r"\end{tikzpicture}", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_file")
    parser.add_argument("figure_folder")
    parser.add_argument("--synthetic", nargs="+", default=[])
    parser.add_argument("--statistics", nargs="+", default=[])
    parser.add_argument("--resolution", nargs="+", default=[])
    parser.add_argument("--clustering", nargs="+", default=[])
    parser.add_argument("--tradeoff", nargs="+", default=[])
    args = parser.parse_args()

    def write(name: str, content: str) -> None:
        with open(os.path.join(args.figure_folder, name), "w") as f:
            f.write(content)

    influence = load(args.result_file, "influence")
    budgets = SHARED_BUDGETS
    write("gain-plot.tex", make_gain_figure(influence, TIMED_BUDGETS))
    write("large-plot.tex", make_large_figure(influence, LARGE_GRAPHS))

    if args.synthetic:
        write("structure-plot.tex", make_structure_figure(args.synthetic))

    if args.resolution:
        write("resolution-table.tex", make_resolution_table(args.resolution))

    if args.clustering:
        write("clustering-table.tex", make_clustering_table(args.clustering))

    if args.tradeoff:
        write("tradeoff-heatmap.tex", make_heatmap(influence, args.tradeoff))
        write("estimate-plot.tex", make_estimate_figure(args.tradeoff))

    if args.statistics:
        statistics = load_statistics(args.statistics)
        write("networks-table.tex", make_table(influence, statistics))
        write("explanation-plot.tex", make_explanation_figure(influence, statistics))
        write("fraction-plot.tex", make_fraction_figure(influence, statistics))

        # The numbers mentioned in the text
        graphs = usable_networks(influence, statistics)
        for k in budgets:
            data = [influence[g, "weighted_cascade"] for g in graphs]
            gains = [mean_gain(d, k) for d in data]
            print(
                f"k={k}, {len(graphs)} networks: gain {min(gains):.1f}..{max(gains):.1f}",
                *(
                    f"loss{'++' * p} {min(x):.1f}..{max(x):.1f}"
                    for p in (False, True)
                    for x in [[mean_loss(d, p, k) for d in data]]
                ),
                *(
                    f"rho({name})={rank_correlation(values, gains):.2f}"
                    for name, values in (
                        (
                            "misranking",
                            [statistics[g]["misranking"][k] for g in graphs],
                        ),
                        *(
                            (x, [statistics[g][x] for g in graphs])
                            for x in (
                                "expansion",
                                "unweighted expansion",
                                "spectral gap",
                                "modularity",
                            )
                        ),
                    )
                ),
            )

    for field, name, ylabel in (
        ("influence", "influence", "Influence"),
        ("time taken", "runtime", "Runtime (seconds)"),
    ):
        for (graph, scheme), algorithms in load(args.result_file, field).items():
            if graph in MAIN_GRAPHS:
                write(
                    os.path.join(FOLDERS[scheme], f"{graph}-{name}-plot.tex"),
                    make_figure(algorithms, ylabel, is_runtime=name == "runtime"),
                )


if __name__ == "__main__":
    main()
