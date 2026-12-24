# Usage
Follow the different *_main.py files.

To execute, for example, run:
```
uv run python mle_selection_main.py
```

The Community-IM++ experiments are:
- `community_im_main.py`: real-world networks, using the settings in `benchmark_configs/community_im_settings.json`.
- `synthetic_experiments.py`: synthetic graphs with controlled community structure.
- `random_graph_experiments.py`: random graphs with the same expansion, but different misranking.
- `large_graph_experiments.py`: networks with millions of nodes.
- `network_statistics.py`: statistics that explain when Community-IM++ helps.
- `resolution_experiments.py`: effect of the resolution of the partition.
- `clustering_experiments.py`: effect of the edge weights used to find the partition.
- `tradeoff_experiments.py`: combined effect of the budget and the partition.
- `make_paper_figures.py`: writes the figures and tables of the paper from the results.

For large networks, `large_graph_experiments.py --selection-threads N` and
`clustering_experiments.py --threads N` select seeds using several threads. This does not
change the seeds, but the runtimes can't be compared to algorithms using one thread.

These need a C++ compiler, for the parts in `native.cpp`.

The experiments for budgeted generalized fractional influence maximization are in
`gim_main.py`, and the algorithms are in `gim_im.py`. For example, run:
```
uv run python gim_main.py --output bgfim_results
```
This needs about 2 GB of memory for the largest networks. Settings and versions are saved in
`metadata.json`. Runtimes can only be compared between runs with the same `--threads`.

`gim_general.py` has the algorithm for nonlinear responses and the baselines from other papers.
`gim_extensions.py` runs the experiments on response shapes, parameter regimes and learning, for
example:
```
uv run python gim_extensions.py regimes --graphs deezer --output bgfim_regimes
```
`make_bgfim_figures.py` writes the figures and tables of the paper from the results.

To run the tests:
```
uv run pytest tests
```


# Open ideas

**Shrinking the correction of Community-IM++.** The payoffs of Community-IM++ are computed
once, before selecting any seeds. For large budgets (about 5% of the nodes), nodes in other
communities that several seeds reach are counted several times, and Community-IM++ is often
worse than Community-IM. The prototype in `adaptive_experiments.py`, which is not used in
the paper, updates the payoffs whenever the number of seeds has grown by 25%:

1. Estimate the probability `a_in(u)` that the current seeds activate `u` using only edges
   inside of its community (200 simulations).
2. Estimate the probability that `u` is activated from other communities as
   `b(u) = 1 - prod(1 - a_in(v) * p(v, u))` over its neighbors `v` in other communities. Let
   `a(u) = 1 - (1 - a_in(u)) * (1 - b(u))`.
3. Set the payoff of `v` to `(1 - b(v)) * (1 + CDD'(v))`, where `CDD'` is the CDD of `v`, but
   the paths to each node `u` are weighted by `1 - a(u)`.

The payoffs decrease (up to noise), so outdated marginal gains are still upper bounds, and
CELF only has to treat them as outdated. This is the variant `local`, which only simulates
diffusion within communities. The variant `full` estimates `a` and `b` using simulations on
the whole network instead.

Preliminary loss of influence compared to IMM, for weighted cascade and 1,000 simulations.
These are means over ten networks (all with fewer than 100,000 nodes) and two random seeds:

| Partition | Seeds | Community-IM | Community-IM++ | Prototype (`local`) |
|---|---|---|---|---|
| Resolution 1 | 0.1% | 11.3% | 2.0% | 2.0% |
| Resolution 1 | 1% | 4.5% | 0.6% | 0.3% |
| Resolution 1 | 5% | 0.9% | 2.1% | 0.4% |
| Resolution 100 | 0.1% | 35.7% | 4.2% | 4.6% |
| Resolution 100 | 5% | 8.0% | 2.9% | 0.5% |
| 40% of nodes exchanged | 0.1% | 25.0% | 3.2% | 3.0% |
| 40% of nodes exchanged | 5% | 10.2% | 2.7% | 0.4% |

Not tested: larger networks, trivalency weights, other update frequencies, and the runtime
compared to Community-IM++ on an idle machine.

# Citation
We permit the user to use parts of this repository ONLY for the purpose of academic research provided the following paper is properly cited.


Umrawal, A. K., Quinn, C. J., and Aggarwal, V.  (2023). A Community-Aware Framework for Social Influence Maximization. IEEE Transactions on Emerging Technologies on Computational Intelligence (TETCI).


For questions, send an email at aumrawal@purdue.edu.
