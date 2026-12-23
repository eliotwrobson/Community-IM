# Usage
Follow the different *_main.py files.

To execute, for example, run:
```
uv run python mle_selection_main.py
```

The Community-IM++ experiments are:
- `community_im_main.py`: real-world networks, using the settings in `benchmark_configs/community_im_settings.json`.
- `synthetic_experiments.py`: synthetic graphs with controlled community structure.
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

To run the tests:
```
uv run pytest tests
```


# Citation
We permit the user to use parts of this repository ONLY for the purpose of academic research provided the following paper is properly cited.


Umrawal, A. K., Quinn, C. J., and Aggarwal, V.  (2023). A Community-Aware Framework for Social Influence Maximization. IEEE Transactions on Emerging Technologies on Computational Intelligence (TETCI).


For questions, send an email at aumrawal@purdue.edu.
