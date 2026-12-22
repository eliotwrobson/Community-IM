"""Checks the graph generators and the paired comparison of the synthetic experiments."""

import os
import sys

import networkx as nx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import synthetic_experiments as se

ALL_SETTINGS = [setting for suite in se.SUITES.values() for setting in suite]


@pytest.mark.parametrize("setting", ALL_SETTINGS, ids=str)
def test_make_graph(setting: se.Setting) -> None:
    graph, planted = se.make_graph(setting, 1)
    assert list(graph) == list(range(300))
    assert sorted(node for part in planted for node in part) == list(range(300))
    assert all(0 < p <= 1 for _, _, p in graph.edges.data("activation_prob"))

    partition = se.get_partition(graph, planted, setting.partition, 1)
    assert sorted(node for part in partition for node in part) == list(range(300))

    again, _ = se.make_graph(setting, 1)
    assert nx.utils.graphs_equal(graph, again)


def test_run_setting(monkeypatch) -> None:
    monkeypatch.setattr(se, "SELECTION_SIMULATIONS", 50)
    monkeypatch.setattr(se, "EVALUATION_BATCH_SIZE", 50)
    result = se.run_setting(se.Setting("symmetric", 0.1, 5), 2)
    for budget in se.BUDGETS:
        influence = result["influence"][str(budget)]
        assert len(influence) == 5
        assert all(x["mean"] >= budget for x in influence.values())
