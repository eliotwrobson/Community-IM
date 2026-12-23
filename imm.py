"""
Python interface for the implementation of IMM in imm.cpp, which is compiled when it is
first used. This needs a C++ compiler.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile

import networkx as nx
import numpy as np
import pooch

SOURCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imm.cpp")


@functools.cache
def _load_library() -> ctypes.CDLL:
    with open(SOURCE_FILE, "rb") as f:
        source_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    folder = pooch.os_cache("community-im")
    library_file = os.path.join(folder, f"imm-{source_hash}.so")

    if not os.path.exists(library_file):
        os.makedirs(folder, exist_ok=True)
        # Several experiments may do this at once, so move the finished file into place.
        with tempfile.TemporaryDirectory(dir=folder) as temp_folder:
            temp_file = os.path.join(temp_folder, "imm.so")
            compiler = os.environ.get("CXX", "c++")
            flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
            subprocess.run([compiler, *flags, SOURCE_FILE, "-o", temp_file], check=True)
            os.replace(temp_file, library_file)

    library = ctypes.CDLL(library_file)
    library.imm.restype = ctypes.c_int64
    library.imm.argtypes = [
        ctypes.c_int64,
        np.ctypeslib.ndpointer(np.int64, flags="C"),
        np.ctypeslib.ndpointer(np.int32, flags="C"),
        np.ctypeslib.ndpointer(np.float64, flags="C"),
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_uint64,
        np.ctypeslib.ndpointer(np.int32, flags="C"),
    ]
    return library


def compile_imm() -> None:
    """Compiles the library if needed, so this isn't included in time measurements."""
    _load_library()


def imm(
    graph: nx.DiGraph, budget: int, epsilon: float, *, random_seed: int
) -> list[int]:
    """
    Returns budget seeds, in the order in which they were selected. They are a
    (1 - 1/e - epsilon)-approximation with probability at least 1 - 1/n.
    """
    if not 0 < budget <= graph.number_of_nodes():
        raise ValueError(f"Invalid budget {budget}.")
    if epsilon <= 0:
        raise ValueError(f"Invalid epsilon {epsilon}, must be positive.")

    nodes = list(graph)
    index = {node: i for i, node in enumerate(nodes)}

    num_edges = graph.number_of_edges()
    sources = np.empty(num_edges, dtype=np.int32)
    targets = np.empty(num_edges, dtype=np.int32)
    probs = np.empty(num_edges, dtype=np.float64)
    for i, (u, v, prob) in enumerate(graph.edges(data="activation_prob")):
        sources[i], targets[i], probs[i] = index[u], index[v], prob

    order = np.argsort(targets, kind="stable")
    in_degrees = np.bincount(targets, minlength=len(nodes))
    starts = np.concatenate([[0], np.cumsum(in_degrees)]).astype(np.int64)

    seeds = np.empty(budget, dtype=np.int32)
    _load_library().imm(
        len(nodes),
        starts,
        sources[order],
        probs[order],
        budget,
        epsilon,
        random_seed,
        seeds,
    )
    return [nodes[i] for i in seeds]
