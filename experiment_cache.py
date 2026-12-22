"""
Simple on-disk cache with one pickle file per entry. Used instead of shelve because
the dbm backend on macOS cannot store values as large as the graphs used here.
"""

import os
import pickle
import typing as t

CACHE_FOLDER = ".experiment_cache"

T = t.TypeVar("T")


def get_or_compute(category: str, key: str, compute: t.Callable[[], T]) -> T:
    folder = os.path.join(CACHE_FOLDER, category)
    path = os.path.join(folder, f"{key}.pickle")

    if os.path.exists(path):
        with open(path, "rb") as f:
            return t.cast(T, pickle.load(f))

    result = compute()

    # Write to a temporary file first so an interrupted run can't leave a partial entry.
    os.makedirs(folder, exist_ok=True)
    temp_path = f"{path}.{os.getpid()}.tmp"
    with open(temp_path, "wb") as f:
        pickle.dump(result, f)
    os.replace(temp_path, path)

    return result
