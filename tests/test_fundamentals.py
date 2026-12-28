"""CPU-compatible smoke & correctness tests for Level 1-2 fundamentals."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kernels_and_indexing_cpu():
    mod = _load_module("fundamentals/level1_basics/02_kernels_and_indexing.py")
    res = mod.run(device="cpu")
    assert res["1d"][7] == 49.0
    assert res["2d"][3, 4] == 20


def test_arrays_dtypes_vectors_cpu():
    mod = _load_module("fundamentals/level1_basics/03_arrays_dtypes_vectors.py")
    res = mod.run(device="cpu")
    assert res["transformed"].shape == (4, 3)


def test_memory_and_sync_cpu():
    mod = _load_module("fundamentals/level1_basics/04_memory_and_sync.py")
    res = mod.run(device="cpu", n=10_000)
    assert res["max_err"] < 1e-5


def test_atomics_and_reductions_cpu():
    mod = _load_module("fundamentals/level1_basics/05_atomics_and_reductions.py")
    res = mod.run(device="cpu", n=10_000)
    assert abs(res["util_sum"] - res["np_sum"]) / res["np_sum"] < 1e-3


def test_rng_and_debugging_cpu():
    mod = _load_module("fundamentals/level1_basics/06_rng_and_debugging.py")
    res = mod.run(device="cpu", n=5_000, seed=42, debug=False)
    assert 0.45 < res["u_mean"] < 0.55


def test_vector_matrix_ops_cpu():
    mod = _load_module("fundamentals/level2_math/01_vector_matrix_ops.py")
    res = mod.run(device="cpu", n=1_000)
    assert res["err_dot"] < 1e-4


def test_transforms_and_integration_cpu():
    mod = _load_module("fundamentals/level2_math/02_transforms_and_integration.py")
    res = mod.run(device="cpu", steps=200, dt=0.05)
    assert res["err_rk4"] < res["err_euler"]


def test_parallel_summation_cpu():
    mod = _load_module("fundamentals/level2_math/03_parallel_summation.py")
    res = mod.run(device="cpu", n=20_000)
    assert abs(res["pi_quad"] - 3.14159265) < 1e-3
