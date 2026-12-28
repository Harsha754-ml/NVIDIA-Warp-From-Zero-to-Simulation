"""Level 1.5 — Atomic Operations and Parallel Reductions.

When thousands of threads write to the same output address (e.g., sum, histogram,
min/max), normal assignment causes race conditions. Warp provides atomic ops:
wp.atomic_add, wp.atomic_min, wp.atomic_max, as well as warp.utils.array_sum.

Run:
    python fundamentals/level1_basics/05_atomics_and_reductions.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
import warp.utils

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_utils import resolve_device


@wp.kernel
def parallel_sum_atomic(data: wp.array(dtype=float), total: wp.array(dtype=float)):
    """Accumulate all elements into total[0] safely using atomic_add."""
    i = wp.tid()
    wp.atomic_add(total, 0, data[i])


@wp.kernel
def build_histogram(
    samples: wp.array(dtype=float),
    bins: wp.array(dtype=int),
    num_bins: int,
):
    """Classify each sample in [0, 1) into a histogram bin safely with atomic_add."""
    i = wp.tid()
    idx = wp.clamp(int(samples[i] * float(num_bins)), 0, num_bins - 1)
    wp.atomic_add(bins, idx, 1)


@wp.kernel
def parallel_minmax(
    data: wp.array(dtype=float),
    out_min: wp.array(dtype=float),
    out_max: wp.array(dtype=float),
):
    i = wp.tid()
    v = data[i]
    wp.atomic_min(out_min, 0, v)
    wp.atomic_max(out_max, 0, v)


def run(device: str = "auto", n: int = 100_000) -> dict[str, float]:
    dev = resolve_device(device)
    print(f"Running on device: {dev} with N = {n:,}")

    rng = np.random.default_rng(42)
    samples_np = rng.random(n, dtype=np.float32)
    samples = wp.array(samples_np, dtype=float, device=dev)

    # 1. Atomic sum vs built-in warp.utils.array_sum vs NumPy reference
    total = wp.zeros(1, dtype=float, device=dev)
    wp.launch(parallel_sum_atomic, dim=n, inputs=[samples, total], device=dev)
    util_sum = float(warp.utils.array_sum(samples))
    wp.synchronize()

    atomic_sum = float(total.numpy()[0])
    np_sum = float(samples_np.sum())
    print(f"  NumPy sum        : {np_sum:.3f}")
    print(f"  wp.atomic_add sum: {atomic_sum:.3f}")
    print(f"  wp.utils sum     : {util_sum:.3f}")

    # 2. Parallel histogram
    num_bins = 10
    bins = wp.zeros(num_bins, dtype=int, device=dev)
    wp.launch(build_histogram, dim=n, inputs=[samples, bins, num_bins], device=dev)
    wp.synchronize()
    hist = bins.numpy()
    print(f"  Histogram (10 bins): {hist.tolist()} (sum={int(hist.sum())})")

    # 3. Parallel min / max
    out_min = wp.array([1e9], dtype=float, device=dev)
    out_max = wp.array([-1e9], dtype=float, device=dev)
    wp.launch(parallel_minmax, dim=n, inputs=[samples, out_min, out_max], device=dev)
    wp.synchronize()
    print(f"  Min: {out_min.numpy()[0]:.6f} (ref {samples_np.min():.6f})")
    print(f"  Max: {out_max.numpy()[0]:.6f} (ref {samples_np.max():.6f})")

    assert int(hist.sum()) == n
    assert abs(util_sum - np_sum) / np_sum < 1e-3
    return {"atomic_sum": atomic_sum, "util_sum": util_sum, "np_sum": np_sum}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Atomic operations and parallel reductions.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--count", type=int, default=100_000)
    args = parser.parse_args()
    run(args.device, args.count)
