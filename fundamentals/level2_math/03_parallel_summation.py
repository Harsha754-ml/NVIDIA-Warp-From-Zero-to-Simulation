"""Level 2.3 — Parallel Summation and Monte Carlo Pi Estimation.

Demonstrates:
- Estimating pi in parallel by sampling random points inside the unit square
- Comparing atomic summation vs warp.utils.array_sum
- Demonstrating warp.utils.array_scan (parallel prefix sum / exclusive scan)

Run:
    python fundamentals/level2_math/03_parallel_summation.py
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
def count_inside_circle(seed: int, hits: wp.array(dtype=float)):
    """Each thread draws a random (x, y) in [0, 1)^2 and records if x^2 + y^2 <= 1."""
    i = wp.tid()
    state = wp.rand_init(seed, i)
    x = wp.randf(state)
    y = wp.randf(state)
    hits[i] = wp.where(x * x + y * y <= 1.0, 1.0, 0.0)


@wp.kernel
def integral_midpoint(n: int, out: wp.array(dtype=float)):
    """Numerical integration of f(x) = 4 / (1 + x^2) on [0, 1] -> exact value is pi."""
    i = wp.tid()
    x = (float(i) + 0.5) / float(n)
    out[i] = (4.0 / (1.0 + x * x)) / float(n)


def run(device: str = "auto", n: int = 200_000, seed: int = 42) -> dict[str, float]:
    dev = resolve_device(device)

    hits = wp.zeros(n, dtype=float, device=dev)
    wp.launch(count_inside_circle, dim=n, inputs=[seed, hits], device=dev)
    total_hits = float(warp.utils.array_sum(hits))
    pi_mc = 4.0 * total_hits / n

    # Deterministic midpoint quadrature (parallel summation)
    terms = wp.zeros(n, dtype=float, device=dev)
    wp.launch(integral_midpoint, dim=n, inputs=[n, terms], device=dev)
    pi_quad = float(warp.utils.array_sum(terms))

    # Parallel prefix sum (inclusive scan) example on small array
    small = wp.array(np.array([1, 2, 3, 4, 5], dtype=np.int32), dtype=int, device=dev)
    scanned = wp.zeros_like(small)
    warp.utils.array_scan(small, scanned, inclusive=True)
    wp.synchronize()

    print(f"Device: {dev} | N={n:,}")
    print(f"  Monte Carlo pi   : {pi_mc:.6f} (err {abs(pi_mc - np.pi):.6f})")
    print(f"  Midpoint rule pi : {pi_quad:.8f} (err {abs(pi_quad - np.pi):.2e})")
    print(f"  Prefix scan [1..5]: {scanned.numpy().tolist()}")

    assert abs(pi_mc - np.pi) < 0.05
    assert abs(pi_quad - np.pi) < 1e-4
    return {"pi_mc": pi_mc, "pi_quad": pi_quad}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel summation and prefix scan.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--count", type=int, default=200_000)
    args = parser.parse_args()
    run(args.device, args.count)
