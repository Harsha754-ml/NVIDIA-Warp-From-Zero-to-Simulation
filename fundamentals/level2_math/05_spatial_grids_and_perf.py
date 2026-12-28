"""Level 2.5 — Spatial Grids (wp.HashGrid) and CPU vs GPU Performance Comparison.

Demonstrates:
- Building a uniform spatial hash grid for fast neighbor queries
- Verifying exact neighbor counts match brute-force O(N^2) search
- Comparing Warp CPU vs Warp CUDA (when available) with synchronized timing

Run:
    python fundamentals/level2_math/05_spatial_grids_and_perf.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_utils import init_warp


@wp.kernel
def count_neighbors_hashgrid(
    grid: wp.handle,
    points: wp.array(dtype=wp.vec3),
    radius: float,
    counts: wp.array(dtype=int),
):
    i = wp.tid()
    p = points[i]
    r2 = radius * radius
    c = int(0)
    for j in wp.hash_grid_query(grid, p, radius):
        if j != i:
            d = p - points[j]
            if wp.dot(d, d) <= r2:
                c += 1
    counts[i] = c


@wp.kernel
def count_neighbors_bruteforce(
    points: wp.array(dtype=wp.vec3),
    n: int,
    radius: float,
    counts: wp.array(dtype=int),
):
    i = wp.tid()
    p = points[i]
    r2 = radius * radius
    c = int(0)
    for j in range(n):
        if j != i:
            d = p - points[j]
            if wp.dot(d, d) <= r2:
                c += 1
    counts[i] = c


def bench_device(dev: str, pts_np: np.ndarray, radius: float) -> tuple[float, float, np.ndarray]:
    n = len(pts_np)
    pts = wp.array(pts_np, dtype=wp.vec3, device=dev)
    counts_grid = wp.zeros(n, dtype=int, device=dev)
    counts_bf = wp.zeros(n, dtype=int, device=dev)
    grid = wp.HashGrid(dim_x=32, dim_y=32, dim_z=32, device=dev)

    # Warm-up (JIT compile)
    grid.build(pts, radius)
    wp.launch(count_neighbors_hashgrid, dim=n, inputs=[grid.id, pts, radius, counts_grid], device=dev)
    wp.launch(count_neighbors_bruteforce, dim=n, inputs=[pts, n, radius, counts_bf], device=dev)
    wp.synchronize()

    # Timed HashGrid (build + query)
    t0 = time.perf_counter()
    for _ in range(5):
        grid.build(pts, radius)
        wp.launch(count_neighbors_hashgrid, dim=n, inputs=[grid.id, pts, radius, counts_grid], device=dev)
    wp.synchronize()
    grid_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    # Timed brute force
    t1 = time.perf_counter()
    for _ in range(5):
        wp.launch(count_neighbors_bruteforce, dim=n, inputs=[pts, n, radius, counts_bf], device=dev)
    wp.synchronize()
    bf_ms = (time.perf_counter() - t1) * 1000.0 / 5.0

    c_grid = counts_grid.numpy()
    c_bf = counts_bf.numpy()
    assert np.array_equal(c_grid, c_bf), "HashGrid and brute-force neighbor counts must match!"
    return grid_ms, bf_ms, c_grid


def run(n: int = 4000, radius: float = 0.6, seed: int = 42) -> dict[str, float]:
    init_warp(quiet=True)
    rng = np.random.default_rng(seed)
    pts_np = rng.uniform(0.0, 10.0, size=(n, 3)).astype(np.float32)

    print(f"Neighbor search benchmark (N={n:,}, radius={radius})")
    results: dict[str, float] = {}

    devices = ["cpu"]
    if wp.is_cuda_available():
        devices.append("cuda:0")

    for dev in devices:
        grid_ms, bf_ms, counts = bench_device(dev, pts_np, radius)
        print(f"  [{dev:6s}] HashGrid: {grid_ms:7.3f} ms | Brute-force: {bf_ms:7.3f} ms | Speedup: {bf_ms / max(grid_ms, 1e-6):.1f}x | avg neighbors: {counts.mean():.2f}")
        results[f"{dev}_grid_ms"] = grid_ms
        results[f"{dev}_bf_ms"] = bf_ms

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spatial HashGrid vs brute force & CPU vs GPU.")
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--radius", type=float, default=0.6)
    args = parser.parse_args()
    run(args.count, args.radius)
