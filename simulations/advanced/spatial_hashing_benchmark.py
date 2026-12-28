"""Level 7.3 — Spatial Hashing Scaling Benchmark (HashGrid vs Brute-Force O(N^2)).

Measures average runtime across growing particle counts on CPU and CUDA,
verifying exact neighbor count parity between both methods.

Run:
    python simulations/advanced/spatial_hashing_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_utils import ensure_output_dirs, get_system_info, init_warp


@wp.kernel
def hash_neighbors(grid: wp.handle, pts: wp.array(dtype=wp.vec3), r: float, out: wp.array(dtype=int)):
    i = wp.tid()
    p = pts[i]
    r2 = r * r
    c = int(0)
    for j in wp.hash_grid_query(grid, p, r):
        if j != i:
            d = p - pts[j]
            if wp.dot(d, d) <= r2:
                c += 1
    out[i] = c


@wp.kernel
def brute_neighbors(pts: wp.array(dtype=wp.vec3), n: int, r: float, out: wp.array(dtype=int)):
    i = wp.tid()
    p = pts[i]
    r2 = r * r
    c = int(0)
    for j in range(n):
        if j != i:
            d = p - pts[j]
            if wp.dot(d, d) <= r2:
                c += 1
    out[i] = c


def run_benchmark(sizes: list[int] | None = None) -> dict:
    init_warp(quiet=True)
    counts = sizes or [500, 1000, 2000, 4000, 8000]
    radius = 0.55
    rng = np.random.default_rng(42)

    devices = ["cpu"]
    if wp.is_cuda_available():
        devices.append("cuda:0")

    rows = []
    for n in counts:
        pts_np = rng.uniform(0.0, 10.0, size=(n, 3)).astype(np.float32)
        row = {"n": n}
        for dev in devices:
            pts = wp.array(pts_np, dtype=wp.vec3, device=dev)
            out_g = wp.zeros(n, dtype=int, device=dev)
            out_b = wp.zeros(n, dtype=int, device=dev)
            grid = wp.HashGrid(dim_x=32, dim_y=32, dim_z=32, device=dev)

            # Warm-up
            grid.build(pts, radius)
            wp.launch(hash_neighbors, dim=n, inputs=[grid.id, pts, radius, out_g], device=dev)
            wp.launch(brute_neighbors, dim=n, inputs=[pts, n, radius, out_b], device=dev)
            wp.synchronize()
            assert np.array_equal(out_g.numpy(), out_b.numpy())

            iters = 5
            t0 = time.perf_counter()
            for _ in range(iters):
                grid.build(pts, radius)
                wp.launch(hash_neighbors, dim=n, inputs=[grid.id, pts, radius, out_g], device=dev)
            wp.synchronize()
            row[f"{dev}_hash_ms"] = round((time.perf_counter() - t0) * 1000.0 / iters, 4)

            t1 = time.perf_counter()
            for _ in range(iters):
                wp.launch(brute_neighbors, dim=n, inputs=[pts, n, radius, out_b], device=dev)
            wp.synchronize()
            row[f"{dev}_brute_ms"] = round((time.perf_counter() - t1) * 1000.0 / iters, 4)
        print(f"N={n:5d} | " + " | ".join(f"{k}={v:.3f}ms" for k, v in row.items() if k != "n"))
        rows.append(row)

    dirs = ensure_output_dirs()
    out_json = dirs["benchmarks"] / "spatial_hashing_benchmark.json"
    payload = {"system": get_system_info(), "radius": radius, "results": rows}
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {out_json}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HashGrid vs brute-force scaling benchmark.")
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    args = parser.parse_args()
    run_benchmark(args.sizes)
