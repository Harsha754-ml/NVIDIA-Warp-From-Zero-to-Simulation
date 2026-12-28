"""Level 1.4 — Memory Allocation, CPU <-> GPU Transfers, and Synchronization.

Demonstrates:
- Allocating with wp.zeros, wp.full, wp.empty, wp.clone
- Explicit host-to-device and device-to-host copies (wp.copy)
- Asynchronous CUDA launches vs wp.synchronize()
- Measuring transfer vs compute cost cleanly

Run:
    python fundamentals/level1_basics/04_memory_and_sync.py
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

from tools.sim_utils import resolve_device


@wp.kernel
def saxpy(a: float, x: wp.array(dtype=float), y: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = a * x[i] + y[i]


def run(device: str = "auto", n: int = 1_000_000) -> dict[str, float]:
    dev = resolve_device(device)
    print(f"Running on device: {dev} with N = {n:,} elements ({n * 4 / 1e6:.2f} MB per array)")

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal(n).astype(np.float32)
    y_np = rng.standard_normal(n).astype(np.float32)

    # Host -> Device transfer
    t0 = time.perf_counter()
    x_dev = wp.array(x_np, dtype=wp.float32, device=dev)
    y_dev = wp.array(y_np, dtype=wp.float32, device=dev)
    out_dev = wp.empty(n, dtype=wp.float32, device=dev)
    wp.synchronize()
    t_h2d = (time.perf_counter() - t0) * 1000.0

    # Warm-up compile (first launch JIT-compiles the kernel)
    wp.launch(saxpy, dim=n, inputs=[2.5, x_dev, y_dev, out_dev], device=dev)
    wp.synchronize()

    # Timed compute launch (ALWAYS synchronize before stopping the clock!)
    t1 = time.perf_counter()
    wp.launch(saxpy, dim=n, inputs=[2.5, x_dev, y_dev, out_dev], device=dev)
    wp.synchronize()
    t_compute = (time.perf_counter() - t1) * 1000.0

    # Device -> Host transfer
    t2 = time.perf_counter()
    out_np = out_dev.numpy()
    t_d2h = (time.perf_counter() - t2) * 1000.0

    # Explicit clone & copy demonstration
    cloned = wp.clone(out_dev)
    wp.copy(cloned, x_dev)
    wp.synchronize()

    ref = 2.5 * x_np + y_np
    max_err = float(np.max(np.abs(out_np - ref)))

    print(f"  Host -> Device : {t_h2d:.3f} ms")
    print(f"  Kernel compute : {t_compute:.3f} ms")
    print(f"  Device -> Host : {t_d2h:.3f} ms")
    print(f"  Max abs error  : {max_err:.3e}")
    assert max_err < 1e-5
    return {"h2d_ms": t_h2d, "compute_ms": t_compute, "d2h_ms": t_d2h, "max_err": max_err}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Memory allocation, transfers, and sync.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--count", type=int, default=1_000_000, help="Number of float32 elements")
    args = parser.parse_args()
    run(args.device, args.count)
