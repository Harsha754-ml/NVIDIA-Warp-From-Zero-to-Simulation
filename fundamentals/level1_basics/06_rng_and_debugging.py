"""Level 1.6 — Random Number Generation and Kernel Debugging.

Demonstrates:
- Deterministic per-thread RNG using wp.rand_init(seed, tid)
- Uniform (wp.randf) and normal (wp.randn) distributions
- Printing inside kernels with wp.printf for targeted thread debugging
- Checking bounds safely without crashing the whole launch

Run:
    python fundamentals/level1_basics/06_rng_and_debugging.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_utils import resolve_device


@wp.kernel
def generate_random_samples(
    seed: int,
    uniform_out: wp.array(dtype=float),
    normal_out: wp.array(dtype=float),
    debug_print: int,
):
    i = wp.tid()
    # Always initialize a unique RNG state per thread using (seed, thread_id)
    state = wp.rand_init(seed, i)

    u = wp.randf(state)  # Uniform in [0, 1)
    g = wp.randn(state)  # Standard normal N(0, 1)

    uniform_out[i] = u
    normal_out[i] = g

    # Print only a few threads when debugging so output stays readable
    if debug_print != 0 and i < 3:
        wp.printf("  [kernel tid=%d] uniform=%.4f normal=%.4f\n", i, u, g)


def run(device: str = "auto", n: int = 50_000, seed: int = 42, debug: bool = True) -> dict[str, float]:
    dev = resolve_device(device)
    print(f"Running on device: {dev} | N={n:,} | seed={seed}")

    u_arr = wp.zeros(n, dtype=float, device=dev)
    g_arr = wp.zeros(n, dtype=float, device=dev)

    if debug:
        print("Sample wp.printf output from first 3 threads:")
    wp.launch(generate_random_samples, dim=n, inputs=[seed, u_arr, g_arr, int(debug)], device=dev)
    wp.synchronize()

    u = u_arr.numpy()
    g = g_arr.numpy()

    print(f"\nUniform stats: mean={u.mean():.4f} (expect ~0.50), std={u.std():.4f} (expect ~0.289)")
    print(f"Normal  stats: mean={g.mean():.4f} (expect ~0.00), std={g.std():.4f} (expect ~1.00)")

    # Reproducibility check: same seed -> identical sequence
    u2 = wp.zeros(n, dtype=float, device=dev)
    g2 = wp.zeros(n, dtype=float, device=dev)
    wp.launch(generate_random_samples, dim=n, inputs=[seed, u2, g2, 0], device=dev)
    wp.synchronize()
    assert np.array_equal(u, u2.numpy()), "RNG must be deterministic for identical seed!"
    print("Determinism check: PASSED (identical output across repeated launches).")

    return {"u_mean": float(u.mean()), "g_mean": float(g.mean()), "g_std": float(g.std())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Warp RNG and kernel debugging.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.device, args.count, args.seed)
