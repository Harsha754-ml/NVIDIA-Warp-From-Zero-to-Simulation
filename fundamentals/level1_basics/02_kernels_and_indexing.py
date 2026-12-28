"""Level 1.2 — Kernels, Thread Indexing (1D / 2D / 3D), and Launching.

Demonstrates:
- Defining GPU/CPU kernels with @wp.kernel
- 1D indexing via i = wp.tid()
- 2D indexing via i, j = wp.tid()
- Launching kernels with wp.launch(kernel, dim=..., inputs=..., device=...)

Run:
    python fundamentals/level1_basics/02_kernels_and_indexing.py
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
def fill_1d_squares(out: wp.array(dtype=wp.float32)):
    """Each thread computes i^2 independently in parallel."""
    i = wp.tid()
    x = float(i)
    out[i] = x * x


@wp.kernel
def fill_2d_table(table: wp.array2d(dtype=wp.int32)):
    """2D thread grid computes a multiplication table in parallel."""
    row, col = wp.tid()
    table[row, col] = (row + 1) * (col + 1)


@wp.kernel
def fill_3d_voxel(grid: wp.array3d(dtype=wp.float32), center: wp.vec3):
    """3D thread grid evaluates Euclidean distance from a center voxel."""
    x, y, z = wp.tid()
    p = wp.vec3(float(x), float(y), float(z))
    grid[x, y, z] = wp.length(p - center)


def run(device: str = "auto") -> dict[str, np.ndarray]:
    dev = resolve_device(device)
    print(f"Running on device: {dev}")

    # 1D launch
    out_1d = wp.zeros(8, dtype=wp.float32, device=dev)
    wp.launch(fill_1d_squares, dim=8, inputs=[out_1d], device=dev)

    # 2D launch
    table_2d = wp.zeros((4, 5), dtype=wp.int32, device=dev)
    wp.launch(fill_2d_table, dim=(4, 5), inputs=[table_2d], device=dev)

    # 3D launch
    voxels_3d = wp.zeros((3, 3, 3), dtype=wp.float32, device=dev)
    wp.launch(fill_3d_voxel, dim=(3, 3, 3), inputs=[voxels_3d, wp.vec3(1.0, 1.0, 1.0)], device=dev)

    wp.synchronize()

    res_1d = out_1d.numpy()
    res_2d = table_2d.numpy()
    res_3d = voxels_3d.numpy()

    print("\n1D squares:", res_1d)
    print("\n2D multiplication table:\n", res_2d)
    print("\n3D center slice (distance from (1,1,1)):\n", np.round(res_3d[:, :, 1], 3))

    assert np.allclose(res_1d, np.arange(8, dtype=np.float32) ** 2)
    assert res_2d[3, 4] == 20
    assert abs(res_3d[1, 1, 1]) < 1e-6
    return {"1d": res_1d, "2d": res_2d, "3d": res_3d}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1D, 2D, and 3D Warp kernel indexing.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    args = parser.parse_args()
    run(args.device)
