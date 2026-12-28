"""Level 1.3 — Warp Arrays, Data Types, Vectors, and Matrices.

Demonstrates:
- Scalar types (wp.float32, wp.float64, wp.int32)
- Vector types (wp.vec2, wp.vec3, wp.vec4)
- Matrix types (wp.mat33) and quaternions (wp.quat)
- Reusable device helper functions (@wp.func)

Run:
    python fundamentals/level1_basics/03_arrays_dtypes_vectors.py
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


@wp.func
def safe_normalize(v: wp.vec3) -> wp.vec3:
    """Reusable Warp helper function (@wp.func) callable inside kernels."""
    n = wp.length(v)
    return wp.where(n > 1e-6, v / n, wp.vec3(0.0, 0.0, 0.0))


@wp.kernel
def transform_vectors(
    points: wp.array(dtype=wp.vec3),
    rotation: wp.mat33,
    translation: wp.vec3,
    transformed: wp.array(dtype=wp.vec3),
    unit_dirs: wp.array(dtype=wp.vec3),
    lengths: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    p = points[i]
    p_rot = rotation * p + translation
    transformed[i] = p_rot
    unit_dirs[i] = safe_normalize(p_rot)
    lengths[i] = wp.length(p_rot)


def run(device: str = "auto") -> dict[str, np.ndarray]:
    dev = resolve_device(device)
    print(f"Running on device: {dev}")

    pts_np = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    points = wp.array(pts_np, dtype=wp.vec3, device=dev)
    transformed = wp.zeros_like(points)
    unit_dirs = wp.zeros_like(points)
    lengths = wp.zeros(len(pts_np), dtype=wp.float32, device=dev)

    # 90-degree rotation around Z-axis built from a quaternion -> mat33
    q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(np.pi / 2.0))
    rot = wp.quat_to_matrix(q)
    offset = wp.vec3(0.0, 0.0, 1.0)

    wp.launch(
        transform_vectors,
        dim=len(pts_np),
        inputs=[points, rot, offset, transformed, unit_dirs, lengths],
        device=dev,
    )
    wp.synchronize()

    out_pts = transformed.numpy()
    out_dirs = unit_dirs.numpy()
    out_len = lengths.numpy()

    print("\nInput points:\n", pts_np)
    print("\nRotated + shifted by (0,0,1):\n", np.round(out_pts, 4))
    print("\nUnit directions:\n", np.round(out_dirs, 4))
    print("\nLengths:", np.round(out_len, 4))

    assert np.allclose(out_pts[0], [0.0, 1.0, 1.0], atol=1e-5)
    assert np.allclose(np.linalg.norm(out_dirs, axis=1), 1.0, atol=1e-5)
    return {"transformed": out_pts, "unit_dirs": out_dirs, "lengths": out_len}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Warp arrays, dtypes, vectors, and matrices.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    args = parser.parse_args()
    run(args.device)
