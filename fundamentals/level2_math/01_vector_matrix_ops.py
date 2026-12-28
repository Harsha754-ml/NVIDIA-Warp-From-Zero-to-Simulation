"""Level 2.1 — Vector Addition, Dot & Cross Products, and Matrix Operations.

Run:
    python fundamentals/level2_math/01_vector_matrix_ops.py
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
def vector_ops_kernel(
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    mat: wp.mat33,
    vec_sum: wp.array(dtype=wp.vec3),
    dot_out: wp.array(dtype=float),
    cross_out: wp.array(dtype=wp.vec3),
    mat_mul_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    va = a[i]
    vb = b[i]
    vec_sum[i] = va + vb
    dot_out[i] = wp.dot(va, vb)
    cross_out[i] = wp.cross(va, vb)
    mat_mul_out[i] = mat * va


def run(device: str = "auto", n: int = 10_000, seed: int = 42) -> dict[str, float]:
    dev = resolve_device(device)
    rng = np.random.default_rng(seed)

    a_np = rng.standard_normal((n, 3)).astype(np.float32)
    b_np = rng.standard_normal((n, 3)).astype(np.float32)
    m_np = np.array([[2.0, -1.0, 0.5], [0.0, 1.5, -0.5], [1.0, 0.0, 1.0]], dtype=np.float32)

    a = wp.array(a_np, dtype=wp.vec3, device=dev)
    b = wp.array(b_np, dtype=wp.vec3, device=dev)
    vec_sum = wp.zeros_like(a)
    dot_out = wp.zeros(n, dtype=float, device=dev)
    cross_out = wp.zeros_like(a)
    mat_mul_out = wp.zeros_like(a)

    mat = wp.mat33(m_np.tolist())

    wp.launch(vector_ops_kernel, dim=n, inputs=[a, b, mat, vec_sum, dot_out, cross_out, mat_mul_out], device=dev)
    wp.synchronize()

    err_sum = float(np.max(np.abs(vec_sum.numpy() - (a_np + b_np))))
    err_dot = float(np.max(np.abs(dot_out.numpy() - np.sum(a_np * b_np, axis=1))))
    err_cross = float(np.max(np.abs(cross_out.numpy() - np.cross(a_np, b_np))))
    err_mat = float(np.max(np.abs(mat_mul_out.numpy() - (a_np @ m_np.T))))

    print(f"Device: {dev} | N={n:,}")
    print(f"  Vector add max err : {err_sum:.2e}")
    print(f"  Dot prod   max err : {err_dot:.2e}")
    print(f"  Cross prod max err : {err_cross:.2e}")
    print(f"  Mat33*vec  max err : {err_mat:.2e}")

    assert max(err_sum, err_dot, err_cross, err_mat) < 1e-4
    return {"err_sum": err_sum, "err_dot": err_dot, "err_cross": err_cross, "err_mat": err_mat}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vector and matrix operations in Warp.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--count", type=int, default=10_000)
    args = parser.parse_args()
    run(args.device, args.count)
