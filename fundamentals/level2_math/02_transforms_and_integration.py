"""Level 2.2 — Rigid Transformations and Numerical Integration (Euler vs RK4).

Demonstrates:
- Applying wp.transform (position + quaternion) with wp.transform_point
- Comparing Symplectic Euler vs 4th-order Runge-Kutta (RK4) on a harmonic oscillator
  dx/dt = v, dv/dt = -omega^2 * x (exact energy E = 0.5 * (v^2 + omega^2 * x^2))

Run:
    python fundamentals/level2_math/02_transforms_and_integration.py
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
def apply_rigid_transform(
    pts: wp.array(dtype=wp.vec3),
    xform: wp.transform,
    out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    out[i] = wp.transform_point(xform, pts[i])


@wp.kernel
def step_euler_and_rk4(
    x_euler: wp.array(dtype=float),
    v_euler: wp.array(dtype=float),
    x_rk4: wp.array(dtype=float),
    v_rk4: wp.array(dtype=float),
    omega2: wp.array(dtype=float),
    dt: float,
):
    i = wp.tid()
    w2 = omega2[i]

    # Symplectic Euler (velocity first, then position)
    ve = v_euler[i] + (-w2 * x_euler[i]) * dt
    xe = x_euler[i] + ve * dt
    x_euler[i] = xe
    v_euler[i] = ve

    # Classical RK4
    x = x_rk4[i]
    v = v_rk4[i]
    k1x, k1v = v, -w2 * x
    k2x, k2v = v + 0.5 * dt * k1v, -w2 * (x + 0.5 * dt * k1x)
    k3x, k3v = v + 0.5 * dt * k2v, -w2 * (x + 0.5 * dt * k2x)
    k4x, k4v = v + dt * k3v, -w2 * (x + dt * k3x)
    x_rk4[i] = x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    v_rk4[i] = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)


def run(device: str = "auto", steps: int = 500, dt: float = 0.05) -> dict[str, float]:
    dev = resolve_device(device)

    # 1. Transform demo
    pts = wp.array(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32), dtype=wp.vec3, device=dev)
    q = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.pi / 2.0))
    xf = wp.transform(wp.vec3(1.0, 2.0, 3.0), q)
    out = wp.zeros_like(pts)
    wp.launch(apply_rigid_transform, dim=3, inputs=[pts, xf, out], device=dev)

    # 2. Numerical integration accuracy across 100 oscillators with different frequencies
    n = 100
    omegas = np.linspace(0.5, 4.0, n, dtype=np.float32)
    w2 = omegas**2
    x0 = np.ones(n, dtype=np.float32)
    v0 = np.zeros(n, dtype=np.float32)
    e0 = 0.5 * (v0**2 + w2 * x0**2)

    xe = wp.array(x0, dtype=float, device=dev)
    ve = wp.array(v0, dtype=float, device=dev)
    xr = wp.array(x0, dtype=float, device=dev)
    vr = wp.array(v0, dtype=float, device=dev)
    w2_wp = wp.array(w2, dtype=float, device=dev)

    for _ in range(steps):
        wp.launch(step_euler_and_rk4, dim=n, inputs=[xe, ve, xr, vr, w2_wp, dt], device=dev)
    wp.synchronize()

    t_final = steps * dt
    exact_x = np.cos(omegas * t_final)
    err_euler = float(np.max(np.abs(xe.numpy() - exact_x)))
    err_rk4 = float(np.max(np.abs(xr.numpy() - exact_x)))

    energy_e = 0.5 * (ve.numpy() ** 2 + w2 * xe.numpy() ** 2)
    energy_r = 0.5 * (vr.numpy() ** 2 + w2 * xr.numpy() ** 2)
    drift_e = float(np.max(np.abs(energy_e - e0) / e0))
    drift_r = float(np.max(np.abs(energy_r - e0) / e0))

    print(f"Device: {dev} | T={t_final:.1f}s ({steps} steps, dt={dt})")
    print(f"  Transformed basis[0]: {np.round(out.numpy()[0], 4)}")
    print(f"  Symplectic Euler -> max pos err: {err_euler:.4f}, energy drift: {drift_e:.4%}")
    print(f"  RK4              -> max pos err: {err_rk4:.6f}, energy drift: {drift_r:.6%}")

    assert err_rk4 < err_euler
    return {"err_euler": err_euler, "err_rk4": err_rk4, "drift_euler": drift_e, "drift_rk4": drift_r}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rigid transforms and Euler vs RK4 integration.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run(args.device)
