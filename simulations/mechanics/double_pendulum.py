"""Level 4.2 — Parallel Double Pendulum Ensemble (Chaos & Sensitivity to Initial Conditions).

Integrates an ensemble of double pendulums in parallel on the GPU using 4th-order
Runge-Kutta (RK4). Pendulums differ in initial angle by only 0.002 radians — yet
rapidly diverge into completely different trajectories (deterministic chaos).

Run:
    python simulations/mechanics/double_pendulum.py --preset medium --mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
from matplotlib import colormaps

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import export_visual_outputs, fig_to_rgb, make_dark_figure
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device


@wp.func
def dp_deriv(s: wp.vec4, g: float, l1: float, l2: float, m1: float, m2: float) -> wp.vec4:
    """State s = (theta1, omega1, theta2, omega2) derivative for a double pendulum."""
    t1, w1, t2, w2 = s[0], s[1], s[2], s[3]
    delta = t1 - t2
    sin_d = wp.sin(delta)
    cos_d = wp.cos(delta)
    denom = 2.0 * m1 + m2 - m2 * wp.cos(2.0 * delta)

    dw1 = (
        -g * (2.0 * m1 + m2) * wp.sin(t1)
        - m2 * g * wp.sin(t1 - 2.0 * t2)
        - 2.0 * sin_d * m2 * (w2 * w2 * l2 + w1 * w1 * l1 * cos_d)
    ) / (l1 * denom)

    dw2 = (
        2.0 * sin_d * (
            w1 * w1 * l1 * (m1 + m2)
            + g * (m1 + m2) * wp.cos(t1)
            + w2 * w2 * l2 * m2 * cos_d
        )
    ) / (l2 * denom)

    return wp.vec4(w1, dw1, w2, dw2)


@wp.kernel
def step_double_pendulums(
    states: wp.array(dtype=wp.vec4),
    tips: wp.array(dtype=wp.vec2),
    elbows: wp.array(dtype=wp.vec2),
    g: float,
    l1: float,
    l2: float,
    m1: float,
    m2: float,
    dt: float,
):
    i = wp.tid()
    s = states[i]
    k1 = dp_deriv(s, g, l1, l2, m1, m2)
    k2 = dp_deriv(s + k1 * (0.5 * dt), g, l1, l2, m1, m2)
    k3 = dp_deriv(s + k2 * (0.5 * dt), g, l1, l2, m1, m2)
    k4 = dp_deriv(s + k3 * dt, g, l1, l2, m1, m2)
    s = s + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)
    states[i] = s

    x1 = l1 * wp.sin(s[0])
    y1 = -l1 * wp.cos(s[0])
    x2 = x1 + l2 * wp.sin(s[2])
    y2 = y1 - l2 * wp.cos(s[2])
    elbows[i] = wp.vec2(x1, y1)
    tips[i] = wp.vec2(x2, y2)


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    n = 12
    l1, l2 = 1.0, 1.0
    m1, m2 = 1.0, 1.0
    g = 9.81
    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 6.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 8

    # Tiny 0.002 rad spread around theta1=2.2, theta2=2.25
    init = np.zeros((n, 4), dtype=np.float32)
    init[:, 0] = 2.20 + np.linspace(-0.011, 0.011, n)
    init[:, 2] = 2.25

    states = wp.array(init, dtype=wp.vec4, device=dev)
    elbows = wp.zeros(n, dtype=wp.vec2, device=dev)
    tips = wp.zeros(n, dtype=wp.vec2, device=dev)

    cmap = colormaps["plasma"]
    colors = cmap(np.linspace(0.15, 0.98, n))

    fig, ax = make_dark_figure(figsize=(6.8, 6.2), dpi=preset["dpi"], bg="#070a12")
    ax.set_xlim(-2.35, 2.35)
    ax.set_ylim(-2.35, 2.35)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"Double Pendulum Chaos Ensemble  |  Δθ₀ = 0.002 rad  ({dev})",
        color="#f8fafc",
        fontsize=11.0,
        fontweight="bold",
    )
    ax.plot(0, 0, "o", color="#f8fafc", markersize=6, zorder=10)
    rod_lines = [ax.plot([], [], "-", color=colors[k], linewidth=1.7, alpha=0.85)[0] for k in range(n)]
    trail_lines = [ax.plot([], [], "-", color=colors[k], linewidth=1.0, alpha=0.45)[0] for k in range(n)]
    bobs = ax.scatter(np.zeros(n), np.zeros(n), s=28, c=colors, zorder=8)
    info = ax.text(0.02, 0.94, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    trail_len = 36
    tip_hist: list[np.ndarray] = []
    frames: list[np.ndarray] = []

    for f in range(n_frames):
        for _ in range(substeps):
            wp.launch(
                step_double_pendulums,
                dim=n,
                inputs=[states, tips, elbows, g, l1, l2, m1, m2, dt / substeps],
                device=dev,
            )
        wp.synchronize()
        e_np = elbows.numpy()
        t_np = tips.numpy()
        tip_hist.append(t_np.copy())
        if len(tip_hist) > trail_len:
            tip_hist.pop(0)
        hist_arr = np.stack(tip_hist, axis=0)
        for k in range(n):
            rod_lines[k].set_data([0.0, e_np[k, 0], t_np[k, 0]], [0.0, e_np[k, 1], t_np[k, 1]])
            trail_lines[k].set_data(hist_arr[:, k, 0], hist_arr[:, k, 1])
        bobs.set_offsets(t_np)
        spread = float(np.linalg.norm(t_np.std(axis=0)))
        info.set_text(f"t = {f * dt:4.2f}s | tip spread σ = {spread:.3f} m")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "double_pendulum",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "double_pendulum", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel double pendulum chaos simulation.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--mp4", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    print(
        run_simulation(
            SimConfig(
                device=args.device,
                preset=args.preset,
                duration=args.duration,
                fps=args.fps,
                export_gif=not args.no_gif,
                export_mp4=args.mp4,
            )
        )
    )
