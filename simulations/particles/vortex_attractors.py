"""Level 3.3 — Dual Vortex & Attractor/Repeller Particle Field.

Particles swirl under two orbiting attractors/repellers combining radial
attraction/repulsion with tangential vortex curl.

Run:
    python simulations/particles/vortex_attractors.py --preset medium --mp4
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
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device, scale_count, set_seed


@wp.kernel
def step_vortex(
    pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    a1: wp.vec2,
    a2: wp.vec2,
    strength1: float,
    strength2: float,
    dt: float,
):
    i = wp.tid()
    p = pos[i]
    v = vel[i]

    # Attractor 1 (attractive + counterclockwise vortex)
    d1 = a1 - p
    r1 = wp.length(d1)
    if r1 > 0.08:
        dir1 = d1 / r1
        tan1 = wp.vec2(-dir1[1], dir1[0])
        falloff1 = strength1 / (0.6 + r1 * r1)
        v = v + (dir1 * 0.55 + tan1 * 1.15) * falloff1 * dt

    # Attractor 2 (mildly repulsive + clockwise vortex)
    d2 = a2 - p
    r2 = wp.length(d2)
    if r2 > 0.08:
        dir2 = d2 / r2
        tan2 = wp.vec2(dir2[1], -dir2[0])
        falloff2 = strength2 / (0.6 + r2 * r2)
        v = v + (-dir2 * 0.35 + tan2 * 1.10) * falloff2 * dt

    # Mild confining force near domain center
    v = v - p * 0.12 * dt
    v = v * 0.985
    p = p + v * dt

    # Soft wrap/bounce in [-5, 5]^2
    if p[0] < -5.0:
        p[0] = -5.0
        v[0] = wp.abs(v[0]) * 0.7
    elif p[0] > 5.0:
        p[0] = 5.0
        v[0] = -wp.abs(v[0]) * 0.7
    if p[1] < -5.0:
        p[1] = -5.0
        v[1] = wp.abs(v[1]) * 0.7
    elif p[1] > 5.0:
        p[1] = 5.0
        v[1] = -wp.abs(v[1]) * 0.7

    pos[i] = p
    vel[i] = v


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)
    rng = set_seed(cfg.seed)

    n = scale_count(6000, cfg.preset, cfg.count, minimum=300)
    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps

    angles = rng.uniform(0, 2 * np.pi, n)
    radii = rng.uniform(0.6, 4.2, n)
    pos_np = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1).astype(np.float32)
    vel_np = np.stack([-np.sin(angles), np.cos(angles)], axis=1).astype(np.float32) * 1.4

    pos = wp.array(pos_np, dtype=wp.vec2, device=dev)
    vel = wp.array(vel_np, dtype=wp.vec2, device=dev)

    cmap = colormaps["cool"]
    fig, ax = make_dark_figure(figsize=(6.8, 6.2), dpi=preset["dpi"], bg="#05070e")
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-5.2, 5.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Dual Vortex & Attractor/Repeller  |  N={n:,}  ({dev})", color="#f8fafc", fontsize=11.0, fontweight="bold")
    scatter = ax.scatter(pos_np[:, 0], pos_np[:, 1], s=max(1.5, 14000 // max(n, 1)), c=cmap(np.zeros(n)), alpha=0.72, edgecolors="none")
    (m1,) = ax.plot([], [], "o", color="#22c55e", markersize=9, markeredgecolor="white", markeredgewidth=0.8, label="Attractor + CCW")
    (m2,) = ax.plot([], [], "o", color="#f97316", markersize=9, markeredgecolor="white", markeredgewidth=0.8, label="Repeller + CW")
    ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        t = f * dt
        a1 = wp.vec2(float(2.1 * np.cos(t * 0.9)), float(1.6 * np.sin(t * 0.9)))
        a2 = wp.vec2(float(-2.1 * np.cos(t * 0.9)), float(-1.6 * np.sin(t * 0.9)))
        for _ in range(2):
            wp.launch(step_vortex, dim=n, inputs=[pos, vel, a1, a2, 14.0, 12.0, dt * 0.5], device=dev)
        wp.synchronize()
        p = pos.numpy()
        speed = np.linalg.norm(vel.numpy(), axis=1)
        scatter.set_offsets(p)
        scatter.set_facecolors(cmap(np.clip(speed / 6.5, 0.0, 1.0)))
        m1.set_data([a1[0]], [a1[1]])
        m2.set_data([a2[0]], [a2[1]])
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "vortex_attractors",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "vortex_attractors", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dual vortex attractor/repeller simulation.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mp4", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    print(
        run_simulation(
            SimConfig(
                device=args.device,
                preset=args.preset,
                count=args.count,
                duration=args.duration,
                fps=args.fps,
                seed=args.seed,
                export_gif=not args.no_gif,
                export_mp4=args.mp4,
            )
        )
    )
