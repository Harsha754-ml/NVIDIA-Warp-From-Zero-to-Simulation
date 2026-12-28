"""Level 3.5 — GPU N-Body Gravitational Galaxy Simulation.

Simulates two rotating disk clusters interacting under softened Newtonian gravity:
    a_i = sum_j G * m_j * (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)

Because all-pairs gravity is embarrassingly parallel per target body i,
GPUs evaluate millions of pair interactions per frame effortlessly.

Run:
    python simulations/particles/nbody_gravity.py --preset medium --mp4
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
def compute_nbody_accel(
    pos: wp.array(dtype=wp.vec2),
    mass: wp.array(dtype=float),
    acc: wp.array(dtype=wp.vec2),
    n: int,
    g_const: float,
    eps2: float,
):
    i = wp.tid()
    pi = pos[i]
    ai = wp.vec2(0.0, 0.0)
    for j in range(n):
        if j != i:
            d = pos[j] - pi
            r2 = wp.dot(d, d) + eps2
            inv_r = 1.0 / wp.sqrt(r2)
            inv_r3 = inv_r * inv_r * inv_r
            ai = ai + d * (g_const * mass[j] * inv_r3)
    acc[i] = ai


@wp.kernel
def kick_drift(
    pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    acc: wp.array(dtype=wp.vec2),
    dt: float,
):
    i = wp.tid()
    v = vel[i] + acc[i] * dt
    pos[i] = pos[i] + v * dt
    vel[i] = v


def _make_galaxy(rng: np.random.Generator, count: int, center: tuple[float, float], drift: tuple[float, float], spin: float):
    r = rng.uniform(0.25, 2.2, count) ** 0.85
    theta = rng.uniform(0.0, 2.0 * np.pi, count)
    x = center[0] + r * np.cos(theta)
    y = center[1] + r * np.sin(theta)
    # Approximate circular orbital speed around central mass
    v_orb = spin * np.sqrt(18.0 / (r + 0.35))
    vx = drift[0] - v_orb * np.sin(theta)
    vy = drift[1] + v_orb * np.cos(theta)
    pos = np.stack([x, y], axis=1).astype(np.float32)
    vel = np.stack([vx, vy], axis=1).astype(np.float32)
    mass = np.full(count, 0.04, dtype=np.float32)
    # Heavy core at index 0
    pos[0] = np.array(center, dtype=np.float32)
    vel[0] = np.array(drift, dtype=np.float32)
    mass[0] = 16.0
    return pos, vel, mass


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)
    rng = set_seed(cfg.seed)

    # Keep CPU runs nimble while GPU scales easily
    base = 700 if dev.startswith("cuda") else 220
    n = scale_count(base, cfg.preset, cfg.count, minimum=60)
    half = n // 2
    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.5
    n_frames = max(1, int(round(duration * fps)))
    dt = 0.025

    p1, v1, m1 = _make_galaxy(rng, half, (-2.6, 0.65), (0.85, -0.18), 1.0)
    p2, v2, m2 = _make_galaxy(rng, n - half, (2.6, -0.65), (-0.85, 0.18), -1.0)
    pos_np = np.concatenate([p1, p2], axis=0)
    vel_np = np.concatenate([v1, v2], axis=0)
    mass_np = np.concatenate([m1, m2], axis=0)
    cluster_id = np.concatenate([np.zeros(half), np.ones(n - half)])

    pos = wp.array(pos_np, dtype=wp.vec2, device=dev)
    vel = wp.array(vel_np, dtype=wp.vec2, device=dev)
    mass = wp.array(mass_np, dtype=float, device=dev)
    acc = wp.zeros_like(pos)

    colors = np.zeros((n, 4), dtype=np.float32)
    colors[cluster_id == 0] = colormaps["cool"](0.15)
    colors[cluster_id == 1] = colormaps["autumn"](0.55)
    colors[0] = [1.0, 1.0, 1.0, 1.0]
    colors[half] = [1.0, 1.0, 0.85, 1.0]
    sizes = np.full(n, max(4.0, 7500.0 / max(n, 1)), dtype=np.float32)
    sizes[0] = 48.0
    sizes[half] = 48.0

    fig, ax = make_dark_figure(figsize=(7.2, 6.0), dpi=preset["dpi"], bg="#03050a")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-5.4, 5.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"N-Body Galaxy Collision  |  N={n} bodies  ({dev})", color="#f8fafc", fontsize=11.5, fontweight="bold")
    scatter = ax.scatter(pos_np[:, 0], pos_np[:, 1], s=sizes, c=colors, edgecolors="none", alpha=0.88)
    info_txt = ax.text(0.02, 0.94, "", transform=ax.transAxes, color="#cbd5e1", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(2):
            wp.launch(compute_nbody_accel, dim=n, inputs=[pos, mass, acc, n, 1.0, 0.08], device=dev)
            wp.launch(kick_drift, dim=n, inputs=[pos, vel, acc, dt * 0.5], device=dev)
        wp.synchronize()
        scatter.set_offsets(pos.numpy())
        info_txt.set_text(f"t = {f * dt:4.2f} | pairs/substep = {n * n:,}")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "nbody_gravity",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "nbody_gravity", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="N-Body gravitational galaxy collision.")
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
