"""Level 3.1 — Bouncing Particles Under Gravity with Particle-to-Particle Collisions.

Features:
- Multiple particles under gravity inside a 2D bounding box
- Wall restitution and friction
- Spatial-hash-accelerated elastic particle-to-particle collisions
- Color mapped to kinetic speed

Run:
    python simulations/particles/bouncing_particles.py --preset medium --mp4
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

WORLD_W = 10.0
WORLD_H = 7.0
GRAVITY = -9.81


@wp.kernel
def resolve_particle_collisions(
    grid: wp.handle,
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    radius: float,
    restitution: float,
    dt: float,
):
    """Push overlapping particles apart using a soft penalty impulse via HashGrid."""
    i = wp.tid()
    p = positions[i]
    v = velocities[i]
    min_dist = 2.0 * radius
    dv = wp.vec3(0.0, 0.0, 0.0)

    for j in wp.hash_grid_query(grid, p, min_dist):
        if j != i:
            delta = p - positions[j]
            dist = wp.length(delta)
            if 1e-5 < dist < min_dist:
                n = delta / dist
                overlap = min_dist - dist
                # Spring repulsion + relative velocity damping along contact normal
                rel_v = v - velocities[j]
                vn = wp.dot(rel_v, n)
                dv = dv + n * (overlap * 260.0) * dt
                if vn < 0.0:
                    dv = dv - n * ((1.0 + restitution) * 0.5 * vn)

    velocities[i] = v + dv


@wp.kernel
def integrate_bouncing(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    dt: float,
    world_w: float,
    world_h: float,
    radius: float,
    restitution: float,
):
    i = wp.tid()
    p = positions[i]
    v = velocities[i]

    v = v + wp.vec3(0.0, GRAVITY, 0.0) * dt
    v = v * 0.999
    p = p + v * dt

    # Floor & ceiling
    if p[1] < radius:
        p[1] = radius
        v[1] = wp.abs(v[1]) * restitution
        v[0] = v[0] * 0.992
    elif p[1] > world_h - radius:
        p[1] = world_h - radius
        v[1] = -wp.abs(v[1]) * restitution

    # Left & right walls
    if p[0] < radius:
        p[0] = radius
        v[0] = wp.abs(v[0]) * restitution
    elif p[0] > world_w - radius:
        p[0] = world_w - radius
        v[0] = -wp.abs(v[0]) * restitution

    p[2] = 0.0
    v[2] = 0.0
    positions[i] = p
    velocities[i] = v


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)
    rng = set_seed(cfg.seed)

    n = scale_count(450, cfg.preset, cfg.count, minimum=40)
    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 4
    sub_dt = dt / substeps
    radius = 0.14 if n <= 600 else 0.10
    restitution = 0.78

    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(radius + 0.4, WORLD_W - radius - 0.4, n)
    pos_np[:, 1] = rng.uniform(WORLD_H * 0.45, WORLD_H - radius - 0.3, n)
    vel_np = np.zeros((n, 3), dtype=np.float32)
    vel_np[:, 0] = rng.uniform(-3.5, 3.5, n)
    vel_np[:, 1] = rng.uniform(-1.5, 2.5, n)

    positions = wp.array(pos_np, dtype=wp.vec3, device=dev)
    velocities = wp.array(vel_np, dtype=wp.vec3, device=dev)
    grid = wp.HashGrid(dim_x=32, dim_y=24, dim_z=1, device=dev)

    cmap = colormaps["turbo"]
    fig, ax = make_dark_figure(figsize=(8.0, 5.4), dpi=preset["dpi"])
    ax.set_xlim(0, WORLD_W)
    ax.set_ylim(0, WORLD_H)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("y (m)", color="#94a3b8", fontsize=9)
    ax.set_title(f"Bouncing Particles with Collisions  |  N={n}  ({dev})", color="#f8fafc", fontsize=11.5, fontweight="bold")
    scatter = ax.scatter(pos_np[:, 0], pos_np[:, 1], s=max(16, 12000 // max(n, 1)), c=cmap(np.zeros(n)), edgecolors="none", alpha=0.92)
    time_txt = ax.text(0.02, 0.94, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(substeps):
            grid.build(positions, 2.0 * radius)
            wp.launch(
                resolve_particle_collisions,
                dim=n,
                inputs=[grid.id, positions, velocities, radius, restitution, sub_dt],
                device=dev,
            )
            wp.launch(
                integrate_bouncing,
                dim=n,
                inputs=[positions, velocities, sub_dt, WORLD_W, WORLD_H, radius, restitution],
                device=dev,
            )
        wp.synchronize()
        p = positions.numpy()
        v = velocities.numpy()
        speed = np.linalg.norm(v[:, :2], axis=1)
        scatter.set_offsets(p[:, :2])
        scatter.set_facecolors(cmap(np.clip(speed / 9.0, 0.0, 1.0)))
        time_txt.set_text(f"t = {f * dt:4.2f}s | mean v = {speed.mean():4.2f} m/s")
        if not cfg.headless or cfg.export_gif or cfg.export_mp4 or cfg.export_png:
            frames.append(fig_to_rgb(fig))

    outputs = {}
    if cfg.export_gif or cfg.export_mp4 or cfg.export_png:
        dirs = ensure_output_dirs(cfg.output_dir)
        outputs = export_visual_outputs(
            frames,
            "bouncing_particles",
            dirs,
            fps=fps,
            gif_width=cfg.gif_width or preset["gif_width"],
            mp4_width=preset["video_width"],
            export_gif=cfg.export_gif,
            export_mp4=cfg.export_mp4,
            export_png=cfg.export_png,
        )
    return {"name": "bouncing_particles", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bouncing particles with HashGrid collisions.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mp4", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    res = run_simulation(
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
    print(res)
