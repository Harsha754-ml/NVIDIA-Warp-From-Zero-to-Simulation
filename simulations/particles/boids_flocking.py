"""Level 3.4 — Boids Flocking & Swarm Behavior (HashGrid Accelerated).

Implements Craig Reynolds' three classic flocking rules in parallel on the GPU:
1. Separation — avoid crowding nearby neighbors
2. Alignment  — match average velocity of nearby flockmates
3. Cohesion   — steer toward the center of mass of nearby flockmates

Run:
    python simulations/particles/boids_flocking.py --preset medium --mp4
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

WORLD = 10.0


@wp.kernel
def update_boids(
    grid: wp.handle,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    pos_out: wp.array(dtype=wp.vec3),
    vel_out: wp.array(dtype=wp.vec3),
    neighbor_r: float,
    sep_r: float,
    dt: float,
    world: float,
):
    i = wp.tid()
    p = pos[i]
    v = vel[i]

    sep = wp.vec3(0.0, 0.0, 0.0)
    ali = wp.vec3(0.0, 0.0, 0.0)
    coh = wp.vec3(0.0, 0.0, 0.0)
    count = int(0)

    for j in wp.hash_grid_query(grid, p, neighbor_r):
        if j != i:
            d = pos[j] - p
            dist = wp.length(d)
            if 1e-5 < dist < neighbor_r:
                count += 1
                ali = ali + vel[j]
                coh = coh + pos[j]
                if dist < sep_r:
                    sep = sep - (d / (dist * dist))

    steer = wp.vec3(0.0, 0.0, 0.0)
    if count > 0:
        inv_c = 1.0 / float(count)
        ali = ali * inv_c - v
        coh = coh * inv_c - p
        steer = steer + sep * 1.4 + ali * 1.6 + coh * 0.85

    # Soft turning bias inside walls so flock glides cleanly without teleporting
    margin = 1.2
    if p[0] < margin:
        steer[0] += 5.0
    elif p[0] > world - margin:
        steer[0] -= 5.0
    if p[1] < margin:
        steer[1] += 5.0
    elif p[1] > world - margin:
        steer[1] -= 5.0

    v = v + steer * dt
    speed = wp.length(v)
    if speed > 4.2:
        v = v * (4.2 / speed)
    elif speed < 1.8 and speed > 1e-5:
        v = v * (1.8 / speed)

    p = p + v * dt
    p[0] = wp.clamp(p[0], 0.05, world - 0.05)
    p[1] = wp.clamp(p[1], 0.05, world - 0.05)
    p[2] = 0.0
    v[2] = 0.0

    pos_out[i] = p
    vel_out[i] = v


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)
    rng = set_seed(cfg.seed)

    n = scale_count(420, cfg.preset, cfg.count, minimum=50)
    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.5
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps

    pos_np = np.zeros((n, 3), dtype=np.float32)
    pos_np[:, 0] = rng.uniform(1.5, WORLD - 1.5, n)
    pos_np[:, 1] = rng.uniform(1.5, WORLD - 1.5, n)
    ang = rng.uniform(0, 2 * np.pi, n)
    vel_np = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], axis=1).astype(np.float32) * 2.8

    pos_a = wp.array(pos_np, dtype=wp.vec3, device=dev)
    vel_a = wp.array(vel_np, dtype=wp.vec3, device=dev)
    pos_b = wp.zeros_like(pos_a)
    vel_b = wp.zeros_like(vel_a)
    grid = wp.HashGrid(dim_x=24, dim_y=24, dim_z=1, device=dev)

    cmap = colormaps["hsv"]
    fig, ax = make_dark_figure(figsize=(7.2, 6.2), dpi=preset["dpi"], bg="#071019")
    ax.set_xlim(0, WORLD)
    ax.set_ylim(0, WORLD)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Boids Flocking (HashGrid)  |  N={n}  ({dev})", color="#f8fafc", fontsize=11.5, fontweight="bold")
    quiver = ax.quiver(
        pos_np[:, 0],
        pos_np[:, 1],
        vel_np[:, 0],
        vel_np[:, 1],
        color=cmap((ang % (2 * np.pi)) / (2 * np.pi)),
        scale=36,
        width=0.0045,
        headwidth=4.0,
        headlength=5.0,
    )
    info_txt = ax.text(0.02, 0.94, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        grid.build(pos_a, 1.1)
        wp.launch(
            update_boids,
            dim=n,
            inputs=[grid.id, pos_a, vel_a, pos_b, vel_b, 1.1, 0.42, dt, WORLD],
            device=dev,
        )
        pos_a, pos_b = pos_b, pos_a
        vel_a, vel_b = vel_b, vel_a
        wp.synchronize()
        p = pos_a.numpy()
        v = vel_a.numpy()
        heading = (np.arctan2(v[:, 1], v[:, 0]) + np.pi) / (2.0 * np.pi)
        quiver.set_offsets(p[:, :2])
        quiver.set_UVC(v[:, 0], v[:, 1])
        quiver.set_color(cmap(heading))
        # Measure flock alignment order parameter |mean(v_hat)|
        norms = np.maximum(np.linalg.norm(v[:, :2], axis=1, keepdims=True), 1e-5)
        order = float(np.linalg.norm((v[:, :2] / norms).mean(axis=0)))
        info_txt.set_text(f"t = {f * dt:4.2f}s | alignment order = {order:.2f}")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "boids_flocking",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "boids_flocking", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Boids flocking simulation with HashGrid.")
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
