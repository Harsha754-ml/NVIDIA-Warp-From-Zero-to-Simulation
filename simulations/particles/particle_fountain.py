"""Level 3.2 — GPU Particle Fountain (Continuous Emitter & Lifetime Recycling).

Features:
- Continuous particle emitter spawning particles in a cone using wp.rand_init/randf
- Particle age/lifetime tracking and automatic recycling on expiration
- Gravity, aerodynamic drag, and bouncing floor collisions
- Color gradient from hot white-gold at emission to cyan-blue as particles cool

Run:
    python simulations/particles/particle_fountain.py --preset medium --mp4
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
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device, scale_count


@wp.kernel
def update_fountain(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    age: wp.array(dtype=float),
    max_age: wp.array(dtype=float),
    dt: float,
    step: int,
    seed: int,
    restitution: float,
):
    i = wp.tid()
    state = wp.rand_init(seed + step * 9973, i)

    a = age[i] + dt
    life = max_age[i]

    if a >= life:
        # Respawn particle at fountain nozzle with randomized cone velocity
        a = wp.randf(state) * 0.05
        life = 1.6 + wp.randf(state) * 1.8
        angle = (wp.randf(state) - 0.5) * 0.65  # spread around +Y
        speed = 6.2 + wp.randf(state) * 3.0
        pos[i] = wp.vec3((wp.randf(state) - 0.5) * 0.18, 0.12, 0.0)
        vel[i] = wp.vec3(wp.sin(angle) * speed, wp.cos(angle) * speed, 0.0)
        age[i] = a
        max_age[i] = life
        return

    p = pos[i]
    v = vel[i]
    v = v + wp.vec3(0.0, -9.81, 0.0) * dt
    v = v * (1.0 - 0.18 * dt)  # slight air drag
    p = p + v * dt

    # Bounce on pool floor
    if p[1] < 0.05:
        p[1] = 0.05
        v[1] = wp.abs(v[1]) * restitution
        v[0] = v[0] * 0.85

    pos[i] = p
    vel[i] = v
    age[i] = a


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    n = scale_count(3500, cfg.preset, cfg.count, minimum=200)
    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps

    pos = wp.zeros(n, dtype=wp.vec3, device=dev)
    vel = wp.zeros(n, dtype=wp.vec3, device=dev)
    # Stagger initial ages so the fountain starts mid-burst
    rng = np.random.default_rng(cfg.seed)
    age = wp.array(rng.uniform(0.0, 2.5, n).astype(np.float32), dtype=float, device=dev)
    max_age = wp.array(rng.uniform(1.6, 3.0, n).astype(np.float32), dtype=float, device=dev)

    # Warm-up steps so frame 0 already shows a rich fountain arc
    for s in range(45):
        wp.launch(update_fountain, dim=n, inputs=[pos, vel, age, max_age, dt, s, cfg.seed, 0.48], device=dev)
    wp.synchronize()

    cmap = colormaps["plasma_r"]
    fig, ax = make_dark_figure(figsize=(8.0, 5.4), dpi=preset["dpi"], bg="#070a12")
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(0.0, 6.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("y (m)", color="#94a3b8", fontsize=9)
    ax.set_title(f"Particle Fountain Emitter  |  N={n:,}  ({dev})", color="#f8fafc", fontsize=11.5, fontweight="bold")
    # Nozzle pedestal
    ax.add_patch(
        __import__("matplotlib.patches").patches.Rectangle((-0.25, 0.0), 0.5, 0.22, color="#475569", zorder=3)
    )
    scatter = ax.scatter(np.zeros(n), np.zeros(n), s=max(4, 18000 // max(n, 1)), c=cmap(np.zeros(n)), alpha=0.82, edgecolors="none")
    info_txt = ax.text(0.02, 0.94, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        wp.launch(update_fountain, dim=n, inputs=[pos, vel, age, max_age, dt, 45 + f, cfg.seed, 0.48], device=dev)
        wp.synchronize()
        p = pos.numpy()
        frac = np.clip(age.numpy() / np.maximum(max_age.numpy(), 1e-4), 0.0, 1.0)
        scatter.set_offsets(p[:, :2])
        scatter.set_facecolors(cmap(frac))
        info_txt.set_text(f"t = {f * dt:4.2f}s | active = {n:,} | recycled emitter")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "particle_fountain",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "particle_fountain", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Particle fountain emitter simulation.")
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
