"""Level 4.1 — Batched Projectile Motion with Aerodynamic Drag (GPU Ensemble).

Launches a sweep of projectiles simultaneously across launch angles [15..80 deg]
in parallel, comparing ideal vacuum trajectories (exact parabola) against
quadratic air drag. Highlights why 45 deg is optimal only without drag.

Run:
    python simulations/mechanics/projectile_motion.py --preset medium --mp4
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


@wp.kernel
def step_projectiles(
    pos_ideal: wp.array(dtype=wp.vec2),
    vel_ideal: wp.array(dtype=wp.vec2),
    pos_drag: wp.array(dtype=wp.vec2),
    vel_drag: wp.array(dtype=wp.vec2),
    drag_k: float,
    g: float,
    dt: float,
):
    i = wp.tid()

    # Ideal vacuum trajectory
    pi = pos_ideal[i]
    vi = vel_ideal[i]
    if pi[1] >= 0.0 or vi[1] > 0.0:
        vi = vi + wp.vec2(0.0, g) * dt
        pi = pi + vi * dt
        if pi[1] < 0.0:
            pi[1] = 0.0
            vi = wp.vec2(0.0, 0.0)
    pos_ideal[i] = pi
    vel_ideal[i] = vi

    # Quadratic air drag trajectory: a = g - k * |v| * v
    pd = pos_drag[i]
    vd = vel_drag[i]
    if pd[1] >= 0.0 or vd[1] > 0.0:
        spd = wp.length(vd)
        acc = wp.vec2(0.0, g) - vd * (drag_k * spd)
        vd = vd + acc * dt
        pd = pd + vd * dt
        if pd[1] < 0.0:
            pd[1] = 0.0
            vd = wp.vec2(0.0, 0.0)
    pos_drag[i] = pd
    vel_drag[i] = vd


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    angles_deg = np.linspace(15.0, 80.0, 14, dtype=np.float32)
    angles = np.deg2rad(angles_deg)
    n = len(angles)
    v0 = 24.0
    g = -9.81
    drag_k = 0.028

    vel0 = np.stack([v0 * np.cos(angles), v0 * np.sin(angles)], axis=1).astype(np.float32)
    pos0 = np.zeros((n, 2), dtype=np.float32)

    p_ideal = wp.array(pos0, dtype=wp.vec2, device=dev)
    v_ideal = wp.array(vel0, dtype=wp.vec2, device=dev)
    p_drag = wp.array(pos0, dtype=wp.vec2, device=dev)
    v_drag = wp.array(vel0, dtype=wp.vec2, device=dev)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 4

    cmap = colormaps["viridis"]
    colors = cmap(np.linspace(0.1, 0.95, n))

    fig, ax = make_dark_figure(figsize=(8.6, 4.8), dpi=preset["dpi"])
    ax.set_xlim(0.0, 62.0)
    ax.set_ylim(0.0, 31.0)
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.6)
    ax.set_xlabel("Horizontal Range x (m)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Height y (m)", color="#94a3b8", fontsize=9)
    ax.set_title(
        f"Projectile Motion: Vacuum (dashed) vs Quadratic Drag (solid)  |  v₀={v0:.0f} m/s  ({dev})",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
    )

    hist_i = [pos0.copy()]
    hist_d = [pos0.copy()]
    lines_i = [ax.plot([], [], "--", color=colors[k], alpha=0.45, linewidth=1.2)[0] for k in range(n)]
    lines_d = [ax.plot([], [], "-", color=colors[k], alpha=0.95, linewidth=1.9)[0] for k in range(n)]
    heads_d = ax.scatter(pos0[:, 0], pos0[:, 1], s=28, c=colors, zorder=5)
    # Legend proxies
    ax.plot([], [], "--", color="#cbd5e1", linewidth=1.3, label="Vacuum (no drag)")
    ax.plot([], [], "-", color="#38bdf8", linewidth=2.0, label=f"Quadratic drag (k={drag_k})")
    ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    info = ax.text(0.02, 0.92, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(substeps):
            wp.launch(step_projectiles, dim=n, inputs=[p_ideal, v_ideal, p_drag, v_drag, drag_k, g, dt / substeps], device=dev)
        wp.synchronize()
        hi = p_ideal.numpy().copy()
        hd = p_drag.numpy().copy()
        hist_i.append(hi)
        hist_d.append(hd)
        ai = np.stack(hist_i, axis=0)
        ad = np.stack(hist_d, axis=0)
        for k in range(n):
            lines_i[k].set_data(ai[:, k, 0], ai[:, k, 1])
            lines_d[k].set_data(ad[:, k, 0], ad[:, k, 1])
        heads_d.set_offsets(hd)
        best_i = int(np.argmax(hi[:, 0]))
        best_d = int(np.argmax(hd[:, 0]))
        info.set_text(
            f"t = {f * dt:4.2f}s | best vacuum: {angles_deg[best_i]:.0f}° ({hi[best_i,0]:.1f}m) | best drag: {angles_deg[best_d]:.0f}° ({hd[best_d,0]:.1f}m)"
        )
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "projectile_motion",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "projectile_motion", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Projectile motion ensemble (vacuum vs drag).")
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
