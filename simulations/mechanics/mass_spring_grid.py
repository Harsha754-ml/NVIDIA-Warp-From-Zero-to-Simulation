"""Level 4.3 — 2D Mass-Spring-Damper Lattice Simulation.

Demonstrates Hooke's law springs with velocity damping accumulated safely
across parallel edge threads using wp.atomic_add.

Run:
    python simulations/mechanics/mass_spring_grid.py --preset medium --mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
from matplotlib import colormaps
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import export_visual_outputs, fig_to_rgb, make_dark_figure
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device


@wp.kernel
def compute_spring_forces(
    pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    forces: wp.array(dtype=wp.vec2),
    edge_i: wp.array(dtype=int),
    edge_j: wp.array(dtype=int),
    rest_len: wp.array(dtype=float),
    stiffness: float,
    damping: float,
):
    e = wp.tid()
    a = edge_i[e]
    b = edge_j[e]
    d = pos[b] - pos[a]
    dist = wp.length(d)
    if dist < 1e-6:
        return
    n = d / dist
    stretch = dist - rest_len[e]
    rel_v = wp.dot(vel[b] - vel[a], n)
    f = n * (stiffness * stretch + damping * rel_v)
    wp.atomic_add(forces, a, f)
    wp.atomic_add(forces, b, -f)


@wp.kernel
def integrate_masses(
    pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    forces: wp.array(dtype=wp.vec2),
    inv_mass: wp.array(dtype=float),
    gravity: float,
    dt: float,
):
    i = wp.tid()
    im = inv_mass[i]
    if im == 0.0:
        forces[i] = wp.vec2(0.0, 0.0)
        return
    v = vel[i] + (forces[i] * im + wp.vec2(0.0, gravity)) * dt
    v = v * 0.9995
    p = pos[i] + v * dt
    if p[1] < 0.05:
        p[1] = 0.05
        v[1] = wp.abs(v[1]) * 0.45
        v[0] = v[0] * 0.9
    pos[i] = p
    vel[i] = v
    forces[i] = wp.vec2(0.0, 0.0)


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    nx, ny = 9, 6
    spacing = 0.55
    pos_np = np.array(
        [[(x - (nx - 1) * 0.5) * spacing, 3.6 + (y - ny + 1) * spacing] for y in range(ny) for x in range(nx)],
        dtype=np.float32,
    )
    # Drop the lattice with a slight initial tilt and spin for bouncy deformation
    theta = 0.28
    c, s = np.cos(theta), np.sin(theta)
    center = pos_np.mean(axis=0)
    rel = pos_np - center
    pos_np[:, 0] = center[0] + rel[:, 0] * c - rel[:, 1] * s
    pos_np[:, 1] = center[1] + rel[:, 0] * s + rel[:, 1] * c + 0.6

    edges_a, edges_b, rest = [], [], []
    def idx(x, y):
        return y * nx + x
    for y in range(ny):
        for x in range(nx):
            for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
                xx, yy = x + dx, y + dy
                if 0 <= xx < nx and 0 <= yy < ny:
                    a, b = idx(x, y), idx(xx, yy)
                    edges_a.append(a)
                    edges_b.append(b)
                    rest.append(float(np.linalg.norm(pos_np[b] - pos_np[a])))

    n = len(pos_np)
    inv_m = np.ones(n, dtype=np.float32)

    pos = wp.array(pos_np, dtype=wp.vec2, device=dev)
    vel = wp.zeros(n, dtype=wp.vec2, device=dev)
    forces = wp.zeros(n, dtype=wp.vec2, device=dev)
    inv_mass = wp.array(inv_m, dtype=float, device=dev)
    ei = wp.array(np.array(edges_a, dtype=np.int32), dtype=int, device=dev)
    ej = wp.array(np.array(edges_b, dtype=np.int32), dtype=int, device=dev)
    rl = wp.array(np.array(rest, dtype=np.float32), dtype=float, device=dev)
    rest_np = np.array(rest, dtype=np.float32)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 16
    sub_dt = dt / substeps

    cmap = colormaps["coolwarm"]
    fig, ax = make_dark_figure(figsize=(7.6, 5.2), dpi=preset["dpi"])
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(0.0, 5.0)
    ax.set_aspect("equal")
    ax.axhline(0.05, color="#475569", linewidth=2.0)
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("y (m)", color="#94a3b8", fontsize=9)
    ax.set_title(
        f"2D Mass-Spring Lattice Drop  |  {n} masses, {len(edges_a)} springs  ({dev})",
        color="#f8fafc",
        fontsize=11.0,
        fontweight="bold",
    )
    segs = np.stack([pos_np[edges_a], pos_np[edges_b]], axis=1)
    lc = LineCollection(segs, linewidths=1.5, colors=cmap(np.full(len(edges_a), 0.5)))
    ax.add_collection(lc)
    pts = ax.scatter(pos_np[:, 0], pos_np[:, 1], s=26, c="#38bdf8", zorder=5)
    info = ax.text(0.02, 0.93, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(substeps):
            wp.launch(compute_spring_forces, dim=len(edges_a), inputs=[pos, vel, forces, ei, ej, rl, 420.0, 3.2], device=dev)
            wp.launch(integrate_masses, dim=n, inputs=[pos, vel, forces, inv_mass, -9.81, sub_dt], device=dev)
        wp.synchronize()
        p = pos.numpy()
        segs = np.stack([p[edges_a], p[edges_b]], axis=1)
        cur_len = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
        strain = np.clip((cur_len - rest_np) / np.maximum(rest_np, 1e-4) * 3.0 + 0.5, 0.0, 1.0)
        lc.set_segments(segs)
        lc.set_color(cmap(strain))
        pts.set_offsets(p)
        info.set_text(f"t = {f * dt:4.2f}s | max strain = {np.max(np.abs(cur_len - rest_np) / rest_np):.1%}")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "mass_spring_grid",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "mass_spring_grid", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2D mass-spring-damper lattice simulation.")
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
