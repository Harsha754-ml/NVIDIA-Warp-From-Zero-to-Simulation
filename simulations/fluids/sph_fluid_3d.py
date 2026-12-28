"""Level 6.2 — 3D SPH Particle Fluid Dam Break.

Full 3D Smoothed Particle Hydrodynamics inside a tank using 3D Poly6 and
Spiky kernels with wp.HashGrid spatial neighbor search.

Run:
    python simulations/fluids/sph_fluid_3d.py --preset medium --mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
from matplotlib import colormaps
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import export_visual_outputs, fig_to_rgb
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device

BOX = (3.4, 2.8, 2.0)


@wp.kernel
def sph3d_density_pressure(
    grid: wp.handle,
    pos: wp.array(dtype=wp.vec3),
    density: wp.array(dtype=float),
    pressure: wp.array(dtype=float),
    h: float,
    mass: float,
    rest_density: float,
    stiffness: float,
    poly6: float,
):
    i = wp.tid()
    p = pos[i]
    h2 = h * h
    rho = float(0.0)
    for j in wp.hash_grid_query(grid, p, h):
        d = p - pos[j]
        r2 = wp.dot(d, d)
        if r2 < h2:
            q = h2 - r2
            rho += mass * poly6 * q * q * q
    rho = wp.max(rho, 1.0)
    density[i] = rho
    pressure[i] = wp.max(stiffness * (rho - rest_density), 0.0)


@wp.kernel
def sph3d_forces(
    grid: wp.handle,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    density: wp.array(dtype=float),
    pressure: wp.array(dtype=float),
    acc: wp.array(dtype=wp.vec3),
    h: float,
    mass: float,
    viscosity: float,
    spiky: float,
    visc_lap: float,
):
    i = wp.tid()
    p = pos[i]
    v = vel[i]
    rho_i = density[i]
    p_i = pressure[i]
    a = wp.vec3(0.0, -9.81, 0.0)
    for j in wp.hash_grid_query(grid, p, h):
        if j != i:
            d = p - pos[j]
            r = wp.length(d)
            if 1e-5 < r < h:
                rho_j = density[j]
                p_j = pressure[j]
                dir_ij = d / r
                q = h - r
                grad = dir_ij * (spiky * q * q)
                a = a - grad * (mass * (p_i / (rho_i * rho_i) + p_j / (rho_j * rho_j)))
                a = a + (vel[j] - v) * (viscosity * (mass / rho_j) * visc_lap * q)
    acc[i] = a


@wp.kernel
def sph3d_integrate(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    acc: wp.array(dtype=wp.vec3),
    dt: float,
    bx: float,
    by: float,
    bz: float,
):
    i = wp.tid()
    v = vel[i] + acc[i] * dt
    spd = wp.length(v)
    if spd > 10.0:
        v = v * (10.0 / spd)
    p = pos[i] + v * dt
    r = 0.06
    if p[0] < r:
        p[0] = r
        v[0] = wp.abs(v[0]) * 0.3
    elif p[0] > bx - r:
        p[0] = bx - r
        v[0] = -wp.abs(v[0]) * 0.3
    if p[1] < r:
        p[1] = r
        v[1] = wp.abs(v[1]) * 0.3
    elif p[1] > by - r:
        p[1] = by - r
        v[1] = -wp.abs(v[1]) * 0.3
    if p[2] < r:
        p[2] = r
        v[2] = wp.abs(v[2]) * 0.3
    elif p[2] > bz - r:
        p[2] = bz - r
        v[2] = -wp.abs(v[2]) * 0.3
    pos[i] = p
    vel[i] = v


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    nx, ny, nz = (8, 12, 8) if cfg.preset == "low" else (10, 14, 10)
    spacing = 0.135 if cfg.preset == "low" else 0.12
    h = spacing * 2.15
    rest_density = 1000.0
    mass = rest_density * (spacing**3) * 0.85
    poly6 = float(315.0 / (64.0 * np.pi * h**9))
    spiky = float(-45.0 / (np.pi * h**6))
    visc_lap = float(45.0 / (np.pi * h**6))

    init = np.array(
        [[0.15 + x * spacing, 0.15 + y * spacing, 0.35 + z * spacing] for y in range(ny) for z in range(nz) for x in range(nx)],
        dtype=np.float32,
    )
    n = len(init)

    pos = wp.array(init, dtype=wp.vec3, device=dev)
    vel = wp.zeros_like(pos)
    acc = wp.zeros_like(pos)
    density = wp.zeros(n, dtype=float, device=dev)
    pressure = wp.zeros(n, dtype=float, device=dev)
    grid = wp.HashGrid(dim_x=32, dim_y=28, dim_z=20, device=dev)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 4.5
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 4
    sub_dt = dt / substeps

    cmap = colormaps["cool"]
    fig = Figure(figsize=(7.6, 5.6), dpi=preset["dpi"], facecolor="#060b14")
    ax = fig.add_subplot(111, projection="3d", facecolor="#060b14")
    bx, by, bz = BOX
    corners = np.array([[0, 0, 0], [bx, 0, 0], [bx, bz, 0], [0, bz, 0], [0, 0, by], [bx, 0, by], [bx, bz, by], [0, bz, by]])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(substeps):
            grid.build(pos, h)
            wp.launch(sph3d_density_pressure, dim=n, inputs=[grid.id, pos, density, pressure, h, mass, rest_density, 28.0, poly6], device=dev)
            wp.launch(sph3d_forces, dim=n, inputs=[grid.id, pos, vel, density, pressure, acc, h, mass, 0.25, spiky, visc_lap], device=dev)
            wp.launch(sph3d_integrate, dim=n, inputs=[pos, vel, acc, sub_dt, bx, by, bz], device=dev)
        wp.synchronize()
        p = pos.numpy()
        spd = np.linalg.norm(vel.numpy(), axis=1)
        ax.cla()
        ax.set_facecolor("#060b14")
        ax.set_xlim(0, bx)
        ax.set_ylim(0, bz)
        ax.set_zlim(0, by)
        for a, b in edges:
            ax.plot([corners[a, 0], corners[b, 0]], [corners[a, 1], corners[b, 1]], [corners[a, 2], corners[b, 2]], color="#334155", linewidth=0.9)
        ax.scatter(p[:, 0], p[:, 2], p[:, 1], s=max(10, 26000 // max(n, 1)), c=cmap(np.clip(spd / 4.5, 0.0, 1.0)), alpha=0.82, depthshade=True)
        ax.view_init(elev=20, azim=-62 + f * 0.35)
        ax.set_axis_off()
        ax.set_title(
            f"3D SPH Fluid Dam Break  |  N={n:,} particles  ({dev})  t={f * dt:.2f}s",
            color="#f8fafc",
            fontsize=11.0,
            fontweight="bold",
            pad=0,
        )
        fig.tight_layout()
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "sph_fluid_3d",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "sph_fluid_3d", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D SPH particle fluid dam break.")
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
