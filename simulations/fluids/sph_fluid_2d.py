"""Level 6.1 — 2D Smoothed Particle Hydrodynamics (SPH) Dam Break with Obstacle.

Implements classic Müller et al. SPH kernels accelerated by wp.HashGrid:
- Poly6 density kernel
- Spiky pressure gradient kernel
- Symmetric pressure force + Laplacian-style viscosity smoothing
- Solid circular obstacle deflection + dam-break column collapse

Run:
    python simulations/fluids/sph_fluid_2d.py --preset medium --mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
from matplotlib import colormaps
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import export_visual_outputs, fig_to_rgb, make_dark_figure
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device

DOMAIN_W = 8.0
DOMAIN_H = 5.5
OBS_X = 4.6
OBS_Y = 0.65
OBS_R = 0.55


@wp.kernel
def sph2d_density_pressure(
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
def sph2d_forces(
    grid: wp.handle,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    density: wp.array(dtype=float),
    pressure: wp.array(dtype=float),
    acc: wp.array(dtype=wp.vec3),
    h: float,
    mass: float,
    viscosity: float,
    poly6: float,
    spiky: float,
):
    i = wp.tid()
    p = pos[i]
    v = vel[i]
    rho_i = density[i]
    p_i = pressure[i]
    h2 = h * h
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

                w = h2 - r * r
                a = a + (vel[j] - v) * (viscosity * (mass / rho_j) * poly6 * w * w * w)
    acc[i] = a


@wp.kernel
def sph2d_integrate(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    acc: wp.array(dtype=wp.vec3),
    dt: float,
    domain_w: float,
    domain_h: float,
    obs_x: float,
    obs_y: float,
    obs_r: float,
):
    i = wp.tid()
    v = vel[i] + acc[i] * dt
    spd = wp.length(v)
    if spd > 12.0:
        v = v * (12.0 / spd)
    p = pos[i] + v * dt

    # Domain wall collisions
    r = 0.06
    if p[0] < r:
        p[0] = r
        v[0] = wp.abs(v[0]) * 0.25
    elif p[0] > domain_w - r:
        p[0] = domain_w - r
        v[0] = -wp.abs(v[0]) * 0.25
    if p[1] < r:
        p[1] = r
        v[1] = wp.abs(v[1]) * 0.25
    elif p[1] > domain_h - r:
        p[1] = domain_h - r
        v[1] = -wp.abs(v[1]) * 0.25

    # Circular obstacle collision
    oc = wp.vec3(obs_x, obs_y, 0.0)
    od = p - oc
    odist = wp.length(od)
    min_d = obs_r + r
    if odist < min_d:
        n = wp.where(odist > 1e-5, od / odist, wp.vec3(0.0, 1.0, 0.0))
        p = oc + n * min_d
        vn = wp.dot(v, n)
        if vn < 0.0:
            v = v - n * (1.25 * vn)

    p[2] = 0.0
    v[2] = 0.0
    pos[i] = p
    vel[i] = v


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    nx, ny = (28, 28) if cfg.preset == "low" else (36, 36)
    spacing = 0.095 if cfg.preset == "low" else 0.082
    h = spacing * 2.15
    rest_density = 1000.0
    mass = rest_density * spacing * spacing
    stiffness = 65.0
    viscosity = 7.5
    poly6 = float(4.0 / (np.pi * h**8))
    spiky = float(-30.0 / (np.pi * h**5))

    init = np.array(
        [[0.22 + x * spacing, 0.16 + y * spacing, 0.0] for y in range(ny) for x in range(nx)],
        dtype=np.float32,
    )
    n = len(init)

    pos = wp.array(init, dtype=wp.vec3, device=dev)
    vel = wp.zeros_like(pos)
    acc = wp.zeros_like(pos)
    density = wp.zeros(n, dtype=float, device=dev)
    pressure = wp.zeros(n, dtype=float, device=dev)
    grid = wp.HashGrid(dim_x=64, dim_y=48, dim_z=1, device=dev)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.5
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 5
    sub_dt = dt / substeps

    cmap = colormaps["winter_r"]
    fig, ax = make_dark_figure(figsize=(8.2, 5.4), dpi=preset["dpi"], bg="#060c18")
    ax.set_xlim(0.0, DOMAIN_W)
    ax.set_ylim(0.0, DOMAIN_H)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("y (m)", color="#94a3b8", fontsize=9)
    ax.set_title(
        f"2D SPH Fluid Dam Break + Obstacle  |  N={n:,} particles  ({dev})",
        color="#f8fafc",
        fontsize=11.0,
        fontweight="bold",
    )
    ax.add_patch(Circle((OBS_X, OBS_Y), OBS_R, facecolor="#475569", edgecolor="#cbd5e1", linewidth=1.6, zorder=4))
    scatter = ax.scatter(init[:, 0], init[:, 1], s=max(12, 22000 // max(n, 1)), c=cmap(np.zeros(n)), alpha=0.9, edgecolors="none")
    info = ax.text(0.02, 0.93, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(substeps):
            grid.build(pos, h)
            wp.launch(sph2d_density_pressure, dim=n, inputs=[grid.id, pos, density, pressure, h, mass, rest_density, stiffness, poly6], device=dev)
            wp.launch(sph2d_forces, dim=n, inputs=[grid.id, pos, vel, density, pressure, acc, h, mass, viscosity, poly6, spiky], device=dev)
            wp.launch(sph2d_integrate, dim=n, inputs=[pos, vel, acc, sub_dt, DOMAIN_W, DOMAIN_H, OBS_X, OBS_Y, OBS_R], device=dev)
        wp.synchronize()
        p = pos.numpy()
        v = vel.numpy()
        spd = np.linalg.norm(v[:, :2], axis=1)
        scatter.set_offsets(p[:, :2])
        scatter.set_facecolors(cmap(np.clip(spd / 5.5, 0.0, 1.0)))
        info.set_text(f"t = {f * dt:4.2f}s | max speed = {spd.max():4.2f} m/s")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "sph_fluid_2d",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "sph_fluid_2d", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2D SPH fluid dam break with obstacle.")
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
