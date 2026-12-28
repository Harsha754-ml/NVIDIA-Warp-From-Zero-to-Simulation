"""Level 4.4 — 2D Rigid Body Disks: Falling, Stacking, Friction & Restitution.

Self-contained impulse-based rigid disk solver written in pure Warp kernels
(no deprecated warp.sim dependency!). Tracks linear position, velocity,
rotation angle, angular velocity, friction, and restitution.

Run:
    python simulations/mechanics/rigid_body_stack.py --preset medium --mp4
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
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device, set_seed

WORLD_W = 8.0
WORLD_H = 7.0


@wp.kernel
def integrate_bodies(
    pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    angle: wp.array(dtype=float),
    omega: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    dt: float,
    gravity: float,
):
    i = wp.tid()
    v = vel[i] + wp.vec2(0.0, gravity) * dt
    v = v * 0.9985
    p = pos[i] + v * dt
    w = omega[i] * 0.997
    a = angle[i] + w * dt
    pos[i] = p
    vel[i] = v
    omega[i] = w
    angle[i] = a


@wp.kernel
def solve_contacts(
    pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    omega: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    n: int,
    world_w: float,
    restitution: float,
    friction: float,
):
    """Jacobi-style impulse contact solver for disk-disk and disk-wall collisions."""
    i = wp.tid()
    pi = pos[i]
    vi = vel[i]
    wi = omega[i]
    ri = radius[i]
    mi = mass[i]
    inv_mi = 1.0 / mi

    # Disk-wall contacts (floor, left, right)
    if pi[1] < ri:
        pi[1] = ri
        if vi[1] < 0.0:
            jn = -(1.0 + restitution) * vi[1] * mi
            vi[1] = vi[1] + jn * inv_mi
            # Tangential friction + spin coupling
            vt = vi[0] - wi * ri
            jt = wp.clamp(-vt * 0.5 * mi, -friction * jn, friction * jn)
            vi[0] = vi[0] + jt * inv_mi
            wi = wi - jt * 2.0 / (mi * ri)
    if pi[0] < ri:
        pi[0] = ri
        if vi[0] < 0.0:
            vi[0] = -vi[0] * restitution
    elif pi[0] > world_w - ri:
        pi[0] = world_w - ri
        if vi[0] > 0.0:
            vi[0] = -vi[0] * restitution

    # Disk-disk contacts (small N -> exact all-pairs check in parallel)
    for j in range(n):
        if j != i:
            pj = pos[j]
            rj = radius[j]
            d = pi - pj
            dist = wp.length(d)
            min_d = ri + rj
            if 1e-5 < dist < min_d:
                normal = d / dist
                penetration = min_d - dist
                mj = mass[j]
                inv_mj = 1.0 / mj
                w_share = inv_mi / (inv_mi + inv_mj)
                pi = pi + normal * (penetration * w_share * 0.65)

                vj = vel[j]
                rel_v = vi - vj
                vn = wp.dot(rel_v, normal)
                if vn < 0.0:
                    jn = -(1.0 + restitution) * vn / (inv_mi + inv_mj)
                    vi = vi + normal * (jn * inv_mi)
                    # Coulomb tangential friction
                    tangent = wp.vec2(-normal[1], normal[0])
                    vt = wp.dot(rel_v, tangent) + (wi * ri + omega[j] * rj)
                    jt = wp.clamp(-vt * 0.3 / (inv_mi + inv_mj), -friction * jn, friction * jn)
                    vi = vi + tangent * (jt * inv_mi)
                    wi = wi - jt * 2.0 / (mi * ri)

    pos[i] = pi
    vel[i] = vi
    omega[i] = wi


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)
    rng = set_seed(cfg.seed)

    # Pyramid stack + one heavy incoming striker ball!
    pos_list, vel_list, rad_list, mass_list = [], [], [], []
    base_r = 0.36
    rows = 5
    for row in range(rows):
        count = rows - row
        y = base_r + row * (base_r * 1.98)
        start_x = WORLD_W * 0.52 - (count - 1) * base_r * 1.04
        for col in range(count):
            pos_list.append([start_x + col * base_r * 2.08, y])
            vel_list.append([0.0, 0.0])
            rad_list.append(base_r)
            mass_list.append(1.0)

    # Heavy striker ball fired horizontally at the pyramid
    pos_list.append([0.75, 1.55])
    vel_list.append([8.2, 0.9])
    rad_list.append(0.46)
    mass_list.append(4.2)

    # Second drop batch from above
    for k in range(3):
        pos_list.append([3.0 + k * 1.05, 5.4 + float(rng.uniform(0.0, 0.8))])
        vel_list.append([float(rng.uniform(-0.8, 0.8)), -1.0])
        rad_list.append(0.32)
        mass_list.append(1.1)

    n = len(pos_list)
    pos_np = np.array(pos_list, dtype=np.float32)
    vel_np = np.array(vel_list, dtype=np.float32)
    rad_np = np.array(rad_list, dtype=np.float32)
    mass_np = np.array(mass_list, dtype=np.float32)

    pos = wp.array(pos_np, dtype=wp.vec2, device=dev)
    vel = wp.array(vel_np, dtype=wp.vec2, device=dev)
    angle = wp.zeros(n, dtype=float, device=dev)
    omega = wp.zeros(n, dtype=float, device=dev)
    radius = wp.array(rad_np, dtype=float, device=dev)
    mass = wp.array(mass_np, dtype=float, device=dev)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 10
    sub_dt = dt / substeps

    cmap = colormaps["Set2"]
    fig, ax = make_dark_figure(figsize=(7.6, 6.0), dpi=preset["dpi"])
    ax.set_xlim(0.0, WORLD_W)
    ax.set_ylim(0.0, WORLD_H)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("y (m)", color="#94a3b8", fontsize=9)
    ax.set_title(
        f"Rigid Body Pyramid Strike  |  Friction & Restitution  ({dev})",
        color="#f8fafc",
        fontsize=11.0,
        fontweight="bold",
    )

    patches = []
    spokes = []
    for k in range(n):
        col = "#f97316" if k == rows * (rows + 1) // 2 else cmap(k % 8)
        c = Circle((pos_np[k, 0], pos_np[k, 1]), rad_np[k], facecolor=col, edgecolor="#0f172a", linewidth=1.2)
        ax.add_patch(c)
        patches.append(c)
        (ln,) = ax.plot([], [], color="#0f172a", linewidth=1.4)
        spokes.append(ln)
    info = ax.text(0.02, 0.94, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(substeps):
            wp.launch(integrate_bodies, dim=n, inputs=[pos, vel, angle, omega, radius, sub_dt, -9.81], device=dev)
            for _it in range(4):
                wp.launch(solve_contacts, dim=n, inputs=[pos, vel, omega, radius, mass, n, WORLD_W, 0.45, 0.42], device=dev)
        wp.synchronize()
        p = pos.numpy()
        a = angle.numpy()
        for k in range(n):
            patches[k].center = (float(p[k, 0]), float(p[k, 1]))
            spokes[k].set_data(
                [p[k, 0], p[k, 0] + rad_np[k] * 0.9 * np.cos(a[k])],
                [p[k, 1], p[k, 1] + rad_np[k] * 0.9 * np.sin(a[k])],
            )
        info.set_text(f"t = {f * dt:4.2f}s | e = 0.45 | μ = 0.42 | bodies = {n}")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "rigid_body_stack",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "rigid_body_stack", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rigid body pyramid collision simulation.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default="medium", choices=["low", "medium", "high"])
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
                duration=args.duration,
                fps=args.fps,
                seed=args.seed,
                export_gif=not args.no_gif,
                export_mp4=args.mp4,
            )
        )
    )
