"""Level 5.1 — 3D Hanging Cloth Draped Over a Sphere (Position-Based Dynamics).

Implements PBD (Müller et al.) directly in Warp kernels:
1. Predict positions under gravity + gentle wind breeze
2. Iteratively satisfy structural & shear distance constraints (Jacobi + atomic_add)
3. Project particles outside a collision sphere
4. Derive velocities from (x_new - x_old) / dt

Run:
    python simulations/deformable/cloth_sphere_collision.py --preset medium --mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import export_visual_outputs, fig_to_rgb
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device


@wp.kernel
def pbd_predict(
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    t: float,
    dt: float,
):
    i = wp.tid()
    prev_pos[i] = pos[i]
    if inv_mass[i] == 0.0:
        return
    p = pos[i]
    wind = wp.vec3(0.08 * wp.sin(t * 1.5 + p[2]), 0.0, 0.06 * wp.cos(t * 1.2 + p[0]))
    v = vel[i] + (wp.vec3(0.0, -7.2, 0.0) + wind) * dt
    v = v * 0.985
    pos[i] = p + v * dt


@wp.kernel
def pbd_accumulate_distance(
    pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    edge_a: wp.array(dtype=int),
    edge_b: wp.array(dtype=int),
    rest_len: wp.array(dtype=float),
    corr: wp.array(dtype=wp.vec3),
    corr_count: wp.array(dtype=int),
    stiffness: float,
):
    e = wp.tid()
    a = edge_a[e]
    b = edge_b[e]
    wa = inv_mass[a]
    wb = inv_mass[b]
    wsum = wa + wb
    if wsum <= 0.0:
        return
    d = pos[b] - pos[a]
    dist = wp.length(d)
    if dist < 1e-6:
        return
    diff = (dist - rest_len[e]) / dist
    c = d * (stiffness * diff / wsum)
    if wa > 0.0:
        wp.atomic_add(corr, a, c * wa)
        wp.atomic_add(corr_count, a, 1)
    if wb > 0.0:
        wp.atomic_add(corr, b, -c * wb)
        wp.atomic_add(corr_count, b, 1)


@wp.kernel
def pbd_apply_and_collide(
    pos: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    corr: wp.array(dtype=wp.vec3),
    corr_count: wp.array(dtype=int),
    sphere_center: wp.vec3,
    sphere_radius: float,
):
    i = wp.tid()
    cnt = corr_count[i]
    p = pos[i]
    if cnt > 0 and inv_mass[i] > 0.0:
        p = p + corr[i] * (1.2 / float(cnt))
    corr[i] = wp.vec3(0.0, 0.0, 0.0)
    corr_count[i] = 0

    # Pin center vertex? No — just damp tangential velocity on contact so it drapes & hugs the sphere!
    d = p - sphere_center
    dist = wp.length(d)
    if dist < sphere_radius:
        n = wp.where(dist > 1e-5, d / dist, wp.vec3(0.0, 1.0, 0.0))
        p = sphere_center + n * sphere_radius
    if p[1] < -2.0:
        p[1] = -2.0
    pos[i] = p


@wp.kernel
def pbd_update_vel(
    pos: wp.array(dtype=wp.vec3),
    prev_pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    sphere_center: wp.vec3,
    sphere_radius: float,
    dt: float,
):
    i = wp.tid()
    if inv_mass[i] == 0.0:
        vel[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    v = (pos[i] - prev_pos[i]) / dt
    # Friction damping when touching the sphere so cloth drapes gracefully
    if wp.length(pos[i] - sphere_center) <= sphere_radius + 0.03:
        v = v * 0.68
    vel[i] = v


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    nx, nz = (16, 16) if cfg.preset == "low" else (20, 20)
    size = 3.2
    xs = np.linspace(-size * 0.5, size * 0.5, nx, dtype=np.float32)
    zs = np.linspace(-size * 0.5, size * 0.5, nz, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs)
    yy = np.full_like(xx, 1.6)
    pos_np = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).astype(np.float32)
    inv_m = np.ones(len(pos_np), dtype=np.float32)

    # Pin two top corners (optional? actually draping freely over sphere looks even more dramatic!)
    sphere_c = wp.vec3(0.0, 0.15, 0.0)
    sphere_r = 0.88

    # Build structural + shear + bend edges and triangle faces
    ea, eb, rl = [], [], []
    faces = []
    def vid(x, z):
        return z * nx + x
    for z in range(nz):
        for x in range(nx):
            for dx, dz in ((1, 0), (0, 1), (1, 1), (-1, 1), (2, 0), (0, 2)):
                xx2, zz2 = x + dx, z + dz
                if 0 <= xx2 < nx and 0 <= zz2 < nz:
                    a, b = vid(x, z), vid(xx2, zz2)
                    ea.append(a)
                    eb.append(b)
                    rl.append(float(np.linalg.norm(pos_np[b] - pos_np[a])))
            if x < nx - 1 and z < nz - 1:
                a, b, c, d = vid(x, z), vid(x + 1, z), vid(x + 1, z + 1), vid(x, z + 1)
                faces.append([a, b, c])
                faces.append([a, c, d])
    faces_np = np.array(faces, dtype=np.int32)

    pos = wp.array(pos_np, dtype=wp.vec3, device=dev)
    prev_pos = wp.clone(pos)
    vel = wp.zeros_like(pos)
    inv_mass = wp.array(inv_m, dtype=float, device=dev)
    edge_a = wp.array(np.array(ea, dtype=np.int32), dtype=int, device=dev)
    edge_b = wp.array(np.array(eb, dtype=np.int32), dtype=int, device=dev)
    rest_len = wp.array(np.array(rl, dtype=np.float32), dtype=float, device=dev)
    corr = wp.zeros_like(pos)
    corr_count = wp.zeros(len(pos_np), dtype=int, device=dev)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 4.5
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 3
    sub_dt = dt / substeps

    # Precompute sphere wireframe mesh for crisp rendering
    u = np.linspace(0, 2 * np.pi, 28)
    v = np.linspace(0, np.pi, 18)
    sx = sphere_c[0] + (sphere_r - 0.04) * np.outer(np.cos(u), np.sin(v))
    sy = sphere_c[1] + (sphere_r - 0.04) * np.outer(np.ones_like(u), np.cos(v))
    sz = sphere_c[2] + (sphere_r - 0.04) * np.outer(np.sin(u), np.sin(v))

    fig = Figure(figsize=(7.2, 5.8), dpi=preset["dpi"], facecolor="#0b0f19")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0b0f19")

    frames: list[np.ndarray] = []
    light = np.array([0.45, 0.78, 0.43], dtype=np.float32)
    light /= np.linalg.norm(light)

    for f in range(n_frames):
        t = f * dt
        for s in range(substeps):
            wp.launch(pbd_predict, dim=len(pos_np), inputs=[pos, prev_pos, vel, inv_mass, t, sub_dt], device=dev)
            for _it in range(8):
                wp.launch(
                    pbd_accumulate_distance,
                    dim=len(ea),
                    inputs=[pos, inv_mass, edge_a, edge_b, rest_len, corr, corr_count, 0.92],
                    device=dev,
                )
                wp.launch(
                    pbd_apply_and_collide,
                    dim=len(pos_np),
                    inputs=[pos, inv_mass, corr, corr_count, sphere_c, sphere_r],
                    device=dev,
                )
            wp.launch(pbd_update_vel, dim=len(pos_np), inputs=[pos, prev_pos, vel, inv_mass, sphere_c, sphere_r, sub_dt], device=dev)
        wp.synchronize()
        p = pos.numpy()

        ax.cla()
        ax.set_facecolor("#0b0f19")
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.0, 2.0)
        ax.set_zlim(-1.4, 1.9)
        # Map simulation Y-up to Matplotlib Z-up
        ax.plot_surface(sx, sz, sy, color="#f97316", alpha=0.88, linewidth=0.1, edgecolor="#9a3412", shade=True)

        p_plot = p[:, [0, 2, 1]]
        tris = p_plot[faces_np]
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n_len = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
        normals /= n_len
        intensity = 0.35 + 0.65 * np.abs(normals @ light[[0, 2, 1]])
        base_col = np.array([0.22, 0.74, 0.97], dtype=np.float32)
        face_cols = np.clip(intensity[:, None] * base_col[None, :], 0.0, 1.0)
        poly = Poly3DCollection(tris, facecolors=face_cols, edgecolors="#0c4a6e", linewidths=0.22, alpha=0.92)
        ax.add_collection3d(poly)

        ax.view_init(elev=22, azim=35 + f * 0.45)
        ax.set_axis_off()
        ax.set_title(
            f"PBD Cloth & Sphere Collision  |  {nx}x{nz} grid  ({dev})  t={t:.2f}s",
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
        "cloth_sphere_collision",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "cloth_sphere_collision", "device": dev, "particles": len(pos_np), "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PBD cloth draping over a sphere.")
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
