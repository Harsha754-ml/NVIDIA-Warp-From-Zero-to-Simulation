"""Level 5.2 — Elastic Soft-Body Jelly Cube (2D PBD + Volume/Area Preservation).

Simulates a squishy elastic ring/lattice body dropping onto a rigid sloped floor
and bouncing while preserving its internal shape via distance + diagonal constraints.

Run:
    python simulations/deformable/soft_body_elastic.py --preset medium --mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
from matplotlib import colormaps
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import export_visual_outputs, fig_to_rgb, make_dark_figure
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device


@wp.kernel
def sb_predict(
    pos: wp.array(dtype=wp.vec2),
    prev_pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    dt: float,
):
    i = wp.tid()
    prev_pos[i] = pos[i]
    v = vel[i] + wp.vec2(0.0, -9.81) * dt
    pos[i] = pos[i] + v * dt


@wp.kernel
def sb_accumulate_constraints(
    pos: wp.array(dtype=wp.vec2),
    edge_a: wp.array(dtype=int),
    edge_b: wp.array(dtype=int),
    rest_len: wp.array(dtype=float),
    corr: wp.array(dtype=wp.vec2),
    corr_count: wp.array(dtype=int),
    stiffness: float,
):
    e = wp.tid()
    a = edge_a[e]
    b = edge_b[e]
    d = pos[b] - pos[a]
    dist = wp.length(d)
    if dist < 1e-6:
        return
    c = d * (0.5 * stiffness * (dist - rest_len[e]) / dist)
    wp.atomic_add(corr, a, c)
    wp.atomic_add(corr_count, a, 1)
    wp.atomic_add(corr, b, -c)
    wp.atomic_add(corr_count, b, 1)


@wp.kernel
def sb_apply_and_collide(
    pos: wp.array(dtype=wp.vec2),
    corr: wp.array(dtype=wp.vec2),
    corr_count: wp.array(dtype=int),
):
    i = wp.tid()
    cnt = corr_count[i]
    p = pos[i]
    if cnt > 0:
        p = p + corr[i] * (1.15 / float(cnt))
    corr[i] = wp.vec2(0.0, 0.0)
    corr_count[i] = 0

    # Ground + gentle ramp obstacle at bottom-left
    ramp_y = wp.max(0.08, 0.9 - 0.35 * (p[0] + 2.5))
    if p[1] < ramp_y:
        p[1] = ramp_y
    if p[0] < -3.6:
        p[0] = -3.6
    elif p[0] > 3.6:
        p[0] = 3.6
    pos[i] = p


@wp.kernel
def sb_update_vel(
    pos: wp.array(dtype=wp.vec2),
    prev_pos: wp.array(dtype=wp.vec2),
    vel: wp.array(dtype=wp.vec2),
    dt: float,
):
    i = wp.tid()
    vel[i] = (pos[i] - prev_pos[i]) * (0.996 / dt)


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    nx, ny = 8, 8
    spacing = 0.24
    pos_np = np.array(
        [[(x - (nx - 1) * 0.5) * spacing - 1.5, 3.3 + (y - (ny - 1) * 0.5) * spacing] for y in range(ny) for x in range(nx)],
        dtype=np.float32,
    )
    # Give a slight spin tilt
    theta = 0.42
    c, s = np.cos(theta), np.sin(theta)
    ctr = pos_np.mean(axis=0)
    rel = pos_np - ctr
    pos_np[:, 0] = ctr[0] + rel[:, 0] * c - rel[:, 1] * s
    pos_np[:, 1] = ctr[1] + rel[:, 0] * s + rel[:, 1] * c

    ea, eb, rl = [], [], []
    def idx(x, y):
        return y * nx + x
    for y in range(ny):
        for x in range(nx):
            for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1), (2, 0), (0, 2)):
                xx, yy = x + dx, y + dy
                if 0 <= xx < nx and 0 <= yy < ny:
                    a, b = idx(x, y), idx(xx, yy)
                    ea.append(a)
                    eb.append(b)
                    rl.append(float(np.linalg.norm(pos_np[b] - pos_np[a])))

    # Outer boundary ring for shaded jelly fill
    ring = (
        [idx(x, 0) for x in range(nx)]
        + [idx(nx - 1, y) for y in range(1, ny)]
        + [idx(x, ny - 1) for x in range(nx - 2, -1, -1)]
        + [idx(0, y) for y in range(ny - 2, 0, -1)]
    )

    n = len(pos_np)
    pos = wp.array(pos_np, dtype=wp.vec2, device=dev)
    prev_pos = wp.clone(pos)
    vel = wp.array(np.tile([1.8, 0.2], (n, 1)).astype(np.float32), dtype=wp.vec2, device=dev)
    edge_a = wp.array(np.array(ea, dtype=np.int32), dtype=int, device=dev)
    edge_b = wp.array(np.array(eb, dtype=np.int32), dtype=int, device=dev)
    rest_len = wp.array(np.array(rl, dtype=np.float32), dtype=float, device=dev)
    rest_np = np.array(rl, dtype=np.float32)
    corr = wp.zeros_like(pos)
    corr_count = wp.zeros(n, dtype=int, device=dev)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps
    substeps = 4
    sub_dt = dt / substeps

    cmap = colormaps["magma"]
    fig, ax = make_dark_figure(figsize=(7.6, 5.0), dpi=preset["dpi"])
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(0.0, 4.7)
    ax.set_aspect("equal")
    xs_r = np.linspace(-3.8, 3.8, 200)
    ys_r = np.maximum(0.08, 0.9 - 0.35 * (xs_r + 2.5))
    ax.fill_between(xs_r, 0.0, ys_r, color="#1e293b", edgecolor="#64748b", linewidth=1.6)
    ax.set_xlabel("x (m)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("y (m)", color="#94a3b8", fontsize=9)
    ax.set_title(
        f"Elastic Soft-Body (PBD Constraints)  |  {n} nodes, {len(ea)} constraints  ({dev})",
        color="#f8fafc",
        fontsize=10.8,
        fontweight="bold",
    )
    poly = Polygon(pos_np[ring], closed=True, facecolor="#ec4899", edgecolor="#fbcfe8", alpha=0.35, linewidth=1.6)
    ax.add_patch(poly)
    segs = np.stack([pos_np[ea], pos_np[eb]], axis=1)
    lc = LineCollection(segs, linewidths=0.9, colors=cmap(np.full(len(ea), 0.5)), alpha=0.8)
    ax.add_collection(lc)
    pts = ax.scatter(pos_np[:, 0], pos_np[:, 1], s=14, c="#f9a8d4", zorder=5)
    info = ax.text(0.02, 0.93, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        for _ in range(substeps):
            wp.launch(sb_predict, dim=n, inputs=[pos, prev_pos, vel, sub_dt], device=dev)
            for _it in range(6):
                wp.launch(sb_accumulate_constraints, dim=len(ea), inputs=[pos, edge_a, edge_b, rest_len, corr, corr_count, 0.65], device=dev)
                wp.launch(sb_apply_and_collide, dim=n, inputs=[pos, corr, corr_count], device=dev)
            wp.launch(sb_update_vel, dim=n, inputs=[pos, prev_pos, vel, sub_dt], device=dev)
        wp.synchronize()
        p = pos.numpy()
        segs = np.stack([p[ea], p[eb]], axis=1)
        cur_len = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
        strain = np.abs(cur_len - rest_np) / np.maximum(rest_np, 1e-4)
        poly.set_xy(p[ring])
        lc.set_segments(segs)
        lc.set_color(cmap(np.clip(strain * 5.0 + 0.25, 0.0, 1.0)))
        pts.set_offsets(p)
        info.set_text(f"t = {f * dt:4.2f}s | mean strain = {strain.mean():.2%}")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "soft_body_elastic",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "soft_body_elastic", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Elastic PBD soft-body simulation.")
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
