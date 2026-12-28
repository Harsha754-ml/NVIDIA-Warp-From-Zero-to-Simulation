"""Level 6.3 — Incompressible Vortex Flow Field & Curl-Noise Advection.

Visualizes thousands of tracer particles advected through a divergence-free
velocity field combining paired counter-rotating Lamb-Oseen vortices and
GPU curl noise (wp.curlnoise).

Run:
    python simulations/fluids/vortex_flow_field.py --preset medium --mp4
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


@wp.func
def sample_velocity(p: wp.vec2, t: float, seed: int) -> wp.vec2:
    # Pair of counter-rotating Lamb-Oseen vortices drifting gently
    v1_pos = wp.vec2(-1.4 + 0.4 * wp.sin(t * 0.6), 0.3 * wp.cos(t * 0.5))
    v2_pos = wp.vec2(1.4 - 0.4 * wp.sin(t * 0.6), -0.3 * wp.cos(t * 0.5))

    d1 = p - v1_pos
    r1_2 = wp.dot(d1, d1) + 0.08
    swirl1 = wp.vec2(-d1[1], d1[0]) * (4.2 / r1_2 * (1.0 - wp.exp(-r1_2 * 1.4)))

    d2 = p - v2_pos
    r2_2 = wp.dot(d2, d2) + 0.08
    swirl2 = wp.vec2(d2[1], -d2[0]) * (4.2 / r2_2 * (1.0 - wp.exp(-r2_2 * 1.4)))

    state = wp.rand_init(seed, 0)
    cn = wp.curlnoise(state, wp.vec3(p[0] * 0.45, p[1] * 0.45, t * 0.22))
    return swirl1 + swirl2 + wp.vec2(cn[0], cn[1]) * 0.85


@wp.kernel
def advect_tracers(
    pos: wp.array(dtype=wp.vec2),
    speed_out: wp.array(dtype=float),
    t: float,
    dt: float,
    seed: int,
):
    i = wp.tid()
    p = pos[i]
    # RK2 midpoint advection keeps particles swirling cleanly inside vortices
    v1 = sample_velocity(p, t, seed)
    mid = p + v1 * (0.5 * dt)
    v2 = sample_velocity(mid, t + 0.5 * dt, seed)
    p = p + v2 * dt

    # Periodic wrap inside [-4, 4] x [-2.8, 2.8]
    if p[0] < -4.0:
        p[0] += 8.0
    elif p[0] > 4.0:
        p[0] -= 8.0
    if p[1] < -2.8:
        p[1] += 5.6
    elif p[1] > 2.8:
        p[1] -= 5.6

    pos[i] = p
    speed_out[i] = wp.length(v2)


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)
    rng = set_seed(cfg.seed)

    n = scale_count(8000, cfg.preset, cfg.count, minimum=500)
    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 5.0
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / fps

    pos_np = np.stack([rng.uniform(-4.0, 4.0, n), rng.uniform(-2.8, 2.8, n)], axis=1).astype(np.float32)
    pos = wp.array(pos_np, dtype=wp.vec2, device=dev)
    speed = wp.zeros(n, dtype=float, device=dev)

    cmap = colormaps["inferno"]
    fig, ax = make_dark_figure(figsize=(8.2, 5.4), dpi=preset["dpi"], bg="#05070d")
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-2.8, 2.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"Lamb-Oseen Vortex Pair + Curl Noise Flow  |  N={n:,} tracers  ({dev})",
        color="#f8fafc",
        fontsize=11.0,
        fontweight="bold",
    )
    scatter = ax.scatter(pos_np[:, 0], pos_np[:, 1], s=max(1.5, 16000 // max(n, 1)), c=cmap(np.zeros(n)), alpha=0.72, edgecolors="none")
    info = ax.text(0.02, 0.93, "", transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, family="monospace")
    fig.tight_layout()

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        t = f * dt
        wp.launch(advect_tracers, dim=n, inputs=[pos, speed, t, dt, cfg.seed], device=dev)
        wp.synchronize()
        p = pos.numpy()
        s = speed.numpy()
        scatter.set_offsets(p)
        scatter.set_facecolors(cmap(np.clip(s / 5.0, 0.0, 1.0)))
        info.set_text(f"t = {t:4.2f}s | mean flow = {s.mean():4.2f} m/s")
        frames.append(fig_to_rgb(fig))

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "vortex_flow_field",
        dirs,
        fps=fps,
        gif_width=cfg.gif_width or preset["gif_width"],
        mp4_width=preset["video_width"],
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "vortex_flow_field", "device": dev, "particles": n, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vortex pair + curl noise flow visualization.")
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
