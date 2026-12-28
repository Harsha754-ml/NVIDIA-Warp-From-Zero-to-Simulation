"""Level 7.2 — Differentiable Physics Trajectory Optimization (wp.Tape + Adam).

Optimizes the initial launch velocity (vx, vy) of a projectile under gravity
and quadratic air drag using reverse-mode automatic differentiation so that
after T = 2.0s it lands precisely on a target star!

Key Warp Autodiff Pattern:
Each timestep writes to its own slot in `pos_hist[s + 1]` / `vel_hist[s + 1]`
inside separate kernel launches recorded by `wp.Tape()`, avoiding in-place
local loop overwrites so exact adjoint gradients match finite differences.

Run:
    python simulations/advanced/differentiable_physics.py --preset medium --mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp
import warp.optim
from matplotlib import colormaps
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import export_visual_outputs, fig_to_rgb
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device


@wp.kernel
def set_initial_state(
    init_vel: wp.array(dtype=float),
    pos_hist: wp.array(dtype=wp.vec2),
    vel_hist: wp.array(dtype=wp.vec2),
):
    pos_hist[0] = wp.vec2(0.0, 0.5)
    vel_hist[0] = wp.vec2(init_vel[0], init_vel[1])


@wp.kernel
def step_projectile(
    pos_hist: wp.array(dtype=wp.vec2),
    vel_hist: wp.array(dtype=wp.vec2),
    s: int,
    dt: float,
    drag_k: float,
):
    """Single differentiable physics timestep."""
    p = pos_hist[s]
    v = vel_hist[s]
    spd = wp.sqrt(wp.dot(v, v) + 1e-6)
    acc = wp.vec2(0.0, -9.81) - v * (drag_k * spd)
    v_next = v + acc * dt
    p_next = p + v_next * dt
    vel_hist[s + 1] = v_next
    pos_hist[s + 1] = p_next


@wp.kernel
def compute_target_loss(
    pos_hist: wp.array(dtype=wp.vec2),
    target: wp.vec2,
    last_idx: int,
    loss_out: wp.array(dtype=float),
):
    diff = pos_hist[last_idx] - target
    loss_out[0] = wp.dot(diff, diff)


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    steps = 60
    t_total = 2.0
    dt = t_total / steps
    drag_k = 0.045
    target_np = np.array([14.5, 5.2], dtype=np.float32)
    target = wp.vec2(float(target_np[0]), float(target_np[1]))

    init_vel = wp.array([4.5, 16.5], dtype=float, device=dev, requires_grad=True)
    pos_hist = wp.zeros(steps + 1, dtype=wp.vec2, device=dev, requires_grad=True)
    vel_hist = wp.zeros(steps + 1, dtype=wp.vec2, device=dev, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=dev, requires_grad=True)

    optimizer = warp.optim.Adam([init_vel], lr=0.45)
    epochs = 65

    trajectories: list[np.ndarray] = []
    losses: list[float] = []
    vels: list[np.ndarray] = []

    for ep in range(epochs):
        tape = wp.Tape()
        with tape:
            wp.launch(set_initial_state, dim=1, inputs=[init_vel, pos_hist, vel_hist], device=dev)
            for s in range(steps):
                wp.launch(step_projectile, dim=1, inputs=[pos_hist, vel_hist, s, dt, drag_k], device=dev)
            wp.launch(compute_target_loss, dim=1, inputs=[pos_hist, target, steps, loss], device=dev)
        tape.backward(loss)
        wp.synchronize()

        trajectories.append(pos_hist.numpy().copy())
        losses.append(float(loss.numpy()[0]))
        vels.append(init_vel.numpy().copy())

        optimizer.step([init_vel.grad])
        tape.zero()

    final_err = float(np.sqrt(losses[-1]))
    print(f"Device: {dev} | Initial loss: {losses[0]:.3f} -> Final miss distance: {final_err:.4f} m | v* = {np.round(vels[-1], 3)}")

    dirs = ensure_output_dirs(cfg.output_dir)
    frames: list[np.ndarray] = []
    if cfg.export_gif or cfg.export_mp4 or cfg.export_png:
        cmap = colormaps["plasma"]
        fig = Figure(figsize=(9.2, 4.6), dpi=preset["dpi"], facecolor="#0b0f19")
        ax1 = fig.add_subplot(1, 2, 1, facecolor="#0b0f19")
        ax2 = fig.add_subplot(1, 2, 2, facecolor="#0b0f19")

        fps = cfg.fps or 15
        indices = list(range(epochs)) if (cfg.export_gif or cfg.export_mp4) else [epochs - 1]
        for k in indices:
            ax1.cla()
            ax1.set_facecolor("#0b0f19")
            ax1.set_xlim(-0.5, 16.5)
            ax1.set_ylim(-0.5, 16.5)
            ax1.grid(color="#1e293b", linestyle="--", linewidth=0.5)
            ax1.scatter([0.0], [0.5], s=55, c="#38bdf8", zorder=5, label="Launch")
            ax1.scatter([target_np[0]], [target_np[1]], s=140, marker="*", c="#76b900", edgecolor="white", linewidth=0.6, zorder=6, label="Target")
            start_fade = max(0, k - 12)
            for j in range(start_fade, k):
                ax1.plot(trajectories[j][:, 0], trajectories[j][:, 1], color=cmap(j / epochs), alpha=0.25, linewidth=1.2)
            cur = trajectories[k]
            ax1.plot(cur[:, 0], cur[:, 1], color="#f97316", linewidth=2.4, label="Current")
            ax1.scatter([cur[-1, 0]], [cur[-1, 1]], s=42, c="#f97316", zorder=5)
            ax1.set_title(f"Differentiable Trajectory  |  Epoch {k + 1}/{epochs}", color="#f8fafc", fontsize=10.5, fontweight="bold")
            ax1.set_xlabel("x (m)", color="#94a3b8", fontsize=8.5)
            ax1.set_ylabel("y (m)", color="#94a3b8", fontsize=8.5)
            ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
            ax1.text(0.03, 0.05, f"v₀ = ({vels[k][0]:.2f}, {vels[k][1]:.2f}) m/s", transform=ax1.transAxes, color="#e2e8f0", fontsize=8, family="monospace")

            ax2.cla()
            ax2.set_facecolor("#0b0f19")
            ax2.plot(np.arange(1, k + 2), losses[: k + 1], color="#38bdf8", linewidth=2.2)
            ax2.set_yscale("log")
            ax2.set_xlim(1, epochs)
            ax2.set_ylim(max(1e-6, min(losses) * 0.4), max(losses) * 1.8)
            ax2.grid(color="#1e293b", linestyle="--", linewidth=0.5)
            ax2.set_title("Squared Target Error (wp.Tape + Adam)", color="#f8fafc", fontsize=10.5, fontweight="bold")
            ax2.set_xlabel("Optimization Epoch", color="#94a3b8", fontsize=8.5)
            ax2.set_ylabel("Loss (m²)", color="#94a3b8", fontsize=8.5)
            ax2.text(0.42, 0.85, f"miss = {np.sqrt(losses[k]):.4f} m", transform=ax2.transAxes, color="#76b900", fontsize=9, fontweight="bold", family="monospace")

            for ax in (ax1, ax2):
                ax.tick_params(colors="#cbd5e1", labelsize=8)
                for sp in ax.spines.values():
                    sp.set_color("#334155")
            fig.tight_layout()
            frames.append(fig_to_rgb(fig))

        if cfg.export_gif or cfg.export_mp4:
            for _ in range(10):
                frames.append(frames[-1])

        outputs = export_visual_outputs(
            frames,
            "differentiable_physics",
            dirs,
            fps=fps,
            gif_width=cfg.gif_width or preset["gif_width"],
            mp4_width=preset["video_width"],
            preview_index=len(frames) - 1,
            export_gif=cfg.export_gif,
            export_mp4=cfg.export_mp4,
            export_png=cfg.export_png,
        )
    else:
        outputs = {}

    return {
        "name": "differentiable_physics",
        "device": dev,
        "particles": steps,
        "frames": len(frames),
        "initial_loss": losses[0],
        "final_miss_m": final_err,
        "outputs": outputs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Differentiable projectile optimization.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--mp4", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    print(
        run_simulation(
            SimConfig(
                device=args.device,
                preset=args.preset,
                export_gif=not args.no_gif,
                export_mp4=args.mp4,
            )
        )
    )
