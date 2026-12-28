"""Level 2.4 — Signed Distance Fields (SDF) and Procedural Noise.

Generates a side-by-side scientific visualization combining:
1. Smooth-union 2D Signed Distance Field (circles + rounded box) with isolines
2. GPU-generated procedural Perlin noise via wp.noise()
3. Divergence-free curl noise magnitude via wp.curlnoise()

Saves PNG preview to outputs/images/distance_fields_and_noise.png.

Run:
    python fundamentals/level2_math/04_distance_fields_and_noise.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import fig_to_rgb, save_png
from tools.sim_utils import ensure_output_dirs, resolve_device


@wp.func
def smooth_min(a: float, b: float, k: float) -> float:
    """Polynomial smooth minimum for blending SDF primitives."""
    h = wp.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return wp.lerp(b, a, h) - k * h * (1.0 - h)


@wp.func
def sd_box(p: wp.vec2, half_size: wp.vec2) -> float:
    d = wp.vec2(wp.abs(p[0]) - half_size[0], wp.abs(p[1]) - half_size[1])
    outside = wp.length(wp.vec2(wp.max(d[0], 0.0), wp.max(d[1], 0.0)))
    inside = wp.min(wp.max(d[0], d[1]), 0.0)
    return outside + inside


@wp.kernel
def evaluate_fields(
    sdf_out: wp.array2d(dtype=float),
    noise_out: wp.array2d(dtype=float),
    curl_out: wp.array2d(dtype=float),
    res: int,
    seed: int,
):
    ix, iy = wp.tid()
    u = (float(ix) / float(res - 1)) * 2.0 - 1.0
    v = (float(iy) / float(res - 1)) * 2.0 - 1.0
    p = wp.vec2(u, v)

    # Smooth-union SDF of two circles and a centered box
    d_c1 = wp.length(p - wp.vec2(-0.38, 0.15)) - 0.32
    d_c2 = wp.length(p - wp.vec2(0.42, -0.18)) - 0.28
    d_box = sd_box(p, wp.vec2(0.28, 0.22)) - 0.04
    sdf_out[iy, ix] = smooth_min(smooth_min(d_c1, d_c2, 0.22), d_box, 0.18)

    # Multi-octave fractal Brownian motion built from wp.noise
    state = wp.rand_init(seed, 0)
    n_val = float(0.0)
    amp = float(0.5)
    freq = float(2.5)
    for _ in range(4):
        n_val = n_val + amp * wp.noise(state, wp.vec2(u * freq + 10.0, v * freq + 10.0))
        freq = freq * 2.05
        amp = amp * 0.5
    noise_out[iy, ix] = n_val

    # Curl noise magnitude (incompressible flow speed)
    cv = wp.curlnoise(state, wp.vec3(u * 2.2 + 3.0, v * 2.2 + 3.0, 0.5))
    curl_out[iy, ix] = wp.length(cv)


def run(device: str = "auto", res: int = 256, seed: int = 42, save_image: bool = True) -> dict[str, Path | None]:
    dev = resolve_device(device)
    sdf = wp.zeros((res, res), dtype=float, device=dev)
    noise = wp.zeros((res, res), dtype=float, device=dev)
    curl = wp.zeros((res, res), dtype=float, device=dev)

    wp.launch(evaluate_fields, dim=(res, res), inputs=[sdf, noise, curl, res, seed], device=dev)
    wp.synchronize()

    sdf_np = sdf.numpy()
    noise_np = noise.numpy()
    curl_np = curl.numpy()
    print(f"Device: {dev} | Grid: {res}x{res} | SDF range: [{sdf_np.min():.3f}, {sdf_np.max():.3f}]")

    out_path: Path | None = None
    if save_image:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(12.0, 4.2), dpi=130, facecolor="#0b0f19")
        titles = [
            "Smooth-Union 2D SDF (Contours)",
            "Fractal Perlin Noise (wp.noise)",
            "Curl Noise Speed (wp.curlnoise)",
        ]
        arrays = [sdf_np, noise_np, curl_np]
        cmaps = ["RdBu_r", "viridis", "plasma"]

        for idx, (arr, title, cmap) in enumerate(zip(arrays, titles, cmaps)):
            ax = fig.add_subplot(1, 3, idx + 1, facecolor="#0b0f19")
            kwargs = {"origin": "lower", "extent": [-1, 1, -1, 1], "cmap": cmap}
            if idx == 0:
                kwargs["vmin"] = -0.5
                kwargs["vmax"] = 0.8
            im = ax.imshow(arr, **kwargs)
            if idx == 0:
                ax.contour(
                    np.linspace(-1, 1, res),
                    np.linspace(-1, 1, res),
                    arr,
                    levels=[0.0],
                    colors=["#76b900"],
                    linewidths=2.0,
                )
                ax.contour(
                    np.linspace(-1, 1, res),
                    np.linspace(-1, 1, res),
                    arr,
                    levels=np.linspace(-0.4, 0.8, 13),
                    colors=["#ffffff"],
                    linewidths=0.4,
                    alpha=0.4,
                )
            ax.set_title(title, color="#f8fafc", fontsize=10.5, pad=8)
            ax.set_xlabel("x", color="#94a3b8", fontsize=8.5)
            ax.set_ylabel("y" if idx == 0 else "", color="#94a3b8", fontsize=8.5)
            ax.tick_params(colors="#cbd5e1", labelsize=7.5)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(colors="#cbd5e1", labelsize=7)

        fig.suptitle(
            "Level 2 — GPU Signed Distance Fields & Procedural Noise (NVIDIA Warp)",
            color="#e2e8f0",
            fontsize=12.5,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        dirs = ensure_output_dirs()
        out_path = save_png(fig_to_rgb(fig), dirs["images"] / "distance_fields_and_noise.png")
        print(f"Saved visualization: {out_path}")

    return {"png": out_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2D SDF and procedural noise on GPU.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--res", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.device, args.res, args.seed)
