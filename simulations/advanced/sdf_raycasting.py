"""Level 7.1 — GPU Raycasting & Signed Distance Field Rendering (wp.Mesh + Ray Marching).

Demonstrates Warp's spatial acceleration & ray intersection primitives:
- Builds a triangulated 3D torus mesh and wraps it in wp.Mesh (BVH accelerated)
- Casts one primary ray per pixel in parallel via wp.mesh_query_ray()
- Computes soft Phong shading + ground plane shadow ray inside the GPU kernel

Run:
    python simulations/advanced/sdf_raycasting.py --preset medium --mp4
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

from tools.render_utils import export_visual_outputs, fig_to_rgb
from tools.sim_utils import SimConfig, ensure_output_dirs, get_preset, resolve_device


def build_torus_mesh(major_r: float = 1.15, minor_r: float = 0.42, nu: int = 44, nv: int = 24):
    verts = []
    for i in range(nu):
        u = 2.0 * np.pi * i / nu
        cu, su = np.cos(u), np.sin(u)
        for j in range(nv):
            v = 2.0 * np.pi * j / nv
            cv, sv = np.cos(v), np.sin(v)
            r = major_r + minor_r * cv
            verts.append([r * cu, minor_r * sv, r * su])
    inds = []
    for i in range(nu):
        inext = (i + 1) % nu
        for j in range(nv):
            jnext = (j + 1) % nv
            a = i * nv + j
            b = inext * nv + j
            c = inext * nv + jnext
            d = i * nv + jnext
            inds.extend([a, b, c, a, c, d])
    return np.array(verts, dtype=np.float32), np.array(inds, dtype=np.int32)


@wp.kernel
def render_raycast_frame(
    mesh: wp.handle,
    image: wp.array3d(dtype=wp.float32),
    width: int,
    height: int,
    cam_pos: wp.vec3,
    cam_right: wp.vec3,
    cam_up: wp.vec3,
    cam_fwd: wp.vec3,
    light_dir: wp.vec3,
):
    py, px = wp.tid()
    u = ((float(px) + 0.5) / float(width) * 2.0 - 1.0) * (float(width) / float(height))
    v = 1.0 - (float(py) + 0.5) / float(height) * 2.0
    rd = wp.normalize(cam_fwd * 1.85 + cam_right * u + cam_up * v)
    ro = cam_pos

    # Background gradient
    t_bg = wp.clamp(0.5 * (rd[1] + 1.0), 0.0, 1.0)
    col = wp.lerp(wp.vec3(0.04, 0.06, 0.12), wp.vec3(0.11, 0.17, 0.28), t_bg)

    hit = wp.mesh_query_ray(mesh, ro, rd, 25.0)
    best_t = float(1e9)
    if hit.result:
        best_t = hit.t
        p = ro + rd * hit.t
        n = wp.normalize(hit.normal)
        if wp.dot(n, rd) > 0.0:
            n = -n
        diff = wp.max(wp.dot(n, light_dir), 0.0)
        h_vec = wp.normalize(light_dir - rd)
        spec = wp.pow(wp.max(wp.dot(n, h_vec), 0.0), 42.0)
        # Checker-tinted metallic cyan-green shader
        base = wp.lerp(wp.vec3(0.18, 0.72, 0.96), wp.vec3(0.46, 0.85, 0.15), wp.clamp(0.5 + 0.5 * p[1], 0.0, 1.0))
        col = base * (0.18 + 0.82 * diff) + wp.vec3(1.0, 1.0, 1.0) * (0.45 * spec)

    # Check infinite ground plane y = -0.85 with shadow ray
    if rd[1] < -1e-4:
        t_plane = (-0.85 - ro[1]) / rd[1]
        if 0.0 < t_plane < best_t and t_plane < 18.0:
            gp = ro + rd * t_plane
            cx = wp.floor(gp[0] * 1.1)
            cz = wp.floor(gp[2] * 1.1)
            checker = wp.mod(cx + cz, 2.0)
            tile = wp.where(checker == 0.0, wp.vec3(0.11, 0.14, 0.21), wp.vec3(0.18, 0.22, 0.30))
            sh = wp.mesh_query_ray(mesh, gp + wp.vec3(0.0, 0.01, 0.0), light_dir, 15.0)
            shadow = wp.where(sh.result, 0.32, 1.0)
            fade = wp.exp(-0.07 * t_plane)
            col = wp.lerp(col, tile * shadow, fade)

    image[py, px, 0] = wp.clamp(col[0], 0.0, 1.0)
    image[py, px, 1] = wp.clamp(col[1], 0.0, 1.0)
    image[py, px, 2] = wp.clamp(col[2], 0.0, 1.0)


def run_simulation(config: SimConfig | None = None) -> dict:
    cfg = config or SimConfig()
    preset = get_preset(cfg.preset)
    dev = resolve_device(cfg.device)

    width, height = (360, 220) if cfg.preset == "low" else (480, 300)
    verts, inds = build_torus_mesh()
    mesh = wp.Mesh(
        points=wp.array(verts, dtype=wp.vec3, device=dev),
        indices=wp.array(inds, dtype=int, device=dev),
    )
    img_dev = wp.zeros((height, width, 3), dtype=wp.float32, device=dev)

    fps = cfg.fps or preset["fps"]
    duration = cfg.duration or 4.0
    n_frames = max(1, int(round(duration * fps)))
    light_dir = wp.normalize(wp.vec3(0.55, 0.85, 0.45))

    frames: list[np.ndarray] = []
    for f in range(n_frames):
        ang = 2.0 * np.pi * f / n_frames
        cam_pos = wp.vec3(float(4.2 * np.cos(ang)), float(1.45 + 0.35 * np.sin(ang * 2.0)), float(4.2 * np.sin(ang)))
        cam_fwd = wp.normalize(wp.vec3(0.0, -0.1, 0.0) - cam_pos)
        cam_right = wp.normalize(wp.cross(cam_fwd, wp.vec3(0.0, 1.0, 0.0)))
        cam_up = wp.cross(cam_right, cam_fwd)

        wp.launch(
            render_raycast_frame,
            dim=(height, width),
            inputs=[mesh.id, img_dev, width, height, cam_pos, cam_right, cam_up, cam_fwd, light_dir],
            device=dev,
        )
        wp.synchronize()
        rgb = (np.clip(img_dev.numpy(), 0.0, 1.0) * 255.0).astype(np.uint8)
        frames.append(rgb)

    dirs = ensure_output_dirs(cfg.output_dir)
    outputs = export_visual_outputs(
        frames,
        "sdf_raycasting",
        dirs,
        fps=fps,
        gif_width=min(cfg.gif_width or preset["gif_width"], 640),
        mp4_width=960,
        export_gif=cfg.export_gif,
        export_mp4=cfg.export_mp4,
        export_png=cfg.export_png,
    )
    return {"name": "sdf_raycasting", "device": dev, "particles": width * height, "frames": n_frames, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU BVH mesh raycasting with shadows.")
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
