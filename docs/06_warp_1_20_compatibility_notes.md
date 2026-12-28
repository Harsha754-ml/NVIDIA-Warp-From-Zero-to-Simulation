# 06 — Warp 1.20.1 API Compatibility Notes

All code in this repository was verified directly against **`warp-lang 1.20.1`** on Windows 11 (Python 3.12.7, CUDA Toolkit 13.4, Driver 13.5, RTX 4050 Laptop GPU `sm_89`).

## Verified Breaking Changes & Modern Alternatives

| Older API / Pattern | Status in Warp 1.20.1 | What This Repository Uses |
|---|---|---|
| `warp.sim` | Removed (spun out into separate **Newton** physics package) | Self-contained Warp kernels for rigid bodies, cloth, soft bodies & fluids |
| `wp.select(cond, a, b)` | Removed (`RuntimeError`) | `wp.where(cond, a, b)` |
| `wp.uint64` for `Mesh.id` / `HashGrid.id` | Separate type from `wp.handle` (`wp.handle is wp.uint64 == False`) | `wp.handle` |
| `wp.MarchingCubes` | Deprecated | `wp.geometry.IsoSurfaceMarchingCubes` |
| `wp.graph_launch` | Not present | `wp.capture_launch` |
| Implicit `wp.optim` / `wp.render` / `wp.utils` | Not auto-imported on top-level `wp` | Explicit `import warp.optim`, `import warp.render`, `import warp.utils` |

## Optional External Libraries
- **Newton (`newton`)**: For full articulated robotics and large-scale multi-body engines previously in `warp.sim`.
- **Pyglet (`pyglet`)**: Required only for interactive OpenGL windows in `lessons/06–12`.
- **imageio + imageio-ffmpeg**: Used for headless H.264 MP4 video export without requiring a system-wide `ffmpeg` install.
