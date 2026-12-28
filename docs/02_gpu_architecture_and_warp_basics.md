# 02 — GPU Architecture & Warp Basics

## CPU vs GPU Mental Model
- A **CPU** has a handful of fast, complex cores optimized for sequential logic and low latency.
- A **GPU** has thousands of simpler cores optimized for **throughput**: executing the exact same instruction on thousands or millions of independent elements at once (SIMT — Single Instruction, Multiple Threads).

In Warp, each element is handled by a thread identified with `wp.tid()`:

```python
@wp.kernel
def update_particles(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    vel[i] = vel[i] + wp.vec3(0.0, -9.81, 0.0) * dt
    pos[i] = pos[i] + vel[i] * dt
```

When you launch `wp.launch(update_particles, dim=100_000, ...)`, Warp dispatches **100,000 parallel threads**.

## Memory & Synchronization Rules
1. **Minimize CPU↔GPU copies**: Transfer initial arrays once (`wp.array(..., device="cuda:0")`). Run multiple physics substeps purely on the GPU before reading back `.numpy()` for rendering.
2. **First launch JIT-compiles**: The first time a kernel runs on a device, Warp compiles and caches it under your OS cache directory. Always run a warm-up launch before benchmarking!
3. **Always call `wp.synchronize()` before timing**: CUDA launches return immediately while the GPU keeps executing asynchronously.
4. **Avoid race conditions**: Never write `total[0] += x` across parallel threads. Use `wp.atomic_add(total, 0, x)` or `warp.utils.array_sum()`.

## Choosing Data Types
- Scalars: `wp.float32` (default `float`), `wp.float64`, `wp.int32` (`int`)
- Spatial types: `wp.vec2`, `wp.vec3`, `wp.vec4`, `wp.mat22`, `wp.mat33`, `wp.mat44`, `wp.quat`, `wp.transform`
- Spatial handles (Warp 1.20+): `wp.handle` for `HashGrid.id`, `Mesh.id`, and `Bvh.id`
