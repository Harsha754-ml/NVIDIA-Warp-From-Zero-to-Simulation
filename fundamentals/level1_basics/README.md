# Level 1 — Fundamentals

Beginner-friendly GPU programming examples introducing NVIDIA Warp's core model. Every script runs on **both CUDA GPUs and CPUs** (`--device cpu`).

| Script | Concepts Covered | Command |
|---|---|---|
| `01_device_and_init.py` | `wp.init()`, CUDA detection, hardware metadata | `python fundamentals/level1_basics/01_device_and_init.py` |
| `02_kernels_and_indexing.py` | `@wp.kernel`, 1D/2D/3D `wp.tid()`, `wp.launch()` | `python fundamentals/level1_basics/02_kernels_and_indexing.py` |
| `03_arrays_dtypes_vectors.py` | `@wp.func`, `wp.vec3`, `wp.mat33`, quaternions, `wp.where` | `python fundamentals/level1_basics/03_arrays_dtypes_vectors.py` |
| `04_memory_and_sync.py` | Allocation, H2D/D2H transfers, `wp.copy`, `wp.synchronize()` | `python fundamentals/level1_basics/04_memory_and_sync.py` |
| `05_atomics_and_reductions.py` | `wp.atomic_add/min/max`, histograms, `warp.utils.array_sum` | `python fundamentals/level1_basics/05_atomics_and_reductions.py` |
| `06_rng_and_debugging.py` | `wp.rand_init`, `wp.randf`, `wp.randn`, `wp.printf`, determinism | `python fundamentals/level1_basics/06_rng_and_debugging.py` |

## Key Takeaways
- **First launch compiles**: The first `wp.launch()` JIT-compiles your kernel and caches it. Always run a warm-up launch before timing!
- **Synchronize before timing**: CUDA launches are asynchronous. Call `wp.synchronize()` before reading `time.perf_counter()`.
- **Warp 1.20 note**: Use `wp.where(cond, a, b)` inside kernels (`wp.select()` was removed in Warp 1.x).
