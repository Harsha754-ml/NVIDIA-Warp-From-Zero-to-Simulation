# Level 7 — Advanced Computing & Differentiable Physics

BVH-accelerated mesh raycasting, reverse-mode automatic differentiation (`wp.Tape` + `warp.optim.Adam`), spatial hashing scaling analysis, and reproducible CPU vs GPU benchmarking.

| Script | Concepts | Output |
|---|---|---|
| [`sdf_raycasting.py`](sdf_raycasting.py) | `wp.Mesh`, `wp.mesh_query_ray`, shadows & Phong shading | `outputs/gifs/sdf_raycasting.gif` |
| [`differentiable_physics.py`](differentiable_physics.py) | `wp.Tape`, `warp.optim.Adam`, trajectory optimization | `outputs/gifs/differentiable_physics.gif` |
| [`spatial_hashing_benchmark.py`](spatial_hashing_benchmark.py) | `wp.HashGrid` vs $O(N^2)$ brute-force scaling | `outputs/benchmarks/spatial_hashing_benchmark.json` |
| [`cpu_vs_gpu_benchmark.py`](cpu_vs_gpu_benchmark.py) | Synchronized CPU vs CUDA median benchmark suite | `outputs/benchmarks/benchmark_results.json`, `outputs/images/cpu_vs_gpu_benchmark.png` |
