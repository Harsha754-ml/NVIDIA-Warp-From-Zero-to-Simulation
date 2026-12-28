# 03 — Mathematical & Spatial Computing

## Core Primitives
- **Vector / Matrix Algebra**: `wp.vec2`, `wp.vec3`, `wp.vec4`, `wp.mat33`, `wp.dot`, `wp.cross`, `wp.length`, `wp.normalize`.
- **Transforms**: `wp.transform(position, quaternion)` and `wp.transform_point(xf, p)` compose rotations and translations cleanly.
- **Parallel Reductions & Scans**: Use `warp.utils.array_sum()` for float reductions and `warp.utils.array_scan()` for prefix sums rather than naive single-address atomics when performance matters.

## Signed Distance Fields (SDF) & Noise
An SDF returns the shortest signed distance from any point $p$ to a surface: negative inside, zero on the boundary, positive outside. Blending two SDFs with a polynomial `smooth_min` creates organic geometry effortlessly. See [`fundamentals/level2_math/04_distance_fields_and_noise.py`](../fundamentals/level2_math/04_distance_fields_and_noise.py) for a GPU-rendered side-by-side preview of smooth-union SDFs, fractal `wp.noise()`, and divergence-free `wp.curlnoise()`.

## Spatial Acceleration (`wp.HashGrid` & `wp.Mesh`)
- **`wp.HashGrid`**: Uniform spatial hash table for particle neighborhood queries (`for j in wp.hash_grid_query(grid, p, radius):`). Cuts pair search from $O(N^2)$ to $O(N)$ on average.
- **`wp.Mesh`**: BVH acceleration structure over triangles supporting `wp.mesh_query_ray()` (raycasting & shadows) and `wp.mesh_query_point()` (closest-point & sign queries).
