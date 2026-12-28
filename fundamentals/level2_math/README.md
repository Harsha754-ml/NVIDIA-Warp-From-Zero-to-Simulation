# Level 2 — Mathematical Computing

Vector/matrix algebra, rigid transformations, numerical integration, parallel summation/scans, signed distance fields, procedural noise, and spatial hashing.

| Script | Concepts Covered | Output |
|---|---|---|
| `01_vector_matrix_ops.py` | Vector add, dot, cross, `wp.mat33 * wp.vec3` | Console verification vs NumPy |
| `02_transforms_and_integration.py` | `wp.transform`, Symplectic Euler vs RK4 accuracy | Energy drift comparison |
| `03_parallel_summation.py` | Monte Carlo $\pi$, midpoint quadrature, `array_scan` | Console verification |
| `04_distance_fields_and_noise.py` | Smooth-union SDF, fractal `wp.noise`, `wp.curlnoise` | [`outputs/images/distance_fields_and_noise.png`](../../outputs/images/distance_fields_and_noise.png) |
| `05_spatial_grids_and_perf.py` | `wp.HashGrid` vs $O(N^2)$ brute-force, CPU vs GPU | Console benchmark |

## Why `wp.HashGrid` Matters
Naively checking every particle pair costs $O(N^2)$ operations (for $N = 10{,}000$, that is 100 million checks per substep!). A spatial hash grid buckets particles into fixed-size cells and queries only the 27 surrounding cells, cutting cost to $O(N)$ on average.
