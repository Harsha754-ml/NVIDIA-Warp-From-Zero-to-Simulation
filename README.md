# NVIDIA Warp: From Zero to Simulation

**A hands-on guide to NVIDIA Warp, GPU-accelerated computing, physics simulation, and differentiable programming — featuring runnable Python examples, visual demonstrations, and reproducible benchmarks.**

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![NVIDIA Warp](https://img.shields.io/badge/NVIDIA%20Warp-1.20.1-76B900?logo=nvidia&logoColor=white)](https://nvidia.github.io/warp/)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20%7C%20CPU%20Fallback-76B900?logo=nvidia&logoColor=white)](docs/01_getting_started.md)
[![CI](https://github.com/Harsha754-ml/NVIDIA-Warp-From-Zero-to-Simulation/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

---

## What is NVIDIA Warp?

[**NVIDIA Warp**](https://nvidia.github.io/warp/) is an open-source Python framework for high-performance simulation, spatial computing, and differentiable programming. You write Python functions decorated with `@wp.kernel`, and Warp **JIT-compiles** them into native **CUDA** (GPU) or **C++** (CPU) kernels — combining Python readability with compiled GPU performance.

### What You Will Learn
- **Level 1 — Fundamentals:** Device detection, kernels, 1D/2D/3D indexing, arrays, dtypes, vectors/matrices, H2D/D2H transfers, synchronization, atomics, reductions, deterministic RNG, and `wp.printf` debugging.
- **Level 2 — Mathematical Computing:** Linear algebra, rigid transforms, Symplectic Euler vs RK4 integration, Monte Carlo $\pi$ & prefix scans, smooth-union SDFs, procedural Perlin/curl noise, and `wp.HashGrid` neighbor search.
- **Level 3 — Particle Simulations:** Bouncing collisions, continuous fountain emitters, dual vortex attractors/repellers, Boids flocking, and N-body gravitational galaxy mergers.
- **Level 4 — Mechanical Physics:** Projectile motion with quadratic drag, chaotic double pendulum ensembles, mass-spring-damper lattices, and impulse-based rigid bodies with friction, restitution, and spin.
- **Level 5 — Deformable Simulations:** 3D Position-Based Dynamics (PBD) cloth draping over a sphere and elastic soft-body deformation on a ramp.
- **Level 6 — Fluid Simulations:** 2D & 3D Smoothed Particle Hydrodynamics (SPH) dam breaks and incompressible Lamb-Oseen vortex advection with curl noise.
- **Level 7 — Advanced Computing:** BVH-accelerated mesh raycasting with shadows, reverse-mode differentiable physics (`wp.Tape` + `warp.optim.Adam`), spatial hashing scaling benchmarks, and reproducible CPU vs GPU benchmarking.

---

## Visual Simulation Gallery

Every preview below is generated directly by this repository's Python source code on an **NVIDIA GeForce RTX 4050 Laptop GPU** (`sm_89`, 6 GiB VRAM). Click **MP4** for full-resolution video playback.

### Particles (Level 3)

<table>
<tr>
<td align="center" width="50%">
<b>Bouncing Particles with Collisions</b><br>
<img src="outputs/gifs/bouncing_particles.gif" alt="Bouncing Particles" width="100%"><br>
<sub>Wall restitution and HashGrid-accelerated particle-particle collisions colored by speed. (L3)</sub><br>
<a href="simulations/particles/bouncing_particles.py">Source</a> · <a href="simulations/particles/README.md">Docs</a> · <a href="outputs/videos/bouncing_particles.mp4">MP4</a><br>
<code>python tools/run.py bouncing_particles</code>
</td>
<td align="center" width="50%">
<b>Particle Fountain Emitter</b><br>
<img src="outputs/gifs/particle_fountain.gif" alt="Particle Fountain" width="100%"><br>
<sub>Continuous GPU RNG emitter with lifetime recycling, drag, and floor bounce. (L3)</sub><br>
<a href="simulations/particles/particle_fountain.py">Source</a> · <a href="simulations/particles/README.md">Docs</a> · <a href="outputs/videos/particle_fountain.mp4">MP4</a><br>
<code>python tools/run.py particle_fountain</code>
</td>
</tr>
<tr>
<td align="center" width="50%">
<b>Dual Vortex &amp; Attractor/Repeller</b><br>
<img src="outputs/gifs/vortex_attractors.gif" alt="Vortex Attractors" width="100%"><br>
<sub>6,000 particles swirling around orbiting attractor and repeller vortices. (L3)</sub><br>
<a href="simulations/particles/vortex_attractors.py">Source</a> · <a href="simulations/particles/README.md">Docs</a> · <a href="outputs/videos/vortex_attractors.mp4">MP4</a><br>
<code>python tools/run.py vortex_attractors</code>
</td>
<td align="center" width="50%">
<b>Boids Flocking (HashGrid)</b><br>
<img src="outputs/gifs/boids_flocking.gif" alt="Boids Flocking" width="100%"><br>
<sub>Emergent swarming from separation, alignment, and cohesion rules in parallel. (L3)</sub><br>
<a href="simulations/particles/boids_flocking.py">Source</a> · <a href="simulations/particles/README.md">Docs</a> · <a href="outputs/videos/boids_flocking.mp4">MP4</a><br>
<code>python tools/run.py boids_flocking</code>
</td>
</tr>
<tr>
<td align="center" width="50%">
<b>N-Body Galaxy Collision</b><br>
<img src="outputs/gifs/nbody_gravity.gif" alt="N-Body Galaxy Collision" width="100%"><br>
<sub>Two rotating disk clusters merging under softened all-pairs Newtonian gravity. (L3)</sub><br>
<a href="simulations/particles/nbody_gravity.py">Source</a> · <a href="simulations/particles/README.md">Docs</a> · <a href="outputs/videos/nbody_gravity.mp4">MP4</a><br>
<code>python tools/run.py nbody_gravity</code>
</td>
<td align="center" width="50%">
<b>Smooth-Union SDF &amp; Procedural Noise</b><br>
<img src="outputs/images/distance_fields_and_noise.png" alt="SDF and Noise" width="100%"><br>
<sub>Level 2 static showcase: 2D SDF contours, fractal <code>wp.noise</code>, and <code>wp.curlnoise</code>. (L2)</sub><br>
<a href="fundamentals/level2_math/04_distance_fields_and_noise.py">Source</a> · <a href="fundamentals/level2_math/README.md">Docs</a><br>
<code>python fundamentals/level2_math/04_distance_fields_and_noise.py</code>
</td>
</tr>
</table>

### Mechanical &amp; Rigid Body Physics (Level 4)

<table>
<tr>
<td align="center" width="50%">
<b>Projectile Motion: Vacuum vs Drag</b><br>
<img src="outputs/gifs/projectile_motion.gif" alt="Projectile Motion" width="100%"><br>
<sub>14 launch angles simulated in parallel comparing ideal arcs against quadratic drag. (L4)</sub><br>
<a href="simulations/mechanics/projectile_motion.py">Source</a> · <a href="simulations/mechanics/README.md">Docs</a> · <a href="outputs/videos/projectile_motion.mp4">MP4</a><br>
<code>python tools/run.py projectile_motion</code>
</td>
<td align="center" width="50%">
<b>Double Pendulum Chaos Ensemble</b><br>
<img src="outputs/gifs/double_pendulum.gif" alt="Double Pendulum" width="100%"><br>
<sub>12 RK4 double pendulums differing by 0.002 rad diverging into chaos. (L4)</sub><br>
<a href="simulations/mechanics/double_pendulum.py">Source</a> · <a href="simulations/mechanics/README.md">Docs</a> · <a href="outputs/videos/double_pendulum.mp4">MP4</a><br>
<code>python tools/run.py double_pendulum</code>
</td>
</tr>
<tr>
<td align="center" width="50%">
<b>2D Mass-Spring-Damper Lattice</b><br>
<img src="outputs/gifs/mass_spring_grid.gif" alt="Mass Spring Grid" width="100%"><br>
<sub>Hooke's law springs accumulated in parallel via <code>wp.atomic_add</code>, colored by strain. (L4)</sub><br>
<a href="simulations/mechanics/mass_spring_grid.py">Source</a> · <a href="simulations/mechanics/README.md">Docs</a> · <a href="outputs/videos/mass_spring_grid.mp4">MP4</a><br>
<code>python tools/run.py mass_spring_grid</code>
</td>
<td align="center" width="50%">
<b>Rigid Body Pyramid Strike</b><br>
<img src="outputs/gifs/rigid_body_stack.gif" alt="Rigid Body Stack" width="100%"><br>
<sub>Impulse-based rigid disks with Coulomb friction, restitution, and rotational spin. (L4)</sub><br>
<a href="simulations/mechanics/rigid_body_stack.py">Source</a> · <a href="simulations/mechanics/README.md">Docs</a> · <a href="outputs/videos/rigid_body_stack.mp4">MP4</a><br>
<code>python tools/run.py rigid_body_stack</code>
</td>
</tr>
</table>

### Cloth &amp; Soft Bodies (Level 5)

<table>
<tr>
<td align="center" width="50%">
<b>3D PBD Cloth &amp; Sphere Collision</b><br>
<img src="outputs/gifs/cloth_sphere_collision.gif" alt="Cloth Sphere Collision" width="100%"><br>
<sub>Position-Based Dynamics cloth mesh draping smoothly over a sphere with friction. (L5)</sub><br>
<a href="simulations/deformable/cloth_sphere_collision.py">Source</a> · <a href="simulations/deformable/README.md">Docs</a> · <a href="outputs/videos/cloth_sphere_collision.mp4">MP4</a><br>
<code>python tools/run.py cloth_sphere_collision</code>
</td>
<td align="center" width="50%">
<b>Elastic Soft-Body Jelly Cube</b><br>
<img src="outputs/gifs/soft_body_elastic.gif" alt="Soft Body Elastic" width="100%"><br>
<sub>Squishy constraint-based lattice bouncing down a ramp with live strain coloring. (L5)</sub><br>
<a href="simulations/deformable/soft_body_elastic.py">Source</a> · <a href="simulations/deformable/README.md">Docs</a> · <a href="outputs/videos/soft_body_elastic.mp4">MP4</a><br>
<code>python tools/run.py soft_body_elastic</code>
</td>
</tr>
</table>

### Fluid Simulations (Level 6)

<table>
<tr>
<td align="center" width="50%">
<b>2D SPH Fluid Dam Break + Obstacle</b><br>
<img src="outputs/gifs/sph_fluid_2d.gif" alt="2D SPH Fluid" width="100%"><br>
<sub>Smoothed Particle Hydrodynamics column collapsing past a circular obstacle. (L6)</sub><br>
<a href="simulations/fluids/sph_fluid_2d.py">Source</a> · <a href="simulations/fluids/README.md">Docs</a> · <a href="outputs/videos/sph_fluid_2d.mp4">MP4</a><br>
<code>python tools/run.py sph_fluid_2d</code>
</td>
<td align="center" width="50%">
<b>3D SPH Fluid Dam Break</b><br>
<img src="outputs/gifs/sph_fluid_3d.gif" alt="3D SPH Fluid" width="100%"><br>
<sub>Full 3D Poly6/Spiky SPH kernels accelerated with 3D <code>wp.HashGrid</code>. (L6)</sub><br>
<a href="simulations/fluids/sph_fluid_3d.py">Source</a> · <a href="simulations/fluids/README.md">Docs</a> · <a href="outputs/videos/sph_fluid_3d.mp4">MP4</a><br>
<code>python tools/run.py sph_fluid_3d</code>
</td>
</tr>
<tr>
<td align="center" colspan="2">
<b>Lamb-Oseen Vortex Pair + Curl Noise Flow</b><br>
<img src="outputs/gifs/vortex_flow_field.gif" alt="Vortex Flow Field" width="65%"><br>
<sub>8,000 tracers advected with RK2 through counter-rotating vortices and divergence-free <code>wp.curlnoise</code>. (L6)</sub><br>
<a href="simulations/fluids/vortex_flow_field.py">Source</a> · <a href="simulations/fluids/README.md">Docs</a> · <a href="outputs/videos/vortex_flow_field.mp4">MP4</a><br>
<code>python tools/run.py vortex_flow_field</code>
</td>
</tr>
</table>

### Spatial Raycasting &amp; Differentiable Physics (Level 7)

<table>
<tr>
<td align="center" width="50%">
<b>GPU BVH Mesh Raycasting &amp; Shadows</b><br>
<img src="outputs/gifs/sdf_raycasting.gif" alt="Mesh Raycasting" width="100%"><br>
<sub>Per-pixel primary and shadow rays traced against a <code>wp.Mesh</code> with Phong shading. (L7)</sub><br>
<a href="simulations/advanced/sdf_raycasting.py">Source</a> · <a href="simulations/advanced/README.md">Docs</a> · <a href="outputs/videos/sdf_raycasting.mp4">MP4</a><br>
<code>python tools/run.py sdf_raycasting</code>
</td>
<td align="center" width="50%">
<b>Differentiable Physics Optimization</b><br>
<img src="outputs/gifs/differentiable_physics.gif" alt="Differentiable Physics" width="100%"><br>
<sub><code>wp.Tape</code> + <code>warp.optim.Adam</code> optimizing initial velocity under drag (miss 8.4m → 0.18m). (L7)</sub><br>
<a href="simulations/advanced/differentiable_physics.py">Source</a> · <a href="simulations/advanced/README.md">Docs</a> · <a href="outputs/videos/differentiable_physics.mp4">MP4</a><br>
<code>python tools/run.py differentiable_physics</code>
</td>
</tr>
</table>

---

## Installation &amp; Quick Start

### Windows (PowerShell)
```powershell
git clone https://github.com/Harsha754-ml/NVIDIA-Warp-From-Zero-to-Simulation.git
cd NVIDIA-Warp-From-Zero-to-Simulation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS
```bash
git clone https://github.com/Harsha754-ml/NVIDIA-Warp-From-Zero-to-Simulation.git
cd NVIDIA-Warp-From-Zero-to-Simulation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Verify Your GPU &amp; Run Your First Example
```bash
# 1. Inspect detected CPU/CUDA devices and Warp version
python fundamentals/level1_basics/01_device_and_init.py

# 2. List all registered simulations
python tools/run.py --list

# 3. Run a simulation (auto-uses CUDA if available, CPU fallback otherwise)
python tools/run.py particle_fountain --preset medium --mp4

# 4. Run on CPU explicitly with low preset
python tools/run.py bouncing_particles --device cpu --preset low --count 80
```

---

## Unified CLI Runner (`tools/run.py`)

| Flag | Description | Default |
|---|---|---|
| `--list` | List all available simulations | — |
| `--all` | Run every registered simulation | `false` |
| `--device` | `auto`, `cpu`, or `cuda:0` | `auto` |
| `--preset` | Quality preset: `low`, `medium`, `high` | `medium` |
| `--count` | Override particle/element count | preset-scaled |
| `--duration` | Override simulation duration (seconds) | simulation default |
| `--fps` | Override export frame rate | preset FPS |
| `--gif-width` | Override GIF width in pixels | `640` (`medium`) |
| `--seed` | Deterministic random seed | `42` |
| `--output-dir` | Custom output directory | `outputs/` |
| `--mp4` | Export H.264 MP4 video (via bundled `imageio-ffmpeg`) | `false` |
| `--no-gif` / `--no-png` | Skip GIF or PNG export | export both |

---

## Authentic Benchmark Results

Measured on **Windows 11**, **Intel Core i7-13650HX (20 logical cores)**, **NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 6 GiB VRAM)**, **15.63 GiB RAM**, **Python 3.12.7**, **Warp 1.20.1**, **CUDA Toolkit 13.4 / Driver 13.5**.

**Methodology:** Median wall-clock time across multiple repeats *after* JIT compilation warm-up, with explicit `wp.synchronize()` before stopping the timer. Raw data: [`outputs/benchmarks/benchmark_results.json`](outputs/benchmarks/benchmark_results.json).

![CPU vs GPU Benchmark](outputs/images/cpu_vs_gpu_benchmark.png)

| Workload | CPU (Warp) | GPU (RTX 4050) | Speedup |
|---|---:|---:|---:|
| SAXPY (4M float32) | 1.704 ms | 0.296 ms | **5.8×** |
| Trig Field (500K × 8 octaves) | 140.932 ms | 0.078 ms | **1,811.5×** |
| HashGrid Build + Query (16K) | 7.460 ms | 0.217 ms | **34.4×** |
| All-Pairs N-Body (2,048 bodies) | 6.202 ms | 0.233 ms | **26.6×** |

### HashGrid vs Brute-Force Neighbor Search Scaling
Raw data: [`outputs/benchmarks/spatial_hashing_benchmark.json`](outputs/benchmarks/spatial_hashing_benchmark.json) (search radius `0.55`, 3D domain `[0, 10]³`).

| Particles ($N$) | CPU HashGrid | CPU Brute-Force | GPU HashGrid | GPU Brute-Force |
|---:|---:|---:|---:|---:|
| 500 | 0.157 ms | 0.203 ms | 0.080 ms | 0.029 ms |
| 1,000 | 0.276 ms | 0.804 ms | 0.078 ms | 0.058 ms |
| 2,000 | 0.620 ms | 3.304 ms | 0.089 ms | 0.116 ms |
| 4,000 | 1.503 ms | 13.137 ms | 0.109 ms | 0.232 ms |
| 8,000 | 4.118 ms | 54.615 ms | **0.218 ms** | 0.474 ms |

Reproduce locally:
```bash
python simulations/advanced/cpu_vs_gpu_benchmark.py
python simulations/advanced/spatial_hashing_benchmark.py
```

---

## Repository Structure

```text
NVIDIA-Warp-From-Zero-to-Simulation/
├── .github/workflows/ci.yml    # CPU-compatible CI tests & link checks
├── docs/                       # Structured learning guides & Warp 1.20 notes
├── fundamentals/
│   ├── level1_basics/          # 6 beginner GPU programming scripts
│   └── level2_math/            # 5 mathematical & spatial computing scripts
├── lessons/                    # Preserved 12 original interactive OpenGL/Matplotlib lessons
├── simulations/
│   ├── particles/              # Level 3: gravity, emitter, vortex, boids, N-body
│   ├── mechanics/              # Level 4: projectile, chaos pendulum, springs, rigid bodies
│   ├── deformable/             # Level 5: PBD cloth & elastic soft body
│   ├── fluids/                 # Level 6: 2D SPH, 3D SPH, curl-noise vortex flow
│   └── advanced/               # Level 7: raycasting, differentiable physics, benchmarks
├── tools/                      # Shared utilities & unified CLI runner (run.py)
├── outputs/
│   ├── gifs/                   # Optimized GitHub README GIFs
│   ├── videos/                 # H.264 MP4 renders
│   ├── images/                 # Static PNG previews & benchmark charts
│   └── benchmarks/             # Authentic measured JSON benchmarks
├── tests/                      # Automated CPU smoke tests & doc/link checks
├── pyproject.toml
└── requirements.txt
```

---

## Documentation Index

1. [Getting Started & Installation](docs/01_getting_started.md)
2. [GPU Architecture & Warp Basics](docs/02_gpu_architecture_and_warp_basics.md)
3. [Mathematical & Spatial Computing](docs/03_math_and_spatial_computing.md)
4. [Physics Simulations Guide](docs/04_physics_simulations_guide.md)
5. [Differentiable Physics & Performance Profiling](docs/05_differentiable_physics_and_performance.md)
6. [Warp 1.20.1 API Compatibility Notes](docs/06_warp_1_20_compatibility_notes.md)
7. [Original 12 Interactive Lessons](lessons/README.md)

---

## CPU &amp; GPU Compatibility

- **CUDA GPUs (Recommended):** All 11 fundamentals, all 16 visual simulations, both benchmarks, and all 12 interactive lessons run on CUDA GPUs. Default presets target 6 GB VRAM laptops safely.
- **CPU Fallback:** All Level 1–2 fundamentals, all CLI simulations via `--device cpu`, and the full `pytest` CI suite run on CPU without a GPU (expect slower runtime on large particle counts).
- **CI vs Local GPU Tests:** GitHub Actions runs CPU-only smoke tests, CLI checks, and README link validation. Local CUDA benchmarks and high-preset renders are run on an NVIDIA GPU.

---

## Troubleshooting

- **`No module named 'warp.sim'`:** In Warp 1.20+, `warp.sim` was spun out into the separate **Newton** package. See [Warp 1.20.1 API Compatibility Notes](docs/06_warp_1_20_compatibility_notes.md).
- **`wp.select() has been removed`:** Replace with `wp.where(cond, val_if_true, val_if_false)`.
- **Out of GPU memory:** Use `--preset low` or pass a smaller `--count`.
- **MP4 export skipped:** Ensure `imageio` and `imageio-ffmpeg` are installed (`pip install -r requirements.txt`).
- **First run feels slow:** Warp JIT-compiles each kernel once and caches it locally. Subsequent runs load instantaneously from cache.

---

## Contributing &amp; License

Contributions (new simulations, bug fixes, clearer explanations, or additional benchmarks) are welcome! Please run `pytest -v tests/` before opening a pull request so CPU smoke tests and README link checks stay green.

> **License status:** No `LICENSE` file currently exists in this repository. We recommend **MIT** or **Apache-2.0** (matching NVIDIA Warp's Apache-2.0 spirit) — please confirm which license you would like added.

### Acknowledgments
- [NVIDIA Warp Documentation](https://nvidia.github.io/warp/)
- [NVIDIA Warp GitHub Repository](https://github.com/NVIDIA/warp)
- Müller et al. for classic Smoothed Particle Hydrodynamics (SPH) and Position-Based Dynamics (PBD) formulations.
