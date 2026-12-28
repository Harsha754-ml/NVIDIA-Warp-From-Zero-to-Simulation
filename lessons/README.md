# Original Interactive Lessons (`lessons/`)

These 12 original scripts were the starting point of this repository. They are preserved intact so readers can trace the original step-by-step progression from a first Warp kernel to an interactive OpenGL metaball fluid.

| # | Script | Topic | Interactive / Backend |
|---|---|---|---|
| 01 | `01_first_kernel.py` | Squaring an array on GPU | Console |
| 02 | `02_vectors.py` | `wp.vec3` vector arithmetic | Console |
| 03 | `03_particles.py` | 5 particles under gravity | Console |
| 04 | `04_particle_rendering.py` | 1,000 bouncing particles | Matplotlib window |
| 05 | `05_interactive_particles.py` | 5,000 particles with mouse attract/repel | Matplotlib window |
| 06 | `06_opengl_particles.py` | 50,000 particles rendered via OpenGL | Pyglet / OpenGL |
| 07 | `07_particle_shaders.py` | Speed-colored GLSL glowing particles | Pyglet / OpenGL |
| 08 | `08_particle_trails.py` | Particle motion trail history | Pyglet / OpenGL |
| 09 | `09_flow_fields.py` | Flow field + vortex mouse interaction | Pyglet / OpenGL |
| 10 | `10_spatial_hashing.py` | `wp.HashGrid` particle repulsion | Pyglet / OpenGL |
| 11 | `11_sph_fluid.py` | Interactive 2D SPH fluid | Pyglet / OpenGL |
| 12 | `12_metaball_fluid.py` | Two-pass FBO metaball liquid shader | Pyglet / OpenGL |

> **Note:** Lessons `04`–`12` open interactive desktop windows and default to `DEVICE = "cuda:0"`. For headless execution, CPU fallback, reproducible GIF/PNG/MP4 exports, and the full 7-level curriculum, see [`../fundamentals/`](../fundamentals/) and [`../simulations/`](../simulations/).
