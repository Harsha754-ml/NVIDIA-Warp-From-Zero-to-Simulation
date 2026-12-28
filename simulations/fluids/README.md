# Level 6 — Fluid Simulations

Particle-based fluids powered by NVIDIA Warp's `wp.HashGrid` and divergence-free `wp.curlnoise`.

| Simulation | Concepts | Preview |
|---|---|---|
| [`sph_fluid_2d.py`](sph_fluid_2d.py) | 2D SPH dam break with Poly6/Spiky kernels & obstacle deflection | `outputs/gifs/sph_fluid_2d.gif` |
| [`sph_fluid_3d.py`](sph_fluid_3d.py) | 3D SPH fluid column collapsing in a tank | `outputs/gifs/sph_fluid_3d.gif` |
| [`vortex_flow_field.py`](vortex_flow_field.py) | RK2 advection in Lamb-Oseen vortices + GPU curl noise | `outputs/gifs/vortex_flow_field.gif` |
