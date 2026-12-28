# Level 4 — Mechanical Physics Simulations

Pure-Warp implementations of classical mechanics: projectile drag, deterministic chaos, Hooke's law lattices, and impulse-based rigid body contacts with friction and restitution.

| Simulation | Concepts | Preview |
|---|---|---|
| [`projectile_motion.py`](projectile_motion.py) | Vacuum vs quadratic aerodynamic drag across 14 angles | `outputs/gifs/projectile_motion.gif` |
| [`double_pendulum.py`](double_pendulum.py) | Parallel RK4 chaos ensemble ($\Delta\theta_0 = 0.002$ rad) | `outputs/gifs/double_pendulum.gif` |
| [`mass_spring_grid.py`](mass_spring_grid.py) | 2D Hooke's law lattice with `wp.atomic_add` forces | `outputs/gifs/mass_spring_grid.gif` |
| [`rigid_body_stack.py`](rigid_body_stack.py) | Impulse-based rigid disks, friction, restitution & spin | `outputs/gifs/rigid_body_stack.gif` |

> **Warp 1.20 note:** `warp.sim` was moved out of `warp-lang` into the separate **Newton** package. Implementing these mechanics directly in Warp kernels keeps every equation transparent and educational.
