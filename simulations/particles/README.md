# Level 3 — Particle Simulations

Interactive and headless GPU particle systems progressing from gravity and collisions to emergent flocking and N-body astrophysics.

| Simulation | Concepts | Preview |
|---|---|---|
| [`bouncing_particles.py`](bouncing_particles.py) | Gravity, wall restitution, HashGrid particle-particle collisions | `outputs/gifs/bouncing_particles.gif` |
| [`particle_fountain.py`](particle_fountain.py) | Continuous emitter, lifetime recycling, GPU RNG | `outputs/gifs/particle_fountain.gif` |
| [`vortex_attractors.py`](vortex_attractors.py) | Orbiting attractors/repellers, tangential vortex forces | `outputs/gifs/vortex_attractors.gif` |
| [`boids_flocking.py`](boids_flocking.py) | Separation, alignment, cohesion via `wp.HashGrid` | `outputs/gifs/boids_flocking.gif` |
| [`nbody_gravity.py`](nbody_gravity.py) | Softened Newtonian all-pairs gravity galaxy merger | `outputs/gifs/nbody_gravity.gif` |

## Run Any Example
```bash
python simulations/particles/particle_fountain.py --preset medium --mp4
python simulations/particles/boids_flocking.py --device cpu --preset low
```
