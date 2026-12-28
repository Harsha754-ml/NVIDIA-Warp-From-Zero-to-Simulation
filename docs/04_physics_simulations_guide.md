# 04 — Physics Simulations Guide

## Integrator Choice Matters
| Method | Used In | Trade-off |
|---|---|---|
| **Symplectic Euler** | Particles, SPH fluids, mass-spring | Fast, simple, preserves bounded energy oscillation |
| **RK4** | Double pendulum, ODE comparison | 4× force evaluations per step, dramatically lower error & energy drift |
| **Position-Based Dynamics (PBD)** | Cloth, soft bodies | Unconditionally stable constraint projection, ideal for interactive graphics |

## Substepping for Stability
Stiff springs, rigid contacts, and SPH pressure waves require smaller effective time steps than the display frame rate (`1/24s` or `1/30s`). Every physics simulation in `simulations/` runs **multiple GPU substeps per rendered frame** without copying data back to the CPU between substeps.

## Smoothed Particle Hydrodynamics (SPH)
SPH approximates continuous fluid fields using a kernel function $W(r, h)$ over neighbors inside radius $h$:
- **Density**: $\rho_i = \sum_j m_j W_{\text{poly6}}(\|p_i - p_j\|, h)$
- **Pressure**: $P_i = \max(k (\rho_i - \rho_0), 0)$ (Tait/gas state equation)
- **Pressure gradient force**: symmetric Spiky kernel gradient guarantees momentum conservation.
- **Viscosity**: Laplacian-style smoothing diffuses relative velocities between neighboring particles.
