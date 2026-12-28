"""Unified command-line runner for NVIDIA Warp: From Zero to Simulation.

Examples:
    python tools/run.py --list
    python tools/run.py particle_fountain --preset medium --mp4
    python tools/run.py boids_flocking --device cpu --preset low --count 120
    python tools/run.py --all --preset low
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_utils import DEFAULT_OUTPUT_DIR, SimConfig

REGISTRY: dict[str, dict[str, str]] = {
    # Level 3 — Particles
    "bouncing_particles": {"module": "simulations.particles.bouncing_particles", "category": "particles", "level": "L3"},
    "particle_fountain": {"module": "simulations.particles.particle_fountain", "category": "particles", "level": "L3"},
    "vortex_attractors": {"module": "simulations.particles.vortex_attractors", "category": "particles", "level": "L3"},
    "boids_flocking": {"module": "simulations.particles.boids_flocking", "category": "particles", "level": "L3"},
    "nbody_gravity": {"module": "simulations.particles.nbody_gravity", "category": "particles", "level": "L3"},
    # Level 4 — Mechanics
    "projectile_motion": {"module": "simulations.mechanics.projectile_motion", "category": "mechanics", "level": "L4"},
    "double_pendulum": {"module": "simulations.mechanics.double_pendulum", "category": "mechanics", "level": "L4"},
    "mass_spring_grid": {"module": "simulations.mechanics.mass_spring_grid", "category": "mechanics", "level": "L4"},
    "rigid_body_stack": {"module": "simulations.mechanics.rigid_body_stack", "category": "mechanics", "level": "L4"},
    # Level 5 — Deformable
    "cloth_sphere_collision": {"module": "simulations.deformable.cloth_sphere_collision", "category": "deformable", "level": "L5"},
    "soft_body_elastic": {"module": "simulations.deformable.soft_body_elastic", "category": "deformable", "level": "L5"},
    # Level 6 — Fluids
    "sph_fluid_2d": {"module": "simulations.fluids.sph_fluid_2d", "category": "fluids", "level": "L6"},
    "sph_fluid_3d": {"module": "simulations.fluids.sph_fluid_3d", "category": "fluids", "level": "L6"},
    "vortex_flow_field": {"module": "simulations.fluids.vortex_flow_field", "category": "fluids", "level": "L6"},
    # Level 7 — Advanced
    "sdf_raycasting": {"module": "simulations.advanced.sdf_raycasting", "category": "advanced", "level": "L7"},
    "differentiable_physics": {"module": "simulations.advanced.differentiable_physics", "category": "advanced", "level": "L7"},
}


def list_simulations() -> None:
    print("Available simulations:\n")
    print(f"  {'Name':26s} {'Level':6s} {'Category':12s} Module")
    print("  " + "-" * 78)
    for name, meta in REGISTRY.items():
        print(f"  {name:26s} {meta['level']:6s} {meta['category']:12s} {meta['module']}")


def run_one(name: str, cfg: SimConfig) -> dict:
    if name not in REGISTRY:
        raise KeyError(f"Unknown simulation '{name}'. Run with --list to see available names.")
    mod = importlib.import_module(REGISTRY[name]["module"])
    print(f"\n>>> Running {name} (device={cfg.device}, preset={cfg.preset}, seed={cfg.seed})")
    res = mod.run_simulation(cfg)
    print(f"<<< Done: {name} | device={res['device']} | frames={res['frames']} | elements={res['particles']}")
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools/run.py",
        description="Unified CLI runner for NVIDIA Warp: From Zero to Simulation.",
    )
    parser.add_argument("simulation", nargs="?", help="Simulation name (use --list to view all).")
    parser.add_argument("--list", action="store_true", help="List all available simulations.")
    parser.add_argument("--all", action="store_true", help="Run every registered simulation.")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda:0.")
    parser.add_argument("--preset", default="medium", choices=["low", "medium", "high"], help="Quality preset.")
    parser.add_argument("--count", type=int, default=None, help="Override particle/element count.")
    parser.add_argument("--duration", type=float, default=None, help="Override duration in seconds.")
    parser.add_argument("--fps", type=int, default=None, help="Override frames per second.")
    parser.add_argument("--gif-width", type=int, default=None, help="Override output GIF width in pixels.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output base directory.")
    parser.add_argument("--mp4", action="store_true", help="Also export H.264 MP4 video.")
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF export.")
    parser.add_argument("--no-png", action="store_true", help="Skip PNG preview export.")
    parser.add_argument("--headless", action="store_true", default=True, help="Run without opening GUI windows.")
    args = parser.parse_args(argv)

    if args.list:
        list_simulations()
        return 0

    if not args.all and not args.simulation:
        parser.print_help()
        print()
        list_simulations()
        return 1

    cfg = SimConfig(
        device=args.device,
        preset=args.preset,
        seed=args.seed,
        count=args.count,
        duration=args.duration,
        fps=args.fps,
        gif_width=args.gif_width,
        output_dir=args.output_dir,
        export_gif=not args.no_gif,
        export_mp4=args.mp4,
        export_png=not args.no_png,
        headless=args.headless,
    )

    targets = list(REGISTRY.keys()) if args.all else [args.simulation]
    failures: list[str] = []
    for name in targets:
        try:
            run_one(name, cfg)
        except Exception as exc:
            print(f"[ERROR] {name} failed: {exc}")
            failures.append(name)

    if failures:
        print(f"\nCompleted with {len(failures)} failure(s): {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
