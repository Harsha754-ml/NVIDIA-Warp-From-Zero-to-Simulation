"""CPU-compatible smoke tests for CLI runner and physics simulations."""

from __future__ import annotations

from pathlib import Path

from tools.run import REGISTRY, run_one
from tools.sim_utils import SimConfig


def test_registry_modules_exist():
    root = Path(__file__).resolve().parents[1]
    assert len(REGISTRY) >= 15
    for name, meta in REGISTRY.items():
        rel = meta["module"].replace(".", "/") + ".py"
        assert (root / rel).is_file(), f"Missing simulation module for {name}: {rel}"


def test_bouncing_particles_smoke_cpu(tmp_path: Path):
    res = run_one(
        "bouncing_particles",
        SimConfig(
            device="cpu",
            preset="low",
            count=40,
            duration=0.25,
            fps=8,
            output_dir=tmp_path,
            export_gif=True,
            export_png=True,
            export_mp4=False,
        ),
    )
    assert res["outputs"]["gif"].is_file()
    assert res["outputs"]["png"].is_file()


def test_projectile_motion_smoke_cpu(tmp_path: Path):
    res = run_one(
        "projectile_motion",
        SimConfig(
            device="cpu",
            preset="low",
            duration=0.25,
            fps=8,
            output_dir=tmp_path,
            export_gif=True,
            export_png=True,
            export_mp4=False,
        ),
    )
    assert res["outputs"]["gif"].is_file()
    assert res["outputs"]["png"].is_file()


def test_differentiable_physics_converges_cpu(tmp_path: Path):
    res = run_one(
        "differentiable_physics",
        SimConfig(
            device="cpu",
            preset="low",
            output_dir=tmp_path,
            export_gif=False,
            export_png=True,
            export_mp4=False,
        ),
    )
    assert res["final_miss_m"] < 0.25, f"Expected differentiable optimization to converge, got {res['final_miss_m']}"
