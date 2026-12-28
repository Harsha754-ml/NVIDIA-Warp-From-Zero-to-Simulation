"""Shared helpers for device selection, quality presets, memory safety, and seeding."""

from __future__ import annotations

import os
import platform
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"

# Hardware-aware defaults tuned for a 6 GB VRAM laptop GPU (e.g. RTX 4050)
PRESETS: dict[str, dict[str, Any]] = {
    "low": {
        "scale": 0.45,
        "gif_width": 640,
        "video_width": 960,
        "video_height": 540,
        "fps": 24,
        "duration": 5.0,
        "dpi": 96,
    },
    "medium": {
        "scale": 1.0,
        "gif_width": 640,
        "video_width": 1280,
        "video_height": 720,
        "fps": 24,
        "duration": 6.0,
        "dpi": 120,
    },
    "high": {
        "scale": 2.0,
        "gif_width": 880,
        "video_width": 1920,
        "video_height": 1080,
        "fps": 30,
        "duration": 8.0,
        "dpi": 160,
    },
}


@dataclass(frozen=True)
class SimConfig:
    """Common configuration shared across simulations."""

    device: str = "auto"
    preset: str = "medium"
    seed: int = 42
    count: int | None = None
    duration: float | None = None
    fps: int | None = None
    gif_width: int | None = None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    export_gif: bool = True
    export_mp4: bool = False
    export_png: bool = True
    headless: bool = True
    show: bool = False


def init_warp(quiet: bool = True) -> None:
    """Initialize NVIDIA Warp once with sensible settings."""
    if quiet:
        wp.config.quiet = True
    wp.init()


def resolve_device(requested: str = "auto") -> str:
    """Resolve requested device ('auto', 'cpu', 'cuda', 'cuda:0') with safe fallback."""
    init_warp(quiet=True)
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    if req in ("auto", "cuda", "gpu", "cuda:0"):
        if wp.is_cuda_available():
            return "cuda:0"
        if req == "auto":
            return "cpu"
        print("[WARN] CUDA device requested but unavailable. Falling back to 'cpu'.")
        return "cpu"
    # Specific CUDA index e.g. cuda:1
    if req.startswith("cuda:"):
        try:
            idx = int(req.split(":", 1)[1])
            if wp.is_cuda_available() and idx < wp.get_cuda_device_count():
                return f"cuda:{idx}"
        except ValueError:
            pass
        print(f"[WARN] Device '{requested}' unavailable. Falling back to 'cpu'.")
        return "cpu"
    raise ValueError(f"Unsupported device '{requested}'. Choose from: auto, cpu, cuda:0.")


def get_preset(name: str) -> dict[str, Any]:
    """Return a validated quality preset dictionary."""
    key = name.strip().lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Choose from: {', '.join(PRESETS)}.")
    return dict(PRESETS[key])


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python and NumPy RNGs deterministically."""
    random.seed(seed)
    return np.random.default_rng(seed)


def estimate_vram_check(device: str, required_bytes: int, reserve_ratio: float = 0.75) -> None:
    """Warn or raise if a requested allocation exceeds safe VRAM budget."""
    if not device.startswith("cuda"):
        return
    try:
        dev = wp.get_device(device)
        total = getattr(dev, "total_memory", 0)
        if total and required_bytes > total * reserve_ratio:
            req_mb = required_bytes / (1024**2)
            tot_mb = total / (1024**2)
            raise MemoryError(
                f"Estimated GPU allocation ({req_mb:.1f} MB) exceeds {reserve_ratio:.0%} "
                f"of {device} VRAM ({tot_mb:.1f} MB). Lower --count or use --preset low."
            )
    except MemoryError:
        raise
    except Exception:
        pass


def get_system_info() -> dict[str, Any]:
    """Collect reproducible hardware and software version metadata."""
    init_warp(quiet=True)
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "Unknown"),
        "cpu_cores_logical": os.cpu_count(),
        "warp_version": wp.__version__,
        "numpy_version": np.__version__,
        "cuda_available": bool(wp.is_cuda_available()),
        "gpu_name": None,
        "gpu_arch": None,
        "gpu_vram_gb": None,
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        info["ram_gb"] = None

    if wp.is_cuda_available():
        try:
            dev = wp.get_cuda_device(0)
            info["gpu_name"] = dev.name
            info["gpu_arch"] = f"sm_{dev.arch}"
            info["gpu_vram_gb"] = round(dev.total_memory / (1024**3), 2)
        except Exception:
            pass
    return info


def ensure_output_dirs(base_dir: Path | None = None) -> dict[str, Path]:
    """Ensure standard outputs/ subdirectories exist and return their paths."""
    root = Path(base_dir) if base_dir is not None else DEFAULT_OUTPUT_DIR
    dirs = {
        "root": root,
        "gifs": root / "gifs",
        "videos": root / "videos",
        "images": root / "images",
        "benchmarks": root / "benchmarks",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def scale_count(base_count: int, preset_name: str, override: int | None = None, minimum: int = 16) -> int:
    """Compute a particle/grid count from base count, quality preset, and optional override."""
    if override is not None:
        if override < 1:
            raise ValueError("--count must be a positive integer.")
        return override
    scale = get_preset(preset_name)["scale"]
    return max(minimum, int(round(base_count * scale)))
