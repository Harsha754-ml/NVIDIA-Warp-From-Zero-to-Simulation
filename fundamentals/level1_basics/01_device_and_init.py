"""Level 1.1 — Warp Initialization and Device Detection.

Run:
    python fundamentals/level1_basics/01_device_and_init.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import warp as wp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.sim_utils import get_system_info, init_warp


def main() -> None:
    init_warp(quiet=False)

    print("\n=== Available Warp Devices ===")
    for dev in wp.get_devices():
        print(f"  - {dev} (alias: {dev.alias}, is_cuda: {dev.is_cuda})")

    print("\n=== Hardware & Software Summary ===")
    info = get_system_info()
    for key, value in info.items():
        print(f"  {key:18s}: {value}")

    if wp.is_cuda_available():
        cuda_dev = wp.get_cuda_device(0)
        print(f"\nCUDA ready! Compute capability: sm_{cuda_dev.arch}")
        print(f"Total VRAM: {cuda_dev.total_memory / (1024**3):.2f} GiB")
    else:
        print("\nCUDA not available. All Level 1-2 examples still run on 'cpu'.")


if __name__ == "__main__":
    main()
