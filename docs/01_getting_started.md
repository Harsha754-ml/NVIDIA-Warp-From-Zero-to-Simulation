# 01 — Getting Started with NVIDIA Warp

## What is NVIDIA Warp?
**NVIDIA Warp** is an open-source Python framework for high-performance simulation, spatial computing, and differentiable programming. You write Python functions decorated with `@wp.kernel`, and Warp **JIT-compiles** them into native CUDA (GPU) or C++ (CPU) machine code — giving you Python ergonomics with compiled GPU speed.

## Prerequisites
- **Python**: 3.10–3.12 (verified with Python 3.12.7)
- **GPU (optional but recommended)**: NVIDIA CUDA-capable GPU with current driver. Every Level 1–2 example and CPU-compatible simulation also runs on `--device cpu`.
- **VRAM**: Default presets are tuned for a **6 GB laptop GPU** (e.g., RTX 4050).

## Installation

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

## Verify Your Setup
```bash
python fundamentals/level1_basics/01_device_and_init.py
```

Expected output lists both `"cpu"` and (if present) `"cuda:0"` along with your GPU name, compute capability (`sm_89` for RTX 4050), and total VRAM.
