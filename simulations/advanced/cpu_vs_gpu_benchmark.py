"""Level 7.4 — Reproducible CPU vs GPU Benchmark Suite & Chart Generator.

Benchmarks identical Warp workloads on CPU and CUDA (when available) with:
- Warm-up JIT compilation excluded from timing
- Explicit wp.synchronize() before starting/stopping timers
- Median timing across multiple repeats
- Saves authentic JSON results to outputs/benchmarks/benchmark_results.json
  and a clean bar chart to outputs/images/cpu_vs_gpu_benchmark.png

Run:
    python simulations/advanced/cpu_vs_gpu_benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.render_utils import fig_to_rgb, save_png
from tools.sim_utils import ensure_output_dirs, get_system_info, init_warp


@wp.kernel
def bench_saxpy(a: float, x: wp.array(dtype=float), y: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = a * x[i] + y[i]


@wp.kernel
def bench_nbody(pos: wp.array(dtype=wp.vec2), acc: wp.array(dtype=wp.vec2), n: int):
    i = wp.tid()
    pi = pos[i]
    ai = wp.vec2(0.0, 0.0)
    for j in range(n):
        d = pos[j] - pi
        r2 = wp.dot(d, d) + 0.05
        inv_r = 1.0 / wp.sqrt(r2)
        ai = ai + d * (inv_r * inv_r * inv_r)
    acc[i] = ai


@wp.kernel
def bench_hash_count(grid: wp.handle, pts: wp.array(dtype=wp.vec3), r: float, out: wp.array(dtype=int)):
    i = wp.tid()
    p = pts[i]
    r2 = r * r
    c = int(0)
    for j in wp.hash_grid_query(grid, p, r):
        d = p - pts[j]
        if wp.dot(d, d) <= r2:
            c += 1
    out[i] = c


@wp.kernel
def bench_trig_field(x: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    p = x[i]
    s = float(0.0)
    for k in range(8):
        fk = float(k + 1)
        s += wp.sin(p[0] * fk) * wp.cos(p[1] * fk) + wp.sin(p[2] * fk * 0.5)
    out[i] = s


def _median_ms(fn, warmup: int = 3, repeats: int = 10) -> float:
    for _ in range(warmup):
        fn()
    wp.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        wp.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def run_benchmark() -> dict:
    init_warp(quiet=True)
    sys_info = get_system_info()
    rng = np.random.default_rng(42)
    devices = ["cpu"]
    if wp.is_cuda_available():
        devices.append("cuda:0")

    results: list[dict] = []

    # 1. SAXPY (4M floats)
    n_saxpy = 4_000_000
    x_np = rng.standard_normal(n_saxpy).astype(np.float32)
    y_np = rng.standard_normal(n_saxpy).astype(np.float32)
    row = {"workload": "SAXPY (4M float32)", "size": n_saxpy}
    for dev in devices:
        x = wp.array(x_np, dtype=float, device=dev)
        y = wp.array(y_np, dtype=float, device=dev)
        o = wp.empty(n_saxpy, dtype=float, device=dev)
        row[f"{dev}_ms"] = round(_median_ms(lambda: wp.launch(bench_saxpy, dim=n_saxpy, inputs=[2.5, x, y, o], device=dev), 3, 12), 4)
    results.append(row)

    # 2. Trig Field (500K vec3 x 8 octaves)
    n_trig = 500_000
    t_np = rng.uniform(-5.0, 5.0, size=(n_trig, 3)).astype(np.float32)
    row = {"workload": "Trig Field (500K×8)", "size": n_trig}
    for dev in devices:
        tx = wp.array(t_np, dtype=wp.vec3, device=dev)
        to = wp.empty(n_trig, dtype=float, device=dev)
        row[f"{dev}_ms"] = round(_median_ms(lambda: wp.launch(bench_trig_field, dim=n_trig, inputs=[tx, to], device=dev), 3, 10), 4)
    results.append(row)

    # 3. HashGrid Build + Query (16K particles)
    n_grid = 16_000
    p3_np = rng.uniform(0.0, 10.0, size=(n_grid, 3)).astype(np.float32)
    row = {"workload": "HashGrid Query (16K)", "size": n_grid}
    for dev in devices:
        p3 = wp.array(p3_np, dtype=wp.vec3, device=dev)
        oc = wp.zeros(n_grid, dtype=int, device=dev)
        g = wp.HashGrid(dim_x=40, dim_y=40, dim_z=40, device=dev)

        def step_grid():
            g.build(p3, 0.45)
            wp.launch(bench_hash_count, dim=n_grid, inputs=[g.id, p3, 0.45, oc], device=dev)

        row[f"{dev}_ms"] = round(_median_ms(step_grid, 2, 8), 4)
    results.append(row)

    # 4. All-Pairs N-Body Gravity (2,048 bodies = 4.19M pairs)
    n_nb = 2_048
    p2_np = rng.uniform(-5.0, 5.0, size=(n_nb, 2)).astype(np.float32)
    row = {"workload": "N-Body (2,048 pairs²)", "size": n_nb}
    for dev in devices:
        p2 = wp.array(p2_np, dtype=wp.vec2, device=dev)
        acc = wp.zeros_like(p2)
        row[f"{dev}_ms"] = round(_median_ms(lambda: wp.launch(bench_nbody, dim=n_nb, inputs=[p2, acc, n_nb], device=dev), 2, 6), 4)
    results.append(row)

    # Compute speedups
    for r in results:
        if "cpu_ms" in r and "cuda:0_ms" in r:
            r["speedup"] = round(r["cpu_ms"] / max(r["cuda:0_ms"], 1e-6), 1)
        print(f"  {r['workload']:24s} | " + " | ".join(f"{k}={v}" for k, v in r.items() if k not in ("workload", "size")))

    dirs = ensure_output_dirs()
    json_path = dirs["benchmarks"] / "benchmark_results.json"
    payload = {"system": sys_info, "methodology": "Median wall-clock time after JIT warm-up with explicit wp.synchronize().", "results": results}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot crisp comparison chart
    labels = [r["workload"] for r in results]
    x_idx = np.arange(len(labels))
    fig = Figure(figsize=(9.2, 4.8), dpi=130, facecolor="#0b0f19")
    if "cuda:0_ms" in results[0]:
        ax1 = fig.add_subplot(1, 2, 1, facecolor="#0b0f19")
        ax2 = fig.add_subplot(1, 2, 2, facecolor="#0b0f19")
        cpu_vals = [r["cpu_ms"] for r in results]
        gpu_vals = [r["cuda:0_ms"] for r in results]
        speedups = [r["speedup"] for r in results]
        w = 0.36
        ax1.bar(x_idx - w / 2, cpu_vals, width=w, color="#64748b", label="CPU (Warp)")
        ax1.bar(x_idx + w / 2, gpu_vals, width=w, color="#76b900", label=f"GPU ({sys_info.get('gpu_name', 'CUDA')})")
        ax1.set_yscale("log")
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels(labels, rotation=20, ha="right", color="#cbd5e1", fontsize=8)
        ax1.set_ylabel("Median Time (ms, log scale)", color="#94a3b8", fontsize=8.5)
        ax1.set_title("Execution Time (Lower is Better)", color="#f8fafc", fontsize=10.5, fontweight="bold")
        ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
        ax1.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.5)

        bars = ax2.bar(x_idx, speedups, width=0.55, color="#38bdf8")
        for b, sp in zip(bars, speedups):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.03, f"{sp:.1f}×", ha="center", va="bottom", color="#f8fafc", fontsize=8.5, fontweight="bold")
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(labels, rotation=20, ha="right", color="#cbd5e1", fontsize=8)
        ax2.set_ylabel("Speedup (CPU / GPU)", color="#94a3b8", fontsize=8.5)
        ax2.set_title("CUDA Speedup Factor (Higher is Better)", color="#f8fafc", fontsize=10.5, fontweight="bold")
        ax2.set_ylim(0, max(speedups) * 1.2)
        ax2.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.5)

        for ax in (ax1, ax2):
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            for sp in ax.spines.values():
                sp.set_color("#334155")
    else:
        ax = fig.add_subplot(111, facecolor="#0b0f19")
        ax.bar(x_idx, [r["cpu_ms"] for r in results], color="#38bdf8")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=15, ha="right", color="#cbd5e1")
        ax.set_ylabel("Median Time (ms)", color="#94a3b8")
        ax.set_title("Warp CPU Benchmark (No CUDA GPU Detected)", color="#f8fafc")

    fig.suptitle(
        f"NVIDIA Warp {sys_info['warp_version']} — Authentic CPU vs GPU Benchmark",
        color="#e2e8f0",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    png_path = save_png(fig_to_rgb(fig), dirs["images"] / "cpu_vs_gpu_benchmark.png")
    print(f"Saved: {json_path}\nSaved: {png_path}")
    return payload


if __name__ == "__main__":
    run_benchmark()
