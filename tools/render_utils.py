"""Headless frame capture and optimized PNG / GIF / MP4 export utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


def fig_to_rgb(fig: Figure) -> np.ndarray:
    """Render a Matplotlib figure into a contiguous (H, W, 3) uint8 RGB array."""
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)


def _resize_frame(frame: np.ndarray, target_width: int, make_even: bool = False) -> np.ndarray:
    """Resize RGB frame preserving aspect ratio (with even dims for H.264 MP4)."""
    h, w = frame.shape[:2]
    if w == target_width and (not make_even or (w % 2 == 0 and h % 2 == 0)):
        return frame
    scale = target_width / float(w)
    new_w = target_width
    new_h = max(2, int(round(h * scale)))
    if make_even:
        new_w = new_w if new_w % 2 == 0 else new_w - 1
        new_h = new_h if new_h % 2 == 0 else new_h - 1
    img = Image.fromarray(frame).resize((new_w, new_h), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def save_png(frame: np.ndarray, path: Path, width: int | None = None) -> Path:
    """Save a single RGB frame as a PNG image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = _resize_frame(frame, width) if width else frame
    Image.fromarray(out).save(path, optimize=True)
    return path


def save_gif(
    frames: Sequence[np.ndarray],
    path: Path,
    fps: int = 24,
    width: int = 640,
    colors: int = 96,
    max_frames: int = 72,
) -> Path:
    """Save an optimized, GitHub-friendly animated GIF using adaptive palette quantization."""
    if not frames:
        raise ValueError("Cannot save GIF with zero frames.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Subsample evenly when long so GIF stays crisp yet lightweight for GitHub READMEs
    if len(frames) > max_frames:
        idxs = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        used = [frames[int(i)] for i in idxs]
        eff_fps = max(8, int(round(fps * (max_frames / len(frames)))))
    else:
        used = list(frames)
        eff_fps = fps

    # Quantize with a shared palette derived from sampled frames for clean colors & small size
    resized = [_resize_frame(f, width) for f in used]
    pil_frames = [Image.fromarray(f) for f in resized]

    sample_indices = np.linspace(0, len(pil_frames) - 1, min(8, len(pil_frames)), dtype=int)
    strip_w = pil_frames[0].width
    strip_h = pil_frames[0].height * len(sample_indices)
    strip = Image.new("RGB", (strip_w, strip_h))
    for k, idx in enumerate(sample_indices):
        strip.paste(pil_frames[int(idx)], (0, k * pil_frames[0].height))
    palette_img = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)

    quantized = [
        img.quantize(palette=palette_img, dither=Image.Dither.NONE)
        for img in pil_frames
    ]

    duration_ms = max(20, int(round(1000.0 / max(1, eff_fps))))
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return path


def save_mp4(
    frames: Sequence[np.ndarray],
    path: Path,
    fps: int = 24,
    width: int | None = None,
) -> Path | None:
    """Save an H.264 MP4 video via imageio-ffmpeg. Returns None gracefully if unavailable."""
    if not frames:
        raise ValueError("Cannot save MP4 with zero frames.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio
    except ImportError:
        print(f"[WARN] imageio not installed; skipping MP4 export ({path.name}).")
        return None

    target_w = width if width is not None else frames[0].shape[1]
    if target_w % 2 != 0:
        target_w -= 1
    try:
        with imageio.get_writer(
            str(path),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="error",
        ) as writer:
            for f in frames:
                writer.append_data(_resize_frame(f, target_w, make_even=True))
        return path
    except Exception as exc:
        print(f"[WARN] MP4 encoding failed for {path.name}: {exc}")
        return None


def export_visual_outputs(
    frames: Sequence[np.ndarray],
    name: str,
    dirs: dict[str, Path],
    *,
    fps: int = 24,
    gif_width: int = 720,
    mp4_width: int | None = None,
    preview_index: int | None = None,
    export_gif: bool = True,
    export_mp4: bool = False,
    export_png: bool = True,
    gif_colors: int = 128,
) -> dict[str, Path | None]:
    """Export matching PNG, GIF, and optional MP4 outputs for a simulation."""
    results: dict[str, Path | None] = {"png": None, "gif": None, "mp4": None}
    if not frames:
        raise ValueError(f"Simulation '{name}' produced no frames.")

    if export_png:
        idx = len(frames) * 2 // 3 if preview_index is None else max(0, min(len(frames) - 1, preview_index))
        results["png"] = save_png(frames[idx], dirs["images"] / f"{name}.png")

    if export_gif:
        results["gif"] = save_gif(frames, dirs["gifs"] / f"{name}.gif", fps=fps, width=gif_width, colors=gif_colors)

    if export_mp4:
        results["mp4"] = save_mp4(frames, dirs["videos"] / f"{name}.mp4", fps=fps, width=mp4_width)

    return results


def make_dark_figure(
    figsize: tuple[float, float] = (8.0, 5.2),
    dpi: int = 120,
    bg: str = "#0b0f19",
):
    """Create a crisp dark-theme Matplotlib figure suitable for scientific visuals."""
    fig = Figure(figsize=figsize, dpi=dpi, facecolor=bg)
    ax = fig.add_subplot(111, facecolor=bg)
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    return fig, ax
