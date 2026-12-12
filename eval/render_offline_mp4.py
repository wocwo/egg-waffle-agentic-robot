#!/usr/bin/env python3
"""Offline 3D station renderer. No Omniverse, no RTX, no display required.

Renders a deterministic isometric sequence with PIL and (if available) encodes
MP4 via imageio-ffmpeg. If no encoder is installed, the PNG frame sequence is
still produced and the script exits successfully with ``video_written=false``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

Vec3 = tuple[float, float, float]


def _project(point: Iterable[float], *, azimuth: float, scale: float, cx: float, cy: float) -> tuple[float, float]:
    x, y, z = (float(v) for v in point)
    xr = x * math.cos(azimuth) - y * math.sin(azimuth)
    yr = x * math.sin(azimuth) + y * math.cos(azimuth)
    return cx + xr * scale, cy - z * scale + yr * scale * 0.32


def _line(draw: ImageDraw.ImageDraw, a: Vec3, b: Vec3, *, azimuth: float, scale: float, cx: float, cy: float,
          fill: tuple[int, int, int], width: int = 2) -> None:
    draw.line([_project(a, azimuth=azimuth, scale=scale, cx=cx, cy=cy), _project(b, azimuth=azimuth, scale=scale, cx=cx, cy=cy)],
              fill=fill, width=width)


def _poly(draw: ImageDraw.ImageDraw, points: list[Vec3], *, azimuth: float, scale: float, cx: float, cy: float,
          fill: tuple[int, int, int], outline: tuple[int, int, int] | None = None) -> None:
    pts = [_project(p, azimuth=azimuth, scale=scale, cx=cx, cy=cy) for p in points]
    draw.polygon(pts, fill=fill, outline=outline)


def render_frame(frame: int, total: int, width: int = 720, height: int = 540) -> Image.Image:
    img = Image.new("RGB", (width, height), (12, 16, 24))
    draw = ImageDraw.Draw(img)
    # Background glow gradient.
    for y in range(height):
        shade = int(12 + 20 * (y / height))
        draw.line([(0, y), (width, y)], fill=(shade, shade + 5, shade + 12))
    phase = 2 * math.pi * frame / max(1, total)
    azimuth = -0.65 + 0.12 * math.sin(phase)
    scale = 212.0
    cx, cy = width * 0.52, height * 0.84

    # Table and floor grid.
    _poly(draw, [(-0.25, -0.45, 0.9), (0.95, -0.45, 0.9), (0.95, 0.45, 0.9), (-0.25, 0.45, 0.9)],
          azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(39, 45, 58), outline=(90, 102, 120))
    for gx in np.linspace(-0.2, 0.9, 6):
        _line(draw, (float(gx), -0.4, 0.901), (float(gx), 0.4, 0.901), azimuth=azimuth, scale=scale, cx=cx, cy=cy,
              fill=(55, 62, 78), width=1)
    # Waffle iron.
    _poly(draw, [(0.45, -0.16, 1.02), (0.67, -0.16, 1.02), (0.67, 0.16, 1.02), (0.45, 0.16, 1.02)],
          azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(72, 55, 45), outline=(160, 120, 90))
    lid_lift = 0.11 + 0.11 * max(0.0, math.sin(phase))
    for x in (0.46, 0.66):
        _line(draw, (x, -0.15, 1.02), (x, -0.15, 1.02 + lid_lift), azimuth=azimuth, scale=scale, cx=cx, cy=cy,
              fill=(180, 130, 90), width=2)
        _line(draw, (x, 0.15, 1.02), (x, 0.15, 1.02 + lid_lift), azimuth=azimuth, scale=scale, cx=cx, cy=cy,
              fill=(180, 130, 90), width=2)
    _line(draw, (0.45, -0.16, 1.02 + lid_lift), (0.67, -0.16, 1.02 + lid_lift), azimuth=azimuth, scale=scale, cx=cx, cy=cy,
          fill=(210, 150, 95), width=3)
    # Waffle on tray.
    waffle_z = 0.935 + 0.01 * math.sin(phase * 2)
    _poly(draw, [(0.68, -0.09, waffle_z), (0.8, -0.09, waffle_z), (0.8, 0.09, waffle_z), (0.68, 0.09, waffle_z)],
          azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(224, 174, 76), outline=(255, 218, 130))
    # Cup and box.
    _poly(draw, [(0.24, -0.25, 1.04), (0.32, -0.25, 1.04), (0.32, -0.17, 1.04), (0.24, -0.17, 1.04)],
          azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(80, 150, 210), outline=(150, 210, 250))
    _poly(draw, [(0.28, 0.25, 0.95), (0.44, 0.25, 0.95), (0.44, 0.39, 0.95), (0.28, 0.39, 0.95)],
          azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(180, 120, 60), outline=(230, 170, 100))

    # Robot base, torso, head.
    _line(draw, (0, 0, 0.0), (0, 0, 0.9), azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(70, 80, 100), width=8)
    _line(draw, (0, 0, 0.9), (0, 0, 1.36), azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(180, 194, 210), width=10)
    head = (0.015, 0.0, 1.52)
    _poly(draw, [(head[0] - 0.06, -0.06, head[2] - 0.04), (head[0] + 0.08, -0.06, head[2] - 0.04),
                 (head[0] + 0.08, 0.06, head[2] - 0.04), (head[0] - 0.06, 0.06, head[2] - 0.04)],
          azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=(100, 210, 240), outline=(180, 240, 255))
    # Dual arms (animated, mirrored).
    reach = 0.12 * math.sin(phase)
    for side, color in ((-1, (110, 210, 255)), (1, (255, 190, 110))):
        shoulder = (0.0, side * 0.2, 1.30)
        elbow = (0.24 + reach, side * (0.34 + 0.05 * math.sin(phase + side)), 1.22)
        wrist = (0.43 + 0.2 * reach, side * 0.22, 1.13)
        _line(draw, shoulder, elbow, azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=color, width=6)
        _line(draw, elbow, wrist, azimuth=azimuth, scale=scale, cx=cx, cy=cy, fill=color, width=5)
        _line(draw, wrist, (wrist[0] + 0.08, wrist[1], wrist[2] - 0.02), azimuth=azimuth, scale=scale, cx=cx, cy=cy,
              fill=(235, 240, 245), width=3)
    # Camera markers.
    for x, y, z in ((0.02, 0.0, 1.58), (0.44, 0.2, 1.16)):
        sx, sy = _project((x, y, z), azimuth=azimuth, scale=scale, cx=cx, cy=cy)
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 70, 70))

    draw.rectangle([18, 18, 360, 92], fill=(8, 12, 20))
    draw.text((28, 26), "EGG-WAFFLE / OFFLINE 3D PREVIEW", fill=(230, 235, 245))
    draw.text((28, 48), "fixed station | waist turn | dual arm | F/T safety shell", fill=(120, 190, 220))
    draw.text((28, 68), f"frame {frame:04d}/{total:04d}   no RTX / no Omniverse", fill=(150, 160, 180))
    draw.text((width - 300, height - 34), "SafetyReflex: FREE_MOVE / CONTACT / HARD", fill=(110, 220, 160))
    return img


def encode_mp4(frames_dir: Path, output: Path, fps: int) -> tuple[bool, str]:
    try:
        import imageio.v2 as imageio

        files = sorted(frames_dir.glob("frame_*.png"))
        with imageio.get_writer(output, fps=fps, codec="libx264", quality=8) as writer:
            for file in files:
                writer.append_data(imageio.imread(file))
        return True, "imageio-ffmpeg"
    except Exception as exc:
        imageio_error = str(exc)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg, "-y", "-framerate", str(fps), "-i", str(frames_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output),
        ]
        proc = subprocess.run(command, capture_output=True, text=True)
        if proc.returncode == 0:
            return True, "ffmpeg"
        return False, proc.stderr[-400:]
    return False, f"no imageio/ffmpeg encoder ({imageio_error})"


def render(output: str | Path = "artifacts/offline_preview.mp4", *, frames: int = 96, fps: int = 24,
           width: int = 720, height: int = 540, keep_frames: bool = True) -> dict[str, object]:
    out = Path(output)
    frames_dir = out.parent / (out.stem + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(int(frames)):
        render_frame(i, int(frames), width, height).save(frames_dir / f"frame_{i:04d}.png")
    video_written, encoder = encode_mp4(frames_dir, out, fps)
    if video_written and not keep_frames:
        shutil.rmtree(frames_dir)
    report = {
        "output": str(out),
        "video_written": bool(video_written),
        "encoder": encoder,
        "frames": int(frames),
        "fps": int(fps),
        "frames_dir": str(frames_dir) if keep_frames or not video_written else None,
        "renderer": "PIL isometric 3D projection (offline, no RTX)",
    }
    (out.parent / "render_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/offline_preview.mp4")
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--drop-frames", action="store_true")
    args = parser.parse_args()
    print(json.dumps(render(args.output, frames=args.frames, fps=args.fps, width=args.width,
                            height=args.height, keep_frames=not args.drop_frames), indent=2))


if __name__ == "__main__":
    main()
