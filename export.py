"""Export highlight segments to MP4 clips via FFmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def export_segment_copy(
    video_path: Path,
    start: float,
    duration: float,
    out_path: Path,
) -> bool:
    """Fast stream copy cut. Returns False if ffmpeg fails."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start),
        "-i",
        str(video_path),
        "-t",
        str(duration),
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0


def export_segment_reencode(
    video_path: Path,
    start: float,
    duration: float,
    out_path: Path,
    preset: str = "veryfast",
    crf: int = 23,
) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start),
        "-i",
        str(video_path),
        "-t",
        str(duration),
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0


def export_segment(
    video_path: Path,
    start: float,
    end: float,
    out_path: Path,
    config: dict[str, Any],
) -> str:
    """Export one segment. Returns method used: 'copy' or 'reencode'."""
    duration = end - start
    prefer_copy = config.get("prefer_stream_copy", True)

    if prefer_copy and export_segment_copy(video_path, start, duration, out_path):
        return "copy"

    preset = config.get("reencode_preset", "veryfast")
    crf = config.get("reencode_crf", 23)
    if export_segment_reencode(video_path, start, duration, out_path, preset, crf):
        return "reencode"

    raise RuntimeError(f"Failed to export segment to {out_path}")


def export_all_segments(
    video_path: Path,
    segments: list[dict[str, float]],
    output_dir: Path,
    config: dict[str, Any],
) -> list[dict[str, str | float]]:
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem

    results: list[dict[str, str | float]] = []
    for i, seg in enumerate(segments, 1):
        out_name = f"{stem}_highlight_{i:02d}.mp4"
        out_path = output_dir / out_name
        method = export_segment(
            video_path,
            seg["start"],
            seg["end"],
            out_path,
            config,
        )
        results.append(
            {
                "index": i,
                "path": str(out_path),
                "start": seg["start"],
                "end": seg["end"],
                "duration": seg["duration"],
                "method": method,
            }
        )
        print(f"  Exported {out_name} ({method}, {seg['duration']:.1f}s)")

    return results
