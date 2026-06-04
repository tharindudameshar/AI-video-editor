#!/usr/bin/env python3
"""Batch detect and export cricket highlight clips."""

from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

from detect import detect_segments, load_config, save_segments_json
from export import export_all_segments


def default_output_root() -> Path:
    return Path(__file__).resolve().parent.parent / "highlights"


def collect_videos(
    input_dir: Path,
    pattern: str,
    single: Path | None,
) -> list[Path]:
    if single:
        p = single.resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Video not found: {p}")
        return [p]

    input_dir = input_dir.resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    skip_dirs = {"shorts", "awurudu", "highlights", "cricket-highlights", ".venv"}
    skip_prefixes = ("MVI_",)  # ground-camera clips; use DJI sources for match highlights
    videos: list[Path] = []
    for f in sorted(input_dir.iterdir()):
        if f.is_dir() and f.name in skip_dirs:
            continue
        if f.is_file() and fnmatch.fnmatch(f.name, pattern):
            if f.name.startswith(skip_prefixes):
                continue
            videos.append(f)
    return videos


def process_video(
    video_path: Path,
    output_root: Path,
    config_path: Path | None,
    detect_only: bool,
) -> int:
    cfg = load_config(config_path)
    stem = video_path.stem
    out_dir = output_root / stem

    print(f"\n=== {video_path.name} ===")
    print("Detecting highlights...")
    segments = detect_segments(video_path, cfg)
    print(f"Found {len(segments)} segment(s)")

    json_path = out_dir / "segments.json"
    save_segments_json(segments, json_path, video_path)
    print(f"Wrote {json_path}")

    if not segments:
        print("No segments to export.")
        return 0

    for i, s in enumerate(segments, 1):
        print(
            f"  {i}: {s['start']:.1f}s - {s['end']:.1f}s "
            f"(peak {s['peak_time']:.1f}s, score {s['score']:.3f})"
        )

    if detect_only:
        return 0

    print("Exporting clips...")
    export_all_segments(video_path, segments, out_dir, cfg)
    print(f"Done → {out_dir}")
    return len(segments)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Automatically detect and export cricket highlight clips.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Single source video file",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Directory to scan for videos (default: parent folder)",
    )
    parser.add_argument(
        "--pattern",
        default="*.MP4",
        help="Glob pattern for batch mode (default: *.MP4)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root for highlights/ (default: ../highlights)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Only run detection and write segments.json",
    )
    args = parser.parse_args()

    if not args.input and not args.input_dir:
        parser.error("Provide --input or --input-dir")

    try:
        videos = collect_videos(args.input_dir, args.pattern, args.input)
    except (FileNotFoundError, NotADirectoryError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not videos:
        print(f"No videos matching '{args.pattern}' in {args.input_dir}")
        return 1

    output_root = args.output_dir or default_output_root()
    print(f"Output: {output_root.resolve()}")
    print(f"Processing {len(videos)} video(s)...")

    total_clips = 0
    for video in videos:
        total_clips += process_video(
            video,
            output_root,
            args.config,
            args.detect_only,
        )

    print(f"\nFinished. Exported {total_clips} clip(s) total.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
