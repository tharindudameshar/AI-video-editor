"""Detect highlight segments from long cricket videos using audio + motion signals."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    import yaml

    path = config_path or Path(__file__).parent / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def get_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def extract_audio(video_path: Path, sample_rate: int, out_wav: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(out_wav),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def audio_energy_signal(
    wav_path: Path, sample_rate: int, hop_sec: float = 0.5
) -> tuple[np.ndarray, float]:
    """Return per-hop RMS energy and hop duration in seconds."""
    rate, data = wavfile.read(wav_path)
    if rate != sample_rate:
        raise ValueError(f"Expected sample rate {sample_rate}, got {rate}")

    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max

    if data.ndim > 1:
        data = data.mean(axis=1)

    hop_samples = max(1, int(hop_sec * sample_rate))
    n_hops = max(1, len(data) // hop_samples)
    energies = np.zeros(n_hops, dtype=np.float64)
    for i in range(n_hops):
        chunk = data[i * hop_samples : (i + 1) * hop_samples]
        energies[i] = np.sqrt(np.mean(chunk**2) + 1e-12)

    return energies, hop_sec


def _scaled_frame_size(video_path: Path, motion_fps: int, scale_width: int) -> tuple[int, int]:
    probe = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(video_path),
            "-vf",
            f"fps={motion_fps},scale={scale_width}:-1",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    w_scaled, h_scaled = scale_width, int(scale_width * 9 / 16)
    for line in probe.stderr.splitlines():
        if "Video:" in line and "x" in line:
            for part in line.split(","):
                part = part.strip()
                if "x" in part and part[0].isdigit():
                    dims = part.split()[0]
                    if "x" in dims:
                        w_scaled, h_scaled = map(int, dims.split("x"))
                        return w_scaled, h_scaled
    return w_scaled, h_scaled


def motion_signal(
    video_path: Path,
    motion_fps: int,
    scale_width: int,
) -> tuple[np.ndarray, float]:
    """Sample video at low fps; return frame-diff magnitude per sample."""
    w_scaled, h_scaled = _scaled_frame_size(video_path, motion_fps, scale_width)
    cmd = [
        "ffmpeg",
        "-i",
        str(video_path),
        "-vf",
        f"fps={motion_fps},scale={scale_width}:-1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None

    frame_bytes = w_scaled * h_scaled * 3
    diffs: list[float] = []
    prev_gray: np.ndarray | None = None

    while True:
        chunk = proc.stdout.read(frame_bytes)
        if len(chunk) < frame_bytes:
            break
        frame = np.frombuffer(chunk, dtype=np.uint8).reshape((h_scaled, w_scaled, 3))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            diffs.append(float(np.mean(diff)))
        prev_gray = gray

    proc.wait()
    return np.array(diffs, dtype=np.float64), 1.0 / motion_fps


def normalize_signal(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def resample_to_times(
    values: np.ndarray,
    interval_sec: float,
    duration_sec: float,
    target_step: float = 0.5,
) -> np.ndarray:
    n_target = max(1, int(duration_sec / target_step))
    times_src = np.arange(len(values)) * interval_sec + interval_sec / 2
    times_tgt = np.linspace(0, duration_sec, n_target, endpoint=False)
    if len(values) == 0:
        return np.zeros(n_target)
    return np.interp(times_tgt, times_src, values)


def smooth_signal(arr: np.ndarray, window_sec: float, step_sec: float = 0.5) -> np.ndarray:
    window_samples = max(1, int(window_sec / step_sec))
    return uniform_filter1d(arr.astype(np.float64), size=window_samples, mode="nearest")


def find_highlight_peaks(
    combined: np.ndarray,
    step_sec: float,
    min_distance_sec: float,
    prominence: float,
    max_clips: int,
) -> list[tuple[int, float]]:
    distance_samples = max(1, int(min_distance_sec / step_sec))
    peaks, props = signal.find_peaks(
        combined,
        distance=distance_samples,
        prominence=prominence,
    )
    if len(peaks) == 0:
        return []

    prominences = props["prominences"]
    order = np.argsort(prominences)[::-1]
    selected: list[tuple[int, float]] = []
    used: set[int] = set()
    for idx in order:
        p = int(peaks[idx])
        if any(abs(p - u) < distance_samples for u in used):
            continue
        selected.append((p, float(combined[p])))
        used.add(p)
        if len(selected) >= max_clips:
            break

    selected.sort(key=lambda x: x[0])
    return selected


def peaks_to_segments(
    peaks: list[tuple[int, float]],
    step_sec: float,
    duration_sec: float,
    pre_roll: float,
    post_roll: float,
    min_clip: float,
    max_clip: float,
) -> list[dict[str, float]]:
    raw: list[dict[str, float]] = []
    for peak_idx, score in peaks:
        peak_time = peak_idx * step_sec
        start = max(0.0, peak_time - pre_roll)
        end = min(duration_sec, peak_time + post_roll)
        if end - start < min_clip:
            end = min(duration_sec, start + min_clip)
        if end - start > max_clip:
            end = start + max_clip
        raw.append({"start": start, "end": end, "peak_time": peak_time, "score": score})

    if not raw:
        return []

    raw.sort(key=lambda s: s["start"])
    merged: list[dict[str, float]] = [raw[0]]
    for seg in raw[1:]:
        prev = merged[-1]
        if seg["start"] <= prev["end"]:
            prev["end"] = max(prev["end"], seg["end"])
            if seg["score"] > prev["score"]:
                prev["score"] = seg["score"]
                prev["peak_time"] = seg["peak_time"]
            if prev["end"] - prev["start"] > max_clip:
                prev["end"] = prev["start"] + max_clip
        else:
            merged.append(seg)

    return [
        {
            "start": round(s["start"], 3),
            "end": round(s["end"], 3),
            "duration": round(s["end"] - s["start"], 3),
            "peak_time": round(s["peak_time"], 3),
            "score": round(s["score"], 4),
        }
        for s in merged
        if s["end"] - s["start"] >= min_clip
    ]


def detect_segments(
    video_path: Path,
    config: dict[str, Any] | None = None,
) -> list[dict[str, float]]:
    cfg = config or load_config()
    video_path = Path(video_path).resolve()
    duration = get_video_duration(video_path)
    step_sec = 0.5

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        extract_audio(video_path, cfg["audio_sample_rate"], wav_path)
        audio_e, audio_hop = audio_energy_signal(wav_path, cfg["audio_sample_rate"], hop_sec=step_sec)

    motion_e, motion_interval = motion_signal(
        video_path,
        cfg["motion_fps"],
        cfg["motion_scale_width"],
    )

    audio_grid = resample_to_times(audio_e, audio_hop, duration, step_sec)
    motion_grid = resample_to_times(motion_e, motion_interval, duration, step_sec)

    n = max(len(audio_grid), len(motion_grid))
    if len(audio_grid) < n:
        audio_grid = np.pad(audio_grid, (0, n - len(audio_grid)))
    if len(motion_grid) < n:
        motion_grid = np.pad(motion_grid, (0, n - len(motion_grid)))

    audio_n = normalize_signal(smooth_signal(audio_grid, cfg["smooth_window_sec"], step_sec))
    motion_n = normalize_signal(smooth_signal(motion_grid, cfg["smooth_window_sec"], step_sec))

    aw = cfg["audio_weight"]
    mw = cfg["motion_weight"]
    total_w = aw + mw
    combined = (aw / total_w) * audio_n + (mw / total_w) * motion_n

    peaks = find_highlight_peaks(
        combined,
        step_sec,
        cfg["min_distance_sec"],
        cfg["prominence"],
        cfg["max_clips"],
    )

    return peaks_to_segments(
        peaks,
        step_sec,
        duration,
        cfg["pre_roll_sec"],
        cfg["post_roll_sec"],
        cfg["min_clip_sec"],
        cfg["max_clip_sec"],
    )


def save_segments_json(segments: list[dict], out_path: Path, video_path: Path) -> None:
    payload = {
        "source": str(video_path),
        "segment_count": len(segments),
        "segments": segments,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Detect highlight segments")
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    segs = detect_segments(args.video, cfg)
    print(f"Found {len(segs)} segments")
    for i, s in enumerate(segs, 1):
        print(f"  {i}: {s['start']:.1f}s - {s['end']:.1f}s (peak {s['peak_time']:.1f}s)")

    if args.json_out:
        save_segments_json(segs, args.json_out, args.video)
