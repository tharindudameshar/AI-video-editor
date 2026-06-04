# Cricket highlight auto-clipper

Automatically finds loud, high-motion moments in long cricket videos and exports horizontal MP4 highlight clips.

## Prerequisites

- macOS (or Linux) with Python 3.10+
- [FFmpeg](https://ffmpeg.org/): `brew install ffmpeg`

## Setup

```bash
cd cricket-highlights
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Single file (start with the smallest DJI):**

```bash
.venv/bin/python run.py --input "../DJI_20260321184829_0006_D.MP4"
```

**Batch DJI files:**

```bash
.venv/bin/python run.py --input-dir ".." --pattern "DJI_*.MP4"
```

Batch mode skips `MVI_*` files (short ground-camera clips). Process DJI match footage only.

**Detection only (no export):**

```bash
.venv/bin/python run.py --input "../DJI_20260321184829_0006_D.MP4" --detect-only
```

Outputs go to `../highlights/{video_name}/`:

- `segments.json` — detected time ranges
- `{video_name}_highlight_01.mp4`, etc.

## Tuning (`config.yaml`)

| Symptom | Adjustment |
|---------|------------|
| Too many boring clips | Raise `prominence`, increase `min_distance_sec`, lower `max_clips` |
| Want ~20 clips per ~20 min file | Defaults: `min_distance_sec: 45`, `prominence: 0.08`, `max_clips: 20` |
| Misses big moments | Lower `prominence`, increase `post_roll_sec` |
| Drone, weak audio | Lower `audio_weight` (e.g. `0.2`), raise `motion_weight` |
| Ground camera, good crowd noise | Balanced weights (`0.45` / `0.55`) |

## How it works

1. Extract mono 16 kHz audio → RMS energy over time
2. Sample video at 1 fps (480 px wide) → frame-difference motion score
3. Fuse, smooth, and peak-detect combined signal
4. Build clip windows (default 4 s before peak, 12 s after)
5. Export with FFmpeg stream copy when possible, else fast H.264 re-encode

## Limitations

Does not detect wickets or boundaries specifically — it finds **loud + active** moments. Large DJI files (9 GB+) may take 30–90+ minutes per file on a laptop.
