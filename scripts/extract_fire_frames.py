#!/usr/bin/env python3
"""Extract frames from the fire/smoke window of each a1_fire clip.

Factory (CCTV) clips are sampled at 5 fps, phone clips at 2 fps. Every frame is
named with its timestamp in the source video, so a frame maps straight back to
the timeline:

    frames/factory1/factory1_t002.000.jpg   ->  t = 2.000 s in factory1.mp4

A manifest.csv next to the frames lists video, timestamp and phase
(smoke_only / fire) for each extracted frame.

Usage:
    python3 extract_fire_frames.py                 # extract everything
    python3 extract_fire_frames.py --dry-run       # just print the plan
    python3 extract_fire_frames.py --only phone2   # one clip
    python3 extract_fire_frames.py --out /tmp/f    # different output root
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "a1_fire"
OUT_DIR = Path(__file__).resolve().parent / "frames"

FACTORY_FPS = 5.0
PHONE_FPS = 2.0


@dataclass
class Clip:
    name: str              # file stem
    fps: float             # sampling rate
    smoke_start: float     # first visible smoke
    fire_start: float | None   # first visible flame (None = no open flame)
    end: float             # last second of the fire/smoke event
    ends_with_clip: bool   # True = still burning when the video cuts


# Windows below come from a frame-by-frame review of each clip.
CLIPS = [
    Clip("factory1", FACTORY_FPS, smoke_start=2.00, fire_start=3.00, end=8.04, ends_with_clip=True),
    Clip("factory2", FACTORY_FPS, smoke_start=0.00, fire_start=4.25, end=8.04, ends_with_clip=True),
    Clip("factory3", FACTORY_FPS, smoke_start=11.50, fire_start=11.50, end=15.04, ends_with_clip=True),
    Clip("phone1", PHONE_FPS, smoke_start=0.00, fire_start=0.00, end=52.31, ends_with_clip=True),
    Clip("phone2", PHONE_FPS, smoke_start=0.00, fire_start=0.00, end=92.68, ends_with_clip=True),
    Clip("phone3", PHONE_FPS, smoke_start=0.00, fire_start=0.00, end=109.62, ends_with_clip=True),
    # phone4 is the smoulder/aftermath clip: smoke only, and it does die out
    # before the video ends (last visible smoke ~27.0 s of 28.64 s).
    Clip("phone4", PHONE_FPS, smoke_start=0.00, fire_start=None, end=27.00, ends_with_clip=False),
]


def phase_of(clip: Clip, t: float) -> str:
    if clip.fire_start is not None and t >= clip.fire_start - 1e-6:
        return "fire"
    return "smoke_only"


def extract(clip: Clip, src: Path, out_root: Path, dry_run: bool) -> list[tuple[str, float, str, Path]]:
    duration = clip.end - clip.smoke_start
    n_frames = int(duration * clip.fps)  # ffmpeg drops the trailing partial step
    out_dir = out_root / clip.name
    rows: list[tuple[str, float, str, Path]] = []

    print(f"{clip.name}: {clip.smoke_start:.2f}s -> {clip.end:.2f}s "
          f"@ {clip.fps:g} fps  (~{n_frames} frames)")
    if dry_run:
        return rows

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # -ss before -i seeks fast; ffmpeg still decodes to the exact frame.
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{clip.smoke_start:.3f}",
        "-i", str(src),
        "-t", f"{duration:.3f}",
        "-vf", f"fps={clip.fps}",
        "-q:v", "2",
        str(out_dir / "_%05d.jpg"),
    ]
    subprocess.run(cmd, check=True)

    # Rename index -> timestamp. fps= emits frames at a fixed cadence starting
    # at the seek point, so frame i sits at smoke_start + i / fps.
    for i, tmp in enumerate(sorted(out_dir.glob("_*.jpg"))):
        t = clip.smoke_start + i / clip.fps
        final = out_dir / f"{clip.name}_t{t:07.3f}.jpg"
        tmp.rename(final)
        rows.append((clip.name, round(t, 3), phase_of(clip, t), final))

    print(f"  wrote {len(rows)} frames to {out_dir}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output root (default: ./frames)")
    ap.add_argument("--src", type=Path, default=SRC_DIR, help="source clip directory (default: ./a1_fire)")
    ap.add_argument("--only", action="append", default=None, help="limit to these clip names (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without extracting")
    args = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 1

    clips = [c for c in CLIPS if args.only is None or c.name in args.only]
    if not clips:
        print(f"no clips match {args.only}", file=sys.stderr)
        return 1

    all_rows = []
    for clip in clips:
        src = args.src / f"{clip.name}.mp4"
        if not src.exists():
            print(f"missing {src}, skipping", file=sys.stderr)
            continue
        all_rows.extend(extract(clip, src, args.out, args.dry_run))

    if all_rows:
        manifest = args.out / "manifest.csv"
        write_header = not manifest.exists() or args.only is None
        mode = "w" if write_header else "a"
        with manifest.open(mode, newline="") as fh:
            w = csv.writer(fh)
            if write_header:
                w.writerow(["video", "timestamp_s", "phase", "frame_path"])
            for video, t, phase, path in all_rows:
                w.writerow([video, f"{t:.3f}", phase, path.relative_to(args.out)])
        print(f"\n{len(all_rows)} frames total; manifest at {manifest}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
