#!/usr/bin/env python3
"""Validate a YOLO checkpoint: test-set mAP, plus behaviour on the raw clips.

  python val/val_yolo.py --model yolo11s_distilled
  python val/val_yolo.py --model <path/best.pt> --data ../fire_dataset/data.yaml
  python val/val_yolo.py --model yolo11s_baseline --skip-videos

Two sections, because they answer different questions:
  TEST SET - mAP against labelled frames, comparable between models.
  VIDEOS   - detection latency, in-window recall, and false alarms on the
             negative clips. This is what decides whether it can be deployed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from firealarm.registry import resolve                      # noqa: E402
from val.common import eval_testset, eval_videos, write_report   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def default_data() -> Path:
    """Full dataset if it is present, otherwise the downloaded test-only set."""
    full = ROOT / "dataset/current/data.yaml"
    return full if full.exists() else ROOT / "dataset/testset/data.yaml"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11s_distilled", help="registry name or .pt path")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--videos", type=Path, default=ROOT / "dataset/videos")
    ap.add_argument("--imgsz", type=int, default=None, help="override the registry value")
    ap.add_argument("--metric", default="pycocotools", choices=["pycocotools","supervision"],
                    help="pycocotools caps detections at --max-dets; required for a fair RF-DETR score")
    ap.add_argument("--max-dets", type=int, default=300)
    ap.add_argument("--metric-conf", type=float, default=0.001,
                    help="keep low: mAP integrates the whole PR curve")
    ap.add_argument("--conf", type=float, default=None, help="operating threshold for videos")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None, help="write metrics.json here")
    ap.add_argument("--skip-videos", action="store_true")
    ap.add_argument("--skip-testset", action="store_true")
    args = ap.parse_args(argv)
    args.data = args.data or default_data()
    if not args.skip_testset and not args.data.exists():
        raise SystemExit(f"no test data at {args.data}\n"
                         f"  run: bash scripts/fetch_assets.sh testset")

    spec = resolve(args.model)
    if spec.backend == "rfdetr":
        raise SystemExit(f"{spec.name} is an RF-DETR checkpoint - use val/val_rfdetr.py")
    if args.imgsz:
        spec.imgsz = args.imgsz
    conf = args.conf if args.conf is not None else spec.conf

    print(f"model    {spec.name}  ({spec.weights})")
    print(f"backend  yolo   imgsz {spec.imgsz}   device {args.device}")
    detector = spec.build(device=args.device)

    report = {"model": spec.name, "weights": str(spec.weights),
              "backend": "yolo", "imgsz": spec.imgsz, "conf": conf}
    if not args.skip_testset:
        report["testset"] = eval_testset(detector, args.data, args.metric_conf, op_conf=conf,
                                     metric=args.metric, max_dets=args.max_dets)
    if not args.skip_videos:
        report["videos"] = eval_videos(detector, args.videos, conf, args.fps)

    out = args.out or (ROOT / "val/results" / f"{spec.name}.json")
    write_report(report, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
