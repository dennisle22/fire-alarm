#!/usr/bin/env python3
"""Validate an RF-DETR checkpoint, scored identically to the YOLO models.

  python val/val_rfdetr.py --model rfdetr_nano
  python val/val_rfdetr.py --model ../path/best_ema.pth --rf-resolution 512

RF-DETR has no ultralytics-style `.val()`, so both this and val_yolo.py compute
mAP with the same code in val/common.py. That is the only way the two families
produce comparable numbers.

Note: resolution must match what the checkpoint was trained at, and must be
divisible by patch_size x num_windows (32 for the Nano variant).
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
    ap.add_argument("--model", default="rfdetr_nano", help="registry name or .pth path")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--videos", type=Path, default=ROOT / "dataset/videos")
    ap.add_argument("--rf-variant", default=None, help="RFDETRNano|RFDETRSmall|RFDETRBase|RFDETRMedium")
    ap.add_argument("--rf-resolution", type=int, default=None)
    ap.add_argument("--metric", default="pycocotools", choices=["pycocotools","supervision"],
                    help="pycocotools caps detections at --max-dets; required for a fair RF-DETR score")
    ap.add_argument("--max-dets", type=int, default=300)
    ap.add_argument("--metric-conf", type=float, default=0.001)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-videos", action="store_true")
    ap.add_argument("--skip-testset", action="store_true")
    args = ap.parse_args(argv)
    args.data = args.data or default_data()
    if not args.skip_testset and not args.data.exists():
        raise SystemExit(f"no test data at {args.data}\n"
                         f"  run: bash scripts/fetch_assets.sh testset")

    spec = resolve(args.model)
    spec.backend = "rfdetr"
    if args.rf_variant:
        spec.rf_variant = args.rf_variant
    if args.rf_resolution:
        spec.rf_resolution = args.rf_resolution
    conf = args.conf if args.conf is not None else spec.conf

    print(f"model    {spec.name}  ({spec.weights})")
    print(f"backend  rfdetr  {spec.rf_variant} @ {spec.rf_resolution}   device {args.device}")
    detector = spec.build(device=args.device)
    print(f"classes  {detector.names}")

    report = {"model": spec.name, "weights": str(spec.weights), "backend": "rfdetr",
              "rf_variant": spec.rf_variant, "rf_resolution": spec.rf_resolution,
              "imgsz": spec.rf_resolution, "conf": conf}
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
