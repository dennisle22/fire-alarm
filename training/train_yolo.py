#!/usr/bin/env python3
"""Train a YOLO detector on the fire/smoke dataset.

  python training/train_yolo.py --model yolo11s --epochs 100
  python training/train_yolo.py --model yolo11m --data ../dataset/v1_dfire/data.yaml
  python training/train_yolo.py --model yolo11s --fraction 0.1 --epochs 5   # pipeline check

Defaults are tuned for this data rather than copied from the YOLO docs:
  * close_mosaic=10  - mosaic mangles smoke shapes; finish on clean images
  * degrees=0        - the cameras are fixed, rotation is not a real variation
  * hsv_v=0.5        - brightness varies hugely between the factory and phone clips
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def require_data(path: Path) -> Path:
    """Training data is not shipped with the repo - fail with the fix, not a traceback."""
    if path.exists():
        return path
    raise SystemExit(
        f"no training data at {path}\n"
        f"  The repo ships no train/val images: D-Fire's third-party images keep\n"
        f"  their own licence terms. Download the sources in dataset/REGISTRY.md,\n"
        f"  then build the splits:\n"
        f"    python scripts/build_dataset.py --dfire /path/to/D-Fire\n"
        f"    python scripts/build_bigger_dataset.py        # optional v2\n"
        f"  Or point at your own copy:  --data /path/to/data.yaml")



def pick_device(requested: str) -> str | int:
    import torch
    if requested != "auto":
        return int(requested) if requested.isdigit() else requested
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11s", help="yolo11n|s|m|l|x, or a .pt to resume from")
    ap.add_argument("--data", type=Path, default=ROOT / "dataset/current/data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="8 for 16GB unified memory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--fraction", type=float, default=1.0, help="<1 for a quick trial run")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None)
    ap.add_argument("--project", type=Path, default=ROOT / "training/runs")
    args = ap.parse_args(argv)
    args.data = require_data(args.data)

    from ultralytics import YOLO

    device = pick_device(args.device)
    name = args.name or f"{Path(args.model).stem}_{int(time.time())}"
    weights = args.model if args.model.endswith(".pt") else f"{args.model}.pt"
    print(f"model {weights} | data {args.data} | device {device} | "
          f"{args.epochs} epochs @ {args.imgsz}")
    if device == "cpu":
        print("WARNING: CPU training on 20k images is impractical (days per run).")

    model = YOLO(weights)
    t0 = time.time()
    model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, patience=args.patience, fraction=args.fraction,
        device=device, project=str(args.project), name=name, exist_ok=True,
        optimizer="auto", cos_lr=True, close_mosaic=10,
        hsv_v=0.5, degrees=0.0, fliplr=0.5, mosaic=1.0, plots=True,
    )
    best = args.project / name / "weights" / "best.pt"
    print(f"\ntrained in {(time.time()-t0)/3600:.2f} h")
    print(f"best weights: {best}")
    print(f"validate with:  python val/val_yolo.py --model {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
