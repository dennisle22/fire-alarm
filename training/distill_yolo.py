#!/usr/bin/env python3
"""Distil a large YOLO teacher into a small YOLO student.

  python training/distill_yolo.py --teacher yolo11x_teacher --student yolo11s
  python training/distill_yolo.py --teacher ../models/00_teacher_yolo11x/best.pt \
      --student yolo11s --dis 0.1 --epochs 100

How it works: ultralytics takes `distill_model=<teacher.pt>` and adds a
score-weighted L2 loss (`dis`) between teacher and student NECK features. The
teacher's confidence weights the loss, so the student is pulled hardest where
the teacher is sure. The teacher stays frozen.

Measured here: yolo11s 0.3089 -> 0.3965 test mAP50 distilled from a 0.6910
teacher. The student stays 9.4M params.

The one check that matters first: `--probe-teacher` validates the teacher on
your data before spending the GPU hours. Distillation cannot transfer knowledge
the teacher does not have, and a teacher below the student baseline is a waste
of a run.
"""
from __future__ import annotations

import argparse
import json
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

sys.path.insert(0, str(ROOT))


def pick_device(requested: str):
    import torch
    if requested != "auto":
        return int(requested) if requested.isdigit() else requested
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_weights(name: str) -> Path:
    """Accept a registry name or a path."""
    from firealarm.registry import resolve
    return resolve(name).weights


def probe_teacher(teacher: Path, data: Path, imgsz: int, device) -> dict:
    """Validate the teacher on OUR data. Sets the ceiling for the student.

    This goes through firealarm's detector wrapper, not ultralytics .val(), on
    purpose: checkpoints disagree about class order (the yolo11x teacher is
    0=Fire,1=Smoke while the datasets are 0=smoke,1=fire). Scored without
    remapping, a perfectly good teacher reports ~0.001 mAP and this check would
    tell you to abandon a run that was fine.
    """
    from firealarm.backends import load_detector
    from val.common import eval_testset

    print(f"\n--- teacher zero-shot on {data} (val split) ---")
    det = load_detector(teacher, "auto", imgsz=imgsz, device=str(device))
    m = eval_testset(det, data, metric_conf=0.001, op_conf=0.40, split="val")
    out = {"teacher_mAP50": m.get("mAP50", 0.0),
           "teacher_mAP50_95": m.get("mAP50_95", 0.0)}
    print(f"  teacher mAP50 {out['teacher_mAP50']:.4f}  "
          f"mAP50-95 {out['teacher_mAP50_95']:.4f}")
    print("  (a teacher below the student baseline will not help - stop here if so)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default="yolo11x_teacher", help="registry name or .pt")
    ap.add_argument("--student", default="yolo11s", help="yolo11n|s|m, or a .pt")
    ap.add_argument("--data", type=Path, default=ROOT / "dataset/current/data.yaml")
    ap.add_argument("--dis", type=float, default=0.1, help="distillation loss weight")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16,
                    help="lower than a plain run: teacher + student both sit in memory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None)
    ap.add_argument("--project", type=Path, default=ROOT / "training/runs")
    ap.add_argument("--probe-teacher", action="store_true",
                    help="validate the teacher and exit")
    args = ap.parse_args(argv)
    args.data = require_data(args.data)

    from ultralytics import YOLO

    device = pick_device(args.device)
    teacher = resolve_weights(args.teacher)
    student = args.student if args.student.endswith(".pt") else f"{args.student}.pt"
    name = args.name or f"distill_{Path(student).stem}_{int(time.time())}"

    print(f"teacher  {teacher}")
    print(f"student  {student}")
    print(f"data     {args.data}   device {device}   dis={args.dis}")

    info = probe_teacher(teacher, args.data, args.imgsz, device)
    if args.probe_teacher:
        return 0

    t0 = time.time()
    YOLO(student).train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, patience=args.patience, device=device,
        project=str(args.project), name=name, exist_ok=True,
        distill_model=str(teacher), dis=args.dis,
        optimizer="auto", cos_lr=True, close_mosaic=10,
        hsv_v=0.5, degrees=0.0, fliplr=0.5, mosaic=1.0, plots=True,
    )
    run = args.project / name
    (run / "teacher_val.json").write_text(json.dumps(info, indent=2))
    print(f"\ndistilled in {(time.time()-t0)/3600:.2f} h")
    print(f"best weights: {run/'weights'/'best.pt'}")
    print(f"validate with:  python val/val_yolo.py --model {run/'weights'/'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
