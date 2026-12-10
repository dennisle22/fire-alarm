#!/usr/bin/env python3
"""Train RF-DETR on the fire/smoke dataset.

RF-DETR needs COCO-format data, not YOLO txt, so this converts first (cached).

  python training/train_rfdetr.py --variant RFDETRNano --resolution 512 --epochs 100
  python training/train_rfdetr.py --coco-only        # just build the COCO copy

Two constraints that will bite otherwise:
  * resolution must be divisible by patch_size x num_windows (32 for Nano);
    560 and 728 are rejected, 512 and 640 are fine.
  * DETR-family models converge far more slowly than YOLO. A checkpoint at
    epoch 16 looked completely broken here (max confidence 0.02) and was simply
    undertrained - do not judge one before it has had its epochs.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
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

NAMES = ["smoke", "fire"]          # must match dataset/REGISTRY.md


def pick_device(requested: str) -> str:
    """Same contract as train_yolo.py --device. RF-DETR and Lightning both
    auto-select MPS on a Mac, and MPS aborts the process outright on some
    macOS/torch combinations (missing MPSNDArray selector), so an explicit
    override has to be available."""
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def yolo_to_coco(src: Path, out: Path, splits=("train", "val", "test")) -> Path:
    """YOLO (class cx cy w h, normalised) -> COCO json. Category ids are 1-based."""
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    for split in splits:
        img_dir = src / split / "images"
        lbl_dir = src / split / "labels"
        if not img_dir.is_dir():
            continue
        dst = out / ("valid" if split == "val" else split)
        dst.mkdir(parents=True, exist_ok=True)
        images, anns, aid = [], [], 1
        for iid, p in enumerate(sorted(img_dir.glob("*.jpg")), start=1):
            w, h = Image.open(p).size
            images.append({"id": iid, "file_name": p.name, "width": w, "height": h})
            if not (dst / p.name).exists():
                try:
                    (dst / p.name).hardlink_to(p)
                except OSError:
                    shutil.copy2(p, dst / p.name)
            txt = lbl_dir / f"{p.stem}.txt"
            if not txt.exists():
                continue
            for line in txt.read_text().split("\n"):
                f = line.split()
                if len(f) < 5:
                    continue
                c, cx, cy, bw, bh = int(f[0]), *map(float, f[1:5])
                x, y = (cx - bw / 2) * w, (cy - bh / 2) * h
                anns.append({"id": aid, "image_id": iid, "category_id": c + 1,
                             "bbox": [x, y, bw * w, bh * h], "area": bw * w * bh * h,
                             "iscrowd": 0})
                aid += 1
        (dst / "_annotations.coco.json").write_text(json.dumps({
            "images": images, "annotations": anns,
            "categories": [{"id": i + 1, "name": n, "supercategory": "none"}
                           for i, n in enumerate(NAMES)]}))
        print(f"  {split}: {len(images)} images, {len(anns)} boxes -> {dst}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "dataset/current",
                    help="YOLO-format dataset root (expects train/ val/ test/)")
    ap.add_argument("--coco-dir", type=Path, default=ROOT / "dataset/_coco_cache")
    ap.add_argument("--variant", default="RFDETRNano",
                    help="RFDETRNano|RFDETRSmall|RFDETRBase|RFDETRMedium")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--output", type=Path, default=ROOT / "training/runs/rfdetr")
    ap.add_argument("--coco-only", action="store_true")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    args = ap.parse_args(argv)
    args.data = require_data(args.data)

    data = args.data.resolve()
    print(f"converting {data} -> {args.coco_dir}")
    yolo_to_coco(data, args.coco_dir)
    if args.coco_only:
        return 0

    import torch

    # RF-DETR cannot train on Apple MPS: it hits an unimplemented bicubic op,
    # and even where MPS does run, rfdetr returns silently wrong confidences
    # there (0.07 vs 0.84 on CPU for the same frame). Force CPU on Macs; real
    # training belongs on CUDA.
    if torch.backends.mps.is_available():
        print("note: RF-DETR cannot train on MPS - forcing CPU (slow; use a CUDA box "
              "for real runs)")
        torch.backends.mps.is_available = lambda: False
        torch.backends.mps.is_built = lambda: False

    import rfdetr
    try:                       # training needs the [train] extra, inference does not
        import pytorch_lightning  # noqa: F401
    except ImportError:
        raise SystemExit('RF-DETR training needs extra dependencies:\n'
                         '  pip install "rfdetr[train,loggers]"\n'
                         '(plain rfdetr is enough for inference and validation)')
    Cls = getattr(rfdetr, args.variant)
    if args.resolution % 32:
        raise SystemExit(f"resolution {args.resolution} is not divisible by 32")

    device = pick_device(args.device)
    print(f"\ntraining {args.variant} @ {args.resolution} for {args.epochs} epochs "
          f"on {device}")
    model = Cls(resolution=args.resolution, device=device)
    model.train(dataset_dir=str(args.coco_dir), epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr, device=device,
                accelerator="cpu" if device == "cpu" else "auto",
                output_dir=str(args.output), class_names=NAMES)
    print(f"\ncheckpoints -> {args.output}")
    print(f"validate with:  python val/val_rfdetr.py "
          f"--model {args.output}/checkpoint_best_ema.pth --rf-resolution {args.resolution}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
