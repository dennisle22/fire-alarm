#!/usr/bin/env python3
"""Pre-label the extracted fire/smoke frames with a YOLO detector.

Writes, for every frame:
  labels/<clip>/<frame>.txt   YOLO format: <class> <cx> <cy> <w> <h>   (normalized)
  labels/predictions.csv      same boxes plus confidence and vote count, for triage
  labels/classes.txt          0=fire, 1=smoke  (class ids used in the .txt files)
  labels/data.yaml            dataset stub so the folder imports straight into
                              CVAT / Label Studio / Roboflow / Ultralytics training
  preview/<clip>/<frame>.jpg  annotated copies (--preview) for a fast visual pass

Class names differ between checkpoints (fire/flame/火, smoke/烟), so detections are
remapped onto a fixed schema: 0=fire, 1=smoke. Anything unmapped is dropped and
reported at the end.

--verify-with runs a second, higher-precision checkpoint and marks every primary
box it independently agrees with (same class, IoU > --verify-iou) as votes=2.
Boxes with votes=2 are the ones you can accept at a glance; votes=1 is the
review queue. The .txt labels are unaffected -- the vote lives in the CSV.

Usage:
  python prelabel_frames.py --weights models/yolo11x_leeyunjai.pt \
      --verify-with models/yolo11m_fireviewer_a100.pt --conf 0.15 --preview
  python prelabel_frames.py --weights ... --only factory1 phone4
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent   # repo root
CLASSES = ["fire", "smoke"]          # fixed output schema
CLASS_ID = {n: i for i, n in enumerate(CLASSES)}

# checkpoint class name -> our schema
ALIASES = {
    "fire": "fire", "flame": "fire", "flames": "fire", "feu": "fire", "火": "fire",
    "smoke": "smoke", "smoking": "smoke", "fumee": "smoke", "fumée": "smoke", "烟": "smoke",
}


def mapped_boxes(result) -> dict[str, torch.Tensor]:
    """Detections grouped by our class name -> xyxy tensor."""
    out: dict[str, list] = {}
    if result is None or not len(result.boxes):
        return {}
    for cls, xyxy in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist()):
        name = ALIASES.get(result.names[int(cls)].strip().lower())
        if name:
            out.setdefault(name, []).append(xyxy)
    return {k: torch.tensor(v) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--verify-with", type=Path, default=None,
                    help="second checkpoint used to vote on the primary model's boxes")
    ap.add_argument("--verify-iou", type=float, default=0.5)
    ap.add_argument("--frames", type=Path, default=ROOT / "frames")
    ap.add_argument("--out", type=Path, default=ROOT / "labels")
    ap.add_argument("--conf", type=float, default=0.15,
                    help="low on purpose: deleting a bad box is faster than drawing a missed one")
    ap.add_argument("--iou", type=float, default=0.60, help="NMS IoU")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--tta", action="store_true", help="test-time augmentation (slower, better recall)")
    ap.add_argument("--device", default="cpu", help="cpu | mps | 0   (mps crashes on macOS 14.5)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--preview", action="store_true", help="also write annotated JPEGs")
    ap.add_argument("--only", nargs="*", default=None, help="limit to these clip folders")
    args = ap.parse_args()

    clips = [d for d in sorted(args.frames.iterdir())
             if d.is_dir() and (args.only is None or d.name in args.only)]
    if not clips:
        print(f"no frame folders under {args.frames}")
        return 1

    model = YOLO(str(args.weights))
    print(f"model    {args.weights.name}  classes={model.names}")
    verifier = YOLO(str(args.verify_with)) if args.verify_with else None
    if verifier:
        print(f"verifier {args.verify_with.name}  classes={verifier.names}")

    unmapped: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    votes2 = 0
    rows: list[list] = []
    args.out.mkdir(parents=True, exist_ok=True)

    for clip in clips:
        frames = sorted(clip.glob("*.jpg"))
        lab_dir = args.out / clip.name
        lab_dir.mkdir(parents=True, exist_ok=True)
        prev_dir = args.out.parent / "preview" / clip.name
        if args.preview:
            prev_dir.mkdir(parents=True, exist_ok=True)

        n_box = n_agree = 0
        for i in range(0, len(frames), args.batch):
            batch = frames[i:i + args.batch]
            results = model.predict(batch, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                    augment=args.tta, device=args.device, verbose=False)
            vres = (verifier.predict(batch, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                     device=args.device, verbose=False)
                    if verifier else [None] * len(batch))

            for path, r, vr in zip(batch, results, vres):
                vboxes = mapped_boxes(vr)
                lines = []
                for cls, cf, xyxy, xywhn in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                                r.boxes.xyxy.tolist(), r.boxes.xywhn.tolist()):
                    raw = r.names[int(cls)].strip().lower()
                    name = ALIASES.get(raw)
                    if name is None:
                        unmapped[raw] += 1
                        continue

                    vote = 1
                    if name in vboxes:
                        iou = box_iou(torch.tensor([xyxy]), vboxes[name])
                        if float(iou.max()) > args.verify_iou:
                            vote = 2
                            n_agree += 1

                    cx, cy, w, h = xywhn
                    lines.append(f"{CLASS_ID[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    rows.append([clip.name, path.name, name, round(cf, 4), vote,
                                 round(cx, 6), round(cy, 6), round(w, 6), round(h, 6)])
                    counts[name] += 1
                    n_box += 1

                # empty file = reviewed-and-empty, which is a valid YOLO label
                (lab_dir / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                if args.preview:
                    r.save(filename=str(prev_dir / path.name))

        empty = sum(1 for f in lab_dir.glob("*.txt") if not f.stat().st_size)
        print(f"  {clip.name:<10} {len(frames):>4} frames  {n_box:>4} boxes  "
              f"{n_agree:>4} confirmed  {empty:>4} frames with no detection")
        votes2 += n_agree

    with (args.out / "predictions.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "frame", "class", "conf", "votes", "cx", "cy", "w", "h"])
        w.writerows(rows)
    (args.out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    (args.out / "data.yaml").write_text(
        f"path: {args.out.parent}\ntrain: frames\nval: frames\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")

    total = sum(counts.values())
    print(f"\n{total} boxes total: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if verifier and total:
        print(f"{votes2} ({votes2/total:.0%}) confirmed by {args.verify_with.name} -> votes=2")
    if unmapped:
        print(f"dropped unmapped classes: {dict(unmapped)}")
    print(f"labels -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
