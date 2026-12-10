#!/usr/bin/env python3
"""Classify every test-set error into a named failure mode and save the evidence.

Runs a model over the test images, matches predictions to ground truth at
IoU 0.5, and sorts each disagreement into one of:

  missed_entirely      GT box present, model produced nothing at all
  missed_this_object   model fired elsewhere in the frame but not on this box
  poor_localisation    right class, overlapping box, but IoU below threshold
  wrong_class          box in the right place, smoke called fire or vice versa
  false_positive       detection where the frame has no annotation at all
  spurious_extra       extra detection in a frame that also has correct ones

Writes annotated JPEGs per category (green = ground truth, orange/blue =
prediction) plus a summary.json.
"""
from __future__ import annotations

import argparse, json, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from firealarm.backends import CLASSES                    # noqa: E402
from firealarm.registry import resolve                    # noqa: E402

GT_COLOR = (90, 200, 90)
PRED = {"fire": (40, 120, 255), "smoke": (230, 170, 60)}


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(p: Path, w: int, h: int):
    out = []
    if p.exists() and p.stat().st_size:
        for line in p.read_text().split("\n"):
            f = line.split()
            if len(f) >= 5:
                c, cx, cy, bw, bh = int(f[0]), *map(float, f[1:5])
                out.append((c, [(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h]))
    return out


def draw(img, gts, preds, note):
    for c, b in gts:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GT_COLOR, 3)
        cv2.putText(img, f"GT {CLASSES[c]}", (int(b[0]), max(18, int(b[1])-7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, GT_COLOR, 2, cv2.LINE_AA)
    for c, b, s in preds:
        col = PRED[CLASSES[c]]
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 3)
        cv2.putText(img, f"{CLASSES[c]} {s:.2f}", (int(b[0]), int(b[3])+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
    bar = np.full((34, img.shape[1], 3), 25, np.uint8)
    cv2.putText(bar, note, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rfdetr_nano")
    ap.add_argument("--data", type=Path, default=ROOT / "dataset/testset/data.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/failure_cases")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    spec = resolve(args.model)
    conf = args.conf if args.conf is not None else spec.conf
    det = spec.build(device="cpu" if spec.backend == "rfdetr" else "mps")

    cfg = yaml.safe_load(args.data.read_text())
    img_dir = Path(cfg["path"])
    if not img_dir.is_absolute():
        img_dir = ROOT / img_dir
    img_dir = img_dir / cfg.get("test", "images")
    lbl_dir = Path(str(img_dir).replace("/images", "/labels"))

    if args.out.exists():
        shutil.rmtree(args.out)
    cats = ["missed_entirely", "missed_this_object", "poor_localisation",
            "wrong_class", "false_positive", "spurious_extra"]
    for c in cats:
        (args.out / c).mkdir(parents=True)

    counts, per_clip, records = Counter(), defaultdict(Counter), []
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() == ".jpg")
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(lbl_dir / f"{p.stem}.txt", w, h)
        d = det.detect(p, conf)
        preds = [(int(c), b, float(s)) for c, b, s in zip(d.class_id, d.xyxy, d.confidence)]
        clip = p.stem.split("_t")[0]

        used = set()
        issues = []
        for gi, (gc, gb) in enumerate(gts):
            best, bi = 0.0, -1
            for pi, (pc, pb, _) in enumerate(preds):
                v = iou(gb, pb)
                if v > best:
                    best, bi = v, pi
            if bi >= 0 and best >= args.iou and preds[bi][0] == gc:
                used.add(bi); continue
            if not preds:
                issues.append(("missed_entirely", f"GT {CLASSES[gc]} - model produced nothing"))
            elif bi >= 0 and best >= args.iou and preds[bi][0] != gc:
                used.add(bi)
                issues.append(("wrong_class",
                               f"GT {CLASSES[gc]} -> predicted {CLASSES[preds[bi][0]]} (IoU {best:.2f})"))
            elif bi >= 0 and 0.1 <= best < args.iou and preds[bi][0] == gc:
                used.add(bi)
                issues.append(("poor_localisation",
                               f"GT {CLASSES[gc]} found but IoU {best:.2f} < {args.iou}"))
            else:
                issues.append(("missed_this_object",
                               f"GT {CLASSES[gc]} missed (best IoU {best:.2f}, {len(preds)} other dets)"))
        extra = [i for i in range(len(preds)) if i not in used]
        if extra and not gts:
            issues.append(("false_positive",
                           f"no annotation in frame; {len(extra)} detection(s), "
                           f"max {max(preds[i][2] for i in extra):.2f}"))
        elif extra:
            issues.append(("spurious_extra", f"{len(extra)} detection(s) beyond the {len(gts)} GT box(es)"))

        for cat, note in issues:
            counts[cat] += 1
            per_clip[clip][cat] += 1
            vis = draw(img.copy(), gts, preds, f"{p.stem}  |  {cat}  |  {note}")
            cv2.imwrite(str(args.out / cat / f"{p.stem}.jpg"), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            records.append({"image": p.name, "clip": clip, "category": cat, "note": note})

    (args.out / "summary.json").write_text(json.dumps(
        {"model": spec.name, "conf": conf, "iou": args.iou,
         "images": len(images), "counts": dict(counts),
         "per_clip": {k: dict(v) for k, v in per_clip.items()},
         "records": records}, indent=2))
    print(f"\n{spec.name} @ conf {conf}, IoU {args.iou} — {len(images)} images")
    for c in cats:
        print(f"  {c:<20} {counts[c]:>4}")
    print(f"\nper clip:")
    for clip in sorted(per_clip):
        print(f"  {clip:<14} " + "  ".join(f"{k}={v}" for k, v in sorted(per_clip[clip].items())))


if __name__ == "__main__":
    main()
