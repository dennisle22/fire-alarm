#!/usr/bin/env python3
"""Assemble the training corpus: D-Fire for train/val, our clips for test.

  train/ val/   80/20 split of D-Fire (its train+test folders pooled), minus the
                negatives donated to the test set
  test/         our re-labelled frames + ~100 D-Fire negatives (hard negatives,
                so the test set can measure false positives on clean scenes)

Our frames are labelled 0=fire, 1=smoke; D-Fire uses 0=smoke, 1=fire. This
script rewrites ours to D-Fire's convention so one data.yaml covers everything.

Images are hard-linked, not copied: no duplication of D-Fire's 3 GB.

Usage:
  python build_dataset.py                                  # defaults below
  python build_dataset.py --rf-test /content/datasets/rf_test
  python build_dataset.py --negatives 100 --val-ratio 0.2 --seed 42
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # repo root
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
NAMES = ["smoke", "fire"]          # D-Fire convention: 0=smoke, 1=fire
SWAP = {"0": "1", "1": "0"}        # our 0=fire,1=smoke -> D-Fire ids


def images_in(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir()
                  if p.suffix.lower() in IMG_EXT and not p.name.startswith("._"))


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def has_boxes(txt: Path) -> bool:
    return txt.exists() and bool([l for l in txt.read_text().split("\n") if l.strip()])


def place(img: Path, txt: Path | None, split_dir: Path, swap: bool, prefix: str = "") -> None:
    """Hard-link one image into split_dir/images and write its label."""
    stem = f"{prefix}{img.stem}"
    link(img, split_dir / "images" / f"{stem}{img.suffix}")
    out = split_dir / "labels" / f"{stem}.txt"
    if txt is None or not txt.exists():
        out.write_text("")
        return
    lines = [l.strip() for l in txt.read_text().split("\n") if l.strip()]
    if swap:
        lines = [" ".join([SWAP.get(p.split()[0], p.split()[0])] + p.split()[1:]) for p in lines]
    out.write_text("\n".join(lines) + ("\n" if lines else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dfire", type=Path, default=ROOT / "D-Fire")
    ap.add_argument("--rf-test", type=Path, default=Path("/content/datasets/rf_test"),
                    help="re-labelled export of our frames (flat folder, or images/+labels/)")
    ap.add_argument("--fallback-test", type=Path, default=ROOT / "fire_detection/dataset",
                    help="used when --rf-test is absent (our machine-generated pre-labels)")
    ap.add_argument("--out", type=Path, default=ROOT / "fire_dataset")
    ap.add_argument("--negatives", type=int, default=100,
                    help="D-Fire negatives to move into the test set")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # ---- our re-labelled frames -------------------------------------------
    src = args.rf_test if args.rf_test.exists() else args.fallback_test
    if not src.exists():
        print(f"neither {args.rf_test} nor {args.fallback_test} exists")
        return 1
    if src is args.fallback_test or src == args.fallback_test:
        print(f"NOTE: {args.rf_test} not found -> using pre-labels at {src}")
    # accept either a flat folder or images/ + labels/
    if (src / "images").is_dir():
        ours = [(p, src / "labels" / f"{p.stem}.txt") for p in images_in(src / "images")]
    else:
        ours = [(p, src / f"{p.stem}.txt") for p in images_in(src)]

    # ---- D-Fire pool -------------------------------------------------------
    pool: list[tuple[Path, Path]] = []
    for sub in ("train", "test"):
        idir, ldir = args.dfire / sub / "images", args.dfire / sub / "labels"
        if not idir.is_dir():
            print(f"missing {idir}")
            return 1
        pool += [(p, ldir / f"{p.stem}.txt") for p in images_in(idir)]
    negatives = [(i, l) for i, l in pool if not has_boxes(l)]
    print(f"D-Fire pooled: {len(pool)} images ({len(negatives)} negatives)")

    donated = set()
    if args.negatives:
        picked = rng.sample(negatives, min(args.negatives, len(negatives)))
        donated = {i for i, _ in picked}

    remaining = [(i, l) for i, l in pool if i not in donated]
    rng.shuffle(remaining)
    n_val = int(len(remaining) * args.val_ratio)
    splits = {"val": remaining[:n_val], "train": remaining[n_val:]}

    # ---- write -------------------------------------------------------------
    for name in ("train", "val", "test"):
        for kind in ("images", "labels"):
            d = args.out / name / kind
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

    for name in ("train", "val"):
        for img, txt in splits[name]:
            place(img, txt, args.out / name, swap=False)

    for img, txt in ours:                       # ours need the id swap
        place(img, txt, args.out / "test", swap=True)
    for img, txt in [p for p in pool if p[0] in donated]:
        place(img, txt, args.out / "test", swap=False, prefix="dfire_neg_")

    (args.out / "data.yaml").write_text(
        f"path: {args.out}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: {len(NAMES)}\nnames: {NAMES}\n")

    # ---- report ------------------------------------------------------------
    print(f"\n{'split':<7}{'images':>8}{'with boxes':>12}{'negatives':>11}{'boxes':>8}"
          f"{'smoke':>8}{'fire':>7}")
    for name in ("train", "val", "test"):
        ldir = args.out / name / "labels"
        n_img = len(images_in(args.out / name / "images"))
        nb = s = f = 0
        pos = 0
        for t in ldir.glob("*.txt"):
            lines = [l for l in t.read_text().split("\n") if l.strip()]
            if lines:
                pos += 1
            nb += len(lines)
            for l in lines:
                c = l.split()[0]
                s += c == "0"
                f += c == "1"
        print(f"{name:<7}{n_img:>8}{pos:>12}{n_img-pos:>11}{nb:>8}{s:>8}{f:>7}")
    print(f"\n{args.out}/data.yaml  (0=smoke, 1=fire)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
