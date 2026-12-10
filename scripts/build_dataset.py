#!/usr/bin/env python3
"""Assemble the training corpus: D-Fire for train/val, our clips for test.

  train/ val/   80/20 split of D-Fire (its train+test folders pooled), minus the
                negatives donated to the test set
  test/         our re-labelled frames + ~100 D-Fire negatives (hard negatives,
                so the test set can measure false positives on clean scenes)

Our frames are labelled 0=fire, 1=smoke; D-Fire uses 0=smoke, 1=fire. This
script rewrites ours to D-Fire's convention so one data.yaml covers everything.

Images are hard-linked, not copied: no duplication of D-Fire's 3 GB.

Usage (from the repo root; see DATA.md for the whole walkthrough):
  python scripts/build_dataset.py                        # D-Fire from downloads/D-Fire
  python scripts/build_dataset.py --dfire /path/to/D-Fire

By default the test split is the published 751-image set that
scripts/fetch_assets.sh puts in dataset/testset. Its labels are already in
D-Fire order (0=smoke, 1=fire), so it is copied as-is, and the 100 D-Fire
negatives it contains are kept out of train/val. The result is written to
dataset/v1_dfire and dataset/current is pointed at it.

Rebuilding the test split from our raw re-labelled frames (labelled 0=fire,
1=smoke, swapped here) is still possible: pass --rf-test <folder>.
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


def find_split_root(root: Path, needs: tuple[str, ...]) -> Path:
    """Accept the folder the archive unpacked to, even if it added a wrapper
    folder: return the first of root, or a single sub-folder of it, that holds
    every split in `needs` (e.g. train/ and test/)."""
    def ok(d: Path) -> bool:
        return all((d / n / "images").is_dir() for n in needs)
    if ok(root):
        return root
    subs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "__"))] \
        if root.is_dir() else []
    hits = [d for d in subs if ok(d)]
    if len(hits) == 1:
        return hits[0]
    found = ", ".join(sorted(d.name for d in subs)) or "nothing"
    raise SystemExit(
        f"could not find {' and '.join(n + '/images' for n in needs)} under {root}\n"
        f"  found: {found}\n"
        f"  point the option at the folder that directly contains {'/, '.join(needs)}/")


def update_current(out: Path) -> None:
    """Point dataset/current at `out`, which every training script reads by default."""
    current = ROOT / "dataset" / "current"
    if current.is_symlink() or current.exists():
        if not current.is_symlink():
            print(f"NOTE: {current} is a real folder, not a link - left alone")
            return
        current.unlink()
    target = os.path.relpath(out.resolve(), current.parent)
    current.symlink_to(target, target_is_directory=True)
    print(f"dataset/current -> {target}   (training now uses this by default)")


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
    ap.add_argument("--dfire", type=Path, default=ROOT / "downloads/D-Fire",
                    help="unzipped D-Fire (the folder holding train/ and test/)")
    ap.add_argument("--test-set", type=Path, default=ROOT / "dataset/testset",
                    help="published test split from fetch_assets.sh, copied as-is")
    ap.add_argument("--rf-test", type=Path, default=None,
                    help="instead of --test-set: rebuild test from our raw re-labelled "
                         "frames (0=fire,1=smoke; flat folder or images/+labels/)")
    ap.add_argument("--fallback-test", type=Path, default=ROOT / "fire_detection/dataset",
                    help="used when --rf-test is given but absent (machine pre-labels)")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset/v1_dfire")
    ap.add_argument("--no-link", action="store_true",
                    help="do not point dataset/current at --out")
    ap.add_argument("--negatives", type=int, default=100,
                    help="D-Fire negatives to move into the test set")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # ---- the test split ----------------------------------------------------
    ours: list[tuple[Path, Path]] = []        # raw frames, labels need the id swap
    published: list[tuple[Path, Path]] = []   # final test split, copied as-is
    if args.rf_test is not None:
        src = args.rf_test if args.rf_test.exists() else args.fallback_test
        if not src.exists():
            print(f"neither {args.rf_test} nor {args.fallback_test} exists")
            return 1
        if src == args.fallback_test:
            print(f"NOTE: {args.rf_test} not found -> using pre-labels at {src}")
        # accept either a flat folder or images/ + labels/
        if (src / "images").is_dir():
            ours = [(p, src / "labels" / f"{p.stem}.txt") for p in images_in(src / "images")]
        else:
            ours = [(p, src / f"{p.stem}.txt") for p in images_in(src)]
    else:
        tdir = args.test_set / "images"
        if not tdir.is_dir() or not images_in(tdir):
            raise SystemExit(f"no test images in {tdir}\n"
                             f"  download them first:  bash scripts/fetch_assets.sh testset")
        published = [(p, args.test_set / "labels" / f"{p.stem}.txt") for p in images_in(tdir)]
        print(f"test split: {len(published)} published images from {args.test_set}")

    # ---- D-Fire pool -------------------------------------------------------
    args.dfire = find_split_root(args.dfire, ("train", "test"))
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
        # always draw, so the train/val shuffle below sees the same RNG state
        picked = rng.sample(negatives, min(args.negatives, len(negatives)))
        donated = {i for i, _ in picked}
    if published:
        # the negatives that really are in the published test set must stay
        # out of train/val, whatever the draw above picked
        in_test = {p.stem[len("dfire_neg_"):] for p, _ in published
                   if p.stem.startswith("dfire_neg_")}
        by_stem = {i.stem: i for i, _ in pool}
        missing = sorted(in_test - by_stem.keys())
        if missing:
            print(f"WARNING: {len(missing)} test negatives not found in D-Fire "
                  f"(e.g. {missing[0]}) - is this the same D-Fire release?")
        if {by_stem[s] for s in in_test if s in by_stem} != donated:
            print("NOTE: test negatives differ from this run's draw - using the test set's")
        donated = {by_stem[s] for s in in_test if s in by_stem}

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

    if published:                               # already final: copy as-is
        for img, txt in published:
            place(img, txt, args.out / "test", swap=False)
    else:
        for img, txt in ours:                   # ours need the id swap
            place(img, txt, args.out / "test", swap=True)
        for img, txt in [p for p in pool if p[0] in donated]:
            place(img, txt, args.out / "test", swap=False, prefix="dfire_neg_")

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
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
    if not args.no_link:
        update_current(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
