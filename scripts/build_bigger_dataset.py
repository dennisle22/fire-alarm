#!/usr/bin/env python3
"""Merge the Roboflow "Indoor Fire Smoke" set into fire_dataset -> fire_dataset_big.

Two things this has to get right:

* CLASS ORDER IS OPPOSITE. Indoor is {0: fire, 1: smoke}; fire_dataset is
  {0: smoke, 1: fire}. Established from filenames (873 class-0 images are
  fire-named and none smoke-named), box geometry (class-1 boxes are 3.4x larger,
  i.e. smoke plumes), and visual inspection. Every Indoor label id is flipped.
* THE TEST SPLIT IS NOT TOUCHED. test/ stays exactly the 751 CCTV frames the
  baseline, distilled and RF-DETR models were all scored on, so the new runs stay
  comparable with the existing numbers.

Indoor's own train/valid/test are pooled and re-split 80/20 into train/val.
Images are hard-linked, so this costs ~0 extra bytes.

Usage (from the repo root, after build_dataset.py; see DATA.md):
  python scripts/build_bigger_dataset.py                 # Indoor from downloads/
  python scripts/build_bigger_dataset.py --indoor "/path/to/Indoor Fire Smoke"

Writes dataset/v2_dfire_plus and points dataset/current at it.
"""
from __future__ import annotations
import argparse, os, random, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # repo root
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SWAP = {"0": "1", "1": "0"}          # indoor fire/smoke -> dataset smoke/fire

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import find_split_root, update_current  # noqa: E402


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def imgs_in(d: Path):
    return sorted(p for p in d.iterdir()
                  if p.suffix.lower() in IMG and not p.name.startswith("._"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=ROOT / "dataset/v1_dfire",
                    help="the v1 dataset from build_dataset.py")
    ap.add_argument("--indoor", type=Path, default=ROOT / "downloads/Indoor Fire Smoke",
                    help="unzipped Indoor Fire Smoke (holds train/ valid/ test/)")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset/v2_dfire_plus")
    ap.add_argument("--no-link", action="store_true",
                    help="do not point dataset/current at --out")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    if not (a.base / "data.yaml").exists():
        raise SystemExit(f"no v1 dataset at {a.base}\n"
                         f"  build it first:  python scripts/build_dataset.py")
    a.indoor = find_split_root(a.indoor, ("train",))

    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            d = a.out / split / kind
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

    # ---- 1. copy the existing dataset across untouched -------------------
    base_counts = {}
    for split in ("train", "val", "test"):
        sd = a.base / split
        n = 0
        for ip in imgs_in(sd / "images"):
            link(ip, a.out / split / "images" / ip.name)
            lp = sd / "labels" / f"{ip.stem}.txt"
            (a.out / split / "labels" / f"{ip.stem}.txt").write_text(
                lp.read_text() if lp.exists() else "")
            n += 1
        base_counts[split] = n

    # ---- 2. pool every Indoor image, re-split 80/20, flip the class ids ---
    pool = []
    for split in ("train", "valid", "test"):
        sd = a.indoor / split
        if not (sd / "images").is_dir():
            continue
        for ip in imgs_in(sd / "images"):
            pool.append((ip, sd / "labels" / f"{ip.stem}.txt"))
    rng.shuffle(pool)
    cut = int(len(pool) * a.train_frac)
    parts = {"train": pool[:cut], "val": pool[cut:]}

    flipped = dropped = 0
    added = {}
    for split, items in parts.items():
        n = 0
        for ip, lp in items:
            stem = f"indoor_{ip.stem}"
            link(ip, a.out / split / "images" / f"{stem}{ip.suffix}")
            out_rows = []
            if lp.exists():
                for row in lp.read_text().split("\n"):
                    f = row.split()
                    if len(f) != 5:
                        if row.strip():
                            dropped += 1
                        continue
                    if f[0] not in SWAP:
                        dropped += 1
                        continue
                    out_rows.append(" ".join([SWAP[f[0]]] + f[1:]))
                    flipped += 1
            (a.out / split / "labels" / f"{stem}.txt").write_text(
                "\n".join(out_rows) + ("\n" if out_rows else ""))
            n += 1
        added[split] = n

    (a.out / "data.yaml").write_text(
        f"path: {a.out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: 2\nnames: ['smoke', 'fire']\n")

    print(f"indoor pooled: {len(pool)} images -> "
          f"{added.get('train',0)} train / {added.get('val',0)} val "
          f"({a.train_frac:.0%}/{1-a.train_frac:.0%}, seed {a.seed})")
    print(f"labels flipped 0<->1: {flipped}   malformed rows dropped: {dropped}")
    print()
    print(f"{'split':<7}{'base':>8}{'+indoor':>9}{'total':>8}")
    for split in ("train", "val", "test"):
        print(f"{split:<7}{base_counts[split]:>8}{added.get(split,0):>9}"
              f"{base_counts[split]+added.get(split,0):>8}")
    print(f"\n{a.out}/data.yaml   (0=smoke, 1=fire)")
    if not a.no_link:
        update_current(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
