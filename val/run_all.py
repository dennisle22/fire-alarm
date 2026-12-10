#!/usr/bin/env python3
"""Validate every registered model and print one comparison table.

  python val/run_all.py                    # all models
  python val/run_all.py --only rfdetr_nano yolo11s_distilled
  python val/run_all.py --skip-videos      # test-set metrics only

Writes val/results/<model>.json per model and val/results/COMPARISON.md at the
end. Already-finished models are skipped unless --force.

Each model is evaluated at its own registry `conf` (its intended operating
point) but with the same metric, same test set and same clips.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def default_data() -> Path:
    """Full dataset if it is present, otherwise the downloaded test-only set."""
    full = ROOT / "dataset/current/data.yaml"
    return full if full.exists() else ROOT / "dataset/testset/data.yaml"
sys.path.insert(0, str(ROOT))

from firealarm.registry import load_registry           # noqa: E402
from val.common import eval_testset, eval_videos       # noqa: E402

RESULTS = ROOT / "val/results"


def run_one(name, spec, args) -> dict:
    device = "cpu" if spec.backend == "rfdetr" else args.device
    print(f"\n{'#'*70}\n# {name}   ({spec.backend}, conf {spec.conf})\n{'#'*70}")
    detector = spec.build(device=device)
    rep = {"model": name, "backend": spec.backend, "weights": str(spec.weights),
           "conf": spec.conf, "imgsz": spec.imgsz, "notes": spec.notes}
    t0 = time.time()
    if not args.skip_testset:
        rep["testset"] = eval_testset(detector, args.data, args.metric_conf,
                                      op_conf=spec.conf, metric=args.metric,
                                      max_dets=args.max_dets)
    if not args.skip_videos:
        rep["videos"] = eval_videos(detector, args.videos, spec.conf, args.fps)
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def table(reports: list[dict]) -> str:
    lines = [
        "# Model comparison",
        "",
        "Same test set (751 images), same clips, COCOeval `max_dets=300`.",
        "Each model runs at its own registry `conf`.",
        "",
        "## Test set",
        "",
        "| model | backend | conf | mAP50 | AP50 smoke | AP50 fire | P | R | "
        "img false-alarm | img recall |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(reports, key=lambda x: -(x.get("testset", {}).get("mAP50") or 0)):
        t = r.get("testset") or {}
        if not t:
            continue
        pc = t.get("per_class", {})
        op = t.get("operating_point", {})
        il = t.get("image_level", {})
        lines.append(
            f"| `{r.get('model','?')}` | {r.get('backend','-')} | {r.get('conf','-')} | "
            f"**{t.get('mAP50', 0):.4f}** | "
            f"{pc.get('smoke', {}).get('AP50', 0):.4f} | {pc.get('fire', {}).get('AP50', 0):.4f} | "
            f"{op.get('precision', 0):.3f} | {op.get('recall', 0):.3f} | "
            f"{il.get('false_alarm_images', 0)}/{il.get('negative_images', 0)} "
            f"({il.get('false_alarm_rate', 0):.1%}) | {il.get('image_recall', 0):.1%} |")

    lines += ["", "## Alarms on the 7 positive clips", "",
              "| model | clips alarmed | median latency | worst latency | early alarms |",
              "|---|---|---|---|---|"]
    for r in sorted(reports, key=lambda x: -((x.get("videos") or {}).get("alarm_summary", {}).get("alarmed") or 0)):
        v = r.get("videos") or {}
        a = v.get("alarm_summary")
        if not a:
            continue
        early = sum(c.get("early_alarms", 0) for c in v.get("positive", {}).values())
        lines.append(f"| `{r.get('model','?')}` | **{a['alarmed']}/{a['clips']}** | "
                     f"{a['median_latency']}s | {a['max_latency']}s | {early} |")

    lines += ["", "## False alarms on the 3 negative clips (68 frames)", "",
              "| model | false alarms | rate | max conf |", "|---|---|---|---|"]
    for r in reports:
        v = (r.get("videos") or {}).get("negative") or {}
        tot = v.get("TOTAL")
        if not tot:
            continue
        worst = max((c.get("max_conf", 0) for k, c in v.items() if k != "TOTAL"), default=0)
        lines.append(f"| `{r.get('model','?')}` | {tot['false_alarms']}/{tot['frames']} | "
                     f"{tot['rate']:.1%} | {worst or '-'} |")

    lines += ["", "## Per-clip alarm time (seconds after onset)", "",
              "| model | " + " | ".join(
                  ["factory1", "factory2", "factory3", "phone1", "phone2", "phone3", "phone4"]) + " |",
              "|---" * 8 + "|"]
    for r in reports:
        pos = (r.get("videos") or {}).get("positive") or {}
        if not pos:
            continue
        cells = []
        for c in ("factory1", "factory2", "factory3", "phone1", "phone2", "phone3", "phone4"):
            lat = pos.get(c, {}).get("alarm_latency")
            cells.append("never" if lat is None else f"{lat:+.1f}")
        lines.append(f"| `{r.get('model','?')}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="omit these from the comparison table")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--videos", type=Path, default=ROOT / "dataset/videos")
    ap.add_argument("--metric", default="pycocotools", choices=["pycocotools", "supervision"])
    ap.add_argument("--max-dets", type=int, default=300)
    ap.add_argument("--metric-conf", type=float, default=0.001)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--device", default="mps", help="YOLO only; RF-DETR is forced to cpu")
    ap.add_argument("--skip-videos", action="store_true")
    ap.add_argument("--skip-testset", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run models that already have results")
    args = ap.parse_args(argv)
    args.data = args.data or default_data()

    RESULTS.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    names = [n for n in (args.only or list(reg)) if n not in args.exclude]
    reports = []
    for name in names:
        spec = reg.get(name)
        if spec is None:
            print(f"skip {name}: not in registry")
            continue
        if not spec.weights.exists():
            print(f"skip {name}: missing {spec.weights}")
            continue
        out = RESULTS / f"{name}.json"
        if out.exists() and not args.force:
            print(f"\n# {name}: reusing {out} (--force to re-run)")
            reports.append(json.loads(out.read_text()))
            continue
        try:
            rep = run_one(name, spec, args)
            out.write_text(json.dumps(rep, indent=2))
            reports.append(rep)
        except Exception:
            print(f"!! {name} failed:\n{traceback.format_exc()}")

    md = RESULTS / "COMPARISON.md"
    try:
        md.write_text(table(reports))
    except Exception:
        print(f"!! could not build the table:\n{traceback.format_exc()}")
        return 1
    print(f"\n{'='*70}\n{table(reports)}\nwrote {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
