"""Shared evaluation code, so YOLO and RF-DETR are measured identically.

Both validators call these two functions. Keeping one metric implementation is
the whole point: two different mAP implementations would make the model
families incomparable, which is the question the validation exists to answer.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import yaml
from PIL import Image
from supervision.metrics import MeanAveragePrecision

from firealarm.backends import CLASSES

# Fire/smoke onset per clip, in seconds; end=None means still burning at the cut.
TIMELINE = {
    "factory1": {"onset": 2.00,  "end": None},
    "factory2": {"onset": 0.00,  "end": None},
    "factory3": {"onset": 11.50, "end": None},
    "phone1":   {"onset": 0.00,  "end": None},
    "phone2":   {"onset": 0.00,  "end": None},
    "phone3":   {"onset": 0.00,  "end": None},
    "phone4":   {"onset": 0.00,  "end": 27.00},
}
# Clips with no fire or smoke at all: every detection is a false alarm.
NEGATIVES = ["neg_factory", "neg_room1", "neg_room2"]


def _to_sv(det) -> sv.Detections:
    if len(det) == 0:
        return sv.Detections.empty()
    return sv.Detections(xyxy=det.xyxy, class_id=det.class_id, confidence=det.confidence)


def load_gt(label_path: Path, w: int, h: int) -> sv.Detections:
    if not label_path.exists() or not label_path.stat().st_size:
        return sv.Detections.empty()
    boxes, ids = [], []
    for line in label_path.read_text().split("\n"):
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                      (cx + bw / 2) * w, (cy + bh / 2) * h])
        ids.append(c)
    if not boxes:
        return sv.Detections.empty()
    return sv.Detections(xyxy=np.array(boxes, float), class_id=np.array(ids, int))


def _pr_at(preds, targets, conf: float, iou_thr: float = 0.5) -> dict:
    """Greedy IoU matching per class -> precision/recall at one threshold.

    mAP integrates the whole curve; this is what you actually get at the
    confidence the system runs at.
    """
    tp = fp = fn = 0
    per = {c: [0, 0, 0] for c in CLASSES}
    for pred, gt in zip(preds, targets):
        keep = pred.confidence >= conf if len(pred) else np.zeros(0, bool)
        pb = pred.xyxy[keep] if len(pred) else np.zeros((0, 4))
        pc = pred.class_id[keep] if len(pred) else np.zeros(0, int)
        ps = pred.confidence[keep] if len(pred) else np.zeros(0)
        order = np.argsort(-ps)
        pb, pc = pb[order], pc[order]
        used = np.zeros(len(gt), bool)
        for b, c in zip(pb, pc):
            best, best_i = 0.0, -1
            for j, (gb, gc) in enumerate(zip(gt.xyxy, gt.class_id)):
                if used[j] or gc != c:
                    continue
                ix1, iy1 = max(b[0], gb[0]), max(b[1], gb[1])
                ix2, iy2 = min(b[2], gb[2]), min(b[3], gb[3])
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter = iw * ih
                union = ((b[2]-b[0])*(b[3]-b[1]) + (gb[2]-gb[0])*(gb[3]-gb[1]) - inter)
                iou = inter / union if union > 0 else 0.0
                if iou > best:
                    best, best_i = iou, j
            if best >= iou_thr:
                used[best_i] = True
                tp += 1
                per[CLASSES[c]][0] += 1
            else:
                fp += 1
                per[CLASSES[c]][1] += 1
        for j, gc in enumerate(gt.class_id):
            if not used[j]:
                fn += 1
                per[CLASSES[gc]][2] += 1
    def pr(t, f, n):
        return (t / (t + f) if t + f else 0.0, t / (t + n) if t + n else 0.0)
    p, r = pr(tp, fp, fn)
    out = {"conf": conf, "precision": round(p, 4), "recall": round(r, 4),
           "tp": tp, "fp": fp, "fn": fn, "per_class": {}}
    for c, (t, f, n) in per.items():
        cp, cr = pr(t, f, n)
        out["per_class"][c] = {"precision": round(cp, 4), "recall": round(cr, 4)}
    return out


def _coco_ap(ev, iou: float | None = None) -> float:
    """AP at the `max_dets` cap, read from COCOeval's precision table.

    COCOeval.summarize() hard-codes maxDets=100 for its first stat (AP50-95),
    so with maxDets = [1, 10, 300] that stat comes back as -1. Reading the
    table directly uses the same cap (the last maxDets entry) for every IoU.
    """
    prec = ev.eval["precision"]            # [iou, recall, class, area, maxDets]
    if iou is not None:
        prec = prec[[i for i, t in enumerate(ev.params.iouThrs) if abs(t - iou) < 1e-9]]
    prec = prec[..., 0, -1]                # area "all", the largest maxDets
    valid = prec[prec > -1]
    return float(valid.mean()) if valid.size else -1.0


def _coco_map(preds, targets, sizes, max_dets: int = 300) -> dict:
    """COCOeval, the reference implementation.

    This matters for RF-DETR: it emits all 300 queries for every frame, while
    YOLO emits a handful. COCOeval caps detections at `max_dets` and ranks by
    score; metrics that do not cap bury RF-DETR under its own low-confidence
    tail and make the two families incomparable.
    """
    import contextlib, io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, dets, aid = [], [], [], 1
    for i, ((w, h), gt, pr) in enumerate(zip(sizes, targets, preds), start=1):
        images.append({"id": i, "width": int(w), "height": int(h)})
        for b, c in zip(gt.xyxy, gt.class_id):
            anns.append({"id": aid, "image_id": i, "category_id": int(c) + 1,
                         "bbox": [float(b[0]), float(b[1]),
                                  float(b[2] - b[0]), float(b[3] - b[1])],
                         "area": float((b[2] - b[0]) * (b[3] - b[1])), "iscrowd": 0})
            aid += 1
        for b, c, s_ in zip(pr.xyxy, pr.class_id, pr.confidence):
            dets.append({"image_id": i, "category_id": int(c) + 1,
                         "bbox": [float(b[0]), float(b[1]),
                                  float(b[2] - b[0]), float(b[3] - b[1])],
                         "score": float(s_)})
    gt_json = {"images": images, "annotations": anns,
               "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt_json
        coco.createIndex()
        if not dets:
            return {"mAP50": 0.0, "mAP50_95": 0.0, "mAP75": 0.0, "per_class": {}}
        ev = COCOeval(coco, coco.loadRes(dets), "bbox")
        ev.params.maxDets = [1, 10, max_dets]
        ev.evaluate(); ev.accumulate()
    out = {"mAP50": round(_coco_ap(ev, 0.5), 4), "mAP50_95": round(_coco_ap(ev), 4),
           "mAP75": round(_coco_ap(ev, 0.75), 4), "max_dets": max_dets, "per_class": {}}
    for ci, name in enumerate(CLASSES):
        with contextlib.redirect_stdout(io.StringIO()):
            e2 = COCOeval(coco, coco.loadRes(dets), "bbox")
            e2.params.maxDets = [1, 10, max_dets]
            e2.params.catIds = [ci + 1]
            e2.evaluate(); e2.accumulate()
        out["per_class"][name] = {"AP50": round(_coco_ap(e2, 0.5), 4),
                                  "AP50_95": round(_coco_ap(e2), 4)}
    return out


def eval_testset(detector, data_yaml: Path, metric_conf: float, op_conf: float = 0.40,
                 metric: str = "pycocotools", max_dets: int = 300,
                 split: str = "test") -> dict:
    print(f"\n{'='*66}\n{split.upper()} SET  ({data_yaml})")
    if not data_yaml.exists():
        print(f"  missing {data_yaml} - skipped")
        return {}
    cfg = yaml.safe_load(data_yaml.read_text())
    img_dir = Path(cfg["path"]) / cfg.get(split, f"{split}/images")
    lbl_dir = Path(str(img_dir).replace("/images", "/labels"))
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    preds, targets, sizes = [], [], []
    for p in images:
        w, h = Image.open(p).size
        sizes.append((w, h))
        preds.append(_to_sv(detector.detect(p, metric_conf)))
        targets.append(load_gt(lbl_dir / f"{p.stem}.txt", w, h))

    n_det = sum(len(d) for d in preds)
    print(f"  {len(images)} images, {sum(len(t) for t in targets)} labelled boxes, "
          f"{n_det} detections @ conf {metric_conf}")
    if metric == "pycocotools":
        m = _coco_map(preds, targets, sizes, max_dets)
    else:
        r = MeanAveragePrecision().update(preds, targets).compute()
        m = {"mAP50": round(float(r.map50), 4), "mAP50_95": round(float(r.map50_95), 4),
             "mAP75": round(float(r.map75), 4), "per_class": {}}
        for row, cid in zip(r.ap_per_class, r.matched_classes):
            nm = CLASSES[cid] if 0 <= cid < len(CLASSES) else str(cid)
            m["per_class"][nm] = {"AP50": round(float(row[0]), 4),
                                  "AP50_95": round(float(row.mean()), 4)}
    out = {"images": len(images), "gt_boxes": sum(len(t) for t in targets),
           "detections": n_det, "metric": metric, **m}
    print(f"  [{metric}] mAP50 {out['mAP50']:.4f}   mAP50-95 {out['mAP50_95']:.4f}   "
          f"mAP75 {out['mAP75']:.4f}")
    for name, v in out["per_class"].items():
        print(f"    {name:<6} AP50 {v['AP50']:.4f}   AP50-95 {v['AP50_95']:.4f}")

    out["operating_point"] = _pr_at(preds, targets, op_conf)
    op = out["operating_point"]
    print(f"\n  at conf {op_conf} (what the system actually runs at):")
    print(f"    precision {op['precision']:.3f}   recall {op['recall']:.3f}   "
          f"(tp {op['tp']}  fp {op['fp']}  fn {op['fn']})")
    for c, v in op["per_class"].items():
        print(f"    {c:<6} P {v['precision']:.3f}  R {v['recall']:.3f}")

    # Image-level false alarms: how often does a picture with NOTHING in it
    # produce a detection? mAP and box precision both hide this, because they
    # score boxes, not images - and an alarm system is judged per image.
    neg_idx = [i for i, t in enumerate(targets) if len(t) == 0]
    pos_idx = [i for i, t in enumerate(targets) if len(t) > 0]
    def fired(i):
        d = preds[i]
        return bool(len(d) and (d.confidence >= op_conf).any())
    neg_fired = [i for i in neg_idx if fired(i)]
    pos_fired = [i for i in pos_idx if fired(i)]
    out["image_level"] = {
        "conf": op_conf,
        "negative_images": len(neg_idx),
        "false_alarm_images": len(neg_fired),
        "false_alarm_rate": round(len(neg_fired) / max(len(neg_idx), 1), 4),
        "positive_images": len(pos_idx),
        "detected_images": len(pos_fired),
        "image_recall": round(len(pos_fired) / max(len(pos_idx), 1), 4),
        "worst_false_alarm_conf": round(max(
            (float(preds[i].confidence.max()) for i in neg_fired), default=0.0), 3),
        "examples": [images[i].name for i in neg_fired[:5]],
    }
    il = out["image_level"]
    print(f"\n  image-level at conf {op_conf}:")
    print(f"    FALSE ALARMS {il['false_alarm_images']}/{il['negative_images']} "
          f"empty images = {il['false_alarm_rate']:.1%}"
          f"   (worst conf {il['worst_false_alarm_conf']})")
    print(f"    detected     {il['detected_images']}/{il['positive_images']} "
          f"images with fire/smoke = {il['image_recall']:.1%}")
    if il["examples"]:
        print(f"    e.g. {', '.join(il['examples'])}")
    return out


def eval_videos(detector, video_dir: Path, conf: float, fps: float,
                consecutive: int = 3) -> dict:
    """Alarm-level metric: does the system raise an alarm, and how late.

    This is the number the product is judged on. Per-frame recall is reported
    alongside, but an alarm needs `consecutive` frames above `conf`, so a clip
    with low frame recall can still alarm promptly.
    """
    print(f"\n{'='*66}\nVIDEOS  ({video_dir})   {fps} fps, conf {conf}")
    if not video_dir.exists():
        print(f"  missing {video_dir} - skipped")
        return {}
    out: dict = {"conf": conf, "fps": fps, "positive": {}, "negative": {}}

    print(f"\n  {'clip':<12}{'onset':>7}{'ALARM at':>10}{'latency':>9}"
          f"{'frame recall':>14}{'early':>7}")
    for name, t in sorted(TIMELINE.items()):
        path = video_dir / f"{name}.mp4"
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, round(src_fps / fps))
        onset, end = t["onset"], t["end"]
        first, hit, tot, early, i = None, 0, 0, 0, 0
        alarm_at, streak = None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                ts = i / src_fps
                got = len(detector.detect(frame, conf)) > 0
                streak = streak + 1 if got else 0
                if alarm_at is None and streak >= consecutive:
                    alarm_at = ts
                inside = ts >= onset and (end is None or ts <= end)
                if inside:
                    tot += 1
                    hit += got
                    if got and first is None:
                        first = ts
                elif got:
                    early += 1
            i += 1
        cap.release()
        out["positive"][name] = {"onset": onset, "alarm_at": alarm_at,
                                 "alarm_latency": None if alarm_at is None else round(alarm_at - onset, 2),
                                 "first_detection": first,
                                 "latency": None if first is None else round(first - onset, 2),
                                 "in_window_hit": hit, "in_window_frames": tot,
                                 "recall": round(hit / tot, 4) if tot else None,
                                 "early_alarms": early}
        rec = f"{hit/tot:5.1%}" if tot else "n/a"
        al = f"{alarm_at:.1f}s" if alarm_at is not None else "NEVER"
        lat = f"{alarm_at-onset:+.1f}s" if alarm_at is not None else "-"
        print(f"  {name:<12}{onset:>6.1f}s{al:>10}{lat:>9}{rec:>14}{early:>7}")

    alarmed = [v for v in out["positive"].values() if v["alarm_at"] is not None]
    lats = [v["alarm_latency"] for v in alarmed]
    out["alarm_summary"] = {
        "clips": len(out["positive"]),
        "alarmed": len(alarmed),
        "alarm_rate": round(len(alarmed) / max(len(out["positive"]), 1), 4),
        "median_latency": round(float(sorted(lats)[len(lats)//2]), 2) if lats else None,
        "max_latency": round(max(lats), 2) if lats else None,
    }
    a = out["alarm_summary"]
    print(f"\n  ALARM SUMMARY: {a['alarmed']}/{a['clips']} clips alarmed, "
          f"median latency {a['median_latency']}s, worst {a['max_latency']}s")

    negs = [n for n in NEGATIVES if (video_dir / f"{n}.mp4").exists()]
    if negs:
        print(f"\n  NEGATIVE clips - nothing burning, every detection is a false alarm")
        print(f"  {'clip':<12}{'frames':>8}{'false alarms':>14}{'rate':>9}{'max conf':>10}")
        tf = ta = 0
        for name in negs:
            cap = cv2.VideoCapture(str(video_dir / f"{name}.mp4"))
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            stride = max(1, round(src_fps / fps))
            n = alarms = i = 0
            worst = 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % stride == 0:
                    d = detector.detect(frame, conf)
                    n += 1
                    if len(d):
                        alarms += 1
                        worst = max(worst, d.max_conf)
                i += 1
            cap.release()
            tf += n
            ta += alarms
            out["negative"][name] = {"frames": n, "false_alarms": alarms,
                                     "rate": round(alarms / max(n, 1), 4),
                                     "max_conf": round(worst, 3)}
            print(f"  {name:<12}{n:>8}{alarms:>14}{alarms/max(n,1):>8.1%}"
                  f"{(f'{worst:.2f}' if worst else '-'):>10}")
        out["negative"]["TOTAL"] = {"frames": tf, "false_alarms": ta,
                                    "rate": round(ta / max(tf, 1), 4)}
        print(f"  {'TOTAL':<12}{tf:>8}{ta:>14}{ta/max(tf,1):>8.1%}")
    return out


def write_report(report: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {out}")
