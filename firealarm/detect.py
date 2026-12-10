#!/usr/bin/env python3
"""Fire and smoke detection on a video file, a camera, or an RTSP stream.

  # webcam, default model
  python -m firealarm.detect --source 0

  # a file, a specific model, write annotated output
  python -m firealarm.detect --source clip.mp4 --model yolo11s_distilled --save out.mp4

  # an RTSP camera, alert to a webhook, no window
  python -m firealarm.detect --source rtsp://cam/stream --webhook http://host/alert --no-show

An alarm is raised only after --consecutive frames (default 3) above --conf
(default 0.40), then held without re-alerting for --cooldown seconds. See
firealarm/alerting.py for why those defaults.

  python -m firealarm.detect --list-models
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .alerting import AlertState, AlertTracker, build_sinks
from .backends import CLASSES
from .registry import describe, resolve

COLOR = {"fire": (40, 120, 255), "smoke": (230, 170, 60)}      # BGR


def open_source(source: str):
    """A digit means a camera index; anything else is a path or URL."""
    src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {source!r}")
    return cap


def annotate(frame, det, tracker, t_seconds: float):
    for (x1, y1, x2, y2), cid, cf in zip(det.xyxy, det.class_id, det.confidence):
        name = CLASSES[cid]
        c = COLOR[name]
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
        tag = f"{name} {cf:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (int(x1), int(y1) - th - 8), (int(x1) + tw + 6, int(y1)), c, -1)
        cv2.putText(frame, tag, (int(x1) + 3, int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    banner, colour = f"t={t_seconds:6.1f}s", (210, 210, 210)
    active = tracker.active
    if active:
        banner, colour = f"ALARM: {', '.join(a.upper() for a in active)}   t={t_seconds:.1f}s", (0, 0, 255)
    elif any(tracker.state(c) is AlertState.PENDING for c in CLASSES):
        banner, colour = f"pending   t={t_seconds:.1f}s", (0, 200, 255)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(frame, banner, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    return frame


def run(args) -> int:
    spec = resolve(args.model)
    conf = args.conf if args.conf is not None else spec.conf
    print(f"model    {spec.name}  ({spec.weights.name}, {spec.backend})")
    if not spec.deploy:
        print(f"  WARNING: {spec.name} is flagged not-for-deployment -- {spec.notes}")
    print(f"alerting conf>={conf}  {args.consecutive} consecutive frames  "
          f"cooldown {args.cooldown}s")
    detector = spec.build(device=args.device)

    reviewer = None
    if args.use_llm:
        from .llm_review import LLMReviewer
        reviewer = LLMReviewer(model=args.llm_model, fail_open=not args.llm_fail_closed)
        print(f"review   {args.llm_model} vetoes alarms (called only on alarm, "
              f"fail-{'closed' if args.llm_fail_closed else 'open'})")

    tracker = AlertTracker(min_conf=conf, consecutive=args.consecutive,
                           clear_after=args.clear_after, cooldown_s=args.cooldown,
                           reviewer=reviewer,
                           sinks=build_sinks(console=True, jsonl=args.jsonl,
                                             webhook=args.webhook))

    cap = open_source(args.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / args.fps)) if args.fps else 1
    writer = None

    print(f"source   {args.source}  ({src_fps:.1f} fps, processing every {stride} frame"
          f"{'s' if stride > 1 else ''})\n")
    i, processed, t0 = 0, 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                t_sec = i / src_fps
                det = detector.detect(frame, conf=args.draw_conf)
                tracker.update(det.filter(det.confidence >= conf) if len(det) else det,
                               t_sec, frame=frame)
                processed += 1
                if args.save or args.show:
                    vis = annotate(frame.copy(), det, tracker, t_sec)
                    if args.save:
                        if writer is None:
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(args.save), fourcc,
                                                     src_fps / stride,
                                                     (vis.shape[1], vis.shape[0]))
                        writer.write(vis)
                    if args.show:
                        cv2.imshow("fire detection  [q to quit]", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
            i += 1
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"\nannotated video -> {args.save}")
        if args.show:
            cv2.destroyAllWindows()

    dt = time.time() - t0
    print(f"\nprocessed {processed} frames in {dt:.1f}s ({processed/max(dt,1e-6):.1f} fps)")
    print(f"final state: " + ", ".join(f"{c}={tracker.state(c).value}" for c in CLASSES))
    if reviewer is not None:
        print(reviewer.summary())
        print(f"alarms vetoed by review: {tracker.rejected}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video path, camera index (0), or rtsp:// url")
    ap.add_argument("--model", default="yolo11s_distilled", help="registry name or path to weights")
    ap.add_argument("--list-models", action="store_true")

    g = ap.add_argument_group("alerting")
    g.add_argument("--conf", type=float, default=None,
                   help="confidence an alarm requires (default: the model's registry value)")
    g.add_argument("--consecutive", type=int, default=3, help="frames needed to confirm")
    g.add_argument("--clear-after", type=int, default=5, help="quiet frames before clearing")
    g.add_argument("--cooldown", type=float, default=30.0, help="seconds between repeat alerts")
    g.add_argument("--jsonl", type=Path, help="append alerts to this JSON-lines file")
    g.add_argument("--webhook", help="POST each alert to this URL")
    g.add_argument("--use-llm", action="store_true",
                   help="have a vision LLM confirm each alarm before it fires "
                        "(needs OPENAI_API_KEY; called only on alarm, not per frame)")
    g.add_argument("--llm-model", default="gpt-4o-mini")
    g.add_argument("--llm-fail-closed", action="store_true",
                   help="suppress the alarm if the LLM call fails (default: raise it)")

    g = ap.add_argument_group("runtime")
    g.add_argument("--fps", type=float, default=None, help="process at most this many fps")
    g.add_argument("--device", default="cpu", help="cpu | mps | 0")
    g.add_argument("--draw-conf", type=float, default=0.20,
                   help="boxes drawn above this; alarms still use --conf")
    g.add_argument("--save", type=Path, help="write an annotated mp4")
    g.add_argument("--show", dest="show", action="store_true", default=True)
    g.add_argument("--no-show", dest="show", action="store_false")

    args = ap.parse_args(argv)
    if args.list_models:
        print(describe())
        return 0
    if not args.source:
        ap.error("--source is required (or use --list-models)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
