"""Turn per-frame detections into alerts you would actually act on.

A single frame with a box is not an alarm. Detectors flicker, and on our own
footage the worst false positives (a worker's orange hi-vis vest read as fire)
appear at 0.27-0.33 confidence while real fire sits above 0.45. So the rule is:

  * ignore anything below `min_conf`
  * only raise once `consecutive` qualifying frames have been seen in a row
  * stay raised, without re-alerting, for `cooldown_s`
  * clear after `clear_after` consecutive frames with nothing

Each class is tracked separately, so smoke can alarm while fire has not.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Callable, Iterable

from .backends import CLASSES, Detection


class AlertState(str, Enum):
    IDLE = "idle"            # nothing seen recently
    PENDING = "pending"      # seen, not yet confirmed
    ALARM = "alarm"          # confirmed


@dataclass
class Alert:
    """Emitted once, at the moment a class is confirmed."""
    cls: str
    timestamp: float           # seconds into the stream
    wall_time: float           # unix time
    confidence: float          # best confidence in the confirming frame
    frames_to_confirm: int
    box: list[float] | None = None

    def as_json(self) -> str:
        return json.dumps(asdict(self))

    def __str__(self) -> str:
        return (f"[ALARM] {self.cls.upper()} at t={self.timestamp:.1f}s "
                f"(conf {self.confidence:.2f}, confirmed over {self.frames_to_confirm} frames)")


@dataclass
class _ClassState:
    state: AlertState = AlertState.IDLE
    streak: int = 0            # consecutive qualifying frames
    misses: int = 0            # consecutive frames with nothing
    raised_at: float = 0.0
    best_conf: float = 0.0
    best_box: list[float] | None = None


@dataclass
class AlertTracker:
    """Per-class debouncing state machine.

    >>> t = AlertTracker(consecutive=3)
    >>> for _ in range(3): alerts = t.update(det, t_seconds)
    """
    min_conf: float = 0.40
    consecutive: int = 3
    clear_after: int = 5
    cooldown_s: float = 30.0
    classes: tuple[str, ...] = CLASSES
    sinks: list[Callable[[Alert], None]] = field(default_factory=list)
    reviewer: Callable | None = None      # (frame, cls, box) -> (approved, reason)
    rejected: int = 0
    _per_class: dict[str, _ClassState] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._per_class = {c: _ClassState() for c in self.classes}

    def state(self, cls: str) -> AlertState:
        return self._per_class[cls].state

    @property
    def active(self) -> list[str]:
        return [c for c, s in self._per_class.items() if s.state is AlertState.ALARM]

    def _review(self, cls: str, frame, box) -> bool:
        """Optional second opinion. Only called when an alarm is about to fire."""
        if self.reviewer is None or frame is None:
            return True
        approved, reason = self.reviewer(frame, cls, box)
        print(f"  [review] {cls}: {reason}", flush=True)
        if not approved:
            self.rejected += 1
        return approved

    def update(self, det: Detection, t_seconds: float, frame=None) -> list[Alert]:
        """Feed one frame. Returns alerts raised by THIS frame (usually empty).

        `frame` is only needed when a reviewer is attached.
        """
        raised: list[Alert] = []
        for cls in self.classes:
            sub = det.of_class(cls)
            sub = sub.filter(sub.confidence >= self.min_conf) if len(sub) else sub
            st = self._per_class[cls]

            if len(sub):
                st.misses = 0
                st.streak += 1
                i = int(sub.confidence.argmax())
                if float(sub.confidence[i]) > st.best_conf or st.state is not AlertState.ALARM:
                    st.best_conf = float(sub.confidence[i])
                    st.best_box = [round(v, 1) for v in sub.xyxy[i].tolist()]

                if st.state is AlertState.IDLE:
                    st.state = AlertState.PENDING
                if st.state is AlertState.PENDING and st.streak >= self.consecutive:
                    if not self._review(cls, frame, st.best_box):
                        st.streak = 0          # vetoed: require a fresh run
                        continue
                    st.state = AlertState.ALARM
                    st.raised_at = t_seconds
                    alert = Alert(cls=cls, timestamp=t_seconds, wall_time=time.time(),
                                  confidence=st.best_conf, frames_to_confirm=st.streak,
                                  box=st.best_box)
                    raised.append(alert)
                    for sink in self.sinks:
                        sink(alert)
                elif st.state is AlertState.ALARM and t_seconds - st.raised_at >= self.cooldown_s:
                    # still burning after the cooldown: re-notify once, then reset the clock
                    st.raised_at = t_seconds
                    alert = Alert(cls=cls, timestamp=t_seconds, wall_time=time.time(),
                                  confidence=st.best_conf, frames_to_confirm=st.streak,
                                  box=st.best_box)
                    raised.append(alert)
                    for sink in self.sinks:
                        sink(alert)
            else:
                st.misses += 1
                if st.misses >= self.clear_after:
                    st.state = AlertState.IDLE
                    st.streak = 0
                    st.best_conf = 0.0
                    st.best_box = None
                elif st.state is AlertState.PENDING:
                    st.streak = 0       # a gap breaks an unconfirmed run
        return raised


# ---------------------------------------------------------------- sinks
def console_sink(alert: Alert) -> None:
    print(str(alert), flush=True)


def jsonl_sink(path) -> Callable[[Alert], None]:
    def _write(alert: Alert) -> None:
        with open(path, "a") as fh:
            fh.write(alert.as_json() + "\n")
    return _write


def webhook_sink(url: str, timeout: float = 5.0) -> Callable[[Alert], None]:
    def _post(alert: Alert) -> None:
        import urllib.request
        req = urllib.request.Request(url, data=alert.as_json().encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=timeout).close()
        except Exception as exc:                      # never let alerting kill the stream
            print(f"  webhook failed: {type(exc).__name__}: {exc}", flush=True)
    return _post


def build_sinks(console: bool = True, jsonl=None, webhook=None) -> list[Callable[[Alert], None]]:
    sinks: list[Callable[[Alert], None]] = []
    if console:
        sinks.append(console_sink)
    if jsonl:
        sinks.append(jsonl_sink(jsonl))
    if webhook:
        sinks.append(webhook_sink(webhook))
    return sinks
