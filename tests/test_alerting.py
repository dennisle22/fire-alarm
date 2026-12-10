"""The alert state machine is the one piece of real logic in the system, so it
gets tests. Run: python -m pytest tests/ -q   (or: python tests/test_alerting.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from firealarm.alerting import AlertState, AlertTracker          # noqa: E402
from firealarm.backends import CLASSES, Detection                # noqa: E402


def det(cls="fire", conf=0.9):
    return Detection(np.array([[10, 10, 50, 50]], float),
                     np.array([CLASSES.index(cls)]), np.array([conf]))


def test_single_frame_does_not_alarm():
    t = AlertTracker(consecutive=3)
    assert t.update(det(), 0.0) == []
    assert t.state("fire") is AlertState.PENDING


def test_alarms_on_third_consecutive_frame():
    t = AlertTracker(consecutive=3)
    assert t.update(det(), 0.0) == []
    assert t.update(det(), 0.5) == []
    alerts = t.update(det(), 1.0)
    assert len(alerts) == 1 and alerts[0].cls == "fire"
    assert t.state("fire") is AlertState.ALARM


def test_low_confidence_is_ignored():
    """The hi-vis vest false positive sits at 0.27-0.33; the default is 0.40."""
    t = AlertTracker(min_conf=0.40, consecutive=3)
    for i in range(10):
        assert t.update(det(conf=0.33), i) == []
    assert t.state("fire") is AlertState.IDLE


def test_gap_breaks_an_unconfirmed_run():
    t = AlertTracker(consecutive=3)
    t.update(det(), 0.0)
    t.update(det(), 0.5)
    t.update(Detection.empty(), 1.0)        # flicker
    assert t.update(det(), 1.5) == []       # streak restarted
    assert t.update(det(), 2.0) == []
    assert len(t.update(det(), 2.5)) == 1


def test_no_repeat_alert_inside_cooldown():
    t = AlertTracker(consecutive=1, cooldown_s=30)
    assert len(t.update(det(), 0.0)) == 1
    for i in range(1, 30):
        assert t.update(det(), i) == []
    assert len(t.update(det(), 31.0)) == 1   # re-notify after the cooldown


def test_clears_after_quiet_frames():
    t = AlertTracker(consecutive=1, clear_after=3)
    t.update(det(), 0.0)
    assert t.state("fire") is AlertState.ALARM
    for i in range(3):
        t.update(Detection.empty(), i + 1)
    assert t.state("fire") is AlertState.IDLE


def test_classes_are_independent():
    t = AlertTracker(consecutive=2)
    t.update(det("smoke"), 0.0)
    alerts = t.update(det("smoke"), 0.5)
    assert len(alerts) == 1 and alerts[0].cls == "smoke"
    assert t.state("fire") is AlertState.IDLE
    assert t.active == ["smoke"]



# ---- reviewer veto (the --use-llm layer), with a stub instead of the API ----
def test_reviewer_can_veto_an_alarm():
    t = AlertTracker(consecutive=2, reviewer=lambda f, c, b: (False, "stub: a vest"))
    t.update(det(), 0.0, frame="FRAME")
    assert t.update(det(), 0.5, frame="FRAME") == []     # vetoed
    assert t.state("fire") is AlertState.PENDING
    assert t.rejected == 1


def test_reviewer_approval_lets_the_alarm_through():
    t = AlertTracker(consecutive=2, reviewer=lambda f, c, b: (True, "stub: real fire"))
    t.update(det(), 0.0, frame="FRAME")
    assert len(t.update(det(), 0.5, frame="FRAME")) == 1
    assert t.rejected == 0


def test_reviewer_is_skipped_when_no_frame_is_given():
    """val/ and tests feed detections without frames; the veto must not block them."""
    calls = []
    t = AlertTracker(consecutive=1, reviewer=lambda f, c, b: calls.append(1) or (False, "x"))
    assert len(t.update(det(), 0.0)) == 1
    assert calls == []


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
                print(f"  PASS  {name}")
            except AssertionError as e:
                failed += 1
                print(f"  FAIL  {name}  {e}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
