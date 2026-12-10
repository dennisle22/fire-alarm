"""Second-opinion layer: ask a vision LLM to confirm an alarm before it fires.

The detector's worst false positive on our footage is a worker's orange hi-vis
vest read as `fire` at up to 0.72 - no confidence threshold separates it. A
vision model looking at the same frame has no trouble telling a person in a
safety vest from a fire, so it is used as a veto on the alarm, not as a detector.

Cost and latency are kept sane by construction: the LLM is called ONLY at the
moment the frame-based rule would raise an alarm (a handful of calls per hour,
not per frame).

Fail-open by design. If the API errors, times out, or returns something
unparseable, the alarm is RAISED. A fire alarm must not be silenced because a
network call failed.

    export OPENAI_API_KEY=sk-...
    python -m firealarm.detect --source cam.mp4 --use-llm
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

PROMPT = """You are the verification stage of an industrial fire alarm.

A detector has flagged possible {cls} in this frame. The red box marks what it
flagged. Decide whether a REAL fire or REAL smoke is present.

Known false positives in this setting:
- orange/yellow hi-vis safety vests and workwear on people
- warm ceiling lights, lamps, sunlight on glossy concrete
- orange machinery, traffic cones, signage

Reply with JSON only:
{{"verdict": "confirm" | "reject", "what": "<what you actually see>", "confidence": 0.0-1.0}}

"confirm" means visible flame or smoke. "reject" means anything else."""


@dataclass
class LLMReviewer:
    """Callable veto used by AlertTracker. Returns (approved, reason)."""
    model: str = "gpt-4o-mini"
    api_key: str | None = None
    max_side: int = 768           # downscale before upload: cost and latency
    timeout: float = 20.0
    fail_open: bool = True
    stats: dict = field(default_factory=lambda: {"calls": 0, "confirmed": 0,
                                                 "rejected": 0, "errors": 0})

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise SystemExit("--use-llm needs OPENAI_API_KEY in the environment")
        try:
            from openai import OpenAI
        except ImportError:
            raise SystemExit("--use-llm needs the openai package: pip install openai")
        self._client = OpenAI(api_key=self.api_key, timeout=self.timeout)

    def _encode(self, frame: np.ndarray, box) -> str:
        img = frame.copy()
        if box is not None:
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        h, w = img.shape[:2]
        if max(h, w) > self.max_side:
            s = self.max_side / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        return base64.b64encode(buf.tobytes()).decode()

    def __call__(self, frame: np.ndarray, cls: str, box=None) -> tuple[bool, str]:
        if frame is None:
            return True, "no frame to review"
        self.stats["calls"] += 1
        try:
            b64 = self._encode(frame, box)
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPT.format(cls=cls)},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]}],
                max_tokens=150,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
            approved = str(data.get("verdict", "confirm")).lower() != "reject"
            what = str(data.get("what", ""))[:120]
            conf = data.get("confidence")
            self.stats["confirmed" if approved else "rejected"] += 1
            return approved, f"{'confirm' if approved else 'REJECT'}: {what} (llm conf {conf})"
        except Exception as exc:
            self.stats["errors"] += 1
            msg = f"llm review failed ({type(exc).__name__}: {str(exc)[:80]})"
            return (True, msg + " - alarm raised anyway") if self.fail_open else (False, msg)

    def summary(self) -> str:
        s = self.stats
        return (f"llm review: {s['calls']} calls, {s['confirmed']} confirmed, "
                f"{s['rejected']} rejected, {s['errors']} errors")
