"""One detection interface over the two model families used in this project.

YOLO (.pt, ultralytics) and RF-DETR (.pth, rfdetr) differ in how they are loaded,
what they accept as input and how they number their classes. Everything below
hides that: `load_detector(...)` returns an object with `.names` and
`.detect(frame_or_path, conf) -> Detection`, with class ids already normalised
to the canonical order (0=smoke, 1=fire) regardless of what the checkpoint used.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# canonical class order for the whole system
CLASSES = ("smoke", "fire")

# checkpoints in the wild spell these a few different ways
ALIAS = {
    "fire": "fire", "flame": "fire", "flames": "fire", "feu": "fire", "火": "fire",
    "smoke": "smoke", "smoking": "smoke", "fumee": "smoke", "fumée": "smoke", "烟": "smoke",
}


def canon(name) -> str:
    return ALIAS.get(str(name).strip().lower(), str(name).strip().lower())


@dataclass
class Detection:
    """Boxes for one frame, in canonical class order."""
    xyxy: np.ndarray            # (N, 4) float, pixel coords
    class_id: np.ndarray        # (N,) int, index into CLASSES
    confidence: np.ndarray      # (N,) float

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    @classmethod
    def empty(cls) -> "Detection":
        return cls(np.zeros((0, 4), float), np.zeros((0,), int), np.zeros((0,), float))

    def filter(self, mask: np.ndarray) -> "Detection":
        return Detection(self.xyxy[mask], self.class_id[mask], self.confidence[mask])

    def of_class(self, name: str) -> "Detection":
        return self.filter(self.class_id == CLASSES.index(name))

    @property
    def max_conf(self) -> float:
        return float(self.confidence.max()) if len(self) else 0.0


class _Base:
    names: Sequence[str]

    def _remap(self, ids: np.ndarray) -> np.ndarray:
        """model class index -> canonical index, -1 when the class is unknown."""
        table = {i: (CLASSES.index(canon(n)) if canon(n) in CLASSES else -1)
                 for i, n in enumerate(self.names)}
        return np.array([table.get(int(i), -1) for i in ids], int)


class YoloBackend(_Base):
    def __init__(self, weights: Path, imgsz: int = 640, device: str = "cpu"):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.names = [self.model.names[i] for i in sorted(self.model.names)]
        self.imgsz, self.device = imgsz, device

    def detect(self, frame, conf: float) -> Detection:
        # ultralytics takes BGR arrays natively, which is what OpenCV gives us
        src = str(frame) if isinstance(frame, Path) else frame
        r = self.model.predict(src, imgsz=self.imgsz, conf=conf,
                               device=self.device, verbose=False)[0]
        if not len(r.boxes):
            return Detection.empty()
        ids = self._remap(r.boxes.cls.cpu().numpy().astype(int))
        keep = ids >= 0
        return Detection(r.boxes.xyxy.cpu().numpy()[keep], ids[keep],
                         r.boxes.conf.cpu().numpy()[keep])


class RFDetrBackend(_Base):
    def __init__(self, weights: Path, variant: str = "RFDETRNano",
                 resolution: int = 512, device: str = "cpu"):
        import torch

        # RF-DETR is silently WRONG on Apple MPS: it does not crash, it returns
        # near-zero confidences for everything (max ~0.07 where CPU gives ~0.84).
        # Measured on macOS 14.5 / torch 2.5.1. Force CPU rather than hand back
        # numbers that look like an untrained model.
        if str(device) == "mps" or (device == "auto" and torch.backends.mps.is_available()):
            print("  note: RF-DETR is unreliable on MPS - running on CPU instead")
            device = "cpu"
        if device == "cpu" and torch.backends.mps.is_available():
            torch.backends.mps.is_available = lambda: False      # keep rfdetr off MPS
            torch.backends.mps.is_built = lambda: False
        import rfdetr
        self.model = getattr(rfdetr, variant).from_checkpoint(str(weights), resolution=resolution)
        ck = torch.load(str(weights), map_location="cpu", weights_only=False)
        args = ck.get("args")
        args = vars(args) if hasattr(args, "__dict__") else (args or {})
        self.names = list(args.get("class_names") or CLASSES)
        self._offset = None      # COCO exports are 1-based, some heads are 0-based

    def detect(self, frame, conf: float) -> Detection:
        from PIL import Image
        if isinstance(frame, np.ndarray):
            frame = Image.fromarray(frame[:, :, ::-1])      # BGR -> RGB
        elif isinstance(frame, Path):
            frame = str(frame)
        d = self.model.predict(frame, threshold=conf)
        if d is None or len(d) == 0:
            return Detection.empty()
        raw = np.asarray(d.class_id, int)
        if self._offset is None:
            self._offset = 1 if int(raw.max()) >= len(self.names) else 0
        ids = self._remap(raw - self._offset)
        keep = ids >= 0
        return Detection(np.asarray(d.xyxy, float)[keep], ids[keep],
                         np.asarray(d.confidence, float)[keep])


def load_detector(weights: Path | str, backend: str = "auto", *, imgsz: int = 640,
                  device: str = "cpu", rf_variant: str = "RFDETRNano",
                  rf_resolution: int = 512):
    """Build the right backend for a checkpoint. `auto` decides by file extension."""
    weights = Path(weights)
    if not weights.exists():
        raise FileNotFoundError(weights)
    if backend == "auto":
        backend = "rfdetr" if weights.suffix.lower() == ".pth" else "yolo"
    if backend == "yolo":
        return YoloBackend(weights, imgsz=imgsz, device=device)
    if backend == "rfdetr":
        return RFDetrBackend(weights, variant=rf_variant, resolution=rf_resolution, device=device)
    raise ValueError(f"unknown backend {backend!r}")
