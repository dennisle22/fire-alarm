"""Named models, so nobody has to remember checkpoint paths.

models/registry.yaml lists every trained model with the settings it should run
at. `resolve("yolo11s_distilled")` hands back a ready ModelSpec; an explicit
path still works via `resolve("/some/best.pt")`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REGISTRY_PATH = Path(__file__).resolve().parent.parent / "models" / "registry.yaml"


@dataclass
class ModelSpec:
    name: str
    weights: Path
    backend: str = "auto"
    imgsz: int = 640
    conf: float = 0.40
    rf_variant: str = "RFDETRNano"
    rf_resolution: int = 512
    deploy: bool = True          # False = measured for the report, not for use
    notes: str = ""

    def build(self, device: str = "cpu"):
        from .backends import load_detector
        return load_detector(self.weights, self.backend, imgsz=self.imgsz,
                             device=device, rf_variant=self.rf_variant,
                             rf_resolution=self.rf_resolution)


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, ModelSpec]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    root = path.parent
    out: dict[str, ModelSpec] = {}
    for name, cfg in (raw.get("models") or {}).items():
        w = Path(cfg["weights"])
        out[name] = ModelSpec(
            name=name,
            weights=w if w.is_absolute() else (root / w),
            backend=cfg.get("backend", "auto"),
            imgsz=int(cfg.get("imgsz", 640)),
            conf=float(cfg.get("conf", 0.40)),
            rf_variant=cfg.get("rf_variant", "RFDETRNano"),
            rf_resolution=int(cfg.get("rf_resolution", 512)),
            deploy=bool(cfg.get("deploy", True)),
            notes=cfg.get("notes", ""),
        )
    return out


def resolve(name_or_path: str, registry: dict[str, ModelSpec] | None = None) -> ModelSpec:
    reg = load_registry() if registry is None else registry
    if name_or_path in reg:
        return reg[name_or_path]
    p = Path(name_or_path)
    if p.exists():
        return ModelSpec(name=p.stem, weights=p)
    known = ", ".join(sorted(reg)) or "(registry empty)"
    raise SystemExit(f"unknown model {name_or_path!r}\n  registered: {known}\n"
                     f"  or pass a path to a .pt / .pth file")


def describe() -> str:
    reg = load_registry()
    if not reg:
        return "no models registered"
    w = max(len(n) for n in reg)
    lines = [f"{'name'.ljust(w)}  backend  imgsz  conf  notes"]
    for n, s in sorted(reg.items()):
        ok = "" if s.weights.exists() else "  [MISSING]"
        ok += "" if s.deploy else "  [NOT FOR DEPLOYMENT]"
        lines.append(f"{n.ljust(w)}  {s.backend:<7}  {s.imgsz:<5}  {s.conf:<4}  {s.notes}{ok}")
    return "\n".join(lines)
