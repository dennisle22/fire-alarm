# Models

Weights are **not in the repo** — they total ~540 MB and three files exceed
GitHub's 100 MB limit. `registry.yaml` is tracked; the `.pt` / `.pth` files are
downloaded separately.

## Getting the weights

Download the archive and unpack it here, so paths match `registry.yaml`:

```bash
# from the fire_alarm/ directory
bash scripts/fetch_assets.sh            # or unzip manually into models/
python -m firealarm.detect --list-models   # verify: no [MISSING] rows
```

Expected layout:

```
models/
├── registry.yaml
├── 00_teacher_yolo11x/best.pt           109 MB   third-party, distillation teacher
├── 01_yolo11s_baseline/best.pt           54 MB
├── 02_rfdetr_nano_512/best_ema.pth      116 MB
├── 03_yolo11s_distilled/best.pt          18 MB
├── 04_yolo11s_bigger_data/best.pt        54 MB   NOT FOR DEPLOYMENT (see registry notes)
└── reference/yolo11m_fireviewer_a100.pt 192 MB   third-party verifier
```

## Licensing

Models trained with Ultralytics YOLO inherit **AGPL-3.0**. The two third-party
checkpoints (`00_teacher_yolo11x`, `reference/`) carry their upstream terms.
RF-DETR is Apache-2.0. Check before any commercial use.
