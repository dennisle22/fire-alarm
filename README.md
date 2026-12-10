# Fire & Smoke Detection

Detects fire and smoke in a video file, a camera, or an RTSP stream, and raises
an alarm only after a detection has held for several consecutive frames.

Report: [`REPORT.md`](REPORT.md) · Sources: [`CITATIONS.md`](CITATIONS.md) ·
Measured results: [`val/results/COMPARISON.md`](val/results/COMPARISON.md)

## Install

```bash
git clone https://github.com/dennisle22/fire-alarm.git
cd fire-alarm
pip install -r requirements.txt        # add -r requirements-train.txt to train
bash scripts/fetch_assets.sh           # 905 MB of weights, clips and test images
python -m firealarm.detect --list-models   # verify: no [MISSING] rows
```

Weights and images are not in the repo. `fetch_assets.sh` pulls three archives
(`models/` 505 MB, `dataset/videos/` 127 MB, `dataset/testset/` 277 MB); set
`MODELS_URL`, `VIDEOS_URL`, `TESTSET_URL` to use your own mirrors.

## Environment

| | used for | notes |
|---|---|---|
| RTX 3060 12 GB · 20-core CPU · 31.8 GB RAM | server-GPU FPS / VRAM / RAM | |
| Jetson Orin NX | **edge FPS, power, energy** | RF-DETR is not real-time here |
| Apple M2 Pro 16 GB (macOS 14.5) | accuracy validation | `torch<2.6` — 2.6+ aborts on MPS |
| Google Colab GPU | training | |

Python 3.11, PyTorch 2.5.1, Ultralytics 8.4.227, RF-DETR 1.13.0.
**RF-DETR runs on CPU or CUDA only** — it returns silently wrong results on
Apple MPS, so the code forces CPU there.

## Run

```bash
python -m firealarm.detect --source dataset/videos/factory3.mp4
python -m firealarm.detect --source 0 --no-show --jsonl alerts.jsonl
python -m firealarm.detect --source rtsp://cam/stream --webhook http://host/alert
python -m firealarm.detect --source clip.mp4 --model rfdetr_nano --save out.mp4
```

An alarm fires after `--consecutive` frames (3) above `--conf`, holds for
`--cooldown` seconds (30) without repeating, and clears after `--clear-after`
quiet frames (5). Smoke and fire are tracked independently. Alerts go to the
console, plus optional `--jsonl` / `--webhook`.

`--use-llm` (with `OPENAI_API_KEY`) asks a vision model to confirm an alarm
before it fires — called only on alarm, and fails *open* so an API error never
silences a fire.

## Reproducing the measurements

```bash
python val/val_yolo.py   --model yolo11s_distilled     # one YOLO model
python val/val_rfdetr.py --model rfdetr_nano           # RF-DETR
python val/run_all.py --exclude yolo11x_teacher fireviewer_m   # the report's table
```

Each writes `val/results/<model>.json`; `run_all.py` regenerates
`val/results/COMPARISON.md`. Both families share one metric implementation
(`val/common.py`) so the numbers are comparable. Defaults: COCOeval with
`max_dets=300`, `--metric-conf 0.001` for mAP, each model's registry `conf` as
the operating point.

Printed per model: test-set mAP50 and per-class AP, precision/recall at the
operating confidence, image-level false alarms over the 133 empty test images,
then per-clip alarm latency and false alarms on the 3 fire-free clips.

## Models

`--model` takes a registry name or a path (`python -m firealarm.detect --list-models`).

| name | test mAP50 | FPS 3060 | FPS Orin NX | notes |
|---|---|---|---|---|
| `rfdetr_nano` | **0.4915** | 25.2 | 6.4 | most accurate, alarms 7/7. **Not real-time on edge**; CPU/CUDA only |
| `yolo11s_bigger_data` | 0.4505 | — | 21.0–21.4 | **not for deployment** — reads a hi-vis vest as fire at 0.72 |
| `yolo11s_distilled` | 0.3965 | **67.7** | **21.0–21.4** | default; best choice on edge |
| `yolo11s_baseline` | 0.3088 | — | 21.0–21.4 | plain YOLO11s on D-Fire |

FPS "with decode" on Jetson Orin NX; YOLO11s draws 10.6 W at 0.50 J/frame,
RF-DETR 10.4 W at 1.63 J/frame.

`yolo11x_teacher` and `fireviewer_m` are third-party checkpoints used for
auto-labelling, not trained here.

## Training

Data is not redistributed. **[`DATA.md`](DATA.md) walks through downloading
it, building the splits and choosing which one training uses**; in short:

```bash
bash scripts/fetch_training_data.sh                       # Indoor + D-Fire (D-Fire via browser)
python scripts/build_dataset.py                           # v1: 17,142/4,285/751
python scripts/build_bigger_dataset.py                    # v2: + Indoor Fire Smoke

python training/train_yolo.py   --model yolo11s --epochs 100
python training/train_rfdetr.py --variant RFDETRNano --resolution 512
python training/distill_yolo.py --teacher yolo11x_teacher --student yolo11s
```

Training reads `dataset/current` (the build scripts point it at what they
built) unless you pass `--data`. Notebook versions of all three sit beside
them in `training/`.

## Layout

```
firealarm/     detect.py (CLI) · alerting.py · backends.py · registry.py · llm_review.py
models/        registry.yaml names every checkpoint; weights fetched separately
dataset/       REGISTRY.md (versions, licences) · test_labels/ · videos/ · testset/
scripts/       fetch_assets · extract frames · auto-label · build datasets
training/      train_yolo · train_rfdetr · distill_yolo   (.py and .ipynb each)
val/           val_yolo.py · val_rfdetr.py · run_all.py · common.py · results/
tests/         alert state machine
```

## Limitations

- **`yolo11s_bigger_data` is excluded** (`deploy: false`): best YOLO mAP, but it
  scores a hi-vis vest as `fire` at 0.70–0.72 and alarms before ignition.
- **Hi-vis vests can read as fire** on other models at 0.27–0.33; the 0.40
  threshold plus 3-frame confirmation filters them.
- **Handheld footage is weak**: 2–28% frame recall versus 53–100% on fixed CCTV.
- **Thin smoulder smoke is missed** by every YOLO variant (`phone4`).
- **Evaluation is 7 fire scenes** — treat per-image mAP accordingly.

## Tests

```bash
python tests/test_alerting.py        # or: python -m pytest tests/ -q
```
