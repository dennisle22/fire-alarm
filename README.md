# Fire & Smoke Detection

Detects fire and smoke in a video file, a camera, or an RTSP stream, and raises
an alarm only once a detection has held for several consecutive frames.

```bash
pip install -r requirements.txt

# weights and clips are not in the repo (too large) - see below
bash scripts/fetch_assets.sh

python -m firealarm.detect --source dataset/videos/factory3.mp4
python -m firealarm.detect --source 0 --model rfdetr_nano
python -m firealarm.detect --list-models
```

## Getting the weights and clips

The repo holds code only. Two archives live outside it:

| archive | size | unpack to |
|---|---|---|
| `fire_alarm_models.zip` | 505 MB | `models/` |
| `fire_alarm_videos.zip` | 127 MB | `dataset/videos/` |
| `fire_alarm_testset.zip` | 277 MB | `dataset/testset/` |

The test set is the 751 images every number in `val/results/` is measured on —
651 frames from our clips plus 100 D-Fire hard negatives. Its **labels are in
the repo** (`dataset/test_labels/`, 1,146 boxes, 133 empty), so the annotation
is reviewable without downloading the images.

Put the share links into `scripts/fetch_assets.sh` (or export `MODELS_URL` and
`VIDEOS_URL`) and run it. Verify with `python -m firealarm.detect --list-models`
— no row should say `[MISSING]`.

Training data (D-Fire, Indoor Fire Smoke) is **not redistributed** — D-Fire's
third-party images keep their own terms. Download the sources listed in
`dataset/REGISTRY.md`, then rebuild the splits:

```bash
python scripts/build_dataset.py --dfire /path/to/D-Fire     # v1: 17,142 / 4,285 / 751
python scripts/build_bigger_dataset.py                      # v2: + Indoor Fire Smoke
```

`scripts/` also holds the frame extractor and the auto-labeller used to build
the test set in the first place.

## Layout

```
firealarm/        the system        detect.py (CLI) · alerting.py · backends.py · registry.py
models/           every experiment  registry.yaml names them; weights alongside
dataset/          versioned data    current -> v2_dfire_plus; videos/ holds the clips
training/         .py + .ipynb      train_yolo · train_rfdetr · distill_yolo
val/              validation        val_yolo.py · val_rfdetr.py (shared metric in common.py)
tests/            unit tests        the alert state machine
```

## The alarm rule

A single frame with a box is not an alarm. The defaults come from measurement,
not taste:

| knob | default | why |
|---|---|---|
| `--conf` | **0.40** (per model) | the vest false positive sets the floor: it scores 0.27–0.33 on the default model, real fire 0.45+ |
| `--consecutive` | **3** | detectors flicker; three frames in a row is a real event |
| `--clear-after` | 5 | quiet frames before the alarm drops |
| `--cooldown` | 30 s | hold the alarm without re-notifying every frame |

Classes are tracked independently, so smoke can alarm while fire has not.
Alerts go to the console, and optionally to `--jsonl FILE` or `--webhook URL`.

## Models

`--model` takes a registry name or a path. `python -m firealarm.detect --list-models`

| name | test mAP50 | notes |
|---|---|---|
| `yolo11s_distilled` | 0.3965 | **default.** 9.4M params, distilled from the yolo11x teacher |
| `rfdetr_nano` | **0.4911** | best mAP; slower, needs the `rfdetr` package |
| `yolo11s_bigger_data` | 0.4505 | best YOLO mAP but **not shippable** — see Known failure modes |
| `yolo11s_baseline` | 0.3089 | plain yolo11s on D-Fire |
| `yolo11x_teacher` | 0.6910 | third-party, 56.8M params. Auto-labelling and distillation teacher |
| `fireviewer_m` | — | third-party verifier: 0% false positives, weak on smoke |

All test numbers are the same held-out 751 frames (see `dataset/REGISTRY.md`).

## Validation

```bash
python val/val_yolo.py   --model yolo11s_distilled
python val/val_rfdetr.py --model rfdetr_nano
```

Both print two sections and write `val/results/<model>.json`:

**TEST SET** — mAP against labelled frames. Both families share one metric
implementation (`val/common.py`), which is the only way YOLO and RF-DETR
numbers are comparable.

**VIDEOS** — what actually decides deployability: detection **latency** after
the fire starts, **in-window recall**, and **false alarms** on the three
negative clips. mAP and this section disagree about severity because they
answer different questions — mAP punishes box geometry, the alarm only asks
"did it fire during the event".

## Training

Python scripts for unattended runs, notebooks for interactive work. Both forms
of all three live in `training/`.

```bash
python training/train_yolo.py    --model yolo11s --epochs 100
python training/train_rfdetr.py  --variant RFDETRNano --resolution 512
python training/distill_yolo.py  --teacher yolo11x_teacher --student yolo11s
```

Notes worth keeping: `close_mosaic=10` because mosaic mangles smoke shapes;
`degrees=0` because the cameras are fixed; RF-DETR resolution must be divisible
by 32 and it converges far more slowly than YOLO — judge it only after its
epochs. `distill_yolo.py --probe-teacher` validates the teacher before you
spend the GPU hours, because distillation cannot transfer what the teacher
lacks.

## Known failure modes

**More data made the vest confusion worse, not better.** `yolo11s_bigger_data`
has the best YOLO mAP (0.4505) and nearly doubles phone recall, but it scores a
collapsed worker's hi-vis vest as `fire` at **0.70–0.72**, sustained for 6+
seconds of `factory3`'s pre-ignition footage. No threshold separates that from
real fire, so it is excluded from deployment until retrained with hard
negatives. The extra indoor data added people to the training distribution
without teaching the person/fire distinction.

**Orange hi-vis vests read as fire** at 0.27–0.33 — 11 false alarms across 21
frames of `neg_factory.mp4`, all boxed on a collapsed worker's vest. The 0.40
threshold separates them cleanly today, but training data containing industrial
workwear is the real fix; D-Fire is outdoor wildfire imagery and contains
almost none.

**Phone / close-range footage is weak** — 2–28% recall versus 53–100% on fixed
CCTV. Fixed-camera deployments are close to usable; handheld is not.

**Thin smoulder smoke is missed** — `phone4` is 54 frames of it and every model
tried, including the auto-labeller, returns almost nothing.

## Tests

```bash
python tests/test_alerting.py        # or: python -m pytest tests/ -q
```
