# Measurement scripts

Every number in the two reports is produced by the scripts below. They live in
the repository rather than being copied here, so there is one authoritative
version:

**https://github.com/dennisle22/fire-alarm**

```bash
git clone https://github.com/dennisle22/fire-alarm.git
cd fire-alarm
pip install -r requirements.txt
bash scripts/fetch_assets.sh        # weights, clips and test images (905 MB)
```

## Which script produces which result

| Result in the reports | Command | Script |
|---|---|---|
| Accuracy + alarm tables (general report, Tables 2–3) | `python val/run_all.py --exclude yolo11x_teacher fireviewer_m` | `val/run_all.py` |
| One model only | `python val/val_yolo.py --model yolo11s_distilled` | `val/val_yolo.py` |
| One RF-DETR model | `python val/val_rfdetr.py --model rfdetr_nano` | `val/val_rfdetr.py` |
| Failure taxonomy + annotated evidence (failure report, Table 2, Figures 3–6) | `python scripts/failure_cases.py --model rfdetr_nano` | `scripts/failure_cases.py` |
| Demo clips + alarm log (failure report, Table 1) | see below | `firealarm/detect.py` |

```bash
# demo clips and the alarm log
for c in factory1 factory2 factory3 phone1 phone2 phone3 phone4; do
  python -m firealarm.detect --source dataset/videos/$c.mp4 \
    --model rfdetr_nano --fps 2 --no-show \
    --save docs/demo/${c}_rfdetr.mp4 --jsonl docs/demo/alerts.jsonl
done
```

## Key files

| path | role |
|---|---|
| `val/common.py` | **the metric itself** — shared by both validators |
| `val/run_all.py` | runs every registered model, writes `val/results/COMPARISON.md` |
| `val/val_yolo.py`, `val/val_rfdetr.py` | single-model validation per family |
| `scripts/failure_cases.py` | classifies each error into a named failure mode, saves evidence |
| `models/registry.yaml` | every model with its operating confidence and input size |
| `val/results/*.json` | raw output behind each reported number |

`val/common.py` is the file to read first. Both model families are scored
through it, which is what makes YOLO and RF-DETR numbers comparable — two
separate metric implementations would not be.

## How the metrics are defined

- **Ground truth:** 751 images — 651 frames from the 7 clips (auto-labelled with
  a public YOLO11x detector, cross-checked by a second model, then hand
  corrected) plus 100 fire-free D-Fire images. 1,146 boxes; 133 images
  intentionally empty.
- **mAP50:** COCOeval, **IoU 0.50**, `max_dets=300`, detections collected at
  `--metric-conf 0.001` so the whole precision-recall curve is integrated.
- **Precision / recall:** greedy matching at **IoU 0.50**, evaluated at each
  model's **operating confidence** (0.40; 0.45 for `yolo11s_bigger_data`) rather
  than at the mAP sweep threshold, because that is the point the system runs at.
- **Image-level false alarms:** share of the 133 empty images producing any
  detection at the operating confidence.
- **Alarm metrics:** an alarm requires **3 consecutive frames** above the
  threshold; latency is measured from the reviewed onset of each clip; the alarm
  is held through a 30 s cooldown and cleared after 5 quiet frames. Fire and
  smoke are tracked independently.
