# Results, demo and failure cases

Supporting document for the assessment report. Everything here is reproducible
from the repo — see "How to regenerate" at the end.

**Model under test:** `rfdetr_nano` (RF-DETR Nano @512), confidence 0.40,
alarm after 3 consecutive frames.
**Test set:** 751 images — 651 frames from our 7 clips plus 100 D-Fire hard
negatives; 1,146 boxes, 133 images with no annotation.

---

## 1. Demo — alarm system on all 7 positive clips

`docs/demo/*.mp4` — each clip run end to end through the alarm system, sampled at
2 fps, annotated with detections and a status banner (idle → pending → ALARM).
`docs/demo/alerts.jsonl` is the machine-readable record of every alarm raised.

| clip | onset | alarm raised | latency | confidence |
|---|---|---|---|---|
| factory1 | 2.0 s | 5.0 s fire · 6.5 s smoke | +3.0 s | 0.75 / 0.89 |
| factory2 | 0.0 s | 4.0 s smoke · 5.5 s fire | +4.0 s | 0.77 / 0.67 |
| factory3 | 11.5 s | 12.5 s fire + smoke | +1.0 s | 0.84 / 0.54 |
| phone1 | 0.0 s | 1.0 s fire | +1.0 s | 0.83 |
| phone2 | 0.0 s | 3.0 s fire | +3.0 s | 0.56 |
| phone3 | 0.0 s | 94.0 s fire | +94.0 s | 0.64 |
| phone4 | 0.0 s | 18.5 s smoke | +18.5 s | 0.82 |

**7 of 7 clips alarm. Median latency 3.0 s.** Five of the seven alarm within
4 seconds of onset. Two are slow, and both are thin-smoke cases (§3.1).

![Alarm latency](figures/alarm_latency.png)

The log also shows the cooldown working: `phone1` alarms at 1.0 s, then
re-notifies at 31.0 s after a 59-frame continuous run rather than alerting on
every frame in between.

**Zero false alarms.** On the three fire-free clips (68 sampled frames across
3 scenes), no model raises an alarm. Four isolated detection frames occur across
all four trained models, but none survives the 3-frame rule — including a pair at
0.80 confidence.

---

## 2. Failure cases, by scenario

Every disagreement between prediction and ground truth was classified and saved
as an annotated image in `docs/failure_cases/<category>/`
(**green = ground truth, orange = predicted fire, blue = predicted smoke**).

![Failure modes](figures/failure_modes.png)

| scenario | count | costs a detection? | costs a false alarm? |
|---|---|---|---|
| Missed entirely | 491 | **yes** | no |
| Missed this object | 124 | **yes** | no |
| Poor localisation | 118 | no — alarm still correct | no |
| Spurious extra box | 38 | no | no |
| False positive | 4 | no | **yes** (but see §2.4) |
| Wrong class | **0** | — | — |

The split matters: **mAP counts all six as errors, but only the first two cost
you the event, and only the fifth causes a false alert.** Localisation and
fragmentation errors still raise a correct, timely alarm.

### 2.1 Missed entirely — 491 instances

![Missed detections](figures/fc_missed.jpg)

Four representative cases. Three are genuinely hard: small early flames inside a
box (`phone3`), the first 1–2 seconds of ignition when the fire is a few dozen
pixels (`factory1`), and thin smoulder smoke that is barely visible to a human
(`phone4`). The fourth is not hard at all — `phone2` at t=18 s shows three large,
obvious flames and the model produced nothing above 0.40. See §4: most of these
are a threshold effect, not blindness.

Distribution is extremely uneven: **`phone3` alone accounts for 321 of the 491**.
It is distant, thin smoke against a bright concrete background.

### 2.2 Poor localisation — 118 instances

![Localisation disagreement](figures/fc_localisation.jpg)

The model finds the fire or smoke but draws a different box. Almost all of these
are **smoke**, where there is no crisp boundary — the model boxes the whole
plume, the annotation boxes a tighter core, and IoU lands below 0.5. One example
here fails at **IoU 0.47 against a 0.50 threshold**.

Two annotators would disagree on these boxes too. These are a measurement
artefact of a hard IoU cut, not a detection failure, and they do not affect the
alarm.

### 2.3 Spurious extra boxes — 38 instances

![Fragmentation](figures/fc_fragmentation.jpg)

The model splits one annotated fire into two or three boxes, or picks up a second
real flame region the annotation merged. No hallucination in any sampled case.

### 2.4 False positives — 4 instances, of which 3 are label errors

![False positives](figures/fc_false_positive.jpg)

Only **one** is a genuine false positive: distant haze on a hillside in a D-Fire
negative image, called smoke at 0.74 (top-left).

The other three are **missing annotations, not model errors**. The model detects
clearly burning material at 0.84–0.97 in frames whose label files are empty.

This is traceable: the test set has **33 empty-label frames, and they are exactly
the 33 frames the auto-labelling model returned nothing on** (factory1 3,
factory2 3, phone1 1, phone3 9, phone4 17). The auto-labeller's blind spot —
thin smoke — passed into the ground truth and was not caught during manual
review.

**Consequence: measured precision is understated.** The true false-positive count
is 1 in 133 empty images, not 4.

---

## 3. Where the remaining difficulty is

### 3.1 Thin smoke dominates every failure mode

`phone3` (distant thin smoke) and `phone4` (smoulder, no flame) between them
produce 344 of the 491 misses, both slow alarms, and 17 of the 33 label gaps.
Dense flame and dark smoke are handled well: `factory3` alarms in 1.0 s with
100% frame recall.

### 3.2 No class confusion

Zero `wrong_class` errors across 751 images. When the model finds something, it
names it correctly. Smoke and fire are not being mistaken for one another.

---

## 4. The recall problem is an operating point, not a capability

Taking 120 frames the model missed at conf 0.40 and re-running at lower
thresholds:

![Threshold recovery](figures/threshold_recovery.png)

| threshold | misses that become correct detections |
|---|---|
| 0.30 | 54% |
| 0.20 | 70% |
| 0.10 | 80% |
| **0.05** | **88%** |
| never detected at any conf ≥0.05 | **12%** |

**88% of missed detections are visible to the model and scored below the
threshold.** Only 12% are genuinely invisible.

That changes the improvement plan. Rather than collecting more data first, the
cheapest gains are:

1. **Lower the threshold and lean on temporal confirmation.** The 3-frame rule
   already suppresses isolated false detections — at conf 0.40 it absorbed every
   one of the four stray frames on the negative clips. A lower threshold with a
   longer confirmation window (say conf 0.20, 4–5 frames) should recover much of
   the 70% without raising the false-alarm rate.
2. **Re-label the 33 empty frames** so precision is measured honestly and the
   thin-smoke cases enter the training signal.
3. **Then** collect targeted thin-smoke data for the residual 12%.

---

## How to regenerate

```bash
# demo videos + alert log
for c in factory1 factory2 factory3 phone1 phone2 phone3 phone4; do
  python -m firealarm.detect --source dataset/videos/$c.mp4 --model rfdetr_nano \
    --fps 2 --no-show --save docs/demo/${c}_rfdetr.mp4 --jsonl docs/demo/alerts.jsonl
done

# failure-case images and summary.json
python scripts/failure_cases.py --model rfdetr_nano

# the measurement tables
python val/run_all.py --exclude yolo11x_teacher fireviewer_m
```

Device: RTX 3060 12 GB for FPS and memory; Apple M2 Pro for accuracy validation
(RF-DETR runs on CPU there). Full figures in the main report.
