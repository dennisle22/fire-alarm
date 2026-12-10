# Fire and Smoke Detection in Video — Assessment Report

**Task (a1):** detect fire and smoke in video, identify the segment in which they
occur, and raise an alarm suitable for a real deployment.

---

## 1. Data

**Evaluation set (ours, held out).** 7 clips with fire/smoke and 3 without,
provided for the assessment. I reviewed every clip frame-by-frame and recorded
the onset of smoke and of flame to 0.25 s, then sampled frames at **5 fps for
fixed CCTV** and **2 fps for handheld phone footage** (different motion rates).
That gives **651 frames**, auto-labelled with a public YOLO11x detector, verified
by a second model, and corrected by hand in Roboflow. Adding 100 fire-free
images from D-Fire gives a **751-image test set: 1,146 boxes, 133 images
deliberately empty** for false-alarm measurement.

**Training data (public).** D-Fire — 21,527 images, 26,557 boxes, and ~9,838
images with no fire or smoke. Its hard negatives and CCTV-like framing matter
more than raw size. A second version adds the Indoor Fire Smoke set (5,000
indoor images) to close an observed indoor/close-range gap.

| version | train | val | test |
|---|---|---|---|
| v1 (D-Fire) | 17,142 | 4,285 | 751 |
| v2 (+ Indoor Fire Smoke) | 21,142 | 5,285 | 751 |

**The test split never changes and never contains training-domain images.** It
measures transfer to the deployment domain, not a reshuffle of the training
distribution. Classes throughout: `0=smoke, 1=fire`.

## 2. Models and why

Published state of the art on D-Fire is ≈0.80 mAP50, and those papers release no
weights, so the practical choice was between architecture families. I trained
the **smallest viable variant of each**, because the system must keep up with a
live stream: **YOLO11s** (9.4 M params, CNN one-stage) and **RF-DETR Nano**
(@512, transformer set-prediction, no NMS, Apache-2.0). Taking one model from
each family makes the comparison about architecture rather than model size.

Two improvement experiments on the YOLO side: **distillation** from a YOLO11x
teacher, and **more data** (v2).

## 3. How it is measured

Detection alone is not an alarm. The system raises one only after **3
consecutive frames above the confidence threshold**, holds it for a 30 s
cooldown, and clears after 5 quiet frames. Three measurement layers:

1. **Test images** — mAP50 (COCOeval, `max_dets=300`), plus precision/recall at
   the operating confidence, plus an **image-level false-alarm rate** over the
   133 empty images.
2. **Videos** — alarm latency after onset, how many of the 7 clips alarm at all,
   and false alarms on the 3 fire-free clips (68 sampled frames).
3. **Cost** — FPS, latency, GPU utilisation, VRAM and RAM.

Both model families are scored by **one metric implementation**, which is the
only way the numbers are comparable.

## 4. Results

**Accuracy** (751 test images; each model at its own operating confidence):

| model | mAP50 | P | R | img false-alarm | clips alarmed | median latency |
|---|---|---|---|---|---|---|
| **rfdetr_nano** | **0.4915** | 0.810 | 0.345 | 4/133 (3.0%) | **7/7** | **3.0 s** |
| yolo11s_bigger_data | 0.4505 | 0.792 | 0.226 | 4/133 (3.0%) | 6/7 | 11.0 s |
| yolo11s_distilled | 0.3965 | 0.864 | 0.182 | **1/133 (0.8%)** | 6/7 | 11.0 s |
| yolo11s_baseline | 0.3088 | 0.840 | 0.092 | 2/133 (1.5%) | 5/7 | 5.5 s |

**Cost**, measured on **RTX 3060 12 GB / 20-core CPU / 31.8 GB RAM**
(1,448 frames: 746 test images + 702 video frames):

| model | FPS (avg) | FPS (p95) | latency | VRAM | RAM (ready) | GPU util |
|---|---|---|---|---|---|---|
| yolo11s_distilled | **67.7** | 42.5 | 14.8 ms | **292 MB** | 1,244 MB | 3.4% |
| rfdetr_nano | 25.2 | 16.5 | 39.7 ms | 358 MB | 1,451 MB | 9.4% |

Both clear 25 fps on a mid-range GPU; YOLO11s is **2.7× faster**.

On edge hardware the gap becomes decisive. **Jetson Orin NX**, same clips:

| model | inference FPS | with decode | GPU load | RAM above idle | power | energy/frame |
|---|---|---|---|---|---|---|
| yolo11s (all three variants) | 24.7–25.3 | **21.0–21.4** | 57–61% | ~0.9 GB | 10.6 W | **0.50 J** |
| rfdetr_nano | 6.8 | **6.4** | 42% | 1.0 GB | 10.4 W | 1.63 J |

**RF-DETR cannot run in real time on the Orin NX** — 6.4 fps end-to-end against
YOLO11s's 21. It also costs 3.3× the energy per frame at the same wall power,
because it takes far longer per frame. Peak chip temperature was ~45 °C for
both, so neither is thermally limited; the limit is throughput.

Validation ran on an Apple M2 Pro (CPU/MPS); the 3060 and Orin NX figures are
the ones to quote for deployment.

**Before / after improvement** (same architecture, same test set):

| | mAP50 | clips alarmed |
|---|---|---|
| baseline (D-Fire) | 0.3088 | 5/7 |
| + distillation | 0.3965 (+28%) | 6/7 |
| + more data (v2) | 0.4505 (+46%) | 6/7 |

More data beat distillation. Handheld recall roughly doubled (phone2: 2.2% →
35.5% of frames), confirming the gap was domain coverage, not model capacity.

## 5. Failure analysis

**False positives — a worker's orange hi-vis vest read as `fire`.** On a
fire-free clip from the same camera as `factory3`, the detector boxed a
collapsed worker's vest at 0.27–0.33 for 11 of 21 frames. The 0.40 threshold
plus 3-frame confirmation suppresses all of them. **But `yolo11s_bigger_data`
scores the same vest at 0.70–0.72** — above any usable threshold — and alarms
**6 seconds before ignition** on `factory3`. Despite the best YOLO mAP it is
marked `deploy: false`. The extra indoor data added people without teaching the
person/fire distinction. D-Fire is outdoor wildfire imagery and contains almost
no industrial workwear.

**False negatives — thin smoke.** `phone4` is 54 frames of smouldering paper
with no flame; every YOLO variant misses it entirely, and only RF-DETR alarms
(+18.5 s). `phone3` (distant thin smoke) is late for everything (+94 s for
RF-DETR). Smoke is also resolution-sensitive: the auto-labelling model
reproduces its own *fire* boxes at 640 px (AP50 0.82) far better than its own
*smoke* boxes (0.54).

## 6. Limitations and next steps

- **Small evaluation set.** 7 fire scenes at 2–5 fps; consecutive frames are
  near-duplicates, so treat per-image mAP as "works on these 7 scenes", n≈7.
- **The vest confusion is the blocking defect.** Fix: add hard negatives of
  industrial workwear — the 21 frames of `neg_factory` plus collected hi-vis
  footage — as empty-label images, and retrain v2. This should let the threshold
  drop back to 0.40 and recover ~2.5 points of recall.
- **Thin smoke needs targeted data**, not more general fire imagery. FASDD_CV
  (120k images, stratified near/far and indoor/outdoor, CC BY 4.0) is the next
  acquisition; training at 960 px should help smoke more than any dataset change.
- **Recall is low in absolute terms** (0.345 at conf 0.4). Both models are
  precise rather than sensitive, which suits an alarm where false alerts are
  expensive, but a second-stage verifier would allow a lower threshold. An
  optional vision-LLM confirmation layer is implemented (`--use-llm`) and is the
  natural answer to the vest case, which no threshold solves.
- **Recommendation depends on the target.** On a server GPU, `rfdetr_nano` —
  best accuracy, 7/7 clips, 25 fps is ample for CCTV. On the **Jetson Orin NX,
  `yolo11s_distilled` is the only viable option**: 21 fps end-to-end versus 6.4,
  at a third of the energy per frame. The accuracy cost of that choice is
  0.3965 vs 0.4915 mAP50 and one clip that never alarms (`phone4`), which is
  the trade I would accept for an edge alarm that keeps up with the stream.
