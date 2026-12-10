# Model comparison

Same test set (751 images), same clips, COCOeval `max_dets=300`.
Each model runs at its own registry `conf`.

## Test set

| model | backend | conf | mAP50 | AP50 smoke | AP50 fire | P | R |
|---|---|---|---|---|---|---|---|
| `rfdetr_nano` | rfdetr | 0.4 | **0.4915** | 0.4533 | 0.5298 | 0.810 | 0.345 |
| `yolo11s_bigger_data` | yolo | 0.45 | **0.4505** | 0.4231 | 0.4779 | 0.792 | 0.226 |
| `yolo11s_distilled` | yolo | 0.4 | **0.3965** | 0.3997 | 0.3934 | 0.864 | 0.182 |
| `yolo11s_baseline` | yolo | 0.4 | **0.3088** | 0.3571 | 0.2605 | 0.840 | 0.092 |

## Alarms on the 7 positive clips

| model | clips alarmed | median latency | worst latency | early alarms |
|---|---|---|---|---|
| `rfdetr_nano` | **7/7** | 3.0s | 94.01s | 0 |
| `yolo11s_bigger_data` | **6/7** | 11.0s | 33.01s | 16 |
| `yolo11s_distilled` | **6/7** | 11.0s | 23.0s | 0 |
| `yolo11s_baseline` | **5/7** | 5.5s | 65.01s | 0 |

## False alarms on the 3 negative clips (68 frames)

| model | false alarms | rate | max conf |
|---|---|---|---|
| `yolo11s_bigger_data` | 1/68 | 1.5% | 0.52 |
| `yolo11s_distilled` | 2/68 | 2.9% | 0.802 |
| `yolo11s_baseline` | 0/68 | 0.0% | - |
| `rfdetr_nano` | 1/68 | 1.5% | 0.55 |

## Per-clip alarm time (seconds after onset)

| model | factory1 | factory2 | factory3 | phone1 | phone2 | phone3 | phone4 |
|---|---|---|---|---|---|---|---|
| `yolo11s_bigger_data` | +2.0 | +5.0 | -6.0 | +11.5 | +11.0 | +33.0 | never |
| `yolo11s_distilled` | +3.5 | +4.5 | +1.0 | +11.0 | +23.0 | +16.0 | never |
| `yolo11s_baseline` | +3.5 | +5.5 | +1.0 | +28.0 | never | +65.0 | never |
| `rfdetr_nano` | +3.0 | +4.0 | +1.0 | +1.0 | +3.0 | +94.0 | +18.5 |
