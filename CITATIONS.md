# Sources

All URLs accessed between **5 and 10 December 2026**.

## Datasets

| source | used for | licence | URL | accessed |
|---|---|---|---|---|
| **D-Fire** (Venâncio et al.) | train/val, and 100 test negatives | CC0 on the compilation; third-party `PublicDataset*` images keep their own terms | https://github.com/gaia-solutions-on-demand/DFireDataset | 2026-12-06 |
| **Indoor Fire Smoke** (Putra) | train/val, dataset v2 | CC BY 4.0 | https://zenodo.org/records/15826133 | 2026-12-09 |
| FASDD (evaluated, not used) | candidate for next iteration | CC BY 4.0 | https://www.scidb.cn/detail?dataSetId=ce9c9400b44148e1b0a749f5c3eb0bda · DOI [10.57760/sciencedb.j00104.00103](https://doi.org/10.57760/sciencedb.j00104.00103) | 2026-12-09 |
| MS-FSDB (evaluated, not used) | weights are access-gated | — | https://github.com/XiaoyiHan6/MS-FSDB | 2026-12-09 |

D-Fire's upstream image providers, credited as its README requires:
HPWREN https://hpwren.ucsd.edu/ · FIgLib https://legacy-www.hpwren.ucsd.edu/FIgLib/ ·
Center for Wildfire Research, FESB http://wildfire.fesb.hr/ ·
FireNet https://github.com/arpit-jadon/FireNet-LightWeight-Network-for-Fire-Detection

## Pre-trained models

| model | used as | licence | URL | accessed |
|---|---|---|---|---|
| `leeyunjai/yolo11-firedetect` (YOLO11x) | auto-labeller, distillation teacher | AGPL-3.0 (inherited from Ultralytics; not declared upstream) | https://huggingface.co/leeyunjai/yolo11-firedetect | 2026-12-05 |
| `fireviewer/yolo11m-flame-smoke-resume-a100` | auto-label verifier | AGPL-3.0 | https://huggingface.co/fireviewer/yolo11m-flame-smoke-resume-a100 | 2026-12-05 |
| `yolo11s.pt`, `yolo11x.pt` (COCO) | training initialisation | AGPL-3.0 | https://github.com/ultralytics/ultralytics | 2026-12-06 |
| RF-DETR Nano (COCO) | training initialisation | Apache-2.0 | https://github.com/roboflow/rf-detr | 2026-12-07 |

Also evaluated and rejected during model selection: `rabahdev/fire-smoke-yolov8n`,
`Namdoji/fire-smoke-yolov8m`, `SalahALHaismawi/yolov26-fire-detection`,
`fireviewer/yolo11m-fire-smoke`, and `chris-setyawan/iFire`
(https://github.com/chris-setyawan/iFire/releases/tag/v1.0-weights, accessed 2026-12-05).

## Libraries

| library | version | licence | URL |
|---|---|---|---|
| Ultralytics | 8.4.227 | AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| RF-DETR | 1.13.0 | Apache-2.0 | https://github.com/roboflow/rf-detr |
| PyTorch | 2.5.1 | BSD-3 | https://pytorch.org |
| supervision | 0.32.3 | MIT | https://github.com/roboflow/supervision |
| pycocotools | 2.0.x | BSD-2 | https://github.com/cocodataset/cocoapi |
| OpenCV | 4.11 | Apache-2.0 | https://opencv.org |

## Literature consulted

Used to establish the realistic accuracy ceiling on D-Fire (≈0.80 mAP50) and to
judge self-reported model metrics.

- Venâncio et al., *An automatic fire detection system based on deep CNNs for
  low-power, resource-constrained devices*, Neural Computing and Applications,
  2022 — https://link.springer.com/article/10.1007/s00521-022-07467-z (2026-12-06)
- Venâncio et al., *A hybrid method for fire detection based on spatial and
  temporal patterns*, NCAA, 2023 — https://link.springer.com/article/10.1007/s00521-023-08260-2 (2026-12-06)
- *DSF-YOLO: Multi-Scale Fire and Smoke Detection Based on YOLO11*, Sensors,
  2026 (0.806 mAP50 on D-Fire) — https://www.mdpi.com/1424-8220/26/20/6506 (2026-12-05)
- *Lightweight Fire and Smoke Detection with YOLO11*, Fire, 2026 —
  https://doi.org/10.3390/fire9090386 (2026-12-05)
- Han et al., *Benchmarking Multi-Scene Fire and Smoke Detection* (MS-FSDB),
  arXiv:2410.16631 — https://arxiv.org/pdf/2410.16631 (2026-12-09)

## Licence note

Models trained from Ultralytics weights inherit **AGPL-3.0**. RF-DETR is
Apache-2.0. D-Fire's CC0 covers the compilation, not the third-party images
within it. Any commercial use should be reviewed against these terms.
