# Training data: download, prepare, train

This page takes you from a fresh clone to a running training job. You only need
it for **training**. Running the detector or the validators needs just
`bash scripts/fetch_assets.sh` (see [README](README.md)).

## The short version

Run these from the repo root:

```bash
pip install -r requirements-train.txt          # once
bash scripts/fetch_assets.sh testset           # the 751-image test split (277 MB)
bash scripts/fetch_training_data.sh            # Indoor Fire Smoke (200 MB) + D-Fire instructions
#   -> download D-Fire in your browser (link is printed), then:
bash scripts/fetch_training_data.sh ~/Downloads/<D-Fire zip>.zip
python scripts/build_dataset.py                # D-Fire          -> dataset/v1_dfire
python scripts/build_bigger_dataset.py         # + Indoor (opt.) -> dataset/v2_dfire_plus
python training/train_yolo.py --model yolo11s --epochs 100
```

Every training script reads `dataset/current` by default. The build scripts
point it at whatever they just built, so you never pass a path unless you want
to.

---

## Step 1: Download

Two public datasets go into the `downloads/` folder. Git ignores it, so nothing
there is committed.

| dataset | needed for | size | how |
|---|---|---|---|
| **D-Fire** | everything (v1) | ~3 GB | browser (OneDrive blocks scripts) |
| **Indoor Fire Smoke** | v2 only | 200 MB | automatic |
| test split | everything | 277 MB | `bash scripts/fetch_assets.sh testset` |

**Indoor Fire Smoke** downloads and unpacks automatically, with an md5 check:

```bash
bash scripts/fetch_training_data.sh
```

**D-Fire** you download yourself:

1. Open <https://1drv.ms/u/c/c0bd25b6b048b01d/EbLgD7bES4FDvUN37Grxn8QBF5gIBBc7YV2qklF08GCiBw>
   (the "D-Fire dataset (only images and labels)" link from the
   [D-Fire repo](https://github.com/gaia-solutions-on-demand/DFireDataset)) and click **Download**.
2. Give the zip to the same script. It unpacks it into `downloads/D-Fire`:
   ```bash
   bash scripts/fetch_training_data.sh ~/Downloads/<the zip>.zip
   ```

When both are ready the script prints `D-Fire: ready` and the next command.
You should end up with:

```
downloads/
  D-Fire/                  train/ and test/, each with images/ and labels/
                           (one extra wrapper folder from the zip is fine)
  Indoor Fire Smoke/       train/ valid/ test/, each with images/ and labels/
```

> Already have the data somewhere else? Skip this step and pass the folders in
> step 2 instead: `--dfire /path/to/D-Fire`, `--indoor "/path/to/Indoor Fire Smoke"`.

## Step 2: Build the dataset

```bash
python scripts/build_dataset.py            # v1: D-Fire
python scripts/build_bigger_dataset.py     # v2: v1 + Indoor Fire Smoke (optional, run after v1)
```

The scripts:

- **Split D-Fire 80/20** into train/val with a fixed seed, so the split is the
  same every time.
- **Copy the test split as-is** from `dataset/testset`. It is the same 751
  images every number in this repo was measured on. Its 100 D-Fire negatives
  are kept out of train/val.
- **Fix the class order.** Everything ends up as **`0 = smoke, 1 = fire`**.
  Indoor Fire Smoke uses the opposite order, so its labels are flipped.
- **Hard-link the images** instead of copying them, so the build costs almost
  no disk space. This needs `downloads/` and `dataset/` on the same disk;
  otherwise the scripts copy.
- **Point `dataset/current`** at the result.

You should see:

| version | train | val | test |
|---|---|---|---|
| `dataset/v1_dfire` | 17,142 | 4,285 | 751 |
| `dataset/v2_dfire_plus` | 21,142 | 5,285 | 751 |

## Step 3: Train

```bash
python training/train_yolo.py    --model yolo11s --epochs 100
python training/distill_yolo.py  --teacher yolo11x_teacher --student yolo11s
python training/train_rfdetr.py  --variant RFDETRNano --resolution 512
```

Runs and checkpoints go to `training/runs/`. Each script prints a
`validate with: ...` line at the end.

### Choosing the data

| I want to... | do this |
|---|---|
| train on the last dataset I built | nothing - `dataset/current` is used |
| switch between v1 and v2 for everything | `ln -sfn v1_dfire dataset/current` (or `v2_dfire_plus`) |
| use a dataset for one run only | pass `--data` (see below) |

`--data` takes **a different thing per script**:

| script | `--data` expects | example |
|---|---|---|
| `train_yolo.py`, `distill_yolo.py` | the **data.yaml** file | `--data dataset/v1_dfire/data.yaml` |
| `train_rfdetr.py` | the **folder** holding train/ val/ test/ | `--data dataset/v1_dfire` |

`train_rfdetr.py` first converts the dataset to COCO format in
`dataset/_coco_cache` (change it with `--coco-dir`).

### Hardware flags

| flag | default | notes |
|---|---|---|
| `--device` | `auto` | picks CUDA, then Apple MPS, then CPU. Force with `cpu`, `mps`, or a GPU: `0` (YOLO) / `cuda` (RF-DETR) |
| `--batch` (`--batch-size` for RF-DETR) | 16 | lower it if you run out of memory (8 for 16 GB unified memory) |
| `--fraction` (`train_yolo.py` only) | 1.0 | e.g. `0.1` for a quick trial run on 10% of train |

A GPU is effectively required: on CPU one YOLO epoch over v1 takes hours.

### Before a distillation run

Check the teacher on your data first. It takes a few minutes and tells you if
the run is worth it:

```bash
python training/distill_yolo.py --teacher yolo11x_teacher --probe-teacher
```

The teacher numbers its classes `{0: Fire, 1: Smoke}`, the reverse of ours.
The probe scores it through the project's detector wrapper, which matches
classes by name, so the number it prints is real.

---

## Using your own data

Any YOLO-format dataset works. It needs:

```
my_data/
  data.yaml
  train/images/*.jpg   train/labels/*.txt
  val/images/*.jpg     val/labels/*.txt
  test/images/*.jpg    test/labels/*.txt     # optional for YOLO, used by RF-DETR
```

```yaml
# my_data/data.yaml
path: /absolute/path/to/my_data
train: train/images
val: val/images
test: test/images
nc: 2
names: ['smoke', 'fire']     # this order - 0 = smoke, 1 = fire
```

Then `--data my_data/data.yaml` (YOLO, distillation) or `--data my_data`
(RF-DETR), or `ln -sfn /path/to/my_data dataset/current`.

**Check your class order.** If your labels say `0 = fire`, every model will
learn fire as smoke and nothing will crash. Look at a few label files against
their images before training.

## Troubleshooting

| message | fix |
|---|---|
| `no training data at .../dataset/current` | run step 2, or pass `--data` |
| `could not find train/images and test/images under downloads/D-Fire` | the zip unpacked somewhere unexpected; pass `--dfire` the folder that directly contains `train/` and `test/` |
| `no test images in dataset/testset/images` | `bash scripts/fetch_assets.sh testset` |
| `no v1 dataset at dataset/v1_dfire` | run `build_dataset.py` before `build_bigger_dataset.py` |
| `WARNING: N test negatives not found in D-Fire` | your D-Fire copy differs from the one the test set was made from; training still works, but the 100 test negatives may not be excluded from train |
| `downloads/indoor_fire_smoke.zip is corrupt (md5 mismatch)` | delete `downloads/indoor_fire_smoke.zip` and re-run |
| `certificate verify failed` while downloading | a company firewall is inspecting HTTPS; use a VPN/other network, or install its CA certificate |
| `NOTE: dataset/current is a real folder, not a link` | you made `dataset/current` by hand; delete or rename it so the scripts can manage it |

## Licences

- **D-Fire**: CC0 for the collection. Images whose names start with
  `PublicDataset` come from third parties (HPWREN, FESB, FireNet) and keep
  their own terms; check them before any commercial use.
- **Indoor Fire Smoke** ([Zenodo 15826133](https://zenodo.org/records/15826133)):
  CC BY 4.0. Credit the author if you use it.

Neither is redistributed in this repo; see [dataset/REGISTRY.md](dataset/REGISTRY.md).
