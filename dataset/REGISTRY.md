# Dataset versions

`current` is a symlink to whichever version the validators and training scripts
should use by default. Point it elsewhere to switch everything at once.

| version | train | val | test | contents |
|---|---|---|---|---|
| `v1_dfire` | 17,142 | 4,285 | 751 | D-Fire 80/20, minus 100 negatives donated to test |
| `v2_dfire_plus` → **current** | 21,142 | 5,285 | 751 | v1 plus Indoor Fire Smoke |

Classes are the same everywhere: **`0=smoke`, `1=fire`** (D-Fire's convention).

## The test split never changes

All 751 test images are the same in every version: **651 frames from our own 7
clips** plus **100 D-Fire hard negatives**. D-Fire and any added corpus go to
train/val only. That is deliberate — the test set measures transfer to the
deployment domain (indoor CCTV, handheld phone), so adding training-domain
images to it would hide exactly the gap we want to see.

Keep this invariant when adding a v3.

## Raw clips (`videos/`)

Seven positive clips with a reviewed fire/smoke timeline, and three negatives.
The timeline lives in `val/common.py:TIMELINE`; the negatives in `NEGATIVES`.

| clip | fire/smoke | note |
|---|---|---|
| factory1,2,3 | yes | fixed CCTV; factory3 also contains a worker collapse |
| phone1-3 | yes | handheld, close range |
| phone4 | smoke only | smoulder, no flame, dies at 27.0s |
| neg_factory | **none** | factory3's camera and collapse, no ignition |
| neg_room1,2 | **none** | indoor rooms, warm ceiling lighting |

`neg_factory` is the most informative file here: it isolates "responds to fire"
from "responds to this scene", and it is what exposed the hi-vis vest false
positive (orange vest read as fire at 0.27-0.33).

## Provenance and licensing

| source | licence | commercial |
|---|---|---|
| [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset) | CC0 on the compilation; third-party images keep their own terms | check `PublicDataset*` prefixes |
| [Indoor Fire Smoke](https://zenodo.org/records/15826133) (Zenodo 15826133) | CC BY 4.0 | yes, with attribution |
| our clips | internal | — |

How to download both and build `v1_dfire` / `v2_dfire_plus`: [DATA.md](../DATA.md).
