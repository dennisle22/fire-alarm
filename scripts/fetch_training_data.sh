#!/usr/bin/env bash
# Get the two training datasets into downloads/ - see DATA.md for the walkthrough.
#
#   bash scripts/fetch_training_data.sh                    # Indoor + check D-Fire
#   bash scripts/fetch_training_data.sh ~/Downloads/D-Fire.zip   # also unzip D-Fire
#
# Indoor Fire Smoke (Zenodo, CC BY 4.0) downloads automatically.
# D-Fire is on OneDrive, which refuses scripted downloads: get the zip in a
# browser (link printed below), then pass its path to this script.
set -euo pipefail
cd "$(dirname "$0")/.."

DL=downloads
mkdir -p "$DL"

INDOOR_URL="https://zenodo.org/records/15826133/files/Indoor%20Fire%20Smoke.zip?download=1"
INDOOR_MD5="086fbc3b874139276097f4057bc45a3c"
INDOOR_DIR="$DL/Indoor Fire Smoke"
DFIRE_URL="https://1drv.ms/u/c/c0bd25b6b048b01d/EbLgD7bES4FDvUN37Grxn8QBF5gIBBc7YV2qklF08GCiBw"
DFIRE_DIR="$DL/D-Fire"

md5() { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }

# ---- 1. Indoor Fire Smoke -------------------------------------------------
if [ -d "$INDOOR_DIR/train/images" ]; then
  echo "Indoor Fire Smoke: already in $INDOOR_DIR"
else
  zip="$DL/indoor_fire_smoke.zip"
  if [ ! -f "$zip" ] || [ "$(md5 "$zip")" != "$INDOOR_MD5" ]; then
    echo "Indoor Fire Smoke: downloading 200 MB ..."
    curl -fL --progress-bar -o "$zip" "$INDOOR_URL"
  fi
  if [ "$(md5 "$zip")" != "$INDOOR_MD5" ]; then
    echo "ERROR: $zip is corrupt (md5 mismatch). Delete it and re-run." >&2
    exit 1
  fi
  unzip -q -o "$zip" -x '__MACOSX/*' '*.DS_Store' -d "$DL"
  echo "Indoor Fire Smoke: unpacked -> $INDOOR_DIR"
fi

# ---- 2. D-Fire ------------------------------------------------------------
if [ $# -ge 1 ]; then
  [ -f "$1" ] || { echo "ERROR: no such file: $1" >&2; exit 1; }
  unzip -tq "$1" >/dev/null || { echo "ERROR: $1 is not a valid zip" >&2; exit 1; }
  echo "D-Fire: unpacking $1 (about 3 GB, takes a minute) ..."
  mkdir -p "$DFIRE_DIR"
  unzip -q -o "$1" -d "$DFIRE_DIR"
  rm -rf "$DFIRE_DIR/__MACOSX"
fi

# build_dataset.py also accepts a single wrapper folder, so look one level down too
if compgen -G "$DFIRE_DIR/train/images" >/dev/null || compgen -G "$DFIRE_DIR/*/train/images" >/dev/null; then
  echo "D-Fire: ready in $DFIRE_DIR"
  echo
  echo "Next:  python scripts/build_dataset.py"
else
  cat <<EOF

D-Fire is not downloaded yet. OneDrive blocks scripts, so:
  1. Open this link in a browser and click Download (about 3 GB):
       $DFIRE_URL
  2. Run this script again with the zip's path:
       bash scripts/fetch_training_data.sh ~/Downloads/<the zip>.zip
EOF
fi
