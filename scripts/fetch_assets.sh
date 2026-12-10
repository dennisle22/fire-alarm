#!/usr/bin/env bash
# Download the weights, clips and test images that are too large for the repo.
#
# Google Drive serves a "confirm download" HTML page for files over ~100 MB, so
# plain curl silently fetches that page instead of the archive. gdown handles the
# confirm flow; this script installs it if missing, and verifies every download
# is really a zip before unpacking.
#
#   bash scripts/fetch_assets.sh                  # all three
#   bash scripts/fetch_assets.sh models testset   # just these
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS_URL="${MODELS_URL:-https://drive.google.com/file/d/1IuQFCOWOCIJ-2F2W2_QC9EMBu1IEzQF4/view?usp=sharing}"
VIDEOS_URL="${VIDEOS_URL:-https://drive.google.com/file/d/1IaDbCozgzgUhqqxjyLGjiRJ_cKicBhHn/view?usp=sharing}"
TESTSET_URL="${TESTSET_URL:-https://drive.google.com/file/d/15R1fsany43WKUzImEkpMJe_7JJ-1kyJW/view?usp=sharing}"

# NB: prefer the Python module. An unrelated binary also called `gdown` exists
# on some systems and does not understand --fuzzy.
need_gdown() {
  python3 -c "import gdown" 2>/dev/null && return 0
  echo "  installing gdown (needed for Google Drive downloads) ..."
  python3 -m pip install --quiet gdown || {
    echo "  ERROR: could not install gdown. Install it then re-run:"
    echo "         python3 -m pip install gdown"
    return 1
  }
}

gdown_get() {  # gdown_get <url> <out>
  # gdown >=5.2 parses share URLs by default and dropped --fuzzy; older
  # versions need it. Try the modern form first.
  python3 -m gdown -q -O "$2" "$1" 2>/dev/null \
    || python3 -m gdown --fuzzy -q -O "$2" "$1"
}

fetch() {  # fetch <name> <url> <dest-dir>
  local name="$1" url="$2" dest="$3" tmp
  [ -n "$url" ] || { echo "  $name: no URL set - skipping"; return 0; }
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' RETURN

  echo "  $name: downloading ..."
  if [[ "$url" == *drive.google.com* ]]; then
    need_gdown || return 1
    gdown_get "$url" "$tmp/a.zip"
  else
    curl -fsSL -o "$tmp/a.zip" "$url"
  fi

  # a Drive confirm page or an expired link arrives as HTML, not a zip
  if ! unzip -tq "$tmp/a.zip" >/dev/null 2>&1; then
    echo "  ERROR: $name did not download a valid zip ($(du -h "$tmp/a.zip" | cut -f1))."
    echo "         Check the link is shared as 'anyone with the link'."
    return 1
  fi

  mkdir -p "$dest"
  unzip -qo "$tmp/a.zip" -d "$dest"
  echo "  $name: unpacked -> $dest"
}

targets=("${@:-models videos testset}")
for t in ${targets[@]}; do
  case "$t" in
    models)  fetch models  "$MODELS_URL"  models ;;
    videos)  fetch videos  "$VIDEOS_URL"  dataset/videos ;;
    testset) fetch testset "$TESTSET_URL" dataset/testset ;;
    *) echo "  unknown target: $t (use models | videos | testset)" ;;
  esac
done

echo
echo "verify with:  python -m firealarm.detect --list-models"
