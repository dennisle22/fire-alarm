#!/usr/bin/env bash
# Download the weights and clips that are too large for the repo.
# Set the two URLs below to your Drive share links (or any direct-download host).
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS_URL="${MODELS_URL:-}"      # archive containing models/
VIDEOS_URL="${VIDEOS_URL:-}"      # archive containing dataset/videos/
TESTSET_URL="${TESTSET_URL:-}"    # archive containing the 751 test images + labels

fetch() {  # fetch <url> <dest-dir>
  local url="$1" dest="$2" tmp
  [ -n "$url" ] || { echo "  no URL set for $dest - skipping"; return; }
  tmp=$(mktemp -d)
  echo "  downloading $dest ..."
  if command -v gdown >/dev/null && [[ "$url" == *drive.google.com* ]]; then
    gdown --fuzzy -O "$tmp/a.zip" "$url"
  else
    curl -sSL -o "$tmp/a.zip" "$url"
  fi
  mkdir -p "$dest"
  unzip -q -o "$tmp/a.zip" -d "$dest"
  rm -rf "$tmp"
}

fetch "$MODELS_URL" models
fetch "$VIDEOS_URL" dataset/videos
fetch "$TESTSET_URL" dataset/testset
echo "done. verify with: python -m firealarm.detect --list-models"
