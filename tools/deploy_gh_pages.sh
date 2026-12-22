#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Publishes the standalone Phase 2 interactive WebGL2 CT Osteology & Kinematics Viewer
# to a clean single-commit orphan `gh-pages` branch so `main` stays 100% binary-free while
# remote testers can open https://progressiveengine-org.github.io/body-simulator/ directly.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BIN_FILE="tools/osteology_viewer/data/osteology_meshes.bin"
IDX_FILE="tools/osteology_viewer/data/osteology_meshes_index.json"
ENT_FILE="tools/osteology_viewer/data/entheses_atlas.json"
ATLAS_FILE="research/osteology_206_reference_atlas.json"
HTML_FILE="tools/osteology_viewer/index.html"

if [[ ! -f "$BIN_FILE" || ! -f "$IDX_FILE" ]]; then
  echo "ERROR: Export viewer meshes first via bs_osteology_exporter." >&2
  exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/data"
cp "$HTML_FILE" "$STAGE/index.html"
cp "$ATLAS_FILE" "$STAGE/osteology_206_reference_atlas.json"
cp "$IDX_FILE" "$STAGE/data/osteology_meshes_index.json"
if [[ -f "$ENT_FILE" ]]; then
  cp "$ENT_FILE" "$STAGE/data/entheses_atlas.json"
fi
# Ship gzip-compressed binary as `.bsz` (~50% smaller download; avoids CDN Content-Encoding double-gunzip!)
gzip -9 -c "$BIN_FILE" > "$STAGE/data/osteology_meshes.bsz"
touch "$STAGE/.nojekyll"

GZ_SIZE="$(du -h "$STAGE/data/osteology_meshes.bsz" | awk '{print $1}')"
echo "[gh-pages] Staged standalone site (osteology_meshes.bsz = ${GZ_SIZE})"

REMOTE_URL="$(git remote get-url origin)"
git -C "$STAGE" init -b gh-pages >/dev/null
git -C "$STAGE" config user.name "$(git config user.name || echo 'Body Simulator Bot')"
git -C "$STAGE" config user.email "$(git config user.email || echo 'noreply@progressiveengine.org')"
git -C "$STAGE" add -A
SHORT_SHA="$(git rev-parse --short HEAD)"
git -C "$STAGE" commit -m "Deploy Phase 2 CT osteology viewer (${SHORT_SHA})" >/dev/null
git -C "$STAGE" remote add origin "$REMOTE_URL"
git -C "$STAGE" push --force origin gh-pages

echo "[gh-pages] Pushed clean single-commit gh-pages branch from ${SHORT_SHA}."
