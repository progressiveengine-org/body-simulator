#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Publishes the standalone Phase 2 interactive WebGL2 CT Osteology & Kinematics Viewer
# to a clean single-commit orphan `gh-pages` branch so `main` stays 100% binary-free while
# remote testers can open https://progressiveengine-org.github.io/body-simulator/ directly.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

FULL_BIN="tools/osteology_viewer/data/osteology_full.bin"
REG_BIN="tools/osteology_viewer/data/osteology_regions.bin"
IDX_FILE="tools/osteology_viewer/data/osteology_meshes_index.json"
ENT_FILE="tools/osteology_viewer/data/entheses_atlas.json"
ATLAS_FILE="research/osteology_206_reference_atlas.json"
HTML_FILE="tools/osteology_viewer/index.html"

if [[ ! -f "$FULL_BIN" || ! -f "$REG_BIN" || ! -f "$IDX_FILE" ]]; then
  echo "ERROR: Export viewer bundles first via bs_osteology_exporter." >&2
  exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/data"
SHORT_SHA="$(git rev-parse --short HEAD)"
sed "s/__BS_BUILD_SHA__/${SHORT_SHA}/g" "$HTML_FILE" > "$STAGE/index.html"
cp -r "tools/osteology_viewer/css" "$STAGE/css"
cp -r "tools/osteology_viewer/shaders" "$STAGE/shaders"
cp -r "tools/osteology_viewer/js" "$STAGE/js"
if [[ -f "$STAGE/js/renderer_and_loader.js" ]]; then
  sed -i "s/__BS_BUILD_SHA__/${SHORT_SHA}/g" "$STAGE/js/renderer_and_loader.js"
fi
cp "$ATLAS_FILE" "$STAGE/osteology_206_reference_atlas.json"
cp "$IDX_FILE" "$STAGE/data/osteology_meshes_index.json"
if [[ -f "$ENT_FILE" ]]; then
  cp "$ENT_FILE" "$STAGE/data/entheses_atlas.json"
fi
# Ship progressive split gzip bundles as `.bsz` (avoids CDN Content-Encoding double-gunzip!):
#   1) `osteology_full.bsz` (~20 MiB): FullSkeleton206 Quartet loads 3.2x faster at startup!
#   2) `osteology_regions.bsz` (~44 MiB): 51 isolated regional views loaded lazily on demand!
gzip -9 -c "$FULL_BIN" > "$STAGE/data/osteology_full.bsz"
gzip -9 -c "$REG_BIN"  > "$STAGE/data/osteology_regions.bsz"
touch "$STAGE/.nojekyll"

FULL_GZ="$(du -h "$STAGE/data/osteology_full.bsz" | awk '{print $1}')"
REG_GZ="$(du -h "$STAGE/data/osteology_regions.bsz" | awk '{print $1}')"
echo "[gh-pages] Staged standalone site (full=${FULL_GZ}, regions=${REG_GZ})"

REMOTE_URL="$(git remote get-url origin)"
if [[ -n "${GITHUB_TOKEN:-}" && -n "${GITHUB_REPOSITORY:-}" ]]; then
  REMOTE_URL="https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
fi
git -C "$STAGE" init -b gh-pages >/dev/null
git -C "$STAGE" config user.name "$(git config user.name || echo 'Body Simulator Bot')"
git -C "$STAGE" config user.email "$(git config user.email || echo 'noreply@progressiveengine.org')"
git -C "$STAGE" add -A
SHORT_SHA="$(git rev-parse --short HEAD)"
git -C "$STAGE" commit -m "Deploy Phase 2 CT osteology viewer (${SHORT_SHA})" >/dev/null
git -C "$STAGE" remote add origin "$REMOTE_URL"
git -C "$STAGE" -c http.postBuffer=524288000 -c http.version=HTTP/1.1 push --force origin gh-pages

echo "[gh-pages] Pushed clean single-commit gh-pages branch from ${SHORT_SHA}."
