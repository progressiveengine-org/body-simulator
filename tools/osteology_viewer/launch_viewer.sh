#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Builds the C++26 procedural bone exporter, generates quantized local single-bone meshes,
# and serves the interactive 206-bone WebGL2 Osteology Inspector on http://127.0.0.1:8765.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
python3 tools/osteology_viewer/build_reference_atlas.py
if [ ! -f tools/osteology_viewer/data/osteology_full.bin ] || [ ! -f tools/osteology_viewer/data/osteology_regions.bin ]; then
  cmake -B build-viewer -G Ninja -DCMAKE_BUILD_TYPE=Release -DBS_EDITION=FULL -DBS_WITH_ENGINE=OFF -DBS_TESTS=OFF
  cmake --build build-viewer --target bs_osteology_exporter -j4
  ./build-viewer/bs_osteology_exporter tools/osteology_viewer/data
  rm -rf build-viewer
fi
echo "Open: http://127.0.0.1:8765/tools/osteology_viewer/index.html"
python3 -m http.server 8765 --bind 127.0.0.1
