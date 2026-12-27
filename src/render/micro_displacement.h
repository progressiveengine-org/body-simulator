// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT2: Real 3D Geometric Micro-Displacement & Silhouette Subdivision (`bs_core`).
 *
 * Offline studio / path-tracing geometric detail upgrade for `Skin_HeadFace` (strictly skipped on
 * live WebGL2 `morph=1` export!):
 *   1. Watertight 1-level midpoint 4x subdivision (~4x triangle resolution on nose, eyelids, lips & ears).
 *   2. Real 3D geometric vertex displacement sampled directly from the 1536px `ProceduralSkinMapPack`:
 *      - Sculpted 3D Cupid's-bow lip white-roll border ridge (+0.38 mm silhouette catchlight!)
 *      - Real 3D carved nasolabial, glabellar, crow's-feet, scar & 90y cutis rhomboidalis furrows
 *      - Smooth recomputed area-weighted vertex normals so ray-traced micro-shadows match 3D depth!
 */
#pragma once

#include <cstddef>

#include "anatomy/skeleton_mesh.h"
#include "render/procedural_skin_maps.h"

namespace bs::render {

struct MicroDisplacementOptions {
  bool subdivide_head_4x = true;
  float max_disp_mm = 0.85f;
  float age_years = 24.0f;
  float elastosis_01 = 0.06f;
};

struct MicroDisplacementReport {
  bool executed = false;
  size_t verts_before = 0u;
  size_t verts_after = 0u;
  size_t tris_before = 0u;
  size_t tris_after = 0u;
  float max_disp_mm = 0.0f;
};

/// Subdivides and applies real 3D geometric micro-displacement onto `Skin_HeadFace` from `maps`.
[[nodiscard]] MicroDisplacementReport apply_head_micro_displacement(
    bs::anatomy::ProceduralSkeleton& skel,
    const ProceduralSkinMapPack& maps,
    const MicroDisplacementOptions& opt = {});

}  // namespace bs::render
