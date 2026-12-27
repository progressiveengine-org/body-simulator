// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C3: Physical Tailored Garment Finishing - Finite Turned-Hem Thickness,
 * Raised 3D Flat-Felled Seams & Micro-Stitch Puckering (`bs_core`).
 *
 * Eliminates paper-thin zero-thickness CG cloth silhouettes by:
 *   1. Detecting every open boundary edge on clothed textile shells (coat lapels, collars,
 *      cuff rims, tank necklines, skirt/shorts hems, hood openings) and extruding a watertight
 *      1.6-2.8 mm turned-back inner hem bevel preserving 2-bone LBS weights & normals.
 *   2. Sculpting subtle 3D raised flat-felled tailoring seams + sinusoidal seam puckering &
 *      micro-stitch cavity AO along anatomical side seams, shoulder seams, armscyes & outseams.
 */
#pragma once

#include <cstddef>

#include "anatomy/clothing_props_system.h"
#include "anatomy/skeleton_mesh.h"

namespace bs::anatomy {

struct ClothTailoringFinishOptions {
  CharacterOutfitPreset outfit = CharacterOutfitPreset::None;
  bool extrude_hem_thickness = true;
  bool sculpt_tailoring_seams = true;
  float hem_thickness_scale = 1.0f;
};

struct ClothTailoringFinishReport {
  size_t layers_finished = 0u;
  size_t hem_bevel_edges = 0u;
  size_t hem_bevel_tris_added = 0u;
  size_t seam_verts_sculpted = 0u;
};

/// Applies finite cloth hem-bevel extrusion & 3D stitched tailoring seams to `Clothing_*` shells.
[[nodiscard]] ClothTailoringFinishReport apply_cloth_tailoring_finish(
    ProceduralSkeleton& skel,
    const ClothTailoringFinishOptions& opt = {});

}  // namespace bs::anatomy
