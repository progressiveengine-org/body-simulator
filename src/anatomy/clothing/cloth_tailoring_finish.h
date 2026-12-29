// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C3: Physical Tailored Garment Finishing - Finite Rolled Turned-Hem Thickness,
 * Double-Needle Topstitch Relief Beads, Raised Flat-Felled Seams & Micro-Stitch Puckering (`bs_core`).
 *
 * Eliminates paper-thin zero-thickness CG cloth silhouettes by:
 *   1. Detecting every open boundary edge on clothed textile shells (coat lapels, collars, cuff rims,
 *      tank necklines, skirt/shorts hems, hood openings) and extruding a rounded 3D folded/turned hem
 *      profile with material-calibrated double-thickness (`1.0-3.2 mm`), soft inner-fold shadow AO,
 *      and subtle organic hem-stitch waviness preserving 2-bone LBS weights & split crisp rim normals.
 *   2. Sculpting asymmetric 3D raised flat-felled tailoring seams + sinusoidal stitch puckering,
 *      needle-dimple micro-relief, and twin parallel topstitch/overlock beads running `4-8 mm`
 *      parallel to finished hems & cuffs across all draped garments.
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
  bool emit_rolled_hem_lip = true;
  bool emit_topstitch_relief = true;
};

struct ClothTailoringFinishReport {
  size_t layers_finished = 0u;
  size_t hem_bevel_edges = 0u;
  size_t hem_bevel_tris_added = 0u;
  size_t seam_verts_sculpted = 0u;
  size_t topstitch_relief_verts = 0u;
  size_t rolled_hem_lip_verts = 0u;
  size_t puckered_dimples_sculpted = 0u;
};

/// Applies finite rolled hem-bevel extrusion, twin-needle topstitching & 3D stitched tailoring seams
/// to `Clothing_*` shells.
[[nodiscard]] ClothTailoringFinishReport apply_cloth_tailoring_finish(
    ProceduralSkeleton& skel,
    const ClothTailoringFinishOptions& opt = {});

}  // namespace bs::anatomy
