// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Bidirectional Volumetric Cavity Warp & Skeletal Cage Adaptation Engine (`bs_core`, C++26).
 *
 * Proactively warps the internal skeletal cage (thoracic ribcage, costal cartilages, sternum,
 * scapulae, clavicles, pelvic iliac wings, cranial vault) and internal soft-tissue cavities
 * (visceral organs, muscles, fascia, subcutaneous adipose, ligaments, vessels, nerves, lymphatics)
 * BOTH inward (slimmer/compressed outer shell) AND outward (fuller/wider outer shell) to match
 * the live 3D outer skin shell (`Skin_IntegumentTorso`, upper `Skin_IntegumentLimbs`, `Skin_HeadFace`).
 *
 * Architectural guarantees:
 *   - Outer `Skin_*` meshes are strictly READ-ONLY (`outer_skin_drift_mm == 0.0f`).
 *   - Strictly topology-preserving (`morph=1, rig=1`), zero NaN/Inf vertices.
 *   - Joint-safe skeletal adaptation: costovertebral rib heads stay pinned to T1..T12,
 *     glenoid sockets stay locked to Humerus heads, acetabular sockets stay locked to Femur
 *     heads, clavicles bridge sternum-to-acromion smoothly, and long bones + vertebrae receive
 *     only rigid centerline/chain translations with zero articular distortion.
 *   - Visceral organs (`Organ_*`) evaluate centroid + bounded low-order affine gradient
 *     (<= +/-14% anisotropic strain) to move and scale coherently without distorting fine anatomy.
 */
#pragma once

#include <cstddef>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct VolumetricCavityWarpOptions {
  bool adapt_skeletal_cage = true;
  bool adapt_soft_layers = true;
  float max_bone_scale_delta = 0.14f;
  float max_bone_shift_mm = 18.0f;
  float max_soft_shift_mm = 42.0f;
  float target_rib_skin_margin_mm = 7.5f;
  float target_pelvis_skin_margin_mm = 10.0f;
  float target_skull_skin_margin_mm = 4.5f;
  bool recompute_normals = true;
};

struct VolumetricCavityWarpReport {
  bool valid = false;
  bool has_skin_shell = false;
  size_t torso_slices_sampled = 0u;
  size_t cranial_slices_sampled = 0u;
  size_t bone_parts_warped = 0u;
  size_t soft_parts_warped = 0u;
  size_t total_verts_warped = 0u;
  float max_bone_shift_mm = 0.0f;
  float max_soft_shift_mm = 0.0f;
  float max_joint_drift_mm = 0.0f;
  float outer_skin_drift_mm = 0.0f;
  size_t non_finite_verts = 0u;
};

/// Bidirectionally warps the internal skeletal cage and soft-tissue cavities to match the live
/// 3D outer skin shell while keeping `Skin_*` strictly read-only (`0.000 mm` drift) and
/// preserving articular joint continuity and `morph=1, rig=1` mesh topology.
[[nodiscard]] VolumetricCavityWarpReport apply_volumetric_cavity_warp(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const VolumetricCavityWarpOptions& opt = {});

}  // namespace bs::anatomy
