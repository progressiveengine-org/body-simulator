// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase M1: Live Soft-Tissue Pose Biomechanics & Garment Contact Indentation (`bs_core`).
 *
 * Strictly topology-preserving (`morph=1, rig=1` safe!) soft-tissue surface deformations:
 *   1. Garment strap / waistband / climbing harness / crew-sock cuff indentation into subcutaneous
 *      adipose tissue with volume-conserving supra/infra pillowing and contact crevice AO.
 *   2. Dynamic Sternocleidomastoid (SCM) neck tendon tension & supraclavicular hollowing under
 *      contralateral head yaw rotation.
 *   3. Dynamic anterior axillary pectoralis fold lift during overhead arm elevation.
 */
#pragma once

#include <cstddef>

#include "anatomy/clothing_props_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct SoftTissuePoseDeformOptions {
  CharacterOutfitPreset outfit = CharacterOutfitPreset::None;
  float head_yaw_deg = 0.0f;           // Positive = head rotated anatomical Left (tautens Right SCM)
  float head_pitch_deg = 0.0f;         // Positive = chin tilted up
  float left_shoulder_elev_deg = 0.0f; // Overhead abduction/flexion magnitude [0..170]
  float right_shoulder_elev_deg = 0.0f;
  bool apply_garment_indentation = true;
  bool apply_neck_scm_tension = true;
};

struct SoftTissuePoseDeformReport {
  size_t verts_indented = 0u;
  size_t neck_scm_verts_sculpted = 0u;
  float max_indent_mm = 0.0f;
  float max_scm_ridge_mm = 0.0f;
};

/// Applies physical soft-tissue garment indentation & dynamic neck/axilla tendon biomechanics in place.
[[nodiscard]] SoftTissuePoseDeformReport apply_soft_tissue_pose_deform(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissuePoseDeformOptions& opt = {});

}  // namespace bs::anatomy
