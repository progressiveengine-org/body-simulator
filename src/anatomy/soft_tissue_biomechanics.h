// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Living Soft-Tissue Biomechanics Engine (`bs_core`, C++26).
 *
 * Evaluates coupled, C2-smooth, strictly topology-preserving (`morph=1, rig=1`) living soft-tissue
 * mechanics synchronously across BOTH exterior skin (`Skin_IntegumentTorso`, `Skin_IntegumentLimbs`,
 * `Skin_HeadFace`) AND subcutaneous adipose (`Adipose_TorsoSubcutaneous`, `Adipose_LimbsGluteal`)
 * so dermal thickness (`min_sat_clearance_mm`) stays 100% invariant:
 *
 *   1. Gravity & Elastic Tissue Equilibrium:
 *      - Mammary Cooper's ligament suspension (standing natural teardrop droop, supine lateral/posterior
 *        splay, forward-lean projection, and overhead arm-elevation upward lift).
 *      - Gluteal adipose settling & smooth subgluteal crease compliance.
 *      - Posterior upper-arm (triceps) & medial-thigh soft-tissue gravity drape.
 *   2. Pose-Coupled Muscle Contraction & Tendon Relief:
 *      - Volume-conserving biceps/brachialis & forearm flexor belly bulge under elbow flexion.
 *      - Anterior axillary pectoralis fold & deltoid cap lift under shoulder elevation.
 *      - Quadriceps (rectus femoris / vastus lateralis) & gastrocnemius calf contraction under
 *        hip/knee/ankle flexion (e.g. trail-running, athletic stances, vertical splits).
 *      - Dynamic contralateral sternocleidomastoid (SCM) cord & supraclavicular hollow on head yaw.
 *   3. Volume-Conserving Garment-to-Flesh Elastic Indentation:
 *      - Synchronized skin + SAT Mexican-hat elastic compression & adjacent pillowing for swimsuits,
 *        waistbands, ribcage bands, climbing harnesses, and crew socks.
 *   4. Joint-Crease Soft-Tissue Compliance:
 *      - Subtle cubital fossa (elbow), popliteal (knee), and inguinal fold compliance under flexion.
 */
#pragma once

#include <array>
#include <cstddef>

#include "anatomy/clothing_props_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct SoftTissueBiomechanicsState {
  // Unit gravity vector expressed in the character's rest/local torso frame.
  // Standing upright = {0, -1, 0}; Supine (lying on back) = {0, 0, -1}; Prone = {0, 0, 1}.
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};

  // Live joint kinematics (degrees) driving muscle contraction, tendon tension & crease compliance.
  float head_yaw_deg = 0.0f;
  float head_pitch_deg = 0.0f;
  float torso_twist_deg = 0.0f;
  float torso_side_bend_deg = 0.0f;
  float left_shoulder_elev_deg = 0.0f;
  float right_shoulder_elev_deg = 0.0f;
  float left_elbow_flex_deg = 0.0f;
  float right_elbow_flex_deg = 0.0f;
  float left_hip_flex_deg = 0.0f;
  float right_hip_flex_deg = 0.0f;
  float left_knee_flex_deg = 0.0f;
  float right_knee_flex_deg = 0.0f;
  float left_ankle_plantar_deg = 0.0f;
  float right_ankle_plantar_deg = 0.0f;

  // Material/physiological modulation (< 0 = derive automatically from BodyGenome!).
  float muscle_tone_01 = -1.0f;
  float tissue_compliance_01 = -1.0f;

  CharacterOutfitPreset outfit = CharacterOutfitPreset::None;

  bool enable_gravity_drape = true;
  bool enable_muscle_bulge = true;
  bool enable_garment_contact = true;
  bool enable_joint_creases = true;
  bool sync_subcutaneous_sat = true;
  bool recompute_normals = true;
};

struct SoftTissueBiomechanicsReport {
  bool valid = false;
  size_t skin_verts_deformed = 0u;
  size_t sat_verts_deformed = 0u;
  size_t non_finite_verts = 0u;
  float max_gravity_shift_mm = 0.0f;
  float max_muscle_bulge_mm = 0.0f;
  float max_garment_indent_mm = 0.0f;
  float max_total_disp_mm = 0.0f;
};

/// Evaluates living soft-tissue gravity equilibrium, pose-coupled muscle contraction, joint-crease
/// compliance, and synchronized Skin+SAT garment indentation in place (`morph=1, rig=1`).
[[nodiscard]] SoftTissueBiomechanicsReport apply_living_soft_tissue_biomechanics(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissueBiomechanicsState& state = {});

/// Pre-drape physical soft-body compression equilibrium under elastic compression swimwear / athletic
/// activewear (volume-conserving mammary posterior compression + superior elastic lift + gentle gluteal
/// support, synchronized across Skin, SAT, and Adipose_MammaryCooper BEFORE garment draping!).
[[nodiscard]] SoftTissueBiomechanicsReport apply_elastic_garment_soft_tissue_compression(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    CharacterOutfitPreset outfit);

}  // namespace bs::anatomy
