// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photo-Calibrated 90-Year-Old Kyphotic Skeleton Poses & Pose-Coupled Gravity Frame (`bs_physics`).
 *
 * Reproduces the 7 core standing, leaning, overhead, seated, and supine clinical postures observed
 * in reference photography of a ~90-year-old woman (senile thoracic hyperkyphosis, lumbar
 * flattening, forward-protracted shoulders, compensatory cervical lordosis, genu flexum, vertical
 * gravity-hanging arms, wide-V overhead elevation, sofa-edge seated posture, and supine recline),
 * together with an exact chest-local gravity & anatomical posture query helper for soft-tissue
 * biomechanics and XPBD thin-shell cutaneous draping.
 */
#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include "anatomy/skeleton_rig.h"

namespace bs::physics {

/// Canonical list of all 7 photo-calibrated 90y clinical body pose preset names.
inline constexpr std::array<const char*, 7> kGeriatric90yPoseNames = {
    "geriatric_90_standing_front",
    "geriatric_90_standing_side",
    "geriatric_90_standing_back",
    "geriatric_90_leaning_forward",
    "geriatric_90_arms_raised",
    "geriatric_90_seated",
    "geriatric_90_supine",
};

/// Pose-coupled gravity & anatomical contact descriptor for soft-tissue draping and biomechanics.
struct GeriatricPoseGravityFrame {
  // Unit world gravity (0, -1, 0) expressed in rest mid-thorax (T6) local coordinates:
  // upright = {0, -1, 0}; forward kyphosis/lean adds +Z; supine recline drives -Z.
  std::array<float, 3> chest_local_gravity_dir{0.0f, -1.0f, 0.0f};
  // Unit world gravity (0, -1, 0) expressed in rest pelvis (root) local coordinates.
  std::array<float, 3> pelvis_local_gravity_dir{0.0f, -1.0f, 0.0f};
  // Effective mid-thorax (T6) sagittal tilt in world space (deg; >0 forward stoop, <0 supine).
  float chest_sagittal_tilt_deg = 0.0f;
  // Effective total thoracolumbar kyphosis angle (deg, after age ROM scaling).
  float thoracolumbar_kyphosis_deg = 0.0f;
  // Anatomical glenohumeral + scapulothoracic arm elevation relative to upper thorax T2 (deg).
  float left_arm_elevation_deg = 0.0f;
  float right_arm_elevation_deg = 0.0f;
  // Normalized overhead arm-lift factor [0..1] driving axillary stretch and pectoral lift.
  float arm_overhead_lift_01 = 0.0f;
  // Mean bilateral hip flexion angle (deg).
  float mean_hip_flex_deg = 0.0f;
  // Seated anterior thigh-top contact plane height in rest-torso normalized stature [0..1] and meters
  // (0.0 when standing or supine; ~0.555 * height_m when seated to support pendulous breast overhang).
  float seated_thigh_contact_y_frac = 0.0f;
  float seated_thigh_contact_y_m = 0.0f;
  // Smooth lateral/posterior breast splay weight [0..1] when reclining supine.
  float supine_lateral_splay_01 = 0.0f;
  // Coarse posture flags for downstream tissue and contact solvers.
  bool is_seated = false;
  bool is_supine = false;
  bool is_leaning_forward = false;
};

/// Returns true if `preset_name` matches any canonical 90y geriatric pose or legacy alias.
[[nodiscard]] bool is_geriatric_90y_pose_name(std::string_view preset_name) noexcept;

/// Populates joint Euler angles (deg) and root rotation (deg) for all 7 photo-calibrated 90y poses
/// plus aliases ("geriatric_standing", "geriatric_90", "senescent_standing", "geriatric_seated",
/// "senescent_seated", "geriatric_supine", etc.). Leaves outputs untouched when returning false.
[[nodiscard]] bool fill_geriatric_90y_body_pose(
    std::string_view preset_name,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& out_joint_euler_deg,
    std::array<float, 3>& out_root_rot_deg) noexcept;

/// Computes exact chest-local gravity, mid-thorax sagittal tilt, thorax-relative arm elevation,
/// seated thigh-contact height, and supine splay factor directly from any rig pose.
[[nodiscard]] GeriatricPoseGravityFrame compute_chest_gravity_from_pose(
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg,
    float age_years = 90.0f,
    float body_height_m = 1.60f) noexcept;

/// Resolves `pose_name` (all 7 geriatric 90y poses, aliases, or any named body pose) into its
/// exact `GeriatricPoseGravityFrame`. Returns upright neutral gravity if `pose_name` is unknown.
[[nodiscard]] GeriatricPoseGravityFrame describe_geriatric_pose_gravity(
    std::string_view pose_name,
    float age_years = 90.0f,
    float body_height_m = 1.60f) noexcept;

}  // namespace bs::physics
