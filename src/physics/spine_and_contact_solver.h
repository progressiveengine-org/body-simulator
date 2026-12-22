// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.2: Distributed 24-Vertebra Spine Kinematics (White & Panjabi 1990) &
 *            Full-Body Anatomical Capsule Self-Collision Solver (`bs_physics`).
 *
 * Solves two core kinematic realism requirements directly in C++26:
 *   1. Distributed 24-Segment Spine (`L5..L1`, `T12..T1`, `C7..C1`): replaces sharp local
 *      hinge kinks with physiologically weighted segmental ROM distribution across every
 *      mobile vertebra (thoracic-dominant axial twist ~75%, atlanto-axial C1-C2 ~48% head
 *      turn, lumbar sagittal flexion peak, Fryette/Lovett lateral-axial coupling, and
 *      orthogonalized rigid-frame interpolation with zero linear-blend volume shear!).
 *   2. Multi-DOF Anatomical Capsule Contact Hitboxes & Self-Collision Avoidance:
 *      BMI/soft-tissue-aware capsule hitboxes for Cranium, Neck, Thorax, Pelvis, Arms
 *      (UpperArm/Forearm/Hand L&R), and Legs (Thigh/Shin/Foot L&R) with Jacobian-transpose
 *      deflection across Shoulder (abdZ, flexX, rotY) + Elbow (flexX) + Hip (abdZ) so:
 *        - Raising arms overhead spreads cleanly around the Cranium with zero skull clipping
 *        - Ergonomic Squat & heavy carries never clip Forearms/Hands through Thighs/Knees
 *        - Left & Right arms/hands never interpenetrate during crossover / steering
 *        - Limbs respect the physical floor plane (y >= 0).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"

namespace bs::physics {

constexpr uint32_t kMobileVertebraCount = 24u;  // 0..4: L5..L1, 5..16: T12..T1, 17..23: C7..C1

/// Canonical mobile vertebra order from inferior (L5) to superior (C1).
inline constexpr std::array<const char*, kMobileVertebraCount> kMobileVertebraNames = {
    "L5", "L4", "L3", "L2", "L1",
    "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
    "C7", "C6", "C5", "C4", "C3", "C2", "C1",
};

struct Spine24SegmentState {
  const char* level_name = "";
  std::array<float, 3> rest_pivot_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> local_euler_deg{0.0f, 0.0f, 0.0f};  // Incremental [flexX, rotY, bendZ]
  std::array<float, 16> world_mat{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
};

struct Spine24Solution {
  std::array<Spine24SegmentState, kMobileVertebraCount> segments{};
  float max_single_level_twist_deg = 0.0f;
  float max_single_level_flex_deg = 0.0f;
  float max_single_level_bend_deg = 0.0f;
  float total_thoracolumbar_twist_deg = 0.0f;
  float total_cervical_twist_deg = 0.0f;
};

struct ContactPairHit {
  std::string body_a;
  std::string body_b;
  std::array<float, 3> point_a_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> point_b_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> normal_a_out{1.0f, 0.0f, 0.0f};
  float penetration_mm = 0.0f;
  float estimated_contact_force_n = 0.0f;
};

struct BodyCollisionOptions {
  float soft_tissue_margin_scale = 1.0f;  // 1.0 = bare osteology + periosteum; >1.0 adds muscle/skin envelope
  float bmi = 21.5f;                      // Modulates thorax/thigh/arm soft-tissue radii cleanly
  bool enable_arm_vs_arm = true;
  bool enable_floor_guard = true;
  bool enable_elbow_deflection = true;
  uint32_t max_iterations = 28u;
};

struct BodyContactReport {
  uint32_t iterations_used = 0u;
  uint32_t contacts_resolved = 0u;
  float max_penetration_before_mm = 0.0f;
  float max_penetration_after_mm = 0.0f;
  float min_clearance_after_mm = 100.0f;
  bool deflected_off_cranium = false;
  bool deflected_off_thorax = false;
  bool deflected_off_pelvis = false;
  bool deflected_off_thigh_knee = false;
  bool deflected_arm_vs_arm = false;
  bool deflected_legs_midline = false;
  bool deflected_floor = false;
  std::vector<ContactPairHit> initial_hits;
  std::vector<ContactPairHit> residual_hits;
};

/// Evaluates White & Panjabi (1990) physiologically distributed 24-vertebra spine kinematics
/// from PelvisRoot up to C1/Occiput (including Lovett/Fryette lateral-axial coupling).
[[nodiscard]] Spine24Solution solve_distributed_spine_24(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg = {0.0f, 0.0f, 0.0f},
    const std::array<float, 3>& root_trans_m = {0.0f, 0.0f, 0.0f},
    const BodyGenome* genome_opt = nullptr) noexcept;

/// Computes exact forward-kinematic 4x4 matrices for all 20 rig joints coupled cleanly to the
/// 24-vertebra spine chain (shoulders anchored at T2/T3, cranium at C1/Occiput!).
void compute_full_rig_and_spine_matrices(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg,
    const std::array<float, 3>& root_trans_m,
    std::array<std::array<float, 16>, anatomy::kRigJointCount>& out_joint_mats,
    Spine24Solution& out_spine,
    const BodyGenome* genome_opt = nullptr) noexcept;

/// Solves whole-body anatomical capsule self-collisions across all joints (Cranium, Thorax, Pelvis,
/// Thighs/Shins, Left vs Right Arms, Thigh vs Thigh, and Floor) via damped Jacobian-transpose
/// projection on Shoulder (abdZ, flexX, rotY), Elbow (flexX), and Hip (abdZ).
[[nodiscard]] BodyContactReport solve_body_self_collisions(
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg = {0.0f, 0.0f, 0.0f},
    const BodyCollisionOptions& opts = {}) noexcept;

/// Evaluates canonical named pose presets ("standing", "squat", "overhead_reach", "spine_twist",
/// "sitting", "prone", "supine", "microgravity") into joint Euler angles and root orientation.
bool fill_named_body_pose(
    const std::string& preset_name,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& out_euler_deg,
    std::array<float, 3>& out_root_rot_deg) noexcept;

/// Skins every bone, vertebra, rib, disc, patella, and attached Phase 3.1 ligament of `skel` in-place
/// using the distributed 24-vertebra spine + patellofemoral tracking + physical floor grounding (y == 0)!
void apply_posed_kinematics_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg = {0.0f, 0.0f, 0.0f},
    bool snap_to_floor = true,
    const BodyGenome* genome_opt = nullptr);

}  // namespace bs::physics
