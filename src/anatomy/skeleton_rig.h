// SPDX-License-Identifier: AGPL-3.0-only
/**
 * 20-Segment Hierarchical Anatomical Kinematic Rig & Clinical Pose Library (`bs_anatomy`).
 *
 * Maps all 182 clinical CT bones + complementary teeth/cartilages/discs/hyoid/coccyx to a
 * 20-joint rigid-body anatomical hierarchy with exact CT-derived 3D joint pivot centers
 * (hip acetabular sphere centers, knee bicondylar axes, ankle mortise, glenohumeral centers,
 * elbow trochlear axes, wrist radiocarpal centers, L5/S1, T12/L1, C7/T1, C1/occiput, and
 * bilateral TMJ mandibular condyles!), physiological Range-of-Motion (ROM) limits, and
 * calibrated adult pose presets (Standing, Sitting, Supine, Prone, Lithotomy, Microgravity 0-G,
 * Ergonomic Squat, and Animated Gait).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class RigJointId : uint8_t {
  PelvisRoot = 0u,  // Pelvis_L/R, Sacrum, PubicSymphysis, Coccyx
  Lumbar = 1u,      // L5..L1 + lumbar discs
  Thorax = 2u,      // T12..T1, Rib1..12, Sternum, 20 Costal Cartilages + thoracic discs
  Cervical = 3u,    // C7..C1, Hyoid + cervical discs
  Cranium = 4u,     // Head + Upper 16 teeth
  Mandible = 5u,    // Jaw + Lower 16 teeth (hinged at bilateral TMJ condyles!)
  ShoulderL = 6u,   // Clavicula_L, Scapula_L (pivoted at left sternoclavicular joint)
  ShoulderR = 7u,   // Clavicula_R, Scapula_R (pivoted at right sternoclavicular joint)
  UpperArmL = 8u,   // Humerus_L (pivoted at left glenohumeral joint)
  UpperArmR = 9u,   // Humerus_R (pivoted at right glenohumeral joint)
  ForearmL = 10u,   // Ulna_L, Radius_L (pivoted at left elbow trochlea)
  ForearmR = 11u,   // Ulna_R, Radius_R (pivoted at right elbow trochlea)
  HandL = 12u,      // 27 left hand bones (pivoted at left radiocarpal wrist)
  HandR = 13u,      // 27 right hand bones (pivoted at right radiocarpal wrist)
  ThighL = 14u,     // Femur_L, Patella_L (pivoted at left acetabular sphere center!)
  ThighR = 15u,     // Femur_R, Patella_R (pivoted at right acetabular sphere center!)
  LowerLegL = 16u,  // Tibia_L, Fibula_L (pivoted at left knee bicondylar axis)
  LowerLegR = 17u,  // Tibia_R, Fibula_R (pivoted at right knee bicondylar axis)
  FootL = 18u,      // 28 left foot bones (pivoted at left tibiotalar mortise)
  FootR = 19u,      // 28 right foot bones (pivoted at right tibiotalar mortise)
  Count = 20u,
};

constexpr uint32_t kRigJointCount = static_cast<uint32_t>(RigJointId::Count);

struct RigJointDesc {
  RigJointId id = RigJointId::PelvisRoot;
  int parent = -1;                  // -1 for PelvisRoot, else parent RigJointId index
  const char* name = "";
  std::array<float, 3> pivot{0.0f, 0.0f, 0.0f};      // 3D joint center in skeleton meters
  std::array<float, 3> rom_min_deg{-30.0f, -30.0f, -30.0f};  // Physiological min Euler XYZ (deg)
  std::array<float, 3> rom_max_deg{ 30.0f,  30.0f,  30.0f};  // Physiological max Euler XYZ (deg)
};

struct SkeletonRig {
  std::array<RigJointDesc, kRigJointCount> joints{};
};

/// Maps any CT bone or complementary assembly name to its canonical `RigJointId` (0..19).
[[nodiscard]] RigJointId classify_bone_joint(const std::string& bone_name) noexcept;

/// Extracts exact 3D anatomical joint pivot centers directly from an evaluated CT `ProceduralSkeleton`.
[[nodiscard]] SkeletonRig extract_ct_skeleton_rig(const ProceduralSkeleton& skel) noexcept;

/// Populates `vertex_joint_id` on every part of `skel` (assigning discs per-vertex to lumbar/thoracic/cervical!).
void assign_skeleton_joint_ids(ProceduralSkeleton& skel, const SkeletonRig& rig);

/// Telemetry returned by the anatomical capsule self-collision & kinematic deflection solver.
struct RigCollisionReport {
  uint32_t contacts_resolved = 0u;
  bool deflected_off_cranium = false;
  bool deflected_off_thorax = false;
  bool deflected_off_thigh = false;
  bool deflected_off_legs_midline = false;
  float min_clearance_mm = 100.0f;
};

/// Resolves skeletal bone-on-bone capsule self-collisions (arms vs cranium, thorax, pelvis, thighs,
/// knees/shins; and thigh vs thigh) by smoothly deflecting shoulder/elbow/hip joint Euler angles
/// within physiological ROM so raising arms overhead spreads cleanly around the skull and poses such
/// as Ergonomic Squat never intersect the femora or tibiae!
[[nodiscard]] RigCollisionReport resolve_rig_self_collisions(
    const SkeletonRig& rig,
    std::array<std::array<float, 3>, kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg = {0.0f, 0.0f, 0.0f}) noexcept;

}  // namespace bs::anatomy
