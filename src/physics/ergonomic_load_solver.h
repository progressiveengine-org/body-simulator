// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Recursive Newton-Euler Inverse Dynamics (RNEA), Joint Compression/Pressure Solver,
 * and Multi-Objective Ergonomic Posture Optimizer (`bs_physics`).
 *
 * Computes real-time 3D joint reaction forces (N / kgf), torques (N*m), muscle-amplified
 * L5/S1 intervertebral disc compression & intradiscal pressure (MPa), NIOSH safety ratios,
 * age/BMD-scaled vertebral fracture tolerance, Center of Mass (CoM) projection onto the
 * Base of Support (BoS), plantar Left/Right weight distribution, Miner-Palmgren fatigue
 * years-to-disc-wear, and optimal load-carrying posture across gravity (1-G) and 0-G.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"

namespace bs::physics {

enum class LoadAttachmentPreset : uint8_t {
  None = 0u,
  RightHandBag = 1u,
  LeftHandBag = 2u,
  TwoHandFrontBox = 3u,
  BackpackThorax = 4u,
  RightShoulderStrap = 5u,
  OverheadBarbell = 6u,
};

struct ExternalPayload {
  anatomy::RigJointId joint = anatomy::RigJointId::HandR;
  double mass_kg = 0.0;
  std::array<float, 3> local_offset_m{0.0f, -0.06f, 0.0f};
  std::array<float, 3> accel_mps2{0.0f, 0.0f, 0.0f};  // Dynamic motion acceleration (active even in 0-G!)
};

struct JointLoadMetrics {
  anatomy::RigJointId joint = anatomy::RigJointId::PelvisRoot;
  double reaction_force_n = 0.0;      // Net 3D joint reaction force magnitude (N)
  double compression_n = 0.0;         // Axial / muscle-amplified compressive contact force (N)
  double shear_n = 0.0;               // Transverse shear force across joint (N)
  double torque_nm = 0.0;             // Net 3D joint torque magnitude (N*m)
  double pressure_mpa = 0.0;          // Estimated articular / intradiscal pressure (MPa)
  double stress_ratio_01 = 0.0;       // [0..1+] fraction of physiological/NIOSH safe limit (for heatmap)
};

struct WholeBodyLoadReport {
  double body_mass_kg = 0.0;
  double external_mass_kg = 0.0;
  double total_ground_force_n = 0.0;
  double left_foot_share_pct = 50.0;
  double right_foot_share_pct = 50.0;
  std::array<float, 3> com_world_m{0.0f, 0.95f, 0.0f};
  double com_balance_err_mm = 0.0;    // Horizontal distance from CoM projection to Base-of-Support center

  // Clinical lumbar spine (L5/S1) & orthopedic safety metrics
  double l5_s1_compression_n = 0.0;
  double l5_s1_compression_kgf = 0.0;
  double l5_s1_shear_kgf = 0.0;
  double l5_s1_disc_pressure_mpa = 0.0;
  double vertebral_fracture_limit_kgf = 550.0;
  double femur_fracture_limit_kgf = 600.0;
  double tibia_fracture_limit_kgf = 560.0;
  double pathologic_fracture_risk_01 = 0.0;  // [0..2+] peak load-to-tolerance ratio across diseased bones
  int mirels_score = 0;                      // 0 if non-neoplastic; 4..12 (>=9 high fracture risk)
  bool pathologic_fracture_imminent = false;
  double niosh_ratio = 0.0;           // l5_s1_compression_n / 3400 N NIOSH Action Limit
  double estimated_disc_wear_years = 99.0;  // Miner-Palmgren fatigue life under repetitive daily cycles
  double objective_cost = 0.0;

  std::array<JointLoadMetrics, anatomy::kRigJointCount> joints{};
};

/// Joint pose vector (local Euler XYZ degrees for each of the 20 anatomical joints).
using RigPoseDegrees = std::array<std::array<float, 3>, anatomy::kRigJointCount>;

/// Creates standard external payloads for common load-carrying presets (e.g., 15 kg right-hand bag).
[[nodiscard]] std::vector<ExternalPayload> make_load_preset(
    LoadAttachmentPreset preset, double total_mass_kg,
    const std::array<float, 3>& dynamic_accel_mps2 = {0.0f, 0.0f, 0.0f});

/// Evaluates full-body RNEA inverse dynamics, muscle-amplified joint compression, intradiscal
/// pressure, CoM balance, and per-joint stress heatmap for any pose, payload set, and gravity.
[[nodiscard]] WholeBodyLoadReport evaluate_body_loads(
    const BodyGenome& genome, const anatomy::SkeletonRig& rest_rig,
    const RigPoseDegrees& pose_deg, const std::vector<ExternalPayload>& payloads,
    double gravity_mps2 = 9.80665) noexcept;

struct PostureOptimizationResult {
  RigPoseDegrees optimized_pose_deg{};
  WholeBodyLoadReport before{};
  WholeBodyLoadReport after{};
  uint32_t iterations = 0u;
};

/// Computes the biomechanically optimal standing/carrying posture that minimizes L5/S1 spinal
/// compression, lateral/AP shear, joint effort, and CoM balance deviation within physiological ROM.
[[nodiscard]] PostureOptimizationResult optimize_ergonomic_posture(
    const BodyGenome& genome, const anatomy::SkeletonRig& rest_rig,
    const RigPoseDegrees& initial_pose_deg, const std::vector<ExternalPayload>& payloads,
    double gravity_mps2 = 9.80665, uint32_t max_iterations = 60u) noexcept;

}  // namespace bs::physics
