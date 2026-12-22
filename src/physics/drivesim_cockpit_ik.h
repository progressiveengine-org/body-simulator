// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.2: DriveSim.org Cockpit Biomechanics, Analytical 2-Bone Limb IK,
 *            Hand-over-Hand Steering Crossover, Gear Shifter, Stalks & 20-DOF Finger Grip Solver.
 *
 * Designed for direct drop-in integration with DriveSim.org vehicles:
 *   - Analytical 2-bone arm & leg IK (`Shoulder -> Elbow -> Wrist`, `Hip -> Knee -> Ankle`)
 *     with anatomical swivel-pole orientation and physiological ROM clamping.
 *   - Continuous steering wheel rotation (`-540 .. +540 deg`) with automatic hand-over-hand
 *     crossover release/regrasp so forearms never tangle or clip.
 *   - Right-hand (LHD) or left-hand (RHD) H-pattern manual gear shifter reach & palm grasp.
 *   - Steering-column turn-signal stalk finger-flick articulation without releasing wheel rim.
 *   - Bilateral pedal actuation IK (Clutch, Brake, Accelerator) with ankle plantarflexion.
 *   - 20-DOF per-hand finger articulation (`Thumb CMC/MCP/IP + 4 fingers MCP/PIP/DIP`).
 *   - Procedural 3D cockpit prop mesh builder (wheel, stalks, gear shifter, pedals) for visual QA.
 */
#pragma once

#include <array>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "physics/spine_and_contact_solver.h"

namespace bs::physics {

enum class HandGripKind : uint8_t {
  OpenRelaxed = 0u,
  SteeringWheelRimGrip = 1u,
  GearKnobPalmGrip = 2u,
  StalkFingerFlick = 3u,
  PowerFist = 4u,
  PrecisionPinch = 5u,
};

enum class GearSelector : uint8_t {
  Neutral = 0u,
  Gear1 = 1u,
  Gear2 = 2u,
  Gear3 = 3u,
  Gear4 = 4u,
  Gear5 = 5u,
  Gear6 = 6u,
  Reverse = 7u,
};

/// 20-DOF articulated 5-finger hand pose (degrees) ready for DriveSim steering/shifter/stalk actuation.
struct HandArticulation20DOF {
  HandGripKind grip = HandGripKind::OpenRelaxed;
  // Thumb: [cmc_oppose, cmc_abduct, mcp_flex, ip_flex]
  std::array<float, 4> thumb_deg{12.0f, 24.0f, 10.0f, 8.0f};
  // Index, Middle, Ring, Pinky: each [mcp_flex, pip_flex, dip_flex, splay_deg]
  std::array<std::array<float, 4>, 4> fingers_deg{{
      {14.0f, 18.0f, 10.0f,  4.0f},
      {16.0f, 20.0f, 10.0f,  0.0f},
      {18.0f, 22.0f, 12.0f, -3.0f},
      {20.0f, 24.0f, 14.0f, -6.0f},
  }};
  float wrist_pronation_deg = 0.0f;
  float grip_closure_01 = 0.0f;
  float estimated_grip_force_n = 0.0f;
};

/// Parametric vehicle cockpit geometry anchored relative to the seated driver's Pelvis H-point (SAE J1100).
struct CockpitSpec {
  bool right_hand_drive = false;                 // false = LHD (right hand shifts), true = RHD
  float backrest_recline_deg = 14.0f;            // Typical automotive seatback recline (12..24 deg)
  float wheel_radius_m = 0.175f;                 // 350 mm diameter passenger-car steering wheel
  float wheel_tilt_deg = 22.0f;                  // Wheel rim inclination from vertical
  std::array<float, 3> wheel_rel_pelvis_m{0.0f, 0.40f, 0.35f};     // Steering hub offset from H-point (relaxed elbow bend!)
  std::array<float, 3> shifter_rel_pelvis_m{-0.26f, 0.19f, 0.34f}; // H-gate neutral knob offset on center console (X mirrored for RHD)
  std::array<float, 3> pedals_rel_pelvis_m{0.0f, -0.32f, 0.62f};   // Pedal bank center relative to H-point
};

/// Live DriveSim driver control state for one simulation frame.
struct DriveSimControlInputs {
  float steer_angle_deg = 0.0f;         // Steering wheel angle [-540 .. +540 deg] (+ = CCW / turn left)
  GearSelector gear = GearSelector::Gear3;
  float shifting_blend_01 = 0.0f;       // 0 = both hands on wheel, 1 = shift hand on gear knob
  int turn_signal = 0;                  // -1 = left/down, 0 = off, +1 = right/up stalk flick
  float throttle_01 = 0.25f;            // Accelerator pedal depression [0..1]
  float brake_01 = 0.0f;                // Brake pedal depression [0..1] (moves right foot to brake when > 0.05)
  float clutch_01 = 0.0f;               // Left foot clutch depression [0..1]
};

struct TwoBoneIkResult {
  std::array<float, 3> upper_euler_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> lower_euler_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> mid_joint_world_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> end_joint_world_m{0.0f, 0.0f, 0.0f};
  float reach_error_mm = 0.0f;
  bool clamped_to_max_reach = false;
};

struct DriveSimCockpitPose {
  std::array<std::array<float, 3>, anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  HandArticulation20DOF hand_left{};
  HandArticulation20DOF hand_right{};
  std::array<float, 3> left_hand_target_world_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> right_hand_target_world_m{0.0f, 0.0f, 0.0f};
  float left_hand_reach_err_mm = 0.0f;
  float right_hand_reach_err_mm = 0.0f;
  bool hand_over_hand_crossover_active = false;
  BodyContactReport collision_report{};
};

/// Evaluates canonical 20-DOF 5-finger hand articulation for a target DriveSim or manipulation grip.
[[nodiscard]] HandArticulation20DOF evaluate_hand_grip_20dof(
    HandGripKind grip, float closure_01 = 0.85f, int stalk_dir = 0) noexcept;

/// Solves a complete collision-free DriveSim.org driver posture (seated spine, 2-bone arm IK onto
/// steering wheel rim / hand-over-hand crossover / H-pattern gear shifter / turn-signal stalk,
/// 20-DOF finger grasps, and bilateral foot pedal actuation!).
[[nodiscard]] DriveSimCockpitPose solve_drivesim_cockpit_pose(
    const anatomy::SkeletonRig& rig,
    const CockpitSpec& cockpit,
    const DriveSimControlInputs& inputs,
    bool enable_self_collision_guard = true) noexcept;

/// Builds a clean 3D cockpit prop mesh (steering wheel rim, 3 spokes, hub/column, turn-signal
/// stalk, H-gate gear shifter lever+knob, and 3 pedals) aligned identically to `rig` after posing!
[[nodiscard]] anatomy::ProceduralBoneMesh build_drivesim_cockpit_props_mesh(
    const anatomy::SkeletonRig& rig,
    const CockpitSpec& cockpit,
    const DriveSimControlInputs& inputs,
    float floor_shift_y_m = 0.0f);

}  // namespace bs::physics
