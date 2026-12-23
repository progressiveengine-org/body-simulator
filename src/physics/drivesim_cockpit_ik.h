// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.2+: DriveSim.org Flexible Multi-Vehicle Ergonomics, Analytical 2-Bone Limb IK,
 *             Exact Wrist-to-Grip Alignment, 38-Bone 5-Finger Phalangeal Wrapping & Animated Cycles.
 *
 * Fully parametric, CAD-driven vehicle ergonomics engine designed for drop-in use with ANY
 * DriveSim.org land vehicle setup:
 *   - Steering Controls: Circular Wheel (compact car, sedan, rally, giant 500 mm flat city bus),
 *     Formula/GT Butterfly Yoke, or Twin-Grip Motorcycle/ATV Handlebars with throttle twist roll.
 *   - Shifters & Stalks: Floor H-Pattern 5/6+R, Tall Bus/Truck Floor Lever, Upright Rally
 *     Sequential Stick, Steering-Column Stalks, Behind-Wheel Paddles, or Motorcycle Foot Toe Lever.
 *   - Pedal Layouts: 3-Pedal Hanging (Clutch/Brake/Gas), 2-Pedal Auto/F1, Bus Wide Floor-Hinged,
 *     or Motorcycle Straddled Footpegs + Rear Brake Pedal.
 *   - Real 3D 5-Finger Phalangeal Wrapping: deforms all 38 individual finger & thumb bones
 *     (`HandMeta1`, `HandProxP1..5`, `HandMidP2..5`, `HandDistP1..5`) around exact live CMC/MCP/PIP/DIP
 *     joint pivots so palms and fingers physically wrap around every rim, bar, lever, and knob!
 */
#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "physics/spine_and_contact_solver.h"

namespace bs::physics {

enum class VehiclePresetKind : uint8_t {
  CompactCar = 0u,       // 350 mm wheel (22 deg), console H-pattern manual shifter, 3 hanging pedals
  CityBus = 1u,          // Giant 500 mm flat bus wheel (62 deg), tall bus gear lever + stalks, wide floor pedals
  Motorcycle = 2u,       // 680 mm swept handlebars, rider tuck + lean, twist throttle, clutch/brake levers, foot pegs
  FormulaGT = 3u,        // 290 mm butterfly yoke (14 deg), fingertip paddle shifters, reclined tub, 2-pedal LFB
  RallySequential = 4u,  // 330 mm deep-dish wheel (18 deg), tall sequential push/pull stick, 3 pedals
};

enum class SteeringControlKind : uint8_t {
  CircularWheel = 0u,
  ButterflyYoke = 1u,
  Handlebars = 2u,
};

enum class ShifterControlKind : uint8_t {
  FloorHPattern = 0u,
  FloorTallBusLever = 1u,
  SequentialRallyStick = 2u,
  ColumnStalk = 3u,
  WheelPaddles = 4u,
  FootToeLever = 5u,
};

enum class PedalLayoutKind : uint8_t {
  ThreePedalHanging = 0u,
  TwoPedalAutomatic = 1u,
  BusFloorHinged = 2u,
  MotorcyclePegs = 3u,
};

enum class HandGripKind : uint8_t {
  OpenRelaxed = 0u,
  SteeringWheelRimGrip = 1u,
  GearKnobPalmGrip = 2u,
  StalkFingerFlick = 3u,
  PowerFist = 4u,
  PrecisionPinch = 5u,
  HandlebarGrip = 6u,          // Motorcycle cylinder power grip (+ optional right throttle roll)
  HandlebarLeverPull = 7u,     // 2-finger index+middle squeeze on front brake or clutch lever!
  SequentialStickGrip = 8u,    // Vertical cylindrical rally shifter grasp
  PaddleShiftPull = 9u,        // Rim grip + middle/ring finger pull on behind-wheel shift paddle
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

/// 20-DOF articulated 5-finger hand pose (degrees) for real-time bone wrapping & grip force telemetry.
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

/// Fully parametric vehicle cockpit & ergonomics geometry relative to driver's Pelvis H-point (SAE J1100).
/// Any DriveSim.org vehicle (car, kei-car, bus, truck, motorcycle, racecar) populates these fields directly!
struct CockpitSpec {
  VehiclePresetKind preset = VehiclePresetKind::CompactCar;
  SteeringControlKind steering_kind = SteeringControlKind::CircularWheel;
  ShifterControlKind shifter_kind = ShifterControlKind::FloorHPattern;
  PedalLayoutKind pedal_layout = PedalLayoutKind::ThreePedalHanging;

  bool right_hand_drive = false;                 // false = LHD (right hand shifts), true = RHD
  float backrest_recline_deg = 15.0f;            // Positive = reclined back; negative = forward sportbike rider tuck!
  float hip_straddle_splay_deg = 12.0f;          // Thigh abduction (12 deg car -> 26 deg motorcycle fuel-tank straddle)

  // Steering wheel / yoke / handlebar geometry
  float wheel_radius_m = 0.175f;                 // 0.145m F1 yoke .. 0.175m compact car .. 0.250m city bus!
  float rim_tube_radius_m = 0.017f;              // Grip cylinder radius (~16-20 mm)
  float wheel_tilt_deg = 22.0f;                  // 14 deg F1 .. 22 deg car .. 62 deg flat horizontal city bus!
  float handlebar_half_width_m = 0.34f;          // Motorcycle grip center half-width
  float handlebar_sweep_deg = 16.0f;             // Rearward handlebar backsweep angle
  float handlebar_drop_deg = 8.0f;               // Downward clip-on angle
  std::array<float, 3> wheel_rel_pelvis_m{0.0f, 0.42f, 0.36f};

  // Shifter / stalk mount
  std::array<float, 3> shifter_rel_pelvis_m{-0.26f, 0.18f, 0.33f};
  float shifter_stalk_len_m = 0.16f;             // Console stub (0.14m) .. tall bus/rally lever (0.42m)

  // Pedal / footpeg bank geometry
  std::array<float, 3> pedals_rel_pelvis_m{0.0f, -0.31f, 0.64f};
  float pedal_spacing_m = 0.115f;                // Lateral spacing between Clutch / Brake / Accelerator
};

/// Live DriveSim driver control state for one simulation frame (works across ALL vehicle types!).
struct DriveSimControlInputs {
  float steer_angle_deg = 0.0f;         // Car/Bus: [-540..+540 deg]; Motorcycle handlebar yaw: [-38..+38 deg]
  GearSelector gear = GearSelector::Gear3;
  float shifting_blend_01 = 0.0f;       // 0 = both hands on wheel/bars, 1 = active hand gripping shifter / pulling paddle
  int sequential_pull = 0;              // -1 = push forward (downshift), 0 = neutral, +1 = pull back (upshift)
  int turn_signal = 0;                  // -1 = left/down, 0 = off, +1 = right/up stalk flick
  float throttle_01 = 0.25f;            // Car accelerator pedal [0..1] OR Motorcycle right-hand twist throttle [0..1]
  float brake_01 = 0.0f;                // Car brake pedal [0..1] OR Motorcycle front brake lever + rear peg [0..1]
  float clutch_01 = 0.0f;               // Car clutch pedal [0..1] OR Motorcycle left-hand clutch lever [0..1]
  float rider_lean_deg = 0.0f;          // Motorcycle cornering torso/pelvis lean angle [-28..+28 deg]
};

struct TwoBoneIkResult {
  std::array<float, 3> upper_euler_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> lower_euler_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> mid_joint_world_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> end_joint_world_m{0.0f, 0.0f, 0.0f};
  float reach_error_mm = 0.0f;
  bool clamped_to_max_reach = false;
};

enum class GripPrimitiveKind : uint8_t {
  None = 0u,
  Cylinder = 1u,  // Motorcycle handlebar, F1 yoke vertical grip, rally sequential stick
  Sphere = 2u,    // H-pattern / bus spherical gear knob
  Torus = 3u,     // Exact curved circular steering wheel rim (CompactCar, CityBus, Rally wheel!)
};

/// Exact 3D world-space contact geometry that a driver hand physically wraps around (before floor_shift_y).
struct GripContactPrimitive {
  GripPrimitiveKind kind = GripPrimitiveKind::None;
  std::array<float, 3> center_m{0.0f, 0.0f, 0.0f};  // Hub for Torus, grip center for Cylinder/Sphere
  std::array<float, 3> axis_u{0.0f, 1.0f, 0.0f};    // Unit axis (wheel column axis for Torus, tube axis for Cylinder)
  float radius_m = 0.017f;                          // Tube or sphere radius
  float major_radius_m = 0.0f;                      // Major wheel radius for Torus
  // Optional secondary control (motorcycle brake/clutch lever capsule [secondary_pt_m -> secondary_pt_b_m] or F1 paddle)
  bool has_secondary = false;
  std::array<float, 3> secondary_pt_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> secondary_pt_b_m{0.0f, 0.0f, 0.0f};
  float secondary_radius_m = 0.0050f;
};

struct DriveSimCockpitPose {
  std::array<std::array<float, 3>, anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  HandArticulation20DOF hand_left{};
  HandArticulation20DOF hand_right{};
  GripContactPrimitive left_grip_prim{};
  GripContactPrimitive right_grip_prim{};
  // Exact Kapandji physiological forearm pronation (`Radius` rotating anteriorly over `Ulna`, [-15..+168] deg)
  // so 100% of axial forearm rotation occurs across the radioulnar joints instead of shearing the wrist!
  float left_forearm_pronation_deg = 0.0f;
  float right_forearm_pronation_deg = 0.0f;
  float left_wrist_axial_twist_deg = 0.0f;
  float right_wrist_axial_twist_deg = 0.0f;
  float left_wrist_swing_deg = 0.0f;
  float right_wrist_swing_deg = 0.0f;
  std::array<float, 3> left_hand_target_world_m{0.0f, 0.0f, 0.0f};   // Wrist IK target
  std::array<float, 3> right_hand_target_world_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> left_grip_center_world_m{0.0f, 0.0f, 0.0f};   // Actual palm-on-rim/bar/knob contact center
  std::array<float, 3> right_grip_center_world_m{0.0f, 0.0f, 0.0f};
  float left_hand_reach_err_mm = 0.0f;
  float right_hand_reach_err_mm = 0.0f;
  float left_palm_grip_err_mm = 0.0f;
  float right_palm_grip_err_mm = 0.0f;
  bool hand_over_hand_crossover_active = false;
  BodyContactReport collision_report{};
};

/// Returns a canonically calibrated `CockpitSpec` for one of the 5 built-in vehicle setups.
[[nodiscard]] CockpitSpec make_vehicle_cockpit_preset(VehiclePresetKind preset) noexcept;

/// Parses a CLI/UI token ("compact", "car", "bus", "truck", "motorcycle", "moto", "bike", "f1", "formula", "gt", "rally").
[[nodiscard]] VehiclePresetKind parse_vehicle_preset(std::string_view token) noexcept;

/// Evaluates a smooth continuous looping driving choreography (steering, crossovers, shifts, clutch, brake, throttle)
/// at time `t_sec` for any vehicle preset (mirrors the interactive WebGL2 live driving animations!).
[[nodiscard]] DriveSimControlInputs evaluate_drivesim_animation_inputs(
    VehiclePresetKind preset, float t_sec) noexcept;

/// Evaluates canonical 20-DOF 5-finger hand articulation for any DriveSim grip type.
[[nodiscard]] HandArticulation20DOF evaluate_hand_grip_20dof(
    HandGripKind grip, float closure_01 = 0.88f, int stalk_dir = 0) noexcept;

/// Solves a complete collision-free DriveSim.org driver posture for ANY parametric `CockpitSpec`:
/// seated/tucked 24-vertebra spine, palm-aligned wrist orientation + 2-bone arm IK onto wheel rim /
/// bus wheel / yoke / handlebars / gear knob / rally stick / column stalk / paddles, 20-DOF finger grasps,
/// and 2-bone leg IK planting the balls of the feet onto 2-pedal, 3-pedal, floor-bus, or motorcycle footpegs!
[[nodiscard]] DriveSimCockpitPose solve_drivesim_cockpit_pose(
    const anatomy::SkeletonRig& rig,
    const CockpitSpec& cockpit,
    const DriveSimControlInputs& inputs,
    bool enable_self_collision_guard = true) noexcept;

/// Deforms all 38 individual finger & thumb bones (`HandMeta1`, `HandProxP1..5`, `HandMidP2..5`,
/// `HandDistP1..5`) on an already-posed `ProceduralSkeleton` around their exact live CMC/MCP/PIP/DIP
/// joint pivots so every finger physically curls and locks around the steering rim, bar, lever, or knob!
void apply_drivesim_hand_articulation_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const DriveSimCockpitPose& pose,
    float floor_shift_y_m = 0.0f);

/// Builds a watertight 3D cockpit hardware mesh matching `cockpit` (circular car/bus wheel, F1 yoke +
/// paddles, or motorcycle handlebars + clutch/brake levers + fork crown; H-shifter, tall bus lever, or
/// sequential stick; 2/3 hanging pedals, bus floor pedals, or motorcycle footpegs + toe shifter).
[[nodiscard]] anatomy::ProceduralBoneMesh build_drivesim_cockpit_props_mesh(
    const anatomy::SkeletonRig& rig,
    const CockpitSpec& cockpit,
    const DriveSimControlInputs& inputs,
    float floor_shift_y_m = 0.0f);

}  // namespace bs::physics
