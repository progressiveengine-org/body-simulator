// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Whole-Body Procedural Human Animation State Machine & Real-Time WASD + 65+ Action Controller
 * (`bs_physics`, C++20/C++23).
 *
 * Provides:
 *   1. Complete procedural catalog of realistic adult human actions (65 baseline in CENSORED,
 *      67 in FULL) covering locomotion, floor postures, athletics/flexibility (including exact
 *      `hannah_vertical_split` kinematics), social gestures, daily life & full interactive
 *      garment lifecycle (undress pull-off, floor pickup, carry, toss/drop, put-on wear,
 *      held inspection), physiological reflexes, dance/expressive motions, and clinical/biofluid
 *      postures.
 *   2. Real-time WASD + Shift/Ctrl/Alt/Space + full keyboard chord (`Shift+`, `Ctrl+`, `Alt+`,
 *      `F1..F8`, `1..0`, `A-Z`, `[ ] , . Tab Esc`) + full mouse control (free gaze look,
 *      right-drag steering, left-click 3D world target gaze lock, `Alt+WASD` slow-walk/tiptoe,
 *      `Shift+Space` high-leap) with continuous heading & 3D position integration, banking lean,
 *      ballistic jump + knee-absorption landing, and phase-continuous Walk -> Jog -> Sprint gait.
 *   3. Critically damped inertialization transitions (`transition_tau_s ~ 0.14 s`) guaranteeing
 *      C^1 smooth, snap-free blending between arbitrary full-body actions.
 *   4. Dual-layer upper/lower body masking so gestures, garment carrying, daily actions, and
 *      reflexes play smoothly on the upper body while legs/pelvis continue full WASD locomotion.
 *   5. Always-on biological micro-life layer (respiratory ribcage/clavicle motion, spontaneous
 *      eye blinking, idle contrapposto weight shift, free/target head gaze) and strict anatomical
 *      ROM clamping across all 20 `bs::anatomy::RigJointId` joints.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "anatomy/skeleton_rig.h"
#include "physics/hair_dynamic_animator.h"
#include "physics/urinary_posture_biomechanics.h"

namespace bs::physics {

/// Keyboard modifier bitflags used for chord bindings and locomotion modifiers.
enum KeyModifierMask : uint8_t {
  ModNone = 0u,
  ModShift = 1u << 0u,
  ModCtrl = 1u << 1u,
  ModAlt = 1u << 2u,
};

/// High-level functional categories for the human action catalog.
enum class HumanActionCategory : uint8_t {
  Locomotion = 0u,
  PostureFloor = 1u,
  AthleticFlexibility = 2u,
  SocialGesture = 3u,
  DailyLife = 4u,
  PhysiologicalReflex = 5u,
  DanceExpressive = 6u,
  ClinicalBioFluid = 7u,
};

/// Coupled garment lifecycle phase reported per frame for XPBD clothing synchronization.
enum class GarmentLifecycleStage : uint8_t {
  None = 0u,
  UndressStrapsOff = 1u,
  UndressPullDown = 2u,
  UndressStepOut = 3u,
  OnFloor = 4u,
  PickUpFloor = 5u,
  HoldingInHand = 6u,
  DropToss = 7u,
  PutOnStepIn = 8u,
  PutOnPullUp = 9u,
  PutOnStrapsOn = 10u,
  InspectingHeld = 11u,
};

/// Canonical action identifiers for the whole-body human animation state machine.
/// Reproductive/autonomic-specific clinical actions are strictly compiled when BS_EDITION_FULL == 1.
enum class HumanActionId : uint16_t {
  // 1. Locomotion (10)
  IdleBreathe = 0u,
  WalkForward = 1u,
  WalkBackward = 2u,
  StrafeLeft = 3u,
  StrafeRight = 4u,
  Jog = 5u,
  Sprint = 6u,
  CrouchIdle = 7u,
  CrouchWalk = 8u,
  JumpAndLand = 9u,

  // 2. Postures & Floor (8)
  SitChair = 10u,
  SitCrossLegged = 11u,
  Kneel = 12u,
  SquatDeep = 13u,
  LieSupine = 14u,
  LieProne = 15u,
  LieSide = 16u,
  StandUp = 17u,

  // 3. Athletics & Flexibility (8)
  VerticalSplit = 18u,
  FrontSplit = 19u,
  OverheadStretch = 20u,
  ForwardFold = 21u,
  BackbendBridge = 22u,
  Pushup = 23u,
  LungeStretch = 24u,
  YogaTreeBalance = 25u,

  // 4. Social & Gestures (8, upper-body layerable)
  WaveHello = 26u,
  ClapHands = 27u,
  Shrug = 28u,
  CrossArms = 29u,
  HandsOnHips = 30u,
  PointForward = 31u,
  NodYes = 32u,
  ShakeHeadNo = 33u,

  // 5. Daily Life, Object & Interactive Garment Lifecycle Actions (14)
  ReachGrab = 34u,
  DrinkCup = 35u,
  EatBite = 36u,
  BrushHair = 37u,
  TiePonytail = 38u,
  CheckWatch = 39u,
  TypeKeyboard = 40u,
  GarmentPeelRemove = 41u,
  GarmentUndressPullOff = 42u,
  GarmentPickUpFloor = 43u,
  GarmentHoldCarry = 44u,
  GarmentDropToss = 45u,
  GarmentPutOnWear = 46u,
  GarmentInspectHeld = 47u,

  // 6. Physiological & Reflex Actions (8, upper-body layerable)
  DeepBreath = 48u,
  YawnStretch = 49u,
  Cough = 50u,
  Sneeze = 51u,
  ShiverCold = 52u,
  Laugh = 53u,
  ScratchHead = 54u,
  BlowNose = 55u,

  // 7. Dance & Expressive (4)
  SwayDance = 56u,
  SpinPirouette = 57u,
  HipSway = 58u,
  HairFlipSlow = 59u,

  // 8. Clinical & BioFluid-Coupled Actions (9 baseline + 2 FULL)
  UrinationSquat = 60u,
  UrinationStand = 61u,
  InspectForearmWound = 62u,
  TamponadePressWound = 63u,
  SalivaSwallow = 64u,
  UrinationSeatedContact = 65u,
  UrinationSeatedHover = 66u,
  UrinationDeepSquat = 67u,
  UrinationRimPerchSquat = 68u,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  AutonomicArousalBreath = 69u,
  PerinealSelfCheck = 70u,
#endif
};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
inline constexpr size_t kHumanActionCount = 71u;
#else
inline constexpr size_t kHumanActionCount = 69u;
#endif

/// Static metadata describing a single cataloged human action.
struct ActionMetadata {
  HumanActionId id = HumanActionId::IdleBreathe;
  const char* slug = "idle_breathe";
  const char* display_name = "Idle Breathe";
  HumanActionCategory category = HumanActionCategory::Locomotion;
  const char* default_hotkey = "0";
  bool looping = true;
  float default_duration_s = 4.0f;
  bool upper_body_layerable = false;
};

/// Keyboard chord binding mapping `(key_label, modifiers)` to a `HumanActionId`.
struct ActionHotkeyBinding {
  HumanActionId action = HumanActionId::IdleBreathe;
  const char* key_label = "0";      // Canonical base key ("1".."0", "A".."Z", "F1".."F8", "[", "]", ",", ".", "Tab")
  uint8_t modifiers = ModNone;      // Bitmask of ModShift | ModCtrl | ModAlt
  const char* chord_text = "0";     // Human-readable chord label (e.g., "Alt+1", "Shift+3", "Ctrl+2")
};

/// Real-time keyboard + modifier chord + mouse control state consumed per frame.
struct RealtimeInputState {
  float move_forward = 0.0f;        // [-1, +1]: W (+1) forward, S (-1) backward
  float move_right = 0.0f;          // [-1, +1]: D (+1) strafe right, A (-1) strafe left
  float turn_yaw = 0.0f;            // [-1, +1]: Q (+1, CCW left around +Y), E (-1, CW right)
  uint8_t key_modifiers = ModNone;  // Live Shift / Ctrl / Alt bitmask
  bool sprint = false;              // Shift modifier (sprint run + Shift+Space high leap)
  bool crouch = false;              // Ctrl / C modifier (crouch idle/walk)
  bool walk_slow = false;           // Alt modifier (Alt+WASD slow-walk / tiptoe)
  bool jump_pressed = false;        // Space trigger (ballistic jump; Shift+Space = high leap)

  // Mouse look, steering drag & 3D world click-target gaze control
  float mouse_dx = 0.0f;            // Relative horizontal mouse delta (pixels or normalized units)
  float mouse_dy = 0.0f;            // Relative vertical mouse delta (+down, -up)
  float look_yaw_deg = 0.0f;        // Direct head/gaze yaw offset [-65, +65] deg
  float look_pitch_deg = 0.0f;      // Direct head/gaze pitch offset [-35, +35] deg
  bool left_click = false;          // Left mouse click to lock/update context gaze target
  bool right_drag = false;          // Right mouse drag steers world heading via mouse_dx
  bool has_click_target = false;    // True when `click_world_pos` holds a valid 3D world pick
  std::array<float, 3> click_world_pos{0.0f, 0.0f, 0.0f};

  // Action triggers (explicit action ID or raw key label combined with `key_modifiers`)
  std::optional<HumanActionId> requested_action{};
  std::string_view pressed_key{};   // Optional live key press ("O", "1", "F1", "[", "Tab", "Esc")
  bool cancel_action = false;       // Immediately clears locked posture, upper action & gaze lock
};

/// Tuning parameters for `HumanActionController` locomotion, ballistics, mouse, and blending.
struct HumanActionConfig {
  float transition_tau_s = 0.14f;             // Critically damped transition time constant (s)
  float max_transition_deg_per_s = 460.0f;    // Transition angular speed cap (deg/s)
  float slow_walk_speed_m_s = 0.58f;          // Alt+WASD slow-walk / tiptoe speed (m/s)
  float walk_speed_m_s = 1.36f;               // Steady adult forward walk speed (m/s)
  float walk_backward_speed_m_s = 0.95f;      // Backward walk speed (m/s)
  float strafe_speed_m_s = 1.12f;             // Lateral strafe speed (m/s)
  float jog_speed_m_s = 2.45f;                // Jog speed threshold/target (m/s)
  float sprint_speed_m_s = 3.85f;             // Sprint speed target (m/s)
  float crouch_walk_speed_m_s = 0.72f;        // Crouched walk speed (m/s)
  float turn_rate_rad_s = 2.40f;              // Yaw turning speed at |turn_yaw| == 1 (rad/s)
  float jump_takeoff_vel_m_s = 3.05f;         // Standard jump vertical velocity (~0.47 m apex)
  float high_leap_vel_m_s = 3.92f;            // Shift+Space high-leap velocity (~0.78 m apex)
  float gravity_m_s2 = 9.81f;                 // Gravitational acceleration (m/s^2)
  float mouse_look_sensitivity_deg = 0.18f;   // Degrees per mouse delta unit for head gaze
  float mouse_turn_sensitivity_rad = 0.0045f; // Radians per mouse_dx unit when right_drag is held
  bool enable_micro_life = true;              // Enables continuous breathing, blinking & idle shift
};

/// Complete per-frame animated rig output ready for skeleton skinning and dynamic hair coupling.
struct HumanActionFrame {
  std::array<std::array<float, 3>, anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> world_pos_m{0.0f, 0.0f, 0.0f};
  float world_yaw_rad = 0.0f;
  float pelvis_y_offset_m = 0.0f;
  float speed_m_s = 0.0f;
  float gait_phase_rad = 0.0f;
  float stride_frequency_hz = 0.0f;
  float jaw_open_deg = 0.0f;
  float blink_01 = 0.0f;
  float breath_01 = 0.0f;
  float gaze_yaw_deg = 0.0f;
  float gaze_pitch_deg = 0.0f;
  bool has_gaze_target = false;
  std::array<float, 3> gaze_target_world_pos{0.0f, 0.0f, 0.0f};
  bool left_foot_grounded = true;
  bool right_foot_grounded = true;
  bool slow_walk_active = false;
  bool high_leap_active = false;
  HumanActionId active_base_action = HumanActionId::IdleBreathe;
  std::optional<HumanActionId> active_upper_action{};
  float upper_layer_weight_01 = 0.0f;
  GarmentLifecycleStage garment_stage = GarmentLifecycleStage::None;
  float garment_progress_01 = 0.0f;
  float foot_support_y_m = kPostureFloorSurfaceY;
  std::optional<UrinaryPostureKind> active_urinary_posture{};
};

/// Returns the complete static catalog of all compiled human actions.
[[nodiscard]] std::span<const ActionMetadata> all_human_actions() noexcept;

/// Returns the complete static hotkey chord table (`1..0`, `Shift+`, `Alt+`, `Ctrl+`, `F1..F8`, letters).
[[nodiscard]] std::span<const ActionHotkeyBinding> all_action_hotkey_bindings() noexcept;

/// Looks up an action mapped to `(key_label, modifiers)` (case-insensitive key matching).
[[nodiscard]] std::optional<HumanActionId> lookup_hotkey_action(
    std::string_view key_label,
    uint8_t modifiers = ModNone) noexcept;

/// Parses a chord string like `"Alt+1"`, `"Shift+2"`, `"Ctrl+3"`, `"F1"`, `"O"`, `"["`, `"Tab"`.
[[nodiscard]] std::optional<HumanActionId> parse_hotkey_chord(std::string_view chord) noexcept;

/// Returns true if `(key_label, modifiers)` represents the cancel key (`Esc` / `Escape`).
[[nodiscard]] bool is_cancel_hotkey(std::string_view key_label, uint8_t modifiers = ModNone) noexcept;

/// Looks up static metadata for `action` (falls back to `IdleBreathe` on invalid ID).
[[nodiscard]] const ActionMetadata& human_action_metadata(HumanActionId action) noexcept;

/// Human-readable ASCII name for `category`.
[[nodiscard]] const char* human_action_category_name(HumanActionCategory category) noexcept;

/// Parses a CLI slug or common alias (case-insensitive, `-` / spaces normalized to `_`).
[[nodiscard]] bool parse_human_action(std::string_view slug, HumanActionId& out_action) noexcept;

/// Convenience optional-returning overload for `parse_human_action`.
[[nodiscard]] std::optional<HumanActionId> parse_human_action(std::string_view slug) noexcept;

/// Physiological minimum Euler XYZ limits (deg) for rig joint index `0..19`.
[[nodiscard]] std::array<float, 3> human_joint_rom_min_deg(uint32_t joint_idx) noexcept;

/// Physiological maximum Euler XYZ limits (deg) for rig joint index `0..19`.
[[nodiscard]] std::array<float, 3> human_joint_rom_max_deg(uint32_t joint_idx) noexcept;

/// Clamps all 20 joint Euler angles strictly inside anatomical ROM bounds.
void clamp_human_pose_to_rom(
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg) noexcept;

/// Stateless single-action pose evaluation at `time_s` (ideal for CLI `--anim <action>` & audits).
/// If `duration_override_s <= 0`, uses the action's `default_duration_s`.
[[nodiscard]] HumanActionFrame evaluate_human_action_pose(
    HumanActionId action,
    float time_s,
    float duration_override_s = 0.0f) noexcept;

/// Maps any of the 6 ergonomic urinary postures to its corresponding `HumanActionId`.
[[nodiscard]] inline HumanActionId urinary_posture_to_action_id(UrinaryPostureKind posture) noexcept {
  switch (posture) {
    case UrinaryPostureKind::DiagnosticWideSquat: return HumanActionId::UrinationSquat;
    case UrinaryPostureKind::SeatedToiletContact: return HumanActionId::UrinationSeatedContact;
    case UrinaryPostureKind::SeatedToiletHover: return HumanActionId::UrinationSeatedHover;
    case UrinaryPostureKind::DeepFloorSquat: return HumanActionId::UrinationDeepSquat;
    case UrinaryPostureKind::ToiletRimPerchSquat: return HumanActionId::UrinationRimPerchSquat;
    case UrinaryPostureKind::StandingForwardAimed: return HumanActionId::UrinationStand;
  }
  return HumanActionId::UrinationSquat;
}

/// Maps a urinary `HumanActionId` back to its `UrinaryPostureKind` (or nullopt for other actions).
[[nodiscard]] inline std::optional<UrinaryPostureKind> action_id_to_urinary_posture(
    HumanActionId action) noexcept {
  switch (action) {
    case HumanActionId::UrinationSquat: return UrinaryPostureKind::DiagnosticWideSquat;
    case HumanActionId::UrinationSeatedContact: return UrinaryPostureKind::SeatedToiletContact;
    case HumanActionId::UrinationSeatedHover: return UrinaryPostureKind::SeatedToiletHover;
    case HumanActionId::UrinationDeepSquat: return UrinaryPostureKind::DeepFloorSquat;
    case HumanActionId::UrinationRimPerchSquat: return UrinaryPostureKind::ToiletRimPerchSquat;
    case HumanActionId::UrinationStand: return UrinaryPostureKind::StandingForwardAimed;
    default: return std::nullopt;
  }
}

/// Evaluates a parameterized ergonomic urinary posture frame (supporting seat contact, hover clearance,
/// full-flexion floor/rim-perch squats, standing pelvic-tilt/labial-tension steering, and wide squat).
[[nodiscard]] HumanActionFrame evaluate_urinary_posture_pose(
    UrinaryPostureKind posture,
    const UrinaryPostureControl& ctrl = {},
    float time_s = 0.0f) noexcept;

/// Converts a live `HumanActionFrame` into a `HairAnimPoseSample` for 1:1 coupling with
/// `HairDynamicAnimator::step_and_pose_custom`.
[[nodiscard]] HairAnimPoseSample to_hair_anim_pose(
    const HumanActionFrame& frame,
    const std::array<float, 3>& extra_wind_mps = {0.0f, 0.0f, 0.0f}) noexcept;

/// Stateful real-time whole-body human animation controller with WASD/modifier/mouse physics,
/// critically damped inertialization transitions, dual-layer blending, and biological micro-life.
class HumanActionController {
 public:
  explicit HumanActionController(const HumanActionConfig& config = {}) noexcept;

  /// Resets position, heading, velocity, timers, active actions, gaze, and spring states cleanly.
  void reset(
      const std::array<float, 3>& world_pos_m = {0.0f, 0.0f, 0.0f},
      float world_yaw_rad = 0.0f) noexcept;

  void set_config(const HumanActionConfig& config) noexcept { config_ = config; }
  [[nodiscard]] const HumanActionConfig& config() const noexcept { return config_; }

  /// Triggers a full-body or upper-body-layerable action directly.
  void trigger_action(HumanActionId action, bool force_restart = true) noexcept;

  /// Smoothly triggers any of the 6 ergonomic bathroom/urodynamic postures with biomechanical controls.
  void trigger_urinary_posture(
      UrinaryPostureKind posture,
      const UrinaryPostureControl& ctrl = {},
      bool force_restart = true) noexcept {
    urinary_posture_ctrl_ = ctrl;
    urinary_posture_ctrl_.kind = posture;
    has_custom_urinary_ctrl_ = true;
    trigger_action(urinary_posture_to_action_id(posture), force_restart);
  }

  /// Updates live ergonomic posture parameters (e.g. hover clearance, standing pelvic tilt/aim) smoothly.
  void set_urinary_posture_control(const UrinaryPostureControl& ctrl) noexcept {
    urinary_posture_ctrl_ = ctrl;
    has_custom_urinary_ctrl_ = true;
  }
  [[nodiscard]] const UrinaryPostureControl& urinary_posture_control() const noexcept {
    return urinary_posture_ctrl_;
  }
  [[nodiscard]] std::optional<UrinaryPostureKind> active_urinary_posture() const noexcept {
    return action_id_to_urinary_posture(active_base_action_);
  }

  /// Smoothly clears locked postures, active upper-body gestures, and click gaze lock.
  void cancel_actions() noexcept;

  /// Advances physics, locomotion, mouse gaze, state machine, micro-life, and springs by `dt_s`.
  [[nodiscard]] HumanActionFrame step(
      float dt_s,
      const RealtimeInputState& input = {}) noexcept;

  [[nodiscard]] const HumanActionFrame& current_frame() const noexcept { return current_frame_; }

 private:
  struct PoseState {
    std::array<std::array<float, 3>, anatomy::kRigJointCount> joint_euler_deg{};
    std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
    float pelvis_y_offset_m = 0.0f;
  };

  void absorb_transition_offset(const PoseState& next_raw) noexcept;
  void decay_transition_offsets(float dt_s) noexcept;

  HumanActionConfig config_{};
  HumanActionFrame current_frame_{};

  // World kinematics & locomotion state
  std::array<float, 3> world_pos_m_{0.0f, 0.0f, 0.0f};
  std::array<float, 2> vel_xz_m_s_{0.0f, 0.0f};
  float world_yaw_rad_ = 0.0f;
  float yaw_vel_rad_s_ = 0.0f;
  float bank_roll_deg_ = 0.0f;
  float gait_phase_rad_ = 0.0f;
  float stride_freq_hz_ = 0.0f;
  float crouch_blend_01_ = 0.0f;
  float slow_walk_blend_01_ = 0.0f;
  float loco_blend_01_ = 0.0f;

  // Ballistic jump & landing absorption state
  bool airborne_ = false;
  bool high_leap_active_ = false;
  bool prev_jump_pressed_ = false;
  float jump_y_m_ = 0.0f;
  float jump_vy_m_s_ = 0.0f;
  float active_jump_v0_m_s_ = 3.05f;
  float jump_elapsed_s_ = 0.0f;
  float landing_impact_01_ = 0.0f;
  float landing_timer_s_ = 10.0f;

  // Action state machine (base layer + upper-body overlay + chord edge tracking)
  HumanActionId active_base_action_ = HumanActionId::IdleBreathe;
  std::optional<HumanActionId> locked_base_action_{};
  float base_action_time_s_ = 0.0f;
  float prev_spin_angle_rad_ = 0.0f;

  std::optional<HumanActionId> active_upper_action_{};
  float upper_action_time_s_ = 0.0f;
  float upper_blend_01_ = 0.0f;
  std::optional<HumanActionId> last_input_requested_{};
  std::string last_pressed_key_{};
  uint8_t last_pressed_mods_ = ModNone;

  // Continuous micro-life, mouse gaze & click target state
  float sim_time_s_ = 0.0f;
  float breath_phase_rad_ = 0.0f;
  float blink_timer_s_ = 0.0f;
  float blink_interval_s_ = 3.8f;
  float mouse_look_yaw_deg_ = 0.0f;
  float mouse_look_pitch_deg_ = 0.0f;
  float smooth_look_yaw_deg_ = 0.0f;
  float smooth_look_pitch_deg_ = 0.0f;
  bool has_click_gaze_target_ = false;
  std::array<float, 3> click_gaze_target_m_{0.0f, 0.0f, 0.0f};

  // Critically damped inertialization buffers
  bool has_prev_output_ = false;
  PoseState prev_raw_{};
  PoseState prev_out_{};
  PoseState out_vel_{};
  PoseState offset_x_{};
  PoseState offset_v_{};

  // Optional parameterized ergonomic urinary posture control state
  bool has_custom_urinary_ctrl_ = false;
  UrinaryPostureControl urinary_posture_ctrl_{};
};

}  // namespace bs::physics
