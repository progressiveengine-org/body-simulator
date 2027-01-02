// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Whole-Body Procedural Human Animation State Machine & Real-Time WASD + 65+ Action Controller.
 */
#include "physics/human_action_animator.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kRad2Deg = 180.0f / kPi;
constexpr size_t kJoints = anatomy::kRigJointCount;

constexpr size_t kPelvis = 0u, kLumbar = 1u, kThorax = 2u, kCervical = 3u, kCranium = 4u, kMandible = 5u;
constexpr size_t kShoulderL = 6u, kShoulderR = 7u, kUpperArmL = 8u, kUpperArmR = 9u;
constexpr size_t kForearmL = 10u, kForearmR = 11u, kHandL = 12u, kHandR = 13u;
constexpr size_t kThighL = 14u, kThighR = 15u, kLowerLegL = 16u, kLowerLegR = 17u, kFootL = 18u, kFootR = 19u;

// Physiological Euler XYZ ROM limits [min, max] (deg) aligned with skeleton_rig.cpp + athletic split margin.
struct JointRom { std::array<float, 3> lo; std::array<float, 3> hi; };
constexpr std::array<JointRom, kJoints> kRomDeg{{
    {{-180.f, -180.f, -180.f}, {180.f, 180.f, 180.f}},  // 0  PelvisRoot
    {{ -28.f,  -24.f,  -25.f}, { 50.f,  24.f,  25.f}},  // 1  Lumbar
    {{ -24.f,  -35.f,  -25.f}, { 35.f,  35.f,  25.f}},  // 2  Thorax
    {{ -40.f,  -45.f,  -35.f}, { 45.f,  45.f,  35.f}},  // 3  Cervical
    {{ -25.f,  -40.f,  -18.f}, { 25.f,  40.f,  18.f}},  // 4  Cranium
    {{   0.f,   -8.f,   -5.f}, { 38.f,   8.f,   5.f}},  // 5  Mandible
    {{ -20.f,  -20.f,  -12.f}, { 15.f,  20.f,  28.f}},  // 6  ShoulderL
    {{ -20.f,  -20.f,  -28.f}, { 15.f,  20.f,  12.f}},  // 7  ShoulderR
    {{-165.f,  -75.f,  -22.f}, { 50.f,  85.f, 165.f}},  // 8  UpperArmL
    {{-165.f,  -85.f, -165.f}, { 50.f,  75.f,  22.f}},  // 9  UpperArmR
    {{-145.f,  -85.f,   -8.f}, {  0.f,  85.f,   8.f}},  // 10 ForearmL
    {{-145.f,  -85.f,   -8.f}, {  0.f,  85.f,   8.f}},  // 11 ForearmR
    {{ -75.f,  -20.f,  -30.f}, { 70.f,  20.f,  25.f}},  // 12 HandL
    {{ -75.f,  -20.f,  -25.f}, { 70.f,  20.f,  30.f}},  // 13 HandR
    {{-135.f,  -45.f,  -20.f}, { 60.f,  45.f,  60.f}},  // 14 ThighL (deep squat hip flexion)
    {{-135.f,  -45.f,  -60.f}, { 60.f,  45.f,  20.f}},  // 15 ThighR
    {{   0.f,  -15.f,   -4.f}, {145.f,  15.f,   4.f}},  // 16 LowerLegL
    {{   0.f,  -15.f,   -4.f}, {145.f,  15.f,   4.f}},  // 17 LowerLegR
    {{ -38.f,  -20.f,  -25.f}, { 50.f,  20.f,  25.f}},  // 18 FootL (deep squat dorsiflexion)
    {{ -38.f,  -20.f,  -25.f}, { 50.f,  20.f,  25.f}},  // 19 FootR
}};

using Cat = HumanActionCategory;
using Aid = HumanActionId;

constexpr std::array<ActionMetadata, kHumanActionCount> kActionCatalog{{
    {Aid::IdleBreathe, "idle_breathe", "Idle Breathe", Cat::Locomotion, "0", true, 4.0f, false},
    {Aid::WalkForward, "walk_forward", "Walk Forward", Cat::Locomotion, "W", true, 1.05f, false},
    {Aid::WalkBackward, "walk_backward", "Walk Backward", Cat::Locomotion, "S", true, 1.15f, false},
    {Aid::StrafeLeft, "strafe_left", "Strafe Left", Cat::Locomotion, "A", true, 0.95f, false},
    {Aid::StrafeRight, "strafe_right", "Strafe Right", Cat::Locomotion, "D", true, 0.95f, false},
    {Aid::Jog, "jog", "Jog", Cat::Locomotion, "W+Alt", true, 0.72f, false},
    {Aid::Sprint, "sprint", "Sprint", Cat::Locomotion, "W+Shift", true, 0.54f, false},
    {Aid::CrouchIdle, "crouch_idle", "Crouch Idle", Cat::Locomotion, "C", true, 3.5f, false},
    {Aid::CrouchWalk, "crouch_walk", "Crouch Walk", Cat::Locomotion, "C+W", true, 1.10f, false},
    {Aid::JumpAndLand, "jump_and_land", "Jump And Land", Cat::Locomotion, "Space", false, 0.95f, false},
    {Aid::SitChair, "sit_chair", "Sit Chair", Cat::PostureFloor, "1", true, 4.0f, false},
    {Aid::SitCrossLegged, "sit_cross_legged", "Sit Cross-Legged", Cat::PostureFloor, "2", true, 4.0f, false},
    {Aid::Kneel, "kneel", "Kneel", Cat::PostureFloor, "3", true, 4.0f, false},
    {Aid::SquatDeep, "squat_deep", "Squat Deep", Cat::PostureFloor, "4", true, 4.0f, false},
    {Aid::LieSupine, "lie_supine", "Lie Supine", Cat::PostureFloor, "5", true, 4.5f, false},
    {Aid::LieProne, "lie_prone", "Lie Prone", Cat::PostureFloor, "6", true, 4.5f, false},
    {Aid::LieSide, "lie_side", "Lie Side", Cat::PostureFloor, "7", true, 4.5f, false},
    {Aid::StandUp, "stand_up", "Stand Up", Cat::PostureFloor, "8", false, 1.40f, false},
    {Aid::VerticalSplit, "vertical_split", "Vertical Split", Cat::AthleticFlexibility, "F1", false, 4.2f, false},
    {Aid::FrontSplit, "front_split", "Front Split", Cat::AthleticFlexibility, "F2", false, 4.2f, false},
    {Aid::OverheadStretch, "overhead_stretch", "Overhead Stretch", Cat::AthleticFlexibility, "F3", false, 2.8f, false},
    {Aid::ForwardFold, "forward_fold", "Forward Fold", Cat::AthleticFlexibility, "F4", false, 3.2f, false},
    {Aid::BackbendBridge, "backbend_bridge", "Backbend Bridge", Cat::AthleticFlexibility, "F5", false, 4.0f, false},
    {Aid::Pushup, "pushup", "Pushup", Cat::AthleticFlexibility, "F6", true, 1.8f, false},
    {Aid::LungeStretch, "lunge_stretch", "Lunge Stretch", Cat::AthleticFlexibility, "F7", true, 3.4f, false},
    {Aid::YogaTreeBalance, "yoga_tree_balance", "Yoga Tree Balance", Cat::AthleticFlexibility, "F8", true, 4.5f, false},
    {Aid::WaveHello, "wave_hello", "Wave Hello", Cat::SocialGesture, "Shift+1", false, 2.2f, true},
    {Aid::ClapHands, "clap_hands", "Clap Hands", Cat::SocialGesture, "Shift+2", false, 2.0f, true},
    {Aid::Shrug, "shrug", "Shrug", Cat::SocialGesture, "Shift+3", false, 1.6f, true},
    {Aid::CrossArms, "cross_arms", "Cross Arms", Cat::SocialGesture, "Shift+4", true, 3.5f, true},
    {Aid::HandsOnHips, "hands_on_hips", "Hands On Hips", Cat::SocialGesture, "Shift+5", true, 3.5f, true},
    {Aid::PointForward, "point_forward", "Point Forward", Cat::SocialGesture, "Shift+6", false, 2.0f, true},
    {Aid::NodYes, "nod_yes", "Nod Yes", Cat::SocialGesture, "Shift+7", false, 1.5f, true},
    {Aid::ShakeHeadNo, "shake_head_no", "Shake Head No", Cat::SocialGesture, "Shift+8", false, 1.6f, true},
    {Aid::ReachGrab, "reach_grab", "Reach Grab", Cat::DailyLife, "R", false, 1.8f, true},
    {Aid::DrinkCup, "drink_cup", "Drink Cup", Cat::DailyLife, "T", false, 2.6f, true},
    {Aid::EatBite, "eat_bite", "Eat Bite", Cat::DailyLife, "Y", false, 2.8f, true},
    {Aid::BrushHair, "brush_hair", "Brush Hair", Cat::DailyLife, "H", false, 3.2f, true},
    {Aid::TiePonytail, "tie_ponytail", "Tie Ponytail", Cat::DailyLife, "J", false, 3.4f, true},
    {Aid::CheckWatch, "check_watch", "Check Watch", Cat::DailyLife, "K", false, 2.2f, true},
    {Aid::TypeKeyboard, "type_keyboard", "Type Keyboard", Cat::DailyLife, "L", true, 2.0f, true},
    {Aid::GarmentPeelRemove, "garment_peel_remove", "Garment Peel Remove", Cat::DailyLife, "Alt+7", false, 3.0f, true},
    {Aid::GarmentUndressPullOff, "garment_undress_pull_off", "Garment Undress Pull Off", Cat::DailyLife, "Alt+1", false, 4.4f, false},
    {Aid::GarmentPickUpFloor, "garment_pick_up_floor", "Garment Pick Up Floor", Cat::DailyLife, "Alt+2", false, 2.6f, false},
    {Aid::GarmentHoldCarry, "garment_hold_carry", "Garment Hold Carry", Cat::DailyLife, "Alt+6", true, 3.0f, true},
    {Aid::GarmentDropToss, "garment_drop_toss", "Garment Drop Toss", Cat::DailyLife, "Alt+4", false, 1.8f, true},
    {Aid::GarmentPutOnWear, "garment_put_on_wear", "Garment Put On Wear", Cat::DailyLife, "Alt+3", false, 4.6f, false},
    {Aid::GarmentInspectHeld, "garment_inspect_held", "Garment Inspect Held", Cat::DailyLife, "Alt+5", false, 3.0f, true},
    {Aid::DeepBreath, "deep_breath", "Deep Breath", Cat::PhysiologicalReflex, "B", false, 3.6f, true},
    {Aid::YawnStretch, "yawn_stretch", "Yawn Stretch", Cat::PhysiologicalReflex, "N", false, 3.2f, true},
    {Aid::Cough, "cough", "Cough", Cat::PhysiologicalReflex, "V", false, 1.6f, true},
    {Aid::Sneeze, "sneeze", "Sneeze", Cat::PhysiologicalReflex, "X", false, 1.8f, true},
    {Aid::ShiverCold, "shiver_cold", "Shiver Cold", Cat::PhysiologicalReflex, "Z", true, 2.4f, true},
    {Aid::Laugh, "laugh", "Laugh", Cat::PhysiologicalReflex, "M", false, 2.4f, true},
    {Aid::ScratchHead, "scratch_head", "Scratch Head", Cat::PhysiologicalReflex, ",", false, 2.2f, true},
    {Aid::BlowNose, "blow_nose", "Blow Nose", Cat::PhysiologicalReflex, ".", false, 2.6f, true},
    {Aid::SwayDance, "sway_dance", "Sway Dance", Cat::DanceExpressive, "]", true, 2.4f, false},
    {Aid::SpinPirouette, "spin_pirouette", "Spin Pirouette", Cat::DanceExpressive, "Tab", false, 2.2f, false},
    {Aid::HipSway, "hip_sway", "Hip Sway", Cat::DanceExpressive, "[", true, 2.2f, false},
    {Aid::HairFlipSlow, "hair_flip_slow", "Hair Flip Slow", Cat::DanceExpressive, "Alt+8", false, 2.4f, true},
    {Aid::UrinationSquat, "urination_squat", "Urination Squat", Cat::ClinicalBioFluid, "Ctrl+1", true, 4.0f, false},
    {Aid::UrinationStand, "urination_stand", "Urination Stand", Cat::ClinicalBioFluid, "Ctrl+2", true, 4.0f, false},
    {Aid::InspectForearmWound, "inspect_forearm_wound", "Inspect Forearm Wound", Cat::ClinicalBioFluid, "Ctrl+3", false, 3.0f, true},
    {Aid::TamponadePressWound, "tamponade_press_wound", "Tamponade Press Wound", Cat::ClinicalBioFluid, "Ctrl+4", true, 3.2f, true},
    {Aid::SalivaSwallow, "saliva_swallow", "Saliva Swallow", Cat::ClinicalBioFluid, "Ctrl+5", false, 1.6f, true},
    {Aid::UrinationSeatedContact, "urination_seated_contact", "Urination Seated Contact", Cat::ClinicalBioFluid, "Ctrl+Shift+1", true, 4.0f, false},
    {Aid::UrinationSeatedHover, "urination_seated_hover", "Urination Seated Hover", Cat::ClinicalBioFluid, "Ctrl+Shift+2", true, 4.0f, false},
    {Aid::UrinationDeepSquat, "urination_deep_squat", "Urination Deep Squat", Cat::ClinicalBioFluid, "Ctrl+Shift+3", true, 4.0f, false},
    {Aid::UrinationRimPerchSquat, "urination_rim_perch_squat", "Urination Rim Perch Squat", Cat::ClinicalBioFluid, "Ctrl+Shift+4", true, 4.0f, false},
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    {Aid::AutonomicArousalBreath, "autonomic_arousal_breath", "Autonomic Arousal Breath", Cat::ClinicalBioFluid, "Ctrl+8", true, 3.2f, true},
    {Aid::PerinealSelfCheck, "perineal_self_check", "Perineal Self Check", Cat::ClinicalBioFluid, "Ctrl+9", true, 3.8f, false},
#endif
}};

// Comprehensive keyboard + modifier chord bindings (`1..0`, `Shift+1..0`, `Alt+1..9`, `Ctrl+1..9`,
// `F1..F8`, letter keys `A-Z`, and `[ ] , . Tab`).
constexpr ActionHotkeyBinding kHotkeyBindings[] = {
    {Aid::SitChair, "1", ModNone, "1"}, {Aid::SitCrossLegged, "2", ModNone, "2"},
    {Aid::Kneel, "3", ModNone, "3"}, {Aid::SquatDeep, "4", ModNone, "4"},
    {Aid::LieSupine, "5", ModNone, "5"}, {Aid::LieProne, "6", ModNone, "6"},
    {Aid::LieSide, "7", ModNone, "7"}, {Aid::StandUp, "8", ModNone, "8"},
    {Aid::YogaTreeBalance, "9", ModNone, "9"}, {Aid::IdleBreathe, "0", ModNone, "0"},
    {Aid::WaveHello, "1", ModShift, "Shift+1"}, {Aid::ClapHands, "2", ModShift, "Shift+2"},
    {Aid::Shrug, "3", ModShift, "Shift+3"}, {Aid::CrossArms, "4", ModShift, "Shift+4"},
    {Aid::HandsOnHips, "5", ModShift, "Shift+5"}, {Aid::PointForward, "6", ModShift, "Shift+6"},
    {Aid::NodYes, "7", ModShift, "Shift+7"}, {Aid::ShakeHeadNo, "8", ModShift, "Shift+8"},
    {Aid::SwayDance, "9", ModShift, "Shift+9"}, {Aid::SpinPirouette, "0", ModShift, "Shift+0"},
    {Aid::GarmentUndressPullOff, "1", ModAlt, "Alt+1"}, {Aid::GarmentPickUpFloor, "2", ModAlt, "Alt+2"},
    {Aid::GarmentPutOnWear, "3", ModAlt, "Alt+3"}, {Aid::GarmentDropToss, "4", ModAlt, "Alt+4"},
    {Aid::GarmentInspectHeld, "5", ModAlt, "Alt+5"}, {Aid::GarmentHoldCarry, "6", ModAlt, "Alt+6"},
    {Aid::GarmentPeelRemove, "7", ModAlt, "Alt+7"}, {Aid::HairFlipSlow, "8", ModAlt, "Alt+8"},
    {Aid::HipSway, "9", ModAlt, "Alt+9"},
    {Aid::UrinationSquat, "1", ModCtrl, "Ctrl+1"}, {Aid::UrinationStand, "2", ModCtrl, "Ctrl+2"},
    {Aid::UrinationSeatedContact, "1", ModCtrl | ModShift, "Ctrl+Shift+1"}, {Aid::UrinationSeatedHover, "2", ModCtrl | ModShift, "Ctrl+Shift+2"},
    {Aid::UrinationDeepSquat, "3", ModCtrl | ModShift, "Ctrl+Shift+3"}, {Aid::UrinationRimPerchSquat, "4", ModCtrl | ModShift, "Ctrl+Shift+4"},
    {Aid::InspectForearmWound, "3", ModCtrl, "Ctrl+3"}, {Aid::TamponadePressWound, "4", ModCtrl, "Ctrl+4"},
    {Aid::SalivaSwallow, "5", ModCtrl, "Ctrl+5"}, {Aid::DeepBreath, "6", ModCtrl, "Ctrl+6"},
    {Aid::ShiverCold, "7", ModCtrl, "Ctrl+7"},
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    {Aid::AutonomicArousalBreath, "8", ModCtrl, "Ctrl+8"}, {Aid::PerinealSelfCheck, "9", ModCtrl, "Ctrl+9"},
#endif
    {Aid::VerticalSplit, "F1", ModNone, "F1"}, {Aid::FrontSplit, "F2", ModNone, "F2"},
    {Aid::OverheadStretch, "F3", ModNone, "F3"}, {Aid::ForwardFold, "F4", ModNone, "F4"},
    {Aid::BackbendBridge, "F5", ModNone, "F5"}, {Aid::Pushup, "F6", ModNone, "F6"},
    {Aid::LungeStretch, "F7", ModNone, "F7"}, {Aid::YogaTreeBalance, "F8", ModNone, "F8"},
    {Aid::ReachGrab, "R", ModNone, "R"}, {Aid::DrinkCup, "T", ModNone, "T"},
    {Aid::EatBite, "Y", ModNone, "Y"}, {Aid::BrushHair, "H", ModNone, "H"},
    {Aid::TiePonytail, "J", ModNone, "J"}, {Aid::CheckWatch, "K", ModNone, "K"},
    {Aid::TypeKeyboard, "L", ModNone, "L"}, {Aid::GarmentUndressPullOff, "O", ModNone, "O"},
    {Aid::GarmentPickUpFloor, "U", ModNone, "U"}, {Aid::GarmentPutOnWear, "P", ModNone, "P"},
    {Aid::GarmentDropToss, "G", ModNone, "G"}, {Aid::GarmentInspectHeld, "I", ModNone, "I"},
    {Aid::GarmentHoldCarry, "F", ModNone, "F"}, {Aid::DeepBreath, "B", ModNone, "B"},
    {Aid::YawnStretch, "N", ModNone, "N"}, {Aid::Cough, "V", ModNone, "V"},
    {Aid::Sneeze, "X", ModNone, "X"}, {Aid::ShiverCold, "Z", ModNone, "Z"},
    {Aid::Laugh, "M", ModNone, "M"}, {Aid::ScratchHead, ",", ModNone, ","},
    {Aid::BlowNose, ".", ModNone, "."}, {Aid::HipSway, "[", ModNone, "["},
    {Aid::SwayDance, "]", ModNone, "]"}, {Aid::SpinPirouette, "Tab", ModNone, "Tab"},
};

struct SlugAlias { const char* alias; HumanActionId id; };
constexpr SlugAlias kSlugAliases[] = {
    {"idle", Aid::IdleBreathe}, {"standing", Aid::IdleBreathe}, {"walk", Aid::WalkForward},
    {"run", Aid::Jog}, {"crouch", Aid::CrouchIdle}, {"jump", Aid::JumpAndLand},
    {"sit", Aid::SitChair}, {"sitting", Aid::SitChair}, {"squat", Aid::SquatDeep},
    {"supine", Aid::LieSupine}, {"prone", Aid::LieProne}, {"split", Aid::VerticalSplit},
    {"hannah_vertical_split", Aid::VerticalSplit}, {"overhead", Aid::OverheadStretch},
    {"stretch", Aid::OverheadStretch}, {"bridge", Aid::BackbendBridge}, {"lunge", Aid::LungeStretch},
    {"wave", Aid::WaveHello}, {"clap", Aid::ClapHands}, {"nod", Aid::NodYes},
    {"shake", Aid::ShakeHeadNo}, {"head_shake", Aid::ShakeHeadNo}, {"drink", Aid::DrinkCup},
    {"eat", Aid::EatBite}, {"yawn", Aid::YawnStretch}, {"hair_flip", Aid::HairFlipSlow},
    {"dance", Aid::SwayDance}, {"pirouette", Aid::SpinPirouette}, {"spin", Aid::SpinPirouette},
    {"undress", Aid::GarmentUndressPullOff}, {"take_off", Aid::GarmentUndressPullOff},
    {"pickup_garment", Aid::GarmentPickUpFloor}, {"pick_up_garment", Aid::GarmentPickUpFloor},
    {"carry_garment", Aid::GarmentHoldCarry}, {"hold_garment", Aid::GarmentHoldCarry},
    {"drop_garment", Aid::GarmentDropToss}, {"toss_garment", Aid::GarmentDropToss},
    {"put_on_garment", Aid::GarmentPutOnWear}, {"dress", Aid::GarmentPutOnWear},
    {"inspect_garment", Aid::GarmentInspectHeld}, {"diagnostic_wide_squat", Aid::UrinationSquat},
    {"seated_toilet_contact", Aid::UrinationSeatedContact}, {"seated_toilet_hover", Aid::UrinationSeatedHover},
    {"deep_floor_squat", Aid::UrinationDeepSquat}, {"toilet_rim_perch_squat", Aid::UrinationRimPerchSquat},
    {"standing_forward_aimed", Aid::UrinationStand},
};

enum class UpperMaskKind : uint8_t { BothArmsAndTorso = 0u, RightArmAndHead, RightArmOnly, LeftArmAndHead, HeadOnly };

struct EvalSample {
  std::array<std::array<float, 3>, kJoints> j{};
  std::array<float, 3> root_rot{0.0f, 0.0f, 0.0f};
  float pelvis_y = 0.0f, airborne_y = 0.0f, spin_yaw_rad = 0.0f, foot_support_y = kPostureFloorSurfaceY;
  float breath_override = -1.0f, blink_override = -1.0f, micro_life_scale = 1.0f;
  bool left_grounded = true, right_grounded = true;
  GarmentLifecycleStage garment_stage = GarmentLifecycleStage::None;
  float garment_progress_01 = 0.0f;
};

inline float clamp01(float x) noexcept { return std::clamp(x, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float sanitize_float(float x, float lo, float hi, float fb = 0.0f) noexcept {
  return std::isfinite(x) ? std::clamp(x, lo, hi) : fb;
}
inline float smootherstep(float e0, float e1, float x) noexcept {
  const float span = e1 - e0;
  const float t = (std::fabs(span) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / span);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
inline float hold_env(float u, float t_in, float t_out) noexcept {
  return smootherstep(0.0f, t_in, u) * (1.0f - smootherstep(t_out, 1.0f, u));
}
inline float bell(float u, float c, float hw) noexcept {
  const float d = std::fabs(u - c);
  if (d >= hw || hw <= 1e-6f) return 0.0f;
  const float q = 1.0f - d / hw;
  return q * q * q * (q * (q * 6.0f - 15.0f) + 10.0f);
}

inline void set_j(EvalSample& s, size_t idx, float rx, float ry, float rz) noexcept { s.j[idx] = {rx, ry, rz}; }
inline void set_sym(EvalSample& s, size_t l, size_t r, float rx, float ry_l, float rz_l) noexcept {
  s.j[l] = {rx, ry_l, rz_l};
  s.j[r] = {rx, -ry_l, -rz_l};
}
inline void set_spine_x(EvalSample& s, float lx, float tx, float cx, float hx) noexcept {
  s.j[kLumbar] = {lx, 0.0f, 0.0f};   s.j[kThorax] = {tx, 0.0f, 0.0f};
  s.j[kCervical] = {cx, 0.0f, 0.0f}; s.j[kCranium] = {hx, 0.0f, 0.0f};
}
inline void set_arms_sym(EvalSample& s, float ux, float uy_l, float uz_l, float ex, float ey_l = 0.0f) noexcept {
  set_sym(s, kUpperArmL, kUpperArmR, ux, uy_l, uz_l);
  set_sym(s, kForearmL, kForearmR, ex, ey_l, 0.0f);
}
inline void set_legs_sym(EvalSample& s, float hx, float hy_l, float hz_l, float kx, float ax) noexcept {
  set_sym(s, kThighL, kThighR, hx, hy_l, hz_l);
  set_sym(s, kLowerLegL, kLowerLegR, kx, 0.0f, 0.0f);
  set_sym(s, kFootL, kFootR, ax, 0.0f, 0.0f);
}

inline std::string normalize_key_token(std::string_view key) {
  size_t b = 0u, e = key.size();
  while (b < e && std::isspace(static_cast<unsigned char>(key[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(key[e - 1u]))) --e;
  std::string out;
  out.reserve(e - b);
  for (size_t i = b; i < e; ++i) out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(key[i]))));
  return out;
}

inline void set_relaxed_base(EvalSample& s, float t) noexcept {
  const float sw = std::sin(t * 0.85f), sw2 = std::cos(t * 0.43f);
  s.root_rot = {0.8f, sw * 1.6f, sw * 1.5f};
  set_j(s, kLumbar, -0.4f, -sw * 1.0f, -sw * 1.0f);
  set_j(s, kThorax, 0.8f, -sw * 1.2f, -sw * 1.1f);
  set_j(s, kCervical, 1.4f, sw * 1.1f + sw2 * 1.2f, -sw * 0.5f);
  set_j(s, kCranium, 1.6f, sw * 1.3f + sw2 * 1.4f, -sw * 0.6f);
  set_sym(s, kShoulderL, kShoulderR, 0.0f, 0.0f, -1.2f);
  set_sym(s, kUpperArmL, kUpperArmR, -4.0f, -8.0f, -4.5f);
  set_j(s, kForearmL, -8.0f - 1.5f * sw, 0.0f, 0.0f);
  set_j(s, kForearmR, -8.0f + 1.5f * sw, 0.0f, 0.0f);
  set_j(s, kThighL, -1.5f - sw * 1.2f, 2.0f, 1.8f + sw * 0.8f);
  set_j(s, kThighR, -1.5f + sw * 1.2f, -2.0f, -1.8f + sw * 0.8f);
  set_j(s, kLowerLegL, 3.0f + std::max(0.0f, sw) * 2.5f, 0.0f, 0.0f);
  set_j(s, kLowerLegR, 3.0f + std::max(0.0f, -sw) * 2.5f, 0.0f, 0.0f);
  set_sym(s, kFootL, kFootR, -1.5f, 0.0f, 0.0f);
}

// Multi-harmonic bipedal locomotion synthesizer (slow-walk/tiptoe, walk, jog, sprint, strafe, crouch-walk).
EvalSample eval_bipedal_gait(
    float phase_rad, float speed_norm, float dir_fwd, float dir_right,
    float crouch_01, float slow_walk_01) noexcept {
  EvalSample s{};
  const float ph = phase_rad, ph_r = ph + kPi;
  const float sL = std::sin(ph), cL = std::cos(ph), sR = std::sin(ph_r), cR = std::cos(ph_r);
  const float s2 = std::sin(2.0f * ph), c2 = std::cos(2.0f * ph);

  const float tip_w = slow_walk_01 * (1.0f - crouch_01);
  const float run_w = smootherstep(0.42f, 0.85f, speed_norm) * (1.0f - crouch_01) * (1.0f - tip_w);
  const float spr_w = smootherstep(0.72f, 1.0f, speed_norm) * (1.0f - crouch_01) * (1.0f - tip_w);
  const float amp = smootherstep(0.02f, 0.22f, speed_norm) * (1.0f - 0.42f * tip_w);
  const float fwd_mag = std::fabs(dir_fwd), lat_mag = std::fabs(dir_right);
  const float fwd_sgn = (dir_fwd >= 0.0f) ? 1.0f : -1.0f;

  const float lean = lerpf(3.0f, 14.5f, spr_w) * fwd_mag * (fwd_sgn > 0.0f ? 1.0f : 0.4f) + crouch_01 * 21.0f + tip_w * 5.0f;
  const float p_yaw = (5.0f + 6.5f * run_w) * sL * amp * (0.4f + 0.6f * fwd_mag);
  const float p_roll = (2.8f + 2.4f * run_w) * cL * amp - dir_right * 4.5f * amp;
  s.root_rot = {lean, p_yaw, p_roll};
  const float bob = (0.020f + 0.026f * run_w) * (1.0f - 0.55f * crouch_01) * (1.0f - 0.55f * tip_w) * amp;
  s.pelvis_y = -0.27f * crouch_01 + 0.025f * tip_w - 0.045f * run_w * amp - c2 * bob;

  const float sp_yaw = -p_yaw * 1.45f, glance = (dir_fwd < -0.25f) ? 16.0f : 0.0f;
  set_j(s, kLumbar, 2.5f + 5.5f * spr_w + 15.0f * crouch_01 + 3.0f * tip_w, sp_yaw * 0.40f, -p_roll * 0.45f);
  set_j(s, kThorax, 2.5f + 6.0f * spr_w + 10.0f * crouch_01 + 2.0f * tip_w, sp_yaw * 0.65f, -p_roll * 0.55f);
  set_j(s, kCervical, -lean * 0.48f - 10.0f * crouch_01, -sp_yaw * 0.45f + glance * 0.55f, 0.0f);
  set_j(s, kCranium, -lean * 0.30f - 6.0f * crouch_01, -sp_yaw * 0.35f + glance * 0.45f, 0.0f);

  auto pos_wave = [](float x) noexcept { const float t = 0.5f + 0.5f * x; return t * t; };
  auto leg_sag = [&](float p_leg, float& hx, float& kx, float& ax) {
    const float sp = std::sin(p_leg), cp = std::cos(p_leg);
    const float hip_lead = lerpf(24.0f, 60.0f, spr_w), hip_trail = lerpf(15.0f, 26.0f, spr_w);
    const float raw_h = -hip_lead * pos_wave(sp) + hip_trail * pos_wave(-sp);
    hx = raw_h * fwd_sgn * amp - 66.0f * crouch_01 - 10.0f * tip_w;
    kx = (4.0f + (lerpf(56.0f, 102.0f, spr_w) * pos_wave(-cp) +
                  lerpf(10.0f, 18.0f, run_w) * pos_wave(sp)) * amp) * (1.0f - 0.35f * crouch_01) +
         84.0f * crouch_01 + 14.0f * tip_w;
    ax = (pos_wave(-sp) * lerpf(16.0f, 30.0f, spr_w) - pos_wave(cp) * lerpf(8.0f, 15.0f, spr_w)) * amp -
         18.0f * crouch_01 + 16.0f * tip_w;
  };
  float hl = 0.0f, kl = 0.0f, al = 0.0f, hr = 0.0f, kr = 0.0f, ar = 0.0f;
  leg_sag(ph, hl, kl, al);
  leg_sag(ph_r, hr, kr, ar);

  const float sag_w = (fwd_mag + lat_mag > 1e-4f) ? (fwd_mag / (fwd_mag + lat_mag)) : 1.0f;
  const float st_l = lat_mag * amp * (6.0f + 18.0f * std::max(0.0f, sL));
  const float st_r = lat_mag * amp * (6.0f + 18.0f * std::max(0.0f, sR));
  set_j(s, kThighL, hl * sag_w - 14.0f * (1.0f - sag_w) * amp - 66.0f * crouch_01 * (1.0f - sag_w), 3.0f, 2.5f + st_l + 8.0f * crouch_01);
  set_j(s, kThighR, hr * sag_w - 14.0f * (1.0f - sag_w) * amp - 66.0f * crouch_01 * (1.0f - sag_w), -3.0f, -2.5f - st_r - 8.0f * crouch_01);
  set_j(s, kLowerLegL, std::max(kl * sag_w, lat_mag * amp * (16.0f + 22.0f * std::max(0.0f, -cL)) + 60.0f * crouch_01), 0.0f, 0.0f);
  set_j(s, kLowerLegR, std::max(kr * sag_w, lat_mag * amp * (16.0f + 22.0f * std::max(0.0f, -cR)) + 60.0f * crouch_01), 0.0f, 0.0f);
  set_j(s, kFootL, al * sag_w - 8.0f * (1.0f - sag_w) * amp, 0.0f, 0.0f);
  set_j(s, kFootR, ar * sag_w - 8.0f * (1.0f - sag_w) * amp, 0.0f, 0.0f);

  const float af = lerpf(20.0f, 58.0f, spr_w) * amp * (1.0f - 0.55f * crouch_01);
  const float ab = lerpf(16.0f, 44.0f, spr_w) * amp * (1.0f - 0.55f * crouch_01);
  auto aswing = [&](float d) { return (d >= 0.0f) ? (-af * d) : (ab * (-d)); };
  const float el_base = lerpf(-16.0f, -94.0f, run_w) - 36.0f * crouch_01 - 24.0f * (1.0f - sag_w) - 26.0f * tip_w;
  const float el_dyn = lerpf(10.0f, 18.0f, run_w) * amp;
  const float sh_abd = 4.0f + 9.0f * run_w + 10.0f * (1.0f - sag_w) + 8.0f * tip_w;
  set_j(s, kShoulderL, -2.0f * sR * run_w, -4.0f * sR * run_w, 2.0f * run_w);
  set_j(s, kShoulderR, -2.0f * sL * run_w, 4.0f * sL * run_w, -2.0f * run_w);
  set_j(s, kUpperArmL, aswing(sR * fwd_sgn) - 24.0f * crouch_01 - 12.0f * (1.0f - sag_w) - 10.0f * tip_w, -10.0f - 8.0f * run_w, sh_abd);
  set_j(s, kUpperArmR, aswing(sL * fwd_sgn) - 24.0f * crouch_01 - 12.0f * (1.0f - sag_w) - 10.0f * tip_w, 10.0f + 8.0f * run_w, -sh_abd);
  set_j(s, kForearmL, el_base - el_dyn * std::max(0.0f, sR), 0.0f, 0.0f);
  set_j(s, kForearmR, el_base - el_dyn * std::max(0.0f, sL), 0.0f, 0.0f);
  set_j(s, kHandL, -4.0f * s2 * run_w, 0.0f, 0.0f);
  set_j(s, kHandR, 4.0f * s2 * run_w, 0.0f, 0.0f);

  const float st_th = lerpf(-0.22f, 0.36f, run_w);
  s.left_grounded = (amp < 0.06f) ? true : (sL > st_th);
  s.right_grounded = (amp < 0.06f) ? true : (sR > st_th);
  return s;
}

UpperMaskKind upper_mask_for_action(HumanActionId action) noexcept {
  switch (action) {
    case Aid::NodYes: case Aid::ShakeHeadNo: case Aid::SalivaSwallow:
      return UpperMaskKind::HeadOnly;
    case Aid::GarmentHoldCarry:
      return UpperMaskKind::RightArmOnly;
    case Aid::WaveHello: case Aid::PointForward: case Aid::ReachGrab: case Aid::DrinkCup:
    case Aid::EatBite: case Aid::BrushHair: case Aid::ScratchHead: case Aid::BlowNose: case Aid::GarmentDropToss:
      return UpperMaskKind::RightArmAndHead;
    case Aid::CheckWatch:
      return UpperMaskKind::LeftArmAndHead;
    default:
      return UpperMaskKind::BothArmsAndTorso;
  }
}

float joint_upper_mask_weight(UpperMaskKind mask, size_t j) noexcept {
  if (j == kPelvis || j >= kThighL) return 0.0f;
  switch (mask) {
    case UpperMaskKind::HeadOnly:
      return (j == kCervical || j == kCranium || j == kMandible) ? 1.0f : (j == kThorax ? 0.25f : 0.0f);
    case UpperMaskKind::RightArmOnly:
      return (j == kShoulderR || j == kUpperArmR || j == kForearmR || j == kHandR) ? 1.0f : 0.0f;
    case UpperMaskKind::RightArmAndHead:
      if (j == kShoulderR || j == kUpperArmR || j == kForearmR || j == kHandR || j == kCervical || j == kCranium || j == kMandible) return 1.0f;
      return (j == kThorax) ? 0.70f : (j == kLumbar ? 0.30f : 0.0f);
    case UpperMaskKind::LeftArmAndHead:
      if (j == kShoulderL || j == kUpperArmL || j == kForearmL || j == kHandL || j == kCervical || j == kCranium || j == kMandible) return 1.0f;
      return (j == kThorax) ? 0.65f : (j == kLumbar ? 0.25f : 0.0f);
    case UpperMaskKind::BothArmsAndTorso:
      return (j == kLumbar) ? 0.40f : (j == kThorax ? 0.85f : 1.0f);
  }
  return 0.0f;
}

EvalSample eval_urinary_posture_sample(
    UrinaryPostureKind kind, const UrinaryPostureControl* opt_ctrl, float time_s) noexcept {
  UrinaryPostureControl c = (opt_ctrl != nullptr) ? *opt_ctrl : UrinaryPostureControl{};
  c.kind = kind;
  const UrinaryPostureSolution sol = evaluate_urinary_posture_biomechanics(c);
  EvalSample s{};
  s.j = sol.rig_pose.joint_euler_deg; s.root_rot = sol.rig_pose.root_rot_deg;
  s.pelvis_y = sol.rig_pose.pelvis_y_offset_m; s.foot_support_y = sol.rig_pose.foot_support_y_m;
  s.left_grounded = sol.rig_pose.left_foot_grounded; s.right_grounded = sol.rig_pose.right_foot_grounded;
  if (kind != UrinaryPostureKind::DiagnosticWideSquat) s.j[kThorax][0] += 0.6f * std::sin(time_s * 1.15f);
  return s;
}

EvalSample eval_action_sample(
    HumanActionId action, float time_s, float dur_s,
    float ext_gait_phase_rad, bool use_ext_gait_phase,
    const UrinaryPostureControl* opt_urinary_ctrl = nullptr) noexcept {
  const float d = std::max(0.25f, dur_s);
  const auto& meta = human_action_metadata(action);
  const float t_mod = meta.looping ? std::fmod(std::max(0.0f, time_s), d) : std::clamp(time_s, 0.0f, d);
  const float u = clamp01(t_mod / d);
  const float phi = use_ext_gait_phase ? ext_gait_phase_rad : (u * kTwoPi);

  EvalSample s{};
  set_relaxed_base(s, time_s);

  switch (action) {
    // 1. Locomotion (10)
    case Aid::IdleBreathe: return s;
    case Aid::WalkForward: return eval_bipedal_gait(phi, 0.36f, 1.0f, 0.0f, 0.0f, 0.0f);
    case Aid::WalkBackward: return eval_bipedal_gait(phi, 0.28f, -1.0f, 0.0f, 0.0f, 0.0f);
    case Aid::StrafeLeft: return eval_bipedal_gait(phi, 0.32f, 0.0f, -1.0f, 0.0f, 0.0f);
    case Aid::StrafeRight: return eval_bipedal_gait(phi, 0.32f, 0.0f, 1.0f, 0.0f, 0.0f);
    case Aid::Jog: return eval_bipedal_gait(phi, 0.66f, 1.0f, 0.0f, 0.0f, 0.0f);
    case Aid::Sprint: return eval_bipedal_gait(phi, 1.00f, 1.0f, 0.0f, 0.0f, 0.0f);
    case Aid::CrouchIdle: {
      s.pelvis_y = -0.28f + 0.008f * std::sin(time_s * 1.4f); s.root_rot = {22.f, 0.f, 0.f};
      set_spine_x(s, 16.f, 10.f, -18.f, -10.f); set_arms_sym(s, -30.f, -14.f, 10.f, -58.f);
      set_legs_sym(s, -76.f, 10.f, 12.f, 88.f, -19.f); return s;
    }
    case Aid::CrouchWalk: return eval_bipedal_gait(phi, 0.34f, 1.0f, 0.0f, 1.0f, 0.0f);
    case Aid::JumpAndLand: {
      const float prep = bell(u, 0.14f, 0.16f), land = bell(u, 0.80f, 0.18f), ck = std::max(prep * 0.85f, land);
      const float air_u = clamp01((u - 0.22f) / 0.50f), in_air = (u > 0.22f && u < 0.72f) ? 1.f : 0.f;
      const float arc = in_air * 4.f * air_u * (1.f - air_u), tuck = std::sin(kPi * air_u) * in_air;
      s.airborne_y = 0.42f * arc; s.pelvis_y = -0.18f * ck; s.root_rot = {18.f * ck + 6.f * arc, 0.f, 0.f};
      set_spine_x(s, 14.f * ck - 6.f * arc, 10.f * ck - 6.f * arc, -12.f * ck + 6.f * arc, -6.f * ck);
      set_sym(s, kShoulderL, kShoulderR, -10.f * arc, 0.f, 14.f * arc);
      set_arms_sym(s, 34.f * prep - 118.f * arc - 38.f * land, -10.f, 16.f * arc + 8.f * land, -38.f * prep - 36.f * arc - 48.f * land);
      set_legs_sym(s, -56.f * ck - 44.f * tuck, 6.f, 8.f, 68.f * ck + 72.f * tuck,
                   -16.f * ck + 34.f * bell(u, 0.25f, 0.09f) + 18.f * tuck);
      s.left_grounded = s.right_grounded = (in_air < 0.5f); return s;
    }

    // 2. Postures & Floor (8)
    case Aid::SitChair: {
      const float sh = std::sin(time_s * 0.7f);
      s.pelvis_y = -0.42f; s.root_rot = {-6.f, sh * 2.f, 0.f};
      set_j(s, kLumbar, 10.f, -sh, 0.f); set_j(s, kThorax, 6.f, -sh, 0.f);
      set_j(s, kCervical, -4.f, sh * 2.f, 0.f); set_j(s, kCranium, 1.f, sh * 2.f, 0.f);
      set_arms_sym(s, -26.f, -22.f, 8.f, -64.f); set_legs_sym(s, -88.f, 6.f, 8.f, 86.f, 2.f); return s;
    }
    case Aid::SitCrossLegged: {
      const float sw = std::sin(time_s * 0.65f);
      s.pelvis_y = -0.76f; s.root_rot = {-4.f, 0.f, sw * 1.2f};
      set_j(s, kLumbar, 8.f, 0.f, -sw * 0.8f); set_j(s, kThorax, 5.f, 0.f, -sw * 0.6f); set_j(s, kCervical, -3.f, 0.f, 0.f);
      set_arms_sym(s, -24.f, -24.f, 16.f, -62.f, 20.f); set_legs_sym(s, -96.f, 36.f, 44.f, 124.f, 20.f); return s;
    }
    case Aid::Kneel:
      s.pelvis_y = -0.44f; s.root_rot = {4.f, 0.f, 0.f}; set_spine_x(s, 4.f, 3.f, -3.f, 0.f);
      set_arms_sym(s, -18.f, -18.f, 6.f, -44.f); set_legs_sym(s, -14.f, 4.f, 6.f, 114.f, 38.f); return s;
    case Aid::SquatDeep:
      s.pelvis_y = -0.46f; s.root_rot = {20.f, 0.f, 0.f}; set_spine_x(s, 18.f, 12.f, -16.f, -10.f);
      set_arms_sym(s, -56.f, -14.f, 12.f, -46.f); set_legs_sym(s, -104.f, 18.f, 18.f, 118.f, -22.f); return s;
    case Aid::LieSupine:
      s.pelvis_y = -0.82f; s.root_rot = {-89.f, 0.f, 0.f};
      set_j(s, kLumbar, -3.f, 0.f, 0.f); set_j(s, kThorax, -2.f - 1.2f * std::sin(time_s * 1.1f), 0.f, 0.f);
      set_j(s, kCervical, 4.f, 0.f, 0.f); set_j(s, kCranium, 3.f, 2.f * std::sin(time_s * 0.4f), 0.f);
      set_arms_sym(s, 6.f, 8.f, 18.f, -14.f, 25.f); set_legs_sym(s, -4.f, 8.f, 7.f, 7.f, 14.f); return s;
    case Aid::LieProne:
      s.pelvis_y = -0.82f; s.root_rot = {89.f, 0.f, 0.f};
      set_j(s, kLumbar, -4.f, 0.f, 0.f); set_j(s, kThorax, -3.f, 0.f, 0.f);
      set_j(s, kCervical, -12.f, 32.f, 6.f); set_j(s, kCranium, -8.f, 24.f, 4.f);
      set_arms_sym(s, -110.f, 16.f, 28.f, -86.f); set_legs_sym(s, 4.f, -4.f, 5.f, 5.f, 28.f); return s;
    case Aid::LieSide:
      s.pelvis_y = -0.80f; s.root_rot = {0.f, 0.f, 88.f};
      set_j(s, kLumbar, 4.f, 0.f, -6.f); set_j(s, kThorax, 4.f, 0.f, -4.f);
      set_j(s, kCervical, 2.f, 0.f, -10.f); set_j(s, kCranium, 2.f, 0.f, -6.f);
      set_j(s, kUpperArmR, -114.f, -16.f, -18.f); set_j(s, kForearmR, -96.f, 0.f, 0.f);
      set_j(s, kUpperArmL, -44.f, -34.f, 14.f); set_j(s, kForearmL, -68.f, 0.f, 0.f);
      set_j(s, kThighL, -48.f, -8.f, -4.f); set_j(s, kLowerLegL, 62.f, 0.f, 0.f);
      set_j(s, kThighR, -22.f, 6.f, -4.f); set_j(s, kLowerLegR, 30.f, 0.f, 0.f);
      set_sym(s, kFootL, kFootR, 12.f, 0.f, 0.f); return s;
    case Aid::StandUp: {
      const float low = 1.f - smootherstep(0.08f, 0.92f, u), p = bell(u, 0.42f, 0.32f);
      s.pelvis_y = -0.64f * low; s.root_rot = {26.f * p + 8.f * low, 0.f, 0.f};
      set_spine_x(s, 18.f * p + 10.f * low, 12.f * p + 6.f * low, -18.f * p - 6.f * low, -10.f * p);
      set_arms_sym(s, -42.f * p - 20.f * low, -16.f * low, 10.f * low, -58.f * low - 26.f * p);
      set_legs_sym(s, -96.f * low - 18.f * p, 12.f * low, 14.f * low, 118.f * low + 12.f * p, -20.f * p - 8.f * low);
      return s;
    }

    // 3. Athletics & Flexibility (8)
    case Aid::VerticalSplit: {
      // Exact match to `hannah_vertical_split` pitch invariants during hold [0.28..0.72] with staged
      // C^2 single-leg weight transfer, raised-hip turnout, level sole, and bilateral shin grip.
      const float e = hold_env(u, 0.28f, 0.72f);
      const float wb = hold_env(u, 0.16f, 0.84f);   // Anticipatory standing-foot lateral balance shift
      const float wg = hold_env(u, 0.24f, 0.76f);   // Smooth bilateral lower-shin/ankle grip wrap
      s = EvalSample{}; s.micro_life_scale = 1.f - 0.85f * e;
      s.root_rot = {128.f * e, 0.f, -2.2f * wb};
      set_j(s, kLumbar, 30.f * e, 0.f, -1.5f * wb); set_j(s, kThorax, 14.f * e, 0.f, -1.9f * wb);
      set_j(s, kCervical, -34.f * e, 0.f, 1.4f * wb); set_j(s, kCranium, -24.f * e, 0.f, 0.9f * wb);
      set_sym(s, kShoulderL, kShoulderR, -12.f * e, 8.f * wg, 6.f * e);
      set_j(s, kUpperArmL, -94.f * e, -20.f * wg, -4.f * wg); set_j(s, kUpperArmR, -94.f * e, 22.f * wg, 8.f * wg);
      set_j(s, kForearmL, -36.f * wg, -22.f * wg, 0.f); set_j(s, kForearmR, -40.f * wg, 24.f * wg, 0.f);
      set_j(s, kHandL, 12.f * wg, 0.f, -14.f * wg); set_j(s, kHandR, 12.f * wg, 0.f, 14.f * wg);
      set_j(s, kThighL, -128.f * e, 3.5f * wb, 4.6f * wb);
      set_j(s, kThighR, 55.f * e, -16.5f * e, -6.2f * e);
      set_j(s, kFootL, 0.f, -0.5f * wb, 5.2f * wb); set_j(s, kFootR, 44.f * e, 0.f, 0.f);
      s.left_grounded = true; s.right_grounded = (e < 0.15f); return s;
    }
    case Aid::FrontSplit: {
      const float e = hold_env(u, 0.30f, 0.72f);
      s.pelvis_y = -0.78f * e; s.root_rot = {10.f * e, 0.f, 0.f}; set_spine_x(s, -6.f * e, -4.f * e, 2.f * e, 0.f);
      set_sym(s, kShoulderL, kShoulderR, 0.f, 0.f, 8.f * e); set_arms_sym(s, -12.f * e, 10.f * e, 56.f * e, -14.f * e);
      set_j(s, kThighL, -104.f * e, 4.f * e, 4.f * e); set_j(s, kThighR, 56.f * e, -4.f * e, -4.f * e);
      set_sym(s, kLowerLegL, kLowerLegR, 4.f * e, 0.f, 0.f); set_j(s, kFootL, 26.f * e, 0.f, 0.f); set_j(s, kFootR, 40.f * e, 0.f, 0.f);
      return s;
    }
    case Aid::OverheadStretch: {
      const float e = hold_env(u, 0.28f, 0.72f);
      s.pelvis_y = 0.035f * e; s.breath_override = clamp01(0.35f + 0.65f * e); s.root_rot = {-4.f * e, 0.f, 0.f};
      set_spine_x(s, -8.f * e, -8.f * e, -10.f * e, -6.f * e);
      set_sym(s, kShoulderL, kShoulderR, -18.f * e, 0.f, 24.f * e);
      set_arms_sym(s, -140.f * e, 12.f * e, 10.f * e, -10.f * e); set_sym(s, kFootL, kFootR, 18.f * e, 0.f, 0.f); return s;
    }
    case Aid::ForwardFold: {
      const float e = hold_env(u, 0.30f, 0.72f);
      s.pelvis_y = -0.04f * e; s.root_rot = {94.f * e, 0.f, 0.f}; set_spine_x(s, 26.f * e, 16.f * e, 14.f * e, 8.f * e);
      set_sym(s, kShoulderL, kShoulderR, -8.f * e, 0.f, 4.f * e); set_arms_sym(s, -98.f * e, -6.f * e, 6.f * e, -10.f * e);
      set_legs_sym(s, -94.f * e, 2.f, 4.f, 6.f * e, 0.f); return s;
    }
    case Aid::BackbendBridge: {
      const float e = hold_env(u, 0.30f, 0.72f);
      s.pelvis_y = -0.52f * e; s.root_rot = {-70.f * e, 0.f, 0.f}; set_spine_x(s, -18.f * e, -14.f * e, 14.f * e, 6.f * e);
      set_sym(s, kShoulderL, kShoulderR, -14.f * e, 0.f, 16.f * e); set_arms_sym(s, -138.f * e, 14.f * e, 18.f * e, -74.f * e);
      set_sym(s, kHandL, kHandR, -58.f * e, 0.f, 0.f); set_legs_sym(s, -12.f * e, 8.f * e, 12.f * e, 96.f * e, -18.f * e); return s;
    }
    case Aid::Pushup: {
      const float dip = 0.5f - 0.5f * std::cos(u * kTwoPi);
      s.pelvis_y = -0.62f - 0.16f * dip; s.root_rot = {76.f + 8.f * dip, 0.f, 0.f}; set_spine_x(s, -3.f, -2.f, -22.f, -12.f);
      set_sym(s, kShoulderL, kShoulderR, -6.f * (1.f - dip), 0.f, 8.f * dip);
      set_arms_sym(s, lerpf(-84.f, -26.f, dip), -10.f, lerpf(14.f, 44.f, dip), lerpf(-10.f, -98.f, dip));
      set_sym(s, kHandL, kHandR, -56.f, 0.f, 0.f); set_legs_sym(s, -4.f + 4.f * dip, 2.f, 4.f, 4.f, -22.f); return s;
    }
    case Aid::LungeStretch: {
      const float p = 0.5f - 0.5f * std::cos(u * kTwoPi);
      s.pelvis_y = -0.32f - 0.06f * p; s.root_rot = {10.f, 0.f, 0.f}; set_spine_x(s, -5.f, -4.f, 0.f, 0.f);
      set_arms_sym(s, -128.f, 10.f, 14.f, -18.f);
      set_j(s, kThighL, -82.f - 8.f * p, 6.f, 6.f); set_j(s, kThighR, 26.f + 6.f * p, -4.f, -6.f);
      set_j(s, kLowerLegL, 86.f + 8.f * p, 0.f, 0.f); set_j(s, kLowerLegR, 52.f + 8.f * p, 0.f, 0.f);
      set_j(s, kFootL, -10.f, 0.f, 0.f); set_j(s, kFootR, 28.f, 0.f, 0.f); return s;
    }
    case Aid::YogaTreeBalance: {
      const float bal = std::sin(time_s * 1.15f);
      s.root_rot = {1.f, 0.f, 2.5f + bal * 1.6f};
      set_j(s, kLumbar, -1.f, 0.f, -bal * 1.2f); set_j(s, kThorax, -2.f, 0.f, -bal);
      set_sym(s, kShoulderL, kShoulderR, -12.f, 0.f, 18.f); set_arms_sym(s, -138.f, 12.f, 16.f, -24.f, -20.f);
      set_j(s, kThighL, 0.f, 2.f, 2.f); set_j(s, kLowerLegL, 3.f, 0.f, 0.f);
      set_j(s, kThighR, -48.f, -36.f, -42.f); set_j(s, kLowerLegR, 114.f, 0.f, 0.f); set_j(s, kFootR, 28.f, 0.f, 0.f);
      s.left_grounded = true; s.right_grounded = false; return s;
    }

    // 4. Social & Gestures (8, upper-body layerable)
    case Aid::WaveHello: {
      const float e = hold_env(u, 0.22f, 0.78f), w = std::sin(u * 3.f * kTwoPi) * e;
      set_j(s, kThorax, -2.f * e, 6.f * e, -3.f * e); set_j(s, kCervical, -2.f * e, -4.f * e, 5.f * e);
      set_j(s, kCranium, -1.f * e, -4.f * e, 6.f * e); set_j(s, kMandible, 2.5f * e, 0.f, 0.f);
      set_j(s, kShoulderR, -10.f * e, 0.f, -18.f * e); set_j(s, kUpperArmR, -34.f * e, -28.f * e, -108.f * e);
      set_j(s, kForearmR, (-68.f + 18.f * w) * e, 24.f * e, 0.f); set_j(s, kHandR, -6.f * e, 0.f, 22.f * w); return s;
    }
    case Aid::ClapHands: {
      const float e = hold_env(u, 0.16f, 0.84f), c = std::pow(0.5f + 0.5f * std::sin(u * 4.f * kTwoPi), 2.f) * e;
      set_j(s, kThorax, 4.f * e, 0.f, 0.f); set_sym(s, kShoulderL, kShoulderR, -4.f * e, 0.f, 6.f * e);
      set_arms_sym(s, -36.f * e, (-18.f - 24.f * c) * e, (20.f - 16.f * c) * e, (-82.f - 10.f * c) * e, 20.f * e);
      set_sym(s, kHandL, kHandR, -10.f * c, 0.f, 0.f); return s;
    }
    case Aid::Shrug: {
      const float e = hold_env(u, 0.25f, 0.68f);
      set_j(s, kCervical, -4.f * e, 4.f * e, -8.f * e); set_j(s, kCranium, -3.f * e, 4.f * e, -10.f * e);
      set_sym(s, kShoulderL, kShoulderR, -6.f * e, 0.f, 22.f * e);
      set_arms_sym(s, -14.f * e, 24.f * e, 22.f * e, -68.f * e, -52.f * e);
      set_sym(s, kHandL, kHandR, -18.f * e, 0.f, 10.f * e); return s;
    }
    case Aid::CrossArms:
      set_j(s, kThorax, 2.f + 0.8f * std::sin(time_s * 1.4f), 0.f, 0.f); set_sym(s, kShoulderL, kShoulderR, 4.f, 0.f, 2.f);
      set_j(s, kUpperArmL, -22.f, -48.f, 8.f); set_j(s, kUpperArmR, -28.f, 48.f, -8.f);
      set_j(s, kForearmL, -106.f, 32.f, 0.f); set_j(s, kForearmR, -114.f, -32.f, 0.f);
      set_sym(s, kHandL, kHandR, 12.f, 0.f, 0.f); return s;
    case Aid::HandsOnHips:
      set_j(s, kLumbar, -3.f, 0.f, 0.f); set_j(s, kThorax, -4.f, 0.f, 0.f); set_sym(s, kShoulderL, kShoulderR, 4.f, 0.f, 4.f);
      set_arms_sym(s, 8.f, -42.f, 38.f, -84.f, 20.f); set_sym(s, kHandL, kHandR, -28.f, 0.f, -12.f); return s;
    case Aid::PointForward: {
      const float e = hold_env(u, 0.22f, 0.76f);
      set_j(s, kThorax, 2.f * e, 8.f * e, 0.f); set_j(s, kCervical, 0.f, -6.f * e, 0.f);
      set_j(s, kShoulderR, -6.f * e, 6.f * e, -6.f * e); set_j(s, kUpperArmR, -88.f * e, 4.f * e, -8.f * e);
      set_j(s, kForearmR, -8.f * e, 30.f * e, 0.f); set_j(s, kHandR, 4.f * e, 0.f, 0.f); return s;
    }
    case Aid::NodYes: {
      const float p = 20.f * (bell(u, 0.28f, 0.22f) + bell(u, 0.68f, 0.22f)) - 7.f * bell(u, 0.48f, 0.16f);
      set_spine_x(s, 0.f, p * 0.20f, p * 0.55f, p * 0.50f); return s;
    }
    case Aid::ShakeHeadNo: {
      const float y = std::sin(u * 2.f * kTwoPi) * 34.f * hold_env(u, 0.14f, 0.86f);
      set_j(s, kThorax, 0.f, y * 0.16f, 0.f); set_j(s, kCervical, 0.f, y * 0.55f, -y * 0.12f);
      set_j(s, kCranium, 0.f, y * 0.48f, -y * 0.14f); return s;
    }

    // 5. Daily Life, Object & Full Interactive Garment Lifecycle Actions (14)
    case Aid::ReachGrab: {
      const float r = bell(u, 0.44f, 0.36f), p = bell(u, 0.72f, 0.26f);
      set_j(s, kLumbar, 8.f * r, 6.f * r, 0.f); set_j(s, kThorax, 8.f * r, 10.f * r, 0.f);
      set_j(s, kCervical, -6.f * r, -8.f * r, 0.f); set_j(s, kShoulderR, -8.f * r, 10.f * r, -6.f * r);
      set_j(s, kUpperArmR, -82.f * r - 34.f * p, 10.f * r + 18.f * p, -10.f * r);
      set_j(s, kForearmR, -16.f * r - 74.f * p, 36.f * r, 0.f); set_j(s, kHandR, 14.f * p, 0.f, 0.f); return s;
    }
    case Aid::DrinkCup: {
      const float l = hold_env(u, 0.28f, 0.74f), sip = bell(u, 0.52f, 0.24f);
      set_j(s, kCervical, -10.f * sip, 0.f, 0.f); set_j(s, kCranium, -12.f * sip, 0.f, 0.f); set_j(s, kMandible, 6.5f * sip, 0.f, 0.f);
      set_j(s, kShoulderR, -6.f * l, 0.f, -8.f * l); set_j(s, kUpperArmR, -62.f * l, 34.f * l, -18.f * l);
      set_j(s, kForearmR, -118.f * l, -28.f * sip, 0.f); set_j(s, kHandR, -18.f * sip, 0.f, 16.f * sip); return s;
    }
    case Aid::EatBite: {
      const float l = bell(u, 0.26f, 0.24f), b = bell(u, 0.28f, 0.12f);
      const float ce = hold_env(u, 0.42f, 0.88f) * smootherstep(0.36f, 0.48f, u);
      const float ch = (0.5f - 0.5f * std::cos(u * 8.f * kTwoPi)) * ce;
      set_j(s, kCervical, 6.f * l, 0.f, 0.f); set_j(s, kMandible, 18.f * b + 11.f * ch, 0.f, 0.f);
      set_j(s, kUpperArmR, -54.f * l - 20.f * ce, 38.f * l + 18.f * ce, -16.f * l);
      set_j(s, kForearmR, -122.f * l - 58.f * ce, -18.f * l, 0.f); return s;
    }
    case Aid::BrushHair: {
      const float e = hold_env(u, 0.18f, 0.84f), st = 0.5f - 0.5f * std::cos(u * 3.f * kTwoPi);
      set_j(s, kCervical, 4.f * e, 8.f * e, -8.f * e); set_j(s, kCranium, 4.f * e, 6.f * e, -10.f * e);
      set_j(s, kShoulderR, -12.f * e, 0.f, -16.f * e);
      set_j(s, kUpperArmR, lerpf(-120.f, -46.f, st) * e, -26.f * e, (-46.f + 16.f * st) * e);
      set_j(s, kForearmR, lerpf(-116.f, -42.f, st) * e, 24.f * e, 0.f); set_j(s, kHandR, (-18.f + 26.f * st) * e, 0.f, 10.f * e); return s;
    }
    case Aid::TiePonytail: {
      const float e = hold_env(u, 0.22f, 0.78f), w = std::sin(u * 4.f * kTwoPi) * e;
      set_spine_x(s, 0.f, -4.f * e, -8.f * e, -4.f * e); set_sym(s, kShoulderL, kShoulderR, -12.f * e, 0.f, 18.f * e);
      set_j(s, kUpperArmL, (-126.f + 6.f * w) * e, 30.f * e, 50.f * e); set_j(s, kUpperArmR, (-126.f - 6.f * w) * e, -30.f * e, -50.f * e);
      set_j(s, kForearmL, (-124.f - 8.f * w) * e, 22.f * e, 0.f); set_j(s, kForearmR, (-124.f + 8.f * w) * e, -22.f * e, 0.f);
      set_j(s, kHandL, 16.f * w, 0.f, 12.f * w); set_j(s, kHandR, -16.f * w, 0.f, -12.f * w); return s;
    }
    case Aid::CheckWatch: {
      const float e = hold_env(u, 0.24f, 0.76f);
      set_j(s, kThorax, 4.f * e, -6.f * e, 0.f); set_j(s, kCervical, 14.f * e, 14.f * e, -4.f * e);
      set_j(s, kCranium, 14.f * e, 12.f * e, -4.f * e); set_j(s, kUpperArmL, -38.f * e, -42.f * e, 16.f * e);
      set_j(s, kForearmL, -98.f * e, 48.f * e, 0.f); set_j(s, kHandL, 8.f * e, 0.f, 0.f); return s;
    }
    case Aid::TypeKeyboard: {
      const float tl = std::sin(time_s * 28.f), tr = std::sin(time_s * 33.f + 1.1f);
      set_spine_x(s, 0.f, 5.f, 10.f, 8.f); set_sym(s, kUpperArmL, kUpperArmR, -24.f, -16.f, 10.f);
      set_j(s, kForearmL, -90.f + 2.f * tl, 42.f, 0.f); set_j(s, kForearmR, -90.f + 2.f * tr, -42.f, 0.f);
      set_j(s, kHandL, -10.f + 8.f * tl, 0.f, 4.f * tr); set_j(s, kHandR, -10.f + 8.f * tr, 0.f, -4.f * tl); return s;
    }
    case Aid::GarmentPeelRemove: {
      const float g = hold_env(u, 0.22f, 0.78f), lp = smootherstep(0.24f, 0.68f, u) * (1.f - smootherstep(0.74f, 0.96f, u));
      s.garment_stage = (u < 0.75f) ? GarmentLifecycleStage::UndressPullDown : GarmentLifecycleStage::OnFloor; s.garment_progress_01 = u;
      set_spine_x(s, 24.f * lp, 16.f * lp + 4.f * g, 14.f * g + 8.f * lp, 10.f * g);
      set_sym(s, kShoulderL, kShoulderR, -6.f * lp, 0.f, -4.f * lp);
      set_arms_sym(s, -18.f * g - 38.f * lp, -32.f * g + 18.f * lp, 22.f * g - 12.f * lp, lerpf(-78.f, -18.f, lp) * g, 26.f * g);
      set_sym(s, kHandL, kHandR, -20.f * g, 0.f, -10.f * g); return s;
    }
    case Aid::GarmentUndressPullOff: {
      // 4-stage full-body undress: straps off -> pull down -> step L/R legs out -> drops onto floor.
      const float st = bell(u, 0.14f, 0.14f), pl = bell(u, 0.40f, 0.22f), sl = bell(u, 0.62f, 0.11f), sr = bell(u, 0.76f, 0.11f);
      s.garment_progress_01 = u;
      s.garment_stage = (u < 0.24f) ? GarmentLifecycleStage::UndressStrapsOff
                      : (u < 0.54f) ? GarmentLifecycleStage::UndressPullDown
                      : (u < 0.82f) ? GarmentLifecycleStage::UndressStepOut : GarmentLifecycleStage::OnFloor;
      s.pelvis_y = -0.14f * pl; s.root_rot = {20.f * pl + 6.f * (sl + sr), 0.f, 6.f * sl - 6.f * sr};
      set_j(s, kLumbar, 24.f * pl + 6.f * (sl + sr), 0.f, -4.f * sl + 4.f * sr);
      set_j(s, kThorax, 16.f * pl + 4.f * st, 0.f, -3.f * sl + 3.f * sr);
      set_j(s, kCervical, 14.f * (pl + 0.35f * (sl + sr)) + 8.f * st, 0.f, 0.f);
      set_j(s, kCranium, 10.f * (pl + 0.35f * (sl + sr)), 0.f, 0.f);
      set_sym(s, kShoulderL, kShoulderR, -10.f * st - 6.f * pl, 0.f, 14.f * st - 4.f * pl);
      set_arms_sym(s, -104.f * st - 66.f * pl - 16.f * (sl + sr), -28.f * st - 14.f * pl,
                   30.f * st + 12.f * pl + 24.f * (sl + sr), -118.f * st - 26.f * pl - 34.f * (sl + sr), 20.f * pl);
      set_sym(s, kHandL, kHandR, -22.f * (st + pl), 0.f, 0.f);
      set_j(s, kThighL, -36.f * pl - 56.f * sl, 4.f, 6.f + 12.f * sl); set_j(s, kThighR, -36.f * pl - 56.f * sr, -4.f, -6.f - 12.f * sr);
      set_j(s, kLowerLegL, 38.f * pl + 84.f * sl, 0.f, 0.f); set_j(s, kLowerLegR, 38.f * pl + 84.f * sr, 0.f, 0.f);
      set_j(s, kFootL, -10.f * pl + 22.f * sl, 0.f, 0.f); set_j(s, kFootR, -10.f * pl + 22.f * sr, 0.f, 0.f);
      s.left_grounded = (sl < 0.35f); s.right_grounded = (sr < 0.35f); return s;
    }
    case Aid::GarmentPickUpFloor: {
      const float b = bell(u, 0.44f, 0.40f), h = smootherstep(0.50f, 0.85f, u);
      s.garment_progress_01 = u; s.garment_stage = (u < 0.56f) ? GarmentLifecycleStage::PickUpFloor : GarmentLifecycleStage::HoldingInHand;
      s.pelvis_y = -0.40f * b; s.root_rot = {34.f * b, -8.f * b, 0.f};
      set_j(s, kLumbar, 24.f * b, 4.f * b, 0.f); set_j(s, kThorax, 16.f * b, 6.f * b, 0.f);
      set_j(s, kCervical, 10.f * b, -4.f * b, 0.f); set_j(s, kCranium, 8.f * b, 0.f, 0.f);
      set_j(s, kUpperArmL, 14.f * b - 4.f * (1.f - b), -8.f, 16.f * b); set_j(s, kForearmL, -22.f * b - 8.f * (1.f - b), 0.f, 0.f);
      set_j(s, kShoulderR, -10.f * b, 8.f * b, -6.f * h);
      set_j(s, kUpperArmR, -92.f * b - 26.f * h, 18.f * b + 22.f * h, -10.f * b - 14.f * h);
      set_j(s, kForearmR, -18.f * b - 76.f * h, 20.f * h, 0.f); set_j(s, kHandR, -24.f * b - 16.f * h, 0.f, -6.f * h);
      set_j(s, kThighL, -84.f * b, 8.f * b, 10.f * b); set_j(s, kThighR, -78.f * b, -8.f * b, -10.f * b);
      set_j(s, kLowerLegL, 96.f * b, 0.f, 0.f); set_j(s, kLowerLegR, 92.f * b, 0.f, 0.f); set_sym(s, kFootL, kFootR, -18.f * b, 0.f, 0.f);
      return s;
    }
    case Aid::GarmentHoldCarry: {
      const float bob = std::sin(time_s * 1.9f);
      s.garment_stage = GarmentLifecycleStage::HoldingInHand; s.garment_progress_01 = 1.0f;
      set_j(s, kShoulderR, -2.f, 4.f, -4.f); set_j(s, kUpperArmR, -26.f + 2.f * bob, 22.f, -16.f);
      set_j(s, kForearmR, -76.f + 3.f * bob, 18.f, 0.f); set_j(s, kHandR, -18.f, 0.f, -8.f); return s;
    }
    case Aid::GarmentDropToss: {
      const float w = bell(u, 0.22f, 0.20f), ts = bell(u, 0.52f, 0.26f);
      s.garment_progress_01 = u; s.garment_stage = (u < 0.62f) ? GarmentLifecycleStage::DropToss : GarmentLifecycleStage::OnFloor;
      set_j(s, kThorax, 4.f * ts, -8.f * w + 12.f * ts, 0.f); set_j(s, kCervical, 6.f * ts, -6.f * ts, 0.f);
      set_j(s, kShoulderR, -6.f * ts, 8.f * ts, -8.f * ts);
      set_j(s, kUpperArmR, 12.f * w - 76.f * ts, 14.f * w + 10.f * ts, -20.f * w - 14.f * ts);
      set_j(s, kForearmR, -86.f * w - 22.f * ts, 18.f * ts, 0.f); set_j(s, kHandR, -24.f * w + 28.f * ts, 0.f, 0.f); return s;
    }
    case Aid::GarmentPutOnWear: {
      // 4-stage dressing inverse: step legs in -> pull up over hips/torso -> straps onto shoulders -> settle.
      const float sl = bell(u, 0.14f, 0.12f), sr = bell(u, 0.28f, 0.12f), sa = sl + sr;
      const float pu = bell(u, 0.52f, 0.22f), st = bell(u, 0.78f, 0.16f);
      s.garment_progress_01 = u;
      s.garment_stage = (u < 0.36f) ? GarmentLifecycleStage::PutOnStepIn
                      : (u < 0.68f) ? GarmentLifecycleStage::PutOnPullUp
                      : (u < 0.90f) ? GarmentLifecycleStage::PutOnStrapsOn : GarmentLifecycleStage::None;
      s.pelvis_y = -0.10f * pu; s.root_rot = {14.f * sa + 16.f * pu, 0.f, 6.f * sl - 6.f * sr};
      set_j(s, kLumbar, 16.f * sa + 18.f * pu, 0.f, -4.f * sl + 4.f * sr);
      set_j(s, kThorax, 12.f * sa + 12.f * pu - 4.f * st, 0.f, -3.f * sl + 3.f * sr);
      set_j(s, kCervical, 14.f * sa + 10.f * pu - 4.f * st, 0.f, 0.f); set_j(s, kCranium, 10.f * sa + 6.f * pu, 0.f, 0.f);
      set_sym(s, kShoulderL, kShoulderR, -6.f * pu - 12.f * st, 0.f, 8.f * pu + 16.f * st);
      set_arms_sym(s, -56.f * sa - 44.f * pu - 108.f * st, -18.f * sa - 24.f * pu - 30.f * st,
                   14.f * sa + 18.f * pu + 30.f * st, -34.f * sa - 82.f * pu - 120.f * st, 22.f * pu);
      set_sym(s, kHandL, kHandR, -18.f * (sa + pu + st), 0.f, 0.f);
      set_j(s, kThighL, -58.f * sl - 22.f * pu, 4.f, 6.f + 12.f * sl); set_j(s, kThighR, -58.f * sr - 22.f * pu, -4.f, -6.f - 12.f * sr);
      set_j(s, kLowerLegL, 86.f * sl + 24.f * pu, 0.f, 0.f); set_j(s, kLowerLegR, 86.f * sr + 24.f * pu, 0.f, 0.f);
      set_j(s, kFootL, 22.f * sl - 6.f * pu, 0.f, 0.f); set_j(s, kFootR, 22.f * sr - 6.f * pu, 0.f, 0.f);
      s.left_grounded = (sl < 0.35f); s.right_grounded = (sr < 0.35f); return s;
    }
    case Aid::GarmentInspectHeld: {
      const float e = hold_env(u, 0.22f, 0.78f), sc = std::sin(u * 2.f * kTwoPi) * e;
      s.garment_stage = GarmentLifecycleStage::InspectingHeld; s.garment_progress_01 = u;
      set_j(s, kThorax, 4.f * e, 4.f * sc, 0.f); set_j(s, kCervical, 12.f * e, 10.f * sc, -3.f * sc);
      set_j(s, kCranium, 8.f * e, 10.f * sc, -3.f * sc); set_sym(s, kShoulderL, kShoulderR, -6.f * e, 0.f, 6.f * e);
      set_j(s, kUpperArmL, (-58.f + 8.f * sc) * e, -22.f * e, 22.f * e); set_j(s, kUpperArmR, (-58.f - 8.f * sc) * e, 22.f * e, -22.f * e);
      set_j(s, kForearmL, -74.f * e, (36.f + 16.f * sc) * e, 0.f); set_j(s, kForearmR, -74.f * e, (-36.f + 16.f * sc) * e, 0.f);
      set_j(s, kHandL, (-10.f + 12.f * sc) * e, 0.f, 0.f); set_j(s, kHandR, (-10.f - 12.f * sc) * e, 0.f, 0.f); return s;
    }

    // 6. Physiological & Reflex Actions (8, upper-body layerable)
    case Aid::DeepBreath: {
      const float in = smootherstep(0.f, 0.48f, u) * (1.f - smootherstep(0.58f, 1.f, u));
      s.breath_override = in; set_spine_x(s, -4.f * in, -10.f * in, -6.f * in, 0.f); set_j(s, kMandible, 3.f * in, 0.f, 0.f);
      set_sym(s, kShoulderL, kShoulderR, -4.f * in, 0.f, 12.f * in); set_sym(s, kUpperArmL, kUpperArmR, 6.f * in, 10.f * in, 8.f * in); return s;
    }
    case Aid::YawnStretch: {
      const float e = hold_env(u, 0.30f, 0.72f);
      s.breath_override = e; s.blink_override = 0.70f * e; set_spine_x(s, -8.f * e, -10.f * e, -12.f * e, -8.f * e);
      set_j(s, kMandible, 32.f * e, 0.f, 0.f); set_sym(s, kShoulderL, kShoulderR, -12.f * e, 0.f, 20.f * e);
      set_arms_sym(s, -126.f * e, 16.f * e, 38.f * e, -34.f * e); return s;
    }
    case Aid::Cough: {
      const float sh = hold_env(u, 0.16f, 0.80f), b = bell(u, 0.34f, 0.12f) + 0.85f * bell(u, 0.60f, 0.12f);
      s.blink_override = clamp01(0.85f * b); set_spine_x(s, 10.f * b, 18.f * b + 4.f * sh, 14.f * b, 10.f * b);
      set_j(s, kMandible, 18.f * b, 0.f, 0.f); set_j(s, kShoulderR, -6.f * sh, 0.f, -10.f * sh);
      set_j(s, kUpperArmR, -68.f * sh, 44.f * sh, -16.f * sh); set_j(s, kForearmR, -120.f * sh, 24.f * sh, 0.f); return s;
    }
    case Aid::Sneeze: {
      const float g = bell(u, 0.28f, 0.24f), b = bell(u, 0.52f, 0.13f), a = hold_env(u, 0.26f, 0.82f);
      s.breath_override = clamp01(g); s.blink_override = clamp01(0.35f * g + b);
      set_spine_x(s, -8.f * g + 16.f * b, -10.f * g + 24.f * b, -22.f * g + 26.f * b, -16.f * g + 18.f * b);
      set_j(s, kMandible, 14.f * g + 24.f * b, 0.f, 0.f); set_j(s, kShoulderR, -8.f * a, 0.f, -14.f * a);
      set_j(s, kUpperArmR, -74.f * a, 48.f * a, -18.f * a); set_j(s, kForearmR, -122.f * a, 32.f * a, 0.f); return s;
    }
    case Aid::ShiverCold: {
      const float env = 0.55f + 0.45f * std::sin(time_s * 2.7f);
      const float t1 = std::sin(time_s * 62.f) * env, t2 = std::sin(time_s * 54.f + 1.3f) * env;
      set_j(s, kThorax, 10.f + 1.2f * t1, 1.5f * t2, 0.f); set_j(s, kCervical, 6.f, 2.2f * t1, 1.6f * t2);
      set_j(s, kMandible, 2.5f + 2.5f * std::fabs(t1), 0.f, 0.f); set_sym(s, kShoulderL, kShoulderR, 4.f, 0.f, 15.f + 2.8f * t1);
      set_j(s, kUpperArmL, -24.f + 2.f * t2, -44.f, 8.f); set_j(s, kUpperArmR, -28.f - 2.f * t2, 44.f, -8.f);
      set_j(s, kForearmL, -108.f + 3.f * t1, 20.f, 0.f); set_j(s, kForearmR, -112.f - 3.f * t1, -20.f, 0.f); return s;
    }
    case Aid::Laugh: {
      const float e = hold_env(u, 0.14f, 0.84f), ha = (0.5f + 0.5f * std::sin(u * 6.f * kTwoPi)) * e;
      set_spine_x(s, (-3.f + 4.f * ha) * e, (-4.f + 7.f * ha) * e, (-10.f + 5.f * ha) * e, (-8.f + 4.f * ha) * e);
      set_j(s, kMandible, (10.f + 14.f * ha) * e, 0.f, 0.f); set_sym(s, kShoulderL, kShoulderR, 0.f, 0.f, (4.f + 9.f * ha) * e);
      set_arms_sym(s, -16.f * e, -12.f * e, 10.f * e, (-54.f - 10.f * ha) * e); return s;
    }
    case Aid::ScratchHead: {
      const float e = hold_env(u, 0.22f, 0.78f), osc = std::sin(u * 5.f * kTwoPi) * e;
      set_j(s, kCervical, 4.f * e, -6.f * e, 6.f * e); set_j(s, kCranium, 4.f * e, -4.f * e, 8.f * e);
      set_j(s, kShoulderR, -10.f * e, 0.f, -14.f * e); set_j(s, kUpperArmR, -114.f * e, -22.f * e, -46.f * e);
      set_j(s, kForearmR, (-126.f + 7.f * osc) * e, 18.f * e, 0.f); set_j(s, kHandR, 14.f * osc, 0.f, 8.f * osc); return s;
    }
    case Aid::BlowNose: {
      const float e = hold_env(u, 0.22f, 0.78f), pf = bell(u, 0.42f, 0.12f) + bell(u, 0.62f, 0.12f);
      s.blink_override = clamp01(0.75f * pf); set_spine_x(s, 0.f, 6.f * pf + 3.f * e, 10.f * e + 4.f * pf, 6.f * e);
      set_j(s, kShoulderR, -6.f * e, 0.f, -8.f * e); set_j(s, kUpperArmR, -64.f * e, 42.f * e, -18.f * e);
      set_j(s, kForearmR, -124.f * e, 16.f * e, 0.f); set_j(s, kHandR, 10.f * e, 0.f, 0.f); return s;
    }

    // 7. Dance & Expressive (4)
    case Aid::SwayDance: {
      const float w1 = std::sin(u * kTwoPi), w2 = std::sin(2.f * u * kTwoPi), bn = 0.5f - 0.5f * std::cos(2.f * u * kTwoPi);
      s.pelvis_y = -0.045f * bn; s.root_rot = {2.f, 10.f * w1, 6.f * w1};
      set_j(s, kLumbar, 2.f, -6.f * w1, -4.5f * w1); set_j(s, kThorax, 2.f + 3.f * w2, -10.f * w1, -5.5f * w1);
      set_j(s, kCervical, 2.f * w2, 8.f * w1, 4.f * w1); set_j(s, kCranium, 3.f * w2, 6.f * w1, 4.f * w1);
      set_j(s, kUpperArmL, -24.f + 16.f * w1, -18.f, 22.f + 10.f * w2); set_j(s, kUpperArmR, -24.f - 16.f * w1, 18.f, -22.f - 10.f * w2);
      set_j(s, kForearmL, -66.f - 16.f * w1, 0.f, 0.f); set_j(s, kForearmR, -66.f + 16.f * w1, 0.f, 0.f);
      set_j(s, kThighL, -10.f - 10.f * bn, 6.f, 8.f + 4.f * w1); set_j(s, kThighR, -10.f - 10.f * bn, -6.f, -8.f + 4.f * w1);
      set_sym(s, kLowerLegL, kLowerLegR, 12.f + 18.f * bn, 0.f, 0.f); return s;
    }
    case Aid::SpinPirouette: {
      const float pl = bell(u, 0.14f, 0.14f) + bell(u, 0.88f, 0.12f), su = smootherstep(0.18f, 0.82f, u), ps = hold_env(u, 0.24f, 0.78f);
      s.spin_yaw_rad = kTwoPi * su; s.pelvis_y = -0.10f * pl + 0.045f * ps; s.root_rot = {4.f * pl, 18.f * std::sin(kPi * su), 0.f};
      const float sp = std::sin(kTwoPi * su) * 26.f * ps;
      set_j(s, kThorax, -3.f * ps, -8.f * std::sin(kPi * su), 0.f); set_j(s, kCervical, -2.f * ps, sp * 0.55f, 0.f);
      set_j(s, kCranium, 0.f, sp * 0.45f, 0.f); set_sym(s, kShoulderL, kShoulderR, -10.f * ps, 0.f, 16.f * ps);
      set_arms_sym(s, -124.f * ps - 18.f * pl, 18.f * ps, 26.f * ps, -52.f * ps - 22.f * pl, -18.f * ps);
      set_j(s, kThighL, -34.f * pl, 8.f, 4.f); set_j(s, kLowerLegL, 48.f * pl, 0.f, 0.f); set_j(s, kFootL, 26.f * ps - 10.f * pl, 0.f, 0.f);
      set_j(s, kThighR, -54.f * ps - 34.f * pl, -34.f * ps, -36.f * ps); set_j(s, kLowerLegR, 118.f * ps + 48.f * pl, 0.f, 0.f);
      set_j(s, kFootR, 38.f * ps, 0.f, 0.f); s.left_grounded = true; s.right_grounded = (ps < 0.2f); return s;
    }
    case Aid::HipSway: {
      const float w = std::sin(u * kTwoPi), c = std::cos(u * kTwoPi);
      s.root_rot = {1.5f, 11.f * c, 8.5f * w};
      set_j(s, kLumbar, -1.f, -7.f * c, -6.5f * w); set_j(s, kThorax, 1.f, -6.f * c, -5.f * w);
      set_j(s, kCervical, 0.f, 6.f * c, 3.f * w); set_j(s, kCranium, 1.f, 6.f * c, 3.5f * w);
      set_sym(s, kUpperArmL, kUpperArmR, -6.f, -16.f, 14.f);
      set_j(s, kForearmL, -34.f + 8.f * w, 0.f, 0.f); set_j(s, kForearmR, -34.f - 8.f * w, 0.f, 0.f);
      set_j(s, kThighL, -6.f - 6.f * std::max(0.f, w), 5.f, 5.f - 4.f * w);
      set_j(s, kThighR, -6.f - 6.f * std::max(0.f, -w), -5.f, -5.f - 4.f * w);
      set_j(s, kLowerLegL, 4.f + 16.f * std::max(0.f, w), 0.f, 0.f); set_j(s, kLowerLegR, 4.f + 16.f * std::max(0.f, -w), 0.f, 0.f);
      return s;
    }
    case Aid::HairFlipSlow: {
      const float dp = bell(u, 0.28f, 0.24f), ts = bell(u, 0.58f, 0.24f), sw = bell(u, 0.64f, 0.24f);
      const float hp = 26.f * dp - 20.f * ts, hy = -34.f * dp + 50.f * ts, hr = 16.f * dp - 18.f * ts;
      set_j(s, kLumbar, hp * 0.14f, hy * 0.10f, hr * 0.10f); set_j(s, kThorax, hp * 0.24f, hy * 0.20f, hr * 0.18f);
      set_j(s, kCervical, hp * 0.55f, hy * 0.54f, hr * 0.54f); set_j(s, kCranium, hp * 0.45f, hy * 0.46f, hr * 0.46f);
      set_j(s, kUpperArmR, -68.f * sw, -16.f * sw, -32.f * sw); set_j(s, kForearmR, -92.f * sw, 18.f * sw, 0.f); return s;
    }

    // 8. Clinical & BioFluid-Coupled Actions (9 baseline + 2 FULL)
    case Aid::UrinationSquat:
      s.pelvis_y = -0.44f; s.root_rot = {22.f, 0.f, 0.f}; set_spine_x(s, 16.f, 10.f, -8.f, -4.f);
      set_arms_sym(s, -42.f, -18.f, 16.f, -56.f); set_legs_sym(s, -98.f, 20.f, 28.f, 110.f, -22.f); return s;
    case Aid::UrinationStand:
      if (opt_urinary_ctrl != nullptr) return eval_urinary_posture_sample(UrinaryPostureKind::StandingForwardAimed, opt_urinary_ctrl, time_s);
      s.root_rot = {-3.f, 0.f, 0.f}; set_spine_x(s, -2.f, 2.f, 14.f, 10.f);
      set_arms_sym(s, -14.f, -26.f, 6.f, -42.f); set_legs_sym(s, -2.f, 6.f, 10.f, 4.f, 0.f); return s;
    case Aid::UrinationSeatedContact: case Aid::UrinationSeatedHover:
    case Aid::UrinationDeepSquat: case Aid::UrinationRimPerchSquat:
      return eval_urinary_posture_sample(*action_id_to_urinary_posture(action), opt_urinary_ctrl, time_s);
    case Aid::InspectForearmWound: {
      const float e = hold_env(u, 0.22f, 0.78f), rot = std::sin(u * 2.f * kTwoPi) * 16.f * e;
      set_j(s, kThorax, 6.f * e, -6.f * e, 0.f); set_j(s, kCervical, 20.f * e, 14.f * e, -4.f * e); set_j(s, kCranium, 16.f * e, 12.f * e, -4.f * e);
      set_j(s, kUpperArmL, -42.f * e, -32.f * e, 14.f * e); set_j(s, kForearmL, -94.f * e, -48.f * e + rot, 0.f);
      set_j(s, kUpperArmR, -46.f * e, 36.f * e, -14.f * e); set_j(s, kForearmR, -92.f * e, 20.f * e, 0.f); return s;
    }
    case Aid::TamponadePressWound: {
      const float p = 0.5f + 0.5f * std::sin(time_s * 2.2f);
      set_j(s, kThorax, 8.f, -4.f, 0.f); set_j(s, kCervical, 18.f, 10.f, 0.f); set_j(s, kCranium, 14.f, 8.f, 0.f);
      set_sym(s, kShoulderL, kShoulderR, -4.f, 0.f, 4.f + 2.f * p);
      set_j(s, kUpperArmL, -34.f, -38.f, 12.f); set_j(s, kForearmL, -92.f, -36.f, 0.f);
      set_j(s, kUpperArmR, -44.f - 2.5f * p, 46.f, -10.f); set_j(s, kForearmR, -96.f - 3.f * p, 30.f, 0.f);
      set_j(s, kHandR, -18.f, 0.f, 0.f); return s;
    }
    case Aid::SalivaSwallow: {
      const float sw = bell(u, 0.48f, 0.24f), st = bell(u, 0.72f, 0.18f);
      s.breath_override = 0.35f * (1.f - 0.85f * sw);
      set_spine_x(s, 0.f, 0.f, 5.5f * sw - 3.f * st, 3.5f * sw - 2.f * st); set_j(s, kMandible, 0.f, 0.f, 0.f); return s;
    }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case Aid::AutonomicArousalBreath: {
      const float c = 0.5f - 0.5f * std::cos(time_s * 3.25f);
      s.breath_override = clamp01(0.15f + 0.85f * c);
      set_spine_x(s, -3.5f - 2.5f * c, -5.f - 4.5f * c, -6.f - 3.5f * c, -4.f - 2.5f * c);
      set_j(s, kMandible, 4.5f + 5.f * c, 0.f, 0.f); set_sym(s, kShoulderL, kShoulderR, -3.f * c, 0.f, 7.f * c); return s;
    }
    case Aid::PerinealSelfCheck:
      s.pelvis_y = -0.64f; s.root_rot = {-38.f, 0.f, 0.f};
      set_spine_x(s, 14.f, 12.f + 0.8f * std::sin(time_s * 1.2f), 18.f, 12.f);
      set_j(s, kUpperArmL, 18.f, 12.f, 22.f); set_j(s, kForearmL, -16.f, 0.f, 0.f);
      set_j(s, kUpperArmR, -36.f, 28.f, -18.f); set_j(s, kForearmR, -52.f, 18.f, 0.f);
      set_legs_sym(s, -84.f, 24.f, 34.f, 96.f, 12.f); return s;
#endif
  }
  return s;
}

inline bool is_locomotion_action(HumanActionId id) noexcept {
  return human_action_metadata(id).category == HumanActionCategory::Locomotion;
}

inline void decay_spring_zero(float& x, float& v, float dt_s, float tau_s, float max_rate) noexcept {
  if (dt_s <= 0.0f) return;
  if (std::fabs(x) < 1e-5f && std::fabs(v) < 1e-5f) { x = 0.0f; v = 0.0f; return; }
  const float w = 1.0f / std::max(0.02f, tau_s), e = std::exp(-w * dt_s);
  const float c1 = x, c2 = v + w * x;
  float nx = (c1 + c2 * dt_s) * e, nv = (c2 - w * (c1 + c2 * dt_s)) * e;
  const float ms = max_rate * dt_s, step = nx - x;
  if (std::fabs(step) > ms) {
    const float sgn = (step >= 0.0f) ? 1.0f : -1.0f;
    nx = x + sgn * ms; nv = sgn * max_rate;
  }
  x = nx; v = nv;
}

inline float exp_smooth(float cur, float target, float dt_s, float tau_s) noexcept {
  return (dt_s <= 0.0f) ? cur : (cur + (target - cur) * (1.0f - std::exp(-dt_s / std::max(1e-4f, tau_s))));
}

inline float compute_blink_01(float t) noexcept {
  if (t < 0.0f || t > 0.18f) return 0.0f;
  if (t < 0.065f) return smootherstep(0.0f, 0.065f, t);
  if (t < 0.090f) return 1.0f;
  return 1.0f - smootherstep(0.090f, 0.180f, t);
}

inline void blend_eval_samples(EvalSample& dst, const EvalSample& src, float w) noexcept {
  for (size_t i = 0u; i < kJoints; ++i)
    for (size_t k = 0u; k < 3u; ++k) dst.j[i][k] = lerpf(dst.j[i][k], src.j[i][k], w);
  for (size_t k = 0u; k < 3u; ++k) dst.root_rot[k] = lerpf(dst.root_rot[k], src.root_rot[k], w);
  dst.pelvis_y = lerpf(dst.pelvis_y, src.pelvis_y, w);
}

}  // namespace

std::span<const ActionMetadata> all_human_actions() noexcept {
  return std::span<const ActionMetadata>(kActionCatalog.data(), kActionCatalog.size());
}

std::span<const ActionHotkeyBinding> all_action_hotkey_bindings() noexcept {
  return std::span<const ActionHotkeyBinding>(kHotkeyBindings, std::size(kHotkeyBindings));
}

std::optional<HumanActionId> lookup_hotkey_action(std::string_view key_label, uint8_t modifiers) noexcept {
  const std::string key_u = normalize_key_token(key_label);
  if (key_u.empty()) return std::nullopt;
  const uint8_t mods = static_cast<uint8_t>(modifiers & (ModShift | ModCtrl | ModAlt));
  for (const auto& b : kHotkeyBindings) {
    if (b.modifiers == mods && normalize_key_token(b.key_label) == key_u) return b.action;
  }
  return std::nullopt;
}

std::optional<HumanActionId> parse_hotkey_chord(std::string_view chord) noexcept {
  uint8_t mods = ModNone;
  size_t pos = 0u;
  std::string_view last_tok = chord;
  while (pos <= chord.size()) {
    const size_t plus = chord.find('+', pos);
    const std::string_view part = (plus == std::string_view::npos) ? chord.substr(pos) : chord.substr(pos, plus - pos);
    if (plus == std::string_view::npos) { last_tok = part; break; }
    const std::string u = normalize_key_token(part);
    if (u == "SHIFT") mods = static_cast<uint8_t>(mods | ModShift);
    else if (u == "CTRL" || u == "CONTROL") mods = static_cast<uint8_t>(mods | ModCtrl);
    else if (u == "ALT" || u == "OPT" || u == "OPTION") mods = static_cast<uint8_t>(mods | ModAlt);
    else return std::nullopt;
    pos = plus + 1u;
  }
  return lookup_hotkey_action(last_tok, mods);
}

bool is_cancel_hotkey(std::string_view key_label, uint8_t modifiers) noexcept {
  (void)modifiers;
  const std::string u = normalize_key_token(key_label);
  return (u == "ESC" || u == "ESCAPE");
}

const ActionMetadata& human_action_metadata(HumanActionId action) noexcept {
  const size_t idx = static_cast<size_t>(action);
  return (idx < kActionCatalog.size()) ? kActionCatalog[idx] : kActionCatalog[0];
}

const char* human_action_category_name(HumanActionCategory category) noexcept {
  switch (category) {
    case Cat::Locomotion: return "Locomotion";
    case Cat::PostureFloor: return "PostureFloor";
    case Cat::AthleticFlexibility: return "AthleticFlexibility";
    case Cat::SocialGesture: return "SocialGesture";
    case Cat::DailyLife: return "DailyLife";
    case Cat::PhysiologicalReflex: return "PhysiologicalReflex";
    case Cat::DanceExpressive: return "DanceExpressive";
    case Cat::ClinicalBioFluid: return "ClinicalBioFluid";
  }
  return "Locomotion";
}

bool parse_human_action(std::string_view slug, HumanActionId& out_action) noexcept {
  std::string norm;
  norm.reserve(slug.size());
  for (char c : slug) {
    norm.push_back((c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (norm.empty()) return false;
  for (const auto& m : kActionCatalog) {
    if (norm == m.slug) { out_action = m.id; return true; }
  }
  for (const auto& a : kSlugAliases) {
    if (norm == a.alias) { out_action = a.id; return true; }
  }
  return false;
}

std::optional<HumanActionId> parse_human_action(std::string_view slug) noexcept {
  HumanActionId id = Aid::IdleBreathe;
  return parse_human_action(slug, id) ? std::optional<HumanActionId>(id) : std::nullopt;
}

std::array<float, 3> human_joint_rom_min_deg(uint32_t joint_idx) noexcept {
  return (joint_idx < kJoints) ? kRomDeg[joint_idx].lo : std::array<float, 3>{-180.f, -180.f, -180.f};
}

std::array<float, 3> human_joint_rom_max_deg(uint32_t joint_idx) noexcept {
  return (joint_idx < kJoints) ? kRomDeg[joint_idx].hi : std::array<float, 3>{180.f, 180.f, 180.f};
}

void clamp_human_pose_to_rom(
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg) noexcept {
  for (size_t i = 0u; i < kJoints; ++i) {
    for (size_t k = 0u; k < 3u; ++k) {
      const float v = joint_euler_deg[i][k];
      joint_euler_deg[i][k] = std::isfinite(v) ? std::clamp(v, kRomDeg[i].lo[k], kRomDeg[i].hi[k]) : 0.0f;
    }
  }
}

HumanActionFrame evaluate_human_action_pose(
    HumanActionId action, float time_s, float duration_override_s) noexcept {
  const auto& meta = human_action_metadata(action);
  const float dur = (duration_override_s > 0.0f) ? duration_override_s : meta.default_duration_s;
  const float safe_t = std::isfinite(time_s) ? std::max(0.0f, time_s) : 0.0f;
  EvalSample s = eval_action_sample(action, safe_t, dur, 0.0f, false);
  clamp_human_pose_to_rom(s.j);
  s.j[kPelvis] = {0.0f, 0.0f, 0.0f};

  HumanActionFrame f{};
  f.joint_euler_deg = s.j;
  f.root_rot_deg = s.root_rot;
  f.world_pos_m = {0.0f, s.airborne_y, 0.0f};
  f.world_yaw_rad = s.spin_yaw_rad;
  f.pelvis_y_offset_m = s.pelvis_y;
  f.jaw_open_deg = f.joint_euler_deg[kMandible][0];
  f.breath_01 = (s.breath_override >= 0.0f) ? clamp01(s.breath_override) : clamp01(0.5f - 0.5f * std::cos(safe_t * 1.5f));
  f.blink_01 = (s.blink_override >= 0.0f) ? clamp01(s.blink_override) : compute_blink_01(std::fmod(safe_t, 3.8f));
  f.left_foot_grounded = s.left_grounded;
  f.right_foot_grounded = s.right_grounded;
  f.active_base_action = action;
  f.garment_stage = s.garment_stage; f.garment_progress_01 = s.garment_progress_01;
  f.foot_support_y_m = s.foot_support_y; f.active_urinary_posture = action_id_to_urinary_posture(action);
  if (meta.upper_body_layerable) { f.active_upper_action = action; f.upper_layer_weight_01 = 1.0f; }
  return f;
}

HumanActionFrame evaluate_urinary_posture_pose(
    UrinaryPostureKind posture, const UrinaryPostureControl& ctrl, float time_s) noexcept {
  const float safe_t = std::isfinite(time_s) ? std::max(0.0f, time_s) : 0.0f;
  EvalSample s = eval_urinary_posture_sample(posture, &ctrl, safe_t);
  clamp_human_pose_to_rom(s.j); s.j[kPelvis] = {0.0f, 0.0f, 0.0f};
  HumanActionFrame f{};
  f.joint_euler_deg = s.j; f.root_rot_deg = s.root_rot; f.pelvis_y_offset_m = s.pelvis_y;
  f.foot_support_y_m = s.foot_support_y; f.left_foot_grounded = s.left_grounded; f.right_foot_grounded = s.right_grounded;
  f.breath_01 = clamp01(0.5f - 0.5f * std::cos(safe_t * 1.5f)); f.blink_01 = compute_blink_01(std::fmod(safe_t, 3.8f));
  f.active_base_action = urinary_posture_to_action_id(posture); f.active_urinary_posture = posture;
  return f;
}

HairAnimPoseSample to_hair_anim_pose(
    const HumanActionFrame& frame, const std::array<float, 3>& extra_wind_mps) noexcept {
  HairAnimPoseSample out{};
  out.joint_euler_deg = frame.joint_euler_deg;
  out.root_rot_deg = frame.root_rot_deg;
  out.extra_wind_mps = extra_wind_mps;
  return out;
}

HumanActionController::HumanActionController(const HumanActionConfig& config) noexcept : config_(config) { reset(); }

void HumanActionController::reset(const std::array<float, 3>& world_pos_m, float world_yaw_rad) noexcept {
  world_pos_m_ = {sanitize_float(world_pos_m[0], -1e5f, 1e5f), sanitize_float(world_pos_m[1], 0.f, 1e4f),
                  sanitize_float(world_pos_m[2], -1e5f, 1e5f)};
  vel_xz_m_s_ = {0.f, 0.f}; world_yaw_rad_ = sanitize_float(world_yaw_rad, -1e5f, 1e5f);
  yaw_vel_rad_s_ = 0.f; bank_roll_deg_ = 0.f; gait_phase_rad_ = 0.f; stride_freq_hz_ = 0.f;
  crouch_blend_01_ = 0.f; slow_walk_blend_01_ = 0.f; loco_blend_01_ = 0.f;
  airborne_ = false; high_leap_active_ = false; prev_jump_pressed_ = false;
  jump_y_m_ = world_pos_m_[1]; jump_vy_m_s_ = 0.f; active_jump_v0_m_s_ = config_.jump_takeoff_vel_m_s;
  jump_elapsed_s_ = 0.f; landing_impact_01_ = 0.f; landing_timer_s_ = 10.f;
  active_base_action_ = Aid::IdleBreathe; locked_base_action_.reset(); base_action_time_s_ = 0.f; prev_spin_angle_rad_ = 0.f;
  active_upper_action_.reset(); upper_action_time_s_ = 0.f; upper_blend_01_ = 0.f;
  last_input_requested_.reset(); last_pressed_key_.clear(); last_pressed_mods_ = ModNone;
  sim_time_s_ = 0.f; breath_phase_rad_ = 0.f; blink_timer_s_ = 1.2f; blink_interval_s_ = 3.8f;
  mouse_look_yaw_deg_ = 0.f; mouse_look_pitch_deg_ = 0.f; smooth_look_yaw_deg_ = 0.f; smooth_look_pitch_deg_ = 0.f;
  has_click_gaze_target_ = false; click_gaze_target_m_ = {0.f, 0.f, 0.f};
  has_prev_output_ = false; prev_raw_ = PoseState{}; prev_out_ = PoseState{};
  out_vel_ = PoseState{}; offset_x_ = PoseState{}; offset_v_ = PoseState{};
  has_custom_urinary_ctrl_ = false; urinary_posture_ctrl_ = UrinaryPostureControl{};
  current_frame_ = evaluate_human_action_pose(Aid::IdleBreathe, 0.0f);
  current_frame_.world_pos_m = world_pos_m_;
  current_frame_.world_yaw_rad = world_yaw_rad_;
}

void HumanActionController::trigger_action(HumanActionId action, bool force_restart) noexcept {
  const auto& meta = human_action_metadata(action);
  if (meta.upper_body_layerable) {
    if (force_restart || !active_upper_action_.has_value() || *active_upper_action_ != action) {
      active_upper_action_ = action; upper_action_time_s_ = 0.0f;
    }
    return;
  }
  if (force_restart || !locked_base_action_.has_value() || *locked_base_action_ != action) {
    locked_base_action_ = action; base_action_time_s_ = 0.0f; prev_spin_angle_rad_ = 0.0f;
    if (action == Aid::JumpAndLand) { airborne_ = false; high_leap_active_ = false; jump_vy_m_s_ = 0.0f; }
  }
}

void HumanActionController::cancel_actions() noexcept {
  locked_base_action_.reset(); active_upper_action_.reset();
  base_action_time_s_ = 0.0f; upper_action_time_s_ = 0.0f; prev_spin_angle_rad_ = 0.0f;
  has_click_gaze_target_ = false; has_custom_urinary_ctrl_ = false;
}

void HumanActionController::absorb_transition_offset(const PoseState& next_raw) noexcept {
  if (!has_prev_output_) return;
  constexpr float kCap = 220.0f;
  for (size_t i = 0u; i < kJoints; ++i) {
    for (size_t k = 0u; k < 3u; ++k) {
      offset_x_.joint_euler_deg[i][k] = prev_out_.joint_euler_deg[i][k] - next_raw.joint_euler_deg[i][k];
      offset_v_.joint_euler_deg[i][k] = std::clamp(out_vel_.joint_euler_deg[i][k] * 0.5f, -kCap, kCap);
    }
  }
  for (size_t k = 0u; k < 3u; ++k) {
    offset_x_.root_rot_deg[k] = prev_out_.root_rot_deg[k] - next_raw.root_rot_deg[k];
    offset_v_.root_rot_deg[k] = std::clamp(out_vel_.root_rot_deg[k] * 0.5f, -kCap, kCap);
  }
  offset_x_.pelvis_y_offset_m = prev_out_.pelvis_y_offset_m - next_raw.pelvis_y_offset_m;
  offset_v_.pelvis_y_offset_m = std::clamp(out_vel_.pelvis_y_offset_m * 0.5f, -2.5f, 2.5f);
}

void HumanActionController::decay_transition_offsets(float dt_s) noexcept {
  const float tau = std::max(0.03f, config_.transition_tau_s);
  const float max_deg = std::max(60.0f, config_.max_transition_deg_per_s);
  for (size_t i = 0u; i < kJoints; ++i)
    for (size_t k = 0u; k < 3u; ++k)
      decay_spring_zero(offset_x_.joint_euler_deg[i][k], offset_v_.joint_euler_deg[i][k], dt_s, tau, max_deg);
  for (size_t k = 0u; k < 3u; ++k)
    decay_spring_zero(offset_x_.root_rot_deg[k], offset_v_.root_rot_deg[k], dt_s, tau, max_deg);
  decay_spring_zero(offset_x_.pelvis_y_offset_m, offset_v_.pelvis_y_offset_m, dt_s, tau, 2.8f);
}

HumanActionFrame HumanActionController::step(float dt_s, const RealtimeInputState& input) noexcept {
  if (!std::isfinite(dt_s) || dt_s <= 0.0f) return current_frame_;
  const float dt = std::min(dt_s, 0.1f);
  sim_time_s_ += dt;

  // 1. Sanitize inputs, modifier flags, keyboard chords, and mouse events
  float in_fwd = sanitize_float(input.move_forward, -1.f, 1.f);
  float in_right = sanitize_float(input.move_right, -1.f, 1.f);
  const float in_mag_sq = in_fwd * in_fwd + in_right * in_right;
  if (in_mag_sq > 1.0f) { const float inv = 1.0f / std::sqrt(in_mag_sq); in_fwd *= inv; in_right *= inv; }
  const float in_mag = std::sqrt(std::min(1.0f, in_mag_sq));
  const float in_turn = sanitize_float(input.turn_yaw, -1.f, 1.f);
  const float in_mdx = sanitize_float(input.mouse_dx, -2000.f, 2000.f);
  const float in_mdy = sanitize_float(input.mouse_dy, -2000.f, 2000.f);
  const float in_look_yaw = sanitize_float(input.look_yaw_deg, -65.f, 65.f);
  const float in_look_pitch = sanitize_float(input.look_pitch_deg, -35.f, 35.f);

  const uint8_t mods = static_cast<uint8_t>(input.key_modifiers & (ModShift | ModCtrl | ModAlt));
  const bool want_crouch = input.crouch || ((mods & ModCtrl) != 0u);
  const bool want_slow = (input.walk_slow || ((mods & ModAlt) != 0u)) && !want_crouch;
  const bool want_sprint = (input.sprint || ((mods & ModShift) != 0u)) && !want_crouch && !want_slow;

  const HumanActionId prev_base = active_base_action_;
  const std::optional<HumanActionId> prev_upper = active_upper_action_;
  if (input.cancel_action) cancel_actions();

  if (!input.pressed_key.empty()) {
    const std::string ku = normalize_key_token(input.pressed_key);
    if (ku != last_pressed_key_ || mods != last_pressed_mods_) {
      if (is_cancel_hotkey(ku, mods)) cancel_actions();
      else if (const auto act = lookup_hotkey_action(ku, mods); act.has_value()) trigger_action(*act, true);
      last_pressed_key_ = ku; last_pressed_mods_ = mods;
    }
  } else {
    last_pressed_key_.clear(); last_pressed_mods_ = ModNone;
  }

  if (input.requested_action.has_value()) {
    if (!last_input_requested_.has_value() || *last_input_requested_ != *input.requested_action)
      trigger_action(*input.requested_action, true);
    last_input_requested_ = input.requested_action;
  } else {
    last_input_requested_.reset();
  }

  if (input.left_click) {
    if (input.has_click_target) {
      click_gaze_target_m_ = {sanitize_float(input.click_world_pos[0], -1e4f, 1e4f),
                              sanitize_float(input.click_world_pos[1], -1e3f, 1e4f),
                              sanitize_float(input.click_world_pos[2], -1e4f, 1e4f)};
      has_click_gaze_target_ = true;
    } else {
      has_click_gaze_target_ = false;
    }
  }
  if (locked_base_action_.has_value() && (in_mag > 0.25f || (input.jump_pressed && !prev_jump_pressed_))) {
    locked_base_action_.reset(); base_action_time_s_ = 0.0f; prev_spin_angle_rad_ = 0.0f;
  }

  // 2. Yaw heading (keyboard + right-drag mouse), planar velocity, banking, and jump ballistics
  float mouse_yaw_delta_rad = 0.0f;
  if (input.right_drag) {
    mouse_yaw_delta_rad = -in_mdx * config_.mouse_turn_sensitivity_rad;
    mouse_look_pitch_deg_ = std::clamp(mouse_look_pitch_deg_ + in_mdy * config_.mouse_look_sensitivity_deg, -35.f, 35.f);
  } else {
    mouse_look_yaw_deg_ = std::clamp(mouse_look_yaw_deg_ - in_mdx * config_.mouse_look_sensitivity_deg, -65.f, 65.f);
    mouse_look_pitch_deg_ = std::clamp(mouse_look_pitch_deg_ + in_mdy * config_.mouse_look_sensitivity_deg, -35.f, 35.f);
  }
  yaw_vel_rad_s_ = exp_smooth(yaw_vel_rad_s_, in_turn * config_.turn_rate_rad_s + mouse_yaw_delta_rad / dt, dt, 0.08f);
  world_yaw_rad_ += in_turn * config_.turn_rate_rad_s * dt + mouse_yaw_delta_rad;

  const float sy = std::sin(world_yaw_rad_), cy = std::cos(world_yaw_rad_);
  const float fwd_x = sy, fwd_z = cy, right_x = -cy, right_z = sy;
  const bool floor_locked = locked_base_action_.has_value() && !is_locomotion_action(*locked_base_action_);
  crouch_blend_01_ = exp_smooth(crouch_blend_01_, (!floor_locked && want_crouch) ? 1.f : 0.f, dt, 0.14f);
  slow_walk_blend_01_ = exp_smooth(slow_walk_blend_01_, (!floor_locked && want_slow) ? 1.f : 0.f, dt, 0.12f);

  float target_vx = 0.0f, target_vz = 0.0f;
  if (!floor_locked && in_mag > 1e-3f) {
    float mf = (in_fwd >= 0.f) ? config_.walk_speed_m_s : config_.walk_backward_speed_m_s;
    float ml = config_.strafe_speed_m_s;
    if (want_crouch) { mf = ml = config_.crouch_walk_speed_m_s; }
    else if (want_slow) { mf = ml = config_.slow_walk_speed_m_s; }
    else if (want_sprint && in_fwd > 0.15f) { mf = config_.sprint_speed_m_s; }
    target_vx = fwd_x * (in_fwd * mf) + right_x * (in_right * ml);
    target_vz = fwd_z * (in_fwd * mf) + right_z * (in_right * ml);
  }
  const float vtau = (in_mag > 0.05f) ? 0.16f : 0.14f;
  vel_xz_m_s_[0] = exp_smooth(vel_xz_m_s_[0], target_vx, dt, vtau);
  vel_xz_m_s_[1] = exp_smooth(vel_xz_m_s_[1], target_vz, dt, vtau);
  world_pos_m_[0] += vel_xz_m_s_[0] * dt;
  world_pos_m_[2] += vel_xz_m_s_[1] * dt;

  const float speed_m_s = std::sqrt(vel_xz_m_s_[0] * vel_xz_m_s_[0] + vel_xz_m_s_[1] * vel_xz_m_s_[1]);
  const float loc_fwd = vel_xz_m_s_[0] * fwd_x + vel_xz_m_s_[1] * fwd_z;
  const float loc_right = vel_xz_m_s_[0] * right_x + vel_xz_m_s_[1] * right_z;
  bank_roll_deg_ = exp_smooth(bank_roll_deg_, std::clamp(-yaw_vel_rad_s_ * speed_m_s * 1.45f, -11.f, 11.f), dt, 0.14f);

  const bool jump_edge = input.jump_pressed && !prev_jump_pressed_;
  prev_jump_pressed_ = input.jump_pressed;
  if (jump_edge && !airborne_ && !floor_locked && landing_timer_s_ > 0.08f) {
    airborne_ = true;
    high_leap_active_ = (input.sprint || ((mods & ModShift) != 0u));
    active_jump_v0_m_s_ = high_leap_active_ ? config_.high_leap_vel_m_s : config_.jump_takeoff_vel_m_s;
    jump_vy_m_s_ = active_jump_v0_m_s_; jump_elapsed_s_ = 0.0f;
  }
  if (airborne_) {
    jump_elapsed_s_ += dt;
    jump_y_m_ += jump_vy_m_s_ * dt - 0.5f * config_.gravity_m_s2 * dt * dt;
    jump_vy_m_s_ -= config_.gravity_m_s2 * dt;
    if (jump_y_m_ <= 0.0f && jump_vy_m_s_ < 0.0f) {
      jump_y_m_ = 0.0f; airborne_ = false; high_leap_active_ = false;
      landing_impact_01_ = clamp01(std::fabs(jump_vy_m_s_) / std::max(0.5f, config_.jump_takeoff_vel_m_s));
      jump_vy_m_s_ = 0.0f; landing_timer_s_ = 0.0f;
    }
  } else {
    landing_timer_s_ = std::min(10.0f, landing_timer_s_ + dt);
  }

  // 3. Base action selection & continuous gait phase integration
  bool manual_loco = false;
  if (locked_base_action_.has_value()) {
    const auto& meta = human_action_metadata(*locked_base_action_);
    base_action_time_s_ += dt;
    if (!meta.looping && base_action_time_s_ >= meta.default_duration_s) {
      locked_base_action_.reset(); base_action_time_s_ = 0.0f; prev_spin_angle_rad_ = 0.0f;
    } else {
      active_base_action_ = *locked_base_action_;
      manual_loco = is_locomotion_action(active_base_action_) && active_base_action_ != Aid::IdleBreathe &&
                    active_base_action_ != Aid::CrouchIdle && active_base_action_ != Aid::JumpAndLand;
    }
  }
  if (!locked_base_action_.has_value()) {
    if (airborne_) active_base_action_ = Aid::JumpAndLand;
    else if (speed_m_s > 0.08f) {
      if (crouch_blend_01_ > 0.45f) active_base_action_ = Aid::CrouchWalk;
      else if (speed_m_s >= 3.05f) active_base_action_ = Aid::Sprint;
      else if (speed_m_s >= 1.95f) active_base_action_ = Aid::Jog;
      else if (std::fabs(loc_right) > std::fabs(loc_fwd) * 1.15f)
        active_base_action_ = (loc_right >= 0.f) ? Aid::StrafeRight : Aid::StrafeLeft;
      else active_base_action_ = (loc_fwd < -0.10f) ? Aid::WalkBackward : Aid::WalkForward;
    } else {
      active_base_action_ = (crouch_blend_01_ > 0.45f) ? Aid::CrouchIdle : Aid::IdleBreathe;
    }
  }

  float gait_spd = speed_m_s;
  if (manual_loco) {
    if (active_base_action_ == Aid::Sprint) gait_spd = config_.sprint_speed_m_s;
    else if (active_base_action_ == Aid::Jog) gait_spd = config_.jog_speed_m_s;
    else if (active_base_action_ == Aid::CrouchWalk) gait_spd = config_.crouch_walk_speed_m_s;
    else if (active_base_action_ == Aid::WalkBackward) gait_spd = config_.walk_backward_speed_m_s;
    else if (active_base_action_ == Aid::StrafeLeft || active_base_action_ == Aid::StrafeRight) gait_spd = config_.strafe_speed_m_s;
    else gait_spd = config_.walk_speed_m_s;
  }
  if (gait_spd > 0.04f && !airborne_ && !floor_locked) {
    stride_freq_hz_ = 0.56f + 0.34f * gait_spd;
    gait_phase_rad_ = std::fmod(gait_phase_rad_ + kTwoPi * stride_freq_hz_ * dt, kTwoPi);
  } else {
    stride_freq_hz_ = exp_smooth(stride_freq_hz_, 0.0f, dt, 0.12f);
  }

  // 4. Evaluate base pose
  EvalSample base{};
  if (locked_base_action_.has_value()) {
    const auto& meta = human_action_metadata(*locked_base_action_);
    const UrinaryPostureControl* uptr = has_custom_urinary_ctrl_ ? &urinary_posture_ctrl_ : nullptr;
    base = eval_action_sample(*locked_base_action_, base_action_time_s_, meta.default_duration_s, gait_phase_rad_, manual_loco, uptr);
    if (*locked_base_action_ == Aid::JumpAndLand) jump_y_m_ = base.airborne_y;
    if (*locked_base_action_ == Aid::SpinPirouette) {
      world_yaw_rad_ += (base.spin_yaw_rad - prev_spin_angle_rad_);
      prev_spin_angle_rad_ = base.spin_yaw_rad;
    }
  } else if (airborne_) {
    const float tf = 2.0f * active_jump_v0_m_s_ / std::max(1.0f, config_.gravity_m_s2);
    const float au = clamp01(jump_elapsed_s_ / std::max(0.25f, tf)), tuck = std::sin(kPi * au);
    const float lb = high_leap_active_ ? 1.25f : 1.0f;
    set_relaxed_base(base, sim_time_s_);
    base.root_rot = {6.f * tuck * lb, 0.f, bank_roll_deg_ * 0.5f};
    set_spine_x(base, -5.f * tuck * lb, -5.f * tuck * lb, 0.f, 0.f);
    set_sym(base, kShoulderL, kShoulderR, -10.f * tuck * lb, 0.f, 14.f * tuck * lb);
    set_arms_sym(base, -112.f * tuck * lb, -8.f, 18.f * tuck, -42.f * tuck);
    set_legs_sym(base, -44.f * tuck * lb, 6.f, 8.f, 74.f * tuck * lb, 24.f * (1.f - au) - 10.f * au);
    base.left_grounded = base.right_grounded = false;
  } else {
    loco_blend_01_ = exp_smooth(loco_blend_01_, smootherstep(0.03f, 0.30f, speed_m_s), dt, 0.09f);
    const float sp_n = clamp01(speed_m_s / std::max(0.5f, config_.sprint_speed_m_s));
    const float dl = std::sqrt(loc_fwd * loc_fwd + loc_right * loc_right);
    const float df = (dl > 0.04f) ? (loc_fwd / dl) : 1.0f, dr = (dl > 0.04f) ? (loc_right / dl) : 0.0f;
    base = eval_action_sample(Aid::IdleBreathe, sim_time_s_, 4.0f, 0.0f, false);
    if (crouch_blend_01_ > 1e-4f) {
      blend_eval_samples(base, eval_action_sample(Aid::CrouchIdle, sim_time_s_, 3.5f, 0.0f, false), crouch_blend_01_);
    }
    if (loco_blend_01_ > 1e-4f) {
      const EvalSample gs = eval_bipedal_gait(gait_phase_rad_, sp_n, df, dr, crouch_blend_01_, slow_walk_blend_01_);
      blend_eval_samples(base, gs, loco_blend_01_);
      base.left_grounded = (loco_blend_01_ > 0.4f) ? gs.left_grounded : true;
      base.right_grounded = (loco_blend_01_ > 0.4f) ? gs.right_grounded : true;
    }
    base.root_rot[2] += bank_roll_deg_;
    base.j[kLumbar][2] += bank_roll_deg_ * 0.25f;
    // Cushioned ballistic landing shock absorption (smooth 85 ms knee bend + 160 ms rebound)
    if (landing_timer_s_ < 0.48f && landing_impact_01_ > 0.01f) {
      const float rise = smootherstep(0.0f, 0.085f, landing_timer_s_);
      const float dec = std::exp(-std::max(0.0f, landing_timer_s_ - 0.085f) / 0.16f);
      const float comp = rise * dec * landing_impact_01_;
      base.pelvis_y -= 0.16f * comp; base.root_rot[0] += 14.f * comp; base.j[kLumbar][0] += 10.f * comp;
      base.j[kThighL][0] -= 44.f * comp; base.j[kThighR][0] -= 44.f * comp;
      base.j[kLowerLegL][0] += 54.f * comp; base.j[kLowerLegR][0] += 54.f * comp;
      base.j[kFootL][0] -= 14.f * comp; base.j[kFootR][0] -= 14.f * comp;
    }
  }

  // 5. Dual-layer upper-body overlay blending
  float target_ub = 0.0f;
  EvalSample upper_s{};
  UpperMaskKind umask = UpperMaskKind::BothArmsAndTorso;
  if (active_upper_action_.has_value()) {
    const auto& um = human_action_metadata(*active_upper_action_);
    upper_action_time_s_ += dt;
    if (!um.looping && upper_action_time_s_ >= um.default_duration_s) {
      active_upper_action_.reset(); upper_action_time_s_ = 0.0f;
    } else {
      target_ub = um.looping ? 1.0f : hold_env(clamp01(upper_action_time_s_ / std::max(0.25f, um.default_duration_s)), 0.12f, 0.86f);
      upper_s = eval_action_sample(*active_upper_action_, upper_action_time_s_, um.default_duration_s, 0.0f, false);
      umask = upper_mask_for_action(*active_upper_action_);
    }
  }
  upper_blend_01_ = exp_smooth(upper_blend_01_, target_ub, dt, 0.09f);
  if (active_upper_action_.has_value() && upper_blend_01_ > 1e-4f) {
    for (size_t i = 0u; i < kJoints; ++i) {
      const float w = joint_upper_mask_weight(umask, i) * upper_blend_01_;
      if (w > 0.0f) for (size_t k = 0u; k < 3u; ++k) base.j[i][k] = lerpf(base.j[i][k], upper_s.j[i][k], w);
    }
    if (upper_s.breath_override >= 0.0f)
      base.breath_override = (base.breath_override >= 0.0f) ? lerpf(base.breath_override, upper_s.breath_override, upper_blend_01_) : upper_s.breath_override;
    if (upper_s.blink_override >= 0.0f) base.blink_override = std::max(base.blink_override, upper_s.blink_override * upper_blend_01_);
    if (upper_s.garment_stage != GarmentLifecycleStage::None) {
      base.garment_stage = upper_s.garment_stage; base.garment_progress_01 = upper_s.garment_progress_01;
    }
  }

  // 6. Mouse gaze / 3D click target gaze / direct look + biological micro-life
  float want_gy = std::clamp(in_look_yaw + mouse_look_yaw_deg_, -65.f, 65.f);
  float want_gp = std::clamp(in_look_pitch + mouse_look_pitch_deg_, -35.f, 35.f);
  if (has_click_gaze_target_) {
    const float dx = click_gaze_target_m_[0] - world_pos_m_[0];
    const float dy = click_gaze_target_m_[1] - (jump_y_m_ + 1.58f + base.pelvis_y);
    const float dz = click_gaze_target_m_[2] - world_pos_m_[2];
    const float lf = dx * fwd_x + dz * fwd_z, ll = dx * cy - dz * sy;
    want_gy = std::clamp(std::atan2(ll, lf) * kRad2Deg, -65.f, 65.f);
    want_gp = std::clamp(-std::atan2(dy, std::max(0.05f, std::sqrt(lf * lf + ll * ll))) * kRad2Deg, -35.f, 35.f);
  }
  smooth_look_yaw_deg_ = exp_smooth(smooth_look_yaw_deg_, want_gy, dt, 0.10f);
  smooth_look_pitch_deg_ = exp_smooth(smooth_look_pitch_deg_, want_gp, dt, 0.10f);
  base.j[kCervical][1] += smooth_look_yaw_deg_ * 0.55f; base.j[kCranium][1] += smooth_look_yaw_deg_ * 0.45f;
  base.j[kCervical][0] += smooth_look_pitch_deg_ * 0.55f; base.j[kCranium][0] += smooth_look_pitch_deg_ * 0.45f;

  const float exert = clamp01(speed_m_s / std::max(0.5f, config_.sprint_speed_m_s));
  breath_phase_rad_ = std::fmod(breath_phase_rad_ + kTwoPi * lerpf(0.24f, 0.56f, exert) * dt, kTwoPi);
  float breath_01 = clamp01(0.5f - 0.5f * std::cos(breath_phase_rad_) + 0.10f * std::sin(2.0f * breath_phase_rad_));
  if (base.breath_override >= 0.0f) breath_01 = clamp01(base.breath_override);

  blink_timer_s_ += dt;
  if (blink_timer_s_ >= blink_interval_s_) {
    blink_timer_s_ -= blink_interval_s_;
    blink_interval_s_ = 3.8f + 0.35f * std::sin(sim_time_s_ * 0.71f);
  }
  float blink_01 = compute_blink_01(blink_timer_s_);
  if (base.blink_override >= 0.0f) blink_01 = std::max(blink_01, clamp01(base.blink_override));

  if (config_.enable_micro_life && base.micro_life_scale > 1e-3f) {
    const float bc = (breath_01 - 0.5f) * 2.0f * base.micro_life_scale * (1.0f + 0.6f * exert);
    base.j[kThorax][0] -= 1.1f * bc; base.j[kLumbar][0] -= 0.35f * bc;
    base.j[kShoulderL][2] += 1.2f * bc; base.j[kShoulderR][2] -= 1.2f * bc;
  }
  clamp_human_pose_to_rom(base.j);
  base.j[kPelvis] = {0.0f, 0.0f, 0.0f};

  // 7. Critically damped inertialization on any state switch or large pose jump
  PoseState next_raw{base.j, base.root_rot, base.pelvis_y};
  bool need_trans = (active_base_action_ != prev_base) || (active_upper_action_ != prev_upper);
  if (!need_trans && has_prev_output_) {
    float max_jmp = 0.0f;
    for (size_t i = 0u; i < kJoints; ++i)
      for (size_t k = 0u; k < 3u; ++k) max_jmp = std::max(max_jmp, std::fabs(next_raw.joint_euler_deg[i][k] - prev_raw_.joint_euler_deg[i][k]));
    for (size_t k = 0u; k < 3u; ++k) max_jmp = std::max(max_jmp, std::fabs(next_raw.root_rot_deg[k] - prev_raw_.root_rot_deg[k]));
    if (max_jmp > 24.0f) need_trans = true;
  }
  if (need_trans && has_prev_output_) absorb_transition_offset(next_raw);
  decay_transition_offsets(dt);

  PoseState out{};
  for (size_t i = 0u; i < kJoints; ++i)
    for (size_t k = 0u; k < 3u; ++k) out.joint_euler_deg[i][k] = next_raw.joint_euler_deg[i][k] + offset_x_.joint_euler_deg[i][k];
  for (size_t k = 0u; k < 3u; ++k) out.root_rot_deg[k] = std::clamp(next_raw.root_rot_deg[k] + offset_x_.root_rot_deg[k], -180.f, 180.f);
  out.pelvis_y_offset_m = next_raw.pelvis_y_offset_m + offset_x_.pelvis_y_offset_m;
  clamp_human_pose_to_rom(out.joint_euler_deg);
  out.joint_euler_deg[kPelvis] = {0.0f, 0.0f, 0.0f};

  if (has_prev_output_) {
    const float inv = 1.0f / dt;
    for (size_t i = 0u; i < kJoints; ++i)
      for (size_t k = 0u; k < 3u; ++k) out_vel_.joint_euler_deg[i][k] = (out.joint_euler_deg[i][k] - prev_out_.joint_euler_deg[i][k]) * inv;
    for (size_t k = 0u; k < 3u; ++k) out_vel_.root_rot_deg[k] = (out.root_rot_deg[k] - prev_out_.root_rot_deg[k]) * inv;
    out_vel_.pelvis_y_offset_m = (out.pelvis_y_offset_m - prev_out_.pelvis_y_offset_m) * inv;
  }
  prev_raw_ = next_raw; prev_out_ = out; has_prev_output_ = true;

  // 8. Assemble per-frame output
  world_pos_m_[1] = jump_y_m_;
  HumanActionFrame f{};
  f.joint_euler_deg = out.joint_euler_deg; f.root_rot_deg = out.root_rot_deg;
  f.world_pos_m = world_pos_m_; f.world_yaw_rad = world_yaw_rad_;
  f.pelvis_y_offset_m = out.pelvis_y_offset_m; f.speed_m_s = speed_m_s;
  f.gait_phase_rad = gait_phase_rad_; f.stride_frequency_hz = stride_freq_hz_;
  f.jaw_open_deg = out.joint_euler_deg[kMandible][0]; f.blink_01 = blink_01; f.breath_01 = breath_01;
  f.gaze_yaw_deg = smooth_look_yaw_deg_; f.gaze_pitch_deg = smooth_look_pitch_deg_;
  f.has_gaze_target = has_click_gaze_target_; f.gaze_target_world_pos = click_gaze_target_m_;
  f.left_foot_grounded = base.left_grounded; f.right_foot_grounded = base.right_grounded;
  f.slow_walk_active = (slow_walk_blend_01_ > 0.45f) && (speed_m_s > 0.08f);
  f.high_leap_active = high_leap_active_;
  f.active_base_action = active_base_action_; f.active_upper_action = active_upper_action_;
  f.upper_layer_weight_01 = upper_blend_01_;
  f.garment_stage = base.garment_stage; f.garment_progress_01 = base.garment_progress_01;
  f.foot_support_y_m = base.foot_support_y;
  f.active_urinary_posture = action_id_to_urinary_posture(active_base_action_);
  current_frame_ = f;
  return f;
}

}  // namespace bs::physics
