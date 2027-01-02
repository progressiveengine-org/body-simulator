// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Ergonomic Bathroom & Urodynamic Posture Biomechanics, Soft-Tissue Seat-Rim Contact Compression,
 * and Ballistic Stream-Directionality Steering (`bs::physics`, C++20/C++23, header-only).
 *
 * Strictly 1:1 SI metric units (m, kg, N, Pa, deg), adult ages 18-95y.
 * Preserves `DiagnosticWideSquat` and models the complete 6-posture bathroom/urodynamic suite:
 *   1. `DiagnosticWideSquat`  : Existing wide diagnostic squat (100% preserved kinematics).
 *   2. `SeatedToiletContact`  : Seated on 0.42 m rim (~68% mass ischial/thigh load, 4-9 mm soft-tissue
 *                               flattening, relaxed downward stream straight into toilet trap).
 *   3. `SeatedToiletHover`    : Hygienic hover 35-65 mm above 0.42 m rim (0 N rim contact force,
 *                               18-26 deg CoM counter-lean, 0.65-0.85 quad activation).
 *   4. `DeepFloorSquat`       : Full-flexion floor squat (hip 118-132, knee 128-142, ankle 28-36 deg,
 *                               puborectalis anorectal angle ~125 deg, floor y = 0.004 m).
 *   5. `ToiletRimPerchSquat`  : Full-flexion squat perched on 0.42 m rim (toe-ball contact, vertical drop).
 *   6. `StandingForwardAimed` : Standing 0.22-0.38 m ahead of rim with labial-tension alignment,
 *                               anterior pelvic tilt, and manual-skill stream steering + ballistics.
 *
 * Perineal/meatal geometry and FSI steering bridges are strictly gated under
 * `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)` with clean zero-geometry CENSORED stubs.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"
#include "physics/posture_equilibrium_proof.h"

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#endif

namespace bs::physics {

// Canonical 1:1 SI metric architectural toilet & limestone floor constants (match apartment_world.h).
inline constexpr float kPostureFloorSurfaceY = 0.004f;
inline constexpr float kPostureToiletSeatHeightM = 0.420f;
inline constexpr float kPostureToiletRimHeightM = 0.405f;
inline constexpr float kPostureToiletWaterY = 0.235f;
inline constexpr float kPostureToiletTrapY = 0.185f;
inline constexpr float kPostureSeatOuterRxM = 0.185f;
inline constexpr float kPostureSeatOuterRzM = 0.233f;
inline constexpr float kPostureSeatInnerRxM = 0.122f;
inline constexpr float kPostureSeatInnerRzM = 0.168f;
inline constexpr float kPostureWaterRxM = 0.098f;
inline constexpr float kPostureWaterRzM = 0.132f;

enum class UrinaryPostureKind : uint8_t {
  DiagnosticWideSquat = 0u,
  SeatedToiletContact = 1u,
  SeatedToiletHover = 2u,
  DeepFloorSquat = 3u,
  ToiletRimPerchSquat = 4u,
  StandingForwardAimed = 5u,
};

inline constexpr size_t kUrinaryPostureCount = 6u;

enum class SeatRimContactMode : uint8_t {
  None = 0u,
  IschialGlutealSeat = 1u,
  FootToeBallPerch = 2u,
};

struct ToiletGeometrySpec {
  std::array<float, 2> bowl_center_xz_m{0.0f, 0.0f};
  float floor_y_m = kPostureFloorSurfaceY;
  float seat_height_m = kPostureToiletSeatHeightM;
  float rim_height_m = kPostureToiletRimHeightM;
  float bowl_water_y_m = kPostureToiletWaterY;
  float seat_outer_rx_m = kPostureSeatOuterRxM;
  float seat_outer_rz_m = kPostureSeatOuterRzM;
  float seat_inner_rx_m = kPostureSeatInnerRxM;
  float seat_inner_rz_m = kPostureSeatInnerRzM;
  float water_rx_m = kPostureWaterRxM;
  float water_rz_m = kPostureWaterRzM;
};

struct UrinaryPostureControl {
  UrinaryPostureKind kind = UrinaryPostureKind::DiagnosticWideSquat;
  bs::BiologicalSex sex = bs::BiologicalSex::Female;
  float age_years = 28.0f;                    // Clamped to adult [18..95]y
  float body_mass_kg = 62.0f;                 // [38..160] kg
  float stature_m = 1.68f;                    // [1.45..2.05] m
  float body_fat_01 = 0.24f;                  // [0.08..0.50]
  float hover_clearance_m = 0.050f;           // SeatedToiletHover [0.035..0.065] m
  float standing_distance_m = 0.28f;          // StandingForwardAimed ahead of rim [0.22..0.38] m
  float trunk_lean_override_deg = -1.0f;      // <0 uses biomechanical default
  float labial_tension_alignment_01 = 0.0f;   // [0..1] manual tissue alignment
  float pelvic_anterior_tilt_deg = 0.0f;      // [-10..+22] deg anterior pelvic tilt
  float manual_skill_01 = 0.0f;               // [0..1] visuomotor aiming proficiency
  float lateral_aim_offset_deg = 0.0f;        // [-15..+15] deg lateral azimuth offset
  ToiletGeometrySpec toilet{};
  // Optional physical finger-to-labia traction coupling for StandingForwardAimed (<0 = analytical default).
  float finger_tip_to_labia_mm = -1.0f;
  std::array<float, 3> finger_traction_vector{0.0f, 0.78f, 0.62f};
};

struct SeatRimContactState {
  SeatRimContactMode mode = SeatRimContactMode::None;
  bool in_contact = false;
  float seat_height_m = kPostureToiletSeatHeightM;
  float rim_clearance_m = 0.0f;
  float rim_contact_force_n = 0.0f;
  float floor_foot_force_n = 0.0f;
  float upper_body_load_fraction_01 = 0.0f;
  float rim_contact_area_cm2 = 0.0f;
  float mean_rim_pressure_kpa = 0.0f;
  float peak_ischial_pressure_kpa = 0.0f;
  float gluteal_flattening_mm = 0.0f;
  float posterior_thigh_flattening_mm = 0.0f;
};

struct PostureBiomechanicsMetrics {
  float hip_flexion_deg = 0.0f;
  float knee_flexion_deg = 0.0f;
  float ankle_dorsiflexion_deg = 0.0f;
  float trunk_forward_lean_deg = 0.0f;
  float pelvic_tilt_deg = 0.0f;
  float anorectal_angle_deg = 92.0f;
  float pelvic_floor_relaxation_01 = 0.70f;
  float quad_activation_01 = 0.08f;
  float glute_activation_01 = 0.08f;
  float foot_support_y_m = kPostureFloorSurfaceY;
  float pelvis_height_y_m = 0.90f;
  float com_support_margin_m = 0.08f;
  bool feet_flat_on_floor = true;
  bool feet_perched_on_rim = false;
};

struct BallisticTargetTelemetry {
  bool uses_toilet_target = true;
  std::array<float, 3> meatus_position_m{0.0f, 0.42f, 0.0f};
  std::array<float, 3> meatus_direction{0.0f, -0.98f, 0.18f};
  std::array<float, 3> hit_pos_m{0.0f, kPostureToiletWaterY, 0.0f};
  std::array<float, 2> target_center_xz_m{0.0f, 0.0f};
  float exit_speed_m_s = 0.0f;
  float impact_speed_m_s = 0.0f;
  float time_of_flight_s = 0.0f;
  float arc_length_m = 0.0f;
  float bowl_miss_distance_mm = 0.0f;
  float bowl_rim_norm_radius = 0.0f;
  float bowl_water_norm_radius = 0.0f;
  bool hit_inside_bowl = false;
  bool hit_inside_water = false;
  float hit_bowl_rate_01 = 0.0f;
  float jet_dispersion_half_angle_deg = 2.0f;
  float coanda_coupling_01 = 0.50f;
  float exit_speed_retention_01 = 1.0f;
  float labial_deflection_deg = 0.0f;
  float splash_radius_mm = 0.0f;
  float skin_wetting_fraction_01 = 0.0f;
};

struct UrinaryPostureRigPose {
  std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  float pelvis_y_offset_m = 0.0f;
  float foot_support_y_m = kPostureFloorSurfaceY;
  bool left_foot_grounded = true;
  bool right_foot_grounded = true;
};

enum class LabialTractionGripKind : uint8_t {
  None = 0u,
  BilateralIndexMiddle = 1u,
  BilateralThumbIndex = 2u,
  SingleHandVSpread = 3u,
};

struct LabialFingerTractionState {
  bool active = false;
  float traction_magnitude_01 = 0.0f;
  float tip_to_labia_distance_mm = 180.0f;
  std::array<float, 3> traction_vector{0.0f, 0.78f, 0.62f};
  float labial_opening_aperture_mm = 5.2f;
  float meatus_elevation_delta_deg = 0.0f;
  float finger_v_spread_deg = 0.0f;
  LabialTractionGripKind grip_kind = LabialTractionGripKind::None;
  bool bilateral_traction = false;
  float traction_alignment_quality_01 = 0.0f;
  float lateral_spread_mm = 0.0f;
  float upward_lift_mm = 0.0f;
  std::array<float, 3> left_finger_contact_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> right_finger_contact_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> left_traction_dir{0.42f, 0.72f, 0.55f};
  std::array<float, 3> right_traction_dir{-0.42f, 0.72f, 0.55f};
};

struct UrinaryPostureSolution {
  UrinaryPostureKind kind = UrinaryPostureKind::DiagnosticWideSquat;
  SeatRimContactState seat_contact{};
  PostureBiomechanicsMetrics metrics{};
  BallisticTargetTelemetry ballistic{};
  UrinaryPostureRigPose rig_pose{};
  LabialFingerTractionState finger_traction{};
  PostureEquilibriumProof equilibrium{};
  float p_muo_posture_delta_cmh2o = 0.0f;
  float target_floor_y_m = kPostureFloorSurfaceY;
  std::array<float, 3> meatus_major_axis_hint{0.0f, 0.0f, 1.0f};
};

struct PerinealPostureFsiBridgeState {
  bool edition_enabled = false;
  bool applied = false;
  float rest_labial_aperture_mm = 0.0f;
  float tensioned_labial_aperture_mm = 0.0f;
  float fsi_grazing_occlusion_01 = 0.0f;
  float fsi_coanda_reduction_01 = 0.0f;
  float fsi_dispersion_deg = 0.0f;
  std::array<float, 3> aligned_meatus_pos_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> steered_meatus_dir{0.0f, -1.0f, 0.0f};
};

namespace posture_detail {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDeg2Rad = kPi / 180.0f;
inline constexpr float kRad2Deg = 180.0f / kPi;
inline constexpr float kGravity = 9.81f;

inline float clampf(float v, float lo, float hi) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float mix_f(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float smooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::array<float, 3> norm3(
    const std::array<float, 3>& v, const std::array<float, 3>& fb) noexcept {
  if (std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2])) {
    const float l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if (l2 > 1e-12f && std::isfinite(l2)) {
      const float inv = 1.0f / std::sqrt(l2);
      return {v[0] * inv, v[1] * inv, v[2] * inv};
    }
  }
  const float lf = std::sqrt(fb[0] * fb[0] + fb[1] * fb[1] + fb[2] * fb[2]);
  return (lf > 1e-6f && std::isfinite(lf)) ? std::array<float, 3>{fb[0] / lf, fb[1] / lf, fb[2] / lf}
                                           : std::array<float, 3>{0.0f, -1.0f, 0.0f};
}

inline void set_rig_sym(UrinaryPostureRigPose& p, size_t l, size_t r, float rx, float ry_l, float rz_l) noexcept {
  p.joint_euler_deg[l] = {rx, ry_l, rz_l};
  p.joint_euler_deg[r] = {rx, 0.0f - ry_l, 0.0f - rz_l};
}
inline void set_rig_spine_x(UrinaryPostureRigPose& p, float lx, float tx, float cx, float hx) noexcept {
  p.joint_euler_deg[1] = {lx, 0.0f, 0.0f};
  p.joint_euler_deg[2] = {tx, 0.0f, 0.0f};
  p.joint_euler_deg[3] = {cx, 0.0f, 0.0f};
  p.joint_euler_deg[4] = {hx, 0.0f, 0.0f};
}
inline void set_rig_arms_sym(UrinaryPostureRigPose& p, float ux, float uy_l, float uz_l, float ex) noexcept {
  set_rig_sym(p, 8u, 9u, ux, uy_l, uz_l);
  set_rig_sym(p, 10u, 11u, ex, 0.0f, 0.0f);
}
inline void set_rig_legs_sym(UrinaryPostureRigPose& p, float hx, float hy_l, float hz_l, float kx, float ax) noexcept {
  set_rig_sym(p, 14u, 15u, hx, hy_l, hz_l);
  set_rig_sym(p, 16u, 17u, kx, 0.0f, 0.0f);
  set_rig_sym(p, 18u, 19u, ax, 0.0f, 0.0f);
}

inline ToiletGeometrySpec sanitize_toilet(const ToiletGeometrySpec& in) noexcept {
  ToiletGeometrySpec t = in;
  t.bowl_center_xz_m[0] = std::isfinite(t.bowl_center_xz_m[0]) ? t.bowl_center_xz_m[0] : 0.0f;
  t.bowl_center_xz_m[1] = std::isfinite(t.bowl_center_xz_m[1]) ? t.bowl_center_xz_m[1] : 0.0f;
  t.floor_y_m = clampf(t.floor_y_m, -10.0f, 10.0f);
  t.seat_height_m = clampf(t.seat_height_m, t.floor_y_m + 0.25f, t.floor_y_m + 0.65f);
  t.rim_height_m = clampf(t.rim_height_m, t.floor_y_m + 0.22f, t.seat_height_m);
  t.bowl_water_y_m = clampf(t.bowl_water_y_m, t.floor_y_m + 0.08f, t.rim_height_m - 0.05f);
  t.seat_outer_rx_m = clampf(t.seat_outer_rx_m, 0.14f, 0.26f);
  t.seat_outer_rz_m = clampf(t.seat_outer_rz_m, 0.18f, 0.30f);
  t.seat_inner_rx_m = clampf(t.seat_inner_rx_m, 0.08f, t.seat_outer_rx_m - 0.02f);
  t.seat_inner_rz_m = clampf(t.seat_inner_rz_m, 0.10f, t.seat_outer_rz_m - 0.02f);
  t.water_rx_m = clampf(t.water_rx_m, 0.06f, t.seat_inner_rx_m);
  t.water_rz_m = clampf(t.water_rz_m, 0.08f, t.seat_inner_rz_m);
  return t;
}

struct BallisticRayResult {
  std::array<float, 3> hit_pos_m{0.0f, 0.0f, 0.0f};
  float impact_speed_m_s = 0.0f;
  float flight_time_s = 0.0f;
  float arc_length_m = 0.0f;
  bool hit_plane = false;
};

inline BallisticRayResult trace_ballistic_ray(
    const std::array<float, 3>& origin_m, const std::array<float, 3>& dir_unit,
    float exit_speed_m_s, float target_y_m, bool enable_air_drag = true, float gravity_m_s2 = kGravity) noexcept {
  BallisticRayResult res{};
  res.hit_pos_m = {origin_m[0], target_y_m, origin_m[2]};
  const float v0 = clampf(exit_speed_m_s, 0.0f, 10.0f);
  if (v0 <= 0.02f || origin_m[1] <= target_y_m) {
    res.impact_speed_m_s = v0;
    res.hit_plane = (origin_m[1] <= target_y_m);
    return res;
  }
  float px = origin_m[0], py = origin_m[1], pz = origin_m[2];
  float vx = dir_unit[0] * v0, vy = dir_unit[1] * v0, vz = dir_unit[2] * v0;
  const float k_drag = enable_air_drag ? ((0.045f * 1.225f) / (2.0f * 1015.0f * 0.0020f)) : 0.0f;
  constexpr float kDt = 0.004f;
  float t_acc = 0.0f, s_acc = 0.0f;
  for (int i = 0; i < 400; ++i) {
    const float spd = std::sqrt(vx * vx + vy * vy + vz * vz);
    const float ax = 0.0f - k_drag * spd * vx;
    const float ay = (0.0f - gravity_m_s2) - k_drag * spd * vy;
    const float az = 0.0f - k_drag * spd * vz;
    const float nvx = vx + ax * kDt, nvy = vy + ay * kDt, nvz = vz + az * kDt;
    const float mvx = 0.5f * (vx + nvx), mvy = 0.5f * (vy + nvy), mvz = 0.5f * (vz + nvz);
    const float npx = px + mvx * kDt, npy = py + mvy * kDt, npz = pz + mvz * kDt;
    if (npy <= target_y_m && py > target_y_m) {
      const float f = clamp01((py - target_y_m) / std::max(1e-6f, py - npy));
      const float fx = px + mvx * (kDt * f), fz = pz + mvz * (kDt * f);
      const float fvx = vx + ax * (kDt * f), fvy = vy + ay * (kDt * f), fvz = vz + az * (kDt * f);
      res.hit_pos_m = {fx, target_y_m, fz};
      res.impact_speed_m_s = std::sqrt(fvx * fvx + fvy * fvy + fvz * fvz);
      res.flight_time_s = t_acc + kDt * f;
      res.arc_length_m = s_acc + std::sqrt((fx - px) * (fx - px) + (target_y_m - py) * (target_y_m - py) + (fz - pz) * (fz - pz));
      res.hit_plane = true;
      return res;
    }
    s_acc += std::sqrt((npx - px) * (npx - px) + (npy - py) * (npy - py) + (npz - pz) * (npz - pz));
    t_acc += kDt; px = npx; py = npy; pz = npz; vx = nvx; vy = nvy; vz = nvz;
  }
  res.hit_pos_m = {px, target_y_m, pz};
  res.impact_speed_m_s = std::sqrt(vx * vx + vy * vy + vz * vz);
  res.flight_time_s = t_acc; res.arc_length_m = s_acc;
  return res;
}

inline float solve_ideal_ballistic_pitch_deg(
    float horiz_r_m, float drop_y_m, float exit_speed_m_s, float gravity_m_s2 = kGravity) noexcept {
  const float r = std::max(0.01f, horiz_r_m), dy = std::max(0.02f, drop_y_m), v = std::max(0.35f, exit_speed_m_s);
  const float a = (gravity_m_s2 * r * r) / (2.0f * v * v);
  const float disc = r * r - 4.0f * a * (a - dy);
  if (disc < 0.0f) return clampf(std::atan(r / (2.0f * a)) * kRad2Deg, -85.0f, 30.0f);
  const float tan_th = (r - std::sqrt(disc)) / std::max(1e-6f, 2.0f * a);
  return clampf(std::atan(tan_th) * kRad2Deg + 0.85f * clamp01(r / 0.50f), -85.0f, 20.0f);
}

inline std::array<float, 3> pitch_yaw_to_dir(float pitch_deg, float yaw_deg) noexcept {
  const float pr = pitch_deg * kDeg2Rad, yr = yaw_deg * kDeg2Rad, cp = std::cos(pr);
  return norm3({cp * std::sin(yr), std::sin(pr), cp * std::cos(yr)}, {0.0f, -1.0f, 0.0f});
}

}  // namespace posture_detail

[[nodiscard]] inline const char* urinary_posture_name(UrinaryPostureKind kind) noexcept {
  switch (kind) {
    case UrinaryPostureKind::DiagnosticWideSquat: return "Diagnostic Wide Squat";
    case UrinaryPostureKind::SeatedToiletContact: return "Seated Toilet Contact";
    case UrinaryPostureKind::SeatedToiletHover: return "Seated Toilet Hover";
    case UrinaryPostureKind::DeepFloorSquat: return "Deep Floor Squat";
    case UrinaryPostureKind::ToiletRimPerchSquat: return "Toilet Rim Perch Squat";
    case UrinaryPostureKind::StandingForwardAimed: return "Standing Forward Aimed";
  }
  return "Diagnostic Wide Squat";
}

[[nodiscard]] inline const char* urinary_posture_slug(UrinaryPostureKind kind) noexcept {
  switch (kind) {
    case UrinaryPostureKind::DiagnosticWideSquat: return "diagnostic_wide_squat";
    case UrinaryPostureKind::SeatedToiletContact: return "seated_toilet_contact";
    case UrinaryPostureKind::SeatedToiletHover: return "seated_toilet_hover";
    case UrinaryPostureKind::DeepFloorSquat: return "deep_floor_squat";
    case UrinaryPostureKind::ToiletRimPerchSquat: return "toilet_rim_perch_squat";
    case UrinaryPostureKind::StandingForwardAimed: return "standing_forward_aimed";
  }
  return "diagnostic_wide_squat";
}

[[nodiscard]] inline std::optional<UrinaryPostureKind> parse_urinary_posture(std::string_view slug) noexcept {
  std::string n;
  n.reserve(slug.size());
  for (char c : slug) n.push_back((c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  if (n == "diagnostic_wide_squat" || n == "urination_squat" || n == "wide_squat") return UrinaryPostureKind::DiagnosticWideSquat;
  if (n == "seated_toilet_contact" || n == "urination_seated_contact" || n == "seated_toilet" || n == "toilet_sit") return UrinaryPostureKind::SeatedToiletContact;
  if (n == "seated_toilet_hover" || n == "urination_seated_hover" || n == "toilet_hover" || n == "hover") return UrinaryPostureKind::SeatedToiletHover;
  if (n == "deep_floor_squat" || n == "urination_deep_squat" || n == "floor_squat") return UrinaryPostureKind::DeepFloorSquat;
  if (n == "toilet_rim_perch_squat" || n == "urination_rim_perch_squat" || n == "rim_perch_squat" || n == "perch_squat") return UrinaryPostureKind::ToiletRimPerchSquat;
  if (n == "standing_forward_aimed" || n == "urination_stand" || n == "standing_aimed") return UrinaryPostureKind::StandingForwardAimed;
  return std::nullopt;
}

/// Evaluates exact ballistic landing point, miss distance, cone hit rate, splash radius & skin wetting.
[[nodiscard]] inline BallisticTargetTelemetry evaluate_ballistic_target_telemetry(
    const ToiletGeometrySpec& toilet_in, bool uses_toilet_target,
    const std::array<float, 3>& meatus_pos_m, const std::array<float, 3>& meatus_dir_in,
    float exit_speed_m_s, float dispersion_half_angle_deg, float coanda_coupling_01,
    float exit_speed_retention_01, float labial_deflection_deg,
    float live_coanda_cling_frac_01 = -1.0f, bool enable_air_drag = true) noexcept {
  using namespace posture_detail;
  const ToiletGeometrySpec t = sanitize_toilet(toilet_in);
  const std::array<float, 3> dir = norm3(meatus_dir_in, {0.0f, -1.0f, 0.0f});
  const float target_y = uses_toilet_target ? t.bowl_water_y_m : t.floor_y_m;
  const float disp_deg = clampf(dispersion_half_angle_deg, 0.5f, 35.0f);
  const float v_exit = clampf(exit_speed_m_s, 0.0f, 8.0f);

  BallisticTargetTelemetry out{};
  out.uses_toilet_target = uses_toilet_target;
  out.meatus_position_m = meatus_pos_m;
  out.meatus_direction = dir;
  out.target_center_xz_m = t.bowl_center_xz_m;
  out.exit_speed_m_s = v_exit;
  out.jet_dispersion_half_angle_deg = disp_deg;
  out.coanda_coupling_01 = clamp01(coanda_coupling_01);
  out.exit_speed_retention_01 = clampf(exit_speed_retention_01, 0.65f, 1.0f);
  out.labial_deflection_deg = clampf(labial_deflection_deg, 0.0f, 65.0f);

  const BallisticRayResult c_ray = trace_ballistic_ray(meatus_pos_m, dir, v_exit, target_y, enable_air_drag);
  out.hit_pos_m = c_ray.hit_pos_m;
  out.impact_speed_m_s = c_ray.impact_speed_m_s;
  out.time_of_flight_s = c_ray.flight_time_s;
  out.arc_length_m = c_ray.arc_length_m;

  const float dx = c_ray.hit_pos_m[0] - t.bowl_center_xz_m[0];
  const float dz = c_ray.hit_pos_m[2] - t.bowl_center_xz_m[1];
  out.bowl_miss_distance_mm = std::sqrt(dx * dx + dz * dz) * 1000.0f;
  out.bowl_rim_norm_radius = std::sqrt((dx / t.seat_inner_rx_m) * (dx / t.seat_inner_rx_m) + (dz / t.seat_inner_rz_m) * (dz / t.seat_inner_rz_m));
  out.bowl_water_norm_radius = std::sqrt((dx / t.water_rx_m) * (dx / t.water_rx_m) + (dz / t.water_rz_m) * (dz / t.water_rz_m));
  out.hit_inside_bowl = uses_toilet_target && (out.bowl_rim_norm_radius <= 1.0f);
  out.hit_inside_water = uses_toilet_target && (out.bowl_water_norm_radius <= 1.0f);

  const std::array<float, 3> ref = (std::fabs(dir[0]) < 0.85f) ? std::array<float, 3>{1.0f, 0.0f, 0.0f}
                                                               : std::array<float, 3>{0.0f, 0.0f, 1.0f};
  const std::array<float, 3> u_ax = norm3({dir[1] * ref[2] - dir[2] * ref[1], dir[2] * ref[0] - dir[0] * ref[2], dir[0] * ref[1] - dir[1] * ref[0]}, {1.0f, 0.0f, 0.0f});
  const std::array<float, 3> v_ax = norm3({dir[1] * u_ax[2] - dir[2] * u_ax[1], dir[2] * u_ax[0] - dir[0] * u_ax[2], dir[0] * u_ax[1] - dir[1] * u_ax[0]}, {0.0f, 0.0f, 1.0f});

  if (uses_toilet_target && v_exit > 0.05f) {
    float w_sum = 0.0f, hit_w = 0.0f;
    auto sample_ray = [&](float rad_frac, float phi_rad, float weight) {
      const float ang = disp_deg * rad_frac * kDeg2Rad, sa = std::sin(ang), ca = std::cos(ang);
      const float cp = std::cos(phi_rad), sp = std::sin(phi_rad);
      const std::array<float, 3> rdir = norm3(
          {dir[0] * ca + (u_ax[0] * cp + v_ax[0] * sp) * sa,
           dir[1] * ca + (u_ax[1] * cp + v_ax[1] * sp) * sa,
           dir[2] * ca + (u_ax[2] * cp + v_ax[2] * sp) * sa}, dir);
      const BallisticRayResult rr = trace_ballistic_ray(meatus_pos_m, rdir, v_exit, target_y, enable_air_drag);
      const float rx = (rr.hit_pos_m[0] - t.bowl_center_xz_m[0]) / t.seat_inner_rx_m;
      const float rz = (rr.hit_pos_m[2] - t.bowl_center_xz_m[1]) / t.seat_inner_rz_m;
      w_sum += weight;
      if ((rx * rx + rz * rz) <= 1.0f) hit_w += weight;
    };
    sample_ray(0.0f, 0.0f, 0.36f);
    for (int k = 0; k < 8; ++k) sample_ray(0.72f, static_cast<float>(k) * (0.25f * kPi), 0.08f);
    out.hit_bowl_rate_01 = (w_sum > 0.0f) ? clamp01(hit_w / w_sum) : 0.0f;
  }

  const float disp_fp_mm = c_ray.arc_length_m * std::tan(disp_deg * kDeg2Rad) * 1000.0f;
  const float we_imp = (1015.0f * out.impact_speed_m_s * out.impact_speed_m_s * 0.0038f) / 0.066f;
  const float crown_mm = (we_imp > 35.0f) ? (12.0f * std::log(std::max(1.0f, we_imp / 35.0f))) : 2.0f;
  out.splash_radius_mm = clampf((disp_fp_mm * 0.65f + crown_mm) * (out.hit_inside_water ? 0.72f : 1.38f), 4.0f, 180.0f);

  const float we_exit = (1015.0f * v_exit * v_exit * 0.0042f) / 0.066f;
  const float cling_est = (live_coanda_cling_frac_01 >= 0.0f)
                              ? clamp01(live_coanda_cling_frac_01)
                              : clamp01((1.0f / (1.0f + std::pow(we_exit / 12.0f, 3.0f))) * out.coanda_coupling_01);
  const float graze_wet = clamp01((disp_deg - 2.5f) / 22.0f) * out.coanda_coupling_01 * 0.62f;
  const float deflect_wet = clamp01(out.labial_deflection_deg / 45.0f) * 0.25f;
  out.skin_wetting_fraction_01 = clamp01(std::max(cling_est, graze_wet + deflect_wet));
  return out;
}

/// Evaluates complete biomechanical state for any of the 6 bathroom/urodynamic postures.
[[nodiscard]] inline UrinaryPostureSolution evaluate_urinary_posture_biomechanics(
    const UrinaryPostureControl& ctrl_in, float nominal_exit_speed_m_s = 1.82f) noexcept {
  using namespace posture_detail;
  UrinaryPostureSolution sol{};
  sol.kind = ctrl_in.kind;

  const ToiletGeometrySpec t = sanitize_toilet(ctrl_in.toilet);
  const bool is_female = (ctrl_in.sex == bs::BiologicalSex::Female);
  const float age = clampf(ctrl_in.age_years, 18.0f, 95.0f);
  const float age_frac = clamp01((age - 25.0f) / 70.0f);
  const float mass_kg = clampf(ctrl_in.body_mass_kg, 38.0f, 160.0f);
  const float stature = clampf(ctrl_in.stature_m, 1.45f, 2.05f);
  const float s_scale = stature / 1.68f;
  const float fat_01 = clampf(ctrl_in.body_fat_01, 0.08f, 0.50f);
  const float weight_n = mass_kg * kGravity;
  const float v_nom = clampf(nominal_exit_speed_m_s, 0.35f, 4.5f);
  const float cx = t.bowl_center_xz_m[0], cz = t.bowl_center_xz_m[1];

  sol.seat_contact.seat_height_m = t.seat_height_m;
  sol.meatus_major_axis_hint = is_female ? std::array<float, 3>{0.0f, 0.0f, 1.0f} : std::array<float, 3>{0.0f, 1.0f, 0.0f};

  float disp_deg = is_female ? 3.2f : 2.4f, coanda_c = is_female ? 0.55f : 0.28f;
  float speed_ret = 0.98f, labial_defl = 0.0f;
  bool uses_toilet = true;
  std::array<float, 3> m_pos{cx, t.seat_height_m, cz}, m_dir{0.0f, -0.98f, 0.18f};

  EquilibriumPostureSpec eq_spec{};
  eq_spec.sex = ctrl_in.sex;
  eq_spec.age_years = age;
  eq_spec.body_mass_kg = mass_kg;
  eq_spec.stature_m = stature;
  eq_spec.foot_support_y_m = t.floor_y_m;
  eq_spec.seat_height_m = t.seat_height_m;
  eq_spec.bowl_center_xz_m = t.bowl_center_xz_m;
  eq_spec.seat_outer_rx_m = t.seat_outer_rx_m;
  eq_spec.seat_outer_rz_m = t.seat_outer_rz_m;
  eq_spec.seat_inner_rx_m = t.seat_inner_rx_m;
  eq_spec.seat_inner_rz_m = t.seat_inner_rz_m;

  switch (ctrl_in.kind) {
    case UrinaryPostureKind::DiagnosticWideSquat: {
      uses_toilet = false; sol.target_floor_y_m = t.floor_y_m;
      sol.seat_contact.floor_foot_force_n = weight_n;
      sol.metrics = {98.0f, 110.0f, 22.0f, 22.0f, 22.0f, 114.0f, 0.90f, 0.52f, 0.44f, t.floor_y_m, 0.46f * s_scale, 0.075f, true, false};
      sol.rig_pose.pelvis_y_offset_m = -0.44f; sol.rig_pose.foot_support_y_m = t.floor_y_m;
      sol.rig_pose.root_rot_deg = {22.0f, 0.0f, 0.0f};
      set_rig_spine_x(sol.rig_pose, 16.0f, 10.0f, -10.0f, -6.0f);
      set_rig_arms_sym(sol.rig_pose, -38.0f, -10.0f, 18.0f, -44.0f);
      set_rig_legs_sym(sol.rig_pose, -98.0f, 20.0f, 28.0f, 110.0f, -22.0f);
      eq_spec.hand_mode = HandPlacementKind::WideSquatThighKneeRest;
      eq_spec.lock_leg_angles = true;
      eq_spec.min_trunk_pitch_deg = 38.0f; eq_spec.max_trunk_pitch_deg = 52.0f;
      eq_spec.target_ap_frac_01 = 0.46f;
      m_pos = {cx, t.floor_y_m + 0.30f * s_scale, cz + 0.04f};
      m_dir = norm3({0.0f, -0.96f, 0.28f}, {0.0f, -1.0f, 0.0f});
      disp_deg = is_female ? 3.5f : 2.6f; coanda_c = is_female ? 0.62f : 0.30f;
      sol.p_muo_posture_delta_cmh2o = -0.25f;
      break;
    }
    case UrinaryPostureKind::SeatedToiletContact: {
      uses_toilet = true; sol.target_floor_y_m = t.bowl_water_y_m;
      const float lean = (ctrl_in.trunk_lean_override_deg >= 0.0f) ? clampf(ctrl_in.trunk_lean_override_deg, 6.0f, 20.0f) : 11.0f;
      const float load_frac = clampf(0.695f - 0.0014f * lean, 0.64f, 0.72f);
      const float f_rim = weight_n * load_frac;
      const float ring_area = kPi * (t.seat_outer_rx_m * t.seat_outer_rz_m - t.seat_inner_rx_m * t.seat_inner_rz_m);
      const float area_m2 = std::max(0.025f, ring_area * clampf(0.50f + 0.24f * fat_01 + 0.06f * (s_scale - 1.0f), 0.46f, 0.68f));
      const float mean_p = (f_rim / area_m2) * 1.0e-3f;
      const float peak_p = mean_p * clampf(3.05f - 1.15f * fat_01 + 0.45f * age_frac, 2.2f, 3.8f);
      const float h_glute = clampf(0.028f + 0.048f * fat_01 - 0.005f * age_frac, 0.026f, 0.056f);
      const float e_eff = clampf(48.0f - 22.0f * fat_01 + 9.0f * age_frac, 26.0f, 60.0f);
      const float lin_s = mean_p / std::max(10.0f, e_eff);
      const float flat_mm = clampf(h_glute * (lin_s / (1.0f + 1.45f * lin_s)) * 1000.0f, 4.0f, 9.0f);

      sol.seat_contact = {SeatRimContactMode::IschialGlutealSeat, true, t.seat_height_m, 0.0f, f_rim,
                          std::max(0.0f, weight_n - f_rim), load_frac, area_m2 * 1.0e4f, mean_p, peak_p,
                          flat_mm, flat_mm * 0.74f};
      sol.metrics = {92.0f, 92.0f, 2.0f, lean, 0.35f * lean, 102.0f + 0.35f * lean, 0.93f, 0.06f, 0.05f,
                     t.floor_y_m, t.seat_height_m + 0.078f * s_scale - flat_mm * 1.0e-3f, 0.14f, true, false};
      sol.rig_pose.pelvis_y_offset_m = -0.435f - flat_mm * 1.0e-3f; sol.rig_pose.foot_support_y_m = t.floor_y_m;
      sol.rig_pose.root_rot_deg = {0.35f * lean, 0.0f, 0.0f};
      set_rig_spine_x(sol.rig_pose, 0.40f * lean + 1.5f, 0.25f * lean + 1.0f, -4.0f, 2.0f);
      set_rig_arms_sym(sol.rig_pose, -16.0f, -8.0f, 8.0f, -48.0f);
      set_rig_legs_sym(sol.rig_pose, -92.0f, 9.0f, 11.0f, 92.0f, -2.0f);
      eq_spec.seated_on_rim = true;
      eq_spec.seat_load_fraction_01 = load_frac;
      eq_spec.hand_mode = HandPlacementKind::SeatedMidThighRest;
      eq_spec.lock_leg_angles = true;
      eq_spec.lock_trunk_angles = true;
      m_pos = {cx, t.seat_height_m - 0.008f - flat_mm * 0.5e-3f, cz - (is_female ? 0.018f : 0.005f)};
      m_dir = norm3({0.0f, -0.992f, is_female ? 0.126f : 0.165f}, {0.0f, -1.0f, 0.0f});
      disp_deg = is_female ? 2.4f : 1.8f; coanda_c = is_female ? 0.32f : 0.22f; speed_ret = 0.99f;
      break;
    }
    case UrinaryPostureKind::SeatedToiletHover: {
      uses_toilet = true; sol.target_floor_y_m = t.bowl_water_y_m;
      const float clearance = clampf(ctrl_in.hover_clearance_m, 0.035f, 0.065f);
      const float depth = clamp01((0.065f - clearance) / 0.030f);
      // True 18-segment CoM-balanced hover squat: forward torso pitch 39-47 deg + shin dorsiflexion
      // + hands braced naturally on anterior distal thighs/knees keeping CoM strictly over midfoot!
      const float lean = (ctrl_in.trunk_lean_override_deg >= 0.0f) ? clampf(ctrl_in.trunk_lean_override_deg, 38.0f, 48.0f) : mix_f(40.0f, 46.5f, depth);
      const float hip_f = mix_f(93.0f, 100.0f, depth), knee_f = mix_f(98.0f, 106.0f, depth), ank_d = mix_f(26.0f, 31.0f, depth);
      const float quad = clampf(mix_f(0.68f, 0.83f, depth) + 0.03f * age_frac, 0.65f, 0.85f);
      const float glute = clampf(mix_f(0.60f, 0.78f, depth) + 0.02f * age_frac, 0.56f, 0.82f);

      sol.seat_contact = {SeatRimContactMode::None, false, t.seat_height_m, clearance, 0.0f, weight_n, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      sol.metrics = {hip_f, knee_f, ank_d, lean, 0.56f * lean, 102.0f, 0.74f, quad, glute,
                     t.floor_y_m, t.seat_height_m + clearance + 0.078f * s_scale, 0.048f, true, false};
      sol.rig_pose.pelvis_y_offset_m = -0.435f + clearance; sol.rig_pose.foot_support_y_m = t.floor_y_m;
      sol.rig_pose.root_rot_deg = {0.56f * lean, 0.0f, 0.0f};
      set_rig_spine_x(sol.rig_pose, 0.28f * lean, 0.16f * lean, -20.0f, -12.0f);
      set_rig_arms_sym(sol.rig_pose, -32.0f, -8.0f, 14.0f, -26.0f);
      set_rig_legs_sym(sol.rig_pose, 0.0f - hip_f, 11.0f, 13.0f, knee_f, 0.0f - ank_d);
      eq_spec.hand_mode = HandPlacementKind::HoverDistalThighBrace;
      eq_spec.lock_trunk_angles = (ctrl_in.trunk_lean_override_deg >= 0.0f);
      eq_spec.min_trunk_pitch_deg = 38.5f; eq_spec.max_trunk_pitch_deg = 47.5f;
      eq_spec.min_hip_flex_deg = 90.0f; eq_spec.max_hip_flex_deg = 104.0f;
      eq_spec.min_knee_flex_deg = 94.0f; eq_spec.max_knee_flex_deg = 112.0f;
      eq_spec.min_ankle_dorsi_deg = 22.0f; eq_spec.max_ankle_dorsi_deg = 34.0f;
      eq_spec.target_ap_frac_01 = 0.46f;
      m_pos = {cx, t.seat_height_m + clearance + 0.008f, cz - 0.048f};
      m_dir = pitch_yaw_to_dir(clampf(solve_ideal_ballistic_pitch_deg(0.048f, m_pos[1] - t.bowl_water_y_m, v_nom), -82.0f, -62.0f), 0.0f);
      disp_deg = is_female ? 3.8f : 2.6f; coanda_c = is_female ? 0.44f : 0.25f; speed_ret = 0.97f;
      sol.p_muo_posture_delta_cmh2o = 1.4f;
      break;
    }
    case UrinaryPostureKind::DeepFloorSquat: {
      uses_toilet = false; sol.target_floor_y_m = t.floor_y_m;
      const float lean = (ctrl_in.trunk_lean_override_deg >= 0.0f) ? clampf(ctrl_in.trunk_lean_override_deg, 24.0f, 48.0f) : 40.0f;
      sol.seat_contact.floor_foot_force_n = weight_n;
      sol.metrics = {124.0f, 134.0f, 32.0f, lean, 22.0f, 125.0f, 0.98f, 0.34f, 0.28f,
                     t.floor_y_m, (t.floor_y_m + 0.33f) * s_scale, 0.064f, true, false};
      sol.rig_pose.pelvis_y_offset_m = -0.56f; sol.rig_pose.foot_support_y_m = t.floor_y_m;
      sol.rig_pose.root_rot_deg = {22.0f, 0.0f, 0.0f};
      set_rig_spine_x(sol.rig_pose, 11.0f, 7.0f, -18.0f, -10.0f);
      set_rig_arms_sym(sol.rig_pose, -54.0f, -8.0f, 18.0f, -42.0f);
      set_rig_legs_sym(sol.rig_pose, -124.0f, 12.0f, 15.0f, 136.0f, -32.0f);
      eq_spec.hand_mode = HandPlacementKind::SquatKneeShinRest;
      eq_spec.lock_trunk_angles = (ctrl_in.trunk_lean_override_deg >= 0.0f);
      eq_spec.min_trunk_pitch_deg = 32.0f; eq_spec.max_trunk_pitch_deg = 48.0f;
      eq_spec.min_hip_flex_deg = 120.0f; eq_spec.max_hip_flex_deg = 128.0f;
      eq_spec.min_knee_flex_deg = 132.0f; eq_spec.max_knee_flex_deg = 140.0f;
      eq_spec.min_ankle_dorsi_deg = 31.0f; eq_spec.max_ankle_dorsi_deg = 36.0f;
      eq_spec.target_ap_frac_01 = 0.46f;
      m_pos = {cx, t.floor_y_m + 0.255f * s_scale, cz + 0.025f};
      m_dir = norm3({0.0f, -0.975f, 0.222f}, {0.0f, -1.0f, 0.0f});
      disp_deg = is_female ? 2.6f : 2.1f; coanda_c = is_female ? 0.36f : 0.24f; speed_ret = 0.99f;
      sol.p_muo_posture_delta_cmh2o = -0.55f;
      break;
    }
    case UrinaryPostureKind::ToiletRimPerchSquat: {
      uses_toilet = true; sol.target_floor_y_m = t.bowl_water_y_m;
      const float lean = (ctrl_in.trunk_lean_override_deg >= 0.0f) ? clampf(ctrl_in.trunk_lean_override_deg, 28.0f, 50.0f) : 42.0f;
      const float ff_area = clampf(0.0046f + 0.0014f * s_scale, 0.0044f, 0.0068f);
      const float mean_p = (weight_n / ff_area) * 1.0e-3f;

      sol.seat_contact = {SeatRimContactMode::FootToeBallPerch, true, t.seat_height_m, 0.145f * s_scale,
                          weight_n, 0.0f, 1.0f, ff_area * 1.0e4f, mean_p, mean_p * 1.65f, 0.0f, 0.0f};
      sol.metrics = {126.0f, 138.0f, 34.0f, lean, 22.0f, 126.0f, 0.97f, 0.42f, 0.36f,
                     t.seat_height_m, t.seat_height_m + 0.31f * s_scale, 0.038f, false, true};
      sol.rig_pose.pelvis_y_offset_m = t.seat_height_m - 0.56f; sol.rig_pose.foot_support_y_m = t.seat_height_m;
      sol.rig_pose.root_rot_deg = {22.0f, 0.0f, 0.0f};
      set_rig_spine_x(sol.rig_pose, 12.0f, 8.0f, -20.0f, -10.0f);
      set_rig_arms_sym(sol.rig_pose, -56.0f, -6.0f, 18.0f, -44.0f);
      set_rig_legs_sym(sol.rig_pose, -126.0f, 6.0f, 8.0f, 138.0f, -34.0f);
      eq_spec.foot_support_y_m = t.seat_height_m;
      eq_spec.perched_on_rim = true;
      eq_spec.use_fixed_foot_yaw = true;
      eq_spec.fixed_foot_yaw_left_deg = -7.0f;
      eq_spec.fixed_foot_yaw_right_deg = 7.0f;
      eq_spec.hand_mode = HandPlacementKind::RimSquatKneeBrace;
      eq_spec.lock_trunk_angles = (ctrl_in.trunk_lean_override_deg >= 0.0f);
      eq_spec.min_trunk_pitch_deg = 34.0f; eq_spec.max_trunk_pitch_deg = 50.0f;
      eq_spec.min_hip_flex_deg = 120.0f; eq_spec.max_hip_flex_deg = 130.0f;
      eq_spec.min_knee_flex_deg = 130.0f; eq_spec.max_knee_flex_deg = 140.0f;
      eq_spec.min_ankle_dorsi_deg = 29.0f; eq_spec.max_ankle_dorsi_deg = 35.0f;
      eq_spec.target_ap_frac_01 = 0.48f;
      m_pos = {cx, t.seat_height_m + 0.24f * s_scale, cz - 0.014f};
      m_dir = pitch_yaw_to_dir(clampf(solve_ideal_ballistic_pitch_deg(0.014f, m_pos[1] - t.bowl_water_y_m, v_nom), -88.0f, -80.0f), 0.0f);
      disp_deg = is_female ? 2.5f : 2.0f; coanda_c = is_female ? 0.34f : 0.22f; speed_ret = 0.99f;
      sol.p_muo_posture_delta_cmh2o = -0.50f;
      break;
    }
    case UrinaryPostureKind::StandingForwardAimed: {
      uses_toilet = true; sol.target_floor_y_m = t.bowl_water_y_m;
      const float d_rim = clampf(ctrl_in.standing_distance_m, 0.22f, 0.38f);
      const float tension = clamp01(ctrl_in.labial_tension_alignment_01);
      const float tilt_deg = clampf(ctrl_in.pelvic_anterior_tilt_deg, -10.0f, 22.0f);
      const float skill = clamp01(ctrl_in.manual_skill_01);
      const float lat_deg = clampf(ctrl_in.lateral_aim_offset_deg, -15.0f, 15.0f);

      // Physical finger-to-labia traction engagement: aiming forward requires fingertips contacting and
      // pulling the anterior labia laterally & superiorly-anteriorly (+Y/+Z); downward or distant hands fail!
      const float contact_eng = (ctrl_in.finger_tip_to_labia_mm >= 0.0f)
                                    ? (1.0f - smooth01(8.0f, 28.0f, ctrl_in.finger_tip_to_labia_mm))
                                    : 1.0f;
      const std::array<float, 3> t_vec = norm3(ctrl_in.finger_traction_vector, {0.0f, 0.78f, 0.62f});
      const float up_fwd_align = (0.55f * std::max(0.0f, t_vec[1]) + 0.45f * std::max(0.0f, t_vec[2])) / 0.708f;
      const float sym_penalty = 1.0f - 0.55f * clamp01((std::fabs(t_vec[0]) - 0.25f) / 0.55f);
      const float lift_gain = clampf(up_fwd_align * sym_penalty, 0.06f, 1.0f);
      const float eff_tens = clamp01(tension * contact_eng * lift_gain);

      sol.finger_traction.active = is_female && (eff_tens > 0.05f);
      sol.finger_traction.traction_magnitude_01 = eff_tens;
      sol.finger_traction.tip_to_labia_distance_mm =
          (ctrl_in.finger_tip_to_labia_mm >= 0.0f) ? ctrl_in.finger_tip_to_labia_mm : ((eff_tens > 0.05f) ? mix_f(14.0f, 3.8f, eff_tens) : 180.0f);
      sol.finger_traction.traction_vector = t_vec;
      sol.finger_traction.labial_opening_aperture_mm = 5.2f + 11.8f * eff_tens * (0.75f + 0.25f * skill);
      sol.finger_traction.meatus_elevation_delta_deg = 42.0f * eff_tens;
      sol.finger_traction.finger_v_spread_deg = 26.0f * clamp01(tension * contact_eng);
      sol.finger_traction.grip_kind = sol.finger_traction.active ? LabialTractionGripKind::BilateralIndexMiddle : LabialTractionGripKind::None;
      sol.finger_traction.bilateral_traction = sol.finger_traction.active;
      sol.finger_traction.traction_alignment_quality_01 = sol.finger_traction.active ? lift_gain : 0.0f;
      sol.finger_traction.lateral_spread_mm = 11.8f * eff_tens;
      sol.finger_traction.upward_lift_mm = 8.6f * eff_tens;
      sol.finger_traction.left_traction_dir = norm3({0.42f, std::max(0.25f, t_vec[1]), std::max(0.20f, t_vec[2])}, {0.42f, 0.72f, 0.55f});
      sol.finger_traction.right_traction_dir = norm3({-0.42f, std::max(0.25f, t_vec[1]), std::max(0.20f, t_vec[2])}, {-0.42f, 0.72f, 0.55f});

      sol.seat_contact = {SeatRimContactMode::None, false, t.seat_height_m, 0.34f * s_scale, 0.0f, weight_n, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const float hip_hinge = clampf(5.0f + 7.5f * eff_tens + 0.25f * std::max(0.0f, tilt_deg), 4.0f, 18.0f);
      const float knee_bend = clampf(4.0f + 6.0f * eff_tens + 0.15f * std::max(0.0f, tilt_deg), 3.0f, 14.0f);
      const float pelvis_fwd = 0.040f + 0.068f * eff_tens + 0.0022f * std::max(0.0f, tilt_deg);
      const float horiz_to_bowl = std::max(0.14f, (t.seat_outer_rz_m + d_rim) - pelvis_fwd);
      const float y_meatus = (is_female ? (0.785f - 0.022f * clamp01(hip_hinge / 18.0f)) : (0.855f - 0.015f * clamp01(hip_hinge / 18.0f))) * s_scale;
      const float lean = (ctrl_in.trunk_lean_override_deg >= 0.0f) ? clampf(ctrl_in.trunk_lean_override_deg, 0.0f, 25.0f) : hip_hinge;

      sol.metrics = {hip_hinge, knee_bend, 2.0f + 0.25f * knee_bend, lean, tilt_deg, 92.0f,
                     0.80f + 0.08f * skill, 0.12f + 0.08f * clamp01(knee_bend / 14.0f),
                     0.14f + 0.10f * clamp01(std::fabs(tilt_deg) / 22.0f), t.floor_y_m,
                     (0.90f - 0.020f * clamp01(knee_bend / 14.0f)) * s_scale, 0.085f, true, false};
      sol.rig_pose.pelvis_y_offset_m = -0.018f * clamp01(knee_bend / 14.0f);
      sol.rig_pose.foot_support_y_m = t.floor_y_m;
      sol.rig_pose.root_rot_deg = {-2.5f + 0.65f * tilt_deg, 0.0f, 0.0f};
      set_rig_spine_x(sol.rig_pose, -2.0f + 0.35f * hip_hinge - 0.20f * tilt_deg, 2.0f + 0.25f * hip_hinge, 14.0f, 10.0f);
      set_rig_arms_sym(sol.rig_pose, -8.0f, -14.0f, 6.0f, -24.0f);
      // Natural hip-width stable stance (~34 cm ankle spread, gentle toe-out, soft knee bend).
      set_rig_legs_sym(sol.rig_pose, -2.0f - hip_hinge, 6.0f + 3.0f * eff_tens, 5.5f + 2.5f * eff_tens, knee_bend, -0.35f * knee_bend);

      eq_spec.hand_mode = sol.finger_traction.active ? HandPlacementKind::StandingBilateralLabialTraction
                                                     : HandPlacementKind::StandingRelaxedHips;
      eq_spec.labial_traction_01 = eff_tens;
      eq_spec.lock_leg_angles = true;  // Preserve calibrated pelvic anterior tilt and stance geometry
      eq_spec.lock_trunk_angles = (ctrl_in.trunk_lean_override_deg >= 0.0f);
      eq_spec.min_trunk_pitch_deg = -4.0f; eq_spec.max_trunk_pitch_deg = 22.0f;
      eq_spec.target_ap_frac_01 = 0.44f;

      m_pos = {cx, y_meatus, cz - horiz_to_bowl};
      if (is_female) {
        coanda_c = clampf(0.90f - 0.80f * eff_tens * (0.75f + 0.25f * skill), 0.06f, 0.95f);
        disp_deg = clampf(16.5f - 13.0f * eff_tens - 1.7f * (eff_tens * skill), 1.6f, 22.0f);
        speed_ret = clampf(0.76f + 0.23f * eff_tens * (0.80f + 0.20f * skill), 0.72f, 0.995f);
        labial_defl = clampf(38.0f * (1.0f - eff_tens) * (1.0f - 0.25f * skill), 0.0f, 45.0f);
        const float open_pitch = clampf(-83.0f + sol.finger_traction.meatus_elevation_delta_deg + 1.35f * tilt_deg, -88.0f, 16.0f);
        const float ideal_pitch = solve_ideal_ballistic_pitch_deg(horiz_to_bowl, y_meatus - t.bowl_water_y_m, v_nom * speed_ret);
        const float aim_auth = eff_tens * clamp01((tilt_deg + 4.0f) / 14.0f) * skill;
        m_dir = pitch_yaw_to_dir(mix_f(open_pitch, ideal_pitch, 0.96f * aim_auth), lat_deg);
      } else {
        coanda_c = clampf(0.30f - 0.16f * skill, 0.10f, 0.45f);
        disp_deg = clampf(4.2f - 2.4f * skill, 1.4f, 6.0f);
        speed_ret = clampf(0.96f + 0.03f * skill, 0.94f, 0.995f);
        const float open_pitch = clampf(-36.0f + 1.10f * tilt_deg, -65.0f, 15.0f);
        const float ideal_pitch = solve_ideal_ballistic_pitch_deg(horiz_to_bowl, y_meatus - t.bowl_water_y_m, v_nom * speed_ret);
        m_dir = pitch_yaw_to_dir(mix_f(open_pitch, ideal_pitch, 0.94f * skill), lat_deg);
      }
      sol.p_muo_posture_delta_cmh2o = 0.30f * (1.0f - skill);
      break;
    }
  }

  // Run true 18-segment physical static equilibrium proof, flush foot grounding & natural hand placement!
  const anatomy::SkeletonRig eq_rig = make_anthropometric_skeleton_rig(stature, ctrl_in.sex);
  sol.equilibrium = solve_and_prove_posture_equilibrium(
      eq_rig, sol.rig_pose.joint_euler_deg, sol.rig_pose.root_rot_deg, eq_spec);

  // Synchronize proven physical metrics directly back into telemetry (zero hardcoded balance guesses!).
  sol.metrics.com_support_margin_m = sol.equilibrium.stability_margin_cm * 0.01f;
  if (ctrl_in.kind != UrinaryPostureKind::DiagnosticWideSquat &&
      ctrl_in.kind != UrinaryPostureKind::SeatedToiletContact) {
    sol.metrics.hip_flexion_deg = 0.0f - sol.rig_pose.joint_euler_deg[14][0];
    sol.metrics.knee_flexion_deg = sol.rig_pose.joint_euler_deg[16][0];
    sol.metrics.ankle_dorsiflexion_deg = std::max(0.0f, 0.0f - sol.rig_pose.joint_euler_deg[18][0]);
    if (ctrl_in.kind != UrinaryPostureKind::StandingForwardAimed) {
      sol.metrics.trunk_forward_lean_deg =
          sol.rig_pose.root_rot_deg[0] + sol.rig_pose.joint_euler_deg[1][0] + sol.rig_pose.joint_euler_deg[2][0];
    }
  }
  if (ctrl_in.kind == UrinaryPostureKind::StandingForwardAimed && sol.finger_traction.active) {
    sol.finger_traction.left_finger_contact_m = sol.equilibrium.hands.left_hand_m;
    sol.finger_traction.right_finger_contact_m = sol.equilibrium.hands.right_hand_m;
    if (ctrl_in.finger_tip_to_labia_mm < 0.0f) {
      sol.finger_traction.tip_to_labia_distance_mm =
          0.5f * (sol.equilibrium.hands.left_target_error_mm + sol.equilibrium.hands.right_target_error_mm);
    }
  }

  sol.ballistic = evaluate_ballistic_target_telemetry(
      t, uses_toilet, m_pos, m_dir, v_nom * speed_ret, disp_deg, coanda_c, speed_ret, labial_defl);
  return sol;
}

/// Couples proven posture equilibrium & bilateral labial finger traction into urethral opening & Coanda.
inline void apply_posture_equilibrium_to_urodynamics(
    const UrinaryPostureSolution& sol,
    bool auto_coanda,
    float& io_p_muo_base_cmh2o,
    float& io_coanda_coupling_01) noexcept {
  using namespace posture_detail;
  const float eq_strain = sol.equilibrium.equilibrium_proven
                              ? 0.0f
                              : clampf(0.45f * std::max(0.0f, sol.equilibrium.torques.max_effort_01 - 0.70f), 0.0f, 0.65f);
  io_p_muo_base_cmh2o = std::max(2.0f, io_p_muo_base_cmh2o + sol.p_muo_posture_delta_cmh2o + eq_strain);
  if (!auto_coanda) return;
  io_coanda_coupling_01 = sol.ballistic.coanda_coupling_01;
  if (sol.finger_traction.active) {
    const float ap_clear = clamp01((sol.finger_traction.labial_opening_aperture_mm - 5.2f) / 11.5f);
    const float align_q = clampf(sol.finger_traction.traction_alignment_quality_01, 0.10f, 1.0f);
    io_coanda_coupling_01 = clampf(io_coanda_coupling_01 * (1.0f - 0.35f * ap_clear * align_q), 0.05f, 0.95f);
  }
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// FULL-edition perineal landmark & FSI labial-retraction steering bridge.
[[nodiscard]] inline PerinealPostureFsiBridgeState evaluate_perineal_posture_fsi_bridge(
    const UrinaryPostureControl& ctrl, const bs::anatomy::PerinealFluidLandmarks& landmarks,
    float live_labial_aperture_mm = 7.5f, float nominal_exit_speed_m_s = 1.82f) noexcept {
  using namespace posture_detail;
  PerinealPostureFsiBridgeState out{};
  out.edition_enabled = true;
  if (!landmarks.valid) return out;
  const UrinaryPostureSolution base = evaluate_urinary_posture_biomechanics(ctrl, nominal_exit_speed_m_s);
  const float tension = base.finger_traction.active ? base.finger_traction.traction_magnitude_01 : clamp01(ctrl.labial_tension_alignment_01);
  const float skill = clamp01(ctrl.manual_skill_01);
  const float rest_ap = clampf(live_labial_aperture_mm, 2.5f, 22.0f);
  const float tens_ap = clampf(std::max(rest_ap + 9.5f * tension * (0.70f + 0.30f * skill), base.finger_traction.labial_opening_aperture_mm), rest_ap, 26.0f);
  const float occ_rest = clamp01(1.0f - rest_ap / (1.85f * 4.2f));
  const float occ_live = clamp01(1.0f - tens_ap / (1.85f * 4.2f));
  const std::array<float, 3> lm_dir = norm3(landmarks.skene_urethral_normal, base.ballistic.meatus_direction);
  const float w = (ctrl.kind == UrinaryPostureKind::StandingForwardAimed) ? clamp01(0.25f + 0.75f * std::max(tension, skill)) : 0.65f;
  out.applied = true;
  out.rest_labial_aperture_mm = rest_ap;
  out.tensioned_labial_aperture_mm = tens_ap;
  out.fsi_grazing_occlusion_01 = occ_live;
  out.fsi_coanda_reduction_01 = clamp01((occ_rest - occ_live) + 0.55f * tension);
  out.fsi_dispersion_deg = clampf(base.ballistic.jet_dispersion_half_angle_deg + 4.5f * occ_live, 1.5f, 24.0f);
  out.aligned_meatus_pos_m = landmarks.skene_urethral_pos;
  out.steered_meatus_dir = norm3({mix_f(lm_dir[0], base.ballistic.meatus_direction[0], w),
                                  mix_f(lm_dir[1], base.ballistic.meatus_direction[1], w),
                                  mix_f(lm_dir[2], base.ballistic.meatus_direction[2], w)},
                                 base.ballistic.meatus_direction);
  return out;
}
#else
/// Clean zero-geometry CENSORED stub (BS_EDITION_FULL == 0).
[[nodiscard]] inline PerinealPostureFsiBridgeState evaluate_perineal_posture_fsi_bridge(
    const UrinaryPostureControl&, float = 0.0f, float = 1.82f) noexcept {
  return PerinealPostureFsiBridgeState{};
}
#endif

}  // namespace bs::physics
