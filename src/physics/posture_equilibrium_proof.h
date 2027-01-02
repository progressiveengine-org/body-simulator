// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Whole-Body 18-Segment Anthropometric Center-of-Mass (CoM), Exact 2D Convex-Hull
 * Support-Polygon Static Equilibrium Proof, Joint Torque Feasibility Audit,
 * and Natural Biomechanical Hand/Arm Placement Solver (`bs::physics`, C++23, header-only).
 *
 * Strictly English ASCII, SI metric units (m, kg, N, N*m, cm, mm, deg).
 * Compiles identically with zero warnings under both BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
 *
 * References:
 *   - De Leva P. (1996) Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters,
 *     J. Biomech. 29(9):1223-1230 (female & male segment mass fractions, exact sum = 1.0000).
 *   - Winter D.A. (2009) Biomechanics and Motor Control of Human Movement, 4th ed.
 *   - Dempster W.T. (1955) Space requirements of the seated operator, WADC-TR-55-159.
 *   - White A.A. & Panjabi M.M. (1990) Clinical Biomechanics of the Spine (24 mobile vertebrae).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"

namespace bs::physics {

inline constexpr size_t kEquilibriumSegmentCount = 18u;
inline constexpr size_t kMaxSupportPolygonVerts = 32u;

/// Single anthropometric body segment mass and world-space Center-of-Mass state.
struct SegmentMassState {
  const char* name = "";
  float mass_fraction = 0.0f;
  float mass_kg = 0.0f;
  std::array<float, 3> com_world_m{0.0f, 0.0f, 0.0f};
};

/// Exact 2D horizontal (X, Z) CCW convex-hull support polygon from grounded contacts.
struct SupportPolygon2D {
  size_t vertex_count = 0u;
  std::array<std::array<float, 2>, kMaxSupportPolygonVerts> vertices_xz_m{};
  std::array<float, 2> centroid_xz_m{0.0f, 0.0f};
  float area_cm2 = 0.0f;
  float min_x_m = 0.0f;
  float max_x_m = 0.0f;
  float min_z_m = 0.0f;
  float max_z_m = 0.0f;
  bool includes_ischial_seat = false;
};

/// Quasi-static lower-limb and lumbar joint torque feasibility audit (per limb for bilateral joints).
struct JointTorqueFeasibility {
  float ankle_torque_nm = 0.0f;
  float ankle_capacity_nm = 95.0f;
  float knee_torque_nm = 0.0f;
  float knee_capacity_nm = 155.0f;
  float hip_torque_nm = 0.0f;
  float hip_capacity_nm = 145.0f;
  float lumbar_torque_nm = 0.0f;
  float lumbar_capacity_nm = 185.0f;
  float ankle_effort_01 = 0.0f;
  float knee_effort_01 = 0.0f;
  float hip_effort_01 = 0.0f;
  float lumbar_effort_01 = 0.0f;
  float max_effort_01 = 0.0f;
  bool torques_feasible = true;
};

/// Natural biomechanical hand/arm placement strategy (eliminates floating mid-air arms).
enum class HandPlacementKind : uint8_t {
  None = 0u,
  SeatedMidThighRest = 1u,
  HoverDistalThighBrace = 2u,
  SquatKneeShinRest = 3u,
  RimSquatKneeBrace = 4u,
  WideSquatThighKneeRest = 5u,
  StandingRelaxedHips = 6u,
  StandingBilateralLabialTraction = 7u,
};

/// Audit report verifying that both hands rest naturally on thighs/knees/shins or engage target.
struct HandPlacementAudit {
  HandPlacementKind kind = HandPlacementKind::None;
  std::array<float, 3> left_target_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> right_target_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> left_hand_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> right_hand_m{0.0f, 0.0f, 0.0f};
  float left_target_error_mm = 0.0f;
  float right_target_error_mm = 0.0f;
  float min_arm_leg_clearance_mm = 50.0f;
  bool hands_naturally_placed = true;
};

/// Complete physical static equilibrium proof returned for every evaluated posture.
struct PostureEquilibriumProof {
  bool equilibrium_proven = false;
  bool com_inside_support = false;
  bool torques_feasible = false;
  bool feet_flush_grounded = false;
  bool all_feet_in_support = false;

  float total_mass_kg = 62.0f;
  float mass_fraction_sum = 1.0f;
  std::array<SegmentMassState, kEquilibriumSegmentCount> segments{};
  std::array<float, 3> com_world_m{0.0f, 0.0f, 0.0f};

  SupportPolygon2D support_polygon{};
  float stability_margin_cm = 0.0f;   // Exact signed distance to 2D convex support hull (>0 inside)
  float posterior_margin_cm = 0.0f;   // CoM_z - support min_z (cm)
  float anterior_margin_cm = 0.0f;    // support max_z - CoM_z (cm)
  float lateral_margin_cm = 0.0f;     // min(CoM_x - min_x, max_x - CoM_x) (cm)

  JointTorqueFeasibility torques{};

  float left_foot_clearance_mm = 0.0f;
  float right_foot_clearance_mm = 0.0f;
  float max_foot_clearance_mm = 0.0f;
  float left_heel_error_mm = 0.0f;
  float right_heel_error_mm = 0.0f;
  float left_toe_error_mm = 0.0f;
  float right_toe_error_mm = 0.0f;
  float max_sole_pitch_deg = 0.0f;
  float max_sole_roll_deg = 0.0f;

  float pelvis_y_world_m = 0.90f;
  float rim_clearance_mm = 0.0f;
  std::array<float, 3> root_shift_m{0.0f, 0.0f, 0.0f};
  HandPlacementAudit hands{};
  uint32_t solver_iterations = 0u;
};

/// Plantar sole contact landmarks in rest skeleton frame (meters).
struct EquilibriumFootLandmarks {
  std::array<float, 3> calcaneus{0.0f, 0.0f, 0.0f};
  std::array<float, 3> mth1{0.0f, 0.0f, 0.0f};
  std::array<float, 3> mth5{0.0f, 0.0f, 0.0f};
  std::array<float, 3> heel_back{0.0f, 0.0f, 0.0f};
  std::array<float, 3> toe_tip{0.0f, 0.0f, 0.0f};
  std::array<float, 3> sole_up{0.0f, 1.0f, 0.0f};
  std::array<float, 3> sole_fwd{0.0f, 0.0f, 1.0f};
};

/// Specification driving equilibrium proof and closed-loop auto-balancing for a posture.
struct EquilibriumPostureSpec {
  bs::BiologicalSex sex = bs::BiologicalSex::Female;
  float age_years = 28.0f;
  float body_mass_kg = 62.0f;
  float stature_m = 1.68f;
  float foot_support_y_m = 0.004f;
  bool seated_on_rim = false;
  bool perched_on_rim = false;
  float seat_load_fraction_01 = 0.0f;
  float seat_height_m = 0.420f;
  std::array<float, 2> bowl_center_xz_m{0.0f, 0.0f};
  float seat_outer_rx_m = 0.185f;
  float seat_outer_rz_m = 0.233f;
  float seat_inner_rx_m = 0.122f;
  float seat_inner_rz_m = 0.168f;

  HandPlacementKind hand_mode = HandPlacementKind::None;
  float labial_traction_01 = 0.0f;

  bool lock_leg_angles = false;
  bool lock_trunk_angles = false;
  bool use_fixed_foot_yaw = false;
  float fixed_foot_yaw_left_deg = 0.0f;
  float fixed_foot_yaw_right_deg = 0.0f;

  float target_ap_frac_01 = 0.48f;
  float min_trunk_pitch_deg = -6.0f;
  float max_trunk_pitch_deg = 52.0f;
  float min_hip_flex_deg = 0.0f;
  float max_hip_flex_deg = 132.0f;
  float min_knee_flex_deg = 0.0f;
  float max_knee_flex_deg = 142.0f;
  float min_ankle_dorsi_deg = -10.0f;
  float max_ankle_dorsi_deg = 36.0f;
};

namespace eq_detail {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDeg2Rad = kPi / 180.0f;
inline constexpr float kRad2Deg = 180.0f / kPi;
inline constexpr float kGravity = 9.81f;
using Mat4 = std::array<float, 16>;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 add3(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub3(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 mul3(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-7f && std::isfinite(l)) ? mul3(a, 1.0f / l) : fb;
}
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline float clampf(float v, float lo, float hi) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline Mat4 mat4_id() noexcept { return {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}; }

inline Mat4 mat4_mul(const Mat4& a, const Mat4& b) noexcept {
  Mat4 o{};
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) {
        s += a[static_cast<size_t>(k * 4 + r)] * b[static_cast<size_t>(c * 4 + k)];
      }
      o[static_cast<size_t>(c * 4 + r)] = s;
    }
  }
  return o;
}

inline Mat4 mat4_trans(float x, float y, float z) noexcept {
  Mat4 o = mat4_id();
  o[12] = x; o[13] = y; o[14] = z;
  return o;
}

inline Mat4 mat4_euler_xyz(float rx_deg, float ry_deg, float rz_deg) noexcept {
  const float x = rx_deg * kDeg2Rad, y = ry_deg * kDeg2Rad, z = rz_deg * kDeg2Rad;
  const float cx = std::cos(x), sx = std::sin(x);
  const float cy = std::cos(y), sy = std::sin(y);
  const float cz = std::cos(z), sz = std::sin(z);
  Mat4 mx = mat4_id(); mx[5] = cx; mx[6] = sx; mx[9] = 0.0f - sx; mx[10] = cx;
  Mat4 my = mat4_id(); my[0] = cy; my[2] = 0.0f - sy; my[8] = sy; my[10] = cy;
  Mat4 mz = mat4_id(); mz[0] = cz; mz[1] = sz; mz[4] = 0.0f - sz; mz[5] = cz;
  return mat4_mul(mz, mat4_mul(my, mx));
}

inline V3 xform_pt(const Mat4& m, const V3& p) noexcept {
  return {m[0]*p.x + m[4]*p.y + m[8]*p.z + m[12],
          m[1]*p.x + m[5]*p.y + m[9]*p.z + m[13],
          m[2]*p.x + m[6]*p.y + m[10]*p.z + m[14]};
}
inline V3 xform_dir(const Mat4& m, const V3& d) noexcept {
  return {m[0]*d.x + m[4]*d.y + m[8]*d.z,
          m[1]*d.x + m[5]*d.y + m[9]*d.z,
          m[2]*d.x + m[6]*d.y + m[10]*d.z};
}
inline V3 inv_rot_dir(const Mat4& m, const V3& d) noexcept {
  return {m[0]*d.x + m[1]*d.y + m[2]*d.z,
          m[4]*d.x + m[5]*d.y + m[6]*d.z,
          m[8]*d.x + m[9]*d.y + m[10]*d.z};
}
inline V3 rotate_y(const V3& v, float deg) noexcept {
  const float r = deg * kDeg2Rad, c = std::cos(r), s = std::sin(r);
  return {v.x * c + v.z * s, v.y, (0.0f - v.x) * s + v.z * c};
}

inline std::array<float, 3> rot_mat_to_euler_xyz_deg(const Mat4& r) noexcept {
  const float ry = std::asin(clampf(0.0f - r[2], -1.0f, 1.0f));
  const float cy = std::cos(ry);
  const float rx = (std::fabs(cy) > 1e-4f) ? std::atan2(r[6], r[10]) : std::atan2(0.0f - r[9], r[5]);
  const float rz = (std::fabs(cy) > 1e-4f) ? std::atan2(r[1], r[0]) : 0.0f;
  return {rx * kRad2Deg, ry * kRad2Deg, rz * kRad2Deg};
}

inline std::array<float, 3> local_euler_from_parent_and_world(
    const Mat4& pm, const V3& c0, const V3& c1, const V3& c2) noexcept {
  const V3 l0 = inv_rot_dir(pm, c0), l1 = inv_rot_dir(pm, c1), l2 = inv_rot_dir(pm, c2);
  return rot_mat_to_euler_xyz_deg({l0.x, l0.y, l0.z, 0.0f, l1.x, l1.y, l1.z, 0.0f,
                                   l2.x, l2.y, l2.z, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f});
}

inline Mat4 mat4_from_cols(const V3& c0, const V3& c1, const V3& c2) noexcept {
  return {c0.x, c0.y, c0.z, 0.0f, c1.x, c1.y, c1.z, 0.0f, c2.x, c2.y, c2.z, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
}

inline Mat4 mat3_mul_rt(const Mat4& a, const Mat4& b) noexcept {
  Mat4 o = mat4_id();
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) {
      float s = 0.0f;
      for (int k = 0; k < 3; ++k) {
        s += a[static_cast<size_t>(k * 4 + r)] * b[static_cast<size_t>(k * 4 + c)];
      }
      o[static_cast<size_t>(c * 4 + r)] = s;
    }
  }
  return o;
}

inline float seg_seg_dist(const V3& p0, const V3& p1, const V3& q0, const V3& q1) noexcept {
  const V3 d1 = sub3(p1, p0), d2 = sub3(q1, q0), r = sub3(p0, q0);
  const float a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r);
  float s = 0.0f, t = 0.0f;
  if (a <= 1e-10f && e <= 1e-10f) return len3(sub3(p0, q0));
  if (a <= 1e-10f) {
    t = clamp01(f / e);
  } else {
    const float c = dot3(d1, r);
    if (e <= 1e-10f) {
      s = clamp01((0.0f - c) / a);
    } else {
      const float b = dot3(d1, d2), den = a * e - b * b;
      s = (den > 1e-10f) ? clamp01((b * f - c * e) / den) : 0.0f;
      t = (b * s + f) / e;
      if (t < 0.0f) { t = 0.0f; s = clamp01((0.0f - c) / a); }
      else if (t > 1.0f) { t = 1.0f; s = clamp01((b - c) / a); }
    }
  }
  return len3(sub3(add3(p0, mul3(d1, s)), add3(q0, mul3(d2, t))));
}

// White & Panjabi (1990) 24-vertebra segmental weights (exact parity with spine_and_contact_solver.cpp).
inline constexpr std::array<float, 24> kWFlex = {
    0.135f, 0.115f, 0.095f, 0.085f, 0.075f,
    0.068f, 0.060f, 0.050f, 0.042f, 0.038f, 0.036f, 0.035f, 0.034f, 0.033f, 0.033f, 0.033f, 0.033f,
    0.110f, 0.140f, 0.170f, 0.160f, 0.140f, 0.130f, 0.150f,
};
inline constexpr std::array<float, 24> kWTwist = {
    0.020f, 0.025f, 0.030f, 0.035f, 0.040f,
    0.045f, 0.055f, 0.072f, 0.085f, 0.090f, 0.092f, 0.090f, 0.085f, 0.075f, 0.065f, 0.055f, 0.041f,
    0.050f, 0.070f, 0.090f, 0.100f, 0.100f, 0.110f, 0.480f,
};
inline constexpr std::array<float, 24> kWBend = {
    0.055f, 0.075f, 0.085f, 0.085f, 0.080f,
    0.065f, 0.062f, 0.056f, 0.052f, 0.050f, 0.050f, 0.050f, 0.050f, 0.048f, 0.047f, 0.045f, 0.045f,
    0.120f, 0.150f, 0.180f, 0.180f, 0.160f, 0.120f, 0.090f,
};

struct SpineLite24 {
  std::array<std::array<float, 3>, 24> rest_pivots{};
  std::array<Mat4, 24> world_mats{};
};

inline void compute_fk_20_and_spine24(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    const std::array<float, 3>& root_rot_deg,
    const std::array<float, 3>& root_trans_m,
    float age_years,
    std::array<Mat4, anatomy::kRigJointCount>& out_mats,
    SpineLite24& out_sp) noexcept {
  const auto& p0 = rig.joints[0].pivot;
  const auto& pL = rig.joints[1].pivot;
  const auto& pT = rig.joints[2].pivot;
  const auto& pC = rig.joints[3].pivot;
  const auto& pH = rig.joints[4].pivot;

  const Mat4 m_root = mat4_mul(
      mat4_trans(p0[0] + root_trans_m[0], p0[1] + root_trans_m[1], p0[2] + root_trans_m[2]),
      mat4_mul(mat4_euler_xyz(root_rot_deg[0] + e[0][0], root_rot_deg[1] + e[0][1], root_rot_deg[2] + e[0][2]),
               mat4_trans(0.0f - p0[0], 0.0f - p0[1], 0.0f - p0[2])));

  const float tot_flex = e[1][0] + e[2][0], tot_twist = e[1][1] + e[2][1], tot_bend = e[1][2] + e[2][2];
  const float n_flex = e[3][0] + e[4][0], n_twist = e[3][1] + e[4][1], n_bend = e[3][2] + e[4][2];
  const float age_rom = 1.0f - 0.14f * clamp01((clampf(age_years, 18.0f, 95.0f) - 50.0f) / 45.0f);
  auto lerp3 = [](const std::array<float, 3>& a, const std::array<float, 3>& b, float t) -> std::array<float, 3> {
    return {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
  };

  Mat4 parent_m = m_root;
  for (size_t k = 0u; k < 24u; ++k) {
    if (k < 5u) out_sp.rest_pivots[k] = lerp3(pL, pT, static_cast<float>(k) / 5.0f);
    else if (k < 17u) out_sp.rest_pivots[k] = lerp3(pT, pC, static_cast<float>(k - 5u) / 12.0f);
    else out_sp.rest_pivots[k] = lerp3(pC, pH, static_cast<float>(k - 17u) / 7.0f);

    const bool is_cerv = (k >= 17u);
    const bool s_curve = (!is_cerv && e[1][0] * e[2][0] < 0.0f);
    const bool c_curve = (is_cerv && e[3][0] * e[4][0] < 0.0f);
    const float w_fx = s_curve ? ((k < 5u) ? (e[1][0] * (kWFlex[k] / 0.505f))
                                           : (e[2][0] * (0.010f + 0.013333f * static_cast<float>(k - 5u))))
                               : (c_curve ? ((k < 23u) ? (e[3][0] * (kWFlex[k] / 0.850f)) : e[4][0])
                                          : ((is_cerv ? n_flex : tot_flex) * kWFlex[k]));
    const float rx = w_fx * age_rom;
    float ry = (is_cerv ? n_twist : tot_twist) * kWTwist[k] * age_rom;
    const float rz = (is_cerv ? n_bend : tot_bend) * kWBend[k] * age_rom;
    if (is_cerv) ry += rz * 0.12f;
    else if (k >= 5u) ry -= rz * 0.08f;

    const auto& pk = out_sp.rest_pivots[k];
    const Mat4 loc = mat4_mul(mat4_trans(pk[0], pk[1], pk[2]),
                              mat4_mul(mat4_euler_xyz(rx, ry, rz), mat4_trans(0.0f - pk[0], 0.0f - pk[1], 0.0f - pk[2])));
    out_sp.world_mats[k] = mat4_mul(parent_m, loc);
    parent_m = out_sp.world_mats[k];
  }

  out_mats[0] = m_root;
  out_mats[1] = out_sp.world_mats[2];
  out_mats[2] = out_sp.world_mats[11];
  out_mats[3] = out_sp.world_mats[20];
  out_mats[4] = out_sp.world_mats[23];

  std::array<std::array<float, 3>, anatomy::kRigJointCount> e_eff = e;
  for (int side = 0; side < 2; ++side) {
    const size_t j_sh = (side == 0) ? 6u : 7u, j_ua = (side == 0) ? 8u : 9u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const float flex_elev = std::max(0.0f, 0.0f - e_eff[j_ua][0]);
    const float abd_elev = std::max(0.0f, sgn * e_eff[j_ua][2]);
    const float elev = std::max(flex_elev, abd_elev);
    if (elev > 85.0f && std::fabs(e_eff[j_sh][2]) < 26.0f && std::fabs(e_eff[j_sh][0]) < 16.0f) {
      const float excess = elev - 60.0f;
      const float share_z = clampf(excess * 0.30f, 0.0f, 34.0f);
      const float share_x = (flex_elev > abd_elev) ? clampf(excess * 0.28f, 0.0f, 32.0f) : 0.0f;
      e_eff[j_sh][0] -= share_x;
      e_eff[j_sh][2] += sgn * share_z;
      e_eff[j_ua][0] += share_x;
      if (abd_elev >= flex_elev) e_eff[j_ua][2] -= sgn * share_z;
      if (std::fabs(e_eff[j_ua][1]) < 12.0f) e_eff[j_ua][1] += sgn * clampf(excess * 0.18f, 0.0f, 18.0f);
    }
  }

  for (size_t i = 5u; i < anatomy::kRigJointCount; ++i) {
    const auto& j = rig.joints[i];
    const auto& p = j.pivot;
    const Mat4 loc = mat4_mul(mat4_trans(p[0], p[1], p[2]),
                              mat4_mul(mat4_euler_xyz(e_eff[i][0], e_eff[i][1], e_eff[i][2]),
                                       mat4_trans(0.0f - p[0], 0.0f - p[1], 0.0f - p[2])));
    const Mat4& pm = (i == 6u || i == 7u)
                         ? out_sp.world_mats[15]
                         : ((j.parent >= 0) ? out_mats[static_cast<size_t>(j.parent)] : mat4_id());
    out_mats[i] = mat4_mul(pm, loc);
  }
}

inline float cross2d(const std::array<float, 2>& o, const std::array<float, 2>& a, const std::array<float, 2>& b) noexcept {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

inline float pt_seg_dist2d(const std::array<float, 2>& p, const std::array<float, 2>& a, const std::array<float, 2>& b) noexcept {
  const float abx = b[0] - a[0], abz = b[1] - a[1];
  const float apx = p[0] - a[0], apz = p[1] - a[1];
  const float l2 = abx * abx + abz * abz;
  const float t = (l2 > 1e-12f) ? clamp01((apx * abx + apz * abz) / l2) : 0.0f;
  return std::hypot(p[0] - (a[0] + abx * t), p[1] - (a[1] + abz * t));
}

}  // namespace eq_detail

/// Builds a stature- and sex-calibrated 20-joint anthropometric `SkeletonRig` matching CT proportions & ROM.
[[nodiscard]] inline anatomy::SkeletonRig make_anthropometric_skeleton_rig(
    float stature_m = 1.68f, bs::BiologicalSex sex = bs::BiologicalSex::Female) noexcept {
  using namespace eq_detail;
  anatomy::SkeletonRig rig{};
  const float s = clampf(stature_m, 1.45f, 2.05f) / 1.68f;
  const bool fem = (sex == bs::BiologicalSex::Female);
  const float hip_w = (fem ? 0.092f : 0.086f) * s;
  const float sh_w = (fem ? 0.175f : 0.196f) * s;

  static constexpr int kParents[anatomy::kRigJointCount] = {
      -1, 0, 1, 2, 3, 4, 2, 2, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17};
  static constexpr std::array<float, 3> kRomMin[anatomy::kRigJointCount] = {
      {-180.f, -180.f, -180.f}, {-25.f, -20.f, -25.f}, {-20.f, -35.f, -25.f}, {-40.f, -45.f, -35.f},
      {-25.f, -40.f, -18.f},    {  0.f,  -8.f,  -5.f}, {-15.f, -20.f, -12.f}, {-15.f, -20.f, -28.f},
      {-165.f, -70.f, -10.f},   {-165.f, -85.f, -165.f}, {-145.f, -85.f, -8.f}, {-145.f, -85.f, -8.f},
      {-75.f, -20.f, -30.f},    {-75.f, -20.f, -25.f}, {-130.f, -45.f, -18.f}, {-130.f, -45.f, -60.f},
      {  0.f, -15.f,  -4.f},    {  0.f, -15.f,  -4.f}, {-45.f, -20.f, -25.f},  {-45.f, -20.f, -25.f}};
  static constexpr std::array<float, 3> kRomMax[anatomy::kRigJointCount] = {
      {180.f, 180.f, 180.f}, {50.f, 20.f, 25.f},   {35.f, 35.f, 25.f},   {45.f, 45.f, 35.f},
      {25.f, 40.f, 18.f},    {38.f,  8.f,  5.f},   {15.f, 20.f, 28.f},   {15.f, 20.f, 12.f},
      {50.f, 85.f, 165.f},   {50.f, 70.f, 10.f},   { 0.f, 85.f,  8.f},   { 0.f, 85.f,  8.f},
      {70.f, 20.f, 25.f},    {70.f, 20.f, 30.f},   {25.f, 45.f, 60.f},   {25.f, 45.f, 18.f},
      {145.f, 15.f, 4.f},    {145.f, 15.f, 4.f},   {50.f, 20.f, 25.f},   {50.f, 20.f, 25.f}};
  for (size_t i = 0u; i < anatomy::kRigJointCount; ++i) {
    rig.joints[i].id = static_cast<anatomy::RigJointId>(i);
    rig.joints[i].parent = kParents[i];
    rig.joints[i].rom_min_deg = kRomMin[i];
    rig.joints[i].rom_max_deg = kRomMax[i];
  }
  rig.joints[0].pivot  = {0.0f, 0.900f * s, 0.0f};
  rig.joints[1].pivot  = {0.0f, 0.980f * s, -0.020f * s};
  rig.joints[2].pivot  = {0.0f, 1.150f * s, -0.030f * s};
  rig.joints[3].pivot  = {0.0f, 1.420f * s, -0.020f * s};
  rig.joints[4].pivot  = {0.0f, 1.540f * s, 0.0f};
  rig.joints[5].pivot  = {0.0f, 1.550f * s, 0.020f * s};
  rig.joints[6].pivot  = {0.060f * s, 1.380f * s, -0.010f * s};
  rig.joints[7].pivot  = {-0.060f * s, 1.380f * s, -0.010f * s};
  rig.joints[8].pivot  = {sh_w, 1.370f * s, -0.020f * s};
  rig.joints[9].pivot  = {0.0f - sh_w, 1.370f * s, -0.020f * s};
  rig.joints[10].pivot = {sh_w + 0.020f * s, 1.080f * s, -0.030f * s};
  rig.joints[11].pivot = {0.0f - sh_w - 0.020f * s, 1.080f * s, -0.030f * s};
  rig.joints[12].pivot = {sh_w + 0.030f * s, 0.840f * s, 0.0f};
  rig.joints[13].pivot = {0.0f - sh_w - 0.030f * s, 0.840f * s, 0.0f};
  rig.joints[14].pivot = {hip_w, 0.870f * s, 0.0f};
  rig.joints[15].pivot = {0.0f - hip_w, 0.870f * s, 0.0f};
  rig.joints[16].pivot = {hip_w, 0.460f * s, 0.0f};
  rig.joints[17].pivot = {0.0f - hip_w, 0.460f * s, 0.0f};
  rig.joints[18].pivot = {hip_w, 0.075f * s, -0.020f * s};
  rig.joints[19].pivot = {0.0f - hip_w, 0.075f * s, -0.020f * s};
  return rig;
}

/// Generates anatomical plantar landmarks directly from a rig's ankle mortise pivot.
[[nodiscard]] inline EquilibriumFootLandmarks make_default_foot_landmarks(
    const anatomy::SkeletonRig& rig, bool is_left) noexcept {
  using namespace eq_detail;
  const size_t jf = is_left ? 18u : 19u;
  const float sgn = is_left ? 1.0f : -1.0f;
  const V3 pa = to_v3(rig.joints[jf].pivot);
  const float hs = clampf((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.345f, 0.75f, 1.30f);
  const float sy = std::max(0.0f, pa.y - 0.074f * hs);
  EquilibriumFootLandmarks lm{};
  lm.calcaneus = {pa.x, sy, pa.z - 0.036f * hs};
  lm.mth1 = {pa.x - sgn * 0.022f * hs, sy, pa.z + 0.120f * hs};
  lm.mth5 = {pa.x + sgn * 0.044f * hs, sy, pa.z + 0.102f * hs};
  lm.heel_back = {pa.x, sy, pa.z - 0.056f * hs};
  lm.toe_tip = {pa.x - sgn * 0.008f * hs, sy, pa.z + 0.172f * hs};
  lm.sole_up = {0.0f, 1.0f, 0.0f};
  lm.sole_fwd = {0.0f, 0.0f, 1.0f};
  return lm;
}

/// Computes exact 2D CCW convex hull (Andrew's monotone chain) and geometric area/bounds.
[[nodiscard]] inline SupportPolygon2D build_convex_support_polygon_2d(
    const std::array<std::array<float, 2>, kMaxSupportPolygonVerts>& raw_pts,
    size_t raw_count,
    bool includes_ischial_seat = false) noexcept {
  using namespace eq_detail;
  SupportPolygon2D poly{};
  poly.includes_ischial_seat = includes_ischial_seat;
  const size_t n_in = std::min(raw_count, kMaxSupportPolygonVerts);
  if (n_in == 0u) return poly;

  std::array<std::array<float, 2>, kMaxSupportPolygonVerts> pts{};
  size_t n = 0u;
  for (size_t i = 0u; i < n_in; ++i) {
    if (std::isfinite(raw_pts[i][0]) && std::isfinite(raw_pts[i][1])) {
      pts[n++] = raw_pts[i];
    }
  }
  if (n == 0u) return poly;
  std::sort(pts.begin(), pts.begin() + static_cast<std::ptrdiff_t>(n),
            [](const auto& a, const auto& b) {
              return (a[0] < b[0] - 1e-6f) || (std::fabs(a[0] - b[0]) <= 1e-6f && a[1] < b[1]);
            });
  // Deduplicate coincident contact vertices (< 1 mm).
  size_t m = 0u;
  for (size_t i = 0u; i < n; ++i) {
    if (m == 0u || std::hypot(pts[i][0] - pts[m - 1u][0], pts[i][1] - pts[m - 1u][1]) > 1e-4f) {
      pts[m++] = pts[i];
    }
  }
  if (m <= 2u) {
    for (size_t i = 0u; i < m; ++i) poly.vertices_xz_m[i] = pts[i];
    poly.vertex_count = m;
    poly.min_x_m = pts[0][0]; poly.max_x_m = pts[m - 1u][0];
    poly.min_z_m = std::min(pts[0][1], pts[m - 1u][1]);
    poly.max_z_m = std::max(pts[0][1], pts[m - 1u][1]);
    poly.centroid_xz_m = {0.5f * (poly.min_x_m + poly.max_x_m), 0.5f * (poly.min_z_m + poly.max_z_m)};
    return poly;
  }

  std::array<std::array<float, 2>, kMaxSupportPolygonVerts * 2u> h{};
  size_t k = 0u;
  for (size_t i = 0u; i < m; ++i) {
    while (k >= 2u && cross2d(h[k - 2u], h[k - 1u], pts[i]) <= 1e-8f) --k;
    h[k++] = pts[i];
  }
  const size_t t = k + 1u;
  for (size_t i = m - 1u; i > 0u; --i) {
    const auto& p = pts[i - 1u];
    while (k >= t && cross2d(h[k - 2u], h[k - 1u], p) <= 1e-8f) --k;
    h[k++] = p;
  }
  const size_t nv = std::min(k > 1u ? (k - 1u) : k, kMaxSupportPolygonVerts);
  poly.vertex_count = nv;
  poly.min_x_m = 1e9f; poly.max_x_m = -1e9f;
  poly.min_z_m = 1e9f; poly.max_z_m = -1e9f;
  float area2 = 0.0f, cx_acc = 0.0f, cz_acc = 0.0f;
  for (size_t i = 0u; i < nv; ++i) {
    poly.vertices_xz_m[i] = h[i];
    poly.min_x_m = std::min(poly.min_x_m, h[i][0]);
    poly.max_x_m = std::max(poly.max_x_m, h[i][0]);
    poly.min_z_m = std::min(poly.min_z_m, h[i][1]);
    poly.max_z_m = std::max(poly.max_z_m, h[i][1]);
    const auto& q = h[(i + 1u) % nv];
    const float cr = h[i][0] * q[1] - q[0] * h[i][1];
    area2 += cr;
    cx_acc += (h[i][0] + q[0]) * cr;
    cz_acc += (h[i][1] + q[1]) * cr;
  }
  poly.area_cm2 = 0.5f * std::fabs(area2) * 1.0e4f;
  if (std::fabs(area2) > 1e-7f) {
    poly.centroid_xz_m = {cx_acc / (3.0f * area2), cz_acc / (3.0f * area2)};
  } else {
    poly.centroid_xz_m = {0.5f * (poly.min_x_m + poly.max_x_m), 0.5f * (poly.min_z_m + poly.max_z_m)};
  }
  return poly;
}

/// Exact signed Euclidean distance (m) from `(x, z)` to a CCW 2D convex polygon (>0 strictly inside).
[[nodiscard]] inline float signed_distance_to_support_polygon_m(
    const SupportPolygon2D& poly, const std::array<float, 2>& pt_xz) noexcept {
  using namespace eq_detail;
  if (poly.vertex_count < 3u) return -1.0f;
  bool inside = true;
  float min_inside_d = 1e9f;
  float min_outside_d = 1e9f;
  for (size_t i = 0u; i < poly.vertex_count; ++i) {
    const auto& a = poly.vertices_xz_m[i];
    const auto& b = poly.vertices_xz_m[(i + 1u) % poly.vertex_count];
    const float ex = b[0] - a[0], ez = b[1] - a[1];
    const float elen = std::hypot(ex, ez);
    if (elen <= 1e-7f) continue;
    // Left-hand inward signed distance for CCW edge a -> b.
    const float sd = ((pt_xz[0] - a[0]) * (0.0f - ez) + (pt_xz[1] - a[1]) * ex) / elen;
    if (sd < 0.0f) inside = false;
    min_inside_d = std::min(min_inside_d, sd);
    min_outside_d = std::min(min_outside_d, pt_seg_dist2d(pt_xz, a, b));
  }
  return inside ? min_inside_d : (0.0f - min_outside_d);
}

/// Computes exact 18-segment De Leva / Winter / Dempster mass-weighted whole-body CoM from FK matrices.
inline std::array<float, 3> compute_18_segment_com_from_mats(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 16>, anatomy::kRigJointCount>& mats,
    const std::array<std::array<float, 3>, 24>& spine_rest_pivots,
    const std::array<std::array<float, 16>, 24>& spine_mats,
    bs::BiologicalSex sex,
    float body_mass_kg,
    std::array<SegmentMassState, kEquilibriumSegmentCount>& out_segments,
    float& out_mass_frac_sum) noexcept {
  using namespace eq_detail;
  const bool fem = (sex == bs::BiologicalSex::Female);
  const float hs = clampf((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.345f, 0.75f, 1.30f);
  auto jp = [&](size_t j) -> V3 { return xform_pt(mats[j], to_v3(rig.joints[j].pivot)); };
  auto sp = [&](size_t k) -> V3 { return xform_pt(spine_mats[k], to_v3(spine_rest_pivots[k])); };

  const V3 hd  = add3(jp(4), xform_dir(mats[4], {0.0f, 0.088f * hs, 0.012f * hs}));
  const V3 nk  = add3(sp(20), xform_dir(mats[3], {0.0f, 0.0f, 0.008f * hs}));
  const V3 utx = add3(mul3(add3(sp(11), sp(16)), 0.5f), xform_dir(spine_mats[14], {0.0f, 0.0f, 0.036f * hs}));
  const V3 ltx = add3(mul3(add3(sp(5), sp(11)), 0.5f), xform_dir(spine_mats[8], {0.0f, 0.0f, 0.038f * hs}));
  const V3 abd = add3(sp(2), xform_dir(mats[1], {0.0f, 0.024f * hs, 0.032f * hs}));
  const V3 pel = add3(jp(0), xform_dir(mats[0], {0.0f, -0.010f * hs, -0.012f * hs}));

  const V3 sL = jp(8), eL = jp(10), wL = jp(12), sR = jp(9), eR = jp(11), wR = jp(13);
  const float ua_f = fem ? 0.5754f : 0.5772f;
  const float fa_f = fem ? 0.4559f : 0.4574f;
  const V3 uaL = add3(sL, mul3(sub3(eL, sL), ua_f)), uaR = add3(sR, mul3(sub3(eR, sR), ua_f));
  const V3 faL = add3(eL, mul3(sub3(wL, eL), fa_f)), faR = add3(eR, mul3(sub3(wR, eR), fa_f));
  const V3 haL = add3(wL, xform_dir(mats[12], {0.0f, -0.070f * hs, 0.0f}));
  const V3 haR = add3(wR, xform_dir(mats[13], {0.0f, -0.070f * hs, 0.0f}));

  const V3 hL = jp(14), kL = jp(16), aL = jp(18), hR = jp(15), kR = jp(17), aR = jp(19);
  const float th_f = fem ? 0.3612f : 0.4095f;
  const float sh_f = fem ? 0.4352f : 0.4459f;
  const V3 thL = add3(hL, mul3(sub3(kL, hL), th_f)), thR = add3(hR, mul3(sub3(kR, hR), th_f));
  const V3 shL = add3(kL, mul3(sub3(aL, kL), sh_f)), shR = add3(kR, mul3(sub3(aR, kR), sh_f));
  const V3 ftL = add3(aL, xform_dir(mats[18], {0.0f, -0.035f * hs, 0.055f * hs}));
  const V3 ftR = add3(aR, xform_dir(mats[19], {0.0f, -0.035f * hs, 0.055f * hs}));

  // Exact De Leva (1996) / Winter / Dempster 18-segment mass fractions (exact sum == 1.0000).
  const std::array<const char*, kEquilibriumSegmentCount> kNames{{
      "Head", "Neck", "UpperThorax", "LowerThorax", "Abdomen", "Pelvis",
      "UpperArmL", "UpperArmR", "ForearmL", "ForearmR", "HandL", "HandR",
      "ThighL", "ThighR", "ShinL", "ShinR", "FootL", "FootR"}};
  const std::array<float, kEquilibriumSegmentCount> kFrac = fem
      ? std::array<float, kEquilibriumSegmentCount>{{
            0.0558f, 0.0110f, 0.0825f, 0.0720f, 0.1465f, 0.1248f,
            0.0255f, 0.0255f, 0.0138f, 0.0138f, 0.0056f, 0.0056f,
            0.1478f, 0.1478f, 0.0481f, 0.0481f, 0.0129f, 0.0129f}}
      : std::array<float, kEquilibriumSegmentCount>{{
            0.0574f, 0.0120f, 0.0856f, 0.0740f, 0.1633f, 0.1117f,
            0.0271f, 0.0271f, 0.0162f, 0.0162f, 0.0061f, 0.0061f,
            0.1416f, 0.1416f, 0.0433f, 0.0433f, 0.0137f, 0.0137f}};
  const std::array<V3, kEquilibriumSegmentCount> pos{{
      hd, nk, utx, ltx, abd, pel, uaL, uaR, faL, faR, haL, haR, thL, thR, shL, shR, ftL, ftR}};

  const float m_tot = clampf(body_mass_kg, 38.0f, 160.0f);
  float f_sum = 0.0f;
  V3 acc{};
  for (size_t i = 0u; i < kEquilibriumSegmentCount; ++i) {
    out_segments[i] = {kNames[i], kFrac[i], kFrac[i] * m_tot, to_a3(pos[i])};
    acc = add3(acc, mul3(pos[i], kFrac[i]));
    f_sum += kFrac[i];
  }
  out_mass_frac_sum = f_sum;
  return to_a3(mul3(acc, 1.0f / std::max(1e-5f, f_sum)));
}

/// Evaluates complete `PostureEquilibriumProof` from precomputed FK transforms and plantar landmarks.
[[nodiscard]] inline PostureEquilibriumProof evaluate_posture_equilibrium_from_mats(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 16>, anatomy::kRigJointCount>& mats,
    const std::array<std::array<float, 3>, 24>& spine_rest_pivots,
    const std::array<std::array<float, 16>, 24>& spine_mats,
    const EquilibriumFootLandmarks& lm_l,
    const EquilibriumFootLandmarks& lm_r,
    const EquilibriumPostureSpec& spec,
    const std::array<float, 3>& root_shift_m = {0.0f, 0.0f, 0.0f}) noexcept {
  using namespace eq_detail;
  PostureEquilibriumProof pf{};
  pf.total_mass_kg = clampf(spec.body_mass_kg, 38.0f, 160.0f);
  pf.root_shift_m = root_shift_m;

  // 1. Exact 18-segment mass-weighted Center of Mass.
  pf.com_world_m = compute_18_segment_com_from_mats(
      rig, mats, spine_rest_pivots, spine_mats, spec.sex, pf.total_mass_kg, pf.segments, pf.mass_fraction_sum);

  // 2. Foot sole contact telemetry (heel, tripod, toe tip, pitch, roll, floor/rim clearance).
  auto eval_foot = [&](size_t jf, const EquilibriumFootLandmarks& lm,
                       float& clr_mm, float& heel_err, float& toe_err,
                       float& pitch_d, float& roll_d, bool& in_rim,
                       std::array<std::array<float, 2>, kMaxSupportPolygonVerts>& hull_pts,
                       size_t& hull_n) {
    const V3 calc = xform_pt(mats[jf], to_v3(lm.calcaneus));
    const V3 m1 = xform_pt(mats[jf], to_v3(lm.mth1));
    const V3 m5 = xform_pt(mats[jf], to_v3(lm.mth5));
    const V3 hb = xform_pt(mats[jf], to_v3(lm.heel_back));
    const V3 tt = xform_pt(mats[jf], to_v3(lm.toe_tip));
    const V3 ball = mul3(add3(m1, m5), 0.5f);

    const float dl = std::max(1e-4f, std::hypot(ball.x - calc.x, ball.z - calc.z));
    const float dw = std::max(1e-4f, std::hypot(m5.x - m1.x, m5.z - m1.z));
    pitch_d = std::atan2(ball.y - calc.y, dl) * kRad2Deg;
    roll_d = std::atan2(m5.y - m1.y, dw) * kRad2Deg;
    heel_err = (calc.y - spec.foot_support_y_m) * 1000.0f;
    toe_err = (ball.y - spec.foot_support_y_m) * 1000.0f;
    const float min_y = std::min({calc.y, m1.y, m5.y, hb.y, tt.y});
    const float max_y = std::max({calc.y, m1.y, m5.y, hb.y, tt.y});
    clr_mm = std::max(std::fabs(min_y - spec.foot_support_y_m), std::fabs(max_y - spec.foot_support_y_m)) * 1000.0f;

    in_rim = true;
    const std::array<V3, 5> fpts{{calc, m1, m5, hb, tt}};
    if (spec.perched_on_rim) {
      const float cx = spec.bowl_center_xz_m[0], cz = spec.bowl_center_xz_m[1];
      const float orx = std::max(0.05f, spec.seat_outer_rx_m), orz = std::max(0.05f, spec.seat_outer_rz_m);
      const float irx = std::max(0.03f, spec.seat_inner_rx_m), irz = std::max(0.03f, spec.seat_inner_rz_m);
      float max_ro = 0.0f, min_ri = 1e9f;
      for (const V3& q : fpts) max_ro = std::max(max_ro, std::hypot((q.x - cx) / orx, (q.z - cz) / orz));
      for (const V3& q : {calc, ball, m5}) min_ri = std::min(min_ri, std::hypot((q.x - cx) / irx, (q.z - cz) / irz));
      in_rim = (max_ro <= 1.01f) && (min_ri >= 0.93f);
      // Include only actual plantar contact points supported on the seat rim arc.
      for (const V3& q : fpts) {
        const float ro = std::hypot((q.x - cx) / orx, (q.z - cz) / orz);
        if (ro <= 1.05f && hull_n < kMaxSupportPolygonVerts) hull_pts[hull_n++] = {q.x, q.z};
      }
    } else {
      for (const V3& q : fpts) {
        if (hull_n < kMaxSupportPolygonVerts) hull_pts[hull_n++] = {q.x, q.z};
      }
    }
  };

  std::array<std::array<float, 2>, kMaxSupportPolygonVerts> hull_pts{};
  size_t hull_n = 0u;
  float lp = 0.0f, lr = 0.0f, rp = 0.0f, rr = 0.0f;
  bool in_l = true, in_r = true;
  eval_foot(18u, lm_l, pf.left_foot_clearance_mm, pf.left_heel_error_mm, pf.left_toe_error_mm, lp, lr, in_l, hull_pts, hull_n);
  eval_foot(19u, lm_r, pf.right_foot_clearance_mm, pf.right_heel_error_mm, pf.right_toe_error_mm, rp, rr, in_r, hull_pts, hull_n);
  pf.max_foot_clearance_mm = std::max(pf.left_foot_clearance_mm, pf.right_foot_clearance_mm);
  pf.max_sole_pitch_deg = std::max(std::fabs(lp), std::fabs(rp));
  pf.max_sole_roll_deg = std::max(std::fabs(lr), std::fabs(rr));
  pf.all_feet_in_support = in_l && in_r;
  pf.feet_flush_grounded = (pf.max_foot_clearance_mm <= 1.5f) && (pf.max_sole_pitch_deg <= 0.5f) && (pf.max_sole_roll_deg <= 0.5f);

  // Add bilateral ischial tuberosity & proximal posterior thigh seat-rim contacts when seated on rim!
  const V3 pel_w = xform_pt(mats[0], to_v3(rig.joints[0].pivot));
  const V3 hipL = xform_pt(mats[14], to_v3(rig.joints[14].pivot));
  const V3 hipR = xform_pt(mats[15], to_v3(rig.joints[15].pivot));
  const V3 knL = xform_pt(mats[16], to_v3(rig.joints[16].pivot));
  const V3 knR = xform_pt(mats[17], to_v3(rig.joints[17].pivot));
  pf.pelvis_y_world_m = pel_w.y;
  pf.rim_clearance_mm = spec.seated_on_rim ? 0.0f : std::max(0.0f, (pel_w.y - 0.078f - spec.seat_height_m) * 1000.0f);

  if (spec.seated_on_rim) {
    const float seat_w = std::max(0.105f, 0.5f * (spec.seat_inner_rx_m + spec.seat_outer_rx_m) * 0.88f);
    const V3 thL_sup = add3(hipL, mul3(sub3(knL, hipL), 0.36f));
    const V3 thR_sup = add3(hipR, mul3(sub3(knR, hipR), 0.36f));
    const std::array<std::array<float, 2>, 4> seat_pts{{
        {pel_w.x + seat_w, pel_w.z - 0.075f}, {pel_w.x - seat_w, pel_w.z - 0.075f},
        {thL_sup.x, thL_sup.z}, {thR_sup.x, thR_sup.z}}};
    for (const auto& sp2 : seat_pts) {
      if (hull_n < kMaxSupportPolygonVerts) hull_pts[hull_n++] = sp2;
    }
  }

  // 3. Exact 2D CCW convex-hull support polygon & signed stability margin (cm).
  pf.support_polygon = build_convex_support_polygon_2d(hull_pts, hull_n, spec.seated_on_rim);
  const float sd_m = signed_distance_to_support_polygon_m(pf.support_polygon, {pf.com_world_m[0], pf.com_world_m[2]});
  pf.stability_margin_cm = sd_m * 100.0f;
  pf.com_inside_support = (sd_m > 0.0f);
  pf.posterior_margin_cm = (pf.com_world_m[2] - pf.support_polygon.min_z_m) * 100.0f;
  pf.anterior_margin_cm = (pf.support_polygon.max_z_m - pf.com_world_m[2]) * 100.0f;
  pf.lateral_margin_cm = std::min(pf.com_world_m[0] - pf.support_polygon.min_x_m,
                                  pf.support_polygon.max_x_m - pf.com_world_m[0]) * 100.0f;

  // 4. Quasi-static joint torque feasibility audit (ankle, knee, hip, lumbar L5/S1).
  const bool fem = (spec.sex == bs::BiologicalSex::Female);
  const float age_str = 1.0f - 0.30f * clamp01((clampf(spec.age_years, 18.0f, 95.0f) - 35.0f) / 60.0f);
  const float mass_sc = clampf(pf.total_mass_kg / (fem ? 62.0f : 78.0f), 0.72f, 1.45f);
  pf.torques.ankle_capacity_nm  = (fem ? 95.0f : 135.0f) * age_str * mass_sc;
  pf.torques.knee_capacity_nm   = (fem ? 155.0f : 220.0f) * age_str * mass_sc;
  pf.torques.hip_capacity_nm    = (fem ? 145.0f : 205.0f) * age_str * mass_sc;
  pf.torques.lumbar_capacity_nm = (fem ? 185.0f : 255.0f) * age_str * mass_sc;

  const float leg_load_scale = spec.seated_on_rim ? clampf(1.0f - spec.seat_load_fraction_01, 0.25f, 0.45f) : 1.0f;
  const V3 ank_mid = mul3(add3(xform_pt(mats[18], to_v3(rig.joints[18].pivot)),
                               xform_pt(mats[19], to_v3(rig.joints[19].pivot))), 0.5f);
  const V3 kn_mid = mul3(add3(knL, knR), 0.5f);
  const V3 hip_mid = mul3(add3(hipL, hipR), 0.5f);
  const V3 l5_w = xform_pt(spine_mats[0], to_v3(spine_rest_pivots[0]));

  // HAT (Head + Neck + Upper/Lower Thorax + Abdomen + Arms = segments 0..4, 6..11) for L5/S1; + Pelvis for Hip.
  auto sub_com = [&](size_t mask_bits, float& out_m_kg) -> V3 {
    V3 acc{}; float msum = 0.0f;
    for (size_t i = 0u; i < kEquilibriumSegmentCount; ++i) {
      if (((mask_bits >> i) & 1u) == 0u) continue;
      acc = add3(acc, mul3(to_v3(pf.segments[i].com_world_m), pf.segments[i].mass_kg));
      msum += pf.segments[i].mass_kg;
    }
    out_m_kg = msum;
    return (msum > 1e-4f) ? mul3(acc, 1.0f / msum) : to_v3(pf.com_world_m);
  };
  float m_l5 = 0.0f, m_hat = 0.0f, m_above_kn = 0.0f;
  const V3 com_l5 = sub_com(0x0FDFu, m_l5);         // All above pelvis (0..4, 6..11)
  const V3 com_hat = sub_com(0x0FFFu, m_hat);       // HAT + pelvis (0..11)
  const V3 com_kn = sub_com(0x3FFFu, m_above_kn);   // All above knees (0..13)

  // Per-limb static moments (N*m).
  const float w_tot_n = pf.total_mass_kg * kGravity;
  pf.torques.ankle_torque_nm = 0.5f * w_tot_n * leg_load_scale *
                               std::hypot(pf.com_world_m[0] - ank_mid.x, pf.com_world_m[2] - ank_mid.z);
  pf.torques.knee_torque_nm = 0.5f * (m_above_kn * kGravity) * leg_load_scale *
                              std::fabs(com_kn.z - kn_mid.z);
  pf.torques.hip_torque_nm = 0.5f * (m_hat * kGravity) * leg_load_scale *
                             std::fabs(com_hat.z - hip_mid.z);
  pf.torques.lumbar_torque_nm = (m_l5 * kGravity) * std::hypot(com_l5.x - l5_w.x, com_l5.z - l5_w.z);

  pf.torques.ankle_effort_01  = pf.torques.ankle_torque_nm  / std::max(1.0f, pf.torques.ankle_capacity_nm);
  pf.torques.knee_effort_01   = pf.torques.knee_torque_nm   / std::max(1.0f, pf.torques.knee_capacity_nm);
  pf.torques.hip_effort_01    = pf.torques.hip_torque_nm    / std::max(1.0f, pf.torques.hip_capacity_nm);
  pf.torques.lumbar_effort_01 = pf.torques.lumbar_torque_nm / std::max(1.0f, pf.torques.lumbar_capacity_nm);
  pf.torques.max_effort_01 = std::max({pf.torques.ankle_effort_01, pf.torques.knee_effort_01,
                                       pf.torques.hip_effort_01, pf.torques.lumbar_effort_01});
  pf.torques.torques_feasible = (pf.torques.max_effort_01 <= 0.88f);
  pf.torques_feasible = pf.torques.torques_feasible;

  pf.equilibrium_proven = pf.com_inside_support && (pf.stability_margin_cm > 0.0f) &&
                          pf.torques_feasible && pf.feet_flush_grounded && pf.all_feet_in_support;
  return pf;
}

/// ROM-safe analytical + damped Jacobian-transpose arm/hand placement IK (eliminates floating mid-air arms!).
inline HandPlacementAudit solve_natural_hand_placement(
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& je,
    const std::array<float, 3>& root_rot_deg,
    const std::array<float, 3>& root_shift_m,
    float age_years,
    HandPlacementKind mode,
    float labial_traction_01 = 0.0f) noexcept {
  using namespace eq_detail;
  HandPlacementAudit aud{};
  aud.kind = mode;
  if (mode == HandPlacementKind::None) return aud;

  std::array<Mat4, anatomy::kRigJointCount> mats{};
  SpineLite24 sp{};
  compute_fk_20_and_spine24(rig, je, root_rot_deg, root_shift_m, age_years, mats, sp);

  const float hs = clampf((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.345f, 0.75f, 1.30f);
  const float r_th = 0.062f * hs, r_kn = 0.056f * hs, r_sh = 0.044f * hs, r_ha = 0.022f * hs;
  auto jp = [&](size_t j) -> V3 { return xform_pt(mats[j], to_v3(rig.joints[j].pivot)); };

  const V3 pel = jp(0);
  const V3 hipL = jp(14), hipR = jp(15), knL = jp(16), knR = jp(17), anL = jp(18), anR = jp(19);

  // Computes outward surface normal perpendicular to segment (a->b) biased upward & forward.
  auto seg_surface_pt = [&](const V3& a, const V3& b, float t_frac, float radius_offset,
                            const V3& up_hint, float lat_off_x) -> V3 {
    const V3 ax = norm3(sub3(b, a), {0.0f, 0.0f, 1.0f});
    V3 n = sub3(up_hint, mul3(ax, dot3(up_hint, ax)));
    n = norm3(n, {0.0f, 1.0f, 0.0f});
    V3 pt = add3(add3(a, mul3(sub3(b, a), t_frac)), mul3(n, radius_offset));
    pt.x += lat_off_x;
    return pt;
  };

  auto solve_one_arm = [&](bool is_left, const V3& target_m, const V3& tip_from_wr_rest,
                           const V3& elbow_pole, const std::array<float, 3>& wrist_euler,
                           std::array<float, 3>& out_hand_m) -> float {
    const size_t j_par = is_left ? 6u : 7u, j_ua = is_left ? 8u : 9u;
    const size_t j_el = is_left ? 10u : 11u, j_wr = is_left ? 12u : 13u;
    const float sgn = is_left ? 1.0f : -1.0f;
    const V3 p_sh_r = to_v3(rig.joints[j_ua].pivot);
    const V3 p_el_r = to_v3(rig.joints[j_el].pivot);
    const V3 p_wr_r = to_v3(rig.joints[j_wr].pivot);
    const V3 tip_r = add3(p_wr_r, tip_from_wr_rest);
    const float l1 = std::max(0.18f, len3(sub3(p_el_r, p_sh_r)));
    const float l2 = std::max(0.16f, len3(sub3(p_wr_r, p_el_r)));

    const auto clamp_arm_rom = [&]() {
      je[j_par][0] = clampf(je[j_par][0], -14.0f, 14.0f);
      je[j_par][1] = clampf(je[j_par][1], -19.0f, 19.0f);
      je[j_par][2] = clampf(je[j_par][2], is_left ? -11.0f : -22.0f, is_left ? 22.0f : 11.0f);
      const float ua_x_hi = (mode == HandPlacementKind::StandingBilateralLabialTraction) ? -14.0f : 35.0f;
      je[j_ua][0]  = clampf(je[j_ua][0], -115.0f, ua_x_hi);
      je[j_ua][1]  = clampf(je[j_ua][1], is_left ? -69.0f : -82.0f, is_left ? 82.0f : 69.0f);
      je[j_ua][2]  = clampf(je[j_ua][2], is_left ? -9.5f : -36.0f, is_left ? 36.0f : 9.5f);
      je[j_el][0]  = clampf(je[j_el][0], -122.0f, -8.0f);
      je[j_el][1]  = clampf(je[j_el][1], -65.0f, 65.0f);
      je[j_el][2]  = clampf(je[j_el][2], -6.0f, 6.0f);
      je[j_wr][0]  = clampf(je[j_wr][0], -58.0f, 60.0f);
      je[j_wr][1]  = clampf(je[j_wr][1], -18.0f, 18.0f);
      je[j_wr][2]  = clampf(je[j_wr][2], is_left ? -26.0f : -22.0f, is_left ? 22.0f : 26.0f);
    };

    // Analytical 2-bone seed in exact rig rest frame with posture-appropriate wrist approach offset.
    je[j_par] = {2.0f, sgn * -5.0f, sgn * -2.0f};
    je[j_wr] = wrist_euler;
    const V3 yr = norm3(sub3(p_sh_r, p_el_r), {0.0f, 1.0f, 0.0f});
    const V3 xr = norm3(sub3({1.0f, 0.0f, 0.0f}, mul3(yr, yr.x)), {1.0f, 0.0f, 0.0f});
    const V3 zr = norm3(cross3(xr, yr), {0.0f, 0.0f, 1.0f});
    compute_fk_20_and_spine24(rig, je, root_rot_deg, root_shift_m, age_years, mats, sp);
    {
      const V3 p_sh = xform_pt(mats[j_par], p_sh_r);
      const float h_off = len3(tip_from_wr_rest);
      const bool ant_approach = (mode == HandPlacementKind::StandingBilateralLabialTraction);
      const V3 wr_tgt = ant_approach
                            ? add3(target_m, {sgn * 0.055f * hs, h_off * 0.72f, 0.068f * hs})
                            : add3(target_m, {sgn * 0.014f * hs, h_off * 0.45f, -h_off * 0.75f});
      const V3 to_w = sub3(wr_tgt, p_sh);
      const float d = clampf(len3(to_w), std::fabs(l1 - l2) + 0.03f, (l1 + l2) * 0.99f);
      const V3 td = norm3(to_w, {0.0f, -1.0f, 0.0f});
      V3 bn = sub3(elbow_pole, mul3(td, dot3(elbow_pole, td)));
      bn = norm3((len3(bn) > 1e-4f) ? bn : cross3(td, {0.0f, 0.0f, 1.0f}), {sgn, 0.0f, 0.0f});
      const float ca = clampf((l1 * l1 + d * d - l2 * l2) / (2.0f * l1 * d), -1.0f, 1.0f);
      const V3 u_des = norm3(add3(mul3(td, ca), mul3(bn, std::sqrt(std::max(0.0f, 1.0f - ca * ca)))), {0.0f, -1.0f, 0.0f});
      const V3 v_des = norm3(sub3(add3(p_sh, mul3(td, d)), add3(p_sh, mul3(u_des, l1))), u_des);
      const V3 y_d = mul3(u_des, -1.0f);
      V3 x_d = cross3(v_des, u_des);
      x_d = norm3(sub3((len3(x_d) > 1e-4f) ? x_d : cross3(bn, u_des), mul3(y_d, dot3(x_d, y_d))), {1.0f, 0.0f, 0.0f});
      const V3 z_d = norm3(cross3(x_d, y_d), {0.0f, 0.0f, 1.0f});
      const V3 xw = add3(mul3(x_d, xr.x), add3(mul3(y_d, yr.x), mul3(z_d, zr.x)));
      const V3 yw = add3(mul3(x_d, xr.y), add3(mul3(y_d, yr.y), mul3(z_d, zr.y)));
      const V3 zw = add3(mul3(x_d, xr.z), add3(mul3(y_d, yr.z), mul3(z_d, zr.z)));
      const auto ue = local_euler_from_parent_and_world(mats[j_par], xw, yw, zw);
      je[j_ua] = ue;
      je[j_el] = {0.0f - clampf(std::acos(clampf(dot3(u_des, v_des), -1.0f, 1.0f)) * kRad2Deg, 10.0f, 120.0f), 0.0f, 0.0f};
      clamp_arm_rom();
    }

    // Damped Jacobian-transpose refinement strictly within natural physiological ROM!
    for (int it = 0; it < 32; ++it) {
      compute_fk_20_and_spine24(rig, je, root_rot_deg, root_shift_m, age_years, mats, sp);
      const V3 p_tip = xform_pt(mats[j_wr], tip_r);
      const V3 err = sub3(target_m, p_tip);
      if (len3(err) <= 0.0015f) break;
      const V3 p_sh = xform_pt(mats[j_ua], p_sh_r);
      const V3 p_el = xform_pt(mats[j_el], p_el_r);
      const V3 p_wr = xform_pt(mats[j_wr], p_wr_r);
      const V3 p_cl = xform_pt(mats[j_par], to_v3(rig.joints[j_par].pivot));
      const float rz_r = je[j_ua][2] * kDeg2Rad;
      const std::array<V3, 7> ax{{
          norm3(xform_dir(mats[j_ua], {1, 0, 0})),
          norm3(xform_dir(mats[j_par], {0.0f - std::sin(rz_r), std::cos(rz_r), 0.0f})),
          norm3(xform_dir(mats[j_par], {0, 0, 1})),
          norm3(xform_dir(mats[j_el], {1, 0, 0})),
          norm3(xform_dir(mats[j_el], {0, 1, 0})),
          norm3(xform_dir(mats[j_wr], {1, 0, 0})),
          norm3(xform_dir(sp.world_mats[15], {0, 1, 0}))}};
      const std::array<V3, 7> pv{{p_sh, p_sh, p_sh, p_el, p_el, p_wr, p_cl}};
      const std::array<float, 7> w{{1.0f, 0.85f, 0.65f, 0.95f, 0.45f, 0.25f, 0.45f}};
      std::array<float, 7> g{};
      V3 jg{};
      for (size_t k = 0u; k < 7u; ++k) {
        const V3 jk = mul3(cross3(ax[k], sub3(p_tip, pv[k])), w[k]);
        g[k] = dot3(jk, err);
        jg = add3(jg, mul3(jk, g[k]));
      }
      const float step = (dot3(err, jg) / std::max(1e-10f, dot3(jg, jg) + 0.002f * dot3(err, err))) * 0.82f * kRad2Deg;
      je[j_ua][0] += clampf(g[0] * step, -9.0f, 9.0f);
      je[j_ua][1] += clampf(g[1] * step, -9.0f, 9.0f);
      je[j_ua][2] += clampf(g[2] * step, -6.0f, 6.0f);
      je[j_el][0] += clampf(g[3] * step, -9.0f, 9.0f);
      je[j_el][1] += clampf(g[4] * step, -6.0f, 6.0f);
      je[j_wr][0] += clampf(g[5] * step, -3.5f, 3.5f);
      je[j_par][1] += clampf(g[6] * step, -3.5f, 3.5f);
      clamp_arm_rom();
    }
    compute_fk_20_and_spine24(rig, je, root_rot_deg, root_shift_m, age_years, mats, sp);
    const V3 final_tip = xform_pt(mats[j_wr], tip_r);
    out_hand_m = to_a3(final_tip);
    return len3(sub3(final_tip, target_m)) * 1000.0f;
  };

  V3 tgtL{}, tgtR{}, tip_rest{0.0f, -0.078f * hs, 0.0f};
  V3 poleL{0.32f, -0.45f, -0.82f}, poleR{-0.32f, -0.45f, -0.82f};
  std::array<float, 3> wrL{0.0f, 0.0f, -4.0f}, wrR{0.0f, 0.0f, 4.0f};

  switch (mode) {
    case HandPlacementKind::SeatedMidThighRest: {
      // Palms & fingertips resting naturally flat atop mid-to-distal thighs (~68% femur), relaxed elbows by flanks.
      const float off = r_th + r_ha + 0.022f * hs;
      tgtL = seg_surface_pt(hipL, knL, 0.68f, off, {0.0f, 1.0f, 0.12f}, 0.008f * hs);
      tgtR = seg_surface_pt(hipR, knR, 0.68f, off, {0.0f, 1.0f, 0.12f}, -0.008f * hs);
      tip_rest = {0.0f, -0.105f * hs, 0.0f};
      poleL = {0.28f, -0.52f, -0.80f}; poleR = {-0.28f, -0.52f, -0.80f};
      wrL = {-8.0f, 0.0f, -5.0f}; wrR = {-8.0f, 0.0f, 5.0f};
      break;
    }
    case HandPlacementKind::HoverDistalThighBrace: {
      // Hands braced cleanly atop anterior distal thighs / knees (~80% femur) with dorsiflexed wrists clearing thigh!
      const float off = r_th + r_ha + 0.024f * hs;
      tgtL = seg_surface_pt(hipL, knL, 0.80f, off, {0.08f, 0.96f, 0.25f}, 0.020f * hs);
      tgtR = seg_surface_pt(hipR, knR, 0.80f, off, {-0.08f, 0.96f, 0.25f}, -0.020f * hs);
      tip_rest = {0.0f, -0.070f * hs, 0.0f};
      poleL = {0.38f, -0.25f, -0.88f}; poleR = {-0.38f, -0.25f, -0.88f};
      wrL = {-42.0f, 0.0f, -6.0f}; wrR = {-42.0f, 0.0f, 6.0f};
      break;
    }
    case HandPlacementKind::SquatKneeShinRest:
    case HandPlacementKind::RimSquatKneeBrace: {
      // Relaxed arms draped naturally beside/over knees with hands resting lightly on anterior knees / upper shins.
      const bool rim = (mode == HandPlacementKind::RimSquatKneeBrace);
      const float off = r_kn + r_ha + (rim ? 0.026f : 0.024f) * hs;
      tgtL = seg_surface_pt(knL, anL, 0.14f, off, {0.20f, 0.45f, 0.86f}, (rim ? 0.032f : 0.028f) * hs);
      tgtR = seg_surface_pt(knR, anR, 0.14f, off, {-0.20f, 0.45f, 0.86f}, (rim ? -0.032f : -0.028f) * hs);
      tip_rest = {0.0f, -0.095f * hs, 0.0f};
      poleL = {0.42f, -0.35f, -0.82f}; poleR = {-0.42f, -0.35f, -0.82f};
      wrL = {-18.0f, 0.0f, -4.0f}; wrR = {-18.0f, 0.0f, 4.0f};
      break;
    }
    case HandPlacementKind::WideSquatThighKneeRest: {
      // Palms resting naturally atop abducted distal thighs/knees (eliminating floating mid-air arms!).
      const float off = r_th + r_ha + 0.026f * hs;
      tgtL = seg_surface_pt(hipL, knL, 0.80f, off, {0.14f, 0.96f, 0.22f}, 0.020f * hs);
      tgtR = seg_surface_pt(hipR, knR, 0.80f, off, {-0.14f, 0.96f, 0.22f}, -0.020f * hs);
      tip_rest = {0.0f, -0.072f * hs, 0.0f};
      poleL = {0.42f, -0.32f, -0.85f}; poleR = {-0.42f, -0.32f, -0.85f};
      wrL = {-38.0f, 0.0f, -6.0f}; wrR = {-38.0f, 0.0f, 6.0f};
      break;
    }
    case HandPlacementKind::StandingRelaxedHips: {
      // Relaxed arms resting naturally alongside outer hips / proximal lateral thighs.
      const float off = r_th + r_ha + 0.026f * hs;
      tgtL = add3(hipL, {off + 0.022f * hs, -0.125f * hs, 0.015f * hs});
      tgtR = add3(hipR, {0.0f - off - 0.022f * hs, -0.125f * hs, 0.015f * hs});
      poleL = {0.40f, -0.35f, -0.84f}; poleR = {-0.40f, -0.35f, -0.84f};
      wrL = {-4.0f, 0.0f, -5.0f}; wrR = {-4.0f, 0.0f, 5.0f};
      break;
    }
    case HandPlacementKind::StandingBilateralLabialTraction: {
      // Anatomically correct bilateral index+middle lateral/upward anterior labial traction!
      // Wrists descend cleanly ANTERIOR (+Z) to the inguinal folds so arms & hands never clip thighs,
      // while both fingertip pairs contact the left (+X) & right (-X) lateral borders of the anterior vulva/mons!
      const float t_eng = clamp01(labial_traction_01);
      const float lat_x = (0.024f - 0.003f * t_eng) * hs;
      const float vulva_y = (-0.088f + 0.006f * t_eng) * hs;
      const float vulva_z = (0.104f + 0.008f * t_eng) * hs;
      tgtL = add3(pel, xform_dir(mats[0], {lat_x, vulva_y, vulva_z}));
      tgtR = add3(pel, xform_dir(mats[0], {0.0f - lat_x, vulva_y, vulva_z}));
      tip_rest = {0.0f, -0.152f * hs, 0.016f * hs};
      poleL = {0.92f, -0.18f, 0.18f}; poleR = {-0.92f, -0.18f, 0.18f};
      wrL = {28.0f, 4.0f, 10.0f}; wrR = {28.0f, -4.0f, -10.0f};
      break;
    }
    case HandPlacementKind::None:
      break;
  }

  aud.left_target_m = to_a3(tgtL);
  aud.right_target_m = to_a3(tgtR);
  aud.left_target_error_mm = solve_one_arm(true, tgtL, tip_rest, poleL, wrL, aud.left_hand_m);
  aud.right_target_error_mm = solve_one_arm(false, tgtR, tip_rest, poleR, wrR, aud.right_hand_m);

  // Orient resting wrists cleanly tangent to thigh/knee surface so fingertips never dip into the leg capsule!
  if (mode != HandPlacementKind::StandingBilateralLabialTraction && mode != HandPlacementKind::StandingRelaxedHips) {
    for (int side = 0; side < 2; ++side) {
      const size_t j_wr = (side == 0) ? 12u : 13u;
      const size_t j_h = (side == 0) ? 14u : 15u, j_k = (side == 0) ? 16u : 17u;
      for (int it = 0; it < 10; ++it) {
        compute_fk_20_and_spine24(rig, je, root_rot_deg, root_shift_m, age_years, mats, sp);
        const V3 p_wr = jp(j_wr);
        const V3 p_ht = add3(p_wr, xform_dir(mats[j_wr], {0.0f, -0.145f * hs, 0.0f}));
        const float clr = (seg_seg_dist(p_wr, p_ht, jp(j_h), jp(j_k)) - (r_th + r_ha)) * 1000.0f;
        if (clr >= 10.0f) break;
        je[j_wr][0] = clampf(je[j_wr][0] - 6.0f, -65.0f, 60.0f);
      }
    }
    // Re-sample final hand position after wrist tangent lift.
    compute_fk_20_and_spine24(rig, je, root_rot_deg, root_shift_m, age_years, mats, sp);
    const V3 tipL_r = add3(to_v3(rig.joints[12].pivot), tip_rest);
    const V3 tipR_r = add3(to_v3(rig.joints[13].pivot), tip_rest);
    aud.left_hand_m = to_a3(xform_pt(mats[12], tipL_r));
    aud.right_hand_m = to_a3(xform_pt(mats[13], tipR_r));
    aud.left_target_error_mm = len3(sub3(to_v3(aud.left_hand_m), tgtL)) * 1000.0f;
    aud.right_target_error_mm = len3(sub3(to_v3(aud.right_hand_m), tgtR)) * 1000.0f;
  }

  // Measure minimum arm-to-leg capsule clearance across upper arm, forearm, and hand.
  compute_fk_20_and_spine24(rig, je, root_rot_deg, root_shift_m, age_years, mats, sp);
  const float r_ua = 0.036f * hs, r_fa = 0.030f * hs;
  struct Cap { V3 a, b; float r; };
  const std::array<Cap, 6> legs{{
      {jp(14), jp(16), r_th}, {jp(15), jp(17), r_th},
      {jp(16), jp(16), r_kn}, {jp(17), jp(17), r_kn},
      {jp(16), jp(18), r_sh}, {jp(17), jp(19), r_sh}}};
  float min_clr = 500.0f;
  for (int side = 0; side < 2; ++side) {
    const size_t j_ua = (side == 0) ? 8u : 9u, j_el = (side == 0) ? 10u : 11u, j_wr = (side == 0) ? 12u : 13u;
    const V3 p_sh = jp(j_ua), p_el = jp(j_el), p_wr = jp(j_wr);
    const V3 p_ht = add3(p_wr, xform_dir(mats[j_wr], {0.0f, -0.145f * hs, 0.0f}));
    const bool skip_hand_cap = (mode == HandPlacementKind::StandingBilateralLabialTraction);
    const std::array<Cap, 3> arms{{{add3(p_sh, mul3(sub3(p_el, p_sh), 0.20f)), p_el, r_ua},
                                   {p_el, p_wr, r_fa}, {p_wr, p_ht, r_ha}}};
    const size_t n_arm_caps = skip_hand_cap ? 2u : 3u;
    for (size_t ai = 0u; ai < n_arm_caps; ++ai) {
      const auto& ac = arms[ai];
      for (const auto& lc : legs) {
        min_clr = std::min(min_clr, (seg_seg_dist(ac.a, ac.b, lc.a, lc.b) - (ac.r + lc.r)) * 1000.0f);
      }
    }
  }
  aud.min_arm_leg_clearance_mm = min_clr;
  aud.hands_naturally_placed = (aud.left_target_error_mm <= 18.0f) && (aud.right_target_error_mm <= 18.0f);
  return aud;
}

/// Full closed-loop static equilibrium solver & prover:
///   1) Analytically plants both feet flush on floor tiles or toilet rim (clearance <= 0.5 mm, pitch/roll <= 0.2 deg).
///   2) Solves natural biomechanical hand/arm placement (on thighs/knees/shins or bilateral anterior vulva).
///   3) Iteratively balances trunk forward lean + coupled hip/knee/ankle alignment until the exact 18-segment
///      mass-weighted CoM sits strictly inside the exact 2D convex-hull support polygon with feasible joint torques!
[[nodiscard]] inline PostureEquilibriumProof solve_and_prove_posture_equilibrium(
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& je,
    std::array<float, 3>& root_rot_deg,
    const EquilibriumPostureSpec& spec,
    const EquilibriumFootLandmarks* lm_l_opt = nullptr,
    const EquilibriumFootLandmarks* lm_r_opt = nullptr) noexcept {
  using namespace eq_detail;
  const EquilibriumFootLandmarks lm_l = lm_l_opt ? *lm_l_opt : make_default_foot_landmarks(rig, true);
  const EquilibriumFootLandmarks lm_r = lm_r_opt ? *lm_r_opt : make_default_foot_landmarks(rig, false);
  std::array<Mat4, anatomy::kRigJointCount> mats{};
  SpineLite24 sp{};

  auto solve_flush_ankle = [&](bool is_left, const EquilibriumFootLandmarks& lm) {
    const size_t j_h = is_left ? 14u : 15u, j_k = is_left ? 16u : 17u, j_f = is_left ? 18u : 19u;
    const V3 hip_p = xform_pt(mats[j_h], to_v3(rig.joints[j_h].pivot));
    const V3 kn_p = xform_pt(mats[j_k], to_v3(rig.joints[j_k].pivot));
    const V3 sf = xform_dir(mats[j_k], {0.0f, 0.0f, 1.0f});
    V3 f_des{0.0f, 0.0f, 1.0f};
    if (spec.use_fixed_foot_yaw) {
      f_des = rotate_y({0.0f, 0.0f, 1.0f}, is_left ? spec.fixed_foot_yaw_left_deg : spec.fixed_foot_yaw_right_deg);
    } else {
      const V3 sf_xz = norm3({sf.x, 0.0f, sf.z}, {0.0f, 0.0f, 1.0f});
      const V3 th_xz{kn_p.x - hip_p.x, 0.0f, kn_p.z - hip_p.z};
      if (len3(th_xz) > 0.06f) {
        const V3 tf = norm3(th_xz, sf_xz);
        f_des = (dot3(sf_xz, tf) > 0.15f) ? norm3(add3(mul3(sf_xz, 0.65f), mul3(tf, 0.35f)), sf_xz) : sf_xz;
      } else {
        f_des = sf_xz;
      }
    }
    f_des = norm3({f_des.x, 0.0f, f_des.z}, {0.0f, 0.0f, 1.0f});
    const V3 t_up{0.0f, 1.0f, 0.0f}, t_left = norm3(cross3(t_up, f_des), {1.0f, 0.0f, 0.0f});
    const V3 r_up = to_v3(lm.sole_up), r_fwd = to_v3(lm.sole_fwd);
    const V3 r_left = norm3(cross3(r_up, r_fwd), {1.0f, 0.0f, 0.0f});
    const Mat4 r_w = mat3_mul_rt(mat4_from_cols(t_left, t_up, f_des), mat4_from_cols(r_left, r_up, r_fwd));
    const auto loc = local_euler_from_parent_and_world(
        mats[j_k], {r_w[0], r_w[1], r_w[2]}, {r_w[4], r_w[5], r_w[6]}, {r_w[8], r_w[9], r_w[10]});
    je[j_f] = {clampf(loc[0], -58.0f, 68.0f), clampf(loc[1], -48.0f, 48.0f), clampf(loc[2], -42.0f, 42.0f)};
  };

  auto ground_feet = [&]() -> std::array<float, 3> {
    compute_fk_20_and_spine24(rig, je, root_rot_deg, {0.0f, 0.0f, 0.0f}, spec.age_years, mats, sp);
    solve_flush_ankle(true, lm_l);
    solve_flush_ankle(false, lm_r);
    compute_fk_20_and_spine24(rig, je, root_rot_deg, {0.0f, 0.0f, 0.0f}, spec.age_years, mats, sp);
    if (spec.perched_on_rim && !spec.lock_leg_angles) {
      const float target_mid_x = 0.5f * (spec.seat_inner_rx_m + spec.seat_outer_rx_m) - 0.015f;
      for (int it = 0; it < 10; ++it) {
        const V3 cl = xform_pt(mats[18], to_v3(lm_l.calcaneus));
        const V3 bl = mul3(add3(xform_pt(mats[18], to_v3(lm_l.mth1)), xform_pt(mats[18], to_v3(lm_l.mth5))), 0.5f);
        const float err_x = target_mid_x - 0.5f * (cl.x + bl.x);
        if (std::fabs(err_x) < 0.002f) break;
        const float d_abd = clampf(err_x * 95.0f, -4.0f, 4.0f);
        je[14][2] = clampf(je[14][2] + d_abd, 0.0f, 22.0f);
        je[15][2] = clampf(je[15][2] - d_abd, -22.0f, 0.0f);
        compute_fk_20_and_spine24(rig, je, root_rot_deg, {0.0f, 0.0f, 0.0f}, spec.age_years, mats, sp);
        solve_flush_ankle(true, lm_l);
        solve_flush_ankle(false, lm_r);
        compute_fk_20_and_spine24(rig, je, root_rot_deg, {0.0f, 0.0f, 0.0f}, spec.age_years, mats, sp);
      }
    }
    auto foot_min_y = [&](size_t jf, const EquilibriumFootLandmarks& lm) noexcept -> float {
      return std::min({xform_pt(mats[jf], to_v3(lm.calcaneus)).y, xform_pt(mats[jf], to_v3(lm.mth1)).y,
                       xform_pt(mats[jf], to_v3(lm.mth5)).y, xform_pt(mats[jf], to_v3(lm.heel_back)).y,
                       xform_pt(mats[jf], to_v3(lm.toe_tip)).y});
    };
    const float y_shift = 0.5f * ((spec.foot_support_y_m - foot_min_y(18u, lm_l)) +
                                  (spec.foot_support_y_m - foot_min_y(19u, lm_r)));
    std::array<float, 3> shift{0.0f, y_shift, 0.0f};
    if (spec.perched_on_rim) {
      const V3 hbl = xform_pt(mats[18], to_v3(lm_l.heel_back)), ttl = xform_pt(mats[18], to_v3(lm_l.toe_tip));
      const V3 hbr = xform_pt(mats[19], to_v3(lm_r.heel_back)), ttr = xform_pt(mats[19], to_v3(lm_r.toe_tip));
      shift[0] = spec.bowl_center_xz_m[0] - 0.25f * (hbl.x + ttl.x + hbr.x + ttr.x);
      shift[2] = spec.bowl_center_xz_m[1] - 0.25f * (hbl.z + ttl.z + hbr.z + ttr.z);
    }
    compute_fk_20_and_spine24(rig, je, root_rot_deg, shift, spec.age_years, mats, sp);
    return shift;
  };

  std::array<float, 3> shift = ground_feet();
  HandPlacementAudit hand_aud = solve_natural_hand_placement(
      rig, je, root_rot_deg, shift, spec.age_years, spec.hand_mode, spec.labial_traction_01);
  compute_fk_20_and_spine24(rig, je, root_rot_deg, shift, spec.age_years, mats, sp);
  PostureEquilibriumProof pf = evaluate_posture_equilibrium_from_mats(
      rig, mats, sp.rest_pivots, sp.world_mats, lm_l, lm_r, spec, shift);
  pf.hands = hand_aud;

  // Closed-loop CoM balance refinement for non-seated postures (respecting clinical ROM bounds!).
  const float zf = clampf(spec.target_ap_frac_01, 0.28f, 0.72f);
  uint32_t iters = 0u;
  if (!spec.seated_on_rim && !spec.lock_trunk_angles) {
    for (uint32_t it = 0u; it < 14u; ++it) {
      iters = it + 1u;
      const float sz0 = pf.support_polygon.min_z_m, sz1 = pf.support_polygon.max_z_m;
      if (sz1 <= sz0 + 0.04f) break;
      const float tgt_z = sz0 + (sz1 - sz0) * zf;
      const float err_z = tgt_z - pf.com_world_m[2];
      if (pf.equilibrium_proven && std::fabs(err_z) <= 0.005f && pf.stability_margin_cm >= 2.5f) break;

      const float tot = root_rot_deg[0] + je[1][0] + je[2][0];
      const float desired_tot = clampf(tot + clampf(err_z * 135.0f, -5.5f, 5.5f),
                                       spec.min_trunk_pitch_deg, spec.max_trunk_pitch_deg);
      const float dp = desired_tot - tot;
      const float dr = spec.lock_leg_angles ? 0.0f : (dp * 0.38f);
      root_rot_deg[0] = clampf(root_rot_deg[0] + dr, -12.0f, 32.0f);
      je[1][0] = clampf(je[1][0] + (dp - dr) * 0.56f, -12.0f, 28.0f);
      je[2][0] = clampf(je[2][0] + (dp - dr) * 0.44f, -10.0f, 24.0f);
      je[3][0] = clampf(je[3][0] - dp * 0.36f, -34.0f, 18.0f);
      je[4][0] = clampf(je[4][0] - dp * 0.22f, -20.0f, 14.0f);

      if (!spec.lock_leg_angles) {
        const float hip_new = clampf((0.0f - je[14][0]) + dr, spec.min_hip_flex_deg, spec.max_hip_flex_deg);
        je[14][0] = 0.0f - hip_new;
        je[15][0] = 0.0f - hip_new;
        const float shin_cur = root_rot_deg[0] + je[14][0] + je[16][0];
        const float shin_tgt = clampf(shin_cur + clampf(err_z * 85.0f, -3.5f, 3.5f),
                                      spec.min_ankle_dorsi_deg, spec.max_ankle_dorsi_deg);
        const float kn_new = clampf(je[16][0] + (shin_tgt - shin_cur), spec.min_knee_flex_deg, spec.max_knee_flex_deg);
        je[16][0] = kn_new;
        je[17][0] = kn_new;
      }

      shift = ground_feet();
      if (spec.hand_mode != HandPlacementKind::None) {
        hand_aud = solve_natural_hand_placement(
            rig, je, root_rot_deg, shift, spec.age_years, spec.hand_mode, spec.labial_traction_01);
      }
      compute_fk_20_and_spine24(rig, je, root_rot_deg, shift, spec.age_years, mats, sp);
      pf = evaluate_posture_equilibrium_from_mats(
          rig, mats, sp.rest_pivots, sp.world_mats, lm_l, lm_r, spec, shift);
      pf.hands = hand_aud;
    }
  }
  pf.solver_iterations = iters;
  return pf;
}

}  // namespace bs::physics
