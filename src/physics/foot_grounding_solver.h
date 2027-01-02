// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Engine-Level General Automatic Foot-Grounding, Support-Polygon Containment,
 * De Leva (1996) Segment-Mass Center-of-Mass Balance, Arm-vs-Leg Capsule Clearance,
 * and Closed-Loop 2-Bone Arm-Fingertip IK Solver (`bs::physics`, C++23, header-only).
 *
 * Strictly English ASCII, SI metric units (m, deg, mm), header-only C++23.
 * Compiles identically with zero warnings under both BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"
#include "physics/posture_equilibrium_proof.h"
#include "physics/spine_and_contact_solver.h"

namespace bs::physics {

enum class SupportFootprintKind : uint8_t { UnboundedPlane = 0u, AxisAlignedBox = 1u, EllipticalRingArc = 2u };

struct FootSupportConstraint {
  bool enabled = true; float y_target_m = 0.004f;
  SupportFootprintKind footprint_kind = SupportFootprintKind::UnboundedPlane;
  float x_min_m = -10.0f, x_max_m = 10.0f, z_min_m = -10.0f, z_max_m = 10.0f;
  std::array<float, 2> ring_center_xz_m{0.0f, 0.0f};
  float ring_outer_rx_m = 0.185f, ring_outer_rz_m = 0.233f, ring_inner_rx_m = 0.122f, ring_inner_rz_m = 0.168f;
  bool align_yaw_to_shin = true; float yaw_offset_deg = 0.0f, fixed_yaw_deg = 0.0f;
  bool include_ischial_seat = false;
  float seat_height_m = 0.420f, seat_load_fraction_01 = 0.0f;
};

struct FootPlantarLandmarks {
  bool valid = false;
  std::array<float, 3> calcaneus{0.0f, 0.0f, 0.0f}, mth1{0.0f, 0.0f, 0.0f}, mth5{0.0f, 0.0f, 0.0f};
  std::array<float, 3> heel_back{0.0f, 0.0f, 0.0f}, toe_tip{0.0f, 0.0f, 0.0f};
  std::array<float, 3> sole_up{0.0f, 1.0f, 0.0f}, sole_fwd{0.0f, 0.0f, 1.0f};
  float sole_min_y_m = 0.0f;
};

struct FootGroundingSideReport {
  bool enabled = false, grounded = false, in_support = true;
  float sole_pitch_deg = 0.0f, sole_roll_deg = 0.0f, sole_tilt_deg = 0.0f;
  float sole_y_m = 0.0f, sole_y_error_mm = 0.0f, support_edge_margin_mm = 100.0f;
  float heel_y_error_mm = 0.0f, toe_y_error_mm = 0.0f, toe_tip_y_error_mm = 0.0f, max_contact_y_spread_mm = 0.0f;
  float max_ring_outer_r = 0.0f, min_ring_inner_r = 0.0f;
  std::array<float, 3> calcaneus_pos_m{0.0f, 0.0f, 0.0f}, mth1_pos_m{0.0f, 0.0f, 0.0f}, mth5_pos_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> heel_back_pos_m{0.0f, 0.0f, 0.0f}, toe_tip_pos_m{0.0f, 0.0f, 0.0f};
};

struct DeLevaComReport {
  std::array<float, 3> com_pos_m{0.0f, 0.0f, 0.0f};
  std::array<float, 2> support_x_bounds_m{0.0f, 0.0f}, support_z_bounds_m{0.0f, 0.0f};
  bool in_support_polygon = false;
  float heel_margin_mm = 0.0f, toe_margin_mm = 0.0f, lateral_margin_mm = 0.0f, min_margin_mm = 0.0f;
  float convex_polygon_margin_mm = 0.0f;
  bool includes_ischial_seat = false;
};

struct FootGroundingReport {
  FootGroundingSideReport left{}, right{};
  DeLevaComReport com{};
  PostureEquilibriumProof equilibrium_proof{};
  float recommended_y_shift_m = 0.0f;
  std::array<float, 2> recommended_xz_shift_m{0.0f, 0.0f};
  float max_sole_pitch_deg = 0.0f, max_sole_roll_deg = 0.0f, max_y_error_mm = 0.0f;
  bool all_feet_in_support = true;
};

struct ArmLegClearanceReport {
  float max_penetration_mm = 0.0f, min_clearance_mm = 100.0f;
  uint32_t iterations_used = 0u;
  bool cleared = true;
};

struct ArmFingertipIkReport {
  bool solved = false;
  float tip_error_mm = 999.0f;
  std::array<float, 3> tip_pos_m{0.0f, 0.0f, 0.0f}, wrist_pos_m{0.0f, 0.0f, 0.0f}, elbow_pos_m{0.0f, 0.0f, 0.0f};
};

namespace foot_ground_detail {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kDeg2Rad = kPi / 180.0f;
inline constexpr float kRad2Deg = 180.0f / kPi;
using Mat4 = std::array<float, 16>;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 add3(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub3(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 mul3(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept { const float l = len3(a); return (l > 1e-7f && std::isfinite(l)) ? mul3(a, 1.0f / l) : fb; }
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline V3 xform_pt(const Mat4& m, const V3& p) noexcept { return {m[0]*p.x + m[4]*p.y + m[8]*p.z + m[12], m[1]*p.x + m[5]*p.y + m[9]*p.z + m[13], m[2]*p.x + m[6]*p.y + m[10]*p.z + m[14]}; }
inline V3 xform_dir(const Mat4& m, const V3& d) noexcept { return {m[0]*d.x + m[4]*d.y + m[8]*d.z, m[1]*d.x + m[5]*d.y + m[9]*d.z, m[2]*d.x + m[6]*d.y + m[10]*d.z}; }
inline V3 inv_rot_dir(const Mat4& m, const V3& d) noexcept { return {m[0]*d.x + m[1]*d.y + m[2]*d.z, m[4]*d.x + m[5]*d.y + m[6]*d.z, m[8]*d.x + m[9]*d.y + m[10]*d.z}; }
inline std::array<float, 3> rot_mat_to_euler_xyz_deg(const Mat4& r) noexcept {
  const float ry = std::asin(clampf(0.0f - r[2], -1.0f, 1.0f)), cy = std::cos(ry);
  const float rx = (std::fabs(cy) > 1e-4f) ? std::atan2(r[6], r[10]) : std::atan2(0.0f - r[9], r[5]);
  return {rx * kRad2Deg, ry * kRad2Deg, ((std::fabs(cy) > 1e-4f) ? std::atan2(r[1], r[0]) : 0.0f) * kRad2Deg};
}
inline std::array<float, 3> local_euler_from_parent_and_world(const Mat4& pm, const V3& c0, const V3& c1, const V3& c2) noexcept {
  const V3 l0 = inv_rot_dir(pm, c0), l1 = inv_rot_dir(pm, c1), l2 = inv_rot_dir(pm, c2);
  return rot_mat_to_euler_xyz_deg({l0.x, l0.y, l0.z, 0.0f, l1.x, l1.y, l1.z, 0.0f, l2.x, l2.y, l2.z, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f});
}
inline Mat4 mat4_from_cols(const V3& c0, const V3& c1, const V3& c2) noexcept { return {c0.x, c0.y, c0.z, 0.0f, c1.x, c1.y, c1.z, 0.0f, c2.x, c2.y, c2.z, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}; }
inline Mat4 mat3_mul_rt(const Mat4& a, const Mat4& b) noexcept {
  Mat4 o{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
  for (int c = 0; c < 3; ++c) for (int r = 0; r < 3; ++r) {
    float s = 0.0f; for (int k = 0; k < 3; ++k) s += a[static_cast<size_t>(k * 4 + r)] * b[static_cast<size_t>(k * 4 + c)];
    o[static_cast<size_t>(c * 4 + r)] = s;
  }
  return o;
}
inline V3 rotate_around_y(const V3& v, float deg) noexcept { const float r = deg * kDeg2Rad, c = std::cos(r), s = std::sin(r); return {v.x * c + v.z * s, v.y, (0.0f - v.x) * s + v.z * c}; }
inline float seg_seg_distance(const V3& p0, const V3& p1, const V3& q0, const V3& q1,
                              V3* out_pa = nullptr, V3* out_pb = nullptr) noexcept {
  const V3 d1 = sub3(p1, p0), d2 = sub3(q1, q0), r = sub3(p0, q0);
  const float a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r);
  float s = 0.0f, t = 0.0f;
  if (a <= 1e-10f && e <= 1e-10f) { if (out_pa) *out_pa = p0; if (out_pb) *out_pb = q0; return len3(sub3(p0, q0)); }
  if (a <= 1e-10f) { t = clampf(f / e, 0.0f, 1.0f); }
  else {
    const float c = dot3(d1, r);
    if (e <= 1e-10f) { s = clampf((0.0f - c) / a, 0.0f, 1.0f); }
    else {
      const float b = dot3(d1, d2), den = a * e - b * b;
      s = (den > 1e-10f) ? clampf((b * f - c * e) / den, 0.0f, 1.0f) : 0.0f;
      t = (b * s + f) / e;
      if (t < 0.0f) { t = 0.0f; s = clampf((0.0f - c) / a, 0.0f, 1.0f); }
      else if (t > 1.0f) { t = 1.0f; s = clampf((b - c) / a, 0.0f, 1.0f); }
    }
  }
  const V3 pa = add3(p0, mul3(d1, s)), pb = add3(q0, mul3(d2, t));
  if (out_pa) { *out_pa = pa; }
  if (out_pb) { *out_pb = pb; }
  return len3(sub3(pa, pb));
}

}  // namespace foot_ground_detail

/// Extracts exact plantar tripod landmarks (calcaneus, MTH1, MTH5, heel_back, toe_tip) from rest `Skin_Feet`
/// (with deterministic anatomical fallback from ankle mortise when `Skin_Feet` is absent in unit tests).
[[nodiscard]] inline FootPlantarLandmarks extract_foot_plantar_landmarks(
    const anatomy::ProceduralSkeleton* rest_skel, const anatomy::SkeletonRig& rig, bool is_left) noexcept {
  using namespace foot_ground_detail;
  FootPlantarLandmarks lm{};
  const size_t j_foot = is_left ? 18u : 19u;
  const float sgn = is_left ? 1.0f : -1.0f;
  const V3 pa = to_v3(rig.joints[j_foot].pivot);
  const anatomy::ProceduralBoneMesh* feet = nullptr;
  if (rest_skel != nullptr)
    for (const auto& p : rest_skel->parts) if (p.name == "Skin_Feet" && p.positions.size() >= 96u) { feet = &p; break; }
  if (feet != nullptr) {
    const size_t nv = feet->positions.size() / 3u;
    std::vector<V3> fpts;
    fpts.reserve(nv / 2u);
    float min_y = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      const float x = feet->positions[i * 3u], y = feet->positions[i * 3u + 1u], z = feet->positions[i * 3u + 2u];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
      if ((is_left ? (x <= 0.010f) : (x >= -0.010f)) || y > pa.y - 0.018f) continue;
      min_y = std::min(min_y, y);
      fpts.push_back({x, y, z});
    }
    if (fpts.size() >= 24u) {
      float z0 = 1e9f, z1 = -1e9f, x_med = 1e9f, x_lat = -1e9f;
      for (const V3& q : fpts) {
        if (q.y <= min_y + 0.022f) {
          z0 = std::min(z0, q.z); z1 = std::max(z1, q.z);
          x_med = std::min(x_med, q.x * sgn); x_lat = std::max(x_lat, q.x * sgn);
        }
      }
      const float lz = z1 - z0, wx = x_lat - x_med;
      if (lz > 0.10f && wx > 0.03f) {
        auto avg_zone = [&](float uz0, float uz1, float ux0, float ux1, const V3& fb) -> V3 {
          float best_y = 1e9f;
          for (const V3& q : fpts) {
            const float uz = (q.z - z0) / lz, ux = (q.x * sgn - x_med) / wx;
            if (uz >= uz0 && uz <= uz1 && ux >= ux0 && ux <= ux1) best_y = std::min(best_y, q.y);
          }
          if (best_y > 1e8f) return fb;
          V3 s{}; size_t cnt = 0u;
          for (const V3& q : fpts) {
            const float uz = (q.z - z0) / lz, ux = (q.x * sgn - x_med) / wx;
            if (uz >= uz0 && uz <= uz1 && ux >= ux0 && ux <= ux1 && q.y <= best_y + 0.0045f) { s = add3(s, q); ++cnt; }
          }
          return (cnt > 0u) ? mul3(s, 1.0f / static_cast<float>(cnt)) : fb;
        };
        const V3 calc = avg_zone(0.05f, 0.24f, 0.18f, 0.82f, {pa.x, min_y, z0 + 0.14f * lz});
        const V3 m1 = avg_zone(0.64f, 0.80f, 0.00f, 0.42f, {sgn * (x_med + 0.22f * wx), min_y, z0 + 0.72f * lz});
        const V3 m5 = avg_zone(0.56f, 0.74f, 0.58f, 1.00f, {sgn * (x_med + 0.82f * wx), min_y, z0 + 0.65f * lz});
        const V3 hb = avg_zone(0.00f, 0.08f, 0.22f, 0.78f, {calc.x, min_y, z0 + 0.006f});
        const V3 tt = avg_zone(0.90f, 1.00f, 0.05f, 0.65f, {m1.x, min_y, z1 - 0.004f});
        V3 up = is_left ? cross3(sub3(m5, calc), sub3(m1, calc)) : cross3(sub3(m1, calc), sub3(m5, calc));
        if (up.y < 0.0f) up = mul3(up, -1.0f);
        up = norm3(up, {0.0f, 1.0f, 0.0f});
        const V3 raw_f = sub3(mul3(add3(m1, m5), 0.5f), calc);
        // Project all 5 plantar contact points cleanly onto the coplanar tripod sole plane at true lowest skin y (`min_y`)
        // so level ankle grounding (`pitch=0, roll=0`) yields <= 0.1 mm vertical spread across calcaneus, MTH1/5, heel & toe!
        auto project_to_sole = [&](const V3& q) noexcept -> V3 { return sub3(q, mul3(up, dot3(sub3(q, calc), up))); };
        const V3 hb_p = project_to_sole({hb.x, calc.y, z0 + 0.005f});
        const V3 tt_p = project_to_sole({tt.x, calc.y, z1 - 0.004f});
        const float plane_drop = std::max(0.0f, std::min({calc.y, m1.y, m5.y, hb_p.y, tt_p.y}) - min_y);
        const V3 shift = mul3(up, 0.0f - plane_drop);
        lm.valid = true;
        lm.calcaneus = to_a3(add3(calc, shift)); lm.mth1 = to_a3(add3(m1, shift)); lm.mth5 = to_a3(add3(m5, shift));
        lm.heel_back = to_a3(add3(hb_p, shift)); lm.toe_tip = to_a3(add3(tt_p, shift));
        lm.sole_up = to_a3(up);
        lm.sole_fwd = to_a3(norm3(sub3(raw_f, mul3(up, dot3(raw_f, up))), {0.0f, 0.0f, 1.0f}));
        lm.sole_min_y_m = min_y;
        return lm;
      }
    }
  }
  const float hs = clampf((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.355f, 0.75f, 1.30f);
  const float sy = std::max(0.0f, pa.y - 0.074f * hs);
  lm.valid = true;
  lm.calcaneus = {pa.x, sy, pa.z - 0.036f * hs};
  lm.mth1 = {pa.x - sgn * 0.022f * hs, sy, pa.z + 0.120f * hs};
  lm.mth5 = {pa.x + sgn * 0.044f * hs, sy, pa.z + 0.102f * hs};
  lm.heel_back = {pa.x, sy, pa.z - 0.056f * hs};
  lm.toe_tip = {pa.x - sgn * 0.008f * hs, sy, pa.z + 0.172f * hs};
  lm.sole_up = {0.0f, 1.0f, 0.0f}; lm.sole_fwd = {0.0f, 0.0f, 1.0f}; lm.sole_min_y_m = sy;
  return lm;
}

/// Evaluates exact 18-segment De Leva (1996) / Winter / Dempster CoM from FK rig matrices.
[[nodiscard]] inline std::array<float, 3> evaluate_de_leva_com_point(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 16>, anatomy::kRigJointCount>& m,
    const Spine24Solution& sp,
    bs::BiologicalSex sex = bs::BiologicalSex::Female) noexcept {
  std::array<std::array<float, 3>, 24> sp_piv{};
  std::array<std::array<float, 16>, 24> sp_mat{};
  for (size_t k = 0u; k < 24u; ++k) {
    sp_piv[k] = sp.segments[k].rest_pivot_m;
    sp_mat[k] = sp.segments[k].world_mat;
  }
  std::array<SegmentMassState, kEquilibriumSegmentCount> segs{};
  float f_sum = 1.0f;
  return compute_18_segment_com_from_mats(rig, m, sp_piv, sp_mat, sex, 62.0f, segs, f_sum);
}

/// Evaluates plantar geometry & support-region containment for one foot under current FK matrix `m_foot`.
[[nodiscard]] inline FootGroundingSideReport evaluate_foot_grounding_side(
    const FootPlantarLandmarks& lm, const std::array<float, 16>& m_foot,
    const FootSupportConstraint& c, float y_shift_m, const std::array<float, 2>& xz_shift_m) noexcept {
  using namespace foot_ground_detail;
  FootGroundingSideReport r{};
  r.enabled = c.enabled;
  auto xf = [&](const std::array<float, 3>& p) -> V3 {
    V3 w = xform_pt(m_foot, to_v3(p));
    w.x += xz_shift_m[0]; w.y += y_shift_m; w.z += xz_shift_m[1];
    return w;
  };
  const V3 calc = xf(lm.calcaneus), m1 = xf(lm.mth1), m5 = xf(lm.mth5), hb = xf(lm.heel_back), tt = xf(lm.toe_tip);
  const V3 ball = mul3(add3(m1, m5), 0.5f);
  r.calcaneus_pos_m = to_a3(calc); r.mth1_pos_m = to_a3(m1); r.mth5_pos_m = to_a3(m5);
  r.heel_back_pos_m = to_a3(hb); r.toe_tip_pos_m = to_a3(tt);

  const float dl = std::max(1e-4f, std::hypot(ball.x - calc.x, ball.z - calc.z));
  const float dw = std::max(1e-4f, std::hypot(m5.x - m1.x, m5.z - m1.z));
  r.sole_pitch_deg = std::atan2(ball.y - calc.y, dl) * kRad2Deg;
  r.sole_roll_deg = std::atan2(m5.y - m1.y, dw) * kRad2Deg;
  r.sole_tilt_deg = std::acos(clampf(norm3(xform_dir(m_foot, to_v3(lm.sole_up)), {0.0f, 1.0f, 0.0f}).y, -1.0f, 1.0f)) * kRad2Deg;
  const float min_contact_y = std::min({calc.y, m1.y, m5.y, hb.y, tt.y});
  const float max_contact_y = std::max({calc.y, m1.y, m5.y, hb.y, tt.y});
  r.sole_y_m = min_contact_y;
  r.heel_y_error_mm = (calc.y - c.y_target_m) * 1000.0f;
  r.toe_y_error_mm = (ball.y - c.y_target_m) * 1000.0f;
  r.toe_tip_y_error_mm = (tt.y - c.y_target_m) * 1000.0f;
  r.max_contact_y_spread_mm = (max_contact_y - min_contact_y) * 1000.0f;
  r.sole_y_error_mm = std::max(std::fabs(min_contact_y - c.y_target_m), std::fabs(max_contact_y - c.y_target_m)) * 1000.0f;
  r.grounded = c.enabled && (r.sole_y_error_mm <= 0.55f) && (std::fabs(r.sole_pitch_deg) <= 0.5f) && (std::fabs(r.sole_roll_deg) <= 0.5f);

  if (!c.enabled || c.footprint_kind == SupportFootprintKind::UnboundedPlane) {
    r.in_support = true; r.support_edge_margin_mm = 100.0f;
    return r;
  }
  const std::array<V3, 5> pts{{calc, m1, m5, hb, tt}};
  if (c.footprint_kind == SupportFootprintKind::AxisAlignedBox) {
    float min_m = 1e9f;
    for (const V3& q : pts) min_m = std::min({min_m, q.x - c.x_min_m, c.x_max_m - q.x, q.z - c.z_min_m, c.z_max_m - q.z});
    r.support_edge_margin_mm = min_m * 1000.0f; r.in_support = (min_m >= -0.002f);
    return r;
  }
  const float cx = c.ring_center_xz_m[0], cz = c.ring_center_xz_m[1];
  const float orx = std::max(0.05f, c.ring_outer_rx_m), orz = std::max(0.05f, c.ring_outer_rz_m);
  const float irx = std::max(0.03f, c.ring_inner_rx_m), irz = std::max(0.03f, c.ring_inner_rz_m);
  float max_ro = 0.0f, min_ri = 1e9f;
  for (const V3& q : pts) max_ro = std::max(max_ro, std::hypot((q.x - cx) / orx, (q.z - cz) / orz));
  for (const V3& q : {calc, ball, m5}) min_ri = std::min(min_ri, std::hypot((q.x - cx) / irx, (q.z - cz) / irz));
  r.max_ring_outer_r = max_ro; r.min_ring_inner_r = min_ri;
  r.support_edge_margin_mm = std::min((1.0f - max_ro) * std::min(orx, orz), (min_ri - 0.94f) * std::min(irx, irz)) * 1000.0f;
  r.in_support = (max_ro <= 1.005f) && (min_ri >= 0.94f);
  return r;
}

/// Analytically solves exact flush ankle pitch/roll/yaw, bilateral height equalization,
/// support-polygon containment (including toilet rim arcs), and De Leva CoM telemetry.
[[nodiscard]] inline FootGroundingReport solve_automatic_foot_grounding(
    const anatomy::ProceduralSkeleton* rest_skel,
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg,
    const FootSupportConstraint& left_c,
    const FootSupportConstraint& right_c,
    const BodyGenome* genome_opt = nullptr) noexcept {
  using namespace foot_ground_detail;
  const FootPlantarLandmarks lm_l = extract_foot_plantar_landmarks(rest_skel, rig, true);
  const FootPlantarLandmarks lm_r = extract_foot_plantar_landmarks(rest_skel, rig, false);
  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};

  auto solve_ankle = [&](bool is_left, const FootPlantarLandmarks& lm, const FootSupportConstraint& c) {
    if (!c.enabled) return;
    const size_t j_h = is_left ? 14u : 15u, j_k = is_left ? 16u : 17u, j_f = is_left ? 18u : 19u;
    const V3 hip_p = xform_pt(mats[j_h], to_v3(rig.joints[j_h].pivot));
    const V3 kn_p = xform_pt(mats[j_k], to_v3(rig.joints[j_k].pivot));
    const V3 sf = xform_dir(mats[j_k], {0.0f, 0.0f, 1.0f});
    V3 f_des{0.0f, 0.0f, 1.0f};
    if (c.align_yaw_to_shin) {
      const V3 sf_xz = norm3({sf.x, 0.0f, sf.z}, {0.0f, 0.0f, 1.0f});
      const V3 th_xz{kn_p.x - hip_p.x, 0.0f, kn_p.z - hip_p.z};
      if (len3(th_xz) > 0.06f) {
        const V3 tf = norm3(th_xz, sf_xz);
        f_des = (dot3(sf_xz, tf) > 0.15f) ? norm3(add3(mul3(sf_xz, 0.65f), mul3(tf, 0.35f)), sf_xz) : sf_xz;
      } else {
        f_des = sf_xz;
      }
      if (std::fabs(c.yaw_offset_deg) > 1e-4f) f_des = rotate_around_y(f_des, c.yaw_offset_deg);
    } else {
      f_des = rotate_around_y({0.0f, 0.0f, 1.0f}, c.fixed_yaw_deg);
    }
    const auto solve_for_fwd = [&](const V3& fd_in) -> std::array<float, 3> {
      const V3 fd = norm3({fd_in.x, 0.0f, fd_in.z}, {0.0f, 0.0f, 1.0f});
      const V3 t_up{0.0f, 1.0f, 0.0f}, t_left = norm3(cross3(t_up, fd), {1.0f, 0.0f, 0.0f});
      const V3 r_up = to_v3(lm.sole_up), r_fwd = to_v3(lm.sole_fwd);
      const V3 r_left = norm3(cross3(r_up, r_fwd), {1.0f, 0.0f, 0.0f});
      const Mat4 r_w = mat3_mul_rt(mat4_from_cols(t_left, t_up, fd), mat4_from_cols(r_left, r_up, r_fwd));
      return local_euler_from_parent_and_world(
          mats[j_k], {r_w[0], r_w[1], r_w[2]}, {r_w[4], r_w[5], r_w[6]}, {r_w[8], r_w[9], r_w[10]});
    };
    auto loc = solve_for_fwd(f_des);
    // If yaw/roll hits ankle ROM limits under wide hip external rotation, blend yaw gently toward shin
    // so the plantar sole remains strictly level (0.0 deg pitch/roll, zero floating toes or sunk heels!).
    if (c.align_yaw_to_shin && (std::fabs(loc[1]) > 46.0f || std::fabs(loc[2]) > 40.0f)) {
      const V3 sf_xz = norm3({sf.x, 0.0f, sf.z}, f_des);
      for (int k = 1; k <= 4; ++k) {
        const float w = 0.25f * static_cast<float>(k);
        const auto cand = solve_for_fwd(add3(mul3(f_des, 1.0f - w), mul3(sf_xz, w)));
        if (std::max(std::fabs(cand[1]) - 46.0f, std::fabs(cand[2]) - 40.0f) <
            std::max(std::fabs(loc[1]) - 46.0f, std::fabs(loc[2]) - 40.0f)) {
          loc = cand;
        }
      }
    }
    joint_euler_deg[j_f] = {clampf(loc[0], -58.0f, 68.0f), clampf(loc[1], -48.0f, 48.0f), clampf(loc[2], -42.0f, 42.0f)};
  };

  auto refresh_fk = [&]() {
    compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
    solve_ankle(true, lm_l, left_c);
    solve_ankle(false, lm_r, right_c);
    compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
  };

  // 1. Elliptical-ring-arc stance containment (e.g. ToiletRimPerchSquat): center both feet securely on rim width.
  if (left_c.enabled && right_c.enabled &&
      left_c.footprint_kind == SupportFootprintKind::EllipticalRingArc &&
      right_c.footprint_kind == SupportFootprintKind::EllipticalRingArc) {
    const float target_mid_x = 0.5f * (left_c.ring_inner_rx_m + left_c.ring_outer_rx_m) - 0.015f;
    for (int it = 0; it < 14; ++it) {
      refresh_fk();
      const V3 cl = xform_pt(mats[18], to_v3(lm_l.calcaneus));
      const V3 bl = mul3(add3(xform_pt(mats[18], to_v3(lm_l.mth1)), xform_pt(mats[18], to_v3(lm_l.mth5))), 0.5f);
      const float err_x = target_mid_x - 0.5f * (cl.x + bl.x);
      if (std::fabs(err_x) < 0.0015f) break;
      const float d_abd = clampf(err_x * 95.0f, -4.0f, 4.0f);
      joint_euler_deg[14][2] = clampf(joint_euler_deg[14][2] + d_abd, 0.0f, 22.0f);
      joint_euler_deg[15][2] = clampf(joint_euler_deg[15][2] - d_abd, -22.0f, 0.0f);
    }
  }
  refresh_fk();

  // 2. Bilateral vertical sole height equalization across ALL 5 plantar contact points (|y_L - y_R| <= 0.3 mm).
  auto side_min_y = [&](size_t jf, const FootPlantarLandmarks& lm) noexcept -> float {
    return std::min({xform_pt(mats[jf], to_v3(lm.calcaneus)).y, xform_pt(mats[jf], to_v3(lm.mth1)).y,
                     xform_pt(mats[jf], to_v3(lm.mth5)).y, xform_pt(mats[jf], to_v3(lm.heel_back)).y,
                     xform_pt(mats[jf], to_v3(lm.toe_tip)).y});
  };
  if (left_c.enabled && right_c.enabled) {
    for (int it = 0; it < 12; ++it) {
      const float yl = side_min_y(18u, lm_l) - left_c.y_target_m;
      const float yr = side_min_y(19u, lm_r) - right_c.y_target_m;
      if (std::fabs(yl - yr) <= 0.00025f) break;
      const size_t j_k = (yl > yr) ? 16u : 17u, j_h = (yl > yr) ? 14u : 15u;
      const float sd = clampf(std::fabs(yl - yr) * 140.0f, 0.15f, 5.0f);
      joint_euler_deg[j_k][0] = clampf(joint_euler_deg[j_k][0] - sd, 0.0f, 145.0f);
      joint_euler_deg[j_h][0] = clampf(joint_euler_deg[j_h][0] + sd * 0.45f, -140.0f, 25.0f);
      refresh_fk();
    }
  }

  // 3. Recommended Y shift + optional XZ shift for EllipticalRingArc support containment.
  FootGroundingReport rep{};
  float y_ref = 0.0f;
  if (left_c.enabled && right_c.enabled) y_ref = 0.5f * ((left_c.y_target_m - side_min_y(18u, lm_l)) + (right_c.y_target_m - side_min_y(19u, lm_r)));
  else if (left_c.enabled) y_ref = left_c.y_target_m - side_min_y(18u, lm_l);
  else if (right_c.enabled) y_ref = right_c.y_target_m - side_min_y(19u, lm_r);
  rep.recommended_y_shift_m = y_ref;

  std::array<float, 2> xz_shift{0.0f, 0.0f};
  if (left_c.enabled && right_c.enabled && left_c.footprint_kind == SupportFootprintKind::EllipticalRingArc) {
    const V3 hbl = xform_pt(mats[18], to_v3(lm_l.heel_back)), ttl = xform_pt(mats[18], to_v3(lm_l.toe_tip));
    const V3 hbr = xform_pt(mats[19], to_v3(lm_r.heel_back)), ttr = xform_pt(mats[19], to_v3(lm_r.toe_tip));
    xz_shift = {left_c.ring_center_xz_m[0] - 0.25f * (hbl.x + ttl.x + hbr.x + ttr.x),
                left_c.ring_center_xz_m[1] - 0.25f * (hbl.z + ttl.z + hbr.z + ttr.z)};
  }
  rep.recommended_xz_shift_m = xz_shift;

  rep.left = evaluate_foot_grounding_side(lm_l, mats[18], left_c, y_ref, xz_shift);
  rep.right = evaluate_foot_grounding_side(lm_r, mats[19], right_c, y_ref, xz_shift);
  rep.max_sole_pitch_deg = std::max(left_c.enabled ? std::fabs(rep.left.sole_pitch_deg) : 0.0f, right_c.enabled ? std::fabs(rep.right.sole_pitch_deg) : 0.0f);
  rep.max_sole_roll_deg = std::max(left_c.enabled ? std::fabs(rep.left.sole_roll_deg) : 0.0f, right_c.enabled ? std::fabs(rep.right.sole_roll_deg) : 0.0f);
  rep.max_y_error_mm = std::max(left_c.enabled ? rep.left.sole_y_error_mm : 0.0f, right_c.enabled ? rep.right.sole_y_error_mm : 0.0f);
  rep.all_feet_in_support = (!left_c.enabled || rep.left.in_support) && (!right_c.enabled || rep.right.in_support);

  // 4. Exact 18-segment De Leva/Winter CoM, exact 2D convex-hull support polygon & static equilibrium proof.
  std::array<Mat4, anatomy::kRigJointCount> mats_shifted{};
  Spine24Solution sp_shifted{};
  compute_full_rig_and_spine_matrices(
      rig, joint_euler_deg, root_rot_deg, {xz_shift[0], y_ref, xz_shift[1]}, mats_shifted, sp_shifted, genome_opt);
  std::array<std::array<float, 3>, 24> sp_piv{};
  std::array<std::array<float, 16>, 24> sp_mat{};
  for (size_t k = 0u; k < 24u; ++k) {
    sp_piv[k] = sp_shifted.segments[k].rest_pivot_m;
    sp_mat[k] = sp_shifted.segments[k].world_mat;
  }
  auto to_eq_lm = [](const FootPlantarLandmarks& flm) noexcept -> EquilibriumFootLandmarks {
    return {flm.calcaneus, flm.mth1, flm.mth5, flm.heel_back, flm.toe_tip, flm.sole_up, flm.sole_fwd};
  };
  EquilibriumPostureSpec eq_spec{};
  eq_spec.sex = (genome_opt != nullptr) ? genome_opt->sex : bs::BiologicalSex::Female;
  eq_spec.age_years = (genome_opt != nullptr) ? static_cast<float>(genome_opt->age_years) : 28.0f;
  eq_spec.stature_m = (genome_opt != nullptr && genome_opt->height_m > 1.0)
                          ? static_cast<float>(genome_opt->height_m)
                          : 1.68f;
  const float est_bmi = (genome_opt != nullptr)
                            ? clampf(21.2f + 16.0f * (static_cast<float>(genome_opt->metabolic.body_fat_fraction) - 0.22f) +
                                     0.75f * (static_cast<float>(genome_opt->metabolic.skeletal_muscle_mass_index) - 7.5f),
                                     16.5f, 42.0f)
                            : 22.0f;
  eq_spec.body_mass_kg = clampf(est_bmi * eq_spec.stature_m * eq_spec.stature_m, 42.0f, 145.0f);
  eq_spec.foot_support_y_m = left_c.enabled ? left_c.y_target_m : right_c.y_target_m;
  eq_spec.perched_on_rim = (left_c.footprint_kind == SupportFootprintKind::EllipticalRingArc) ||
                           (right_c.footprint_kind == SupportFootprintKind::EllipticalRingArc);
  eq_spec.seated_on_rim = left_c.include_ischial_seat || right_c.include_ischial_seat;
  eq_spec.seat_load_fraction_01 = std::max(left_c.seat_load_fraction_01, right_c.seat_load_fraction_01);
  eq_spec.seat_height_m = left_c.seat_height_m;
  eq_spec.bowl_center_xz_m = left_c.ring_center_xz_m;
  eq_spec.seat_outer_rx_m = left_c.ring_outer_rx_m;
  eq_spec.seat_outer_rz_m = left_c.ring_outer_rz_m;
  eq_spec.seat_inner_rx_m = left_c.ring_inner_rx_m;
  eq_spec.seat_inner_rz_m = left_c.ring_inner_rz_m;

  rep.equilibrium_proof = evaluate_posture_equilibrium_from_mats(
      rig, mats_shifted, sp_piv, sp_mat, to_eq_lm(lm_l), to_eq_lm(lm_r), eq_spec,
      {xz_shift[0], y_ref, xz_shift[1]});

  rep.com.com_pos_m = rep.equilibrium_proof.com_world_m;
  rep.com.includes_ischial_seat = eq_spec.seated_on_rim;
  rep.com.support_x_bounds_m = {rep.equilibrium_proof.support_polygon.min_x_m,
                                rep.equilibrium_proof.support_polygon.max_x_m};
  rep.com.support_z_bounds_m = {rep.equilibrium_proof.support_polygon.min_z_m,
                                rep.equilibrium_proof.support_polygon.max_z_m};
  rep.com.heel_margin_mm = rep.equilibrium_proof.posterior_margin_cm * 10.0f;
  rep.com.toe_margin_mm = rep.equilibrium_proof.anterior_margin_cm * 10.0f;
  rep.com.lateral_margin_mm = rep.equilibrium_proof.lateral_margin_cm * 10.0f;
  rep.com.convex_polygon_margin_mm = rep.equilibrium_proof.stability_margin_cm * 10.0f;
  rep.com.min_margin_mm = rep.com.convex_polygon_margin_mm;
  rep.com.in_support_polygon = rep.equilibrium_proof.com_inside_support;
  return rep;
}

/// Closed-loop De Leva CoM balance solver: adjusts forward trunk pitch (root/lumbar/thorax) and shin
/// dorsiflexion/knee track within physiological ROM until `CoM_z` sits cleanly inside the plantar polygon!
[[nodiscard]] inline FootGroundingReport solve_com_balanced_posture(
    const anatomy::ProceduralSkeleton* rest_skel, const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg, std::array<float, 3>& root_rot_deg,
    const FootSupportConstraint& left_c, const FootSupportConstraint& right_c,
    float target_z_frac_01 = 0.48f, float max_trunk_pitch_deg = 54.0f, const BodyGenome* genome_opt = nullptr,
    float max_shin_deg = 36.0f) noexcept {
  using namespace foot_ground_detail;
  const float zf = clampf(target_z_frac_01, 0.28f, 0.72f);
  FootGroundingReport rep = solve_automatic_foot_grounding(rest_skel, rig, joint_euler_deg, root_rot_deg, left_c, right_c, genome_opt);
  for (int it = 0; it < 18; ++it) {
    const float sz0 = rep.com.support_z_bounds_m[0], sz1 = rep.com.support_z_bounds_m[1];
    if (sz1 <= sz0 + 0.04f) break;
    const float err_z = (sz0 + (sz1 - sz0) * zf) - rep.com.com_pos_m[2];
    if (std::fabs(err_z) <= 0.004f && rep.com.convex_polygon_margin_mm >= 18.0f &&
        rep.com.heel_margin_mm >= 18.0f && rep.com.toe_margin_mm >= 18.0f) break;
    const float tot = root_rot_deg[0] + joint_euler_deg[1][0] + joint_euler_deg[2][0];
    const float dp = clampf(tot + clampf(err_z * 145.0f, -6.5f, 6.5f), -6.0f, max_trunk_pitch_deg) - tot;
    const float dr = dp * 0.42f;
    root_rot_deg[0] = clampf(root_rot_deg[0] + dr, -12.0f, 36.0f);
    joint_euler_deg[1][0] = clampf(joint_euler_deg[1][0] + dp * 0.34f, -12.0f, 28.0f);
    joint_euler_deg[2][0] = clampf(joint_euler_deg[2][0] + dp * 0.24f, -10.0f, 24.0f);
    joint_euler_deg[3][0] = clampf(joint_euler_deg[3][0] - dp * 0.38f, -34.0f, 18.0f);
    joint_euler_deg[4][0] = clampf(joint_euler_deg[4][0] - dp * 0.22f, -20.0f, 14.0f);
    const float d_hip = 0.0f - dr;
    joint_euler_deg[14][0] = clampf(joint_euler_deg[14][0] + d_hip, -134.0f, 15.0f);
    joint_euler_deg[15][0] = clampf(joint_euler_deg[15][0] + d_hip, -134.0f, 15.0f);
    const float shin_cur = root_rot_deg[0] + joint_euler_deg[14][0] + joint_euler_deg[16][0];
    const float d_knee = clampf(shin_cur + clampf(err_z * 92.0f, -4.5f, 4.5f), -6.0f, max_shin_deg) - shin_cur;
    joint_euler_deg[16][0] = clampf(joint_euler_deg[16][0] + d_knee, 2.0f, 142.0f);
    joint_euler_deg[17][0] = clampf(joint_euler_deg[17][0] + d_knee, 2.0f, 142.0f);
    rep = solve_automatic_foot_grounding(rest_skel, rig, joint_euler_deg, root_rot_deg, left_c, right_c, genome_opt);
  }
  return rep;
}

/// Audits and resolves arm-to-thigh/knee/shin capsule collisions so forearms/elbows NEVER clip knees/thighs!
[[nodiscard]] inline ArmLegClearanceReport solve_arm_leg_capsule_clearance(
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg,
    float min_target_mm = 8.0f,
    bool skip_left_hand = false,
    bool skip_right_hand = false,
    const BodyGenome* genome_opt = nullptr) noexcept {
  using namespace foot_ground_detail;
  ArmLegClearanceReport rep{};
  const float hs = clampf((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.355f, 0.75f, 1.30f);
  const float r_th = 0.062f * hs, r_kn = 0.056f * hs, r_sh = 0.044f * hs;
  const float r_ua = 0.036f * hs, r_fa = 0.030f * hs, r_ha = 0.022f * hs;
  const float margin_m = clampf(min_target_mm * 0.001f, 0.002f, 0.030f);
  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  std::array<V3, anatomy::kRigJointCount> pw{};

  auto measure = [&](bool apply_push) -> bool {
    compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
    for (size_t j = 0u; j < anatomy::kRigJointCount; ++j) pw[j] = xform_pt(mats[j], to_v3(rig.joints[j].pivot));
    bool any_hit = false;
    rep.max_penetration_mm = 0.0f; rep.min_clearance_mm = 500.0f;
    struct Cap { V3 a, b; float r; };
    const std::array<Cap, 6> legs{{{pw[14], pw[16], r_th}, {pw[15], pw[17], r_th},
                                   {pw[16], pw[16], r_kn}, {pw[17], pw[17], r_kn},
                                   {pw[16], pw[18], r_sh}, {pw[17], pw[19], r_sh}}};
    for (int side = 0; side < 2; ++side) {
      const size_t j_par = (side == 0) ? 6u : 7u;
      const size_t j_ua = (side == 0) ? 8u : 9u, j_el = (side == 0) ? 10u : 11u, j_wr = (side == 0) ? 12u : 13u;
      const float sgn = (side == 0) ? 1.0f : -1.0f;
      const bool skip_h = (side == 0) ? skip_left_hand : skip_right_hand;
      const V3 p_sh = pw[j_ua], p_el = pw[j_el], p_wr = pw[j_wr];
      const V3 p_ht = add3(p_wr, xform_dir(mats[j_wr], {0.0f, -0.145f * hs, 0.0f}));
      const V3 x_ax = norm3(xform_dir(mats[j_ua], {1.0f, 0.0f, 0.0f}), {1.0f, 0.0f, 0.0f});
      const V3 y_ax = norm3(xform_dir(mats[j_ua], {0.0f, 1.0f, 0.0f}), {0.0f, 1.0f, 0.0f});
      const V3 z_ax = norm3(xform_dir(mats[j_par], {0.0f, 0.0f, 1.0f}), {0.0f, 0.0f, 1.0f});
      const V3 el_x = norm3(xform_dir(mats[j_el], {1.0f, 0.0f, 0.0f}), {1.0f, 0.0f, 0.0f});
      struct ACap { V3 a, b; float r; bool dist, act; };
      const std::array<ACap, 3> segs{{{add3(p_sh, mul3(sub3(p_el, p_sh), 0.20f)), p_el, r_ua, false, true},
                                      {p_el, p_wr, r_fa, true, true},
                                      {p_wr, p_ht, r_ha, true, !skip_h}}};
      for (const auto& sg : segs) {
        if (!sg.act) continue;
        for (const auto& lg : legs) {
          V3 pa{}, pb{};
          const float d = seg_seg_distance(sg.a, sg.b, lg.a, lg.b, &pa, &pb);
          const float clr = d - (sg.r + lg.r);
          rep.min_clearance_mm = std::min(rep.min_clearance_mm, clr * 1000.0f);
          if (clr < 0.0f) rep.max_penetration_mm = std::max(rep.max_penetration_mm, (0.0f - clr) * 1000.0f);
          if (apply_push && clr < margin_m) {
            V3 n_out = (d > 1e-5f) ? norm3(sub3(pa, pb), {0.0f, 1.0f, 0.0f}) : V3{sgn * 0.35f, 0.90f, 0.25f};
            if (n_out.y < -0.15f && pa.y < pb.y + 0.05f) n_out = norm3({n_out.x, 0.85f, n_out.z + 0.25f}, {0.0f, 1.0f, 0.0f});
            const V3 r_sh = sub3(pa, p_sh);
            const float jx = dot3(cross3(x_ax, r_sh), n_out), jy = dot3(cross3(y_ax, r_sh), n_out) * 0.55f;
            const float jz = dot3(cross3(z_ax, r_sh), n_out);
            const float je = sg.dist ? (dot3(cross3(el_x, sub3(pa, p_el)), n_out) * 0.72f) : 0.0f;
            const float sc = ((margin_m - clr) * 1.15f / std::max(0.008f, jx*jx + jy*jy + jz*jz + je*je)) * kRad2Deg;
            const float z_lo = (side == 0) ? -45.0f : -95.0f, z_hi = (side == 0) ? 95.0f : 45.0f;
            joint_euler_deg[j_ua][0] = clampf(joint_euler_deg[j_ua][0] + clampf(jx * sc, -12.0f, 12.0f), -145.0f, 45.0f);
            joint_euler_deg[j_ua][1] = clampf(joint_euler_deg[j_ua][1] + clampf(jy * sc, -10.0f, 10.0f), -75.0f, 75.0f);
            joint_euler_deg[j_ua][2] = clampf(joint_euler_deg[j_ua][2] + clampf(jz * sc, -12.0f, 12.0f), z_lo, z_hi);
            if (sg.dist) joint_euler_deg[j_el][0] = clampf(joint_euler_deg[j_el][0] + clampf(je * sc, -12.0f, 12.0f), -136.0f, -4.0f);
            any_hit = true;
          }
        }
      }
    }
    return any_hit;
  };
  for (uint32_t it = 0u; it < 28u; ++it) { rep.iterations_used = it + 1u; if (!measure(true)) break; }
  (void)measure(false);
  rep.cleared = (rep.max_penetration_mm <= 0.01f) && (rep.min_clearance_mm >= min_target_mm - 1.5f);
  return rep;
}

/// Closed-loop analytical + 6-DOF Jacobian-transpose Arm + Hand-Fingertip IK in exact `SkeletonRig` FK space.
[[nodiscard]] inline ArmFingertipIkReport solve_arm_fingertip_ik(
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg,
    bool is_left,
    const std::array<float, 3>& target_tip_m,
    const std::array<float, 3>& rest_tip_from_wrist_m,
    float elbow_outward_bias = 0.55f,
    const BodyGenome* genome_opt = nullptr) noexcept {
  using namespace foot_ground_detail;
  ArmFingertipIkReport out{};
  const size_t j_par = is_left ? 6u : 7u, j_ua = is_left ? 8u : 9u, j_el = is_left ? 10u : 11u, j_wr = is_left ? 12u : 13u;
  const float sgn = is_left ? 1.0f : -1.0f;
  const V3 p_sh_r = to_v3(rig.joints[j_ua].pivot), p_el_r = to_v3(rig.joints[j_el].pivot), p_wr_r = to_v3(rig.joints[j_wr].pivot);
  const V3 tip_r = add3(p_wr_r, to_v3(rest_tip_from_wrist_m)), tgt = to_v3(target_tip_m);
  const float l1 = std::max(0.18f, len3(sub3(p_el_r, p_sh_r))), l2 = std::max(0.16f, len3(sub3(p_wr_r, p_el_r)));
  // Stage 1: A-pose-exact 2-bone analytical seed (with mild physiological clavicle protraction/depression).
  joint_euler_deg[j_par] = {2.0f, sgn * -8.0f, sgn * -6.0f};
  joint_euler_deg[j_wr] = {-8.0f, 0.0f, sgn * 6.0f};
  const V3 yr = norm3(sub3(p_sh_r, p_el_r), {0.0f, 1.0f, 0.0f});
  const V3 xr = norm3(sub3({1.0f, 0.0f, 0.0f}, mul3(yr, yr.x)), {1.0f, 0.0f, 0.0f});
  const V3 zr = norm3(cross3(xr, yr), {0.0f, 0.0f, 1.0f});
  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
  {
    const V3 p_sh = xform_pt(mats[j_par], p_sh_r);
    const bool ant_tgt = (tgt.z > p_sh.z + 0.03f);
    const V3 wr_tgt = sub3(tgt, {sgn * -0.015f, -len3(to_v3(rest_tip_from_wrist_m)) * 0.85f, ant_tgt ? -0.045f : -0.02f});
    const V3 to_w = sub3(wr_tgt, p_sh);
    const float d = clampf(len3(to_w), std::fabs(l1 - l2) + 0.04f, (l1 + l2) * 0.99f);
    const V3 td = norm3(to_w, {0.0f, -1.0f, 0.0f});
    const V3 pole = norm3({sgn * elbow_outward_bias, -0.25f, ant_tgt ? 0.22f : -0.55f}, {sgn, 0.0f, 0.0f});
    V3 bn = sub3(pole, mul3(td, dot3(pole, td)));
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
    const float z_lo = is_left ? -75.0f : -110.0f, z_hi = is_left ? 110.0f : 75.0f;
    joint_euler_deg[j_ua] = {clampf(ue[0], -150.0f, 55.0f), clampf(ue[1], -85.0f, 85.0f), clampf(ue[2], z_lo, z_hi)};
    joint_euler_deg[j_el] = {0.0f - clampf(std::acos(clampf(dot3(u_des, v_des), -1.0f, 1.0f)) * kRad2Deg, 6.0f, 136.0f), 0.0f, 0.0f};
  }
  const float z_lo = is_left ? -75.0f : -110.0f, z_hi = is_left ? 110.0f : 75.0f;
  // Stage 2: Exact 6-DOF damped Jacobian-transpose refinement in full `SkeletonRig` FK space.
  for (int it = 0; it < 28; ++it) {
    compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
    const V3 p_tip = xform_pt(mats[j_wr], tip_r), err = sub3(tgt, p_tip);
    if (len3(err) <= 0.0012f) break;
    const V3 p_sh = xform_pt(mats[j_ua], p_sh_r), p_el = xform_pt(mats[j_el], p_el_r), p_wr = xform_pt(mats[j_wr], p_wr_r);
    const float rz_r = joint_euler_deg[j_ua][2] * kDeg2Rad;
    const std::array<V3, 7> ax{{norm3(xform_dir(mats[j_ua], {1, 0, 0})), norm3(xform_dir(mats[j_par], {-std::sin(rz_r), std::cos(rz_r), 0})),
        norm3(xform_dir(mats[j_par], {0, 0, 1})), norm3(xform_dir(mats[j_el], {1, 0, 0})), norm3(xform_dir(mats[j_el], {0, 1, 0})),
        norm3(xform_dir(mats[j_wr], {1, 0, 0})), norm3(xform_dir(mats[2], {0, 0, 1}))}};
    const std::array<V3, 7> pv{{p_sh, p_sh, p_sh, p_el, p_el, p_wr, xform_pt(mats[j_par], to_v3(rig.joints[j_par].pivot))}};
    const std::array<float, 7> w{{1.0f, 0.85f, 1.0f, 0.95f, 0.45f, 0.40f, 0.55f}};
    std::array<float, 7> g{}; V3 jg{};
    for (size_t k = 0u; k < 7u; ++k) {
      const V3 jk = mul3(cross3(ax[k], sub3(p_tip, pv[k])), w[k]);
      g[k] = dot3(jk, err);
      jg = add3(jg, mul3(jk, g[k]));
    }
    const float step = (dot3(err, jg) / std::max(1e-10f, dot3(jg, jg) + 0.002f * dot3(err, err))) * 0.85f * kRad2Deg;
    joint_euler_deg[j_ua][0] = clampf(joint_euler_deg[j_ua][0] + clampf(g[0] * step, -9.0f, 9.0f), -150.0f, 55.0f);
    joint_euler_deg[j_ua][1] = clampf(joint_euler_deg[j_ua][1] + clampf(g[1] * step, -9.0f, 9.0f), -85.0f, 85.0f);
    joint_euler_deg[j_ua][2] = clampf(joint_euler_deg[j_ua][2] + clampf(g[2] * step, -9.0f, 9.0f), z_lo, z_hi);
    joint_euler_deg[j_el][0] = clampf(joint_euler_deg[j_el][0] + clampf(g[3] * step, -9.0f, 9.0f), -138.0f, -4.0f);
    joint_euler_deg[j_el][1] = clampf(joint_euler_deg[j_el][1] + clampf(g[4] * step, -7.0f, 7.0f), -65.0f, 65.0f);
    joint_euler_deg[j_wr][0] = clampf(joint_euler_deg[j_wr][0] + clampf(g[5] * step, -6.0f, 6.0f), -35.0f, 35.0f);
    joint_euler_deg[j_par][2] = clampf(joint_euler_deg[j_par][2] + clampf(g[6] * step, -4.0f, 4.0f), is_left ? -18.0f : -10.0f, is_left ? 10.0f : 18.0f);
  }
  compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
  out.elbow_pos_m = to_a3(xform_pt(mats[j_el], p_el_r));
  out.wrist_pos_m = to_a3(xform_pt(mats[j_wr], p_wr_r));
  out.tip_pos_m = to_a3(xform_pt(mats[j_wr], tip_r));
  out.tip_error_mm = len3(sub3(to_v3(out.tip_pos_m), tgt)) * 1000.0f;
  out.solved = (out.tip_error_mm <= 8.0f);
  return out;
}

}  // namespace bs::physics
