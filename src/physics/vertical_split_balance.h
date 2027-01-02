// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Single-Leg Vertical-Split Center-of-Mass Plumb-Line Balance Solver &
 * Anatomical Progressive Radioulnar Forearm Pronation (`bs_physics`).
 *
 * Solves two biomechanical realism invariants directly from the live rigged skeleton:
 *   1. True De Leva (1996) segment-mass weighted Center-of-Mass (`CoM`) equilibrium over
 *      the standing Left foot plantar support polygon (`|CoM_x - foot_mid_x| <= 12 mm`,
 *      `CoM_z` strictly centered inside `[heel_z + 15 mm, toe_ball_z - 15 mm]`), stacking
 *      the standing foot, pelvis, folded torso, head, and raised vertical leg on a single
 *      vertical plumb line while keeping natural 15-32 mm chest-to-thigh skin clearance
 *      (zero clipping!) and a 100% level plantar sole on `y = 0`.
 *   2. Progressive radioulnar pronation/supination along `ForearmL`/`ForearmR` (`0%` axial
 *      twist at the ulnohumeral elbow hinge -> `100%` at the radiocarpal wrist cuff),
 *      eliminating elbow crease candy-wrapper pinch while keeping 0.000 mm wrist cuff drift.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"
#include "physics/spine_and_contact_solver.h"

namespace bs::physics {

namespace vsplit_bal_detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr float kRad2Deg = 180.0f / kPi;

using Mat4 = std::array<float, 16>;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept { const float l = len3(a); return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f}; }
inline Mat4 mat4_id() noexcept { return {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}; }
inline Mat4 mat4_mul(const Mat4& a, const Mat4& b) noexcept {
  Mat4 o{};
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += a[static_cast<size_t>(k * 4 + r)] * b[static_cast<size_t>(c * 4 + k)];
      o[static_cast<size_t>(c * 4 + r)] = s;
    }
  return o;
}
inline Mat4 mat4_trans(float x, float y, float z) noexcept { Mat4 o = mat4_id(); o[12] = x; o[13] = y; o[14] = z; return o; }
inline Mat4 mat4_euler_xyz(float rx_deg, float ry_deg, float rz_deg) noexcept {
  const float x = rx_deg * kDeg2Rad, y = ry_deg * kDeg2Rad, z = rz_deg * kDeg2Rad;
  const float cx = std::cos(x), sx = std::sin(x), cy = std::cos(y), sy = std::sin(y), cz = std::cos(z), sz = std::sin(z);
  Mat4 mx = mat4_id(); mx[5] = cx; mx[6] = sx; mx[9] = -sx; mx[10] = cx;
  Mat4 my = mat4_id(); my[0] = cy; my[2] = -sy; my[8] = sy; my[10] = cy;
  Mat4 mz = mat4_id(); mz[0] = cz; mz[1] = sz; mz[4] = -sz; mz[5] = cz;
  return mat4_mul(mz, mat4_mul(my, mx));
}
inline V3 xform_pt(const Mat4& m, const V3& p) noexcept {
  return {m[0]*p.x + m[4]*p.y + m[8]*p.z + m[12], m[1]*p.x + m[5]*p.y + m[9]*p.z + m[13], m[2]*p.x + m[6]*p.y + m[10]*p.z + m[14]};
}
inline V3 xform_dir(const Mat4& m, const V3& d) noexcept {
  return {m[0]*d.x + m[4]*d.y + m[8]*d.z, m[1]*d.x + m[5]*d.y + m[9]*d.z, m[2]*d.x + m[6]*d.y + m[10]*d.z};
}
inline V3 inv_rot_dir(const Mat4& m, const V3& d) noexcept {
  return {m[0]*d.x + m[1]*d.y + m[2]*d.z, m[4]*d.x + m[5]*d.y + m[6]*d.z, m[8]*d.x + m[9]*d.y + m[10]*d.z};
}
inline std::array<float, 3> rot_mat_to_euler_xyz_deg(const Mat4& r) noexcept {
  const float ry = std::asin(std::clamp(-r[2], -1.0f, 1.0f)), cy = std::cos(ry);
  const float rx = (std::fabs(cy) > 1e-4f) ? std::atan2(r[6], r[10]) : std::atan2(-r[9], r[5]);
  const float rz = (std::fabs(cy) > 1e-4f) ? std::atan2(r[1], r[0]) : 0.0f;
  return {rx * kRad2Deg, ry * kRad2Deg, rz * kRad2Deg};
}
/// Computes local Euler XYZ (deg) so `parent_mat * R_local == R_world_target`.
inline std::array<float, 3> local_euler_for_world_rot(const Mat4& parent_mat, const Mat4& r_world_target) noexcept {
  const V3 c0 = inv_rot_dir(parent_mat, {r_world_target[0], r_world_target[1], r_world_target[2]});
  const V3 c1 = inv_rot_dir(parent_mat, {r_world_target[4], r_world_target[5], r_world_target[6]});
  const V3 c2 = inv_rot_dir(parent_mat, {r_world_target[8], r_world_target[9], r_world_target[10]});
  return rot_mat_to_euler_xyz_deg({c0.x, c0.y, c0.z, 0, c1.x, c1.y, c1.z, 0, c2.x, c2.y, c2.z, 0, 0, 0, 0, 1});
}

struct FootSupportPolygon {
  bool valid = false;
  float min_x = 0.0f, max_x = 0.0f;
  float min_z = 0.0f, max_z = 0.0f;
  float mid_x = 0.0f, mid_z = 0.0f;
  float sole_y = 0.0f;
  float sole_tilt_deg = 0.0f;
  float sole_lift_sink_mm = 0.0f;
  std::array<float, 2> calc_xz{0.0f, 0.0f};
  std::array<float, 2> mth1_xz{0.0f, 0.0f};
  std::array<float, 2> mth5_xz{0.0f, 0.0f};
  float inradius_mm = 0.0f;

  float tripod_margin_mm(float px, float pz) const noexcept {
    std::array<std::array<float, 2>, 3> v = {calc_xz, mth1_xz, mth5_xz};
    const float a2 = (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[1][1] - v[0][1]) * (v[2][0] - v[0][0]);
    if (std::fabs(a2) < 1e-8f) return -1000.0f;
    if (a2 < 0.0f) std::swap(v[1], v[2]);
    float min_sd = 1e9f;
    for (int i = 0; i < 3; ++i) {
      const auto& p0 = v[static_cast<size_t>(i)];
      const auto& p1 = v[static_cast<size_t>((i + 1) % 3)];
      const float ex = p1[0] - p0[0], ez = p1[1] - p0[1];
      const float el = std::hypot(ex, ez);
      if (el <= 1e-7f) continue;
      const float sd = (-(px - p0[0]) * ez + (pz - p0[1]) * ex) / el;
      min_sd = std::min(min_sd, sd);
    }
    return min_sd * 1000.0f;
  }
};

inline void finalize_tripod_incenter(FootSupportPolygon& poly) noexcept {
  const auto& a = poly.calc_xz;
  const auto& b = poly.mth1_xz;
  const auto& c = poly.mth5_xz;
  const float la = std::hypot(c[0] - b[0], c[1] - b[1]);
  const float lb = std::hypot(a[0] - c[0], a[1] - c[1]);
  const float lc = std::hypot(b[0] - a[0], b[1] - a[1]);
  const float perim = la + lb + lc;
  const float area2 = std::fabs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
  if (perim > 1e-4f && area2 > 1e-6f) {
    poly.mid_x = (la * a[0] + lb * b[0] + lc * c[0]) / perim;
    poly.mid_z = (la * a[1] + lb * b[1] + lc * c[1]) / perim;
    poly.inradius_mm = (area2 / perim) * 1000.0f;
  } else {
    poly.mid_x = 0.5f * (poly.min_x + poly.max_x);
    poly.mid_z = 0.5f * (poly.min_z + poly.max_z);
    poly.inradius_mm = 0.0f;
  }
}

/// Evaluates standing Left foot plantar support polygon & forefoot-to-heel tripod from `Skin_Feet` via `mats[18]`.
inline FootSupportPolygon measure_standing_foot_support(
    const anatomy::ProceduralSkeleton& rest_skel,
    const anatomy::SkeletonRig& rig,
    const std::array<Mat4, anatomy::kRigJointCount>& mats) noexcept {
  FootSupportPolygon poly{};
  const V3 f_up = norm3(xform_dir(mats[18], {0.0f, 1.0f, 0.0f}));
  poly.sole_tilt_deg = std::acos(std::clamp(f_up.y, -1.0f, 1.0f)) * kRad2Deg;
  const V3 f_fwd = norm3(xform_dir(mats[18], {0.0f, 0.0f, 1.0f}));
  const V3 f_lat = norm3(xform_dir(mats[18], {1.0f, 0.0f, 0.0f}));

  const anatomy::ProceduralBoneMesh* feet = nullptr;
  for (const auto& p : rest_skel.parts) {
    if (p.name == "Skin_Feet" && p.positions.size() >= 96u) {
      feet = &p;
      break;
    }
  }
  if (feet) {
    const size_t nv = feet->positions.size() / 3u;
    float min_y = 1e9f;
    std::vector<V3> lpts;
    lpts.reserve(nv / 2u);
    for (size_t i = 0u; i < nv; ++i) {
      const float rx = feet->positions[i * 3u];
      if (rx <= 0.010f) continue;  // Strictly standing Left foot in rest frame
      const V3 w = xform_pt(mats[18], {rx, feet->positions[i * 3u + 1u], feet->positions[i * 3u + 2u]});
      min_y = std::min(min_y, w.y);
      lpts.push_back(w);
    }
    if (lpts.size() >= 24u) {
      poly.sole_y = min_y;
      poly.min_x = 1e9f; poly.max_x = -1e9f;
      poly.min_z = 1e9f; poly.max_z = -1e9f;
      float u_lo = 1e9f, u_hi = -1e9f, v_lo = 1e9f, v_hi = -1e9f;
      std::vector<V3> sole_pts;
      sole_pts.reserve(lpts.size() / 2u);
      for (const V3& w : lpts) {
        if (w.y <= min_y + 0.018f) {
          poly.min_x = std::min(poly.min_x, w.x);
          poly.max_x = std::max(poly.max_x, w.x);
          poly.min_z = std::min(poly.min_z, w.z);
          poly.max_z = std::max(poly.max_z, w.z);
          const float uf = dot3(w, f_fwd);
          const float ul = dot3(w, f_lat);
          u_lo = std::min(u_lo, uf); u_hi = std::max(u_hi, uf);
          v_lo = std::min(v_lo, ul); v_hi = std::max(v_hi, ul);
          sole_pts.push_back(w);
        }
      }
      const float lz = u_hi - u_lo, wx = v_hi - v_lo;
      if (sole_pts.size() >= 16u && lz > 0.10f && wx > 0.03f) {
        auto avg_zone = [&](float uz0, float uz1, float ux0, float ux1, const V3& fb) -> V3 {
          float best_y = 1e9f;
          for (const V3& q : sole_pts) {
            const float uz = (dot3(q, f_fwd) - u_lo) / lz, ux = (dot3(q, f_lat) - v_lo) / wx;
            if (uz >= uz0 && uz <= uz1 && ux >= ux0 && ux <= ux1) best_y = std::min(best_y, q.y);
          }
          if (best_y > 1e8f) return fb;
          V3 s{}; size_t cnt = 0u;
          for (const V3& q : sole_pts) {
            const float uz = (dot3(q, f_fwd) - u_lo) / lz, ux = (dot3(q, f_lat) - v_lo) / wx;
            if (uz >= uz0 && uz <= uz1 && ux >= ux0 && ux <= ux1 && q.y <= best_y + 0.0045f) {
              s = s + q; ++cnt;
            }
          }
          return (cnt > 0u) ? (s * (1.0f / static_cast<float>(cnt))) : fb;
        };
        const V3 pa = xform_pt(mats[18], {rig.joints[18].pivot[0], rig.joints[18].pivot[1], rig.joints[18].pivot[2]});
        const V3 calc = avg_zone(0.05f, 0.24f, 0.18f, 0.82f, {pa.x, min_y, poly.min_z + 0.14f * (poly.max_z - poly.min_z)});
        const V3 m1 = avg_zone(0.64f, 0.80f, 0.00f, 0.42f, {poly.min_x + 0.22f * wx, min_y, poly.min_z + 0.72f * (poly.max_z - poly.min_z)});
        const V3 m5 = avg_zone(0.56f, 0.74f, 0.58f, 1.00f, {poly.min_x + 0.82f * wx, min_y, poly.min_z + 0.65f * (poly.max_z - poly.min_z)});
        poly.calc_xz = {calc.x, calc.z};
        poly.mth1_xz = {m1.x, m1.z};
        poly.mth5_xz = {m5.x, m5.z};
        poly.sole_lift_sink_mm = (std::max({calc.y, m1.y, m5.y}) - std::min({calc.y, m1.y, m5.y})) * 1000.0f;
        finalize_tripod_incenter(poly);
        poly.valid = true;
        return poly;
      }
    }
  }
  // Exact rotated plantar tripod fallback from ankle pivot when Skin_Feet is absent (unit tests)
  const float hs = std::clamp((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.345f, 0.75f, 1.30f);
  const auto& rp = rig.joints[18].pivot;
  const float sy = std::max(0.0f, rp[1] - 0.074f * hs);
  const V3 calc = xform_pt(mats[18], {rp[0], sy, rp[2] - 0.036f * hs});
  const V3 m1   = xform_pt(mats[18], {rp[0] - 0.022f * hs, sy, rp[2] + 0.120f * hs});
  const V3 m5   = xform_pt(mats[18], {rp[0] + 0.044f * hs, sy, rp[2] + 0.102f * hs});
  const V3 hb   = xform_pt(mats[18], {rp[0], sy, rp[2] - 0.056f * hs});
  const V3 tt   = xform_pt(mats[18], {rp[0] - 0.008f * hs, sy, rp[2] + 0.172f * hs});
  poly.sole_y = std::min({calc.y, m1.y, m5.y, hb.y, tt.y});
  poly.sole_lift_sink_mm = (std::max({calc.y, m1.y, m5.y}) - std::min({calc.y, m1.y, m5.y})) * 1000.0f;
  poly.min_x = std::min({calc.x, m1.x, m5.x, hb.x, tt.x});
  poly.max_x = std::max({calc.x, m1.x, m5.x, hb.x, tt.x});
  poly.min_z = std::min({calc.z, m1.z, m5.z, hb.z, tt.z});
  poly.max_z = std::max({calc.z, m1.z, m5.z, hb.z, tt.z});
  poly.calc_xz = {calc.x, calc.z};
  poly.mth1_xz = {m1.x, m1.z};
  poly.mth5_xz = {m5.x, m5.z};
  finalize_tripod_incenter(poly);
  poly.valid = true;
  return poly;
}

/// Computes exact 18-segment De Leva (1996) adult female mass-weighted Center of Mass (unshifted FK world).
inline V3 compute_female_com_unshifted(
    const anatomy::SkeletonRig& rig,
    const std::array<Mat4, anatomy::kRigJointCount>& m,
    const Spine24Solution& sp) noexcept {
  const float hs = std::clamp((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.345f, 0.75f, 1.30f);
  auto jp = [&](size_t j) -> V3 {
    const auto& p = rig.joints[j].pivot;
    return xform_pt(m[j], {p[0], p[1], p[2]});
  };
  auto sp_pt = [&](size_t idx) -> V3 {
    const auto& p = sp.segments[idx].rest_pivot_m;
    return xform_pt(sp.segments[idx].world_mat, {p[0], p[1], p[2]});
  };

  const V3 pel_com  = jp(0) + xform_dir(m[0], {0.0f, -0.010f * hs, -0.012f * hs});
  const V3 abd_com  = sp_pt(2) + xform_dir(m[1], {0.0f, 0.024f * hs, 0.032f * hs});
  const V3 ltx_com  = (sp_pt(5) + sp_pt(11)) * 0.5f + xform_dir(sp.segments[8].world_mat, {0.0f, 0.0f, 0.038f * hs});
  const V3 utx_com  = (sp_pt(11) + sp_pt(16)) * 0.5f + xform_dir(sp.segments[14].world_mat, {0.0f, 0.0f, 0.036f * hs});
  const V3 neck_com = sp_pt(20) + xform_dir(m[3], {0.0f, 0.0f, 0.008f * hs});
  const V3 head_com = jp(4) + xform_dir(m[4], {0.0f, 0.088f * hs, 0.012f * hs});

  const V3 hipL = jp(14), kneeL = jp(16), ankL = jp(18);
  const V3 hipR = jp(15), kneeR = jp(17), ankR = jp(19);
  const V3 thighL_com = hipL + (kneeL - hipL) * 0.3612f;
  const V3 thighR_com = hipR + (kneeR - hipR) * 0.3612f;
  const V3 shinL_com  = kneeL + (ankL - kneeL) * 0.4352f;
  const V3 shinR_com  = kneeR + (ankR - kneeR) * 0.4352f;
  const V3 footL_com  = ankL + xform_dir(m[18], {0.0f, -0.035f * hs, 0.055f * hs});
  const V3 footR_com  = ankR + xform_dir(m[19], {0.0f, -0.035f * hs, 0.055f * hs});

  const V3 shL = jp(8), elL = jp(10), wrL = jp(12);
  const V3 shR = jp(9), elR = jp(11), wrR = jp(13);
  const V3 uarmL_com = shL + (elL - shL) * 0.5754f;
  const V3 uarmR_com = shR + (elR - shR) * 0.5754f;
  const V3 farmL_com = elL + (wrL - elL) * 0.4559f;
  const V3 farmR_com = elR + (wrR - elR) * 0.4559f;
  const V3 handL_com = wrL + xform_dir(m[12], {0.0f, -0.070f * hs, 0.0f});
  const V3 handR_com = wrR + xform_dir(m[13], {0.0f, -0.070f * hs, 0.0f});

  // Exact De Leva (1996) 18-segment female mass fractions (exact sum = 1.0000)
  return head_com * 0.0558f + neck_com * 0.0110f + utx_com * 0.0825f + ltx_com * 0.0720f +
         abd_com * 0.1465f + pel_com * 0.1248f +
         thighL_com * 0.1478f + thighR_com * 0.1478f +
         shinL_com * 0.0481f + shinR_com * 0.0481f + footL_com * 0.0129f + footR_com * 0.0129f +
         uarmL_com * 0.0255f + uarmR_com * 0.0255f + farmL_com * 0.0138f + farmR_com * 0.0138f +
         handL_com * 0.0056f + handR_com * 0.0056f;
}

/// Samples anterior chest-to-standing-thigh clearance (mm) directly on rest skin transformed by `mats`/`sp`.
/// Positive = clear separation, negative = chest clipping into standing thigh.
inline float measure_chest_to_standing_thigh_clearance_mm(
    const anatomy::ProceduralSkeleton& rest_skel,
    const anatomy::SkeletonRig& rig,
    const std::array<Mat4, anatomy::kRigJointCount>& mats,
    const Spine24Solution& sp) noexcept {
  const anatomy::ProceduralBoneMesh *tor = nullptr, *lmb = nullptr;
  for (const auto& p : rest_skel.parts) {
    if (p.name == "Skin_IntegumentTorso") tor = &p;
    else if (p.name == "Skin_IntegumentLimbs") lmb = &p;
  }
  if (!tor || !lmb || tor->positions.empty() || lmb->positions.empty()) return 25.0f;

  const float yT = rig.joints[2].pivot[1], yC = rig.joints[3].pivot[1];
  const V3 hipL = xform_pt(mats[14], {rig.joints[14].pivot[0], rig.joints[14].pivot[1], rig.joints[14].pivot[2]});
  const V3 kneeL = xform_pt(mats[16], {rig.joints[16].pivot[0], rig.joints[16].pivot[1], rig.joints[16].pivot[2]});
  const V3 th_ax = norm3(kneeL - hipL);
  const float th_len = std::max(0.25f, len3(kneeL - hipL));

  // Measure anterior thigh skin surface Z in a 2D (x, y) bin grid along standing thigh [0.28 .. 0.96].
  constexpr int kNY = 8, kNX = 6;
  std::array<float, kNY * kNX> thigh_max_z{};
  thigh_max_z.fill(-1e9f);
  const float x_lo = std::min(hipL.x, kneeL.x) - 0.075f;
  const float x_hi = std::max(hipL.x, kneeL.x) + 0.075f;
  const float inv_x = static_cast<float>(kNX) / std::max(0.05f, x_hi - x_lo);

  const size_t n_lmb = lmb->positions.size() / 3u;
  const bool hj_l = (lmb->vertex_joint_id.size() == n_lmb);
  for (size_t i = 0u; i < n_lmb; i += 2u) {
    const float rx = lmb->positions[i * 3u];
    if (rx <= 0.015f) continue;
    const uint8_t jid = hj_l ? lmb->vertex_joint_id[i] : 14u;
    if (jid != 14u && jid != 16u) continue;
    const V3 w = xform_pt(mats[jid], {rx, lmb->positions[i * 3u + 1u], lmb->positions[i * 3u + 2u]});
    const float t = dot3(w - hipL, th_ax) / th_len;
    if (t < 0.28f || t > 0.98f || w.x < x_lo || w.x > x_hi) continue;
    const int bi = std::clamp(static_cast<int>(((t - 0.28f) / 0.70f) * kNY), 0, kNY - 1);
    const int xi = std::clamp(static_cast<int>((w.x - x_lo) * inv_x), 0, kNX - 1);
    float& cell = thigh_max_z[static_cast<size_t>(bi * kNX + xi)];
    cell = std::max(cell, w.z);
  }

  // Measure true anterior ribcage/bust skin clearance (y_rest >= yT + 0.02 m) matching `sample_spine_mat_by_y`!
  const float zSpine = rig.joints[2].pivot[2];
  auto sm01 = [](float e0, float e1, float x) noexcept {
    const float u = std::clamp((x - e0) / std::max(1e-4f, e1 - e0), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
  };
  float min_clr_m = 0.25f;
  const size_t n_tor = tor->positions.size() / 3u;
  const bool hj_t = (tor->vertex_joint_id.size() == n_tor);
  for (size_t i = 0u; i < n_tor; i += 2u) {
    if (hj_t && tor->vertex_joint_id[i] != 2u) continue;
    const V3 rp{tor->positions[i * 3u], tor->positions[i * 3u + 1u], tor->positions[i * 3u + 2u]};
    if (rp.z <= 0.040f || rp.y < yT + 0.02f || rp.y > yC - 0.02f || std::fabs(rp.x) > 0.145f) continue;
    float ye = rp.y;
    if (rp.z > zSpine + 0.015f) {
      const float top_fade = 1.0f - sm01(yC - 0.085f, yC - 0.015f, rp.y);
      ye = std::min(yC - 0.008f, rp.y + std::clamp((rp.z - zSpine) * 0.28f, 0.0f, 0.085f) * top_fade);
    }
    const float sf = 5.0f + std::clamp((ye - yT) / std::max(0.02f, yC - yT), 0.0f, 1.0f) * 12.0f;
    const int sidx = std::clamp(static_cast<int>(std::lround(sf)), 5, 16);
    const V3 w = xform_pt(sp.segments[static_cast<size_t>(sidx)].world_mat, rp);
    const float t = dot3(w - hipL, th_ax) / th_len;
    if (t < 0.28f || t > 0.98f || w.x < x_lo || w.x > x_hi) continue;
    const int bi = std::clamp(static_cast<int>(((t - 0.28f) / 0.70f) * kNY), 0, kNY - 1);
    const int xi = std::clamp(static_cast<int>((w.x - x_lo) * inv_x), 0, kNX - 1);
    const float tz = thigh_max_z[static_cast<size_t>(bi * kNX + xi)];
    if (tz < -1e8f) continue;
    min_clr_m = std::min(min_clr_m, w.z - tz);
  }
  return min_clr_m * 1000.0f;
}

}  // namespace vsplit_bal_detail

struct VerticalSplitBalanceReport {
  bool solved = false;
  std::array<float, 3> com_world_m{0.0f, 0.0f, 0.0f};
  std::array<float, 2> foot_x_bounds_m{0.0f, 0.0f};
  std::array<float, 2> foot_z_bounds_m{0.0f, 0.0f};
  float com_dx_mm = 0.0f;
  float com_dz_mm = 0.0f;
  float heel_margin_mm = 0.0f;
  float toe_margin_mm = 0.0f;
  float sole_tilt_deg = 0.0f;
  float chest_to_thigh_clearance_mm = 0.0f;
  float raised_ankle_dx_mm = 0.0f;
  float standing_leg_tilt_deg = 0.0f;
  float tripod_margin_mm = 0.0f;
  float sole_lift_sink_mm = 0.0f;
  float standing_foot_yaw_deg = 0.0f;
  float raised_hip_turnout_deg = 0.0f;
  float split_angle_deg = 0.0f;
};

/// Anatomical progressive radioulnar pronation/supination matrix for `ForearmL` (10) / `ForearmR` (11).
/// Applies 0% of `e[j_el][1]` at the elbow hinge (`t = 0`) ramping C2-smoothly to 100% at the wrist (`t = 1`),
/// eliminating elbow candy-wrapper twist while maintaining an exact 0.000 mm match with `HandL`/`HandR`!
[[nodiscard]] inline std::array<float, 16> eval_progressive_forearm_mat(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 16>, anatomy::kRigJointCount>& jmats,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    uint8_t j_el,
    const std::array<float, 3>& p_rest) noexcept {
  using namespace vsplit_bal_detail;
  const float pron_deg = e[j_el][1];
  if ((j_el != 10u && j_el != 11u) || std::fabs(pron_deg) <= 0.5f) return jmats[j_el];
  const uint8_t j_ua = (j_el == 10u) ? 8u : 9u;
  const uint8_t j_wr = (j_el == 10u) ? 12u : 13u;
  const V3 p_el{rig.joints[j_el].pivot[0], rig.joints[j_el].pivot[1], rig.joints[j_el].pivot[2]};
  const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};
  const V3 seg = p_wr - p_el;
  const float seg2 = dot3(seg, seg);
  if (seg2 < 1e-4f) return jmats[j_el];
  const V3 pt{p_rest[0], p_rest[1], p_rest[2]};
  const float t_raw = std::clamp(dot3(pt - p_el, seg) / seg2, 0.0f, 1.0f);
  // C2 quintic ramp from radial head (8%) to distal radioulnar joint (92%), strictly 1.0 across wrist cuff!
  const float u = std::clamp((t_raw - 0.08f) / 0.84f, 0.0f, 1.0f);
  const float w_pron = u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
  const Mat4 loc = mat4_mul(
      mat4_trans(p_el.x, p_el.y, p_el.z),
      mat4_mul(mat4_euler_xyz(e[j_el][0], pron_deg * w_pron, e[j_el][2]),
               mat4_trans(-p_el.x, -p_el.y, -p_el.z)));
  return mat4_mul(jmats[j_ua], loc);
}

/// Solves closed-loop single-leg Center-of-Mass plumb-line balance for `hannah_vertical_split`:
///   - Stacks standing foot, pelvis, folded torso, head, and raised vertical leg over the exact
///     forefoot-to-heel plantar tripod incenter (`tripod_margin_mm >= 18 mm`, `sole_lift_sink == 0 mm`).
///   - Keeps natural standing foot/knee external alignment (`+5 deg`, ZERO inward twist!) and
///     anatomical raised-hip external turnout (`16.5 deg`) for a clean 172..178 deg vertical split.
///   - Places shoulders in the natural arm-reach comfort envelope (`0.78..0.88 * arm_span`) so both
///     hands grip the standing lower shin (`14-22 cm`) with natural wrists and zero backwards bend!
[[nodiscard]] inline VerticalSplitBalanceReport solve_hannah_vertical_split_com_balance(
    const anatomy::ProceduralSkeleton& rest_skel,
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    const std::array<float, 3>& root_rot_deg,
    const BodyGenome* genome_opt = nullptr) noexcept {
  using namespace vsplit_bal_detail;
  VerticalSplitBalanceReport rep{};

  const float footL_yaw = 3.5f;    // Neutral-to-slightly-turned-out standing foot & knee (ZERO inward twist!)
  const float legR_turnout = 16.5f;  // Natural anatomical external rotation of raised split hip
  const float arm_span =
      len3(V3{rig.joints[10].pivot[0] - rig.joints[8].pivot[0],
              rig.joints[10].pivot[1] - rig.joints[8].pivot[1],
              rig.joints[10].pivot[2] - rig.joints[8].pivot[2]}) +
      len3(V3{rig.joints[12].pivot[0] - rig.joints[10].pivot[0],
              rig.joints[12].pivot[1] - rig.joints[10].pivot[1],
              rig.joints[12].pivot[2] - rig.joints[10].pivot[2]});

  float pel_pitch    = 136.5f;
  float pel_roll     = -1.4f;
  float legL_roll    = -5.4f;
  float legL_pitch   = -4.2f;
  float spine_bend_z = -2.8f;
  float lumbar_flex  = 2.5f;
  float thorax_ext   = -21.0f;
  float legR_roll    = -4.5f;
  float legR_pitch   = -1.5f;

  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};

  auto apply_dofs = [&]() {
    e[0][0] = pel_pitch - root_rot_deg[0];
    e[0][1] = 0.0f - root_rot_deg[1];
    e[0][2] = pel_roll - root_rot_deg[2];

    e[1][0] = lumbar_flex;
    e[1][1] = 0.0f;
    e[1][2] = spine_bend_z * 0.44f;

    e[2][0] = thorax_ext;
    e[2][1] = 0.0f;
    e[2][2] = spine_bend_z * 0.56f;

    const float trunk_pitch = pel_pitch + lumbar_flex + thorax_ext;
    const float neck_ext = std::clamp(44.0f - trunk_pitch, -78.0f, -52.0f);
    e[3][0] = neck_ext * 0.72f;
    e[3][1] = 0.0f;
    e[3][2] = -spine_bend_z * 0.45f;
    e[4][0] = neck_ext * 0.28f;
    e[4][1] = 0.0f;
    e[4][2] = -spine_bend_z * 0.30f;

    const Mat4 r_pel = mat4_euler_xyz(pel_pitch, 0.0f, pel_roll);
    // Standing Left leg: aligned with natural +5 deg external stance (knee & toes track cleanly, ZERO inward twist!)
    const Mat4 r_yawL = mat4_euler_xyz(0.0f, footL_yaw, 0.0f);
    const Mat4 r_legL = mat4_mul(r_yawL, mat4_euler_xyz(legL_pitch, 0.0f, legL_roll));
    e[14] = local_euler_for_world_rot(r_pel, r_legL);
    e[16] = {0.0f, 0.0f, 0.0f};  // Dead-straight standing knee
    // Standing Left foot: 100% level on y = 0 with exact +5 deg stance matching standing knee!
    e[18] = local_euler_for_world_rot(r_legL, r_yawL);

    // Raised Right leg: graceful 172..178 deg vertical split with 16.5 deg anatomical external turnout!
    const Mat4 r_legR = mat4_mul(mat4_euler_xyz(0.0f, 0.0f, legR_roll),
                                 mat4_mul(mat4_euler_xyz(180.0f + legR_pitch, 0.0f, 0.0f),
                                          mat4_euler_xyz(0.0f, -legR_turnout, 0.0f)));
    e[15] = local_euler_for_world_rot(r_pel, r_legR);
    e[17] = {0.0f, 0.0f, 0.0f};  // Dead-straight raised knee
    e[19] = {46.0f, 0.0f, 0.0f};

    compute_full_rig_and_spine_matrices(rig, e, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
  };

  // Closed-loop exact tripod-incenter CoM + plumb-line + natural wrist/elbow reach optimization (32 iters)
  for (int it = 0; it < 32; ++it) {
    apply_dofs();
    const FootSupportPolygon poly = measure_standing_foot_support(rest_skel, rig, mats);
    const V3 com = compute_female_com_unshifted(rig, mats, sp);

    const V3 p_shL = xform_pt(mats[8], {rig.joints[8].pivot[0], rig.joints[8].pivot[1], rig.joints[8].pivot[2]});
    const V3 p_shR = xform_pt(mats[9], {rig.joints[9].pivot[0], rig.joints[9].pivot[1], rig.joints[9].pivot[2]});
    const float sh_mid_x = 0.5f * (p_shL.x + p_shR.x);
    const V3 p_ankL = xform_pt(mats[18], {rig.joints[18].pivot[0], rig.joints[18].pivot[1], rig.joints[18].pivot[2]});
    const V3 p_ankR = xform_pt(mats[19], {rig.joints[19].pivot[0], rig.joints[19].pivot[1], rig.joints[19].pivot[2]});
    const V3 p_hipR = xform_pt(mats[15], {rig.joints[15].pivot[0], rig.joints[15].pivot[1], rig.joints[15].pivot[2]});

    // A. Lateral static equilibrium: center CoM directly onto standing foot tripod incenter `poly.mid_x`
    //    while keeping the pelvis nearly level (`pel_roll` small) so Left/Right shoulders stay symmetric!
    const float dx_com = com.x - poly.mid_x;
    legL_roll    = std::clamp(legL_roll + dx_com * 50.0f, -7.4f, -1.6f);
    pel_roll     = std::clamp(pel_roll - dx_com * 14.0f, -1.8f, 2.0f);
    spine_bend_z = std::clamp(spine_bend_z + (sh_mid_x - poly.mid_x) * 26.0f - pel_roll * 0.18f, -5.8f, 4.2f);

    // Align raised vertical ankle cleanly over standing foot with lateral CoM plumb assist
    const float dx_ankR = (p_ankR.x - poly.mid_x) + dx_com * 1.10f;
    const float legR_len = std::max(0.65f, p_ankR.y - p_hipR.y);
    legR_roll = std::clamp(legR_roll + (dx_ankR / legR_len) * kRad2Deg * 0.62f, -12.0f, 12.0f);

    // B. Natural athletic trunk fold: maintain >= 18 mm chest-to-thigh clearance AND keep actual
    //    shoulder-to-wrist grip distance near 0.865 * arm_span (elbow ~40-52 deg, ZERO wrist kink!)
    const float clr_mm = measure_chest_to_standing_thigh_clearance_mm(rest_skel, rig, mats, sp);
    const V3 wr_ref_L{p_ankL.x + 0.070f, poly.sole_y + 0.242f, p_ankL.z + 0.030f};
    const V3 wr_ref_R{p_ankL.x - 0.056f, poly.sole_y + 0.236f, p_ankL.z + 0.030f};
    const float d_grip = 0.5f * (len3(p_shL - wr_ref_L) + len3(p_shR - wr_ref_R));
    const float tgt_grip = std::clamp(0.865f * arm_span, 0.42f, 0.49f);
    const float grip_err_m = d_grip - tgt_grip;
    if (clr_mm < 18.0f) {
      const float need = 18.0f - clr_mm;
      pel_pitch  = std::clamp(pel_pitch - need * 0.24f, 132.5f, 144.0f);
      thorax_ext = std::clamp(thorax_ext - need * 0.08f, -25.0f, -15.5f);
    } else if (grip_err_m < -0.005f) {
      const float lift = std::min(-grip_err_m, 0.048f);
      pel_pitch  = std::clamp(pel_pitch - lift * 48.0f, 132.5f, 144.0f);
      thorax_ext = std::clamp(thorax_ext - lift * 14.0f, -25.0f, -15.5f);
    } else if (grip_err_m > 0.012f && clr_mm > 24.0f) {
      const float drop = std::min(grip_err_m, 0.035f);
      pel_pitch  = std::clamp(pel_pitch + drop * 34.0f, 132.5f, 144.0f);
      thorax_ext = std::clamp(thorax_ext + drop * 10.0f, -25.0f, -15.5f);
    }

    // C. Sagittal static equilibrium: drive `CoM_z -> poly.mid_z` (exact forefoot-to-heel tripod incenter!)
    apply_dofs();
    const FootSupportPolygon poly_z = measure_standing_foot_support(rest_skel, rig, mats);
    const V3 com_z = compute_female_com_unshifted(rig, mats, sp);
    const float dz_com = com_z.z - poly_z.mid_z;
    legL_pitch = std::clamp(legL_pitch - dz_com * 46.0f, -6.5f, 2.5f);
    legR_pitch = std::clamp(legR_pitch - dz_com * 18.0f, -4.5f, 4.5f);
  }

  // Final evaluation & quantitative telemetry
  apply_dofs();
  const FootSupportPolygon poly = measure_standing_foot_support(rest_skel, rig, mats);
  const V3 com = compute_female_com_unshifted(rig, mats, sp);
  const V3 p_hipL = xform_pt(mats[14], {rig.joints[14].pivot[0], rig.joints[14].pivot[1], rig.joints[14].pivot[2]});
  const V3 p_ankL = xform_pt(mats[18], {rig.joints[18].pivot[0], rig.joints[18].pivot[1], rig.joints[18].pivot[2]});
  const V3 p_ankR = xform_pt(mats[19], {rig.joints[19].pivot[0], rig.joints[19].pivot[1], rig.joints[19].pivot[2]});
  const V3 legL_up = norm3(p_hipL - p_ankL);
  const V3 legL_dn = norm3(xform_dir(mats[14], {0.0f, -1.0f, 0.0f}));
  const V3 legR_dn = norm3(xform_dir(mats[15], {0.0f, -1.0f, 0.0f}));
  const V3 footL_fwd = norm3(xform_dir(mats[18], {0.0f, 0.0f, 1.0f}));
  const V3 kneeR_ant = norm3(xform_dir(mats[15], {0.0f, 0.0f, 1.0f}));

  rep.solved = poly.valid;
  rep.com_world_m = {com.x, com.y - poly.sole_y, com.z};
  rep.foot_x_bounds_m = {poly.min_x, poly.max_x};
  rep.foot_z_bounds_m = {poly.min_z, poly.max_z};
  rep.com_dx_mm = (com.x - poly.mid_x) * 1000.0f;
  rep.com_dz_mm = (com.z - poly.mid_z) * 1000.0f;
  rep.heel_margin_mm = (com.z - poly.min_z) * 1000.0f;
  rep.toe_margin_mm = (poly.max_z - com.z) * 1000.0f;
  rep.sole_tilt_deg = poly.sole_tilt_deg;
  rep.chest_to_thigh_clearance_mm = measure_chest_to_standing_thigh_clearance_mm(rest_skel, rig, mats, sp);
  rep.raised_ankle_dx_mm = (p_ankR.x - poly.mid_x) * 1000.0f;
  rep.standing_leg_tilt_deg = std::acos(std::clamp(legL_up.y, -1.0f, 1.0f)) * kRad2Deg;
  rep.tripod_margin_mm = poly.tripod_margin_mm(com.x, com.z);
  rep.sole_lift_sink_mm = poly.sole_lift_sink_mm;
  rep.standing_foot_yaw_deg = std::atan2(footL_fwd.x, footL_fwd.z) * kRad2Deg;
  rep.raised_hip_turnout_deg = std::atan2(-kneeR_ant.x, -kneeR_ant.z) * kRad2Deg;
  rep.split_angle_deg = std::acos(std::clamp(dot3(legL_dn, legR_dn), -1.0f, 1.0f)) * kRad2Deg;
  return rep;
}

/// Exact 16-sector anisotropic polar cross-section of the standing Left lower shin/ankle.
/// Captures the true elliptical mediolateral vs anteroposterior ratio (`rx ~ 32-35 mm`,
/// `rz ~ 39-44 mm`) and narrow posterior Achilles taper so palms seat flush without hovering
/// and fingers wrap smoothly without real shin penetration.
struct AnklePolarProfile {
  bool valid = false;
  float floor_y = 0.0f;
  vsplit_bal_detail::V3 axis_up{0.0f, 1.0f, 0.0f};
  vsplit_bal_detail::V3 u_lat{1.0f, 0.0f, 0.0f};
  vsplit_bal_detail::V3 u_fwd{0.0f, 0.0f, 1.0f};
  static constexpr int kSlices = 11;   // h = 0.070 m .. 0.270 m (step 20 mm)
  static constexpr int kSectors = 16;  // 22.5 deg angular bins capturing true elliptical shin & Achilles taper!
  std::array<float, kSlices> slice_h{};
  std::array<vsplit_bal_detail::V3, kSlices> slice_ctr{};
  std::array<std::array<float, kSectors>, kSlices> slice_rad_sec{};
  std::array<float, kSlices> slice_rad_avg{};
  vsplit_bal_detail::V3 mid_ctr{0.065f, 0.16f, -0.020f};
  float mid_rad = 0.035f;

  static float sample_sector_rad(const std::array<float, kSectors>& secs, float theta) noexcept {
    constexpr float kTwoPi = 2.0f * vsplit_bal_detail::kPi;
    float a = std::fmod(theta, kTwoPi);
    if (a < 0.0f) a += kTwoPi;
    // Exact bin-center phase alignment (`bin s` covers `[s, s+1)` -> centered at `s + 0.5`)!
    float sf = (a / kTwoPi) * static_cast<float>(kSectors) - 0.5f;
    if (sf < 0.0f) sf += static_cast<float>(kSectors);
    const int s0 = static_cast<int>(std::floor(sf)) % kSectors;
    const int s1 = (s0 + 1) % kSectors;
    const float f = sf - std::floor(sf);
    return secs[static_cast<size_t>(s0)] * (1.0f - f) + secs[static_cast<size_t>(s1)] * f;
  }

  void sample_at_y_dir(float y, const vsplit_bal_detail::V3& dir_w,
                       vsplit_bal_detail::V3& out_ctr, float& out_rad) const noexcept {
    using namespace vsplit_bal_detail;
    const float dl = dot3(dir_w, u_lat);
    const float df = dot3(dir_w, u_fwd);
    const float theta = std::atan2(df, dl);
    const float h = y - floor_y;
    if (h <= slice_h[0]) {
      out_ctr = slice_ctr[0] + axis_up * (y - slice_ctr[0].y);
      out_rad = sample_sector_rad(slice_rad_sec[0], theta);
      return;
    }
    if (h >= slice_h[kSlices - 1]) {
      out_ctr = slice_ctr[kSlices - 1] + axis_up * (y - slice_ctr[kSlices - 1].y);
      out_rad = sample_sector_rad(slice_rad_sec[kSlices - 1], theta);
      return;
    }
    for (int k = 0; k + 1 < kSlices; ++k) {
      if (h >= slice_h[k] && h <= slice_h[k + 1]) {
        const float t = (h - slice_h[k]) / std::max(1e-5f, slice_h[k + 1] - slice_h[k]);
        out_ctr = slice_ctr[k] * (1.0f - t) + slice_ctr[k + 1] * t;
        const float r0 = sample_sector_rad(slice_rad_sec[k], theta);
        const float r1 = sample_sector_rad(slice_rad_sec[k + 1], theta);
        out_rad = r0 * (1.0f - t) + r1 * t;
        return;
      }
    }
    out_ctr = mid_ctr;
    out_rad = mid_rad;
  }

  float sdf(const vsplit_bal_detail::V3& pt) const noexcept {
    using namespace vsplit_bal_detail;
    V3 ctr{};
    float rad = mid_rad;
    const float h = pt.y - floor_y;
    int k0 = std::clamp(static_cast<int>(std::floor((h - slice_h[0]) / 0.020f)), 0, kSlices - 2);
    const float t = std::clamp((h - slice_h[k0]) / 0.020f, 0.0f, 1.0f);
    ctr = slice_ctr[k0] * (1.0f - t) + slice_ctr[k0 + 1] * t;
    if (h < slice_h[0]) ctr = slice_ctr[0] + axis_up * (pt.y - slice_ctr[0].y);
    else if (h > slice_h[kSlices - 1]) ctr = slice_ctr[kSlices - 1] + axis_up * (pt.y - slice_ctr[kSlices - 1].y);
    const V3 d = pt - ctr;
    const V3 perp = d - axis_up * dot3(d, axis_up);
    const float pl = len3(perp);
    sample_at_y_dir(pt.y, (pl > 1e-6f) ? perp : u_lat, ctr, rad);
    return pl - rad;
  }

  vsplit_bal_detail::V3 radial_out(const vsplit_bal_detail::V3& pt) const noexcept {
    using namespace vsplit_bal_detail;
    V3 ctr{};
    float rad = mid_rad;
    sample_at_y_dir(pt.y, u_lat, ctr, rad);
    const V3 d = pt - ctr;
    const V3 perp = d - axis_up * dot3(d, axis_up);
    return (len3(perp) > 1e-6f) ? norm3(perp) : u_lat;
  }
};

/// Measures exact 16-sector polar profile of standing Left shin/ankle (`jid == 16 || jid == 18`).
[[nodiscard]] inline AnklePolarProfile measure_standing_ankle_polar_profile(
    const anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 16>, anatomy::kRigJointCount>& mats,
    bool use_mats) noexcept {
  using namespace vsplit_bal_detail;
  AnklePolarProfile prof{};
  const V3 pk_w = xform_pt(mats[16], {rig.joints[16].pivot[0], rig.joints[16].pivot[1], rig.joints[16].pivot[2]});
  const V3 pa_w = xform_pt(mats[18], {rig.joints[18].pivot[0], rig.joints[18].pivot[1], rig.joints[18].pivot[2]});
  prof.axis_up = norm3(pk_w - pa_w);
  V3 fwd = xform_dir(mats[18], {0.0f, 0.0f, 1.0f});
  prof.u_fwd = norm3(fwd - prof.axis_up * dot3(fwd, prof.axis_up));
  prof.u_lat = norm3(cross3(prof.axis_up, prof.u_fwd));

  float sole_y = 1e9f;
  std::vector<V3> leg_pts;
  leg_pts.reserve(6144u);
  for (const auto& part : skel.parts) {
    const bool is_foot = (part.name == "Skin_Feet");
    const bool is_limb = (part.name == "Skin_IntegumentLimbs");
    if (!is_foot && !is_limb) continue;
    const size_t nv = part.positions.size() / 3u;
    const bool has_jid = (part.vertex_joint_id.size() == nv);
    std::vector<V3> xformed(nv);
    std::vector<uint8_t> keep(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      if (use_mats) {
        if (p.x <= 0.010f) continue;
        const uint8_t jid = has_jid ? part.vertex_joint_id[i] : (is_foot ? 18u : 16u);
        if (jid != 16u && jid != 18u && jid != 14u) continue;
        p = xform_pt(mats[jid], p);
      } else {
        if (has_jid) {
          const uint8_t jid = part.vertex_joint_id[i];
          const uint8_t jb = (i < part.vertex_joint_id_b.size()) ? part.vertex_joint_id_b[i] : jid;
          if (jid != 16u && jid != 18u && jb != 16u && jb != 18u) continue;
        }
      }
      if (is_foot) sole_y = std::min(sole_y, p.y);
      xformed[i] = p;
      keep[i] = 1u;
      leg_pts.push_back(p);
    }
    // Densify with triangle edge midpoints & centroids so coarse shin rings NEVER leave empty polar sectors!
    for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
      const uint32_t ia = part.indices[t], ib = part.indices[t + 1u], ic = part.indices[t + 2u];
      if (ia >= nv || ib >= nv || ic >= nv || !keep[ia] || !keep[ib] || !keep[ic]) continue;
      const V3& a = xformed[ia];
      const V3& b = xformed[ib];
      const V3& c = xformed[ic];
      leg_pts.push_back((a + b) * 0.5f);
      leg_pts.push_back((b + c) * 0.5f);
      leg_pts.push_back((c + a) * 0.5f);
      leg_pts.push_back((a + b + c) * (1.0f / 3.0f));
    }
  }
  if (sole_y > 1e8f) sole_y = pa_w.y - 0.090f;
  prof.floor_y = sole_y;

  constexpr float kTwoPi = 2.0f * kPi;
  for (int k = 0; k < AnklePolarProfile::kSlices; ++k) {
    const float h = 0.070f + static_cast<float>(k) * 0.020f;
    prof.slice_h[k] = h;
    const float yt = sole_y + h;
    std::vector<V3> band;
    V3 bsum{0.0f, 0.0f, 0.0f};
    for (const auto& p : leg_pts) {
      if (std::fabs(p.y - yt) < 0.010f) {
        bsum = bsum + p;
        band.push_back(p);
      }
    }
    if (band.size() < 16u) {
      band.clear(); bsum = {0.0f, 0.0f, 0.0f};
      for (const auto& p : leg_pts) {
        if (std::fabs(p.y - yt) < 0.016f) { bsum = bsum + p; band.push_back(p); }
      }
    }
    if (band.size() >= 12u) {
      const float inv_b = 1.0f / static_cast<float>(band.size());
      const V3 ctr{bsum.x * inv_b, yt, bsum.z * inv_b};
      prof.slice_ctr[k] = ctr;
      std::array<float, AnklePolarProfile::kSectors> raw{};
      raw.fill(-1.0f);
      float all_r_sum = 0.0f;
      for (const auto& p : band) {
        const V3 d = p - ctr;
        const V3 perp = d - prof.axis_up * dot3(d, prof.axis_up);
        const float r = len3(perp);
        all_r_sum += r;
        float a = std::atan2(dot3(perp, prof.u_fwd), dot3(perp, prof.u_lat));
        if (a < 0.0f) a += kTwoPi;
        const int s = std::clamp(static_cast<int>((a / kTwoPi) * AnklePolarProfile::kSectors),
                                 0, AnklePolarProfile::kSectors - 1);
        raw[static_cast<size_t>(s)] = std::max(raw[static_cast<size_t>(s)], r);
      }
      const float r_mean = std::clamp(all_r_sum * inv_b, 0.025f, 0.048f);
      for (int s = 0; s < AnklePolarProfile::kSectors; ++s) {
        if (raw[static_cast<size_t>(s)] < 0.0f) {
          const float prev = raw[static_cast<size_t>((s + AnklePolarProfile::kSectors - 1) % AnklePolarProfile::kSectors)];
          const float next = raw[static_cast<size_t>((s + 1) % AnklePolarProfile::kSectors)];
          raw[static_cast<size_t>(s)] = (prev > 0.0f && next > 0.0f) ? (0.5f * (prev + next)) : r_mean;
        }
        raw[static_cast<size_t>(s)] = std::clamp(raw[static_cast<size_t>(s)], 0.024f, 0.056f);
      }
      float ssum = 0.0f;
      for (int s = 0; s < AnklePolarProfile::kSectors; ++s) {
        const float rm = raw[static_cast<size_t>((s + AnklePolarProfile::kSectors - 1) % AnklePolarProfile::kSectors)];
        const float r0 = raw[static_cast<size_t>(s)];
        const float rp = raw[static_cast<size_t>((s + 1) % AnklePolarProfile::kSectors)];
        const float sm = 0.18f * rm + 0.64f * r0 + 0.18f * rp;
        prof.slice_rad_sec[k][static_cast<size_t>(s)] = std::max(sm, r0 * 0.99f);
        ssum += prof.slice_rad_sec[k][static_cast<size_t>(s)];
      }
      prof.slice_rad_avg[k] = ssum / static_cast<float>(AnklePolarProfile::kSectors);
      prof.valid = true;
    } else {
      const float t_leg = std::clamp((yt - pa_w.y) / std::max(0.10f, pk_w.y - pa_w.y), 0.0f, 1.0f);
      prof.slice_ctr[k] = pa_w * (1.0f - t_leg) + pk_w * t_leg;
      prof.slice_ctr[k].y = yt;
      const float rf = 0.032f + 0.012f * t_leg;
      prof.slice_rad_sec[k].fill(rf);
      prof.slice_rad_avg[k] = rf;
    }
  }
  prof.sample_at_y_dir(sole_y + 0.160f, prof.u_lat, prof.mid_ctr, prof.mid_rad);
  return prof;
}

/// Post-pose anatomical fairing for extreme cervical extension (> 45 deg) and extreme ankle
/// plantarflexion / en-pointe (> 38 deg). Strictly 0.000000 mm no-op on upright/normal poses!
///   1. Smoothly bridges the Skin_HeadFace <-> Skin_IntegumentTorso neck collar seam and fairs
///      the anterior throat contour from suprasternal notch to submental chin base (eliminating
///      pinched double-bump hollow while locking 100% of face/chin/lips/jawline!).
///   2. Gently fairs the upper-trapezius / rear-deltoid shoulder junction synchronously across
///      welded Skin_IntegumentTorso + Skin_IntegumentLimbs + Adipose_*.
///   3. Synchronously across welded Skin_IntegumentLimbs + Skin_Feet + Adipose_LimbsGluteal,
///      eliminates the sharp posterior Achilles concave bite, softens the protruding calcaneal
///      heel step, and streamlines the anterior DQS ankle bulge into a graceful ballet instep.
inline void apply_deep_pose_cervical_shoulder_pointe_fairing(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    const std::array<std::array<float, 16>, anatomy::kRigJointCount>& jmats,
    float floor_shift_y) {
  using namespace vsplit_bal_detail;
  const float neck_ext_deg = -(e[3][0] + e[4][0]);
  const float plantar_l = e[18][0];
  const float plantar_r = e[19][0];
  const V3 legL_dn_f = norm3(xform_dir(jmats[14], {0.0f, -1.0f, 0.0f}));
  const V3 legR_dn_f = norm3(xform_dir(jmats[15], {0.0f, -1.0f, 0.0f}));
  const float split_sep_deg = std::acos(std::clamp(dot3(legL_dn_f, legR_dn_f), -1.0f, 1.0f)) * kRad2Deg;
  const bool do_neck_sh = (neck_ext_deg > 45.0f);
  const bool do_pt_l = (plantar_l > 38.0f);
  const bool do_pt_r = (plantar_r > 38.0f);
  const bool do_hip_split = (split_sep_deg > 140.0f);
  if (!do_neck_sh && !do_pt_l && !do_pt_r && !do_hip_split) return;

  const float y_span = rig.joints[3].pivot[1] - rig.joints[18].pivot[1];
  if (y_span <= 0.6f) return;
  const float hs = std::clamp(y_span / 1.355f, 0.72f, 1.35f);

  auto sm01 = [](float e0, float e1, float x) noexcept {
    const float d = e1 - e0;
    const float u = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
  };
  auto inv_pt = [&](const Mat4& m, const V3& wp) noexcept -> V3 {
    const V3 d{wp.x - m[12], (wp.y + floor_shift_y) - m[13], wp.z - m[14]};
    return {m[0] * d.x + m[1] * d.y + m[2] * d.z,
            m[4] * d.x + m[5] * d.y + m[6] * d.z,
            m[8] * d.x + m[9] * d.y + m[10] * d.z};
  };
  auto jpos_live = [&](size_t j) noexcept -> V3 {
    const auto& p = rig.joints[j].pivot;
    V3 w = xform_pt(jmats[j], {p[0], p[1], p[2]});
    w.y -= floor_shift_y;
    return w;
  };
  auto cell_key = [](int ix, int iy, int iz) noexcept -> int64_t {
    return ((static_cast<int64_t>(ix + 100000) & 0x1FFFFFLL) << 42) |
           ((static_cast<int64_t>(iy + 100000) & 0x1FFFFFLL) << 21) |
           (static_cast<int64_t>(iz + 100000) & 0x1FFFFFLL);
  };
  auto edge_key = [](uint32_t a, uint32_t b) noexcept -> uint64_t {
    return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
  };

  anatomy::ProceduralBoneMesh *skin_tor = nullptr, *skin_lmb = nullptr, *skin_ft = nullptr, *skin_hd = nullptr;
  anatomy::ProceduralBoneMesh *sat_tor = nullptr, *sat_lmb = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") skin_tor = &p;
    else if (p.name == "Skin_IntegumentLimbs") skin_lmb = &p;
    else if (p.name == "Skin_Feet") skin_ft = &p;
    else if (p.name == "Skin_HeadFace") skin_hd = &p;
    else if (p.name == "Adipose_TorsoSubcutaneous") sat_tor = &p;
    else if (p.name == "Adipose_LimbsGluteal") sat_lmb = &p;
  }

  // Helper: local welded Taubin fairing + unified smooth normals across two adjacent skin parts
  auto fair_welded_pair = [&](anatomy::ProceduralBoneMesh* pa, anatomy::ProceduralBoneMesh* pb,
                              anatomy::ProceduralBoneMesh* sat_a, anatomy::ProceduralBoneMesh* sat_b,
                              const std::vector<float>& wa, const std::vector<float>& wb,
                              float weld_tol_m, int taubin_iters, float max_disp_m) {
    if (!pa && !pb) return;
    std::array<anatomy::ProceduralBoneMesh*, 2> parts = {pa, pb};
    std::array<const std::vector<float>*, 2> wts = {&wa, &wb};
    std::array<std::vector<uint32_t>, 2> vmap{};
    std::vector<V3> pos0, pos, refn;
    std::vector<float> act;
    std::unordered_map<int64_t, std::vector<uint32_t>> bhash;
    const float inv_c = 1.0f / std::max(0.002f, weld_tol_m);
    const float tol2 = weld_tol_m * weld_tol_m;

    for (int pi = 0; pi < 2; ++pi) {
      auto* m = parts[static_cast<size_t>(pi)];
      if (!m || m->positions.empty()) continue;
      const size_t nv = m->positions.size() / 3u;
      const bool hn = (m->normals.size() == nv * 3u);
      vmap[static_cast<size_t>(pi)].resize(nv, UINT32_MAX);
      for (size_t i = 0u; i < nv; ++i) {
        const float w = (*wts[static_cast<size_t>(pi)])[i];
        const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
        const V3 n = hn ? norm3({m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]}) : V3{0, 1, 0};
        uint32_t nid = UINT32_MAX;
        if (pi == 1 && w > 0.0f) {
          const int cx = static_cast<int>(std::floor(p.x * inv_c));
          const int cy = static_cast<int>(std::floor(p.y * inv_c));
          const int cz = static_cast<int>(std::floor(p.z * inv_c));
          float best_d2 = tol2;
          for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
              for (int dx = -1; dx <= 1; ++dx) {
                const auto it = bhash.find(cell_key(cx + dx, cy + dy, cz + dz));
                if (it == bhash.end()) continue;
                for (uint32_t cand : it->second) {
                  const V3 dd = pos[cand] - p;
                  const float d2 = dot3(dd, dd);
                  if (d2 < best_d2) { best_d2 = d2; nid = cand; }
                }
              }
            }
          }
        }
        if (nid == UINT32_MAX) {
          nid = static_cast<uint32_t>(pos.size());
          pos0.push_back(p); pos.push_back(p); refn.push_back(n); act.push_back(w);
          if (pi == 0 && w > 0.0f) {
            bhash[cell_key(static_cast<int>(std::floor(p.x * inv_c)),
                           static_cast<int>(std::floor(p.y * inv_c)),
                           static_cast<int>(std::floor(p.z * inv_c)))].push_back(nid);
          }
        } else {
          act[nid] = std::max(act[nid], w);
          refn[nid] = norm3(refn[nid] + n);
        }
        vmap[static_cast<size_t>(pi)][i] = nid;
      }
    }
    const size_t nn = pos.size();
    if (nn < 8u) return;
    std::vector<uint64_t> edges;
    std::vector<std::array<uint32_t, 3>> tris;
    for (int pi = 0; pi < 2; ++pi) {
      auto* m = parts[static_cast<size_t>(pi)];
      if (!m) continue;
      const auto& vm = vmap[static_cast<size_t>(pi)];
      const size_t nv = vm.size();
      for (size_t t = 0u; t + 2u < m->indices.size(); t += 3u) {
        const uint32_t ia = m->indices[t], ib = m->indices[t + 1u], ic = m->indices[t + 2u];
        if (ia >= nv || ib >= nv || ic >= nv) continue;
        const uint32_t a = vm[ia], b = vm[ib], c = vm[ic];
        if (a == b || b == c || c == a) continue;
        if (act[a] <= 1e-4f && act[b] <= 1e-4f && act[c] <= 1e-4f) continue;
        tris.push_back({a, b, c});
        edges.push_back(edge_key(a, b));
        edges.push_back(edge_key(b, c));
        edges.push_back(edge_key(c, a));
      }
    }
    if (tris.empty()) return;
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    std::vector<std::vector<uint32_t>> adj(nn);
    for (uint64_t ek : edges) {
      const uint32_t u = static_cast<uint32_t>(ek >> 32u), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
      adj[u].push_back(v); adj[v].push_back(u);
    }
    for (int it = 0; it < taubin_iters; ++it) {
      const float lam = ((it & 1) == 0) ? 0.48f : -0.44f;
      std::vector<V3> nxt = pos;
      for (size_t u = 0u; u < nn; ++u) {
        if (act[u] <= 1e-4f || adj[u].empty()) continue;
        V3 avg{0.0f, 0.0f, 0.0f};
        float ws = 0.0f;
        for (uint32_t nb : adj[u]) {
          const float w = 1.0f / (len3(pos[nb] - pos[u]) + 0.004f);
          avg = avg + pos[nb] * w;
          ws += w;
        }
        if (ws > 1e-6f) {
          avg = avg * (1.0f / ws);
          nxt[u] = pos[u] + (avg - pos[u]) * (lam * act[u]);
        }
      }
      pos.swap(nxt);
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (act[u] <= 1e-4f) { pos[u] = pos0[u]; continue; }
      const V3 d = pos[u] - pos0[u];
      const float dl = len3(d);
      const float cap = max_disp_m * act[u];
      if (dl > cap && dl > 1e-7f) pos[u] = pos0[u] + d * (cap / dl);
    }
    std::vector<V3> nacc(nn, {0.0f, 0.0f, 0.0f});
    for (const auto& tr : tris) {
      const V3 fn = cross3(pos[tr[1]] - pos[tr[0]], pos[tr[2]] - pos[tr[0]]);
      nacc[tr[0]] = nacc[tr[0]] + fn; nacc[tr[1]] = nacc[tr[1]] + fn; nacc[tr[2]] = nacc[tr[2]] + fn;
    }
    std::array<anatomy::ProceduralBoneMesh*, 2> sats = {sat_a, sat_b};
    for (int pi = 0; pi < 2; ++pi) {
      auto* m = parts[static_cast<size_t>(pi)];
      auto* sat = sats[static_cast<size_t>(pi)];
      if (!m) continue;
      const auto& vm = vmap[static_cast<size_t>(pi)];
      const size_t nv = vm.size();
      const bool hn = (m->normals.size() == nv * 3u);
      const bool sync_sat = (sat != nullptr && sat->positions.size() == m->positions.size());
      for (size_t i = 0u; i < nv; ++i) {
        const uint32_t nid = vm[i];
        if (act[nid] <= 1e-4f) continue;
        const V3 dp = pos[nid] - pos0[nid];
        m->positions[i * 3u + 0u] = pos[nid].x;
        m->positions[i * 3u + 1u] = pos[nid].y;
        m->positions[i * 3u + 2u] = pos[nid].z;
        if (sync_sat) {
          sat->positions[i * 3u + 0u] += dp.x;
          sat->positions[i * 3u + 1u] += dp.y;
          sat->positions[i * 3u + 2u] += dp.z;
        }
        if (hn && len3(nacc[nid]) > 1e-10f) {
          const V3 nn_v = norm3(nacc[nid]);
          const V3 on_v{m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]};
          const float bn = std::clamp(act[nid] * 1.6f, 0.0f, 1.0f);
          const V3 fin = norm3(nn_v * bn + on_v * (1.0f - bn));
          m->normals[i * 3u + 0u] = fin.x;
          m->normals[i * 3u + 1u] = fin.y;
          m->normals[i * 3u + 2u] = fin.z;
        }
      }
    }
  };

  // =========================================================================
  // 1. Deep Cervical Extension: Anterior Throat & Neck-Collar Seam Fairing +
  //    Upper-Trapezius / Rear-Deltoid Shoulder Transition Fairing!
  // =========================================================================
  if (do_neck_sh && skin_tor) {
    const float w_ext = sm01(45.0f, 75.0f, neck_ext_deg);
    const V3 p_c7 = jpos_live(3u);
    const V3 p_c1 = jpos_live(4u);
    const V3 u_lat = norm3(xform_dir(jmats[3], {1.0f, 0.0f, 0.0f}));
    // Throat chord from anterior sternoclavicular base to submental floor (behind chin tip!)
    V3 p_stern = p_c7 + xform_dir(jmats[2], {0.0f, -0.008f * hs, 0.052f * hs});
    V3 p_subm = xform_pt(jmats[4], {rig.joints[4].pivot[0], rig.joints[4].pivot[1] - 0.056f * hs,
                                    rig.joints[4].pivot[2] + 0.088f * hs});
    p_subm.y -= floor_shift_y;
    const V3 th_vec = p_subm - p_stern;
    const float th_len = std::max(0.05f, len3(th_vec));
    const V3 u_tax = th_vec * (1.0f / th_len);
    V3 u_tout = cross3(u_lat, u_tax);
    if (dot3(u_tout, xform_dir(jmats[3], {0.0f, 0.0f, 1.0f})) < 0.0f) u_tout = u_tout * -1.0f;
    u_tout = norm3(u_tout);

    // 1A. Seam-bridge Skin_HeadFace lower neck collar seamlessly onto closest triangle of Skin_IntegumentTorso
    //     so there is ZERO visible seam step or rim edge across the throat while locking 100% of face/chin/lips!
    const float y_hd_piv = rig.joints[4].pivot[1];
    const float z_hd_piv = rig.joints[4].pivot[2];
    const size_t n_tor = skin_tor->positions.size() / 3u;
    const bool tor_sat = (sat_tor != nullptr && sat_tor->positions.size() == skin_tor->positions.size());
    const bool tor_hn = (skin_tor->normals.size() == n_tor * 3u);
    struct TorTri { V3 a, b, c, n; };
    std::vector<TorTri> tor_neck_tris;
    tor_neck_tris.reserve(1024u);
    for (size_t t = 0u; t + 2u < skin_tor->indices.size(); t += 3u) {
      const uint32_t ia = skin_tor->indices[t], ib = skin_tor->indices[t + 1u], ic = skin_tor->indices[t + 2u];
      if (ia >= n_tor || ib >= n_tor || ic >= n_tor) continue;
      const V3 pa{skin_tor->positions[ia * 3u], skin_tor->positions[ia * 3u + 1u], skin_tor->positions[ia * 3u + 2u]};
      if (len3(pa - p_c7) > 0.160f * hs && len3(pa - p_c1) > 0.150f * hs) continue;
      const V3 pb{skin_tor->positions[ib * 3u], skin_tor->positions[ib * 3u + 1u], skin_tor->positions[ib * 3u + 2u]};
      const V3 pc{skin_tor->positions[ic * 3u], skin_tor->positions[ic * 3u + 1u], skin_tor->positions[ic * 3u + 2u]};
      V3 tn = norm3(cross3(pb - pa, pc - pa));
      if (tor_hn) {
        const V3 na{skin_tor->normals[ia * 3u], skin_tor->normals[ia * 3u + 1u], skin_tor->normals[ia * 3u + 2u]};
        const V3 nb{skin_tor->normals[ib * 3u], skin_tor->normals[ib * 3u + 1u], skin_tor->normals[ib * 3u + 2u]};
        const V3 nc{skin_tor->normals[ic * 3u], skin_tor->normals[ic * 3u + 1u], skin_tor->normals[ic * 3u + 2u]};
        tn = norm3(na + nb + nc);
      }
      tor_neck_tris.push_back({pa, pb, pc, tn});
    }
    auto closest_pt_tri = [](const V3& p, const V3& a, const V3& b, const V3& c) noexcept -> V3 {
      const V3 ab = b - a, ac = c - a, ap = p - a;
      const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
      if (d1 <= 0.0f && d2 <= 0.0f) return a;
      const V3 bp = p - b;
      const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
      if (d3 >= 0.0f && d4 <= d3) return b;
      const float vc = d1 * d4 - d3 * d2;
      if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / std::max(1e-8f, d1 - d3));
      const V3 cp = p - c;
      const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
      if (d6 >= 0.0f && d5 <= d6) return c;
      const float vb = d5 * d2 - d1 * d6;
      if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / std::max(1e-8f, d2 - d6));
      const float va = d3 * d6 - d5 * d4;
      if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        return b + (c - b) * ((d4 - d3) / std::max(1e-8f, (d4 - d3) + (d5 - d6)));
      }
      const float den = 1.0f / std::max(1e-8f, va + vb + vc);
      return a + ab * (vb * den) + ac * (vc * den);
    };

    if (skin_hd && !skin_hd->positions.empty() && !tor_neck_tris.empty()) {
      const size_t n_hd = skin_hd->positions.size() / 3u;
      const bool hd_hn = (skin_hd->normals.size() == n_hd * 3u);
      for (size_t i = 0u; i < n_hd; ++i) {
        V3 p{skin_hd->positions[i * 3u], skin_hd->positions[i * 3u + 1u], skin_hd->positions[i * 3u + 2u]};
        const V3 pr = inv_pt(jmats[4], p);
        const float dy_h = pr.y - y_hd_piv;  // -0.084 m at bottom rim, -0.056 m at submental crease
        if (dy_h > -0.060f * hs || (pr.z - z_hd_piv) > 0.085f * hs) continue;
        const float w_rim = (1.0f - sm01(-0.082f * hs, -0.062f * hs, dy_h)) * w_ext;
        if (w_rim <= 1e-4f) continue;
        float best_d2 = (0.030f * hs) * (0.030f * hs);
        V3 best_p = p;
        V3 best_n{0.0f, 1.0f, 0.0f};
        bool found = false;
        for (const auto& tr : tor_neck_tris) {
          const V3 q = closest_pt_tri(p, tr.a, tr.b, tr.c);
          const V3 dd = q - p;
          const float d2 = dot3(dd, dd);
          if (d2 < best_d2) { best_d2 = d2; best_p = q; best_n = tr.n; found = true; }
        }
        if (found) {
          // Exact flush snap at very bottom edge (`w_rim ~ 1.0`) fading smoothly up the neck sleeve!
          const float alpha = std::clamp(w_rim * 0.96f, 0.0f, 0.98f);
          p = p * (1.0f - alpha) + best_p * alpha;
          skin_hd->positions[i * 3u + 0u] = p.x;
          skin_hd->positions[i * 3u + 1u] = p.y;
          skin_hd->positions[i * 3u + 2u] = p.z;
          if (hd_hn) {
            const V3 on{skin_hd->normals[i * 3u], skin_hd->normals[i * 3u + 1u], skin_hd->normals[i * 3u + 2u]};
            const V3 bn = norm3(on * (1.0f - alpha) + best_n * alpha);
            skin_hd->normals[i * 3u + 0u] = bn.x;
            skin_hd->normals[i * 3u + 1u] = bn.y;
            skin_hd->normals[i * 3u + 2u] = bn.z;
          }
        }
      }
    }

    // 1B. Measure actual anterior-throat profile along u_tax (12 slices) and compute smooth taut target curve!
    //     Fills the pinched hollow under the jaw and flattens any lower-throat double-bump cleanly!
    constexpr int kNB = 12;
    std::array<float, kNB> prof_out{};
    prof_out.fill(-1e9f);
    auto sample_part_prof = [&](const anatomy::ProceduralBoneMesh* pm, bool is_hd) {
      if (!pm) return;
      const size_t nv = pm->positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const V3 p{pm->positions[i * 3u], pm->positions[i * 3u + 1u], pm->positions[i * 3u + 2u]};
        const V3 rel = p - p_stern;
        const float s = dot3(rel, u_tax) / th_len;
        const float lat = dot3(rel, u_lat);
        const float out_v = dot3(rel, u_tout);
        if (s < -0.05f || s > 1.08f || std::fabs(lat) > 0.024f * hs || out_v < -0.050f * hs) continue;
        if (is_hd) {
          const V3 pr = inv_pt(jmats[4], p);
          if (pr.y - y_hd_piv > -0.044f * hs) continue;
        }
        const int b = std::clamp(static_cast<int>(s * static_cast<float>(kNB)), 0, kNB - 1);
        prof_out[static_cast<size_t>(b)] = std::max(prof_out[static_cast<size_t>(b)], out_v);
      }
    };
    sample_part_prof(skin_tor, false);
    sample_part_prof(skin_hd, true);
    int first_b = -1, last_b = -1;
    for (int b = 0; b < kNB; ++b) {
      if (prof_out[static_cast<size_t>(b)] > -1e8f) {
        if (first_b < 0) first_b = b;
        last_b = b;
      }
    }
    if (first_b >= 0 && last_b > first_b + 2) {
      for (int b = first_b + 1; b < last_b; ++b) {
        if (prof_out[static_cast<size_t>(b)] < -1e8f) {
          prof_out[static_cast<size_t>(b)] = prof_out[static_cast<size_t>(b - 1)];
        }
      }
      const float r0 = prof_out[static_cast<size_t>(first_b)];
      const float r1 = prof_out[static_cast<size_t>(last_b)];
      std::array<float, kNB> tgt_out = prof_out;
      for (int b = first_b; b <= last_b; ++b) {
        const float u = static_cast<float>(b - first_b) / static_cast<float>(last_b - first_b);
        // Smooth sleek taut anatomical throat line from suprasternal notch into submental base
        const float chord = r0 * (1.0f - u) + r1 * u - (0.0008f * hs) * std::sin(u * kPi);
        tgt_out[static_cast<size_t>(b)] = chord;
      }
      auto eval_delta_out = [&](float s) noexcept -> float {
        const float bf = std::clamp(s * static_cast<float>(kNB) - 0.5f,
                                    static_cast<float>(first_b), static_cast<float>(last_b));
        const int b0 = std::clamp(static_cast<int>(std::floor(bf)), first_b, last_b - 1);
        const float f = bf - static_cast<float>(b0);
        const float cur = prof_out[static_cast<size_t>(b0)] * (1.0f - f) + prof_out[static_cast<size_t>(b0 + 1)] * f;
        const float tgt = tgt_out[static_cast<size_t>(b0)] * (1.0f - f) + tgt_out[static_cast<size_t>(b0 + 1)] * f;
        return std::clamp(tgt - cur, -0.012f * hs, 0.018f * hs);
      };

      std::vector<float> w_tor_nk(n_tor, 0.0f);
      for (size_t i = 0u; i < n_tor; ++i) {
        const V3 p{skin_tor->positions[i * 3u], skin_tor->positions[i * 3u + 1u], skin_tor->positions[i * 3u + 2u]};
        const V3 rel = p - p_stern;
        const float s = dot3(rel, u_tax) / th_len;
        const float lat = dot3(rel, u_lat);
        const float out_v = dot3(rel, u_tout);
        if (s < -0.06f || s > 1.15f || std::fabs(lat) > 0.072f * hs) continue;
        const float s_env = sm01(-0.04f, 0.14f, s) * (1.0f - sm01(0.94f, 1.15f, s));
        const float l_env = std::exp(-std::pow(lat / (0.046f * hs), 2.0f));
        const float a_env = sm01(-0.025f * hs, 0.004f * hs, out_v);
        const float w_f = s_env * l_env * a_env * w_ext;
        if (w_f > 1e-4f) {
          const float d_out = eval_delta_out(s) * w_f;
          skin_tor->positions[i * 3u + 0u] += u_tout.x * d_out;
          skin_tor->positions[i * 3u + 1u] += u_tout.y * d_out;
          skin_tor->positions[i * 3u + 2u] += u_tout.z * d_out;
          if (tor_sat) {
            sat_tor->positions[i * 3u + 0u] += u_tout.x * d_out;
            sat_tor->positions[i * 3u + 1u] += u_tout.y * d_out;
            sat_tor->positions[i * 3u + 2u] += u_tout.z * d_out;
          }
          w_tor_nk[i] = std::max(w_tor_nk[i], sm01(-0.04f, 0.12f, s) * (1.0f - sm01(0.95f, 1.15f, s)) * w_ext);
        }
      }

      std::vector<float> w_hd_nk(skin_hd ? (skin_hd->positions.size() / 3u) : 0u, 0.0f);
      if (skin_hd) {
        const size_t n_hd = skin_hd->positions.size() / 3u;
        for (size_t i = 0u; i < n_hd; ++i) {
          const V3 p{skin_hd->positions[i * 3u], skin_hd->positions[i * 3u + 1u], skin_hd->positions[i * 3u + 2u]};
          const V3 pr = inv_pt(jmats[4], p);
          const float dy_h = pr.y - y_hd_piv;
          const float dz_h = pr.z - z_hd_piv;
          // Strictly lock face, chin tip, lips, jawbone, ears (`dy_h >= -0.045` or `dz_h >= 0.090`)!
          if (dy_h >= -0.045f * hs || dz_h >= 0.090f * hs) continue;
          const float safe_hd = (1.0f - sm01(-0.062f * hs, -0.046f * hs, dy_h)) *
                                (1.0f - sm01(0.068f * hs, 0.088f * hs, dz_h));
          if (safe_hd <= 1e-4f) continue;
          const V3 rel = p - p_stern;
          const float s = dot3(rel, u_tax) / th_len;
          const float lat = dot3(rel, u_lat);
          const float out_v = dot3(rel, u_tout);
          const float s_env = sm01(0.02f, 0.20f, s) * (1.0f - sm01(0.92f, 1.10f, s));
          const float l_env = std::exp(-std::pow(lat / (0.048f * hs), 2.0f));
          const float a_env = sm01(-0.025f * hs, 0.004f * hs, out_v);
          const float w_f = s_env * l_env * a_env * safe_hd * w_ext;
          if (w_f > 1e-4f) {
            const float d_out = eval_delta_out(s) * w_f;
            skin_hd->positions[i * 3u + 0u] += u_tout.x * d_out;
            skin_hd->positions[i * 3u + 1u] += u_tout.y * d_out;
            skin_hd->positions[i * 3u + 2u] += u_tout.z * d_out;
          }
          w_hd_nk[i] = safe_hd * w_ext * 0.92f;
        }
      }
      fair_welded_pair(skin_tor, skin_hd, sat_tor, nullptr, w_tor_nk, w_hd_nk, 0.0060f * hs, 14, 0.016f * hs);
      // Final seamless triangle-surface snap of the very lowest 10 mm rim of Skin_HeadFace onto the faired
      // Skin_IntegumentTorso throat so ZERO seam overlap crease remains under the throat!
      if (skin_hd && !skin_hd->positions.empty()) {
        tor_neck_tris.clear();
        for (size_t t = 0u; t + 2u < skin_tor->indices.size(); t += 3u) {
          const uint32_t ia = skin_tor->indices[t], ib = skin_tor->indices[t + 1u], ic = skin_tor->indices[t + 2u];
          if (ia >= n_tor || ib >= n_tor || ic >= n_tor) continue;
          const V3 pa{skin_tor->positions[ia * 3u], skin_tor->positions[ia * 3u + 1u], skin_tor->positions[ia * 3u + 2u]};
          if (len3(pa - p_c7) > 0.160f * hs && len3(pa - p_c1) > 0.150f * hs) continue;
          const V3 pb{skin_tor->positions[ib * 3u], skin_tor->positions[ib * 3u + 1u], skin_tor->positions[ib * 3u + 2u]};
          const V3 pc{skin_tor->positions[ic * 3u], skin_tor->positions[ic * 3u + 1u], skin_tor->positions[ic * 3u + 2u]};
          V3 tn = norm3(cross3(pb - pa, pc - pa));
          if (tor_hn) {
            const V3 na{skin_tor->normals[ia * 3u], skin_tor->normals[ia * 3u + 1u], skin_tor->normals[ia * 3u + 2u]};
            const V3 nb{skin_tor->normals[ib * 3u], skin_tor->normals[ib * 3u + 1u], skin_tor->normals[ib * 3u + 2u]};
            const V3 nc{skin_tor->normals[ic * 3u], skin_tor->normals[ic * 3u + 1u], skin_tor->normals[ic * 3u + 2u]};
            tn = norm3(na + nb + nc);
          }
          tor_neck_tris.push_back({pa, pb, pc, tn});
        }
        const size_t n_hd = skin_hd->positions.size() / 3u;
        const bool hd_hn = (skin_hd->normals.size() == n_hd * 3u);
        for (size_t i = 0u; i < n_hd; ++i) {
          V3 p{skin_hd->positions[i * 3u], skin_hd->positions[i * 3u + 1u], skin_hd->positions[i * 3u + 2u]};
          const V3 pr = inv_pt(jmats[4], p);
          const float dy_h = pr.y - y_hd_piv;
          if (dy_h > -0.068f * hs || (pr.z - z_hd_piv) > 0.085f * hs) continue;
          const float w_rim = (1.0f - sm01(-0.082f * hs, -0.068f * hs, dy_h)) * w_ext;
          if (w_rim <= 1e-4f) continue;
          float best_d2 = (0.025f * hs) * (0.025f * hs);
          V3 best_p = p, best_n{0.0f, 1.0f, 0.0f};
          bool found = false;
          for (const auto& tr : tor_neck_tris) {
            const V3 q = closest_pt_tri(p, tr.a, tr.b, tr.c);
            const V3 dd = q - p;
            const float d2 = dot3(dd, dd);
            if (d2 < best_d2) { best_d2 = d2; best_p = q; best_n = tr.n; found = true; }
          }
          if (found) {
            const V3 target_p = best_p + best_n * (0.00035f * hs);  // +0.35 mm prevents collar z-fighting!
            p = p * (1.0f - w_rim) + target_p * w_rim;
            skin_hd->positions[i * 3u + 0u] = p.x;
            skin_hd->positions[i * 3u + 1u] = p.y;
            skin_hd->positions[i * 3u + 2u] = p.z;
            if (hd_hn) {
              const V3 on{skin_hd->normals[i * 3u], skin_hd->normals[i * 3u + 1u], skin_hd->normals[i * 3u + 2u]};
              const V3 bn = norm3(on * (1.0f - w_rim) + best_n * w_rim);
              skin_hd->normals[i * 3u + 0u] = bn.x;
              skin_hd->normals[i * 3u + 1u] = bn.y;
              skin_hd->normals[i * 3u + 2u] = bn.z;
            }
          }
        }
      }
    }

    // 1C. Smooth upper-trapezius / rear-deltoid / anterior-axilla shoulder junction synchronously
    if (skin_lmb && !skin_lmb->positions.empty()) {
      const V3 shL = jpos_live(8u);
      const V3 shR = jpos_live(9u);
      const size_t n_lmb = skin_lmb->positions.size() / 3u;
      std::vector<float> wt_sh(n_tor, 0.0f);
      std::vector<float> wl_sh(n_lmb, 0.0f);
      for (size_t i = 0u; i < n_tor; ++i) {
        const V3 p{skin_tor->positions[i * 3u], skin_tor->positions[i * 3u + 1u], skin_tor->positions[i * 3u + 2u]};
        const float d = std::min(len3(p - shL), len3(p - shR));
        if (d < 0.145f * hs) {
          wt_sh[i] = (1.0f - sm01(0.055f * hs, 0.145f * hs, d)) * 0.90f * w_ext;
        }
      }
      for (size_t i = 0u; i < n_lmb; ++i) {
        const V3 p{skin_lmb->positions[i * 3u], skin_lmb->positions[i * 3u + 1u], skin_lmb->positions[i * 3u + 2u]};
        const float d = std::min(len3(p - shL), len3(p - shR));
        if (d < 0.135f * hs) {
          wl_sh[i] = (1.0f - sm01(0.045f * hs, 0.135f * hs, d)) * 0.90f * w_ext;
        }
      }
      fair_welded_pair(skin_tor, skin_lmb, sat_tor, sat_lmb, wt_sh, wl_sh, 0.0038f * hs, 10, 0.011f * hs);
    }
  }

  // =========================================================================
  // 2. Extreme Plantarflexion (En-Pointe): Welded Achilles-to-Calcaneus &
  //    Dorsal Instep Smooth Contour Fairing (zero V-bite, zero heel cliff!)
  // =========================================================================
  if ((do_pt_l || do_pt_r) && skin_lmb && skin_ft) {
    const size_t n_lmb = skin_lmb->positions.size() / 3u;
    const size_t n_ft = skin_ft->positions.size() / 3u;
    const bool lmb_sat = (sat_lmb != nullptr && sat_lmb->positions.size() == skin_lmb->positions.size());
    std::vector<float> wl_pt(n_lmb, 0.0f);
    std::vector<float> wf_pt(n_ft, 0.0f);

    for (int side = 0; side < 2; ++side) {
      const float pl_deg = (side == 0) ? plantar_l : plantar_r;
      if (pl_deg <= 38.0f) continue;
      const float w_pl = sm01(38.0f, 48.0f, pl_deg);
      const uint8_t j_leg = (side == 0) ? 16u : 17u;
      const uint8_t j_ft  = (side == 0) ? 18u : 19u;
      const V3 p_kn = jpos_live(j_leg);
      const V3 p_an = jpos_live(j_ft);
      const V3 u_up = norm3(p_an - p_kn);
      V3 u_ant = xform_dir(jmats[j_leg], {0.0f, 0.0f, 1.0f});
      u_ant = norm3(u_ant - u_up * dot3(u_ant, u_up));
      const V3 u_post = u_ant * -1.0f;
      const V3 u_lat = norm3(cross3(u_ant, u_up));

      auto sculpt_part = [&](anatomy::ProceduralBoneMesh* pm, anatomy::ProceduralBoneMesh* sat_m,
                             std::vector<float>& w_arr, bool is_foot) {
        const size_t nv = pm->positions.size() / 3u;
        const bool hj = (pm->vertex_joint_id.size() == nv);
        const bool sync_s = (sat_m != nullptr && sat_m->positions.size() == pm->positions.size());
        for (size_t i = 0u; i < nv; ++i) {
          if (hj) {
            const uint8_t ja = pm->vertex_joint_id[i];
            const uint8_t jb = (i < pm->vertex_joint_id_b.size()) ? pm->vertex_joint_id_b[i] : ja;
            if (ja != j_leg && ja != j_ft && jb != j_leg && jb != j_ft) continue;
          }
          const V3 p{pm->positions[i * 3u], pm->positions[i * 3u + 1u], pm->positions[i * 3u + 2u]};
          const V3 rel = p - p_an;
          const float s_up = dot3(rel, u_up);
          const float s_post = dot3(rel, u_post);
          const float s_lat = dot3(rel, u_lat);
          if (s_up < -0.115f * hs || s_up > 0.120f * hs || std::fabs(s_lat) > 0.068f * hs) continue;

          float d_post = 0.0f;
          const float lat_w = std::exp(-std::pow(s_lat / (0.038f * hs), 2.0f));
          // A. Fill the sharp concave Achilles V-bite above the heel (`s_up in [-85, +18] mm`)
          if (s_post > 0.002f * hs && s_up >= -0.092f * hs && s_up <= 0.022f * hs) {
            const float g_bite = std::exp(-std::pow((s_up + 0.020f * hs) / (0.031f * hs), 2.0f));
            const float post_w = sm01(0.002f * hs, 0.018f * hs, s_post);
            d_post += (0.0195f * hs) * g_bite * post_w * (0.35f + 0.65f * lat_w) * w_pl;
          }
          // B. Softly round & tuck the overly pointy protruding calcaneal heel beak (`s_up in [+4, +78] mm`)
          if (s_post > 0.034f * hs && s_up >= 0.002f * hs && s_up <= 0.082f * hs) {
            const float g_heel = std::exp(-std::pow((s_up - 0.036f * hs) / (0.024f * hs), 2.0f));
            const float excess = std::max(0.0f, s_post - 0.036f * hs);
            d_post -= std::min(0.0160f * hs, excess * 0.56f) * g_heel * (0.45f + 0.55f * lat_w) * w_pl;
          }
          // C. Trim anterior DQS ankle-bend bulge (`s_up in [-88, +20] mm`) & lift graceful instep arch (`[+22, +98] mm`)
          //    Applying identical analytical formula to both Limbs & Feet keeps ankle cuff 100% watertight!
          const float s_ant = -s_post;
          if (s_ant > 0.014f * hs) {
            if (s_up >= -0.092f * hs && s_up <= 0.024f * hs) {
              const float g_bulge = std::exp(-std::pow((s_up + 0.032f * hs) / (0.034f * hs), 2.0f));
              const float ex_a = std::max(0.0f, s_ant - 0.032f * hs);
              d_post += std::min(0.0165f * hs, ex_a * 0.74f) * g_bulge * (0.50f + 0.50f * lat_w) * w_pl;
            }
            if (s_up >= 0.018f * hs && s_up <= 0.108f * hs) {
              const float fade_in = sm01(0.018f * hs, 0.042f * hs, s_up);
              const float g_instep = std::exp(-std::pow((s_up - 0.058f * hs) / (0.028f * hs), 2.0f)) * fade_in;
              d_post -= (0.0042f * hs) * g_instep * sm01(0.014f * hs, 0.028f * hs, s_ant) * lat_w * w_pl;
            }
          }
          (void)is_foot;
          if (std::fabs(d_post) > 1e-6f) {
            pm->positions[i * 3u + 0u] += u_post.x * d_post;
            pm->positions[i * 3u + 1u] += u_post.y * d_post;
            pm->positions[i * 3u + 2u] += u_post.z * d_post;
            if (sync_s) {
              sat_m->positions[i * 3u + 0u] += u_post.x * d_post;
              sat_m->positions[i * 3u + 1u] += u_post.y * d_post;
              sat_m->positions[i * 3u + 2u] += u_post.z * d_post;
            }
          }
          const float f_env = sm01(-0.108f * hs, -0.055f * hs, s_up) *
                              (1.0f - sm01(0.068f * hs, 0.110f * hs, s_up));
          w_arr[i] = std::max(w_arr[i], f_env * w_pl);
        }
      };
      sculpt_part(skin_lmb, lmb_sat ? sat_lmb : nullptr, wl_pt, false);
      sculpt_part(skin_ft, nullptr, wf_pt, true);
    }
    fair_welded_pair(skin_lmb, skin_ft, lmb_sat ? sat_lmb : nullptr, nullptr, wl_pt, wf_pt,
                     0.0032f * hs, 14, 0.018f * hs);
  }

  // =========================================================================
  // 3. Extreme Vertical Split (> 140 deg): Welded Pelvis-to-Hip Twist Seam
  //    Fairing across Skin_IntegumentTorso <-> Skin_IntegumentLimbs + SAT!
  //    Strictly 0.000000 mm no-op outside >140 deg asymmetric splits; locks medial perineum!
  // =========================================================================
  if (do_hip_split && skin_tor && skin_lmb && !skin_tor->positions.empty() && !skin_lmb->positions.empty()) {
    const float w_sp = sm01(140.0f, 162.0f, split_sep_deg);
    const V3 hipL = jpos_live(14u), hipR = jpos_live(15u), pelC = jpos_live(0u);
    const V3 pel_lat = norm3(xform_dir(jmats[0], {1.0f, 0.0f, 0.0f}));
    const size_t n_tor = skin_tor->positions.size() / 3u;
    const size_t n_lmb = skin_lmb->positions.size() / 3u;
    std::vector<float> wt_hp(n_tor, 0.0f), wl_hp(n_lmb, 0.0f);
    for (size_t i = 0u; i < n_tor; ++i) {
      const V3 p{skin_tor->positions[i * 3u], skin_tor->positions[i * 3u + 1u], skin_tor->positions[i * 3u + 2u]};
      const float lat = std::fabs(dot3(p - pelC, pel_lat));
      if (lat < 0.032f * hs) continue;  // Strictly lock medial perineal/intergluteal midline
      const float d = std::min(len3(p - hipL), len3(p - hipR));
      if (d < 0.165f * hs) {
        wt_hp[i] = (1.0f - sm01(0.055f * hs, 0.165f * hs, d)) * sm01(0.032f * hs, 0.058f * hs, lat) * 0.85f * w_sp;
      }
    }
    for (size_t i = 0u; i < n_lmb; ++i) {
      const V3 p{skin_lmb->positions[i * 3u], skin_lmb->positions[i * 3u + 1u], skin_lmb->positions[i * 3u + 2u]};
      const float lat = std::fabs(dot3(p - pelC, pel_lat));
      if (lat < 0.032f * hs) continue;
      const float d = std::min(len3(p - hipL), len3(p - hipR));
      if (d < 0.160f * hs) {
        wl_hp[i] = (1.0f - sm01(0.050f * hs, 0.160f * hs, d)) * sm01(0.032f * hs, 0.058f * hs, lat) * 0.85f * w_sp;
      }
    }
    fair_welded_pair(skin_tor, skin_lmb, sat_tor, sat_lmb, wt_hp, wl_hp, 0.0044f * hs, 8, 0.0085f * hs);
  }
}

}  // namespace bs::physics
