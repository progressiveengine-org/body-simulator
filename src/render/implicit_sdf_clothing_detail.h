// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Zero-Triangle Analytical SDF Garment Shell, Sculpted Hannah Anatomy, Layered Blonde Hair,
 * and Micro-Ribbed Fabric Material Evaluator (`bs_render`).
 *
 * Strictly triangle-free (0 triangles created, stored, or traced) with 100% CPU/GPU parity:
 *   1. Truly separated layered 3D analytical garment shell (`SharpUnion` `min(d_body, d_garment)`,
 *      ZERO skin-cloth fusion!) built solely from exact 1-Lipschitz `RoundedCone`s and near-spherical
 *      `Ellipsoid`s fitted directly to torso-only `smin`-blended skin (+1.8..+3.6 mm proud across
 *      bodice, bust, waist, pelvis, glutes & straps), plus the exact analytical thin-shell equation
 *      `d_garment = max(|d_body - cloth_offset(p)| - half_thick, d_cutout_mask(p))` supporting both
 *      `HannahWhiteSwimsuit` (deep U-scoop neckline, racerback Y-straps, armholes, high-cut legs)
 *      and `HannahWhiteUnderwear` (two-piece bralette + panties) with +0.9 mm rolled binding piping.
 *   2. Higher-fidelity sculpted anatomical silhouette proportional to Hannah's 1.690 m `BODY_3D`
 *      metrics (clavicles, scapulae, iliac contour, teardrop breasts, athletic glutes, refined oval
 *      feminine face with hooded eyelids, slender nose, Cupid's bow lips, multi-ray hands & feet).
 *   3. Dense layered blonde hair canopy (tucked scalp base, lush parted frontal & temple sweeps,
 *      hair-tie ring, wavy hanging ponytail, symmetrical arched eyebrows & dark upper lash line).
 *   4. Micro-ribbed white Lycra/cotton sheen, weave bump & edge grazing sheen for `implicit_hero_pathtracer`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "render/implicit_sdf_renderer.h"

namespace bs::render::sdf_detail {

constexpr float kPiD = 3.14159265358979323846f;
constexpr float kDegD = kPiD / 180.0f;

enum class AnalyticGarmentStyle : uint8_t { HannahWhiteSwimsuit = 0u, HannahWhiteUnderwear = 1u };

struct AnalyticGarmentConfig {
  AnalyticGarmentStyle style = AnalyticGarmentStyle::HannahWhiteSwimsuit;
  float cloth_offset_min_m = 0.0016f, cloth_offset_max_m = 0.0028f;
  float half_thick_m = 0.00085f, piping_ridge_m = 0.00090f;
  std::array<float, 3> albedo_linear{0.85f, 0.87f, 0.90f};
};

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
struct M3 { V3 c0{1.0f, 0.0f, 0.0f}, c1{0.0f, 1.0f, 0.0f}, c2{0.0f, 0.0f, 1.0f}; };
struct Xf { V3 pos{}; M3 rot{}; };
struct TorsoRigFrame { Xf pelvis{}, lumbar{}, thorax{}; float scale = 1.0f; bool female = true; };
struct AnalyticGarmentEval { float d_garment = 1e6f, d_cutout = 1e6f, cloth_offset_m = 0.0020f, piping_01 = 0.0f, shade_mul = 1.0f; };

inline V3 v3_of(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> arr_of(V3 v) noexcept { return {v.x, v.y, v.z}; }
inline V3 v_add(V3 a, V3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 v_sub(V3 a, V3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 v_mul(V3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 v_min(V3 a, V3 b) noexcept { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline V3 v_max(V3 a, V3 b) noexcept { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline float v_dot(V3 a, V3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float v_len(V3 a) noexcept { return std::sqrt(std::max(0.0f, v_dot(a, a))); }
inline V3 v_cross(V3 a, V3 b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 v_norm(V3 a, V3 fb = {0.0f, 1.0f, 0.0f}) noexcept { const float l2 = v_dot(a, a); return (l2 > 1e-16f) ? v_mul(a, 1.0f / std::sqrt(l2)) : fb; }
inline V3 v_lerp(V3 a, V3 b, float t) noexcept { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }
inline float c01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float mixf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float sstep(float e0, float e1, float x) noexcept {
  const float d = e1 - e0, t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : c01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline float sgn_nz(float x) noexcept { return (x < 0.0f) ? -1.0f : 1.0f; }
inline void smin_c2(float a, float b, float k, float& out_d, float& out_h) noexcept {
  smin_cubic(a, b, k, out_d, out_h);
}
inline void smax_c2(float a, float b, float k, float& out_d, float& out_h) noexcept {
  smax_cubic(a, b, k, out_d, out_h);
}
// Delicate micro-ambient occlusion strictly at the separated white Lycra swimsuit-to-skin hem (0..4.5 mm).
inline float eval_garment_skin_edge_ao(float d_garment_m) noexcept {
  if (d_garment_m <= 0.0f || d_garment_m >= 0.0048f) return 1.0f;
  const float u = c01(d_garment_m / 0.0048f);
  const float sm = u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
  return 0.82f + 0.18f * sm;
}
inline float hash3(V3 p) noexcept { const float s = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453123f; return s - std::floor(s); }
inline float noise3(V3 p) noexcept {
  const V3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
  V3 f{p.x - i.x, p.y - i.y, p.z - i.z};
  f = {f.x * f.x * (3.0f - 2.0f * f.x), f.y * f.y * (3.0f - 2.0f * f.y), f.z * f.z * (3.0f - 2.0f * f.z)};
  return mixf(mixf(mixf(hash3(i), hash3({i.x + 1.0f, i.y, i.z}), f.x), mixf(hash3({i.x, i.y + 1.0f, i.z}), hash3({i.x + 1.0f, i.y + 1.0f, i.z}), f.x), f.y),
              mixf(mixf(hash3({i.x, i.y, i.z + 1.0f}), hash3({i.x + 1.0f, i.y, i.z + 1.0f}), f.x), mixf(hash3({i.x, i.y + 1.0f, i.z + 1.0f}), hash3({i.x + 1.0f, i.y + 1.0f, i.z + 1.0f}), f.x), f.y), f.z);
}
inline V3 m3_vec(const M3& m, V3 v) noexcept { return {m.c0.x * v.x + m.c1.x * v.y + m.c2.x * v.z, m.c0.y * v.x + m.c1.y * v.y + m.c2.y * v.z, m.c0.z * v.x + m.c1.z * v.y + m.c2.z * v.z}; }
inline V3 m3_tvec(const M3& m, V3 v) noexcept { return {v_dot(m.c0, v), v_dot(m.c1, v), v_dot(m.c2, v)}; }
inline M3 m3_mul(const M3& a, const M3& b) noexcept { return {m3_vec(a, b.c0), m3_vec(a, b.c1), m3_vec(a, b.c2)}; }
inline M3 m3_euler_deg(const std::array<float, 3>& d) noexcept {
  const float cx = std::cos(d[0] * kDegD), sx = std::sin(d[0] * kDegD), cy = std::cos(d[1] * kDegD), sy = std::sin(d[1] * kDegD), cz = std::cos(d[2] * kDegD), sz = std::sin(d[2] * kDegD);
  return m3_mul({{cz, sz, 0.0f}, {0.0f - sz, cz, 0.0f}, {0.0f, 0.0f, 1.0f}},
                m3_mul({{cy, 0.0f, 0.0f - sy}, {0.0f, 1.0f, 0.0f}, {sy, 0.0f, cy}}, {{1.0f, 0.0f, 0.0f}, {0.0f, cx, sx}, {0.0f, 0.0f - sx, cx}}));
}
inline V3 xf_world(const Xf& x, V3 loc) noexcept { return v_add(x.pos, m3_vec(x.rot, loc)); }
inline V3 xf_local(const Xf& x, V3 w) noexcept { return m3_tvec(x.rot, v_sub(w, x.pos)); }
inline float bend_angle_rad(const std::array<float, 3>& d) noexcept { return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) * kDegD; }

inline bool is_garment_mat_id(uint32_t mid) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  return mid == static_cast<uint32_t>(M::ModestyGarment) || mid == static_cast<uint32_t>(M::ClothLayer0Cotton) ||
         mid == static_cast<uint32_t>(M::ClothLayer1Shirt) || mid == static_cast<uint32_t>(M::ClothLayer3Accent);
}
inline bool is_body_skin_mat_id(uint32_t mid) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  return mid == static_cast<uint32_t>(M::HumanSkin) || mid == static_cast<uint32_t>(M::LipMucosa);
}
inline float sd_box_d(V3 p, V3 mn, V3 mx) noexcept {
  const V3 c = v_mul(v_add(mn, mx), 0.5f), h = v_mul(v_sub(mx, mn), 0.5f);
  const V3 q{std::fabs(p.x - c.x) - h.x, std::fabs(p.y - c.y) - h.y, std::fabs(p.z - c.z) - h.z};
  return v_len({std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)}) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
}

inline float eval_prim_d(const ImplicitPrimitive& pr, V3 p) noexcept {
  const V3 p0 = v3_of(pr.p0);
  if (pr.kind == ImplicitPrimitiveKind::Sphere) return v_len(v_sub(p, p0)) - pr.r0;
  if (pr.kind == ImplicitPrimitiveKind::Capsule) {
    const V3 pa = v_sub(p, p0), ba = v_sub(v3_of(pr.p1), p0);
    const float b2 = v_dot(ba, ba), h = (b2 > 1e-12f) ? c01(v_dot(pa, ba) / b2) : 0.0f;
    return v_len(v_sub(pa, v_mul(ba, h))) - pr.r0;
  }
  if (pr.kind == ImplicitPrimitiveKind::RoundedCone) {
    const V3 p1 = v3_of(pr.p1), ba = v_sub(p1, p0);
    const float l2 = v_dot(ba, ba);
    if (l2 < 1e-10f) return v_len(v_sub(p, p0)) - std::max(pr.r0, pr.r1);
    const float rr = pr.r0 - pr.r1, a2 = l2 - rr * rr;
    if (a2 <= 1e-10f) return (pr.r0 >= pr.r1) ? (v_len(v_sub(p, p0)) - pr.r0) : (v_len(v_sub(p, p1)) - pr.r1);
    const float il2 = 1.0f / l2;
    const V3 pa = v_sub(p, p0);
    const float y = v_dot(pa, ba), z = y - l2;
    const V3 xv = v_sub(v_mul(pa, l2), v_mul(ba, y));
    const float x2 = v_dot(xv, xv), y2 = y * y * l2, z2 = z * z * l2, k = sgn_nz(rr) * rr * rr * x2;
    if (sgn_nz(z) * a2 * z2 > k) return std::sqrt(std::max(0.0f, x2 + z2)) * il2 - pr.r1;
    if (sgn_nz(y) * a2 * y2 < k) return std::sqrt(std::max(0.0f, x2 + y2)) * il2 - pr.r0;
    return (std::sqrt(std::max(0.0f, x2 * a2 * il2)) + y * rr) * il2 - pr.r0;
  }
  const V3 rel = v_sub(p, p0), q{v_dot(rel, v3_of(pr.axis_x)), v_dot(rel, v3_of(pr.axis_y)), v_dot(rel, v3_of(pr.axis_z))};
  if (pr.kind == ImplicitPrimitiveKind::Torus) {
    const float qxz = std::sqrt(q.x * q.x + q.z * q.z) - pr.r0;
    return std::sqrt(qxz * qxz + q.y * q.y) - pr.r1;
  }
  const V3 rad{std::max(1e-4f, pr.p1[0]), std::max(1e-4f, pr.p1[1]), std::max(1e-4f, pr.p1[2])};
  const float k0 = v_len({q.x / rad.x, q.y / rad.y, q.z / rad.z});
  if (k0 < 1e-6f) return 0.0f - std::min(rad.x, std::min(rad.y, rad.z));
  return k0 * (k0 - 1.0f) / std::max(v_len({q.x / (rad.x * rad.x), q.y / (rad.y * rad.y), q.z / (rad.z * rad.z)}), 1e-8f);
}

inline void calc_prim_bounds(ImplicitPrimitive& pr) noexcept {
  const float pad = pr.blend_k + 0.005f;
  V3 mn{}, mx{};
  if (pr.kind == ImplicitPrimitiveKind::Sphere) {
    const float r = pr.r0 + pad; mn = v_sub(v3_of(pr.p0), {r, r, r}); mx = v_add(v3_of(pr.p0), {r, r, r});
  } else if (pr.kind == ImplicitPrimitiveKind::Capsule || pr.kind == ImplicitPrimitiveKind::RoundedCone) {
    const float r = std::max(pr.r0, pr.r1) + pad;
    mn = v_sub(v_min(v3_of(pr.p0), v3_of(pr.p1)), {r, r, r}); mx = v_add(v_max(v3_of(pr.p0), v3_of(pr.p1)), {r, r, r});
  } else {
    const float r = ((pr.kind == ImplicitPrimitiveKind::Torus) ? (pr.r0 + pr.r1) : std::max(pr.p1[0], std::max(pr.p1[1], pr.p1[2]))) + pad;
    mn = v_sub(v3_of(pr.p0), {r, r, r}); mx = v_add(v3_of(pr.p0), {r, r, r});
  }
  pr.bmin = arr_of(mn); pr.bmax = arr_of(mx);
}

inline float eval_analytic_body_prefix_sdf(const ImplicitScene& scene, size_t limit, const std::array<float, 3>& p_arr) noexcept {
  const V3 p = v3_of(p_arr);
  const size_t n = std::min(limit, scene.primitives.size());
  float d_acc = 1e6f;
  for (size_t i = 0u; i < n; ++i) {
    const auto& pr = scene.primitives[i];
    if (!is_body_skin_mat_id(pr.mat_id)) continue;
    if (d_acc < 1e5f && pr.blend_op != ImplicitBlendOp::SmoothIntersect) {
      const float lb = sd_box_d(p, v3_of(pr.bmin), v3_of(pr.bmax));
      if (pr.blend_op == ImplicitBlendOp::SmoothSubtract) { if (lb > pr.blend_k + 0.02f) continue; }
      else if (lb > d_acc + pr.blend_k + 0.002f) continue;
    }
    const float dp = eval_prim_d(pr, p);
    if (d_acc > 1e5f) d_acc = dp;
    else if (pr.blend_op == ImplicitBlendOp::SmoothUnion) { float nd = 0.0f, h = 0.0f; smin_cubic(d_acc, dp, pr.blend_k, nd, h); d_acc = nd; }
    else if (pr.blend_op == ImplicitBlendOp::SmoothSubtract) { float nd = 0.0f, h = 0.0f; smax_cubic(d_acc, 0.0f - dp, pr.blend_k, nd, h); d_acc = nd; }
    else if (pr.blend_op == ImplicitBlendOp::SmoothIntersect) { float nd = 0.0f, h = 0.0f; smax_cubic(d_acc, dp, pr.blend_k, nd, h); d_acc = nd; }
    else if (dp < d_acc) d_acc = dp;
  }
  return d_acc;
}
inline float eval_analytic_body_only_sdf(const ImplicitScene& scene, const std::array<float, 3>& p_arr) noexcept {
  return eval_analytic_body_prefix_sdf(scene, scene.primitives.size(), p_arr);
}
inline float eval_analytic_garment_only_sdf(const ImplicitScene& scene, const std::array<float, 3>& p_arr) noexcept {
  const V3 p = v3_of(p_arr);
  float d_acc = 1e6f;
  for (const auto& pr : scene.primitives) {
    if (!is_garment_mat_id(pr.mat_id)) continue;
    if (d_acc < 1e5f && sd_box_d(p, v3_of(pr.bmin), v3_of(pr.bmax)) > d_acc + 0.002f) continue;
    const float dp = eval_prim_d(pr, p);
    if (dp < d_acc) d_acc = dp;
  }
  return d_acc;
}

// ---------------------------------------------------------------------------
// 1. Exact Analytical Thin-Shell Garment Equation & Cutout Mask Evaluator
// ---------------------------------------------------------------------------

inline void map_to_canonical_torso(const TorsoRigFrame& rig, V3 p, float& xh, float& yh, float& zh) noexcept {
  const float inv_s = 1.0f / std::max(0.25f, rig.scale);
  const V3 lp = xf_local(rig.pelvis, p), lt = xf_local(rig.thorax, p);
  const float yp = 0.915f + lp.y * inv_s, yt = 1.175f + lt.y * inv_s, wt = sstep(0.960f, 1.155f, 0.5f * (yp + yt));
  xh = mixf(lp.x * inv_s, lt.x * inv_s, wt); yh = mixf(yp, yt, wt); zh = mixf(lp.z * inv_s, lt.z * inv_s, wt);
}

inline float eval_swimsuit_cutout_m(float xh, float yh, float zh, float sc) noexcept {
  const float ax = std::fabs(xh), w_f = sstep(-0.025f, 0.025f, zh), w_af = sstep(-0.042f, 0.042f, zh);
  const float d_top = yh - 1.448f, d_nc = mixf(-0.060f, (1.02f - std::hypot(xh / 0.064f, zh / 0.064f)) * 0.064f, sstep(1.370f, 1.415f, yh));
  const float dy_hi = std::max(0.0f, 1.440f - yh);
  const float d_nf_u = (1.0f - std::pow(std::pow(ax / 0.072f, 2.25f) + std::pow(dy_hi / 0.132f, 2.25f), 1.0f / 2.25f)) * 0.085f;
  const float d_nf = mixf(-0.060f, mixf(d_nf_u, 0.072f - ax, sstep(1.432f, 1.444f, yh)), sstep(1.230f, 1.265f, yh));
  const float d_nb_u = (1.0f - std::pow(std::pow(ax / 0.072f, 1.65f) + std::pow(dy_hi / 0.102f, 1.90f), 1.0f / 1.78f)) * 0.070f;
  const float d_nb = mixf(-0.060f, mixf(d_nb_u, 0.072f - ax, sstep(1.432f, 1.444f, yh)), sstep(1.290f, 1.320f, yh));
  const float d_af = mixf(-0.060f, ax - (0.106f + 0.050f * std::pow(1.0f - c01((yh - 1.185f) / 0.255f), 1.90f)), sstep(1.168f, 1.260f, yh));
  const float x_ab_hi = 0.044f + 0.062f * std::pow(c01((yh - 1.295f) / 0.145f), 1.38f);
  const float x_ab_lo = 0.044f + 0.112f * std::pow(c01((1.295f - yh) / 0.110f), 1.95f);
  const float x_ab = mixf(x_ab_lo, x_ab_hi, sstep(1.280f, 1.310f, yh));
  const float d_ab = mixf(-0.060f, ax - x_ab, sstep(1.168f, 1.245f, yh));
  const float d_arm = mixf(mixf(d_ab, d_af, w_af), ax - 0.106f, sstep(1.410f, 1.442f, yh));
  const float ax_sm = std::sqrt(ax * ax + 0.008f * 0.008f) - 0.008f;
  const float d_leg = (mixf(0.780f + 0.136f * std::pow(c01((ax_sm - 0.016f) / 0.154f), 1.48f), 0.788f + 0.130f * std::pow(c01((ax_sm - 0.012f) / 0.156f), 0.86f), w_f) - yh) * 0.76f;
  float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d_lim = 0.0f, h = 0.0f;
  smax_c2(mixf(d_nb, d_nf, w_f), d_arm, 0.0085f, d1, h); smax_c2(d1, d_leg, 0.011f, d2, h);
  smax_c2(d_top, d_nc, 0.006f, d_lim, h); smax_c2(d_lim, ax - 0.195f, 0.006f, d_lim, h);
  smax_c2(d_lim, std::fabs(zh) - 0.190f, 0.006f, d_lim, h);
  smax_c2(d2, d_lim, 0.007f, d3, h);
  return d3 * sc;
}

inline float eval_underwear_cutout_m(float xh, float yh, float zh, float sc) noexcept {
  const float ax = std::fabs(xh), w_f = sstep(-0.026f, 0.026f, zh), d_lat = ax - 0.190f, d_z = std::fabs(zh) - 0.185f;
  const float y_cup = 1.210f + 0.106f * std::pow(sstep(0.0f, 0.082f, ax), 0.88f) - 0.095f * std::pow(sstep(0.082f, 0.152f, ax), 1.28f);
  float d_bb = 0.0f, d_st = 0.0f, d_bra = 0.0f, d_pan = 0.0f, h = 0.0f;
  smax_cubic(mixf(1.158f, 1.148f, w_f) - yh, yh - mixf(1.214f + 0.018f * sstep(0.015f, 0.130f, ax), y_cup, w_f), 0.005f, d_bb, h);
  smax_cubic(std::fabs(ax - mixf(0.072f, 0.084f, w_f)) - 0.0085f, std::max(1.200f - yh, yh - 1.445f), 0.003f, d_st, h);
  smin_cubic(std::max({d_bb, d_lat, d_z}), std::max(d_st, d_z), 0.006f, d_bra, h);
  const float uw = sstep(0.024f, 0.155f, ax), ax_sm = std::sqrt(ax * ax + 0.008f * 0.008f) - 0.008f;
  const float y_pl = mixf(0.784f + 0.130f * std::pow(c01((ax_sm - 0.014f) / 0.150f), 1.48f), 0.790f + 0.124f * std::pow(c01((ax_sm - 0.012f) / 0.152f), 0.80f), w_f);
  smax_cubic(yh - mixf(0.964f + 0.006f * uw * uw, 0.952f + 0.013f * uw, w_f), (y_pl - yh) * 0.78f, 0.006f, d_pan, h);
  return std::min(d_bra, std::max({d_pan, d_lat, d_z})) * sc;
}

inline AnalyticGarmentEval eval_analytic_garment_shell(
    const AnalyticGarmentConfig& cfg, const TorsoRigFrame& rig, V3 p, float d_body) noexcept {
  AnalyticGarmentEval out{};
  float xh = 0.0f, yh = 0.0f, zh = 0.0f;
  map_to_canonical_torso(rig, p, xh, yh, zh);
  const float ax = std::fabs(xh);
  const float d_cut = (cfg.style == AnalyticGarmentStyle::HannahWhiteUnderwear) ? eval_underwear_cutout_m(xh, yh, zh, rig.scale)
                                                                               : eval_swimsuit_cutout_m(xh, yh, zh, rig.scale);
  float off_m = mixf(cfg.cloth_offset_min_m, cfg.cloth_offset_max_m, 0.30f) + 0.00022f * sstep(1.330f, 1.410f, yh) +
                0.00060f * sstep(-0.025f, -0.068f, zh) * (1.0f - sstep(0.015f, 0.052f, ax)) * sstep(0.800f, 0.855f, yh) * (1.0f - sstep(0.930f, 0.985f, yh));
  if (rig.female) off_m += 0.00072f * sstep(0.015f, 0.065f, zh) * (1.0f - sstep(0.018f, 0.075f, ax)) * sstep(1.160f, 1.235f, yh) * (1.0f - sstep(1.295f, 1.350f, yh));
  off_m = std::clamp(off_m, cfg.cloth_offset_min_m, cfg.cloth_offset_max_m);
  const float pip_u = (d_cut + 0.0026f * rig.scale) / std::max(1e-4f, 0.0022f * rig.scale);
  const float piping = std::exp(0.0f - pip_u * pip_u) * (1.0f - sstep(0.0002f, 0.0024f, d_cut));
  const float waist_z = sstep(0.86f, 0.95f, yh) * (1.0f - sstep(1.16f, 1.26f, yh));
  const float fold_wave = std::sin(yh * 145.0f + ax * 52.0f + std::sin(xh * 35.0f) * 0.7f);
  const float edge_tuck = 0.00038f * rig.scale * piping;
  const float d_wall = std::fabs(d_body - (off_m - edge_tuck + 0.00026f * waist_z * fold_wave * (1.0f - piping))) - (cfg.half_thick_m + cfg.piping_ridge_m * piping);
  float d_g = 0.0f, h_g = 0.0f;
  smax_c2(d_wall, d_cut, 0.0012f * rig.scale, d_g, h_g);
  out.d_garment = d_g; out.d_cutout = d_cut; out.cloth_offset_m = off_m; out.piping_01 = piping;
  const float edge_ao = 1.0f - 0.08f * piping * (1.0f - sstep(-0.0035f * rig.scale, 0.0005f * rig.scale, d_cut));
  out.shade_mul = std::clamp((1.0f + 0.015f * fold_wave * waist_z + 0.008f * std::sin(xh * 1400.0f + zh * 900.0f) + 0.012f * piping) * edge_ao, 0.88f, 1.04f);
  return out;
}

// ---------------------------------------------------------------------------
// 2. Sculpted Hannah 1.690 m Zero-Triangle Analytical Anatomy (100% 1-Lipschitz!)
// ---------------------------------------------------------------------------

inline void compute_rig_transforms(const AnalyticHumanPose& pose, std::array<Xf, kImplicitRigJointCount>& xf, float& out_sc) noexcept {
  out_sc = std::clamp(pose.height_m / 1.69f, 0.5f, 1.5f);
  const float sc = out_sc, hip_w = (pose.female ? 0.092f : 0.088f) * sc, sh_w = (pose.female ? 0.160f : 0.194f) * sc;
  constexpr int kPar[kImplicitRigJointCount] = {-1, 0, 1, 2, 3, 4, 2, 2, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17};
  const V3 loff[kImplicitRigJointCount] = {
      {0.0f, 0.0f, 0.0f}, {0.0f, 0.095f * sc, 0.0f}, {0.0f, 0.165f * sc, 0.0f}, {0.0f, 0.235f * sc, 0.005f * sc},
      {0.0f, 0.092f * sc, 0.008f * sc}, {0.0f, -0.025f * sc, 0.032f * sc}, {0.0f - sh_w * 0.45f, 0.188f * sc, -0.010f * sc},
      {sh_w * 0.45f, 0.188f * sc, -0.010f * sc}, {0.0f - sh_w * 0.55f, -0.020f * sc, 0.0f}, {sh_w * 0.55f, -0.020f * sc, 0.0f},
      {0.0f, -0.285f * sc, 0.0f}, {0.0f, -0.285f * sc, 0.0f}, {0.0f, -0.245f * sc, 0.0f}, {0.0f, -0.245f * sc, 0.0f},
      {0.0f - hip_w, -0.055f * sc, 0.0f}, {hip_w, -0.055f * sc, 0.0f}, {0.0f, -0.415f * sc, 0.0f}, {0.0f, -0.415f * sc, 0.0f},
      {0.0f, -0.395f * sc, 0.0f}, {0.0f, -0.395f * sc, 0.0f}};
  xf[0] = {v3_of(pose.root_pos), m3_euler_deg(pose.root_rot_deg)};
  for (uint32_t j = 1u; j < kImplicitRigJointCount; ++j) {
    const auto& pj = xf[static_cast<size_t>(kPar[j])];
    xf[j] = {xf_world(pj, loff[j]), m3_mul(pj.rot, m3_euler_deg(pose.joint_euler_deg[j]))};
  }
}

inline void append_sculpted_body_primitives(
    const AnalyticHumanPose& pose, const std::array<Xf, kImplicitRigJointCount>& xf, float sc, ImplicitScene& scene, size_t& out_torso_end) {
  const V3 sk = v3_of(pose.skin_albedo_linear), lip{0.62f, 0.30f, 0.31f};
  const uint32_t sk_m = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HumanSkin);
  const uint32_t lip_m = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::LipMucosa);
  const float sh_w = (pose.female ? 0.160f : 0.194f) * sc;

  auto push_cone = [&](V3 a, V3 b, float ra, float rb, float bk, V3 alb, float rgh, uint32_t mid) {
    ImplicitPrimitive pr{};
    pr.kind = ImplicitPrimitiveKind::RoundedCone; pr.blend_op = ImplicitBlendOp::SmoothUnion;
    pr.p0 = arr_of(a); pr.p1 = arr_of(b); pr.r0 = ra; pr.r1 = rb; pr.blend_k = bk;
    pr.albedo_linear = arr_of(alb); pr.roughness = rgh; pr.sss_strength = 1.0f;
    pr.clearcoat = (mid == lip_m) ? 0.42f : 0.14f; pr.mat_id = mid;
    scene.primitives.push_back(pr);
  };
  auto push_ellip = [&](V3 c, const M3& rot, V3 rad, float bk, V3 alb, float rgh, uint32_t mid) {
    ImplicitPrimitive pr{};
    pr.kind = ImplicitPrimitiveKind::Ellipsoid; pr.blend_op = ImplicitBlendOp::SmoothUnion;
    pr.p0 = arr_of(c); pr.p1 = arr_of(rad); pr.axis_x = arr_of(rot.c0); pr.axis_y = arr_of(rot.c1); pr.axis_z = arr_of(rot.c2);
    pr.blend_k = bk; pr.albedo_linear = arr_of(alb); pr.roughness = rgh; pr.sss_strength = 1.0f;
    pr.clearcoat = (mid == lip_m) ? 0.42f : 0.14f; pr.mat_id = mid;
    scene.primitives.push_back(pr);
  };

  // --- 1. Pelvis, Glutes, Hourglass Waist, Ribcage, Scapulae, Teardrop Bust & Clavicles ---
  push_ellip(xf_world(xf[0], {0.0f, 0.004f * sc, 0.0f}), xf[0].rot, {(pose.female ? 0.140f : 0.136f) * sc, 0.104f * sc, 0.095f * sc}, 0.030f * sc, sk, 0.45f, sk_m);
  for (float sgn : {-1.0f, 1.0f}) {
    push_ellip(xf_world(xf[0], {sgn * 0.066f * sc, -0.014f * sc, -0.050f * sc}), xf[0].rot, {(pose.female ? 0.080f : 0.070f) * sc, 0.080f * sc, (pose.female ? 0.080f : 0.068f) * sc}, 0.030f * sc, sk, 0.45f, sk_m);
    push_ellip(xf_world(xf[0], {sgn * 0.062f * sc, -0.048f * sc, -0.046f * sc}), xf[0].rot, {(pose.female ? 0.064f : 0.056f) * sc, 0.050f * sc, (pose.female ? 0.064f : 0.054f) * sc}, 0.024f * sc, sk, 0.45f, sk_m);
  }
  push_cone(xf_world(xf[0], {0.0f, 0.024f * sc, 0.002f * sc}), xf_world(xf[2], {0.0f, 0.028f * sc, 0.004f * sc}), (pose.female ? 0.102f : 0.114f) * sc, (pose.female ? 0.114f : 0.132f) * sc, 0.042f * sc, sk, 0.45f, sk_m);
  push_ellip(xf_world(xf[2], {0.0f, 0.096f * sc, 0.004f * sc}), xf[2].rot, {(pose.female ? 0.135f : 0.158f) * sc, 0.142f * sc, (pose.female ? 0.095f : 0.110f) * sc}, 0.036f * sc, sk, 0.45f, sk_m);
  for (float sgn : {-1.0f, 1.0f}) {
    push_cone(xf_world(xf[1], {sgn * 0.032f * sc, -0.015f * sc, 0.072f * sc}), xf_world(xf[1], {sgn * 0.034f * sc, 0.088f * sc, 0.070f * sc}), 0.028f * sc, 0.028f * sc, 0.028f * sc, sk, 0.45f, sk_m);
    push_cone(xf_world(xf[2], {sgn * 0.056f * sc, 0.086f * sc, -0.064f * sc}), xf_world(xf[2], {sgn * 0.064f * sc, 0.156f * sc, -0.058f * sc}), 0.034f * sc, 0.036f * sc, 0.030f * sc, sk, 0.45f, sk_m);
  }
  if (pose.female) {
    for (float sgn : {-1.0f, 1.0f}) {
      push_cone(xf_world(xf[2], {sgn * 0.062f * sc, 0.128f * sc, 0.062f * sc}), xf_world(xf[2], {sgn * 0.072f * sc, 0.070f * sc, 0.096f * sc}), 0.036f * sc, 0.050f * sc, 0.026f * sc, sk, 0.44f, sk_m);
      push_ellip(xf_world(xf[2], {sgn * 0.072f * sc, 0.064f * sc, 0.092f * sc}), xf[2].rot, {0.054f * sc, 0.049f * sc, 0.049f * sc}, 0.022f * sc, sk, 0.44f, sk_m);
    }
  }
  push_cone(xf_world(xf[2], {0.0f - sh_w * 0.72f, 0.178f * sc, -0.006f * sc}), xf_world(xf[2], {sh_w * 0.72f, 0.178f * sc, -0.006f * sc}), 0.037f * sc, 0.037f * sc, 0.042f * sc, sk, 0.45f, sk_m);
  for (float sgn : {-1.0f, 1.0f}) {
    push_cone(xf_world(xf[2], {sgn * 0.024f * sc, 0.194f * sc, 0.044f * sc}), xf_world(xf[2], {sgn * sh_w * 0.70f, 0.186f * sc, 0.004f * sc}), 0.010f * sc, 0.0085f * sc, 0.024f * sc, sk, 0.44f, sk_m);
    push_cone(xf_world(xf[2], {sgn * 0.026f * sc, 0.240f * sc, -0.010f * sc}), xf_world(xf[2], {sgn * sh_w * 0.68f, 0.182f * sc, -0.010f * sc}), 0.022f * sc, 0.020f * sc, 0.038f * sc, sk, 0.45f, sk_m);
    push_cone(xf_world(xf[4], {sgn * 0.026f * sc, 0.010f * sc, -0.006f * sc}), xf_world(xf[2], {sgn * 0.015f * sc, 0.196f * sc, 0.038f * sc}), 0.009f * sc, 0.008f * sc, 0.024f * sc, sk, 0.44f, sk_m);
  }
  push_cone(xf_world(xf[2], {0.0f, 0.204f * sc, -0.002f * sc}), xf_world(xf[4], {0.0f, 0.018f * sc, -0.004f * sc}), 0.044f * sc, 0.040f * sc, 0.036f * sc, sk, 0.44f, sk_m);
  out_torso_end = scene.primitives.size();

  // --- 2. Refined Oval Feminine Facial Sculpture ---
  push_ellip(xf_world(xf[4], {0.0f, 0.090f * sc, 0.002f * sc}), xf[4].rot, {0.072f * sc, 0.093f * sc, 0.086f * sc}, 0.028f * sc, sk, 0.42f, sk_m);
  push_ellip(xf_world(xf[4], {0.0f, 0.032f * sc, 0.028f * sc}), xf[4].rot, {0.055f * sc, 0.055f * sc, 0.057f * sc}, 0.034f * sc, sk, 0.42f, sk_m);
  push_ellip(xf_world(xf[4], {0.0f, -0.004f * sc, 0.056f * sc}), xf[4].rot, {0.022f * sc, 0.020f * sc, 0.022f * sc}, 0.026f * sc, sk, 0.41f, sk_m);
  for (float sgn : {-1.0f, 1.0f}) {
    push_ellip(xf_world(xf[4], {sgn * 0.033f * sc, 0.050f * sc, 0.051f * sc}), xf[4].rot, {0.024f * sc, 0.024f * sc, 0.024f * sc}, 0.034f * sc, sk, 0.41f, sk_m);
    push_cone(xf_world(xf[4], {sgn * 0.044f * sc, 0.030f * sc, 0.022f * sc}), xf_world(xf[4], {sgn * 0.013f * sc, -0.003f * sc, 0.056f * sc}), 0.021f * sc, 0.016f * sc, 0.030f * sc, sk, 0.42f, sk_m);
    push_cone(xf_world(xf[4], {sgn * 0.013f * sc, 0.089f * sc, 0.077f * sc}), xf_world(xf[4], {sgn * 0.043f * sc, 0.087f * sc, 0.064f * sc}), 0.0085f * sc, 0.0076f * sc, 0.016f * sc, sk, 0.42f, sk_m);
  }
  push_cone(xf_world(xf[4], {0.0f, 0.078f * sc, 0.080f * sc}), xf_world(xf[4], {0.0f, 0.048f * sc, 0.098f * sc}), 0.0058f * sc, 0.0066f * sc, 0.010f * sc, sk, 0.39f, sk_m);
  push_ellip(xf_world(xf[4], {0.0f, 0.046f * sc, 0.097f * sc}), xf[4].rot, {0.0074f * sc, 0.0065f * sc, 0.0072f * sc}, 0.007f * sc, sk, 0.38f, sk_m);
  for (float sgn : {-1.0f, 1.0f}) {
    push_ellip(xf_world(xf[4], {sgn * 0.0092f * sc, 0.044f * sc, 0.090f * sc}), xf[4].rot, {0.0056f * sc, 0.0048f * sc, 0.0058f * sc}, 0.006f * sc, sk, 0.40f, sk_m);
    push_cone(xf_world(xf[4], {sgn * 0.0036f * sc, 0.0254f * sc, 0.0858f * sc}), xf_world(xf[4], {sgn * 0.0155f * sc, 0.0235f * sc, 0.0800f * sc}), 0.0042f * sc, 0.0026f * sc, 0.0060f * sc, lip, 0.27f, lip_m);
  }
  push_cone(xf_world(xf[4], {-0.0125f * sc, 0.0196f * sc, 0.0820f * sc}), xf_world(xf[4], {0.0125f * sc, 0.0196f * sc, 0.0820f * sc}), 0.0047f * sc, 0.0047f * sc, 0.0062f * sc, lip, 0.25f, lip_m);

  for (float sgn : {-1.0f, 1.0f}) {
    ImplicitPrimitive ear{};
    ear.kind = ImplicitPrimitiveKind::Torus; ear.p0 = arr_of(xf_world(xf[4], {sgn * 0.071f * sc, 0.058f * sc, -0.004f * sc}));
    ear.axis_x = arr_of(xf[4].rot.c2); ear.axis_y = arr_of(xf[4].rot.c0); ear.axis_z = arr_of(xf[4].rot.c1);
    ear.r0 = 0.0155f * sc; ear.r1 = 0.0056f * sc; ear.blend_k = 0.010f * sc;
    ear.albedo_linear = arr_of(sk); ear.roughness = 0.43f; ear.sss_strength = 1.0f; ear.clearcoat = 0.14f; ear.mat_id = sk_m;
    scene.primitives.push_back(ear);
  }
  if (pose.include_eyes) {
    for (float sgn : {-1.0f, 1.0f}) {
      ImplicitPrimitive orb{};
      orb.kind = ImplicitPrimitiveKind::Sphere; orb.blend_op = ImplicitBlendOp::SmoothSubtract;
      orb.p0 = arr_of(xf_world(xf[4], {sgn * 0.030f * sc, 0.0705f * sc, 0.0785f * sc}));
      orb.r0 = 0.0128f * sc; orb.blend_k = 0.0065f * sc; orb.mat_id = sk_m;
      scene.primitives.push_back(orb);
      push_cone(xf_world(xf[4], {sgn * 0.0175f * sc, 0.0762f * sc, 0.0785f * sc}), xf_world(xf[4], {sgn * 0.0425f * sc, 0.0755f * sc, 0.0720f * sc}), 0.0050f * sc, 0.0046f * sc, 0.0065f * sc, sk, 0.41f, sk_m);
      push_cone(xf_world(xf[4], {sgn * 0.0185f * sc, 0.0638f * sc, 0.0770f * sc}), xf_world(xf[4], {sgn * 0.0415f * sc, 0.0645f * sc, 0.0715f * sc}), 0.0045f * sc, 0.0042f * sc, 0.0065f * sc, sk, 0.42f, sk_m);
      ImplicitEye eye{};
      eye.center = arr_of(xf_world(xf[4], {sgn * 0.030f * sc, 0.0705f * sc, 0.0685f * sc}));
      eye.gaze_dir = arr_of(v_norm(xf[4].rot.c2)); eye.up_dir = arr_of(v_norm(xf[4].rot.c1));
      eye.sclera_radius = 0.0118f * sc; eye.cornea_radius = 0.0076f * sc; eye.cornea_offset = 0.0050f * sc;
      eye.iris_radius = 0.0058f * sc; eye.pupil_radius = 0.0020f * sc; eye.iris_color_linear = {0.11f, 0.16f, 0.21f};
      scene.eyes.push_back(eye);
    }
  }

  // --- 3. Athletic Limbs, 1-Lipschitz Multi-Ray Hands & Arched Feet ---
  const float kh_l = (0.036f + 0.022f * std::sin(0.5f * std::min(kPiD, bend_angle_rad(pose.joint_euler_deg[14])))) * sc;
  const float kh_r = (0.036f + 0.022f * std::sin(0.5f * std::min(kPiD, bend_angle_rad(pose.joint_euler_deg[15])))) * sc;
  const float ks_l = (0.034f + 0.016f * std::sin(0.5f * std::min(kPiD, bend_angle_rad(pose.joint_euler_deg[8])))) * sc;
  const float ks_r = (0.034f + 0.016f * std::sin(0.5f * std::min(kPiD, bend_angle_rad(pose.joint_euler_deg[9])))) * sc;
  const float ka_l = (0.015f + 0.009f * std::sin(0.5f * std::min(kPiD, bend_angle_rad(pose.joint_euler_deg[18])))) * sc;
  const float ka_r = (0.015f + 0.009f * std::sin(0.5f * std::min(kPiD, bend_angle_rad(pose.joint_euler_deg[19])))) * sc;
  for (int side = 0; side < 2; ++side) {
    const float sgn = side ? 1.0f : -1.0f, ksh = side ? ks_r : ks_l, kh = side ? kh_r : kh_l, ka = side ? ka_r : ka_l;
    const uint32_t j_ua = side ? 9u : 8u, j_fa = side ? 11u : 10u, j_hd = side ? 13u : 12u;
    const uint32_t j_th = side ? 15u : 14u, j_ll = side ? 17u : 16u, j_ft = side ? 19u : 18u;
    push_ellip(xf[j_ua].pos, xf[j_ua].rot, {0.039f * sc, 0.044f * sc, 0.039f * sc}, ksh, sk, 0.45f, sk_m);
    push_cone(xf[j_ua].pos, xf[j_fa].pos, (pose.female ? 0.038f : 0.045f) * sc, (pose.female ? 0.030f : 0.035f) * sc, ksh, sk, 0.45f, sk_m);
    push_cone(xf[j_fa].pos, xf[j_hd].pos, (pose.female ? 0.032f : 0.037f) * sc, (pose.female ? 0.021f : 0.025f) * sc, 0.022f * sc, sk, 0.45f, sk_m);
    for (float px : {-0.011f, 0.011f}) {
      push_cone(xf_world(xf[j_hd], {px * 0.7f * sc, -0.010f * sc, 0.0f}), xf_world(xf[j_hd], {px * sc, -0.068f * sc, 0.0f}), 0.0135f * sc, 0.0125f * sc, 0.014f * sc, sk, 0.44f, sk_m);
    }
    push_cone(xf_world(xf[j_hd], {0.0f - sgn * 0.020f * sc, -0.026f * sc, 0.008f * sc}), xf_world(xf[j_hd], {0.0f - sgn * 0.038f * sc, -0.068f * sc, 0.016f * sc}), 0.0076f * sc, 0.0056f * sc, 0.008f * sc, sk, 0.44f, sk_m);
    for (int f = 0; f < 4; ++f) {
      const float fx = (static_cast<float>(f) - 1.5f) * 0.0142f * sc, flen = (f == 1 || f == 2) ? 0.065f : ((f == 0) ? 0.057f : 0.047f);
      push_cone(xf_world(xf[j_hd], {fx, -0.072f * sc, 0.0f}), xf_world(xf[j_hd], {fx * 1.05f, (0.0f - (0.072f + flen)) * sc, 0.004f * sc}), 0.0062f * sc, 0.0044f * sc, 0.0055f * sc, sk, 0.44f, sk_m);
    }
    push_cone(xf[j_th].pos, xf[j_ll].pos, (pose.female ? 0.080f : 0.078f) * sc, (pose.female ? 0.049f : 0.052f) * sc, kh, sk, 0.45f, sk_m);
    push_ellip(xf_world(xf[j_ll], {0.0f, 0.004f * sc, 0.011f * sc}), xf[j_ll].rot, {0.045f * sc, 0.048f * sc, 0.046f * sc}, 0.020f * sc, sk, 0.45f, sk_m);
    push_ellip(xf_world(xf[j_ll], {0.0f, -0.115f * sc, -0.014f * sc}), xf[j_ll].rot, {0.047f * sc, 0.070f * sc, 0.050f * sc}, 0.028f * sc, sk, 0.45f, sk_m);
    push_cone(xf[j_ll].pos, xf[j_ft].pos, (pose.female ? 0.050f : 0.054f) * sc, 0.030f * sc, 0.022f * sc, sk, 0.45f, sk_m);
    push_cone(xf_world(xf[j_ft], {0.0f, -0.040f * sc, -0.024f * sc}), xf_world(xf[j_ft], {0.0f, -0.044f * sc, 0.145f * sc}), 0.029f * sc, 0.021f * sc, ka, sk, 0.46f, sk_m);
  }
}

// ---------------------------------------------------------------------------
// 3. Tailored Contoured Separated Analytical Garment Shell (`SharpUnion`, 0 Fusion!)
// ---------------------------------------------------------------------------

inline void append_separated_garment_primitives(
    const AnalyticHumanPose& pose, AnalyticGarmentStyle style,
    const std::array<Xf, kImplicitRigJointCount>& xf, float sc, size_t torso_end, ImplicitScene& scene) {
  if (!pose.include_swimsuit) return;
  const V3 c_main = v3_of(pose.garment_albedo_linear), c_pip = v_mul(c_main, 0.945f);
  const uint32_t m_cloth = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::ModestyGarment);
  const uint32_t m_trim = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::ClothLayer3Accent);
  const float clr = 0.0024f * sc;

  auto push_cloth_ellip = [&](V3 c, const M3& rot, V3 rad, V3 alb, uint32_t mid) {
    ImplicitPrimitive pr{};
    pr.kind = ImplicitPrimitiveKind::Ellipsoid; pr.blend_op = ImplicitBlendOp::SharpUnion;
    pr.p0 = arr_of(c); pr.p1 = arr_of(rad); pr.axis_x = arr_of(rot.c0); pr.axis_y = arr_of(rot.c1); pr.axis_z = arr_of(rot.c2);
    pr.blend_k = 0.0f; pr.albedo_linear = arr_of(alb); pr.roughness = 0.56f; pr.sss_strength = 0.14f; pr.clearcoat = 0.08f; pr.mat_id = mid;
    scene.primitives.push_back(pr);
  };
  auto push_cloth_cone = [&](V3 a, V3 b, float ra, float rb, V3 alb, uint32_t mid) {
    ImplicitPrimitive pr{};
    pr.kind = ImplicitPrimitiveKind::RoundedCone; pr.blend_op = ImplicitBlendOp::SharpUnion;
    pr.p0 = arr_of(a); pr.p1 = arr_of(b); pr.r0 = ra; pr.r1 = rb; pr.blend_k = 0.0f;
    pr.albedo_linear = arr_of(alb); pr.roughness = 0.56f; pr.sss_strength = 0.14f; pr.clearcoat = 0.08f; pr.mat_id = mid;
    scene.primitives.push_back(pr);
  };
  auto eval_torso = [&](V3 p) noexcept -> float { return eval_analytic_body_prefix_sdf(scene, torso_end, arr_of(p)); };
  auto measure_torso_r = [&](const Xf& jf, V3 loc_c, V3 loc_dir, float r_max) -> float {
    const V3 cw = xf_world(jf, loc_c), dw = v_norm(m3_vec(jf.rot, loc_dir));
    float lo = 0.005f * sc, hi = r_max;
    for (int it = 0; it < 16; ++it) {
      const float mid = 0.5f * (lo + hi);
      if (eval_torso(v_add(cw, v_mul(dw, mid))) < 0.0f) lo = mid; else hi = mid;
    }
    return 0.5f * (lo + hi);
  };
  auto snap_torso = [&](V3 guess, V3 outward_hint, float target_d) -> V3 {
    V3 q = guess;
    const V3 dir = v_norm(outward_hint, {0.0f, 0.0f, 1.0f});
    for (int it = 0; it < 16; ++it) {
      const float err = eval_torso(q) - target_d;
      if (std::fabs(err) < 6.0e-5f) break;
      q = v_sub(q, v_mul(dir, std::clamp(err * 0.85f, -0.03f, 0.03f)));
    }
    return q;
  };
  auto push_chain = [&](const std::vector<V3>& pts, float rad, V3 alb, uint32_t mid) {
    for (size_t i = 0u; i + 1u < pts.size(); ++i) push_cloth_cone(pts[i], pts[i + 1u], rad, rad, alb, mid);
  };
  auto emit_surface_ring = [&](const Xf& jf, float ly_f, float ly_s, float ly_b, float r_tube, float off_clr, V3 alb, uint32_t mid) {
    constexpr int kSegs = 20;
    std::vector<V3> ring; ring.reserve(kSegs + 1);
    for (int k = 0; k <= kSegs; ++k) {
      const float phi = (static_cast<float>(k) / static_cast<float>(kSegs)) * 2.0f * kPiD, cp = std::cos(phi), sp = std::sin(phi);
      const float ly = mixf(mixf(ly_b, ly_f, sstep(-0.35f, 0.35f, cp)), ly_s, sp * sp);
      const float r_c = std::max(0.015f * sc, measure_torso_r(jf, {0.0f, ly, 0.0f}, {sp, 0.0f, cp}, 0.175f * sc) + off_clr - r_tube);
      ring.push_back(xf_world(jf, {sp * r_c, ly, cp * r_c}));
    }
    push_chain(ring, r_tube, alb, mid);
  };

  struct SliceXsec { V3 c_l{}, c_m{}, c_r{}; float r = 0.09f; };
  auto measure_xsec = [&](const Xf& jf, float ly, float extra_clr = 0.0f, bool glute_back = false) -> SliceXsec {
    const V3 o{0.0f, ly, 0.0f};
    const float off = clr + extra_clr;
    const float rx = measure_torso_r(jf, o, {1.0f, 0.0f, 0.0f}, 0.175f * sc) + off;
    const float zf = measure_torso_r(jf, o, {0.0f, 0.0f, 1.0f}, 0.150f * sc) + off;
    float zb = measure_torso_r(jf, o, {0.0f, 0.0f, -1.0f}, 0.150f * sc) + off;
    if (glute_back) zb = std::max(zb, measure_torso_r(jf, {0.058f * sc, ly, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.155f * sc) + off);
    // Exact stadium: front surface cz + R == zf (+2.4 mm!), back surface cz - R == -zb (flush with glutes!).
    const float R = 0.5f * (zf + zb), cz = 0.5f * (zf - zb), dx = std::max(0.0f, rx - R);
    return {xf_world(jf, {0.0f - dx, ly, cz}), xf_world(jf, {0.0f, ly, cz}), xf_world(jf, {dx, ly, cz}), R};
  };
  auto emit_bodice_span = [&](const SliceXsec& a, const SliceXsec& b) {
    push_cloth_cone(a.c_l, b.c_l, a.r, b.r, c_main, m_cloth);
    push_cloth_cone(a.c_m, b.c_m, a.r, b.r, c_main, m_cloth);
    push_cloth_cone(a.c_r, b.c_r, a.r, b.r, c_main, m_cloth);
  };

  const bool is_uw = (style == AnalyticGarmentStyle::HannahWhiteUnderwear);

  // --- A. Seamless High-Cut Pelvis Brief & Fitted Gluteal Cheeks ---
  {
    const float zf = measure_torso_r(xf[0], {0.0f, -0.028f * sc, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.14f * sc) + clr;
    const float zb = measure_torso_r(xf[0], {0.0f, -0.028f * sc, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.14f * sc) + clr;
    const float rg = 0.044f * sc;
    push_cloth_cone(xf_world(xf[0], {0.0f, -0.022f * sc, zf - rg}), xf_world(xf[0], {0.0f, -0.056f * sc, 0.004f * sc}), rg, 0.036f * sc, c_main, m_cloth);
    push_cloth_cone(xf_world(xf[0], {0.0f, -0.056f * sc, 0.004f * sc}), xf_world(xf[0], {0.0f, -0.024f * sc, (0.0f - zb) + rg}), 0.036f * sc, 0.048f * sc, c_main, m_cloth);
  }
  for (float sgn : {-1.0f, 1.0f}) {
    const V3 gc{sgn * 0.066f * sc, -0.012f * sc, -0.050f * sc};
    const float rb = measure_torso_r(xf[0], gc, {0.0f, 0.0f, -1.0f}, 0.13f * sc) + clr + 0.0012f * sc;
    const float rx = measure_torso_r(xf[0], gc, {sgn, 0.0f, 0.0f}, 0.13f * sc) + clr + 0.0012f * sc;
    const float rd = std::max(0.084f * sc, std::max(rb, rx));
    push_cloth_ellip(xf_world(xf[0], {sgn * 0.064f * sc, -0.012f * sc, -0.050f * sc}), xf[0].rot, {rd, rd * 0.96f, rd}, c_main, m_cloth);
  }
  for (float sgn : {-1.0f, 1.0f}) {
    std::vector<V3> leg_pts; leg_pts.reserve(13u);
    for (int k = 0; k <= 12; ++k) {
      const float t = static_cast<float>(k) / 12.0f, ang = (t - 0.5f) * kPiD;
      const float lx = sgn * (0.038f + 0.104f * std::cos(ang)) * sc, ly = (-0.082f + 0.104f * std::cos(ang) * std::cos(ang)) * sc;
      const float lz = ((t < 0.5f) ? (0.092f * std::sin((0.5f - t) * kPiD)) : (-0.122f * std::sin((t - 0.5f) * kPiD))) * sc;
      leg_pts.push_back(snap_torso(xf_world(xf[0], {lx, ly, lz}), m3_vec(xf[0].rot, {sgn * std::cos(ang), -0.22f, (t < 0.5f) ? 0.88f : -0.88f}), 0.0014f * sc));
    }
    push_chain(leg_pts, 0.0017f * sc, c_pip, m_trim);
  }

  auto emit_fitted_bust_cups = [&](bool bridge_full) {
    if (!pose.female) return;
    for (float sgn : {-1.0f, 1.0f}) {
      const V3 bc{sgn * 0.072f * sc, 0.066f * sc, 0.092f * sc};
      const float rf = measure_torso_r(xf[2], bc, {0.0f, 0.0f, 1.0f}, 0.09f * sc) + clr;
      const float rl = measure_torso_r(xf[2], bc, {sgn, 0.0f, 0.0f}, 0.09f * sc) + clr;
      const float rd = measure_torso_r(xf[2], bc, {0.0f, -0.7f, 0.7f}, 0.09f * sc) + clr;
      const float r_sph = std::max({0.055f * sc, rf, rl, rd});
      push_cloth_ellip(xf_world(xf[2], {sgn * 0.071f * sc, 0.066f * sc, 0.092f * sc}), xf[2].rot, {r_sph, r_sph * 0.94f, r_sph * 0.95f}, c_main, m_cloth);
      push_cloth_cone(xf_world(xf[2], {sgn * 0.064f * sc, 0.116f * sc, 0.068f * sc}), xf_world(xf[2], {sgn * 0.072f * sc, 0.070f * sc, 0.096f * sc}), 0.036f * sc + clr, 0.052f * sc + clr, c_main, m_cloth);
    }
    const float br_y = (bridge_full ? 0.058f : 0.044f) * sc;
    const float zs = measure_torso_r(xf[2], {0.0f, br_y, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.16f * sc) + clr + (bridge_full ? 0.0016f : 0.0006f) * sc;
    const float br_r = (bridge_full ? 0.036f : 0.020f) * sc;
    push_cloth_cone(xf_world(xf[2], {-0.058f * sc, br_y, zs - br_r}),
                    xf_world(xf[2], {0.058f * sc, br_y, zs - br_r}), br_r, br_r, c_main, m_cloth);
  };

  auto sample_strap_chain = [&](const V3* knots, int nk, float sgn, float x_off, float surf_clr, float rad) {
    // Catmull-Rom smooth subdivision (3 sub-steps/span) eliminates strap corner stepping along clavicle & shoulder!
    constexpr int kSubs = 3;
    std::vector<V3> pts; pts.reserve(static_cast<size_t>((nk - 1) * kSubs + 1));
    for (int i = 0; i + 1 < nk; ++i) {
      const V3& k0 = knots[std::max(0, i - 1)], &k1 = knots[i], &k2 = knots[i + 1], &k3 = knots[std::min(nk - 1, i + 2)];
      for (int s = 0; s < kSubs; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(kSubs), t2 = t * t, t3 = t2 * t;
        auto cr = [&](float a, float b, float c, float d) noexcept {
          return 0.5f * ((2.0f * b) + (c - a) * t + (2.0f * a - 5.0f * b + 4.0f * c - d) * t2 + (3.0f * b - a - 3.0f * c + d) * t3);
        };
        const V3 kn{cr(k0.x, k1.x, k2.x, k3.x), cr(k0.y, k1.y, k2.y, k3.y), cr(k0.z, k1.z, k2.z, k3.z)};
        const V3 out_d = m3_vec(xf[2].rot, {sgn * 0.18f, (kn.y > 0.182f) ? 0.92f : 0.12f, (kn.z >= 0.0f) ? 0.85f : -0.85f});
        pts.push_back(snap_torso(xf_world(xf[2], {(kn.x + x_off) * sc, kn.y * sc, kn.z * sc}), out_d, surf_clr - rad));
      }
    }
    const V3& ke = knots[nk - 1];
    pts.push_back(snap_torso(xf_world(xf[2], {(ke.x + x_off) * sc, ke.y * sc, ke.z * sc}),
                             m3_vec(xf[2].rot, {sgn * 0.18f, 0.12f, -0.85f}), surf_clr - rad));
    return pts;
  };

  if (is_uw) {
    // --- B1. Two-Piece `HannahWhiteUnderwear`: Seamless Low-Rise Brief + Bare Midriff + Sleek Bralette ---
    const SliceXsec x_p0 = measure_xsec(xf[0], -0.016f * sc, 0.0004f * sc, true);
    const SliceXsec x_p1 = measure_xsec(xf[0], 0.002f * sc, 0.0004f * sc, true);
    emit_bodice_span(x_p0, x_p1);
    emit_surface_ring(xf[0], 0.024f * sc, 0.032f * sc, 0.028f * sc, 0.009f * sc, clr, c_main, m_cloth);
    emit_surface_ring(xf[0], 0.032f * sc, 0.040f * sc, 0.036f * sc, 0.0022f * sc, clr * 0.85f, c_pip, m_trim);
    emit_surface_ring(xf[2], 0.040f * sc, 0.042f * sc, 0.044f * sc, 0.022f * sc, clr, c_main, m_cloth);
    emit_surface_ring(xf[2], 0.019f * sc, 0.021f * sc, 0.023f * sc, 0.0022f * sc, clr * 0.85f, c_pip, m_trim);
    emit_fitted_bust_cups(false);
    for (float sgn : {-1.0f, 1.0f}) {
      const V3 knots[6] = {{sgn * 0.074f, 0.114f, 0.074f}, {sgn * 0.078f, 0.162f, 0.052f}, {sgn * 0.080f, 0.204f, 0.018f},
                           {sgn * 0.076f, 0.208f, -0.026f}, {sgn * 0.064f, 0.138f, -0.076f}, {sgn * 0.060f, 0.064f, -0.092f}};
      push_chain(sample_strap_chain(knots, 6, sgn, 0.0f, clr + 0.0004f * sc, 0.0046f * sc), 0.0046f * sc, c_main, m_cloth);
    }
    return;
  }

  // --- B2. One-Piece `HannahWhiteSwimsuit`: Smooth Hourglass Bodice + Deep U-Scoop + Racerback Y-Straps ---
  const SliceXsec x_pel_lo = measure_xsec(xf[0], -0.006f * sc, 0.0004f * sc, true);
  const SliceXsec x_pel_hi = measure_xsec(xf[0], 0.052f * sc, 0.0004f * sc, true);
  const SliceXsec x_wst = measure_xsec(xf[1], 0.036f * sc, 0.0004f * sc, false);
  const SliceXsec x_ub = measure_xsec(xf[2], 0.026f * sc, 0.0008f * sc, false);
  emit_bodice_span(x_pel_lo, x_pel_hi);
  emit_bodice_span(x_pel_hi, x_wst);
  emit_bodice_span(x_wst, x_ub);
  {
    const float rx_u = measure_torso_r(xf[2], {0.0f, 0.068f * sc, 0.0f}, {1.0f, 0.0f, 0.0f}, 0.170f * sc) + clr;
    const float zb_u = measure_torso_r(xf[2], {0.0f, 0.066f * sc, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.150f * sc) + clr;
    const float r_fl = 0.044f * sc, r_bk = 0.030f * sc;
    for (float sgn : {-1.0f, 1.0f}) {
      push_cloth_cone(xf_world(xf[2], {sgn * (rx_u - r_fl), 0.022f * sc, -0.004f * sc}),
                      xf_world(xf[2], {sgn * (rx_u - r_fl), 0.062f * sc, -0.008f * sc}), r_fl, r_fl * 0.94f, c_main, m_cloth);
    }
    push_cloth_cone(xf_world(xf[2], {-0.056f * sc, 0.062f * sc, (0.0f - zb_u) + r_bk}),
                    xf_world(xf[2], {0.056f * sc, 0.062f * sc, (0.0f - zb_u) + r_bk}), r_bk, r_bk, c_main, m_cloth);
  }
  emit_fitted_bust_cups(true);

  {
    const float zb_lo = measure_torso_r(xf[2], {0.0f, 0.084f * sc, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.15f * sc) + clr;
    const float zb_hi = measure_torso_r(xf[2], {0.0f, 0.168f * sc, 0.0f}, {0.0f, 0.0f, -1.0f}, 0.15f * sc) + clr;
    push_cloth_cone(xf_world(xf[2], {0.0f, 0.084f * sc, (0.0f - zb_lo) + 0.032f * sc}),
                    xf_world(xf[2], {0.0f, 0.168f * sc, (0.0f - zb_hi) + 0.020f * sc}), 0.034f * sc, 0.022f * sc, c_main, m_cloth);
  }
  for (float sgn : {-1.0f, 1.0f}) {
    const V3 knots[7] = {{sgn * 0.074f, 0.114f, 0.074f}, {sgn * 0.078f, 0.162f, 0.052f}, {sgn * 0.080f, 0.202f, 0.020f},
                         {sgn * 0.076f, 0.208f, -0.022f}, {sgn * 0.054f, 0.188f, -0.060f}, {sgn * 0.032f, 0.166f, -0.082f},
                         {sgn * 0.014f, 0.146f, -0.090f}};
    push_chain(sample_strap_chain(knots, 7, sgn, 0.0f, clr + 0.0004f * sc, 0.0068f * sc), 0.0068f * sc, c_main, m_cloth);
    push_chain(sample_strap_chain(knots, 7, sgn, 0.0f - sgn * 0.0072f, clr + 0.0010f * sc, 0.0020f * sc), 0.0020f * sc, c_pip, m_trim);
    push_chain(sample_strap_chain(knots, 7, sgn, sgn * 0.0072f, clr + 0.0010f * sc, 0.0020f * sc), 0.0020f * sc, c_pip, m_trim);
  }
  // Flush U-scoop front neckline piping tracing exact bodice top edge (`y = 0.091 -> 0.136`, crisp 0.9 mm edge)!
  {
    std::vector<V3> scoop_pts; scoop_pts.reserve(21u);
    const float r_sc = 0.00185f * sc;
    for (int k = 0; k <= 20; ++k) {
      const float u = (static_cast<float>(k) / 20.0f) * 2.0f - 1.0f;
      const float lx = u * 0.070f * sc, ly = (0.091f + 0.048f * u * u) * sc, lz = (0.104f - 0.032f * u * u) * sc;
      scoop_pts.push_back(snap_torso(xf_world(xf[2], {lx, ly, lz}), m3_vec(xf[2].rot, {u * 0.24f, 0.18f, 0.94f}), (clr + 0.0009f * sc) - r_sc));
    }
    push_chain(scoop_pts, r_sc, c_pip, m_trim);
  }
}

// ---------------------------------------------------------------------------
// 4. Layered Analytical Blonde Hair (Tucked Base, Lush Frontal Sweeps & Ponytail)
// ---------------------------------------------------------------------------

inline void append_sculpted_hannah_hair(
    const AnalyticHumanPose& pose, const std::array<Xf, kImplicitRigJointCount>& xf, float sc, ImplicitScene& scene) {
  if (!pose.include_hair) return;
  const V3 base_h = v3_of(pose.hair_albedo_linear);
  const V3 tie_loc{0.0f, 0.088f * sc, -0.095f * sc}, tie_w = xf_world(xf[4], tie_loc);
  const V3 back_w = v_norm(m3_vec(xf[4].rot, {0.0f, -0.18f, -0.98f}));

  // Tucked matte blonde hairline base strictly inside the hair canopy
  {
    ImplicitPrimitive cap{};
    cap.kind = ImplicitPrimitiveKind::Ellipsoid; cap.blend_op = ImplicitBlendOp::SharpUnion;
    cap.p0 = arr_of(xf_world(xf[4], {0.0f, 0.105f * sc, -0.004f * sc}));
    cap.p1 = arr_of({0.073f * sc, 0.079f * sc, 0.082f * sc});
    cap.axis_x = arr_of(xf[4].rot.c0); cap.axis_y = arr_of(xf[4].rot.c1); cap.axis_z = arr_of(xf[4].rot.c2);
    cap.blend_k = 0.0f; cap.albedo_linear = arr_of(v_mul(base_h, 0.72f));
    cap.roughness = 0.42f; cap.sss_strength = 0.05f; cap.clearcoat = 0.08f;
    cap.mat_id = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HairStrand);
    scene.primitives.push_back(cap);
  }
  {
    ImplicitPrimitive ring{};
    ring.kind = ImplicitPrimitiveKind::Torus; ring.blend_op = ImplicitBlendOp::SharpUnion;
    ring.p0 = arr_of(tie_w); ring.axis_x = arr_of(xf[4].rot.c0); ring.axis_y = arr_of(back_w);
    ring.axis_z = arr_of(v_norm(v_cross(xf[4].rot.c0, back_w)));
    ring.r0 = 0.0195f * sc; ring.r1 = 0.0046f * sc; ring.blend_k = 0.0f;
    ring.albedo_linear = {0.16f, 0.14f, 0.13f}; ring.roughness = 0.58f; ring.sss_strength = 0.05f; ring.clearcoat = 0.05f;
    ring.mat_id = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::ClothLayer3Accent);
    scene.primitives.push_back(ring);
  }

  auto push_strand = [&](const V3* pts, int npts, float r_root, float r_tip, float ao_r, float ao_t, float mel_var) {
    const V3 col = {std::clamp(base_h.x * (0.85f + 0.28f * mel_var), 0.04f, 0.94f),
                    std::clamp(base_h.y * (0.83f + 0.28f * mel_var), 0.03f, 0.88f),
                    std::clamp(base_h.z * (0.78f + 0.30f * mel_var), 0.02f, 0.74f)};
    for (int k = 0; k + 1 < npts; ++k) {
      const float u0 = static_cast<float>(k) / static_cast<float>(npts - 1), u1 = static_cast<float>(k + 1) / static_cast<float>(npts - 1);
      ImplicitHairSegment hs{};
      hs.p0 = arr_of(pts[k]); hs.p1 = arr_of(pts[k + 1]);
      hs.r0 = mixf(r_root, r_tip, u0); hs.r1 = mixf(r_root, r_tip, u1);
      hs.ao0 = mixf(ao_r, ao_t, u0); hs.ao1 = mixf(ao_r, ao_t, u1);
      hs.albedo_linear = arr_of(col); hs.roughness = 0.22f + 0.06f * mel_var;
      scene.hair_segments.push_back(hs);
    }
  };
  auto clamp_outside_skull = [&](V3 q) noexcept -> V3 {
    const V3 rel{q.x / (0.075f * sc), (q.y - 0.090f * sc) / (0.095f * sc), (q.z - 0.002f * sc) / (0.088f * sc)};
    const float rl = v_len(rel);
    if (rl > 1e-4f && rl < 1.080f) {
      const float push = (1.080f - rl);
      return v_add(q, {rel.x * push * 0.075f * sc, rel.y * push * 0.095f * sc, rel.z * push * 0.088f * sc});
    }
    return q;
  };

  constexpr int kCrownStrands = 540, kCrownPts = 7;
  for (int s = 0; s < kCrownStrands; ++s) {
    const float fi = (static_cast<float>(s) + 0.5f) / static_cast<float>(kCrownStrands), sgn = (s & 1) ? 1.0f : -1.0f;
    const float az = sgn * (0.025f + 3.095f * std::pow(fi, 0.86f)), row = std::fmod(static_cast<float>(s) * 0.6180339f, 1.0f);
    const float front_w = sstep(0.08f, 0.88f, std::cos(az)), elev = mixf(mixf(-0.34f, 0.61f, front_w), 0.98f, row);
    const float cl = std::sqrt(std::max(0.0f, 1.0f - elev * elev)), nx = std::sin(az) * cl, nz = std::cos(az) * cl;
    if (nz > 0.34f && elev < 0.61f) continue;
    const float hl_taper = sstep(0.58f, 0.82f, elev) * (1.0f - 0.45f * front_w) + 0.45f;
    const V3 root_l{nx * 0.075f * sc, (0.090f + elev * 0.094f) * sc, (0.002f + nz * 0.088f) * sc};
    const V3 mid_l{mixf(root_l.x * 1.12f, sgn * 0.013f * sc, 0.48f), mixf(root_l.y + 0.012f * sc, tie_loc.y + 0.010f * sc, 0.48f), mixf(root_l.z, tie_loc.z - 0.004f * sc, 0.55f)};
    const V3 end_l{sgn * (0.003f + 0.014f * row) * sc, tie_loc.y + (row - 0.5f) * 0.015f * sc, tie_loc.z};
    V3 pts[kCrownPts];
    for (int k = 0; k < kCrownPts; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kCrownPts - 1), om = 1.0f - u;
      pts[k] = xf_world(xf[4], clamp_outside_skull(v_add(v_add(v_mul(root_l, om * om), v_mul(mid_l, 2.0f * om * u)), v_mul(end_l, u * u))));
    }
    push_strand(pts, kCrownPts, mixf(0.0034f, 0.0023f, front_w) * hl_taper * sc, 0.0022f * sc, 0.54f, 0.92f, row);
  }
  // Lush cohesive parted frontal & temple curtain sweeps framing forehead with smooth tapered roots
  for (float sgn : {-1.0f, 1.0f}) {
    for (int b = 0; b < 68; ++b) {
      const float u = static_cast<float>(b) / 67.0f;
      const V3 r0{(-0.005f + sgn * (0.002f + 0.042f * u)) * sc, (0.175f - 0.025f * u) * sc, (0.056f + 0.017f * (1.0f - u)) * sc};
      const V3 r1{sgn * (0.072f + 0.006f * u) * sc, (0.140f - 0.052f * u) * sc, (0.048f - 0.034f * u) * sc};
      const V3 r2{sgn * 0.012f * sc, tie_loc.y + (u - 0.5f) * 0.012f * sc, tie_loc.z};
      V3 pts[7];
      for (int k = 0; k < 7; ++k) {
        const float t = static_cast<float>(k) / 6.0f, om = 1.0f - t;
        pts[k] = xf_world(xf[4], clamp_outside_skull(v_add(v_add(v_mul(r0, om * om), v_mul(r1, 2.0f * om * t)), v_mul(r2, t * t))));
      }
      push_strand(pts, 7, 0.0024f * sc, 0.0019f * sc, 0.60f, 0.93f, u);
    }
  }
  constexpr int kTailStrands = 176, kTailPts = 8;
  const V3 grav{0.0f, -1.0f, 0.0f}, side_ax = v_norm(xf[4].rot.c0), up_ax = v_norm(v_cross(back_w, side_ax));
  for (int s = 0; s < kTailStrands; ++s) {
    const float fi = (static_cast<float>(s) + 0.5f) / static_cast<float>(kTailStrands), ang = fi * 2.0f * kPiD * 13.0f;
    const float rad = std::sqrt(fi) * 0.0170f * sc, len_t = (0.28f + 0.12f * std::fmod(fi * 7.31f, 1.0f)) * sc;
    const V3 r0 = v_add(tie_w, v_add(v_mul(side_ax, std::cos(ang) * rad), v_mul(up_ax, std::sin(ang) * rad)));
    V3 pts[kTailPts];
    for (int k = 0; k < kTailPts; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kTailPts - 1), flare = 1.0f + 1.48f * u * (1.0f - 0.35f * u);
      const V3 arch = v_add(v_mul(back_w, (0.048f * u + 0.024f * (1.0f - u) * u) * sc), v_mul(grav, len_t * (0.22f * u + 0.78f * u * u)));
      const V3 spr = v_add(v_mul(side_ax, std::cos(ang) * rad * (flare - 1.0f) + std::sin(u * 9.2f + ang * 0.7f) * 0.011f * u * sc),
                           v_mul(up_ax, std::sin(ang) * rad * (flare - 1.0f) + std::cos(u * 7.0f + ang) * 0.008f * u * sc));
      pts[k] = v_add(r0, v_add(arch, spr));
    }
    push_strand(pts, kTailPts, 0.0030f * sc, 0.0012f * sc, 0.48f, 0.96f, std::fmod(fi * 5.17f, 1.0f));
  }
  for (float sgn : {-1.0f, 1.0f}) {
    for (int row = 0; row < 2; ++row) {
      for (int b = 0; b < 22; ++b) {
        const float u = static_cast<float>(b) / 21.0f, x0 = sgn * (0.012f + 0.034f * u) * sc;
        const float y0 = (0.0858f + 0.0016f * static_cast<float>(row) + 0.0046f * std::sin(u * kPiD * 0.90f)) * sc, z0 = (0.0875f - 0.0125f * u * u) * sc;
        ImplicitHairSegment hs{};
        hs.p0 = arr_of(xf_world(xf[4], {x0, y0, z0})); hs.p1 = arr_of(xf_world(xf[4], {x0 + sgn * 0.0054f * sc, y0 + 0.0012f * (0.6f - u) * sc, z0 - 0.0016f * sc}));
        hs.r0 = 0.00135f * sc; hs.r1 = 0.00075f * sc; hs.ao0 = 0.34f; hs.ao1 = 0.58f;
        hs.albedo_linear = {base_h.x * 0.28f, base_h.y * 0.24f, base_h.z * 0.20f}; hs.roughness = 0.36f;
        scene.hair_segments.push_back(hs);
      }
    }
    for (int l = 0; l < 18; ++l) {
      const float u = static_cast<float>(l) / 17.0f, x0 = sgn * (0.0185f + 0.023f * u) * sc;
      const float y0 = (0.0748f + 0.0020f * std::sin(u * kPiD)) * sc, z0 = (0.0825f - 0.0062f * u * u) * sc;
      ImplicitHairSegment hs{};
      hs.p0 = arr_of(xf_world(xf[4], {x0, y0, z0})); hs.p1 = arr_of(xf_world(xf[4], {x0 + sgn * 0.0018f * sc, y0 + 0.0016f * sc, z0 + 0.0038f * sc}));
      hs.r0 = 0.00070f * sc; hs.r1 = 0.00032f * sc; hs.ao0 = 0.20f; hs.ao1 = 0.45f;
      hs.albedo_linear = {0.055f, 0.042f, 0.036f}; hs.roughness = 0.28f;
      scene.hair_segments.push_back(hs);
    }
  }
}

inline ImplicitScene build_analytic_scene_styled(
    const AnalyticHumanPose& pose, AnalyticGarmentStyle style = AnalyticGarmentStyle::HannahWhiteSwimsuit, TorsoRigFrame* out_rig = nullptr) {
  ImplicitScene scene{};
  std::array<Xf, kImplicitRigJointCount> xf{};
  float sc = 1.0f;
  size_t torso_end = 0u;
  compute_rig_transforms(pose, xf, sc);
  append_sculpted_body_primitives(pose, xf, sc, scene, torso_end);
  for (auto& pr : scene.primitives) calc_prim_bounds(pr);
  append_separated_garment_primitives(pose, style, xf, sc, torso_end, scene);
  append_sculpted_hannah_hair(pose, xf, sc, scene);
  if (pose.ground_to_floor && !scene.primitives.empty()) {
    float min_y = 1e30f;
    for (auto& pr : scene.primitives) {
      calc_prim_bounds(pr);
      if (pr.blend_op != ImplicitBlendOp::SmoothSubtract) min_y = std::min(min_y, pr.bmin[1] + pr.blend_k + 0.005f);
    }
    const float dy = pose.floor_y_m - min_y;
    for (auto& pr : scene.primitives) {
      pr.p0[1] += dy;
      if (pr.kind == ImplicitPrimitiveKind::Capsule || pr.kind == ImplicitPrimitiveKind::RoundedCone) pr.p1[1] += dy;
      calc_prim_bounds(pr);
    }
    for (auto& e : scene.eyes) e.center[1] += dy;
    for (auto& h : scene.hair_segments) { h.p0[1] += dy; h.p1[1] += dy; }
    for (auto& j : xf) j.pos.y += dy;
  } else {
    for (auto& pr : scene.primitives) calc_prim_bounds(pr);
  }
  if (out_rig != nullptr) *out_rig = TorsoRigFrame{xf[0], xf[1], xf[2], sc, pose.female};
  finalize_implicit_scene(scene);
  return scene;
}

// ---------------------------------------------------------------------------
// 5. Hero Path Tracer Micro-Ribbed White Lycra/Cotton Garment Polish
// ---------------------------------------------------------------------------

struct HeroGarmentMaterialIn {
  std::array<float, 3> pos{}, n_geom{}, n_shade{}, wo{};
  uint8_t mat_id = 0u;
  float ao = 0.94f;
  bool front_face = true;
};

struct HeroGarmentMaterialOut {
  std::array<float, 3> albedo{}, bump_n{}, tangent{};
  float anisotropy = 0.34f, roughness = 0.34f, spec_weight = 0.44f, clearcoat_weight = 0.11f, clearcoat_rough = 0.27f, sheen_weight = 0.42f;
  std::array<float, 3> sheen_tint{0.96f, 0.98f, 1.00f};
};

inline void apply_hero_garment_fabric_polish(
    const HeroGarmentMaterialIn& in, const std::array<float, 3>& cur_albedo, HeroGarmentMaterialOut& out) noexcept {
  const V3 p = v3_of(in.pos), ng = v_norm(v3_of(in.n_geom)), ns = v_norm(v3_of(in.n_shade), ng), wo = v_norm(v3_of(in.wo), ng), alb = v3_of(cur_albedo);
  const bool is_light = (0.2126f * alb.x + 0.7152f * alb.y + 0.0722f * alb.z) > 0.38f;
  const bool is_trim = (in.mat_id == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ClothLayer3Accent));
  const V3 t_w = v_norm(v_cross((std::fabs(ns.y) < 0.92f) ? V3{0.0f, 1.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f}, ns)), b_w = v_norm(v_cross(ns, t_w));
  const float rib_ph = p.x * 2850.0f + p.z * 2150.0f, wale_s = std::sin(rib_ph), wale_c = std::cos(rib_ph);
  const float course_s = std::sin(p.y * 3600.0f + wale_s * 0.45f), diag_k = std::sin((p.x * 0.85f + p.y + p.z * 0.85f) * 2400.0f);
  const float tension_n = noise3({p.x * 24.0f, p.y * 54.0f, p.z * 24.0f}) - 0.5f;
  const float stitch_band = is_trim ? (1.0f - sstep(0.905f, 0.960f, in.ao)) : 0.0f;
  const float stitch_dash = stitch_band * sstep(0.30f, 0.80f, std::sin((p.x + p.y + p.z) * 1400.0f));
  const float ndv = c01(v_dot(ns, wo)), graze = std::pow(1.0f - ndv, 2.2f);
  // Anti-alias high-frequency rib weave at grazing angles so white straps & neckline hems stay stepping-free!
  const float bump_fade = in.front_face ? (sstep(0.32f, 0.82f, c01(v_dot(ns, ng))) * sstep(0.16f, 0.56f, ndv)) : 0.0f;
  const float bu = (wale_s * 0.028f + diag_k * 0.009f + tension_n * 0.018f + stitch_dash * 0.042f) * bump_fade;
  const float bv = (course_s * 0.014f + tension_n * 0.022f + stitch_dash * 0.016f) * bump_fade;
  V3 bn = in.front_face ? v_norm(v_add(ns, v_add(v_mul(t_w, bu), v_mul(b_w, bv))), ng) : ng;
  if (v_dot(bn, ng) < 0.45f) bn = v_norm(v_lerp(bn, ng, 0.65f), ng);
  const float hem_ao = is_trim ? (0.94f + 0.06f * sstep(0.86f, 0.97f, in.ao)) : 1.0f;
  const float shim = (1.0f + 0.013f * wale_c * bump_fade + 0.010f * tension_n + (is_light ? (0.010f * stitch_dash - 0.012f * stitch_band) : (-0.04f * stitch_dash))) * hem_ao;
  V3 out_alb = v_mul(alb, shim);
  if (is_light) {
    out_alb = {std::clamp(out_alb.x * (is_trim ? 0.992f : 1.005f), 0.01f, 0.955f),
               std::clamp(out_alb.y * (is_trim ? 0.996f : 1.010f), 0.01f, 0.960f),
               std::clamp(out_alb.z * (is_trim ? 1.004f : 1.018f), 0.01f, 0.970f)};
  } else {
    out_alb = {std::clamp(out_alb.x, 0.008f, 0.92f), std::clamp(out_alb.y, 0.008f, 0.92f), std::clamp(out_alb.z, 0.008f, 0.92f)};
  }
  out.albedo = arr_of(out_alb); out.bump_n = arr_of(bn); out.tangent = arr_of(b_w);
  out.anisotropy = is_trim ? 0.24f : 0.38f;
  out.roughness = std::clamp((is_trim ? 0.40f : 0.33f) - 0.025f * wale_c - 0.04f * stitch_dash, 0.25f, 0.56f);
  out.spec_weight = (is_trim ? 0.34f : 0.46f) + 0.08f * stitch_dash;
  out.clearcoat_weight = in.front_face ? (is_trim ? (0.07f + 0.04f * stitch_dash) : 0.13f) : 0.0f;
  out.clearcoat_rough = is_trim ? 0.31f : 0.26f;
  out.sheen_weight = std::clamp((is_trim ? 0.32f : 0.38f) + 0.36f * graze, 0.25f, 0.82f);
  out.sheen_tint = is_light ? std::array<float, 3>{0.96f, 0.98f, 1.00f}
                            : std::array<float, 3>{std::min(0.95f, out_alb.x * 1.45f + 0.08f), std::min(0.95f, out_alb.y * 1.45f + 0.08f), std::min(0.98f, out_alb.z * 1.55f + 0.12f)};
}

}  // namespace bs::render::sdf_detail
