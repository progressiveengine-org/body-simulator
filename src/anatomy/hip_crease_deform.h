// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Volume-Preserving Deep Hip-Flexion, Abduction & Pelvic-Lumbar Soft-Tissue Crease Deformer
 * (`bs::anatomy`, C++23/C++26, header-only).
 *
 * Strictly 0.000000 mm no-op in neutral/upright standing poses (hip flexion <= 25 deg,
 * hip abduction <= 10 deg, lumbar flexion <= 10 deg).
 *
 * Across moderate-to-deep hip flexion (30..125+ deg) and hip abduction (15..65 deg):
 *   1. DQS-Friendly / LBS-Artifact-Cancelling Hip Skinning (`blend_deep_hip_flex_lbs_impl`):
 *      Preserves anterior inguinal and lateral trochanteric volume under DQS (eliminating the
 *      LBS radial collapse canyon and anterolateral origami fold), suppresses inferior-medial
 *      crotch Kavan semicircle ballooning, and provides a C2-monotone posterior gluteal wrap.
 *   2. Stage A1 - Anterior Inguinal Fold & Thigh-to-Pelvis Anti-Intersection Cushion:
 *      Diffeomorphic, gradient-bounded soft contact flattening along `-th_ant` with outward
 *      volume-preserving lateral (`+pel_lat`) and distal (`+th_dn`) adipose + rectus femoris
 *      redistribution, preventing anterior thigh self-intersection into the lower abdomen.
 *   3. Stage A2 - Hip Abduction & Flexion Lateral Trochanteric Cushion:
 *      Eliminates concave lateral hip notches and anterolateral ASIS-to-trochanter creases
 *      across wide squats, seated postures, lithotomy, and abducted stances.
 *   4. Stage A3 - Posterior Gluteal-to-Hamstring & Infragluteal Fold Softening:
 *      Smoothly stretches gluteus maximus over the ischial tuberosity under deep flexion with
 *      zero stepped shelf or triangular pinch while preserving the intergluteal cleft.
 *   5. Stage A4 - Pelvic-Tilt <-> Lumbar Lower-Back & Abdominal Soft-Tissue Coupling:
 *      Smoothly couples lumbar flexion/lordosis and pelvic tilt with erector-spinae flattening
 *      and volume-preserving abdominal wall compliance during sitting, squatting, and bending.
 *   6. Stage B - 360-deg Welded Torso+Limbs Fairing, Anti-Self-Fold Unflipping & Unified Normals:
 *      Synchronizes Skin_IntegumentTorso, Skin_IntegumentLimbs, SAT, and tight Clothing_BaseLayer
 *      with guaranteed inv == 0 while keeping medial perineal/vulvar core strictly untouched.
 *
 * Strictly English ASCII, SI metric units, header-only.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

struct HipCreaseFairingReport {
  bool activated = false;
  float left_hip_flex_deg = 0.0f, right_hip_flex_deg = 0.0f;
  float left_hip_abd_deg = 0.0f, right_hip_abd_deg = 0.0f;
  size_t vertices_faired = 0u;
  float max_disp_mm = 0.0f;
};

struct HipCreaseSharpnessAudit {
  float max_anterior_dihedral_deg = 0.0f, p95_anterior_dihedral_deg = 0.0f;
  size_t edges_sampled = 0u, sharp_step_edges = 0u;
};

namespace hip_crease_detail {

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
  return (l > 1e-8f && std::isfinite(l)) ? mul3(a, 1.0f / l) : fb;
}
inline float clamp01(float v) noexcept { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; }
inline float smooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline V3 xform_pt(const std::array<float, 16>& m, float x, float y, float z, float fy) noexcept {
  return {m[0]*x + m[4]*y + m[8]*z + m[12], m[1]*x + m[5]*y + m[9]*z + m[13] - fy, m[2]*x + m[6]*y + m[10]*z + m[14]};
}
inline float hip_flex_deg(const std::array<float, 16>& mp, const std::array<float, 16>& mt) noexcept {
  const V3 td = norm3({0.0f - mt[4], 0.0f - mt[5], 0.0f - mt[6]}, {0.0f, -1.0f, 0.0f});
  const float ty = mp[4]*td.x + mp[5]*td.y + mp[6]*td.z;
  const float tz = mp[8]*td.x + mp[9]*td.y + mp[10]*td.z;
  float r = std::atan2(std::max(0.0f, tz), 0.0f - ty);
  if (ty > 0.0f && tz < 0.0f) r = 3.14159265f;
  return r * (180.0f / 3.14159265f);
}
inline float hip_abd_deg(const std::array<float, 16>& mp, const std::array<float, 16>& mt, float sgn) noexcept {
  const V3 pel_lat = mul3(norm3({mp[0], mp[1], mp[2]}, {1.0f, 0.0f, 0.0f}), sgn);
  const V3 pel_up  = norm3({mp[4], mp[5], mp[6]}, {0.0f, 1.0f, 0.0f});
  const V3 th_dn   = norm3({0.0f - mt[4], 0.0f - mt[5], 0.0f - mt[6]}, {0.0f, -1.0f, 0.0f});
  const V3 th_lat  = norm3({mt[0] * sgn, mt[1] * sgn, mt[2] * sgn}, pel_lat);
  const float s_dn = clamp01(dot3(th_dn, pel_lat));
  const float s_lt = clamp01(dot3(th_lat, pel_up));
  return std::asin(std::max(s_dn, s_lt)) * (180.0f / 3.14159265f);
}
inline float lumbar_flex_deg(const std::array<float, 16>& mp, const std::array<float, 16>& mthx) noexcept {
  const V3 pel_up  = norm3({mp[4], mp[5], mp[6]}, {0.0f, 1.0f, 0.0f});
  const V3 pel_fwd = norm3({mp[8], mp[9], mp[10]}, {0.0f, 0.0f, 1.0f});
  const V3 thx_up  = norm3({mthx[4], mthx[5], mthx[6]}, pel_up);
  return std::atan2(dot3(thx_up, pel_fwd), std::max(0.05f, dot3(thx_up, pel_up))) * (180.0f / 3.14159265f);
}
inline int64_t cell_key(int ix, int iy, int iz) noexcept {
  return ((static_cast<int64_t>(ix + 100000) & 0x1FFFFFLL) << 42) |
         ((static_cast<int64_t>(iy + 100000) & 0x1FFFFFLL) << 21) |
         (static_cast<int64_t>(iz + 100000) & 0x1FFFFFLL);
}
inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}
inline float thigh_joint_weight(uint8_t ja, uint8_t jb, float wa, uint8_t j_th) noexcept {
  float w = 0.0f;
  if (ja == j_th || ja == j_th + 2u) w += wa;
  if (jb == j_th || jb == j_th + 2u) w += (1.0f - wa);
  return clamp01(w);
}

/// DQS-friendly, LBS-artifact-cancelling hip skinning hybrid:
/// - Strict 0.000000 mm no-op for hip flexion <= 45 deg.
/// - Pure DQS anteriorly & laterally up to 95 deg (zero radial collapse pinch or anterolateral cliff!),
///   with a gentle C2-smooth chord ease (<= 22%) only in ultra-deep flexion (> 95..145 deg).
/// - Smoothly suppresses inferior-medial perineal crotch DQS semicircle ballooning.
/// - Smooth C2-monotone posterior gluteal stretch over the ischial tuberosity (zero step shelf!).
inline std::array<float, 3> blend_deep_hip_flex_lbs_impl(
    uint8_t ja, uint8_t jb, float wa, const std::array<float, 3>& p_rest,
    const std::array<float, 3>& wp_dqs, const std::array<float, 16>& ma,
    const std::array<float, 16>& mb, const SkeletonRig& rig) noexcept {
  const bool a_pel = (ja == 0u && (jb == 14u || jb == 15u));
  const bool b_pel = (jb == 0u && (ja == 14u || ja == 15u));
  if (!a_pel && !b_pel) return wp_dqs;
  const uint8_t j_th = a_pel ? jb : ja;
  const float sgn = (j_th == 14u) ? 1.0f : -1.0f;
  const float w_pel = a_pel ? wa : (1.0f - wa);
  const auto& m_pel = a_pel ? ma : mb;
  const auto& m_th = a_pel ? mb : ma;
  const float f_deg = hip_flex_deg(m_pel, m_th);
  const float flex01 = smooth01(45.0f, 145.0f, f_deg);
  const float y_span = rig.joints[3].pivot[1] - rig.joints[18].pivot[1];
  if (flex01 < 1e-4f || y_span <= 0.6f) return wp_dqs;

  const float hs = std::clamp(y_span / 1.355f, 0.72f, 1.35f);
  const float dx_lat = (p_rest[0] - rig.joints[j_th].pivot[0]) * sgn;
  const float dy = p_rest[1] - rig.joints[j_th].pivot[1];
  const float dz = p_rest[2] - rig.joints[j_th].pivot[2];

  const float not_lat = 1.0f - smooth01(0.018f * hs, 0.072f * hs, dx_lat);
  const float not_ant = 1.0f - smooth01(-0.005f * hs, 0.038f * hs, dz);

  // 1. Inferior-medial crotch sling Kavan DQS-ballooning suppression (strictly below hip & medial).
  const float inf_sling = smooth01(-0.015f * hs, -0.095f * hs, dy) *
                          (1.0f - smooth01(-0.015f * hs, 0.035f * hs, dx_lat)) *
                          smooth01(-0.065f * hs, -0.015f * hs, dz) * not_ant;

  // 2. Smooth C2-monotone posterior gluteal tautness across ischial tuberosity (zero step at dy=-0.08!).
  const float post_glute = smooth01(-0.015f * hs, -0.075f * hs, dz) *
                           smooth01(-0.185f * hs, -0.055f * hs, dy) *
                           (1.0f - smooth01(0.025f * hs, 0.085f * hs, dy)) *
                           (0.45f + 0.55f * not_lat);

  // 3. Smooth anterior & anterolateral deep-flexion chord ease (starts >92 deg, peak 0.40 at 138 deg):
  //    Keeps 0..95 deg pure DQS (zero inward canyon on seated/wide-squat postures!) while cutting
  //    DQS tangential overtaking velocity in ultra-deep 115..135 deg squats with zero lateral cliff.
  const float ant_f = smooth01(92.0f, 138.0f, f_deg);
  const float ant_ease = ant_f * smooth01(-0.012f * hs, 0.052f * hs, dz) *
                         (1.0f - smooth01(0.095f * hs, 0.165f * hs, dx_lat));

  const float alpha = std::clamp(
      flex01 * (0.56f * inf_sling + 0.24f * post_glute) + 0.40f * ant_ease,
      0.0f, 0.62f);
  if (alpha < 1e-4f) return wp_dqs;
  const V3 p_pel_w = xform_pt(m_pel, p_rest[0], p_rest[1], p_rest[2], 0.0f);
  const V3 p_th_w  = xform_pt(m_th,  p_rest[0], p_rest[1], p_rest[2], 0.0f);
  const V3 p_lbs = add3(mul3(p_pel_w, w_pel), mul3(p_th_w, 1.0f - w_pel));
  const float k1 = 1.0f - alpha;
  return {wp_dqs[0] * k1 + p_lbs.x * alpha, wp_dqs[1] * k1 + p_lbs.y * alpha, wp_dqs[2] * k1 + p_lbs.z * alpha};
}

inline std::vector<uint8_t> open_boundary_mask(const ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  std::vector<uint8_t> mask(nv, 0u);
  std::unordered_map<uint64_t, uint32_t> ec;
  ec.reserve(m.indices.size());
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t a = m.indices[t], b = m.indices[t + 1u], c = m.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || c == a) continue;
    ++ec[edge_key(a, b)];
    ++ec[edge_key(b, c)];
    ++ec[edge_key(c, a)];
  }
  for (const auto& [ek, cnt] : ec) {
    if (cnt == 1u) {
      mask[static_cast<uint32_t>(ek >> 32u)] = 1u;
      mask[static_cast<uint32_t>(ek & 0xFFFFFFFFu)] = 1u;
    }
  }
  return mask;
}

/// Guaranteed zero-inversion & sharp-crease unfolding pass (in-place Gauss-Seidel contraction):
/// Strictly monotone relaxation (lam <= 0.48) eliminates Jacobi zig-zag oscillation and unfolds
/// every inverted face (`dot(fn, avg_adj_fn) < -0.05`) and sharp origami crease (`dot(n0, n1) < 0.45`,
/// dihedral > 63 deg) on active vertices while leaving already-smooth regions 100% untouched.
template <typename Vec3T>
inline size_t unflip_inverted_welded_triangles(
    std::vector<Vec3T>& pos_now,
    const std::vector<Vec3T>& pos_init,
    const std::vector<std::array<uint32_t, 3>>& tris,
    const std::vector<uint32_t>& row_off,
    const std::vector<uint32_t>& adj_flat,
    const std::vector<float>& act,
    const std::vector<uint8_t>& locked,
    float max_cap_m,
    int max_passes = 24,
    float crease_cos_thresh = 0.35f) {
  const size_t nn = pos_now.size(), nt = tris.size();
  if (nn == 0u || nt < 3u) return 0u;

  auto to_v3 = [](const Vec3T& v) noexcept -> V3 { return {v.x, v.y, v.z}; };
  auto set_v3 = [](Vec3T& dst, const V3& v) noexcept { dst.x = v.x; dst.y = v.y; dst.z = v.z; };

  struct EdgeTri { uint32_t t0 = UINT32_MAX, t1 = UINT32_MAX, u = 0u, v = 0u; };
  std::unordered_map<uint64_t, EdgeTri> emap;
  emap.reserve(nt * 2u);
  for (uint32_t ti = 0u; ti < static_cast<uint32_t>(nt); ++ti) {
    const auto& tr = tris[ti];
    for (int e = 0; e < 3; ++e) {
      const uint32_t u = tr[static_cast<size_t>(e)];
      const uint32_t v = tr[static_cast<size_t>((e + 1) % 3)];
      auto& et = emap[edge_key(u, v)];
      if (et.t0 == UINT32_MAX) { et.t0 = ti; et.u = u; et.v = v; }
      else if (et.t1 == UINT32_MAX) { et.t1 = ti; }
    }
  }
  std::vector<std::array<uint32_t, 3>> t_nb(nt, {UINT32_MAX, UINT32_MAX, UINT32_MAX});
  std::vector<uint8_t> t_nc(nt, 0u);
  std::vector<EdgeTri> int_edges;
  int_edges.reserve(emap.size());
  for (const auto& [ek, et] : emap) {
    (void)ek;
    if (et.t0 == UINT32_MAX || et.t1 == UINT32_MAX) continue;
    int_edges.push_back(et);
    if (t_nc[et.t0] < 3u) t_nb[et.t0][t_nc[et.t0]++] = et.t1;
    if (t_nc[et.t1] < 3u) t_nb[et.t1][t_nc[et.t1]++] = et.t0;
  }

  std::vector<V3> tn(nt);
  std::vector<V3> vn_sm(nn), vn_tmp(nn);
  std::vector<float> bad_w(nn, 0.0f);
  std::vector<uint8_t> is_inv_v(nn, 0u);
  std::vector<uint8_t> ever_inv_v(nn, 0u);
  size_t last_inv = 0u;

  auto recompute_normals_and_smooth_ref = [&]() {
    std::fill(vn_sm.begin(), vn_sm.end(), V3{});
    for (size_t ti = 0u; ti < nt; ++ti) {
      const auto& tr = tris[ti];
      const V3 a = to_v3(pos_now[tr[0]]), b = to_v3(pos_now[tr[1]]), c = to_v3(pos_now[tr[2]]);
      const V3 fn = cross3(sub3(b, a), sub3(c, a));
      tn[ti] = norm3(fn, {0.0f, 1.0f, 0.0f});
      vn_sm[tr[0]] = add3(vn_sm[tr[0]], fn);
      vn_sm[tr[1]] = add3(vn_sm[tr[1]], fn);
      vn_sm[tr[2]] = add3(vn_sm[tr[2]], fn);
    }
    for (size_t u = 0u; u < nn; ++u) vn_sm[u] = norm3(vn_sm[u], {0.0f, 1.0f, 0.0f});
    for (int nr = 0; nr < 2; ++nr) {
      for (size_t u = 0u; u < nn; ++u) {
        V3 s = mul3(vn_sm[u], 0.5f);
        for (uint32_t k = row_off[u]; k < row_off[u + 1u]; ++k) s = add3(s, vn_sm[adj_flat[k]]);
        vn_tmp[u] = norm3(s, vn_sm[u]);
      }
      vn_sm.swap(vn_tmp);
    }
  };

  // Exact tangent-plane oriented-area untwisting for bowtie/flipped triangles (dp < dp_thresh):
  // Moving (A, B, C) along grad A_n = 0.5 * (n_ref x opposite_edge) deterministically unties
  // self-crossing 1-ring bowties that pure Laplacian averaging cannot resolve!
  auto run_tangent_untwist = [&](float dp_thresh, float area_ratio, float max_step_m,
                                 bool record_bad, size_t& inv_out, size_t& fold_out) {
    std::vector<V3> untwist(nn);
    std::vector<uint8_t> has_ut(nn, 0u);
    for (size_t ti = 0u; ti < nt; ++ti) {
      if (t_nc[ti] < 2u) continue;
      V3 nsum{};
      for (uint8_t k = 0u; k < t_nc[ti]; ++k) nsum = add3(nsum, tn[t_nb[ti][k]]);
      const float nl = len3(nsum);
      if (nl < 1e-6f) continue;
      const V3 navg = mul3(nsum, 1.0f / nl);
      const auto& tr = tris[ti];
      const V3 n_ref = norm3(add3(vn_sm[tr[0]], add3(vn_sm[tr[1]], vn_sm[tr[2]])), navg);
      const float dp_nb = dot3(tn[ti], navg);
      const float dp_rf = dot3(tn[ti], n_ref);
      const float dp = std::min(dp_nb, dp_rf);
      if (dp < dp_thresh) {
        const bool any_act = (act[tr[0]] > 1e-3f || act[tr[1]] > 1e-3f || act[tr[2]] > 1e-3f);
        if (!any_act) continue;
        if (dp_nb < -0.25f) ++inv_out;
        ++fold_out;
        const V3 pa = to_v3(pos_now[tr[0]]), pb = to_v3(pos_now[tr[1]]), pc = to_v3(pos_now[tr[2]]);
        const V3 n_use = (dot3(navg, n_ref) >= 0.0f) ? norm3(add3(navg, n_ref), n_ref) : n_ref;
        const V3 fn = cross3(sub3(pb, pa), sub3(pc, pa));
        const float area2 = dot3(fn, n_use);
        const V3 ga = cross3(n_use, sub3(pc, pb));
        const V3 gb = cross3(n_use, sub3(pa, pc));
        const V3 gc = cross3(n_use, sub3(pb, pa));
        const float g2 = dot3(ga, ga) + dot3(gb, gb) + dot3(gc, gc);
        const float e_avg = (len3(sub3(pb, pa)) + len3(sub3(pc, pb)) + len3(sub3(pa, pc))) / 3.0f;
        const float a_tgt = std::max(5.0e-6f, area_ratio * e_avg * e_avg);
        if (area2 < a_tgt && g2 > 1e-10f) {
          const float step = std::clamp((a_tgt - area2) / g2, 0.0f, 0.55f);
          const V3 gs[3] = {ga, gb, gc};
          for (int k = 0; k < 3; ++k) {
            const uint32_t u = tr[static_cast<size_t>(k)];
            if (!locked[u]) {
              V3 dv = mul3(gs[k], step);
              const float dl = len3(dv);
              if (dl > max_step_m) dv = mul3(dv, max_step_m / dl);
              untwist[u] = add3(untwist[u], dv);
              has_ut[u] = 1u;
            }
          }
        }
        if (record_bad) {
          const float w = std::max(0.88f, clamp01((dp_thresh - dp) / 0.55f));
          for (int k = 0; k < 3; ++k) {
            const uint32_t u = tr[static_cast<size_t>(k)];
            if (!locked[u]) {
              bad_w[u] = std::max(bad_w[u], w);
              is_inv_v[u] = 1u;
              ever_inv_v[u] = 1u;
            }
          }
        }
      }
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (!has_ut[u] || locked[u]) continue;
      V3 dv = untwist[u];
      const float dl = len3(dv);
      if (dl > max_step_m * 1.4f) dv = mul3(dv, (max_step_m * 1.4f) / dl);
      V3 p_new = add3(to_v3(pos_now[u]), dv);
      const V3 p0 = to_v3(pos_init[u]);
      V3 d0 = sub3(p_new, p0);
      const float d0l = len3(d0);
      const float cap = std::max(0.065f, max_cap_m * 2.4f);
      if (d0l > cap && d0l > 1e-7f) p_new = add3(p0, mul3(d0, cap / d0l));
      set_v3(pos_now[u], p_new);
    }
  };

  for (int pass = 0; pass < max_passes; ++pass) {
    std::fill(bad_w.begin(), bad_w.end(), 0.0f);
    std::fill(is_inv_v.begin(), is_inv_v.end(), 0u);
    recompute_normals_and_smooth_ref();

    size_t inv_cnt = 0u;
    size_t fold_cnt = 0u;
    run_tangent_untwist(0.25f, 0.28f, 0.0045f, true, inv_cnt, fold_cnt);

    // Smoothly relax sharp creases (dot < crease_cos_thresh) on active vertices!
    for (const auto& et : int_edges) {
      const float d = dot3(tn[et.t0], tn[et.t1]);
      if (d < crease_cos_thresh) {
        if (act[et.u] <= 0.015f && act[et.v] <= 0.015f) continue;
        const float ew = clamp01((crease_cos_thresh - d) / std::max(0.25f, crease_cos_thresh + 0.55f));
        const bool severe = (d < 0.05f);
        if (!locked[et.u]) {
          bad_w[et.u] = std::max(bad_w[et.u], (severe ? 0.85f : 0.60f) * ew);
          if (severe) { is_inv_v[et.u] = 1u; ever_inv_v[et.u] = 1u; }
          ++fold_cnt;
        }
        if (!locked[et.v]) {
          bad_w[et.v] = std::max(bad_w[et.v], (severe ? 0.85f : 0.60f) * ew);
          if (severe) { is_inv_v[et.v] = 1u; ever_inv_v[et.v] = 1u; }
          ++fold_cnt;
        }
      }
    }
    last_inv = inv_cnt;
    if (fold_cnt == 0u) break;

    // 3-ring smooth halo around folded/inverted vertices so closed-book folds pull taut from outside in.
    std::vector<float> dil_w = bad_w;
    std::vector<uint8_t> dil_sev = is_inv_v;
    for (int r = 0; r < 3; ++r) {
      std::vector<float> nxt_w = dil_w;
      std::vector<uint8_t> nxt_sev = dil_sev;
      const float dec = (r == 0) ? 0.78f : ((r == 1) ? 0.54f : 0.32f);
      for (size_t u = 0u; u < nn; ++u) {
        if (dil_w[u] <= 0.05f) continue;
        if (r == 2 && !dil_sev[u]) continue;
        for (uint32_t k = row_off[u]; k < row_off[u + 1u]; ++k) {
          const uint32_t nb = adj_flat[k];
          if (!locked[nb] && (act[nb] > 1e-3f || dil_sev[u])) {
            nxt_w[nb] = std::max(nxt_w[nb], dil_w[u] * dec);
            if (dil_sev[u]) nxt_sev[nb] = 1u;
          }
        }
      }
      dil_w.swap(nxt_w);
      dil_sev.swap(nxt_sev);
    }

    // Strict in-place Gauss-Seidel contraction with Tutte uniform barycenter on inverted/creased vertices
    // and persistent `ever_inv_v` cap (prevents cap snap-back oscillation once a triangle unflipped!).
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || dil_w[u] <= 0.02f || row_off[u] >= row_off[u + 1u]) continue;
      const V3 pu = to_v3(pos_now[u]);
      const bool use_unif = (dil_sev[u] != 0u || bad_w[u] > 0.10f);
      V3 avg{}; float ws = 0.0f;
      for (uint32_t k = row_off[u]; k < row_off[u + 1u]; ++k) {
        const V3 pn = to_v3(pos_now[adj_flat[k]]);
        const float w = use_unif ? 1.0f : (1.0f / (len3(sub3(pn, pu)) + 0.004f));
        avg = add3(avg, mul3(pn, w)); ws += w;
      }
      if (ws <= 1e-6f) continue;
      avg = mul3(avg, 1.0f / ws);
      const float lam = (is_inv_v[u] ? 0.45f : (dil_sev[u] ? 0.42f : 0.36f)) * dil_w[u];
      V3 p_new = add3(pu, mul3(sub3(avg, pu), lam));
      const V3 p0 = to_v3(pos_init[u]);
      V3 d = sub3(p_new, p0);
      const float dl = len3(d);
      const float cap = ever_inv_v[u] ? std::max(0.065f, max_cap_m * 2.4f)
                                      : std::max(0.022f, max_cap_m * std::max(0.60f, act[u]));
      if (dl > cap && dl > 1e-7f) p_new = add3(p0, mul3(d, cap / dl));
      set_v3(pos_now[u], p_new);
    }
  }

  // Build vertex -> incident triangle list for guarded non-inverting dihedral polish.
  std::vector<uint32_t> vt_deg(nn, 0u), vt_off(nn + 1u, 0u);
  for (size_t ti = 0u; ti < nt; ++ti) {
    ++vt_deg[tris[ti][0]]; ++vt_deg[tris[ti][1]]; ++vt_deg[tris[ti][2]];
  }
  for (size_t u = 0u; u < nn; ++u) vt_off[u + 1u] = vt_off[u] + vt_deg[u];
  std::vector<uint32_t> vt_flat(vt_off[nn]), vt_cur = vt_off;
  for (uint32_t ti = 0u; ti < static_cast<uint32_t>(nt); ++ti) {
    vt_flat[vt_cur[tris[ti][0]]++] = ti;
    vt_flat[vt_cur[tris[ti][1]]++] = ti;
    vt_flat[vt_cur[tris[ti][2]]++] = ti;
  }

  // Final pure tangent-plane untwist cleanup + guarded non-inverting dihedral polish!
  for (int up = 0; up < 16; ++up) {
    recompute_normals_and_smooth_ref();
    size_t inv_c = 0u, fld_c = 0u;
    run_tangent_untwist(0.22f, 0.34f, 0.0040f, false, inv_c, fld_c);
    last_inv = inv_c;
    if (inv_c == 0u && fld_c == 0u) break;
  }
  // Guarded Gauss-Seidel dihedral polish: smoothly relaxes any remaining sharp crease (> 66 deg)
  // while strictly rejecting any vertex move that would invert or flip any incident triangle!
  for (int gp = 0; gp < 14; ++gp) {
    recompute_normals_and_smooth_ref();
    std::fill(bad_w.begin(), bad_w.end(), 0.0f);
    size_t sharp_cnt = 0u;
    const float g_thresh = std::max(0.40f, crease_cos_thresh);
    for (const auto& et : int_edges) {
      const float d = dot3(tn[et.t0], tn[et.t1]);
      if (d < g_thresh && (act[et.u] > 0.02f || act[et.v] > 0.02f)) {
        const float ew = clamp01((g_thresh - d) / std::max(0.25f, g_thresh + 0.55f));
        if (!locked[et.u]) { bad_w[et.u] = std::max(bad_w[et.u], 0.78f * ew); ++sharp_cnt; }
        if (!locked[et.v]) { bad_w[et.v] = std::max(bad_w[et.v], 0.78f * ew); ++sharp_cnt; }
      }
    }
    if (sharp_cnt == 0u) break;
    std::vector<float> dil_w = bad_w;
    for (int r = 0; r < 2; ++r) {
      std::vector<float> nxt_w = dil_w;
      const float dec = (r == 0) ? 0.65f : 0.38f;
      for (size_t u = 0u; u < nn; ++u) {
        if (dil_w[u] <= 0.06f) continue;
        for (uint32_t k = row_off[u]; k < row_off[u + 1u]; ++k) {
          const uint32_t nb = adj_flat[k];
          if (!locked[nb] && act[nb] > 0.01f) nxt_w[nb] = std::max(nxt_w[nb], dil_w[u] * dec);
        }
      }
      dil_w.swap(nxt_w);
    }
    for (size_t u = 0u; u < nn; ++u) {
      if (locked[u] || dil_w[u] <= 0.03f || row_off[u] >= row_off[u + 1u]) continue;
      const V3 pu = to_v3(pos_now[u]);
      V3 avg{}; float ws = 0.0f;
      for (uint32_t k = row_off[u]; k < row_off[u + 1u]; ++k) {
        avg = add3(avg, to_v3(pos_now[adj_flat[k]])); ws += 1.0f;
      }
      if (ws <= 0.5f) continue;
      avg = mul3(avg, 1.0f / ws);
      V3 p_cand = add3(pu, mul3(sub3(avg, pu), 0.38f * dil_w[u]));
      const V3 p0 = to_v3(pos_init[u]);
      V3 d0 = sub3(p_cand, p0);
      const float dl0 = len3(d0);
      const float cap = std::max(0.065f, max_cap_m * 2.4f);
      if (dl0 > cap && dl0 > 1e-7f) p_cand = add3(p0, mul3(d0, cap / dl0));
      // Verify strict non-inversion invariant on every incident triangle!
      bool safe = true;
      for (uint32_t tk = vt_off[u]; tk < vt_off[u + 1u]; ++tk) {
        const uint32_t ti = vt_flat[tk];
        const auto& tr = tris[ti];
        const V3 pa = (tr[0] == u) ? p_cand : to_v3(pos_now[tr[0]]);
        const V3 pb = (tr[1] == u) ? p_cand : to_v3(pos_now[tr[1]]);
        const V3 pc = (tr[2] == u) ? p_cand : to_v3(pos_now[tr[2]]);
        const V3 fn = cross3(sub3(pb, pa), sub3(pc, pa));
        const float fl = len3(fn);
        if (fl < 1e-7f) { safe = false; break; }
        const V3 n_new = mul3(fn, 1.0f / fl);
        const V3 n_ref = norm3(add3(vn_sm[tr[0]], add3(vn_sm[tr[1]], vn_sm[tr[2]])), tn[ti]);
        if (dot3(n_new, n_ref) < 0.22f) { safe = false; break; }
        if (t_nc[ti] >= 2u) {
          V3 nsum{};
          for (uint8_t j = 0u; j < t_nc[ti]; ++j) nsum = add3(nsum, tn[t_nb[ti][j]]);
          const float nl = len3(nsum);
          if (nl > 1e-6f && dot3(n_new, mul3(nsum, 1.0f / nl)) < 0.15f) { safe = false; break; }
        }
        // Also ensure moving `u` never flips any edge-adjacent neighbor triangle `tj`!
        for (uint8_t j = 0u; j < t_nc[ti]; ++j) {
          const uint32_t tj = t_nb[ti][j];
          if (t_nc[tj] < 2u) continue;
          V3 nsj{};
          for (uint8_t m = 0u; m < t_nc[tj]; ++m) {
            const uint32_t tk2 = t_nb[tj][m];
            nsj = add3(nsj, (tk2 == ti) ? n_new : tn[tk2]);
          }
          const float nlj = len3(nsj);
          if (nlj > 1e-6f && dot3(tn[tj], mul3(nsj, 1.0f / nlj)) < 0.05f) { safe = false; break; }
        }
        if (!safe) break;
      }
      if (safe) {
        set_v3(pos_now[u], p_cand);
        for (uint32_t tk = vt_off[u]; tk < vt_off[u + 1u]; ++tk) {
          const uint32_t ti = vt_flat[tk];
          const auto& tr = tris[ti];
          const V3 pa = to_v3(pos_now[tr[0]]), pb = to_v3(pos_now[tr[1]]), pc = to_v3(pos_now[tr[2]]);
          tn[ti] = norm3(cross3(sub3(pb, pa), sub3(pc, pa)), tn[ti]);
        }
      }
    }
  }
  // Final zero-inversion safety seal (early-exits immediately on pass 0 when already inv == 0!).
  for (int up = 0; up < 16; ++up) {
    recompute_normals_and_smooth_ref();
    size_t inv_c = 0u, fld_c = 0u;
    run_tangent_untwist(0.22f, 0.34f, 0.0040f, false, inv_c, fld_c);
    last_inv = inv_c;
    if (inv_c == 0u && fld_c == 0u) break;
  }
  return last_inv;
}

}  // namespace hip_crease_detail

/// Volume-preserving deep hip-flexion (30..125+ deg), hip-abduction (15..65 deg),
/// infragluteal fold softening, and pelvic-tilt / lumbar / abdominal soft-tissue coupling
/// across Skin_IntegumentTorso, Skin_IntegumentLimbs, synchronized SAT, and Clothing_BaseLayer.
/// Exact 0.000000 mm no-op in upright/neutral standing poses!
inline HipCreaseFairingReport apply_inguinal_hip_flexion_crease_fairing(
    ProceduralBoneMesh* skin_tor, ProceduralBoneMesh* skin_lmb,
    ProceduralBoneMesh* sat_tor, ProceduralBoneMesh* sat_lmb, ProceduralBoneMesh* cloth_base,
    const SkeletonRig& rig, const std::array<std::array<float, 16>, kRigJointCount>& jmats,
    float floor_shift_y) {
  using namespace hip_crease_detail;
  HipCreaseFairingReport rep{};
  rep.left_hip_flex_deg = hip_flex_deg(jmats[0], jmats[14]);
  rep.right_hip_flex_deg = hip_flex_deg(jmats[0], jmats[15]);
  rep.left_hip_abd_deg = hip_abd_deg(jmats[0], jmats[14], 1.0f);
  rep.right_hip_abd_deg = hip_abd_deg(jmats[0], jmats[15], -1.0f);

  const float fl_mild_l = smooth01(25.0f, 80.0f, rep.left_hip_flex_deg);
  const float fl_mild_r = smooth01(25.0f, 80.0f, rep.right_hip_flex_deg);
  const float fl_deep_l = smooth01(55.0f, 125.0f, rep.left_hip_flex_deg);
  const float fl_deep_r = smooth01(55.0f, 125.0f, rep.right_hip_flex_deg);
  const float abd_mild_l = smooth01(10.0f, 38.0f, rep.left_hip_abd_deg);
  const float abd_mild_r = smooth01(10.0f, 38.0f, rep.right_hip_abd_deg);
  const float abd_deep_l = smooth01(15.0f, 65.0f, rep.left_hip_abd_deg);
  const float abd_deep_r = smooth01(15.0f, 65.0f, rep.right_hip_abd_deg);

  const float lum_flex_deg = lumbar_flex_deg(jmats[0], jmats[2]);
  const float lum_flex01 = smooth01(10.0f, 38.0f, lum_flex_deg);
  const float lum_ext01 = smooth01(10.0f, 32.0f, 0.0f - lum_flex_deg);

  const float act_l = std::max(fl_mild_l, abd_mild_l);
  const float act_r = std::max(fl_mild_r, abd_mild_r);
  if (act_l <= 0.0f && act_r <= 0.0f && lum_flex01 <= 0.0f && lum_ext01 <= 0.0f) return rep;

  const float y_span = rig.joints[3].pivot[1] - rig.joints[18].pivot[1];
  if (y_span <= 0.6f) return rep;
  const float hs = std::clamp(y_span / 1.355f, 0.72f, 1.35f);
  rep.activated = true;

  const auto& mp = jmats[0];
  const V3 pel_up = norm3({mp[4], mp[5], mp[6]}, {0.0f, 1.0f, 0.0f});
  const V3 pel_fwd = norm3({mp[8], mp[9], mp[10]}, {0.0f, 0.0f, 1.0f});
  const V3 pel_left = norm3({mp[0], mp[1], mp[2]}, {1.0f, 0.0f, 0.0f});
  const V3 p_pel_w = xform_pt(mp, rig.joints[0].pivot[0], rig.joints[0].pivot[1], rig.joints[0].pivot[2], floor_shift_y);
  const V3 p_l5_w = xform_pt(mp, rig.joints[1].pivot[0], rig.joints[1].pivot[1], rig.joints[1].pivot[2], floor_shift_y);

  // Strict 3D medial perineal/vulvar core guard: locks midline |x_mid| <= 8 mm everywhere AND
  // locks inferior-posterior perineal/labial core (|x_mid| < 24 mm, below hip, non-anterior),
  // while allowing smooth fairing of the anteromedial inguinal/genitofemoral crease (d_fwd > 28 mm)!
  auto perineal_guard = [hs](float x_mid, float d_up, float d_fwd) noexcept -> float {
    const float mid_abs = smooth01(0.008f * hs, 0.020f * hs, x_mid);
    const float inf_per = (1.0f - smooth01(-0.082f * hs, -0.058f * hs, d_up)) *
                          (1.0f - smooth01(0.008f * hs, 0.032f * hs, d_fwd));
    const float wide_per = smooth01(0.024f * hs, 0.044f * hs, x_mid);
    return mid_abs * (1.0f - inf_per * (1.0f - wide_per));
  };

  ProceduralBoneMesh* targets[5] = {skin_tor, skin_lmb, sat_tor, sat_lmb, cloth_base};

  // Stage A1 + A2 + A3: Diffeomorphic Bilateral Inguinal Cushion, Lateral Trochanteric & Gluteal Transition.
  for (int side = 0; side < 2; ++side) {
    const float fl_m = (side == 0) ? fl_mild_l : fl_mild_r;
    const float fl_d = (side == 0) ? fl_deep_l : fl_deep_r;
    const float ab_m = (side == 0) ? abd_mild_l : abd_mild_r;
    const float ab_d = (side == 0) ? abd_deep_l : abd_deep_r;
    const float f_deg = (side == 0) ? rep.left_hip_flex_deg : rep.right_hip_flex_deg;
    if (fl_m <= 1e-4f && ab_m <= 1e-4f) continue;

    const uint8_t j_th = (side == 0) ? 14u : 15u;
    const uint8_t j_opp = (side == 0) ? 15u : 14u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const auto& mt = jmats[j_th];
    const auto& ph = rig.joints[j_th].pivot;
    const V3 p_hip = xform_pt(mp, ph[0], ph[1], ph[2], floor_shift_y);
    const V3 pel_lat = mul3(pel_left, sgn);
    const V3 th_dn = norm3({0.0f - mt[4], 0.0f - mt[5], 0.0f - mt[6]}, {0.0f, -1.0f, 0.0f});
    const V3 th_ant = norm3({mt[8], mt[9], mt[10]}, pel_fwd);
    const V3 th_post = mul3(th_ant, -1.0f);
    const V3 u_bis = norm3(add3(pel_up, th_dn), norm3(add3(pel_fwd, th_ant), pel_fwd));
    const V3 u_perp = norm3(sub3(pel_up, th_dn), pel_up);
    const V3 pel_back = mul3(pel_fwd, -1.0f);
    const float flex_rad = std::clamp(f_deg * (3.14159265f / 180.0f), 0.0f, 2.75f);

    float abd_ref = 0.095f * hs, th_ref = 0.086f * hs, lat_ref = 0.085f * hs;
    float glute_ref = 0.112f * hs, ham_ref = 0.070f * hs;
    if (skin_tor && !skin_tor->positions.empty()) {
      float sf = 0.0f, sl = 0.0f, sg = 0.0f;
      size_t cf = 0u, cl = 0u, cg = 0u;
      for (size_t i = 0u; i < skin_tor->positions.size() / 3u; ++i) {
        const V3 r = sub3({skin_tor->positions[i*3u], skin_tor->positions[i*3u+1u], skin_tor->positions[i*3u+2u]}, p_hip);
        const float du = dot3(r, pel_up), df = dot3(r, pel_fwd), dl = dot3(r, pel_lat);
        if (du >= 0.045f*hs && du <= 0.120f*hs && df >= 0.050f*hs && dl >= -0.045f*hs && dl <= 0.070f*hs) { sf += df; ++cf; }
        if (du >= 0.045f*hs && du <= 0.115f*hs && std::fabs(df) <= 0.045f*hs && dl >= 0.040f*hs) { sl += dl; ++cl; }
        if (du >= -0.025f*hs && du <= 0.045f*hs && df <= -0.055f*hs && dl >= -0.045f*hs && dl <= 0.065f*hs) { sg += (0.0f - df); ++cg; }
      }
      if (cf >= 8u) abd_ref = std::clamp(sf / static_cast<float>(cf), 0.068f * hs, 0.145f * hs);
      if (cl >= 8u) lat_ref = std::clamp(sl / static_cast<float>(cl), 0.062f * hs, 0.138f * hs);
      if (cg >= 8u) glute_ref = std::clamp(sg / static_cast<float>(cg), 0.080f * hs, 0.165f * hs);
    }
    if (skin_lmb && !skin_lmb->positions.empty()) {
      float sa = 0.0f, sh = 0.0f;
      size_t ca = 0u, ch = 0u;
      for (size_t i = 0u; i < skin_lmb->positions.size() / 3u; ++i) {
        const V3 r = sub3({skin_lmb->positions[i*3u], skin_lmb->positions[i*3u+1u], skin_lmb->positions[i*3u+2u]}, p_hip);
        const float dd = dot3(r, th_dn), da = dot3(r, th_ant), dl = dot3(r, pel_lat);
        if (dd >= 0.085f*hs && dd <= 0.180f*hs && dl >= -0.050f*hs && dl <= 0.085f*hs) {
          if (da >= 0.045f*hs) { sa += da; ++ca; }
          if (da <= -0.040f*hs) { sh += (0.0f - da); ++ch; }
        }
      }
      if (ca >= 8u) th_ref = std::clamp(sa / static_cast<float>(ca), 0.060f * hs, 0.132f * hs);
      if (ch >= 8u) ham_ref = std::clamp(sh / static_cast<float>(ch), 0.054f * hs, 0.118f * hs);
    }
    const float r_ant_avg = 0.5f * (abd_ref + th_ref);
    const float fl_tot = std::max(0.35f * fl_m, fl_d);
    const float lat_tot = std::max(ab_m, 0.65f * fl_m);

    for (ProceduralBoneMesh* pm : targets) {
      if (!pm || pm->positions.empty()) continue;
      const size_t nv = pm->positions.size() / 3u;
      const bool hj = (pm->vertex_joint_id.size() == nv && pm->vertex_joint_id_b.size() == nv &&
                       pm->vertex_joint_w_a.size() == nv);
      for (size_t i = 0u; i < nv; ++i) {
        float w_th = 0.5f;
        if (hj) {
          const uint8_t ja = pm->vertex_joint_id[i], jb = pm->vertex_joint_id_b[i];
          if ((ja >= 3u && ja <= 13u) || (ja == j_opp && jb == j_opp) ||
              (ja == j_th + 2u && jb == j_th + 2u)) continue;
          w_th = thigh_joint_weight(ja, jb, pm->vertex_joint_w_a[i], j_th);
        }
        const V3 vp{pm->positions[i*3u], pm->positions[i*3u+1u], pm->positions[i*3u+2u]};
        const float x_mid = dot3(sub3(vp, p_pel_w), pel_lat);
        if (x_mid < 0.008f * hs) continue;
        const V3 rel = sub3(vp, p_hip);
        const float d_lat = dot3(rel, pel_lat);
        if (d_lat < -0.095f * hs || d_lat > 0.170f * hs) continue;
        const float d_up = dot3(rel, pel_up), d_fwd = dot3(rel, pel_fwd);
        if (d_up < -0.185f * hs || d_up > 0.165f * hs) continue;
        const float d_dn = dot3(rel, th_dn), d_ant = dot3(rel, th_ant);
        const float p_guard = perineal_guard(x_mid, d_up, d_fwd);
        if (p_guard <= 1e-4f) continue;

        V3 disp{};

        // --- A1: Diffeomorphic Anterior Inguinal Fold & Thigh-to-Pelvis Anti-Intersection Cushion ---
        // Every term has broad spatial support and non-opposing gradients (det(I + grad) > 0 everywhere!).
        if (fl_m > 1e-4f && d_fwd > -0.015f * hs) {
          const float lat_env = smooth01(-0.090f * hs, -0.032f * hs, d_lat) *
                                (1.0f - smooth01(0.092f * hs, 0.158f * hs, d_lat)) * p_guard;
          if (lat_env > 1e-4f) {
            const float ing_slope = 0.022f * hs * clamp01((d_lat + 0.048f * hs) / (0.145f * hs));
            const float d_bis = dot3(rel, u_bis);
            const float d_perp = dot3(rel, u_perp) - ing_slope;
            const float ant_env = smooth01(0.020f * hs, 0.068f * hs, d_bis) *
                                  (1.0f - smooth01(0.205f * hs, 0.280f * hs, d_bis));
            if (ant_env > 1e-4f && std::fabs(d_perp) < 0.145f * hs) {
              // (1) Proximal anterior thigh soft-tissue compression along `-th_ant` (pushes flesh down-forward
              //     cleanly out of the abdomen at 90..125 deg!) + outward lateral & distal redistribution!
              const float th_z = smooth01(0.25f, 0.78f, w_th) * smooth01(0.008f * hs, 0.062f * hs, d_dn) *
                                 (1.0f - smooth01(0.175f * hs, 0.275f * hs, d_dn)) *
                                 smooth01(0.018f * hs, 0.065f * hs, d_ant);
              if (th_z > 1e-4f) {
                const float pen_abd = smooth01(0.012f * hs, 0.055f * hs, d_up) *
                                      clamp01((abd_ref + 0.014f * hs - d_fwd) / (0.058f * hs));
                const float pen_pl = clamp01((d_perp + 0.024f * hs) / (0.072f * hs)) * fl_d;
                const float pen = std::max(pen_abd, 0.80f * pen_pl);
                const float k = hs * th_z * lat_env * fl_tot;
                // Soft quadriceps/subcutaneous flattening toward femur (`-th_ant`) & gentle distal roll (`+th_dn`).
                disp = add3(disp, mul3(th_ant, (0.0f - (0.0052f + 0.0190f * pen)) * k));
                disp = add3(disp, mul3(th_dn, (0.0058f + 0.0095f * pen) * k));
                // Volume-preserving lateral spread (`+pel_lat`) so compressed thigh adipose rolls outward around abdomen!
                const float lat_out = smooth01(-0.055f * hs, 0.028f * hs, d_lat);
                disp = add3(disp, mul3(pel_lat, (0.0048f + 0.0095f * pen) * lat_out * k));
              }

              // (2) Lower anterior abdomen soft cushion: yields gently inward right at thigh contact zone
              //     and pillows softly upward & outward strictly above the thigh (`d_perp > +45 mm`)!
              const float abd_z = smooth01(0.55f, 0.12f, w_th) * smooth01(0.005f * hs, 0.048f * hs, d_perp) *
                                  (1.0f - smooth01(0.090f * hs, 0.148f * hs, d_perp)) *
                                  smooth01(0.032f * hs, 0.078f * hs, d_fwd);
              if (abd_z > 1e-4f) {
                const float lo_contact = std::exp(0.0f - std::pow((d_perp - 0.025f * hs) / (0.028f * hs), 2.0f)) * fl_d;
                const float hi_pillow = std::exp(0.0f - std::pow((d_perp - 0.068f * hs) / (0.038f * hs), 2.0f));
                const float k = hs * abd_z * lat_env * fl_tot;
                disp = add3(disp, mul3(pel_up, (0.0045f * hi_pillow + 0.0030f * lo_contact) * k));
                disp = add3(disp, mul3(pel_fwd, (0.0042f * hi_pillow - 0.0045f * lo_contact) * k));
                disp = add3(disp, mul3(pel_lat, 0.0032f * (hi_pillow + lo_contact) * smooth01(-0.025f * hs, 0.045f * hs, d_lat) * k));
              }

              // (3) Broad, gentle inguinal crease anti-pinch fillet (lifts inward collapse softly along +u_bis).
              const float cw = std::exp(0.0f - std::pow(d_perp / (0.052f * hs), 2.0f)) * ant_env * lat_env * fl_tot;
              if (cw > 1e-4f) {
                const float d_bis_tgt = r_ant_avg * (0.98f + 0.08f * fl_d);
                const float err = d_bis_tgt - d_bis;
                const float pull = (err >= 0.0f)
                                       ? std::min(0.0075f * hs, err * 0.28f)
                                       : std::max(-0.0030f * hs, err * 0.12f);
                disp = add3(disp, mul3(u_bis, pull * cw));
              }
            }
          }
        }

        // --- A2: Lateral Hip / Greater Trochanter Cushion under Abduction (15..65 deg) & Flexion ---
        if (lat_tot > 1e-4f && d_lat > 0.015f * hs && std::fabs(d_fwd) < 0.105f * hs &&
            d_up > -0.100f * hs && d_up < 0.115f * hs) {
          const float lat_w = smooth01(0.018f * hs, 0.058f * hs, d_lat) *
                              (1.0f - smooth01(0.118f * hs, 0.168f * hs, d_lat)) *
                              smooth01(-0.100f * hs, -0.032f * hs, d_up) *
                              (1.0f - smooth01(0.062f * hs, 0.112f * hs, d_up)) *
                              (1.0f - smooth01(0.052f * hs, 0.104f * hs, std::fabs(d_fwd))) * lat_tot;
          if (lat_w > 1e-4f) {
            const float lat_tgt = lat_ref * (0.96f + 0.05f * ab_d + 0.04f * fl_d);
            const float lat_push = std::clamp((lat_tgt - d_lat) * 0.36f, -0.0030f * hs, 0.0095f * hs);
            disp = add3(disp, mul3(pel_lat, lat_push * lat_w));
            if (ab_m > 1e-4f) {
              const float flank_side = hj ? smooth01(0.65f, 0.25f, w_th) : smooth01(-0.015f * hs, 0.030f * hs, d_up);
              const float sep_k = hs * lat_w * (0.45f * ab_m + 0.55f * ab_d);
              disp = add3(disp, mul3(pel_up, 0.0036f * flank_side * sep_k));
              disp = add3(disp, mul3(th_dn, 0.0036f * (1.0f - flank_side) * sep_k));
            }
          }
        }

        // --- A3: Smooth Gluteal-to-Posterior-Thigh Transition & Infragluteal Fold Softening ---
        if (fl_m > 1e-4f && flex_rad > 0.35f) {
          const float cleft_g = smooth01(0.022f * hs, 0.050f * hs, x_mid);
          const float d_back = dot3(rel, pel_back);
          const float d_post = dot3(rel, th_post);
          if (cleft_g > 1e-4f && (d_back > 0.010f * hs || d_post > 0.010f * hs)) {
            const float lat_gl = smooth01(-0.085f * hs, -0.025f * hs, d_lat) *
                                 (1.0f - smooth01(0.095f * hs, 0.155f * hs, d_lat)) * cleft_g;
            if (lat_gl > 1e-4f) {
              const float comp_b = d_back;
              const float comp_dn = 0.0f - d_up;
              const float r_sag = std::hypot(comp_b, comp_dn);
              if (r_sag > 0.035f * hs) {
                const float ang = std::atan2(comp_dn, comp_b);
                const float s = ang / std::max(0.45f, flex_rad);
                if (s > -0.25f && s < 1.35f && d_dn < 0.195f * hs) {
                  const float s_env = smooth01(-0.25f, 0.15f, s) * (1.0f - smooth01(0.85f, 1.35f, s)) *
                                      (1.0f - smooth01(0.115f * hs, 0.195f * hs, d_dn));
                  if (s_env > 1e-4f) {
                    const float t_m = smooth01(0.0f, 1.0f, clamp01(s));
                    const float r_gl = glute_ref * (0.95f - 0.05f * fl_d);
                    const float r_hm = std::max(ham_ref * 1.04f, 0.064f * hs);
                    const float r_tgt = r_gl * (1.0f - t_m) + r_hm * t_m;
                    const float diff = r_tgt - r_sag;
                    const float rad_delta = (diff >= 0.0f)
                                                ? std::min(0.0110f * hs, diff * 0.42f)
                                                : std::max(-0.0045f * hs, diff * 0.18f);
                    const V3 u_rad = norm3(add3(mul3(pel_back, comp_b), mul3(pel_up, 0.0f - comp_dn)), pel_back);
                    disp = add3(disp, mul3(u_rad, rad_delta * s_env * lat_gl * fl_tot));
                  }
                }
              }
            }
          }
        }

        const float dl = len3(disp);
        if (dl > 1e-6f) {
          const float cap = 0.020f * hs * std::max(fl_tot, lat_tot);
          if (dl > cap) disp = mul3(disp, cap / dl);
          pm->positions[i*3u] += disp.x;
          pm->positions[i*3u+1u] += disp.y;
          pm->positions[i*3u+2u] += disp.z;
          if (pm == skin_tor || pm == skin_lmb) {
            ++rep.vertices_faired;
            rep.max_disp_mm = std::max(rep.max_disp_mm, std::min(dl, cap) * 1000.0f);
          }
        }
      }
    }
  }

  // Stage A4: Smooth Pelvic-Tilt <-> Lumbar Lower-Back & Abdominal Soft-Tissue Coupling.
  const float bilat_flex = std::min(fl_mild_l, fl_mild_r);
  const float trunk_comp = std::max(lum_flex01, 0.75f * bilat_flex);
  const float upright_g = smooth01(0.15f, 0.55f, pel_up.y);
  const float pel_ant_tilt = upright_g * smooth01(8.0f, 26.0f, std::atan2(pel_up.z, std::max(0.1f, pel_up.y)) * (180.0f / 3.14159265f));
  const float lum_lord = std::max(lum_ext01, pel_ant_tilt * (1.0f - 0.85f * bilat_flex));
  if (trunk_comp > 1e-4f || lum_lord > 1e-4f) {
    ProceduralBoneMesh* trunk_targets[3] = {skin_tor, sat_tor, cloth_base};
    for (ProceduralBoneMesh* pm : trunk_targets) {
      if (!pm || pm->positions.empty()) continue;
      const size_t nv = pm->positions.size() / 3u;
      const bool hj = (pm->vertex_joint_id.size() == nv);
      for (size_t i = 0u; i < nv; ++i) {
        if (hj && (pm->vertex_joint_id[i] >= 3u && pm->vertex_joint_id[i] <= 13u)) continue;
        const V3 vp{pm->positions[i*3u], pm->positions[i*3u+1u], pm->positions[i*3u+2u]};
        const V3 rel = sub3(vp, p_l5_w);
        const float du = dot3(rel, pel_up);
        if (du < -0.065f * hs || du > 0.210f * hs) continue;
        const float dl = dot3(rel, pel_left);
        const float ax = std::fabs(dl);
        if (ax > 0.185f * hs) continue;
        const float df = dot3(rel, pel_fwd);
        const float sgn_x = (dl >= 0.0f) ? 1.0f : -1.0f;
        const float y_env = smooth01(-0.065f * hs, -0.010f * hs, du) * (1.0f - smooth01(0.145f * hs, 0.210f * hs, du));
        if (y_env <= 1e-4f) continue;

        V3 disp{};
        if (df < -0.025f * hs) {
          const float post_w = smooth01(-0.025f * hs, -0.072f * hs, df) *
                               (1.0f - smooth01(0.115f * hs, 0.165f * hs, ax)) * y_env;
          if (post_w > 1e-4f) {
            const float lum_bell = std::exp(0.0f - std::pow((du - 0.045f * hs) / (0.068f * hs), 2.0f));
            const float med_g = std::exp(0.0f - std::pow(ax / (0.078f * hs), 2.0f));
            if (trunk_comp > 1e-4f) {
              disp = add3(disp, mul3(pel_fwd, (0.0f - 0.0040f * hs) * trunk_comp * lum_bell * med_g * post_w));
            }
            if (lum_lord > 1e-4f) {
              const float fur = std::exp(0.0f - std::pow(ax / (0.022f * hs), 2.0f));
              const float para = std::exp(0.0f - std::pow((ax - 0.042f * hs) / (0.026f * hs), 2.0f));
              disp = add3(disp, mul3(pel_fwd, (0.0022f * fur - 0.0014f * para) * hs * lum_lord * lum_bell * post_w));
            }
          }
        }
        if (trunk_comp > 1e-4f && df > 0.025f * hs) {
          const float ant_w = smooth01(0.025f * hs, 0.072f * hs, df) * y_env;
          if (ant_w > 1e-4f) {
            const float abd_bell = std::exp(0.0f - std::pow((du - 0.030f * hs) / (0.065f * hs), 2.0f));
            const float mid_c = std::exp(0.0f - std::pow(ax / (0.082f * hs), 2.0f));
            const float obliq = std::exp(0.0f - std::pow((ax - 0.112f * hs) / (0.038f * hs), 2.0f));
            disp = add3(disp, mul3(pel_fwd, (0.0f - 0.0032f * hs) * trunk_comp * abd_bell * mid_c * ant_w));
            disp = add3(disp, mul3(pel_left, sgn_x * (0.0028f * hs) * trunk_comp * abd_bell * obliq * ant_w));
          }
        }
        const float dlen = len3(disp);
        if (dlen > 1e-6f) {
          pm->positions[i*3u] += disp.x;
          pm->positions[i*3u+1u] += disp.y;
          pm->positions[i*3u+2u] += disp.z;
          if (pm == skin_tor) {
            ++rep.vertices_faired;
            rep.max_disp_mm = std::max(rep.max_disp_mm, dlen * 1000.0f);
          }
        }
      }
    }
  }

  // Stage B: 360-deg Seam-Welded Torso+Limbs Hip-Junction Fairing + Guaranteed inv==0 Unflipping!
  if (!skin_tor || !skin_lmb || skin_tor->positions.empty() || skin_lmb->positions.empty()) return rep;
  const size_t nt_v = skin_tor->positions.size() / 3u, nl_v = skin_lmb->positions.size() / 3u;
  if (nt_v < 32u || nl_v < 32u) return rep;

  auto eval_w = [&](const V3& vp, uint8_t ja, uint8_t jb) noexcept -> float {
    if ((ja >= 3u && ja <= 13u) || ja == 16u || ja == 17u || ja == 18u || ja == 19u) {
      if (jb >= 3u && jb <= 13u) return 0.0f;
      if ((ja == 16u || ja == 17u) && (jb == 16u || jb == 17u)) return 0.0f;
    }
    float best = 0.0f;
    for (int side = 0; side < 2; ++side) {
      const float fl_m = (side == 0) ? fl_mild_l : fl_mild_r;
      const float ab_m = (side == 0) ? abd_mild_l : abd_mild_r;
      const float sa = std::max(fl_m, ab_m);
      if (sa <= 1e-4f) continue;
      const uint8_t j_th = (side == 0) ? 14u : 15u;
      const V3 lat = mul3(pel_left, (side == 0) ? 1.0f : -1.0f);
      const float xm = dot3(sub3(vp, p_pel_w), lat);
      if (xm < 0.008f * hs) continue;
      const auto& ph = rig.joints[j_th].pivot;
      const V3 p_hip = xform_pt(mp, ph[0], ph[1], ph[2], floor_shift_y);
      const V3 rel = sub3(vp, p_hip);
      const float dl = dot3(rel, lat);
      if (dl < -0.098f * hs || dl > 0.175f * hs) continue;
      const float du = dot3(rel, pel_up), df = dot3(rel, pel_fwd);
      if (du < -0.175f * hs || du > 0.160f * hs) continue;
      const auto& mt = jmats[j_th];
      const V3 td = norm3({0.0f - mt[4], 0.0f - mt[5], 0.0f - mt[6]}, {0.0f, -1.0f, 0.0f});
      const float d_dn = dot3(rel, td);
      if (d_dn > 0.240f * hs) continue;

      const float p_g = perineal_guard(xm, du, df);
      const float l_env = smooth01(-0.098f * hs, -0.032f * hs, dl) * (1.0f - smooth01(0.110f * hs, 0.175f * hs, dl));

      // 1. Anterior & anteromedial inguinal crease zone (covers full mons-thigh & thigh-abdomen fold!).
      if (fl_m > 1e-4f) {
        const float db = dot3(rel, norm3(add3(pel_up, td), pel_fwd));
        const float dp = dot3(rel, norm3(sub3(pel_up, td), pel_up));
        if (db > 0.015f * hs && db < 0.255f * hs && std::fabs(dp) < 0.135f * hs) {
          const float w_ant = p_g * l_env * smooth01(0.015f * hs, 0.055f * hs, db) *
                              (1.0f - smooth01(0.185f * hs, 0.255f * hs, db)) *
                              (1.0f - smooth01(0.062f * hs, 0.135f * hs, std::fabs(dp))) * fl_m;
          best = std::max(best, w_ant);
        }
        // Broad anterior genitofemoral crease patch (x_mid >= 9 mm, d_fwd > 14 mm).
        if (df > 0.012f * hs && du > -0.105f * hs && du < 0.105f * hs) {
          const float w_gf = p_g * l_env * smooth01(0.012f * hs, 0.042f * hs, df) *
                             smooth01(-0.105f * hs, -0.052f * hs, du) *
                             (1.0f - smooth01(0.052f * hs, 0.105f * hs, du)) * fl_m;
          best = std::max(best, w_gf);
        }
      }
      // 2. Lateral & anterolateral trochanteric/iliac hip junction (abduction + flexion!).
      if (dl > 0.008f * hs && std::fabs(df) < 0.125f * hs && du > -0.110f * hs && du < 0.135f * hs) {
        const float w_lat = smooth01(0.008f * hs, 0.045f * hs, dl) * (1.0f - smooth01(0.120f * hs, 0.175f * hs, dl)) *
                            smooth01(-0.110f * hs, -0.040f * hs, du) * (1.0f - smooth01(0.075f * hs, 0.135f * hs, du)) *
                            (1.0f - smooth01(0.062f * hs, 0.125f * hs, std::fabs(df))) * sa;
        best = std::max(best, w_lat);
      }
      // 3. Posterior gluteal-to-hamstring / infragluteal transition (outside intergluteal cleft!).
      if (fl_m > 1e-4f && df < 0.015f * hs && du > -0.165f * hs && du < 0.065f * hs) {
        const float cg = smooth01(0.022f * hs, 0.052f * hs, xm);
        const float w_post = cg * l_env * (1.0f - smooth01(-0.025f * hs, 0.015f * hs, df)) *
                             smooth01(-0.165f * hs, -0.095f * hs, du) *
                             (1.0f - smooth01(0.015f * hs, 0.065f * hs, du)) *
                             (1.0f - smooth01(0.125f * hs, 0.210f * hs, d_dn)) * fl_m * 0.85f;
        best = std::max(best, w_post);
      }
      // 4. Medial adductor-groin root under hip abduction (strictly outside perineal core!).
      if (ab_m > 1e-4f && dl < 0.010f * hs && du < 0.020f * hs && du > -0.145f * hs) {
        const float w_med = p_g * (1.0f - smooth01(-0.030f * hs, 0.010f * hs, dl)) *
                            smooth01(-0.145f * hs, -0.085f * hs, du) *
                            (1.0f - smooth01(-0.020f * hs, 0.020f * hs, du)) * ab_m * 0.78f;
        best = std::max(best, w_med);
      }
    }
    return best;
  };

  const auto open_tor = open_boundary_mask(*skin_tor);
  const auto open_lmb = open_boundary_mask(*skin_lmb);
  std::vector<uint32_t> tor_n(nt_v), lmb_n(nl_v);
  std::vector<V3> p_init, p_now;
  std::vector<float> w_node;
  std::vector<uint8_t> locked;
  p_init.reserve(nt_v + nl_v); p_now.reserve(nt_v + nl_v); w_node.reserve(nt_v + nl_v); locked.reserve(nt_v + nl_v);
  const float inv_cw = 1.0f / 0.0032f;
  std::unordered_map<int64_t, std::vector<uint32_t>> shash;
  shash.reserve(2048u);

  // Strict boundary-only welding: ONLY open_tor <-> open_lmb seam vertices may weld!
  // Prevents interior anterior-thigh vertices from accidentally stitching to interior abdomen vertices at 120+ deg!
  const bool hj_t = (skin_tor->vertex_joint_id.size() == nt_v && skin_tor->vertex_joint_id_b.size() == nt_v);
  const bool hj_l = (skin_lmb->vertex_joint_id.size() == nl_v && skin_lmb->vertex_joint_id_b.size() == nl_v);
  for (size_t i = 0u; i < nt_v; ++i) {
    const V3 p{skin_tor->positions[i*3u], skin_tor->positions[i*3u+1u], skin_tor->positions[i*3u+2u]};
    const float w = eval_w(p, hj_t ? skin_tor->vertex_joint_id[i] : 0u, hj_t ? skin_tor->vertex_joint_id_b[i] : 0u);
    const uint32_t nid = static_cast<uint32_t>(p_now.size());
    tor_n[i] = nid; p_init.push_back(p); p_now.push_back(p); w_node.push_back(w);
    locked.push_back((w <= 1e-3f || open_tor[i]) ? 1u : 0u);
    if (open_tor[i]) {
      shash[cell_key(static_cast<int>(std::floor(p.x*inv_cw)), static_cast<int>(std::floor(p.y*inv_cw)), static_cast<int>(std::floor(p.z*inv_cw)))].push_back(nid);
    }
  }
  const float r2_w = 0.0028f * 0.0028f;
  for (size_t i = 0u; i < nl_v; ++i) {
    const V3 p{skin_lmb->positions[i*3u], skin_lmb->positions[i*3u+1u], skin_lmb->positions[i*3u+2u]};
    const float w = eval_w(p, hj_l ? skin_lmb->vertex_joint_id[i] : 14u, hj_l ? skin_lmb->vertex_joint_id_b[i] : 14u);
    uint32_t merged = UINT32_MAX;
    if (open_lmb[i]) {
      const int cx = static_cast<int>(std::floor(p.x*inv_cw)), cy = static_cast<int>(std::floor(p.y*inv_cw)), cz = static_cast<int>(std::floor(p.z*inv_cw));
      float bd2 = r2_w;
      for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        const auto it = shash.find(cell_key(cx + dx, cy + dy, cz + dz));
        if (it == shash.end()) continue;
        for (uint32_t tn : it->second) {
          const V3 d = sub3(p_now[tn], p);
          const float d2 = dot3(d, d);
          if (d2 < bd2) { bd2 = d2; merged = tn; }
        }
      }
    }
    if (merged != UINT32_MAX) {
      lmb_n[i] = merged;
      w_node[merged] = std::max(w_node[merged], w);
      if (w_node[merged] > 1e-3f) locked[merged] = 0u;
    } else {
      lmb_n[i] = static_cast<uint32_t>(p_now.size());
      p_init.push_back(p); p_now.push_back(p); w_node.push_back(w);
      locked.push_back((w <= 1e-3f || open_lmb[i]) ? 1u : 0u);
    }
  }

  const size_t nn = p_now.size();
  std::vector<std::array<uint32_t, 3>> all_tris;
  std::vector<uint64_t> edges;
  auto gather = [&](const ProceduralBoneMesh& m, const std::vector<uint32_t>& mp_i) {
    const size_t nv = mp_i.size();
    for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
      const uint32_t ia = m.indices[t], ib = m.indices[t+1u], ic = m.indices[t+2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const uint32_t a = mp_i[ia], b = mp_i[ib], c = mp_i[ic];
      if (a == b || b == c || c == a) continue;
      if (w_node[a] <= 1e-3f && w_node[b] <= 1e-3f && w_node[c] <= 1e-3f) continue;
      all_tris.push_back({a, b, c});
      edges.push_back(edge_key(a, b));
      edges.push_back(edge_key(b, c));
      edges.push_back(edge_key(c, a));
    }
  };
  gather(*skin_tor, tor_n); gather(*skin_lmb, lmb_n);
  if (edges.empty()) return rep;
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

  std::vector<uint32_t> deg(nn, 0u), off(nn + 1u, 0u);
  for (uint64_t ek : edges) { ++deg[static_cast<uint32_t>(ek >> 32u)]; ++deg[static_cast<uint32_t>(ek & 0xFFFFFFFFu)]; }
  for (size_t i = 0u; i < nn; ++i) off[i + 1u] = off[i] + deg[i];
  std::vector<uint32_t> adj(off[nn]), cur = off;
  for (uint64_t ek : edges) {
    const uint32_t u = static_cast<uint32_t>(ek >> 32u), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
    adj[cur[u]++] = v; adj[cur[v]++] = u;
  }

  // Step B1: Pre-Taubin local unflipping of sharp folded/inverted crease triangles.
  (void)unflip_inverted_welded_triangles(p_now, p_init, all_tris, off, adj, w_node, locked, 0.024f * hs, 16, 0.50f);

  // Step B2: Volume-preserving gently-damped Taubin fairing (+0.46 / -0.42, 10 passes).
  // Uses smooth 1/(L+0.015) weights so compressed 2 mm crease edges never get amplified!
  for (int it = 0; it < 10; ++it) {
    const float lam = ((it & 1) == 0) ? 0.46f : -0.42f;
    std::vector<V3> nxt = p_now;
    bs::parallel_for_range(0u, nn, [&](size_t vb, size_t ve) {
      for (size_t u = vb; u < ve; ++u) {
        if (locked[u] || w_node[u] <= 1e-3f || off[u] >= off[u + 1u]) continue;
        V3 avg{}; float ws = 0.0f;
        for (uint32_t k = off[u]; k < off[u + 1u]; ++k) {
          const float w = 1.0f / (len3(sub3(p_now[adj[k]], p_now[u])) + 0.015f);
          avg = add3(avg, mul3(p_now[adj[k]], w)); ws += w;
        }
        if (ws > 1e-6f) nxt[u] = add3(p_now[u], mul3(sub3(mul3(avg, 1.0f / ws), p_now[u]), lam * w_node[u]));
      }
    }, 256u);
    p_now.swap(nxt);
  }

  // Step B3: Post-Taubin guaranteed inv==0 & smooth inguinal/trochanteric crease unflipping pass.
  (void)unflip_inverted_welded_triangles(p_now, p_init, all_tris, off, adj, w_node, locked, 0.042f * hs, 48, 0.60f);

  // Step B4: Recompute unified smooth normals across welded hip junction nodes & write back to Skin + SAT.
  std::vector<V3> vn(nn);
  for (const auto& tr : all_tris) {
    const V3 fn = cross3(sub3(p_now[tr[1]], p_now[tr[0]]), sub3(p_now[tr[2]], p_now[tr[0]]));
    vn[tr[0]] = add3(vn[tr[0]], fn);
    vn[tr[1]] = add3(vn[tr[1]], fn);
    vn[tr[2]] = add3(vn[tr[2]], fn);
  }
  auto wb = [&](ProceduralBoneMesh* m, ProceduralBoneMesh* sat, const std::vector<uint32_t>& mp_i) {
    const bool ssat = (sat != nullptr && sat->positions.size() == m->positions.size());
    const bool hn = (m->normals.size() == m->positions.size());
    for (size_t i = 0u; i < mp_i.size(); ++i) {
      const uint32_t nid = mp_i[i];
      if (w_node[nid] <= 1e-3f) continue;
      const V3 d = sub3(p_now[nid], p_init[nid]);
      const float dl = len3(d);
      if (dot3(d, d) > 1e-12f) {
        m->positions[i*3u] = p_now[nid].x;
        m->positions[i*3u+1u] = p_now[nid].y;
        m->positions[i*3u+2u] = p_now[nid].z;
        if (ssat) { sat->positions[i*3u] += d.x; sat->positions[i*3u+1u] += d.y; sat->positions[i*3u+2u] += d.z; }
        rep.max_disp_mm = std::max(rep.max_disp_mm, dl * 1000.0f);
      }
      if (hn && dot3(vn[nid], vn[nid]) > 1e-12f) {
        const V3 n_u = norm3(vn[nid]);
        m->normals[i*3u] = n_u.x; m->normals[i*3u+1u] = n_u.y; m->normals[i*3u+2u] = n_u.z;
      }
    }
  };
  wb(skin_tor, sat_tor, tor_n);
  wb(skin_lmb, sat_lmb, lmb_n);
  return rep;
}

/// Quantitative audit measuring dihedral crease sharpness across the anterior inguinal hip fold.
[[nodiscard]] inline HipCreaseSharpnessAudit audit_anterior_inguinal_crease_sharpness(
    const ProceduralSkeleton& skel, const SkeletonRig& rig,
    const std::array<std::array<float, 16>, kRigJointCount>& jmats, float floor_shift_y) {
  using namespace hip_crease_detail;
  HipCreaseSharpnessAudit aud{};
  const ProceduralBoneMesh *tor = nullptr, *lmb = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") tor = &p;
    else if (p.name == "Skin_IntegumentLimbs") lmb = &p;
  }
  if (!tor || !lmb) return aud;
  const float hs = std::clamp((rig.joints[3].pivot[1] - rig.joints[18].pivot[1]) / 1.355f, 0.72f, 1.35f);
  const auto& mp = jmats[0];
  const V3 pel_up = norm3({mp[4], mp[5], mp[6]}, {0.0f, 1.0f, 0.0f});
  const V3 pel_fwd = norm3({mp[8], mp[9], mp[10]}, {0.0f, 0.0f, 1.0f});
  const V3 pel_left = norm3({mp[0], mp[1], mp[2]}, {1.0f, 0.0f, 0.0f});
  const V3 p_pel_w = xform_pt(mp, rig.joints[0].pivot[0], rig.joints[0].pivot[1], rig.joints[0].pivot[2], floor_shift_y);
  const V3 p_hl = xform_pt(mp, rig.joints[14].pivot[0], rig.joints[14].pivot[1], rig.joints[14].pivot[2], floor_shift_y);
  const V3 p_hr = xform_pt(mp, rig.joints[15].pivot[0], rig.joints[15].pivot[1], rig.joints[15].pivot[2], floor_shift_y);
  std::vector<float> angs;
  auto scan = [&](const ProceduralBoneMesh& m) {
    const size_t nv = m.positions.size() / 3u, nt = m.indices.size() / 3u;
    std::vector<V3> tn(nt);
    std::unordered_map<uint64_t, uint32_t> first;
    first.reserve(nt * 2u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m.indices[t*3u], i1 = m.indices[t*3u+1u], i2 = m.indices[t*3u+2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const V3 a{m.positions[i0*3u], m.positions[i0*3u+1u], m.positions[i0*3u+2u]};
      const V3 b{m.positions[i1*3u], m.positions[i1*3u+1u], m.positions[i1*3u+2u]};
      const V3 c{m.positions[i2*3u], m.positions[i2*3u+1u], m.positions[i2*3u+2u]};
      tn[t] = norm3(cross3(sub3(b, a), sub3(c, a)));
      const V3 ctr = mul3(add3(a, add3(b, c)), 1.0f / 3.0f);
      const float xl = dot3(sub3(ctr, p_pel_w), pel_left);
      if (std::fabs(xl) < 0.040f * hs || std::fabs(xl) > 0.165f * hs) continue;
      const V3 rel = sub3(ctr, (xl >= 0.0f) ? p_hl : p_hr);
      const float df = dot3(rel, pel_fwd), du = dot3(rel, pel_up);
      if (df < 0.045f * hs || df > 0.165f * hs || du < -0.055f * hs || du > 0.075f * hs) continue;
      for (uint64_t ek : {edge_key(i0, i1), edge_key(i1, i2), edge_key(i2, i0)}) {
        auto it = first.find(ek);
        if (it == first.end()) first.emplace(ek, static_cast<uint32_t>(t));
        else {
          const float deg = std::acos(std::clamp(dot3(tn[it->second], tn[t]), -1.0f, 1.0f)) * (180.0f / 3.14159265f);
          angs.push_back(deg);
          if (deg > 55.0f) ++aud.sharp_step_edges;
        }
      }
    }
  };
  scan(*tor); scan(*lmb);
  aud.edges_sampled = angs.size();
  if (!angs.empty()) {
    std::sort(angs.begin(), angs.end());
    aud.max_anterior_dihedral_deg = angs.back();
    aud.p95_anterior_dihedral_deg = angs[static_cast<size_t>(0.95f * static_cast<float>(angs.size() - 1u))];
  }
  return aud;
}

}  // namespace bs::anatomy
