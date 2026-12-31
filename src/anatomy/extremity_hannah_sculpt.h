// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Hand, Finger, Nail, Bare Foot, Toe & Toenail Sculpting for Hannah Weber Moeller
 * (`bs_anatomy`, C++20/26). Calibrated jointly against `BODY_3D` (filtering scan-fused digit
 * webbing) and 2K swimsuit refs. Strictly 0.0000 mm cuff-locked, topology & nail-count invariant,
 * and gated strictly to `HannahMoeller` with `preserve_morph_topology == false`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/extremity_atlas.h"

namespace bs::anatomy::extremity_detail {

inline constexpr float kHPi = 3.14159265358979323846f;
inline constexpr float kHDeg2Rad = kHPi / 180.0f;
inline float h_clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float h_sqr(float v) noexcept { return v * v; }
inline float h_smooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : h_clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
template <typename V> inline V h_add(const V& a, const V& b) noexcept { return V{a.x + b.x, a.y + b.y, a.z + b.z}; }
template <typename V> inline V h_sub(const V& a, const V& b) noexcept { return V{a.x - b.x, a.y - b.y, a.z - b.z}; }
template <typename V> inline V h_mul(const V& a, float s) noexcept { return V{a.x * s, a.y * s, a.z * s}; }
template <typename V> inline float h_dot(const V& a, const V& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <typename V> inline V h_cross(const V& a, const V& b) noexcept { return V{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
template <typename V> inline float h_len(const V& a) noexcept { return std::sqrt(std::max(0.0f, h_dot(a, a))); }
template <typename V> inline V h_norm(const V& a) noexcept { const float l = h_len(a); return (l > 1e-7f) ? h_mul(a, 1.0f / l) : V{0.0f, 1.0f, 0.0f}; }
template <typename V> inline V h_rot(const V& p, const V& piv, const V& ax, float rad) noexcept {
  const V d = h_sub(p, piv);
  const float c = std::cos(rad), s = std::sin(rad);
  return h_add(h_add(h_add(piv, h_mul(d, c)), h_mul(h_cross(ax, d), s)), h_mul(ax, h_dot(ax, d) * (1.0f - c)));
}
template <typename V> inline bool h_finite(const V& p) noexcept { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }

template <typename V>
inline std::vector<V> h_compute_normals(const std::vector<V>& pts, const std::vector<uint32_t>& idx) {
  const size_t nv = pts.size();
  std::vector<V> nrm(nv, V{0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < idx.size(); t += 3u) {
    const uint32_t a = idx[t], b = idx[t + 1u], c = idx[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V fn = h_cross(h_sub(pts[b], pts[a]), h_sub(pts[c], pts[a]));
    nrm[a] = h_add(nrm[a], fn); nrm[b] = h_add(nrm[b], fn); nrm[c] = h_add(nrm[c], fn);
  }
  for (size_t i = 0u; i < nv; ++i) nrm[i] = h_norm(nrm[i]);
  return nrm;
}

template <typename V>
inline size_t h_phal_centroid(const ExtremityAtlas& atlas, const std::vector<V>& pts, uint8_t pid,
                              uint8_t dig, uint8_t ph, V& out_ctr, float* out_ymax = nullptr) {
  V sum{0.0f, 0.0f, 0.0f}; size_t cnt = 0u; float ym = -1e9f;
  for (size_t i = 0u; i < pts.size(); ++i) {
    if (atlas.part_id[i] == pid && atlas.digit_id[i] == dig && atlas.phal_id[i] == ph) {
      sum = h_add(sum, pts[i]); ym = std::max(ym, pts[i].y); ++cnt;
    }
  }
  if (cnt > 0u) out_ctr = h_mul(sum, 1.0f / static_cast<float>(cnt));
  if (out_ymax) *out_ymax = ym;
  return cnt;
}

template <typename V, typename WeightFn>
inline void h_taubin_fair_part(const ExtremityAtlas& atlas, std::vector<V>& pts, uint8_t pid, int cycles,
                               float lam_pos, float lam_neg, float floor_y, WeightFn&& weight_fn) {
  const size_t nv = pts.size();
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < atlas.indices.size(); t += 3u) {
    const uint32_t a = atlas.indices[t], b = atlas.indices[t + 1u], c = atlas.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv || atlas.part_id[a] != pid) continue;
    adj[a].push_back(b); adj[a].push_back(c); adj[b].push_back(a); adj[b].push_back(c); adj[c].push_back(a); adj[c].push_back(b);
  }
  for (int cyc = 0; cyc < cycles; ++cyc) {
    for (float lam : {lam_pos, lam_neg}) {
      std::vector<V> nxt = pts;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || adj[i].empty()) continue;
        const float w = weight_fn(i);
        if (w <= 1e-5f) continue;
        V avg{0.0f, 0.0f, 0.0f};
        for (uint32_t nb : adj[i]) avg = h_add(avg, pts[nb]);
        V q = h_add(pts[i], h_mul(h_sub(h_mul(avg, 1.0f / static_cast<float>(adj[i].size())), pts[i]), lam * w));
        if (floor_y > 0.0f && q.y < floor_y) q.y = floor_y;
        if (h_finite(q)) nxt[i] = q;
      }
      pts.swap(nxt);
    }
  }
}

/// Seats a single nail plate flush into its curved dorsal cuticle & lateral folds with smooth C-curve.
template <typename V>
inline void seat_hannah_nail_plate(
    const ExtremityAtlas& atlas, std::vector<V>& pts, const std::vector<V>& nrm,
    const std::vector<uint8_t>& is_nail_rim, uint8_t pid, uint8_t dig,
    float h_scale, float youth_w, uint8_t k_nail_mat) {
  const size_t nv = pts.size();
  V nc{0.0f, 0.0f, 0.0f}, nn_s{0.0f, 0.0f, 0.0f}, bs{0.0f, 0.0f, 0.0f};
  size_t nc_n = 0u, bs_n = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid || atlas.digit_id[i] != dig || !h_finite(pts[i])) continue;
    if (atlas.vertex_mat[i] == k_nail_mat) { nc = h_add(nc, pts[i]); nn_s = h_add(nn_s, nrm[i]); ++nc_n; }
    if (atlas.phal_id[i] == 1u) { bs = h_add(bs, pts[i]); ++bs_n; }
  }
  if (nc_n < 4u) return;
  const bool is_hand = (pid <= 1u);
  const V ctr = h_mul(nc, 1.0f / static_cast<float>(nc_n)), nn = h_norm(nn_s);
  const V rv = (bs_n > 0u) ? h_sub(ctr, h_mul(bs, 1.0f / static_cast<float>(bs_n)))
                           : (is_hand ? V{0.0f, -1.0f, 0.0f} : V{0.0f, 0.0f, 1.0f});
  const V tv = h_norm(h_sub(rv, h_mul(nn, h_dot(rv, nn))));
  const V tu = h_norm(h_cross(nn, tv));
  float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid || atlas.digit_id[i] != dig || atlas.vertex_mat[i] != k_nail_mat) continue;
    const V rel = h_sub(pts[i], ctr);
    const float uu = h_dot(rel, tu), vv = h_dot(rel, tv);
    u0 = std::min(u0, uu); u1 = std::max(u1, uu); v0 = std::min(v0, vv); v1 = std::max(v1, vv);
  }
  const float du = u1 - u0, dv = v1 - v0;
  if (du <= 1e-4f || dv <= 1e-4f) return;

  const float u_cmp = is_hand ? ((dig == 1u) ? 0.15f : 0.16f) : ((dig == 1u) ? 0.13f : 0.17f);
  const float vp_cmp = is_hand ? 0.14f : ((dig == 1u) ? 0.28f : 0.16f);
  const float vd_cmp = is_hand ? 0.07f : ((dig == 1u) ? 0.18f : 0.15f);

  // Preserve natural cylindrical phalanx curvature while seating cuticle & lateral borders flush.
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid || atlas.digit_id[i] != dig) continue;
    const V rel = h_sub(pts[i], ctr);
    const float uu = h_dot(rel, tu), vv = h_dot(rel, tv);
    const float un = h_clamp01((uu - u0) / du), vn = h_clamp01((vv - v0) / dv);
    if (atlas.vertex_mat[i] == k_nail_mat) {
      const float tip_oval = is_hand ? (0.10f * h_smooth01(0.55f, 1.0f, vn) * youth_w)
                                     : (0.06f * h_smooth01(0.65f, 1.0f, vn));
      const float u_shift = -uu * (u_cmp + tip_oval);
      const float v_shift = (vv < 0.0f) ? (-vv * vp_cmp) : (-vv * vd_cmp);
      const float tip_unroll = is_hand ? (0.00024f * h_smooth01(0.78f, 1.0f, vn) * h_scale)
                                       : ((dig >= 2u) ? (0.00068f * h_smooth01(0.48f, 1.0f, vn) * h_scale) : 0.0f);
      const float u_arch = std::max(0.0f, std::sin(un * kHPi));
      const float v_body = h_smooth01(0.0f, 0.24f, vn);
      const float groove = -0.00028f * (1.0f - u_arch * v_body);
      const float crown = 0.00030f * std::pow(u_arch, 1.30f) * v_body * (1.0f - 0.26f * h_smooth01(0.84f, 1.0f, vn));
      const float n_shift = (groove + crown) * h_scale + tip_unroll;
      const V q = h_add(pts[i], h_add(h_mul(tu, u_shift), h_add(h_mul(tv, v_shift), h_mul(nn, n_shift))));
      if (h_finite(q)) pts[i] = q;
    } else if (is_nail_rim[i]) {
      const float rim_w = 1.0f - h_smooth01(0.74f, 0.96f, vn);
      const float fold_u = -uu * (u_cmp * 0.42f) * rim_w;
      const float fold_n = 0.00030f * rim_w * h_scale;
      const float dist_harm = (!is_hand && vn > 0.72f) ? (-vv * (vd_cmp * 0.35f) * h_smooth01(0.72f, 0.98f, vn)) : 0.0f;
      const V q = h_add(pts[i], h_add(h_mul(tu, fold_u), h_add(h_mul(tv, dist_harm), h_mul(nn, fold_n))));
      if (h_finite(q)) pts[i] = q;
    }
  }
}

/// Stage H1: Pre-curl slender feminine finger taper, smooth organic MCP/PIP/DIP articulation,
/// soft volar fingertip pads & clean dorsal metacarpal softening for Hannah (0.000 mm on cuff!).
template <typename V>
inline void sculpt_hannah_hand_phalanges_pre_curl(
    const ExtremityAtlas& atlas, std::vector<V>& pts, const std::vector<uint8_t>& is_cuff_v,
    const std::vector<float>& cuff_dist, float h_scale, float age_f, uint8_t k_nail_mat) {
  const size_t nv = pts.size();
  const float youth_w = 1.0f - h_smooth01(45.0f, 75.0f, age_f);
  const float ger_e = h_smooth01(64.0f, 92.0f, age_f);
  const auto n_sc = h_compute_normals(pts, atlas.indices);

  for (uint8_t pid = 0u; pid <= 1u; ++pid) {
    const float sx = (pid == 0u) ? 1.0f : -1.0f;
    float y_lo = 1e9f, y_hi = -1e9f, z_lo = 1e9f, z_hi = -1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] == pid && atlas.digit_id[i] == 0u) {
        y_lo = std::min(y_lo, pts[i].y); y_hi = std::max(y_hi, pts[i].y);
        z_lo = std::min(z_lo, pts[i].z); z_hi = std::max(z_hi, pts[i].z);
      }
    }
    const float sy = std::max(0.03f, y_hi - y_lo), sz = std::max(0.03f, z_hi - z_lo);
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || atlas.digit_id[i] != 0u || is_cuff_v[i]) continue;
      const float w_cuff = h_smooth01(0.018f * h_scale, 0.044f * h_scale, cuff_dist[i]);
      if (w_cuff < 1e-4f || youth_w <= 0.01f) continue;
      const float uy = h_clamp01((y_hi - pts[i].y) / sy), uz = h_clamp01((pts[i].z - z_lo) / sz);
      const float dors_w = h_smooth01(0.20f, 0.78f, n_sc[i].x * sx);
      const float uln_mcp = std::exp(-h_sqr((uy - 0.89f) / 0.11f)) * (1.0f - h_smooth01(0.18f, 0.56f, uz)) * dors_w;
      if (uln_mcp > 0.01f) {
        const V q = h_add(pts[i], h_mul(n_sc[i], -0.00085f * uln_mcp * youth_w * w_cuff * h_scale));
        if (h_finite(q)) pts[i] = q;
      }
    }

    constexpr float kBaseSlim[5] = {0.090f, 0.105f, 0.105f, 0.115f, 0.118f};
    constexpr float kTipSlim[5]  = {0.115f, 0.145f, 0.145f, 0.148f, 0.150f};
    constexpr float kLenTrim[5]  = {0.030f, 0.036f, 0.040f, 0.036f, 0.014f};
    for (uint8_t d = 1u; d <= 5u; ++d) {
      float y_hi_d = -1e9f, y_lo_d = 1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] >= 1u) {
          y_hi_d = std::max(y_hi_d, pts[i].y); y_lo_d = std::min(y_lo_d, pts[i].y);
        }
      }
      const float d_len = y_hi_d - y_lo_d;
      if (d_len < 0.015f * h_scale) continue;

      constexpr int kFBins = 14;
      std::array<float, kFBins> bx{}, bz{}; std::array<int, kFBins> bc{};
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
        const size_t b = static_cast<size_t>(std::clamp(static_cast<int>(h_clamp01((y_hi_d - pts[i].y) / d_len) * static_cast<float>(kFBins - 1)), 0, kFBins - 1));
        bx[b] += pts[i].x; bz[b] += pts[i].z; ++bc[b];
      }
      for (size_t b = 0u; b < static_cast<size_t>(kFBins); ++b) {
        if (bc[b] > 0) { bx[b] /= static_cast<float>(bc[b]); bz[b] /= static_cast<float>(bc[b]); }
      }
      for (int b = 0; b < kFBins; ++b) {
        if (bc[static_cast<size_t>(b)] > 0) continue;
        for (int off = 1; off < kFBins; ++off) {
          const int nb = (b - off >= 0 && bc[static_cast<size_t>(b - off)] > 0) ? (b - off)
                       : ((b + off < kFBins && bc[static_cast<size_t>(b + off)] > 0) ? (b + off) : -1);
          if (nb >= 0) { bx[static_cast<size_t>(b)] = bx[static_cast<size_t>(nb)]; bz[static_cast<size_t>(b)] = bz[static_cast<size_t>(nb)]; bc[static_cast<size_t>(b)] = 1; break; }
        }
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
        const float u = h_clamp01((y_hi_d - pts[i].y) / d_len), fb = u * static_cast<float>(kFBins - 1);
        const size_t b0 = static_cast<size_t>(std::clamp(static_cast<int>(std::floor(fb)), 0, kFBins - 2)), b1 = b0 + 1u;
        const float tf = h_clamp01(fb - static_cast<float>(b0));
        if (bc[b0] == 0 || bc[b1] == 0) continue;
        const float cx = bx[b0] * (1.0f - tf) + bx[b1] * tf, cz = bz[b0] * (1.0f - tf) + bz[b1] * tf;
        const float pip_b = (d >= 2u) ? std::exp(-h_sqr((u - 0.44f) / 0.090f)) : std::exp(-h_sqr((u - 0.56f) / 0.115f));
        const float dip_b = (d >= 2u) ? std::exp(-h_sqr((u - 0.74f) / 0.080f)) : 0.0f;
        const float joint_m = (0.018f * pip_b + 0.014f * dip_b) * h_smooth01(0.10f, 0.28f, u);
        const float taper_u = h_smooth01(0.08f, 0.96f, u);
        pts[i].x = cx + (pts[i].x - cx) * (1.0f - (kBaseSlim[d - 1u] + kTipSlim[d - 1u] * 0.85f * taper_u) * youth_w + joint_m);
        pts[i].z = cz + (pts[i].z - cz) * (1.0f - (kBaseSlim[d - 1u] + kTipSlim[d - 1u] * 1.10f * taper_u) * youth_w + joint_m * 0.85f);
        pts[i].y += d_len * (kLenTrim[d - 1u] * h_smooth01(0.06f, 0.94f, u));
        const float palm_w = h_smooth01(0.16f, 0.74f, -n_sc[i].x * sx), dors_w = h_smooth01(0.20f, 0.78f, n_sc[i].x * sx);
        if (atlas.phal_id[i] == 3u && atlas.vertex_mat[i] != k_nail_mat) {
          pts[i].x -= sx * (0.00088f * std::sin(h_clamp01((u - 0.64f) / 0.36f) * kHPi) * palm_w * (1.0f - 0.65f * ger_e) * h_scale);
        } else if (d >= 2u && atlas.phal_id[i] == 1u && u < 0.24f) {
          pts[i].y -= 0.0011f * (1.0f - h_smooth01(0.02f, 0.24f, u)) * palm_w * h_scale;
        }
        if (d >= 2u && atlas.vertex_mat[i] != k_nail_mat && dors_w > 0.05f) {
          const float cr = (std::exp(-h_sqr((u - 0.44f) / 0.022f)) + 0.75f * std::exp(-h_sqr((u - 0.74f) / 0.020f))) * dors_w;
          if (cr > 0.02f) pts[i].x -= sx * (0.00022f * cr * youth_w * h_scale);
        }
      }
    }
  }
}

/// Stage H2: Local-axis graceful resting finger cascade, natural close adduction, relaxed vertical
/// thumb with smooth web feathering, rigid-nail DIP flexion, flush fingernails & wrist pronation.
template <typename V>
inline void pose_hannah_hands_and_seat_nails(
    const ExtremityAtlas& atlas, std::vector<V>& pts, const std::vector<uint8_t>& is_cuff_v,
    const std::vector<uint8_t>& is_nail_rim, const std::vector<float>& cuff_dist,
    float h_scale, float age_f, float base_curl, uint8_t k_nail_mat) {
  const size_t nv = pts.size();
  const float youth_w = 1.0f - h_smooth01(45.0f, 75.0f, age_f);
  const float curl = std::max(base_curl, 0.80f);

  for (uint8_t pid = 0u; pid <= 1u; ++pid) {
    const float sx = (pid == 0u) ? 1.0f : -1.0f;
    const V curl_axis = h_norm(V{0.0f, 0.0f, -sx});
    const V adduct_axis{1.0f, 0.0f, 0.0f};

    // 1. Sleek feminine MCP knuckle-row breadth compression (smoothly feathered from palm!)
    float pz0 = 1e9f, pz1 = -1e9f, py_lo = 1e9f, py_hi = -1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] == pid && atlas.digit_id[i] == 0u) {
        pz0 = std::min(pz0, pts[i].z); pz1 = std::max(pz1, pts[i].z);
        py_lo = std::min(py_lo, pts[i].y); py_hi = std::max(py_hi, pts[i].y);
      }
    }
    const float pm_cz = 0.5f * (pz0 + pz1), pm_sy = std::max(0.03f, py_hi - py_lo);
    if (youth_w > 0.01f) {
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
        if (atlas.digit_id[i] >= 2u && atlas.phal_id[i] >= 1u) {
          pts[i].z = pm_cz + (pts[i].z - pm_cz) * (1.0f - 0.130f * youth_w);
        } else if (atlas.digit_id[i] == 0u) {
          const float w_mcp = h_smooth01(0.55f, 0.96f, h_clamp01((py_hi - pts[i].y) / pm_sy)) *
                              h_smooth01(0.020f * h_scale, 0.048f * h_scale, cuff_dist[i]);
          if (w_mcp > 1e-4f) pts[i].z = pm_cz + (pts[i].z - pm_cz) * (1.0f - 0.058f * w_mcp * youth_w);
        }
      }
    }

    // 2. Natural relaxed hanging thumb (hangs gracefully alongside anterior palm edge, zero web kink!)
    V t_piv{}, c3_pt{};
    float y1_max = -1e9f;
    if (h_phal_centroid(atlas, pts, pid, 1u, 1u, t_piv, &y1_max) > 0u &&
        h_phal_centroid(atlas, pts, pid, 1u, 3u, c3_pt) > 0u) {
      t_piv.y = 0.45f * t_piv.y + 0.55f * y1_max;
      const V th_dir = h_norm(h_sub(c3_pt, t_piv));
      const float th_add = 29.5f * kHDeg2Rad, th_align = -15.5f * kHDeg2Rad, th_roll = sx * (-11.0f * kHDeg2Rad);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
        if (atlas.digit_id[i] == 1u && atlas.phal_id[i] >= 1u) {
          const float w = h_smooth01(0.007f * h_scale, 0.036f * h_scale, std::max(0.0f, h_dot(h_sub(pts[i], t_piv), th_dir)));
          pts[i] = h_rot(pts[i], t_piv, adduct_axis, th_add * w);
          pts[i] = h_rot(pts[i], t_piv, curl_axis, th_align * w);
          pts[i] = h_rot(pts[i], t_piv, th_dir, th_roll * w);
        } else if (atlas.digit_id[i] == 0u) {
          const float d_web = h_len(h_sub(pts[i], t_piv));
          const float w_c = h_smooth01(0.020f * h_scale, 0.046f * h_scale, cuff_dist[i]);
          if (d_web < 0.032f * h_scale && w_c > 1e-4f) {
            const float ww = 0.34f * (1.0f - h_smooth01(0.005f * h_scale, 0.032f * h_scale, d_web)) * w_c;
            pts[i] = h_rot(pts[i], t_piv, adduct_axis, th_add * ww);
            pts[i] = h_rot(pts[i], t_piv, curl_axis, th_align * ww);
          }
        }
      }
      V ip_piv{}, p3_post{};
      if (h_phal_centroid(atlas, pts, pid, 1u, 2u, ip_piv) > 0u &&
          h_phal_centroid(atlas, pts, pid, 1u, 3u, p3_post) > 0u) {
        const V ip_dir = h_norm(h_sub(p3_post, ip_piv));
        const V ip_hinge = h_add(ip_piv, h_mul(ip_dir, 0.008f * h_scale));
        const float th_ip = 7.5f * kHDeg2Rad * curl;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas.part_id[i] != pid || atlas.digit_id[i] != 1u || atlas.phal_id[i] < 2u) continue;
          const float s = std::max(0.0f, h_dot(h_sub(pts[i], ip_hinge), ip_dir));
          const float w = (atlas.vertex_mat[i] == k_nail_mat) ? 1.0f : h_smooth01(0.0f, 0.011f * h_scale, s);
          pts[i] = h_rot(pts[i], ip_hinge, curl_axis, th_ip * w);
        }
      }
    }

    // 3. Cohesive, Close-Adducted 4-Finger Resting Cascade (Index -> Pinky) using LOCAL PHALANX AXES
    constexpr float kHannahAdductDeg[4] = {23.2f, 4.2f, -11.4f, -31.8f};
    constexpr float kHannahNestleZ[4]   = {-0.0028f, -0.0004f, +0.0005f, +0.0044f};
    constexpr float kMcpDeg[4] = {12.2f, 14.0f, 14.8f, 11.2f};
    constexpr float kPipDeg[4] = {22.2f, 24.4f, 25.2f, 19.8f};
    constexpr float kDipDeg[4] = {11.8f, 13.0f, 13.4f, 10.6f};

    for (uint8_t d = 2u; d <= 5u; ++d) {
      const size_t di = static_cast<size_t>(d - 2u);
      V mcp_piv{}, p2_c{};
      float p1_ymax = -1e9f;
      if (h_phal_centroid(atlas, pts, pid, d, 1u, mcp_piv, &p1_ymax) == 0u ||
          h_phal_centroid(atlas, pts, pid, d, 2u, p2_c) == 0u) continue;
      mcp_piv.y = p1_ymax - 0.0040f * h_scale;
      const V dir1 = h_norm(h_sub(p2_c, mcp_piv));
      const float add_rad = kHannahAdductDeg[di] * kHDeg2Rad, mcp_rad = (kMcpDeg[di] * kHDeg2Rad) * curl;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
        const float s1 = std::max(0.0f, h_dot(h_sub(pts[i], mcp_piv), dir1));
        const float w_mcp = h_smooth01(0.001f * h_scale, 0.016f * h_scale, s1);
        pts[i] = h_rot(pts[i], mcp_piv, adduct_axis, add_rad * w_mcp);
        pts[i] = h_rot(pts[i], mcp_piv, curl_axis, mcp_rad * w_mcp);
        if (std::fabs(kHannahNestleZ[di]) > 1e-6f) {
          pts[i].z += kHannahNestleZ[di] * h_smooth01(0.004f * h_scale, 0.036f * h_scale, s1) * h_scale;
        }
      }

      // PIP & DIP joint flexion along live local phalanx axes (DIP strictly rigid on nail plate!)
      V p1_cur{}, p2_cur{}, p3_cur{};
      if (h_phal_centroid(atlas, pts, pid, d, 1u, p1_cur) > 0u && h_phal_centroid(atlas, pts, pid, d, 2u, p2_cur) > 0u) {
        const V ax_pip = h_norm(h_sub(p2_cur, p1_cur));
        float s_min2 = 1e9f;
        for (size_t i = 0u; i < nv; ++i)
          if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] == 2u)
            s_min2 = std::min(s_min2, h_dot(h_sub(pts[i], p1_cur), ax_pip));
        const V pip_piv = h_add(p1_cur, h_mul(ax_pip, s_min2 + 0.0020f * h_scale));
        const float pip_rad = (kPipDeg[di] * kHDeg2Rad) * curl;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] < 2u) continue;
          const float w_pip = (atlas.phal_id[i] >= 3u) ? 1.0f : h_smooth01(-0.002f * h_scale, 0.012f * h_scale, h_dot(h_sub(pts[i], pip_piv), ax_pip));
          pts[i] = h_rot(pts[i], pip_piv, curl_axis, pip_rad * w_pip);
        }
      }
      if (h_phal_centroid(atlas, pts, pid, d, 2u, p2_cur) > 0u && h_phal_centroid(atlas, pts, pid, d, 3u, p3_cur) > 0u) {
        const V ax_dip = h_norm(h_sub(p3_cur, p2_cur));
        float s_min3 = 1e9f, s_nail_min = 1e9f;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] == 3u) {
            const float s = h_dot(h_sub(pts[i], p2_cur), ax_dip);
            s_min3 = std::min(s_min3, s);
            if (atlas.vertex_mat[i] == k_nail_mat) s_nail_min = std::min(s_nail_min, s);
          }
        }
        const V dip_piv = h_add(p2_cur, h_mul(ax_dip, s_min3 + 0.0015f * h_scale));
        const float ramp_end = std::clamp(s_nail_min - s_min3 - 0.0015f * h_scale, 0.004f * h_scale, 0.0085f * h_scale);
        const float dip_rad = (kDipDeg[di] * kHDeg2Rad) * curl;
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] < 3u) continue;
          const float w_dip = (atlas.vertex_mat[i] == k_nail_mat) ? 1.0f : h_smooth01(-0.001f * h_scale, ramp_end, h_dot(h_sub(pts[i], dip_piv), ax_dip));
          pts[i] = h_rot(pts[i], dip_piv, curl_axis, dip_rad * w_dip);
        }
      }
    }

    // 4. Volume-preserving Taubin micro-fairing on flexed finger skin & 1st-web collar
    h_taubin_fair_part(atlas, pts, pid, 2, 0.26f, -0.24f, 0.0f, [&](size_t i) -> float {
      if (is_cuff_v[i] || atlas.vertex_mat[i] == k_nail_mat || is_nail_rim[i]) return 0.0f;
      if (atlas.digit_id[i] >= 1u && atlas.phal_id[i] >= 1u) return youth_w;
      if (atlas.digit_id[i] == 0u && cuff_dist[i] > 0.042f * h_scale) return 0.45f * youth_w;
      return 0.0f;
    });

    // 5. Seat all 5 fingernails cleanly into live posed distal phalanx cuticles
    const auto n_post = h_compute_normals(pts, atlas.indices);
    for (uint8_t d = 1u; d <= 5u; ++d) {
      seat_hannah_nail_plate(atlas, pts, n_post, is_nail_rim, pid, d, h_scale, youth_w, k_nail_mat);
    }

    // 6. Cuff-locked natural resting wrist pitch (-8.0 deg) & soft pronation (+19.5 deg): 0.000 mm on cuff!
    V wr_sum{0.0f, 0.0f, 0.0f}; size_t wr_cnt = 0u; float y_hi_p = -1e9f, y_lo_p = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      if (is_cuff_v[i]) { wr_sum = h_add(wr_sum, pts[i]); ++wr_cnt; }
      if (atlas.digit_id[i] == 0u) { y_hi_p = std::max(y_hi_p, pts[i].y); y_lo_p = std::min(y_lo_p, pts[i].y); }
    }
    if (wr_cnt > 0u) {
      const V wr_ctr = h_mul(wr_sum, 1.0f / static_cast<float>(wr_cnt));
      const float sy_p = std::max(0.03f, y_hi_p - y_lo_p), pitch_rad = -8.0f * kHDeg2Rad, pron_rad = (-sx) * (19.5f * kHDeg2Rad);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid) continue;
        const float w_pr = h_smooth01(0.018f * h_scale, 0.050f * h_scale, cuff_dist[i]) * h_smooth01(0.28f, 0.72f, h_clamp01((y_hi_p - pts[i].y) / sy_p));
        if (w_pr > 1e-4f) {
          pts[i] = h_rot(pts[i], wr_ctr, V{1.0f, 0.0f, 0.0f}, pitch_rad * w_pr);
          pts[i] = h_rot(pts[i], wr_ctr, V{0.0f, 1.0f, 0.0f}, pron_rad * w_pr);
        }
      }
    }
  }
}

/// Stage H3: Athletic bare feet, sculpted concave ankle-to-dorsum transition, clear medial
/// longitudinal arch vault over grounded lateral border, balanced Egyptian/Roman 5-toe taper
/// with plump grounded toe pads & flush dorsal keratin toenails (0.000 mm on ankle cuff!).
template <typename V>
inline void sculpt_hannah_feet_and_toenails(
    const ExtremityAtlas& atlas, std::vector<V>& pts, const std::vector<uint8_t>& is_cuff_v,
    const std::vector<uint8_t>& is_nail_rim, const std::vector<float>& cuff_dist,
    float h_scale, float age_f, uint8_t k_nail_mat) {
  const size_t nv = pts.size();
  const float youth_w = 1.0f - h_smooth01(45.0f, 75.0f, age_f);
  const float ger_e = h_smooth01(64.0f, 92.0f, age_f);
  const auto n_sc = h_compute_normals(pts, atlas.indices);

  for (uint8_t pid = 2u; pid <= 3u; ++pid) {
    const float sx = (pid == 2u) ? 1.0f : -1.0f;
    V fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f}, c_sum{0.0f, 0.0f, 0.0f};
    size_t c_cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      fmin.x = std::min(fmin.x, pts[i].x); fmax.x = std::max(fmax.x, pts[i].x);
      fmin.y = std::min(fmin.y, pts[i].y); fmax.y = std::max(fmax.y, pts[i].y);
      fmin.z = std::min(fmin.z, pts[i].z); fmax.z = std::max(fmax.z, pts[i].z);
      if (is_cuff_v[i]) { c_sum = h_add(c_sum, pts[i]); ++c_cnt; }
    }
    if (c_cnt == 0u) continue;
    const V cuff_ctr = h_mul(c_sum, 1.0f / static_cast<float>(c_cnt));
    const float f_sx = std::max(0.03f, fmax.x - fmin.x), f_sz = std::max(0.05f, fmax.z - fmin.z);

    // 1. Foot body: concave ankle-to-dorsum transition, delicate malleoli/Achilles/EHL,
    //    sculpted medial longitudinal arch vault & grounded lateral sole border!
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || atlas.digit_id[i] != 0u || is_cuff_v[i]) continue;
      const float w_cuff = h_smooth01(0.015f * h_scale, 0.044f * h_scale, cuff_dist[i]);
      if (w_cuff <= 1e-4f) continue;
      const float ux = h_clamp01(((pid == 2u) ? (pts[i].x - fmin.x) : (fmax.x - pts[i].x)) / f_sx);
      const float uz = h_clamp01((pts[i].z - fmin.z) / f_sz);
      const float uy_m = (pts[i].y - fmin.y) / h_scale;
      const float dors_w = h_smooth01(0.18f, 0.78f, n_sc[i].y), plant_w = h_smooth01(0.05f, 0.62f, -n_sc[i].y);
      const float med_n = h_smooth01(0.20f, 0.76f, -n_sc[i].x * sx), lat_n = h_smooth01(0.20f, 0.76f, n_sc[i].x * sx);
      const float post_n = h_smooth01(0.22f, 0.78f, -n_sc[i].z);

      const float mal_m = std::exp(-h_sqr((uy_m - 0.074f) / 0.013f)) * std::exp(-h_sqr((uz - 0.27f) / 0.068f)) * med_n;
      const float mal_l = std::exp(-h_sqr((uy_m - 0.064f) / 0.013f)) * std::exp(-h_sqr((uz - 0.20f) / 0.068f)) * lat_n;
      const float ach_y = h_smooth01(0.028f, 0.048f, uy_m) * (1.0f - h_smooth01(0.078f, 0.098f, uy_m)) *
                          (1.0f - h_smooth01(0.10f, 0.22f, uz));
      const float ach_c = std::exp(-h_sqr((ux - 0.48f) / 0.12f)) * ach_y * post_n;
      const float kager = (std::exp(-h_sqr((ux - 0.20f) / 0.10f)) + std::exp(-h_sqr((ux - 0.78f) / 0.10f))) * ach_y;
      const float mid_z = h_smooth01(0.32f, 0.48f, uz) * (1.0f - h_smooth01(0.76f, 0.90f, uz));
      const float ehl = std::exp(-h_sqr((ux - 0.24f) / 0.052f));
      const float edl = std::pow(0.5f + 0.5f * std::cos((ux - 0.42f) * (2.0f * kHPi / 0.165f)), 2.5f) *
                        h_smooth01(0.32f, 0.44f, ux) * (1.0f - h_smooth01(0.74f, 0.86f, ux));
      const float d_tend = (0.00088f * ehl + 0.00048f * edl) * dors_w * mid_z * (1.0f - ger_e);
      pts[i] = h_add(pts[i], h_mul(n_sc[i], (0.0022f * mal_m + 0.0024f * mal_l + 0.0014f * ach_c -
                                             0.0018f * kager + d_tend) * w_cuff * h_scale));

      // Concave anterior ankle-to-dorsum transition + refined moderate tarsal instep
      const float ant_crease = std::exp(-h_sqr((uz - 0.34f) / 0.068f)) * h_smooth01(0.042f, 0.072f, uy_m) * dors_w;
      const float tarsal_dome = std::exp(-h_sqr((uz - 0.50f) / 0.135f)) * h_smooth01(0.30f, 0.42f, uz) *
                                (1.0f - h_smooth01(0.68f, 0.82f, uz));
      const float fore_sleek = std::exp(-h_sqr((uz - 0.74f) / 0.10f)) * h_smooth01(0.020f, 0.036f, uy_m) * dors_w;
      pts[i].y += (-0.0034f * ant_crease + 0.0064f * tarsal_dome * (0.28f + 0.72f * dors_w) +
                   0.0012f * fore_sleek) * w_cuff * h_scale;

      // Clear athletic medial longitudinal arch vault (lifts both plantar vault & medial arch rim!)
      const float arch_z = std::exp(-h_sqr((uz - 0.45f) / 0.135f)) * h_smooth01(0.22f, 0.32f, uz) *
                           (1.0f - h_smooth01(0.60f, 0.70f, uz));
      const float arch_med = (1.0f - h_smooth01(0.10f, 0.46f, ux)) * arch_z * (1.0f - h_smooth01(0.020f, 0.046f, uy_m));
      pts[i].y += 0.0112f * arch_med * (0.35f + 0.65f * std::max(plant_w, med_n * 0.85f)) * w_cuff * h_scale;

      // Grounded lateral plantar border + sleek non-bunion medial 1st-MTP + natural rounded heel
      const float lat_sole = h_smooth01(0.54f, 0.82f, ux) * h_smooth01(0.18f, 0.30f, uz) *
                             (1.0f - h_smooth01(0.68f, 0.80f, uz)) * (1.0f - h_smooth01(0.006f, 0.022f, uy_m));
      pts[i].y -= 0.0038f * lat_sole * (0.45f + 0.55f * plant_w) * w_cuff * h_scale;
      const float bun_w = std::exp(-h_sqr((uz - 0.69f) / 0.11f)) * (1.0f - h_smooth01(0.08f, 0.28f, ux)) * (1.0f - ger_e);
      pts[i].x += sx * (0.0034f * bun_w * (0.35f + 0.65f * med_n) * w_cuff * h_scale);
      const float heel_w = (1.0f - h_smooth01(0.08f, 0.24f, uz)) * (1.0f - h_smooth01(0.028f, 0.058f, uy_m));
      pts[i].x += sx * (0.0014f * lat_n - 0.0010f * med_n) * heel_w * w_cuff * h_scale;
      pts[i].z -= 0.0058f * heel_w * w_cuff * h_scale;
    }

    // 2. Authentic athletic 5-toe Egyptian/Roman cascade with grounded plump pads & clean clefts
    constexpr float kToeSlimX[5]  = {0.88f, 0.87f, 0.88f, 0.88f, 0.90f};
    constexpr float kToeNestle[5] = {+0.0028f, +0.0010f, -0.0022f, -0.0022f, -0.0005f};
    constexpr float kToeLenAdd[5] = {+0.0002f, -0.0022f, +0.0008f, +0.0052f, +0.0115f};
    constexpr float kToeSetDeg[5] = {5.8f, 7.2f, 7.8f, 7.5f, 7.2f};

    for (uint8_t d = 1u; d <= 5u; ++d) {
      const size_t di = static_cast<size_t>(d - 1u);
      float tz0 = 1e9f, tz1 = -1e9f, tx_s = 0.0f, ty_s = 0.0f;
      size_t t_cnt = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] >= 1u) {
          tz0 = std::min(tz0, pts[i].z); tz1 = std::max(tz1, pts[i].z);
          tx_s += pts[i].x; ty_s += pts[i].y; ++t_cnt;
        }
      }
      if (t_cnt < 6u) continue;
      const float tlen = std::max(0.008f * h_scale, tz1 - tz0), txc = tx_s / static_cast<float>(t_cnt);
      const V tpiv{txc, ty_s / static_cast<float>(t_cnt), tz0 + 0.0025f * h_scale};
      const float set_rad = (kToeSetDeg[di] * kHDeg2Rad) * (1.0f - 0.5f * ger_e);

      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
        const float ut = h_clamp01((pts[i].z - tz0) / tlen), wt = h_smooth01(0.06f, 0.88f, ut);
        const float sl = 1.0f - (1.0f - kToeSlimX[di]) * youth_w * h_smooth01(0.08f, 0.88f, ut);
        pts[i].x = txc + (pts[i].x - txc) * sl + sx * (kToeNestle[di] * wt * h_scale);
        pts[i].z += kToeLenAdd[di] * wt * h_scale;
        pts[i] = h_rot(pts[i], tpiv, V{1.0f, 0.0f, 0.0f}, set_rad * h_smooth01(0.08f, 0.88f, ut));
        if (atlas.vertex_mat[i] != k_nail_mat) {
          if (n_sc[i].y < -0.10f && ut > 0.35f) {
            const float pad_t = std::sin(h_clamp01((ut - 0.35f) / 0.65f) * kHPi) * h_smooth01(-0.10f, -0.62f, n_sc[i].y);
            pts[i].y -= 0.0017f * pad_t * h_scale;
          }
          if (ut > 0.70f && n_sc[i].z > 0.25f) {
            const float tip_p = h_smooth01(0.70f, 0.96f, ut) * h_smooth01(0.25f, 0.78f, n_sc[i].z);
            pts[i].z += ((d == 1u) ? 0.0008f : 0.0009f) * tip_p * h_scale;
          }
        }
      }
    }

    // 3. Cuff-locked natural outward foot yaw (+7.4 deg -> +4.3 deg total) + BODY_3D ~240 mm length
    const float yaw_rad = sx * (7.4f * kHDeg2Rad);
    constexpr float kAntExt = 0.0080f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      const float w_cuff = h_smooth01(0.016f * h_scale, 0.048f * h_scale, cuff_dist[i]);
      if (w_cuff > 1e-4f) {
        const float uz = h_clamp01((pts[i].z - fmin.z) / f_sz);
        pts[i].z += kAntExt * h_smooth01(0.26f, 0.86f, uz) * w_cuff * h_scale;
        const float w_yaw = w_cuff * h_smooth01(0.16f, 0.54f, uz);
        if (w_yaw > 1e-4f) pts[i] = h_rot(pts[i], cuff_ctr, V{0.0f, 1.0f, 0.0f}, yaw_rad * w_yaw);
      }
      if (pts[i].y < 0.0006f * h_scale) pts[i].y = 0.0006f * h_scale;
    }

    // 4. Seat all 5 dorsal keratin toenails cleanly + gentle 2-cycle toe tip skin fairing
    const auto n_post = h_compute_normals(pts, atlas.indices);
    for (uint8_t d = 1u; d <= 5u; ++d) {
      seat_hannah_nail_plate(atlas, pts, n_post, is_nail_rim, pid, d, h_scale, youth_w, k_nail_mat);
    }
    h_taubin_fair_part(atlas, pts, pid, 2, 0.26f, -0.24f, 0.0006f * h_scale, [&](size_t i) -> float {
      if (atlas.digit_id[i] == 0u || atlas.phal_id[i] == 0u || is_cuff_v[i] || atlas.vertex_mat[i] == k_nail_mat) return 0.0f;
      return (is_nail_rim[i] ? 0.35f : 0.90f) * youth_w;
    });
  }
}

}  // namespace bs::anatomy::extremity_detail
