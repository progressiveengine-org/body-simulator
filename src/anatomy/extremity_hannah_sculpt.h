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
      const float v_body_old = h_smooth01(0.0f, 0.24f, vn);
      const float groove_old = -0.00028f * (1.0f - u_arch * v_body_old);
      const float crown_old = 0.00030f * std::pow(u_arch, 1.30f) * v_body_old * (1.0f - 0.26f * h_smooth01(0.84f, 1.0f, vn));
      const float v_body = h_smooth01(0.0f, 0.22f, vn);
      const float cut_seat = -0.00034f * (1.0f - h_smooth01(0.0f, 0.15f, vn)) * (0.68f + 0.32f * u_arch);
      const float groove_new = cut_seat - 0.00025f * (1.0f - u_arch * v_body);
      const float lun_pad = 0.00008f * (1.0f - 0.40f * u_arch) * h_smooth01(0.08f, 0.20f, vn) * (1.0f - h_smooth01(0.20f, 0.31f, vn));
      const float crown_new = 0.00036f * std::pow(u_arch, 1.34f) * v_body * (1.0f - 0.24f * h_smooth01(0.84f, 1.0f, vn));
      const float plate_shift = (groove_old + crown_old) * (1.0f - youth_w) +
                                (groove_new + lun_pad + crown_new) * youth_w;
      const float n_shift = plate_shift * h_scale + tip_unroll;
      const V q = h_add(pts[i], h_add(h_mul(tu, u_shift), h_add(h_mul(tv, v_shift), h_mul(nn, n_shift))));
      if (h_finite(q)) pts[i] = q;
    } else if (is_nail_rim[i]) {
      const float rim_w = 1.0f - h_smooth01(0.74f, 0.96f, vn);
      const float fold_u = -uu * (u_cmp * 0.42f) * rim_w;
      const float fold_old = 0.00030f * rim_w;
      const float prox_fold = rim_w * (1.0f - h_smooth01(0.0f, 0.34f, vn));
      const float cut_groove = -0.00022f * prox_fold * (1.0f - 0.40f * h_smooth01(0.0f, 0.16f, vn));
      const float epon_lip = 0.00032f * rim_w * (0.55f + 0.45f * h_smooth01(0.08f, 0.34f, vn));
      const float fold_n = (fold_old * (1.0f - youth_w) + (cut_groove + epon_lip) * youth_w) * h_scale;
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
      // Soft youthful dorsal metacarpal extensor tendons & gentle MCP knuckle dome articulation (zero bony aging)
      if (dors_w > 0.05f) {
        const float tf = h_clamp01((uy - 0.28f) / 0.62f);
        constexpr float kTenUz0[4] = {0.30f, 0.43f, 0.56f, 0.68f};
        constexpr float kTenUz1[4] = {0.20f, 0.41f, 0.60f, 0.78f};
        float ten_c = 0.0f, mcp_d = 0.0f, val_c = 0.0f;
        for (size_t d = 0u; d < 4u; ++d) {
          const float uz_c = kTenUz0[d] + (kTenUz1[d] - kTenUz0[d]) * tf;
          ten_c = std::max(ten_c, std::exp(-h_sqr((uz - uz_c) / 0.036f)));
          mcp_d = std::max(mcp_d, std::exp(-h_sqr((uz - kTenUz1[d]) / 0.060f)));
          if (d < 3u) {
            const float uz_n = kTenUz0[d + 1u] + (kTenUz1[d + 1u] - kTenUz0[d + 1u]) * tf;
            val_c = std::max(val_c, std::exp(-h_sqr((uz - 0.5f * (uz_c + uz_n)) / 0.034f)));
          }
        }
        const float ten_env = h_smooth01(0.30f, 0.46f, uy) * (1.0f - h_smooth01(0.82f, 0.94f, uy)) * dors_w;
        const float mcp_row = h_smooth01(0.74f, 0.88f, uy) * (1.0f - h_smooth01(0.95f, 1.00f, uy)) * dors_w;
        const float disp = (0.00046f * ten_c * ten_env - 0.00018f * val_c * ten_env +
                            0.00058f * mcp_d * mcp_row) * youth_w * w_cuff * h_scale;
        if (std::fabs(disp) > 1e-6f) {
          const V q = h_add(pts[i], h_mul(n_sc[i], disp));
          if (h_finite(q)) pts[i] = q;
        }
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
          const float shaft_sl = h_smooth01(0.22f, 0.36f, u) * (1.0f - h_smooth01(0.54f, 0.64f, u)) +
                                 h_smooth01(0.54f, 0.64f, u) * (1.0f - h_smooth01(0.62f, 0.68f, u));
          const float pip_dome = std::exp(-h_sqr((u - 0.44f) / 0.072f)) * (1.0f - 0.55f * std::exp(-h_sqr((u - 0.44f) / 0.020f)));
          const float dip_dome = std::exp(-h_sqr((u - 0.74f) / 0.064f)) * (1.0f - 0.55f * std::exp(-h_sqr((u - 0.74f) / 0.018f)));
          const float kn_contour = (0.00036f * pip_dome + 0.00027f * dip_dome - 0.00014f * shaft_sl) * youth_w;
          if (std::fabs(kn_contour) > 1e-6f) {
            pts[i].x += sx * (kn_contour * dors_w * h_scale);
          }
          const float cr = (std::exp(-h_sqr((u - 0.44f) / 0.022f)) + 0.75f * std::exp(-h_sqr((u - 0.74f) / 0.020f))) * dors_w;
          if (cr > 0.02f) pts[i].x -= sx * (0.00026f * cr * youth_w * h_scale);
        }
      }
    }
  }
}

/// Builds deduplicated 1-ring adjacency for one extremity part (`pid`).
inline std::vector<std::vector<uint32_t>> h_build_part_adj(
    const ExtremityAtlas& atlas, size_t nv, uint8_t pid) {
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < atlas.indices.size(); t += 3u) {
    const uint32_t a = atlas.indices[t], b = atlas.indices[t + 1u], c = atlas.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv || atlas.part_id[a] != pid) continue;
    adj[a].push_back(b); adj[a].push_back(c);
    adj[b].push_back(a); adj[b].push_back(c);
    adj[c].push_back(a); adj[c].push_back(b);
  }
  for (auto& nb : adj) {
    if (nb.size() > 1u) {
      std::sort(nb.begin(), nb.end());
      nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
  }
  return adj;
}

/// Fast inverse-edge-length Gauss-Seidel harmonic diffusion on one extremity part (`pin`: 0=free, 1=0, 2=1).
template <typename V>
inline std::vector<float> h_diffuse_part_field(
    const ExtremityAtlas& atlas, const std::vector<V>& pts,
    const std::vector<std::vector<uint32_t>>& adj, uint8_t pid,
    const std::vector<uint8_t>& pin, std::vector<float> field, float eps_len, int iters) {
  const size_t nv = pts.size();
  std::vector<uint32_t> free_v;
  free_v.reserve(512u);
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid) continue;
    if (pin[i] == 1u) field[i] = 0.0f;
    else if (pin[i] == 2u) field[i] = 1.0f;
    else if (!adj[i].empty()) free_v.push_back(static_cast<uint32_t>(i));
  }
  for (int it = 0; it < iters; ++it) {
    for (uint32_t u : free_v) {
      float acc = 0.0f, wsum = 0.0f;
      for (uint32_t nb : adj[u]) {
        const float w = 1.0f / (h_len(h_sub(pts[u], pts[nb])) + eps_len);
        acc += w * field[nb];
        wsum += w;
      }
      if (wsum > 1e-10f) field[u] = h_clamp01(acc / wsum);
    }
  }
  return field;
}

/// Cuff-locked, nail-preserving fold & acute-dihedral unfolding guard for hands (`pid <= 1`).
/// Eliminates inverted triangles (`inv == 0`) and crunched interdigital/thenar creases cleanly.
template <typename V>
inline void h_unfold_hand_creases(
    const ExtremityAtlas& atlas, std::vector<V>& pts,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<uint8_t>& is_cuff_v, const std::vector<uint8_t>& is_nail_rim,
    uint8_t pid, uint8_t k_nail_mat, int max_iters = 10) {
  const size_t nv = pts.size();
  std::vector<std::array<uint32_t, 3>> tris;
  tris.reserve(1800u);
  for (size_t t = 0u; t + 2u < atlas.indices.size(); t += 3u) {
    const uint32_t a = atlas.indices[t], b = atlas.indices[t + 1u], c = atlas.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv || atlas.part_id[a] != pid) continue;
    tris.push_back({a, b, c});
  }
  if (tris.empty()) return;

  struct EdgeTriPair { uint32_t u, v; uint32_t t0, t1; };
  std::vector<EdgeTriPair> int_edges;
  {
    struct ET { uint64_t key; uint32_t u, v, ti; };
    std::vector<ET> et;
    et.reserve(tris.size() * 3u);
    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(tris.size()); ++ti) {
      for (int e = 0; e < 3; ++e) {
        const uint32_t u = tris[ti][static_cast<size_t>(e)];
        const uint32_t v = tris[ti][static_cast<size_t>((e + 1) % 3)];
        const uint32_t lo = std::min(u, v), hi = std::max(u, v);
        et.push_back({(static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi), lo, hi, ti});
      }
    }
    std::sort(et.begin(), et.end(), [](const ET& x, const ET& y) { return x.key < y.key; });
    for (size_t k = 0u; k + 1u < et.size(); ++k) {
      if (et[k].key == et[k + 1u].key) {
        int_edges.push_back({et[k].u, et[k].v, et[k].ti, et[k + 1u].ti});
        ++k;
      }
    }
  }

  for (int it = 0; it < max_iters; ++it) {
    std::vector<V> fn(tris.size(), V{0.0f, 1.0f, 0.0f});
    std::vector<V> vn(nv, V{0.0f, 0.0f, 0.0f});
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const V cr = h_cross(h_sub(pts[tr[1]], pts[tr[0]]), h_sub(pts[tr[2]], pts[tr[0]]));
      vn[tr[0]] = h_add(vn[tr[0]], cr);
      vn[tr[1]] = h_add(vn[tr[1]], cr);
      vn[tr[2]] = h_add(vn[tr[2]], cr);
      fn[ti] = h_norm(cr);
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] == pid) vn[i] = h_norm(vn[i]);
    }

    std::vector<float> relax(nv, 0.0f);
    std::vector<uint8_t> is_inv_v(nv, 0u);
    bool any_bad = false;
    for (size_t ti = 0u; ti < tris.size(); ++ti) {
      const auto& tr = tris[ti];
      const V nav = h_add(h_add(vn[tr[0]], vn[tr[1]]), vn[tr[2]]);
      const float nl = h_len(nav);
      if (nl > 1e-6f && h_dot(fn[ti], nav) < 0.08f * nl) {
        any_bad = true;
        for (uint32_t vi : tr) {
          is_inv_v[vi] = 1u;
          relax[vi] = std::max(relax[vi], 0.50f);
          for (uint32_t nb : adj[vi]) {
            is_inv_v[nb] = 1u;
            relax[nb] = std::max(relax[nb], 0.28f);
          }
        }
      }
    }
    const float cos_skin_thr = std::cos(86.0f * kHDeg2Rad);
    const float cos_pinch_thr = std::cos(102.0f * kHDeg2Rad);
    const float cos_nail_thr = std::cos(115.0f * kHDeg2Rad);
    std::vector<V> hinge_sum(nv, V{0.0f, 0.0f, 0.0f});
    std::vector<float> hinge_w(nv, 0.0f);
    for (const auto& ed : int_edges) {
      const bool touches_nail = (atlas.vertex_mat[ed.u] == k_nail_mat || atlas.vertex_mat[ed.v] == k_nail_mat);
      const float thr = touches_nail ? cos_nail_thr : cos_skin_thr;
      const float d = h_dot(fn[ed.t0], fn[ed.t1]);
      if (d < thr) {
        any_bad = true;
        const float sev = h_clamp01((thr - d) / std::max(0.15f, thr + 1.0f));
        const float a = 0.16f + 0.24f * sev;
        relax[ed.u] = std::max(relax[ed.u], a);
        relax[ed.v] = std::max(relax[ed.v], a);
        for (uint32_t vi : tris[ed.t0]) relax[vi] = std::max(relax[vi], a * 0.45f);
        for (uint32_t vi : tris[ed.t1]) relax[vi] = std::max(relax[vi], a * 0.45f);
        // Sign-free hinge unfolding for sharp (> 102 deg) non-nail creases: pull edge endpoints toward
        // the midpoint of the two opposite wing vertices so both convex ridges & concave valleys flatten!
        if (!touches_nail && d < cos_pinch_thr) {
          uint32_t v0 = ed.u, v1 = ed.v;
          for (uint32_t vi : tris[ed.t0]) if (vi != ed.u && vi != ed.v) { v0 = vi; break; }
          for (uint32_t vi : tris[ed.t1]) if (vi != ed.u && vi != ed.v) { v1 = vi; break; }
          const V w_mid = h_mul(h_add(pts[v0], pts[v1]), 0.5f);
          hinge_sum[ed.u] = h_add(hinge_sum[ed.u], w_mid); hinge_w[ed.u] += 1.0f;
          hinge_sum[ed.v] = h_add(hinge_sum[ed.v], w_mid); hinge_w[ed.v] += 1.0f;
        }
      }
    }
    if (!any_bad) break;

    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || is_cuff_v[i] || adj[i].empty()) continue;
      if (atlas.vertex_mat[i] == k_nail_mat && !is_inv_v[i]) continue;
      if (hinge_w[i] > 0.5f && !is_nail_rim[i]) {
        const V tgt = h_mul(hinge_sum[i], 1.0f / hinge_w[i]);
        const V q = h_add(pts[i], h_mul(h_sub(tgt, pts[i]), 0.18f));
        if (h_finite(q)) pts[i] = q;
      } else if (relax[i] > 1e-4f) {
        const float gain = (atlas.vertex_mat[i] == k_nail_mat)
                               ? (relax[i] * 0.45f)
                               : ((is_nail_rim[i] && !is_inv_v[i]) ? (relax[i] * 0.38f) : relax[i]);
        V avg{0.0f, 0.0f, 0.0f};
        for (uint32_t nb : adj[i]) avg = h_add(avg, pts[nb]);
        avg = h_mul(avg, 1.0f / static_cast<float>(adj[i].size()));
        const V q = h_add(pts[i], h_mul(h_sub(avg, pts[i]), gain));
        if (h_finite(q)) pts[i] = q;
      }
    }
  }
}

/// Computes continuous graph-diffused thumb thenar/1st-web weight (`w_th`) and 4-finger MCP/web
/// weights (`w_dig[0..3]`) so digit flexion, adduction & opposition NEVER shear or invert web tris.
template <typename V>
inline void h_compute_hand_digit_blend_weights(
    const ExtremityAtlas& atlas, const std::vector<V>& pts,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<uint8_t>& is_cuff_v, const std::vector<float>& cuff_dist,
    uint8_t pid, float h_scale,
    std::vector<float>& out_w_thumb, std::array<std::vector<float>, 4>& out_w_dig) {
  const size_t nv = pts.size();
  float z_lo = 1e9f, z_hi = -1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] == pid && atlas.digit_id[i] == 0u) {
      z_lo = std::min(z_lo, pts[i].z);
      z_hi = std::max(z_hi, pts[i].z);
    }
  }
  const float sz = std::max(0.03f, z_hi - z_lo);

  // 1. Thumb + 1st-web / thenar eminence harmonic blend weight (`w_thumb`):
  //    Pinned 1.0 on distal thumb (phal >= 2 not directly touching palm), 0.0 on wrist cuff, F2..F5, and ulnar palm.
  std::vector<uint8_t> pin_th(nv, 0u);
  std::vector<float> init_th(nv, 0.0f);
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid) continue;
    const uint8_t d = atlas.digit_id[i], ph = atlas.phal_id[i];
    if (is_cuff_v[i] || cuff_dist[i] < 0.020f * h_scale || d >= 2u) {
      pin_th[i] = 1u; init_th[i] = 0.0f;
    } else if (d == 1u && ph >= 2u) {
      bool adj_palm = false;
      for (uint32_t nb : adj[i]) {
        if (atlas.digit_id[nb] == 0u || atlas.digit_id[nb] >= 2u) { adj_palm = true; break; }
      }
      if (!adj_palm) { pin_th[i] = 2u; init_th[i] = 1.0f; }
      else { init_th[i] = 0.65f; }
    } else if (d == 1u) {
      init_th[i] = 0.45f;
    } else {
      const float uz = h_clamp01((pts[i].z - z_lo) / sz);
      if (uz < 0.56f) { pin_th[i] = 1u; init_th[i] = 0.0f; }
      else { init_th[i] = 0.15f * h_smooth01(0.56f, 0.92f, uz); }
    }
  }
  out_w_thumb = h_diffuse_part_field(atlas, pts, adj, pid, pin_th, std::move(init_th), 0.004f * h_scale, 28);

  // 2. Per-digit MCP & interdigital commissure harmonic weights (`d = 2..5` -> index `0..3`):
  //    Smoothly bridges `(d0 <-> d2..5)` and interdigital web edges `(2<->3, 3<->4, 4<->5)`!
  for (uint8_t d = 2u; d <= 5u; ++d) {
    const size_t di = static_cast<size_t>(d - 2u);
    float y_hi_d = -1e9f, y_lo_d = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] >= 1u) {
        y_hi_d = std::max(y_hi_d, pts[i].y);
        y_lo_d = std::min(y_lo_d, pts[i].y);
      }
    }
    const float d_len = std::max(0.020f * h_scale, y_hi_d - y_lo_d);
    std::vector<uint8_t> pin_d(nv, 0u);
    std::vector<float> init_d(nv, 0.0f);
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      const uint8_t di_v = atlas.digit_id[i], ph_v = atlas.phal_id[i];
      if (is_cuff_v[i] || cuff_dist[i] < 0.040f * h_scale || di_v == 1u) {
        pin_d[i] = 1u; init_d[i] = 0.0f;
      } else if (di_v == d && ph_v >= 1u) {
        const float u = h_clamp01((y_hi_d - pts[i].y) / d_len);
        bool adj_other = false;
        for (uint32_t nb : adj[i]) {
          if (atlas.digit_id[nb] != d) { adj_other = true; break; }
        }
        const float u_pin = (d == 5u) ? 0.36f : 0.26f;
        if (ph_v >= 2u || (u > u_pin && !adj_other)) {
          pin_d[i] = 2u; init_d[i] = 1.0f;
        } else {
          init_d[i] = h_smooth01(0.0f, u_pin, u);
        }
      } else if (di_v >= 2u && di_v != d) {
        bool adj_this = false;
        for (uint32_t nb : adj[i]) if (atlas.digit_id[nb] == d) { adj_this = true; break; }
        if (!adj_this) { pin_d[i] = 1u; init_d[i] = 0.0f; }
        else { init_d[i] = 0.15f; }
      } else {
        // Palm (`di_v == 0`): pin proximal palm to 0; leave distal MCP web collar free for smooth blending
        if (pts[i].y > y_hi_d + 0.014f * h_scale) { pin_d[i] = 1u; init_d[i] = 0.0f; }
        else { init_d[i] = 0.10f; }
      }
    }
    out_w_dig[di] = h_diffuse_part_field(atlas, pts, adj, pid, pin_d, std::move(init_d), 0.003f * h_scale, 18);
  }
}

/// Applies continuous longitudinal PIP & DIP flexion on digit `d` WITHOUT hard `phal_id` cutoff tears,
/// completing the DIP blend ramp strictly proximal to the fingernail cuticle so nails stay 100% rigid.
template <typename V>
inline void h_apply_continuous_pip_dip_flex(
    const ExtremityAtlas& atlas, std::vector<V>& pts, uint8_t pid, uint8_t d,
    const V& curl_axis, float pip_rad, float dip_rad, float h_scale, uint8_t k_nail_mat) {
  const size_t nv = pts.size();
  V p1_cur{}, p2_cur{}, p3_cur{};
  if (std::fabs(pip_rad) > 1e-4f &&
      h_phal_centroid(atlas, pts, pid, d, 1u, p1_cur) > 0u &&
      h_phal_centroid(atlas, pts, pid, d, 2u, p2_cur) > 0u) {
    const V ax_pip = h_norm(h_sub(p2_cur, p1_cur));
    float s1_max = -1e9f, s2_min = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || atlas.digit_id[i] != d) continue;
      const float s = h_dot(h_sub(pts[i], p1_cur), ax_pip);
      if (atlas.phal_id[i] == 1u) s1_max = std::max(s1_max, s);
      else if (atlas.phal_id[i] == 2u) s2_min = std::min(s2_min, s);
    }
    // Place PIP hinge midway inside the natural phal1/phal2 overlap crease (continuous across ALL digit verts!).
    const float s_hinge = 0.5f * (s1_max + s2_min);
    const V pip_piv = h_add(p1_cur, h_mul(ax_pip, s_hinge));
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
      const float s = h_dot(h_sub(pts[i], pip_piv), ax_pip);
      const float w_pip = (atlas.phal_id[i] >= 3u)
                              ? 1.0f
                              : h_smooth01(-0.0065f * h_scale, 0.0085f * h_scale, s);
      if (w_pip > 1e-4f) pts[i] = h_rot(pts[i], pip_piv, curl_axis, pip_rad * w_pip);
    }
  }
  if (std::fabs(dip_rad) > 1e-4f &&
      h_phal_centroid(atlas, pts, pid, d, 2u, p2_cur) > 0u &&
      h_phal_centroid(atlas, pts, pid, d, 3u, p3_cur) > 0u) {
    const V ax_dip = h_norm(h_sub(p3_cur, p2_cur));
    float s2_max = -1e9f, s3_min = 1e9f, s_nail_min = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || atlas.digit_id[i] != d) continue;
      const float s = h_dot(h_sub(pts[i], p2_cur), ax_dip);
      if (atlas.phal_id[i] == 2u) s2_max = std::max(s2_max, s);
      else if (atlas.phal_id[i] == 3u) {
        s3_min = std::min(s3_min, s);
        if (atlas.vertex_mat[i] == k_nail_mat) s_nail_min = std::min(s_nail_min, s);
      }
    }
    const float s_hinge = 0.5f * (s2_max + s3_min);
    const V dip_piv = h_add(p2_cur, h_mul(ax_dip, s_hinge));
    // Complete DIP smooth ramp STRICTLY proximal to the fingernail cuticle so cuticle + nail rotate rigidly together!
    const float ramp_hi = (s_nail_min < 1e8f)
                              ? std::clamp((s_nail_min - s_hinge) - 0.0018f * h_scale, 0.0032f * h_scale, 0.0075f * h_scale)
                              : (0.0068f * h_scale);
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] < 2u) continue;
      const float s = h_dot(h_sub(pts[i], dip_piv), ax_dip);
      const float w_dip = h_smooth01(-0.0052f * h_scale, ramp_hi, s);
      if (w_dip > 1e-4f) pts[i] = h_rot(pts[i], dip_piv, curl_axis, dip_rad * w_dip);
    }
  }
}

/// Continuous thumb IP flexion (completes strictly proximal to thumbnail cuticle -> zero nail shear!).
template <typename V>
inline void h_apply_thumb_ip_flex(
    const ExtremityAtlas& atlas, std::vector<V>& pts, uint8_t pid,
    const V& curl_axis, float ip_rad, float h_scale, uint8_t k_nail_mat) {
  V ip_piv{}, p3_post{};
  if (std::fabs(ip_rad) <= 1e-4f || h_phal_centroid(atlas, pts, pid, 1u, 2u, ip_piv) == 0u ||
      h_phal_centroid(atlas, pts, pid, 1u, 3u, p3_post) == 0u) return;
  const size_t nv = pts.size();
  const V ip_dir = h_norm(h_sub(p3_post, ip_piv));
  float s2_max = -1e9f, s3_min = 1e9f, s_nl_min = 1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid || atlas.digit_id[i] != 1u) continue;
    const float s = h_dot(h_sub(pts[i], ip_piv), ip_dir);
    if (atlas.phal_id[i] == 2u) s2_max = std::max(s2_max, s);
    else if (atlas.phal_id[i] == 3u) {
      s3_min = std::min(s3_min, s);
      if (atlas.vertex_mat[i] == k_nail_mat) s_nl_min = std::min(s_nl_min, s);
    }
  }
  const float s_h = 0.5f * (s2_max + s3_min);
  const V ip_hinge = h_add(ip_piv, h_mul(ip_dir, s_h));
  const float r_hi = (s_nl_min < 1e8f)
                         ? std::clamp((s_nl_min - s_h) - 0.0018f * h_scale, 0.0035f * h_scale, 0.0085f * h_scale)
                         : (0.0080f * h_scale);
  for (size_t i = 0u; i < nv; ++i) {
    if (atlas.part_id[i] != pid || atlas.digit_id[i] != 1u || atlas.phal_id[i] < 2u) continue;
    const float w = h_smooth01(-0.0055f * h_scale, r_hi, h_dot(h_sub(pts[i], ip_hinge), ip_dir));
    if (w > 1e-4f) pts[i] = h_rot(pts[i], ip_hinge, curl_axis, ip_rad * w);
  }
}

/// Stage H2: Graph-diffused resting finger cascade, smooth interdigital web adduction, fold-free
/// thumb thenar opposition, continuous PIP/DIP flexion, flush fingernails & gentle wrist drape.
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
    const auto adj = h_build_part_adj(atlas, nv, pid);

    std::vector<float> w_thumb;
    std::array<std::vector<float>, 4> w_dig;
    h_compute_hand_digit_blend_weights(atlas, pts, adj, is_cuff_v, cuff_dist, pid, h_scale, w_thumb, w_dig);

    // 1. Sleek feminine MCP knuckle-row breadth compression (smoothly feathered across palm & webs!)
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
        if (atlas.part_id[i] != pid || is_cuff_v[i] || atlas.digit_id[i] == 1u) continue;
        const float w_fsum = h_clamp01(w_dig[0][i] + w_dig[1][i] + w_dig[2][i] + w_dig[3][i]);
        const float w_palm = h_smooth01(0.45f, 0.96f, h_clamp01((py_hi - pts[i].y) / pm_sy)) *
                             h_smooth01(0.020f * h_scale, 0.048f * h_scale, cuff_dist[i]);
        const float slim_z = (0.068f * w_palm + 0.056f * w_fsum) * youth_w;
        if (slim_z > 1e-4f) pts[i].z = pm_cz + (pts[i].z - pm_cz) * (1.0f - slim_z);
      }
    }

    // 2. Fold-free natural hanging thumb with continuous graph-diffused thenar eminence transition!
    V t_piv{}, c3_pt{};
    float y1_max = -1e9f;
    if (h_phal_centroid(atlas, pts, pid, 1u, 1u, t_piv, &y1_max) > 0u &&
        h_phal_centroid(atlas, pts, pid, 1u, 3u, c3_pt) > 0u) {
      t_piv.y = 0.45f * t_piv.y + 0.55f * y1_max;
      const V th_dir = h_norm(h_sub(c3_pt, t_piv));
      const float th_add = 26.5f * kHDeg2Rad, th_align = -13.0f * kHDeg2Rad, th_roll = sx * (-9.5f * kHDeg2Rad);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
        const float wt = w_thumb[i];
        if (wt <= 1e-4f) continue;
        pts[i] = h_rot(pts[i], t_piv, adduct_axis, th_add * wt);
        pts[i] = h_rot(pts[i], t_piv, curl_axis, th_align * wt);
        pts[i] = h_rot(pts[i], t_piv, th_dir, th_roll * wt);
      }
      h_apply_thumb_ip_flex(atlas, pts, pid, curl_axis, 7.5f * kHDeg2Rad * curl, h_scale, k_nail_mat);
    }

    // 3. Cohesive, Close-Adducted 4-Finger Resting Cascade (Index -> Pinky) with smooth web blending
    //    and Landsmeer-coupled PIP/DIP flexion (`dip ~= 0.67 * pip` under ergonomic resting tone!).
    constexpr float kHannahAdductDeg[4] = {19.5f, 3.6f, -9.8f, -22.5f};
    constexpr float kHannahNestleZ[4]   = {-0.0022f, -0.0003f, +0.0005f, +0.0028f};
    constexpr float kMcpDeg[4] = {12.0f, 13.8f, 14.8f, 12.2f};
    constexpr float kPipDeg[4] = {21.5f, 24.0f, 25.5f, 21.0f};
    constexpr float kDipDeg[4] = {14.2f, 16.0f, 17.0f, 14.0f};

    std::array<V, 4> mcp_pivs{};
    std::array<bool, 4> mcp_ok{false, false, false, false};
    for (uint8_t d = 2u; d <= 5u; ++d) {
      const size_t di = static_cast<size_t>(d - 2u);
      float p1_ymax = -1e9f;
      if (h_phal_centroid(atlas, pts, pid, d, 1u, mcp_pivs[di], &p1_ymax) > 0u) {
        mcp_pivs[di].y = p1_ymax - 0.0045f * h_scale;
        mcp_ok[di] = true;
      }
    }
    // Apply smooth web-blended MCP adduction, nestle & flexion simultaneously across palm/commissure vertices!
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
      V p_orig = pts[i], p_acc{0.0f, 0.0f, 0.0f};
      float w_tot = 0.0f;
      for (size_t di = 0u; di < 4u; ++di) {
        const float wd = w_dig[di][i];
        if (!mcp_ok[di] || wd <= 1e-4f) continue;
        V q = h_rot(p_orig, mcp_pivs[di], adduct_axis, (kHannahAdductDeg[di] * kHDeg2Rad) * wd);
        q = h_rot(q, mcp_pivs[di], curl_axis, (kMcpDeg[di] * kHDeg2Rad * curl) * wd);
        q.z += kHannahNestleZ[di] * wd * h_scale;
        p_acc = h_add(p_acc, h_mul(q, wd));
        w_tot += wd;
      }
      if (w_tot > 1e-4f) {
        const float mix = h_clamp01(w_tot);
        const V q_bl = h_mul(p_acc, 1.0f / w_tot);
        pts[i] = h_add(h_mul(p_orig, 1.0f - mix), h_mul(q_bl, mix));
      }
    }
    // Continuous longitudinal PIP & DIP flexion along live local phalanx axes (zero phal_id overlap tears!)
    for (uint8_t d = 2u; d <= 5u; ++d) {
      const size_t di = static_cast<size_t>(d - 2u);
      h_apply_continuous_pip_dip_flex(
          atlas, pts, pid, d, curl_axis,
          (kPipDeg[di] * kHDeg2Rad) * curl, (kDipDeg[di] * kHDeg2Rad) * curl, h_scale, k_nail_mat);
    }

    // 4. Volume-preserving Taubin micro-fairing + guaranteed fold-free crease unfolding (`inv == 0`)!
    h_taubin_fair_part(atlas, pts, pid, 2, 0.26f, -0.24f, 0.0f, [&](size_t i) -> float {
      if (is_cuff_v[i] || atlas.vertex_mat[i] == k_nail_mat || is_nail_rim[i]) return 0.0f;
      if (atlas.digit_id[i] >= 1u && atlas.phal_id[i] >= 1u) return youth_w;
      if (atlas.digit_id[i] == 0u && cuff_dist[i] > 0.036f * h_scale) return 0.50f * youth_w;
      return 0.0f;
    });
    h_unfold_hand_creases(atlas, pts, adj, is_cuff_v, is_nail_rim, pid, k_nail_mat, 14);

    // 5. Seat all 5 fingernails cleanly into live posed distal phalanx cuticles
    const auto n_post = h_compute_normals(pts, atlas.indices);
    for (uint8_t d = 1u; d <= 5u; ++d) {
      seat_hannah_nail_plate(atlas, pts, n_post, is_nail_rim, pid, d, h_scale, youth_w, k_nail_mat);
    }

    // 6. Cuff-locked progressive resting wrist drape (-5.8 deg pitch, +10.5 deg pronation distributed smoothly
    //    over 12..62 mm so posed wrist flexions & IK grips NEVER inherit mid-palm shear or skewed axes!).
    V wr_sum{0.0f, 0.0f, 0.0f}; size_t wr_cnt = 0u; float y_hi_p = -1e9f, y_lo_p = 1e9f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      if (is_cuff_v[i]) { wr_sum = h_add(wr_sum, pts[i]); ++wr_cnt; }
      if (atlas.digit_id[i] == 0u) { y_hi_p = std::max(y_hi_p, pts[i].y); y_lo_p = std::min(y_lo_p, pts[i].y); }
    }
    if (wr_cnt > 0u) {
      const V wr_ctr = h_mul(wr_sum, 1.0f / static_cast<float>(wr_cnt));
      const float sy_p = std::max(0.03f, y_hi_p - y_lo_p);
      const float pitch_rad = -5.8f * kHDeg2Rad, pron_rad = (-sx) * (10.5f * kHDeg2Rad);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
        const float w_pr = h_smooth01(0.012f * h_scale, 0.062f * h_scale, cuff_dist[i]) *
                           h_smooth01(0.18f, 0.78f, h_clamp01((y_hi_p - pts[i].y) / sy_p));
        if (w_pr > 1e-4f) {
          pts[i] = h_rot(pts[i], wr_ctr, V{1.0f, 0.0f, 0.0f}, pitch_rad * w_pr);
          pts[i] = h_rot(pts[i], wr_ctr, V{0.0f, 1.0f, 0.0f}, pron_rad * w_pr);
        }
      }
    }
    h_unfold_hand_creases(atlas, pts, adj, is_cuff_v, is_nail_rim, pid, k_nail_mat, 12);
  }
}

/// Regularized 2-tier bilaterally symmetric Wendland-C2 foot RBF calibrated strictly against
/// `BODY_3D` in cuff-relative canonical coordinates (0.0000 mm cuff drift, 0 flipped triangles).
struct FootRbfAnchor {
  float ax, ay, az, wx, wy, wz;
};

inline constexpr float kFootCoarseR = 0.046000f;
inline constexpr float kFootFineR = 0.025000f;

inline constexpr std::array<FootRbfAnchor, 40u> kFootCoarseAnchors = {{
    {-0.02041f, +0.09724f, +0.03181f, +0.001049f, -0.001186f, -0.001193f},
    {+0.00330f, +0.01316f, +0.19031f, +0.001730f, -0.002596f, -0.003868f},
    {+0.05597f, +0.00235f, +0.07305f, +0.000613f, +0.002474f, -0.001062f},
    {+0.00710f, +0.00783f, -0.05466f, -0.000556f, +0.001675f, +0.001876f},
    {-0.02695f, +0.02729f, +0.10090f, +0.006703f, +0.001385f, +0.000297f},
    {-0.03209f, +0.01662f, +0.01900f, +0.004468f, +0.003644f, -0.002734f},
    {+0.02933f, +0.04908f, -0.00042f, +0.002823f, +0.001863f, +0.001218f},
    {+0.05054f, +0.02291f, +0.13959f, +0.002006f, -0.000185f, +0.000315f},
    {+0.02262f, +0.05656f, +0.06368f, +0.002172f, +0.004897f, +0.002477f},
    {-0.01317f, +0.07880f, -0.03335f, -0.003262f, +0.003140f, -0.012693f},
    {+0.01900f, +0.00172f, +0.01791f, -0.000331f, -0.001128f, +0.000401f},
    {-0.00069f, +0.00770f, +0.14096f, +0.002333f, -0.003202f, +0.000588f},
    {+0.00605f, +0.00636f, +0.06536f, +0.001317f, +0.005915f, +0.001270f},
    {-0.02381f, +0.04712f, +0.05670f, -0.003643f, -0.000397f, +0.000907f},
    {+0.01840f, +0.04292f, +0.10917f, +0.001682f, +0.005406f, +0.002190f},
    {-0.02558f, +0.02963f, -0.02830f, -0.003427f, +0.002144f, -0.002299f},
    {-0.03447f, +0.06182f, +0.00729f, -0.000455f, -0.000352f, -0.000481f},
    {+0.02032f, +0.08771f, +0.02399f, +0.002289f, -0.000409f, -0.001685f},
    {+0.03287f, +0.00053f, +0.10916f, +0.000582f, -0.009461f, +0.001028f},
    {+0.04533f, +0.02863f, +0.04248f, +0.004592f, +0.001568f, -0.000568f},
    {+0.01423f, +0.04948f, -0.04441f, -0.000850f, +0.000717f, +0.001217f},
    {+0.03287f, +0.01167f, -0.02440f, -0.003684f, +0.003250f, +0.001745f},
    {+0.02979f, +0.00103f, +0.16469f, +0.001700f, +0.001170f, -0.001590f},
    {+0.04691f, +0.03515f, +0.08595f, +0.000562f, -0.000448f, -0.000621f},
    {-0.00433f, +0.07619f, +0.05392f, -0.000604f, +0.000720f, +0.001590f},
    {-0.00721f, +0.00101f, -0.02285f, +0.001607f, -0.000934f, +0.000541f},
    {+0.01857f, +0.07274f, -0.02066f, +0.003550f, -0.000106f, -0.000901f},
    {-0.01303f, +0.04031f, +0.12766f, +0.001250f, +0.005444f, +0.002938f},
    {+0.00249f, +0.00483f, +0.09808f, +0.000145f, -0.001138f, -0.001030f},
    {+0.02025f, +0.02917f, +0.15221f, +0.001722f, -0.001945f, -0.000784f},
    {+0.06163f, +0.01180f, +0.10391f, +0.003229f, -0.000718f, +0.000704f},
    {-0.01438f, +0.02441f, +0.16363f, +0.000176f, -0.000659f, +0.000441f},
    {-0.00887f, +0.05143f, +0.10017f, -0.001211f, -0.000394f, +0.000054f},
    {+0.03169f, +0.00236f, +0.04496f, +0.001167f, +0.001504f, -0.001211f},
    {-0.00731f, +0.03425f, -0.05597f, -0.002995f, -0.000245f, -0.002814f},
    {-0.01908f, +0.01893f, +0.05431f, +0.003814f, +0.002768f, +0.000434f},
    {+0.03445f, +0.01919f, +0.00299f, +0.006446f, -0.000323f, -0.002337f},
    {-0.02591f, +0.01493f, +0.13283f, +0.001736f, -0.002749f, -0.000875f},
    {-0.00146f, +0.00666f, +0.03732f, +0.000659f, +0.006142f, -0.001607f},
    {+0.02904f, +0.00640f, +0.13848f, -0.000244f, +0.002910f, +0.001951f},
}};

inline constexpr std::array<FootRbfAnchor, 48u> kFootFineAnchors = {{
    {-0.02041f, +0.09724f, +0.03181f, +0.000057f, +0.000362f, -0.000162f},
    {+0.00330f, +0.01316f, +0.19031f, -0.002908f, +0.001287f, +0.003200f},
    {+0.05597f, +0.00235f, +0.07305f, -0.000841f, -0.001485f, +0.000751f},
    {+0.00710f, +0.00783f, -0.05466f, +0.000210f, +0.000216f, +0.000163f},
    {-0.02695f, +0.02729f, +0.10090f, -0.004120f, -0.000300f, +0.000414f},
    {-0.03209f, +0.01662f, +0.01900f, +0.001983f, +0.000008f, -0.000169f},
    {+0.02933f, +0.04908f, -0.00042f, -0.001388f, -0.001151f, -0.000516f},
    {+0.05054f, +0.02291f, +0.13959f, +0.002312f, -0.001259f, +0.000552f},
    {+0.02262f, +0.05656f, +0.06368f, -0.000689f, -0.002087f, -0.001092f},
    {-0.01317f, +0.07880f, -0.03335f, -0.001449f, -0.000432f, +0.003222f},
    {+0.01900f, +0.00172f, +0.01791f, -0.000724f, +0.001260f, +0.000055f},
    {-0.00069f, +0.00770f, +0.14096f, -0.002188f, -0.005319f, +0.000315f},
    {+0.00605f, +0.00636f, +0.06536f, -0.000823f, -0.001824f, -0.000184f},
    {-0.02381f, +0.04712f, +0.05670f, +0.000259f, +0.000076f, -0.000361f},
    {+0.01840f, +0.04292f, +0.10917f, -0.000982f, -0.003691f, -0.001804f},
    {-0.02558f, +0.02963f, -0.02830f, -0.001499f, -0.000880f, +0.000684f},
    {-0.03447f, +0.06182f, +0.00729f, +0.003260f, +0.000585f, -0.000778f},
    {+0.02032f, +0.08771f, +0.02399f, -0.000240f, +0.000136f, +0.000842f},
    {+0.03287f, +0.00053f, +0.10916f, -0.000916f, +0.003632f, -0.001255f},
    {+0.04533f, +0.02863f, +0.04248f, -0.004726f, -0.000808f, +0.001292f},
    {+0.01423f, +0.04948f, -0.04441f, -0.000288f, -0.000522f, +0.001063f},
    {+0.03287f, +0.01167f, -0.02440f, +0.001554f, -0.000686f, -0.000301f},
    {+0.02979f, +0.00103f, +0.16469f, -0.000151f, +0.002276f, +0.004043f},
    {+0.04691f, +0.03515f, +0.08595f, -0.000632f, -0.000434f, +0.000829f},
    {-0.00433f, +0.07619f, +0.05392f, +0.001498f, -0.001346f, -0.000710f},
    {-0.00721f, +0.00101f, -0.02285f, -0.001897f, -0.001383f, -0.000575f},
    {+0.01857f, +0.07274f, -0.02066f, +0.002391f, -0.000072f, -0.002146f},
    {-0.01303f, +0.04031f, +0.12766f, -0.000926f, -0.004948f, -0.002612f},
    {+0.00249f, +0.00483f, +0.09808f, -0.000419f, +0.000513f, -0.000514f},
    {+0.02025f, +0.02917f, +0.15221f, -0.000295f, -0.000062f, -0.001001f},
    {+0.06163f, +0.01180f, +0.10391f, +0.001334f, +0.000918f, -0.001226f},
    {-0.01438f, +0.02441f, +0.16363f, +0.000811f, -0.001922f, -0.001858f},
    {-0.00887f, +0.05143f, +0.10017f, +0.000917f, +0.000281f, +0.000440f},
    {+0.03169f, +0.00236f, +0.04496f, -0.000537f, +0.000027f, -0.000084f},
    {-0.00731f, +0.03425f, -0.05597f, +0.002480f, +0.000814f, +0.002283f},
    {-0.01908f, +0.01893f, +0.05431f, -0.002290f, -0.000451f, +0.000642f},
    {+0.03445f, +0.01919f, +0.00299f, -0.002911f, +0.000012f, +0.000661f},
    {-0.02591f, +0.01493f, +0.13283f, +0.000515f, +0.001244f, -0.000065f},
    {-0.00146f, +0.00666f, +0.03732f, +0.000584f, -0.000116f, -0.000072f},
    {+0.02904f, +0.00640f, +0.13848f, +0.000296f, -0.005479f, -0.000364f},
    {+0.02983f, +0.00000f, +0.08267f, +0.000925f, +0.002230f, +0.000586f},
    {-0.00785f, +0.05947f, +0.07433f, -0.000200f, +0.003423f, +0.002031f},
    {-0.02731f, +0.05694f, +0.03247f, -0.003667f, -0.000002f, +0.000008f},
    {+0.04402f, +0.02982f, +0.11510f, -0.001032f, +0.001107f, +0.000501f},
    {-0.03479f, +0.01683f, -0.00679f, +0.003202f, +0.002334f, -0.000037f},
    {-0.00214f, +0.00226f, +0.00302f, -0.001312f, -0.000127f, +0.000328f},
    {-0.02986f, +0.06030f, -0.01779f, +0.005120f, -0.001471f, +0.002669f},
    {+0.00361f, +0.00577f, +0.16561f, +0.005408f, +0.003666f, -0.001244f},
}};

inline float h_wendland_c2(float r, float radius) noexcept {
  if (r >= radius) return 0.0f;
  const float q = r / radius;
  const float u = 1.0f - q;
  const float u2 = u * u;
  return (u2 * u2) * (4.0f * q + 1.0f);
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

    // 1. Foot body & continuous midfoot-to-forefoot Dual-3D volume envelope:
    //    dorsal instep/metatarsal vault, lateral border width, malleoli, arch & heel contour!
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
      const float w_cuff = h_smooth01(0.008f * h_scale, 0.030f * h_scale, cuff_dist[i]);
      if (w_cuff <= 1e-4f) continue;
      const float ux = h_clamp01(((pid == 2u) ? (pts[i].x - fmin.x) : (fmax.x - pts[i].x)) / f_sx);
      const float uz = h_clamp01((pts[i].z - fmin.z) / f_sz);
      const float uy_m = (pts[i].y - fmin.y) / h_scale;
      const float dors_w = h_smooth01(0.16f, 0.76f, n_sc[i].y), plant_w = h_smooth01(0.05f, 0.62f, -n_sc[i].y);
      const float med_n = h_smooth01(0.20f, 0.76f, -n_sc[i].x * sx), lat_n = h_smooth01(0.20f, 0.76f, n_sc[i].x * sx);
      const float ant_n = h_smooth01(0.16f, 0.72f, n_sc[i].z), post_n = h_smooth01(0.22f, 0.78f, -n_sc[i].z);

      // Continuous midfoot-to-forefoot dorsal vault & calibrated lateral border fullness (digit_id 0..5)
      const float tarsal_dome = std::exp(-h_sqr((uz - 0.56f) / 0.195f)) * h_smooth01(0.24f, 0.42f, uz) *
                                (1.0f - h_smooth01(0.84f, 0.96f, uz)) * h_smooth01(0.010f, 0.026f, uy_m);
      const float fore_dors = std::exp(-h_sqr((uz - 0.74f) / 0.145f)) *
                              h_smooth01(0.46f, 0.60f, uz) * (1.0f - h_smooth01(0.88f, 0.97f, uz)) *
                              h_smooth01(0.009f, 0.022f, uy_m) * (0.45f + 0.55f * h_smooth01(0.18f, 0.58f, ux));
      pts[i].y += (0.0070f * tarsal_dome * (0.35f + 0.65f * dors_w) +
                   0.0044f * fore_dors * (0.42f + 0.58f * dors_w)) * w_cuff * h_scale;
      const float lat_full = h_smooth01(0.46f, 0.80f, ux) * h_smooth01(0.14f, 0.30f, uz) *
                             (1.0f - h_smooth01(0.80f, 0.95f, uz)) * (1.0f - h_smooth01(0.044f, 0.072f, uy_m));
      pts[i].x += sx * (0.0014f * lat_full * (0.40f + 0.60f * lat_n) * w_cuff * h_scale);

      if (atlas.digit_id[i] != 0u) continue;

      const float mal_m = std::exp(-h_sqr((uy_m - 0.074f) / 0.015f)) * std::exp(-h_sqr((uz - 0.27f) / 0.078f)) * med_n;
      const float mal_l = std::exp(-h_sqr((uy_m - 0.064f) / 0.013f)) * std::exp(-h_sqr((uz - 0.20f) / 0.068f)) * lat_n;
      const float ach_y = h_smooth01(0.032f, 0.052f, uy_m) * (1.0f - h_smooth01(0.082f, 0.105f, uy_m)) *
                          (1.0f - h_smooth01(0.10f, 0.24f, uz));
      const float ach_c = std::exp(-h_sqr((ux - 0.48f) / 0.14f)) * ach_y * post_n;
      const float kager = (std::exp(-h_sqr((ux - 0.20f) / 0.10f)) + std::exp(-h_sqr((ux - 0.78f) / 0.10f))) * ach_y;
      const float mid_z = h_smooth01(0.32f, 0.48f, uz) * (1.0f - h_smooth01(0.76f, 0.90f, uz));
      const float ehl = std::exp(-h_sqr((ux - 0.24f) / 0.052f));
      const float edl = std::pow(0.5f + 0.5f * std::cos((ux - 0.42f) * (2.0f * kHPi / 0.165f)), 2.5f) *
                        h_smooth01(0.32f, 0.44f, ux) * (1.0f - h_smooth01(0.74f, 0.86f, ux));
      const float d_tend = (0.00088f * ehl + 0.00048f * edl) * dors_w * mid_z * (1.0f - ger_e);
      pts[i] = h_add(pts[i], h_mul(n_sc[i], (0.0026f * mal_m + 0.0014f * mal_l - 0.0012f * ach_c -
                                             0.0014f * kager + d_tend) * w_cuff * h_scale));

      // Dual-3D calibrated anterior ankle bend
      const float ant_bend = std::exp(-h_sqr((uz - 0.34f) / 0.095f)) *
                             h_smooth01(0.030f, 0.055f, uy_m) * (1.0f - h_smooth01(0.078f, 0.102f, uy_m)) *
                             std::max(dors_w, ant_n * 0.85f);
      pts[i].y += (0.0044f * ant_bend) * w_cuff * h_scale;
      pts[i].z += (0.0044f * ant_bend) * w_cuff * h_scale;

      // Balanced athletic medial longitudinal arch vault (peaks cleanly at uz=0.35 over grounded heel/forefoot)
      const float arch_z = std::exp(-h_sqr((uz - 0.35f) / 0.120f)) * h_smooth01(0.16f, 0.26f, uz) *
                           (1.0f - h_smooth01(0.50f, 0.62f, uz));
      const float arch_med = (1.0f - h_smooth01(0.10f, 0.46f, ux)) * arch_z * (1.0f - h_smooth01(0.018f, 0.044f, uy_m));
      pts[i].y += 0.0056f * arch_med * (0.35f + 0.65f * std::max(plant_w, med_n * 0.85f)) * w_cuff * h_scale;

      // Grounded lateral plantar border + medial heel/1st-MTP + rounded calcaneus
      const float lat_sole = h_smooth01(0.54f, 0.82f, ux) * h_smooth01(0.18f, 0.30f, uz) *
                             (1.0f - h_smooth01(0.68f, 0.80f, uz)) * (1.0f - h_smooth01(0.006f, 0.022f, uy_m));
      pts[i].y -= 0.0022f * lat_sole * (0.45f + 0.55f * plant_w) * w_cuff * h_scale;
      const float bun_w = std::exp(-h_sqr((uz - 0.69f) / 0.11f)) * (1.0f - h_smooth01(0.08f, 0.28f, ux)) * (1.0f - ger_e);
      pts[i].x += sx * (0.0020f * bun_w * (0.35f + 0.65f * med_n) * w_cuff * h_scale);
      const float med_heel = (1.0f - h_smooth01(0.24f, 0.44f, uz)) * (1.0f - h_smooth01(0.24f, 0.52f, ux)) *
                             (1.0f - h_smooth01(0.060f, 0.095f, uy_m));
      pts[i].x -= sx * (0.0034f * med_heel * (0.40f + 0.60f * med_n) * w_cuff * h_scale);
      const float heel_w = (1.0f - h_smooth01(0.12f, 0.30f, uz)) * (1.0f - h_smooth01(0.048f, 0.078f, uy_m));
      pts[i].x += sx * (0.0018f * lat_n - 0.0016f * med_n) * heel_w * w_cuff * h_scale;
      pts[i].z -= 0.0114f * heel_w * w_cuff * h_scale;
    }

    // 2. Authentic athletic 5-toe Egyptian/Roman cascade with anatomical human web depth & grounded pads
    constexpr float kToeSlimX[5]  = {0.96f, 0.96f, 0.97f, 0.97f, 0.97f};
    constexpr float kToeNestle[5] = {+0.0014f, +0.0002f, -0.0012f, -0.0018f, -0.0022f};
    constexpr float kToeLenAdd[5] = {+0.0024f, -0.0012f, +0.0004f, +0.0016f, +0.0036f};
    constexpr float kToeSetDeg[5] = {2.4f, 3.0f, 3.2f, 3.0f, 2.8f};
    // MakeHuman carves interdigital toe webs 10-18 mm too deep into the metatarsals (especially 4th/5th);
    // advance the proximal web canyon smoothly forward to real anatomical human toe-web depth while
    // preserving 5 distinct crisp toes and 0 flipped triangles!
    constexpr float kWebAdvZ[5]   = {0.0065f, 0.0085f, 0.0110f, 0.0145f, 0.0175f};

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
        const float ut = h_clamp01((pts[i].z - tz0) / tlen), wt = h_smooth01(0.08f, 0.88f, ut);
        // Keep proximal interdigital web full (ut < 0.45) and taper gracefully only on distal phalanx
        const float sl = 1.0f - (1.0f - kToeSlimX[di]) * youth_w * h_smooth01(0.42f, 0.92f, ut);
        pts[i].x = txc + (pts[i].x - txc) * sl + sx * (kToeNestle[di] * wt * h_scale);
        pts[i].z += kToeLenAdd[di] * wt * h_scale;
        // Advance overly deep proximal interdigital web walls forward along the toe axis smoothly
        const float is_inter = (d == 1u) ? h_smooth01(0.25f, 0.78f, n_sc[i].x * sx)
                             : (d == 5u) ? h_smooth01(0.25f, 0.78f, -n_sc[i].x * sx)
                                         : h_smooth01(0.25f, 0.78f, std::fabs(n_sc[i].x));
        if (ut < 0.62f && is_inter > 1e-4f) {
          const float web_w = (1.0f - h_smooth01(0.04f, 0.62f, ut)) * is_inter *
                              (1.0f - 0.65f * h_smooth01(0.45f, 0.85f, std::fabs(n_sc[i].y)));
          pts[i].z += kWebAdvZ[di] * web_w * h_scale;
          pts[i].y += 0.0022f * web_w * h_scale;
        }
        pts[i] = h_rot(pts[i], tpiv, V{1.0f, 0.0f, 0.0f}, set_rad * h_smooth01(0.08f, 0.88f, ut));
        if (atlas.vertex_mat[i] != k_nail_mat) {
          if (n_sc[i].y < -0.10f && ut > 0.35f) {
            const float pad_t = std::sin(h_clamp01((ut - 0.35f) / 0.65f) * kHPi) * h_smooth01(-0.10f, -0.62f, n_sc[i].y);
            pts[i].y -= 0.0008f * pad_t * h_scale;
          }
          if (n_sc[i].y > 0.25f) {
            pts[i].y += 0.0022f * (1.0f - 0.55f * h_smooth01(0.45f, 0.95f, ut)) * h_smooth01(0.25f, 0.78f, n_sc[i].y) * h_scale;
          }
          if (ut > 0.70f && n_sc[i].z > 0.25f) {
            const float tip_p = h_smooth01(0.70f, 0.96f, ut) * h_smooth01(0.25f, 0.78f, n_sc[i].z);
            pts[i].z += ((d == 1u) ? 0.0008f : 0.0009f) * tip_p * h_scale;
          }
        }
      }
    }

    // 3. Cuff-locked natural outward foot yaw (+10.3 deg) & BODY_3D sagittal alignment
    const float yaw_rad = sx * (10.3f * kHDeg2Rad);
    constexpr float kFootSeatZ = -0.0014f;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      const float w_cuff = h_smooth01(0.010f * h_scale, 0.036f * h_scale, cuff_dist[i]);
      if (w_cuff > 1e-4f) {
        const float uz = h_clamp01((pts[i].z - fmin.z) / f_sz);
        const float uy_m = (pts[i].y - fmin.y) / h_scale;
        const float w_seat = w_cuff * (1.0f - h_smooth01(0.048f, 0.082f, uy_m));
        pts[i].z += kFootSeatZ * w_seat * h_scale;
        const float w_yaw = w_cuff * h_smooth01(0.10f, 0.44f, uz);
        if (w_yaw > 1e-4f) pts[i] = h_rot(pts[i], cuff_ctr, V{0.0f, 1.0f, 0.0f}, yaw_rad * w_yaw);
      }
      if (pts[i].y < 0.0006f * h_scale) pts[i].y = 0.0006f * h_scale;
    }

    // 3b. Regularized 2-tier bilaterally symmetric Wendland-C2 BODY_3D foot refinement
    //     (0.0000 mm on ankle cuff, smooth C2 surface lock on heel/instep/arch/dorsum/toes,
    //      0 flipped triangles, floor-grounded y >= 0.6 mm, scaled smoothly across age!).
    {
      float fmin_y_post = 1e9f;
      V c_sum_post{0.0f, 0.0f, 0.0f};
      size_t c_cnt_post = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid) continue;
        fmin_y_post = std::min(fmin_y_post, pts[i].y);
        if (is_cuff_v[i]) { c_sum_post = h_add(c_sum_post, pts[i]); ++c_cnt_post; }
      }
      if (c_cnt_post > 0u) {
        const V c_ctr_post = h_mul(c_sum_post, 1.0f / static_cast<float>(c_cnt_post));
        const float rbf_amp = 0.45f + 0.55f * youth_w;
        const float inv_hs = 1.0f / std::max(0.5f, h_scale);
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
          const float wc = h_smooth01(0.006f * h_scale, 0.026f * h_scale, cuff_dist[i]) * rbf_amp;
          if (wc <= 1e-4f) continue;
          const float lx = (pts[i].x - c_ctr_post.x) * sx * inv_hs;
          const float ly = (pts[i].y - fmin_y_post) * inv_hs;
          const float lz = (pts[i].z - c_ctr_post.z) * inv_hs;
          float dx_loc = 0.0f, dy_loc = 0.0f, dz_loc = 0.0f;
          for (const auto& a : kFootCoarseAnchors) {
            const float d = std::sqrt(h_sqr(lx - a.ax) + h_sqr(ly - a.ay) + h_sqr(lz - a.az));
            const float phi = h_wendland_c2(d, kFootCoarseR);
            if (phi > 0.0f) { dx_loc += phi * a.wx; dy_loc += phi * a.wy; dz_loc += phi * a.wz; }
          }
          for (const auto& a : kFootFineAnchors) {
            const float d = std::sqrt(h_sqr(lx - a.ax) + h_sqr(ly - a.ay) + h_sqr(lz - a.az));
            const float phi = h_wendland_c2(d, kFootFineR);
            if (phi > 0.0f) { dx_loc += phi * a.wx; dy_loc += phi * a.wy; dz_loc += phi * a.wz; }
          }
          pts[i].x += dx_loc * sx * wc * h_scale;
          pts[i].y += dy_loc * wc * h_scale;
          pts[i].z += dz_loc * wc * h_scale;
          if (pts[i].y < 0.0006f * h_scale) pts[i].y = 0.0006f * h_scale;
        }
      }
    }

    // 3c. Subtle youthful Achilles-to-malleolus recess & soft medial plantar arch definition
    //     (strictly cuff-locked, floor-grounded y >= 0.6 mm, 0.000 mm drift on 90y geriatric feet).
    if (youth_w > 0.01f) {
      const auto n_micro = h_compute_normals(pts, atlas.indices);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || is_cuff_v[i] || atlas.digit_id[i] != 0u) continue;
        const float w_cuff = h_smooth01(0.012f * h_scale, 0.034f * h_scale, cuff_dist[i]);
        if (w_cuff <= 1e-4f) continue;
        const float ux = h_clamp01(((pid == 2u) ? (pts[i].x - fmin.x) : (fmax.x - pts[i].x)) / f_sx);
        const float uz = h_clamp01((pts[i].z - fmin.z) / f_sz);
        const float uy_m = (pts[i].y - fmin.y) / h_scale;
        const float dors_w = h_smooth01(0.16f, 0.76f, n_micro[i].y);
        const float plant_w = h_smooth01(0.05f, 0.62f, -n_micro[i].y);
        const float med_n = h_smooth01(0.20f, 0.76f, -n_micro[i].x * sx);
        const float lat_n = h_smooth01(0.20f, 0.76f, n_micro[i].x * sx);
        const float post_n = h_smooth01(0.22f, 0.78f, -n_micro[i].z);
        // Gentle retro-malleolar & Kager/paratenon recess framing Achilles cord & malleoli
        const float retro_z = h_smooth01(0.024f, 0.046f, uy_m) * (1.0f - h_smooth01(0.078f, 0.102f, uy_m)) *
                              (1.0f - h_smooth01(0.10f, 0.24f, uz));
        const float ach_cord = std::exp(-h_sqr((ux - 0.48f) / 0.10f)) * retro_z * post_n;
        const float retro_rec = (std::exp(-h_sqr((ux - 0.22f) / 0.075f)) + std::exp(-h_sqr((ux - 0.76f) / 0.075f))) *
                                retro_z * (0.35f + 0.65f * std::max(post_n, 0.65f * std::max(med_n, lat_n)));
        const float mal_apex = (std::exp(-h_sqr((uy_m - 0.073f) / 0.011f)) * std::exp(-h_sqr((uz - 0.27f) / 0.055f)) * med_n +
                                std::exp(-h_sqr((uy_m - 0.064f) / 0.010f)) * std::exp(-h_sqr((uz - 0.20f) / 0.050f)) * lat_n);
        const float ank_rec = h_smooth01(0.032f, 0.056f, uy_m) * (1.0f - h_smooth01(0.090f, 0.118f, uy_m)) *
                              std::max(0.0f, 1.0f - mal_apex * 1.25f) * std::max(med_n, lat_n);
        // Soft medial plantar arch lift + subtle plantar midfoot concavity over grounded lateral border
        const float arch_z = std::exp(-h_sqr((uz - 0.36f) / 0.115f)) * h_smooth01(0.16f, 0.27f, uz) *
                             (1.0f - h_smooth01(0.52f, 0.63f, uz));
        const float arch_med = (1.0f - h_smooth01(0.08f, 0.42f, ux)) * arch_z * (1.0f - h_smooth01(0.020f, 0.048f, uy_m));
        const float sole_d = 0.00046f * retro_rec * med_n * med_n -
                             0.00034f * retro_rec * lat_n * lat_n +
                             0.00024f * ach_cord - 0.00020f * ank_rec -
                             0.00038f * arch_med * plant_w +
                             0.00048f * arch_med * h_smooth01(0.18f, 0.55f, -n_micro[i].x * sx) * plant_w;
        // Smooth dorsal toe PIP contour & soft plantar pad cushion
        const float d_n = (0.00036f * sole_d * dors_w + sole_d * (1.0f - dors_w) * 0.72f) * w_cuff * youth_w;
        if (std::fabs(d_n) > 1e-6f) {
          const V q = h_add(pts[i], h_mul(n_micro[i], d_n * h_scale));
          if (h_finite(q)) pts[i] = q;
        }
        if (pts[i].y < 0.0006f * h_scale) pts[i].y = 0.0006f * h_scale;
      }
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

/// General adult smooth resting hand articulation (graph-diffused thumb thenar eminence,
/// multi-digit interdigital web weights, continuous PIP/DIP flexion, and fold-free guard).
template <typename V>
inline void pose_generic_adult_hands_smooth(
    const ExtremityAtlas& atlas, std::vector<V>& pts, const std::vector<uint8_t>& is_cuff_v,
    const std::vector<uint8_t>& is_nail_rim, const std::vector<float>& cuff_dist,
    float h_scale, float fem_youth, float ger_e, float curl,
    bool preserve_morph_topology, bool is_hannah_3d, uint8_t k_nail_mat) {
  const size_t nv = pts.size();
  const float adduct_scale = preserve_morph_topology ? 0.55f : 1.0f;

  for (uint8_t pid = 0u; pid <= 1u; ++pid) {
    const float sx = (pid == 0u) ? 1.0f : -1.0f;
    const V curl_axis = h_norm(V{0.0f, 0.0f, -sx});
    const V adduct_axis{1.0f, 0.0f, 0.0f};
    const auto adj = h_build_part_adj(atlas, nv, pid);

    std::vector<float> w_thumb;
    std::array<std::vector<float>, 4> w_dig;
    h_compute_hand_digit_blend_weights(atlas, pts, adj, is_cuff_v, cuff_dist, pid, h_scale, w_thumb, w_dig);

    // 1. Sleek feminine MCP knuckle-row breadth (smoothly feathered across palm & webs)
    if (!preserve_morph_topology && fem_youth > 0.01f) {
      float pz0 = 1e9f, pz1 = -1e9f, py_lo = 1e9f, py_hi = -1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] == pid && atlas.digit_id[i] == 0u) {
          pz0 = std::min(pz0, pts[i].z); pz1 = std::max(pz1, pts[i].z);
          py_lo = std::min(py_lo, pts[i].y); py_hi = std::max(py_hi, pts[i].y);
        }
      }
      const float pm_cz = 0.5f * (pz0 + pz1), pm_sy = std::max(0.03f, py_hi - py_lo);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || is_cuff_v[i] || atlas.digit_id[i] == 1u) continue;
        const float w_fsum = h_clamp01(w_dig[0][i] + w_dig[1][i] + w_dig[2][i] + w_dig[3][i]);
        const float w_p = h_smooth01(0.45f, 0.96f, h_clamp01((py_hi - pts[i].y) / pm_sy)) *
                          h_smooth01(0.020f * h_scale, 0.048f * h_scale, cuff_dist[i]);
        const float sz_c = (0.048f * w_p + 0.056f * w_fsum) * fem_youth;
        if (sz_c > 1e-4f) pts[i].z = pm_cz + (pts[i].z - pm_cz) * (1.0f - sz_c);
      }
    }

    // 2. Smooth graph-diffused thumb adduction & natural soft opposition (zero 1st-web inversion!)
    V t_piv{};
    float t1_ymax = -1e9f;
    if (h_phal_centroid(atlas, pts, pid, 1u, 1u, t_piv, &t1_ymax) > 0u) {
      t_piv.y = 0.55f * t_piv.y + 0.45f * t1_ymax;
      const float th_add = (is_hannah_3d ? 22.0f : 25.0f) * kHDeg2Rad * adduct_scale;
      const float th_opp = (is_hannah_3d ? 4.0f : 10.0f) * kHDeg2Rad * std::max(curl, 0.45f);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
        const float wt = w_thumb[i];
        if (wt <= 1e-4f) continue;
        pts[i] = h_rot(pts[i], t_piv, adduct_axis, th_add * wt);
        pts[i] = h_rot(pts[i], t_piv, curl_axis, th_opp * wt);
      }
      if (!preserve_morph_topology) {
        h_apply_thumb_ip_flex(atlas, pts, pid, curl_axis, 7.5f * kHDeg2Rad * curl, h_scale, k_nail_mat);
      }
    }

    // 3. Smooth multi-digit MCP adduction/flexion + continuous PIP/DIP flexion cascade (digits 2..5)
    constexpr float kAdductDeg[4] = {18.0f, 2.2f, -11.5f, -21.5f};
    std::array<V, 4> mcp_pivs{};
    std::array<bool, 4> mcp_ok{false, false, false, false};
    for (uint8_t d = 2u; d <= 5u; ++d) {
      const size_t di = static_cast<size_t>(d - 2u);
      float p1_ymax = -1e9f;
      if (h_phal_centroid(atlas, pts, pid, d, 1u, mcp_pivs[di], &p1_ymax) > 0u) {
        mcp_pivs[di].y = p1_ymax - 0.0045f * h_scale;
        mcp_ok[di] = true;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
      V p_orig = pts[i], p_acc{0.0f, 0.0f, 0.0f};
      float w_tot = 0.0f;
      for (size_t di = 0u; di < 4u; ++di) {
        const float wd = w_dig[di][i];
        if (!mcp_ok[di] || wd <= 1e-4f) continue;
        const float dig_g = 0.78f + 0.13f * static_cast<float>(di);
        const float mcp_r = curl * dig_g * (is_hannah_3d ? 15.5f : 12.0f) * kHDeg2Rad;
        const float add_r = (kAdductDeg[di] * kHDeg2Rad) * adduct_scale;
        V q = h_rot(p_orig, mcp_pivs[di], adduct_axis, add_r * wd);
        q = h_rot(q, mcp_pivs[di], curl_axis, mcp_r * wd);
        const uint8_t d = static_cast<uint8_t>(di + 2u);
        const float clino_sgn = ((d + pid) % 2u == 0u) ? 1.0f : -0.75f;
        const float clino_r = preserve_morph_topology ? 0.0f : (3.0f * kHDeg2Rad * ger_e * clino_sgn);
        if (atlas.phal_id[i] >= 2u && std::fabs(clino_r) > 1e-4f) {
          const float cw = (atlas.phal_id[i] == 3u) ? 1.0f : 0.35f;
          q = h_rot(q, mcp_pivs[di], adduct_axis, clino_r * cw * wd);
        }
        p_acc = h_add(p_acc, h_mul(q, wd));
        w_tot += wd;
      }
      if (w_tot > 1e-4f) {
        const float mix = h_clamp01(w_tot);
        const V q_bl = h_mul(p_acc, 1.0f / w_tot);
        pts[i] = h_add(h_mul(p_orig, 1.0f - mix), h_mul(q_bl, mix));
      }
    }
    for (uint8_t d = 2u; d <= 5u; ++d) {
      const float dig_g = 0.78f + 0.13f * static_cast<float>(d - 2u);
      const float pip_r = curl * dig_g * (is_hannah_3d ? 28.0f : 19.5f) * kHDeg2Rad;
      const float dip_r = pip_r * 0.67f;  // Landsmeer FDP resting coupling
      h_apply_continuous_pip_dip_flex(atlas, pts, pid, d, curl_axis, pip_r, dip_r, h_scale, k_nail_mat);
    }

    // 4. Cuff-locked progressive resting drape on morph-mode Hannah + universal fold-free crease guard!
    if (!preserve_morph_topology && is_hannah_3d) {
      V wr_sum{0.0f, 0.0f, 0.0f}; size_t wr_cnt = 0u; float y_hi_p = -1e9f, y_lo_p = 1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid) continue;
        if (is_cuff_v[i]) { wr_sum = h_add(wr_sum, pts[i]); ++wr_cnt; }
        if (atlas.digit_id[i] == 0u) { y_hi_p = std::max(y_hi_p, pts[i].y); y_lo_p = std::min(y_lo_p, pts[i].y); }
      }
      if (wr_cnt > 0u) {
        const V wr_ctr = h_mul(wr_sum, 1.0f / static_cast<float>(wr_cnt));
        const float sy_p = std::max(0.03f, y_hi_p - y_lo_p);
        const float pitch_r = -6.0f * kHDeg2Rad, pron_r = (-sx) * (10.5f * kHDeg2Rad);
        for (size_t i = 0u; i < nv; ++i) {
          if (atlas.part_id[i] != pid || is_cuff_v[i]) continue;
          const float w_pr = h_smooth01(0.012f * h_scale, 0.060f * h_scale, cuff_dist[i]) *
                             h_smooth01(0.18f, 0.78f, h_clamp01((y_hi_p - pts[i].y) / sy_p));
          if (w_pr > 1e-4f) {
            pts[i] = h_rot(pts[i], wr_ctr, V{1.0f, 0.0f, 0.0f}, pitch_r * w_pr);
            pts[i] = h_rot(pts[i], wr_ctr, V{0.0f, 1.0f, 0.0f}, pron_r * w_pr);
          }
        }
      }
    }
    h_unfold_hand_creases(atlas, pts, adj, is_cuff_v, is_nail_rim, pid, k_nail_mat, 14);
  }
}

/// Computes C2 harmonic wrist-to-forearm skinning weights across BOTH the distal 60% of the forearm
/// (`live_limbs` + synchronized `live_sat_limbs`) AND `Skin_Hands` (`pid <= 1`), guaranteeing exact
/// 0.000 weight mismatch across the welded wrist cuff seam and zero candy-wrapper pinching!
template <typename V, typename MeshT>
inline void refine_wrist_forearm_skinning_weights(
    const ExtremityAtlas& atlas, const std::vector<V>& pts,
    const std::vector<uint8_t>& is_cuff_v, const std::vector<float>& cuff_dist,
    float h_scale, MeshT* live_limbs, MeshT* live_sat_limbs,
    std::vector<uint8_t>& cuff_jid_a, std::vector<uint8_t>& cuff_jid_b,
    std::vector<float>& cuff_jw_a, std::vector<uint8_t>& has_cuff_j) {
  const size_t nv = pts.size();
  const bool limb_ok = (live_limbs != nullptr &&
                        live_limbs->positions.size() >= 96u &&
                        live_limbs->vertex_joint_id.size() == live_limbs->positions.size() / 3u &&
                        live_limbs->vertex_joint_id_b.size() == live_limbs->positions.size() / 3u &&
                        live_limbs->vertex_joint_w_a.size() == live_limbs->positions.size() / 3u);
  const bool sat_ok = (limb_ok && live_sat_limbs != nullptr &&
                       live_sat_limbs->positions.size() == live_limbs->positions.size() &&
                       live_sat_limbs->vertex_joint_id.size() == live_limbs->vertex_joint_id.size() &&
                       live_sat_limbs->vertex_joint_id_b.size() == live_limbs->vertex_joint_id_b.size() &&
                       live_sat_limbs->vertex_joint_w_a.size() == live_limbs->vertex_joint_w_a.size());

  for (uint8_t pid = 0u; pid <= 1u; ++pid) {
    const uint8_t j_fore = (pid == 0u) ? 10u : 11u;
    const uint8_t j_hand = (pid == 0u) ? 12u : 13u;
    const float sx = (pid == 0u) ? 1.0f : -1.0f;

    V cuff_ctr{0.0f, 0.0f, 0.0f}, palm_ctr{0.0f, 0.0f, 0.0f};
    size_t cc = 0u, pc = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      if (is_cuff_v[i]) { cuff_ctr = h_add(cuff_ctr, pts[i]); ++cc; }
      else if (atlas.digit_id[i] == 0u) { palm_ctr = h_add(palm_ctr, pts[i]); ++pc; }
    }
    if (cc == 0u) continue;
    cuff_ctr = h_mul(cuff_ctr, 1.0f / static_cast<float>(cc));
    V up_ax = (pc > 0u) ? h_norm(h_sub(cuff_ctr, h_mul(palm_ctr, 1.0f / static_cast<float>(pc)))) : V{0.0f, 1.0f, 0.0f};

    // Seam hand-weight at the wrist cuff: 0.44 when seamlessly shared across forearm + palm, 0.34 standalone.
    float w_cuff_hand = limb_ok ? 0.44f : 0.34f;

    // 1. Progressive distal-60% forearm roll/wrist blend on `Skin_IntegumentLimbs` (+ synchronized SAT):
    if (limb_ok) {
      const size_t lnv = live_limbs->positions.size() / 3u;
      V fore_prox_sum{0.0f, 0.0f, 0.0f};
      size_t fore_prox_cnt = 0u;
      float max_s_fore = 0.0f;
      for (size_t j = 0u; j < lnv; ++j) {
        const uint8_t ja = live_limbs->vertex_joint_id[j], jb = live_limbs->vertex_joint_id_b[j];
        if (ja != j_fore && jb != j_fore && ja != j_hand && jb != j_hand) continue;
        const V lp{live_limbs->positions[j * 3u], live_limbs->positions[j * 3u + 1u], live_limbs->positions[j * 3u + 2u]};
        if (lp.x * sx < 0.04f * h_scale) continue;
        const float d = h_len(h_sub(lp, cuff_ctr));
        if (d > 0.055f * h_scale && d < 0.220f * h_scale) {
          fore_prox_sum = h_add(fore_prox_sum, lp);
          ++fore_prox_cnt;
        }
        const float sp = h_dot(h_sub(lp, cuff_ctr), up_ax);
        if (sp > max_s_fore && d < 0.34f * h_scale) max_s_fore = sp;
      }
      if (fore_prox_cnt >= 10u) {
        up_ax = h_norm(h_sub(h_mul(fore_prox_sum, 1.0f / static_cast<float>(fore_prox_cnt)), cuff_ctr));
      }
      const float fore_len = std::clamp(max_s_fore, 0.20f * h_scale, 0.30f * h_scale);
      const float distal_60_span = 0.60f * fore_len;  // Progressive roll/wrist distribution along distal 60% of forearm!

      for (size_t j = 0u; j < lnv; ++j) {
        const uint8_t ja = live_limbs->vertex_joint_id[j], jb = live_limbs->vertex_joint_id_b[j];
        const bool is_fore_hand = ((ja == j_fore || ja == j_hand) && (jb == j_fore || jb == j_hand));
        if (!is_fore_hand) continue;
        const V lp{live_limbs->positions[j * 3u], live_limbs->positions[j * 3u + 1u], live_limbs->positions[j * 3u + 2u]};
        if (lp.x * sx < 0.04f * h_scale) continue;
        const V rel = h_sub(lp, cuff_ctr);
        const float s_prox = h_dot(rel, up_ax);
        const float rad_d = h_len(h_sub(rel, h_mul(up_ax, s_prox)));
        if (s_prox < -0.025f * h_scale || s_prox > distal_60_span || rad_d > 0.085f * h_scale) continue;
        // C2 quintic progressive ramp: 0.00 at 60% forearm -> 0.06 at 30% -> 0.22 at 14% -> w_cuff_hand (0.44) at wrist!
        const float u = 1.0f - h_clamp01(s_prox / std::max(0.05f, distal_60_span));
        const float q5 = u * u * u * (10.0f - 15.0f * u + 6.0f * u * u);
        const float w_h = w_cuff_hand * std::pow(q5, 1.35f);
        live_limbs->vertex_joint_id[j] = j_fore;
        live_limbs->vertex_joint_id_b[j] = j_hand;
        live_limbs->vertex_joint_w_a[j] = 1.0f - w_h;
        if (sat_ok) {
          live_sat_limbs->vertex_joint_id[j] = j_fore;
          live_sat_limbs->vertex_joint_id_b[j] = j_hand;
          live_sat_limbs->vertex_joint_w_a[j] = 1.0f - w_h;
        }
      }
    }

    // 2. Geodesic harmonic wrist-to-palm blend field on `Skin_Hands` (`w_cuff_hand` at cuff -> `1.00` by 68 mm MCP edge):
    const auto adj = h_build_part_adj(atlas, nv, pid);
    const float carpal_span = 0.068f * h_scale;
    std::vector<uint8_t> pin_w(nv, 0u);
    std::vector<float> init_w(nv, 1.0f);
    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      if (is_cuff_v[i]) {
        pin_w[i] = 1u; init_w[i] = 0.0f;
      } else if (atlas.digit_id[i] >= 2u || (atlas.digit_id[i] == 1u && atlas.phal_id[i] >= 2u) ||
                 cuff_dist[i] >= carpal_span) {
        pin_w[i] = 2u; init_w[i] = 1.0f;
      } else {
        init_w[i] = h_smooth01(0.0f, carpal_span, cuff_dist[i]);
      }
    }
    const std::vector<float> u_carpal =
        h_diffuse_part_field(atlas, pts, adj, pid, pin_w, std::move(init_w), 0.005f * h_scale, 64);

    for (size_t i = 0u; i < nv; ++i) {
      if (atlas.part_id[i] != pid) continue;
      const float wh = h_clamp01(w_cuff_hand + (1.0f - w_cuff_hand) * u_carpal[i]);
      cuff_jid_a[i] = j_hand;
      cuff_jid_b[i] = j_fore;
      cuff_jw_a[i] = wh;
      has_cuff_j[i] = 1u;
    }
  }
}

}  // namespace bs::anatomy::extremity_detail
