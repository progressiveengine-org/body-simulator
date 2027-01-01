// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photo-Calibrated 90y Geriatric Skeletonized Hands, Feet & Senile Nail Morphology (`bs_anatomy`, C++26).
 * Strictly 0.0000 mm no-op for `age_years <= 35.0`, strictly 0.0000 mm locked on all wrist/ankle cuff loops,
 * and 100% `morph=1, rig=1` topology invariant.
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

inline constexpr float kGerPi = 3.14159265358979323846f;
inline constexpr float kGerDeg2Rad = kGerPi / 180.0f;

inline float g_clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float g_sqr(float v) noexcept { return v * v; }
inline float g_smooth01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : g_clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

template <typename V> inline V g_add(const V& a, const V& b) noexcept { return V{a.x + b.x, a.y + b.y, a.z + b.z}; }
template <typename V> inline V g_sub(const V& a, const V& b) noexcept { return V{a.x - b.x, a.y - b.y, a.z - b.z}; }
template <typename V> inline V g_mul(const V& a, float s) noexcept { return V{a.x * s, a.y * s, a.z * s}; }
template <typename V> inline float g_dot(const V& a, const V& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <typename V> inline V g_cross(const V& a, const V& b) noexcept {
  return V{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <typename V> inline float g_len(const V& a) noexcept { return std::sqrt(std::max(0.0f, g_dot(a, a))); }
template <typename V> inline V g_norm(const V& a) noexcept {
  const float l = g_len(a);
  return (l > 1e-7f) ? g_mul(a, 1.0f / l) : V{0.0f, 1.0f, 0.0f};
}
template <typename V> inline V g_rot(const V& p, const V& piv, const V& ax, float rad) noexcept {
  const V d = g_sub(p, piv);
  const float c = std::cos(rad), s = std::sin(rad);
  return g_add(g_add(g_add(piv, g_mul(d, c)), g_mul(g_cross(ax, d), s)), g_mul(ax, g_dot(ax, d) * (1.0f - c)));
}
template <typename V> inline bool g_finite(const V& p) noexcept {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

template <typename V>
inline std::vector<V> g_compute_normals(const std::vector<V>& pts, const std::vector<uint32_t>& idx) {
  const size_t nv = pts.size();
  std::vector<V> nrm(nv, V{0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < idx.size(); t += 3u) {
    const uint32_t a = idx[t], b = idx[t + 1u], c = idx[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V fn = g_cross(g_sub(pts[b], pts[a]), g_sub(pts[c], pts[a]));
    nrm[a] = g_add(nrm[a], fn); nrm[b] = g_add(nrm[b], fn); nrm[c] = g_add(nrm[c], fn);
  }
  for (size_t i = 0u; i < nv; ++i) nrm[i] = g_norm(nrm[i]);
  return nrm;
}

/// Applies photo-calibrated 90y skeletonized hand, foot & senile keratin nail relief onto `pts`.
/// Returns an additional resting senile finger-curl target in `[0..0.66]` (0.0 for `age <= 35`).
template <typename Vec3>
inline float apply_geriatric_90y_extremities(
    const ExtremityAtlas& atlas, std::vector<Vec3>& pts, const std::vector<uint8_t>& is_cuff_v,
    const std::vector<float>& cuff_dist, float age_f, float h_scale,
    bool preserve_morph_topology, uint8_t k_nail_mat) {
  // Strictly zero effect for all adults <= 35y (22y Hannah, Lukas, Kira, Sabine 100.000% untouched!)
  if (age_f <= 35.0f) return 0.0f;
  const float sen_90 = std::pow(g_clamp01(g_smooth01(35.0f, 88.0f, age_f)), 2.05f);
  if (sen_90 < 1e-4f) return 0.0f;

  const size_t nv = pts.size();
  if (nv == 0u || is_cuff_v.size() != nv || cuff_dist.size() != nv) return 0.0f;
  const auto nrm = g_compute_normals(pts, atlas.indices);

  std::array<Vec3, 4> pmin{}, pmax{};
  for (size_t k = 0u; k < 4u; ++k) { pmin[k] = Vec3{1e9f, 1e9f, 1e9f}; pmax[k] = Vec3{-1e9f, -1e9f, -1e9f}; }
  for (size_t i = 0u; i < nv; ++i) {
    const uint8_t pid = std::min<uint8_t>(atlas.part_id[i], 3u);
    if (atlas.digit_id[i] == 0u) {
      pmin[pid].x = std::min(pmin[pid].x, pts[i].x); pmax[pid].x = std::max(pmax[pid].x, pts[i].x);
      pmin[pid].y = std::min(pmin[pid].y, pts[i].y); pmax[pid].y = std::max(pmax[pid].y, pts[i].y);
      pmin[pid].z = std::min(pmin[pid].z, pts[i].z); pmax[pid].z = std::max(pmax[pid].z, pts[i].z);
    }
  }

  // 1. Skeletonized Dorsal/Palmar Hands & Dorsal/Plantar Feet (strictly 0.000 mm on wrist/ankle cuffs!)
  for (size_t i = 0u; i < nv; ++i) {
    if (is_cuff_v[i] || atlas.digit_id[i] != 0u) continue;
    const uint8_t pid = std::min<uint8_t>(atlas.part_id[i], 3u);
    const bool is_hand = (pid <= 1u), is_left = (pid == 0u || pid == 2u);
    const float w_cuff = is_hand ? g_smooth01(0.020f * h_scale, 0.052f * h_scale, cuff_dist[i])
                                 : g_smooth01(0.020f * h_scale, 0.056f * h_scale, cuff_dist[i]);
    if (w_cuff < 1e-4f) continue;

    const float sx = is_left ? 1.0f : -1.0f;

    if (is_hand) {
      const float sy = std::max(0.03f, pmax[pid].y - pmin[pid].y), sz = std::max(0.03f, pmax[pid].z - pmin[pid].z);
      const float uy = g_clamp01((pmax[pid].y - pts[i].y) / sy), uz = g_clamp01((pts[i].z - pmin[pid].z) / sz);
      const float dors_w = g_smooth01(0.22f, 0.78f, nrm[i].x * sx), palm_w = g_smooth01(0.24f, 0.78f, -nrm[i].x * sx);
      const float body_y = g_smooth01(0.18f, 0.36f, uy) * (1.0f - g_smooth01(0.84f, 0.98f, uy));

      if (dors_w > 0.01f && body_y > 0.01f) {
        // 4 taut converging dorsal Extensor Digitorum tendon rays + deep intermetacarpal & 1st DI hollows (#00/#21)
        constexpr float kWristUz[4] = {0.36f, 0.45f, 0.54f, 0.63f};
        constexpr float kMcpUz[4] = {0.19f, 0.39f, 0.59f, 0.79f};
        float tend_max = 0.0f;
        for (int k = 0; k < 4; ++k) {
          tend_max = std::max(tend_max, std::exp(-g_sqr((uz - (kWristUz[k] + (kMcpUz[k] - kWristUz[k]) * uy)) / 0.032f)));
        }
        const float span_t = g_smooth01(0.14f, 0.24f, uz) * (1.0f - g_smooth01(0.76f, 0.86f, uz));
        const float gutter = (1.0f - tend_max) * span_t * (1.0f - g_smooth01(0.74f, 0.90f, uy));
        const float fdi_hollow = std::exp(-g_sqr((uz - 0.82f) / 0.095f)) * std::exp(-g_sqr((uy - 0.56f) / 0.22f));
        const float vph = is_left ? 0.35f : 1.95f;
        const float vp1 = (uz - (0.31f + 0.13f * std::sin(uy * 8.4f + vph))) / 0.030f;
        const float vp2 = (uz - (0.64f - 0.11f * std::cos(uy * 7.1f - vph))) / 0.029f;
        const float va = (uy - (0.54f + 0.09f * std::sin(uz * 9.0f + vph))) / 0.034f;
        const float va_m = g_smooth01(0.18f, 0.32f, uz) * (1.0f - g_smooth01(0.68f, 0.82f, uz));
        const float vein_r = std::max({std::exp(-vp1 * vp1), std::exp(-vp2 * vp2), 0.92f * std::exp(-va * va) * va_m});
        const float mcp_cr = std::exp(-g_sqr((uy - 0.86f) / 0.10f)) * std::pow(g_clamp01(0.5f + 0.5f * std::sin(uy * 78.0f + vph)), 1.4f);
        const float mcp_hd = std::exp(-g_sqr((uy - 0.90f) / 0.075f)) * tend_max;
        // Subtle aged ulnar-styloid bony prominence & thinned dorsal subcutaneous pad (strictly cuff-guarded via w_cuff!)
        const float ulnar_st = std::exp(-g_sqr((uy - 0.22f) / 0.095f)) * std::exp(-g_sqr((uz - 0.18f) / 0.11f));
        const float disp = (0.00195f * tend_max - 0.00245f * gutter - 0.00265f * fdi_hollow +
                            0.00155f * vein_r + 0.00155f * mcp_hd + 0.00095f * ulnar_st +
                            0.00046f * mcp_cr - 0.00042f) * dors_w * body_y * w_cuff * sen_90 * h_scale;
        const Vec3 q = g_add(pts[i], g_mul(nrm[i], disp));
        if (g_finite(q)) pts[i] = q;
      }
      if (palm_w > 0.02f && body_y > 0.02f) {
        const Vec3 q = g_add(pts[i], g_mul(nrm[i], -0.00135f * palm_w * body_y * w_cuff * sen_90 * h_scale));
        if (g_finite(q)) pts[i] = q;
      }
    } else {
      // Skeletonized dorsal foot: EHL + 4 EDL converging tendons, intermetatarsal hollows, malleoli & thin pads
      const float sx_f = std::max(0.03f, pmax[pid].x - pmin[pid].x), sz_f = std::max(0.05f, pmax[pid].z - pmin[pid].z);
      const float ux = g_clamp01(((is_left ? (pts[i].x - pmin[pid].x) : (pmax[pid].x - pts[i].x))) / sx_f);
      const float uz = g_clamp01((pts[i].z - pmin[pid].z) / sz_f), uy_m = (pts[i].y - pmin[pid].y) / std::max(0.5f, h_scale);
      const float dors_w = g_smooth01(0.22f, 0.78f, nrm[i].y), plant_w = g_smooth01(0.18f, 0.75f, -nrm[i].y);
      const float med_n = g_smooth01(0.22f, 0.78f, -nrm[i].x * sx), lat_n = g_smooth01(0.22f, 0.78f, nrm[i].x * sx);
      const float post_n = g_smooth01(0.22f, 0.78f, -nrm[i].z);

      float d_nrm = 0.0f;
      const float mid_z = g_smooth01(0.24f, 0.42f, uz) * (1.0f - g_smooth01(0.80f, 0.94f, uz));
      if (dors_w > 0.01f && mid_z > 0.01f) {
        constexpr float kAnkUx[5] = {0.30f, 0.41f, 0.50f, 0.59f, 0.68f};
        constexpr float kToeUx[5] = {0.16f, 0.35f, 0.53f, 0.70f, 0.85f};
        float ft_max = 0.0f;
        for (int k = 0; k < 5; ++k) {
          const float u_ray = kAnkUx[k] + (kToeUx[k] - kAnkUx[k]) * uz;
          ft_max = std::max(ft_max, ((k == 0) ? 1.15f : 0.92f) * std::exp(-g_sqr((ux - u_ray) / ((k == 0) ? 0.044f : 0.033f))));
        }
        const float im_h = (1.0f - g_clamp01(ft_max)) * g_smooth01(0.10f, 0.22f, ux) * (1.0f - g_smooth01(0.80f, 0.92f, ux));
        const float dv_arch = std::exp(-g_sqr((uz - (0.58f + 0.07f * std::sin(ux * 7.8f + (is_left ? 0.40f : 1.65f)))) / 0.042f));
        d_nrm += (0.00145f * ft_max - 0.00180f * im_h + 0.00085f * dv_arch) * dors_w * mid_z;
      }
      const float mal_m = std::exp(-g_sqr((uy_m - 0.073f) / 0.013f)) * std::exp(-g_sqr((uz - 0.27f) / 0.070f)) * med_n;
      const float mal_l = std::exp(-g_sqr((uy_m - 0.064f) / 0.013f)) * std::exp(-g_sqr((uz - 0.20f) / 0.070f)) * lat_n;
      const float retro = g_smooth01(0.030f, 0.050f, uy_m) * (1.0f - g_smooth01(0.078f, 0.098f, uy_m)) * (1.0f - g_smooth01(0.10f, 0.22f, uz));
      const float ach_c = std::exp(-g_sqr((ux - 0.48f) / 0.11f)) * retro * post_n;
      const float kager = (std::exp(-g_sqr((ux - 0.20f) / 0.10f)) + std::exp(-g_sqr((ux - 0.78f) / 0.10f))) * retro;
      d_nrm += 0.00175f * mal_m + 0.00195f * mal_l + 0.00110f * ach_c - 0.00165f * kager;
      if (plant_w > 0.02f) {
        const float heel_pad = (1.0f - g_smooth01(0.14f, 0.28f, uz)) * (1.0f - g_smooth01(0.018f, 0.038f, uy_m));
        const float fore_pad = g_smooth01(0.58f, 0.72f, uz) * (1.0f - g_smooth01(0.84f, 0.94f, uz)) * (1.0f - g_smooth01(0.016f, 0.036f, uy_m));
        d_nrm -= (0.00185f * heel_pad + 0.00165f * fore_pad) * plant_w;
      }
      if (std::fabs(d_nrm) > 1e-6f) {
        Vec3 q = g_add(pts[i], g_mul(nrm[i], d_nrm * w_cuff * sen_90 * h_scale));
        if (q.y < 0.0006f * h_scale) q.y = 0.0006f * h_scale;
        if (g_finite(q)) pts[i] = q;
      }
    }
  }

  // 2. Wasted Slender Finger Shafts, Enlarged Arthritic PIP/DIP/MCP Knuckles & Subtle Senile Flexion
  for (uint8_t pid = 0u; pid <= 1u; ++pid) {
    const bool is_left = (pid == 0u);
    const float sx = is_left ? 1.0f : -1.0f;
    const Vec3 curl_ax = g_norm(Vec3{0.0f, 0.0f, -sx});
    for (uint8_t d = 1u; d <= 5u; ++d) {
      float y_hi = -1e9f, y_lo = 1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] >= 1u) {
          y_hi = std::max(y_hi, pts[i].y); y_lo = std::min(y_lo, pts[i].y);
        }
      }
      const float d_len = y_hi - y_lo;
      if (d_len < 0.015f * h_scale) continue;

      constexpr int kBins = 12;
      std::array<float, kBins> bx{}, bz{};
      std::array<int, kBins> bc{};
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
        const size_t b = static_cast<size_t>(
            std::clamp(static_cast<int>(g_clamp01((y_hi - pts[i].y) / d_len) * static_cast<float>(kBins - 1)), 0, kBins - 1));
        bx[b] += pts[i].x; bz[b] += pts[i].z; ++bc[b];
      }
      for (size_t b = 0u; b < static_cast<size_t>(kBins); ++b) {
        if (bc[b] > 0) { bx[b] /= static_cast<float>(bc[b]); bz[b] /= static_cast<float>(bc[b]); }
      }
      for (int b = 0; b < kBins; ++b) {
        if (bc[static_cast<size_t>(b)] > 0) continue;
        for (int off = 1; off < kBins; ++off) {
          const int nb = (b - off >= 0 && bc[static_cast<size_t>(b - off)] > 0)
                             ? (b - off)
                             : ((b + off < kBins && bc[static_cast<size_t>(b + off)] > 0) ? (b + off) : -1);
          if (nb >= 0) { bx[static_cast<size_t>(b)] = bx[static_cast<size_t>(nb)]; bz[static_cast<size_t>(b)] = bz[static_cast<size_t>(nb)]; bc[static_cast<size_t>(b)] = 1; break; }
        }
      }

      const float oa_asym = ((d + (is_left ? 1u : 2u)) % 2u == 0u) ? 1.24f : 0.86f;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
        if (is_cuff_v[i] || atlas.vertex_mat[i] == k_nail_mat) continue;
        const float u = g_clamp01((y_hi - pts[i].y) / d_len);
        const float fb = u * static_cast<float>(kBins - 1);
        const size_t b0 = static_cast<size_t>(std::clamp(static_cast<int>(std::floor(fb)), 0, kBins - 2));
        const size_t b1 = b0 + 1u;
        const float tf = g_clamp01(fb - static_cast<float>(b0));
        if (bc[b0] == 0 || bc[b1] == 0) continue;
        const float cx = bx[b0] * (1.0f - tf) + bx[b1] * tf;
        const float cz = bz[b0] * (1.0f - tf) + bz[b1] * tf;

        // Arthritic MCP/PIP(Bouchard)/DIP(Heberden) bony prominence vs slender wasted inter-joint shafts
        const float mcp_j = std::exp(-g_sqr((u - 0.08f) / 0.070f));
        const float pip_j = (d >= 2u) ? std::exp(-g_sqr((u - 0.44f) / 0.072f)) : std::exp(-g_sqr((u - 0.56f) / 0.090f));
        const float dip_j = (d >= 2u) ? std::exp(-g_sqr((u - 0.75f) / 0.064f)) : 0.0f;
        const float shaft_w = g_smooth01(0.10f, 0.22f, u) * (1.0f - g_smooth01(0.84f, 0.96f, u)) *
                              (1.0f - g_clamp01(0.95f * pip_j + 0.95f * dip_j));
        const float rs = 1.0f + (-0.175f * shaft_w + (0.045f * mcp_j + 0.115f * pip_j + 0.105f * dip_j) * oa_asym) * sen_90;
        Vec3 q = pts[i];
        q.x = cx + (q.x - cx) * rs;
        q.z = cz + (q.z - cz) * (rs + (0.035f * pip_j + 0.042f * dip_j) * oa_asym * sen_90);
        const float dors_f = g_smooth01(0.20f, 0.75f, nrm[i].x * sx);
        const float j_cr = (pip_j + 0.85f * dip_j) * dors_f *
                           std::pow(g_clamp01(0.5f + 0.5f * std::sin(u * 135.0f + static_cast<float>(d))), 1.4f);
        q = g_add(q, g_mul(nrm[i], 0.00042f * j_cr * sen_90 * h_scale));
        if (g_finite(q)) pts[i] = q;
      }

      // Subtle resting senile PIP/DIP flexion cascade (digits 2..5, ulnar cascade!)
      if (!preserve_morph_topology && d >= 2u) {
        const float dig_k = 0.78f + 0.16f * static_cast<float>(d - 2u);
        auto flex_joint = [&](uint8_t min_ph, float deg, float y_off, float ramp_m) {
          Vec3 piv{0.0f, 0.0f, 0.0f}; size_t cnt = 0u; float ym = -1e9f;
          for (size_t i = 0u; i < nv; ++i) {
            if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] == min_ph) {
              piv = g_add(piv, pts[i]); ym = std::max(ym, pts[i].y); ++cnt;
            }
          }
          if (cnt == 0u) return;
          piv = g_mul(piv, 1.0f / static_cast<float>(cnt));
          piv.y = ym - y_off * h_scale;
          const float rad = (deg * kGerDeg2Rad) * dig_k * sen_90;
          for (size_t i = 0u; i < nv; ++i) {
            if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] < min_ph) continue;
            const float w = g_smooth01(0.001f * h_scale, ramp_m * h_scale, std::max(0.0f, piv.y - pts[i].y));
            const Vec3 q = g_rot(pts[i], piv, curl_ax, rad * w);
            if (g_finite(q)) pts[i] = q;
          }
        };
        flex_joint(2u, 6.2f, 0.0020f, 0.014f);
        flex_joint(3u, 4.4f, 0.0015f, 0.010f);
      }
    }
  }

  // 2B. Bony Wasted Geriatric Toes with Subtle Dorsal PIP Prominence
  for (uint8_t pid = 2u; pid <= 3u; ++pid) {
    for (uint8_t d = 1u; d <= 5u; ++d) {
      float tz0 = 1e9f, tz1 = -1e9f, txs = 0.0f; size_t tc = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] == pid && atlas.digit_id[i] == d && atlas.phal_id[i] >= 1u) {
          tz0 = std::min(tz0, pts[i].z); tz1 = std::max(tz1, pts[i].z); txs += pts[i].x; ++tc;
        }
      }
      if (tc < 6u) continue;
      const float tlen = std::max(0.008f * h_scale, tz1 - tz0), txc = txs / static_cast<float>(tc);
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.phal_id[i] == 0u) continue;
        if (is_cuff_v[i] || atlas.vertex_mat[i] == k_nail_mat) continue;
        const float ut = g_clamp01((pts[i].z - tz0) / tlen);
        const float pip_t = (d >= 2u) ? std::exp(-g_sqr((ut - 0.45f) / 0.14f)) : 0.0f;
        const float wt = g_smooth01(0.12f, 0.30f, ut) * (1.0f - g_smooth01(0.78f, 0.96f, ut)) * (1.0f - 0.75f * pip_t);
        Vec3 q = pts[i];
        q.x = txc + (q.x - txc) * (1.0f - 0.075f * wt * sen_90);
        q = g_add(q, g_mul(nrm[i], 0.00052f * pip_t * g_smooth01(0.20f, 0.75f, nrm[i].y) * sen_90 * h_scale));
        if (q.y < 0.0006f * h_scale) q.y = 0.0006f * h_scale;
        if (g_finite(q)) pts[i] = q;
      }
    }
  }

  // 3. Longitudinal-Ridged Thicker Senile Keratin Nails (Onychorrhexis + Onychauxis) on ALL 20 Nails (NaN-safe!)
  const auto n_nl = g_compute_normals(pts, atlas.indices);
  for (uint8_t pid = 0u; pid < 4u; ++pid) {
    const bool is_hand = (pid <= 1u);
    for (uint8_t d = 1u; d <= 5u; ++d) {
      Vec3 nc{0.0f, 0.0f, 0.0f}, nn_s{0.0f, 0.0f, 0.0f}, bs{0.0f, 0.0f, 0.0f};
      size_t nc_n = 0u, bs_n = 0u;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d) continue;
        if (atlas.vertex_mat[i] == k_nail_mat) { nc = g_add(nc, pts[i]); nn_s = g_add(nn_s, n_nl[i]); ++nc_n; }
        if (atlas.phal_id[i] == 1u) { bs = g_add(bs, pts[i]); ++bs_n; }
      }
      if (nc_n < 4u) continue;
      const Vec3 ctr = g_mul(nc, 1.0f / static_cast<float>(nc_n)), nn = g_norm(nn_s);
      const Vec3 rv = (bs_n > 0u) ? g_sub(ctr, g_mul(bs, 1.0f / static_cast<float>(bs_n)))
                                  : (is_hand ? Vec3{0.0f, -1.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f});
      const Vec3 tv = g_norm(g_sub(rv, g_mul(nn, g_dot(rv, nn))));
      const Vec3 tu = g_norm(g_cross(nn, tv));
      float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.vertex_mat[i] != k_nail_mat) continue;
        const Vec3 rel = g_sub(pts[i], ctr);
        const float uu = g_dot(rel, tu), vv = g_dot(rel, tv);
        u0 = std::min(u0, uu); u1 = std::max(u1, uu); v0 = std::min(v0, vv); v1 = std::max(v1, vv);
      }
      const float du = std::max(1e-4f, u1 - u0), dv = std::max(1e-4f, v1 - v0);
      const float t_base = is_hand ? 0.00038f : ((d == 1u) ? 0.00085f : 0.00048f);
      const float r_amp = is_hand ? 0.00018f : ((d == 1u) ? 0.00028f : 0.00018f);
      const float r_freq = (is_hand ? 6.0f : ((d == 1u) ? 7.0f : 5.0f)) * 2.0f * kGerPi;
      for (size_t i = 0u; i < nv; ++i) {
        if (atlas.part_id[i] != pid || atlas.digit_id[i] != d || atlas.vertex_mat[i] != k_nail_mat) continue;
        const Vec3 rel = g_sub(pts[i], ctr);
        const float un = g_clamp01((g_dot(rel, tu) - u0) / du), vn = g_clamp01((g_dot(rel, tv) - v0) / dv);
        const float u_arch = std::max(0.0f, std::sin(un * kGerPi)), v_plate = g_smooth01(0.06f, 0.28f, vn);
        const float l_ridge = std::pow(std::max(0.0f, 0.5f + 0.5f * std::sin(un * r_freq + static_cast<float>(d) * 1.1f)), 1.4f);
        const float d_n = (t_base * std::pow(u_arch, 0.75f) + r_amp * l_ridge * u_arch) * v_plate * sen_90 * h_scale;
        const Vec3 q = g_add(pts[i], g_mul(nn, d_n));
        if (g_finite(q)) pts[i] = q;
      }
    }
  }
  return 0.66f * sen_90;
}

}  // namespace bs::anatomy::extremity_detail
