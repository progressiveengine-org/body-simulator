// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Soft Collar & Neckline Rim Substrate-Flush Drape Fairing (`bs_anatomy`, C++26).
 *
 * Smoothly lays open upper-garment neckline and collar corners (e.g., sleeveless hospital vests,
 * scrub tops, open-front jackets) flush onto the underlying clavicle, trapezius, and nape skin
 * substrate (+2.2..3.0 mm clearance), eliminating stiff upward-jutting collar horns while
 * preserving strict non-penetration over skin and smooth C2 transitions into the draped torso.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

inline void apply_collar_soft_drape(
    std::vector<V3>& cur_p,
    const std::vector<V3>& base_p,
    const std::vector<V3>& base_n,
    const std::vector<std::vector<uint32_t>>& adj,
    const std::vector<std::vector<uint32_t>>& b_adj,
    const std::vector<uint8_t>& is_open_edge,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  const size_t lnv = cur_p.size();
  if (gs.is_lower_garment || gs.arm_only_sleeves || gs.apron_bib_cut || gs.halter_crop ||
      gs.racerback_tank || lnv < 24u || base_p.size() != lnv || base_n.size() != lnv ||
      adj.size() != lnv || b_adj.size() != lnv || is_open_edge.size() != lnv) {
    return;
  }

  const float inv_h = 1.0f / std::max(0.5f, h_scale);
  const float neck_rx = std::max(0.058f, na.rx * inv_h + 0.005f);
  const float neck_rz = std::max(0.058f, na.rz * inv_h + 0.007f);
  const bool is_outer = (gs.open_front || gs.offset_m >= 0.014f);
  const bool is_sleeveless = (gs.sleeve_min_y_h >= 1.9f);
  const float rim_clr_m = (is_outer ? 0.0029f : 0.0024f) * h_scale;
  const float min_safe_m = (is_outer ? 0.0024f : 0.0022f) * h_scale;

  // 1. Seed ring_dist == 0 strictly on open neckline & upper collar-corner boundary vertices
  //    (excluding lateral vest armhole scyes and lower vertical front-placket edges).
  std::vector<int> ring_dist(lnv, 99);
  size_t seed_cnt = 0u;
  for (size_t li = 0u; li < lnv; ++li) {
    if (!is_open_edge[li]) continue;
    const V3& bp = base_p[li];
    const float yhb = bp.y * inv_h;
    const float axhb = std::fabs(bp.x) * inv_h;
    const float zhb = bp.z * inv_h;
    if (yhb <= 1.355f || axhb >= 0.155f) continue;
    if (is_sleeveless && yhb < 1.430f && axhb > 0.125f) continue;
    if (gs.open_front && zhb > 0.015f && yhb < 1.380f) continue;
    const float r_nk = std::hypot(
        (bp.x - na.cx) / (neck_rx * h_scale),
        (bp.z - na.cz) / (neck_rz * h_scale));
    if (r_nk < 1.95f) {
      ring_dist[li] = 0;
      ++seed_cnt;
    }
  }
  if (seed_cnt == 0u) return;

  // 2. Multi-ring BFS inward across 5 topological rings (smoothly blends collar rim into torso loft).
  constexpr int kMaxRing = 5;
  for (int hop = 1; hop <= kMaxRing; ++hop) {
    for (size_t li = 0u; li < lnv; ++li) {
      if (ring_dist[li] != 99) continue;
      const V3& bp = base_p[li];
      if (bp.y * inv_h <= 1.305f || std::fabs(bp.x) * inv_h >= 0.195f) continue;
      for (uint32_t nb : adj[li]) {
        if (nb < lnv && ring_dist[nb] == hop - 1) {
          ring_dist[li] = hop;
          break;
        }
      }
    }
  }

  // 3. Flush-seat collar vertices onto clavicle/trapezius/neck skin substrate, cancelling any
  //    upward tangential lift or cardboard horn offset while preserving inner-to-outer layering.
  for (size_t li = 0u; li < lnv; ++li) {
    if (ring_dist[li] > kMaxRing) continue;
    const float w_rim = 1.0f - smoothstep01(0.0f, static_cast<float>(kMaxRing), static_cast<float>(ring_dist[li]));
    const V3 d = cur_p[li] - base_p[li];
    const float h_cur = dot3(d, base_n[li]);
    V3 tang = d - base_n[li] * h_cur;
    if (tang.y > 0.0f) {
      tang.y *= (1.0f - 0.92f * w_rim);
    }
    tang = tang * (1.0f - 0.80f * w_rim);
    const float h_tgt = rim_clr_m * w_rim + std::max(rim_clr_m, h_cur) * (1.0f - w_rim);
    cur_p[li] = base_p[li] + tang + base_n[li] * h_tgt;
  }

  // 4. 8 passes of surface-conformal tangential fairing across the collar rim & transition rings
  //    with strict clearance bounds (zero skin poke-through, zero upward horn spikes).
  const float base_loft_m = std::max(gs.offset_m, 0.008f) * h_scale;
  for (int pass = 0; pass < 8; ++pass) {
    std::vector<V3> nxt = cur_p;
    for (size_t li = 0u; li < lnv; ++li) {
      if (ring_dist[li] > kMaxRing) continue;
      const bool use_b = (is_open_edge[li] != 0u && b_adj[li].size() >= 2u);
      const auto& nbs = use_b ? b_adj[li] : adj[li];
      if (nbs.empty()) continue;

      const float w_rim = 1.0f - smoothstep01(0.0f, static_cast<float>(kMaxRing), static_cast<float>(ring_dist[li]));
      V3 avg{};
      for (uint32_t nb : nbs) avg = avg + cur_p[nb];
      avg = avg * (1.0f / static_cast<float>(nbs.size()));
      const float alpha = 0.42f * w_rim;
      V3 p = cur_p[li] * (1.0f - alpha) + avg * alpha;

      const float h_now = dot3(p - base_p[li], base_n[li]);
      const float max_h = rim_clr_m + (0.0006f * h_scale + (1.0f - w_rim) * base_loft_m);
      if (h_now < min_safe_m) {
        p = p + base_n[li] * (min_safe_m - h_now);
      } else if (h_now > max_h) {
        p = p - base_n[li] * (h_now - max_h);
      }

      const float max_y = base_p[li].y + (rim_clr_m + 0.0010f * h_scale) * w_rim +
                          (base_loft_m * 1.15f) * (1.0f - w_rim);
      if (p.y > max_y) {
        p.y = max_y;
        const float h_chk = dot3(p - base_p[li], base_n[li]);
        if (h_chk < min_safe_m) {
          p = p + base_n[li] * (min_safe_m - h_chk);
        }
      }
      nxt[li] = p;
    }
    cur_p.swap(nxt);
  }
}

}  // namespace bs::anatomy::clothing_detail
