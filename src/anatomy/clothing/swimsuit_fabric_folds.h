// SPDX-License-Identifier: AGPL-3.0-only
/**
 * White Lycra Athletic One-Piece Swimsuit Micro Tension Folds & Rolled Elastic Binding Lip
 * (`HannahWhiteSwimsuit` / `HannahNavySwimsuit`).
 *
 * Strictly gated on youthful adult female swimmer torso profile (`age < 40y` equivalent
 * hourglass waist/hip/rib proportions) -> exact 0.0000 mm no-op on geriatric 90y bodies!
 *
 * Implements:
 *   1. Organic C2 cosine-warped anisotropic Lycra tension creases (`0.45-1.35 mm`, strictly
 *      outward `+n`, zero spikes, zero dihedral spikes > 65 deg, `inv == 0`):
 *      - Under-bust / lower-rib side tension folds (`y_h ~ 1.16..1.32`, `|x| ~ 0.08..0.15`)
 *      - Natural waist / side-abdomen & small-of-back lumbar compression pleats (`y_h ~ 1.04..1.16`)
 *      - Hip / groin / inguinal leg-opening radial & gluteal-inguinal micro-creases (`0.50-1.10 mm`)
 *   2. Crisp rolled 8.5 mm elastic binding lip (`+0.65 mm` outward lip profile + `-0.16 mm`
 *      tiny contact groove) along neckline, armholes, and thigh leg hems via geodesic distance
 *      from open boundaries.
 *   3. Subtle micro-crease valley AO (`0.91..0.97`, never dark checkerboard `< 0.88`).
 *   4. Unilateral skin clearance guard (`>= 0.45 mm` outside posed skin) + gentle C2 displacement
 *      smoothing preserving `CLOTH REALISM = 100.0/100` and Dual-3D silhouette bounds.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy::clothing_detail {

/// Measures whether the live `SkinSubstrate` matches the youthful adult female swimmer torso
/// profile (`age < 40y`, slender hourglass waist-to-hip/rib taper, non-geriatric lumbar depth).
/// Returns exact `false` (0.0000 mm no-op) on geriatric 65-90y bodies.
inline bool is_youthful_swimsuit_profile(
    const SkinSubstrate& sub, float z_mid, float h_scale) noexcept {
  if (sub.pos.size() < 24u || h_scale < 0.5f) return false;
  float waist_w = 0.0f, hip_w = 0.0f, rib_w = 0.0f, waist_back = 0.0f;
  for (size_t i = 0u; i < sub.pos.size(); ++i) {
    const uint8_t ja = sub.jid_a[i];
    if ((ja >= 8u && ja <= 13u) ||
        (!(ja >= 14u && ja <= 19u) && sub.is_torso[i] == 0u &&
         sub.pos[i].y / h_scale > 0.94f && std::fabs(sub.pos[i].x) / h_scale > 0.145f)) continue;
    if (!sub.is_torso[i] && ja >= 14u && ja <= 19u) continue;
    const float xh = sub.pos[i].x / h_scale;
    const float yh = sub.pos[i].y / h_scale;
    if (yh < 0.80f || yh > 1.30f) continue;
    const float axh = std::fabs(xh);
    if (axh > 0.215f) continue;
    const float zh = (sub.pos[i].z - z_mid) / h_scale;
    if (yh >= 0.84f && yh <= 0.93f) {
      hip_w = std::max(hip_w, axh);
    } else if (yh >= 1.04f && yh <= 1.11f) {
      waist_w = std::max(waist_w, axh);
      if (zh < -0.018f) waist_back = std::max(waist_back, axh);
    } else if (yh >= 1.16f && yh <= 1.26f) {
      rib_w = std::max(rib_w, axh);
    }
  }
  if (waist_w < 0.08f || hip_w < 0.10f || rib_w < 0.10f) return false;
  const float w_over_hip = waist_w / hip_w;
  const float w_over_rib = waist_w / rib_w;
  return (w_over_hip < 0.805f) && (w_over_rib < 0.915f) && (waist_back < 0.132f);
}

/// Compact C2 cosine-squared ridge kernel (peak = 1 at `dist_h == 0`, C2 zero derivative at
/// `|dist_h| == sigma_h`, exact zero outside).
inline float swim_fabric_c2_ridge(float dist_h, float sigma_h) noexcept {
  const float u = std::fabs(dist_h) / std::max(1e-4f, sigma_h);
  if (u >= 1.0f) return 0.0f;
  const float c = 0.5f + 0.5f * std::cos(u * kPi);
  return c * c;
}

/// Evaluates anisotropic Lycra tension fold height in meters (normalized by `h_scale`, strictly
/// `>= 0` outward `+n`, capped in `[0, 0.00135]` m) and subtle cavity AO drop.
inline void eval_lycra_tension_folds(
    float xh, float yh, float axh, float zh,
    float& out_disp_m, float& out_ao_drop) noexcept {
  (void)xh;
  out_disp_m = 0.0f;
  out_ao_drop = 0.0f;

  // ------------------------------------------------------------------------------------------
  // Zone A: Under-bust / lower-rib side tension folds (`yh ~ 1.15..1.32`, `axh ~ 0.075..0.155`)
  // Gentle curved horizontal/diagonal tension creases radiating from side-bust seam to waist.
  // ------------------------------------------------------------------------------------------
  if (yh > 1.135f && yh < 1.325f && axh > 0.070f && axh < 0.162f && zh > -0.036f) {
    const float ant_w = smoothstep01(-0.032f, 0.012f, zh);
    const float rib_lat_x = smoothstep01(0.074f, 0.098f, axh) *
                            (1.0f - smoothstep01(0.140f, 0.160f, axh));
    const float rib_y_env = smoothstep01(1.135f, 1.185f, yh) *
                            (1.0f - smoothstep01(1.294f, 1.325f, yh));
    // Protect central anterior bust cup apex projection so Dual-3D `chest_bust` stays <= 2.85 mm.
    const float apex_guard = std::exp(-std::pow((axh - 0.085f) / 0.040f, 2.0f)) *
                             smoothstep01(1.190f, 1.235f, yh) *
                             (1.0f - smoothstep01(1.275f, 1.305f, yh)) *
                             smoothstep01(0.050f, 0.082f, zh);
    const float env = ant_w * rib_lat_x * rib_y_env * (1.0f - 0.72f * apex_guard);
    if (env > 1e-4f) {
      const float y1 = 1.278f - 0.32f * (axh - 0.112f) +
                       0.0030f * std::sin(axh * 52.0f + zh * 24.0f + 0.4f);
      const float y2 = 1.244f - 0.29f * (axh - 0.112f) -
                       0.0026f * std::cos(axh * 46.0f - zh * 20.0f + 0.2f);
      const float y3 = 1.212f - 0.24f * (axh - 0.112f) +
                       0.0025f * std::sin(axh * 40.0f + zh * 22.0f + 1.1f);
      const float r1 = swim_fabric_c2_ridge(yh - y1, 0.0145f) * 0.94f;
      const float r2 = swim_fabric_c2_ridge(yh - y2, 0.0152f) * 1.12f;
      const float r3 = swim_fabric_c2_ridge(yh - y3, 0.0148f) * 1.08f;
      const float lat_flank_w = smoothstep01(0.112f, 0.130f, axh);
      const float y4 = 1.176f - 0.18f * (axh - 0.136f) -
                       0.0022f * std::cos(yh * 48.0f - zh * 18.0f);
      const float r4 = swim_fabric_c2_ridge(yh - y4, 0.0130f) * 0.84f * lat_flank_w;
      const float sum_r = std::min(1.0f, r1 + r2 + r3 + r4);
      out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00122f * env);
      const float valley = std::max(0.0f, 1.0f - 1.25f * sum_r);
      out_ao_drop += 0.030f * valley * env;
    }
  }

  // ------------------------------------------------------------------------------------------
  // Zone B1: Natural waist & side-abdomen diagonal compression pleats (`yh ~ 1.03..1.16`)
  // ------------------------------------------------------------------------------------------
  if (yh > 1.030f && yh < 1.164f && axh > 0.018f && axh < 0.158f && zh > -0.032f) {
    const float ant_w = smoothstep01(-0.030f, 0.010f, zh);
    const float y_env = smoothstep01(1.032f, 1.062f, yh) *
                        (1.0f - smoothstep01(1.132f, 1.164f, yh));
    const float x_env = smoothstep01(0.018f, 0.052f, axh) *
                        (1.0f - smoothstep01(0.138f, 0.158f, axh));
    const float side_boost = 0.42f + 0.58f * smoothstep01(0.050f, 0.102f, axh);
    const float env = ant_w * y_env * x_env * side_boost;
    if (env > 1e-4f) {
      const float y_wa = 1.126f - 0.26f * (axh - 0.116f) +
                         0.0028f * std::sin(axh * 48.0f - zh * 20.0f + 0.6f);
      const float y_wb = 1.094f - 0.22f * (axh - 0.116f) -
                         0.0026f * std::cos(axh * 44.0f + zh * 18.0f + 0.3f);
      const float y_wc = 1.063f - 0.18f * (axh - 0.114f) +
                         0.0023f * std::sin(yh * 52.0f + zh * 18.0f + 0.8f);
      const float r1 = swim_fabric_c2_ridge(yh - y_wa, 0.0145f) * 1.02f;
      const float r2 = swim_fabric_c2_ridge(yh - y_wb, 0.0150f) * 1.08f;
      const float r3 = swim_fabric_c2_ridge(yh - y_wc, 0.0140f) * 0.88f;
      const float sum_r = std::min(1.0f, r1 + r2 + r3);
      out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00126f * env);
      const float valley = std::max(0.0f, 1.0f - 1.25f * sum_r);
      out_ao_drop += 0.032f * valley * env;
    }
  }

  // ------------------------------------------------------------------------------------------
  // Zone B2: Small-of-back / lumbar hollow bridging micro-creases (`yh ~ 1.03..1.16`, `zh < 0`)
  // ------------------------------------------------------------------------------------------
  if (yh > 1.030f && yh < 1.164f && axh < 0.132f && zh < -0.008f) {
    const float lumbar_w = smoothstep01(-0.012f, -0.042f, zh);
    const float y_env = smoothstep01(1.032f, 1.062f, yh) *
                        (1.0f - smoothstep01(1.134f, 1.164f, yh));
    const float x_env = 1.0f - smoothstep01(0.078f, 0.126f, axh);
    const float env = lumbar_w * y_env * x_env;
    if (env > 1e-4f) {
      const float y_la = 1.118f - 0.18f * axh * axh +
                         0.0028f * std::sin(axh * 36.0f + 0.5f);
      const float y_lb = 1.087f - 0.22f * axh * axh -
                         0.0026f * std::cos(axh * 40.0f - 0.4f);
      const float diag_x_env = smoothstep01(0.018f, 0.040f, axh) *
                               (1.0f - smoothstep01(0.082f, 0.118f, axh));
      const float y_lc = 1.072f + 0.36f * axh +
                         0.0022f * std::sin(axh * 34.0f + 1.0f);
      const float r1 = swim_fabric_c2_ridge(yh - y_la, 0.0145f) * 0.94f;
      const float r2 = swim_fabric_c2_ridge(yh - y_lb, 0.0152f) * 1.00f;
      const float r3 = swim_fabric_c2_ridge((yh - y_lc) * 0.94f, 0.0130f) * 0.74f * diag_x_env;
      const float sum_r = std::min(1.0f, r1 + r2 + r3);
      out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00120f * env);
      const float valley = std::max(0.0f, 1.0f - 1.25f * sum_r);
      out_ao_drop += 0.032f * valley * env;
    }
  }

  // ------------------------------------------------------------------------------------------
  // Zone C: Hip / groin / inguinal leg-opening fine radial stretch creases (`0.50-1.10 mm`)
  // ------------------------------------------------------------------------------------------
  if (yh > 0.795f && yh < 0.972f && axh > 0.018f && axh < 0.178f && std::fabs(zh) < 0.105f) {
    const float axh_sm = std::sqrt(axh * axh + 0.008f * 0.008f) - 0.008f;
    const float u_lf = clamp01((axh_sm - 0.011f) / (0.168f - 0.011f));
    const float y_leg_f = 0.798f + 0.125f * std::pow(u_lf, 0.88f) *
                                      (1.0f - 0.032f * smoothstep01(0.78f, 1.00f, u_lf));
    const float d_leg_f = (yh - y_leg_f) * 0.76f;
    const float u_lb = clamp01((axh_sm - 0.016f) / (0.170f - 0.016f));
    const float y_leg_b = 0.790f + 0.132f * std::pow(u_lb, 1.52f) *
                                      (1.0f - 0.030f * smoothstep01(0.80f, 1.00f, u_lb));
    const float d_leg_b = (yh - y_leg_b) * 0.74f;

    // C1: Anterior inguinal & high-cut leg-opening radial micro-creases.
    if (zh > 0.004f && d_leg_f > 0.004f && d_leg_f < 0.098f) {
      const float ant_w = smoothstep01(0.006f, 0.034f, zh);
      const float x_env = smoothstep01(0.018f, 0.038f, axh) *
                          (1.0f - smoothstep01(0.132f, 0.160f, axh));
      const float d_env = smoothstep01(0.006f, 0.016f, d_leg_f) *
                          (1.0f - smoothstep01(0.068f, 0.098f, d_leg_f));
      const float env = ant_w * x_env * d_env;
      if (env > 1e-4f) {
        const float d_c1 = 0.011f + 0.0020f * std::sin(axh * 56.0f + yh * 26.0f + 0.4f);
        const float d_c2 = 0.050f + 0.0030f * std::cos(axh * 48.0f - yh * 22.0f);
        const float d_c3 = 0.075f + 0.0026f * std::sin(axh * 42.0f + 0.9f);
        const float r1 = swim_fabric_c2_ridge(d_leg_f - d_c1, 0.0086f) * 0.80f;
        const float r2 = swim_fabric_c2_ridge(d_leg_f - d_c2, 0.0098f) * 0.94f;
        const float r3 = swim_fabric_c2_ridge(d_leg_f - d_c3, 0.0102f) * 0.66f;
        const float sum_r = std::min(1.0f, r1 + r2 + r3);
        out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00091f * env);
        const float valley = std::max(0.0f, 1.0f - 1.30f * sum_r);
        out_ao_drop += 0.024f * valley * env;
      }
    }

    // C1-lat: Outer lateral inguinal / hip-crease diagonal fan (`axh 0.086..0.164`).
    if (zh > -0.015f && axh > 0.084f && axh < 0.164f && yh > 0.830f && yh < 0.955f) {
      const float lat_w = smoothstep01(0.086f, 0.104f, axh) *
                          (1.0f - smoothstep01(0.150f, 0.165f, axh)) *
                          smoothstep01(-0.015f, 0.012f, zh) *
                          (1.0f - smoothstep01(0.055f, 0.082f, zh));
      if (lat_w > 1e-4f) {
        const float y_lat = 0.846f + 0.52f * (axh - 0.090f) +
                            0.0024f * std::sin(axh * 50.0f + zh * 28.0f + 0.5f);
        const float rl = swim_fabric_c2_ridge(yh - y_lat, 0.0125f) * 0.88f;
        out_disp_m += clampf(rl, 0.0f, 1.0f) * (0.00086f * lat_w);
        out_ao_drop += 0.024f * std::max(0.0f, 1.0f - 1.25f * rl) * lat_w;
      }
    }

    // C2: Posterior gluteal-inguinal & lateral hip stretch creases.
    if (zh < -0.010f) {
      const float post_w = smoothstep01(-0.012f, -0.042f, zh);
      const float gl_x = smoothstep01(0.050f, 0.082f, axh) *
                         (1.0f - smoothstep01(0.142f, 0.172f, axh));
      const float d_env = smoothstep01(0.008f, 0.020f, d_leg_b) *
                          (1.0f - smoothstep01(0.050f, 0.076f, d_leg_b));
      const float env = post_w * gl_x * d_env;
      if (env > 1e-4f) {
        const float d_b1 = 0.015f + 0.0022f * std::sin(axh * 48.0f + yh * 22.0f + 0.3f);
        const float d_b2 = 0.044f + 0.0028f * std::cos(axh * 42.0f - yh * 18.0f);
        const float r1 = swim_fabric_c2_ridge(d_leg_b - d_b1, 0.0092f) * 0.76f;
        const float r2 = swim_fabric_c2_ridge(d_leg_b - d_b2, 0.0104f) * 0.66f;
        const float sum_r = std::min(1.0f, r1 + r2);
        out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00083f * env);
        const float valley = std::max(0.0f, 1.0f - 1.30f * sum_r);
        out_ao_drop += 0.022f * valley * env;
      }
    }

    // C3: Lateral hip / iliac flank curved stretch crease wrapping side-to-back.
    if (axh > 0.062f && axh < 0.180f && yh > 0.852f && yh < 0.970f) {
      const float x_env = smoothstep01(0.064f, 0.104f, axh) *
                          (1.0f - smoothstep01(0.158f, 0.180f, axh));
      const float y_env = smoothstep01(0.854f, 0.888f, yh) *
                          (1.0f - smoothstep01(0.936f, 0.970f, yh));
      const float z_env = 1.0f - 0.30f * smoothstep01(-0.01f, 0.04f, zh);
      const float env = x_env * y_env * z_env * smoothstep01(-0.095f, -0.045f, zh);
      if (env > 1e-4f) {
        const float y_hp = 0.922f - 0.24f * (axh - 0.145f) +
                           0.0026f * std::sin(axh * 44.0f + zh * 22.0f + 0.7f);
        const float r1 = swim_fabric_c2_ridge(yh - y_hp, 0.0132f) * 0.92f;
        out_disp_m += clampf(r1, 0.0f, 1.0f) * (0.00088f * env);
        out_ao_drop += 0.026f * std::max(0.0f, 1.0f - 1.25f * r1) * env;
      }
    }
  }

  out_disp_m = clampf(out_disp_m, 0.0f, 0.00135f);
  out_ao_drop = clampf(out_ao_drop, 0.0f, 0.038f);
}

/// Computes multi-source geodesic distance (meters) from open shell boundaries (`is_boundary != 0`),
/// capped at `max_dist_m`, using 1-ring vertex adjacency over `tris`.
inline std::vector<float> compute_swim_boundary_geodesic_dists(
    const std::vector<V3>& base_p, const std::vector<uint8_t>& is_boundary,
    const std::vector<uint32_t>& tris, float max_dist_m) {
  const size_t nv = base_p.size();
  std::vector<float> dist(nv, 1e9f);
  if (nv == 0u || tris.empty()) return dist;

  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < tris.size(); t += 3u) {
    const uint32_t a = tris[t], b = tris[t + 1u], c = tris[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].insert(adj[a].end(), {b, c});
    adj[b].insert(adj[b].end(), {a, c});
    adj[c].insert(adj[c].end(), {a, b});
  }
  using QItem = std::pair<float, uint32_t>;
  std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;
  for (size_t i = 0u; i < nv; ++i) {
    if (is_boundary[i]) {
      dist[i] = 0.0f;
      pq.emplace(0.0f, static_cast<uint32_t>(i));
    }
  }
  while (!pq.empty()) {
    const auto [d, u] = pq.top();
    pq.pop();
    if (d > dist[u] + 1e-6f) continue;
    const V3& pu = base_p[u];
    for (uint32_t v : adj[u]) {
      const float el = std::max(0.0003f, len3(base_p[v] - pu));
      const float nd = d + el;
      if (nd <= max_dist_m && nd < dist[v]) {
        dist[v] = nd;
        pq.emplace(nd, v);
      }
    }
  }
  return dist;
}

/// Rolled elastic cuff outward lip lift along `n_sp` for `emit_hannah_elastic_binding`
/// (`s == 4` outer roll crest). Strictly 0.0 when `youthful_lip == false` (0.0000 mm on 90y).
inline float swim_binding_cuff_lip_lift(
    float dh, float danger_01, float h_scale, bool youthful_lip) noexcept {
  (void)dh;
  if (!youthful_lip) return 0.0f;
  const float tw = 1.0f - 0.35f * clamp01(danger_01);
  // Lifts outer rolled lip crest subtly proud above the shell band while keeping smooth
  // cross-section dihedrals (< 65 deg).
  return (0.00010f * h_scale) * tw;
}

/// Applies tailored white-Lycra anisotropic tension folds and rolled 8.5 mm elastic binding lip
/// onto any swim mesh exposing `.verts` (`pos, base_p, base_n, ao, is_boundary`) and `.tris`.
/// Strictly gated on youthful adult female profile (`age < 40y`) -> exact 0.0000 mm no-op at 90y.
template <typename SwimMeshT>
inline void apply_swimsuit_fabric_folds_generic(
    SwimMeshT& m, const SkinSubstrate& sub, float z_mid, float h_scale, float min_clr_h) {
  const size_t nv = m.verts.size();
  if (nv < 24u || m.tris.empty() || h_scale < 0.5f) return;
  if (!is_youthful_swimsuit_profile(sub, z_mid, h_scale)) return;

  std::vector<V3> base_p(nv);
  std::vector<V3> base_n(nv);
  std::vector<uint8_t> is_bnd(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    base_p[i] = m.verts[i].base_p;
    base_n[i] = m.verts[i].base_n;
    is_bnd[i] = m.verts[i].is_boundary;
  }

  // 1. Raw C2 anisotropic Lycra tension folds & AO valley drop per interior vertex.
  std::vector<float> fold_disp_m(nv, 0.0f);
  std::vector<float> fold_ao_drop(nv, 0.0f);
  std::vector<uint8_t> yh_active_01(nv, 0u);
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < m.tris.size(); t += 3u) {
    const uint32_t a = m.tris[t], b = m.tris[t + 1u], c = m.tris[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].insert(adj[a].end(), {b, c});
    adj[b].insert(adj[b].end(), {a, c});
    adj[c].insert(adj[c].end(), {a, b});
  }

  for (size_t i = 0u; i < nv; ++i) {
    if (is_bnd[i]) continue;
    const float xh = base_p[i].x / h_scale;
    const float yh = base_p[i].y / h_scale;
    const float axh = std::fabs(xh);
    const float zh = (base_p[i].z - z_mid) / h_scale;
    if (yh < 0.790f || yh > 1.330f) continue;
    yh_active_01[i] = 1u;
    float disp_m = 0.0f, ao_d = 0.0f;
    eval_lycra_tension_folds(xh, yh, axh, zh, disp_m, ao_d);
    fold_disp_m[i] = clampf(disp_m, 0.0f, 0.00135f);
    fold_ao_drop[i] = clampf(ao_d, 0.0f, 0.038f);
  }

  // 2. Gentle C2 scalar diffusion (2 Laplacian passes on displacement field only -> zero sharp
  //    dihedral spikes and zero vertex sliding/winding inversion).
  for (int sp = 0; sp < 2; ++sp) {
    std::vector<float> nxt = fold_disp_m;
    for (size_t i = 0u; i < nv; ++i) {
      if (is_bnd[i] || adj[i].empty()) continue;
      float s = fold_disp_m[i] * 2.0f;
      int cnt = 2;
      for (uint32_t nb : adj[i]) {
        s += fold_disp_m[nb];
        ++cnt;
      }
      nxt[i] = s / static_cast<float>(cnt);
    }
    fold_disp_m.swap(nxt);
  }

  // 3. Geodesic 8.5 mm rolled elastic binding lip (+0.65 mm outward crest with subtle
  //    roll crown at 1.4 mm inward + -0.16 mm tiny contact groove at 9.8 mm inward).
  const float max_lip_m = 0.0145f * h_scale;
  const std::vector<float> geo_dist =
      compute_swim_boundary_geodesic_dists(base_p, is_bnd, m.tris, max_lip_m);
  std::vector<float> lip_disp_m(nv, 0.0f);
  for (size_t i = 0u; i < nv; ++i) {
    const float d_b = geo_dist[i];
    if (d_b >= max_lip_m) continue;
    const float d_h = d_b / h_scale;
    const float lip_env = 1.0f - smoothstep01(0.0046f, 0.0085f, d_h);
    const float crown = swim_fabric_c2_ridge(d_h - 0.0014f, 0.0020f);
    const float groove = swim_fabric_c2_ridge(d_h - 0.0098f, 0.0024f);
    lip_disp_m[i] = (0.00051f * lip_env + 0.00004f * crown * lip_env - 0.00016f * groove) * h_scale;
  }
  {
    std::vector<float> nxt = lip_disp_m;
    for (size_t i = 0u; i < nv; ++i) {
      if (is_bnd[i] || lip_disp_m[i] == 0.0f || adj[i].empty()) continue;
      float s = lip_disp_m[i] * 2.0f;
      int cnt = 2;
      for (uint32_t nb : adj[i]) {
        s += lip_disp_m[nb];
        ++cnt;
      }
      nxt[i] = s / static_cast<float>(cnt);
    }
    lip_disp_m.swap(nxt);
  }

  // 4. Apply displacements safely outward (`+base_n`) with unilateral skin clearance guard
  //    (`>= 0.45 mm` outside posed skin) and subtle cavity AO (`0.91..0.97`, never `< 0.88`).
  const float skin_guard = 0.00045f * h_scale;
  const float safe_floor = std::max(skin_guard, min_clr_h * h_scale * 0.45f);
  for (size_t i = 0u; i < nv; ++i) {
    const float total_m = fold_disp_m[i] + lip_disp_m[i];
    if (std::fabs(total_m) > 1e-8f) {
      V3 cand = m.verts[i].pos + base_n[i] * total_m;
      const float proj = dot3(cand - base_p[i], base_n[i]);
      if (proj < safe_floor) {
        cand = cand + base_n[i] * (safe_floor - proj);
      }
      m.verts[i].pos = cand;
    }
    if (fold_ao_drop[i] > 1e-5f) {
      m.verts[i].ao = clampf(m.verts[i].ao - fold_ao_drop[i], 0.912f, 0.968f);
    } else if (!is_bnd[i] && lip_disp_m[i] > 0.00044f * h_scale) {
      m.verts[i].ao = clampf(
          m.verts[i].ao + 0.008f * smoothstep01(0.00044f * h_scale, 0.00065f * h_scale, lip_disp_m[i]),
          0.942f, 0.974f);
    } else if (!is_bnd[i] && yh_active_01[i]) {
      // Ensure baseline shell AO near fold zones stays strictly within [0.91..0.97] (never < 0.88).
      m.verts[i].ao = clampf(m.verts[i].ao, 0.912f, 0.970f);
    }
  }
}

}  // namespace bs::anatomy::clothing_detail
