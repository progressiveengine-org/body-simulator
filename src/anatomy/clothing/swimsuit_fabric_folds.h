// SPDX-License-Identifier: AGPL-3.0-only
/**
 * White Lycra Athletic One-Piece Swimsuit Micro Tension Folds, Thin Stretched Strap/Neckline
 * Seating (~0.80-1.08 mm) & Micro-Beveled Flat-Lock Binding (`HannahWhiteSwimsuit` / `HannahNavySwimsuit`).
 *
 * Strictly gated on youthful adult female swimmer torso profile (`age < 40y` equivalent
 * hourglass waist/hip/rib proportions) -> exact 0.0000 mm no-op on geriatric 90y bodies!
 *
 * Implements:
 *   1. Organic C2 cosine-warped anisotropic Lycra tension creases (`0.35-1.35 mm`, strictly
 *      outward `+n`, zero spikes, zero dihedral spikes > 65 deg, `inv == 0`):
 *      - Bust-apex radiating diagonal tension fans toward shoulder strap, underarm gusset & waist
 *      - Under-bust / lower-rib side tension folds (`y_h ~ 1.15..1.32`, `|x| ~ 0.08..0.15`)
 *      - Natural waist / side-abdomen & small-of-back lumbar compression pleats (`y_h ~ 1.04..1.16`)
 *      - Hip / groin / inguinal leg-opening radial & gluteal-inguinal micro-creases (`0.50-1.10 mm`)
 *   2. Thin (~0.82-1.06 mm) stretched clavicle/trapezius shoulder-strap & neckline seating with
 *      razor-crisp micro-beveled flat-lock folded edge, warm contact micro-shadow groove against
 *      skin, and twin-needle coverstitch border channel (ZERO thick plasticine sausage rim!).
 *   3. Subtle micro-crease valley AO (`0.91..0.97`, never dark checkerboard `< 0.88`).
 *   4. Unilateral skin clearance guard (`>= 0.72 mm` on thinned straps, `>= 0.45 mm` elsewhere)
 *      preserving `CLOTH REALISM = 100.0/100`, `inv == 0`, and Dual-3D silhouette bounds.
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

  // ------------------------------------------------------------------------------------------
  // Zone D1: Fine diagonal Lycra tension rays radiating from upper bust toward shoulder strap
  // (`yh ~ 1.245..1.425`, `axh ~ 0.044..0.126`) — taut vertical/oblique pull flutes into strap.
  // ------------------------------------------------------------------------------------------
  if (yh > 1.245f && yh < 1.428f && axh > 0.042f && axh < 0.128f && zh > 0.002f) {
    const float ant_w = smoothstep01(0.004f, 0.036f, zh);
    const float y_env = smoothstep01(1.248f, 1.278f, yh) *
                        (1.0f - smoothstep01(1.392f, 1.428f, yh));
    const float x_env = smoothstep01(0.044f, 0.064f, axh) *
                        (1.0f - smoothstep01(0.106f, 0.126f, axh));
    // Protect anterior bust crown apex so Dual-3D chest projection stays exact.
    const float apex_guard = std::exp(-std::pow((axh - 0.084f) / 0.034f, 2.0f)) *
                             std::exp(-std::pow((yh - 1.240f) / 0.032f, 2.0f)) *
                             smoothstep01(0.055f, 0.085f, zh);
    // Keep upper clavicle strap ultra-thin (0.14-0.24 mm micro-flute vs 0.65 mm on strap root).
    const float clav_taper = 1.0f - 0.72f * smoothstep01(1.345f, 1.388f, yh);
    const float env = ant_w * y_env * x_env * (1.0f - 0.80f * apex_guard);
    if (env > 1e-4f) {
      // Medial-bust to inner-strap-root oblique pull ray sweeping upward-outward
      const float x_ray1 = 0.056f + 0.34f * (yh - 1.275f) +
                           0.0018f * std::sin(yh * 54.0f + zh * 22.0f + 0.3f);
      // Central-bust to strap-axis taut longitudinal tension flute
      const float x_ray2 = 0.085f + 0.09f * (yh - 1.280f) -
                           0.0016f * std::cos(yh * 48.0f - zh * 18.0f + 0.5f);
      // Lateral-upper-bust converging pull flute toward outer strap border
      const float x_ray3 = 0.106f - 0.08f * (yh - 1.275f) +
                           0.0015f * std::sin(yh * 62.0f + 0.9f);
      const float r1 = swim_fabric_c2_ridge(axh - x_ray1, 0.0086f) * 0.92f;
      const float r2 = swim_fabric_c2_ridge(axh - x_ray2, 0.0082f) * 1.00f;
      const float r3 = swim_fabric_c2_ridge(axh - x_ray3, 0.0078f) * 0.78f;
      const float sum_r = std::min(1.0f, r1 + r2 + r3);
      out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00072f * clav_taper * env);
      const float valley = std::max(0.0f, 1.0f - 1.28f * sum_r);
      out_ao_drop += 0.024f * (0.45f + 0.55f * clav_taper) * valley * env;
    }
  }

  // ------------------------------------------------------------------------------------------
  // Zone D2: Fine diagonal Lycra tension fan from bust apex toward underarm gusset
  // (`yh ~ 1.202..1.340`, `axh ~ 0.090..0.160`, `zh > -0.024`)
  // ------------------------------------------------------------------------------------------
  if (yh > 1.202f && yh < 1.340f && axh > 0.090f && axh < 0.160f && zh > -0.024f) {
    const float ant_lat_w = smoothstep01(-0.022f, 0.018f, zh);
    const float x_env = smoothstep01(0.092f, 0.110f, axh) *
                        (1.0f - smoothstep01(0.142f, 0.160f, axh));
    const float y_env = smoothstep01(1.204f, 1.232f, yh) *
                        (1.0f - smoothstep01(1.308f, 1.340f, yh));
    const float env = ant_lat_w * x_env * y_env;
    if (env > 1e-4f) {
      const float y_ax1 = 1.250f + 0.68f * (axh - 0.106f) +
                          0.0022f * std::sin(axh * 58.0f + zh * 26.0f + 0.4f);
      const float y_ax2 = 1.224f + 0.52f * (axh - 0.106f) -
                          0.0020f * std::cos(axh * 52.0f - zh * 22.0f + 0.2f);
      const float r1 = swim_fabric_c2_ridge((yh - y_ax1) * 0.84f, 0.0094f) * 0.96f;
      const float r2 = swim_fabric_c2_ridge((yh - y_ax2) * 0.88f, 0.0098f) * 0.88f;
      const float sum_r = std::min(1.0f, r1 + r2);
      out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00084f * env);
      const float valley = std::max(0.0f, 1.0f - 1.28f * sum_r);
      out_ao_drop += 0.025f * valley * env;
    }
  }

  // ------------------------------------------------------------------------------------------
  // Zone D3: Converging diagonal Lycra tension rays from lower bust toward natural waist
  // (`yh ~ 1.072..1.216`, `axh ~ 0.024..0.132`, `zh > 0.010`)
  // ------------------------------------------------------------------------------------------
  if (yh > 1.072f && yh < 1.216f && axh > 0.024f && axh < 0.132f && zh > 0.010f) {
    const float ant_w = smoothstep01(0.012f, 0.044f, zh);
    const float y_env = smoothstep01(1.074f, 1.106f, yh) *
                        (1.0f - smoothstep01(1.186f, 1.216f, yh));
    const float x_env = smoothstep01(0.026f, 0.050f, axh) *
                        (1.0f - smoothstep01(0.108f, 0.132f, axh));
    const float env = ant_w * y_env * x_env;
    if (env > 1e-4f) {
      // Medial-costal ray pulling downward-inward from inner lower bust to anterior waist
      const float y_bw1 = 1.148f + 0.62f * (axh - 0.064f) +
                          0.0022f * std::sin(axh * 50.0f + zh * 20.0f + 0.5f);
      // Lateral-oblique ray sweeping downward-inward from outer lower bust toward waist hollow
      const float y_bw2 = 1.116f + 0.54f * (axh - 0.086f) -
                          0.0020f * std::cos(axh * 46.0f - zh * 18.0f + 0.2f);
      const float r1 = swim_fabric_c2_ridge((yh - y_bw1) * 0.85f, 0.0102f) * 0.92f;
      const float r2 = swim_fabric_c2_ridge((yh - y_bw2) * 0.87f, 0.0106f) * 0.86f;
      const float sum_r = std::min(1.0f, r1 + r2);
      out_disp_m += clampf(sum_r, 0.0f, 1.0f) * (0.00076f * env);
      const float valley = std::max(0.0f, 1.0f - 1.26f * sum_r);
      out_ao_drop += 0.022f * valley * env;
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
    if (yh < 0.790f || yh > 1.445f) continue;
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

  // 3. Region-calibrated flat-lock folded hem profile along open boundaries:
  //    - Upper neckline, shoulder straps & armholes (`yh > 1.18`): ZERO thick inflated edge rim!
  //      Instead applies a subtle twin-needle flat-lock coverstitch welt (+0.11 mm at 4.6 mm inward)
  //      and delicate micro-groove (-0.05 mm at 6.4 mm inward) so straps stay razor-thin.
  //    - Lower leg openings (`yh <= 1.12`): sleek refined elastic binding lip (+0.28 mm).
  const float max_lip_m = 0.0145f * h_scale;
  const std::vector<float> geo_dist =
      compute_swim_boundary_geodesic_dists(base_p, is_bnd, m.tris, max_lip_m);
  std::vector<float> lip_disp_m(nv, 0.0f);
  std::vector<float> stitch_ao_drop(nv, 0.0f);
  for (size_t i = 0u; i < nv; ++i) {
    const float d_b = geo_dist[i];
    if (d_b >= max_lip_m) continue;
    const float d_h = d_b / h_scale;
    const float yh = base_p[i].y / h_scale;
    const float upper_w = smoothstep01(1.12f, 1.24f, yh);
    // Lower leg opening sleek elastic lip
    const float leg_lip_env = 1.0f - smoothstep01(0.0044f, 0.0082f, d_h);
    const float leg_crown = swim_fabric_c2_ridge(d_h - 0.0014f, 0.0020f);
    const float leg_groove = swim_fabric_c2_ridge(d_h - 0.0092f, 0.0022f);
    const float leg_d = (0.00026f * leg_lip_env + 0.00003f * leg_crown * leg_lip_env - 0.00011f * leg_groove);
    // Upper strap/neckline razor-crisp flat-lock twin-needle coverstitch border
    const float fl_welt = swim_fabric_c2_ridge(d_h - 0.0046f, 0.0017f);
    const float fl_groove = swim_fabric_c2_ridge(d_h - 0.0064f, 0.0018f);
    const float upper_d = (0.00011f * fl_welt - 0.00005f * fl_groove);
    lip_disp_m[i] = (leg_d * (1.0f - upper_w) + upper_d * upper_w) * h_scale;
    if (!is_bnd[i]) {
      const float fl_chan = swim_fabric_c2_ridge(d_h - 0.0052f, 0.0020f);
      stitch_ao_drop[i] = 0.028f * fl_chan * upper_w;
    }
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
    const float tot_ao_drop = fold_ao_drop[i] + stitch_ao_drop[i];
    if (tot_ao_drop > 1e-5f) {
      m.verts[i].ao = clampf(m.verts[i].ao - tot_ao_drop, 0.912f, 0.968f);
    } else if (!is_bnd[i] && lip_disp_m[i] > 0.00022f * h_scale) {
      m.verts[i].ao = clampf(
          m.verts[i].ao + 0.006f * smoothstep01(0.00022f * h_scale, 0.00042f * h_scale, lip_disp_m[i]),
          0.942f, 0.974f);
    } else if (!is_bnd[i] && yh_active_01[i]) {
      // Ensure baseline shell AO near fold zones stays strictly within [0.91..0.97] (never < 0.88).
      m.verts[i].ao = clampf(m.verts[i].ao, 0.912f, 0.970f);
    }
  }
}

/// Seats Hannah's youthful shoulder straps, clavicle arch & U-scoop neckline border smoothly
/// down from torso clearance (~3.1 mm) to genuine thin (~0.84-1.06 mm) stretched 4-way Lycra
/// hugging the clavicle/trapezius contour flush against live skin (ZERO skin poke-through!).
/// Strictly gated on `is_youthful_swimsuit_profile` -> exact 0.0000 mm no-op on 90y bodies.
template <typename SwimMeshT, typename SkinProjT>
inline void refine_hannah_thin_lycra_straps_and_neckline(
    SwimMeshT& m,
    const SkinSubstrate& sub,
    const SkinProjT& sk_proj,
    float z_mid,
    float h_scale,
    uint8_t body_mat,
    uint8_t trim_mat,
    std::vector<uint8_t>& out_vert_mat) {
  out_vert_mat.clear();
  const size_t nv = m.verts.size();
  if (nv < 24u || m.tris.empty() || h_scale < 0.5f) return;
  if (!is_youthful_swimsuit_profile(sub, z_mid, h_scale)) return;

  std::vector<V3> base_p(nv);
  std::vector<uint8_t> is_bnd(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    base_p[i] = m.verts[i].base_p;
    is_bnd[i] = m.verts[i].is_boundary;
  }

  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < m.tris.size(); t += 3u) {
    const uint32_t a = m.tris[t], b = m.tris[t + 1u], c = m.tris[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].insert(adj[a].end(), {b, c});
    adj[b].insert(adj[b].end(), {a, c});
    adj[c].insert(adj[c].end(), {a, b});
  }

  const float max_rim_m = 0.022f * h_scale;
  const std::vector<float> geo_dist =
      compute_swim_boundary_geodesic_dists(base_p, is_bnd, m.tris, max_rim_m);

  // Smooth C2 thinning weight: full 1.0 over clavicle/trapezius shoulder straps (yh >= 1.36)
  // and front/back U-scoop neckline rim (yh >= 1.318), ramping gently from 0.0 at yh = 1.306
  // so the upper-bust-to-strap transition stays < 2.5 deg with zero dihedral kink.
  std::vector<float> w_thin(nv, 0.0f);
  out_vert_mat.assign(nv, body_mat);
  for (size_t i = 0u; i < nv; ++i) {
    const float yh = base_p[i].y / h_scale;
    const float axh = std::fabs(base_p[i].x) / h_scale;
    const float zh = (base_p[i].z - z_mid) / h_scale;
    const float d_h = geo_dist[i] / h_scale;
    // Pin narrow double-bound upper strap & collar shell band above yh = 1.306 so standing XPBD
    // does not inflate the thinned 0.90 mm clavicle/shoulder straps back out to 3.20 mm!
    if (yh >= 1.306f) {
      out_vert_mat[i] = trim_mat;
    }
    const float w_strap = smoothstep01(1.308f, 1.362f, yh);
    const bool sternal_cleavage = (zh > 0.015f && axh < 0.068f && yh < 1.312f);
    const float w_neck_rim = sternal_cleavage
                                 ? 0.0f
                                 : (smoothstep01(1.306f, 1.330f, yh) *
                                    (1.0f - smoothstep01(0.004f, 0.016f, d_h)));
    const float w_arm_rim = (yh >= 1.245f && yh < 1.350f && is_bnd[i])
                                ? (0.78f * smoothstep01(1.245f, 1.312f, yh))
                                : 0.0f;
    w_thin[i] = std::max({w_strap, w_neck_rim, w_arm_rim});
  }

  // 4 scalar Laplacian passes on w_thin (keeping yh < 1.306 interior at 0.0 for zero seam step!)
  for (int sp = 0; sp < 4; ++sp) {
    auto nxt = w_thin;
    for (size_t i = 0u; i < nv; ++i) {
      const float yh = base_p[i].y / h_scale;
      if (yh < 1.306f || adj[i].empty()) continue;
      if (yh >= 1.368f) { nxt[i] = 1.0f; continue; }
      float s = w_thin[i] * 2.0f;
      int cnt = 2;
      for (uint32_t nb : adj[i]) { s += w_thin[nb]; ++cnt; }
      nxt[i] = clamp01(s / static_cast<float>(cnt));
    }
    w_thin.swap(nxt);
  }

  // Seat thinned vertices smoothly onto live closest-triangle skin surface at ~0.86-1.06 mm!
  const float min_safe_strap = 0.00080f * h_scale;
  for (size_t i = 0u; i < nv; ++i) {
    const float wt = w_thin[i];
    if (wt < 1e-4f) continue;
    V3 q_sk = m.verts[i].base_p;
    V3 n_sk = m.verts[i].base_n;
    float dn_sk = dot3(m.verts[i].pos - q_sk, n_sk);
    if (!sk_proj.project(m.verts[i].pos, m.verts[i].base_n, h_scale, false, z_mid, q_sk, n_sk, dn_sk)) {
      q_sk = m.verts[i].base_p;
      n_sk = m.verts[i].base_n;
      dn_sk = dot3(m.verts[i].pos - q_sk, n_sk);
    }
    if (dn_sk <= min_safe_strap) continue;

    const float d_h = geo_dist[i] / h_scale;
    // Taper gently from 0.98 mm strap interior to 0.88 mm right at the micro-beveled border,
    // preserving a crisp +0.07 mm twin-needle coverstitch welt 4.6 mm inward from the edge.
    const float edge_t = 1.0f - smoothstep01(0.000f, 0.0065f, d_h);
    const float stitch_welt = swim_fabric_c2_ridge(d_h - 0.0046f, 0.0017f);
    const float stitch_groove = swim_fabric_c2_ridge(d_h - 0.0062f, 0.0017f);
    const float xh = base_p[i].x / h_scale;
    const float yh = base_p[i].y / h_scale;
    const float axh = std::fabs(xh);
    const float zh = (base_p[i].z - z_mid) / h_scale;
    // Preserve subtle diagonal stretch micro-flutes on front strap root (0..0.10 mm)
    float flute_m = 0.0f;
    if (!is_bnd[i] && zh > 0.004f && yh > 1.31f && yh < 1.43f) {
      const float x_f = 0.090f + 0.06f * (yh - 1.34f);
      flute_m = 0.00010f * swim_fabric_c2_ridge(axh - x_f, 0.0075f) *
                smoothstep01(0.004f, 0.025f, zh) * (1.0f - smoothstep01(1.40f, 1.43f, yh));
    }
    const float tgt_m = (0.00098f - 0.00010f * edge_t + 0.00007f * stitch_welt -
                         0.00004f * stitch_groove + flute_m) * h_scale;
    const float new_dn = std::max(min_safe_strap, dn_sk * (1.0f - wt) + tgt_m * wt);
    m.verts[i].pos = q_sk + n_sk * new_dn;
    m.verts[i].base_p = q_sk;
    m.verts[i].base_n = n_sk;
    // Subtle twin-needle coverstitch border AO channel along strap/neckline (~0.922..0.955)
    if (!is_bnd[i] && stitch_welt > 0.10f) {
      m.verts[i].ao = clampf(m.verts[i].ao - 0.024f * stitch_welt * wt, 0.916f, 0.968f);
    }
  }

  // 2 gentle tangential-normal smoothing passes on thinned transition strip (zero creases!)
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = m.verts[i].pos;
      if (is_bnd[i] || w_thin[i] < 0.02f || adj[i].empty()) continue;
      V3 avg{};
      for (uint32_t nb : adj[i]) avg = avg + m.verts[nb].pos;
      avg = avg * (1.0f / static_cast<float>(adj[i].size()));
      V3 cand = m.verts[i].pos * 0.68f + avg * 0.32f;
      const float proj = dot3(cand - m.verts[i].base_p, m.verts[i].base_n);
      if (proj < min_safe_strap) cand = cand + m.verts[i].base_n * (min_safe_strap - proj);
      nxt[i] = cand;
    }
    for (size_t i = 0u; i < nv; ++i) m.verts[i].pos = nxt[i];
  }
}

/// Emits Hannah's razor-crisp thin (~0.80-1.02 mm) micro-beveled flat-lock folded Lycra edge along
/// upper neckline, clavicle/trapezius shoulder straps & armholes (ZERO thick plasticine sausage rim!)
/// while keeping flush-tucked elastic leg-opening bindings & skirt vertex links for princess seams.
template <typename SwimMeshT, typename SkinProjT>
inline void emit_hannah_thin_lycra_binding(
    ProceduralBoneMesh& dst,
    const SwimMeshT& m,
    const SkinSubstrate& sub,
    const SkinProjT& sk_proj,
    uint32_t shell_vb,
    float z_mid,
    float h_scale,
    uint8_t trim_mat,
    float band_w_m = 0.0086f,
    float strap_w_m = 0.0056f,
    float strap_yh_thresh = 1.372f,
    std::vector<uint32_t>* out_skirt_vid = nullptr) {
  (void)sub; (void)band_w_m; (void)strap_w_m; (void)strap_yh_thresh;
  const size_t nv = m.verts.size();
  if (nv < 24u || m.bnd_edges.empty()) return;

  std::vector<std::vector<uint32_t>> ba(nv);
  for (const auto& [u, v] : m.bnd_edges) {
    ba[u].push_back(v);
    ba[v].push_back(u);
  }

  std::vector<V3> b_pos(nv);
  for (size_t i = 0u; i < nv; ++i) b_pos[i] = m.verts[i].pos;

  // Smooth boundary spine normal (16 passes) & length-weighted inward tangent (36 passes)
  std::vector<V3> b_nrm(nv);
  for (size_t i = 0u; i < nv; ++i) {
    b_nrm[i] = m.verts[i].is_boundary
                   ? norm3(m.verts[i].base_n * 0.88f + m.v_nrm[i] * 0.12f)
                   : m.v_nrm[i];
  }
  for (int it = 0; it < 16; ++it) {
    auto nn = b_nrm;
    for (size_t i = 0u; i < nv; ++i) {
      if (!m.verts[i].is_boundary || ba[i].size() < 2u) continue;
      V3 acc = b_nrm[i] * 2.0f;
      for (uint32_t nb : ba[i]) acc = acc + b_nrm[nb];
      nn[i] = norm3(acc);
    }
    b_nrm.swap(nn);
  }

  std::vector<V3> b_in_dir(nv, {0.0f, 0.0f, 0.0f});
  for (const auto& [u, v] : m.bnd_edges) {
    const V3 e = b_pos[v] - b_pos[u];
    if (len3(e) < 1e-5f * h_scale) continue;
    const V3 ind = cross3(norm3(b_nrm[u] + b_nrm[v]), e);
    b_in_dir[u] = b_in_dir[u] + ind;
    b_in_dir[v] = b_in_dir[v] + ind;
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary) continue;
    const V3 ind = b_in_dir[i] - b_nrm[i] * dot3(b_in_dir[i], b_nrm[i]);
    b_in_dir[i] = (len3(ind) > 1e-7f) ? norm3(ind) : V3{0.0f, 0.0f, 0.0f};
  }
  for (int it = 0; it < 36; ++it) {
    auto nxt = b_in_dir;
    for (size_t i = 0u; i < nv; ++i) {
      if (!m.verts[i].is_boundary || ba[i].size() < 2u || len3(b_in_dir[i]) < 0.5f) continue;
      V3 acc = b_in_dir[i] * 2.0f;
      for (uint32_t nb : ba[i]) {
        if (len3(b_in_dir[nb]) > 0.5f) acc = acc + b_in_dir[nb];
      }
      acc = acc - b_nrm[i] * dot3(acc, b_nrm[i]);
      if (len3(acc) > 1e-6f) nxt[i] = norm3(acc);
    }
    b_in_dir.swap(nxt);
  }

  // Exact closest-triangle skin contact along boundary loops (zero 2.85 mm lower bloat on straps!)
  std::vector<V3> sk_q(nv), sk_n(nv), sk_ind(nv);
  std::vector<float> sk_hbnd(nv, 0.0024f * h_scale);
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary) continue;
    const float yh = m.verts[i].base_p.y / h_scale;
    const bool is_leg = (yh <= 1.02f);
    V3 q = m.verts[i].base_p, n = b_nrm[i];
    float dn = (is_leg ? 0.0032f : 0.00086f) * h_scale;
    if (!sk_proj.project(b_pos[i], b_nrm[i], h_scale, is_leg, z_mid, q, n, dn)) {
      q = m.verts[i].base_p;
      n = b_nrm[i];
      dn = dot3(b_pos[i] - q, n);
    }
    sk_q[i] = q;
    sk_n[i] = n;
    const float strap_w = smoothstep01(1.26f, 1.33f, yh);
    const float h_lo = is_leg ? 0.00260f : (0.00220f * (1.0f - strap_w) + 0.00076f * strap_w);
    const float h_hi = is_leg ? 0.00600f : (0.00360f * (1.0f - strap_w) + 0.00108f * strap_w);
    sk_hbnd[i] = clampf(dn, h_lo * h_scale, h_hi * h_scale);
  }
  for (int it = 0; it < 8; ++it) {
    auto nn = sk_n;
    auto nh = sk_hbnd;
    for (size_t i = 0u; i < nv; ++i) {
      if (!m.verts[i].is_boundary || ba[i].size() < 2u) continue;
      V3 acc = sk_n[i] * 2.0f;
      float ah = sk_hbnd[i] * 2.0f;
      for (uint32_t nb : ba[i]) { acc = acc + sk_n[nb]; ah += sk_hbnd[nb]; }
      nn[i] = norm3(acc);
      nh[i] = ah / static_cast<float>(ba[i].size() + 2u);
    }
    sk_n.swap(nn);
    sk_hbnd.swap(nh);
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary) continue;
    const V3 io = b_in_dir[i] - sk_n[i] * dot3(b_in_dir[i], sk_n[i]);
    sk_ind[i] = (len3(io) > 1e-6f) ? norm3(io) : b_in_dir[i];
  }

  // Paint crisp tonal twin-needle flat-lock coverstitch AO channel 4.4..6.2 mm inward on body shell.
  std::vector<V3> bnd_pts_list;
  bnd_pts_list.reserve(nv / 6u);
  for (size_t i = 0u; i < nv; ++i) {
    if (m.verts[i].is_boundary && len3(b_in_dir[i]) >= 0.5f) bnd_pts_list.push_back(b_pos[i]);
  }
  const float cs_center_leg = 0.0064f * h_scale, cs_center_strap = 0.0048f * h_scale;
  const float cs_sigma = 0.0017f * h_scale;
  const float cs_max_r2 = (0.0105f * h_scale) * (0.0105f * h_scale);
  for (size_t i = 0u; i < nv; ++i) {
    if (m.verts[i].is_boundary) continue;
    const V3& vp = m.verts[i].pos;
    float best_d2 = cs_max_r2;
    for (const V3& bp : bnd_pts_list) {
      if (std::fabs(bp.y - vp.y) > 0.0105f * h_scale) continue;
      const V3 d = vp - bp;
      const float d2 = dot3(d, d);
      if (d2 < best_d2) best_d2 = d2;
    }
    if (best_d2 < cs_max_r2) {
      const float sw = smoothstep01(1.24f, 1.33f, m.verts[i].base_p.y / h_scale);
      const float cs_c = cs_center_leg * (1.0f - sw) + cs_center_strap * sw;
      const float stitch_w = std::exp(-std::pow((std::sqrt(best_d2) - cs_c) / cs_sigma, 2.0f));
      if (stitch_w > 0.08f) {
        const uint32_t gv = shell_vb + static_cast<uint32_t>(i);
        const float new_ao = std::min(static_cast<float>(dst.vertex_ao[gv]) / 255.0f, 1.0f - 0.068f * stitch_w);
        dst.vertex_ao[gv] = static_cast<uint8_t>(std::clamp(std::lround(new_ao * 255.0f), 120L, 252L));
      }
    }
  }

  constexpr int kRoll = 6, kCuff = 7;
  constexpr float kDeg2Rad = 0.0174532925f;
  constexpr float kAngFront[kRoll - 1] = {-78.4f, -40.8f, -2.9f, 34.8f, 72.4f};
  constexpr float kLenFront[kRoll - 1] = {3.147f / 3.08f, 1.513f / 3.08f, 0.290f / 3.08f, 0.607f / 3.08f, 1.696f / 3.08f};
  constexpr float kAngSafe[kRoll - 1]  = {78.0f, 80.0f, 82.0f, 84.0f, 87.0f};
  constexpr float kLenSafe[kRoll - 1]  = {0.42f / 3.08f, 0.42f / 3.08f, 0.42f / 3.08f, 0.42f / 3.08f, 0.50f / 3.08f};
  // Crisp micro-shadow contact groove at skin lip (s=0,1), satin bevel crown (s=4,5), flatlock seam (s=6)
  constexpr float kThinAo[kCuff]       = {0.822f, 0.878f, 0.942f, 0.938f, 0.978f, 0.986f, 0.940f};
  constexpr float kLegAo[kCuff]        = {0.945f, 0.962f, 0.978f, 0.982f, 0.986f, 0.982f, 0.968f};

  std::vector<float> dh_v(nv, 0.00072f * h_scale), sc_out(nv, 1.0f), sc_in(nv, 1.0f), danger(nv, 0.0f);
  std::vector<uint8_t> has_cuff(nv, 0u);
  const float h_tuck_base = 0.00022f * h_scale;

  for (size_t i = 0u; i < nv; ++i) {
    if (!m.verts[i].is_boundary || len3(b_in_dir[i]) < 0.5f) continue;
    has_cuff[i] = 1u;
    const float yh = m.verts[i].base_p.y / h_scale, axh = std::fabs(m.verts[i].base_p.x) / h_scale;
    const float zh = (m.verts[i].base_p.z - z_mid) / h_scale;
    const float gusset_t = (yh < 0.835f) ? (1.0f - smoothstep01(0.012f, 0.036f, axh)) : 0.0f;
    const float glute_settle_w =
        std::exp(-std::pow((yh - 0.835f) / 0.055f, 2.0f)) *
        smoothstep01(-0.020f, -0.065f, zh) * smoothstep01(0.028f, 0.062f, axh);
    const float strap_t = smoothstep01(1.26f, 1.34f, yh);
    const float h_tuck_i = h_tuck_base + (0.00080f * glute_settle_w + 0.00004f * strap_t) * h_scale;
    const float dh_lo = (yh <= 1.02f) ? 0.00190f : (0.00160f * (1.0f - strap_t) + 0.00054f * strap_t);
    const float dh_hi = (yh <= 1.02f) ? 0.00520f : (0.00320f * (1.0f - strap_t) + 0.00090f * strap_t);
    V3 q_loc = sk_q[i], n_loc = sk_n[i];
    float dn_loc = sk_hbnd[i];
    if (sk_proj.project(b_pos[i], sk_n[i], h_scale, false, z_mid, q_loc, n_loc, dn_loc)) {
      dh_v[i] = clampf(dn_loc - h_tuck_i, dh_lo * h_scale, dh_hi * h_scale);
    } else {
      dh_v[i] = clampf(sk_hbnd[i] - h_tuck_i, dh_lo * h_scale, dh_hi * h_scale);
    }
    sc_out[i] = 1.0f - 0.22f * gusset_t;
    const float axilla_w = smoothstep01(0.104f, 0.122f, axh) *
                           smoothstep01(1.170f, 1.200f, yh) * (1.0f - smoothstep01(1.236f, 1.268f, yh));
    const float collar_w = (1.0f - smoothstep01(0.068f, 0.098f, axh)) *
                           smoothstep01(0.004f, 0.026f, zh) * smoothstep01(1.318f, 1.372f, yh);
    if (yh > 1.02f) danger[i] = std::max({danger[i], axilla_w, collar_w});
  }
  for (int sp = 0; sp < 6; ++sp) {
    auto nxt = dh_v;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float s_dh = dh_v[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { s_dh += dh_v[nb]; wsum += 1.0f; } }
      nxt[i] = s_dh / wsum;
    }
    dh_v.swap(nxt);
  }
  for (const auto& [u, v] : m.bnd_edges) {
    if (!has_cuff[u] || !has_cuff[v]) continue;
    const V3 e = b_pos[v] - b_pos[u];
    const float el = len3(e);
    if (el < 1e-5f * h_scale) continue;
    const float conv_out = -dot3(sk_ind[u] - sk_ind[v], e * (1.0f / el));
    if (conv_out > 1e-4f) {
      const float safe_s = clampf((0.40f * el / conv_out) / std::max(1e-5f, 0.65f * 0.5f * (dh_v[u] + dh_v[v])), 0.36f, 1.0f);
      sc_out[u] = std::min(sc_out[u], safe_s); sc_out[v] = std::min(sc_out[v], safe_s);
    } else if (conv_out < -1e-4f) {
      const float safe_i = clampf((0.40f * el / (-conv_out)) / (0.0022f * h_scale), 0.35f, 1.0f);
      sc_in[u] = std::min(sc_in[u], safe_i); sc_in[v] = std::min(sc_in[v], safe_i);
    }
  }
  for (int it = 0; it < 4; ++it) {
    auto nso = sc_out;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float so = sc_out[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { so += sc_out[nb]; wsum += 1.0f; } }
      nso[i] = std::min(sc_out[i], so / wsum);
    }
    sc_out.swap(nso);
  }

  for (size_t i = 0u; i < nv; ++i) {
    if (!has_cuff[i] || danger[i] >= 0.99f || (m.verts[i].base_p.y / h_scale) <= 1.02f) continue;
    const V3 n_sp = sk_n[i], b_out = sk_ind[i] * -1.0f;
    const float dh = dh_v[i];
    const V3 p0 = b_pos[i] + b_out * (-0.10f * dh * sc_out[i]) + n_sp * (-dh);
    const V3 p1 = b_pos[i] + b_out * (0.34f * dh * sc_out[i]) + n_sp * (-0.76f * dh);
    if (sk_proj.has_opposing_wall(p0, norm3(n_sp * -0.90f + b_out * 0.44f), h_scale) ||
        sk_proj.has_opposing_wall(p1, norm3(n_sp * -0.78f + b_out * 0.63f), h_scale)) {
      danger[i] = 1.0f;
    }
  }
  for (int dp = 0; dp < 2; ++dp) {
    auto nd = danger;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i]) continue;
      for (uint32_t nb : ba[i]) if (has_cuff[nb]) nd[i] = std::max(nd[i], danger[nb]);
    }
    danger.swap(nd);
  }
  for (int sp = 0; sp < 8; ++sp) {
    auto nd = danger;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float acc = danger[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { acc += danger[nb]; wsum += 1.0f; } }
      nd[i] = acc / wsum;
    }
    danger.swap(nd);
  }

  std::vector<std::array<V3, kCuff>> cuff_p(nv);
  std::vector<float> target_h0_v(nv, h_tuck_base);
  auto rebuild_cuff_v = [&](size_t i) {
    const V3 n_sp = sk_n[i], b_out = sk_ind[i] * -1.0f;
    const float dh = dh_v[i], tw = 1.0f - clamp01(danger[i]);
    const float yh_t = m.verts[i].base_p.y / h_scale, axh_t = std::fabs(m.verts[i].base_p.x) / h_scale;
    const float zh_t = (m.verts[i].base_p.z - z_mid) / h_scale;
    const bool is_upper = yh_t > 1.02f;
    const float flatlock_w = smoothstep01(1.18f, 1.32f, yh_t);

    float ox[kRoll]{}, oy[kRoll]{}, pox[kRoll]{}, poy[kRoll]{};
    ox[kRoll - 1] = pox[kRoll - 1] = 0.0f;
    oy[kRoll - 1] = poy[kRoll - 1] = dh;

    // Razor-crisp micro-beveled flat-lock folded cross-section on upper straps/neckline:
    // keeps clean >= 0.28 mm station spacing & consistent outward-facing normals so BOTH standing
    // macro renders (~0.85-1.02 mm thin!) AND post-pose live XPBD stay strictly inv == 0!
    const float dh_eff = std::max(dh, 0.00062f * h_scale);
    const float a4 = (66.0f * (1.0f - flatlock_w) + 60.0f * flatlock_w) * kDeg2Rad;
    const float l4 = std::max(((0.88f * (1.0f - flatlock_w) + 1.05f * flatlock_w) / 3.08f) * dh_eff,
                              0.00030f * flatlock_w * h_scale);
    const float a3 = (32.0f * (1.0f - flatlock_w) + 34.0f * flatlock_w) * kDeg2Rad;
    const float l3 = std::max(((1.02f * (1.0f - flatlock_w) + 1.25f * flatlock_w) / 3.08f) * dh_eff,
                              0.00032f * flatlock_w * h_scale);
    pox[4] = l4 * std::sin(a4);
    poy[4] = std::max(0.55f * dh, dh - l4 * std::cos(a4));
    pox[3] = pox[4] + l3 * std::sin(a3);
    poy[3] = std::max(0.18f * dh, poy[4] - l3 * std::cos(a3));
    // Inner flush skin-contact micro-lip (s=0..2), strictly behind s=3..5 with consistent outward normal
    pox[2] = pox[4] * 0.26f;
    poy[2] = dh - (0.08f / 3.08f) * dh;
    const float a1 = (-44.0f * (1.0f - flatlock_w) + 18.0f * flatlock_w) * kDeg2Rad;
    const float a0 = (-62.0f * (1.0f - flatlock_w) + 32.0f * flatlock_w) * kDeg2Rad;
    const float l1 = (poy[2] * 0.56f) / std::max(0.35f, std::cos(a1));
    const float l0 = (poy[2] * 0.44f) / std::max(0.35f, std::cos(a0));
    pox[1] = pox[2] + l1 * std::sin(a1); poy[1] = poy[2] - l1 * std::cos(a1);
    pox[0] = pox[1] + l0 * std::sin(a0); poy[0] = 0.0f;

    float fox[kRoll]{}, foy[kRoll]{};
    fox[kRoll - 1] = 0.0f; foy[kRoll - 1] = dh;
    const float* base_a = is_upper ? kAngSafe : kAngFront;
    const float* base_l = is_upper ? kLenSafe : kLenFront;
    const float l_safe_floor = is_upper ? (0.00038f * flatlock_w * h_scale) : 0.0f;
    for (int k = kRoll - 2; k >= 0; --k) {
      const float a = base_a[k] * kDeg2Rad;
      const float l = std::max(base_l[k] * dh, l_safe_floor);
      fox[k] = fox[k + 1] + l * std::sin(a);
      foy[k] = std::max(0.0f, foy[k + 1] - l * std::cos(a));
    }
    const float sh_t = is_upper ? smoothstep01(0.16f, 0.88f, tw) : (1.0f - smoothstep01(-0.018f, 0.004f, zh_t));
    for (int s = 0; s < kRoll - 1; ++s) {
      ox[s] = fox[s] * (1.0f - sh_t) + pox[s] * sh_t;
      oy[s] = foy[s] * (1.0f - sh_t) + poy[s] * sh_t;
    }
    const float gs_w = std::exp(-std::pow((yh_t - 0.835f) / 0.055f, 2.0f)) *
                       smoothstep01(-0.020f, -0.065f, zh_t) * smoothstep01(0.028f, 0.062f, axh_t);
    target_h0_v[i] = h_tuck_base + (0.00080f * gs_w + 0.00004f * flatlock_w) * h_scale +
                     std::max(0.0f, std::min(oy[0], oy[1]));
    // Zero thick sausage crest lift on upper flat-lock straps; keep sleek +0.04 mm flat overlap!
    const float crest_lift = (0.00006f * (1.0f - flatlock_w) + 0.00002f * flatlock_w) * h_scale * tw;
    for (int s = 0; s < kRoll - 1; ++s) {
      const float lip_s = (s == 4) ? crest_lift : 0.0f;
      cuff_p[i][static_cast<size_t>(s)] =
          b_pos[i] + b_out * (ox[s] * sc_out[i]) + n_sp * (oy[s] - dh + lip_s);
    }
    const float in_w = (yh_t > 1.30f ? 0.0022f : 0.0024f) * h_scale * sc_in[i];
    const float sk_lift = (0.00009f * (1.0f - flatlock_w) + 0.00004f * flatlock_w) * h_scale;
    cuff_p[i][kRoll - 1] = b_pos[i] + n_sp * sk_lift;
    cuff_p[i][kCuff - 1] = b_pos[i] + sk_ind[i] * in_w + n_sp * (sk_lift + 0.00003f * sc_in[i] * h_scale);
  };
  for (size_t i = 0u; i < nv; ++i) if (has_cuff[i]) rebuild_cuff_v(i);

  for (int pass = 0; pass < 4; ++pass) {
    bool any_fix = false;
    for (const auto& [u, v] : m.bnd_edges) {
      if (!has_cuff[u] || !has_cuff[v]) continue;
      const V3 e = b_pos[v] - b_pos[u];
      const float el = len3(e);
      if (el < 1e-5f * h_scale) continue;
      const V3 t_hat = e * (1.0f / el);
      bool bad_out = false, bad_in = false;
      for (int s = 0; s < kRoll - 1; ++s) {
        if (dot3(cuff_p[v][static_cast<size_t>(s)] - cuff_p[u][static_cast<size_t>(s)], t_hat) < 0.15f * el) bad_out = true;
      }
      if (dot3(cuff_p[v][kCuff - 1] - cuff_p[u][kCuff - 1], t_hat) < 0.15f * el) bad_in = true;
      if (bad_out || bad_in) {
        if (bad_out) { sc_out[u] *= 0.65f; sc_out[v] *= 0.65f; }
        if (bad_in)  { sc_in[u] *= 0.65f; sc_in[v] *= 0.65f; }
        rebuild_cuff_v(u); rebuild_cuff_v(v); any_fix = true;
      }
    }
    if (!any_fix) break;
  }

  // Coherently adjust dh_v to live skin triangle surface under s=0,1 so edge hugs skin flush!
  std::vector<float> dh_adj(nv, 0.0f);
  for (size_t i = 0u; i < nv; ++i) {
    if (!has_cuff[i]) continue;
    const float tw = 1.0f - clamp01(danger[i]);
    if (tw < 0.25f) continue;
    V3 q_loc = sk_q[i], n_loc = sk_n[i];
    float dn_loc = target_h0_v[i], dn_loc1 = target_h0_v[i];
    const bool ok0 = sk_proj.project(cuff_p[i][0], sk_n[i], h_scale, false, z_mid, q_loc, n_loc, dn_loc);
    const bool ok1 = sk_proj.project(cuff_p[i][1], sk_n[i], h_scale, false, z_mid, q_loc, n_loc, dn_loc1);
    if (ok0 || ok1) {
      const float dn_min = (ok0 && ok1) ? std::min(dn_loc, dn_loc1) : (ok0 ? dn_loc : dn_loc1);
      dh_adj[i] = clampf(target_h0_v[i] - dn_min, -0.00035f * h_scale, 0.0014f * h_scale);
    }
  }
  for (int it = 0; it < 4; ++it) {
    auto nxt = dh_adj;
    for (size_t i = 0u; i < nv; ++i) {
      if (!has_cuff[i] || ba[i].size() < 2u) continue;
      float acc = dh_adj[i] * 2.0f, wsum = 2.0f;
      for (uint32_t nb : ba[i]) { if (has_cuff[nb]) { acc += dh_adj[nb]; wsum += 1.0f; } }
      nxt[i] = std::max(dh_adj[i] * 0.85f, acc / wsum);
    }
    dh_adj.swap(nxt);
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!has_cuff[i]) continue;
    const float yh = m.verts[i].base_p.y / h_scale;
    const float strap_t = smoothstep01(1.26f, 1.34f, yh);
    const float dh_lo2 = (yh <= 1.02f) ? 0.00175f : (0.00145f * (1.0f - strap_t) + 0.00050f * strap_t);
    const float dh_hi2 = (yh <= 1.02f) ? 0.00540f : (0.00330f * (1.0f - strap_t) + 0.00092f * strap_t);
    dh_v[i] = clampf(dh_v[i] - dh_adj[i], dh_lo2 * h_scale, dh_hi2 * h_scale);
    rebuild_cuff_v(i);
    const V3 prev0 = cuff_p[i][0], prev1 = cuff_p[i][1];
    sk_proj.enforce_min_clearance(cuff_p[i][0], sk_n[i], h_scale, h_tuck_base);
    sk_proj.enforce_min_clearance(cuff_p[i][1], sk_n[i], h_scale, h_tuck_base);
    const V3 push0 = cuff_p[i][0] - prev0, push1 = cuff_p[i][1] - prev1;
    if (dot3(push0, push0) > 1e-12f || dot3(push1, push1) > 1e-12f) {
      const V3 push_m = (dot3(push1, push1) > dot3(push0, push0)) ? push1 : push0;
      cuff_p[i][2] = cuff_p[i][2] + push_m * 0.35f;
    }
  }

  std::vector<std::array<uint32_t, kCuff>> strip_v(nv);
  std::vector<uint8_t> strip_ready(nv, 0u);
  const uint32_t trim_v_begin = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t trim_i_begin = dst.indices.size();

  auto push_trim_v = [&](const auto& sv, const V3& pp, const V3& sn, float ao_v, uint8_t mat_id) -> uint32_t {
    const uint32_t idx = static_cast<uint32_t>(dst.positions.size() / 3u);
    dst.positions.insert(dst.positions.end(), {pp.x, pp.y, pp.z});
    dst.normals.insert(dst.normals.end(), {sn.x, sn.y, sn.z});
    dst.vertex_material.push_back(mat_id);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_v * 255.0f), 96L, 252L)));
    dst.vertex_joint_id.push_back(sv.jid_a);
    dst.vertex_joint_id_b.push_back(sv.jid_b);
    dst.vertex_joint_w_a.push_back(clamp01(sv.jw_a));
    return idx;
  };

  auto ensure_strip = [&](uint32_t vi) -> const std::array<uint32_t, kCuff>& {
    if (strip_ready[vi]) return strip_v[vi];
    strip_ready[vi] = 1u;
    const auto& sv = m.verts[vi];
    const float fw = smoothstep01(1.18f, 1.32f, sv.base_p.y / h_scale);
    for (int s = 0; s < kCuff; ++s) {
      const float ao_s = kLegAo[s] * (1.0f - fw) + kThinAo[s] * fw;
      strip_v[vi][static_cast<size_t>(s)] = push_trim_v(sv, cuff_p[vi][static_cast<size_t>(s)], sk_n[vi], ao_s, trim_mat);
    }
    return strip_v[vi];
  };

  for (const auto& [u, v] : m.bnd_edges) {
    if (!has_cuff[u] || !has_cuff[v]) continue;
    const V3 e_uv = b_pos[v] - b_pos[u];
    if (len3(e_uv) < 1e-7f * h_scale) continue;
    const auto& su = ensure_strip(u);
    const auto& sv = ensure_strip(v);
    const bool is_upper_e = (0.5f * (m.verts[u].base_p.y + m.verts[v].base_p.y) / h_scale) > 1.02f;
    const float zh_e = (0.5f * (m.verts[u].base_p.z + m.verts[v].base_p.z) - z_mid) / h_scale;
    const float tw_e_max = std::max(1.0f - clamp01(danger[u]), 1.0f - clamp01(danger[v]));
    const bool decouple_s2 = is_upper_e ? (tw_e_max > 0.12f) : (zh_e < 0.006f);
    for (int s = 0; s < kCuff - 1; ++s) {
      if (decouple_s2 && s == 2) continue;
      const uint32_t u0 = su[static_cast<size_t>(s)], u1 = su[static_cast<size_t>(s + 1)];
      const uint32_t v0 = sv[static_cast<size_t>(s)], v1 = sv[static_cast<size_t>(s + 1)];
      const V3 pu0{dst.positions[u0 * 3u], dst.positions[u0 * 3u + 1u], dst.positions[u0 * 3u + 2u]};
      const V3 pv0{dst.positions[v0 * 3u], dst.positions[v0 * 3u + 1u], dst.positions[v0 * 3u + 2u]};
      const V3 pv1{dst.positions[v1 * 3u], dst.positions[v1 * 3u + 1u], dst.positions[v1 * 3u + 2u]};
      const V3 pu1{dst.positions[u1 * 3u], dst.positions[u1 * 3u + 1u], dst.positions[u1 * 3u + 2u]};
      if (len3(cross3(pv0 - pu0, pv1 - pu0)) > 1e-11f) dst.indices.insert(dst.indices.end(), {u0, v0, v1});
      if (len3(cross3(pv1 - pu0, pu1 - pu0)) > 1e-11f) dst.indices.insert(dst.indices.end(), {u0, v1, u1});
    }
  }
  if (out_skirt_vid) {
    out_skirt_vid->assign(nv, 0xFFFFFFFFu);
    for (size_t i = 0u; i < nv; ++i) if (strip_ready[i]) (*out_skirt_vid)[i] = strip_v[i][kCuff - 1];
  }

  const uint32_t cuff_v_end = static_cast<uint32_t>(dst.positions.size() / 3u);
  if (cuff_v_end > trim_v_begin) {
    std::vector<V3> n_acc(cuff_v_end - trim_v_begin, {0.0f, 0.0f, 0.0f});
    for (size_t ti = trim_i_begin; ti + 2u < dst.indices.size(); ti += 3u) {
      const uint32_t a = dst.indices[ti], b = dst.indices[ti + 1u], c = dst.indices[ti + 2u];
      const V3 pa{dst.positions[a * 3u], dst.positions[a * 3u + 1u], dst.positions[a * 3u + 2u]};
      const V3 pb{dst.positions[b * 3u], dst.positions[b * 3u + 1u], dst.positions[b * 3u + 2u]};
      const V3 pc{dst.positions[c * 3u], dst.positions[c * 3u + 1u], dst.positions[c * 3u + 2u]};
      const V3 fn = cross3(pb - pa, pc - pa);
      if (len3(fn) < 1e-11f) continue;
      for (uint32_t vi_t : {a, b, c}) {
        if (vi_t >= trim_v_begin && vi_t < cuff_v_end) n_acc[vi_t - trim_v_begin] = n_acc[vi_t - trim_v_begin] + fn;
      }
    }
    for (uint32_t vi_t = trim_v_begin; vi_t < cuff_v_end; ++vi_t) {
      if (len3(n_acc[vi_t - trim_v_begin]) > 1e-10f) {
        const V3 nn = norm3(n_acc[vi_t - trim_v_begin]);
        dst.normals[vi_t * 3u] = nn.x; dst.normals[vi_t * 3u + 1u] = nn.y; dst.normals[vi_t * 3u + 2u] = nn.z;
      }
    }
  }
}

}  // namespace bs::anatomy::clothing_detail
