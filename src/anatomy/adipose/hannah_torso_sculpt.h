// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Modular Hannah Moeller (22y youthful female) torso, clavicle, sternum, ribcage,
 * back, bare-breast IMF/upper-pole, and lumbar/gluteal S-curve sculptural header.
 *
 * Strictly isolated to youthful 22y female Hannah (`youth_w == 1.0` at age 22y);
 * immediately returns when `youth_w <= 1e-5f`, guaranteeing exact 0.000000 mm drift
 * on all 90y geriatric poses, males, and every other character preset.
 *
 * All landmarks are C2-smooth, bilaterally symmetric in `|x|`, and strictly zero at
 * wrist/ankle cuffs and the upper neck collar weld (`yn >= 1.468`).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/adipose/adipose_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace adipose_detail {
namespace hannah_torso_detail {

inline float sqf(float v) noexcept { return v * v; }

inline float g2(float u, float v) noexcept { return std::exp(-(u * u + v * v)); }

/// Shared S-curved feminine clavicle centerline height in normalized stature coords (`yn`).
/// Aligned with the post-frame CT clavicle trajectory (`yn ~ 1.404..1.416`).
inline float clav_line_y(float axn) noexcept {
  const float sweep = smoothstep01(0.020f, 0.125f, axn);
  const float scurve = std::sin(clamp01((axn - 0.016f) / 0.112f) * kPi);
  return 1.4030f + 0.0115f * sweep + 0.0014f * scurve;
}

}  // namespace hannah_torso_detail

/// Youthful 22y Hannah anterior chest, clavicles, suprasternal notch, supra/infraclavicular
/// fossae, sternal planes, deltopectoral groove, breast IMF & upper/lower-pole teardrop
/// transition, lower ribcage/oblique taper, linea alba/rectus planes, and posterior
/// scapular spine / erector spinae / latissimus anatomical contouring.
/// Strictly 0.000000 mm drift when `youth_w <= 1e-5f` (90y geriatric, males, other presets).
inline void apply_hannah_torso_chest_back_sculpt(
    std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff,
    float st_scale,
    float youth_w,
    std::vector<float>& extra_shadow,
    double* out_max_amp_mm = nullptr) {
  if (youth_w <= 1e-5f) return;
  const size_t nv = pts_sat.size();
  if (nv == 0u || nrm_sat.size() != nv || pr_clean.size() != nv || is_cuff.size() != nv ||
      extra_shadow.size() != nv) {
    return;
  }
  using namespace hannah_torso_detail;
  const float inv_sc = 1.0f / std::max(0.5f, st_scale);
  const float w_scale = youth_w * st_scale;

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (is_cuff[i] || pr_clean[i] != 0u) continue;
      const V3& p = pts_sat[i];
      const V3& n = nrm_sat[i];
      const float yn = p.y * inv_sc;
      const float axn = std::fabs(p.x) * inv_sc;
      const float zn = p.z * inv_sc;
      if (yn < 0.91f || yn > 1.470f) continue;

      // Strict 0.0000 mm guard below HeadFace neck collar weld and above open wrist/ankle rings
      const float neck_safe = 1.0f - smoothstep01(1.448f, 1.466f, yn);
      if (neck_safe <= 1e-5f) continue;

      float disp = 0.0f;  // Outward meters along surface normal (positive = prouder, negative = hollow)
      float ao_drop = 0.0f;

      // -------------------------------------------------------------------------------------
      // 1. Delicate Feminine Collarbones, Suprasternal Notch & Decolletage (yn 1.30..1.45)
      // -------------------------------------------------------------------------------------
      if (yn > 1.310f && yn < 1.460f && zn > -0.018f && (n.z > 0.02f || n.y > 0.08f)) {
        const float ant_cl = smoothstep01(-0.012f, 0.022f, zn) * smoothstep01(0.04f, 0.34f, n.z) * neck_safe;
        const float y_clav = clav_line_y(axn);

        // Crisp subtle S-curve clavicle ridge (+1.8..2.8 mm), sternoclavicular fullness
        const float clav_x = smoothstep01(0.012f, 0.030f, axn) * (1.0f - smoothstep01(0.124f, 0.148f, axn));
        const float clav_taper = 1.0f - 0.18f * smoothstep01(0.068f, 0.128f, axn);
        const float sc_head = std::exp(-sqf((axn - 0.022f) / 0.0110f)) * std::exp(-sqf((yn - (y_clav - 0.001f)) / 0.0105f));
        const float clav_ridge = std::exp(-sqf((yn - y_clav) / 0.0090f)) * clav_x * clav_taper * (0.90f + 0.35f * sc_head);

        // Suprasternal (jugular) notch (-2.2 mm): delicate hollow between sternal heads
        const float jug_notch = std::exp(-sqf(axn / 0.0155f)) * std::exp(-sqf((yn - (y_clav - 0.002f)) / 0.0125f)) * ant_cl;

        // Gentle supraclavicular fossa directly above clavicle (-2.6..3.2 mm net)
        const float sup_x = smoothstep01(0.028f, 0.046f, axn) * (1.0f - smoothstep01(0.096f, 0.124f, axn));
        const float sup_mask = smoothstep01(-0.012f, 0.016f, zn) * smoothstep01(-0.03f, 0.28f, n.z + 0.65f * n.y) * neck_safe;
        const float sup_fossa = std::exp(-sqf((yn - (y_clav + 0.0195f)) / 0.0125f)) * sup_x * sup_mask;

        // Gentle infraclavicular fossa directly below clavicle (-2.4..2.9 mm)
        const float inf_x = smoothstep01(0.022f, 0.042f, axn) * (1.0f - smoothstep01(0.094f, 0.124f, axn));
        const float inf_fossa = std::exp(-sqf((yn - (y_clav - 0.0235f)) / 0.0155f)) * inf_x * ant_cl;

        // Subtle sternum manubrium/body plane & delicate pectoral-sternal transition
        const float stern_plane = std::exp(-sqf(axn / 0.0165f)) *
                                  smoothstep01(1.302f, 1.336f, yn) * (1.0f - smoothstep01(1.394f, 1.422f, yn)) * ant_cl;
        const float manub_face = g2((axn - 0.016f) / 0.016f, (yn - (y_clav - 0.014f)) / 0.020f) * ant_cl;
        const float pec_stern_edge = std::exp(-sqf((axn - 0.038f) / 0.021f)) *
                                     std::exp(-sqf((yn - (y_clav - 0.044f)) / 0.028f)) * ant_cl;

        // Soft Mohrenheim deltopectoral groove (-1.3..1.8 mm along ax ~ 0.095..0.115, yn ~ 1.34..1.41)
        const float dp_x = 0.104f + 0.010f * clamp01((yn - 1.335f) / 0.075f);
        const float dp_env = smoothstep01(1.330f, 1.350f, yn) * (1.0f - smoothstep01(1.398f, 1.424f, yn)) *
                             smoothstep01(-0.005f, 0.028f, zn);
        const float dp_groove = std::exp(-sqf((axn - dp_x) / 0.0140f)) * dp_env;
        const float pec_soft = std::exp(-sqf((axn - 0.078f) / 0.024f)) *
                               std::exp(-sqf((yn - 1.350f) / 0.030f)) * smoothstep01(0.004f, 0.034f, zn);

        disp += 0.00265f * clav_ridge - 0.00135f * jug_notch - 0.00255f * sup_fossa - 0.00245f * inf_fossa -
                0.00095f * stern_plane + 0.00045f * manub_face + 0.00040f * pec_stern_edge -
                0.00165f * dp_groove + 0.00045f * pec_soft;
        ao_drop += 0.065f * sup_fossa + 0.070f * inf_fossa + 0.055f * jug_notch + 0.065f * dp_groove +
                   0.040f * stern_plane;
      }

      // -------------------------------------------------------------------------------------
      // 2. Natural Bare Breast Shape & Subtle Inframammary Fold (IMF) (yn 1.12..1.34)
      // -------------------------------------------------------------------------------------
      if (yn > 1.115f && yn < 1.345f && zn > 0.040f && n.z > 0.04f && axn < 0.155f) {
        const float bust_z = smoothstep01(0.044f, 0.078f, zn) * smoothstep01(0.08f, 0.44f, n.z);

        // Subtle curved inframammary crease fold (-1.9..2.1 mm net tucked under lower breast hemisphere)
        const float y_imf = 1.173f + 0.011f * smoothstep01(0.068f, 0.126f, axn);
        const float imf_x = smoothstep01(0.032f, 0.054f, axn) * (1.0f - smoothstep01(0.112f, 0.138f, axn));
        const float imf_fold = std::exp(-sqf((yn - y_imf) / 0.0115f)) * imf_x * bust_z;

        // Soft upper-pole fullness transition into pectoral / infraclavicular plane (+1.0 mm)
        const float up_pole = g2((axn - 0.076f) / 0.048f, (yn - 1.282f) / 0.038f) * bust_z;
        // Convex lower-pole natural teardrop fullness (+1.1 mm, above IMF)
        const float lo_pole = g2((axn - 0.076f) / 0.038f, (yn - 1.202f) / 0.024f) * bust_z;
        // Soft inter-mammary sternal cleft (-0.5 mm) & gentle lateral breast tail (+0.6 mm)
        const float stern_cleft = g2(axn / 0.018f, (yn - 1.242f) / 0.040f) * bust_z;
        const float lat_tail = g2((axn - 0.106f) / 0.025f, (yn - 1.225f) / 0.034f) * bust_z;

        disp += 0.00115f * up_pole + 0.00115f * lo_pole - 0.00235f * imf_fold -
                0.00055f * stern_cleft + 0.00065f * lat_tail;
        ao_drop += 0.085f * imf_fold + 0.025f * stern_cleft;
      }

      // -------------------------------------------------------------------------------------
      // 3. Ribcage Taper, Athletic Obliques & Gentle Linea Alba / Rectus Planes
      // -------------------------------------------------------------------------------------
      // 3A. Lateral costal arch & external oblique taper (ax ~ 0.11..0.145, yn ~ 1.04..1.24)
      if (yn > 1.020f && yn < 1.265f && axn > 0.090f && axn < 0.160f) {
        const float side_mask = smoothstep01(0.078f, 0.116f, axn) * (1.0f - smoothstep01(0.144f, 0.165f, axn)) *
                                smoothstep01(-0.038f, 0.012f, zn) * (1.0f - smoothstep01(0.055f, 0.085f, zn));
        const float subcost_taper = g2((axn - 0.132f) / 0.018f, (yn - 1.145f) / 0.042f) * side_mask;
        const float costal_arch = g2((axn - 0.134f) / 0.017f, (yn - 1.210f) / 0.034f) * side_mask;
        const float x_ob = 0.115f - 0.010f * clamp01((1.120f - yn) / 0.075f);
        const float oblique_sweep = g2((axn - x_ob) / 0.016f, (yn - 1.078f) / 0.048f) * side_mask;

        disp += -0.00120f * subcost_taper + 0.00080f * costal_arch + 0.00080f * oblique_sweep;
        ao_drop += 0.040f * subcost_taper;
      }

      // 3B. Subtle living linea alba & rectus / semilunaris planes (0.5..1.1 mm relief, never six-pack)
      if (yn > 0.945f && yn < 1.165f && zn > 0.055f && n.z > 0.05f && axn < 0.105f) {
        const float y_abd = smoothstep01(0.955f, 1.002f, yn) * (1.0f - smoothstep01(1.112f, 1.158f, yn));
        const float z_abd = smoothstep01(0.064f, 0.092f, zn) * smoothstep01(0.10f, 0.46f, n.z);
        const float alba = std::exp(-sqf(axn / 0.0125f)) * y_abd * z_abd;
        const float semil = std::exp(-sqf((axn - 0.054f) / 0.015f)) * y_abd * z_abd;
        const float rectus = std::exp(-sqf((axn - 0.027f) / 0.015f)) * y_abd * z_abd;

        disp += -0.00070f * alba - 0.00060f * semil + 0.00050f * rectus;
        ao_drop += 0.045f * alba + 0.035f * semil;
      }

      // -------------------------------------------------------------------------------------
      // 4. Back Anatomy: Scapular Spine, Erector Spinae Lumbar Hollow & Latissimus Contour
      // -------------------------------------------------------------------------------------
      if (yn > 0.960f && yn < 1.430f && zn < -0.014f && n.z < -0.04f) {
        const float post_b = smoothstep01(-0.024f, -0.066f, zn) * smoothstep01(0.08f, 0.42f, -n.z) * neck_safe;
        if (post_b > 1e-4f) {
          const float y_sp = 1.336f + 0.032f * clamp01((axn - 0.046f) / 0.074f);
          const float scap_sp = std::exp(-sqf((yn - y_sp) / 0.0145f)) *
                                smoothstep01(0.044f, 0.062f, axn) * (1.0f - smoothstep01(0.112f, 0.136f, axn)) * post_b;
          const float scap_bl = g2((axn - 0.080f) / 0.028f, (yn - 1.310f) / 0.044f) * post_b;
          const float scap_tr = g2((axn - 0.044f) / 0.015f, (yn - 1.275f) / 0.040f) * post_b;
          const float scap_inf = g2((axn - 0.078f) / 0.018f, (yn - 1.242f) / 0.020f) * post_b;

          const float sp_env = smoothstep01(0.995f, 1.045f, yn) * (1.0f - smoothstep01(1.220f, 1.280f, yn)) * post_b;
          const float furrow = std::exp(-sqf(axn / 0.017f)) * sp_env;
          const float erect = std::exp(-sqf((axn - 0.038f) / 0.019f)) * sp_env;
          const float lat_m = g2((axn - 0.104f) / 0.026f, (yn - 1.225f) / 0.052f) *
                              smoothstep01(-0.010f, -0.042f, zn) * (1.0f - smoothstep01(0.130f, 0.154f, axn));

          // Outward posterior (+disp along -Z normal): ridges positive, troughs/hollows negative
          disp += 0.00150f * scap_sp + 0.00100f * scap_bl - 0.00090f * scap_tr + 0.00090f * scap_inf -
                  0.00110f * furrow + 0.00125f * erect + 0.00100f * lat_m;
          ao_drop += 0.055f * scap_tr + 0.060f * furrow;
        }
      }

      if (std::fabs(disp) > 1e-7f) {
        const float d_m = disp * w_scale;
        pts_sat[i] = pts_sat[i] + n * d_m;
        if (out_max_amp_mm != nullptr) {
          const double mm = std::fabs(static_cast<double>(d_m)) * 1000.0;
          if (mm > *out_max_amp_mm) *out_max_amp_mm = mm;
        }
      }
      if (ao_drop > 0.005f) {
        extra_shadow[i] = std::min(0.26f, extra_shadow[i] + ao_drop * youth_w);
      }
    }
  }, 1024u);
}

/// Youthful 22y Hannah natural feminine lumbar lordosis transition, thoracolumbar S-curve,
/// subtle anterior subcostal/abdominal wall contouring, and sacral-gluteal S-curve polish.
/// Hooked in `adipose_body_envelope.cpp` (`refine_hannah_lower_body_and_glute_sat`).
/// Strictly 0.000000 mm drift when `youth_w <= 1e-5f` (90y geriatric, males, other presets).
inline void apply_hannah_torso_lumbar_glute_sculpt(
    std::vector<V3>& pts_sat,
    const std::vector<V3>& nrm_sat,
    const std::vector<uint8_t>& pr_clean,
    const std::vector<uint8_t>& is_cuff,
    float st_scale,
    float youth_w,
    std::vector<float>& extra_shadow,
    double* out_max_amp_mm = nullptr) {
  if (youth_w <= 1e-5f) return;
  const size_t nv = pts_sat.size();
  if (nv == 0u || nrm_sat.size() != nv || pr_clean.size() != nv || is_cuff.size() != nv ||
      extra_shadow.size() != nv) {
    return;
  }
  using namespace hannah_torso_detail;
  const float inv_sc = 1.0f / std::max(0.5f, st_scale);
  const float w_scale = youth_w * st_scale;

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (is_cuff[i] || pr_clean[i] != 0u) continue;
      const V3& p = pts_sat[i];
      const V3& n = nrm_sat[i];
      const float yn = p.y * inv_sc;
      const float axn = std::fabs(p.x) * inv_sc;
      const float zn = p.z * inv_sc;
      if (yn < 0.840f || yn > 1.190f) continue;

      float disp = 0.0f;
      float ao_drop = 0.0f;

      // A. Posterior natural female lumbar lordosis, thoracolumbar flow & sacral-gluteal S-curve
      if (zn < -0.020f && n.z < -0.04f) {
        const float post_w = smoothstep01(-0.022f, -0.048f, zn) * smoothstep01(0.10f, 0.40f, -n.z);
        if (post_w > 1e-4f) {
          const float lumb_h = g2(axn / 0.068f, (yn - 1.080f) / 0.052f) * post_w;
          const float thor_lo = g2(axn / 0.078f, (yn - 1.162f) / 0.040f) * post_w;
          const float sacral_dip = g2(axn / 0.065f, (yn - 0.952f) / 0.032f) * post_w;
          const float glute_s = g2((axn - 0.068f) / 0.052f, (yn - 0.878f) / 0.042f) * post_w *
                                smoothstep01(0.015f, 0.045f, axn);

          // Outward posterior (+disp along -Z normal): deeper lumbar lordosis hollow positive,
          // sacral-dip softening negative, upper gluteal S-curve positive
          disp += 0.00115f * lumb_h + 0.00095f * thor_lo - 0.00065f * sacral_dip + 0.00085f * glute_s;
          ao_drop += 0.050f * lumb_h + 0.040f * sacral_dip;
        }
      }

      // B. Anterior subtle subcostal/abdominal wall relief (softens straight cylindrical side profile)
      if (zn > 0.040f && n.z > 0.08f && axn < 0.145f) {
        const float ant_w = smoothstep01(0.044f, 0.080f, zn) * smoothstep01(0.14f, 0.48f, n.z) *
                            (1.0f - smoothstep01(0.105f, 0.144f, axn));
        if (ant_w > 1e-4f) {
          const float subcost_ant = g2(axn / 0.085f, (yn - 1.112f) / 0.038f) * ant_w;
          const float low_abd = g2(axn / 0.080f, (yn - 0.985f) / 0.044f) * ant_w;
          const float hypogast = g2(axn / 0.068f, (yn - 0.922f) / 0.036f) * ant_w;

          disp += -0.00060f * subcost_ant - 0.00045f * low_abd + 0.00055f * hypogast;
          ao_drop += 0.025f * subcost_ant + 0.020f * low_abd;
        }
      }

      if (std::fabs(disp) > 1e-7f) {
        const float d_m = disp * w_scale;
        pts_sat[i] = pts_sat[i] + n * d_m;
        if (out_max_amp_mm != nullptr) {
          const double mm = std::fabs(static_cast<double>(d_m)) * 1000.0;
          if (mm > *out_max_amp_mm) *out_max_amp_mm = mm;
        }
      }
      if (ao_drop > 0.005f) {
        extra_shadow[i] = std::min(0.26f, extra_shadow[i] + ao_drop * youth_w);
      }
    }
  }, 1024u);
}

}  // namespace adipose_detail
}  // namespace bs::anatomy
