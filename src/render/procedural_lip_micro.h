// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Cinema-grade procedural vermilion lip micro-relief (radial contour-perpendicular
 * lip plicae) and wet-dry mucosal transition gradient (chromophores, cavity occlusion,
 * and specular moisture/roughness lift).
 *
 * Strictly scoped to the vermilion cushion, outer white-roll border, and soft oral
 * commissures so non-lip facial skin remains 100% invariant.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace bs::render::lip_micro {

namespace detail {

constexpr float kPi = 3.14159265358979323846f;

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float mixf(float a, float b, float t) noexcept { return a + (b - a) * t; }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline float hash21(int ix, int iy, uint32_t seed) noexcept {
  const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                              static_cast<uint32_t>(iy) * 668265263u ^ seed);
  return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float vnoise2(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  const float a = hash21(ix, iy, seed);
  const float b = hash21(ix + 1, iy, seed);
  const float c = hash21(ix, iy + 1, seed);
  const float d = hash21(ix + 1, iy + 1, seed);
  return mixf(mixf(a, b, ux), mixf(c, d, ux), uy);
}

inline float fbm2(float x, float y, uint32_t seed, int octaves) noexcept {
  float sum = 0.0f;
  float amp = 0.52f;
  float norm = 0.0f;
  float freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise2(x * freq, y * freq, seed + static_cast<uint32_t>(o * 1013));
    norm += amp;
    freq *= 2.07f;
    amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}

}  // namespace detail

/// Applies radial contour-perpendicular vermilion lip micro-grooves (lip plicae) and
/// a biophysical wet-dry mucosal transition gradient across height, micro-cavity AO,
/// chromophores (melanin, hemoglobin, pheomelanin balance), follicular/contact AO,
/// and specular moisture (sebum channel).
inline void apply_vermilion_micro_and_wet_gradient(
    float u,
    float v,
    float vermilion_01,
    float white_roll_01,
    float stomion_ao,
    float commissure_ao,
    float base_fissure_h,
    uint32_t seed,
    float age_years,
    bool is_male,
    float han_ath,
    float& h,
    float& occ,
    float& mel,
    float& hb,
    float& pheo_bal,
    float& px_foll_ao,
    float& sebum) noexcept {
  const float du = u - 0.5000f;
  const float adu = std::fabs(du);
  if (adu > 0.068f || v < 0.304f || v > 0.410f) return;

  // Exact curved stomion centerline and local upper/lower vermilion half-heights
  const float x_n = detail::clamp01(adu / 0.0492f);
  const float v_stom = 0.3500f - 0.0003f * x_n * x_n -
                       0.0005f * std::exp(-std::pow(adu / 0.0085f, 2.0f));
  const float dv = v - v_stom;
  const float adv = std::fabs(dv);
  const bool is_upper = (dv >= 0.0f);

  const float bow_peaks = 0.0022f * std::exp(-std::pow((adu - 0.0098f) / 0.0072f, 2.0f)) -
                          0.0014f * std::exp(-std::pow(adu / 0.0058f, 2.0f));
  const float env_up = std::pow(std::max(0.0f, 1.0f - x_n * x_n), 1.42f);
  const float env_lo = std::pow(std::max(0.0f, 1.0f - x_n * x_n), 0.80f);
  const float h_up = std::max(0.0052f, 0.0258f * env_up + bow_peaks * (1.0f - 0.80f * x_n));
  const float h_lo = std::max(0.0062f, 0.0385f * env_lo);

  // Normalized radial coordinate from inner wet contact line (0.0) to outer vermilion border (1.0)
  const float rho_v = detail::clamp01(adv / (is_upper ? h_up : h_lo));

  // Biophysical age & sex hydration modifiers
  const float age_01 = detail::clamp01((age_years - 22.0f) / 62.0f);
  const float ger_dry = 1.0f - 0.56f * detail::smoothstep01(60.0f, 90.0f, age_years);
  const float male_damp = is_male ? 0.78f : 1.0f;

  // 1. Wet-Dry Mucosal Zone Partitioning:
  //    - wet_inner: smooth hydrated inner contact roll & lower-lip wet pillow (strongest near center)
  //    - dry_outer: keratinized dry outer vermilion where radial lip plicae & satin roughness live
  const float lat_wet_taper = 1.0f - 0.62f * detail::smoothstep01(0.026f, 0.045f, adu);
  const float wet_lo_bias = is_upper ? 0.82f : 1.08f;
  const float wet_inner = detail::clamp01(
      (1.0f - detail::smoothstep01(0.05f, 0.36f, rho_v)) * lat_wet_taper * wet_lo_bias) * vermilion_01;
  const float dry_env = detail::smoothstep01(0.16f, 0.48f, rho_v) *
                        (1.0f - detail::smoothstep01(0.84f, 1.00f, rho_v)) * vermilion_01;
  const float dry_outer = detail::smoothstep01(0.24f, 0.62f, rho_v) * vermilion_01;

  // 2. Contour-Perpendicular Radial Vermilion Lip Micro-Grooves (Lip Plicae):
  //    Strongest across the dry outer vermilion, smoothly vanishing onto the moist inner wet-line!
  if (vermilion_01 > 0.005f) {
    // Smoothly damp legacy inner wet-line coarse fissures so hydrated mucosa stays plump and silky
    const float inner_smooth_k = (0.72f * wet_inner + 0.14f * stomion_ao * vermilion_01) *
                                 (1.0f - 0.35f * age_01);
    h -= base_fissure_h * 0.88f * detail::clamp01(inner_smooth_k);

    if (dry_env > 0.004f) {
      // Radial fan coordinate aligned perpendicular to the curved vermilion boundary contour
      const float fan_k = is_upper ? 0.88f : 0.70f;
      const float fan_scale = 1.0f + fan_k * (adv / 0.024f) + 0.16f * rho_v * rho_v;
      const float u_rad = du * fan_scale;

      // Subtle organic domain warp & irregular bifurcation modulation (zero synthetic sine bars!)
      const float warp_lo = (detail::fbm2(u_rad * 92.0f, dv * 52.0f, seed + 6101u, 3) - 0.5f) * 0.0020f;
      const float warp_hi = (detail::vnoise2(u_rad * 255.0f, dv * 118.0f, seed + 6133u) - 0.5f) * 0.00068f;
      const float u_w = u_rad + warp_lo + warp_hi;

      const float ph_mod1 = (detail::fbm2(u_rad * 64.0f + 1.7f, dv * 36.0f, seed + 6173u, 2) - 0.5f) * 2.1f;
      const float ph_mod2 = (detail::vnoise2(u_rad * 180.0f - 2.3f, dv * 88.0f, seed + 6199u) - 0.5f) * 2.5f;
      const float break_m = detail::smoothstep01(
          0.22f, 0.78f, detail::fbm2(u_rad * 115.0f + 4.1f, dv * 85.0f - 1.9f, seed + 6229u, 2));

      // Multi-scale vertical plicae hierarchy (primary ~1.5 mm, secondary ~0.8 mm, fine ~0.45 mm)
      const float s1 = std::fabs(std::sin(u_w * 435.0f + ph_mod1));
      const float s2 = std::fabs(std::sin((u_w + warp_hi * 1.35f) * 865.0f + ph_mod2));
      const float s3 = std::fabs(std::sin((u_w - warp_hi * 0.85f) * 1440.0f + ph_mod1 * 1.4f));

      // Delicate narrow furrows framed by plump softly rounded micro-pillows
      const float g1 = std::pow(1.0f - s1, 2.5f) * (0.62f + 0.38f * break_m);
      const float g2 = std::pow(1.0f - s2, 2.7f) * (0.42f + 0.58f * (1.0f - break_m * 0.65f));
      const float g3 = std::pow(1.0f - s3, 2.9f) * 0.28f;
      const float pillow_crest = std::pow(s1, 0.52f) * (0.78f + 0.22f * s2);

      const float lip_side_amp = is_upper ? 0.86f : 1.14f;
      const float age_amp = 1.0f + 0.34f * age_01;
      const float plica_amp = dry_env * lip_side_amp * age_amp;
      const float groove_tot = detail::clamp01(g1 * 0.58f + g2 * 0.29f + g3 * 0.13f);

      h += (pillow_crest * 0.135f - (g1 * 0.310f + g2 * 0.155f + g3 * 0.068f)) * plica_amp;
      occ *= (1.0f - groove_tot * (0.115f + 0.045f * age_01) * plica_amp);
      occ = detail::clamp01(occ + pillow_crest * 0.024f * plica_amp);

      // Living micro-grooves exhibit warm rosy dermal depth (never grey/black cracks)
      hb += groove_tot * 0.026f * plica_amp * ger_dry;
      sebum = detail::clamp01(sebum + (pillow_crest * 0.055f - groove_tot * 0.075f) * plica_amp * ger_dry);
    }

    // 3. Natural Wet-Dry Mucosal Specular & Chromophore Transition Gradient:
    //    - Dry outer vermilion: warm rose-nude satin micro-roughness (sebum ~ 0.20..0.32)
    //    - Moist inner wet-line: slightly glossier hydrated rosy pink sheen (sebum ~ 0.62..0.76)
    const float dry_target_seb = detail::mixf(0.24f, 0.29f, han_ath) * male_damp * ger_dry;
    const float wet_target_seb = detail::mixf(0.64f, 0.74f, han_ath) * male_damp * ger_dry;
    const float wet_blend = detail::clamp01(wet_inner * 0.86f);
    const float dry_blend = detail::clamp01(dry_outer * (1.0f - wet_inner) * 0.80f);

    sebum = detail::mixf(sebum, std::min(sebum, dry_target_seb + 0.03f * (is_upper ? 0.0f : 1.0f)), dry_blend);
    sebum = detail::mixf(sebum, std::max(sebum, wet_target_seb), wet_blend);

    // Subtle warm rose-nude outer vermilion transitioning to hydrated rosy-pink inner mucosa
    mel += (0.010f * dry_outer - 0.016f * wet_inner * ger_dry) * (0.75f + 0.25f * han_ath);
    hb += (0.068f * wet_inner * ger_dry - 0.018f * dry_outer) * (0.80f + 0.20f * han_ath);
    pheo_bal += (0.026f * dry_outer - 0.030f * wet_inner * ger_dry) * (0.75f + 0.25f * han_ath);

    // Keep moist inner contact line free of crushed black cavity occlusion (prevents POM/micro-disp trench!)
    const float contact_soft = detail::clamp01(wet_inner * 0.80f + stomion_ao * vermilion_01 * 0.65f);
    if (contact_soft > 0.02f) {
      const float occ_floor = detail::mixf(0.84f, 0.90f, han_ath);
      occ = detail::mixf(occ, std::max(occ, occ_floor), contact_soft * 0.75f);
    }
  }

  // 4. Delicate Cupid's Bow White-Roll Highlight & Soft Outer Border Feathering:
  if (white_roll_01 > 0.005f) {
    const float upper_bow = detail::smoothstep01(v_stom + 0.003f, v_stom + 0.010f, v) *
                            (1.0f - detail::smoothstep01(0.016f, 0.032f, adu));
    const float roll_w = white_roll_01 * upper_bow;
    h += 0.042f * roll_w;
    occ = detail::clamp01(occ + 0.028f * roll_w);
    sebum = detail::clamp01(sebum + 0.038f * roll_w * ger_dry);
  }

  // 5. Soft Warm Oral-Commissure Dimple Shadow (replaces stark dark slits at mouth corners!):
  if (commissure_ao > 0.01f) {
    const float comm_warm = commissure_ao * (1.0f - detail::smoothstep01(0.052f, 0.062f, adu));
    hb += 0.032f * comm_warm * (0.65f + 0.35f * han_ath) * ger_dry;
    pheo_bal += 0.022f * comm_warm * (0.65f + 0.35f * han_ath);
    // Keep lateral corner occlusion warm and soft instead of black
    occ = detail::mixf(occ, std::max(occ, 0.84f), comm_warm * 0.55f);
    // Keep px_foll_ao strictly bounded outside mouth so stomion cheek-bleed test remains clean
    px_foll_ao = std::max(0.0f, px_foll_ao);
  }
}

}  // namespace bs::render::lip_micro
