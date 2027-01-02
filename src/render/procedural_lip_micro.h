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

  // Biophysical age & sex hydration modifiers (ger_lip_01 == 0.0000 for 22y Hannah and all <= 62y!)
  const float age_01 = detail::clamp01((age_years - 22.0f) / 62.0f);
  const float ger_lip_01 = detail::smoothstep01(62.0f, 90.0f, age_years);
  const float ger_dry = 1.0f - 0.62f * ger_lip_01;
  const float male_damp = is_male ? 0.78f : 1.0f;

  // 1. Wet-Dry Mucosal Zone Partitioning:
  //    - wet_inner: smooth hydrated inner mucosal roll & wet-dry cushion transition
  //    - sulci_env: irregular radial lip micro-sulci denser near the wet-dry line (`rho_v ~ 0.10..0.56`)
  //      and progressively smoother toward the outer vermilion border (`rho_v ~ 0.60..0.94`) on young lips!
  //    - dry_outer: keratinized outer vermilion satin cushion
  const float lat_wet_taper = 1.0f - 0.60f * detail::smoothstep01(0.025f, 0.045f, adu);
  const float wet_lo_bias = is_upper ? 0.80f : 1.12f;
  const float wet_inner = detail::clamp01(
      (1.0f - detail::smoothstep01(0.04f, 0.34f, rho_v)) * lat_wet_taper * wet_lo_bias) * vermilion_01;
  const float wet_dry_band = detail::smoothstep01(0.07f, 0.19f, rho_v) *
                             (1.0f - detail::smoothstep01(0.40f, 0.70f, rho_v));
  const float sulci_in = detail::smoothstep01(0.06f, 0.18f, rho_v);
  const float sulci_out = 1.0f - detail::smoothstep01(0.54f + 0.30f * ger_lip_01, 0.91f + 0.08f * ger_lip_01, rho_v);
  const float sulci_env = sulci_in * sulci_out * vermilion_01;
  const float dry_outer = detail::smoothstep01(0.24f, 0.62f, rho_v) * vermilion_01;

  // 2. Irregular Radial Vermilion Lip Micro-Sulci & Lower-Lip Cushion Moisture Highlight:
  //    Denser organic branching creases near the wet-dry line, smoothing softly toward the outer border,
  //    with realistic dry fissuring boost for 90y aging while keeping 22y Hannah lush and natural.
  if (vermilion_01 > 0.005f) {
    // Damp legacy coarse fissures right on the inner stomion contact seam AND along the smooth young outer border
    const float border_smooth_y = detail::smoothstep01(0.62f, 0.94f, rho_v) * (1.0f - 0.78f * ger_lip_01);
    const float inner_smooth_k = (0.64f * wet_inner + 0.16f * stomion_ao * vermilion_01 + 0.42f * border_smooth_y) *
                                 (1.0f - 0.35f * age_01);
    h -= base_fissure_h * 0.82f * detail::clamp01(inner_smooth_k);

    float pillow_crest = 0.0f;
    float groove_tot = 0.0f;
    if (sulci_env > 0.004f) {
      // Radial fan coordinate aligned perpendicular to the curved vermilion boundary contour
      const float fan_k = is_upper ? 0.90f : 0.74f;
      const float fan_scale = 1.0f + fan_k * (adv / 0.024f) + 0.18f * rho_v * rho_v;
      const float u_rad = du * fan_scale;

      // Multi-scale organic domain warp + subtle radial-depth curvature (eliminates regular sine bars!)
      const float warp_lo = (detail::fbm2(u_rad * 86.0f, dv * 56.0f, seed + 6101u, 3) - 0.5f) * 0.0024f;
      const float warp_hi = (detail::vnoise2(u_rad * 265.0f, dv * 124.0f, seed + 6133u) - 0.5f) * 0.00076f;
      const float rad_bend = std::sin(u_rad * 190.0f + 1.2f) * 0.00042f * rho_v;
      const float u_w = u_rad + warp_lo + warp_hi + rad_bend;

      const float ph_mod1 = (detail::fbm2(u_rad * 62.0f + 1.7f, dv * 40.0f, seed + 6173u, 2) - 0.5f) * 2.4f;
      const float ph_mod2 = (detail::vnoise2(u_rad * 195.0f - 2.3f, dv * 92.0f, seed + 6199u) - 0.5f) * 2.9f;
      const float break_m = detail::smoothstep01(
          0.20f, 0.80f, detail::fbm2(u_rad * 118.0f + 4.1f, dv * 88.0f - 1.9f, seed + 6229u, 2));
      const float bifurc_m = detail::smoothstep01(
          0.24f, 0.78f, detail::vnoise2(u_rad * 220.0f - 5.3f, dv * 145.0f + 2.7f, seed + 6263u));

      // Three-scale irregular radial micro-sulci hierarchy:
      //   primary (~1.6 mm), secondary branching (~0.85 mm, denser near wet-dry line), fine (~0.45 mm)
      const float s1 = std::fabs(std::sin(u_w * 420.0f + ph_mod1));
      const float s2 = std::fabs(std::sin((u_w + warp_hi * 1.45f) * 890.0f + ph_mod2));
      const float s3 = std::fabs(std::sin((u_w - warp_hi * 0.90f) * 1520.0f + ph_mod1 * 1.5f + ph_mod2 * 0.45f));

      // Denser, finer radial sulci near the wet-dry line tapering smoothly outward toward vermilion border
      const float wd_density = 0.68f + 0.52f * wet_dry_band;
      const float sharp_p = 2.45f + 0.95f * ger_lip_01;
      const float g1 = std::pow(1.0f - s1, sharp_p) * (0.56f + 0.44f * break_m) * (0.86f + 0.24f * wet_dry_band);
      const float g2 = std::pow(1.0f - s2, sharp_p + 0.20f) * (0.36f + 0.64f * bifurc_m) * wd_density;
      const float g3 = std::pow(1.0f - s3, 2.85f) * (0.20f + 0.26f * wet_dry_band);
      pillow_crest = std::pow(s1, 0.50f) * (0.76f + 0.24f * s2) * (1.0f - 0.30f * ger_lip_01);

      const float lip_side_amp = is_upper ? 0.82f : 1.18f;
      const float age_amp = 1.0f + 0.30f * age_01 + 0.62f * ger_lip_01;
      const float plica_amp = sulci_env * lip_side_amp * age_amp;
      groove_tot = detail::clamp01(g1 * 0.54f + g2 * 0.32f + g3 * 0.14f);

      h += (pillow_crest * (0.145f * (1.0f - 0.42f * ger_lip_01)) -
            (g1 * 0.305f + g2 * 0.168f + g3 * 0.072f)) * plica_amp;
      occ *= (1.0f - groove_tot * (0.108f + 0.042f * age_01 + 0.105f * ger_lip_01) * plica_amp);
      occ = detail::clamp01(occ + pillow_crest * 0.028f * plica_amp * (1.0f - 0.55f * ger_lip_01));

      // Living young micro-sulci carry warm rosy dermal depth; 90y geriatric dry fissures show xerotic micro-desquamation
      hb += groove_tot * 0.028f * plica_amp * ger_dry;
      sebum = detail::clamp01(sebum + (pillow_crest * 0.064f - groove_tot * 0.088f) * plica_amp * ger_dry);

      if (ger_lip_01 > 1e-4f) {
        // Realistic 90y dry chapped fissuring & fine micro-flaking along keratinized outer vermilion (0.0000 on 22y!)
        const float ger_crack = std::pow(1.0f - s1, 4.4f) * (0.55f + 0.45f * break_m) *
                                detail::smoothstep01(0.18f, 0.72f, rho_v) * vermilion_01 * ger_lip_01;
        const float ger_flake = (detail::vnoise2(u_w * 540.0f, dv * 420.0f, seed + 6299u) - 0.5f) *
                                detail::smoothstep01(0.25f, 0.75f, rho_v) * vermilion_01 * ger_lip_01;
        h -= ger_crack * 0.24f + std::fabs(ger_flake) * 0.045f;
        occ *= (1.0f - ger_crack * 0.22f);
        hb -= ger_lip_01 * 0.038f * dry_outer;
        sebum *= (1.0f - ger_crack * 0.55f);
      }
    }

    // 3. Natural Wet-Dry Mucosal Specular Gradient & Lower-Lip Cushion Moisture/Balm Micro-Highlight:
    //    - Dry outer vermilion: warm rose-nude satin micro-roughness (sebum ~ 0.22..0.30)
    //    - Lower-lip central cushion: broken-up subtle micro-specular lip balm / natural moisture highlight
    //      gleaming softly on convex micro-pillow crests while recessed sulci remain velvety matte!
    //    - Moist inner wet-line: hydrated rosy pink sheen (sebum ~ 0.62..0.75)
    const float dry_target_seb = detail::mixf(0.23f, 0.29f, han_ath) * male_damp * ger_dry;
    const float wet_target_seb = detail::mixf(0.64f, 0.75f, han_ath) * male_damp * ger_dry;
    const float wet_blend = detail::clamp01(wet_inner * 0.86f);
    const float dry_blend = detail::clamp01(dry_outer * (1.0f - wet_inner) * 0.80f);

    sebum = detail::mixf(sebum, std::min(sebum, dry_target_seb + 0.032f * (is_upper ? 0.0f : 1.0f)), dry_blend);
    const float wet_tgt_eff = (ger_lip_01 > 1e-4f) ? detail::mixf(std::max(sebum, wet_target_seb), wet_target_seb, ger_lip_01)
                                                   : std::max(sebum, wet_target_seb);
    sebum = detail::mixf(sebum, wet_tgt_eff, wet_blend);

    // Subtle natural moisture / lip-balm micro-specular highlight concentrated along the lower-lip cushion
    // (fades cleanly to 0 on 90y geriatric dry lips while keeping 22y Hannah lush and hydrated!)
    if (!is_upper && ger_lip_01 < 0.999f) {
      const float youth_balm = (1.0f - ger_lip_01) * ger_dry;
      const float lo_balm_env = std::exp(-std::pow(adu / 0.0255f, 2.0f)) *
                                detail::smoothstep01(0.08f, 0.24f, rho_v) *
                                (1.0f - detail::smoothstep01(0.56f, 0.84f, rho_v)) * vermilion_01;
      const float balm_micro = lo_balm_env * (0.46f + 0.54f * pillow_crest) * (1.0f - groove_tot * 0.68f);
      sebum = detail::clamp01(sebum + balm_micro * (0.115f + 0.045f * han_ath) * male_damp * youth_balm);
      occ = detail::clamp01(occ + balm_micro * 0.020f * youth_balm);
    }
    if (ger_lip_01 > 1e-4f) {
      // Geriatric lip xerosis across dry/transitional vermilion (exact 0.0000 on 22y Hannah!)
      sebum *= (1.0f - 0.38f * ger_lip_01 * vermilion_01);
    }

    // Subtle warm rose-nude outer vermilion transitioning to hydrated rosy-pink inner mucosa
    mel += (0.009f * dry_outer - 0.016f * wet_inner * ger_dry) * (0.75f + 0.25f * han_ath);
    hb += (0.068f * wet_inner * ger_dry - 0.018f * dry_outer) * (0.80f + 0.20f * han_ath);
    pheo_bal += (0.024f * dry_outer - 0.030f * wet_inner * ger_dry) * (0.75f + 0.25f * han_ath);

    // Soft organic vermilion-to-skin border feathering (eliminates any harsh painted lipstick line!)
    const float border_feather = 4.0f * vermilion_01 * (1.0f - vermilion_01);
    if (border_feather > 0.02f) {
      const float border_n = detail::vnoise2(u * 290.0f + 1.3f, v * 290.0f - 2.1f, seed + 6311u);
      const float lo_edge_soft = is_upper ? (0.45f + 0.55f * detail::smoothstep01(0.016f, 0.038f, adu)) : 1.0f;
      const float edge_w = border_feather * lo_edge_soft * (0.75f + 0.25f * border_n);
      // Softly feather chromophores & specular sheen across the vermilion margin into perioral skin
      hb -= edge_w * (0.024f + 0.014f * han_ath) * ger_dry;
      pheo_bal += edge_w * 0.014f * (0.70f + 0.30f * han_ath);
      sebum = detail::mixf(sebum, std::min(sebum, 0.22f * ger_dry), edge_w * (is_upper ? 0.24f : 0.48f));
    }

    // Keep moist inner contact line free of crushed black cavity occlusion (prevents POM/micro-disp trench!)
    const float contact_soft = detail::clamp01(wet_inner * 0.80f + stomion_ao * vermilion_01 * 0.65f);
    if (contact_soft > 0.02f) {
      const float occ_floor = detail::mixf(0.84f, 0.90f, han_ath);
      occ = detail::mixf(occ, std::max(occ, occ_floor), contact_soft * 0.75f);
    }
  }

  // 4. Soft Organic Cupid's Bow White-Roll Transition (delicate convex dermal roll, NEVER chalky/harsh!):
  if (white_roll_01 > 0.005f) {
    const float upper_bow = detail::smoothstep01(v_stom + 0.003f, v_stom + 0.011f, v) *
                            (1.0f - detail::smoothstep01(0.015f, 0.030f, adu));
    const float roll_w = white_roll_01 * upper_bow;
    const float roll_soft = roll_w * (1.0f - 0.35f * ger_lip_01);
    h += 0.036f * roll_soft;
    occ = detail::clamp01(occ + 0.022f * roll_soft);
    sebum = detail::clamp01(sebum + 0.032f * roll_soft * ger_dry);
    // For 90y geriatric lips, gently soften the flattened atrophic white roll and allow fine perioral creases
    if (ger_lip_01 > 1e-4f) {
      const float perioral_bc = std::pow(1.0f - std::fabs(std::sin(du * 620.0f +
                                         (detail::vnoise2(u * 140.0f, v * 90.0f, seed + 6343u) - 0.5f) * 2.2f)), 3.2f) *
                                white_roll_01 * ger_lip_01;
      h -= perioral_bc * 0.095f;
      occ *= (1.0f - perioral_bc * 0.085f);
    }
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
