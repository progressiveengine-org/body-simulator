// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Young-skin living-surface photorealism helpers shared by procedural_skin_maps.cpp and
 * pt_materials.cpp (strictly preserving 90y geriatric matte skin and mature aging invariant!):
 *   1. Pure C-infinity smooth Gaussian under-eye orbicularis & pretarsal relief plus crisp
 *      supratarsal crease micro-relief, living dermal micro-pore/cristae variation, and
 *      feathered eyebrow/lash-line follicle micro-integration on young facial skin.
 *   2. Fine vermilion lip vertical micro-creases & Cupid's bow white-roll micro-bevel for
 *      organic non-plastic lip realism.
 *   3. Organic butterfly-zone freckle & living melanosome warmth concentration across nasal
 *      bridge, nasal tip & upper malar cheekbones while keeping tear-trough cool and forehead/chin
 *      clean & luminous for young Hannah (strictly zero-op on non-Hannah & age >= 52).
 *   4. Living PBR micro-pore roughness modulation, zonal facial sheen (nose/malar satin vs
 *      velvet-matte tear-trough/eyebrow-bed/supratarsal-crease), and micro-creased hydrated
 *      lip moisture roll-off strictly when ger_el < 0.15 (ZERO effect on 90y matte skin!).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace bs::render::young_skin_polish {

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline uint32_t skin_hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline float skin_hash21(int ix, int iy, uint32_t seed) noexcept {
  const uint32_t h = skin_hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                                   static_cast<uint32_t>(iy) * 668265263u ^ seed);
  return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float skin_vnoise2(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  const float a = skin_hash21(ix, iy, seed);
  const float b = skin_hash21(ix + 1, iy, seed);
  const float c = skin_hash21(ix, iy + 1, seed);
  const float d = skin_hash21(ix + 1, iy + 1, seed);
  return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

inline float skin_fbm2(float x, float y, uint32_t seed) noexcept {
  const float n0 = skin_vnoise2(x, y, seed);
  const float n1 = skin_vnoise2(x * 2.07f + 3.1f, y * 2.07f - 1.7f, seed + 131u);
  const float n2 = skin_vnoise2(x * 4.19f - 2.3f, y * 4.19f + 4.9f, seed + 269u);
  return n0 * 0.56f + n1 * 0.30f + n2 * 0.14f;
}

struct UnderEyeRelief {
  float dh = 0.0f;
  float occ_drop = 0.0f;
};

/// Evaluates pure C-infinity elliptical Gaussian under-eye orbicularis micro-folds and lateral
/// smile crinkles (zero boxcar walls), plus young-skin living micro-relief: crisp supratarsal
/// crease fold, micro-pore & dermal cristae subsurface warmth modulation, and feathered
/// eyebrow/lash-line follicle micro-integration (strictly 0 extra delta on mature/90y skin!).
inline UnderEyeRelief eval_smooth_undereye_relief(
    float adu,
    float v,
    float wx,
    float non_lip,
    float age_01,
    float smile_01) noexcept {
  UnderEyeRelief out{};
  if (non_lip < 1e-4f) return out;

  // Smooth C-infinity curved lower-eyelid contour (no clamped-ramp discontinuities!)
  const float arc_g = std::exp(-std::pow((adu - 0.056f) / 0.025f, 2.0f));
  const float lo_curve = 0.550f - 0.0038f * arc_g + wx * 0.30f;

  // Pure C-infinity 2D elliptical Gaussian envelope beneath the eye (zero vertical walls!)
  const float u_sig = 0.0205f + 0.0035f * smile_01;
  const float lo_env_u = std::exp(-std::pow((adu - 0.056f) / u_sig, 2.0f)) * non_lip;
  const float lo_env_v = std::exp(-std::pow((v - (lo_curve - 0.0135f)) / 0.0125f, 2.0f));
  const float lo_env = lo_env_u * lo_env_v;

  // Subtle concentric fine creases with gentle flanking dermal pillows
  const float d1 = v - (lo_curve - 0.0072f);
  const float d2 = v - (lo_curve - 0.0146f);
  const float d3 = v - (lo_curve - 0.0222f);
  const float f1 = std::exp(-std::pow(d1 / 0.0020f, 2.0f));
  const float f2 = std::exp(-std::pow(d2 / 0.0025f, 2.0f)) * 0.78f;
  const float f3 = std::exp(-std::pow(d3 / 0.0030f, 2.0f)) * 0.48f * (0.30f + 0.70f * std::max(age_01, smile_01));
  const float pillow = std::exp(-std::pow((v - (lo_curve - 0.0108f)) / 0.0028f, 2.0f)) * 0.24f +
                       std::exp(-std::pow((v - (lo_curve - 0.0184f)) / 0.0032f, 2.0f)) * 0.16f;

  // Youth-only refinement gate (1.0 on 22y, exact 0.0 for age_01 >= 0.42 -> 90y bit-identical!)
  const float y22_w = 1.0f - smoothstep01(0.18f, 0.42f, age_01);
  const float calm_y = y22_w * (1.0f - smoothstep01(0.08f, 0.35f, smile_01));

  // Calmer resting under-eye occlusion on 22y eliminates dark blurry under-eye smudge while
  // scaling smoothly upward for Duchenne smile and mature/90y skin.
  const float fold_amp = (0.24f - 0.06f * calm_y) + 0.62f * age_01 + 1.05f * smile_01;
  const float occ_amp = (0.036f - 0.020f * calm_y) + 0.105f * age_01 + 0.115f * smile_01;

  // Delicate cross-hatched thin lower-eyelid grain strictly modulated by smooth 2D Gaussian
  const float lo_criss = std::sin((adu * 640.0f + (v - lo_curve) * 280.0f) + wx * 22.0f) * lo_env * 0.055f;

  // Pure C-infinity lateral crow's-feet smile fan
  const float yc_du = adu - 0.086f;
  const float yc_dv = v - 0.554f;
  const float yc_env = std::exp(-(yc_du * yc_du / (0.021f * 0.021f) + yc_dv * yc_dv / (0.023f * 0.023f))) * non_lip;
  const float yc_ang = std::atan2(yc_dv, std::max(0.004f, yc_du + 0.018f));
  const float yc_lines = std::pow(1.0f - std::fabs(std::sin(yc_ang * 6.5f + wx * 28.0f)), 2.4f) * yc_env *
                         (0.14f + 1.45f * smile_01);

  float dh = (pillow * 0.22f - (f1 * 0.72f + f2 * 0.64f + f3 * 0.52f) * fold_amp) * lo_env +
             lo_criss - yc_lines * (0.52f + 0.85f * smile_01);
  float occ_drop = (f1 * 0.70f + f2 * 0.58f + f3 * 0.42f) * lo_env * occ_amp + yc_lines * 0.18f * smile_01;

  if (y22_w > 1e-4f) {
    // 1. Crisp organic supratarsal double-eyelid crease micro-relief & convex pretarsal dome
    const float lid_t = clamp01((adu - 0.026f) / 0.056f);
    const float lid_span = std::sin(lid_t * 3.14159265f) *
                           smoothstep01(0.024f, 0.036f, adu) * (1.0f - smoothstep01(0.072f, 0.084f, adu));
    if (lid_span > 1e-4f) {
      const float cr_v = 0.6005f + 0.0056f * std::sin(std::pow(lid_t, 0.88f) * 3.14159265f) + wx * 0.18f;
      const float cr_line = std::exp(-std::pow((v - cr_v) / 0.0020f, 2.0f)) * lid_span;
      const float pt_dome = std::exp(-std::pow((v - (cr_v - 0.0068f)) / 0.0044f, 2.0f)) * lid_span;
      dh += (pt_dome * 0.16f - cr_line * 0.34f) * y22_w * non_lip;
      occ_drop += (cr_line * 0.14f - pt_dome * 0.025f) * y22_w * non_lip;
    }

    // 2. Living micro-pore & dermal cristae subsurface warmth micro-variation across nose & cheeks
    //    (cav_occ directly modulates warm chromatic multi-bounce in pt_materials.cpp -> eliminates CG flatness!)
    const float nose_m = std::exp(-std::pow(adu / 0.030f, 2.0f)) *
                         std::exp(-std::pow((v - 0.482f) / 0.048f, 2.0f));
    const float cheek_m = std::exp(-std::pow((adu - 0.072f) / 0.048f, 2.0f)) *
                          std::exp(-std::pow((v - 0.478f) / 0.056f, 2.0f));
    const float live_zone = clamp01(nose_m * 0.95f + cheek_m * 0.82f) * non_lip * y22_w;
    if (live_zone > 0.01f) {
      const float micro_n = skin_fbm2((adu + wx * 0.35f) * 265.0f, v * 265.0f, 0x51A7u) - 0.5f;
      const float fine_p = skin_vnoise2((adu - wx * 0.25f) * 480.0f, v * 480.0f, 0x73B1u);
      const float pore_dimp = smoothstep01(0.72f, 0.95f, fine_p);
      dh += (micro_n * 0.068f - pore_dimp * 0.095f) * live_zone;
      // Subtle warm subsurface depth on nose/cheek micro-cavities (keeps forehead/tear-trough clean!)
      occ_drop += (pore_dimp * 0.038f + std::max(0.0f, -micro_n) * 0.026f) * live_zone;
    }

    // 3. Natural feathered eyebrow follicular micro-grain & subtle lash-line integration
    const float br_t = clamp01((adu - 0.019f) / 0.072f);
    const float br_v = 0.623f + 0.0155f * std::sin(std::pow(br_t, 1.40f) * 3.14159265f * 0.92f) -
                       0.0052f * smoothstep01(0.65f, 1.0f, br_t);
    const float br_w = std::exp(-std::pow((v - br_v) / (0.0058f * (1.0f - 0.52f * br_t * br_t)), 2.0f)) *
                       smoothstep01(0.018f, 0.032f, adu) * (1.0f - smoothstep01(0.080f, 0.095f, adu)) *
                       non_lip * y22_w;
    if (br_w > 0.01f) {
      const float f_str = 0.5f + 0.5f * std::sin((adu * 0.78f - (v - br_v) * 0.62f) * 1420.0f + wx * 35.0f);
      const float f_var = skin_vnoise2(adu * 310.0f, v * 310.0f, 0x9E43u);
      const float br_feath = (0.38f + 0.62f * smoothstep01(0.04f, 0.28f, br_t)) *
                             (1.0f - 0.45f * smoothstep01(0.62f, 1.0f, br_t));
      dh += (f_str - 0.5f) * 0.055f * br_w * br_feath;
      occ_drop += (0.032f + 0.042f * f_str * f_var) * br_w * br_feath;
    }
  }

  out.dh = dh;
  out.occ_drop = occ_drop;
  return out;
}

/// Evaluates pure C-infinity Gaussian pretarsal lower-eyelid roll & sulcus (zero boxcar walls),
/// plus young-skin fine lip vermilion vertical micro-creases, Cupid's bow white-roll micro-bevel,
/// and delicate alar-facial groove micro-definition (strictly 0 extra delta on mature/90y skin!).
inline UnderEyeRelief eval_smooth_pretarsal_relief(
    float adu,
    float v,
    float lo_rim_v,
    float age_01,
    float smile_01) noexcept {
  const float y22_w = 1.0f - smoothstep01(0.18f, 0.42f, age_01);
  const float h_gauss = std::exp(-std::pow((adu - 0.054f) / 0.0175f, 2.0f));
  const float roll_off = 0.0092f - 0.0006f * y22_w;
  const float roll_sig = 0.0046f - 0.0002f * y22_w;
  const float sulc_off = 0.0155f - 0.0003f * y22_w;
  const float roll = std::exp(-std::pow((v - (lo_rim_v - roll_off)) / roll_sig, 2.0f)) * h_gauss;
  const float sulc = std::exp(-std::pow((v - (lo_rim_v - sulc_off)) / 0.0042f, 2.0f)) * h_gauss;
  const float youth_k = 1.0f - 0.50f * age_01;

  // Convex pretarsal lower-lid fullness catches natural light cleanly (slight occ lift on dome!)
  float dh = (roll * (0.11f + 0.065f * y22_w + 0.11f * smile_01) -
              sulc * (0.045f + 0.070f * smile_01)) * youth_k;
  float occ_drop = (sulc * (0.032f - 0.012f * y22_w * (1.0f - smile_01) + 0.068f * smile_01) -
                    roll * 0.022f * y22_w) * youth_k;

  if (y22_w > 1e-4f) {
    // 1. Fine organic lip vermilion vertical micro-creases & delicate Cupid's bow white-roll bevel
    if (adu < 0.052f && v > 0.305f && v < 0.388f) {
      const float x_n = clamp01(adu / 0.0485f);
      const float v_st = 0.3500f - 0.0003f * x_n * x_n;
      const float env_u = std::pow(std::max(0.0f, 1.0f - x_n * x_n), 1.40f);
      const float env_l = std::pow(std::max(0.0f, 1.0f - x_n * x_n), 0.82f);
      const float v_hi = v_st + 0.0252f * env_u;
      const float v_lo = v_st - 0.0378f * env_l;
      const float sd_lip = std::min((v >= v_st) ? (v_hi - v) : (v - v_lo), (0.0475f - adu) * 0.62f);
      const float lip_in = smoothstep01(-0.0010f, 0.0045f, sd_lip) * (1.0f - smoothstep01(0.038f, 0.048f, adu));
      if (lip_in > 0.01f) {
        const float fan = adu * (1.0f + 0.68f * std::fabs(v - v_st) / 0.026f);
        const float warp = (skin_fbm2(fan * 190.0f, v * 58.0f, 0x3C21u) - 0.5f) * 2.8f;
        const float cr1 = 1.0f - std::pow(std::fabs(std::sin(fan * 440.0f + warp)), 0.52f);
        const float cr2 = 1.0f - std::pow(std::fabs(std::sin(fan * 860.0f + warp * 1.4f + 1.1f)), 0.62f);
        const float lo_w = 1.12f - 0.42f * smoothstep01(v_st - 0.002f, v_st + 0.005f, v);
        const float cr_sum = (cr1 * 0.65f + cr2 * 0.35f) * lo_w * lip_in * y22_w;
        dh -= cr_sum * 0.145f;
        occ_drop += cr_sum * 0.072f;
      }
      // Subtle Cupid's bow upper vermilion border micro-crest
      const float bow_v = v_st + 0.0252f * env_u +
                          0.0022f * std::exp(-std::pow((adu - 0.0098f) / 0.0072f, 2.0f)) -
                          0.0014f * std::exp(-std::pow(adu / 0.0058f, 2.0f));
      const float bow_crest = std::exp(-std::pow((v - bow_v) / 0.0018f, 2.0f)) *
                              (1.0f - smoothstep01(0.016f, 0.028f, adu)) * y22_w;
      dh += bow_crest * 0.095f;
      occ_drop -= bow_crest * 0.024f;
    }

    // 2. Crisp yet organic alar-facial groove micro-relief separating nasal wing from cheek
    if (adu > 0.022f && adu < 0.048f && v > 0.440f && v < 0.492f) {
      const float alar_gr = std::exp(-std::pow((adu - 0.0345f) / 0.0046f, 2.0f)) *
                            std::exp(-std::pow((v - 0.464f) / 0.0155f, 2.0f)) * y22_w;
      dh -= alar_gr * 0.115f;
      occ_drop += alar_gr * 0.055f;
    }
  }

  return {dh, occ_drop};
}

struct HannahFreckleWeights {
  float spot_mul = 1.0f;       // Multiplier on extracted 8K spots (boosts nose/upper malar, softens forehead/chin)
  float micro_mul = 1.0f;      // Multiplier on Voronoi micro-freckle cloud (calms grainy forehead/chin speckle)
  float noise_calm = 1.0f;     // Multiplier on mid/high-freq melanin noise (living cheek/nose variation vs clean forehead)
};

/// Organically concentrates young Hannah's freckles and living melanosome warmth across nasal
/// bridge, nasal tip & upper malar cheekbones while keeping tear-troughs cool/clear and
/// upper forehead, temples & chin clean and luminous.
/// Strictly zero-op (returns {1, 1, 1}) for non-Hannah characters or mature/90y Hannah (age >= 52).
inline HannahFreckleWeights eval_hannah_young_freckle_weights(
    bool is_hannah_1to1,
    float age_years,
    float adu,
    float v,
    float nose_bridge_m,
    float nose_tip_m,
    float medial_cheek_m,
    float malar_m) noexcept {
  if (!is_hannah_1to1 || age_years >= 52.0f) return {};
  const float youth_w = 1.0f - smoothstep01(34.0f, 52.0f, age_years);
  if (youth_w <= 1e-4f) return {};

  // Organic butterfly concentration zone across nasal bridge, nasal sidewalls & upper malar cheeks
  const float upper_malar = std::exp(-std::pow((adu - 0.072f) / 0.046f, 2.0f)) *
                            std::exp(-std::pow((v - 0.490f) / 0.044f, 2.0f));
  const float nose_focus = clamp01(nose_bridge_m * 1.22f + nose_tip_m * 0.96f);
  const float org_mod = 0.88f + 0.24f * skin_vnoise2(adu * 38.0f + 1.7f, v * 38.0f - 2.3f, 0x4B1Du);
  const float butterfly = clamp01((nose_focus + upper_malar * 1.14f + medial_cheek_m * 0.78f + malar_m * 0.40f) * org_mod);

  // Delicate tear-trough coolness gate: keep dark spots/melanin light directly inside tear trough
  const float tear_trough = std::exp(-std::pow((adu - 0.044f) / 0.019f, 2.0f)) *
                            std::exp(-std::pow((v - 0.534f) / 0.014f, 2.0f));

  // Clean luminous zones: upper forehead (v > 0.64), temples (adu > 0.125), lower face & chin (v < 0.39)
  const float up_fore = smoothstep01(0.635f, 0.720f, v);
  const float low_chin = 1.0f - smoothstep01(0.285f, 0.395f, v);
  const float temple = smoothstep01(0.118f, 0.175f, adu);
  const float calm_zone = clamp01(std::max(up_fore * 0.88f, std::max(low_chin * 0.92f, temple * 0.74f))) *
                          (1.0f - 0.75f * butterfly);

  const float tgt_spot = (0.58f + 0.74f * butterfly - 0.10f * calm_zone) * (1.0f - 0.38f * tear_trough);
  const float tgt_micro = (0.34f + 0.82f * butterfly - 0.12f * calm_zone) * (1.0f - 0.45f * tear_trough);
  // Preserve living mid-frequency organic variation across cheeks/nose while calming upper forehead/chin
  const float tgt_noise = 0.92f + 0.16f * butterfly - 0.34f * calm_zone - 0.18f * tear_trough;

  return {
      1.0f + (std::clamp(tgt_spot, 0.46f, 1.32f) - 1.0f) * youth_w,
      1.0f + (std::clamp(tgt_micro, 0.24f, 1.18f) - 1.0f) * youth_w,
      1.0f + (std::clamp(tgt_noise, 0.56f, 1.10f) - 1.0f) * youth_w,
  };
}

/// Applies living-skin PBR micro-pore roughness modulation, zonal facial sheen (nose/malar/lid
/// satin vs velvet-matte tear-trough, supratarsal crease & feathered eyebrow bed), and organic
/// micro-creased hydrated lip moisture sheen strictly when ger_el < 0.15 (ZERO effect on 90y!).
inline void apply_dewy_young_specular_polish(
    float adu,
    float v_uv,
    float n_shade_y,
    float lip_mask,
    float cav_occ,
    float oil_zone,
    float ger_el,
    float neck_fade,
    float tan_velvet,
    float toksvig_dr,
    bool is_body_tile,
    float& rough,
    float& spec_weight,
    float& clearcoat_weight,
    float& clearcoat_rough) noexcept {
  if (ger_el >= 0.15f || is_body_tile) return;
  const float y_gate = (1.0f - smoothstep01(0.06f, 0.15f, ger_el)) * neck_fade * (1.0f - 0.62f * tan_velvet);
  if (y_gate <= 1e-4f) return;

  // 1. Living multi-scale micro-pore roughness modulation (breaks uniform waxy CG specular!)
  const float pore_var = skin_fbm2(adu * 185.0f + 2.1f, v_uv * 185.0f - 1.3f, 0x62D3u) - 0.5f;
  const float fine_var = skin_vnoise2(adu * 460.0f - 1.7f, v_uv * 460.0f + 3.4f, 0x8F19u) - 0.5f;
  const float pore_cavity = 1.0f - smoothstep01(0.45f, 0.90f, cav_occ);
  const float crest_m = 0.48f + 0.52f * smoothstep01(0.46f, 0.92f, cav_occ);

  if (lip_mask < 0.50f) {
    const float skin_w = (1.0f - lip_mask) * y_gate;
    // Recessed micro-pores stay slightly drier/rougher; convex cristae domes catch living micro-glints
    rough = std::clamp(rough + (pore_cavity * 0.042f + pore_var * 0.036f + fine_var * 0.018f) * skin_w,
                       0.23f, 0.70f);
    spec_weight = std::clamp(spec_weight * (1.0f - 0.14f * pore_cavity * skin_w + 0.05f * pore_var * skin_w),
                             0.0f, 0.92f);

    // 2. Anatomical zonal satin sheen (nose bridge/tip, alar crease, malar apex, pretarsal lids, Cupid's bow)
    const float nose_dew = std::exp(-std::pow(adu / 0.016f, 2.0f)) *
                           std::exp(-std::pow((v_uv - 0.504f) / 0.044f, 2.0f));
    const float alar_dew = std::exp(-std::pow((adu - 0.034f) / 0.0085f, 2.0f)) *
                           std::exp(-std::pow((v_uv - 0.464f) / 0.016f, 2.0f));
    const float malar_dew = std::exp(-std::pow((adu - 0.067f) / 0.030f, 2.0f)) *
                            std::exp(-std::pow((v_uv - 0.504f) / 0.024f, 2.0f));
    const float cupid_dew = std::exp(-std::pow(adu / 0.017f, 2.0f)) *
                            std::exp(-std::pow((v_uv - 0.376f) / 0.0072f, 2.0f));
    const float phil_dew = std::exp(-std::pow((adu - 0.011f) / 0.0045f, 2.0f)) *
                           std::exp(-std::pow((v_uv - 0.415f) / 0.018f, 2.0f));
    // Subtle satin catchlight on upper pretarsal eyelid platform & lower pretarsal roll
    const float up_pt_dew = std::exp(-std::pow((adu - 0.054f) / 0.019f, 2.0f)) *
                            std::exp(-std::pow((v_uv - 0.592f) / 0.0065f, 2.0f));
    const float lo_pt_dew = std::exp(-std::pow((adu - 0.054f) / 0.018f, 2.0f)) *
                            std::exp(-std::pow((v_uv - 0.546f) / 0.0055f, 2.0f));

    const float skin_dew = clamp01(nose_dew * 0.88f + alar_dew * 0.48f + malar_dew * 0.72f +
                                   cupid_dew * 0.84f + phil_dew * 0.42f +
                                   up_pt_dew * 0.46f + lo_pt_dew * 0.44f) *
                           skin_w * crest_m * (0.88f + 0.24f * (pore_var + 0.5f));
    if (skin_dew > 0.005f) {
      const float base_cc_r = (clearcoat_weight > 0.005f) ? clearcoat_rough : 0.285f;
      clearcoat_weight = std::clamp(clearcoat_weight + skin_dew * (0.088f + 0.042f * oil_zone), 0.0f, 0.50f);
      const float cc_r_tgt = std::clamp(0.186f + toksvig_dr + 0.048f * (1.0f - cav_occ), 0.172f, 0.35f);
      clearcoat_rough = std::clamp(base_cc_r + (cc_r_tgt - base_cc_r) * (skin_dew * 0.50f), 0.172f, 0.39f);
      rough = std::clamp(rough - skin_dew * 0.024f, 0.23f, 0.70f);
      spec_weight = std::clamp(spec_weight + skin_dew * 0.068f, 0.0f, 0.92f);
    }

    // 3. Velvet-matte damping on supratarsal crease, tear-trough hollow & feathered eyebrow/lash bed
    //    (eliminates shiny CG plastic reflection inside folds & between brow/lash hairs!)
    const float sup_cr_m = std::exp(-std::pow((adu - 0.054f) / 0.022f, 2.0f)) *
                           std::exp(-std::pow((v_uv - 0.604f) / 0.0038f, 2.0f));
    const float tt_matte = std::exp(-std::pow((adu - 0.045f) / 0.020f, 2.0f)) *
                           std::exp(-std::pow((v_uv - 0.530f) / 0.014f, 2.0f));
    const float br_t = clamp01((adu - 0.019f) / 0.072f);
    const float br_v = 0.623f + 0.0155f * std::sin(std::pow(br_t, 1.40f) * 3.14159265f * 0.92f) -
                       0.0052f * smoothstep01(0.65f, 1.0f, br_t);
    const float brow_matte = std::exp(-std::pow((v_uv - br_v) / 0.0072f, 2.0f)) *
                             smoothstep01(0.018f, 0.032f, adu) * (1.0f - smoothstep01(0.082f, 0.096f, adu));
    const float lash_matte = std::exp(-std::pow((adu - 0.053f) / 0.020f, 2.0f)) *
                             std::exp(-std::pow((v_uv - 0.580f) / 0.0030f, 2.0f));
    const float fold_matte = clamp01(sup_cr_m * 0.85f + tt_matte * 0.58f + brow_matte * 0.90f + lash_matte * 0.78f) * skin_w;
    if (fold_matte > 0.005f) {
      rough = std::clamp(rough + fold_matte * 0.058f, 0.23f, 0.74f);
      clearcoat_weight = std::clamp(clearcoat_weight * (1.0f - 0.62f * fold_matte), 0.0f, 0.50f);
      clearcoat_rough = std::clamp(clearcoat_rough + fold_matte * 0.075f, 0.172f, 0.44f);
      spec_weight = std::clamp(spec_weight * (1.0f - 0.22f * fold_matte), 0.0f, 0.92f);
    }
  }

  // 4. Organic micro-creased hydrated lip moisture sheen (crisp wet pillow crests + matte micro-creases,
  //    soft velvety roll-off at borders/corners & upper lip -> ZERO plastic lip-gloss glare!)
  if (lip_mask > 0.12f) {
    const float lip_w = lip_mask * y_gate;
    const float crease_m = 1.0f - smoothstep01(0.42f, 0.88f, cav_occ);
    const float up_lip_w = smoothstep01(0.348f, 0.358f, v_uv);
    const float lat_roll = 1.0f - 0.55f * smoothstep01(0.022f, 0.044f, adu);
    // Micro-creases stay rougher and drier; vertical pillow crests catch soft natural satin moisture
    rough = std::clamp(rough + (crease_m * 0.068f + up_lip_w * 0.032f + (1.0f - lat_roll) * 0.030f) * lip_w,
                       0.22f, 0.66f);
    clearcoat_weight = std::clamp(clearcoat_weight * (1.0f - 0.46f * crease_m * lip_w - 0.22f * up_lip_w * lip_w),
                                  0.0f, 0.56f);

    const float lo_lip_dew = lip_w * (1.0f - up_lip_w) *
                             std::exp(-std::pow(adu / 0.024f, 2.0f)) *
                             std::exp(-std::pow((v_uv - 0.336f) / 0.0135f, 2.0f)) *
                             smoothstep01(-0.30f, 0.18f, n_shade_y) * crest_m * lat_roll;
    if (lo_lip_dew > 0.005f) {
      const float base_lip_r = (clearcoat_weight > 0.005f) ? clearcoat_rough : 0.205f;
      clearcoat_weight = std::clamp(clearcoat_weight + lo_lip_dew * 0.072f, 0.0f, 0.52f);
      const float lip_cc_r = std::clamp(0.148f + 0.062f * (1.0f - cav_occ) + toksvig_dr * 0.6f, 0.140f, 0.28f);
      clearcoat_rough = std::clamp(base_lip_r + (lip_cc_r - base_lip_r) * (lo_lip_dew * 0.48f), 0.140f, 0.30f);
    }
  }
}

}  // namespace bs::render::young_skin_polish
