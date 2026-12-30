// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Young-skin living-surface polish helpers shared by procedural_skin_maps.cpp and pt_materials.cpp:
 *   1. Pure C-infinity smooth Gaussian under-eye orbicularis & pretarsal relief (eliminates the
 *      rectangular boxcar vertical-edge shadow artifact directly beneath both eyes in v255!).
 *   2. Organic butterfly-zone freckle concentration on nasal bridge, nasal tip & upper malar
 *      cheekbones while softening grainy speckle across upper forehead & chin for young Hannah.
 *   3. Delicate dewy living-skin micro-specular sheen on nose bridge, upper cheekbones, Cupid's
 *      bow & lower-lip central cushion strictly when ger_el < 0.15 (ZERO effect on 90y matte skin!).
 */

#include <algorithm>
#include <cmath>

namespace bs::render::young_skin_polish {

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

struct UnderEyeRelief {
  float dh = 0.0f;
  float occ_drop = 0.0f;
};

/// Evaluates pure C-infinity elliptical Gaussian under-eye orbicularis micro-folds and lateral
/// smile crinkles with zero flat-top boxcar horizontal walls (fixes v255 under-eye shadow box!).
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

  // Subtle concentric fine creases with gentle flanking dermal pillows (balanced so young skin
  // does not form a deep -1.0 rectangular depression or trigger 3D micro_displacement cliff walls!)
  const float d1 = v - (lo_curve - 0.0072f);
  const float d2 = v - (lo_curve - 0.0146f);
  const float d3 = v - (lo_curve - 0.0222f);
  const float f1 = std::exp(-std::pow(d1 / 0.0020f, 2.0f));
  const float f2 = std::exp(-std::pow(d2 / 0.0025f, 2.0f)) * 0.78f;
  const float f3 = std::exp(-std::pow(d3 / 0.0030f, 2.0f)) * 0.48f * (0.30f + 0.70f * std::max(age_01, smile_01));
  const float pillow = std::exp(-std::pow((v - (lo_curve - 0.0108f)) / 0.0028f, 2.0f)) * 0.24f +
                       std::exp(-std::pow((v - (lo_curve - 0.0184f)) / 0.0032f, 2.0f)) * 0.16f;

  // Gentle depth on calm 22y young skin; scales smoothly upward for Duchenne smile and mature age
  const float fold_amp = 0.24f + 0.62f * age_01 + 1.05f * smile_01;
  const float occ_amp = 0.036f + 0.105f * age_01 + 0.115f * smile_01;

  // Delicate cross-hatched thin lower-eyelid grain strictly modulated by smooth 2D Gaussian
  const float lo_criss = std::sin((adu * 640.0f + (v - lo_curve) * 280.0f) + wx * 22.0f) * lo_env * 0.055f;

  // Pure C-infinity lateral crow's-feet smile fan (replaces hard smoothstep01 inner gate)
  const float yc_du = adu - 0.086f;
  const float yc_dv = v - 0.554f;
  const float yc_env = std::exp(-(yc_du * yc_du / (0.021f * 0.021f) + yc_dv * yc_dv / (0.023f * 0.023f))) * non_lip;
  const float yc_ang = std::atan2(yc_dv, std::max(0.004f, yc_du + 0.018f));
  const float yc_lines = std::pow(1.0f - std::fabs(std::sin(yc_ang * 6.5f + wx * 28.0f)), 2.4f) * yc_env *
                         (0.14f + 1.45f * smile_01);

  out.dh = (pillow * 0.22f - (f1 * 0.72f + f2 * 0.64f + f3 * 0.52f) * fold_amp) * lo_env +
           lo_criss - yc_lines * (0.52f + 0.85f * smile_01);
  out.occ_drop = (f1 * 0.70f + f2 * 0.58f + f3 * 0.42f) * lo_env * occ_amp + yc_lines * 0.18f * smile_01;
  return out;
}

/// Evaluates pure C-infinity Gaussian pretarsal lower-eyelid roll and sulcus (zero boxcar walls!).
inline UnderEyeRelief eval_smooth_pretarsal_relief(
    float adu,
    float v,
    float lo_rim_v,
    float age_01,
    float smile_01) noexcept {
  const float h_gauss = std::exp(-std::pow((adu - 0.054f) / 0.0175f, 2.0f));
  const float roll = std::exp(-std::pow((v - (lo_rim_v - 0.0092f)) / 0.0046f, 2.0f)) * h_gauss;
  const float sulc = std::exp(-std::pow((v - (lo_rim_v - 0.0155f)) / 0.0042f, 2.0f)) * h_gauss;
  const float youth_k = 1.0f - 0.50f * age_01;
  return {
      (roll * (0.11f + 0.11f * smile_01) - sulc * (0.045f + 0.070f * smile_01)) * youth_k,
      sulc * (0.032f + 0.068f * smile_01) * youth_k,
  };
}

struct HannahFreckleWeights {
  float spot_mul = 1.0f;       // Multiplier on extracted 8K spots (boosts nose/upper malar, softens forehead/chin)
  float micro_mul = 1.0f;      // Multiplier on Voronoi micro-freckle cloud (calms grainy forehead/chin speckle)
  float noise_calm = 1.0f;     // Multiplier on mid/high-freq melanin noise (smooths luminous Nordic complexion)
};

/// Organically concentrates young Hannah's freckles across nasal bridge, nasal tip & upper malar
/// cheekbones while calming uniform grainy speckle across upper forehead, temples & chin.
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

  // Organic butterfly concentration zone across nasal bridge, nasal tip & upper malar cheekbones
  const float upper_malar = std::exp(-std::pow((adu - 0.070f) / 0.042f, 2.0f)) *
                            std::exp(-std::pow((v - 0.495f) / 0.038f, 2.0f));
  const float nose_focus = clamp01(nose_bridge_m * 1.15f + nose_tip_m * 0.95f);
  const float butterfly = clamp01(nose_focus + upper_malar * 1.08f + medial_cheek_m * 0.68f + malar_m * 0.32f);

  // Smooth calm zones: upper forehead (v > 0.64), temples (adu > 0.125), lower face & chin (v < 0.39)
  const float up_fore = smoothstep01(0.635f, 0.720f, v);
  const float low_chin = 1.0f - smoothstep01(0.285f, 0.395f, v);
  const float temple = smoothstep01(0.118f, 0.175f, adu);
  const float calm_zone = clamp01(std::max(up_fore * 0.88f, std::max(low_chin * 0.92f, temple * 0.72f))) *
                          (1.0f - 0.75f * butterfly);

  const float tgt_spot = 0.56f + 0.58f * butterfly - 0.10f * calm_zone;
  const float tgt_micro = 0.36f + 0.62f * butterfly - 0.14f * calm_zone;
  const float tgt_noise = 1.0f - 0.46f * calm_zone;

  return {
      1.0f + (std::clamp(tgt_spot, 0.50f, 1.14f) - 1.0f) * youth_w,
      1.0f + (std::clamp(tgt_micro, 0.24f, 1.04f) - 1.0f) * youth_w,
      1.0f + (std::clamp(tgt_noise, 0.50f, 1.00f) - 1.0f) * youth_w,
  };
}

/// Applies delicate dewy living-skin micro-specular sheen to nose bridge, upper cheekbones, Cupid's
/// bow & lower-lip central pillow strictly when ger_el < 0.15 (ZERO effect on 90y matte skin!).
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

  // Modulate by convex cristae dome height so micro-pores stay recessed/dry (ZERO plastic gloss!)
  const float crest_m = 0.52f + 0.48f * smoothstep01(0.42f, 0.92f, cav_occ);

  // 1. Slender satin highlight along nasal bridge and tip
  const float nose_dew = std::exp(-std::pow(adu / 0.017f, 2.0f)) *
                         std::exp(-std::pow((v_uv - 0.506f) / 0.044f, 2.0f));
  // 2. Luminous living-skin apex on upper malar cheekbones just below the orbital rim
  const float malar_dew = std::exp(-std::pow((adu - 0.066f) / 0.030f, 2.0f)) *
                          std::exp(-std::pow((v_uv - 0.506f) / 0.024f, 2.0f));
  // 3. Delicate hairline catchlight along Cupid's bow white-roll crest
  const float cupid_dew = std::exp(-std::pow(adu / 0.017f, 2.0f)) *
                          std::exp(-std::pow((v_uv - 0.376f) / 0.0075f, 2.0f)) * (1.0f - lip_mask);

  const float skin_dew = clamp01(nose_dew * 0.92f + malar_dew * 0.72f + cupid_dew * 0.85f) *
                         (1.0f - lip_mask) * y_gate * crest_m;
  if (skin_dew > 0.005f) {
    const float base_cc_r = (clearcoat_weight > 0.005f) ? clearcoat_rough : 0.285f;
    clearcoat_weight = std::clamp(clearcoat_weight + skin_dew * (0.095f + 0.045f * oil_zone), 0.0f, 0.54f);
    const float cc_r_tgt = std::clamp(0.182f + toksvig_dr + 0.042f * (1.0f - cav_occ), 0.170f, 0.34f);
    clearcoat_rough = std::clamp(base_cc_r + (cc_r_tgt - base_cc_r) * (skin_dew * 0.52f), 0.170f, 0.39f);
    rough = std::clamp(rough - skin_dew * 0.026f, 0.23f, 0.68f);
    spec_weight = std::clamp(spec_weight + skin_dew * 0.075f, 0.0f, 0.92f);
  }

  // 4. Hydrated central lower-lip pillow sheen (only on upward/front-facing pillow crests)
  if (lip_mask > 0.12f) {
    const float lo_lip_dew = lip_mask * std::exp(-std::pow(adu / 0.026f, 2.0f)) *
                             std::exp(-std::pow((v_uv - 0.334f) / 0.015f, 2.0f)) *
                             smoothstep01(-0.35f, 0.15f, n_shade_y) * y_gate * crest_m;
    if (lo_lip_dew > 0.005f) {
      const float base_lip_r = (clearcoat_weight > 0.005f) ? clearcoat_rough : 0.190f;
      clearcoat_weight = std::clamp(clearcoat_weight + lo_lip_dew * 0.105f, 0.0f, 0.62f);
      const float lip_cc_r = std::clamp(0.124f + 0.055f * (1.0f - cav_occ), 0.118f, 0.24f);
      clearcoat_rough = std::clamp(base_lip_r + (lip_cc_r - base_lip_r) * (lo_lip_dew * 0.50f), 0.118f, 0.28f);
    }
  }
}

}  // namespace bs::render::young_skin_polish
