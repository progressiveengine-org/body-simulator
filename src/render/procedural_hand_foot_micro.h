// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Macro Hand, Fingernail, Palmar & Plantar Skin Micro-Detail Synthesis
 * (`bs::render::hand_foot_micro`).
 *
 * Elevates bare hands, knuckles, palmar/plantar skin transitions and 20 keratin
 * nail plates from soft CG smoothness to studio-macro photographic quality:
 *   1. Dorsal knuckle concentric oval micro-creases & warm rosy capillary blush
 *      over MCP, PIP, DIP joints and fingertips.
 *   2. Palmar & plantar skin realism: anatomical palmar flexion creases (thenar,
 *      proximal/distal transverse), crisp paler lower-melanin matte dorsal-to-
 *      plantar pigment border, plantar flexure lines & pinkish heel/ball/toe-pad
 *      vascular warmth.
 *   3. Nail plate micro-shading helper (`eval_nail_plate_micro`): translucent
 *      pale rosy nail bed, pale-ivory crescent lunula, fine longitudinal micro-
 *      striations, crisp translucent-ivory free edge tip & cuticle fold AO.
 *
 * Strictly gated by `han_ath` (1.0 on 22y Hannah, 0.0 on 90y geriatric and all
 * other characters) and strictly confined to lateral body-atlas hand/foot tiles
 * (`tile == 3 || tile == 4`), leaving facial UVs 100% invariant.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace bs::render::hand_foot_micro {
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
  float amp = 0.54f;
  float norm = 0.0f;
  float freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise2(x * freq, y * freq, seed + static_cast<uint32_t>(o * 1013));
    norm += amp;
    freq *= 2.05f;
    amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}

}  // namespace detail

/// Output of nail plate micro-shading (`eval_nail_plate_micro`): channels match
/// the hand/foot skin map convention (`mel/hb/pheo/occ/sebum` in [0..1], `h` relief).
struct NailPlateMicro {
  float h = 0.0f;
  float occ = 0.95f;
  float mel = 0.028f;
  float hb = 0.56f;
  float pheo = 0.42f;
  float sebum = 0.68f;
};

/// Evaluates procedural translucent alpha-keratin nail plate micro-shading on
/// nail-local UV `(nu in [0..1] width, nv in [0..1] cuticle->free edge)`:
///   - Natural translucent pale rosy nail bed
///   - Delicate pale-ivory crescent lunula at proximal base
///   - Subtle longitudinal micro-striations along nail growth axis
///   - Crisp natural translucent-ivory free edge tip
///   - Warm erythematous cuticle/perionychium fold AO & groove recess
inline NailPlateMicro eval_nail_plate_micro(
    float nu, float nv, uint32_t seed, float han_ath, bool is_toe = false) noexcept {
  NailPlateMicro out{};
  using namespace detail;
  const float youth = clamp01(han_ath);
  if (youth <= 1e-4f) return out;

  const float u = clamp01(nu);
  const float v = clamp01(nv);
  const float edge_u = std::min(u, 1.0f - u) * 2.0f;  // 0 at lateral sulci, 1 at centerline
  const float lat_w = smoothstep01(0.0f, 0.24f, edge_u);

  // 1. Translucent pale rosy vascular nail bed (rich capillary perfusion along central arc)
  const float bed_blush = std::exp(-((v - 0.52f) / 0.30f) * ((v - 0.52f) / 0.30f)) *
                          (0.72f + 0.28f * lat_w);
  out.hb = mixf(0.42f, 0.56f, youth) + youth * (bed_blush * (is_toe ? 0.08f : 0.11f));
  out.mel = mixf(0.060f, is_toe ? 0.044f : 0.024f, youth) * (1.0f - 0.18f * bed_blush * youth);
  out.pheo = mixf(0.500f, 0.390f, youth);
  out.sebum = 0.72f;

  // 2. Delicate crescent pale-ivory lunula at proximal nail base
  const float arc_h = (is_toe ? 0.11f : 0.145f) + (is_toe ? 0.055f : 0.088f) * (1.0f - std::pow(1.0f - edge_u, 1.65f));
  const float lun_crescent = (1.0f - smoothstep01(arc_h - 0.045f, arc_h + 0.038f, v)) *
                             smoothstep01(0.045f, 0.115f, v) * smoothstep01(0.08f, 0.34f, edge_u);
  const float lun_w = lun_crescent * youth;
  out.mel = mixf(out.mel, 0.010f, lun_w * 0.78f);
  out.hb = mixf(out.hb, 0.28f, lun_w * 0.78f);
  out.pheo = mixf(out.pheo, 0.32f, lun_w * 0.66f);
  out.h += lun_w * 0.032f;
  out.occ = mixf(out.occ, 0.985f, lun_w * 0.45f);

  // 3. Subtle longitudinal micro-striations (parallel keratin ridge micro-grain)
  const float warp = (vnoise2(u * 9.5f, v * 3.5f, seed + 9103u) - 0.5f) * 1.8f;
  const float stri = (0.62f * std::sin(u * 34.0f * kPi + warp) +
                      0.38f * std::sin(u * 68.0f * kPi - warp * 0.7f)) * 0.5f;
  const float stri_env = smoothstep01(0.06f, 0.20f, v) * (1.0f - smoothstep01(0.80f, 0.94f, v)) *
                         (0.45f + 0.55f * lat_w) * youth;
  out.h += stri * (is_toe ? 0.062f : 0.078f) * stri_env;
  out.occ *= (1.0f - clamp01(-stri) * 0.032f * stri_env);
  out.sebum = clamp01(out.sebum + stri * 0.035f * stri_env);

  // 4. Crisp natural translucent-ivory free edge tip
  const float tip_curve = 0.795f - 0.045f * (1.0f - edge_u * edge_u);
  const float free_edge = smoothstep01(tip_curve - 0.035f, tip_curve + 0.060f, v) * youth;
  const float free_tip = free_edge * (0.75f + 0.25f * (1.0f - 0.35f * edge_u));
  out.mel = mixf(out.mel, 0.008f, free_tip * 0.85f);
  out.hb = mixf(out.hb, 0.14f, free_tip * 0.86f);
  out.pheo = mixf(out.pheo, 0.36f, free_tip * 0.72f);
  out.sebum = mixf(out.sebum, 0.30f, free_tip * 0.82f);
  out.occ = mixf(out.occ, 1.0f, free_tip * 0.42f);
  out.h += free_tip * 0.045f;

  // 5. Warm cuticle / eponychium fold AO & lateral perionychium sulcus
  const float cut_fold = (1.0f - smoothstep01(0.0f, 0.125f, v)) * smoothstep01(0.0f, 0.05f, v) * youth;
  const float lat_fold = (1.0f - smoothstep01(0.0f, 0.24f, edge_u)) * smoothstep01(0.04f, 0.22f, v) *
                         (1.0f - smoothstep01(0.82f, 0.96f, v)) * youth;
  const float fold_ao = clamp01(cut_fold * 0.88f + lat_fold * 0.54f);
  out.h -= cut_fold * 0.30f + lat_fold * 0.17f;
  out.occ *= (1.0f - fold_ao * 0.26f);
  out.hb += fold_ao * 0.095f;
  out.pheo -= fold_ao * 0.025f;
  out.sebum = clamp01(out.sebum - cut_fold * 0.26f - lat_fold * 0.12f);
  return out;
}

/// Applies macro dorsal-knuckle, palmar/plantar, dorsal-to-plantar pigment border
/// and periungual skin micro-detail onto hand (`tile == 3`) and foot (`tile == 4`)
/// atlas texels inside `eval_body_atlas_texel`. Strictly no-op when `han_ath <= 0`.
inline void apply_hand_foot_micro(
    int tile,
    float u,
    float v,
    float v_n,
    float cth,
    float sth,
    float px,
    float py,
    float pz,
    uint32_t tseed,
    float han_ath,
    bool is_male,
    float& h,
    float& occ,
    float& mel,
    float& hb,
    float& pheo,
    float& sebum) noexcept {
  using namespace detail;
  const float youth = clamp01(han_ath);
  if (youth <= 1e-4f) return;
  if (tile != 3 && tile != 4) return;
  if (v < 0.750f || v > 0.820f) return;

  const float m_mul = (is_male ? 0.92f : 1.0f) * youth;
  const float adu = v_n;
  const float warp = fbm2(u * 140.0f + px * 14.0f, v * 140.0f + py * 14.0f, tseed + 8101u, 2);
  const float fine_n = vnoise2(u * 520.0f + pz * 24.0f, v * 520.0f - px * 24.0f, tseed + 8117u);
  const float border_jit = (warp - 0.5f) * 0.16f;
  const float cuff_fade = 1.0f - smoothstep01(0.86f, 0.97f, adu);
  if (tile == 3) {
    // 1. Hands: dorsal knuckle concentric oval micro-creases & warm rosy capillary blush
    const float dors_w = smoothstep01(-0.05f, 0.52f, cth);
    const float tip_w = 1.0f - smoothstep01(0.03f, 0.13f, adu);
    auto eval_knuckle_oval = [&](float v_j, float r_v, float r_u) noexcept -> float {
      const float dv = (adu - v_j) / r_v;
      const float du = (sth - 0.06f) / r_u;
      const float r2 = dv * dv + du * du;
      if (r2 > 4.2f) return 0.0f;
      const float r = std::sqrt(r2);
      const float env = std::exp(-r2 * 0.82f);
      const float wave = 0.5f + 0.5f * std::cos(r * 2.0f * kPi * 1.85f + (warp - 0.5f) * 1.1f);
      const float rings = std::pow(wave, 2.55f);
      // Peak oval knuckle dome flanked by crisp concentric creases
      const float dome = std::exp(-r2 * 3.4f) * 0.42f;
      return (rings * 1.05f - dome) * env * dors_w * youth;
    };

    const float dip_ov = eval_knuckle_oval(0.135f, 0.028f, 0.46f);
    const float pip_ov = eval_knuckle_oval(0.295f, 0.034f, 0.48f);
    const float mcp_ov = eval_knuckle_oval(0.485f, 0.038f, 0.52f);
    const float kn_oval = clamp01(dip_ov * 0.78f + pip_ov * 0.98f + mcp_ov * 0.92f);
    const float kn_dome = std::exp(-((adu - 0.295f) / 0.042f) * ((adu - 0.295f) / 0.042f)) * dors_w +
                          std::exp(-((adu - 0.485f) / 0.050f) * ((adu - 0.485f) / 0.050f)) * dors_w * 0.92f +
                          std::exp(-((adu - 0.135f) / 0.030f) * ((adu - 0.135f) / 0.030f)) * dors_w * 0.82f;

    h -= kn_oval * 0.340f;
    h += kn_dome * 0.072f;
    occ *= (1.0f - kn_oval * 0.115f) * (1.0f + kn_dome * 0.018f);
    sebum = clamp01(sebum + kn_dome * 0.045f - kn_oval * 0.04f);

    // Warm rosy capillary blush across knuckles & fingertips (cool-rosy, not orange)
    const float kn_blush = clamp01(kn_dome * 0.82f + tip_w * 1.12f) * m_mul;
    hb = clamp01(hb + kn_blush * 0.115f);
    mel = clamp01(mel - kn_blush * 0.020f);
    pheo = clamp01(pheo - kn_blush * 0.022f);

    // 2. Dorsal-to-palmar pigment border & palmar skin realism
    const float palm_b = smoothstep01(-0.04f, 0.56f, -cth + 0.18f * sth + border_jit) *
                         cuff_fade * smoothstep01(0.32f, 0.44f, adu);
    const float palm_core = smoothstep01(0.18f, 0.74f, -cth) * cuff_fade * smoothstep01(0.34f, 0.44f, adu);
    // Paler, lower-melanin, softer-roughness palmar keratin with warm living capillary flush
    const float thenar_pad = std::exp(-((adu - 0.66f) / 0.16f) * ((adu - 0.66f) / 0.16f)) *
                             std::exp(-((sth + 0.44f) / 0.28f) * ((sth + 0.44f) / 0.28f));
    mel = clamp01(mel - palm_b * 0.088f * youth + thenar_pad * palm_core * 0.018f * youth);
    pheo = clamp01(pheo - palm_b * 0.038f * youth);
    hb = clamp01(hb - palm_b * 0.028f * youth + (thenar_pad * palm_core + palm_core * 0.34f) * 0.085f * m_mul);
    sebum = mixf(sebum, 0.052f + 0.020f * fine_n, clamp01(palm_b * 0.76f * youth));

    // Subtle palmar dermatoglyphic ridge contrast & anatomical palmar flexion creases:
    // (a) Thenar longitudinal arc (life line) sweeping around ball of thumb to wrist
    const float tv = clamp01((adu - 0.44f) / 0.36f);
    const float s_thenar = -0.66f + 0.56f * tv + 0.15f * std::sin(tv * kPi);
    const float thenar_cr = std::exp(-std::pow((sth - s_thenar + (warp - 0.5f) * 0.08f) / 0.030f, 2.0f)) *
                            smoothstep01(0.42f, 0.52f, adu) * (1.0f - smoothstep01(0.76f, 0.87f, adu)) *
                            palm_core * youth;
    // (b) Proximal transverse palmar crease (heart/head line)
    const float v_ptc = 0.625f - 0.034f * sth + 0.014f * sth * sth;
    const float ptc_cr = std::exp(-std::pow((adu - v_ptc + (warp - 0.5f) * 0.05f) / 0.024f, 2.0f)) *
                         smoothstep01(-0.68f, -0.40f, sth) * (1.0f - smoothstep01(0.42f, 0.72f, sth)) *
                         palm_core * youth;
    // (c) Distal transverse palmar crease near finger web line
    const float v_dtc = 0.512f - 0.022f * sth;
    const float dtc_cr = std::exp(-std::pow((adu - v_dtc + (warp - 0.5f) * 0.04f) / 0.022f, 2.0f)) *
                         smoothstep01(-0.62f, -0.34f, sth) * (1.0f - smoothstep01(0.36f, 0.68f, sth)) *
                         palm_core * youth;
    const float palm_flex = clamp01(thenar_cr * 0.95f + ptc_cr * 0.88f + dtc_cr * 0.74f);
    const float palm_ridge = std::sin((adu * 115.0f + sth * 24.0f + (warp - 0.5f) * 2.4f) * kPi * 0.18f) *
                             palm_core * 0.5f;
    h -= palm_flex * 0.215f;
    h += (palm_core * 0.045f + palm_ridge * 0.035f) * youth;
    occ *= (1.0f - palm_flex * 0.165f);
    mel = clamp01(mel + palm_flex * 0.032f);
    hb = clamp01(hb + palm_flex * 0.042f);
    pheo = clamp01(pheo - palm_flex * 0.018f);

    // 3. Subtle dorsal fingertip periungual skin surround (nail-fold erythema & AO halo)
    const float nail_halo = tip_w * dors_w * std::exp(-((sth + 0.18f) / 0.36f) * ((sth + 0.18f) / 0.36f));
    const float cut_ring = nail_halo * std::exp(-((adu - 0.095f) / 0.032f) * ((adu - 0.095f) / 0.032f));
    occ *= (1.0f - cut_ring * 0.045f * youth);
    hb = clamp01(hb + cut_ring * 0.075f * youth);
  } else {
    // 2. Feet (`tile == 4`): dorsal-to-plantar border, plantar sole realism & pinkish pads
    const float dors_f = smoothstep01(-0.05f, 0.52f, cth);
    const float plant_b = smoothstep01(-0.04f, 0.56f, -cth + 0.20f * sth + border_jit) *
                          cuff_fade * smoothstep01(0.03f, 0.16f, adu);
    const float plant_core = smoothstep01(0.14f, 0.72f, -cth) * cuff_fade * smoothstep01(0.04f, 0.15f, adu);

    // Paler, lower-melanin, drier/matte plantar sole transitioning cleanly along foot border
    // (preserve pinkish weight-bearing heel/ball/toe-pad capillary warmth while non-pad plantar skin softens)
    mel = clamp01(mel - plant_b * 0.092f * youth);
    pheo = clamp01(pheo - plant_b * 0.042f * youth);
    hb = clamp01(hb - plant_b * 0.042f * youth);
    sebum = mixf(sebum, 0.044f + 0.018f * fine_n, clamp01(plant_b * 0.78f * youth));

    // Plantar flexion lines, mid-arch crease & subtle dermatoglyphic sole micro-relief
    const float cr_arch = std::exp(-std::pow((adu - (0.495f - 0.045f * sth) + (warp - 0.5f) * 0.05f) / 0.032f, 2.0f)) *
                          plant_core * youth;
    const float heel_r = std::hypot(sth * 0.82f, (adu - 0.74f) * 1.15f);
    const float cr_heel = std::exp(-std::pow((heel_r - 0.33f + (warp - 0.5f) * 0.05f) / 0.058f, 2.0f)) *
                          plant_core * youth;
    const float ct_arc = std::exp(-std::pow((adu - (0.345f - 0.032f * sth) + (warp - 0.5f) * 0.04f) / 0.030f, 2.0f)) *
                         plant_core * youth;
    const float plant_cr = clamp01(cr_arch * 0.92f + cr_heel * 0.84f + ct_arc * 0.72f);
    const float deg_ridge = std::sin((adu * 118.0f + sth * 28.0f + (warp - 0.5f) * 2.2f) * kPi * 0.17f) *
                            plant_core * 0.55f;

    h -= plant_cr * 0.185f;
    h += (plant_core * 0.042f + deg_ridge * 0.036f) * youth;
    occ *= (1.0f - plant_cr * 0.145f);
    mel = clamp01(mel + plant_cr * 0.030f);

    // Pinkish heel & ball/toe-pad vascular warmth (healthy weight-bearing capillary blush)
    const float heel_pad = std::exp(-((adu - 0.73f) / 0.095f) * ((adu - 0.73f) / 0.095f)) * plant_core;
    const float ball_pad = std::exp(-((adu - 0.28f) / 0.080f) * ((adu - 0.28f) / 0.080f)) * plant_core;
    const float toe_pad = (1.0f - smoothstep01(0.05f, 0.23f, adu)) * (0.36f + 0.64f * plant_core);
    const float pad_warm = clamp01(heel_pad * 0.96f + ball_pad * 0.78f + toe_pad * 0.84f);
    hb = clamp01(hb + (pad_warm * 0.160f + plant_cr * 0.030f) * m_mul);
    mel = clamp01(mel - (heel_pad * 0.030f + toe_pad * 0.024f) * m_mul);
    pheo = clamp01(pheo - plant_cr * 0.016f * youth);

    // Subtle dorsal extensor tendon sheen & malleolus vascular blush
    const float tend_f = std::pow(std::max(0.0f, std::cos((sth - 0.16f) * 11.5f)), 3.0f) *
                         smoothstep01(0.28f, 0.42f, adu) * (1.0f - smoothstep01(0.72f, 0.87f, adu)) *
                         dors_f * youth;
    h += tend_f * 0.048f;
    occ = clamp01(occ + tend_f * 0.014f);
    sebum = clamp01(sebum + tend_f * 0.032f);

    const float mall_blush = std::exp(-((adu - 0.82f) / 0.085f) * ((adu - 0.82f) / 0.085f)) *
                             smoothstep01(0.30f, 0.84f, std::fabs(sth)) * cuff_fade;
    hb = clamp01(hb + mall_blush * 0.065f * m_mul);

    // Subtle dorsal toe nail-bed / cuticle surround halo
    const float toe_nail = (1.0f - smoothstep01(0.04f, 0.22f, adu)) * dors_f *
                           std::exp(-((sth - 0.08f) / 0.42f) * ((sth - 0.08f) / 0.42f));
    const float cut_toe = toe_nail * std::exp(-((adu - 0.185f) / 0.030f) * ((adu - 0.185f) / 0.030f));
    occ *= (1.0f - cut_toe * 0.048f * youth);
    hb = clamp01(hb + cut_toe * 0.070f * youth);
  }
}

}  // namespace bs::render::hand_foot_micro
