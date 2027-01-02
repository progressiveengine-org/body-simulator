// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Full-body 90-year-old parchment skin, multi-scale criss-crossing crepey micro-wrinkles,
 * translucent subcutaneous bluish-green venous networks, senile lentigines, actinic purpura,
 * dry xerotic matte roughness, and thinned desaturated senile areola pigmentation.
 *
 * Included by `render/procedural_skin_geriatric_90y.h` (body atlas tiles 0..4).
 *
 * Key invariants:
 *   - Strict zero-drift guard: exact `0.000000` no-op for `age_years <= 35.0f` (and gated on
 *     `smoothstep01(58.0f, 92.0f, age_years)` so all 22y heroes stay 100.000% bit-exact!).
 *   - Exact color continuity across Tile-2/Tile-3 wrist seam and Tile-1/Tile-4 ankle seam
 *     (`|dMel|, |dHb|, |dPheo| < 0.005` at collar boundaries).
 *   - Mip/bilinear-safe multi-scale frequencies across 1.5K..8K body atlas tiles.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace bs::render::geriatric_90y::body_crepe {

namespace detail {

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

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

inline float hash31(int ix, int iy, int iz, uint32_t seed) noexcept {
  const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                              static_cast<uint32_t>(iy) * 668265263u ^
                              static_cast<uint32_t>(iz) * 2147483647u ^ seed);
  return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float vnoise3(float x, float y, float z, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const int iz = static_cast<int>(std::floor(z));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  const float fz = z - static_cast<float>(iz);
  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  const float uz = fz * fz * (3.0f - 2.0f * fz);
  const float n00 = std::lerp(hash31(ix, iy, iz, seed), hash31(ix + 1, iy, iz, seed), ux);
  const float n10 = std::lerp(hash31(ix, iy + 1, iz, seed), hash31(ix + 1, iy + 1, iz, seed), ux);
  const float n01 = std::lerp(hash31(ix, iy, iz + 1, seed), hash31(ix + 1, iy, iz + 1, seed), ux);
  const float n11 = std::lerp(hash31(ix, iy + 1, iz + 1, seed), hash31(ix + 1, iy + 1, iz + 1, seed), ux);
  return std::lerp(std::lerp(n00, n10, uy), std::lerp(n01, n11, uy), uz);
}

inline float fbm3(float x, float y, float z, uint32_t seed, int octaves = 3) noexcept {
  float sum = 0.0f;
  float amp = 0.54f;
  float norm = 0.0f;
  float freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise3(x * freq, y * freq, z * freq, seed + static_cast<uint32_t>(o * 1013));
    norm += amp;
    freq *= 2.05f;
    amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}

inline float crease_ridge(float phase, float power) noexcept {
  return std::pow(1.0f - std::fabs(std::sin(phase)), power);
}

/// Evaluates multi-scale criss-crossing tissue-paper parchment crepe (macro folds + diamond
/// cross-hatching + fine parchment grain) in periodic cylinder coordinates.
struct CrepeSample {
  float furrow = 0.0f;
  float pillow = 0.0f;
};

inline CrepeSample eval_parchment_lattice(
    float px, float py, float pz,
    float m_mac, float m_med, float m_fin,
    float scale_mul, float warp_amp) noexcept {
  const float w1 = (m_mac - 0.5f) * warp_amp + (m_med - 0.5f) * (warp_amp * 0.48f);
  const float w2 = (m_med - 0.5f) * warp_amp - (m_mac - 0.5f) * (warp_amp * 0.52f);
  // Scale 1: mip-safe macro intersecting parchment folds (visible in full-body & mid views)
  const float mac_a = crease_ridge((py * 52.0f + px * 34.0f + pz * 24.0f) * scale_mul + w1, 2.35f);
  const float mac_b = crease_ridge((px * 56.0f - py * 44.0f + pz * 32.0f) * scale_mul + w2 + 1.15f, 2.45f);
  // Scale 2: medium criss-crossing tissue-paper crepe cross-hatching
  const float med_a = crease_ridge((py * 112.0f + px * 72.0f - pz * 46.0f) * scale_mul + w2 * 0.85f, 2.65f);
  const float med_b = crease_ridge((px * 118.0f - py * 86.0f + pz * 78.0f) * scale_mul - w1 * 0.80f + 0.7f, 2.75f);
  // Scale 3: fine parchment cross-grain micro-crepe
  const float fin_a = crease_ridge((py * 192.0f - px * 115.0f + pz * 92.0f) * scale_mul + (m_fin - 0.5f) * 2.2f, 2.95f);

  const float mac_net = clamp01(mac_a * 0.56f + mac_b * 0.54f + 0.24f * mac_a * mac_b);
  const float med_net = clamp01(med_a * 0.52f + med_b * 0.50f);
  const float fur = clamp01(mac_net * 0.54f + med_net * 0.36f + fin_a * 0.18f) * (0.64f + 0.36f * m_fin);
  const float pil = clamp01(1.0f - mac_net * 1.12f) * (0.55f + 0.45f * (1.0f - med_net));
  return {fur, pil};
}

}  // namespace detail

/// Applies full-body 90-year-old parchment skin synthesis across all 5 body atlas tiles:
///   0 = Torso, Neck, Sternum, Pendulous Breast Envelope, Abdomen, Flanks & Buttocks
///   1 = Thighs, Knees, Calves & Shins
///   2 = Upper Arms, Triceps Batwings, Elbows & Forearms
///   3 = Hands, Knuckles & Dorsal Hand Veins/Lentigines
///   4 = Feet & Ankles
///
/// Strictly zero-op for `age_years <= 35.0f` (and `ger_90 == 0` for `age_years <= 58.0f`).
inline void apply_body_parchment_crepe_90y(
    int tile, float v_n, float cth, float sth, float px, float py, float pz, uint32_t tseed,
    float age_years, bool is_male, float mel_shield, float pheo_boost, float vasc_vis,
    float m_mac, float m_med, float m_fin,
    float& h, float& occ, float& mel, float& hb, float& pheo, float& sebum) noexcept {
  // STRICT ZERO-DRIFT GUARD: exact 0.000000 no-op for age <= 35 (and <= 58)
  if (age_years <= 35.0f) return;
  const float ger_90 = detail::smoothstep01(58.0f, 92.0f, age_years);
  if (ger_90 <= 0.0f) return;

  // Xerotic dry matte parchment surface (eliminates youthful sebum sheen across entire body)
  sebum *= (1.0f - 0.86f * ger_90);

  // Shared collar seam constants guaranteeing |dMel|, |dHb|, |dPheo| < 0.005 across seams
  constexpr float kWristSun  = 0.56f;
  constexpr float kWristPale = 0.26f;
  constexpr float kAnkleSun  = 0.28f;
  constexpr float kAnklePale = 0.68f;

  // Idiopathic guttate hypomelanosis (sparse tiny porcelain-white aged dermal spots)
  const float igh_n = detail::vnoise3(px * 112.0f + 7.2f, py * 112.0f - 3.4f, pz * 112.0f + 5.1f, tseed + 4513u);
  const float igh_spot = detail::smoothstep01(0.86f, 0.96f, igh_n) * mel_shield;

  // Multi-scale translucent bluish-green subcutaneous venous network (mip-safe width!)
  auto add_ger_veins = [&](float vz, float bump_h, float cool_str) noexcept {
    if (vz < 0.01f || mel_shield < 0.05f) return;
    // Domain-warped organic sinuous veins that stay resolved even on 1.5K..2K body tiles
    const float vw_x = (detail::fbm3(px * 14.0f + 3.1f, py * 10.0f - 1.7f, pz * 14.0f + 2.4f, tseed + 4583u, 2) - 0.5f) * 0.22f;
    const float vw_z = (detail::fbm3(px * 14.0f - 2.3f, py * 10.0f + 4.1f, pz * 14.0f - 1.9f, tseed + 4603u, 2) - 0.5f) * 0.22f;
    const float f1 = detail::fbm3((px + vw_x) * 24.0f + 1.9f, py * 10.5f + 2.8f, (pz + vw_z) * 24.0f - 2.1f, tseed + 4621u, 3);
    const float f2 = detail::fbm3((px - vw_z) * 52.0f - 2.7f, py * 24.0f + 5.1f, (pz + vw_x) * 52.0f + 1.4f, tseed + 4729u, 2);
    const float f3 = detail::fbm3(px * 96.0f + 4.3f, py * 48.0f - 1.6f, pz * 96.0f - 3.2f, tseed + 4831u, 2);
    const float trunk = 1.0f - detail::smoothstep01(0.018f, 0.082f, std::fabs(f1 - 0.50f));
    const float branch = (1.0f - detail::smoothstep01(0.014f, 0.060f, std::fabs(f2 - 0.50f))) * 0.74f;
    const float reticular = (1.0f - detail::smoothstep01(0.010f, 0.042f, std::fabs(f3 - 0.50f))) * 0.48f;
    const float v_mod = detail::smoothstep01(0.20f, 0.76f, m_mac * 0.56f + m_med * 0.44f);
    const float vw = detail::clamp01(std::max(trunk, std::max(branch, reticular))) * v_mod * vz * mel_shield * ger_90;
    if (vw <= 0.002f) return;
    // Drive pheo sharply below 0.50 -> triggers cool bluish-green venous shift in CPU/GPU shaders!
    hb -= vw * 0.145f * cool_str;
    pheo = std::min(pheo, 0.46f) - vw * 0.52f * cool_str;
    mel += vw * 0.036f;
    h += vw * bump_h;
  };

  // Weathered ochre-tan photoaging + multi-scale senile lentigines (sun-exposed zones)
  auto add_photoaged_ochre = [&](float sun_w, float lent_scale) noexcept {
    if (sun_w < 0.01f) return;
    const float s = sun_w * ger_90;
    float lent = 0.0f;
    if (lent_scale > 0.005f) {
      const float l1 = detail::vnoise3(px * 44.0f + 3.2f, py * 44.0f + 1.8f, pz * 44.0f - 4.1f, tseed + 4909u);
      const float l2 = detail::vnoise3(px * 92.0f - 5.1f, py * 92.0f + 6.3f, pz * 92.0f + 2.4f, tseed + 4993u);
      const float l3 = detail::vnoise3(px * 158.0f + 1.7f, py * 158.0f - 4.2f, pz * 158.0f + 3.6f, tseed + 5051u);
      lent = detail::clamp01(detail::smoothstep01(0.70f, 0.90f, l1 + (m_med - 0.5f) * 0.16f) * 0.82f +
                             detail::smoothstep01(0.74f, 0.92f, l2) * 0.52f +
                             detail::smoothstep01(0.80f, 0.95f, l3) * 0.30f) * lent_scale * mel_shield;
    }
    // Weathered yellow-ochre solar elastosis + brown lentigines, killing youthful pink hb!
    mel += (0.032f * (0.62f + 0.38f * m_mac) + lent * 0.068f) * s * (0.45f + 0.55f * mel_shield);
    pheo += (0.072f * (0.64f + 0.36f * m_med) + lent * 0.056f) * s * pheo_boost;
    hb -= (0.092f + 0.024f * lent) * s * vasc_vis;
  };

  // Sun-protected 90y parchment-thin desaturated ivory-alabaster skin (kills 55y peachy-pink!)
  auto apply_parchment_ivory = [&](float pale_w, float igh_w) noexcept {
    if (pale_w < 0.01f) return;
    const float pw = pale_w * ger_90;
    // Strong hb suppression eliminates rosy youthful pink; slight mel drop + parchment tone variation
    mel -= ((0.044f + 0.018f * (0.5f - m_mac)) * pw + igh_spot * 0.048f * igh_w * ger_90) * mel_shield;
    hb  -= (0.155f + 0.024f * (m_med - 0.5f)) * pw * vasc_vis;
    // Shift toward desaturated ivory-parchment ochre (subtle mottled warmth, zero pink saturation)
    const float ivory_pheo = 0.455f + 0.028f * (m_mac - 0.5f) + 0.018f * (m_med - 0.5f);
    pheo = pheo + (ivory_pheo - pheo) * (0.46f * pw);
  };

  // Sparse scattered senile lentigines even on mildly sun-exposed trunk/shoulders/thighs
  auto add_body_lentigines = [&](float zone_w) noexcept {
    if (zone_w < 0.01f || mel_shield < 0.06f) return;
    const float n1 = detail::vnoise3(px * 48.0f - 2.4f, py * 48.0f + 5.3f, pz * 48.0f + 1.1f, tseed + 5171u);
    const float n2 = detail::vnoise3(px * 104.0f + 6.1f, py * 104.0f - 3.7f, pz * 104.0f - 2.8f, tseed + 5209u);
    const float sp = detail::clamp01(detail::smoothstep01(0.79f, 0.94f, n1) * 0.85f +
                                     detail::smoothstep01(0.83f, 0.96f, n2) * 0.45f) * zone_w * mel_shield * ger_90;
    if (sp <= 0.002f) return;
    mel += sp * 0.056f;
    pheo += sp * 0.042f * pheo_boost;
    hb -= sp * 0.025f;
  };

  // ============================================================================================
  // TILE 0: TORSO, NECK, STERNUM/DECOLLETAGE, PENDULOUS BREAST ENVELOPE, ABDOMEN & GLUTEALS
  // ============================================================================================
  if (tile == 0) {
    const float front_w = detail::smoothstep01(-0.10f, 0.52f, cth);
    const float back_w  = detail::smoothstep01(-0.10f, 0.52f, -cth);
    const float lat_w   = detail::smoothstep01(0.30f, 0.82f, std::fabs(sth));
    const float neck_sun = detail::smoothstep01(0.76f, 0.96f, v_n) *
                           detail::clamp01(0.34f + front_w * 0.46f + lat_w * 0.22f + back_w * 0.14f);
    // Subtle sun-exposed V-neck / upper clavicle photoaging against pale ivory trunk
    const float vneck_sun = detail::smoothstep01(0.68f, 0.84f, v_n) * (1.0f - detail::smoothstep01(0.92f, 0.99f, v_n)) *
                            front_w * (1.0f - detail::smoothstep01(0.18f, 0.44f, std::fabs(sth))) * 0.42f;
    add_photoaged_ochre(detail::clamp01(neck_sun * 0.48f + vneck_sun), 0.72f);
    apply_parchment_ivory(detail::clamp01(1.0f - neck_sun * 0.52f - vneck_sun * 0.55f), 0.85f);
    // Scattered senile lentigines on upper chest, clavicles, shoulders & upper back
    const float upper_trunk_z = detail::smoothstep01(0.56f, 0.74f, v_n) * (1.0f - detail::smoothstep01(0.94f, 0.99f, v_n));
    add_body_lentigines(upper_trunk_z * 0.65f + (1.0f - upper_trunk_z) * 0.22f);

    const auto crepe = detail::eval_parchment_lattice(px, py, pz, m_mac, m_med, m_fin, 1.0f, 2.8f);

    // 0a. Razor-sharp 4 vertical anterior platysmal neck cords + shadowed inter-cord troughs + neck crepe
    const float plat_z = detail::smoothstep01(0.81f, 0.86f, v_n) * (1.0f - detail::smoothstep01(0.97f, 1.00f, v_n)) *
                         front_w * (1.0f - detail::smoothstep01(0.32f, 0.52f, std::fabs(sth)));
    if (plat_z > 0.01f) {
      const float cords = detail::clamp01(std::exp(-std::pow((std::fabs(sth) - 0.092f) / 0.026f, 2.0f)) +
                                          std::exp(-std::pow((std::fabs(sth) - 0.215f) / 0.030f, 2.0f)) * 0.88f) * plat_z;
      const float troughs = detail::clamp01(std::exp(-std::pow(std::fabs(sth) / 0.042f, 2.0f)) +
                                            std::exp(-std::pow((std::fabs(sth) - 0.154f) / 0.028f, 2.0f)) * 0.92f +
                                            std::exp(-std::pow((std::fabs(sth) - 0.278f) / 0.035f, 2.0f)) * 0.70f) * plat_z;
      const float neck_cr = (detail::crease_ridge((v_n - 0.83f) * 145.0f + (m_med - 0.5f) * 2.4f, 2.5f) * 0.58f +
                             detail::crease_ridge(sth * 95.0f + (v_n - 0.83f) * 65.0f + (m_fin - 0.5f) * 2.0f, 2.7f) * 0.44f) * plat_z;
      h += (cords * 0.34f - troughs * 0.28f - neck_cr * 0.24f) * ger_90;
      occ *= (1.0f - detail::clamp01((troughs * 0.26f + neck_cr * 0.24f) * ger_90));
      mel += (troughs * 0.028f + neck_cr * 0.022f) * ger_90;
    }

    // 0b. Deep supraclavicular hollows & sternal jugular notch
    const float sup_cl_z = std::exp(-std::pow((v_n - 0.802f) / 0.024f, 2.0f)) *
                           detail::smoothstep01(0.14f, 0.28f, std::fabs(sth)) *
                           (1.0f - detail::smoothstep01(0.54f, 0.72f, std::fabs(sth))) * front_w;
    const float jug_z = std::exp(-std::pow((v_n - 0.785f) / 0.022f, 2.0f)) *
                        std::exp(-std::pow(sth / 0.095f, 2.0f)) * front_w;
    if (sup_cl_z > 0.01f || jug_z > 0.01f) {
      h -= (sup_cl_z * 0.20f + jug_z * 0.22f) * ger_90;
      occ *= (1.0f - detail::clamp01((sup_cl_z * 0.22f + jug_z * 0.24f) * ger_90));
    }

    // 0c. Chest / Sternum / Decolletage criss-crossing parchment wrinkles + pendulous breast
    //     envelope longitudinal tension drapery & tissue-paper cross-hatching!
    const float decol_z = detail::smoothstep01(0.52f, 0.62f, v_n) * (1.0f - detail::smoothstep01(0.79f, 0.86f, v_n)) *
                          front_w * (1.0f - detail::smoothstep01(0.56f, 0.84f, std::fabs(sth)));
    const float diag_a = detail::crease_ridge(std::fabs(sth) * 86.0f + v_n * 72.0f + (m_mac - 0.5f) * 3.4f, 2.4f);
    const float diag_b = detail::crease_ridge(std::fabs(sth) * 92.0f - v_n * 80.0f + (m_med - 0.5f) * 2.8f + 1.2f, 2.6f);
    const float diag_stria = detail::clamp01(diag_a * 0.62f + diag_b * 0.54f) * (0.62f + 0.38f * m_fin) * decol_z;

    // Pendulous breast skin envelope (stretched upper pedicle vertical cords + sagging lower bag crepe)
    const float breast_env_z = (!is_male)
                                   ? (detail::smoothstep01(0.32f, 0.42f, v_n) * (1.0f - detail::smoothstep01(0.72f, 0.80f, v_n)) *
                                      detail::smoothstep01(0.14f, 0.26f, std::fabs(sth)) *
                                      (1.0f - detail::smoothstep01(0.64f, 0.84f, std::fabs(sth))) * front_w)
                                   : 0.0f;
    const float ped_vert = (!is_male)
                               ? (detail::clamp01(
                                      detail::crease_ridge((std::fabs(sth) - 0.40f) * 112.0f + v_n * 38.0f +
                                                           (m_mac - 0.5f) * 4.0f + (m_med - 0.5f) * 2.2f + 0.8f, 2.2f) * 0.72f +
                                      detail::crease_ridge(v_n * 118.0f - std::fabs(sth) * 58.0f +
                                                           (m_med - 0.5f) * 2.8f, 2.7f) * 0.48f) *
                                  breast_env_z)
                               : 0.0f;

    // 0d. Pale desaturated involuted 90y areola/nipple texture fallback (FULL == 0 & males;
    //     in FULL == 1 females use the 3D NAC island which inherits our pale desaturated ivory base!)
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    const bool paint_tex_ar = is_male;
#else
    const bool paint_tex_ar = true;
#endif
    if (paint_tex_ar && front_w > 0.25f) {
      const float ar_v0 = is_male ? 0.695f : (0.415f + ((sth >= 0.0f) ? -0.015f : 0.009f));
      const float d_ar = std::hypot((std::fabs(sth) - (is_male ? 0.535f : 0.565f)) / (is_male ? 0.055f : 0.095f),
                                    (v_n - ar_v0) / (is_male ? 0.020f : 0.036f));
      if (d_ar < 1.35f) {
        const float ar_m = (1.0f - detail::smoothstep01(0.54f, 1.15f, d_ar + (m_fin - 0.5f) * 0.16f)) *
                           detail::smoothstep01(0.42f, 0.82f, cth);
        const float nip_m = (1.0f - detail::smoothstep01(0.12f, 0.34f, d_ar)) * detail::smoothstep01(0.42f, 0.82f, cth);
        const float ar_wr = (detail::crease_ridge(d_ar * 22.0f + (m_med - 0.5f) * 2.2f, 2.5f) * 0.68f +
                             detail::crease_ridge(sth * 135.0f + v_n * 115.0f, 2.8f) * 0.42f) * ar_m;
        // Pale dusty beige-taupe low-contrast senile areola matching 90y reference photos (zero bright pink!)
        mel += (ar_m * 0.022f + nip_m * 0.012f) * ger_90;
        hb  += (ar_m * 0.016f + nip_m * 0.010f) * ger_90 * vasc_vis;
        pheo += ar_m * 0.024f * ger_90;
        h += (nip_m * 0.045f - ar_wr * 0.165f) * ger_90;
        occ *= (1.0f - detail::clamp01(ar_wr * 0.22f * ger_90));
      }
    }

    // 0e. Stacked horizontal tissue-paper abdominal accordion folds + diagonal cross-hatching +
    //     epigastric arch + deepened horizontal hooded umbilical slit + flank/subgluteal drapery!
    const float abd_z = detail::smoothstep01(0.12f, 0.22f, v_n) * (1.0f - detail::smoothstep01(0.49f, 0.59f, v_n)) *
                        front_w * (1.0f - detail::smoothstep01(0.54f, 0.80f, std::fabs(sth)));
    const float abd_macro = detail::crease_ridge((v_n - 0.18f) * 96.0f + 0.42f * std::sin(sth * 6.5f) + (m_mac - 0.5f) * 2.8f, 2.25f);
    const float abd_fine  = detail::crease_ridge((v_n - 0.18f) * 188.0f + std::fabs(sth) * 44.0f + (m_med - 0.5f) * 2.6f, 2.65f);
    const float abd_cr = detail::clamp01(abd_macro * 0.82f + abd_fine * 0.56f) * abd_z;
    const float epi_arch = std::exp(-std::pow((v_n - (0.485f - 0.045f * sth * sth)) / 0.016f, 2.0f)) *
                           front_w * (1.0f - detail::smoothstep01(0.42f, 0.68f, std::fabs(sth)));
    const float umb_d = std::hypot(sth / 0.074f, (v_n - 0.355f) / 0.017f);
    const float umb_slit = std::exp(-umb_d * umb_d * 1.45f) * detail::smoothstep01(0.70f, 0.96f, cth);
    const float flank_cr = detail::clamp01(
                               detail::crease_ridge(v_n * 108.0f + std::fabs(sth) * 52.0f + (m_mac - 0.5f) * 3.0f, 2.4f) * 0.72f +
                               detail::crease_ridge(v_n * 172.0f - std::fabs(sth) * 48.0f + (m_med - 0.5f) * 2.4f, 2.7f) * 0.45f) *
                           detail::clamp01(lat_w * 0.84f + back_w * 0.64f) *
                           detail::smoothstep01(0.08f, 0.20f, v_n) * (1.0f - detail::smoothstep01(0.74f, 0.86f, v_n));
    const float gl_back_z = detail::smoothstep01(0.04f, 0.11f, v_n) * (1.0f - detail::smoothstep01(0.24f, 0.32f, v_n)) *
                            back_w * detail::smoothstep01(0.08f, 0.22f, std::fabs(sth)) *
                            (1.0f - detail::smoothstep01(0.66f, 0.86f, std::fabs(sth)));
    const float subgl_arch = v_n - (0.105f + 0.032f * detail::smoothstep01(0.16f, 0.58f, std::fabs(sth)));
    const float subgl_f = (std::exp(-std::pow(subgl_arch / 0.013f, 2.0f)) +
                           0.76f * std::exp(-std::pow((subgl_arch - 0.034f) / 0.015f, 2.0f))) * gl_back_z;

    const float tot_cr = detail::clamp01(crepe.furrow * 0.42f + diag_stria * 0.58f + ped_vert * 0.56f +
                                         abd_cr * 0.72f + epi_arch * 0.62f + umb_slit * 0.88f +
                                         flank_cr * 0.56f + subgl_f * 0.68f);
    h -= (crepe.furrow * 0.155f + diag_stria * 0.225f + ped_vert * 0.215f +
          abd_cr * 0.275f + epi_arch * 0.220f + umb_slit * 0.310f +
          flank_cr * 0.195f + subgl_f * 0.235f) * ger_90;
    h += crepe.pillow * 0.075f * ger_90;
    occ *= (1.0f - detail::clamp01((crepe.furrow * 0.145f + diag_stria * 0.205f + ped_vert * 0.185f +
                                    abd_cr * 0.245f + epi_arch * 0.210f + umb_slit * 0.300f +
                                    flank_cr * 0.165f + subgl_f * 0.215f) * ger_90));
    mel += tot_cr * 0.028f * ger_90;

    // Prominent bluish-green translucent veins across sternum/decolletage, upper breast envelope & abdomen
    add_ger_veins(detail::clamp01(decol_z * 0.92f + breast_env_z * 0.78f +
                                  detail::smoothstep01(0.38f, 0.64f, v_n) * (1.0f - detail::smoothstep01(0.76f, 0.86f, v_n)) *
                                  front_w * 0.68f + abd_z * 0.56f + lat_w * 0.48f), 0.042f, 1.18f);

  // ============================================================================================
  // TILE 1: THIGHS, KNEES, CALVES & SHINS (seamless ankle match to Tile 4 at v_n -> 0.0!)
  // ============================================================================================
  } else if (tile == 1) {
    const float ant_w = detail::smoothstep01(0.12f, 0.75f, cth);
    const float post_w = detail::smoothstep01(0.12f, 0.75f, -cth);
    const float med_w = detail::smoothstep01(-0.10f, 0.72f, -sth);
    const float thigh_w = detail::smoothstep01(0.54f, 0.66f, v_n);
    const float shin_lo = 1.0f - detail::smoothstep01(0.08f, 0.38f, v_n);
    // Feather ankle cuff seamlessly to shared constants at v_n <= 0.05 (0.000 dE Tile-1/Tile-4 seam!)
    const float ak_cuff_m = 1.0f - detail::smoothstep01(0.05f, 0.16f, v_n);
    const float ak_tex_k  = detail::smoothstep01(0.05f, 0.14f, v_n);
    const float sun_leg   = std::lerp(shin_lo * 0.28f, kAnkleSun, ak_cuff_m);
    const float pale_leg  = std::lerp(detail::clamp01(thigh_w * 0.96f + (1.0f - thigh_w) * 0.74f), kAnklePale, ak_cuff_m);
    apply_parchment_ivory(pale_leg, ak_tex_k);
    add_photoaged_ochre(sun_leg, 0.80f * ak_tex_k);
    add_body_lentigines((1.0f - thigh_w) * 0.55f * ak_tex_k + thigh_w * 0.22f);

    const auto crepe = detail::eval_parchment_lattice(px, py, pz, m_mac, m_med, m_fin, 1.08f, 2.7f);

    // Medial/anterior/posterior thigh sagging longitudinal + criss-crossing tissue-paper crepe
    const float med_th_z = detail::smoothstep01(0.55f, 0.64f, v_n) * (1.0f - detail::smoothstep01(0.92f, 0.99f, v_n)) *
                           detail::clamp01(med_w * 0.96f + ant_w * 0.52f + post_w * 0.68f);
    const float med_th_cr = detail::clamp01(
                                detail::crease_ridge(sth * 102.0f + cth * 58.0f + v_n * 34.0f + (m_mac - 0.5f) * 3.2f, 2.3f) * 0.76f +
                                detail::crease_ridge(v_n * 116.0f - sth * 64.0f + (m_med - 0.5f) * 2.6f, 2.6f) * 0.52f) * med_th_z;

    // Stacked arcuate suprapatellar & peripatellar knee folds (protects central patella cap!)
    const float pat_cap_guard = 1.0f - std::exp(-std::pow((v_n - 0.500f) / 0.026f, 2.0f)) *
                                           std::exp(-std::pow(sth / 0.34f, 2.0f));
    const float sup_pat_z = detail::smoothstep01(0.512f, 0.548f, v_n) * (1.0f - detail::smoothstep01(0.588f, 0.648f, v_n)) * ant_w;
    const float peri_pat_z = std::exp(-std::pow((v_n - 0.502f) / 0.056f, 2.0f)) *
                             detail::smoothstep01(0.18f, 0.46f, std::fabs(sth)) * ant_w;
    const float pat_warp = (m_mac - 0.5f) * 4.0f + (m_med - 0.5f) * 2.4f + (m_fin - 0.5f) * 1.4f;
    const float pat_diag_a = (v_n - 0.525f) * 118.0f + std::fabs(sth) * 16.0f + 0.028f * sth * sth * 118.0f + pat_warp + 1.35f;
    const float pat_diag_b = (v_n - 0.525f) * 96.0f - std::fabs(sth) * 22.0f + pat_warp * 0.85f + 2.45f;
    const float sup_pat_f = (detail::crease_ridge(pat_diag_a, 2.15f) * 0.60f +
                             detail::crease_ridge(pat_diag_b, 2.35f) * 0.44f) *
                            detail::clamp01(sup_pat_z + peri_pat_z * 0.74f) * pat_cap_guard;
    const float pat_prom = std::exp(-std::pow((v_n - 0.500f) / 0.062f, 2.0f)) * ant_w;
    const float pop_z = std::exp(-std::pow((v_n - 0.500f) / 0.058f, 2.0f)) * post_w;
    const float pop_f = detail::crease_ridge((v_n - 0.500f) * 145.0f + (m_med - 0.5f) * 2.2f, 2.6f) * pop_z;

    // Circumferential dry transverse accordion crepe on lower shin/calf (feathered cleanly at ankle cuff!)
    const float shin_acc_z = detail::smoothstep01(0.11f, 0.23f, v_n) * (1.0f - detail::smoothstep01(0.34f, 0.44f, v_n));
    const float shin_acc = detail::clamp01(
                               detail::crease_ridge(v_n * 155.0f + 0.28f * std::sin(sth * 5.0f) + (m_med - 0.5f) * 2.4f, 2.4f) * 0.72f +
                               detail::crease_ridge(v_n * 96.0f + sth * 36.0f + (m_mac - 0.5f) * 2.0f, 2.6f) * 0.48f) * shin_acc_z;

    hb += pat_prom * 0.020f * ger_90 * vasc_vis;
    pheo -= (pat_prom * 0.036f + shin_lo * 0.045f * m_mac * ak_tex_k) * ger_90;
    const float leg_cr = crepe.furrow * (0.148f * ak_tex_k);
    h -= (leg_cr + med_th_cr * 0.245f + sup_pat_f * 0.135f + pop_f * 0.195f + shin_acc * 0.185f) * ger_90;
    h += crepe.pillow * 0.068f * ak_tex_k * ger_90;
    occ *= (1.0f - detail::clamp01((crepe.furrow * 0.132f * ak_tex_k + med_th_cr * 0.205f + sup_pat_f * 0.110f +
                                    pop_f * 0.175f + shin_acc * 0.155f) * ger_90));
    mel += detail::clamp01(med_th_cr * 0.6f + sup_pat_f * 0.5f + shin_acc * 0.6f) * 0.024f * ger_90;

    // Reticular bluish-green thigh/popliteal/calf veins (feathered at ankle seam!)
    add_ger_veins(detail::clamp01((1.0f - detail::smoothstep01(0.38f, 0.54f, v_n)) *
                                  (0.78f + 0.22f * detail::clamp01(post_w + med_w)) +
                                  pop_z * 0.92f + med_th_z * 0.72f + thigh_w * 0.52f) * ak_tex_k, 0.068f, 1.24f);

  // ============================================================================================
  // TILE 2: UPPER ARMS, BATWINGS, ELBOWS & WEATHERED FOREARMS (seamless wrist match to Tile 3!)
  // ============================================================================================
  } else if (tile == 2) {
    const float ext_w = detail::smoothstep01(0.08f, 0.72f, cth);
    const float flx_w = detail::smoothstep01(0.08f, 0.72f, -cth);
    const float out_w = detail::smoothstep01(-0.15f, 0.68f, sth);
    const float in_w  = detail::smoothstep01(-0.15f, 0.68f, -sth);
    // Gradual mid-humerus short-sleeve photoaging line (pale upper arm -> weathered ochre forearm)
    const float sleeve_sun = 1.0f - detail::smoothstep01(0.45f, 0.80f, v_n);
    const float fore_dir = detail::clamp01(0.58f + 0.42f * detail::clamp01(out_w * 0.72f + ext_w * 0.64f));
    const float wr_cuff_m = 1.0f - detail::smoothstep01(0.02f, 0.14f, v_n);
    const float sun_arm   = std::lerp(sleeve_sun * fore_dir * 0.74f, kWristSun, wr_cuff_m);
    const float pale_arm  = std::lerp(detail::clamp01(1.0f - sleeve_sun * (0.64f + 0.22f * fore_dir)), kWristPale, wr_cuff_m);
    const float wr_tex_k  = detail::smoothstep01(0.02f, 0.09f, v_n);
    add_photoaged_ochre(sun_arm, 0.96f * wr_tex_k);
    apply_parchment_ivory(pale_arm, wr_tex_k);

    const auto crepe = detail::eval_parchment_lattice(px, py, pz, m_mac, m_med, m_fin, 1.15f, 2.9f);

    // Long vertical/oblique triceps batwing & inner-arm skin drapery cords + tissue-paper cross-crepe
    const float bat_z = detail::smoothstep01(0.48f, 0.58f, v_n) * (1.0f - detail::smoothstep01(0.88f, 0.97f, v_n)) *
                        detail::clamp01(ext_w * 0.85f + in_w * 0.92f + flx_w * 0.55f);
    const float bat_cr = detail::clamp01(
                             detail::crease_ridge(sth * 108.0f + cth * 88.0f + v_n * 28.0f + (m_mac - 0.5f) * 3.2f, 2.2f) * 0.82f +
                             detail::crease_ridge(v_n * 112.0f - sth * 54.0f + (m_med - 0.5f) * 2.4f, 2.6f) * 0.48f) * bat_z;

    // Heavy olecranon elbow leather-crepe folds & antecubital fossa creases
    const float olec_z = std::exp(-std::pow((v_n - 0.500f) / 0.072f, 2.0f)) * ext_w;
    const float olec_f = detail::clamp01(
                             detail::crease_ridge((v_n - 0.500f) * 145.0f + (m_med - 0.5f) * 2.6f, 2.2f) * 0.80f +
                             detail::crease_ridge(sth * 85.0f + (v_n - 0.500f) * 85.0f, 2.6f) * 0.44f) * olec_z;
    const float ante_z = std::exp(-std::pow((v_n - 0.500f) / 0.052f, 2.0f)) * flx_w;
    const float ante_f = detail::crease_ridge((v_n - 0.500f) * 168.0f, 2.7f) * ante_z;

    // Coarse sun-weathered parchment cross-hatched crepe along entire forearm
    const float fore_z = detail::smoothstep01(0.05f, 0.14f, v_n) * (1.0f - detail::smoothstep01(0.44f, 0.58f, v_n));
    const float fore_cr = detail::clamp01(
                              detail::crease_ridge(v_n * 138.0f + sth * 68.0f + (m_med - 0.5f) * 2.8f, 2.4f) * 0.72f +
                              detail::crease_ridge(sth * 116.0f - v_n * 82.0f + (m_mac - 0.5f) * 2.6f, 2.6f) * 0.58f) * fore_z;

    // Occasional subtle senile actinic purpura ecchymosis on thin dorsal forearm skin
    const float purp_arm = detail::smoothstep01(0.84f, 0.95f,
                               detail::fbm3(px * 28.0f + 4.1f, py * 28.0f - 3.7f, pz * 28.0f + 2.9f, tseed + 5119u, 2)) *
                           fore_z * ext_w * wr_tex_k * ger_90;
    if (purp_arm > 0.01f) {
      mel += purp_arm * 0.022f;
      hb  += purp_arm * 0.036f * vasc_vis;
      pheo -= purp_arm * 0.085f;
    }

    h -= (crepe.furrow * (0.165f * wr_tex_k) + bat_cr * 0.275f + olec_f * 0.295f +
          ante_f * 0.195f + fore_cr * 0.235f) * ger_90;
    h += crepe.pillow * 0.075f * wr_tex_k * ger_90;
    occ *= (1.0f - detail::clamp01((crepe.furrow * (0.145f * wr_tex_k) + bat_cr * 0.235f + olec_f * 0.265f +
                                    ante_f * 0.175f + fore_cr * 0.205f) * ger_90));
    mel += detail::clamp01(bat_cr * 0.45f + olec_f * 0.65f + fore_cr * 0.60f) * 0.030f * ger_90;

    // Prominent bluish-green translucent forearm & antecubital veins (feathered cleanly at wrist!)
    add_ger_veins(detail::clamp01((1.0f - detail::smoothstep01(0.42f, 0.60f, v_n)) *
                                  (0.76f + 0.24f * detail::clamp01(flx_w + ext_w * 0.78f)) +
                                  ante_z * 0.94f + bat_z * 0.56f) * wr_tex_k, 0.082f, 1.32f);

  // ============================================================================================
  // TILE 3: HANDS, KNUCKLES & DORSAL VEINS/LENTIGINES (seamless wrist match to Tile 2!)
  // ============================================================================================
  } else if (tile == 3) {
    const float dors_w = detail::smoothstep01(-0.08f, 0.55f, cth);
    const float palm_w = detail::smoothstep01(-0.08f, 0.55f, -cth);
    const float wr_fade  = 1.0f - detail::smoothstep01(0.76f, 0.94f, v_n);
    const float wr_tex_k = 1.0f - detail::smoothstep01(0.88f, 0.97f, v_n);
    // Neutralize base palm_w Hb/Mel jump right at wrist cuff (v_n -> 1.0) so ZERO seam exists!
    const float palm_cuff_fix = detail::smoothstep01(0.76f, 0.97f, v_n) * detail::smoothstep01(-0.05f, 0.58f, -cth) * ger_90;
    hb  -= palm_cuff_fix * detail::smoothstep01(0.35f, 0.78f, v_n) * 0.135f * vasc_vis;
    mel += palm_cuff_fix * (0.038f + 0.11f * 0.12f);

    const float dip_w  = std::exp(-std::pow((v_n - 0.135f) / 0.038f, 2.0f)) * dors_w;
    const float pip_w  = std::exp(-std::pow((v_n - 0.295f) / 0.050f, 2.0f)) * dors_w;
    const float mcp_w  = std::exp(-std::pow((v_n - 0.485f) / 0.058f, 2.0f)) * dors_w;
    const float dors_b = detail::smoothstep01(0.45f, 0.58f, v_n) * (1.0f - detail::smoothstep01(0.84f, 0.94f, v_n)) * dors_w;
    const float wrist_w = std::exp(-std::pow((v_n - 0.78f) / 0.048f, 2.0f)) * dors_w * wr_tex_k;

    const float sun_hand  = std::lerp(kWristSun, detail::clamp01(0.28f + dors_w * 0.54f), wr_fade);
    const float pale_hand = std::lerp(kWristPale, detail::clamp01(palm_w * 0.62f + (1.0f - dors_w) * 0.24f), wr_fade);
    add_photoaged_ochre(sun_hand, 1.12f * wr_tex_k);
    apply_parchment_ivory(pale_hand, wr_tex_k);

    // Subtle dorsal actinic purpura & mottled age pigmentation
    const float purp_m = detail::smoothstep01(0.80f, 0.93f,
                             detail::fbm3(px * 36.0f + 5.7f, py * 36.0f - 2.3f, pz * 36.0f + 8.1f, tseed + 5107u, 2)) *
                         dors_b * ger_90;
    mel  += purp_m * 0.024f;
    hb   += purp_m * 0.032f * vasc_vis;
    pheo -= purp_m * 0.065f;

    const auto crepe = detail::eval_parchment_lattice(px, py, pz, m_mac, m_med, m_fin, 1.25f, 2.5f);

    const float kn_cr = detail::clamp01(
        detail::crease_ridge((v_n - 0.295f) * 135.0f + (m_fin - 0.5f) * 1.4f, 2.4f) * pip_w +
        detail::crease_ridge((v_n - 0.135f) * 150.0f + (m_fin - 0.5f) * 1.2f, 2.4f) * dip_w * 0.92f +
        detail::crease_ridge((v_n - 0.485f) * 115.0f + (m_med - 0.5f) * 1.6f, 2.4f) * mcp_w * 0.90f);
    const float wr_cr = detail::crease_ridge((v_n - 0.78f) * 135.0f + (m_med - 0.5f) * 1.6f, 2.6f) * wrist_w;
    const float dors_cr = detail::clamp01(
                              detail::crease_ridge(py * 165.0f + px * 110.0f + (m_med - 0.5f) * 2.4f, 2.5f) * 0.65f +
                              detail::crease_ridge(px * 180.0f - py * 105.0f + (m_fin - 0.5f) * 2.0f, 2.6f) * 0.58f) * dors_b;
    const float palm_cr = detail::crease_ridge(v_n * 110.0f + sth * 68.0f + (m_mac - 0.5f) * 1.8f, 2.7f) * palm_w * wr_tex_k;

    h -= (kn_cr * 0.295f + wr_cr * 0.052f + dors_cr * 0.265f + palm_cr * 0.145f + crepe.furrow * (0.145f * wr_tex_k)) * ger_90;
    h += crepe.pillow * 0.068f * wr_tex_k * ger_90;
    occ *= (1.0f - detail::clamp01((kn_cr * 0.285f + wr_cr * 0.040f + dors_cr * 0.245f + palm_cr * 0.130f +
                                    crepe.furrow * (0.130f * wr_tex_k)) * ger_90));
    mel += detail::clamp01(kn_cr * 0.55f + dors_cr * 0.65f) * 0.034f * ger_90;

    // Prominent raised bluish-green subcutaneous dorsal hand venous arch & tributaries!
    add_ger_veins(detail::clamp01(dors_b * 1.25f + wrist_w * 0.55f) * wr_tex_k, 0.115f, 1.48f);

  // ============================================================================================
  // TILE 4: FEET & ANKLES (seamless distal-shin ankle match to Tile 1 at v_n -> 1.0!)
  // ============================================================================================
  } else {
    const float dors_w  = detail::smoothstep01(-0.08f, 0.55f, cth);
    const float plant_w = detail::smoothstep01(-0.08f, 0.55f, -cth);
    // Feather cleanly to exact kAnkleSun / kAnklePale at v_n >= 0.95 (0.000 dE ankle seam!)
    const float ak_fade  = 1.0f - detail::smoothstep01(0.70f, 0.95f, v_n);
    const float ak_tex_k = 1.0f - detail::smoothstep01(0.86f, 0.95f, v_n);
    const float arch_d = detail::smoothstep01(0.24f, 0.42f, v_n) * (1.0f - detail::smoothstep01(0.76f, 0.90f, v_n)) * dors_w;
    const float ank_z  = std::exp(-std::pow((v_n - 0.74f) / 0.060f, 2.0f)) * dors_w * ak_fade;
    const float toe_z  = std::exp(-std::pow((v_n - 0.18f) / 0.055f, 2.0f)) * dors_w;

    const float sun_foot  = std::lerp(kAnkleSun, dors_w * 0.38f, ak_fade);
    const float pale_foot = std::lerp(kAnklePale, detail::clamp01(plant_w * 0.60f + (1.0f - dors_w) * 0.52f), ak_fade);
    apply_parchment_ivory(pale_foot, ak_tex_k);
    add_photoaged_ochre(sun_foot, 0.84f * ak_tex_k);

    const auto crepe = detail::eval_parchment_lattice(px, py, pz, m_mac, m_med, m_fin, 1.15f, 2.5f);

    mel  += dors_w * (0.024f + 0.016f * m_mac) * ak_tex_k * ger_90;
    pheo -= dors_w * 0.064f * ak_tex_k * ger_90;
    const float ank_f = detail::crease_ridge((v_n - 0.74f) * 155.0f + (m_med - 0.5f) * 2.2f, 2.4f) * ank_z;
    const float toe_f = detail::crease_ridge((v_n - 0.18f) * 175.0f + (m_fin - 0.5f) * 1.8f, 2.4f) * toe_z;
    h -= (ank_f * 0.235f + toe_f * 0.285f + crepe.furrow * (0.175f * ak_tex_k)) * ger_90;
    h += crepe.pillow * 0.068f * ak_tex_k * ger_90;
    occ *= (1.0f - detail::clamp01((ank_f * 0.215f + toe_f * 0.255f + crepe.furrow * (0.155f * ak_tex_k)) * ger_90));

    // Prominent bluish-green dorsal foot venous arch & malleolar tributaries (feathered at ankle!)
    add_ger_veins(detail::clamp01(arch_d * 1.15f + ank_z * 0.75f) * ak_tex_k, 0.078f, 1.30f);
  }
}

}  // namespace bs::render::geriatric_90y::body_crepe
