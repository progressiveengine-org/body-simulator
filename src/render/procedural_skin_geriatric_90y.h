// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Photo-calibrated 90-year-old geriatric facial & full-body parchment skin synthesis helpers
 * (included by `render/procedural_skin_maps.cpp`).
 *
 * Calibrated directly against real ~90-year-old clinical reference photography:
 *   - Desaturated weathered ivory-ochre parchment complexion (eliminates youthful rosy 55y pink
 *     blush across cheeks, nose, chin, ears, and vermilion lips).
 *   - High-relief multi-scale intersecting `cutis rhomboidalis` (solar-elastosis diamond lattice)
 *     plus fine criss-crossing tissue-paper cross-hatching across face, temples, cheeks, chin,
 *     and anterior neck; deep arched forehead furrows, glabellar "11" + radix + corrugator creases,
 *     radiating crow's feet, heavy upper-eyelid dermatochalasis folds, crisscrossed under-eye bags
 *     and malar festoons, overhanging nasolabial & deep marionette grooves, cobblestone chin, and
 *     dense radial perioral "barcode" lines cutting into thinned dry desaturated vermilion lips.
 *   - Realistic multi-scale senile lentigines (age spots), sparse raised keratotic plaques, subtle
 *     localized micro-capillary telangiectasia, and translucent bluish-violet subcutaneous temple
 *     and infraorbital veins.
 *   - Full-body parchment skin, criss-crossing crepe, subcutaneous bluish-green veins, lentigines,
 *     dry matte roughness, and thinned desaturated senile areola pigmentation delegated cleanly
 *     to `render/geriatric_90y_body_crepe.h`.
 *   - Strictly zero-op (`0.000000` delta) for `age_years <= 35.0f` (and gated on
 *     `smoothstep01(58.0f, 92.0f, age_years)` so all 22y heroes stay 100.000% bit-exact!).
 */

#include "render/geriatric_90y_body_crepe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace bs::render::geriatric_90y {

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

inline std::array<float, 2> hash22(int ix, int iy, uint32_t seed) noexcept {
  const uint32_t h1 = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                               static_cast<uint32_t>(iy) * 668265263u ^ seed);
  const uint32_t h2 = hash_u32(h1 ^ 0x9E3779B9u);
  return {static_cast<float>(h1 & 0x00FFFFFFu) / static_cast<float>(0x01000000u),
          static_cast<float>(h2 & 0x00FFFFFFu) / static_cast<float>(0x01000000u)};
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

struct VoronoiSample {
  float f1 = 1.0f;
  float edge = 1.0f;
  float cell_id = 0.5f;
};

inline VoronoiSample voronoi2(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  float d1 = 8.0f;
  float d2 = 8.0f;
  float cid = 0.5f;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const auto rnd = hash22(ix + dx, iy + dy, seed);
      const float rx = static_cast<float>(dx) + 0.12f + 0.76f * rnd[0] - fx;
      const float ry = static_cast<float>(dy) + 0.12f + 0.76f * rnd[1] - fy;
      const float d2_cur = rx * rx + ry * ry;
      if (d2_cur < d1) {
        d2 = d1;
        d1 = d2_cur;
        cid = rnd[0];
      } else if (d2_cur < d2) {
        d2 = d2_cur;
      }
    }
  }
  const float f1 = std::sqrt(d1);
  return {f1, std::max(0.0f, std::sqrt(d2) - f1), cid};
}

inline float crease_ridge(float phase, float power) noexcept {
  return std::pow(1.0f - std::fabs(std::sin(phase)), power);
}

/// Applies 60-95y photoaged facial parchment ivory-ochre complexion, high-relief cutis
/// rhomboidalis & criss-crossing crepe rhytids, deep forehead/glabellar/crow's-feet/lid/
/// under-eye/nasolabial/marionette/barcode furrows, anterior neck platysmal cords & crepe,
/// translucent temple/infraorbital veins, multi-scale senile lentigines, subtle localized
/// telangiectasia, and pale thinned dry desaturated vermilion lips.
/// Strictly zero-op (`0.000000`) for `age_years <= 35.0f` (and `<= 58.0f`).
inline void apply_face_90y(
    float u, float v, float adu, float side_sgn, uint32_t seed, float age_years,
    float mel_shield, float pheo_boost, float non_lip, float lip_vermilion,
    float forehead_m, float malar_m, float medial_cheek_m, float chin_m, float periorb_m,
    float wr_warp, float n_mac, float n_med, float n_fin,
    float& h, float& occ, float& mel, float& hb, float& pheo_bal, float& px_foll_ao,
    float& ger_sebum_mul) noexcept {
  // STRICT ZERO-DRIFT GUARD: exact 0.000000 no-op for age <= 35 (and <= 58)
  if (age_years <= 35.0f) return;
  const float ger_90 = smoothstep01(58.0f, 92.0f, age_years);
  if (ger_90 <= 0.0f) return;
  const float ger_85 = smoothstep01(72.0f, 92.0f, age_years);
  const float ger_hi = 0.65f * ger_90 + 0.35f * ger_85;

  // Regional photoaging exposure masks anchored to exact BFAC0001 facial UV landmarks
  const float face_front = 1.0f - smoothstep01(0.195f, 0.236f, adu);
  const float collar_v = 0.144f + 0.30f * std::max(0.0f, adu - 0.08f) + 0.65f * std::max(0.0f, adu - 0.17f);
  const float neck_tan_env = smoothstep01(collar_v + 0.012f, collar_v + 0.088f, v);
  const float face_v = neck_tan_env * (1.0f - smoothstep01(0.790f, 0.865f, v));
  const float face_exp = face_front * face_v * non_lip;

  const float temple_m = smoothstep01(0.094f, 0.142f, adu) * (1.0f - smoothstep01(0.190f, 0.228f, adu)) *
                         smoothstep01(0.495f, 0.568f, v) * (1.0f - smoothstep01(0.745f, 0.825f, v)) * non_lip;
  const float malar_cheek = clamp01(malar_m * 1.08f + medial_cheek_m * 0.82f);
  const float cheekbone_m = std::exp(-std::pow((adu - 0.088f) / 0.044f, 2.0f)) *
                            std::exp(-std::pow((v - 0.488f) / 0.042f, 2.0f)) * non_lip;
  const float nose_bridge_m = std::exp(-std::pow(adu / 0.028f, 2.0f)) *
                              smoothstep01(0.435f, 0.475f, v) * (1.0f - smoothstep01(0.585f, 0.630f, v)) * non_lip;
  const float nose_tip_m = std::exp(-std::pow(adu / 0.032f, 2.0f)) *
                           std::exp(-std::pow((v - 0.473f) / 0.036f, 2.0f)) * non_lip;
  const float ear_uv_m = smoothstep01(0.210f, 0.244f, adu) * smoothstep01(0.40f, 0.45f, v) *
                         (1.0f - smoothstep01(0.60f, 0.65f, v)) * non_lip;

  // Organic multi-scale domain warp for natural undulating clinical elastosis creases
  const float w_a = wr_warp * 1.25f + (n_mac - 0.5f) * 0.026f + (n_med - 0.5f) * 0.0075f;
  const float w_b = wr_warp * 0.95f + (n_med - 0.5f) * 0.020f - (n_mac - 0.5f) * 0.022f;
  const float lr_asym = (side_sgn > 0.0f) ? 1.06f : 0.94f;

  // --------------------------------------------------------------------------------------------
  // 1. MULTI-SCALE CUTIS RHOMBOIDALIS (SOLAR-ELASTOSIS DIAMOND FURROWS) + FINE PAPER CREPE
  // --------------------------------------------------------------------------------------------
  // Macro-medium mip-safe diamond lattice readable at portrait distance + fine cross-hatching at macro
  const float rh_mac_a = crease_ridge((u * 0.72f + v * 0.69f + w_a) * 86.0f, 2.45f);
  const float rh_mac_b = crease_ridge((v * 0.80f - u * 0.60f + w_b) * 92.0f, 2.55f);
  const float rh_med_c = crease_ridge((u * 0.54f - v * 0.84f + w_a * 0.72f - w_b * 0.35f) * 124.0f, 2.75f);
  const float rh_cell  = clamp01(rh_mac_a * 0.64f + rh_mac_b * 0.60f + rh_med_c * 0.34f + 0.22f * rh_mac_a * rh_mac_b);

  const float cross_a = crease_ridge((u * 0.86f + v * 0.51f - w_b * 1.15f) * 168.0f, 2.85f);
  const float cross_b = crease_ridge((v * 0.91f - u * 0.41f + w_a * 1.10f) * 182.0f, 2.95f);
  const float cross_hatch = clamp01(cross_a * 0.58f + cross_b * 0.56f);

  const float rhomb_zone = clamp01(malar_cheek * 1.32f + cheekbone_m * 1.05f + temple_m * 1.05f +
                                   chin_m * 0.92f + forehead_m * 0.34f + nose_bridge_m * 0.24f + 0.24f) *
                           face_exp * lr_asym;
  const float rhomb_furrow = clamp01(rh_cell * 0.92f + cross_hatch * 0.38f * (0.50f + 0.50f * rh_cell)) * rhomb_zone;
  const float rhomb_pillow = clamp01(1.0f - rh_cell * 1.18f) * rhomb_zone;

  // --------------------------------------------------------------------------------------------
  // 2. FIVE-TO-SIX DEEP CONTINUOUS HORIZONTAL FOREHEAD FURROWS + CROSS-HATCHED CREPE
  // --------------------------------------------------------------------------------------------
  const float fh_arch = 0.0054f * (n_mac - 0.5f) + 0.0024f * (n_med - 0.5f) + adu * adu * 0.29f;
  const float fh_ph = (v + wr_warp * 0.70f + fh_arch) * 124.0f;
  const float fh_main = crease_ridge(fh_ph, 2.40f);
  const float fh_sec  = crease_ridge(fh_ph * 1.88f + 1.1f + (n_med - 0.5f) * 1.6f, 2.80f);
  const float fh_cross_v = crease_ridge((adu + wr_warp * 0.35f + (n_mac - 0.5f) * 0.012f) * 134.0f, 2.90f);
  const float fh_cross_d = crease_ridge((u * 0.72f - v * 0.69f + w_a * 0.8f) * 158.0f, 2.95f);
  const float fh_mask = forehead_m * non_lip * (0.76f + 0.24f * n_med);
  const float fh_furrow = clamp01(fh_main * 0.96f + fh_sec * 0.34f +
                                  (fh_cross_v * 0.55f + fh_cross_d * 0.45f) * 0.38f * (0.35f + 0.65f * fh_main)) * fh_mask;

  // --------------------------------------------------------------------------------------------
  // 3. DEEP GLABELLAR TWIN "11" CORRUGATOR FROWN GROOVES + NASAL RADIX & OBLIQUE CREASES
  // --------------------------------------------------------------------------------------------
  const float glab_z = std::exp(-std::pow((adu - 0.014f) / 0.023f, 2.0f)) *
                       std::exp(-std::pow((v - 0.642f) / 0.034f, 2.0f)) * non_lip;
  const float gl_fade = smoothstep01(0.608f, 0.626f, v) * (1.0f - smoothstep01(0.676f, 0.698f, v));
  const float gl_11 = (std::exp(-std::pow((adu - 0.0072f) / 0.0029f, 2.0f)) +
                       std::exp(-std::pow((adu - 0.0195f) / 0.0033f, 2.0f)) * 0.90f +
                       0.62f * std::exp(-std::pow((adu - 0.0330f) / 0.0036f, 2.0f))) *
                      glab_z * gl_fade;
  const float rad_cr = std::exp(-std::pow(adu / 0.020f, 2.0f)) *
                       std::exp(-std::pow((v - 0.602f) / 0.0032f, 2.0f)) * non_lip;
  const float glab_cr = crease_ridge((adu + wr_warp * 0.18f) * 185.0f, 2.65f) * glab_z;
  const float corr_d = v - (0.636f + (adu - 0.008f) * 0.44f + (n_med - 0.5f) * 0.005f);
  const float corr_env = std::exp(-std::pow(corr_d / 0.0090f, 2.0f)) *
                         smoothstep01(0.004f, 0.012f, adu) * (1.0f - smoothstep01(0.044f, 0.066f, adu)) *
                         smoothstep01(0.624f, 0.639f, v) * (1.0f - smoothstep01(0.702f, 0.732f, v)) * non_lip;
  const float corr_oblique = crease_ridge((corr_d + wr_warp * 0.30f) * 202.0f, 2.60f) * corr_env;
  const float glab_furrow = clamp01(gl_11 * 0.94f + corr_oblique * 0.78f + rad_cr * 0.76f + glab_cr * 0.34f);

  // --------------------------------------------------------------------------------------------
  // 4. DEEP RADIATING CROW'S FEET, SUNKEN ORBITAL HOLLOWS, UNDER-EYE BAGS/FESTOONS & HEAVY LIDS
  // --------------------------------------------------------------------------------------------
  const float cf_du = adu - 0.082f;
  const float cf_dv = v - 0.558f;
  const float cf_env = std::exp(-(cf_du * cf_du / (0.030f * 0.030f) + cf_dv * cf_dv / (0.032f * 0.032f))) *
                       smoothstep01(0.068f, 0.082f, adu) * non_lip;
  const float cf_ang = std::atan2(cf_dv, std::max(0.004f, cf_du + 0.018f));
  const float cf_fan  = crease_ridge(cf_ang * 7.6f + wr_warp * 18.0f + (n_med - 0.5f) * 0.8f, 2.35f) * cf_env;
  const float cf_fine = crease_ridge(cf_ang * 14.5f + cf_du * 44.0f + wr_warp * 22.0f, 2.75f) * cf_env * 0.56f;
  const float cf_furrow = clamp01(cf_fan * 0.94f + cf_fine * 0.48f);

  // Deep superior + inferior orbital socket shadow hollows (sunken 90y orbits!)
  const float orb_hollow_lo = std::exp(-std::pow((adu - 0.056f) / 0.033f, 2.0f)) *
                              std::exp(-std::pow((v - 0.534f) / 0.026f, 2.0f)) * non_lip;
  const float orb_hollow_hi = std::exp(-std::pow((adu - 0.048f) / 0.028f, 2.0f)) *
                              std::exp(-std::pow((v - 0.614f) / 0.016f, 2.0f)) * non_lip;
  const float orb_hollow = clamp01(orb_hollow_lo + orb_hollow_hi * 0.86f);

  const float ue_u = clamp01((adu - 0.025f) / 0.060f);
  const float ue_arc = 0.551f - 0.0080f * std::sin(ue_u * 3.14159265f) - 0.0030f * ue_u;
  const float ue_env = smoothstep01(0.024f, 0.035f, adu) * (1.0f - smoothstep01(0.078f, 0.098f, adu)) *
                       smoothstep01(0.498f, 0.516f, v) * (1.0f - smoothstep01(0.548f, 0.559f, v)) * non_lip;
  const float ue_bag1 = std::exp(-std::pow((v - (ue_arc - 0.0046f)) / 0.0034f, 2.0f));
  const float ue_bag2 = std::exp(-std::pow((v - (ue_arc - 0.0138f)) / 0.0042f, 2.0f)) * 0.90f;
  const float ue_bag3 = std::exp(-std::pow((v - (ue_arc - 0.0235f)) / 0.0048f, 2.0f)) * 0.72f;
  const float ue_criss = (crease_ridge((adu * 0.72f + (v - 0.528f) * 0.82f + wr_warp * 0.55f) * 176.0f, 2.75f) * 0.58f +
                          crease_ridge((adu * 0.78f - (v - 0.528f) * 0.76f - wr_warp * 0.45f) * 168.0f, 2.75f) * 0.58f) * ue_env;
  const float ue_bag_puff = std::exp(-std::pow((v - (ue_arc - 0.0092f)) / 0.0054f, 2.0f)) * ue_env;
  const float ue_furrow = clamp01((ue_bag1 * 0.86f + ue_bag2 * 0.78f + ue_bag3 * 0.62f) * ue_env + ue_criss * 0.54f);

  // Heavy upper eyelid dermatochalasis stacked overhanging creases synced to BFAC0001 supratarsal arch
  const float ul_u = clamp01((adu - 0.023f) / 0.060f);
  const float lid_v_est = 0.6015f + 0.0058f * std::sin(std::pow(ul_u, 0.88f) * 3.14159265f);
  const float ul_env = smoothstep01(0.024f, 0.036f, adu) * (1.0f - smoothstep01(0.078f, 0.098f, adu)) *
                       smoothstep01(0.566f, 0.578f, v) * (1.0f - smoothstep01(0.620f, 0.634f, v)) * non_lip;
  const float derm_f1 = std::exp(-std::pow((v - (lid_v_est - 0.0058f)) / 0.0031f, 2.0f));
  const float derm_f2 = std::exp(-std::pow((v - (lid_v_est + 0.0044f)) / 0.0036f, 2.0f)) * 0.88f;
  const float derm_lat = std::exp(-std::pow((v - (lid_v_est - 0.0118f)) / 0.0040f, 2.0f)) *
                         smoothstep01(0.050f, 0.074f, adu) * (1.0f - smoothstep01(0.086f, 0.098f, adu)) * 0.84f;
  const float derm_pleat = crease_ridge((v - lid_v_est * 0.72f + u * 0.16f + wr_warp * 0.35f) * 162.0f, 2.85f) * 0.52f;
  const float lid_furrow = clamp01(derm_f1 + derm_f2 + derm_lat + derm_pleat) * ul_env;
  const float lid_hood_puff = std::exp(-std::pow((v - (lid_v_est + 0.0115f)) / 0.0060f, 2.0f)) * ul_env;

  // --------------------------------------------------------------------------------------------
  // 5. DEEP NASOLABIAL & MARIONETTE FOLDS, CHEEK ACCORDION DRAPERY, COBBLESTONE CHIN & NECK CREPE
  // --------------------------------------------------------------------------------------------
  const float nl_u_curve = 0.034f + 0.023f * smoothstep01(0.455f, 0.350f, v) + 0.007f * smoothstep01(0.350f, 0.275f, v);
  const float nl_env = smoothstep01(0.280f, 0.310f, v) * (1.0f - smoothstep01(0.442f, 0.470f, v)) *
                       smoothstep01(0.026f, 0.038f, adu) * (1.0f - smoothstep01(0.094f, 0.122f, adu)) * non_lip;
  const float nl_crease = std::exp(-std::pow((adu - nl_u_curve + (n_med - 0.5f) * 0.0035f) / 0.0044f, 2.0f)) * nl_env;
  const float nl_cheek_lift = std::exp(-std::pow((adu - (nl_u_curve + 0.0095f)) / 0.0088f, 2.0f)) * nl_env;
  const float nl_cheek_drop = std::exp(-std::pow((adu - (nl_u_curve - 0.0095f)) / 0.0075f, 2.0f)) * nl_env;
  // Oblique cheek accordion pleats paralleling the nasolabial fold across sunken mid-cheek
  const float nl_acc_env = smoothstep01(nl_u_curve + 0.010f, nl_u_curve + 0.024f, adu) *
                           (1.0f - smoothstep01(0.115f, 0.155f, adu)) *
                           smoothstep01(0.270f, 0.310f, v) * (1.0f - smoothstep01(0.470f, 0.515f, v)) * non_lip;
  const float nl_acc = crease_ridge(((adu - nl_u_curve) * 0.85f + (0.45f - v) * 0.38f + w_a * 0.55f) * 142.0f, 2.55f) * nl_acc_env;
  const float malar_fold = clamp01(nl_crease + nl_cheek_lift * 0.68f + nl_cheek_drop * 0.52f + nl_acc * 0.56f);

  const float mar_u_curve = 0.055f + 0.007f * smoothstep01(0.352f, 0.232f, v);
  const float mar_line = std::exp(-std::pow((adu - mar_u_curve + (n_med - 0.5f) * 0.0032f) / 0.0048f, 2.0f)) *
                         smoothstep01(0.228f, 0.258f, v) * (1.0f - smoothstep01(0.344f, 0.364f, v)) *
                         smoothstep01(0.028f, 0.042f, adu) * (1.0f - smoothstep01(0.086f, 0.104f, adu)) * non_lip;

  const float buccal_z = std::exp(-std::pow((adu - 0.098f) / 0.038f, 2.0f)) *
                         std::exp(-std::pow((v - 0.388f) / 0.075f, 2.0f)) * non_lip;
  const float temple_hol_z = std::exp(-std::pow((adu - 0.136f) / 0.032f, 2.0f)) *
                             std::exp(-std::pow((v - 0.618f) / 0.064f, 2.0f)) * non_lip;
  const float chin_pad = std::exp(-std::pow(adu / 0.050f, 2.0f)) *
                         std::exp(-std::pow((v - 0.246f) / 0.040f, 2.0f)) * non_lip;
  const auto peb_v = voronoi2((u + (n_mac - 0.5f) * 0.016f) * 112.0f,
                              (v + (n_med - 0.5f) * 0.016f) * 112.0f, seed + 5221u);
  const float peb_ridge = (1.0f - smoothstep01(0.02f, 0.26f, peb_v.edge)) * chin_pad;
  const float peb_dome  = (1.0f - smoothstep01(0.05f, 0.44f, peb_v.f1)) * chin_pad;
  const float chin_cr = (crease_ridge((adu * 0.78f + v * 0.63f + wr_warp * 0.6f) * 164.0f, 2.85f) * 0.52f +
                         crease_ridge((v * 0.86f - adu * 0.51f - wr_warp * 0.5f) * 158.0f, 2.85f) * 0.52f) * chin_pad;
  const float chin_pebble = clamp01(peb_ridge * 0.86f + peb_dome * 0.34f + chin_cr * 0.54f) * chin_m * 1.18f +
                            peb_ridge * 0.26f * chin_pad;

  // Anterior upper-neck platysmal cords + fine criss-crossing parchment neck crepe (strictly above collar!)
  const float neck_head_z = smoothstep01(collar_v + 0.012f, collar_v + 0.045f, v) *
                            (1.0f - smoothstep01(0.215f, 0.258f, v)) *
                            (1.0f - smoothstep01(0.115f, 0.175f, adu)) * non_lip;
  float neck_cord_h = 0.0f;
  float neck_furrow = 0.0f;
  if (neck_head_z > 0.01f) {
    const float nc_c1 = std::exp(-std::pow((adu - 0.024f) / 0.0085f, 2.0f));
    const float nc_c2 = std::exp(-std::pow((adu - 0.058f) / 0.0095f, 2.0f)) * 0.84f;
    const float nc_tr = clamp01(std::exp(-std::pow(adu / 0.011f, 2.0f)) +
                                std::exp(-std::pow((adu - 0.041f) / 0.009f, 2.0f)) * 0.88f +
                                std::exp(-std::pow((adu - 0.076f) / 0.011f, 2.0f)) * 0.65f);
    const float nk_cr_h = crease_ridge((v + wr_warp * 0.45f) * 168.0f + (n_med - 0.5f) * 1.8f, 2.6f);
    const float nk_cr_d = crease_ridge((adu * 0.72f + v * 0.69f + w_a * 0.6f) * 146.0f, 2.8f);
    neck_cord_h = (nc_c1 + nc_c2) * 0.24f * neck_head_z;
    neck_furrow = clamp01(nc_tr * 0.58f + nk_cr_h * 0.56f + nk_cr_d * 0.40f) * neck_head_z;
  }

  // --------------------------------------------------------------------------------------------
  // 6. DENSE RADIAL VERTICAL PERIORAL "BARCODE" RHYTIDS AROUND THINNED VERMILION LIPS
  // --------------------------------------------------------------------------------------------
  const float x_n_l = clamp01(adu / 0.0492f);
  const float env_up_l = std::pow(std::max(0.0f, 1.0f - x_n_l * x_n_l), 1.42f);
  const float env_lo_l = std::pow(std::max(0.0f, 1.0f - x_n_l * x_n_l), 0.80f);
  const float v_stom_l = 0.3500f - 0.0003f * x_n_l * x_n_l - 0.0005f * std::exp(-std::pow(adu / 0.0085f, 2.0f));
  const float bow_l = 0.0022f * std::exp(-std::pow((adu - 0.0098f) / 0.0072f, 2.0f)) -
                      0.0014f * std::exp(-std::pow(adu / 0.0058f, 2.0f));
  const float v_up_l = v_stom_l + 0.0258f * env_up_l + bow_l * (1.0f - 0.80f * x_n_l);
  const float v_lo_l = v_stom_l - 0.0385f * env_lo_l;
  const float d_lip_out = (adu < 0.0492f)
                              ? std::max(0.0f, (v > v_stom_l) ? (v - v_up_l) : (v_lo_l - v))
                              : (adu - 0.0492f);
  const float po_ang = std::atan2((v - 0.348f) * 1.24f, u - 0.5000f);
  const float po_ring = smoothstep01(0.0000f, 0.0042f, d_lip_out) * (1.0f - smoothstep01(0.018f, 0.040f, d_lip_out)) *
                        (1.0f - smoothstep01(0.068f, 0.094f, adu)) *
                        smoothstep01(0.252f, 0.288f, v) * (1.0f - smoothstep01(0.416f, 0.448f, v)) *
                        (1.0f - 0.65f * lip_vermilion);
  const float barcode = crease_ridge(po_ang * 29.0f + wr_warp * 12.0f + (n_med - 0.5f) * 1.35f, 2.20f) * po_ring;
  const float barcode_fine = crease_ridge(po_ang * 58.0f - wr_warp * 14.0f + (n_fin - 0.5f) * 1.70f, 2.65f) * po_ring * 0.52f;
  const float po_barcode = clamp01(barcode * 0.94f + barcode_fine);

  // High-relief 90y facial height, cavity AO & crease shading accumulation
  const float furrow_sum = clamp01(
      rhomb_furrow * 0.68f + fh_furrow * 0.78f + glab_furrow * 0.84f + cf_furrow * 0.82f +
      ue_furrow * 0.68f + lid_furrow * 0.60f + po_barcode * 0.84f + chin_pebble * 0.48f +
      malar_fold * 0.78f + mar_line * 0.78f + neck_furrow * 0.62f);
  const float f_scale = furrow_sum * ger_90;
  const float f_gain = 0.68f + 0.34f * ger_hi;
  h -= f_scale * (0.86f * f_gain);
  h += (rhomb_pillow * 0.135f + ue_bag_puff * 0.095f + lid_hood_puff * 0.088f + neck_cord_h) * ger_90;
  // Cap cavity occlusion drop cleanly at 0.72 so deep creases stay rich dark-ochre (never pitch-black 0.000!)
  const float occ_drop = std::min(0.72f, f_scale * 0.56f + orb_hollow * 0.22f * ger_90 +
                                  ue_furrow * 0.14f * ger_90 + buccal_z * 0.12f * ger_90 +
                                  temple_hol_z * 0.12f * ger_90);
  occ *= (1.0f - occ_drop);
  occ *= (1.0f + (ue_bag_puff * 0.042f + lid_hood_puff * 0.036f) * ger_90);

  // Strong dark-ochre crease AO (stays readable even when silver hair drives blonde_01 -> 1.0!)
  px_foll_ao += (rhomb_furrow * 0.265f + fh_furrow * 0.220f + glab_furrow * 0.245f + cf_furrow * 0.225f +
                 ue_furrow * 0.205f + lid_furrow * 0.190f + po_barcode * 0.235f + chin_pebble * 0.145f +
                 malar_fold * 0.225f + mar_line * 0.245f + neck_furrow * 0.195f +
                 orb_hollow * 0.215f + buccal_z * 0.085f + temple_hol_z * 0.090f) * ger_90;

  // --------------------------------------------------------------------------------------------
  // 7. REAL 90Y DESATURATED PARCHMENT IVORY-OCHRE COMPLEXION (KILL 55Y ROSY PINK BLUSH!),
  //    MOTTLED SOLAR ELASTOSIS, TRANSLUCENT TEMPLE/ORBITAL VEINS, SENILE LENTIGINES & KERATOSES
  // --------------------------------------------------------------------------------------------
  const float tan_zone = clamp01(face_exp * (0.64f + 0.36f * n_mac) +
                                 forehead_m * 0.20f + malar_cheek * 0.20f + nose_bridge_m * 0.18f +
                                 nose_tip_m * 0.12f + temple_m * 0.18f);
  // Kill overly rosy/pink youthful malar, nasal, chin, and auricular hemoglobin flush!
  const float pink_kill = clamp01(face_exp * 0.92f + malar_cheek * 0.35f + nose_tip_m * 0.30f +
                                  chin_m * 0.28f + ear_uv_m * 0.65f + neck_head_z * 0.72f);
  hb -= (pink_kill * 0.215f + f_scale * 0.085f + (malar_cheek * 0.065f + ear_uv_m * 0.085f)) *
        ger_90 * (0.35f + 0.65f * mel_shield);

  // Desaturated weathered parchment ivory-ochre base + ochre elastosis staining inside deep furrows
  mel += (tan_zone * 0.064f + f_scale * 0.105f) * ger_90 * (0.45f + 0.55f * mel_shield);
  pheo_bal += (tan_zone * 0.128f + f_scale * 0.098f) * ger_90 * pheo_boost;
  // Pale parchment pallor on anterior neck matching torso ivory-parchment collar transition
  mel -= neck_head_z * 0.032f * mel_shield * ger_90;

  // Mottled yellowish-ochre solar elastosis plaques (matching real ~90y cheek/temple elastosis!)
  const float elast_n1 = fbm3(u * 13.0f + 1.7f, v * 13.0f - 2.3f, 8.5f, seed + 4321u, 3);
  const float elast_n2 = fbm3(u * 28.0f - 4.1f, v * 28.0f + 3.2f, 11.2f, seed + 4357u, 2);
  const float elast_m = clamp01(smoothstep01(0.45f, 0.71f, elast_n1 * 0.70f + elast_n2 * 0.30f) * 0.78f +
                                0.24f * smoothstep01(0.44f, 0.67f, elast_n2)) *
                        clamp01(malar_cheek * 1.15f + cheekbone_m * 0.92f + temple_m * 0.95f +
                                forehead_m * 0.78f + nose_bridge_m * 0.62f + chin_m * 0.48f + 0.14f) * face_exp;
  const float asym_plaque = std::exp(-std::pow((u - 0.582f) / 0.040f, 2.0f)) *
                            std::exp(-std::pow((v - 0.460f) / 0.036f, 2.0f)) * non_lip * (0.65f + 0.35f * n_med);
  const float ochre_tot = clamp01(elast_m * 0.84f + asym_plaque * 0.92f);
  mel += ochre_tot * 0.052f * ger_90 * (0.45f + 0.55f * mel_shield);
  pheo_bal += ochre_tot * 0.168f * ger_90 * pheo_boost;

  // Translucent bluish-green subcutaneous veins visible through thinned dermis on temples & under-eyes
  if ((temple_m > 0.02f || orb_hollow > 0.04f) && mel_shield > 0.08f) {
    const float fv1 = fbm3(u * 28.0f + 2.1f, v * 22.0f - 1.4f, 4.7f, seed + 4679u, 3);
    const float fv2 = fbm3(u * 54.0f - 3.3f, v * 46.0f + 2.9f, 9.1f, seed + 4721u, 2);
    const float v_tr = 1.0f - smoothstep01(0.014f, 0.062f, std::fabs(fv1 - 0.50f));
    const float v_br = (1.0f - smoothstep01(0.010f, 0.046f, std::fabs(fv2 - 0.50f))) * 0.68f;
    const float face_vein = clamp01(std::max(v_tr, v_br)) *
                            clamp01(temple_m * 1.10f + orb_hollow * 0.72f + periorb_m * 0.35f) * mel_shield * ger_90;
    if (face_vein > 0.004f) {
      pheo_bal = std::min(pheo_bal, 0.44f) - face_vein * 0.44f;
      hb -= face_vein * 0.085f;
      mel += face_vein * 0.024f;
      h += face_vein * 0.035f;
    }
  }

  // Multi-scale senile lentigines (age spots) + sparse raised seborrheic keratoses
  const float lent_zone = clamp01(forehead_m * 1.05f + temple_m * 1.15f + cheekbone_m * 1.22f +
                                  nose_bridge_m * 1.00f + malar_cheek * 0.92f + chin_m * 0.48f + 0.16f) * face_exp;
  const float warp_u = u + (n_med - 0.5f) * 0.018f + (n_mac - 0.5f) * 0.013f;
  const float warp_v = v + (n_fin - 0.5f) * 0.012f - (n_med - 0.5f) * 0.015f;
  const auto vl_lg = voronoi2(warp_u * 19.5f, warp_v * 19.5f, seed + 4391u);
  const float lent_lg = (vl_lg.cell_id > 0.76f)
                            ? (1.0f - smoothstep01(0.05f, 0.24f + 0.07f * n_med, vl_lg.f1)) * (0.52f + 0.48f * n_fin)
                            : 0.0f;
  const auto vl_md = voronoi2(warp_u * 40.0f + 2.7f, warp_v * 40.0f - 1.9f, seed + 4463u);
  const float lent_md = (vl_md.cell_id > 0.78f)
                            ? (1.0f - smoothstep01(0.04f, 0.22f + 0.06f * n_fin, vl_md.f1)) * (0.55f + 0.45f * n_med)
                            : 0.0f;
  const auto vl_sm = voronoi2(warp_u * 68.0f + 4.9f, warp_v * 68.0f - 3.6f, seed + 4493u);
  const float lent_sm = (vl_sm.cell_id > 0.82f)
                            ? (1.0f - smoothstep01(0.04f, 0.19f, vl_sm.f1)) * (0.55f + 0.45f * n_mac)
                            : 0.0f;
  const auto vl_kt = voronoi2(warp_u * 74.0f - 3.1f, warp_v * 74.0f + 2.4f, seed + 4519u);
  const float kerat_sp = (vl_kt.cell_id > 0.90f)
                             ? (1.0f - smoothstep01(0.03f, 0.19f, vl_kt.f1)) * (0.65f + 0.35f * n_mac)
                             : 0.0f;
  const float lg_tot = lent_lg * 1.00f + lent_md * 0.82f + lent_sm * 0.56f + kerat_sp * 0.92f;
  const float lg_mel = clamp01(lg_tot * lent_zone);
  mel += (lg_mel * 0.118f + kerat_sp * lent_zone * 0.082f) * ger_90 * (0.45f + 0.55f * mel_shield);
  pheo_bal += (lg_mel * 0.074f + kerat_sp * lent_zone * 0.045f) * ger_90 * pheo_boost;
  h += kerat_sp * lent_zone * 0.105f * ger_90;
  occ *= (1.0f - kerat_sp * lent_zone * 0.095f * ger_90);
  px_foll_ao += kerat_sp * lent_zone * 0.068f * ger_90;

  // Focal small dark-brown pigmented keratoma / nevus on nasal bridge (off-midline ~2.5 mm)
  const float ker_d = std::hypot((u - 0.5065f) * 1.15f, v - 0.5480f);
  const float ker_m = (1.0f - smoothstep01(0.0022f, 0.0064f, ker_d)) * non_lip;
  if (ker_m > 0.01f) {
    mel += ker_m * 0.185f * ger_90 * (0.45f + 0.55f * mel_shield);
    pheo_bal += ker_m * 0.082f * ger_90;
    h += ker_m * 0.16f * ger_90;
    occ *= (1.0f - ker_m * 0.16f * ger_90);
    px_foll_ao += ker_m * 0.11f * ger_90;
  }

  // Subtle localized thread-like broken micro-capillary telangiectasia (alar crease & upper malar only!)
  const float cap_web = crease_ridge((u * 1.35f + v * 0.88f + (n_med - 0.5f) * 0.045f) * 172.0f, 12.0f) *
                        smoothstep01(0.60f, 0.90f, n_mac) *
                        clamp01(malar_m * 0.75f + medial_cheek_m * 0.85f + nose_tip_m * 0.65f) * non_lip;
  hb += cap_web * 0.095f * ger_90 * (0.30f + 0.70f * mel_shield);

  // --------------------------------------------------------------------------------------------
  // 8. THINNED, DESATURATED, DRY, DEEPLY VERTICALLY FISSURED VERMILION LIPS + MATTE ROUGHNESS
  // --------------------------------------------------------------------------------------------
  if (lip_vermilion > 0.01f) {
    const float dry_lip_cr = crease_ridge(u * 235.0f + (n_med - 0.5f) * 2.0f, 2.20f) * lip_vermilion;
    const float dry_lip_cr2 = crease_ridge(u * 420.0f - (n_fin - 0.5f) * 1.8f, 2.65f) * lip_vermilion * 0.48f;
    const float lip_fiss = clamp01(dry_lip_cr + dry_lip_cr2);
    h -= lip_fiss * 0.42f * ger_90;
    occ *= (1.0f - lip_fiss * 0.34f * ger_90);
    px_foll_ao += lip_fiss * 0.18f * ger_90;
    // Kill rosy-pink lipstick look -> pale desaturated weathered beige-mauve blending into perioral skin!
    hb -= lip_vermilion * 0.245f * ger_90;
    mel += lip_vermilion * (0.036f + 0.036f * lip_fiss) * ger_90;
    pheo_bal += lip_vermilion * 0.056f * ger_90;
  }

  // Dry pale matte senile xerosis across entire face (strongly reduces specular/oil sheen)
  ger_sebum_mul *= (1.0f - 0.78f * ger_90);
}

/// Applies 60-95y full-body parchment skin, criss-crossing crepey micro-wrinkles, platysmal cords,
/// involuted desaturated areola/nipple coloration, abdominal/breast/arm/thigh/knee/hand/foot crepe,
/// translucent bluish-green subcutaneous veins, and senile lentigines.
/// Strictly zero-op (`0.000000`) for `age_years <= 35.0f` (and `<= 58.0f`).
inline void apply_body_tile_90y(
    int tile, float v_n, float cth, float sth, float px, float py, float pz, uint32_t tseed,
    float age_years, bool is_male, float mel_shield, float pheo_boost, float vasc_vis,
    float m_mac, float m_med, float m_fin,
    float& h, float& occ, float& mel, float& hb, float& pheo, float& sebum) noexcept {
  body_crepe::apply_body_parchment_crepe_90y(
      tile, v_n, cth, sth, px, py, pz, tseed, age_years, is_male,
      mel_shield, pheo_boost, vasc_vis, m_mac, m_med, m_fin,
      h, occ, mel, hb, pheo, sebum);
}

}  // namespace bs::render::geriatric_90y
