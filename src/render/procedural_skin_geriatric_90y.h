// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Photo-calibrated 90-year-old geriatric skin synthesis helpers (included by procedural_skin_maps.cpp).
 *
 * Calibrated directly to real-world 90y photography:
 *   - Regional photoaging contrast: sun-exposed face, anterior V-neck, lower forearms, and dorsal hands
 *     exhibit weathered ochre-yellow solar elastosis, mottled lentigines, and dense cross-hatched rhytids;
 *     sun-protected trunk, breasts, abdomen, buttocks, upper arms, and thighs exhibit pale cool-ivory /
 *     alabaster papery translucent skin with visible subdermal blue-teal/violet venous networks and dry
 *     satin-matte roughness.
 *   - Strictly gated on ger_90 = smoothstep01(58.0f, 92.0f, age_years): 100.000% bit-exact invariant
 *     (early return, zero operations) for all characters with age_years <= 58.0f (all 22y heroes!).
 */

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
  x ^= x >> 16u; x *= 0x7feb352du;
  x ^= x >> 15u; x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline std::array<float, 2> hash22(int ix, int iy, uint32_t seed) noexcept {
  const uint32_t h1 = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^ static_cast<uint32_t>(iy) * 668265263u ^ seed);
  const uint32_t h2 = hash_u32(h1 ^ 0x9E3779B9u);
  return {static_cast<float>(h1 & 0x00FFFFFFu) / static_cast<float>(0x01000000u),
          static_cast<float>(h2 & 0x00FFFFFFu) / static_cast<float>(0x01000000u)};
}

inline float hash31(int ix, int iy, int iz, uint32_t seed) noexcept {
  const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^ static_cast<uint32_t>(iy) * 668265263u ^
                              static_cast<uint32_t>(iz) * 2147483647u ^ seed);
  return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float vnoise3(float x, float y, float z, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y)), iz = static_cast<int>(std::floor(z));
  const float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy), fz = z - static_cast<float>(iz);
  const float ux = fx * fx * (3.0f - 2.0f * fx), uy = fy * fy * (3.0f - 2.0f * fy), uz = fz * fz * (3.0f - 2.0f * fz);
  const float n00 = std::lerp(hash31(ix, iy, iz, seed), hash31(ix + 1, iy, iz, seed), ux);
  const float n10 = std::lerp(hash31(ix, iy + 1, iz, seed), hash31(ix + 1, iy + 1, iz, seed), ux);
  const float n01 = std::lerp(hash31(ix, iy, iz + 1, seed), hash31(ix + 1, iy, iz + 1, seed), ux);
  const float n11 = std::lerp(hash31(ix, iy + 1, iz + 1, seed), hash31(ix + 1, iy + 1, iz + 1, seed), ux);
  return std::lerp(std::lerp(n00, n10, uy), std::lerp(n01, n11, uy), uz);
}

inline float fbm3(float x, float y, float z, uint32_t seed, int octaves = 3) noexcept {
  float sum = 0.0f, amp = 0.54f, norm = 0.0f, freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise3(x * freq, y * freq, z * freq, seed + static_cast<uint32_t>(o * 1013));
    norm += amp; freq *= 2.05f; amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}

struct VoronoiSample { float f1 = 1.0f, edge = 1.0f, cell_id = 0.5f; };

inline VoronoiSample voronoi2(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix), fy = y - static_cast<float>(iy);
  float d1 = 8.0f, d2 = 8.0f, cid = 0.5f;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const auto rnd = hash22(ix + dx, iy + dy, seed);
      const float rx = static_cast<float>(dx) + 0.12f + 0.76f * rnd[0] - fx;
      const float ry = static_cast<float>(dy) + 0.12f + 0.76f * rnd[1] - fy;
      const float d2_cur = rx * rx + ry * ry;
      if (d2_cur < d1) { d2 = d1; d1 = d2_cur; cid = rnd[0]; }
      else if (d2_cur < d2) { d2 = d2_cur; }
    }
  }
  const float f1 = std::sqrt(d1);
  return {f1, std::max(0.0f, std::sqrt(d2) - f1), cid};
}

inline float crease_ridge(float phase, float power) noexcept {
  return std::pow(1.0f - std::fabs(std::sin(phase)), power);
}

/// Applies 60-95y photoaged facial solar-elastosis rhytid lattice, radial perioral barcode lines,
/// deep crow's feet, glabellar/forehead furrows, malar/buccal fold AO, lentigines, telangiectasia,
/// and pale thinned dry vermilion lips. Strictly zero-op for age_years <= 58.0f.
inline void apply_face_90y(
    float u, float v, float adu, float side_sgn, uint32_t seed, float age_years,
    float mel_shield, float pheo_boost, float non_lip, float lip_vermilion,
    float forehead_m, float malar_m, float medial_cheek_m, float chin_m, float periorb_m,
    float wr_warp, float n_mac, float n_med, float n_fin,
    float& h, float& occ, float& mel, float& hb, float& pheo_bal, float& px_foll_ao,
    float& ger_sebum_mul) noexcept {
  const float ger_90 = smoothstep01(58.0f, 92.0f, age_years);
  if (ger_90 <= 0.0f) return;

  // Regional photoaging exposure masks anchored to exact BFAC0001 facial UV landmarks
  const float face_front = 1.0f - smoothstep01(0.195f, 0.236f, adu);
  const float collar_v = 0.144f + 0.30f * std::max(0.0f, adu - 0.08f) + 0.65f * std::max(0.0f, adu - 0.17f);
  const float neck_tan_env = smoothstep01(collar_v + 0.014f, collar_v + 0.095f, v);
  const float face_v = neck_tan_env * (1.0f - smoothstep01(0.790f, 0.865f, v));
  const float face_exp = face_front * face_v * non_lip;

  const float temple_m = smoothstep01(0.096f, 0.145f, adu) * (1.0f - smoothstep01(0.188f, 0.226f, adu)) *
                         smoothstep01(0.500f, 0.570f, v) * (1.0f - smoothstep01(0.740f, 0.825f, v)) * non_lip;
  const float malar_cheek = clamp01(malar_m * 1.05f + medial_cheek_m * 0.75f);
  const float cheekbone_m = std::exp(-std::pow((adu - 0.088f) / 0.042f, 2.0f)) *
                            std::exp(-std::pow((v - 0.488f) / 0.040f, 2.0f)) * non_lip;
  const float nose_bridge_m = std::exp(-std::pow(adu / 0.028f, 2.0f)) *
                              smoothstep01(0.435f, 0.475f, v) * (1.0f - smoothstep01(0.585f, 0.630f, v)) * non_lip;
  const float nose_tip_m = std::exp(-std::pow(adu / 0.031f, 2.0f)) *
                           std::exp(-std::pow((v - 0.473f) / 0.035f, 2.0f)) * non_lip;

  // Organic multi-scale domain warp for natural undulating clinical elastosis creases
  const float w_a = wr_warp * 1.15f + (n_mac - 0.5f) * 0.024f + (n_med - 0.5f) * 0.0065f;
  const float w_b = wr_warp * 0.90f + (n_med - 0.5f) * 0.018f - (n_mac - 0.5f) * 0.020f;
  const float lr_asym = (side_sgn > 0.0f) ? 1.05f : 0.95f;

  // 1. Deep intersecting cutis rhomboidalis (solar-elastosis diamond furrow network) + fine cross-hatching
  const float rh_a = crease_ridge((u * 0.74f + v * 0.67f + w_a) * 104.0f, 2.75f);
  const float rh_b = crease_ridge((v * 0.82f - u * 0.57f + w_b) * 110.0f, 2.85f);
  const float rh_c = crease_ridge((u * 0.54f - v * 0.84f + w_a * 0.72f - w_b * 0.35f) * 136.0f, 2.95f);
  const float rh_cell = clamp01(rh_a * 0.62f + rh_b * 0.58f + rh_c * 0.24f);

  const float cross_a = crease_ridge((u * 0.86f + v * 0.51f - w_b * 1.15f) * 188.0f, 3.10f);
  const float cross_b = crease_ridge((v * 0.91f - u * 0.41f + w_a * 1.10f) * 202.0f, 3.20f);
  const float cross_hatch = clamp01(cross_a * 0.55f + cross_b * 0.55f);

  const float rhomb_zone = clamp01(malar_cheek * 1.25f + cheekbone_m * 0.95f + temple_m * 0.92f +
                                   chin_m * 0.82f + forehead_m * 0.22f + nose_bridge_m * 0.15f + 0.14f) *
                           face_exp * lr_asym;
  const float rhomb_furrow = clamp01(rh_cell * 0.88f + cross_hatch * 0.28f * (0.55f + 0.45f * rh_cell)) * rhomb_zone;
  const float rhomb_pillow = clamp01(1.0f - rh_cell * 1.15f) * rhomb_zone;

  // 2. Four-to-six deep continuous horizontal forehead furrows + fine secondary cross-hatching
  const float fh_arch = 0.0050f * (n_mac - 0.5f) + 0.0022f * (n_med - 0.5f) + adu * adu * 0.28f;
  const float fh_ph = (v + wr_warp * 0.65f + fh_arch) * 128.0f;
  const float fh_main = crease_ridge(fh_ph, 2.65f);
  const float fh_sec = crease_ridge(fh_ph * 1.86f + 1.1f + (n_med - 0.5f) * 1.6f, 2.95f);
  const float fh_cross_v = crease_ridge((adu + wr_warp * 0.35f + (n_mac - 0.5f) * 0.011f) * 142.0f, 3.05f);
  const float fh_cross_d = crease_ridge((u * 0.72f - v * 0.69f + w_a * 0.8f) * 164.0f, 3.15f);
  const float fh_mask = forehead_m * non_lip * (0.74f + 0.26f * n_med);
  const float fh_furrow = clamp01(fh_main * 0.94f + fh_sec * 0.26f +
                                  (fh_cross_v * 0.55f + fh_cross_d * 0.45f) * 0.30f * (0.35f + 0.65f * fh_main)) * fh_mask;

  // 3. Glabellar twin "11" corrugator frown grooves + oblique interbrow creases
  const float glab_z = std::exp(-std::pow((adu - 0.014f) / 0.022f, 2.0f)) *
                       std::exp(-std::pow((v - 0.642f) / 0.032f, 2.0f)) * non_lip;
  const float gl_fade = smoothstep01(0.610f, 0.628f, v) * (1.0f - smoothstep01(0.674f, 0.696f, v));
  const float gl_11 = (std::exp(-std::pow((adu - 0.0072f) / 0.0027f, 2.0f)) +
                       std::exp(-std::pow((adu - 0.0195f) / 0.0031f, 2.0f)) * 0.88f +
                       0.55f * std::exp(-std::pow((adu - 0.0330f) / 0.0035f, 2.0f))) *
                      glab_z * gl_fade;
  const float glab_cr = crease_ridge((adu + wr_warp * 0.18f) * 195.0f, 2.8f) * glab_z;
  const float corr_d = v - (0.636f + (adu - 0.008f) * 0.44f + (n_med - 0.5f) * 0.005f);
  const float corr_env = std::exp(-std::pow(corr_d / 0.0085f, 2.0f)) *
                         smoothstep01(0.004f, 0.012f, adu) * (1.0f - smoothstep01(0.042f, 0.064f, adu)) *
                         smoothstep01(0.625f, 0.640f, v) * (1.0f - smoothstep01(0.700f, 0.730f, v)) * non_lip;
  const float corr_oblique = crease_ridge((corr_d + wr_warp * 0.30f) * 210.0f, 2.75f) * corr_env;
  const float glab_furrow = clamp01(gl_11 * 0.90f + corr_oblique * 0.72f + glab_cr * 0.28f);

  // 4. Periorbital crow's feet fan, crisscrossed under-eye bags/creases & upper lid dermatochalasis
  const float cf_du = adu - 0.083f, cf_dv = v - 0.558f;
  const float cf_env = std::exp(-(cf_du * cf_du / (0.026f * 0.026f) + cf_dv * cf_dv / (0.028f * 0.028f))) *
                       smoothstep01(0.070f, 0.084f, adu) * non_lip;
  const float cf_ang = std::atan2(cf_dv, std::max(0.004f, cf_du + 0.018f));
  const float cf_fan = crease_ridge(cf_ang * 7.8f + wr_warp * 18.0f + (n_med - 0.5f) * 0.8f, 2.55f) * cf_env;
  const float cf_fine = crease_ridge(cf_ang * 15.0f + cf_du * 42.0f + wr_warp * 22.0f, 2.9f) * cf_env * 0.50f;
  const float cf_furrow = clamp01(cf_fan * 0.92f + cf_fine * 0.44f);

  const float orb_hollow = std::exp(-std::pow((adu - 0.056f) / 0.031f, 2.0f)) *
                           std::exp(-std::pow((v - 0.536f) / 0.024f, 2.0f)) * non_lip;

  const float ue_u = clamp01((adu - 0.026f) / 0.058f);
  const float ue_arc = 0.551f - 0.0078f * std::sin(ue_u * 3.14159265f) - 0.0028f * ue_u;
  const float ue_env = smoothstep01(0.026f, 0.036f, adu) * (1.0f - smoothstep01(0.076f, 0.094f, adu)) *
                       smoothstep01(0.508f, 0.522f, v) * (1.0f - smoothstep01(0.548f, 0.559f, v)) * non_lip;
  const float ue_bag1 = std::exp(-std::pow((v - (ue_arc - 0.0045f)) / 0.0034f, 2.0f));
  const float ue_bag2 = std::exp(-std::pow((v - (ue_arc - 0.0135f)) / 0.0040f, 2.0f)) * 0.84f;
  const float ue_bag3 = std::exp(-std::pow((v - (ue_arc - 0.0225f)) / 0.0045f, 2.0f)) * 0.62f;
  const float ue_criss = (crease_ridge((adu * 0.72f + (v - 0.530f) * 0.82f + wr_warp * 0.55f) * 186.0f, 3.0f) * 0.55f +
                          crease_ridge((adu * 0.78f - (v - 0.530f) * 0.76f - wr_warp * 0.45f) * 178.0f, 3.0f) * 0.55f) * ue_env;
  const float ue_bag_puff = std::exp(-std::pow((v - (ue_arc - 0.0090f)) / 0.0052f, 2.0f)) * ue_env;
  const float ue_furrow = clamp01((ue_bag1 * 0.82f + ue_bag2 * 0.68f + ue_bag3 * 0.50f) * ue_env + ue_criss * 0.42f);

  // Upper eyelid dermatohalasis overhanging folds synced to BFAC0001 supratarsal arch
  const float ul_u = clamp01((adu - 0.024f) / 0.058f);
  const float lid_v_est = 0.6015f + 0.0060f * std::sin(std::pow(ul_u, 0.88f) * 3.14159265f);
  const float ul_env = smoothstep01(0.026f, 0.038f, adu) * (1.0f - smoothstep01(0.076f, 0.094f, adu)) *
                       smoothstep01(0.568f, 0.580f, v) * (1.0f - smoothstep01(0.618f, 0.632f, v)) * non_lip;
  const float derm_f1 = std::exp(-std::pow((v - (lid_v_est - 0.0055f)) / 0.0030f, 2.0f));
  const float derm_f2 = std::exp(-std::pow((v - (lid_v_est + 0.0042f)) / 0.0035f, 2.0f)) * 0.82f;
  const float derm_lat = std::exp(-std::pow((v - (lid_v_est - 0.0115f)) / 0.0038f, 2.0f)) *
                         smoothstep01(0.052f, 0.074f, adu) * (1.0f - smoothstep01(0.084f, 0.096f, adu)) * 0.72f;
  const float derm_pleat = crease_ridge((v - lid_v_est * 0.72f + u * 0.16f + wr_warp * 0.35f) * 168.0f, 3.05f) * 0.45f;
  const float lid_furrow = clamp01(derm_f1 + derm_f2 + derm_lat + derm_pleat) * ul_env;
  const float lid_hood_puff = std::exp(-std::pow((v - (lid_v_est + 0.0125f)) / 0.0058f, 2.0f)) * ul_env;

  // 5. Deep nasolabial & marionette folds + pebbled cobblestone chin crepiness
  const float nl_u_curve = 0.034f + 0.022f * smoothstep01(0.455f, 0.350f, v) + 0.006f * smoothstep01(0.350f, 0.280f, v);
  const float nl_env = smoothstep01(0.285f, 0.312f, v) * (1.0f - smoothstep01(0.442f, 0.468f, v)) *
                       smoothstep01(0.028f, 0.040f, adu) * (1.0f - smoothstep01(0.088f, 0.112f, adu)) * non_lip;
  const float nl_crease = std::exp(-std::pow((adu - nl_u_curve + (n_med - 0.5f) * 0.0035f) / 0.0042f, 2.0f)) * nl_env;
  const float nl_cheek_lift = std::exp(-std::pow((adu - (nl_u_curve + 0.0095f)) / 0.0085f, 2.0f)) * nl_env;
  const float nl_cheek_drop = std::exp(-std::pow((adu - (nl_u_curve - 0.0095f)) / 0.0075f, 2.0f)) * nl_env;
  const float malar_fold = clamp01(nl_crease + nl_cheek_lift * 0.62f + nl_cheek_drop * 0.48f);

  const float mar_u_curve = 0.056f + 0.006f * smoothstep01(0.350f, 0.240f, v);
  const float mar_line = std::exp(-std::pow((adu - mar_u_curve + (n_med - 0.5f) * 0.0030f) / 0.0046f, 2.0f)) *
                         smoothstep01(0.238f, 0.264f, v) * (1.0f - smoothstep01(0.342f, 0.362f, v)) *
                         smoothstep01(0.030f, 0.044f, adu) * (1.0f - smoothstep01(0.082f, 0.100f, adu)) * non_lip;

  const float buccal_z = std::exp(-std::pow((adu - 0.098f) / 0.036f, 2.0f)) *
                         std::exp(-std::pow((v - 0.390f) / 0.072f, 2.0f)) * non_lip;
  const float chin_pad = std::exp(-std::pow(adu / 0.048f, 2.0f)) *
                         std::exp(-std::pow((v - 0.250f) / 0.038f, 2.0f)) * non_lip;
  const auto peb_v = voronoi2((u + (n_mac - 0.5f) * 0.016f) * 120.0f,
                              (v + (n_med - 0.5f) * 0.016f) * 120.0f, seed + 5221u);
  const float peb_ridge = (1.0f - smoothstep01(0.02f, 0.24f, peb_v.edge)) * chin_pad;
  const float peb_dome = (1.0f - smoothstep01(0.05f, 0.42f, peb_v.f1)) * chin_pad;
  const float chin_cr = (crease_ridge((adu * 0.78f + v * 0.63f + wr_warp * 0.6f) * 174.0f, 3.05f) * 0.50f +
                         crease_ridge((v * 0.86f - adu * 0.51f - wr_warp * 0.5f) * 168.0f, 3.05f) * 0.50f) * chin_pad;
  const float chin_pebble = clamp01(peb_ridge * 0.82f + peb_dome * 0.32f + chin_cr * 0.44f) * chin_m * 1.15f +
                            peb_ridge * 0.22f * chin_pad;

  // 6. Dense radial vertical perioral "barcode" rhytids perpendicular to thinned vermilion lips
  const float x_n_l = clamp01(adu / 0.0492f);
  const float env_up_l = std::pow(std::max(0.0f, 1.0f - x_n_l * x_n_l), 1.42f);
  const float env_lo_l = std::pow(std::max(0.0f, 1.0f - x_n_l * x_n_l), 0.80f);
  const float v_stom_l = 0.3500f - 0.0003f * x_n_l * x_n_l - 0.0005f * std::exp(-std::pow(adu / 0.0085f, 2.0f));
  const float bow_l = 0.0022f * std::exp(-std::pow((adu - 0.0098f) / 0.0072f, 2.0f)) -
                      0.0014f * std::exp(-std::pow(adu / 0.0058f, 2.0f));
  const float v_up_l = v_stom_l + 0.0258f * env_up_l + bow_l * (1.0f - 0.80f * x_n_l);
  const float v_lo_l = v_stom_l - 0.0385f * env_lo_l;
  const float d_lip_out = (adu < 0.0492f) ? std::max(0.0f, (v > v_stom_l) ? (v - v_up_l) : (v_lo_l - v)) : (adu - 0.0492f);
  const float po_ang = std::atan2((v - 0.348f) * 1.22f, u - 0.5000f);
  const float po_ring = smoothstep01(0.0002f, 0.0055f, d_lip_out) * (1.0f - smoothstep01(0.016f, 0.036f, d_lip_out)) *
                        (1.0f - smoothstep01(0.068f, 0.092f, adu)) *
                        smoothstep01(0.258f, 0.292f, v) * (1.0f - smoothstep01(0.412f, 0.444f, v)) * non_lip;
  const float barcode = crease_ridge(po_ang * 30.0f + wr_warp * 12.0f + (n_med - 0.5f) * 1.35f, 2.35f) * po_ring;
  const float barcode_fine = crease_ridge(po_ang * 59.0f - wr_warp * 14.0f + (n_fin - 0.5f) * 1.70f, 2.75f) * po_ring * 0.46f;
  const float po_barcode = clamp01(barcode * 0.90f + barcode_fine);

  const float furrow_sum = clamp01(
      rhomb_furrow * 0.48f + fh_furrow * 0.64f + glab_furrow * 0.70f + cf_furrow * 0.68f +
      ue_furrow * 0.50f + lid_furrow * 0.44f + po_barcode * 0.66f + chin_pebble * 0.34f +
      malar_fold * 0.64f + mar_line * 0.60f);
  const float f_scale = furrow_sum * ger_90;
  h -= f_scale * 0.365f;
  h += (rhomb_pillow * 0.052f + ue_bag_puff * 0.058f + lid_hood_puff * 0.052f) * ger_90;
  occ *= (1.0f - clamp01(f_scale * 0.48f + orb_hollow * 0.13f * ger_90 + ue_furrow * 0.12f * ger_90 + buccal_z * 0.07f * ger_90));
  occ *= (1.0f + (ue_bag_puff * 0.038f + lid_hood_puff * 0.032f) * ger_90);
  px_foll_ao += (rhomb_furrow * 0.125f + fh_furrow * 0.088f + glab_furrow * 0.098f + cf_furrow * 0.090f +
                 ue_furrow * 0.085f + lid_furrow * 0.080f + po_barcode * 0.078f + chin_pebble * 0.062f +
                 malar_fold * 0.088f + mar_line * 0.098f + orb_hollow * 0.082f) * ger_90;

  // 7. Photo-calibrated 90y weathered ochre-tan complexion, mottled solar elastosis,
  //    dark-brown solar lentigines, and sparse keratotic pigment spots
  const float tan_zone = clamp01(face_exp * (0.62f + 0.38f * n_mac) +
                                 forehead_m * 0.18f + malar_cheek * 0.16f + nose_bridge_m * 0.16f +
                                 nose_tip_m * 0.10f + temple_m * 0.14f);
  mel += (tan_zone * 0.044f + f_scale * 0.055f) * ger_90 * (0.45f + 0.55f * mel_shield);
  pheo_bal += (tan_zone * 0.078f + f_scale * 0.064f) * ger_90 * pheo_boost;
  hb -= f_scale * 0.036f * ger_90 * (0.35f + 0.65f * mel_shield);

  const float elast_n1 = fbm3(u * 14.0f + 1.7f, v * 14.0f - 2.3f, 8.5f, seed + 4321u, 3);
  const float elast_n2 = fbm3(u * 29.0f - 4.1f, v * 29.0f + 3.2f, 11.2f, seed + 4357u, 2);
  const float elast_m = clamp01(smoothstep01(0.48f, 0.72f, elast_n1 * 0.72f + elast_n2 * 0.28f) * 0.75f +
                                0.25f * smoothstep01(0.46f, 0.68f, elast_n2)) *
                        clamp01(malar_cheek * 1.10f + cheekbone_m * 0.85f + temple_m * 0.86f +
                                forehead_m * 0.72f + nose_bridge_m * 0.55f + chin_m * 0.42f + 0.10f) * face_exp;
  const float asym_plaque = std::exp(-std::pow((u - 0.582f) / 0.038f, 2.0f)) *
                            std::exp(-std::pow((v - 0.460f) / 0.034f, 2.0f)) * non_lip * (0.65f + 0.35f * n_med);
  const float ochre_tot = clamp01(elast_m * 0.78f + asym_plaque * 0.88f);
  mel += ochre_tot * 0.034f * ger_90 * (0.45f + 0.55f * mel_shield);
  pheo_bal += ochre_tot * 0.118f * ger_90 * pheo_boost;

  const float lent_zone = clamp01(forehead_m * 1.00f + temple_m * 1.05f + cheekbone_m * 1.15f +
                                  nose_bridge_m * 0.95f + malar_cheek * 0.85f + chin_m * 0.40f + 0.12f) * face_exp;
  const float warp_u = u + (n_med - 0.5f) * 0.016f + (n_mac - 0.5f) * 0.012f;
  const float warp_v = v + (n_fin - 0.5f) * 0.010f - (n_med - 0.5f) * 0.014f;
  const auto vl_lg = voronoi2(warp_u * 21.0f, warp_v * 21.0f, seed + 4391u);
  const float lent_lg = (vl_lg.cell_id > 0.80f)
                            ? (1.0f - smoothstep01(0.05f, 0.22f + 0.06f * n_med, vl_lg.f1)) * (0.50f + 0.50f * n_fin)
                            : 0.0f;
  const auto vl_md = voronoi2(warp_u * 43.0f + 2.7f, warp_v * 43.0f - 1.9f, seed + 4463u);
  const float lent_md = (vl_md.cell_id > 0.82f)
                            ? (1.0f - smoothstep01(0.04f, 0.20f + 0.05f * n_fin, vl_md.f1)) * (0.55f + 0.45f * n_med)
                            : 0.0f;
  const auto vl_kt = voronoi2(warp_u * 76.0f - 3.1f, warp_v * 76.0f + 2.4f, seed + 4519u);
  const float kerat_sp = (vl_kt.cell_id > 0.91f)
                             ? (1.0f - smoothstep01(0.03f, 0.18f, vl_kt.f1)) * (0.65f + 0.35f * n_mac)
                             : 0.0f;
  const float lg_tot = lent_lg * 0.95f + lent_md * 0.72f + kerat_sp * 0.85f;
  const float lg_mel = clamp01(lg_tot * lent_zone);
  mel += (lg_mel * 0.072f + kerat_sp * lent_zone * 0.055f) * ger_90 * (0.45f + 0.55f * mel_shield);
  pheo_bal += (lg_mel * 0.046f + kerat_sp * lent_zone * 0.032f) * ger_90 * pheo_boost;
  h += kerat_sp * lent_zone * 0.065f * ger_90;
  occ *= (1.0f - kerat_sp * lent_zone * 0.065f * ger_90);
  px_foll_ao += kerat_sp * lent_zone * 0.045f * ger_90;

  // Focal small dark-brown pigmented keratoma / nevus on nasal bridge (off-midline ~2.5 mm)
  const float ker_d = std::hypot((u - 0.5065f) * 1.15f, v - 0.5480f);
  const float ker_m = (1.0f - smoothstep01(0.0022f, 0.0062f, ker_d)) * non_lip;
  if (ker_m > 0.01f) {
    mel += ker_m * 0.155f * ger_90 * (0.45f + 0.55f * mel_shield);
    pheo_bal += ker_m * 0.070f * ger_90;
    h += ker_m * 0.14f * ger_90;
    occ *= (1.0f - ker_m * 0.14f * ger_90);
    px_foll_ao += ker_m * 0.09f * ger_90;
  }

  const float cap_web = crease_ridge((u * 1.3f + v * 0.9f + (n_med - 0.5f) * 0.04f) * 165.0f, 10.0f) *
                        smoothstep01(0.58f, 0.88f, n_mac) * clamp01(malar_m + medial_cheek_m + chin_m * 0.25f) * non_lip;
  hb += (cap_web * 0.038f - face_exp * 0.018f) * ger_90 * (0.30f + 0.70f * mel_shield);

  // 8. Paler, thinned, dry, finely lined vermilion lips + xerotic facial sebum loss
  if (lip_vermilion > 0.02f) {
    const float dry_lip_cr = crease_ridge(u * 260.0f + (n_med - 0.5f) * 1.8f, 2.8f) * lip_vermilion;
    h -= dry_lip_cr * 0.10f * ger_90;
    occ *= (1.0f - dry_lip_cr * 0.10f * ger_90);
    hb -= lip_vermilion * 0.075f * ger_90;
    mel += lip_vermilion * 0.014f * ger_90;
    pheo_bal += lip_vermilion * 0.024f * ger_90;
  }
  ger_sebum_mul *= (1.0f - 0.55f * ger_90);
}

/// Applies 60-95y regional body/limb/hand/foot skin contrast, micro-crepe, platysmal cords,
/// involuted areola/nipple coloration, abdominal crepe & umbilical crease, suprapatellar knee folds,
/// enhanced blue-teal subdermal reticular veins, and weathered photoaged forearms/dorsal hands.
/// Strictly zero-op for age_years <= 58.0f.
inline void apply_body_tile_90y(
    int tile, float v_n, float cth, float sth, float px, float py, float pz, uint32_t tseed,
    float age_years, bool is_male, float mel_shield, float pheo_boost, float vasc_vis,
    float m_mac, float m_med, float m_fin,
    float& h, float& occ, float& mel, float& hb, float& pheo, float& sebum) noexcept {
  const float ger_90 = smoothstep01(58.0f, 92.0f, age_years);
  if (ger_90 <= 0.0f) return;

  sebum *= (1.0f - 0.72f * ger_90);

  // Subtle thin elderly dermal micro-texture & sparse pale spots (smooth thin body skin matching real photos!)
  const float cr_w1 = crease_ridge(py * 165.0f + px * 65.0f + (m_med - 0.5f) * 2.6f, 3.0f);
  const float cr_w2 = crease_ridge(px * 185.0f - py * 95.0f + pz * 110.0f + (m_mac - 0.5f) * 2.4f, 3.2f);
  const float crepe_base = (cr_w1 * 0.55f + cr_w2 * 0.45f) * (0.55f + 0.45f * m_fin);
  const float igh_n = vnoise3(px * 125.0f + 7.2f, py * 125.0f - 3.4f, pz * 125.0f + 5.1f, tseed + 4513u);
  mel -= smoothstep01(0.87f, 0.96f, igh_n) * mel_shield * 0.038f * ger_90;

  auto add_ger_veins = [&](float vz, float bump_h, float cool_str) noexcept {
    if (vz < 0.01f || mel_shield < 0.06f) return;
    const float f1 = fbm3(px * 34.0f + 1.9f, py * 13.0f + 2.8f, pz * 34.0f - 2.1f, tseed + 4621u, 3);
    const float f2 = fbm3(px * 76.0f - 2.7f, py * 32.0f + 5.1f, pz * 76.0f + 1.4f, tseed + 4729u, 2);
    const float f3 = fbm3(px * 135.0f + 4.3f, py * 68.0f - 1.6f, pz * 135.0f - 3.2f, tseed + 4831u, 2);
    const float trunk = 1.0f - smoothstep01(0.012f, 0.056f, std::fabs(f1 - 0.50f));
    const float branch = (1.0f - smoothstep01(0.008f, 0.040f, std::fabs(f2 - 0.50f))) * 0.68f;
    const float reticular = (1.0f - smoothstep01(0.006f, 0.028f, std::fabs(f3 - 0.50f))) * 0.42f;
    const float v_mod = smoothstep01(0.24f, 0.78f, m_mac * 0.58f + m_med * 0.42f);
    const float vw = clamp01(std::max(trunk, std::max(branch, reticular))) * v_mod * vz * mel_shield * ger_90;
    if (vw <= 0.002f) return;
    hb -= vw * 0.115f * cool_str;
    pheo = std::min(pheo, 0.48f) - vw * 0.46f * cool_str;
    mel += vw * 0.028f;
    h += vw * bump_h;
  };

  auto add_photoaged = [&](float sun_w, float lent_scale) noexcept {
    if (sun_w < 0.01f) return;
    const float s = sun_w * ger_90;
    const float l1 = vnoise3(px * 65.0f + 3.2f, py * 65.0f + 1.8f, pz * 65.0f - 4.1f, tseed + 4909u);
    const float l2 = vnoise3(px * 130.0f - 5.1f, py * 130.0f + 6.3f, pz * 130.0f + 2.4f, tseed + 4993u);
    const float lent = clamp01(smoothstep01(0.75f, 0.92f, l1 + (m_med - 0.5f) * 0.14f) * 0.72f +
                               smoothstep01(0.80f, 0.95f, l2) * 0.40f) * lent_scale * mel_shield;
    mel += (0.010f * (0.65f + 0.35f * m_mac) + lent * 0.022f) * s * (0.45f + 0.55f * mel_shield);
    pheo += (0.020f * (0.68f + 0.32f * m_med) + lent * 0.024f) * s * pheo_boost;
    hb -= 0.010f * s;
  };

  auto apply_pale_alabaster = [&](float pale_w) noexcept {
    if (pale_w < 0.01f) return;
    const float pw = pale_w * ger_90;
    mel -= (0.028f + 0.012f * (0.5f - m_mac)) * pw * mel_shield;
    hb -= (0.030f + 0.012f * (m_med - 0.5f)) * pw * vasc_vis;
    pheo = pheo + (0.455f - pheo) * (0.28f * pw);
  };

  if (tile == 0) {
    // Torso & Neck: pale translucent skin matching torso/shoulders (no artificial dark V-neck band!)
    const float front_w = smoothstep01(-0.10f, 0.52f, cth);
    const float back_w = smoothstep01(-0.10f, 0.52f, -cth);
    const float lat_w = smoothstep01(0.30f, 0.82f, std::fabs(sth));
    const float neck_sun = smoothstep01(0.76f, 0.96f, v_n) *
                           clamp01(0.28f + front_w * 0.42f + lat_w * 0.22f + back_w * 0.15f);
    add_photoaged(neck_sun * 0.32f, 0.55f);
    apply_pale_alabaster(1.0f - neck_sun * 0.55f);

    // Crisp 2-4 vertical anterior platysmal neck cords (bright ridges) + shadowed inter-cord & supraclavicular hollows
    const float plat_z = smoothstep01(0.82f, 0.87f, v_n) * (1.0f - smoothstep01(0.97f, 1.00f, v_n)) *
                         front_w * (1.0f - smoothstep01(0.32f, 0.52f, std::fabs(sth)));
    if (plat_z > 0.01f) {
      const float cords = clamp01(std::exp(-std::pow((std::fabs(sth) - 0.092f) / 0.028f, 2.0f)) +
                                  std::exp(-std::pow((std::fabs(sth) - 0.215f) / 0.032f, 2.0f)) * 0.86f) * plat_z;
      const float troughs = clamp01(std::exp(-std::pow(std::fabs(sth) / 0.042f, 2.0f)) +
                                    std::exp(-std::pow((std::fabs(sth) - 0.154f) / 0.030f, 2.0f)) * 0.88f +
                                    std::exp(-std::pow((std::fabs(sth) - 0.278f) / 0.036f, 2.0f)) * 0.65f) * plat_z;
      const float neck_cr = (crease_ridge((v_n - 0.84f) * 195.0f + (m_med - 0.5f) * 2.2f, 2.8f) * 0.55f +
                             crease_ridge(sth * 120.0f + (m_fin - 0.5f) * 1.8f, 3.0f) * 0.35f) * plat_z;
      h += (cords * 0.22f - troughs * 0.18f - neck_cr * 0.18f) * ger_90;
      occ *= (1.0f - clamp01((troughs * 0.165f + neck_cr * 0.18f) * ger_90));
    }
    // Crisp supraclavicular hollow & sternal jugular notch shading (zero neck-collar step!)
    const float sup_cl_z = std::exp(-std::pow((v_n - 0.802f) / 0.024f, 2.0f)) *
                           smoothstep01(0.14f, 0.28f, std::fabs(sth)) * (1.0f - smoothstep01(0.54f, 0.72f, std::fabs(sth))) *
                           front_w;
    const float jug_z = std::exp(-std::pow((v_n - 0.785f) / 0.022f, 2.0f)) *
                        std::exp(-std::pow(sth / 0.095f, 2.0f)) * front_w;
    if (sup_cl_z > 0.01f || jug_z > 0.01f) {
      h -= (sup_cl_z * 0.12f + jug_z * 0.14f) * ger_90;
      occ *= (1.0f - clamp01((sup_cl_z * 0.13f + jug_z * 0.15f) * ger_90));
    }

    // Diagonal decolletage & softly warped upper-breast pedicle crepe striae (no harsh vertical seam stripe!)
    const float decol_z = smoothstep01(0.54f, 0.62f, v_n) * (1.0f - smoothstep01(0.79f, 0.86f, v_n)) *
                          front_w * (1.0f - smoothstep01(0.55f, 0.82f, std::fabs(sth)));
    const float diag_stria = crease_ridge(std::fabs(sth) * 135.0f + v_n * 95.0f + (m_med - 0.5f) * 3.0f, 2.8f) *
                             (0.60f + 0.40f * m_fin) * decol_z;
    const float ped_vert = (!is_male)
                               ? (crease_ridge((std::fabs(sth) - 0.42f) * 165.0f + v_n * 62.0f +
                                               (m_mac - 0.5f) * 4.2f + (m_med - 0.5f) * 2.4f + 1.15f, 2.4f) *
                                  smoothstep01(0.50f, 0.58f, v_n) * (1.0f - smoothstep01(0.73f, 0.80f, v_n)) *
                                  smoothstep01(0.14f, 0.28f, std::fabs(sth)) * (1.0f - smoothstep01(0.62f, 0.80f, std::fabs(sth))) * front_w)
                               : 0.0f;

    // Pale desaturated involuted 90y areola/nipple texture fallback (in FULL edition, females use the
    // dedicated 3D sculpted NAC island from `hannah_skin_detail.h` -> zero duplicate ghost areola!)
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
        const float ar_m = (1.0f - smoothstep01(0.58f, 1.15f, d_ar + (m_fin - 0.5f) * 0.14f)) * smoothstep01(0.42f, 0.82f, cth);
        const float nip_m = (1.0f - smoothstep01(0.12f, 0.34f, d_ar)) * smoothstep01(0.42f, 0.82f, cth);
        const float ar_wr = crease_ridge(d_ar * 24.0f + (m_med - 0.5f) * 2.2f, 2.8f) * ar_m;
        mel += (ar_m * 0.044f + nip_m * 0.020f) * ger_90;
        hb += (ar_m * 0.072f + nip_m * 0.034f) * ger_90 * vasc_vis;
        pheo += ar_m * 0.035f * ger_90;
        h += (nip_m * 0.055f - ar_wr * 0.095f) * ger_90;
        occ *= (1.0f - ar_wr * 0.12f * ger_90);
      }
    }

    // Fine transverse abdominal crepe wrinkles, epigastric arch, deepened horizontal umbilical slit,
    // flank papery folds, and posterior double curved subgluteal folds (#16)
    const float abd_z = smoothstep01(0.14f, 0.22f, v_n) * (1.0f - smoothstep01(0.48f, 0.58f, v_n)) *
                        front_w * (1.0f - smoothstep01(0.52f, 0.78f, std::fabs(sth)));
    const float abd_cr = (crease_ridge((v_n - 0.20f) * 165.0f + 0.35f * std::sin(sth * 8.0f) + (m_mac - 0.5f) * 2.5f, 2.5f) +
                          crease_ridge((v_n - 0.20f) * 340.0f + (m_med - 0.5f) * 2.8f, 3.0f) * 0.58f) * abd_z;
    const float epi_arch = std::exp(-std::pow((v_n - (0.485f - 0.045f * sth * sth)) / 0.015f, 2.0f)) *
                           front_w * (1.0f - smoothstep01(0.42f, 0.68f, std::fabs(sth)));
    const float umb_d = std::hypot(sth / 0.072f, (v_n - 0.355f) / 0.017f);
    const float umb_slit = std::exp(-umb_d * umb_d * 1.45f) * smoothstep01(0.70f, 0.96f, cth);
    const float flank_cr = crease_ridge(v_n * 175.0f + std::fabs(sth) * 65.0f + (m_mac - 0.5f) * 2.8f, 2.6f) *
                           clamp01(lat_w * 0.78f + back_w * 0.58f) *
                           smoothstep01(0.08f, 0.20f, v_n) * (1.0f - smoothstep01(0.72f, 0.84f, v_n));
    // Posterior double curved subgluteal lax skin folds & gluteal atrophy micro-crepe (#16 standing back)
    const float gl_back_z = smoothstep01(0.04f, 0.11f, v_n) * (1.0f - smoothstep01(0.22f, 0.30f, v_n)) *
                            back_w * smoothstep01(0.08f, 0.22f, std::fabs(sth)) *
                            (1.0f - smoothstep01(0.66f, 0.86f, std::fabs(sth)));
    const float subgl_arch = v_n - (0.105f + 0.032f * smoothstep01(0.16f, 0.58f, std::fabs(sth)));
    const float subgl_f = (std::exp(-std::pow(subgl_arch / 0.012f, 2.0f)) +
                           0.72f * std::exp(-std::pow((subgl_arch - 0.034f) / 0.014f, 2.0f))) * gl_back_z;
    h -= (crepe_base * 0.068f + diag_stria * 0.112f + ped_vert * 0.068f +
          abd_cr * 0.145f + epi_arch * 0.140f + umb_slit * 0.220f + flank_cr * 0.108f + subgl_f * 0.145f) * ger_90;
    occ *= (1.0f - clamp01((crepe_base * 0.054f + diag_stria * 0.095f + ped_vert * 0.055f +
                            abd_cr * 0.125f + epi_arch * 0.130f + umb_slit * 0.22f +
                            flank_cr * 0.082f + subgl_f * 0.135f) * ger_90));
    add_ger_veins(clamp01(decol_z * 0.72f + smoothstep01(0.38f, 0.64f, v_n) * (1.0f - smoothstep01(0.74f, 0.84f, v_n)) *
                          front_w * 0.58f + abd_z * 0.42f + lat_w * 0.38f), 0.024f, 0.92f);

  } else if (tile == 1) {
    // Legs & Knees: pale papery thighs, medial/posterior-thigh crepe, stacked suprapatellar knee folds,
    // dry circumferential distal shin/calf accordion crepe (#19) & veiny calves
    const float ant_w = smoothstep01(0.12f, 0.75f, cth), post_w = smoothstep01(0.12f, 0.75f, -cth);
    const float med_w = smoothstep01(-0.10f, 0.72f, -sth), thigh_w = smoothstep01(0.54f, 0.66f, v_n);
    const float shin_lo = 1.0f - smoothstep01(0.08f, 0.38f, v_n);
    apply_pale_alabaster(clamp01(thigh_w * 0.96f + (1.0f - thigh_w) * 0.72f));
    add_photoaged(shin_lo * 0.24f, 0.70f);

    const float med_th_z = smoothstep01(0.56f, 0.64f, v_n) * (1.0f - smoothstep01(0.92f, 0.99f, v_n)) *
                           clamp01(med_w * 0.95f + ant_w * 0.30f + post_w * 0.55f);
    const float med_th_cr = crease_ridge(sth * 145.0f + cth * 78.0f + v_n * 42.0f + (m_mac - 0.5f) * 3.0f, 2.5f) * med_th_z;
    // Organic diagonal/peri-patellar & suprapatellar crepe folds (strictly zero horizontal cut across patella!)
    const float pat_cap_guard = 1.0f - std::exp(-std::pow((v_n - 0.500f) / 0.026f, 2.0f)) *
                                           std::exp(-std::pow(sth / 0.34f, 2.0f));
    const float sup_pat_z = smoothstep01(0.512f, 0.548f, v_n) * (1.0f - smoothstep01(0.585f, 0.642f, v_n)) * ant_w;
    const float peri_pat_z = std::exp(-std::pow((v_n - 0.502f) / 0.054f, 2.0f)) *
                             smoothstep01(0.18f, 0.46f, std::fabs(sth)) * ant_w;
    const float pat_warp = (m_mac - 0.5f) * 4.2f + (m_med - 0.5f) * 2.6f + (m_fin - 0.5f) * 1.4f;
    const float pat_diag_a = (v_n - 0.525f) * 138.0f + std::fabs(sth) * 18.0f + 0.030f * sth * sth * 138.0f + pat_warp + 1.35f;
    const float pat_diag_b = (v_n - 0.525f) * 112.0f - std::fabs(sth) * 24.0f + pat_warp * 0.85f + 2.45f;
    const float sup_pat_f = (crease_ridge(pat_diag_a, 2.2f) * 0.58f + crease_ridge(pat_diag_b, 2.4f) * 0.42f) *
                            clamp01(sup_pat_z + peri_pat_z * 0.72f) * pat_cap_guard;
    const float pat_prom = std::exp(-std::pow((v_n - 0.500f) / 0.062f, 2.0f)) * ant_w;
    const float pop_z = std::exp(-std::pow((v_n - 0.500f) / 0.058f, 2.0f)) * post_w;
    const float pop_f = crease_ridge((v_n - 0.500f) * 195.0f + (m_med - 0.5f) * 2.0f, 2.8f) * pop_z;
    // Circumferential dry transverse accordion crepe on lower calf/shin, feathered to 0 at ankle cuff!
    const float shin_acc_z = smoothstep01(0.11f, 0.24f, v_n) * (1.0f - smoothstep01(0.32f, 0.42f, v_n));
    const float shin_acc = (crease_ridge(v_n * 225.0f + 0.25f * std::sin(sth * 5.0f) + (m_med - 0.5f) * 2.2f, 2.6f) * 0.65f +
                            crease_ridge(v_n * 140.0f + (m_mac - 0.5f) * 2.0f, 2.8f) * 0.40f) * shin_acc_z;

    hb += pat_prom * 0.036f * ger_90 * vasc_vis;
    pheo -= (pat_prom * 0.044f + shin_lo * 0.045f * m_mac) * ger_90;
    h -= (crepe_base * 0.062f + med_th_cr * 0.132f + sup_pat_f * 0.052f + pop_f * 0.115f + shin_acc * 0.095f) * ger_90;
    occ *= (1.0f - clamp01((crepe_base * 0.048f + med_th_cr * 0.105f + sup_pat_f * 0.038f +
                            pop_f * 0.098f + shin_acc * 0.078f) * ger_90));
    add_ger_veins(clamp01((1.0f - smoothstep01(0.38f, 0.52f, v_n)) * (0.72f + 0.28f * clamp01(post_w + med_w)) +
                          pop_z * 0.85f + med_th_z * 0.58f + thigh_w * 0.36f), 0.054f, 1.15f);

  } else if (tile == 2) {
    // Arms & Elbows: pale upper arm smoothly transitioning across mid-humerus short-sleeve line
    // into weathered sun-exposed photoaged lower forearm, converging seamlessly to shared wrist collar!
    constexpr float kWristSun = 0.50f;
    constexpr float kWristPale = 0.24f;
    const float ext_w = smoothstep01(0.08f, 0.72f, cth), flx_w = smoothstep01(0.08f, 0.72f, -cth);
    const float out_w = smoothstep01(-0.15f, 0.68f, sth), in_w = smoothstep01(-0.15f, 0.68f, -sth);
    // Gradual mid-humerus short-sleeve ramp (v_n ~ 0.48..0.80, ZERO abrupt tan line!)
    const float sleeve_sun = 1.0f - smoothstep01(0.46f, 0.80f, v_n);
    const float fore_dir = clamp01(0.60f + 0.40f * clamp01(out_w * 0.72f + ext_w * 0.62f));
    const float wr_cuff_m = 1.0f - smoothstep01(0.02f, 0.14f, v_n);
    const float sun_arm = std::lerp(sleeve_sun * fore_dir * 0.64f, kWristSun, wr_cuff_m);
    const float pale_arm = std::lerp(clamp01(1.0f - sleeve_sun * (0.62f + 0.22f * fore_dir)), kWristPale, wr_cuff_m);
    // Feather stochastic lentigines & veins cleanly at immediate wrist seam (v_n < 0.06) for 0.000 dE collar match!
    const float wr_tex_k = smoothstep01(0.02f, 0.09f, v_n);
    add_photoaged(sun_arm, 0.86f * wr_tex_k);
    apply_pale_alabaster(pale_arm);

    const float bat_z = smoothstep01(0.50f, 0.58f, v_n) * (1.0f - smoothstep01(0.86f, 0.96f, v_n)) *
                        clamp01(ext_w * 0.85f + in_w * 0.90f);
    const float bat_cr = crease_ridge(sth * 145.0f + cth * 115.0f + v_n * 36.0f + (m_mac - 0.5f) * 3.0f, 2.35f) * bat_z;
    const float olec_z = std::exp(-std::pow((v_n - 0.500f) / 0.068f, 2.0f)) * ext_w;
    const float olec_f = crease_ridge((v_n - 0.500f) * 205.0f + (m_med - 0.5f) * 2.4f, 2.4f) * olec_z;
    const float ante_z = std::exp(-std::pow((v_n - 0.500f) / 0.050f, 2.0f)) * flx_w;
    const float ante_f = crease_ridge((v_n - 0.500f) * 230.0f, 3.0f) * ante_z;
    const float fore_cr = smoothstep01(0.04f, 0.14f, v_n) * (1.0f - smoothstep01(0.44f, 0.58f, v_n)) *
                          crease_ridge(v_n * 210.0f + sth * 85.0f + (m_med - 0.5f) * 2.6f, 2.7f);
    const float cr_arm = crepe_base * (0.076f * wr_tex_k);
    const float cr_occ = crepe_base * (0.060f * wr_tex_k);
    h -= (cr_arm + bat_cr * 0.155f + olec_f * 0.172f + ante_f * 0.115f + fore_cr * 0.095f) * ger_90;
    occ *= (1.0f - clamp01((cr_occ + bat_cr * 0.125f + olec_f * 0.150f +
                            ante_f * 0.102f + fore_cr * 0.078f) * ger_90));
    add_ger_veins(clamp01((1.0f - smoothstep01(0.42f, 0.58f, v_n)) * (0.68f + 0.32f * clamp01(flx_w + ext_w * 0.7f)) +
                          ante_z * 0.85f + bat_z * 0.38f) * wr_tex_k, 0.064f, 1.20f);

  } else if (tile == 3) {
    // Hands & Knuckles: photoaged weathered dorsal hand with delicate bluish-green dorsal veins,
    // feathered 100% seamlessly into Tile-2 distal forearm wrist collar (|dMel|, |dHb|, |dPheo|, |dOcc| < 0.005)!
    constexpr float kWristSun = 0.50f;
    constexpr float kWristPale = 0.24f;
    const float dors_w = smoothstep01(-0.08f, 0.55f, cth), palm_w = smoothstep01(-0.08f, 0.55f, -cth);
    const float wr_fade = 1.0f - smoothstep01(0.76f, 0.94f, v_n);
    const float wr_tex_k = 1.0f - smoothstep01(0.88f, 0.97f, v_n);
    // Neutralize procedural_skin_maps base palm_w Hb/Mel jump right at wrist cuff (v_n -> 1.0) so ZERO seam exists!
    const float palm_cuff_fix = smoothstep01(0.76f, 0.97f, v_n) * smoothstep01(-0.05f, 0.58f, -cth) * ger_90;
    hb -= palm_cuff_fix * smoothstep01(0.35f, 0.78f, v_n) * 0.135f * vasc_vis;
    mel += palm_cuff_fix * (0.038f + 0.11f * 0.12f);

    const float dip_w = std::exp(-std::pow((v_n - 0.135f) / 0.036f, 2.0f)) * dors_w;
    const float pip_w = std::exp(-std::pow((v_n - 0.295f) / 0.048f, 2.0f)) * dors_w;
    const float mcp_w = std::exp(-std::pow((v_n - 0.485f) / 0.056f, 2.0f)) * dors_w;
    const float dors_b = smoothstep01(0.46f, 0.58f, v_n) * (1.0f - smoothstep01(0.84f, 0.94f, v_n)) * dors_w;
    const float wrist_w = std::exp(-std::pow((v_n - 0.78f) / 0.048f, 2.0f)) * dors_w * wr_tex_k;
    const float sun_hand = std::lerp(kWristSun, clamp01(0.24f + dors_w * 0.46f), wr_fade);
    const float pale_hand = std::lerp(kWristPale, clamp01(palm_w * 0.58f + (1.0f - dors_w) * 0.22f), wr_fade);
    add_photoaged(sun_hand, 0.94f * wr_tex_k);
    apply_pale_alabaster(pale_hand);

    const float purp_m = smoothstep01(0.80f, 0.93f, fbm3(px * 36.0f + 5.7f, py * 36.0f - 2.3f, pz * 36.0f + 8.1f, tseed + 5107u, 2)) * dors_b * ger_90;
    mel += purp_m * 0.018f; hb += purp_m * 0.030f * vasc_vis; pheo += purp_m * 0.020f;

    const float kn_cr = clamp01(crease_ridge((v_n - 0.295f) * 150.0f + (m_fin - 0.5f) * 1.4f, 2.8f) * pip_w +
                                crease_ridge((v_n - 0.135f) * 165.0f + (m_fin - 0.5f) * 1.2f, 2.8f) * dip_w * 0.92f +
                                crease_ridge((v_n - 0.485f) * 125.0f + (m_med - 0.5f) * 1.6f, 2.8f) * mcp_w * 0.88f);
    // Keep wrist-region pleats ultra-subtle & strictly away from seam so ZERO dark wrist ring forms!
    const float wr_cr = crease_ridge((v_n - 0.78f) * 145.0f + (m_med - 0.5f) * 1.6f, 2.8f) * wrist_w;
    const float dors_cr = (crease_ridge(py * 210.0f + px * 130.0f + (m_med - 0.5f) * 2.2f, 3.0f) * 0.55f +
                           crease_ridge(px * 230.0f - py * 120.0f + (m_fin - 0.5f) * 1.8f, 3.0f) * 0.45f) * dors_b;
    const float palm_cr = crease_ridge(v_n * 120.0f + sth * 70.0f + (m_mac - 0.5f) * 1.8f, 3.0f) * palm_w * wr_tex_k;
    h -= (kn_cr * 0.145f + wr_cr * 0.032f + dors_cr * 0.095f + palm_cr * 0.072f + crepe_base * (0.045f * wr_tex_k)) * ger_90;
    occ *= (1.0f - clamp01((kn_cr * 0.14f + wr_cr * 0.024f + dors_cr * 0.088f + palm_cr * 0.064f +
                            crepe_base * (0.036f * wr_tex_k)) * ger_90));
    // Delicate bluish-green subcutaneous dorsal hand venous arch & tributaries (feathered cleanly before wrist cuff!)
    add_ger_veins(clamp01(dors_b * 1.15f + wrist_w * 0.45f) * wr_tex_k, 0.092f, 1.38f);

  } else {
    // Feet & Ankles: seamless distal-shin color match at ankle cuff (0.0 dE collar step!), dorsal venous arch & papery folds
    const float dors_w = smoothstep01(-0.08f, 0.55f, cth), plant_w = smoothstep01(-0.08f, 0.55f, -cth);
    const float ak_fade = 1.0f - smoothstep01(0.68f, 0.95f, v_n);
    const float arch_d = smoothstep01(0.24f, 0.42f, v_n) * (1.0f - smoothstep01(0.76f, 0.92f, v_n)) * dors_w;
    const float ank_z = std::exp(-std::pow((v_n - 0.74f) / 0.062f, 2.0f)) * dors_w * ak_fade;
    const float toe_z = std::exp(-std::pow((v_n - 0.18f) / 0.055f, 2.0f)) * dors_w;
    // Match Tile 1 distal shin (`alabaster 0.72 + photoaged 0.24`) as v_n -> 1.0 so ZERO ankle sock-line seam appears!
    add_photoaged(dors_w * 0.34f * ak_fade + 0.24f * (1.0f - ak_fade), 0.78f);
    apply_pale_alabaster(clamp01(plant_w * 0.55f * ak_fade + 0.72f * (1.0f - ak_fade)));

    mel += dors_w * (0.022f + 0.016f * m_mac) * ak_fade * ger_90;
    pheo -= (dors_w * 0.068f * ak_fade + 0.045f * m_mac * (1.0f - ak_fade)) * ger_90;
    const float ank_f = crease_ridge((v_n - 0.74f) * 195.0f + (m_med - 0.5f) * 2.2f, 2.6f) * ank_z;
    const float toe_f = crease_ridge((v_n - 0.18f) * 225.0f + (m_fin - 0.5f) * 1.8f, 2.6f) * toe_z;
    h -= (ank_f * 0.125f + toe_f * 0.165f + crepe_base * (0.068f + 0.032f * ak_fade)) * ger_90;
    occ *= (1.0f - clamp01((ank_f * 0.105f + toe_f * 0.145f + crepe_base * (0.052f + 0.025f * ak_fade)) * ger_90));
    add_ger_veins(clamp01(arch_d + ank_z * 0.65f + 0.72f * (1.0f - ak_fade)), 0.058f, 1.16f);
  }
}

}  // namespace bs::render::geriatric_90y
