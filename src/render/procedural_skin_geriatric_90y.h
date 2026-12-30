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
  (void)side_sgn;

  const float face_exp = (1.0f - smoothstep01(0.185f, 0.228f, adu)) * smoothstep01(0.15f, 0.24f, v) *
                         (1.0f - smoothstep01(0.79f, 0.86f, v)) * non_lip;

  // 1. Fine cross-hatched solar elastosis rhytid lattice (cutis rhomboidalis across cheeks, forehead, chin)
  const float lat_a = crease_ridge((u * 0.92f + v * 0.56f + wr_warp * 1.1f) * 335.0f, 2.8f);
  const float lat_b = crease_ridge((v * 0.96f - u * 0.48f - wr_warp * 1.0f) * 315.0f, 2.8f);
  const float lat_fine = crease_ridge((u * 0.70f - v * 0.74f + (n_med - 0.5f) * 0.010f) * 560.0f, 3.0f);
  const auto v_fine = voronoi2((u + wr_warp * 0.65f) * 112.0f, (v - wr_warp * 0.60f) * 112.0f, seed + 4127u);
  const float rhom_fine = (1.0f - smoothstep01(0.012f, 0.140f, v_fine.edge)) * face_exp;
  const float rhytid_net = clamp01(lat_a * 0.48f + lat_b * 0.46f + lat_fine * 0.34f + rhom_fine * 0.68f) * face_exp;

  // 2. Stacked horizontal forehead furrows & deep glabellar "11" grooves
  const float fh_stack = crease_ridge((v + wr_warp * 0.75f + (n_mac - 0.5f) * 0.008f) * 310.0f, 2.6f) *
                         forehead_m * non_lip * (0.72f + 0.28f * n_med);
  const float glab_z = std::exp(-std::pow((adu - 0.010f) / 0.015f, 2.0f)) *
                       std::exp(-std::pow((v - 0.642f) / 0.030f, 2.0f)) * non_lip;
  const float glab_cr = crease_ridge((adu + wr_warp * 0.20f) * 440.0f, 2.4f) * glab_z;

  // 3. Deep radial periorbital crow's feet, sunken orbital hollow & fine eyelid crepe
  const float cf_du = adu - 0.086f, cf_dv = v - 0.558f;
  const float cf_env = std::exp(-(cf_du * cf_du / (0.032f * 0.032f) + cf_dv * cf_dv / (0.034f * 0.034f))) *
                       smoothstep01(0.066f, 0.082f, adu) * non_lip;
  const float cf_ang = std::atan2(cf_dv, std::max(0.004f, cf_du + 0.022f));
  const float cf_fan = crease_ridge(cf_ang * 9.5f + wr_warp * 36.0f, 2.5f) * cf_env;
  const float orb_hollow = std::exp(-std::pow((adu - 0.056f) / 0.031f, 2.0f)) *
                           std::exp(-std::pow((v - 0.556f) / 0.026f, 2.0f)) * non_lip;
  const float lid_fine = (crease_ridge((v + adu * 0.22f + wr_warp * 0.6f) * 520.0f, 3.0f) * 0.65f +
                          crease_ridge((adu - v * 0.35f) * 480.0f, 3.4f) * 0.35f) * periorb_m * non_lip;

  // 4. Radial perioral barcode lines completely encircling upper & lower vermilion border
  const float po_du = u - 0.5000f, po_dv = (v - 0.352f) * 1.38f;
  const float po_rad = std::hypot(po_du, po_dv);
  const float po_ring = smoothstep01(0.020f, 0.034f, po_rad) * (1.0f - smoothstep01(0.056f, 0.082f, po_rad)) * non_lip;
  const float barcode = crease_ridge(std::atan2(po_dv, po_du) * 26.0f + wr_warp * 24.0f + (n_med - 0.5f) * 1.6f, 2.2f) * po_ring;

  // 5. Deep malar/buccal fold hollow AO & vertical cheek pleats
  const float buccal_z = std::exp(-std::pow((adu - 0.098f) / 0.036f, 2.0f)) *
                         std::exp(-std::pow((v - 0.390f) / 0.072f, 2.0f)) * non_lip;
  const float buccal_pleat = crease_ridge((adu * 1.10f + (0.48f - v) * 0.28f + wr_warp * 1.4f) * 320.0f, 2.8f) * buccal_z;
  const float malar_fold = std::exp(-std::pow((v - (0.480f - (adu - 0.042f) * 0.62f)) / 0.011f, 2.0f)) *
                           smoothstep01(0.035f, 0.055f, adu) * (1.0f - smoothstep01(0.118f, 0.148f, adu)) * non_lip;

  const float furrow_sum = clamp01(rhytid_net * 0.44f + fh_stack * 0.58f + glab_cr * 0.64f + cf_fan * 0.62f +
                                   lid_fine * 0.42f + barcode * 0.68f + buccal_pleat * 0.54f + malar_fold * 0.56f);
  h -= furrow_sum * 0.72f * ger_90;
  occ *= (1.0f - furrow_sum * 0.44f * ger_90 - orb_hollow * 0.18f * ger_90);
  px_foll_ao += (furrow_sum * 0.26f + buccal_z * 0.14f + orb_hollow * 0.20f + malar_fold * 0.22f) * ger_90;

  // 6. Photoaged ochre-yellow solar elastosis, mottled lentigines & telangiectatic micro-capillaries
  const float asym_plaque = std::exp(-std::pow((u - 0.582f) / 0.036f, 2.0f)) *
                            std::exp(-std::pow((v - 0.460f) / 0.032f, 2.0f)) * non_lip * (0.55f + 0.45f * n_med);
  const auto vl_lg = voronoi2(u * 26.0f + (n_med - 0.5f) * 1.4f, v * 26.0f + (n_fin - 0.5f) * 1.2f, seed + 4391u);
  const float lent_lg = (vl_lg.cell_id > 0.76f)
                            ? (1.0f - smoothstep01(0.05f, 0.26f + 0.10f * n_med, vl_lg.f1)) * (0.55f + 0.45f * n_fin)
                            : 0.0f;
  const float solar_warm = clamp01(face_exp * (0.62f + 0.38f * n_mac) + malar_m * 0.25f + forehead_m * 0.20f);
  mel += (solar_warm * 0.072f + lent_lg * face_exp * 0.165f + asym_plaque * 0.135f) * ger_90 * (0.45f + 0.55f * mel_shield);
  pheo_bal += (solar_warm * 0.22f + lent_lg * face_exp * 0.18f + asym_plaque * 0.24f) * ger_90 * pheo_boost;

  const float cap_web = crease_ridge((u * 1.3f + v * 0.9f + (n_med - 0.5f) * 0.04f) * 290.0f, 9.0f) *
                        smoothstep01(0.52f, 0.84f, n_mac) * clamp01(malar_m + medial_cheek_m + chin_m * 0.35f) * non_lip;
  hb += (cap_web * 0.14f - face_exp * 0.065f) * ger_90 * (0.30f + 0.70f * mel_shield);

  // 7. Paler, thinned, dry, finely fissured vermilion lips + xerotic facial sebum loss
  if (lip_vermilion > 0.02f) {
    const float dry_lip_cr = crease_ridge(u * 680.0f + (n_med - 0.5f) * 2.4f, 2.4f) * lip_vermilion;
    h -= dry_lip_cr * 0.34f * ger_90;
    occ *= (1.0f - dry_lip_cr * 0.26f * ger_90);
    hb -= lip_vermilion * 0.14f * ger_90;
    mel += lip_vermilion * 0.032f * ger_90;
    pheo_bal += lip_vermilion * 0.075f * ger_90;
  }
  ger_sebum_mul *= (1.0f - 0.52f * ger_90);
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

  // Periodic 3D cross-hatched crepe-paper baseline & guttate hypomelanosis (IGH)
  const float cr_w1 = crease_ridge(py * 340.0f + px * 115.0f + (m_med - 0.5f) * 3.8f, 2.8f);
  const float cr_w2 = crease_ridge(px * 380.0f - py * 185.0f + pz * 220.0f + (m_mac - 0.5f) * 3.4f, 3.0f);
  const float crepe_base = (cr_w1 * 0.55f + cr_w2 * 0.45f) * (0.62f + 0.38f * m_fin);
  const float igh_n = vnoise3(px * 155.0f + 7.2f, py * 155.0f - 3.4f, pz * 155.0f + 5.1f, tseed + 4513u);
  mel -= smoothstep01(0.84f, 0.94f, igh_n) * mel_shield * 0.085f * ger_90;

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
    const float l1 = vnoise3(px * 95.0f + 3.2f, py * 95.0f + 1.8f, pz * 95.0f - 4.1f, tseed + 4909u);
    const float l2 = vnoise3(px * 195.0f - 5.1f, py * 195.0f + 6.3f, pz * 195.0f + 2.4f, tseed + 4993u);
    const float lent = clamp01(smoothstep01(0.68f, 0.88f, l1 + (m_med - 0.5f) * 0.18f) * 0.78f +
                               smoothstep01(0.74f, 0.92f, l2) * 0.48f) * lent_scale * mel_shield;
    mel += (0.105f * (0.65f + 0.35f * m_mac) + lent * 0.145f) * s * (0.45f + 0.55f * mel_shield);
    pheo += (0.24f * (0.68f + 0.32f * m_med) + lent * 0.19f) * s * pheo_boost;
    hb -= 0.032f * s;
  };

  auto apply_pale_alabaster = [&](float pale_w) noexcept {
    if (pale_w < 0.01f) return;
    const float pw = pale_w * ger_90;
    mel -= (0.068f + 0.022f * (0.5f - m_mac)) * pw * mel_shield;
    hb -= (0.052f + 0.018f * (m_med - 0.5f)) * pw * vasc_vis;
    pheo = pheo + (0.435f - pheo) * (0.45f * pw);
  };

  if (tile == 0) {
    // Torso & Neck: weathered V-neck solar collar vs stark pale alabaster chest/breasts/abdomen/back
    const float front_w = smoothstep01(-0.10f, 0.52f, cth);
    const float back_w = smoothstep01(-0.10f, 0.52f, -cth);
    const float lat_w = smoothstep01(0.30f, 0.82f, std::fabs(sth));
    const float vneck_cut = 0.835f - 0.075f * (1.0f - smoothstep01(0.10f, 0.42f, std::fabs(sth))) * front_w;
    const float neck_sun = smoothstep01(vneck_cut - 0.035f, vneck_cut + 0.050f, v_n) *
                           clamp01(front_w * 0.95f + lat_w * 0.65f + back_w * 0.35f);
    add_photoaged(neck_sun * 0.90f, 1.05f);
    apply_pale_alabaster(1.0f - neck_sun);

    // Vertical anterior platysmal neck cords + fine neck micro-creasing
    const float plat_z = smoothstep01(0.83f, 0.88f, v_n) * (1.0f - smoothstep01(0.97f, 1.00f, v_n)) *
                         front_w * (1.0f - smoothstep01(0.28f, 0.48f, std::fabs(sth)));
    if (plat_z > 0.01f) {
      const float cords = clamp01(std::exp(-std::pow((std::fabs(sth) - 0.095f) / 0.036f, 2.0f)) +
                                  std::exp(-std::pow((std::fabs(sth) - 0.215f) / 0.044f, 2.0f)) * 0.82f) * plat_z;
      const float neck_cr = (crease_ridge((v_n - 0.84f) * 210.0f + (m_med - 0.5f) * 2.2f, 2.8f) * 0.62f +
                             crease_ridge(sth * 120.0f + (m_fin - 0.5f) * 1.8f, 3.0f) * 0.45f) * plat_z;
      h += (cords * 0.16f - neck_cr * 0.24f) * ger_90;
      occ *= (1.0f - (neck_cr * 0.24f + cords * 0.08f) * ger_90);
    }

    // Diagonal decolletage & stretched upper-breast pedicle crepe striae
    const float decol_z = smoothstep01(0.54f, 0.62f, v_n) * (1.0f - smoothstep01(0.79f, 0.86f, v_n)) *
                          front_w * (1.0f - smoothstep01(0.55f, 0.82f, std::fabs(sth)));
    const float diag_stria = crease_ridge(std::fabs(sth) * 135.0f + v_n * 95.0f + (m_med - 0.5f) * 3.0f, 2.8f) *
                             (0.60f + 0.40f * m_fin) * decol_z;
    const float ped_vert = (!is_male)
                               ? (crease_ridge((std::fabs(sth) - 0.45f) * 225.0f + v_n * 38.0f + (m_mac - 0.5f) * 2.6f, 2.6f) *
                                  smoothstep01(0.50f, 0.58f, v_n) * (1.0f - smoothstep01(0.73f, 0.80f, v_n)) *
                                  smoothstep01(0.14f, 0.28f, std::fabs(sth)) * (1.0f - smoothstep01(0.68f, 0.85f, std::fabs(sth))) * front_w)
                               : 0.0f;

    // Pale desaturated involuted 90y areola/nipple coloration (soft dusty rose-beige, NOT bright young pink)
    if (front_w > 0.25f) {
      const float ar_v0 = is_male ? 0.695f : (0.492f + ((sth >= 0.0f) ? -0.014f : 0.008f));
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

    // Fine transverse abdominal crepe wrinkles, deepened horizontal umbilical slit & flank papery folds
    const float abd_z = smoothstep01(0.14f, 0.22f, v_n) * (1.0f - smoothstep01(0.46f, 0.56f, v_n)) *
                        front_w * (1.0f - smoothstep01(0.52f, 0.78f, std::fabs(sth)));
    const float abd_cr = (crease_ridge((v_n - 0.20f) * 165.0f + 0.35f * std::sin(sth * 8.0f) + (m_mac - 0.5f) * 2.5f, 2.6f) +
                          crease_ridge((v_n - 0.20f) * 390.0f + (m_med - 0.5f) * 3.0f, 3.0f) * 0.55f) * abd_z;
    const float umb_d = std::hypot(sth / 0.072f, (v_n - 0.355f) / 0.017f);
    const float umb_slit = std::exp(-umb_d * umb_d * 1.45f) * smoothstep01(0.70f, 0.96f, cth);
    const float flank_cr = crease_ridge(v_n * 175.0f + std::fabs(sth) * 65.0f + (m_mac - 0.5f) * 2.8f, 2.8f) *
                           clamp01(lat_w * 0.72f + back_w * 0.55f) *
                           smoothstep01(0.08f, 0.20f, v_n) * (1.0f - smoothstep01(0.72f, 0.84f, v_n));
    h -= (crepe_base * 0.095f + diag_stria * 0.175f + ped_vert * 0.195f +
          abd_cr * 0.220f + umb_slit * 0.340f + flank_cr * 0.155f) * ger_90;
    occ *= (1.0f - clamp01((crepe_base * 0.075f + diag_stria * 0.15f + ped_vert * 0.17f +
                            abd_cr * 0.19f + umb_slit * 0.34f + flank_cr * 0.12f) * ger_90));
    add_ger_veins(clamp01(decol_z * 0.72f + smoothstep01(0.38f, 0.64f, v_n) * (1.0f - smoothstep01(0.74f, 0.84f, v_n)) *
                          front_w * 0.58f + abd_z * 0.42f + lat_w * 0.38f), 0.024f, 0.92f);

  } else if (tile == 1) {
    // Legs & Knees: pale papery thighs, medial-thigh crepe, stacked suprapatellar knee folds & veiny calves
    const float ant_w = smoothstep01(0.12f, 0.75f, cth), post_w = smoothstep01(0.12f, 0.75f, -cth);
    const float med_w = smoothstep01(-0.10f, 0.72f, -sth), thigh_w = smoothstep01(0.54f, 0.66f, v_n);
    const float shin_lo = 1.0f - smoothstep01(0.08f, 0.38f, v_n);
    apply_pale_alabaster(clamp01(thigh_w * 0.96f + (1.0f - thigh_w) * 0.72f));
    add_photoaged(shin_lo * 0.24f, 0.70f);

    const float med_th_z = smoothstep01(0.56f, 0.64f, v_n) * (1.0f - smoothstep01(0.92f, 0.99f, v_n)) *
                           clamp01(med_w * 0.95f + ant_w * 0.30f);
    const float med_th_cr = crease_ridge(sth * 145.0f + cth * 78.0f + v_n * 42.0f + (m_mac - 0.5f) * 3.0f, 2.5f) * med_th_z;
    const float sup_pat_z = smoothstep01(0.475f, 0.505f, v_n) * (1.0f - smoothstep01(0.590f, 0.635f, v_n)) * ant_w;
    const float pat_arch = (v_n - 0.500f) + 0.022f * sth * sth;
    const float sup_pat_f = (crease_ridge(pat_arch * 255.0f + (m_med - 0.5f) * 2.4f, 2.4f) +
                             crease_ridge(pat_arch * 510.0f + (m_fin - 0.5f) * 2.2f, 3.0f) * 0.52f) * sup_pat_z;
    const float pat_prom = std::exp(-std::pow((v_n - 0.500f) / 0.055f, 2.0f)) * ant_w;
    const float pop_z = std::exp(-std::pow((v_n - 0.500f) / 0.058f, 2.0f)) * post_w;
    const float pop_f = crease_ridge((v_n - 0.500f) * 195.0f + (m_med - 0.5f) * 2.0f, 2.8f) * pop_z;

    hb += pat_prom * 0.064f * ger_90 * vasc_vis;
    pheo -= (pat_prom * 0.075f + shin_lo * 0.060f * m_mac) * ger_90;
    h -= (crepe_base * 0.105f + med_th_cr * 0.215f + sup_pat_f * 0.265f + pop_f * 0.205f) * ger_90;
    occ *= (1.0f - clamp01((crepe_base * 0.085f + med_th_cr * 0.18f + sup_pat_f * 0.24f + pop_f * 0.19f) * ger_90));
    add_ger_veins(clamp01((1.0f - smoothstep01(0.38f, 0.52f, v_n)) * (0.72f + 0.28f * clamp01(post_w + med_w)) +
                          pop_z * 0.85f + med_th_z * 0.58f + thigh_w * 0.36f), 0.054f, 1.15f);

  } else if (tile == 2) {
    // Arms & Elbows: pale triceps batwing crepe vs weathered sun-exposed veiny lower forearm
    const float ext_w = smoothstep01(0.08f, 0.72f, cth), flx_w = smoothstep01(0.08f, 0.72f, -cth);
    const float out_w = smoothstep01(-0.15f, 0.68f, sth), in_w = smoothstep01(-0.15f, 0.68f, -sth);
    const float fore_sun = (1.0f - smoothstep01(0.18f, 0.56f, v_n)) * clamp01(0.42f + 0.58f * clamp01(out_w * 0.75f + ext_w * 0.65f));
    add_photoaged(fore_sun * 0.88f, 1.25f);
    apply_pale_alabaster(1.0f - fore_sun);

    const float bat_z = smoothstep01(0.50f, 0.58f, v_n) * (1.0f - smoothstep01(0.86f, 0.96f, v_n)) *
                        clamp01(ext_w * 0.85f + in_w * 0.90f);
    const float bat_cr = crease_ridge(sth * 140.0f + cth * 115.0f + v_n * 35.0f + (m_mac - 0.5f) * 3.0f, 2.4f) * bat_z;
    const float olec_z = std::exp(-std::pow((v_n - 0.500f) / 0.068f, 2.0f)) * ext_w;
    const float olec_f = crease_ridge((v_n - 0.500f) * 205.0f + (m_med - 0.5f) * 2.4f, 2.5f) * olec_z;
    const float ante_z = std::exp(-std::pow((v_n - 0.500f) / 0.050f, 2.0f)) * flx_w;
    const float ante_f = crease_ridge((v_n - 0.500f) * 230.0f, 3.0f) * ante_z;
    const float fore_cr = (1.0f - smoothstep01(0.44f, 0.58f, v_n)) *
                          crease_ridge(v_n * 210.0f + sth * 85.0f + (m_med - 0.5f) * 2.6f, 2.8f);
    h -= (crepe_base * 0.115f + bat_cr * 0.235f + olec_f * 0.260f + ante_f * 0.180f + fore_cr * 0.150f) * ger_90;
    occ *= (1.0f - clamp01((crepe_base * 0.095f + bat_cr * 0.19f + olec_f * 0.24f + ante_f * 0.17f + fore_cr * 0.13f) * ger_90));
    add_ger_veins(clamp01((1.0f - smoothstep01(0.42f, 0.58f, v_n)) * (0.68f + 0.32f * clamp01(flx_w + ext_w * 0.7f)) +
                          ante_z * 0.85f + bat_z * 0.38f), 0.064f, 1.20f);

  } else if (tile == 3) {
    // Hands & Knuckles: photoaged weathered dorsal hand, deep knuckle & wrist folds, tortuous blue-green veins
    const float dors_w = smoothstep01(-0.08f, 0.55f, cth), palm_w = smoothstep01(-0.08f, 0.55f, -cth);
    const float dip_w = std::exp(-std::pow((v_n - 0.135f) / 0.036f, 2.0f)) * dors_w;
    const float pip_w = std::exp(-std::pow((v_n - 0.295f) / 0.048f, 2.0f)) * dors_w;
    const float mcp_w = std::exp(-std::pow((v_n - 0.485f) / 0.056f, 2.0f)) * dors_w;
    const float dors_b = smoothstep01(0.46f, 0.58f, v_n) * (1.0f - smoothstep01(0.92f, 1.00f, v_n)) * dors_w;
    const float wrist_w = smoothstep01(0.76f, 0.88f, v_n) * dors_w;
    add_photoaged(dors_w * 0.96f, 1.45f);
    apply_pale_alabaster(palm_w * 0.65f);

    const float purp_m = smoothstep01(0.74f, 0.88f, fbm3(px * 44.0f + 5.7f, py * 44.0f - 2.3f, pz * 44.0f + 8.1f, tseed + 5107u, 2)) * dors_b * ger_90;
    mel += purp_m * 0.085f; hb += purp_m * 0.095f * vasc_vis; pheo += purp_m * 0.12f;

    const float kn_cr = clamp01(crease_ridge((v_n - 0.295f) * 235.0f + (m_fin - 0.5f) * 1.8f, 2.4f) * pip_w +
                                crease_ridge((v_n - 0.135f) * 265.0f + (m_fin - 0.5f) * 1.6f, 2.4f) * dip_w * 0.92f +
                                crease_ridge((v_n - 0.485f) * 190.0f + (m_med - 0.5f) * 2.0f, 2.5f) * mcp_w * 0.88f);
    const float wr_cr = crease_ridge((v_n - 0.82f) * 245.0f + (m_med - 0.5f) * 2.2f, 2.5f) * wrist_w;
    const float dors_cr = (crease_ridge(py * 420.0f + px * 260.0f + (m_med - 0.5f) * 3.0f, 2.6f) * 0.55f +
                           crease_ridge(px * 460.0f - py * 240.0f + (m_fin - 0.5f) * 2.5f, 2.8f) * 0.45f) * dors_b;
    const float palm_cr = crease_ridge(v_n * 175.0f + sth * 95.0f + (m_mac - 0.5f) * 2.4f, 3.0f) * palm_w;
    h -= (kn_cr * 0.295f + wr_cr * 0.245f + dors_cr * 0.195f + palm_cr * 0.145f + crepe_base * 0.095f) * ger_90;
    occ *= (1.0f - clamp01((kn_cr * 0.27f + wr_cr * 0.22f + dors_cr * 0.18f + palm_cr * 0.14f) * ger_90));
    add_ger_veins(clamp01(dors_b + wrist_w * 0.85f + smoothstep01(0.76f, 0.94f, v_n) * palm_w * 0.72f), 0.088f, 1.32f);

  } else {
    // Feet & Ankles: prominent dorsal venous arch, papery ankle/toe folds & dusky stasis mottling
    const float dors_w = smoothstep01(-0.08f, 0.55f, cth), plant_w = smoothstep01(-0.08f, 0.55f, -cth);
    const float arch_d = smoothstep01(0.24f, 0.42f, v_n) * (1.0f - smoothstep01(0.82f, 0.95f, v_n)) * dors_w;
    const float ank_z = std::exp(-std::pow((v_n - 0.80f) / 0.068f, 2.0f)) * dors_w;
    const float toe_z = std::exp(-std::pow((v_n - 0.18f) / 0.055f, 2.0f)) * dors_w;
    add_photoaged(dors_w * 0.36f, 0.85f);
    apply_pale_alabaster(plant_w * 0.55f);

    mel += dors_w * (0.036f + 0.024f * m_mac) * ger_90;
    pheo -= dors_w * 0.085f * ger_90;
    const float ank_f = crease_ridge((v_n - 0.80f) * 215.0f + (m_med - 0.5f) * 2.2f, 2.5f) * ank_z;
    const float toe_f = crease_ridge((v_n - 0.18f) * 235.0f + (m_fin - 0.5f) * 1.8f, 2.6f) * toe_z;
    h -= (ank_f * 0.245f + toe_f * 0.205f + crepe_base * 0.115f) * ger_90;
    occ *= (1.0f - clamp01((ank_f * 0.22f + toe_f * 0.19f + crepe_base * 0.09f) * ger_90));
    add_ger_veins(clamp01(arch_d + ank_z * 0.72f), 0.072f, 1.24f);
  }
}

}  // namespace bs::render::geriatric_90y
