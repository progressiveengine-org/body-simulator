// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Living body skin micro-realism & organic female NAC synthesis for young 22y Hannah Moeller.
 * Multi-scale dermal pores, Langer skin-clines, organic chromophore mottling, delicate
 * translucent subcutaneous veins, soft dewy/matte sheen variation, and an organic multi-lobe
 * feathered areola with readable Montgomery's tubercles (0.000000 drift on 90y & all others).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace bs::render::hannah_body_skin_micro {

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
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x;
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
  const float n00 = mixf(hash31(ix, iy, iz, seed), hash31(ix + 1, iy, iz, seed), ux), n10 = mixf(hash31(ix, iy + 1, iz, seed), hash31(ix + 1, iy + 1, iz, seed), ux);
  const float n01 = mixf(hash31(ix, iy, iz + 1, seed), hash31(ix + 1, iy, iz + 1, seed), ux), n11 = mixf(hash31(ix, iy + 1, iz + 1, seed), hash31(ix + 1, iy + 1, iz + 1, seed), ux);
  return mixf(mixf(n00, n10, uy), mixf(n01, n11, uy), uz);
}
inline float fbm3(float x, float y, float z, uint32_t seed, int octaves) noexcept {
  float sum = 0.0f, amp = 0.56f, norm = 0.0f, freq = 1.0f;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * vnoise3(x * freq + static_cast<float>(o) * 3.17f, y * freq - static_cast<float>(o) * 2.41f,
                         z * freq + static_cast<float>(o) * 1.93f, seed + static_cast<uint32_t>(o * 1013));
    norm += amp; freq *= 2.04f; amp *= 0.48f;
  }
  return sum / std::max(1e-5f, norm);
}
inline float nac_vnoise3(float x, float y, float z) noexcept { return vnoise3(x, y, z, 0x51A79AC3u); }
inline float nac_fbm3(float x, float y, float z) noexcept {
  return 0.56f * nac_vnoise3(x, y, z) + 0.28f * nac_vnoise3(x * 2.03f + 3.1f, y * 2.03f + 5.7f, z * 2.03f + 1.9f) +
         0.16f * nac_vnoise3(x * 4.11f + 7.3f, y * 4.11f + 2.4f, z * 4.11f + 6.1f);
}
}  // namespace detail

constexpr float kNacPi = 3.14159265358979323846f;
constexpr float kNacUvCenterU = 0.110f, kNacUvCenterV = 0.110f, kNacUvHalf = 0.092f;
constexpr float kNacPatchRadiusMm = 32.0f, kNacAreolaRadiusMm = 18.0f, kNacNippleRadiusMm = 5.15f;
inline bool is_nac_uv(float u, float v) noexcept { return (u >= 0.006f && u <= 0.214f && v >= 0.006f && v <= 0.214f); }
struct NacTubercle { float ang_rad; float r_mm; float rad_mm; float h_mm; };
inline constexpr std::array<NacTubercle, 12u> kNacMontgomeryTubercles = {{
    {0.18f, 11.4f, 1.45f, 0.50f}, {0.74f, 14.3f, 1.35f, 0.44f}, {1.26f, 10.6f, 1.55f, 0.56f}, {1.79f, 15.0f, 1.40f, 0.46f},
    {2.34f, 11.8f, 1.60f, 0.58f}, {2.91f, 14.1f, 1.32f, 0.42f}, {3.49f, 11.0f, 1.48f, 0.52f}, {3.96f, 15.3f, 1.42f, 0.48f},
    {4.50f, 12.2f, 1.52f, 0.54f}, {5.08f, 10.5f, 1.38f, 0.44f}, {5.61f, 14.5f, 1.50f, 0.50f}, {6.04f, 12.4f, 1.36f, 0.43f}}};

/// Multi-lobe organic irregular periareolar radius (mean ~16.8 mm, span ~13.4..19.8 mm young; legacy on >= 45y).
inline float nac_areola_radius_mm_for_age(float ang, float age_years) noexcept {
  const float leg = kNacAreolaRadiusMm * (1.0f + 0.028f * std::sin(ang * 3.0f + 0.7f) + 0.018f * std::cos(ang * 5.0f - 1.3f) + 0.010f * std::sin(ang * 9.0f + 2.0f));
  const float yg = 1.0f - detail::smoothstep01(34.0f, 48.0f, age_years);
  if (yg <= 1e-4f) return leg;
  const float lobe2 = std::pow(0.5f + 0.5f * std::sin(ang * 2.0f + 0.35f), 1.55f), lobe3 = std::pow(0.5f + 0.5f * std::cos(ang * 3.0f - 1.15f), 1.75f);
  const float org = 16.8f * (1.0f + 0.064f * std::sin(ang * 3.0f + 0.9f) + 0.042f * std::cos(ang * 5.0f - 1.1f) +
                             0.024f * std::sin(ang * 7.0f + 2.3f) + 0.014f * std::cos(ang * 11.0f + 0.5f) + 0.068f * (lobe2 + 0.65f * lobe3 - 0.85f));
  return detail::mixf(leg, detail::clampf(org, 12.6f, 20.0f), yg);
}

struct BodyToneMicro { float mel_base = 0.503f; float pheo_base = 0.502f; float hb_base = 0.398f; };

/// Northern-German porcelain-wheat body tile baseline (0 drift when han_ath == 0; exact neck parity v_n >= 0.94).
inline BodyToneMicro eval_body_baseline_micro(int tile, float v_n, float mel_shield, float han_ath) noexcept {
  const float neck_top = (tile == 0) ? (detail::smoothstep01(0.76f, 0.94f, v_n) * han_ath) : 0.0f;
  const float chest_warm = (tile == 0) ? (detail::smoothstep01(0.56f, 0.74f, v_n) * (1.0f - detail::smoothstep01(0.76f, 0.94f, v_n)) * han_ath) : 0.0f;
  const float arm_warm = (tile == 2) ? (detail::smoothstep01(0.55f, 0.86f, v_n) * han_ath) : 0.0f;
  return {0.503f + 0.013f * mel_shield + 0.018f * han_ath - 0.022f * neck_top + 0.006f * chest_warm + 0.008f * arm_warm,
          0.502f + 0.042f * mel_shield + 0.026f * han_ath - 0.012f * neck_top + 0.022f * chest_warm + 0.016f * arm_warm,
          0.398f - 0.342f * han_ath - 0.008f * neck_top + 0.052f * chest_warm + 0.036f * arm_warm};
}

/// Living body dermal chromophore mottling & delicate translucent subcutaneous veins (no-op if han_ath == 0).
inline void apply_body_living_chromophores_micro(
    int tile, float v_n, float cth, float sth, float m_mac, float m_med, float mel_shield, float vasc_vis, float han_ath, float& mel, float& hb, float& pheo) noexcept {
  if (han_ath <= 1e-4f) return;
  const float hw = han_ath * ((tile == 0) ? (1.0f - detail::smoothstep01(0.78f, 0.94f, v_n)) : 1.0f);
  if (hw <= 1e-4f) return;
  const float front_w = detail::smoothstep01(-0.08f, 0.55f, cth), back_w = detail::smoothstep01(-0.08f, 0.55f, -cth);
  const float lat_w = detail::smoothstep01(0.30f, 0.84f, std::fabs(sth));
  const float mac_n = detail::fbm3(cth * 4.4f + 1.7f, v_n * 6.2f - 0.9f, sth * 4.4f + 2.3f, 0x51A7C013u, 2) - 0.5f;
  const float med_n = detail::fbm3(cth * 13.5f - 3.1f, v_n * 17.8f + 2.4f, sth * 13.5f - 1.2f, 0x51A7C027u, 2) - 0.5f;
  const float fin_n = detail::vnoise3(cth * 36.0f + 4.7f, v_n * 42.0f - 1.9f, sth * 36.0f + 2.6f, 0x51A7C03Bu) - 0.5f;
  pheo += ((mac_n * 0.056f + med_n * 0.036f + fin_n * 0.016f) * mel_shield + (m_mac - 0.5f) * 0.052f + (m_med - 0.5f) * 0.036f) * hw;
  hb += (mac_n * 0.030f + med_n * 0.038f + fin_n * 0.014f) * vasc_vis * hw;
  mel += (med_n * 0.018f - mac_n * 0.010f) * hw;

  const float vwx = detail::fbm3(cth * 7.5f + 1.1f, v_n * 10.5f - 2.2f, sth * 7.5f + 0.8f, 0x51A7C051u, 2) - 0.5f;
  const float vwy = detail::fbm3(cth * 7.5f - 2.4f, v_n * 10.5f + 1.7f, sth * 7.5f + 3.1f, 0x51A7C065u, 2) - 0.5f;
  const float vf1 = detail::fbm3(cth * 11.0f + vwx * 2.2f, v_n * 15.0f + vwy * 1.8f, sth * 11.0f + vwx * 1.8f, 0x51A7C079u, 2);
  const float vf2 = detail::fbm3(cth * 16.5f - vwy * 2.5f, v_n * 20.0f + vwx * 2.0f, sth * 16.5f + vwy * 1.5f, 0x51A7C08Du, 2);
  const float v_path = std::max(1.0f - detail::smoothstep01(0.016f, 0.070f, std::fabs(vf1 - 0.50f)), (1.0f - detail::smoothstep01(0.012f, 0.056f, std::fabs(vf2 - 0.50f))) * 0.58f);
  const float v_patch = detail::smoothstep01(0.28f, 0.78f, m_mac * 0.62f + m_med * 0.38f);

  if (tile == 0) {
    const float up_rosy = detail::clamp01(detail::smoothstep01(0.54f, 0.84f, v_n) * (front_w * 0.88f + lat_w * 0.62f));
    const float rose_b = detail::clamp01(0.5f + 1.35f * (mac_n * 0.55f + med_n * 0.65f + fin_n * 0.35f)) * up_rosy;
    hb += rose_b * 0.092f * vasc_vis * hw; pheo += rose_b * 0.048f * mel_shield * hw; mel -= rose_b * 0.010f * hw;
    const float flank_w = detail::clamp01((1.0f - detail::smoothstep01(0.46f, 0.66f, v_n)) * (lat_w * 0.88f + back_w * 0.55f) + lat_w * (1.0f - detail::smoothstep01(0.68f, 0.86f, v_n)) * 0.45f);
    const float cool_b = detail::clamp01(0.5f + 1.25f * (-mac_n * 0.58f + med_n * 0.52f - fin_n * 0.30f)) * flank_w;
    pheo -= cool_b * 0.068f * mel_shield * hw; hb += cool_b * 0.030f * vasc_vis * hw;
    mel -= detail::smoothstep01(0.66f, 0.80f, v_n) * (1.0f - detail::smoothstep01(0.88f, 0.96f, v_n)) * front_w * 0.012f * hw;
    const float decol_z = detail::smoothstep01(0.62f, 0.74f, v_n) * (1.0f - detail::smoothstep01(0.86f, 0.96f, v_n)) * front_w;
    const float breast_z = detail::smoothstep01(0.40f, 0.52f, v_n) * (1.0f - detail::smoothstep01(0.64f, 0.74f, v_n)) * detail::clamp01(front_w * 0.42f + lat_w * 0.92f);
    const float vw = v_path * (decol_z * 0.88f + breast_z * 0.64f) * (0.42f + 0.58f * v_patch) * hw;
    pheo -= vw * 0.215f * mel_shield; hb -= vw * 0.024f * vasc_vis; mel += vw * 0.022f;
  } else if (tile == 1) {
    const float pat_w = std::exp(-std::pow((v_n - 0.50f) / 0.075f, 2.0f)) * detail::smoothstep01(0.15f, 0.78f, cth);
    const float dist_leg = detail::smoothstep01(0.56f, 0.16f, v_n) * hw;
    mel += 0.010f * dist_leg; pheo += 0.008f * dist_leg; hb += pat_w * 0.042f * vasc_vis * hw;
    const float inner_leg = detail::smoothstep01(-0.10f, 0.72f, -sth) * (1.0f - detail::smoothstep01(0.42f, 0.62f, v_n) * 0.5f);
    pheo -= v_path * inner_leg * (0.35f + 0.65f * v_patch) * hw * 0.55f * 0.180f * mel_shield;
  } else if (tile == 2) {
    const float flx_w = detail::smoothstep01(0.10f, 0.78f, -cth), in_w = detail::smoothstep01(-0.10f, 0.72f, -sth), ext_w = detail::smoothstep01(0.10f, 0.78f, cth);
    const float olec_w = std::exp(-std::pow((v_n - 0.50f) / 0.068f, 2.0f)) * ext_w;
    const float inner_arm = detail::clamp01(flx_w * 0.85f + in_w * 0.65f);
    const float delt_w = detail::smoothstep01(0.68f, 0.88f, v_n) * detail::clamp01(detail::smoothstep01(-0.15f, 0.72f, sth) + ext_w * 0.55f);
    const float cool_arm = detail::clamp01(0.5f + 1.25f * (-mac_n * 0.55f + med_n * 0.55f)) * inner_arm * (1.0f - detail::smoothstep01(0.45f, 0.72f, v_n));
    pheo -= cool_arm * 0.058f * mel_shield * hw;
    hb += (olec_w * 0.036f + delt_w * 0.024f * v_patch) * vasc_vis * hw;
    const float forearm_z = (1.0f - detail::smoothstep01(0.06f, 0.46f, v_n)) * inner_arm;
    const float vw = v_path * (forearm_z * 0.82f + inner_arm * 0.36f) * (0.42f + 0.58f * v_patch) * hw;
    pheo -= vw * 0.195f * mel_shield; hb -= vw * 0.020f * vasc_vis;
  } else if (tile == 3) {
    const float dors_w = detail::smoothstep01(-0.05f, 0.58f, cth), palm_w = detail::smoothstep01(-0.05f, 0.58f, -cth);
    const float dors_v = detail::smoothstep01(0.46f, 0.62f, v_n) * (1.0f - detail::smoothstep01(0.88f, 0.98f, v_n)) * dors_w;
    pheo -= detail::clamp01(dors_v * 0.78f + detail::smoothstep01(0.78f, 0.96f, v_n) * palm_w * 0.72f) * 0.105f * mel_shield * hw;
  } else if (tile == 4) {
    mel += 0.010f * hw; pheo += 0.008f * hw;
  }
}

/// Path-tracer living body skin micro-realism (world-space pore & Langer grain, 4-7% cavity
/// darkening, organic chromophore mottling, delicate translucent veins, soft dewy/matte
/// sheen; strict 0.000000 drift when fair_w == 0).
inline void apply_body_pt_micro(
    float px, float py, float pz, float u_uv, float v_uv, float nx, float ny, float nz, float fair_w, bool is_body_tile,
    float& alb_r, float& alb_g, float& alb_b, float& bnx, float& bny, float& bnz, float& rough, float& spec_w, float& cc_w, float& cc_r) noexcept {
  if (fair_w <= 1e-4f) return;
  if (!is_body_tile && (u_uv + v_uv) > 0.002f) return;
  const bool tile0 = is_body_tile && u_uv <= 0.220f && v_uv >= 0.666f && v_uv <= 0.743f;
  const bool tile2 = is_body_tile && u_uv >= 0.780f && u_uv <= 0.889f && v_uv >= 0.666f && v_uv <= 0.743f;
  const bool tile1 = is_body_tile && u_uv <= 0.220f && v_uv >= 0.750f;
  const bool nac_tile = is_body_tile && u_uv <= 0.220f && v_uv <= 0.220f;
  float back_w = 0.30f + 0.70f * detail::smoothstep01(-0.15f, 0.65f, -nz), inner_arm = 0.0f, forearm_vein = 0.0f, deltoid_up = 0.0f;
  float upper_chest = 0.0f, shoulder_cap = 0.0f, sternum_dew = 0.0f, rib_abd = 0.0f, flank_cool = 0.0f, decol_vein = 0.0f, breast_vein = 0.0f;

  if (nac_tile) {
    const float rm = std::hypot(((u_uv - 0.110f) / 0.092f) * 32.0f, ((v_uv - 0.110f) / 0.092f) * 32.0f);
    fair_w *= detail::smoothstep01(22.0f, 29.5f, rm);
    if (fair_w <= 1e-4f) return;
    upper_chest = 0.68f; shoulder_cap = 0.13f; sternum_dew = 0.90f; rib_abd = 0.0f; flank_cool = 0.0f; decol_vein = 0.40f; breast_vein = 0.40f; back_w = 0.0f;
  } else if (tile0 || tile2 || tile1) {
    const float v_n = detail::clamp01((v_uv - (tile1 ? 0.750f : 0.672f)) / 0.064f);
    const float th = (detail::clamp01((u_uv - (tile2 ? 0.800f : 0.024f)) / 0.176f) - 0.5f) * (2.0f * detail::kPi);
    const float cth = std::cos(th), sth = std::sin(th), abs_sth = std::fabs(sth);
    if (tile0) {
      const float fw = detail::smoothstep01(-0.08f, 0.55f, cth), lat_w = detail::smoothstep01(0.28f, 0.84f, abs_sth);
      back_w = detail::smoothstep01(-0.08f, 0.55f, -cth);
      upper_chest = detail::smoothstep01(0.56f, 0.82f, v_n) * (1.0f - detail::smoothstep01(0.82f, 0.94f, v_n)) * fw;
      shoulder_cap = detail::smoothstep01(0.64f, 0.86f, v_n) * (1.0f - detail::smoothstep01(0.92f, 0.99f, v_n)) * detail::clamp01(fw * 0.42f + lat_w * 0.92f);
      sternum_dew = std::exp(-std::pow(abs_sth / 0.26f, 2.0f)) * detail::smoothstep01(0.38f, 0.70f, v_n) * (1.0f - detail::smoothstep01(0.84f, 0.95f, v_n)) * fw;
      rib_abd = (1.0f - detail::smoothstep01(0.42f, 0.56f, v_n)) * fw;
      flank_cool = detail::clamp01((1.0f - detail::smoothstep01(0.46f, 0.68f, v_n)) * (lat_w * 0.88f + back_w * 0.60f) + lat_w * (1.0f - detail::smoothstep01(0.66f, 0.86f, v_n)) * 0.45f);
      decol_vein = detail::smoothstep01(0.66f, 0.78f, v_n) * (1.0f - detail::smoothstep01(0.86f, 0.95f, v_n)) * fw;
      breast_vein = detail::smoothstep01(0.42f, 0.56f, v_n) * (1.0f - detail::smoothstep01(0.70f, 0.80f, v_n)) * detail::clamp01(fw * 0.55f + lat_w * 0.95f);
    } else if (tile2) {
      inner_arm = detail::clamp01(detail::smoothstep01(0.10f, 0.78f, -cth) * 0.85f + detail::smoothstep01(-0.10f, 0.72f, -sth) * 0.65f);
      forearm_vein = (1.0f - detail::smoothstep01(0.06f, 0.46f, v_n)) * inner_arm;
      deltoid_up = detail::smoothstep01(0.68f, 0.88f, v_n) * detail::clamp01(detail::smoothstep01(-0.15f, 0.72f, sth) + detail::smoothstep01(0.10f, 0.78f, cth) * 0.55f);
      back_w *= 0.4f;
    } else {
      flank_cool = detail::smoothstep01(-0.10f, 0.72f, -sth) * (1.0f - detail::smoothstep01(0.45f, 0.68f, v_n)) * 0.55f;
      back_w *= 0.4f;
    }
  } else {
    // Unmapped world-space body fallback (true standing meters: hips ~0.86, chest ~1.24, clavicles ~1.38)
    const float hn = detail::clamp01((py - 0.86f) / 0.56f), fw = detail::smoothstep01(-0.15f, 0.65f, nz);
    const float body_gate = 1.0f - detail::smoothstep01(1.38f, 1.42f, py);
    fair_w *= body_gate;
    if (fair_w <= 1e-4f) return;
    upper_chest = detail::smoothstep01(0.20f, 0.88f, hn) * (1.0f - detail::smoothstep01(0.88f, 0.98f, hn)) * fw;
    shoulder_cap = detail::smoothstep01(0.72f, 0.96f, hn) * (1.0f - detail::smoothstep01(1.00f, 1.05f, hn)) * fw;
    sternum_dew = std::exp(-std::pow(std::fabs(px) / 0.11f, 2.0f)) * detail::smoothstep01(0.18f, 0.82f, hn) * fw * (1.0f - detail::smoothstep01(0.90f, 1.00f, hn));
    rib_abd = (1.0f - detail::smoothstep01(0.25f, 0.74f, hn)) * fw;
    flank_cool = detail::clamp01((1.0f - detail::smoothstep01(0.20f, 0.78f, hn)) * 0.55f + back_w * 0.45f);
    decol_vein = detail::smoothstep01(0.70f, 0.96f, hn) * (1.0f - detail::smoothstep01(0.96f, 1.04f, hn)) * fw;
    breast_vein = detail::smoothstep01(0.28f, 0.66f, hn) * (1.0f - detail::smoothstep01(0.84f, 0.96f, hn)) * fw * 0.85f;
    inner_arm = (std::fabs(px) > 0.17f && std::fabs(px) < 0.34f) ? 0.60f : 0.0f;
    forearm_vein = inner_arm * 0.75f;
  }

  // 1. Multi-scale dermal micro-pore & Langer skin-cline grain (resolved cleanly in 768px macro)
  const float mac_n = detail::fbm3(px * 4.2f + 3.1f, py * 4.6f - 1.7f, pz * 4.2f + 2.3f, 0x7A1B2C31u, 2) - 0.5f;  const float med_n = detail::fbm3(px * 13.5f - 1.9f, py * 15.0f + 4.2f, pz * 13.5f + 2.7f, 0x7A1B2C47u, 2) - 0.5f;
  const float mic_n = detail::vnoise3(px * 34.0f + 5.2f, py * 38.0f - 2.1f, pz * 34.0f + 1.4f, 0x7A1B2C5Du) - 0.5f;
  const float p_n1 = detail::vnoise3(px * 390.0f + 1.3f, py * 390.0f - 2.7f, pz * 390.0f + 0.8f, 0x7A1B2C73u);
  const float p_n2 = detail::vnoise3(px * 610.0f - 3.1f, py * 610.0f + 1.9f, pz * 610.0f - 2.2f, 0x7A1B2C89u);
  const float pore_cav = detail::smoothstep01(0.56f, 0.88f, 1.0f - 0.62f * p_n1 - 0.38f * p_n2);

  const float tl0 = std::hypot(nz, nx);
  const float tx = (tl0 > 1e-3f) ? (nz / tl0) : 1.0f, tz = (tl0 > 1e-3f) ? (-nx / tl0) : 0.0f;
  const float bx = ny * tz, by = nz * tx - nx * tz, bz = -ny * tx;
  auto micro_h = [&](float x, float y, float z) noexcept -> float {
    const float v1 = detail::vnoise3(x * 410.0f + 1.3f, y * 410.0f - 2.7f, z * 410.0f + 0.8f, 0x7A1B2C73u);
    const float v2 = detail::vnoise3(x * 630.0f - 3.1f, y * 630.0f + 1.9f, z * 630.0f - 2.2f, 0x7A1B2C89u);
    const float lw = med_n * 2.6f + mac_n * 3.8f;
    const float cl1 = std::sin((x * 0.62f + y * 0.58f + z * 0.52f + lw * 0.08f) * 260.0f);
    const float cl2 = std::sin((x * 0.48f - y * 0.58f + z * 0.66f - lw * 0.07f) * 340.0f);
    return (0.44f * v1 + 0.34f * v2 + 0.22f * cl1 * cl2) * (1.0f - 0.24f * pore_cav);
  };
  const float d_eps = 0.00075f, h0 = micro_h(px, py, pz), m_amp = 0.00036f * fair_w;
  const float dh_t = (micro_h(px + tx * d_eps, py, pz + tz * d_eps) - h0) / d_eps;
  const float dh_b = (micro_h(px + bx * d_eps, py + by * d_eps, pz + bz * d_eps) - h0) / d_eps;
  const float nbx = bnx - tx * (dh_t * m_amp) - bx * (dh_b * m_amp);
  const float nby = bny - by * (dh_b * m_amp), nbz = bnz - tz * (dh_t * m_amp) - bz * (dh_b * m_amp);
  const float nbl = std::sqrt(std::max(1e-12f, nbx * nbx + nby * nby + nbz * nbz));
  bnx = nbx / nbl; bny = nby / nbl; bnz = nbz / nbl;

  // 2. Organic living dermal chromophore mottling (2-5% tonal/saturation variation)
  const float rosy_env = detail::clamp01(upper_chest * 0.88f + shoulder_cap * 0.95f + deltoid_up * 0.78f + decol_vein * 0.65f);
  const float cool_env = detail::clamp01(flank_cool * 0.90f + rib_abd * 0.58f + inner_arm * 0.85f + back_w * 0.45f);
  const float rose_b = detail::clamp01(0.5f + 1.25f * (mac_n * 0.55f + med_n * 0.65f + mic_n * 0.35f)) * rosy_env * fair_w;
  const float cool_b = detail::clamp01(0.5f + 1.15f * (-mac_n * 0.58f + med_n * 0.55f - mic_n * 0.32f)) * cool_env * fair_w;
  const float gen_m = (mac_n * 0.46f + med_n * 0.48f + mic_n * 0.28f) * fair_w;
  float mul_r = 1.0f + 0.036f * rose_b - 0.030f * cool_b + 0.032f * gen_m;
  float mul_g = 1.0f + 0.008f * rose_b - 0.020f * cool_b + 0.015f * gen_m;
  float mul_b = 1.0f - 0.014f * rose_b + 0.019f * cool_b - 0.012f * gen_m;

  // Micro-pore cavity darkening (+/-4-7% on pore dimples with warm dermal depth + ridge lift)
  const float cav_d = 0.068f * fair_w * pore_cav, ridge_l = 0.016f * fair_w * (0.5f - pore_cav);
  mul_r *= (1.0f - cav_d * 0.86f + ridge_l); mul_g *= (1.0f - cav_d * 1.04f + ridge_l * 0.85f); mul_b *= (1.0f - cav_d * 1.14f + ridge_l * 0.70f);

  // 3. Delicate translucent subcutaneous veins (soft bluish-teal-green feathered paths)
  const float vwx = detail::fbm3(px * 8.8f + 1.1f, py * 10.6f - 2.4f, pz * 8.8f + 0.7f, 0x7A1B2CA1u, 2) - 0.5f;
  const float vwy = detail::fbm3(px * 8.8f - 3.2f, py * 10.6f + 2.6f, pz * 8.8f + 1.8f, 0x7A1B2CB7u, 2) - 0.5f;
  const float vf1 = detail::fbm3(px * 10.8f + vwx * 0.72f, py * 13.4f + vwy * 0.58f, pz * 10.8f + (vwx - vwy) * 0.45f, 0x7A1B2CCDu, 2);
  const float vf2 = detail::fbm3(px * 15.8f - vwy * 0.70f + 2.1f, py * 18.6f + vwx * 0.60f - 1.7f, pz * 15.8f + vwy * 0.42f + 1.3f, 0x7A1B2CE3u, 2);
  const float vein_raw = detail::clamp01(std::max(1.0f - detail::smoothstep01(0.020f, 0.072f, std::fabs(vf1 - 0.50f)),
                                                  (1.0f - detail::smoothstep01(0.016f, 0.056f, std::fabs(vf2 - 0.50f))) * 0.62f));
  const float vein_env = detail::clamp01(decol_vein * 0.90f + breast_vein * 0.64f + forearm_vein * 0.82f + inner_arm * 0.32f);
  const float vein_w = vein_raw * vein_env * (0.46f + 0.54f * detail::smoothstep01(0.26f, 0.76f, 0.50f + 0.85f * mac_n)) * fair_w * 0.45f;
  mul_r *= (1.0f - 0.105f * vein_w); mul_g *= (1.0f - 0.012f * vein_w); mul_b *= (1.0f + 0.046f * vein_w);

  alb_r = detail::clampf(alb_r * mul_r, 0.004f, 0.95f);
  alb_g = detail::clampf(alb_g * mul_g, 0.004f, 0.95f);
  alb_b = detail::clampf(alb_b * mul_b, 0.004f, 0.95f);

  // 4. Soft skin-sheen & roughness micro-variation (dewier sternum/shoulder cap, matte lower rib/back)
  const float dew_z = detail::clamp01(sternum_dew * 0.95f + shoulder_cap * 0.80f + deltoid_up * 0.62f) * fair_w;
  const float mat_z = detail::clamp01(rib_abd * 0.78f + back_w * 0.80f + flank_cool * 0.52f) * fair_w;
  const float seb_var = detail::clamp01(0.5f + 1.10f * (med_n * 0.58f + mac_n * 0.42f));
  const float dew = dew_z * (0.54f + 0.46f * seb_var), mat = mat_z * (0.54f + 0.46f * (1.0f - seb_var));
  rough = detail::clampf(rough - 0.088f * dew + 0.062f * mat + 0.036f * pore_cav * fair_w, 0.26f, 0.72f);
  spec_w = detail::clampf(spec_w + 0.105f * dew - 0.032f * mat - 0.045f * pore_cav * fair_w, 0.14f, 0.68f);
  cc_w = detail::clamp01(cc_w + 0.175f * dew * (1.0f - 0.72f * pore_cav));
  const float cc_r_tgt = 0.238f + 0.068f * mat + 0.045f * pore_cav;
  cc_r = detail::clampf(cc_r + (cc_r_tgt - cc_r) * detail::clamp01(dew + mat * 0.75f + pore_cav * 0.45f), 0.21f, 0.37f);
}

/// NAC atlas micro-relief & basilar AO (`u,v in [0.006..0.214]`). Exact 0.000 drift for >= 45y.
inline void apply_nac_atlas_texel_micro(float u, float v, bool is_male, float age_years, float& h, float& occ, float& sebum) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (is_male || !is_nac_uv(u, v)) return;
  const float x_mm = ((u - kNacUvCenterU) / kNacUvHalf) * kNacPatchRadiusMm;
  const float y_mm = ((v - kNacUvCenterV) / kNacUvHalf) * kNacPatchRadiusMm;
  const float r = std::hypot(x_mm, y_mm);
  if (r > 27.5f) return;
  const float ang = (r > 1e-4f) ? std::atan2(y_mm, x_mm) : 0.0f;
  const float yg = detail::smoothstep01(21.55f, 21.85f, age_years) * (1.0f - detail::smoothstep01(22.15f, 22.45f, age_years));
  const float age_g = detail::smoothstep01(55.0f, 92.0f, detail::clampf(age_years, 18.0f, 95.0f));
  if (yg <= 1e-4f) {
    if (r > 24.5f) return;
    const float r_edge = kNacAreolaRadiusMm * (1.0f + 0.032f * std::sin(ang * 3.0f + 0.7f) + 0.022f * std::cos(ang * 5.0f - 1.3f) + 0.014f * std::sin(ang * 9.0f + 2.0f));
    const float ar_w = 1.0f - detail::smoothstep01(r_edge - 3.0f, r_edge + 2.5f, r), np_w = 1.0f - detail::smoothstep01(3.9f, 5.8f, r);
    const float rug = std::sin(r * 4.8f + std::sin(ang * 7.0f) * 0.9f) * 0.55f + std::sin(ang * 24.0f + r * 2.1f) * 0.45f;
    const float sulc = std::exp(-std::pow((r - 5.45f) / 0.85f, 2.0f));
    float mont_g = 0.0f;
    for (const auto& tb : kNacMontgomeryTubercles) {
      const float dx = x_mm - tb.r_mm * std::cos(tb.ang_rad), dy = y_mm - tb.r_mm * std::sin(tb.ang_rad), d2 = (dx * dx + dy * dy) / (tb.rad_mm * tb.rad_mm);
      if (d2 < 5.0f) mont_g = std::max(mont_g, std::exp(-d2 * 1.45f));
    }
    h += (rug * 0.11f * ar_w * (1.0f - 0.5f * np_w) + mont_g * 0.22f * (1.0f - 0.16f * age_g) - sulc * 0.16f);
    occ *= (1.0f - 0.055f * ar_w * detail::clamp01(-rug) - 0.10f * sulc);
    sebum = detail::clamp01(sebum - 0.045f * ar_w + 0.065f * mont_g);
    return;
  }
  float mont_g = 0.0f, mont_ring = 0.0f;
  for (const auto& tb : kNacMontgomeryTubercles) {
    const float dx = x_mm - tb.r_mm * std::cos(tb.ang_rad), dy = y_mm - tb.r_mm * std::sin(tb.ang_rad), d2 = (dx * dx + dy * dy) / (tb.rad_mm * tb.rad_mm);
    if (d2 < 7.5f) {
      const float g = std::exp(-d2 * 1.50f);
      mont_g = std::max(mont_g, g);
      mont_ring = std::max(mont_ring, std::exp(-std::pow((std::sqrt(d2) - 1.22f) / 0.34f, 2.0f)) * (1.0f - 0.72f * g));
    }
  }
  const float r_edge = nac_areola_radius_mm_for_age(ang, age_years) +
                       detail::smoothstep01(8.0f, 20.0f, r) * (std::sin(ang * 4.0f + 0.4f) * 0.9f + std::cos(ang * 7.0f - 1.1f) * 0.6f);
  const float ar_w = 1.0f - detail::smoothstep01(r_edge - 4.2f, r_edge + 3.6f, r), np_w = 1.0f - detail::smoothstep01(3.8f, 5.7f, r);
  const float rug = std::sin(r * 4.8f + std::sin(ang * 7.0f) * 0.9f) * 0.52f + std::sin(ang * 22.0f + r * 2.2f + std::sin(r * 1.4f)) * 0.48f;
  const float r_n = kNacNippleRadiusMm * (1.0f + 0.022f * std::sin(ang * 3.0f - 0.5f) + 0.015f * std::cos(ang * 5.0f + 1.2f));
  const float sulc = std::exp(-std::pow((r - r_n * 1.16f) / 1.15f, 2.0f));
  const float lob = std::pow(0.5f + 0.5f * std::cos(ang * 5.0f + 0.6f + (r / std::max(1.0f, r_n)) * 1.4f), 1.8f) *
                    detail::smoothstep01(0.5f, 1.8f, r) * (1.0f - detail::smoothstep01(2.8f, 4.2f, r));
  const float tip_d = std::exp(-std::pow(r / (std::max(1.0f, r_n) * 0.26f), 2.0f));
  h += (rug * 0.14f * ar_w * (1.0f - 0.55f * np_w) + mont_g * 0.44f - mont_ring * 0.16f - sulc * 0.24f - lob * 0.14f - tip_d * 0.12f) * yg;
  occ *= (1.0f - (0.068f * ar_w * detail::clamp01(-rug + 0.25f) + 0.14f * mont_ring + 0.17f * sulc + 0.10f * lob) * yg);
  sebum = detail::clamp01(sebum - 0.040f * ar_w * yg + (0.145f * mont_g - 0.085f * mont_ring) * yg);
#else
  (void)u; (void)v; (void)is_male; (void)age_years; (void)h; (void)occ; (void)sebum;
#endif
}

/// Organic hyper-realistic NAC shading (`young_fair_w >= 0`: explicit Hannah gate; 0.0 gives
/// exact 0.000000 drift legacy NAC for 90y & all others; `< 0`: auto fallback).
inline void apply_nac_cpu_shading_micro(
    float u_uv, float v_uv, float px, float py, float pz, float nx_s, float ny_s, float nz_s, float mel, float is_male,
    float age_years, float ger_el, float young_fair_w, float& alb_r, float& alb_g, float& alb_b,
    float& rough, float& spec_w, float& cc_w, float& bn_x, float& bn_y, float& bn_z, float& mfp_r, float& mfp_g, float& mfp_b) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (!is_nac_uv(u_uv, v_uv)) return;
  const float rim_fw = (young_fair_w > 0.0f) ? detail::clamp01(young_fair_w) : 0.0f;
  if (ger_el <= 0.005f && rim_fw > 1e-4f) {
    const float fair_v = detail::clampf(1.05f - mel * 2.2f, 0.22f, 1.0f) * 0.64f * rim_fw;
    alb_r = detail::clampf(alb_r * detail::mixf(1.0f, 1.008f, fair_v), 0.004f, 0.95f);
    alb_g = detail::clampf(alb_g * detail::mixf(1.0f, 0.990f, fair_v), 0.004f, 0.95f);
    alb_b = detail::clampf(alb_b * detail::mixf(1.0f, 0.956f, fair_v), 0.004f, 0.95f);
  }
  if (is_male > 0.5f) return;
  const float x_mm = ((u_uv - kNacUvCenterU) / kNacUvHalf) * kNacPatchRadiusMm;
  const float y_mm = ((v_uv - kNacUvCenterV) / kNacUvHalf) * kNacPatchRadiusMm;
  const float r_mm = std::hypot(x_mm, y_mm);
  if (r_mm > 29.0f) return;
  const float ang = (r_mm > 1e-4f) ? std::atan2(y_mm, x_mm) : 0.0f;

  const float n_edge = detail::nac_fbm3(px * 120.0f + 1.3f, py * 120.0f + 2.7f, pz * 120.0f - 0.9f);
  const float n_stip = detail::nac_vnoise3(px * 420.0f - 2.1f, py * 420.0f + 4.3f, pz * 420.0f + 1.7f);
  const float n_fine = detail::nac_vnoise3(px * 960.0f + 5.2f, py * 960.0f - 1.4f, pz * 960.0f + 3.8f);
  const float n_crepe = detail::vnoise3(px * 1850.0f - 1.7f, py * 1850.0f + 2.9f, pz * 1850.0f - 3.4f, 0x51A7CA11u);
  const float yf_w = (young_fair_w >= 0.0f) ? detail::smoothstep01(0.25f, 0.85f, young_fair_w)
      : ((1.0f - detail::smoothstep01(0.075f, 0.115f, mel)) * (1.0f - detail::smoothstep01(0.06f, 0.32f, ger_el)) *
         (1.0f - detail::smoothstep01(36.0f, 52.0f, age_years)));
  const float mel_t = detail::smoothstep01(0.055f, 0.28f, mel);
  const float age_m = detail::smoothstep01(32.0f, 82.0f, detail::clampf(age_years, 18.0f, 95.0f));
  const float age_90 = detail::smoothstep01(55.0f, 92.0f, detail::clampf(age_years, 18.0f, 95.0f));
  const float r_n = 5.10f * (1.0f + 0.022f * std::sin(ang * 3.0f - 0.5f) + 0.015f * std::cos(ang * 5.0f + 1.2f));
  const float np_m = 1.0f - detail::smoothstep01(r_n * detail::mixf(0.72f, 0.70f, yf_w), r_n * detail::mixf(1.32f, 1.34f, yf_w), r_mm);
  const float sulc_m = std::exp(-std::pow((r_mm - r_n * detail::mixf(1.18f, 1.16f, yf_w)) / 1.10f, 2.0f));
  const float tip_dimp = std::exp(-std::pow((r_mm / std::max(1.0f, r_n)) / 0.26f, 2.0f)) * yf_w;
  const float lob_cr = std::pow(0.5f + 0.5f * std::cos(ang * 5.0f + 0.6f + (r_mm / r_n) * 1.4f + (n_edge - 0.5f) * 2.2f), 1.8f) *
                       detail::smoothstep01(detail::mixf(0.5f, 1.1f, yf_w), detail::mixf(1.8f, 2.0f, yf_w), r_mm) * (1.0f - detail::smoothstep01(2.8f, 4.1f, r_mm));

  const float r_leg = kNacAreolaRadiusMm * (1.0f + 0.028f * std::sin(ang * 3.0f + 0.7f) + 0.018f * std::cos(ang * 5.0f - 1.3f) + 0.010f * std::sin(ang * 9.0f + 2.0f)) + (n_edge - 0.5f) * 1.4f;
  const float r_edge = detail::mixf(r_leg, nac_areola_radius_mm_for_age(ang, age_years) + (n_edge - 0.5f) * 3.4f + (n_stip - 0.5f) * 1.6f, yf_w);
  const float ar_core = 1.0f - detail::smoothstep01(r_edge - detail::mixf(5.2f, 4.4f, yf_w), r_edge + detail::mixf(3.8f, 4.6f, yf_w), r_mm);
  const float ar_dense = 1.0f - detail::smoothstep01(0.28f, 1.12f, detail::clamp01(r_mm / std::max(4.0f, r_edge)));
  const float halo_b = (1.0f - detail::smoothstep01(r_edge - 2.6f, r_edge + detail::mixf(4.8f, 5.8f, yf_w), r_mm)) * detail::smoothstep01(r_edge - 5.8f, r_edge - 1.0f, r_mm);
  const float stip = detail::smoothstep01(0.34f - 0.06f * yf_w, 0.78f, n_edge * 0.55f + n_stip * 0.45f) * halo_b * detail::mixf(0.22f, 0.30f, yf_w);
  const float ar_m = detail::clamp01(ar_core * detail::mixf(1.0f, 0.52f + 0.48f * ar_dense, yf_w) + stip) * (1.0f - detail::smoothstep01(23.5f - 2.0f * yf_w, 28.5f - 1.3f * yf_w, r_mm));

  float mont_w = 0.0f, mont_ring = 0.0f, dmx = 0.0f, dmy = 0.0f;
  for (const auto& tb : kNacMontgomeryTubercles) {
    const float dx = x_mm - tb.r_mm * std::cos(tb.ang_rad), dy = y_mm - tb.r_mm * std::sin(tb.ang_rad);
    const float inv_r2 = 1.0f / (tb.rad_mm * tb.rad_mm), d2 = (dx * dx + dy * dy) * inv_r2;
    if (d2 < detail::mixf(5.5f, 7.5f, yf_w)) {
      const float g = std::exp(-d2 * detail::mixf(1.25f, 1.55f, yf_w));
      const float ring = std::exp(-std::pow((std::sqrt(d2) - 1.18f) / 0.34f, 2.0f)) * (1.0f - 0.72f * g) * yf_w;
      mont_w = std::max(mont_w, g); mont_ring = std::max(mont_ring, ring);
      const float sl = g * 2.9f - ring * 2.4f;
      dmx += dx * inv_r2 * sl; dmy += dy * inv_r2 * sl;
    }
  }
  const float nac_w = detail::clamp01(std::max(ar_m, np_m));
  if (nac_w <= 1e-4f) return;

  // Organic pale dusty rose-taupe / Fitzpatrick II shade blended with legacy on non-Hannah (yf_w == 0)
  const float inner_k = detail::smoothstep01(0.36f, 0.96f, ar_dense) * (1.0f - 0.45f * np_m);
  const float ar_s = detail::mixf(1.0f, 0.95f, age_m * 0.55f), np_s = detail::mixf(1.0f, 0.98f, age_m * 0.55f);
  const float ar_r = detail::mixf(detail::mixf(0.77f, 0.50f, mel_t), detail::mixf(detail::mixf(0.83f, 0.56f, mel_t), detail::mixf(0.73f, 0.48f, mel_t), inner_k), yf_w) * ar_s;
  const float ar_g = detail::mixf(detail::mixf(0.50f, 0.36f, mel_t), detail::mixf(detail::mixf(0.62f, 0.43f, mel_t), detail::mixf(0.50f, 0.34f, mel_t), inner_k), yf_w) * np_s;
  const float ar_b = detail::mixf(detail::mixf(0.52f, 0.33f, mel_t), detail::mixf(detail::mixf(0.59f, 0.40f, mel_t), detail::mixf(0.49f, 0.32f, mel_t), inner_k), yf_w);
  const float np_r = detail::mixf(detail::mixf(0.66f, 0.41f, mel_t), 0.70f, yf_w) * detail::mixf(1.0f, 0.95f, age_m * 0.55f);
  const float np_g = detail::mixf(detail::mixf(0.38f, 0.28f, mel_t), detail::mixf(0.46f, 0.30f, mel_t), yf_w) * np_s;
  const float np_b = detail::mixf(detail::mixf(0.40f, 0.26f, mel_t), detail::mixf(0.45f, 0.28f, mel_t), yf_w);
  float mr = detail::mixf(ar_r, np_r, np_m), mg = detail::mixf(ar_g, np_g, np_m), mb = detail::mixf(ar_b, np_b, np_m);
  mr = detail::mixf(mr, 0.86f, 0.30f * age_90); mg = detail::mixf(mg, 0.72f, 0.40f * age_90); mb = detail::mixf(mb, 0.69f, 0.36f * age_90);
  const float nac_w_eff = nac_w * (1.0f - 0.24f * age_90);
  const float rad_wave = (0.5f + 0.5f * std::sin(ang * 17.0f + n_edge * 4.2f + r_mm * 1.15f)) * yf_w;
  const float ar_tex = 1.0f + (n_edge - 0.5f) * (0.07f + 0.05f * yf_w) + (n_fine - 0.5f) * (0.04f + 0.015f * yf_w) +
                        (n_stip - 0.5f) * (0.08f * yf_w) + (rad_wave - 0.25f * yf_w) * 0.065f * ar_m * (1.0f - 0.65f * np_m);
  const float leg_tb_r = detail::mixf(1.0f, ar_r, 0.72f), leg_tb_g = detail::mixf(1.0f, ar_g, 0.72f), leg_tb_b = detail::mixf(1.0f, ar_b, 0.72f);
  const float tb_w = mont_w * (0.20f + 0.34f * yf_w);
  mr = detail::mixf(mr, detail::mixf(leg_tb_r, 0.96f, yf_w), detail::clamp01(tb_w)) * ar_tex;
  mg = detail::mixf(mg, detail::mixf(leg_tb_g, 0.85f, yf_w), detail::clamp01(tb_w)) * ar_tex;
  mb = detail::mixf(mb, detail::mixf(leg_tb_b, 0.77f, yf_w), detail::clamp01(tb_w)) * ar_tex;
  const float shadow_k = 1.0f - yf_w * (0.12f * mont_ring + 0.085f * tip_dimp + 0.12f * sulc_m + 0.038f * lob_cr) -
                         (1.0f - yf_w) * (0.045f * sulc_m + 0.055f * lob_cr);
  mr *= shadow_k; mg *= shadow_k * (1.0f + 0.008f * yf_w * tip_dimp); mb *= shadow_k * (1.0f + 0.018f * yf_w * tip_dimp);

  alb_r = detail::clampf(alb_r * detail::mixf(1.0f, mr, nac_w_eff), 0.004f, 0.95f);
  alb_g = detail::clampf(alb_g * detail::mixf(1.0f, mg, nac_w_eff), 0.004f, 0.95f);
  alb_b = detail::clampf(alb_b * detail::mixf(1.0f, mb, nac_w_eff), 0.004f, 0.95f);

  rough = detail::clampf(rough + 0.062f * ar_m + 0.028f * np_m - 0.022f * mont_w + yf_w * (0.010f * ar_m + 0.050f * mont_ring + 0.055f * sulc_m), 0.24f, 0.78f);
  spec_w = detail::clampf(spec_w * (1.0f - 0.12f * ar_m + 0.06f * mont_w + yf_w * (-0.02f * ar_m + 0.14f * mont_w - 0.15f * mont_ring - 0.12f * sulc_m)), 0.10f, 0.88f);
  cc_w = detail::clampf(cc_w * (1.0f - 0.22f * ar_m + yf_w * (-0.04f * ar_m + 0.30f * mont_w)), 0.0f, 0.85f);
  mfp_r *= detail::mixf(1.0f, 0.94f, nac_w); mfp_g *= detail::mixf(1.0f, detail::mixf(0.80f, 0.78f, yf_w), nac_w); mfp_b *= detail::mixf(1.0f, detail::mixf(0.80f, 0.78f, yf_w), nac_w);

  float tx = 1.0f, ty = 0.0f, tz = 0.0f;
  const float tl = std::hypot(nz_s, nx_s);
  if (tl > 1e-3f) { tx = nz_s / tl; tz = -nx_s / tl; }
  const float btx = ny_s * tz - nz_s * ty, bty = nz_s * tx - nx_s * tz, btz = nx_s * ty - ny_s * tx;
  const float rug_w = (n_edge - 0.5f) * 4.2f;
  const float rug_g = std::cos(r_mm * 6.2f + rug_w * 7.0f + 0.95f * std::sin(ang * 5.0f + r_mm * 1.9f)) *
                     ar_m * (1.0f - 0.65f * np_m) * detail::mixf(0.045f, 0.038f, yf_w);
  const float crepe_r = ((n_crepe - 0.5f) * 0.095f + (n_fine - 0.5f) * 0.065f + (n_stip - 0.5f) * 0.060f * ar_m) * ar_m * (1.0f - 0.55f * np_m) * yf_w;
  const float sulc_g = (r_mm - r_n * 1.16f) / 1.15f * sulc_m * 0.16f * yf_w;
  const float gx = dmx * detail::mixf(0.08f, 0.16f, yf_w) + std::cos(ang) * (rug_g + sulc_g) + crepe_r + (1.0f - yf_w) * (n_fine - 0.5f) * 0.036f * ar_m;
  const float gy = dmy * detail::mixf(0.08f, 0.16f, yf_w) + std::sin(ang) * (rug_g + sulc_g) + crepe_r * 0.85f + (1.0f - yf_w) * (n_stip - 0.5f) * 0.036f * ar_m;
  const float ox = bn_x + tx * gx + btx * gy, oy = bn_y + ty * gx + bty * gy, oz = bn_z + tz * gx + btz * gy;
  const float ol = std::sqrt(std::max(1e-12f, ox * ox + oy * oy + oz * oz)); bn_x = ox / ol; bn_y = oy / ol; bn_z = oz / ol;
#else
  (void)u_uv; (void)v_uv; (void)px; (void)py; (void)pz; (void)nx_s; (void)ny_s; (void)nz_s;
  (void)mel; (void)is_male; (void)age_years; (void)ger_el; (void)young_fair_w;
  (void)alb_r; (void)alb_g; (void)alb_b; (void)rough; (void)spec_w; (void)cc_w;
  (void)bn_x; (void)bn_y; (void)bn_z; (void)mfp_r; (void)mfp_g; (void)mfp_b;
#endif
}

}  // namespace bs::render::hannah_body_skin_micro
