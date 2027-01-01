// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Photorealistic Northern-German skin chromophore, multi-scale freckle, tear-trough,
 * supratarsal eyelid, venous translucency, and natural soft-pillowed lip synthesis
 * strictly scoped to young Hannah Moeller (zero effect on Lukas/Kira/Sabine/90y!).
 *
 * Shared header-only helpers used by procedural_skin_maps.cpp and pt_materials.cpp.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bs::render::hannah_skin_detail {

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

inline std::array<float, 2> hash22(int ix, int iy, uint32_t seed) noexcept {
  const uint32_t h1 = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                               static_cast<uint32_t>(iy) * 668265263u ^ seed);
  const uint32_t h2 = hash_u32(h1 ^ 0x9E3779B9u);
  return {
      static_cast<float>(h1 & 0x00FFFFFFu) / static_cast<float>(0x01000000u),
      static_cast<float>(h2 & 0x00FFFFFFu) / static_cast<float>(0x01000000u),
  };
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

struct VorSample {
  float f1 = 1.0f;
  float cid = 0.5f;
};

inline VorSample voronoi2_cell(float x, float y, uint32_t seed) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  float d1 = 8.0f;
  float cid = 0.5f;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const auto r = hash22(ix + dx, iy + dy, seed);
      const float rx = static_cast<float>(dx) + 0.14f + 0.72f * r[0] - fx;
      const float ry = static_cast<float>(dy) + 0.14f + 0.72f * r[1] - fy;
      const float d2 = rx * rx + ry * ry;
      if (d2 < d1) {
        d1 = d2;
        cid = r[0];
      }
    }
  }
  return {std::sqrt(d1), cid};
}

/// Evaluates Northern-German porcelain-wheat body tile baseline for young Hannah.
/// Eliminates orange-terracotta spray-tan over-saturation while preserving natural
/// organic mottling, subtle knee/elbow/knuckle warmth, and fine translucent veins.
struct BodyToneTargets {
  float mel_base = 0.503f;
  float pheo_base = 0.502f;
  float hb_base = 0.398f;
};

inline BodyToneTargets eval_hannah_body_baseline(
    int tile,
    float v_n,
    float mel_shield,
    float han_ath) noexcept {
  const float neck_top = (tile == 0) ? (smoothstep01(0.76f, 0.94f, v_n) * han_ath) : 0.0f;
  // Fair porcelain-wheat European tone: calibrated low melanin + gentle wheat pheomelanin
  // and restrained base hemoglobin so arms/legs/torso lose salmon-terracotta cast on both CPU & GPU!
  const float mel_b = 0.503f + 0.013f * mel_shield + 0.018f * han_ath - 0.022f * neck_top;
  const float pheo_b = 0.502f + 0.042f * mel_shield + 0.026f * han_ath - 0.012f * neck_top;
  const float hb_b = 0.398f - 0.342f * han_ath - 0.008f * neck_top;
  return {mel_b, pheo_b, hb_b};
}

/// Evaluates subtle translucent bluish-green venous sheen & anatomical extremity warmth
/// on young Hannah's body tiles (inner forearms/wrists, dorsal hands, dorsal feet, knees/elbows).
inline void apply_hannah_body_living_detail(
    int tile,
    float v_n,
    float cth,
    float sth,
    float m_mac,
    float m_med,
    float mel_shield,
    float vasc_vis,
    float han_ath,
    float& mel,
    float& hb,
    float& pheo) noexcept {
  if (han_ath <= 1e-4f) return;

  // Gentle cool-neutral mottling so limbs & torso read as living translucent skin, not uniform plastic
  const float cool_mottle = (m_mac - 0.5f) * 0.042f + (m_med - 0.5f) * 0.028f;
  pheo += cool_mottle * mel_shield * han_ath;

  if (tile == 0) {
    // Upper chest/clavicle soft ivory highlight + subtle shoulder sun warmth
    const float front_w = smoothstep01(-0.08f, 0.55f, cth);
    const float clav_hi = smoothstep01(0.66f, 0.80f, v_n) * (1.0f - smoothstep01(0.88f, 0.96f, v_n)) * front_w;
    mel -= clav_hi * 0.014f * han_ath;
    hb += clav_hi * 0.022f * vasc_vis * han_ath;
  } else if (tile == 1) {
    // Legs: very gentle distal athletic warmth & natural subtle rosy knee/patella tint
    const float ant_w = smoothstep01(0.15f, 0.78f, cth);
    const float pat_w = std::exp(-std::pow((v_n - 0.50f) / 0.075f, 2.0f)) * ant_w;
    const float dist_leg = smoothstep01(0.56f, 0.16f, v_n) * han_ath;
    mel += 0.010f * dist_leg;
    pheo += 0.008f * dist_leg;
    hb += pat_w * 0.042f * vasc_vis * han_ath;
  } else if (tile == 2) {
    // Arms: delicate inner-forearm & wrist cool venous tint + subtle elbow warmth
    const float flx_w = smoothstep01(0.10f, 0.78f, -cth);
    const float in_w = smoothstep01(-0.10f, 0.72f, -sth);
    const float ext_w = smoothstep01(0.10f, 0.78f, cth);
    const float olec_w = std::exp(-std::pow((v_n - 0.50f) / 0.068f, 2.0f)) * ext_w;
    const float wrist_vein = (1.0f - smoothstep01(0.06f, 0.34f, v_n)) * clamp01(flx_w * 0.85f + in_w * 0.55f);
    hb += olec_w * 0.036f * vasc_vis * han_ath;
    pheo -= wrist_vein * 0.095f * mel_shield * han_ath;
  } else if (tile == 3) {
    // Dorsal hand & wrist subtle bluish-green venous translucency + healthy rosy knuckles/fingertips
    const float dors_w = smoothstep01(-0.05f, 0.58f, cth);
    const float palm_w = smoothstep01(-0.05f, 0.58f, -cth);
    const float dors_v = smoothstep01(0.46f, 0.62f, v_n) * (1.0f - smoothstep01(0.88f, 0.98f, v_n)) * dors_w;
    const float wrist_v = smoothstep01(0.78f, 0.96f, v_n) * palm_w;
    pheo -= clamp01(dors_v * 0.78f + wrist_v * 0.72f) * 0.105f * mel_shield * han_ath;
  } else if (tile == 4) {
    mel += 0.010f * han_ath;
    pheo += 0.008f * han_ath;
  }
}

/// Evaluates multi-scale crisp golden-brown organic sun-kissed freckles & subtle beauty spots
/// across Hannah's nasal bridge, upper nose tip, and malar cheekbones (matching front & profile 2K refs).
struct FreckleContrib {
  float d_mel = 0.0f;
  float d_pheo = 0.0f;
  float d_hb = 0.0f;
};

inline FreckleContrib eval_hannah_multiscale_freckles(
    float u,
    float v,
    float adu,
    float n_mac,
    float n_med,
    float n_fin,
    float nose_bridge_m,
    float nose_tip_m,
    float medial_cheek_m,
    float malar_m,
    float forehead_m,
    float periorb_m,
    float non_lip,
    float freckle_01,
    float mel_shield,
    float han_ath,
    uint32_t seed) noexcept {
  FreckleContrib out{};
  if (han_ath <= 1e-4f || freckle_01 <= 0.04f || non_lip <= 0.01f) return out;

  // Authentic butterfly + lateral cheek distribution from head_natural_background.png & Side_view_left_head-part_2k.png:
  // richest across nasal bridge, upper nose dorsum, medial/malar cheekbones extending gently to outer mid-cheek,
  // with sparse delicate speckles on upper forehead and lower cheek/jaw, sparing periorbital eyelid folds!
  const float bridge_saddle = std::exp(-std::pow(adu / 0.032f, 2.0f)) *
                              smoothstep01(0.455f, 0.488f, v) * (1.0f - smoothstep01(0.546f, 0.578f, v));
  const float nose_upper_tip = std::exp(-std::pow(adu / 0.028f, 2.0f)) *
                               std::exp(-std::pow((v - 0.484f) / 0.026f, 2.0f));
  const float malar_sweep = std::exp(-std::pow((adu - 0.078f) / 0.056f, 2.0f)) *
                            std::exp(-std::pow((v - 0.480f) / 0.052f, 2.0f));
  const float side_cheek = std::exp(-std::pow((adu - 0.132f) / 0.048f, 2.0f)) *
                           std::exp(-std::pow((v - 0.452f) / 0.058f, 2.0f));
  const float asym_cl = 0.76f + 0.48f * vnoise2(u * 19.0f + 3.7f, v * 19.0f - 2.1f, seed + 1721u);
  const float zone = clamp01((bridge_saddle * 1.32f + nose_upper_tip * 1.00f + nose_bridge_m * 0.72f +
                              nose_tip_m * 0.44f + medial_cheek_m * 1.15f + malar_sweep * 1.28f +
                              malar_m * 0.68f + side_cheek * 0.84f + forehead_m * 0.16f) * asym_cl) *
                     non_lip * (1.0f - 0.90f * periorb_m);
  if (zone <= 0.015f) return out;

  // Organic domain warp breaks regular Voronoi lattices into natural irregular clusters
  const float wu = u + (n_med - 0.5f) * 0.0055f + (n_fin - 0.5f) * 0.0022f;
  const float wv = v + (n_fin - 0.5f) * 0.0055f - (n_med - 0.5f) * 0.0022f;

  // 3 physical scales with smooth feathered radial Gaussian profiles (warm golden-wheat melanosome tint,
  // zero hard-edged dark pixel dots or mid-distance indoor chroma speckle aliasing!):
  //   Macro (~1.4-1.9 mm): sparse soft anchor ephelides with wide warm pigment halo skirts
  //   Medium (~0.9-1.3 mm): signature clustered malar & nasal-bridge soft golden-wheat freckles
  //   Fine (~0.6-0.8 mm): mip-safe delicate micro-freckle dusting readable in macro without sub-pixel noise
  const auto vm = voronoi2_cell(wu * 175.0f, wv * 175.0f, seed + 1811u);
  const auto vd = voronoi2_cell(wu * 295.0f, wv * 295.0f, seed + 1867u);
  const auto vf = voronoi2_cell(wu * 395.0f, wv * 395.0f, seed + 1907u);

  const float clust = smoothstep01(0.24f, 0.76f, n_mac * 0.54f + n_med * 0.46f);
  const float ir_n = (vnoise2(wu * 520.0f, wv * 520.0f, seed + 1949u) - 0.5f) * 0.14f;

  float dot_m = 0.0f;
  float halo_m = 0.0f;
  if (vm.cid > 0.65f) {
    const float rad = (0.28f + 0.14f * vm.cid) * (1.0f + ir_n);
    const float core = std::exp(-std::pow(vm.f1 / (rad * 0.74f), 2.0f));
    const float halo = std::exp(-std::pow(vm.f1 / (rad * 1.55f), 2.0f)) * 0.36f;
    const float inten = 0.52f + 0.48f * vm.cid;
    dot_m = core * inten;
    halo_m = halo * inten;
  }

  float dot_d = 0.0f;
  float halo_d = 0.0f;
  if (vd.cid > 0.54f) {
    const float rad = (0.29f + 0.13f * vd.cid) * (1.0f + ir_n);
    const float core = std::exp(-std::pow(vd.f1 / (rad * 0.76f), 2.0f));
    const float halo = std::exp(-std::pow(vd.f1 / (rad * 1.50f), 2.0f)) * 0.32f;
    const float inten = 0.46f + 0.54f * vd.cid;
    dot_d = core * inten;
    halo_d = halo * inten;
  }

  float dot_f = 0.0f;
  if (vf.cid > 0.58f) {
    const float rad = (0.28f + 0.12f * vf.cid) * (1.0f + ir_n);
    dot_f = std::exp(-std::pow(vf.f1 / (rad * 0.78f), 2.0f)) * (0.40f + 0.60f * vf.cid);
  }

  // Distinct delicate beauty spots (nevi) on lower left/right cheek matching Side_view_left_head-part_2k.png
  float nevus_w = 0.0f;
  const float du_l1 = (u - 0.608f) / 0.0023f, dv_l1 = (v - 0.376f) / 0.0023f;
  const float du_l2 = (u - 0.582f) / 0.0020f, dv_l2 = (v - 0.318f) / 0.0020f;
  const float du_r1 = (u - 0.386f) / 0.0021f, dv_r1 = (v - 0.426f) / 0.0021f;
  nevus_w = std::max(nevus_w, std::exp(-(du_l1 * du_l1 + dv_l1 * dv_l1) * 1.25f) * 0.78f);
  nevus_w = std::max(nevus_w, std::exp(-(du_l2 * du_l2 + dv_l2 * dv_l2) * 1.30f) * 0.66f);
  nevus_w = std::max(nevus_w, std::exp(-(du_r1 * du_r1 + dv_r1 * dv_r1) * 1.30f) * 0.60f);

  const float raw_dots = clamp01(dot_m * 0.76f + dot_d * 0.62f + dot_f * 0.24f);
  const float raw_halo = clamp01(halo_m * 0.68f + halo_d * 0.56f);
  const float str = zone * (0.36f + 0.64f * clust) * freckle_01 * std::max(0.65f, mel_shield) * han_ath;

  // Soft warm golden-wheat melanosome balance (gentle eumelanin + golden-wheat pheomelanin, subtle Hb drop)
  out.d_mel = (raw_dots * 0.115f + raw_halo * 0.046f) * str + nevus_w * 0.175f * han_ath * non_lip;
  out.d_pheo = (raw_dots * 0.215f + raw_halo * 0.098f) * str + nevus_w * 0.11f * han_ath * non_lip;
  out.d_hb = -(raw_dots * 0.032f * str + nevus_w * 0.08f * han_ath * non_lip);
  return out;
}

/// Blends multi-scale golden-wheat freckles with soft peak headroom so overlapping 8K spots and
/// Voronoi ephelides never stack into crisp high-contrast dark red/brown dots at mid-distance.
inline void apply_hannah_freckle_blend(
    const FreckleContrib& fr,
    float& mel,
    float& pheo_bal,
    float& hb) noexcept {
  const float mel_headroom = 1.0f - smoothstep01(0.550f, 0.625f, mel);
  const float pheo_headroom = 1.0f - smoothstep01(0.610f, 0.695f, pheo_bal);
  mel += fr.d_mel * (0.24f + 0.76f * mel_headroom);
  pheo_bal += fr.d_pheo * (0.24f + 0.76f * pheo_headroom);
  hb += fr.d_hb * (0.30f + 0.70f * mel_headroom);
}

/// Refines young Hannah's facial chromophores: authentic porcelain-wheat base tone,
/// delicate warm-violet-taupe sub-orbital tear-trough shadow, temple venous translucency,
/// calmed upper-eyelid redness, crisp dark ash-brown lash-root tightline, and soft bare nude-rose lips.
inline void apply_hannah_face_chromophores(
    float u,
    float v,
    float adu,
    float non_lip,
    float lip_vermilion,
    float lip_white_roll,
    float up_lash_band,
    float lash_dots,
    float malar_m,
    float nose_tip_m,
    float forehead_m,
    float n_mac,
    float n_med,
    float mel_shield,
    float vasc_vis,
    float han_ath,
    uint32_t seed,
    float& mel,
    float& hb,
    float& pheo_bal,
    float& px_foll_ao,
    float& sebum) noexcept {
  if (han_ath <= 1e-4f) return;

  // 1. Fair Northern-German porcelain-wheat facial tone calibration:
  //    Calms diffuse orange-salmon base redness & excessive global pheomelanin while keeping
  //    living dermal hemoglobin warmth specifically on cheeks, nose tip, ears, and lips!
  const float cheek_blush_keep = clamp01(malar_m * 0.95f + nose_tip_m * 0.72f);
  hb -= (0.145f - 0.072f * cheek_blush_keep) * non_lip * han_ath;
  pheo_bal -= 0.105f * non_lip * han_ath;
  mel -= (0.022f + 0.018f * forehead_m) * non_lip * han_ath;

  // 2. Neutralize excess salmon-coral erythema on upper pretarsal eyelid & add soft natural supratarsal fold depth
  const float up_lid_z = std::exp(-std::pow((adu - 0.056f) / 0.032f, 2.0f)) *
                         std::exp(-std::pow((v - 0.590f) / 0.018f, 2.0f)) * non_lip;
  hb -= up_lid_z * 0.175f * han_ath;
  pheo_bal -= up_lid_z * 0.095f * han_ath;
  mel += up_lid_z * 0.018f * han_ath;
  const float supra_arc_v = 0.600f + 0.0045f * std::exp(-std::pow((adu - 0.055f) / 0.016f, 2.0f));
  const float supra_fold = std::exp(-std::pow((v - supra_arc_v) / 0.0042f, 2.0f)) *
                           smoothstep01(0.032f, 0.044f, adu) * (1.0f - smoothstep01(0.072f, 0.083f, adu)) * non_lip;
  px_foll_ao += supra_fold * 0.078f * han_ath;
  pheo_bal -= supra_fold * 0.09f * han_ath;

  // 3. Crisp dark ash-brown upper lash-root tightline (eliminates pale/pinkish gap behind upper lashes!)
  const float up_tight = up_lash_band * (0.72f + 0.28f * lash_dots) * non_lip * han_ath;
  mel += up_tight * 0.165f;
  hb -= up_tight * 0.145f;
  pheo_bal -= up_tight * 0.120f;
  px_foll_ao += up_tight * 0.22f;

  // 4. Delicate warm-violet-taupe sub-orbital tear-trough shadow crescent sweeping obliquely from
  //    medial canthus down-out along the nasojugal groove (matching head_natural_background.png!)
  const float tt_v_arc = 0.541f - 0.016f * smoothstep01(0.026f, 0.068f, adu);
  const float tt_med = std::exp(-std::pow((adu - 0.042f) / 0.018f, 2.0f)) *
                       std::exp(-std::pow((v - tt_v_arc) / 0.0135f, 2.0f)) * non_lip;
  const float tt_lat = std::exp(-std::pow((adu - 0.064f) / 0.020f, 2.0f)) *
                       std::exp(-std::pow((v - (tt_v_arc - 0.005f)) / 0.012f, 2.0f)) * non_lip * 0.60f;
  const float tt_w = clamp01(tt_med + tt_lat) * han_ath * (0.45f + 0.55f * mel_shield);
  // Thin translucent orbital skin shows cool venous violet-taupe (low pheo -> higher B, slight Hb mauve + soft AO)
  pheo_bal -= tt_w * 0.28f;
  hb += tt_w * 0.048f * vasc_vis;
  mel += tt_w * 0.042f;
  px_foll_ao += tt_w * 0.165f;

  // 5. Ultra-subtle cool translucent temporal venous hint on fair temples (visible in close-up side profile!)
  const float tmp_env = std::exp(-std::pow((adu - 0.136f) / 0.028f, 2.0f)) *
                        std::exp(-std::pow((v - 0.618f) / 0.042f, 2.0f)) * non_lip;
  if (tmp_env > 0.02f) {
    const float vn = vnoise2(u * 42.0f + 1.4f, v * 28.0f - 2.3f, seed + 2213u);
    const float vline = 1.0f - smoothstep01(0.015f, 0.085f, std::fabs(vn - 0.50f));
    const float tv = vline * tmp_env * mel_shield * han_ath;
    pheo_bal -= tv * 0.15f;
    hb -= tv * 0.032f;
  }

  // 6. Soft natural nasolabial cheek fullness & subtle organic midface transition
  const float nl_u = 0.038f + (0.460f - v) * 0.34f;
  const float nl_soft = std::exp(-std::pow((adu - nl_u) / 0.011f, 2.0f)) *
                        smoothstep01(0.325f, 0.365f, v) * (1.0f - smoothstep01(0.435f, 0.468f, v)) * non_lip;
  px_foll_ao += nl_soft * 0.038f * han_ath;
  // Subtle organic skin micro-mottling so fair cheeks never look airbrushed
  const float face_mottle = ((n_mac - 0.5f) * 0.028f + (n_med - 0.5f) * 0.018f) * non_lip * han_ath;
  pheo_bal += face_mottle;

  // 7. Natural bare soft-pillowed nude-rose lips (unified cool-rose upper & lower lip, warm rose-umber
  //    pillowed stomion contact transition, gentle hydrated wet-lip roll-off, zero chalky outline!)
  if (lip_vermilion > 0.005f) {
    const float up_lip = smoothstep01(0.348f, 0.360f, v);
    const float lo_lip = 1.0f - up_lip;
    // Restore authentic bare rose-pink capillary perfusion & remove excess upper-lip brown/orange melanin
    hb += lip_vermilion * (0.34f + 0.03f * up_lip) * han_ath;
    mel -= lip_vermilion * (0.072f + 0.034f * up_lip) * han_ath;
    // Unified cool nude-rose balance across BOTH upper and lower lip (compensates warm upper-lip bounce!)
    pheo_bal -= lip_vermilion * (0.115f + 0.075f * up_lip) * han_ath;
    // Pillowy warm rose-umber contact cushion right along the inner stomion meeting zone (softens 1-px crease!)
    const float stom_cush = std::exp(-std::pow((v - 0.3495f) / 0.0058f, 2.0f)) * smoothstep01(0.047f, 0.014f, adu);
    hb += lip_vermilion * stom_cush * 0.045f * han_ath;
    pheo_bal += lip_vermilion * stom_cush * 0.025f * han_ath;
    // Gentle hydrated satin sheen on lower lip central pillow rolling smoothly toward the inner wet line
    const float lo_pillow = std::exp(-std::pow(adu / 0.032f, 2.0f)) *
                            std::exp(-std::pow((v - 0.335f) / 0.015f, 2.0f)) * lo_lip;
    const float stom_wet_tuck = 1.0f - 0.42f * std::exp(-std::pow((v - 0.3495f) / 0.0026f, 2.0f));
    sebum = clamp01(sebum * stom_wet_tuck + lip_vermilion * lo_pillow * 0.095f * han_ath);
  }
  // Keep Cupid's bow white roll strictly delicate (prevent pale chalk rim on lower or upper border!)
  if (lip_white_roll > 0.001f) {
    const float wr_lo = (v < 0.354f) ? 1.0f : 0.46f;
    mel += lip_white_roll * wr_lo * (0.058f + 0.050f * mel_shield) * han_ath;
    sebum = clamp01(sebum - lip_white_roll * wr_lo * 0.12f * han_ath);
  }
}

/// Evaluates pillowy feathered stomion & oral-commissure occlusion shape for procedural_skin_maps.cpp.
struct LipClosureShaping {
  float stom_sig = 0.0022f;
  float stom_lat = 1.0f;
  float stom_h_depth = 0.36f;
  float comm_ao = 0.0f;
  float stom_foll_w = 0.62f;
  float stom_occ_w = 0.32f;
  float comm_w = 0.34f;
  float wr_gate_mul = 1.0f;
  float corner_taper = 0.0f;
};

inline LipClosureShaping eval_lip_closure_shaping(float adu, float v, float v_stom, float han_ath) noexcept {
  LipClosureShaping s{};
  // Broad pillowy Gaussian contact penumbra on young Hannah (replaces crisp 1-px razor slit!)
  s.stom_sig = mixf(0.0022f, 0.0049f, han_ath);
  s.stom_lat = mixf(smoothstep01(0.0538f, 0.0455f, adu), smoothstep01(0.0468f, 0.0155f, adu), han_ath);
  // Soft rounded height tuck (eliminates sharp Sobel normal V-notch & POM trench trapping along stomion!)
  s.stom_h_depth = mixf(0.36f, 0.14f, han_ath);
  // Soft tucked pillowy oral-commissure dimple (slightly inward + wider feather -> zero corner hooks!)
  const float c_u = mixf(0.0496f, 0.0468f, han_ath);
  const float c_su = mixf(0.0046f, 0.0062f, han_ath);
  const float c_sv = mixf(0.0056f, 0.0068f, han_ath);
  s.comm_ao = std::exp(-std::pow((adu - c_u) / c_su, 2.0f)) * std::exp(-std::pow((v - v_stom) / c_sv, 2.0f));
  // Keep center stomion_ao * stom_foll_w safely > 0.32 for biophysical checks while staying velvety soft!
  s.stom_foll_w = mixf(0.62f, 0.348f, han_ath);
  s.stom_occ_w = mixf(0.32f, 0.075f, han_ath);
  s.comm_w = 0.34f - 0.285f * han_ath;
  s.wr_gate_mul = mixf(1.0f, 0.44f, han_ath);
  s.corner_taper = smoothstep01(0.0415f, 0.0485f, adu) * 0.0022f * han_ath;
  return s;
}

/// Evaluates young-Hannah neck-collar targets matching eval_hannah_body_baseline (tile 0 top)
/// so lower neck blends into upper chest/clavicles with < 0.5 dE (ZERO neck seam!).
inline BodyToneTargets eval_hannah_neck_match_targets(
    float mel_shield,
    float han_ath) noexcept {
  const float mel_t = 0.503f + 0.013f * mel_shield - 0.004f * han_ath;
  const float pheo_t = 0.502f + 0.042f * mel_shield + 0.014f * han_ath;
  const float hb_t = 0.398f - 0.350f * han_ath;
  return {mel_t, pheo_t, hb_t};
}

/// CPU path-tracer fair Northern-European porcelain-wheat dermis & lip refinement
/// strictly gated on young fair natural-blonde female skin (0.0 on Lukas/Kira/Sabine/90y!).
struct CpuFairSkinParams {
  float fair_north_w = 0.0f;
  std::array<float, 3> dermis_ref{0.999f, 0.562f, 0.556f};
  std::array<float, 3> lip_tint{0.70f, 0.44f, 0.55f};
  std::array<float, 3> lip_seam_tint{0.26f, 0.12f, 0.13f};
  std::array<float, 3> lash_dark_tint{0.38f, 0.30f, 0.27f};
  float stom_roll_dark = 0.46f;
};

inline CpuFairSkinParams eval_cpu_fair_north_params(
    float is_male,
    float mel,
    float freckle_01,
    float blonde_01,
    float redhead_01,
    float ger_el) noexcept {
  CpuFairSkinParams out{};
  // Strictly active on young fair Northern-European blonde female (Hannah Moeller 22y):
  //   0 on Lukas (is_male=1), 0 on Kira (blonde_01=0), 0 on Sabine (redhead_01=1), 0 on 90y (ger_el=1)!
  const float w = (1.0f - clamp01(is_male)) *
                  smoothstep01(0.62f, 0.90f, blonde_01) *
                  (1.0f - smoothstep01(0.28f, 0.55f, redhead_01)) *
                  (1.0f - smoothstep01(0.05f, 0.25f, ger_el)) *
                  (1.0f - smoothstep01(0.078f, 0.115f, mel)) *
                  smoothstep01(0.15f, 0.35f, freckle_01);
  out.fair_north_w = w;
  // Luminous Northern-German porcelain-wheat dermal reflectance (raises G/R & balances B/G cleanly!)
  out.dermis_ref = {
      mixf(0.999f, 0.976f, w),
      mixf(0.562f, 0.626f, w),
      mixf(0.556f, 0.594f, w),
  };
  // Bare natural nude-rose vermilion (soft muted rose-pink, zero brick-red lipstick!)
  out.lip_tint = {
      mixf(0.70f, 0.77f, w),
      mixf(0.44f, 0.50f, w),
      mixf(0.55f, 0.57f, w),
  };
  // Soft warm rose-umber oral parting & commissure contact shadow (dissolves crisp 1-px dark cut!)
  out.lip_seam_tint = {
      mixf(0.26f, 0.63f, w),
      mixf(0.12f, 0.41f, w),
      mixf(0.13f, 0.42f, w),
  };
  // Crisp dark ash-brown lash-root tightline (eliminates ginger/pink halo behind upper lashes!)
  out.lash_dark_tint = {
      mixf(0.38f, 0.17f, w),
      mixf(0.30f, 0.15f, w),
      mixf(0.27f, 0.14f, w),
  };
  out.stom_roll_dark = mixf(0.46f, 0.065f, w);
  return out;
}

/// Evaluates mouth-seam + oral-commissure UV gate so corners ALWAYS use warm rose-umber lip_seam_tint
/// instead of falling back to dark lash_dark_tint when lip_mask drops toward 0 at the commissures!
inline float eval_mouth_seam_zone(float adu, float v_uv, float lip_mask, float fair_north_w) noexcept {
  const float corner_env = (1.0f - smoothstep01(0.050f, 0.062f, adu)) *
                           std::exp(-std::pow((v_uv - 0.350f) / 0.018f, 2.0f));
  return clamp01(std::max(lip_mask * 1.45f, corner_env * fair_north_w));
}

/// Evaluates pillowy wet-lip clearcoat roll-off across the stomion contact line & mouth corners
/// (smooth hydrated cushion highlight fading gently into the warm rose-umber closure crease).
inline void apply_hannah_lip_specular_rolloff(
    float adu,
    float v_uv,
    float lip_mask,
    float lip_wet,
    float cav_occ,
    float lip_cc_vis,
    float fair_north_w,
    float& clearcoat_weight,
    float& clearcoat_rough) noexcept {
  const float crest_wet = lip_wet * (0.42f + 0.58f * smoothstep01(0.46f, 0.92f, cav_occ));
  float cc_w = (0.14f * lip_mask * cav_occ + 0.32f * crest_wet) * lip_cc_vis;
  float cc_r = 0.145f + 0.095f * (1.0f - cav_occ);
  if (fair_north_w > 1e-4f) {
    // Gentle satin roll-off into the central closure line & lateral commissures (matches head_natural_background.png)
    const float stom_soft = 1.0f - 0.44f * std::exp(-std::pow((v_uv - 0.3495f) / 0.0042f, 2.0f)) * fair_north_w;
    const float lat_roll = 1.0f - 0.35f * smoothstep01(0.032f, 0.049f, adu) * fair_north_w;
    const float lo_satin = std::exp(-std::pow(adu / 0.030f, 2.0f)) *
                           std::exp(-std::pow((v_uv - 0.335f) / 0.013f, 2.0f)) * lip_mask * lip_cc_vis;
    cc_w = clamp01((cc_w * stom_soft + 0.055f * lo_satin * fair_north_w) * lat_roll);
    cc_r = clampf(cc_r + 0.028f * (1.0f - stom_soft), 0.135f, 0.28f);
  }
  clearcoat_weight = cc_w;
  clearcoat_rough = cc_r;
}

/// Evaluates authentic Northern-German medium-ash-blonde eyebrow pigment (with subtle medial/tip lightening
/// driven by hair AO inside [0.220..0.292], harmonizing with scalp roots and zero charcoal blockiness!).
inline std::array<float, 3> eval_hannah_ash_brow_rgb(float hit_ao, float cool_ash) noexcept {
  const float feather_t = smoothstep01(0.232f, 0.288f, hit_ao);
  const float r = mixf(0.065f, mixf(0.192f, 0.238f, feather_t), cool_ash);
  const float g = mixf(0.043f, mixf(0.151f, 0.191f, feather_t), cool_ash);
  const float b = mixf(0.026f, mixf(0.108f, 0.139f, feather_t), cool_ash);
  return {r, g, b};
}

// =============================================================================================
// Adult Female Nipple-Areola Complex (NAC) Photorealistic Geometry, UV Island & PBR Shading
// Shared 1:1 across micro_displacement.cpp, procedural_skin_maps.cpp, pt_materials.cpp & GPU.
// Strictly guarded under BS_EDITION_FULL == 1 (clean no-op under BS_EDITION_FULL == 0!).
// =============================================================================================

constexpr float kNacPi = 3.14159265358979323846f;
constexpr float kNacUvCenterU = 0.110f;
constexpr float kNacUvCenterV = 0.110f;
constexpr float kNacUvHalf = 0.092f;
constexpr float kNacPatchRadiusMm = 32.0f;
constexpr float kNacAreolaRadiusMm = 18.0f;
constexpr float kNacNippleRadiusMm = 5.15f;

inline bool is_nac_uv(float u, float v) noexcept {
  return (u >= 0.006f && u <= 0.214f && v >= 0.006f && v <= 0.214f);
}

struct NacTubercle {
  float ang_rad;
  float r_mm;
  float rad_mm;
  float h_mm;
};

// 12 anatomically distributed delicate Montgomery's areolar tubercles (0.46..0.62 mm micro-mounds).
constexpr std::array<NacTubercle, 12u> kNacMontgomeryTubercles = {{
    {0.24f, 12.2f, 2.10f, 0.54f}, {0.78f, 14.5f, 1.95f, 0.48f}, {1.31f, 11.4f, 2.20f, 0.60f},
    {1.84f, 15.1f, 2.00f, 0.50f}, {2.38f, 12.8f, 2.30f, 0.62f}, {2.94f, 14.2f, 1.90f, 0.46f},
    {3.46f, 11.8f, 2.15f, 0.56f}, {3.98f, 15.4f, 2.05f, 0.52f}, {4.52f, 13.1f, 2.25f, 0.58f},
    {5.06f, 11.2f, 2.00f, 0.48f}, {5.58f, 14.6f, 2.15f, 0.54f}, {6.02f, 12.6f, 1.95f, 0.47f},
}};

inline float nac_hash31(int ix, int iy, int iz) noexcept {
  const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 374761393u ^
                              static_cast<uint32_t>(iy) * 668265263u ^
                              static_cast<uint32_t>(iz) * 2147483647u ^ 0x51A79AC3u);
  return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

inline float nac_vnoise3(float x, float y, float z) noexcept {
  const int ix = static_cast<int>(std::floor(x));
  const int iy = static_cast<int>(std::floor(y));
  const int iz = static_cast<int>(std::floor(z));
  const float fx = x - static_cast<float>(ix);
  const float fy = y - static_cast<float>(iy);
  const float fz = z - static_cast<float>(iz);
  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  const float uz = fz * fz * (3.0f - 2.0f * fz);
  const float n00 = mixf(nac_hash31(ix, iy, iz), nac_hash31(ix + 1, iy, iz), ux);
  const float n10 = mixf(nac_hash31(ix, iy + 1, iz), nac_hash31(ix + 1, iy + 1, iz), ux);
  const float n01 = mixf(nac_hash31(ix, iy, iz + 1), nac_hash31(ix + 1, iy, iz + 1), ux);
  const float n11 = mixf(nac_hash31(ix, iy + 1, iz + 1), nac_hash31(ix + 1, iy + 1, iz + 1), ux);
  return mixf(mixf(n00, n10, uy), mixf(n01, n11, uy), uz);
}

inline float nac_fbm3(float x, float y, float z) noexcept {
  return 0.56f * nac_vnoise3(x, y, z) +
         0.28f * nac_vnoise3(x * 2.03f + 3.1f, y * 2.03f + 5.7f, z * 2.03f + 1.9f) +
         0.16f * nac_vnoise3(x * 4.11f + 7.3f, y * 4.11f + 2.4f, z * 4.11f + 6.1f);
}

struct NacGeomEval {
  float height_mm = 0.0f;
  float areola_dome_mm = 0.0f;
  float mont_mm = 0.0f;
  float nipple_mm = 0.0f;
  float sulcus_w = 0.0f;
  float crease_w = 0.0f;
};

/// Evaluates exact adult female NAC surface elevation (mm) in local tangent coordinates (x_mm, y_mm):
/// - Soft convex areola disc (diameter 34..38 mm, +1.55 mm peak dome, organic irregular border),
/// - 12 delicate Montgomery's areolar tubercles (0.82..1.08 mm domed sebaceous glands),
/// - Anatomically sculpted nipple papilla (diameter 9.0..10.5 mm, height 6.2 mm above basal sulcus,
///   smooth rounded cylindrical-conical profile, soft basal sulcus collar, apical lobule creases).
inline NacGeomEval eval_nac_geometry_mm(float x_mm, float y_mm, float age_years) noexcept {
  NacGeomEval ev{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const float r = std::hypot(x_mm, y_mm);
  if (r > 28.0f) return ev;
  const float ang = (r > 1e-4f) ? std::atan2(y_mm, x_mm) : 0.0f;
  const float age_g = smoothstep01(55.0f, 92.0f, std::clamp(age_years, 18.0f, 95.0f));

  // Organic slightly irregular periareolar contour (mean diameter 36.0 mm, range 34.8..37.2 mm)
  const float r_edge = kNacAreolaRadiusMm *
                       (1.0f + 0.028f * std::sin(ang * 3.0f + 0.7f) +
                        0.018f * std::cos(ang * 5.0f - 1.3f) +
                        0.010f * std::sin(ang * 9.0f + 2.0f));
  const float u_a = r / std::max(1.0f, r_edge);
  ev.areola_dome_mm = (1.0f - smoothstep01(0.15f, 1.15f, u_a)) * (1.05f - 0.12f * age_g);

  // 12 delicate Montgomery's areolar tubercles distributed organically around outer areolar ring
  const float mont_age = 1.0f - 0.16f * age_g;
  for (const auto& tb : kNacMontgomeryTubercles) {
    const float dx = x_mm - tb.r_mm * std::cos(tb.ang_rad), dy = y_mm - tb.r_mm * std::sin(tb.ang_rad);
    const float d2 = (dx * dx + dy * dy) / (tb.rad_mm * tb.rad_mm);
    if (d2 < 6.0f) ev.mont_mm += tb.h_mm * mont_age * std::exp(-d2 * 1.25f);
  }

  // Soft natural resting nipple papilla (~4.8 mm total rounded projection, smooth basal sulcus, subtle creases)
  const float r_n = 5.10f * (1.0f + 0.022f * std::sin(ang * 3.0f - 0.5f) + 0.015f * std::cos(ang * 5.0f + 1.2f));
  const float u_n = r / std::max(0.5f, r_n);
  const float sulcus_g = std::exp(-std::pow((u_n - 1.18f) / 0.24f, 2.0f));
  const float h_sulcus = -0.16f * sulcus_g;
  const float h_cyl = (3.85f - 0.85f * age_g) / (1.0f + std::pow(u_n / 0.94f, 3.8f)) *
                      (1.0f - smoothstep01(1.00f, 1.32f, u_n)) *
                      (0.90f + 0.10f * std::cos(clamp01(u_n) * kNacPi * 0.5f));
  const float lob_env = smoothstep01(0.10f, 0.34f, u_n) * (1.0f - smoothstep01(0.56f, 0.80f, u_n));
  const float lob_wave = std::pow(0.5f + 0.5f * std::cos(ang * 5.0f + 0.6f + u_n * 1.4f), 1.8f) * lob_env;
  const float tip_dimp = std::exp(-std::pow(u_n / 0.22f, 2.0f));
  const float h_lob = -0.11f * lob_wave - 0.08f * tip_dimp;

  ev.nipple_mm = h_cyl + h_sulcus + h_lob;
  ev.sulcus_w = sulcus_g;
  ev.crease_w = clamp01(lob_wave * 0.85f + tip_dimp * 0.65f);
  ev.height_mm = ev.areola_dome_mm + ev.mont_mm + ev.nipple_mm;
#else
  (void)x_mm;
  (void)y_mm;
  (void)age_years;
#endif
  return ev;
}

/// Applies subtle 283x283px NAC micro-relief & cavity baseline inside the dedicated atlas NAC tile
/// (`u in [0.006..0.214], v in [0.006..0.214]`) so texture normals & AO match surrounding breast skin
/// with 0.000 dE at the outer boundary and supply crisp pebbled rugae/Montgomery micro-normals!
inline void apply_nac_atlas_texel(
    float u,
    float v,
    bool is_male,
    float age_years,
    float& h,
    float& occ,
    float& sebum) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (is_male || !is_nac_uv(u, v)) return;
  const float x_mm = ((u - kNacUvCenterU) / kNacUvHalf) * kNacPatchRadiusMm;
  const float y_mm = ((v - kNacUvCenterV) / kNacUvHalf) * kNacPatchRadiusMm;
  const float r = std::hypot(x_mm, y_mm);
  if (r > 24.5f) return;
  const float ang = (r > 1e-4f) ? std::atan2(y_mm, x_mm) : 0.0f;
  const float age_g = smoothstep01(55.0f, 92.0f, std::clamp(age_years, 18.0f, 95.0f));
  const float r_edge = kNacAreolaRadiusMm *
                       (1.0f + 0.032f * std::sin(ang * 3.0f + 0.7f) +
                        0.022f * std::cos(ang * 5.0f - 1.3f) +
                        0.014f * std::sin(ang * 9.0f + 2.0f));
  const float ar_w = 1.0f - smoothstep01(r_edge - 3.0f, r_edge + 2.5f, r);
  const float np_w = 1.0f - smoothstep01(3.9f, 5.8f, r);
  const float rug = std::sin(r * 4.8f + std::sin(ang * 7.0f) * 0.9f) * 0.55f +
                    std::sin(ang * 24.0f + r * 2.1f) * 0.45f;
  float mont_g = 0.0f;
  for (const auto& tb : kNacMontgomeryTubercles) {
    const float dx = x_mm - tb.r_mm * std::cos(tb.ang_rad);
    const float dy = y_mm - tb.r_mm * std::sin(tb.ang_rad);
    const float d2 = (dx * dx + dy * dy) / (tb.rad_mm * tb.rad_mm);
    if (d2 < 5.0f) mont_g = std::max(mont_g, std::exp(-d2 * 1.45f));
  }
  const float sulc = std::exp(-std::pow((r - 5.45f) / 0.85f, 2.0f));
  h += (rug * 0.11f * ar_w * (1.0f - 0.5f * np_w) + mont_g * 0.22f * (1.0f - 0.16f * age_g) - sulc * 0.16f);
  occ *= (1.0f - 0.055f * ar_w * clamp01(-rug) - 0.10f * sulc);
  sebum = clamp01(sebum - 0.045f * ar_w + 0.065f * mont_g);
#else
  (void)u;
  (void)v;
  (void)is_male;
  (void)age_years;
  (void)h;
  (void)occ;
  (void)sebum;
#endif
}

/// Resolution-independent CPU NAC chromophore, feathered border, vascular papilla blush,
/// Montgomery tubercle relief & pebbled areolar PBR shading (matched 1:1 with GPU GLSL!).
inline void apply_cpu_nac_shading(
    float u_uv,
    float v_uv,
    float px,
    float py,
    float pz,
    float nx_s,
    float ny_s,
    float nz_s,
    float mel,
    float is_male,
    float age_years,
    float ger_el,
    float& alb_r,
    float& alb_g,
    float& alb_b,
    float& rough,
    float& spec_w,
    float& cc_w,
    float& bn_x,
    float& bn_y,
    float& bn_z,
    float& mfp_r,
    float& mfp_g,
    float& mfp_b) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (!is_nac_uv(u_uv, v_uv)) return;
  // Exact outer-rim baseline parity with kTileTorso z_up on CPU so r=32 mm UV island border has 0.000 dE seam!
  if (ger_el <= 0.005f) {
    const float fair_v = std::clamp(1.05f - mel * 2.2f, 0.22f, 1.0f) * 0.64f;
    alb_r = clampf(alb_r * mixf(1.0f, 1.008f, fair_v), 0.004f, 0.95f);
    alb_g = clampf(alb_g * mixf(1.0f, 0.990f, fair_v), 0.004f, 0.95f);
    alb_b = clampf(alb_b * mixf(1.0f, 0.956f, fair_v), 0.004f, 0.95f);
  }
  if (is_male > 0.5f) return;

  const float x_mm = ((u_uv - kNacUvCenterU) / kNacUvHalf) * kNacPatchRadiusMm;
  const float y_mm = ((v_uv - kNacUvCenterV) / kNacUvHalf) * kNacPatchRadiusMm;
  const float r_mm = std::hypot(x_mm, y_mm);
  if (r_mm > 29.0f) return;
  const float ang = (r_mm > 1e-4f) ? std::atan2(y_mm, x_mm) : 0.0f;

  const float n_edge = nac_fbm3(px * 120.0f + 1.3f, py * 120.0f + 2.7f, pz * 120.0f - 0.9f);
  const float n_stip = nac_vnoise3(px * 420.0f - 2.1f, py * 420.0f + 4.3f, pz * 420.0f + 1.7f);
  const float n_fine = nac_vnoise3(px * 960.0f + 5.2f, py * 960.0f - 1.4f, pz * 960.0f + 3.8f);

  const float r_edge = kNacAreolaRadiusMm *
                       (1.0f + 0.028f * std::sin(ang * 3.0f + 0.7f) +
                        0.018f * std::cos(ang * 5.0f - 1.3f) +
                        0.010f * std::sin(ang * 9.0f + 2.0f)) +
                       (n_edge - 0.5f) * 1.4f;
  const float ar_core = 1.0f - smoothstep01(r_edge - 5.2f, r_edge + 3.8f, r_mm);
  const float halo_b = (1.0f - smoothstep01(r_edge - 2.6f, r_edge + 4.8f, r_mm)) *
                       smoothstep01(r_edge - 5.8f, r_edge - 1.0f, r_mm);
  const float stip = smoothstep01(0.34f, 0.78f, n_edge * 0.55f + n_stip * 0.45f) * halo_b * 0.22f;
  const float ar_m = clamp01(ar_core + stip) * (1.0f - smoothstep01(23.5f, 28.5f, r_mm));

  const float r_n = 5.10f * (1.0f + 0.022f * std::sin(ang * 3.0f - 0.5f) + 0.015f * std::cos(ang * 5.0f + 1.2f));
  const float np_m = 1.0f - smoothstep01(r_n * 0.72f, r_n * 1.32f, r_mm);
  const float sulc_m = std::exp(-std::pow((r_mm - r_n * 1.18f) / 1.10f, 2.0f));
  const float lob_cr = std::pow(0.5f + 0.5f * std::cos(ang * 5.0f + 0.6f + (r_mm / r_n) * 1.4f), 1.8f) *
                       smoothstep01(0.5f, 1.8f, r_mm) * (1.0f - smoothstep01(2.8f, 4.1f, r_mm));

  float mont_w = 0.0f, dmx = 0.0f, dmy = 0.0f;
  for (const auto& tb : kNacMontgomeryTubercles) {
    const float dx = x_mm - tb.r_mm * std::cos(tb.ang_rad), dy = y_mm - tb.r_mm * std::sin(tb.ang_rad);
    const float inv_r2 = 1.0f / (tb.rad_mm * tb.rad_mm);
    const float d2 = (dx * dx + dy * dy) * inv_r2;
    if (d2 < 5.5f) {
      const float g = std::exp(-d2 * 1.25f);
      mont_w = std::max(mont_w, g);
      dmx += dx * inv_r2 * g * 2.5f;
      dmy += dy * inv_r2 * g * 2.5f;
    }
  }

  const float nac_w = clamp01(std::max(ar_m, np_m));
  if (nac_w <= 1e-4f) return;

  // Fitzpatrick I-VI melanin-adaptive + age 18-95y muted warm dusty-rose to pale aged taupe pigmentation
  const float mel_t = smoothstep01(0.055f, 0.28f, mel);
  const float age_m = smoothstep01(32.0f, 82.0f, std::clamp(age_years, 18.0f, 95.0f));
  const float age_90 = smoothstep01(55.0f, 92.0f, std::clamp(age_years, 18.0f, 95.0f));
  const float ar_r = mixf(0.77f, 0.50f, mel_t) * mixf(1.0f, 0.95f, age_m * 0.55f);
  const float ar_g = mixf(0.50f, 0.36f, mel_t) * mixf(1.0f, 0.98f, age_m * 0.55f);
  const float ar_b = mixf(0.52f, 0.33f, mel_t);
  const float np_r = mixf(0.66f, 0.41f, mel_t) * mixf(1.0f, 0.95f, age_m * 0.55f);
  const float np_g = mixf(0.38f, 0.28f, mel_t) * mixf(1.0f, 0.98f, age_m * 0.55f);
  const float np_b = mixf(0.40f, 0.26f, mel_t);

  float mr = mixf(ar_r, np_r, np_m), mg = mixf(ar_g, np_g, np_m), mb = mixf(ar_b, np_b, np_m);
  mr = mixf(mr, 0.86f, 0.30f * age_90); mg = mixf(mg, 0.72f, 0.40f * age_90); mb = mixf(mb, 0.69f, 0.36f * age_90);
  const float nac_w_eff = nac_w * (1.0f - 0.24f * age_90);
  // Subtle warm skin-blush micro-mounds on Montgomery tubercles (10-15% tonal lift, zero white dots!)
  mr = mixf(mr, mixf(1.0f, ar_r, 0.72f), mont_w * 0.24f);
  mg = mixf(mg, mixf(1.0f, ar_g, 0.72f), mont_w * 0.24f);
  mb = mixf(mb, mixf(1.0f, ar_b, 0.72f), mont_w * 0.24f);
  const float org_m = (1.0f + (n_edge - 0.5f) * 0.07f + (n_fine - 0.5f) * 0.04f) *
                      (1.0f - 0.045f * sulc_m - 0.055f * lob_cr);
  mr *= org_m; mg *= org_m; mb *= org_m;

  alb_r = clampf(alb_r * mixf(1.0f, mr, nac_w_eff), 0.004f, 0.95f);
  alb_g = clampf(alb_g * mixf(1.0f, mg, nac_w_eff), 0.004f, 0.95f);
  alb_b = clampf(alb_b * mixf(1.0f, mb, nac_w_eff), 0.004f, 0.95f);

  // Delicate pebbled areolar rugae roughness & warm living subareolar SSS MFP
  rough = clampf(rough + 0.062f * ar_m + 0.028f * np_m - 0.022f * mont_w, 0.24f, 0.78f);
  spec_w = clampf(spec_w * (1.0f - 0.12f * ar_m + 0.06f * mont_w), 0.10f, 0.85f);
  cc_w = clampf(cc_w * (1.0f - 0.22f * ar_m), 0.0f, 0.85f);
  mfp_r *= mixf(1.0f, 0.94f, nac_w);
  mfp_g *= mixf(1.0f, 0.80f, nac_w);
  mfp_b *= mixf(1.0f, 0.80f, nac_w);

  // Analytical tangent-frame micro-bump for delicate Montgomery micro-mounds & pebbled rugae
  float tx = 0.0f, ty = 0.0f, tz = 0.0f;
  const float tl = std::hypot(nz_s, nx_s);
  if (tl > 1e-3f) { tx = nz_s / tl; tz = -nx_s / tl; } else { tx = 1.0f; }
  const float bx = ny_s * tz - nz_s * ty, by = nz_s * tx - nx_s * tz, bz = nx_s * ty - ny_s * tx;
  const float rug_g = std::cos(r_mm * 4.8f + (n_edge - 0.5f) * 4.0f) * ar_m * (1.0f - 0.65f * np_m) * 0.048f;
  const float gx = dmx * 0.08f + std::cos(ang) * rug_g + (n_fine - 0.5f) * 0.036f * ar_m;
  const float gy = dmy * 0.08f + std::sin(ang) * rug_g + (n_stip - 0.5f) * 0.036f * ar_m;
  const float ox = bn_x + tx * gx + bx * gy, oy = bn_y + ty * gx + by * gy, oz = bn_z + tz * gx + bz * gy;
  const float ol = std::sqrt(std::max(1e-12f, ox * ox + oy * oy + oz * oz));
  bn_x = ox / ol; bn_y = oy / ol; bn_z = oz / ol;
#else
  (void)u_uv; (void)v_uv; (void)px; (void)py; (void)pz; (void)nx_s; (void)ny_s; (void)nz_s;
  (void)mel; (void)is_male; (void)age_years; (void)ger_el;
  (void)alb_r; (void)alb_g; (void)alb_b; (void)rough; (void)spec_w; (void)cc_w;
  (void)bn_x; (void)bn_y; (void)bn_z; (void)mfp_r; (void)mfp_g; (void)mfp_b;
#endif
}

/// Local watertight red-green subdivision + anatomical adult female NAC sculpting & dedicated
/// UV island encoding on `Skin_IntegumentTorso` (runs inside micro_displacement.cpp).
/// Automatically detects female mammary hubs in ANY pose, skips protruding sculpt whenever
/// clothing (`Clothing_BaseLayer`, etc.) covers the breast apex (zero swimsuit poke-through!),
/// and is strictly a no-op on males or `BS_EDITION_FULL == 0`.
template <typename SkeletonT, typename MeshT>
inline void sculpt_female_nac_on_torso(
    const SkeletonT& skel,
    MeshT& torso,
    float age_years,
    float hs,
    bool is_male_skin = false) {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (is_male_skin) return;
  const size_t nv0 = torso.positions.size() / 3u;
  if (nv0 < 64u || torso.indices.size() < 96u) return;
  struct V3 { float x, y, z; };
  auto add3 = [](V3 a, V3 b) noexcept -> V3 { return {a.x + b.x, a.y + b.y, a.z + b.z}; };
  auto sub3 = [](V3 a, V3 b) noexcept -> V3 { return {a.x - b.x, a.y - b.y, a.z - b.z}; };
  auto mul3 = [](V3 a, float s) noexcept -> V3 { return {a.x * s, a.y * s, a.z * s}; };
  auto dot3 = [](V3 a, V3 b) noexcept -> float { return a.x * b.x + a.y * b.y + a.z * b.z; };
  auto crs3 = [](V3 a, V3 b) noexcept -> V3 {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  };
  auto len3 = [&](V3 a) noexcept -> float { return std::sqrt(std::max(0.0f, dot3(a, a))); };
  auto nrm3 = [&](V3 a, V3 fb) noexcept -> V3 {
    const float l = len3(a);
    return (l > 1e-7f) ? mul3(a, 1.0f / l) : fb;
  };
  auto rpos = [](const MeshT& m, size_t i) noexcept -> V3 {
    return {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
  };
  auto rnrm = [&](const MeshT& m, size_t i) noexcept -> V3 {
    if (i * 3u + 2u >= m.normals.size()) return {0.0f, 0.0f, 1.0f};
    return nrm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]}, {0.0f, 0.0f, 1.0f});
  };

  struct NacSite {
    V3 apex{}, n_ax{}, t_ax{}, b_ax{};
    float side_sgn = 1.0f;
    bool covered = false, valid = false;
  };
  std::array<NacSite, 2u> sites{};
  const std::array<float, 2u> sgns{1.0f, -1.0f};
  auto build_site_pt = [&](size_t si, V3 est_pt, V3 dir_out, V3 ax_l2r) {
    // Project est_pt onto continuous torso surface strictly along dir_out (0 lateral/vertical drift!)
    V3 n_acc{0.0f, 0.0f, 0.0f}; float wn = 0.0f, dn_sum = 0.0f, wd = 0.0f;
    for (size_t i = 0u; i < nv0; ++i) {
      const V3 p = rpos(torso, i), d = sub3(p, est_pt);
      const float dn = dot3(d, dir_out);
      if (dn < -0.025f * hs || dn > 0.045f * hs) continue;
      const V3 pp = sub3(d, mul3(dir_out, dn));
      const float r2 = dot3(pp, pp);
      if (r2 < (0.020f * hs) * (0.020f * hs) && dot3(rnrm(torso, i), dir_out) > 0.25f) {
        const float w1 = std::exp(-r2 / ((0.011f * hs) * (0.011f * hs)));
        const float w2 = std::exp(-r2 / ((0.008f * hs) * (0.008f * hs)));
        n_acc = add3(n_acc, mul3(rnrm(torso, i), w1)); wn += w1;
        dn_sum += dn * w2; wd += w2;
      }
    }
    if (wn < 1e-4f || wd < 1e-4f) return;
    const V3 na = nrm3(n_acc, dir_out);
    const V3 ap = add3(est_pt, mul3(dir_out, dn_sum / wd));
    const V3 t_raw = mul3(ax_l2r, sgns[si]);
    const V3 ta = nrm3(sub3(t_raw, mul3(na, dot3(t_raw, na))), {sgns[si], 0.0f, 0.0f});
    const V3 ba = nrm3(crs3(na, mul3(ta, sgns[si])), {0.0f, 1.0f, 0.0f});
    sites[si] = {ap, na, ta, ba, sgns[si], false, true};
  };

  // Shared pose-invariant live thorax frame `(orig, ax_up, ax_l, ax_f)` used by BOTH Priority-1 & Priority-2
  // so Cooper hub projection and stripped-skeleton apex detection match to <= 1.5 mm in ANY pose!
  V3 c_pel{}, c_lum{}, c_thx{}, c_crv{}, c_shl{}, c_shr{}, c_arl{}, c_arr{}, c_tor{};
  size_t n_pel = 0u, n_lum = 0u, n_thx = 0u, n_crv = 0u, n_shl = 0u, n_shr = 0u, n_arl = 0u, n_arr = 0u;
  for (const auto& pt : skel.parts) {
    const bool is_t = (pt.name == "Skin_IntegumentTorso");
    if (!is_t && pt.name != "Skin_IntegumentLimbs") continue;
    const size_t pnv = pt.positions.size() / 3u;
    const bool hj = (pt.vertex_joint_id.size() == pnv);
    const bool hjb = (pt.vertex_joint_id_b.size() == pnv), hwa = (pt.vertex_joint_w_a.size() == pnv);
    for (size_t i = 0u; i < pnv; ++i) {
      const V3 p = rpos(pt, i);
      if (is_t) c_tor = add3(c_tor, p);
      if (!hj) continue;
      const uint8_t ja = pt.vertex_joint_id[i], jb = hjb ? pt.vertex_joint_id_b[i] : ja;
      const uint8_t dj = (hjb && hwa && pt.vertex_joint_w_a[i] < 0.5f) ? jb : ja;
      if (is_t && dj == 0u) { c_pel = add3(c_pel, p); ++n_pel; }
      else if (is_t && dj == 1u) { c_lum = add3(c_lum, p); ++n_lum; }
      else if (is_t && dj == 2u) { c_thx = add3(c_thx, p); ++n_thx; }
      else if (is_t && dj == 3u) { c_crv = add3(c_crv, p); ++n_crv; }
      else if (dj == 6u) { c_shl = add3(c_shl, p); ++n_shl; }
      else if (dj == 7u) { c_shr = add3(c_shr, p); ++n_shr; }
      else if (dj == 8u) { c_arl = add3(c_arl, p); ++n_arl; }
      else if (dj == 9u) { c_arr = add3(c_arr, p); ++n_arr; }
    }
  }
  c_tor = mul3(c_tor, 1.0f / static_cast<float>(nv0));
  const V3 p_lo = (n_lum >= 8u) ? mul3(c_lum, 1.0f / static_cast<float>(n_lum))
                                : ((n_pel >= 8u) ? mul3(c_pel, 1.0f / static_cast<float>(n_pel)) : sub3(c_tor, {0.0f, 0.2f * hs, 0.0f}));
  const V3 p_hi = (n_crv >= 8u) ? mul3(c_crv, 1.0f / static_cast<float>(n_crv))
                                : ((n_thx >= 8u) ? mul3(c_thx, 1.0f / static_cast<float>(n_thx)) : add3(c_tor, {0.0f, 0.2f * hs, 0.0f}));
  const V3 ax_up_raw = nrm3(sub3(p_hi, p_lo), {0.0f, 1.0f, 0.0f});
  const V3 sh_raw = (n_shl >= 8u && n_shr >= 8u)
                        ? sub3(mul3(c_shl, 1.0f / static_cast<float>(n_shl)), mul3(c_shr, 1.0f / static_cast<float>(n_shr)))
                        : ((n_arl >= 8u && n_arr >= 8u)
                               ? sub3(mul3(c_arl, 1.0f / static_cast<float>(n_arl)), mul3(c_arr, 1.0f / static_cast<float>(n_arr)))
                               : V3{1.0f, 0.0f, 0.0f});
  const bool upright_t = (ax_up_raw.y > 0.85f && std::fabs(nrm3(sh_raw, {1.0f, 0.0f, 0.0f}).y) < 0.25f);
  const V3 ax_up = upright_t ? V3{0.0f, 1.0f, 0.0f} : ax_up_raw;
  const V3 ax_l = nrm3(sub3(sh_raw, mul3(ax_up, dot3(sh_raw, ax_up))), {1.0f, 0.0f, 0.0f});
  const V3 ax_f = nrm3(crs3(ax_l, ax_up), {0.0f, 0.0f, 1.0f});

  // 1. Priority-1: female Adipose_MammaryCooper subareolar hubs (male homologue has span < 45 mm!;
  //    for geriatric age > 50y use live pendulous skin lower-anterior pole detector below!)
  const MeshT* mam = nullptr;
  if (age_years <= 50.0f) {
    for (const auto& pt : skel.parts) {
      if (pt.name == "Adipose_MammaryCooper" && pt.positions.size() >= 360u) { mam = &pt; break; }
    }
  }
  if (mam != nullptr) {
    const size_t half_mnv = (mam->positions.size() / 3u) / 2u;
    if (half_mnv < 80u) return;
    V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0u; i < half_mnv; ++i) {
      const V3 p = rpos(*mam, i);
      bmin = {std::min(bmin.x, p.x), std::min(bmin.y, p.y), std::min(bmin.z, p.z)};
      bmax = {std::max(bmax.x, p.x), std::max(bmax.y, p.y), std::max(bmax.z, p.z)};
    }
    const float sp_x = bmax.x - bmin.x, sp_y = bmax.y - bmin.y, sp_z = bmax.z - bmin.z;
    if (std::max({std::min(sp_x, sp_y), std::min(sp_y, sp_z), std::min(sp_x, sp_z)}) < 0.045f * hs) return;
    auto hub_center = [&](size_t start_i) -> V3 {
      double sx = 0.0, sy = 0.0, sz = 0.0;
      const size_t cnt = std::min<size_t>(60u, half_mnv);
      for (size_t k = 0u; k < cnt; ++k) { const V3 p = rpos(*mam, start_i + k); sx += p.x; sy += p.y; sz += p.z; }
      const double inv = 1.0 / static_cast<double>(cnt);
      return {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
    };
    const std::array<V3, 2u> hubs{hub_center(0u), hub_center(half_mnv)};
    if (len3(sub3(hubs[0], hubs[1])) < 0.060f * hs) return;
    const V3 ax_l2r = nrm3(sub3(hubs[0], hubs[1]), ax_l);
    const V3 dir_f = nrm3(crs3(ax_l2r, ax_up), ax_f);
    for (size_t si = 0u; si < 2u; ++si) build_site_pt(si, hubs[si], dir_f, ax_l2r);
  } else {
    // 2. Priority-2: Pose-invariant Skin_IntegumentTorso breast apex detector (1:1 parity w/ adipose_torso_sat!)
    const V3 orig = (n_thx >= 8u) ? mul3(c_thx, 1.0f / static_cast<float>(n_thx)) : c_tor;
    float s_lo = 1e9f, s_hi = -1e9f;
    for (size_t i = 0u; i < nv0; ++i) {
      const float sv = dot3(sub3(rpos(torso, i), orig), ax_up);
      s_lo = std::min(s_lo, sv); s_hi = std::max(s_hi, sv);
    }
    const float span = std::max(0.25f, s_hi - s_lo);
    float z_st = 0.0f; int st_cnt = 0;
    for (size_t i = 0u; i < nv0; ++i) {
      const V3 rel = sub3(rpos(torso, i), orig);
      const float xl = dot3(rel, ax_l), vn = (dot3(rel, ax_up) - s_lo) / span;
      if (std::fabs(xl) < 0.022f * hs && vn > 0.44f && vn < 0.72f && dot3(rnrm(torso, i), ax_f) > 0.35f) {
        z_st += dot3(rel, ax_f); ++st_cnt;
      }
    }
    if (st_cnt > 0) z_st /= static_cast<float>(st_cnt);
    const float vn_lo = (age_years > 28.0f) ? 0.36f : 0.48f;
    const float age_pt = smoothstep01(50.0f, 88.0f, std::clamp(age_years, 18.0f, 95.0f));
    const bool has_tj = (torso.vertex_joint_id.size() == nv0);
    const bool has_tjb = (torso.vertex_joint_id_b.size() == nv0), has_twa = (torso.vertex_joint_w_a.size() == nv0);
    auto th_wt = [&](size_t idx) noexcept -> float {
      if (!has_tj) return 1.0f;
      const uint8_t ja = torso.vertex_joint_id[idx], jb = has_tjb ? torso.vertex_joint_id_b[idx] : ja;
      const float wa = has_twa ? torso.vertex_joint_w_a[idx] : 1.0f;
      return ((ja == 2u) ? wa : 0.0f) + ((has_tjb && jb != ja && jb == 2u) ? (1.0f - wa) : 0.0f);
    };
    // Height-binned anterior midline chestwall profile (strictly for geriatric pendulous lobe isolation!)
    std::array<float, 16u> z_mid{}; z_mid.fill(z_st);
    if (age_pt > 0.01f && ax_f.y <= 0.55f) {
      std::array<float, 16u> zs{}; std::array<int, 16u> zc{};
      for (size_t i = 0u; i < nv0; ++i) {
        const V3 rel = sub3(rpos(torso, i), orig);
        const float xl = dot3(rel, ax_l), vn = (dot3(rel, ax_up) - s_lo) / span;
        if (std::fabs(xl) < 0.030f * hs && vn >= 0.12f && vn <= 0.78f && dot3(rnrm(torso, i), ax_f) > 0.20f) {
          const size_t bi = static_cast<size_t>(std::clamp(static_cast<int>((vn - 0.12f) / 0.66f * 15.99f), 0, 15));
          zs[bi] += dot3(rel, ax_f); ++zc[bi];
        }
      }
      for (size_t b = 0u; b < 16u; ++b) if (zc[b] > 0) z_mid[b] = zs[b] / static_cast<float>(zc[b]);
    }
    auto mid_z_at = [&](float vn) noexcept -> float {
      const float f = std::clamp((vn - 0.12f) / 0.66f * 15.0f, 0.0f, 15.0f);
      const size_t b0 = static_cast<size_t>(f), b1 = std::min<size_t>(15u, b0 + 1u);
      return mixf(z_mid[b0], z_mid[b1], f - static_cast<float>(b0));
    };
    for (size_t si = 0u; si < 2u; ++si) {
      if (age_pt > 0.01f && ax_f.y <= 0.55f) {
        // Geriatric pendulous breast lower-anterior cap detector (strictly age > 50y; 0.000 mm on <= 50y!)
        float min_yb = 1e9f, max_pc = -1e9f;
        for (size_t i = 0u; i < nv0; ++i) {
          if (th_wt(i) < 0.35f) continue;
          const V3 p = rpos(torso, i), rel = sub3(p, orig);
          const float xl = dot3(rel, ax_l) * sgns[si], vn = (dot3(rel, ax_up) - s_lo) / span, zl = dot3(rel, ax_f);
          if (xl >= 0.036f * hs && xl <= 0.160f * hs && vn >= 0.14f && vn <= 0.74f &&
              dot3(rnrm(torso, i), ax_f) > 0.20f && (zl - mid_z_at(vn)) > 0.010f * hs) min_yb = std::min(min_yb, p.y);
        }
        if (min_yb < 1e5f) {
          const float y0 = min_yb + 0.008f * hs, y1 = min_yb + 0.030f * hs;
          for (size_t i = 0u; i < nv0; ++i) {
            if (th_wt(i) < 0.35f) continue;
            const V3 p = rpos(torso, i), rel = sub3(p, orig);
            const float xl = dot3(rel, ax_l) * sgns[si], vn = (dot3(rel, ax_up) - s_lo) / span;
            if (xl >= 0.036f * hs && xl <= 0.160f * hs && p.y >= y0 && p.y <= y1 && dot3(rnrm(torso, i), ax_f) > 0.20f)
              max_pc = std::max(max_pc, dot3(rel, ax_f) - mid_z_at(vn));
          }
          V3 acc{0.0f, 0.0f, 0.0f}, nacc{0.0f, 0.0f, 0.0f}; int cnt = 0;
          if (max_pc > 0.008f * hs) {
            for (size_t i = 0u; i < nv0; ++i) {
              if (th_wt(i) < 0.35f) continue;
              const V3 p = rpos(torso, i), rel = sub3(p, orig);
              const float xl = dot3(rel, ax_l) * sgns[si], vn = (dot3(rel, ax_up) - s_lo) / span;
              if (xl >= 0.036f * hs && xl <= 0.160f * hs && p.y >= y0 && p.y <= y1 &&
                  dot3(rnrm(torso, i), ax_f) > 0.20f && (dot3(rel, ax_f) - mid_z_at(vn)) >= max_pc - 0.006f * hs) {
                acc = add3(acc, p); nacc = add3(nacc, rnrm(torso, i)); ++cnt;
              }
            }
          }
          if (cnt > 0) {
            const V3 d_dn = nrm3(add3(mul3(ax_f, 0.78f), V3{0.0f, -0.45f * age_pt, 0.0f}), ax_f);
            build_site_pt(si, mul3(acc, 1.0f / static_cast<float>(cnt)),
                          nrm3(add3(mul3(nrm3(nacc, d_dn), 0.70f), mul3(d_dn, 0.30f)), d_dn), ax_l);
            if (sites[si].valid) continue;
          }
        }
      }
      float max_z = -1e9f;
      for (size_t i = 0u; i < nv0; ++i) {
        const V3 ps = sub3(rpos(torso, i), mul3(rnrm(torso, i), 0.0014f * hs));
        const V3 rel = sub3(ps, orig);
        const float xl = dot3(rel, ax_l) * sgns[si], vn = (dot3(rel, ax_up) - s_lo) / span, zl = dot3(rel, ax_f);
        if (xl < 0.042f * hs || xl > 0.150f * hs || vn < vn_lo || vn > 0.76f) continue;
        if (zl > max_z) max_z = zl;
      }
      if (max_z - z_st < 0.008f * hs) continue;
      V3 acc{0.0f, 0.0f, 0.0f}; int cnt = 0;
      for (size_t i = 0u; i < nv0; ++i) {
        const V3 ps = sub3(rpos(torso, i), mul3(rnrm(torso, i), 0.0014f * hs));
        const V3 rel = sub3(ps, orig);
        const float xl = dot3(rel, ax_l) * sgns[si], vn = (dot3(rel, ax_up) - s_lo) / span, zl = dot3(rel, ax_f);
        if (xl < 0.042f * hs || xl > 0.150f * hs || vn < vn_lo || vn > 0.76f) continue;
        if (zl >= max_z - 0.0045f * hs) { acc = add3(acc, ps); ++cnt; }
      }
      if (cnt == 0) continue;
      build_site_pt(si, mul3(acc, 1.0f / static_cast<float>(cnt)), ax_f, ax_l);
    }
  }

  // 3. Clothed-Swimsuit Guard: detect if ANY torso clothing mesh covers either breast apex!
  for (size_t si = 0u; si < 2u; ++si) {
    if (!sites[si].valid) continue;
    for (const auto& cp : skel.parts) {
      if (cp.name.rfind("Clothing_", 0) != 0 || cp.positions.empty()) continue;
      if (cp.name == "Clothing_Footwear" || cp.name == "Clothing_Headwear" ||
          cp.name == "Clothing_Glasses" || cp.name == "Clothing_Watch") continue;
      const size_t cnv = cp.positions.size() / 3u;
      for (size_t ci = 0u; ci < cnv; ++ci) {
        const V3 cd = sub3(rpos(cp, ci), sites[si].apex);
        const float dn = dot3(cd, sites[si].n_ax);
        if (dn < -0.006f * hs || dn > 0.025f * hs) continue;
        const V3 cperp = sub3(cd, mul3(sites[si].n_ax, dn));
        if (dot3(cperp, cperp) < (0.022f * hs) * (0.022f * hs)) { sites[si].covered = true; break; }
      }
      if (sites[si].covered) break;
    }
  }
  if ((!sites[0].valid || sites[0].covered) && (!sites[1].valid || sites[1].covered)) return;

  // 4. 3-Level Watertight Red-Green Local Subdivision strictly around bare NAC sites!
  //    Guarantees 0 T-junctions, 0 non-manifold edges, 0.75 mm nipple & Montgomery resolution!
  auto subdivide_nac_local = [&](float rad_m) {
    const size_t nv_orig = torso.positions.size() / 3u;
    const size_t nt_orig = torso.indices.size() / 3u;
    const bool has_n = (torso.normals.size() == nv_orig * 3u);
    const bool has_ao = (torso.vertex_ao.size() == nv_orig);
    const bool has_vm = (torso.vertex_material.size() == nv_orig);
    const bool has_uv = (torso.vertex_uv.size() == nv_orig * 2u);
    const bool has_fb = (torso.vertex_fiber_oct.size() == nv_orig * 2u);
    const bool has_ja = (torso.vertex_joint_id.size() == nv_orig);
    const bool has_jb = (torso.vertex_joint_id_b.size() == nv_orig);
    const bool has_jw = (torso.vertex_joint_w_a.size() == nv_orig);
    const float r2_lim = rad_m * rad_m;

    auto near_site = [&](V3 p) noexcept -> bool {
      for (const auto& s : sites) {
        if (!s.valid || s.covered) continue;
        const V3 d = sub3(p, s.apex);
        if (dot3(d, d) < r2_lim) return true;
      }
      return false;
    };

    std::unordered_map<uint64_t, uint32_t> edge_mid;
    edge_mid.reserve(2048u);
    auto ekey = [](uint32_t a, uint32_t b) noexcept -> uint64_t {
      return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
    };
    auto create_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t k = ekey(a, b);
      auto it = edge_mid.find(k);
      if (it != edge_mid.end()) return it->second;
      const uint32_t m = static_cast<uint32_t>(torso.positions.size() / 3u);
      edge_mid.emplace(k, m);
      const V3 pa = rpos(torso, a), pb = rpos(torso, b);
      const V3 na = has_n ? rnrm(torso, a) : V3{0.0f, 0.0f, 1.0f};
      const V3 nb = has_n ? rnrm(torso, b) : V3{0.0f, 0.0f, 1.0f};
      V3 pm = mul3(add3(pa, pb), 0.5f);
      if (has_n) {
        // Taper Vlachos PN-triangle curvature to 0.0 outside r=22 mm -> 0.000 mm outer transition kink!
        float min_rm = 1e9f;
        for (const auto& s : sites) if (s.valid && !s.covered) min_rm = std::min(min_rm, len3(sub3(pm, s.apex)));
        const float r_pn = 1.0f - smoothstep01(0.014f * hs, 0.022f * hs, min_rm);
        const float sw = clamp01((dot3(na, nb) - 0.30f) / 0.42f) * r_pn;
        if (sw > 0.01f) {
          const V3 d = sub3(pb, pa); const float el = len3(d);
          V3 off = mul3(sub3(mul3(na, dot3(d, na)), mul3(nb, dot3(d, nb))), -0.125f * sw);
          const float ol = len3(off);
          if (ol > el * 0.10f && ol > 1e-8f) off = mul3(off, (el * 0.10f) / ol);
          pm = add3(pm, off);
        }
      }
      torso.positions.push_back(pm.x); torso.positions.push_back(pm.y); torso.positions.push_back(pm.z);
      if (has_n) { const V3 nm = nrm3(add3(na, nb), {0.0f, 0.0f, 1.0f}); torso.normals.push_back(nm.x); torso.normals.push_back(nm.y); torso.normals.push_back(nm.z); }
      if (has_ao) torso.vertex_ao.push_back(static_cast<uint8_t>((static_cast<int>(torso.vertex_ao[a]) + static_cast<int>(torso.vertex_ao[b])) / 2));
      if (has_vm) torso.vertex_material.push_back(torso.vertex_material[a]);
      if (has_uv) { torso.vertex_uv.push_back(0.5f * (torso.vertex_uv[a * 2u] + torso.vertex_uv[b * 2u])); torso.vertex_uv.push_back(0.5f * (torso.vertex_uv[a * 2u + 1u] + torso.vertex_uv[b * 2u + 1u])); }
      if (has_fb) { torso.vertex_fiber_oct.push_back(torso.vertex_fiber_oct[a * 2u]); torso.vertex_fiber_oct.push_back(torso.vertex_fiber_oct[a * 2u + 1u]); }
      if (has_ja) torso.vertex_joint_id.push_back(torso.vertex_joint_id[a]);
      if (has_jb) torso.vertex_joint_id_b.push_back(torso.vertex_joint_id_b[a]);
      if (has_jw) torso.vertex_joint_w_a.push_back(0.5f * (torso.vertex_joint_w_a[a] + torso.vertex_joint_w_a[b]));
      return m;
    };

    // Pass A: split all 3 edges of every triangle touching the target radius
    for (size_t t = 0u; t < nt_orig; ++t) {
      const uint32_t a = torso.indices[t * 3u], b = torso.indices[t * 3u + 1u], c = torso.indices[t * 3u + 2u];
      if (a >= nv_orig || b >= nv_orig || c >= nv_orig) continue;
      if (near_site(rpos(torso, a)) || near_site(rpos(torso, b)) || near_site(rpos(torso, c))) {
        (void)create_mid(a, b); (void)create_mid(b, c); (void)create_mid(c, a);
      }
    }
    if (edge_mid.empty()) return;

    // Pass B: emit watertight red (4-way) and green (2-way / 3-way) triangles preserving CCW winding
    std::vector<uint32_t> new_idx;
    new_idx.reserve(torso.indices.size() + edge_mid.size() * 6u);
    auto push_tri = [&](uint32_t i0, uint32_t i1, uint32_t i2) { new_idx.push_back(i0); new_idx.push_back(i1); new_idx.push_back(i2); };
    for (size_t t = 0u; t < nt_orig; ++t) {
      const uint32_t v[3] = {torso.indices[t * 3u], torso.indices[t * 3u + 1u], torso.indices[t * 3u + 2u]};
      uint32_t m[3] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
      int cnt = 0;
      for (int e = 0; e < 3; ++e) {
        if (auto it = edge_mid.find(ekey(v[e], v[(e + 1) % 3])); it != edge_mid.end()) { m[e] = it->second; ++cnt; }
      }
      if (cnt == 0) {
        push_tri(v[0], v[1], v[2]);
      } else if (cnt == 3) {
        push_tri(v[0], m[0], m[2]); push_tri(m[0], v[1], m[1]);
        push_tri(m[2], m[1], v[2]); push_tri(m[0], m[1], m[2]);
      } else if (cnt == 1) {
        const int e = (m[0] != 0xFFFFFFFFu) ? 0 : ((m[1] != 0xFFFFFFFFu) ? 1 : 2);
        const uint32_t a = v[e], b = v[(e + 1) % 3], c = v[(e + 2) % 3], mab = m[e];
        push_tri(a, mab, c); push_tri(mab, b, c);
      } else {
        const int u_e = (m[0] == 0xFFFFFFFFu) ? 0 : ((m[1] == 0xFFFFFFFFu) ? 1 : 2);
        const uint32_t a = v[(u_e + 2) % 3], b = v[u_e], c = v[(u_e + 1) % 3];
        const uint32_t mab = m[(u_e + 2) % 3], mca = m[(u_e + 1) % 3];
        push_tri(a, mab, mca);
        if (len3(sub3(rpos(torso, mab), rpos(torso, c))) <= len3(sub3(rpos(torso, mca), rpos(torso, b)))) {
          push_tri(mab, b, c); push_tri(mab, c, mca);
        } else {
          push_tri(mab, b, mca); push_tri(b, c, mca);
        }
      }
    }
    torso.indices.swap(new_idx);
  };

  subdivide_nac_local(0.034f * hs); subdivide_nac_local(0.024f * hs); subdivide_nac_local(0.0175f * hs);

  const size_t nv = torso.positions.size() / 3u;
  const size_t nt = torso.indices.size() / 3u;
  if (torso.vertex_ao.size() != nv) torso.vertex_ao.assign(nv, 234u);

  // 5. Snapshot smooth pre-sculpt normals & flatten any residual base-atlas nub inside r < 22 mm
  //    so strictly ONE clean anatomical nipple exists per breast with 0.000 deg outer boundary seam!
  std::vector<uint8_t> in_nac_zone(nv, 0u);
  std::vector<float> smooth_w(nv, 0.0f), min_r_mm(nv, 99.0f);
  std::vector<V3> orig_nrm(nv, {0.0f, 0.0f, 1.0f});
  const float inv_hs = 1.0f / std::max(0.75f, hs);
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = rpos(torso, i);
    orig_nrm[i] = rnrm(torso, i);
    for (const auto& s : sites) {
      if (!s.valid || s.covered) continue;
      const V3 d = sub3(p, s.apex);
      const float r = len3(d);
      if (r < 0.040f * hs) in_nac_zone[i] = 1u;
      min_r_mm[i] = std::min(min_r_mm[i], r * 1000.0f * inv_hs);
      if (r < 0.016f * hs) smooth_w[i] = std::max(smooth_w[i], 1.0f - smoothstep01(0.008f * hs, 0.016f * hs, r));
    }
  }
  std::vector<std::vector<uint32_t>> loc_adj(nv);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = torso.indices[t * 3u], b = torso.indices[t * 3u + 1u], c = torso.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (in_nac_zone[a] || in_nac_zone[b] || in_nac_zone[c]) {
      loc_adj[a].push_back(b); loc_adj[a].push_back(c);
      loc_adj[b].push_back(a); loc_adj[b].push_back(c);
      loc_adj[c].push_back(a); loc_adj[c].push_back(b);
    }
  }
  for (int pass = 0; pass < 8; ++pass) {
    std::vector<V3> nxt(nv);
    for (size_t i = 0u; i < nv; ++i) {
      nxt[i] = rpos(torso, i);
      if (smooth_w[i] <= 0.01f || loc_adj[i].empty()) continue;
      V3 avg{0.0f, 0.0f, 0.0f};
      for (uint32_t nb : loc_adj[i]) avg = add3(avg, rpos(torso, nb));
      avg = mul3(avg, 1.0f / static_cast<float>(loc_adj[i].size()));
      const float lam = (pass % 2 == 0) ? 0.36f : -0.22f;
      nxt[i] = add3(nxt[i], mul3(sub3(avg, nxt[i]), lam * smooth_w[i]));
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (smooth_w[i] <= 0.01f) continue;
      torso.positions[i * 3u] = nxt[i].x; torso.positions[i * 3u + 1u] = nxt[i].y; torso.positions[i * 3u + 2u] = nxt[i].z;
    }
  }

  // Re-anchor exact apex surface Z continuously along s.n_ax after smoothing (zero coarse-vertex snap!)
  for (auto& s : sites) {
    if (!s.valid || s.covered) continue;
    float dn_s = 0.0f, ws = 0.0f;
    for (size_t i = 0u; i < nv; ++i) {
      if (!in_nac_zone[i]) continue;
      const V3 d = sub3(rpos(torso, i), s.apex);
      const float dn = dot3(d, s.n_ax);
      if (std::fabs(dn) > 0.015f * hs) continue;
      const V3 pp = sub3(d, mul3(s.n_ax, dn));
      const float d2 = dot3(pp, pp);
      if (d2 < (0.006f * hs) * (0.006f * hs)) {
        const float w = std::exp(-d2 / ((0.003f * hs) * (0.003f * hs)));
        dn_s += dn * w; ws += w;
      }
    }
    if (ws > 1e-5f) s.apex = add3(s.apex, mul3(s.n_ax, dn_s / ws));
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!in_nac_zone[i]) continue;
    const V3 p = rpos(torso, i);
    float rm = 99.0f;
    for (const auto& s : sites) {
      if (!s.valid || s.covered) continue;
      const V3 d = sub3(p, s.apex);
      rm = std::min(rm, std::hypot(dot3(d, s.t_ax), dot3(d, s.b_ax)) * 1000.0f * inv_hs);
    }
    min_r_mm[i] = rm;
  }

  // 6. Sculpt soft anatomical adult female NAC elevation (areola dome, subtle Montgomery, resting papilla)
  for (size_t i = 0u; i < nv; ++i) {
    if (!in_nac_zone[i]) continue;
    const V3 p = rpos(torso, i);
    for (const auto& s : sites) {
      if (!s.valid || s.covered) continue;
      const V3 d = sub3(p, s.apex);
      const float dn = dot3(d, s.n_ax);
      if (dn < -0.024f * hs || dn > 0.020f * hs) continue;
      const float x_mm = dot3(d, s.t_ax) * 1000.0f * inv_hs, y_mm = dot3(d, s.b_ax) * 1000.0f * inv_hs;
      const float r_mm = std::hypot(x_mm, y_mm);
      if (r_mm > 28.0f) continue;
      const NacGeomEval ev = eval_nac_geometry_mm(x_mm, y_mm, age_years);
      const float disp_m = ev.height_mm * 0.001f * hs;
      torso.positions[i * 3u] += s.n_ax.x * disp_m;
      torso.positions[i * 3u + 1u] += s.n_ax.y * disp_m;
      torso.positions[i * 3u + 2u] += s.n_ax.z * disp_m;
      const float ao_drop = ev.sulcus_w * 0.032f + ev.crease_w * 0.020f;
      if (ao_drop > 0.003f) {
        const float ao0 = static_cast<float>(torso.vertex_ao[i]) / 255.0f;
        torso.vertex_ao[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(clamp01(ao0 - ao_drop) * 255.0f)), 145, 252));
      }
      break;
    }
  }

  // Recompute sculpted normals inside NAC and smoothly blend back to exact original breast normals
  // across r in [17.5..24.5 mm] -> 100% invisible outer subdivision transition ring!
  {
    std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = torso.indices[t * 3u], b = torso.indices[t * 3u + 1u], c = torso.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv || (!in_nac_zone[a] && !in_nac_zone[b] && !in_nac_zone[c])) continue;
      const V3 fn = crs3(sub3(rpos(torso, b), rpos(torso, a)), sub3(rpos(torso, c), rpos(torso, a)));
      acc[a] = add3(acc[a], fn); acc[b] = add3(acc[b], fn); acc[c] = add3(acc[c], fn);
    }
    if (torso.normals.size() != nv * 3u) torso.normals.resize(nv * 3u, 0.0f);
    for (size_t i = 0u; i < nv; ++i) {
      if (!in_nac_zone[i] || len3(acc[i]) < 1e-11f) continue;
      const V3 sc_n = nrm3(acc[i], orig_nrm[i]);
      const float nb = smoothstep01(16.5f, 22.0f, min_r_mm[i]);
      const V3 nn = nrm3(add3(mul3(sc_n, 1.0f - nb), mul3(orig_nrm[i], nb)), orig_nrm[i]);
      torso.normals[i * 3u] = nn.x; torso.normals[i * 3u + 1u] = nn.y; torso.normals[i * 3u + 2u] = nn.z;
    }
    // 2-pass smooth normal relaxation strictly inside the periareolar collar (r in [14..22 mm]; 0.00 deg outside!)
    for (int p = 0; p < 2; ++p) {
      std::vector<V3> n_nxt(nv);
      for (size_t i = 0u; i < nv; ++i) {
        n_nxt[i] = rnrm(torso, i);
        if (!in_nac_zone[i] || loc_adj[i].empty() || min_r_mm[i] < 14.0f || min_r_mm[i] > 22.0f) continue;
        V3 av = n_nxt[i];
        for (uint32_t nb : loc_adj[i]) av = add3(av, rnrm(torso, nb));
        const float rw = smoothstep01(14.0f, 16.5f, min_r_mm[i]) * (1.0f - smoothstep01(19.5f, 22.0f, min_r_mm[i]));
        n_nxt[i] = nrm3(add3(mul3(n_nxt[i], 1.0f - 0.45f * rw), mul3(nrm3(av, n_nxt[i]), 0.45f * rw)), n_nxt[i]);
      }
      for (size_t i = 0u; i < nv; ++i) {
        if (!in_nac_zone[i]) continue;
        torso.normals[i * 3u] = n_nxt[i].x; torso.normals[i * 3u + 1u] = n_nxt[i].y; torso.normals[i * 3u + 2u] = n_nxt[i].z;
      }
    }
  }

  // 7. Split clean UV island for all NAC triangles (r < 32 mm) and encode exact local (nx, ny) -> [0.018..0.202]^2
  //    Boundary vertices are duplicated with bit-identical position & normal (0.000 mm crack, 0 cross-chart bleed!).
  std::vector<int8_t> tri_site(nt, -1);
  std::vector<uint8_t> used_outside(nv, 0u);
  std::vector<uint8_t> used_inside(nv, 0u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = torso.indices[t * 3u], b = torso.indices[t * 3u + 1u], c = torso.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    const V3 ctr = mul3(add3(add3(rpos(torso, a), rpos(torso, b)), rpos(torso, c)), 1.0f / 3.0f);
    int8_t matched = -1;
    for (int si = 0; si < 2; ++si) {
      const auto& s = sites[static_cast<size_t>(si)];
      if (!s.valid || s.covered) continue;
      const V3 d = sub3(ctr, s.apex);
      const float dn = dot3(d, s.n_ax);
      if (dn < -0.024f * hs || dn > 0.020f * hs) continue;
      const float r_mm = std::hypot(dot3(d, s.t_ax), dot3(d, s.b_ax)) * 1000.0f * inv_hs;
      if (r_mm < kNacPatchRadiusMm * 0.98f) {
        matched = static_cast<int8_t>(si);
        break;
      }
    }
    tri_site[t] = matched;
    if (matched >= 0) {
      used_inside[a] = 1u; used_inside[b] = 1u; used_inside[c] = 1u;
    } else {
      used_outside[a] = 1u; used_outside[b] = 1u; used_outside[c] = 1u;
    }
  }

  const bool has_n = (torso.normals.size() == nv * 3u);
  const bool has_ao = (torso.vertex_ao.size() == nv);
  const bool has_vm = (torso.vertex_material.size() == nv);
  const bool has_uv = (torso.vertex_uv.size() == nv * 2u);
  const bool has_fb = (torso.vertex_fiber_oct.size() == nv * 2u);
  const bool has_ja = (torso.vertex_joint_id.size() == nv);
  const bool has_jb = (torso.vertex_joint_id_b.size() == nv);
  const bool has_jw = (torso.vertex_joint_w_a.size() == nv);
  if (!has_uv) return;

  std::vector<uint32_t> remap(nv, 0xFFFFFFFFu);
  auto dup_vertex = [&](uint32_t src) -> uint32_t {
    if (remap[src] != 0xFFFFFFFFu) return remap[src];
    const uint32_t dst = static_cast<uint32_t>(torso.positions.size() / 3u);
    remap[src] = dst;
    torso.positions.push_back(torso.positions[src * 3u]);
    torso.positions.push_back(torso.positions[src * 3u + 1u]);
    torso.positions.push_back(torso.positions[src * 3u + 2u]);
    if (has_n) {
      torso.normals.push_back(torso.normals[src * 3u]);
      torso.normals.push_back(torso.normals[src * 3u + 1u]);
      torso.normals.push_back(torso.normals[src * 3u + 2u]);
    }
    if (has_ao) torso.vertex_ao.push_back(torso.vertex_ao[src]);
    if (has_vm) torso.vertex_material.push_back(torso.vertex_material[src]);
    torso.vertex_uv.push_back(torso.vertex_uv[src * 2u]);
    torso.vertex_uv.push_back(torso.vertex_uv[src * 2u + 1u]);
    if (has_fb) {
      torso.vertex_fiber_oct.push_back(torso.vertex_fiber_oct[src * 2u]);
      torso.vertex_fiber_oct.push_back(torso.vertex_fiber_oct[src * 2u + 1u]);
    }
    if (has_ja) torso.vertex_joint_id.push_back(torso.vertex_joint_id[src]);
    if (has_jb) torso.vertex_joint_id_b.push_back(torso.vertex_joint_id_b[src]);
    if (has_jw) torso.vertex_joint_w_a.push_back(torso.vertex_joint_w_a[src]);
    return dst;
  };

  for (size_t t = 0u; t < nt; ++t) {
    const int8_t si = tri_site[t];
    if (si < 0) continue;
    const auto& s = sites[static_cast<size_t>(si)];
    for (size_t k = 0u; k < 3u; ++k) {
      uint32_t vi = torso.indices[t * 3u + k];
      if (vi < nv && used_outside[vi]) {
        vi = dup_vertex(vi);
        torso.indices[t * 3u + k] = vi;
      }
      const V3 p = rpos(torso, vi);
      const V3 d = sub3(p, s.apex);
      const float x_mm = dot3(d, s.t_ax) * 1000.0f * inv_hs;
      const float y_mm = dot3(d, s.b_ax) * 1000.0f * inv_hs;
      const float nx = clampf(x_mm / kNacPatchRadiusMm, -0.99f, 0.99f);
      const float ny = clampf(y_mm / kNacPatchRadiusMm, -0.99f, 0.99f);
      torso.vertex_uv[vi * 2u + 0u] = kNacUvCenterU + nx * kNacUvHalf;
      torso.vertex_uv[vi * 2u + 1u] = kNacUvCenterV + ny * kNacUvHalf;
    }
  }
#else
  (void)skel; (void)torso; (void)age_years; (void)hs; (void)is_male_skin;
#endif
}

}  // namespace bs::render::hannah_skin_detail
