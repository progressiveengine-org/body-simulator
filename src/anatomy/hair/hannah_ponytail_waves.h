// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic young-adult Hannah Moeller (`HighPonytail`, age < 60y) hair
 * geometry helpers:
 *   1. Coherent silky scalloped frontal & temporal hairline ribbon generator
 *      (eliminates sub-pixel Monte Carlo forehead stipple and bare hairline gaps).
 *   2. Unified 10-macro-lock layered S-wave multi-tonal Scandinavian honey-ash
 *      blonde ponytail trajectory, cross-section bloom, tip feathering, and
 *      integrated front-view peeking wavy locks (preserving inverted gravity drape
 *      for `hannah_vertical_split` and XPBD/animator compatibility).
 *   3. Delicate studio-lit face-framing temple/ear wisps and backlit crown halo.
 *
 * Strictly gated to non-morph young-adult HighPonytail builds; zero impact on
 * Lukas, Kira, Sabine, geriatric (>= 60y), or `preserve_morph_topology` builds.
 */
#pragma once

#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy::hair_detail {

// Shared curve primitives from `hair_primitives.cpp`.
V3 geodesic_slerp_dir(const V3& u0, const V3& u1, float t) noexcept;
void smooth_hair_spine_c2(std::vector<V3>& spine, int passes);
void eval_ponytail_combed_ribbon(float phi_c, float& out_lock_frac, float& out_lock_crest) noexcept;

// Forward declarations of helpers in `hannah_hairline_wisps.h`.
bool is_hannah_young_ponytail(const HairBuildState& st, const ScalpStyleConfig& cfg) noexcept;
float hannah_oval_hairline_recess_y(const HairBuildState& st, float px) noexcept;
float hannah_temple_front_z(const HairBuildState& st, float py) noexcept;
bool hannah_is_ear_pinna_vert(const HairBuildState& st, size_t vi) noexcept;
float eval_hannah_crown_organic_lat_wave(const HairBuildState& st,
                                         const V3& root_p,
                                         uint32_t seed,
                                         float t,
                                         float front_z_w) noexcept;
void eval_hannah_ponytail_frame_grav(const V3& tie_pt,
                                     const V3& tie_dir_h,
                                     float t_len,
                                     float arch_scale,
                                     float hs,
                                     float u,
                                     const V3& grav_local_dir,
                                     V3& out_center,
                                     V3& out_n_out) noexcept;
V3 push_outside_neck_and_thorax(const HairBuildState& st, V3 q, float extra_clr_m) noexcept;

/// Safe lateral unit tangent orthogonal to an upward/radial vector.
inline V3 hannah_safe_lat(const V3& v) noexcept {
  const V3 ref = (std::fabs(v.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{0.0f, 0.0f, -1.0f};
  return norm3(cross3(v, ref));
}

/// Radial projection onto the head collider with positive outward skin clearance.
inline V3 hannah_snap_skull(const HairBuildState& st, const V3& p, float clr_m) noexcept {
  const V3 d = p - st.collider.center;
  const float r = len3(d);
  if (r < 1e-4f) return p;
  const V3 u = d * (1.0f / r);
  return st.collider.center + u * (st.collider.query_radius(u) + clr_m);
}

/// Graduated frontal setback (2..15.5 mm) for young Hannah Layer A/B roots so dense bulk scalp
/// clumps ramp softly behind the silky frontal hairline transition (eliminates straight buzz-cut rim).
inline float eval_hannah_frontal_setback_m(uint32_t seed, float h_scale, bool is_guide) noexcept {
  const float r = rand01(seed + (is_guide ? 29u : 17u));
  const float micro = rand_signed(seed + 53u) * 0.0018f;
  // Set bulk Layer A/B strand tubes 4.5..22 mm behind the leading hairline edge so the foremost
  // forehead margin transitions purely through silky flush fine curves (zero comb-tooth stubs!).
  return std::max(0.0038f, (is_guide ? 0.0052f : 0.0046f) + (is_guide ? 0.0170f : 0.0160f) * std::pow(r, 0.76f) + micro) * h_scale;
}

/// Strictly non-negative root stagger for young Hannah Layer B children everywhere
/// (prevents negative-tangent downward spikes along the nape and forward temple dots).
inline float eval_hannah_child_root_stagger_m(uint32_t cseed, float front_edge, float h_scale) noexcept {
  return rand01(cseed + 17u) * (0.0024f + 0.0046f * front_edge) * h_scale;
}

/// Parameters for one silky layered S-wave strand inside Hannah's unified 10-macro-lock ponytail.
struct HannahWaveLockParams {
  uint32_t macro_id = 0u;
  bool is_core = false;
  bool is_peek_lock = false;
  bool is_fly = false;
  float p_ang = 0.0f;
  float cx0 = 0.0f;
  float cy0 = 0.0f;
  float t_len = 0.28f;
  float arch_scale = 0.044f;
  float underside_01 = 0.0f;
  float rib_u_tan = 0.0f;
  float rib_u_rad = 0.0f;
  float rib_half_w = 0.006f;
  float rib_half_t = 0.0028f;
  float rib_twist = 0.0f;
  float helix_drift = 0.0f;
  float macro_wave_freq = 1.9f;
  float macro_wave_ph = 0.0f;
  float macro_wave_amp_x = 0.015f;
  float macro_wave_amp_z = 0.010f;
  float macro_lat_bias = 0.0f;
  float macro_fwd_z = 0.0f;
  float tip_curl_x = 0.0f;
  float tip_curl_z = 0.0f;
  float sub_wx_off = 0.0f;
  float sub_wz_off = 0.0f;
  float sub_ph_j = 0.0f;
  float fib_ox = 0.0f;
  float fib_oz = 0.0f;
  float fib_ph_j = 0.0f;
  float ao_root = 0.44f;
  float ao_tip = 0.78f;
  float strand_jitter = 0.0f;
  float lock_tone_01 = 0.5f;
};

/// Synthesizes deterministic, photographically layered 12-core + 12-macro-lock 360-deg S-wave
/// ponytail parameters calibrated to `back_body_white_swimsuit_2k.png`, `head_back_transparent_background_2k.png`,
/// and `07_apt_hannah_bathroom_mirror.png` (zero vertical midline split gap from every back/side angle!).
inline HannahWaveLockParams make_hannah_wave_lock_params(
    size_t ti,
    uint32_t seed,
    float h_scale) noexcept {
  HannahWaveLockParams wp{};
  constexpr uint32_t kCoreLocks = 12u;
  constexpr uint32_t kMacroWaveLocks = 12u;
  constexpr uint32_t kRibbonsPerMacro = 3u;  // 36 full-360 outer S-wave ribbons + 12 lush central core = 48 primary locks.
  constexpr uint32_t kPrimaryLocks = kCoreLocks + kMacroWaveLocks * kRibbonsPerMacro;
  constexpr uint32_t kSubPerPrimary = 3u;

  const uint32_t p_id = static_cast<uint32_t>(ti % kPrimaryLocks);
  const uint32_t sub_id = static_cast<uint32_t>((ti / kPrimaryLocks) % kSubPerPrimary);
  const uint32_t pseed = 0x9C31u + p_id * 2654435761u;
  const uint32_t sub_seed = pseed ^ static_cast<uint32_t>((sub_id + 1u) * 2246822519u);

  wp.is_core = (p_id < kCoreLocks);
  wp.macro_id = wp.is_core ? 0u : ((p_id - kCoreLocks) / kRibbonsPerMacro);
  const uint32_t rib_in_macro = wp.is_core ? p_id : ((p_id - kCoreLocks) % kRibbonsPerMacro);
  const uint32_t mseed = 0x71E3u + wp.macro_id * 374761393u;

  // Continuous 360-deg bilateral fan choreography (<= 14 mm neighbor spacing -> zero vertical split gap
  // in Back view, while outer +X (0, 1, 11) and -X (6, 7, 8) locks peek visibly behind BOTH sides of the neck!):
  static constexpr float kMacroAng[kMacroWaveLocks] = {
      -0.18f, 0.34f, 0.86f, 1.38f, 1.90f, 2.42f, 2.94f, -2.82f, -2.30f, -1.78f, -1.24f, -0.70f,
  };
  static constexpr float kMacroLatBias[kMacroWaveLocks] = {
      0.056f, 0.046f, 0.028f, 0.011f, 0.000f, -0.024f, -0.052f, -0.056f, -0.036f, -0.011f, 0.022f, 0.042f,
  };
  static constexpr float kMacroLen[kMacroWaveLocks] = {
      0.282f, 0.302f, 0.318f, 0.330f, 0.336f, 0.324f, 0.298f, 0.280f, 0.306f, 0.322f, 0.316f, 0.286f,
  };
  static constexpr float kMacroTone[kMacroWaveLocks] = {
      0.78f, 0.72f, 0.86f, 0.56f, 0.88f, 0.60f, 0.82f, 0.66f, 0.52f, 0.74f, 0.64f, 0.76f,
  };
  static constexpr float kMacroWaveFreq[kMacroWaveLocks] = {
      1.24f, 1.34f, 1.44f, 1.32f, 1.42f, 1.48f, 1.36f, 1.30f, 1.16f, 1.26f, 1.40f, 1.22f,
  };
  // Coherent phase progression prevents neighboring central macro-locks from parting anti-phase!
  static constexpr float kMacroWavePhase[kMacroWaveLocks] = {
      0.40f, 0.90f, 1.40f, 1.85f, 2.30f, 2.75f, 3.20f, 3.65f, 1.60f, 2.10f, 1.15f, 0.68f,
  };
  static constexpr float kMacroTipCurlX[kMacroWaveLocks] = {
      -0.0135f, -0.0105f, -0.0055f, -0.0040f, 0.0038f, 0.0052f, 0.0115f, 0.0140f, 0.0095f, 0.0038f, -0.0048f, -0.0115f,
  };

  if (wp.is_core) {
    wp.p_ang = static_cast<float>(p_id) * (2.0f * kPi / static_cast<float>(kCoreLocks)) +
               0.28f + rand_signed(pseed + 1u) * 0.14f;
    wp.lock_tone_01 = 0.34f + 0.34f * rand01(pseed + 15u);
  } else {
    const float rib_off = (static_cast<float>(rib_in_macro) - 1.0f) * 0.14f;
    wp.p_ang = kMacroAng[wp.macro_id] + rib_off + rand_signed(pseed + 1u) * 0.08f;
    wp.lock_tone_01 = clamp01(kMacroTone[wp.macro_id] + (static_cast<float>(rib_in_macro) - 1.0f) * 0.07f +
                              rand_signed(pseed + 15u) * 0.06f);
  }

  wp.is_peek_lock = (!wp.is_core && (wp.macro_id == 0u || wp.macro_id == 1u || wp.macro_id == 11u ||
                                     wp.macro_id == 6u || wp.macro_id == 7u));
  wp.underside_01 = smoothstep01(0.18f, -0.78f, std::sin(wp.p_ang));
  wp.is_fly = (!wp.is_core && wp.underside_01 < 0.35f && (ti % 54u == 0u));

  // Cinched tightly inside the matte-black hair elastic (`r_col_lim = 0.0166 m < r_elastic = 0.0204 m`)
  // with lush central core coverage from r = 0..9.5 mm so zero empty core seam can open!
  const float p_rr = (wp.is_core ? (0.0008f + 0.0086f * std::sqrt(rand01(pseed + 2u)))
                                 : (0.0076f + 0.0072f * std::sqrt(rand01(pseed + 2u)))) * h_scale;
  const float sub_ang = static_cast<float>(sub_id) * (2.0f * kPi / static_cast<float>(kSubPerPrimary)) +
                        rand_signed(sub_seed + 1u) * 0.32f;
  const float sub_off_r = (0.0018f + 0.0012f * rand01(sub_seed + 2u)) * h_scale;
  const float fib_ang = rand01(seed + 1u) * 2.0f * kPi;
  const float fib_rr = std::sqrt(rand01(seed + 2u)) * (wp.is_fly ? 0.0020f : 0.0014f) * h_scale;

  const float cx_raw = (std::cos(wp.p_ang) * p_rr + std::cos(sub_ang) * (sub_off_r * 0.42f) +
                        std::cos(fib_ang) * fib_rr) * 1.04f;
  const float cy_raw = (std::sin(wp.p_ang) * p_rr + std::sin(sub_ang) * (sub_off_r * 0.40f) +
                        std::sin(fib_ang) * fib_rr) * 0.94f;
  const float r_lim = 0.0166f * h_scale;
  const float r_len = std::sqrt(cx_raw * cx_raw + cy_raw * cy_raw);
  const float r_sc = (r_len > r_lim) ? (r_lim / r_len) : 1.0f;
  wp.cx0 = cx_raw * r_sc;
  wp.cy0 = cy_raw * r_sc;

  wp.rib_u_tan = (static_cast<float>(sub_id) - 1.0f) * 0.46f + rand_signed(seed + 11u) * 0.50f;
  wp.rib_u_rad = rand_signed(seed + 12u) * 0.72f;
  wp.rib_half_w = (wp.is_core ? (0.0092f + 0.0036f * rand01(pseed + 12u))
                              : (0.0080f + 0.0046f * rand01(pseed + 12u))) * h_scale;
  wp.rib_half_t = (wp.is_core ? 0.0040f : (0.0030f + 0.0018f * rand01(pseed + 13u))) * h_scale;
  wp.rib_twist = (wp.is_core ? 0.65f : 1.35f) * rand_signed(pseed + 11u);
  wp.helix_drift = wp.is_core ? (0.18f * rand_signed(pseed + 19u))
                              : (0.34f * rand_signed(mseed + 19u) + 0.14f * rand_signed(pseed + 19u));

  // Layered feathery lock lengths: lush central core & wavy central locks reach ~29.5-32.5 cm,
  // lateral locks layer gracefully at 27.5-31.5 cm with soft overlapping feathered tips.
  const float base_len = wp.is_core
                             ? (0.294f + 0.024f * rand01(pseed + 3u))
                             : (kMacroLen[wp.macro_id] + (static_cast<float>(rib_in_macro) - 1.0f) * 0.010f +
                                0.012f * rand_signed(pseed + 3u));
  const float sub_len = base_len * (0.950f + 0.060f * rand01(sub_seed + 3u) -
                                    0.032f * std::min(1.0f, wp.rib_u_tan * wp.rib_u_tan));
  wp.t_len = sub_len * (wp.is_fly ? (0.80f + 0.20f * rand01(seed + 3u))
                                  : (0.96f + 0.05f * rand01(seed + 3u))) * h_scale;
  wp.arch_scale = wp.is_core ? 0.041f : (0.045f + 0.008f * std::max(0.0f, std::sin(wp.p_ang)));

  // Coherent S-wave oscillation shared across each macro-lock & central core (keeps full cohesive silhouette).
  wp.macro_wave_freq = wp.is_core ? (1.28f + 0.16f * rand01(pseed + 6u))
                                  : (kMacroWaveFreq[wp.macro_id] + 0.06f * rand_signed(pseed + 6u));
  wp.macro_wave_ph = wp.is_core ? (1.45f + rand_signed(pseed + 5u) * 0.55f)
                                : (kMacroWavePhase[wp.macro_id] + 0.18f * rand_signed(pseed + 5u));
  wp.macro_wave_amp_x = (wp.is_core ? (0.0078f + 0.0034f * rand01(pseed + 7u))
                                    : (0.0102f + 0.0048f * rand01(mseed + 7u) + 0.0016f * rand01(pseed + 7u))) * h_scale;
  wp.macro_wave_amp_z = (wp.is_core ? (0.0038f + 0.0018f * rand01(pseed + 8u))
                                    : (0.0052f + 0.0028f * rand01(mseed + 8u))) * h_scale;
  wp.macro_lat_bias = (wp.is_core ? (0.0042f * rand_signed(pseed + 21u))
                                  : (kMacroLatBias[wp.macro_id] + 0.0036f * rand_signed(pseed + 21u))) * h_scale;
  // Gentle upper-neck forward drape on outer bilateral locks (fades above scapular blades so zero torso
  // poke-through occurs while soft wavy locks remain clearly visible behind BOTH sides of the neck!).
  const float fwd_grad =
      wp.is_core
          ? 0.002f
          : ((wp.macro_id == 0u || wp.macro_id == 11u)
                 ? 0.014f
                 : ((wp.macro_id == 6u || wp.macro_id == 7u)
                        ? 0.012f
                        : ((wp.macro_id == 1u || wp.macro_id == 8u)
                               ? 0.010f
                               : ((wp.macro_id == 2u || wp.macro_id == 10u || wp.macro_id == 5u) ? 0.006f
                                                                                                 : 0.002f * rand01(mseed + 23u)))));
  wp.macro_fwd_z = fwd_grad * h_scale;
  wp.tip_curl_x = (wp.is_core ? 0.0f : (kMacroTipCurlX[wp.macro_id] + 0.0028f * rand_signed(pseed + 25u))) * h_scale;
  wp.tip_curl_z = (wp.is_core ? 0.0022f : (0.0018f + 0.0028f * rand01(mseed + 27u))) * h_scale;

  wp.sub_wx_off = std::cos(sub_ang) * sub_off_r * 0.92f;
  wp.sub_wz_off = std::sin(sub_ang) * sub_off_r * 0.78f;
  wp.sub_ph_j = rand_signed(sub_seed + 5u) * 0.10f;
  wp.fib_ox = rand_signed(seed + 4u);
  wp.fib_oz = rand_signed(seed + 5u);
  wp.fib_ph_j = rand_signed(seed + 16u) * 0.06f;

  // Harmonized Scandinavian medium honey-ash blonde depth matching the scalp top & crown:
  //   - Core & underside: warm medium-ash shadows (`0.52..0.64`) with rich multi-tonal depth.
  //   - Outer sunlit S-wave ribbons: honey-ash blonde (`0.60..0.76`) capped strictly below the
  //     chalky-white backlit TT blowout band (`<= 0.76`, peeking front locks `<= 0.72`!).
  const float rib_valley_01 = clamp01(wp.rib_u_tan * wp.rib_u_tan);
  const float rib_inner_01 = clamp01(0.5f * (1.0f - wp.rib_u_rad));
  const float back_outer_01 = smoothstep01(-0.20f, 0.85f, std::sin(wp.p_ang));
  if (wp.is_core) {
    wp.ao_root = clampf(0.52f + 0.055f * wp.lock_tone_01 + 0.020f * rand_signed(pseed + 9u), 0.50f, 0.60f);
    wp.ao_tip = clampf(0.60f + 0.090f * wp.lock_tone_01 + 0.025f * wp.rib_u_rad, 0.56f, 0.71f);
  } else {
    const float crest_01 = clamp01((1.0f - 0.28f * rib_valley_01) * (1.0f - 0.30f * rib_inner_01) *
                                   (0.46f + 0.54f * wp.lock_tone_01) * (1.0f - 0.40f * wp.underside_01) +
                                   0.12f * back_outer_01);
    const float peek_cap = wp.is_peek_lock ? 0.725f : 0.765f;
    wp.ao_root = clampf(0.53f + 0.095f * crest_01 - 0.025f * wp.underside_01 +
                        0.022f * rand_signed(pseed + 9u), 0.505f, 0.65f);
    wp.ao_tip = clampf(0.605f + 0.145f * std::pow(crest_01, 0.88f) - 0.035f * wp.underside_01 +
                       0.028f * rand_signed(pseed + 9u) + 0.018f * rand_signed(sub_seed + 4u),
                       0.56f, peek_cap);
  }
  wp.strand_jitter = rand_signed(seed + 7u) * 0.028f;
  return wp;
}

/// Evaluates one 3D point along a lush S-wave Hannah ponytail lock at normalized parameter `u in [0..1]`.
/// Preserves upright wavy bloom + left-neck peeking locks AND smooth inverted-gravity drape for
/// `hannah_vertical_split` (`inv_grav_w > 0`).
inline V3 eval_hannah_wave_ponytail_point(
    const HairBuildState& st,
    const HannahWaveLockParams& wp,
    const V3& eff_tie_pt,
    const V3& tie_dir_h,
    const V3& pe1,
    const V3& grav_local,
    float inv_grav_w,
    float u) noexcept {
  const float hs = st.h_scale;
  V3 c_u{}, n_out{};
  eval_hannah_ponytail_frame_grav(eff_tie_pt, tie_dir_h, wp.t_len, wp.arch_scale, hs, u, grav_local, c_u, n_out);

  // Fullness envelope matching `back_body_white_swimsuit_2k.png`:
  //   - Tightly cinched at `u = 0..0.09` inside the matte-black elastic tie.
  //   - Plush rounded bloom in upper-mid tail (`u = 0.14..0.72`, wider & fuller than narrow broomstick!).
  //   - Each macro-lock tapers cleanly in cross-section near the feathery golden tips (`u = 0.72..1.0`)
  //     while keeping its S-wave center offset so the bottom reads as layered wavy locks, not a spear!
  const float exit_bloom = smoothstep01(0.06f, 0.34f, u);
  const float mid_belly = std::sin(std::min(1.0f, u * 1.15f) * 0.5f * kPi) *
                          (1.0f - 0.18f * smoothstep01(0.66f, 1.0f, u));
  const float tip_env = smoothstep01(0.62f, 1.0f, u);

  // Keep bundle cohesive & lush through mid-tail, converging softly across the lower third (`u > 0.68`)
  // into a soft feathered multi-lock brush (never a pinched spear) while holding full bilateral neck peek!
  const float inv_tight = 1.0f - 0.36f * inv_grav_w;
  const float lower_taper = smoothstep01(0.62f, 1.0f, u);
  const float sx_u = (1.0f + 0.86f * mid_belly - 0.28f * lower_taper) * inv_tight;
  const float sz_u = (0.92f + 0.34f * mid_belly - 0.20f * tip_env) * inv_tight;

  const float h_ang = wp.helix_drift * smoothstep01(0.10f, 0.94f, u);
  const float ch = std::cos(h_ang);
  const float sh = std::sin(h_ang);
  const float rot_x = wp.cx0 * ch - wp.cy0 * sh;
  const float rot_y = wp.cx0 * sh + wp.cy0 * ch;

  // Individual ribbon lock cross-section blooms plushly mid-tail and stays soft & feathered near tips
  // so neighboring locks overlap into a layered salon brush instead of a narrow pinched spear!
  const float rib_taper = (0.44f + 0.76f * std::sin(std::min(1.0f, u * 1.14f) * 0.5f * kPi)) *
                          (1.0f - 0.38f * smoothstep01(0.72f, 1.0f, u));
  const float tw_a = wp.p_ang + h_ang + wp.rib_twist * u;
  const float rib_dx = (-std::sin(tw_a) * (wp.rib_u_tan * wp.rib_half_w) +
                        std::cos(tw_a) * (wp.rib_u_rad * wp.rib_half_t)) * rib_taper * inv_tight;
  const float rib_dn = (std::cos(tw_a) * (wp.rib_u_tan * wp.rib_half_w) +
                        std::sin(tw_a) * (wp.rib_u_rad * wp.rib_half_t)) * rib_taper * 0.72f * inv_tight;

  // Coherent layered S-waves starting gracefully below the upper arch (`u = 0.14..1.0`): wider organic
  // lateral flow for back-view waviness and gentler Z undulation so side profile flows instead of zigzagging.
  const float wave_env = smoothstep01(0.12f, 0.44f, u) * (1.0f - 0.30f * smoothstep01(0.68f, 1.0f, u));
  const float global_wx = std::sin(u * 1.45f * kPi + 0.30f) * 0.0062f * wave_env * hs * inv_tight;
  const float global_wz = std::cos(u * 1.15f * kPi + 0.30f) * 0.0026f * wave_env * hs * inv_tight;
  const float lock_wx = std::sin(u * wp.macro_wave_freq * kPi + wp.macro_wave_ph + wp.sub_ph_j * wave_env) *
                        wp.macro_wave_amp_x * wave_env * inv_tight;
  const float lock_wz = std::cos(u * (wp.macro_wave_freq * 0.90f) * kPi + wp.macro_wave_ph + wp.sub_ph_j * wave_env) *
                        wp.macro_wave_amp_z * wave_env * inv_tight;
  // Secondary higher-harmonic gentle bounce wave for organic salon curl movement in mid-lower tail.
  const float bounce_x = std::sin(u * (wp.macro_wave_freq * 1.45f) * kPi + wp.macro_wave_ph * 1.3f) *
                         (wp.is_core ? 0.0008f : 0.0018f) * smoothstep01(0.32f, 0.78f, u) *
                         (1.0f - 0.40f * smoothstep01(0.70f, 1.0f, u)) * hs * inv_tight;
  const float micro_w = std::sin(u * 2.4f * kPi + wp.macro_wave_ph + wp.fib_ph_j) *
                        (wp.is_fly ? 0.0018f : 0.00045f) * wave_env * hs;

  // Macro-lock spread: smooth ramp below occiput (no ear ballooning), full 100% bilateral peek across
  // upper + mid neck (`u in [0.40..0.66]`), then gentle soft feathered convergence on lower third
  // with wispy micro-splay so tips read as lush layered waves (zero rigid spear-tip!).
  const float up_w = 1.0f - inv_grav_w;
  const float tip_conv = smoothstep01(0.68f, 1.00f, u);
  const float conv_k = wp.is_peek_lock ? 0.34f : 0.22f;
  const float spread_env = smoothstep01(0.18f, 0.46f, u) * (1.0f - conv_k * tip_conv);
  const float tip_splay = smoothstep01(0.74f, 1.00f, u) * up_w;
  const float end_flutter = std::sin(wp.macro_wave_ph * 1.7f + static_cast<float>(wp.macro_id) * 0.9f) *
                            0.0048f * hs * tip_splay;
  const float lat_spread = wp.macro_lat_bias * (spread_env + 0.26f * tip_splay) * up_w +
                           wp.tip_curl_x * tip_conv * up_w + end_flutter;
  const float fwd_drape = wp.macro_fwd_z * smoothstep01(0.14f, 0.46f, u) *
                              (1.0f - 0.68f * smoothstep01(0.56f, 0.96f, u)) * up_w +
                          wp.tip_curl_z * tip_env * tip_env * up_w;

  const float sub_env = (0.30f + 0.70f * std::sin(u * kPi * 0.88f)) * (1.0f - 0.74f * smoothstep01(0.60f, 1.0f, u));
  const float fib_env = wp.is_fly
                            ? (0.35f + 0.75f * u)
                            : ((0.22f + 0.78f * std::sin(u * kPi * 0.88f)) * (1.0f - 0.78f * smoothstep01(0.58f, 1.0f, u)));
  const float fib_amp_x = (wp.is_fly ? 0.0040f : 0.0016f) * hs;
  const float fib_amp_n = (wp.is_fly ? 0.0032f : 0.0014f) * hs;
  const float under_tuck_n = 0.0024f * wp.underside_01 * smoothstep01(0.16f, 0.80f, u) * hs;

  const float full_off_x = rot_x * sx_u + lat_spread + global_wx + lock_wx + bounce_x +
                           rib_dx + wp.sub_wx_off * sub_env + wp.fib_ox * fib_amp_x * fib_env + micro_w;
  const float full_off_n = rot_y * sz_u + under_tuck_n + rib_dn +
                           wp.sub_wz_off * sub_env + wp.fib_oz * fib_amp_n * fib_env;

  // Tightly gather all ponytail roots inside the hidden interior of the black elastic cuff (`u = 0`)
  // slightly to the +X (left) side of the tie centroid so pose-deform gravity draping in inverted
  // vertical split keeps 100% of locks unified into ONE cohesive ponytail (zero twin-pigtail split!),
  // then flare smoothly to full symmetric 360-deg fullness right at the elastic exit (`u >= 0.055`).
  const float entry_open = smoothstep01(0.0f, 0.055f, u);
  const float pin_off_x = (0.0034f * hs) + rot_x * 0.10f;
  const float pin_off_n = rot_y * 0.35f;
  const float off_x = pin_off_x * (1.0f - entry_open) + full_off_x * entry_open;
  const float off_n = pin_off_n * (1.0f - entry_open) + full_off_n * entry_open;

  V3 q = c_u + pe1 * off_x + n_out * off_n + V3{0.0f, 0.0f, (global_wz + lock_wz + fwd_drape) * entry_open};

  // Strict radial cinching through the matte-black hair elastic (`u < 0.14`) so the black cuff stays crisp & uncovered!
  if (u < 0.14f) {
    const float tc = smoothstep01(0.02f, 0.14f, u);
    const float r_cap = (0.0170f + 0.0360f * tc * tc) * hs;
    const V3 rel_t = q - eff_tie_pt;
    const V3 perp_t = rel_t - tie_dir_h * dot3(rel_t, tie_dir_h);
    const float r_perp = len3(perp_t);
    if (r_perp > r_cap) q = q + perp_t * ((r_cap / r_perp) - 1.0f);
  }
  (void)exit_bloom;
  return q;
}

/// Emits Hannah's coherent silky scalloped frontal hairline ribbons & bundled golden baby-hair
/// sweeps (replaces uncorrelated 15 um forehead stubble dots -> ZERO grainy forehead band!) plus
/// delicate sunlit backlit crown halo strands matching `head_natural_background.png` & `Side_view_left_head-part_2k.png`.
inline void emit_hannah_silky_frontal_hairline_ribbons(HairBuildState& st,
                                                       ProceduralBoneMesh& scalp_mesh,
                                                       const V3& tie_pt) {
  const float hs = st.h_scale;
  const V3 u1 = norm3(tie_pt - st.head_c);
  const float off1 = std::max(0.001f * hs, len3(tie_pt - st.head_c) - st.collider.query_radius(u1));

  std::vector<uint32_t> fh_verts;
  fh_verts.reserve(512u);
  for (size_t i = 0u; i < st.nv; ++i) {
    if (hannah_is_ear_pinna_vert(st, i)) continue;
    const V3& p = st.f_pos[i];
    if (p.z > st.head_c.z + 0.016f * hs && std::fabs(p.x) < 0.068f * hs &&
        p.y > st.live_eye_l.y + 0.026f * hs) {
      const float y_arch = hannah_oval_hairline_recess_y(st, p.x);
      if (p.y >= y_arch - 0.008f * hs && p.y <= y_arch + 0.020f * hs) {
        fh_verts.push_back(static_cast<uint32_t>(i));
      }
    }
  }
  if (fh_verts.empty()) return;

  std::vector<V3> sp;
  std::vector<V3> fsp;
  sp.reserve(16u);
  fsp.reserve(16u);

  // 1a. Soft Graduated 15 mm Frontal Lock-Root Ribbons:
  //     ~540 guide ribbons x 4 tightly bundled silky fibers emerging smoothly across a 15 mm graduated
  //     forehead transition zone with light blonde roots matching the scalp (zero dark buzz-cut rim!).
  const int n_ribbons = static_cast<int>(std::max(220.0f, 540.0f * st.dens_sc));
  for (int ri = 0; ri < n_ribbons; ++ri) {
    const uint32_t rseed = 0xA217u + static_cast<uint32_t>(ri * 2654435761u);
    const uint32_t vi = fh_verts[(static_cast<size_t>(ri) * 747796405u) % fh_verts.size()];
    const V3 rn = st.f_nrm[vi];
    const V3 up_back = norm3(V3{0.0f, 0.72f, -0.69f} - rn * dot3(V3{0.0f, 0.72f, -0.69f}, rn));
    const V3 lat_j = hannah_safe_lat(rn);
    const float y_arch = hannah_oval_hairline_recess_y(st, st.f_pos[vi].x);
    const float dy_pull = clampf(y_arch - st.f_pos[vi].y, -0.009f * hs, 0.011f * hs);

    // Organize frontal emergence into organic scalloped ribbon clusters across forehead width.
    const float x_norm = clampf(st.f_pos[vi].x / (0.064f * hs), -1.0f, 1.0f);
    const float phi_fr = std::atan2(st.f_pos[vi].x, st.f_pos[vi].z - st.head_c.z + 1e-4f);
    float lock_frac = 0.0f;
    float lock_crest = 0.0f;
    eval_ponytail_combed_ribbon(phi_fr, lock_frac, lock_crest);

    // Graduated 18 mm frontal root stagger with delicate organic multi-frequency feathering
    // (eliminates any periodic comb-tooth rhythm along the leading forehead hairline edge!).
    const float stag_u = std::pow(rand01(rseed + 1u), 0.78f);
    const float micro_stag = (0.0020f * std::sin(st.f_pos[vi].x * 92.0f + 0.6f) +
                              0.0013f * std::cos(st.f_pos[vi].x * 215.0f - 0.9f) +
                              rand_signed(rseed + 11u) * 0.0014f) * hs;
    const float stag = (-0.0014f + 0.0172f * stag_u) * hs + micro_stag;
    const float lead_smooth = smoothstep01(0.08f, 0.44f, stag_u);
    const float lat_off = (rand_signed(rseed + 2u) * 0.0040f - lock_frac * 0.0014f * lead_smooth) * hs;
    const V3 r0_surf = st.f_pos[vi] + up_back * (dy_pull * 0.90f + stag) + lat_j * lat_off;
    const V3 r0 = hannah_snap_skull(st, r0_surf, 0.00046f * hs);
    const V3 u0 = norm3(r0 - st.head_c);

    const float sweep_frac = 0.56f + 0.38f * rand01(rseed + 3u);
    const float sx = (r0.x >= -0.002f * hs) ? 1.0f : -1.0f;
    const float lat_corner = smoothstep01(0.014f * hs, 0.056f * hs, std::fabs(r0.x));
    const float lat_arc = sx * (0.0026f + 0.0054f * lat_corner) * hs;
    const float wph = rand01(rseed + 4u) * 2.0f * kPi;
    const float loft_t = (0.0016f + 0.0016f * std::max(0.0f, lock_crest) + 0.0008f * rand01(rseed + 5u)) * hs;

    sp.clear();
    sp.push_back(r0);
    constexpr int kRS = 9;
    for (int k = 1; k <= kRS; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kRS);
      const float t = u * sweep_frac;
      const V3 dt = geodesic_slerp_dir(u0, u1, t);
      // Keep front 20..25 mm silky flush against forehead skin (`loft_env == 0` for `u < 0.24`),
      // then blend smoothly into the brushed-back crown volume behind the hairline!
      const float root_lift = smoothstep01(0.12f, 0.42f, u);
      const float env = std::sin(u * kPi);
      const float loft_env = env * smoothstep01(0.24f, 0.56f, u);
      const float r_off = (0.00046f + 0.00072f * root_lift) * hs + off1 * (t * t) * 0.45f + loft_t * loft_env;
      const float org_lat = eval_hannah_crown_organic_lat_wave(st, r0, rseed, t, 1.0f);
      V3 q = st.head_c + dt * (st.collider.query_radius(dt) + r_off) +
             hannah_safe_lat(dt) * (lat_arc * std::sin(u * kPi * 0.85f) - lock_frac * 0.0020f * loft_env * hs +
                                    org_lat * 0.85f + std::sin(u * 1.7f * kPi + wph) * 0.00085f * env * hs);
      sp.push_back(st.collider.push_outside(st.deflect_around_auricles(q), (0.00048f + 0.00050f * root_lift) * hs));
    }
    smooth_hair_spine_c2(sp, 2);
    for (size_t k = 1u; k + 1u < sp.size(); ++k) {
      sp[k] = st.collider.push_outside(st.deflect_around_auricles(sp[k]), 0.00050f * hs);
    }

    const uint8_t rmat = st.pick_strand_mat(rseed, r0, false);
    // Luminous Scandinavian ash-blonde frontal root lightness matching scalp & forehead transition
    // (leading frontal edge gently lighter so ZERO dark buzz-cut rim ever appears!).
    const float tone_crest = 0.5f + 0.5f * lock_crest;
    const float lead_soft = (1.0f - stag_u) * 0.055f;
    const float temple_gold = 0.045f * lat_corner;
    const float ao0 = clampf(0.55f + 0.09f * tone_crest + lead_soft + temple_gold + rand_signed(rseed + 6u) * 0.025f, 0.52f, 0.71f);
    const float ao1 = clampf(0.64f + 0.10f * tone_crest + temple_gold + rand_signed(rseed + 7u) * 0.03f, 0.59f, 0.76f);
    (void)x_norm;

    // Emit volume strand tubes strictly behind the leading 5 mm hairline transition so the foremost edge
    // consists solely of silky fine tapered curves (zero comb-like vertical bristle stubs!).
    if ((ri % 3) == 0 && stag_u > 0.30f) {
      emit_tapered_strand_tube(scalp_mesh, sp, 0.00024f * st.shaft_scale * hs, 1.36f,
                               rmat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(rseed + 8u) * 0.04f, false);
    }

    // 4 tightly coherent parallel silky fibers per frontal lock ribbon -> continuous glossy streaks, ZERO static!
    for (int sf = 0; sf < 4; ++sf) {
      const uint32_t ss = rseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
      fsp = sp;
      const float slot = (static_cast<float>(sf) - 1.5f) / 1.5f;  // [-1..+1]
      const float dx_j = (slot * 0.00046f + rand_signed(ss + 1u) * 0.00016f) * hs;
      const float dn_j = (0.00014f + 0.00020f * rand01(ss + 2u)) * hs;
      for (size_t k = 0u; k < fsp.size(); ++k) {
        const float uk = static_cast<float>(k) / static_cast<float>(kRS);
        const float env = 0.28f + 0.72f * std::sin(uk * kPi * 0.90f);
        const V3 rad_n = norm3(fsp[k] - st.head_c);
        fsp[k] = fsp[k] + lat_j * (dx_j * env) + rad_n * (dn_j * std::sin(uk * kPi));
        if (k > 0u) fsp[k] = st.collider.push_outside(st.deflect_around_auricles(fsp[k]), 0.00052f * hs);
      }
      const float fr = (0.000028f + 0.000012f * rand01(ss + 3u)) * st.shaft_scale * hs;
      emit_native_hair_curve(scalp_mesh, fsp, fr, rmat, 4u, 4u, 1.0f, ao0, ao1, rand_signed(ss + 4u) * 0.04f);
    }
    ++st.res.scalp_strands;
  }

  // 1b. Silky Continuous Swept-Back Blonde Baby-Hair Ribbons across the 16 mm Frontal Margin & Temple Bays:
  //     ~260 mini-ribbons x 3 coherent silky fibers (39..51 um actual mid-shaft diameter -> thick enough
  //     NEVER to alias into stippled dots at 960x540!), sweeping organically back into temples & crown.
  const int n_swoops = static_cast<int>(std::max(120.0f, 260.0f * st.dens_sc));
  for (int bi = 0; bi < n_swoops; ++bi) {
    const uint32_t bseed = 0xA41Eu + static_cast<uint32_t>(bi * 2246822519u);
    const uint32_t vi = fh_verts[(static_cast<size_t>(bi) * 374761393u) % fh_verts.size()];
    const V3 rn = st.f_nrm[vi];
    const V3 up_back = norm3(V3{0.0f, 0.70f, -0.71f} - rn * dot3(V3{0.0f, 0.70f, -0.71f}, rn));
    const V3 lat_j = hannah_safe_lat(rn);
    const float y_arch = hannah_oval_hairline_recess_y(st, st.f_pos[vi].x);
    const float dy_pull = clampf(y_arch - st.f_pos[vi].y, -0.009f * hs, 0.011f * hs);
    const float feather_u = std::pow(rand01(bseed + 1u), 0.85f);
    const float feather = (-0.0045f + 0.0160f * feather_u) * hs;
    const V3 r0 = hannah_snap_skull(st, st.f_pos[vi] + up_back * (dy_pull * 0.90f + feather) +
                                    lat_j * (rand_signed(bseed + 2u) * 0.0038f * hs), 0.00050f * hs);

    const float sx = (r0.x >= -0.002f * hs) ? 1.0f : -1.0f;
    const float lat_w = smoothstep01(0.012f * hs, 0.056f * hs, std::fabs(r0.x));
    const V3 sweep_d = norm3(V3{sx * (0.50f + 0.62f * lat_w + 0.14f * rand_signed(bseed + 3u)),
                                0.54f - 0.18f * lat_w + 0.16f * rand01(bseed + 4u),
                                -0.68f - 0.14f * lat_w});
    const float blen = (0.030f + 0.028f * rand01(bseed + 5u) + 0.014f * lat_w) * hs;
    const float curl_a = (sx * 0.0015f * lat_w + rand_signed(bseed + 6u) * 0.0016f) * hs;
    const float curl_p = rand01(bseed + 7u) * 2.0f * kPi;

    sp.clear();
    sp.push_back(r0);
    V3 cur = r0;
    constexpr int kBS = 7;
    for (int k = 1; k <= kBS; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kBS);
      const V3 sn = norm3(cur - st.collider.center);
      const V3 to_tie_t = norm3(u1 - sn * dot3(u1, sn));
      const V3 dir_u = norm3(sweep_d * (1.0f - 0.45f * u) + to_tie_t * (0.45f * u));
      const V3 tang = norm3(dir_u - sn * dot3(dir_u, sn));
      const V3 blat = norm3(cross3(tang, sn));
      const float lift_u = (0.00052f + 0.00068f * std::sin(u * kPi) + 0.00040f * u) * hs;
      cur = hannah_snap_skull(st, cur + tang * (blen / static_cast<float>(kBS)) +
                              blat * (curl_a * std::sin(u * 1.45f * kPi + curl_p) * 0.30f), lift_u);
      cur = st.collider.push_outside(st.deflect_around_auricles(cur), 0.00052f * hs);
      sp.push_back(cur);
    }
    smooth_hair_spine_c2(sp, 1);
    const uint8_t bmat = st.pick_strand_mat(bseed, r0, false);
    const float bao0 = clampf(0.62f + 0.06f * lat_w + 0.03f * (1.0f - feather_u) + rand_signed(bseed + 8u) * 0.025f, 0.59f, 0.72f);
    const float bao1 = clampf(0.69f + 0.06f * lat_w + rand_signed(bseed + 9u) * 0.025f, 0.65f, 0.76f);
    for (int sf = 0; sf < 3; ++sf) {
      const uint32_t ss = bseed ^ static_cast<uint32_t>((sf + 1) * 3266489917u);
      fsp = sp;
      const float dx_s = (static_cast<float>(sf) - 1.0f) * 0.000095f * hs;
      for (size_t k = 1u; k < fsp.size(); ++k) {
        const float uk = static_cast<float>(k) / static_cast<float>(kBS);
        fsp[k] = st.collider.push_outside(fsp[k] + lat_j * (dx_s * (0.45f + 0.55f * uk)), 0.00052f * hs);
      }
      // 39..51 um actual mid-shaft diameter (radius 23.5..31 um * shaft_scale * h_scale).
      emit_native_hair_curve(scalp_mesh, fsp, (0.0000235f + 0.0000075f * rand01(ss + 1u)) * st.shaft_scale * hs,
                             bmat, 4u, 4u, 1.0f, bao0, bao1, rand_signed(ss + 2u) * 0.035f);
    }
    ++st.res.scalp_strands;
  }

  // 1c. Delicate Sunlit Backlit Crown Halo Ribbons (~44 paired coherent silky strands lifting 3.5..9 mm above
  //     the upper forehead & crown silhouette, matching `head_natural_background.png` & `Side_view_left_head-part_2k.png`).
  const int n_crown_halo = 44;
  for (int hi = 0; hi < n_crown_halo; ++hi) {
    const uint32_t hseed = 0xC61Fu + static_cast<uint32_t>(hi * 2654435761u);
    const uint32_t vi = fh_verts[(static_cast<size_t>(hi) * 2246822519u + 13u) % fh_verts.size()];
    const V3 rn = st.f_nrm[vi];
    const V3 up_back = norm3(V3{0.0f, 0.72f, -0.69f} - rn * dot3(V3{0.0f, 0.72f, -0.69f}, rn));
    const V3 r0 = hannah_snap_skull(st, st.f_pos[vi] + up_back * ((0.004f + 0.015f * rand01(hseed + 1u)) * hs),
                                    0.00052f * hs);
    const V3 u0 = norm3(r0 - st.head_c);
    const float lift_pk = (0.0072f + 0.0074f * std::pow(rand01(hseed + 2u), 1.35f)) * hs;
    const float sweep_f = 0.36f + 0.44f * rand01(hseed + 3u);
    const float hph = rand01(hseed + 4u) * 2.0f * kPi;
    const float lat_wob = (0.0018f + 0.0024f * rand01(hseed + 5u)) * hs;
    sp.clear();
    sp.push_back(r0);
    constexpr int kHS = 8;
    for (int k = 1; k <= kHS; ++k) {
      const float u = static_cast<float>(k) / static_cast<float>(kHS);
      const V3 dt = geodesic_slerp_dir(u0, u1, u * sweep_f);
      const float arch = std::sin(std::min(1.0f, u * 1.08f) * kPi * 0.90f);
      const V3 q = st.head_c + dt * (st.collider.query_radius(dt) + 0.00068f * hs + lift_pk * arch) +
                   hannah_safe_lat(dt) * (std::sin(u * 1.8f * kPi + hph) * lat_wob * arch);
      sp.push_back(st.collider.push_outside(st.deflect_around_auricles(q), 0.00075f * hs));
    }
    smooth_hair_spine_c2(sp, 2);
    const uint8_t hmat = st.pick_strand_mat(hseed, r0, false);
    for (int sf = 0; sf < 2; ++sf) {
      const uint32_t ss = hseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
      fsp = sp;
      const float dx_h = (sf == 0 ? -0.00009f : 0.00009f) * hs;
      for (size_t k = 1u; k < fsp.size(); ++k) fsp[k].x += dx_h;
      emit_native_hair_curve(scalp_mesh, fsp, (0.0000245f + 0.0000075f * rand01(ss + 6u)) * st.shaft_scale * hs,
                             hmat, 4u, 4u, 1.0f, 0.63f, 0.75f, rand_signed(ss + 7u) * 0.04f);
    }
    ++st.res.scalp_strands;
  }
}

/// Emits Hannah's coherent silky 3-4-fiber ear/temple/nape ribbons (`42..55 um` diameter,
/// `>= 0.5 mm` scalp/neck clearance, ZERO ear piercing, ZERO sub-pixel sparkly dashed wisps!).
inline void emit_hannah_studio_ear_and_temple_wisps(HairBuildState& st,
                                                    ProceduralBoneMesh& scalp_mesh,
                                                    const V3& tie_pt) {
  const float hs = st.h_scale;
  const V3 u1 = norm3(tie_pt - st.head_c);
  std::vector<V3> sp;
  std::vector<V3> fsp;
  sp.reserve(16u);
  fsp.reserve(16u);

  for (int side = 0; side < 2; ++side) {
    const float s = (side == 0) ? 1.0f : -1.0f;
    std::vector<uint32_t> upper_tv, pre_ear_tv, post_ear_tv;
    upper_tv.reserve(128u);
    pre_ear_tv.reserve(96u);
    post_ear_tv.reserve(128u);
    for (size_t i = 0u; i < st.nv; ++i) {
      if (hannah_is_ear_pinna_vert(st, i)) continue;
      const V3& p = st.f_pos[i];
      if (p.x * s < 0.040f * hs) continue;
      const uint8_t fw = st.atlas->follicles[i * 4u];
      const float z_tf = hannah_temple_front_z(st, p.y);
      if (p.y >= st.ear_max_y + 0.008f * hs && p.y <= st.head_c.y + 0.082f * hs &&
          p.z >= st.ear_z_ant - 0.018f * hs && p.z <= z_tf + 0.004f * hs) {
        upper_tv.push_back(static_cast<uint32_t>(i));
      }
      if (p.y >= st.ear_max_y - 0.014f * hs && p.y <= st.ear_max_y + 0.008f * hs &&
          p.z >= st.ear_z_ant + 0.003f * hs && p.z <= z_tf + 0.002f * hs) {
        pre_ear_tv.push_back(static_cast<uint32_t>(i));
      }
      if (fw >= 16u && p.y >= st.ear_min_y - 0.008f * hs && p.y <= st.ear_min_y + 0.016f * hs &&
          p.z >= st.ear_z_post - 0.032f * hs && p.z <= st.ear_z_post + 0.002f * hs) {
        post_ear_tv.push_back(static_cast<uint32_t>(i));
      }
    }

    // A. Cohesive 3-fiber upper-temple wispy halo ribbons flaring softly past both temples (`head_transparent_background_2k.png`).
    if (!upper_tv.empty()) {
      constexpr int kFly = 28;
      for (int fi = 0; fi < kFly; ++fi) {
        const uint32_t fseed = 0x7A21u + static_cast<uint32_t>((side * 128 + fi) * 3266489917u);
        const V3 root_f = hannah_snap_skull(
            st, st.f_pos[upper_tv[(static_cast<size_t>(fi) * 2246822519u) % upper_tv.size()]], 0.00054f * hs);
        const float flen = (0.048f + 0.044f * rand01(fseed + 1u)) * hs;
        const float out_lift = (0.0080f + 0.0095f * rand01(fseed + 2u)) * hs;
        const float fph = rand01(fseed + 3u) * 2.0f * kPi;
        const float y_tilt = (-0.12f + 0.34f * rand01(fseed + 4u)) * flen;
        sp.clear();
        for (int k = 0; k <= 10; ++k) {
          const float u = static_cast<float>(k) * 0.1f;
          const float bow = out_lift * std::sin(std::min(1.0f, u * 1.05f) * kPi * 0.88f) +
                            0.0042f * hs * u * (1.0f - 0.28f * u);
          V3 q = root_f + V3{s * (bow + 0.0022f * std::sin(u * 2.0f * kPi + fph) * u * hs),
                             y_tilt * u - 0.0046f * u * u * hs, -flen * 0.78f * u};
          sp.push_back(st.collider.push_outside(st.deflect_around_auricles(q), (0.00080f + 0.00140f * u) * hs));
        }
        smooth_hair_spine_c2(sp, 2);
        const uint8_t fmat = st.pick_strand_mat(fseed, root_f, false);
        for (int sf = 0; sf < 3; ++sf) {
          const uint32_t ss = fseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
          fsp = sp;
          const float slot = static_cast<float>(sf) - 1.0f;
          const float dx_j = (slot * 0.00010f + rand_signed(ss + 1u) * 0.00003f) * hs;
          const float dy_j = (slot * 0.00011f + rand_signed(ss + 2u) * 0.00003f) * hs;
          for (size_t k = 1u; k < fsp.size(); ++k) {
            const float uk = static_cast<float>(k) / static_cast<float>(fsp.size() - 1u);
            fsp[k].x += dx_j * (0.4f + 0.6f * uk);
            fsp[k].y += dy_j * (0.4f + 0.6f * uk);
            fsp[k] = st.collider.push_outside(st.deflect_around_auricles(fsp[k]), 0.00065f * hs);
          }
          emit_native_hair_curve(scalp_mesh, fsp, (0.0000265f + 0.0000075f * rand01(ss + 5u)) * st.shaft_scale * hs,
                                 fmat, 4u, 4u, 1.0f, 0.60f, 0.75f, rand_signed(ss + 6u) * 0.04f);
        }
        ++st.res.scalp_strands;
      }
    }

    // B. Soft Organic S/C-Curved Pre-Auricular Cheek & Ear Wisps (4 varied asymmetric micro-locks/side
    //    gently flaring +9..15 mm outward past the ears/cheeks with soft curling tips, >= 2.6 mm clearance!).
    const auto& pre_src = pre_ear_tv.empty() ? upper_tv : pre_ear_tv;
    if (!pre_src.empty()) {
      static constexpr float kPreLen[2][4] = {
          {0.074f, 0.056f, 0.086f, 0.048f},
          {0.068f, 0.082f, 0.052f, 0.060f},
      };
      static constexpr float kPreOut[2][4] = {
          {0.0138f, 0.0175f, 0.0115f, 0.0152f},
          {0.0160f, 0.0124f, 0.0182f, 0.0110f},
      };
      for (int wi = 0; wi < 4; ++wi) {
        const bool is_signature_ear_strand = (wi == 0);
        const uint32_t wseed = 0xE319u + static_cast<uint32_t>((side * 64 + wi) * 2654435761u);
        const V3 root_w = is_signature_ear_strand
                              ? hannah_snap_skull(
                                    st,
                                    V3{s * (st.ear_x_root - 0.0032f * hs),
                                       st.ear_max_y - 0.0038f * hs,
                                       st.ear_z_ant + 0.0110f * hs},
                                    0.00060f * hs)
                              : hannah_snap_skull(
                                    st, st.f_pos[pre_src[(static_cast<size_t>(wi) * 747796405u + 7u) % pre_src.size()]],
                                    0.00058f * hs);
        const float wlen = kPreLen[side][wi] * hs;
        const float out_b = kPreOut[side][wi] * hs;
        const float ph = rand01(wseed + 3u) * 2.0f * kPi;
        const float tip_flick = ((wi % 2) == 0 ? 0.0042f : -0.0018f) * hs;
        sp.clear();
        for (int k = 0; k <= 14; ++k) {
          const float u = static_cast<float>(k) / 14.0f;
          // Natural outward-bowing S-curve framing cheeks/ears softly (never a stiff plumb-line spike!).
          const float c_bow = out_b * std::sin(std::min(1.0f, u * 1.04f) * kPi * 0.78f) +
                              tip_flick * smoothstep01(0.55f, 1.0f, u);
          const float z_curve = ((wi < 2)
                                     ? (0.0030f * smoothstep01(0.05f, 0.36f, u) -
                                        0.0115f * smoothstep01(0.38f, 1.0f, u))
                                     : (-0.0050f * smoothstep01(0.06f, 0.48f, u) +
                                        0.0048f * smoothstep01(0.46f, 1.0f, u))) * hs;
          V3 q = root_w + V3{s * (c_bow + 0.0024f * std::sin(u * 1.85f * kPi + ph) * u * hs),
                             -wlen * std::pow(u, 1.06f),
                             z_curve + 0.0018f * std::cos(u * 1.55f * kPi + ph) * u * hs};
          if (u > 0.04f && u < 0.85f) q = st.deflect_around_auricles(q);
          const float cw = smoothstep01(st.head_c.y - 0.165f * hs, st.head_c.y - 0.095f * hs, q.y);
          if (cw > 1e-3f) q = q + (st.collider.push_outside(q, (0.0022f + 0.0026f * u) * hs) - q) * cw;
          sp.push_back(push_outside_neck_and_thorax(st, q, 0.0034f * hs));
        }
        smooth_hair_spine_c2(sp, 3);
        for (size_t k = 1u; k < sp.size(); ++k) {
          sp[k] = push_outside_neck_and_thorax(st, st.deflect_around_auricles(sp[k]), 0.0032f * hs);
        }
        const uint8_t wmat = st.pick_strand_mat(wseed, root_w, false);
        if (wi < 2) {
          emit_tapered_strand_tube(scalp_mesh, sp, 0.00018f * st.shaft_scale * hs, 1.25f,
                                   wmat, 4u, 3u, 0.85f, 0.61f, 0.74f, rand_signed(wseed + 8u) * 0.03f, false);
        }
        for (int sf = 0; sf < 5; ++sf) {
          const uint32_t ss = wseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
          fsp = sp;
          const float slot = (static_cast<float>(sf) - 2.0f) * 0.5f;  // [-1..+1]
          const float dx = (slot * 0.00013f + rand_signed(ss + 1u) * 0.00003f) * hs;
          const float dz = (slot * 0.00011f + rand_signed(ss + 2u) * 0.00003f) * hs;
          for (size_t k = 1u; k < fsp.size(); ++k) {
            const float uk = static_cast<float>(k) / static_cast<float>(fsp.size() - 1u);
            const float env_r = 0.35f + 0.65f * std::sin(uk * kPi * 0.88f);
            fsp[k].x += dx * env_r;
            fsp[k].z += dz * env_r;
            fsp[k] = push_outside_neck_and_thorax(st, st.deflect_around_auricles(fsp[k]), 0.0030f * hs);
          }
          emit_native_hair_curve(scalp_mesh, fsp, (0.0000270f + 0.0000075f * rand01(ss + 3u)) * st.shaft_scale * hs,
                                 wmat, 4u, 3u, 0.85f, 0.60f, 0.74f, rand_signed(ss + 4u) * 0.035f);
        }
        ++st.res.scalp_strands;
      }
    }

    // C. Soft Curving Post-Auricular & Mastoid Ear/Neck Wisps (4 varied organic wavy tendrils/side
    //    flaring gently behind lower ear & beside upper neck with >= 3.0 mm clearance) + 10 upward nape ribbons.
    if (!post_ear_tv.empty()) {
      static constexpr float kPostLen[2][4] = {
          {0.078f, 0.062f, 0.092f, 0.056f},
          {0.084f, 0.066f, 0.054f, 0.074f},
      };
      static constexpr float kPostOut[2][4] = {
          {0.0142f, 0.0178f, 0.0124f, 0.0160f},
          {0.0156f, 0.0128f, 0.0174f, 0.0136f},
      };
      for (int ti = 0; ti < 14; ++ti) {
        const uint32_t tseed = 0xE921u + static_cast<uint32_t>((side * 64 + ti) * 2246822519u);
        const V3 root_t = hannah_snap_skull(
            st, st.f_pos[post_ear_tv[(static_cast<size_t>(ti) * 374761393u) % post_ear_tv.size()]], 0.00056f * hs);
        const bool is_lower_wisp = (ti < 4);
        const float tlen = (is_lower_wisp ? kPostLen[side][ti] : (0.022f + 0.014f * rand01(tseed + 1u))) * hs;
        const float ph_w = rand01(tseed + 4u) * 2.0f * kPi;
        const float out_bow = (is_lower_wisp ? kPostOut[side][ti] : 0.0056f) * hs;
        const V3 u0_t = norm3(root_t - st.head_c);
        sp.clear();
        for (int k = 0; k <= 12; ++k) {
          const float u = static_cast<float>(k) / 12.0f;
          V3 q{};
          if (is_lower_wisp) {
            const float c_bow = out_bow * std::sin(std::min(1.0f, u * 1.04f) * kPi * 0.80f) +
                                0.0038f * hs * u;
            const float arc_z = (-0.0085f * smoothstep01(0.08f, 0.56f, u) +
                                 0.0068f * smoothstep01(0.46f, 1.0f, u)) * hs;
            q = root_t + V3{s * (c_bow + 0.0026f * std::sin(u * 1.85f * kPi + ph_w) * u * hs),
                            -tlen * std::pow(u, 1.04f),
                            arc_z + 0.0018f * std::cos(u * 1.55f * kPi + ph_w) * u * hs};
          } else {
            const float dt_u = (tlen / std::max(0.055f, st.collider.query_radius(u0_t))) * u;
            const V3 du_t = geodesic_slerp_dir(u0_t, u1, clamp01(dt_u));
            q = st.head_c + du_t * (st.collider.query_radius(du_t) + (0.00056f + 0.00048f * std::sin(u * kPi)) * hs) +
                V3{s * (0.0008f * std::sin(u * 1.5f * kPi + ph_w)) * hs, 0.0f, 0.0f};
          }
          if (u > 0.04f && u < 0.82f) q = st.deflect_around_auricles(q);
          q = st.collider.push_outside(q, is_lower_wisp ? (0.0020f * hs) : (0.00056f * hs));
          q = push_outside_neck_and_thorax(st, q, is_lower_wisp ? (0.0034f * hs) : (0.0014f * hs));
          sp.push_back(q);
        }
        smooth_hair_spine_c2(sp, 3);
        const uint8_t tmat = st.pick_strand_mat(tseed, root_t, false);
        const float ao0 = is_lower_wisp ? 0.59f : 0.56f;
        const float ao1 = is_lower_wisp ? 0.74f : 0.73f;
        if (is_lower_wisp && ti < 2) {
          emit_tapered_strand_tube(scalp_mesh, sp, 0.00019f * st.shaft_scale * hs, 1.25f,
                                   tmat, 4u, 3u, 0.85f, ao0, ao1, rand_signed(tseed + 8u) * 0.03f, false);
        }
        const int n_sub = is_lower_wisp ? 5 : 3;
        for (int sf = 0; sf < n_sub; ++sf) {
          const uint32_t ss = tseed ^ static_cast<uint32_t>((sf + 1) * 747796405u);
          fsp = sp;
          const float slot = (static_cast<float>(sf) - 0.5f * static_cast<float>(n_sub - 1)) /
                             std::max(1.0f, 0.5f * static_cast<float>(n_sub - 1));
          const float sx_j = (slot * 0.00013f + rand_signed(ss + 1u) * 0.00003f) * hs;
          const float sz_j = (slot * 0.00011f + rand_signed(ss + 2u) * 0.00003f) * hs;
          for (size_t k = 1u; k < fsp.size(); ++k) {
            const float uk = static_cast<float>(k) / static_cast<float>(fsp.size() - 1u);
            const float env_r = 0.35f + 0.65f * std::sin(uk * kPi * 0.88f);
            fsp[k].x += sx_j * env_r;
            fsp[k].z += sz_j * env_r;
            fsp[k] = push_outside_neck_and_thorax(st, st.collider.push_outside(st.deflect_around_auricles(fsp[k]), is_lower_wisp ? (0.0018f * hs) : (0.00054f * hs)),
                                                  is_lower_wisp ? (0.0032f * hs) : (0.0012f * hs));
          }
          emit_native_hair_curve(scalp_mesh, fsp, (0.0000270f + 0.0000075f * rand01(ss + 3u)) * st.shaft_scale * hs,
                                 tmat, 4u, 3u, 0.85f, ao0, ao1, rand_signed(ss + 4u) * 0.035f);
        }
        ++st.res.scalp_strands;
      }
    }
  }
}

}  // namespace bs::anatomy::hair_detail
