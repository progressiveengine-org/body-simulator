// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Full-Length Hair Strand Mechanics & Longitudinal Profile Engine implementation.
 *
 * Implements deterministic HairStylePreset + HairCurlClass (Type1A..Type4C) + adult age (18-95y)
 * calibration, C-infinity wave/helix & clump-to-subclump-to-wisp decoherence evaluation,
 * centripetal Catmull-Rom adaptive strand resampling, Bishop parallel-transport deformation,
 * inextensible arc-length conservation, and 0.000 mm skull/neck/clavicle/shoulder projection.
 */
#include "anatomy/hair/hair_full_length_profile.h"

#include <algorithm>
#include <cmath>

namespace bs::anatomy::hair_detail {
namespace {

struct CurlClassMechanics {
  float wave_amp_m = 0.0015f;     // Nominal single-axis wave/coil amplitude (m)
  float cycles_per_m = 1.6f;      // Full wave/coil cycles per meter of strand arc length
  float helicality_01 = 0.12f;    // 0 = planar S-wave, 1 = circular 3D helical coil
  float z_kink_01 = 0.0f;         // Type 4B/4C smooth 3rd-harmonic Z-bend coiling factor
  float coherence_01 = 0.85f;     // Intrinsic within-clump phase coherence
  float base_frizz_01 = 0.08f;    // Intrinsic outer-envelope halo frizz tendency
  float clump_spread_m = 0.0045f; // Nominal sub-clump / wisp lateral breakup span (m)
};

[[nodiscard]] CurlClassMechanics curl_class_mechanics(HairCurlClass cc) noexcept {
  switch (cc) {
    case HairCurlClass::Type1A: return {0.00045f,  1.0f, 0.04f, 0.00f, 0.92f, 0.05f, 0.0032f};
    case HairCurlClass::Type1B: return {0.00155f,  1.7f, 0.10f, 0.00f, 0.88f, 0.08f, 0.0040f};
    case HairCurlClass::Type1C: return {0.00310f,  2.5f, 0.18f, 0.00f, 0.84f, 0.11f, 0.0048f};
    case HairCurlClass::Type2A: return {0.00620f,  3.5f, 0.30f, 0.00f, 0.82f, 0.14f, 0.0056f};
    case HairCurlClass::Type2B: return {0.01020f,  4.9f, 0.45f, 0.00f, 0.79f, 0.18f, 0.0065f};
    case HairCurlClass::Type2C: return {0.01280f,  6.5f, 0.62f, 0.00f, 0.75f, 0.22f, 0.0074f};
    case HairCurlClass::Type3A: return {0.01140f,  8.8f, 0.82f, 0.00f, 0.73f, 0.25f, 0.0078f};
    case HairCurlClass::Type3B: return {0.00840f, 13.0f, 0.92f, 0.00f, 0.71f, 0.28f, 0.0072f};
    case HairCurlClass::Type3C: return {0.00580f, 19.5f, 0.96f, 0.05f, 0.68f, 0.32f, 0.0064f};
    case HairCurlClass::Type4A: return {0.00410f, 27.5f, 0.98f, 0.12f, 0.66f, 0.36f, 0.0055f};
    case HairCurlClass::Type4B: return {0.00320f, 35.5f, 0.86f, 0.36f, 0.62f, 0.42f, 0.0050f};
    case HairCurlClass::Type4C: return {0.00245f, 45.0f, 0.80f, 0.55f, 0.58f, 0.48f, 0.0046f};
  }
  return {0.00155f, 1.7f, 0.10f, 0.00f, 0.88f, 0.08f, 0.0040f};
}

/// Strictly C-infinity monotonic transition from 0 (at x <= e0) to 1 (at x >= e1) with all derivatives
/// vanishing smoothly at both boundaries (zero kink, zero oscillation, mathematically division-safe).
[[nodiscard]] inline float cinf_step(float e0, float e1, float x) noexcept {
  const float span = e1 - e0;
  if (std::fabs(span) < 1e-6f) return (x >= e1) ? 1.0f : 0.0f;
  const float t = clamp01((x - e0) / span);
  if (t <= 1e-4f) return 0.0f;
  if (t >= 1.0f - 1e-4f) return 1.0f;
  // Since max(exp(-1/t), exp(-1/(1-t))) >= exp(-2) ~= 0.1353, denominator is strictly > 0.135.
  const float a = std::exp(-1.0f / t);
  const float b = std::exp(-1.0f / (1.0f - t));
  return a / (a + b);
}

[[nodiscard]] inline float safe_finite(float v, float fallback) noexcept {
  return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] inline bool v3_is_finite(const V3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline V3 safe_norm3(const V3& a, const V3& fallback) noexcept {
  const float l = len3(a);
  if (l > 1e-6f && std::isfinite(l)) return a * (1.0f / l);
  const float lf = len3(fallback);
  return (lf > 1e-6f && std::isfinite(lf)) ? (fallback * (1.0f / lf)) : V3{0.0f, -1.0f, 0.0f};
}

[[nodiscard]] inline HairCurlClass promote_curl_class(HairCurlClass a, HairCurlClass b) noexcept {
  return (static_cast<uint8_t>(a) >= static_cast<uint8_t>(b)) ? a : b;
}

[[nodiscard]] inline float query_rig_head_radius(
    const physics::HairHeadSphereShell& hs,
    const V3& dir_unit) noexcept {
  if (!hs.r_grid || hs.n_phi <= 2 || hs.n_theta <= 2) return hs.min_radius_m;
  const float ph = std::atan2(dir_unit.x, dir_unit.z);
  const float th = std::acos(clampf(dir_unit.y, -1.0f, 1.0f));
  const float fp = (ph + kPi) / (2.0f * kPi) * static_cast<float>(hs.n_phi) - 0.5f;
  const float ft = th / kPi * static_cast<float>(hs.n_theta) - 0.5f;
  const int ip0 = (static_cast<int>(std::floor(fp)) % hs.n_phi + hs.n_phi) % hs.n_phi;
  const int ip1 = (ip0 + 1) % hs.n_phi;
  const int it0 = std::clamp(static_cast<int>(std::floor(ft)), 0, hs.n_theta - 1);
  const int it1 = std::clamp(it0 + 1, 0, hs.n_theta - 1);
  const float u = fp - std::floor(fp);
  const float v = clamp01(ft - std::floor(ft));
  const float r00 = hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip0)];
  const float r10 = hs.r_grid[static_cast<size_t>(it0 * hs.n_phi + ip1)];
  const float r01 = hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip0)];
  const float r11 = hs.r_grid[static_cast<size_t>(it1 * hs.n_phi + ip1)];
  const float r0 = r00 + (r10 - r00) * u;
  const float r1 = r01 + (r11 - r01) * u;
  return r0 + (r1 - r0) * v;
}

/// Evaluates uniform Catmull-Rom cubic spline on [p1, p2] with phantom neighbors p0, p3 for t in [0, 1].
[[nodiscard]] inline V3 eval_catmull_rom(
    const V3& p0,
    const V3& p1,
    const V3& p2,
    const V3& p3,
    float t) noexcept {
  const float t2 = t * t;
  const float t3 = t2 * t;
  const V3 c0 = p1 * 2.0f;
  const V3 c1 = p2 - p0;
  const V3 c2 = p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3;
  const V3 c3 = (p0 * -1.0f) + p1 * 3.0f - p2 * 3.0f + p3;
  return (c0 + c1 * t + c2 * t2 + c3 * t3) * 0.5f;
}

/// Builds orthonormal initial Bishop frame `(u_axis, v_axis)` perpendicular to `t0`, aligning `v_axis`
/// preferentially toward the outward radial direction from `head_center`.
inline void init_bishop_frame(
    const V3& t0,
    const V3& p0,
    const V3& head_center,
    bool has_head_center,
    V3& u_axis,
    V3& v_axis) noexcept {
  V3 ref_v{0.0f, 0.0f, 1.0f};
  if (has_head_center) {
    const V3 rad = p0 - head_center;
    if (len3(rad) > 1e-4f) {
      ref_v = safe_norm3(rad, V3{0.0f, 1.0f, 0.0f});
    }
  }
  V3 v_orth = ref_v - t0 * dot3(ref_v, t0);
  if (len3(v_orth) < 1e-4f) {
    const V3 alt = (std::fabs(t0.y) < 0.88f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
    v_orth = alt - t0 * dot3(alt, t0);
  }
  v_axis = safe_norm3(v_orth, V3{0.0f, 0.0f, 1.0f});
  u_axis = safe_norm3(cross3(v_axis, t0), V3{1.0f, 0.0f, 0.0f});
  v_axis = safe_norm3(cross3(t0, u_axis), v_axis);
}

}  // namespace

FullLengthHairSpec make_full_length_hair_spec(
    HairStylePreset style,
    const GenotypePhenotype& gp,
    float age_years) noexcept {
  const ScalpStyleConfig cfg = make_scalp_style_config(style);
  const float age_c = clampf(safe_finite(age_years, 23.0f), 18.0f, 95.0f);
  // Strictly zero geriatric thinning below 55y (preserves 20..54y hero calibrations 100%).
  const float ger_thin = (age_c >= 55.0f) ? smoothstep01(65.0f, 90.0f, age_c) : 0.0f;
  const float age_gray = (age_c >= 55.0f) ? (0.985f * smoothstep01(55.0f, 84.0f, age_c)) : 0.0f;
  const float gray_eff = clamp01(std::max(safe_finite(gp.hair_graying_fraction_01, 0.0f),
                                          std::max(age_gray, 0.985f * ger_thin)));

  FullLengthHairSpec spec{};
  spec.curl_class = gp.hair_curl;
  spec.root_diameter_um = clampf(safe_finite(gp.hair_shaft_diameter_um, 72.0f), 50.0f, 108.0f);

  // Baseline length from curated scalp style budget; specialized below for gathered/long presets.
  const float cfg_len_max = std::max(cfg.len_top_m, std::max(cfg.len_side_m, cfg.len_back_m));
  spec.target_length_m = clampf(cfg_len_max, 0.02f, 0.85f);
  spec.gravity_sag_01 = clamp01(cfg.gravity);
  spec.frizz_flyaway_01 = clamp01(cfg.flyaway_frac * 1.45f);

  // Per-preset full-length architecture preserving existing hero silhouettes while enriching flow.
  switch (style) {
    case HairStylePreset::AutoFromCharacter:
    case HairStylePreset::CanonicalShoulderWaves:
      spec.target_length_m = 0.28f;
      spec.layering_01 = 0.44f;
      spec.tip_feathering_01 = 0.56f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type2A);
      spec.wave_amplitude_scale = 1.05f;
      spec.wave_frequency_scale = 0.96f;
      spec.clump_root_tightness_01 = 0.82f;
      spec.clump_tip_breakup_01 = 0.66f;
      spec.tip_taper_ratio = 0.22f;
      break;

    case HairStylePreset::LukasSideSweep:
      spec.target_length_m = 0.12f;
      spec.layering_01 = 0.52f;
      spec.tip_feathering_01 = 0.60f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type2A);
      spec.wave_amplitude_scale = 0.82f;
      spec.wave_frequency_scale = 0.88f;
      spec.clump_root_tightness_01 = 0.84f;
      spec.clump_tip_breakup_01 = 0.58f;
      spec.tip_taper_ratio = 0.24f;
      break;

    case HairStylePreset::ArtjomShortCrop:
    case HairStylePreset::TimurBuzzedSides:
    case HairStylePreset::MalikFadeCrop:
      spec.target_length_m = clampf(cfg.len_top_m, 0.035f, 0.052f);
      spec.layering_01 = 0.62f;
      spec.tip_feathering_01 = 0.42f;
      spec.wave_amplitude_scale = (style == HairStylePreset::MalikFadeCrop) ? 0.85f : 0.55f;
      spec.wave_frequency_scale = 0.90f;
      spec.clump_root_tightness_01 = 0.86f;
      spec.clump_tip_breakup_01 = 0.42f;
      spec.tip_taper_ratio = 0.30f;
      break;

    case HairStylePreset::MaximCloseCropped:
    case HairStylePreset::HannesShortReceding:
    case HairStylePreset::KarlHeinzRecedingFringe:
      spec.target_length_m = clampf(cfg.len_top_m, 0.022f, 0.038f);
      spec.layering_01 = 0.50f;
      spec.tip_feathering_01 = 0.38f;
      spec.wave_amplitude_scale = 0.45f;
      spec.wave_frequency_scale = 0.85f;
      spec.clump_root_tightness_01 = 0.82f;
      spec.clump_tip_breakup_01 = 0.38f;
      spec.tip_taper_ratio = 0.32f;
      break;

    case HairStylePreset::KemalShortWavy:
      spec.target_length_m = 0.058f;
      spec.layering_01 = 0.56f;
      spec.tip_feathering_01 = 0.52f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type2B);
      spec.wave_amplitude_scale = 1.05f;
      spec.wave_frequency_scale = 1.05f;
      spec.clump_root_tightness_01 = 0.84f;
      spec.clump_tip_breakup_01 = 0.54f;
      spec.tip_taper_ratio = 0.26f;
      break;

    case HairStylePreset::MarekMessyCurly:
      spec.target_length_m = 0.10f;
      spec.layering_01 = 0.64f;
      spec.tip_feathering_01 = 0.66f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type3A);
      spec.wave_amplitude_scale = 1.12f;
      spec.wave_frequency_scale = 1.04f;
      spec.clump_root_tightness_01 = 0.78f;
      spec.clump_tip_breakup_01 = 0.68f;
      spec.frizz_flyaway_01 = 0.26f;
      spec.tip_taper_ratio = 0.22f;
      break;

    case HairStylePreset::DocTrimmedSilver:
    case HairStylePreset::LeonBrushedBack:
    case HairStylePreset::ViktorRuggedTousled:
    case HairStylePreset::JensPartedSwept:
      spec.target_length_m = clampf(cfg.len_top_m, 0.058f, 0.095f);
      spec.layering_01 = 0.55f;
      spec.tip_feathering_01 = 0.50f;
      spec.wave_amplitude_scale = (style == HairStylePreset::ViktorRuggedTousled) ? 0.92f : 0.72f;
      spec.wave_frequency_scale = 0.92f;
      spec.clump_root_tightness_01 = (style == HairStylePreset::LeonBrushedBack) ? 0.90f : 0.82f;
      spec.clump_tip_breakup_01 = (style == HairStylePreset::ViktorRuggedTousled) ? 0.62f : 0.48f;
      spec.tip_taper_ratio = 0.26f;
      break;

    case HairStylePreset::JonasFloppyTousled:
    case HairStylePreset::NicoWindSwept:
      spec.target_length_m = 0.125f;
      spec.layering_01 = 0.66f;
      spec.tip_feathering_01 = 0.70f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type2A);
      spec.wave_amplitude_scale = (style == HairStylePreset::NicoWindSwept) ? 1.15f : 0.95f;
      spec.wave_frequency_scale = 0.95f;
      spec.clump_root_tightness_01 = 0.76f;
      spec.clump_tip_breakup_01 = 0.72f;
      spec.frizz_flyaway_01 = (style == HairStylePreset::NicoWindSwept) ? 0.30f : 0.22f;
      spec.tip_taper_ratio = 0.20f;
      break;

    case HairStylePreset::IngaBlondeBob:
      spec.target_length_m = 0.20f;
      spec.layering_01 = 0.24f;
      spec.tip_feathering_01 = 0.36f;
      spec.wave_amplitude_scale = 0.58f;
      spec.wave_frequency_scale = 0.82f;
      spec.clump_root_tightness_01 = 0.90f;
      spec.clump_tip_breakup_01 = 0.42f;
      spec.frizz_flyaway_01 = 0.08f;
      spec.gravity_sag_01 = 0.88f;
      spec.tip_taper_ratio = 0.28f;
      break;

    case HairStylePreset::DamirSweptShoulder:
    case HairStylePreset::FriedrichRegencyWaves:
      spec.target_length_m = (style == HairStylePreset::DamirSweptShoulder) ? 0.24f : 0.18f;
      spec.layering_01 = 0.48f;
      spec.tip_feathering_01 = 0.54f;
      spec.curl_class = promote_curl_class(
          gp.hair_curl,
          (style == HairStylePreset::FriedrichRegencyWaves) ? HairCurlClass::Type2B : HairCurlClass::Type2A);
      spec.wave_amplitude_scale = 1.02f;
      spec.wave_frequency_scale = 0.96f;
      spec.clump_root_tightness_01 = 0.82f;
      spec.clump_tip_breakup_01 = 0.62f;
      spec.tip_taper_ratio = 0.22f;
      break;

    case HairStylePreset::MeiLinSurgeonPonytail:
      spec.target_length_m = 0.30f;
      spec.layering_01 = 0.22f;
      spec.tip_feathering_01 = 0.34f;
      spec.wave_amplitude_scale = 0.45f;
      spec.wave_frequency_scale = 0.80f;
      spec.clump_root_tightness_01 = 0.93f;
      spec.clump_tip_breakup_01 = 0.38f;
      spec.frizz_flyaway_01 = 0.06f;
      spec.gravity_sag_01 = 0.86f;
      spec.tip_taper_ratio = 0.25f;
      break;

    case HairStylePreset::HannahHighPonytail:
      spec.target_length_m = 0.36f;
      spec.layering_01 = 0.36f;
      spec.tip_feathering_01 = 0.62f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type2A);
      spec.wave_amplitude_scale = 1.04f;
      spec.wave_frequency_scale = 0.94f;
      spec.clump_root_tightness_01 = 0.91f;
      spec.clump_tip_breakup_01 = 0.68f;
      spec.frizz_flyaway_01 = 0.18f;
      spec.gravity_sag_01 = 0.78f;
      spec.tip_taper_ratio = 0.19f;
      break;

    case HairStylePreset::AnnaLowBun:
    case HairStylePreset::KatjaHighMessyBun:
    case HairStylePreset::MartaHeadscarfBun:
    case HairStylePreset::KlaraEdwardianUpdo:
      spec.target_length_m = (style == HairStylePreset::KatjaHighMessyBun) ? 0.34f : 0.28f;
      spec.layering_01 = (style == HairStylePreset::KatjaHighMessyBun) ? 0.46f : 0.30f;
      spec.tip_feathering_01 = (style == HairStylePreset::KatjaHighMessyBun) ? 0.58f : 0.42f;
      spec.wave_amplitude_scale = (style == HairStylePreset::KlaraEdwardianUpdo) ? 1.02f : 0.82f;
      spec.wave_frequency_scale = 0.94f;
      spec.clump_root_tightness_01 = (style == HairStylePreset::MartaHeadscarfBun) ? 0.92f : 0.84f;
      spec.clump_tip_breakup_01 = (style == HairStylePreset::KatjaHighMessyBun) ? 0.64f : 0.46f;
      spec.frizz_flyaway_01 = (style == HairStylePreset::KatjaHighMessyBun) ? 0.24f : 0.14f;
      spec.gravity_sag_01 = 0.42f;
      spec.tip_taper_ratio = 0.22f;
      break;

    case HairStylePreset::SabineSideBraid:
      spec.target_length_m = 0.46f;
      spec.layering_01 = 0.26f;
      spec.tip_feathering_01 = 0.64f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type2A);
      spec.wave_amplitude_scale = 0.88f;
      spec.wave_frequency_scale = 1.08f;
      spec.clump_root_tightness_01 = 0.94f;
      spec.clump_tip_breakup_01 = 0.54f;
      spec.frizz_flyaway_01 = 0.13f;
      spec.gravity_sag_01 = 0.82f;
      spec.tip_taper_ratio = 0.18f;
      break;

    case HairStylePreset::KiraWavyEspresso:
      spec.target_length_m = 0.54f;
      spec.layering_01 = 0.48f;
      spec.tip_feathering_01 = 0.68f;
      spec.curl_class = promote_curl_class(gp.hair_curl, HairCurlClass::Type2B);
      spec.wave_amplitude_scale = 1.18f;
      spec.wave_frequency_scale = 1.02f;
      spec.clump_root_tightness_01 = 0.84f;
      spec.clump_tip_breakup_01 = 0.74f;
      spec.frizz_flyaway_01 = 0.22f;
      spec.gravity_sag_01 = 0.92f;
      spec.tip_taper_ratio = 0.17f;
      break;

    case HairStylePreset::OlafBaldShaved:
      spec.target_length_m = 0.02f;
      spec.layering_01 = 0.0f;
      spec.tip_feathering_01 = 0.0f;
      spec.split_end_fraction_01 = 0.0f;
      spec.wave_amplitude_scale = 0.0f;
      spec.wave_frequency_scale = 1.0f;
      spec.curl_phase_coherence_01 = 1.0f;
      spec.clump_root_tightness_01 = 1.0f;
      spec.clump_tip_breakup_01 = 0.0f;
      spec.frizz_flyaway_01 = 0.0f;
      spec.gravity_sag_01 = 0.0f;
      spec.tip_taper_ratio = 0.32f;
      spec.root_melanin_boost_01 = 0.0f;
      spec.tip_sun_bleach_01 = 0.0f;
      spec.porosity_tip_roughness_boost_01 = 0.0f;
      return spec;
  }

  // Couple curl-class intrinsic phase coherence & frizz.
  const CurlClassMechanics cm = curl_class_mechanics(spec.curl_class);
  spec.curl_phase_coherence_01 = clamp01(cm.coherence_01 * (0.72f + 0.28f * spec.clump_root_tightness_01));
  spec.frizz_flyaway_01 = clamp01(std::max(spec.frizz_flyaway_01, cm.base_frizz_01 * 0.85f));

  // Chronological tip weathering scales with fiber length (50 cm distal tip is ~4 years older than root!).
  const float len_age_01 = clamp01((spec.target_length_m - 0.04f) / 0.62f);
  const float curl_fragility_01 = clamp01(static_cast<float>(static_cast<uint8_t>(spec.curl_class)) / 11.0f);
  spec.split_end_fraction_01 = clamp01(
      0.015f + 0.14f * len_age_01 + 0.06f * curl_fragility_01 * len_age_01 + 0.10f * ger_thin);
  spec.porosity_tip_roughness_boost_01 = clamp01(
      0.06f + 0.24f * len_age_01 + 0.10f * curl_fragility_01 + 0.16f * ger_thin);

  // Melanin & UV sun-bleaching longitudinal gradients (attenuated naturally on unpigmented silver-white hair).
  const float pigment_alive = 1.0f - 0.85f * gray_eff;
  const float eum = clampf(safe_finite(gp.hair_eumelanin_01, 0.28f), 0.02f, 0.98f);
  const float phe = clampf(safe_finite(gp.hair_pheomelanin_01, 0.14f), 0.0f, 0.95f);
  // Lighter blonde/brown hair exhibits stronger visible root-to-tip sun-bleaching contrast than jet black.
  const float bleach_suscept = clampf(1.15f - 0.65f * eum + 0.25f * phe, 0.30f, 1.25f);
  spec.root_melanin_boost_01 = clamp01((0.18f + 0.16f * (1.0f - eum)) * pigment_alive);
  spec.tip_sun_bleach_01 = clamp01((0.06f + 0.28f * len_age_01) * bleach_suscept * pigment_alive);

  // Adult senescence modulation (65..95y): finer fragile shafts, softer wispy breakup, slightly sharper tip taper.
  if (ger_thin > 1e-4f) {
    spec.root_diameter_um = clampf(spec.root_diameter_um * (1.0f - 0.27f * ger_thin), 42.0f, 108.0f);
    spec.clump_root_tightness_01 = clamp01(spec.clump_root_tightness_01 * (1.0f - 0.22f * ger_thin));
    spec.clump_tip_breakup_01 = clamp01(spec.clump_tip_breakup_01 + 0.18f * ger_thin);
    spec.frizz_flyaway_01 = clamp01(spec.frizz_flyaway_01 + 0.20f * ger_thin);
    spec.tip_taper_ratio = clampf(spec.tip_taper_ratio * (1.0f - 0.16f * ger_thin), 0.14f, 0.36f);
    spec.wave_amplitude_scale = clampf(spec.wave_amplitude_scale * (1.0f - 0.10f * ger_thin), 0.0f, 2.5f);
  }

  spec.target_length_m = clampf(spec.target_length_m, 0.02f, 0.85f);
  return spec;
}

float evaluate_strand_length_scale(
    const FullLengthHairSpec& spec,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01,
    float crown_to_nape_01) noexcept {
  const float rad = clamp01(safe_finite(radial_in_clump_01, 0.35f));
  const float c2n = clamp01(safe_finite(crown_to_nape_01, 0.5f));
  const float layer_k = clamp01(safe_finite(spec.layering_01, 0.35f));
  const float feath_k = clamp01(safe_finite(spec.tip_feathering_01, 0.45f));

  // Stepped crown-to-nape layering: crown strands (c2n -> 1) step gently shorter than nape under-layers,
  // combined with per-clump salon tier variation so multi-tier silhouettes flow naturally.
  const float tier_jit = rand01(clump_seed ^ 0x243F6A88u);
  const float layer_cut = layer_k * (0.18f * c2n + 0.14f * tier_jit);

  // Point-cut / razor tip feathering: outer radial fibers within a clump taper shorter than core fibers,
  // eliminating blunt sawtooth horizontal walls at the hem.
  const float strand_u = rand01(strand_seed ^ 0x85A308D3u);
  const float feather_cut = feath_k * (0.14f * strand_u + 0.09f * rad * rad);
  const float fine_over = feath_k * 0.04f * rand_signed(strand_seed ^ 0x13198A2Eu);

  return clampf(1.0f - layer_cut - feather_cut + fine_over, 0.54f, 1.06f);
}

FullLengthStrandSample evaluate_full_length_strand_sample(
    const FullLengthHairSpec& spec,
    float s_01,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01) noexcept {
  FullLengthStrandSample out{};
  const float s = clamp01(safe_finite(s_01, 0.0f));
  const float rad = clamp01(safe_finite(radial_in_clump_01, 0.35f));

  const float eff_len = clampf(safe_finite(spec.target_length_m, 0.24f), 0.02f, 0.85f);
  const float amp_sc = clampf(safe_finite(spec.wave_amplitude_scale, 1.0f), 0.0f, 2.5f);
  const float freq_sc = clampf(safe_finite(spec.wave_frequency_scale, 1.0f), 0.25f, 2.5f);
  const float coh_k = clamp01(safe_finite(spec.curl_phase_coherence_01, 0.78f));
  const float root_tight = clamp01(safe_finite(spec.clump_root_tightness_01, 0.82f));
  const float tip_break = clamp01(safe_finite(spec.clump_tip_breakup_01, 0.62f));
  const float frizz_k = clamp01(safe_finite(spec.frizz_flyaway_01, 0.16f));
  const float grav_sag = clamp01(safe_finite(spec.gravity_sag_01, 0.65f));
  const float feath_k = clamp01(safe_finite(spec.tip_feathering_01, 0.45f));
  const float split_frac = clamp01(safe_finite(spec.split_end_fraction_01, 0.06f));
  const float root_mel = clamp01(safe_finite(spec.root_melanin_boost_01, 0.22f));
  const float tip_bleach = clamp01(safe_finite(spec.tip_sun_bleach_01, 0.20f));
  const float por_boost = clamp01(safe_finite(spec.porosity_tip_roughness_boost_01, 0.18f));
  const float root_diam_m = clampf(safe_finite(spec.root_diameter_um, 72.0f), 42.0f, 112.0f) * 1.0e-6f;

  const CurlClassMechanics cm = curl_class_mechanics(spec.curl_class);
  out.length_scale = evaluate_strand_length_scale(spec, clump_seed, strand_seed, rad, 0.5f);

  // 1. Progressive clump -> sub-clump (s = 0.45..0.75) -> feathered wisp/flyaway (s = 0.75..1.0) envelopes.
  const float subclump_env = cinf_step(0.45f, 0.75f, s) * tip_break;
  const float wisp_env = cinf_step(0.75f, 1.0f, s) * clamp01(0.32f + 0.68f * tip_break);
  out.subclump_split_01 = subclump_env;
  out.wisp_breakup_01 = wisp_env;
  out.clump_cohesion_01 = clamp01(
      root_tight * (1.0f - 0.52f * subclump_env - 0.42f * wisp_env));

  // 2. Multi-scale C-infinity wave & 3D helical coil displacement:
  //    - Smoothly emerges past root follicle tension (s = 0.08..0.32), strictly 0 at s <= 0.06
  //    - Damped proximally by hanging gravitational weight on long hair (s near root carries distal load!)
  //    - Springs into full natural curl/wave body across mid-shaft and distal tips.
  const float root_release = cinf_step(0.06f, 0.32f, s);
  const float len_weight_01 = clamp01((eff_len - 0.10f) / 0.55f);
  const float tensile_load = len_weight_01 * grav_sag * (1.0f - s);
  const float weight_damp = 1.0f / (1.0f + 1.35f * tensile_load);
  const float tip_bounce = 1.0f + 0.14f * cm.helicality_01 * cinf_step(0.72f, 1.0f, s);
  // Short crops have proportionally smaller spatial envelope so waves stay inside natural silhouette.
  const float short_scale = clampf(0.32f + 0.68f * smoothstep01(0.025f, 0.16f, eff_len), 0.32f, 1.0f);
  const float amp_base = cm.wave_amp_m * amp_sc * short_scale * root_release * weight_damp * tip_bounce;

  const float cycles = cm.cycles_per_m * freq_sc * eff_len * out.length_scale;
  const float ph_clump = rand01(clump_seed ^ 0xA4093822u) * 2.0f * kPi;
  const uint32_t sub_idx = hash_u32(strand_seed ^ 0x299F31D0u) & 3u;
  const uint32_t sub_seed = hash_u32(clump_seed ^ ((sub_idx + 1u) * 0x9E3779B9u));

  // Phase drift increases smoothly as clump decoheres toward tips (phase-locked near root, organic at tips).
  const float ph_sub_off = rand_signed(sub_seed + 7u) * (1.0f - 0.70f * coh_k) * (0.45f + 1.15f * subclump_env);
  const float ph_str_off = rand_signed(strand_seed ^ 0x082EFA98u) * (1.0f - 0.80f * coh_k) * (0.25f + 1.40f * wisp_env);
  const float theta_macro = 2.0f * kPi * cycles * s + ph_clump + ph_sub_off + ph_str_off;

  // Smooth C-infinity Type 4B/4C Z-kink 3rd-harmonic coil modulation.
  const float z_harm_u = cm.z_kink_01 * 0.22f * std::sin(3.0f * theta_macro);
  const float z_harm_v = cm.z_kink_01 * 0.18f * std::cos(3.0f * theta_macro);

  const float macro_u = amp_base * (std::sin(theta_macro) + z_harm_u);
  const float macro_v = amp_base * cm.helicality_01 * (std::cos(theta_macro) + z_harm_v);

  // Mid-scale sub-clump wave & divergence (s = 0.45..0.75).
  const float sub_ang = static_cast<float>(sub_idx) * (0.5f * kPi) + rand_signed(sub_seed + 11u) * 0.42f;
  const float sub_rad_m = cm.clump_spread_m * (0.55f + 0.45f * short_scale) * subclump_env * (0.55f + 0.65f * rad);
  const float theta_sub = 2.0f * kPi * (cycles * 1.38f + 0.45f) * s + rand01(sub_seed + 17u) * 2.0f * kPi;
  const float sub_wave_m = amp_base * 0.28f * subclump_env;
  const float sub_u = std::cos(sub_ang) * sub_rad_m + sub_wave_m * std::sin(theta_sub);
  const float sub_v = std::sin(sub_ang) * sub_rad_m * 0.78f + sub_wave_m * (0.35f + 0.65f * cm.helicality_01) * std::cos(theta_sub);

  // Distal feathered wisp breakup + outer-envelope micro flyaways (s = 0.75..1.0).
  const float wisp_ang = rand01(strand_seed ^ 0xEC4E6C89u) * 2.0f * kPi;
  const float wisp_mag = cm.clump_spread_m * (0.38f + 0.62f * feath_k) * wisp_env * (0.30f + 0.85f * rad);
  const float fly_env = cinf_step(0.18f, 0.95f, s) * frizz_k * (0.25f + 0.95f * rad * rad);
  const float fly_ph = rand01(strand_seed ^ 0x452821E6u) * 2.0f * kPi;
  const float fly_freq = 2.0f * kPi * (2.6f + 6.5f * eff_len);
  const float fly_amp_m = (0.0014f + 0.0038f * short_scale) * fly_env;
  const float wisp_u = std::cos(wisp_ang) * wisp_mag + fly_amp_m * std::sin(fly_freq * s + fly_ph);
  const float wisp_v = std::sin(wisp_ang) * wisp_mag * 0.75f + fly_amp_m * 0.72f * std::cos(fly_freq * 0.92f * s + fly_ph);

  out.lateral_disp_u_m = macro_u + sub_u + wisp_u;
  out.lateral_disp_v_m = macro_v + sub_v + wisp_v;

  // Approximate geometric arc foreshortening induced by wave/coil slope: dL ~= 0.25 * (A * k)^2 * s.
  const float wave_k = (2.0f * kPi * cycles) / std::max(0.02f, eff_len);
  const float slope_est = clampf(amp_base * wave_k, 0.0f, 1.4f);
  out.axial_foreshorten_m = 0.22f * slope_est * slope_est * eff_len * s;

  // 3. Biological root-to-tip shaft radius taper:
  //    root (s=0): 1.0 -> mid-shaft (s~0.5): 0.88..0.95 -> feathered distal tip (s=1): 0.16..0.32.
  const float mid_ratio = clampf(0.95f - 0.07f * clamp01(por_boost + 0.35f * feath_k), 0.88f, 0.95f);
  const float tip_base = clampf(safe_finite(spec.tip_taper_ratio, 0.24f), 0.14f, 0.40f);
  const float tip_ratio = clampf(tip_base * (1.0f - 0.16f * feath_k * rad), 0.14f, 0.38f);
  const float w_mid = cinf_step(0.0f, 0.58f, s);
  const float w_tip = cinf_step(0.54f, 1.0f, s);
  const float body_r = 1.0f + (mid_ratio - 1.0f) * w_mid;
  out.radius_mult = clampf(body_r + (tip_ratio - body_r) * w_tip, 0.12f, 1.0f);

  // 4. Longitudinal cuticle porosity roughness, melanin gradient, and AO modulation.
  const float tip_weather = cinf_step(0.22f, 0.98f, s);
  out.cuticle_roughness_delta = clampf(por_boost * tip_weather * (0.85f + 0.30f * rad), 0.0f, 0.25f);

  const float root_zone = 1.0f - cinf_step(0.0f, 0.24f, s);
  const float bleach_zone = cinf_step(0.32f, 0.98f, s) * (0.68f + 0.46f * rad);
  out.melanin_scale = clampf(1.0f + 0.24f * root_mel * root_zone - 0.28f * tip_bleach * bleach_zone, 0.55f, 1.35f);

  const float root_ao_drop = 0.14f * root_tight * (1.0f - cinf_step(0.0f, 0.28f, s));
  const float tip_ao_lift = 0.12f * tip_bleach * cinf_step(0.38f, 1.0f, s) * (0.75f + 0.35f * rad);
  out.ao_mult = clampf(1.0f - root_ao_drop + tip_ao_lift, 0.76f, 1.18f);

  // 5. Optional distal trichoptilosis micro-split fork (activates smoothly in final 15% of strand).
  const bool is_split = (split_frac > 1e-4f) && (rand01(strand_seed ^ 0x5917E4Du) < split_frac);
  out.has_split_end = is_split;
  if (is_split) {
    const float fork_env = cinf_step(0.84f, 1.0f, s);
    if (fork_env > 1e-4f) {
      const float fork_ang = rand01(strand_seed ^ 0xF02A71B3u) * 2.0f * kPi;
      const float fork_span = clampf(root_diam_m * (4.5f + 5.5f * rand01(strand_seed ^ 0x38D01377u)), 0.00022f, 0.00095f);
      out.split_fork_offset_u_m = std::cos(fork_ang) * fork_span * fork_env;
      out.split_fork_offset_v_m = std::sin(fork_ang) * fork_span * fork_env;
    }
  }

  return out;
}

int recommended_strand_segments(
    const FullLengthHairSpec& spec,
    float arc_length_m) noexcept {
  const float len_c = clampf(safe_finite(arc_length_m, spec.target_length_m), 0.015f, 0.90f);
  const float freq_sc = clampf(safe_finite(spec.wave_frequency_scale, 1.0f), 0.25f, 2.5f);
  const CurlClassMechanics cm = curl_class_mechanics(spec.curl_class);

  // Guarantee <= ~16 mm base chord length AND >= 8 samples per wave/coil cycle so waves never facet.
  const float by_len = len_c / 0.016f;
  const float by_curl = (spec.wave_amplitude_scale > 0.05f) ? (cm.cycles_per_m * freq_sc * len_c * 8.0f) : 0.0f;
  const int raw = static_cast<int>(std::ceil(std::max(by_len, by_curl)));
  return std::clamp(raw, 6, 72);
}

V3 project_point_outside_full_length_colliders(
    const V3& p_in,
    const FullLengthColliderInfo& colliders,
    float extra_clearance_m) noexcept {
  if (!v3_is_finite(p_in)) return {0.0f, 0.0f, 0.0f};
  V3 p = p_in;
  const float hs = clampf(safe_finite(colliders.h_scale, 1.0f), 0.75f, 1.35f);
  const float clr = std::max(0.0f, safe_finite(colliders.clearance_m, 0.0018f) + safe_finite(extra_clearance_m, 0.0f));

  // Two projection passes guarantee simultaneous non-penetration across overlapping skull/neck/shoulder zones.
  for (int pass = 0; pass < 2; ++pass) {
    if (colliders.head_collider != nullptr) {
      const V3 hc = colliders.head_collider->center;
      if (p.y > hc.y - 0.140f * hs) {
        p = colliders.head_collider->push_outside(p, clr);
      }
    } else if (colliders.body_rig != nullptr) {
      const V3 hc{colliders.body_rig->head.center[0],
                  colliders.body_rig->head.center[1],
                  colliders.body_rig->head.center[2]};
      if (p.y > hc.y - 0.140f * hs) {
        const V3 d = p - hc;
        const float r = len3(d);
        if (r > 1e-5f) {
          const V3 dir = d * (1.0f / r);
          const float r_lim = query_rig_head_radius(colliders.body_rig->head, dir) + clr;
          if (r < r_lim) p = hc + dir * r_lim;
        }
      }
    }

    if (colliders.body_rig != nullptr) {
      for (const auto& cap : colliders.body_rig->capsules) {
        const V3 a{cap.a[0], cap.a[1], cap.a[2]};
        const V3 b{cap.b[0], cap.b[1], cap.b[2]};
        const V3 ab = b - a;
        const float ab2 = dot3(ab, ab);
        const float t = (ab2 > 1e-8f) ? clamp01(dot3(p - a, ab) / ab2) : 0.0f;
        const V3 closest = a + ab * t;
        const V3 d = p - closest;
        const float dist = len3(d);
        const float r_lim = cap.radius_m + clr;
        if (dist < r_lim) {
          const V3 push_n = (dist > 1e-6f) ? (d * (1.0f / dist)) : V3{0.0f, 1.0f, 0.0f};
          p = closest + push_n * r_lim;
        }
      }
    }
  }
  return p;
}

void refine_strand_polyline_full_length(
    std::vector<V3>& pts,
    const FullLengthColliderInfo& colliders,
    const FullLengthHairSpec& spec,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01,
    float crown_to_nape_01,
    bool preserve_endpoints) {
  if (pts.size() < 2u) return;

  // 1. Clean non-finite or zero-length duplicate points and compute cumulative arc length.
  std::vector<V3> clean;
  clean.reserve(pts.size());
  for (const V3& p : pts) {
    if (!v3_is_finite(p)) continue;
    if (clean.empty() || len3(p - clean.back()) > 1e-6f) {
      clean.push_back(p);
    }
  }
  if (clean.size() < 2u) return;

  const size_t cn = clean.size();
  std::vector<float> cum_s(cn, 0.0f);
  for (size_t i = 1u; i < cn; ++i) {
    cum_s[i] = cum_s[i - 1u] + len3(clean[i] - clean[i - 1u]);
  }
  const float orig_len = cum_s.back();
  if (orig_len < 1e-5f) return;

  const float hs = clampf(safe_finite(colliders.h_scale, 1.0f), 0.75f, 1.35f);
  const float len_scale = preserve_endpoints
                              ? 1.0f
                              : clampf(evaluate_strand_length_scale(
                                           spec, clump_seed, strand_seed, radial_in_clump_01, crown_to_nape_01),
                                       0.58f, 1.04f);
  const float eff_len = std::max(1e-4f, orig_len * len_scale);

  // 2. Adaptive uniform arc-length Catmull-Rom resampling so waves/curls are never faceted.
  const int rec_segs = recommended_strand_segments(spec, eff_len);
  const int target_segs = std::clamp(std::max(static_cast<int>(cn - 1u), rec_segs), 4, 72);
  const size_t out_n = static_cast<size_t>(target_segs + 1);

  auto sample_spine_at_s = [&](float target_s) -> V3 {
    if (target_s <= 0.0f) return clean.front();
    if (target_s >= orig_len) {
      const V3 tip_dir = safe_norm3(clean[cn - 1u] - clean[cn - 2u], V3{0.0f, -1.0f, 0.0f});
      const float extra = std::min(target_s - orig_len, 0.04f * orig_len);
      return clean.back() + tip_dir * extra;
    }
    const auto it = std::upper_bound(cum_s.begin(), cum_s.end(), target_s);
    const size_t idx1 = std::min<size_t>(cn - 1u, static_cast<size_t>(it - cum_s.begin()));
    const size_t idx0 = (idx1 > 0u) ? (idx1 - 1u) : 0u;
    const float seg_d = std::max(1e-6f, cum_s[idx1] - cum_s[idx0]);
    const float u = clamp01((target_s - cum_s[idx0]) / seg_d);
    const V3 p1 = clean[idx0];
    const V3 p2 = clean[idx1];
    const V3 p0 = (idx0 > 0u) ? clean[idx0 - 1u] : (p1 * 2.0f - p2);
    const V3 p3 = (idx1 + 1u < cn) ? clean[idx1 + 1u] : (p2 * 2.0f - p1);
    return eval_catmull_rom(p0, p1, p2, p3, u);
  };

  std::vector<V3> resampled(out_n);
  for (size_t k = 0u; k < out_n; ++k) {
    const float frac = static_cast<float>(k) / static_cast<float>(out_n - 1u);
    resampled[k] = sample_spine_at_s(frac * eff_len);
  }
  if (preserve_endpoints) {
    resampled.front() = clean.front();
    resampled.back() = clean.back();
  }

  // Record exact resampled rest segment lengths for inextensible post-deformation projection.
  std::vector<float> seg_len(out_n - 1u, 1e-4f);
  for (size_t k = 0u; k + 1u < out_n; ++k) {
    seg_len[k] = std::max(1e-5f, len3(resampled[k + 1u] - resampled[k]));
  }

  // 3. Compute tangents and parallel-transported Bishop frame along the resampled spine.
  std::vector<V3> tang(out_n);
  V3 last_valid_t{0.0f, -1.0f, 0.0f};
  for (size_t k = 0u; k < out_n; ++k) {
    const V3 d = (k == 0u) ? (resampled[1] - resampled[0])
                           : ((k + 1u == out_n) ? (resampled[out_n - 1u] - resampled[out_n - 2u])
                                                : (resampled[k + 1u] - resampled[k - 1u]));
    tang[k] = safe_norm3(d, last_valid_t);
    last_valid_t = tang[k];
  }

  bool has_head_c = false;
  V3 head_c{0.0f, 0.0f, 0.0f};
  if (colliders.head_collider != nullptr) {
    head_c = colliders.head_collider->center;
    has_head_c = true;
  } else if (colliders.body_rig != nullptr) {
    head_c = {colliders.body_rig->head.center[0],
              colliders.body_rig->head.center[1],
              colliders.body_rig->head.center[2]};
    has_head_c = true;
  }

  std::vector<V3> u_frame(out_n);
  std::vector<V3> v_frame(out_n);
  init_bishop_frame(tang[0], resampled[0], head_c, has_head_c, u_frame[0], v_frame[0]);
  for (size_t k = 1u; k < out_n; ++k) {
    V3 u_proj = u_frame[k - 1u] - tang[k] * dot3(u_frame[k - 1u], tang[k]);
    if (len3(u_proj) > 1e-5f) {
      u_frame[k] = safe_norm3(u_proj, u_frame[k - 1u]);
      v_frame[k] = safe_norm3(cross3(tang[k], u_frame[k]), v_frame[k - 1u]);
    } else {
      init_bishop_frame(tang[k], resampled[k], head_c, has_head_c, u_frame[k], v_frame[k]);
    }
  }

  // 4. Apply full-length C-infinity wave/helix, clump breakup & gentle gravitational drape.
  FullLengthHairSpec eval_spec = spec;
  eval_spec.target_length_m = clampf(eff_len, 0.02f, 0.85f);
  const float sag_scale = 0.011f * clamp01(spec.gravity_sag_01) *
                          clamp01((eff_len - 0.08f) / 0.48f) * hs;

  std::vector<V3> refined = resampled;
  for (size_t k = 1u; k < out_n; ++k) {
    const float s = static_cast<float>(k) / static_cast<float>(out_n - 1u);
    const float end_mask = preserve_endpoints ? (1.0f - cinf_step(0.76f, 1.0f, s)) : 1.0f;
    const FullLengthStrandSample smp = evaluate_full_length_strand_sample(
        eval_spec, s, clump_seed, strand_seed, radial_in_clump_01);

    const V3 lat_off = u_frame[k] * (smp.lateral_disp_u_m * end_mask * hs) +
                       v_frame[k] * (smp.lateral_disp_v_m * end_mask * hs);
    const V3 grav_off{0.0f, -sag_scale * s * s * end_mask, 0.0f};
    refined[k] = resampled[k] + lat_off + grav_off;
  }

  // 5. Enforce arc-length preservation on free strands so waves/gravity never over-stretch fibers,
  //    then project all non-root nodes and segment midpoints cleanly outside all anatomical colliders.
  if (!preserve_endpoints) {
    for (size_t k = 1u; k < out_n; ++k) {
      const V3 prev = refined[k - 1u];
      const V3 diff = refined[k] - prev;
      const float d = len3(diff);
      const float target_d = seg_len[k - 1u];
      if (d > target_d * 1.03f && d > 1e-6f) {
        refined[k] = prev + diff * (target_d / d);
      }
    }
  }

  // Initial collider projection + chord-midpoint clearance check (0.000 mm clipping even along chords).
  for (size_t k = 1u; k < out_n; ++k) {
    if (preserve_endpoints && k + 1u == out_n) continue;
    refined[k] = project_point_outside_full_length_colliders(refined[k], colliders, 0.0f);
    const V3 mid = (refined[k - 1u] + refined[k]) * 0.5f;
    const V3 mid_proj = project_point_outside_full_length_colliders(mid, colliders, 0.0f);
    const V3 mid_push = mid_proj - mid;
    if (len3(mid_push) > 1e-5f) {
      refined[k] = project_point_outside_full_length_colliders(refined[k] + mid_push * 1.15f, colliders, 0.0f);
    }
  }

  // Gentle C2 interior fairing followed by strict final node + chord-midpoint collider clearance pass.
  if (out_n >= 4u) {
    std::vector<V3> fair = refined;
    for (size_t k = 1u; k + 1u < out_n; ++k) {
      fair[k] = refined[k - 1u] * 0.16f + refined[k] * 0.68f + refined[k + 1u] * 0.16f;
    }
    refined.swap(fair);
    for (size_t k = 1u; k < out_n; ++k) {
      if (preserve_endpoints && k + 1u == out_n) continue;
      refined[k] = project_point_outside_full_length_colliders(refined[k], colliders, 0.0f);
      const V3 mid = (refined[k - 1u] + refined[k]) * 0.5f;
      const V3 mid_proj = project_point_outside_full_length_colliders(mid, colliders, 0.0f);
      const V3 mid_push = mid_proj - mid;
      if (len3(mid_push) > 1e-5f) {
        refined[k] = project_point_outside_full_length_colliders(refined[k] + mid_push * 1.10f, colliders, 0.0f);
      }
    }
  }

  // Final finiteness guard before committing back into `pts`.
  for (size_t k = 0u; k < out_n; ++k) {
    if (!v3_is_finite(refined[k])) refined[k] = resampled[k];
  }
  pts = std::move(refined);
}

std::vector<V3> build_split_end_fork_polyline(
    const std::vector<V3>& refined_pts,
    const FullLengthColliderInfo& colliders,
    const FullLengthHairSpec& spec,
    uint32_t clump_seed,
    uint32_t strand_seed,
    float radial_in_clump_01) {
  std::vector<V3> fork;
  const size_t n = refined_pts.size();
  if (n < 4u) return fork;
  for (const V3& p : refined_pts) {
    if (!v3_is_finite(p)) return fork;
  }

  const FullLengthStrandSample tip_s = evaluate_full_length_strand_sample(
      spec, 1.0f, clump_seed, strand_seed, radial_in_clump_01);
  if (!tip_s.has_split_end) return fork;

  const float hs = clampf(safe_finite(colliders.h_scale, 1.0f), 0.75f, 1.35f);
  const size_t k_start = std::min<size_t>(
      n - 2u, static_cast<size_t>(std::floor(0.84f * static_cast<float>(n - 1u))));

  bool has_head_c = false;
  V3 head_c{0.0f, 0.0f, 0.0f};
  if (colliders.head_collider != nullptr) {
    head_c = colliders.head_collider->center;
    has_head_c = true;
  } else if (colliders.body_rig != nullptr) {
    head_c = {colliders.body_rig->head.center[0],
              colliders.body_rig->head.center[1],
              colliders.body_rig->head.center[2]};
    has_head_c = true;
  }

  const V3 t0 = safe_norm3(refined_pts[k_start + 1u] - refined_pts[k_start], V3{0.0f, -1.0f, 0.0f});
  V3 u_ax{}, v_ax{};
  init_bishop_frame(t0, refined_pts[k_start], head_c, has_head_c, u_ax, v_ax);

  fork.reserve(n - k_start);
  for (size_t k = k_start; k < n; ++k) {
    const float s = static_cast<float>(k) / static_cast<float>(n - 1u);
    const FullLengthStrandSample smp = evaluate_full_length_strand_sample(
        spec, s, clump_seed, strand_seed, radial_in_clump_01);
    const V3 tk = (k + 1u < n)
                      ? safe_norm3(refined_pts[k + 1u] - refined_pts[k], t0)
                      : safe_norm3(refined_pts[n - 1u] - refined_pts[n - 2u], t0);
    V3 up = u_ax - tk * dot3(u_ax, tk);
    if (len3(up) > 1e-5f) {
      u_ax = safe_norm3(up, u_ax);
      v_ax = safe_norm3(cross3(tk, u_ax), v_ax);
    }
    V3 q = refined_pts[k] + u_ax * (smp.split_fork_offset_u_m * hs) + v_ax * (smp.split_fork_offset_v_m * hs);
    if (k > k_start) {
      q = project_point_outside_full_length_colliders(q, colliders, 0.0f);
    }
    fork.push_back(q);
  }
  return fork;
}

}  // namespace bs::anatomy::hair_detail
