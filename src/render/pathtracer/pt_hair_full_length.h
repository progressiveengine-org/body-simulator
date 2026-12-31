// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Full-Length Photographic Hair Optical Marschner/Chiang BSDF & Root-to-Tip Shading Module.
 *
 * Models physical optical evolution along the entire keratin fiber arc length u_along in [0, 1]
 * (scalp follicle root 0.0 -> sunlit mid-shaft -> feathered distal tip 1.0) for adult human hair
 * (ages 18-95y) across all melanin genotypes and hairstyle lengths:
 *   1. Natural follicular root depth (u < 0.16) & soft scalp-proximity ambient transition
 *      (eliminates harsh dark wig borders along hairline and parting lines).
 *   2. Multi-tonal lock-coherent clump warmth + high-frequency per-strand highlight/lowlight jitter
 *      plus biologically accurate stochastic salt-and-pepper strandwise graying (IRF4 + age).
 *   3. Distal UV photo-oxidation & sun-kissed tip lightening (u > 0.55, stronger on long hair)
 *      coupled to cuticle porosity, longitudinal/azimuthal roughness (beta_m, beta_n), and
 *      enhanced backlit TT forward-transmission halos.
 *   4. Cuticle-scale longitudinal tilt (alpha in [-3.5..-2.5] deg) & elliptical azimuthal glint
 *      modulation cleanly separating primary white specular R from warmer secondary TRT lobes.
 *   5. C2 quintic feathered micro-tip optical opacity tapering over the final 5-8% of strand
 *      length so distal ends look organically wispy rather than chopped cylinders.
 *   6. Strictly energy-conserving dual-scattering / multiple-scattering lobe weights
 *      (w_r + w_tt + w_trt + w_ms <= 1.0 per RGB channel, zero fireflies).
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "render/pathtracer/pt_math_bvh.h"

namespace bs::render::pt {

using bs::render::PtRenderOptions;
using bs::render::pt_detail::BsdfClass;
using bs::render::pt_detail::HitInfo;
using bs::render::pt_detail::SurfaceProps;
using bs::render::pt_detail::V3;
using bs::render::pt_detail::clamp01;
using bs::render::pt_detail::clamp_v3;
using bs::render::pt_detail::dot3;
using bs::render::pt_detail::is_finite3;
using bs::render::pt_detail::kInvPi;
using bs::render::pt_detail::kPi;
using bs::render::pt_detail::kTwoPi;
using bs::render::pt_detail::len3;
using bs::render::pt_detail::lerp3;
using bs::render::pt_detail::luminance3;
using bs::render::pt_detail::norm3;
using bs::render::pt_detail::schlick_fresnel;
using bs::render::pt_detail::smoothstep01;

namespace hair_opt_detail {

inline float safe_f(float x, float fallback) noexcept {
  return std::isfinite(x) ? x : fallback;
}

inline float mix_f(float a, float b, float t) noexcept {
  return a + (b - a) * t;
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline float hash_to_u01(uint32_t h) noexcept {
  return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float hash_to_signed(uint32_t h) noexcept {
  return hash_to_u01(h) * 2.0f - 1.0f;
}

/// Zero-mean triangular distribution in [-1, +1] for natural follicular pigment clustering.
inline float hash_to_tri(uint32_t seed_a, uint32_t seed_b) noexcept {
  return hash_to_u01(hash_u32(seed_a)) - hash_to_u01(hash_u32(seed_b));
}

inline uint32_t quantize_coord_hash(const V3& p, float freq) noexcept {
  const float fx = std::clamp(safe_f(p.x, 0.0f) * freq, -1.0e6f, 1.0e6f);
  const float fy = std::clamp(safe_f(p.y, 0.0f) * freq, -1.0e6f, 1.0e6f);
  const float fz = std::clamp(safe_f(p.z, 0.0f) * freq, -1.0e6f, 1.0e6f);
  const uint32_t ix = static_cast<uint32_t>(static_cast<int32_t>(std::floor(fx)));
  const uint32_t iy = static_cast<uint32_t>(static_cast<int32_t>(std::floor(fy)));
  const uint32_t iz = static_cast<uint32_t>(static_cast<int32_t>(std::floor(fz)));
  return hash_u32((ix * 374761393u) ^ (iy * 668265263u) ^ (iz * 2147483647u));
}

/// Beer-Lambert linear keratin reflectance for cortical eumelanin and pheomelanin concentrations.
inline V3 eval_melanin_albedo_linear(float eum, float pheo) noexcept {
  const float e = clamp01(eum);
  const float p = clamp01(pheo);
  const float r = std::clamp(0.80f * std::exp(-3.45f * e - 0.14f * p), 0.014f, 0.86f);
  const float g = std::clamp(0.75f * std::exp(-3.72f * e - 0.86f * p - 0.78f * p * p), 0.011f, 0.82f);
  const float b = std::clamp(0.69f * std::exp(-3.98f * e - 1.90f * p - 2.05f * p * p), 0.008f, 0.76f);
  return {r, g, b};
}

/// Single-fiber Beer-Lambert cortical absorption coefficient sigma_a >= 0 derived from linear albedo.
inline V3 eval_sigma_a_from_albedo(const V3& albedo, float beta_n) noexcept {
  const float bn_scale = std::clamp(1.0f - 0.18f * (std::clamp(beta_n, 0.16f, 0.65f) - 0.30f), 0.84f, 1.08f);
  auto ch = [&](float c) noexcept -> float {
    const float cs = std::clamp(safe_f(c, 0.2f), 0.006f, 0.96f);
    return std::max(0.0f, -0.55f * std::log(cs) * bn_scale);
  };
  return {ch(albedo.x), ch(albedo.y), ch(albedo.z)};
}

}  // namespace hair_opt_detail

/// Input parameters for full-length longitudinal hair optical profile evaluation.
struct HairLongitudinalInput {
  float u_along = 0.5f;                 // Normalized arc-length along strand: 0.0 = root, 1.0 = tip
  uint32_t strand_hash = 0u;            // Deterministic per-strand ID hash
  uint32_t clump_hash = 0u;             // Optional lock/clump ID hash (0 = derived from strand_hash >> 4)
  float base_eumelanin = 0.28f;         // [0..1] cortical eumelanin concentration
  float base_pheomelanin = 0.14f;       // [0..1] cortical pheomelanin concentration
  float base_graying = 0.0f;            // [0..1] genetic/IRF4 baseline graying fraction
  float age_years = 24.0f;              // Adult age in [18..95] years
  float hair_length_factor = 0.55f;     // [0..1] 0 = short buzz/crop, 0.5 = medium, 1.0 = long hair
  float base_roughness = 0.26f;         // [0.14..0.55] baseline curl-coupled cuticle roughness
  V3 base_albedo{-1.0f, -1.0f, -1.0f};  // Optional calibrated linear RGB override (< 0 derives from melanin)
  float scalp_ao = 1.0f;                // Optional canopy AO [0..1]
};

/// Evaluated optical, chromophore, cuticle, and tapering state at normalized position u_along.
struct HairLongitudinalProfile {
  // Effective cortical chromophores and stochastic strandwise depigmentation
  float eff_eumelanin = 0.28f;
  float eff_pheomelanin = 0.14f;
  float strand_silver_01 = 0.0f;        // 0 = pigmented strand, 1 = silver-white strand

  // Spectral absorption and linear scattering tints
  V3 sigma_a{0.4f, 0.6f, 0.9f};         // Beer-Lambert cortical absorption coefficient (>= 0)
  V3 albedo{0.25f, 0.18f, 0.10f};       // Linear RGB reflectance in [0.008..0.94]
  V3 tt_tint{0.35f, 0.26f, 0.16f};      // Backlit forward-transmission tint
  V3 trt_tint{0.30f, 0.20f, 0.11f};     // Secondary internal-reflection highlight tint

  // Longitudinal root-to-tip shading factors
  float root_depth_factor = 1.0f;       // Subtle melanin/luminance depth near scalp root (u < 0.16)
  float scalp_soft_ao = 1.0f;           // Soft scalp-proximity ambient factor [0.80..1.0]
  float uv_bleach_01 = 0.0f;            // Distal UV photo-oxidation fraction [0..1]
  float strand_tone_shift = 0.0f;       // Signed per-strand highlight/lowlight jitter [-1..+1]
  float clump_warmth_shift = 0.0f;      // Signed clump warmth/coolness ribbon shift [-1..+1]

  // Cuticle micro-geometry (Marschner / Chiang)
  float cuticle_tilt_deg = -3.0f;       // Cuticle tilt alpha strictly in [-3.5..-2.5] deg
  float cuticle_tilt_rad = -0.05235988f;
  float beta_m = 0.26f;                 // Longitudinal roughness (M lobe)
  float beta_n = 0.30f;                 // Azimuthal roughness (N lobe)
  float porosity_01 = 0.0f;             // Distal cuticle weathering/porosity [0..1]
  float tt_transmission_boost = 1.0f;   // Distal backlit TT translucency boost [1.0..1.45]
  float azimuthal_glint_mod = 1.0f;     // Elliptical twist azimuthal glint modulation [0.82..1.18]

  // Feathered distal tip optical opacity
  float tip_opacity = 1.0f;             // Smooth C2 fade from 1.0 to 0.0 over final 5-8% of strand
};

/// Strictly energy-conserving Marschner + Dual-Scattering per-channel lobe weights (sum <= 1.0).
struct HairFullLengthMsWeights {
  V3 w_r{0.0f, 0.0f, 0.0f};
  V3 w_tt{0.0f, 0.0f, 0.0f};
  V3 w_trt{0.0f, 0.0f, 0.0f};
  V3 w_ms{0.0f, 0.0f, 0.0f};
  V3 total{0.0f, 0.0f, 0.0f};
  float ms_fraction = 0.0f;
};

/// Decomposed directional BSDF lobe contributions for Marschner R, TT, TRT, and Dual-Scattering MS.
struct HairFullLengthBsdfEval {
  V3 r{0.0f, 0.0f, 0.0f};
  V3 tt{0.0f, 0.0f, 0.0f};
  V3 trt{0.0f, 0.0f, 0.0f};
  V3 ms{0.0f, 0.0f, 0.0f};
  V3 total{0.0f, 0.0f, 0.0f};
  float r_long = 0.0f;
  float tt_long = 0.0f;
  float trt_long = 0.0f;
};

/// Feathered micro-tip optical opacity tapering over the final 5-8% of strand arc length.
/// Returns 1.0 along root and mid-shaft, then fades C2-smoothly to 0.0 at u_along = 1.0.
[[nodiscard]] inline float tip_opacity_factor(float u_along, float feather_span = 0.07f) noexcept {
  const float u = clamp01(hair_opt_detail::safe_f(u_along, 0.5f));
  const float span = std::clamp(hair_opt_detail::safe_f(feather_span, 0.07f), 0.05f, 0.08f);
  const float u_start = 1.0f - span;
  if (u <= u_start) return 1.0f;
  if (u >= 1.0f) return 0.0f;
  const float t = clamp01((u - u_start) / span);
  const float fade = t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
  return clamp01(1.0f - fade);
}

/// Evaluates the complete root-to-tip longitudinal pigment, graying, UV photo-oxidation,
/// cuticle-scale, porosity, and feathered micro-tip optical profile for one hair fiber.
[[nodiscard]] inline HairLongitudinalProfile eval_hair_longitudinal_profile(
    const HairLongitudinalInput& in) noexcept {
  using namespace hair_opt_detail;

  HairLongitudinalProfile out{};
  const float u = clamp01(safe_f(in.u_along, 0.5f));
  const float base_eum = clamp01(safe_f(in.base_eumelanin, 0.28f));
  const float base_pheo = clamp01(safe_f(in.base_pheomelanin, 0.14f));
  const float base_gray = clamp01(safe_f(in.base_graying, 0.0f));
  const float age = std::clamp(safe_f(in.age_years, 24.0f), 18.0f, 95.0f);
  const float hair_len = clamp01(safe_f(in.hair_length_factor, 0.55f));
  const float base_r = std::clamp(safe_f(in.base_roughness, 0.26f), 0.14f, 0.55f);
  const float scalp_ao_in = clamp01(safe_f(in.scalp_ao, 1.0f));

  const uint32_t s_hash = in.strand_hash;
  const uint32_t c_hash = (in.clump_hash != 0u) ? in.clump_hash
                                                : hash_u32((s_hash >> 4u) ^ 0x9e3779b9u);

  // 1. Multi-tonal lock-coherent clump warmth + per-strand highlight/lowlight distribution
  const float clump_warm = hash_to_tri(c_hash ^ 0x243f6a88u, c_hash ^ 0x85a308d3u);
  const float strand_tone = hash_to_tri(s_hash ^ 0x13198a2eu, s_hash ^ 0x03707344u);
  const float strand_rough_jit = hash_to_tri(s_hash ^ 0xa4093822u, s_hash ^ 0x299f31d0u);
  const float strand_tilt_jit = hash_to_signed(hash_u32(s_hash ^ 0x082efa98u));
  const float tip_span_u = hash_to_u01(hash_u32(s_hash ^ 0xec4e6c89u));
  out.clump_warmth_shift = clump_warm;
  out.strand_tone_shift = strand_tone;

  // 2. Stochastic salt-and-pepper strandwise graying (follicular melanocyte stem-cell exhaustion)
  //    Adult age progression: 0% baseline <= 30y, ~30% at 50y, ~67% at 64y, ~95% at 84..95y.
  const float age_gray = smoothstep01(30.0f, 84.0f, age) * 0.95f;
  const float eff_gray_frac = clamp01(std::max(base_gray, age_gray));
  float silver_01 = 0.0f;
  if (eff_gray_frac >= 0.999f) {
    silver_01 = 1.0f;
  } else if (eff_gray_frac > 0.001f) {
    const float u_gray_strand = hash_to_u01(hash_u32(s_hash ^ 0x517cc1b7u));
    const float u_gray_clump = hash_to_u01(hash_u32(c_hash ^ 0x452821e6u));
    // Predominantly per-strand binary salt-and-pepper with subtle 18% lock streak coherence
    const float u_gray_eff = 0.82f * u_gray_strand + 0.18f * u_gray_clump;
    // Narrow 8% transition band keeps middle-aged hair authentically salt-and-pepper rather than dull flat gray
    silver_01 = 1.0f - smoothstep01(eff_gray_frac - 0.04f, eff_gray_frac + 0.04f, u_gray_eff);
  }
  out.strand_silver_01 = clamp01(silver_01);

  // 3. Natural root depth (u < 0.16): fresh follicular melanin richness & soft scalp-proximity shading.
  //    Calibrated blonde root easing keeps Northern-German ash-blonde scalp roots authentic medium ash-blonde
  //    rather than dark espresso brown while preserving smooth natural root-to-tip gradation.
  const float root_prox = 1.0f - smoothstep01(0.0f, 0.16f, u);
  const float blonde_root_ease = 1.0f - 0.44f * (1.0f - smoothstep01(0.06f, 0.34f, base_eum));
  const float root_mel_add = root_prox * (0.036f + 0.024f * hair_len) * blonde_root_ease *
                             (1.0f - 0.65f * base_eum) * (1.0f - silver_01);
  out.root_depth_factor = 1.0f - root_prox * (0.118f - 0.035f * silver_01);
  const float soft_scalp_base = 1.0f - root_prox * (0.125f - 0.045f * (1.0f - base_eum));
  out.scalp_soft_ao = clamp01(soft_scalp_base * (0.88f + 0.12f * scalp_ao_in));

  // 4. Distal UV photo-oxidation & sun-kissed tip lightening (accelerates for u > 0.55, stronger on long hair)
  const float mid_sun = smoothstep01(0.16f, 0.85f, u) * 0.18f;
  const float distal_sun = smoothstep01(0.55f, 1.0f, u) * 0.82f;
  const float uv_exposure_u = mid_sun + distal_sun;
  const float uv_len_scale = 0.18f + 0.82f * std::pow(hair_len, 0.85f);
  const float uv_strand_boost = 0.88f + 0.12f * std::max(0.0f, strand_tone);
  const float uv_bleach = clamp01(uv_exposure_u * uv_len_scale * uv_strand_boost);
  out.uv_bleach_01 = uv_bleach;

  // Apply multi-tonal clump + per-strand pigment modulation, root richness, and distal UV photodegradation
  const float mel_jitter_amp = 0.16f + 0.12f * (1.0f - base_eum);
  const float combined_tone = 0.60f * strand_tone + 0.40f * clump_warm;
  const float eum_toned = clamp01(
      base_eum * (1.0f - mel_jitter_amp * combined_tone) -
      (0.042f * strand_tone + 0.024f * clump_warm) * (1.0f - 0.62f * base_eum));
  const float pheo_toned = clamp01(
      base_pheo * (1.0f + 0.24f * clump_warm + 0.15f * strand_tone) +
      0.038f * std::max(0.0f, clump_warm) * (1.0f - 0.70f * base_eum));

  // Eumelanin photodegrades faster than pheomelanin under solar UV, retaining warm honey-ash pigment
  // on distal blonde lengths instead of chalky-white over-bleaching under window backlight.
  const float eum_uv_loss = (0.31f - 0.11f * base_eum) * uv_bleach;
  const float eum_pig = clamp01((eum_toned + root_mel_add) * (1.0f - eum_uv_loss));
  const float pheo_pig = clamp01(pheo_toned * (1.0f - 0.09f * uv_bleach));
  out.eff_eumelanin = eum_pig * (1.0f - silver_01);
  out.eff_pheomelanin = pheo_pig * (1.0f - silver_01);

  // Compute linear RGB reflectance (either pure Beer-Lambert melanin or delta-preserving character override)
  const V3 pig_ref_base = eval_melanin_albedo_linear(base_eum, base_pheo);
  const V3 pig_ref_eff = eval_melanin_albedo_linear(eum_pig, pheo_pig);
  V3 pig_albedo = pig_ref_eff;
  const bool has_albedo_override = is_finite3(in.base_albedo) &&
                                   in.base_albedo.x >= 0.0f &&
                                   in.base_albedo.y >= 0.0f &&
                                   in.base_albedo.z >= 0.0f;
  if (has_albedo_override) {
    const V3 ov = clamp_v3(in.base_albedo, 0.012f, 0.92f);
    const V3 delta_mul{
        std::clamp(pig_ref_eff.x / std::max(0.010f, pig_ref_base.x), 0.55f, 1.85f),
        std::clamp(pig_ref_eff.y / std::max(0.008f, pig_ref_base.y), 0.55f, 1.85f),
        std::clamp(pig_ref_eff.z / std::max(0.006f, pig_ref_base.z), 0.55f, 1.85f),
    };
    pig_albedo = clamp_v3(ov * delta_mul, 0.010f, 0.92f);
  }

  // Pearlescent silver-white keratin with subtle cool steel-silver vs warm ivory strand variance
  const float silver_lum_jit = 1.0f + 0.075f * strand_tone + 0.045f * clump_warm;
  const V3 silver_albedo = clamp_v3(
      V3{0.76f + 0.030f * clump_warm,
         0.76f + 0.018f * clump_warm,
         0.78f - 0.025f * clump_warm} * silver_lum_jit,
      0.52f, 0.92f);

  out.albedo = clamp_v3(lerp3(pig_albedo, silver_albedo, silver_01) * out.root_depth_factor, 0.008f, 0.94f);

  // 5. Cuticle porosity, longitudinal/azimuthal roughness (beta_m, beta_n), tilt alpha & glint modulation
  const float age_porosity = 0.12f * smoothstep01(50.0f, 90.0f, age);
  const float porosity = clamp01(
      (0.10f * smoothstep01(0.20f, 0.85f, u) + 0.72f * smoothstep01(0.55f, 1.0f, u)) * uv_len_scale +
      age_porosity);
  out.porosity_01 = porosity;

  // Fresh root scales are slightly smoother; weathered distal tips become slightly rougher/more porous
  const float beta_m = std::clamp(
      base_r - 0.018f * root_prox + 0.075f * porosity + 0.022f * strand_rough_jit,
      0.14f, 0.52f);
  const float beta_n = std::clamp(
      beta_m * 1.12f + 0.045f * porosity + 0.055f * silver_01,
      0.18f, 0.62f);
  out.beta_m = beta_m;
  out.beta_n = beta_n;

  // Cuticle scale tilt strictly inside [-3.5..-2.5] deg (negative = tilted toward scalp root)
  const float alpha_deg = std::clamp(
      -2.75f - 0.42f * smoothstep01(0.10f, 0.85f, u) - 0.16f * porosity + 0.16f * strand_tilt_jit,
      -3.5f, -2.5f);
  out.cuticle_tilt_deg = alpha_deg;
  out.cuticle_tilt_rad = alpha_deg * (kPi / 180.0f);

  // Elliptical fiber twist azimuthal glint modulation along shaft length (separates sparkling R vs warm TRT)
  const float twist_freq = 10.0f + 8.0f * hash_to_u01(hash_u32(s_hash ^ 0x38d01377u));
  const float twist_phase = hash_to_u01(hash_u32(s_hash ^ 0xbe5466cfu)) * kTwoPi;
  out.azimuthal_glint_mod = 0.86f + 0.28f * (0.5f + 0.5f * std::cos(u * twist_freq + twist_phase)) *
                                        (1.0f - 0.35f * porosity);

  // Higher forward TT transmission along tapered, sun-weathered distal ends for natural backlit halos
  out.tt_transmission_boost = 1.0f + (0.28f * smoothstep01(0.52f, 1.0f, u) + 0.14f * porosity) *
                                         (0.45f + 0.55f * hair_len);

  // Beer-Lambert cortical absorption sigma_a and derived TT/TRT chromatic tints.
  // Maintain a warm honey-ash minimum optical chord on backlit TT transmission so sunlit
  // blonde ponytails glow warmly instead of blowing out to chalky white under window backlight.
  out.sigma_a = eval_sigma_a_from_albedo(out.albedo, beta_n);
  const float tt_chord = std::max(1.16f, 1.50f / out.tt_transmission_boost);
  const float tt_warm_b = 1.0f + 0.14f * (1.0f - silver_01) * (1.0f - smoothstep01(0.18f, 0.55f, base_eum));
  const float trt_chord = 2.45f;
  out.tt_tint = {
      std::exp(-out.sigma_a.x * tt_chord),
      std::exp(-out.sigma_a.y * tt_chord * (0.5f + 0.5f * tt_warm_b)),
      std::exp(-out.sigma_a.z * tt_chord * tt_warm_b),
  };
  out.trt_tint = {
      std::exp(-out.sigma_a.x * trt_chord),
      std::exp(-out.sigma_a.y * trt_chord),
      std::exp(-out.sigma_a.z * trt_chord),
  };

  // 6. Feathered micro-tip optical opacity tapering over final 5-8% of strand length
  const float feather_span = mix_f(0.055f, 0.080f, tip_span_u);
  out.tip_opacity = tip_opacity_factor(u, feather_span);

  return out;
}

/// Convenience positional overload matching longitudinal profile parameters directly.
[[nodiscard]] inline HairLongitudinalProfile eval_hair_longitudinal_profile(
    float u_along,
    uint32_t strand_hash,
    float base_eumelanin,
    float base_pheomelanin,
    float base_graying,
    float age_years,
    float hair_length_factor = 0.55f,
    float base_roughness = 0.26f) noexcept {
  HairLongitudinalInput in{};
  in.u_along = u_along;
  in.strand_hash = strand_hash;
  in.base_eumelanin = base_eumelanin;
  in.base_pheomelanin = base_pheomelanin;
  in.base_graying = base_graying;
  in.age_years = age_years;
  in.hair_length_factor = hair_length_factor;
  in.base_roughness = base_roughness;
  return eval_hair_longitudinal_profile(in);
}

/// Strictly energy-conserving Dual-Scattering / Multiple-Scattering lobe energy weights.
/// Guarantees w_r + w_tt + w_trt + w_ms <= 1.0 per RGB channel across all angles, hair colors,
/// tip translucencies, and canopy depths while preventing dark muddy interior shadows on dense
/// blonde, auburn, and silver hair.
[[nodiscard]] inline HairFullLengthMsWeights eval_hair_full_length_ms_weight(
    const HairLongitudinalProfile& prof,
    float cos_theta_d,
    float h_impact = 0.44f,
    float canopy_depth_01 = 0.5f,
    float ior = 1.55f) noexcept {
  using namespace hair_opt_detail;

  HairFullLengthMsWeights out{};
  const float cos_td = std::clamp(safe_f(cos_theta_d, 0.85f), 0.15f, 1.0f);
  const float sin_td = std::sqrt(std::max(0.0f, 1.0f - cos_td * cos_td));
  const float h = std::clamp(safe_f(h_impact, 0.44f), -0.99f, 0.99f);
  const float depth = clamp01(safe_f(canopy_depth_01, 0.5f));
  const float eta = std::clamp(safe_f(ior, 1.55f), 1.30f, 1.80f);
  const float tt_boost = std::clamp(safe_f(prof.tt_transmission_boost, 1.0f), 1.0f, 1.60f);

  // Exact Chiang (2016) dielectric cylinder Fresnel & Snell internal chord length
  const float cos_gi = std::sqrt(std::max(0.01f, 1.0f - h * h)) * cos_td;
  const float r0 = (eta - 1.0f) / (eta + 1.0f);
  const float f_ker = clamp01(schlick_fresnel(cos_gi, r0 * r0));
  const float eta_p = std::sqrt(std::max(1.01f, eta * eta - sin_td * sin_td)) / std::max(0.20f, cos_td);
  const float sin_gt = std::clamp(h / std::max(1.01f, eta_p), -0.98f, 0.98f);
  const float cos_gt = std::sqrt(std::max(0.01f, 1.0f - sin_gt * sin_gt));
  // Tapered distal tips shorten optical chord length -> physically higher TT without exceeding 1.0
  const float chord_l = std::clamp((2.0f * cos_gt) / std::max(0.32f, cos_td * tt_boost), 0.12f, 4.0f);

  const float t_tr = (1.0f - f_ker) * (1.0f - f_ker);
  const float alb_lum = clamp01(luminance3(clamp_v3(prof.albedo, 0.0f, 1.0f)));
  // Canopy depth redistributes single-scatter photons into Zinke dual-scattering inter-fiber bounce
  const float redist = depth * (0.16f + 0.28f * clamp01(alb_lum * 1.40f));

  const float sig[3] = {
      std::max(0.0f, safe_f(prof.sigma_a.x, 0.5f)),
      std::max(0.0f, safe_f(prof.sigma_a.y, 0.6f)),
      std::max(0.0f, safe_f(prof.sigma_a.z, 0.8f)),
  };

  float wr[3]{};
  float wtt[3]{};
  float wtrt[3]{};
  float wms[3]{};
  float wtot[3]{};

  for (int c = 0; c < 3; ++c) {
    const float tr = std::exp(-sig[c] * chord_l);  // Strictly in (0, 1]
    const float a_r = f_ker;
    const float a_tt = t_tr * tr;
    const float a_trt = t_tr * f_ker * tr * tr;
    const float a_res = (t_tr * f_ker * f_ker * tr * tr * tr) / std::max(1e-4f, 1.0f - f_ker * tr);

    // Exact analytic identity: a_r + a_tt + a_trt + a_res <= 1.0 for every f_ker in [0,1], tr in (0,1]
    const float single_alb = clamp01(a_r + a_tt + a_trt + a_res);
    // Zinke multi-bounce survival efficiency: luminous blonde/silver/auburn bounce warmly; black stays velvety
    const float bounce_eff = clamp01(single_alb / std::max(0.25f, 1.0f - 0.55f * single_alb * single_alb));
    const float r_redist = 0.12f * redist * a_r;
    const float tt_redist = redist * a_tt;
    const float trt_redist = 0.50f * redist * a_trt;

    wr[c] = a_r - r_redist;
    wtt[c] = a_tt - tt_redist;
    wtrt[c] = a_trt - trt_redist;
    wms[c] = a_res + (r_redist + tt_redist + trt_redist) * (0.35f + 0.65f * bounce_eff);

    // Defensive energy ceiling strictly <= 1.0 against any floating-point ULP drift
    const float sum_c = wr[c] + wtt[c] + wtrt[c] + wms[c];
    if (sum_c > 0.999f) {
      const float inv = 0.999f / sum_c;
      wr[c] *= inv;
      wtt[c] *= inv;
      wtrt[c] *= inv;
      wms[c] *= inv;
    }
    wtot[c] = wr[c] + wtt[c] + wtrt[c] + wms[c];
  }

  out.w_r = {wr[0], wr[1], wr[2]};
  out.w_tt = {wtt[0], wtt[1], wtt[2]};
  out.w_trt = {wtrt[0], wtrt[1], wtrt[2]};
  out.w_ms = {wms[0], wms[1], wms[2]};
  out.total = {wtot[0], wtot[1], wtot[2]};

  const float tot_lum = luminance3(out.total);
  out.ms_fraction = (tot_lum > 1e-6f) ? clamp01(luminance3(out.w_ms) / tot_lum) : 0.0f;
  return out;
}

/// Evaluates directional Marschner/Chiang R + TT + TRT + Dual-Scattering MS BSDF lobes
/// with cuticle-tilt separation (R at th_h = alpha vs TRT at th_h = -1.5*alpha), azimuthal
/// glint modulation, and soft root/tip optical conditioning.
[[nodiscard]] inline HairFullLengthBsdfEval eval_hair_full_length_bsdf(
    const HairLongitudinalProfile& prof,
    const V3& fiber_tangent,
    const V3& wo,
    const V3& wi,
    float h_impact = 0.44f,
    float canopy_depth_01 = 0.5f) noexcept {
  using namespace hair_opt_detail;

  HairFullLengthBsdfEval out{};
  const V3 t = norm3(is_finite3(fiber_tangent) ? fiber_tangent : V3{0.0f, 1.0f, 0.0f});
  const V3 v = norm3(is_finite3(wo) ? wo : V3{0.0f, 0.0f, 1.0f});
  const V3 l = norm3(is_finite3(wi) ? wi : V3{0.0f, 0.0f, 1.0f});

  const float sin_ti = std::clamp(dot3(l, t), -0.999f, 0.999f);
  const float sin_to = std::clamp(dot3(v, t), -0.999f, 0.999f);
  const float th_i = std::asin(sin_ti);
  const float th_o = std::asin(sin_to);
  const float th_h = 0.5f * (th_i + th_o);
  const float th_d = 0.5f * (th_i - th_o);
  const float cos_td = std::max(0.15f, std::cos(th_d));

  const V3 wi_p = l - t * sin_ti;
  const V3 wo_p = v - t * sin_to;
  const float li_p = len3(wi_p);
  const float lo_p = len3(wo_p);
  const float cos_phi = (li_p > 1e-4f && lo_p > 1e-4f)
                            ? std::clamp(dot3(wi_p, wo_p) / (li_p * lo_p), -1.0f, 1.0f)
                            : 0.0f;
  const float cos_half_phi = std::sqrt(std::max(0.0f, 0.5f * (1.0f + cos_phi)));
  const float d_tt = clamp01(0.5f * (1.0f - cos_phi));

  // Cuticle tilt alpha in [-3.5..-2.5] deg separates primary R peak from secondary TRT peak
  const float alpha = std::clamp(safe_f(prof.cuticle_tilt_rad, -0.05236f), -0.062f, -0.042f);
  const float beta_r = std::clamp(safe_f(prof.beta_m, 0.26f), 0.14f, 0.52f);
  const float beta_tt = std::clamp(beta_r * 1.08f, 0.16f, 0.56f);
  const float beta_trt = std::clamp(beta_r * 1.55f + 0.03f, 0.24f, 0.72f);
  const float beta_n = std::clamp(safe_f(prof.beta_n, 0.30f), 0.18f, 0.62f);

  // Longitudinal M lobes (Gaussian-normalized peaks)
  const float r_long = std::exp(-std::pow((th_h - alpha) / beta_r, 2.0f));
  const float tt_long = std::exp(-std::pow((th_h + 0.5f * alpha) / beta_tt, 2.0f));
  const float trt_long = std::exp(-std::pow((th_h + 1.5f * alpha) / beta_trt, 2.0f));
  const float ms_long = std::exp(-std::pow(th_h / (beta_r * 2.30f), 2.0f));
  out.r_long = r_long;
  out.tt_long = tt_long;
  out.trt_long = trt_long;

  // Azimuthal N lobes with elliptical cuticle glint modulation
  const float az_r_core = std::exp(-(1.0f - cos_half_phi) / std::max(0.05f, 0.80f * beta_n * beta_n));
  const float r_az = 0.70f * az_r_core + 0.30f * cos_half_phi * cos_half_phi;
  const float tt_az = 0.64f * std::pow(d_tt, 1.45f) + 0.36f * d_tt;
  const float trt_az = 0.28f + 0.72f * std::pow(cos_half_phi, 2.6f);
  const float ms_az = 0.45f + 0.35f * d_tt + 0.20f * cos_half_phi;

  const float glint = std::clamp(safe_f(prof.azimuthal_glint_mod, 1.0f), 0.80f, 1.20f);
  const HairFullLengthMsWeights mw = eval_hair_full_length_ms_weight(prof, cos_td, h_impact, canopy_depth_01);

  // Physically bounded lobe normalization (prevents fireflies at grazing angles)
  const float inv_cos_td = 1.0f / std::max(0.45f, cos_td);
  const float r_norm = std::min(1.65f, (0.55f / std::max(0.18f, beta_r)) * inv_cos_td);
  const float tt_norm = std::min(1.45f, (0.48f / std::max(0.20f, beta_tt)) * inv_cos_td);
  const float trt_norm = std::min(1.35f, (0.52f / std::max(0.24f, beta_trt)) * inv_cos_td);

  const float soft_ao = clamp01(safe_f(prof.scalp_soft_ao, 1.0f));
  const float tip_op = clamp01(safe_f(prof.tip_opacity, 1.0f));

  // Primary R is crisp dielectric-white; TT & TRT carry rich cortical Beer-Lambert warmth; MS lifts dense interiors
  out.r = clamp_v3(mw.w_r * (r_long * r_az * r_norm * glint * soft_ao * tip_op), 0.0f, 2.2f);
  out.tt = clamp_v3(mw.w_tt * (tt_long * tt_az * tt_norm * (0.85f + 0.15f * tip_op)), 0.0f, 2.2f);
  out.trt = clamp_v3(mw.w_trt * (trt_long * trt_az * trt_norm * (2.0f - glint) * soft_ao * tip_op), 0.0f, 2.2f);
  out.ms = clamp_v3(mw.w_ms * (kInvPi * (0.42f + 0.58f * ms_long) * ms_az * soft_ao * tip_op), 0.0f, 1.5f);
  out.total = clamp_v3(out.r + out.tt + out.trt + out.ms, 0.0f, 3.2f);
  return out;
}

/// Returns true when a HitInfo AO value lies in the scalp hair band (above eyelashes <= 0.178 & eyebrows <= 0.340).
[[nodiscard]] inline bool is_scalp_hair_ao(float ao) noexcept {
  return hair_opt_detail::safe_f(ao, 0.5f) >= 0.34f;
}

/// Maps a scalp HitInfo vertex/curve AO value cleanly into normalized root-to-tip arc length u_along in [0, 1].
[[nodiscard]] inline float derive_hair_u_along_from_hit(const HitInfo& hit) noexcept {
  const float ao = clamp01(hair_opt_detail::safe_f(hit.ao, 0.65f));
  return clamp01((ao - 0.36f) / 0.58f);
}

/// Derives spatially lock-coherent and fiber-coherent deterministic strand & clump hashes from HitInfo
/// by projecting hit position perpendicular to the fiber tangent (avoids longitudinal segment-joint stripes).
inline void derive_hair_hashes_from_hit(
    const HitInfo& hit,
    uint32_t& out_strand_hash,
    uint32_t& out_clump_hash) noexcept {
  using namespace hair_opt_detail;
  const V3 p = is_finite3(hit.pos) ? hit.pos : V3{0.0f, 0.0f, 0.0f};
  const V3 t = norm3(is_finite3(hit.fiber) ? hit.fiber : V3{0.0f, 1.0f, 0.0f});
  const V3 p_perp = p - t * dot3(p, t);
  // Clump hash (~9 mm transverse cell) + fine strand hash (~0.7 mm transverse cell)
  out_clump_hash = quantize_coord_hash(p_perp, 110.0f);
  out_strand_hash = quantize_coord_hash(p_perp, 1400.0f) ^ (out_clump_hash << 1u);
}

/// One-call convenience bridge evaluating `HairLongitudinalProfile` directly from CPU path tracer
/// `HitInfo` and `PtRenderOptions` (matching `opt.hair.hair_color` and `opt.hair.hair_params` exactly).
[[nodiscard]] inline HairLongitudinalProfile eval_hair_full_length_for_hit(
    const HitInfo& hit,
    const PtRenderOptions& opt,
    float hair_length_factor = 0.65f) noexcept {
  uint32_t s_hash = 0u;
  uint32_t c_hash = 0u;
  derive_hair_hashes_from_hit(hit, s_hash, c_hash);

  HairLongitudinalInput in{};
  in.u_along = derive_hair_u_along_from_hit(hit);
  in.strand_hash = s_hash;
  in.clump_hash = c_hash;
  in.base_eumelanin = opt.hair.hair_color[3];
  in.base_pheomelanin = opt.hair.hair_params[0];
  in.base_graying = opt.hair.hair_params[1];
  in.age_years = opt.age_years;
  in.hair_length_factor = hair_length_factor;
  in.base_roughness = opt.hair.hair_params[2];
  in.base_albedo = {opt.hair.hair_color[0], opt.hair.hair_color[1], opt.hair.hair_color[2]};
  in.scalp_ao = hit.ao;
  return eval_hair_longitudinal_profile(in);
}

/// Applies full-length longitudinal scalp shading cleanly onto `SurfaceProps` inside `pt_materials.cpp`.
/// Preserves eyelashes (`ao <= 0.178`), eyebrows (`ao <= 0.340`), and vellus peach-fuzz untouched.
inline void apply_hair_full_length_surface_props(
    const HitInfo& hit,
    const PtRenderOptions& opt,
    SurfaceProps& sp,
    float hair_length_factor = 0.65f) noexcept {
  if (sp.cls != BsdfClass::HairStrand) return;
  const float scalp_gate = smoothstep01(0.34f, 0.42f, hair_opt_detail::safe_f(hit.ao, 0.0f));
  if (scalp_gate <= 1e-3f) {
    sp.transmission = 1.0f;
    return;
  }

  const HairLongitudinalProfile prof = eval_hair_full_length_for_hit(hit, opt, hair_length_factor);
  sp.albedo = clamp_v3(lerp3(sp.albedo, prof.albedo, 0.55f * scalp_gate), 0.008f, 0.94f);
  sp.roughness = std::clamp(
      hair_opt_detail::mix_f(sp.roughness, prof.beta_m, 0.65f * scalp_gate),
      0.14f, 0.52f);
  // Carry full-length optical parameters on unused HairStrand SurfaceProps slots for eval_bsdf_direct
  sp.anisotropy = prof.cuticle_tilt_rad;
  sp.transmission = hair_opt_detail::mix_f(1.0f, prof.tip_opacity, scalp_gate);
  sp.sheen_weight = prof.porosity_01 * scalp_gate;
}

}  // namespace bs::render::pt
