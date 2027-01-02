// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Parametric Adult Pubic, Axillary, Regional Body, Eyebrow & Eyelash 3D Geometry Engine
 * (`bs_anatomy`, C++26, strictly adults 18-95y).
 *
 * Self-contained parametric data structures (`PubicHairGeometryParams`, `BodyHairGeometryParams`),
 * analytical mons-to-perineum SDF/density fields across all 9 clinical/grooming shape presets
 * (including a 16x16 bilinear interactive mouse-painted density mask), live skin-surface heightfield
 * non-penetration projection, 3D coiled elliptical terminal strand generator, and regional axillary,
 * torso, forearm, leg, eyebrow, eyelash, and body vellus controls.
 *
 * Edition compliance:
 *   - All pubic hair geometry helpers and emission paths are strictly guarded inside
 *     `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)` so `BS_EDITION_CENSORED`
 *     builds emit zero pubic hair vertices or curves with zero compiler warnings.
 *
 * Coordinator v258 hook:
 *   - `resolve_body_hair_params(genome, gt, gp)` is the single entry point queried by
 *     `hair_facial_and_body.cpp`. Map `genome.appearance` directly into it in v258, or use
 *     `ScopedBodyHairParamsOverride` in tools and unit tests.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/hair/hair_common.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

/// Canonical adult pubic hair shape, grooming, senescence, and custom mask presets.
enum class PubicHairShapePreset : uint8_t {
  NaturalTriangle = 0u,      // Classic anatomical inverted triangle on mons tapering onto outer labia majora
  FullNaturalExtended = 1u,  // Rich full natural triangle extending subtly up linea alba & into inguinal fold
  TrimmedNeat = 2u,          // Smaller neatly bounded triangle with soft-crisp perimeter & trimmed 6-14 mm length
  LandingStrip = 3u,         // Narrow central vertical strip (~18-24 mm wide) with clean lateral falloff
  InvertedTriangle = 4u,     // Compact sculpted petite inverted mons triangle, bare inferiorly
  BrazilianMinimal = 5u,     // Small petite central mons patch, completely bare on labia majora
  BareShaved = 6u,           // Zero terminal pubic strands (clean smooth skin)
  SparseSenescent = 7u,      // Clinical 78-95y hypotrichosis: sparse wispy 15-25% silver-white strands
  CustomPaintedMask = 8u,    // Driven by bilinear interpolation of the 16x16 interactive mouse-painted mask
};

/// Canonical anatomical regions for non-pubic adult body hair synthesis.
enum class BodyHairRegion : uint8_t {
  Axillary = 0u,
  ForearmsHands = 1u,
  LowerLegsThighs = 2u,
  ChestAbdomen = 3u,
  BackLumbar = 4u,
};

/// Full parametric specification for adult pubic hair 3D geometry (FULL edition ONLY).
/// Canonical 16x16 `custom_mask` orientation (row-major, 256 bytes, values 0..255):
///   - Row 0 = superior pubic border (hypogastrium), Row 15 = inferior outer labia majora / perineum
///   - Col 0 = anatomical Right (-X, viewer-left in front view), Col 15 = anatomical Left (+X, viewer-right)
struct PubicHairGeometryParams {
  PubicHairShapePreset shape = PubicHairShapePreset::NaturalTriangle;
  float density_01 = 0.72f;                  // [0..1] areal follicle density
  float abundance_01 = 0.68f;                // [0..1] volumetric loft & multi-hair follicular fullness
  float coarseness_um = 92.0f;               // [50..140] terminal elliptical shaft diameter (um)
  float curl_tightness_01 = 0.68f;           // [0..1] 0=gentle wave, 1=tight helical kink/coil
  float length_mm = 30.0f;                   // [0..75] stretched terminal strand length (mm); 0=bare
  float superior_extent_01 = 0.55f;          // [0..1] superior hairline elevation toward hypogastrium/linea alba
  float lateral_width_01 = 0.55f;            // [0..1] horizontal span across mons toward inguinal creases
  float labial_inferior_extent_01 = 0.62f;   // [0..1] inferior tapering extent onto outer labia majora
  float center_offset_x_mm = 0.0f;           // [-30..+30] lateral placement shift (mm)
  float vertical_offset_mm = 0.0f;           // [-30..+30] superior-inferior placement shift (mm)
  float graying_01 = 0.0f;                   // [0..1] fraction of silver-white HairStrandGray strands
  float melanin_shift = 0.16f;               // [-1..+1] pigment shift (+ darker than scalp, - lighter)
  std::array<uint8_t, 256u> custom_mask{};   // 16x16 interactive mouse-painted density mask [0..255]
  bool custom_mask_active = false;           // Enables 16x16 custom mask modulation (or CustomPaintedMask)
  bool auto_age_senescence = true;           // Couples 60..90y hypotrichosis & silvering unless already resolved
  bool graying_override = false;             // True when caller explicitly pins graying_01 against age drift
  float curl_radius_mm = 0.0f;               // 0=auto from curl_tightness_01 & length; >0=explicit coil radius [1..8.5 mm]
  float boundary_feather_01 = 0.62f;         // [0.15..1.0] soft organic feathered perimeter width (zero blocky edge)
};

/// Parametric specification for axillary and regional torso/limb body hair zones.
struct RegionalHairZoneParams {
  float density_01 = 0.0f;        // [0..1] 0=bare/shaved, 1=full adult terminal coverage
  float length_mm = 14.0f;        // [0..55] stretched strand length (mm)
  float coarseness_um = 68.0f;    // [32..125] shaft diameter (um)
  float curl_01 = 0.38f;          // [0..1] wave-to-coil curvature
  float graying_01 = 0.0f;        // [0..1] silver-white strand fraction
  float melanin_shift = 0.05f;    // [-1..+1] pigment shift relative to scalp
};

/// Parametric hooks for superciliary eyebrows (identity defaults preserve calibrated hero arches 100%).
struct EyebrowGeometryParams {
  float density_scale = 1.0f;         // [0..2] 0=bare/alopecia, 1=character default
  float thickness_scale = 1.0f;       // [0.35..2.0] vertical brow band width & shaft fullness
  float arch_height_bias = 0.0f;      // [-1..+1] -1=flatter/lower arch, 0=default, +1=higher arch
  float length_scale = 1.0f;          // [0.4..1.8] individual brow hair length multiplier
  float tail_extent_01 = 0.50f;       // [0..1] lateral supraorbital tail fullness (0.5=default)
  float graying_override_01 = -1.0f;  // <0=auto age/IRF4; [0..1]=explicit graying fraction
};

/// Parametric hooks for upper & lower palpebral eyelashes (identity defaults preserve calibrated lashes 100%).
struct EyelashGeometryParams {
  float density_scale = 1.0f;         // [0..2] 0=bare, 1=character default
  float length_scale = 1.0f;          // [0.35..2.0] upper & lower lash length multiplier
  float curl_scale = 1.0f;            // [0.25..2.0] upward/downward J/C/D curl curvature multiplier
  float thickness_scale = 1.0f;       // [0.4..2.0] individual lash shaft thickness multiplier
  float lower_lash_scale = 1.0f;      // [0..1.8] lower palpebral row density multiplier
  float graying_override_01 = -1.0f;  // <0=auto age; [0..1]=explicit graying fraction
};

/// Parametric hooks for facial peach-fuzz vellus and fine sunlit body vellus sheen.
struct BodyVellusGeometryParams {
  float facial_density_scale = 1.0f;    // [0..2] facial peach-fuzz density multiplier
  float facial_length_scale = 1.0f;     // [0.3..2.0] facial peach-fuzz length multiplier
  float body_vellus_density_01 = 0.0f;  // [0..1] fine translucent body vellus sheen on torso & limbs
  float forearm_vellus_scale = 1.0f;    // [0..2] extensor forearm & wrist sunlit rim fuzz multiplier
  float lower_back_vellus_scale = 1.0f; // [0..2] lumbar hollow & lower back fine down multiplier
  float abdomen_vellus_scale = 1.0f;    // [0..2] periumbilical & lower abdominal fine down multiplier
  float piloerection_01 = 0.0f;         // [0..1] cutis anserina (goosebumps) body hair & vellus lift
};

/// Complete self-contained parametric body, pubic, axillary & facial-appendage hair parameter bundle.
struct BodyHairGeometryParams {
  PubicHairGeometryParams pubic{};
  RegionalHairZoneParams axillary{};
  RegionalHairZoneParams forearms_hands{};
  RegionalHairZoneParams lower_legs_thighs{};
  RegionalHairZoneParams chest_abdomen{};
  RegionalHairZoneParams back_lumbar{};
  EyebrowGeometryParams eyebrows{};
  EyelashGeometryParams eyelashes{};
  BodyVellusGeometryParams vellus{};
  bool enabled = true;
};

/// Returns canonical lowercase slug for a `PubicHairShapePreset`.
[[nodiscard]] inline std::string_view pubic_hair_shape_slug(PubicHairShapePreset preset) noexcept {
  switch (preset) {
    case PubicHairShapePreset::NaturalTriangle:     return "natural_triangle";
    case PubicHairShapePreset::FullNaturalExtended: return "full_natural_extended";
    case PubicHairShapePreset::TrimmedNeat:         return "trimmed_neat";
    case PubicHairShapePreset::LandingStrip:        return "landing_strip";
    case PubicHairShapePreset::InvertedTriangle:    return "inverted_triangle";
    case PubicHairShapePreset::BrazilianMinimal:    return "brazilian_minimal";
    case PubicHairShapePreset::BareShaved:          return "bare_shaved";
    case PubicHairShapePreset::SparseSenescent:     return "sparse_senescent";
    case PubicHairShapePreset::CustomPaintedMask:   return "custom_painted_mask";
  }
  return "natural_triangle";
}

/// Parses a CLI/UI/JSON slug into a `PubicHairShapePreset`.
[[nodiscard]] inline bool parse_pubic_hair_shape_preset(
    std::string_view slug,
    PubicHairShapePreset& out_preset) noexcept {
  const std::string s = hair_detail::to_lower_slug(slug);
  if (s == "natural" || s == "natural_triangle" || s == "triangle") {
    out_preset = PubicHairShapePreset::NaturalTriangle;
    return true;
  }
  if (s == "full" || s == "full_natural" || s == "full_natural_extended" || s == "extended") {
    out_preset = PubicHairShapePreset::FullNaturalExtended;
    return true;
  }
  if (s == "trimmed" || s == "trimmed_neat" || s == "neat") {
    out_preset = PubicHairShapePreset::TrimmedNeat;
    return true;
  }
  if (s == "landing_strip" || s == "strip") {
    out_preset = PubicHairShapePreset::LandingStrip;
    return true;
  }
  if (s == "inverted_triangle" || s == "petite_triangle") {
    out_preset = PubicHairShapePreset::InvertedTriangle;
    return true;
  }
  if (s == "brazilian" || s == "brazilian_minimal" || s == "minimal") {
    out_preset = PubicHairShapePreset::BrazilianMinimal;
    return true;
  }
  if (s == "bare" || s == "shaved" || s == "bare_shaved" || s == "none") {
    out_preset = PubicHairShapePreset::BareShaved;
    return true;
  }
  if (s == "sparse" || s == "senescent" || s == "sparse_senescent" || s == "geriatric") {
    out_preset = PubicHairShapePreset::SparseSenescent;
    return true;
  }
  if (s == "custom" || s == "custom_mask" || s == "custom_painted_mask" || s == "painted") {
    out_preset = PubicHairShapePreset::CustomPaintedMask;
    return true;
  }
  return false;
}

/// Applies curated default geometry parameters for a chosen `PubicHairShapePreset`.
inline void apply_pubic_preset_defaults(
    PubicHairGeometryParams& p,
    PubicHairShapePreset preset) noexcept {
  p.shape = preset;
  p.custom_mask_active = (preset == PubicHairShapePreset::CustomPaintedMask);
  p.curl_radius_mm = 0.0f;
  switch (preset) {
    case PubicHairShapePreset::NaturalTriangle:
      p.density_01 = 0.72f; p.abundance_01 = 0.68f; p.length_mm = 30.0f;
      p.superior_extent_01 = 0.55f; p.lateral_width_01 = 0.55f; p.labial_inferior_extent_01 = 0.62f;
      p.boundary_feather_01 = 0.68f;
      break;
    case PubicHairShapePreset::FullNaturalExtended:
      p.density_01 = 0.86f; p.abundance_01 = 0.84f; p.length_mm = 42.0f;
      p.superior_extent_01 = 0.82f; p.lateral_width_01 = 0.78f; p.labial_inferior_extent_01 = 0.88f;
      p.boundary_feather_01 = 0.78f;
      break;
    case PubicHairShapePreset::TrimmedNeat:
      p.density_01 = 0.66f; p.abundance_01 = 0.52f; p.length_mm = 10.0f;
      p.superior_extent_01 = 0.45f; p.lateral_width_01 = 0.44f; p.labial_inferior_extent_01 = 0.28f;
      p.boundary_feather_01 = 0.44f;
      break;
    case PubicHairShapePreset::LandingStrip:
      p.density_01 = 0.74f; p.abundance_01 = 0.58f; p.length_mm = 14.0f;
      p.superior_extent_01 = 0.52f; p.lateral_width_01 = 0.50f; p.labial_inferior_extent_01 = 0.12f;
      p.boundary_feather_01 = 0.38f;
      break;
    case PubicHairShapePreset::InvertedTriangle:
      p.density_01 = 0.68f; p.abundance_01 = 0.56f; p.length_mm = 16.0f;
      p.superior_extent_01 = 0.44f; p.lateral_width_01 = 0.42f; p.labial_inferior_extent_01 = 0.14f;
      p.boundary_feather_01 = 0.46f;
      break;
    case PubicHairShapePreset::BrazilianMinimal:
      p.density_01 = 0.62f; p.abundance_01 = 0.48f; p.length_mm = 12.0f;
      p.superior_extent_01 = 0.36f; p.lateral_width_01 = 0.32f; p.labial_inferior_extent_01 = 0.0f;
      p.boundary_feather_01 = 0.42f;
      break;
    case PubicHairShapePreset::BareShaved:
      p.density_01 = 0.0f; p.abundance_01 = 0.0f; p.length_mm = 0.0f;
      p.boundary_feather_01 = 0.0f;
      break;
    case PubicHairShapePreset::SparseSenescent:
      p.density_01 = 0.24f; p.abundance_01 = 0.26f; p.coarseness_um = 60.0f;
      p.curl_tightness_01 = 0.48f; p.length_mm = 19.0f;
      p.superior_extent_01 = 0.44f; p.lateral_width_01 = 0.46f; p.labial_inferior_extent_01 = 0.48f;
      p.graying_01 = 0.95f; p.boundary_feather_01 = 0.86f;
      break;
    case PubicHairShapePreset::CustomPaintedMask:
      p.density_01 = 0.78f; p.abundance_01 = 0.66f; p.length_mm = 24.0f;
      p.superior_extent_01 = 0.65f; p.lateral_width_01 = 0.65f; p.labial_inferior_extent_01 = 0.70f;
      p.boundary_feather_01 = 0.62f;
      break;
  }
}

/// Applies smooth clinical age 60->90y pubic hypotrichosis & silvering when `auto_age_senescence` is true.
inline void resolve_pubic_age_senescence(
    PubicHairGeometryParams& p,
    float age_years,
    float base_gray_frac,
    bool is_male) noexcept {
  if (!p.auto_age_senescence) return;
  const float age_f = hair_detail::clampf(age_years, 18.0f, 95.0f);
  const float ger_pub = hair_detail::smoothstep01(60.0f, 90.0f, age_f);
  const float ger_sil = (age_f >= 65.0f) ? hair_detail::smoothstep01(65.0f, 88.0f, age_f) : 0.0f;
  if (ger_pub > 1e-4f) {
    if (!is_male && age_f >= 76.0f && p.shape == PubicHairShapePreset::NaturalTriangle) {
      p.shape = PubicHairShapePreset::SparseSenescent;
    }
    const float dens_keep = 1.0f - (is_male ? 0.46f : 0.68f) * ger_pub;
    const float abund_keep = 1.0f - (is_male ? 0.40f : 0.60f) * ger_pub;
    const float coarse_keep = 1.0f - (is_male ? 0.20f : 0.32f) * ger_pub;
    const float len_keep = 1.0f - (is_male ? 0.20f : 0.34f) * ger_pub;
    p.density_01 = hair_detail::clamp01(p.density_01 * dens_keep);
    p.abundance_01 = hair_detail::clamp01(p.abundance_01 * abund_keep);
    p.coarseness_um = hair_detail::clampf(p.coarseness_um * coarse_keep, 50.0f, 140.0f);
    p.length_mm = hair_detail::clampf(p.length_mm * len_keep, 0.0f, 75.0f);
    p.curl_tightness_01 = hair_detail::clamp01(p.curl_tightness_01 * (1.0f - 0.24f * ger_pub));
    p.boundary_feather_01 = hair_detail::clampf(p.boundary_feather_01 + 0.22f * ger_pub, 0.15f, 1.0f);
  }
  if (!p.graying_override) {
    const float age_gray = hair_detail::clamp01(std::max(base_gray_frac * 0.85f, std::max(0.94f * ger_pub, 0.96f * ger_sil)));
    p.graying_01 = hair_detail::clamp01(std::max(p.graying_01, age_gray));
  }
  p.auto_age_senescence = false;
}

/// Applies smooth clinical age 65->90y geriatric axillary thinning & silver-white graying.
inline void resolve_axillary_age_senescence(
    RegionalHairZoneParams& ax,
    float age_years,
    float base_gray_frac,
    bool is_male) noexcept {
  const float age_f = hair_detail::clampf(age_years, 18.0f, 95.0f);
  const float ger = hair_detail::smoothstep01(60.0f, 90.0f, age_f);
  const float ger_sil = (age_f >= 65.0f) ? hair_detail::smoothstep01(65.0f, 88.0f, age_f) : 0.0f;
  if (ger > 1e-4f) {
    ax.density_01 = hair_detail::clamp01(ax.density_01 * (1.0f - (is_male ? 0.58f : 0.86f) * ger));
    ax.length_mm = hair_detail::clampf(ax.length_mm * (1.0f - 0.28f * ger), 0.0f, 55.0f);
    ax.coarseness_um = hair_detail::clampf(ax.coarseness_um * (1.0f - 0.24f * ger), 44.0f, 118.0f);
  }
  const float ax_gray = hair_detail::clamp01(std::max(base_gray_frac * 0.82f, std::max(0.92f * ger, 0.95f * ger_sil)));
  ax.graying_01 = hair_detail::clamp01(std::max(ax.graying_01, ax_gray));
}

/// Default factory synthesizing biologically accurate adult body/pubic/axillary hair parameters
/// directly from `BodyGenome`, `HumanGenotype`, and `GenotypePhenotype` (ages 18-95y).
[[nodiscard]] inline BodyHairGeometryParams make_default_body_hair_params(
    const BodyGenome& genome,
    const HumanGenotype& gt,
    const GenotypePhenotype& gp) noexcept {
  (void)gt;
  BodyHairGeometryParams out{};
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age_f = hair_detail::clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float ger_pub = hair_detail::smoothstep01(60.0f, 90.0f, age_f);
  const float age_gray_f = (age_f >= 55.0f) ? (0.985f * hair_detail::smoothstep01(55.0f, 84.0f, age_f)) : 0.0f;
  const float base_gray = hair_detail::clamp01(std::max(gp.hair_graying_fraction_01, age_gray_f));
  const float foll_sc = hair_detail::clampf(static_cast<float>(genome.hair_follicle_density_cm2) / 82.0f, 0.78f, 1.24f);

  // Terminal pubic hair is physiologically curlier and coarser than scalp hair across all ancestries.
  float pubic_curl = 0.66f;
  switch (gp.hair_curl) {
    case HairCurlClass::Type1A: pubic_curl = 0.56f; break;
    case HairCurlClass::Type1B: pubic_curl = 0.64f; break;
    case HairCurlClass::Type1C: pubic_curl = 0.68f; break;
    case HairCurlClass::Type2A: pubic_curl = 0.72f; break;
    case HairCurlClass::Type2B: pubic_curl = 0.76f; break;
    case HairCurlClass::Type2C: pubic_curl = 0.80f; break;
    case HairCurlClass::Type3A: pubic_curl = 0.84f; break;
    case HairCurlClass::Type3B: pubic_curl = 0.88f; break;
    case HairCurlClass::Type3C: pubic_curl = 0.91f; break;
    case HairCurlClass::Type4A:
    case HairCurlClass::Type4B:
    case HairCurlClass::Type4C: pubic_curl = 0.95f; break;
  }

  // Pubic parameters (FULL edition ONLY; structurally locked to BareShaved in CENSORED builds).
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  out.pubic.shape = is_male ? PubicHairShapePreset::FullNaturalExtended
                            : PubicHairShapePreset::NaturalTriangle;
  out.pubic.density_01 = hair_detail::clamp01((is_male ? 0.82f : 0.72f) * foll_sc);
  out.pubic.abundance_01 = is_male ? 0.78f : 0.68f;
  out.pubic.coarseness_um = hair_detail::clampf(gp.hair_shaft_diameter_um * (is_male ? 1.36f : 1.28f), 64.0f, 134.0f);
  out.pubic.curl_tightness_01 = pubic_curl;
  out.pubic.length_mm = is_male ? 36.0f : 30.0f;
  out.pubic.superior_extent_01 = is_male ? 0.74f : 0.55f;
  out.pubic.lateral_width_01 = is_male ? 0.66f : 0.55f;
  out.pubic.labial_inferior_extent_01 = is_male ? 0.48f : 0.62f;
  out.pubic.center_offset_x_mm = 0.0f;
  out.pubic.vertical_offset_mm = 0.0f;
  out.pubic.graying_01 = hair_detail::clamp01(base_gray * 0.85f);
  // Fair/blonde adults physiologically exhibit 1-2 shades darker terminal pubic pigment.
  out.pubic.melanin_shift = (gp.hair_eumelanin_01 < 0.35f) ? 0.24f : 0.12f;
  out.pubic.custom_mask.fill(0u);
  out.pubic.custom_mask_active = false;
  out.pubic.auto_age_senescence = true;
  out.pubic.graying_override = false;
  resolve_pubic_age_senescence(out.pubic, age_f, base_gray, is_male);
#else
  apply_pubic_preset_defaults(out.pubic, PubicHairShapePreset::BareShaved);
  out.pubic.custom_mask.fill(0u);
  out.pubic.auto_age_senescence = false;
  out.pubic.graying_override = false;
#endif

  // Axillary parameters (undergo postmenopausal / geriatric involution smoothly across 60..90y)
  out.axillary.density_01 = hair_detail::clamp01((is_male ? 0.66f : 0.34f) * foll_sc);
  out.axillary.length_mm = is_male ? 22.0f : 15.0f;
  out.axillary.coarseness_um = hair_detail::clampf(gp.hair_shaft_diameter_um * 1.12f, 48.0f, 118.0f);
  out.axillary.curl_01 = hair_detail::clamp01(pubic_curl * 0.78f);
  out.axillary.graying_01 = 0.0f;
  out.axillary.melanin_shift = 0.14f;
  resolve_axillary_age_senescence(out.axillary, age_f, base_gray, is_male);

  // Regional limb & torso hair: neutral bare default on adult females (responsive to sliders),
  // subtle androgen-coupled baseline on adult males modulated by EDAR/beard density & age.
  const float andro = is_male
                          ? (hair_detail::clampf(0.32f + 0.68f * gp.beard_density_01, 0.18f, 1.0f) * (1.0f - 0.38f * ger_pub))
                          : 0.0f;
  const float reg_gray = hair_detail::clamp01(std::max(base_gray * 0.78f, 0.88f * ger_pub));

  out.forearms_hands.density_01 = 0.24f * andro;
  out.forearms_hands.length_mm = 11.0f;
  out.forearms_hands.coarseness_um = 56.0f;
  out.forearms_hands.curl_01 = 0.24f;
  out.forearms_hands.graying_01 = reg_gray;
  out.forearms_hands.melanin_shift = 0.02f;

  out.lower_legs_thighs.density_01 = 0.30f * andro;
  out.lower_legs_thighs.length_mm = 13.5f;
  out.lower_legs_thighs.coarseness_um = 62.0f;
  out.lower_legs_thighs.curl_01 = 0.30f;
  out.lower_legs_thighs.graying_01 = reg_gray;
  out.lower_legs_thighs.melanin_shift = 0.06f;

  out.chest_abdomen.density_01 = 0.22f * andro;
  out.chest_abdomen.length_mm = 16.0f;
  out.chest_abdomen.coarseness_um = 70.0f;
  out.chest_abdomen.curl_01 = 0.44f;
  out.chest_abdomen.graying_01 = reg_gray;
  out.chest_abdomen.melanin_shift = 0.10f;

  out.back_lumbar.density_01 = 0.04f * andro;
  out.back_lumbar.length_mm = 12.0f;
  out.back_lumbar.coarseness_um = 58.0f;
  out.back_lumbar.curl_01 = 0.32f;
  out.back_lumbar.graying_01 = reg_gray;
  out.back_lumbar.melanin_shift = 0.04f;

  // Eyebrows & eyelashes default to exact identity multipliers; adult body vellus enables
  // subtle ultra-fine translucent sunlit rim peach-fuzz on forearms, lower back & abdomen!
  out.eyebrows = EyebrowGeometryParams{};
  out.eyelashes = EyelashGeometryParams{};
  out.vellus = BodyVellusGeometryParams{};
  out.vellus.body_vellus_density_01 = hair_detail::clamp01(0.46f * (1.0f - 0.34f * ger_pub));
  out.enabled = true;
  return out;
}

namespace hair_detail {
inline thread_local const BodyHairGeometryParams* g_active_body_hair_override = nullptr;
}  // namespace hair_detail

/// RAII thread-local parameter override for tools, tests, and Coordinator `genome.appearance` binding.
class ScopedBodyHairParamsOverride {
 public:
  explicit ScopedBodyHairParamsOverride(const BodyHairGeometryParams* params) noexcept
      : prev_(hair_detail::g_active_body_hair_override) {
    hair_detail::g_active_body_hair_override = params;
  }
  ~ScopedBodyHairParamsOverride() noexcept {
    hair_detail::g_active_body_hair_override = prev_;
  }
  ScopedBodyHairParamsOverride(const ScopedBodyHairParamsOverride&) = delete;
  ScopedBodyHairParamsOverride& operator=(const ScopedBodyHairParamsOverride&) = delete;

 private:
  const BodyHairGeometryParams* prev_ = nullptr;
};

/// Resolves active `BodyHairGeometryParams` (honors scoped override if active, else adult biological default).
/// In v258, Coordinator can map `genome.appearance` right here with zero downstream edits.
[[nodiscard]] inline BodyHairGeometryParams resolve_body_hair_params(
    const BodyGenome& genome,
    const HumanGenotype& gt,
    const GenotypePhenotype& gp) noexcept {
  if (hair_detail::g_active_body_hair_override != nullptr) {
    BodyHairGeometryParams p = *hair_detail::g_active_body_hair_override;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    const bool is_male = (genome.sex == BiologicalSex::Male);
    const float age_f = hair_detail::clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
    const float age_gray_f = (age_f >= 55.0f) ? (0.985f * hair_detail::smoothstep01(55.0f, 84.0f, age_f)) : 0.0f;
    const float base_gray = hair_detail::clamp01(std::max(gp.hair_graying_fraction_01, age_gray_f));
    resolve_pubic_age_senescence(p.pubic, age_f, base_gray, is_male);
#else
    apply_pubic_preset_defaults(p.pubic, PubicHairShapePreset::BareShaved);
    p.pubic.custom_mask.fill(0u);
    p.pubic.auto_age_senescence = false;
#endif
    return p;
  }
  return make_default_body_hair_params(genome, gt, gp);
}

namespace hair_detail {

// Hard native curve segment budgets (keeps BVH build and memory lean even at 1.0/1.0 sliders).
inline constexpr size_t kMaxPubicCurveSegments = 6400u;
inline constexpr size_t kMaxAxillaryCurveSegments = 1600u;
inline constexpr size_t kMaxRegionalCurveSegments = 4800u;
inline constexpr size_t kMaxBodyVellusCurveSegments = 2400u;

/// Maps `melanin_shift` [-1..+1] onto Chiang/Marschner AO bands while strictly avoiding the eyelash band (ao <= 0.175).
inline void eval_melanin_shifted_ao(
    float base_root_ao,
    float base_tip_ao,
    float melanin_shift,
    float& out_root_ao,
    float& out_tip_ao) noexcept {
  const float ms = clampf(melanin_shift, -1.0f, 1.0f);
  const float shift = (ms >= 0.0f) ? (-0.13f * ms) : (-0.22f * ms);
  out_root_ao = clampf(base_root_ao + shift, 0.182f, 0.68f);
  out_tip_ao = clampf(base_tip_ao + shift * 1.15f, out_root_ao + 0.08f, 0.86f);
}

/// Interpolated barycentric sample on any live `ProceduralBoneMesh` skin layer (`Skin_IntegumentTorso/Limbs/Hands`).
struct BodyTriSample {
  V3 pos{};
  V3 nrm{0.0f, 1.0f, 0.0f};
  uint8_t joint_a = 0u;
  uint8_t joint_b = 0u;
  float joint_wa = 1.0f;
  float tri_weight = 1.0f;
};

/// Area- and density-weighted continuous barycentric triangle sampler for torso & limb skin meshes.
struct BodyTriSampler {
  struct Entry {
    uint32_t a = 0u;
    uint32_t b = 0u;
    uint32_t c = 0u;
    float weight = 1.0f;
    float cdf = 0.0f;
  };
  std::vector<Entry> tris;
  float total_area = 0.0f;

  void add_tri(
      uint32_t a,
      uint32_t b,
      uint32_t c,
      const ProceduralBoneMesh& mesh,
      float density_weight) {
    const size_t nv = mesh.positions.size() / 3u;
    if (density_weight <= 1e-4f || a >= nv || b >= nv || c >= nv) return;
    const V3 pa{mesh.positions[a * 3u], mesh.positions[a * 3u + 1u], mesh.positions[a * 3u + 2u]};
    const V3 pb{mesh.positions[b * 3u], mesh.positions[b * 3u + 1u], mesh.positions[b * 3u + 2u]};
    const V3 pc{mesh.positions[c * 3u], mesh.positions[c * 3u + 1u], mesh.positions[c * 3u + 2u]};
    const float raw_area = 0.5f * len3(cross3(pb - pa, pc - pa));
    if (!std::isfinite(raw_area) || raw_area < 1e-10f) return;
    const float w_area = raw_area * density_weight;
    total_area += w_area;
    tris.push_back({a, b, c, density_weight, total_area});
  }

  [[nodiscard]] bool empty() const noexcept { return tris.empty() || total_area <= 0.0f; }

  [[nodiscard]] BodyTriSample sample(
      uint32_t seed,
      const ProceduralBoneMesh& mesh,
      uint8_t fallback_joint) const noexcept {
    BodyTriSample out{};
    out.joint_a = fallback_joint;
    out.joint_b = fallback_joint;
    if (tris.empty()) return out;

    const float target = rand01(seed + 11u) * total_area;
    size_t lo = 0u;
    size_t hi = tris.size() - 1u;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2u;
      if (tris[mid].cdf < target) lo = mid + 1u;
      else hi = mid;
    }
    const auto& e = tris[lo];
    const float u1 = std::sqrt(rand01(seed + 17u));
    const float r2 = rand01(seed + 23u);
    const float b0 = 1.0f - u1;
    const float b1 = u1 * (1.0f - r2);
    const float b2 = u1 * r2;

    const V3 pa{mesh.positions[e.a * 3u], mesh.positions[e.a * 3u + 1u], mesh.positions[e.a * 3u + 2u]};
    const V3 pb{mesh.positions[e.b * 3u], mesh.positions[e.b * 3u + 1u], mesh.positions[e.b * 3u + 2u]};
    const V3 pc{mesh.positions[e.c * 3u], mesh.positions[e.c * 3u + 1u], mesh.positions[e.c * 3u + 2u]};
    const V3 na{mesh.normals[e.a * 3u], mesh.normals[e.a * 3u + 1u], mesh.normals[e.a * 3u + 2u]};
    const V3 nb{mesh.normals[e.b * 3u], mesh.normals[e.b * 3u + 1u], mesh.normals[e.b * 3u + 2u]};
    const V3 nc{mesh.normals[e.c * 3u], mesh.normals[e.c * 3u + 1u], mesh.normals[e.c * 3u + 2u]};

    out.pos = pa * b0 + pb * b1 + pc * b2;
    out.nrm = norm3(na * b0 + nb * b1 + nc * b2);
    out.tri_weight = e.weight;

    const uint32_t ref_vi = (b0 >= b1 && b0 >= b2) ? e.a : ((b1 >= b2) ? e.b : e.c);
    if (ref_vi < mesh.vertex_joint_id.size()) {
      out.joint_a = mesh.vertex_joint_id[ref_vi];
      out.joint_b = (ref_vi < mesh.vertex_joint_id_b.size()) ? mesh.vertex_joint_id_b[ref_vi] : out.joint_a;
      out.joint_wa = (ref_vi < mesh.vertex_joint_w_a.size()) ? clamp01(mesh.vertex_joint_w_a[ref_vi]) : 1.0f;
    }
    return out;
  }
};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

/// Live pelvic-perineal anatomical reference frame measured directly from `Skin_IntegumentTorso`.
struct PubicFrame {
  float y_nadir = 0.785f;   // Perineal arch nadir (m)
  float y_comm = 0.823f;    // Anterior labial commissure / male penile root level (m)
  float z_mons = 0.085f;    // Anterior mons pubis crest Z (m)
  float x_mid = 0.0f;       // Sagittal midline X (m)
  float h_scale = 1.0f;
  bool is_male = false;
};

/// Measures live perineal nadir and mons pubis crest directly on `Skin_IntegumentTorso` so pubic hair
/// stays locked across stature, BMI, somatotype, aging ptosis, and `clean_slate_body_frame`.
[[nodiscard]] inline PubicFrame extract_pubic_frame(
    const ProceduralBoneMesh& torso_skin,
    float h_scale,
    bool is_male) noexcept {
  PubicFrame f{};
  const float hs = std::max(0.5f, h_scale);
  f.h_scale = hs;
  f.is_male = is_male;
  f.y_nadir = 0.785f * hs;
  f.z_mons = 0.085f * hs;

  const size_t nv = torso_skin.positions.size() / 3u;
  float min_y = 1e9f;
  bool found_nadir = false;
  for (size_t i = 0u; i < nv; ++i) {
    const float px = torso_skin.positions[i * 3u];
    const float py = torso_skin.positions[i * 3u + 1u];
    const float pz = torso_skin.positions[i * 3u + 2u];
    const float yn = py / hs;
    const float axn = std::fabs(px) / hs;
    const float zn = pz / hs;
    if (axn < 0.026f && yn > 0.715f && yn < 0.855f && zn > -0.040f && zn < 0.055f) {
      if (py < min_y) {
        min_y = py;
        found_nadir = true;
      }
    }
  }
  if (found_nadir) {
    f.y_nadir = clampf(min_y, 0.720f * hs, 0.840f * hs);
  }
  f.y_comm = f.y_nadir + (is_male ? 0.044f : 0.038f) * hs;

  float max_z = -1e9f;
  bool found_mons = false;
  for (size_t i = 0u; i < nv; ++i) {
    const float px = torso_skin.positions[i * 3u];
    const float py = torso_skin.positions[i * 3u + 1u];
    const float pz = torso_skin.positions[i * 3u + 2u];
    const float axn = std::fabs(px) / hs;
    if (axn < 0.035f && py >= f.y_nadir + 0.050f * hs && py <= f.y_nadir + 0.135f * hs && pz > 0.015f * hs) {
      if (pz > max_z) {
        max_z = pz;
        found_mons = true;
      }
    }
  }
  if (found_mons) {
    f.z_mons = clampf(max_z, 0.040f * hs, 0.220f * hs);
  }
  return f;
}

/// Fast 32x32 live anterior-inferior pubic skin surface grid for O(1) strand non-penetration projection.
struct PubicSkinHeightField {
  static constexpr int kGrid = 32;
  float x_min = -0.10f;
  float x_max = 0.10f;
  float y_min = 0.76f;
  float y_max = 1.00f;
  std::array<V3, kGrid * kGrid> surf_pos{};
  std::array<V3, kGrid * kGrid> surf_nrm{};
  std::array<float, kGrid * kGrid> best_front{};
  std::array<uint8_t, kGrid * kGrid> valid{};

  void build(const ProceduralBoneMesh& torso_skin, const PubicFrame& frame) noexcept {
    const float hs = frame.h_scale;
    x_min = -0.135f * hs;
    x_max = 0.135f * hs;
    y_min = frame.y_nadir - 0.020f * hs;
    y_max = frame.y_nadir + 0.240f * hs;
    valid.fill(0u);
    best_front.fill(-1e9f);

    const size_t nv = torso_skin.positions.size() / 3u;
    const float inv_dx = static_cast<float>(kGrid - 1) / std::max(1e-4f, x_max - x_min);
    const float inv_dy = static_cast<float>(kGrid - 1) / std::max(1e-4f, y_max - y_min);

    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{torso_skin.positions[i * 3u], torso_skin.positions[i * 3u + 1u], torso_skin.positions[i * 3u + 2u]};
      if (p.x < x_min || p.x > x_max || p.y < y_min || p.y > y_max) continue;
      const V3 n = norm3({torso_skin.normals[i * 3u], torso_skin.normals[i * 3u + 1u], torso_skin.normals[i * 3u + 2u]});
      // Exclude posterior gluteal/sacral shell so front-back surfaces never mix.
      if (p.z < -0.032f * hs || n.z < -0.35f) continue;

      const int ix = std::clamp(static_cast<int>(std::lround((p.x - x_min) * inv_dx)), 0, kGrid - 1);
      const int iy = std::clamp(static_cast<int>(std::lround((p.y - y_min) * inv_dy)), 0, kGrid - 1);
      const size_t idx = static_cast<size_t>(iy * kGrid + ix);
      const float front_score = (p.y >= frame.y_comm) ? p.z : (p.z * 0.85f - (p.y - frame.y_nadir) * 0.45f);
      if (!valid[idx] || front_score > best_front[idx]) {
        best_front[idx] = front_score;
        surf_pos[idx] = p;
        surf_nrm[idx] = n;
        valid[idx] = 1u;
      }
    }

    // 2 light 3x3 dilation passes fill empty gaps between sparse skin vertices cleanly.
    for (int pass = 0; pass < 2; ++pass) {
      auto nxt_pos = surf_pos;
      auto nxt_nrm = surf_nrm;
      auto nxt_val = valid;
      for (int iy = 0; iy < kGrid; ++iy) {
        for (int ix = 0; ix < kGrid; ++ix) {
          const size_t idx = static_cast<size_t>(iy * kGrid + ix);
          if (valid[idx]) continue;
          V3 ps{};
          V3 ns{};
          float cnt = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            const int ny = iy + dy;
            if (ny < 0 || ny >= kGrid) continue;
            for (int dx = -1; dx <= 1; ++dx) {
              const int nx = ix + dx;
              if (nx < 0 || nx >= kGrid) continue;
              const size_t nidx = static_cast<size_t>(ny * kGrid + nx);
              if (!valid[nidx]) continue;
              ps = ps + surf_pos[nidx];
              ns = ns + surf_nrm[nidx];
              cnt += 1.0f;
            }
          }
          if (cnt > 0.5f) {
            nxt_pos[idx] = ps * (1.0f / cnt);
            nxt_nrm[idx] = norm3(ns);
            nxt_val[idx] = 1u;
          }
        }
      }
      surf_pos = nxt_pos;
      surf_nrm = nxt_nrm;
      valid = nxt_val;
    }
  }

  [[nodiscard]] V3 project_outside(
      const V3& q,
      const V3& fallback_pos,
      const V3& fallback_nrm,
      float min_clearance_m,
      float h_scale) const noexcept {
    const float inv_dx = static_cast<float>(kGrid - 1) / std::max(1e-4f, x_max - x_min);
    const float inv_dy = static_cast<float>(kGrid - 1) / std::max(1e-4f, y_max - y_min);
    const int ix = std::clamp(static_cast<int>(std::lround((q.x - x_min) * inv_dx)), 0, kGrid - 1);
    const int iy = std::clamp(static_cast<int>(std::lround((q.y - y_min) * inv_dy)), 0, kGrid - 1);
    const size_t idx = static_cast<size_t>(iy * kGrid + ix);

    V3 ps = fallback_pos;
    V3 ns = fallback_nrm;
    if (valid[idx] && len3(q - surf_pos[idx]) < 0.055f * h_scale) {
      ps = surf_pos[idx];
      ns = surf_nrm[idx];
    }
    const float d_out = dot3(q - ps, ns);
    if (d_out < min_clearance_m) {
      return q + ns * (min_clearance_m - d_out);
    }
    return q;
  }
};

/// Smooth deterministic multi-octave 2D organic hairline perturbation in [-1..+1].
[[nodiscard]] inline float pubic_organic_edge_noise(float u_lat, float v_vert) noexcept {
  const float n1 = std::sin(u_lat * 7.3f + v_vert * 5.1f + 0.65f) * std::cos(u_lat * 3.9f - v_vert * 6.4f);
  const float n2 = std::sin(u_lat * 14.7f - v_vert * 11.2f + 1.90f);
  const float n3 = std::cos(u_lat * 23.1f + v_vert * 18.5f - 0.80f);
  return clampf(0.55f * n1 + 0.30f * n2 + 0.15f * n3, -1.0f, 1.0f);
}

/// High-frequency follicular-unit perimeter scatter perturbation in [-1..+1] (zero stamped edge).
[[nodiscard]] inline float pubic_micro_follicle_noise(float u_lat, float v_vert) noexcept {
  const float m1 = std::sin(u_lat * 41.3f + v_vert * 37.9f + 1.15f);
  const float m2 = std::cos(u_lat * 59.7f - v_vert * 48.2f + 2.40f);
  return clampf(0.58f * m1 + 0.42f * m2, -1.0f, 1.0f);
}

/// C1 Hermite-filtered bilinear interpolation of the 16x16 interactive mouse-painted density mask.
/// Row 0 = superior (`v_01 = 0`), Row 15 = inferior (`v_01 = 1`); Col 0 = -X (`u_01 = 0`), Col 15 = +X (`u_01 = 1`).
[[nodiscard]] inline float sample_pubic_custom_mask_bilinear(
    const std::array<uint8_t, 256u>& mask,
    float u_01,
    float v_01) noexcept {
  const float fx = clamp01(u_01) * 15.0f;
  const float fy = clamp01(v_01) * 15.0f;
  const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, 15);
  const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, 15);
  const int x1 = std::min(15, x0 + 1);
  const int y1 = std::min(15, y0 + 1);
  const float tx_raw = fx - static_cast<float>(x0);
  const float ty_raw = fy - static_cast<float>(y0);
  // C1 Hermite smooth interpolation removes 16x16 grid staircasing along painted edges.
  const float tx = tx_raw * tx_raw * (3.0f - 2.0f * tx_raw);
  const float ty = ty_raw * ty_raw * (3.0f - 2.0f * ty_raw);

  const float m00 = static_cast<float>(mask[static_cast<size_t>(y0 * 16 + x0)]) / 255.0f;
  const float m10 = static_cast<float>(mask[static_cast<size_t>(y0 * 16 + x1)]) / 255.0f;
  const float m01 = static_cast<float>(mask[static_cast<size_t>(y1 * 16 + x0)]) / 255.0f;
  const float m11 = static_cast<float>(mask[static_cast<size_t>(y1 * 16 + x1)]) / 255.0f;
  const float r0 = m00 + (m10 - m00) * tx;
  const float r1 = m01 + (m11 - m01) * tx;
  return clamp01(r0 + (r1 - r0) * ty);
}

/// Maps a live 3D `Skin_IntegumentTorso` surface point to canonical mons-to-perineum UV `(u_lat, v_vert)`
/// plus smooth anatomical midline cleft exclusion `cleft_keep` (keeps female rima pudendi follicle-free!).
/// Returns false when the point lies outside the anterior/inferior pubic-inguinal envelope.
[[nodiscard]] inline bool compute_pubic_uv(
    const PubicFrame& frame,
    const PubicHairGeometryParams& p,
    const V3& pos,
    const V3& nrm,
    float& out_u_lat,
    float& out_v_vert,
    float& out_cleft_keep) noexcept {
  const float hs = frame.h_scale;
  const float dx_off = clampf(p.center_offset_x_mm, -30.0f, 30.0f) * 0.001f;
  const float dy_off = clampf(p.vertical_offset_mm, -30.0f, 30.0f) * 0.001f;
  const float y_rel_raw = (pos.y - frame.y_nadir) / hs;
  const float zn = pos.z / hs;

  // Reject posterior gluteal/sacral shell and distant thorax/thighs.
  if (y_rel_raw < -0.018f || y_rel_raw > 0.255f) return false;
  if (zn < -0.026f || nrm.z < -0.35f) return false;
  const bool valid_anterior = (nrm.z > 0.12f && zn > 0.008f);
  const bool valid_labial = (!frame.is_male && y_rel_raw < 0.056f && zn > -0.024f && nrm.y < 0.10f && nrm.z > -0.32f);
  if (!valid_anterior && !valid_labial) return false;

  const float x_sh = (pos.x - frame.x_mid) / hs - dx_off;
  const float y_sh = y_rel_raw - dy_off;
  const float z_comm = std::max(0.042f, frame.z_mons / hs - 0.016f);
  // Arc-length extension downward & posteriorly along the outer labia majora arch.
  const float s_inf = std::max(0.0f, z_comm - zn) * (1.0f - smoothstep01(0.016f, 0.054f, y_sh));
  const float s_vert = y_sh - 0.42f * s_inf;

  constexpr float kVBot = -0.030f;
  constexpr float kVTop = 0.130f;
  out_v_vert = (s_vert - kVBot) / (kVTop - kVBot);
  const float w_ref = frame.is_male ? 0.072f : 0.066f;
  out_u_lat = x_sh / w_ref;
  if (std::fabs(out_u_lat) > 1.75f || out_v_vert < -0.25f || out_v_vert > 1.75f) return false;

  // Anatomical mucosal / root exclusion along midline below the anterior labial commissure.
  if (!frame.is_male) {
    const float cleft_y = 1.0f - smoothstep01(0.032f, 0.054f, y_rel_raw);
    const float cleft_hw = 0.0085f + 0.0038f * smoothstep01(0.038f, 0.004f, y_rel_raw);
    const float ax_true = std::fabs(pos.x - frame.x_mid) / hs;
    const float keep = smoothstep01(cleft_hw * 0.65f, cleft_hw * 1.48f, ax_true);
    out_cleft_keep = 1.0f - cleft_y * (1.0f - keep);
  } else {
    // Keep adult male penile shaft root emergence cleanly cleared below suprapubic mons.
    const float root_y = 1.0f - smoothstep01(0.038f, 0.056f, y_rel_raw);
    const float ax_true = std::fabs(pos.x - frame.x_mid) / hs;
    const float keep = smoothstep01(0.016f, 0.028f, ax_true);
    out_cleft_keep = 1.0f - root_y * (1.0f - keep);
  }
  return true;
}

/// Detailed regional evaluation of the adult pubic density & feathered outer boundary field.
struct PubicZoneEvaluation {
  float density_01 = 0.0f;
  float edge_feather_01 = 0.0f;     // 0=feathered outer transition skirt, 1=full dense core
  float zone_linea_alba_01 = 0.0f;  // Superior hypogastric / linea alba transition weight
  float zone_inguinal_01 = 0.0f;    // Lateral inguinal crease transition weight
  float zone_labial_01 = 0.0f;      // Inferior outer labia majora weight
};

/// Multi-zone analytical Pubic Hair Shape SDF / Density Field in canonical mons-to-perineum UV.
/// Evaluates all 9 presets with smooth organic feathered perimeters (zero blocky/stamped edge!)
/// and C1 Hermite-filtered 16x16 custom mouse-painted mask modulation.
[[nodiscard]] inline PubicZoneEvaluation eval_pubic_zone_profile(
    const PubicHairGeometryParams& p,
    float u_lat,
    float v_vert,
    bool is_male) noexcept {
  PubicZoneEvaluation out{};
  if (p.shape == PubicHairShapePreset::BareShaved) return out;
  const float dens = clamp01(p.density_01);
  if (dens <= 0.005f || p.length_mm <= 0.35f) return out;

  const float abund = clamp01(p.abundance_01);
  const float feather = clampf(p.boundary_feather_01, 0.15f, 1.0f);
  const float lat_sc = 0.45f + 1.10f * clamp01(p.lateral_width_01);
  const float sup_top = 0.68f + 0.56f * clamp01(p.superior_extent_01);
  const float inf_bot = 0.46f - 0.48f * clamp01(p.labial_inferior_extent_01);
  const float au = std::fabs(u_lat);
  const float edge_n = pubic_organic_edge_noise(u_lat, v_vert);
  const float micro_n = pubic_micro_follicle_noise(u_lat, v_vert);
  const float edge_jit = 0.72f * edge_n + 0.28f * micro_n;

  auto eval_triangle = [&](float w_mul, float sup_mul, float bot_floor, float f_in, float f_out) noexcept -> float {
    const float fe_in = clampf(f_in - 0.12f * feather, 0.46f, 0.88f);
    const float fe_out = clampf(f_out + 0.14f * feather, 1.06f, 1.38f);
    const float v_hi = sup_top * sup_mul * (0.985f - 0.055f * au * au) + (0.028f + 0.018f * feather) * edge_jit;
    const float v_lo = std::min(v_hi - 0.16f, std::max(bot_floor, inf_bot)) + 0.024f * edge_jit;
    const float vt = clamp01((v_vert - v_lo) / std::max(0.16f, v_hi - v_lo));
    const float corner_round = 1.0f - 0.15f * smoothstep01(0.82f, 1.04f, vt);
    const float hw = (0.24f + 0.70f * std::pow(vt, 0.72f)) * lat_sc * w_mul * corner_round +
                     (0.032f + 0.020f * feather) * edge_jit;
    const float w_lat = 1.0f - smoothstep01(hw * fe_in, hw * fe_out, au);
    const float sup_band = 0.11f + 0.09f * feather;
    const float w_sup = 1.0f - smoothstep01(v_hi - sup_band, v_hi + 0.05f + 0.05f * feather, v_vert);
    const float w_inf = smoothstep01(v_lo - 0.05f - 0.04f * feather, v_lo + 0.15f, v_vert);
    const float core_fill = (0.78f + 0.22f * std::exp(-au * au * 1.9f)) *
                            (0.68f + 0.32f * smoothstep01(0.14f, 0.62f, v_vert));
    out.zone_inguinal_01 = smoothstep01(hw * 0.64f, hw * fe_out, au) * w_sup * w_inf;
    return clamp01(w_lat * w_sup * w_inf * core_fill);
  };

  float shape_w = 0.0f;
  switch (p.shape) {
    case PubicHairShapePreset::NaturalTriangle:
      shape_w = eval_triangle(1.00f, 1.00f, -0.02f, 0.74f, 1.18f);
      break;

    case PubicHairShapePreset::FullNaturalExtended: {
      const float base_tri = eval_triangle(1.18f, 1.06f, -0.05f, 0.70f, 1.24f);
      const float trail_top = sup_top * 1.06f + (is_male ? 0.42f : 0.26f);
      const float trail_t = clamp01((v_vert - sup_top * 0.80f) / std::max(0.12f, trail_top - sup_top * 0.80f));
      const float trail_hw = (0.28f * (1.0f - 0.68f * trail_t) + 0.05f) * lat_sc + 0.026f * edge_jit;
      const float trail_w = (1.0f - smoothstep01(trail_hw * 0.56f, trail_hw * 1.30f, au)) *
                            smoothstep01(sup_top * 0.70f, sup_top * 0.94f, v_vert) *
                            (1.0f - smoothstep01(trail_top - 0.18f, trail_top + 0.07f, v_vert)) *
                            (is_male ? 0.76f : 0.46f);
      out.zone_linea_alba_01 = trail_w;
      shape_w = std::max(base_tri, trail_w);
      break;
    }

    case PubicHairShapePreset::TrimmedNeat:
      shape_w = eval_triangle(0.76f, 0.88f, 0.28f, 0.80f, 1.10f);
      break;

    case PubicHairShapePreset::LandingStrip: {
      // Narrow vertical strip (~18-24 mm total width) with organic micro-feathered follicle edges.
      const float w_ref = is_male ? 0.072f : 0.066f;
      const float half_w_m = 0.0105f * (0.76f + 0.48f * clamp01(p.lateral_width_01));
      const float hw = (half_w_m / w_ref) + (0.011f + 0.008f * feather) * edge_jit;
      const float v_hi = std::max(0.56f, sup_top * 0.92f) + 0.016f * edge_jit;
      const float v_lo = std::min(v_hi - 0.18f, std::max(0.36f, inf_bot + 0.14f)) + 0.014f * edge_jit;
      const float vc = 0.5f * (v_lo + v_hi);
      const float vh = std::max(0.10f, 0.5f * (v_hi - v_lo));
      const float qx = std::max(0.0f, au - hw * 0.74f);
      const float qy = std::max(0.0f, std::fabs(v_vert - vc) - vh * 0.76f);
      const float r_corner = std::min(hw * 0.34f, vh * 0.24f);
      const float dist = std::sqrt(qx * qx + qy * qy) - r_corner;
      const float w_box = 1.0f - smoothstep01(-0.025f - 0.015f * feather, 0.055f + 0.040f * feather, dist);
      const float w_lat_clean = 1.0f - smoothstep01(hw * (0.76f - 0.08f * feather), hw * (1.16f + 0.12f * feather), au);
      shape_w = clamp01(std::min(w_box, w_lat_clean));
      break;
    }

    case PubicHairShapePreset::InvertedTriangle:
      shape_w = eval_triangle(0.58f, 0.84f, 0.34f, 0.78f, 1.12f);
      break;

    case PubicHairShapePreset::BrazilianMinimal: {
      const float v_lo = 0.46f + 0.016f * edge_jit;
      const float v_hi = std::max(0.76f, sup_top * 0.82f) + 0.018f * edge_jit;
      const float vt = clamp01((v_vert - v_lo) / std::max(0.14f, v_hi - v_lo));
      const float hw = (0.08f + 0.28f * std::pow(vt, 0.65f)) * (0.70f + 0.60f * clamp01(p.lateral_width_01)) +
                       (0.016f + 0.010f * feather) * edge_jit;
      const float w_lat = 1.0f - smoothstep01(hw * (0.72f - 0.08f * feather), hw * (1.14f + 0.12f * feather), au);
      const float w_sup = 1.0f - smoothstep01(v_hi - 0.09f - 0.04f * feather, v_hi + 0.05f + 0.03f * feather, v_vert);
      const float w_inf = smoothstep01(v_lo - 0.05f - 0.03f * feather, v_lo + 0.10f, v_vert);
      shape_w = clamp01(w_lat * w_sup * w_inf);
      break;
    }

    case PubicHairShapePreset::BareShaved:
      return out;

    case PubicHairShapePreset::SparseSenescent: {
      const float base = eval_triangle(0.84f, 0.88f, 0.06f, 0.52f, 1.24f);
      const float patchy = 0.58f + 0.42f * smoothstep01(-0.35f, 0.55f, pubic_organic_edge_noise(u_lat * 1.6f + 0.4f, v_vert * 1.8f - 0.3f));
      shape_w = clamp01(base * patchy);
      break;
    }

    case PubicHairShapePreset::CustomPaintedMask:
      shape_w = 1.0f;
      break;
  }

  // C1 Hermite-filtered 16x16 interactive mouse-painted density mask with organic edge breakup.
  if (p.shape == PubicHairShapePreset::CustomPaintedMask || p.custom_mask_active) {
    const float u_span = std::max(0.45f, lat_sc * 1.05f);
    const float v_span = std::max(0.55f, sup_top * 1.06f);
    const float u_01 = 0.5f * (u_lat / u_span + 1.0f) + 0.012f * feather * edge_jit;
    const float v_01 = 1.0f - (v_vert / v_span) + 0.012f * feather * edge_jit;
    const float win_u = 1.0f - smoothstep01(0.90f, 1.06f, std::fabs(u_lat) / u_span);
    const float win_v = smoothstep01(-0.06f, 0.08f, v_vert / v_span) *
                        (1.0f - smoothstep01(0.90f, 1.06f, v_vert / v_span));
    const float mask_val = sample_pubic_custom_mask_bilinear(p.custom_mask, u_01, v_01) * win_u * win_v;
    shape_w = (p.shape == PubicHairShapePreset::CustomPaintedMask) ? mask_val : (shape_w * mask_val);
  }

  out.zone_labial_01 = (!is_male) ? (1.0f - smoothstep01(0.24f, 0.48f, v_vert)) : 0.0f;
  out.edge_feather_01 = smoothstep01(0.05f, 0.62f, shape_w);
  out.density_01 = clamp01(shape_w * dens * (0.48f + 0.52f * abund));
  return out;
}

/// Smooth analytical Pubic Hair Shape SDF / Density Field in canonical mons-to-perineum UV `(u_lat, v_vert)`.
[[nodiscard]] inline float eval_pubic_zone_density(
    const PubicHairGeometryParams& p,
    float u_lat,
    float v_vert,
    bool is_male) noexcept {
  return eval_pubic_zone_profile(p, u_lat, v_vert, is_male).density_01;
}

/// Output descriptor for one synthesized 3D coiled terminal pubic strand.
struct CoiledStrandOutput {
  float base_radius_m = 0.000065f;
  float width_aspect = 1.40f;
  float root_ao = 0.24f;
  float tip_ao = 0.52f;
  uint8_t mat_u8 = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
};

/// Anatomically grounded 3D coiled terminal pubic strand generator:
///   - Root anchored strictly on live `Skin_IntegumentTorso` with shallow tangent-aligned emergence
///     (follicle grain flows downward & medially on mons, laterally-posteriorly on outer labia majora),
///   - Flattened elliptical cross-section mapped directly from `coarseness_um` [50..140 um],
///   - 3D helical/kinked curl trajectory driven by `curl_tightness_01`, `length_mm`, and `abundance_01`,
///   - Live skin non-penetration projection via `PubicSkinHeightField` + female `rima pudendi` cleft guard.
inline CoiledStrandOutput build_coiled_terminal_strand(
    const BodyTriSample& smp,
    const PubicFrame& frame,
    const PubicSkinHeightField& hf,
    const PubicHairGeometryParams& p,
    float u_lat,
    float v_vert,
    float zone_d,
    uint32_t seed,
    std::vector<V3>& out_spine,
    float edge_feather_01 = 1.0f,
    float piloerection_01 = 0.0f) {
  out_spine.clear();
  CoiledStrandOutput info{};
  const float hs = frame.h_scale;
  const V3 rn = norm3(smp.nrm);
  const V3 r0 = smp.pos + rn * (0.00012f * hs);

  const float sx = (r0.x >= frame.x_mid) ? 1.0f : -1.0f;
  const float au = std::fabs(u_lat);
  const float ef = clamp01(edge_feather_01);
  const float pilo = clamp01(piloerection_01);

  // Tangent-aligned Langer-line emergence flow (ZERO outward porcupine sticks!).
  V3 raw_flow{};
  if (!frame.is_male && v_vert < 0.44f) {
    // Outer labia majora: sweep inferiorly-posteriorly along labial convexity, avoiding midline cleft.
    raw_flow = V3{
        sx * (0.14f + 0.16f * rand01(seed + 1u)) + rand_signed(seed + 2u) * 0.18f,
        -0.74f,
        -0.46f + 0.18f * smoothstep01(0.18f, 0.44f, v_vert),
    };
  } else {
    // Mons pubis: sweep inferiorly and softly medially toward the anterior commissure / midline.
    const float med_pull = -sx * (0.16f + 0.28f * smoothstep01(0.12f, 0.85f, au));
    raw_flow = V3{
        med_pull + rand_signed(seed + 1u) * 0.26f,
        -0.92f + rand_signed(seed + 2u) * 0.14f,
        -0.12f,
    };
  }
  V3 t_proj = raw_flow - rn * dot3(raw_flow, rn);
  if (len3(t_proj) < 1e-4f) {
    t_proj = cross3(rn, V3{1.0f, 0.0f, 0.0f});
  }
  const V3 t_flow = norm3(t_proj);
  const V3 t_side = norm3(cross3(rn, t_flow));

  // Perimeter length, shaft coarseness & loft feather smoothly so outer boundary blends organically into skin.
  const float periph_sc = (0.46f + 0.54f * ef) * (0.72f + 0.28f * smoothstep01(0.06f, 0.52f, zone_d));
  const float len_mm_eff = clampf(p.length_mm, 0.5f, 75.0f) * periph_sc * (0.72f + 0.52f * rand01(seed + 3u));
  const float len_m = len_mm_eff * 0.001f * hs;
  const float curl = clamp01(p.curl_tightness_01);
  const float abund = clamp01(p.abundance_01);

  // Curly strands exhibit natural axial shortening and 3D elliptical helical ringlets (honoring explicit curl_radius_mm).
  const float shrink = 1.0f - 0.42f * curl * smoothstep01(6.0f, 26.0f, len_mm_eff);
  const float axial_span = len_m * shrink;
  const float len_turn_fac = clampf(len_mm_eff / 26.0f, 0.18f, 2.20f);
  const float auto_rad = std::min(0.0068f * hs, len_m * (0.045f + 0.135f * curl) * (0.65f + 0.70f * rand01(seed + 5u)));
  const float curl_rad = (p.curl_radius_mm > 0.05f)
                             ? (clampf(p.curl_radius_mm, 1.0f, 8.5f) * 0.001f * (0.78f + 0.44f * rand01(seed + 5u)) * hs)
                             : auto_rad;
  const float rad_turn_mod = (p.curl_radius_mm > 0.05f) ? clampf(3.8f / std::max(1.0f, p.curl_radius_mm), 0.55f, 2.10f) : 1.0f;
  const float turns = (0.26f + 1.68f * curl) * len_turn_fac * rad_turn_mod * (0.78f + 0.44f * rand01(seed + 4u));
  const float hand = (rand01(seed + 6u) < 0.5f) ? 1.0f : -1.0f;
  const float ph0 = rand01(seed + 7u) * 2.0f * kPi;
  const float kink_ph = rand01(seed + 8u) * 2.0f * kPi;
  const float loft_max = (0.00070f + 0.0038f * abund * (0.45f + 0.55f * curl) + 0.0012f * pilo) *
                         (0.50f + 0.50f * ef) * smoothstep01(2.0f, 28.0f, len_mm_eff) * hs;
  const float grav_scale = 0.16f * std::max(0.0f, len_m - 0.020f * hs);

  const int n_seg = (len_mm_eff <= 12.0f) ? 4 : ((len_mm_eff <= 34.0f && curl < 0.75f) ? 5 : 6);
  out_spine.reserve(static_cast<size_t>(n_seg + 1));
  out_spine.push_back(r0);

  const float c_ph0 = std::cos(ph0);
  const float s_ph0 = std::sin(ph0);
  for (int k = 1; k <= n_seg; ++k) {
    const float u = static_cast<float>(k) / static_cast<float>(n_seg);
    const float e_curl = smoothstep01(0.0f, 0.28f, u);
    const float ang = ph0 + hand * (2.0f * kPi * turns * u + 0.26f * std::sin(u * 3.1f * kPi + kink_ph));
    const float c_lat = (std::cos(ang) - c_ph0 * (1.0f - 0.65f * u)) * e_curl;
    const float c_ax = (std::sin(ang) - s_ph0 * (1.0f - 0.65f * u)) * e_curl * (0.42f + 0.30f * curl);
    const float c_nrm = (0.50f + 0.50f * std::sin(ang + 0.72f + 0.34f * std::sin(ang * 2.0f + kink_ph))) * e_curl;
    const float arch_env = (0.35f + 0.25f * pilo) * std::sin(u * kPi) +
                           (0.65f - 0.25f * pilo) * c_nrm * (0.42f + 0.58f * std::sin(u * kPi * 0.85f));

    V3 q = r0 + t_flow * (axial_span * u + curl_rad * c_ax) + t_side * (curl_rad * c_lat) +
           rn * (loft_max * arch_env) + V3{0.0f, -grav_scale * u * u, 0.0f};

    // Enforce smooth live torso-skin non-penetration along every spine node.
    const float min_clr = (0.00022f + 0.00048f * u) * hs;
    q = hf.project_outside(q, r0, rn, min_clr, hs);

    // Prevent coiled female labial strands from cutting across the central rima pudendi cleft.
    if (!frame.is_male && r0.y < frame.y_comm + 0.012f * hs) {
      const float cleft_w = smoothstep01(frame.y_comm + 0.012f * hs, frame.y_comm - 0.014f * hs, q.y);
      const float min_x = (0.0042f + 0.0028f * cleft_w) * hs;
      if (sx > 0.0f && q.x < frame.x_mid + min_x) q.x = frame.x_mid + min_x;
      if (sx < 0.0f && q.x > frame.x_mid - min_x) q.x = frame.x_mid - min_x;
    }

    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
      q = r0 + rn * (0.0003f * hs);
    }
    out_spine.push_back(q);
  }

  // Elliptical flattened shaft cross-section tapering delicately at the feathered boundary skirt.
  const float d_um = clampf(p.coarseness_um, 50.0f, 140.0f) * (0.72f + 0.28f * ef);
  info.width_aspect = 1.24f + 0.38f * curl;
  info.base_radius_m = (d_um * 0.74e-6f) * (0.86f + 0.28f * rand01(seed + 9u)) * hs;

  eval_melanin_shifted_ao(0.24f + 0.06f * (1.0f - ef), 0.50f + 0.08f * (1.0f - ef), p.melanin_shift, info.root_ao, info.tip_ao);
  const float gray_p = clamp01(p.graying_01);
  info.mat_u8 = (rand01(seed + 10u) < gray_p)
                    ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                    : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
  return info;
}

#endif  // defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

/// Smooth anatomical bilateral axillary fossa density field on `Skin_IntegumentTorso`.
[[nodiscard]] inline float eval_axillary_density(
    const BodyHairGeometryParams& params,
    const V3& pos,
    const V3& nrm,
    float h_scale,
    bool is_male) noexcept {
  const float dens = clamp01(params.axillary.density_01);
  if (dens <= 0.005f || params.axillary.length_mm <= 0.5f) return 0.0f;
  const float hs = std::max(0.5f, h_scale);
  const float yn = pos.y / hs;
  const float axn = std::fabs(pos.x) / hs;
  const float zn = pos.z / hs;

  if (yn < 1.215f || yn > 1.345f || axn < 0.100f || axn > 0.195f || std::fabs(zn) > 0.062f) {
    return 0.0f;
  }
  const float y_ctr = is_male ? 1.278f : 1.275f;
  const float x_ctr = is_male ? 0.148f : 0.138f;
  const float dy = (yn - y_ctr) / (is_male ? 0.044f : 0.038f);
  const float dx = (axn - x_ctr) / (is_male ? 0.032f : 0.026f);
  const float dz = (zn + 0.004f) / (is_male ? 0.038f : 0.032f);
  const float r2 = dx * dx + dy * dy + dz * dz;
  if (r2 >= 2.25f) return 0.0f;

  // Favor laterally/inferiorly facing axillary vault skin (exclude anterior clavicle or back scapula).
  const float vault_n = smoothstep01(-0.20f, 0.35f, std::fabs(nrm.x) - 0.35f * nrm.y);
  const float bell = std::exp(-r2 * 1.45f) * (1.0f - smoothstep01(1.35f, 2.25f, r2));
  return clamp01(dens * bell * (0.45f + 0.55f * vault_n));
}

/// Evaluates anatomical regional density [0..1] for forearms/hands, lower legs/thighs, chest/abdomen & back/lumbar.
[[nodiscard]] inline float eval_regional_body_hair_scale(
    const BodyHairGeometryParams& params,
    BodyHairRegion region,
    const V3& pos,
    const V3& nrm,
    uint8_t joint_id,
    float h_scale,
    bool is_male) noexcept {
  const float hs = std::max(0.5f, h_scale);
  const float yn = pos.y / hs;
  const float axn = std::fabs(pos.x) / hs;
  const float sx = (pos.x >= 0.0f) ? 1.0f : -1.0f;

  switch (region) {
    case BodyHairRegion::Axillary:
      return eval_axillary_density(params, pos, nrm, hs, is_male);

    case BodyHairRegion::ChestAbdomen: {
      const float dens = clamp01(params.chest_abdomen.density_01);
      if (dens <= 0.005f || params.chest_abdomen.length_mm <= 0.5f) return 0.0f;
      if (yn < 0.915f || yn > 1.390f || axn > 0.155f || nrm.z < 0.22f) return 0.0f;
      const float front_w = smoothstep01(0.22f, 0.62f, nrm.z);
      // Pectoral butterfly bridge (`yn ~ 1.18..1.36`) + vertical linea alba / abdominal central taper.
      const float chest_band = smoothstep01(1.14f, 1.24f, yn) * (1.0f - smoothstep01(1.34f, 1.39f, yn)) *
                               (1.0f - smoothstep01(0.085f, 0.148f, axn));
      const float stern_core = smoothstep01(1.12f, 1.20f, yn) * (1.0f - smoothstep01(1.33f, 1.38f, yn)) *
                               std::exp(-std::pow(axn / 0.060f, 2.0f));
      const float abd_band = smoothstep01(0.915f, 0.960f, yn) * (1.0f - smoothstep01(1.14f, 1.22f, yn)) *
                             (1.0f - smoothstep01(0.036f, 0.088f, axn)) * 0.72f;
      // Exclude peri-areolar nipple discs & umbilicus dimple.
      const float da_x = axn - 0.095f;
      const float da_y = yn - 1.245f;
      const float areola_keep = smoothstep01(0.018f, 0.030f, std::sqrt(da_x * da_x + da_y * da_y));
      const float du_y = yn - 1.045f;
      const float umb_keep = smoothstep01(0.012f, 0.022f, std::sqrt(axn * axn + du_y * du_y));
      const float pat = std::max(std::max(chest_band * 0.75f, stern_core), abd_band);
      return clamp01(dens * front_w * pat * areola_keep * umb_keep);
    }

    case BodyHairRegion::BackLumbar: {
      const float dens = clamp01(params.back_lumbar.density_01);
      if (dens <= 0.005f || params.back_lumbar.length_mm <= 0.5f) return 0.0f;
      if (yn < 0.915f || yn > 1.405f || axn > 0.160f || nrm.z > -0.28f) return 0.0f;
      const float back_w = smoothstep01(0.28f, 0.65f, -nrm.z);
      const float upper_back = smoothstep01(1.16f, 1.26f, yn) * (1.0f - smoothstep01(1.35f, 1.405f, yn)) *
                               (1.0f - smoothstep01(0.095f, 0.155f, axn));
      const float lumbar_mid = smoothstep01(0.915f, 0.975f, yn) * (1.0f - smoothstep01(1.12f, 1.20f, yn)) *
                               (1.0f - smoothstep01(0.048f, 0.105f, axn)) * 0.85f;
      return clamp01(dens * back_w * std::max(upper_back, lumbar_mid));
    }

    case BodyHairRegion::ForearmsHands: {
      const float dens = clamp01(params.forearms_hands.density_01);
      if (dens <= 0.005f || params.forearms_hands.length_mm <= 0.5f) return 0.0f;
      const bool j_fore = (joint_id == static_cast<uint8_t>(RigJointId::ForearmL) ||
                           joint_id == static_cast<uint8_t>(RigJointId::ForearmR));
      const bool j_hand = (joint_id == static_cast<uint8_t>(RigJointId::HandL) ||
                           joint_id == static_cast<uint8_t>(RigJointId::HandR));
      const bool sp_fore = (joint_id == 0u && axn > 0.155f && yn > 0.78f && yn < 1.12f);
      if (!j_fore && !j_hand && !sp_fore) return 0.0f;
      // Extensor (dorsal/lateral) forearm & dorsal hand; keep volar/palmar surface smooth!
      const float lat_ext = smoothstep01(-0.35f, 0.35f, nrm.x * sx);
      const float dors_w = smoothstep01(0.45f, -0.25f, nrm.z);
      const float aniso = clamp01(0.32f + 0.68f * std::max(lat_ext, dors_w));
      const float prox_fade = 1.0f - smoothstep01(1.04f, 1.13f, yn);
      const float dist_fade = j_hand ? (0.42f * smoothstep01(0.75f, 0.82f, yn)) : smoothstep01(0.80f, 0.88f, yn);
      return clamp01(dens * aniso * prox_fade * dist_fade);
    }

    case BodyHairRegion::LowerLegsThighs: {
      const float dens = clamp01(params.lower_legs_thighs.density_01);
      if (dens <= 0.005f || params.lower_legs_thighs.length_mm <= 0.5f) return 0.0f;
      const bool j_leg = (joint_id == static_cast<uint8_t>(RigJointId::LowerLegL) ||
                          joint_id == static_cast<uint8_t>(RigJointId::LowerLegR));
      const bool j_thigh = (joint_id == static_cast<uint8_t>(RigJointId::ThighL) ||
                            joint_id == static_cast<uint8_t>(RigJointId::ThighR));
      const bool sp_leg = (joint_id == 0u && yn > 0.10f && yn < 0.78f && axn < 0.22f);
      if (!j_leg && !j_thigh && !sp_leg) return 0.0f;
      if (yn < 0.095f || yn > 0.790f) return 0.0f;
      // Exclude medial thigh contact strip, groin, and posterior popliteal fossa behind the knee.
      const float med_keep = smoothstep01(0.016f, 0.042f, axn);
      const float groin_keep = 1.0f - smoothstep01(0.71f, 0.78f, yn) * (1.0f - smoothstep01(0.055f, 0.095f, axn));
      const float pop_keep = 1.0f - (smoothstep01(0.42f, 0.47f, yn) * (1.0f - smoothstep01(0.50f, 0.55f, yn)) *
                                     smoothstep01(0.35f, 0.72f, -nrm.z));
      const float ankle_fade = smoothstep01(0.095f, 0.165f, yn);
      const float shin_boost = (j_leg || yn < 0.48f) ? 1.0f : 0.74f;
      const float ant_lat = 0.52f + 0.48f * std::max(smoothstep01(-0.20f, 0.45f, nrm.z),
                                                     smoothstep01(-0.15f, 0.55f, nrm.x * sx));
      return clamp01(dens * shin_boost * ant_lat * med_keep * groin_keep * pop_keep * ankle_fade);
    }
  }
  return 0.0f;
}

/// Evaluates fine translucent body vellus peach-fuzz weight [0..1] and dermatome grain tangent
/// across forearms/wrists, lower back/lumbar dimples, abdomen, and subtle shoulder/thigh rims.
[[nodiscard]] inline float eval_body_vellus_zone(
    const BodyVellusGeometryParams& vp,
    const V3& pos,
    const V3& nrm,
    uint8_t joint_id,
    float h_scale,
    V3& out_flow) noexcept {
  const float hs = std::max(0.5f, h_scale);
  const float yn = pos.y / hs;
  const float axn = std::fabs(pos.x) / hs;
  const float sx = (pos.x >= 0.0f) ? 1.0f : -1.0f;
  out_flow = V3{0.0f, -1.0f, 0.0f};
  // Strictly exclude soles/feet, glabrous palms, pelvic/perineal midline, areolae & umbilicus.
  if (yn < 0.12f || (yn > 0.72f && yn < 0.91f && axn < 0.095f)) return 0.0f;
  if (joint_id == static_cast<uint8_t>(RigJointId::HandL) ||
      joint_id == static_cast<uint8_t>(RigJointId::HandR) ||
      joint_id == static_cast<uint8_t>(RigJointId::FootL) ||
      joint_id == static_cast<uint8_t>(RigJointId::FootR)) {
    return 0.0f;
  }

  // 1. Extensor Forearms & Dorsal Wrists (classic sunlit peach-fuzz rim highlight!).
  const bool j_fore = (joint_id == static_cast<uint8_t>(RigJointId::ForearmL) ||
                       joint_id == static_cast<uint8_t>(RigJointId::ForearmR));
  if (j_fore || (joint_id == 0u && axn > 0.155f && yn > 0.78f && yn < 1.13f)) {
    const float ext_w = clamp01(0.35f + 0.65f * std::max(smoothstep01(-0.30f, 0.35f, nrm.x * sx),
                                                         smoothstep01(0.40f, -0.25f, nrm.z)));
    const float band = smoothstep01(0.79f, 0.87f, yn) * (1.0f - smoothstep01(1.06f, 1.14f, yn));
    out_flow = V3{-sx * 0.18f, -0.92f, -0.24f};
    return clamp01(ext_w * band * clampf(vp.forearm_vellus_scale, 0.0f, 2.0f));
  }

  // 2. Lower Back / Lumbar Dimples & Sacral Hollow.
  if (yn >= 0.89f && yn <= 1.22f && nrm.z < -0.22f && axn < 0.155f) {
    const float back_w = smoothstep01(0.22f, 0.58f, -nrm.z);
    const float lumb_band = smoothstep01(0.89f, 0.96f, yn) * (1.0f - smoothstep01(1.14f, 1.22f, yn)) *
                            (1.0f - smoothstep01(0.085f, 0.152f, axn));
    out_flow = V3{-sx * 0.34f, -0.89f, 0.10f};
    return clamp01(0.92f * back_w * lumb_band * clampf(vp.lower_back_vellus_scale, 0.0f, 2.0f));
  }

  // 3. Abdomen & Periumbilical / Linea Alba Soft Translucent Down.
  if (yn >= 0.92f && yn <= 1.17f && nrm.z > 0.25f && axn < 0.135f) {
    const float du_y = yn - 1.045f;
    const float umb_keep = smoothstep01(0.014f, 0.026f, std::sqrt(axn * axn + du_y * du_y));
    const float abd_band = smoothstep01(0.92f, 0.97f, yn) * (1.0f - smoothstep01(1.12f, 1.17f, yn)) *
                           (1.0f - smoothstep01(0.065f, 0.132f, axn));
    out_flow = V3{-sx * 0.24f, -0.94f, -0.05f};
    return clamp01(0.76f * smoothstep01(0.25f, 0.62f, nrm.z) * abd_band * umb_keep *
                   clampf(vp.abdomen_vellus_scale, 0.0f, 2.0f));
  }

  // 4. Subtle Shoulder / Upper Arm & Lateral Thigh Rim Sheen (keeps skin clean & uncluttered).
  const float da_x = axn - 0.095f;
  const float da_y = yn - 1.245f;
  if (nrm.z > 0.20f && std::sqrt(da_x * da_x + da_y * da_y) < 0.036f) return 0.0f;
  if (yn >= 1.26f && yn <= 1.43f && axn > 0.09f) {
    out_flow = V3{sx * 0.18f, -0.94f, -0.16f};
    return 0.36f;
  }
  if (yn >= 0.20f && yn <= 0.72f && axn > 0.045f) {
    out_flow = V3{-sx * 0.10f, -0.96f, -0.12f};
    return 0.32f;
  }
  return 0.0f;
}

/// Builds one sleek, tangent-aligned curved axillary tuft strand with natural vault convergence.
inline void build_axillary_tuft_strand(
    const BodyTriSample& smp,
    const RegionalHairZoneParams& ax_p,
    float h_scale,
    uint32_t seed,
    std::vector<V3>& out_spine,
    float& out_radius_m,
    float& out_root_ao,
    float& out_tip_ao,
    uint8_t& out_mat,
    float piloerection_01 = 0.0f) {
  out_spine.clear();
  const float hs = std::max(0.5f, h_scale);
  const V3 rn = norm3(smp.nrm);
  const V3 r0 = smp.pos + rn * (0.00018f * hs);
  const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
  const float y_off = (r0.y / hs) - 1.276f;
  // Anatomical axillary fossa convergence swirl: superior fibers sweep infero-laterally, inferior converge medially.
  const V3 raw_flow{sx * (y_off * 3.8f) + rand_signed(seed + 1u) * 0.28f, -0.92f, rand_signed(seed + 2u) * 0.26f};
  V3 t_proj = raw_flow - rn * dot3(raw_flow, rn);
  if (len3(t_proj) < 1e-4f) t_proj = V3{0.0f, -1.0f, 0.0f};
  const V3 t_flow = norm3(t_proj);
  const V3 t_side = norm3(cross3(rn, t_flow));

  const float len_m = clampf(ax_p.length_mm, 1.0f, 55.0f) * 0.001f * (0.68f + 0.54f * rand01(seed + 3u)) * hs;
  const float curl = clamp01(ax_p.curl_01);
  const float pilo = clamp01(piloerection_01);
  const float ph = rand01(seed + 4u) * 2.0f * kPi;
  const float turns = (0.35f + 1.25f * curl) * clampf(ax_p.length_mm / 22.0f, 0.30f, 1.80f);
  const float c_rad = std::min(0.0048f * hs, len_m * (0.06f + 0.12f * curl));

  constexpr int kSeg = 4;
  out_spine.reserve(static_cast<size_t>(kSeg + 1));
  out_spine.push_back(r0);
  for (int k = 1; k <= kSeg; ++k) {
    const float u = static_cast<float>(k) / static_cast<float>(kSeg);
    const float env = smoothstep01(0.0f, 0.30f, u);
    const float ang = ph + 2.0f * kPi * turns * u;
    const float loft = (0.00055f + 0.0018f * curl + 0.0014f * pilo) * std::sin(u * kPi * 0.90f) * hs;
    V3 q = r0 + t_flow * (len_m * (1.0f - 0.30f * curl) * u) +
           t_side * ((std::cos(ang) - std::cos(ph)) * c_rad * env) +
           rn * (loft + (0.00035f + 0.00085f * pilo) * u * hs);
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
      q = r0 + rn * (0.0003f * hs);
    }
    out_spine.push_back(q);
  }
  out_radius_m = clampf(ax_p.coarseness_um, 32.0f, 125.0f) * 0.72e-6f * (0.85f + 0.30f * rand01(seed + 5u)) * hs;
  eval_melanin_shifted_ao(0.25f, 0.54f, ax_p.melanin_shift, out_root_ao, out_tip_ao);
  out_mat = (rand01(seed + 6u) < clamp01(ax_p.graying_01))
                ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
}

/// Builds one tangent-aligned regional body hair strand (chest, back, forearm, lower leg) with piloerection lift.
inline void build_regional_body_strand(
    const BodyTriSample& smp,
    BodyHairRegion region,
    const RegionalHairZoneParams& zp,
    float h_scale,
    uint32_t seed,
    std::vector<V3>& out_spine,
    float& out_radius_m,
    float& out_root_ao,
    float& out_tip_ao,
    uint8_t& out_mat,
    float piloerection_01 = 0.0f) {
  out_spine.clear();
  const float hs = std::max(0.5f, h_scale);
  const V3 rn = norm3(smp.nrm);
  const V3 r0 = smp.pos + rn * (0.00010f * hs);
  const float sx = (r0.x >= 0.0f) ? 1.0f : -1.0f;
  const float pilo = clamp01(piloerection_01);

  // Regional Langer-line directional grain (always hugging skin tangentially at rest, elevating under piloerection!).
  V3 raw_flow{rand_signed(seed + 1u) * 0.18f, -0.96f, rand_signed(seed + 2u) * 0.12f};
  if (region == BodyHairRegion::ChestAbdomen) {
    raw_flow = V3{-sx * 0.28f + rand_signed(seed + 1u) * 0.22f, -0.88f, -0.08f};
  } else if (region == BodyHairRegion::BackLumbar) {
    raw_flow = V3{-sx * 0.22f + rand_signed(seed + 1u) * 0.18f, -0.92f, 0.05f};
  } else if (region == BodyHairRegion::ForearmsHands) {
    raw_flow = V3{-sx * 0.16f + rand_signed(seed + 1u) * 0.16f, -0.92f, -0.22f};
  }
  V3 t_proj = raw_flow - rn * dot3(raw_flow, rn);
  if (len3(t_proj) < 1e-4f) t_proj = V3{0.0f, -1.0f, 0.0f};
  const V3 t_flow = norm3(t_proj);
  const V3 t_side = norm3(cross3(rn, t_flow));

  const float len_m = clampf(zp.length_mm, 0.8f, 55.0f) * 0.001f * (0.70f + 0.56f * rand01(seed + 3u)) * hs;
  const float curl = clamp01(zp.curl_01);
  const float ph = rand01(seed + 4u) * 2.0f * kPi;
  const float c_amp = std::min(0.0032f * hs, len_m * (0.04f + 0.11f * curl));
  // Smooth piloerection shaft erection from ~18 deg tangent graze up to ~65 deg goosebump stand.
  const float el_rad = (18.0f + 46.0f * pilo) * (kPi / 180.0f);
  const float t_sc = std::cos(el_rad) * (1.0f - 0.18f * curl);
  const float n_sc = std::sin(el_rad);

  constexpr int kSeg = 3;
  out_spine.reserve(static_cast<size_t>(kSeg + 1));
  out_spine.push_back(r0);
  for (int k = 1; k <= kSeg; ++k) {
    const float u = static_cast<float>(k) / static_cast<float>(kSeg);
    const float loft = (0.00024f + 0.00080f * curl) * std::sin(u * kPi * 0.88f) * hs;
    V3 q = r0 + t_flow * (len_m * t_sc * u) +
           t_side * (std::sin(u * (1.6f + 2.2f * curl) * kPi + ph) * c_amp * u) +
           rn * (loft + len_m * n_sc * u * (0.35f + 0.65f * pilo));
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
      q = r0 + rn * (0.0002f * hs);
    }
    out_spine.push_back(q);
  }

  out_radius_m = clampf(zp.coarseness_um, 24.0f, 125.0f) * 0.65e-6f * (0.85f + 0.30f * rand01(seed + 5u)) * hs;
  eval_melanin_shifted_ao(0.28f, 0.56f, zp.melanin_shift, out_root_ao, out_tip_ao);
  out_mat = (rand01(seed + 6u) < clamp01(zp.graying_01))
                ? static_cast<uint8_t>(BoneMaterialKind::HairStrandGray)
                : static_cast<uint8_t>(BoneMaterialKind::HairStrand);
}

}  // namespace hair_detail
}  // namespace bs::anatomy
