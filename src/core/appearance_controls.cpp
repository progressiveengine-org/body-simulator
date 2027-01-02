// SPDX-License-Identifier: AGPL-3.0-only
#include "core/appearance_controls.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>

namespace bs {
namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return std::clamp(v, 0.0f, 1.0f);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline bool in_range(float v, float lo, float hi) noexcept {
  return std::isfinite(v) && v >= lo && v <= hi;
}

inline bool is_auto_sentinel(float v) noexcept {
  return std::isfinite(v) && std::fabs(v + 1.0f) < 1e-5f;
}

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    out.push_back((c == '-' || c == ' ')
                      ? '_'
                      : static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

inline std::string_view trim_ascii_ws(std::string_view sv) noexcept {
  size_t b = 0u;
  while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
  size_t e = sv.size();
  while (e > b && (sv[e - 1u] == ' ' || sv[e - 1u] == '\t' || sv[e - 1u] == '\r' || sv[e - 1u] == '\n')) --e;
  return sv.substr(b, e - b);
}

// ================================================================================================
// Single-Source-of-Truth Schema Metadata Tables (Validation + JSON + CLI)
// ================================================================================================

template <typename T>
struct FloatField {
  std::string_view json_key;
  std::string_view cli_alias;
  float T::*ptr;
  float lo;
  float hi;
  bool allow_auto_neg1;
};

constexpr FloatField<PubicHairSpec> kPubicFloatFields[] = {
    {"density_01",                "density",         &PubicHairSpec::density_01,                0.0f,  1.0f, false},
    {"abundance_01",              "abundance",       &PubicHairSpec::abundance_01,              0.0f,  1.0f, false},
    {"coarseness_um",             "coarseness",      &PubicHairSpec::coarseness_um,            50.0f, 140.0f, false},
    {"curl_tightness_01",         "curl",            &PubicHairSpec::curl_tightness_01,         0.0f,  1.0f, false},
    {"length_mm",                 "length",          &PubicHairSpec::length_mm,                 0.0f, 75.0f, false},
    {"superior_extent_01",        "superior_extent", &PubicHairSpec::superior_extent_01,        0.0f,  1.0f, false},
    {"lateral_width_01",          "lateral_width",   &PubicHairSpec::lateral_width_01,          0.0f,  1.0f, false},
    {"labial_inferior_extent_01", "labial_extent",   &PubicHairSpec::labial_inferior_extent_01, 0.0f,  1.0f, false},
    {"center_offset_x_mm",        "offset_x_mm",     &PubicHairSpec::center_offset_x_mm,      -15.0f, 15.0f, false},
    {"vertical_offset_mm",        "offset_y_mm",     &PubicHairSpec::vertical_offset_mm,      -20.0f, 20.0f, false},
    {"graying_01",                   "graying",          &PubicHairSpec::graying_01,                   0.0f,  1.0f, true},
    {"melanin_shift",                "melanin",          &PubicHairSpec::melanin_shift,               -0.5f,  0.5f, false},
    {"edge_feathering_01",           "edge_feathering",  &PubicHairSpec::edge_feathering_01,           0.0f,  1.0f, false},
    {"inguinal_thigh_spread_01",     "inguinal_spread",  &PubicHairSpec::inguinal_thigh_spread_01,     0.0f,  1.0f, false},
    {"perianal_posterior_extent_01", "perianal_extent",  &PubicHairSpec::perianal_posterior_extent_01, 0.0f,  1.0f, false},
    {"stubble_regrowth_01",          "stubble_regrowth", &PubicHairSpec::stubble_regrowth_01,          0.0f,  1.0f, false},
};

constexpr FloatField<AxillaryHairSpec> kAxillaryFloatFields[] = {
    {"density_01",     "density",    &AxillaryHairSpec::density_01,      0.0f,   1.0f, false},
    {"length_mm",      "length",     &AxillaryHairSpec::length_mm,       0.0f,  65.0f, false},
    {"coarseness_um",  "coarseness", &AxillaryHairSpec::coarseness_um,  35.0f, 135.0f, false},
    {"coverage_01",    "coverage",   &AxillaryHairSpec::coverage_01,     0.0f,   1.0f, false},
    {"shaved_01",      "shaved",     &AxillaryHairSpec::shaved_01,       0.0f,   1.0f, false},
    {"trim_length_mm", "trim_mm",    &AxillaryHairSpec::trim_length_mm,  0.0f,  65.0f, true},
};

constexpr FloatField<BodyHairZoneSpec> kZoneFloatFields[] = {
    {"density_01",    "density",    &BodyHairZoneSpec::density_01,     0.0f,   1.0f, false},
    {"length_mm",     "length",     &BodyHairZoneSpec::length_mm,      0.0f,  60.0f, false},
    {"coarseness_um", "coarseness", &BodyHairZoneSpec::coarseness_um, 25.0f, 130.0f, false},
    {"coverage_01",   "coverage",   &BodyHairZoneSpec::coverage_01,    0.0f,   1.0f, false},
};

constexpr FloatField<EyebrowAppearanceSpec> kEyebrowFloatFields[] = {
    {"thickness_01",     "thickness",     &EyebrowAppearanceSpec::thickness_01,     0.0f, 1.0f, false},
    {"arch_height_01",   "arch_height",   &EyebrowAppearanceSpec::arch_height_01,   0.0f, 1.0f, false},
    {"density_01",       "density",       &EyebrowAppearanceSpec::density_01,       0.0f, 1.0f, false},
    {"glabella_fill_01", "glabella_fill", &EyebrowAppearanceSpec::glabella_fill_01, 0.0f, 1.0f, false},
    {"tail_length_01",   "tail_length",   &EyebrowAppearanceSpec::tail_length_01,   0.0f, 1.0f, false},
};

constexpr FloatField<EyelashAppearanceSpec> kEyelashFloatFields[] = {
    {"upper_length_mm", "upper_mm", &EyelashAppearanceSpec::upper_length_mm, 3.0f, 18.0f, false},
    {"lower_length_mm", "lower_mm", &EyelashAppearanceSpec::lower_length_mm, 1.5f, 11.0f, false},
    {"curl_01",         "curl",     &EyelashAppearanceSpec::curl_01,         0.0f,  1.0f, false},
    {"density_01",      "density",  &EyelashAppearanceSpec::density_01,      0.0f,  1.0f, false},
};

constexpr FloatField<ScalpHairAppearanceSpec> kScalpFloatFields[] = {
    {"length_cm",          "length",         &ScalpHairAppearanceSpec::length_cm,           0.5f,  90.0f, false},
    {"density_01",         "density",        &ScalpHairAppearanceSpec::density_01,          0.0f,   1.0f, false},
    {"coarseness_um",      "coarseness",     &ScalpHairAppearanceSpec::coarseness_um,      45.0f, 115.0f, false},
    {"wave_amplitude_01",  "wave_amplitude", &ScalpHairAppearanceSpec::wave_amplitude_01,   0.0f,   1.0f, false},
    {"volume_loft_01",     "volume_loft",    &ScalpHairAppearanceSpec::volume_loft_01,      0.0f,   1.0f, false},
    {"part_position",      "part",           &ScalpHairAppearanceSpec::part_position,      -1.0f,   1.0f, false},
    {"hairline_height_mm", "hairline_mm",    &ScalpHairAppearanceSpec::hairline_height_mm,-15.0f,  20.0f, false},
    {"frizz_flyaways_01",  "frizz_flyaways", &ScalpHairAppearanceSpec::frizz_flyaways_01,   0.0f,   1.0f, false},
    {"tip_sun_bleach_01",   "tip_sun_bleach",   &ScalpHairAppearanceSpec::tip_sun_bleach_01,   0.0f,   1.0f, false},
    {"dye_blend_01",        "dye_blend",        &ScalpHairAppearanceSpec::dye_blend_01,        0.0f,   1.0f, false},
    {"graying_override_01", "graying_override", &ScalpHairAppearanceSpec::graying_override_01, 0.0f,   1.0f, true},
    {"crown_thinning_01",   "crown_thinning",   &ScalpHairAppearanceSpec::crown_thinning_01,   0.0f,   1.0f, false},
};

constexpr FloatField<SkinMicroAppearanceSpec> kSkinFloatFields[] = {
    {"freckle_density_01",     "freckle_density",     &SkinMicroAppearanceSpec::freckle_density_01,     0.0f, 1.0f, false},
    {"freckle_spread_body_01", "freckle_spread_body", &SkinMicroAppearanceSpec::freckle_spread_body_01, 0.0f, 1.0f, false},
    {"mole_nevus_density_01",  "mole_nevus_density",  &SkinMicroAppearanceSpec::mole_nevus_density_01,  0.0f, 1.0f, false},
    {"vein_visibility_01",     "vein_visibility",     &SkinMicroAppearanceSpec::vein_visibility_01,     0.0f, 1.0f, false},
    {"skin_oiliness_sheen_01", "skin_oiliness_sheen", &SkinMicroAppearanceSpec::skin_oiliness_sheen_01, 0.0f, 1.0f, false},
    {"stretch_marks_01",       "stretch_marks",       &SkinMicroAppearanceSpec::stretch_marks_01,       0.0f, 1.0f, false},
    {"cellulite_01",           "cellulite",           &SkinMicroAppearanceSpec::cellulite_01,           0.0f, 1.0f, false},
    {"tan_intensity_01",       "tan_intensity",       &SkinMicroAppearanceSpec::tan_intensity_01,       0.0f, 1.0f, false},
    {"wrinkle_depth_scale",    "wrinkle_scale",       &SkinMicroAppearanceSpec::wrinkle_depth_scale,    0.2f, 2.0f, false},
    {"pore_size_scale",         "pore_scale",          &SkinMicroAppearanceSpec::pore_size_scale,         0.5f,  1.8f, false},
    {"scar_intensity_01",       "scar_intensity",      &SkinMicroAppearanceSpec::scar_intensity_01,       0.0f,  1.0f, false},
    {"melanin_offset",          "melanin_offset",      &SkinMicroAppearanceSpec::melanin_offset,         -0.35f, 0.35f, false},
    {"photoaging_elastosis_01", "photoaging_elastosis",&SkinMicroAppearanceSpec::photoaging_elastosis_01, 0.0f,  1.0f, false},
    {"sebum_tzone_bias_01",     "sebum_tzone_bias",    &SkinMicroAppearanceSpec::sebum_tzone_bias_01,     0.0f,  1.0f, false},
};

constexpr FloatField<NailAppearanceSpec> kNailFloatFields[] = {
    {"fingernail_length_mm", "fingernail_mm",  &NailAppearanceSpec::fingernail_length_mm, 0.0f, 18.0f, false},
    {"toenail_length_mm",    "toenail_mm",     &NailAppearanceSpec::toenail_length_mm,    0.0f,  6.0f, false},
    {"polish_opacity_01",    "polish_opacity", &NailAppearanceSpec::polish_opacity_01,    0.0f,  1.0f, false},
};

constexpr FloatField<MammaryDetailSpec> kMammaryFloatFields[] = {
    {"areola_diameter_mm",      "areola_mm",            &MammaryDetailSpec::areola_diameter_mm,      18.0f, 68.0f, false},
    {"areola_pigment_01",       "areola_pigment",       &MammaryDetailSpec::areola_pigment_01,        0.0f,  1.0f, false},
    {"nipple_diameter_mm",      "nipple_mm",            &MammaryDetailSpec::nipple_diameter_mm,       6.0f, 18.0f, false},
    {"nipple_projection_mm",    "nipple_projection",    &MammaryDetailSpec::nipple_projection_mm,     2.0f, 16.0f, false},
    {"montgomery_tubercles_01", "montgomery_tubercles", &MammaryDetailSpec::montgomery_tubercles_01,  0.0f,  1.0f, false},
};

constexpr FloatField<FaceMicroSculptSpec> kFaceFloatFields[] = {
    {"canthal_tilt_deg",       "canthal_tilt",       &FaceMicroSculptSpec::canthal_tilt_deg,       -8.0f, 10.0f, false},
    {"eyelid_crease_depth_01", "eyelid_crease",      &FaceMicroSculptSpec::eyelid_crease_depth_01,  0.0f,  1.0f, false},
    {"upper_lip_fullness",     "upper_lip",          &FaceMicroSculptSpec::upper_lip_fullness,      0.0f,  1.0f, false},
    {"lower_lip_fullness",     "lower_lip",          &FaceMicroSculptSpec::lower_lip_fullness,      0.0f,  1.0f, false},
    {"ear_size_scale",         "ear_scale",          &FaceMicroSculptSpec::ear_size_scale,          0.75f, 1.30f, false},
    {"ear_protrusion_deg",     "ear_protrusion",     &FaceMicroSculptSpec::ear_protrusion_deg,    -10.0f, 20.0f, false},
    {"earlobe_attached_01",    "earlobe_attached",   &FaceMicroSculptSpec::earlobe_attached_01,     0.0f,  1.0f, false},
    {"cheekbone_prominence",   "cheekbone",          &FaceMicroSculptSpec::cheekbone_prominence,    0.0f,  1.0f, false},
    {"jaw_width_scale",        "jaw_width",          &FaceMicroSculptSpec::jaw_width_scale,         0.75f, 1.25f, false},
    {"chin_projection_mm",     "chin_projection",    &FaceMicroSculptSpec::chin_projection_mm,    -12.0f, 12.0f, false},
    {"dimple_depth_01",        "dimple_depth",       &FaceMicroSculptSpec::dimple_depth_01,         0.0f,  1.0f, false},
    {"clavicle_definition_01", "clavicle_definition",&FaceMicroSculptSpec::clavicle_definition_01,  0.0f,  1.0f, false},
    {"navel_depth_01",         "navel_depth",        &FaceMicroSculptSpec::navel_depth_01,          0.0f,  1.0f, false},
};

template <typename T, size_t N>
inline bool validate_float_table(const T& obj, const FloatField<T> (&fields)[N]) noexcept {
  for (const auto& f : fields) {
    const float v = obj.*(f.ptr);
    if (!in_range(v, f.lo, f.hi) && !(f.allow_auto_neg1 && is_auto_sentinel(v))) {
      return false;
    }
  }
  return true;
}

inline bool validate_rgb01(const std::array<float, 3>& rgb) noexcept {
  return in_range(rgb[0], 0.0f, 1.0f) && in_range(rgb[1], 0.0f, 1.0f) && in_range(rgb[2], 0.0f, 1.0f);
}

template <typename T, size_t N>
inline void clamp_float_table(T& obj, const T& defaults, const FloatField<T> (&fields)[N]) noexcept {
  for (const auto& f : fields) {
    float& v = obj.*(f.ptr);
    if (!std::isfinite(v)) { v = defaults.*(f.ptr); continue; }
    if (f.allow_auto_neg1 && v < 0.0f) { v = -1.0f; continue; }
    v = clampf(v, f.lo, f.hi);
  }
}

inline void clamp_rgb01(std::array<float, 3>& rgb, const std::array<float, 3>& def) noexcept {
  for (size_t i = 0u; i < 3u; ++i) rgb[i] = std::isfinite(rgb[i]) ? clamp01(rgb[i]) : def[i];
}

// ================================================================================================
// Analytical Pubic Hair SDF & Bilinear Mask Sampler
// ================================================================================================

inline float eval_pubic_preset_sdf(
    const PubicHairSpec& spec,
    PubicHairShapePreset preset,
    float u,
    float v) noexcept {
  if (!std::isfinite(u) || !std::isfinite(v)) return 0.0f;
  if (u < -1.08f || u > 1.08f || v < -0.08f || v > 1.08f) return 0.0f;

  const float sup = clamp01(spec.superior_extent_01);
  const float lat = clamp01(spec.lateral_width_01);
  const float inf = clamp01(spec.labial_inferior_extent_01);
  const float es = 0.35f + 1.30f * clamp01(spec.edge_feathering_01);  // 1.0 at default 0.50
  const float ing = clamp01(spec.inguinal_thigh_spread_01);
  const float au = std::fabs(u);

  switch (preset) {
    case PubicHairShapePreset::NaturalTriangle: {
      const float v_bot = 0.34f * (1.0f - inf);
      const float v_top = 0.56f + 0.28f * sup - 0.04f * (u * u);
      const float t = clamp01((v - v_bot) / std::max(0.05f, v_top - v_bot));
      const float w = (0.12f + 0.36f * std::pow(t, 0.72f)) * (0.45f + 0.90f * lat);
      const float mv = smoothstep01(v_bot - 0.06f * es, v_bot + 0.06f * es, v) *
                       (1.0f - smoothstep01(v_top - 0.07f * es, v_top + 0.06f * es, v));
      const float m_tri = mv * (1.0f - smoothstep01(w - 0.09f * es, w + 0.08f * es, au));
      const float ing_w = (0.20f + 0.62f * ing) * (0.65f + 0.35f * lat);
      const float m_ing = (ing > 0.22f)
                              ? (0.55f * (ing - 0.20f) / 0.80f *
                                 smoothstep01(0.06f, 0.18f, v) * (1.0f - smoothstep01(0.38f, 0.52f, v)) *
                                 (1.0f - smoothstep01(ing_w - 0.10f * es, ing_w + 0.08f * es, au)))
                              : 0.0f;
      return clamp01(std::max(m_tri, m_ing));
    }
    case PubicHairShapePreset::FullNaturalExtended: {
      const float v_bot = 0.24f * (1.0f - inf);
      const float v_top_main = 0.64f + 0.22f * sup;
      const float v_top_linea = 0.78f + 0.20f * sup;
      const float tm = clamp01((v - v_bot) / std::max(0.05f, v_top_main - v_bot));
      const float wm = (0.16f + 0.52f * std::pow(tm, 0.65f)) * (0.55f + 0.85f * lat);
      const float m_main = smoothstep01(v_bot - 0.06f, v_bot + 0.06f, v) *
                           (1.0f - smoothstep01(v_top_main - 0.08f, v_top_main + 0.07f, v)) *
                           (1.0f - smoothstep01(wm - 0.10f, wm + 0.08f, au));
      const float spire_base = v_top_main - 0.12f;
      const float ts = clamp01((v - spire_base) / std::max(0.05f, v_top_linea - spire_base));
      const float ws = (0.28f * (1.0f - 0.78f * ts)) * (0.55f + 0.65f * lat);
      const float m_spire = smoothstep01(spire_base - 0.04f, spire_base + 0.08f, v) *
                            (1.0f - smoothstep01(v_top_linea - 0.07f, v_top_linea + 0.05f, v)) *
                            (1.0f - smoothstep01(ws - 0.07f, ws + 0.06f, au));
      return clamp01(std::max(m_main, m_spire));
    }
    case PubicHairShapePreset::TrimmedNeat: {
      const float v_bot = 0.22f + 0.18f * (1.0f - inf);
      const float v_top = 0.54f + 0.22f * sup - 0.025f * (u * u);
      const float t = clamp01((v - v_bot) / std::max(0.05f, v_top - v_bot));
      const float w = (0.10f + 0.30f * std::pow(t, 0.78f)) * (0.45f + 0.75f * lat);
      const float mv = smoothstep01(v_bot - 0.045f, v_bot + 0.045f, v) *
                       (1.0f - smoothstep01(v_top - 0.045f, v_top + 0.045f, v));
      return clamp01(mv * (1.0f - smoothstep01(w - 0.05f, w + 0.045f, au)));
    }
    case PubicHairShapePreset::LandingStrip: {
      const float v_bot = 0.18f + 0.20f * (1.0f - inf);
      const float v_top = 0.58f + 0.24f * sup;
      const float w = 0.065f + 0.105f * lat;
      const float mv = smoothstep01(v_bot - 0.035f, v_bot + 0.035f, v) *
                       (1.0f - smoothstep01(v_top - 0.035f, v_top + 0.035f, v));
      return clamp01(mv * (1.0f - smoothstep01(w - 0.035f, w + 0.035f, au)));
    }
    case PubicHairShapePreset::InvertedTriangle: {
      const float v_bot = 0.16f + 0.20f * (1.0f - inf);
      const float v_top = 0.54f + 0.24f * sup;
      const float t = clamp01((v - v_bot) / std::max(0.05f, v_top - v_bot));
      const float w = (0.04f + 0.34f * t) * (0.45f + 0.80f * lat);
      const float mv = smoothstep01(v_bot - 0.035f, v_bot + 0.035f, v) *
                       (1.0f - smoothstep01(v_top - 0.035f, v_top + 0.035f, v));
      return clamp01(mv * (1.0f - smoothstep01(w - 0.04f, w + 0.035f, au)));
    }
    case PubicHairShapePreset::BrazilianMinimal: {
      const float v_bot = 0.26f + 0.14f * (1.0f - inf);
      const float v_top = 0.48f + 0.16f * sup;
      const float t = clamp01((v - v_bot) / std::max(0.05f, v_top - v_bot));
      const float w = (0.06f + 0.13f * t) * (0.45f + 0.65f * lat);
      const float mv = smoothstep01(v_bot - 0.04f, v_bot + 0.04f, v) *
                       (1.0f - smoothstep01(v_top - 0.04f, v_top + 0.04f, v));
      return clamp01(mv * (1.0f - smoothstep01(w - 0.04f, w + 0.04f, au)));
    }
    case PubicHairShapePreset::BareShaved:
      return 0.0f;
    case PubicHairShapePreset::SparseSenescent: {
      const float v_bot = 0.22f + 0.22f * (1.0f - inf);
      const float v_top = 0.46f + 0.20f * sup;
      const float t = clamp01((v - v_bot) / std::max(0.05f, v_top - v_bot));
      const float w = (0.08f + 0.24f * std::pow(t, 0.78f)) * (0.45f + 0.75f * lat);
      const float mv = smoothstep01(v_bot - 0.09f, v_bot + 0.09f, v) *
                       (1.0f - smoothstep01(v_top - 0.09f, v_top + 0.09f, v));
      const float mu = 1.0f - smoothstep01(w - 0.10f, w + 0.09f, au);
      const float patch = 0.72f + 0.28f * std::cos(u * 9.0f + 0.4f) * std::sin(v * 11.0f + 0.8f);
      return clamp01(0.45f * mv * mu * patch);
    }
    case PubicHairShapePreset::CustomPaintedMask:
      return 0.0f;
  }
  return 0.0f;
}

inline float sample_custom_mask_bilinear(
    const PubicHairSpec& spec,
    float u_eval,
    float v_eval) noexcept {
  if (!std::isfinite(u_eval) || !std::isfinite(v_eval)) return 0.0f;
  const float u_01 = 0.5f * (u_eval + 1.0f);
  const float v_01 = v_eval;
  if (u_01 <= -0.04f || u_01 >= 1.04f || v_01 <= -0.04f || v_01 >= 1.04f) return 0.0f;
  const float gate_u = smoothstep01(-0.04f, 0.0f, u_01) * (1.0f - smoothstep01(1.0f, 1.04f, u_01));
  const float gate_v = smoothstep01(-0.04f, 0.0f, v_01) * (1.0f - smoothstep01(1.0f, 1.04f, v_01));

  constexpr int kDim = static_cast<int>(PubicHairSpec::kPubicMaskDim);
  const float fx = clampf(u_01 * static_cast<float>(kDim) - 0.5f, 0.0f, static_cast<float>(kDim - 1));
  const float fy = clampf(v_01 * static_cast<float>(kDim) - 0.5f, 0.0f, static_cast<float>(kDim - 1));
  const int x0 = static_cast<int>(std::floor(fx));
  const int y0 = static_cast<int>(std::floor(fy));
  const int x1 = std::min(x0 + 1, kDim - 1);
  const int y1 = std::min(y0 + 1, kDim - 1);
  const float tx = fx - static_cast<float>(x0);
  const float ty = fy - static_cast<float>(y0);

  auto cell = [&](int c, int r) noexcept -> float {
    return static_cast<float>(spec.custom_mask[static_cast<size_t>(r) * PubicHairSpec::kPubicMaskDim +
                                               static_cast<size_t>(c)]) / 255.0f;
  };
  const float r0 = cell(x0, y0) + (cell(x1, y0) - cell(x0, y0)) * tx;
  const float r1 = cell(x0, y1) + (cell(x1, y1) - cell(x0, y1)) * tx;
  return clamp01((r0 + (r1 - r0) * ty) * gate_u * gate_v);
}

// ================================================================================================
// Locale-Independent ASCII Number Codec & Minimal Zero-Dependency JSON Reader/Writer
// ================================================================================================

inline void append_json_float(std::string& out, float v) {
  if (!std::isfinite(v)) {
    out.append("0");
    return;
  }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::fixed << std::setprecision(5) << static_cast<double>(v);
  std::string s = oss.str();
  if (s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
  }
  if (s == "-0" || s.empty()) s = "0";
  out.append(s);
}

inline void append_json_rgb(std::string& out, const std::array<float, 3>& rgb) {
  out.push_back('[');
  append_json_float(out, rgb[0]);
  out.append(", ");
  append_json_float(out, rgb[1]);
  out.append(", ");
  append_json_float(out, rgb[2]);
  out.push_back(']');
}

template <typename T, size_t N>
inline void append_json_float_fields(
    std::string& out,
    const T& obj,
    const FloatField<T> (&fields)[N],
    std::string_view indent,
    bool& need_comma) {
  for (const auto& f : fields) {
    if (need_comma) out.append(",\n");
    out.append(indent);
    out.push_back('"');
    out.append(f.json_key);
    out.append("\": ");
    append_json_float(out, obj.*(f.ptr));
    need_comma = true;
  }
}

template <typename T, size_t N>
inline void append_json_inline_object(
    std::string& out,
    const T& obj,
    const FloatField<T> (&fields)[N]) {
  out.push_back('{');
  for (size_t i = 0u; i < N; ++i) {
    if (i > 0u) out.append(", ");
    out.push_back('"');
    out.append(fields[i].json_key);
    out.append("\": ");
    append_json_float(out, obj.*(fields[i].ptr));
  }
  out.push_back('}');
}

inline bool parse_ascii_float_strict(std::string_view sv, bool allow_leading_plus, float& out) noexcept {
  if (sv.empty()) return false;
  size_t i = 0u;
  bool neg = false;
  if (sv[i] == '-') {
    neg = true;
    ++i;
  } else if (sv[i] == '+' && allow_leading_plus) {
    ++i;
  }
  if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
  if (!allow_leading_plus && sv[i] == '0' && i + 1u < sv.size() &&
      std::isdigit(static_cast<unsigned char>(sv[i + 1u]))) {
    return false;
  }
  double val = 0.0;
  while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) {
    val = val * 10.0 + static_cast<double>(sv[i] - '0');
    ++i;
  }
  if (i < sv.size() && sv[i] == '.') {
    ++i;
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    double scale = 0.1;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) {
      val += static_cast<double>(sv[i] - '0') * scale;
      scale *= 0.1;
      ++i;
    }
  }
  if (i < sv.size() && (sv[i] == 'e' || sv[i] == 'E')) {
    ++i;
    bool exp_neg = false;
    if (i < sv.size() && (sv[i] == '-' || sv[i] == '+')) {
      exp_neg = (sv[i] == '-');
      ++i;
    }
    if (i >= sv.size() || !std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    int exp_val = 0;
    while (i < sv.size() && std::isdigit(static_cast<unsigned char>(sv[i]))) {
      if (exp_val < 1000) exp_val = exp_val * 10 + (sv[i] - '0');
      ++i;
    }
    const int signed_exp = exp_neg ? -exp_val : exp_val;
    if (signed_exp > 38 || signed_exp < -45) {
      if (val != 0.0) return false;
    } else {
      val *= std::pow(10.0, static_cast<double>(signed_exp));
    }
  }
  if (i != sv.size()) return false;
  if (neg) val = -val;
  if (!std::isfinite(val)) return false;
  const float f = static_cast<float>(val);
  if (!std::isfinite(f)) return false;
  out = f;
  return true;
}

class JsonReader {
 public:
  explicit JsonReader(std::string_view src) noexcept : sv_(src) {}

  void skip_ws() noexcept {
    while (pos_ < sv_.size() &&
           (sv_[pos_] == ' ' || sv_[pos_] == '\t' || sv_[pos_] == '\r' || sv_[pos_] == '\n')) {
      ++pos_;
    }
  }

  [[nodiscard]] bool at_end() noexcept {
    skip_ws();
    return pos_ == sv_.size();
  }

  [[nodiscard]] bool consume(char expected) noexcept {
    skip_ws();
    if (pos_ >= sv_.size() || sv_[pos_] != expected) return false;
    ++pos_;
    return true;
  }

  [[nodiscard]] bool parse_string(std::string& out) {
    skip_ws();
    if (pos_ >= sv_.size() || sv_[pos_] != '"') return false;
    ++pos_;
    out.clear();
    while (pos_ < sv_.size()) {
      const char ch = sv_[pos_++];
      if (ch == '"') return true;
      if (static_cast<unsigned char>(ch) < 0x20u) return false;
      if (ch == '\\') {
        if (pos_ >= sv_.size()) return false;
        const char esc = sv_[pos_++];
        switch (esc) {
          case '"':  out.push_back('"');  break;
          case '\\': out.push_back('\\'); break;
          case '/':  out.push_back('/');  break;
          case 'b':  out.push_back('\b'); break;
          case 'f':  out.push_back('\f'); break;
          case 'n':  out.push_back('\n'); break;
          case 'r':  out.push_back('\r'); break;
          case 't':  out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4u > sv_.size()) return false;
            unsigned int code = 0u;
            for (size_t k = 0u; k < 4u; ++k) {
              const char hc = sv_[pos_++];
              unsigned int nib = 0u;
              if (hc >= '0' && hc <= '9') nib = static_cast<unsigned int>(hc - '0');
              else if (hc >= 'a' && hc <= 'f') nib = static_cast<unsigned int>(hc - 'a' + 10);
              else if (hc >= 'A' && hc <= 'F') nib = static_cast<unsigned int>(hc - 'A' + 10);
              else return false;
              code = (code << 4u) | nib;
            }
            if (code > 0x7Fu) return false;
            out.push_back(static_cast<char>(code));
            break;
          }
          default: return false;
        }
      } else {
        out.push_back(ch);
      }
    }
    return false;
  }

  [[nodiscard]] bool parse_bool(bool& out) noexcept {
    skip_ws();
    if (sv_.substr(pos_).starts_with("true"))  { pos_ += 4u; out = true;  return true; }
    if (sv_.substr(pos_).starts_with("false")) { pos_ += 5u; out = false; return true; }
    return false;
  }

  [[nodiscard]] bool parse_float(float& out) noexcept {
    skip_ws();
    const size_t start = pos_;
    while (pos_ < sv_.size()) {
      const char c = sv_[pos_];
      if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
        ++pos_;
      } else {
        break;
      }
    }
    if (pos_ == start) return false;
    return parse_ascii_float_strict(sv_.substr(start, pos_ - start), false, out);
  }

  [[nodiscard]] bool parse_rgb(std::array<float, 3>& out) noexcept {
    if (!consume('[')) return false;
    std::array<float, 3> tmp{};
    for (size_t k = 0u; k < 3u; ++k) {
      if (k > 0u && !consume(',')) return false;
      if (!parse_float(tmp[k])) return false;
    }
    if (!consume(']')) return false;
    out = tmp;
    return true;
  }

  [[nodiscard]] bool skip_value(int depth = 0) {
    if (depth > 16) return false;
    skip_ws();
    if (pos_ >= sv_.size()) return false;
    const char c = sv_[pos_];
    if (c == '"') { std::string d; return parse_string(d); }
    if (c == 't' || c == 'f') { bool d = false; return parse_bool(d); }
    if (c == 'n') {
      if (sv_.substr(pos_).starts_with("null")) { pos_ += 4u; return true; }
      return false;
    }
    if (c == '{') {
      return parse_object([&](std::string_view) -> bool { return skip_value(depth + 1); });
    }
    if (c == '[') {
      ++pos_;
      skip_ws();
      if (pos_ < sv_.size() && sv_[pos_] == ']') { ++pos_; return true; }
      while (true) {
        if (!skip_value(depth + 1)) return false;
        skip_ws();
        if (pos_ < sv_.size() && sv_[pos_] == ',') { ++pos_; continue; }
        return consume(']');
      }
    }
    float d = 0.0f;
    return parse_float(d);
  }

  template <typename Fn>
  [[nodiscard]] bool parse_object(Fn&& on_field) {
    if (!consume('{')) return false;
    skip_ws();
    if (pos_ < sv_.size() && sv_[pos_] == '}') { ++pos_; return true; }
    std::string key;
    while (true) {
      if (!parse_string(key) || !consume(':') || !on_field(std::string_view{key})) return false;
      skip_ws();
      if (pos_ < sv_.size() && sv_[pos_] == ',') { ++pos_; continue; }
      return consume('}');
    }
  }

 private:
  std::string_view sv_;
  size_t pos_ = 0u;
};

template <typename T, size_t N>
inline bool try_parse_json_float_table(
    JsonReader& r,
    std::string_view key,
    T& obj,
    const FloatField<T> (&fields)[N],
    bool& handled) noexcept {
  for (const auto& f : fields) {
    if (key == f.json_key) {
      handled = true;
      return r.parse_float(obj.*(f.ptr));
    }
  }
  handled = false;
  return true;
}

template <typename T, size_t N>
inline bool parse_json_table_only_object(
    JsonReader& r,
    T& obj,
    const FloatField<T> (&fields)[N]) {
  return r.parse_object([&](std::string_view k) -> bool {
    bool handled = false;
    const bool ok = try_parse_json_float_table(r, k, obj, fields, handled);
    return handled ? ok : r.skip_value();
  });
}

template <typename T, size_t N>
inline bool apply_cli_float_table(
    T& obj,
    const FloatField<T> (&fields)[N],
    std::string_view subkey,
    std::string_view val) noexcept {
  for (const auto& f : fields) {
    if (subkey == f.json_key || (!f.cli_alias.empty() && subkey == f.cli_alias)) {
      float parsed = 0.0f;
      if (!parse_ascii_float_strict(val, true, parsed)) return false;
      obj.*(f.ptr) = parsed;
      return true;
    }
  }
  return false;
}

inline bool parse_cli_bool(std::string_view v, bool& out) noexcept {
  const std::string s = to_lower_slug(trim_ascii_ws(v));
  if (s == "1" || s == "true" || s == "yes" || s == "on")   { out = true;  return true; }
  if (s == "0" || s == "false" || s == "no" || s == "off")  { out = false; return true; }
  return false;
}

inline bool parse_cli_rgb(std::string_view v, std::array<float, 3>& out) noexcept {
  const std::string_view s = trim_ascii_ws(v);
  const size_t c1 = s.find(',');
  if (c1 == std::string_view::npos) return false;
  const size_t c2 = s.find(',', c1 + 1u);
  if (c2 == std::string_view::npos) return false;
  std::array<float, 3> tmp{};
  if (!parse_ascii_float_strict(trim_ascii_ws(s.substr(0u, c1)), true, tmp[0])) return false;
  if (!parse_ascii_float_strict(trim_ascii_ws(s.substr(c1 + 1u, c2 - c1 - 1u)), true, tmp[1])) return false;
  if (!parse_ascii_float_strict(trim_ascii_ws(s.substr(c2 + 1u)), true, tmp[2])) return false;
  out = tmp;
  return true;
}

}  // namespace

// ================================================================================================
// Spatial Pubic Hair Preset & Interactive Mouse-Brush Mask Engine
// ================================================================================================

void stamp_pubic_hair_preset_mask(PubicHairSpec& spec, PubicHairShapePreset preset) noexcept {
  if (preset == PubicHairShapePreset::CustomPaintedMask) {
    spec.shape_preset = PubicHairShapePreset::CustomPaintedMask;
    spec.custom_mask_active = true;
    return;
  }
  spec.shape_preset = preset;
  constexpr size_t kDim = PubicHairSpec::kPubicMaskDim;
  for (size_t row = 0u; row < kDim; ++row) {
    const float v_norm = (static_cast<float>(row) + 0.5f) / static_cast<float>(kDim);
    for (size_t col = 0u; col < kDim; ++col) {
      const float u_01 = (static_cast<float>(col) + 0.5f) / static_cast<float>(kDim);
      const float u_norm = 2.0f * u_01 - 1.0f;
      const float m = eval_pubic_preset_sdf(spec, preset, u_norm, v_norm);
      const int q = std::clamp(static_cast<int>(std::lround(m * 255.0f)), 0, 255);
      spec.custom_mask[row * kDim + col] = static_cast<uint8_t>(q);
    }
  }
  spec.custom_mask_active = true;
}

void clear_pubic_custom_mask(PubicHairSpec& spec) noexcept {
  spec.custom_mask.fill(0u);
  spec.custom_mask_active = false;
}

void apply_pubic_mask_brush_stroke(
    PubicHairSpec& spec,
    float u_01,
    float v_01,
    float radius_01,
    float strength_01,
    bool erase_mode) noexcept {
  if (!std::isfinite(u_01) || !std::isfinite(v_01) ||
      !std::isfinite(radius_01) || !std::isfinite(strength_01)) {
    return;
  }
  if (radius_01 <= 0.0f || strength_01 <= 0.0f) return;

  if (!spec.custom_mask_active) {
    stamp_pubic_hair_preset_mask(spec, spec.shape_preset);
  }

  const float cu = clamp01(u_01);
  const float cv = clamp01(v_01);
  const float r_eff = clampf(radius_01, 0.015f, 1.0f);
  const float r_cut = r_eff * 1.6f;
  const float r_cut2 = r_cut * r_cut;
  const float sigma = r_eff * 0.55f;
  const float inv_2sig2 = 0.5f / (sigma * sigma);
  const float g_cut = std::exp(-r_cut2 * inv_2sig2);
  const float inv_norm = 1.0f / std::max(1e-5f, 1.0f - g_cut);
  const float str = clamp01(strength_01);

  constexpr size_t kDim = PubicHairSpec::kPubicMaskDim;
  for (size_t row = 0u; row < kDim; ++row) {
    const float cy = (static_cast<float>(row) + 0.5f) / static_cast<float>(kDim);
    const float dy = cy - cv;
    for (size_t col = 0u; col < kDim; ++col) {
      const float cx = (static_cast<float>(col) + 0.5f) / static_cast<float>(kDim);
      const float dx = cx - cu;
      const float d2 = dx * dx + dy * dy;
      if (d2 >= r_cut2) continue;

      const float falloff = clamp01((std::exp(-d2 * inv_2sig2) - g_cut) * inv_norm);
      const float alpha = str * falloff;
      const size_t idx = row * kDim + col;
      const float cur = static_cast<float>(spec.custom_mask[idx]) / 255.0f;
      const float next = erase_mode ? (cur * (1.0f - alpha)) : (cur + (1.0f - cur) * alpha);
      spec.custom_mask[idx] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(next * 255.0f)), 0, 255));
    }
  }

  spec.custom_mask_active = true;
  spec.shape_preset = PubicHairShapePreset::CustomPaintedMask;
}

float sample_pubic_hair_mask(const PubicHairSpec& spec, float u_norm, float v_norm) noexcept {
  if (!std::isfinite(u_norm) || !std::isfinite(v_norm)) return 0.0f;
  const float u_eval = u_norm - spec.center_offset_x_mm / PubicHairSpec::kPubicHalfSpanXMm;
  const float v_eval = v_norm - spec.vertical_offset_mm / PubicHairSpec::kPubicSpanYMm;
  if (spec.custom_mask_active || spec.shape_preset == PubicHairShapePreset::CustomPaintedMask) {
    return sample_custom_mask_bilinear(spec, u_eval, v_eval);
  }
  return eval_pubic_preset_sdf(spec, spec.shape_preset, u_eval, v_eval);
}

float sample_pubic_hair_effective_density(
    const PubicHairSpec& spec,
    float u_norm,
    float v_norm) noexcept {
  if (is_censored_edition()) return 0.0f;
  if (!std::isfinite(spec.density_01) || !std::isfinite(spec.abundance_01) || !std::isfinite(spec.length_mm)) {
    return 0.0f;
  }
  if (spec.density_01 <= 0.0f || spec.abundance_01 <= 0.0f || spec.length_mm <= 0.0f) return 0.0f;
  const float mask = sample_pubic_hair_mask(spec, u_norm, v_norm);
  return clamp01(mask * clamp01(spec.density_01) * (0.25f + 0.75f * clamp01(spec.abundance_01)));
}

float resolve_pubic_hair_graying_01(const PubicHairSpec& spec, const HumanGenotype& gt) noexcept {
  if (std::isfinite(spec.graying_01) && spec.graying_01 >= 0.0f) return clamp01(spec.graying_01);
  const GenotypePhenotype ph = evaluate_human_genotype(gt);
  const float age = clampf(static_cast<float>(gt.age_years), 18.0f, 95.0f);
  const float ger_pub = smoothstep01(58.0f, 90.0f, age);
  return clamp01(std::max(ph.hair_graying_fraction_01 * 0.85f, 0.94f * ger_pub));
}

float resolve_effective_axillary_length_mm(const AxillaryHairSpec& ax) noexcept {
  float len = std::max(0.0f, ax.length_mm);
  if (ax.trim_length_mm >= 0.0f) len = std::min(len, ax.trim_length_mm);
  return std::max(0.0f, len * (1.0f - clamp01(ax.shaved_01)));
}

// ================================================================================================
// Physiological Adult Defaults, Validation & Compile-Time Edition Enforcement
// ================================================================================================

AppearanceControlsSpec make_default_appearance_controls(
    const BodyGenome& genome,
    const HumanGenotype& gt) noexcept {
  AppearanceControlsSpec out{};

  const float age = clampf(static_cast<float>(genome.age_years),
                           static_cast<float>(kMinAdultAgeYears),
                           static_cast<float>(kMaxAdultAgeYears));
  const bool is_male = (genome.sex == BiologicalSex::Male);

  HumanGenotype gt_sync = gt;
  gt_sync.age_years = static_cast<double>(age);
  gt_sync.sex = genome.sex;
  const GenotypePhenotype pheno = evaluate_human_genotype(gt_sync);

  const float ger_mid = smoothstep01(50.0f, 90.0f, age);
  const float ger_late = smoothstep01(60.0f, 90.0f, age);
  const float mid_adult = smoothstep01(22.0f, 45.0f, age);
  const float body_fat = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.04f, 0.65f);
  const float parity = clampf(static_cast<float>(genome.physiology.parity_count), 0.0f, 8.0f);
  const float edar = static_cast<float>(gt.snps.rs3827760_edar_g);

  float ancestry_mul = 1.0f;
  switch (gt.ancestry) {
    case AncestryCluster::SouthernMediterranean:
    case AncestryCluster::NorthAfricanMiddleEastern:
    case AncestryCluster::SouthAsian:
      ancestry_mul = 1.24f;
      break;
    case AncestryCluster::EastAsian:
    case AncestryCluster::SoutheastAsian:
    case AncestryCluster::IndigenousAmericas:
    case AncestryCluster::IndigenousCircumpolar:
      ancestry_mul = 0.56f;
      break;
    case AncestryCluster::SubSaharanAfrican:
      ancestry_mul = 0.78f;
      break;
    default:
      ancestry_mul = 1.0f;
      break;
  }
  ancestry_mul *= (1.0f - 0.14f * edar);

  // 1. Pubic Hair (FULL edition active; neutralized below in BS_EDITION_CENSORED)
  {
    auto& p = out.pubic_hair;
    const float pub_inv = 1.0f - (is_male ? 0.48f : 0.76f) * ger_late;
    p.shape_preset = (ger_late >= 0.55f)
                         ? PubicHairShapePreset::SparseSenescent
                         : (is_male ? PubicHairShapePreset::FullNaturalExtended
                                    : PubicHairShapePreset::NaturalTriangle);
    p.density_01 = clamp01((is_male ? 0.84f : 0.72f) * pub_inv * clampf(0.85f + 0.15f * ancestry_mul, 0.70f, 1.15f));
    p.abundance_01 = clamp01((is_male ? 0.80f : 0.68f) * pub_inv);
    p.coarseness_um = clampf(
        (is_male ? 98.0f : 89.0f) + 0.35f * (pheno.hair_shaft_diameter_um - 72.0f) - 18.0f * ger_late,
        50.0f, 140.0f);
    const float base_curl = (gt.ancestry == AncestryCluster::SubSaharanAfrican)
                                ? 0.88f
                                : ((edar >= 2.0f) ? 0.50f : 0.66f);
    p.curl_tightness_01 = clamp01(base_curl - 0.10f * ger_late);
    p.length_mm = clampf((is_male ? 39.0f : 34.0f) * (1.0f - 0.28f * ger_late), 0.0f, 75.0f);
    p.superior_extent_01 = clamp01((is_male ? 0.78f : 0.54f) * (1.0f - 0.42f * ger_late));
    p.lateral_width_01 = clamp01((is_male ? 0.70f : 0.54f) * (1.0f - 0.38f * ger_late));
    p.labial_inferior_extent_01 = clamp01((is_male ? 0.68f : 0.62f) * (1.0f - 0.32f * ger_late));
    p.center_offset_x_mm = 0.0f;
    p.vertical_offset_mm = 0.0f;
    p.graying_01 = clamp01(std::max(pheno.hair_graying_fraction_01 * 0.85f, 0.94f * ger_late));
    p.melanin_shift = clampf((0.45f - pheno.hair_eumelanin_01) * 0.45f, 0.0f, 0.22f);
    p.edge_feathering_01 = clamp01((is_male ? 0.80f : 0.65f) + 0.15f * ger_late);
    p.inguinal_thigh_spread_01 = clamp01((is_male ? 0.58f : 0.24f) * pub_inv * clampf(ancestry_mul, 0.55f, 1.30f));
    p.perianal_posterior_extent_01 = clamp01((is_male ? 0.62f : 0.30f) * pub_inv * clampf(ancestry_mul, 0.55f, 1.25f));
    p.stubble_regrowth_01 = 0.0f;
    p.custom_mask.fill(0u);
    p.custom_mask_active = false;
  }

  // 2. Regional Body Hair
  {
    auto& b = out.body_hair;
    const float ax_inv = 1.0f - (is_male ? 0.52f : 0.84f) * ger_late;
    b.axillary = {
        clamp01((is_male ? 0.78f : 0.52f) * ax_inv * clampf(ancestry_mul, 0.60f, 1.20f)),
        clampf((is_male ? 32.0f : 19.0f) * (1.0f - 0.42f * ger_late), 0.0f, 65.0f),
        clampf((is_male ? 92.0f : 76.0f) - 14.0f * ger_late, 35.0f, 135.0f),
        clamp01((is_male ? 0.78f : 0.58f) * (1.0f - 0.62f * ger_late)),
        0.0f,
        -1.0f,
    };
    const float limb_inv = 1.0f - 0.42f * ger_late;
    b.forearms_hands = {
        clamp01((is_male ? 0.58f : 0.20f) * ancestry_mul * limb_inv),
        clampf((is_male ? 18.0f : 8.5f) * (1.0f - 0.22f * ger_late), 0.0f, 60.0f),
        clampf((is_male ? 74.0f : 48.0f) - 8.0f * ger_late, 25.0f, 130.0f),
        clamp01((is_male ? 0.75f : 0.48f) * (1.0f - 0.25f * ger_late)),
    };
    b.lower_legs_thighs = {
        clamp01((is_male ? 0.68f : 0.28f) * ancestry_mul * limb_inv),
        clampf((is_male ? 22.0f : 11.0f) * (1.0f - 0.25f * ger_late), 0.0f, 60.0f),
        clampf((is_male ? 82.0f : 56.0f) - 10.0f * ger_late, 25.0f, 130.0f),
        clamp01((is_male ? 0.82f : 0.56f) * (1.0f - 0.30f * ger_late)),
    };
    b.chest_abdomen = {
        clamp01((is_male ? (0.42f + 0.14f * mid_adult) : 0.04f) * ancestry_mul * (1.0f - 0.35f * ger_late)),
        clampf((is_male ? 22.0f : 4.0f) * (1.0f - 0.20f * ger_late), 0.0f, 60.0f),
        clampf(is_male ? 82.0f : 38.0f, 25.0f, 130.0f),
        clamp01((is_male ? (0.55f + 0.15f * mid_adult) : 0.12f) * clampf(ancestry_mul, 0.45f, 1.25f)),
    };
    b.back_lumbar = {
        clamp01((is_male ? (0.14f + 0.12f * mid_adult) : 0.03f) * ancestry_mul * (1.0f - 0.25f * ger_late)),
        clampf(is_male ? 12.0f : 3.5f, 0.0f, 60.0f),
        clampf(is_male ? 66.0f : 34.0f, 25.0f, 130.0f),
        clamp01((is_male ? (0.28f + 0.14f * mid_adult) : 0.10f) * clampf(ancestry_mul, 0.45f, 1.25f)),
    };
    b.eyebrows = {
        clamp01((is_male ? 0.66f : 0.48f) * (1.0f - 0.28f * ger_late)),
        clamp01((is_male ? 0.34f : 0.56f) - 0.08f * ger_mid),
        clamp01((is_male ? 0.78f : 0.72f) * (1.0f - 0.36f * ger_late)),
        clamp01((is_male ? 0.24f : 0.10f) * clampf(ancestry_mul, 0.6f, 1.3f)),
        clamp01(0.72f - 0.38f * ger_late),
    };
    const float lash_ref = clampf(static_cast<float>(genome.eyelash_length_mm), 5.0f, 14.0f);
    b.eyelashes = {
        clampf(lash_ref * (1.0f - 0.18f * ger_late), 3.0f, 18.0f),
        clampf(lash_ref * 0.54f * (1.0f - 0.20f * ger_late), 1.5f, 11.0f),
        clamp01((is_male ? 0.42f : 0.58f) - 0.12f * ger_late),
        clamp01((is_male ? 0.68f : 0.74f) * (1.0f - 0.28f * ger_late)),
    };
    b.facial_vellus_01 = clamp01((is_male ? 0.18f : 0.38f) + 0.10f * ger_late);
  }

  // 3. Scalp Hair
  {
    auto& s = out.scalp_hair;
    s.length_cm = is_male ? clampf(11.0f - 3.5f * ger_mid, 2.0f, 90.0f)
                          : clampf(36.0f - 14.0f * ger_late, 8.0f, 90.0f);
    const float thin = is_male ? (0.48f * smoothstep01(34.0f, 82.0f, age)) : (0.34f * ger_late);
    s.density_01 = clamp01(0.80f - thin);
    s.coarseness_um = clampf(pheno.hair_shaft_diameter_um * (1.0f - 0.15f * ger_late), 45.0f, 115.0f);
    s.curl_class = pheno.hair_curl;
    const float curl_idx = static_cast<float>(static_cast<uint8_t>(pheno.hair_curl)) / 11.0f;
    s.wave_amplitude_01 = clamp01(0.10f + 0.85f * curl_idx);
    s.volume_loft_01 = clamp01(0.52f + 0.22f * curl_idx - 0.24f * ger_late);
    s.part_position = is_male ? 0.32f : 0.08f;
    if (is_male && age >= 40.0f) {
      s.hairline_shape = HairlineShape::RecededM;
      s.hairline_height_mm = clampf(2.0f + 14.0f * smoothstep01(40.0f, 80.0f, age), -15.0f, 20.0f);
    } else {
      s.hairline_shape = is_male ? HairlineShape::Straight : HairlineShape::Oval;
      s.hairline_height_mm = clampf(3.0f * ger_mid, -15.0f, 20.0f);
    }
    s.frizz_flyaways_01 = clamp01(0.14f + 0.16f * curl_idx + 0.14f * ger_late);
    s.tip_sun_bleach_01 = clamp01(gt.markings.uv_tan_01 * (1.0f - 0.65f * pheno.hair_eumelanin_01));
    s.dye_blend_01 = 0.0f;
    s.dye_rgb = {0.25f, 0.16f, 0.10f};
    s.graying_override_01 = -1.0f;
    s.crown_thinning_01 = clamp01(is_male ? (0.58f * smoothstep01(38.0f, 84.0f, age)) : (0.28f * ger_late));
  }

  // 4. Skin Micro-Appearance
  {
    auto& sk = out.skin_micro;
    sk.freckle_density_01 = clamp01(pheno.freckle_density_01);
    sk.freckle_spread_body_01 = clamp01(pheno.freckle_density_01 * 0.72f);
    sk.mole_nevus_density_01 = clamp01(0.12f + 0.14f * (1.0f - pheno.constitutive_eumelanin_01) + 0.10f * mid_adult);
    sk.vein_visibility_01 = clamp01(0.14f + 0.24f * (1.0f - pheno.effective_eumelanin_01 * 2.0f) + 0.34f * ger_mid);
    sk.skin_oiliness_sheen_01 = clamp01((is_male ? 0.36f : 0.28f) * (1.0f - 0.65f * ger_mid));
    sk.stretch_marks_01 = clamp01(0.03f + 0.16f * clamp01(parity / 3.0f) + 0.25f * smoothstep01(0.26f, 0.48f, body_fat));
    sk.cellulite_01 = clamp01((is_male ? 0.03f : 0.16f) * (0.65f + 0.85f * smoothstep01(0.18f, 0.40f, body_fat)) *
                              (0.80f + 0.45f * ger_mid));
    sk.tan_intensity_01 = clamp01(gt.markings.uv_tan_01);
    sk.wrinkle_depth_scale = clampf(0.55f + 1.15f * smoothstep01(25.0f, 88.0f, age), 0.2f, 2.0f);
    sk.pore_size_scale = clampf((is_male ? 1.06f : 0.90f) + 0.24f * ger_mid, 0.5f, 1.8f);
    sk.scar_intensity_01 = clamp01(std::max(gt.markings.eyebrow_scar_01, gt.markings.cheek_burn_scar_01));
    sk.melanin_offset = 0.0f;
    sk.photoaging_elastosis_01 = clamp01(0.75f * ger_mid * (0.45f + 0.55f * gt.markings.uv_tan_01));
    sk.sebum_tzone_bias_01 = clamp01((is_male ? 0.56f : 0.48f) - 0.18f * ger_mid);
  }

  // 5. Nails
  out.nails = {is_male ? 1.2f : 2.6f, 1.0f, is_male ? NailShape::Natural : NailShape::Oval, 0.0f, {0.78f, 0.22f, 0.28f}};

  // 6. Mammary Detail (FULL edition active; neutralized below in BS_EDITION_CENSORED)
  {
    auto& m = out.mammary_detail;
    const float skin_pig = clamp01(pheno.effective_eumelanin_01 * 2.1f);
    if (is_male) {
      m = {25.0f, clamp01(0.24f + 0.55f * skin_pig), 7.5f, 3.2f, 0.08f};
    } else {
      m = {
          clampf(38.0f + 4.5f * clamp01(parity / 3.0f), 18.0f, 68.0f),
          clamp01(0.28f + 0.52f * skin_pig + 0.14f * clamp01(parity / 2.0f) - 0.12f * ger_late),
          clampf(11.0f + 1.5f * clamp01(parity / 3.0f), 6.0f, 18.0f),
          clampf(6.8f - 1.8f * ger_late, 2.0f, 16.0f),
          clamp01(0.32f + 0.18f * clamp01(parity / 2.0f) - 0.18f * ger_late),
      };
    }
  }

  // 7. Face & Surface Micro-Sculpt
  {
    const bool east_se_asian =
        (gt.ancestry == AncestryCluster::EastAsian || gt.ancestry == AncestryCluster::SoutheastAsian);
    out.face_micro = {
        clampf((is_male ? 1.0f : 3.0f) - 2.4f * ger_mid, -8.0f, 10.0f),
        clamp01((east_se_asian ? 0.25f : 0.58f) + 0.16f * ger_mid),
        clamp01((is_male ? 0.44f : 0.54f) * (1.0f - 0.34f * ger_mid)),
        clamp01((is_male ? 0.48f : 0.58f) * (1.0f - 0.28f * ger_mid)),
        clampf(1.0f + 0.12f * smoothstep01(30.0f, 90.0f, age), 0.75f, 1.30f),
        0.0f,
        0.30f,
        clamp01(0.50f + 0.08f * clampf(-gt.polygenic_adiposity_z * 0.5f, -0.5f, 0.5f)),
        clampf(is_male ? 1.06f : 0.96f, 0.75f, 1.25f),
        is_male ? 2.0f : 0.0f,
        0.0f,
        clamp01(0.75f - body_fat * 1.45f),
        clamp01(0.35f + body_fat * 1.15f),
    };
  }

  enforce_edition_appearance_controls(out);
  return out;
}

std::string_view validate_appearance_controls(const AppearanceControlsSpec& spec) noexcept {
  if (static_cast<uint8_t>(spec.pubic_hair.shape_preset) >
      static_cast<uint8_t>(PubicHairShapePreset::CustomPaintedMask)) {
    return "Rejected: pubic_hair.shape_preset is out of enum bounds.";
  }
  if (!validate_float_table(spec.pubic_hair, kPubicFloatFields)) {
    return "Rejected: pubic_hair parameter out of physiological bounds or non-finite.";
  }
  if (!validate_float_table(spec.body_hair.axillary, kAxillaryFloatFields)) {
    return "Rejected: body_hair.axillary parameter out of bounds or non-finite.";
  }
  if (!validate_float_table(spec.body_hair.forearms_hands, kZoneFloatFields) ||
      !validate_float_table(spec.body_hair.lower_legs_thighs, kZoneFloatFields) ||
      !validate_float_table(spec.body_hair.chest_abdomen, kZoneFloatFields) ||
      !validate_float_table(spec.body_hair.back_lumbar, kZoneFloatFields)) {
    return "Rejected: regional body_hair zone parameter out of bounds or non-finite.";
  }
  if (!validate_float_table(spec.body_hair.eyebrows, kEyebrowFloatFields)) {
    return "Rejected: body_hair.eyebrows parameter out of [0.0, 1.0] or non-finite.";
  }
  if (!validate_float_table(spec.body_hair.eyelashes, kEyelashFloatFields)) {
    return "Rejected: body_hair.eyelashes parameter out of bounds or non-finite.";
  }
  if (!in_range(spec.body_hair.facial_vellus_01, 0.0f, 1.0f)) {
    return "Rejected: body_hair.facial_vellus_01 must be finite within [0.0, 1.0].";
  }
  if (static_cast<uint8_t>(spec.scalp_hair.curl_class) > static_cast<uint8_t>(HairCurlClass::Type4C) ||
      static_cast<uint8_t>(spec.scalp_hair.hairline_shape) > static_cast<uint8_t>(HairlineShape::RecededM) ||
      !validate_float_table(spec.scalp_hair, kScalpFloatFields) ||
      !validate_rgb01(spec.scalp_hair.dye_rgb)) {
    return "Rejected: scalp_hair appearance parameter out of bounds or non-finite.";
  }
  if (!validate_float_table(spec.skin_micro, kSkinFloatFields)) {
    return "Rejected: skin_micro appearance parameter out of bounds or non-finite.";
  }
  if (static_cast<uint8_t>(spec.nails.nail_shape) > static_cast<uint8_t>(NailShape::Almond) ||
      !validate_float_table(spec.nails, kNailFloatFields) ||
      !validate_rgb01(spec.nails.polish_rgb)) {
    return "Rejected: nails appearance parameter out of bounds or non-finite.";
  }
  if (!validate_float_table(spec.mammary_detail, kMammaryFloatFields)) {
    return "Rejected: mammary_detail parameter out of bounds or non-finite.";
  }
  if (!validate_float_table(spec.face_micro, kFaceFloatFields)) {
    return "Rejected: face_micro parameter out of bounds or non-finite.";
  }
  return {};
}

void clamp_appearance_controls(AppearanceControlsSpec& spec) noexcept {
  const AppearanceControlsSpec def{};
  if (static_cast<uint8_t>(spec.pubic_hair.shape_preset) > static_cast<uint8_t>(PubicHairShapePreset::CustomPaintedMask)) {
    spec.pubic_hair.shape_preset = PubicHairShapePreset::NaturalTriangle;
  }
  clamp_float_table(spec.pubic_hair, def.pubic_hair, kPubicFloatFields);
  clamp_float_table(spec.body_hair.axillary, def.body_hair.axillary, kAxillaryFloatFields);
  clamp_float_table(spec.body_hair.forearms_hands, def.body_hair.forearms_hands, kZoneFloatFields);
  clamp_float_table(spec.body_hair.lower_legs_thighs, def.body_hair.lower_legs_thighs, kZoneFloatFields);
  clamp_float_table(spec.body_hair.chest_abdomen, def.body_hair.chest_abdomen, kZoneFloatFields);
  clamp_float_table(spec.body_hair.back_lumbar, def.body_hair.back_lumbar, kZoneFloatFields);
  clamp_float_table(spec.body_hair.eyebrows, def.body_hair.eyebrows, kEyebrowFloatFields);
  clamp_float_table(spec.body_hair.eyelashes, def.body_hair.eyelashes, kEyelashFloatFields);
  spec.body_hair.facial_vellus_01 = std::isfinite(spec.body_hair.facial_vellus_01) ? clamp01(spec.body_hair.facial_vellus_01) : def.body_hair.facial_vellus_01;
  if (static_cast<uint8_t>(spec.scalp_hair.curl_class) > static_cast<uint8_t>(HairCurlClass::Type4C)) spec.scalp_hair.curl_class = HairCurlClass::Type1B;
  if (static_cast<uint8_t>(spec.scalp_hair.hairline_shape) > static_cast<uint8_t>(HairlineShape::RecededM)) spec.scalp_hair.hairline_shape = HairlineShape::Oval;
  clamp_float_table(spec.scalp_hair, def.scalp_hair, kScalpFloatFields);
  clamp_rgb01(spec.scalp_hair.dye_rgb, def.scalp_hair.dye_rgb);
  clamp_float_table(spec.skin_micro, def.skin_micro, kSkinFloatFields);
  if (static_cast<uint8_t>(spec.nails.nail_shape) > static_cast<uint8_t>(NailShape::Almond)) spec.nails.nail_shape = NailShape::Natural;
  clamp_float_table(spec.nails, def.nails, kNailFloatFields);
  clamp_rgb01(spec.nails.polish_rgb, def.nails.polish_rgb);
  clamp_float_table(spec.mammary_detail, def.mammary_detail, kMammaryFloatFields);
  clamp_float_table(spec.face_micro, def.face_micro, kFaceFloatFields);
  enforce_edition_appearance_controls(spec);
}

void enforce_edition_appearance_controls(AppearanceControlsSpec& spec) noexcept {
  if (is_censored_edition()) {
    auto& p = spec.pubic_hair;
    p.shape_preset = PubicHairShapePreset::BareShaved;
    p.density_01 = 0.0f; p.abundance_01 = 0.0f; p.length_mm = 0.0f;
    p.superior_extent_01 = 0.0f; p.lateral_width_01 = 0.0f; p.labial_inferior_extent_01 = 0.0f;
    p.center_offset_x_mm = 0.0f; p.vertical_offset_mm = 0.0f;
    p.graying_01 = -1.0f; p.melanin_shift = 0.0f;
    p.edge_feathering_01 = 0.0f; p.inguinal_thigh_spread_01 = 0.0f;
    p.perianal_posterior_extent_01 = 0.0f; p.stubble_regrowth_01 = 0.0f;
    p.custom_mask.fill(0u);
    p.custom_mask_active = false;

    spec.mammary_detail = {34.0f, 0.0f, 10.0f, 2.0f, 0.0f};
  }
}

bool is_edition_compliant_appearance_controls(const AppearanceControlsSpec& spec) noexcept {
  if (is_full_edition()) return true;
  const auto& p = spec.pubic_hair;
  if (p.shape_preset != PubicHairShapePreset::BareShaved ||
      p.density_01 != 0.0f || p.abundance_01 != 0.0f || p.length_mm != 0.0f || p.custom_mask_active) {
    return false;
  }
  for (uint8_t cell : p.custom_mask) {
    if (cell != 0u) return false;
  }
  const auto& m = spec.mammary_detail;
  return m.areola_pigment_01 == 0.0f && m.montgomery_tubercles_01 == 0.0f && m.nipple_projection_mm <= 2.001f;
}

// ================================================================================================
// Enum Slug Converters & Hex Codec
// ================================================================================================

std::string_view pubic_hair_preset_name(PubicHairShapePreset preset) noexcept {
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

bool parse_pubic_hair_preset(std::string_view slug, PubicHairShapePreset& out) noexcept {
  const std::string s = to_lower_slug(trim_ascii_ws(slug));
  if (s == "natural_triangle" || s == "natural" || s == "triangle")          { out = PubicHairShapePreset::NaturalTriangle; return true; }
  if (s == "full_natural_extended" || s == "full_natural" || s == "extended" || s == "diamond") { out = PubicHairShapePreset::FullNaturalExtended; return true; }
  if (s == "trimmed_neat" || s == "trimmed" || s == "neat")                  { out = PubicHairShapePreset::TrimmedNeat; return true; }
  if (s == "landing_strip" || s == "strip")                                  { out = PubicHairShapePreset::LandingStrip; return true; }
  if (s == "inverted_triangle" || s == "bikini_v")                           { out = PubicHairShapePreset::InvertedTriangle; return true; }
  if (s == "brazilian_minimal" || s == "brazilian" || s == "minimal")        { out = PubicHairShapePreset::BrazilianMinimal; return true; }
  if (s == "bare_shaved" || s == "bare" || s == "shaved" || s == "none")     { out = PubicHairShapePreset::BareShaved; return true; }
  if (s == "sparse_senescent" || s == "senescent" || s == "sparse")          { out = PubicHairShapePreset::SparseSenescent; return true; }
  if (s == "custom_painted_mask" || s == "custom" || s == "custom_mask")     { out = PubicHairShapePreset::CustomPaintedMask; return true; }
  return false;
}

std::string_view hairline_shape_name(HairlineShape shape) noexcept {
  switch (shape) {
    case HairlineShape::Oval:       return "oval";
    case HairlineShape::Straight:   return "straight";
    case HairlineShape::WidowsPeak: return "widows_peak";
    case HairlineShape::RecededM:   return "receded_m";
  }
  return "oval";
}

bool parse_hairline_shape(std::string_view slug, HairlineShape& out) noexcept {
  const std::string s = to_lower_slug(trim_ascii_ws(slug));
  if (s == "oval")                                            { out = HairlineShape::Oval; return true; }
  if (s == "straight")                                        { out = HairlineShape::Straight; return true; }
  if (s == "widows_peak" || s == "widowspeak")                { out = HairlineShape::WidowsPeak; return true; }
  if (s == "receded_m" || s == "receded" || s == "m_shaped")  { out = HairlineShape::RecededM; return true; }
  return false;
}

std::string_view nail_shape_name(NailShape shape) noexcept {
  switch (shape) {
    case NailShape::Natural: return "natural";
    case NailShape::Square:  return "square";
    case NailShape::Oval:    return "oval";
    case NailShape::Almond:  return "almond";
  }
  return "natural";
}

bool parse_nail_shape(std::string_view slug, NailShape& out) noexcept {
  const std::string s = to_lower_slug(trim_ascii_ws(slug));
  if (s == "natural") { out = NailShape::Natural; return true; }
  if (s == "square")  { out = NailShape::Square; return true; }
  if (s == "oval")    { out = NailShape::Oval; return true; }
  if (s == "almond")  { out = NailShape::Almond; return true; }
  return false;
}

std::string_view hair_curl_class_name(HairCurlClass curl) noexcept {
  static constexpr std::string_view kNames[12] = {
      "1a", "1b", "1c", "2a", "2b", "2c", "3a", "3b", "3c", "4a", "4b", "4c",
  };
  const uint8_t idx = static_cast<uint8_t>(curl);
  return (idx < 12u) ? kNames[idx] : "1b";
}

bool parse_hair_curl_class(std::string_view slug, HairCurlClass& out) noexcept {
  std::string s = to_lower_slug(trim_ascii_ws(slug));
  if (s.starts_with("type_")) s.erase(0u, 5u);
  else if (s.starts_with("type")) s.erase(0u, 4u);
  if (s.size() != 2u || s[0] < '1' || s[0] > '4' || s[1] < 'a' || s[1] > 'c') return false;
  const uint8_t idx = static_cast<uint8_t>((s[0] - '1') * 3 + (s[1] - 'a'));
  out = static_cast<HairCurlClass>(idx);
  return true;
}

std::string encode_pubic_mask_hex(
    const std::array<uint8_t, PubicHairSpec::kPubicMaskCellCount>& mask) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(PubicHairSpec::kPubicMaskCellCount * 2u, '0');
  for (size_t i = 0u; i < PubicHairSpec::kPubicMaskCellCount; ++i) {
    out[i * 2u] = kHex[(mask[i] >> 4u) & 0x0Fu];
    out[i * 2u + 1u] = kHex[mask[i] & 0x0Fu];
  }
  return out;
}

bool decode_pubic_mask_hex(
    std::string_view hex,
    std::array<uint8_t, PubicHairSpec::kPubicMaskCellCount>& out_mask) noexcept {
  if (hex.size() != PubicHairSpec::kPubicMaskCellCount * 2u) return false;
  auto nib = [](char c, uint8_t& v) noexcept -> bool {
    if (c >= '0' && c <= '9') { v = static_cast<uint8_t>(c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { v = static_cast<uint8_t>(c - 'a' + 10); return true; }
    if (c >= 'A' && c <= 'F') { v = static_cast<uint8_t>(c - 'A' + 10); return true; }
    return false;
  };
  std::array<uint8_t, PubicHairSpec::kPubicMaskCellCount> tmp{};
  for (size_t i = 0u; i < PubicHairSpec::kPubicMaskCellCount; ++i) {
    uint8_t hi = 0u, lo = 0u;
    if (!nib(hex[i * 2u], hi) || !nib(hex[i * 2u + 1u], lo)) return false;
    tmp[i] = static_cast<uint8_t>((hi << 4u) | lo);
  }
  out_mask = tmp;
  return true;
}

// ================================================================================================
// Zero-Dependency JSON Serialization & Parsing
// ================================================================================================

std::string serialize_appearance_controls_json(const AppearanceControlsSpec& spec) {
  std::string out;
  out.reserve(2800u);

  out.append("{\n  \"pubic_hair\": {\n    \"shape_preset\": \"");
  out.append(pubic_hair_preset_name(spec.pubic_hair.shape_preset));
  out.push_back('"');
  bool comma = true;
  append_json_float_fields(out, spec.pubic_hair, kPubicFloatFields, "    ", comma);
  out.append(",\n    \"custom_mask_active\": ");
  out.append(spec.pubic_hair.custom_mask_active ? "true" : "false");
  out.append(",\n    \"custom_mask_hex\": \"");
  out.append(encode_pubic_mask_hex(spec.pubic_hair.custom_mask));
  out.append("\"\n  },\n");

  const auto& b = spec.body_hair;
  out.append("  \"body_hair\": {\n");
  out.append("    \"axillary\": ");         append_json_inline_object(out, b.axillary, kAxillaryFloatFields); out.append(",\n");
  out.append("    \"forearms_hands\": ");   append_json_inline_object(out, b.forearms_hands, kZoneFloatFields); out.append(",\n");
  out.append("    \"lower_legs_thighs\": ");append_json_inline_object(out, b.lower_legs_thighs, kZoneFloatFields); out.append(",\n");
  out.append("    \"chest_abdomen\": ");    append_json_inline_object(out, b.chest_abdomen, kZoneFloatFields); out.append(",\n");
  out.append("    \"back_lumbar\": ");      append_json_inline_object(out, b.back_lumbar, kZoneFloatFields); out.append(",\n");
  out.append("    \"eyebrows\": ");         append_json_inline_object(out, b.eyebrows, kEyebrowFloatFields); out.append(",\n");
  out.append("    \"eyelashes\": ");        append_json_inline_object(out, b.eyelashes, kEyelashFloatFields); out.append(",\n");
  out.append("    \"facial_vellus_01\": "); append_json_float(out, b.facial_vellus_01); out.append("\n  },\n");

  out.append("  \"scalp_hair\": {\n    \"curl_class\": \"");
  out.append(hair_curl_class_name(spec.scalp_hair.curl_class));
  out.append("\",\n    \"hairline_shape\": \"");
  out.append(hairline_shape_name(spec.scalp_hair.hairline_shape));
  out.push_back('"');
  comma = true;
  append_json_float_fields(out, spec.scalp_hair, kScalpFloatFields, "    ", comma);
  out.append(",\n    \"dye_rgb\": ");
  append_json_rgb(out, spec.scalp_hair.dye_rgb);
  out.append("\n  },\n");

  out.append("  \"skin_micro\": {\n");
  comma = false;
  append_json_float_fields(out, spec.skin_micro, kSkinFloatFields, "    ", comma);
  out.append("\n  },\n");

  out.append("  \"nails\": {\n    \"nail_shape\": \"");
  out.append(nail_shape_name(spec.nails.nail_shape));
  out.push_back('"');
  comma = true;
  append_json_float_fields(out, spec.nails, kNailFloatFields, "    ", comma);
  out.append(",\n    \"polish_rgb\": ");
  append_json_rgb(out, spec.nails.polish_rgb);
  out.append("\n  },\n");

  out.append("  \"mammary_detail\": {\n");
  comma = false;
  append_json_float_fields(out, spec.mammary_detail, kMammaryFloatFields, "    ", comma);
  out.append("\n  },\n");

  out.append("  \"face_micro\": {\n");
  comma = false;
  append_json_float_fields(out, spec.face_micro, kFaceFloatFields, "    ", comma);
  out.append("\n  }\n}\n");
  return out;
}

bool parse_appearance_controls_json(std::string_view json, AppearanceControlsSpec& out) {
  AppearanceControlsSpec tmp = out;
  JsonReader r(json);
  std::string sv;

  const bool ok = r.parse_object([&](std::string_view section) -> bool {
    if (section == "pubic_hair") {
      auto& p = tmp.pubic_hair;
      return r.parse_object([&](std::string_view k) -> bool {
        if (k == "shape_preset") return r.parse_string(sv) && parse_pubic_hair_preset(sv, p.shape_preset);
        if (k == "custom_mask_active") return r.parse_bool(p.custom_mask_active);
        if (k == "custom_mask_hex") return r.parse_string(sv) && decode_pubic_mask_hex(sv, p.custom_mask);
        bool handled = false;
        const bool res = try_parse_json_float_table(r, k, p, kPubicFloatFields, handled);
        return handled ? res : r.skip_value();
      });
    }
    if (section == "body_hair") {
      auto& b = tmp.body_hair;
      return r.parse_object([&](std::string_view k) -> bool {
        if (k == "axillary")          return parse_json_table_only_object(r, b.axillary, kAxillaryFloatFields);
        if (k == "forearms_hands")    return parse_json_table_only_object(r, b.forearms_hands, kZoneFloatFields);
        if (k == "lower_legs_thighs") return parse_json_table_only_object(r, b.lower_legs_thighs, kZoneFloatFields);
        if (k == "chest_abdomen")     return parse_json_table_only_object(r, b.chest_abdomen, kZoneFloatFields);
        if (k == "back_lumbar")       return parse_json_table_only_object(r, b.back_lumbar, kZoneFloatFields);
        if (k == "eyebrows")          return parse_json_table_only_object(r, b.eyebrows, kEyebrowFloatFields);
        if (k == "eyelashes")         return parse_json_table_only_object(r, b.eyelashes, kEyelashFloatFields);
        if (k == "facial_vellus_01")  return r.parse_float(b.facial_vellus_01);
        return r.skip_value();
      });
    }
    if (section == "scalp_hair") {
      auto& s = tmp.scalp_hair;
      return r.parse_object([&](std::string_view k) -> bool {
        if (k == "curl_class")     return r.parse_string(sv) && parse_hair_curl_class(sv, s.curl_class);
        if (k == "hairline_shape") return r.parse_string(sv) && parse_hairline_shape(sv, s.hairline_shape);
        if (k == "dye_rgb")        return r.parse_rgb(s.dye_rgb);
        bool handled = false;
        const bool res = try_parse_json_float_table(r, k, s, kScalpFloatFields, handled);
        return handled ? res : r.skip_value();
      });
    }
    if (section == "skin_micro")     return parse_json_table_only_object(r, tmp.skin_micro, kSkinFloatFields);
    if (section == "nails") {
      auto& n = tmp.nails;
      return r.parse_object([&](std::string_view k) -> bool {
        if (k == "nail_shape") return r.parse_string(sv) && parse_nail_shape(sv, n.nail_shape);
        if (k == "polish_rgb") return r.parse_rgb(n.polish_rgb);
        bool handled = false;
        const bool res = try_parse_json_float_table(r, k, n, kNailFloatFields, handled);
        return handled ? res : r.skip_value();
      });
    }
    if (section == "mammary_detail") return parse_json_table_only_object(r, tmp.mammary_detail, kMammaryFloatFields);
    if (section == "face_micro")     return parse_json_table_only_object(r, tmp.face_micro, kFaceFloatFields);
    return r.skip_value();
  });

  if (!ok || !r.at_end()) return false;
  out = tmp;
  return true;
}

// ================================================================================================
// CLI Key-Value Override Parser
// ================================================================================================

bool apply_appearance_cli_kv(
    AppearanceControlsSpec& spec,
    std::string_view key,
    std::string_view value) noexcept {
  const std::string k = to_lower_slug(trim_ascii_ws(key));
  const std::string_view v = trim_ascii_ws(value);
  if (k.empty() || v.empty()) return false;

  const size_t dot = k.find('.');
  if (dot == std::string::npos || dot + 1u >= k.size()) return false;
  const std::string_view sect = std::string_view{k}.substr(0u, dot);
  const std::string_view rest = std::string_view{k}.substr(dot + 1u);

  if (sect == "pubic" || sect == "pubic_hair") {
    auto& p = spec.pubic_hair;
    if (rest == "preset" || rest == "shape_preset" || rest == "shape") {
      return parse_pubic_hair_preset(v, p.shape_preset);
    }
    if (rest == "custom_mask_active") return parse_cli_bool(v, p.custom_mask_active);
    if (rest == "custom_mask_hex") {
      if (!decode_pubic_mask_hex(v, p.custom_mask)) return false;
      p.custom_mask_active = true;
      p.shape_preset = PubicHairShapePreset::CustomPaintedMask;
      return true;
    }
    return apply_cli_float_table(p, kPubicFloatFields, rest, v);
  }

  if (sect == "body" || sect == "body_hair") {
    auto& b = spec.body_hair;
    if (rest == "facial_vellus" || rest == "facial_vellus_01") {
      return parse_ascii_float_strict(v, true, b.facial_vellus_01);
    }
    const size_t subdot = rest.find('.');
    if (subdot == std::string_view::npos || subdot + 1u >= rest.size()) return false;
    const std::string_view grp = rest.substr(0u, subdot);
    const std::string_view sk = rest.substr(subdot + 1u);
    if (grp == "axillary")                              return apply_cli_float_table(b.axillary, kAxillaryFloatFields, sk, v);
    if (grp == "forearms_hands" || grp == "forearms")   return apply_cli_float_table(b.forearms_hands, kZoneFloatFields, sk, v);
    if (grp == "lower_legs_thighs" || grp == "legs")    return apply_cli_float_table(b.lower_legs_thighs, kZoneFloatFields, sk, v);
    if (grp == "chest_abdomen" || grp == "chest")       return apply_cli_float_table(b.chest_abdomen, kZoneFloatFields, sk, v);
    if (grp == "back_lumbar" || grp == "back")          return apply_cli_float_table(b.back_lumbar, kZoneFloatFields, sk, v);
    if (grp == "eyebrows" || grp == "brows")            return apply_cli_float_table(b.eyebrows, kEyebrowFloatFields, sk, v);
    if (grp == "eyelashes" || grp == "lashes")          return apply_cli_float_table(b.eyelashes, kEyelashFloatFields, sk, v);
    return false;
  }

  if (sect == "scalp" || sect == "scalp_hair") {
    auto& s = spec.scalp_hair;
    if (rest == "curl_class" || rest == "curl") return parse_hair_curl_class(v, s.curl_class);
    if (rest == "hairline_shape")               return parse_hairline_shape(v, s.hairline_shape);
    if (rest == "dye_rgb")                      return parse_cli_rgb(v, s.dye_rgb);
    return apply_cli_float_table(s, kScalpFloatFields, rest, v);
  }

  if (sect == "skin" || sect == "skin_micro") {
    return apply_cli_float_table(spec.skin_micro, kSkinFloatFields, rest, v);
  }

  if (sect == "nails") {
    auto& n = spec.nails;
    if (rest == "nail_shape" || rest == "shape") return parse_nail_shape(v, n.nail_shape);
    if (rest == "polish_rgb")                    return parse_cli_rgb(v, n.polish_rgb);
    return apply_cli_float_table(n, kNailFloatFields, rest, v);
  }

  if (sect == "mammary" || sect == "mammary_detail") {
    return apply_cli_float_table(spec.mammary_detail, kMammaryFloatFields, rest, v);
  }

  if (sect == "face" || sect == "face_micro") {
    return apply_cli_float_table(spec.face_micro, kFaceFloatFields, rest, v);
  }

  return false;
}

bool apply_appearance_cli_arg(AppearanceControlsSpec& spec, std::string_view arg) noexcept {
  std::string_view s = trim_ascii_ws(arg);
  if (s.starts_with("--appearance-")) s.remove_prefix(13u);
  else if (s.starts_with("--")) s.remove_prefix(2u);
  const size_t eq = s.find('=');
  if (eq == std::string_view::npos || eq == 0u || eq + 1u >= s.size()) return false;
  return apply_appearance_cli_kv(spec, s.substr(0u, eq), s.substr(eq + 1u));
}

}  // namespace bs
