// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/cloth_residue_soiling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physics {
namespace {

constexpr float kMaxFlexSoftening01 = 0.62f;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return std::max(0.0f, dot3(a, a)); }
inline float len3(const V3& a) noexcept { return std::sqrt(len2_3(a)); }
inline V3 safe_norm3(const V3& a, const V3& fb) noexcept {
  const float l = len3(a);
  if (l > 1e-7f && std::isfinite(l)) return a * (1.0f / l);
  const float lf = len3(fb);
  return (lf > 1e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }
inline std::array<float, 3> lerp_rgb(const std::array<float, 3>& a, const std::array<float, 3>& b, float t) noexcept {
  const float u = clamp01(t);
  return {a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u};
}
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float t = clamp01((x - e0) / std::max(1e-6f, e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}
inline float rgb_luma(const std::array<float, 3>& c) noexcept {
  return clamp01(0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]);
}
inline uint8_t to_u8(float x) noexcept {
  return static_cast<uint8_t>(std::clamp(std::lround(clamp01(x) * 255.0f), 0L, 255L));
}
inline constexpr size_t ch_idx(ClothResidueChannel ch) noexcept { return static_cast<size_t>(ch); }

// Per-channel capillary mobility multiplier during Deegan (1997) coffee-ring advection.
inline constexpr std::array<float, kClothResidueMassChannelCount> kChannelMobility = {
    1.00f, 0.16f, 0.92f, 0.72f, 0.96f, 0.34f, 0.12f};

inline void normalize_channel_weights_f(std::array<float, kClothResidueMassChannelCount>& w) noexcept {
  float s = 0.0f;
  for (float& x : w) { x = (std::isfinite(x) && x > 0.0f) ? x : 0.0f; s += x; }
  if (s > 1e-8f) { const float inv = 1.0f / s; for (float& x : w) x *= inv; }
}

inline std::array<double, kClothResidueMassChannelCount> normalize_channel_weights_d(
    const std::array<float, kClothResidueMassChannelCount>& w) noexcept {
  std::array<double, kClothResidueMassChannelCount> out{};
  double sum = 0.0; size_t last_nz = kClothResidueMassChannelCount;
  for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
    if (std::isfinite(w[c]) && w[c] > 0.0f) { out[c] = static_cast<double>(w[c]); sum += out[c]; last_nz = c; }
  }
  if (sum > 1e-15 && last_nz < kClothResidueMassChannelCount) {
    double prev = 0.0;
    for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
      if (c != last_nz && out[c] > 0.0) { out[c] /= sum; prev += out[c]; }
    }
    out[last_nz] = std::max(0.0, 1.0 - prev);
  }
  return out;
}

inline void distribute_mass_channels_exact(
    double* dst_base, double total_ug,
    const std::array<double, kClothResidueMassChannelCount>& wd) noexcept {
  if (total_ug <= 0.0) return;
  size_t last_nz = kClothResidueMassChannelCount;
  for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) if (wd[c] > 0.0) last_nz = c;
  if (last_nz >= kClothResidueMassChannelCount) return;
  double acc = 0.0;
  for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
    if (c != last_nz && wd[c] > 0.0) { const double p = total_ug * wd[c]; dst_base[c] += p; acc += p; }
  }
  dst_base[last_nz] += std::max(0.0, total_ug - acc);
}

// Biphasic air-oxidation kinetics of hemoglobin (Bremmer et al., Forensic Sci Int 2011).
inline float eval_blood_oxidation_from_hours(float age_hours) noexcept {
  const float h = std::max(0.0f, age_hours);
  return (h <= 1e-6f) ? 0.0f : clamp01(1.0f - 0.55f * std::exp(-h / 2.8f) - 0.45f * std::exp(-h / 14.0f));
}

inline float eval_crust_stiffness_multiplier(
    const std::array<float, kClothResidueMassChannelCount>& dry,
    float wetness_01, float flex_softening_01, float blood_fix_01) noexcept {
  const float bridge =
      (std::max(0.0f, dry[ch_idx(ClothResidueChannel::MucinProteinFilm)]) / 145.0f) +
      (std::max(0.0f, dry[ch_idx(ClothResidueChannel::BloodHemoglobin)]) / 120.0f) * (1.0f + 0.40f * clamp01(blood_fix_01)) +
      (std::max(0.0f, dry[ch_idx(ClothResidueChannel::FecalOrganicSoil)]) / 340.0f) +
      (std::max(0.0f, dry[ch_idx(ClothResidueChannel::SweatSaltUrea)]) / 620.0f) +
      (std::max(0.0f, dry[ch_idx(ClothResidueChannel::UrineUrochrome)]) / 720.0f);
  if (bridge <= 1e-6f) return 1.0f;
  const float bp = std::pow(bridge, 1.10f);
  const float oil_p = 1.0f - 0.12f * clamp01(std::max(0.0f, dry[ch_idx(ClothResidueChannel::SebumSkinLipid)]) / 240.0f);
  const float wet_p = 1.0f - 0.88f * clamp01(wetness_01);
  const float flex_k = 1.0f - clampf(flex_softening_01, 0.0f, kMaxFlexSoftening01);
  return clampf(1.0f + (3.50f * bp / (1.0f + bp)) * oil_p * wet_p * flex_k, 1.0f, 4.5f);
}

inline float eval_cleanliness_01(const ClothResidueVertexState& st) noexcept {
  auto tot = [&](ClothResidueChannel c) noexcept {
    const size_t k = ch_idx(c);
    return std::max(0.0f, st.dry_mass_ug_cm2[k] + st.dissolved_mass_ug_cm2[k]);
  };
  const float load = (tot(ClothResidueChannel::SweatSaltUrea) / 260.0f) +
                     (tot(ClothResidueChannel::SebumSkinLipid) / 110.0f) +
                     (tot(ClothResidueChannel::MucinProteinFilm) / 135.0f) +
                     (tot(ClothResidueChannel::BloodHemoglobin) / 38.0f) +
                     (tot(ClothResidueChannel::UrineUrochrome) / 160.0f) +
                     (tot(ClothResidueChannel::FecalOrganicSoil) / 42.0f) +
                     (tot(ClothResidueChannel::DustFloorChalk) / 120.0f);
  return clamp01(std::exp(-0.52f * load));
}

inline float eval_ambient_evap_flux_m_s(
    const GarmentFiberDyeChemistry& chem, const ClothEvaporationEnvironment& env) noexcept {
  const float scale = std::max(0.0f, env.evaporation_rate_scale);
  if (scale <= 0.0f) return 0.0f;
  const float vd = std::max(0.02f, 1.0f - 0.92f * clamp01(env.relative_humidity_01));
  const float tg = std::exp(0.052f * (clampf(env.ambient_temp_c, 0.0f, 70.0f) - 22.0f));
  const float cg = 0.65f + 1.85f * std::sqrt(std::max(0.0f, env.airflow_m_s) + 0.02f);
  const float tf = clampf(0.00055f / std::max(0.00020f, chem.thickness_m), 0.45f, 1.85f);
  return clampf(1.55e-7f * vd * tg * cg * tf * scale, 1.0e-9f, 5.0e-5f);
}

inline void age_organic_oxidation(
    size_t i, float delta_h,
    const std::vector<double>& dry_d, const std::vector<double>& diss_d,
    std::vector<float>& age_h, std::vector<float>& blood_ox) noexcept {
  if (delta_h <= 0.0f) return;
  const size_t base = i * kClothResidueMassChannelCount;
  const double blood = dry_d[base + ch_idx(ClothResidueChannel::BloodHemoglobin)] +
                       diss_d[base + ch_idx(ClothResidueChannel::BloodHemoglobin)];
  const double org = blood + dry_d[base + ch_idx(ClothResidueChannel::SebumSkinLipid)] +
                     dry_d[base + ch_idx(ClothResidueChannel::MucinProteinFilm)] +
                     dry_d[base + ch_idx(ClothResidueChannel::UrineUrochrome)];
  if (org > 1e-9) {
    age_h[i] += delta_h;
    if (blood > 1e-9) blood_ox[i] = std::max(blood_ox[i], eval_blood_oxidation_from_hours(age_h[i]));
  }
}

}  // namespace

// 1. Channel Names, Fiber Chemistry & BioFluid Solute Specs

std::string_view cloth_residue_channel_name(ClothResidueChannel channel) noexcept {
  switch (channel) {
    case ClothResidueChannel::SweatSaltUrea: return "sweat_salt_urea";
    case ClothResidueChannel::SebumSkinLipid: return "sebum_skin_lipid";
    case ClothResidueChannel::MucinProteinFilm: return "mucin_protein_film";
    case ClothResidueChannel::BloodHemoglobin: return "blood_hemoglobin";
    case ClothResidueChannel::UrineUrochrome: return "urine_urochrome";
    case ClothResidueChannel::FecalOrganicSoil: return "fecal_organic_soil";
    case ClothResidueChannel::DustFloorChalk: return "dust_floor_chalk";
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case ClothResidueChannel::AcidicDyeBleach01: return "acidic_dye_bleach_01";
#endif
  }
  return "unknown";
}

GarmentFiberDyeChemistry make_fiber_dye_chemistry(
    const TextileWettingMaterial& mat, const std::array<float, 3>* custom_dye_rgb) noexcept {
  GarmentFiberDyeChemistry c{};
  c.textile_preset = mat.preset;
  c.base_dye_rgb = (custom_dye_rgb != nullptr) ? *custom_dye_rgb : mat.dry_albedo_rgb;
  for (float& v : c.base_dye_rgb) v = clamp01(v);
  c.dry_roughness = clampf(mat.dry_roughness, 0.08f, 0.98f);
  c.wet_roughness_min = clampf(mat.wet_roughness_min, 0.04f, c.dry_roughness);
  c.wet_bend_softening_01 = clampf(mat.wet_bend_softening_01, 0.05f, 0.80f);
  c.thickness_m = clampf(mat.thickness_m, 0.00010f, 0.0050f);
  c.holding_capacity_l_m2 = clampf(mat.holding_capacity_l_m2, 0.08f, 3.0f);
  switch (mat.preset) {
    case TextilePresetKind::ElastaneSwimsuit: c.fiber_hydrophilicity_01 = 0.34f; c.is_reactive_dyed_cotton = false; break;
    case TextilePresetKind::CottonJersey:     c.fiber_hydrophilicity_01 = 0.88f; c.is_reactive_dyed_cotton = true;  break;
    case TextilePresetKind::LinenWoven:       c.fiber_hydrophilicity_01 = 0.82f; c.is_reactive_dyed_cotton = true;  break;
    case TextilePresetKind::DenimTwill:       c.fiber_hydrophilicity_01 = 0.78f; c.is_reactive_dyed_cotton = true;  break;
    case TextilePresetKind::MedicalGauze:     c.fiber_hydrophilicity_01 = 0.94f; c.is_reactive_dyed_cotton = false; break;
    case TextilePresetKind::SilkSatin:        c.fiber_hydrophilicity_01 = 0.62f; c.is_reactive_dyed_cotton = false; break;
  }
  return c;
}

GarmentFiberDyeChemistry make_fiber_dye_chemistry(
    TextilePresetKind preset, const std::array<float, 3>* custom_dye_rgb) noexcept {
  return make_fiber_dye_chemistry(make_textile_wetting_material(preset), custom_dye_rgb);
}

BioFluidResidueSpec evaluate_biofluid_residue_spec(
    bs::BioFluidKind kind, const bs::BioFluidStateMod& mod) noexcept {
  const bs::BioFluidMaterialProps props = bs::evaluate_biofluid_material(kind, mod);
  BioFluidResidueSpec s{};
  s.kind = kind;
  s.density_kg_m3 = clampf(props.density_kg_m3, 800.0f, 1500.0f);
  s.pH = clampf(props.pH, 1.0f, 9.0f);
  s.evaporation_rate_01 = clamp01(props.evaporation_rate_01);
  const float dehyd = 1.0f - clamp01(mod.hydration_01);
  const float urine_u = clamp01((clampf(mod.urine_osmolarity_mosm_kg, 50.0f, 1200.0f) - 50.0f) / 1150.0f);
  const float hct = clampf(mod.hematocrit_01, 0.15f, 0.68f);
  s.urine_osmolarity_01 = urine_u;

  auto set_sp = [&](float sf, float mob, float a, float b, float c, float d, float e, float f, float g) {
    s.solute_mass_fraction = sf; s.coffee_ring_mobility_01 = mob;
    s.channel_weights = {a, b, c, d, e, f, g}; normalize_channel_weights_f(s.channel_weights);
  };
  switch (kind) {
    case bs::BioFluidKind::Water: set_sp(0.0f, 0.0f, 0, 0, 0, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::EccrineSweat: set_sp(0.0055f + 0.0040f * dehyd, 0.86f, 0.93f, 0.04f, 0.03f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::Sebum: set_sp(0.96f, 0.14f, 0, 1.0f, 0, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::BloodArterial:
    case bs::BioFluidKind::BloodVenous: set_sp(clampf(0.10f + 0.28f * hct, 0.12f, 0.30f), 0.62f, 0.03f, 0, 0.16f, 0.81f, 0, 0, 0); return s;
    case bs::BioFluidKind::Plasma:
    case bs::BioFluidKind::SerousExudate:
    case bs::BioFluidKind::LymphClear: set_sp(clampf(1.0f - props.water_fraction_01, 0.035f, 0.095f), 0.74f, 0.22f, 0.04f, 0.74f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::ChyleMilky: set_sp(clampf(1.0f - props.water_fraction_01, 0.04f, 0.13f), 0.44f, 0.10f, 0.56f, 0.34f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::Urine: set_sp(0.014f + 0.048f * urine_u, 0.82f, 0.22f, 0, 0.02f, 0, 0.76f, 0, 0); return s;
    case bs::BioFluidKind::Saliva:
    case bs::BioFluidKind::TearFilm:
    case bs::BioFluidKind::NasalMucusWatery:
    case bs::BioFluidKind::NasalMucusThick:
    case bs::BioFluidKind::BronchialSputum:
    case bs::BioFluidKind::SynovialFluid:
      set_sp(clampf(std::max(0.012f, 1.0f - props.water_fraction_01), 0.012f, 0.10f), 0.78f, 0.18f, 0.04f, 0.78f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::GastricJuice:
    case bs::BioFluidKind::PancreaticJuice:
    case bs::BioFluidKind::CerebrospinalFluid:
      set_sp(clampf(1.0f - props.water_fraction_01, 0.005f, 0.055f), 0.72f, 0.45f, 0, 0.55f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::Bile:
    case bs::BioFluidKind::ChymeFluid:
    case bs::BioFluidKind::FecalSlurryDiarrhea:
      set_sp(clampf(1.0f - props.water_fraction_01, 0.04f, 0.42f), 0.36f, 0.05f, 0.08f, 0.12f, 0, 0, 0.75f, 0); return s;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case bs::BioFluidKind::CervicalMucus:
      set_sp(clampf(1.0f - props.water_fraction_01, 0.022f, 0.095f), 0.74f, 0.10f, 0.04f, 0.86f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::VestibularLubrication:
      set_sp(clampf(1.0f - props.water_fraction_01, 0.022f, 0.075f), 0.78f, 0.16f, 0.06f, 0.78f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::PreEjaculate: set_sp(0.026f, 0.76f, 0.12f, 0, 0.88f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::SeminalFluid: set_sp(0.082f, 0.68f, 0.12f, 0.03f, 0.85f, 0, 0, 0, 0); return s;
    case bs::BioFluidKind::MenstrualFluid: set_sp(0.185f, 0.56f, 0.04f, 0, 0.28f, 0.68f, 0, 0, 0); return s;
#endif
  }
  return s;
}

// 2. Standalone Combined Wet + Dry Cloth Optical & Mechanical Evaluator

ClothSoilingOpticsSample evaluate_soiled_cloth_optics(
    const GarmentFiberDyeChemistry& chem, const ClothResidueVertexState& st) noexcept {
  ClothSoilingOpticsSample out{};
  out.clean_base_rgb = chem.base_dye_rgb; out.cleanliness_01 = st.cleanliness_01;
  const float wet = clamp01(st.wetness_01), dry_vis = 1.0f - 0.72f * std::pow(wet, 0.70f);
  const float darkness = chem.dye_darkness_01(), rim = clamp01(st.coffee_ring_rim_01);
  std::array<float, 3> rgb = chem.base_dye_rgb;
  float rough = chem.dry_roughness;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const float bleach_vis = clamp01(st.acidic_dye_bleach_01) * (0.28f + 0.72f * darkness);
  out.dye_bleach_lift_01 = clamp01(bleach_vis);
  if (bleach_vis > 1e-5f) {
    const std::array<float, 3> tgt{std::max(rgb[0], lerpf(rgb[0], 0.56f, 0.68f)),
                                   std::max(rgb[1], lerpf(rgb[1], 0.44f, 0.58f)),
                                   std::max(rgb[2], lerpf(rgb[2], 0.35f, 0.46f))};
    rgb = lerp_rgb(rgb, tgt, clamp01(bleach_vis * 0.88f));
  }
#endif

  auto dm = [&](ClothResidueChannel c, float diss_w) noexcept {
    const size_t k = ch_idx(c);
    return std::max(0.0f, st.dry_mass_ug_cm2[k] + diss_w * st.dissolved_mass_ug_cm2[k]);
  };
  const float c_seb = 1.0f - std::exp(-dm(ClothResidueChannel::SebumSkinLipid, 0.85f) / 115.0f);
  if (c_seb > 1e-5f) {
    rgb = lerp_rgb(rgb, {rgb[0] * lerpf(1.0f, 0.93f, c_seb * 0.85f),
                         rgb[1] * lerpf(1.0f, 0.87f, c_seb * 0.85f),
                         rgb[2] * lerpf(1.0f, 0.68f, c_seb * 0.85f)}, 0.85f);
    rough = lerpf(rough, std::min(rough, 0.44f), c_seb * 0.65f);
  }
  const float c_uri = 1.0f - std::exp(-dm(ClothResidueChannel::UrineUrochrome, 0.80f) / 140.0f);
  if (c_uri > 1e-5f) {
    const float uo = clamp01(st.urine_osmolarity_01);
    const auto ut = lerp_rgb({0.95f, 0.92f, 0.72f}, {0.78f, 0.56f, 0.16f}, uo);
    for (size_t k = 0u; k < 3u; ++k) rgb[k] *= lerpf(1.0f, ut[k], c_uri * (0.55f + 0.35f * uo));
    rough = lerpf(rough, std::min(0.92f, rough + 0.05f), c_uri * dry_vis);
  }
  const float c_bld = 1.0f - std::exp(-dm(ClothResidueChannel::BloodHemoglobin, 1.0f) / 58.0f);
  if (c_bld > 1e-5f) {
    const float ox = clamp01(std::max(st.blood_oxidation_01, 0.75f * st.blood_thermal_fixation_01));
    const auto br = (ox < 0.55f) ? lerp_rgb({0.58f, 0.044f, 0.038f}, {0.25f, 0.088f, 0.050f}, ox / 0.55f)
                                 : lerp_rgb({0.25f, 0.088f, 0.050f}, {0.15f, 0.060f, 0.042f}, (ox - 0.55f) / 0.45f);
    for (size_t k = 0u; k < 3u; ++k) rgb[k] = lerpf(rgb[k] * lerpf(1.0f, br[k] * 1.15f, c_bld), br[k], c_bld * 0.78f);
    rough = lerpf(rough, lerpf(0.46f, 0.78f, ox), c_bld * (0.45f + 0.55f * dry_vis));
  }
  const float c_fec = 1.0f - std::exp(-dm(ClothResidueChannel::FecalOrganicSoil, 1.0f) / 68.0f);
  if (c_fec > 1e-5f) { rgb = lerp_rgb(rgb, {0.24f, 0.15f, 0.08f}, c_fec * 0.84f); rough = lerpf(rough, 0.88f, c_fec * dry_vis); }
  const float c_muc = (1.0f - std::exp(-dm(ClothResidueChannel::MucinProteinFilm, 0.0f) / 145.0f)) * dry_vis;
  if (c_muc > 1e-5f) {
    rgb = lerp_rgb(rgb, {0.89f, 0.87f, 0.79f}, clamp01(c_muc * (0.28f + 0.42f * darkness) * (1.0f + 0.35f * rim)));
    rough = lerpf(rough, std::min(0.93f, rough + 0.09f), c_muc);
  }
  const float c_slt = (1.0f - std::exp(-dm(ClothResidueChannel::SweatSaltUrea, 0.0f) / 170.0f)) * dry_vis;
  if (c_slt > 1e-5f) {
    rgb = lerp_rgb(rgb, {0.94f, 0.94f, 0.92f}, clamp01(c_slt * (0.18f + 0.62f * darkness) * (1.0f + 0.45f * rim)));
    rough = lerpf(rough, std::min(0.95f, rough + 0.11f), c_slt);
  }
  const float c_dst = (1.0f - std::exp(-dm(ClothResidueChannel::DustFloorChalk, 0.0f) / 115.0f)) * (0.45f + 0.55f * dry_vis);
  if (c_dst > 1e-5f) { rgb = lerp_rgb(rgb, {0.60f, 0.57f, 0.52f}, clamp01(c_dst * 0.76f)); rough = lerpf(rough, 0.90f, c_dst * 0.85f); }

  const float halo = clamp01(rim * (1.0f - std::exp(-st.total_dry_mass_ug_cm2() / 55.0f)) * dry_vis);
  out.coffee_ring_halo_01 = halo;
  if (halo > 1e-5f) {
    // Only pigmented chromophores produce a warm tan-brown coffee-ring; clear mucin/sweat leaves a soft pale-ivory edge.
    const float pig_rim = clamp01(c_uri + c_bld + c_fec + 0.55f * c_seb + c_dst);
    const std::array<float, 3> rt = (darkness > 0.45f)
                                        ? std::array<float, 3>{0.88f, 0.87f, 0.83f}
                                        : lerp_rgb({0.91f, 0.90f, 0.87f}, {0.74f, 0.70f, 0.61f}, pig_rim);
    rgb = lerp_rgb(rgb, rt, halo * lerpf(0.14f, 0.22f, (darkness > 0.45f) ? 1.0f : pig_rim));
  }
  if (wet > 1e-5f) {
    // Index-matched wet white cotton lowers diffuse reflectance moderately and transmits warm peach-rose skin tone.
    const float white_w = smoothstep01(0.75f, 0.90f, 1.0f - darkness);
    const float clear_w = clamp01(1.0f - std::max(c_bld, c_fec) - 0.55f * c_uri);
    const float wd = lerpf(1.0f, lerpf(0.58f, 0.73f, white_w * clear_w), std::pow(wet, 0.75f));
    for (float& c : rgb) c = clamp01(c * wd);
    const float skin_tx = 0.36f * white_w * clear_w * std::pow(wet, 1.15f);
    if (skin_tx > 1e-5f) {
      rgb = lerp_rgb(rgb, {0.84f, 0.65f, 0.58f}, skin_tx);
    }
    rough = lerpf(rough, chem.wet_roughness_min, smoothstep01(0.12f, 0.92f, wet));
  } else {
    for (float& c : rgb) c = clamp01(c);
  }

  out.effective_albedo_rgb = rgb;
  out.albedo_luma_scale = clampf(rgb_luma(rgb) / std::max(0.03f, rgb_luma(chem.base_dye_rgb)), 0.15f, 3.0f);
  out.effective_roughness = clampf(rough, 0.04f, 0.98f);
  const float wb = clampf(1.0f - chem.wet_bend_softening_01 * std::pow(wet, 0.85f), 0.15f, 1.0f);
  out.effective_bending_scale = clampf(wb * clampf(st.crust_stiffness_multiplier, 1.0f, 4.5f), 0.15f, 3.80f);
  const float dr = rgb[0] - chem.base_dye_rgb[0], dg = rgb[1] - chem.base_dye_rgb[1], db = rgb[2] - chem.base_dye_rgb[2];
  out.stain_visibility_01 = clamp01(std::sqrt(0.30f * dr * dr + 0.59f * dg * dg + 0.11f * db * db) * 2.85f + 0.25f * halo);
  return out;
}

// 3. ClothResidueSoilingSystem Lifecycle, CSR Topology & Wear Zones

ClothResidueSoilingSystem::ClothResidueSoilingSystem(const ClothResidueSoilingConfig& config)
    : config_(config), chemistry_(make_fiber_dye_chemistry(TextilePresetKind::CottonJersey)) {
  register_wetting_species(1u, bs::BioFluidKind::Water);
  register_wetting_species(2u, bs::BioFluidKind::Urine);
  register_wetting_species(3u, bs::BioFluidKind::BloodArterial);
  register_wetting_species(4u, bs::BioFluidKind::EccrineSweat);
  register_wetting_species(5u, bs::BioFluidKind::Saliva);
  register_wetting_species(6u, bs::BioFluidKind::Sebum);
}

template <typename RangeFn>
void ClothResidueSoilingSystem::run_parallel_range(
    size_t begin, size_t end, RangeFn&& fn, size_t min_chunk) const {
  if (end <= begin) return;
  if (thread_count_ == 1u || (end - begin) <= min_chunk) { fn(begin, end); return; }
  bs::parallel_for_range(begin, end, std::forward<RangeFn>(fn), min_chunk);
}

void ClothResidueSoilingSystem::set_chemistry(const GarmentFiberDyeChemistry& chemistry) {
  chemistry_ = chemistry;
  const float h_max = chemistry_.max_liquid_depth_m();
  for (size_t i = 0u; i < nv_; ++i) {
    max_pore_volume_m3_[i] = std::max(1e-11f, vertex_area_m2_[i] * h_max);
    wetness_01_[i] = clamp01(static_cast<float>(liquid_vol_m3_d_[i] / static_cast<double>(max_pore_volume_m3_[i])));
  }
  refresh_optics_and_mechanics();
}

void ClothResidueSoilingSystem::register_wetting_species(
    uint32_t species_id, bs::BioFluidKind kind, const bs::BioFluidStateMod& mod) {
  for (auto& m : species_mappings_) if (m.species_id == species_id) { m.kind = kind; m.mod = mod; return; }
  species_mappings_.push_back({species_id, kind, mod});
}

BioFluidResidueSpec ClothResidueSoilingSystem::resolve_species_spec(uint32_t species_id) const noexcept {
  for (const auto& m : species_mappings_) if (m.species_id == species_id) return evaluate_biofluid_residue_spec(m.kind, m.mod);
  if (species_id >= 100u && (species_id - 100u) < bs::kBioFluidKindCount) {
    return evaluate_biofluid_residue_spec(static_cast<bs::BioFluidKind>(species_id - 100u));
  }
  return evaluate_biofluid_residue_spec(bs::BioFluidKind::Water);
}

bool ClothResidueSoilingSystem::attach_cloth_mesh(
    const bs::anatomy::ProceduralBoneMesh& m, const GarmentFiberDyeChemistry& chemistry, GarmentSoilingProfileKind profile) {
  const size_t nv = m.positions.size() / 3u, nt = m.indices.size() / 3u;
  if (nv == 0u || nt == 0u || m.positions.size() != nv * 3u) return false;
  chemistry_ = chemistry; profile_ = profile; nv_ = nv; indices_ = m.indices;
  positions_.resize(nv); normals_.assign(nv, {0.0f, 1.0f, 0.0f});
  for (size_t i = 0u; i < nv; ++i) positions_[i] = {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
  base_vertex_ao_ = (m.vertex_ao.size() == nv) ? m.vertex_ao : std::vector<uint8_t>(nv, 255u);

  vertex_area_m2_.assign(nv, 0.0f); vertex_area_cm2_.assign(nv, 0.0f);
  std::vector<V3> nacc(nv, {0.0f, 0.0f, 0.0f});
  const bool has_nrm = (m.normals.size() == nv * 3u);
  struct UEdge { uint64_t key; float half_cot; };
  std::vector<UEdge> raw_edges; raw_edges.reserve(nt * 3u);

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = indices_[t * 3u], i1 = indices_[t * 3u + 1u], i2 = indices_[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0) continue;
    const V3 p0 = to_v3(positions_[i0]), p1 = to_v3(positions_[i1]), p2 = to_v3(positions_[i2]);
    const V3 cr = cross3(p1 - p0, p2 - p0);
    const float a3 = (0.5f * len3(cr)) / 3.0f;
    vertex_area_m2_[i0] += a3; vertex_area_m2_[i1] += a3; vertex_area_m2_[i2] += a3;
    nacc[i0] = nacc[i0] + cr; nacc[i1] = nacc[i1] + cr; nacc[i2] = nacc[i2] + cr;
    auto pe = [&](uint32_t a, uint32_t b, const V3& pa, const V3& pb, const V3& pc) {
      const V3 ca = pa - pc, cb = pb - pc; const float sl = len3(cross3(ca, cb));
      raw_edges.push_back({(static_cast<uint64_t>(std::min(a, b)) << 32u) | std::max(a, b),
                           0.5f * clampf((sl > 1e-10f) ? (dot3(ca, cb) / sl) : 0.0f, 0.0f, 10.0f)});
    };
    pe(i0, i1, p0, p1, p2); pe(i1, i2, p1, p2, p0); pe(i2, i0, p2, p0, p1);
  }

  const float h_max = chemistry_.max_liquid_depth_m();
  max_pore_volume_m3_.resize(nv);
  for (size_t i = 0u; i < nv; ++i) {
    vertex_area_m2_[i] = std::max(vertex_area_m2_[i], 1e-8f);
    vertex_area_cm2_[i] = vertex_area_m2_[i] * 1.0e4f;
    max_pore_volume_m3_[i] = std::max(1e-11f, vertex_area_m2_[i] * h_max);
    normals_[i] = to_a3(safe_norm3(
        has_nrm ? V3{m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]} : nacc[i], {0.0f, 1.0f, 0.0f}));
  }

  std::sort(raw_edges.begin(), raw_edges.end(), [](const UEdge& a, const UEdge& b) { return a.key < b.key; });
  struct DEdge { uint64_t key; float csum; };
  std::vector<DEdge> dir_edges; dir_edges.reserve(raw_edges.size() * 2u);
  for (size_t i = 0u; i < raw_edges.size(); ) {
    const uint64_t k = raw_edges[i].key; float cs = 0.0f;
    while (i < raw_edges.size() && raw_edges[i].key == k) { cs += raw_edges[i].half_cot; ++i; }
    const uint32_t u = static_cast<uint32_t>(k >> 32u), v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
    dir_edges.push_back({(static_cast<uint64_t>(u) << 32u) | v, cs});
    dir_edges.push_back({(static_cast<uint64_t>(v) << 32u) | u, cs});
  }
  std::sort(dir_edges.begin(), dir_edges.end(), [](const DEdge& a, const DEdge& b) { return a.key < b.key; });

  adj_offsets_.assign(nv + 1u, 0u);
  for (const auto& e : dir_edges) adj_offsets_[static_cast<uint32_t>(e.key >> 32u) + 1u] += 1u;
  for (size_t i = 0u; i < nv; ++i) adj_offsets_[i + 1u] += adj_offsets_[i];
  const size_t ne = dir_edges.size();
  adj_neighbors_.resize(ne); adj_rev_slot_.assign(ne, 0u); adj_edge_len_.resize(ne); adj_edge_width_.resize(ne);

  std::vector<uint32_t> wp = adj_offsets_;
  for (const auto& e : dir_edges) {
    const uint32_t u = static_cast<uint32_t>(e.key >> 32u), v = static_cast<uint32_t>(e.key & 0xFFFFFFFFu), sl = wp[u]++;
    adj_neighbors_[sl] = v;
    const float d = std::max(1e-5f, len3(to_v3(positions_[v]) - to_v3(positions_[u])));
    adj_edge_len_[sl] = d;
    const float wc = clampf(e.csum * d, 0.0f, d * 2.5f);
    const float wf = clampf(0.5f * (vertex_area_m2_[u] + vertex_area_m2_[v]) / d, 1e-5f, d * 1.5f);
    adj_edge_width_[sl] = (wc > 1e-7f) ? wc : wf;
  }
  for (uint32_t u = 0u; u < static_cast<uint32_t>(nv); ++u) {
    for (uint32_t sl = adj_offsets_[u]; sl < adj_offsets_[u + 1u]; ++sl) {
      const uint32_t v = adj_neighbors_[sl];
      const auto it = std::lower_bound(adj_neighbors_.begin() + static_cast<ptrdiff_t>(adj_offsets_[v]),
                                       adj_neighbors_.begin() + static_cast<ptrdiff_t>(adj_offsets_[v + 1u]), u);
      adj_rev_slot_[sl] = static_cast<uint32_t>(std::distance(adj_neighbors_.begin(), it));
    }
  }

  rim_exposure_buf_.assign(nv, 0.0f); ring_pot_a_.assign(nv, 0.0f); ring_pot_b_.assign(nv, 0.0f);
  edge_flux_ug_.assign(ne * kClothResidueMassChannelCount, 0.0);
  edge_water_flux_m3_.assign(ne, 0.0); external_evap_buf_.assign(nv, 0.0);
  classify_default_wear_zones();
  reset_soiling_state();
  return true;
}

bool ClothResidueSoilingSystem::attach_cloth_mesh(
    const bs::anatomy::ProceduralBoneMesh& m, const TextileWettingMaterial& wmat,
    GarmentSoilingProfileKind profile, const std::array<float, 3>* custom_dye_rgb) {
  return attach_cloth_mesh(m, make_fiber_dye_chemistry(wmat, custom_dye_rgb), profile);
}

void ClothResidueSoilingSystem::classify_default_wear_zones() {
  vertex_zones_.assign(nv_, GarmentWearZone::GeneralFabric);
  gusset_weight_01_.assign(nv_, 0.0f);
  if (nv_ == 0u) return;
  std::array<float, 3> bmin{std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
  std::array<float, 3> bmax{-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
  for (const auto& p : positions_) for (size_t k = 0u; k < 3u; ++k) { bmin[k] = std::min(bmin[k], p[k]); bmax[k] = std::max(bmax[k], p[k]); }
  const float sx = std::max(1e-4f, bmax[0] - bmin[0]), sy = std::max(1e-4f, bmax[1] - bmin[1]), sz = std::max(1e-4f, bmax[2] - bmin[2]);
  const float cx = 0.5f * (bmin[0] + bmax[0]), cz = 0.5f * (bmin[2] + bmax[2]);
  for (size_t i = 0u; i < nv_; ++i) {
    const float ux = std::fabs(positions_[i][0] - cx) / (0.5f * sx), uy = clamp01((positions_[i][1] - bmin[1]) / sy);
    const float uz = std::fabs(positions_[i][2] - cz) / (0.5f * sz);
    switch (profile_) {
      case GarmentSoilingProfileKind::CottonUnderwearPanties:
      case GarmentSoilingProfileKind::AthleticSwimsuit: {
        const float yt = (profile_ == GarmentSoilingProfileKind::CottonUnderwearPanties) ? 0.36f : 0.24f;
        const float xt = (profile_ == GarmentSoilingProfileKind::CottonUnderwearPanties) ? 0.42f : 0.32f;
        const float gw = clamp01((1.0f - smoothstep01(0.08f, yt, uy)) * (1.0f - smoothstep01(0.12f, xt, ux)));
        gusset_weight_01_[i] = gw;
        if (gw >= 0.20f) vertex_zones_[i] = GarmentWearZone::GussetCrotch;
        else if (uy >= 0.84f) vertex_zones_[i] = GarmentWearZone::WaistbandCollarCuff;
        break;
      }
      case GarmentSoilingProfileKind::AthleticLeggings: {
        const float gw = clamp01(1.0f - std::fabs(uy - 0.62f) / 0.14f) * (1.0f - smoothstep01(0.10f, 0.32f, ux));
        gusset_weight_01_[i] = gw;
        if (gw >= 0.25f) vertex_zones_[i] = GarmentWearZone::GussetCrotch;
        else if (uy >= 0.88f) vertex_zones_[i] = GarmentWearZone::WaistbandCollarCuff;
        else if (uy <= 0.12f) vertex_zones_[i] = GarmentWearZone::LowerHemFloorEdge;
        break;
      }
      case GarmentSoilingProfileKind::AthleticSock:
        if (uy <= 0.32f) vertex_zones_[i] = GarmentWearZone::PlantarFootHeel;
        else if (uy >= 0.84f) vertex_zones_[i] = GarmentWearZone::WaistbandCollarCuff;
        break;
      case GarmentSoilingProfileKind::ShirtOrTop:
        if (uy >= 0.86f && ux <= 0.42f) vertex_zones_[i] = GarmentWearZone::WaistbandCollarCuff;
        else if (uy >= 0.56f && uy <= 0.84f && ux >= 0.62f && uz <= 0.55f) vertex_zones_[i] = GarmentWearZone::AxillaUnderarm;
        else if (uy <= 0.10f) vertex_zones_[i] = GarmentWearZone::LowerHemFloorEdge;
        break;
      case GarmentSoilingProfileKind::BathTowel:
      case GarmentSoilingProfileKind::MedicalGauze:
        if (uy <= 0.08f) vertex_zones_[i] = GarmentWearZone::LowerHemFloorEdge;
        break;
    }
  }
}

void ClothResidueSoilingSystem::recompute_normals() {
  if (nv_ == 0u || indices_.empty()) return;
  std::vector<V3> acc(nv_, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u, nt = indices_.size() / 3u; t < nt; ++t) {
    const uint32_t i0 = indices_[t * 3u], i1 = indices_[t * 3u + 1u], i2 = indices_[t * 3u + 2u];
    if (i0 >= nv_ || i1 >= nv_ || i2 >= nv_) continue;
    const V3 cr = cross3(to_v3(positions_[i1]) - to_v3(positions_[i0]), to_v3(positions_[i2]) - to_v3(positions_[i0]));
    acc[i0] = acc[i0] + cr; acc[i1] = acc[i1] + cr; acc[i2] = acc[i2] + cr;
  }
  for (size_t i = 0u; i < nv_; ++i) normals_[i] = to_a3(safe_norm3(acc[i], to_v3(normals_[i])));
}

bool ClothResidueSoilingSystem::update_cloth_positions(const std::vector<float>& xyz) {
  if (nv_ == 0u || xyz.size() != nv_ * 3u) return false;
  for (size_t i = 0u; i < nv_; ++i) positions_[i] = {xyz[i * 3u], xyz[i * 3u + 1u], xyz[i * 3u + 2u]};
  recompute_normals();
  return true;
}

bool ClothResidueSoilingSystem::update_cloth_positions(const bs::anatomy::ProceduralBoneMesh& m) {
  return update_cloth_positions(m.positions);
}

bool ClothResidueSoilingSystem::set_vertex_zones(const std::vector<GarmentWearZone>& zones) {
  if (zones.size() != nv_) return false;
  vertex_zones_ = zones;
  for (size_t i = 0u; i < nv_; ++i) gusset_weight_01_[i] = (zones[i] == GarmentWearZone::GussetCrotch) ? 1.0f : 0.0f;
  return true;
}

bool ClothResidueSoilingSystem::set_gusset_weight_mask(const std::vector<float>& w) {
  if (w.size() != nv_) return false;
  for (size_t i = 0u; i < nv_; ++i) {
    gusset_weight_01_[i] = clamp01(w[i]);
    if (gusset_weight_01_[i] >= 0.20f) vertex_zones_[i] = GarmentWearZone::GussetCrotch;
  }
  return true;
}

void ClothResidueSoilingSystem::reset_soiling_state() {
  sim_time_s_ = 0.0; total_solute_deposited_ug_ = 0.0; total_solute_washed_out_ug_ = 0.0;
  dry_mass_ug_d_.assign(nv_ * kClothResidueMassChannelCount, 0.0);
  dissolved_mass_ug_d_.assign(nv_ * kClothResidueMassChannelCount, 0.0);
  liquid_vol_m3_d_.assign(nv_, 0.0); wetness_01_.assign(nv_, 0.0f);
  coffee_ring_mobility_01_.assign(nv_, 0.70f); urine_osmolarity_01_.assign(nv_, 0.45f);
  coffee_ring_rim_01_.assign(nv_, 0.0f); crust_stiffness_mult_.assign(nv_, 1.0f);
  crust_flex_softening_01_.assign(nv_, 0.0f); blood_thermal_fixation_01_.assign(nv_, 0.0f);
  blood_oxidation_01_.assign(nv_, 0.0f); oxidation_age_hours_.assign(nv_, 0.0f); cleanliness_01_.assign(nv_, 1.0f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  acidic_dye_bleach_01_.assign(nv_, 0.0f);
#endif
  effective_albedo_rgb_.assign(nv_, chemistry_.base_dye_rgb); albedo_luma_scale_.assign(nv_, 1.0f);
  effective_roughness_.assign(nv_, chemistry_.dry_roughness); effective_bending_scale_.assign(nv_, 1.0f);
  stain_visibility_01_.assign(nv_, 0.0f);
}

// 4. Exact-Conservation Solution & Dry Residue Deposition

bool ClothResidueSoilingSystem::deposit_solution_patch(
    const std::array<float, 3>& center_m, float radius_m, float volume_m3,
    float density_kg_m3, float solute_mass_fraction,
    const std::array<float, kClothResidueMassChannelCount>& channel_weights,
    float coffee_ring_mobility_01, float urine_osmolarity_01) {
  if (nv_ == 0u || volume_m3 <= 0.0f || !std::isfinite(volume_m3)) return false;
  const float r = std::max(1e-4f, radius_m), rho = clampf(density_kg_m3, 500.0f, 2000.0f);
  const float sf = clampf(solute_mass_fraction, 0.0f, 1.0f);
  const auto wd = normalize_channel_weights_d(channel_weights);

  const V3 ctr = to_v3(center_m);
  std::vector<double> w_area(nv_, 0.0);
  double w_sum = 0.0; size_t nearest_i = 0u; float nearest_d2 = std::numeric_limits<float>::max();
  for (size_t i = 0u; i < nv_; ++i) {
    const float d2 = len2_3(to_v3(positions_[i]) - ctr);
    if (d2 < nearest_d2) { nearest_d2 = d2; nearest_i = i; }
    const float d = std::sqrt(d2);
    if (d < r) {
      const double wa = static_cast<double>(1.0f - smoothstep01(0.76f * r, r, d)) * static_cast<double>(vertex_area_m2_[i]);
      w_area[i] = wa; w_sum += wa;
    }
  }
  if (w_sum <= 1e-18) { w_area[nearest_i] = 1.0; w_sum = 1.0; }

  const double tot_v = static_cast<double>(volume_m3);
  const double tot_ug = tot_v * static_cast<double>(rho) * static_cast<double>(sf) * 1.0e9;
  const float mob = clamp01(coffee_ring_mobility_01), u_osm = clamp01(urine_osmolarity_01);
  double acc_ug = 0.0; size_t last_active = nv_;
  for (size_t i = 0u; i < nv_; ++i) if (w_area[i] > 0.0) last_active = i;

  for (size_t i = 0u; i < nv_; ++i) {
    if (w_area[i] <= 0.0) continue;
    const double frac = w_area[i] / w_sum, dv = tot_v * frac;
    const double dm = (i == last_active) ? std::max(0.0, tot_ug - acc_ug) : (tot_ug * frac);
    acc_ug += dm;
    const double old_v = liquid_vol_m3_d_[i];
    liquid_vol_m3_d_[i] = old_v + dv;
    wetness_01_[i] = clamp01(static_cast<float>(liquid_vol_m3_d_[i] / static_cast<double>(max_pore_volume_m3_[i])));
    const float bn = static_cast<float>(dv / std::max(1e-15, old_v + dv));
    coffee_ring_mobility_01_[i] = lerpf(coffee_ring_mobility_01_[i], mob, bn);
    if (dm > 0.0) {
      const size_t base = i * kClothResidueMassChannelCount;
      const double old_b = dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)] +
                           dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)];
      distribute_mass_channels_exact(&dissolved_mass_ug_d_[base], dm, wd);
      if (wd[ch_idx(ClothResidueChannel::UrineUrochrome)] > 0.0) urine_osmolarity_01_[i] = lerpf(urine_osmolarity_01_[i], u_osm, bn);
      if (wd[ch_idx(ClothResidueChannel::BloodHemoglobin)] > 0.0) {
        const float ko = static_cast<float>(old_b / std::max(1e-12, old_b + dm * wd[ch_idx(ClothResidueChannel::BloodHemoglobin)]));
        blood_oxidation_01_[i] *= ko; oxidation_age_hours_[i] *= ko;
      }
    }
  }
  if (tot_ug > 0.0 && last_active < nv_) {
    bool any_w = false; for (double x : wd) if (x > 0.0) any_w = true;
    if (any_w) total_solute_deposited_ug_ += tot_ug;
  }
  refresh_optics_and_mechanics();
  return true;
}

bool ClothResidueSoilingSystem::deposit_biofluid_patch(
    const std::array<float, 3>& center_m, float radius_m, float volume_m3,
    bs::BioFluidKind kind, const bs::BioFluidStateMod& mod) {
  const BioFluidResidueSpec sp = evaluate_biofluid_residue_spec(kind, mod);
  return deposit_solution_patch(center_m, radius_m, volume_m3, sp.density_kg_m3, sp.solute_mass_fraction,
                                sp.channel_weights, sp.coffee_ring_mobility_01, sp.urine_osmolarity_01);
}

bool ClothResidueSoilingSystem::deposit_biofluid_vertex(
    uint32_t vertex_idx, float volume_m3, bs::BioFluidKind kind, const bs::BioFluidStateMod& mod) {
  if (vertex_idx >= nv_ || volume_m3 <= 0.0f || !std::isfinite(volume_m3)) return false;
  const BioFluidResidueSpec sp = evaluate_biofluid_residue_spec(kind, mod);
  const auto wd = normalize_channel_weights_d(sp.channel_weights);
  const double dv = static_cast<double>(volume_m3);
  const double dm = dv * static_cast<double>(sp.density_kg_m3) * static_cast<double>(sp.solute_mass_fraction) * 1.0e9;
  const size_t i = static_cast<size_t>(vertex_idx);
  const double old_v = liquid_vol_m3_d_[i];
  liquid_vol_m3_d_[i] = old_v + dv;
  wetness_01_[i] = clamp01(static_cast<float>(liquid_vol_m3_d_[i] / static_cast<double>(max_pore_volume_m3_[i])));
  const float bn = static_cast<float>(dv / std::max(1e-15, old_v + dv));
  coffee_ring_mobility_01_[i] = lerpf(coffee_ring_mobility_01_[i], sp.coffee_ring_mobility_01, bn);
  if (dm > 0.0) {
    distribute_mass_channels_exact(&dissolved_mass_ug_d_[i * kClothResidueMassChannelCount], dm, wd);
    if (wd[ch_idx(ClothResidueChannel::UrineUrochrome)] > 0.0) urine_osmolarity_01_[i] = lerpf(urine_osmolarity_01_[i], sp.urine_osmolarity_01, bn);
    total_solute_deposited_ug_ += dm;
  }
  update_vertex_derived_state_range(i, i + 1u);
  return true;
}

bool ClothResidueSoilingSystem::deposit_dry_residue_vertex(
    uint32_t vertex_idx, ClothResidueChannel channel, float dry_mass_ug_cm2) {
  const size_t c = ch_idx(channel);
  if (vertex_idx >= nv_ || c >= kClothResidueMassChannelCount ||
      dry_mass_ug_cm2 <= 0.0f || !std::isfinite(dry_mass_ug_cm2)) return false;
  const size_t i = static_cast<size_t>(vertex_idx);
  const double dm = static_cast<double>(dry_mass_ug_cm2) * static_cast<double>(vertex_area_cm2_[i]);
  dry_mass_ug_d_[i * kClothResidueMassChannelCount + c] += dm;
  total_solute_deposited_ug_ += dm;
  update_vertex_derived_state_range(i, i + 1u);
  return true;
}

// 5. Evaporative Deegan (1997) Coffee-Ring Transport & Wetting Coupling

bool ClothResidueSoilingSystem::sync_from_wetting_solver(
    const ClothWettingSolver& ws, float dt_s, const ClothEvaporationEnvironment& env) {
  if (nv_ == 0u || ws.vertex_count() != nv_) return false;
  const auto& lvol = ws.liquid_volume_m3(), &ovol = ws.overflow_volume_m3();
  const auto& sat = ws.saturation_01(); const auto& sp_arr = ws.absorbed_species_id();
  double added_ug = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    const double cur_v = std::max(0.0, static_cast<double>(lvol[i]) + static_cast<double>(ovol[i])), prev_v = liquid_vol_m3_d_[i];
    if (cur_v > prev_v + 1e-14) {
      const double dv = cur_v - prev_v;
      const BioFluidResidueSpec sp = resolve_species_spec(sp_arr[i]);
      const double dm = dv * static_cast<double>(sp.density_kg_m3) * static_cast<double>(sp.solute_mass_fraction) * 1.0e9;
      if (dm > 0.0) {
        distribute_mass_channels_exact(&dissolved_mass_ug_d_[i * kClothResidueMassChannelCount], dm,
                                       normalize_channel_weights_d(sp.channel_weights));
        added_ug += dm;
      }
      const float bn = static_cast<float>(dv / std::max(1e-15, cur_v));
      coffee_ring_mobility_01_[i] = lerpf(coffee_ring_mobility_01_[i], sp.coffee_ring_mobility_01, bn);
      if (sp.channel_weights[ch_idx(ClothResidueChannel::UrineUrochrome)] > 0.0f) {
        urine_osmolarity_01_[i] = lerpf(urine_osmolarity_01_[i], sp.urine_osmolarity_01, bn);
      }
      liquid_vol_m3_d_[i] = cur_v; wetness_01_[i] = clamp01(sat[i]); external_evap_buf_[i] = 0.0;
    } else if (prev_v > cur_v + 1e-14) {
      external_evap_buf_[i] = prev_v - cur_v;
    } else {
      external_evap_buf_[i] = 0.0; wetness_01_[i] = clamp01(sat[i]);
    }
  }
  total_solute_deposited_ug_ += added_ug;
  step_evaporation_substep(std::max(0.0f, dt_s), env, &external_evap_buf_);
  sim_time_s_ += static_cast<double>(std::max(0.0f, dt_s));
  refresh_optics_and_mechanics();
  return true;
}

void ClothResidueSoilingSystem::step_evaporation_substep(
    float dt_s, const ClothEvaporationEnvironment& env, const std::vector<double>* ext_evap) {
  if (nv_ == 0u) return;
  const float ring_str = clamp01(env.coffee_ring_strength_01) * std::max(0.0f, config_.coffee_ring_transport_gain);
  const float base_flux = (ext_evap == nullptr) ? eval_ambient_evap_flux_m_s(chemistry_, env) : 0.0f;
  auto vertex_evap = [&](size_t i, double vol) noexcept -> double {
    return (ext_evap != nullptr)
               ? std::clamp((*ext_evap)[i], 0.0, vol)
               : std::min(vol, static_cast<double>(base_flux) * static_cast<double>(vertex_area_m2_[i]) *
                                   (1.0 + 0.65 * static_cast<double>(rim_exposure_buf_[i])) * static_cast<double>(dt_s));
  };

  // Pass 1: Contact-line perimeter exposure b_i on active wet vertices.
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const float si = wetness_01_[i];
      const uint32_t eb = adj_offsets_[i], ee = adj_offsets_[i + 1u];
      if (liquid_vol_m3_d_[i] <= 1e-14 || si <= 1e-4f || ee <= eb) { rim_exposure_buf_[i] = ring_pot_a_[i] = 0.0f; continue; }
      float ds = 0.0f; const float is = 1.0f / std::max(0.05f, si);
      for (uint32_t sl = eb; sl < ee; ++sl) { const float sj = wetness_01_[adj_neighbors_[sl]]; if (sj < si) ds += (si - sj) * is; }
      rim_exposure_buf_[i] = ring_pot_a_[i] = clamp01((ds / static_cast<float>(ee - eb)) * 2.40f);
    }
  }, 256u);

  // Pass 2-4: Deegan (1997) radial capillary potential & exact-conservation CSR edge transport.
  if (ring_str > 1e-5f) {
    for (int it = 0; it < 6; ++it) {
      run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (liquid_vol_m3_d_[i] <= 1e-14 || wetness_01_[i] <= 1e-4f) { ring_pot_b_[i] = 0.0f; continue; }
          float ns = 0.0f; uint32_t nc = 0u;
          for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl) {
            const uint32_t nb = adj_neighbors_[sl];
            if (liquid_vol_m3_d_[nb] > 1e-14 && wetness_01_[nb] > 1e-4f) { ns += ring_pot_a_[nb]; ++nc; }
          }
          ring_pot_b_[i] = std::max(rim_exposure_buf_[i], (nc > 0u) ? (0.86f * ns / static_cast<float>(nc)) : 0.0f);
        }
      }, 256u);
      ring_pot_a_.swap(ring_pot_b_);
    }

    const bool move_w = (ext_evap == nullptr);
    run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
      for (size_t u = b; u < e; ++u) {
        const uint32_t eb = adj_offsets_[u], ee = adj_offsets_[u + 1u];
        const double vu = liquid_vol_m3_d_[u]; const float pu = ring_pot_a_[u];
        const size_t dbase = u * kClothResidueMassChannelCount;
        bool has_d = false;
        for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) if (dissolved_mass_ug_d_[dbase + c] > 1e-15) { has_d = true; break; }
        if (vu <= 1e-14 || !has_d || ee <= eb) {
          for (uint32_t sl = eb; sl < ee; ++sl) {
            edge_water_flux_m3_[sl] = 0.0;
            for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) edge_flux_ug_[static_cast<size_t>(sl) * kClothResidueMassChannelCount + c] = 0.0;
          }
          continue;
        }
        const double evap_adv = std::clamp(vertex_evap(u, vu) / std::max(1e-14, std::max(vu, 0.20 * static_cast<double>(max_pore_volume_m3_[u]))), 0.0, 0.35);
        const double gain = static_cast<double>(ring_str) * static_cast<double>(coffee_ring_mobility_01_[u]) * (evap_adv * 9.0);
        double wsum = 0.0;
        for (uint32_t sl = eb; sl < ee; ++sl) {
          const uint32_t v = adj_neighbors_[sl]; const float pv = ring_pot_a_[v];
          if (liquid_vol_m3_d_[v] > 1e-14 && wetness_01_[v] > 1e-4f && pv > pu + 1e-5f) {
            wsum += gain * static_cast<double>(pv - pu) * (static_cast<double>(adj_edge_width_[sl]) / static_cast<double>(std::max(1e-5f, adj_edge_len_[sl])));
          }
        }
        const double cap = (wsum > 0.42) ? (0.42 / wsum) : 1.0;
        for (uint32_t sl = eb; sl < ee; ++sl) {
          const size_t fb = static_cast<size_t>(sl) * kClothResidueMassChannelCount;
          const uint32_t v = adj_neighbors_[sl]; const float pv = ring_pot_a_[v];
          if (wsum > 1e-14 && liquid_vol_m3_d_[v] > 1e-14 && wetness_01_[v] > 1e-4f && pv > pu + 1e-5f) {
            const double fuv = gain * static_cast<double>(pv - pu) *
                               (static_cast<double>(adj_edge_width_[sl]) / static_cast<double>(std::max(1e-5f, adj_edge_len_[sl]))) * cap;
            edge_water_flux_m3_[sl] = move_w ? (vu * fuv * 0.48) : 0.0;
            for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
              edge_flux_ug_[fb + c] = dissolved_mass_ug_d_[dbase + c] * fuv * static_cast<double>(kChannelMobility[c]);
            }
          } else {
            edge_water_flux_m3_[sl] = 0.0;
            for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) edge_flux_ug_[fb + c] = 0.0;
          }
        }
      }
    }, 256u);

    run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
      for (size_t u = b; u < e; ++u) {
        const uint32_t eb = adj_offsets_[u], ee = adj_offsets_[u + 1u];
        const size_t dbase = u * kClothResidueMassChannelCount;
        for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
          double net = 0.0;
          for (uint32_t sl = eb; sl < ee; ++sl) {
            net += edge_flux_ug_[static_cast<size_t>(adj_rev_slot_[sl]) * kClothResidueMassChannelCount + c] -
                   edge_flux_ug_[static_cast<size_t>(sl) * kClothResidueMassChannelCount + c];
          }
          dissolved_mass_ug_d_[dbase + c] = std::max(0.0, dissolved_mass_ug_d_[dbase + c] + net);
        }
        if (move_w) {
          double wn = 0.0;
          for (uint32_t sl = eb; sl < ee; ++sl) wn += edge_water_flux_m3_[adj_rev_slot_[sl]] - edge_water_flux_m3_[sl];
          liquid_vol_m3_d_[u] = std::max(0.0, liquid_vol_m3_d_[u] + wn);
        }
      }
    }, 256u);
  }

  // Pass 5: Evaporation, solute precipitation to persistent dry mass & air oxidation.
  const float delta_h = (dt_s > 0.0f) ? ((dt_s / 3600.0f) * std::max(0.0f, config_.oxidation_rate_scale)) : 0.0f;
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const size_t base = i * kClothResidueMassChannelCount;
      const double old_v = liquid_vol_m3_d_[i];
      if (old_v > 1e-14) {
        const double evap_v = vertex_evap(i, old_v), new_v = old_v - evap_v;
        const bool dry = (new_v <= 1e-14);
        const double pf = dry ? 1.0 : std::clamp((evap_v / old_v) * (0.14 + 0.86 * static_cast<double>(rim_exposure_buf_[i])), 0.0, 1.0);
        double precip = 0.0, add_br = 0.0;
        const double old_br = dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::MucinProteinFilm)] +
                              dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)];
        for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
          const double cur = dissolved_mass_ug_d_[base + c];
          if (cur <= 0.0) continue;
          const double dm = dry ? cur : (cur * pf);
          dissolved_mass_ug_d_[base + c] = dry ? 0.0 : std::max(0.0, cur - dm);
          dry_mass_ug_d_[base + c] += dm; precip += dm;
          if (c == ch_idx(ClothResidueChannel::MucinProteinFilm) || c == ch_idx(ClothResidueChannel::BloodHemoglobin)) add_br += dm;
        }
        if (add_br > 1e-9 && crust_flex_softening_01_[i] > 0.0f) {
          crust_flex_softening_01_[i] *= static_cast<float>(old_br / std::max(1e-9, old_br + add_br));
        }
        if (precip > 1e-9 && rim_exposure_buf_[i] > 0.10f) {
          const float rg = (1.0f - std::exp(-static_cast<float>(precip / static_cast<double>(vertex_area_cm2_[i])) / 75.0f)) * rim_exposure_buf_[i];
          coffee_ring_rim_01_[i] = clamp01(coffee_ring_rim_01_[i] + (1.0f - coffee_ring_rim_01_[i]) * rg);
        }
        liquid_vol_m3_d_[i] = dry ? 0.0 : new_v;
        wetness_01_[i] = dry ? 0.0f : clamp01(static_cast<float>(new_v / static_cast<double>(max_pore_volume_m3_[i])));
      } else {
        for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
          if (dissolved_mass_ug_d_[base + c] > 0.0) { dry_mass_ug_d_[base + c] += dissolved_mass_ug_d_[base + c]; dissolved_mass_ug_d_[base + c] = 0.0; }
        }
        liquid_vol_m3_d_[i] = 0.0; wetness_01_[i] = 0.0f;
      }
      age_organic_oxidation(i, delta_h, dry_mass_ug_d_, dissolved_mass_ug_d_, oxidation_age_hours_, blood_oxidation_01_);
    }
  }, 256u);
}

void ClothResidueSoilingSystem::step_evaporation_and_deposition(
    float dt_s, const ClothEvaporationEnvironment& env, const ClothWettingSolver* ws) {
  if (nv_ == 0u || dt_s <= 0.0f || !std::isfinite(dt_s)) return;
  if (ws != nullptr) { (void)sync_from_wetting_solver(*ws, dt_s, env); return; }
  const uint32_t ns = std::clamp(static_cast<uint32_t>(std::ceil(dt_s / clampf(config_.max_evap_substep_s, 0.5f, 300.0f))),
                                 1u, std::max(1u, config_.max_substeps_per_call));
  const float sub_dt = dt_s / static_cast<float>(ns);
  for (uint32_t s = 0u; s < ns; ++s) step_evaporation_substep(sub_dt, env, nullptr);
  sim_time_s_ += static_cast<double>(dt_s);
  refresh_optics_and_mechanics();
}

void ClothResidueSoilingSystem::advance_oxidation_hours(float delta_hours) {
  if (nv_ == 0u || delta_hours <= 0.0f || !std::isfinite(delta_hours)) return;
  const float dh = delta_hours * std::max(0.0f, config_.oxidation_rate_scale);
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      age_organic_oxidation(i, dh, dry_mass_ug_d_, dissolved_mass_ug_d_, oxidation_age_hours_, blood_oxidation_01_);
    }
  }, 256u);
  sim_time_s_ += static_cast<double>(delta_hours) * 3600.0;
  refresh_optics_and_mechanics();
}

// 6. Mechanical Flex Softening & Floor/Surface Dirt Transfer

void ClothResidueSoilingSystem::apply_mechanical_flex_softening(
    float flex_intensity_01, uint32_t flex_cycles, const std::array<float, 3>* center_m, float radius_m) {
  if (nv_ == 0u || flex_intensity_01 <= 0.0f || flex_cycles == 0u) return;
  const float intensity = clamp01(flex_intensity_01), cycles = static_cast<float>(std::min(flex_cycles, 500u));
  const bool loc = (center_m != nullptr && radius_m > 1e-5f);
  const V3 ctr = loc ? to_v3(*center_m) : V3{}; const float rad = loc ? radius_m : 1.0f;
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      float w = 1.0f;
      if (loc) { const float d = len3(to_v3(positions_[i]) - ctr); if (d >= rad) continue; w = 1.0f - smoothstep01(0.40f * rad, rad, d); }
      const float frac = 1.0f - std::exp(-0.42f * intensity * cycles * w);
      crust_flex_softening_01_[i] = clampf(crust_flex_softening_01_[i] + (kMaxFlexSoftening01 - crust_flex_softening_01_[i]) * frac, 0.0f, kMaxFlexSoftening01);
    }
  }, 256u);
  refresh_optics_and_mechanics();
}

SurfaceContactSoilingReport ClothResidueSoilingSystem::apply_floor_or_surface_soiling(
    const SurfaceSoilingContactSpec& spec,
    const std::vector<float>* custom_positions_xyz,
    const std::vector<float>* custom_contact_weights_01) {
  SurfaceContactSoilingReport rep{};
  const float dust_load = clamp01(spec.floor_dust_load_01);
  if (nv_ == 0u || dust_load <= 1e-6f || spec.contact_duration_s <= 0.0f) return rep;
  const bool use_cpos = (custom_positions_xyz != nullptr && custom_positions_xyz->size() == nv_ * 3u);
  const bool use_cmask = (spec.use_custom_contact_mask && custom_contact_weights_01 != nullptr && custom_contact_weights_01->size() == nv_);
  const float band = std::max(1e-4f, spec.contact_band_m), fmoist = clamp01(spec.floor_moisture_01);
  const float wmult = clampf(spec.wet_pickup_multiplier, 1.0f, 6.0f), ofrac = clamp01(spec.organic_mud_fraction_01);
  const float time_k = 1.0f - std::exp(-(0.32f + 0.90f * clamp01(spec.sliding_rub_01)) * spec.contact_duration_s / 3.8f);

  std::vector<double> add_d(nv_, 0.0), add_o(nv_, 0.0); std::vector<uint8_t> hit(nv_, 0u);
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      float wc = 0.0f;
      if (use_cmask) wc = clamp01((*custom_contact_weights_01)[i]);
      else {
        const float y = use_cpos ? (*custom_positions_xyz)[i * 3u + 1u] : positions_[i][1];
        if (y <= spec.floor_y_m + band) wc = (y <= spec.floor_y_m + 0.002f) ? 1.0f : (0.35f + 0.65f * clamp01(1.0f - (y - spec.floor_y_m) / band));
      }
      if (wc <= 1e-5f) continue;
      hit[i] = 1u;
      const size_t base = i * kClothResidueMassChannelCount;
      const float seb = static_cast<float>(dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::SebumSkinLipid)] / static_cast<double>(vertex_area_cm2_[i]));
      const float wm = 1.0f + (wmult - 1.0f) * std::pow(clamp01(std::max(wetness_01_[i], fmoist * 0.75f)), 0.72f);
      const double tot = static_cast<double>(88.0f * dust_load * wc * (0.70f + 0.30f * clamp01(-normals_[i][1])) * wm *
                                             (1.0f + 0.22f * clamp01(seb / 140.0f)) * time_k) * static_cast<double>(vertex_area_cm2_[i]);
      const double d_ug = tot * static_cast<double>(1.0f - ofrac), o_ug = tot - d_ug;
      dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::DustFloorChalk)] += d_ug;
      if (o_ug > 0.0) dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::FecalOrganicSoil)] += o_ug;
      add_d[i] = d_ug; add_o[i] = o_ug;
    }
  }, 256u);

  double wet_sum = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    if (hit[i] == 0u) continue;
    ++rep.contacting_vertex_count; wet_sum += static_cast<double>(wetness_01_[i]);
    rep.dust_transferred_ug += add_d[i]; rep.organic_transferred_ug += add_o[i];
    rep.peak_added_dust_ug_cm2 = std::max(rep.peak_added_dust_ug_cm2, static_cast<float>(add_d[i] / static_cast<double>(vertex_area_cm2_[i])));
  }
  if (rep.contacting_vertex_count > 0u) rep.mean_contact_wetness_01 = static_cast<float>(wet_sum / static_cast<double>(rep.contacting_vertex_count));
  total_solute_deposited_ug_ += rep.dust_transferred_ug + rep.organic_transferred_ug;
  refresh_optics_and_mechanics();
  return rep;
}

// 7. Multi-Hour Adult Daily Wear Accumulation (Ages 18-95y)

DailyWearReport ClothResidueSoilingSystem::simulate_daily_wear_hours(
    const DailyWearSpec& spec, const ClothEvaporationEnvironment& dry_env) {
  DailyWearReport rep{};
  if (nv_ == 0u || spec.duration_hours <= 0.0f || !std::isfinite(spec.duration_hours)) return rep;

  const float hours = clampf(spec.duration_hours, 0.05f, 168.0f);
  const float age = clampf(spec.adult_age_years, kClothSoilingMinAdultAgeYears, kClothSoilingMaxAdultAgeYears);
  const float act = clamp01(spec.activity_level_01), dust_exp = clamp01(spec.dust_exposure_01);
  const float temp_b = clampf(1.0f + 0.065f * (spec.ambient_temp_c - 21.0f), 0.55f, 2.60f);
  const float seb_sc = clampf(spec.sebum_rate_scale, 0.0f, 3.0f);
  const float age_u = (age - kClothSoilingMinAdultAgeYears) / (kClothSoilingMaxAdultAgeYears - kClothSoilingMinAdultAgeYears);
  const float age_seb = lerpf(1.0f, 0.42f, std::pow(age_u, 1.15f)), age_swt = lerpf(1.0f, 0.72f, age_u);
  const float swt_conc = clampf(evaluate_biofluid_residue_spec(bs::BioFluidKind::EccrineSweat, spec.biofluid_mod).solute_mass_fraction / 0.0070f, 0.65f, 1.50f);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const float disch_01 = clamp01(spec.physiological_discharge_01), menses_01 = clamp01(spec.menstrual_spotting_01);
  const BioFluidResidueSpec v_sp = evaluate_biofluid_residue_spec(bs::BioFluidKind::VestibularLubrication, spec.biofluid_mod);
  const BioFluidResidueSpec m_sp = evaluate_biofluid_residue_spec(bs::BioFluidKind::MenstrualFluid, spec.biofluid_mod);
  const auto v_wd = normalize_channel_weights_d(v_sp.channel_weights), m_wd = normalize_channel_weights_d(m_sp.channel_weights);
  const float estro = clampf(spec.biofluid_mod.estrogen_status_01, 0.15f, 1.0f);
  const float acid_u = clamp01((5.15f - clampf(spec.secretion_ph, 3.50f, 7.20f)) / 1.35f);
  const float dye_susc = chemistry_.is_reactive_dyed_cotton ? clamp01((chemistry_.dye_darkness_01() - 0.12f) / 0.72f) : 0.0f;
#endif

  std::vector<double> added_v(nv_ * kClothResidueMassChannelCount, 0.0);
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const float gw = gusset_weight_01_[i]; const double acm2 = static_cast<double>(vertex_area_cm2_[i]);
      const size_t base = i * kClothResidueMassChannelCount;
      float rs = 0.85f, rw = 1.20f, rm = 0.22f, rd = 0.20f;
      switch (vertex_zones_[i]) {
        case GarmentWearZone::GeneralFabric: break;
        case GarmentWearZone::GussetCrotch:
          rs = 3.10f * (0.40f + 0.60f * gw); rw = 3.40f * (0.40f + 0.60f * gw); rm = 3.20f * (0.35f + 0.65f * gw); rd = 0.10f; break;
        case GarmentWearZone::WaistbandCollarCuff: rs = 4.40f; rw = 3.60f; rm = 0.55f; rd = 0.30f; break;
        case GarmentWearZone::AxillaUnderarm:      rs = 2.60f; rw = 14.5f; rm = 0.45f; rd = 0.15f; break;
        case GarmentWearZone::PlantarFootHeel:     rs = 1.40f; rw = 12.0f; rm = 0.85f; rd = 3.20f; break;
        case GarmentWearZone::LowerHemFloorEdge:   rs = 0.45f; rw = 0.80f; rm = 0.15f; rd = 3.80f; break;
      }
      const double d_seb = static_cast<double>(rs * seb_sc * age_seb * hours) * acm2;
      const double d_swt = static_cast<double>(rw * (0.45f + 1.80f * act) * temp_b * age_swt * swt_conc * hours) * acm2;
      const double d_muc = static_cast<double>(rm * hours) * acm2, d_dst = static_cast<double>(rd * dust_exp * hours) * acm2;
      dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::SebumSkinLipid)] += d_seb;
      dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::DustFloorChalk)] += d_dst;
      dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::SweatSaltUrea)] += d_swt;
      dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::MucinProteinFilm)] += d_muc;
      added_v[base + ch_idx(ClothResidueChannel::SebumSkinLipid)] += d_seb;
      added_v[base + ch_idx(ClothResidueChannel::DustFloorChalk)] += d_dst;
      added_v[base + ch_idx(ClothResidueChannel::SweatSaltUrea)] += d_swt;
      added_v[base + ch_idx(ClothResidueChannel::MucinProteinFilm)] += d_muc;
      double wear_liq = (d_swt + d_muc) * 1.0e-9 / 0.015 / 1005.0;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      if (gw > 0.02f && disch_01 > 1e-4f) {
        const double p_ug = static_cast<double>(6.8f * disch_01 * gw * (0.45f + 0.55f * estro) * hours) * acm2;
        distribute_mass_channels_exact(&dissolved_mass_ug_d_[base], p_ug, v_wd);
        distribute_mass_channels_exact(&added_v[base], p_ug, v_wd);
        wear_liq += p_ug * 1.0e-9 / std::max(0.015, static_cast<double>(v_sp.solute_mass_fraction)) / static_cast<double>(v_sp.density_kg_m3);
        if (spec.enable_acidic_dye_bleaching && acid_u > 1e-4f && dye_susc > 1e-4f) {
          const float df = 1.0f - std::exp(-0.0095f * hours * acid_u * dye_susc * gw * disch_01 * estro);
          acidic_dye_bleach_01_[i] = clamp01(acidic_dye_bleach_01_[i] + (1.0f - acidic_dye_bleach_01_[i]) * df);
        }
      }
      if (gw > 0.05f && menses_01 > 1e-4f) {
        const double m_ug = static_cast<double>(22.0f * menses_01 * gw * hours) * acm2;
        distribute_mass_channels_exact(&dissolved_mass_ug_d_[base], m_ug, m_wd);
        distribute_mass_channels_exact(&added_v[base], m_ug, m_wd);
        wear_liq += m_ug * 1.0e-9 / std::max(0.05, static_cast<double>(m_sp.solute_mass_fraction)) / static_cast<double>(m_sp.density_kg_m3);
      }
#endif
      liquid_vol_m3_d_[i] = std::min(static_cast<double>(max_pore_volume_m3_[i]) * 1.10,
                                     liquid_vol_m3_d_[i] + std::min(wear_liq, static_cast<double>(max_pore_volume_m3_[i]) * 0.85));
      wetness_01_[i] = clamp01(static_cast<float>(liquid_vol_m3_d_[i] / static_cast<double>(max_pore_volume_m3_[i])));
      coffee_ring_mobility_01_[i] = 0.78f;
    }
  }, 256u);

  for (size_t i = 0u; i < nv_; ++i) {
    for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
      const double a = added_v[i * kClothResidueMassChannelCount + c];
      rep.mass_added_ug[c] += a; rep.total_mass_added_ug += a;
    }
  }
  total_solute_deposited_ug_ += rep.total_mass_added_ug;

  advance_oxidation_hours(0.40f * hours);
  if (spec.dry_after_wear) {
    ClothEvaporationEnvironment e = dry_env; e.evaporation_rate_scale = std::max(0.25f, dry_env.evaporation_rate_scale);
    step_evaporation_and_deposition(6.0f * 3600.0f, e, nullptr);
  } else {
    refresh_optics_and_mechanics();
  }

  rep.simulated_hours = hours; rep.clamped_adult_age_years = age;
  double ga = 0.0, gm = 0.0, gs = 0.0, cs = 0.0;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  double gb = 0.0;
#endif
  for (size_t i = 0u; i < nv_; ++i) {
    rep.max_crust_stiffness = std::max(rep.max_crust_stiffness, crust_stiffness_mult_[i]);
    cs += static_cast<double>(cleanliness_01_[i]);
    if (vertex_zones_[i] == GarmentWearZone::GussetCrotch || gusset_weight_01_[i] >= 0.25f) {
      const double acm2 = static_cast<double>(vertex_area_cm2_[i]); const size_t base = i * kClothResidueMassChannelCount;
      ga += acm2;
      gm += dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::MucinProteinFilm)] + dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::MucinProteinFilm)];
      gs += dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::SebumSkinLipid)] + dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::SebumSkinLipid)];
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      gb += static_cast<double>(acidic_dye_bleach_01_[i]) * acm2;
      rep.gusset_max_acidic_bleach_01 = std::max(rep.gusset_max_acidic_bleach_01, acidic_dye_bleach_01_[i]);
#endif
    }
  }
  rep.mean_cleanliness_01 = static_cast<float>(cs / static_cast<double>(nv_));
  if (ga > 1e-12) {
    rep.gusset_mean_mucin_ug_cm2 = static_cast<float>(gm / ga); rep.gusset_mean_sebum_ug_cm2 = static_cast<float>(gs / ga);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    rep.gusset_mean_acidic_bleach_01 = static_cast<float>(gb / ga);
#endif
  }
  return rep;
}

// 8. Laundry & Hand-Wash Chemistry Engine

void ClothResidueSoilingSystem::apply_wash_stage(
    float water_temp_c, float detergent_01, float enzyme_01,
    float agitation_01, float duration_min, bool allow_thermal_fixation) {
  const float temp = clampf(water_temp_c, 10.0f, 90.0f);
  const float temp_u = clamp01((temp - 15.0f) / 45.0f), hot_u = clamp01((temp - 38.0f) / 22.0f);
  const float det = clamp01(detergent_01), eff_enz = clamp01(enzyme_01) * (1.0f - 0.65f * hot_u);
  const float agit = clamp01(agitation_01);
  const float time_k = 1.0f - std::exp(-(clampf(duration_min, 0.5f, 180.0f) / 10.5f) * (0.50f + 0.85f * agit));
  const float oil_hold = 1.0f - 0.08f * (1.0f - clamp01(chemistry_.fiber_hydrophilicity_01));

  std::vector<double> rem_v(nv_, 0.0);
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const size_t base = i * kClothResidueMassChannelCount;
      const double b_tot = dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)] +
                           dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)];
      if (allow_thermal_fixation && hot_u > 1e-4f && b_tot > 1e-9) {
        const float fr = hot_u * hot_u * (0.76f + 0.14f * time_k);
        blood_thermal_fixation_01_[i] = clamp01(blood_thermal_fixation_01_[i] + (1.0f - blood_thermal_fixation_01_[i]) * fr);
        blood_oxidation_01_[i] = std::max(blood_oxidation_01_[i], 0.74f * hot_u);
      }
      const float bf = blood_thermal_fixation_01_[i], ap = 0.07f * clamp01(oxidation_age_hours_[i] / 72.0f);
      const float cold_b = clamp01((0.54f + 0.24f * det + 0.21f * eff_enz - 0.10f * blood_oxidation_01_[i] * (1.0f - 0.80f * eff_enz)) * (0.66f + 0.34f * time_k));
      const std::array<float, kClothResidueMassChannelCount> rem = {
          clamp01((0.88f + 0.105f * det + 0.015f * temp_u) * (0.74f + 0.26f * time_k)),
          clamp01(((0.09f + 0.09f * agit + 0.08f * temp_u) * (1.0f - 0.50f * det) + det * (0.76f + 0.14f * temp_u + 0.06f * eff_enz)) * oil_hold * (0.58f + 0.42f * time_k)),
          clamp01((0.50f + 0.34f * det + 0.15f * eff_enz + 0.01f * temp_u - ap * (1.0f - 0.85f * eff_enz)) * (0.66f + 0.34f * time_k)),
          clamp01((1.0f - bf) * cold_b + bf * (0.05f + 0.11f * det + 0.14f * eff_enz) * time_k),
          clamp01((0.76f + 0.18f * det + 0.05f * eff_enz + 0.01f * temp_u) * (0.72f + 0.28f * time_k)),
          clamp01((0.42f + 0.38f * det + 0.13f * eff_enz + 0.05f * agit + 0.02f * temp_u) * (0.60f + 0.40f * time_k)),
          clamp01((0.46f + 0.43f * det + 0.09f * agit + 0.02f * temp_u) * (0.58f + 0.42f * time_k)),
      };
      double vp = 0.0, va = 0.0, vr = 0.0;
      for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
        const double tc = dry_mass_ug_d_[base + c] + dissolved_mass_ug_d_[base + c];
        vp += tc; if (tc <= 0.0) continue;
        const double pc = tc * (1.0 - static_cast<double>(rem[c]));
        vr += (tc - pc); va += pc; dry_mass_ug_d_[base + c] = pc; dissolved_mass_ug_d_[base + c] = 0.0;
      }
      rem_v[i] = vr;
      coffee_ring_rim_01_[i] *= ((vp > 1e-12) ? clamp01(static_cast<float>(va / vp)) : 0.0f) * (0.65f + 0.35f * bf);
      crust_flex_softening_01_[i] = 0.0f;
      if (va <= 1e-9) oxidation_age_hours_[i] = 0.0f;
    }
  }, 256u);
  for (size_t i = 0u; i < nv_; ++i) total_solute_washed_out_ug_ += rem_v[i];
}

LaundryWashReport ClothResidueSoilingSystem::wash_garment(const LaundryWashSpec& spec) {
  LaundryWashReport rep{};
  if (nv_ == 0u) return rep;
  auto snapshot = [&](std::array<double, kClothResidueMassChannelCount>& ch_m, double& tot_m,
                      float& mean_fix, float& mean_cl, uint32_t& b_cnt, bool count_b, float* mean_bl) {
    double fx = 0.0, cl = 0.0, bl = 0.0;
    for (size_t i = 0u; i < nv_; ++i) {
      const size_t base = i * kClothResidueMassChannelCount;
      for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
        const double m = dry_mass_ug_d_[base + c] + dissolved_mass_ug_d_[base + c];
        ch_m[c] += m; tot_m += m;
      }
      const double bm = dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)] +
                        dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)];
      if (count_b) { if (bm > 1e-9) { fx += static_cast<double>(blood_thermal_fixation_01_[i]); ++b_cnt; } }
      else if (b_cnt > 0u && (bm > 1e-12 || blood_thermal_fixation_01_[i] > 0.0f)) fx += static_cast<double>(blood_thermal_fixation_01_[i]);
      cl += static_cast<double>(cleanliness_01_[i]);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      bl += static_cast<double>(acidic_dye_bleach_01_[i]);
#endif
    }
    mean_fix = (b_cnt > 0u) ? static_cast<float>(fx / static_cast<double>(b_cnt)) : 0.0f;
    mean_cl = static_cast<float>(cl / static_cast<double>(nv_));
    if (mean_bl != nullptr) *mean_bl = static_cast<float>(bl / static_cast<double>(nv_));
  };

  uint32_t b_cnt = 0u;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  snapshot(rep.pre_wash_mass_ug, rep.total_pre_wash_mass_ug, rep.mean_blood_thermal_fixation_before,
           rep.mean_cleanliness_before, b_cnt, true, &rep.mean_acidic_bleach_before);
#else
  snapshot(rep.pre_wash_mass_ug, rep.total_pre_wash_mass_ug, rep.mean_blood_thermal_fixation_before,
           rep.mean_cleanliness_before, b_cnt, true, nullptr);
#endif
  if (spec.cold_pre_rinse) {
    apply_wash_stage(20.0f, spec.detergent_01 * 0.35f, spec.enzymatic_stain_remover_01 * 0.55f,
                     std::max(0.40f, spec.agitation_01 * 0.70f), 8.0f, false);
  }
  apply_wash_stage(spec.water_temp_c, spec.detergent_01, spec.enzymatic_stain_remover_01, spec.agitation_01, spec.duration_min, true);
  for (size_t i = 0u; i < nv_; ++i) {
    liquid_vol_m3_d_[i] = spec.dry_after_wash ? 0.0 : (static_cast<double>(max_pore_volume_m3_[i]) * 0.45);
    wetness_01_[i] = spec.dry_after_wash ? 0.0f : 0.45f;
  }
  sim_time_s_ += static_cast<double>(clampf(spec.duration_min, 0.5f, 180.0f)) * 60.0;
  refresh_optics_and_mechanics();
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  snapshot(rep.post_wash_mass_ug, rep.total_post_wash_mass_ug, rep.mean_blood_thermal_fixation_after,
           rep.mean_cleanliness_after, b_cnt, false, &rep.mean_acidic_bleach_after);
#else
  snapshot(rep.post_wash_mass_ug, rep.total_post_wash_mass_ug, rep.mean_blood_thermal_fixation_after,
           rep.mean_cleanliness_after, b_cnt, false, nullptr);
#endif
  for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
    rep.removal_fraction_01[c] = (rep.pre_wash_mass_ug[c] > 1e-12)
        ? clamp01(static_cast<float>((rep.pre_wash_mass_ug[c] - rep.post_wash_mass_ug[c]) / rep.pre_wash_mass_ug[c]))
        : 0.0f;
  }
  return rep;
}

// 9. Derived Mechanics, Optics, Mesh Export & Telemetry

void ClothResidueSoilingSystem::update_vertex_derived_state_range(size_t begin, size_t end) {
  for (size_t i = begin; i < end; ++i) {
    ClothResidueVertexState st = sample_vertex(static_cast<uint32_t>(i));
    st.crust_stiffness_multiplier = eval_crust_stiffness_multiplier(
        st.dry_mass_ug_cm2, st.wetness_01, st.crust_flex_softening_01, st.blood_thermal_fixation_01);
    st.cleanliness_01 = eval_cleanliness_01(st);
    crust_stiffness_mult_[i] = st.crust_stiffness_multiplier; cleanliness_01_[i] = st.cleanliness_01;
    const ClothSoilingOpticsSample opt = evaluate_soiled_cloth_optics(chemistry_, st);
    effective_albedo_rgb_[i] = opt.effective_albedo_rgb; albedo_luma_scale_[i] = opt.albedo_luma_scale;
    effective_roughness_[i] = opt.effective_roughness; effective_bending_scale_[i] = opt.effective_bending_scale;
    stain_visibility_01_[i] = opt.stain_visibility_01;
  }
}

void ClothResidueSoilingSystem::refresh_optics_and_mechanics() {
  if (nv_ == 0u) return;
  run_parallel_range(0u, nv_, [&](size_t b, size_t e) { update_vertex_derived_state_range(b, e); }, 256u);
}

bool ClothResidueSoilingSystem::apply_soiling_to_mesh(bs::anatomy::ProceduralBoneMesh& m) const {
  if (nv_ == 0u || m.positions.size() != nv_ * 3u) return false;
  m.vertex_ao.resize(nv_);
  const float white_w = smoothstep01(0.75f, 0.90f, 1.0f - chemistry_.dye_darkness_01());
  bool any_opt = false;
  std::vector<float> vis_uv(nv_, 0.0f), tint_a(nv_, 0.0f);
  std::vector<uint8_t> has_t(nv_, 0u);
  double tv_sum = 0.0, tw_sum = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    const float wet = clamp01(wetness_01_[i]);
    const float rim = clamp01(coffee_ring_rim_01_[i]);
    const float stv = clamp01(stain_visibility_01_[i]);
    const size_t base = i * kClothResidueMassChannelCount;
    const float inv_a = 1.0f / std::max(1e-6f, vertex_area_cm2_[i]);
    const float m_bld = static_cast<float>((dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)] +
                                            dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::BloodHemoglobin)]) * inv_a);
    const float m_uri = static_cast<float>((dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::UrineUrochrome)] +
                                            dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::UrineUrochrome)]) * inv_a);
    const float m_seb = static_cast<float>((dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::SebumSkinLipid)] +
                                            dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::SebumSkinLipid)]) * inv_a);
    const float m_muc = static_cast<float>((dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::MucinProteinFilm)] +
                                            dissolved_mass_ug_d_[base + ch_idx(ClothResidueChannel::MucinProteinFilm)]) * inv_a);
    const float m_org = static_cast<float>((dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::FecalOrganicSoil)] +
                                            dry_mass_ug_d_[base + ch_idx(ClothResidueChannel::DustFloorChalk)]) * inv_a);
    const float b_cov = 1.0f - std::exp(-m_bld / 45.0f);
    // Exclude baseline trace daily-wear sebum (< 28 ug/cm^2) so clear watery/mucin wetting never trips dark olive-brown `uv.y < 0`.
    const float seb_exc = std::max(0.0f, m_seb - 28.0f);
    const float pig_cov = 1.0f - std::exp(-(m_uri * 1.15f + seb_exc * 0.48f + m_org * 1.35f) / 115.0f);
    float ao_sc = clampf(albedo_luma_scale_[i], 0.18f, 1.35f);
    if (white_w > 0.0f && wet > 0.05f && b_cov < 0.12f && pig_cov < 0.10f) {
      // Prevent GPU double-darkening when vertex_uv.x already drives translucent wet-white-cotton KM shading.
      ao_sc = lerpf(ao_sc, std::max(ao_sc, 0.86f), white_w * clamp01(wet * 2.0f));
    }
    m.vertex_ao[i] = to_u8((static_cast<float>(base_vertex_ao_[i]) / 255.0f) * ao_sc);
    const float rim_eff = rim * (1.0f - 0.65f * wet) * (1.0f - std::exp(-(m_muc + m_uri + seb_exc + m_bld + m_org) / 40.0f));
    const float dry_eff = clamp01(stv * 0.72f + rim_eff * 0.56f);
    const float eff = clamp01(std::max(wet, dry_eff));
    vis_uv[i] = eff;
    if (eff > 1e-3f) {
      any_opt = true;
      float tc = 0.0f;
      const float muc_dry = (1.0f - std::exp(-m_muc / 260.0f)) * clamp01(1.0f - 1.25f * wet);
      if (b_cov > 0.12f && b_cov >= pig_cov * 0.75f) {
        tc = clampf(0.35f + 0.65f * b_cov, 0.25f, 1.0f);
      } else if (pig_cov > 0.10f) {
        const float dry_w = clamp01(1.0f - 0.82f * std::pow(wet, 0.75f));
        const float warm_t = clamp01(pig_cov * (0.20f + 0.80f * dry_w) + rim_eff * pig_cov * 0.42f);
        tc = (warm_t > 0.05f) ? -clampf(warm_t * 0.82f, 0.04f, 0.90f) : 0.0f;
      } else {
        const float ivory_t = clamp01(muc_dry * (0.02f + 0.03f * rim));
        tc = (ivory_t > 0.015f) ? -clampf(ivory_t, 0.01f, 0.05f) : 0.0f;
      }
      tint_a[i] = tc;
      has_t[i] = 1u;
      tv_sum += static_cast<double>(tc) * static_cast<double>(eff);
      tw_sum += static_cast<double>(eff);
    }
  }
  if (any_opt) {
    std::vector<float> tint_b = tint_a;
    std::vector<uint8_t> has_b = has_t;
    for (int pass = 0; pass < 3; ++pass) {
      for (size_t i = 0u; i < nv_; ++i) {
        if (has_t[i] != 0u) continue;
        float acc = 0.0f;
        uint32_t cnt = 0u;
        for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl) {
          const uint32_t nb = adj_neighbors_[sl];
          if (has_t[nb] != 0u) { acc += tint_a[nb]; ++cnt; }
        }
        if (cnt > 0u) { tint_b[i] = acc / static_cast<float>(cnt); has_b[i] = 1u; }
      }
      tint_a.swap(tint_b);
      has_t.swap(has_b);
    }
    const float dom_t = (tw_sum > 1e-9) ? static_cast<float>(tv_sum / tw_sum) : 0.0f;
    // Two-pass organic capillary wicking feathering halo around the wet boundary (no harsh outer ring).
    std::vector<float> v_cur = vis_uv, v_nxt(nv_, 0.0f);
    for (int fp = 0; fp < 2; ++fp) {
      v_nxt = v_cur;
      const float bw = (fp == 0) ? 0.34f : 0.24f;
      for (size_t i = 0u; i < nv_; ++i) {
        if (v_cur[i] >= 0.22f) continue;
        float nbs = 0.0f;
        uint32_t nbc = 0u;
        for (uint32_t sl = adj_offsets_[i]; sl < adj_offsets_[i + 1u]; ++sl) {
          const float vn = v_cur[adj_neighbors_[sl]];
          if (vn > 0.06f) { nbs += vn; ++nbc; }
        }
        if (nbc > 0u) v_nxt[i] = std::max(v_cur[i], clamp01(bw * (nbs / static_cast<float>(nbc))));
      }
      v_cur.swap(v_nxt);
    }
    m.vertex_uv.resize(nv_ * 2u);
    for (size_t i = 0u; i < nv_; ++i) {
      m.vertex_uv[i * 2u + 0u] = 2.0f + v_cur[i];
      m.vertex_uv[i * 2u + 1u] = (has_t[i] != 0u) ? tint_a[i] : dom_t;
    }
  }
  if (m.normals.size() == nv_ * 3u) {
    for (size_t i = 0u; i < nv_; ++i) {
      m.normals[i * 3u] = normals_[i][0]; m.normals[i * 3u + 1u] = normals_[i][1]; m.normals[i * 3u + 2u] = normals_[i][2];
    }
  }
  return true;
}

ClothSoilingRenderAttributes ClothResidueSoilingSystem::extract_soiling_render_attributes() const {
  ClothSoilingRenderAttributes out{};
  out.effective_albedo_rgb = effective_albedo_rgb_; out.effective_roughness = effective_roughness_;
  out.effective_bending_scale = effective_bending_scale_; out.cleanliness_01 = cleanliness_01_;
  out.coffee_ring_rim_01 = coffee_ring_rim_01_; out.crust_stiffness_multiplier = crust_stiffness_mult_;
  out.packed_rgba8.resize(nv_);
  for (size_t i = 0u; i < nv_; ++i) {
    out.packed_rgba8[i] = {to_u8(stain_visibility_01_[i]), to_u8(coffee_ring_rim_01_[i]),
                           to_u8(clamp01((crust_stiffness_mult_[i] - 1.0f) / 3.5f)), to_u8(cleanliness_01_[i])};
  }
  return out;
}

ClothResidueVertexState ClothResidueSoilingSystem::sample_vertex(uint32_t vertex_idx) const noexcept {
  ClothResidueVertexState st{};
  if (vertex_idx >= nv_) return st;
  const size_t i = static_cast<size_t>(vertex_idx), base = i * kClothResidueMassChannelCount;
  const double inv_a = 1.0 / static_cast<double>(vertex_area_cm2_[i]);
  for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
    st.dry_mass_ug_cm2[c] = static_cast<float>(dry_mass_ug_d_[base + c] * inv_a);
    st.dissolved_mass_ug_cm2[c] = static_cast<float>(dissolved_mass_ug_d_[base + c] * inv_a);
  }
  st.wetness_01 = wetness_01_[i]; st.liquid_volume_m3 = static_cast<float>(liquid_vol_m3_d_[i]);
  st.urine_osmolarity_01 = urine_osmolarity_01_[i]; st.coffee_ring_rim_01 = coffee_ring_rim_01_[i];
  st.crust_stiffness_multiplier = crust_stiffness_mult_[i]; st.crust_flex_softening_01 = crust_flex_softening_01_[i];
  st.blood_thermal_fixation_01 = blood_thermal_fixation_01_[i]; st.blood_oxidation_01 = blood_oxidation_01_[i];
  st.oxidation_age_hours = oxidation_age_hours_[i]; st.cleanliness_01 = cleanliness_01_[i];
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  st.acidic_dye_bleach_01 = acidic_dye_bleach_01_[i];
#endif
  return st;
}

ClothSoilingOpticsSample ClothResidueSoilingSystem::sample_vertex_optics(uint32_t vertex_idx) const noexcept {
  return (vertex_idx < nv_) ? evaluate_soiled_cloth_optics(chemistry_, sample_vertex(vertex_idx)) : ClothSoilingOpticsSample{};
}

ClothResidueSoilingStats ClothResidueSoilingSystem::compute_stats() const noexcept {
  ClothResidueSoilingStats st{};
  if (nv_ == 0u) return st;
  double wet_a = 0.0, tot_a = 0.0, cl_s = 0.0;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  double bl_s = 0.0;
#endif
  for (size_t i = 0u; i < nv_; ++i) {
    const double ai = static_cast<double>(vertex_area_m2_[i]); const size_t base = i * kClothResidueMassChannelCount;
    for (size_t c = 0u; c < kClothResidueMassChannelCount; ++c) {
      st.total_dry_mass_ug[c] += dry_mass_ug_d_[base + c];
      st.total_dissolved_mass_ug[c] += dissolved_mass_ug_d_[base + c];
      st.total_solute_on_cloth_ug += dry_mass_ug_d_[base + c] + dissolved_mass_ug_d_[base + c];
    }
    st.total_liquid_volume_m3 += liquid_vol_m3_d_[i];
    st.max_wetness_01 = std::max(st.max_wetness_01, wetness_01_[i]);
    wet_a += static_cast<double>(wetness_01_[i]) * ai; tot_a += ai;
    st.max_coffee_ring_rim_01 = std::max(st.max_coffee_ring_rim_01, coffee_ring_rim_01_[i]);
    st.max_crust_stiffness_multiplier = std::max(st.max_crust_stiffness_multiplier, crust_stiffness_mult_[i]);
    st.max_effective_bending_scale = std::max(st.max_effective_bending_scale, effective_bending_scale_[i]);
    st.max_blood_thermal_fixation_01 = std::max(st.max_blood_thermal_fixation_01, blood_thermal_fixation_01_[i]);
    cl_s += static_cast<double>(cleanliness_01_[i]); st.min_cleanliness_01 = std::min(st.min_cleanliness_01, cleanliness_01_[i]);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    st.max_acidic_dye_bleach_01 = std::max(st.max_acidic_dye_bleach_01, acidic_dye_bleach_01_[i]);
    bl_s += static_cast<double>(acidic_dye_bleach_01_[i]);
#endif
  }
  st.total_solute_deposited_ug = total_solute_deposited_ug_; st.total_solute_washed_out_ug = total_solute_washed_out_ug_;
  st.mass_conservation_error_ug = std::fabs((st.total_solute_on_cloth_ug + st.total_solute_washed_out_ug) - st.total_solute_deposited_ug);
  st.mean_wetness_01 = (tot_a > 1e-12) ? static_cast<float>(wet_a / tot_a) : 0.0f;
  st.mean_cleanliness_01 = static_cast<float>(cl_s / static_cast<double>(nv_));
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  st.mean_acidic_dye_bleach_01 = static_cast<float>(bl_s / static_cast<double>(nv_));
#endif
  return st;
}

}  // namespace bs::physics
