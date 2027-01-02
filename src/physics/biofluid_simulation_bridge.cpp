// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/biofluid_simulation_bridge.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physics {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr float kGoldenAngleRad = 2.39996322972865332f;
constexpr float kM3ToMl = 1.0e6f;
constexpr float kMlToM3 = 1.0e-6f;

// Local 3D vector helper (strictly omits unary negation per repo safety rules).
struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline V3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_a3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& v) noexcept { return {0.0f - v.x, 0.0f - v.y, 0.0f - v.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return std::max(0.0f, dot3(a, a)); }
inline float len3(const V3& a) noexcept { return std::sqrt(len2_3(a)); }
inline bool is_finite3(const V3& a) noexcept {
  return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}
inline V3 safe_norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  if (!is_finite3(a)) return fb;
  const float l = len3(a);
  if (l > 1e-7f && std::isfinite(l)) return a * (1.0f / l);
  const float lf = len3(fb);
  return (lf > 1e-7f && std::isfinite(lf)) ? (fb * (1.0f / lf)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }
inline float clamp_adult_age(float age_years) noexcept { return clampf(age_years, 18.0f, 95.0f); }
inline float sphere_vol(float r) noexcept { const float rc = std::max(0.0f, r); return (4.0f / 3.0f) * kPi * rc * rc * rc; }

inline void make_ortho_basis(const V3& n, V3& t0, V3& t1) noexcept {
  const V3 helper = (std::fabs(n.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  t0 = safe_norm3(cross3(helper, n), {1.0f, 0.0f, 0.0f});
  t1 = safe_norm3(cross3(n, t0), {0.0f, 0.0f, 1.0f});
}

// Fast deterministic SplitMix32 PRNG for reproducible sessile droplet fields.
struct FastRng {
  uint32_t state = 1u;
  explicit FastRng(uint32_t seed) noexcept : state(seed != 0u ? seed : 0x9E3779B9u) {}
  uint32_t next_u32() noexcept {
    state += 0x9E3779B9u;
    uint32_t z = state;
    z = (z ^ (z >> 16u)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13u)) * 0xC2B2AE35u;
    return z ^ (z >> 16u);
  }
  float next01() noexcept { return static_cast<float>(next_u32() >> 8u) * (1.0f / 16777216.0f); }
  float range(float lo, float hi) noexcept { return lo + (hi - lo) * next01(); }
};

struct FluidKindMeta {
  bs::render::BioFluidOpticalKind optical;
  bs::anatomy::BoneMaterialKind bone_mat;
  float hu;
};

using OptK = bs::render::BioFluidOpticalKind;
using BoneM = bs::anatomy::BoneMaterialKind;

constexpr std::array<FluidKindMeta, bs::kBioFluidKindCount> kFluidMeta{{
    {OptK::Water,          BoneM::TearDropletRefractive,        0.0f},   // Water
    {OptK::Saliva,         BoneM::TearDropletRefractive,        6.0f},   // Saliva
    {OptK::Tears,          BoneM::TearDropletRefractive,        5.0f},   // TearFilm
    {OptK::Sweat,          BoneM::TearDropletRefractive,        2.0f},   // EccrineSweat
    {OptK::Sebum,          BoneM::SubcutaneousAdipose,        -82.0f},   // Sebum
    {OptK::Blood,          BoneM::SystemicArtery,              45.0f},   // BloodArterial
    {OptK::Blood,          BoneM::SystemicVein,                44.0f},   // BloodVenous
    {OptK::Plasma,         BoneM::TearDropletRefractive,       18.0f},   // Plasma
    {OptK::LymphChyle,     BoneM::ChyleLacteal,                10.0f},   // LymphClear
    {OptK::LymphChyle,     BoneM::ChyleLacteal,                12.0f},   // ChyleMilky
    {OptK::Urine,          BoneM::TearDropletRefractive,        8.0f},   // Urine
    {OptK::GastricJuice,   BoneM::TearDropletRefractive,       10.0f},   // GastricJuice
    {OptK::Bile,           BoneM::BiliaryDuct,                 18.0f},   // Bile
    {OptK::SerousFluid,    BoneM::TearDropletRefractive,       10.0f},   // PancreaticJuice
    {OptK::NasalMucus,     BoneM::ChyleLacteal,                10.0f},   // NasalMucusWatery
    {OptK::NasalMucus,     BoneM::ChyleLacteal,                16.0f},   // NasalMucusThick
    {OptK::BronchialMucus, BoneM::ChyleLacteal,                18.0f},   // BronchialSputum
    {OptK::SynovialFluid,  BoneM::TearDropletRefractive,       14.0f},   // SynovialFluid
    {OptK::Csf,            BoneM::VentricularCsf,               6.0f},   // CerebrospinalFluid
    {OptK::GiContent,      BoneM::ReproductiveGlandularStroma, 22.0f},   // ChymeFluid
    {OptK::GiContent,      BoneM::ReproductiveGlandularStroma, 18.0f},   // FecalSlurryDiarrhea
    {OptK::SerousFluid,    BoneM::TearDropletRefractive,       14.0f},   // SerousExudate
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    {OptK::CervicalMucus,         BoneM::TearDropletRefractive, 12.0f},  // CervicalMucus
    {OptK::VestibularLubrication, BoneM::TearDropletRefractive, 10.0f},  // VestibularLubrication
    {OptK::PreEjaculate,          BoneM::TearDropletRefractive, 10.0f},  // PreEjaculate
    {OptK::SeminalFluid,          BoneM::ChyleLacteal,          18.0f},  // SeminalFluid
    {OptK::MenstrualFluid,        BoneM::SystemicVein,          40.0f},  // MenstrualFluid
#endif
}};

inline const FluidKindMeta& lookup_fluid_meta(bs::BioFluidKind kind) noexcept {
  const size_t idx = static_cast<size_t>(kind);
  return (idx < kFluidMeta.size()) ? kFluidMeta[idx] : kFluidMeta[0];
}

inline float optical_clinical_mod_from_state(bs::BioFluidKind kind, const bs::BioFluidStateMod& mod) noexcept {
  switch (kind) {
    case bs::BioFluidKind::BloodArterial: return clamp01((mod.blood_spo2_01 - 0.68f) / 0.30f);
    case bs::BioFluidKind::BloodVenous: return clamp01((mod.blood_spo2_01 - 0.90f) * 0.25f);
    case bs::BioFluidKind::Urine: return clamp01((mod.urine_osmolarity_mosm_kg - 80.0f) / 1120.0f);
    case bs::BioFluidKind::ChyleMilky: return clamp01(std::max(0.55f, mod.chyle_opacity_01));
    case bs::BioFluidKind::LymphClear: return clamp01(mod.chyle_opacity_01 * 0.25f);
    case bs::BioFluidKind::NasalMucusWatery: return clamp01(mod.rhinitis_purulence_01 * 0.35f);
    case bs::BioFluidKind::NasalMucusThick: return clamp01(std::max(0.45f, mod.rhinitis_purulence_01));
    case bs::BioFluidKind::BronchialSputum: return clamp01(std::max(0.30f, mod.rhinitis_purulence_01));
    case bs::BioFluidKind::FecalSlurryDiarrhea:
    case bs::BioFluidKind::ChymeFluid:
      return clamp01(1.0f - (clampf(mod.bristol_scale_1to7, 1.0f, 7.0f) - 1.0f) / 6.0f);
    case bs::BioFluidKind::GastricJuice: return clamp01((mod.gastric_ph - 1.5f) / 3.5f);
    case bs::BioFluidKind::SerousExudate: return 0.25f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case bs::BioFluidKind::CervicalMucus: return clamp01(1.0f - std::fabs(mod.menstrual_phase_01 - 0.50f) * 2.0f);
    case bs::BioFluidKind::VestibularLubrication:
    case bs::BioFluidKind::PreEjaculate:
    case bs::BioFluidKind::SeminalFluid:
    case bs::BioFluidKind::MenstrualFluid: return clamp01(mod.arousal_01);
#endif
    default: return clamp01(1.0f - mod.hydration_01) * 0.35f;
  }
}

inline uint32_t find_nearest_vertex_on_bone_mesh(
    const bs::anatomy::ProceduralBoneMesh& mesh, const std::array<float, 3>& query_pos) noexcept {
  const size_t nv = mesh.positions.size() / 3u;
  if (nv == 0u) return 0u;
  const V3 q = to_v3(query_pos);
  float best_d2 = std::numeric_limits<float>::max();
  uint32_t best_v = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
    const float d2 = len2_3(p - q);
    if (d2 < best_d2) { best_d2 = d2; best_v = static_cast<uint32_t>(i); }
  }
  return best_v;
}

inline double total_puddle_volume_m3(const BioFluidSolver& solver) noexcept {
  double total = 0.0;
  for (const auto& pd : solver.floor_puddles()) {
    if (pd.active && pd.volume_m3 > 0.0f) total += static_cast<double>(pd.volume_m3);
  }
  return total;
}

/// Registers physically calibrated Carreau-Yasuda & elastocapillary PBF rheologies for all
/// active physiological fluids in the current edition (water, urine, blood, saliva, sweat,
/// tears, GI, lymphatic, and FULL-edition arousal lubrication / cervical mucus).
void register_all_catalog_rheologies(BioFluidSolver& solver, const bs::BioFluidStateMod& mod) {
  for (bs::BioFluidKind kind : bs::all_biofluid_kinds()) {
    const uint32_t sp_id = biofluid_kind_to_species_id(kind);
    solver.register_rheology(biofluid_material_to_pbf_rheology(bs::evaluate_biofluid_material(kind, mod), sp_id));
  }
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// Advances a moving contact probe with adaptive wipe sub-stepping so fast sweeps across skin,
/// mucosa, garments, or secondary objects deposit a smooth, mass-conserving thinning trail.
void step_solver_with_probe_wipe(
    BioFluidSolver& solver, uint32_t probe_id, float dt_s,
    const std::array<float, 3>& prev_pos, const std::array<float, 3>& target_pos,
    float probe_radius_m, bool has_prev_pos, bool probe_active) {
  if (!probe_active || probe_id == 0u || !(dt_s > 0.0f)) {
    solver.step(dt_s);
    return;
  }
  if (!has_prev_pos) {
    // First contact frame: snap cleanly to touch point without sweeping mid-air across other meshes.
    (void)solver.set_contact_probe_active(probe_id, false);
    (void)solver.set_contact_probe_pose(probe_id, target_pos);
    solver.step(1.0e-5f);
    (void)solver.set_contact_probe_active(probe_id, true);
    (void)solver.set_contact_probe_pose(probe_id, target_pos);
    solver.step(dt_s);
    return;
  }
  const V3 p0 = to_v3(prev_pos), p1 = to_v3(target_pos);
  const float move_d = len3(p1 - p0);
  const float max_step_d = std::max(0.0025f, 0.70f * probe_radius_m);
  const int n_wipe = std::clamp(static_cast<int>(std::ceil(move_d / max_step_d)), 1, 6);
  const float sub_dt = dt_s / static_cast<float>(n_wipe);
  for (int k = 1; k <= n_wipe; ++k) {
    const float u = static_cast<float>(k) / static_cast<float>(n_wipe);
    (void)solver.set_contact_probe_pose(probe_id, to_a3(p0 + (p1 - p0) * u));
    solver.step(sub_dt);
  }
}

inline uint8_t map_subregion_to_xpbd_region(bs::anatomy::PerinealSubRegion sr, bool pin_as_anchor) noexcept {
  if (pin_as_anchor) return static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor);
  switch (sr) {
    case bs::anatomy::PerinealSubRegion::MonsPubis: return static_cast<uint8_t>(PerinealTissueRegion::MonsPubisAdipose);
    case bs::anatomy::PerinealSubRegion::LabiaMajoraL: return static_cast<uint8_t>(PerinealTissueRegion::LabiaMajoraL);
    case bs::anatomy::PerinealSubRegion::LabiaMajoraR: return static_cast<uint8_t>(PerinealTissueRegion::LabiaMajoraR);
    case bs::anatomy::PerinealSubRegion::LabiaMinoraL: return static_cast<uint8_t>(PerinealTissueRegion::LabiaMinoraL);
    case bs::anatomy::PerinealSubRegion::LabiaMinoraR: return static_cast<uint8_t>(PerinealTissueRegion::LabiaMinoraR);
    case bs::anatomy::PerinealSubRegion::ClitoralHood: return static_cast<uint8_t>(PerinealTissueRegion::ClitoralHood);
    case bs::anatomy::PerinealSubRegion::ClitoralGlans: return static_cast<uint8_t>(PerinealTissueRegion::ClitoralGlans);
    case bs::anatomy::PerinealSubRegion::PerinealBody: return static_cast<uint8_t>(PerinealTissueRegion::PubicFasciaAnchor);
    default: return static_cast<uint8_t>(PerinealTissueRegion::VestibuleMucosa);
  }
}
#endif

}  // namespace

// ============================================================================
// 1. Exact Cross-Module Converters & Species Mapping
// ============================================================================

std::optional<bs::BioFluidKind> species_id_to_biofluid_kind(uint32_t species_id) noexcept {
  if (species_id == kBioFluidClottingBloodSpeciesId) return bs::BioFluidKind::BloodVenous;
  if (species_id < kBioFluidCatalogSpeciesBase) return std::nullopt;
  const uint32_t raw = species_id - kBioFluidCatalogSpeciesBase;
  return (raw < static_cast<uint32_t>(bs::kBioFluidKindCount))
             ? std::optional<bs::BioFluidKind>(static_cast<bs::BioFluidKind>(raw))
             : std::nullopt;
}

BioFluidRheology biofluid_material_to_pbf_rheology(
    const bs::BioFluidMaterialProps& props, uint32_t species_id) noexcept {
  BioFluidRheology r{};
  r.species_id = (species_id == 0u) ? 1u : species_id;
  r.rest_density_kg_m3 = clampf(props.density_kg_m3, 500.0f, 2000.0f);
  r.viscosity_zero_pa_s = clampf(props.zero_shear_viscosity_pa_s, 1e-5f, 1e3f);
  r.viscosity_inf_pa_s = clampf(props.inf_shear_viscosity_pa_s, 1e-5f, r.viscosity_zero_pa_s);
  r.carreau_lambda_s = std::max(0.0f, std::isfinite(props.carreau_relaxation_s) ? props.carreau_relaxation_s : 0.0f);
  r.carreau_power_n = clampf(props.power_law_index_n, 0.05f, 1.5f);
  r.carreau_yasuda_a = clampf(props.yasuda_exponent_a, 0.2f, 4.0f);
  const float adh = clamp01(props.adhesion_01), coh = clamp01(props.cohesion_01);
  r.surface_tension_n_m = clampf(props.surface_tension_n_m * (0.94f + 0.12f * coh), 0.005f, 0.12f);
  r.contact_angle_deg = clampf(props.skin_contact_angle_deg * (1.05f - 0.10f * adh), 5.0f, 165.0f);

  const float spinn = std::isfinite(props.spinnbarkeit_m) ? std::max(0.0f, props.spinnbarkeit_m) : 0.0f;
  const float g_mod = std::isfinite(props.elastic_modulus_pa) ? std::max(0.0f, props.elastic_modulus_pa) : 0.0f;
  if (g_mod <= 1e-4f && spinn <= 0.0045f) {
    r.extensional_relaxation_s = 0.0f;
    r.max_filament_length_m = 0.0f;
  } else {
    const float maxwell_tau = (g_mod > 0.05f) ? std::min(r.viscosity_zero_pa_s / g_mod, 0.50f) : 0.0f;
    const float spinn_tau = std::max(0.0f, spinn - 0.004f) * 2.85f;
    const float carreau_tau = r.carreau_lambda_s * 0.045f;
    r.extensional_relaxation_s = clampf(0.55f * spinn_tau + 0.30f * maxwell_tau + 0.15f * carreau_tau, 0.004f, 0.65f);
    r.max_filament_length_m = clampf(spinn, 0.004f, 0.25f);
  }
  r.evaporation_rate_m_s = clamp01(props.evaporation_rate_01) * 1.6e-7f;
  r.porosity_absorption_rate = clampf(
      0.022f * clamp01(props.water_fraction_01) / (1.0f + 4.0f * r.viscosity_zero_pa_s), 0.0005f, 0.025f);
  return r;
}

bs::render::BioFluidOpticalKind biofluid_kind_to_optical_kind(bs::BioFluidKind kind) noexcept {
  return lookup_fluid_meta(kind).optical;
}

bs::render::BioFluidOpticalParams biofluid_kind_to_optical_params(
    bs::BioFluidKind kind, const bs::BioFluidStateMod& mod) noexcept {
  return bs::render::make_biofluid_optical_params(
      biofluid_kind_to_optical_kind(kind), optical_clinical_mod_from_state(kind, mod));
}

bs::anatomy::BoneMaterialKind biofluid_kind_to_bone_material(bs::BioFluidKind kind) noexcept {
  return lookup_fluid_meta(kind).bone_mat;
}

std::vector<bs::physiology::BleederSiteInput> incision_vessels_to_bleeders(
    const std::vector<bs::anatomy::IncisionVesselSite>& sites, float heart_y_m) {
  std::vector<bs::physiology::BleederSiteInput> out;
  out.reserve(sites.size());
  const float hy = std::isfinite(heart_y_m) ? heart_y_m : 1.25f;

  for (size_t i = 0u; i < sites.size(); ++i) {
    const auto& s = sites[i];
    bs::physiology::BleederSiteInput b{};
    b.site_id = static_cast<uint32_t>(i + 1u);
    b.position = s.position;
    b.exit_direction = to_a3(safe_norm3(to_v3(s.normal), {0.0f, 0.0f, 1.0f}));
    b.elevation_above_heart_m = clampf(s.position[1] - hy, -1.6f, 0.8f);
    b.tissue_depth_mm = clampf(s.depth_mm, 0.15f, 30.0f);
    b.local_perfusion_scale =
        (s.stratum == bs::anatomy::TissueStratumKind::SkeletalMuscle) ? 1.25f
        : ((s.stratum == bs::anatomy::TissueStratumKind::SubcutaneousAdipose) ? 0.85f : 1.0f);

    const float half_lum = 0.5f * std::max(0.008f, s.lumen_diameter_mm);
    if (s.vessel_kind == bs::anatomy::IncisionVesselKind::Capillary) {
      b.vessel_kind = bs::physiology::BleederVesselKind::Capillary;
      b.vessel_radius_mm = clampf(std::max(0.018f, half_lum), 0.016f, 0.045f);
      b.segment_length_mm = 1.4f;
      b.microvessel_count = 24u;
      b.capillary_pressure_mmhg = clampf(s.baseline_pressure_mmhg, 15.0f, 38.0f);
    } else if (s.vessel_kind == bs::anatomy::IncisionVesselKind::Venule) {
      b.vessel_kind = bs::physiology::BleederVesselKind::Venule;
      b.vessel_radius_mm = clampf(std::max(0.085f, half_lum), 0.055f, 0.35f);
      b.segment_length_mm = 6.5f;
      b.microvessel_count = 2u;
      b.venous_pressure_mmhg = clampf(s.baseline_pressure_mmhg, 8.0f, 26.0f);
    } else {
      b.vessel_kind = bs::physiology::BleederVesselKind::Arteriole;
      b.vessel_radius_mm = clampf(std::max(0.095f, half_lum), 0.085f, 0.45f);
      b.segment_length_mm = 8.0f;
      b.microvessel_count = 1u;
      b.arterial_pressure_ratio = clampf(s.baseline_pressure_mmhg / 95.0f, 0.55f, 0.92f);
    }
    out.push_back(b);
  }
  return out;
}

BioFluidSurfaceMesh bone_mesh_to_biofluid_surface(
    const bs::anatomy::ProceduralBoneMesh& mesh, uint32_t surface_id, float wettability_01, float porosity_01) {
  BioFluidSurfaceMesh out{};
  out.surface_id = surface_id;
  out.wettability_01 = clamp01(wettability_01);
  out.porosity_01 = clamp01(porosity_01);
  const size_t nv = mesh.positions.size() / 3u;
  out.positions.resize(nv);
  for (size_t i = 0u; i < nv; ++i) {
    out.positions[i] = {mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]};
  }
  if (mesh.normals.size() == nv * 3u) {
    out.normals.resize(nv);
    for (size_t i = 0u; i < nv; ++i) {
      out.normals[i] = to_a3(safe_norm3({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]}));
    }
  }
  out.indices = mesh.indices;
  return out;
}

bs::anatomy::ProceduralBoneMesh biofluid_render_mesh_to_bone_mesh(
    const BioFluidRenderMesh& fluid_mesh, bs::BioFluidKind dominant_kind, const std::string& part_name) {
  bs::anatomy::ProceduralBoneMesh out{};
  out.fma_id = "FMA:BioFluid";
  out.name = part_name.empty() ? "BioFluid_DynamicSurface" : part_name;
  out.material = biofluid_kind_to_bone_material(dominant_kind);
  out.hounsfield_units = lookup_fluid_meta(dominant_kind).hu;

  const size_t nv = fluid_mesh.positions.size();
  if (nv == 0u || fluid_mesh.indices.size() < 3u) return out;

  out.positions.resize(nv * 3u);
  out.normals.resize(nv * 3u);
  out.vertex_uv.resize(nv * 2u);
  out.vertex_ao.resize(nv);
  out.vertex_material.resize(nv);
  out.vertex_joint_id.assign(nv, 0u);
  out.indices = fluid_mesh.indices;

  const uint8_t def_mat = static_cast<uint8_t>(out.material);
  const bool has_nrm = (fluid_mesh.normals.size() == nv);
  const bool has_uv = (fluid_mesh.uvs.size() == nv);
  const bool has_sp = (fluid_mesh.vertex_species_id.size() == nv);
  const bool has_th = (fluid_mesh.vertex_thickness_m.size() == nv);
  const bool has_ek = (fluid_mesh.vertex_element_kind.size() == nv);

  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 p = to_v3(fluid_mesh.positions[i]);
      out.positions[i * 3u] = std::isfinite(p.x) ? p.x : 0.0f;
      out.positions[i * 3u + 1u] = std::isfinite(p.y) ? p.y : 0.0f;
      out.positions[i * 3u + 2u] = std::isfinite(p.z) ? p.z : 0.0f;
      const V3 n = has_nrm ? safe_norm3(to_v3(fluid_mesh.normals[i])) : V3{0.0f, 1.0f, 0.0f};
      out.normals[i * 3u] = n.x; out.normals[i * 3u + 1u] = n.y; out.normals[i * 3u + 2u] = n.z;
      out.vertex_uv[i * 2u] = has_uv ? clamp01(fluid_mesh.uvs[i][0]) : 0.5f;
      out.vertex_uv[i * 2u + 1u] = has_uv ? clamp01(fluid_mesh.uvs[i][1]) : 0.5f;

      uint8_t mat_id = def_mat;
      if (has_sp && fluid_mesh.vertex_species_id[i] != 0u) {
        if (const auto parsed = species_id_to_biofluid_kind(fluid_mesh.vertex_species_id[i])) {
          mat_id = static_cast<uint8_t>(biofluid_kind_to_bone_material(*parsed));
        }
      }
      out.vertex_material[i] = mat_id;
      const float th_mm = has_th ? std::max(0.0f, fluid_mesh.vertex_thickness_m[i] * 1000.0f) : 1.0f;
      float gloss = clamp01(th_mm / 1.5f);
      if (has_ek && fluid_mesh.vertex_element_kind[i] == static_cast<uint8_t>(BioFluidMeshElementKind::Filament)) {
        gloss = std::max(gloss, 0.72f);
      }
      out.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(150.0f + 105.0f * gloss), 140L, 255L));
    }
  }, 256u);
  return out;
}

// ============================================================================
// 2. Multi-Scale Pinned Sessile Droplet Field Generator
// ============================================================================

SessileDropletFieldResult generate_sessile_droplet_beading(
    const bs::anatomy::ProceduralBoneMesh& skin_mesh, const SessileDropletConfig& config) {
  SessileDropletFieldResult res{};
  const size_t nv = skin_mesh.positions.size() / 3u;
  const size_t nt = skin_mesh.indices.size() / 3u;
  if (nv < 3u || nt == 0u) return res;

  const V3 g_dir = safe_norm3(to_v3(config.gravity_dir), {0.0f, -1.0f, 0.0f});
  const bool has_vnorm = (skin_mesh.normals.size() == nv * 3u);
  const bool has_cov = (config.vertex_coverage_mask.size() == nv);

  struct TriSample { uint32_t i0, i1, i2; V3 face_n; double cdf; };
  std::vector<TriSample> tris;
  tris.reserve(nt);
  double total_area = 0.0;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = skin_mesh.indices[t * 3u], i1 = skin_mesh.indices[t * 3u + 1u], i2 = skin_mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0) continue;
    const V3 p0{skin_mesh.positions[i0 * 3u], skin_mesh.positions[i0 * 3u + 1u], skin_mesh.positions[i0 * 3u + 2u]};
    const V3 p1{skin_mesh.positions[i1 * 3u], skin_mesh.positions[i1 * 3u + 1u], skin_mesh.positions[i1 * 3u + 2u]};
    const V3 p2{skin_mesh.positions[i2 * 3u], skin_mesh.positions[i2 * 3u + 1u], skin_mesh.positions[i2 * 3u + 2u]};
    const V3 cr = cross3(p1 - p0, p2 - p0);
    const float area = 0.5f * len3(cr);
    if (!(area > 1e-11f) || !std::isfinite(area)) continue;
    const float cov = has_cov ? clamp01((config.vertex_coverage_mask[i0] + config.vertex_coverage_mask[i1] + config.vertex_coverage_mask[i2]) / 3.0f) : 1.0f;
    if (cov <= 0.02f) continue;
    total_area += static_cast<double>(area * cov);
    tris.push_back({i0, i1, i2, safe_norm3(cr), total_area});
  }
  if (tris.empty() || total_area <= 1e-10) return res;

  struct PlacedDrop {
    SessileDropletInstance pub{};
    float base_radius_m = 0.0f, depletion_radius_m = 0.0f;
    float a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, psi2 = 0.0f, psi3 = 0.0f, psi4 = 0.0f;
  };
  std::vector<PlacedDrop> placed;
  placed.reserve(config.target_large_count + config.target_medium_count + config.target_micro_count);
  FastRng rng(config.seed);

  auto sample_surface_pt = [&](V3& out_pos, V3& out_nrm) {
    const double u = static_cast<double>(rng.next01()) * total_area;
    auto it = std::lower_bound(tris.begin(), tris.end(), u, [](const TriSample& tr, double v) { return tr.cdf < v; });
    if (it == tris.end()) --it;
    const float r1 = std::sqrt(rng.next01()), r2 = rng.next01();
    const uint32_t ids[3] = {it->i0, it->i1, it->i2};
    const float ws[3] = {1.0f - r1, r1 * (1.0f - r2), r1 * r2};
    V3 p{}, n{};
    for (int k = 0; k < 3; ++k) {
      const size_t o = static_cast<size_t>(ids[k]) * 3u;
      p = p + V3{skin_mesh.positions[o], skin_mesh.positions[o + 1u], skin_mesh.positions[o + 2u]} * ws[k];
      if (has_vnorm) n = n + V3{skin_mesh.normals[o], skin_mesh.normals[o + 1u], skin_mesh.normals[o + 2u]} * ws[k];
    }
    out_pos = p;
    out_nrm = has_vnorm ? safe_norm3(n, it->face_n) : it->face_n;
  };

  const float large_depl_mult = clampf(config.large_depletion_radius_mult, 1.5f, 4.5f);
  const float med_depl_mult = clampf(config.medium_depletion_radius_mult, 1.1f, 2.5f);
  const float lobe_str = clamp01(config.pinning_lobe_strength_01);
  const float hyst_str = clamp01(config.slope_hysteresis_strength_01);
  const float embed_m = clampf(config.skin_overlap_mm, 0.005f, 0.12f) * 1.0e-3f;

  auto try_place_tier = [&](SessileDropletScaleTier tier, uint32_t target_count,
                            float d_min_mm, float d_max_mm, float ca_min_deg, float ca_max_deg) {
    const uint32_t max_attempts = std::max<uint32_t>(target_count * 26u, 64u);
    uint32_t count = 0u;
    for (uint32_t att = 0u; att < max_attempts && count < target_count; ++att) {
      V3 pos{}, nrm{};
      sample_surface_pt(pos, nrm);
      if (dot3(nrm, g_dir) > 0.72f) continue;

      const float diam_mm = rng.range(d_min_mm, d_max_mm), r_m = 0.5f * diam_mm * 1.0e-3f;
      bool blocked = false, depl_hit = false;
      for (const auto& ex : placed) {
        const float dist = len3(pos - to_v3(ex.pub.center_m));
        if (tier == SessileDropletScaleTier::LargeCoalesced) {
          if (dist < 1.55f * (ex.base_radius_m + r_m)) { blocked = true; break; }
        } else {
          if ((ex.pub.scale_tier == SessileDropletScaleTier::LargeCoalesced ||
               (tier == SessileDropletScaleTier::MicroDew && ex.pub.scale_tier == SessileDropletScaleTier::MediumDome)) &&
              dist < (ex.depletion_radius_m + r_m)) {
            blocked = true; depl_hit = true; break;
          }
          if (dist < 1.12f * (ex.base_radius_m + r_m)) { blocked = true; break; }
        }
      }
      if (blocked) { if (depl_hit) ++res.culled_by_depletion_count; continue; }

      const float slope_sin = clamp01(len3(g_dir - nrm * dot3(g_dir, nrm)));
      const float static_ca = rng.range(ca_min_deg, ca_max_deg);
      const float size_hyst = clamp01((diam_mm - 0.55f) / 2.2f);
      const float hyst_w = slope_sin * hyst_str * (0.20f + 0.80f * size_hyst);
      const float adv_ca = clampf(lerpf(static_ca, 90.0f, hyst_w), static_ca, 98.0f);
      const float rec_ca = clampf(lerpf(static_ca, 50.0f, hyst_w), 40.0f, static_ca);

      PlacedDrop pd{};
      pd.base_radius_m = r_m;
      pd.depletion_radius_m = (tier == SessileDropletScaleTier::LargeCoalesced) ? (r_m * large_depl_mult)
                              : ((tier == SessileDropletScaleTier::MediumDome) ? (r_m * med_depl_mult) : (r_m * 1.08f));
      if (diam_mm > 1.0f && lobe_str > 0.0f) {
        const float amp = lobe_str * clampf(0.055f + 0.035f * clamp01((diam_mm - 1.0f) / 3.0f), 0.04f, 0.11f);
        pd.a2 = amp * rng.range(0.65f, 1.0f); pd.a3 = amp * rng.range(0.35f, 0.70f); pd.a4 = amp * rng.range(0.18f, 0.42f);
        pd.psi2 = rng.range(0.0f, kTwoPi); pd.psi3 = rng.range(0.0f, kTwoPi); pd.psi4 = rng.range(0.0f, kTwoPi);
      }
      float min_rf = 1e9f, max_rf = 0.0f;
      for (int s = 0; s < 32; ++s) {
        const float phi = kTwoPi * static_cast<float>(s) / 32.0f;
        const float rf = 1.0f + pd.a2 * std::cos(2.0f * phi + pd.psi2) + pd.a3 * std::cos(3.0f * phi + pd.psi3) +
                         pd.a4 * std::cos(4.0f * phi + pd.psi4) + 0.10f * hyst_w * (0.0f - std::cos(phi));
        min_rf = std::min(min_rf, rf); max_rf = std::max(max_rf, rf);
      }
      const float bond = (998.0f * 9.81f * r_m * r_m) / 0.072f;
      const float h_m = r_m * std::tan(0.5f * static_ca * kDeg2Rad) / (1.0f + 0.16f * bond);
      const float vol_m3 = (kPi * h_m / 6.0f) * (3.0f * r_m * r_m + h_m * h_m);

      pd.pub = {to_a3(pos), to_a3(nrm), diam_mm, h_m * 1000.0f, static_ca, adv_ca, rec_ca, slope_sin,
                max_rf / std::max(1e-4f, min_rf), pd.depletion_radius_m * 1000.0f, vol_m3 * 1.0e9f, tier};
      placed.push_back(pd);
      ++count;
    }
  };

  try_place_tier(SessileDropletScaleTier::LargeCoalesced, config.target_large_count, 2.50f, 4.80f, 45.0f, 65.0f);
  try_place_tier(SessileDropletScaleTier::MediumDome, config.target_medium_count, 0.60f, 2.00f, 65.0f, 88.0f);
  try_place_tier(SessileDropletScaleTier::MicroDew, config.target_micro_count, 0.15f, 0.45f, 68.0f, 86.0f);
  if (placed.empty()) return res;

  struct MeshSlot { uint32_t rings, segs, v_off, i_off; };
  std::vector<MeshSlot> slots(placed.size());
  uint32_t total_verts = 0u, total_indices = 0u;
  double total_vol_mm3 = 0.0;
  for (size_t i = 0u; i < placed.size(); ++i) {
    const auto tier = placed[i].pub.scale_tier;
    const uint32_t rings = (tier == SessileDropletScaleTier::LargeCoalesced) ? 6u : ((tier == SessileDropletScaleTier::MediumDome) ? 5u : 3u);
    const uint32_t segs = (tier == SessileDropletScaleTier::LargeCoalesced) ? 20u : ((tier == SessileDropletScaleTier::MediumDome) ? 14u : 8u);
    if (tier == SessileDropletScaleTier::LargeCoalesced) ++res.large_count;
    else if (tier == SessileDropletScaleTier::MediumDome) ++res.medium_count;
    else ++res.micro_count;
    slots[i] = {rings, segs, total_verts, total_indices};
    total_verts += 1u + rings * segs;
    total_indices += (segs + (rings - 1u) * segs * 2u) * 3u;
    total_vol_mm3 += static_cast<double>(placed[i].pub.volume_mm3);
  }

  res.droplet_mesh.fma_id = "FMA:BioFluid_SessileDroplets";
  res.droplet_mesh.name = config.output_part_name.empty() ? "BioFluid_SessileDroplets" : config.output_part_name;
  res.droplet_mesh.material = biofluid_kind_to_bone_material(config.fluid_kind);
  res.droplet_mesh.hounsfield_units = lookup_fluid_meta(config.fluid_kind).hu;
  res.droplet_mesh.positions.resize(static_cast<size_t>(total_verts) * 3u, 0.0f);
  res.droplet_mesh.normals.resize(static_cast<size_t>(total_verts) * 3u, 0.0f);
  res.droplet_mesh.vertex_uv.resize(static_cast<size_t>(total_verts) * 2u, 0.5f);
  res.droplet_mesh.vertex_ao.resize(total_verts, 244u);
  res.droplet_mesh.vertex_material.assign(total_verts, static_cast<uint8_t>(res.droplet_mesh.material));
  res.droplet_mesh.vertex_joint_id.assign(total_verts, 0u);
  res.droplet_mesh.indices.resize(total_indices, 0u);

  const float opt_uv_x = 2.0f + static_cast<float>(biofluid_kind_to_optical_kind(config.fluid_kind));
  bs::parallel_for_range(0u, placed.size(), [&](size_t b, size_t e) {
    std::vector<V3> lpts, lnacc;
    for (size_t di = b; di < e; ++di) {
      const auto& pd = placed[di];
      const auto& sl = slots[di];
      const uint32_t rings = sl.rings, segs = sl.segs, lnv = 1u + rings * segs;
      lpts.assign(lnv, {}); lnacc.assign(lnv, {});

      const V3 ctr = to_v3(pd.pub.center_m), nrm = safe_norm3(to_v3(pd.pub.surface_normal));
      const V3 g_tan = g_dir - nrm * dot3(g_dir, nrm);
      V3 t_down{}, t_cross{};
      if (len3(g_tan) > 1e-4f) { t_down = safe_norm3(g_tan); t_cross = safe_norm3(cross3(nrm, t_down)); }
      else make_ortho_basis(nrm, t_down, t_cross);

      const float r_base = pd.base_radius_m, h_nom = pd.pub.height_mm * 1.0e-3f;
      const float size_hyst = clamp01((pd.pub.diameter_mm - 0.55f) / 2.2f);
      const float apex_shift = 0.22f * pd.pub.slope_sin * hyst_str * size_hyst * r_base;

      // Open-bottom sessile dome (no flat internal base cap): base rim embeds by -embed_m into curved skin
      // while interior rings sit cleanly above skin so refracted rays exit straight onto sunlit epidermis.
      for (uint32_t ri = 0u; ri < rings; ++ri) {
        const float v = static_cast<float>(ri) / static_cast<float>(rings);
        const float sw = std::sin(0.5f * kPi * v), omv = 1.0f - v, emb_v = embed_m * omv * omv * omv;
        for (uint32_t si = 0u; si < segs; ++si) {
          const float phi = kTwoPi * static_cast<float>(si) / static_cast<float>(segs);
          const float cph = std::cos(phi), sph = std::sin(phi);
          const float theta = clampf(lerpf(pd.pub.receding_angle_deg, pd.pub.advancing_angle_deg, 0.5f * (cph + 1.0f)), 25.0f, 112.0f) * kDeg2Rad;
          const float psi = theta * (1.0f - v);
          const float lobe = 1.0f + pd.a2 * std::cos(2.0f * phi + pd.psi2) + pd.a3 * std::cos(3.0f * phi + pd.psi3) + pd.a4 * std::cos(4.0f * phi + pd.psi4);
          const float tail = 1.0f + 0.10f * pd.pub.slope_sin * hyst_str * size_hyst * (0.0f - cph);
          const float rho = r_base * std::max(0.65f, lobe * tail) * (std::sin(psi) / std::max(0.15f, std::sin(theta)));
          const float z_v = h_nom * ((std::cos(psi) - std::cos(theta)) / std::max(1e-4f, 1.0f - std::cos(theta))) - emb_v;
          lpts[ri * segs + si] = ctr + t_down * (apex_shift * sw) + (t_down * cph + t_cross * sph) * rho + nrm * z_v;
        }
      }
      const uint32_t l_apex = lnv - 1u;
      lpts[l_apex] = ctr + t_down * apex_shift + nrm * h_nom;

      uint32_t ic = sl.i_off;
      auto emit_tri = [&](uint32_t la, uint32_t lb, uint32_t lc) {
        res.droplet_mesh.indices[ic++] = sl.v_off + la;
        res.droplet_mesh.indices[ic++] = sl.v_off + lb;
        res.droplet_mesh.indices[ic++] = sl.v_off + lc;
        const V3 fn = cross3(lpts[lb] - lpts[la], lpts[lc] - lpts[la]);
        lnacc[la] = lnacc[la] + fn; lnacc[lb] = lnacc[lb] + fn; lnacc[lc] = lnacc[lc] + fn;
      };
      for (uint32_t ri = 0u; ri + 1u < rings; ++ri) {
        const uint32_t r0 = ri * segs, r1 = (ri + 1u) * segs;
        for (uint32_t si = 0u; si < segs; ++si) {
          const uint32_t sn = (si + 1u) % segs;
          emit_tri(r0 + si, r0 + sn, r1 + sn);
          emit_tri(r0 + si, r1 + sn, r1 + si);
        }
      }
      const uint32_t tr = (rings - 1u) * segs;
      for (uint32_t si = 0u; si < segs; ++si) emit_tri(tr + si, tr + ((si + 1u) % segs), l_apex);

      for (uint32_t lv = 0u; lv < lnv; ++lv) {
        const uint32_t gv = sl.v_off + lv;
        const V3 nn = safe_norm3(lnacc[lv], nrm);
        res.droplet_mesh.positions[gv * 3u] = lpts[lv].x;
        res.droplet_mesh.positions[gv * 3u + 1u] = lpts[lv].y;
        res.droplet_mesh.positions[gv * 3u + 2u] = lpts[lv].z;
        res.droplet_mesh.normals[gv * 3u] = nn.x;
        res.droplet_mesh.normals[gv * 3u + 1u] = nn.y;
        res.droplet_mesh.normals[gv * 3u + 2u] = nn.z;
        res.droplet_mesh.vertex_uv[gv * 2u] = opt_uv_x;
        res.droplet_mesh.vertex_uv[gv * 2u + 1u] = 0.0f;
        res.droplet_mesh.vertex_ao[gv] = (lv < segs) ? 218u : 248u;
      }
    }
  }, 16u);

  res.skin_bead_footprint_mask.assign(nv, 0.0f);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t vi = b; vi < e; ++vi) {
      const V3 vp{skin_mesh.positions[vi * 3u], skin_mesh.positions[vi * 3u + 1u], skin_mesh.positions[vi * 3u + 2u]};
      float w = 0.0f;
      for (const auto& pd : placed) {
        const float r_lim = pd.base_radius_m * 1.05f;
        const float d2 = len2_3(vp - to_v3(pd.pub.center_m));
        if (d2 <= r_lim * r_lim) w = std::max(w, clamp01(1.0f - std::sqrt(d2) / std::max(1e-6f, r_lim)));
      }
      res.skin_bead_footprint_mask[vi] = w;
    }
  }, 128u);

  size_t dry_v = 0u;
  for (float m : res.skin_bead_footprint_mask) if (m <= 1e-4f) ++dry_v;
  res.dry_skin_fraction_01 = static_cast<float>(dry_v) / static_cast<float>(nv);
  res.total_volume_ml = static_cast<float>(total_vol_mm3 * 1.0e-3);
  res.droplets.reserve(placed.size());
  for (const auto& pd : placed) res.droplets.push_back(pd.pub);
  res.valid = !res.droplets.empty() && !res.droplet_mesh.indices.empty();
  return res;
}

// ============================================================================
// 3. Scenario Pipeline 1: Soft-Tissue Incision + Hemostasis + BioFluid Blood Flow
// ============================================================================

bool IncisionBleedingSession::initialize(
    const bs::anatomy::ProceduralBoneMesh& skin_mesh,
    const bs::anatomy::SoftTissueIncisionSpec& incision_spec,
    const bs::physiology::WoundHemostasisConfig& hemostasis_cfg,
    float floor_y_m,
    const bs::anatomy::ProceduralBoneMesh* secondary_surface_mesh,
    float heart_y_m) {
  initialized_ = false; has_secondary_surface_ = false; probe_id_ = 0u; sim_time_s_ = 0.0f;
  vessel_emitters_.clear(); skin_blood_stain_01_.clear();

  bs::anatomy::SoftTissueIncisionSpec clamped_spec = incision_spec;
  evaluated_age_years_ = clamp_adult_age(clamped_spec.age_years);
  clamped_spec.age_years = evaluated_age_years_;
  incision_ = bs::anatomy::apply_soft_tissue_incision(skin_mesh, clamped_spec);
  if (!incision_.valid || incision_.split_skin_mesh.indices.empty()) return false;

  BioFluidSolverConfig fcfg{};
  fcfg.floor_y_m = floor_y_m; fcfg.enable_floor = true; fcfg.enable_overhang_dripping = true;
  fcfg.enable_filaments = true; fcfg.enable_evaporation = false;
  fcfg.particle_radius_m = 0.0016f; fcfg.smoothing_radius_m = 0.0052f; fcfg.rivulet_bead_threshold_m = 0.00018f;
  solver_ = BioFluidSolver(fcfg);

  base_state_mod_ = {};
  base_state_mod_.hematocrit_01 = clampf(hemostasis_cfg.hematocrit_01, 0.20f, 0.60f);
  base_state_mod_.blood_spo2_01 = clampf(hemostasis_cfg.arterial_spo2_01, 0.65f, 1.0f);
  register_all_catalog_rheologies(solver_, base_state_mod_);
  const auto ven_p = bs::evaluate_biofluid_material(bs::BioFluidKind::BloodVenous, base_state_mod_);
  solver_.register_rheology(biofluid_material_to_pbf_rheology(ven_p, kBioFluidClottingBloodSpeciesId));

  (void)solver_.add_surface_mesh(bone_mesh_to_biofluid_surface(incision_.split_skin_mesh, kSkinSurfaceId, 0.78f, 0.0f));
  if (secondary_surface_mesh != nullptr && !secondary_surface_mesh->indices.empty()) {
    (void)solver_.add_surface_mesh(bone_mesh_to_biofluid_surface(*secondary_surface_mesh, kSecondarySurfaceId, 0.78f, 0.0f));
    has_secondary_surface_ = true;
  }

  bs::physiology::WoundHemostasisConfig hcfg = hemostasis_cfg;
  if (incision_.wound_volume_mm3 > 10.0f) hcfg.wound_cavity_volume_ml = clampf(incision_.wound_volume_mm3 * 1.0e-3f, 0.15f, 45.0f);
  if (incision_.wound_surface_area_mm2 > 5.0f) hcfg.wound_surface_area_cm2 = clampf(incision_.wound_surface_area_mm2 * 1.0e-2f, 0.20f, 150.0f);
  hemostasis_ = bs::physiology::WoundHemostasisSolver(hcfg);

  const auto bleeders = incision_vessels_to_bleeders(incision_.vessel_sites, heart_y_m);
  vessel_emitters_.reserve(bleeders.size());
  auto find_rim = [&](const std::array<float, 3>& vp, std::array<float, 3>& rp, std::array<float, 3>& rn) {
    const V3 q = to_v3(vp);
    float bd2 = std::numeric_limits<float>::max();
    rp = vp; rn = {0.0f, 0.0f, 1.0f};
    auto scan = [&](const std::vector<bs::anatomy::IncisionRimVertex>& rim) {
      for (const auto& rv : rim) {
        const float d2 = len2_3(to_v3(rv.position) - q);
        if (d2 < bd2) { bd2 = d2; rp = rv.position; rn = to_a3(safe_norm3(to_v3(rv.normal), {0.0f, 0.0f, 1.0f})); }
      }
    };
    scan(incision_.left_rim_vertices); scan(incision_.right_rim_vertices);
  };
  for (const auto& b : bleeders) {
    LiveVesselEmitter em{};
    em.site_id = hemostasis_.add_bleeder_site(b);
    em.vessel_kind = b.vessel_kind; em.orifice_pos = b.position; em.exit_dir = b.exit_direction;
    find_rim(b.position, em.rim_skin_pos, em.rim_skin_normal);
    vessel_emitters_.push_back(em);
  }

  skin_blood_stain_01_.assign(incision_.split_skin_mesh.positions.size() / 3u, 0.0f);
  last_hemostasis_frame_ = hemostasis_.evaluate_current_frame();
  sync_blood_rheology_from_coagulum(last_hemostasis_frame_.coagulum);
  initialized_ = true;
  return true;
}

uint32_t IncisionBleedingSession::attach_secondary_surface(
    const bs::anatomy::ProceduralBoneMesh& surface_mesh, float wettability_01, float porosity_01) {
  if (!initialized_ || surface_mesh.indices.empty()) return 0u;
  const uint32_t sid = has_secondary_surface_ ? (kSecondarySurfaceId + 1u) : kSecondarySurfaceId;
  (void)solver_.add_surface_mesh(bone_mesh_to_biofluid_surface(surface_mesh, sid, wettability_01, porosity_01));
  has_secondary_surface_ = true;
  return sid;
}

void IncisionBleedingSession::set_max_fluid_dt_per_step_s(float max_dt_s) noexcept { max_fluid_dt_per_step_s_ = clampf(max_dt_s, 0.01f, 2.0f); }
void IncisionBleedingSession::apply_compression(float pressure_mmhg) noexcept { hemostasis_.set_external_compression_mmhg(pressure_mmhg); }
bool IncisionBleedingSession::apply_disruption(float intensity) noexcept { return hemostasis_.apply_mechanical_disruption(intensity); }
void IncisionBleedingSession::set_elevation_offset_m(float delta_h_m) noexcept { hemostasis_.set_elevation_offset_m(delta_h_m); }

void IncisionBleedingSession::set_probe_pose(
    const std::array<float, 3>& position_m, float radius_m, float wettability_01, bool active) {
  if (!initialized_) return;
  if (probe_id_ == 0u) {
    BioFluidContactProbe pr{};
    pr.position = position_m; pr.radius_m = clampf(radius_m, 0.002f, 0.05f);
    pr.wettability_01 = clamp01(wettability_01); pr.active = active;
    probe_id_ = solver_.add_contact_probe(pr);
  } else {
    (void)solver_.set_contact_probe_pose(probe_id_, position_m);
    (void)solver_.set_contact_probe_active(probe_id_, active);
  }
}

void IncisionBleedingSession::sync_blood_rheology_from_coagulum(const bs::physiology::WoundCoagulumState& coag) {
  const auto art_p = bs::evaluate_biofluid_material(bs::BioFluidKind::BloodArterial, base_state_mod_);
  const auto ven_p = bs::evaluate_biofluid_material(bs::BioFluidKind::BloodVenous, base_state_mod_);
  auto art_r = biofluid_material_to_pbf_rheology(art_p, biofluid_kind_to_species_id(bs::BioFluidKind::BloodArterial));
  auto ven_r = biofluid_material_to_pbf_rheology(ven_p, biofluid_kind_to_species_id(bs::BioFluidKind::BloodVenous));
  auto clot_r = biofluid_material_to_pbf_rheology(ven_p, kBioFluidClottingBloodSpeciesId);

  const float fibrin = clamp01(coag.fibrin_maturity);
  const float pool_mu = std::max(ven_r.viscosity_zero_pa_s, coag.pool_viscosity_pa_s);
  const float pool_tau = std::max(ven_r.extensional_relaxation_s, coag.pool_extensional_relaxation_s);
  const float clot_lmax = clampf(0.012f + 0.20f * pool_tau, 0.012f, 0.090f);

  art_r.viscosity_zero_pa_s = lerpf(art_r.viscosity_zero_pa_s, std::min(pool_mu, 1.5f), 0.35f * fibrin);
  art_r.extensional_relaxation_s = lerpf(art_r.extensional_relaxation_s, pool_tau, 0.45f * fibrin);
  art_r.max_filament_length_m = lerpf(art_r.max_filament_length_m, clot_lmax, 0.45f * fibrin);

  ven_r.viscosity_zero_pa_s = lerpf(ven_r.viscosity_zero_pa_s, std::min(pool_mu, 4.0f), 0.55f * fibrin);
  ven_r.extensional_relaxation_s = lerpf(ven_r.extensional_relaxation_s, pool_tau, 0.65f * fibrin);
  ven_r.max_filament_length_m = lerpf(ven_r.max_filament_length_m, clot_lmax, 0.65f * fibrin);

  clot_r.viscosity_zero_pa_s = clampf(pool_mu, ven_r.viscosity_zero_pa_s, 35.0f);
  clot_r.viscosity_inf_pa_s = clampf(ven_r.viscosity_inf_pa_s * (1.0f + 12.0f * fibrin), 0.003f, clot_r.viscosity_zero_pa_s);
  clot_r.extensional_relaxation_s = clampf(pool_tau, 0.015f, 0.45f);
  clot_r.max_filament_length_m = clot_lmax;

  solver_.register_rheology(art_r); solver_.register_rheology(ven_r); solver_.register_rheology(clot_r);
}

IncisionSessionStepReport IncisionBleedingSession::step(float dt_s) {
  IncisionSessionStepReport rep{};
  if (!initialized_ || !(dt_s > 0.0f) || !std::isfinite(dt_s)) return rep;

  last_hemostasis_frame_ = hemostasis_.step(dt_s);
  sim_time_s_ = last_hemostasis_frame_.simulation_time_s;
  sync_blood_rheology_from_coagulum(last_hemostasis_frame_.coagulum);

  const float fluid_dt = std::min(dt_s, max_fluid_dt_per_step_s_);
  const float r_p = solver_.config().particle_radius_m, v_drop = sphere_vol(r_p);

  for (const auto& pkt : last_hemostasis_frame_.emissions) {
    if (!(pkt.flow_rate_ml_s > 1e-7f)) continue;
    LiveVesselEmitter* em = nullptr;
    for (auto& cand : vessel_emitters_) if (cand.site_id == pkt.site_id) { em = &cand; break; }
    if (em == nullptr) continue;

    uint32_t sp_id = biofluid_kind_to_species_id(bs::BioFluidKind::BloodVenous);
    if (pkt.is_serous_exudate || pkt.fluid_kind == bs::physiology::WoundFluidKind::SerousExudate) sp_id = biofluid_kind_to_species_id(bs::BioFluidKind::SerousExudate);
    else if (pkt.fluid_kind == bs::physiology::WoundFluidKind::ClottingBlood) sp_id = kBioFluidClottingBloodSpeciesId;
    else if (pkt.fluid_kind == bs::physiology::WoundFluidKind::ArterialBlood) sp_id = biofluid_kind_to_species_id(bs::BioFluidKind::BloodArterial);

    const float total_v_m3 = pkt.flow_rate_ml_s * kMlToM3 * fluid_dt;
    const float film_frac = pkt.is_serous_exudate ? 1.0f
                            : ((pkt.vessel_kind == bs::physiology::BleederVesselKind::Arteriole) ? 0.45f
                               : ((pkt.vessel_kind == bs::physiology::BleederVesselKind::Venule) ? 0.72f : 0.92f));
    const float film_vol = total_v_m3 * film_frac, drop_vol = total_v_m3 - film_vol;
    if (film_vol > 1e-13f) (void)solver_.deposit_surface_film(kSkinSurfaceId, em->rim_skin_pos, 0.012f, film_vol, sp_id);
    if (drop_vol > 0.0f && v_drop > 1e-12f) {
      em->accumulated_particle_m3 += drop_vol;
      const V3 rpos = to_v3(em->rim_skin_pos), rnrm = safe_norm3(to_v3(em->rim_skin_normal), {0.0f, 0.0f, 1.0f});
      const V3 edir = safe_norm3(to_v3(pkt.exit_direction) * 0.40f + rnrm * 0.60f, rnrm);
      V3 tu{}, tv{}; make_ortho_basis(edir, tu, tv);
      const float spd = (pkt.vessel_kind == bs::physiology::BleederVesselKind::Arteriole)
                            ? clampf(pkt.exit_speed_m_s, 0.12f, 1.80f)
                            : clampf(pkt.exit_speed_m_s * 0.50f, 0.04f, 0.20f);
      while (em->accumulated_particle_m3 >= v_drop && solver_.particles().size() < solver_.config().max_particles) {
        em->accumulated_particle_m3 -= v_drop;
        const uint32_t seq = em->spawn_counter++;
        const float ang = static_cast<float>(seq) * kGoldenAngleRad;
        const V3 jit = (tu * std::cos(ang) + tv * std::sin(ang)) * (0.0012f * static_cast<float>((seq % 5u) + 1u) * 0.2f);
        (void)solver_.add_particle(to_a3(rpos + rnrm * (r_p + 0.0022f) + jit), to_a3(edir * spd), v_drop, sp_id);
      }
    }
  }

  solver_.step(fluid_dt);

  const uint32_t serous_sp = biofluid_kind_to_species_id(bs::BioFluidKind::SerousExudate);
  if (const auto* sf = solver_.find_surface_field(kSkinSurfaceId)) {
    double sum_w = 0.0; float max_w = 0.0f;
    for (size_t i = 0u; i < sf->wetness_01.size(); ++i) {
      const float w = sf->wetness_01[i];
      sum_w += static_cast<double>(w); max_w = std::max(max_w, w);
      if (i < skin_blood_stain_01_.size() && sf->species_id[i] != 0u && sf->species_id[i] != serous_sp) {
        skin_blood_stain_01_[i] = std::max(skin_blood_stain_01_[i], w);
      }
    }
    rep.max_skin_wetness_01 = max_w;
    rep.mean_skin_wetness_01 = sf->wetness_01.empty() ? 0.0f : static_cast<float>(sum_w / static_cast<double>(sf->wetness_01.size()));
  }

  const auto& clot_r = solver_.get_rheology(kBioFluidClottingBloodSpeciesId);
  rep.simulation_time_s = sim_time_s_;
  rep.hemostasis_frame = last_hemostasis_frame_;
  rep.fluid_stats = solver_.compute_volume_stats();
  rep.active_blood_viscosity_pa_s = clot_r.viscosity_zero_pa_s;
  rep.active_blood_extensional_relaxation_s = clot_r.extensional_relaxation_s;
  rep.floor_puddle_volume_ml = static_cast<float>(total_puddle_volume_m3(solver_) * static_cast<double>(kM3ToMl));
  if (probe_id_ != 0u) if (const auto* pr = solver_.find_contact_probe(probe_id_)) rep.probe_carried_volume_ml = pr->carried_volume_m3 * kM3ToMl;
  if (has_secondary_surface_) if (const auto* s2 = solver_.find_surface_field(kSecondarySurfaceId)) rep.secondary_surface_volume_ml = static_cast<float>(s2->total_volume_m3() * static_cast<double>(kM3ToMl));
  return rep;
}

IncisionSceneExport IncisionBleedingSession::export_scene_meshes() const {
  IncisionSceneExport out{};
  if (!initialized_) return out;
  out.split_skin_mesh = incision_.split_skin_mesh;
  out.wound_interior_mesh = incision_.wound_interior_mesh;
  out.coagulum = last_hemostasis_frame_.coagulum;
  out.fluid_stats = solver_.compute_volume_stats();

  const bs::BioFluidKind dom_k = (incision_.arteriole_count > 0u && out.coagulum.fibrin_maturity < 0.35f)
                                     ? bs::BioFluidKind::BloodArterial : bs::BioFluidKind::BloodVenous;
  out.fluid_mesh = biofluid_render_mesh_to_bone_mesh(solver_.extract_fluid_geometry(), dom_k, "BioFluid_WoundBlood");
  if (const auto* sf = solver_.find_surface_field(kSkinSurfaceId)) out.skin_wetness_01 = sf->wetness_01;
  else out.skin_wetness_01.assign(out.split_skin_mesh.positions.size() / 3u, 0.0f);
  out.skin_blood_stain_01 = skin_blood_stain_01_;

  const float ery_boost = 0.65f + 0.70f * clamp01(out.coagulum.periwound_erythema);
  out.skin_periwound_erythema_01.resize(incision_.periwound_erythema.size());
  for (size_t i = 0u; i < incision_.periwound_erythema.size(); ++i) {
    out.skin_periwound_erythema_01[i] = clamp01(incision_.periwound_erythema[i] * ery_boost);
  }
  out.blood_optical_params = biofluid_kind_to_optical_params(dom_k, base_state_mod_);
  out.blood_optical_params.roughness = clampf(out.coagulum.coagulum_roughness, 0.008f, 0.72f);
  return out;
}

bs::render::WetSkinMaterialState IncisionBleedingSession::evaluate_skin_vertex_optics(
    size_t vertex_idx, const bs::render::WetSkinMaterialState& dry_skin) const noexcept {
  if (!initialized_) return dry_skin;
  const auto* sf = solver_.find_surface_field(kSkinSurfaceId);
  if (sf == nullptr || vertex_idx >= sf->wetness_01.size()) return dry_skin;
  const float cov = clamp01(std::max(sf->wetness_01[vertex_idx],
                                     (vertex_idx < skin_blood_stain_01_.size()) ? (0.45f * skin_blood_stain_01_[vertex_idx]) : 0.0f));
  if (cov <= 1e-4f) return dry_skin;
  const auto kind = species_id_to_biofluid_kind(sf->species_id[vertex_idx]).value_or(bs::BioFluidKind::BloodVenous);
  return bs::render::apply_wet_film_to_skin_material(
      dry_skin, biofluid_kind_to_optical_params(kind, base_state_mod_), cov, std::max(0.05f, sf->thickness_m[vertex_idx] * 1000.0f), 0.75f);
}

IncisionBleedingSession initialize_incision_session(
    const bs::anatomy::ProceduralBoneMesh& skin_mesh, const bs::anatomy::SoftTissueIncisionSpec& incision_spec,
    const bs::physiology::WoundHemostasisConfig& hemostasis_cfg, float floor_y_m,
    const bs::anatomy::ProceduralBoneMesh* secondary_surface_mesh, float heart_y_m) {
  IncisionBleedingSession s{};
  (void)s.initialize(skin_mesh, incision_spec, hemostasis_cfg, floor_y_m, secondary_surface_mesh, heart_y_m);
  return s;
}

// ============================================================================
// 4. Scenario Pipeline 2: Adult Female Arousal, Perineal XPBD, Flow & Transfer
// ============================================================================

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)

bool PerinealFluidSession::initialize(
    const bs::BodyGenome& genome, const bs::anatomy::FemalePerinealOptions& perineal_spec,
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh,
    float floor_y_m, const bs::anatomy::PerinealPelvicAnchors& anchors) {
  enabled_ = false; initialized_ = false; has_thigh_surface_ = false; has_external_target_ = false;
  probe_id_ = 0u; probe_has_prev_pos_ = false; sim_time_s_ = 0.0f; last_arousal_duration_s_ = 0.0f;
  cumulative_secretion_ml_ = 0.0f; released_pool_ml_ = 0.0f; drip_accum_m3_ = 0.0f; drip_spawn_counter_ = 0u; mesh_sync_counter_ = 0u;
  labia_vertex_indices_.clear(); xpbd_regions_.clear();

  genome_ = genome; genome_.sex = bs::BiologicalSex::Female;
  evaluated_age_years_ = clamp_adult_age(
      std::isfinite(perineal_spec.age_years) ? perineal_spec.age_years : static_cast<float>(genome.age_years));
  genome_.age_years = static_cast<double>(evaluated_age_years_);

  bs::anatomy::FemalePerinealOptions opt = perineal_spec;
  opt.age_years = evaluated_age_years_; opt.collapse_to_homologue = false;
  build_result_ = bs::anatomy::build_female_external_perineal_anatomy(opt, anchors);
  if (!build_result_.edition_enabled || build_result_.collapsed || build_result_.total_vertices == 0u) return false;

  perineal_mesh_ = build_result_.mesh;
  live_landmarks_ = build_result_.landmarks;
  const size_t nv = perineal_mesh_.positions.size() / 3u;
  const bool has_nrm = (perineal_mesh_.normals.size() == nv * 3u);

  float mons_y_min = 1e9f, mons_y_max = -1e9f;
  for (size_t i = 0u; i < nv && i < build_result_.vertex_subregion.size(); ++i) {
    if (build_result_.vertex_subregion[i] == bs::anatomy::PerinealSubRegion::MonsPubis) {
      const float y = perineal_mesh_.positions[i * 3u + 1u];
      mons_y_min = std::min(mons_y_min, y); mons_y_max = std::max(mons_y_max, y);
    }
  }
  const float mons_pin_y = (mons_y_max > mons_y_min) ? (mons_y_max - 0.14f * (mons_y_max - mons_y_min)) : 1e9f;

  xpbd_regions_.resize(nv);
  for (size_t i = 0u; i < nv; ++i) {
    const auto sr = (i < build_result_.vertex_subregion.size()) ? build_result_.vertex_subregion[i] : bs::anatomy::PerinealSubRegion::Vestibule;
    const bool pin_mons = (sr == bs::anatomy::PerinealSubRegion::MonsPubis && perineal_mesh_.positions[i * 3u + 1u] >= mons_pin_y);
    xpbd_regions_[i] = map_subregion_to_xpbd_region(sr, pin_mons);
    // Track exposed external mucosal surfaces (excluding buried superior back-caps and deep internal canal collar).
    const float py = perineal_mesh_.positions[i * 3u + 1u];
    const float ny = has_nrm ? perineal_mesh_.normals[i * 3u + 1u] : -1.0f;
    const bool deep_canal = (sr == bs::anatomy::PerinealSubRegion::VaginalIntroitus &&
                             py > live_landmarks_.introitus_emitter_pos[1] + 0.010f);
    if (ny <= 0.35f && !deep_canal &&
        (sr == bs::anatomy::PerinealSubRegion::LabiaMinoraL ||
         sr == bs::anatomy::PerinealSubRegion::LabiaMinoraR ||
         sr == bs::anatomy::PerinealSubRegion::Vestibule ||
         sr == bs::anatomy::PerinealSubRegion::VaginalIntroitus ||
         sr == bs::anatomy::PerinealSubRegion::Fourchette)) {
      labia_vertex_indices_.push_back(static_cast<uint32_t>(i));
    }
  }
  if (!xpbd_.initialize(perineal_mesh_, xpbd_regions_)) return false;

  anchor_introitus_v_ = find_nearest_vertex_on_bone_mesh(perineal_mesh_, live_landmarks_.introitus_emitter_pos);
  anchor_bartholin_l_v_ = find_nearest_vertex_on_bone_mesh(perineal_mesh_, live_landmarks_.bartholin_l_pos);
  anchor_bartholin_r_v_ = find_nearest_vertex_on_bone_mesh(perineal_mesh_, live_landmarks_.bartholin_r_pos);
  anchor_skene_v_ = find_nearest_vertex_on_bone_mesh(perineal_mesh_, live_landmarks_.skene_urethral_pos);
  anchor_fourchette_v_ = find_nearest_vertex_on_bone_mesh(perineal_mesh_, live_landmarks_.fourchette_pool_pos);
  anchor_drip_ridge_v_ = find_nearest_vertex_on_bone_mesh(perineal_mesh_, live_landmarks_.perineal_drip_ridge_pos);

  BioFluidSolverConfig fcfg{};
  fcfg.floor_y_m = floor_y_m; fcfg.enable_floor = true; fcfg.enable_overhang_dripping = true;
  fcfg.enable_filaments = true; fcfg.enable_evaporation = false;
  fcfg.particle_radius_m = 0.0015f; fcfg.smoothing_radius_m = 0.0048f; fcfg.rivulet_bead_threshold_m = 0.00016f;
  solver_ = BioFluidSolver(fcfg);

  bs::physiology::BioFluidPhysiologyInput init_p{};
  init_p.hydration_01 = hydration_01_; init_p.arousal_intensity_01 = clamp01(opt.arousal_01);
  init_p.ovulatory_phase_01 = ovulatory_phase_01_;
  last_state_mod_ = bs::physiology::evaluate_biofluid_physiology(genome_, init_p).state_mod;
  register_all_catalog_rheologies(solver_, last_state_mod_);

  (void)solver_.add_surface_mesh(bone_mesh_to_biofluid_surface(perineal_mesh_, kPerinealSurfaceId, 0.96f, 0.0f));
  if (thigh_surface_mesh != nullptr && !thigh_surface_mesh->indices.empty()) {
    (void)solver_.add_surface_mesh(bone_mesh_to_biofluid_surface(*thigh_surface_mesh, kThighSurfaceId, 0.76f, 0.0f));
    has_thigh_surface_ = true;
  }
  if (external_target_mesh != nullptr && !external_target_mesh->indices.empty()) {
    (void)solver_.add_surface_mesh(bone_mesh_to_biofluid_surface(*external_target_mesh, kExternalTargetSurfaceId, 0.80f, 0.0f));
    has_external_target_ = true;
  }

  BioFluidContactProbe pr{};
  pr.position = {live_landmarks_.introitus_emitter_pos[0], live_landmarks_.introitus_emitter_pos[1] - 0.08f, live_landmarks_.introitus_emitter_pos[2] + 0.08f};
  pr.radius_m = probe_radius_m_; pr.wettability_01 = 0.82f; pr.active = false;
  probe_id_ = solver_.add_contact_probe(pr);
  enabled_ = true; initialized_ = true;
  return true;
}

void PerinealFluidSession::set_ovulatory_phase_01(float v) noexcept { ovulatory_phase_01_ = clamp01(v); }
void PerinealFluidSession::set_hydration_01(float v) noexcept { hydration_01_ = clamp01(v); }
void PerinealFluidSession::set_probe_radius_m(float r) noexcept { probe_radius_m_ = clampf(r, 0.003f, 0.030f); }

void PerinealFluidSession::sync_live_landmarks() noexcept {
  auto shift_lm = [&](std::array<float, 3>& dst, const std::array<float, 3>& rest_lm, uint32_t v_idx) {
    const size_t o = static_cast<size_t>(v_idx) * 3u;
    if (o + 2u >= perineal_mesh_.positions.size() || o + 2u >= build_result_.mesh.positions.size()) return;
    const V3 cur{perineal_mesh_.positions[o], perineal_mesh_.positions[o + 1u], perineal_mesh_.positions[o + 2u]};
    const V3 rst{build_result_.mesh.positions[o], build_result_.mesh.positions[o + 1u], build_result_.mesh.positions[o + 2u]};
    dst = to_a3(to_v3(rest_lm) + (cur - rst));
  };
  shift_lm(live_landmarks_.introitus_emitter_pos, build_result_.landmarks.introitus_emitter_pos, anchor_introitus_v_);
  shift_lm(live_landmarks_.bartholin_l_pos, build_result_.landmarks.bartholin_l_pos, anchor_bartholin_l_v_);
  shift_lm(live_landmarks_.bartholin_r_pos, build_result_.landmarks.bartholin_r_pos, anchor_bartholin_r_v_);
  shift_lm(live_landmarks_.skene_urethral_pos, build_result_.landmarks.skene_urethral_pos, anchor_skene_v_);
  shift_lm(live_landmarks_.fourchette_pool_pos, build_result_.landmarks.fourchette_pool_pos, anchor_fourchette_v_);
  shift_lm(live_landmarks_.perineal_drip_ridge_pos, build_result_.landmarks.perineal_drip_ridge_pos, anchor_drip_ridge_v_);
}

PerinealFluidStepReport PerinealFluidSession::step(
    float dt_s, float arousal_01, float arousal_duration_s, float thigh_abduction_deg,
    const std::array<float, 3>& finger_probe_pos, bool finger_probe_active) {
  PerinealFluidStepReport rep{};
  rep.enabled = enabled_;
  if (!initialized_ || !enabled_ || !(dt_s > 0.0f) || !std::isfinite(dt_s)) return rep;

  const float ar_in = clamp01(arousal_01), dur_s = clampf(arousal_duration_s, 0.0f, 7200.0f);
  const float abd_deg = clampf(thigh_abduction_deg, 0.0f, 75.0f);

  bs::physiology::BioFluidPhysiologyInput phys_in{};
  phys_in.hydration_01 = hydration_01_; phys_in.arousal_intensity_01 = ar_in;
  phys_in.arousal_duration_s = dur_s; phys_in.ovulatory_phase_01 = ovulatory_phase_01_;
  const auto phys_snap = bs::physiology::evaluate_biofluid_physiology(genome_, phys_in);
  last_state_mod_ = phys_snap.state_mod;

  const uint32_t vest_sp = biofluid_kind_to_species_id(bs::BioFluidKind::VestibularLubrication);
  const uint32_t cerv_sp = biofluid_kind_to_species_id(bs::BioFluidKind::CervicalMucus);
  solver_.register_rheology(biofluid_material_to_pbf_rheology(
      bs::evaluate_biofluid_material(bs::BioFluidKind::VestibularLubrication, last_state_mod_), vest_sp));
  solver_.register_rheology(biofluid_material_to_pbf_rheology(
      bs::evaluate_biofluid_material(bs::BioFluidKind::CervicalMucus, last_state_mod_), cerv_sp));

  auto build_tribological_wetness = [](const SurfaceWetnessField& sf) {
    // Stribeck mucosal lubrication saturates at h ~ 120 um (full hydrodynamic mucin film).
    std::vector<float> lub(sf.thickness_m.size(), 0.0f);
    for (size_t i = 0u; i < sf.thickness_m.size(); ++i) {
      lub[i] = clamp01(std::max(sf.wetness_01[i], sf.thickness_m[i] / 0.00012f));
    }
    return lub;
  };
  if (const auto* pf = solver_.find_surface_field(kPerinealSurfaceId)) {
    xpbd_.set_vertex_wetness(build_tribological_wetness(*pf));
  }

  PerinealPhysicsParams xp{};
  xp.age_years = evaluated_age_years_; xp.arousal_01 = phys_snap.pelvic_vasocongestion_01;
  xp.thigh_abduction_deg = abd_deg; xp.global_wetness_01 = 0.0f; xp.substeps = 2; xp.fairing_iterations = 1;

  std::vector<SoftTissueContactProbe> xprobes;
  if (finger_probe_active) {
    SoftTissueContactProbe sp{};
    sp.probe_id = probe_id_; sp.shape = ContactProbeShape::Sphere; sp.position_m = finger_probe_pos;
    if (probe_has_prev_pos_) sp.velocity_mps = to_a3((to_v3(finger_probe_pos) - to_v3(prev_probe_pos_)) * (1.0f / dt_s));
    sp.radius_m = probe_radius_m_; sp.active = true;
    if (const auto* pr = solver_.find_contact_probe(probe_id_)) sp.wetness_01 = clamp01(pr->carried_volume_m3 / 4.0e-8f);
    xprobes.push_back(sp);
  }
  rep.xpbd_report = xpbd_.step(perineal_mesh_, xp, xprobes, dt_s);

  const uint32_t sync_seq = mesh_sync_counter_++;
  if (finger_probe_active || (sync_seq % 4u == 0u)) {
    const size_t nv = perineal_mesh_.positions.size() / 3u;
    std::vector<std::array<float, 3>> new_pos(nv);
    for (size_t i = 0u; i < nv; ++i) {
      new_pos[i] = {perineal_mesh_.positions[i * 3u], perineal_mesh_.positions[i * 3u + 1u], perineal_mesh_.positions[i * 3u + 2u]};
    }
    (void)solver_.update_surface_mesh_positions(kPerinealSurfaceId, new_pos, dt_s);
  }
  sync_live_landmarks();

  float emit_ml = (phys_snap.vestibular_lubrication_rate_ml_min / 60.0f) * dt_s;
  const float target_pool_ml = 0.42f * std::max(0.0f, phys_snap.vestibular_fluid_volume_ml - 0.72f);
  if (target_pool_ml > released_pool_ml_ && dur_s >= last_arousal_duration_s_) {
    const float catchup = std::min(target_pool_ml - released_pool_ml_, 0.18f);
    emit_ml += catchup; released_pool_ml_ += catchup;
  }
  last_arousal_duration_s_ = dur_s;
  cumulative_secretion_ml_ += emit_ml;

  const float emit_m3 = emit_ml * kMlToM3;
  if (emit_m3 > 1e-13f) {
    // 1) Self-limiting Starling mucosal epithelial transudation: smoothly saturates exposed labial
    //    & vestibular mucosa up to its natural glistening boundary film (~0.58 mm, wetness -> 1.0)
    //    while compensating for active downhill drainage; any surplus routes to fourchette & drip pool!
    float overflow_m3 = emit_m3 * 0.25f;
    float film_budget_m3 = emit_m3 - overflow_m3;
    if (const auto* pf_cur = solver_.find_surface_field(kPerinealSurfaceId);
        pf_cur != nullptr && !labia_vertex_indices_.empty()) {
      constexpr float kTargetMucosalFilmM = 0.00050f;
      double deficit_sum = 0.0;
      std::vector<float> v_def(labia_vertex_indices_.size(), 0.0f);
      for (size_t k = 0u; k < labia_vertex_indices_.size(); ++k) {
        const uint32_t vi = labia_vertex_indices_[k];
        if (vi >= pf_cur->vertex_area_m2.size()) continue;
        const float dh = std::max(0.0f, kTargetMucosalFilmM - pf_cur->thickness_m[vi]);
        const float def_v = dh * pf_cur->vertex_area_m2[vi];
        v_def[k] = def_v;
        deficit_sum += static_cast<double>(def_v);
      }
      if (deficit_sum > 1e-14) {
        const float trans_take = std::min(film_budget_m3 * 0.92f, static_cast<float>(deficit_sum));
        const float frac = trans_take / static_cast<float>(deficit_sum);
        for (size_t k = 0u; k < labia_vertex_indices_.size(); ++k) {
          const float dv = v_def[k] * frac;
          if (dv > 1e-15f) {
            (void)solver_.deposit_surface_vertex_volume(kPerinealSurfaceId, labia_vertex_indices_[k], dv, vest_sp);
          }
        }
        film_budget_m3 = std::max(0.0f, film_budget_m3 - trans_take);
      }
    }
    // 2) Surplus Bartholin/Skene/fourchette mucin pools at the inferior posterior fourchette & drip ridge.
    const float gland_m3 = film_budget_m3 * 0.60f;
    overflow_m3 += (film_budget_m3 - gland_m3);
    const float gland_share = clampf(
        phys_snap.bartholin_skene_rate_ml_min / std::max(0.01f, phys_snap.vestibular_lubrication_rate_ml_min),
        0.15f, 0.45f);
    if (gland_m3 > 1e-13f) {
      const float mucin_frac = clampf(0.14f + 0.35f * gland_share * (0.45f + 0.55f * ovulatory_phase_01_), 0.14f, 0.34f);
      const float vest_frac = 1.0f - mucin_frac;
      (void)solver_.deposit_surface_film(kPerinealSurfaceId, live_landmarks_.bartholin_l_pos, 0.016f, gland_m3 * (0.28f * vest_frac), vest_sp);
      (void)solver_.deposit_surface_film(kPerinealSurfaceId, live_landmarks_.bartholin_r_pos, 0.016f, gland_m3 * (0.28f * vest_frac), vest_sp);
      (void)solver_.deposit_surface_film(kPerinealSurfaceId, live_landmarks_.skene_urethral_pos, 0.014f, gland_m3 * mucin_frac, cerv_sp);
      (void)solver_.deposit_surface_film(kPerinealSurfaceId, live_landmarks_.fourchette_pool_pos, 0.018f, gland_m3 * (0.44f * vest_frac), vest_sp);
    }

    const float r_p = solver_.config().particle_radius_m, v_drop = sphere_vol(r_p);
    if (v_drop > 1e-12f && (phys_snap.pelvic_vasocongestion_01 > 0.15f || ar_in > 0.25f)) {
      drip_accum_m3_ += overflow_m3;
      const V3 drip_base = to_v3(live_landmarks_.perineal_drip_ridge_pos);
      const V3 fourch_base = to_v3(live_landmarks_.fourchette_pool_pos);
      // Narrower thigh abduction clings more lubrication onto inner thighs; wide abduction drips freely to floor.
      const uint32_t thigh_mod = has_thigh_surface_ ? static_cast<uint32_t>(std::clamp(std::lround(10.0f * clampf(0.62f - 0.0055f * abd_deg, 0.30f, 0.65f)), 3L, 7L)) : 0u;
      while (drip_accum_m3_ >= v_drop && solver_.particles().size() < solver_.config().max_particles) {
        drip_accum_m3_ -= v_drop;
        const uint32_t seq = drip_spawn_counter_++;
        if (has_thigh_surface_ && ((seq % 10u) < thigh_mod)) {
          (void)solver_.add_particle({fourch_base.x + 0.020f, fourch_base.y - 0.005f, fourch_base.z + 0.002f},
                                     {0.055f, -0.06f, 0.0f}, v_drop, vest_sp);
        } else {
          const float ang = static_cast<float>(seq) * kGoldenAngleRad;
          (void)solver_.add_particle({drip_base.x + 0.0012f * std::cos(ang), drip_base.y - (r_p + 0.004f),
                                      drip_base.z + 0.0012f * std::sin(ang)}, {0.0f, -0.08f, -0.01f}, v_drop, vest_sp);
        }
      }
    }
  }

  (void)solver_.set_contact_probe_active(probe_id_, finger_probe_active);
  const bool had_prev = probe_has_prev_pos_;
  const std::array<float, 3> prev_p = prev_probe_pos_;
  if (finger_probe_active) {
    prev_probe_pos_ = finger_probe_pos; probe_has_prev_pos_ = true;
  } else {
    probe_has_prev_pos_ = false;
  }
  step_solver_with_probe_wipe(solver_, probe_id_, dt_s, prev_p, finger_probe_pos, probe_radius_m_, had_prev, finger_probe_active);
  sim_time_s_ += dt_s;

  float mean_labia_wet = 0.0f, max_perineal_wet = 0.0f;
  if (const auto* pf = solver_.find_surface_field(kPerinealSurfaceId)) {
    const auto lub_wet = build_tribological_wetness(*pf);
    xpbd_.set_vertex_wetness(lub_wet);
    for (float w : lub_wet) max_perineal_wet = std::max(max_perineal_wet, w);
    if (!labia_vertex_indices_.empty()) {
      double acc = 0.0;
      for (uint32_t vi : labia_vertex_indices_) if (vi < lub_wet.size()) acc += static_cast<double>(lub_wet[vi]);
      mean_labia_wet = static_cast<float>(acc / static_cast<double>(labia_vertex_indices_.size()));
    }
  }

  const auto fstats = solver_.compute_volume_stats();
  rep.enabled = true; rep.simulation_time_s = sim_time_s_; rep.evaluated_age_years = evaluated_age_years_;
  rep.arousal_01 = ar_in; rep.arousal_duration_s = dur_s; rep.pelvic_vasocongestion_01 = phys_snap.pelvic_vasocongestion_01;
  rep.secretion_rate_ml_min = phys_snap.vestibular_lubrication_rate_ml_min; rep.cumulative_secretion_ml = cumulative_secretion_ml_;
  rep.mean_labia_wetness_01 = mean_labia_wet; rep.max_perineal_wetness_01 = max_perineal_wet;
  rep.effective_labia_friction_mu = evaluate_mucocutaneous_friction_mu(PerinealTissueRegion::LabiaMinoraL, mean_labia_wet);
  rep.clitoral_glans_modulus_kpa = evaluate_perineal_region_material(
      PerinealTissueRegion::ClitoralGlans, evaluated_age_years_, phys_snap.pelvic_vasocongestion_01).youngs_modulus_kpa;
  rep.floor_puddle_volume_ml = static_cast<float>(total_puddle_volume_m3(solver_) * static_cast<double>(kM3ToMl));
  if (has_thigh_surface_) if (const auto* tf = solver_.find_surface_field(kThighSurfaceId)) rep.thigh_wet_volume_ml = static_cast<float>(tf->total_volume_m3() * static_cast<double>(kM3ToMl));
  if (has_external_target_) if (const auto* ef = solver_.find_surface_field(kExternalTargetSurfaceId)) rep.external_target_volume_ml = static_cast<float>(ef->total_volume_m3() * static_cast<double>(kM3ToMl));
  if (const auto* pr = solver_.find_contact_probe(probe_id_)) rep.probe_carried_volume_ml = pr->carried_volume_m3 * kM3ToMl;
  rep.active_filament_count = fstats.active_filament_count; rep.total_filaments_spawned = fstats.total_filaments_spawned;
  rep.total_overhang_drops = fstats.total_overhang_drops; rep.fluid_stats = fstats;
  return rep;
}

PerinealSceneExport PerinealFluidSession::export_scene_meshes() const {
  PerinealSceneExport out{};
  out.enabled = enabled_;
  if (!initialized_ || !enabled_) return out;
  out.perineal_mesh = perineal_mesh_;
  out.fluid_mesh = biofluid_render_mesh_to_bone_mesh(
      solver_.extract_fluid_geometry(), bs::BioFluidKind::VestibularLubrication, "BioFluid_PerinealLubrication");
  if (const auto* pf = solver_.find_surface_field(kPerinealSurfaceId)) out.perineal_wetness_01 = pf->wetness_01;
  if (has_thigh_surface_) if (const auto* tf = solver_.find_surface_field(kThighSurfaceId)) out.thigh_wetness_01 = tf->wetness_01;
  if (has_external_target_) if (const auto* ef = solver_.find_surface_field(kExternalTargetSurfaceId)) out.external_target_wetness_01 = ef->wetness_01;
  out.lubrication_optical_params = biofluid_kind_to_optical_params(bs::BioFluidKind::VestibularLubrication, last_state_mod_);
  return out;
}

PerinealFluidSession initialize_perineal_session(
    const bs::BodyGenome& genome, const bs::anatomy::FemalePerinealOptions& perineal_spec,
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh,
    float floor_y_m, const bs::anatomy::PerinealPelvicAnchors& anchors) {
  PerinealFluidSession s{};
  (void)s.initialize(genome, perineal_spec, thigh_surface_mesh, external_target_mesh, floor_y_m, anchors);
  return s;
}

#else  // BS_EDITION_FULL == 0 (CENSORED): strict clean zero-warning no-op stubs

bool PerinealFluidSession::initialize(
    const bs::BodyGenome& genome, const DisabledSpec& spec,
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh, float floor_y_m) {
  (void)genome; (void)spec; (void)thigh_surface_mesh; (void)external_target_mesh; (void)floor_y_m;
  enabled_ = false; initialized_ = false;
  return false;
}

PerinealFluidStepReport PerinealFluidSession::step(
    float dt_s, float arousal_01, float arousal_duration_s, float thigh_abduction_deg,
    const std::array<float, 3>& finger_probe_pos, bool finger_probe_active) {
  (void)dt_s; (void)arousal_01; (void)arousal_duration_s; (void)thigh_abduction_deg;
  (void)finger_probe_pos; (void)finger_probe_active;
  return PerinealFluidStepReport{};
}

PerinealSceneExport PerinealFluidSession::export_scene_meshes() const { return PerinealSceneExport{}; }

PerinealFluidSession initialize_perineal_session(
    const bs::BodyGenome& genome, const PerinealFluidSession::DisabledSpec& spec,
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh, float floor_y_m) {
  PerinealFluidSession s{};
  (void)s.initialize(genome, spec, thigh_surface_mesh, external_target_mesh, floor_y_m);
  return s;
}

#endif

// ============================================================================
// 5. Scenario Pipeline 3: Whole-Body Internal Cavities & Systemic Fluids
// ============================================================================

WholeBodyBioFluidReport attach_whole_body_biofluids(
    bs::anatomy::ProceduralSkeleton& skel, const bs::BodyGenome& genome,
    const bs::physiology::BioFluidPhysiologyInput& phys_in, const WholeBodyBioFluidOptions& opts) {
  WholeBodyBioFluidReport rep{};
  bs::BodyGenome adult_genome = genome;
  const float age_c = clamp_adult_age(static_cast<float>(genome.age_years));
  adult_genome.age_years = static_cast<double>(age_c);
  rep.evaluated_age_years = age_c;

  rep.physiology = bs::physiology::evaluate_biofluid_physiology(adult_genome, phys_in);
  if (opts.bristol_override_1to7 >= 1.0f && opts.bristol_override_1to7 <= 7.0f) {
    rep.physiology.bristol_scale_1to7 = opts.bristol_override_1to7;
    rep.physiology.state_mod.bristol_scale_1to7 = opts.bristol_override_1to7;
  }

  BioFluidCavitySpec cspec{};
  cspec.gravity_dir = to_a3(safe_norm3(to_v3(opts.gravity_dir), {0.0f, -1.0f, 0.0f}));
  // Couple both postprandial chyme and acute post-drinking water retention into gastric lumen fill.
  const float drink_ret = 0.14f * clamp01((phys_in.hydration_01 - 0.60f) / 0.40f);
  cspec.gastric_fill_01 = clampf(rep.physiology.gastric_fluid_volume_ml / 560.0f + drink_ret, 0.14f, 0.90f);
  cspec.gastric_ph = rep.physiology.gastric_ph;
  cspec.bladder_fill_01 = clampf(rep.physiology.bladder_urine_volume_ml / std::max(220.0f, rep.physiology.bladder_capacity_ml), 0.08f, 0.95f);
  cspec.urine_osmolarity_mosm_kg = rep.physiology.urine_osmolarity_mosm_kg;
  cspec.gallbladder_fill_01 = clampf(rep.physiology.gallbladder_bile_volume_ml / 32.0f, 0.18f, 0.90f);
  cspec.bristol_scale_1to7 = clampf(rep.physiology.bristol_scale_1to7, 1.0f, 7.0f);
  cspec.small_intestine_fill_01 = clampf(0.34f + 0.28f * clamp01(phys_in.meal_postprandial_01) + 0.24f * clamp01(phys_in.diarrhea_severity_01), 0.18f, 0.88f);
  cspec.large_intestine_fill_01 = clampf(0.36f + 0.44f * clamp01(rep.physiology.colonic_fluid_volume_ml / 900.0f), 0.22f, 0.90f);
  cspec.peristalsis_phase_01 = opts.peristalsis_phase_01;
  cspec.rhinitis_01 = clamp01(phys_in.rhinitis_severity_01);
  cspec.oral_hydration_01 = clamp01(phys_in.oral_hydration_01);
  cspec.ripple_time_s = opts.ripple_time_s;
  cspec.ripple_amplitude_mm = opts.ripple_amplitude_mm;

  bs::anatomy::CavityFluidOptions copt = opts.cavity_options;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Integrate accumulated Bartholin/vestibular fluid over simulated `arousal_duration_s` without waiting real-time.
  const float accum_pool_01 = clamp01((rep.physiology.vestibular_fluid_volume_ml - 0.70f) / 10.0f);
  cspec.arousal_01 = clamp01(std::max({rep.physiology.pelvic_vasocongestion_01,
                                       phys_in.arousal_intensity_01 * 0.45f,
                                       accum_pool_01}));
  cspec.menstrual_01 = clamp01(phys_in.menstrual_flow_01);
  if (cspec.menstrual_01 > 0.02f) copt.include_uterine_menstrual_pool = true;
#endif

  rep.cavity_spec = cspec;
  rep.cavity_audit = bs::anatomy::attach_biofluid_cavities_to_skeleton(skel, adult_genome, cspec, copt);

  const auto& mod = rep.physiology.state_mod;
  rep.gastric_material = bs::evaluate_biofluid_material(bs::BioFluidKind::GastricJuice, mod);
  rep.urine_material = bs::evaluate_biofluid_material(bs::BioFluidKind::Urine, mod);
  rep.colonic_material = bs::evaluate_biofluid_material(bs::BioFluidKind::FecalSlurryDiarrhea, mod);
  rep.saliva_material = bs::evaluate_biofluid_material(bs::BioFluidKind::Saliva, mod);
  rep.nasal_material = bs::evaluate_biofluid_material(
      (phys_in.rhinitis_severity_01 > 0.45f) ? bs::BioFluidKind::NasalMucusThick : bs::BioFluidKind::NasalMucusWatery, mod);
  rep.gastric_optics = biofluid_kind_to_optical_params(bs::BioFluidKind::GastricJuice, mod);
  rep.urine_optics = biofluid_kind_to_optical_params(bs::BioFluidKind::Urine, mod);
  rep.colonic_optics = biofluid_kind_to_optical_params(bs::BioFluidKind::FecalSlurryDiarrhea, mod);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  rep.vestibular_material = bs::evaluate_biofluid_material(bs::BioFluidKind::VestibularLubrication, mod);
  rep.cervical_material = bs::evaluate_biofluid_material(bs::BioFluidKind::CervicalMucus, mod);
#endif
  rep.valid = rep.cavity_audit.valid;
  return rep;
}

// ============================================================================
// Top-Level BioFluidBodyPipeline Facade Forwarding
// ============================================================================

WholeBodyBioFluidReport BioFluidBodyPipeline::attach_whole_body_biofluids(
    bs::anatomy::ProceduralSkeleton& skel, const bs::BodyGenome& genome,
    const bs::physiology::BioFluidPhysiologyInput& phys_in, const WholeBodyBioFluidOptions& opts) {
  return bs::physics::attach_whole_body_biofluids(skel, genome, phys_in, opts);
}

SessileDropletFieldResult BioFluidBodyPipeline::generate_sessile_droplet_beading(
    const bs::anatomy::ProceduralBoneMesh& skin_mesh, const SessileDropletConfig& config) {
  return bs::physics::generate_sessile_droplet_beading(skin_mesh, config);
}

IncisionBleedingSession BioFluidBodyPipeline::initialize_incision_session(
    const bs::anatomy::ProceduralBoneMesh& skin_mesh, const bs::anatomy::SoftTissueIncisionSpec& incision_spec,
    const bs::physiology::WoundHemostasisConfig& hemostasis_cfg, float floor_y_m,
    const bs::anatomy::ProceduralBoneMesh* secondary_surface_mesh, float heart_y_m) {
  return bs::physics::initialize_incision_session(
      skin_mesh, incision_spec, hemostasis_cfg, floor_y_m, secondary_surface_mesh, heart_y_m);
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
PerinealFluidSession BioFluidBodyPipeline::initialize_perineal_session(
    const bs::BodyGenome& genome, const bs::anatomy::FemalePerinealOptions& perineal_spec,
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh,
    float floor_y_m, const bs::anatomy::PerinealPelvicAnchors& anchors) {
  return bs::physics::initialize_perineal_session(
      genome, perineal_spec, thigh_surface_mesh, external_target_mesh, floor_y_m, anchors);
}
#else
PerinealFluidSession BioFluidBodyPipeline::initialize_perineal_session(
    const bs::BodyGenome& genome, const PerinealFluidSession::DisabledSpec& spec,
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh, float floor_y_m) {
  return bs::physics::initialize_perineal_session(genome, spec, thigh_surface_mesh, external_target_mesh, floor_y_m);
}
#endif

}  // namespace bs::physics
