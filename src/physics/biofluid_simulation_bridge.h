// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unified End-to-End BioFluid, Perineal Soft-Tissue, Cavity & Soft-Tissue
 * Incision/Hemostasis Simulation Bridge (`bs::physics`, C++20/C++23, ages 18-95y).
 *
 * Connects all core, physiology, anatomy, physics, and optical modules into one
 * cohesive, multi-threaded simulation orchestrator (`BioFluidBodyPipeline`):
 *   1. Exact cross-module converters:
 *      - `biofluid_material_to_pbf_rheology` (`bs::BioFluidMaterialProps` -> `BioFluidRheology`)
 *      - `biofluid_kind_to_optical_kind` / `biofluid_kind_to_optical_params`
 *      - `incision_vessels_to_bleeders` (`IncisionVesselSite` -> `BleederSiteInput`)
 *      - `biofluid_render_mesh_to_bone_mesh` (`BioFluidRenderMesh` -> `ProceduralBoneMesh`)
 *   2. Multi-scale pinned sessile droplet beading generator (`generate_sessile_droplet_beading`):
 *      3-scale hierarchy (micro-dew 0.15-0.45 mm, medium domes 0.6-2.0 mm, large coalesced
 *      2.5-4.8 mm with coalescence depletion zones), non-circular contact-line pinning,
 *      gravity slope hysteresis (~90 deg advancing / ~50 deg receding), and 0.03 mm inward
 *      skin overlap for nested-dielectric index matching while leaving dry skin un-glazed.
 *   3. Scenario Pipeline 1 (`IncisionBleedingSession`):
 *      Soft-tissue incision -> multi-strata wound + transected vessels -> WoundHemostasisSolver
 *      -> dynamic fibrin viscosity/spinnbarkeit BioFluidSolver coupling -> downhill rivulets,
 *      floor dripping/puddling, compression/disruption, and probe-to-object blood transfer.
 *   4. Scenario Pipeline 2 (`PerinealFluidSession`, strictly `BS_EDITION_FULL == 1`):
 *      Adult female sustained arousal physiology -> 13-subregion perineal anatomy ->
 *      two-way wetness-coupled PerinealSoftTissueXpbdSolver (Stribeck friction drop) ->
 *      BioFluidSolver mucosal flow, thigh rivulets, floor drip, viscoelastic filaments,
 *      and contact-probe transfer onto dry external targets.
 *      Strictly compiles as a clean zero-warning, zero-geometry no-op stub when `BS_EDITION_FULL == 0`.
 *   5. Scenario Pipeline 3 (`attach_whole_body_biofluids`):
 *      Evaluates whole-body secretion/GI/renal/airway physiology -> auto-populates
 *      `CavityFluidSpec` -> attaches zero-poke gravity-aligned internal cavity meshes.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "anatomy/biofluid_cavity_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/surgery/soft_tissue_incision.h"
#include "core/biofluid_catalog.h"
#include "core/body_params.h"
#include "physics/biofluid_pbf_solver.h"
#include "physiology/biofluid_secretion_physiology.h"
#include "physiology/gi_physiology.h"
#include "physiology/wound_hemostasis.h"
#include "render/biofluid_optics.h"

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#include "physics/perineal_soft_tissue_xpbd.h"
#endif

namespace bs::physics {

// ============================================================================
// 1. Exact Cross-Module Converters & Species Mapping
// ============================================================================

/// Base offset mapping `bs::BioFluidKind` cleanly into non-zero `BioFluidSolver` species IDs
/// without colliding with built-in `BioFluidPreset` IDs (1..6) or the dry sentinel (0).
inline constexpr uint32_t kBioFluidCatalogSpeciesBase = 100u;

/// Dedicated species ID for fibrin-clotting wound blood gel inside `IncisionBleedingSession`.
inline constexpr uint32_t kBioFluidClottingBloodSpeciesId = 200u;

/// Maps any `bs::BioFluidKind` to a unique non-zero `BioFluidSolver` species ID.
[[nodiscard]] constexpr uint32_t biofluid_kind_to_species_id(bs::BioFluidKind kind) noexcept {
  return kBioFluidCatalogSpeciesBase + static_cast<uint32_t>(kind);
}

/// Inverse mapping from a catalog species ID back to `bs::BioFluidKind`.
[[nodiscard]] std::optional<bs::BioFluidKind> species_id_to_biofluid_kind(
    uint32_t species_id) noexcept;

/// Converts evaluated continuum catalog properties (`BioFluidMaterialProps`) into exact
/// Carreau-Yasuda & elastocapillary PBF solver rheology (`BioFluidRheology`).
[[nodiscard]] BioFluidRheology biofluid_material_to_pbf_rheology(
    const bs::BioFluidMaterialProps& props,
    uint32_t species_id) noexcept;

/// Maps any adult biological fluid catalog kind to its corresponding PBR/BSDF optical category.
[[nodiscard]] bs::render::BioFluidOpticalKind biofluid_kind_to_optical_kind(
    bs::BioFluidKind kind) noexcept;

/// Evaluates physically calibrated optical BSDF parameters for `kind` modulated by `mod`.
[[nodiscard]] bs::render::BioFluidOpticalParams biofluid_kind_to_optical_params(
    bs::BioFluidKind kind,
    const bs::BioFluidStateMod& mod = {}) noexcept;

/// Maps a biological fluid catalog kind to its canonical scene `BoneMaterialKind`.
[[nodiscard]] bs::anatomy::BoneMaterialKind biofluid_kind_to_bone_material(
    bs::BioFluidKind kind) noexcept;

/// Converts transected soft-tissue incision vessel sites into hemodynamic `BleederSiteInput` records.
/// `heart_y_m` specifies the reference heart elevation (meters, Y-up) for hydrostatic pressure head.
[[nodiscard]] std::vector<bs::physiology::BleederSiteInput> incision_vessels_to_bleeders(
    const std::vector<bs::anatomy::IncisionVesselSite>& sites,
    float heart_y_m = 1.25f);

/// Converts a `ProceduralBoneMesh` into a collision & thin-film `BioFluidSurfaceMesh`.
[[nodiscard]] BioFluidSurfaceMesh bone_mesh_to_biofluid_surface(
    const bs::anatomy::ProceduralBoneMesh& mesh,
    uint32_t surface_id,
    float wettability_01 = 0.75f,
    float porosity_01 = 0.0f);

/// Converts extracted 3D PBF fluid geometry (`BioFluidRenderMesh`) into a first-class scene
/// `ProceduralBoneMesh` tagged with material IDs, thickness-encoded AO, UVs, and unit normals.
[[nodiscard]] bs::anatomy::ProceduralBoneMesh biofluid_render_mesh_to_bone_mesh(
    const BioFluidRenderMesh& fluid_mesh,
    bs::BioFluidKind dominant_kind,
    const std::string& part_name = "BioFluid_DynamicSurface");

// ============================================================================
// 2. Multi-Scale Pinned Sessile Droplet Field Generator
// ============================================================================

/// Three-tier photographic skin-droplet size hierarchy.
enum class SessileDropletScaleTier : uint8_t {
  MicroDew = 0u,        // 0.15 - 0.45 mm micro-dew carpet
  MediumDome = 1u,      // 0.60 - 2.00 mm spherical domes (static contact angle 65 - 88 deg)
  LargeCoalesced = 2u,  // 2.50 - 4.80 mm flattened coalesced drops (45 - 65 deg) + depletion zones
};

/// Configuration for multi-scale pinned sessile droplet beading on adult skin meshes.
struct SessileDropletConfig {
  bs::BioFluidKind fluid_kind = bs::BioFluidKind::Water;
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};
  uint32_t target_large_count = 16u;
  uint32_t target_medium_count = 60u;
  uint32_t target_micro_count = 240u;
  float large_depletion_radius_mult = 2.60f;   // Coalescence depletion halo around large drops
  float medium_depletion_radius_mult = 1.40f;  // Local clearance ring around medium domes
  float skin_overlap_mm = 0.03f;               // Inward skin embed (0.03 mm) for nested dielectric
  float pinning_lobe_strength_01 = 0.85f;      // Azimuthal contact-line pinning modulation [0..1]
  float slope_hysteresis_strength_01 = 1.0f;   // Gravity advancing (~90 deg) / receding (~50 deg)
  uint32_t seed = 202601u;
  std::vector<float> vertex_coverage_mask;     // Optional 1:1 with skin_mesh vertices [0..1]
  std::string output_part_name = "BioFluid_SessileDroplets";
};

/// Diagnostic record for one generated pinned sessile droplet instance.
struct SessileDropletInstance {
  std::array<float, 3> center_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> surface_normal{0.0f, 1.0f, 0.0f};
  float diameter_mm = 0.0f;
  float height_mm = 0.0f;
  float contact_angle_deg = 70.0f;
  float advancing_angle_deg = 70.0f;
  float receding_angle_deg = 70.0f;
  float slope_sin = 0.0f;
  float contact_line_eccentricity = 1.0f;  // Perimeter max_R / min_R ratio (> 1 for pinned drops)
  float depletion_radius_mm = 0.0f;
  float volume_mm3 = 0.0f;
  SessileDropletScaleTier scale_tier = SessileDropletScaleTier::MicroDew;
};

/// Output geometry and per-droplet metrics from `generate_sessile_droplet_beading`.
struct SessileDropletFieldResult {
  bool valid = false;
  bs::anatomy::ProceduralBoneMesh droplet_mesh{};
  std::vector<SessileDropletInstance> droplets;
  std::vector<float> skin_bead_footprint_mask;  // 1:1 with skin verts (0.0 on dry skin between beads)
  uint32_t micro_count = 0u;
  uint32_t medium_count = 0u;
  uint32_t large_count = 0u;
  uint32_t culled_by_depletion_count = 0u;
  float total_volume_ml = 0.0f;
  float dry_skin_fraction_01 = 1.0f;
};

/// Synthesizes a 3-scale pinned sessile droplet field on `skin_mesh` with coalescence depletion
/// zones, azimuthal contact-line pinning, gravity slope hysteresis, and nested-dielectric overlap.
[[nodiscard]] SessileDropletFieldResult generate_sessile_droplet_beading(
    const bs::anatomy::ProceduralBoneMesh& skin_mesh,
    const SessileDropletConfig& config = {});

// ============================================================================
// 3. Scenario Pipeline 1: Soft-Tissue Incision + Hemostasis + BioFluid Blood Flow
// ============================================================================

/// Per-step coupled telemetry returned by `IncisionBleedingSession::step`.
struct IncisionSessionStepReport {
  float simulation_time_s = 0.0f;
  bs::physiology::WoundHemostasisFrame hemostasis_frame{};
  BioFluidVolumeStats fluid_stats{};
  float active_blood_viscosity_pa_s = 0.056f;
  float active_blood_extensional_relaxation_s = 0.015f;
  float max_skin_wetness_01 = 0.0f;
  float mean_skin_wetness_01 = 0.0f;
  float floor_puddle_volume_ml = 0.0f;
  float probe_carried_volume_ml = 0.0f;
  float secondary_surface_volume_ml = 0.0f;
};

/// Scene-ready exported meshes and per-vertex wetness/stain masks from `IncisionBleedingSession`.
struct IncisionSceneExport {
  bs::anatomy::ProceduralBoneMesh split_skin_mesh{};
  bs::anatomy::ProceduralBoneMesh wound_interior_mesh{};
  bs::anatomy::ProceduralBoneMesh fluid_mesh{};
  std::vector<float> skin_wetness_01;
  std::vector<float> skin_blood_stain_01;
  std::vector<float> skin_periwound_erythema_01;
  bs::physiology::WoundCoagulumState coagulum{};
  BioFluidVolumeStats fluid_stats{};
  bs::render::BioFluidOpticalParams blood_optical_params{};
};

/// End-to-end orchestrator coupling `apply_soft_tissue_incision`, `WoundHemostasisSolver`,
/// `biofluid_catalog`, `BioFluidSolver`, and `biofluid_optics`.
class IncisionBleedingSession {
 public:
  static constexpr uint32_t kSkinSurfaceId = 1u;
  static constexpr uint32_t kSecondarySurfaceId = 2u;

  bool initialize(
      const bs::anatomy::ProceduralBoneMesh& skin_mesh,
      const bs::anatomy::SoftTissueIncisionSpec& incision_spec,
      const bs::physiology::WoundHemostasisConfig& hemostasis_cfg = {},
      float floor_y_m = 0.0f,
      const bs::anatomy::ProceduralBoneMesh* secondary_surface_mesh = nullptr,
      float heart_y_m = 1.25f);

  /// Registers or replaces an optional secondary surface (lower limb, garment, gauze, table).
  uint32_t attach_secondary_surface(
      const bs::anatomy::ProceduralBoneMesh& surface_mesh,
      float wettability_01 = 0.78f,
      float porosity_01 = 0.0f);

  /// Caps PBF integration time per single `step(dt_s)` call to keep fast-forward clotting fast.
  void set_max_fluid_dt_per_step_s(float max_dt_s) noexcept;

  /// Dynamic clinical interventions and contact-probe manipulation.
  void apply_compression(float pressure_mmhg) noexcept;
  bool apply_disruption(float intensity) noexcept;
  void set_elevation_offset_m(float delta_h_m) noexcept;
  void set_probe_pose(
      const std::array<float, 3>& position_m,
      float radius_m = 0.009f,
      float wettability_01 = 0.80f,
      bool active = true);

  /// Advances hemostasis, evolving fibrin rheology, blood emission, skin rivulets, dripping,
  /// floor puddling, and contact-probe fluid transfer by `dt_s` seconds.
  [[nodiscard]] IncisionSessionStepReport step(float dt_s);

  /// Exports scene-ready skin, wound interior, dynamic fluid geometry, and wetness/stain masks.
  [[nodiscard]] IncisionSceneExport export_scene_meshes() const;

  /// Evaluates wet-skin PBR optical shading at one vertex of `split_skin_mesh`.
  [[nodiscard]] bs::render::WetSkinMaterialState evaluate_skin_vertex_optics(
      size_t vertex_idx,
      const bs::render::WetSkinMaterialState& dry_skin = {}) const noexcept;

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] float evaluated_age_years() const noexcept { return evaluated_age_years_; }
  [[nodiscard]] const bs::anatomy::SoftTissueIncisionResult& incision() const noexcept {
    return incision_;
  }
  [[nodiscard]] const bs::physiology::WoundHemostasisSolver& hemostasis() const noexcept {
    return hemostasis_;
  }
  [[nodiscard]] const BioFluidSolver& fluid_solver() const noexcept { return solver_; }
  [[nodiscard]] uint32_t probe_id() const noexcept { return probe_id_; }
  [[nodiscard]] bool has_secondary_surface() const noexcept { return has_secondary_surface_; }

 private:
  struct LiveVesselEmitter {
    uint32_t site_id = 0u;
    bs::physiology::BleederVesselKind vessel_kind = bs::physiology::BleederVesselKind::Capillary;
    std::array<float, 3> orifice_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> exit_dir{0.0f, 0.0f, 1.0f};
    std::array<float, 3> rim_skin_pos{0.0f, 0.0f, 0.0f};
    std::array<float, 3> rim_skin_normal{0.0f, 0.0f, 1.0f};
    float accumulated_particle_m3 = 0.0f;
    uint32_t spawn_counter = 0u;
  };

  void sync_blood_rheology_from_coagulum(const bs::physiology::WoundCoagulumState& coag);

  bool initialized_ = false;
  bool has_secondary_surface_ = false;
  float evaluated_age_years_ = 30.0f;
  float max_fluid_dt_per_step_s_ = 0.25f;
  float sim_time_s_ = 0.0f;
  uint32_t probe_id_ = 0u;

  bs::BioFluidStateMod base_state_mod_{};
  bs::anatomy::SoftTissueIncisionResult incision_{};
  bs::physiology::WoundHemostasisSolver hemostasis_{};
  bs::physiology::WoundHemostasisFrame last_hemostasis_frame_{};
  BioFluidSolver solver_{};
  std::vector<LiveVesselEmitter> vessel_emitters_;
  std::vector<float> skin_blood_stain_01_;
};

/// Functional factory helper constructing and initializing an `IncisionBleedingSession`.
[[nodiscard]] IncisionBleedingSession initialize_incision_session(
    const bs::anatomy::ProceduralBoneMesh& skin_mesh,
    const bs::anatomy::SoftTissueIncisionSpec& incision_spec,
    const bs::physiology::WoundHemostasisConfig& hemostasis_cfg = {},
    float floor_y_m = 0.0f,
    const bs::anatomy::ProceduralBoneMesh* secondary_surface_mesh = nullptr,
    float heart_y_m = 1.25f);

// ============================================================================
// 4. Scenario Pipeline 2: Adult Female Arousal, Perineal XPBD, Flow & Transfer
//    (Strictly guarded: FULL edition active; CENSORED edition clean no-op stub)
// ============================================================================

/// Per-step telemetry returned by `PerinealFluidSession::step`.
struct PerinealFluidStepReport {
  bool enabled = false;
  float simulation_time_s = 0.0f;
  float evaluated_age_years = 23.0f;
  float arousal_01 = 0.0f;
  float arousal_duration_s = 0.0f;
  float pelvic_vasocongestion_01 = 0.0f;
  float secretion_rate_ml_min = 0.0f;
  float cumulative_secretion_ml = 0.0f;
  float mean_labia_wetness_01 = 0.0f;
  float max_perineal_wetness_01 = 0.0f;
  float effective_labia_friction_mu = 0.0f;
  float clitoral_glans_modulus_kpa = 0.0f;
  float thigh_wet_volume_ml = 0.0f;
  float floor_puddle_volume_ml = 0.0f;
  float probe_carried_volume_ml = 0.0f;
  float external_target_volume_ml = 0.0f;
  size_t active_filament_count = 0u;
  uint64_t total_filaments_spawned = 0u;
  uint64_t total_overhang_drops = 0u;
  BioFluidVolumeStats fluid_stats{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  PerinealXpbdReport xpbd_report{};
#endif
};

/// Scene-ready exported geometry and wetness masks from `PerinealFluidSession`.
struct PerinealSceneExport {
  bool enabled = false;
  bs::anatomy::ProceduralBoneMesh perineal_mesh{};
  bs::anatomy::ProceduralBoneMesh fluid_mesh{};
  std::vector<float> perineal_wetness_01;
  std::vector<float> thigh_wetness_01;
  std::vector<float> external_target_wetness_01;
  bs::render::BioFluidOpticalParams lubrication_optical_params{};
};

/// End-to-end adult female perineal lubrication, XPBD compliance, thigh rivulet, floor drip,
/// viscoelastic filament, and external touch transfer orchestrator.
/// Strictly disabled (zero reproductive code/geometry/fluids) when `BS_EDITION_FULL == 0`.
class PerinealFluidSession {
 public:
  static constexpr uint32_t kPerinealSurfaceId = 1u;
  static constexpr uint32_t kThighSurfaceId = 2u;
  static constexpr uint32_t kExternalTargetSurfaceId = 3u;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  bool initialize(
      const bs::BodyGenome& genome,
      const bs::anatomy::FemalePerinealOptions& perineal_spec,
      const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh = nullptr,
      const bs::anatomy::ProceduralBoneMesh* external_target_mesh = nullptr,
      float floor_y_m = 0.0f,
      const bs::anatomy::PerinealPelvicAnchors& anchors = {});
#else
  struct DisabledSpec {};
  bool initialize(
      const bs::BodyGenome& genome,
      const DisabledSpec& spec = {},
      const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh = nullptr,
      const bs::anatomy::ProceduralBoneMesh* external_target_mesh = nullptr,
      float floor_y_m = 0.0f);
#endif

  [[nodiscard]] PerinealFluidStepReport step(
      float dt_s,
      float arousal_01,
      float arousal_duration_s,
      float thigh_abduction_deg,
      const std::array<float, 3>& finger_probe_pos,
      bool finger_probe_active = true);

  [[nodiscard]] PerinealSceneExport export_scene_meshes() const;

  [[nodiscard]] bool is_enabled() const noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    return enabled_;
#else
    return false;
#endif
  }
  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  void set_ovulatory_phase_01(float ovulatory_phase_01) noexcept;
  void set_hydration_01(float hydration_01) noexcept;
  void set_probe_radius_m(float radius_m) noexcept;

  [[nodiscard]] const bs::anatomy::FemalePerinealBuildResult& perineal_build() const noexcept {
    return build_result_;
  }
  [[nodiscard]] const bs::anatomy::ProceduralBoneMesh& perineal_mesh() const noexcept {
    return perineal_mesh_;
  }
  [[nodiscard]] const bs::anatomy::PerinealFluidLandmarks& landmarks() const noexcept {
    return live_landmarks_;
  }
  [[nodiscard]] const BioFluidSolver& fluid_solver() const noexcept { return solver_; }
  [[nodiscard]] const PerinealSoftTissueXpbdSolver& xpbd_solver() const noexcept { return xpbd_; }
  [[nodiscard]] uint32_t probe_id() const noexcept { return probe_id_; }
#endif

 private:
  bool enabled_ = false;
  bool initialized_ = false;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  void sync_live_landmarks() noexcept;

  bs::BodyGenome genome_{};
  float evaluated_age_years_ = 23.0f;
  float ovulatory_phase_01_ = 0.65f;
  float hydration_01_ = 0.72f;
  float sim_time_s_ = 0.0f;
  float last_arousal_duration_s_ = 0.0f;
  float cumulative_secretion_ml_ = 0.0f;
  float released_pool_ml_ = 0.0f;
  float probe_radius_m_ = 0.0085f;
  bool probe_has_prev_pos_ = false;
  std::array<float, 3> prev_probe_pos_{0.0f, 0.0f, 0.0f};

  bool has_thigh_surface_ = false;
  bool has_external_target_ = false;
  uint32_t probe_id_ = 0u;

  bs::anatomy::FemalePerinealBuildResult build_result_{};
  bs::anatomy::ProceduralBoneMesh perineal_mesh_{};
  bs::anatomy::PerinealFluidLandmarks live_landmarks_{};
  std::vector<uint8_t> xpbd_regions_;
  std::vector<uint32_t> labia_vertex_indices_;

  // Nearest vertex anchors tracking deformed emitter landmarks on `perineal_mesh_`
  uint32_t anchor_introitus_v_ = 0u;
  uint32_t anchor_bartholin_l_v_ = 0u;
  uint32_t anchor_bartholin_r_v_ = 0u;
  uint32_t anchor_skene_v_ = 0u;
  uint32_t anchor_fourchette_v_ = 0u;
  uint32_t anchor_drip_ridge_v_ = 0u;

  float drip_accum_m3_ = 0.0f;
  uint32_t drip_spawn_counter_ = 0u;
  uint32_t mesh_sync_counter_ = 0u;
  bs::BioFluidStateMod last_state_mod_{};

  PerinealSoftTissueXpbdSolver xpbd_{};
  BioFluidSolver solver_{};
#endif
};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
[[nodiscard]] PerinealFluidSession initialize_perineal_session(
    const bs::BodyGenome& genome,
    const bs::anatomy::FemalePerinealOptions& perineal_spec,
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh = nullptr,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh = nullptr,
    float floor_y_m = 0.0f,
    const bs::anatomy::PerinealPelvicAnchors& anchors = {});
#else
[[nodiscard]] PerinealFluidSession initialize_perineal_session(
    const bs::BodyGenome& genome,
    const PerinealFluidSession::DisabledSpec& spec = {},
    const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh = nullptr,
    const bs::anatomy::ProceduralBoneMesh* external_target_mesh = nullptr,
    float floor_y_m = 0.0f);
#endif

// ============================================================================
// 5. Scenario Pipeline 3: Whole-Body Internal Cavities & Systemic Fluids
// ============================================================================

/// Convenience alias matching unified bridge naming.
using BioFluidCavitySpec = bs::anatomy::CavityFluidSpec;

/// Controls gravity orientation, optional explicit Bristol override, and cavity build options.
struct WholeBodyBioFluidOptions {
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};
  float bristol_override_1to7 = -1.0f;  // < 0 uses physiology snapshot; [1..7] overrides Bristol scale
  float peristalsis_phase_01 = 0.0f;
  float ripple_time_s = 0.0f;
  float ripple_amplitude_mm = 0.16f;
  bs::anatomy::CavityFluidOptions cavity_options{};
};

/// Complete physiological, rheological, optical, and geometric audit summary across whole-body cavities.
struct WholeBodyBioFluidReport {
  bool valid = false;
  float evaluated_age_years = 23.0f;
  bs::physiology::BioFluidPhysiologySnapshot physiology{};
  BioFluidCavitySpec cavity_spec{};
  bs::anatomy::CavityFluidAuditReport cavity_audit{};
  bs::BioFluidMaterialProps gastric_material{};
  bs::BioFluidMaterialProps urine_material{};
  bs::BioFluidMaterialProps colonic_material{};
  bs::BioFluidMaterialProps saliva_material{};
  bs::BioFluidMaterialProps nasal_material{};
  bs::render::BioFluidOpticalParams gastric_optics{};
  bs::render::BioFluidOpticalParams urine_optics{};
  bs::render::BioFluidOpticalParams colonic_optics{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  bs::BioFluidMaterialProps vestibular_material{};
  bs::BioFluidMaterialProps cervical_material{};
#endif
};

/// Runs `evaluate_biofluid_physiology`, populates `BioFluidCavitySpec`, attaches gravity-aligned
/// internal cavity fluid meshes onto `skel`, and returns a complete physiological & geometric audit.
[[nodiscard]] WholeBodyBioFluidReport attach_whole_body_biofluids(
    bs::anatomy::ProceduralSkeleton& skel,
    const bs::BodyGenome& genome,
    const bs::physiology::BioFluidPhysiologyInput& phys_in = {},
    const WholeBodyBioFluidOptions& opts = {});

/// Top-level convenience facade grouping all unified biofluid bridge pipelines.
struct BioFluidBodyPipeline {
  [[nodiscard]] static WholeBodyBioFluidReport attach_whole_body_biofluids(
      bs::anatomy::ProceduralSkeleton& skel,
      const bs::BodyGenome& genome,
      const bs::physiology::BioFluidPhysiologyInput& phys_in = {},
      const WholeBodyBioFluidOptions& opts = {});

  [[nodiscard]] static SessileDropletFieldResult generate_sessile_droplet_beading(
      const bs::anatomy::ProceduralBoneMesh& skin_mesh,
      const SessileDropletConfig& config = {});

  [[nodiscard]] static IncisionBleedingSession initialize_incision_session(
      const bs::anatomy::ProceduralBoneMesh& skin_mesh,
      const bs::anatomy::SoftTissueIncisionSpec& incision_spec,
      const bs::physiology::WoundHemostasisConfig& hemostasis_cfg = {},
      float floor_y_m = 0.0f,
      const bs::anatomy::ProceduralBoneMesh* secondary_surface_mesh = nullptr,
      float heart_y_m = 1.25f);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  [[nodiscard]] static PerinealFluidSession initialize_perineal_session(
      const bs::BodyGenome& genome,
      const bs::anatomy::FemalePerinealOptions& perineal_spec,
      const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh = nullptr,
      const bs::anatomy::ProceduralBoneMesh* external_target_mesh = nullptr,
      float floor_y_m = 0.0f,
      const bs::anatomy::PerinealPelvicAnchors& anchors = {});
#else
  [[nodiscard]] static PerinealFluidSession initialize_perineal_session(
      const bs::BodyGenome& genome,
      const PerinealFluidSession::DisabledSpec& spec = {},
      const bs::anatomy::ProceduralBoneMesh* thigh_surface_mesh = nullptr,
      const bs::anatomy::ProceduralBoneMesh* external_target_mesh = nullptr,
      float floor_y_m = 0.0f);
#endif
};

}  // namespace bs::physics
