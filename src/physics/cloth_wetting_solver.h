// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Porous-Textile Wetting, Anisotropic Capillary Wicking, Wet-Cloth Mechanics,
 * Garment-Peeling Fluid-Structure Interaction (FSI), and Kubelka-Munk Wet-Fabric
 * Optical Model (`bs::physics`, C++20/C++23).
 *
 * Implements a general-purpose, mass-conserving porous-media textile simulation
 * coupled directly to `bs::physics::BioFluidSolver`, `bs::BioFluidKind`, and
 * `bs::anatomy::ProceduralBoneMesh`:
 *   1. Calibrated porous textile presets (`ElastaneSwimsuit`, `CottonJersey`,
 *      `LinenWoven`, `DenimTwill`, `MedicalGauze`, `SilkSatin`) with physical
 *      areal density, thickness, porosity, pore radius, fiber contact angle,
 *      orthotropic warp/weft permeability, and refractive index.
 *   2. Multi-threaded (`bs::parallel_for_range`) two-pass conservative finite-volume
 *      anisotropic Washburn/Darcy capillary wicking, van Genuchten suction, gravity
 *      drainage above holding capacity, ambient evaporation, and bidirectional
 *      overflow/dripping into `BioFluidSolver`.
 *   3. Adaptive macro-step quasi-steady accumulation (`fast_forward_accumulation`)
 *      advancing hour-scale exposure (e.g. 3600 s) in milliseconds while preserving
 *      exact mass balance and seamless transition into real-time animation.
 *   4. Wet-cloth mechanics (added mass gravity sag, wet bending softening, Laplace
 *      skin-cling adhesion) and progressive garment peeling FSI with Stefan viscous
 *      adhesion resistance, live viscoelastic `BioFluidFilament` bridge spawning,
 *      and saturated-hem pendant droplet shedding.
 *   5. Twomey / index-matching Kubelka-Munk wet-fabric optical evaluation (scattering
 *      collapse, wet darkening, wet translucency, roughness drop, and clearcoat)
 *      plus idempotent per-vertex `ProceduralBoneMesh` visual attribute encoding.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "physics/biofluid_pbf_solver.h"

namespace bs::physics {

// ============================================================================
// 1. Fabric Micro-Structure & Porous Media Presets
// ============================================================================

/// Built-in porous textile micro-structure presets.
enum class TextilePresetKind : uint8_t {
  ElastaneSwimsuit = 0u,  // Nylon/lycra athletic knit; strong wet translucency gain
  CottonJersey = 1u,      // Hydrophilic jersey knit; fast wicking, heavy wet sag
  LinenWoven = 2u,        // Plain-woven linen with 1.6x warp/weft permeability anisotropy
  DenimTwill = 3u,        // Thick heavy indigo twill; slow wicking, high retention, opaque
  MedicalGauze = 4u,      // Open bleached sterile gauze; ultra-fast wicking for blood/exudate
  SilkSatin = 5u,         // Ultra-thin filament satin; strong capillary cling & translucency
};

/// Physical micro-structural, capillary, mechanical, and optical parameters of a porous textile.
struct TextileWettingMaterial {
  TextilePresetKind preset = TextilePresetKind::ElastaneSwimsuit;

  // Mass & porous geometry (SI units)
  float dry_areal_mass_kg_m2 = 0.190f;    // Dry fabric mass per unit area (kg/m^2)
  float thickness_m = 0.00045f;           // Single-ply textile thickness d (m)
  float porosity_01 = 0.48f;              // Void volume fraction phi in (0, 1)
  float holding_capacity_l_m2 = 0.38f;    // Max absorbed liquid capacity (L/m^2 = 1e-3 m^3/m^2)
  float pore_radius_m = 2.6e-5f;          // Effective capillary pore radius r_p (m)
  float fiber_contact_angle_deg = 54.0f;  // Equilibrium fiber-liquid contact angle theta_f (deg)

  // Anisotropic Darcy permeability & retention
  float permeability_warp_m2 = 2.2e-11f;  // In-plane permeability along warp grain K_warp (m^2)
  float permeability_weft_m2 = 1.6e-11f;  // In-plane permeability along weft grain K_weft (m^2)
  float holding_saturation_01 = 0.70f;    // Capillary holding saturation S_hold above which drainage begins
  float wicking_rate_scale = 0.85f;       // Yarn-level wicking transport scale multiplier

  // Mechanical & optical baseline
  float wet_bend_softening_01 = 0.30f;    // Fractional reduction in bending stiffness at S=1
  float fiber_ior = 1.54f;                // Polymer/cellulose fiber refractive index n_f
  float dry_scattering_sigma_s = 10500.0f;// Dry Kubelka-Munk scattering coefficient sigma_s (1/m)
  std::array<float, 3> dry_albedo_rgb{0.92f, 0.93f, 0.95f};  // Dry linear RGB diffuse reflectance
  float dry_roughness = 0.68f;            // Dry matte weave microfacet roughness
  float wet_roughness_min = 0.09f;        // Saturated glossy wet sheen roughness floor
  float translucency_wet_max = 0.68f;     // Peak wet Kubelka-Munk translucency ceiling [0..1]
  float wet_albedo_darkening_min = 0.74f; // Minimum Twomey albedo scale factor at full saturation

  /// Effective maximum absorbed liquid depth h_max = V_max / A (meters).
  [[nodiscard]] float max_liquid_depth_m() const noexcept {
    const float from_cap = (holding_capacity_l_m2 > 0.0f) ? (holding_capacity_l_m2 * 1.0e-3f) : 0.0f;
    const float from_por = thickness_m * porosity_01;
    const float h = (from_cap > 0.0f) ? from_cap : from_por;
    return (h > 1.0e-5f) ? h : 1.0e-5f;
  }
};

/// Returns a physically calibrated porous textile material preset.
[[nodiscard]] TextileWettingMaterial make_textile_wetting_material(
    TextilePresetKind preset) noexcept;

/// Converts `bs::BioFluidMaterialProps` from the unified fluid catalog into `BioFluidRheology`.
[[nodiscard]] BioFluidRheology make_biofluid_rheology_from_props(
    const bs::BioFluidMaterialProps& props,
    uint32_t species_id = 0u) noexcept;

/// Evaluates `bs::BioFluidKind` from the catalog and converts it to `BioFluidRheology`.
/// Works across all fluids in both CENSORED and FULL editions.
[[nodiscard]] BioFluidRheology make_biofluid_rheology_from_kind(
    bs::BioFluidKind kind,
    uint32_t species_id = 0u,
    const bs::BioFluidStateMod& mod = {}) noexcept;

// ============================================================================
// 2. Wet-Fabric Optical Evaluation (Twomey / Index-Matching Kubelka-Munk)
// ============================================================================

/// Optical liquid parameters influencing fabric index-matching and stain coloration.
struct ClothLiquidOpticsProps {
  float ior = 1.335f;                                   // Liquid refractive index n_l
  std::array<float, 3> tint_rgb{0.96f, 0.98f, 1.00f};   // Linear RGB stain/transmittance tint
};

/// Physically evaluated wet-fabric optical response at a single cloth location.
struct ClothWetOpticsSample {
  float sigma_s_ratio = 1.0f;          // ((n_f - n_l) / (n_f - 1.0))^2 scattering collapse factor
  float effective_sigma_s = 0.0f;      // Saturation-modulated scattering coefficient (1/m)
  float wet_albedo_scale = 1.0f;       // Twomey/Kubelka-Munk reflectance darkening multiplier [0..1]
  std::array<float, 3> wet_albedo_rgb{1.0f, 1.0f, 1.0f};  // Modulated linear RGB wet fabric albedo
  float wet_translucency_01 = 0.0f;    // Kubelka-Munk wet transmission / skin-bleed factor [0..1]
  float wet_roughness = 0.68f;         // Microfacet roughness dropping to wet sheen
  float wet_clearcoat_01 = 0.0f;       // Surface liquid film clearcoat weight [0..1]
};

/// Evaluates Twomey / refractive-index-matching Kubelka-Munk optics for a wet porous textile.
[[nodiscard]] ClothWetOpticsSample evaluate_wet_cloth_optics(
    const TextileWettingMaterial& material,
    float saturation_01,
    float overflow_thickness_m = 0.0f,
    const ClothLiquidOpticsProps& liquid_optics = {}) noexcept;

/// Evaluates Laplace capillary skin-cling adhesion pressure (Pa) between wet cloth and skin.
/// Returns strictly 0.0 when `saturation_01 <= 0` or contact angle is non-wetting (>= 90 deg).
[[nodiscard]] float evaluate_laplace_cling_pressure_pa(
    const TextileWettingMaterial& material,
    const BioFluidRheology& rheology,
    float saturation_01,
    float gap_m,
    float min_gap_m = 0.00025f,
    float rupture_gap_m = 0.012f) noexcept;

// ============================================================================
// 3. Solver Configuration, Sources, Peeling FSI & Telemetry Structs
// ============================================================================

/// Continuous fluid deposition source attached directly to a cloth surface region.
struct ClothLiquidSource {
  uint32_t source_id = 0u;
  std::array<float, 3> position_m{0.0f, 0.0f, 0.0f};
  float radius_m = 0.020f;
  float flow_rate_ml_s = 0.05f;  // Volumetric flow rate in mL/s (1 mL = 1e-6 m^3)
  uint32_t species_id = 1u;
  bool active = true;
};

/// Global configuration for `ClothWettingSolver`.
struct ClothWettingConfig {
  std::array<float, 3> gravity_m_s2{0.0f, -9.81f, 0.0f};
  std::array<float, 3> default_warp_axis{0.0f, 1.0f, 0.0f};  // Fallback warp axis if UVs absent
  bool uv_warp_along_u = false;         // false: UV +V = warp, +U = weft; true: +U = warp, +V = weft
  float max_substep_dt_s = 0.02f;       // Internal wicking/drainage substep cap (s)
  float ambient_humidity_01 = 0.45f;    // Relative humidity [0..1] modulating evaporation rate
  float evaporation_scale = 1.0f;       // Multiplier on fluid evaporation rate
  bool enable_evaporation = false;      // Off by default for exact short-time volume balance
  float skin_contact_gap_m = 0.008f;    // Max cloth-to-skin distance for overflow transfer (m)
  float skin_transfer_rate_inv_s = 6.5f;// Rate constant transferring excess cloth fluid to skin (1/s)
  float hem_drip_radius_m = 0.0020f;    // Nominal pendant drop radius shed from saturated hems (m)
  float hem_drip_cooldown_s = 0.04f;    // Minimum cadence between hem drips per vertex (s)
  float cling_min_gap_m = 0.00025f;     // Minimum capillary gap floor h_min for Laplace pressure (m)
  float cling_rupture_gap_m = 0.012f;   // Meniscus break-off distance for skin-cling force (m)
  float resting_skin_gap_m = 0.0010f;   // Fallback skin gap when computing standalone cling mechanics (m)
  float sag_compliance_scale = 1.0f;    // Scale factor for smooth wet-mass gravity sag displacement
  float max_sag_displacement_m = 0.045f;// Hard upper clamp on gravity sag displacement (m)
  uint32_t cloth_anchor_surface_id = 9101u;  // Internal `BioFluidSolver` anchor surface ID for filaments
  uint32_t max_cloth_filament_anchors = 32u; // Anchor pool size for cloth-to-body filaments
};

/// Progressive garment peeling / removal FSI parameters.
struct GarmentPeelConfig {
  uint32_t body_surface_id = 1u;
  std::array<float, 3> peel_direction{0.0f, -0.70f, 0.714f};
  std::array<float, 3> peel_origin{0.0f, 0.0f, 0.0f};
  bool use_custom_peel_origin = false;
  float peel_progress_01 = 0.0f;          // Normalized peel progress [0..1]
  float peel_speed_m_s = 0.12f;           // Pull speed used for Stefan viscous adhesion resistance
  float max_peel_displacement_m = 0.15f;  // Peak displacement at peel_progress_01 == 1.0 (m)
  float peel_wave_spread_01 = 0.35f;      // Progressive peel wave lag across garment extent [0..0.75]
  float peel_normal_lift_m = 0.008f;      // Subtle outward arc clearance during peeling (m)
  float filament_spawn_sat_min = 0.25f;   // Minimum cloth saturation S to spawn viscoelastic bridges
  float filament_gap_min_m = 0.0015f;     // Lower skin-to-cloth gap bound for bridge spawn (m)
  float filament_gap_max_m = 0.0080f;     // Upper skin-to-cloth gap bound for bridge spawn (m)
  float min_filament_spacing_m = 0.012f;  // Minimum spatial spacing between spawned bridges (m)
  uint32_t max_active_cloth_filaments = 24u;
  bool enable_skin_transfer = true;
  bool enable_hem_dripping = true;
  bool step_fluid_solver = true;          // Automatically advance `BioFluidSolver` during peel step
};

/// Per-vertex snapshot of wetting, mechanical, and optical state.
struct ClothVertexWettingSample {
  float vertex_area_m2 = 0.0f;
  float liquid_volume_m3 = 0.0f;
  float overflow_volume_m3 = 0.0f;
  float saturation_01 = 0.0f;
  uint32_t absorbed_species_id = 0u;
  float dry_mass_kg = 0.0f;
  float added_mass_kg = 0.0f;
  float cling_adhesion_pa = 0.0f;
  float cling_force_n = 0.0f;
  float effective_bend_scale = 1.0f;
  std::array<float, 3> gravity_sag_displacement_m{0.0f, 0.0f, 0.0f};
  float wet_albedo_scale = 1.0f;
  std::array<float, 3> wet_albedo_rgb{1.0f, 1.0f, 1.0f};
  float wet_translucency_01 = 0.0f;
  float wet_roughness = 0.68f;
  float wet_clearcoat_01 = 0.0f;
};

/// Packed CPU/GPU render attributes extracted from the live cloth wetting field.
struct ClothWetnessRenderAttributes {
  std::vector<float> saturation_01;
  std::vector<float> wet_albedo_scale;
  std::vector<std::array<float, 3>> wet_albedo_rgb;
  std::vector<float> wet_translucency_01;
  std::vector<float> wet_roughness;
  std::vector<float> wet_clearcoat_01;
  std::vector<std::array<uint8_t, 4>> packed_rgba8;  // R=sat, G=albedo_scale, B=translucency, A=clearcoat
};

/// Exact volume conservation, mass, and transport telemetry for `ClothWettingSolver`.
struct ClothWettingStats {
  double pore_liquid_volume_m3 = 0.0;
  double overflow_volume_m3 = 0.0;
  double total_cloth_volume_m3 = 0.0;
  double transferred_to_skin_m3 = 0.0;
  double dripped_to_solver_m3 = 0.0;
  double spawned_in_filaments_m3 = 0.0;
  double evaporated_volume_m3 = 0.0;
  double total_accounted_volume_m3 = 0.0;
  double total_injected_volume_m3 = 0.0;
  double conservation_error_m3 = 0.0;
  double total_dry_mass_kg = 0.0;
  double total_added_mass_kg = 0.0;
  double total_wet_mass_kg = 0.0;
  float max_saturation_01 = 0.0f;
  float mean_saturation_01 = 0.0f;
  float soaked_area_m2 = 0.0f;       // Area with saturation_01 >= 0.05
  float equivalent_soaked_radius_m = 0.0f;
  float max_sag_displacement_m = 0.0f;
  float total_cling_force_n = 0.0f;
  uint64_t total_hem_drops_shed = 0u;
  uint64_t total_filaments_spawned = 0u;
};

/// Telemetry returned by `fast_forward_accumulation`.
struct FastForwardReport {
  float simulated_duration_s = 0.0f;
  uint32_t macro_steps_executed = 0u;
  double injected_volume_m3 = 0.0;
  double cloth_held_volume_m3 = 0.0;
  double transferred_to_skin_m3 = 0.0;
  double dripped_to_floor_m3 = 0.0;
  double evaporated_volume_m3 = 0.0;
  float max_saturation_01 = 0.0f;
  float soaked_patch_radius_m = 0.0f;
  double conservation_error_m3 = 0.0;
};

/// Telemetry returned by `step_garment_peel_and_transfer`.
struct GarmentPeelStepReport {
  float peel_progress_01 = 0.0f;
  float mean_gap_m = 0.0f;
  float max_gap_m = 0.0f;
  float total_laplace_cling_force_n = 0.0f;
  float total_stefan_viscous_force_n = 0.0f;
  float total_peel_resistance_n = 0.0f;
  uint32_t filaments_spawned_this_step = 0u;
  uint32_t active_cloth_filaments = 0u;
  uint64_t total_cloth_filaments_spawned = 0u;
  float max_active_filament_length_m = 0.0f;
  double transferred_to_skin_m3 = 0.0;
  double dripped_hem_volume_m3 = 0.0;
  uint32_t hem_drops_spawned_this_step = 0u;
};

// ============================================================================
// 4. Multi-Threaded Porous-Textile Wetting & FSI Solver
// ============================================================================

/// Porous-media capillary wicking, gravity drainage, wet-cloth mechanics, garment peeling FSI,
/// and Kubelka-Munk optical solver attached to a `ProceduralBoneMesh` garment.
class ClothWettingSolver {
 public:
  explicit ClothWettingSolver(const ClothWettingConfig& config = {});

  /// Sets worker thread count: 0 = automatic (`bs::default_num_threads`), 1 = deterministic serial,
  /// >1 = parallel execution via `bs::parallel_for_range`.
  void set_thread_count(uint32_t threads) noexcept { thread_count_ = threads; }
  [[nodiscard]] uint32_t thread_count() const noexcept { return thread_count_; }

  [[nodiscard]] const ClothWettingConfig& config() const noexcept { return config_; }
  void set_config(const ClothWettingConfig& config) noexcept { config_ = config; }

  [[nodiscard]] const TextileWettingMaterial& material() const noexcept { return material_; }
  void set_material(const TextileWettingMaterial& material);

  /// Registers or updates a fluid species rheology and optical tint/IOR entry.
  void register_rheology(
      const BioFluidRheology& rheology,
      const ClothLiquidOpticsProps& optics = {});

  /// Convenience registration directly from `bs::BioFluidKind` (also registers into optional `BioFluidSolver`).
  /// Returns the assigned species ID.
  uint32_t register_fluid_kind(
      bs::BioFluidKind kind,
      uint32_t species_id = 0u,
      const bs::BioFluidStateMod& mod = {},
      BioFluidSolver* fluid_solver = nullptr);

  [[nodiscard]] const BioFluidRheology& get_rheology(uint32_t species_id) const noexcept;
  [[nodiscard]] const ClothLiquidOpticsProps& get_liquid_optics(uint32_t species_id) const noexcept;

  /// Attaches a garment `ProceduralBoneMesh`, computing dual Voronoi vertex areas,
  /// CSR adjacency, DEC cotangent dual widths, local warp/weft tangent frames, and hem flags.
  bool attach_cloth_mesh(
      const bs::anatomy::ProceduralBoneMesh& cloth_mesh,
      const TextileWettingMaterial& material);

  /// Resets all cloth liquid volumes, saturation, mechanics, optics, and conservation counters
  /// while keeping the attached mesh topology, material, sources, and registered rheologies.
  void reset_wetting_state();

  /// Updates live cloth vertex positions (e.g. from external XPBD or skeletal pose) and refreshes
  /// edge lengths and vertex normals.
  bool update_cloth_positions(const std::vector<float>& positions_xyz, float dt_s = 0.0f);
  bool update_cloth_positions(const bs::anatomy::ProceduralBoneMesh& cloth_mesh, float dt_s = 0.0f);

  /// Marks pinned/supported garment vertices (1 = anchored waist/strap, 0 = free unsupported drape).
  bool set_pinned_vertices(const std::vector<uint8_t>& pinned_mask);

  /// Deposits a known liquid volume smoothly within `radius_m` of `center_m` (exact conservation).
  bool deposit_at_point(
      const std::array<float, 3>& center_m,
      float radius_m,
      float volume_m3,
      uint32_t species_id);

  /// Deposits a known liquid volume directly onto a single cloth vertex (exact conservation).
  bool deposit_vertex_volume(uint32_t vertex_idx, float volume_m3, uint32_t species_id);

  /// Uniformly saturates vertices within `radius_m` of `center_m` up to `target_saturation_01`.
  /// Returns the exact total volume added (m^3).
  double saturate_patch(
      const std::array<float, 3>& center_m,
      float radius_m,
      float target_saturation_01,
      uint32_t species_id);

  /// Adds or controls continuous cloth fluid emission sources.
  uint32_t add_liquid_source(ClothLiquidSource source);
  bool set_liquid_source_active(uint32_t source_id, bool active) noexcept;
  void clear_liquid_sources() noexcept { sources_.clear(); }

  /// Advances capillary wicking, gravity drainage, evaporation, wet mechanics, and wet optics.
  /// If `fluid_solver` is non-null, transfers excess saturation onto `body_surface_id` skin and
  /// sheds saturated-hem pendant drops directly into `fluid_solver`.
  void step(
      float dt_s,
      BioFluidSolver* fluid_solver = nullptr,
      uint32_t body_surface_id = 0u);

  /// Adaptive macro-step quasi-steady accumulation for long durations (e.g. `duration_s = 3600.0f`)
  /// executing in milliseconds while reaching the physical soaked cloth state and transferring
  /// accumulated overflow onto underlying body skin and floor puddles in `BioFluidSolver`.
  [[nodiscard]] FastForwardReport fast_forward_accumulation(
      float duration_s,
      BioFluidSolver* fluid_solver = nullptr,
      uint32_t body_surface_id = 0u,
      uint32_t max_macro_steps = 128u);

  /// Executes progressive garment peeling / removal FSI against an underlying anatomical surface:
  /// updates cloth peel displacement, evaluates Laplace + Stefan adhesion resistance, spawns live
  /// viscoelastic `BioFluidFilament` bridges in `BioFluidSolver` as wet vertices separate across
  /// `[filament_gap_min_m, filament_gap_max_m]`, transfers skin overflow, and sheds hem drips.
  [[nodiscard]] GarmentPeelStepReport step_garment_peel_and_transfer(
      float dt_s,
      const GarmentPeelConfig& peel_cfg,
      BioFluidSolver& fluid_solver,
      bs::anatomy::ProceduralBoneMesh* cloth_mesh_out = nullptr);

  /// Refreshes wet-cloth mechanical modifiers (added mass, bend scale, sag, skin cling) and
  /// Twomey/Kubelka-Munk optical outputs across all vertices in parallel.
  void refresh_mechanics_and_optics(
      const BioFluidSolver* fluid_solver = nullptr,
      uint32_t body_surface_id = 0u);

  /// Idempotently writes wet darkening (`vertex_ao`), weave warp tangents (`vertex_fiber_oct`),
  /// and updated normals onto `cloth_mesh`.
  bool apply_wet_cloth_visual_attributes(bs::anatomy::ProceduralBoneMesh& cloth_mesh) const;

  /// Copies current solver positions (including peel/sag) and normals back to `cloth_mesh`.
  bool sync_positions_to_mesh(bs::anatomy::ProceduralBoneMesh& cloth_mesh) const;

  /// Extracts full float & packed RGBA8 per-vertex wet optical arrays for CPU/GPU rendering.
  [[nodiscard]] ClothWetnessRenderAttributes extract_wet_cloth_render_attributes() const;

  /// Computes exact volume/mass conservation and area telemetry.
  [[nodiscard]] ClothWettingStats compute_stats() const noexcept;

  /// Queries full wetting, mechanical, and optical state at a single vertex.
  [[nodiscard]] ClothVertexWettingSample sample_vertex(uint32_t vertex_idx) const noexcept;

  // Direct read-only SoA accessors
  [[nodiscard]] size_t vertex_count() const noexcept { return nv_; }
  [[nodiscard]] double simulation_time_s() const noexcept { return sim_time_s_; }
  [[nodiscard]] const std::vector<std::array<float, 3>>& positions() const noexcept { return positions_; }
  [[nodiscard]] const std::vector<std::array<float, 3>>& normals() const noexcept { return normals_; }
  [[nodiscard]] const std::vector<std::array<float, 3>>& vertex_warp_dirs() const noexcept { return warp_dirs_; }
  [[nodiscard]] const std::vector<std::array<float, 3>>& vertex_weft_dirs() const noexcept { return weft_dirs_; }
  [[nodiscard]] const std::vector<float>& vertex_area_m2() const noexcept { return vertex_area_m2_; }
  [[nodiscard]] const std::vector<float>& liquid_volume_m3() const noexcept { return liquid_volume_m3_; }
  [[nodiscard]] const std::vector<float>& overflow_volume_m3() const noexcept { return overflow_volume_m3_; }
  [[nodiscard]] const std::vector<float>& saturation_01() const noexcept { return saturation_01_; }
  [[nodiscard]] const std::vector<uint32_t>& absorbed_species_id() const noexcept { return absorbed_species_id_; }
  [[nodiscard]] const std::vector<float>& added_mass_kg() const noexcept { return added_mass_kg_; }
  [[nodiscard]] const std::vector<float>& cling_adhesion_pa() const noexcept { return cling_adhesion_pa_; }
  [[nodiscard]] const std::vector<float>& cling_force_n() const noexcept { return cling_force_n_; }
  [[nodiscard]] const std::vector<float>& effective_bend_scale() const noexcept { return effective_bend_scale_; }
  [[nodiscard]] const std::vector<std::array<float, 3>>& gravity_sag_displacement_m() const noexcept {
    return gravity_sag_m_;
  }
  [[nodiscard]] const std::vector<float>& wet_albedo_scale() const noexcept { return wet_albedo_scale_; }
  [[nodiscard]] const std::vector<std::array<float, 3>>& wet_albedo_rgb() const noexcept { return wet_albedo_rgb_; }
  [[nodiscard]] const std::vector<float>& wet_translucency_01() const noexcept { return wet_translucency_01_; }
  [[nodiscard]] const std::vector<float>& wet_roughness() const noexcept { return wet_roughness_; }
  [[nodiscard]] const std::vector<float>& wet_clearcoat_01() const noexcept { return wet_clearcoat_01_; }
  [[nodiscard]] const std::vector<float>& skin_gap_m() const noexcept { return skin_gap_m_; }
  [[nodiscard]] const std::vector<uint8_t>& is_boundary_vertex() const noexcept { return is_boundary_; }

 private:
  struct SpeciesEntry {
    BioFluidRheology rheology{};
    ClothLiquidOpticsProps optics{};
  };

  struct ClothFilamentAnchor {
    uint32_t cloth_vertex = 0u;
    uint32_t body_vertex = 0u;
    uint32_t filament_id = 0u;
    bool occupied = false;
  };

  template <typename RangeFn>
  void run_parallel_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 32u) const;

  void rebuild_edge_permeabilities();
  void recompute_normals();
  void apply_sources_step(float dt_s);
  void step_porous_transport(float dt_s);
  void update_skin_proximity(const BioFluidSolver& fluid_solver, uint32_t body_surface_id);
  double transfer_excess_to_skin(
      float dt_s,
      BioFluidSolver& fluid_solver,
      uint32_t body_surface_id);
  double shed_hem_pendant_drops(
      float dt_s,
      BioFluidSolver& fluid_solver,
      uint32_t* drops_spawned_out = nullptr);
  void ensure_cloth_anchor_surface(BioFluidSolver& fluid_solver);
  void sync_cloth_anchor_surface(BioFluidSolver& fluid_solver, float dt_s);
  void update_sag_displacement();

  ClothWettingConfig config_{};
  TextileWettingMaterial material_{};
  uint32_t thread_count_ = 0u;
  double sim_time_s_ = 0.0;

  std::vector<SpeciesEntry> species_table_;
  SpeciesEntry fallback_species_{};

  // Attached garment geometry & topology
  size_t nv_ = 0u;
  std::vector<std::array<float, 3>> rest_positions_;
  std::vector<std::array<float, 3>> positions_;
  std::vector<std::array<float, 3>> prev_positions_;
  std::vector<std::array<float, 3>> velocities_;
  std::vector<std::array<float, 3>> normals_;
  std::vector<std::array<float, 3>> warp_dirs_;
  std::vector<std::array<float, 3>> weft_dirs_;
  std::vector<uint32_t> indices_;
  std::vector<uint8_t> base_vertex_ao_;
  std::vector<float> vertex_area_m2_;
  std::vector<float> max_pore_volume_m3_;
  std::vector<uint8_t> is_boundary_;
  std::vector<uint8_t> is_pinned_;

  // CSR adjacency & symmetric DEC Voronoi edge weights
  std::vector<uint32_t> adj_offsets_;
  std::vector<uint32_t> adj_neighbors_;
  std::vector<uint32_t> adj_rev_slot_;
  std::vector<float> adj_edge_len_;
  std::vector<float> adj_edge_width_;
  std::vector<float> adj_k_eff_m2_;

  // Per-vertex porous-media state (double internal storage guarantees <1e-15 m^3 conservation)
  std::vector<double> liquid_vol_d_;
  std::vector<double> overflow_vol_d_;
  std::vector<float> liquid_volume_m3_;
  std::vector<float> overflow_volume_m3_;
  std::vector<float> saturation_01_;
  std::vector<uint32_t> absorbed_species_id_;
  std::vector<float> hem_drip_cooldown_s_;

  // Per-vertex mechanics & FSI proximity state
  std::vector<float> dry_mass_kg_;
  std::vector<float> added_mass_kg_;
  std::vector<float> cling_adhesion_pa_;
  std::vector<float> cling_force_n_;
  std::vector<float> effective_bend_scale_;
  std::vector<std::array<float, 3>> gravity_sag_m_;
  std::vector<float> skin_gap_m_;
  std::vector<float> prev_skin_gap_m_;
  std::vector<uint32_t> nearest_body_vertex_;
  std::vector<uint8_t> was_in_skin_contact_;
  std::vector<uint8_t> filament_spawned_vertex_;
  bool has_skin_proximity_ = false;

  // Per-vertex optical state
  std::vector<float> wet_albedo_scale_;
  std::vector<std::array<float, 3>> wet_albedo_rgb_;
  std::vector<float> wet_translucency_01_;
  std::vector<float> wet_roughness_;
  std::vector<float> wet_clearcoat_01_;

  // Reusable scratch buffers for zero-allocation parallel flux passes
  std::vector<double> flux_out_d_;
  std::vector<double> total_out_d_;
  std::vector<double> next_total_vol_d_;
  std::vector<uint32_t> next_species_;
  std::vector<float> sag_buf_a_;
  std::vector<float> sag_buf_b_;

  // Sources & live filament anchor pool
  std::vector<ClothLiquidSource> sources_;
  uint32_t next_source_id_ = 1u;
  std::vector<ClothFilamentAnchor> filament_anchors_;
  std::vector<std::array<float, 3>> anchor_surface_positions_;
  bool anchor_surface_registered_ = false;

  // Exact conservation & event counters
  double total_injected_volume_m3_ = 0.0;
  double total_transferred_to_skin_m3_ = 0.0;
  double total_dripped_to_solver_m3_ = 0.0;
  double total_filament_volume_spawned_m3_ = 0.0;
  double total_evaporated_volume_m3_ = 0.0;
  uint64_t total_hem_drops_shed_ = 0u;
  uint64_t total_filaments_spawned_ = 0u;
};

}  // namespace bs::physics
