// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Persistent Cloth Soiling, Evaporative Coffee-Ring Non-Volatile Residue Deposition,
 * Dried Crust Stiffening, Floor-Dust Transfer, and Laundry Wash Chemistry Engine
 * (`bs::physics`, C++20/C++23, adult physiology ages 18-95y).
 *
 * Operates universally across all garment archetypes (cotton underwear/panties with
 * gusset zone, swimsuits, leggings, socks, shirts, towels, medical gauze) in both
 * CENSORED (`BS_EDITION_FULL == 0`) and FULL (`BS_EDITION_FULL == 1`) editions:
 *   1. Persistent per-vertex non-volatile areal dry mass (`ug/cm^2`) across 7
 *      chemical channels (`SweatSaltUrea`, `SebumSkinLipid`, `MucinProteinFilm`,
 *      `BloodHemoglobin`, `UrineUrochrome`, `FecalOrganicSoil`, `DustFloorChalk`)
 *      plus edition-guarded irreversible acidic cotton dye lightening
 *      (`AcidicDyeBleach01`, strictly under `BS_EDITION_FULL == 1`).
 *   2. Exact-conservation wet-to-dry evaporation coupled directly to
 *      `ClothWettingSolver` or standalone liquid deposition, with Deegan (1997)
 *      capillary coffee-ring solute transport along evaporating patch perimeters.
 *   3. Dried protein/mucin/blood fiber-bridging crust stiffening (`1.0..4.5x`)
 *      with partial mechanical flex/crumple softening, blood air-oxidation kinetics
 *      (crimson -> matte rust-brown/mahogany), and heat-induced thermal fixation.
 *   4. Physical floor/surface contact dirt pickup (wet cloth adsorbs ~3x more dust
 *      than dry cloth) and multi-hour adult daily-wear accumulation (`1..24 h`).
 *   5. Realistic laundry and hand-wash chemistry (`15..60 C`, detergent micelles,
 *      protease/lipase enzymes, agitation, hot-water blood fixation vs cold enzyme
 *      extraction, hydrophobic sebum washout resistance in plain water).
 *   6. Physically based combined wet+dry cloth optics and idempotent
 *      `ProceduralBoneMesh` visual attribute overlays, with bit-exact 1T vs NT
 *      multi-threaded determinism via `bs::parallel_for_range`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "physics/cloth_wetting_solver.h"

namespace bs::physics {

// ============================================================================
// 1. Residue Channels, Garment Profiles & Adult Physiological Constants
// ============================================================================

/// Adult age domain enforced across all daily-wear and physiological models.
inline constexpr float kClothSoilingMinAdultAgeYears = 18.0f;
inline constexpr float kClothSoilingMaxAdultAgeYears = 95.0f;

/// Number of persistent areal-mass residue channels stored in ug/cm^2.
inline constexpr size_t kClothResidueMassChannelCount = 7u;

/// Non-volatile cloth residue channels persisted on every garment vertex.
/// Reproductive acidic dye bleaching (`AcidicDyeBleach01`) is compiled strictly
/// when `BS_EDITION_FULL == 1`.
enum class ClothResidueChannel : uint8_t {
  SweatSaltUrea = 0u,     // Crystallized white NaCl/urea sweat rings
  SebumSkinLipid = 1u,    // Hydrophobic waxy pale-amber skin lipid buildup
  MucinProteinFilm = 2u,  // Dried translucent/pale-ivory glycoprotein & epithelial crust
  BloodHemoglobin = 3u,   // Crimson fresh -> oxidized rust-brown/mahogany; heat-fixable
  UrineUrochrome = 4u,    // Pale straw-amber urea/salt/urochrome deposit
  FecalOrganicSoil = 5u,  // Matte brown particulate organic residue
  DustFloorChalk = 6u,    // Gray-tan floor dust, soil, or gym chalk
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  AcidicDyeBleach01 = 7u, // Irreversible [0..1] acidic pH 3.8..4.5 cotton dye lightening
#endif
};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
inline constexpr size_t kClothResidueChannelCount = 8u;
#else
inline constexpr size_t kClothResidueChannelCount = 7u;
#endif

/// Returns canonical lowercase ASCII snake_case name for a residue channel.
[[nodiscard]] std::string_view cloth_residue_channel_name(ClothResidueChannel channel) noexcept;

/// Garment archetype governing automatic wear-zone classification and wear kinetics.
enum class GarmentSoilingProfileKind : uint8_t {
  CottonUnderwearPanties = 0u,
  AthleticSwimsuit = 1u,
  AthleticLeggings = 2u,
  AthleticSock = 3u,
  ShirtOrTop = 4u,
  BathTowel = 5u,
  MedicalGauze = 6u,
};

/// Anatomical wear zone classification per garment vertex.
enum class GarmentWearZone : uint8_t {
  GeneralFabric = 0u,
  GussetCrotch = 1u,
  WaistbandCollarCuff = 2u,
  AxillaUnderarm = 3u,
  PlantarFootHeel = 4u,
  LowerHemFloorEdge = 5u,
};

/// Textile fiber and dye chemistry controlling optics, lipid retention, and wash kinetics.
struct GarmentFiberDyeChemistry {
  TextilePresetKind textile_preset = TextilePresetKind::CottonJersey;
  std::array<float, 3> base_dye_rgb{0.82f, 0.80f, 0.78f};  // Clean linear RGB fabric color
  float dry_roughness = 0.78f;                              // Clean matte microfacet roughness
  float wet_roughness_min = 0.13f;                          // Saturated glossy sheen floor
  float wet_bend_softening_01 = 0.45f;                      // Wet bending relaxation fraction
  float thickness_m = 0.00055f;                             // Single-ply thickness (m)
  float holding_capacity_l_m2 = 0.95f;                      // Max liquid holding capacity (L/m^2)
  float fiber_hydrophilicity_01 = 0.85f;                    // High for cotton/gauze, low for synthetics
  bool is_reactive_dyed_cotton = true;                      // True for dyed cellulosic cotton fabrics

  /// Relative dye darkness [0=bright white .. 1=jet black] computed from luminance.
  [[nodiscard]] float dye_darkness_01() const noexcept {
    const float luma = 0.2126f * base_dye_rgb[0] +
                       0.7152f * base_dye_rgb[1] +
                       0.0722f * base_dye_rgb[2];
    const float clamped = (luma < 0.0f) ? 0.0f : ((luma > 1.0f) ? 1.0f : luma);
    return 1.0f - clamped;
  }

  /// Effective maximum absorbed liquid depth h_max = V_max / A (m).
  [[nodiscard]] float max_liquid_depth_m() const noexcept {
    const float h = (holding_capacity_l_m2 > 0.0f) ? (holding_capacity_l_m2 * 1.0e-3f) : (thickness_m * 0.55f);
    return (h > 1.0e-5f) ? h : 1.0e-5f;
  }
};

/// Builds calibrated fiber & dye chemistry from a `TextileWettingMaterial` and optional custom dye RGB.
[[nodiscard]] GarmentFiberDyeChemistry make_fiber_dye_chemistry(
    const TextileWettingMaterial& wetting_material,
    const std::array<float, 3>* custom_dye_rgb = nullptr) noexcept;

/// Builds calibrated fiber & dye chemistry from a `TextilePresetKind` and optional custom dye RGB.
[[nodiscard]] GarmentFiberDyeChemistry make_fiber_dye_chemistry(
    TextilePresetKind preset,
    const std::array<float, 3>* custom_dye_rgb = nullptr) noexcept;

// ============================================================================
// 2. BioFluid Solute Composition & Per-Vertex Persistent Soiling State
// ============================================================================

/// Non-volatile solute composition profile mapped from `bs::BioFluidKind` + `bs::BioFluidStateMod`.
struct BioFluidResidueSpec {
  bs::BioFluidKind kind = bs::BioFluidKind::Water;
  float density_kg_m3 = 998.0f;
  float solute_mass_fraction = 0.0f;  // kg non-volatile dry solute per kg liquid solution
  std::array<float, kClothResidueMassChannelCount> channel_weights{};  // Sums to 1 when solute > 0
  float pH = 7.0f;
  float evaporation_rate_01 = 0.88f;
  float urine_osmolarity_01 = 0.45f;
  float coffee_ring_mobility_01 = 0.65f;  // Capillary advection tendency toward drying rim [0..1]
};

/// Evaluates physically calibrated non-volatile residue solute profile for any adult `BioFluidKind`.
/// Reproductive presets are strictly compiled only when `BS_EDITION_FULL == 1`.
[[nodiscard]] BioFluidResidueSpec evaluate_biofluid_residue_spec(
    bs::BioFluidKind kind,
    const bs::BioFluidStateMod& mod = {}) noexcept;

/// Persistent per-vertex cloth soiling, evaporation, crust, oxidation, and bleaching state.
struct ClothResidueVertexState {
  /// Persistent non-volatile dry areal mass per channel (ug/cm^2). Survives 100% evaporation.
  std::array<float, kClothResidueMassChannelCount> dry_mass_ug_cm2{};
  /// Mobile solute currently dissolved/suspended in local liquid phase (ug/cm^2).
  std::array<float, kClothResidueMassChannelCount> dissolved_mass_ug_cm2{};
  float wetness_01 = 0.0f;                  // Current local liquid saturation [0..1]
  float liquid_volume_m3 = 0.0f;            // Local liquid volume (m^3)
  float urine_osmolarity_01 = 0.45f;        // Stored urochrome tint intensity [0..1]
  float coffee_ring_rim_01 = 0.0f;          // Evaporative perimeter tide-mark halo [0..1]
  float crust_stiffness_multiplier = 1.0f;  // Fiber-bridging bending stiffness multiplier [1.0..4.5]
  float crust_flex_softening_01 = 0.0f;     // Mechanical crumple/flex softening fraction [0..0.62]
  float blood_thermal_fixation_01 = 0.0f;   // Irreversible heat-denatured Hb fixation [0..1]
  float blood_oxidation_01 = 0.0f;          // Fresh crimson (0) -> oxidized mahogany brown (1)
  float oxidation_age_hours = 0.0f;         // Air exposure age of organic deposits (hours)
  float cleanliness_01 = 1.0f;              // Overall persistent cleanliness [0=heavily soiled..1=clean]
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float acidic_dye_bleach_01 = 0.0f;        // Irreversible [0..1] acidic cotton gusset dye lightening
#endif

  [[nodiscard]] float total_dry_mass_ug_cm2() const noexcept {
    float s = 0.0f;
    for (float v : dry_mass_ug_cm2) s += v;
    return s;
  }

  [[nodiscard]] float total_dissolved_mass_ug_cm2() const noexcept {
    float s = 0.0f;
    for (float v : dissolved_mass_ug_cm2) s += v;
    return s;
  }

  [[nodiscard]] float total_solute_mass_ug_cm2() const noexcept {
    return total_dry_mass_ug_cm2() + total_dissolved_mass_ug_cm2();
  }
};

// ============================================================================
// 3. Evaporation, Floor Contact, Daily Wear, Optics & Laundry Config Structs
// ============================================================================

/// Ambient drying environment driving evaporation and Deegan (1997) coffee-ring transport.
struct ClothEvaporationEnvironment {
  float ambient_temp_c = 22.0f;           // Air temperature (C)
  float relative_humidity_01 = 0.45f;     // Relative humidity [0..1]
  float airflow_m_s = 0.18f;              // Ambient convective air speed (m/s)
  float evaporation_rate_scale = 1.0f;    // Optional global drying speed multiplier
  float coffee_ring_strength_01 = 0.85f;  // Deegan capillary rim transport intensity [0..1]
};

/// Parameters for physical floor or dusty surface contact soiling transfer.
struct SurfaceSoilingContactSpec {
  float floor_y_m = 0.0f;                 // World floor plane Y coordinate (m)
  float contact_band_m = 0.015f;          // Vertical contact band above floor_y_m (m)
  float floor_dust_load_01 = 0.55f;       // Surface dust/chalk/dirt intensity [0..1]
  float floor_moisture_01 = 0.0f;         // Moisture on floor surface itself [0..1]
  float contact_duration_s = 6.0f;        // Dwell/drag time in contact (s)
  float sliding_rub_01 = 0.25f;           // Lateral drag/scuff friction [0..1]
  float wet_pickup_multiplier = 3.0f;     // Wet-cloth capillary dust adhesion gain (~3x)
  float organic_mud_fraction_01 = 0.0f;   // Optional brown organic mud share [0..1]
  bool use_custom_contact_mask = false;   // Use caller-supplied per-vertex contact weights
};

/// Telemetry returned by `apply_floor_or_surface_soiling`.
struct SurfaceContactSoilingReport {
  uint32_t contacting_vertex_count = 0u;
  float mean_contact_wetness_01 = 0.0f;
  double dust_transferred_ug = 0.0;
  double organic_transferred_ug = 0.0;
  float peak_added_dust_ug_cm2 = 0.0f;
};

/// Parameters for multi-hour adult daily-wear accumulation (`1..24 h` typical).
struct DailyWearSpec {
  float duration_hours = 12.0f;           // Wear duration (hours, clamped > 0)
  float adult_age_years = 28.0f;          // Strictly adult [18..95] years
  float activity_level_01 = 0.35f;        // Sedentary (0.1) -> vigorous exercise (1.0)
  float ambient_temp_c = 23.0f;           // Ambient temperature modulating sweat output
  float sebum_rate_scale = 1.0f;          // Individual cutaneous sebum production multiplier
  float dust_exposure_01 = 0.15f;         // Environmental dust exposure on hems/soles
  bool dry_after_wear = true;             // Evaporate remaining moisture cleanly to dry state
  bs::BioFluidStateMod biofluid_mod{};    // Live physiological modifiers
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float physiological_discharge_01 = 0.55f;  // Normal daily physiological mucin secretion [0..1]
  float menstrual_spotting_01 = 0.0f;        // Optional menstrual spotting intensity [0..1]
  float secretion_ph = 4.15f;                // Acidic pH 3.8..4.5 for premenopausal gusset flora
  bool enable_acidic_dye_bleaching = true;   // Irreversible acidic cotton dye lightening kinetics
#endif
};

/// Telemetry returned by `simulate_daily_wear_hours`.
struct DailyWearReport {
  float simulated_hours = 0.0f;
  float clamped_adult_age_years = 28.0f;
  std::array<double, kClothResidueMassChannelCount> mass_added_ug{};
  double total_mass_added_ug = 0.0;
  float gusset_mean_mucin_ug_cm2 = 0.0f;
  float gusset_mean_sebum_ug_cm2 = 0.0f;
  float max_crust_stiffness = 1.0f;
  float mean_cleanliness_01 = 1.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float gusset_mean_acidic_bleach_01 = 0.0f;
  float gusset_max_acidic_bleach_01 = 0.0f;
#endif
};

/// Laundry or hand-wash chemistry specification.
struct LaundryWashSpec {
  float water_temp_c = 30.0f;                // [15..60] C wash water temperature
  float detergent_01 = 0.85f;                // [0..1] surfactant detergent concentration
  float enzymatic_stain_remover_01 = 0.0f;   // [0..1] protease/lipase enzyme booster
  float agitation_01 = 0.65f;                // [0..1] mechanical wash agitation
  float duration_min = 35.0f;                // [1..180] wash duration (minutes)
  bool cold_pre_rinse = false;               // Optional cold rinse before hot wash
  bool dry_after_wash = true;                // Spin & dry garment back to wetness = 0
};

/// Quantitative chemistry report returned by `wash_garment`.
struct LaundryWashReport {
  std::array<double, kClothResidueMassChannelCount> pre_wash_mass_ug{};
  std::array<double, kClothResidueMassChannelCount> post_wash_mass_ug{};
  std::array<float, kClothResidueMassChannelCount> removal_fraction_01{};
  double total_pre_wash_mass_ug = 0.0;
  double total_post_wash_mass_ug = 0.0;
  float mean_blood_thermal_fixation_before = 0.0f;
  float mean_blood_thermal_fixation_after = 0.0f;
  float mean_cleanliness_before = 1.0f;
  float mean_cleanliness_after = 1.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float mean_acidic_bleach_before = 0.0f;
  float mean_acidic_bleach_after = 0.0f;
#endif
};

/// Physically evaluated combined wet+dry optical and mechanical response at one cloth vertex.
struct ClothSoilingOpticsSample {
  std::array<float, 3> clean_base_rgb{0.82f, 0.80f, 0.78f};
  std::array<float, 3> effective_albedo_rgb{0.82f, 0.80f, 0.78f};
  float albedo_luma_scale = 1.0f;         // Effective luminance / clean base luminance
  float effective_roughness = 0.78f;      // Combined dry residue + wet sheen roughness
  float effective_bending_scale = 1.0f;   // Combined wet softening & dried crust stiffness [0.15..3.8]
  float stain_visibility_01 = 0.0f;       // Perceptual stain contrast [0..1]
  float coffee_ring_halo_01 = 0.0f;       // Perimeter tide-mark optical halo [0..1]
  float cleanliness_01 = 1.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float dye_bleach_lift_01 = 0.0f;        // Irreversible acidic gusset lightening contribution [0..1]
#endif
};

/// Standalone optical & mechanical evaluator for a single cloth vertex state.
[[nodiscard]] ClothSoilingOpticsSample evaluate_soiled_cloth_optics(
    const GarmentFiberDyeChemistry& chemistry,
    const ClothResidueVertexState& state) noexcept;

/// Packed CPU/GPU per-vertex render attributes extracted from `ClothResidueSoilingSystem`.
struct ClothSoilingRenderAttributes {
  std::vector<std::array<float, 3>> effective_albedo_rgb;
  std::vector<float> effective_roughness;
  std::vector<float> effective_bending_scale;
  std::vector<float> cleanliness_01;
  std::vector<float> coffee_ring_rim_01;
  std::vector<float> crust_stiffness_multiplier;
  std::vector<std::array<uint8_t, 4>> packed_rgba8;  // R=stain_vis, G=ring_rim, B=crust_01, A=cleanliness
};

/// Global configuration for `ClothResidueSoilingSystem`.
struct ClothResidueSoilingConfig {
  float max_evap_substep_s = 30.0f;       // Internal substep cap for smooth coffee-ring transport (s)
  uint32_t max_substeps_per_call = 256u;  // Upper bound on substeps inside a single macro step
  float coffee_ring_transport_gain = 1.0f;// Scalar gain on Deegan capillary solute transport
  float oxidation_rate_scale = 1.0f;      // Multiplier on blood/organic air-oxidation clock
};

/// Global conservation, residue mass, mechanics, and cleanliness summary.
struct ClothResidueSoilingStats {
  std::array<double, kClothResidueMassChannelCount> total_dry_mass_ug{};
  std::array<double, kClothResidueMassChannelCount> total_dissolved_mass_ug{};
  double total_solute_on_cloth_ug = 0.0;
  double total_solute_deposited_ug = 0.0;
  double total_solute_washed_out_ug = 0.0;
  double mass_conservation_error_ug = 0.0;
  double total_liquid_volume_m3 = 0.0;
  float max_wetness_01 = 0.0f;
  float mean_wetness_01 = 0.0f;
  float max_coffee_ring_rim_01 = 0.0f;
  float max_crust_stiffness_multiplier = 1.0f;
  float max_effective_bending_scale = 1.0f;
  float max_blood_thermal_fixation_01 = 0.0f;
  float mean_cleanliness_01 = 1.0f;
  float min_cleanliness_01 = 1.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float max_acidic_dye_bleach_01 = 0.0f;
  float mean_acidic_dye_bleach_01 = 0.0f;
#endif
};

// ============================================================================
// 4. Persistent Cloth Soiling, Drying & Laundry Chemistry Engine
// ============================================================================

/// Persistent per-vertex cloth soiling, evaporative coffee-ring deposition,
/// dried crust stiffening, floor-dust pickup, and laundry wash chemistry system.
class ClothResidueSoilingSystem {
 public:
  explicit ClothResidueSoilingSystem(const ClothResidueSoilingConfig& config = {});

  /// Sets worker thread count: 0 = automatic (`bs::default_num_threads`), 1 = serial,
  /// >1 = multi-threaded via `bs::parallel_for_range` (bit-exact with serial 1T).
  void set_thread_count(uint32_t threads) noexcept { thread_count_ = threads; }
  [[nodiscard]] uint32_t thread_count() const noexcept { return thread_count_; }

  [[nodiscard]] const ClothResidueSoilingConfig& config() const noexcept { return config_; }
  void set_config(const ClothResidueSoilingConfig& config) noexcept { config_ = config; }

  [[nodiscard]] const GarmentFiberDyeChemistry& chemistry() const noexcept { return chemistry_; }
  void set_chemistry(const GarmentFiberDyeChemistry& chemistry);

  [[nodiscard]] GarmentSoilingProfileKind profile() const noexcept { return profile_; }

  /// Attaches a garment `ProceduralBoneMesh`, computing Voronoi vertex areas,
  /// CSR adjacency, DEC dual widths, outward normals, and automatic wear zones.
  bool attach_cloth_mesh(
      const bs::anatomy::ProceduralBoneMesh& cloth_mesh,
      const GarmentFiberDyeChemistry& chemistry,
      GarmentSoilingProfileKind profile = GarmentSoilingProfileKind::ShirtOrTop);

  /// Convenience overload building fiber/dye chemistry directly from `TextileWettingMaterial`.
  bool attach_cloth_mesh(
      const bs::anatomy::ProceduralBoneMesh& cloth_mesh,
      const TextileWettingMaterial& wetting_material,
      GarmentSoilingProfileKind profile = GarmentSoilingProfileKind::ShirtOrTop,
      const std::array<float, 3>* custom_dye_rgb = nullptr);

  /// Updates live garment vertex positions (e.g., dropped on floor, carried, or worn)
  /// without disturbing persistent residue masses.
  bool update_cloth_positions(const std::vector<float>& positions_xyz);
  bool update_cloth_positions(const bs::anatomy::ProceduralBoneMesh& cloth_mesh);

  /// Overrides per-vertex wear zone classification.
  bool set_vertex_zones(const std::vector<GarmentWearZone>& zones);

  /// Overrides explicit per-vertex gusset weight mask [0..1] for fine anatomical control.
  bool set_gusset_weight_mask(const std::vector<float>& gusset_weights_01);

  /// Registers a `ClothWettingSolver` species ID -> `bs::BioFluidKind` mapping for coupled sync.
  void register_wetting_species(
      uint32_t species_id,
      bs::BioFluidKind kind,
      const bs::BioFluidStateMod& mod = {});

  /// Resets all residue masses, wetness, crust, oxidation, bleaching, and conservation counters
  /// while keeping attached mesh topology, zones, and fiber chemistry.
  void reset_soiling_state();

  /// Deposits a known liquid volume + `BioFluidKind` solution smoothly within `radius_m` of `center_m`.
  /// Exact solute mass conservation (`mass_ug == volume_m3 * density * solute_fraction * 1e9`).
  bool deposit_biofluid_patch(
      const std::array<float, 3>& center_m,
      float radius_m,
      float volume_m3,
      bs::BioFluidKind kind,
      const bs::BioFluidStateMod& mod = {});

  /// Deposits a custom liquid solution (volume + explicit non-volatile solute mass fraction +
  /// channel weight split) smoothly within `radius_m` of `center_m` (exact mass conservation).
  bool deposit_solution_patch(
      const std::array<float, 3>& center_m,
      float radius_m,
      float volume_m3,
      float density_kg_m3,
      float solute_mass_fraction,
      const std::array<float, kClothResidueMassChannelCount>& channel_weights,
      float coffee_ring_mobility_01 = 0.72f,
      float urine_osmolarity_01 = 0.45f);

  /// Deposits a known liquid volume + `BioFluidKind` onto a single cloth vertex (exact conservation).
  bool deposit_biofluid_vertex(
      uint32_t vertex_idx,
      float volume_m3,
      bs::BioFluidKind kind,
      const bs::BioFluidStateMod& mod = {});

  /// Directly deposits dry areal mass (`ug/cm^2`) onto a single vertex (exact mass conservation).
  bool deposit_dry_residue_vertex(
      uint32_t vertex_idx,
      ClothResidueChannel channel,
      float dry_mass_ug_cm2);

  /// Synchronizes incoming liquid & evaporative mass deposition directly from a live
  /// `ClothWettingSolver` attached to the same garment mesh.
  bool sync_from_wetting_solver(
      const ClothWettingSolver& wetting_solver,
      float dt_s,
      const ClothEvaporationEnvironment& env = {});

  /// Advances wet-to-dry evaporation, Deegan (1997) capillary coffee-ring transport,
  /// solute precipitation, blood/organic air oxidation, crust stiffening, and optics.
  /// If `wetting_solver` is non-null, liquid changes are coupled directly from `wetting_solver`;
  /// otherwise internal tracked liquid volume evaporates cleanly to dryness.
  void step_evaporation_and_deposition(
      float dt_s,
      const ClothEvaporationEnvironment& env = {},
      const ClothWettingSolver* wetting_solver = nullptr);

  /// Advances air-oxidation aging clock (`hours`) on existing deposits without adding liquid.
  void advance_oxidation_hours(float delta_hours);

  /// Partially softens stiff dried protein/mucin/blood crust via mechanical flexing or crumpling.
  /// Residue mass remains strictly conserved; stiffness reduces partially but not to clean baseline.
  void apply_mechanical_flex_softening(
      float flex_intensity_01,
      uint32_t flex_cycles = 1u,
      const std::array<float, 3>* center_m = nullptr,
      float radius_m = -1.0f);

  /// Physically transfers floor dust, gym chalk, or surface dirt onto contacting cloth vertices.
  /// Wet cloth picks up ~3x more particulate mass than dry cloth; dirt persists after pickup.
  [[nodiscard]] SurfaceContactSoilingReport apply_floor_or_surface_soiling(
      const SurfaceSoilingContactSpec& spec,
      const std::vector<float>* custom_positions_xyz = nullptr,
      const std::vector<float>* custom_contact_weights_01 = nullptr);

  /// Fast-forwards realistic multi-hour (`1..24 h`) adult daily garment wear accumulation,
  /// including localized gusset/underarm/collar/sole deposits and (in FULL edition) optional
  /// acidic pH 3.8..4.5 cotton dye bleaching, then optionally dries to persistent dry state.
  [[nodiscard]] DailyWearReport simulate_daily_wear_hours(
      const DailyWearSpec& spec,
      const ClothEvaporationEnvironment& dry_env = {});

  /// Executes laundry or hand-wash chemistry (`15..60 C`, detergent, enzymes, agitation, duration).
  /// Models cold enzymatic blood extraction vs hot-water thermal hemoglobin fixation, hydrophobic
  /// sebum retention in plain water vs micellar detergent stripping, and strictly irreversible
  /// FULL-edition acidic cotton dye bleaching.
  [[nodiscard]] LaundryWashReport wash_garment(const LaundryWashSpec& spec);

  /// Recomputes crust stiffness, cleanliness, and combined wet+dry optics across all vertices.
  void refresh_optics_and_mechanics();

  /// Idempotently writes combined soiling/bleach luminance overlays and normals onto `cloth_mesh`.
  bool apply_soiling_to_mesh(bs::anatomy::ProceduralBoneMesh& cloth_mesh) const;

  /// Extracts float and packed RGBA8 render attribute buffers for CPU/GPU cloth shaders.
  [[nodiscard]] ClothSoilingRenderAttributes extract_soiling_render_attributes() const;

  /// Computes exact solute mass conservation, crust stiffness, and cleanliness telemetry.
  [[nodiscard]] ClothResidueSoilingStats compute_stats() const noexcept;

  /// Queries full persistent residue state at a single vertex.
  [[nodiscard]] ClothResidueVertexState sample_vertex(uint32_t vertex_idx) const noexcept;

  /// Queries evaluated combined optical & mechanical sample at a single vertex.
  [[nodiscard]] ClothSoilingOpticsSample sample_vertex_optics(uint32_t vertex_idx) const noexcept;

  // Read-only SoA accessors
  [[nodiscard]] size_t vertex_count() const noexcept { return nv_; }
  [[nodiscard]] double simulation_time_s() const noexcept { return sim_time_s_; }
  [[nodiscard]] const std::vector<float>& vertex_area_m2() const noexcept { return vertex_area_m2_; }
  [[nodiscard]] const std::vector<GarmentWearZone>& vertex_zones() const noexcept { return vertex_zones_; }
  [[nodiscard]] const std::vector<float>& gusset_weights_01() const noexcept { return gusset_weight_01_; }
  [[nodiscard]] const std::vector<float>& wetness_01() const noexcept { return wetness_01_; }
  [[nodiscard]] const std::vector<float>& coffee_ring_rim_01() const noexcept { return coffee_ring_rim_01_; }
  [[nodiscard]] const std::vector<float>& crust_stiffness_multiplier() const noexcept {
    return crust_stiffness_mult_;
  }
  [[nodiscard]] const std::vector<float>& blood_thermal_fixation_01() const noexcept {
    return blood_thermal_fixation_01_;
  }
  [[nodiscard]] const std::vector<float>& blood_oxidation_01() const noexcept { return blood_oxidation_01_; }
  [[nodiscard]] const std::vector<float>& oxidation_age_hours() const noexcept { return oxidation_age_hours_; }
  [[nodiscard]] const std::vector<float>& cleanliness_01() const noexcept { return cleanliness_01_; }
  [[nodiscard]] const std::vector<std::array<float, 3>>& effective_albedo_rgb() const noexcept {
    return effective_albedo_rgb_;
  }
  [[nodiscard]] const std::vector<float>& effective_roughness() const noexcept { return effective_roughness_; }
  [[nodiscard]] const std::vector<float>& effective_bending_scale() const noexcept {
    return effective_bending_scale_;
  }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  [[nodiscard]] const std::vector<float>& acidic_dye_bleach_01() const noexcept {
    return acidic_dye_bleach_01_;
  }
#endif

 private:
  struct SpeciesMapping {
    uint32_t species_id = 0u;
    bs::BioFluidKind kind = bs::BioFluidKind::Water;
    bs::BioFluidStateMod mod{};
  };

  template <typename RangeFn>
  void run_parallel_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 32u) const;

  void classify_default_wear_zones();
  void recompute_normals();
  BioFluidResidueSpec resolve_species_spec(uint32_t species_id) const noexcept;
  void step_evaporation_substep(
      float dt_s,
      const ClothEvaporationEnvironment& env,
      const std::vector<double>* external_evap_vol_m3);
  void update_vertex_derived_state_range(size_t begin, size_t end);
  void apply_wash_stage(
      float water_temp_c,
      float detergent_01,
      float enzyme_01,
      float agitation_01,
      float duration_min,
      bool allow_thermal_fixation);

  ClothResidueSoilingConfig config_{};
  GarmentFiberDyeChemistry chemistry_{};
  GarmentSoilingProfileKind profile_ = GarmentSoilingProfileKind::ShirtOrTop;
  uint32_t thread_count_ = 0u;
  double sim_time_s_ = 0.0;

  std::vector<SpeciesMapping> species_mappings_;

  // Attached garment geometry & CSR topology
  size_t nv_ = 0u;
  std::vector<std::array<float, 3>> positions_;
  std::vector<std::array<float, 3>> normals_;
  std::vector<uint32_t> indices_;
  std::vector<uint8_t> base_vertex_ao_;
  std::vector<float> vertex_area_m2_;
  std::vector<float> vertex_area_cm2_;
  std::vector<float> max_pore_volume_m3_;
  std::vector<GarmentWearZone> vertex_zones_;
  std::vector<float> gusset_weight_01_;

  // Deterministic sorted CSR adjacency for coffee-ring transport
  std::vector<uint32_t> adj_offsets_;
  std::vector<uint32_t> adj_neighbors_;
  std::vector<uint32_t> adj_rev_slot_;
  std::vector<float> adj_edge_len_;
  std::vector<float> adj_edge_width_;

  // Internal exact-conservation double mass storage (absolute ug per vertex, layout: i * 7 + c)
  std::vector<double> dry_mass_ug_d_;
  std::vector<double> dissolved_mass_ug_d_;
  std::vector<double> liquid_vol_m3_d_;

  // Per-vertex dynamic chemistry, crust, oxidation & optical fields
  std::vector<float> wetness_01_;
  std::vector<float> coffee_ring_mobility_01_;
  std::vector<float> urine_osmolarity_01_;
  std::vector<float> coffee_ring_rim_01_;
  std::vector<float> crust_stiffness_mult_;
  std::vector<float> crust_flex_softening_01_;
  std::vector<float> blood_thermal_fixation_01_;
  std::vector<float> blood_oxidation_01_;
  std::vector<float> oxidation_age_hours_;
  std::vector<float> cleanliness_01_;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::vector<float> acidic_dye_bleach_01_;
#endif

  // Evaluated optical & mechanical fields
  std::vector<std::array<float, 3>> effective_albedo_rgb_;
  std::vector<float> albedo_luma_scale_;
  std::vector<float> effective_roughness_;
  std::vector<float> effective_bending_scale_;
  std::vector<float> stain_visibility_01_;

  // Reusable zero-allocation scratch buffers for deterministic parallel coffee-ring steps
  std::vector<float> rim_exposure_buf_;
  std::vector<float> ring_pot_a_;
  std::vector<float> ring_pot_b_;
  std::vector<double> edge_flux_ug_;
  std::vector<double> edge_water_flux_m3_;
  std::vector<double> external_evap_buf_;

  // Exact conservation ledgers (ug)
  double total_solute_deposited_ug_ = 0.0;
  double total_solute_washed_out_ug_ = 0.0;
};

}  // namespace bs::physics
