// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Living Apartment Daily-Life Physiology & Smart-Object Interaction Engine (`bs::scene`).
 *
 * Bridges residential apartment fixtures (drinking glass, kitchen/bathroom sink, dining table,
 * toilet, overhead shower, bath towel, bed, yoga mat) directly to the repository's real
 * biological fluid, GI / Bristol 1-7, urodynamics, hydration, and hygiene physics engines:
 *   - `bs::evaluate_biofluid_material` / `bs::BioFluidKind` (`core/biofluid_catalog.h`)
 *   - `bs::physiology::evaluate_gi_physiology` (`physiology/gi_physiology.h`)
 *   - `bs::physics::UrinaryFlowEngine` & `UrodynamicConfig` (`physics/urinary_flow_physics.h`)
 *   - `bs::physics::BioFluidSolver` (`physics/biofluid_pbf_solver.h`)
 *   - `bs::anatomy::CavityFluidSpec` (`anatomy/biofluid_cavity_system.h`)
 *
 * Compiles and runs identically in both `BS_EDITION_FULL=1` and `BS_EDITION_FULL=0`, strictly
 * clamped to adult ages [18.0, 95.0] years. Uses clean standalone POD bridge structs for
 * apartment fixture poses, cutaneous sebum/wetness, bath towel wicking, and oral saliva so
 * this module integrates cleanly with parallel scene/cloth/skin/saliva systems.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "anatomy/biofluid_cavity_system.h"
#include "core/biofluid_catalog.h"
#include "core/body_params.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/urinary_flow_physics.h"
#include "physiology/gi_physiology.h"

namespace bs::scene {

/// Canonical apartment fixture identifiers for daily-life physiological interactions.
enum class ApartmentFixtureKind : uint8_t {
  KitchenSink = 0u,
  DrinkingGlass = 1u,
  DiningTable = 2u,
  Toilet = 3u,
  BathroomSink = 4u,
  Shower = 5u,
  BathTowel = 6u,
  Bed = 7u,
  YogaMat = 8u,
};

/// Active high-level physiological daily-life activity mode.
enum class ActivityMode : uint8_t {
  IdleStanding = 0u,
  Drinking = 1u,
  Eating = 2u,
  ToiletSeated = 3u,
  Showering = 4u,
  SinkWashing = 5u,
  TowelDrying = 6u,
  RestingBed = 7u,
  Sleeping = 8u,
  YogaExercise = 9u,
};

/// Standalone POD world-space fixture pose (bridges cleanly to apartment_world layouts).
struct FixturePose {
  std::array<float, 3> position_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> forward_dir{0.0f, 0.0f, 1.0f};
  float surface_height_m = 0.0f;
  float basin_radius_m = 0.16f;
};

/// Apartment smart-fixture world layout (Y-up meters, right-handed coordinates).
struct ApartmentFixtureLayout {
  FixturePose kitchen_sink{{2.20f, 0.0f, -1.80f}, {0.0f, 0.0f, 1.0f}, 0.88f, 0.22f};
  FixturePose dining_table{{1.60f, 0.0f, 0.40f}, {-1.0f, 0.0f, 0.0f}, 0.75f, 0.45f};
  FixturePose toilet{{-2.10f, 0.0f, -1.60f}, {0.0f, 0.0f, 1.0f}, 0.42f, 0.155f};
  FixturePose bathroom_sink{{-1.30f, 0.0f, -1.95f}, {0.0f, 0.0f, 1.0f}, 0.85f, 0.20f};
  FixturePose shower_nozzle{{-2.30f, 2.15f, -0.50f}, {0.0f, -1.0f, 0.0f}, 2.15f, 0.45f};
  FixturePose bath_towel_hook{{-1.60f, 1.35f, -0.50f}, {1.0f, 0.0f, 0.0f}, 1.35f, 0.12f};
  FixturePose bed{{0.0f, 0.0f, 2.40f}, {0.0f, 0.0f, -1.0f}, 0.56f, 0.90f};
  FixturePose yoga_mat{{0.20f, 0.0f, 0.20f}, {0.0f, 0.0f, 1.0f}, 0.01f, 0.85f};
  float toilet_water_surface_y_m = 0.17f;
  float floor_y_m = 0.0f;
};

/// Standalone POD bridge for skin surface film wetness, sebum, residues, and temperature
/// (maps directly to `skin_macro_follicle_sebum` and cutaneous thin-film solvers).
struct SkinSurfaceBridgeState {
  float skin_wetness_01 = 0.0f;
  float skin_water_ml = 0.0f;
  float skin_max_water_ml = 90.0f;
  float hair_wetness_01 = 0.0f;
  float hair_water_ml = 0.0f;
  float hair_max_water_ml = 110.0f;
  float skin_sebum_ug_cm2 = 125.0f;
  float baseline_sebum_ug_cm2 = 125.0f;
  float surface_sweat_residue_01 = 0.15f;
  float surface_blood_residue_01 = 0.0f;
  float surface_dandruff_residue_01 = 0.12f;
  float skin_temp_c = 33.2f;
};

/// Standalone POD bridge for absorbent bath towel cloth moisture transfer
/// (maps directly to `cloth_wetting_solver` terry cotton saturation state).
struct BathTowelState {
  float dry_mass_g = 520.0f;
  float max_water_capacity_ml = 420.0f;
  float absorbed_water_ml = 0.0f;
  float water_from_skin_ml = 0.0f;
  float water_from_hair_ml = 0.0f;
  float saturation_01 = 0.0f;
  float capillary_wicking_rate_ml_s = 28.0f;
};

/// Standalone POD bridge for oral cavity hydration, saliva, and swallow pulse timing
/// (maps directly to `oral_saliva_system`).
struct OralSalivaBridgeState {
  float oral_hydration_01 = 0.72f;
  float saliva_volume_ml = 1.00f;
  float saliva_flow_ml_min = 0.42f;
  float oral_bolus_ml = 0.0f;
  float swallow_cooldown_s = 0.0f;
  float swallow_bolus_target_ml = 21.0f;  // Natural adult swallow pulse ~18..25 mL
  uint32_t swallow_count = 0u;
};

/// Handheld glass drinking state with dynamic rim spill angle and viscosity-coupled pouring.
struct GlassDrinkState {
  float capacity_ml = 300.0f;
  float glass_height_m = 0.125f;
  float glass_radius_m = 0.036f;
  float current_volume_ml = 300.0f;
  bs::BioFluidKind liquid_kind = bs::BioFluidKind::Water;
  float liquid_viscosity_pa_s = 0.00089f;
  float liquid_density_kg_m3 = 998.0f;
  float liquid_temp_c = 16.0f;
  float liquid_caloric_kcal_ml = 0.0f;
  float tilt_angle_deg = 0.0f;
  bool lips_sealed_on_rim = true;

  // Live pouring and conservation telemetry.
  double initial_volume_ml = 300.0;
  double total_poured_ml = 0.0;
  double total_swallowed_ml = 0.0;
  double total_spilled_ml = 0.0;
  float current_spill_angle_deg = 19.1f;
  float current_pour_rate_ml_s = 0.0f;
  float last_swallow_bolus_ml = 0.0f;
  double conservation_error_ml = 0.0;
};

/// Solid + fluid meal input for GI digestion and transit simulation.
struct MealSpec {
  float solid_mass_g = 340.0f;
  float fluid_volume_ml = 120.0f;
  float fat_fraction_01 = 0.25f;
  float fiber_fraction_01 = 0.18f;
  float osmotic_irritant_01 = 0.0f;
  float calories_kcal = 520.0f;
};

/// Toilet bowl water, urine/stool mixing optics, splash impulses, and vortex flush state.
struct ToiletBowlState {
  float clean_water_baseline_ml = 1800.0f;
  float bowl_water_ml = 1800.0f;
  float bowl_urine_ml = 0.0f;
  float bowl_stool_volume_ml = 0.0f;
  float bowl_solid_mass_g = 0.0f;
  float bowl_turbidity_01 = 0.0f;
  std::array<float, 3> bowl_water_rgb{0.94f, 0.98f, 1.00f};

  uint32_t splash_impulses = 0u;
  float last_splash_impulse_n_s = 0.0f;
  float surface_ripple_energy_01 = 0.0f;

  // Helical siphon vortex flush dynamics (3.5 s cycle).
  bool flush_active = false;
  float flush_elapsed_s = 0.0f;
  float flush_duration_s = 3.5f;
  float flush_vortex_omega_rad_s = 0.0f;
  float flush_rinse_water_added_ml = 0.0f;
  uint32_t total_flushes = 0u;
};

/// Complete toilet seating, pelvic alignment, Valsalva straining, urinary & bowel session.
struct ToiletInteractionSession {
  // Posture and fixture alignment state.
  bool seated_on_toilet = false;
  bool garment_lowered = false;
  bool toilet_lid_open = true;
  bool toilet_seat_down = true;
  bool footstool_squat_assist = false;
  std::array<float, 3> pelvis_world_pos_m{0.0f, 0.42f, 0.0f};
  std::array<float, 3> bowl_center_world_m{0.0f, 0.17f, 0.0f};
  float pelvic_alignment_error_m = 0.0f;

  // Voluntary Valsalva maneuver & pelvic floor biomechanics.
  float strain_effort_01 = 0.0f;
  bool relax_urinary_sphincter = false;
  bool relax_anal_sphincter = false;
  float p_abd_cmh2o = 0.0f;               // [0..85] cmH2O intra-abdominal Valsalva surge
  float p_rectal_peristalsis_cmh2o = 0.0f;
  float p_rectal_total_cmh2o = 0.0f;
  float anal_yield_pressure_cmh2o = 0.0f;
  float puborectalis_relaxation_01 = 0.0f;
  float anorectal_angle_deg = 92.0f;      // 92 deg resting -> 136 deg relaxed seated/squat

  // Live urinary voiding telemetry (coupled directly to bs::physics::UrinaryFlowEngine).
  bool urinary_voiding_active = false;
  bool urinary_voiding_complete = false;
  float urine_flow_rate_ml_s = 0.0f;
  float urine_peak_flow_ml_s = 0.0f;
  float urine_p_det_cmh2o = 0.0f;
  float urine_p_ves_cmh2o = 0.0f;
  float session_urine_voided_ml = 0.0f;
  double urine_conservation_error_ml = 0.0;

  // Live bowel evacuation telemetry (Bristol 1..7 biomechanics coupled to evaluate_gi_physiology).
  bool bowel_evacuation_active = false;
  float stool_flow_rate_ml_s = 0.0f;
  float stool_peak_flow_ml_s = 0.0f;
  float session_stool_evacuated_ml = 0.0f;
  float session_stool_evacuated_g = 0.0f;
  uint32_t pellets_evacuated_count = 0u;
  double stool_conservation_error_ml = 0.0;

  ToiletBowlState bowl{};
};

/// Real-time controls for shower, bathroom/kitchen sink washing, and towel drying.
struct ShowerHygieneControls {
  bool shower_on = false;
  float shower_water_temp_c = 38.5f;
  float shower_flow_l_min = 9.0f;
  bool soap_applied = false;
  bool shampoo_applied = false;
  bool sink_wash_on = false;
  float sink_water_temp_c = 32.0f;
  bool towel_drying_active = false;
  bool dry_hair_with_towel = true;
  float towel_wipe_effort_01 = 0.85f;
};

/// Telemetry returned from a shower/hygiene/towel step.
struct HygieneStepTelemetry {
  float shower_water_emitted_ml = 0.0f;
  float shower_water_drained_ml = 0.0f;
  float skin_water_transferred_to_towel_ml = 0.0f;
  float hair_water_transferred_to_towel_ml = 0.0f;
  float sebum_removed_ug_cm2 = 0.0f;
  double towel_conservation_error_ml = 0.0;
};

/// Unified synchronized physiological body state across all living-apartment systems.
struct LivingCharacterState {
  // Adult anthropometrics (strictly clamped to 18.0..95.0 years).
  float age_years = 23.0f;
  float height_m = 1.74f;
  bs::BiologicalSex sex = bs::BiologicalSex::Female;
  float body_surface_area_m2 = 1.73f;

  // Hydration, renal osmoregulation, and bladder state.
  float hydration_01 = 0.60f;
  float adh_level_01 = 0.48f;
  float urine_osmolarity_mosm = 580.0f;
  float urine_production_rate_ml_min = 0.82f;
  float bladder_capacity_ml = 445.0f;
  float bladder_volume_ml = 75.0f;
  float bladder_urge_01 = 0.08f;

  // Gastric, intestinal, and colonic/rectal GI state.
  float gastric_resting_fluid_ml = 52.0f;
  float gastric_capacity_ml = 1280.0f;
  float stomach_fluid_ml = 52.0f;
  float stomach_food_g = 0.0f;
  float gastric_ph = 1.70f;
  float small_intestine_water_ml = 0.0f;
  float small_intestine_chyme_ml = 180.0f;
  float rectal_capacity_ml = 260.0f;
  float rectal_stool_volume_ml = 140.0f;
  float bowel_urge_01 = 0.42f;
  float bristol_scale_1to7 = 3.8f;
  float diarrhea_severity_01 = 0.0f;
  float colonic_viscosity_pa_s = 8.9f;
  float luminal_water_fraction_01 = 0.76f;
  float prandial_state_01 = 0.0f;
  float meal_fat_fraction_01 = 0.25f;
  float time_since_meal_min = 180.0f;

  // Integumentary wetness, sebum, and thermal state (mirrored from SkinSurfaceBridgeState).
  float skin_wetness_01 = 0.0f;
  float hair_wetness_01 = 0.0f;
  float skin_sebum_ug_cm2 = 125.0f;
  float skin_temp_c = 33.2f;

  // Autonomic, recovery, and world pose state.
  ActivityMode activity = ActivityMode::IdleStanding;
  float fatigue_01 = 0.25f;
  float heart_rate_bpm = 66.0f;
  float vagal_tone_01 = 0.72f;
  float sweat_rate_ml_min = 0.35f;
  std::array<float, 3> world_position_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};

  double sim_time_s = 0.0;
  double metabolic_time_min = 0.0;
};

/// Configuration for `ApartmentLifeController`.
struct ApartmentLifeConfig {
  bs::BodyGenome genome{};
  ApartmentFixtureLayout fixtures{};
  float initial_hydration_01 = 0.60f;
  float initial_bladder_volume_ml = 75.0f;
  float initial_rectal_stool_ml = 140.0f;
  float initial_bristol_scale_1to7 = 3.8f;
  float initial_diarrhea_severity_01 = 0.0f;
  float initial_skin_sebum_ug_cm2 = 125.0f;
  float initial_fatigue_01 = 0.25f;
  float ambient_temp_c = 22.0f;
  bool enable_pbf_splashes = true;
  uint32_t solver_threads = 1u;  // 1 = deterministic serial, 0 = auto parallel
};

/// Computes the dynamic rim spill angle theta_spill(V) in degrees for a cylindrical glass.
/// Strictly increases monotonically as the glass empties toward zero volume.
[[nodiscard]] float compute_glass_spill_angle_deg(const GlassDrinkState& glass) noexcept;

/// Computes viscosity-modulated pouring flow rate (mL/s) for a glass tilted to `tilt_angle_deg`.
[[nodiscard]] float compute_glass_pour_rate_ml_s(
    const GlassDrinkState& glass,
    float tilt_angle_deg) noexcept;

/// Living Apartment Daily-Life Physiology & Smart-Object Interaction Engine.
class ApartmentLifeController {
 public:
  explicit ApartmentLifeController(const ApartmentLifeConfig& config = {});

  /// Resets all physiological, fixture, fluid, and toilet states to `config`.
  void reset(const ApartmentLifeConfig& config);

  /// Updates fixture layout (e.g., synced from an external `apartment_world` room build).
  void set_fixture_layout(const ApartmentFixtureLayout& layout) noexcept;

  // --- 1. Glass Drinking & Viscosity-Coupled Pouring ---

  /// Refills the handheld glass to `volume_ml` with `kind` (`custom_viscosity_pa_s <= 0` queries
  /// `bs::evaluate_biofluid_material` automatically; positive overrides for smoothies/syrups).
  void fill_glass(
      float volume_ml,
      bs::BioFluidKind kind = bs::BioFluidKind::Water,
      float custom_viscosity_pa_s = -1.0f,
      float liquid_temp_c = 16.0f,
      float caloric_kcal_ml = 0.0f) noexcept;

  /// Advances handheld glass pouring, natural 18-25 mL swallow pulses, and optional floor spills.
  void step_drinking(
      float dt_s,
      float tilt_angle_deg,
      bool lips_sealed_on_rim = true);

  /// Completes swallowing any residual liquid bolus currently held in the oral cavity.
  void finish_oral_swallow() noexcept;

  /// Convenience driver: tilts glass cleanly past dynamic spill angle to drink `target_ml`
  /// and completes swallowing the final bolus with exact mass conservation.
  float drink_target_volume_ml(float target_ml, float dt_s = 0.05f);

  // --- 2. Eating Meals, GI Transit & Fast-Forward Metabolic Hydration ODE ---

  /// Ingests a solid+fluid meal into the stomach and updates coupled GI physiology.
  void perform_eat_food(const MealSpec& meal);

  /// Directly configures rectal stool load and Bristol 1..7 state (refreshes GI physiology).
  void set_bowel_state(
      float rectal_stool_volume_ml,
      float bristol_scale_1to7,
      float diarrhea_severity_01 = -1.0f);

  /// Directly sets bladder urine volume and optional osmolarity override (`< 0` keeps current).
  void set_bladder_state(
      float bladder_volume_ml,
      float urine_osmolarity_mosm = -1.0f) noexcept;

  /// Fast-forwards gastric emptying, intestinal water absorption, renal ADH osmoregulation,
  /// water diuresis, bladder filling, and colonic transit by `minutes`.
  void advance_metabolic_time_minutes(float minutes);

  // --- 3. Toilet Seating, Valsalva Straining, Urination, Defecation & Flush ---

  /// Seats the adult character on the toilet, aligning pelvis over the bowl center.
  void sit_on_toilet(
      bool lower_garment = true,
      bool open_lid = true,
      bool seat_down = true,
      bool footstool_squat = false) noexcept;

  /// Stands up from the toilet and closes active voiding/evacuation channels.
  void stand_up_from_toilet() noexcept;

  /// Advances voluntary Valsalva straining (`p_abd` 0..85 cmH2O), puborectalis anorectal angle
  /// opening (92..136 deg), coupled `UrinaryFlowEngine` voiding, and Bristol 1..7 defecation.
  void step_toilet_straining(
      float dt_s,
      float strain_effort_01,
      bool relax_urinary_sphincter,
      bool relax_anal_sphincter);

  /// Starts the 3.5 s helical siphon vortex toilet flush cycle.
  void trigger_toilet_flush() noexcept;

  /// Advances an active toilet flush, washing out urine/stool and restoring clean clear water.
  void step_flush(float dt_s) noexcept;

  // --- 4. Shower, Sink Washing & Bath Towel Drying ---

  /// Sets cutaneous surface state directly (e.g., to test cold skin, high sebum, or residues).
  void set_skin_surface_state(const SkinSurfaceBridgeState& skin) noexcept;

  /// Resets bath towel back to clean dry cotton state.
  void reset_bath_towel() noexcept;

  /// Advances overhead shower wetting/warming/sebum-wash, sink handwash, and towel water transfer.
  HygieneStepTelemetry step_shower_and_hygiene(
      float dt_s,
      const ShowerHygieneControls& controls);

  // --- 5. Rest, Sleep, Yoga Mat & 3D Cavity Fluid Export ---

  /// Advances bed rest, sleep recovery, or yoga exercise along with metabolic & sweat dynamics.
  void step_rest_sleep_or_yoga(
      float dt_min,
      ActivityMode mode,
      float intensity_01 = 0.5f);

  /// Exports synchronized live 3D internal organ fluid specification (`BioFluid_Gastric`,
  /// `BioFluid_BladderUrine`, `BioFluid_IntestinalContent`, `BioFluid_OralSaliva`).
  [[nodiscard]] bs::anatomy::CavityFluidSpec export_cavity_fluid_spec() const noexcept;

  /// Exports synchronized `BioFluidStateMod` reflecting current hydration, osmolarity & Bristol.
  [[nodiscard]] bs::BioFluidStateMod export_biofluid_state_mod() const noexcept;

  // --- Read-Only State Accessors ---

  [[nodiscard]] const bs::BodyGenome& genome() const noexcept { return genome_; }
  [[nodiscard]] const ApartmentFixtureLayout& fixtures() const noexcept { return fixtures_; }
  [[nodiscard]] const LivingCharacterState& character() const noexcept { return character_; }
  [[nodiscard]] const GlassDrinkState& glass() const noexcept { return glass_; }
  [[nodiscard]] const ToiletInteractionSession& toilet() const noexcept { return toilet_; }
  [[nodiscard]] const SkinSurfaceBridgeState& skin() const noexcept { return skin_; }
  [[nodiscard]] const BathTowelState& towel() const noexcept { return towel_; }
  [[nodiscard]] const OralSalivaBridgeState& oral_saliva() const noexcept { return oral_saliva_; }
  [[nodiscard]] const bs::physiology::GiPhysiologyState& gi_state() const noexcept { return gi_state_; }
  [[nodiscard]] const bs::physics::UrinaryFlowEngine& urinary_engine() const noexcept {
    return urinary_engine_;
  }
  [[nodiscard]] const bs::physics::BioFluidSolver& fluid_solver() const noexcept {
    return fluid_solver_;
  }

 private:
  void refresh_gi_physiology() noexcept;
  void refresh_urges_and_optics() noexcept;
  void update_bowl_water_optics() noexcept;
  void sync_skin_to_character() noexcept;
  void init_urinary_voiding_bout();
  void step_urinary_voiding_substep(float sub_dt, bool relax_urinary_sphincter);
  void step_bowel_evacuation_substep(float sub_dt, bool relax_anal_sphincter);
  void spawn_bowl_splash_particles(float impulse_strength_01, uint32_t species_id, uint32_t count);

  bs::BodyGenome genome_{};
  ApartmentFixtureLayout fixtures_{};
  float ambient_temp_c_ = 22.0f;
  bool enable_pbf_splashes_ = true;
  uint32_t solver_threads_ = 1u;

  LivingCharacterState character_{};
  GlassDrinkState glass_{};
  ToiletInteractionSession toilet_{};
  SkinSurfaceBridgeState skin_{};
  BathTowelState towel_{};
  OralSalivaBridgeState oral_saliva_{};
  bs::physiology::GiPhysiologyState gi_state_{};

  bs::physics::UrinaryFlowEngine urinary_engine_{};
  bs::physics::BioFluidSolver fluid_solver_{};

  // Double-precision conservation accumulators preventing float32 integration drift.
  double glass_vol_ml_d_ = 300.0;
  double oral_bolus_ml_d_ = 0.0;
  double water_load_ml_d_ = 0.0;
  double bladder_vol_ml_d_ = 75.0;
  double rectal_stool_ml_d_ = 140.0;
  double bowl_clean_water_ml_d_ = 1800.0;
  double bowl_urine_ml_d_ = 0.0;
  double bowl_stool_ml_d_ = 0.0;
  double bowl_solid_g_d_ = 0.0;
  double skin_water_ml_d_ = 0.0;
  double hair_water_ml_d_ = 0.0;
  double towel_water_ml_d_ = 0.0;
  double towel_skin_ml_d_ = 0.0;
  double towel_hair_ml_d_ = 0.0;
  double hygiene_initial_total_water_ml_d_ = 0.0;
  bool hygiene_towel_tracking_active_ = false;

  // Per-session urinary & bowel conservation anchors.
  bool urinary_bout_initialized_ = false;
  double urine_bout_start_bladder_ml_d_ = 0.0;
  double urine_bout_prev_voided_ml_d_ = 0.0;
  uint64_t urine_prev_splash_count_ = 0u;
  double stool_session_start_rectal_ml_d_ = 0.0;
  double stool_session_start_bowl_ml_d_ = 0.0;
  double pellet_extrusion_accum_ml_d_ = 0.0;
  uint64_t splash_rng_seq_ = 0u;
};

}  // namespace bs::scene
