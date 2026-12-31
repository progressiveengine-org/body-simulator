// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Clinical Urodynamics, Urinary Voiding Jet Ballistics, Rayleigh-Plateau Stream Breakup,
 * Coanda Skin-Attachment & Uroflowmetry Physics Benchmark Engine (`bs::physics`, C++20/C++23).
 *
 * Strictly models adult human urology and free-jet biomechanics (ages 18-95y) across both
 * `BS_EDITION_FULL=1` and `BS_EDITION_FULL=0` builds:
 *   1. Clinical Urodynamic Detrusor-Sphincter ODE Model (`UrodynamicConfig`, `UrodynamicStepState`):
 *      - International Continence Society (ICS) pressure-flow nomogram mechanics with
 *        parasympathetic muscarinic detrusor activation, bladder length-tension emptying,
 *        optional abdominal Valsalva assist, minimum urethral opening pressure (P_muo),
 *        and Hagen-Poiseuille + Darcy-Weisbach/Bernoulli entrance/bend/prostatic resistance.
 *      - Adult female & male anatomical presets plus configurable bladder outlet obstruction / BPH.
 *      - Live osmolarity-coupled urine density, viscosity, surface tension, and Beer-Lambert
 *        optical tint via `bs::evaluate_biofluid_material(bs::BioFluidKind::Urine, ...)`.
 *   2. Exit Jet Hydrodynamics, Capillary Axis-Switching Ribbon & Rayleigh-Plateau Breakup:
 *      - Live dimensionless numbers (Re, We, Oh, Fr) and coherent parabolic trajectory polyline
 *        (`UrinaryJetNode`) with quadratic air drag and continuity thinning r(s) = r0*sqrt(v0/v(s)).
 *      - Bohr-Rayleigh capillary axis-switching braided oscillations for elliptical meatal exits
 *        (exact cross-section area conservation a(s)*b(s) = r_eq(s)^2).
 *      - Physical Rayleigh-Plateau breakup length L_breakup = C_RP * d0 * (sqrt(We) + 3*We/Re)
 *        spawning volume-conserving falling droplets into `BioFluidSolver`.
 *      - Low-Weber Coanda skin-attachment physics depositing thin film / rivulets onto adjacent
 *        body surface meshes during initiation and terminal slow flow.
 *      - Floor/target impact puddle accumulation and Weber-scaled micro-splash crown droplets.
 *   3. Watertight 3D Stream & Droplet Mesh Extraction (`extract_urinary_stream_mesh`,
 *      `extract_urinary_stream_bone_mesh`) and Cavity Bladder Sync (`sync_bladder_cavity_spec`).
 *   4. Deterministic Multi-Threaded Uroflowmetry Benchmark Suite (`run_uroflowmetry_benchmark`).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/biofluid_cavity_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "core/invariants.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/urinary_posture_biomechanics.h"

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
#include "anatomy/reproductive/female_external_perineal_anatomy.h"
#endif

namespace bs::physics {

/// Canonical BioFluidSolver species ID for adult urine (matches biofluid_catalog offset 100 + 10).
inline constexpr uint32_t kUrinarySpeciesId =
    100u + static_cast<uint32_t>(bs::BioFluidKind::Urine);

/// Voiding body posture presets modulating hydrostatic head, meatus height, direction, and Coanda.
enum class VoidingPosture : uint8_t {
  Standing = 0u,
  Seated = 1u,
  Squatting = 2u,
  Supine = 3u,
};

/// Instantaneous free-jet hydrodynamic flow regime classification.
enum class JetFlowRegime : uint8_t {
  Inactive = 0u,
  CoandaDribble = 1u,
  LaminarCoherent = 2u,
  CapillaryBraided = 3u,
  RayleighBreakup = 4u,
};

/// Complete clinical urodynamic, anatomical, and free-jet simulation configuration.
struct UrodynamicConfig {
  // Patient clinical parameters (strictly adult ages 18..95y).
  bs::BiologicalSex sex = bs::BiologicalSex::Female;
  float age_years = 30.0f;                    // Clamped to [18.0, 95.0]
  float initial_bladder_ml = 350.0f;          // Clamped to [50.0, 600.0] mL
  float bladder_capacity_ml = 500.0f;         // Functional capacity (>= initial_bladder_ml)
  float obstruction_index_01 = 0.0f;          // [0..1] 0=unobstructed, ~0.72=severe BPH obstruction
  float detrusor_contractility_scale = 1.0f;  // [0.35..1.60] detrusor contractility multiplier
  float abdominal_valsalva_cmh2o = 0.0f;      // [0..60] cmH2O voluntary abdominal straining assist
  float urine_osmolarity_mosm_kg = 580.0f;    // Clamped to [80.0, 1200.0] mOsm/kg
  VoidingPosture posture = VoidingPosture::Standing;

  // Anatomical urethral & meatal geometry overrides (<= 0 uses sex/age/obstruction auto-defaults).
  float urethra_length_m = 0.0f;              // Auto: 0.040 m female, 0.190 m male
  float urethra_diameter_m = 0.0f;            // Auto: 0.0060 m female, 0.0062 m male
  float meatus_diameter_m = 0.0f;             // Auto: 0.0042 m female, 0.0040 m male
  float meatus_aspect_ratio = 0.0f;           // Auto: 1.45 female, 1.85 male (elliptical slit >= 1)

  // World-space meatus exit pose and gravity/floor environment (Y-up meters).
  std::array<float, 3> meatus_position_m{0.0f, 0.85f, 0.05f};
  std::array<float, 3> meatus_direction{0.0f, -0.84f, 0.54f};
  std::array<float, 3> meatus_major_axis_hint{0.0f, 1.0f, 0.0f};
  std::array<float, 3> gravity_m_s2{0.0f, -9.81f, 0.0f};
  float floor_y_m = 0.0f;
  float floor_wettability_01 = 0.65f;

  // Free-jet Rayleigh-Plateau breakup, Coanda skin-attachment, and splash parameters.
  float rayleigh_plateau_const = 8.5f;        // C_RP in L_breakup = C_RP * d0 * (sqrt(We) + 3*We/Re)
  float coanda_weber_threshold = 12.0f;       // Exit We below which Coanda skin-attachment engages
  float coanda_geometry_coupling_01 = -1.0f;  // <0 auto from sex/posture; [0..1] skin proximity coupling
  float coanda_patch_radius_m = 0.014f;       // Wetted skin contact patch radius (m)
  bool enable_coanda_attachment = true;
  bool enable_splash_crown = true;
  bool enable_air_drag = true;

  // Geometry extraction and execution controls.
  uint32_t jet_polyline_max_nodes = 48u;
  uint32_t jet_radial_segments = 16u;
  uint32_t thread_count = 0u;                 // 0=auto parallel, 1=deterministic serial, >1=parallel

  // Optional 6-posture ergonomic bathroom & ballistic toilet-target biomechanics.
  bool use_posture_biomechanics = false;
  bool preserve_custom_meatus_pose = false;
  UrinaryPostureControl posture_control{};
};

/// Single sampled centerline node along the coherent airborne elliptical urinary jet.
struct UrinaryJetNode {
  std::array<float, 3> position_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> velocity_m_s{0.0f, 0.0f, 0.0f};
  std::array<float, 3> tangent{0.0f, -1.0f, 0.0f};
  std::array<float, 3> major_axis{1.0f, 0.0f, 0.0f};
  std::array<float, 3> minor_axis{0.0f, 0.0f, 1.0f};
  float arc_length_m = 0.0f;
  float time_of_flight_s = 0.0f;
  float eq_radius_m = 0.002f;          // Continuity-thinned equivalent radius r0 * sqrt(v0 / v)
  float semi_axis_a_m = 0.002f;        // Semi-axis along major_axis (a * b == eq_radius^2)
  float semi_axis_b_m = 0.002f;        // Semi-axis along minor_axis
  float axis_phase_rad = 0.0f;         // Bohr-Rayleigh quadrupolar oscillation phase
  float aspect_ratio = 1.0f;           // max(a, b) / min(a, b) >= 1.0
  float local_weber = 0.0f;
  float breakup_progress_01 = 0.0f;    // arc_length_m / breakup_length_m clamped to [0..1]
};

/// Instantaneous coupled urodynamic, free-jet hydrodynamic, and volume-balance state.
struct UrodynamicStepState {
  float time_s = 0.0f;
  bool voiding_active = false;
  bool voiding_complete = false;

  // Clinical urodynamics (ICS pressure-flow variables).
  float bladder_volume_ml = 0.0f;
  float bladder_fill_01 = 0.0f;
  float total_voided_ml = 0.0f;
  float flow_rate_ml_s = 0.0f;
  float airborne_flow_rate_ml_s = 0.0f;
  float coanda_flow_rate_ml_s = 0.0f;
  float p_det_cmh2o = 0.0f;
  float p_abd_cmh2o = 0.0f;
  float p_ves_cmh2o = 0.0f;
  float p_muo_cmh2o = 0.0f;
  float detrusor_activation_01 = 0.0f;
  float sphincter_open_01 = 0.0f;
  float detrusor_fatigue_01 = 0.0f;
  float urethral_resistance_cmh2o_s2_ml2 = 0.0f;

  // Exit jet hydrodynamics and dimensionless numbers.
  float exit_speed_m_s = 0.0f;
  float exit_diameter_m = 0.0f;
  float reynolds_number = 0.0f;
  float weber_number = 0.0f;
  float ohnesorge_number = 0.0f;
  float froude_number = 0.0f;
  float breakup_length_m = 0.0f;
  float axis_switch_wavelength_m = 0.0f;
  float coherent_length_m = 0.0f;
  bool jet_reached_breakup = false;
  bool jet_hit_floor = false;
  float impact_speed_m_s = 0.0f;
  float impact_weber = 0.0f;
  std::array<float, 3> floor_impact_pos_m{0.0f, 0.0f, 0.0f};
  float coanda_cling_fraction_01 = 0.0f;
  JetFlowRegime regime = JetFlowRegime::Inactive;

  // Exact real-time volume compartments (mL).
  float coherent_column_volume_ml = 0.0f;
  float airborne_droplets_volume_ml = 0.0f;
  float coanda_skin_film_volume_ml = 0.0f;
  float floor_puddle_volume_ml = 0.0f;
  double volume_conservation_error_ml = 0.0;

  // Urine continuum and optical properties evaluated via biofluid_catalog.
  float urine_density_kg_m3 = 1015.0f;
  float urine_viscosity_pa_s = 0.00088f;
  float urine_surface_tension_n_m = 0.066f;
  std::array<float, 3> urine_tint_rgb{0.95f, 0.86f, 0.36f};

  // Live ergonomic posture, seat-rim contact & ballistic toilet-target telemetry.
  UrinaryPostureKind posture_kind = UrinaryPostureKind::DiagnosticWideSquat;
  float rim_contact_force_n = 0.0f;
  float rim_clearance_m = 0.0f;
  float gluteal_flattening_mm = 0.0f;
  float jet_dispersion_half_angle_deg = 2.5f;
  float bowl_miss_distance_mm = 0.0f;
  float splash_radius_mm = 0.0f;
  float skin_wetting_fraction_01 = 0.0f;
  float hit_bowl_rate_01 = 0.0f;
  bool hit_inside_bowl = false;
  std::array<float, 3> ballistic_hit_pos_m{0.0f, 0.0f, 0.0f};
};

/// Single time-series sample recorded during a uroflowmetry curve benchmark.
struct UroflowSample {
  float time_s = 0.0f;
  float flow_rate_ml_s = 0.0f;
  float p_det_cmh2o = 0.0f;
  float p_ves_cmh2o = 0.0f;
  float bladder_volume_ml = 0.0f;
  float weber_number = 0.0f;
  float breakup_length_m = 0.0f;
  float coanda_cling_fraction_01 = 0.0f;
};

/// Structured clinical uroflowmetry and free-jet physics benchmark summary report.
struct UroflowBenchmarkReport {
  float q_max_ml_s = 0.0f;
  float q_avg_ml_s = 0.0f;
  float time_to_qmax_s = 0.0f;
  float voiding_time_s = 0.0f;
  float total_voided_ml = 0.0f;
  float post_void_residual_ml = 0.0f;
  float peak_p_det_cmh2o = 0.0f;
  float p_det_at_qmax_cmh2o = 0.0f;
  float booi_cmh2o = 0.0f;  // ICS Bladder Outlet Obstruction Index: P_det@Qmax - 2 * Qmax

  float peak_reynolds = 0.0f;
  float peak_weber = 0.0f;
  float peak_jet_speed_m_s = 0.0f;
  float min_breakup_length_m = 0.0f;
  float peak_breakup_length_m = 0.0f;
  float peak_axis_switch_wavelength_m = 0.0f;

  float coanda_skin_volume_ml = 0.0f;
  float peak_qmax_ballistic_fraction_01 = 0.0f;
  float puddle_volume_ml = 0.0f;
  float in_flight_volume_ml = 0.0f;
  uint64_t breakup_droplets_spawned = 0u;
  uint64_t splash_droplets_spawned = 0u;
  double volume_conservation_error_ml = 0.0;
  double wall_time_ms = 0.0;
  uint32_t steps_executed = 0u;
  bool completed = false;

  std::vector<UroflowSample> curve;
};

/// Clinical preset factory helpers (strictly adult ages 18..95y).
[[nodiscard]] UrodynamicConfig make_healthy_female_urodynamic_config(
    float age_years = 28.0f,
    float initial_bladder_ml = 350.0f,
    VoidingPosture posture = VoidingPosture::Standing) noexcept;

[[nodiscard]] UrodynamicConfig make_healthy_male_urodynamic_config(
    float age_years = 30.0f,
    float initial_bladder_ml = 350.0f,
    VoidingPosture posture = VoidingPosture::Standing) noexcept;

[[nodiscard]] UrodynamicConfig make_bph_elderly_male_urodynamic_config(
    float age_years = 75.0f,
    float obstruction_index_01 = 0.72f,
    float initial_bladder_ml = 350.0f,
    VoidingPosture posture = VoidingPosture::Standing) noexcept;

/// Builds a calibrated adult config coupled to any of the 6 ergonomic bathroom/urodynamic postures.
[[nodiscard]] UrodynamicConfig make_posture_urodynamic_config(
    const UrinaryPostureControl& posture_ctrl,
    float initial_bladder_ml = 350.0f) noexcept;

/// Maps a 6-posture `UrinaryPostureKind` to its legacy `VoidingPosture` category.
[[nodiscard]] inline VoidingPosture urinary_posture_to_voiding_posture(UrinaryPostureKind kind) noexcept {
  if (kind == UrinaryPostureKind::SeatedToiletContact || kind == UrinaryPostureKind::SeatedToiletHover) {
    return VoidingPosture::Seated;
  }
  return (kind == UrinaryPostureKind::StandingForwardAimed) ? VoidingPosture::Standing : VoidingPosture::Squatting;
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// Optional FULL-edition helper aligning meatus pose & Coanda anchor to female perineal landmarks.
void apply_female_perineal_landmarks(
    UrodynamicConfig& cfg,
    const bs::anatomy::PerinealFluidLandmarks& landmarks,
    float floor_y_m = 0.0f) noexcept;

/// FULL-edition helper coupling perineal landmarks + labial-tension/pelvic-tilt steering to config.
[[nodiscard]] PerinealPostureFsiBridgeState apply_posture_perineal_fsi_steering(
    UrodynamicConfig& cfg,
    const UrinaryPostureControl& posture_ctrl,
    const bs::anatomy::PerinealFluidLandmarks& landmarks,
    float live_labial_aperture_mm = 7.5f) noexcept;
#else
/// Clean zero-geometry CENSORED stub (BS_EDITION_FULL == 0).
[[nodiscard]] PerinealPostureFsiBridgeState apply_posture_perineal_fsi_steering(
    UrodynamicConfig& cfg,
    const UrinaryPostureControl& posture_ctrl,
    float live_labial_aperture_mm = 7.5f) noexcept;
#endif

/// Converts an extracted `BioFluidRenderMesh` into a scene-ready `ProceduralBoneMesh`.
[[nodiscard]] bs::anatomy::ProceduralBoneMesh urinary_render_mesh_to_bone_mesh(
    const BioFluidRenderMesh& render_mesh,
    const bs::BioFluidMaterialProps& urine_mat,
    const std::string& part_name = "BioFluid_UrinaryStream");

/// Clinical Urodynamics, Free-Jet Ballistics, Rayleigh-Plateau Breakup & Coanda Skin Engine.
class UrinaryFlowEngine {
 public:
  explicit UrinaryFlowEngine(const UrodynamicConfig& config = {});

  /// Resets the engine with a new configuration (preserves nothing from previous run).
  void reset(const UrodynamicConfig& config);
  /// Resets voiding fluid state while keeping current configuration and registered skin surfaces.
  void reset();

  /// Sets worker thread count (0=auto parallel, 1=deterministic serial, >1=parallel).
  void set_thread_count(uint32_t threads) noexcept;
  [[nodiscard]] uint32_t thread_count() const noexcept { return config_.thread_count; }

  /// Starts or stops voluntary voiding command.
  void start_voiding() noexcept;
  void stop_voiding() noexcept;

  /// Dynamically updates abdominal Valsalva assist, meatus exit pose, urine osmolarity, or posture.
  void set_abdominal_valsalva(float p_abd_cmh2o) noexcept;
  void set_meatus_pose(
      const std::array<float, 3>& position_m,
      const std::array<float, 3>& direction) noexcept;
  void set_urine_osmolarity(float osmolarity_mosm_kg) noexcept;
  void set_urinary_posture(const UrinaryPostureControl& posture_ctrl) noexcept;

  /// Registers an adjacent anatomical skin surface mesh for Coanda attachment and rivulet flow.
  size_t add_adjacent_skin_surface(
      BioFluidSurfaceMesh mesh,
      const std::array<float, 3>& coanda_anchor_m,
      float patch_radius_m = 0.014f);

  /// Binds Coanda skin attachment to a surface already registered in `solver()`.
  void bind_coanda_surface(
      uint32_t surface_id,
      const std::array<float, 3>& coanda_anchor_m,
      float patch_radius_m = 0.014f) noexcept;

  /// Synchronizes current drained bladder fill fraction and urine osmolarity with `CavityFluidSpec`.
  void sync_bladder_cavity_spec(bs::anatomy::CavityFluidSpec& spec) const noexcept;

  /// Advances coupled urodynamics, jet trajectory, Rayleigh-Plateau breakup, Coanda film & PBF.
  UrodynamicStepState step(float dt_s);

  /// Runs a complete clinical uroflowmetry benchmark until voiding completes and droplets settle.
  [[nodiscard]] UroflowBenchmarkReport run_uroflowmetry_benchmark(
      float dt_s = 0.02f,
      float max_duration_s = 120.0f,
      float settle_after_stop_s = 1.5f);

  /// Extracts a smooth watertight 3D mesh for the braided coherent jet joined with PBF droplets,
  /// skin rivulets, and expanding floor puddles.
  [[nodiscard]] BioFluidRenderMesh extract_urinary_stream_mesh() const;

  /// Extracts the unified stream + droplets + puddle geometry as a `ProceduralBoneMesh`.
  [[nodiscard]] bs::anatomy::ProceduralBoneMesh extract_urinary_stream_bone_mesh(
      const std::string& part_name = "BioFluid_UrinaryStream") const;

  [[nodiscard]] const UrodynamicStepState& state() const noexcept { return state_; }
  [[nodiscard]] const std::vector<UrinaryJetNode>& jet_nodes() const noexcept { return jet_nodes_; }
  [[nodiscard]] const bs::BioFluidMaterialProps& urine_material() const noexcept { return urine_mat_; }
  [[nodiscard]] const UrodynamicConfig& config() const noexcept { return config_; }
  [[nodiscard]] BioFluidSolver& solver() noexcept { return solver_; }
  [[nodiscard]] const BioFluidSolver& solver() const noexcept { return solver_; }
  [[nodiscard]] uint64_t breakup_droplets_spawned() const noexcept { return breakup_droplets_spawned_; }
  [[nodiscard]] uint64_t splash_droplets_spawned() const noexcept { return splash_droplets_spawned_; }
  [[nodiscard]] double coanda_skin_deposited_ml() const noexcept { return coanda_deposited_m3_ * 1.0e6; }
  [[nodiscard]] const UrinaryPostureSolution& posture_solution() const noexcept { return posture_sol_; }
  [[nodiscard]] const SeatRimContactState& seat_rim_contact() const noexcept { return posture_sol_.seat_contact; }
  [[nodiscard]] const BallisticTargetTelemetry& ballistic_telemetry() const noexcept { return live_ballistic_; }

 private:
  struct EffectiveAnatomy {
    float age_years = 30.0f;
    float age_frac = 0.0f;
    float obstruction_01 = 0.0f;
    float urethra_length_m = 0.040f;
    float urethra_diameter_m = 0.0060f;
    float meatus_diameter_m = 0.0042f;
    float meatus_aspect_ratio = 1.45f;
    float prostatic_length_m = 0.0f;
    float prostatic_diameter_m = 0.0060f;
    float detrusor_peak_scale_cmh2o = 49.0f;
    float p_muo_base_cmh2o = 6.0f;
    float minor_loss_k = 0.45f;
    float exit_loss_k = 1.15f;
    float prostatic_loss_k = 0.0f;
    float coanda_coupling_01 = 0.85f;
  };

  struct ImpactTransfer {
    std::array<float, 3> impact_pos_m{0.0f, 0.0f, 0.0f};
    std::array<float, 3> end_pos_m{0.0f, 0.0f, 0.0f};
    std::array<float, 3> end_vel_m_s{0.0f, -1.0f, 0.0f};
    float end_eq_radius_m = 0.0015f;
    float coherent_flight_s = 0.0f;
    float total_flight_to_floor_s = 0.0f;
    float coherent_length_m = 0.0f;
    float impact_speed_m_s = 0.0f;
    float impact_weber = 0.0f;
    bool reached_breakup = false;
    bool hit_floor = false;
  };

  void sanitize_and_calibrate();
  void refresh_urine_material_and_rheology();
  void reset_internal_dynamics();
  float solve_urethral_flow_m3_s(
      float delta_p_pa,
      float sphincter_open_01,
      float& out_res_cmh2o_s2_ml2) const noexcept;
  ImpactTransfer trace_coherent_jet(
      float flow_jet_m3_s,
      float exit_speed_m_s,
      float exit_diam_m,
      float breakup_len_m);
  void emit_breakup_and_splash(
      double out_vol_m3,
      const ImpactTransfer& xfer,
      float exit_speed_m_s);
  void flush_pending_accumulators(const ImpactTransfer& xfer);
  void sync_posture_state_telemetry() noexcept;
  void update_conservation_telemetry();

  template <typename RangeFn>
  void run_parallel_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 8u) const;

  UrodynamicConfig config_{};
  EffectiveAnatomy anat_{};
  bs::BioFluidMaterialProps urine_mat_{};
  BioFluidSolver solver_{};

  // Internal ODE & exact double-precision mass-balance state.
  double sim_time_s_ = 0.0;
  double initial_bladder_m3_ = 350.0e-6;
  double bladder_volume_m3_ = 350.0e-6;
  double total_voided_m3_ = 0.0;
  double coherent_column_m3_ = 0.0;
  double breakup_accum_m3_ = 0.0;
  double splash_accum_m3_ = 0.0;
  double coanda_deposited_m3_ = 0.0;
  double dispatched_to_solver_m3_ = 0.0;

  bool voiding_command_ = false;
  bool voiding_complete_ = false;
  float neural_drive_01_ = 0.0f;
  float detrusor_act_01_ = 0.0f;
  float sphincter_open_01_ = 0.0f;
  float detrusor_fatigue_01_ = 0.0f;
  float low_flow_timer_s_ = 0.0f;
  float voiding_elapsed_s_ = 0.0f;
  bool ever_exceeded_flow_ = false;

  // Adjacent skin surface binding for Coanda film attachment.
  bool has_coanda_surface_ = false;
  uint32_t coanda_surface_id_ = 0u;
  std::array<float, 3> coanda_anchor_m_{0.0f, 0.84f, 0.045f};
  float coanda_patch_radius_m_ = 0.014f;

  // Deterministic droplet / splash counters.
  uint64_t breakup_droplets_spawned_ = 0u;
  uint64_t splash_droplets_spawned_ = 0u;
  uint64_t rng_seq_ = 0u;

  std::vector<UrinaryJetNode> jet_nodes_;
  UrodynamicStepState state_{};
  UrinaryPostureSolution posture_sol_{};
  BallisticTargetTelemetry live_ballistic_{};
};

/// Standalone helper running a complete uroflowmetry benchmark for a given `UrodynamicConfig`.
[[nodiscard]] UroflowBenchmarkReport run_uroflowmetry_benchmark(
    const UrodynamicConfig& config,
    float dt_s = 0.02f,
    float max_duration_s = 120.0f,
    float settle_after_stop_s = 1.5f);

}  // namespace bs::physics
