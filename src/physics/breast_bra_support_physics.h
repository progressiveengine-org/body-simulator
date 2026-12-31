// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Coupled 2-Way Dynamic Breast Soft-Tissue & Elastic Bra Support, Putting-On/Unclasping
 * & Locomotion Bounce Physics Engine (`bs::physics`, C++20/C++23).
 *
 * Universal adult biomechanics module (ages 18..95, strictly 1:1 SI physical units) that
 * compiles and executes identically in both `BS_EDITION_FULL=1` and `BS_EDITION_FULL=0`:
 *
 *   1. Independent Bilateral Breast Viscoelastic Dynamics (`BreastTissueSpec`, `BreastDynamicState`):
 *      - Left (+X) and Right (-X) breasts simulated independently (supporting natural asymmetry,
 *        single-strap slippage, and unilateral arm elevation).
 *      - Mass per breast (0.18..1.60 kg from cup volume at 940 kg/m^3), nonlinear J-curve
 *        Cooper's suspensory ligaments + dermal skin envelope with age-dependent collagen/elastin
 *        laxity (22y -> 95y matching clinical ptosis grades).
 *      - 3-DOF damped viscoelastic equations of motion (Y vertical, X medio-lateral, Z antero-posterior)
 *        plus coupled pendular pitch/roll tilt driven by local torso gravity vector (standing, supine,
 *        leaning forward, inverted vertical split) and torso linear/angular accelerations.
 *
 *   2. Physically Grounded Bra & Swimsuit Support Architectures (`BraSupportPreset`, `BraMechanicsSpec`):
 *      - `BareUnsupported`, `SoftBralette`, `EverydayUnderwireBra` (~80% underband/underwire cradle
 *        vs ~20% shoulder strap vertical load split), `CompressionSportsBra` (high-modulus 4-way
 *        elastane compression), `WhiteOnePieceSwimsuit`, and `BikiniTriangleTop`.
 *      - Individual clasp, cup enclosure, and left/right shoulder strap attachments.
 *
 *   3. Dynamic Putting-On & Unclasping Transitions (`BraWearStage`):
 *      - `Bare` -> `WrappingBand` (0..30%) -> `SlidingStrapsAndScooping` (30..100%) -> `FullySupported`.
 *      - `begin_unclasp_and_remove()`: releases band/cup support so breasts physically drop under
 *        gravity with damped viscoelastic settle oscillation while ribcage/strap skin indentations
 *        rebound smoothly (tau ~ 15..120 s).
 *
 *   4. 2-Way Force Coupling & Parallel C2 Diffeomorphic 3D Mesh Applicator:
 *      - Computes per-side reaction forces (`underband_tension_n`, `left_strap_tension_n`,
 *        `right_strap_tension_n`, `cup_normal_lift_n`, `anterior_compression_kpa`,
 *        `rib_band_indent_mm`, `shoulder_strap_indent_mm`).
 *      - Parallelized (`bs::parallel_for_range`) C2 diffeomorphic mesh deformation synchronized
 *        across body skin, subcutaneous adipose, mammary parenchyma, and bra/swimsuit cup meshes
 *        with guaranteed zero breast-through-bra clipping and bit-exact 1T/8T parity.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::physics {

// ============================================================================
// 1. Enumerations & Name Helpers
// ============================================================================

/// Anatomical breast side in torso local coordinates (+X = Left, -X = Right).
enum class BreastSide : uint8_t {
  Left = 0u,
  Right = 1u,
};

/// Physically calibrated bra, bralette, and swimsuit support architectures.
enum class BraSupportPreset : uint8_t {
  BareUnsupported = 0u,
  SoftBralette = 1u,
  EverydayUnderwireBra = 2u,
  CompressionSportsBra = 3u,
  WhiteOnePieceSwimsuit = 4u,
  BikiniTriangleTop = 5u,
};

/// Dynamic wearing / putting-on / unclasping lifecycle stage.
enum class BraWearStage : uint8_t {
  Bare = 0u,
  WrappingBand = 1u,              // Put-on [0.00, 0.30): band wraps & clasps around inframammary ribs
  SlidingStrapsAndScooping = 2u,  // Put-on [0.30, 1.00): straps slide on & cups lift/gather tissue
  FullySupported = 3u,            // Put-on 1.00: full band, strap, and cup support engaged
  UnclaspingAndReleasing = 4u,    // Release: clasp opens, cups drop away, gravity bounce & indent rebound
};

/// Human-readable ASCII name for `BraSupportPreset`.
[[nodiscard]] const char* bra_support_preset_name(BraSupportPreset preset) noexcept;

/// Human-readable ASCII name for `BraWearStage`.
[[nodiscard]] const char* bra_wear_stage_name(BraWearStage stage) noexcept;

// ============================================================================
// 2. Anatomical Tissue & Garment Mechanics Specifications
// ============================================================================

/// Single-breast anatomical and material specification (strictly adult ages 18..95, SI units).
struct BreastTissueSpec {
  float cup_volume_ml = 360.0f;         // Mammary volume per breast (190..1700 ml; ~360 ml = 34C)
  float density_kg_m3 = 940.0f;         // Fibroglandular + adipose composite density (kg/m^3)
  float age_years = 22.0f;              // Adult chronological age clamped to [18.0, 95.0]
  float elastin_factor = 1.0f;          // ECM elastin recoil multiplier [0.35, 1.50]
  float collagen_factor = 1.0f;         // ECM collagen-I tensile stiffness multiplier [0.35, 1.50]
  float parity_count = 0.0f;            // Adult parity count [0.0, 8.0] modulating ligament laxity
  float ptosis_bias = 0.0f;             // Regnault ptosis grade shift [-0.50, +1.50]
  float upper_pole_bias = 0.0f;         // [-1.0, +1.0] teardrop vs fuller upper pole contour
  float body_fat_fraction = 0.22f;      // Systemic adipose fraction [0.08, 0.50]
  bool is_female_anatomy = true;        // Scales mammary mass/displacement smoothly for adult sex
};

/// Independent bilateral specification allowing natural L/R asymmetry.
struct BilateralBreastSpec {
  BreastTissueSpec left{};
  BreastTissueSpec right{};
};

/// Derives a physically calibrated `BilateralBreastSpec` from `BodyGenome`.
/// If `cup_volume_ml_override > 0`, uses that baseline volume (ml) per side before optional
/// `lr_asymmetry_ratio` (positive = Left larger, e.g. +0.04 = +4% Left / -4% Right).
[[nodiscard]] BilateralBreastSpec make_bilateral_breast_spec_from_genome(
    const BodyGenome& genome,
    float cup_volume_ml_override = -1.0f,
    float lr_asymmetry_ratio = 0.0f) noexcept;

/// Physical structural parameters of a bra or swimsuit support architecture (SI units).
struct BraMechanicsSpec {
  BraSupportPreset preset = BraSupportPreset::BareUnsupported;

  // Vertical support stiffness & damping (reference 0.34 kg breast; scaled sublinearly by mass)
  float vertical_stiffness_n_m = 0.0f;        // Combined cradle + strap vertical stiffness (N/m)
  float vertical_damping_n_s_m = 0.0f;        // Combined vertical fabric/elastic damping (N*s/m)
  float upper_rebound_stiffness_n_m = 0.0f;   // Upper-cup encapsulation rebound restraint (N/m)
  float upper_rebound_damping_n_s_m = 0.0f;   // Upper-cup rebound velocity damping (N*s/m)

  // Medio-lateral & antero-posterior encapsulation/compression stiffness & damping
  float lateral_stiffness_n_m = 0.0f;         // Lateral containment stiffness (N/m)
  float lateral_damping_n_s_m = 0.0f;         // Lateral damping (N*s/m)
  float ap_stiffness_n_m = 0.0f;              // Anterior-posterior panel stiffness (N/m)
  float ap_damping_n_s_m = 0.0f;              // Anterior-posterior damping (N*s/m)

  // Load split between inframammary underband/underwire cradle and shoulder straps (sum = 1)
  float underband_load_share_01 = 0.0f;       // e.g. 0.80 for EverydayUnderwireBra
  float strap_load_share_01 = 0.0f;           // e.g. 0.20 for EverydayUnderwireBra

  // Target supported geometry relative to 0-G unloaded neutral breast centroid
  float target_lift_y_m = 0.0f;               // Supported equilibrium elevation target (m)
  float target_medial_shift_m = 0.0f;         // Gentle inward cleavage gathering per side (m)
  float target_ap_compression_frac = 0.0f;    // Inward projection flattening fraction [0..0.30]
  float lower_pole_rounding_01 = 0.0f;        // Underwire/cup lower-pole rounding factor [0..1]
  float posture_constraint_gain = 0.0f;       // Extra enclosure lock under supine/lean/inverted [0..1]

  // Underband and shoulder strap geometry for Laplace contact pressure & skin indentation
  float underband_preload_n = 0.0f;           // Snug circumferential elastic band preload (N)
  float underband_width_m = 0.028f;           // Ribcage underband height/width (m)
  float strap_width_m = 0.015f;               // Shoulder strap width (m)
  float strap_preload_n = 0.0f;               // Minimal resting shoulder strap tension (N)
  float band_indent_gain = 1.0f;              // Relative ribcage elastic indentation gain
  float strap_indent_gain = 1.0f;             // Relative shoulder strap indentation gain
  bool has_underwire = false;
};

/// Returns the physically calibrated `BraMechanicsSpec` for a `BraSupportPreset`.
[[nodiscard]] BraMechanicsSpec make_bra_mechanics_spec(BraSupportPreset preset) noexcept;

/// Live attachment state for individual clasp, cups, and left/right shoulder straps.
struct BraAttachmentState {
  float band_clasped_01 = 0.0f;            // [0..1] rear/front band clasp engagement
  float left_strap_on_01 = 0.0f;           // [0..1] left shoulder strap engagement
  float right_strap_on_01 = 0.0f;          // [0..1] right shoulder strap engagement
  float cup_enclosure_01 = 0.0f;           // [0..1] bilateral cup scooping & enclosure
  float band_tightness_scale = 1.0f;       // [0.5..1.5] hook notch / tie tightness multiplier
  float left_strap_tightness_scale = 1.0f; // [0.5..1.5] left strap adjuster multiplier
  float right_strap_tightness_scale = 1.0f;// [0.5..1.5] right strap adjuster multiplier
};

// ============================================================================
// 3. Kinematics Input, Solver Config, Live State & 2-Way Force Summary
// ============================================================================

/// Instantaneous torso posture & locomotion kinematics expressed in torso local frame.
/// Coordinate convention: +X = anatomical Left, +Y = Superior (Up), +Z = Anterior (Forward).
struct TorsoMotionInput {
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};             // Unit gravity direction in torso frame
  float gravity_mag_m_s2 = 9.81f;                                  // Gravitational acceleration (m/s^2)
  std::array<float, 3> torso_linear_accel_m_s2{0.0f, 0.0f, 0.0f};  // Torso linear acceleration (m/s^2)
  std::array<float, 3> torso_angular_vel_rad_s{0.0f, 0.0f, 0.0f};  // Torso angular velocity (rad/s)
  std::array<float, 3> torso_angular_accel_rad_s2{0.0f, 0.0f, 0.0f}; // Torso angular accel (rad/s^2)
  float left_shoulder_elev_deg = 0.0f;                             // [0..180 deg] left arm elevation
  float right_shoulder_elev_deg = 0.0f;                            // [0..180 deg] right arm elevation
};

/// Numerical integration and transition timing configuration for `BreastBraSupportSolver`.
struct BreastBraSolverConfig {
  float max_substep_dt_s = 1.0f / 480.0f;  // Internal symplectic substep cap (s)
  float put_on_duration_s = 2.4f;          // Default duration of Bare -> FullySupported sequence (s)
  float unclasp_duration_s = 0.45f;        // Default duration of clasp release & slide-off (s)
  bool enable_pendular_tilt = true;        // Simulate coupled sagittal pitch & coronal roll tilt
  bool enable_skin_indent_memory = true;   // Model viscoelastic dermal creep & slow rebound (tau ~ 15..120 s)
};

/// Live 3-DOF viscoelastic state and per-side reaction telemetry for one breast.
struct BreastDynamicState {
  BreastSide side = BreastSide::Left;

  // Derived anatomical parameters (SI)
  float mass_kg = 0.3384f;
  float radius_m = 0.068f;
  float projection_m = 0.056f;
  float age_laxity_01 = 0.0f;

  // 3-DOF displacement & velocity relative to 0-G unloaded neutral rest (torso local frame, m & m/s)
  std::array<float, 3> disp_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> vel_m_s{0.0f, 0.0f, 0.0f};
  std::array<float, 3> accel_m_s2{0.0f, 0.0f, 0.0f};

  // Precomputed bare standing equilibrium (m) and delta from bare standing (for bare-sculpted meshes)
  std::array<float, 3> bare_standing_eq_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> delta_from_bare_standing_m{0.0f, 0.0f, 0.0f};

  // Coupled pendular tilt (radians & rad/s)
  float pitch_rad = 0.0f;           // + = tilted superiorly, - = ptotic downward tilt
  float pitch_vel_rad_s = 0.0f;
  float roll_rad = 0.0f;            // + = pointed laterally outward, - = medialized toward sternum
  float roll_vel_rad_s = 0.0f;

  // Live contour & support deformations
  float compression_ap_m = 0.0f;           // Positive inward anterior-posterior flattening (m)
  float compression_ap_fraction_01 = 0.0f; // compression_ap_m / projection_m
  float lower_pole_rounding_01 = 0.0f;     // Cup/underwire lower-pole rounding [0..1]
  float medial_shift_from_bare_m = 0.0f;   // Positive when gathered medially toward sternum (m)

  // Live per-side forces & skin impressions (SI + mm/kPa)
  float cooper_ligament_tension_n = 0.0f;  // Internal Cooper's ligament + dermal envelope load (N)
  float cup_normal_lift_n = 0.0f;          // Total upward vertical support delivered by bra cup/strap (N)
  float underband_vertical_load_n = 0.0f;  // Vertical load carried by underband/underwire cradle (N)
  float strap_vertical_load_n = 0.0f;      // Vertical load carried by this side's shoulder strap (N)
  float strap_tension_n = 0.0f;            // Live shoulder strap tensile force (N)
  float anterior_compression_kpa = 0.0f;   // Anterior compression contact pressure (kPa)
  float shoulder_strap_indent_mm = 0.0f;   // Live elastic + viscoelastic shoulder strap impression (mm)
};

/// Coupled 2-way bilateral reaction forces and skin contact indentations.
struct BreastBraForceSummary {
  float underband_tension_n = 0.0f;           // Live circumferential underband tension around ribs (N)
  float left_strap_tension_n = 0.0f;          // Live left shoulder strap tension (N)
  float right_strap_tension_n = 0.0f;         // Live right shoulder strap tension (N)
  float cup_normal_lift_n = 0.0f;             // Total bilateral upward cup normal lift force (N)
  float left_cup_normal_lift_n = 0.0f;        // Left breast cup normal lift force (N)
  float right_cup_normal_lift_n = 0.0f;       // Right breast cup normal lift force (N)
  float anterior_compression_kpa = 0.0f;      // Mean bilateral anterior compression pressure (kPa)
  float rib_band_indent_mm = 0.0f;            // Live inframammary ribcage band skin indentation (mm)
  float shoulder_strap_indent_mm = 0.0f;      // Mean bilateral shoulder strap skin indentation (mm)
  float left_shoulder_strap_indent_mm = 0.0f; // Live left shoulder strap skin indentation (mm)
  float right_shoulder_strap_indent_mm = 0.0f;// Live right shoulder strap skin indentation (mm)
  float underband_vertical_load_n = 0.0f;     // Total vertical breast load borne by underband + wire (N)
  float straps_vertical_load_n = 0.0f;        // Total vertical breast load borne by shoulder straps (N)
  float underband_load_share_01 = 0.0f;       // Fraction of vertical bra support carried by underband
  float straps_load_share_01 = 0.0f;          // Fraction of vertical bra support carried by straps
  float total_breast_weight_n = 0.0f;         // Combined L+R gravitational weight (N)
  float total_cooper_load_n = 0.0f;           // Combined L+R internal Cooper's ligament load (N)
  float skin_rebound_tau_s = 35.0f;           // Effective viscoelastic dermal rebound time constant (s)
};

/// Immutable full-state snapshot exported for mesh deformation, logging, or replay.
struct BreastBraSupportSnapshot {
  BraWearStage wear_stage = BraWearStage::Bare;
  BraSupportPreset active_preset = BraSupportPreset::BareUnsupported;
  float wear_progress_01 = 0.0f;
  float sim_time_s = 0.0f;
  BraAttachmentState attachment{};
  BreastDynamicState left{};
  BreastDynamicState right{};
  BreastBraForceSummary forces{};
};

// ============================================================================
// 4. Coupled 2-Way Breast-Bra Biomechanics Solver
// ============================================================================

/// Stateful 2-way coupled viscoelastic breast soft-tissue & elastic bra support solver.
class BreastBraSupportSolver {
 public:
  explicit BreastBraSupportSolver(
      const BilateralBreastSpec& tissue_spec = {},
      const BreastBraSolverConfig& config = {});

  explicit BreastBraSupportSolver(
      const BodyGenome& genome,
      const BreastBraSolverConfig& config = {},
      float cup_volume_ml_override = -1.0f);

  void set_config(const BreastBraSolverConfig& config) noexcept { config_ = config; }
  [[nodiscard]] const BreastBraSolverConfig& config() const noexcept { return config_; }

  /// Reconfigures bilateral breast tissue specs and recomputes bare standing equilibrium.
  void configure_tissue(const BilateralBreastSpec& tissue_spec, bool reset_to_bare_standing = true) noexcept;

  /// Reconfigures bilateral breast tissue directly from `BodyGenome`.
  void configure_from_genome(
      const BodyGenome& genome,
      float cup_volume_ml_override = -1.0f,
      bool reset_to_bare_standing = true) noexcept;

  /// Selects a bra/swimsuit support preset. If `wear_immediately` is true (and preset != BareUnsupported),
  /// snaps attachment state to `FullySupported` and initializes steady skin contact memory.
  void set_bra_preset(BraSupportPreset preset, bool wear_immediately = false) noexcept;

  /// Overrides active bra mechanical parameters directly with a custom `BraMechanicsSpec`.
  void set_bra_mechanics_override(const BraMechanicsSpec& spec, bool wear_immediately = false) noexcept;

  /// Starts a smooth dynamic putting-on sequence (`Bare` -> `WrappingBand` ->
  /// `SlidingStrapsAndScooping` -> `FullySupported`) for `preset`.
  void begin_put_on(BraSupportPreset preset, float duration_s = -1.0f) noexcept;

  /// Starts dynamic unclasping & release (`UnclaspingAndReleasing` -> `Bare`), dropping band & cup
  /// support so breasts physically fall with damped viscoelastic bounce while indentations rebound.
  void begin_unclasp_and_remove(float duration_s = -1.0f) noexcept;

  /// Manually sets individual clasp/strap/cup engagement values (e.g. slipping just the left strap off).
  void set_attachment_state(const BraAttachmentState& attachment) noexcept;
  void set_band_clasped(float clasped_01) noexcept;
  void set_left_strap_on(float on_01) noexcept;
  void set_right_strap_on(float on_01) noexcept;
  void set_cup_enclosure(float enclosure_01) noexcept;

  /// Advances coupled breast-bra dynamics, wear transitions, and viscoelastic skin rebound by `dt_s`.
  void step(float dt_s, const TorsoMotionInput& motion = {}) noexcept;

  /// Integrates forward under constant `motion` until kinetic energy settles or `max_time_s` elapses.
  void settle_to_equilibrium(
      const TorsoMotionInput& motion = {},
      float max_time_s = 3.0f,
      float dt_s = 1.0f / 120.0f) noexcept;

  // Read-only state accessors
  [[nodiscard]] BraWearStage wear_stage() const noexcept { return wear_stage_; }
  [[nodiscard]] BraSupportPreset active_preset() const noexcept { return bra_spec_.preset; }
  [[nodiscard]] const BraMechanicsSpec& bra_mechanics() const noexcept { return bra_spec_; }
  [[nodiscard]] const BilateralBreastSpec& tissue_spec() const noexcept { return tissue_spec_; }
  [[nodiscard]] const BraAttachmentState& attachment() const noexcept { return attachment_; }
  [[nodiscard]] float wear_progress_01() const noexcept { return wear_progress_01_; }
  [[nodiscard]] float sim_time_s() const noexcept { return sim_time_s_; }

  [[nodiscard]] const BreastDynamicState& breast(BreastSide side) const noexcept {
    return (side == BreastSide::Left) ? side_state_[0] : side_state_[1];
  }
  [[nodiscard]] const BreastDynamicState& left() const noexcept { return side_state_[0]; }
  [[nodiscard]] const BreastDynamicState& right() const noexcept { return side_state_[1]; }
  [[nodiscard]] const BreastBraForceSummary& forces() const noexcept { return forces_; }
  [[nodiscard]] BreastBraSupportSnapshot snapshot() const noexcept;

 private:
  struct ResolvedBreastParams {
    float mass_kg = 0.3384f;
    float radius_m = 0.068f;
    float projection_m = 0.056f;
    float pendulum_arm_m = 0.042f;
    float contact_area_m2 = 0.0075f;
    float laxity_01 = 0.0f;
    float mass_scale = 1.0f;
    float vol_scale = 1.0f;
    float ky_down = 86.0f;
    float ky_up = 120.0f;
    float dy_toe = 0.032f;
    float dy_up_toe = 0.028f;
    float kx = 74.0f;
    float dx_toe = 0.028f;
    float kz_ant = 82.0f;
    float kz_post = 92.0f;
    float dz_toe = 0.030f;
    float dz_post_toe = 0.024f;
    float cy_tissue = 4.4f;
    float cx_tissue = 3.8f;
    float cz_tissue = 4.0f;
    float skin_rebound_tau_s = 25.0f;
    float tissue_softness = 1.0f;
    bool active = true;
  };

  struct SideForcesInternal {
    std::array<float, 3> total_force_n{0.0f, 0.0f, 0.0f};
    float cooper_tension_n = 0.0f;
    float cup_normal_lift_n = 0.0f;
    float underband_vert_n = 0.0f;
    float strap_vert_n = 0.0f;
    float strap_tension_n = 0.0f;
    float anterior_comp_n = 0.0f;
    float anterior_comp_kpa = 0.0f;
    float target_comp_ap_m = 0.0f;
    float lower_pole_rounding_01 = 0.0f;
    float target_pitch_rad = 0.0f;
    float target_roll_rad = 0.0f;
  };

  void rebuild_resolved_params() noexcept;
  [[nodiscard]] std::array<float, 3> compute_bare_standing_equilibrium(size_t si) const noexcept;
  [[nodiscard]] SideForcesInternal evaluate_side_forces(
      size_t si,
      const std::array<float, 3>& disp,
      const std::array<float, 3>& vel,
      const TorsoMotionInput& motion,
      const std::array<float, 3>& g_unit) const noexcept;
  void update_wear_transition(float dt_s) noexcept;
  void update_skin_indentations(
      float dt_s,
      float band_pressure_kpa,
      float left_strap_pressure_kpa,
      float right_strap_pressure_kpa) noexcept;
  void refresh_derived_outputs(
      const SideForcesInternal& fl,
      const SideForcesInternal& fr) noexcept;

  BilateralBreastSpec tissue_spec_{};
  BreastBraSolverConfig config_{};
  BraMechanicsSpec bra_spec_{};
  BraAttachmentState attachment_{};

  BraWearStage wear_stage_ = BraWearStage::Bare;
  float wear_progress_01_ = 0.0f;
  float transition_duration_s_ = 2.4f;
  float unclasp_elapsed_s_ = 0.0f;
  float sim_time_s_ = 0.0f;

  std::array<ResolvedBreastParams, 2> params_{};
  std::array<BreastDynamicState, 2> side_state_{};
  BreastBraForceSummary forces_{};

  // Viscoelastic dermal indentation state (fast elastic + slow dermal creep memory)
  float band_indent_elastic_mm_ = 0.0f;
  float band_indent_creep_mm_ = 0.0f;
  std::array<float, 2> strap_indent_elastic_mm_{0.0f, 0.0f};
  std::array<float, 2> strap_indent_creep_mm_{0.0f, 0.0f};
};

// ============================================================================
// 5. Parallel C2 Diffeomorphic 3D Mesh Deformation Applicator
// ============================================================================

/// Configuration for `apply_breast_bra_deformation_to_skeleton`.
struct BreastBraMeshDeformConfig {
  bool mesh_is_bare_standing_rest = true;   // True for torso meshes sculpted in standing bare pose
  bool deform_body_skin = true;             // Deform Subcutaneous_Body_Envelope / Skin_IntegumentTorso
  bool deform_subcutaneous_adipose = true;  // Synchronize Adipose_TorsoSubcutaneous & Adipose_Mammary*
  bool conform_bra_garment = true;          // Synchronously deform & clear-project bra/swimsuit cups
  bool apply_skin_indentations = true;      // Apply C2 Mexican-hat band & shoulder strap indentations
  bool recompute_normals = true;            // Recompute deterministic smooth outward unit normals
  float min_garment_clearance_m = 0.0020f;  // Strict non-clipping clearance between skin & bra cup (m)
  float height_scale = 1.0f;                // Stature scale (height_m / 1.74 m)
  uint32_t thread_count = 0u;               // 0 = auto, 1 = serial, >1 = parallel (bit-exact with 1T)

  // Optional explicit anatomical anchors (if false, auto-detected from torso envelope mesh)
  bool use_explicit_anchors = false;
  std::array<float, 3> left_breast_apex_m{0.088f, 1.255f, 0.135f};
  std::array<float, 3> right_breast_apex_m{-0.088f, 1.255f, 0.135f};
  float chest_base_z_m = 0.082f;
  float inframammary_y_m = 1.188f;
  float shoulder_crest_y_m = 1.445f;
};

/// Diagnostic report returned by `apply_breast_bra_deformation_to_skeleton`.
struct BreastBraDeformReport {
  bool valid = false;
  size_t body_verts_deformed = 0u;
  size_t sat_verts_deformed = 0u;
  size_t bra_verts_conformed = 0u;
  size_t bra_verts_pushed_for_clearance = 0u;
  size_t clipped_bra_vertices = 0u;
  size_t non_finite_vertices = 0u;
  float max_body_disp_mm = 0.0f;
  float max_bra_disp_mm = 0.0f;
  float max_band_indent_applied_mm = 0.0f;
  float max_strap_indent_applied_mm = 0.0f;
  float min_bra_to_body_clearance_mm = 0.0f;
};

/// Applies live coupled breast-bra C2 diffeomorphic soft-tissue deformation, elastic band/strap
/// contact indentations, and non-clipping bra cup conformation directly onto `skel` in parallel.
[[nodiscard]] BreastBraDeformReport apply_breast_bra_deformation_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const BreastBraSupportSnapshot& snapshot,
    const BreastBraMeshDeformConfig& config = {});

/// Convenience overload accepting a live `BreastBraSupportSolver` directly.
[[nodiscard]] BreastBraDeformReport apply_breast_bra_deformation_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const BreastBraSupportSolver& solver,
    const BreastBraMeshDeformConfig& config = {});

}  // namespace bs::physics
