// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Adult Female Menstrual Cycle, Endometrial Shedding, Vaginal Pooling/Gush Outflow,
 * Hemoglobin Oxidation Optics, Sanitary Product Physics & Cloth Staining Engine
 * (`bs::physiology`, C++20/C++23/C++26, strictly 1:1 SI metric units, ages 18-95y).
 *
 * Implements five coupled clinical and biophysical subsystems:
 *   1. Continuous 28-day (configurable 21..35-day) HPO-axis endocrine and endometrial
 *      physiology (`evaluate_menstrual_cycle_state`): FSH, LH (sharp day-13.5 surge),
 *      biphasic Estradiol E2, mid-luteal Progesterone P4 (peak day 21), prostaglandins
 *      PGF2a / PGE2 (days 1-3 spiral arteriole vasoconstriction and myometrial cramping),
 *      4 anatomical phases (Menstrual, Follicular, Ovulatory, Luteal), age/perimenopause
 *      transition (45..52y) to postmenopausal inactivity (>= 53y), endometrial functionalis
 *      thickness (1.8 -> 10.5 -> 13.5 -> 1.8 mm), cervical os dilation, basal body
 *      temperature (+0.43 deg C luteal shift), luteal breast fullness/tenderness (+5..9%),
 *      luteal ECF retention (+0.4..0.9 kg), and cervical mucus Spinnbarkeit / rheology
 *      synchronized into `bs::BioFluidStateMod`.
 *   2. Dynamic menstrual fluid composition, exact-integral 5-day flow curve (~52 mL
 *      Hannah baseline: 10 / 20 / 13 / 6 / 3 mL), pulsatile uterine contraction expulsion,
 *      posture-dependent posterior vaginal fornix pooling and morning standing gravity
 *      gush (0.15..0.60 mL/s for 8..20 s), small fibrinolysed clot flecks (2..8 mm),
 *      Carreau-Yasuda viscosity progression, and 0..8 h oxyHb -> metHb/hematin linear RGB
 *      oxidation optics (`MenstrualOutflowState`).
 *   3. Sanitary protection physics (`SanitaryProtectionState`) across all 4 modes:
 *      None, SanitaryPad (12..25 mL, hydrophobic wings, >92% leak & supine back-leak),
 *      Tampon (9..15 mL, internal radial swelling, >90% leak, <= 8 h TSS safety alert),
 *      and MenstrualCup (25..30 mL silicone bell, 360-deg rim seal, zero leaks < 95%
 *      even during InvertedSplit / swimming), emitting `MenstrualHygieneActionIntent`
 *      for `AutonomousLifeAI` and `ConsciousSelfRegulation`.
 *   4. Exact double-precision mass-conservation ledger across all compartments
 *      (uterine cavity, vaginal fornix, perineal film, active product, changed/rinsed
 *      products, washed away, cloth leaks, external fluid drips).
 *   5. Live coupled bridge (`step_menstrual_outflow_and_cloth`, `fast_forward_hours`)
 *      into `BioFluidSolver` / `BioFluidEmitter`, `ClothWettingSolver`, and
 *      `ClothResidueSoilingSystem`, with all perineal/vulvar 3D anatomical outflow
 *      coordinates and intimate fluid emitters strictly guarded under
 *      `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/biofluid_catalog.h"
#include "core/body_params.h"
#include "physics/biofluid_pbf_solver.h"
#include "physics/cloth_residue_soiling.h"
#include "physics/cloth_wetting_solver.h"

namespace bs::physiology {

// ============================================================================
// 1. Canonical Enumerations & String Utilities
// ============================================================================

/// High-level reproductive cycling status determined by adult sex, age, and pregnancy.
enum class MenstrualCycleStatus : uint8_t {
  InactiveMale = 0u,
  ReproductiveActive = 1u,
  Perimenopausal = 2u,
  Postmenopausal = 3u,
  PregnancyAmenorrhea = 4u,
};

/// Four anatomical phases of the adult female menstrual cycle (plus Inactive).
enum class MenstrualCyclePhase : uint8_t {
  Inactive = 0u,
  Menstrual = 1u,    // Days 1..5 (endometrial functionalis sloughing)
  Follicular = 2u,   // Days 6..13 (proliferative estrogen-driven regrowth)
  Ovulatory = 3u,    // Days 14..15 (pre-ovulatory LH surge & oocyte release)
  Luteal = 4u,       // Days 16..28 (secretory progesterone-dominated phase)
};

/// Anatomical body posture controlling gravity vector across the vaginal canal & fornix.
enum class MenstrualPosture : uint8_t {
  Standing = 0u,        // Full vertical gravity drainage; triggers morning gush after supine pooling
  Seated = 1u,          // Partial pelvic tilt; moderate retention and drainage
  SupineSleeping = 2u,  // Posterior vaginal fornix pooling (up to 8..14 mL) with minimal external seepage
  Squatting = 3u,       // Relaxed pelvic floor + abdominal pressure; brisk gravity drainage
  InvertedSplit = 4u,   // Cranial gravity inversion (e.g. hannah_vertical_split gymnastics)
};

/// Active sanitary protection product mode.
enum class SanitaryProductKind : uint8_t {
  None = 0u,          // Unprotected: direct leak onto garment gusset or skin/floor
  SanitaryPad = 1u,   // External absorbent polymer core (12..25 mL), hydrophobic wings/backsheet
  Tampon = 2u,        // Internal absorbent vaginal core (9..15 mL), radial expansion, <= 8 h TSS limit
  MenstrualCup = 3u,  // Internal silicone bell (25..30 mL), rim seal, zero leaks < 95% fill
};

/// Self-care hygiene and comfort action intents ready for AutonomousLifeAI / ConsciousSelfRegulation.
enum class MenstrualHygieneActionIntent : uint8_t {
  None = 0u,
  CheckProtection = 1u,
  ChangePadOrTampon = 2u,
  EmptyAndRinseCup = 3u,
  WashPerinealArea = 4u,
  ChangeSoiledUnderwear = 5u,
  TakeRestForCramps = 6u,
};

[[nodiscard]] std::string_view menstrual_status_name(MenstrualCycleStatus status) noexcept;
[[nodiscard]] std::string_view menstrual_phase_name(MenstrualCyclePhase phase) noexcept;
[[nodiscard]] std::string_view menstrual_posture_name(MenstrualPosture posture) noexcept;
[[nodiscard]] std::string_view sanitary_product_name(SanitaryProductKind kind) noexcept;
[[nodiscard]] std::string_view menstrual_hygiene_intent_name(MenstrualHygieneActionIntent intent) noexcept;

// ============================================================================
// 2. Configuration, Endocrine/Endometrial State, Outflow & Protection Structs
// ============================================================================

/// Individualized adult menstrual cycle parameters (strictly 1:1 SI & clinical units).
struct MenstrualCycleConfig {
  float cycle_length_days = 28.0f;           // Configurable [21.0, 35.0] days (luteal conserved ~14 d)
  float menses_duration_days = 5.0f;         // Configurable [3.0, 7.0] days (clamped < ovulation_day)
  float baseline_cycle_loss_ml = 52.0f;      // Total menstrual fluid loss (normal 35..80 mL; Hannah 52 mL)
  float cramp_sensitivity_01 = 0.45f;        // [0, 1] individual PGF2a myometrial cramping sensitivity
  float stress_cortisol_01 = 0.12f;          // [0, 1] HPA stress mildly modulating GnRH / LH amplitude
  float hydration_01 = 0.65f;                // [0, 1] systemic hydration modulating mucus & rheology
  float menopause_age_years = 53.0f;         // Age threshold for postmenopausal inactivity (default 53.0y)
  float perimenopause_span_years = 8.0f;     // Perimenopausal transition window prior to menopause (45..53y)
  bool wearing_underwear = true;             // Directs unprotected/overflow leaks onto garment gusset
  bool wearing_swimsuit = false;             // Aquatic/gymnastics mode affecting external pad security
  std::array<float, 3> cloth_gusset_target_m{0.0f, -0.135f, 0.0f};  // Garment gusset deposit anchor (m)
  float cloth_deposit_radius_m = 0.032f;     // Garment deposition patch radius (m)
  float uterine_contraction_period_s = 180.0f;  // Myometrial PGF2a contraction wave period (s)
};

/// Evaluated HPO-axis hormones, prostaglandins, endometrial morphology, systemic shifts, and shedding rate.
struct MenstrualCycleState {
  // Lifecycle status and cycle coordinates
  bool cycle_active = false;
  bool is_menstruating = false;
  MenstrualCycleStatus status = MenstrualCycleStatus::InactiveMale;
  MenstrualCyclePhase phase = MenstrualCyclePhase::Inactive;
  float evaluated_age_years = 23.0f;
  float cycle_length_days = 28.0f;
  float menses_duration_days = 5.0f;
  float ovulation_day = 14.0f;
  float cycle_day = 1.0f;                    // Wrapped continuous day in [1.0, 1.0 + cycle_length_days)
  float cycle_phase_01 = 0.0f;               // Normalized [0, 1] coordinate (0.50 at ovulation)
  float reproductive_activity_01 = 0.0f;     // 1.0 active premenopausal -> 0.0 postmenopausal/male
  float ovulatory_regularity_01 = 0.0f;      // 1.0 prime adult -> declining 45..52y -> 0.0 >= 53y

  // HPO-axis hormones and prostaglandins
  float fsh_iu_l = 0.0f;                     // Follicle-stimulating hormone (IU/L)
  float lh_iu_l = 0.0f;                      // Luteinizing hormone (IU/L; sharp day-13.5 pre-ovulatory surge)
  float estradiol_pg_ml = 0.0f;              // Serum Estradiol E2 (pg/mL; biphasic follicular + luteal peaks)
  float progesterone_ng_ml = 0.0f;           // Serum Progesterone P4 (ng/mL; mid-luteal peak day 21)
  float pgf2a_pg_ml = 0.0f;                  // Endometrial Prostaglandin F2-alpha (pg/mL; days 1-3 surge)
  float pge2_pg_ml = 0.0f;                   // Endometrial Prostaglandin E2 (pg/mL)
  float spiral_arteriole_vasoconstriction_01 = 0.0f;  // [0, 1] ischemic functionalis constriction
  float cramping_intensity_01 = 0.0f;        // [0, 1] uterine myometrial cramping intensity
  float uterine_contraction_wave_01 = 0.0f;  // [0, 1] instantaneous pulsatile contraction wave phase

  // Endometrial, cervical, thermogenic, mammary & fluid-balance modulation
  float endometrial_thickness_mm = 0.0f;     // 1.8 mm end of menses -> 10.5 late foll. -> 13.5 mid-luteal
  float equilibrium_uterine_cavity_fluid_ml = 0.0f;  // [0, 12] mL steady cavity pool estimate
  float cervical_os_base_diameter_mm = 0.0f;         // Closed baseline external os (~1.5 mm nulliparous)
  float cervical_os_dilation_delta_mm = 0.0f;        // +1.6..2.4 mm during days 1-3 and ovulation
  float cervical_os_total_diameter_mm = 0.0f;        // Total cervical os aperture (mm)
  float basal_body_temp_c = 36.35f;                  // 36.35 deg C follicular -> 36.78 deg C luteal (+0.43 C)
  float breast_volume_gain_pct = 0.0f;               // +5..9% luteal glandular fullness/edema (days 20-27)
  float breast_tenderness_01 = 0.0f;                 // [0, 1] luteal mastalgia / sensitivity
  float luteal_ecf_retention_kg = 0.0f;              // +0.4..0.9 kg subtle late-luteal extracellular fluid
  float cervical_mucus_spinnbarkeit_cm = 0.0f;       // Peak ~12..13 cm day 14 vs ~2..3.5 cm tacky luteal
  float cervical_mucus_viscosity_pa_s = 0.0f;        // Zero-shear cervical mucus viscosity (Pa*s)

  // Shedding targets and synchronized biofluid catalog state
  float effective_cycle_loss_target_ml = 0.0f;       // Effective total loss for current age/status (mL)
  float instantaneous_shed_rate_ml_day = 0.0f;       // Smooth endometrial shedding rate (mL/day)
  float instantaneous_shed_rate_ml_s = 0.0f;         // Smooth endometrial shedding rate (mL/s)
  std::array<float, 5> expected_daily_loss_ml{};     // Expected daily loss split across Days 1..5 (mL)
  bs::BioFluidStateMod biofluid_state_mod{};         // Synchronized modulator for evaluate_biofluid_material
};

/// Dynamic fluid compartments, posture-driven pooling/gush, clots, rheology, and oxidation optics.
struct MenstrualOutflowState {
  MenstrualPosture posture = MenstrualPosture::Standing;

  // Live volumetric compartments (mL)
  float uterine_cavity_fluid_ml = 0.0f;      // [0, 12] mL inside uterine cavity
  float vaginal_fornix_pool_ml = 0.0f;       // [0, 14] mL pooled in posterior vaginal fornix
  float perineal_surface_film_ml = 0.0f;     // Residual external skin/mucosal film volume (mL)

  // Instantaneous transfer and leak flow rates (mL/s)
  float uterine_expulsion_rate_ml_s = 0.0f;  // Pulsatile cervical expulsion into vagina (mL/s)
  float vaginal_outflow_rate_ml_s = 0.0f;    // Fluid exiting introitus / reaching product (mL/s)
  float external_leak_rate_ml_s = 0.0f;      // Uncaptured external leak rate onto cloth/skin (mL/s)

  // Transient supine-to-standing gravity gush tracking
  bool gravity_gush_active = false;
  float gravity_gush_remaining_s = 0.0f;
  float peak_recent_gush_rate_ml_s = 0.0f;

  // Oxidation kinetics, clots, rheology & linear RGB optics
  float fluid_mean_age_hours = 0.0f;         // Mean residence/exposure age of active fluid (hours)
  float oxidation_01 = 0.0f;                 // [0, 1] 0=fresh bright crimson -> 1=aged oxidized rust-brown
  float oxyhemoglobin_fraction_01 = 0.0f;    // Fresh oxygenated hemoglobin share
  float methemoglobin_fraction_01 = 0.0f;    // Oxidized methemoglobin/hematin share
  float endometrial_stroma_fraction_01 = 0.0f;  // Non-clotted fibrinolysed stromal/mucin particulate fraction
  float clot_probability_01 = 0.0f;          // [0, 1] likelihood of small soft gel clot flecks
  float mean_clot_diameter_mm = 0.0f;        // [2.0, 8.0] mm during heavy peak days 1-2; 0 when inactive
  float viscosity_high_shear_mpa_s = 4.5f;   // High-shear viscosity (~4.5 mPa*s fresh -> ~8.0 mPa*s slow/aged)
  float viscosity_zero_shear_pa_s = 0.22f;   // Carreau-Yasuda zero-shear plateau viscosity (Pa*s)
  std::array<float, 3> fluid_linear_rgb{0.62f, 0.038f, 0.042f};  // Linear RGB fluid tint
  float fluid_ph = 7.15f;
};

/// Physical state, absorption kinetics, safety timers, and hygiene intent of sanitary protection.
struct SanitaryProtectionState {
  SanitaryProductKind product = SanitaryProductKind::None;
  float capacity_ml = 0.0f;                  // Pad 12..25 mL, Tampon 9..15 mL, Cup 25..30 mL
  float absorbed_ml = 0.0f;                  // Fluid currently retained inside product (mL)
  float saturation_01 = 0.0f;                // [0, 1] absorbed_ml / capacity_ml
  float wear_hours = 0.0f;                   // Continuous wear duration since placement/change (h)
  float recommended_max_wear_hours = 0.0f;   // Hygiene comfort replacement horizon (h)
  float tss_max_wear_hours = 0.0f;           // 8.0 h mandatory safety limit for Tampon; 0 otherwise
  bool has_hydrophobic_wings = false;        // True for SanitaryPad
  bool is_internal = false;                  // True for Tampon and MenstrualCup
  float radial_expansion_mm = 0.0f;          // Tampon swollen diameter (12.0 -> 19.5 mm)
  float radial_expansion_01 = 0.0f;          // [0, 1] normalized tampon expansion
  float rim_seal_integrity_01 = 0.0f;        // MenstrualCup silicone rim seal integrity [0, 1]
  float leak_threshold_01 = 0.0f;            // Saturation onset for leaks (0.92 pad, 0.90 tampon, 0.95 cup)
  float supine_back_leak_risk_01 = 0.0f;     // [0, 1] overnight supine posterior run-back leak risk
  float athletic_inversion_security_01 = 0.0f;  // [0, 1] leak resistance in InvertedSplit / swimming
  float tss_risk_01 = 0.0f;                  // [0, 1] Toxic Shock Syndrome wear-time escalation
  bool tss_alert_active = false;             // True when Tampon approaches/exceeds 8 h safety limit
  bool is_leaking = false;                   // True when external_leak_rate_ml_s > 0
  float external_leak_rate_ml_s = 0.0f;      // Current external leak rate past protection (mL/s)
  float hygiene_discomfort_01 = 0.0f;        // [0, 1] combined wetness, fullness, wear-time discomfort
  float change_urgency_01 = 0.0f;            // [0, 1] priority score for autonomous self-care planner
  MenstrualHygieneActionIntent recommended_intent = MenstrualHygieneActionIntent::None;
};

/// Exact double-precision mass-conservation ledger across every menstrual fluid compartment (mL).
struct MenstrualMassLedger {
  double total_shed_from_endometrium_ml = 0.0;
  double uterine_cavity_ml = 0.0;
  double vaginal_fornix_pool_ml = 0.0;
  double perineal_surface_film_ml = 0.0;
  double absorbed_in_active_product_ml = 0.0;
  double discarded_with_changed_products_ml = 0.0;
  double washed_away_ml = 0.0;
  double leaked_to_cloth_ml = 0.0;
  double leaked_to_external_fluid_ml = 0.0;
  double total_accounted_ml = 0.0;
  double conservation_error_ml = 0.0;  // total_accounted_ml - total_shed_from_endometrium_ml
};

/// Edition-guarded 3D anatomical outflow landmarks (meters, standing pelvis frame).
/// Strictly zero-geometry (`valid == false`, `{0, 0, 0}`) when `BS_EDITION_FULL == 0`.
struct MenstrualOutflowAnatomyAnchor {
  bool valid = false;
  std::array<float, 3> introitus_origin_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> outflow_direction{0.0f, -1.0f, 0.0f};
  std::array<float, 3> fourchette_pool_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> inner_thigh_drip_m{0.0f, 0.0f, 0.0f};
};

/// Step telemetry returned by `MenstrualCycleSession::step`, `fast_forward_hours`, and
/// `step_menstrual_outflow_and_cloth`.
struct MenstrualStepBridgeReport {
  float dt_s = 0.0f;
  double shed_delta_ml = 0.0;
  double absorbed_delta_ml = 0.0;
  double leaked_to_cloth_delta_ml = 0.0;
  double leaked_to_fluid_delta_ml = 0.0;
  bool deposited_to_wetting_solver = false;
  bool deposited_to_soiling_solver = false;
  bool emitted_to_biofluid_solver = false;
  std::array<float, 3> fluid_linear_rgb{0.62f, 0.038f, 0.042f};
  MenstrualHygieneActionIntent intent = MenstrualHygieneActionIntent::None;
};

// ============================================================================
// 3. Stateless Evaluators & Optical/Edition-Guarded Helpers
// ============================================================================

/// Evaluates continuous HPO-axis hormones, prostaglandins, endometrial functionalis thickness,
/// cervical os dilation, basal body temperature, luteal mammary/ECF shifts, cervical mucus
/// Spinnbarkeit, and instantaneous shedding rate at `cycle_day` for `genome` (18-95y).
/// Automatically returns an inactive zero-flow state for males, postmenopausal females (>= 53y),
/// and pregnant adults (`genome.physiology.pregnancy_weeks > 0`).
[[nodiscard]] MenstrualCycleState evaluate_menstrual_cycle_state(
    const BodyGenome& genome,
    float cycle_day,
    const MenstrualCycleConfig& config = {},
    float contraction_phase_rad = 0.0f) noexcept;

/// Convenience overload reading `genome.physiology.menstrual_cycle_day` directly.
/// If `genome.physiology.menstrual_cycle_day <= 0.0`, returns an inactive zero-flow state.
[[nodiscard]] MenstrualCycleState evaluate_menstrual_cycle_state_from_genome(
    const BodyGenome& genome,
    const MenstrualCycleConfig& config = {},
    float contraction_phase_rad = 0.0f) noexcept;

/// Evaluates time-dependent hemoglobin oxidation fraction [0, 1] from air/canal exposure hours
/// (0 h -> baseline; 0..8 h monotonic oxyHb -> metHb/hematin shift).
[[nodiscard]] float evaluate_menstrual_oxidation_from_hours(
    float exposure_hours,
    float baseline_day_oxidation_01 = 0.0f) noexcept;

/// Maps hemoglobin oxidation [0, 1] to physically calibrated linear RGB color:
/// fresh bright crimson-maroon (0.0) -> dark venous burgundy (~0.45) -> oxidized rust-brown (1.0).
[[nodiscard]] std::array<float, 3> evaluate_menstrual_oxidation_rgb(
    float oxidation_01) noexcept;

/// Evaluates 3D perineal/introital outflow landmark coordinates for `BioFluidEmitter` placement.
/// Strictly guarded under `BS_EDITION_FULL == 1`; returns zeroed `valid == false` stub in CENSORED.
[[nodiscard]] MenstrualOutflowAnatomyAnchor evaluate_menstrual_outflow_anatomy_anchor(
    const BodyGenome& genome,
    MenstrualPosture posture,
    const std::array<float, 3>& pelvis_world_offset_m = {0.0f, 0.0f, 0.0f}) noexcept;

// ============================================================================
// 4. Stateful Menstrual Cycle, Pooling, Protection & Cloth-Coupling Session
// ============================================================================

/// Stateful multi-compartment menstrual cycle, outflow, sanitary care, and cloth-staining session.
class MenstrualCycleSession {
 public:
  explicit MenstrualCycleSession(
      const BodyGenome& genome,
      const MenstrualCycleConfig& config = {},
      float initial_cycle_day = 1.0f,
      SanitaryProductKind initial_product = SanitaryProductKind::None,
      float custom_product_capacity_ml = 0.0f);

  /// Updates the active genome (e.g., age, pregnancy, hydration changes) and refreshes state.
  void set_genome(const BodyGenome& genome) noexcept;

  /// Updates cycle configuration parameters and refreshes derived state.
  void set_config(const MenstrualCycleConfig& config) noexcept;

  /// Jumps the cycle clock to `cycle_day` (wrapped into [1, 1 + cycle_length_days)).
  /// When `reset_cycle_ledgers` is true, clears fluid compartments and exact mass ledgers.
  void set_cycle_day(float cycle_day, bool reset_cycle_ledgers = false) noexcept;

  /// Updates body posture; transitioning from SupineSleeping or InvertedSplit to Standing
  /// or Squatting with pooled fornix fluid automatically triggers a transient gravity gush.
  void set_posture(MenstrualPosture posture) noexcept;

  /// Configures whether an undergarment or swimsuit covers the gusset (controls cloth vs skin/floor leak).
  void set_wearing_garment(bool wearing_underwear, bool wearing_swimsuit = false) noexcept;

  /// Equips or replaces sanitary protection, transferring any previously absorbed fluid to
  /// `discarded_with_changed_products_ml` for exact mass conservation and resetting wear timers.
  void equip_or_replace_product(
      SanitaryProductKind kind,
      float custom_capacity_ml = 0.0f) noexcept;

  /// Empties and rinses an active MenstrualCup (conserving fluid into discarded ledger).
  void empty_and_rinse_cup() noexcept;

  /// Washes external perineal surface film (conserving fluid into washed ledger).
  void wash_perineal_area(float wash_efficiency_01 = 0.95f) noexcept;

  /// Changes into clean underwear/garment, clearing underwear soiling counters and optionally
  /// resetting attached `ClothWettingSolver` and `ClothResidueSoilingSystem`.
  void change_soiled_underwear(
      bs::physics::ClothWettingSolver* wetting_solver = nullptr,
      bs::physics::ClothResidueSoilingSystem* soiling_solver = nullptr);

  /// Advances physiology, pulsatile uterine expulsion, vaginal pooling/gush, sanitary absorption,
  /// oxidation optics, and optional live bridges (`BioFluidSolver`, `BioFluidEmitter`,
  /// `ClothWettingSolver`, `ClothResidueSoilingSystem`) by `dt_s` seconds.
  MenstrualStepBridgeReport step(
      float dt_s,
      bs::physics::BioFluidSolver* fluid_solver = nullptr,
      bs::physics::BioFluidEmitter* emitter_out = nullptr,
      bs::physics::ClothWettingSolver* wetting_solver = nullptr,
      bs::physics::ClothResidueSoilingSystem* soiling_solver = nullptr,
      const std::array<float, 3>* custom_pelvis_world_offset_m = nullptr);

  /// Fast-forwards the simulation across multi-hour or multi-day horizons (`hours` > 0)
  /// with exact analytical shedding conservation and adaptive macro-substeps (< 5 ms for 28 days).
  MenstrualStepBridgeReport fast_forward_hours(
      float hours,
      bs::physics::BioFluidSolver* fluid_solver = nullptr,
      bs::physics::BioFluidEmitter* emitter_out = nullptr,
      bs::physics::ClothWettingSolver* wetting_solver = nullptr,
      bs::physics::ClothResidueSoilingSystem* soiling_solver = nullptr,
      const std::array<float, 3>* custom_pelvis_world_offset_m = nullptr);

  /// Synchronizes current cycle day and basal body temperature shift back onto `genome.physiology`.
  void sync_to_genome(BodyGenome& genome) const noexcept;

  // Read-only telemetry accessors
  [[nodiscard]] const BodyGenome& genome() const noexcept { return genome_; }
  [[nodiscard]] const MenstrualCycleConfig& config() const noexcept { return config_; }
  [[nodiscard]] const MenstrualCycleState& cycle_state() const noexcept { return cycle_state_; }
  [[nodiscard]] const MenstrualOutflowState& outflow_state() const noexcept { return outflow_state_; }
  [[nodiscard]] const SanitaryProtectionState& protection_state() const noexcept { return protection_state_; }
  [[nodiscard]] MenstrualMassLedger mass_ledger() const noexcept;
  [[nodiscard]] const std::array<double, 5>& daily_shed_recorded_ml() const noexcept {
    return daily_shed_recorded_ml_;
  }
  [[nodiscard]] double underwear_soiled_ml() const noexcept { return underwear_soiled_ml_d_; }
  [[nodiscard]] double total_simulation_hours() const noexcept { return total_sim_time_s_ / 3600.0; }

 private:
  void refresh_all_derived_states() noexcept;
  void configure_product_defaults(SanitaryProductKind kind, float custom_capacity_ml) noexcept;
  void advance_substep_internal(
      double dt_s,
      double& cloth_leak_accum_ml,
      double& external_fluid_accum_ml,
      double& shed_accum_ml,
      double& absorbed_accum_ml) noexcept;

  BodyGenome genome_{};
  MenstrualCycleConfig config_{};

  // Continuous cycle and simulation clocks
  double cycle_elapsed_s_ = 0.0;
  double total_sim_time_s_ = 0.0;
  double contraction_phase_rad_ = 0.0;

  // Exact double-precision conserved volume compartments (mL)
  double total_shed_ml_d_ = 0.0;
  double uterine_cavity_ml_d_ = 0.0;
  double vaginal_fornix_pool_ml_d_ = 0.0;
  double perineal_surface_film_ml_d_ = 0.0;
  double absorbed_active_ml_d_ = 0.0;
  double discarded_ml_d_ = 0.0;
  double washed_ml_d_ = 0.0;
  double leaked_cloth_ml_d_ = 0.0;
  double leaked_external_ml_d_ = 0.0;
  double underwear_soiled_ml_d_ = 0.0;
  std::array<double, 5> daily_shed_recorded_ml_{};

  // Mean fluid residence age tracking (hours) and posture-gush state
  double vaginal_pool_age_h_d_ = 0.0;
  double product_fluid_age_h_d_ = 0.0;
  double wear_hours_d_ = 0.0;
  MenstrualPosture posture_ = MenstrualPosture::Standing;
  bool gravity_gush_active_ = false;
  double gravity_gush_remaining_s_ = 0.0;
  double peak_recent_gush_rate_ml_s_ = 0.0;
  double last_uterine_expulsion_ml_s_ = 0.0;
  double last_vaginal_outflow_ml_s_ = 0.0;
  double last_external_leak_ml_s_ = 0.0;

  // Cached public snapshot structs
  MenstrualCycleState cycle_state_{};
  MenstrualOutflowState outflow_state_{};
  SanitaryProtectionState protection_state_{};
};

// ============================================================================
// 5. Free-Function Live Bridges into BioFluidSolver, Wetting & Cloth Soiling
// ============================================================================

/// Populates a `BioFluidEmitter` (and optional `BioFluidRheology`) for live menstrual outflow.
/// Strictly active only under `BS_EDITION_FULL == 1` (species ID = 100 + BioFluidKind::MenstrualFluid);
/// under `BS_EDITION_FULL == 0` zeroes `emitter.active = false` / `flow_rate_ml_s = 0` and returns false.
[[nodiscard]] bool populate_menstrual_biofluid_emitter(
    const MenstrualCycleSession& session,
    bs::physics::BioFluidEmitter& emitter,
    bs::physics::BioFluidRheology* rheology_out = nullptr,
    const std::array<float, 3>& pelvis_world_offset_m = {0.0f, 0.0f, 0.0f}) noexcept;

/// Convenience top-level bridge stepping `session` by `dt_s` and coupling into optional
/// `BioFluidSolver`, `BioFluidEmitter`, `ClothWettingSolver`, and `ClothResidueSoilingSystem`.
[[nodiscard]] MenstrualStepBridgeReport step_menstrual_outflow_and_cloth(
    MenstrualCycleSession& session,
    float dt_s,
    bs::physics::BioFluidSolver* fluid_solver = nullptr,
    bs::physics::BioFluidEmitter* emitter_out = nullptr,
    bs::physics::ClothWettingSolver* wetting_solver = nullptr,
    bs::physics::ClothResidueSoilingSystem* soiling_solver = nullptr,
    const std::array<float, 3>* custom_pelvis_world_offset_m = nullptr);

}  // namespace bs::physiology
