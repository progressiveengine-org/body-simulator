// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unified Whole-Body Human Physiological & Behavioral Self-Regulation Engine
 * (`bs::physiology::HumanSelfRegulationEngine`, strictly adults 18-95y).
 *
 * Implements 10 coupled closed-loop autonomic, homeostatic, reflexive, and
 * conscious self-regulation systems in 1:1 SI / clinical units (m, mL, kg,
 * deg C, mmHg, mOsm/kg, bpm, s, lux, um, L, W):
 *   1. Hypothalamic Thermoregulation (36.5..37.2 C core setpoint + circadian
 *      offset, Gagge 2-node core/skin heat balance, evaporative sweat & water
 *      contact cooling, vasodilation/vasoconstriction, piloerection goosebumps,
 *      shivering thermogenesis up to 3.5x BMR, and behavioral thermal urges).
 *   2. Respiratory Chemoreflex (PaCO2 / PaO2 / Severinghaus SpO2, medullary
 *      chemoreceptor ventilation loop, voluntary breath-hold with hypercapnic/
 *      hypoxic involuntary breakpoint & recovery gasp, spontaneous alveolar
 *      sighing, and conscious slow 4-7-8 vagal paced breathing).
 *   3. Carotid/Aortic Baroreflex, Orthostatic Standing Adaptation & Mammalian
 *      Diving Reflex (venous pooling, transient MAP dip + compensatory HR/SVR
 *      recovery, hypovolemic/dehydrated orthostatic dizziness, trigeminal cold-
 *      face vagal bradycardia).
 *   4. Ocular Tear-Film Evaporation, Spontaneous Blink, Reflex Lacrimation &
 *      Pupillary Light/Autonomic Reflex (PLR constriction/dilation kinetics,
 *      Winn 1994 adult senile miosis, sympathetic mydriasis).
 *   5. Airway & Oropharyngeal Protective Reflexes (subconscious saliva swallow,
 *      multi-phase nasal sneeze reflex with aerosol/mucus burst & lid closure,
 *      airway cough reflex with intrathoracic pressure spike).
 *   6. Fluid-Electrolyte Osmoregulation (2-compartment gastric/ECF-ICF water
 *      balance, plasma osmolality 275..310 mOsm/kg, pituitary ADH/vasopressin,
 *      thirst drive, urine production 0.4..8.0 mL/min, urine osmolarity
 *      100..1150 mOsm/kg & optical concentration tint).
 *   7. Postural Micro-Sway, Subconscious Weight-Shifting & Prolonged-Posture
 *      Stiffness/Stretch Relief (inverted-pendulum COP sway, 25..40 s Left/Right
 *      stance bias alternation, micro-gaze saccades, >25 min stretch urge).
 *   8. Nociception, Pain Withdrawal Flinch, Wound Guarding & Itch-Scratch
 *      Self-Control Regulation.
 *   9. Autonomic Stress, Cortisol (HPA), Adrenaline & Vagal Recovery Balance.
 *  10. Two-Process Borbely Circadian & Sleep-Wake Homeostasis (Process S
 *      adenosine accumulation/clearance, Process C melatonin with evening bright-
 *      light suppression, circadian core temp curve, eyelid droop & yawning).
 *
 * Universal human homeostasis module: compiles and behaves identically in BOTH
 * `BS_EDITION_FULL == 1` and `BS_EDITION_FULL == 0`.
 */
#pragma once

#include <cstdint>

#include "core/body_params.h"
#include "physiology/autonomic_arousal_physiology.h"
#include "physiology/biofluid_secretion_physiology.h"
#include "physiology/systemic_hemodynamics.h"

namespace bs::physiology {

/// Macroscopic body posture governing orthostatic hydrostatics, sway & sleep.
enum class PostureMode : uint8_t {
  Standing = 0u,
  Sitting = 1u,
  LyingSupine = 2u,
  LyingProne = 3u,
  Sleeping = 4u,
};

/// Multi-phase nasal sneeze reflex state machine.
enum class SneezePhase : uint8_t {
  Idle = 0u,
  ProdromeInhale = 1u,
  ExplosiveExpulsion = 2u,
  Recovery = 3u,
};

/// Unified environmental, behavioral, clinical, and stimulus inputs for one step.
struct SelfRegulationInput {
  // Adult subject profile (clamped to [18.0, 95.0] years; genome overload syncs these)
  float age_years = 23.0f;
  BiologicalSex sex = BiologicalSex::Female;
  float height_m = 1.74f;
  float body_mass_kg = 63.0f;
  float body_fat_fraction = 0.22f;

  // 1. Thermal environment & exertion
  float ambient_temp_c = 22.0f;             // [-40, 55] deg C air temperature
  float ambient_humidity_01 = 0.45f;        // [0.02, 1.0] relative humidity
  float air_speed_m_s = 0.15f;              // [0.0, 30.0] m/s convective air speed
  float clothing_insulation_clo = 0.60f;    // [0.0, 3.5] clo (0.05 bare, 0.6 indoor, 1.6 winter)
  float metabolic_met = 1.15f;              // [0.85, 18.0] MET (0.9 sleep, 1.15 quiet, 8+ workout)
  float skin_wetness_01 = 0.0f;             // [0.0, 1.0] external skin wetness (rain/splash/shower)
  bool water_contact_active = false;        // True during shower, immersion, or splash
  float water_contact_temp_c = 22.0f;       // [2.0, 48.0] deg C water temperature
  float water_contact_coverage_01 = 0.0f;   // [0.0, 1.0] BSA fraction in water (auto 0.55 if active & 0)

  // 2. Respiratory & voluntary breathing control
  bool voluntary_breath_hold = false;       // Voluntary apnea until hypercapnic/hypoxic breakpoint
  bool conscious_slow_breathing = false;    // Conscious slow 4-7-8 vagal paced breathing
  float fio2_fraction = 0.2093f;            // [0.10, 1.00] inspired oxygen fraction
  float altitude_m = 0.0f;                  // [0.0, 8850.0] m elevation above sea level

  // 3. Posture, hemorrhage & mammalian diving reflex
  PostureMode posture = PostureMode::Standing;
  float acute_blood_loss_ml = 0.0f;         // [0.0, 3000.0] mL acute hemorrhagic volume loss
  bool cold_water_on_face = false;          // Trigeminal cold-water contact triggering diving reflex
  float face_water_temp_c = 10.0f;          // [1.0, 38.0] deg C facial water temperature

  // 4. Ocular luminance, irritant & blink control
  float ambient_illuminance_lux = 300.0f;   // [0.01, 100000.0] lux (1 dark, 300 indoor, 2000+ bright)
  float ocular_irritant_01 = 0.0f;          // [0.0, 1.0] smoke/onion/dust corneal irritant
  bool voluntary_blink_suppression = false; // Delays voluntary blink until severe tear breakup
  float emotional_crying_01 = 0.0f;         // [0.0, 1.0] emotional lacrimation drive

  // 5. Airway & oropharyngeal stimuli
  float nasal_irritant_01 = 0.0f;           // [0.0, 1.0] pollen/pepper/dust driving sneeze reflex
  float airway_irritant_01 = 0.0f;          // [0.0, 1.0] airway mucus/smoke driving cough reflex
  bool mouth_open_or_speaking = false;      // Temporarily suppresses subconscious saliva swallow

  // 6. Fluid intake
  float water_ingested_ml = 0.0f;           // [0.0, 3000.0] mL water bolus ingested during this step

  // 7. Postural activity & voluntary stretch
  bool moving_or_walking = false;           // False when standing/sitting still
  bool voluntary_stretch_trigger = false;   // Performing a stretch relieves postural stiffness

  // 8. Nociception, wound & itch
  float pain_stimulus_01 = 0.0f;            // [0.0, 1.0] acute nociceptive stimulus
  float wound_severity_01 = 0.0f;           // [0.0, 1.0] ongoing wound severity (guarding + stress)
  float itch_stimulus_01 = 0.0f;            // [0.0, 1.0] pruritic skin stimulus
  float scratch_self_control_01 = 0.35f;    // [0.0, 1.0] conscious prefrontal inhibition of scratching

  // 9. Psychological stress & autonomic arousal coupling
  float psychological_stress_01 = 0.0f;     // [0.0, 1.0] cognitive/emotional/social stress
  float autonomic_arousal_01 = 0.0f;        // [0.0, 1.0] optional autonomic arousal coupling

  // 10. Sleep-wake & circadian clock
  bool is_sleeping = false;                 // True while asleep (also implied by PostureMode::Sleeping)
  float time_of_day_override_hours = -1.0f; // <0: advance internal 24h clock; >=0: lock [0, 24) solar hour
};

/// Loop 1: Hypothalamic thermoregulation & two-node core/skin thermal state.
struct ThermoregulationState {
  float core_temp_c = 36.85f;               // [30.0, 42.5] deg C deep core temperature
  float core_setpoint_c = 36.85f;           // [36.40, 37.20] deg C circadian-modulated setpoint
  float mean_skin_temp_c = 33.70f;          // [12.0, 43.0] deg C weighted mean skin temperature
  float skin_blood_flow_scale = 1.0f;       // [0.12, 6.0] relative cutaneous perfusion
  float vasoconstriction_01 = 0.0f;         // [0, 1] cold peripheral vasoconstriction
  float vasodilation_01 = 0.0f;             // [0, 1] warm cutaneous vasodilation
  float sweat_rate_ml_min = 0.35f;          // [0.0, 35.0] mL/min active + insensible eccrine sweat
  float skin_wetness_01 = 0.06f;            // [0, 1] combined sweat + external wetted skin fraction
  float piloerection_01 = 0.0f;             // [0, 1] arrector pili 3D goosebumps response
  float shiver_intensity_01 = 0.0f;         // [0, 1] shivering thermogenesis intensity (up to 3.5x BMR)
  float basal_metabolic_w = 72.0f;          // Resting BMR heat production (W)
  float metabolic_heat_w = 82.0f;           // Total metabolic + shivering thermal power (W)
  float shivering_heat_w = 0.0f;            // Shivering thermogenic contribution (W)
  float evaporative_cooling_w = 14.0f;      // Active evaporative heat loss (W)
  float dry_heat_loss_w = 68.0f;            // Convective + radiative + water conductive loss (W)
  float heat_shed_urge_01 = 0.0f;           // [0, 1] behavioral urge to shed clothing / seek cool water
  float cold_seek_warmth_urge_01 = 0.0f;    // [0, 1] behavioral urge to hug arms / seek clothing
};

/// Loop 2: Respiratory chemoreflex, breath-hold, sighing & paced breathing state.
struct RespiratoryRegulationState {
  float paco2_mmhg = 40.0f;                 // [20.0, 85.0] mmHg arterial PCO2
  float pao2_mmhg = 95.0f;                  // [25.0, 650.0] mmHg arterial PO2
  float spo2_01 = 0.974f;                   // [0.50, 1.00] Severinghaus oxyhemoglobin saturation
  float resp_rate_bpm = 13.5f;              // [3.0, 42.0] breaths/min (10..42 spontaneous; ~3.2..6 paced)
  float tidal_volume_l = 0.48f;             // [0.42, 2.80] L per breath
  float minute_ventilation_l_min = 6.48f;   // L/min total ventilation
  float alveolar_ventilation_l_min = 4.59f; // L/min effective alveolar ventilation
  float breath_phase_01 = 0.0f;             // [0, 1) instantaneous respiratory cycle phase
  float breath_hold_duration_s = 0.0f;      // Elapsed voluntary apnea duration (s)
  float breath_hold_urge_01 = 0.0f;         // [0, 1] hypercapnic/hypoxic diaphragmatic urge
  bool breath_hold_broken = false;          // True once PaCO2 >= 56 mmHg or SpO2 <= 0.88 breaks apnea
  bool recovery_gasp_active = false;        // True during post-breakpoint recovery hyperpnea
  bool sigh_trigger = false;                // Edge flag: spontaneous alveolar sigh started this step
  float sigh_pulse_01 = 0.0f;               // [0, 1] active double-volume sigh envelope
  uint32_t sigh_count = 0u;                 // Cumulative spontaneous sighs
  float paced_breathing_vagal_boost_01 = 0.0f; // [0, 1] vagal parasympathetic boost from 4-7-8 breathing
};

/// Loop 3: Carotid/aortic baroreflex, orthostatic adaptation & mammalian diving reflex.
struct CardioBaroreflexState {
  float heart_rate_bpm = 68.0f;             // [38.0, 205.0] bpm
  float stroke_volume_ml = 76.0f;           // [25.0, 145.0] mL
  float cardiac_output_l_min = 5.17f;       // [1.5, 24.0] L/min
  float systolic_bp_mmhg = 114.0f;          // [55.0, 225.0] mmHg
  float diastolic_bp_mmhg = 74.0f;          // [32.0, 130.0] mmHg
  float map_mmhg = 87.3f;                   // [42.0, 165.0] mmHg mean arterial pressure
  float map_setpoint_mmhg = 88.0f;          // Age-adjusted baroreflex MAP setpoint (mmHg)
  float svr_scale = 1.0f;                   // [0.45, 2.50] systemic vascular resistance multiplier
  float venous_pooling_ml = 520.0f;         // [0.0, 850.0] mL dependent lower-limb venous blood pool
  float baroreflex_hr_delta_bpm = 0.0f;     // [-20.0, +42.0] bpm active baroreflex HR compensation
  float baroreflex_svr_comp_01 = 0.0f;      // [0, 1] baroreflex arteriolar/venous constriction
  float orthostatic_dizziness_01 = 0.0f;    // [0, 1] transient presyncopal cerebral hypoperfusion
  float diving_reflex_01 = 0.0f;            // [0, 1] trigeminal cold-face diving reflex activation
  float diving_bradycardia_bpm = 0.0f;      // [-22.0, 0.0] bpm vagal bradycardia shift
};

/// Loop 4: Ocular tear film, spontaneous blinking, reflex lacrimation & PLR.
struct OcularRegulationState {
  float tear_film_thickness_um = 7.0f;      // [0.5, 7.5] um precorneal tear film (7.0 um fresh)
  float blink_pulse_01 = 0.0f;              // [0, 1] ~150 ms eyelid closure pulse
  bool blink_triggered = false;             // Edge flag: blink initiated during this step
  uint32_t blink_count = 0u;                // Cumulative blink count
  float blink_rate_per_min = 14.0f;         // Smoothed instantaneous blink rate (/min)
  float reflex_tear_rate_ml_min = 0.0024f;  // [0.001, 0.80] mL/min basal + reflex/emotional tears
  float tear_overflow_01 = 0.0f;            // [0, 1] epiphora cheek overflow intensity
  float pupil_diameter_mm = 3.55f;          // [2.0, 7.8] mm live optical pupil diameter
  float pupil_target_mm = 3.55f;            // [2.0, 7.8] mm steady-state target diameter
};

/// Loop 5: Airway & oropharyngeal protective reflexes (saliva swallow, sneeze, cough).
struct AirwayReflexState {
  float oral_saliva_pool_ml = 0.70f;        // [0.25, 2.50] mL oral salivary pool (~1.3 mL triggers swallow)
  float saliva_rate_ml_min = 0.45f;         // [0.08, 2.20] mL/min live salivary secretion rate
  bool swallow_trigger = false;             // Edge flag: subconscious swallow fired this step
  float swallow_pulse_01 = 0.0f;            // [0, 1] pharyngeal swallow wave envelope
  uint32_t swallow_count = 0u;              // Cumulative swallows
  SneezePhase sneeze_phase = SneezePhase::Idle;
  float sneeze_aerosol_burst_01 = 0.0f;     // [0, 1] explosive nasal aerosol/droplet expulsion pulse
  float sneeze_mucus_burst_ml = 0.0f;       // [0, 0.6] mL nasal mucus burst during expulsion
  uint32_t sneeze_count = 0u;               // Cumulative sneezes
  bool cough_trigger = false;               // Edge flag: airway cough fired this step
  float cough_pulse_01 = 0.0f;              // [0, 1] active cough pulse envelope
  float intrathoracic_pressure_cmh2o = 0.0f;// Peak positive intrathoracic spike during cough/sneeze
  uint32_t cough_count = 0u;                // Cumulative coughs
};

/// Loop 6: Fluid-electrolyte osmoregulation, ADH, thirst & renal diuresis.
struct OsmoregulationState {
  float hydration_01 = 0.65f;               // [0, 1] live systemic hydration index
  float plasma_osmolality_mosm = 287.0f;    // [275.0, 310.0] mOsm/kg plasma osmolality
  float adh_level_01 = 0.42f;               // [0, 1] posterior pituitary ADH / arginine vasopressin
  float thirst_drive_01 = 0.08f;            // [0, 1] hypothalamic osmoreceptor thirst urge
  float urine_production_ml_min = 1.15f;    // [0.4, 8.0] mL/min renal urine output rate
  float urine_osmolarity_mosm = 580.0f;     // [100.0, 1150.0] mOsm/kg urinary concentration
  float urine_optical_concentration_01 = 0.46f; // [0, 1] normalized amber tint driver for rendering
  float gastric_water_pool_ml = 0.0f;       // Unabsorbed ingested water currently in GI tract (mL)
  float cumulative_water_intake_ml = 0.0f;  // Cumulative ingested water (mL)
  float cumulative_water_loss_ml = 0.0f;    // Cumulative sweat + respiratory + urine loss (mL)
};

/// Loop 7: Postural micro-sway, stance weight-shifting, micro-gaze & stretch urge.
struct PosturalIdleState {
  float sway_x_mm = 0.0f;                   // Mediolateral center-of-pressure micro-sway (mm)
  float sway_z_mm = 0.0f;                   // Anteroposterior center-of-pressure micro-sway (mm)
  float postural_sway_pause_01 = 0.0f;      // [0, 1] brief steadying pause during orthostatic dizziness
  float stance_bias_lr = 0.0f;              // [-1, +1] weight distribution (-1 Left, +1 Right)
  float micro_gaze_yaw_deg = 0.0f;          // Subtle involuntary horizontal fixation/saccade offset (deg)
  float micro_gaze_pitch_deg = 0.0f;        // Subtle involuntary vertical fixation/saccade offset (deg)
  float stationary_duration_s = 0.0f;       // Elapsed stationary standing/sitting duration (s)
  float posture_stiffness_01 = 0.0f;        // [0, 1] musculoskeletal static-posture stiffness
  float stretch_urge_01 = 0.0f;             // [0, 1] conscious urge to stretch/shift (>25 min)
};

/// Loop 8: Nociception, pain withdrawal reflex, wound guarding & itch-scratch control.
struct NociceptionRegulationState {
  bool withdrawal_flinch_trigger = false;   // Edge flag: spinal nociceptive withdrawal triggered
  float withdrawal_flinch_01 = 0.0f;        // [0, 1] acute withdrawal flinch envelope
  uint32_t flinch_count = 0u;               // Cumulative withdrawal flinches
  float acute_pain_01 = 0.0f;               // [0, 1] integrated acute pain intensity
  float wound_guarding_01 = 0.0f;           // [0, 1] protective muscle bracing / antalgic guarding
  float itch_urge_01 = 0.0f;                // [0, 1] integrated pruritic itch drive
  float scratch_impulse_01 = 0.0f;          // [0, 1] net motor scratch drive after self-control
  bool scratch_suppressed = false;          // True when itching is consciously suppressed
};

/// Loop 9: Autonomic sympathetic/parasympathetic balance, adrenaline & HPA cortisol.
struct AutonomicBalanceState {
  float sympathetic_tone_01 = 0.22f;        // [0, 1] systemic sympathetic neural tone
  float parasympathetic_vagal_tone_01 = 0.56f; // [0, 1] vagal parasympathetic recovery tone
  float cortisol_01 = 0.35f;                // [0, 1] HPA-axis cortisol (circadian + stress)
  float adrenaline_01 = 0.08f;              // [0, 1] adrenal medullary epinephrine surge
  float autonomic_balance_index = 0.34f;    // [-1, +1] parasympathetic - sympathetic
};

/// Loop 10: Borbely two-process circadian & sleep-wake homeostasis.
struct CircadianSleepState {
  float time_of_day_hours = 10.0f;          // [0, 24) solar local hour
  float adenosine_sleep_pressure_01 = 0.14f;// [0, 1] Process S homeostatic sleep pressure
  float melatonin_01 = 0.02f;               // [0, 1] Process C pineal melatonin (light-suppressed)
  float circadian_core_temp_offset_c = -0.05f; // [-0.45, +0.30] deg C circadian setpoint offset
  float eyelid_droop_01 = 0.0f;             // [0, 1] fatigue-driven ptosis/droop (1.0 asleep)
  bool yawn_trigger = false;                // Edge flag: spontaneous yawn initiated this step
  float yawn_pulse_01 = 0.0f;               // [0, 1] active ~5.5 s yawn envelope
  uint32_t yawn_count = 0u;                 // Cumulative yawns
  float yawn_rate_per_hour = 0.6f;          // Live expected spontaneous yawn frequency (/hr)
  float continuous_wake_hours = 2.0f;       // Continuous awake duration (hours)
  float continuous_sleep_hours = 0.0f;      // Continuous sleep duration (hours)
  bool is_sleeping = false;
};

/// Complete evaluated snapshot across all 10 self-regulation systems.
struct SelfRegulationSnapshot {
  float evaluated_age_years = 23.0f;
  BiologicalSex evaluated_sex = BiologicalSex::Female;
  float elapsed_time_s = 0.0f;

  ThermoregulationState thermo{};
  RespiratoryRegulationState resp{};
  CardioBaroreflexState cardio{};
  OcularRegulationState ocular{};
  AirwayReflexState airway{};
  OsmoregulationState osmo{};
  PosturalIdleState posture{};
  NociceptionRegulationState nociception{};
  AutonomicBalanceState autonomic{};
  CircadianSleepState sleep{};
};

/// Stateful closed-loop whole-body human physiological & behavioral self-regulation engine.
class HumanSelfRegulationEngine {
 public:
  HumanSelfRegulationEngine() noexcept;

  /// Resets all 10 regulatory loops to healthy adult resting equilibrium.
  void reset(
      float initial_hydration_01 = 0.65f,
      float initial_time_of_day_hours = 10.0f,
      PostureMode initial_posture = PostureMode::Standing) noexcept;

  /// Genome-calibrated reset honoring adult age [18..95], sex, height, and metabolic hydration.
  void reset(
      const BodyGenome& genome,
      float initial_time_of_day_hours = 10.0f) noexcept;

  /// Directly sets systemic hydration state [0..1] (re-syncs ECF/ICF water, osmolality & ADH).
  void set_hydration_level(float hydration_01) noexcept;

  /// Delivers an immediate oral water bolus (mL) into the gastric-intestinal absorption pool.
  void ingest_water(float volume_ml) noexcept;

  /// Advances all 10 coupled closed-loop self-regulation systems by `dt_s` seconds.
  const SelfRegulationSnapshot& step(const SelfRegulationInput& in, float dt_s) noexcept;

  /// Genome-coupled overload syncing adult age [18..95], sex, stature & fat fraction from `genome`.
  const SelfRegulationSnapshot& step(
      const BodyGenome& genome,
      const SelfRegulationInput& in,
      float dt_s) noexcept;

  /// Returns the latest evaluated snapshot across all 10 regulatory loops.
  [[nodiscard]] const SelfRegulationSnapshot& state() const noexcept { return state_; }

  /// Total elapsed simulation time (s) since construction or last `reset()`.
  [[nodiscard]] float elapsed_time_s() const noexcept { return elapsed_s_; }

 private:
  void sync_derived_osmolality_and_renal(float age_01, float blood_loss_ml, float dt_s, bool instant) noexcept;
  void step_single(const SelfRegulationInput& in, float dt_s, bool macro_mode) noexcept;

  // Internal continuous integrators & reflex timers
  float elapsed_s_ = 0.0f;
  float mass_kg_ = 63.0f;
  float height_m_ = 1.74f;
  float age_years_ = 23.0f;
  bool is_male_ = false;

  // Loop 1 internal effectors
  float thermo_sweat_state_ = 0.0f;
  float thermo_shiver_state_ = 0.0f;
  float thermo_pilo_state_ = 0.0f;
  float thermo_vasodil_state_ = 0.0f;
  float thermo_vasoconstr_state_ = 0.0f;

  // Loop 2 internal respiratory timers
  float sigh_timer_s_ = 0.0f;
  float sigh_next_interval_s_ = 305.0f;
  float sigh_active_rem_s_ = 0.0f;
  float recovery_gasp_rem_s_ = 0.0f;
  float paced_cycle_s_ = 0.0f;

  // Loop 3 internal baroreflex & posture tracking
  PostureMode last_posture_ = PostureMode::Standing;
  float time_since_posture_change_s_ = 100.0f;
  float venous_pool_comp_ml_ = 520.0f;
  float baro_hr_comp_bpm_ = 0.0f;
  float baro_svr_comp_01_ = 0.0f;
  float dizziness_state_ = 0.0f;
  float diving_state_ = 0.0f;

  // Loop 4 internal ocular timers
  float blink_active_rem_s_ = 0.0f;
  float blink_refractory_s_ = 0.0f;
  float time_since_last_blink_s_ = 0.0f;
  float reflex_tear_drive_ = 0.0f;

  // Loop 5 internal airway reflex states
  float swallow_active_rem_s_ = 0.0f;
  float nasal_irrit_accum_ = 0.0f;
  float sneeze_phase_rem_s_ = 0.0f;
  float sneeze_refractory_s_ = 0.0f;
  float airway_irrit_accum_ = 0.0f;
  float cough_active_rem_s_ = 0.0f;
  float cough_refractory_s_ = 0.0f;

  // Loop 6 internal 2-compartment water balance (ECF + ICF + gastric pool)
  float ecf_ref_ml_ = 12600.0f;
  float ecf_water_delta_ml_ = 0.0f;
  float icf_water_delta_ml_ = 0.0f;
  float gastric_water_ml_ = 0.0f;
  float oropharyngeal_relief_01_ = 0.0f;

  // Loop 7 internal postural weight-shift oscillator
  float stance_shift_timer_s_ = 0.0f;
  float stance_shift_interval_s_ = 28.0f;
  float stance_target_lr_ = 0.58f;
  float stance_current_lr_ = 0.0f;

  // Loop 8 internal nociception states
  float prev_pain_input_ = 0.0f;
  float flinch_active_rem_s_ = 0.0f;
  float flinch_cooldown_s_ = 0.0f;

  // Loop 10 internal yawn timer
  float yawn_accum_ = 0.0f;
  float yawn_active_rem_s_ = 0.0f;

  SelfRegulationSnapshot state_{};
};

/// Evaluates the periodic circadian core-temperature offset (deg C) at solar hour `hour_0_24`
/// (-0.45 C nadir near 04:00, +0.30 C peak near 18:00).
[[nodiscard]] float evaluate_circadian_core_temp_offset_c(float hour_0_24) noexcept;

/// Evaluates Severinghaus oxyhemoglobin saturation [0..1] from PaO2 (mmHg), PaCO2 (mmHg), and core temp (C).
[[nodiscard]] float evaluate_severinghaus_spo2(
    float pao2_mmhg,
    float paco2_mmhg = 40.0f,
    float core_temp_c = 37.0f) noexcept;

/// Maps live self-regulation state cleanly into `AutonomicArousalInput` without duplicating arousal logic.
[[nodiscard]] AutonomicArousalInput couple_to_autonomic_arousal_input(
    const SelfRegulationInput& reg_in,
    const SelfRegulationSnapshot& snap,
    const AutonomicArousalInput& base = {}) noexcept;

/// Maps live self-regulation state cleanly into `BioFluidPhysiologyInput`.
[[nodiscard]] BioFluidPhysiologyInput couple_to_biofluid_input(
    const SelfRegulationInput& reg_in,
    const SelfRegulationSnapshot& snap,
    const BioFluidPhysiologyInput& base = {}) noexcept;

/// Applies live self-regulation cardiovascular & cutaneous perfusion state onto `SystemicVascularState`,
/// conserving total cardiac output across all 8 regional vascular beds.
void apply_to_systemic_hemodynamics(
    const SelfRegulationSnapshot& snap,
    SystemicVascularState& vascular) noexcept;

/// Synchronizes live core temperature, metabolic exertion, sweat rate & dermal perfusion into `BodyGenome::physiology`.
void sync_to_body_genome_physiology(
    const SelfRegulationSnapshot& snap,
    PhysiologicalState& genome_phys) noexcept;

}  // namespace bs::physiology
