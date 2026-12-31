// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Complete Human Self-Regulation Engine (Loops 21-32):
 * Local Organ Myogenic/Metabolic Autoregulation, Somatic Nerve & Tissue Pressure
 * Defense, Mucociliary/Nasal/Ocular/Hiccup Clearing, GI Flatus & Reflux Posture
 * Regulation, Sensory Adaptation, Chemical Bio-Barriers, Emotional Lacrimation,
 * Ultradian 90-Minute Focus (BRAC), and Proactive Allostasis Planning.
 *
 * Namespace: `bs::physiology` (strictly adult human ages 18.0..95.0 years).
 * Units: 1:1 SI and clinical units (mmHg, mL/min, mL/100g/min, pH, deg C, s,
 *        mL, lux, W, Pa*s/L, mmol/L, Wood units).
 *
 * Biophysical & clinical references:
 *   - Lassen (1959, Physiol Rev) & Willie et al. (2014, J Physiol): Cerebral
 *     myogenic autoregulation plateau (MAP 60..150 mmHg, CBF ~50 mL/100g/min)
 *     and arterial PaCO2 cerebrovascular reactivity.
 *   - Cupples & Braam (2007, Am J Physiol Renal): Renal myogenic + macula densa
 *     tubuloglomerular feedback (TGF) stabilizing GFR (~105 mL/min) across
 *     MAP 80..180 mmHg.
 *   - Saltin et al. (1998) & Laughlin et al. (2012, Compr Physiol): Active
 *     skeletal muscle functional hyperemia (up to 16x resting) vs sympathetic
 *     splanchnic shunt (-55%).
 *   - Euler & Liljestrand (1946): Hypoxic pulmonary vasoconstriction (HPV).
 *   - Krauchi et al. (1999, Nature) & Heller (2005): Glabrous plantar AVA
 *     heat dissipation ("foot-out-of-duvet" nocturnal thermoregulation).
 *   - Schwellnus et al. (2009): Exercise-associated muscle cramp & Golgi tendon
 *     organ (Ib afferent) counter-stretch autogenic inhibition.
 *   - Khoury et al. (1999, Am J Gastroenterol): Left lateral decubitus vs supine
 *     postprandial gastroesophageal reflux mechanics.
 *   - Lambers et al. (2006, Int J Cosmet Sci): Adult stratum corneum acid mantle
 *     pH (4.6..5.4) and post-alkaline-wash recovery kinetics (2..6 h).
 *   - Stephan (1940) & Dawes (2003): Oral salivary bicarbonate pH buffering
 *     (6.5..7.2) after acidic/carbohydrate challenge (30..45 min recovery).
 *   - Kleitman (1963): 90-minute ultradian Basic Rest-Activity Cycle (BRAC).
 *   - Sterling & Eyer (1988) / Sterling (2012): Predictive proactive allostasis.
 *   - Under BS_EDITION_FULL == 1 only: Adult vaginal Lactobacillus acid-pH
 *     barrier (3.8..4.5, Boskey et al. 1999; Ravel et al. 2011) and adult
 *     autonomic tension / oxytocin-prolactin-endorphin resolution cycle
 *     (Kruger et al. 2002; Brody & Kruger 2006). Strictly disabled and zeroed
 *     when BS_EDITION_FULL == 0.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/biofluid_catalog.h"
#include "core/body_params.h"
#include "core/invariants.h"
#include "physiology/systemic_hemodynamics.h"

namespace bs::physiology {

/// Compile-time and runtime query indicating whether FULL-edition adult intimate
/// bio-barrier (vaginal pH) and autonomic resolution models are enabled.
[[nodiscard]] constexpr bool is_complete_intimate_regulation_enabled() noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return true;
#else
  return false;
#endif
}

/// Posture compressing peripheral nerves (peroneal, sciatic, ulnar, radial).
enum class LimbCompressionPosture : uint8_t {
  None = 0u,
  CrossLegged = 1u,
  DeepSquat = 2u,
  SittingOnFoot = 3u,
  ArmUnderHead = 4u,
};

/// Decubitus body orientation during rest or sleep.
enum class SleepDecubitusSide : uint8_t {
  Supine = 0u,
  LeftLateral = 1u,
  RightLateral = 2u,
  Prone = 3u,
};

/// Somatic micro-relief protective actions (nerve perfusion, sleep turning, cramp).
enum class SomaticReliefAction : uint8_t {
  None = 0u,
  UncrossAndShakeLimb = 1u,
  CalfVenousPump = 2u,
  RollOverInSleep = 3u,
  KickFootOutForCooling = 4u,
  DorsiflexCounterStretchAndMassage = 5u,
};

/// Airway, nasal, ocular rheum, and diaphragmatic clearing reflex actions.
enum class ClearingAction : uint8_t {
  None = 0u,
  ClearThroat = 1u,
  SwallowPhlegm = 2u,
  SniffBack = 3u,
  BlowNoseWithTissue = 4u,
  WipeMorningEyeRheum = 5u,
  HoldBreathOrSipWater = 6u,
};

/// Trunk posture governing gastroesophageal junction (GEJ) acid-reflux risk.
enum class GiPostureKind : uint8_t {
  Upright = 0u,
  Sitting = 1u,
  LyingSupineFlat = 2u,
  LyingLeftLateral = 3u,
  LyingRightLateral = 4u,
  LyingProne = 5u,
  ProppedUp30Deg = 6u,
};

/// Behavioral GI comfort self-regulation actions.
enum class GiComfortAction : uint8_t {
  None = 0u,
  ConsciousSphincterHold = 1u,
  ReleaseFlatusPrivate = 2u,
  TurnLeftLateralOrPropUp = 3u,
};

/// Protective sensory defense reflexes against glare or noxious fumes.
enum class SensoryDefenseAction : uint8_t {
  None = 0u,
  SquintAndShieldEyes = 1u,
  HoldBreathAndVentilate = 2u,
};

/// Ultradian 90-minute focus cycle behavioral prompt.
enum class UltradianAction : uint8_t {
  None = 0u,
  TakeMicroBreakStretchHydrate = 1u,
};

/// Adult autonomic arousal tension resolution pathway (FULL edition only).
enum class AdultResolutionMode : uint8_t {
  Disabled = 0u,
  Idle = 1u,
  CognitiveBreathDownDistraction = 2u,
  PrivateAutonomicResolution = 3u,
};

/// Anticipated upcoming activity driving proactive allostasis planning.
enum class UpcomingActivityKind : uint8_t {
  None = 0u,
  GymnasticsOrSplitsInversion = 1u,
  IntenseWorkout = 2u,
  GoingToSleep = 3u,
  OutdoorColdExposure = 4u,
  LongCommuteOrMeeting = 5u,
  StudyFocusBlock = 6u,
};

/// Proactive allostatic actions taken before physiological deficit occurs.
enum class AllostaticActionKind : uint8_t {
  None = 0u,
  PreActivityToiletVoid = 1u,
  PreWorkoutHydration = 2u,
  PreSleepPreventiveToilet = 3u,
  PreSleepBrushTeeth = 4u,
  PreSleepThermalRoomAdjustment = 5u,
  PutOnHoodieOrLayer = 6u,
  UltradianMicroBreakStretch = 7u,
};

inline constexpr size_t kMaxAllostaticActions = 8u;

/// Input for standalone or coupled local organ autoregulation evaluation.
struct OrganAutoregulationInput {
  float age_years = 23.0f;                // Strictly clamped to [18.0, 95.0] years
  BiologicalSex sex = BiologicalSex::Female;
  float map_mmhg = 90.0f;                 // [35.0, 220.0] mmHg mean arterial pressure
  float icp_mmhg = 10.0f;                 // [4.0, 35.0] mmHg intracranial pressure
  float paco2_mmhg = 40.0f;               // [20.0, 75.0] mmHg arterial PaCO2
  float pao2_alveolar_mmhg = 100.0f;      // [35.0, 150.0] mmHg alveolar PO2 (drives HPV)
  float exercise_intensity_01 = 0.0f;     // [0.0, 1.0] active skeletal muscle work intensity
  float metabolic_met = 1.15f;            // [0.85, 18.0] optional MET (auto-blended with intensity)
  float heart_rate_bpm = 68.0f;           // [40.0, 205.0] bpm myocardial rate demand
  float systolic_bp_mmhg = 116.0f;        // [65.0, 230.0] mmHg myocardial afterload demand
  float prandial_state_01 = 0.15f;        // [0.0, 1.0] postprandial splanchnic hyperemia at rest
  float hydration_01 = 0.70f;             // [0.0, 1.0] systemic hydration state
};

/// Loops 21-22: Local organ myogenic & metabolic autoregulation telemetry.
struct OrganAutoregulationState {
  // Cerebral autoregulation (Bayliss myogenic + CO2 reactivity)
  float cerebral_perfusion_pressure_mmhg = 80.0f;  // MAP - ICP (mmHg)
  float cbf_ml_100g_min = 50.0f;                   // Target ~50 mL/100g/min across MAP 60..150 mmHg
  float cerebral_blood_flow_ml_min = 675.0f;       // Whole-brain flow (~1350 g adult brain)
  float cerebral_arteriolar_tone_01 = 0.45f;       // [0..1] Bayliss myogenic constriction state
  bool cerebral_autoreg_intact = true;             // True inside autoregulatory reserve

  // Renal tubuloglomerular feedback (TGF) & myogenic plateau
  float renal_gfr_ml_min = 105.0f;                 // Target ~105 mL/min across MAP 80..180 mmHg
  float renal_blood_flow_ml_min = 1120.0f;         // Total bilateral renal perfusion (mL/min)
  float renal_tgf_afferent_tone_01 = 0.40f;        // [0..1] afferent arteriolar TGF constriction
  bool renal_autoreg_intact = true;                // True inside renal autoregulatory plateau

  // Active skeletal muscle functional hyperemia vs GI splanchnic shunt
  float muscle_flow_multiplier = 1.0f;             // [1.0..16.0x] working muscle vasodilatory gain
  float skeletal_muscle_flow_ml_min = 820.0f;      // Active + resting skeletal muscle flow (mL/min)
  float splanchnic_flow_ml_min = 1300.0f;          // GI + hepatic portal perfusion (mL/min)
  float splanchnic_shunt_reduction_01 = 0.0f;      // [0.0..0.55] sympathetic GI blood shunt fraction

  // Hypoxic pulmonary vasoconstriction (HPV) & coronary metabolic vasodilation
  float hpv_vasoconstriction_01 = 0.0f;            // [0..1] Euler-Liljestrand hypoxic vasoconstriction
  float pulmonary_vascular_resistance_wood = 1.25f;// [1.0..4.5] Wood units
  float mean_pap_mmhg = 14.5f;                     // [10.0..38.0] mmHg mean pulmonary artery pressure
  float coronary_flow_ml_min = 240.0f;             // [160.0..1250.0] mL/min myocardial perfusion
  float coronary_flow_reserve_ratio = 1.0f;        // [0.7..5.0] live flow / resting coronary flow
};

/// Exercise/electrolyte calf & foot muscle cramp reflex state (Golgi tendon defense).
struct CrampReflex {
  bool active = false;
  float risk_01 = 0.0f;                            // [0..1] neuromuscular cramp susceptibility
  float intensity_01 = 0.0f;                       // [0..1] painful involuntary tetanic spasm intensity
  float golgi_tendon_inhibition_01 = 0.0f;         // [0..1] Ib afferent counter-stretch inhibition
  float duration_s = 0.0f;                         // Active cramp duration (s)
  uint32_t cramp_count = 0u;                       // Cumulative cramp episodes
  SomaticReliefAction recommended_action = SomaticReliefAction::None;
};

/// Loops 23-25: Somatic nerve perfusion, sleep pressure relief, AVA cooling & cramp defense.
struct SomaticPressureReliefState {
  // Peripheral nerve compression & paresthesia ("pins & needles")
  float nerve_compression_duration_s = 0.0f;       // Continuous nerve compression time (s)
  float local_nerve_perfusion_01 = 1.0f;           // [0.15..1.0] vasa nervorum perfusion index
  float paresthesia_01 = 0.0f;                     // [0..1] tingling/numbness drive
  bool uncross_and_shake_triggered = false;        // Edge flag: UncrossAndShakeLimb triggered
  float uncross_and_shake_pulse_01 = 0.0f;         // [0..1] active shaking/reperfusion envelope
  uint32_t uncross_shake_count = 0u;               // Cumulative limb uncross/shake events
  bool calf_venous_pump_active = false;            // True during active calf pump reperfusion
  float calf_venous_return_boost_ml_min = 0.0f;    // Transient lower-limb venous return boost (mL/min)

  // Nocturnal/static capillary pressure relief turning
  SleepDecubitusSide sleep_side = SleepDecubitusSide::LeftLateral;
  float static_sleep_posture_s = 0.0f;             // Continuous time in current sleep posture (s)
  float skin_capillary_ischemia_01 = 0.0f;         // [0..1] local bony-prominence capillary ischemia
  bool roll_over_in_sleep_triggered = false;       // Edge flag: subconscious RollOverInSleep fired
  uint32_t sleep_roll_count = 0u;                  // Cumulative nocturnal position rolls

  // Thermal sleep foot-out glabrous plantar AVA cooling
  float foot_out_ava_cooling_01 = 0.0f;            // [0..1] instinctive foot-out-of-duvet deployment
  float ava_heat_dump_w = 0.0f;                    // [0..35 W] plantar AVA radiative/convective dump
  bool foot_out_cooling_active = false;            // True when foot is exposed outside duvet

  // Exercise/electrolyte muscle cramp defense
  CrampReflex cramp{};

  // Highest-priority recommended or triggered somatic action this step
  SomaticReliefAction recommended_action = SomaticReliefAction::None;
};

/// Loops 26-27: Mucociliary escalator, nasal resistance, eye rheum & diaphragmatic hiccups.
struct ClearingReflexState {
  // Bronchial mucociliary escalator (~30 mL/day baseline)
  float ciliary_beat_freq_hz = 13.0f;              // [6.0..16.0] Hz respiratory ciliary beat rate
  float mucociliary_clearance_ml_day = 30.0f;      // [12.0..75.0] mL/day upward airway clearance
  float pharyngeal_mucus_pool_ml = 0.08f;          // [0.0..1.5] mL hypopharyngeal accumulation
  bool clear_throat_triggered = false;             // Edge flag: subtle ClearThroat fired
  bool swallow_phlegm_triggered = false;           // Edge flag: subconscious SwallowPhlegm fired
  uint32_t clear_throat_count = 0u;
  uint32_t swallow_phlegm_count = 0u;

  // Nasal mucus accumulation & Poiseuille airflow resistance
  float nasal_mucus_volume_ml = 0.10f;             // [0.0..5.0] mL anterior/turbinate mucus volume
  float nasal_mucus_viscosity_01 = 0.20f;          // [0..1] 0=watery serous, 1=thick mucoid
  float nasal_airflow_resistance_pa_s_l = 0.22f;   // [0.18..2.2] Pa*s/L total nasal resistance
  float nasal_obstruction_01 = 0.04f;              // [0..1] perceived nasal stuffiness
  bool sniff_back_triggered = false;               // Edge flag: SniffBack fired
  bool blow_nose_triggered = false;                // Edge flag: BlowNoseWithTissue fired
  uint32_t sniff_back_count = 0u;
  uint32_t blow_nose_count = 0u;

  // Overnight medial-canthal eye rheum accumulation & morning wipe
  float eye_rheum_accumulation_01 = 0.0f;          // [0..1] dried mucin/lipid medial canthus crust
  bool wipe_eye_rheum_triggered = false;           // Edge flag: WipeMorningEyeRheum on waking
  uint32_t wipe_eye_rheum_count = 0u;

  // Diaphragmatic hiccups (singultus) & vagal/CO2 clearing
  bool hiccup_active = false;
  float hiccup_drive_01 = 0.0f;                    // [0..1] phrenic reflex arc excitability
  float hiccup_frequency_per_min = 0.0f;           // [0..20] spasms/min when active
  float hiccup_spasm_pulse_01 = 0.0f;              // [0..1] instantaneous diaphragmatic spasm wave
  bool hiccup_spasm_triggered = false;             // Edge flag: individual hiccup spasm this step
  uint32_t hiccup_spasm_count = 0u;
  uint32_t hiccup_resolved_count = 0u;

  ClearingAction recommended_action = ClearingAction::None;
};

/// Loop 28: Colonic fermentation gas (flatus) & post-meal gastroesophageal reflux regulation.
struct GiComfortRegulation {
  // Colonic luminal gas & conscious external anal sphincter (EAS) control
  float flatus_production_ml_min = 0.55f;          // [0.25..2.0] mL/min (~500..1500 mL/day)
  float flatus_volume_ml = 65.0f;                  // [0.0..450.0] mL luminal colonic gas pool
  float colonic_gas_pressure_mmhg = 6.5f;          // [3.0..38.0] mmHg intraluminal pressure
  float flatus_urge_01 = 0.12f;                    // [0..1] recto-anal gas release urge
  float abdominal_bloat_discomfort_01 = 0.08f;     // [0..1] distension discomfort
  float eas_conscious_suppression_01 = 0.0f;       // [0..1] conscious EAS holding in social contexts
  bool flatus_released_this_step = false;          // Edge flag: private release occurred this step
  float last_flatus_release_ml = 0.0f;             // Volume released in last private event (mL)
  uint32_t flatus_release_count = 0u;

  // Post-meal acid reflux & postural LES barrier mechanics
  float les_barrier_pressure_mmhg = 22.0f;         // [6.0..32.0] mmHg effective LES anti-reflux barrier
  float reflux_risk_01 = 0.05f;                    // [0..1] gastroesophageal acid exposure risk
  float heartburn_discomfort_01 = 0.0f;            // [0..1] retrosternal acid discomfort
  bool reflux_correction_triggered = false;        // Edge flag: TurnLeftLateralOrPropUp prompted
  uint32_t reflux_correction_count = 0u;

  GiComfortAction recommended_action = GiComfortAction::None;
};

/// Retinal photopigment bleaching/regeneration & bright-glare squinting reflex.
struct RetinalDarkLightAdaptation {
  float cone_opsin_01 = 0.85f;                     // [0..1] unbleached cone photopigment fraction
  float rhodopsin_unbleached_01 = 0.35f;           // [0..1] unbleached rod rhodopsin fraction
  float dark_adaptation_01 = 0.25f;                // [0..1] overall scotopic dark-adaptation index
  float retinal_sensitivity_log10 = 1.0f;          // [0..4.5] log10 sensitivity gain over bright baseline
  float glare_discomfort_01 = 0.0f;                // [0..1] photophobic bright-glare overload
  float squint_intensity_01 = 0.0f;                // [0..1] orbicularis oculi squinting + hand shielding
  bool squint_and_shield_triggered = false;        // Edge flag: SquintAndShieldEyes triggered
};

/// Cutaneous thermoreceptor rapid adaptation to cold/hot water or ambient shock.
struct ThermalHabituation {
  float reference_skin_temp_c = 33.5f;             // Adapted thermoreceptor baseline (deg C)
  float thermal_habituation_01 = 0.0f;             // [0..1] rapid peripheral receptor adaptation (20..40 s)
  float initial_thermal_shock_01 = 0.0f;           // [0..1] unadapted cold/hot shock magnitude
  float perceived_thermal_shock_01 = 0.0f;         // [0..1] post-adaptation subjective shock/gasp drive
  float cold_gasp_reflex_01 = 0.0f;                // [0..1] acute cold-shower inspiratory gasp drive
};

/// Olfactory sensory neuron habituation vs noxious trigeminal/olfactory escape.
struct OlfactoryAdaptation {
  float olfactory_habituation_01 = 0.0f;           // [0..1] benign odor receptor desensitization
  float perceived_benign_odor_01 = 0.0f;           // [0..1] perceived intensity after habituation
  float perceived_aversive_odor_01 = 0.0f;         // [0..1] trigeminal-backed aversive odor salience
  bool hold_breath_and_ventilate_triggered = false;// Edge flag: HoldBreathAndVentilate triggered
};

/// Loop 29: Unified sensory adaptation state (retinal, thermal, olfactory).
struct SensoryAdaptationState {
  RetinalDarkLightAdaptation retinal{};
  ThermalHabituation thermal{};
  OlfactoryAdaptation olfactory{};
  SensoryDefenseAction recommended_action = SensoryDefenseAction::None;
};

/// Vaginal Lactobacillus acid-barrier homeostasis (strictly active ONLY in FULL edition for adult females).
/// Zeroed with `active == false` in CENSORED builds (`BS_EDITION_FULL == 0`) or non-female subjects.
struct VaginalMicrobiomeBarrierState {
  bool active = false;
  float vaginal_ph = 0.0f;                         // 0.0 when disabled; healthy reproductive 3.8..4.5
  float target_baseline_ph = 0.0f;                 // Estrogen-modulated healthy homeostatic pH target
  float lactobacillus_dominance_01 = 0.0f;         // [0..1] Lactobacillus crispatus/jensenii dominance
  float lactic_acid_buffering_01 = 0.0f;           // [0..1] active epithelial glycogen -> lactic acid buffer
  float estrogen_trophic_index_01 = 0.0f;          // [0..1] adult age-modulated estradiol support
};

/// Adult autonomic arousal tension & oxytocin-prolactin-endorphin resolution cycle.
/// Strictly active ONLY when `BS_EDITION_FULL == 1` (zeroed with `active == false` in CENSORED).
struct AdultAutonomicResolutionState {
  bool active = false;
  AdultResolutionMode mode = AdultResolutionMode::Disabled;
  float autonomic_tension_01 = 0.0f;               // [0..1] residual arousal / vasocongestive tension
  float vasocongestion_01 = 0.0f;                  // [0..1] pelvic/autonomic vasocongestion level
  float detumescence_progress_01 = 0.0f;           // [0..1] post-resolution detumescence completeness
  float oxytocin_01 = 0.0f;                        // [0..1] neurohypophyseal oxytocin calm surge
  float prolactin_01 = 0.0f;                       // [0..1] anterior pituitary prolactin refractory surge
  float endorphin_01 = 0.0f;                       // [0..1] beta-endorphin analgesic/calm surge
  float parasympathetic_rebound_01 = 0.0f;         // [0..1] deep post-resolution vagal calm
  float cortisol_reduction_01 = 0.0f;              // [0..1] acute HPA stress-cortisol attenuation
  float sleep_onset_benefit_01 = 0.0f;             // [0..1] facilitated parasympathetic sleep onset
  uint32_t resolution_cycle_count = 0u;
};

/// Loops 30-31: Chemical bio-barrier pH homeostasis (skin, oral, plus FULL-only intimate barriers).
struct BioBarrierHomeostasis {
  // Skin stratum corneum acid mantle (4.6..5.4 baseline; recovers over 2..6 h after alkaline soap)
  float skin_surface_ph = 4.95f;                   // [4.2..7.8] pH units
  float skin_target_ph = 4.95f;                    // Age-calibrated adult acid-mantle equilibrium
  float acid_mantle_integrity_01 = 0.96f;          // [0..1] lipid/filaggrin proton-barrier integrity
  float acid_mantle_buffering_rate_ph_per_hr = 0.45f; // Live pH recovery rate (pH/hr)
  float transepidermal_water_loss_scale = 1.0f;    // [0.9..1.6] relative TEWL multiplier

  // Oral salivary bicarbonate buffer (6.5..7.2 baseline; recovers within 30..45 min post-acid meal)
  float oral_ph = 6.95f;                           // [4.5..7.6] pH units
  float oral_target_ph = 6.95f;                    // Resting neutral oral pH
  float salivary_bicarbonate_mmol_l = 8.0f;        // [4.0..50.0] mmol/L stimulated HCO3- concentration
  float salivary_buffer_activity_01 = 0.25f;       // [0..1] active parotid/submandibular buffering drive
  float enamel_demineralization_risk_01 = 0.0f;    // [0..1] nonzero when oral_ph < 5.5

  // Strictly FULL-edition guarded adult intimate bio-barrier & resolution cycle
  VaginalMicrobiomeBarrierState vaginal_barrier{};
  AdultAutonomicResolutionState autonomic_resolution{};
};

/// Emotional crying vs reflex corneal tearing & post-cry vagal rebound calming.
struct EmotionalLacrimationState {
  float reflex_tear_rate_ml_min = 0.0024f;         // [0.001..0.45] mL/min watery corneal-irritant tears
  float emotional_tear_rate_ml_min = 0.0f;         // [0.0..0.60] mL/min protein-rich emotional tears
  float tear_protein_enrichment_factor = 1.0f;     // [1.0..1.35] Frey protein enrichment during crying
  float emotional_distress_accum_01 = 0.0f;        // [0..1] integrated emotional load
  bool emotional_crying_active = false;
  float post_cry_vagal_rebound_01 = 0.0f;          // [0..1] parasympathetic calming rebound after crying
  float net_emotional_relief_01 = 0.0f;            // [0..1] subjective distress relief from crying cycle
  uint32_t crying_episode_count = 0u;
};

/// Kleitman 90-minute ultradian Basic Rest-Activity Cycle (BRAC) focus state.
struct UltradianFocusState {
  float brac_cycle_phase_min = 20.0f;              // [0, 90) min phase within 90-min BRAC wave
  float cognitive_alertness_01 = 0.85f;            // [0.25..1.0] ultradian alertness oscillation
  float sustained_focus_duration_min = 0.0f;       // Continuous uninterrupted focus time (min)
  float micro_break_urge_01 = 0.0f;                // [0..1] urge to stand, stretch, look far, hydrate
  bool micro_break_recommended = false;
  uint32_t micro_breaks_completed = 0u;
  UltradianAction recommended_action = UltradianAction::None;
};

/// Input for predictive proactive allostasis planning (`evaluate_allostatic_actions`).
struct AllostasisPlanInput {
  float age_years = 23.0f;                         // Strictly clamped to [18.0, 95.0] years
  UpcomingActivityKind upcoming_activity = UpcomingActivityKind::None;
  float minutes_until_activity = 15.0f;            // [0.0..180.0] min lead time before activity
  float bladder_volume_ml = 80.0f;                 // [0.0..700.0] mL current bladder fill
  float hydration_01 = 0.72f;                      // [0.0..1.0] current systemic hydration
  float oral_hygiene_hours_since_brush = 3.0f;     // [0.0..48.0] h since last toothbrushing
  float oral_ph = 6.95f;                           // [4.5..7.6] current oral pH
  float ambient_temp_c = 21.5f;                    // [-35.0..45.0] deg C current ambient air temp
  float forecast_ambient_temp_c = 21.5f;           // [-35.0..45.0] deg C expected ambient air temp
  float clothing_clo = 0.65f;                      // [0.0..3.5] current clothing insulation (clo)
  float bedroom_temp_c = 19.0f;                    // [10.0..35.0] deg C sleep environment temp
  float duvet_tog = 7.5f;                          // [1.0..15.0] duvet thermal rating (tog)
  float time_of_day_hours = 14.0f;                 // [0.0..24.0) solar hour
  float ultradian_micro_break_urge_01 = 0.0f;      // [0.0..1.0] BRAC break urge
};

/// Single prioritized proactive allostatic recommendation.
struct AllostaticActionItem {
  AllostaticActionKind kind = AllostaticActionKind::None;
  float priority_01 = 0.0f;                        // [0..1] urgency/importance score
  float target_value = 0.0f;                       // Context value (e.g., prehydrate mL or target deg C)
};

/// Loop 32: Proactive allostasis plan anticipating upcoming physiological demands.
struct AllostasisPlan {
  std::array<AllostaticActionItem, kMaxAllostaticActions> actions{};
  uint8_t action_count = 0u;

  bool pre_activity_toilet_void = false;
  bool pre_workout_hydration = false;
  bool pre_sleep_preventive_toilet = false;
  bool pre_sleep_brush_teeth = false;
  bool pre_sleep_thermal_adjustment = false;
  bool put_on_hoodie_or_layer = false;
  bool ultradian_micro_break = false;

  float recommended_prehydrate_ml = 0.0f;          // Recommended pre-activity water intake (mL)
  float recommended_target_clo = 0.65f;            // Recommended clothing insulation before cold drop
  float recommended_bedroom_temp_c = 18.5f;        // Optimal sleep ambient temperature target (deg C)
  float allostatic_readiness_01 = 1.0f;            // [0..1] 1.0 = no unresolved proactive actions

  [[nodiscard]] bool has_action(AllostaticActionKind kind) const noexcept;
};

/// Proactive allostasis planner facade exposing static evaluation helper.
struct AllostasisPlanner {
  [[nodiscard]] static AllostasisPlan evaluate_allostatic_actions(
      const BodyGenome& genome,
      const AllostasisPlanInput& in) noexcept;

  [[nodiscard]] static AllostasisPlan evaluate_allostatic_actions(
      const AllostasisPlanInput& in) noexcept;
};

/// Unified per-step input driving all 12 loops (Loops 21-32) of CompleteHumanSelfRegulation.
struct CompleteSelfRegulationInput {
  // Adult subject profile (strictly clamped to [18.0, 95.0] years)
  float age_years = 23.0f;
  BiologicalSex sex = BiologicalSex::Female;

  // Loops 21-22: Organ autoregulation
  OrganAutoregulationInput organ{};

  // Loops 23-25: Somatic pressure defense, sleep turning, AVA cooling & cramp
  LimbCompressionPosture limb_compression = LimbCompressionPosture::None;
  bool is_sleeping = false;
  bool under_duvet = false;
  float duvet_microclimate_temp_c = 31.5f;         // [18.0..42.0] deg C air under duvet
  float core_temp_c = 36.85f;                      // [34.0..41.0] deg C body core temp
  float electrolyte_balance_01 = 0.85f;            // [0.0..1.0] Na/K/Mg neuromuscular balance
  float muscle_fatigue_01 = 0.10f;                 // [0.0..1.0] calf/foot local fatigue
  float extreme_plantar_pointe_01 = 0.0f;          // [0.0..1.0] forceful plantarflexion/pointe
  SomaticReliefAction active_somatic_relief = SomaticReliefAction::None;

  // Loops 26-27: Mucociliary, nasal, eye rheum & hiccups
  float airway_irritant_01 = 0.0f;                 // [0.0..1.0] dust/smoke particulate load
  float rhinitis_drive_01 = 0.0f;                  // [0.0..1.0] cold air / allergic nasal secretion drive
  float nasal_purulence_01 = 0.0f;                 // [0.0..1.0] thick mucoid/purulent shift
  bool tissue_available = true;                    // Enables BlowNoseWithTissue vs SniffBack
  bool rapid_swallow_event = false;                // Acute aerophagia / rapid swallow trigger
  float gastric_distension_01 = 0.10f;             // [0.0..1.0] stomach gas/carbonation distension
  bool cold_drink_rapid_event = false;             // Sudden cold bolus thermal phrenic trigger
  ClearingAction active_clearing_action = ClearingAction::None;

  // Loop 28: Colonic flatus & post-meal acid reflux
  float fermentable_meal_load_01 = 0.20f;          // [0.0..1.0] dietary fiber/FODMAP fermentation load
  float privacy_01 = 0.50f;                        // [0.0..1.0] 0=crowded social, 1=private room/bathroom
  bool allow_auto_private_flatus = true;           // Automatically releases flatus when private & urgent
  float post_meal_fullness_01 = 0.20f;             // [0.0..1.0] gastric fullness after meal
  float minutes_since_meal = 120.0f;               // [0.0..600.0] min elapsed since last meal
  GiPostureKind gi_posture = GiPostureKind::Upright;

  // Loop 29: Sensory adaptation
  float ambient_illuminance_lux = 300.0f;          // [0.001..100000.0] lux
  bool water_contact_active = false;               // True during shower/immersion
  float water_temp_c = 35.0f;                      // [4.0..48.0] deg C shower/water temperature
  float ambient_odor_01 = 0.0f;                    // [0.0..1.0] benign room/food/perfume odor
  float aversive_odor_01 = 0.0f;                   // [0.0..1.0] noxious/irritant chemical or fume odor

  // Loops 30-31: Chemical bio-barriers (+ FULL-only adult intimate regulation)
  bool alkaline_soap_wash_event = false;           // One-shot alkaline soap wash perturbation
  bool acidic_meal_event = false;                  // One-shot acidic/sugary meal challenge
  float estrogen_level_01 = -1.0f;                 // <0: auto from adult age/sex; >=0: [0..1]
  float autonomic_arousal_tension_01 = 0.0f;       // [0..1] FULL-only adult autonomic tension input
  AdultResolutionMode requested_resolution_mode = AdultResolutionMode::Idle;

  // Loop 32: Emotional crying, ultradian 90-min BRAC & proactive allostasis
  float corneal_irritant_01 = 0.0f;                // [0.0..1.0] onion/smoke/dust reflex tearing
  float emotional_stress_01 = 0.15f;               // [0.0..1.0] prolonged psychological stress
  float sadness_distress_01 = 0.0f;                // [0.0..1.0] emotional sadness/grief drive
  float crying_suppression_01 = 0.25f;             // [0.0..1.0] conscious effort to hold back tears
  bool active_cognitive_focus = false;             // True while doing sustained mental work
  bool taking_micro_break = false;                 // True during 5..15 min ultradian rest/stretch
  AllostasisPlanInput allostasis{};
};

/// Complete evaluated snapshot across Loops 21-32.
struct CompleteSelfRegulationSnapshot {
  float evaluated_age_years = 23.0f;
  BiologicalSex evaluated_sex = BiologicalSex::Female;
  float elapsed_time_s = 0.0f;
  bool intimate_regulation_enabled = is_complete_intimate_regulation_enabled();

  OrganAutoregulationState organ{};
  SomaticPressureReliefState somatic{};
  ClearingReflexState clearing{};
  GiComfortRegulation gi{};
  SensoryAdaptationState sensory{};
  BioBarrierHomeostasis bio_barriers{};
  EmotionalLacrimationState lacrimation{};
  UltradianFocusState ultradian{};
  AllostasisPlan allostasis{};
};

/// Stateful closed-loop engine for Loops 21-32 (`CompleteHumanSelfRegulation`).
class CompleteHumanSelfRegulation {
 public:
  CompleteHumanSelfRegulation() noexcept;

  /// Resets all 12 loops to healthy adult resting equilibrium (age clamped to [18..95]).
  void reset(
      float age_years = 23.0f,
      BiologicalSex sex = BiologicalSex::Female,
      float initial_brac_phase_min = 20.0f) noexcept;

  /// Genome-calibrated reset honoring adult age [18..95] and sex.
  void reset(
      const BodyGenome& genome,
      float initial_brac_phase_min = 20.0f) noexcept;

  /// Advances all 12 loops by `dt_s` seconds using unconditionally stable sub-stepping.
  const CompleteSelfRegulationSnapshot& step(
      const CompleteSelfRegulationInput& in,
      float dt_s) noexcept;

  /// Genome-coupled step syncing adult age [18..95], sex, and metabolic hydration.
  const CompleteSelfRegulationSnapshot& step(
      const BodyGenome& genome,
      const CompleteSelfRegulationInput& in,
      float dt_s) noexcept;

  /// Applies an explicit somatic micro-relief intervention (e.g., UncrossAndShakeLimb,
  /// CalfVenousPump, RollOverInSleep, DorsiflexCounterStretchAndMassage).
  void apply_somatic_relief(SomaticReliefAction action) noexcept;

  /// Applies an explicit airway/nasal/ocular/hiccup clearing intervention.
  void apply_clearing_action(ClearingAction action) noexcept;

  /// Privately releases accumulated colonic gas (`release_fraction_01` in [0.1..1.0]),
  /// returning released volume in mL and relieving intraluminal pressure & discomfort.
  float release_flatus_private(float release_fraction_01 = 0.85f) noexcept;

  /// Perturbs stratum corneum skin pH upward via an alkaline soap wash (target ~6.8 pH).
  void apply_alkaline_soap_wash(float alkalinity_01 = 1.0f) noexcept;

  /// Perturbs oral pH downward via an acidic/sugary meal challenge (target ~5.25 pH).
  void apply_acidic_or_sugary_meal(float acid_sugar_load_01 = 1.0f) noexcept;

  /// Applies an ultradian micro-break (stretch/hydrate) of `duration_min` minutes.
  void apply_ultradian_micro_break(float duration_min = 10.0f) noexcept;

  /// FULL edition only: applies transient alkaline/pH perturbation to adult female vaginal
  /// barrier; strict no-op when BS_EDITION_FULL == 0 or subject is not female.
  void apply_vaginal_ph_perturbation(float delta_ph) noexcept;

  /// FULL edition only: executes cognitive breath-down or private autonomic resolution cycle
  /// (releasing oxytocin/prolactin/endorphins when private); strict no-op in CENSORED.
  void trigger_adult_autonomic_resolution(
      AdultResolutionMode mode,
      float privacy_01 = 1.0f) noexcept;

  /// Returns latest evaluated snapshot.
  [[nodiscard]] const CompleteSelfRegulationSnapshot& state() const noexcept { return state_; }

  /// Total elapsed simulation time (s) since construction or last `reset()`.
  [[nodiscard]] float elapsed_time_s() const noexcept { return elapsed_s_; }

 private:
  void clear_step_edge_flags() noexcept;
  void step_single(const CompleteSelfRegulationInput& in, float dt_s) noexcept;

  float elapsed_s_ = 0.0f;
  float age_years_ = 23.0f;
  BiologicalSex sex_ = BiologicalSex::Female;

  // Internal continuous timers & state integrators
  bool was_sleeping_ = false;
  float uncross_shake_rem_s_ = 0.0f;
  float calf_pump_rem_s_ = 0.0f;
  float hiccup_timer_s_ = 0.0f;
  float hiccup_pulse_rem_s_ = 0.0f;
  float hiccup_hold_s_ = 0.0f;
  float crying_duration_s_ = 0.0f;
  float post_cry_rebound_rem_s_ = 0.0f;
  float thermal_contact_s_ = 0.0f;
  bool prev_water_contact_ = false;
  float benign_odor_exposure_s_ = 0.0f;
  float last_ambient_lux_ = 300.0f;
  float active_cramp_counterstretch_s_ = 0.0f;

  CompleteSelfRegulationSnapshot state_{};
};

/// Instantaneous pure evaluator for Loops 21-22 local organ autoregulation (MAP sweeps & coupling).
[[nodiscard]] OrganAutoregulationState evaluate_organ_autoregulation(
    const OrganAutoregulationInput& in) noexcept;

/// Genome-coupled overload honoring adult age [18..95] and sex from `genome`.
[[nodiscard]] OrganAutoregulationState evaluate_organ_autoregulation(
    const BodyGenome& genome,
    const OrganAutoregulationInput& in) noexcept;

/// Free-function entry point for Loop 32 predictive proactive allostasis planning.
[[nodiscard]] AllostasisPlan evaluate_allostatic_actions(
    const BodyGenome& genome,
    const AllostasisPlanInput& in) noexcept;

/// Free-function overload without BodyGenome (clamps `in.age_years` to [18..95]).
[[nodiscard]] AllostasisPlan evaluate_allostatic_actions(
    const AllostasisPlanInput& in) noexcept;

/// Applies evaluated organ autoregulation flows coherently onto `SystemicVascularState`.
void apply_organ_autoregulation_to_vascular(
    const OrganAutoregulationState& org,
    SystemicVascularState& vascular) noexcept;

/// Synchronizes bio-barrier and airway mucus telemetry into `BioFluidStateMod`.
void sync_complete_regulation_to_biofluid_mod(
    const CompleteSelfRegulationSnapshot& snap,
    BioFluidStateMod& mod) noexcept;

/// Returns canonical ASCII slug for somatic relief actions.
[[nodiscard]] std::string_view somatic_relief_action_name(SomaticReliefAction action) noexcept;

/// Returns canonical ASCII slug for clearing actions.
[[nodiscard]] std::string_view clearing_action_name(ClearingAction action) noexcept;

/// Returns canonical ASCII slug for GI comfort actions.
[[nodiscard]] std::string_view gi_comfort_action_name(GiComfortAction action) noexcept;

/// Returns canonical ASCII slug for proactive allostatic actions.
[[nodiscard]] std::string_view allostatic_action_name(AllostaticActionKind action) noexcept;

}  // namespace bs::physiology
