// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Extended Whole-Body Human Self-Regulation Engine (Loops 11-20, `bs::physiology`,
 * strictly adults 18.0-95.0 years, C++20/C++23, universal FULL=1 & CENSORED=0).
 *
 * Implements ten coupled continuous-time physiological & behavioral homeostatic loops
 * using unconditionally stable exact exponential / affine-ODE integration:
 *   11. Metabolic Glucose-Insulin-Glucagon, Hepatic Glycogen, Ghrelin/Leptin & MMC Borborygmi
 *       (Bergman minimal model kinetics; fasting setpoint ~88 mg/dL).
 *   12. Acid-Base (Henderson-Hasselbalch pH 7.35-7.45), Bicarbonate Buffer, Muscle Lactate,
 *       EPOC Respiratory Compensation & Delayed-Onset Muscle Soreness (DOMS).
 *   13. Immune Defense, Pyrogenic Hypothalamic Fever Setpoint (chills/defervescence sweat),
 *       and 4-Phase Tissue Wound Healing (0-30 days: Hemostasis -> Inflammation ->
 *       Proliferation/Granulation -> Collagen Remodeling).
 *   14. Hematopoiesis, Starling Transcapillary Plasma Refill (6-24 h hemodilution),
 *       and Renal Erythropoietin (EPO) Marrow RBC Restoration (14-35 days).
 *   15. Vestibulo-Ocular Reflex (VOR counter-rotation), Rapid 15 ms Acoustic Stapedius
 *       Reflex Attenuation, and Eustachian Tube Barometric Pressure Equalization (Ear-Pop).
 *   16. Enteric Self-Regulation: Gastrocolic Reflex, Gastric HCl vs Mucosal Bicarbonate-Mucus
 *       Barrier, Aerophagia Eructation (Belching), and Motion/Toxin Nausea -> Hypersalivation
 *       -> Protective Emesis Reflex.
 *   17. Dermal Homeostasis: Self-Limiting UV Melanin Tanning (IPD + Delayed Melanogenesis),
 *       Friction-Induced Palmar/Plantar Callus Thickening, and Epidermal Ceramide Barrier Repair.
 *   18. Musculoskeletal Wolff's Law Adaptation (Hypertrophy / BMD vs Disuse Atrophy) and
 *       Closed-Loop PTH / Calcitonin Serum Calcium Homeostasis (~2.35 mmol/L, [2.15, 2.55]).
 *   19. 28-Day Hypothalamic-Pituitary-Gonadal (HPG) Endocrine Cycle (18-51y cycling with
 *       Day-14 LH surge & Day-21 luteal +0.35 C BBT shift -> postmenopausal decline >51y).
 *       Reproductive-organ menstrual flow and cervical spinnbarkeit outputs are strictly
 *       guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 *   20. Conscious Behavioral, Micro-Grooming & Emotional Self-Regulation (LipLickMoisten,
 *       RubTiredEyes, TuckHairBehindEar, RollNeckAndShoulders, CrackKnuckles, WipeForeheadSweat,
 *       AdjustGarmentStrap, StartleFlinch + CognitiveReappraisal, SocialFacialBlush, FidgetFootTap).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/body_params.h"
#include "physiology/gi_physiology.h"
#include "physiology/systemic_hemodynamics.h"
#include "physiology/wound_hemostasis.h"

namespace bs::physiology {

/// Compile-time query indicating whether FULL-edition reproductive menstrual/cervical outputs exist.
[[nodiscard]] constexpr bool is_extended_reproductive_outputs_enabled() noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return true;
#else
  return false;
#endif
}

/// 4-phase clinical tissue wound healing progression (0..30+ days).
enum class WoundHealingPhase : uint8_t {
  None = 0u,
  Hemostasis = 1u,
  Inflammation = 2u,
  ProliferationGranulation = 3u,
  CollagenRemodeling = 4u,
  Healed = 5u,
};

/// Returns canonical ASCII name for `WoundHealingPhase`.
[[nodiscard]] const char* wound_healing_phase_name(WoundHealingPhase phase) noexcept;

/// General endocrine HPG cycle phase classification (compiled cleanly in BOTH editions).
enum class EndocrineCyclePhase : uint8_t {
  Inactive = 0u,
  EarlyFollicular = 1u,
  LateFollicular = 2u,
  Ovulatory = 3u,
  Luteal = 4u,
  Postmenopausal = 5u,
};

/// Returns canonical ASCII name for `EndocrineCyclePhase`.
[[nodiscard]] const char* endocrine_cycle_phase_name(EndocrineCyclePhase phase) noexcept;

/// Everyday conscious micro-grooming, postural, reflex, and emotional self-regulation actions.
enum class MicroBehaviorKind : uint8_t {
  None = 0u,
  LipLickMoisten = 1u,
  RubTiredEyes = 2u,
  TuckHairBehindEar = 3u,
  RollNeckAndShoulders = 4u,
  CrackKnuckles = 5u,
  WipeForeheadSweat = 6u,
  AdjustGarmentStrap = 7u,
  StartleFlinch = 8u,
  CognitiveReappraisal = 9u,
  SocialFacialBlush = 10u,
  FidgetFootTap = 11u,
};

inline constexpr size_t kMicroBehaviorKindCount = 12u;

/// Returns canonical ASCII name for `MicroBehaviorKind`.
[[nodiscard]] const char* micro_behavior_kind_name(MicroBehaviorKind kind) noexcept;

/// Adult baseline configuration for `ExtendedSelfRegulationEngine` (strictly 18..95 years).
struct ExtendedSelfRegulationConfig {
  float age_years = 23.0f;                  // Clamped strictly to [18.0, 95.0] adult years
  BiologicalSex sex = BiologicalSex::Female;
  float height_m = 1.74f;                   // Adult stature [1.35, 2.25] m
  float body_mass_kg = 62.0f;               // Adult body mass [35.0, 180.0] kg
  float baseline_melanin_01 = 0.08f;        // Baseline epidermal melanin [0.01, 0.46]
  float baseline_hematocrit_01 = -1.0f;     // <0: auto (0.42 F / 0.45 M); else [0.25, 0.56]
  float total_blood_volume_ml = -1.0f;      // <0: auto Nadler scaling (~4300 F / ~5200 M)
  float insulin_sensitivity_01 = 1.0f;      // [0.25, 1.50] peripheral GLUT4 insulin sensitivity
  float baseline_muscle_mass_index = 8.4f;  // ASM/height^2 (kg/m^2)
  float initial_cycle_day = 1.0f;           // [0.0, 28.0) starting HPG cycle day
  bool enable_endocrine_cycle = true;       // Active for adult females (18-51y -> postmenopausal >51y)
  float initial_core_temp_c = 37.0f;        // Initial core body temperature (deg C)
};

/// Builds a physiologically calibrated `ExtendedSelfRegulationConfig` from `BodyGenome`.
[[nodiscard]] ExtendedSelfRegulationConfig make_extended_self_regulation_config(
    const BodyGenome& genome) noexcept;

/// Per-step environmental, metabolic, sensory, immune, and behavioral inputs (all 1:1 SI/clinical units).
struct ExtendedSelfRegulationInput {
  // Loop 11: Metabolic / Meal / Exertion
  float meal_carbs_g = 0.0f;                // Instantaneous carbohydrate bolus ingested this step (g)
  float meal_volume_ml = 0.0f;              // Instantaneous meal volume bolus (mL; <=0 auto from carbs)
  float meal_glycemic_index_01 = 0.65f;     // [0.20, 1.00] modulates intestinal glucose absorption speed
  float metabolic_met = 1.15f;              // [0.85, 20.0] whole-body MET (1.15 rest, >6 anaerobic, 14 sprint)

  // Loop 12: Acid-Base / Muscle Strain
  float eccentric_muscle_strain_01 = -1.0f; // <0: auto from vigorous MET; >=0 explicit [0..1] eccentric load
  float hypoventilation_01 = 0.0f;          // [0..1] optional respiratory depression (0 = normal)

  // Loop 13: Immune / Pyrogen / Wound
  float pathogen_load_01 = 0.0f;            // [0..1] exogenous systemic pyrogenic/infectious drive
  float wound_severity_01 = 0.0f;           // [0..1] >0 initiates or reinforces an acute tissue wound
  float wound_area_cm2 = 2.5f;              // Surface area of newly triggered wound (cm^2)
  float core_temp_override_c = -1.0f;       // <0: internal thermal solver; >=0 external override [32..42.5 C]
  float antipyretic_01 = 0.0f;              // [0..1] antipyretic PGE2 suppression lowering fever setpoint

  // Loop 14: Hemorrhage / Altitude / Hydration
  float acute_hemorrhage_ml = 0.0f;         // Instantaneous blood loss bolus during this step (mL)
  float altitude_m = 0.0f;                  // [0..6000] m hypobaric hypoxia EPO stimulus
  float hydration_01 = 0.70f;               // [0..1] systemic hydration modulating plasma refill reserve

  // Loop 15: Vestibular VOR / Acoustic Stapedius / Eustachian Barometric
  std::array<float, 3> head_omega_rad_s{0.0f, 0.0f, 0.0f};  // Head angular velocity (pitch, yaw, roll) rad/s
  float sound_db = 42.0f;                   // [0..145] dB SPL acoustic level at tympanic membrane
  float ambient_pressure_kpa = 101.325f;    // [45..180] kPa ambient barometric pressure (sea level 101.325)
  float delta_pressure_kpa = 0.0f;          // Optional pressure offset added to ambient_pressure_kpa (kPa)
  bool voluntary_swallow_or_valsalva = false; // Voluntarily opens Eustachian tube faster

  // Loop 16: Enteric / Aerophagia / Motion Sickness / Gastric Irritant
  float swallowed_air_ml = 0.0f;            // Instantaneous swallowed air bolus this step (mL)
  float motion_conflict_01 = 0.0f;          // [0..1] vestibular-visual motion-sickness sensory conflict
  float gastric_toxin_01 = 0.0f;            // [0..1] gastric/CTZ emetogenic toxin stimulus
  float nsaid_or_irritant_01 = 0.0f;        // [0..1] mucosal barrier irritant (NSAIDs/alcohol)

  // Loop 17: Dermal UV / Friction Callus / Humidity / Soap
  float uv_index = 0.0f;                    // [0..15] ambient solar UV index
  float sunscreen_spf = 1.0f;               // [1..100] topical SPF attenuation (1 = unprotected)
  float palm_friction_01 = 0.0f;            // [0..1] repeated palmar shear load (pull-up bar / gymnastics)
  float sole_friction_01 = 0.0f;            // [0..1] repeated plantar shear load (barefoot locomotion)
  float ambient_humidity_01 = 0.48f;        // [0.05..1.0] ambient relative humidity
  float soap_strip_01 = 0.0f;               // [0..1] surfactant epidermal lipid stripping

  // Loop 18: Musculoskeletal Load / Bedrest / Calcium
  float resistance_load_01 = 0.0f;          // [0..1] sustained muscle mechanical loading intensity
  float skeletal_impact_load_01 = 0.0f;     // [0..1] osteogenic impact/weightbearing bone strain
  bool bedrest_or_unloading = false;        // True models immobilization / unloading disuse atrophy
  float dietary_calcium_intake_01 = 0.70f;  // [0..1.5] dietary Ca2+ sufficiency (0.70 = adult RDA)
  float calcium_perturbation_mmol_l = 0.0f; // Optional transient serum Ca2+ shift applied this step (mmol/L)

  // Loop 19: 28-Day Endocrine Cycle
  float cycle_day_override = -1.0f;         // <0: advance internal cycle day by dt_s; >=0 explicit [0..28]
  float chronic_stress_01 = 0.15f;          // [0..1] HPA stress modulating HPG hormone amplitude

  // Loop 20: Conscious Micro-Behavioral & Emotional Triggers
  float lip_moisture_override_01 = -1.0f;   // <0: dynamic internal lip moisture; >=0 explicit [0..1]
  float eye_fatigue_01 = 0.10f;             // [0..1] ocular dryness / visual strain / sleepiness
  float stray_hair_face_01 = 0.0f;          // [0..1] loose stray hair touching cheek/forehead
  float static_neck_load_01 = 0.0f;         // [0..1] sustained static cervical/shoulder posture load
  float forehead_sweat_override_01 = -1.0f; // <0: auto from fever/exercise sweat; >=0 explicit [0..1]
  float slipped_strap_01 = 0.0f;            // [0..1] shoulder/garment strap slippage cue
  float startle_impulse_01 = 0.0f;          // [0..1] acute startle/shock cue
  float social_embarrassment_01 = 0.0f;     // [0..1] social/emotional embarrassment cue
  float boredom_or_urge_01 = 0.0f;          // [0..1] restlessness, boredom, or urge-holding cue
};

/// Loop 11 output: Metabolic glucose-insulin-glucagon, hepatic glycogen, appetite & MMC borborygmi.
struct MetabolicGlucoseState {
  float blood_glucose_mg_dl = 88.0f;        // Fasting setpoint ~88 mg/dL (4.88 mmol/L)
  float blood_glucose_mmol_l = 4.88f;       // blood_glucose_mg_dl / 18.0182
  float insulin_uiu_ml = 6.0f;              // Fasting ~6 uIU/mL -> post-meal ~55-90 uIU/mL
  float insulin_action_01 = 0.06f;          // [0..1] remote interstitial GLUT4 action
  float glucagon_pg_ml = 65.0f;             // Fasting ~65 pg/mL -> rises during prolonged fasting/exercise
  float liver_glycogen_g = 95.0f;           // Hepatic glycogen reserve [0..130 g]
  float stomach_carb_g = 0.0f;              // Unemptied gastric carbohydrate bolus (g)
  float gut_carb_g = 0.0f;                  // Small-intestinal absorbable carbohydrate pool (g)
  float stomach_food_ml = 0.0f;             // Current gastric meal volume (mL)
  float hours_fasted = 4.0f;                // Elapsed fasting hours since last substantial meal
  float ghrelin_01 = 0.35f;                 // [0..1] orexigenic hunger drive
  float leptin_satiety_01 = 0.40f;          // [0..1] post-meal satiety drive
  float hypoglycemic_tremor_01 = 0.0f;      // [0..1] adrenergic tremor when glucose < 68 mg/dL
  float hypoglycemic_weakness_01 = 0.0f;    // [0..1] neuroglycopenic weakness when glucose < 68 mg/dL
  float mmc_phase_01 = 0.0f;                // [0..1) 90-min Migrating Motor Complex phase
  bool borborygmi_event = false;            // True on step when fasting MMC stomach growling fires
  float borborygmi_intensity_01 = 0.0f;     // [0..1] audible peristaltic growl amplitude
  uint32_t borborygmi_count = 0u;           // Cumulative fasting stomach-growling events
};

/// Loop 12 output: Acid-base Henderson-Hasselbalch pH, bicarbonate buffer, lactate, EPOC & DOMS.
struct AcidBaseLactateState {
  float blood_lactate_mmol_l = 0.90f;       // Resting ~0.9 -> intense sprint 8-14+ mmol/L
  float bicarbonate_mmol_l = 24.0f;         // Plasma HCO3- [10..32 mmol/L]
  float paco2_mmhg = 40.0f;                 // Arterial PaCO2 [22..60 mmHg]
  float arterial_ph = 7.40f;                // Henderson-Hasselbalch pH (normal 7.35-7.45; sprint ~7.22)
  float base_excess_mmol_l = 0.0f;          // Standard base excess (mEq/L)
  float epoc_ventilation_drive_01 = 0.0f;   // [0..1] compensatory respiratory EPOC drive
  float minute_ventilation_l_min = 6.5f;    // Effective pulmonary ventilation (L/min)
  float oxygen_debt_l = 0.0f;               // Accumulated post-exercise O2 debt (L)
  float renal_hco3_recovery_01 = 0.0f;      // [0..1] renal bicarbonate regeneration effort
  float muscle_microtrauma_01 = 0.0f;       // [0..1] eccentric myofibrillar disruption state
  float doms_01 = 0.0f;                     // [0..1] delayed-onset muscle soreness (peaks ~24-48 h)
};

/// Loop 13 output: Immune defense, pyrogenic hypothalamic fever setpoint & 4-phase wound healing.
struct ImmuneFeverHealingState {
  float pathogen_burden_01 = 0.0f;          // [0..1] active systemic infectious burden
  float neutrophil_activity_01 = 0.08f;     // [0..1] acute innate neutrophil activation
  float macrophage_activity_01 = 0.10f;     // [0..1] phagocytic & pro-resolving macrophage activation
  float cytokine_pyrogen_01 = 0.0f;         // [0..1] IL-1/IL-6/PGE2 pyrogenic signal
  float hypothalamic_setpoint_c = 37.0f;    // Thermoregulatory setpoint (37.0 -> 39.0 C in fever)
  float core_temp_c = 37.0f;                // Tracked core temperature (deg C)
  float fever_chills_shivering_01 = 0.0f;   // [0..1] chills/rigors while core < setpoint
  float fever_breaking_sweat_01 = 0.0f;     // [0..1] defervescence diaphoresis while core > setpoint
  float local_erythema_01 = 0.0f;           // [0..1] inflammatory hyperemia
  float local_edema_01 = 0.0f;              // [0..1] local vascular-leakage tissue swelling

  // 4-Phase Tissue Wound Healing (0..30+ days)
  bool wound_active = false;
  WoundHealingPhase wound_phase = WoundHealingPhase::None;
  float wound_age_days = 0.0f;              // Elapsed healing time since injury (days)
  float wound_severity_01 = 0.0f;           // Initial injury severity [0..1]
  float wound_area_cm2 = 0.0f;              // Residual open wound area (cm^2)
  float wound_closure_01 = 1.0f;            // [0..1] epithelial closure fraction (0 open -> 1 closed)
  float granulation_tissue_01 = 0.0f;       // [0..1] proliferative vascular granulation bed
  float scar_maturity_01 = 0.0f;            // [0..1] collagen Type III->I remodeling & tensile maturity
};

/// Loop 14 output: Hematopoiesis, Starling transcapillary plasma refill & renal EPO erythropoiesis.
struct HematopoiesisEpoState {
  float baseline_blood_volume_ml = 4300.0f; // Adult baseline TBV (mL)
  float baseline_hematocrit_01 = 0.42f;     // Adult baseline Hct
  float total_blood_volume_ml = 4300.0f;    // Current circulating blood volume (mL)
  float plasma_volume_ml = 2494.0f;         // Current circulating plasma volume (mL)
  float rbc_volume_ml = 1806.0f;            // Current circulating red blood cell mass (mL)
  float hematocrit_01 = 0.42f;              // rbc_volume_ml / total_blood_volume_ml
  float hemoglobin_g_dl = 13.9f;            // Estimated hemoglobin (~Hct * 33.1 g/dL)
  float starling_refill_rate_ml_hr = 0.0f;  // Instantaneous interstitial-to-plasma refill (mL/h)
  float cumulative_blood_loss_ml = 0.0f;    // Total acute hemorrhage applied (mL)
  float epo_miu_ml = 10.0f;                 // Renal erythropoietin (normal ~10 -> anemia 40-180 mIU/mL)
  float marrow_erythropoiesis_01 = 0.20f;   // [0..1] normalized bone-marrow erythroid drive
  float reticulocyte_pct = 1.0f;            // Peripheral reticulocyte count (normal ~1% -> 4-7%)
  float rbc_production_ml_day = 15.0f;      // Current bone-marrow RBC production rate (mL/day)
};

/// Loop 15 output: Vestibulo-Ocular Reflex (VOR), acoustic stapedius reflex & Eustachian ear-pop.
struct VestibularAcousticState {
  std::array<float, 3> head_omega_rad_s{0.0f, 0.0f, 0.0f};      // Last input head omega (rad/s)
  std::array<float, 3> vor_eye_omega_rad_s{0.0f, 0.0f, 0.0f};   // Counter-rotating eye velocity (rad/s)
  std::array<float, 3> vor_eye_omega_deg_s{0.0f, 0.0f, 0.0f};   // Counter-rotating eye velocity (deg/s)
  float vor_yaw_gain = 0.98f;               // Effective horizontal VOR gain (~0.98 young adult)
  float stapedius_contraction_01 = 0.0f;    // [0..1] middle-ear stapedius muscle contraction
  float stapedius_attenuation_db = 0.0f;    // [0..20 dB] ossicular sound attenuation protecting cochlea
  float cochlear_effective_db = 42.0f;      // Post-stapedius acoustic level reaching cochlea (dB SPL)
  float middle_ear_pressure_kpa = 101.325f; // Tympanic cavity pressure (kPa)
  float tympanic_pressure_delta_kpa = 0.0f; // middle_ear - ambient pressure (kPa)
  float ear_fullness_01 = 0.0f;             // [0..1] subjective tympanic stretch/fullness
  bool eustachian_pop_trigger = false;      // True on step when Eustachian equalization pop occurs
  uint32_t eustachian_pop_count = 0u;       // Cumulative Eustachian ear-pop events
};

/// Loop 16 output: Gastrocolic reflex, gastric HCl/mucus barrier, belching & nausea/emesis defense.
struct EntericSelfRegState {
  float gastrocolic_urge_boost_01 = 0.0f;   // [0..1] postprandial colonic motility & urge boost
  float gastric_ph = 1.80f;                 // Fasting ~1.8 -> buffered ~3.5 post-meal
  float mucosal_barrier_01 = 0.92f;         // [0..1] gastric bicarbonate-mucus protective barrier
  float mucosal_acid_stress_01 = 0.0f;      // [0..1] mucosal irritation when barrier is impaired
  float gastric_gas_ml = 45.0f;             // Fundic air bubble volume (mL)
  bool eructation_trigger = false;          // True on step when TLESR belch vents excess gastric gas
  uint32_t eructation_count = 0u;           // Cumulative belching events
  float nausea_01 = 0.0f;                   // [0..1] integrated motion-sickness / CTZ nausea state
  float nausea_saliva_boost = 0.0f;         // [0..3.5] prodromal hypersalivation multiplier boost (+0..+3.5x)
  float effective_saliva_ml_min = 0.40f;    // Basal 0.40 -> up to ~1.80 mL/min during severe nausea
  bool emesis_trigger = false;              // True on step when protective vomiting reflex fires
  uint32_t emesis_count = 0u;               // Cumulative emesis events
  float last_emesis_ejected_ml = 0.0f;      // Gastric volume emptied by most recent emesis (mL)
};

/// Loop 17 output: UV melanin tanning, palmar/plantar callus thickening & lipid barrier repair.
struct DermalHomeostasisState {
  float immediate_pigment_darkening_01 = 0.0f; // [0..1] transient UVA photo-oxidation darkening
  float melanin_tan_gain_01 = 0.0f;         // [0..0.32] delayed facultative melanogenesis gain
  float effective_melanin_01 = 0.08f;       // baseline_melanin_01 + melanin_tan_gain_01
  float dermal_uv_penetration_01 = 0.70f;   // [0..1] self-limited fraction of UV penetrating epidermis
  float uv_erythema_sunburn_01 = 0.0f;      // [0..1] acute UV phototoxic erythema
  float palm_callus_mm = 0.45f;             // Palmar stratum corneum thickness (0.45 -> 2.20 mm)
  float sole_callus_mm = 0.85f;             // Plantar stratum corneum thickness (0.85 -> 3.20 mm)
  float palm_blister_risk_01 = 0.0f;        // [0..1] acute palmar friction blister risk (lowered by callus)
  float sole_blister_risk_01 = 0.0f;        // [0..1] acute plantar friction blister risk (lowered by callus)
  float lipid_barrier_01 = 0.92f;           // [0..1] epidermal ceramide/cholesterol/FFA barrier integrity
  float ceramide_synthesis_drive_01 = 0.08f;// [0..1] compensatory lamellar-body lipid repair drive
  float tewl_g_m2_h = 6.2f;                 // Transepidermal water loss g/(m^2*h)
};

/// Loop 18 output: Musculoskeletal Wolff's Law adaptation & PTH/Calcitonin serum calcium regulation.
struct MusculoskeletalCalciumState {
  float muscle_mass_gain_01 = 0.0f;         // [-0.35..+0.35] fractional hypertrophy (+) / disuse atrophy (-)
  float effective_muscle_mass_index = 8.4f; // Adapted ASM/height^2 (kg/m^2)
  float bmd_adapt_01 = 0.0f;                // [-0.25..+0.25] Wolff's Law fractional BMD adaptation
  float osteoblast_activity_01 = 0.50f;     // [0..1] bone formation drive
  float osteoclast_activity_01 = 0.50f;     // [0..1] bone resorption drive
  float serum_calcium_mmol_l = 2.35f;       // Tightly regulated around 2.35 mmol/L ([2.15, 2.55])
  float ionized_calcium_mmol_l = 1.175f;    // Free ionized Ca2+ fraction (~50% of total serum Ca)
  float pth_pg_ml = 34.0f;                  // Intact parathyroid hormone (normal 15-65 pg/mL)
  float calcitonin_pg_ml = 5.0f;            // Thyroid C-cell calcitonin (normal 2-10 pg/mL)
};

/// Loop 19 output: 28-day HPG endocrine cycle hormones & thermoregulatory BBT shift.
/// General endocrine outputs compile & run cleanly in BOTH editions; reproductive-organ
/// menstrual flow and cervical spinnbarkeit fields exist STRICTLY under `BS_EDITION_FULL == 1`.
struct EndocrineCycleState {
  bool cycle_active = false;
  bool is_postmenopausal = false;
  bool reproductive_outputs_enabled = false;
  EndocrineCyclePhase phase = EndocrineCyclePhase::Inactive;
  float cycle_day = 1.0f;                   // Continuous cycle day in [0, 28)
  float fsh_01 = 0.18f;                     // [0..1] normalized FSH
  float lh_01 = 0.10f;                      // [0..1] normalized LH (sharp Day-14 ovulatory surge!)
  float estradiol_01 = 0.16f;               // [0..1] normalized estradiol (E2)
  float progesterone_01 = 0.03f;            // [0..1] normalized progesterone (P4; Days 19-23 peak)
  float fsh_iu_l = 5.5f;                    // Clinical FSH (IU/L)
  float lh_iu_l = 5.2f;                     // Clinical LH (IU/L)
  float estradiol_pg_ml = 55.0f;            // Clinical E2 (pg/mL)
  float progesterone_ng_ml = 0.8f;          // Clinical P4 (ng/mL)
  float basal_body_temp_shift_c = 0.0f;     // Luteal thermogenic BBT shift (+0.00 -> +0.35 deg C)
  float premenstrual_fluid_retention_01 = 0.0f; // [0..1] late-luteal mild fluid retention
  float premenstrual_sebum_boost_01 = 0.0f; // [0..1] luteal/premenstrual sebaceous uptick
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float ovulatory_cervical_spinnbarkeit_boost_01 = 0.0f;  // [0..1] periovulatory mucus boost (FULL only)
  float menstrual_flow_rate_ml_day = 0.0f;                // [0..35 mL/day] menstrual flow (FULL only)
#endif
};

/// Loop 20 output: Conscious behavioral, micro-grooming & emotional self-regulation state.
struct MicroBehavioralSelfRegState {
  MicroBehaviorKind active_behavior = MicroBehaviorKind::None;
  float active_behavior_intensity_01 = 0.0f;
  float active_behavior_timer_s = 0.0f;
  float lip_moisture_01 = 0.72f;            // [0..1] <0.35 triggers LipLickMoisten
  float forehead_sweat_accum_01 = 0.0f;     // [0..1] >0.45 triggers WipeForeheadSweat
  float neck_tension_accum_01 = 0.0f;       // [0..1] prolonged static load -> RollNeckAndShoulders/CrackKnuckles
  float startle_arousal_01 = 0.0f;          // [0..1] acute startle sympathetic spike
  float cognitive_reappraisal_01 = 0.0f;    // [0..1] active prefrontal calming down-regulation
  float social_blush_01 = 0.0f;             // [0..1] embarrassment facial/malar vasomotor blush
  float emotional_composure_01 = 1.0f;      // [0..1] recovery back toward calm baseline
  float fidget_tempo_hz = 0.0f;             // Foot-tap oscillation frequency when FidgetFootTap active
  std::array<bool, kMicroBehaviorKindCount> triggered_this_step{};
  std::array<uint32_t, kMicroBehaviorKindCount> trigger_counts{};

  [[nodiscard]] bool was_triggered(MicroBehaviorKind kind) const noexcept {
    const auto idx = static_cast<size_t>(kind);
    return idx < kMicroBehaviorKindCount ? triggered_this_step[idx] : false;
  }

  [[nodiscard]] uint32_t trigger_count(MicroBehaviorKind kind) const noexcept {
    const auto idx = static_cast<size_t>(kind);
    return idx < kMicroBehaviorKindCount ? trigger_counts[idx] : 0u;
  }
};

/// Unified snapshot of all 10 extended whole-body human self-regulation loops (Loops 11-20).
struct ExtendedSelfRegulationState {
  double simulation_time_s = 0.0;
  float evaluated_age_years = 23.0f;
  BiologicalSex sex = BiologicalSex::Female;

  MetabolicGlucoseState metabolic{};
  AcidBaseLactateState acid_base{};
  ImmuneFeverHealingState immune{};
  HematopoiesisEpoState hematopoiesis{};
  VestibularAcousticState vestibular{};
  EntericSelfRegState enteric{};
  DermalHomeostasisState dermal{};
  MusculoskeletalCalciumState msk_calcium{};
  EndocrineCycleState endocrine_cycle{};
  MicroBehavioralSelfRegState micro_behavior{};
};

/// Stateful continuous-time solver integrating Extended Self-Regulation Loops 11-20.
class ExtendedSelfRegulationEngine {
 public:
  explicit ExtendedSelfRegulationEngine(
      const ExtendedSelfRegulationConfig& config = {}) noexcept;
  explicit ExtendedSelfRegulationEngine(const BodyGenome& genome) noexcept;

  /// Replaces configuration (sanitizing adult age to [18, 95]) and resets all 10 loops to baseline.
  void reset(const ExtendedSelfRegulationConfig& config) noexcept;
  /// Resets all 10 loops back to clean adult baseline keeping the current configuration.
  void reset() noexcept;

  [[nodiscard]] const ExtendedSelfRegulationConfig& config() const noexcept { return config_; }
  [[nodiscard]] const ExtendedSelfRegulationState& state() const noexcept { return state_; }

  /// Event helper: ingests a carbohydrate meal bolus (g) & meal volume (mL) into Loop 11 & Loop 16.
  void ingest_meal(
      float carbs_g,
      float meal_volume_ml = -1.0f,
      float glycemic_index_01 = 0.65f,
      float swallowed_air_ml = 18.0f) noexcept;

  /// Event helper: applies acute blood loss (mL) to Loop 14 (Starling refill + EPO erythropoiesis).
  void apply_hemorrhage(float blood_loss_ml) noexcept;

  /// Event helper: initiates an acute tissue wound entering Loop 13's 4-phase healing pipeline.
  void inflict_wound(float severity_01, float area_cm2 = 2.5f) noexcept;

  /// Event helper: injects an acute systemic pyrogenic/pathogen challenge into Loop 13.
  void inject_pyrogen_challenge(float pathogen_load_01) noexcept;

  /// Event helper: applies a transient ionized/serum calcium perturbation (mmol/L) to Loop 18.
  void apply_calcium_perturbation(float delta_mmol_l) noexcept;

  /// Couples live `WoundCoagulumState` (from `wound_hemostasis.h`) into Loop 14 hemorrhage refill
  /// and Loop 13 4-phase wound healing without creating circular dependencies.
  void couple_wound_hemostasis(
      const WoundCoagulumState& coagulum,
      float wound_area_cm2 = 2.5f) noexcept;

  /// Projects current blood-volume deficit and prandial state into `SystemicHemodynamicsInput`.
  void apply_to_systemic_hemodynamics_input(SystemicHemodynamicsInput& hem_in) const noexcept;

  /// Projects current gastric meal volume and gastrocolic/nausea tone into `GiPhysiologyInput`.
  void apply_to_gi_physiology_input(GiPhysiologyInput& gi_in) const noexcept;

  /// Advances all 10 extended self-regulation loops by `dt_s` seconds (safe for 1 ms .. multi-day dt).
  [[nodiscard]] const ExtendedSelfRegulationState& step(
      float dt_s,
      const ExtendedSelfRegulationInput& in = {}) noexcept;

 private:
  void sanitize_config() noexcept;
  void initialize_baselines() noexcept;

  void step_metabolic_substep(float dt_s, float met, float gi_01) noexcept;
  void step_acid_base_substep(float dt_s, float met, float eccentric_01, float hypovent_01) noexcept;
  void step_immune_healing_substep(
      float dt_s,
      float pathogen_in,
      float antipyretic_01,
      float core_override_c) noexcept;
  void step_hematopoiesis_substep(float dt_s, float altitude_m, float hydration_01) noexcept;
  void step_vestibular_acoustic(float dt_s, const ExtendedSelfRegulationInput& in) noexcept;
  void step_enteric_substep(
      float dt_s,
      float motion_conflict_01,
      float gastric_toxin_01,
      float nsaid_01) noexcept;
  void step_dermal_substep(float dt_s, const ExtendedSelfRegulationInput& in) noexcept;
  void step_msk_calcium_substep(float dt_s, const ExtendedSelfRegulationInput& in) noexcept;
  void step_endocrine_cycle(float dt_s, float day_override, float stress_01) noexcept;
  void step_micro_behavior(float dt_s, const ExtendedSelfRegulationInput& in) noexcept;

  ExtendedSelfRegulationConfig config_{};
  ExtendedSelfRegulationState state_{};

  // Internal continuous-time auxiliary compartments
  float last_meal_gi_01_ = 0.65f;
  float last_wound_blood_loss_synced_ml_ = 0.0f;
  float initial_wound_area_cm2_ = 0.0f;
  float renal_hco3_offset_mmol_l_ = 0.0f;
  float marrow_delay_signal_01_ = 0.20f;
  std::array<float, 3> vor_velocity_storage_rad_s_{0.0f, 0.0f, 0.0f};
  float stapedius_fatigue_01_ = 0.0f;
  float eustachian_reflex_accum_s_ = 0.0f;
  float emesis_refractory_s_ = 0.0f;
  float gastric_toxin_pool_01_ = 0.0f;
  float uv_melanocyte_signal_01_ = 0.0f;
  float uv_acute_dose_ = 0.0f;
  float prev_sound_db_ = 42.0f;
  float knuckle_crack_toggle_ = 0.0f;
  std::array<float, kMicroBehaviorKindCount> behavior_cooldown_s_{};
};

}  // namespace bs::physiology
