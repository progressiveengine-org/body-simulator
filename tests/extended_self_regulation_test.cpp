// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone physiological & homeostatic verification suite for the Extended
 * Whole-Body Human Self-Regulation Engine (Loops 11-20: `extended_self_regulation.h/.cpp`).
 *
 * Compiles and passes cleanly with zero warnings in BOTH editions
 * (`BS_EDITION_FULL == 1` and `BS_EDITION_FULL == 0`) under C++20 and C++23:
 *   1. Loop 11: Post-meal glucose-insulin kinetics, 14 h fasting ghrelin/borborygmi & glucagon,
 *      plus hypoglycemic tremor/weakness activation.
 *   2. Loop 12: High-MET sprint lactate & Henderson-Hasselbalch pH drop, EPOC respiratory
 *      recovery back to ~7.40 pH, and 24-48 h DOMS delayed curve.
 *   3. Loops 13 & 14: Pyrogenic fever setpoint (chills on rise, sweat on defervescence),
 *      14-day/30-day 4-phase wound healing, 750 mL hemorrhage Starling hemodilution + 28-day
 *      EPO RBC restoration, and WoundHemostasis coupling.
 *   4. Loops 15 & 16: VOR counter-rotation (~-88 deg/s at 90 deg/s yaw), 15 ms stapedius
 *      acoustic attenuation at 95 dB, -12 kPa Eustachian ear-pop, gastrocolic reflex,
 *      belching, mucosal barrier repair, and motion-sickness nausea -> hypersalivation -> emesis.
 *   5. Loops 17-20: Self-limiting UV tanning, pull-up palm callus & blister protection, ceramide
 *      barrier repair, Wolff's Law hypertrophy/BMD vs disuse, PTH/calcitonin Ca2+ regulation,
 *      28-day HPG cycle (Day-14 LH surge, Day-21 +0.35 C BBT shift, postmenopausal decline,
 *      strict FULL-only reproductive outputs absent in CENSORED), all Loop 20 micro-behaviors,
 *      and adult [18, 95] age clamping + NaN resilience.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

#include "physiology/extended_self_regulation.h"

namespace {

int g_checks = 0;

void require(bool cond, const char* msg, int line) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "[FAIL] extended_self_regulation_test:%d: %s\n", line, msg);
    std::exit(EXIT_FAILURE);
  }
}

#define BS_REQUIRE(cond, msg) require((cond), (msg), __LINE__)

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;

template <typename T>
concept HasMenstrualFlowField = requires(T t) { t.menstrual_flow_rate_ml_day; };

template <typename T>
concept HasCervicalSpinnbarkeitField = requires(T t) { t.ovulatory_cervical_spinnbarkeit_boost_01; };

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
static_assert(bs::physiology::is_extended_reproductive_outputs_enabled());
static_assert(HasMenstrualFlowField<bs::physiology::EndocrineCycleState>);
static_assert(HasCervicalSpinnbarkeitField<bs::physiology::EndocrineCycleState>);
#else
static_assert(!bs::physiology::is_extended_reproductive_outputs_enabled());
static_assert(!HasMenstrualFlowField<bs::physiology::EndocrineCycleState>);
static_assert(!HasCervicalSpinnbarkeitField<bs::physiology::EndocrineCycleState>);
#endif

void check_state_finite(const bs::physiology::ExtendedSelfRegulationState& s) {
  BS_REQUIRE(std::isfinite(s.metabolic.blood_glucose_mg_dl), "glucose finite");
  BS_REQUIRE(std::isfinite(s.metabolic.insulin_uiu_ml), "insulin finite");
  BS_REQUIRE(std::isfinite(s.metabolic.glucagon_pg_ml), "glucagon finite");
  BS_REQUIRE(std::isfinite(s.acid_base.arterial_ph), "arterial_ph finite");
  BS_REQUIRE(std::isfinite(s.acid_base.blood_lactate_mmol_l), "lactate finite");
  BS_REQUIRE(std::isfinite(s.immune.hypothalamic_setpoint_c), "setpoint finite");
  BS_REQUIRE(std::isfinite(s.immune.core_temp_c), "core_temp finite");
  BS_REQUIRE(std::isfinite(s.hematopoiesis.hematocrit_01), "hct finite");
  BS_REQUIRE(std::isfinite(s.hematopoiesis.epo_miu_ml), "epo finite");
  BS_REQUIRE(std::isfinite(s.vestibular.vor_eye_omega_rad_s[1]), "vor yaw finite");
  BS_REQUIRE(std::isfinite(s.vestibular.stapedius_attenuation_db), "stapedius finite");
  BS_REQUIRE(std::isfinite(s.enteric.nausea_01), "nausea finite");
  BS_REQUIRE(std::isfinite(s.dermal.melanin_tan_gain_01), "tan gain finite");
  BS_REQUIRE(std::isfinite(s.dermal.palm_callus_mm), "palm callus finite");
  BS_REQUIRE(std::isfinite(s.msk_calcium.serum_calcium_mmol_l), "calcium finite");
  BS_REQUIRE(std::isfinite(s.endocrine_cycle.basal_body_temp_shift_c), "bbt shift finite");
  BS_REQUIRE(std::isfinite(s.micro_behavior.social_blush_01), "social blush finite");
}

void test_loop11_metabolic_glucose_and_fasting_borborygmi() {
  using namespace bs::physiology;

  ExtendedSelfRegulationEngine eng{};
  BS_REQUIRE(eng.state().metabolic.blood_glucose_mg_dl > 82.0f &&
                 eng.state().metabolic.blood_glucose_mg_dl < 94.0f,
             "fasting glucose baseline ~88 mg/dL");

  // 1. Ingest a 70 g carbohydrate meal and simulate 3 hours (180 min)
  eng.ingest_meal(70.0f, 480.0f, 0.72f, 20.0f);
  float peak_glucose = eng.state().metabolic.blood_glucose_mg_dl;
  float peak_insulin = eng.state().metabolic.insulin_uiu_ml;
  float peak_leptin = eng.state().metabolic.leptin_satiety_01;

  ExtendedSelfRegulationInput rest_in{};
  for (int min = 0; min < 180; ++min) {
    const auto& st = eng.step(60.0f, rest_in);
    peak_glucose = std::max(peak_glucose, st.metabolic.blood_glucose_mg_dl);
    peak_insulin = std::max(peak_insulin, st.metabolic.insulin_uiu_ml);
    peak_leptin = std::max(peak_leptin, st.metabolic.leptin_satiety_01);
  }
  const float glucose_3h = eng.state().metabolic.blood_glucose_mg_dl;
  BS_REQUIRE(peak_glucose > 125.0f, "post-meal glucose peaks > 125 mg/dL");
  BS_REQUIRE(peak_insulin > 35.0f, "post-meal beta-cell insulin surges");
  BS_REQUIRE(peak_leptin > 0.65f, "post-meal leptin satiety rises");
  BS_REQUIRE(glucose_3h < 100.0f && glucose_3h > 75.0f,
             "insulin restores post-meal glucose < 100 mg/dL within 3 h");

  // 2. Continue fasting for 14 hours: ghrelin rises, MMC borborygmi fires, glucagon prevents collapse
  uint32_t borborygmi_pulses = 0u;
  float min_fast_glucose = 200.0f;
  float max_fast_glucagon = 0.0f;
  const float glycogen_before_fast = eng.state().metabolic.liver_glycogen_g;

  for (int step_idx = 0; step_idx < 14 * 6; ++step_idx) {
    const auto& st = eng.step(600.0f, rest_in);
    if (st.metabolic.borborygmi_event) {
      ++borborygmi_pulses;
    }
    min_fast_glucose = std::min(min_fast_glucose, st.metabolic.blood_glucose_mg_dl);
    max_fast_glucagon = std::max(max_fast_glucagon, st.metabolic.glucagon_pg_ml);
  }

  BS_REQUIRE(eng.state().metabolic.ghrelin_01 > 0.72f, "14 h fasting strongly elevates ghrelin");
  BS_REQUIRE(eng.state().metabolic.leptin_satiety_01 < 0.25f, "14 h fasting lowers leptin satiety");
  BS_REQUIRE(borborygmi_pulses >= 1u && eng.state().metabolic.borborygmi_count >= 1u,
             "14 h fasting triggers MMC borborygmi stomach growling");
  BS_REQUIRE(max_fast_glucagon > 85.0f, "fasting elevates glucagon glycogenolysis drive");
  BS_REQUIRE(eng.state().metabolic.liver_glycogen_g < glycogen_before_fast,
             "fasting mobilizes hepatic glycogen");
  BS_REQUIRE(min_fast_glucose >= 68.0f, "glucagon prevents hypoglycemic collapse during 14 h fast");

  // 3. Prolonged intense fasted exertion pushes glucose < 68 mg/dL -> hypoglycemic tremor/weakness
  ExtendedSelfRegulationInput hard_ex{};
  hard_ex.metabolic_met = 12.0f;
  float peak_tremor = 0.0f;
  float peak_weakness = 0.0f;
  for (int i = 0; i < 180; ++i) {
    const auto& st = eng.step(60.0f, hard_ex);
    peak_tremor = std::max(peak_tremor, st.metabolic.hypoglycemic_tremor_01);
    peak_weakness = std::max(peak_weakness, st.metabolic.hypoglycemic_weakness_01);
  }
  BS_REQUIRE(eng.state().metabolic.blood_glucose_mg_dl < 68.0f,
             "prolonged fasted high-MET exertion induces hypoglycemia < 68 mg/dL");
  BS_REQUIRE(peak_tremor > 0.05f && peak_weakness > 0.05f,
             "hypoglycemia activates tremor and weakness responses");
  check_state_finite(eng.state());
}

void test_loop12_acid_base_lactate_epoc_and_doms() {
  using namespace bs::physiology;

  ExtendedSelfRegulationEngine eng{};
  BS_REQUIRE(std::fabs(eng.state().acid_base.arterial_ph - 7.40f) < 0.02f,
             "resting arterial pH ~7.40");

  // 1. High-MET sprint (14.5 MET for 3 minutes)
  ExtendedSelfRegulationInput sprint{};
  sprint.metabolic_met = 14.5f;
  sprint.eccentric_muscle_strain_01 = 0.90f;
  for (int s = 0; s < 18; ++s) {
    (void)eng.step(10.0f, sprint);
  }

  const float sprint_lactate = eng.state().acid_base.blood_lactate_mmol_l;
  const float sprint_ph = eng.state().acid_base.arterial_ph;
  const float sprint_hco3 = eng.state().acid_base.bicarbonate_mmol_l;
  const float sprint_epoc = eng.state().acid_base.epoc_ventilation_drive_01;

  BS_REQUIRE(sprint_lactate > 6.0f, "high-MET sprint raises blood lactate > 6 mmol/L");
  BS_REQUIRE(sprint_hco3 < 19.0f, "lactate H+ titrates bicarbonate buffer downward");
  BS_REQUIRE(sprint_ph < 7.33f && sprint_ph > 7.12f,
             "sprint lactic acidosis lowers arterial pH < 7.33");
  BS_REQUIRE(sprint_epoc > 0.45f, "lactic acidosis drives compensatory EPOC ventilation");
  BS_REQUIRE(eng.state().acid_base.paco2_mmhg < 37.0f,
             "EPOC hyperventilation lowers PaCO2 via respiratory compensation");

  // 2. Post-sprint rest (60 minutes): EPOC clears lactate & restores pH ~7.40
  ExtendedSelfRegulationInput rest{};
  rest.metabolic_met = 1.15f;
  rest.eccentric_muscle_strain_01 = 0.0f;
  for (int m = 0; m < 60; ++m) {
    (void)eng.step(60.0f, rest);
  }
  BS_REQUIRE(eng.state().acid_base.blood_lactate_mmol_l < 1.8f,
             "rest recovery clears blood lactate back near baseline");
  BS_REQUIRE(eng.state().acid_base.arterial_ph > 7.36f &&
                 eng.state().acid_base.arterial_ph < 7.44f,
             "rest recovery restores arterial pH ~7.40");

  // 3. Delayed-Onset Muscle Soreness (DOMS) rises to a delayed peak around 24-48 h and later resolves
  const float doms_1h = eng.state().acid_base.doms_01;
  float doms_30h = 0.0f;
  for (int h = 1; h < 30; ++h) {
    doms_30h = eng.step(3600.0f, rest).acid_base.doms_01;
  }
  float doms_7d = 0.0f;
  for (int h = 30; h < 168; ++h) {
    doms_7d = eng.step(3600.0f, rest).acid_base.doms_01;
  }
  BS_REQUIRE(doms_30h > doms_1h + 0.05f, "DOMS peaks in delayed 24-48 h window");
  BS_REQUIRE(doms_7d < doms_30h * 0.55f, "DOMS resolves substantially by 7 days");
  check_state_finite(eng.state());
}

void test_loops13_14_fever_wound_healing_and_hemorrhage_epo() {
  using namespace bs::physiology;

  // --- Part A: Pyrogenic Fever Setpoint (Chills on Rise, Sweat on Defervescence) ---
  ExtendedSelfRegulationEngine fever_eng{};
  ExtendedSelfRegulationInput pyrogen_in{};
  pyrogen_in.pathogen_load_01 = 0.92f;

  float peak_chills = 0.0f;
  float peak_setpoint = 37.0f;
  for (int i = 0; i < 30; ++i) {
    const auto& st = fever_eng.step(180.0f, pyrogen_in);  // 90 min total
    peak_chills = std::max(peak_chills, st.immune.fever_chills_shivering_01);
    peak_setpoint = std::max(peak_setpoint, st.immune.hypothalamic_setpoint_c);
  }
  BS_REQUIRE(peak_setpoint >= 38.6f && peak_setpoint <= 39.2f,
             "pyrogen raises hypothalamic setpoint to ~38.8 C");
  BS_REQUIRE(peak_chills > 0.30f, "rising fever induces chills/shivering while core < setpoint");
  BS_REQUIRE(fever_eng.state().immune.core_temp_c > 38.3f,
             "core temperature rises toward febrile setpoint");
  BS_REQUIRE(fever_eng.state().immune.neutrophil_activity_01 > 0.50f,
             "pathogen challenge activates innate neutrophils");

  // Resolve pathogen + give antipyretic -> setpoint drops below core -> breaking sweat
  ExtendedSelfRegulationInput deferv_in{};
  deferv_in.pathogen_load_01 = 0.0f;
  deferv_in.antipyretic_01 = 1.0f;
  float peak_sweat = 0.0f;
  for (int i = 0; i < 40; ++i) {
    const auto& st = fever_eng.step(180.0f, deferv_in);
    peak_sweat = std::max(peak_sweat, st.immune.fever_breaking_sweat_01);
  }
  BS_REQUIRE(peak_sweat > 0.40f, "defervescence triggers breaking sweat while core > setpoint");
  BS_REQUIRE(fever_eng.state().immune.core_temp_c < 37.6f,
             "breaking sweat cools core back toward normothermia");
  check_state_finite(fever_eng.state());

  // --- Part B: 4-Phase Tissue Wound Healing (0..30+ days) & WoundHemostasis Coupling ---
  ExtendedSelfRegulationEngine wound_eng{};
  WoundCoagulumState coag{};
  coag.total_blood_loss_ml = 120.0f;
  coag.clot_volume_ml = 0.45f;
  coag.periwound_erythema = 0.40f;
  coag.periwound_edema_mm = 1.2f;
  coag.hemostasis_stage = HemostasisStage::FibrinClotting;
  wound_eng.couple_wound_hemostasis(coag, 3.0f);

  BS_REQUIRE(wound_eng.state().immune.wound_active, "coupled coagulum initiates wound healing");
  BS_REQUIRE(wound_eng.state().immune.wound_phase == WoundHealingPhase::Hemostasis,
             "initial wound begins in Hemostasis phase");
  BS_REQUIRE(wound_eng.state().hematopoiesis.cumulative_blood_loss_ml > 119.0f,
             "coupled coagulum transfers blood loss to Loop 14");

  ExtendedSelfRegulationInput calm{};
  // Advance to Day 1.5 -> Inflammation
  (void)wound_eng.step(1.5f * 86400.0f, calm);
  BS_REQUIRE(wound_eng.state().immune.wound_phase == WoundHealingPhase::Inflammation,
             "Day 1.5 wound enters Inflammation phase");
  BS_REQUIRE(wound_eng.state().immune.local_erythema_01 > 0.25f &&
                 wound_eng.state().immune.local_edema_01 > 0.15f,
             "Inflammation exhibits local erythema and edema");

  // Advance to Day 7.0 -> ProliferationGranulation
  (void)wound_eng.step(5.5f * 86400.0f, calm);
  BS_REQUIRE(wound_eng.state().immune.wound_phase == WoundHealingPhase::ProliferationGranulation,
             "Day 7.0 wound enters ProliferationGranulation phase");
  BS_REQUIRE(wound_eng.state().immune.granulation_tissue_01 > 0.50f,
             "Proliferation phase builds vascular granulation tissue");

  // Advance to Day 14.0 -> CollagenRemodeling
  (void)wound_eng.step(7.0f * 86400.0f, calm);
  BS_REQUIRE(wound_eng.state().immune.wound_phase == WoundHealingPhase::CollagenRemodeling,
             "Day 14.0 wound reaches CollagenRemodeling phase");
  BS_REQUIRE(wound_eng.state().immune.wound_closure_01 > 0.85f,
             "Day 14.0 wound achieves strong epithelial closure");
  BS_REQUIRE(wound_eng.state().immune.scar_maturity_01 > 0.08f,
             "Day 14.0 scar collagen remodeling is underway");

  // Advance to Day 34.0 -> Mature/Healed scar
  (void)wound_eng.step(20.0f * 86400.0f, calm);
  BS_REQUIRE(wound_eng.state().immune.wound_closure_01 > 0.99f &&
                 wound_eng.state().immune.scar_maturity_01 > 0.90f,
             "Day 34.0 wound reaches mature closed scar");
  check_state_finite(wound_eng.state());

  // --- Part C: 750 mL Acute Hemorrhage -> Starling Refill Hemodilution -> 28-Day EPO Restoration ---
  ExtendedSelfRegulationConfig hem_cfg{};
  hem_cfg.age_years = 23.0f;
  hem_cfg.sex = bs::BiologicalSex::Female;
  hem_cfg.baseline_hematocrit_01 = 0.42f;
  hem_cfg.total_blood_volume_ml = 4300.0f;
  ExtendedSelfRegulationEngine hem_eng(hem_cfg);

  const float hct_initial = hem_eng.state().hematopoiesis.hematocrit_01;
  const float rbc_initial = hem_eng.state().hematopoiesis.rbc_volume_ml;
  hem_eng.apply_hemorrhage(750.0f);

  BS_REQUIRE(std::fabs(hem_eng.state().hematopoiesis.total_blood_volume_ml - 3550.0f) < 5.0f,
             "acute 750 mL hemorrhage reduces TBV immediately");
  BS_REQUIRE(std::fabs(hem_eng.state().hematopoiesis.hematocrit_01 - hct_initial) < 0.005f,
             "immediate hemorrhage preserves Hct before transcapillary refill");

  // Check hemodynamics coupling right after hemorrhage
  SystemicHemodynamicsInput sys_hem{};
  hem_eng.apply_to_systemic_hemodynamics_input(sys_hem);
  BS_REQUIRE(sys_hem.blood_loss_ml > 700.0f,
             "hemodynamics coupling reflects acute uncompensated blood deficit");

  // Simulate 24 hours: Starling refill restores TBV -> hemodilution dip in Hct + EPO surge
  float peak_refill_ml_hr = 0.0f;
  for (int h = 0; h < 24; ++h) {
    const auto& st = hem_eng.step(3600.0f, calm);
    peak_refill_ml_hr = std::max(peak_refill_ml_hr, st.hematopoiesis.starling_refill_rate_ml_hr);
  }
  const float tbv_24h = hem_eng.state().hematopoiesis.total_blood_volume_ml;
  const float hct_24h = hem_eng.state().hematopoiesis.hematocrit_01;
  const float epo_24h = hem_eng.state().hematopoiesis.epo_miu_ml;

  BS_REQUIRE(peak_refill_ml_hr > 25.0f, "Starling interstitial-to-plasma refill activates rapidly");
  BS_REQUIRE(tbv_24h > 4100.0f, "24 h Starling refill restores >95% circulating volume");
  BS_REQUIRE(hct_24h < 0.375f && hct_24h > 0.32f,
             "plasma refill induces expected hemodilution Hct dip (~0.42 -> ~0.35)");
  BS_REQUIRE(epo_24h > 40.0f, "hemodilution anemia triggers renal EPO surge");

  // Simulate Days 2..28: EPO-driven erythropoiesis restores RBC mass & Hct
  float peak_retic = 0.0f;
  for (int day = 1; day < 28; ++day) {
    const auto& st = hem_eng.step(86400.0f, calm);
    peak_retic = std::max(peak_retic, st.hematopoiesis.reticulocyte_pct);
  }
  const float hct_28d = hem_eng.state().hematopoiesis.hematocrit_01;
  const float rbc_28d = hem_eng.state().hematopoiesis.rbc_volume_ml;

  BS_REQUIRE(peak_retic > 2.2f, "EPO surge elevates peripheral reticulocyte percentage");
  BS_REQUIRE(rbc_28d > rbc_initial * 0.94f, "28-day erythropoiesis restores >94% RBC mass");
  BS_REQUIRE(hct_28d > 0.40f && hct_28d <= 0.435f,
             "28-day hematopoiesis restores hematocrit back near 0.42 baseline");
  check_state_finite(hem_eng.state());
}

void test_loops15_16_vor_stapedius_eustachian_and_enteric_nausea() {
  using namespace bs::physiology;

  ExtendedSelfRegulationEngine eng{};

  // 1. VOR: 90 deg/s head yaw -> ~ -88 deg/s counter-rotating eye velocity
  ExtendedSelfRegulationInput vor_in{};
  vor_in.head_omega_rad_s = {0.0f, 90.0f * kDegToRad, 0.0f};
  const auto& vor_st = eng.step(0.01f, vor_in);
  BS_REQUIRE(vor_st.vestibular.vor_eye_omega_deg_s[1] < -85.5f &&
                 vor_st.vestibular.vor_eye_omega_deg_s[1] > -90.0f,
             "90 deg/s head yaw produces ~-88 deg/s counter-rotating VOR");

  // 2. Acoustic stapedius reflex: 95 dB impulse engages within ~15-45 ms
  ExtendedSelfRegulationInput loud_in{};
  loud_in.sound_db = 95.0f;
  for (int i = 0; i < 3; ++i) {
    (void)eng.step(0.015f, loud_in);  // 45 ms total (3 x 15 ms tau)
  }
  BS_REQUIRE(eng.state().vestibular.stapedius_contraction_01 > 0.40f,
             "95 dB acoustic impulse rapidly contracts stapedius muscle");
  BS_REQUIRE(eng.state().vestibular.stapedius_attenuation_db > 6.0f,
             "stapedius reflex delivers >6 dB ossicular attenuation");
  BS_REQUIRE(eng.state().vestibular.cochlear_effective_db < 89.0f,
             "cochlear effective dB is protected by stapedius attenuation");

  // 3. Eustachian tube ear-pop at -12 kPa cabin altitude change
  ExtendedSelfRegulationInput cabin_in{};
  cabin_in.delta_pressure_kpa = -12.0f;
  bool popped = false;
  for (int i = 0; i < 5; ++i) {
    const auto& st = eng.step(0.25f, cabin_in);
    popped = popped || st.vestibular.eustachian_pop_trigger;
  }
  BS_REQUIRE(popped && eng.state().vestibular.eustachian_pop_count >= 1u,
             "-12 kPa cabin altitude triggers Eustachian ear-pop equalization");
  BS_REQUIRE(std::fabs(eng.state().vestibular.tympanic_pressure_delta_kpa) < 2.0f,
             "Eustachian pop equalizes middle-ear pressure delta");

  // 4. Enteric: meal gastrocolic reflex, gastric pH buffering, belching & mucosal barrier
  eng.ingest_meal(55.0f, 450.0f, 0.65f, 15.0f);
  ExtendedSelfRegulationInput air_in{};
  air_in.swallowed_air_ml = 140.0f;
  const auto& belch_st = eng.step(300.0f, air_in);
  BS_REQUIRE(belch_st.enteric.eructation_trigger && belch_st.enteric.eructation_count >= 1u,
             "excess swallowed air triggers eructation (belching) reflex");
  BS_REQUIRE(belch_st.enteric.gastrocolic_urge_boost_01 > 0.30f,
             "meal distension triggers gastrocolic reflex urge boost");
  BS_REQUIRE(belch_st.enteric.gastric_ph > 2.4f,
             "meal buffers fasting gastric pH above 1.8");

  GiPhysiologyInput gi_in{};
  eng.apply_to_gi_physiology_input(gi_in);
  BS_REQUIRE(gi_in.prandial_state_01 > 0.50f && gi_in.meal_volume_ml > 200.0f,
             "GI physiology coupling exports live postprandial volume");

  // 5. Sustained vestibular-visual motion conflict -> nausea + hypersalivation -> protective emesis
  const float stomach_before_emesis = eng.state().metabolic.stomach_food_ml;
  ExtendedSelfRegulationInput motion_in{};
  motion_in.motion_conflict_01 = 0.96f;
  float peak_nausea = 0.0f;
  float peak_saliva_boost = 0.0f;
  bool vomited = false;
  for (int i = 0; i < 30; ++i) {
    const auto& st = eng.step(30.0f, motion_in);
    peak_nausea = std::max(peak_nausea, st.enteric.nausea_01);
    peak_saliva_boost = std::max(peak_saliva_boost, st.enteric.nausea_saliva_boost);
    vomited = vomited || st.enteric.emesis_trigger;
  }
  BS_REQUIRE(peak_nausea > 0.60f, "sustained motion conflict strongly elevates nausea");
  BS_REQUIRE(peak_saliva_boost > 1.8f, "nausea triggers prodromal hypersalivation boost");
  BS_REQUIRE(vomited && eng.state().enteric.emesis_count >= 1u,
             "severe motion sickness triggers protective emesis reflex");
  BS_REQUIRE(eng.state().metabolic.stomach_food_ml < stomach_before_emesis * 0.40f,
             "emesis empties gastric contents");
  check_state_finite(eng.state());
}

void test_loops17_to_20_dermal_msk_endocrine_and_micro_behaviors() {
  using namespace bs::physiology;

  // --- Loop 17: UV Melanin Tanning, Pull-Up Palm Callus & Lipid Barrier Repair ---
  ExtendedSelfRegulationEngine derm_eng{};
  const float pen_initial = derm_eng.state().dermal.dermal_uv_penetration_01;
  const float palm_initial = derm_eng.state().dermal.palm_callus_mm;

  ExtendedSelfRegulationInput probe_fric{};
  probe_fric.palm_friction_01 = 0.85f;
  const float blister_risk_day0 = derm_eng.step(1.0f, probe_fric).dermal.palm_blister_risk_01;

  ExtendedSelfRegulationInput outdoor_gym{};
  outdoor_gym.uv_index = 7.5f;
  outdoor_gym.palm_friction_01 = 0.85f;
  outdoor_gym.sole_friction_01 = 0.70f;
  for (int day = 0; day < 14; ++day) {
    (void)derm_eng.step(86400.0f, outdoor_gym);
  }
  BS_REQUIRE(derm_eng.state().dermal.melanin_tan_gain_01 > 0.08f,
             "sustained UV exposure drives delayed melanogenesis tanning");
  BS_REQUIRE(derm_eng.state().dermal.dermal_uv_penetration_01 < pen_initial * 0.78f,
             "melanin tanning self-limits dermal UV penetration");
  BS_REQUIRE(derm_eng.state().dermal.palm_callus_mm > palm_initial + 0.65f,
             "repeated pull-up palm friction thickens hyperkeratotic callus");
  BS_REQUIRE(derm_eng.state().dermal.sole_callus_mm > 1.50f,
             "repeated barefoot friction thickens plantar callus");
  BS_REQUIRE(derm_eng.state().dermal.palm_blister_risk_01 < blister_risk_day0 * 0.60f,
             "thickened palmar callus significantly reduces blister risk");

  // Soap & dry air strip lipid barrier -> ceramide repair restores it
  ExtendedSelfRegulationInput strip_in{};
  strip_in.ambient_humidity_01 = 0.15f;
  strip_in.soap_strip_01 = 0.90f;
  for (int h = 0; h < 6; ++h) {
    (void)derm_eng.step(3600.0f, strip_in);
  }
  const float stripped_barrier = derm_eng.state().dermal.lipid_barrier_01;
  BS_REQUIRE(stripped_barrier < 0.70f &&
                 derm_eng.state().dermal.ceramide_synthesis_drive_01 > 0.50f,
             "dry air + soap strips lipid barrier and activates ceramide synthesis");
  ExtendedSelfRegulationInput humid_in{};
  humid_in.ambient_humidity_01 = 0.55f;
  for (int h = 0; h < 36; ++h) {
    (void)derm_eng.step(3600.0f, humid_in);
  }
  BS_REQUIRE(derm_eng.state().dermal.lipid_barrier_01 > stripped_barrier + 0.15f,
             "compensatory ceramide synthesis repairs epidermal lipid barrier");

  // --- Loop 18: Wolff's Law Adaptation & PTH/Calcitonin Calcium Homeostasis ---
  ExtendedSelfRegulationEngine msk_eng{};
  ExtendedSelfRegulationInput train_in{};
  train_in.resistance_load_01 = 0.90f;
  train_in.skeletal_impact_load_01 = 0.85f;
  train_in.metabolic_met = 6.0f;
  for (int day = 0; day < 45; ++day) {
    (void)msk_eng.step(86400.0f, train_in);
  }
  BS_REQUIRE(msk_eng.state().msk_calcium.muscle_mass_gain_01 > 0.08f,
             "sustained mechanical loading drives Wolff's Law muscle hypertrophy");
  BS_REQUIRE(msk_eng.state().msk_calcium.bmd_adapt_01 > 0.03f,
             "sustained osteogenic loading increases BMD adaptation");

  ExtendedSelfRegulationEngine disuse_eng{};
  ExtendedSelfRegulationInput bedrest{};
  bedrest.bedrest_or_unloading = true;
  for (int day = 0; day < 30; ++day) {
    (void)disuse_eng.step(86400.0f, bedrest);
  }
  BS_REQUIRE(disuse_eng.state().msk_calcium.muscle_mass_gain_01 < -0.10f &&
                 disuse_eng.state().msk_calcium.bmd_adapt_01 < -0.03f,
             "bedrest disuse drives muscle atrophy and bone mineral loss");

  // Calcium closed-loop defense (hypocalcemia -> PTH surge; hypercalcemia -> Calcitonin surge)
  ExtendedSelfRegulationEngine ca_eng{};
  ca_eng.apply_calcium_perturbation(-0.18f);
  ExtendedSelfRegulationInput neutral{};
  const auto& ca_hypo = ca_eng.step(600.0f, neutral);
  BS_REQUIRE(ca_hypo.msk_calcium.pth_pg_ml > 60.0f,
             "hypocalcemic dip triggers compensatory PTH surge");
  for (int i = 0; i < 12; ++i) {
    (void)ca_eng.step(600.0f, neutral);
  }
  BS_REQUIRE(std::fabs(ca_eng.state().msk_calcium.serum_calcium_mmol_l - 2.35f) < 0.04f,
             "PTH restores serum calcium tightly around 2.35 mmol/L");

  ca_eng.apply_calcium_perturbation(+0.18f);
  const auto& ca_hyper = ca_eng.step(600.0f, neutral);
  BS_REQUIRE(ca_hyper.msk_calcium.calcitonin_pg_ml > 16.0f,
             "hypercalcemic spike triggers compensatory calcitonin surge");
  for (int i = 0; i < 12; ++i) {
    (void)ca_eng.step(600.0f, neutral);
  }
  BS_REQUIRE(ca_eng.state().msk_calcium.serum_calcium_mmol_l >= 2.15f &&
                 ca_eng.state().msk_calcium.serum_calcium_mmol_l <= 2.55f &&
                 std::fabs(ca_eng.state().msk_calcium.serum_calcium_mmol_l - 2.35f) < 0.04f,
             "calcitonin restores serum calcium back into [2.15, 2.55] near 2.35 mmol/L");

  // --- Loop 19: 28-Day HPG Endocrine Cycle & Strict Edition Boundary ---
  ExtendedSelfRegulationConfig fem23{};
  fem23.age_years = 23.0f;
  fem23.sex = bs::BiologicalSex::Female;
  ExtendedSelfRegulationEngine cyc_eng(fem23);

  ExtendedSelfRegulationInput day2{};
  day2.cycle_day_override = 2.0f;
  const auto st_d2 = cyc_eng.step(0.0f, day2).endocrine_cycle;

  ExtendedSelfRegulationInput day7{};
  day7.cycle_day_override = 7.0f;
  const auto st_d7 = cyc_eng.step(0.0f, day7).endocrine_cycle;

  ExtendedSelfRegulationInput day14{};
  day14.cycle_day_override = 14.0f;
  const auto st_d14 = cyc_eng.step(0.0f, day14).endocrine_cycle;

  ExtendedSelfRegulationInput day21{};
  day21.cycle_day_override = 21.0f;
  const auto st_d21 = cyc_eng.step(0.0f, day21).endocrine_cycle;

  ExtendedSelfRegulationInput day26{};
  day26.cycle_day_override = 26.0f;
  const auto st_d26 = cyc_eng.step(0.0f, day26).endocrine_cycle;

  BS_REQUIRE(st_d14.lh_01 > 0.85f && st_d7.lh_01 < 0.20f,
             "Day-14 ovulatory LH surge peaks sharply above follicular baseline");
  BS_REQUIRE(st_d14.estradiol_01 > 0.70f, "periovulatory estradiol surge precedes/accompanies LH");
  BS_REQUIRE(st_d21.progesterone_01 > 0.85f && st_d7.progesterone_01 < 0.10f,
             "Day-21 luteal progesterone peaks strongly");
  BS_REQUIRE(std::fabs(st_d21.basal_body_temp_shift_c - 0.35f) < 0.03f &&
                 st_d7.basal_body_temp_shift_c < 0.03f,
             "Day-21 luteal progesterone produces +0.35 C basal body temp shift");
  BS_REQUIRE(st_d26.premenstrual_fluid_retention_01 > 0.25f &&
                 st_d26.premenstrual_sebum_boost_01 > 0.15f,
             "late-luteal premenstrual mild fluid retention and sebum uptick occur");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  BS_REQUIRE(st_d2.reproductive_outputs_enabled, "FULL edition enables reproductive outputs");
  BS_REQUIRE(st_d2.menstrual_flow_rate_ml_day > 12.0f && st_d14.menstrual_flow_rate_ml_day == 0.0f,
             "FULL edition menstrual flow active Days 1-5 and zero mid-cycle");
  BS_REQUIRE(st_d14.ovulatory_cervical_spinnbarkeit_boost_01 > 0.65f &&
                 st_d21.ovulatory_cervical_spinnbarkeit_boost_01 < 0.10f,
             "FULL edition ovulatory cervical spinnbarkeit peaks around Day 13-14");
#else
  BS_REQUIRE(!st_d2.reproductive_outputs_enabled && !st_d14.reproductive_outputs_enabled,
             "CENSORED edition strictly disables reproductive menstrual/cervical outputs");
#endif

  // Postmenopausal (>51y) decline
  ExtendedSelfRegulationConfig fem64{};
  fem64.age_years = 64.0f;
  fem64.sex = bs::BiologicalSex::Female;
  ExtendedSelfRegulationEngine meno_eng(fem64);
  const auto st_meno = meno_eng.step(0.0f, day14).endocrine_cycle;
  BS_REQUIRE(st_meno.is_postmenopausal && st_meno.phase == EndocrineCyclePhase::Postmenopausal,
             "64y female classified postmenopausal");
  BS_REQUIRE(st_meno.fsh_iu_l > 55.0f && st_meno.estradiol_01 < 0.12f &&
                 st_meno.basal_body_temp_shift_c < 0.02f,
             "postmenopausal state shows high FSH, low estradiol, and flat BBT");
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  BS_REQUIRE(st_meno.menstrual_flow_rate_ml_day == 0.0f &&
                 st_meno.ovulatory_cervical_spinnbarkeit_boost_01 < 0.02f,
             "postmenopausal FULL edition has zero menstrual flow and negligible cervical mucus");
#endif

  // --- Loop 20: Conscious Micro-Behaviors & Emotional Self-Regulation ---
  ExtendedSelfRegulationEngine mb_eng{};

  // Dry lips -> LipLickMoisten
  ExtendedSelfRegulationInput dry_lips{};
  dry_lips.lip_moisture_override_01 = 0.24f;
  const auto& mb1 = mb_eng.step(0.5f, dry_lips).micro_behavior;
  BS_REQUIRE(mb1.was_triggered(MicroBehaviorKind::LipLickMoisten) &&
                 mb1.active_behavior == MicroBehaviorKind::LipLickMoisten,
             "dry lips (<0.35) triggers LipLickMoisten");

  // Tired eyes -> RubTiredEyes
  ExtendedSelfRegulationInput tired_eyes{};
  tired_eyes.eye_fatigue_01 = 0.82f;
  const auto& mb2 = mb_eng.step(0.5f, tired_eyes).micro_behavior;
  BS_REQUIRE(mb2.was_triggered(MicroBehaviorKind::RubTiredEyes),
             "eye fatigue triggers RubTiredEyes");

  // Stray hair -> TuckHairBehindEar
  ExtendedSelfRegulationInput hair_in{};
  hair_in.stray_hair_face_01 = 0.78f;
  const auto& mb3 = mb_eng.step(0.5f, hair_in).micro_behavior;
  BS_REQUIRE(mb3.was_triggered(MicroBehaviorKind::TuckHairBehindEar),
             "stray hair over face triggers TuckHairBehindEar");

  // Prolonged static neck load -> RollNeckAndShoulders then CrackKnuckles
  ExtendedSelfRegulationInput neck_in{};
  neck_in.static_neck_load_01 = 0.82f;
  const auto& mb4 = mb_eng.step(0.5f, neck_in).micro_behavior;
  BS_REQUIRE(mb4.was_triggered(MicroBehaviorKind::RollNeckAndShoulders),
             "static neck load triggers RollNeckAndShoulders");
  const auto& mb4b = mb_eng.step(0.5f, neck_in).micro_behavior;
  BS_REQUIRE(mb4b.was_triggered(MicroBehaviorKind::CrackKnuckles),
             "continued static tension triggers CrackKnuckles");

  // Forehead sweat -> WipeForeheadSweat
  ExtendedSelfRegulationInput sweat_in{};
  sweat_in.forehead_sweat_override_01 = 0.75f;
  const auto& mb5 = mb_eng.step(0.5f, sweat_in).micro_behavior;
  BS_REQUIRE(mb5.was_triggered(MicroBehaviorKind::WipeForeheadSweat),
             "forehead sweat accumulation triggers WipeForeheadSweat");

  // Slipped strap -> AdjustGarmentStrap
  ExtendedSelfRegulationInput strap_in{};
  strap_in.slipped_strap_01 = 0.80f;
  const auto& mb6 = mb_eng.step(0.5f, strap_in).micro_behavior;
  BS_REQUIRE(mb6.was_triggered(MicroBehaviorKind::AdjustGarmentStrap),
             "slipped garment strap triggers AdjustGarmentStrap");

  // Startle impulse -> StartleFlinch -> CognitiveReappraisal rapid calming
  ExtendedSelfRegulationInput startle_in{};
  startle_in.startle_impulse_01 = 0.92f;
  const auto& mb7 = mb_eng.step(0.2f, startle_in).micro_behavior;
  BS_REQUIRE(mb7.was_triggered(MicroBehaviorKind::StartleFlinch) &&
                 mb7.startle_arousal_01 > 0.85f,
             "loud startle triggers StartleFlinch and spikes arousal");
  bool reappraised = false;
  for (int i = 0; i < 15; ++i) {
    const auto& mb_calm = mb_eng.step(1.0f, neutral).micro_behavior;
    reappraised = reappraised || mb_calm.was_triggered(MicroBehaviorKind::CognitiveReappraisal);
  }
  BS_REQUIRE(reappraised, "post-startle prefrontal CognitiveReappraisal triggers automatically");
  BS_REQUIRE(mb_eng.state().micro_behavior.startle_arousal_01 < 0.15f,
             "CognitiveReappraisal calms startle arousal rapidly");

  // Social embarrassment -> SocialFacialBlush + gradual composure recovery
  ExtendedSelfRegulationInput emb_in{};
  emb_in.social_embarrassment_01 = 0.88f;
  bool blushed = false;
  for (int i = 0; i < 6; ++i) {
    const auto& mb_em = mb_eng.step(0.8f, emb_in).micro_behavior;
    blushed = blushed || mb_em.was_triggered(MicroBehaviorKind::SocialFacialBlush);
  }
  const float peak_blush = mb_eng.state().micro_behavior.social_blush_01;
  BS_REQUIRE(blushed && peak_blush > 0.65f,
             "social embarrassment triggers SocialFacialBlush with strong facial blush");
  for (int i = 0; i < 40; ++i) {
    (void)mb_eng.step(2.0f, neutral);
  }
  BS_REQUIRE(mb_eng.state().micro_behavior.social_blush_01 < 0.15f &&
                 mb_eng.state().micro_behavior.emotional_composure_01 > 0.85f,
             "composure gradually recovers after social embarrassment fades");

  // Boredom / urge -> FidgetFootTap
  ExtendedSelfRegulationInput bored_in{};
  bored_in.boredom_or_urge_01 = 0.82f;
  const auto& mb9 = mb_eng.step(0.5f, bored_in).micro_behavior;
  BS_REQUIRE(mb9.was_triggered(MicroBehaviorKind::FidgetFootTap) &&
                 mb9.fidget_tempo_hz > 2.5f,
             "boredom/urge triggers FidgetFootTap rhythm");
  check_state_finite(mb_eng.state());
}

void test_adult_age_clamping_body_genome_and_nan_resilience() {
  using namespace bs::physiology;

  // Strict adult [18, 95] clamping even when given out-of-range inputs
  bs::BodyGenome young_genome{};
  young_genome.age_years = 9.0;  // Must clamp strictly to 18.0
  ExtendedSelfRegulationEngine e_young(young_genome);
  BS_REQUIRE(e_young.state().evaluated_age_years == 18.0f,
             "under-18 age strictly clamped to 18.0 adult minimum");

  bs::BodyGenome old_genome{};
  old_genome.age_years = 140.0;  // Must clamp strictly to 95.0
  old_genome.sex = bs::BiologicalSex::Male;
  ExtendedSelfRegulationEngine e_old(old_genome);
  BS_REQUIRE(e_old.state().evaluated_age_years == 95.0f,
             "over-95 age strictly clamped to 95.0 adult maximum");
  BS_REQUIRE(!e_old.state().endocrine_cycle.cycle_active,
             "male BodyGenome disables female 28-day endocrine cycle");

  // NaN/Inf resilience across inputs
  ExtendedSelfRegulationInput bad{};
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  bad.metabolic_met = qnan;
  bad.sound_db = inf;
  bad.head_omega_rad_s = {qnan, inf, -inf};
  bad.uv_index = qnan;
  bad.ambient_pressure_kpa = qnan;
  bad.calcium_perturbation_mmol_l = qnan;
  const auto& st_bad = e_young.step(qnan, bad);
  check_state_finite(st_bad);

  // Verify name lookup helpers return valid non-empty ASCII strings
  BS_REQUIRE(wound_healing_phase_name(WoundHealingPhase::CollagenRemodeling)[0] == 'C',
             "wound_healing_phase_name valid");
  BS_REQUIRE(endocrine_cycle_phase_name(EndocrineCyclePhase::Ovulatory)[0] == 'O',
             "endocrine_cycle_phase_name valid");
  BS_REQUIRE(micro_behavior_kind_name(MicroBehaviorKind::LipLickMoisten)[0] == 'L',
             "micro_behavior_kind_name valid");
}

}  // namespace

int main() {
  test_loop11_metabolic_glucose_and_fasting_borborygmi();
  test_loop12_acid_base_lactate_epoc_and_doms();
  test_loops13_14_fever_wound_healing_and_hemorrhage_epo();
  test_loops15_16_vor_stapedius_eustachian_and_enteric_nausea();
  test_loops17_to_20_dermal_msk_endocrine_and_micro_behaviors();
  test_adult_age_clamping_body_genome_and_nan_resilience();

  std::printf(
      "[PASS] extended_self_regulation_test (%s edition): %d checks passed!\n",
      bs::physiology::is_extended_reproductive_outputs_enabled() ? "FULL" : "CENSORED",
      g_checks);
  return 0;
}
