// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/extended_self_regulation.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRadToDeg = 180.0f / kPi;
constexpr float kGlucoseMgDlPerMmol = 18.0182f;
constexpr float kMinAdultAge = 18.0f;
constexpr float kMaxAdultAge = 95.0f;

[[nodiscard]] inline float sanitize_finite(float value, float fallback) noexcept {
  return std::isfinite(value) ? value : fallback;
}

[[nodiscard]] inline float clampf(float value, float lo, float hi) noexcept {
  const float clean = sanitize_finite(value, lo);
  return std::clamp(clean, lo, hi);
}

[[nodiscard]] inline float sanitize_nonneg(float value) noexcept {
  const float clean = sanitize_finite(value, 0.0f);
  return clean > 0.0f ? clean : 0.0f;
}

[[nodiscard]] inline float smoothstepf(float edge0, float edge1, float x) noexcept {
  if (edge1 <= edge0) {
    return x >= edge1 ? 1.0f : 0.0f;
  }
  const float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

[[nodiscard]] inline float exp_approach(float current, float target, float dt_s, float tau_s) noexcept {
  const float c = sanitize_finite(current, target);
  const float tgt = sanitize_finite(target, c);
  if (dt_s <= 0.0f) return c;
  if (tau_s <= 1e-6f) return tgt;
  const float ratio = dt_s / tau_s;
  const float alpha = (ratio >= 40.0f) ? 1.0f : clampf(-std::expm1(-ratio), 0.0f, 1.0f);
  return c + (tgt - c) * alpha;
}

[[nodiscard]] inline float gaussianf(float x, float center, float sigma) noexcept {
  const float z = (x - center) / std::max(1e-4f, sigma);
  return std::exp(-0.5f * z * z);
}

[[nodiscard]] inline float wrap_cycle_day(float day) noexcept {
  if (!std::isfinite(day)) return 1.0f;
  float d = std::fmod(day, 28.0f);
  return d < 0.0f ? (d + 28.0f) : d;
}

[[nodiscard]] inline float estimate_nadler_tbv_ml(
    BiologicalSex sex, float height_m, float body_mass_kg) noexcept {
  const float h3 = height_m * height_m * height_m;
  const float liters = (sex == BiologicalSex::Male)
                           ? (0.3669f * h3 + 0.03219f * body_mass_kg + 0.6041f)
                           : (0.3561f * h3 + 0.03308f * body_mass_kg + 0.1833f);
  return clampf(liters * 1000.0f, 2800.0f, 7500.0f);
}

/// Synthesizes endogenous conscious hygiene, grooming & somatic comfort drives from Loops 11-19.
struct ConsciousHygieneComfortDrives {
  bool active_wash_cleansing = false;  // Hand washing / showering clearing skin sweat & surface pathogens
  float pruritus_restlessness_01 = 0.0f;  // Xerotic/sunburn itch & fasting/nausea restlessness drive
  float ocular_dryness_boost_01 = 0.0f;   // Dry-air, dehydration, hypoglycemic & febrile eye-rub cue
  float neck_cold_stiff_boost_01 = 0.0f;  // Cold chills, DOMS, ear fullness & chronic-stress stretch cue
  float hand_nail_groom_cue_01 = 0.0f;    // Palmar friction/blister & cold-hand rubbing/flexing cue
  float hair_sweat_adhere_01 = 0.0f;      // Forehead sweat causing stray hair grooming cue
  float garment_intimate_cue_01 = 0.0f;   // Hygiene/comfort strap/garment check cue (FULL-guarded cycle)
  float lip_dry_rate_mult = 1.0f;         // Mouth-breathing / fever / dehydration lip-drying multiplier
};

[[nodiscard]] inline ConsciousHygieneComfortDrives evaluate_hygiene_comfort_drives(
    const ExtendedSelfRegulationState& st, const ExtendedSelfRegulationInput& in, float age_u) noexcept {
  ConsciousHygieneComfortDrives d{};
  const float rh = clampf(in.ambient_humidity_01, 0.05f, 1.0f);
  const float hyd = clampf(in.hydration_01, 0.0f, 1.0f);
  const float soap = clampf(in.soap_strip_01, 0.0f, 1.0f);
  const float stress = clampf(in.chronic_stress_01, 0.0f, 1.0f);

  // Hand washing / showering with soap clears surface sweat/sebum while excessive dry washing triggers pruritus.
  d.active_wash_cleansing = (soap >= 0.30f);
  const float xerotic_itch = (1.0f - smoothstepf(0.32f, 0.64f, st.dermal.lipid_barrier_01)) * (0.65f + 0.35f * (1.0f - rh));
  const float sunburn_itch = smoothstepf(0.35f, 0.85f, st.dermal.uv_erythema_sunburn_01);
  const float metabolic_restless = 0.35f * smoothstepf(0.76f, 0.96f, st.metabolic.ghrelin_01) +
                                   0.45f * smoothstepf(0.35f, 0.80f, st.enteric.nausea_01);
  d.pruritus_restlessness_01 = clampf(0.65f * xerotic_itch + 0.55f * sunburn_itch + metabolic_restless, 0.0f, 1.0f);

  // Eye blinking / rubbing cue from dry air + dehydration + neuroglycopenic or febrile eye strain.
  const float dry_air_eye = (1.0f - smoothstepf(0.08f, 0.28f, rh)) * (1.0f - smoothstepf(0.20f, 0.50f, hyd));
  const float fatigue_eye = 0.72f * smoothstepf(0.25f, 0.75f, st.metabolic.hypoglycemic_weakness_01) +
                            0.68f * smoothstepf(37.8f, 38.9f, st.immune.core_temp_c);
  d.ocular_dryness_boost_01 = clampf(0.70f * dry_air_eye + fatigue_eye, 0.0f, 0.90f);

  // Stiff neck, rubbing cold hands, DOMS stretching & Eustachian jaw-stretch clearing cues.
  const float doms_stiff = 0.78f * smoothstepf(0.06f, 0.22f, st.acid_base.doms_01);
  const float cold_tense = 0.78f * smoothstepf(0.25f, 0.75f, st.immune.fever_chills_shivering_01) +
                           0.75f * (1.0f - smoothstepf(35.4f, 36.3f, st.immune.core_temp_c));
  const float ear_jaw_cue = 0.72f * smoothstepf(0.35f, 0.78f, st.vestibular.ear_fullness_01);
  const float stress_neck = 0.68f * smoothstepf(0.62f, 0.92f, stress);
  d.neck_cold_stiff_boost_01 = clampf(std::max({doms_stiff, cold_tense, ear_jaw_cue, stress_neck}), 0.0f, 0.90f);

  // Hand/nail friction care & cold-hand tremor rubbing cue.
  d.hand_nail_groom_cue_01 = clampf(
      0.65f * smoothstepf(0.42f, 0.85f, clampf(in.palm_friction_01, 0.0f, 1.0f)) +
      0.55f * smoothstepf(0.32f, 0.78f, st.dermal.palm_blister_risk_01) +
      0.50f * smoothstepf(0.22f, 0.75f, st.metabolic.hypoglycemic_tremor_01), 0.0f, 0.90f);

  // Forehead sweat + stray hair adhesion cue & oral/mouth-breathing lip dryness multiplier.
  d.hair_sweat_adhere_01 = clampf(0.35f * smoothstepf(0.45f, 0.90f, st.micro_behavior.forehead_sweat_accum_01), 0.0f, 0.45f);
  d.lip_dry_rate_mult = 1.0f + 0.55f * (1.0f - smoothstepf(0.15f, 0.55f, hyd)) +
                        0.45f * smoothstepf(0.30f, 0.85f, st.acid_base.epoc_ventilation_drive_01) +
                        0.40f * smoothstepf(37.6f, 39.0f, st.immune.core_temp_c) + 0.25f * age_u +
                        0.30f * smoothstepf(0.15f, 0.65f, st.enteric.mucosal_acid_stress_01);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // FULL edition: menstrual/ovulatory hygiene vigilance gently prompts garment/comfort check during activity/exertion.
  if (st.endocrine_cycle.reproductive_outputs_enabled) {
    const float active_move = smoothstepf(1.8f, 4.5f, clampf(in.metabolic_met, 0.85f, 20.0f));
    const float mens_cue = smoothstepf(10.0f, 24.0f, st.endocrine_cycle.menstrual_flow_rate_ml_day);
    const float spin_cue = smoothstepf(0.60f, 0.92f, st.endocrine_cycle.ovulatory_cervical_spinnbarkeit_boost_01);
    d.garment_intimate_cue_01 = clampf((0.55f * mens_cue + 0.30f * spin_cue) * active_move, 0.0f, 0.65f);
  }
#endif
  return d;
}

}  // namespace

const char* wound_healing_phase_name(WoundHealingPhase phase) noexcept {
  switch (phase) {
    case WoundHealingPhase::None: return "None";
    case WoundHealingPhase::Hemostasis: return "Hemostasis";
    case WoundHealingPhase::Inflammation: return "Inflammation";
    case WoundHealingPhase::ProliferationGranulation: return "ProliferationGranulation";
    case WoundHealingPhase::CollagenRemodeling: return "CollagenRemodeling";
    case WoundHealingPhase::Healed: return "Healed";
  }
  return "None";
}

const char* endocrine_cycle_phase_name(EndocrineCyclePhase phase) noexcept {
  switch (phase) {
    case EndocrineCyclePhase::Inactive: return "Inactive";
    case EndocrineCyclePhase::EarlyFollicular: return "EarlyFollicular";
    case EndocrineCyclePhase::LateFollicular: return "LateFollicular";
    case EndocrineCyclePhase::Ovulatory: return "Ovulatory";
    case EndocrineCyclePhase::Luteal: return "Luteal";
    case EndocrineCyclePhase::Postmenopausal: return "Postmenopausal";
  }
  return "Inactive";
}

const char* micro_behavior_kind_name(MicroBehaviorKind kind) noexcept {
  switch (kind) {
    case MicroBehaviorKind::None: return "None";
    case MicroBehaviorKind::LipLickMoisten: return "LipLickMoisten";
    case MicroBehaviorKind::RubTiredEyes: return "RubTiredEyes";
    case MicroBehaviorKind::TuckHairBehindEar: return "TuckHairBehindEar";
    case MicroBehaviorKind::RollNeckAndShoulders: return "RollNeckAndShoulders";
    case MicroBehaviorKind::CrackKnuckles: return "CrackKnuckles";
    case MicroBehaviorKind::WipeForeheadSweat: return "WipeForeheadSweat";
    case MicroBehaviorKind::AdjustGarmentStrap: return "AdjustGarmentStrap";
    case MicroBehaviorKind::StartleFlinch: return "StartleFlinch";
    case MicroBehaviorKind::CognitiveReappraisal: return "CognitiveReappraisal";
    case MicroBehaviorKind::SocialFacialBlush: return "SocialFacialBlush";
    case MicroBehaviorKind::FidgetFootTap: return "FidgetFootTap";
  }
  return "None";
}

ExtendedSelfRegulationConfig make_extended_self_regulation_config(
    const BodyGenome& genome) noexcept {
  ExtendedSelfRegulationConfig cfg{};
  cfg.age_years = clampf(static_cast<float>(genome.age_years), kMinAdultAge, kMaxAdultAge);
  cfg.sex = genome.sex;
  cfg.height_m = clampf(static_cast<float>(genome.height_m), 1.35f, 2.25f);

  const float fat_frac = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.04f, 0.60f);
  const float smmi = clampf(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.0f, 15.0f);
  const float frame = clampf(static_cast<float>(genome.skeletal_frame_scale), 0.80f, 1.25f);
  const float base_bmi = (genome.sex == BiologicalSex::Male) ? 23.2f : 20.6f;
  const float bmi = clampf(
      base_bmi * frame + (fat_frac - 0.20f) * 26.0f + (smmi - 8.0f) * 0.9f,
      15.5f,
      46.0f);
  cfg.body_mass_kg = clampf(bmi * cfg.height_m * cfg.height_m, 38.0f, 175.0f);
  cfg.baseline_melanin_01 = clampf(static_cast<float>(genome.skin_melanin_fraction), 0.01f, 0.46f);
  cfg.baseline_muscle_mass_index = smmi;
  cfg.initial_core_temp_c = clampf(static_cast<float>(genome.physiology.core_temperature_c), 35.0f, 40.5f);

  if (genome.sex == BiologicalSex::Female) {
    cfg.enable_endocrine_cycle = true;
    const float raw_day = static_cast<float>(genome.physiology.menstrual_cycle_day);
    cfg.initial_cycle_day = (raw_day > 0.0f) ? wrap_cycle_day(raw_day) : 1.0f;
  } else {
    cfg.enable_endocrine_cycle = false;
    cfg.initial_cycle_day = 0.0f;
  }
  return cfg;
}

ExtendedSelfRegulationEngine::ExtendedSelfRegulationEngine(
    const ExtendedSelfRegulationConfig& config) noexcept
    : config_(config) {
  sanitize_config();
  initialize_baselines();
}

ExtendedSelfRegulationEngine::ExtendedSelfRegulationEngine(const BodyGenome& genome) noexcept
    : ExtendedSelfRegulationEngine(make_extended_self_regulation_config(genome)) {}

void ExtendedSelfRegulationEngine::reset(const ExtendedSelfRegulationConfig& config) noexcept {
  config_ = config;
  sanitize_config();
  initialize_baselines();
}

void ExtendedSelfRegulationEngine::reset() noexcept {
  sanitize_config();
  initialize_baselines();
}

void ExtendedSelfRegulationEngine::sanitize_config() noexcept {
  config_.age_years = clampf(config_.age_years, kMinAdultAge, kMaxAdultAge);
  config_.height_m = clampf(config_.height_m, 1.35f, 2.25f);
  config_.body_mass_kg = clampf(config_.body_mass_kg, 35.0f, 180.0f);
  config_.baseline_melanin_01 = clampf(config_.baseline_melanin_01, 0.01f, 0.46f);
  if (config_.baseline_hematocrit_01 > 0.0f) {
    config_.baseline_hematocrit_01 = clampf(config_.baseline_hematocrit_01, 0.25f, 0.56f);
  }
  if (config_.total_blood_volume_ml > 0.0f) {
    config_.total_blood_volume_ml = clampf(config_.total_blood_volume_ml, 2800.0f, 7500.0f);
  }
  config_.insulin_sensitivity_01 = clampf(config_.insulin_sensitivity_01, 0.25f, 1.50f);
  config_.baseline_muscle_mass_index = clampf(config_.baseline_muscle_mass_index, 4.0f, 15.0f);
  config_.initial_cycle_day = wrap_cycle_day(config_.initial_cycle_day);
  config_.initial_core_temp_c = clampf(config_.initial_core_temp_c, 35.0f, 40.5f);
}

void ExtendedSelfRegulationEngine::initialize_baselines() noexcept {
  state_ = ExtendedSelfRegulationState{};
  state_.evaluated_age_years = config_.age_years;
  state_.sex = config_.sex;
  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);

  // Config-derived overrides on top of clinical struct defaults
  state_.metabolic.blood_glucose_mmol_l = 88.0f / kGlucoseMgDlPerMmol;
  state_.metabolic.hours_fasted = 3.0f;
  state_.metabolic.ghrelin_01 = 0.28f;
  state_.metabolic.leptin_satiety_01 = 0.45f;
  state_.immune.core_temp_c = config_.initial_core_temp_c;

  // Loop 14: Nadler blood volume & sex/age-modulated baseline hematocrit
  const float default_hct = (config_.sex == BiologicalSex::Male) ? 0.45f : 0.42f;
  const float base_hct = (config_.baseline_hematocrit_01 > 0.0f)
                             ? config_.baseline_hematocrit_01
                             : clampf(default_hct - 0.025f * age_u, 0.34f, 0.48f);
  const float base_tbv = (config_.total_blood_volume_ml > 0.0f)
                             ? config_.total_blood_volume_ml
                             : estimate_nadler_tbv_ml(config_.sex, config_.height_m, config_.body_mass_kg);
  auto& h = state_.hematopoiesis;
  h.baseline_blood_volume_ml = base_tbv;
  h.baseline_hematocrit_01 = base_hct;
  h.total_blood_volume_ml = base_tbv;
  h.rbc_volume_ml = base_tbv * base_hct;
  h.plasma_volume_ml = base_tbv * (1.0f - base_hct);
  h.hematocrit_01 = base_hct;
  h.hemoglobin_g_dl = base_hct * 33.1f;
  h.marrow_erythropoiesis_01 = 5.0f / 95.0f;
  h.rbc_production_ml_day = h.rbc_volume_ml / 120.0f;

  // Loops 15, 17, 18, 19 age/genome-dependent baselines
  state_.vestibular.vor_yaw_gain = 0.98f - 0.07f * age_u;
  state_.dermal.effective_melanin_01 = config_.baseline_melanin_01;
  state_.dermal.dermal_uv_penetration_01 = clampf(1.0f / (1.0f + 5.5f * config_.baseline_melanin_01), 0.15f, 1.0f);
  state_.msk_calcium.effective_muscle_mass_index = config_.baseline_muscle_mass_index;
  state_.msk_calcium.pth_pg_ml = 34.0f + 12.0f * age_u;

  state_.endocrine_cycle.cycle_day = config_.initial_cycle_day;
  step_endocrine_cycle(0.0f, -1.0f, 0.15f);
  state_.immune.hypothalamic_setpoint_c =
      clampf(37.0f + state_.endocrine_cycle.basal_body_temp_shift_c, 36.5f, 40.5f);

  // Reset internal auxiliary integrators
  last_meal_gi_01_ = 0.65f;
  last_wound_blood_loss_synced_ml_ = 0.0f;
  initial_wound_area_cm2_ = 0.0f;
  renal_hco3_offset_mmol_l_ = 0.0f;
  marrow_delay_signal_01_ = 5.0f / 95.0f;
  vor_velocity_storage_rad_s_ = {0.0f, 0.0f, 0.0f};
  stapedius_fatigue_01_ = 0.0f;
  eustachian_reflex_accum_s_ = 0.0f;
  emesis_refractory_s_ = 0.0f;
  gastric_toxin_pool_01_ = 0.0f;
  uv_melanocyte_signal_01_ = 0.0f;
  uv_acute_dose_ = 0.0f;
  prev_sound_db_ = 42.0f;
  knuckle_crack_toggle_ = 0.0f;
  behavior_cooldown_s_.fill(0.0f);
}

void ExtendedSelfRegulationEngine::ingest_meal(
    float carbs_g,
    float meal_volume_ml,
    float glycemic_index_01,
    float swallowed_air_ml) noexcept {
  const float carbs = clampf(sanitize_nonneg(carbs_g), 0.0f, 350.0f);
  const float vol = (meal_volume_ml > 0.0f)
                        ? clampf(meal_volume_ml, 0.0f, 1400.0f)
                        : (carbs > 0.0f ? clampf(220.0f + 4.0f * carbs, 0.0f, 1100.0f) : 0.0f);
  if (carbs <= 0.0f && vol <= 0.0f) {
    return;
  }
  state_.metabolic.stomach_carb_g = clampf(state_.metabolic.stomach_carb_g + carbs, 0.0f, 450.0f);
  state_.metabolic.stomach_food_ml = clampf(state_.metabolic.stomach_food_ml + vol, 0.0f, 1500.0f);
  last_meal_gi_01_ = clampf(glycemic_index_01, 0.20f, 1.00f);
  state_.metabolic.hours_fasted = 0.0f;
  state_.metabolic.mmc_phase_01 = 0.0f;
  const float air = clampf(sanitize_nonneg(swallowed_air_ml), 0.0f, 250.0f);
  state_.enteric.gastric_gas_ml = clampf(state_.enteric.gastric_gas_ml + air, 20.0f, 500.0f);
}

void ExtendedSelfRegulationEngine::apply_hemorrhage(float blood_loss_ml) noexcept {
  const float requested = sanitize_nonneg(blood_loss_ml);
  if (requested <= 0.0f) {
    return;
  }
  auto& h = state_.hematopoiesis;
  const float min_tbv = 0.35f * h.baseline_blood_volume_ml;
  const float max_removable = std::max(0.0f, h.total_blood_volume_ml - min_tbv);
  const float actual_loss = std::min(requested, max_removable);
  if (actual_loss <= 0.0f) {
    return;
  }
  const float current_hct = clampf(h.rbc_volume_ml / std::max(1.0f, h.total_blood_volume_ml), 0.12f, 0.65f);
  const float lost_rbc = actual_loss * current_hct;
  const float lost_plasma = actual_loss * (1.0f - current_hct);
  h.rbc_volume_ml = std::max(250.0f, h.rbc_volume_ml - lost_rbc);
  h.plasma_volume_ml = std::max(600.0f, h.plasma_volume_ml - lost_plasma);
  h.total_blood_volume_ml = h.rbc_volume_ml + h.plasma_volume_ml;
  h.hematocrit_01 = clampf(h.rbc_volume_ml / std::max(1.0f, h.total_blood_volume_ml), 0.12f, 0.65f);
  h.hemoglobin_g_dl = h.hematocrit_01 * 33.1f;
  h.cumulative_blood_loss_ml += actual_loss;
}

void ExtendedSelfRegulationEngine::inflict_wound(float severity_01, float area_cm2) noexcept {
  const float sev = clampf(severity_01, 0.05f, 1.0f);
  const float area = clampf(area_cm2, 0.1f, 200.0f);
  auto& im = state_.immune;
  im.wound_active = true;
  im.wound_phase = WoundHealingPhase::Hemostasis;
  im.wound_age_days = 0.0f;
  im.wound_severity_01 = std::max(im.wound_severity_01, sev);
  initial_wound_area_cm2_ = area;
  im.wound_area_cm2 = area;
  im.wound_closure_01 = 0.02f;
  im.granulation_tissue_01 = 0.0f;
  im.scar_maturity_01 = 0.0f;
  im.local_erythema_01 = std::max(im.local_erythema_01, 0.25f * sev);
  im.local_edema_01 = std::max(im.local_edema_01, 0.20f * sev);
}

void ExtendedSelfRegulationEngine::inject_pyrogen_challenge(float pathogen_load_01) noexcept {
  const float load = clampf(pathogen_load_01, 0.0f, 1.0f);
  state_.immune.pathogen_burden_01 = std::max(state_.immune.pathogen_burden_01, load);
}

void ExtendedSelfRegulationEngine::apply_calcium_perturbation(float delta_mmol_l) noexcept {
  const float d = clampf(delta_mmol_l, -0.35f, 0.35f);
  auto& m = state_.msk_calcium;
  m.serum_calcium_mmol_l = clampf(m.serum_calcium_mmol_l + d, 2.05f, 2.65f);
  m.ionized_calcium_mmol_l = 0.50f * m.serum_calcium_mmol_l;
}

void ExtendedSelfRegulationEngine::couple_wound_hemostasis(
    const WoundCoagulumState& coagulum,
    float wound_area_cm2) noexcept {
  const float total_loss = sanitize_nonneg(coagulum.total_blood_loss_ml);
  if (total_loss < last_wound_blood_loss_synced_ml_) {
    last_wound_blood_loss_synced_ml_ = 0.0f;
  }
  const float delta_loss = total_loss - last_wound_blood_loss_synced_ml_;
  if (delta_loss > 1e-4f) {
    apply_hemorrhage(delta_loss);
    last_wound_blood_loss_synced_ml_ = total_loss;
  }

  auto& im = state_.immune;
  const bool has_injury = (total_loss > 0.01f) || (coagulum.clot_volume_ml > 0.01f) ||
                          (coagulum.instantaneous_flow_ml_s > 0.0f);
  if (has_injury && !im.wound_active) {
    const float severity = clampf(0.35f + 0.0005f * total_loss + 0.05f * wound_area_cm2, 0.25f, 0.95f);
    inflict_wound(severity, wound_area_cm2);
  }
  if (im.wound_active) {
    im.local_erythema_01 = std::max(im.local_erythema_01, clampf(coagulum.periwound_erythema, 0.0f, 1.0f));
    im.local_edema_01 = std::max(im.local_edema_01, clampf(coagulum.periwound_edema_mm / 3.0f, 0.0f, 1.0f));
    if (coagulum.hemostasis_stage == HemostasisStage::Rebleeding) {
      im.wound_phase = WoundHealingPhase::Hemostasis;
      im.wound_age_days = std::min(im.wound_age_days, 0.05f);
    } else if (coagulum.all_vessels_sealed && im.wound_phase == WoundHealingPhase::Hemostasis &&
               coagulum.hemostasis_stage == HemostasisStage::ScabMaturing) {
      im.wound_age_days = std::max(im.wound_age_days, 0.26f);
      im.wound_phase = WoundHealingPhase::Inflammation;
    }
  }
}

void ExtendedSelfRegulationEngine::apply_to_systemic_hemodynamics_input(
    SystemicHemodynamicsInput& hem_in) const noexcept {
  const auto& h = state_.hematopoiesis;
  const float deficit_ml = std::max(0.0f, h.baseline_blood_volume_ml - h.total_blood_volume_ml);
  hem_in.blood_loss_ml = clampf(deficit_ml, 0.0f, 3000.0f);
  hem_in.prandial_state_01 = clampf(state_.metabolic.stomach_food_ml / 500.0f, 0.0f, 1.0f);
}

void ExtendedSelfRegulationEngine::apply_to_gi_physiology_input(
    GiPhysiologyInput& gi_in) const noexcept {
  const float stomach_ml = state_.metabolic.stomach_food_ml;
  gi_in.prandial_state_01 = clampf(stomach_ml / 500.0f, 0.0f, 1.0f);
  gi_in.meal_volume_ml = clampf(stomach_ml, 0.0f, 1200.0f);
  const float vagal = clampf(
      0.65f + 0.25f * state_.enteric.gastrocolic_urge_boost_01 - 0.35f * state_.enteric.nausea_01,
      0.10f,
      1.0f);
  gi_in.vagal_tone_01 = vagal;
}

const ExtendedSelfRegulationState& ExtendedSelfRegulationEngine::step(
    float dt_s,
    const ExtendedSelfRegulationInput& in) noexcept {
  const float clean_dt = sanitize_nonneg(dt_s);

  // Clear single-step pulse indicators before advancing
  state_.metabolic.borborygmi_event = false;
  state_.metabolic.borborygmi_intensity_01 = 0.0f;
  state_.vestibular.eustachian_pop_trigger = false;
  state_.enteric.eructation_trigger = false;
  state_.enteric.emesis_trigger = false;
  state_.micro_behavior.triggered_this_step.fill(false);

  // Process instantaneous bolus/event inputs
  if (in.meal_carbs_g > 0.0f || in.meal_volume_ml > 0.0f) {
    ingest_meal(in.meal_carbs_g, in.meal_volume_ml, in.meal_glycemic_index_01, 16.0f);
  }
  if (in.acute_hemorrhage_ml > 0.0f) {
    apply_hemorrhage(in.acute_hemorrhage_ml);
  }
  if (in.wound_severity_01 > 0.0f) {
    if (!state_.immune.wound_active || state_.immune.wound_phase == WoundHealingPhase::Healed) {
      inflict_wound(in.wound_severity_01, in.wound_area_cm2);
    } else {
      state_.immune.wound_severity_01 = std::max(
          state_.immune.wound_severity_01, clampf(in.wound_severity_01, 0.05f, 1.0f));
    }
  }
  if (in.swallowed_air_ml > 0.0f) {
    state_.enteric.gastric_gas_ml = clampf(
        state_.enteric.gastric_gas_ml + clampf(in.swallowed_air_ml, 0.0f, 350.0f), 20.0f, 550.0f);
  }
  if (std::fabs(in.calcium_perturbation_mmol_l) > 1e-6f) {
    apply_calcium_perturbation(in.calcium_perturbation_mmol_l);
  }

  // Evaluate Loop 19 (28-day Endocrine Cycle) first so luteal BBT shift feeds Loop 13 setpoint
  step_endocrine_cycle(clean_dt, in.cycle_day_override, clampf(in.chronic_stress_01, 0.0f, 1.0f));

  // Fast sensory reflexes (Loop 15: VOR, 15 ms Stapedius, Eustachian ear-pop)
  step_vestibular_acoustic(clean_dt, in);

  // Determine adaptive substepping for coupled physiological ODEs
  const float met = clampf(in.metabolic_met, 0.85f, 20.0f);
  const float gi_01 = clampf(in.meal_glycemic_index_01, 0.20f, 1.00f);
  const float eccentric = (in.eccentric_muscle_strain_01 >= 0.0f)
                              ? clampf(in.eccentric_muscle_strain_01, 0.0f, 1.0f)
                              : -1.0f;
  const float hypovent = clampf(in.hypoventilation_01, 0.0f, 1.0f);
  const float pathogen = clampf(in.pathogen_load_01, 0.0f, 1.0f);
  const float antipyretic = clampf(in.antipyretic_01, 0.0f, 1.0f);
  const float altitude_m = clampf(in.altitude_m, 0.0f, 6000.0f);
  const float hydration = clampf(in.hydration_01, 0.0f, 1.0f);
  const float motion_conflict = clampf(in.motion_conflict_01, 0.0f, 1.0f);
  const float gastric_toxin = clampf(in.gastric_toxin_01, 0.0f, 1.0f);
  const float nsaid = clampf(in.nsaid_or_irritant_01, 0.0f, 1.0f);

  int n_steps = 1;
  if (clean_dt > 30.0f) {
    const float max_sub = (clean_dt <= 3600.0f) ? 30.0f : 300.0f;
    n_steps = std::clamp(static_cast<int>(std::ceil(clean_dt / max_sub)), 1, 360);
  }
  const float sub_dt = (clean_dt > 0.0f) ? (clean_dt / static_cast<float>(n_steps)) : 0.0f;

  for (int i = 0; i < n_steps; ++i) {
    step_metabolic_substep(sub_dt, met, gi_01);
    step_acid_base_substep(sub_dt, met, eccentric, hypovent);
    step_immune_healing_substep(sub_dt, pathogen, antipyretic, in.core_temp_override_c);
    step_hematopoiesis_substep(sub_dt, altitude_m, hydration);
    step_enteric_substep(sub_dt, motion_conflict, gastric_toxin, nsaid);
    step_dermal_substep(sub_dt, in);
    step_msk_calcium_substep(sub_dt, in);
  }

  // Conscious hand/skin washing (`soap_strip_01`) clears surface microbial contamination when no systemic drive persists.
  const float soap_wash = clampf(in.soap_strip_01, 0.0f, 1.0f);
  if (clean_dt > 0.0f && soap_wash >= 0.25f && pathogen <= 0.05f && state_.immune.pathogen_burden_01 > 0.0f) {
    state_.immune.pathogen_burden_01 =
        exp_approach(state_.immune.pathogen_burden_01, 0.0f, clean_dt, 1800.0f / (0.5f + soap_wash));
  }
  // Conscious hydration supports basal/oral salivary flow and post-meal mucosal recovery.
  if (hydration < 0.50f) {
    const float dry_saliva = 0.72f + 0.56f * hydration;
    state_.enteric.effective_saliva_ml_min = clampf(state_.enteric.effective_saliva_ml_min * dry_saliva, 0.18f, 2.20f);
  }

  // Loop 20: Conscious micro-behaviors & emotional self-regulation (coupled to Loops 11-19)
  step_micro_behavior(clean_dt, in);

  state_.simulation_time_s += static_cast<double>(clean_dt);
  prev_sound_db_ = clampf(in.sound_db, 0.0f, 145.0f);
  return state_;
}

void ExtendedSelfRegulationEngine::step_metabolic_substep(
    float dt_s,
    float met,
    float gi_01) noexcept {
  auto& m = state_.metabolic;
  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);
  const float eff_sens = config_.insulin_sensitivity_01 * (1.0f - 0.20f * age_u);
  const float vd_dl = 1.90f * config_.body_mass_kg;

  if (dt_s <= 0.0f) {
    m.blood_glucose_mmol_l = m.blood_glucose_mg_dl / kGlucoseMgDlPerMmol;
    return;
  }

  // 1. Gastric emptying & intestinal carbohydrate absorption
  const float active_gi = (m.stomach_carb_g > 0.1f || m.gut_carb_g > 0.1f) ? last_meal_gi_01_ : gi_01;
  const float tau_stomach_s = 1350.0f - 400.0f * active_gi;
  const float tau_gut_s = 1400.0f - 420.0f * active_gi;

  const float stomach_carb_next = exp_approach(m.stomach_carb_g, 0.0f, dt_s, tau_stomach_s);
  const float emptied_carb_g = std::max(0.0f, m.stomach_carb_g - stomach_carb_next);
  m.stomach_carb_g = stomach_carb_next;

  const float gut_in_rate_g_s = emptied_carb_g / dt_s;
  const float gut_eq_g = gut_in_rate_g_s * tau_gut_s;
  const float gut_before = m.gut_carb_g;
  const float gut_next = exp_approach(gut_before, gut_eq_g, dt_s, tau_gut_s);
  const float absorbed_carb_g = std::max(0.0f, gut_before + emptied_carb_g - gut_next);
  m.gut_carb_g = std::max(0.0f, gut_next);

  const float meal_dg_dt = (absorbed_carb_g * 1000.0f) / (std::max(50.0f, vd_dl) * dt_s);
  m.stomach_food_ml = exp_approach(m.stomach_food_ml, 0.0f, dt_s, 2700.0f);

  // 2. Pancreatic beta-cell insulin & remote interstitial GLUT4 action
  const float g = m.blood_glucose_mg_dl;
  float target_insulin = 6.0f;
  if (g >= 88.0f) {
    const float dg = g - 88.0f;
    target_insulin = 6.0f + 1.65f * dg + 0.009f * dg * dg;
  } else {
    target_insulin = 6.0f - 0.14f * (88.0f - g);
  }
  target_insulin = clampf(target_insulin, 2.0f, 145.0f);
  const float tau_ins = (target_insulin > m.insulin_uiu_ml) ? 300.0f : 480.0f;
  m.insulin_uiu_ml = exp_approach(m.insulin_uiu_ml, target_insulin, dt_s, tau_ins);

  const float target_ins_act = clampf(m.insulin_uiu_ml / 100.0f, 0.02f, 1.35f);
  m.insulin_action_01 = exp_approach(m.insulin_action_01, target_ins_act, dt_s, 600.0f);

  // 3. Pancreatic alpha-cell glucagon
  const float target_glucagon = clampf(
      65.0f + 6.5f * std::max(0.0f, 88.0f - g) + 2.2f * std::max(0.0f, m.hours_fasted - 4.0f) +
          14.0f * std::max(0.0f, met - 2.0f) - 0.35f * std::max(0.0f, g - 95.0f),
      28.0f,
      280.0f);
  m.glucagon_pg_ml = exp_approach(m.glucagon_pg_ml, target_glucagon, dt_s, 420.0f);

  // 4. Hepatic endogenous glucose production (glycogenolysis + gluconeogenesis) & clearance
  const float b_basal = 1.65e-4f;
  const float b_ins = 1.35e-3f * std::max(0.0f, m.insulin_action_01 - 0.06f) * eff_sens;
  const float b_ex = 7.5e-5f * std::max(0.0f, met - 1.15f);
  const float b_total = b_basal + b_ins + b_ex;

  const float egp_base = b_basal * 88.0f;
  const float ins_suppress = 1.0f / (1.0f + 7.0f * std::max(0.0f, m.insulin_action_01 - 0.06f));
  const float glu_excess = clampf((m.glucagon_pg_ml - 65.0f) / 65.0f, 0.0f, 2.2f);
  const float glyc_avail = clampf(m.liver_glycogen_g / 25.0f, 0.0f, 1.0f);
  const float glyc_taper = 0.72f + 0.28f * clampf(m.liver_glycogen_g / 95.0f, 0.0f, 1.0f);

  const float egp_glyc =
      0.45f * egp_base * glyc_avail * glyc_taper * (1.0f + 1.45f * glu_excess) * ins_suppress;
  const float egp_gng =
      0.55f * egp_base * (1.0f + 0.55f * glu_excess) * ins_suppress;
  const float total_source = egp_glyc + egp_gng + meal_dg_dt;

  const float g_eq = clampf(total_source / std::max(1e-6f, b_total), 35.0f, 340.0f);
  m.blood_glucose_mg_dl = clampf(
      exp_approach(m.blood_glucose_mg_dl, g_eq, dt_s, 1.0f / std::max(1e-6f, b_total)),
      35.0f,
      340.0f);
  m.blood_glucose_mmol_l = m.blood_glucose_mg_dl / kGlucoseMgDlPerMmol;

  // Update liver glycogen (glycogenolysis consumption vs postprandial insulin glycogenesis)
  const float glyc_used_g = egp_glyc * vd_dl * dt_s / 1000.0f;
  const float glyc_stored_g =
      (m.blood_glucose_mg_dl > 92.0f)
          ? (0.32f * b_ins * m.blood_glucose_mg_dl * vd_dl * dt_s / 1000.0f)
          : 0.0f;
  m.liver_glycogen_g = clampf(m.liver_glycogen_g - glyc_used_g + glyc_stored_g, 0.0f, 130.0f);

  // 5. Hypoglycemia neuroglycopenic / adrenergic symptom drives (< 68 mg/dL)
  m.hypoglycemic_tremor_01 = clampf((68.0f - m.blood_glucose_mg_dl) / 22.0f, 0.0f, 1.0f);
  m.hypoglycemic_weakness_01 = clampf((70.0f - m.blood_glucose_mg_dl) / 25.0f, 0.0f, 1.0f);

  // 6. Fasting clock, Ghrelin/Leptin appetite balance & 90-min MMC stomach growling (borborygmi)
  const float fullness_01 = clampf(m.stomach_food_ml / 420.0f, 0.0f, 1.0f);
  if (m.stomach_food_ml > 45.0f) {
    m.hours_fasted = exp_approach(m.hours_fasted, 0.0f, dt_s, 240.0f);
    m.mmc_phase_01 = 0.0f;
  } else {
    m.hours_fasted = clampf(m.hours_fasted + dt_s / 3600.0f, 0.0f, 168.0f);
  }

  const float target_ghrelin = clampf(
      0.10f + 0.85f * smoothstepf(1.5f, 13.0f, m.hours_fasted) * (1.0f - 0.85f * fullness_01) -
          0.18f * clampf((m.insulin_uiu_ml - 10.0f) / 60.0f, 0.0f, 1.0f),
      0.05f,
      0.98f);
  const float target_leptin = clampf(
      0.15f + 0.62f * fullness_01 + 0.25f * clampf((m.insulin_uiu_ml - 8.0f) / 55.0f, 0.0f, 1.0f) -
          0.10f * smoothstepf(6.0f, 14.0f, m.hours_fasted),
      0.08f,
      0.98f);
  m.ghrelin_01 = exp_approach(m.ghrelin_01, target_ghrelin, dt_s, 900.0f);
  m.leptin_satiety_01 = exp_approach(m.leptin_satiety_01, target_leptin, dt_s, 900.0f);

  if (m.stomach_food_ml <= 45.0f && m.hours_fasted >= 3.5f) {
    const float next_phase = m.mmc_phase_01 + dt_s / 5400.0f;
    const uint32_t wraps = static_cast<uint32_t>(std::floor(next_phase));
    m.mmc_phase_01 = next_phase - static_cast<float>(wraps);
    if (wraps > 0u && m.ghrelin_01 >= 0.45f) {
      m.borborygmi_event = true;
      m.borborygmi_count += wraps;
      m.borborygmi_intensity_01 = std::max(
          m.borborygmi_intensity_01, clampf(0.35f + 0.60f * m.ghrelin_01, 0.0f, 1.0f));
    }
  }
}

void ExtendedSelfRegulationEngine::step_acid_base_substep(
    float dt_s,
    float met,
    float eccentric_01,
    float hypovent_01) noexcept {
  auto& ab = state_.acid_base;
  if (dt_s <= 0.0f) {
    return;
  }

  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);
  const float lt_met = 6.0f - 2.0f * age_u;
  const float excess_met = std::max(0.0f, met - lt_met);

  // 1. Anaerobic muscle lactate generation & Cori-cycle / aerobic clearance
  const float lac_prod = 0.0055f * excess_met + 0.00035f * excess_met * excess_met;
  const float k_clear = (1.0f / 820.0f) * (1.0f + 0.40f * ab.epoc_ventilation_drive_01);
  const float lac_eq = 0.88f + lac_prod / k_clear;
  ab.blood_lactate_mmol_l = clampf(
      exp_approach(ab.blood_lactate_mmol_l, lac_eq, dt_s, 1.0f / k_clear),
      0.40f,
      24.0f);

  // 2. Bicarbonate buffer titration & slow renal HCO3- compensation
  const float delta_lac = std::max(0.0f, ab.blood_lactate_mmol_l - 0.90f);
  const float target_renal_offset = clampf(0.20f * delta_lac, 0.0f, 4.0f);
  const float tau_renal = (target_renal_offset > renal_hco3_offset_mmol_l_) ? 10800.0f : 3600.0f;
  renal_hco3_offset_mmol_l_ = exp_approach(renal_hco3_offset_mmol_l_, target_renal_offset, dt_s, tau_renal);

  const float target_hco3 = clampf(24.0f - 0.84f * delta_lac + renal_hco3_offset_mmol_l_, 8.0f, 34.0f);
  ab.bicarbonate_mmol_l = exp_approach(ab.bicarbonate_mmol_l, target_hco3, dt_s, 35.0f);
  ab.renal_hco3_recovery_01 = clampf((24.0f - ab.bicarbonate_mmol_l) / 10.0f, 0.0f, 1.0f);

  // 3. Oxygen debt & compensatory EPOC hyperventilation drive
  const float o2_debt_target = clampf(0.45f * delta_lac + 0.55f * excess_met, 0.0f, 12.0f);
  const float tau_o2 = (o2_debt_target > ab.oxygen_debt_l) ? 45.0f : 650.0f;
  ab.oxygen_debt_l = exp_approach(ab.oxygen_debt_l, o2_debt_target, dt_s, tau_o2);

  const float acidosis_drive = clampf((24.0f - ab.bicarbonate_mmol_l) / 11.5f, 0.0f, 1.0f);
  const float target_epoc = clampf(
      0.55f * acidosis_drive + 0.45f * clampf(ab.oxygen_debt_l / 6.0f, 0.0f, 1.0f),
      0.0f,
      1.0f);
  ab.epoc_ventilation_drive_01 = exp_approach(ab.epoc_ventilation_drive_01, target_epoc, dt_s, 30.0f);

  const float raw_vent = 6.5f + 5.2f * std::max(0.0f, met - 1.15f) + 28.0f * ab.epoc_ventilation_drive_01;
  ab.minute_ventilation_l_min = clampf(raw_vent * (1.0f - 0.55f * hypovent_01), 3.0f, 140.0f);

  // 4. Respiratory PaCO2 compensation & Henderson-Hasselbalch arterial pH
  const float target_paco2 = clampf(
      40.0f - 10.0f * ab.epoc_ventilation_drive_01 + 18.0f * hypovent_01,
      22.0f,
      62.0f);
  ab.paco2_mmhg = exp_approach(ab.paco2_mmhg, target_paco2, dt_s, 45.0f);

  const float ratio = std::max(1.0f, ab.bicarbonate_mmol_l) / (0.0301f * std::max(10.0f, ab.paco2_mmhg));
  ab.arterial_ph = clampf(6.10f + std::log10(ratio), 6.80f, 7.65f);
  ab.base_excess_mmol_l = clampf(
      (ab.bicarbonate_mmol_l - 24.0f) + 14.8f * (ab.arterial_ph - 7.40f),
      -22.0f,
      14.0f);

  // 5. Delayed-Onset Muscle Soreness (DOMS) 2-stage inflammatory cascade (peaks ~24-48 h)
  const float strain = (eccentric_01 >= 0.0f)
                           ? eccentric_01
                           : clampf((met - 5.5f) / 8.5f, 0.0f, 1.0f);
  const float tau_damage = (strain > ab.muscle_microtrauma_01) ? 900.0f : (28.0f * 3600.0f);
  ab.muscle_microtrauma_01 = exp_approach(ab.muscle_microtrauma_01, strain, dt_s, tau_damage);

  const float doms_target = clampf(1.85f * ab.muscle_microtrauma_01, 0.0f, 1.0f);
  const float tau_doms = (doms_target > ab.doms_01) ? (18.0f * 3600.0f) : (36.0f * 3600.0f);
  ab.doms_01 = exp_approach(ab.doms_01, doms_target, dt_s, tau_doms);
}

void ExtendedSelfRegulationEngine::step_immune_healing_substep(
    float dt_s,
    float pathogen_in,
    float antipyretic_01,
    float core_override_c) noexcept {
  auto& im = state_.immune;
  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);

  // 1. Pathogen burden, innate cellular defense & pyrogenic cytokines
  if (dt_s > 0.0f) {
    if (pathogen_in > im.pathogen_burden_01) {
      im.pathogen_burden_01 = exp_approach(im.pathogen_burden_01, pathogen_in, dt_s, 1200.0f);
    } else {
      const float clearance_boost = 0.65f + 0.75f * im.neutrophil_activity_01 + 0.85f * im.macrophage_activity_01;
      im.pathogen_burden_01 = exp_approach(im.pathogen_burden_01, pathogen_in, dt_s, 4200.0f / clearance_boost);
    }

    const float wound_infl_cue =
        (im.wound_active && (im.wound_phase == WoundHealingPhase::Inflammation ||
                             im.wound_phase == WoundHealingPhase::Hemostasis))
            ? (0.65f * im.wound_severity_01)
            : 0.0f;

    const float target_neut = clampf(0.08f + 0.85f * im.pathogen_burden_01 + 0.55f * wound_infl_cue, 0.05f, 1.0f);
    const float target_mac = clampf(
        0.10f + 0.80f * im.pathogen_burden_01 + 0.65f * wound_infl_cue +
            0.35f * im.granulation_tissue_01,
        0.05f,
        1.0f);
    im.neutrophil_activity_01 = exp_approach(
        im.neutrophil_activity_01, target_neut, dt_s, (target_neut > im.neutrophil_activity_01) ? 1200.0f : 7200.0f);
    im.macrophage_activity_01 = exp_approach(
        im.macrophage_activity_01, target_mac, dt_s, (target_mac > im.macrophage_activity_01) ? 3600.0f : 14400.0f);

    const float target_pyrogen = clampf(im.pathogen_burden_01 * 1.05f, 0.0f, 1.0f);
    const float tau_pyro = (target_pyrogen > im.cytokine_pyrogen_01) ? 720.0f : 1500.0f;
    im.cytokine_pyrogen_01 = exp_approach(im.cytokine_pyrogen_01, target_pyrogen, dt_s, tau_pyro);
  }

  // 2. Hypothalamic fever setpoint & thermoregulatory chills / breaking-sweat error response
  const float fever_shift_c = 2.05f * im.cytokine_pyrogen_01 * (1.0f - 0.82f * antipyretic_01);
  im.hypothalamic_setpoint_c = clampf(
      37.0f + fever_shift_c + state_.endocrine_cycle.basal_body_temp_shift_c,
      36.5f,
      40.5f);

  if (core_override_c >= 0.0f) {
    im.core_temp_c = clampf(core_override_c, 32.0f, 42.5f);
  } else if (dt_s > 0.0f) {
    const float tau_core = (im.hypothalamic_setpoint_c > im.core_temp_c) ? 2100.0f : 1800.0f;
    im.core_temp_c = clampf(
        exp_approach(im.core_temp_c, im.hypothalamic_setpoint_c, dt_s, tau_core),
        34.0f,
        41.5f);
  }

  const float temp_err_c = im.hypothalamic_setpoint_c - im.core_temp_c;
  if (temp_err_c > 0.08f) {
    im.fever_chills_shivering_01 = clampf((temp_err_c - 0.08f) / 1.05f, 0.0f, 1.0f);
    im.fever_breaking_sweat_01 = 0.0f;
  } else if (temp_err_c < -0.08f) {
    im.fever_chills_shivering_01 = 0.0f;
    im.fever_breaking_sweat_01 = clampf((-temp_err_c - 0.08f) / 1.05f, 0.0f, 1.0f);
  } else {
    im.fever_chills_shivering_01 = 0.0f;
    im.fever_breaking_sweat_01 = 0.0f;
  }

  // 3. 4-Phase Tissue Wound Healing (0..30+ days)
  float wound_erythema = 0.0f;
  float wound_edema = 0.0f;
  if (im.wound_active) {
    im.wound_age_days += dt_s / 86400.0f;
    const float age_heal_rate = 1.0f - 0.30f * age_u;
    const float sev_scale = 0.78f + 0.40f * im.wound_severity_01;
    const float d_eff = (im.wound_age_days * age_heal_rate) / sev_scale;

    if (d_eff < 0.25f) {
      im.wound_phase = WoundHealingPhase::Hemostasis;
    } else if (d_eff < 3.0f) {
      im.wound_phase = WoundHealingPhase::Inflammation;
    } else if (d_eff < 12.0f) {
      im.wound_phase = WoundHealingPhase::ProliferationGranulation;
    } else if (d_eff < 32.0f) {
      im.wound_phase = WoundHealingPhase::CollagenRemodeling;
    } else {
      im.wound_phase = WoundHealingPhase::Healed;
    }

    im.wound_closure_01 = clampf(
        0.02f + 0.10f * smoothstepf(0.25f, 3.0f, d_eff) +
            0.84f * smoothstepf(2.5f, 12.5f, d_eff) +
            0.04f * smoothstepf(12.5f, 22.0f, d_eff),
        0.0f,
        1.0f);
    im.granulation_tissue_01 = clampf(
        smoothstepf(2.0f, 7.5f, d_eff) * (1.0f - smoothstepf(9.5f, 24.0f, d_eff)),
        0.0f,
        1.0f);
    im.scar_maturity_01 = clampf(smoothstepf(9.5f, 30.0f, d_eff), 0.0f, 1.0f);
    im.wound_area_cm2 = std::max(0.0f, initial_wound_area_cm2_ * (1.0f - im.wound_closure_01));

    wound_erythema = im.wound_severity_01 * (0.25f + 0.70f * gaussianf(d_eff, 1.8f, 2.2f)) *
                     (1.0f - 0.85f * smoothstepf(8.0f, 26.0f, d_eff));
    wound_edema = im.wound_severity_01 * gaussianf(d_eff, 1.3f, 1.8f) *
                  (1.0f - smoothstepf(4.0f, 9.0f, d_eff));
  } else {
    im.wound_phase = WoundHealingPhase::None;
    im.wound_closure_01 = 1.0f;
    im.granulation_tissue_01 = 0.0f;
    im.scar_maturity_01 = 0.0f;
  }

  const float target_erythema = clampf(wound_erythema + 0.35f * im.pathogen_burden_01, 0.0f, 1.0f);
  const float target_edema = clampf(wound_edema + 0.25f * im.pathogen_burden_01, 0.0f, 1.0f);
  im.local_erythema_01 = exp_approach(im.local_erythema_01, target_erythema, dt_s, 1800.0f);
  im.local_edema_01 = exp_approach(im.local_edema_01, target_edema, dt_s, 1800.0f);
}

void ExtendedSelfRegulationEngine::step_hematopoiesis_substep(
    float dt_s,
    float altitude_m,
    float hydration_01) noexcept {
  auto& h = state_.hematopoiesis;
  if (dt_s <= 0.0f) {
    return;
  }

  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);

  // 1. Starling transcapillary interstitial-to-plasma refill (6..24 h) & natriuretic volume balance
  const float target_plasma = std::max(0.35f * h.baseline_blood_volume_ml, h.baseline_blood_volume_ml - h.rbc_volume_ml);
  const float hyd_factor = 0.45f + 0.80f * clampf(hydration_01, 0.0f, 1.0f);
  const float tau_plasma = (target_plasma > h.plasma_volume_ml)
                               ? ((7.5f * 3600.0f) / hyd_factor)
                               : (12.0f * 3600.0f);
  const float plasma_prev = h.plasma_volume_ml;
  h.plasma_volume_ml = exp_approach(h.plasma_volume_ml, target_plasma, dt_s, tau_plasma);
  h.starling_refill_rate_ml_hr = std::max(0.0f, (h.plasma_volume_ml - plasma_prev) * (3600.0f / dt_s));

  // 2. Renal peritubular hypoxia -> Erythropoietin (EPO) surge -> Marrow RBC erythropoiesis (14..35 days)
  const float hct_now = clampf(h.rbc_volume_ml / std::max(1.0f, h.rbc_volume_ml + h.plasma_volume_ml), 0.12f, 0.65f);
  const float hct_deficit = h.baseline_hematocrit_01 - hct_now;
  const float alt_hypoxia = clampf((altitude_m - 1200.0f) / 4800.0f, 0.0f, 1.0f);
  const float target_epo = clampf(
      10.0f + 1350.0f * std::max(0.0f, hct_deficit) - 120.0f * std::max(0.0f, -hct_deficit) +
          45.0f * alt_hypoxia,
      5.0f,
      220.0f);
  h.epo_miu_ml = exp_approach(h.epo_miu_ml, target_epo, dt_s, 8.0f * 3600.0f);

  const float epo_norm = clampf((h.epo_miu_ml - 5.0f) / 95.0f, 0.0f, 1.85f);
  marrow_delay_signal_01_ = exp_approach(marrow_delay_signal_01_, epo_norm, dt_s, 2.0f * 86400.0f);
  h.marrow_erythropoiesis_01 = clampf(marrow_delay_signal_01_ / 1.4f, 0.0f, 1.0f);
  h.reticulocyte_pct = clampf(0.85f + 4.8f * h.marrow_erythropoiesis_01, 0.4f, 8.5f);

  const float baseline_rbc_ml = h.baseline_blood_volume_ml * h.baseline_hematocrit_01;
  const float base_prod_ml_day = baseline_rbc_ml / 120.0f;
  const float rest_signal = 5.0f / 95.0f;
  const float excess_signal = marrow_delay_signal_01_ - rest_signal;
  const float marrow_gain = (excess_signal >= 0.0f)
                                ? (1.0f + 4.0f * excess_signal * (1.0f - 0.18f * age_u))
                                : (1.0f + 3.5f * excess_signal);
  h.rbc_production_ml_day = base_prod_ml_day * clampf(marrow_gain, 0.35f, 4.9f);

  // Exact affine ODE for RBC mass: d(RBC)/dt = prod - RBC / 120 days
  const float rbc_eq = h.rbc_production_ml_day * 120.0f;
  h.rbc_volume_ml = clampf(
      exp_approach(h.rbc_volume_ml, rbc_eq, dt_s, 120.0f * 86400.0f),
      250.0f,
      4200.0f);

  h.total_blood_volume_ml = h.rbc_volume_ml + h.plasma_volume_ml;
  h.hematocrit_01 = clampf(h.rbc_volume_ml / std::max(1.0f, h.total_blood_volume_ml), 0.12f, 0.65f);
  h.hemoglobin_g_dl = h.hematocrit_01 * 33.1f;
}

void ExtendedSelfRegulationEngine::step_vestibular_acoustic(
    float dt_s,
    const ExtendedSelfRegulationInput& in) noexcept {
  auto& v = state_.vestibular;
  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);

  // 1. Vestibulo-Ocular Reflex (VOR) with brainstem velocity-storage high-pass (T_vs = 16 s)
  const float yaw_gain = 0.98f - 0.07f * age_u;
  const float pitch_gain = yaw_gain;
  const float roll_gain = 0.55f - 0.06f * age_u;
  v.vor_yaw_gain = yaw_gain;

  const std::array<float, 3> gains = {pitch_gain, yaw_gain, roll_gain};
  for (size_t axis = 0u; axis < 3u; ++axis) {
    const float w_head = clampf(in.head_omega_rad_s[axis], -25.0f, 25.0f);
    v.head_omega_rad_s[axis] = w_head;
    const float sensed = w_head - vor_velocity_storage_rad_s_[axis];
    const float eye_rad_s = -gains[axis] * sensed;
    v.vor_eye_omega_rad_s[axis] = eye_rad_s;
    v.vor_eye_omega_deg_s[axis] = eye_rad_s * kRadToDeg;
    if (dt_s > 0.0f) {
      vor_velocity_storage_rad_s_[axis] =
          exp_approach(vor_velocity_storage_rad_s_[axis], w_head, dt_s, 16.0f);
    }
  }

  // 2. Rapid 15 ms Acoustic Stapedius Muscle Reflex (> 80 dB SPL cochlear protection)
  const float sound = clampf(in.sound_db, 0.0f, 145.0f);
  const float excess_db = std::max(0.0f, sound - 80.0f);
  if (dt_s > 0.0f) {
    const float fatigue_target = (sound > 85.0f) ? 0.30f : 0.0f;
    const float tau_fat = (fatigue_target > stapedius_fatigue_01_) ? 30.0f : 15.0f;
    stapedius_fatigue_01_ = exp_approach(stapedius_fatigue_01_, fatigue_target, dt_s, tau_fat);
  }
  const float target_stap = clampf(excess_db / 28.0f, 0.0f, 1.0f) * (1.0f - stapedius_fatigue_01_);
  if (dt_s > 0.0f) {
    const float tau_stap = (target_stap > v.stapedius_contraction_01) ? 0.015f : 0.120f;
    v.stapedius_contraction_01 = exp_approach(v.stapedius_contraction_01, target_stap, dt_s, tau_stap);
  }
  v.stapedius_attenuation_db = 18.0f * v.stapedius_contraction_01;
  v.cochlear_effective_db = std::max(0.0f, sound - v.stapedius_attenuation_db);

  // 3. Eustachian Tube Barometric Pressure Equalization (Swallow / Valsalva / Ear-Pop Reflex)
  const float eff_ambient_kpa = clampf(in.ambient_pressure_kpa + in.delta_pressure_kpa, 40.0f, 200.0f);
  const float delta_kpa = v.middle_ear_pressure_kpa - eff_ambient_kpa;
  const float abs_delta = std::fabs(delta_kpa);
  const float pop_thresh = (delta_kpa > 0.0f) ? 2.5f : 3.5f;

  if (abs_delta >= pop_thresh || (in.voluntary_swallow_or_valsalva && abs_delta >= 0.6f)) {
    eustachian_reflex_accum_s_ += dt_s;
    const float latency_s = in.voluntary_swallow_or_valsalva ? 0.0f : (abs_delta >= 6.0f ? 0.35f : 1.50f);
    if (eustachian_reflex_accum_s_ >= latency_s) {
      v.eustachian_pop_trigger = true;
      ++v.eustachian_pop_count;
      // Hydration & younger tubal compliance improve voluntary Eustachian pressure equalization.
      const float tubal_eff = clampf(0.88f + 0.08f * clampf(in.hydration_01, 0.0f, 1.0f) - 0.05f * age_u, 0.80f, 0.96f);
      v.middle_ear_pressure_kpa =
          v.middle_ear_pressure_kpa + (eff_ambient_kpa - v.middle_ear_pressure_kpa) * tubal_eff;
      eustachian_reflex_accum_s_ = 0.0f;
    }
  } else {
    eustachian_reflex_accum_s_ = 0.0f;
    if (dt_s > 0.0f) v.middle_ear_pressure_kpa = exp_approach(v.middle_ear_pressure_kpa, eff_ambient_kpa, dt_s, 1800.0f);
  }
  v.tympanic_pressure_delta_kpa = v.middle_ear_pressure_kpa - eff_ambient_kpa;
  v.ear_fullness_01 = clampf(std::fabs(v.tympanic_pressure_delta_kpa) / 10.0f, 0.0f, 1.0f);
}

void ExtendedSelfRegulationEngine::step_enteric_substep(
    float dt_s,
    float motion_conflict_01,
    float gastric_toxin_01,
    float nsaid_01) noexcept {
  auto& e = state_.enteric;
  if (dt_s <= 0.0f) {
    return;
  }

  // 1. Gastrocolic reflex driven by postprandial gastric distension
  const float meal_stretch_01 = clampf(state_.metabolic.stomach_food_ml / 420.0f, 0.0f, 1.0f);
  const float target_gc = 0.85f * meal_stretch_01;
  const float tau_gc = (target_gc > e.gastrocolic_urge_boost_01) ? 420.0f : 2400.0f;
  e.gastrocolic_urge_boost_01 = exp_approach(e.gastrocolic_urge_boost_01, target_gc, dt_s, tau_gc);

  // 2. Gastric HCl pH & mucosal bicarbonate-mucus barrier homeostasis
  const float target_ph = 1.80f + 1.85f * meal_stretch_01;
  e.gastric_ph = exp_approach(e.gastric_ph, target_ph, dt_s, 480.0f);

  const float tau_tox = (gastric_toxin_01 > gastric_toxin_pool_01_) ? 30.0f : 1200.0f;
  gastric_toxin_pool_01_ = exp_approach(gastric_toxin_pool_01_, gastric_toxin_01, dt_s, tau_tox);

  const float barrier_erosion = 0.55f * nsaid_01 + 0.35f * gastric_toxin_pool_01_;
  const float target_barrier = clampf(0.94f - barrier_erosion, 0.20f, 0.98f);
  const float tau_barrier = (target_barrier < e.mucosal_barrier_01) ? 1800.0f : 14400.0f;
  e.mucosal_barrier_01 = exp_approach(e.mucosal_barrier_01, target_barrier, dt_s, tau_barrier);

  const float acid_aggr = clampf((3.5f - e.gastric_ph) / 2.0f, 0.0f, 1.0f);
  e.mucosal_acid_stress_01 = clampf((0.80f - e.mucosal_barrier_01) * 2.0f * acid_aggr, 0.0f, 1.0f);

  // 3. Gastric fundus gas & TLESR eructation (belching) reflex
  e.gastric_gas_ml = exp_approach(e.gastric_gas_ml, 45.0f, dt_s, 2400.0f);
  if (e.gastric_gas_ml > 130.0f) {
    e.eructation_trigger = true;
    ++e.eructation_count;
    e.gastric_gas_ml = 48.0f + 0.30f * (e.gastric_gas_ml - 48.0f);
  }

  // 4. Motion-sickness / toxin nausea -> prodromal hypersalivation -> protective emesis reflex
  const float nausea_drive = clampf(0.98f * motion_conflict_01 + 1.05f * gastric_toxin_pool_01_, 0.0f, 1.0f);
  const float tau_nausea = (nausea_drive > e.nausea_01)
                               ? (gastric_toxin_pool_01_ > 0.30f ? 75.0f : 180.0f)
                               : 360.0f;
  e.nausea_01 = clampf(exp_approach(e.nausea_01, nausea_drive, dt_s, tau_nausea), 0.0f, 1.0f);

  e.nausea_saliva_boost = 3.5f * smoothstepf(0.22f, 0.85f, e.nausea_01);
  e.effective_saliva_ml_min = 0.40f * (1.0f + e.nausea_saliva_boost);

  emesis_refractory_s_ = std::max(0.0f, emesis_refractory_s_ - dt_s);
  if (e.nausea_01 >= 0.85f && emesis_refractory_s_ <= 0.0f) {
    e.emesis_trigger = true;
    ++e.emesis_count;
    const float eject_frac = 0.80f;
    const float evacuable_ml = std::max(state_.metabolic.stomach_food_ml, 35.0f);
    e.last_emesis_ejected_ml = evacuable_ml * eject_frac;
    state_.metabolic.stomach_food_ml *= (1.0f - eject_frac);
    state_.metabolic.stomach_carb_g *= (1.0f - eject_frac);
    gastric_toxin_pool_01_ *= 0.25f;
    e.nausea_01 = std::max(0.25f, e.nausea_01 - 0.30f);
    emesis_refractory_s_ = 120.0f;
  }
}

void ExtendedSelfRegulationEngine::step_dermal_substep(
    float dt_s,
    const ExtendedSelfRegulationInput& in) noexcept {
  auto& d = state_.dermal;
  if (dt_s <= 0.0f) {
    return;
  }

  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);

  // 1. Self-limiting UV melanogenesis (immediate pigment darkening + delayed tanning)
  d.effective_melanin_01 = clampf(config_.baseline_melanin_01 + d.melanin_tan_gain_01, 0.01f, 0.65f);
  d.dermal_uv_penetration_01 = clampf(1.0f / (1.0f + 5.5f * d.effective_melanin_01), 0.15f, 1.0f);

  const float uv_eff = clampf(in.uv_index, 0.0f, 15.0f) / clampf(in.sunscreen_spf, 1.0f, 100.0f);
  const float dermal_uv = uv_eff * d.dermal_uv_penetration_01;

  const float target_ipd = clampf(dermal_uv / 8.0f, 0.0f, 0.65f);
  const float tau_ipd = (target_ipd > d.immediate_pigment_darkening_01) ? 1800.0f : 21600.0f;
  d.immediate_pigment_darkening_01 = exp_approach(d.immediate_pigment_darkening_01, target_ipd, dt_s, tau_ipd);

  const float melanocyte_target = clampf(dermal_uv / 4.5f, 0.0f, 1.4f);
  const float tau_mel_sig = (melanocyte_target > uv_melanocyte_signal_01_) ? (3.0f * 3600.0f) : (36.0f * 3600.0f);
  uv_melanocyte_signal_01_ = exp_approach(uv_melanocyte_signal_01_, melanocyte_target, dt_s, tau_mel_sig);

  const float max_tan = clampf(0.14f + 0.45f * config_.baseline_melanin_01, 0.14f, 0.32f);
  const float target_tan = clampf(max_tan * uv_melanocyte_signal_01_, 0.0f, max_tan);
  const float tau_tan = (target_tan > d.melanin_tan_gain_01) ? (3.5f * 86400.0f) : (28.0f * 86400.0f);
  d.melanin_tan_gain_01 = exp_approach(d.melanin_tan_gain_01, target_tan, dt_s, tau_tan);
  d.effective_melanin_01 = clampf(config_.baseline_melanin_01 + d.melanin_tan_gain_01, 0.01f, 0.65f);
  d.dermal_uv_penetration_01 = clampf(1.0f / (1.0f + 5.5f * d.effective_melanin_01), 0.15f, 1.0f);

  const float acute_uv_target = clampf((dermal_uv - 2.2f) / 6.5f, 0.0f, 1.0f);
  uv_acute_dose_ = exp_approach(
      uv_acute_dose_, acute_uv_target, dt_s, (acute_uv_target > uv_acute_dose_) ? 3600.0f : (18.0f * 3600.0f));
  d.uv_erythema_sunburn_01 = clampf(uv_acute_dose_, 0.0f, 1.0f);

  // 2. Repeated palmar & plantar friction -> hyperkeratotic callus thickening & blister protection
  const float palm_f = clampf(in.palm_friction_01, 0.0f, 1.0f);
  const float sole_f = clampf(in.sole_friction_01, 0.0f, 1.0f);
  const float target_palm = 0.45f + 1.65f * palm_f;
  const float target_sole = 0.85f + 2.15f * sole_f;
  const float tau_palm = (target_palm > d.palm_callus_mm) ? (10.0f * 86400.0f) : (28.0f * 86400.0f);
  const float tau_sole = (target_sole > d.sole_callus_mm) ? (10.0f * 86400.0f) : (28.0f * 86400.0f);
  d.palm_callus_mm = exp_approach(d.palm_callus_mm, target_palm, dt_s, tau_palm);
  d.sole_callus_mm = exp_approach(d.sole_callus_mm, target_sole, dt_s, tau_sole);

  d.palm_blister_risk_01 = clampf(
      palm_f / (1.0f + 1.85f * std::max(0.0f, d.palm_callus_mm - 0.45f)), 0.0f, 1.0f);
  d.sole_blister_risk_01 = clampf(
      sole_f / (1.0f + 1.50f * std::max(0.0f, d.sole_callus_mm - 0.85f)), 0.0f, 1.0f);

  // 3. Epidermal ceramide / lipid barrier repair & TEWL (topical SPF emulsion mildly buffers dry-air TEWL)
  const float rh = clampf(in.ambient_humidity_01, 0.05f, 1.0f);
  const float spf_emollient = smoothstepf(10.0f, 50.0f, clampf(in.sunscreen_spf, 1.0f, 100.0f));
  const float dry_stress = clampf((0.35f - rh) / 0.30f, 0.0f, 1.0f) * (1.0f - 0.28f * spf_emollient);
  const float soap = clampf(in.soap_strip_01, 0.0f, 1.0f);
  const float strip_rate = (0.35f * soap + 0.08f * dry_stress) / 3600.0f;

  d.ceramide_synthesis_drive_01 = clampf((0.94f - d.lipid_barrier_01) * 2.4f, 0.04f, 1.0f);
  const float repair_rate = (0.14f * d.ceramide_synthesis_drive_01 * (1.0f - 0.30f * age_u)) / 3600.0f;
  const float total_rate = std::max(1e-8f, repair_rate + strip_rate);
  const float barrier_eq = clampf((0.95f * repair_rate) / total_rate, 0.25f, 0.96f);
  d.lipid_barrier_01 = exp_approach(d.lipid_barrier_01, barrier_eq, dt_s, 1.0f / total_rate);
  d.tewl_g_m2_h = clampf((5.5f + 18.0f * (1.0f - d.lipid_barrier_01) + 4.5f * dry_stress) * (1.0f - 0.14f * spf_emollient), 4.0f, 32.0f);
}

void ExtendedSelfRegulationEngine::step_msk_calcium_substep(
    float dt_s,
    const ExtendedSelfRegulationInput& in) noexcept {
  auto& mk = state_.msk_calcium;
  if (dt_s <= 0.0f) {
    return;
  }

  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);
  const float anabolic_age = 1.0f - 0.32f * age_u;

  // 1. Wolff's Law muscle hypertrophy & bone mineral density adaptation vs bedrest disuse
  const float eff_res = in.bedrest_or_unloading
                            ? 0.0f
                            : clampf(in.resistance_load_01 + 0.06f * std::max(0.0f, in.metabolic_met - 3.0f), 0.0f, 1.2f);
  const float eff_bone = in.bedrest_or_unloading
                             ? 0.0f
                             : clampf(in.skeletal_impact_load_01 + 0.55f * in.resistance_load_01, 0.0f, 1.2f);

  float target_muscle = 0.0f;
  float tau_muscle = 60.0f * 86400.0f;
  if (in.bedrest_or_unloading) {
    target_muscle = -0.28f;
    tau_muscle = 28.0f * 86400.0f;
  } else if (eff_res > 0.30f) {
    target_muscle = clampf(0.28f * (eff_res - 0.20f) * anabolic_age, 0.0f, 0.35f);
    tau_muscle = 45.0f * 86400.0f;
  }
  mk.muscle_mass_gain_01 = exp_approach(mk.muscle_mass_gain_01, target_muscle, dt_s, tau_muscle);
  mk.effective_muscle_mass_index =
      clampf(config_.baseline_muscle_mass_index * (1.0f + mk.muscle_mass_gain_01), 3.0f, 18.0f);

  const float meno_resorp = state_.endocrine_cycle.is_postmenopausal ? 0.04f : 0.0f;
  float target_bmd = -meno_resorp;
  float tau_bmd = 150.0f * 86400.0f;
  if (in.bedrest_or_unloading) {
    target_bmd = -0.18f - meno_resorp;
    tau_bmd = 90.0f * 86400.0f;
  } else if (eff_bone > 0.30f) {
    target_bmd = clampf(0.18f * (eff_bone - 0.20f) * anabolic_age, 0.0f, 0.25f);
    tau_bmd = 110.0f * 86400.0f;
  }
  mk.bmd_adapt_01 = exp_approach(mk.bmd_adapt_01, target_bmd, dt_s, tau_bmd);

  const float target_ob = clampf(0.45f + 0.45f * eff_bone - (in.bedrest_or_unloading ? 0.25f : 0.0f), 0.10f, 0.98f);
  const float target_oc = clampf(
      0.45f + (in.bedrest_or_unloading ? 0.35f : 0.0f) + 2.0f * meno_resorp - 0.18f * eff_bone,
      0.15f,
      0.98f);
  mk.osteoblast_activity_01 = exp_approach(mk.osteoblast_activity_01, target_ob, dt_s, 14400.0f);
  mk.osteoclast_activity_01 = exp_approach(mk.osteoclast_activity_01, target_oc, dt_s, 14400.0f);

  // 2. Closed-loop PTH / Calcitonin serum calcium regulation (~2.35 mmol/L, strictly [2.15, 2.55])
  const float base_pth = 34.0f + 12.0f * age_u;
  const float ca_err = 2.35f - mk.serum_calcium_mmol_l;
  const float target_pth = clampf(
      base_pth + 420.0f * std::max(0.0f, ca_err) - 120.0f * std::max(0.0f, -ca_err),
      10.0f,
      160.0f);
  const float target_ct = clampf(
      5.0f + 180.0f * std::max(0.0f, -ca_err) - 15.0f * std::max(0.0f, ca_err),
      1.5f,
      55.0f);
  mk.pth_pg_ml = exp_approach(mk.pth_pg_ml, target_pth, dt_s, 420.0f);
  mk.calcitonin_pg_ml = exp_approach(mk.calcitonin_pg_ml, target_ct, dt_s, 480.0f);

  const float diet_bias = 0.03f * (clampf(in.dietary_calcium_intake_01, 0.0f, 1.5f) - 0.70f);
  const float ca_eq = clampf(
      2.35f + diet_bias + 0.0020f * (mk.pth_pg_ml - base_pth) - 0.0040f * (mk.calcitonin_pg_ml - 5.0f),
      2.15f,
      2.55f);
  mk.serum_calcium_mmol_l = clampf(
      exp_approach(mk.serum_calcium_mmol_l, ca_eq, dt_s, 1800.0f),
      2.15f,
      2.55f);
  mk.ionized_calcium_mmol_l = 0.50f * mk.serum_calcium_mmol_l;
}

void ExtendedSelfRegulationEngine::step_endocrine_cycle(
    float dt_s,
    float day_override,
    float stress_01) noexcept {
  auto& ec = state_.endocrine_cycle;
  const float age = config_.age_years;
  const bool female_cycling = (config_.sex == BiologicalSex::Female) && config_.enable_endocrine_cycle;

  if (!female_cycling) {
    ec = EndocrineCycleState{};
    ec.cycle_day = 0.0f;
    ec.fsh_01 = 0.14f;
    ec.lh_01 = 0.12f;
    ec.estradiol_01 = 0.10f;
    ec.progesterone_01 = 0.02f;
    ec.fsh_iu_l = 4.6f;
    ec.lh_iu_l = 4.8f;
    ec.estradiol_pg_ml = 26.0f;
    ec.progesterone_ng_ml = 0.35f;
    return;
  }

  if (day_override >= 0.0f) {
    ec.cycle_day = wrap_cycle_day(day_override);
  } else if (dt_s > 0.0f) {
    ec.cycle_day = wrap_cycle_day(ec.cycle_day + dt_s / 86400.0f);
  }

  // Smooth adult menopausal transition centered at age 51.0y (Burger et al. 2002)
  const float meno = 1.0f / (1.0f + std::exp(-(age - 51.0f) / 2.2f));
  ec.is_postmenopausal = (age > 51.0f);
  ec.cycle_active = !ec.is_postmenopausal;

  const float stress_sup = 1.0f - 0.22f * std::max(0.0f, stress_01 - 0.15f);
  const float amp = (1.0f - meno) * stress_sup;
  const float d = ec.cycle_day;

  const float ovul_lh = gaussianf(d, 14.0f, 0.85f);
  const float fsh_early = gaussianf(d, 3.5f, 2.4f);
  const float fsh_ovul = gaussianf(d, 14.0f, 1.05f);
  const float e2_pre = gaussianf(d, 13.2f, 1.9f);
  const float e2_lut = gaussianf(d, 21.0f, 3.2f);
  const float p4_lut = gaussianf(d, 21.0f, 3.0f) * smoothstepf(13.5f, 16.0f, d);
  const float pms_win = gaussianf(d, 25.5f, 2.2f);

  ec.lh_01 = clampf((0.10f + 0.88f * ovul_lh) * amp + 0.56f * meno, 0.0f, 1.0f);
  ec.fsh_01 = clampf((0.18f + 0.16f * fsh_early + 0.36f * fsh_ovul) * (1.0f - meno) + 0.92f * meno, 0.0f, 1.0f);
  ec.estradiol_01 = clampf((0.14f + 0.82f * e2_pre + 0.42f * e2_lut) * amp + 0.05f * meno, 0.0f, 1.0f);
  ec.progesterone_01 = clampf((0.03f + 0.94f * p4_lut) * amp + 0.02f * meno, 0.0f, 1.0f);

  ec.lh_iu_l = (5.0f + 42.0f * ovul_lh) * amp + 32.0f * meno;
  ec.fsh_iu_l = (5.0f + 4.5f * fsh_early + 11.0f * fsh_ovul) * (1.0f - meno) + 68.0f * meno;
  ec.estradiol_pg_ml = 12.0f + 270.0f * ec.estradiol_01;
  ec.progesterone_ng_ml = 0.30f + 16.5f * ec.progesterone_01;

  // Luteal progesterone thermogenic shift (+0.35 deg C peak around Days 19-23)
  const float p4_luteal_norm = clampf((ec.progesterone_01 - 0.03f) / 0.94f, 0.0f, 1.0f);
  ec.basal_body_temp_shift_c = 0.35f * p4_luteal_norm * (1.0f - meno);

  ec.premenstrual_fluid_retention_01 = clampf(0.45f * pms_win * amp, 0.0f, 1.0f);
  ec.premenstrual_sebum_boost_01 = clampf(0.35f * (0.55f * p4_lut + 0.70f * pms_win) * amp, 0.0f, 1.0f);

  if (ec.is_postmenopausal) {
    ec.phase = EndocrineCyclePhase::Postmenopausal;
  } else if (d < 5.5f) {
    ec.phase = EndocrineCyclePhase::EarlyFollicular;
  } else if (d < 12.5f) {
    ec.phase = EndocrineCyclePhase::LateFollicular;
  } else if (d < 15.5f) {
    ec.phase = EndocrineCyclePhase::Ovulatory;
  } else {
    ec.phase = EndocrineCyclePhase::Luteal;
  }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  ec.reproductive_outputs_enabled = !ec.is_postmenopausal;
  const float spin_peak = gaussianf(d, 13.5f, 1.35f) * (1.0f - 0.85f * p4_luteal_norm);
  ec.ovulatory_cervical_spinnbarkeit_boost_01 = clampf(0.95f * spin_peak * amp, 0.0f, 1.0f);
  if (!ec.is_postmenopausal && d < 5.5f) {
    ec.menstrual_flow_rate_ml_day = clampf(19.0f * gaussianf(d, 2.0f, 1.25f) * (1.0f - meno), 0.0f, 35.0f);
  } else {
    ec.menstrual_flow_rate_ml_day = 0.0f;
  }
#else
  ec.reproductive_outputs_enabled = false;
#endif
}

void ExtendedSelfRegulationEngine::step_micro_behavior(
    float dt_s,
    const ExtendedSelfRegulationInput& in) noexcept {
  auto& mb = state_.micro_behavior;
  const float age_u = clampf((config_.age_years - kMinAdultAge) / (kMaxAdultAge - kMinAdultAge), 0.0f, 1.0f);
  const float hyd = clampf(in.hydration_01, 0.0f, 1.0f);
  const ConsciousHygieneComfortDrives comfort = evaluate_hygiene_comfort_drives(state_, in, age_u);

  if (dt_s > 0.0f) {
    mb.active_behavior_timer_s = std::max(0.0f, mb.active_behavior_timer_s - dt_s);
    for (float& cd : behavior_cooldown_s_) cd = std::max(0.0f, cd - dt_s);
  }

  auto fire_behavior = [&](MicroBehaviorKind kind, float intensity, float duration_s, float cooldown_s) {
    const auto idx = static_cast<size_t>(kind);
    if (idx >= kMicroBehaviorKindCount) return;
    mb.triggered_this_step[idx] = true;
    ++mb.trigger_counts[idx];
    behavior_cooldown_s_[idx] = cooldown_s;
    mb.active_behavior = kind;
    mb.active_behavior_intensity_01 = clampf(intensity, 0.0f, 1.0f);
    mb.active_behavior_timer_s = duration_s;
  };

  // 1. Update dynamic internal hygiene, moisture & somatic tension accumulators
  const float rh = clampf(in.ambient_humidity_01, 0.05f, 1.0f);
  if (in.lip_moisture_override_01 >= 0.0f) {
    mb.lip_moisture_01 = clampf(in.lip_moisture_override_01, 0.0f, 1.0f);
  } else if (dt_s > 0.0f) {
    const float dry_eq = clampf(0.18f + 0.56f * rh + 0.14f * hyd, 0.12f, 0.88f);
    mb.lip_moisture_01 = exp_approach(mb.lip_moisture_01, dry_eq, dt_s, 2400.0f / comfort.lip_dry_rate_mult);
  }

  if (in.forehead_sweat_override_01 >= 0.0f) {
    mb.forehead_sweat_accum_01 = clampf(in.forehead_sweat_override_01, 0.0f, 1.0f);
  } else if (dt_s > 0.0f) {
    const float ex_sweat = clampf((in.metabolic_met - 4.0f) / 9.0f, 0.0f, 1.0f);
    const float stress_sweat = 0.25f * smoothstepf(0.55f, 0.95f, clampf(in.chronic_stress_01, 0.0f, 1.0f));
    const float sweat_target = comfort.active_wash_cleansing
        ? 0.0f : clampf(std::max({state_.immune.fever_breaking_sweat_01, ex_sweat, stress_sweat}), 0.0f, 1.0f);
    const float tau_sw = comfort.active_wash_cleansing ? 15.0f : ((sweat_target > mb.forehead_sweat_accum_01) ? 90.0f : 300.0f);
    mb.forehead_sweat_accum_01 = exp_approach(mb.forehead_sweat_accum_01, sweat_target, dt_s, tau_sw);
  }

  const float neck_load = std::max(clampf(in.static_neck_load_01, 0.0f, 1.0f), comfort.neck_cold_stiff_boost_01);
  if (dt_s > 0.0f) {
    mb.neck_tension_accum_01 = exp_approach(
        mb.neck_tension_accum_01, neck_load, dt_s, (neck_load > mb.neck_tension_accum_01) ? 25.0f : 120.0f);
  }
  const float effective_neck = std::max(neck_load, mb.neck_tension_accum_01);

  // 2. Startle flinch & rapid prefrontal CognitiveReappraisal calming (startle + social blush)
  const float sound = clampf(in.sound_db, 0.0f, 145.0f);
  const bool acoustic_startle = ((sound - prev_sound_db_) > 32.0f) && (sound > 88.0f);
  const float startle_cue = std::max(
      clampf(in.startle_impulse_01, 0.0f, 1.0f),
      acoustic_startle ? clampf((sound - 80.0f) / 35.0f, 0.55f, 1.0f) : 0.0f);

  const bool flinch_locked_initial =
      (mb.active_behavior == MicroBehaviorKind::StartleFlinch) && (mb.active_behavior_timer_s > 0.0f);
  if (startle_cue > 0.45f) {
    mb.startle_arousal_01 = std::max(mb.startle_arousal_01, startle_cue);
    if (behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::StartleFlinch)] <= 0.0f) {
      fire_behavior(MicroBehaviorKind::StartleFlinch, startle_cue, 0.65f, 3.0f);
    }
    mb.cognitive_reappraisal_01 = exp_approach(mb.cognitive_reappraisal_01, 0.15f, dt_s, 0.5f);
  } else if (dt_s > 0.0f) {
    if (mb.startle_arousal_01 > 0.12f) {
      mb.cognitive_reappraisal_01 = exp_approach(mb.cognitive_reappraisal_01, 0.90f, dt_s, 1.2f);
      if (!flinch_locked_initial &&
          behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::CognitiveReappraisal)] <= 0.0f) {
        fire_behavior(MicroBehaviorKind::CognitiveReappraisal, mb.cognitive_reappraisal_01, 2.5f, 6.0f);
      }
      mb.startle_arousal_01 = exp_approach(mb.startle_arousal_01, 0.0f, dt_s, 4.2f / (0.4f + mb.cognitive_reappraisal_01));
    } else {
      mb.startle_arousal_01 = exp_approach(mb.startle_arousal_01, 0.0f, dt_s, 3.0f);
      mb.cognitive_reappraisal_01 = exp_approach(mb.cognitive_reappraisal_01, 0.0f, dt_s, 4.0f);
    }
  }

  // 3. Social / emotional embarrassment -> SocialFacialBlush + prefrontal composure recovery
  const float emb_cue = clampf(in.social_embarrassment_01, 0.0f, 1.0f);
  if (dt_s > 0.0f) {
    const float blush_decay_tau = 20.0f / (1.0f + 0.35f * mb.cognitive_reappraisal_01);
    mb.social_blush_01 = exp_approach(mb.social_blush_01, emb_cue, dt_s, (emb_cue > mb.social_blush_01) ? 2.0f : blush_decay_tau);
  } else if (emb_cue > mb.social_blush_01) {
    mb.social_blush_01 = emb_cue;
  }
  if (emb_cue > 0.35f &&
      behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::SocialFacialBlush)] <= 0.0f) {
    fire_behavior(MicroBehaviorKind::SocialFacialBlush, std::max(emb_cue, mb.social_blush_01), 3.0f, 10.0f);
  }

  mb.emotional_composure_01 = clampf(1.0f - std::max(mb.startle_arousal_01, 0.85f * mb.social_blush_01), 0.0f, 1.0f);

  // 4. Conscious grooming, hygiene, somatic comfort & restlessness behaviors (priority ordered)
  const float eff_strap = std::max(clampf(in.slipped_strap_01, 0.0f, 1.0f), comfort.garment_intimate_cue_01);
  const float eff_hair = clampf(in.stray_hair_face_01 + ((in.stray_hair_face_01 > 0.15f) ? comfort.hair_sweat_adhere_01 : 0.0f), 0.0f, 1.0f);
  const float eff_eye = std::max(clampf(in.eye_fatigue_01, 0.0f, 1.0f), comfort.ocular_dryness_boost_01);
  const float eff_restless = std::max(clampf(in.boredom_or_urge_01, 0.0f, 1.0f), comfort.pruritus_restlessness_01);
  const float eff_hand_neck = std::max(effective_neck, comfort.hand_nail_groom_cue_01);
  const bool flinch_locked = (mb.active_behavior == MicroBehaviorKind::StartleFlinch) && (mb.active_behavior_timer_s > 0.0f);

  if (!flinch_locked) {
    if (mb.forehead_sweat_accum_01 > 0.45f &&
        behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::WipeForeheadSweat)] <= 0.0f) {
      fire_behavior(MicroBehaviorKind::WipeForeheadSweat, mb.forehead_sweat_accum_01, 1.8f, 12.0f);
      if (in.forehead_sweat_override_01 < 0.0f) mb.forehead_sweat_accum_01 *= 0.20f;
    } else if (eff_strap > 0.45f &&
               behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::AdjustGarmentStrap)] <= 0.0f) {
      fire_behavior(MicroBehaviorKind::AdjustGarmentStrap, eff_strap, 1.5f, 10.0f);
    } else if (eff_hair > 0.45f &&
               behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::TuckHairBehindEar)] <= 0.0f) {
      fire_behavior(MicroBehaviorKind::TuckHairBehindEar, eff_hair, 1.6f, 10.0f);
    } else if (mb.lip_moisture_01 < 0.35f &&
               behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::LipLickMoisten)] <= 0.0f) {
      const float dryness = clampf((0.35f - mb.lip_moisture_01) / 0.35f, 0.25f, 1.0f);
      fire_behavior(MicroBehaviorKind::LipLickMoisten, dryness, 1.4f, 8.0f);
      if (in.lip_moisture_override_01 < 0.0f) {
        mb.lip_moisture_01 = std::min(0.82f, mb.lip_moisture_01 + 0.26f + 0.16f * hyd);
      }
    } else if (eff_eye > 0.55f &&
               behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::RubTiredEyes)] <= 0.0f) {
      fire_behavior(MicroBehaviorKind::RubTiredEyes, eff_eye, 2.2f, 18.0f);
      mb.emotional_composure_01 = clampf(mb.emotional_composure_01 + 0.03f, 0.0f, 1.0f);
    } else if (eff_hand_neck > 0.55f) {
      const bool can_roll = behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::RollNeckAndShoulders)] <= 0.0f;
      const bool can_crack = behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::CrackKnuckles)] <= 0.0f;
      const bool prefer_hand = (comfort.hand_nail_groom_cue_01 > effective_neck + 0.10f);
      if (!prefer_hand && knuckle_crack_toggle_ < 0.5f && can_roll) {
        fire_behavior(MicroBehaviorKind::RollNeckAndShoulders, eff_hand_neck, 2.8f, 20.0f);
        mb.neck_tension_accum_01 *= 0.45f;
        if (dt_s <= 60.0f) state_.acid_base.doms_01 *= 0.985f;  // Mild acute myofascial stretch relief
        state_.vestibular.ear_fullness_01 *= 0.85f;  // Jaw/neck stretch eases mild Eustachian tension
        knuckle_crack_toggle_ = 1.0f;
      } else if (can_crack) {
        fire_behavior(MicroBehaviorKind::CrackKnuckles, eff_hand_neck, 1.8f, 25.0f);
        mb.neck_tension_accum_01 *= 0.65f;
        knuckle_crack_toggle_ = 0.0f;
      }
    } else if (eff_restless > 0.50f &&
               behavior_cooldown_s_[static_cast<size_t>(MicroBehaviorKind::FidgetFootTap)] <= 0.0f) {
      fire_behavior(MicroBehaviorKind::FidgetFootTap, eff_restless, 3.0f, 6.0f);
    }
  }

  // Update foot-tap rhythm (calmer pacing in elderly 90y adults) and idle fallback
  const float age_tempo_scale = 1.0f - 0.18f * age_u;
  mb.fidget_tempo_hz = (eff_restless > 0.50f) ? ((2.2f + 1.3f * eff_restless) * age_tempo_scale) : 0.0f;

  if (mb.active_behavior_timer_s <= 0.0f) {
    if (mb.startle_arousal_01 > 0.15f && mb.cognitive_reappraisal_01 > 0.25f) {
      mb.active_behavior = MicroBehaviorKind::CognitiveReappraisal;
      mb.active_behavior_intensity_01 = mb.cognitive_reappraisal_01;
    } else if (mb.social_blush_01 > 0.25f) {
      mb.active_behavior = MicroBehaviorKind::SocialFacialBlush;
      mb.active_behavior_intensity_01 = mb.social_blush_01;
    } else if (eff_restless > 0.50f) {
      mb.active_behavior = MicroBehaviorKind::FidgetFootTap;
      mb.active_behavior_intensity_01 = eff_restless;
    } else {
      mb.active_behavior = MicroBehaviorKind::None;
      mb.active_behavior_intensity_01 = 0.0f;
    }
  }
}

}  // namespace bs::physiology
