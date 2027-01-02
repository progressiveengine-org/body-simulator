// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/human_self_regulation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

inline float clampf(float v, float lo, float hi) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}

inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline float exp_approach(float cur, float target, float dt_s, float tau_rise, float tau_decay) noexcept {
  if (dt_s <= 0.0f) return cur;
  const float tau = (target >= cur) ? std::max(0.05f, tau_rise) : std::max(0.05f, tau_decay);
  return cur + (target - cur) * (1.0f - std::exp(-dt_s / tau));
}

inline float wrap_hours_24(float h) noexcept {
  if (!std::isfinite(h)) return 10.0f;
  float r = std::fmod(h, 24.0f);
  return (r < 0.0f) ? (r + 24.0f) : r;
}

inline float wrap_hour_delta(float h, float ref_h) noexcept {
  float d = wrap_hours_24(h) - wrap_hours_24(ref_h);
  if (d > 12.0f) d -= 24.0f;
  if (d < -12.0f) d += 24.0f;
  return d;
}

inline float sat_vapor_pressure_kpa(float temp_c) noexcept {
  const float tc = clampf(temp_c, -40.0f, 60.0f);
  return 0.61078f * std::exp((17.27f * tc) / (tc + 237.3f));
}

inline float estimate_mass_from_genome(const BodyGenome& g) noexcept {
  const float h = clampf(static_cast<float>(g.height_m), 1.30f, 2.20f);
  const float fat = clampf(static_cast<float>(g.metabolic.body_fat_fraction), 0.04f, 0.60f);
  const float base_bmi = (g.sex == BiologicalSex::Male) ? 23.0f : 21.0f;
  const float fat_adj = (g.sex == BiologicalSex::Male) ? (fat - 0.16f) * 26.0f : (fat - 0.22f) * 24.0f;
  return clampf(clampf(base_bmi + fat_adj, 16.0f, 44.0f) * h * h, 38.0f, 180.0f);
}

inline PostureMode map_pose_preset(PosePreset preset) noexcept {
  switch (preset) {
    case PosePreset::Standing: return PostureMode::Standing;
    case PosePreset::Sitting: return PostureMode::Sitting;
    case PosePreset::LyingSupine:
    case PosePreset::Lithotomy: return PostureMode::LyingSupine;
    case PosePreset::LyingProne: return PostureMode::LyingProne;
    case PosePreset::MicrogravityNeutral:
    case PosePreset::CustomDynamic: return PostureMode::Standing;
  }
  return PostureMode::Standing;
}

inline float target_venous_pool_ml(PostureMode posture, float height_m, float vasodil_01) noexcept {
  const float h_scale = clampf(height_m / 1.74f, 0.80f, 1.25f);
  switch (posture) {
    case PostureMode::Standing: return 520.0f * h_scale * (1.0f + 0.14f * clamp01(vasodil_01));
    case PostureMode::Sitting: return 215.0f * h_scale * (1.0f + 0.10f * clamp01(vasodil_01));
    case PostureMode::LyingSupine:
    case PostureMode::LyingProne:
    case PostureMode::Sleeping: return 0.0f;
  }
  return 520.0f * h_scale;
}

/// Conscious voluntary behavioral override coupling for thermoregulation & microclimate.
struct ConsciousThermalProfile {
  float overdressed_01 = 0.0f;        // Warm room/exertion with heavy clothing -> shed-layer / window urge
  float underdressed_01 = 0.0f;       // Cold room/draft with light clothing -> add-layer / close-window urge
  float facial_splash_w_c = 0.0f;     // Conductive cooling (W/C) from conscious cold-water face splash
  float warm_shower_relax_01 = 0.0f;  // Thermal myofascial & sympathetic calming during warm water contact
  float moisture_trap_scale = 1.0f;   // Reduced vapor permeability when heavily clothed during sweating
  float shade_sleep_vasodil = 0.0f;   // Evening dim-light distal sleep-onset vasodilation cue
  float age_thermo_sens = 1.0f;       // Adult age-modulated cutaneous thermosensory acuity (blunted at 90y)
};

[[nodiscard]] inline ConsciousThermalProfile evaluate_conscious_thermal_profile(
    float ambient_c, float air_speed, float clo, float base_met, float bsa_m2,
    bool water_contact_active, float water_temp_c, float water_cov,
    bool cold_water_on_face, float face_water_temp_c,
    float lux, float tod_hours, bool sleeping, float age_01) noexcept {
  ConsciousThermalProfile p{};
  p.age_thermo_sens = lerpf(1.0f, 0.78f, age_01);

  // Clothing mismatch drives proactive conscious layer adjustment & window/ventilation urges.
  const float warm_load = smoothstep01(23.5f, 34.0f, ambient_c) + 0.55f * clamp01((base_met - 2.0f) / 6.0f);
  p.overdressed_01 = clamp01(warm_load * smoothstep01(0.30f, 1.35f, clo));
  const float draft_chill = smoothstep01(19.5f, 8.0f, ambient_c) * (1.0f + 0.40f * smoothstep01(0.35f, 2.5f, air_speed));
  p.underdressed_01 = clamp01(draft_chill * (1.0f - smoothstep01(0.45f, 1.75f, clo)));

  // Conscious cold-water facial splash cools trigeminal skin (~4% BSA) and eases heat discomfort.
  if (cold_water_on_face) {
    const float face_cool_drive = clamp01((28.0f - clampf(face_water_temp_c, 1.0f, 38.0f)) / 18.0f);
    p.facial_splash_w_c = 0.042f * bsa_m2 * 185.0f * face_cool_drive;
  }

  // Deliberate warm shower/immersion (35.5..43.0 C) relaxes cold defense, muscle tension & stress.
  if (water_contact_active && water_temp_c >= 35.5f && water_temp_c <= 43.5f) {
    const float warmth = smoothstep01(35.5f, 39.0f, water_temp_c) * (1.0f - 0.35f * smoothstep01(41.5f, 43.5f, water_temp_c));
    p.warm_shower_relax_01 = clamp01(warmth * clamp01(water_cov / 0.45f));
  }

  // Heavy winter clothing traps vapor during exertion, lowering evaporative permeation slightly.
  p.moisture_trap_scale = clampf(1.0f - 0.14f * p.overdressed_01, 0.84f, 1.0f);

  // Conscious evening light dimming / curtain shading (20:00..04:30, <= 40 lux) aids distal thermal wind-down.
  const bool evening_window = (tod_hours >= 20.0f || tod_hours <= 4.5f);
  if (evening_window && !sleeping) {
    p.shade_sleep_vasodil = (1.0f - smoothstep01(10.0f, 120.0f, lux)) * smoothstep01(18.0f, 25.0f, ambient_c);
  }
  return p;
}

/// Conscious respiratory override, arterial pH proxy & phase-locked vagal RSA coupling.
struct ConsciousBreathingProfile {
  float arterial_ph_proxy = 7.40f;      // Henderson-Hasselbalch CO2 + exertion lactate proxy
  float acidemic_vent_override = 0.0f;  // Safety chemoreflex boost preventing exertion hypoventilation
  float rsa_vagal_gain = 1.0f;          // Phase-locked prolonged-exhale RSA vagal resonance multiplier
  float apnea_o2_conserve = 1.0f;       // Diving-reflex peripheral vasoconstriction O2 sparing factor
  float stress_sigh_accel = 1.0f;       // Faster alveolar sigh reset under shallow stressed breathing
};

[[nodiscard]] inline ConsciousBreathingProfile evaluate_conscious_breathing_profile(
    float paco2_mmhg, float base_met, float paced_phase_01, bool paced_active,
    float diving_state, float psych_stress, float pain_01, float stationary_s) noexcept {
  ConsciousBreathingProfile bp{};
  const float exert_acid = 0.018f * std::max(0.0f, base_met - 5.5f);
  bp.arterial_ph_proxy = clampf(7.40f - 0.0082f * (paco2_mmhg - 40.0f) - exert_acid, 7.12f, 7.58f);
  bp.acidemic_vent_override = clamp01((7.34f - bp.arterial_ph_proxy) / 0.14f);

  // During 4-7-8 / box paced breathing, prolonged exhalation (phase > 0.58) peaks vagal RSA outflow.
  if (paced_active) {
    const float exhale_wave = smoothstep01(0.48f, 0.72f, paced_phase_01) * (1.0f - 0.35f * smoothstep01(0.92f, 1.0f, paced_phase_01));
    bp.rsa_vagal_gain = 0.96f + 0.12f * exhale_wave;
  }

  // Diving reflex bradycardia + peripheral vasoconstriction slows arterial O2 desaturation modestly.
  bp.apnea_o2_conserve = lerpf(1.0f, 0.84f, clamp01(diving_state));

  // Stress, pain, or prolonged static sitting shallow breathing triggers earlier alveolar sighs.
  const float shallow_load = clamp01(0.55f * psych_stress + 0.35f * pain_01 + 0.25f * smoothstep01(600.0f, 2400.0f, stationary_s));
  bp.stress_sigh_accel = 1.0f + 0.38f * shallow_load;
  return bp;
}

/// Evaluates conscious prefrontal itch-scratch control modulated by vagal calm vs sleep debt / stress.
[[nodiscard]] inline float evaluate_prefrontal_scratch_control(
    float raw_ctrl_01, float paced_vagal_01, float adenosine_01, float psych_stress_01) noexcept {
  const float vagal_boost = 0.12f * clamp01(paced_vagal_01);
  const float fatigue_erosion = 0.14f * smoothstep01(0.55f, 0.92f, adenosine_01) +
                                0.08f * smoothstep01(0.60f, 0.95f, psych_stress_01);
  // Preserve explicit near-zero/near-one test overrides while modulating realistic mid-range self-control.
  const float mid_weight = 1.0f - 0.65f * std::fabs(2.0f * clamp01(raw_ctrl_01) - 1.0f);
  return clamp01(raw_ctrl_01 + (vagal_boost - fatigue_erosion) * mid_weight);
}

/// Evaluates awake diuresis/bladder-stretch & satiety-hydration behavioral coupling.
[[nodiscard]] inline float evaluate_diuresis_restlessness_01(
    float urine_rate_ml_min, float gastric_water_ml, bool sleeping) noexcept {
  if (sleeping) return 0.0f;
  const float diuresis_surge = smoothstep01(3.2f, 7.2f, urine_rate_ml_min);
  const float bolus_fill = smoothstep01(350.0f, 1200.0f, gastric_water_ml);
  return clamp01(0.65f * diuresis_surge + 0.20f * bolus_fill);
}

}  // namespace

// --- Standalone Analytical Helpers ---

float evaluate_circadian_core_temp_offset_c(float hour_0_24) noexcept {
  const float th = kTwoPi * (wrap_hours_24(hour_0_24) / 24.0f);
  // Two-harmonic circadian rhythm: nadir -0.45 C near 04:00, peak +0.30 C near 18:00.
  const float h1 = -0.375f * std::cos(th - kTwoPi * (5.0f / 24.0f));
  const float h2 = -0.020f * std::cos(2.0f * (th - kTwoPi * (2.0f / 24.0f)));
  return clampf(-0.075f + h1 + h2, -0.46f, 0.32f);
}

float evaluate_severinghaus_spo2(float pao2_mmhg, float paco2_mmhg, float core_temp_c) noexcept {
  const float po2 = clampf(pao2_mmhg, 1.0f, 700.0f);
  const float pco2 = clampf(paco2_mmhg, 15.0f, 95.0f);
  const float tc = clampf(core_temp_c, 30.0f, 43.0f);
  const float p50_scale = clampf(1.0f + 0.025f * (tc - 37.0f) + 0.008f * (pco2 - 40.0f), 0.70f, 1.45f);
  const float p_eff = std::max(1.0f, po2 / p50_scale);
  const float denom = p_eff * p_eff * p_eff + 150.0f * p_eff;
  return clamp01(1.0f / (1.0f + 23400.0f / std::max(1.0f, denom)));
}

// --- HumanSelfRegulationEngine Lifecycle ---

HumanSelfRegulationEngine::HumanSelfRegulationEngine() noexcept {
  reset(0.65f, 10.0f, PostureMode::Standing);
}

void HumanSelfRegulationEngine::reset(
    float initial_hydration_01,
    float initial_time_of_day_hours,
    PostureMode initial_posture) noexcept {
  elapsed_s_ = 0.0f;
  mass_kg_ = 63.0f;
  height_m_ = 1.74f;
  age_years_ = 23.0f;
  is_male_ = false;

  thermo_sweat_state_ = 0.0f;
  thermo_shiver_state_ = 0.0f;
  thermo_pilo_state_ = 0.0f;
  thermo_vasodil_state_ = 0.0f;
  thermo_vasoconstr_state_ = 0.0f;

  sigh_timer_s_ = 0.0f;
  sigh_next_interval_s_ = 305.0f;
  sigh_active_rem_s_ = 0.0f;
  recovery_gasp_rem_s_ = 0.0f;
  paced_cycle_s_ = 0.0f;

  last_posture_ = initial_posture;
  time_since_posture_change_s_ = 120.0f;
  const float init_pool = target_venous_pool_ml(initial_posture, height_m_, 0.0f);
  venous_pool_comp_ml_ = init_pool;
  baro_hr_comp_bpm_ = 0.0f;
  baro_svr_comp_01_ = 0.0f;
  dizziness_state_ = 0.0f;
  diving_state_ = 0.0f;

  blink_active_rem_s_ = 0.0f;
  blink_refractory_s_ = 0.0f;
  time_since_last_blink_s_ = 0.0f;
  reflex_tear_drive_ = 0.0f;

  swallow_active_rem_s_ = 0.0f;
  nasal_irrit_accum_ = 0.0f;
  sneeze_phase_rem_s_ = 0.0f;
  sneeze_refractory_s_ = 0.0f;
  airway_irrit_accum_ = 0.0f;
  cough_active_rem_s_ = 0.0f;
  cough_refractory_s_ = 0.0f;

  ecf_ref_ml_ = 0.20f * mass_kg_ * 1000.0f;
  gastric_water_ml_ = 0.0f;
  oropharyngeal_relief_01_ = 0.0f;

  stance_shift_timer_s_ = 0.0f;
  stance_shift_interval_s_ = 26.0f;
  stance_target_lr_ = 0.62f;
  stance_current_lr_ = 0.0f;

  prev_pain_input_ = 0.0f;
  flinch_active_rem_s_ = 0.0f;
  flinch_cooldown_s_ = 0.0f;
  yawn_accum_ = 0.0f;
  yawn_active_rem_s_ = 0.0f;

  state_ = SelfRegulationSnapshot{};
  state_.evaluated_age_years = age_years_;
  state_.evaluated_sex = BiologicalSex::Female;

  const float h = wrap_hours_24(initial_time_of_day_hours);
  state_.sleep.time_of_day_hours = h;
  state_.sleep.circadian_core_temp_offset_c = evaluate_circadian_core_temp_offset_c(h);
  state_.sleep.is_sleeping = (initial_posture == PostureMode::Sleeping);
  state_.sleep.adenosine_sleep_pressure_01 = 0.14f;
  const float night_d = wrap_hour_delta(h, 3.0f);
  state_.sleep.melatonin_01 = clamp01(std::exp(-0.5f * (night_d / 2.6f) * (night_d / 2.6f)) * 0.15f);

  state_.thermo.core_setpoint_c = 36.85f + state_.sleep.circadian_core_temp_offset_c;
  state_.thermo.core_temp_c = state_.thermo.core_setpoint_c;
  state_.thermo.mean_skin_temp_c = 33.70f;

  state_.cardio.venous_pooling_ml = init_pool;
  state_.cardio.heart_rate_bpm = 62.0f + 9.5f * clamp01(init_pool / 520.0f);
  state_.cardio.map_setpoint_mmhg = 88.0f;
  state_.cardio.map_mmhg = 88.0f;

  set_hydration_level(initial_hydration_01);
}

void HumanSelfRegulationEngine::reset(const BodyGenome& genome, float initial_time_of_day_hours) noexcept {
  const float init_hyd = clamp01(static_cast<float>(genome.metabolic.hydration_fraction) * 0.65f);
  reset(init_hyd, initial_time_of_day_hours, map_pose_preset(genome.initial_pose));
  age_years_ = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  height_m_ = clampf(static_cast<float>(genome.height_m), 1.30f, 2.20f);
  is_male_ = (genome.sex == BiologicalSex::Male);
  mass_kg_ = estimate_mass_from_genome(genome);
  ecf_ref_ml_ = 0.20f * mass_kg_ * 1000.0f;

  state_.evaluated_age_years = age_years_;
  state_.evaluated_sex = genome.sex;
  const float init_pool = target_venous_pool_ml(last_posture_, height_m_, 0.0f);
  venous_pool_comp_ml_ = init_pool;
  state_.cardio.venous_pooling_ml = init_pool;
  state_.cardio.map_setpoint_mmhg = 88.0f + 0.16f * (age_years_ - 23.0f);
  state_.cardio.map_mmhg = state_.cardio.map_setpoint_mmhg;
  set_hydration_level(init_hyd);
}

void HumanSelfRegulationEngine::set_hydration_level(float hydration_01) noexcept {
  const float h = clamp01(hydration_01);
  const float scale = ecf_ref_ml_ / 12600.0f;
  ecf_water_delta_ml_ = (h >= 0.65f)
      ? (((h - 0.65f) / 0.35f) * 410.0f * scale)
      : (-((0.65f - h) / 0.65f) * 750.0f * scale);
  icf_water_delta_ml_ = ecf_water_delta_ml_ * 1.80f;
  sync_derived_osmolality_and_renal(clamp01((age_years_ - 18.0f) / 77.0f), 0.0f, 0.0f, true);
}

void HumanSelfRegulationEngine::ingest_water(float volume_ml) noexcept {
  if (!std::isfinite(volume_ml) || volume_ml <= 0.0f) return;
  const float v = clampf(volume_ml, 0.0f, 3000.0f);
  gastric_water_ml_ = clampf(gastric_water_ml_ + v, 0.0f, 3500.0f);
  state_.osmo.gastric_water_pool_ml = gastric_water_ml_;
  state_.osmo.cumulative_water_intake_ml += v;
  // Immediate oropharyngeal / gastric pre-absorptive thirst & ADH suppression reflex.
  oropharyngeal_relief_01_ = clamp01(oropharyngeal_relief_01_ + v / 450.0f);
}

void HumanSelfRegulationEngine::sync_derived_osmolality_and_renal(
    float age_01, float blood_loss_ml, float dt_s, bool instant) noexcept {
  const float denom = std::max(0.65f * ecf_ref_ml_, ecf_ref_ml_ + ecf_water_delta_ml_);
  state_.osmo.plasma_osmolality_mosm = clampf(287.0f * (ecf_ref_ml_ / denom), 275.0f, 310.0f);

  const float scale = std::max(0.5f, ecf_ref_ml_ / 12600.0f);
  const float norm_ecf = ecf_water_delta_ml_ / scale;
  state_.osmo.hydration_01 = (norm_ecf >= 0.0f)
      ? clamp01(0.65f + (norm_ecf / 410.0f) * 0.35f)
      : clamp01(0.65f + (norm_ecf / 750.0f) * 0.65f);

  // Pituitary ADH osmoreceptor curve (threshold ~280 mOsm/kg, Robertson 1973) + hypovolemia.
  const float adh_target = clamp01(
      smoothstep01(279.0f, 297.5f, state_.osmo.plasma_osmolality_mosm) +
      0.38f * clamp01(blood_loss_ml / 1200.0f) - 0.14f * oropharyngeal_relief_01_);
  const float thirst_target = clamp01(
      smoothstep01(285.5f, 300.5f, state_.osmo.plasma_osmolality_mosm) +
      0.30f * clamp01(blood_loss_ml / 1500.0f) - 0.45f * oropharyngeal_relief_01_);

  if (instant || dt_s <= 0.0f) {
    state_.osmo.adh_level_01 = adh_target;
    state_.osmo.thirst_drive_01 = thirst_target;
  } else {
    state_.osmo.adh_level_01 = exp_approach(state_.osmo.adh_level_01, adh_target, dt_s, 180.0f, 210.0f);
    state_.osmo.thirst_drive_01 = exp_approach(state_.osmo.thirst_drive_01, thirst_target, dt_s, 90.0f, 120.0f);
  }

  // Collecting duct aquaporin-2 urinary concentration & water diuresis.
  const float max_conc = lerpf(1150.0f, 860.0f, age_01);
  const float urine_osm_target = clampf(
      100.0f + (max_conc - 100.0f) * std::pow(clamp01(state_.osmo.adh_level_01), 0.88f), 100.0f, 1150.0f);
  const float low_adh = 1.0f - clamp01(state_.osmo.adh_level_01);
  const float urine_rate_target = clampf(
      0.40f + 7.60f * std::pow(low_adh, 2.25f) * (1.0f - 0.18f * age_01), 0.40f, 8.00f);

  if (instant || dt_s <= 0.0f) {
    state_.osmo.urine_osmolarity_mosm = urine_osm_target;
    state_.osmo.urine_production_ml_min = urine_rate_target;
  } else {
    state_.osmo.urine_osmolarity_mosm =
        exp_approach(state_.osmo.urine_osmolarity_mosm, urine_osm_target, dt_s, 240.0f, 240.0f);
    state_.osmo.urine_production_ml_min =
        exp_approach(state_.osmo.urine_production_ml_min, urine_rate_target, dt_s, 240.0f, 240.0f);
  }
  state_.osmo.urine_optical_concentration_01 = clamp01((state_.osmo.urine_osmolarity_mosm - 100.0f) / 1050.0f);
  state_.osmo.gastric_water_pool_ml = gastric_water_ml_;
}

// --- Main Simulation Step Entry Points ---

const SelfRegulationSnapshot& HumanSelfRegulationEngine::step(
    const BodyGenome& genome, const SelfRegulationInput& in, float dt_s) noexcept {
  SelfRegulationInput merged = in;
  merged.age_years = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  merged.sex = genome.sex;
  merged.height_m = clampf(static_cast<float>(genome.height_m), 1.30f, 2.20f);
  merged.body_fat_fraction = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.04f, 0.60f);
  merged.body_mass_kg = estimate_mass_from_genome(genome);
  return step(merged, dt_s);
}

const SelfRegulationSnapshot& HumanSelfRegulationEngine::step(
    const SelfRegulationInput& in, float dt_s) noexcept {
  // Consume one-shot water bolus exactly once per external step call.
  if (std::isfinite(in.water_ingested_ml) && in.water_ingested_ml > 0.0f) {
    ingest_water(in.water_ingested_ml);
  }

  state_.resp.sigh_trigger = false;
  state_.ocular.blink_triggered = false;
  state_.airway.swallow_trigger = false;
  state_.airway.cough_trigger = false;
  state_.nociception.withdrawal_flinch_trigger = false;
  state_.sleep.yawn_trigger = false;

  if (!std::isfinite(dt_s) || dt_s <= 0.0f) {
    step_single(in, 0.0f, false);
    return state_;
  }

  const float clamped_dt = clampf(dt_s, 0.0f, 86400.0f);
  const bool fast_reflex =
      in.voluntary_breath_hold || (in.nasal_irritant_01 > 0.10f) || (in.airway_irritant_01 > 0.10f) ||
      (in.pain_stimulus_01 > 0.10f) || (in.ocular_irritant_01 > 0.10f) || in.cold_water_on_face ||
      (in.posture != last_posture_) || (time_since_posture_change_s_ < 20.0f) ||
      (state_.airway.sneeze_phase != SneezePhase::Idle) || (recovery_gasp_rem_s_ > 0.0f);

  const bool use_macro = !(clamped_dt <= 2.0f || (fast_reflex && clamped_dt <= 30.0f));
  const float max_step = use_macro ? 30.0f : ((clamped_dt <= 2.0f) ? 0.05f : 0.10f);
  const int n_steps = std::max(1, static_cast<int>(std::ceil(clamped_dt / max_step)));
  const float sub_dt = clamped_dt / static_cast<float>(n_steps);

  bool any_sigh = false, any_blink = false, any_swallow = false;
  bool any_cough = false, any_flinch = false, any_yawn = false;
  for (int i = 0; i < n_steps; ++i) {
    step_single(in, sub_dt, use_macro);
    any_sigh = any_sigh || state_.resp.sigh_trigger;
    any_blink = any_blink || state_.ocular.blink_triggered;
    any_swallow = any_swallow || state_.airway.swallow_trigger;
    any_cough = any_cough || state_.airway.cough_trigger;
    any_flinch = any_flinch || state_.nociception.withdrawal_flinch_trigger;
    any_yawn = any_yawn || state_.sleep.yawn_trigger;
  }

  state_.resp.sigh_trigger = any_sigh;
  state_.ocular.blink_triggered = any_blink;
  state_.airway.swallow_trigger = any_swallow;
  state_.airway.cough_trigger = any_cough;
  state_.nociception.withdrawal_flinch_trigger = any_flinch;
  state_.sleep.yawn_trigger = any_yawn;
  return state_;
}

// --- Core Coupled Closed-Loop Step Implementation (All 10 Loops) ---

void HumanSelfRegulationEngine::step_single(
    const SelfRegulationInput& in, float dt_s, bool macro_mode) noexcept {
  age_years_ = clampf(in.age_years, 18.0f, 95.0f);
  const float age_01 = clamp01((age_years_ - 18.0f) / 77.0f);
  is_male_ = (in.sex == BiologicalSex::Male);
  height_m_ = clampf(in.height_m, 1.30f, 2.20f);
  mass_kg_ = clampf(in.body_mass_kg, 38.0f, 180.0f);
  const float fat_frac = clampf(in.body_fat_fraction, 0.04f, 0.60f);
  ecf_ref_ml_ = 0.20f * mass_kg_ * 1000.0f;
  state_.evaluated_age_years = age_years_;
  state_.evaluated_sex = in.sex;

  const float ambient_c = clampf(in.ambient_temp_c, -40.0f, 55.0f);
  const float humidity_01 = clampf(in.ambient_humidity_01, 0.02f, 1.0f);
  const float air_speed = clampf(in.air_speed_m_s, 0.0f, 30.0f);
  const float clo = clampf(in.clothing_insulation_clo, 0.0f, 3.5f);
  const float ext_wetness = clamp01(in.skin_wetness_01);
  const float water_temp_c = clampf(in.water_contact_temp_c, 2.0f, 48.0f);
  const float water_cov = in.water_contact_active
      ? ((in.water_contact_coverage_01 > 0.0f) ? clamp01(in.water_contact_coverage_01) : 0.55f)
      : 0.0f;

  const bool sleeping = in.is_sleeping || (in.posture == PostureMode::Sleeping);
  const PostureMode eff_posture = sleeping ? PostureMode::Sleeping : in.posture;
  const float base_met = sleeping ? 0.90f : clampf(in.metabolic_met, 0.85f, 18.0f);
  const float fio2 = clampf(in.fio2_fraction, 0.10f, 1.00f);
  const float altitude_m = clampf(in.altitude_m, 0.0f, 8850.0f);
  const float blood_loss_ml = clampf(in.acute_blood_loss_ml, 0.0f, 3000.0f);
  const float lux = clampf(in.ambient_illuminance_lux, 0.01f, 100000.0f);
  const float ocular_irrit = clamp01(in.ocular_irritant_01);
  const float crying_01 = clamp01(in.emotional_crying_01);
  const float nasal_irrit = clamp01(in.nasal_irritant_01);
  const float airway_irrit = clamp01(in.airway_irritant_01);
  const float pain_in = clamp01(in.pain_stimulus_01);
  const float wound_in = clamp01(in.wound_severity_01);
  const float itch_in = clamp01(in.itch_stimulus_01);
  const float scratch_ctrl = clamp01(in.scratch_self_control_01);
  const float psych_stress = clamp01(in.psychological_stress_01);
  const float arousal_in = clamp01(in.autonomic_arousal_01);

  elapsed_s_ += dt_s;
  state_.elapsed_time_s = elapsed_s_;

  // --- Loop 10: Two-Process Borbely Circadian & Sleep-Wake Homeostasis ---
  state_.sleep.time_of_day_hours = (std::isfinite(in.time_of_day_override_hours) && in.time_of_day_override_hours >= 0.0f)
      ? wrap_hours_24(in.time_of_day_override_hours)
      : wrap_hours_24(state_.sleep.time_of_day_hours + dt_s / 3600.0f);
  state_.sleep.is_sleeping = sleeping;
  state_.sleep.circadian_core_temp_offset_c = evaluate_circadian_core_temp_offset_c(state_.sleep.time_of_day_hours);

  const float dt_hours = dt_s / 3600.0f;
  if (sleeping) {
    // Borbely Process S exponential clearance during sleep (tau_sleep = 4.2 h -> lower asymptote 0.05).
    const float alpha_s = (dt_hours > 0.0f) ? (1.0f - std::exp(-dt_hours / 4.2f)) : 0.0f;
    state_.sleep.adenosine_sleep_pressure_01 =
        clamp01(state_.sleep.adenosine_sleep_pressure_01 + (0.05f - state_.sleep.adenosine_sleep_pressure_01) * alpha_s);
    state_.sleep.continuous_sleep_hours += dt_hours;
    state_.sleep.continuous_wake_hours = 0.0f;
  } else {
    // Borbely Process S exponential buildup during wakefulness (tau_wake = 18.2 h -> asymptote 1.0).
    const float met_accel = 1.0f + 0.045f * std::max(0.0f, base_met - 1.5f);
    const float alpha_w = (dt_hours > 0.0f) ? (1.0f - std::exp(-(dt_hours * met_accel) / 18.2f)) : 0.0f;
    state_.sleep.adenosine_sleep_pressure_01 =
        clamp01(state_.sleep.adenosine_sleep_pressure_01 + (1.0f - state_.sleep.adenosine_sleep_pressure_01) * alpha_w);
    state_.sleep.continuous_wake_hours += dt_hours;
    state_.sleep.continuous_sleep_hours = 0.0f;
  }

  // Process C pineal melatonin (peaks 02:00..04:00, suppressed by bright evening light via ipRGCs).
  const float night_delta_h = wrap_hour_delta(state_.sleep.time_of_day_hours, 3.0f);
  const float pineal_rhythm = std::exp(-0.5f * (night_delta_h / 2.65f) * (night_delta_h / 2.65f));
  const float retinal_lux = sleeping ? (lux * 0.02f) : lux;
  const float light_suppress = clamp01(std::log10(std::max(1.0f, retinal_lux) / 12.0f) / 2.0f);
  const float melatonin_target = clamp01(pineal_rhythm * (1.0f - 0.88f * light_suppress) * (1.0f - 0.24f * age_01));
  state_.sleep.melatonin_01 = exp_approach(state_.sleep.melatonin_01, melatonin_target, dt_s, 720.0f, 480.0f);

  // --- Loop 1: Hypothalamic Thermoregulation (Core/Skin 2-Node Gagge Model) ---
  const float bmr_kcal_day = 10.0f * mass_kg_ + 625.0f * height_m_ - 5.0f * age_years_ + (is_male_ ? 5.0f : -161.0f);
  const float bmr_w = clampf(bmr_kcal_day * 0.04843f, 45.0f, 135.0f);
  const float bsa_m2 = clampf(0.007184f * std::pow(mass_kg_, 0.425f) * std::pow(height_m_ * 100.0f, 0.725f), 1.30f, 2.60f);
  const ConsciousThermalProfile thermal_prof = evaluate_conscious_thermal_profile(
      ambient_c, air_speed, clo, base_met, bsa_m2, in.water_contact_active, water_temp_c, water_cov,
      in.cold_water_on_face, in.face_water_temp_c, lux, state_.sleep.time_of_day_hours, sleeping, age_01);

  state_.thermo.basal_metabolic_w = bmr_w;
  state_.thermo.core_setpoint_c = 36.85f + state_.sleep.circadian_core_temp_offset_c;

  const float core_err = state_.thermo.core_temp_c - state_.thermo.core_setpoint_c;
  const float skin_err = state_.thermo.mean_skin_temp_c - 33.70f;
  const float net_err = core_err + 0.18f * skin_err;
  const float warm_sig = std::max(0.0f, core_err) + 0.16f * std::max(0.0f, skin_err);
  const float cold_sig = std::max(0.0f, -core_err) + 0.24f * std::max(0.0f, -skin_err);

  // Heat vs cold vasomotor effectors (multiplicative Gagge cutaneous blood flow scaling)
  const float cold_skin_gate = 1.0f - smoothstep01(31.8f, 28.5f, state_.thermo.mean_skin_temp_c);
  const float hyd_vasodil_cap = lerpf(0.84f, 1.0f, smoothstep01(0.10f, 0.45f, state_.osmo.hydration_01));
  const float vasodil_target = clamp01(
      (clamp01(std::max(0.0f, net_err) / 0.72f) * hyd_vasodil_cap +
       0.12f * thermal_prof.warm_shower_relax_01 + 0.06f * thermal_prof.shade_sleep_vasodil) * cold_skin_gate);
  thermo_vasodil_state_ = exp_approach(thermo_vasodil_state_, vasodil_target, dt_s, 45.0f, 60.0f);
  const float vasocon_target = clamp01(
      clamp01(std::max(0.0f, -net_err) / 0.75f) * (1.0f - 0.55f * thermal_prof.warm_shower_relax_01));
  thermo_vasoconstr_state_ = exp_approach(thermo_vasoconstr_state_, vasocon_target, dt_s, 30.0f, 45.0f);
  state_.thermo.vasodilation_01 = thermo_vasodil_state_;
  state_.thermo.vasoconstriction_01 = thermo_vasoconstr_state_;
  state_.thermo.skin_blood_flow_scale = clampf(
      (1.0f + 4.80f * thermo_vasodil_state_) / (1.0f + 5.20f * thermo_vasoconstr_state_), 0.12f, 6.00f);

  const float hyd_sweat_mod = lerpf(0.68f, 1.0f, smoothstep01(0.05f, 0.40f, state_.osmo.hydration_01));
  const float ex_sweat_ff = 0.24f * clamp01((base_met - 2.0f) / 6.0f) * smoothstep01(18.0f, 32.0f, ambient_c);
  const float sweat_target = clamp01(
      clamp01((warm_sig - 0.05f) / 0.82f) + ex_sweat_ff + 0.12f * state_.autonomic.adrenaline_01 -
      0.08f * oropharyngeal_relief_01_ * smoothstep01(0.0f, 0.4f, warm_sig));
  thermo_sweat_state_ = exp_approach(thermo_sweat_state_, sweat_target, dt_s, 55.0f, 75.0f);
  state_.thermo.sweat_rate_ml_min = clampf(0.32f + 27.5f * thermo_sweat_state_ * hyd_sweat_mod * (1.0f - 0.20f * age_01), 0.15f, 35.0f);

  // Cold defense effectors: piloerection & shivering thermogenesis (up to 3.5x BMR) with POAH warm inhibition
  const float warm_cold_inhibit = (1.0f - smoothstep01(0.10f, 0.45f, core_err)) * (1.0f - 0.70f * thermal_prof.warm_shower_relax_01);
  const float pilo_target = clamp01(
      (0.70f * smoothstep01(0.22f, 1.05f, cold_sig) +
       0.40f * smoothstep01(32.3f, 28.4f, state_.thermo.mean_skin_temp_c) +
       0.15f * ext_wetness * smoothstep01(22.0f, 10.0f, ambient_c) +
       0.08f * state_.autonomic.adrenaline_01) * warm_cold_inhibit);
  thermo_pilo_state_ = exp_approach(thermo_pilo_state_, pilo_target, dt_s, 18.0f, 35.0f);
  state_.thermo.piloerection_01 = thermo_pilo_state_;

  const float warm_shiver_inhibit = (1.0f - smoothstep01(-0.02f, 0.25f, core_err)) * (1.0f - 0.75f * thermal_prof.warm_shower_relax_01);
  const float ex_shiver_supp = 1.0f - 0.65f * clamp01((base_met - 2.2f) / 4.0f);
  const float shiver_target = clamp01(
      (0.70f * smoothstep01(0.30f, 1.25f, cold_sig) +
       0.38f * smoothstep01(31.4f, 27.6f, state_.thermo.mean_skin_temp_c)) *
      warm_shiver_inhibit * ex_shiver_supp * (1.0f - 0.16f * age_01));
  thermo_shiver_state_ = exp_approach(thermo_shiver_state_, shiver_target, dt_s, 40.0f, 55.0f);
  state_.thermo.shiver_intensity_01 = thermo_shiver_state_;

  const float shivering_w = bmr_w * 2.50f * thermo_shiver_state_;
  const float total_heat_prod_w = bmr_w * (1.0f + 0.80f * std::max(0.0f, base_met - 1.0f)) + shivering_w;
  state_.thermo.shivering_heat_w = shivering_w;
  state_.thermo.metabolic_heat_w = total_heat_prod_w;

  // Heat transfer conductances: convective air, radiation, clothing, water contact, facial splash & evaporation
  const float h_conv = 3.1f + 8.3f * std::pow(std::max(0.05f, air_speed), 0.60f);
  const float r_cl = 0.155f * clo;
  const float k_air_w_c = (1.0f - water_cov) * bsa_m2 / (r_cl + 1.0f / (h_conv + 4.7f));
  const float k_water_w_c = water_cov * bsa_m2 * 220.0f;
  const float k_face_w_c = thermal_prof.facial_splash_w_c;
  const float face_t_c = clampf(in.face_water_temp_c, 1.0f, 38.0f);

  const float fat_insul = clampf(1.0f - 0.45f * (fat_frac - 0.22f), 0.72f, 1.18f);
  const float blood_cond = 7.33f * state_.thermo.skin_blood_flow_scale + 48.0f * thermo_vasodil_state_ * thermo_vasodil_state_;
  const float k_cs_w_c = bsa_m2 * (5.28f + blood_cond) * fat_insul;

  const float p_skin_kpa = sat_vapor_pressure_kpa(state_.thermo.mean_skin_temp_c);
  const float p_air_kpa = humidity_01 * sat_vapor_pressure_kpa(ambient_c);
  const float f_pcl = thermal_prof.moisture_trap_scale / (1.0f + 0.92f * h_conv * r_cl);
  const float e_max_w = std::max(
      0.0f, (1.0f - water_cov) * bsa_m2 * 16.5f * h_conv * f_pcl * std::max(0.0f, p_skin_kpa - p_air_kpa));
  const float sweat_evap_pot_w = state_.thermo.sweat_rate_ml_min * 40.43f;
  const float eff_sweat_evap_w = (e_max_w > 1.0f) ? (e_max_w * (1.0f - std::exp(-sweat_evap_pot_w / e_max_w))) : 0.0f;
  const float endo_wetness = (e_max_w > 1.0f) ? clamp01(0.06f + eff_sweat_evap_w / e_max_w) : 0.85f;
  state_.thermo.skin_wetness_01 = clamp01(std::max({endo_wetness, ext_wetness, water_cov}));

  const float q_evap_w = std::min(
      0.92f * e_max_w, std::max({0.06f * e_max_w, eff_sweat_evap_w, ext_wetness * 0.85f * e_max_w}));
  const float q_resp_w = 0.0014f * total_heat_prod_w * (34.0f - ambient_c) +
                         0.0173f * total_heat_prod_w * std::max(0.0f, 5.87f - p_air_kpa);
  // Cool oral water bolus provides mild internal core heat sink when core exceeds setpoint.
  const float q_drink_cool_w = (gastric_water_ml_ > 5.0f && core_err > 0.0f)
      ? clampf(0.018f * gastric_water_ml_ * (0.4f + core_err), 0.0f, 22.0f) : 0.0f;

  // Unconditionally stable semi-implicit 2x2 coupled core-skin thermal solver
  if (dt_s > 0.0f) {
    const float c_core = 0.85f * mass_kg_ * 3470.0f;
    const float c_skin = 0.08f * mass_kg_ * 3470.0f;
    const float a11 = 1.0f + (dt_s / c_core) * k_cs_w_c;
    const float a12 = -(dt_s / c_core) * k_cs_w_c;
    const float a21 = -(dt_s / c_skin) * k_cs_w_c;
    const float a22 = 1.0f + (dt_s / c_skin) * (k_cs_w_c + k_air_w_c + k_water_w_c + k_face_w_c);
    const float rhs1 = state_.thermo.core_temp_c + (dt_s / c_core) * (total_heat_prod_w - q_resp_w - q_drink_cool_w);
    const float rhs2 = state_.thermo.mean_skin_temp_c +
                       (dt_s / c_skin) * (k_air_w_c * ambient_c + k_water_w_c * water_temp_c +
                                          k_face_w_c * face_t_c - q_evap_w);
    const float det = std::max(1e-6f, a11 * a22 - a12 * a21);
    state_.thermo.core_temp_c = clampf((rhs1 * a22 - a12 * rhs2) / det, 30.0f, 42.5f);
    state_.thermo.mean_skin_temp_c = clampf((a11 * rhs2 - rhs1 * a21) / det, 12.0f, 43.0f);
  }
  state_.thermo.evaporative_cooling_w = q_evap_w;
  state_.thermo.dry_heat_loss_w =
      k_air_w_c * (state_.thermo.mean_skin_temp_c - ambient_c) +
      k_water_w_c * (state_.thermo.mean_skin_temp_c - water_temp_c) +
      k_face_w_c * (state_.thermo.mean_skin_temp_c - face_t_c);
  // Conscious behavioral thermal urges couple autonomic effectors with clothing/window/splash overrides.
  const float face_splash_relief = in.cold_water_on_face ? 0.16f : 0.0f;
  state_.thermo.heat_shed_urge_01 = clamp01(
      (0.55f * thermo_vasodil_state_ + 0.35f * thermo_sweat_state_ +
       0.20f * clamp01((state_.thermo.mean_skin_temp_c - 34.5f) / 2.5f) +
       0.22f * thermal_prof.overdressed_01 - face_splash_relief) * thermal_prof.age_thermo_sens);
  state_.thermo.cold_seek_warmth_urge_01 = clamp01(
      (0.45f * thermo_vasoconstr_state_ + 0.45f * thermo_pilo_state_ + 0.35f * thermo_shiver_state_ +
       0.22f * thermal_prof.underdressed_01) * thermal_prof.age_thermo_sens *
      (1.0f - 0.65f * thermal_prof.warm_shower_relax_01));

  // --- Loop 8: Nociception, Pain Withdrawal, Wound Guarding & Itch-Scratch Control ---
  flinch_cooldown_s_ = std::max(0.0f, flinch_cooldown_s_ - dt_s);
  flinch_active_rem_s_ = std::max(0.0f, flinch_active_rem_s_ - dt_s);
  if ((pain_in > 0.25f && (pain_in - prev_pain_input_ > 0.12f)) ||
      (pain_in > 0.55f && flinch_cooldown_s_ <= 0.0f)) {
    state_.nociception.withdrawal_flinch_trigger = true;
    ++state_.nociception.flinch_count;
    flinch_active_rem_s_ = 0.65f;
    flinch_cooldown_s_ = 1.80f;
  }
  prev_pain_input_ = pain_in;

  state_.nociception.withdrawal_flinch_01 =
      (flinch_active_rem_s_ > 0.0f) ? clamp01((flinch_active_rem_s_ / 0.65f) * (0.45f + 0.55f * pain_in)) : 0.0f;
  // Conscious vagal paced breathing engages descending pain modulation gently.
  const float vagal_analgesia = 1.0f - 0.12f * state_.resp.paced_breathing_vagal_boost_01;
  state_.nociception.acute_pain_01 = exp_approach(state_.nociception.acute_pain_01, pain_in * vagal_analgesia, dt_s, 0.40f, 3.0f);
  const float stretch_guard_relief = (in.voluntary_stretch_trigger && wound_in < 0.10f) ? 0.45f : 1.0f;
  const float guard_target = clamp01(std::max(wound_in, 0.72f * pain_in * vagal_analgesia)) *
                             (1.0f - 0.18f * thermal_prof.warm_shower_relax_01) * stretch_guard_relief;
  state_.nociception.wound_guarding_01 = exp_approach(state_.nociception.wound_guarding_01, guard_target, dt_s, 1.5f, 10.0f);
  state_.nociception.itch_urge_01 = exp_approach(state_.nociception.itch_urge_01, itch_in, dt_s, 1.8f, 5.0f);
  const float eff_scratch_ctrl = evaluate_prefrontal_scratch_control(
      scratch_ctrl, state_.resp.paced_breathing_vagal_boost_01,
      state_.sleep.adenosine_sleep_pressure_01, psych_stress);
  state_.nociception.scratch_impulse_01 =
      smoothstep01(0.05f, 0.65f, clamp01(state_.nociception.itch_urge_01 - 0.85f * eff_scratch_ctrl));
  state_.nociception.scratch_suppressed =
      (state_.nociception.itch_urge_01 > 0.25f) && (state_.nociception.scratch_impulse_01 < 0.15f);

  // --- Loop 2: Respiratory Chemoreflex, Breath-Hold Breakpoint, Sigh & 4-7-8 Breathing ---
  const float vo2_l_min = 0.245f * (mass_kg_ / 70.0f) * (base_met + 1.85f * thermo_shiver_state_);
  const float vco2_l_min = vo2_l_min * 0.84f;
  const float dead_space_l = clampf(0.0022f * mass_kg_, 0.11f, 0.22f);
  const float pio2 = fio2 * std::max(40.0f, 760.0f * std::exp(-altitude_m / 8434.0f) - 47.0f);
  const float aa_grad = clampf(4.0f + 0.20f * age_years_, 5.5f, 24.0f);

  const bool paced_active = in.conscious_slow_breathing && !in.voluntary_breath_hold && !sleeping;
  const ConsciousBreathingProfile breath_prof = evaluate_conscious_breathing_profile(
      state_.resp.paco2_mmhg, base_met, state_.resp.breath_phase_01, paced_active,
      diving_state_, psych_stress, state_.nociception.acute_pain_01, state_.posture.stationary_duration_s);
  const float paced_vagal_target = paced_active ? clamp01(0.88f * breath_prof.rsa_vagal_gain) : 0.0f;
  state_.resp.paced_breathing_vagal_boost_01 =
      exp_approach(state_.resp.paced_breathing_vagal_boost_01, paced_vagal_target, dt_s, 10.0f, 16.0f);

  recovery_gasp_rem_s_ = std::max(0.0f, recovery_gasp_rem_s_ - dt_s);
  state_.resp.recovery_gasp_active = (recovery_gasp_rem_s_ > 0.0f);

  if (!in.voluntary_breath_hold) {
    state_.resp.breath_hold_duration_s = 0.0f;
    if (state_.resp.paco2_mmhg < 45.0f && state_.resp.spo2_01 > 0.94f) {
      state_.resp.breath_hold_broken = false;
    }
  }

  const bool actively_holding = in.voluntary_breath_hold && !state_.resp.breath_hold_broken;
  if (actively_holding) {
    state_.resp.breath_hold_duration_s += dt_s;
    state_.resp.minute_ventilation_l_min = 0.0f;
    state_.resp.alveolar_ventilation_l_min = 0.0f;
    state_.resp.resp_rate_bpm = 0.0f;

    const float apnea_met = std::max(0.85f, base_met + 1.4f * thermo_shiver_state_);
    state_.resp.paco2_mmhg = clampf(state_.resp.paco2_mmhg + 0.24f * apnea_met * dt_s, 20.0f, 85.0f);
    state_.resp.pao2_mmhg = clampf(state_.resp.pao2_mmhg - 0.60f * apnea_met * breath_prof.apnea_o2_conserve * dt_s, 28.0f, 650.0f);
    state_.resp.spo2_01 = evaluate_severinghaus_spo2(state_.resp.pao2_mmhg, state_.resp.paco2_mmhg, state_.thermo.core_temp_c);
    state_.resp.breath_hold_urge_01 = clamp01(
        (state_.resp.paco2_mmhg - 41.0f) / 15.0f + 0.50f * clamp01((0.965f - state_.resp.spo2_01) / 0.085f));

    if (state_.resp.paco2_mmhg >= 56.0f || state_.resp.spo2_01 <= 0.88f) {
      state_.resp.breath_hold_broken = true;
      recovery_gasp_rem_s_ = 8.0f;
      state_.resp.recovery_gasp_active = true;
    }
  } else {
    sigh_active_rem_s_ = std::max(0.0f, sigh_active_rem_s_ - dt_s);
    if (!paced_active) {
      sigh_timer_s_ += dt_s * breath_prof.stress_sigh_accel;
      if (sigh_timer_s_ >= sigh_next_interval_s_) {
        const uint32_t ns = std::max(1u, static_cast<uint32_t>(sigh_timer_s_ / sigh_next_interval_s_));
        sigh_timer_s_ -= static_cast<float>(ns) * sigh_next_interval_s_;
        state_.resp.sigh_count += ns;
        state_.resp.sigh_trigger = true;
        sigh_active_rem_s_ = 4.5f;
        sigh_next_interval_s_ = 320.0f + 32.0f * std::sin(static_cast<float>(state_.resp.sigh_count) * 1.7f);
      }
    }
    state_.resp.sigh_pulse_01 = (sigh_active_rem_s_ > 0.0f) ? std::sin(kPi * (sigh_active_rem_s_ / 4.5f)) : 0.0f;

    float rr_target = 13.5f;
    float vt_target = 0.48f;
    if (paced_active && !state_.resp.recovery_gasp_active) {
      // Adaptive 4-7-8 / box-breathing cadence; hypercapnic/acidemic chemoreflex safely elevates cadence under heavy exertion.
      const float cycle_len_s = lerpf(19.0f, 11.5f, breath_prof.acidemic_vent_override);
      paced_cycle_s_ = std::fmod(paced_cycle_s_ + dt_s, cycle_len_s);
      state_.resp.breath_phase_01 = paced_cycle_s_ / cycle_len_s;
      rr_target = 60.0f / cycle_len_s;
      vt_target = clampf(((863.0f * vco2_l_min / 39.5f) / rr_target) + dead_space_l, 1.15f, 2.35f);
    } else {
      const float co2_drive = std::max(0.0f, state_.resp.paco2_mmhg - 35.0f) / 5.0f;
      const float o2_drive = 2.0f * std::pow(clamp01((66.0f - state_.resp.pao2_mmhg) / 34.0f), 2.0f);
      const float ex_drive = 0.72f * std::max(0.0f, base_met - 1.0f) + 1.25f * thermo_shiver_state_;
      const float symp_drive = 0.45f * state_.autonomic.sympathetic_tone_01 + 0.35f * state_.nociception.acute_pain_01;
      const float acid_drive = 0.90f * breath_prof.acidemic_vent_override;
      const float vent_factor = clampf(
          (0.60f * co2_drive + 0.40f + o2_drive + ex_drive + symp_drive + acid_drive) * (sleeping ? 0.82f : 1.0f),
          0.70f, 9.50f);
      rr_target = clampf(11.0f + 2.5f * std::pow(vent_factor, 0.88f), 10.0f, 42.0f);
      vt_target = clampf(0.42f + 0.085f * std::pow(vent_factor, 1.15f), 0.42f, 2.65f);
      if (state_.resp.recovery_gasp_active) {
        rr_target = std::max(rr_target, 22.0f);
        vt_target = std::max(vt_target, 1.85f);
      }
      if (state_.resp.sigh_pulse_01 > 0.05f) {
        vt_target = clampf(vt_target * (1.0f + state_.resp.sigh_pulse_01), 0.42f, 2.80f);
      }
      if (in.voluntary_stretch_trigger) {
        vt_target = clampf(vt_target * 1.35f, 0.42f, 2.80f);
      }
      state_.resp.breath_phase_01 = std::fmod(state_.resp.breath_phase_01 + dt_s * (rr_target / 60.0f), 1.0f);
    }

    state_.resp.resp_rate_bpm = exp_approach(state_.resp.resp_rate_bpm, rr_target, dt_s, 2.5f, 4.0f);
    state_.resp.tidal_volume_l = exp_approach(state_.resp.tidal_volume_l, vt_target, dt_s, 1.5f, 3.0f);
    state_.resp.minute_ventilation_l_min = state_.resp.resp_rate_bpm * state_.resp.tidal_volume_l;
    state_.resp.alveolar_ventilation_l_min =
        std::max(0.5f, state_.resp.resp_rate_bpm * std::max(0.10f, state_.resp.tidal_volume_l - dead_space_l));

    const float paco2_eq = clampf((863.0f * vco2_l_min) / state_.resp.alveolar_ventilation_l_min, 24.0f, 75.0f);
    const float tau_co2 = state_.resp.recovery_gasp_active ? 5.0f : 16.0f;
    state_.resp.paco2_mmhg = exp_approach(state_.resp.paco2_mmhg, paco2_eq, dt_s, tau_co2, tau_co2);

    const float pao2_eq = clampf(std::max(25.0f, pio2 - state_.resp.paco2_mmhg / 0.84f) - aa_grad, 28.0f, 650.0f);
    const float tau_o2 = state_.resp.recovery_gasp_active ? 3.5f : 9.0f;
    state_.resp.pao2_mmhg = exp_approach(state_.resp.pao2_mmhg, pao2_eq, dt_s, tau_o2, tau_o2);
    state_.resp.spo2_01 = evaluate_severinghaus_spo2(state_.resp.pao2_mmhg, state_.resp.paco2_mmhg, state_.thermo.core_temp_c);
    state_.resp.breath_hold_urge_01 =
        exp_approach(state_.resp.breath_hold_urge_01, clamp01((state_.resp.paco2_mmhg - 44.0f) / 14.0f), dt_s, 2.0f, 3.0f);
  }

  // --- Loop 9: Autonomic Stress, Adrenaline, Cortisol (HPA) & Vagal Recovery ---
  const float face_cold = in.cold_water_on_face ? clamp01((24.0f - clampf(in.face_water_temp_c, 1.0f, 38.0f)) / 15.0f) : 0.0f;
  diving_state_ = exp_approach(diving_state_, face_cold, dt_s, 1.5f, 4.5f);
  state_.cardio.diving_reflex_01 = diving_state_;

  const float diuresis_restless = evaluate_diuresis_restlessness_01(
      state_.osmo.urine_production_ml_min, gastric_water_ml_, sleeping);
  const float thermal_stress = clamp01(0.55f * thermo_shiver_state_ + 0.45f * thermo_sweat_state_ + 0.25f * thermo_pilo_state_);
  const float ex_symp = clamp01((base_met - 1.2f) / 9.0f);
  const float hypovol_symp = clamp01(blood_loss_ml / 1500.0f);
  const float bright_alert_symp = (!sleeping && lux > 1000.0f) ? (0.04f * smoothstep01(1000.0f, 15000.0f, lux)) : 0.0f;

  const float symp_target = clamp01(
      (sleeping ? 0.08f : 0.18f) + 0.50f * psych_stress + 0.45f * state_.nociception.acute_pain_01 +
      0.28f * wound_in + 0.55f * ex_symp + 0.32f * thermal_stress + 0.38f * state_.resp.breath_hold_urge_01 +
      0.35f * hypovol_symp + 0.28f * arousal_in + 0.06f * diuresis_restless + bright_alert_symp -
      0.22f * state_.resp.paced_breathing_vagal_boost_01 - 0.24f * diving_state_ -
      0.10f * thermal_prof.warm_shower_relax_01);
  state_.autonomic.sympathetic_tone_01 = exp_approach(state_.autonomic.sympathetic_tone_01, symp_target, dt_s, 2.5f, 7.0f);

  const float vagal_target = clamp01(
      lerpf(0.60f, 0.42f, age_01) + (sleeping ? 0.20f : 0.0f) +
      0.32f * state_.resp.paced_breathing_vagal_boost_01 + 0.30f * diving_state_ +
      0.10f * thermal_prof.warm_shower_relax_01 + 0.05f * thermal_prof.shade_sleep_vasodil -
      0.50f * state_.autonomic.sympathetic_tone_01);
  state_.autonomic.parasympathetic_vagal_tone_01 =
      exp_approach(state_.autonomic.parasympathetic_vagal_tone_01, vagal_target, dt_s, 3.0f, 4.5f);

  const float adren_target = clamp01(
      0.65f * std::max(0.0f, state_.autonomic.sympathetic_tone_01 - 0.22f) +
      0.45f * state_.nociception.acute_pain_01 + 0.30f * psych_stress + 0.35f * hypovol_symp -
      0.20f * diving_state_ - 0.14f * state_.resp.paced_breathing_vagal_boost_01);
  const float adren_decay_tau = 42.0f / (1.0f + 0.65f * state_.resp.paced_breathing_vagal_boost_01 + 0.50f * diving_state_);
  state_.autonomic.adrenaline_01 = exp_approach(state_.autonomic.adrenaline_01, adren_target, dt_s, 6.0f, adren_decay_tau);

  const float cort_dh = wrap_hour_delta(state_.sleep.time_of_day_hours, 8.0f);
  const float cort_circ = 0.14f + 0.40f * std::exp(-0.5f * (cort_dh / 4.2f) * (cort_dh / 4.2f));
  const float cort_target = clamp01(
      cort_circ + 0.35f * psych_stress + 0.25f * wound_in + 0.20f * ex_symp +
      0.15f * state_.nociception.acute_pain_01 - 0.14f * state_.resp.paced_breathing_vagal_boost_01 -
      0.06f * thermal_prof.warm_shower_relax_01);
  state_.autonomic.cortisol_01 = exp_approach(state_.autonomic.cortisol_01, cort_target, dt_s, 480.0f, 1800.0f);
  state_.autonomic.autonomic_balance_index =
      clampf(state_.autonomic.parasympathetic_vagal_tone_01 - state_.autonomic.sympathetic_tone_01, -1.0f, 1.0f);

  // --- Loop 3: Carotid/Aortic Baroreflex, Orthostasis & Mammalian Diving Reflex ---
  if (eff_posture != last_posture_) {
    last_posture_ = eff_posture;
    time_since_posture_change_s_ = 0.0f;
  } else {
    time_since_posture_change_s_ += dt_s;
  }

  // Static standing without leg movement slowly increases dependent pooling; stretching/walking pumps veins.
  const float static_pool_creep = (eff_posture == PostureMode::Standing && !in.moving_or_walking)
      ? (1.0f + 0.07f * smoothstep01(300.0f, 1800.0f, state_.posture.stationary_duration_s)) : 1.0f;
  const float stretch_pump_relief = in.voluntary_stretch_trigger ? 0.86f : 1.0f;
  const float target_pool = target_venous_pool_ml(eff_posture, height_m_, thermo_vasodil_state_) *
                            static_pool_creep * stretch_pump_relief;
  state_.cardio.venous_pooling_ml = exp_approach(state_.cardio.venous_pooling_ml, target_pool, dt_s, 1.5f, 1.1f);

  const float dehyd_deficit_01 = clamp01((0.45f - state_.osmo.hydration_01) / 0.40f);
  const float hemo_deficit_01 = clamp01((blood_loss_ml - 350.0f) / 650.0f);
  const float hypovol_total_01 = clamp01(dehyd_deficit_01 + hemo_deficit_01);

  const float comp_eff = clampf(1.0f - 0.34f * hypovol_total_01 - 0.14f * age_01, 0.50f, 1.0f);
  const float comp_tau = in.voluntary_stretch_trigger ? 1.8f : lerpf(4.8f, 9.0f, hypovol_total_01);
  venous_pool_comp_ml_ = exp_approach(
      venous_pool_comp_ml_, state_.cardio.venous_pooling_ml * comp_eff, dt_s, comp_tau, 2.0f);

  const float uncomp_pool_ml = std::max(0.0f, state_.cardio.venous_pooling_ml - venous_pool_comp_ml_);
  const float standing_frac = clamp01(state_.cardio.venous_pooling_ml / 520.0f);
  state_.cardio.map_setpoint_mmhg = 88.0f + 0.16f * (age_years_ - 23.0f);

  const float pool_map_drop = (uncomp_pool_ml / 17.5f) * (1.0f + 0.50f * hypovol_total_01) +
                              9.0f * hypovol_total_01 * standing_frac + 18.0f * clamp01(blood_loss_ml / 1500.0f);
  const float pre_comp_map =
      state_.cardio.map_setpoint_mmhg - pool_map_drop + 12.0f * baro_svr_comp_01_ + 0.25f * baro_hr_comp_bpm_;
  const float baro_err = clampf(state_.cardio.map_setpoint_mmhg - pre_comp_map, -15.0f, 35.0f);

  const float baro_gain = lerpf(1.0f, 0.72f, age_01) * (1.0f + 0.08f * state_.resp.paced_breathing_vagal_boost_01);
  baro_hr_comp_bpm_ = exp_approach(baro_hr_comp_bpm_, clampf(1.55f * baro_err * baro_gain, -12.0f, 36.0f), dt_s, 1.2f, 4.5f);
  baro_svr_comp_01_ = exp_approach(baro_svr_comp_01_, clamp01((baro_err / 15.0f) * baro_gain + 0.14f * standing_frac), dt_s, 3.8f, 5.5f);
  state_.cardio.baroreflex_hr_delta_bpm = baro_hr_comp_bpm_;
  state_.cardio.baroreflex_svr_comp_01 = baro_svr_comp_01_;

  state_.cardio.diving_bradycardia_bpm = clampf(-12.0f * diving_state_ * (actively_holding ? 1.22f : 1.0f), -22.0f, 0.0f);

  const float max_hr = std::max(115.0f, 208.0f - 0.7f * age_years_);
  const float hr_target = clampf(
      (is_male_ ? 60.0f : 63.0f) - (sleeping ? 7.0f : 0.0f) + 10.5f * std::max(0.0f, base_met - 1.0f) +
          26.0f * std::max(0.0f, state_.autonomic.sympathetic_tone_01 - 0.20f) + 16.0f * state_.autonomic.adrenaline_01 -
          18.0f * std::max(0.0f, state_.autonomic.parasympathetic_vagal_tone_01 - 0.50f) + 9.0f * standing_frac +
          baro_hr_comp_bpm_ + state_.cardio.diving_bradycardia_bpm + 10.0f * std::max(0.0f, state_.thermo.core_temp_c - 37.0f),
      38.0f, max_hr);
  state_.cardio.heart_rate_bpm = exp_approach(state_.cardio.heart_rate_bpm, hr_target, dt_s, 1.2f, 2.8f);

  const float sv_base = (is_male_ ? 84.0f : 76.0f) * (mass_kg_ / 66.0f);
  const float sv_loss = clampf((uncomp_pool_ml / 1600.0f) + 0.14f * standing_frac + 0.22f * hypovol_total_01, 0.0f, 0.52f);
  state_.cardio.stroke_volume_ml = clampf(sv_base * (1.0f - sv_loss) * (1.0f + 0.26f * clamp01((base_met - 1.0f) / 6.0f)), 25.0f, 145.0f);
  state_.cardio.cardiac_output_l_min = clampf((state_.cardio.heart_rate_bpm * state_.cardio.stroke_volume_ml) / 1000.0f, 1.5f, 24.0f);
  state_.cardio.svr_scale = clampf(
      1.0f + 0.55f * baro_svr_comp_01_ + 0.35f * thermo_vasoconstr_state_ - 0.32f * thermo_vasodil_state_ -
          0.35f * clamp01((base_met - 1.5f) / 7.0f) + 0.20f * state_.autonomic.sympathetic_tone_01,
      0.45f, 2.50f);

  const float pressor = 14.0f * clamp01((base_met - 1.5f) / 8.0f) + 11.0f * state_.autonomic.adrenaline_01 +
                        8.0f * state_.nociception.acute_pain_01 - (sleeping ? 7.0f : 0.0f);
  const float map_target = clampf(
      state_.cardio.map_setpoint_mmhg - pool_map_drop + 16.5f * baro_svr_comp_01_ + 0.32f * baro_hr_comp_bpm_ + pressor,
      44.0f, 160.0f);
  state_.cardio.map_mmhg = exp_approach(state_.cardio.map_mmhg, map_target, dt_s, 0.9f, 0.9f);

  const float pp = clampf(
      (38.0f + 18.0f * age_01) * (state_.cardio.stroke_volume_ml / std::max(40.0f, sv_base)) *
          (1.0f + 0.25f * clamp01((base_met - 1.0f) / 7.0f)),
      20.0f, 95.0f);
  state_.cardio.diastolic_bp_mmhg = clampf(state_.cardio.map_mmhg - pp / 3.0f, 32.0f, 130.0f);
  state_.cardio.systolic_bp_mmhg = clampf(state_.cardio.diastolic_bp_mmhg + pp, 55.0f, 225.0f);

  const float map_dip = std::max(0.0f, state_.cardio.map_setpoint_mmhg - state_.cardio.map_mmhg);
  const float dizz_target = clamp01(
      (smoothstep01(7.5f, 22.0f, map_dip) * (0.15f + 1.05f * hypovol_total_01) +
       0.85f * clamp01(uncomp_pool_ml / 320.0f) * hypovol_total_01) * standing_frac *
      (1.0f + 0.16f * age_01) * (in.voluntary_stretch_trigger ? 0.72f : 1.0f));
  dizziness_state_ = exp_approach(dizziness_state_, dizz_target, dt_s, 1.4f, 4.5f);
  state_.cardio.orthostatic_dizziness_01 = dizziness_state_;

  // --- Loop 5: Airway & Oropharyngeal Protective Reflexes (Swallow, Sneeze, Cough) ---
  // Conscious water sipping & paced nasal breathing relieve dry-mouth xerostomia.
  const float oral_wet_boost = 1.0f + 0.35f * oropharyngeal_relief_01_ + 0.10f * state_.resp.paced_breathing_vagal_boost_01;
  state_.airway.saliva_rate_ml_min = clampf(
      (sleeping ? 0.14f : 0.48f) * (0.45f + 0.55f * state_.osmo.hydration_01) * oral_wet_boost *
          (1.0f - 0.38f * state_.autonomic.sympathetic_tone_01),
      0.08f, 2.20f);
  state_.airway.oral_saliva_pool_ml =
      clampf(state_.airway.oral_saliva_pool_ml + (state_.airway.saliva_rate_ml_min / 60.0f) * dt_s, 0.25f, 2.50f);

  swallow_active_rem_s_ = std::max(0.0f, swallow_active_rem_s_ - dt_s);
  if (!in.mouth_open_or_speaking && state_.airway.sneeze_phase == SneezePhase::Idle &&
      state_.airway.oral_saliva_pool_ml >= 1.30f) {
    const uint32_t n_sw = std::max(1u, static_cast<uint32_t>(std::floor((state_.airway.oral_saliva_pool_ml - 0.35f) / 0.95f)));
    state_.airway.swallow_count += n_sw;
    state_.airway.swallow_trigger = true;
    state_.airway.oral_saliva_pool_ml =
        clampf(state_.airway.oral_saliva_pool_ml - static_cast<float>(n_sw) * 0.95f, 0.35f, 1.25f);
    swallow_active_rem_s_ = 0.75f;
  }
  state_.airway.swallow_pulse_01 = (swallow_active_rem_s_ > 0.0f) ? std::sin(kPi * (swallow_active_rem_s_ / 0.75f)) : 0.0f;

  // Multi-phase Nasal Irritant -> Sneeze Reflex
  sneeze_refractory_s_ = std::max(0.0f, sneeze_refractory_s_ - dt_s);
  state_.airway.sneeze_aerosol_burst_01 = 0.0f;
  state_.airway.sneeze_mucus_burst_ml = 0.0f;
  if (state_.airway.sneeze_phase == SneezePhase::Idle) {
    nasal_irrit_accum_ = (nasal_irrit > 0.15f)
        ? (nasal_irrit_accum_ + 0.72f * nasal_irrit * dt_s)
        : std::max(0.0f, nasal_irrit_accum_ - 0.25f * dt_s);
    if (nasal_irrit_accum_ >= 1.0f && sneeze_refractory_s_ <= 0.0f) {
      state_.airway.sneeze_phase = SneezePhase::ProdromeInhale;
      sneeze_phase_rem_s_ = 0.70f;
    }
  } else {
    sneeze_phase_rem_s_ -= dt_s;
    if (state_.airway.sneeze_phase == SneezePhase::ProdromeInhale && sneeze_phase_rem_s_ <= 0.0f) {
      state_.airway.sneeze_phase = SneezePhase::ExplosiveExpulsion;
      sneeze_phase_rem_s_ = 0.35f;
      ++state_.airway.sneeze_count;
      nasal_irrit_accum_ = std::max(0.0f, nasal_irrit_accum_ - 0.75f);
    } else if (state_.airway.sneeze_phase == SneezePhase::ExplosiveExpulsion) {
      state_.airway.sneeze_aerosol_burst_01 = 1.0f;
      state_.airway.sneeze_mucus_burst_ml = 0.18f + 0.28f * nasal_irrit;
      if (sneeze_phase_rem_s_ <= 0.0f) {
        state_.airway.sneeze_phase = SneezePhase::Recovery;
        sneeze_phase_rem_s_ = 0.80f;
      }
    } else if (state_.airway.sneeze_phase == SneezePhase::Recovery && sneeze_phase_rem_s_ <= 0.0f) {
      state_.airway.sneeze_phase = SneezePhase::Idle;
      sneeze_refractory_s_ = 2.4f;
    }
  }

  // Airway Mucus / Irritant -> Cough Reflex
  cough_refractory_s_ = std::max(0.0f, cough_refractory_s_ - dt_s);
  cough_active_rem_s_ = std::max(0.0f, cough_active_rem_s_ - dt_s);
  airway_irrit_accum_ = (airway_irrit > 0.15f)
      ? (airway_irrit_accum_ + 0.95f * airway_irrit * dt_s)
      : std::max(0.0f, airway_irrit_accum_ - 0.30f * dt_s);
  if (airway_irrit_accum_ >= 1.0f && cough_refractory_s_ <= 0.0f && state_.airway.sneeze_phase == SneezePhase::Idle) {
    state_.airway.cough_trigger = true;
    ++state_.airway.cough_count;
    cough_active_rem_s_ = 0.45f;
    cough_refractory_s_ = 1.35f;
    airway_irrit_accum_ = std::max(0.0f, airway_irrit_accum_ - 0.72f);
  }
  state_.airway.cough_pulse_01 = (cough_active_rem_s_ > 0.0f) ? std::sin(kPi * (cough_active_rem_s_ / 0.45f)) : 0.0f;
  state_.airway.intrathoracic_pressure_cmh2o = std::max(
      state_.airway.cough_pulse_01 * (115.0f + 45.0f * airway_irrit),
      (state_.airway.sneeze_phase == SneezePhase::ExplosiveExpulsion) ? 105.0f : 0.0f);

  // --- Loop 4: Ocular Tear-Film Evaporation, Blink, Reflex Tearing & PLR ---
  const float evap_um_s = 0.44f * (1.0f + 1.55f * (1.0f - humidity_01) + 0.55f * std::sqrt(air_speed)) *
                          (1.0f + 0.95f * ocular_irrit) * (1.0f + 0.16f * state_.sleep.eyelid_droop_01);
  // Conscious blink suppression delays blinking until severe tear breakup; fatigue raises urge earlier.
  const float fatigue_blink_bump = in.voluntary_blink_suppression ? 0.0f : (0.40f * state_.sleep.eyelid_droop_01);
  const float blink_thresh_um = in.voluntary_blink_suppression ? 1.40f : clampf(3.25f + fatigue_blink_bump, 3.25f, 3.85f);
  const float blink_dur_s = 0.15f + 0.09f * state_.sleep.eyelid_droop_01;

  if (sleeping) {
    state_.ocular.tear_film_thickness_um = 7.0f;
    state_.ocular.blink_pulse_01 = 1.0f;
    blink_active_rem_s_ = 0.0f;
    state_.ocular.blink_rate_per_min = 0.0f;
  } else if (macro_mode) {
    const float period_s = std::max(1.2f, std::max(1.0f, 7.0f - blink_thresh_um) / std::max(0.15f, evap_um_s));
    time_since_last_blink_s_ += dt_s;
    if (time_since_last_blink_s_ >= period_s) {
      const uint32_t nb = static_cast<uint32_t>(std::floor(time_since_last_blink_s_ / period_s));
      time_since_last_blink_s_ -= static_cast<float>(nb) * period_s;
      state_.ocular.blink_count += nb;
      state_.ocular.blink_triggered = true;
    }
    state_.ocular.tear_film_thickness_um = clampf(7.0f - evap_um_s * time_since_last_blink_s_, 0.6f, 7.0f);
    state_.ocular.blink_pulse_01 = 0.0f;
    state_.ocular.blink_rate_per_min = clampf(60.0f / period_s, 4.0f, 45.0f);
  } else {
    blink_refractory_s_ = std::max(0.0f, blink_refractory_s_ - dt_s);
    time_since_last_blink_s_ += dt_s;
    if (blink_active_rem_s_ > 0.0f) {
      blink_active_rem_s_ = std::max(0.0f, blink_active_rem_s_ - dt_s);
      state_.ocular.blink_pulse_01 = std::sin(kPi * clamp01(blink_active_rem_s_ / blink_dur_s));
      state_.ocular.tear_film_thickness_um = 7.0f;
    } else {
      state_.ocular.tear_film_thickness_um = clampf(state_.ocular.tear_film_thickness_um - evap_um_s * dt_s, 0.5f, 7.0f);
      state_.ocular.blink_pulse_01 = 0.0f;
      const bool sneeze_close = (state_.airway.sneeze_phase == SneezePhase::ExplosiveExpulsion);
      if ((state_.ocular.tear_film_thickness_um <= blink_thresh_um || sneeze_close) && blink_refractory_s_ <= 0.0f) {
        blink_active_rem_s_ = blink_dur_s;
        blink_refractory_s_ = 0.40f;
        state_.ocular.blink_pulse_01 = 1.0f;
        state_.ocular.blink_triggered = true;
        ++state_.ocular.blink_count;
        state_.ocular.tear_film_thickness_um = 7.0f;
        const float inst_rate = clampf(60.0f / std::max(1.0f, time_since_last_blink_s_), 4.0f, 45.0f);
        state_.ocular.blink_rate_per_min = lerpf(state_.ocular.blink_rate_per_min, inst_rate, 0.35f);
        time_since_last_blink_s_ = 0.0f;
      }
    }
    if (state_.airway.sneeze_phase == SneezePhase::ExplosiveExpulsion) state_.ocular.blink_pulse_01 = 1.0f;
  }

  const float tear_target = clamp01(
      0.95f * ocular_irrit + 0.85f * crying_01 + 0.45f * smoothstep01(3500.0f, 35000.0f, lux) +
      0.35f * smoothstep01(2.2f, 1.0f, state_.ocular.tear_film_thickness_um));
  reflex_tear_drive_ = exp_approach(reflex_tear_drive_, tear_target, dt_s, 2.2f, 8.5f);
  const float basal_tear = 0.0024f * (1.0f - 0.25f * age_01) * (0.65f + 0.35f * state_.osmo.hydration_01);
  state_.ocular.reflex_tear_rate_ml_min = clampf(basal_tear + 0.48f * reflex_tear_drive_, 0.0010f, 0.80f);
  state_.ocular.tear_overflow_01 = smoothstep01(0.035f, 0.22f, state_.ocular.reflex_tear_rate_ml_min);

  // Smooth Pupillary Light & Autonomic Reflex (PLR) in [2.0, 7.8] mm
  const float senile_max_mm = lerpf(7.55f, 4.75f, age_01);
  const float min_mm = lerpf(2.05f, 1.98f, age_01);
  const float base_plr = min_mm + (senile_max_mm - min_mm) / (1.0f + std::pow(std::max(0.01f, retinal_lux) / 65.0f, 0.62f));
  const float symp_myd = clamp01(
      0.55f * state_.autonomic.adrenaline_01 + 0.45f * state_.nociception.acute_pain_01 +
      0.30f * std::max(0.0f, state_.autonomic.sympathetic_tone_01 - 0.25f) + 0.25f * arousal_in);
  state_.ocular.pupil_target_mm =
      clampf(base_plr + 1.15f * symp_myd * (1.0f - 0.60f * clamp01((retinal_lux - 500.0f) / 3000.0f)), 2.0f, 7.8f);
  state_.ocular.pupil_diameter_mm =
      clampf(exp_approach(state_.ocular.pupil_diameter_mm, state_.ocular.pupil_target_mm, dt_s, 1.20f, 0.35f), 2.0f, 7.8f);

  // --- Loop 6: Fluid-Electrolyte Osmoregulation (2-Compartment Gastric -> ECF <-> ICF) ---
  if (dt_s > 0.0f) {
    oropharyngeal_relief_01_ = exp_approach(oropharyngeal_relief_01_, 0.0f, dt_s, 10.0f, 240.0f);
    if (gastric_water_ml_ > 0.001f) {
      // Splanchnic blood diversion during heavy exertion slows gastric water absorption modestly.
      const float gastric_tau = 420.0f * (1.0f + 0.55f * clamp01((base_met - 3.5f) / 8.0f));
      const float absorbed = gastric_water_ml_ * (1.0f - std::exp(-dt_s / gastric_tau));
      gastric_water_ml_ = std::max(0.0f, gastric_water_ml_ - absorbed);
      ecf_water_delta_ml_ += absorbed;
    }
    const float resp_water_ml_min = clampf(
        0.028f * std::max(4.0f, state_.resp.minute_ventilation_l_min) * (1.10f - 0.70f * humidity_01), 0.10f, 3.5f);
    const float loss_ml =
        (state_.thermo.sweat_rate_ml_min + resp_water_ml_min + state_.osmo.urine_production_ml_min) * (dt_s / 60.0f);
    ecf_water_delta_ml_ -= loss_ml;
    state_.osmo.cumulative_water_loss_ml += loss_ml;

    const float shift_icf = (ecf_water_delta_ml_ * 1.80f - icf_water_delta_ml_) * 0.36f * (1.0f - std::exp(-dt_s / 2400.0f));
    ecf_water_delta_ml_ = clampf(ecf_water_delta_ml_ - shift_icf, -0.18f * ecf_ref_ml_, 0.14f * ecf_ref_ml_);
    icf_water_delta_ml_ = clampf(icf_water_delta_ml_ + shift_icf, -0.324f * ecf_ref_ml_, 0.252f * ecf_ref_ml_);
  }
  // Hypotension (MAP < 72 mmHg) reinforces baroreceptor-mediated ADH water conservation.
  const float hypotensive_raas_ml = std::max(0.0f, 72.0f - state_.cardio.map_mmhg) * 28.0f;
  sync_derived_osmolality_and_renal(age_01, std::max(blood_loss_ml, hypotensive_raas_ml), dt_s, false);

  // --- Loop 7: Postural Micro-Sway, Stance Weight-Shifting & Prolonged-Posture Stiffness ---
  const bool upright_standing = (eff_posture == PostureMode::Standing) && !in.moving_or_walking;
  const bool static_seated = (eff_posture == PostureMode::Sitting) && !in.moving_or_walking;
  if (upright_standing) {
    const float calm_steadiness = 1.0f - 0.16f * state_.resp.paced_breathing_vagal_boost_01;
    const float amp_mod = (1.0f + 1.85f * state_.cardio.orthostatic_dizziness_01 +
                           0.65f * state_.sleep.adenosine_sleep_pressure_01 +
                           0.55f * state_.thermo.shiver_intensity_01 + 0.35f * age_01) * calm_steadiness;
    state_.posture.sway_x_mm =
        (2.1f * std::sin(kTwoPi * 0.21f * elapsed_s_) + 0.9f * std::sin(kTwoPi * 0.53f * elapsed_s_ + 1.1f)) * amp_mod;
    state_.posture.sway_z_mm =
        (3.4f * std::cos(kTwoPi * 0.17f * elapsed_s_ + 0.4f) + 1.3f * std::sin(kTwoPi * 0.43f * elapsed_s_ + 2.3f)) * amp_mod;
    // Older adults (75-95y) engage protective steadying pause slightly earlier on orthostatic dizziness.
    const float pause_lo = lerpf(0.25f, 0.16f, age_01);
    const float pause_hi = lerpf(0.70f, 0.54f, age_01);
    state_.posture.postural_sway_pause_01 = smoothstep01(pause_lo, pause_hi, state_.cardio.orthostatic_dizziness_01);

    // Rising stiffness, pressure ischemia, or awake diuresis accelerates conscious weight-shifting.
    const float shift_rate = 1.0f + 0.35f * state_.posture.posture_stiffness_01 + 0.28f * diuresis_restless;
    stance_shift_timer_s_ += dt_s * shift_rate;
    if (stance_shift_timer_s_ >= stance_shift_interval_s_) {
      stance_shift_timer_s_ = std::fmod(stance_shift_timer_s_, stance_shift_interval_s_);
      stance_target_lr_ = (stance_target_lr_ >= 0.0f) ? -0.62f : 0.62f;
      stance_shift_interval_s_ = 30.0f + 5.0f * std::sin(elapsed_s_ * 0.07f);
    }
    stance_current_lr_ = exp_approach(stance_current_lr_, stance_target_lr_, dt_s, 1.8f, 1.8f);
    state_.posture.stance_bias_lr = clampf(stance_current_lr_, -1.0f, 1.0f);
  } else {
    state_.posture.sway_x_mm = static_seated ? (0.35f * std::sin(kTwoPi * 0.19f * elapsed_s_)) : 0.0f;
    state_.posture.sway_z_mm = static_seated ? (0.55f * std::cos(kTwoPi * 0.15f * elapsed_s_)) : 0.0f;
    state_.posture.postural_sway_pause_01 = 0.0f;
    stance_current_lr_ = exp_approach(stance_current_lr_, 0.0f, dt_s, 1.8f, 1.8f);
    state_.posture.stance_bias_lr = stance_current_lr_;
  }

  const float gaze_calm = 1.0f - 0.22f * state_.resp.paced_breathing_vagal_boost_01;
  state_.posture.micro_gaze_yaw_deg = sleeping ? 0.0f
      : ((0.95f * std::sin(kTwoPi * 0.31f * elapsed_s_) + 0.45f * std::sin(kTwoPi * 1.13f * elapsed_s_ + 0.7f)) * gaze_calm);
  state_.posture.micro_gaze_pitch_deg = sleeping ? 0.0f
      : ((0.65f * std::cos(kTwoPi * 0.27f * elapsed_s_ + 0.5f) + 0.30f * std::sin(kTwoPi * 0.97f * elapsed_s_ + 1.9f)) * gaze_calm);

  if (in.voluntary_stretch_trigger) {
    state_.posture.stationary_duration_s = 0.0f;
    state_.posture.posture_stiffness_01 = 0.0f;
    state_.posture.stretch_urge_01 = 0.0f;
  } else if (in.moving_or_walking || sleeping || time_since_posture_change_s_ < 0.5f) {
    state_.posture.stationary_duration_s = std::max(0.0f, state_.posture.stationary_duration_s - 4.0f * dt_s);
    state_.posture.posture_stiffness_01 = exp_approach(state_.posture.posture_stiffness_01, 0.0f, dt_s, 10.0f, 30.0f);
    state_.posture.stretch_urge_01 = exp_approach(state_.posture.stretch_urge_01, 0.0f, dt_s, 10.0f, 30.0f);
  } else if (upright_standing || static_seated) {
    state_.posture.stationary_duration_s += dt_s;
    const float shower_soften = 1.0f - 0.35f * thermal_prof.warm_shower_relax_01;
    state_.posture.posture_stiffness_01 = clamp01(
        smoothstep01(900.0f, 2700.0f, state_.posture.stationary_duration_s) *
        (1.0f + 0.25f * age_01) * shower_soften);
    const float ischemia_boost = 0.14f * state_.cardio.orthostatic_dizziness_01 + 0.10f * age_01 * smoothstep01(600.0f, 1800.0f, state_.posture.stationary_duration_s);
    state_.posture.stretch_urge_01 = clamp01(
        smoothstep01(1200.0f, 2400.0f, state_.posture.stationary_duration_s) * shower_soften + ischemia_boost);
  }

  // --- Loop 10 (Continued): Eyelid Droop & Spontaneous Yawning ---
  // Conscious anti-drowsiness countermeasures (cold face splash, stretch, bright light) transiently lift alertness.
  const float conscious_alert_counter =
      0.18f * diving_state_ + (in.voluntary_stretch_trigger ? 0.16f : 0.0f) +
      0.08f * smoothstep01(800.0f, 8000.0f, lux);
  const float drowsiness = clamp01(
      0.78f * state_.sleep.adenosine_sleep_pressure_01 + 0.32f * state_.sleep.melatonin_01 -
      0.24f * state_.autonomic.adrenaline_01 - 0.14f * std::max(0.0f, state_.autonomic.sympathetic_tone_01 - 0.25f) -
      conscious_alert_counter);
  if (sleeping) {
    state_.sleep.eyelid_droop_01 = 1.0f;
    state_.sleep.yawn_rate_per_hour = 0.0f;
    state_.sleep.yawn_pulse_01 = 0.0f;
    yawn_active_rem_s_ = 0.0f;
  } else {
    state_.sleep.eyelid_droop_01 =
        exp_approach(state_.sleep.eyelid_droop_01, smoothstep01(0.16f, 0.85f, drowsiness) * 0.88f, dt_s, 8.0f, 6.0f);
    const float brain_warm_cue = smoothstep01(36.85f, 37.65f, state_.thermo.core_temp_c);
    state_.sleep.yawn_rate_per_hour = clampf(
        (0.35f + 7.5f * std::pow(state_.sleep.adenosine_sleep_pressure_01, 1.65f) +
             2.4f * state_.sleep.melatonin_01 + 1.8f * brain_warm_cue) *
            (1.0f - 0.25f * clamp01(conscious_alert_counter)),
        0.2f, 16.0f);
    yawn_active_rem_s_ = std::max(0.0f, yawn_active_rem_s_ - dt_s);
    yawn_accum_ += state_.sleep.yawn_rate_per_hour * (dt_s / 3600.0f);
    if (yawn_accum_ >= 1.0f) {
      const uint32_t ny = static_cast<uint32_t>(std::floor(yawn_accum_));
      yawn_accum_ -= static_cast<float>(ny);
      state_.sleep.yawn_count += ny;
      state_.sleep.yawn_trigger = true;
      yawn_active_rem_s_ = 5.5f;
    }
    state_.sleep.yawn_pulse_01 = (yawn_active_rem_s_ > 0.0f) ? std::sin(kPi * (yawn_active_rem_s_ / 5.5f)) : 0.0f;
  }
}

// --- Cross-Module Coupling Adapters ---

AutonomicArousalInput couple_to_autonomic_arousal_input(
    const SelfRegulationInput& reg_in, const SelfRegulationSnapshot& snap, const AutonomicArousalInput& base) noexcept {
  AutonomicArousalInput out = base;
  out.age_years = clampf(snap.evaluated_age_years, 18.0f, 95.0f);
  out.sex = snap.evaluated_sex;
  out.ambient_temp_c = clampf(reg_in.ambient_temp_c, 5.0f, 40.0f);
  out.hydration_01 = clamp01(snap.osmo.hydration_01);
  // Conscious slow vagal breathing or severe pain/cold dampens acute unmodulated arousal drive slightly.
  const float calm_mod = 1.0f - 0.15f * snap.resp.paced_breathing_vagal_boost_01 - 0.20f * snap.nociception.acute_pain_01;
  out.arousal_01 = clamp01(std::max(base.arousal_01, reg_in.autonomic_arousal_01 * clampf(calm_mod, 0.55f, 1.0f)));
  return out;
}

BioFluidPhysiologyInput couple_to_biofluid_input(
    const SelfRegulationInput& reg_in, const SelfRegulationSnapshot& snap, const BioFluidPhysiologyInput& base) noexcept {
  BioFluidPhysiologyInput out = base;
  const float met_ex = (reg_in.metabolic_met - 1.15f) / 10.0f + 0.18f * snap.thermo.shiver_intensity_01;
  out.exertion_01 = clamp01(std::max(base.exertion_01, met_ex));
  out.hydration_01 = clamp01(snap.osmo.hydration_01);
  out.ambient_temp_c = clampf(reg_in.ambient_temp_c, -30.0f, 55.0f);
  out.rhinitis_severity_01 = clamp01(std::max({base.rhinitis_severity_01, reg_in.nasal_irritant_01,
                                               0.65f * snap.airway.sneeze_aerosol_burst_01}));
  out.crying_intensity_01 = clamp01(std::max({base.crying_intensity_01, reg_in.emotional_crying_01, snap.ocular.tear_overflow_01}));
  const float saliva_hyd = clamp01(snap.airway.saliva_rate_ml_min / 0.65f);
  out.oral_hydration_01 = clamp01(0.25f + 0.50f * snap.osmo.hydration_01 + 0.25f * saliva_hyd);
  out.blood_loss_ml = clampf(std::max(base.blood_loss_ml, reg_in.acute_blood_loss_ml), 0.0f, 3200.0f);
  return out;
}

void apply_to_systemic_hemodynamics(const SelfRegulationSnapshot& snap, SystemicVascularState& vascular) noexcept {
  const float max_hr = std::max(115.0f, 208.0f - 0.7f * snap.evaluated_age_years);
  vascular.heart_rate_bpm = clampf(snap.cardio.heart_rate_bpm, 38.0f, max_hr);
  vascular.systolic_bp_mmhg = clampf(snap.cardio.systolic_bp_mmhg, 55.0f, 225.0f);
  vascular.diastolic_bp_mmhg = clampf(snap.cardio.diastolic_bp_mmhg, 32.0f, 130.0f);
  vascular.map_mmhg = clampf(snap.cardio.map_mmhg, 42.0f, 165.0f);
  vascular.cardiac_output_l_min = clampf(snap.cardio.cardiac_output_l_min, 1.5f, 24.0f);
  vascular.stroke_volume_ml = (vascular.cardiac_output_l_min * 1000.0f) / std::max(38.0f, vascular.heart_rate_bpm);
  vascular.systemic_vascular_resistance_wood =
      (vascular.map_mmhg - vascular.central_venous_pressure_mmhg) / std::max(0.5f, vascular.cardiac_output_l_min);

  // Redistribute regional vascular beds by thermoregulation, metabolic exertion & diving-reflex conservation.
  const float met_ratio = clampf(snap.thermo.metabolic_heat_w / std::max(45.0f, snap.thermo.basal_metabolic_w), 1.0f, 12.0f);
  const float ex_01 = clamp01((met_ratio - 1.2f) / 6.5f);
  const float dive_conserve = clamp01(snap.cardio.diving_reflex_01);
  vascular.beds.cutaneous_wall_ml_min = std::max(35.0f, 290.0f * clampf(snap.thermo.skin_blood_flow_scale, 0.12f, 6.0f));
  vascular.beds.lower_limb_ml_min = std::max(180.0f, vascular.beds.lower_limb_ml_min * (1.0f + 2.4f * ex_01) * (1.0f - 0.30f * dive_conserve));
  vascular.beds.upper_limb_ml_min = std::max(90.0f, vascular.beds.upper_limb_ml_min * (1.0f + 1.6f * ex_01) * (1.0f - 0.25f * dive_conserve));
  vascular.beds.splanchnic_hepatic_ml_min = std::max(320.0f, vascular.beds.splanchnic_hepatic_ml_min * (1.0f - 0.42f * ex_01) * (1.0f - 0.25f * dive_conserve));
  vascular.beds.coronary_ml_min = std::max(180.0f, vascular.beds.coronary_ml_min * (1.0f + 1.8f * ex_01));

  float* bed_ptrs[8] = {
      &vascular.beds.cerebral_ml_min, &vascular.beds.coronary_ml_min,
      &vascular.beds.splanchnic_hepatic_ml_min, &vascular.beds.renal_ml_min,
      &vascular.beds.upper_limb_ml_min, &vascular.beds.lower_limb_ml_min,
      &vascular.beds.pelvic_visceral_ml_min, &vascular.beds.cutaneous_wall_ml_min,
  };
  float sum_beds = 0.0f;
  for (float* bp : bed_ptrs) sum_beds += std::max(0.0f, *bp);
  const float target_co_ml = vascular.cardiac_output_l_min * 1000.0f;
  if (sum_beds > 1e-3f) {
    const float sc = target_co_ml / sum_beds;
    for (float* bp : bed_ptrs) *bp = std::max(0.0f, *bp) * sc;
  }
  vascular.beds.total_flow_ml_min = target_co_ml;
}

void sync_to_body_genome_physiology(const SelfRegulationSnapshot& snap, PhysiologicalState& genome_phys) noexcept {
  genome_phys.core_temperature_c = static_cast<double>(clampf(snap.thermo.core_temp_c, 30.0f, 42.5f));
  genome_phys.metabolic_exertion_w = static_cast<double>(clampf(snap.thermo.metabolic_heat_w, 40.0f, 1600.0f));
  genome_phys.sweat_rate_g_per_min = static_cast<double>(clampf(snap.thermo.sweat_rate_ml_min, 0.0f, 35.0f));
  genome_phys.dermal_blood_volume_fraction =
      static_cast<double>(clampf(0.02f * snap.thermo.skin_blood_flow_scale, 0.004f, 0.12f));
}

}  // namespace bs::physiology
