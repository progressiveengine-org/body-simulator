// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/complete_human_self_regulation.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMaxSubstepS = 10.0f;

[[nodiscard]] inline float sanitize_clamp(float value, float lo, float hi, float fallback) noexcept {
  return std::isfinite(value) ? std::clamp(value, lo, hi) : fallback;
}

[[nodiscard]] inline float clamp_adult_age(float age_years) noexcept {
  return sanitize_clamp(
      age_years, static_cast<float>(kMinAdultAgeYears), static_cast<float>(kMaxAdultAgeYears), 23.0f);
}

[[nodiscard]] inline float adult_age_norm_01(float age_years) noexcept {
  return (clamp_adult_age(age_years) - 18.0f) / (95.0f - 18.0f);
}

[[nodiscard]] inline float exp_approach(float current, float target, float dt_s, float tau_s) noexcept {
  if (dt_s <= 0.0f || !std::isfinite(dt_s)) return current;
  if (tau_s <= 1e-6f) return target;
  return current + (target - current) * (1.0f - std::exp(-dt_s / tau_s));
}

/// Smooth C-infinity algebraic clamp in log space preventing sharp kinks at plateau limits.
[[nodiscard]] inline float smooth_clamp(float u, float u_min, float u_max, float width) noexcept {
  const float w2 = width * width;
  const float d_lo = u - u_min;
  const float lo = 0.5f * ((u + u_min) + std::sqrt(d_lo * d_lo + w2));
  const float d_hi = lo - u_max;
  return 0.5f * ((lo + u_max) - std::sqrt(d_hi * d_hi + w2));
}

[[nodiscard]] inline SleepDecubitusSide next_sleep_side(SleepDecubitusSide cur) noexcept {
  switch (cur) {
    case SleepDecubitusSide::LeftLateral: return SleepDecubitusSide::Supine;
    case SleepDecubitusSide::Supine: return SleepDecubitusSide::RightLateral;
    case SleepDecubitusSide::RightLateral: return SleepDecubitusSide::LeftLateral;
    case SleepDecubitusSide::Prone: return SleepDecubitusSide::LeftLateral;
  }
  return SleepDecubitusSide::LeftLateral;
}

[[nodiscard]] inline float compute_nasal_resistance_pa_s_l(float mucus_ml) noexcept {
  const float clamped = sanitize_clamp(mucus_ml, 0.0f, 5.0f, 0.10f);
  const float r_rel = 1.0f - std::clamp(clamped / 3.85f, 0.0f, 0.52f);
  const float r2 = r_rel * r_rel;
  return std::clamp(0.20f / std::max(0.05f, r2 * r2), 0.18f, 2.25f);
}

inline void sync_nasal_resistance(ClearingReflexState& clr) noexcept {
  clr.nasal_airflow_resistance_pa_s_l = compute_nasal_resistance_pa_s_l(clr.nasal_mucus_volume_ml);
  clr.nasal_obstruction_01 =
      std::clamp((clr.nasal_airflow_resistance_pa_s_l - 0.20f) / 1.50f, 0.0f, 1.0f);
}

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// Burger et al. (2002) adult female estrogen trajectory across 18..95y.
[[nodiscard]] inline float resolve_adult_estrogen_01(
    float age_years, BiologicalSex sex, float override_01) noexcept {
  if (std::isfinite(override_01) && override_01 >= 0.0f) return std::clamp(override_01, 0.0f, 1.0f);
  if (sex != BiologicalSex::Female) return 0.12f;
  const float age = clamp_adult_age(age_years);
  const float pre_menopause = 1.0f / (1.0f + std::exp((age - 51.0f) / 2.8f));
  return std::clamp(0.14f + 0.80f * pre_menopause, 0.12f, 0.96f);
}
#endif

void push_allostatic_action(
    AllostasisPlan& plan, AllostaticActionKind kind, float priority_01, float target_value) noexcept {
  if (kind == AllostaticActionKind::None || plan.action_count >= kMaxAllostaticActions) return;
  plan.actions[plan.action_count++] =
      AllostaticActionItem{kind, std::clamp(priority_01, 0.0f, 1.0f), target_value};
}

/// Adult age-adaptive compensatory pacing & balance caution profile (prominent at 75..95y).
struct AgePacingProfile {
  float bladder_pre_iap_ml = 140.0f;     // Preventive toilet threshold before high-IAP activity
  float bladder_pre_transit_ml = 165.0f; // Preventive toilet threshold before workout/commute
  float bladder_pre_sleep_ml = 100.0f;   // Preventive nocturia void threshold before sleep
  float brac_break_thresh_01 = 0.60f;    // Earlier ultradian pacing/balance break urge threshold
  float focus_cap_min = 80.0f;           // Shorter sustained focus ceiling for 90y pacing safety
  float cold_clo_margin = 0.0f;          // Extra protective layering margin for elderly cold defense
  float bedroom_target_c = 18.5f;        // Slightly warmer sleep floor for older adults
  float hydration_trigger_01 = 0.78f;    // Compensates blunted geriatric thirst perception
  float sleep_ischemia_tau_s = 2350.0f;  // Faster capillary pressure-relief turning on fragile skin
  float cramp_age_risk = 0.0f;           // Elevated nocturnal/fatigue calf-cramp susceptibility
  float valsalva_strain_cap = 0.85f;     // Gentle pelvic-floor release cap protecting 90y MAP
};

[[nodiscard]] inline AgePacingProfile evaluate_age_pacing_profile(float age_01) noexcept {
  const float a = std::clamp(age_01, 0.0f, 1.0f);
  const float elder = std::clamp((a - 0.55f) / 0.45f, 0.0f, 1.0f);  // Ramps smoothly 60..95y
  AgePacingProfile p{};
  p.bladder_pre_iap_ml = 140.0f - 24.0f * a;
  p.bladder_pre_transit_ml = 165.0f - 26.0f * a;
  p.bladder_pre_sleep_ml = 100.0f - 22.0f * elder;
  p.brac_break_thresh_01 = 0.60f - 0.14f * elder;
  p.focus_cap_min = 80.0f - 18.0f * elder;
  p.cold_clo_margin = 0.20f * elder;
  p.bedroom_target_c = 18.5f + 1.2f * elder;
  p.hydration_trigger_01 = 0.78f + 0.05f * elder;
  p.sleep_ischemia_tau_s = 2350.0f - 420.0f * a;
  p.cramp_age_risk = 0.12f * elder;
  p.valsalva_strain_cap = 0.85f - 0.14f * elder;
  return p;
}

/// Voluntary pelvic-floor Kegel holding vs seated Valsalva coordination during elimination/flatus.
struct PelvicFloorCoordination {
  float kegel_hold_tone_01 = 0.0f;     // Conscious external sphincter / puborectalis hold in public
  float iap_reflux_coupling = 0.0f;    // Abdominal tension spillover into supine acid reflux
  float private_release_frac = 0.80f;  // Coordinated seated/upright release efficiency
  bool should_hold_public = false;
  bool should_release_private = false;
};

[[nodiscard]] inline PelvicFloorCoordination evaluate_pelvic_floor_control(
    float flatus_urge_01, float privacy_01, bool allow_auto_private,
    GiPostureKind posture, const AgePacingProfile& age_p) noexcept {
  PelvicFloorCoordination pf{};
  if (privacy_01 < 0.55f) {
    pf.should_hold_public = true;
    pf.kegel_hold_tone_01 = std::clamp(flatus_urge_01 * (1.0f - privacy_01) * 1.45f, 0.0f, 1.0f);
    pf.iap_reflux_coupling = 0.10f * std::clamp((pf.kegel_hold_tone_01 - 0.45f) / 0.55f, 0.0f, 1.0f);
  } else if (allow_auto_private && privacy_01 >= 0.70f && flatus_urge_01 >= 0.45f) {
    pf.should_release_private = true;
    const bool seated_or_upright = (posture == GiPostureKind::Sitting || posture == GiPostureKind::Upright);
    pf.private_release_frac = std::clamp(seated_or_upright ? age_p.valsalva_strain_cap : 0.74f, 0.55f, 0.88f);
  }
  return pf;
}

}  // namespace

bool AllostasisPlan::has_action(AllostaticActionKind kind) const noexcept {
  for (uint8_t i = 0u; i < action_count && i < kMaxAllostaticActions; ++i) {
    if (actions[i].kind == kind) return true;
  }
  return false;
}

OrganAutoregulationState evaluate_organ_autoregulation(
    const OrganAutoregulationInput& in) noexcept {
  OrganAutoregulationState out{};

  const float age = clamp_adult_age(in.age_years);
  const float age_01 = adult_age_norm_01(age);
  const float map = sanitize_clamp(in.map_mmhg, 35.0f, 220.0f, 90.0f);
  const float icp = sanitize_clamp(in.icp_mmhg, 4.0f, 35.0f, 10.0f);
  const float paco2 = sanitize_clamp(in.paco2_mmhg, 20.0f, 75.0f, 40.0f);
  const float pao2_alv = sanitize_clamp(in.pao2_alveolar_mmhg, 35.0f, 150.0f, 100.0f);
  const float ex_in = sanitize_clamp(in.exercise_intensity_01, 0.0f, 1.0f, 0.0f);
  const float met = sanitize_clamp(in.metabolic_met, 0.85f, 18.0f, 1.15f);
  const float hr = sanitize_clamp(in.heart_rate_bpm, 40.0f, 205.0f, 68.0f);
  const float sbp = sanitize_clamp(in.systolic_bp_mmhg, 65.0f, 230.0f, 116.0f);
  const float prandial = sanitize_clamp(in.prandial_state_01, 0.0f, 1.0f, 0.15f);
  const float hydration = sanitize_clamp(in.hydration_01, 0.0f, 1.0f, 0.70f);

  // Unified exercise intensity [0..1] combining explicit intensity and MET load.
  const float ex_from_met = std::clamp((met - 1.15f) / 13.85f, 0.0f, 1.0f);
  const float ex = std::max(ex_in, ex_from_met);

  // -------------------------------------------------------------------------
  // 1. Cerebral Autoregulation (Bayliss myogenic plateau MAP 60..150 + PaCO2)
  // -------------------------------------------------------------------------
  const float cpp = std::max(5.0f, map - icp);
  // Subtle physiological age shift in cerebral baseline (~50.0 at 23y -> ~45.8 at 95y)
  const float cbf_base = 50.0f * (1.0f - 0.09f * std::max(0.0f, age - 23.0f) / 72.0f);
  const float l_low_map = 60.0f + 4.0f * age_01;
  const float l_high_map = 150.0f + 8.0f * age_01;
  const float cpp_low = std::max(15.0f, l_low_map - icp);
  const float cpp_high = std::max(cpp_low + 20.0f, l_high_map - icp);

  const float u_c = std::log(1.0f / cpp);
  const float u_c_min = std::log(1.0f / cpp_high);
  const float u_c_max = std::log(1.0f / cpp_low);
  const float u_c_clamped = smooth_clamp(u_c, u_c_min, u_c_max, 0.024f);
  const float g_myo_c = std::exp(u_c_clamped);

  // PaCO2 cerebrovascular reactivity (~3.5%/mmHg around 40 mmHg, saturating smoothly)
  const float co2_factor = 1.0f + 0.62f * std::tanh((paco2 - 40.0f) / 18.0f);
  const float cbf_raw = cbf_base * cpp * g_myo_c * co2_factor;

  out.cerebral_perfusion_pressure_mmhg = cpp;
  out.cbf_ml_100g_min = std::clamp(cbf_raw, 12.0f, 120.0f);
  // Adult brain mass ~1350 g (13.5 * 100g), mildly sex-scaled
  const float brain_100g = (in.sex == BiologicalSex::Male) ? 14.0f : 13.2f;
  out.cerebral_blood_flow_ml_min = out.cbf_ml_100g_min * brain_100g;
  // Myogenic arteriolar constriction tone: 0 at maximal dilation (MAP <= 60), 1 at MAP >= 150
  out.cerebral_arteriolar_tone_01 =
      std::clamp((u_c_max - u_c_clamped) / std::max(1e-4f, u_c_max - u_c_min), 0.0f, 1.0f);
  out.cerebral_autoreg_intact = (map >= l_low_map && map <= l_high_map);

  // -------------------------------------------------------------------------
  // 2. Renal Tubuloglomerular Feedback (TGF) & Myogenic Plateau (MAP 80..180)
  // -------------------------------------------------------------------------
  const float gfr_age_decline = std::max(0.0f, age - 40.0f) * 0.62f;
  const float gfr_base = std::max(60.0f, 105.0f - gfr_age_decline);
  constexpr float kOpposingGlomerularMmhg = 36.0f;  // Bowman + oncotic pressure
  const float p_filt = std::max(2.0f, map - kOpposingGlomerularMmhg);
  const float p_filt_low = 80.0f - kOpposingGlomerularMmhg;
  const float p_filt_high = 180.0f - kOpposingGlomerularMmhg;

  const float u_r = std::log(1.0f / p_filt);
  const float u_r_min = std::log(1.0f / p_filt_high);
  const float u_r_max = std::log(1.0f / p_filt_low);
  const float u_r_clamped = smooth_clamp(u_r, u_r_min, u_r_max, 0.022f);
  const float g_tgf = std::exp(u_r_clamped);

  // Sympathetic exercise shunt lowers RBF up to ~32%, while efferent Ang-II preserves GFR
  const float symp_renal_rbf_scale = 1.0f - 0.32f * ex;
  const float symp_gfr_scale = 1.0f - 0.10f * ex - 0.08f * (1.0f - hydration);
  const float gfr_raw = gfr_base * p_filt * g_tgf * std::max(0.75f, symp_gfr_scale);

  out.renal_gfr_ml_min = std::clamp(gfr_raw, 5.0f, 165.0f);
  const float rbf_base = (1120.0f - 280.0f * age_01) * (p_filt * g_tgf);
  out.renal_blood_flow_ml_min = std::clamp(rbf_base * symp_renal_rbf_scale, 120.0f, 1700.0f);
  out.renal_tgf_afferent_tone_01 =
      std::clamp((u_r_max - u_r_clamped) / std::max(1e-4f, u_r_max - u_r_min), 0.0f, 1.0f);
  out.renal_autoreg_intact = (map >= 80.0f && map <= 180.0f);

  // 3. Active Skeletal Muscle Functional Hyperemia (warm-up efficiency + peak) vs GI Splanchnic Shunt
  const float warmup_eff = (ex >= 0.12f && ex <= 0.48f) ? (1.0f + 0.06f * std::clamp((hydration - 0.65f) / 0.35f, 0.0f, 1.0f)) : 1.0f;
  const float muscle_mult = (1.0f + 15.0f * std::pow(ex, 1.12f)) * warmup_eff;
  const float sex_muscle_scale = (in.sex == BiologicalSex::Male) ? 1.12f : 1.00f;
  const float age_muscle_scale = 1.0f - 0.18f * age_01;
  const float resting_muscle_flow = 820.0f * sex_muscle_scale * age_muscle_scale;
  const float pressure_delivery = std::clamp(map / 70.0f, 0.45f, 1.05f);

  out.muscle_flow_multiplier = std::clamp(muscle_mult, 1.0f, 16.0f);
  out.skeletal_muscle_flow_ml_min =
      resting_muscle_flow * out.muscle_flow_multiplier * std::min(1.0f, pressure_delivery);

  // Splanchnic bed: postprandial hyperemia at rest, up to -55% sympathetic shunt at peak work
  const float prandial_boost = 1.0f + 0.30f * prandial * (1.0f - 0.85f * ex);
  const float shunt_red = std::clamp(0.55f * std::pow(ex, 1.08f), 0.0f, 0.55f);
  const float splanchnic_base = 1300.0f * prandial_boost * std::min(1.0f, pressure_delivery);

  out.splanchnic_shunt_reduction_01 = shunt_red;
  out.splanchnic_flow_ml_min = std::clamp(splanchnic_base * (1.0f - shunt_red), 280.0f, 2200.0f);

  // -------------------------------------------------------------------------
  // 4. Hypoxic Pulmonary Vasoconstriction (HPV) & Coronary Metabolic Dilation
  // -------------------------------------------------------------------------
  const float hpv_raw = 1.0f / (1.0f + std::exp((pao2_alv - 62.0f) / 7.2f));
  out.hpv_vasoconstriction_01 = std::clamp((hpv_raw - 0.005f) / 0.995f, 0.0f, 1.0f);
  out.pulmonary_vascular_resistance_wood = 1.25f + 2.65f * out.hpv_vasoconstriction_01;
  out.mean_pap_mmhg = 14.2f + 19.5f * out.hpv_vasoconstriction_01 + 2.5f * ex;

  // Coronary perfusion follows myocardial metabolic demand (RPP / exercise) within CFR limit
  const float rpp_ratio = (hr * sbp) / (68.0f * 116.0f);
  const float myo_demand = std::max(rpp_ratio, 1.0f + 3.45f * ex);
  const float cfr_max = std::clamp(4.80f - 1.45f * age_01, 2.80f, 4.90f);
  // Coronary autoregulation preserves flow across MAP 60..140 mmHg
  const float coronary_p_factor = std::clamp((map - 25.0f) / 38.0f, 0.45f, 1.0f);
  const float cor_ratio = std::clamp(myo_demand, 0.70f, cfr_max) * coronary_p_factor;
  constexpr float kRestingCoronaryMlMin = 240.0f;

  out.coronary_flow_reserve_ratio = cor_ratio;
  out.coronary_flow_ml_min = kRestingCoronaryMlMin * cor_ratio;

  return out;
}

OrganAutoregulationState evaluate_organ_autoregulation(
    const BodyGenome& genome,
    const OrganAutoregulationInput& in) noexcept {
  OrganAutoregulationInput synced = in;
  synced.age_years = clamp_adult_age(static_cast<float>(genome.age_years));
  synced.sex = genome.sex;
  return evaluate_organ_autoregulation(synced);
}

AllostasisPlan evaluate_allostatic_actions(const AllostasisPlanInput& in) noexcept {
  AllostasisPlan plan{};
  const float age = clamp_adult_age(in.age_years);
  const float age_01 = adult_age_norm_01(age);
  const AgePacingProfile age_p = evaluate_age_pacing_profile(age_01);
  const float lead_min = sanitize_clamp(in.minutes_until_activity, 0.0f, 180.0f, 15.0f);
  const float bladder_ml = sanitize_clamp(in.bladder_volume_ml, 0.0f, 700.0f, 80.0f);
  const float hydration = sanitize_clamp(in.hydration_01, 0.0f, 1.0f, 0.72f);
  const float hours_brush = sanitize_clamp(in.oral_hygiene_hours_since_brush, 0.0f, 48.0f, 3.0f);
  const float oral_ph = sanitize_clamp(in.oral_ph, 4.5f, 7.6f, 6.95f);
  const float amb_temp = sanitize_clamp(in.ambient_temp_c, -35.0f, 45.0f, 21.5f);
  const float forecast_temp = sanitize_clamp(in.forecast_ambient_temp_c, -35.0f, 45.0f, amb_temp);
  const float clo = sanitize_clamp(in.clothing_clo, 0.0f, 3.5f, 0.65f);
  const float bedroom_temp = sanitize_clamp(in.bedroom_temp_c, 10.0f, 35.0f, 19.0f);
  const float duvet_tog = sanitize_clamp(in.duvet_tog, 1.0f, 15.0f, 7.5f);
  const float tod_h = sanitize_clamp(in.time_of_day_hours, 0.0f, 24.0f, 14.0f);
  const float brac_urge = sanitize_clamp(in.ultradian_micro_break_urge_01, 0.0f, 1.0f, 0.0f);

  plan.recommended_target_clo = clo;
  plan.recommended_bedroom_temp_c = age_p.bedroom_target_c;

  // 1. Pre-activity preventive toilet voiding (age-adaptive 90y reserve & high-IAP gymnastics protection)
  const bool high_iap_activity = (in.upcoming_activity == UpcomingActivityKind::GymnasticsOrSplitsInversion);
  const bool athletic_activity = high_iap_activity || (in.upcoming_activity == UpcomingActivityKind::IntenseWorkout);
  const bool active_or_transit = athletic_activity || (in.upcoming_activity == UpcomingActivityKind::LongCommuteOrMeeting);
  const float pre_act_thresh = high_iap_activity ? age_p.bladder_pre_iap_ml : age_p.bladder_pre_transit_ml;
  if (active_or_transit && lead_min <= 45.0f && bladder_ml > pre_act_thresh) {
    plan.pre_activity_toilet_void = true;
    push_allostatic_action(plan, AllostaticActionKind::PreActivityToiletVoid, high_iap_activity ? 0.94f : 0.82f, bladder_ml);
  }

  // 2. Conscious pre-workout / electrolyte hydration (scales with warm ambient sweat loss & elderly thirst)
  if (athletic_activity && lead_min <= 60.0f && hydration < age_p.hydration_trigger_01) {
    plan.pre_workout_hydration = true;
    const float warm_sweat_bonus_ml = std::max(0.0f, amb_temp - 23.0f) * 14.0f;
    plan.recommended_prehydrate_ml = std::clamp((0.84f - hydration) * 950.0f + warm_sweat_bonus_ml, 180.0f, 550.0f);
    push_allostatic_action(plan, AllostaticActionKind::PreWorkoutHydration, 0.84f, plan.recommended_prehydrate_ml);
  }

  // 3. Pre-sleep & late-evening circadian wind-down (nocturia void, oral hygiene, thermal room setup)
  const bool late_evening = (tod_h >= 21.0f || tod_h <= 2.0f);
  if (in.upcoming_activity == UpcomingActivityKind::GoingToSleep && lead_min <= 45.0f) {
    if (bladder_ml > age_p.bladder_pre_sleep_ml) {
      plan.pre_sleep_preventive_toilet = true;
      push_allostatic_action(plan, AllostaticActionKind::PreSleepPreventiveToilet, late_evening ? 0.91f : 0.88f, bladder_ml);
    }
    if (hours_brush >= 4.0f || oral_ph < 6.60f) {
      plan.pre_sleep_brush_teeth = true;
      const float oral_prio = (oral_ph < 6.20f) ? 0.86f : 0.80f;
      push_allostatic_action(plan, AllostaticActionKind::PreSleepBrushTeeth, oral_prio, hours_brush);
    }
    const bool bedroom_too_warm = (bedroom_temp > age_p.bedroom_target_c + 2.0f) || (bedroom_temp > 19.2f && duvet_tog > 9.5f);
    const bool bedroom_too_cold = (bedroom_temp < age_p.bedroom_target_c - 2.0f) && (duvet_tog < 7.0f);
    if (bedroom_too_warm || bedroom_too_cold) {
      plan.pre_sleep_thermal_adjustment = true;
      plan.recommended_bedroom_temp_c = age_p.bedroom_target_c;
      push_allostatic_action(plan, AllostaticActionKind::PreSleepThermalRoomAdjustment, 0.74f, age_p.bedroom_target_c);
    }
  }

  // 4. Pre-cold proactive layering (adds elderly 90y cold-defense margin BEFORE shivering starts)
  const float expected_cold_temp =
      (in.upcoming_activity == UpcomingActivityKind::OutdoorColdExposure) ? std::min(amb_temp, forecast_temp) : forecast_temp;
  const float required_clo = std::clamp(0.55f + (21.0f - expected_cold_temp) * 0.068f + age_p.cold_clo_margin, 0.35f, 2.85f);
  const bool cold_upcoming =
      (in.upcoming_activity == UpcomingActivityKind::OutdoorColdExposure && lead_min <= 60.0f) ||
      (forecast_temp < 17.5f && forecast_temp <= amb_temp - 2.0f) || (expected_cold_temp < 16.5f);
  if (cold_upcoming && (clo + 0.18f < required_clo)) {
    plan.put_on_hoodie_or_layer = true;
    plan.recommended_target_clo = required_clo;
    const float cold_gap = std::clamp((required_clo - clo) / 1.2f, 0.0f, 1.0f);
    push_allostatic_action(plan, AllostaticActionKind::PutOnHoodieOrLayer, 0.72f + 0.22f * cold_gap, required_clo);
  }

  // 5. Ultradian BRAC pacing micro-break & intentional athletic dynamic warm-up mobility
  const bool study_break = (in.upcoming_activity == UpcomingActivityKind::StudyFocusBlock && brac_urge >= 0.50f);
  const bool athletic_warmup = athletic_activity && lead_min <= 25.0f && (brac_urge >= 0.38f || amb_temp < 18.5f);
  if (brac_urge >= age_p.brac_break_thresh_01 || study_break || athletic_warmup) {
    plan.ultradian_micro_break = true;
    const float brk_prio = athletic_warmup ? 0.76f : (0.55f + 0.30f * brac_urge);
    push_allostatic_action(plan, AllostaticActionKind::UltradianMicroBreakStretch, brk_prio, 10.0f);
  }

  const size_t n_act = std::min<size_t>(plan.action_count, plan.actions.size());
  for (size_t i = 1u; i < n_act; ++i) {
    const AllostaticActionItem key = plan.actions[i];
    size_t j = i;
    while (j > 0u && plan.actions[j - 1u].priority_01 < key.priority_01) {
      plan.actions[j] = plan.actions[j - 1u];
      --j;
    }
    plan.actions[j] = key;
  }
  plan.allostatic_readiness_01 = std::clamp(1.0f - 0.18f * static_cast<float>(plan.action_count), 0.15f, 1.0f);
  return plan;
}

AllostasisPlan evaluate_allostatic_actions(const BodyGenome& genome, const AllostasisPlanInput& in) noexcept {
  AllostasisPlanInput synced = in;
  synced.age_years = clamp_adult_age(static_cast<float>(genome.age_years));
  return evaluate_allostatic_actions(synced);
}

AllostasisPlan AllostasisPlanner::evaluate_allostatic_actions(
    const BodyGenome& genome, const AllostasisPlanInput& in) noexcept {
  return bs::physiology::evaluate_allostatic_actions(genome, in);
}

AllostasisPlan AllostasisPlanner::evaluate_allostatic_actions(const AllostasisPlanInput& in) noexcept {
  return bs::physiology::evaluate_allostatic_actions(in);
}

CompleteHumanSelfRegulation::CompleteHumanSelfRegulation() noexcept {
  reset(23.0f, BiologicalSex::Female, 20.0f);
}

void CompleteHumanSelfRegulation::reset(
    float age_years,
    BiologicalSex sex,
    float initial_brac_phase_min) noexcept {
  elapsed_s_ = 0.0f;
  age_years_ = clamp_adult_age(age_years);
  sex_ = sex;

  was_sleeping_ = false;
  uncross_shake_rem_s_ = 0.0f;
  calf_pump_rem_s_ = 0.0f;
  hiccup_timer_s_ = 0.0f;
  hiccup_pulse_rem_s_ = 0.0f;
  hiccup_hold_s_ = 0.0f;
  crying_duration_s_ = 0.0f;
  post_cry_rebound_rem_s_ = 0.0f;
  thermal_contact_s_ = 0.0f;
  prev_water_contact_ = false;
  benign_odor_exposure_s_ = 0.0f;
  last_ambient_lux_ = 300.0f;
  active_cramp_counterstretch_s_ = 0.0f;

  state_ = CompleteSelfRegulationSnapshot{};
  state_.evaluated_age_years = age_years_;
  state_.evaluated_sex = sex_;
  state_.elapsed_time_s = 0.0f;
  state_.intimate_regulation_enabled = is_complete_intimate_regulation_enabled();

  const float age_01 = adult_age_norm_01(age_years_);

  // Initialize Organ Autoregulation baseline
  OrganAutoregulationInput org_in{};
  org_in.age_years = age_years_;
  org_in.sex = sex_;
  state_.organ = evaluate_organ_autoregulation(org_in);

  // Initialize Bio-Barriers baseline
  state_.bio_barriers.skin_target_ph = 4.92f + 0.25f * age_01;
  state_.bio_barriers.skin_surface_ph = state_.bio_barriers.skin_target_ph;
  state_.bio_barriers.oral_target_ph = 6.95f - 0.08f * age_01;
  state_.bio_barriers.oral_ph = state_.bio_barriers.oral_target_ph;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const float est = resolve_adult_estrogen_01(age_years_, sex_, -1.0f);
  if (sex_ == BiologicalSex::Female) {
    auto& vb = state_.bio_barriers.vaginal_barrier;
    vb.active = true;
    vb.estrogen_trophic_index_01 = est;
    vb.lactobacillus_dominance_01 = std::clamp(0.28f + 0.67f * est, 0.15f, 0.96f);
    vb.target_baseline_ph = std::clamp(
        4.10f + 0.95f * (1.0f - vb.lactobacillus_dominance_01) - 0.12f * est, 3.85f, 5.20f);
    vb.vaginal_ph = vb.target_baseline_ph;
    vb.lactic_acid_buffering_01 = 0.55f * vb.lactobacillus_dominance_01;
  } else {
    state_.bio_barriers.vaginal_barrier = VaginalMicrobiomeBarrierState{};
  }
  state_.bio_barriers.autonomic_resolution = AdultAutonomicResolutionState{};
  state_.bio_barriers.autonomic_resolution.active = true;
  state_.bio_barriers.autonomic_resolution.mode = AdultResolutionMode::Idle;
#else
  state_.bio_barriers.vaginal_barrier = VaginalMicrobiomeBarrierState{};
  state_.bio_barriers.autonomic_resolution = AdultAutonomicResolutionState{};
#endif

  // Initialize Ultradian BRAC phase
  const float clean_phase = sanitize_clamp(initial_brac_phase_min, 0.0f, 89.99f, 20.0f);
  state_.ultradian.brac_cycle_phase_min = clean_phase;
  const float wave = 0.5f + 0.5f * std::sin(2.0f * kPi * (clean_phase - 12.5f) / 90.0f);
  state_.ultradian.cognitive_alertness_01 = std::clamp(0.48f + 0.48f * wave, 0.25f, 1.0f);

  // Initialize Allostasis default
  AllostasisPlanInput allo_in{};
  allo_in.age_years = age_years_;
  state_.allostasis = evaluate_allostatic_actions(allo_in);
}

void CompleteHumanSelfRegulation::reset(
    const BodyGenome& genome,
    float initial_brac_phase_min) noexcept {
  reset(static_cast<float>(genome.age_years), genome.sex, initial_brac_phase_min);
}

void CompleteHumanSelfRegulation::clear_step_edge_flags() noexcept {
  state_.somatic.uncross_and_shake_triggered = false;
  state_.somatic.roll_over_in_sleep_triggered = false;
  state_.clearing.clear_throat_triggered = false;
  state_.clearing.swallow_phlegm_triggered = false;
  state_.clearing.sniff_back_triggered = false;
  state_.clearing.blow_nose_triggered = false;
  state_.clearing.wipe_eye_rheum_triggered = false;
  state_.clearing.hiccup_spasm_triggered = false;
  state_.gi.flatus_released_this_step = false;
  state_.gi.reflux_correction_triggered = false;
  state_.sensory.retinal.squint_and_shield_triggered = false;
  state_.sensory.olfactory.hold_breath_and_ventilate_triggered = false;
}

void CompleteHumanSelfRegulation::apply_somatic_relief(SomaticReliefAction action) noexcept {
  auto& som = state_.somatic;
  switch (action) {
    case SomaticReliefAction::UncrossAndShakeLimb:
      uncross_shake_rem_s_ = 45.0f;
      calf_pump_rem_s_ = 45.0f;
      som.nerve_compression_duration_s = 0.0f;
      som.uncross_and_shake_triggered = true;
      som.uncross_and_shake_pulse_01 = 1.0f;
      ++som.uncross_shake_count;
      som.calf_venous_pump_active = true;
      som.calf_venous_return_boost_ml_min = 280.0f;
      som.recommended_action = SomaticReliefAction::UncrossAndShakeLimb;
      break;
    case SomaticReliefAction::CalfVenousPump:
      calf_pump_rem_s_ = 40.0f;
      som.calf_venous_pump_active = true;
      som.calf_venous_return_boost_ml_min = 260.0f;
      som.recommended_action = SomaticReliefAction::CalfVenousPump;
      break;
    case SomaticReliefAction::RollOverInSleep:
      som.sleep_side = next_sleep_side(som.sleep_side);
      som.static_sleep_posture_s = 0.0f;
      som.skin_capillary_ischemia_01 *= 0.15f;
      som.roll_over_in_sleep_triggered = true;
      ++som.sleep_roll_count;
      som.recommended_action = SomaticReliefAction::RollOverInSleep;
      break;
    case SomaticReliefAction::KickFootOutForCooling:
      som.foot_out_ava_cooling_01 = std::max(som.foot_out_ava_cooling_01, 0.85f);
      som.foot_out_cooling_active = true;
      som.ava_heat_dump_w = std::max(som.ava_heat_dump_w, 22.0f);
      som.recommended_action = SomaticReliefAction::KickFootOutForCooling;
      break;
    case SomaticReliefAction::DorsiflexCounterStretchAndMassage:
      active_cramp_counterstretch_s_ = 30.0f;
      som.cramp.golgi_tendon_inhibition_01 = std::max(som.cramp.golgi_tendon_inhibition_01, 0.82f);
      som.recommended_action = SomaticReliefAction::DorsiflexCounterStretchAndMassage;
      break;
    case SomaticReliefAction::None:
      break;
  }
}

void CompleteHumanSelfRegulation::apply_clearing_action(ClearingAction action) noexcept {
  auto& clr = state_.clearing;
  switch (action) {
    case ClearingAction::ClearThroat:
      clr.pharyngeal_mucus_pool_ml *= 0.25f;
      clr.clear_throat_triggered = true;
      ++clr.clear_throat_count;
      break;
    case ClearingAction::SwallowPhlegm:
      clr.pharyngeal_mucus_pool_ml *= 0.15f;
      clr.swallow_phlegm_triggered = true;
      ++clr.swallow_phlegm_count;
      break;
    case ClearingAction::SniffBack: {
      const float moved = std::min(clr.nasal_mucus_volume_ml, 0.28f);
      clr.nasal_mucus_volume_ml = std::max(0.0f, clr.nasal_mucus_volume_ml - moved);
      clr.pharyngeal_mucus_pool_ml = std::min(1.5f, clr.pharyngeal_mucus_pool_ml + moved);
      sync_nasal_resistance(clr);
      clr.sniff_back_triggered = true;
      ++clr.sniff_back_count;
      break;
    }
    case ClearingAction::BlowNoseWithTissue:
      clr.nasal_mucus_volume_ml *= 0.16f;
      sync_nasal_resistance(clr);
      clr.blow_nose_triggered = true;
      ++clr.blow_nose_count;
      break;
    case ClearingAction::WipeMorningEyeRheum:
      clr.eye_rheum_accumulation_01 *= 0.08f;
      clr.wipe_eye_rheum_triggered = true;
      ++clr.wipe_eye_rheum_count;
      break;
    case ClearingAction::HoldBreathOrSipWater:
      hiccup_hold_s_ = 25.0f;
      break;
    case ClearingAction::None:
      break;
  }
}

float CompleteHumanSelfRegulation::release_flatus_private(float release_fraction_01) noexcept {
  auto& gi = state_.gi;
  const float frac = sanitize_clamp(release_fraction_01, 0.10f, 1.0f, 0.85f);
  const float releasable = std::max(0.0f, gi.flatus_volume_ml - 20.0f);
  const float released = releasable * frac;
  if (released < 1.0f) {
    return 0.0f;
  }
  gi.flatus_volume_ml = std::max(20.0f, gi.flatus_volume_ml - released);
  gi.colonic_gas_pressure_mmhg = 3.5f + 0.075f * gi.flatus_volume_ml;
  gi.flatus_urge_01 = std::clamp((gi.flatus_volume_ml - 95.0f) / 185.0f, 0.0f, 1.0f);
  gi.abdominal_bloat_discomfort_01 = std::clamp((gi.flatus_volume_ml - 120.0f) / 240.0f, 0.0f, 1.0f);
  gi.eas_conscious_suppression_01 = 0.0f;
  gi.flatus_released_this_step = true;
  gi.last_flatus_release_ml = released;
  ++gi.flatus_release_count;
  gi.recommended_action = GiComfortAction::ReleaseFlatusPrivate;
  return released;
}

void CompleteHumanSelfRegulation::apply_alkaline_soap_wash(float alkalinity_01) noexcept {
  const float alk = sanitize_clamp(alkalinity_01, 0.1f, 1.5f, 1.0f);
  auto& bb = state_.bio_barriers;
  const float target_shift = bb.skin_target_ph + 1.85f * alk;
  bb.skin_surface_ph = std::clamp(std::max(bb.skin_surface_ph, target_shift), 4.5f, 7.6f);
  bb.acid_mantle_integrity_01 =
      std::clamp(1.0f - std::fabs(bb.skin_surface_ph - bb.skin_target_ph) / 2.2f, 0.20f, 1.0f);
  bb.transepidermal_water_loss_scale = 1.0f + 0.35f * (1.0f - bb.acid_mantle_integrity_01);
}

void CompleteHumanSelfRegulation::apply_acidic_or_sugary_meal(float acid_sugar_load_01) noexcept {
  const float load = sanitize_clamp(acid_sugar_load_01, 0.1f, 1.5f, 1.0f);
  auto& bb = state_.bio_barriers;
  const float target_drop = bb.oral_target_ph - 1.70f * load;
  bb.oral_ph = std::clamp(std::min(bb.oral_ph, target_drop), 4.5f, 7.5f);
  bb.enamel_demineralization_risk_01 = std::clamp((5.50f - bb.oral_ph) / 0.80f, 0.0f, 1.0f);
  const float acid_drop = std::max(0.0f, bb.oral_target_ph - bb.oral_ph);
  bb.salivary_bicarbonate_mmol_l = std::clamp(6.0f + 22.0f * acid_drop, 4.0f, 48.0f);
  bb.salivary_buffer_activity_01 =
      std::clamp((bb.salivary_bicarbonate_mmol_l - 4.0f) / 40.0f, 0.0f, 1.0f);
}

void CompleteHumanSelfRegulation::apply_ultradian_micro_break(float duration_min) noexcept {
  const float dur = sanitize_clamp(duration_min, 1.0f, 30.0f, 10.0f);
  auto& u = state_.ultradian;
  u.sustained_focus_duration_min = std::max(0.0f, u.sustained_focus_duration_min - dur * 8.0f);
  u.micro_break_urge_01 = std::max(0.0f, u.micro_break_urge_01 - 0.70f);
  u.micro_break_recommended = false;
  u.recommended_action = UltradianAction::None;
  u.cognitive_alertness_01 = std::min(0.95f, u.cognitive_alertness_01 + 0.25f);
  ++u.micro_breaks_completed;
  // Deliberate cognitive pause & stretch also down-regulates accumulated emotional distress.
  state_.lacrimation.emotional_distress_accum_01 *= std::clamp(1.0f - 0.035f * dur, 0.45f, 0.92f);
  state_.lacrimation.net_emotional_relief_01 =
      std::min(1.0f, state_.lacrimation.net_emotional_relief_01 + 0.16f * std::clamp(dur / 10.0f, 0.3f, 1.2f));
}

void CompleteHumanSelfRegulation::apply_vaginal_ph_perturbation(float delta_ph) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  auto& vb = state_.bio_barriers.vaginal_barrier;
  if (!vb.active || sex_ != BiologicalSex::Female) {
    return;
  }
  const float delta = sanitize_clamp(delta_ph, -0.6f, 2.5f, 0.0f);
  vb.vaginal_ph = std::clamp(vb.vaginal_ph + delta, 3.6f, 7.2f);
#else
  (void)delta_ph;
#endif
}

void CompleteHumanSelfRegulation::trigger_adult_autonomic_resolution(
    AdultResolutionMode mode,
    float privacy_01) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  auto& ar = state_.bio_barriers.autonomic_resolution;
  ar.active = true;
  const float priv = sanitize_clamp(privacy_01, 0.0f, 1.0f, 0.0f);
  if (mode == AdultResolutionMode::PrivateAutonomicResolution && priv >= 0.70f) {
    ar.mode = AdultResolutionMode::PrivateAutonomicResolution;
    ar.oxytocin_01 = std::max(ar.oxytocin_01, 0.86f);
    ar.prolactin_01 = std::max(ar.prolactin_01, 0.82f);
    ar.endorphin_01 = std::max(ar.endorphin_01, 0.78f);
    ar.autonomic_tension_01 *= 0.12f;
    ar.vasocongestion_01 *= 0.15f;
    ar.detumescence_progress_01 = std::clamp(1.0f - ar.vasocongestion_01, 0.85f, 1.0f);
    ar.parasympathetic_rebound_01 =
        std::clamp(0.42f * ar.oxytocin_01 + 0.35f * ar.prolactin_01 + 0.25f * ar.endorphin_01, 0.0f, 1.0f);
    ar.cortisol_reduction_01 =
        std::clamp(0.44f * ar.oxytocin_01 + 0.26f * ar.endorphin_01, 0.0f, 0.75f);
    ar.sleep_onset_benefit_01 =
        std::clamp(0.44f * ar.prolactin_01 + 0.34f * ar.oxytocin_01 + 0.22f * ar.endorphin_01, 0.0f, 0.95f);
    ++ar.resolution_cycle_count;
  } else if (mode == AdultResolutionMode::CognitiveBreathDownDistraction) {
    ar.mode = AdultResolutionMode::CognitiveBreathDownDistraction;
    ar.autonomic_tension_01 *= 0.55f;
    ar.vasocongestion_01 *= 0.65f;
    ar.detumescence_progress_01 = std::clamp(1.0f - ar.vasocongestion_01, 0.0f, 1.0f);
    ar.parasympathetic_rebound_01 = std::max(ar.parasympathetic_rebound_01, 0.24f);
  }
#else
  (void)mode;
  (void)privacy_01;
#endif
}

const CompleteSelfRegulationSnapshot& CompleteHumanSelfRegulation::step(
    const CompleteSelfRegulationInput& in,
    float dt_s) noexcept {
  clear_step_edge_flags();

  age_years_ = clamp_adult_age(in.age_years);
  sex_ = in.sex;
  state_.evaluated_age_years = age_years_;
  state_.evaluated_sex = sex_;
  state_.intimate_regulation_enabled = is_complete_intimate_regulation_enabled();

  // Apply one-shot input events once per outer step
  if (in.alkaline_soap_wash_event) apply_alkaline_soap_wash(1.0f);
  if (in.acidic_meal_event) apply_acidic_or_sugary_meal(1.0f);

  const float safe_dt = (std::isfinite(dt_s) && dt_s > 0.0f) ? dt_s : 0.0f;
  if (safe_dt <= 0.0f) {
    step_single(in, 0.0f);
    return state_;
  }

  // Sub-step cleanly so fast reflexes and long multi-hour bio-barrier runs are both exact
  CompleteSelfRegulationInput step_in = in;
  float rem = safe_dt;
  bool first_sub = true;
  while (rem > 1e-6f) {
    const float h = std::min(rem, kMaxSubstepS);
    if (!first_sub) {
      step_in.rapid_swallow_event = false;
      step_in.cold_drink_rapid_event = false;
      step_in.alkaline_soap_wash_event = false;
      step_in.acidic_meal_event = false;
      if (step_in.active_somatic_relief == SomaticReliefAction::RollOverInSleep) {
        step_in.active_somatic_relief = SomaticReliefAction::None;
      }
      if (step_in.active_clearing_action != ClearingAction::HoldBreathOrSipWater) {
        step_in.active_clearing_action = ClearingAction::None;
      }
    }
    step_single(step_in, h);
    elapsed_s_ += h;
    rem -= h;
    first_sub = false;
  }

  state_.elapsed_time_s = elapsed_s_;
  return state_;
}

const CompleteSelfRegulationSnapshot& CompleteHumanSelfRegulation::step(
    const BodyGenome& genome, const CompleteSelfRegulationInput& in, float dt_s) noexcept {
  CompleteSelfRegulationInput synced = in;
  synced.age_years = clamp_adult_age(static_cast<float>(genome.age_years));
  synced.sex = genome.sex;
  synced.organ.age_years = synced.age_years;
  synced.organ.sex = synced.sex;
  synced.allostasis.age_years = synced.age_years;
  return step(synced, dt_s);
}

void CompleteHumanSelfRegulation::step_single(const CompleteSelfRegulationInput& in, float dt_s) noexcept {
  const float age = clamp_adult_age(in.age_years);
  const float age_01 = adult_age_norm_01(age);
  const AgePacingProfile age_p = evaluate_age_pacing_profile(age_01);
  const float hydration = sanitize_clamp(in.organ.hydration_01, 0.0f, 1.0f, 0.70f);
  const float privacy = sanitize_clamp(in.privacy_01, 0.0f, 1.0f, 0.50f);

  // Loops 21-22: Local Organ Myogenic & Metabolic Autoregulation
  {
    OrganAutoregulationInput org_in = in.organ;
    org_in.age_years = age;
    org_in.sex = sex_;
    state_.organ = evaluate_organ_autoregulation(org_in);
  }
  // Hypoperfusion / hemorrhagic hypotension amplifies somatic nerve & dermal ischemia vulnerability.
  const float hypoperfusion_vuln = 1.0f + 0.35f * std::clamp((68.0f - sanitize_clamp(in.organ.map_mmhg, 35.0f, 220.0f, 90.0f)) / 22.0f, 0.0f, 1.0f) +
                                   0.15f * std::clamp((0.40f - hydration) / 0.35f, 0.0f, 1.0f);

  // Loops 23-25: Somatic Nerve/Tissue Pressure Defense, AVA Cooling, Pain-Guarding & Cramp
  {
    auto& som = state_.somatic;
    som.recommended_action = SomaticReliefAction::None;

    if (in.active_somatic_relief == SomaticReliefAction::UncrossAndShakeLimb) {
      uncross_shake_rem_s_ = std::max(uncross_shake_rem_s_, 12.0f);
      calf_pump_rem_s_ = std::max(calf_pump_rem_s_, 12.0f);
    } else if (in.active_somatic_relief == SomaticReliefAction::CalfVenousPump) {
      calf_pump_rem_s_ = std::max(calf_pump_rem_s_, 12.0f);
    } else if (in.active_somatic_relief == SomaticReliefAction::DorsiflexCounterStretchAndMassage) {
      active_cramp_counterstretch_s_ = std::max(active_cramp_counterstretch_s_, 12.0f);
    }

    // 2a. Peripheral nerve compression & paresthesia ("pins & needles")
    if (in.limb_compression != LimbCompressionPosture::None && uncross_shake_rem_s_ <= 0.0f) {
      float sev = 1.0f;
      if (in.limb_compression == LimbCompressionPosture::DeepSquat) sev = 1.25f;
      if (in.limb_compression == LimbCompressionPosture::SittingOnFoot) sev = 1.35f;
      if (in.limb_compression == LimbCompressionPosture::ArmUnderHead) sev = 1.15f;

      som.nerve_compression_duration_s += dt_s;
      som.local_nerve_perfusion_01 =
          exp_approach(som.local_nerve_perfusion_01, 0.22f, dt_s, 520.0f / (sev * hypoperfusion_vuln));

      const float prev_p = som.paresthesia_01;
      const float p_target = std::clamp((0.72f - som.local_nerve_perfusion_01) / 0.46f, 0.0f, 1.0f);
      som.paresthesia_01 = exp_approach(som.paresthesia_01, p_target, dt_s, 230.0f);

      if (som.paresthesia_01 >= 0.58f) {
        som.recommended_action = SomaticReliefAction::UncrossAndShakeLimb;
        if (prev_p < 0.58f) {
          som.uncross_and_shake_triggered = true;
          ++som.uncross_shake_count;
        }
      }
    } else {
      som.nerve_compression_duration_s = 0.0f;
      const bool active_pump = (uncross_shake_rem_s_ > 0.0f || calf_pump_rem_s_ > 0.0f);
      som.local_nerve_perfusion_01 = exp_approach(som.local_nerve_perfusion_01, 1.0f, dt_s, active_pump ? 9.5f : 42.0f);
      som.paresthesia_01 = exp_approach(som.paresthesia_01, 0.0f, dt_s, active_pump ? 13.0f : 62.0f);
    }

    uncross_shake_rem_s_ = std::max(0.0f, uncross_shake_rem_s_ - dt_s);
    calf_pump_rem_s_ = std::max(0.0f, calf_pump_rem_s_ - dt_s);
    som.uncross_and_shake_pulse_01 = std::clamp(uncross_shake_rem_s_ / 30.0f, 0.0f, 1.0f);
    som.calf_venous_pump_active = (calf_pump_rem_s_ > 0.0f);
    som.calf_venous_return_boost_ml_min =
        som.calf_venous_pump_active ? (280.0f * std::clamp(calf_pump_rem_s_ / 25.0f, 0.25f, 1.0f)) : 0.0f;

    // 2b. Nocturnal/static capillary pressure relief turning (faster on 90y fragile dermal perfusion)
    if (in.is_sleeping) {
      som.static_sleep_posture_s += dt_s;
      const float ischemia_tau_s = age_p.sleep_ischemia_tau_s / hypoperfusion_vuln;
      som.skin_capillary_ischemia_01 = std::min(1.0f, som.skin_capillary_ischemia_01 + dt_s / ischemia_tau_s);
      if (som.skin_capillary_ischemia_01 >= 0.65f ||
          in.active_somatic_relief == SomaticReliefAction::RollOverInSleep) {
        som.sleep_side = next_sleep_side(som.sleep_side);
        som.static_sleep_posture_s = 0.0f;
        som.skin_capillary_ischemia_01 *= 0.14f;
        som.roll_over_in_sleep_triggered = true;
        ++som.sleep_roll_count;
        som.recommended_action = SomaticReliefAction::RollOverInSleep;
      }
    } else {
      som.static_sleep_posture_s = 0.0f;
      som.skin_capillary_ischemia_01 = exp_approach(som.skin_capillary_ischemia_01, 0.0f, dt_s, 18.0f);
    }

    // 2c. Thermal sleep foot-out glabrous plantar AVA cooling
    const float duvet_temp = sanitize_clamp(in.duvet_microclimate_temp_c, 18.0f, 42.0f, 31.5f);
    const float core_temp = sanitize_clamp(in.core_temp_c, 34.0f, 41.0f, 36.85f);
    const bool duvet_context = in.under_duvet || (in.is_sleeping && duvet_temp > 32.0f);
    if (duvet_context) {
      const float duvet_excess = std::clamp((duvet_temp - 32.2f) / 4.2f, 0.0f, 1.0f);
      const float core_excess = std::clamp((core_temp - 36.92f) / 0.42f, 0.0f, 1.0f);
      const float target_foot_out = std::clamp(0.82f * duvet_excess + 0.45f * core_excess, 0.0f, 1.0f);
      som.foot_out_ava_cooling_01 = exp_approach(som.foot_out_ava_cooling_01, target_foot_out, dt_s, 40.0f);
      som.foot_out_cooling_active = (som.foot_out_ava_cooling_01 >= 0.30f);
      som.ava_heat_dump_w = som.foot_out_ava_cooling_01 * (14.0f + 19.0f * std::max(duvet_excess, core_excess));
      if (som.foot_out_cooling_active && som.recommended_action == SomaticReliefAction::None) {
        som.recommended_action = SomaticReliefAction::KickFootOutForCooling;
      }
    } else {
      som.foot_out_ava_cooling_01 = exp_approach(som.foot_out_ava_cooling_01, 0.0f, dt_s, 15.0f);
      som.foot_out_cooling_active = false;
      som.ava_heat_dump_w = 0.0f;
    }

    // 2d. Exercise/electrolyte muscle cramp, cool-down calf pump & Golgi tendon counter-stretch inhibition
    const float elec = sanitize_clamp(in.electrolyte_balance_01, 0.0f, 1.0f, 0.85f);
    const float fatigue = sanitize_clamp(in.muscle_fatigue_01, 0.0f, 1.0f, 0.10f);
    const float pointe = sanitize_clamp(in.extreme_plantar_pointe_01, 0.0f, 1.0f, 0.0f);
    const float cooldown_protect = som.calf_venous_pump_active ? 0.14f : 0.0f;
    auto& cramp = som.cramp;
    cramp.risk_01 = std::clamp(
        0.30f * (1.0f - hydration) + 0.32f * (1.0f - elec) + 0.24f * fatigue + 0.46f * pointe +
        age_p.cramp_age_risk * (1.0f - 0.5f * elec) - cooldown_protect, 0.0f, 1.0f);

    if (!cramp.active && pointe >= 0.65f && cramp.risk_01 >= 0.72f) {
      cramp.active = true;
      cramp.intensity_01 = std::clamp(0.66f + 0.32f * cramp.risk_01, 0.70f, 0.98f);
      cramp.duration_s = 0.0f;
      cramp.golgi_tendon_inhibition_01 = 0.0f;
      ++cramp.cramp_count;
      cramp.recommended_action = SomaticReliefAction::DorsiflexCounterStretchAndMassage;
    }

    const bool stretching = (active_cramp_counterstretch_s_ > 0.0f);
    active_cramp_counterstretch_s_ = std::max(0.0f, active_cramp_counterstretch_s_ - dt_s);
    if (cramp.active) {
      cramp.duration_s += dt_s;
      cramp.recommended_action = SomaticReliefAction::DorsiflexCounterStretchAndMassage;
      som.recommended_action = SomaticReliefAction::DorsiflexCounterStretchAndMassage;
      if (stretching) {
        cramp.golgi_tendon_inhibition_01 = exp_approach(cramp.golgi_tendon_inhibition_01, 0.96f, dt_s, 3.8f);
        const float stretch_tau = 6.2f / (0.85f + 0.30f * std::min(hydration, elec));
        cramp.intensity_01 = exp_approach(cramp.intensity_01, 0.0f, dt_s, stretch_tau);
        if (cramp.intensity_01 < 0.06f) {
          cramp.active = false;
          cramp.intensity_01 = 0.0f;
          cramp.recommended_action = SomaticReliefAction::None;
        }
      } else {
        cramp.golgi_tendon_inhibition_01 = exp_approach(cramp.golgi_tendon_inhibition_01, 0.0f, dt_s, 12.0f);
        if (pointe < 0.30f) {
          const float spont_tau = som.calf_venous_pump_active ? 42.0f : 85.0f;
          cramp.intensity_01 = exp_approach(cramp.intensity_01, 0.0f, dt_s, spont_tau);
          if (cramp.intensity_01 < 0.06f) {
            cramp.active = false;
            cramp.intensity_01 = 0.0f;
            cramp.recommended_action = SomaticReliefAction::None;
          }
        }
      }
    } else {
      cramp.golgi_tendon_inhibition_01 = exp_approach(cramp.golgi_tendon_inhibition_01, 0.0f, dt_s, 15.0f);
      cramp.recommended_action = SomaticReliefAction::None;
    }
  }

  // Loops 26-27: Mucociliary Escalator, Nasal Clearing, Eye Rheum & Hiccups
  {
    auto& clr = state_.clearing;
    clr.recommended_action = ClearingAction::None;

    const float airway_irr = sanitize_clamp(in.airway_irritant_01, 0.0f, 1.0f, 0.0f);
    const float rhinitis = sanitize_clamp(in.rhinitis_drive_01, 0.0f, 1.0f, 0.0f);
    const float purulence = sanitize_clamp(in.nasal_purulence_01, 0.0f, 1.0f, 0.0f);

    if (in.active_clearing_action != ClearingAction::None) {
      apply_clearing_action(in.active_clearing_action);
    }

    // 3a. Bronchial mucociliary escalator (~30 mL/day healthy baseline)
    clr.ciliary_beat_freq_hz =
        std::clamp(13.2f - 2.0f * age_01 - 2.4f * airway_irr - 1.4f * (1.0f - hydration), 6.0f, 15.5f);
    clr.mucociliary_clearance_ml_day = std::clamp(
        30.0f * (clr.ciliary_beat_freq_hz / 13.0f) * (1.0f + 1.25f * airway_irr + 0.55f * rhinitis),
        12.0f,
        75.0f);
    clr.pharyngeal_mucus_pool_ml = std::min(
        1.50f,
        clr.pharyngeal_mucus_pool_ml + (clr.mucociliary_clearance_ml_day / 86400.0f) * dt_s);

    const float phar_thresh = in.is_sleeping ? 0.65f : 0.42f;
    if (clr.pharyngeal_mucus_pool_ml >= phar_thresh) {
      if (!in.is_sleeping && (airway_irr >= 0.25f || purulence >= 0.30f || (clr.swallow_phlegm_count % 2u) == 1u)) {
        clr.clear_throat_triggered = true;
        ++clr.clear_throat_count;
        clr.recommended_action = ClearingAction::ClearThroat;
      }
      clr.swallow_phlegm_triggered = true;
      ++clr.swallow_phlegm_count;
      clr.pharyngeal_mucus_pool_ml *= 0.18f;
      if (clr.recommended_action == ClearingAction::None) {
        clr.recommended_action = ClearingAction::SwallowPhlegm;
      }
    }

    // 3b. Nasal mucus secretion, Poiseuille resistance & SniffBack / BlowNoseWithTissue
    const float nasal_sec_ml_min = 0.004f + 0.14f * rhinitis + 0.03f * airway_irr;
    clr.nasal_mucus_volume_ml = std::min(5.0f, clr.nasal_mucus_volume_ml + nasal_sec_ml_min * (dt_s / 60.0f));
    const float target_visc = std::clamp(0.18f + 0.72f * purulence + 0.24f * (1.0f - hydration), 0.05f, 1.0f);
    clr.nasal_mucus_viscosity_01 = exp_approach(clr.nasal_mucus_viscosity_01, target_visc, dt_s, 180.0f);
    sync_nasal_resistance(clr);

    if (!in.is_sleeping) {
      // Social-privacy etiquette raises the mild nose-blow threshold slightly in crowded spaces.
      const float blow_vol_thresh = (privacy < 0.35f && rhinitis < 0.65f) ? 1.05f : 0.85f;
      const bool needs_blow =
          (clr.nasal_mucus_volume_ml >= blow_vol_thresh) ||
          (clr.nasal_mucus_volume_ml >= 0.65f && clr.nasal_mucus_viscosity_01 >= 0.45f);
      const bool mild_watery_sniff =
          (clr.nasal_mucus_volume_ml >= 0.50f && clr.nasal_mucus_viscosity_01 < 0.50f) &&
          (!in.tissue_available || rhinitis < 0.45f || privacy < 0.35f);
      if (needs_blow && in.tissue_available) {
        clr.nasal_mucus_volume_ml *= 0.16f;
        sync_nasal_resistance(clr);
        clr.blow_nose_triggered = true;
        ++clr.blow_nose_count;
        clr.recommended_action = ClearingAction::BlowNoseWithTissue;
      } else if (mild_watery_sniff) {
        const float moved = std::min(clr.nasal_mucus_volume_ml, 0.26f);
        clr.nasal_mucus_volume_ml = std::max(0.0f, clr.nasal_mucus_volume_ml - moved);
        clr.pharyngeal_mucus_pool_ml = std::min(1.5f, clr.pharyngeal_mucus_pool_ml + moved);
        sync_nasal_resistance(clr);
        clr.sniff_back_triggered = true;
        ++clr.sniff_back_count;
        clr.recommended_action = ClearingAction::SniffBack;
      }
    }

    // 3c. Overnight medial-canthal eye rheum & morning waking wipe
    if (in.is_sleeping) {
      clr.eye_rheum_accumulation_01 = std::min(1.0f, clr.eye_rheum_accumulation_01 + dt_s / 35000.0f);
    } else if (was_sleeping_ && clr.eye_rheum_accumulation_01 >= 0.25f) {
      clr.eye_rheum_accumulation_01 *= 0.08f;
      clr.wipe_eye_rheum_triggered = true;
      ++clr.wipe_eye_rheum_count;
      clr.recommended_action = ClearingAction::WipeMorningEyeRheum;
    }

    // 3d. Diaphragmatic hiccups (singultus) & HoldBreathOrSipWater resolution
    const float gastric_dist = sanitize_clamp(in.gastric_distension_01, 0.0f, 1.0f, 0.10f);
    if (in.rapid_swallow_event || in.cold_drink_rapid_event || gastric_dist >= 0.72f) {
      clr.hiccup_active = true;
      clr.hiccup_drive_01 = std::max(clr.hiccup_drive_01, 0.78f);
    }

    if (clr.hiccup_active) {
      clr.hiccup_frequency_per_min = 6.0f + 12.0f * clr.hiccup_drive_01;
      const float period_s = 60.0f / std::max(4.0f, clr.hiccup_frequency_per_min);
      hiccup_timer_s_ += dt_s;
      while (hiccup_timer_s_ >= period_s) {
        hiccup_timer_s_ -= period_s;
        clr.hiccup_spasm_triggered = true;
        ++clr.hiccup_spasm_count;
        hiccup_pulse_rem_s_ = 0.40f;
      }
      hiccup_pulse_rem_s_ = std::max(0.0f, hiccup_pulse_rem_s_ - dt_s);
      clr.hiccup_spasm_pulse_01 = std::clamp(hiccup_pulse_rem_s_ / 0.40f, 0.0f, 1.0f);

      const bool vagal_intervention =
          (hiccup_hold_s_ > 0.0f || in.active_clearing_action == ClearingAction::HoldBreathOrSipWater);
      hiccup_hold_s_ = std::max(0.0f, hiccup_hold_s_ - dt_s);
      const float decay_tau = vagal_intervention ? 6.0f : 480.0f;
      clr.hiccup_drive_01 = exp_approach(clr.hiccup_drive_01, 0.0f, dt_s, decay_tau);
      clr.recommended_action = ClearingAction::HoldBreathOrSipWater;

      if (clr.hiccup_drive_01 < 0.12f) {
        clr.hiccup_active = false;
        clr.hiccup_drive_01 = 0.0f;
        clr.hiccup_frequency_per_min = 0.0f;
        clr.hiccup_spasm_pulse_01 = 0.0f;
        ++clr.hiccup_resolved_count;
      }
    } else {
      clr.hiccup_frequency_per_min = 0.0f;
      clr.hiccup_spasm_pulse_01 = 0.0f;
      hiccup_timer_s_ = 0.0f;
    }
  }

  // Loop 28: Colonic Flatus (Kegel Hold vs Private Valsalva) & Post-Meal Acid-Reflux Posture Control
  {
    auto& gi = state_.gi;
    gi.recommended_action = GiComfortAction::None;

    const float ferm = sanitize_clamp(in.fermentable_meal_load_01, 0.0f, 1.0f, 0.20f);
    gi.flatus_production_ml_min = 0.40f + 1.15f * ferm;
    gi.flatus_volume_ml = std::clamp(gi.flatus_volume_ml + gi.flatus_production_ml_min * (dt_s / 60.0f), 0.0f, 450.0f);
    gi.colonic_gas_pressure_mmhg = 3.5f + 0.075f * gi.flatus_volume_ml;
    gi.flatus_urge_01 = std::clamp((gi.flatus_volume_ml - 95.0f) / 185.0f, 0.0f, 1.0f);
    gi.abdominal_bloat_discomfort_01 = std::clamp((gi.flatus_volume_ml - 120.0f) / 240.0f, 0.0f, 1.0f);

    const PelvicFloorCoordination pf = evaluate_pelvic_floor_control(
        gi.flatus_urge_01, privacy, in.allow_auto_private_flatus, in.gi_posture, age_p);
    if (pf.should_hold_public) {
      gi.eas_conscious_suppression_01 = pf.kegel_hold_tone_01;
      if (gi.flatus_urge_01 >= 0.40f) gi.recommended_action = GiComfortAction::ConsciousSphincterHold;
    } else if (pf.should_release_private) {
      (void)release_flatus_private(pf.private_release_frac);
    } else {
      gi.eas_conscious_suppression_01 = exp_approach(gi.eas_conscious_suppression_01, 0.0f, dt_s, 15.0f);
    }

    // Post-meal GEJ acid reflux mechanics (left lateral / propped-up vs flat supine + pelvic-hold IAP)
    const float fullness = sanitize_clamp(in.post_meal_fullness_01, 0.0f, 1.0f, 0.20f);
    const float mins_meal = sanitize_clamp(in.minutes_since_meal, 0.0f, 600.0f, 120.0f);
    const float meal_recency = std::exp(-mins_meal / 95.0f);

    float posture_vuln = 0.06f;
    bool reflux_prone_posture = false;
    switch (in.gi_posture) {
      case GiPostureKind::Upright: posture_vuln = 0.05f; break;
      case GiPostureKind::Sitting: posture_vuln = 0.12f; break;
      case GiPostureKind::ProppedUp30Deg: posture_vuln = 0.22f; break;
      case GiPostureKind::LyingLeftLateral: posture_vuln = 0.19f; break;
      case GiPostureKind::LyingProne: posture_vuln = 0.46f; reflux_prone_posture = true; break;
      case GiPostureKind::LyingSupineFlat: posture_vuln = 0.94f; reflux_prone_posture = true; break;
      case GiPostureKind::LyingRightLateral: posture_vuln = 1.00f; reflux_prone_posture = true; break;
    }

    const float prev_reflux = gi.reflux_risk_01;
    const float reflux_target = std::clamp(
        fullness * meal_recency * (posture_vuln + pf.iap_reflux_coupling) * (1.0f + 0.16f * age_01), 0.0f, 1.0f);
    gi.reflux_risk_01 = exp_approach(gi.reflux_risk_01, reflux_target, dt_s, 18.0f);
    gi.les_barrier_pressure_mmhg = std::clamp(24.0f - 14.5f * gi.reflux_risk_01, 6.0f, 30.0f);
    gi.heartburn_discomfort_01 = std::clamp((gi.reflux_risk_01 - 0.35f) / 0.65f, 0.0f, 1.0f);

    if (reflux_prone_posture && gi.reflux_risk_01 >= 0.48f) {
      gi.recommended_action = GiComfortAction::TurnLeftLateralOrPropUp;
      gi.reflux_correction_triggered = true;
      if (prev_reflux < 0.48f) ++gi.reflux_correction_count;
    }
  }

  // Loop 29: Sensory Adaptation (Retinal, Thermal Habituation, Olfactory)
  {
    auto& sens = state_.sensory;
    sens.recommended_action = SensoryDefenseAction::None;

    // 5a. Retinal dark/light adaptation (Rushton biphasic cone + rod rhodopsin)
    const float lux = sanitize_clamp(in.ambient_illuminance_lux, 0.001f, 100000.0f, 300.0f);
    const float cone_eq = 1.0f / (1.0f + lux / 2600.0f);
    const float rod_eq = 1.0f / (1.0f + lux / 45.0f);

    // Evaluate glare BEFORE bleaching completes so sudden bright flash triggers SquintAndShieldEyes
    const float pre_dark = sens.retinal.dark_adaptation_01;
    const float jump_boost =
        (lux > last_ambient_lux_ * 10.0f) ? 1.35f : 1.0f;
    const float eff_glare_lux = lux * (0.35f + 1.65f * pre_dark) * jump_boost;
    const float glare_target =
        std::clamp((std::log10(std::max(1.0f, eff_glare_lux)) - 3.30f) / 1.25f, 0.0f, 1.0f);

    const float cone_tau = (cone_eq < sens.retinal.cone_opsin_01) ? 1.5f : 90.0f;
    const float rod_tau = (rod_eq < sens.retinal.rhodopsin_unbleached_01) ? 3.2f : 480.0f;
    sens.retinal.cone_opsin_01 = exp_approach(sens.retinal.cone_opsin_01, cone_eq, dt_s, cone_tau);
    sens.retinal.rhodopsin_unbleached_01 =
        exp_approach(sens.retinal.rhodopsin_unbleached_01, rod_eq, dt_s, rod_tau);
    sens.retinal.dark_adaptation_01 =
        std::clamp(0.25f * sens.retinal.cone_opsin_01 + 0.75f * sens.retinal.rhodopsin_unbleached_01, 0.0f, 1.0f);
    sens.retinal.retinal_sensitivity_log10 = 0.50f + 4.00f * sens.retinal.dark_adaptation_01;
    sens.retinal.glare_discomfort_01 = glare_target;

    if (glare_target >= 0.40f) {
      sens.retinal.squint_and_shield_triggered = true;
      sens.retinal.squint_intensity_01 = glare_target;
      sens.recommended_action = SensoryDefenseAction::SquintAndShieldEyes;
    } else {
      sens.retinal.squint_intensity_01 =
          exp_approach(sens.retinal.squint_intensity_01, 0.0f, dt_s, 3.0f);
    }
    last_ambient_lux_ = lux;

    // 5b. Cutaneous thermoreceptor rapid habituation (20..40 s shower adaptation)
    const float water_t = sanitize_clamp(in.water_temp_c, 4.0f, 48.0f, 35.0f);
    if (in.water_contact_active) {
      if (!prev_water_contact_) {
        thermal_contact_s_ = 0.0f;
        sens.thermal.reference_skin_temp_c = 33.5f;
        sens.thermal.thermal_habituation_01 = 0.0f;
      }
      thermal_contact_s_ += dt_s;
      const float delta_t = std::fabs(water_t - 33.5f);
      sens.thermal.initial_thermal_shock_01 = std::clamp((delta_t - 4.0f) / 18.0f, 0.0f, 1.0f);
      sens.thermal.thermal_habituation_01 =
          std::clamp(1.0f - std::exp(-thermal_contact_s_ / 16.0f), 0.0f, 0.92f);
      sens.thermal.reference_skin_temp_c =
          exp_approach(sens.thermal.reference_skin_temp_c, water_t, dt_s, 20.0f);
      sens.thermal.perceived_thermal_shock_01 =
          sens.thermal.initial_thermal_shock_01 * (1.0f - sens.thermal.thermal_habituation_01);
      sens.thermal.cold_gasp_reflex_01 =
          (water_t < 20.0f) ? std::clamp(sens.thermal.perceived_thermal_shock_01 * 1.10f, 0.0f, 1.0f) : 0.0f;
    } else {
      thermal_contact_s_ = 0.0f;
      sens.thermal.reference_skin_temp_c =
          exp_approach(sens.thermal.reference_skin_temp_c, 33.5f, dt_s, 15.0f);
      sens.thermal.thermal_habituation_01 =
          exp_approach(sens.thermal.thermal_habituation_01, 0.0f, dt_s, 12.0f);
      sens.thermal.initial_thermal_shock_01 = 0.0f;
      sens.thermal.perceived_thermal_shock_01 =
          exp_approach(sens.thermal.perceived_thermal_shock_01, 0.0f, dt_s, 4.0f);
      sens.thermal.cold_gasp_reflex_01 =
          exp_approach(sens.thermal.cold_gasp_reflex_01, 0.0f, dt_s, 3.0f);
    }
    prev_water_contact_ = in.water_contact_active;

    // 5c. Olfactory receptor habituation vs noxious trigeminal escape
    const float benign_odor = sanitize_clamp(in.ambient_odor_01, 0.0f, 1.0f, 0.0f);
    const float aversive_odor = sanitize_clamp(in.aversive_odor_01, 0.0f, 1.0f, 0.0f);
    if (benign_odor > 0.05f) {
      benign_odor_exposure_s_ += dt_s;
      sens.olfactory.olfactory_habituation_01 =
          0.88f * (1.0f - std::exp(-benign_odor_exposure_s_ / 75.0f));
      sens.olfactory.perceived_benign_odor_01 =
          benign_odor * (1.0f - sens.olfactory.olfactory_habituation_01);
    } else {
      benign_odor_exposure_s_ = std::max(0.0f, benign_odor_exposure_s_ - 2.0f * dt_s);
      sens.olfactory.olfactory_habituation_01 =
          exp_approach(sens.olfactory.olfactory_habituation_01, 0.0f, dt_s, 35.0f);
      sens.olfactory.perceived_benign_odor_01 = 0.0f;
    }

    sens.olfactory.perceived_aversive_odor_01 = aversive_odor * 0.92f;
    if (sens.olfactory.perceived_aversive_odor_01 >= 0.42f) {
      sens.olfactory.hold_breath_and_ventilate_triggered = true;
      sens.recommended_action = SensoryDefenseAction::HoldBreathAndVentilate;
    }
  }

  // Loops 30-31: Chemical Bio-Barriers (Skin, Oral & FULL-only Intimate)
  {
    auto& bb = state_.bio_barriers;

    // 6a. Skin acid mantle (4.6..5.4 baseline; 2..6 h recovery post-soap)
    bb.skin_target_ph = 4.92f + 0.25f * age_01;
    const float tau_skin = 7200.0f * (1.0f + 0.24f * age_01);
    bb.skin_surface_ph = exp_approach(bb.skin_surface_ph, bb.skin_target_ph, dt_s, tau_skin);
    bb.acid_mantle_buffering_rate_ph_per_hr =
        std::fabs(bb.skin_surface_ph - bb.skin_target_ph) * (3600.0f / tau_skin);
    bb.acid_mantle_integrity_01 =
        std::clamp(1.0f - std::fabs(bb.skin_surface_ph - bb.skin_target_ph) / 2.2f, 0.20f, 1.0f);
    bb.transepidermal_water_loss_scale = 1.0f + 0.35f * (1.0f - bb.acid_mantle_integrity_01);

    // 6b. Oral salivary bicarbonate buffer (6.5..7.2 baseline; active supine reflux modestly slows recovery)
    bb.oral_target_ph = 6.95f - 0.08f * age_01;
    const float reflux_drag = 1.0f + 0.25f * std::clamp((state_.gi.reflux_risk_01 - 0.50f) / 0.50f, 0.0f, 1.0f);
    const float tau_oral = (960.0f * reflux_drag) / (0.60f + 0.55f * hydration);
    bb.oral_ph = exp_approach(bb.oral_ph, bb.oral_target_ph, dt_s, tau_oral);
    const float acid_drop = std::max(0.0f, bb.oral_target_ph - bb.oral_ph);
    bb.salivary_bicarbonate_mmol_l =
        std::clamp((6.0f + 22.0f * acid_drop) * (0.65f + 0.45f * hydration), 4.0f, 48.0f);
    bb.salivary_buffer_activity_01 = std::clamp((bb.salivary_bicarbonate_mmol_l - 4.0f) / 40.0f, 0.0f, 1.0f);
    bb.enamel_demineralization_risk_01 = std::clamp((5.50f - bb.oral_ph) / 0.80f, 0.0f, 1.0f);

    // 6c. Strictly FULL-edition guarded adult vaginal pH & social-privacy-gated autonomic resolution
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    const float est = resolve_adult_estrogen_01(age, sex_, in.estrogen_level_01);
    if (sex_ == BiologicalSex::Female) {
      auto& vb = bb.vaginal_barrier;
      const bool was_active = vb.active;
      vb.active = true;
      vb.estrogen_trophic_index_01 = est;
      vb.lactobacillus_dominance_01 = std::clamp(0.28f + 0.67f * est, 0.15f, 0.96f);
      vb.target_baseline_ph = std::clamp(
          4.10f + 0.95f * (1.0f - vb.lactobacillus_dominance_01) - 0.12f * est, 3.85f, 5.20f);
      if (!was_active || vb.vaginal_ph <= 0.1f) vb.vaginal_ph = vb.target_baseline_ph;
      const float tau_vag = 14400.0f / (0.45f + 0.85f * vb.lactobacillus_dominance_01);
      vb.vaginal_ph = exp_approach(vb.vaginal_ph, vb.target_baseline_ph, dt_s, tau_vag);
      const float ph_err = std::clamp(std::fabs(vb.vaginal_ph - vb.target_baseline_ph), 0.0f, 1.5f);
      vb.lactic_acid_buffering_01 = std::clamp(vb.lactobacillus_dominance_01 * (0.50f + 0.35f * ph_err), 0.0f, 1.0f);
    } else {
      bb.vaginal_barrier = VaginalMicrobiomeBarrierState{};
    }

    {
      auto& ar = bb.autonomic_resolution;
      ar.active = true;
      const float tension_in = sanitize_clamp(in.autonomic_arousal_tension_01, 0.0f, 1.0f, 0.0f);
      // Social-privacy gate: requesting private resolution without privacy redirects to discreet cognitive breath-down.
      const bool private_ok = (in.requested_resolution_mode == AdultResolutionMode::PrivateAutonomicResolution && privacy >= 0.70f);
      const bool privacy_redirect = (in.requested_resolution_mode == AdultResolutionMode::PrivateAutonomicResolution && privacy < 0.70f);
      if (private_ok) {
        if (ar.mode != AdultResolutionMode::PrivateAutonomicResolution) {
          ar.mode = AdultResolutionMode::PrivateAutonomicResolution;
          ar.oxytocin_01 = std::max(ar.oxytocin_01, 0.86f);
          ar.prolactin_01 = std::max(ar.prolactin_01, 0.82f);
          ar.endorphin_01 = std::max(ar.endorphin_01, 0.78f);
          ++ar.resolution_cycle_count;
        }
        ar.autonomic_tension_01 = exp_approach(ar.autonomic_tension_01, 0.0f, dt_s, 65.0f);
        ar.vasocongestion_01 = exp_approach(ar.vasocongestion_01, 0.0f, dt_s, 80.0f);
        ar.detumescence_progress_01 = std::clamp(1.0f - ar.vasocongestion_01, 0.0f, 1.0f);
      } else if (in.requested_resolution_mode == AdultResolutionMode::CognitiveBreathDownDistraction || privacy_redirect) {
        ar.mode = AdultResolutionMode::CognitiveBreathDownDistraction;
        ar.autonomic_tension_01 = exp_approach(ar.autonomic_tension_01, 0.05f, dt_s, 360.0f);
        ar.vasocongestion_01 = exp_approach(ar.vasocongestion_01, 0.05f, dt_s, 420.0f);
        ar.detumescence_progress_01 = std::clamp(1.0f - ar.vasocongestion_01, 0.0f, 1.0f);
        ar.oxytocin_01 = exp_approach(ar.oxytocin_01, 0.04f, dt_s, 600.0f);
        ar.prolactin_01 = exp_approach(ar.prolactin_01, 0.02f, dt_s, 600.0f);
        ar.endorphin_01 = exp_approach(ar.endorphin_01, 0.06f, dt_s, 600.0f);
      } else {
        ar.mode = AdultResolutionMode::Idle;
        ar.autonomic_tension_01 = exp_approach(ar.autonomic_tension_01, tension_in, dt_s, 90.0f);
        ar.vasocongestion_01 = exp_approach(ar.vasocongestion_01, tension_in * 0.92f, dt_s, 140.0f);
        ar.detumescence_progress_01 = std::clamp(1.0f - ar.vasocongestion_01, 0.0f, 1.0f);
      }

      if (ar.mode != AdultResolutionMode::PrivateAutonomicResolution || dt_s > 0.0f) {
        ar.oxytocin_01 = exp_approach(ar.oxytocin_01, 0.0f, dt_s, 1600.0f);
        ar.prolactin_01 = exp_approach(ar.prolactin_01, 0.0f, dt_s, 2600.0f);
        ar.endorphin_01 = exp_approach(ar.endorphin_01, 0.0f, dt_s, 1900.0f);
      }

      const float breath_calm = (ar.mode == AdultResolutionMode::CognitiveBreathDownDistraction) ? 0.24f : 0.0f;
      ar.parasympathetic_rebound_01 = std::clamp(
          breath_calm + 0.42f * ar.oxytocin_01 + 0.35f * ar.prolactin_01 + 0.25f * ar.endorphin_01, 0.0f, 1.0f);
      ar.cortisol_reduction_01 = std::clamp(
          0.10f * breath_calm + 0.44f * ar.oxytocin_01 + 0.26f * ar.endorphin_01, 0.0f, 0.75f);
      ar.sleep_onset_benefit_01 = std::clamp(
          0.44f * ar.prolactin_01 + 0.34f * ar.oxytocin_01 + 0.22f * ar.endorphin_01, 0.0f, 0.95f);
    }
#else
    bb.vaginal_barrier = VaginalMicrobiomeBarrierState{};
    bb.autonomic_resolution = AdultAutonomicResolutionState{};
#endif
  }

  // Loop 32: Emotional Lacrimation, Cognitive Stress Down-Regulation, Ultradian BRAC & Allostasis
  {
    auto& lac = state_.lacrimation;
    const float corneal_irr = sanitize_clamp(in.corneal_irritant_01, 0.0f, 1.0f, 0.0f);
    const float emo_stress = sanitize_clamp(in.emotional_stress_01, 0.0f, 1.0f, 0.15f);
    const float sadness = sanitize_clamp(in.sadness_distress_01, 0.0f, 1.0f, 0.0f);
    const float cry_supp = sanitize_clamp(in.crying_suppression_01, 0.0f, 1.0f, 0.25f);
    lac.reflex_tear_rate_ml_min = 0.0024f + 0.38f * corneal_irr;

    const float emo_drive = std::clamp(0.56f * sadness + 0.44f * emo_stress, 0.0f, 1.0f);
    const float break_calm = in.taking_micro_break ? 0.22f : 0.0f;
    const float net_emo = std::max(0.0f, emo_drive - 0.28f * cry_supp - break_calm);
    const float accum_tau = (net_emo > lac.emotional_distress_accum_01)
        ? 140.0f : (in.taking_micro_break ? 110.0f : 240.0f);
    lac.emotional_distress_accum_01 = exp_approach(lac.emotional_distress_accum_01, net_emo, dt_s, accum_tau);

    if (!in.is_sleeping && lac.emotional_distress_accum_01 >= 0.50f) {
      if (!lac.emotional_crying_active) {
        lac.emotional_crying_active = true;
        ++lac.crying_episode_count;
      }
      crying_duration_s_ += dt_s;
      lac.emotional_tear_rate_ml_min = std::clamp(0.12f + 0.42f * lac.emotional_distress_accum_01, 0.0f, 0.60f);
      lac.tear_protein_enrichment_factor =
          1.0f + 0.28f * std::clamp(lac.emotional_tear_rate_ml_min / 0.40f, 0.0f, 1.0f);
      if (crying_duration_s_ >= 45.0f) post_cry_rebound_rem_s_ = 600.0f;
    } else {
      if (lac.emotional_crying_active && crying_duration_s_ >= 20.0f) {
        post_cry_rebound_rem_s_ = std::max(post_cry_rebound_rem_s_, 600.0f);
      }
      lac.emotional_crying_active = false;
      crying_duration_s_ = std::max(0.0f, crying_duration_s_ - dt_s);
      lac.emotional_tear_rate_ml_min = exp_approach(lac.emotional_tear_rate_ml_min, 0.0f, dt_s, 18.0f);
      lac.tear_protein_enrichment_factor = exp_approach(lac.tear_protein_enrichment_factor, 1.0f, dt_s, 25.0f);
    }

    float vagal_calm_floor = in.taking_micro_break ? 0.22f : 0.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    vagal_calm_floor = std::max(vagal_calm_floor, 0.35f * state_.bio_barriers.autonomic_resolution.parasympathetic_rebound_01);
#endif
    if (post_cry_rebound_rem_s_ > 0.0f) {
      post_cry_rebound_rem_s_ = std::max(0.0f, post_cry_rebound_rem_s_ - dt_s);
      const float target_rebound = std::max(vagal_calm_floor, lac.emotional_crying_active ? 0.50f : 0.68f);
      lac.post_cry_vagal_rebound_01 = exp_approach(lac.post_cry_vagal_rebound_01, target_rebound, dt_s, 45.0f);
      lac.net_emotional_relief_01 = exp_approach(lac.net_emotional_relief_01, std::max(0.58f, vagal_calm_floor), dt_s, 60.0f);
    } else {
      lac.post_cry_vagal_rebound_01 = exp_approach(lac.post_cry_vagal_rebound_01, vagal_calm_floor, dt_s, 240.0f);
      lac.net_emotional_relief_01 = exp_approach(lac.net_emotional_relief_01, 0.85f * vagal_calm_floor, dt_s, 300.0f);
    }

    // 7b. Ultradian 90-minute focus rhythm (Kleitman BRAC) + age-adaptive 90y pacing & stress load
    auto& u = state_.ultradian;
    const float dt_min = dt_s / 60.0f;
    u.brac_cycle_phase_min = std::fmod(u.brac_cycle_phase_min + dt_min, 90.0f);
    if (u.brac_cycle_phase_min < 0.0f) u.brac_cycle_phase_min += 90.0f;
    const float wave = 0.5f + 0.5f * std::sin(2.0f * kPi * (u.brac_cycle_phase_min - 12.5f) / 90.0f);

    if (in.taking_micro_break || in.is_sleeping) {
      const float prev_focus = u.sustained_focus_duration_min;
      u.sustained_focus_duration_min = std::max(0.0f, u.sustained_focus_duration_min - 7.5f * dt_min);
      if (in.taking_micro_break && prev_focus >= 30.0f && u.sustained_focus_duration_min < 5.0f) {
        ++u.micro_breaks_completed;
      }
    } else if (in.active_cognitive_focus) {
      const float stress_focus_mult = 1.0f + 0.25f * std::max(0.0f, emo_stress - 0.35f);
      u.sustained_focus_duration_min += dt_min * stress_focus_mult;
    } else {
      u.sustained_focus_duration_min = std::max(0.0f, u.sustained_focus_duration_min - 1.5f * dt_min);
    }

    const float supp_load = 0.10f * cry_supp * std::clamp((emo_drive - 0.45f) / 0.55f, 0.0f, 1.0f);
    const float focus_fatigue = std::clamp((u.sustained_focus_duration_min - 45.0f) / 60.0f, 0.0f, 0.40f);
    u.cognitive_alertness_01 = std::clamp(0.48f + 0.48f * wave - focus_fatigue - supp_load, 0.25f, 1.0f);
    const float focus_drive = std::clamp((u.sustained_focus_duration_min - 50.0f) / 35.0f, 0.0f, 1.0f);
    u.micro_break_urge_01 = std::clamp(0.50f * (1.0f - wave) + 0.65f * focus_drive + supp_load, 0.0f, 1.0f);
    u.micro_break_recommended =
        (!in.is_sleeping && !in.taking_micro_break &&
         (u.micro_break_urge_01 >= age_p.brac_break_thresh_01 || u.sustained_focus_duration_min >= age_p.focus_cap_min));
    u.recommended_action =
        u.micro_break_recommended ? UltradianAction::TakeMicroBreakStretchHydrate : UltradianAction::None;

    // 7c. Proactive allostasis planner coupled with live oral pH and BRAC urge
    AllostasisPlanInput allo_in = in.allostasis;
    allo_in.age_years = age;
    allo_in.oral_ph = state_.bio_barriers.oral_ph;
    allo_in.ultradian_micro_break_urge_01 = std::max(allo_in.ultradian_micro_break_urge_01, u.micro_break_urge_01);
    state_.allostasis = evaluate_allostatic_actions(allo_in);
  }

  was_sleeping_ = in.is_sleeping;
}

void apply_organ_autoregulation_to_vascular(
    const OrganAutoregulationState& org, SystemicVascularState& vascular) noexcept {
  vascular.beds.cerebral_ml_min = org.cerebral_blood_flow_ml_min;
  vascular.beds.coronary_ml_min = org.coronary_flow_ml_min;
  vascular.beds.splanchnic_hepatic_ml_min = org.splanchnic_flow_ml_min;
  vascular.beds.renal_ml_min = org.renal_blood_flow_ml_min;
  vascular.beds.lower_limb_ml_min = org.skeletal_muscle_flow_ml_min * 0.64f;
  vascular.beds.upper_limb_ml_min = org.skeletal_muscle_flow_ml_min * 0.36f;
  vascular.beds.total_flow_ml_min =
      vascular.beds.cerebral_ml_min + vascular.beds.coronary_ml_min +
      vascular.beds.splanchnic_hepatic_ml_min + vascular.beds.renal_ml_min +
      vascular.beds.upper_limb_ml_min + vascular.beds.lower_limb_ml_min +
      vascular.beds.pelvic_visceral_ml_min + vascular.beds.cutaneous_wall_ml_min;
  vascular.cardiac_output_l_min = vascular.beds.total_flow_ml_min / 1000.0f;
}

void sync_complete_regulation_to_biofluid_mod(
    const CompleteSelfRegulationSnapshot& snap,
    BioFluidStateMod& mod) noexcept {
  mod.rhinitis_purulence_01 = std::clamp(snap.clearing.nasal_mucus_viscosity_01, 0.0f, 1.0f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (snap.bio_barriers.vaginal_barrier.active) {
    mod.estrogen_status_01 =
        std::clamp(snap.bio_barriers.vaginal_barrier.estrogen_trophic_index_01, 0.0f, 1.0f);
  }
  if (snap.bio_barriers.autonomic_resolution.active) {
    mod.arousal_01 =
        std::clamp(snap.bio_barriers.autonomic_resolution.autonomic_tension_01, 0.0f, 1.0f);
  }
#endif
}

std::string_view somatic_relief_action_name(SomaticReliefAction action) noexcept {
  switch (action) {
    case SomaticReliefAction::None: return "none";
    case SomaticReliefAction::UncrossAndShakeLimb: return "uncross_and_shake_limb";
    case SomaticReliefAction::CalfVenousPump: return "calf_venous_pump";
    case SomaticReliefAction::RollOverInSleep: return "roll_over_in_sleep";
    case SomaticReliefAction::KickFootOutForCooling: return "kick_foot_out_for_cooling";
    case SomaticReliefAction::DorsiflexCounterStretchAndMassage: return "dorsiflex_counter_stretch_and_massage";
  }
  return "none";
}

std::string_view clearing_action_name(ClearingAction action) noexcept {
  switch (action) {
    case ClearingAction::None: return "none";
    case ClearingAction::ClearThroat: return "clear_throat";
    case ClearingAction::SwallowPhlegm: return "swallow_phlegm";
    case ClearingAction::SniffBack: return "sniff_back";
    case ClearingAction::BlowNoseWithTissue: return "blow_nose_with_tissue";
    case ClearingAction::WipeMorningEyeRheum: return "wipe_morning_eye_rheum";
    case ClearingAction::HoldBreathOrSipWater: return "hold_breath_or_sip_water";
  }
  return "none";
}

std::string_view gi_comfort_action_name(GiComfortAction action) noexcept {
  switch (action) {
    case GiComfortAction::None: return "none";
    case GiComfortAction::ConsciousSphincterHold: return "conscious_sphincter_hold";
    case GiComfortAction::ReleaseFlatusPrivate: return "release_flatus_private";
    case GiComfortAction::TurnLeftLateralOrPropUp: return "turn_left_lateral_or_prop_up";
  }
  return "none";
}

std::string_view allostatic_action_name(AllostaticActionKind action) noexcept {
  switch (action) {
    case AllostaticActionKind::None: return "none";
    case AllostaticActionKind::PreActivityToiletVoid: return "pre_activity_toilet_void";
    case AllostaticActionKind::PreWorkoutHydration: return "pre_workout_hydration";
    case AllostaticActionKind::PreSleepPreventiveToilet: return "pre_sleep_preventive_toilet";
    case AllostaticActionKind::PreSleepBrushTeeth: return "pre_sleep_brush_teeth";
    case AllostaticActionKind::PreSleepThermalRoomAdjustment: return "pre_sleep_thermal_room_adjustment";
    case AllostaticActionKind::PutOnHoodieOrLayer: return "put_on_hoodie_or_layer";
    case AllostaticActionKind::UltradianMicroBreakStretch: return "ultradian_micro_break_stretch";
  }
  return "none";
}

}  // namespace bs::physiology
