// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/thermo_hemodynamics.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float gauss(float x, float s) noexcept {
  const float u = x / std::max(1e-5f, s);
  return std::exp(-0.5f * u * u);
}

float estimate_mass_kg(const BodyGenome& g) noexcept {
  const bool is_male = (g.sex == BiologicalSex::Male);
  const float h = static_cast<float>(std::clamp(g.height_m, 1.45, 2.10));
  const float fat = static_cast<float>(std::clamp(g.metabolic.body_fat_fraction, 0.06, 0.55));
  const float smmi = static_cast<float>(std::clamp(g.metabolic.skeletal_muscle_mass_index, 4.5, 14.0));
  const float smmi_ref = is_male ? 9.0f : 7.8f;
  const float mus_sc = clampf(std::sqrt(smmi / smmi_ref), 0.78f, 1.28f);
  const float bmi = (is_male ? 22.8f : 20.6f) * (0.76f + 1.25f * fat) * (0.78f + 0.22f * mus_sc * mus_sc);
  return bmi * h * h;
}

}  // namespace

RegionalThermalState evaluate_regional_thermoregulation(
    const BodyGenome& genome,
    const ThermalEnvironment& env) {
  RegionalThermalState out{};
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_m = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.10));
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_t = clampf((age - 23.0f) / 67.0f, 0.0f, 1.0f);
  const float fat = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.06, 0.55));
  const float mass_kg = estimate_mass_kg(genome);
  const float bsa_m2 = std::sqrt((h_m * 100.0f) * mass_kg / 3600.0f);

  // Mifflin-St Jeor BMR converted to thermal watts (1 kcal/day = 0.04843 W)
  const float bmr_kcal = 10.0f * mass_kg + 6.25f * (h_m * 100.0f) - 5.0f * age + (is_male ? 5.0f : -161.0f);
  out.basal_metabolic_w = std::max(45.0f, bmr_kcal * 0.04843f);
  const float mets = clampf(env.activity_mets, 0.9f, 16.0f);
  // ~78% of incremental muscular work becomes internal metabolic heat
  out.exercise_heat_w = out.basal_metabolic_w * std::max(0.0f, mets - 1.0f) * 0.78f;

  // Environmental heat-transfer conductance (clothing clo + wind convective multiplier + subcutaneous adipose insulation!)
  const float clo = clampf(env.clothing_clo, 0.05f, 4.0f);
  const float wind = clampf(env.wind_speed_mps, 0.05f, 35.0f);
  const float rh = clampf(env.relative_humidity_01, 0.05f, 1.0f);
  const float r_clo = 0.155f * clo;  // m^2*K/W
  const float h_conv = 3.2f + 8.4f * std::pow(wind, 0.58f);  // W/(m^2*K)
  const float r_air = 1.0f / (4.6f + h_conv);              // Radiant + convective boundary resistance
  const float r_fat = 0.020f + 0.145f * fat;               // Subcutaneous adipose thermal insulation!

  const float u_dry_trunk = 1.0f / (r_clo + r_air + r_fat);
  const float t_amb = clampf(env.ambient_temp_c, -45.0f, 60.0f);
  const float dt_core_amb = 37.0f - t_amb;

  // Baseline dry heat loss before vasomotor & sweating control
  const float dry_loss_base_w = u_dry_trunk * bsa_m2 * dt_core_amb;
  const float net_load_w = (out.basal_metabolic_w + out.exercise_heat_w) - dry_loss_base_w;

  // Autonomic hypothalamic thermoregulatory effectors (slightly blunted in elderly age > 70!)
  const float auto_gain = 1.0f - 0.25f * age_t;
  if (net_load_w < -15.0f) {
    // Cold stress -> strong peripheral vasoconstriction + shivering thermogenesis!
    const float cold_drive = clampf((-net_load_w - 15.0f) / 240.0f, 0.0f, 1.0f);
    out.cutaneous_perfusion_mult = std::max(0.08f, 1.0f - 0.90f * cold_drive * auto_gain);
    const float max_shiv_w = (is_male ? 340.0f : 265.0f) * auto_gain;
    out.shivering_heat_w = max_shiv_w * clampf((-net_load_w - 55.0f) / 360.0f, 0.0f, 1.0f);
    out.sweat_rate_ml_per_hr = 0.0f;
  } else if (net_load_w > 18.0f) {
    // Heat stress -> cutaneous vasodilation + eccrine sweating (limited by ambient humidity!)
    const float heat_drive = clampf((net_load_w - 18.0f) / 340.0f, 0.0f, 1.0f);
    out.cutaneous_perfusion_mult = 1.0f + 4.8f * heat_drive * auto_gain;
    const float max_sweat = (is_male ? 1600.0f : 1250.0f) * auto_gain;
    out.sweat_rate_ml_per_hr = max_sweat * heat_drive;
    out.shivering_heat_w = 0.0f;
  } else {
    out.cutaneous_perfusion_mult = 1.0f;
    out.shivering_heat_w = 0.0f;
    out.sweat_rate_ml_per_hr = 25.0f;
  }

  // Psychrometric evaporative cooling limit (Tetens vapor pressure, kPa, Lewis relation 16.5 K/kPa):
  // High ambient temperature + high RH drives wet-bulb temperature toward skin temperature, capping sweat evaporation!
  auto sat_vapor_kpa = [](float tc) -> float {
    return 0.61078f * std::exp((17.27f * tc) / std::max(1.0f, tc + 237.3f));
  };
  const float p_skin_kpa = sat_vapor_kpa(35.8f);
  const float p_amb_kpa  = rh * sat_vapor_kpa(t_amb);
  const float dp_evap_kpa = std::max(0.05f, p_skin_kpa - p_amb_kpa);
  const float e_max_w = (16.5f * h_conv * bsa_m2 * dp_evap_kpa) / (1.0f + 0.55f * clo);
  const float sweat_latent_w = out.sweat_rate_ml_per_hr * 0.675f;  // 2430 J/g latent heat of vaporization
  const float evap_cool_w = std::min(sweat_latent_w, e_max_w);
  const float vaso_dry_w = dry_loss_base_w * (0.62f + 0.38f * clampf(out.cutaneous_perfusion_mult, 0.08f, 2.2f));
  out.total_heat_production_w = out.basal_metabolic_w + out.exercise_heat_w + out.shivering_heat_w;
  out.heat_loss_w = vaso_dry_w + evap_cool_w;

  // Core temperature shift over `exposure_minutes` (body specific heat = 3470 J/(kg*K))
  const float heat_cap_jk = std::max(120000.0f, mass_kg * 3470.0f);
  const float dt_core = ((out.total_heat_production_w - out.heat_loss_w) * (clampf(env.exposure_minutes, 1.0f, 360.0f) * 60.0f)) / heat_cap_jk;
  out.core_temp_c = clampf(37.0f + dt_core * 0.72f, 28.0f, 42.5f);

  // Regional 7-zone surface temperatures:
  // Extremities (hands/fingers & feet/toes) have minimal adipose insulation & intense cold vasoconstriction!
  auto zone_skin_t = [&](float clo_scale, float fat_scale, float perf_sens, float base_offset_c) -> float {
    const float r_loc = 0.155f * clo * clo_scale + r_air + r_fat * fat_scale;
    const float perf = clampf(out.cutaneous_perfusion_mult, 0.08f, 3.0f);
    const float r_int = (0.045f / std::pow(perf, perf_sens));
    const float f_core = r_loc / std::max(0.02f, r_loc + r_int);
    return clampf(t_amb + (out.core_temp_c - base_offset_c - t_amb) * f_core, std::min(t_amb, -2.0f), 42.2f);
  };

  out.head_face_temp_c     = zone_skin_t(0.18f, 0.25f, 0.15f, 0.4f);  // Head stays well-perfused even in cold!
  out.trunk_temp_c         = zone_skin_t(1.15f, 1.10f, 0.30f, 0.5f);
  out.arms_temp_c          = zone_skin_t(0.95f, 0.85f, 0.45f, 0.7f);
  out.hands_fingers_temp_c = zone_skin_t(0.28f, 0.12f, 0.85f, 0.9f);  // Cold hands first!
  out.legs_temp_c          = zone_skin_t(1.00f, 1.05f, 0.48f, 0.8f);
  out.feet_toes_temp_c     = zone_skin_t(0.42f, 0.15f, 0.88f, 1.1f);  // Cold toes first!

  const float coldest_digit = std::min(out.hands_fingers_temp_c, out.feet_toes_temp_c);
  out.digit_frostbite_risk_01 = clampf((5.0f - coldest_digit) / 10.0f, 0.0f, 1.0f);
  out.hyperthermia_risk_01 = clampf((out.core_temp_c - 38.2f) / 2.6f, 0.0f, 1.0f);

  if (out.core_temp_c < 35.0f) out.thermal_status = (out.core_temp_c < 32.0f) ? "Moderate-Severe Hypothermia" : "Mild Hypothermia";
  else if (out.digit_frostbite_risk_01 > 0.35f) out.thermal_status = "Cold Extremities / Frostbite Risk";
  else if (out.core_temp_c > 39.5f) out.thermal_status = "Heat Stroke Risk";
  else if (out.core_temp_c > 38.0f) out.thermal_status = "Heat Strain / Sweating";
  else if (out.shivering_heat_w > 20.0f) out.thermal_status = "Cold Stress / Shivering";
  else out.thermal_status = "Thermoneutral Comfort";
  return out;
}

HemodynamicAndTriageResult evaluate_hemodynamics_and_survival(
    const BodyGenome& genome,
    const HemodynamicInput& in) {
  HemodynamicAndTriageResult out{};
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_t = clampf((age - 23.0f) / 67.0f, 0.0f, 1.0f);
  const float elastin = static_cast<float>(std::clamp(genome.ecm.elastin_factor, 0.25, 1.50));
  const float mass_kg = estimate_mass_kg(genome);

  // Nadler blood volume approximation (~65 mL/kg female, ~75 mL/kg male)
  out.blood_volume_ml = mass_kg * (is_male ? 73.0f : 65.0f);
  out.blood_loss_fraction = clampf(std::max(0.0f, in.blood_loss_ml) / std::max(2000.0f, out.blood_volume_ml), 0.0f, 0.75f);

  // ATLS Hemorrhagic Shock Class (0..4)
  if (out.blood_loss_fraction < 0.05f) out.shock_class_0_to_4 = 0u;
  else if (out.blood_loss_fraction < 0.15f) out.shock_class_0_to_4 = 1u;
  else if (out.blood_loss_fraction < 0.30f) out.shock_class_0_to_4 = 2u;
  else if (out.blood_loss_fraction < 0.40f) out.shock_class_0_to_4 = 3u;
  else out.shock_class_0_to_4 = 4u;

  // Age- & elastin-driven aortic stiffening widens systolic & pulse pressure cleanly from 23y -> 85y!
  out.arterial_stiffness_index = (1.0f + 0.65f * age_t * age_t) / std::max(0.45f, elastin);

  const float mets = clampf(in.activity_mets, 0.9f, 14.0f);
  const float ex_01 = clampf((mets - 1.0f) / 9.0f, 0.0f, 1.0f);
  const float stress = clampf(in.acute_stress_01, 0.0f, 1.0f);
  const float loss = out.blood_loss_fraction;

  // Baroreflex tachycardia under hemorrhage, stress, and exertion
  const float hr_rest = (is_male ? 64.0f : 68.0f) + (in.supine_posture ? -4.0f : 2.0f);
  const float hr_max = std::max(115.0f, 208.0f - 0.7f * age);
  out.heart_rate_bpm = clampf(hr_rest + (hr_max - hr_rest) * (0.78f * ex_01 + 0.32f * stress) + loss * 155.0f, 44.0f, hr_max);

  // Frank-Starling stroke volume drops steeply with hypovolemia
  const float sv_rest = (is_male ? 76.0f : 66.0f) * (1.0f - 0.12f * age_t) * (in.supine_posture ? 1.08f : 1.0f);
  const float sv_loss_fac = std::max(0.22f, 1.0f - 1.35f * loss);
  out.stroke_volume_ml = sv_rest * (1.0f + 0.42f * ex_01) * sv_loss_fac;
  out.cardiac_output_l_min = (out.heart_rate_bpm * out.stroke_volume_ml) / 1000.0f;

  // Systolic & Diastolic BP with baroreflex compensation up to Class II (~22% loss), then decompensation!
  const float sbp_base = (is_male ? 118.0f : 112.0f) + 28.0f * (out.arterial_stiffness_index - 1.0f);
  const float dbp_base = (is_male ? 75.0f : 72.0f) + 7.0f * age_t;
  const float hypo_drop = std::max(0.0f, loss - 0.16f) * 185.0f;
  out.systolic_bp_mmhg = clampf(sbp_base + 54.0f * ex_01 + 22.0f * stress - hypo_drop, 42.0f, 235.0f);
  out.diastolic_bp_mmhg = clampf(dbp_base + 6.0f * ex_01 + 12.0f * stress + (loss < 0.28f ? 18.0f * loss : -95.0f * (loss - 0.24f)), 25.0f, 130.0f);
  if (out.diastolic_bp_mmhg > out.systolic_bp_mmhg - 12.0f) {
    out.diastolic_bp_mmhg = std::max(22.0f, out.systolic_bp_mmhg - 12.0f);
  }
  out.pulse_pressure_mmhg = out.systolic_bp_mmhg - out.diastolic_bp_mmhg;
  out.map_mmhg = out.diastolic_bp_mmhg + out.pulse_pressure_mmhg / 3.0f;

  // Canonical Baker Injury Severity Score (ISS = sum of squares of 3 highest AIS regions; AIS 6 -> 75!)
  std::array<uint8_t, 6> sorted_ais = in.ais_regions;
  bool has_ais6 = false;
  for (uint8_t& a : sorted_ais) {
    a = std::min<uint8_t>(a, 6u);
    if (a == 6u) has_ais6 = true;
  }
  std::sort(sorted_ais.begin(), sorted_ais.end(), std::greater<uint8_t>());
  out.injury_severity_score = has_ais6
                                  ? 75u
                                  : static_cast<uint32_t>(sorted_ais[0] * sorted_ais[0] +
                                                          sorted_ais[1] * sorted_ais[1] +
                                                          sorted_ais[2] * sorted_ais[2]);

  // TRISS-inspired logistic trauma survival probability conditioned on ISS, shock, age, hypothermia & care level!
  float care_bonus = 0.0f;
  switch (in.care_setting) {
    case MedicalCareSetting::Level1TraumaCenter: care_bonus = +1.35f; break;
    case MedicalCareSetting::UrbanEMS15Min:      care_bonus = +0.55f; break;
    case MedicalCareSetting::RuralEMS60Min:      care_bonus = -0.65f; break;
    case MedicalCareSetting::WildernessRemote:   care_bonus = -1.95f; break;
  }
  const float hypo_pen = std::max(0.0f, 35.5f - in.core_temp_c) * 0.55f;
  const float age_pen = (age > 55.0f) ? ((age - 55.0f) * 0.045f) : 0.0f;
  const float logit = 5.4f + care_bonus
                      - 0.115f * static_cast<float>(out.injury_severity_score)
                      - 7.8f * std::max(0.0f, loss - 0.12f)
                      - hypo_pen - age_pen;
  out.survival_probability_01 = has_ais6 ? 0.01f : clampf(1.0f / (1.0f + std::exp(-logit)), 0.005f, 0.9995f);

  if (out.injury_severity_score == 0u && out.shock_class_0_to_4 == 0u) out.triage_category = "Healthy / Green";
  else if (out.survival_probability_01 < 0.25f) out.triage_category = "Expectant / Critical Black-Red";
  else if (out.injury_severity_score >= 16u || out.shock_class_0_to_4 >= 3u) out.triage_category = "Immediate / Red";
  else if (out.injury_severity_score >= 9u || out.shock_class_0_to_4 == 2u) out.triage_category = "Delayed / Yellow";
  else out.triage_category = "Minor / Green";
  return out;
}

EndocrineProfile evaluate_endocrine_profile(
    const BodyGenome& genome,
    const EndocrineInput& in) noexcept {
  EndocrineProfile e{};
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_t = clampf((age - 23.0f) / 67.0f, 0.0f, 1.0f);
  const float hr = std::fmod(std::max(0.0f, in.circadian_hour_0_24), 24.0f);
  const float stress = clampf(in.acute_stress_01, 0.0f, 1.0f);
  const float ex = clampf(in.exercise_01, 0.0f, 1.0f);
  const float gluc = clampf(in.postprandial_glucose_01, 0.0f, 1.0f);
  const float aff = clampf(in.social_affection_01, 0.0f, 1.0f);

  // Circadian Cortisol Awakening Response (CAR): sharp morning peak ~08:15 (~480-540 nmol/L),
  // afternoon plateau (~250 nmol/L), and deep quiescent nocturnal nadir ~23:30-02:30 (~95-145 nmol/L)!
  auto circ_dist_h = [](float a, float b) -> float {
    const float d = std::fabs(a - b);
    return std::min(d, 24.0f - d);
  };
  const float cort_car = gauss(circ_dist_h(hr, 8.2f), 2.7f);
  const float cort_day = 0.35f * gauss(circ_dist_h(hr, 13.5f), 4.2f);
  const float cort_circ = clampf(cort_car + cort_day, 0.0f, 1.15f);
  e.cortisol_nmol_l = (95.0f + 375.0f * cort_circ) * (1.0f + 1.35f * stress + 0.35f * ex);

  // Catecholamines (Adrenaline & Noradrenaline surge exponentially under stress & vigorous exertion)
  e.adrenaline_pmol_l    = 140.0f * (1.0f + 7.5f * stress + 4.2f * ex);
  e.noradrenaline_pmol_l = 1250.0f * (1.0f + 3.4f * stress + 3.8f * ex);

  // Sex steroid axes (dimorphic & adult age-coupled, including female menstrual cycle & menopause transition!)
  if (is_male) {
    // Male testosterone declines gently (~1% / year after age 30)
    const float t_age = 1.0f - 0.38f * clampf((age - 30.0f) / 60.0f, 0.0f, 1.0f);
    e.testosterone_nmol_l = 21.5f * t_age * (0.90f + 0.16f * cort_circ) * (1.0f - 0.18f * stress);
    e.estradiol_pmol_l = 105.0f * (0.88f + 0.25f * static_cast<float>(genome.metabolic.body_fat_fraction));
    e.progesterone_nmol_l = 0.9f;
  } else {
    const float meno = clampf((age - 48.0f) / 8.0f, 0.0f, 1.0f);  // Natural perimenopause -> postmenopause transition
    const float day = (genome.physiology.menstrual_cycle_day > 0.5)
                          ? static_cast<float>(std::fmod(genome.physiology.menstrual_cycle_day - 1.0, 28.0) + 1.0)
                          : 10.0f;  // Default late follicular baseline for 23y female
    const float e2_cycle = 160.0f + 820.0f * gauss(day - 13.0f, 2.8f) + 340.0f * gauss(day - 21.0f, 3.8f);
    const float p4_cycle = 1.2f + 42.0f * gauss(day - 21.5f, 3.5f);
    e.estradiol_pmol_l    = e2_cycle * (1.0f - meno) + 52.0f * meno;
    e.progesterone_nmol_l = p4_cycle * (1.0f - meno) + 0.6f * meno;
    e.testosterone_nmol_l = (1.45f * (1.0f - 0.30f * age_t));
  }

  // Metabolic pancreatic axis (Insulin vs Glucagon reciprocal control)
  e.insulin_pmol_l = 32.0f + 290.0f * std::pow(gluc, 1.35f) * (1.0f - 0.40f * ex);
  e.glucagon_ng_l  = 98.0f * (1.0f - 0.52f * gluc) * (1.0f + 0.65f * ex + 0.25f * stress);

  // Thyroid axis (Free T3 / Free T4)
  e.free_t3_pmol_l = 5.3f * (1.0f - 0.14f * age_t);
  e.free_t4_pmol_l = 16.0f * (1.0f - 0.06f * age_t);

  // Pineal Melatonin circadian peak (~02:30 AM, suppressed during daylight hours)
  const float dist_230 = std::min(std::fabs(hr - 2.5f), 24.0f - std::fabs(hr - 2.5f));
  e.melatonin_pg_ml = (4.0f + 78.0f * gauss(dist_230, 2.6f)) * (1.0f - 0.45f * age_t);

  // Affective / Neuromodulatory axis (Beta-Endorphin, Oxytocin, Dopamine, Serotonin)
  e.beta_endorphin_pg_ml = 18.0f + 62.0f * std::pow(ex, 1.2f) + 18.0f * aff + 14.0f * stress;
  e.oxytocin_pg_ml       = 10.0f + 44.0f * aff * (is_male ? 0.88f : 1.08f);
  e.dopamine_relative_01 = clampf(0.42f + 0.28f * ex + 0.26f * aff - 0.16f * stress, 0.10f, 1.0f);
  e.serotonin_relative_01 = clampf(0.48f + 0.18f * (1.0f - gauss(dist_230, 4.0f)) + 0.20f * aff + 0.12f * ex - 0.22f * stress, 0.10f, 1.0f);
  return e;
}

}  // namespace bs::physiology
