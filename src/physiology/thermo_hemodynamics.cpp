// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/thermo_hemodynamics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) noexcept {
  if (!std::isfinite(v)) return lo;
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return clampf(v, 0.0f, 1.0f);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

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
  const float age_t = clamp01((age - 23.0f) / 67.0f);
  const float sen_t = smoothstep01(58.0f, 92.0f, age);
  const float fat = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.06, 0.55));
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.5, 14.0));
  const float hyd = static_cast<float>(std::clamp(genome.metabolic.hydration_fraction, 0.50, 1.15));
  const float mass_kg = estimate_mass_kg(genome);
  const float bsa_m2 = std::sqrt((h_m * 100.0f) * mass_kg / 3600.0f);

  // 1. Basal Metabolic Rate (Mifflin-St Jeor) & Muscular Exertion Heat (ISO 8996 MET scaling)
  const float bmr_kcal = 10.0f * mass_kg + 6.25f * (h_m * 100.0f) - 5.0f * age + (is_male ? 5.0f : -161.0f);
  out.basal_metabolic_w = std::max(45.0f, bmr_kcal * 0.04843f);
  const float mets = clampf(env.activity_mets, 0.9f, 16.0f);
  // External physical work heat scales with body size (1 MET ~ 58.15 W/m^2) blended with BMR (~78% heat)
  const float met_ref_w = 0.55f * out.basal_metabolic_w + 0.45f * (58.15f * bsa_m2);
  out.exercise_heat_w = met_ref_w * std::max(0.0f, mets - 1.0f) * 0.78f;

  // 2. Environmental & Subcutaneous Adipose Heat-Transfer Conductance
  const float clo = clampf(env.clothing_clo, 0.05f, 4.0f);
  const float wind = clampf(env.wind_speed_mps, 0.05f, 35.0f);
  const float rh = clampf(env.relative_humidity_01, 0.05f, 1.0f);
  const float r_clo = 0.155f * clo;  // m^2*K/W
  const float h_conv = 3.2f + 8.4f * std::pow(wind, 0.58f);  // W/(m^2*K)
  const float r_air = 1.0f / (4.6f + h_conv);              // Radiant + convective boundary resistance
  const float r_fat = 0.020f + 0.155f * fat;               // Subcutaneous adipose thermal insulation

  // Baseline Gagge-Stolwijk core-to-shell conductance at neutral perfusion (1.0x)
  const float k_basal_cs = 5.28f;  // W/(m^2*K) passive conduction through muscle/dermis
  const float k_blood_unit = 7.33f / (1.0f + 0.35f * fat);
  const float r_shell_neutral = (1.0f / (k_basal_cs + k_blood_unit)) + r_fat;
  const float u_dry_neutral = 1.0f / (r_clo + r_air + r_shell_neutral);
  const float t_amb = clampf(env.ambient_temp_c, -45.0f, 60.0f);
  const float dt_core_amb = 37.0f - t_amb;

  const float dry_loss_base_w = u_dry_neutral * bsa_m2 * dt_core_amb;
  const float net_load_w = (out.basal_metabolic_w + out.exercise_heat_w) - dry_loss_base_w;

  // 3. Age-Calibrated Autonomic Reserve & Hypothalamic Inter-Threshold Zones (22y vs 90y)
  //    Kenney & Munce (2003); Holowatz & Kenney (2010); DeGroot & Kenney (2007); Vassilieff (1995):
  //    Nonagenarians show attenuated adrenergic cold vasoconstriction (~40% blunted), attenuated
  //    cholinergic/NO active vasodilation (~44% blunted), delayed shivering & sweating onset
  //    thresholds, and sarcopenia-limited shivering thermogenesis.
  const float smmi_ref = is_male ? 9.0f : 7.6f;
  const float muscle_shiv_scale = clampf(std::pow(smmi / smmi_ref, 0.72f), 0.56f, 1.35f);
  const float hyd_thermo = clampf(0.55f + 0.45f * hyd, 0.72f, 1.05f);

  const float constrict_gain = clampf(1.0f - 0.18f * age_t - 0.22f * sen_t, 0.52f, 1.0f);
  const float dilate_gain = clampf((1.0f - 0.20f * age_t - 0.24f * sen_t) * hyd_thermo, 0.46f, 1.05f);
  const float sweat_gain = clampf((1.0f - 0.18f * age_t - 0.22f * sen_t) * hyd_thermo, 0.48f, 1.05f);
  const float shiv_gain = clampf((1.0f - 0.16f * age_t - 0.22f * sen_t) * muscle_shiv_scale, 0.34f, 1.35f);

  // Ordered hypothalamic activation thresholds:
  //   Cold: vasomotor constriction first (-12 W) -> BAT non-shivering (-22 W) -> shivering (-48 W young / -78 W 90y)
  //   Heat: active vasodilation first (+14 W young / +26 W 90y) -> eccrine sweating (+22 W young / +44 W 90y)
  const float vaso_cold_thresh = -12.0f - 10.0f * sen_t;
  const float shiv_thresh = -48.0f - 30.0f * sen_t;
  const float vaso_heat_thresh = 14.0f + 12.0f * sen_t;
  const float sweat_thresh = 22.0f + 22.0f * sen_t + 16.0f * (1.0f - clamp01(hyd));

  if (net_load_w < vaso_cold_thresh) {
    // Cold stress -> peripheral alpha-adrenergic vasoconstriction + BAT + shivering thermogenesis
    const float cold_drive = clamp01((vaso_cold_thresh - net_load_w) / 215.0f);
    out.cutaneous_perfusion_mult = std::max(0.08f, 1.0f - 0.91f * cold_drive * constrict_gain);
    const float bat_w = (1.0f - 0.85f * age_t) * 18.0f * clamp01((-net_load_w - 22.0f) / 130.0f);
    const float max_shiv_w = (is_male ? 345.0f : 270.0f) * shiv_gain;
    const float shiv_drive = clamp01((shiv_thresh - net_load_w) / 340.0f);
    out.shivering_heat_w = bat_w + max_shiv_w * std::pow(shiv_drive, 0.92f);
    out.sweat_rate_ml_per_hr = 0.0f;
  } else if (net_load_w > vaso_heat_thresh) {
    // Heat stress -> cholinergic/NO active cutaneous vasodilation + eccrine sweating
    const float vaso_heat_drive = clamp01((net_load_w - vaso_heat_thresh) / 330.0f);
    out.cutaneous_perfusion_mult = 1.0f + 4.9f * vaso_heat_drive * dilate_gain;
    const float sweat_drive = clamp01((net_load_w - sweat_thresh) / 320.0f);
    const float max_sweat = (is_male ? 1620.0f : 1280.0f) * sweat_gain;
    out.sweat_rate_ml_per_hr = 24.0f + max_sweat * std::pow(sweat_drive, 1.05f);
    out.shivering_heat_w = 0.0f;
  } else {
    // Thermoneutral vasomotor null zone
    const float micro_u = clampf(net_load_w / 18.0f, -1.0f, 1.0f);
    out.cutaneous_perfusion_mult = 1.0f + 0.14f * micro_u * (micro_u >= 0.0f ? dilate_gain : constrict_gain);
    out.shivering_heat_w = 0.0f;
    out.sweat_rate_ml_per_hr = 25.0f * (0.75f + 0.25f * sweat_gain);
  }

  // 4. Core-to-Shell Cutaneous Blood Flow Conductance, Psychrometric Sweat Limit & Respiratory Loss
  auto sat_vapor_kpa = [](float tc) -> float {
    return 0.61078f * std::exp((17.27f * tc) / std::max(1.0f, tc + 237.3f));
  };
  const float p_skin_kpa = sat_vapor_kpa(35.8f);
  const float p_amb_kpa = rh * sat_vapor_kpa(t_amb);
  const float dp_evap_kpa = std::max(0.05f, p_skin_kpa - p_amb_kpa);
  const float e_max_w = (16.5f * h_conv * bsa_m2 * dp_evap_kpa) / (1.0f + 0.55f * clo);
  const float sweat_latent_w = out.sweat_rate_ml_per_hr * 0.675f;  // 2430 J/g latent heat of vaporization
  // Dynamic core-to-shell variable conductance driven by live cutaneous blood flow redistribution:
  // Outward dry loss scales with live k_cs_eff; in hot air (t_amb > 37 C), vasodilation brings core
  // heat to the evaporating sweat film rather than pulling ambient heat inward.
  const float perf_eff = clampf(out.cutaneous_perfusion_mult, 0.08f, 6.0f);
  const float k_cs_eff = k_basal_cs + k_blood_unit * perf_eff;
  const float r_shell_eff = (1.0f / std::max(3.5f, k_cs_eff)) + r_fat;
  const float u_dry_eff = (dt_core_amb >= 0.0f) ? (1.0f / (r_clo + r_air + r_shell_eff)) : u_dry_neutral;
  const float vaso_dry_w = u_dry_eff * bsa_m2 * dt_core_amb;

  // Core-to-skin evaporative heat transfer efficiency depends on cutaneous vasodilator blood delivery
  const float evap_perf_eff = clampf(0.42f + 0.58f * (perf_eff / (perf_eff + 1.15f)), 0.42f, 1.0f);
  const float evap_cool_w = std::min(sweat_latent_w, e_max_w) * evap_perf_eff;

  out.total_heat_production_w = out.basal_metabolic_w + out.exercise_heat_w + out.shivering_heat_w;
  // Respiratory convective + latent evaporative heat loss (Fanger 1970)
  const float resp_loss_w =
      std::max(0.0f, 0.0014f * out.total_heat_production_w * (34.0f - t_amb)) +
      std::max(0.0f, 0.0173f * out.total_heat_production_w * std::max(0.0f, 5.87f - p_amb_kpa));
  out.heat_loss_w = vaso_dry_w + evap_cool_w + resp_loss_w;

  // Core temperature shift over `exposure_minutes` (body specific heat = 3470 J/(kg*K))
  const float heat_cap_jk = std::max(120000.0f, mass_kg * 3470.0f);
  const float dt_core =
      ((out.total_heat_production_w - out.heat_loss_w) *
       (clampf(env.exposure_minutes, 1.0f, 360.0f) * 60.0f)) /
      heat_cap_jk;
  out.core_temp_c = clampf(37.0f + dt_core * 0.72f, 28.0f, 42.5f);

  // 5. 7-Zone Regional Core-to-Shell Cutaneous Blood Flow Redistribution
  //    Head/face has minimal vasoconstrictor tone (brain thermal protection); hands/fingers and
  //    feet/toes possess dense AVAs producing steep peripheral cooling in cold stress.
  auto zone_skin_t = [&](float clo_scale, float fat_scale, float ava_sens, float base_offset_c) -> float {
    const float r_loc = 0.155f * clo * clo_scale + r_air + r_fat * fat_scale;
    // Regional blood flow redistribution: AVA-rich digits constrict much harder than core/head
    const float zone_perf = (perf_eff < 1.0f)
        ? clampf(std::pow(perf_eff, 0.55f + 0.65f * ava_sens), 0.04f, 1.0f)
        : clampf(1.0f + (perf_eff - 1.0f) * (0.45f + 0.75f * ava_sens), 1.0f, 6.0f);
    const float r_int = 0.046f / std::pow(zone_perf, 0.50f + 0.40f * ava_sens);
    const float f_core = r_loc / std::max(0.02f, r_loc + r_int);
    return clampf(t_amb + (out.core_temp_c - base_offset_c - t_amb) * f_core, std::min(t_amb, -2.0f), 42.2f);
  };

  out.head_face_temp_c     = zone_skin_t(0.18f, 0.25f, 0.12f, 0.4f);  // Head stays well-perfused in cold
  out.trunk_temp_c         = zone_skin_t(1.15f, 1.12f, 0.28f, 0.5f);
  out.arms_temp_c          = zone_skin_t(0.95f, 0.85f, 0.46f, 0.7f);
  out.hands_fingers_temp_c = zone_skin_t(0.28f, 0.12f, 0.92f, 0.9f);  // Dense AVAs -> cold hands first
  out.legs_temp_c          = zone_skin_t(1.00f, 1.05f, 0.50f, 0.8f);
  out.feet_toes_temp_c     = zone_skin_t(0.42f, 0.15f, 0.95f, 1.1f);  // Dense AVAs -> cold toes first

  const float coldest_digit = std::min(out.hands_fingers_temp_c, out.feet_toes_temp_c);
  out.digit_frostbite_risk_01 = clamp01((5.0f - coldest_digit) / 10.0f);
  out.hyperthermia_risk_01 = clamp01((out.core_temp_c - 38.2f) / 2.6f);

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
  const float age_t = clamp01((age - 23.0f) / 67.0f);
  const float sen_t = smoothstep01(58.0f, 92.0f, age);
  const float elastin = static_cast<float>(std::clamp(genome.ecm.elastin_factor, 0.25, 1.50));
  const float hyd = static_cast<float>(std::clamp(genome.metabolic.hydration_fraction, 0.50, 1.15));
  const float mass_kg = estimate_mass_kg(genome);

  // Nadler blood volume approximation (~65 mL/kg female, ~73 mL/kg male) with subtle 90y contraction
  out.blood_volume_ml = mass_kg * (is_male ? 73.0f : 65.0f) * (1.0f - 0.04f * sen_t);
  out.blood_loss_fraction = clampf(std::max(0.0f, in.blood_loss_ml) / std::max(2000.0f, out.blood_volume_ml), 0.0f, 0.75f);

  // ATLS Hemorrhagic Shock Class (0..4)
  if (out.blood_loss_fraction < 0.05f) out.shock_class_0_to_4 = 0u;
  else if (out.blood_loss_fraction < 0.15f) out.shock_class_0_to_4 = 1u;
  else if (out.blood_loss_fraction < 0.30f) out.shock_class_0_to_4 = 2u;
  else if (out.blood_loss_fraction < 0.40f) out.shock_class_0_to_4 = 3u;
  else out.shock_class_0_to_4 = 4u;

  // Age- & elastin-driven aortic Windkessel stiffening widens systolic & pulse pressure from 23y -> 90y
  out.arterial_stiffness_index =
      (1.0f + 0.65f * age_t * age_t + 0.14f * sen_t) / std::max(0.45f, elastin);

  // Carotid/aortic baroreflex sensitivity (BRS) declines sharply with age & arterial stiffening
  // (Monahan 2007; Lakatta 2003): ~1.00 at 22y -> ~0.42 at 90y.
  const float brs_gain = clampf(
      (1.0f - 0.24f * age_t - 0.22f * sen_t) / std::sqrt(std::max(0.75f, out.arterial_stiffness_index)),
      0.34f, 1.05f);

  const float mets = clampf(in.activity_mets, 0.9f, 14.0f);
  const float ex_01 = clamp01((mets - 1.0f) / 9.0f);
  const float stress = clamp01(in.acute_stress_01);
  const float loss = out.blood_loss_fraction;
  const float dehyd_01 = clamp01(1.0f - hyd);
  const bool upright = !in.supine_posture;

  // Orthostatic Baroreflex Response (Standing vs Supine; Smith et al. 1994; Monahan 2007):
  // Upright standing pools ~500-700 mL blood in lower-extremity capacitance veins.
  // Young 22y adults mount rapid baroreflex tachycardia (+8 bpm) + peripheral vasoconstriction
  // preserving SBP; 90y adults exhibit blunted HR acceleration and authentic orthostatic SBP dip.
  const float ortho_hr_delta =
      upright ? ((8.5f + 22.0f * loss + 12.0f * dehyd_01) * brs_gain) : 0.0f;
  const float hr_supine = is_male ? 60.0f : 63.0f;
  const float hr_max = std::max(115.0f, 208.0f - 0.7f * age);
  const float loss_tachy = loss * (120.0f + 38.0f * brs_gain);
  out.heart_rate_bpm = clampf(
      hr_supine + ortho_hr_delta + (hr_max - hr_supine) * (0.78f * ex_01 + 0.32f * stress) + loss_tachy,
      44.0f, hr_max);

  // Frank-Starling stroke volume: upright venous pooling lowers preload ~13% (young) to ~17% (90y),
  // compounded by hypovolemia & dehydration.
  const float ortho_sv_mult =
      upright ? clampf(0.87f - 0.04f * sen_t - 0.08f * dehyd_01, 0.70f, 0.90f) : 1.0f;
  const float sv_supine = (is_male ? 82.0f : 72.0f) * (1.0f - 0.12f * age_t - 0.06f * sen_t);
  const float sv_loss_fac = std::max(0.22f, 1.0f - 1.35f * loss);
  out.stroke_volume_ml = sv_supine * ortho_sv_mult * (1.0f + 0.42f * ex_01) * sv_loss_fac;
  out.cardiac_output_l_min = (out.heart_rate_bpm * out.stroke_volume_ml) / 1000.0f;

  // Systolic & Diastolic BP with Framingham Windkessel aging, orthostatic baroreflex compensation,
  // and ATLS hemorrhagic decompensation beyond Class II:
  // Supine SBP rises with aortic stiffness; upright SBP holds steady in 22y (brs_gain ~ 1.0)
  // while showing geriatric orthostatic hypotension (-10..-16 mmHg) at 90y when brs_gain is blunted.
  const float sbp_supine = (is_male ? 119.0f : 113.0f) + 30.0f * (out.arterial_stiffness_index - 1.0f);
  const float dbp_age_curve =
      7.5f * std::sin(clamp01(age_t * 1.15f) * kPi * 0.78f) - 4.5f * sen_t;
  const float dbp_supine = (is_male ? 73.0f : 70.0f) + dbp_age_curve;

  const float ortho_sbp_drop = upright
      ? (1.0f + 16.5f * (1.0f - brs_gain) * (1.0f + 0.65f * dehyd_01 + 1.2f * loss))
      : 0.0f;
  const float ortho_dbp_shift = upright
      ? (3.2f * brs_gain - 5.5f * (1.0f - brs_gain) * (0.55f + 0.45f * dehyd_01))
      : 0.0f;

  // Attenuated geriatric baroreflex lowers hemorrhagic compensation threshold slightly in 90y
  const float decomp_thresh = 0.16f - 0.04f * sen_t;
  const float hypo_drop = std::max(0.0f, loss - decomp_thresh) * (185.0f + 30.0f * (1.0f - brs_gain));
  out.systolic_bp_mmhg = clampf(
      sbp_supine - ortho_sbp_drop + 54.0f * ex_01 * (0.85f + 0.15f * brs_gain) +
          22.0f * stress - hypo_drop,
      42.0f, 235.0f);
  out.diastolic_bp_mmhg = clampf(
      dbp_supine + ortho_dbp_shift + 6.0f * ex_01 + 12.0f * stress +
          (loss < 0.28f ? 18.0f * loss * brs_gain : -95.0f * (loss - 0.24f)),
      25.0f, 130.0f);
  if (out.diastolic_bp_mmhg > out.systolic_bp_mmhg - 12.0f) {
    out.diastolic_bp_mmhg = std::max(22.0f, out.systolic_bp_mmhg - 12.0f);
  }
  out.pulse_pressure_mmhg = out.systolic_bp_mmhg - out.diastolic_bp_mmhg;
  out.map_mmhg = out.diastolic_bp_mmhg + out.pulse_pressure_mmhg / 3.0f;

  // Canonical Baker Injury Severity Score (ISS = sum of squares of 3 highest AIS regions; AIS 6 -> 75)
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

  // TRISS-inspired logistic trauma survival probability conditioned on ISS, shock, age, hypothermia & care level
  float care_bonus = 0.0f;
  switch (in.care_setting) {
    case MedicalCareSetting::Level1TraumaCenter: care_bonus = +1.35f; break;
    case MedicalCareSetting::UrbanEMS15Min:      care_bonus = +0.55f; break;
    case MedicalCareSetting::RuralEMS60Min:      care_bonus = -0.65f; break;
    case MedicalCareSetting::WildernessRemote:   care_bonus = -1.95f; break;
  }
  const float hypo_pen = std::max(0.0f, 35.5f - in.core_temp_c) * 0.55f;
  const float age_pen = (age > 55.0f) ? ((age - 55.0f) * 0.045f + 0.35f * sen_t) : 0.0f;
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
  const float age_t = clamp01((age - 23.0f) / 67.0f);
  const float sen_t = smoothstep01(58.0f, 92.0f, age);
  const float hr = std::fmod(std::max(0.0f, in.circadian_hour_0_24), 24.0f);
  const float stress = clamp01(in.acute_stress_01);
  const float ex = clamp01(in.exercise_01);
  const float gluc = clamp01(in.postprandial_glucose_01);
  const float aff = clamp01(in.social_affection_01);

  // Circadian Cortisol Awakening Response (CAR): sharp morning peak ~08:15 (~480-540 nmol/L),
  // afternoon plateau (~250 nmol/L), and quiescent nocturnal nadir ~23:30-02:30 (~95-145 nmol/L).
  // Aging mildly flattens diurnal cortisol rhythm with slightly elevated nocturnal nadir (Van Cauter 1996).
  auto circ_dist_h = [](float a, float b) -> float {
    const float d = std::fabs(a - b);
    return std::min(d, 24.0f - d);
  };
  const float cort_car = gauss(circ_dist_h(hr, 8.2f), 2.7f);
  const float cort_day = 0.35f * gauss(circ_dist_h(hr, 13.5f), 4.2f);
  const float cort_circ = clampf(cort_car + cort_day, 0.0f, 1.15f);
  const float cort_nadir = 95.0f + 38.0f * sen_t;
  const float cort_amp = 375.0f * (1.0f - 0.14f * sen_t);
  e.cortisol_nmol_l = (cort_nadir + cort_amp * cort_circ) * (1.0f + 1.35f * stress + 0.35f * ex);

  // Catecholamines: baseline plasma noradrenaline rises gently with age (sympathetic spillover),
  // while maximal adrenal medullary adrenaline surge blunts slightly at 90y.
  e.adrenaline_pmol_l    = 140.0f * (1.0f + (7.5f * stress + 4.2f * ex) * (1.0f - 0.18f * sen_t));
  e.noradrenaline_pmol_l = 1250.0f * (1.0f + 0.35f * sen_t) * (1.0f + 3.4f * stress + 3.8f * ex);

  // Sex steroid axes (dimorphic & adult age-coupled, including female menstrual cycle & menopause transition)
  if (is_male) {
    // Male testosterone declines ~1%/yr after age 30, steeper in late nonagenarian senescence
    const float t_age = 1.0f - 0.34f * clamp01((age - 30.0f) / 60.0f) - 0.14f * sen_t;
    e.testosterone_nmol_l = std::max(4.5f, 21.5f * t_age * (0.90f + 0.16f * cort_circ) * (1.0f - 0.18f * stress));
    e.estradiol_pmol_l = 105.0f * (0.88f + 0.25f * static_cast<float>(genome.metabolic.body_fat_fraction));
    e.progesterone_nmol_l = 0.9f;
  } else {
    // Smooth logistic menopause centered at 51y (consistent with biofluid_secretion_physiology.cpp)
    const float meno = 1.0f / (1.0f + std::exp(-(age - 51.0f) / 2.2f));
    const float day = (genome.physiology.menstrual_cycle_day > 0.5)
                          ? static_cast<float>(std::fmod(genome.physiology.menstrual_cycle_day - 1.0, 28.0) + 1.0)
                          : 10.0f;  // Default late follicular baseline for 23y female
    const float e2_cycle = 160.0f + 820.0f * gauss(day - 13.0f, 2.8f) + 340.0f * gauss(day - 21.0f, 3.8f);
    const float p4_cycle = 1.2f + 42.0f * gauss(day - 21.5f, 3.5f);
    const float e2_post = 52.0f * (1.0f - 0.30f * sen_t);
    e.estradiol_pmol_l    = e2_cycle * (1.0f - meno) + e2_post * meno;
    e.progesterone_nmol_l = p4_cycle * (1.0f - meno) + 0.6f * meno;
    e.testosterone_nmol_l = 1.45f * (1.0f - 0.26f * age_t - 0.16f * sen_t);
  }

  // Metabolic pancreatic axis (Insulin vs Glucagon reciprocal control + mild geriatric insulin resistance)
  e.insulin_pmol_l = (32.0f + 12.0f * sen_t) + 290.0f * std::pow(gluc, 1.35f) * (1.0f - 0.40f * ex) * (1.0f + 0.18f * sen_t);
  e.glucagon_ng_l  = 98.0f * (1.0f - 0.52f * gluc) * (1.0f + 0.65f * ex + 0.25f * stress);

  // Thyroid axis (Free T3 declines more distinctly than Free T4 in nonagenarians)
  e.free_t3_pmol_l = 5.3f * (1.0f - 0.14f * age_t - 0.10f * sen_t);
  e.free_t4_pmol_l = 16.0f * (1.0f - 0.06f * age_t - 0.03f * sen_t);

  // Pineal Melatonin circadian peak (~02:30 AM, suppressed during daylight hours & attenuated with age)
  const float dist_230 = std::min(std::fabs(hr - 2.5f), 24.0f - std::fabs(hr - 2.5f));
  e.melatonin_pg_ml = (4.0f + 78.0f * gauss(dist_230, 2.6f)) * (1.0f - 0.42f * age_t - 0.18f * sen_t);

  // Affective / Neuromodulatory axis (Beta-Endorphin, Oxytocin, Dopamine, Serotonin)
  e.beta_endorphin_pg_ml = 18.0f + 62.0f * std::pow(ex, 1.2f) + 18.0f * aff + 14.0f * stress;
  e.oxytocin_pg_ml       = 10.0f + 44.0f * aff * (is_male ? 0.88f : 1.08f);
  e.dopamine_relative_01 = clampf(0.42f + 0.28f * ex + 0.26f * aff - 0.16f * stress - 0.08f * sen_t, 0.10f, 1.0f);
  e.serotonin_relative_01 = clampf(
      0.48f + 0.18f * (1.0f - gauss(dist_230, 4.0f)) + 0.20f * aff + 0.12f * ex - 0.22f * stress - 0.05f * sen_t,
      0.10f, 1.0f);
  return e;
}

}  // namespace bs::physiology
