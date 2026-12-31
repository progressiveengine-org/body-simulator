// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/gi_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {
constexpr float kPiF = 3.14159265358979323846f;
}  // namespace

GiPhysiologyState evaluate_gi_physiology(
    const BodyGenome& genome,
    const GiPhysiologyInput& input) {
  GiPhysiologyState st{};
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age = std::clamp(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float h_m = std::clamp(static_cast<float>(genome.height_m), 1.35f, 2.25f);
  const float age_01 = std::clamp((age - 23.0f) / 62.0f, 0.0f, 1.0f);

  const float prand = std::clamp(input.prandial_state_01, 0.0f, 1.0f);
  const float fat_f = std::clamp(input.meal_fat_fraction_01, 0.0f, 1.0f);
  const float t_min = std::clamp(input.time_since_meal_min, 0.0f, 480.0f);
  const float vagal = std::clamp(input.vagal_tone_01, 0.0f, 1.0f);
  const float co_ml_min = std::clamp(input.cardiac_output_l_min, 2.5f, 26.0f) * 1000.0f;
  const float ph_cyc = input.peristalsis_phase_01 - std::floor(input.peristalsis_phase_01);
  const float bristol_in = std::clamp(input.bristol_scale_1to7, 1.0f, 7.0f);
  const float diar_in = std::clamp(input.diarrhea_severity_01, 0.0f, 1.0f);
  // Explicit Bristol 1..7 is honored directly; positive diarrhea_severity_01 drives Bristol upward toward 7.0.
  const float eff_bristol = (diar_in > 0.0f)
      ? std::clamp(std::max(bristol_in, 3.8f + 3.2f * std::pow(diar_in, 0.82f)), 1.0f, 7.0f)
      : bristol_in;
  const float soft_u = std::clamp((eff_bristol - 3.8f) / 3.2f, 0.0f, 1.0f);
  const float constip_u = std::clamp((3.8f - eff_bristol) / 2.8f, 0.0f, 1.0f);
  const float eff_diar = std::max(diar_in, soft_u);

  // 1. Adult GI Morphometry (stature & biological sex scaling)
  const float h_ratio = h_m / (is_male ? 1.78f : 1.74f);
  st.esophagus_length_cm = (is_male ? 26.0f : 24.4f) * std::pow(h_ratio, 0.85f);
  st.gastric_resting_volume_ml = (is_male ? 62.0f : 52.0f) * std::pow(h_ratio, 1.15f);
  st.gastric_max_capacity_ml = (is_male ? 1480.0f : 1280.0f) * std::pow(h_ratio, 1.20f) * (1.0f - 0.08f * age_01);
  st.small_intestine_length_m = (is_male ? 6.45f : 5.95f) * std::pow(h_ratio, 0.72f);
  st.large_intestine_length_m = (is_male ? 1.56f : 1.46f) * std::pow(h_ratio, 0.70f);
  st.mucosal_absorptive_area_m2 = (is_male ? 36.0f : 32.0f) * std::pow(h_ratio, 0.85f) * (1.0f - 0.12f * age_01);

  // 2. Gastric Emptying Kinetics (Siegel power-exponential curve; fat & low vagal tone delay t50!)
  const float meal_vol = (input.meal_volume_ml >= 0.0f)
                             ? std::clamp(input.meal_volume_ml, 0.0f, 1200.0f)
                             : (prand * 620.0f);
  const float base_t50 = 42.0f + 56.0f * (0.35f + 0.65f * prand) + 48.0f * fat_f;
  st.gastric_emptying_t50_min = base_t50 * (1.0f + 0.14f * age_01) * (1.28f - 0.34f * vagal);

  float retained_frac = 0.0f;
  if (meal_vol > 1.0f && prand > 0.01f) {
    // Power-exponential gastric retention: R(t) = exp(-ln(2) * (t / t50)^1.35)
    const float u = t_min / std::max(18.0f, st.gastric_emptying_t50_min);
    retained_frac = std::exp(-0.693147f * std::pow(u, 1.35f));
  }
  const float current_meal_in_stomach = meal_vol * retained_frac;
  const float meal_delivered_to_duod = meal_vol * (1.0f - retained_frac);
  st.gastric_current_volume_ml = std::clamp(
      st.gastric_resting_volume_ml + current_meal_in_stomach,
      st.gastric_resting_volume_ml, st.gastric_max_capacity_ml);

  // 3. Regional Luminal pH Gradient (authentic HCl secretion, meal buffering, Brunner/HCO3- neutralization, SCFA)
  st.esophagus_ph = 6.92f - 0.08f * prand;
  const float fasting_gastric_ph = 1.65f + 0.55f * age_01;  // Mild adult senescent hypochlorhydria
  const float buffer_boost = 2.10f * std::clamp(current_meal_in_stomach / 450.0f, 0.0f, 1.0f);
  st.gastric_ph = std::clamp(fasting_gastric_ph + buffer_boost - 0.35f * vagal * prand, 1.40f, 4.60f);
  const float acid_load_01 = std::clamp(meal_delivered_to_duod / 380.0f, 0.0f, 1.0f);
  st.duodenum_ph = std::clamp(6.45f - 0.42f * acid_load_01 + 0.12f * vagal, 5.70f, 6.80f);
  st.jejunum_ph = 6.82f + 0.08f * acid_load_01;
  st.ileum_ph = 7.42f - 0.05f * age_01;
  st.colon_ph = std::clamp(6.75f - 0.28f * prand, 6.10f, 7.05f);

  // 4. Sphincter Pressures, Slow-Wave BER & Segmental Transit
  st.les_pressure_mmhg = std::clamp(23.5f - 4.2f * fat_f * prand - 3.0f * age_01 + 2.5f * vagal, 12.0f, 34.0f);
  st.pyloric_tone_mmhg = std::clamp(11.0f + 7.5f * fat_f * prand - 3.5f * vagal * (1.0f - fat_f), 5.0f, 24.0f);
  st.ileocecal_valve_tone_mmhg = std::clamp(15.5f + 3.0f * prand - 2.0f * age_01, 10.0f, 24.0f);
  st.gastric_ber_cpm = 3.0f + 0.18f * (vagal - 0.5f) - 0.08f * age_01;
  st.duodenal_ber_cpm = 11.6f + 0.45f * (vagal - 0.5f) - 0.25f * age_01;
  st.ileal_ber_cpm = 8.4f + 0.35f * (vagal - 0.5f) - 0.20f * age_01;
  st.small_bowel_transit_hr = std::clamp((3.7f + 0.85f * fat_f) * (1.22f - 0.30f * vagal) * (1.0f + 0.10f * age_01), 2.4f, 6.5f);
  const float base_colonic_hr = std::clamp((30.0f + 9.5f * age_01 + (is_male ? -2.0f : 3.5f)) * (1.25f - 0.32f * vagal), 18.0f, 56.0f);
  // Constipation lengthens colonic transit; secretory/osmotic diarrhea accelerates transit dramatically.
  if (constip_u > 0.0f) {
    st.colonic_transit_hr = std::clamp(base_colonic_hr * (1.0f + 1.15f * constip_u), 18.0f, 110.0f);
  } else if (eff_diar > 0.0f) {
    const float speed_mult = 1.0f - 0.84f * std::pow(eff_diar, 0.90f);
    st.colonic_transit_hr = std::clamp(base_colonic_hr * speed_mult, 3.5f, 56.0f);
  } else {
    st.colonic_transit_hr = base_colonic_hr;
  }

  // 5. Secretion, Guyton-Hall 9 L/day Fluid Absorption Balance & Bristol 1-7 / Diarrhea Rheology
  st.gastric_acid_secretion_ml_day = (1600.0f + 950.0f * prand * (0.4f + 0.6f * vagal)) * (1.0f - 0.16f * age_01);
  const float oral_intake_l = 1.8f + 0.7f * prand;
  const float secretory_surge_l = (eff_diar > 0.0f) ? (2.40f * std::pow(eff_diar, 1.70f)) : 0.0f;
  const float endogenous_secretions_l =
      1.5f + (st.gastric_acid_secretion_ml_day * 0.001f) + 0.72f + 1.45f + 1.80f + secretory_surge_l;
  st.total_gi_fluid_load_l_day = oral_intake_l + endogenous_secretions_l;

  const float sb_abs_frac = (eff_diar > 0.0f)
                                ? (0.842f - 0.212f * std::pow(eff_diar, 1.40f))
                                : 0.842f;
  st.small_bowel_fluid_absorbed_l_day = st.total_gi_fluid_load_l_day * sb_abs_frac;
  const float ileocecal_inflow_l = st.total_gi_fluid_load_l_day - st.small_bowel_fluid_absorbed_l_day;

  if (eff_diar <= 0.0f && constip_u <= 0.0f) {
    // 100% exact preservation of baseline healthy adult fluid balance
    st.stool_water_output_ml_day = std::clamp(ileocecal_inflow_l * 1000.0f * 0.108f, 95.0f, 240.0f);
  } else if (constip_u > 0.0f) {
    const float base_stool_ml = std::clamp(ileocecal_inflow_l * 1000.0f * 0.108f, 95.0f, 240.0f);
    st.stool_water_output_ml_day = std::clamp(base_stool_ml * (1.0f - 0.52f * constip_u), 40.0f, 240.0f);
  } else {
    // Secretory/osmotic colonic overflow: rises smoothly from ~150 mL/day up to 2800-3500+ mL/day at Bristol 7!
    const float escape_frac = 0.108f + 0.612f * std::pow(eff_diar, 1.55f);
    st.stool_water_output_ml_day = std::clamp(ileocecal_inflow_l * 1000.0f * escape_frac, 95.0f, 6500.0f);
  }
  st.colon_fluid_absorbed_l_day = std::max(0.25f, ileocecal_inflow_l - st.stool_water_output_ml_day * 0.001f);

  // Bristol Stool Form Scale 1-7 luminal water fraction & viscoelastic slurry viscosity (Woolley 2014; Penn 2018)
  st.bristol_scale_1to7 = eff_bristol;
  st.diarrhea_severity_01 = eff_diar;
  const float b_u = std::clamp((eff_bristol - 1.0f) / 6.0f, 0.0f, 1.0f);
  st.luminal_water_fraction_01 = std::clamp(0.58f + 0.37f * std::pow(b_u, 0.92f), 0.55f, 0.965f);
  st.colonic_fluid_viscosity_pa_s = std::exp(4.22f - 1.25f * b_u - 6.66f * b_u * b_u);

  // 6. Splanchnic GI Perfusion (Postprandial Hyperemia + Sympathetic Vasoconstriction)
  const float symp_penalty = 0.58f + 0.42f * vagal;  // Fight-or-flight shunts blood away from GI!
  const float postprandial_boost = 1.0f + 0.58f * prand * (0.45f + 0.55f * (1.0f - 0.45f * retained_frac));
  const float resting_splanchnic_frac = 0.185f * (1.0f - 0.08f * age_01);
  st.splanchnic_gi_flow_ml_min = std::clamp(
      co_ml_min * resting_splanchnic_frac * postprandial_boost * symp_penalty,
      320.0f, co_ml_min * 0.36f);
  st.sma_blood_flow_ml_min = st.splanchnic_gi_flow_ml_min * 0.54f;
  st.ima_blood_flow_ml_min = st.splanchnic_gi_flow_ml_min * 0.16f;

  // 7. Intraluminal Gas (Gastric Fundus Air Bubble / Magenblase + Colonic Gas)
  st.gastric_fundus_air_ml = 38.0f + 42.0f * prand * (0.35f + 0.65f * retained_frac);
  st.colonic_gas_ml = 110.0f + 55.0f * prand + 22.0f * age_01;

  // 8. Live 3D Morph Drivers
  st.gastric_distension_01 = std::clamp(
      (st.gastric_current_volume_ml - st.gastric_resting_volume_ml) / 560.0f,
      0.0f, 1.15f);
  const float peristaltic_amp = (0.38f + 0.62f * prand) * (0.45f + 0.55f * vagal);
  st.peristaltic_wave_01 = std::sin(ph_cyc * 2.0f * kPiF) * peristaltic_amp;

  if (eff_diar > 0.65f) {
    st.digestive_phase_name = "Acute Secretory/Osmotic Diarrhea (Colonic Hyperperistalsis)";
  } else if (prand < 0.08f || meal_vol < 15.0f) {
    st.digestive_phase_name = "Fasting (Interdigestive MMC)";
  } else if (t_min < 15.0f) {
    st.digestive_phase_name = "Cephalic / Early Gastric Receptive Relaxation";
  } else if (retained_frac > 0.45f) {
    st.digestive_phase_name = "Peak Gastric Trituration & Duodenal Emptying";
  } else {
    st.digestive_phase_name = "Postprandial Intestinal Absorption & Splanchnic Hyperemia";
  }
  return st;
}

}  // namespace bs::physiology
