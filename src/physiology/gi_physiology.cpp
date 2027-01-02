// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/gi_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr float kPiF = 3.14159265358979323846f;

float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

float smoothstep(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

float gauss(float x, float mu, float sigma) noexcept {
  const float d = (x - mu) / std::max(1e-5f, sigma);
  return std::exp(-0.5f * d * d);
}

struct GastricEmptyingResult {
  float t50_min = 82.0f;
  float retained_frac = 0.0f;
  float solid_frac_01 = 0.0f;
};

/// Evaluates biphasic liquid-vs-solid gastric emptying (Hunt & Stubbs 1975; Siegel 1988; Camilleri 2007).
/// Clear liquids empty via first-order pressure-driven kinetics (beta = 1.0, t50 ~22-32 min),
/// while solid/lipid meals exhibit an antral trituration lag phase (beta ~1.5-1.75) and CCK/ileal brake.
GastricEmptyingResult evaluate_gastric_emptying(
    bool is_male,
    float prand,
    float fat_f,
    float meal_vol_ml,
    float t_min,
    float eff_vagal,
    float age_01,
    float over85_01,
    bool is_supine) noexcept {
  GastricEmptyingResult ge{};

  // Partition clear-liquid bolus (water/broth: low fat & modest prandial solid signal) vs solid meal
  ge.solid_frac_01 = clamp01(
      smoothstep(0.02f, 0.22f, fat_f) * 0.65f + smoothstep(0.25f, 0.75f, prand) * 0.55f);

  // Liquid emptying t50 (~22-32 min; larger clear-water volumes stretch fundus and empty briskly)
  const float t50_liquid = 20.0f + 12.0f * clamp01(1.0f - meal_vol_ml / 600.0f);

  // Solid emptying t50 (~80-100 min balanced solid -> ~125-155 min high-fat CCK/ileal brake)
  // Mild sex dimorphism (Datz 1987: premenopausal females ~8% slower solid t50 than males)
  const float t50_solid = 56.0f + 22.0f * prand + 62.0f * std::pow(fat_f, 0.95f) + (is_male ? -4.5f : 3.5f);

  const float base_t50 = t50_liquid + (t50_solid - t50_liquid) * ge.solid_frac_01;
  const float age_delay = 1.0f + 0.14f * age_01 + 0.06f * over85_01;
  const float vagal_mod = 1.28f - 0.34f * eff_vagal;
  const float supine_delay = is_supine ? 1.14f : 1.0f;  // Gravity assists upright gastric emptying
  ge.t50_min = std::clamp(base_t50 * age_delay * vagal_mod * supine_delay, 14.0f, 260.0f);

  if (meal_vol_ml > 1.0f && prand > 0.01f) {
    // Power-exponential retention R(t) = exp(-ln(2) * (t / t50)^beta):
    //   beta = 1.00 for clear water (zero lag); beta = 1.55-1.75 for solid/fatty meals (antral trituration lag)
    const float beta_lag = 1.0f + 0.55f * ge.solid_frac_01 + 0.25f * fat_f * ge.solid_frac_01;
    const float u = t_min / std::max(14.0f, ge.t50_min);
    ge.retained_frac = std::exp(-0.693147f * std::pow(u, beta_lag));
  }
  return ge;
}

}  // namespace

GiPhysiologyState evaluate_gi_physiology(
    const BodyGenome& genome,
    const GiPhysiologyInput& input) {
  GiPhysiologyState st{};
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age = std::clamp(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float h_m = std::clamp(static_cast<float>(genome.height_m), 1.35f, 2.25f);
  const float age_01 = clamp01((age - 23.0f) / 62.0f);
  // Geriatric enteric motility & mucosal reserve coordinate (strictly 0.0 for age <= 65)
  const float geri_01 = smoothstep(65.0f, 92.0f, age);
  const float over85_01 = clamp01((age - 85.0f) / 10.0f);
  const bool is_supine =
      (genome.initial_pose == PosePreset::LyingSupine || genome.initial_pose == PosePreset::LyingProne);
  const float body_hyd = std::clamp(static_cast<float>(genome.metabolic.hydration_fraction), 0.65f, 1.25f);
  const float exert_w = static_cast<float>(genome.physiology.metabolic_exertion_w);

  const float prand = clamp01(input.prandial_state_01);
  const float fat_f = clamp01(input.meal_fat_fraction_01);
  const float t_min = std::clamp(input.time_since_meal_min, 0.0f, 480.0f);
  const float vagal_in = clamp01(input.vagal_tone_01);
  // Vigorous athletic exertion (>160 W) triggers sympathetic GI inhibition (zero effect at basal 85 W)
  const float exert_symp = smoothstep(160.0f, 650.0f, exert_w);
  const float vagal = std::clamp(vagal_in * (1.0f - 0.45f * exert_symp), 0.05f, 1.0f);
  const float co_ml_min = std::clamp(input.cardiac_output_l_min, 2.5f, 26.0f) * 1000.0f;
  const float ph_cyc = input.peristalsis_phase_01 - std::floor(input.peristalsis_phase_01);
  const float bristol_in = std::clamp(input.bristol_scale_1to7, 1.0f, 7.0f);
  const float diar_in = clamp01(input.diarrhea_severity_01);

  // Explicit Bristol 1..7 is honored directly; positive diarrhea_severity_01 drives Bristol upward toward 7.0.
  const float eff_bristol = (diar_in > 0.0f)
      ? std::clamp(std::max(bristol_in, 3.8f + 3.2f * std::pow(diar_in, 0.82f)), 1.0f, 7.0f)
      : bristol_in;
  const float soft_u = clamp01((eff_bristol - 3.8f) / 3.2f);
  const float constip_u = clamp01((3.8f - eff_bristol) / 2.8f);
  const float eff_diar = std::max(diar_in, soft_u);

  // Circadian/autonomic gastrocolic reflex (peaks ~20-45 min postprandially when awake/upright,
  // strongly attenuated during nocturnal supine rest per Rao 2001).
  const float gastrocolic_01 =
      prand * gauss(t_min, 30.0f, 22.0f) * (0.55f + 0.45f * vagal) * (is_supine ? 0.42f : 1.0f);
  const float nocturnal_quiescence = is_supine ? 0.75f : 1.0f;

  // 1. Adult GI Morphometry (stature, biological sex & continuous aging through 90y)
  const float h_ratio = h_m / (is_male ? 1.78f : 1.74f);
  st.esophagus_length_cm = (is_male ? 26.0f : 24.4f) * std::pow(h_ratio, 0.85f);
  st.gastric_resting_volume_ml = (is_male ? 62.0f : 52.0f) * std::pow(h_ratio, 1.15f);
  st.gastric_max_capacity_ml =
      (is_male ? 1480.0f : 1280.0f) * std::pow(h_ratio, 1.20f) * (1.0f - 0.08f * age_01 - 0.03f * over85_01);
  st.small_intestine_length_m = (is_male ? 6.45f : 5.95f) * std::pow(h_ratio, 0.72f);
  st.large_intestine_length_m = (is_male ? 1.56f : 1.46f) * std::pow(h_ratio, 0.70f);
  st.mucosal_absorptive_area_m2 =
      (is_male ? 36.0f : 32.0f) * std::pow(h_ratio, 0.85f) * (1.0f - 0.12f * age_01 - 0.04f * over85_01);

  // 2. Biphasic Liquid-vs-Solid Gastric Emptying Kinetics
  const float meal_vol = (input.meal_volume_ml >= 0.0f)
                             ? std::clamp(input.meal_volume_ml, 0.0f, 1200.0f)
                             : (prand * 620.0f);
  const GastricEmptyingResult ge = evaluate_gastric_emptying(
      is_male, prand, fat_f, meal_vol, t_min, vagal, age_01, over85_01, is_supine);
  st.gastric_emptying_t50_min = ge.t50_min;
  const float retained_frac = ge.retained_frac;

  const float current_meal_in_stomach = meal_vol * retained_frac;
  const float meal_delivered_to_duod = meal_vol * (1.0f - retained_frac);
  st.gastric_current_volume_ml = std::clamp(
      st.gastric_resting_volume_ml + current_meal_in_stomach,
      st.gastric_resting_volume_ml, st.gastric_max_capacity_ml);

  // 3. Regional Luminal pH Gradient (HCl secretion, meal protein/fluid buffering, Brunner/HCO3- neutralization, SCFA)
  st.esophagus_ph = 6.92f - 0.08f * prand - (is_supine ? 0.06f * prand : 0.0f);
  const float fasting_gastric_ph = 1.65f + 0.55f * age_01 + 0.18f * over85_01;  // Senescent hypochlorhydria
  const float buffer_boost = 2.10f * clamp01(current_meal_in_stomach / 450.0f) * (0.65f + 0.35f * ge.solid_frac_01);
  st.gastric_ph = std::clamp(fasting_gastric_ph + buffer_boost - 0.35f * vagal * prand, 1.40f, 4.60f);
  const float acid_load_01 = clamp01(meal_delivered_to_duod / 380.0f);
  st.duodenum_ph = std::clamp(6.45f - 0.42f * acid_load_01 + 0.12f * vagal, 5.70f, 6.80f);
  st.jejunum_ph = 6.82f + 0.08f * acid_load_01;
  st.ileum_ph = 7.42f - 0.05f * age_01;
  st.colon_ph = std::clamp(6.75f - 0.28f * prand, 6.10f, 7.05f);

  // 4. Sphincter Pressures, Slow-Wave BER & Autonomic/Circadian Segmental Transit
  const float supine_les_drop = is_supine ? 1.8f : 0.0f;
  st.les_pressure_mmhg = std::clamp(
      23.5f - 4.2f * fat_f * prand - 3.0f * age_01 - 1.2f * geri_01 + 2.5f * vagal - supine_les_drop,
      12.0f, 34.0f);
  st.pyloric_tone_mmhg = std::clamp(
      11.0f + 7.5f * fat_f * prand * ge.solid_frac_01 - 3.5f * vagal * (1.0f - fat_f) + 2.5f * exert_symp,
      5.0f, 25.0f);
  st.ileocecal_valve_tone_mmhg = std::clamp(
      15.5f + 3.0f * prand - 2.0f * age_01 - 0.8f * over85_01, 10.0f, 24.0f);

  // ICC slow-wave Basic Electrical Rhythm (BER) modulated by vagal tone & geriatric enteric slowing
  st.gastric_ber_cpm = 3.0f + 0.18f * (vagal - 0.5f) - 0.08f * age_01 - 0.04f * geri_01;
  st.duodenal_ber_cpm = 11.6f + 0.45f * (vagal - 0.5f) - 0.25f * age_01 - 0.10f * geri_01;
  st.ileal_ber_cpm = 8.4f + 0.35f * (vagal - 0.5f) - 0.20f * age_01 - 0.08f * geri_01;

  st.small_bowel_transit_hr = std::clamp(
      (3.7f + 0.85f * fat_f) * (1.22f - 0.30f * vagal) * (1.0f + 0.10f * age_01 + 0.04f * over85_01),
      2.4f, 6.8f);

  // Colonic transit: age-dependent myenteric plexus slowing, nocturnal supine quiescence, gastrocolic reflex
  const float base_colonic_hr = std::clamp(
      (30.0f + 9.5f * age_01 + 4.5f * over85_01 + (is_male ? -2.0f : 3.5f)) *
          (1.25f - 0.32f * vagal) * (is_supine ? 1.14f : 1.0f) * (1.0f - 0.08f * gastrocolic_01),
      16.0f, 64.0f);

  // Lewis & Heaton (1997) Bristol 1..7 colonic transit coupling
  if (constip_u > 0.0f) {
    st.colonic_transit_hr = std::clamp(
        base_colonic_hr * (1.0f + 1.25f * std::pow(constip_u, 1.05f)), 16.0f, 115.0f);
  } else if (eff_diar > 0.0f) {
    const float speed_mult = 1.0f - 0.84f * std::pow(eff_diar, 0.90f);
    st.colonic_transit_hr = std::clamp(base_colonic_hr * speed_mult, 3.5f, 60.0f);
  } else {
    st.colonic_transit_hr = base_colonic_hr;
  }

  // 5. Secretion, Guyton-Hall 9 L/day Fluid Absorption Balance & Colonic Water / Bristol 1-7 Rheology
  st.gastric_acid_secretion_ml_day =
      (1600.0f + 950.0f * prand * (0.4f + 0.6f * vagal)) * (1.0f - 0.16f * age_01 - 0.05f * over85_01);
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

  // Systemic dehydration activates aldosterone-driven colonic ENaC water extraction (0.0 at default hyd == 1.0)
  const float dehyd_reclaim = clamp01((1.0f - body_hyd) / 0.35f) * 0.22f;

  if (eff_diar <= 0.0f && constip_u <= 0.0f) {
    // Exact preservation of baseline healthy adult fluid balance at Bristol 3.8
    const float base_stool_ml = ileocecal_inflow_l * 1000.0f * (0.108f * (1.0f - dehyd_reclaim));
    st.stool_water_output_ml_day = std::clamp(base_stool_ml, 85.0f, 240.0f);
  } else if (constip_u > 0.0f) {
    // Prolonged mucosal contact time in slow-transit constipation removes excess luminal water
    const float transit_reclaim = 1.0f - 0.54f * std::pow(constip_u, 0.96f);
    const float base_stool_ml = std::clamp(ileocecal_inflow_l * 1000.0f * 0.108f, 95.0f, 240.0f);
    st.stool_water_output_ml_day = std::clamp(
        base_stool_ml * transit_reclaim * (1.0f - dehyd_reclaim), 38.0f, 240.0f);
  } else {
    // Secretory/osmotic colonic overflow exceeds ~4.5-5.0 L/d mucosal capacity -> rises smoothly to ~3000+ mL/d
    const float escape_frac = 0.108f + 0.612f * std::pow(eff_diar, 1.55f);
    st.stool_water_output_ml_day = std::clamp(ileocecal_inflow_l * 1000.0f * escape_frac, 95.0f, 6500.0f);
  }
  // Colonic mucosal absorption respects physiological ~5.0 L/day maximum absorptive ceiling & water balance
  st.colon_fluid_absorbed_l_day = std::clamp(
      ileocecal_inflow_l - st.stool_water_output_ml_day * 0.001f, 0.25f, 5.20f);

  // Bristol Stool Form Scale 1-7 luminal water fraction & viscoelastic slurry viscosity (Woolley 2014; Penn 2018)
  st.bristol_scale_1to7 = eff_bristol;
  st.diarrhea_severity_01 = eff_diar;
  const float b_u = clamp01((eff_bristol - 1.0f) / 6.0f);
  const float hyd_water_shift = -0.04f * dehyd_reclaim * (1.0f - eff_diar);
  st.luminal_water_fraction_01 = std::clamp(
      0.58f + 0.37f * std::pow(b_u, 0.92f) + hyd_water_shift, 0.54f, 0.965f);
  const float visc_hyd_mult = 1.0f + 0.35f * dehyd_reclaim * (1.0f - eff_diar);
  st.colonic_fluid_viscosity_pa_s =
      std::exp(4.22f - 1.25f * b_u - 6.66f * b_u * b_u) * visc_hyd_mult;

  // 6. Splanchnic GI Perfusion (Postprandial Hyperemia + Sympathetic/Exertional Vasoconstriction)
  const float symp_penalty = (0.58f + 0.42f * vagal) * (1.0f - 0.18f * exert_symp);
  const float postprandial_boost =
      1.0f + 0.58f * prand * (0.45f + 0.55f * (1.0f - 0.45f * retained_frac)) *
                 (0.75f + 0.25f * ge.solid_frac_01);
  const float resting_splanchnic_frac = 0.185f * (1.0f - 0.08f * age_01 - 0.04f * over85_01);
  st.splanchnic_gi_flow_ml_min = std::clamp(
      co_ml_min * resting_splanchnic_frac * postprandial_boost * symp_penalty,
      300.0f, co_ml_min * 0.36f);
  st.sma_blood_flow_ml_min = st.splanchnic_gi_flow_ml_min * 0.54f;
  st.ima_blood_flow_ml_min = st.splanchnic_gi_flow_ml_min * 0.16f;

  // 7. Intraluminal Gas (Gastric Fundus Air Bubble / Magenblase + Colonic Gas)
  st.gastric_fundus_air_ml = 38.0f + 42.0f * prand * (0.35f + 0.65f * retained_frac);
  st.colonic_gas_ml = 110.0f + 55.0f * prand + 22.0f * age_01 + 8.0f * over85_01;

  // 8. Live 3D Morph Drivers (Gastrocolic Reflex + Fasting Interdigestive MMC Waveforms)
  st.gastric_distension_01 = std::clamp(
      (st.gastric_current_volume_ml - st.gastric_resting_volume_ml) / 560.0f,
      0.0f, 1.15f);
  const float peristaltic_amp = std::clamp(
      (0.38f + 0.62f * prand + 0.18f * gastrocolic_01) * (0.45f + 0.55f * vagal) *
          nocturnal_quiescence * (1.0f - 0.12f * geri_01),
      0.08f, 1.0f);
  // Asymmetric ICC smooth-muscle contraction / relaxation wave (bounded strictly inside [-1, +1])
  const float raw_wave = 0.85f * std::sin(ph_cyc * 2.0f * kPiF) +
                         0.15f * std::sin(ph_cyc * 4.0f * kPiF);
  st.peristaltic_wave_01 = std::clamp(raw_wave * peristaltic_amp, -1.0f, 1.0f);

  if (eff_diar > 0.65f) {
    st.digestive_phase_name = "Acute Secretory/Osmotic Diarrhea (Colonic Hyperperistalsis)";
  } else if (prand < 0.08f || meal_vol < 15.0f) {
    st.digestive_phase_name = "Fasting (Interdigestive MMC)";
  } else if (ge.solid_frac_01 < 0.25f) {
    st.digestive_phase_name = "Rapid Liquid Gastric Emptying & Duodenal Absorption";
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
