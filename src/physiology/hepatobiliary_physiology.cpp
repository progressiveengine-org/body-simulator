// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/hepatobiliary_physiology.h"

#include <algorithm>
#include <cmath>

#include "core/invariants.h"

namespace bs::physiology {

namespace {

constexpr float kPiF = 3.14159265358979323846f;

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

/// Evaluates hepatic functional clearance reserve using the well-stirred Rowland model with
/// age-related sinusoidal endothelial pseudocapillarization (Wynne 1989; Le Couteur & McLean 1998).
float evaluate_hepatic_clearance_reserve(
    float age_vol_factor,
    float age_flow_factor,
    float age_sen,
    float portal_resistance_mult) noexcept {
  // Sinusoidal endothelial defenestration ("pseudocapillarization") reduces O2 and substrate
  // transfer into the Space of Disse in 70-95y nonagenarians (~10-12% diffusion penalty).
  const float sinusoidal_perm = 1.0f - 0.11f * age_sen;
  // Intrinsic hepatocyte Phase-I CYP450 clearance scales with functional parenchymal volume & diffusion.
  const float cl_int_rel = age_vol_factor * sinusoidal_perm;
  // Well-stirred Rowland clearance: CL_H = (Q_H * CL_int) / (Q_H + CL_int), normalized at Q=1, CL_int=1.
  // Portal hypertension induces intrahepatic sinusoidal shunting that lowers effective extraction.
  const float shunt_atten = 1.0f / (1.0f + 0.16f * std::max(0.0f, portal_resistance_mult - 1.0f));
  const float q_rel = age_flow_factor * shunt_atten;
  const float cl_well_stirred = (2.0f * q_rel * cl_int_rel) / std::max(1e-4f, q_rel + cl_int_rel);
  return clampf(cl_well_stirred, 0.42f, 1.0f);
}

/// Postprandial duodenal I-cell CCK-8/33 Hill kinetics, gallbladder CCK-A contraction,
/// Sphincter of Oddi VIP/NO relaxation, and enterohepatic bile flow (Everson 1980; Wedmann 1991; Boyer 2013).
struct BiliaryCckDynamics {
  float gb_resting_vol_ml = 26.0f;
  float gb_ejection_frac_pct = 0.0f;
  float gb_contraction_01 = 0.0f;
  float gb_current_vol_ml = 26.0f;
  float bile_secretion_ml_day = 600.0f;
  float sphincter_oddi_mmhg = 15.5f;
};

BiliaryCckDynamics evaluate_biliary_cck_dynamics(
    float bsa_m2,
    float standard_liver_vol_ml,
    float hepatic_reserve_01,
    float age_over_30,
    float age_sen,
    float prandial_01) noexcept {
  BiliaryCckDynamics bd{};

  // Duodenal CCK secretion follows cooperative Hill saturation across postprandial chyme entry.
  constexpr float kHillN = 1.55f;
  constexpr float kK50 = 0.32f;
  const float p_n = std::pow(prandial_01, kHillN);
  const float k_n = std::pow(kK50, kHillN);
  const float cck_max = 1.0f / (1.0f + k_n);
  const float cck_01 = clamp01((p_n / (k_n + p_n)) / cck_max);

  // Fasting gallbladder volume expands mildly with age due to wall compliance creep (Wedmann 1991).
  bd.gb_resting_vol_ml = clampf(
      22.0f + 6.5f * (bsa_m2 - 1.50f) + 0.075f * age_over_30 + 2.2f * age_sen, 16.0f, 48.0f);

  // CCK-A smooth-muscle emptying efficiency peaks at ~71-73% in 22y young adults and attenuates
  // gently in 90y senescence (~59-62% peak GBEF), reflecting mild geriatric biliary stasis risk.
  const float age_gb_contractility = 1.0f - 0.13f * age_sen;
  bd.gb_ejection_frac_pct = clampf(72.5f * cck_01 * age_gb_contractility, 0.0f, 78.0f);
  bd.gb_contraction_01 = clamp01(bd.gb_ejection_frac_pct / 74.0f);
  bd.gb_current_vol_ml = bd.gb_resting_vol_ml * (1.0f - bd.gb_ejection_frac_pct * 0.01f);

  // Sphincter of Oddi tonic basal pressure (~15.5 mmHg fasting) relaxes via CCK/VIP/NO release
  // down to ~5.2 mmHg postprandially (~6.8 mmHg in 90y due to subtle papillary fibrosis).
  const float oddi_relax = 10.3f * cck_01 * (1.0f - 0.14f * age_sen);
  bd.sphincter_oddi_mmhg = clampf(15.5f + 0.8f * age_sen - oddi_relax, 4.0f, 18.0f);

  // Canalicular bile acid-dependent + secretin-driven ductular bile flow (Boyer 2013; Einarsson 1985):
  // enterohepatic bile salt recirculation amplifies secretion postprandially; 90y cholesterol 7-alpha-
  // hydroxylase decline attenuates maximal bile acid synthesis modestly alongside parenchymal reserve.
  const float bile_acid_choleresis = 625.0f + 395.0f * (0.45f * prandial_01 + 0.55f * cck_01);
  const float hepatic_mass_scale = standard_liver_vol_ml / 1350.0f;
  const float secretory_eff = 0.72f + 0.28f * hepatic_reserve_01;
  bd.bile_secretion_ml_day = clampf(bile_acid_choleresis * hepatic_mass_scale * secretory_eff, 380.0f, 1320.0f);
  return bd;
}

/// Hepatic glycogen buffering (portal glucose sensing -> net hepatic glucose uptake vs glycogenolysis)
/// coupled to endocrine pancreas insulin/glucagon secretion & first-pass hepatic insulin clearance
/// (Petersen 1998; Cherrington 1999; Basu et al. 2003; Moore et al. 2012).
struct HepaticGlycemicBuffer {
  float plasma_glucose_mg_dl = 87.0f;
  float plasma_insulin_uU_ml = 6.2f;
  float plasma_glucagon_pg_ml = 70.0f;
};

HepaticGlycemicBuffer evaluate_hepatic_glycogen_buffer(
    float prandial_01,
    float age_over_30,
    float age_sen,
    float hepatic_reserve_01,
    float standard_liver_vol_ml,
    float smmi,
    bool is_male,
    float portal_resistance_mult) noexcept {
  HepaticGlycemicBuffer gb{};

  // Glycogen buffering capacity scales with hepatocyte functional volume (~95-110 g peak adult store)
  // and peripheral skeletal-muscle glucose disposal reserve (SMMI).
  const float smmi_ref = is_male ? 9.2f : 7.6f;
  const float muscle_disp_fac = clampf(smmi / smmi_ref, 0.55f, 1.30f);
  const float liver_glyc_cap = clampf(
      (standard_liver_vol_ml / 1200.0f) * (0.55f + 0.45f * hepatic_reserve_01), 0.55f, 1.25f);

  // Mild physiological age-related insulin resistance + sarcopenic peripheral disposal drift.
  const float age_ir = 1.0f + 0.0032f * age_over_30 + 0.14f * age_sen +
                       0.12f * std::max(0.0f, 1.0f - muscle_disp_fac);
  // First-pass hepatic insulin extraction (~50-60% in healthy 22y) drops modestly in 90y
  // pseudocapillarization and in portal-systemic shunting (portal hypertension).
  const float first_pass_ins_clear = clampf(
      (0.75f + 0.25f * hepatic_reserve_01) / (1.0f + 0.12f * std::max(0.0f, portal_resistance_mult - 1.0f)),
      0.55f, 1.0f);

  // Net Hepatic Glucose Uptake (NHGU) buffers ~32-36% of portal postprandial glucose excursion
  // into hepatic glycogen in young adults, declining to ~22-25% in 90y aging.
  const float glycogen_uptake_frac = clampf(0.34f * (0.50f + 0.50f * liver_glyc_cap) / std::sqrt(age_ir), 0.16f, 0.42f);
  const float fasting_egp_drift = 0.065f * age_over_30 + 3.2f * age_sen;
  const float raw_meal_load_mg_dl = 59.0f * prandial_01 * (1.0f + 0.10f * (age_ir - 1.0f));
  const float buffered_excursion = raw_meal_load_mg_dl * (1.0f - glycogen_uptake_frac);

  gb.plasma_glucose_mg_dl = clampf(86.8f + fasting_egp_drift + buffered_excursion, 70.0f, 195.0f);

  // Beta-cell insulin release rises nonlinearly with portal glucose + incretin (GLP-1/GIP) signal,
  // while reduced first-pass hepatic clearance raises systemic circulating insulin.
  const float beta_secretion = (6.2f + 49.5f * std::pow(prandial_01, 1.15f)) * age_ir;
  gb.plasma_insulin_uU_ml = clampf(beta_secretion / (0.65f + 0.35f * first_pass_ins_clear), 3.5f, 120.0f);

  // Alpha-cell glucagon suppresses strongly postprandially via paracrine intra-islet insulin,
  // with slightly blunted suppression in 90y hepatic/islet aging.
  const float glucagon_suppression = 34.5f * std::pow(prandial_01, 0.90f) * (1.0f - 0.18f * age_sen);
  gb.plasma_glucagon_pg_ml = clampf(70.0f + 3.0f * age_sen - glucagon_suppression, 24.0f, 95.0f);
  return gb;
}

}  // namespace

HepatobiliaryState evaluate_hepatobiliary_physiology(
    const BodyGenome& genome,
    const HepatobiliaryInput& input) {
  HepatobiliaryState st{};

  const float age = clampf(
      static_cast<float>(genome.age_years),
      static_cast<float>(kMinAdultAgeYears),
      static_cast<float>(kMaxAdultAgeYears));
  const float h_m = clampf(static_cast<float>(genome.height_m), 1.35f, 2.20f);
  const float h_cm = h_m * 100.0f;
  const bool is_male = (genome.sex == BiologicalSex::Male);

  // 1. Body Mass & Mosteller BSA consistent with adult genome morphometry
  const float smmi = clampf(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 5.0f, 13.5f);
  const float fat_frac = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.50f);
  const float lean_kg = smmi * h_m * h_m * (is_male ? 2.02f : 2.14f);
  const float mass_kg = clampf(lean_kg / std::max(0.50f, 1.0f - fat_frac), 44.0f, 155.0f);
  const float bsa = std::sqrt(h_cm * mass_kg / 3600.0f);
  st.bsa_m2 = bsa;

  // 2. Adult Hepatic Morphometry & 90y Mild Hepatic Clearance Attenuation (Wynne 1989; Le Couteur 1998)
  const float age_over_30 = std::max(0.0f, age - 30.0f);
  const float age_sen = smoothstep01(65.0f, 95.0f, age);
  const float age_vol_factor = clampf(1.0f - 0.0036f * age_over_30 - 0.032f * age_sen, 0.70f, 1.0f);
  const float age_flow_factor = clampf(1.0f - 0.0046f * age_over_30 - 0.045f * age_sen, 0.62f, 1.0f);

  // Urata (1995) / Vauthey (2002) clinical CT Standard Liver Volume equation (adults)
  const float sex_liver_bias = is_male ? 1.045f : 0.965f;
  st.standard_liver_volume_ml = clampf((706.2f * bsa + 2.4f) * sex_liver_bias * age_vol_factor, 780.0f, 2350.0f);
  st.liver_mass_g = st.standard_liver_volume_ml * 1.052f;  // Parenchymal density ~1.052 g/mL

  const float r_mult = clampf(input.portal_resistance_mult, 0.6f, 6.0f);
  st.hepatic_functional_reserve_01 =
      evaluate_hepatic_clearance_reserve(age_vol_factor, age_flow_factor, age_sen, r_mult);

  // 3. Dual Hepatic Blood Supply + Postprandial Splanchnic Hyperemia + Lautt Adenosine HABR
  const float co_ml_min = clampf(input.cardiac_output_l_min, 2.5f, 28.0f) * 1000.0f;
  const float prand = clamp01(input.prandial_state_01);
  const float map_factor = clampf(input.map_mmhg / 88.0f, 0.60f, 1.55f);

  // Baseline fasting portal flow (~18.8% CO, age-adjusted), boosted up to +48% during postprandial
  // splanchnic hyperemia (slightly attenuated at 90y by reduced mesenteric endothelial reserve).
  const float base_portal = co_ml_min * 0.188f * age_flow_factor;
  const float splanchnic_hyperemia = 1.0f + 0.48f * prand * (1.0f - 0.14f * age_sen);
  const float raw_portal = base_portal * splanchnic_hyperemia / std::pow(r_mult, 0.58f);
  st.portal_venous_flow_ml_min = clampf(raw_portal, 240.0f, 2400.0f);

  // Hepatic Arterial Buffer Response (Lautt 1985, 2009):
  // Adenosine accumulation in the Space of Mall inversely couples hepatic arterial flow to portal flow
  // (up to ~50% compensation for portal drop, modestly blunted by ~14% in 90y arterial senescence).
  const float base_art = co_ml_min * 0.062f * age_flow_factor * map_factor;
  const float portal_deficit = base_portal - st.portal_venous_flow_ml_min;
  const float habr_gain = 0.47f * (1.0f - 0.14f * age_sen);
  const float habr_delta = clampf(portal_deficit * habr_gain, -base_art * 0.28f, base_art * 0.90f);
  st.hepatic_arterial_flow_ml_min = clampf(base_art + habr_delta, 115.0f, 960.0f);

  st.total_hepatic_blood_flow_ml_min = st.portal_venous_flow_ml_min + st.hepatic_arterial_flow_ml_min;
  st.portal_flow_fraction = st.portal_venous_flow_ml_min / std::max(1.0f, st.total_hepatic_blood_flow_ml_min);

  // Portal venous pressure & HVPG (normal 5-10 mmHg / HVPG 1-5 mmHg; rises with sinusoidal resistance)
  const float cvp = 4.2f + 0.45f * age_sen;
  st.hepatic_venous_pressure_gradient_mmhg =
      clampf(3.6f * r_mult * (1.0f + 0.14f * prand) * (1.0f + 0.06f * age_sen), 1.5f, 26.0f);
  st.portal_venous_pressure_mmhg = cvp + st.hepatic_venous_pressure_gradient_mmhg;

  // Hepatic oxygen delivery (~50% from high-flow partially-desaturated portal vein + ~50% arterial)
  st.portal_oxygen_saturation_pct = clampf(72.5f - 4.6f * prand - 1.2f * (r_mult - 1.0f) - 1.0f * age_sen, 54.0f, 78.0f);
  const float hb_g_dl = (is_male ? 14.8f : 13.2f) - 0.55f * age_sen;
  const float cao2_ml_ml = (1.34f * hb_g_dl * 0.975f + 0.28f) * 0.01f;
  const float cpo2_ml_ml = (1.34f * hb_g_dl * (st.portal_oxygen_saturation_pct * 0.01f) + 0.12f) * 0.01f;
  st.hepatic_o2_delivery_ml_min =
      st.hepatic_arterial_flow_ml_min * cao2_ml_ml + st.portal_venous_flow_ml_min * cpo2_ml_ml;

  // 4. CCK-Driven Gallbladder Contraction, Sphincter of Oddi Relaxation & Enterohepatic Bile Flow
  const BiliaryCckDynamics bd = evaluate_biliary_cck_dynamics(
      bsa, st.standard_liver_volume_ml, st.hepatic_functional_reserve_01, age_over_30, age_sen, prand);
  st.gallbladder_resting_volume_ml = bd.gb_resting_vol_ml;
  st.gallbladder_ejection_fraction_pct = bd.gb_ejection_frac_pct;
  st.gallbladder_contraction_01 = bd.gb_contraction_01;
  st.gallbladder_current_volume_ml = bd.gb_current_vol_ml;
  st.bile_secretion_rate_ml_day = bd.bile_secretion_ml_day;
  st.sphincter_of_oddi_tone_mmhg = bd.sphincter_oddi_mmhg;

  // 5. Exocrine & Endocrine Pancreas + Hepatic Glycogen Buffering
  st.pancreas_mass_g = clampf((is_male ? 86.0f : 72.0f) * (bsa / 1.80f) * age_vol_factor, 42.0f, 120.0f);
  const float panc_exocrine_eff = 1.0f - 0.10f * age_sen;
  st.pancreatic_juice_ml_day = clampf(
      (950.0f + 1150.0f * prand) * (st.pancreas_mass_g / 78.0f) * panc_exocrine_eff, 540.0f, 2600.0f);

  const HepaticGlycemicBuffer gb = evaluate_hepatic_glycogen_buffer(
      prand, age_over_30, age_sen, st.hepatic_functional_reserve_01,
      st.standard_liver_volume_ml, smmi, is_male, r_mult);
  st.plasma_glucose_mg_dl = gb.plasma_glucose_mg_dl;
  st.plasma_insulin_uU_ml = gb.plasma_insulin_uU_ml;
  st.plasma_glucagon_pg_ml = gb.plasma_glucagon_pg_ml;

  // 6. Spleen Morphometry, Perfusion, Platelet Sequestration & RBC Culling
  // Congestive enlargement under elevated portal resistance (splenomegaly coupling) + mild 90y involution.
  const float cong = 1.0f + 0.22f * std::max(0.0f, r_mult - 1.0f);
  st.spleen_volume_ml = clampf(
      (is_male ? 155.0f : 128.0f) * (bsa / 1.80f) * age_vol_factor * (1.0f - 0.05f * age_sen) * cong,
      60.0f, 420.0f);
  st.spleen_mass_g = st.spleen_volume_ml * 1.055f;
  st.splenic_blood_flow_ml_min = clampf(
      co_ml_min * 0.044f * (1.0f + 0.18f * prand) * age_flow_factor * map_factor / std::pow(r_mult, 0.35f),
      90.0f, 520.0f);
  st.splenic_platelet_pool_pct = clampf(30.0f * std::pow(cong, 0.85f), 25.0f, 65.0f);
  st.rbc_clearance_per_sec_millions = clampf(2.25f * (mass_kg / 70.0f) * (1.0f - 0.06f * age_sen), 1.3f, 4.2f);

  // 7. Diaphragmatic Respiratory Piston Coupling (exact phase sync with Wave 2 `respiratory_mechanics.cpp`)
  // Inspiration peaks around phase ~0.37; passive expiration returns smoothly to FRC at phase 0.0 / 1.0.
  const float ph = std::fmod(std::fmod(input.respiration_phase_01, 1.0f) + 1.0f, 1.0f);
  const float ti = 0.37f;
  float insp_01 = 0.0f;
  if (ph < ti) {
    const float u = ph / ti;
    insp_01 = 0.5f - 0.5f * std::cos(kPiF * u);
  } else {
    const float u = (ph - ti) / (1.0f - ti);
    insp_01 = std::exp(-3.4f * u) * (1.0f - u * u * 0.18f);
    insp_01 = clamp01((insp_01 - 0.027f) / 0.973f);
  }
  const float eff = clamp01(input.breath_effort_01);
  // Subtle 90y chest-wall/diaphragmatic compliance dampening (~-8% at 90y; exact 0% at 22-65y)
  const float max_excursion_mm = (14.5f + 22.0f * eff) * (1.0f - 0.08f * age_sen);
  st.craniocaudal_excursion_mm = max_excursion_mm * insp_01;
  st.respiratory_descent_01 = clamp01(st.craniocaudal_excursion_mm / 36.5f);

  if (r_mult > 1.8f) {
    st.metabolic_phase_name = "Portal Hypertension (HABR Active)";
  } else if (prand < 0.15f) {
    st.metabolic_phase_name = "Fasting Basal (Gallbladder Filled)";
  } else if (prand < 0.55f) {
    st.metabolic_phase_name = "Early Postprandial (Splanchnic Hyperemia)";
  } else {
    st.metabolic_phase_name = "Peak Postprandial (CCK Ejection & Anabolic)";
  }
  return st;
}

}  // namespace bs::physiology
