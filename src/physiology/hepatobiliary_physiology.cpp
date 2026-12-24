// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/hepatobiliary_physiology.h"

#include <algorithm>
#include <cmath>

#include "core/invariants.h"

namespace bs::physiology {

namespace {
constexpr float kPiF = 3.14159265358979323846f;
}  // namespace

HepatobiliaryState evaluate_hepatobiliary_physiology(
    const BodyGenome& genome,
    const HepatobiliaryInput& input) {
  HepatobiliaryState st{};

  const float age = std::clamp(
      static_cast<float>(genome.age_years),
      static_cast<float>(kMinAdultAgeYears),
      static_cast<float>(kMaxAdultAgeYears));
  const float h_m = std::clamp(static_cast<float>(genome.height_m), 1.35f, 2.20f);
  const float h_cm = h_m * 100.0f;
  const bool is_male = (genome.sex == BiologicalSex::Male);

  // Estimate body mass & Mosteller BSA consistent with adult genome morphometry
  // Skeletal muscle mass = SMMI * H^2 (~47-50% of lean body mass in healthy adults).
  const float smmi = std::clamp(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 5.0f, 13.5f);
  const float fat_frac = std::clamp(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.50f);
  const float lean_kg = smmi * h_m * h_m * (is_male ? 2.02f : 2.14f);
  const float mass_kg = std::clamp(lean_kg / std::max(0.50f, 1.0f - fat_frac), 44.0f, 155.0f);
  const float bsa = std::sqrt(h_cm * mass_kg / 3600.0f);
  st.bsa_m2 = bsa;

  // Age-related hepatic perfusion & parenchymal involution (Wynne et al. 1989: ~0.42%/yr decline after 30y)
  const float age_over_30 = std::max(0.0f, age - 30.0f);
  const float age_vol_factor = std::clamp(1.0f - 0.0036f * age_over_30, 0.72f, 1.0f);
  const float age_flow_factor = std::clamp(1.0f - 0.0048f * age_over_30, 0.65f, 1.0f);

  // Urata (1995) / Vauthey (2002) clinical CT Standard Liver Volume equation (adults)
  const float sex_liver_bias = is_male ? 1.045f : 0.965f;
  st.standard_liver_volume_ml = std::clamp((706.2f * bsa + 2.4f) * sex_liver_bias * age_vol_factor, 820.0f, 2350.0f);
  st.liver_mass_g = st.standard_liver_volume_ml * 1.052f;  // Parenchymal density ~1.052 g/mL
  st.hepatic_functional_reserve_01 = std::clamp(1.0f - 0.0042f * age_over_30, 0.68f, 1.0f);

  // Dual hepatic blood supply + postprandial splanchnic hyperemia + Hepatic Arterial Buffer Response (HABR)
  const float co_ml_min = std::clamp(input.cardiac_output_l_min, 2.5f, 28.0f) * 1000.0f;
  const float prand = std::clamp(input.prandial_state_01, 0.0f, 1.0f);
  const float r_mult = std::clamp(input.portal_resistance_mult, 0.6f, 6.0f);
  const float map_factor = std::clamp(input.map_mmhg / 88.0f, 0.60f, 1.55f);

  // Baseline fasting portal flow (~18.8% CO, age-adjusted), boosted up to +48% during postprandial hyperemia,
  // and attenuated if intrahepatic sinusoidal resistance rises (portal hypertension).
  const float base_portal = co_ml_min * 0.188f * age_flow_factor;
  const float raw_portal = base_portal * (1.0f + 0.48f * prand) / std::pow(r_mult, 0.58f);
  st.portal_venous_flow_ml_min = std::clamp(raw_portal, 250.0f, 2400.0f);

  // Hepatic Arterial Buffer Response (Lautt 1985): adenosine washout inversely couples hepatic arterial flow
  // to portal venous flow (up to ~55% compensation for portal drop, and gentle dampening during portal surge).
  const float base_art = co_ml_min * 0.062f * age_flow_factor * map_factor;
  const float portal_deficit = base_portal - st.portal_venous_flow_ml_min;
  const float habr_delta = std::clamp(portal_deficit * 0.45f, -base_art * 0.28f, base_art * 0.85f);
  st.hepatic_arterial_flow_ml_min = std::clamp(base_art + habr_delta, 120.0f, 950.0f);

  st.total_hepatic_blood_flow_ml_min = st.portal_venous_flow_ml_min + st.hepatic_arterial_flow_ml_min;
  st.portal_flow_fraction = st.portal_venous_flow_ml_min / std::max(1.0f, st.total_hepatic_blood_flow_ml_min);

  // Portal venous pressure & HVPG (normal 5-10 mmHg / HVPG 1-5 mmHg; rises linearly with sinusoidal resistance)
  const float cvp = 4.2f;
  st.hepatic_venous_pressure_gradient_mmhg =
      std::clamp(3.6f * r_mult * (1.0f + 0.14f * prand), 1.5f, 26.0f);
  st.portal_venous_pressure_mmhg = cvp + st.hepatic_venous_pressure_gradient_mmhg;

  // Hepatic oxygen delivery: ~50% from high-flow partially-desaturated portal vein + ~50% from arterial branch
  st.portal_oxygen_saturation_pct = std::clamp(72.5f - 4.5f * prand - 1.2f * (r_mult - 1.0f), 55.0f, 78.0f);
  const float hb_g_dl = is_male ? 14.8f : 13.2f;
  const float cao2_ml_ml = (1.34f * hb_g_dl * 0.975f + 0.28f) * 0.01f;
  const float cpo2_ml_ml = (1.34f * hb_g_dl * (st.portal_oxygen_saturation_pct * 0.01f) + 0.12f) * 0.01f;
  st.hepatic_o2_delivery_ml_min =
      st.hepatic_arterial_flow_ml_min * cao2_ml_ml + st.portal_venous_flow_ml_min * cpo2_ml_ml;

  // CCK-driven Gallbladder emptying, bile secretion & Sphincter of Oddi relaxation
  st.gallbladder_resting_volume_ml = std::clamp(22.0f + 6.5f * (bsa - 1.50f) + 0.08f * age_over_30, 16.0f, 45.0f);
  st.gallbladder_ejection_fraction_pct = 70.0f * std::pow(prand, 0.85f);
  st.gallbladder_contraction_01 = std::clamp(st.gallbladder_ejection_fraction_pct / 75.0f, 0.0f, 1.0f);
  st.gallbladder_current_volume_ml =
      st.gallbladder_resting_volume_ml * (1.0f - st.gallbladder_ejection_fraction_pct * 0.01f);
  st.bile_secretion_rate_ml_day =
      std::clamp((580.0f + 360.0f * prand) * (st.standard_liver_volume_ml / 1350.0f), 420.0f, 1300.0f);
  st.sphincter_of_oddi_tone_mmhg = 15.5f - 10.2f * prand;

  // Exocrine & Endocrine Pancreas (Wirsung bicarbonate secretion, insulin/glucagon glycemic feedback)
  st.pancreas_mass_g = std::clamp((is_male ? 86.0f : 72.0f) * (bsa / 1.80f) * age_vol_factor, 45.0f, 120.0f);
  st.pancreatic_juice_ml_day = std::clamp((950.0f + 1150.0f * prand) * (st.pancreas_mass_g / 78.0f), 600.0f, 2600.0f);
  const float age_ir = 1.0f + 0.0038f * age_over_30;  // Mild physiological age-related insulin resistance
  st.plasma_glucose_mg_dl = 87.0f + 41.0f * prand * age_ir;
  st.plasma_insulin_uU_ml = 6.2f + 50.0f * std::pow(prand, 1.15f) * age_ir;
  st.plasma_glucagon_pg_ml = 70.0f - 33.0f * prand;

  // Spleen morphometry, perfusion, platelet sequestration & RBC culling
  // Slight congestive enlargement under elevated portal resistance (splenomegaly coupling!)
  const float cong = 1.0f + 0.22f * std::max(0.0f, r_mult - 1.0f);
  st.spleen_volume_ml = std::clamp((is_male ? 155.0f : 128.0f) * (bsa / 1.80f) * age_vol_factor * cong, 65.0f, 420.0f);
  st.spleen_mass_g = st.spleen_volume_ml * 1.055f;
  st.splenic_blood_flow_ml_min =
      std::clamp(co_ml_min * 0.044f * (1.0f + 0.18f * prand) * age_flow_factor * map_factor / std::pow(r_mult, 0.35f),
                 95.0f, 520.0f);
  st.splenic_platelet_pool_pct = std::clamp(30.0f * std::pow(cong, 0.85f), 25.0f, 65.0f);
  st.rbc_clearance_per_sec_millions = std::clamp(2.25f * (mass_kg / 70.0f), 1.4f, 4.2f);

  // Diaphragmatic respiratory piston coupling (exact phase sync with Wave 2 `respiratory_mechanics.cpp`!)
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
    insp_01 = std::clamp((insp_01 - 0.027f) / 0.973f, 0.0f, 1.0f);
  }
  const float eff = std::clamp(input.breath_effort_01, 0.0f, 1.0f);
  const float max_excursion_mm = 14.5f + 22.0f * eff;  // ~14.5 mm quiet tidal, ~36.5 mm deep inspiration
  st.craniocaudal_excursion_mm = max_excursion_mm * insp_01;
  st.respiratory_descent_01 = std::clamp(st.craniocaudal_excursion_mm / 36.5f, 0.0f, 1.0f);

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
