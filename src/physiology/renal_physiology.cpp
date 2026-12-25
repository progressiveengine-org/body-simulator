// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/renal_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {
constexpr float kPi = 3.14159265358979323846f;
}  // namespace

RenalPhysiologyState evaluate_renal_physiology(
    const BodyGenome& genome,
    const RenalPhysiologyInput& in) {
  RenalPhysiologyState st{};

  const float age = std::clamp(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float height_m = std::clamp(static_cast<float>(genome.height_m), 1.35f, 2.20f);
  const bool is_male = (genome.sex == BiologicalSex::Male);

  const float smi = std::clamp(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.5f);
  const float bfp = std::clamp(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.55f);
  const float est_mass_kg = std::clamp(
      (smi * height_m * height_m * 1.95f) / std::max(0.42f, 1.0f - bfp), 42.0f, 150.0f);
  const float bsa = 0.007184f * std::pow(est_mass_kg, 0.425f) * std::pow(height_m * 100.0f, 0.725f);
  st.body_surface_area_m2 = std::clamp(bsa, 1.30f, 2.65f);

  const float age_over_30 = std::max(0.0f, age - 30.0f);
  const float age_norm = std::clamp((age - 23.0f) / 62.0f, 0.0f, 1.0f);
  const float h_ratio = height_m / (is_male ? 1.78f : 1.74f);

  // 1. Bilateral Kidney Length & Physiological Adult Nephrosclerosis
  const float base_len = is_male ? 11.7f : 11.2f;
  st.left_kidney_length_cm = std::clamp(base_len * (0.65f + 0.35f * h_ratio) - 0.95f * age_norm, 8.8f, 13.6f);
  st.right_kidney_length_cm = std::max(8.5f, st.left_kidney_length_cm - 0.32f);
  st.functional_nephrons_millions = std::clamp(
      (is_male ? 1.92f : 1.84f) * (1.0f - 0.44f * age_norm), 0.80f, 2.40f);

  // 2. Autoregulated Renal Blood Flow (~21% CO), Renal Plasma Flow & Glomerular Filtration Rate
  const float map = std::clamp(in.map_mmhg, 45.0f, 200.0f);
  const float co_ml = std::clamp(in.cardiac_output_l_min, 2.2f, 26.0f) * 1000.0f;
  const float hyd = std::clamp(in.hydration_state_01, 0.0f, 1.0f);
  const float stress = std::clamp(in.stress_sympathetic_01, 0.0f, 1.0f);

  // Myogenic + tubuloglomerular feedback (TGF) autoregulation plateau between MAP 80 and 160 mmHg!
  float autoreg_factor = 1.0f;
  if (map < 80.0f) {
    autoreg_factor = std::clamp((map - 42.0f) / 38.0f, 0.20f, 1.0f);
    st.autoregulation_active = false;
  } else if (map > 160.0f) {
    autoreg_factor = 1.0f + (map - 160.0f) * 0.0045f;
    st.autoregulation_active = false;
  } else {
    // Nearly flat autoregulation curve across 80-160 mmHg (~+/-4% gentle drift)
    autoreg_factor = 0.98f + 0.04f * ((map - 80.0f) / 80.0f);
    st.autoregulation_active = true;
  }

  // Sympathetic alpha-1 renal arteriolar vasoconstriction & dehydration mildly reduce renal fraction
  const float rbf_frac = std::clamp(0.215f * (1.0f - 0.28f * stress) * (0.90f + 0.14f * hyd), 0.10f, 0.25f);
  const float age_rbf_fac = 1.0f - 0.30f * age_norm;
  st.renal_blood_flow_ml_min = std::clamp(co_ml * rbf_frac * autoreg_factor * age_rbf_fac, 240.0f, 1650.0f);

  const float hct = is_male ? 0.45f : 0.41f;
  st.renal_plasma_flow_ml_min = st.renal_blood_flow_ml_min * (1.0f - hct);

  // Adult healthy GFR (~115 mL/min/1.73m^2 at 23y, declining ~0.72 mL/min/1.73m^2 per year after 30)
  const float base_gfr = (is_male ? 118.0f : 114.0f) - 0.72f * age_over_30;
  // Efferent arteriolar Ang-II constriction partially defends GFR during mild hypoperfusion!
  const float gfr_auto = (map < 80.0f) ? std::pow(autoreg_factor, 0.82f) : (0.985f + 0.03f * ((map - 80.0f) / 80.0f));
  const float hyd_gfr = 0.90f + 0.13f * hyd;
  const float stress_gfr = 1.0f - 0.12f * stress;
  st.gfr_ml_min_173m2 = std::clamp(base_gfr * gfr_auto * hyd_gfr * stress_gfr, 18.0f, 145.0f);

  const float abs_gfr_ml_min = st.gfr_ml_min_173m2 * (st.body_surface_area_m2 / 1.73f);
  st.filtration_fraction_01 = std::clamp(abs_gfr_ml_min / std::max(120.0f, st.renal_plasma_flow_ml_min), 0.11f, 0.34f);

  // Adult serum creatinine calibrated to skeletal muscle mass & GFR
  const float cr_base = (is_male ? 0.90f : 0.72f) * (0.78f + 0.22f * (smi / (is_male ? 9.2f : 7.4f)));
  st.serum_creatinine_mg_dl = std::clamp(cr_base * (112.0f / std::max(28.0f, st.gfr_ml_min_173m2)), 0.48f, 3.80f);

  // 3. RAAS Cascade (Renin -> Angiotensin II -> Aldosterone), Adrenal Cortisol & ADH Osmoregulation
  const float hypo_drive = std::clamp((90.0f - map) / 30.0f, 0.0f, 1.5f);
  const float dehyd_drive = std::clamp((0.55f - hyd) / 0.55f, 0.0f, 1.0f);
  st.plasma_renin_ng_ml_hr = std::clamp(
      1.15f + 3.8f * hypo_drive + 2.4f * dehyd_drive + 1.8f * stress - 0.55f * std::max(0.0f, hyd - 0.55f),
      0.35f, 16.0f);
  st.angiotensin_ii_pg_ml = std::clamp(11.0f + 6.5f * st.plasma_renin_ng_ml_hr, 5.0f, 110.0f);
  st.aldosterone_ng_dl = std::clamp(5.2f + 0.34f * st.angiotensin_ii_pg_ml + 2.2f * dehyd_drive, 2.5f, 45.0f);
  st.adrenal_cortisol_ug_dl = std::clamp(9.2f + 16.5f * stress + 1.2f * hypo_drive, 5.0f, 34.0f);

  // Hypothalamic osmoreceptor ADH / Arginine Vasopressin curve
  //   hyd = 0.0 -> ADH ~11.5 pg/mL (max antidiuresis ~1160 mOsm/kg)
  //   hyd = 0.55 -> ADH ~2.4 pg/mL (euhydrated ~580 mOsm/kg)
  //   hyd = 1.0 -> ADH ~0.4 pg/mL (water diuresis ~75 mOsm/kg)
  st.adh_vasopressin_pg_ml = std::clamp(0.4f + 11.2f * std::pow(1.0f - hyd, 2.1f) + 2.2f * hypo_drive, 0.35f, 18.0f);
  const float adh_eff = std::clamp((st.adh_vasopressin_pg_ml - 0.35f) / 10.0f, 0.0f, 1.0f);
  const float max_conc = 1190.0f - 210.0f * age_norm;  // Aging modestly blunts maximal medullary concentrating gradient
  st.urine_osmolarity_mosm_kg = std::clamp(65.0f + (max_conc - 65.0f) * std::pow(adh_eff, 0.62f), 55.0f, 1220.0f);
  st.urine_specific_gravity = std::clamp(1.001f + (st.urine_osmolarity_mosm_kg / 38000.0f), 1.002f, 1.033f);

  // Obligatory daily osmolar load (~680 mOsm/day) / urine osmolarity -> authentic physiological diuresis!
  const float daily_osmol_load = (is_male ? 760.0f : 640.0f) * (st.gfr_ml_min_173m2 / 108.0f);
  const float l_day_raw = daily_osmol_load / std::max(60.0f, st.urine_osmolarity_mosm_kg);
  st.urine_output_l_day = std::clamp(l_day_raw, 0.42f, 6.20f);
  st.urine_output_ml_hr = st.urine_output_l_day * 1000.0f / 24.0f;

  // 4. Urodynamics, Detrusor Compliance Curve & Live 3D Morph Drivers
  const float base_cap = is_male ? 490.0f : 445.0f;
  st.bladder_capacity_ml = std::clamp(base_cap * (0.88f + 0.12f * h_ratio) * (1.0f - 0.16f * age_norm), 320.0f, 560.0f);
  const float fill = std::clamp(in.bladder_fill_01, 0.0f, 1.15f);
  st.bladder_volume_ml = st.bladder_capacity_ml * fill;

  // Flat Laplace compliance during storage (6..12 cmH2O), steep viscoelastic rise approaching voiding threshold!
  const float over = std::max(0.0f, fill - 0.72f);
  st.detrusor_pressure_cmh2o = std::clamp(5.0f + 7.5f * std::min(fill, 0.72f) + 92.0f * over * over, 4.5f, 55.0f);
  st.micturition_urge_01 = std::clamp(std::pow(std::clamp(fill / 0.92f, 0.0f, 1.0f), 1.35f), 0.0f, 1.0f);
  st.bladder_distension_01 = fill;

  // Respiratory craniocaudal kidney/adrenal excursion synchronized with Wave 2 diaphragm dome
  const float rph = in.respiration_phase_01 - std::floor(in.respiration_phase_01);
  const float insp_wave = (rph < 0.37f)
                              ? (0.5f - 0.5f * std::cos(kPi * (rph / 0.37f)))
                              : (0.5f + 0.5f * std::cos(kPi * ((rph - 0.37f) / 0.63f)));
  const float effort = std::clamp(in.breath_effort_01, 0.0f, 1.0f);
  st.respiratory_descent_01 = std::clamp(insp_wave * (0.42f + 0.58f * effort), 0.0f, 1.0f);

  if (hyd < 0.25f) st.hydration_status_name = "Antidiuresis (Dehydrated / High ADH)";
  else if (hyd > 0.80f) st.hydration_status_name = "Water Diuresis (Hydrated / Low ADH)";
  else st.hydration_status_name = "Euhydrated Homeostasis";

  return st;
}

}  // namespace bs::physiology
