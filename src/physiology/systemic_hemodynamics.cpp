// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/systemic_hemodynamics.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  return std::clamp(v, lo, hi);
}

}  // namespace

SystemicVascularState evaluate_systemic_hemodynamics(
    const BodyGenome& genome,
    const SystemicHemodynamicsInput& in) noexcept {
  SystemicVascularState out{};

  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_u = clampf((age - 23.0f) / 62.0f, 0.0f, 1.0f);  // 0.0 @ 23y -> 1.0 @ 85y
  const float h_m = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15));
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.0, 14.0));
  const float fat_f = static_cast<float>(std::clamp(genome.metabolic.body_fat_fraction, 0.05, 0.60));
  const float bmi = (is_male ? 23.4f : 20.8f) * (0.65f + 0.35f * (smmi / 8.4f)) * (0.80f / std::max(0.35f, 1.0f - fat_f));
  const float w_kg = clampf(bmi * h_m * h_m, 42.0f, 150.0f);
  const float bsa = std::sqrt((h_m * 100.0f * w_kg) / 3600.0f);  // Mosteller BSA (m^2)
  const float h_scale = h_m / 1.74f;

  const float mets = clampf(in.activity_mets, 1.0f, 18.0f);
  const float ex_u = clampf((mets - 1.0f) / 14.0f, 0.0f, 1.0f);
  const float prand = clampf(in.prandial_state_01, 0.0f, 1.0f);
  const float temp_c = clampf(in.ambient_temp_c, -20.0f, 45.0f);
  const float g_eff = in.supine_posture ? 0.0f : clampf(in.gravity_g, 0.0f, 3.0f);
  const float loss_ml = clampf(in.blood_loss_ml, 0.0f, 3000.0f);
  const float sten = clampf(in.peripheral_stenosis_01, 0.0f, 1.0f);

  // Nadler adult total blood volume (mL)
  const float tbv_ml = is_male
      ? ((0.3669f * h_m * h_m * h_m + 0.03219f * w_kg + 0.6041f) * 1000.0f)
      : ((0.3561f * h_m * h_m * h_m + 0.03308f * w_kg + 0.1833f) * 1000.0f);
  const float loss_frac = clampf(loss_ml / std::max(2800.0f, tbv_ml), 0.0f, 0.65f);
  const float rem_bv_ml = std::max(1400.0f, tbv_ml - loss_ml);

  // Cardiac output & heart rate (BSA-scaled rest ~3.0 L/min/m^2, rises with METs, drops in severe hemorrhage)
  const float rest_co = (is_male ? 3.12f : 2.94f) * bsa * (1.0f - 0.16f * age_u);
  const float max_co = rest_co * (is_male ? 3.85f : 3.55f) * (1.0f - 0.30f * age_u);
  float co = rest_co + (max_co - rest_co) * std::pow(ex_u, 0.78f);
  const float hemo_co_drop = (loss_frac > 0.12f) ? clampf((loss_frac - 0.12f) * 1.45f, 0.0f, 0.68f) : 0.0f;
  co = std::max(1.4f, co * (1.0f - hemo_co_drop));

  const float max_hr = std::max(115.0f, 208.0f - 0.7f * age);
  const float rest_hr = (is_male ? 64.0f : 69.0f) + 4.0f * age_u;
  const float tachy = 62.0f * clampf(loss_frac / 0.40f, 0.0f, 1.0f);
  out.heart_rate_bpm = clampf(rest_hr + (max_hr - rest_hr) * std::pow(ex_u, 0.85f) + tachy, 45.0f, max_hr);
  out.cardiac_output_l_min = co;
  out.stroke_volume_ml = (co * 1000.0f) / out.heart_rate_bpm;

  // Arterial pressure & Bramwell-Hill age-dependent pulse-wave velocity (Reference Values Collaboration 2010)
  // Healthy adult cfPWV: 5.8 m/s @ 23y -> 7.1 @ 45y -> 9.4 @ 65y -> 11.8 @ 85y (accelerated by MAP)
  const float base_sbp = (is_male ? 118.0f : 112.0f) + 26.0f * std::pow(age_u, 1.35f) + 52.0f * ex_u;
  const float base_dbp = (is_male ? 75.0f : 72.0f) + 6.0f * std::sin(3.14159265f * age_u) + 6.0f * ex_u;
  const float shock_drop = (loss_frac > 0.18f) ? clampf((loss_frac - 0.18f) * 1.75f, 0.0f, 0.65f) : 0.0f;
  out.systolic_bp_mmhg = clampf(base_sbp * (1.0f - shock_drop), 52.0f, 225.0f);
  out.diastolic_bp_mmhg = clampf(base_dbp * (1.0f - shock_drop * 0.85f), 32.0f, 120.0f);
  out.map_mmhg = out.diastolic_bp_mmhg + (out.systolic_bp_mmhg - out.diastolic_bp_mmhg) / 3.0f;
  out.central_venous_pressure_mmhg = clampf((in.supine_posture ? 6.2f : (4.2f + 1.8f * (1.0f - clampf(g_eff, 0.0f, 1.0f)))) -
                                                4.0f * clampf(loss_frac / 0.35f, 0.0f, 1.0f),
                                            0.5f, 14.0f);
  out.systemic_vascular_resistance_wood = (out.map_mmhg - out.central_venous_pressure_mmhg) / std::max(0.5f, co);

  const float pwv_age = 5.80f + 2.35f * age_u + 3.65f * age_u * age_u;  // 5.80 @ 23y -> 11.80 @ 85y
  const float pwv_bp = 1.0f + 0.0045f * (out.map_mmhg - 88.0f);
  out.carotid_femoral_pwv_mps = clampf(pwv_age * pwv_bp, 4.4f, 18.5f);

  // Ankle-Brachial Index (ABI): pulse amplification gives ~1.12 in healthy adults; stenosis collapses ankle pressure
  out.ankle_brachial_index = clampf(1.13f - 0.06f * age_u - 0.68f * std::pow(sten, 1.25f), 0.30f, 1.28f);

  // Hydrostatic blood column (rho = 1055 kg/m^3 -> 0.776 mmHg per cm vertical height at 1-G!)
  const float mmhg_per_m = 77.6f * g_eff;
  const float heart_to_head_m = 0.36f * h_scale;
  const float heart_to_ankle_m = 1.22f * h_scale;
  out.heart_arterial_pressure_mmhg = out.map_mmhg;
  out.head_arterial_pressure_mmhg = std::max(25.0f, out.map_mmhg - mmhg_per_m * heart_to_head_m);
  out.ankle_arterial_pressure_mmhg = std::max(20.0f, out.map_mmhg * std::min(1.0f, out.ankle_brachial_index) +
                                                         mmhg_per_m * heart_to_ankle_m);
  out.ankle_venous_pressure_mmhg = clampf(out.central_venous_pressure_mmhg + mmhg_per_m * heart_to_ankle_m * 0.92f,
                                          2.0f, 190.0f);

  // Benchmark lumen diameters (mm): sex dimorphism + stature + age aortic ectasia + hydrostatic venous distension
  const float sex_d = is_male ? 1.12f : 1.00f;
  const float ectasia = 1.0f + 0.14f * age_u;  // Gradual elastin fragmentation widens central aorta with age
  out.aortic_root_diameter_mm = 25.5f * sex_d * std::sqrt(h_scale) * ectasia;
  out.abdominal_aorta_diameter_mm = 15.6f * sex_d * std::sqrt(h_scale) * (1.0f + 0.11f * age_u);
  out.common_carotid_diameter_mm = 6.3f * sex_d * std::sqrt(h_scale) * (1.0f + 0.05f * age_u);
  out.brachial_diameter_mm = 4.2f * sex_d * std::sqrt(h_scale);
  out.femoral_diameter_mm = 7.5f * sex_d * std::sqrt(h_scale) * (1.0f - 0.12f * sten);
  const float ven_dist = 1.0f + 0.14f * clampf((out.ankle_venous_pressure_mmhg - 10.0f) / 90.0f, 0.0f, 1.4f);
  out.great_saphenous_diameter_mm = 3.8f * sex_d * std::sqrt(h_scale) * ven_dist;

  // Murray's Law check at L4 aortic bifurcation (r_common_iliac ~ 0.794 * r_infrarenal -> 2 * 0.794^3 = 1.001!)
  const float r_ao = 0.5f * out.abdominal_aorta_diameter_mm;
  const float r_ci = r_ao * 0.7937f;  // 2^(-1/3) exact Murray optimal bifurcation scaling!
  out.murray_bifurcation_ratio = (2.0f * r_ci * r_ci * r_ci) / std::max(1e-4f, r_ao * r_ao * r_ao);

  // Blood volume partitioning (systemic arteries ~15%, systemic veins ~65% venous reservoir)
  out.arterial_blood_volume_ml = rem_bv_ml * 0.15f;
  out.venous_blood_volume_ml = rem_bv_ml * (0.65f - 0.08f * ex_u);

  // Regional organ & limb cardiac output distribution (dynamically conserved to 100% of CO!)
  const float co_ml = co * 1000.0f;
  const float therm_u = clampf((temp_c - 18.0f) / 22.0f, -0.7f, 1.2f);
  const float symp_vc = clampf(ex_u * 0.75f + loss_frac * 1.4f, 0.0f, 1.0f);

  // Raw unnormalized conductances (weighted so resting sum = 100.0!)
  const float w_cereb = 14.0f * (rest_co / std::max(1.5f, co)) * clampf(out.map_mmhg / 70.0f, 0.55f, 1.05f);
  const float w_coron = 4.5f * (1.0f + 2.8f * ex_u);
  const float w_splan = 24.0f * (1.0f + 0.35f * prand) * (1.0f - 0.55f * symp_vc);
  const float w_renal = 21.0f * (1.0f - 0.58f * symp_vc) * (1.0f - 0.18f * age_u);
  const float w_up_l  = 9.0f * (1.0f + 3.4f * ex_u) * (1.0f - 0.35f * loss_frac);
  const float w_lo_l  = 16.0f * (1.0f + 6.2f * ex_u) * (1.0f - 0.45f * sten) * (1.0f - 0.35f * loss_frac);
  const float w_pelv  = 6.0f * (1.0f - 0.45f * symp_vc);
  const float w_cutan = 5.5f * clampf(1.0f + 1.8f * therm_u + 1.1f * ex_u, 0.25f, 4.2f) * (1.0f - 0.70f * loss_frac);

  const float w_sum = std::max(1e-4f, w_cereb + w_coron + w_splan + w_renal + w_up_l + w_lo_l + w_pelv + w_cutan);
  out.beds.cerebral_ml_min = co_ml * (w_cereb / w_sum);
  out.beds.coronary_ml_min = co_ml * (w_coron / w_sum);
  out.beds.splanchnic_hepatic_ml_min = co_ml * (w_splan / w_sum);
  out.beds.renal_ml_min = co_ml * (w_renal / w_sum);
  out.beds.upper_limb_ml_min = co_ml * (w_up_l / w_sum);
  out.beds.lower_limb_ml_min = co_ml * (w_lo_l / w_sum);
  out.beds.pelvic_visceral_ml_min = co_ml * (w_pelv / w_sum);
  out.beds.cutaneous_wall_ml_min = co_ml * (w_cutan / w_sum);
  out.beds.total_flow_ml_min = co_ml;

  if (loss_frac > 0.20f) out.hemodynamic_regime = "Hemorrhagic Vasoconstriction";
  else if (g_eff < 0.15f && !in.supine_posture) out.hemodynamic_regime = "Microgravity Cephalad Fluid Shift";
  else if (ex_u > 0.35f) out.hemodynamic_regime = "Exercise Hyperemia";
  else if (sten > 0.35f) out.hemodynamic_regime = "Peripheral Arterial Stenosis";
  else if (prand > 0.60f) out.hemodynamic_regime = "Postprandial Splanchnic Hyperemia";
  else out.hemodynamic_regime = "Normotensive Resting Homeostasis";

  return out;
}

}  // namespace bs::physiology
