// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/renal_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

float smoothstep(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

struct OsmoregulationResult {
  float plasma_osm_mosm_kg = 287.5f;
  float adh_pg_ml = 2.4f;
  float urine_osm_mosm_kg = 560.0f;
  float urine_sg = 1.015f;
  float urine_l_day = 1.45f;
};

/// Evaluates hypothalamic plasma osmolality -> Robertson threshold AVP/ADH release ->
/// collecting-duct V2/AQP2 aquaporin Hill kinetics -> free-water diuresis rate.
/// Models sharp water diuresis after drinking water (driving accurate bladder filling)
/// and senile hyposthenuria / blunted diluting capacity in 90y geriatric kidneys.
OsmoregulationResult evaluate_adh_osmoregulation(
    bool is_male,
    float hyd_01,
    float hypo_drive,
    float gfr_ml_min_173m2,
    float age_norm,
    float geri_01,
    float over85_01,
    bool is_supine) noexcept {
  OsmoregulationResult res{};

  // Plasma osmolality curve (textbook 280 mOsm/kg water-loaded .. 287.5 euhydrated .. 300 dehydrated)
  const float osm_slope = (hyd_01 < 0.55f) ? 25.8f : (25.8f * 0.67f);
  res.plasma_osm_mosm_kg = std::clamp(287.5f + osm_slope * (0.55f - hyd_01), 276.0f, 310.0f);

  // Robertson linear-threshold hypothalamic AVP release (threshold ~281.0 mOsm/kg)
  // Plus non-osmotic baroreceptor ADH surge during hypotension and supine ANP suppression.
  const float osm_excess = std::max(0.0f, res.plasma_osm_mosm_kg - 281.0f);
  const float adh_osm = 0.36f + 0.145f * std::pow(osm_excess, 1.48f) * (1.0f + 0.12f * geri_01);
  const float adh_baro = 2.4f * hypo_drive * (1.0f + 0.25f * hypo_drive);
  const float supine_anp_fac = is_supine ? 0.88f : 1.0f;
  res.adh_pg_ml = std::clamp((adh_osm + adh_baro) * supine_anp_fac, 0.35f, 18.0f);

  // Aging narrows renal osmotic range (senile hyposthenuria: lower max concentrating ceiling
  // AND higher minimal diluting floor, impairing free-water excretion in 90y adults).
  const float max_conc = 1190.0f - 210.0f * age_norm - 110.0f * geri_01 - 35.0f * over85_01;
  const float min_dilute = 58.0f + 46.0f * geri_01 + 12.0f * over85_01;

  // Collecting-duct V2 receptor / Aquaporin-2 translocation Hill kinetics
  const float adh_above = std::max(0.0f, res.adh_pg_ml - 0.36f);
  const float kd_adh = 2.90f + 0.55f * geri_01;  // Mildly blunted medullary V2 sensitivity with age
  const float adh_n = std::pow(adh_above, 1.32f);
  const float kd_n = std::pow(kd_adh, 1.32f);
  const float aqp2_01 = adh_n / std::max(1e-5f, adh_n + kd_n);

  res.urine_osm_mosm_kg = std::clamp(
      min_dilute + (max_conc - min_dilute) * aqp2_01, 52.0f, 1220.0f);
  res.urine_sg = std::clamp(1.001f + (res.urine_osm_mosm_kg / 38000.0f), 1.002f, 1.033f);

  // GFR-coupled solute excretion & free-water clearance diuresis rate:
  //   Dehydrated (hyd=0.08): ~0.6 L/d (~25 mL/hr)
  //   Euhydrated (hyd=0.55): ~1.3 L/d (~54 mL/hr)
  //   Water-loaded (hyd=0.96, 22y): ~9.2 L/d transient diuresis (~385 mL/hr = 6.4 mL/min -> fills bladder ~60 min!)
  //   Water-loaded (hyd=0.96, 90y): ~3.9 L/d (~162 mL/hr, blunted geriatric free-water clearance)
  const float daily_osmol_load = (is_male ? 790.0f : 670.0f) * (gfr_ml_min_173m2 / 108.0f);
  const float l_day_raw = daily_osmol_load / std::max(55.0f, res.urine_osm_mosm_kg);
  const float max_diuresis_l_day =
      std::clamp((9.6f - 2.8f * geri_01 - 0.6f * over85_01) * (gfr_ml_min_173m2 / 108.0f), 2.5f, 11.2f);
  res.urine_l_day = std::clamp(l_day_raw, 0.42f, max_diuresis_l_day);
  return res;
}

}  // namespace

RenalPhysiologyState evaluate_renal_physiology(
    const BodyGenome& genome,
    const RenalPhysiologyInput& in) {
  RenalPhysiologyState st{};

  const float age = std::clamp(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float height_m = std::clamp(static_cast<float>(genome.height_m), 1.35f, 2.20f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const bool is_supine =
      (genome.initial_pose == PosePreset::LyingSupine || genome.initial_pose == PosePreset::LyingProne);

  const float smi = std::clamp(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.5f);
  const float bfp = std::clamp(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.55f);
  const float body_hyd = std::clamp(static_cast<float>(genome.metabolic.hydration_fraction), 0.65f, 1.25f);
  const float albumin = std::clamp(static_cast<float>(genome.metabolic.serum_albumin_g_L), 18.0f, 55.0f);
  const float est_mass_kg = std::clamp(
      (smi * height_m * height_m * 1.95f) / std::max(0.42f, 1.0f - bfp), 42.0f, 150.0f);
  const float bsa = 0.007184f * std::pow(est_mass_kg, 0.425f) * std::pow(height_m * 100.0f, 0.725f);
  st.body_surface_area_m2 = std::clamp(bsa, 1.30f, 2.65f);

  const float age_over_30 = std::max(0.0f, age - 30.0f);
  const float age_norm = clamp01((age - 23.0f) / 62.0f);
  // Geriatric renal-reserve coordinate (strictly 0.0 for age <= 65, continuous through 90y+)
  const float geri_01 = smoothstep(65.0f, 92.0f, age);
  const float over85_01 = clamp01((age - 85.0f) / 10.0f);
  const float h_ratio = height_m / (is_male ? 1.78f : 1.74f);

  // 1. Bilateral Kidney Length & Continuous Adult-to-90y Nephrosclerosis (Denic JASN 2017)
  const float base_len = is_male ? 11.7f : 11.2f;
  st.left_kidney_length_cm = std::clamp(
      base_len * (0.65f + 0.35f * h_ratio) - 0.95f * age_norm - 0.28f * over85_01, 8.5f, 13.6f);
  st.right_kidney_length_cm = std::max(8.2f, st.left_kidney_length_cm - 0.32f);
  st.functional_nephrons_millions = std::clamp(
      (is_male ? 1.92f : 1.84f) * (1.0f - 0.44f * age_norm - 0.08f * over85_01), 0.65f, 2.40f);

  // 2. Autoregulated Renal Blood Flow (~21% CO), Renal Functional Reserve & Glomerular Filtration Rate
  const float map = std::clamp(in.map_mmhg, 45.0f, 200.0f);
  const float co_ml = std::clamp(in.cardiac_output_l_min, 2.2f, 26.0f) * 1000.0f;
  const float hyd_body_shift = (body_hyd - 1.0f) * 0.45f;  // Zero shift at default hydration_fraction == 1.0
  const float hyd = clamp01(in.hydration_state_01 + hyd_body_shift);
  const float stress = clamp01(in.stress_sympathetic_01);

  // Myogenic + tubuloglomerular feedback (TGF) autoregulation plateau:
  // Young 22y: 80-160 mmHg; 90y afferent arteriolar hyalinosis shifts lower knee upward toward ~87 mmHg.
  const float map_lo = 80.0f + 7.5f * geri_01;
  const float map_hi = 160.0f + 6.0f * geri_01;
  float autoreg_factor = 1.0f;
  if (map < map_lo) {
    autoreg_factor = std::clamp((map - 42.0f) / std::max(24.0f, map_lo - 42.0f), 0.20f, 1.0f);
    st.autoregulation_active = false;
  } else if (map > map_hi) {
    autoreg_factor = 1.0f + (map - map_hi) * 0.0045f;
    st.autoregulation_active = false;
  } else {
    autoreg_factor = 0.98f + 0.04f * ((map - map_lo) / std::max(40.0f, map_hi - map_lo));
    st.autoregulation_active = true;
  }

  // Sympathetic alpha-1 renal arteriolar vasoconstriction, hydration plasma volume & supine venous return
  const float supine_rbf = is_supine ? 1.06f : 1.0f;
  const float rbf_frac = std::clamp(
      0.215f * (1.0f - 0.28f * stress) * (0.90f + 0.14f * hyd) * supine_rbf, 0.10f, 0.26f);
  const float age_rbf_fac = 1.0f - 0.30f * age_norm - 0.06f * over85_01;
  st.renal_blood_flow_ml_min = std::clamp(co_ml * rbf_frac * autoreg_factor * age_rbf_fac, 220.0f, 1680.0f);

  const float hct = (is_male ? 0.45f : 0.41f) - 0.02f * geri_01;
  st.renal_plasma_flow_ml_min = st.renal_blood_flow_ml_min * (1.0f - hct);

  // Adult healthy GFR (~114-118 baseline at 22y, declining ~0.72/yr after 30 + mild geriatric acceleration)
  // Plus age-calibrated Renal Functional Reserve (Bosch 1983): young 22y recruits GFR ~+9% during water load,
  // whereas 90y surviving nephrons already hyperfilter with ~60% blunted acute reserve.
  const float base_gfr = (is_male ? 118.0f : 114.0f) - 0.72f * age_over_30 - 3.5f * over85_01;
  const float gfr_auto = (map < map_lo)
                             ? std::pow(autoreg_factor, 0.82f + 0.08f * geri_01)
                             : (0.985f + 0.03f * ((map - map_lo) / std::max(40.0f, map_hi - map_lo)));
  const float water_load_01 = smoothstep(0.55f, 1.0f, hyd);
  const float dehyd_pen_01 = smoothstep(0.55f, 0.0f, hyd);
  const float renal_reserve_gain = 1.0f - 0.60f * geri_01;
  const float oncotic_fac = 1.0f + 0.005f * (42.0f - albumin);  // 1.0 at default 42 g/L albumin
  const float hyd_gfr =
      (0.9715f + 0.095f * water_load_01 * renal_reserve_gain - 0.075f * dehyd_pen_01) * oncotic_fac;
  const float stress_gfr = 1.0f - 0.12f * stress;
  st.gfr_ml_min_173m2 = std::clamp(base_gfr * gfr_auto * hyd_gfr * stress_gfr, 18.0f, 148.0f);

  const float abs_gfr_ml_min = st.gfr_ml_min_173m2 * (st.body_surface_area_m2 / 1.73f);
  st.filtration_fraction_01 = std::clamp(abs_gfr_ml_min / std::max(120.0f, st.renal_plasma_flow_ml_min), 0.11f, 0.34f);

  // Adult serum creatinine calibrated to skeletal muscle mass & GFR
  const float cr_base = (is_male ? 0.90f : 0.72f) * (0.78f + 0.22f * (smi / (is_male ? 9.2f : 7.4f)));
  st.serum_creatinine_mg_dl = std::clamp(cr_base * (112.0f / std::max(28.0f, st.gfr_ml_min_173m2)), 0.48f, 3.80f);

  // 3. RAAS Cascade (Renin -> Angiotensin II -> Aldosterone), Cortisol & ADH Osmoregulation
  //    Low-renin aging (Weidmann 1975): geriatric renin & aldosterone responses attenuate for age >= 65.
  const float hypo_drive = std::clamp((90.0f - map) / 30.0f, 0.0f, 1.5f);
  const float dehyd_drive = std::clamp((0.55f - hyd) / 0.55f, 0.0f, 1.0f);
  const float renin_age_fac = 1.0f - 0.28f * geri_01 - 0.06f * over85_01;
  st.plasma_renin_ng_ml_hr = std::clamp(
      (1.15f + 3.8f * hypo_drive + 2.4f * dehyd_drive + 1.8f * stress -
       0.55f * std::max(0.0f, hyd - 0.55f)) * renin_age_fac,
      0.30f, 16.0f);
  st.angiotensin_ii_pg_ml = std::clamp(11.0f + 6.5f * st.plasma_renin_ng_ml_hr, 5.0f, 110.0f);
  const float aldo_age_fac = 1.0f - 0.16f * geri_01;
  st.aldosterone_ng_dl = std::clamp(
      (5.2f + 0.34f * st.angiotensin_ii_pg_ml + 2.2f * dehyd_drive) * aldo_age_fac, 2.5f, 45.0f);
  st.adrenal_cortisol_ug_dl = std::clamp(9.2f + 16.5f * stress + 1.2f * hypo_drive, 5.0f, 34.0f);

  const OsmoregulationResult osmo = evaluate_adh_osmoregulation(
      is_male, hyd, hypo_drive, st.gfr_ml_min_173m2, age_norm, geri_01, over85_01, is_supine);
  st.adh_vasopressin_pg_ml = osmo.adh_pg_ml;
  st.urine_osmolarity_mosm_kg = osmo.urine_osm_mosm_kg;
  st.urine_specific_gravity = osmo.urine_sg;
  st.urine_output_l_day = osmo.urine_l_day;
  st.urine_output_ml_hr = st.urine_output_l_day * 1000.0f / 24.0f;

  // 4. Urodynamics, Detrusor Compliance Curve & Live 3D Morph Drivers
  //    Aging modestly reduces functional cystometric capacity & stiffens late-storage detrusor compliance.
  const float base_cap = is_male ? 490.0f : 445.0f;
  st.bladder_capacity_ml = std::clamp(
      base_cap * (0.88f + 0.12f * h_ratio) * (1.0f - 0.16f * age_norm - 0.05f * over85_01),
      290.0f, 560.0f);
  const float fill = std::clamp(in.bladder_fill_01, 0.0f, 1.15f);
  st.bladder_volume_ml = st.bladder_capacity_ml * fill;

  const float compliance_knee = 0.72f - 0.06f * geri_01;
  const float over = std::max(0.0f, fill - compliance_knee);
  const float detrusor_stiff = 92.0f + 18.0f * geri_01;
  st.detrusor_pressure_cmh2o = std::clamp(
      5.0f + 7.5f * std::min(fill, compliance_knee) + detrusor_stiff * over * over, 4.5f, 58.0f);
  const float urge_thresh = 0.92f - 0.07f * geri_01;
  st.micturition_urge_01 = clamp01(std::pow(clamp01(fill / urge_thresh), 1.35f));
  st.bladder_distension_01 = fill;

  // Respiratory craniocaudal kidney/adrenal excursion synchronized with Wave 2 diaphragm dome
  const float rph = in.respiration_phase_01 - std::floor(in.respiration_phase_01);
  const float insp_wave = (rph < 0.37f)
                              ? (0.5f - 0.5f * std::cos(kPi * (rph / 0.37f)))
                              : (0.5f + 0.5f * std::cos(kPi * ((rph - 0.37f) / 0.63f)));
  const float effort = clamp01(in.breath_effort_01);
  st.respiratory_descent_01 = clamp01(insp_wave * (0.42f + 0.58f * effort) * (1.0f - 0.10f * geri_01));

  if (hyd < 0.25f) st.hydration_status_name = "Antidiuresis (Dehydrated / High ADH)";
  else if (hyd > 0.80f) st.hydration_status_name = "Water Diuresis (Hydrated / Low ADH)";
  else st.hydration_status_name = "Euhydrated Homeostasis";

  return st;
}

}  // namespace bs::physiology
