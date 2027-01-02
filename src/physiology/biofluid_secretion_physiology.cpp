// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/biofluid_secretion_physiology.h"

#include <algorithm>
#include <cmath>

#include "physiology/gi_physiology.h"

namespace bs::physiology {

namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  if (!std::isfinite(v)) return lo;
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return clampf(v, 0.0f, 1.0f);
}

inline float lerpf(float a, float b, float t) noexcept {
  return a + (b - a) * clamp01(t);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

}  // namespace

BioFluidPhysiologySnapshot evaluate_biofluid_physiology(
    const BodyGenome& genome,
    const BioFluidPhysiologyInput& in) noexcept {
  BioFluidPhysiologySnapshot snap{};

  // 1. Strict Adult Age Clamp [18.0, 95.0] & Multi-Phase Geriatric Scaling
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float age_01 = clamp01((age - 23.0f) / 62.0f);
  // Late-senescence ramp resolving 70y -> 85y -> 90y -> 95y (strictly 0.0f for <= 60y!)
  const float sen_90_01 = smoothstep01(60.0f, 95.0f, age);
  const float h_m = clampf(static_cast<float>(genome.height_m), 1.35f, 2.25f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_ratio = h_m / (is_male ? 1.78f : 1.74f);
  // Postmenopausal exocrine dryness ramp (strictly 0.0f for <= 45y females and all males)
  const float postmeno_dry_01 = is_male ? 0.0f : smoothstep01(45.0f, 62.0f, age);

  const float smmi = clampf(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.5f);
  const float fat_f = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.55f);
  const float est_mass_kg = clampf(
      (smmi * h_m * h_m * 1.95f) / std::max(0.42f, 1.0f - fat_f), 42.0f, 155.0f);
  const float bsa_m2 = clampf(
      0.007184f * std::pow(est_mass_kg, 0.425f) * std::pow(h_m * 100.0f, 0.725f),
      1.30f, 2.65f);

  snap.evaluated_age_years = age;
  snap.body_surface_area_m2 = bsa_m2;

  // Sanitized physiological inputs
  const float exertion = clamp01(in.exertion_01);
  const float hyd_in = clamp01(in.hydration_01);
  const float temp_c = clampf(in.ambient_temp_c, -30.0f, 55.0f);
  const float rhinitis = clamp01(in.rhinitis_severity_01);
  const float crying = clamp01(in.crying_intensity_01);
  const float oral_hyd = clamp01(in.oral_hydration_01);
  const float prand = clamp01(in.meal_postprandial_01);
  const float fat_meal = clamp01(in.meal_fat_01);
  const float diar = clamp01(in.diarrhea_severity_01);
  const float bladder_fill = clampf(in.bladder_fill_01, 0.0f, 1.15f);
  const float blood_loss = clampf(in.blood_loss_ml, 0.0f, 3200.0f);
  const float core_temp_c = clampf(static_cast<float>(genome.physiology.core_temperature_c), 33.0f, 42.0f);
  const float muc_infl = clamp01(static_cast<float>(genome.physiology.mucosal_inflammation_index));
  const float eff_rhinitis = clamp01(std::max(rhinitis, 0.65f * muc_infl));

  // 2. Nadler Blood Volume, Hemorrhagic Load, Hematocrit & Effective Hydration
  const float base_tbv_ml = is_male
      ? ((0.3669f * h_m * h_m * h_m + 0.03219f * est_mass_kg + 0.6041f) * 1000.0f)
      : ((0.3561f * h_m * h_m * h_m + 0.03308f * est_mass_kg + 0.1833f) * 1000.0f);
  // Subtle plasma-volume contraction in advanced nonagenarian senescence (~5-6% lower resting TBV at 90y)
  const float age_tbv_ml = base_tbv_ml * (1.0f - 0.055f * sen_90_01);
  const float loss_frac = clampf(blood_loss / std::max(2800.0f, age_tbv_ml), 0.0f, 0.65f);
  snap.blood_volume_ml = std::max(1400.0f, age_tbv_ml - blood_loss);

  // Severe diarrhea, heat/exertion diaphoresis, and acute hemorrhage deplete effective hydration
  const float heat_drive = clamp01((temp_c - 24.0f) / 18.0f);
  const float fever_drive = clamp01((core_temp_c - 37.1f) / 2.5f);
  const float fluid_drain =
      0.24f * diar + 0.10f * exertion * heat_drive + 0.05f * fever_drive + 0.22f * loss_frac;
  const float eff_hyd = clamp01(hyd_in - fluid_drain);
  snap.effective_hydration_01 = eff_hyd;

  // Hematocrit: dehydration/diarrhea hemoconcentrate; acute hemorrhage + transcapillary refill dilute
  const float base_hct = (is_male ? 0.45f : 0.41f) - 0.022f * age_01 - 0.015f * sen_90_01;
  const float hct = clampf(
      base_hct + 0.045f * (0.60f - eff_hyd) - 0.16f * loss_frac,
      0.20f, 0.60f);
  snap.hematocrit_01 = hct;
  snap.plasma_volume_ml = snap.blood_volume_ml * (1.0f - hct);
  snap.arterial_spo2_01 = clampf(
      0.985f - 0.016f * age_01 - 0.010f * sen_90_01 - 0.065f * std::max(0.0f, loss_frac - 0.20f),
      0.84f, 0.995f);

  // 3. Coupled Gastrointestinal Tract, Gastric Secretion & Bristol 1-7 Diarrhea Physiology
  GiPhysiologyInput gi_in{};
  gi_in.prandial_state_01 = prand;
  gi_in.meal_fat_fraction_01 = fat_meal;
  // Sympathetic exertion, emotional crying stress, and hemorrhage suppress vagal digestive tone
  gi_in.vagal_tone_01 = clampf(
      0.72f - 0.35f * exertion - 0.12f * crying - 0.30f * loss_frac, 0.15f, 0.95f);
  gi_in.diarrhea_severity_01 = diar;
  const GiPhysiologyState gi = evaluate_gi_physiology(genome, gi_in);

  snap.bristol_scale_1to7 = gi.bristol_scale_1to7;
  snap.stool_water_output_ml_day = gi.stool_water_output_ml_day;
  // Late-senescence parietal-cell hypochlorhydria raises fasting gastric pH mildly beyond 85y
  snap.gastric_ph = clampf(gi.gastric_ph + 0.28f * sen_90_01 * (1.0f - 0.50f * prand), 1.40f, 5.20f);

  const float gastric_hyd_age = (0.84f + 0.16f * eff_hyd) * (1.0f - 0.12f * sen_90_01);
  snap.gastric_juice_rate_ml_min = (gi.gastric_acid_secretion_ml_day / 1440.0f) * gastric_hyd_age;
  snap.gastric_fluid_volume_ml = gi.gastric_current_volume_ml;
  snap.chyme_flow_rate_ml_min = (gi.total_gi_fluid_load_l_day * 1000.0f) / 1440.0f;
  snap.fecal_water_rate_ml_min = gi.stool_water_output_ml_day / 1440.0f;
  snap.colonic_fluid_volume_ml = clampf(
      185.0f + 55.0f * prand + 640.0f * std::pow(gi.diarrhea_severity_01, 1.25f),
      120.0f, 1100.0f);

  // Hepatobiliary & exocrine pancreatic secretions (CCK/secretin postprandial response + hydration/90y decay)
  const float cck_drive = prand * (0.45f + 0.55f * fat_meal);
  const float hep_hyd = 0.85f + 0.15f * eff_hyd;
  snap.bile_rate_ml_min = clampf(
      (0.46f + 0.42f * cck_drive) * (bsa_m2 / 1.78f) * hep_hyd * (1.0f - 0.10f * age_01 - 0.08f * sen_90_01),
      0.24f, 1.25f);
  const float gb_rest_ml = (is_male ? 30.0f : 27.0f) * (0.85f + 0.15f * h_ratio);
  snap.gallbladder_bile_volume_ml = gb_rest_ml * (1.0f - 0.70f * cck_drive);
  snap.pancreatic_juice_rate_ml_min = clampf(
      (0.68f + 1.10f * prand * (0.55f + 0.45f * fat_meal)) * hep_hyd *
          (1.0f - 0.14f * age_01 - 0.10f * sen_90_01),
      0.30f, 2.40f);

  // 4. Renal Osmoregulation (ADH/AVP), Exercise Antidiuresis, 90y Concentrating Reserve & Bladder Volume
  const float hypo_drive = clampf(loss_frac * 2.5f, 0.0f, 1.5f);
  // Vigorous exercise + heat + emotional stress trigger non-osmotic AVP release & renal vasoconstriction
  const float ex_antidiuresis = 1.65f * exertion * (0.45f + 0.55f * heat_drive) + 0.45f * crying;
  const float adh = clampf(
      0.40f + 11.2f * std::pow(1.0f - eff_hyd, 2.1f) + 2.6f * hypo_drive + ex_antidiuresis,
      0.35f, 18.0f);
  const float adh_eff = clamp01((adh - 0.35f) / 10.0f);
  // Medullary aquaporin-2 & countercurrent concentrating ceiling drops from ~1190 mOsm/kg (22y)
  // to ~855 mOsm/kg (90y) (Rowe et al. 1976; Lindeman et al. 1985).
  const float max_conc = 1190.0f - 190.0f * age_01 - 145.0f * sen_90_01;
  snap.urine_osmolarity_mosm_kg = clampf(
      65.0f + (max_conc - 65.0f) * std::pow(adh_eff, 0.62f), 55.0f, 1200.0f);

  const float gfr_age_scale = clampf(1.0f - 0.34f * age_01 - 0.14f * sen_90_01, 0.38f, 1.05f);
  const float ex_renal_shunt = 1.0f - 0.22f * exertion;
  const float daily_osmol =
      (is_male ? 760.0f : 640.0f) * gfr_age_scale * ex_renal_shunt * (1.0f - 0.45f * loss_frac);
  const float urine_l_day = clampf(daily_osmol / std::max(60.0f, snap.urine_osmolarity_mosm_kg),
                                   0.30f, 6.20f);
  snap.urine_production_rate_ml_min = (urine_l_day * 1000.0f) / 1440.0f;

  // Functional bladder capacity shrinks with detrusor fibrosis & collagen cross-linking at 90y
  const float base_blad_cap = is_male ? 490.0f : 445.0f;
  snap.bladder_capacity_ml = clampf(
      base_blad_cap * (0.88f + 0.12f * h_ratio) * (1.0f - 0.14f * age_01 - 0.12f * sen_90_01),
      280.0f, 560.0f);
  snap.bladder_urine_volume_ml = snap.bladder_capacity_ml * bladder_fill;

  // 5. Exocrine Oral, Lacrimal, Cutaneous (Eccrine + Apocrine Sweat & Sebum) & Airway Secretions
  // Saliva: unstimulated ~0.38 mL/min -> stimulated postprandial ~2.5 mL/min.
  // Suppressed by sympathetic exertion, emotional crying dry-mouth, hemorrhage, menopause & 90y acinar atrophy.
  const float symp_dry = clampf(1.0f - 0.38f * exertion - 0.16f * crying - 0.38f * loss_frac, 0.28f, 1.0f);
  const float sal_hyd = 0.45f + 0.55f * (0.55f * eff_hyd + 0.45f * oral_hyd);
  const float sal_age = clampf(1.0f - 0.18f * age_01 - 0.12f * postmeno_dry_01 - 0.15f * sen_90_01, 0.48f, 1.0f);
  snap.saliva_rate_ml_min = clampf(
      (0.36f + 1.95f * prand + 0.25f * oral_hyd) * sal_hyd * symp_dry * sal_age,
      0.06f, 3.60f);
  snap.oral_saliva_volume_ml = clampf(
      (0.55f + 0.85f * sal_hyd + 0.90f * prand) * (0.72f + 0.28f * sal_age) * (0.82f + 0.18f * symp_dry),
      0.28f, 2.80f);

  // Lacrimal tear film (TFOS DEWS II; Mathers 1996; Schaumberg 2003):
  // Basal bilateral turnover ~0.0024 mL/min -> emotional/reflex crying up to ~0.16 mL/min;
  // marked postmenopausal & 90y aqueous-deficient dry eye attenuation.
  const float age_tear = clampf(1.0f - 0.22f * age_01 - 0.14f * postmeno_dry_01 - 0.16f * sen_90_01, 0.42f, 1.0f);
  const float tear_hyd = (0.66f + 0.34f * eff_hyd) * (1.0f - 0.12f * exertion);
  snap.tear_film_rate_ml_min = clampf(
      (0.0024f + 0.160f * std::pow(crying, 1.32f) + 0.014f * eff_rhinitis) * tear_hyd * age_tear,
      0.0006f, 0.20f);
  snap.tear_lake_volume_ml = clampf(
      0.014f * (0.65f + 0.35f * age_tear) * (0.80f + 0.20f * eff_hyd) +
          0.048f * crying * (0.76f + 0.24f * age_tear) + 0.008f * eff_rhinitis,
      0.005f, 0.075f);

  // Eccrine (thermoregulatory) + Apocrine/Palmar (adrenergic emotional stress) sweat secretion:
  // 90y adults exhibit delayed hypothalamic threshold & ~40% reduced maximal eccrine gland output
  // (Inoue et al. 1999; Kenney & Munce 2003), plus ~65% apocrine gland involution.
  const float ecc_thresh_shift = 0.07f * sen_90_01;
  const float thermo_raw =
      0.65f * heat_drive + 0.82f * exertion + 0.35f * heat_drive * exertion + 0.45f * fever_drive;
  const float thermo_sweat_drive = clamp01(thermo_raw - ecc_thresh_shift);
  const float ecc_age_scale = clampf(1.0f - 0.24f * age_01 - 0.16f * sen_90_01, 0.52f, 1.0f);
  const float max_eccrine_ml_min = (is_male ? 26.5f : 21.0f) * (bsa_m2 / 1.80f) * ecc_age_scale;
  const float sweat_hyd_gate =
      (0.36f + 0.64f * std::pow(eff_hyd, 0.85f)) * (1.0f - 0.45f * loss_frac);
  const float cold_supp = (temp_c < 14.0f) ? clamp01((temp_c + 5.0f) / 19.0f) : 1.0f;
  const float eccrine_ml_min =
      (0.34f * cold_supp * (0.75f + 0.25f * ecc_age_scale) +
       max_eccrine_ml_min * std::pow(thermo_sweat_drive, 1.45f)) *
      sweat_hyd_gate;

  // Adrenergic emotional/apocrine component (axillary apocrine + palmar-plantar emotional sweat):
  // active during emotional crying distress or intense sympathetic arousal even in cool air.
  const float apo_age_scale = clampf(1.0f - 0.38f * age_01 - 0.26f * sen_90_01, 0.28f, 1.0f);
  const float apo_sex_scale = is_male ? 1.15f : 0.90f;
  const float emotional_stress_01 = clamp01(crying + 0.25f * exertion);
  const float apocrine_emotional_ml_min =
      (0.012f + 0.34f * std::pow(emotional_stress_01, 1.25f)) * apo_sex_scale * apo_age_scale *
      (0.65f + 0.35f * eff_hyd);

  snap.eccrine_sweat_rate_ml_min = clampf(eccrine_ml_min + apocrine_emotional_ml_min, 0.04f, 32.0f);

  // Sebum: androgen-modulated cutaneous lipid film (steep postmenopausal decline in females 23 -> 90y)
  const float sebum_sex = is_male ? 1.28f : 0.92f;
  const float sebum_age = is_male
      ? clampf(1.0f - 0.42f * age_01 - 0.14f * sen_90_01, 0.38f, 1.0f)
      : clampf(1.0f - 0.36f * age_01 - 0.28f * postmeno_dry_01 - 0.10f * sen_90_01, 0.22f, 1.0f);
  snap.sebum_rate_ml_min = clampf(
      0.0022f * sebum_sex * sebum_age * (0.90f + 0.25f * heat_drive),
      0.0004f, 0.0065f);

  // Nasal mucus & bronchial sputum (rhinitis + crying nasolacrimal rhinorrhea coupling)
  const float airway_age = 1.0f - 0.14f * sen_90_01;
  snap.nasal_mucus_watery_rate_ml_min = clampf(
      (0.045f + 0.38f * eff_rhinitis + 0.26f * crying * (0.75f + 0.25f * age_tear)) *
          (0.70f + 0.30f * eff_hyd) * airway_age,
      0.012f, 0.85f);
  snap.nasal_mucus_thick_rate_ml_min = clampf(
      0.010f + 0.22f * std::pow(eff_rhinitis, 1.45f) * (1.15f - 0.30f * eff_hyd),
      0.004f, 0.40f);
  snap.nasal_mucus_volume_ml = clampf(0.55f + 2.80f * eff_rhinitis + 0.90f * crying, 0.30f, 5.20f);
  snap.bronchial_sputum_rate_ml_min = clampf(
      0.020f + 0.085f * eff_rhinitis + 0.018f * exertion, 0.010f, 0.20f);

  // 6. CSF, Lymphatic/Chyle, Synovial & Serous Internal Compartments
  snap.csf_production_rate_ml_min = clampf(0.355f * (1.0f - 0.18f * age_01 - 0.10f * sen_90_01), 0.19f, 0.42f);
  snap.csf_volume_ml = clampf((is_male ? 146.0f : 138.0f) * (1.0f + 0.18f * age_01 + 0.08f * sen_90_01), 115.0f, 205.0f);

  const float lymph_age = clampf(1.0f - 0.20f * age_01 - 0.10f * sen_90_01, 0.65f, 1.0f);
  const float chyle_surge = prand * (0.25f + 0.75f * fat_meal);
  snap.lymph_flow_rate_ml_min = clampf(
      (2.00f + 2.40f * exertion) * (bsa_m2 / 1.78f) * lymph_age * (0.80f + 0.20f * eff_hyd),
      0.85f, 6.20f);
  snap.chyle_flow_rate_ml_min = clampf(
      (0.52f + 1.65f * chyle_surge) * lymph_age, 0.22f, 3.20f);
  const float chyle_opacity = clamp01(0.12f + 0.84f * chyle_surge);

  snap.synovial_turnover_rate_ml_min = clampf(
      (0.042f + 0.075f * exertion) * (1.0f - 0.18f * age_01 - 0.10f * sen_90_01) * (0.80f + 0.20f * eff_hyd),
      0.015f, 0.16f);
  snap.synovial_total_volume_ml = clampf(
      (is_male ? 22.0f : 19.0f) * (0.85f + 0.15f * h_ratio) * (1.0f - 0.12f * age_01 - 0.08f * sen_90_01),
      11.0f, 30.0f);
  snap.serous_exudate_rate_ml_min = clampf(0.052f * (bsa_m2 / 1.78f), 0.03f, 0.10f);

  // 7. Populate Shared Dynamic BioFluidStateMod
  snap.state_mod.urine_osmolarity_mosm_kg = snap.urine_osmolarity_mosm_kg;
  snap.state_mod.blood_spo2_01 = snap.arterial_spo2_01;
  snap.state_mod.hematocrit_01 = snap.hematocrit_01;
  snap.state_mod.chyle_opacity_01 = chyle_opacity;
  snap.state_mod.gastric_ph = snap.gastric_ph;
  snap.state_mod.bristol_scale_1to7 = snap.bristol_scale_1to7;
  snap.state_mod.rhinitis_purulence_01 = clamp01(eff_rhinitis * (1.0f - 0.35f * crying));
  snap.state_mod.hydration_01 = eff_hyd;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // 8. FULL-Edition Adult Reproductive & Sustained Autonomic Arousal Secretion Physiology
  const float arousal_in = clamp01(in.arousal_intensity_01);
  const float dur_s = clampf(in.arousal_duration_s, 0.0f, 7200.0f);
  const float ovul_in = clamp01(in.ovulatory_phase_01);
  const float mens_in = clamp01(in.menstrual_flow_01);

  // Sympathetic emotional distress or exhaustive exertion competes with parasympathetic NO/VIP vasocongestion
  const float symp_arousal_gate = clampf(
      1.0f - 0.24f * crying - 0.20f * std::max(0.0f, exertion - 0.50f) * 2.0f, 0.55f, 1.0f);

  if (!is_male) {
    // Smooth logistic menopausal transition centered at age 51.0y (width 2.2y; Burger 2002)
    const float meno_01 = 1.0f / (1.0f + std::exp(-(age - 51.0f) / 2.2f));
    snap.is_postmenopausal = (age >= 51.0f);

    // Adult estradiol trophic index: high & ovulatory-modulated pre-menopause; declines through
    // early postmenopause (55..75y) and further into nonagenarian GSM hypoestrogenemia (75..95y).
    const float pre_age_fade = 1.0f - 0.12f * clamp01((age - 34.0f) / 17.0f);
    const float pre_estro = clamp01((0.68f + 0.32f * ovul_in) * pre_age_fade);
    const float post_estro = clampf(
        0.18f - 0.045f * clamp01((age - 55.0f) / 20.0f) - 0.055f * sen_90_01, 0.07f, 0.22f);
    const float estro_01 = lerpf(pre_estro, post_estro, meno_01);
    snap.estrogen_status_01 = estro_01;

    // Genitourinary Syndrome of Menopause (GSM) mucosal capillary & epithelial trophic gate:
    // 1.00 for premenopausal 22y Hannah -> ~0.95 at 70y -> ~0.75 at 90y (Bachmann & Nevadunsky 2000).
    const float gsm_trophic_gate = 1.0f - 0.26f * sen_90_01;

    // Sustained pelvic vasocongestion ramp over `arousal_duration_s`:
    // Premenopausal eNOS/VIP onset tau ~22 s; early postmenopausal ~55 s; nonagenarian ~78 s.
    const float tau_cong_s = 22.0f + 30.0f * meno_01 + 26.0f * sen_90_01;
    const float ramp_01 = (dur_s > 0.0f) ? (1.0f - std::exp(-dur_s / tau_cong_s)) : 0.0f;
    const float perf_gate =
        (0.72f + 0.28f * eff_hyd) * (1.0f - 0.50f * loss_frac) * symp_arousal_gate;
    const float vasocong = clamp01(
        arousal_in * ramp_01 * (0.42f + 0.58f * estro_01) * perf_gate * (0.85f + 0.15f * gsm_trophic_gate));
    snap.pelvic_vasocongestion_01 = vasocong;

    // Two-component secretion (Levin 2003):
    //   1) Vaginal epithelial capillary plasma transudate (dominant ~72% during peak vasocongestion)
    //   2) Bartholin (greater vestibular) & Skene (paraurethral) mucin secretion (~28%)
    const float basal_trans =
        lerpf(0.011f, 0.041f, estro_01) * (0.80f + 0.20f * eff_hyd) * (0.72f + 0.28f * gsm_trophic_gate);
    const float basal_gland =
        lerpf(0.005f, 0.018f, estro_01) * (0.80f + 0.20f * eff_hyd) * (0.70f + 0.30f * gsm_trophic_gate);
    const float estro_gain = (0.22f + 0.78f * std::pow(estro_01, 0.85f)) * gsm_trophic_gate;

    const float arousal_trans =
        2.48f * std::pow(vasocong, 1.05f) * estro_gain * (0.75f + 0.25f * eff_hyd);
    const float arousal_gland =
        0.94f * std::pow(vasocong, 1.15f) * (0.32f + 0.68f * estro_01) * (0.78f + 0.22f * gsm_trophic_gate);

    snap.vaginal_transudate_rate_ml_min = clampf(basal_trans + arousal_trans, 0.006f, 2.55f);
    snap.bartholin_skene_rate_ml_min = clampf(basal_gland + arousal_gland, 0.003f, 0.98f);
    snap.vestibular_lubrication_rate_ml_min = clampf(
        snap.vaginal_transudate_rate_ml_min + snap.bartholin_skene_rate_ml_min,
        0.009f, 3.50f);

    // Exact integral of congestion-weighted accumulation-reabsorption ODE over `arousal_duration_s`
    // Effective integrated congestion time T_eff = int_0^T (1 - exp(-t/tau_c)) dt = T - tau_c*(1 - exp(-T/tau_c))
    const float t_eff_s = (dur_s > 0.0f) ? std::max(0.0f, dur_s - tau_cong_s * ramp_01) : 0.0f;
    const float peak_vasocong = clamp01(
        arousal_in * (0.42f + 0.58f * estro_01) * perf_gate * (0.85f + 0.15f * gsm_trophic_gate));
    const float peak_arousal_rate =
        2.48f * std::pow(peak_vasocong, 1.05f) * estro_gain * (0.75f + 0.25f * eff_hyd) +
        0.94f * std::pow(peak_vasocong, 1.15f) * (0.32f + 0.68f * estro_01) * (0.78f + 0.22f * gsm_trophic_gate);
    const float v_basal_ml =
        (0.30f + 0.48f * estro_01) * (0.78f + 0.22f * eff_hyd) * (0.75f + 0.25f * gsm_trophic_gate);
    const float v_max_arousal_ml = std::min(17.2f, peak_arousal_rate * 5.25f);
    const float tau_acc_s = 240.0f;
    const float v_accum_ml = v_max_arousal_ml * (1.0f - std::exp(-t_eff_s / tau_acc_s));
    snap.vestibular_fluid_volume_ml = clampf(v_basal_ml + v_accum_ml, 0.0f, 18.0f);

    // Cervical mucus secretion & pool (strictly premenopausal ovulatory-estrogen driven)
    const float fertile_drive = (1.0f - meno_01) * (0.18f + 0.82f * ovul_in);
    snap.cervical_mucus_rate_ml_min = clampf(
        (0.00010f + 0.0034f * fertile_drive) * (0.78f + 0.22f * eff_hyd) * (0.75f + 0.25f * gsm_trophic_gate),
        0.00006f, 0.0045f);
    snap.cervical_mucus_volume_ml = clampf(
        (0.25f * gsm_trophic_gate) + 2.45f * fertile_drive, 0.12f, 3.20f);

    // Active menstrual shedding (strictly premenopausal; ceases with menopause)
    const float eff_mens = mens_in * (1.0f - meno_01);
    snap.menstrual_flow_rate_ml_min = clampf(0.045f * eff_mens, 0.0f, 0.060f);
    snap.menstrual_cavity_volume_ml = clampf(14.0f * eff_mens, 0.0f, 22.0f);

    // Male-only fields remain strictly 0 for female physiology
    snap.pre_ejaculate_rate_ml_min = 0.0f;
    snap.pre_ejaculate_volume_ml = 0.0f;
    snap.seminal_reserve_volume_ml = 0.0f;
    snap.seminal_emission_rate_ml_min = 0.0f;

    // Synchronize FULL-edition material modulators & live lubrication rheology telemetry
    snap.state_mod.arousal_01 = vasocong;
    snap.state_mod.estrogen_status_01 = estro_01;
    if (eff_mens > 0.05f) {
      snap.state_mod.menstrual_phase_01 = lerpf(0.05f, 0.16f, 1.0f - eff_mens);
    } else {
      // ovul_in = 1.0 -> day 14 (0.50 peak fertile); ovul_in = 0.0 -> late luteal (0.88)
      snap.state_mod.menstrual_phase_01 = lerpf(0.88f, 0.50f, ovul_in);
    }
    const BioFluidMaterialProps lub_mat =
        evaluate_biofluid_material(BioFluidKind::VestibularLubrication, snap.state_mod);
    snap.vestibular_viscosity_pa_s = lub_mat.zero_shear_viscosity_pa_s;
    snap.vestibular_spinnbarkeit_m = lub_mat.spinnbarkeit_m;
  } else {
    // Male adult reproductive physiology (Cowper's pre-ejaculate & prostate/seminal vesicle reserve)
    snap.is_postmenopausal = false;
    snap.estrogen_status_01 = 0.20f;
    const float age_androg = clampf(1.0f - 0.30f * age_01 - 0.18f * sen_90_01, 0.44f, 1.0f);
    const float tau_cong_s = 18.0f + 20.0f * age_01 + 16.0f * sen_90_01;
    const float ramp_01 = (dur_s > 0.0f) ? (1.0f - std::exp(-dur_s / tau_cong_s)) : 0.0f;
    const float vasocong = clamp01(
        arousal_in * ramp_01 * age_androg * (0.75f + 0.25f * eff_hyd) *
        (1.0f - 0.50f * loss_frac) * symp_arousal_gate);
    snap.pelvic_vasocongestion_01 = vasocong;

    // Female-only fields remain strictly 0 for male physiology
    snap.vaginal_transudate_rate_ml_min = 0.0f;
    snap.bartholin_skene_rate_ml_min = 0.0f;
    snap.vestibular_lubrication_rate_ml_min = 0.0f;
    snap.vestibular_fluid_volume_ml = 0.0f;
    snap.vestibular_viscosity_pa_s = 0.0f;
    snap.vestibular_spinnbarkeit_m = 0.0f;
    snap.cervical_mucus_rate_ml_min = 0.0f;
    snap.cervical_mucus_volume_ml = 0.0f;
    snap.menstrual_flow_rate_ml_min = 0.0f;
    snap.menstrual_cavity_volume_ml = 0.0f;

    // Bulbourethral (Cowper's) clear lubricating pre-ejaculate & seminal vesicle/prostate reserve
    snap.pre_ejaculate_rate_ml_min = clampf(0.18f * vasocong * (0.75f + 0.25f * eff_hyd), 0.0f, 0.24f);
    const float t_eff_s = (dur_s > 0.0f) ? std::max(0.0f, dur_s - tau_cong_s * ramp_01) : 0.0f;
    snap.pre_ejaculate_volume_ml = clampf(
        1.45f * arousal_in * age_androg * symp_arousal_gate * (1.0f - std::exp(-t_eff_s / 180.0f)),
        0.0f, 1.80f);
    snap.seminal_reserve_volume_ml = clampf(
        3.90f * (0.88f + 0.12f * h_ratio) * (1.0f - 0.26f * age_01 - 0.14f * sen_90_01) *
            (0.82f + 0.18f * eff_hyd),
        1.30f, 5.50f);
    snap.seminal_emission_rate_ml_min = clampf(0.0025f * age_androg + 0.008f * vasocong, 0.0f, 0.015f);

    snap.state_mod.arousal_01 = vasocong;
    snap.state_mod.menstrual_phase_01 = 0.0f;
    snap.state_mod.estrogen_status_01 = 0.20f;
  }
#endif

  return snap;
}

float biofluid_rate_ml_min(
    const BioFluidPhysiologySnapshot& snap,
    BioFluidKind kind) noexcept {
  switch (kind) {
    case BioFluidKind::Water:               return 0.0f;
    case BioFluidKind::Saliva:              return snap.saliva_rate_ml_min;
    case BioFluidKind::TearFilm:            return snap.tear_film_rate_ml_min;
    case BioFluidKind::EccrineSweat:        return snap.eccrine_sweat_rate_ml_min;
    case BioFluidKind::Sebum:               return snap.sebum_rate_ml_min;
    case BioFluidKind::BloodArterial:       return 0.0f;
    case BioFluidKind::BloodVenous:         return 0.0f;
    case BioFluidKind::Plasma:              return 0.0f;
    case BioFluidKind::LymphClear:          return snap.lymph_flow_rate_ml_min;
    case BioFluidKind::ChyleMilky:          return snap.chyle_flow_rate_ml_min;
    case BioFluidKind::Urine:               return snap.urine_production_rate_ml_min;
    case BioFluidKind::GastricJuice:        return snap.gastric_juice_rate_ml_min;
    case BioFluidKind::Bile:                return snap.bile_rate_ml_min;
    case BioFluidKind::PancreaticJuice:     return snap.pancreatic_juice_rate_ml_min;
    case BioFluidKind::NasalMucusWatery:    return snap.nasal_mucus_watery_rate_ml_min;
    case BioFluidKind::NasalMucusThick:     return snap.nasal_mucus_thick_rate_ml_min;
    case BioFluidKind::BronchialSputum:     return snap.bronchial_sputum_rate_ml_min;
    case BioFluidKind::SynovialFluid:       return snap.synovial_turnover_rate_ml_min;
    case BioFluidKind::CerebrospinalFluid:  return snap.csf_production_rate_ml_min;
    case BioFluidKind::ChymeFluid:          return snap.chyme_flow_rate_ml_min;
    case BioFluidKind::FecalSlurryDiarrhea: return snap.fecal_water_rate_ml_min;
    case BioFluidKind::SerousExudate:       return snap.serous_exudate_rate_ml_min;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case BioFluidKind::CervicalMucus:         return snap.cervical_mucus_rate_ml_min;
    case BioFluidKind::VestibularLubrication: return snap.vestibular_lubrication_rate_ml_min;
    case BioFluidKind::PreEjaculate:          return snap.pre_ejaculate_rate_ml_min;
    case BioFluidKind::SeminalFluid:          return snap.seminal_emission_rate_ml_min;
    case BioFluidKind::MenstrualFluid:        return snap.menstrual_flow_rate_ml_min;
#endif
  }
  return 0.0f;
}

float biofluid_cavity_volume_ml(
    const BioFluidPhysiologySnapshot& snap,
    BioFluidKind kind) noexcept {
  switch (kind) {
    case BioFluidKind::Water:               return 0.0f;
    case BioFluidKind::Saliva:              return snap.oral_saliva_volume_ml;
    case BioFluidKind::TearFilm:            return snap.tear_lake_volume_ml;
    case BioFluidKind::EccrineSweat:        return 0.0f;
    case BioFluidKind::Sebum:               return 0.0f;
    case BioFluidKind::BloodArterial:       return snap.blood_volume_ml * 0.22f;
    case BioFluidKind::BloodVenous:         return snap.blood_volume_ml * 0.78f;
    case BioFluidKind::Plasma:              return snap.plasma_volume_ml;
    case BioFluidKind::LymphClear:          return 0.0f;
    case BioFluidKind::ChyleMilky:          return 0.0f;
    case BioFluidKind::Urine:               return snap.bladder_urine_volume_ml;
    case BioFluidKind::GastricJuice:        return snap.gastric_fluid_volume_ml;
    case BioFluidKind::Bile:                return snap.gallbladder_bile_volume_ml;
    case BioFluidKind::PancreaticJuice:     return 0.0f;
    case BioFluidKind::NasalMucusWatery:    return snap.nasal_mucus_volume_ml;
    case BioFluidKind::NasalMucusThick:     return snap.nasal_mucus_volume_ml;
    case BioFluidKind::BronchialSputum:     return 0.0f;
    case BioFluidKind::SynovialFluid:       return snap.synovial_total_volume_ml;
    case BioFluidKind::CerebrospinalFluid:  return snap.csf_volume_ml;
    case BioFluidKind::ChymeFluid:          return snap.gastric_fluid_volume_ml;
    case BioFluidKind::FecalSlurryDiarrhea: return snap.colonic_fluid_volume_ml;
    case BioFluidKind::SerousExudate:       return 0.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case BioFluidKind::CervicalMucus:         return snap.cervical_mucus_volume_ml;
    case BioFluidKind::VestibularLubrication: return snap.vestibular_fluid_volume_ml;
    case BioFluidKind::PreEjaculate:          return snap.pre_ejaculate_volume_ml;
    case BioFluidKind::SeminalFluid:          return snap.seminal_reserve_volume_ml;
    case BioFluidKind::MenstrualFluid:        return snap.menstrual_cavity_volume_ml;
#endif
  }
  return 0.0f;
}

}  // namespace bs::physiology
