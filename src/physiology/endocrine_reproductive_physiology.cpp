// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/endocrine_reproductive_physiology.h"

#include <algorithm>
#include <cmath>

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

inline float gaussian(float x, float center, float sigma) noexcept {
  const float z = (x - center) / std::max(1e-4f, sigma);
  return std::exp(-0.5f * z * z);
}

/// HPA axis circadian cortisol rhythm and cross-axis glucocorticoid suppression state
/// (Van Cauter et al. 1996; Deuschle et al. 1997; Chrousos et al. 1998; Ferrari et al. 2001).
struct HpaCortisolCoupling {
  float circadian_cortisol_ug_dl = 12.0f;  // Diurnal free/total plasma cortisol tone (ug/dL)
  float effective_hpa_drive_01 = 0.15f;    // Composite stress + circadian + geriatric tonic HPA drive
  float hpt_tsh_suppression = 1.0f;        // Glucocorticoid TRH/TSH suppression factor
  float dio1_conversion_factor = 1.0f;     // Peripheral T4 -> T3 5'-deiodinase attenuation
  float hpo_gnrh_suppression = 1.0f;       // Hypothalamic kisspeptin/GnRH pulse generator braking
  float thymus_stress_factor = 1.0f;       // Acute glucocorticoid thymocyte sensitivity
};

HpaCortisolCoupling evaluate_hpa_cortisol_axis(
    float stress_01,
    float demand_01,
    float age_22_90,
    float age_sen,
    float core_temp_c,
    float metabolic_exertion_w) noexcept {
  HpaCortisolCoupling hpa{};

  // Physiological circadian core-temperature cue (nadir ~36.4 C nocturnal -> ~37.3 C afternoon/active).
  // Anchored strictly to morning/midday neutral phase (~09:30, cosinor ~ 0.62) at default 37.0 C,
  // while low metabolic demand + cool nocturnal core temp reflects circadian trough and morning
  // awakening/metabolic arousal reflects the Cortisol Awakening Response (CAR).
  const float temp_phase = clampf((core_temp_c - 36.4f) / 1.0f, 0.0f, 1.2f);
  const float exert_drive = clamp01((metabolic_exertion_w - 85.0f) / 420.0f);
  // Two-harmonic cosinor approximation of human diurnal cortisol rhythm (peak ~08:00, nadir ~01:00).
  const float circadian_phase_rad = kPi * (0.28f + 0.58f * clamp01(1.0f - 0.45f * temp_phase + 0.25f * demand_01));
  const float circadian_wave =
      clamp01(0.55f + 0.36f * std::cos(circadian_phase_rad) + 0.09f * std::cos(2.0f * circadian_phase_rad));

  // Geriatric HPA senescence (Van Cauter 1996; Ferrari 2001): hippocampal glucocorticoid receptor
  // loss flattens circadian cortisol amplitude and elevates nocturnal/mean tonic cortisol by ~22-30%
  // in 90y nonagenarians alongside declining DHEA-S buffering.
  const float circadian_amplitude = 1.0f - 0.24f * age_22_90 - 0.16f * age_sen;
  const float aged_nadir_floor = 0.06f * age_22_90 + 0.11f * age_sen;
  const float diurnal_tone_01 = clamp01(aged_nadir_floor + circadian_amplitude * circadian_wave * 0.42f);

  hpa.circadian_cortisol_ug_dl = clampf(
      5.2f + 11.8f * diurnal_tone_01 + 14.5f * stress_01 + 4.2f * exert_drive, 3.8f, 34.0f);
  hpa.effective_hpa_drive_01 = clamp01(
      stress_01 + 0.12f * aged_nadir_floor + 0.18f * exert_drive +
      0.06f * std::max(0.0f, circadian_wave - 0.65f));

  // Cross-axis HPA braking onto HPT (TRH/TSH + peripheral DIO1 T4->T3) and HPO/HPG (GnRH pulsatility):
  hpa.hpt_tsh_suppression = clampf(1.0f - 0.15f * hpa.effective_hpa_drive_01, 0.78f, 1.0f);
  hpa.dio1_conversion_factor = clampf(
      1.0f - 0.14f * hpa.effective_hpa_drive_01 - 0.10f * age_22_90 - 0.09f * age_sen, 0.64f, 1.02f);
  hpa.hpo_gnrh_suppression = clampf(1.0f - 0.19f * hpa.effective_hpa_drive_01, 0.72f, 1.0f);
  hpa.thymus_stress_factor = clampf(1.0f - 0.08f * std::max(0.0f, stress_01 - 0.35f), 0.90f, 1.0f);
  return hpa;
}

/// HPT axis closed-loop TSH/fT4/fT3 and nuclear TR-receptor thermogenic BMR coupling
/// (Hegedus 2004; Silva 2006; Surks & Hollowell 2007; Dietrich et al. 2012).
struct HptAxisState {
  float tsh_miu_l = 1.65f;
  float free_t4_pmol_l = 17.0f;
  float free_t3_pmol_l = 5.1f;
  float thyroid_volume_cm3 = 14.0f;
  float thyroid_bmr_multiplier = 1.0f;
};

HptAxisState evaluate_hpt_axis(
    bool is_male,
    float h_ratio,
    float age_u,
    float age_sen,
    float iodine_01,
    float demand_01,
    const HpaCortisolCoupling& hpa) noexcept {
  HptAxisState hpt{};

  // Michaelis-Menten dietary iodine uptake saturation (1.0 at sufficiency -> goitrogenic drive when deficient).
  const float iodine_sat = iodine_01 / (0.14f + 0.86f * iodine_01);
  const float iodine_deficit = clamp01(1.0f - iodine_sat);
  const float iodine_goiter = (1.0f - iodine_01) * 0.48f + 0.22f * iodine_deficit;

  // NHANES III healthy adult aging TSH setpoint shift (Surks & Hollowell 2007):
  // ~1.62 mIU/L at 22-23y -> ~2.75 mIU/L at 85y -> ~3.02 mIU/L at 90y without clinical hypothyroidism.
  const float demand_trh_boost = 1.0f + 0.08f * clamp01(demand_01 - 0.25f);
  hpt.tsh_miu_l = clampf(
      (1.62f + 1.08f * age_u + 0.34f * age_sen + 2.15f * iodine_goiter) *
          hpa.hpt_tsh_suppression * demand_trh_boost,
      0.45f, 6.8f);

  // Secretory Free T4 remains well defended across aging (~17.2 pmol/L at 22y -> ~15.1 pmol/L at 90y)
  // via compensatory TSH feedback, dropping under iodine deficiency.
  const float tsh_secretory_comp = 1.0f + 0.045f * std::log(std::max(0.4f, hpt.tsh_miu_l) / 1.62f);
  hpt.free_t4_pmol_l = clampf(
      (17.1f - 1.55f * age_u - 0.55f * age_sen - 3.6f * iodine_goiter + 0.85f * demand_01) *
          clampf(tsh_secretory_comp, 0.90f, 1.08f),
      10.5f, 22.5f);

  // Active Free T3 is governed primarily (~80%) by peripheral hepatic/renal DIO1 & local DIO2
  // 5'-deiodinase conversion of fT4, which attenuates with HPA cortisol and geriatric senescence
  // ("healthy low-T3 aging shift", Mariotti et al. 1993).
  const float demand_dio2 = 1.0f + 0.075f * demand_01;
  const float raw_ft3 = 0.308f * hpt.free_t4_pmol_l * hpa.dio1_conversion_factor * demand_dio2;
  hpt.free_t3_pmol_l = clampf(raw_ft3, 2.7f, 6.9f);

  // Adult thyroid morphometry (Hegedus 2004): M ~17.2 cm^3, F ~14.0 cm^3, mild midlife stromal/nodular
  // increase followed by subtle late-life parenchymal involution; trophic TSH goiter under low iodine.
  const float base_thyroid_cm3 = is_male ? 17.2f : 14.0f;
  const float age_thyroid_vol = 1.0f + 0.085f * age_u - 0.045f * age_sen;
  hpt.thyroid_volume_cm3 =
      base_thyroid_cm3 * std::pow(h_ratio, 1.6f) * (age_thyroid_vol + 0.56f * iodine_goiter);

  // Nuclear TR-alpha/beta receptor Hill-type thermogenic BMR coupling (Silva 2006):
  // fT3 = 4.9 pmol/L anchors 1.00x; 22y young adult (~5.2 pmol/L) sits near 1.01x, while 90y
  // nonagenarian (~3.95 pmol/L + reduced UCP1/brown-fat recruitment) lowers BMR drive to ~0.935x.
  const float ft3_norm = hpt.free_t3_pmol_l / (hpt.free_t3_pmol_l + 3.8f);
  const float ft3_ref = 4.9f / (4.9f + 3.8f);
  const float tr_thermogenic = 1.0f + 0.42f * (ft3_norm - ft3_ref);
  const float ucp_demand = 0.025f * (demand_01 - 0.25f) * (1.0f - 0.35f * age_sen);
  hpt.thyroid_bmr_multiplier = clampf(tr_thermogenic + ucp_demand - 0.018f * age_sen, 0.86f, 1.15f);
  return hpt;
}

/// Evaluates female 28-day HPO cycle hormones (Stricker et al. 2006) blended smoothly across
/// STRAW+10 perimenopause (~51y) into early and late 90y postmenopausal baselines (Burger 2002; Hall 2015).
struct FemaleHpoCycle {
  float lh_iu_l = 6.0f;
  float fsh_iu_l = 6.0f;
  float estradiol_pg_ml = 100.0f;
  float progesterone_ng_ml = 1.0f;
  float meno_01 = 0.0f;
  float late_postmeno_01 = 0.0f;
};

FemaleHpoCycle evaluate_female_hpo_axis(
    float age,
    float cycle_day_in,
    float body_fat_frac,
    const HpaCortisolCoupling& hpa) noexcept {
  FemaleHpoCycle out{};

  // STRAW+10 menopausal logistic centered at age 51.0y (width 2.15y) plus late postmenopausal
  // pituitary gonadotroph senescence ramp (65..92y, Chakravarti 1976; Hall 2015).
  out.meno_01 = 1.0f / (1.0f + std::exp(-(age - 51.0f) / 2.15f));
  out.late_postmeno_01 = smoothstep01(65.0f, 92.0f, age);

  // Subtle ovarian follicular reserve decline (Inhibin B drop) from age 35y -> 48y elevates early
  // follicular FSH modestly even prior to complete menopausal arrest.
  const float perimeno_reserve_loss = smoothstep01(34.0f, 50.0f, age);
  const float day = std::fmod(std::max(0.0f, cycle_day_in - 1.0f), 28.0f) + 1.0f;

  // Prime 22y 28-day ovarian steroid & pituitary gonadotropin waveforms (Stricker et al. 2006):
  //   - Early follicular (days 1-5): FSH follicular recruitment wave, low E2 (~42 pg/mL), low P4
  //   - Late follicular (days 10-13.5): dominant follicle E2 surge (~285 pg/mL peak day 13.0)
  //   - Ovulatory switch (day 13.8-14.0): E2 positive feedback triggers sharp LH (~44 IU/L) & FSH surge
  //   - Mid-luteal (days 18-24): corpus luteum P4 peak (~15.5 ng/mL day 21) & secondary E2 (~145 pg/mL)
  //     suppressing tonic FSH/LH via negative feedback until luteolysis (days 26-28).
  const float foll_recruit = gaussian(day, 3.6f, 2.2f);
  const float preov_e2_surge = gaussian(day, 13.0f, 1.85f);
  const float ovul_lh_surge = gaussian(day, 13.85f, 1.05f);
  const float ovul_fsh_surge = gaussian(day, 13.95f, 1.15f);
  const float luteal_corpus = gaussian(day, 21.0f, 3.3f);

  const float pre_e2 =
      (40.0f + 242.0f * preov_e2_surge + 108.0f * luteal_corpus) * (1.0f - 0.10f * perimeno_reserve_loss);
  const float pre_p4 =
      (0.38f + 15.2f * luteal_corpus) * (1.0f - 0.14f * perimeno_reserve_loss);
  // Luteal P4 + E2 negative feedback gently suppresses mid-luteal tonic FSH/LH below early-follicular baseline.
  const float luteal_neg_fb = 1.0f - 0.24f * luteal_corpus;
  const float pre_lh = (5.4f * luteal_neg_fb) + 39.0f * ovul_lh_surge;
  const float pre_fsh =
      (4.9f * luteal_neg_fb) + (2.7f + 3.2f * perimeno_reserve_loss) * foll_recruit + 12.2f * ovul_fsh_surge;

  // Postmenopausal baseline (loss of ovarian E2 & Inhibin B -> hypergonadotropic hypoestrogenism):
  // Early postmenopause (55-68y) peaks at FSH ~76 IU/L, LH ~37 IU/L; by 85y-90y pituitary gonadotroph
  // senescence moderates FSH to ~60-64 IU/L and LH to ~29-31 IU/L while remaining strongly elevated.
  const float post_fsh = 76.0f - 16.5f * out.late_postmeno_01;
  const float post_lh = 37.5f - 8.5f * out.late_postmeno_01;
  // Postmenopausal peripheral estradiol derives from adipose aromatase conversion of adrenal androstenedione
  // (~10-15 pg/mL depending on adiposity, declining modestly at 90y with adrenal DHEA/androstenedione drop).
  const float adip_aromatase = clampf(0.82f + 0.80f * body_fat_frac, 0.85f, 1.35f);
  const float post_e2 = clampf((13.8f - 2.6f * out.late_postmeno_01) * adip_aromatase, 8.5f, 18.5f);
  const float post_p4 = 0.22f - 0.04f * out.late_postmeno_01;

  // HPA stress suppression acts more strongly on premenopausal cyclic GnRH than on postmenopausal tonic elevation.
  const float cycle_stress = hpa.hpo_gnrh_suppression;
  const float post_stress = 0.55f + 0.45f * hpa.hpo_gnrh_suppression;
  out.lh_iu_l = (pre_lh * (1.0f - out.meno_01) * cycle_stress) + (post_lh * out.meno_01 * post_stress);
  out.fsh_iu_l = (pre_fsh * (1.0f - out.meno_01) * cycle_stress) + (post_fsh * out.meno_01 * post_stress);
  out.estradiol_pg_ml = std::max(
      8.0f, (pre_e2 * (1.0f - out.meno_01) * cycle_stress) + (post_e2 * out.meno_01));
  out.progesterone_ng_ml = std::max(
      0.15f, (pre_p4 * (1.0f - out.meno_01) * (0.4f + 0.6f * cycle_stress)) + (post_p4 * out.meno_01));
  return out;
}

}  // namespace

EndocrineReproductiveState evaluate_endocrine_reproductive_physiology(
    const BodyGenome& genome,
    const EndocrineReproductiveInput& in) noexcept {
  EndocrineReproductiveState st{};
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_ratio = clampf(
      static_cast<float>(genome.height_m / (is_male ? 1.78 : 1.74)), 0.78f, 1.28f);
  const float stress = clamp01(in.stress_cortisol_01);
  const float iodine = clampf(in.iodine_sufficiency_01, 0.25f, 1.0f);
  const float demand = clamp01(in.metabolic_demand_01);

  // Multi-phase aging ramps preserving canonical 22y-23y baseline while resolving 85y -> 90y -> 95y.
  const float age_u = clamp01((age - 23.0f) / 62.0f);
  const float age_22_90 = clamp01((age - 22.0f) / 68.0f);
  const float age_sen = smoothstep01(60.0f, 92.0f, age);

  // 1. HPA Axis & Cortisol Circadian Rhythm (cross-coupled into HPT, Thymus, and HPO/HPG)
  const HpaCortisolCoupling hpa = evaluate_hpa_cortisol_axis(
      stress, demand, age_22_90, age_sen,
      static_cast<float>(genome.physiology.core_temperature_c),
      static_cast<float>(genome.physiology.metabolic_exertion_w));

  // 2. HPT Axis & Adult Thyroid / Parathyroid Homeostasis (Hegedus 2004; Surks & Hollowell 2007)
  const HptAxisState hpt = evaluate_hpt_axis(is_male, h_ratio, age_u, age_sen, iodine, demand, hpa);
  st.tsh_miu_l = hpt.tsh_miu_l;
  st.free_t4_pmol_l = hpt.free_t4_pmol_l;
  st.free_t3_pmol_l = hpt.free_t3_pmol_l;
  st.thyroid_volume_cm3 = hpt.thyroid_volume_cm3;
  st.thyroid_bmr_multiplier = hpt.thyroid_bmr_multiplier;

  // Parathyroid CaSR feedback & ionized Ca2+ homeostasis:
  // mild benign secondary PTH elevation in 80-95y due to lower renal calcitriol synthesis & Ca intake.
  const float pth_raw = 29.0f + 16.5f * age_u + 6.5f * age_sen;
  st.intact_pth_pg_ml = clampf(pth_raw, 15.0f, 64.0f);
  st.ionized_ca_mmol_l = clampf(1.23f - 0.020f * age_u - 0.010f * age_sen, 1.16f, 1.28f);

  // 3. Thymus Adult Involution (Steinmann et al. 1985):
  // Functional lymphoid cortex shrinks exponentially ~3.8%/yr; gross lobular fat-infiltrated volume
  // shrinks from ~26 cm^3 (22-23y) to ~11.5 cm^3 (85y) and ~10.8 cm^3 (90y).
  const float age_over_18 = std::max(0.0f, age - 18.0f);
  st.thymus_lymphoid_fraction = clampf(
      0.64f * std::exp(-0.038f * age_over_18) * hpa.thymus_stress_factor, 0.038f, 0.65f);
  const float base_thymus_cm3 = (is_male ? 27.5f : 25.5f) * std::pow(h_ratio, 1.4f);
  const float invol_vol_frac = clampf(
      0.40f + 0.60f * std::exp(-0.029f * std::max(0.0f, age - 23.0f)), 0.39f, 1.06f);
  st.thymus_volume_cm3 = base_thymus_cm3 * invol_vol_frac;
  st.thymus_scale_3d = std::cbrt(std::max(0.25f, invol_vol_frac));

  // 4. HPO / HPG Axis & Clinical Adult Reproductive Endocrinology (strictly 18-95y).
  // Note on Edition Parity: clinical hormone lab profiles and medical organ morphometry below
  // run identically in both BS_EDITION_FULL=1 and BS_EDITION_FULL=0 (CENSORED) builds, while
  // 3D pelvic reproductive surface meshes remain strictly guarded in `endocrine_reproductive_organs.cpp`.
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  constexpr bool kFullEditionActive = true;
#else
  constexpr bool kFullEditionActive = false;
#endif
  (void)kFullEditionActive;

  const float body_fat = clampf(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.55f);

  if (!is_male) {
    // Honor explicit `in.menstrual_cycle_day`, falling back to `genome.physiology.menstrual_cycle_day`
    // only when genome explicitly encodes a non-zero cycle day and caller left default 14.0f.
    float eff_cycle_day = in.menstrual_cycle_day;
    if (std::fabs(in.menstrual_cycle_day - 14.0f) < 1e-4f && genome.physiology.menstrual_cycle_day >= 1.0) {
      eff_cycle_day = static_cast<float>(genome.physiology.menstrual_cycle_day);
    }

    const FemaleHpoCycle hpo = evaluate_female_hpo_axis(age, eff_cycle_day, body_fat, hpa);
    st.is_postmenopausal = (age >= 51.0f);
    st.lh_iu_l = hpo.lh_iu_l;
    st.fsh_iu_l = hpo.fsh_iu_l;
    st.estradiol_pg_ml = hpo.estradiol_pg_ml;
    st.progesterone_ng_ml = hpo.progesterone_ng_ml;
    // Female total testosterone declines gradually across adulthood (ovarian stroma + adrenal DHEA decline)
    st.total_testosterone_ng_dl = clampf(38.0f - 12.5f * age_u - 4.0f * age_sen, 14.0f, 55.0f);

    // Adult uterine & ovarian involution across menopause and 90y senescence (Merz et al. 1996)
    const float parity_mult = 1.0f + 0.035f * clampf(static_cast<float>(genome.physiology.parity_count), 0.0f, 4.0f);
    const float uter_invol = 1.0f - 0.50f * hpo.meno_01 - 0.035f * age_u - 0.035f * hpo.late_postmeno_01;
    const float ovar_invol = 1.0f - 0.70f * hpo.meno_01 - 0.045f * age_u - 0.035f * hpo.late_postmeno_01;
    st.uterus_volume_cm3 = 74.0f * std::pow(h_ratio, 1.5f) * parity_mult * clampf(uter_invol, 0.40f, 1.04f);
    st.bilateral_ovary_volume_cm3 = 13.8f * std::pow(h_ratio, 1.3f) * clampf(ovar_invol, 0.21f, 1.04f);
    st.prostate_volume_cm3 = 0.0f;
    st.seminal_vesicle_volume_cm3 = 0.0f;
    st.reproductive_age_scale_3d = std::cbrt(clampf(uter_invol, 0.40f, 1.04f));
  } else {
    st.is_postmenopausal = false;
    // Male HPG axis (Harman et al. 2001 BLSA; Wu et al. 2008 EMAS):
    // Progressive Leydig senescence + SHBG rise lowers total testosterone ~0.9%/yr after 35y,
    // with compensatory rise in LH and FSH and HPA glucocorticoid suppression under stress.
    const float age_over_35 = std::max(0.0f, age - 35.0f);
    const float raw_t = 640.0f - 5.1f * age_over_35 - 32.0f * age_sen;
    st.total_testosterone_ng_dl = clampf(raw_t * hpa.hpo_gnrh_suppression, 235.0f, 760.0f);
    st.lh_iu_l = clampf((4.4f + 3.0f * age_u + 1.1f * age_sen) * (0.5f + 0.5f * hpa.hpo_gnrh_suppression), 2.0f, 11.5f);
    st.fsh_iu_l = clampf((4.2f + 4.5f * age_u + 1.6f * age_sen) * (0.5f + 0.5f * hpa.hpo_gnrh_suppression), 1.8f, 14.0f);
    // Male estradiol derives from testosterone aromatase conversion (slightly elevated with adiposity)
    const float adip_e2 = clampf(0.92f + 0.45f * body_fat, 0.90f, 1.25f);
    st.estradiol_pg_ml = clampf((25.5f + 3.5f * age_u - 1.5f * age_sen) * adip_e2, 15.0f, 40.0f);
    st.progesterone_ng_ml = 0.35f;

    // Benign Prostatic Hyperplasia (BPH) volume curve (Berry et al. 1984):
    // ~21 cm^3 (25y) -> ~46 cm^3 (85y) -> ~50 cm^3 (90y).
    const float bph_t = clampf((age - 25.0f) / 60.0f, 0.0f, 1.18f);
    const float bph_vol_mult = 1.0f + 1.18f * bph_t * bph_t;
    st.prostate_volume_cm3 = 21.0f * std::pow(h_ratio, 1.4f) * bph_vol_mult;
    st.seminal_vesicle_volume_cm3 =
        10.2f * std::pow(h_ratio, 1.3f) * clampf(1.04f - 0.28f * age_u - 0.06f * age_sen, 0.64f, 1.06f);
    st.uterus_volume_cm3 = 0.0f;
    st.bilateral_ovary_volume_cm3 = 0.0f;
    st.reproductive_age_scale_3d = std::cbrt(clampf(bph_vol_mult, 0.95f, 2.45f));
  }
  return st;
}

}  // namespace bs::physiology
