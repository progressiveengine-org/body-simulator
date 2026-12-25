// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/endocrine_reproductive_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

EndocrineReproductiveState evaluate_endocrine_reproductive_physiology(
    const BodyGenome& genome,
    const EndocrineReproductiveInput& in) noexcept {
  EndocrineReproductiveState st{};
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_ratio = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.78, 1.28));
  const float stress = std::clamp(in.stress_cortisol_01, 0.0f, 1.0f);
  const float iodine = std::clamp(in.iodine_sufficiency_01, 0.25f, 1.0f);
  const float demand = std::clamp(in.metabolic_demand_01, 0.0f, 1.0f);

  // 1. HPT Axis & Adult Thyroid / Parathyroid Homeostasis (Hegedus 2004; Surks & Hollowell 2007)
  // TSH rises modestly with healthy adult aging (~1.7 mIU/L at 23y -> ~2.9 mIU/L at 85y).
  const float age_u = std::clamp((age - 23.0f) / 62.0f, 0.0f, 1.0f);
  const float iodine_goiter = (1.0f - iodine) * 0.45f;
  st.tsh_miu_l = std::clamp((1.65f + 1.15f * age_u + 1.8f * iodine_goiter) * (1.0f - 0.14f * stress), 0.45f, 6.5f);
  st.free_t4_pmol_l = std::clamp(17.2f - 1.6f * age_u - 3.2f * iodine_goiter + 0.8f * demand, 10.5f, 22.5f);
  st.free_t3_pmol_l = std::clamp(5.2f - 0.85f * age_u - 0.75f * stress + 0.35f * demand, 2.8f, 6.9f);
  const float base_thyroid_cm3 = is_male ? 17.2f : 14.0f;
  st.thyroid_volume_cm3 = base_thyroid_cm3 * std::pow(h_ratio, 1.6f) * (1.0f + 0.08f * age_u + 0.55f * iodine_goiter);
  st.thyroid_bmr_multiplier = std::clamp(0.84f + 0.032f * st.free_t3_pmol_l, 0.88f, 1.14f);

  // Parathyroid / ionized calcium tightly regulated across adulthood (mild secondary PTH rise in elderly)
  st.intact_pth_pg_ml = std::clamp(29.0f + 18.0f * age_u, 15.0f, 62.0f);
  st.ionized_ca_mmol_l = std::clamp(1.23f - 0.025f * age_u, 1.16f, 1.28f);

  // 2. Thymus Adult Involution (Steinmann et al. 1985):
  // Functional lymphoid cortex shrinks exponentially ~3%/yr; gross lobular fat-infiltrated volume shrinks ~26 -> 11 cm^3.
  const float age_over_18 = std::max(0.0f, age - 18.0f);
  st.thymus_lymphoid_fraction = std::clamp(0.64f * std::exp(-0.038f * age_over_18), 0.04f, 0.65f);
  const float base_thymus_cm3 = (is_male ? 27.5f : 25.5f) * std::pow(h_ratio, 1.4f);
  const float invol_vol_frac = std::clamp(0.42f + 0.58f * std::exp(-0.028f * std::max(0.0f, age - 23.0f)), 0.40f, 1.06f);
  st.thymus_volume_cm3 = base_thymus_cm3 * invol_vol_frac;
  st.thymus_scale_3d = std::cbrt(std::max(0.25f, invol_vol_frac));

  // 3. HPG Axis & Adult Reproductive Physiology (strictly 18-95y)
  if (!is_male) {
    // Smooth perimenopausal transition centered at age 51.0 (logistic width ~2.2y)
    const float meno = 1.0f / (1.0f + std::exp(-(age - 51.0f) / 2.2f));
    st.is_postmenopausal = (age >= 51.0f);
    const float day = std::fmod(std::max(0.0f, in.menstrual_cycle_day - 1.0f), 28.0f) + 1.0f;
    // Pre-menopausal 28-day cycle profiles
    const float ovul_peak = std::exp(-0.5f * std::pow((day - 13.8f) / 1.15f, 2.0f));
    const float luteal_bump = std::exp(-0.5f * std::pow((day - 21.0f) / 3.4f, 2.0f));
    const float pre_lh = 5.5f + 36.0f * ovul_peak;
    const float pre_fsh = 5.2f + 11.5f * ovul_peak + 2.4f * std::exp(-0.5f * std::pow((day - 3.5f) / 2.2f, 2.0f));
    const float pre_e2 = 42.0f + 225.0f * std::exp(-0.5f * std::pow((day - 13.0f) / 2.0f, 2.0f)) + 105.0f * luteal_bump;
    const float pre_p4 = 0.45f + 14.5f * luteal_bump;
    const float stress_sup = 1.0f - 0.18f * stress;
    // Post-menopausal: loss of ovarian negative feedback -> high FSH/LH, low E2/P4
    st.lh_iu_l = (pre_lh * (1.0f - meno) + 34.0f * meno) * stress_sup;
    st.fsh_iu_l = (pre_fsh * (1.0f - meno) + 68.0f * meno) * stress_sup;
    st.estradiol_pg_ml = std::max(8.0f, (pre_e2 * (1.0f - meno) + 14.0f * meno) * stress_sup);
    st.progesterone_ng_ml = std::max(0.15f, pre_p4 * (1.0f - meno) + 0.25f * meno);
    st.total_testosterone_ng_dl = std::clamp(38.0f - 14.0f * age_u, 15.0f, 55.0f);

    // Adult uterine & ovarian involution across menopause (Merz et al. 1996)
    const float uter_invol = 1.0f - 0.50f * meno - 0.04f * age_u;
    const float ovar_invol = 1.0f - 0.70f * meno - 0.05f * age_u;
    st.uterus_volume_cm3 = 74.0f * std::pow(h_ratio, 1.5f) * std::clamp(uter_invol, 0.44f, 1.04f);
    st.bilateral_ovary_volume_cm3 = 13.8f * std::pow(h_ratio, 1.3f) * std::clamp(ovar_invol, 0.24f, 1.04f);
    st.prostate_volume_cm3 = 0.0f;
    st.seminal_vesicle_volume_cm3 = 0.0f;
    st.reproductive_age_scale_3d = std::cbrt(std::clamp(uter_invol, 0.44f, 1.04f));
  } else {
    st.is_postmenopausal = false;
    const float age_over_35 = std::max(0.0f, age - 35.0f);
    st.total_testosterone_ng_dl = std::clamp((640.0f - 5.4f * age_over_35) * (1.0f - 0.16f * stress), 260.0f, 760.0f);
    st.lh_iu_l = std::clamp(4.4f + 3.2f * age_u, 2.0f, 10.5f);
    st.fsh_iu_l = std::clamp(4.2f + 4.8f * age_u, 1.8f, 13.0f);
    st.estradiol_pg_ml = std::clamp(26.0f + 4.0f * age_u, 16.0f, 38.0f);
    st.progesterone_ng_ml = 0.35f;

    // Benign Prostatic Hyperplasia (BPH) volume curve (Berry et al. 1984): ~21 cm^3 (25y) -> ~46 cm^3 (85y)
    const float bph_t = std::clamp((age - 25.0f) / 60.0f, 0.0f, 1.15f);
    const float bph_vol_mult = 1.0f + 1.18f * bph_t * bph_t;
    st.prostate_volume_cm3 = 21.0f * std::pow(h_ratio, 1.4f) * bph_vol_mult;
    st.seminal_vesicle_volume_cm3 = 10.2f * std::pow(h_ratio, 1.3f) * std::clamp(1.04f - 0.30f * age_u, 0.68f, 1.06f);
    st.uterus_volume_cm3 = 0.0f;
    st.bilateral_ovary_volume_cm3 = 0.0f;
    st.reproductive_age_scale_3d = std::cbrt(std::clamp(bph_vol_mult, 0.95f, 2.35f));
  }
  return st;
}

}  // namespace bs::physiology
