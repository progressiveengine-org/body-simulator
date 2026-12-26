// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/skin_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {
namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return std::clamp(v, 0.0f, 1.0f);
}

}  // namespace

SkinPhysiologyState evaluate_skin_physiology(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const ClinicalPanel* disease_opt,
    const SkinPhysiologyInput& in) noexcept {
  SkinPhysiologyState st{};
  st.genotype_pheno = evaluate_human_genotype(genotype);

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float height_cm = clampf(static_cast<float>(genome.height_m) * 100.0f, 135.0f, 225.0f);
  const float age_frac = clamp01((age - 22.0f) / 68.0f);

  // 1. Dermal Collagen & Elastin Aging + ECM Coupling (Shuster 1975; ~0.85%/yr dermal thinning after 25y)
  const float col1 = clampf(static_cast<float>(genome.ecm.collagen_I_factor), 0.25f, 1.60f);
  const float elas = clampf(static_cast<float>(genome.ecm.elastin_factor), 0.20f, 1.60f);
  const float age_years_post25 = std::max(0.0f, age - 25.0f);
  st.dermal_collagen_density_01 =
      clampf((1.0f - 0.0072f * age_years_post25) * (0.55f + 0.45f * col1), 0.30f, 1.15f);
  st.dermal_elastin_recoil_01 =
      clampf((1.0f - 0.0090f * age_years_post25 - 0.08f * genotype.markings.uv_tan_01) * (0.50f + 0.50f * elas),
             0.18f, 1.10f);

  // 2. 18-Site Regional Adult Skin Thickness (Lee & Hwang 2002; Male dermis ~16% thicker than Female)
  const float sex_thick = is_male ? 1.15f : 0.96f;
  const float age_thick = 0.72f + 0.28f * st.dermal_collagen_density_01;
  const float thick_scale = sex_thick * age_thick;

  auto& t = st.thickness_mm;
  t.eyelid_mm = 0.55f * thick_scale;
  t.forehead_mm = 1.85f * thick_scale;
  t.cheek_malar_mm = 1.95f * thick_scale;
  t.neck_mm = 1.40f * thick_scale;
  t.anterior_chest_mm = 2.15f * thick_scale;
  t.upper_back_mm = 4.10f * thick_scale;
  t.lower_back_mm = 3.80f * thick_scale;
  t.abdomen_mm = 2.25f * thick_scale;
  t.gluteal_mm = 2.85f * thick_scale;
  t.upper_arm_mm = 1.90f * thick_scale;
  t.forearm_mm = 1.55f * thick_scale;
  t.dorsal_hand_mm = 1.25f * thick_scale;
  t.palmar_hand_mm = 2.60f * (0.88f + 0.12f * sex_thick);
  t.anterior_thigh_mm = 2.10f * thick_scale;
  t.posterior_thigh_mm = 2.35f * thick_scale;
  t.calf_shin_mm = 1.80f * thick_scale;
  t.dorsal_foot_mm = 1.30f * thick_scale;
  t.plantar_sole_mm = 3.40f * (0.88f + 0.12f * sex_thick);

  st.mean_epidermis_um = clampf((is_male ? 88.0f : 80.0f) * (1.0f - 0.18f * age_frac), 52.0f, 115.0f);
  st.mean_dermis_mm =
      (t.anterior_chest_mm + t.upper_back_mm + t.abdomen_mm + t.gluteal_mm + t.upper_arm_mm + t.forearm_mm +
       t.anterior_thigh_mm + t.calf_shin_mm) /
      8.0f;

  // 3. Whole-Body Surface Area (Du Bois & Du Bois 1916) & Total Integument Mass
  const float est_bmi =
      (is_male ? 21.8f : 20.4f) + static_cast<float>((genome.metabolic.body_fat_fraction - (is_male ? 0.16 : 0.22)) * 28.0);
  const float height_m = height_cm * 0.01f;
  const float est_mass_kg = clampf(est_bmi * height_m * height_m, 40.0f, 165.0f);
  st.body_surface_area_m2 =
      0.007184f * std::pow(est_mass_kg, 0.425f) * std::pow(height_cm, 0.725f);
  // Tissue density ~1.10 g/cm^3 -> mass(kg) = BSA(m^2) * mean_thick(mm) * 1.10
  st.total_skin_mass_kg = clampf(st.body_surface_area_m2 * st.mean_dermis_mm * 1.10f, 2.2f, 7.2f);

  // 4. Sebum, Barrier TEWL & Cutaneous Vasomotor Perfusion
  const float hyd = clampf(static_cast<float>(genome.metabolic.hydration_fraction), 0.55f, 1.25f);
  st.sebum_production_01 = clampf((is_male ? 0.58f : 0.44f) * (1.0f - 0.55f * age_frac) * (0.75f + 0.25f * hyd),
                                  0.10f, 0.88f);
  st.transepidermal_water_loss_g_m2_h = clampf(6.0f + 4.2f * age_frac + 3.5f * (1.0f - clamp01(hyd)), 4.0f, 22.0f);

  const float exert = clamp01(in.exertion_01);
  const float heat_drive = clamp01((in.ambient_temp_c - 22.0f) / 16.0f);
  const float fever_drive = clamp01((static_cast<float>(genome.physiology.core_temperature_c) - 37.2f) / 2.8f);
  st.cutaneous_perfusion_ml_min =
      clampf(310.0f + 1350.0f * exert + 650.0f * heat_drive + 480.0f * fever_drive, 120.0f, 2800.0f);

  // 5. Clinical Chromophore Coupling (Anemia, Jaundice, Cyanosis, Erythema)
  float hb_g_dl = is_male ? 15.0f : 13.5f;
  float bili_mg_dl = 0.65f;
  float spo2_pct = 98.5f;
  float disease_flush = 0.0f;

  if (disease_opt != nullptr) {
    hb_g_dl = disease_opt->hemoglobin_g_dl;
    bili_mg_dl = disease_opt->bilirubin_mg_dl;
    // Hill O2-hemoglobin dissociation curve from arterial PaO2 (P50 ~ 27 mmHg, n = 2.7)
    const float pao2 = std::max(20.0f, disease_opt->pao2_mmhg);
    spo2_pct = clampf(100.0f / (1.0f + std::pow(27.0f / pao2, 2.7f)), 55.0f, 99.5f);
    if (disease_opt->crp_mg_l > 15.0f || disease_opt->sofa_score >= 2) {
      disease_flush = std::max(disease_flush, clamp01((disease_opt->crp_mg_l - 15.0f) / 160.0f));
    }
  }
  if (in.hemoglobin_override_g_dl > 0.0f) hb_g_dl = in.hemoglobin_override_g_dl;
  if (in.bilirubin_override_mg_dl >= 0.0f) bili_mg_dl = in.bilirubin_override_mg_dl;
  if (in.spo2_override_pct > 0.0f) spo2_pct = in.spo2_override_pct;

  // Clinical pallor when Hb < 11.5 g/dL; icterus (jaundice) when total bilirubin > 2.0 mg/dL;
  // central/peripheral cyanosis when SpO2 < 91% (rising steeply < 86%).
  const float hb_ref = is_male ? 14.8f : 13.2f;
  st.clinical_pallor_01 = clamp01((hb_ref - 1.5f - hb_g_dl) / 6.5f);
  st.clinical_jaundice_01 = clamp01((bili_mg_dl - 1.8f) / 8.5f);
  st.clinical_cyanosis_01 = clamp01((91.5f - spo2_pct) / 16.5f);
  st.clinical_erythema_01 = clamp01(0.45f * exert + 0.35f * heat_drive + 0.55f * std::max(fever_drive, disease_flush));

  // 6. Pack GPU Multi-Layer Skin Shader Uniforms (1:1 shared by native GLES 3.2 & WebGL2)
  const float mel =
      (in.melanin_override >= 0.0f) ? clampf(in.melanin_override, 0.014f, 0.46f)
                                    : st.genotype_pheno.effective_eumelanin_01;
  const float freck =
      (in.freckle_override >= 0.0f) ? clamp01(in.freckle_override) : st.genotype_pheno.freckle_density_01;
  const float hb_vis = clampf(
      st.genotype_pheno.dermal_hemoglobin_base_01 * clampf(hb_g_dl / hb_ref, 0.25f, 1.35f) *
          (1.0f + 0.55f * st.clinical_erythema_01),
      0.10f, 1.00f);
  const float sweat = clamp01(static_cast<float>(genome.physiology.sweat_rate_g_per_min) / 15.0f +
                              0.65f * exert + 0.40f * heat_drive);
  const float elastosis = clamp01(1.0f - st.dermal_elastin_recoil_01);

  st.shader.pigment = {mel, st.genotype_pheno.pheomelanin_01, hb_vis, st.clinical_jaundice_01};
  st.shader.surface = {freck, st.sebum_production_01, st.clinical_cyanosis_01, elastosis};
  st.shader.flags = {is_male ? 1.0f : 0.0f, sweat, st.clinical_erythema_01, 1.0f};

  return st;
}

}  // namespace bs::physiology
