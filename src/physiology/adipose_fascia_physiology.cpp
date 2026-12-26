// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/adipose_fascia_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

AdiposeFasciaState evaluate_adipose_fascia_physiology(
    const BodyGenome& genome,
    const AdiposeFasciaInput& in) noexcept {
  AdiposeFasciaState st{};
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_m = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15));
  const float h_ratio = h_m / (is_male ? 1.78f : 1.74f);
  const float age_u = std::clamp((age - 23.0f) / 62.0f, 0.0f, 1.0f);
  const float smmi = static_cast<float>(std::clamp(genome.metabolic.skeletal_muscle_mass_index, 4.2, 14.5));
  const float frame = static_cast<float>(std::clamp(genome.skeletal_frame_scale, 0.80, 1.25));
  const float elastin = static_cast<float>(std::clamp(genome.ecm.elastin_factor, 0.25, 1.40));
  const float crosslink = static_cast<float>(std::clamp(genome.ecm.crosslink_factor, 0.40, 1.80));

  // Resolve effective adult body fat fraction (defaulting sex-specifically when genome holds default 0.20)
  float bf = (in.body_fat_override >= 0.0f)
                 ? in.body_fat_override
                 : static_cast<float>(genome.metabolic.body_fat_fraction);
  if (in.body_fat_override < 0.0f && std::fabs(bf - 0.20f) < 1e-4f) {
    // Canonical sex-dimorphic young adult baselines (Gallagher 2000; Shen 2009): F23 ~ 23%, M25 ~ 16% + gentle age drift
    bf = (is_male ? 0.16f : 0.23f) + (is_male ? 0.065f : 0.075f) * age_u;
  }
  bf = std::clamp(bf, 0.04f, 0.58f);
  st.effective_body_fat_fraction = bf;

  const float visc_bias = std::clamp(in.visceral_bias_01, 0.0f, 1.0f);
  const float liped = std::clamp(in.lipedema_severity_01, 0.0f, 1.0f);
  const float hyd = std::clamp(in.fascial_hydration_01 * static_cast<float>(genome.metabolic.hydration_fraction), 0.35f, 1.20f);
  const float cup_sc = std::clamp(in.bra_cup_scale * static_cast<float>(genome.phenotype.breast_volume_scale), 0.45f, 2.00f);
  const float gyn_and_bias = std::clamp(static_cast<float>(genome.phenotype.gynoid_android_bias), -1.0f, 1.0f);
  const float ptosis_bias = std::clamp(static_cast<float>(genome.phenotype.breast_ptosis_bias), -0.50f, 1.50f);

  // 1. Lean mass & DEXA/MRI fat mass decomposition (Shen et al. 2009; Lemieux 1993)
  const float lean_bmi = (is_male ? 18.8f : 16.0f) * (0.62f + 0.38f * (smmi / (is_male ? 9.2f : 7.6f))) * frame;
  const float lean_mass_kg = lean_bmi * h_m * h_m;
  st.estimated_body_mass_kg = lean_mass_kg / std::max(0.35f, 1.0f - bf);
  st.total_fat_mass_kg = st.estimated_body_mass_kg * bf;

  // Essential structural fat (marrow, orbital, Bichat, Hoffa, plantar, CNS lipids): ~3% M / ~5% F of lean mass
  st.essential_structural_fat_kg = std::min(st.total_fat_mass_kg * 0.48f,
                                            lean_mass_kg * (is_male ? 0.030f : 0.042f));
  const float storage_fat_kg = std::max(0.2f, st.total_fat_mass_kg - st.essential_structural_fat_kg);

  // Sexual dimorphism & postmenopausal visceral shift (Shen et al. 2009; Karastergiou 2012):
  // Young female: low VAT/SAT (~0.12); postmenopausal female rises smoothly after age 50 (~0.24 at 85y).
  // Male: android higher VAT/SAT (~0.24 at 25y -> ~0.39 at 85y).
  const float postmeno_u = is_male ? 0.0f : std::clamp((age - 48.0f) / 28.0f, 0.0f, 1.0f);
  const float vat_frac_of_storage = std::clamp(
      (is_male ? (0.195f + 0.115f * age_u) : (0.105f + 0.085f * postmeno_u + 0.025f * age_u)) +
          0.14f * visc_bias + 0.12f * std::max(0.0f, bf - 0.28f),
      0.07f, 0.44f);
  st.visceral_fat_kg = storage_fat_kg * vat_frac_of_storage;
  st.subcutaneous_fat_kg = std::max(0.1f, storage_fat_kg - st.visceral_fat_kg);
  st.vat_to_sat_ratio = st.visceral_fat_kg / std::max(0.1f, st.subcutaneous_fat_kg);

  // 2. Regional SAT thickness scaling (mm) anchored to MRI/ultrasound baselines
  const float ref_bf = is_male ? 0.16f : 0.23f;
  const float sat_scale = std::pow(std::clamp(bf / ref_bf, 0.22f, 2.80f), 0.88f) * std::pow(h_ratio, 0.35f);
  const float gynoid_shift = (is_male ? (1.0f - 0.12f * age_u) : (1.0f - 0.16f * postmeno_u)) * (1.0f - 0.22f * gyn_and_bias);
  const float android_shift = (1.0f + (is_male ? 0.28f : 0.24f) * age_u + 0.25f * visc_bias) * (1.0f + 0.22f * gyn_and_bias);
  const float liped_limb = 1.0f + 0.85f * liped;

  auto& s = st.sat_mm;
  // Facial malar fat loses slight volume with adult senescence (Rohrich & Pessa 2007)
  s.facial_malar_mm         = std::clamp((is_male ? 3.8f : 4.8f) * (0.72f + 0.28f * sat_scale) * (1.0f - 0.18f * age_u), 1.8f, 9.5f);
  s.submental_neck_mm       = std::clamp((is_male ? 3.6f : 4.2f) * sat_scale * (1.0f + 0.18f * age_u), 1.6f, 14.0f);
  s.anterior_chest_mm       = std::clamp((is_male ? 5.4f : 6.5f) * sat_scale, 2.0f, 22.0f);
  s.anterior_abdomen_mm     = std::clamp((is_male ? 11.2f : 15.5f) * sat_scale * android_shift, 2.8f, 52.0f);
  s.suprailiac_flank_mm     = std::clamp((is_male ? 10.6f : 13.8f) * sat_scale * android_shift, 2.6f, 46.0f);
  s.posterior_upper_back_mm = std::clamp((is_male ? 7.4f : 9.2f) * sat_scale, 2.4f, 30.0f);
  // Regional SAT baselines aligned to Storchle (2018, PMC6214952), Gibney (2010), & Shen (2009):
  // notably thin distal forearms (1.4 mm M / 2.1 mm F) and thick gluteal depots (13.5 mm M / 26.0 mm F).
  s.gluteal_mm              = std::clamp((is_male ? 13.5f : 26.0f) * sat_scale * gynoid_shift * (1.0f + 0.45f * liped), 4.0f, 64.0f);
  s.trochanteric_hip_mm     = std::clamp((is_male ? 9.8f : 21.0f) * sat_scale * gynoid_shift * liped_limb, 3.2f, 58.0f);
  s.anterior_thigh_mm       = std::clamp((is_male ? 7.6f : 14.5f) * sat_scale * gynoid_shift * liped_limb, 2.5f, 44.0f);
  s.posterior_thigh_mm      = std::clamp((is_male ? 8.4f : 16.0f) * sat_scale * gynoid_shift * liped_limb, 2.8f, 48.0f);
  s.posterior_triceps_mm    = std::clamp((is_male ? 6.4f : 11.5f) * sat_scale * (1.0f + 0.35f * liped), 2.0f, 34.0f);
  s.forearm_mm              = std::clamp((is_male ? 1.4f : 2.1f) * (0.65f + 0.35f * sat_scale) * (1.0f + 0.25f * liped), 0.9f, 9.5f);
  s.calf_mm                 = std::clamp((is_male ? 4.5f : 7.4f) * sat_scale * (1.0f + 0.72f * liped), 1.8f, 28.0f);
  s.plantar_heel_pad_mm     = std::clamp((is_male ? 18.2f : 17.5f) * (1.0f - 0.14f * age_u) * std::pow(h_ratio, 0.4f), 12.5f, 22.0f);

  // 3. Specialized structural fat pads & mammary morphometry (Cooper 1840; Gefen 2007; Avsar 2010)
  st.buccal_bichat_vol_cm3_side = std::clamp((is_male ? 9.2f : 10.2f) * (1.0f - 0.16f * age_u) * std::pow(sat_scale, 0.20f), 6.2f, 13.5f);
  st.cooper_ligament_elasticity_01 = std::clamp((0.95f - 0.46f * age_u) * elastin, 0.24f, 1.0f);
  if (is_male) {
    st.mammary_vol_cm3_side = std::clamp(16.0f * (0.75f + 0.45f * sat_scale), 8.0f, 65.0f);
    st.mammary_fibroglandular_frac = 0.12f;
    st.mammary_ptosis_mm = 1.5f;
  } else {
    st.mammary_vol_cm3_side = std::clamp(335.0f * cup_sc * (0.68f + 0.32f * sat_scale) * (1.0f - 0.10f * postmeno_u), 140.0f, 920.0f);
    // BIRADS dense young parenchyma (~62% at 23y) -> fatty replacement (~20% at 85y)
    st.mammary_fibroglandular_frac = std::clamp(0.62f - 0.42f * std::pow(age_u, 0.85f), 0.16f, 0.72f);
    st.mammary_ptosis_mm = std::clamp(4.5f + 26.0f * (1.0f - st.cooper_ligament_elasticity_01) * std::pow(cup_sc, 0.55f) + 14.0f * ptosis_bias, 1.0f, 54.0f);
  }
  const float vat_scale = std::pow(std::clamp(st.visceral_fat_kg / 1.8f, 0.30f, 3.80f), 0.55f);
  st.perirenal_fat_mm = std::clamp(7.8f * vat_scale, 3.2f, 24.0f);
  st.omental_thickness_mm = std::clamp(8.5f * vat_scale, 3.5f, 30.0f);
  st.epicardial_fat_mm = std::clamp((3.8f + 2.4f * age_u) * std::pow(vat_scale, 0.65f), 2.2f, 13.5f);
  st.hoffa_pad_vol_cm3_side = std::clamp((is_male ? 25.5f : 22.0f) * std::pow(h_ratio, 1.6f), 14.0f, 34.0f);
  st.heel_shock_attenuation_pct = std::clamp(29.0f * (s.plantar_heel_pad_mm / 18.0f) * (0.86f + 0.14f * elastin), 16.0f, 35.0f);

  // 4. Deep fascia biomechanics (Stecco 2011; Schleip 2012)
  st.deep_fascia_thickness_mm = std::clamp((is_male ? 1.52f : 1.38f) * (1.0f + 0.10f * age_u), 0.9f, 2.2f);
  st.deep_fascia_stiffness_mpa = std::clamp(64.0f * (1.0f + 0.62f * age_u) * crosslink, 32.0f, 165.0f);
  st.fascial_glide_index_01 = std::clamp((0.96f - 0.28f * age_u) * hyd, 0.35f, 1.0f);

  // 5. Adipokine endocrinology & lipedema ratio
  st.leptin_ng_ml = std::clamp((is_male ? 0.42f : 1.05f) * st.subcutaneous_fat_kg * (1.0f + 0.15f * bf), 1.5f, 85.0f);
  st.adiponectin_ug_ml = std::clamp((is_male ? 9.8f : 13.2f) * std::exp(-0.18f * std::max(0.0f, st.visceral_fat_kg - 1.2f)), 2.5f, 22.0f);
  st.homa_ir_index = std::clamp(0.95f + 0.46f * std::max(0.0f, st.visceral_fat_kg - 1.0f) + 0.35f * age_u, 0.65f, 8.5f);
  st.lipedema_limb_trunk_ratio = (s.anterior_thigh_mm / std::max(3.0f, s.anterior_abdomen_mm)) /
                                 (is_male ? 0.68f : 0.94f);
  return st;
}

}  // namespace bs::physiology
