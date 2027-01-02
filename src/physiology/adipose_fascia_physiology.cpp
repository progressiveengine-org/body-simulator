// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/adipose_fascia_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {
namespace {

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

}  // namespace

AdiposeFasciaState evaluate_adipose_fascia_physiology(
    const BodyGenome& genome,
    const AdiposeFasciaInput& in) noexcept {
  AdiposeFasciaState st{};
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_m = clampf(static_cast<float>(genome.height_m), 1.45f, 2.15f);
  const float h_ratio = h_m / (is_male ? 1.78f : 1.74f);

  // Multi-phase adult aging curves (all strictly 0.0f for age <= 23.0y to preserve 22y Hannah
  // and 23y canonical young-adult baselines, while resolving 85y -> 90y -> 95y nonagenarian physiology):
  const float age_u = clamp01((age - 23.0f) / 62.0f);
  const float age_late = smoothstep01(60.0f, 95.0f, age);
  const float postmeno_u = is_male ? 0.0f : smoothstep01(46.0f, 68.0f, age);
  const float andropause_u = is_male ? smoothstep01(45.0f, 88.0f, age) : 0.0f;

  const float smmi = clampf(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.2f, 14.5f);
  const float frame = clampf(static_cast<float>(genome.skeletal_frame_scale), 0.80f, 1.25f);
  const float col1 = clampf(static_cast<float>(genome.ecm.collagen_I_factor), 0.25f, 1.50f);
  const float col3 = clampf(static_cast<float>(genome.ecm.collagen_III_factor), 0.25f, 1.50f);
  const float fib1 = clampf(static_cast<float>(genome.ecm.fibrillin_1_factor), 0.25f, 1.50f);
  const float elastin = clampf(static_cast<float>(genome.ecm.elastin_factor), 0.25f, 1.40f);
  const float crosslink = clampf(static_cast<float>(genome.ecm.crosslink_factor), 0.40f, 1.80f);
  const float parity_count = clampf(static_cast<float>(genome.physiology.parity_count), 0.0f, 8.0f);

  // Resolve effective adult body fat fraction (defaulting sex-specifically when genome holds default 0.20)
  float bf = (in.body_fat_override >= 0.0f)
                 ? in.body_fat_override
                 : static_cast<float>(genome.metabolic.body_fat_fraction);
  if (in.body_fat_override < 0.0f && std::fabs(bf - 0.20f) < 1e-4f) {
    // Canonical sex-dimorphic young adult baselines (Gallagher 2000; Shen 2009):
    // F23 ~ 23%, M25 ~ 16%, gentle mid-life gain followed by late-life nonagenarian fat stabilization.
    bf = (is_male ? 0.16f : 0.23f) + (is_male ? 0.065f : 0.075f) * age_u -
         (is_male ? 0.012f : 0.018f) * age_late;
  }
  bf = clampf(bf, 0.04f, 0.58f);
  st.effective_body_fat_fraction = bf;

  const float visc_bias = clamp01(in.visceral_bias_01);
  const float liped = clamp01(in.lipedema_severity_01);
  const float hyd = clampf(
      in.fascial_hydration_01 * static_cast<float>(genome.metabolic.hydration_fraction), 0.35f, 1.20f);
  const float cup_sc = clampf(
      in.bra_cup_scale * static_cast<float>(genome.phenotype.breast_volume_scale), 0.45f, 2.00f);
  const float gyn_and_bias = clampf(static_cast<float>(genome.phenotype.gynoid_android_bias), -1.0f, 1.0f);
  const float ptosis_bias = clampf(static_cast<float>(genome.phenotype.breast_ptosis_bias), -0.50f, 1.50f);

  // 1. Lean Mass & DEXA/MRI Subcutaneous vs Visceral Fat Decomposition (Shen 2009; Lemieux 1993; Kuk 2009)
  const float smmi_ref = is_male ? 9.2f : 7.6f;
  const float lean_bmi = (is_male ? 18.8f : 16.0f) * (0.62f + 0.38f * (smmi / smmi_ref)) * frame;
  const float lean_mass_kg = lean_bmi * h_m * h_m;
  st.estimated_body_mass_kg = lean_mass_kg / std::max(0.35f, 1.0f - bf);
  st.total_fat_mass_kg = st.estimated_body_mass_kg * bf;

  // Essential structural fat (marrow, orbital, Bichat, Hoffa, plantar, CNS lipids): ~3% M / ~4.2% F of lean mass
  st.essential_structural_fat_kg = std::min(st.total_fat_mass_kg * 0.48f,
                                            lean_mass_kg * (is_male ? 0.030f : 0.042f));
  const float storage_fat_kg = std::max(0.2f, st.total_fat_mass_kg - st.essential_structural_fat_kg);

  // Sex- and age-coupled subcutaneous-to-visceral redistribution (Shen 2009; Karastergiou 2012; Lovejoy 2008):
  // Premenopausal female maintains low VAT/SAT (~0.12); estrogen withdrawal after 46y drives central
  // VAT shift (~0.24 at 70y -> ~0.34 at 90y as peripheral SAT preadipocytes undergo replicative exhaustion).
  // Male maintains higher android VAT/SAT (~0.24 at 25y -> ~0.46 at 90y).
  const float vat_base_sex_age = is_male
      ? (0.195f + 0.085f * age_u + 0.045f * andropause_u + 0.040f * age_late)
      : (0.105f + 0.025f * age_u + 0.095f * postmeno_u + 0.048f * age_late);
  const float vat_frac_of_storage = clampf(
      vat_base_sex_age + 0.14f * visc_bias + 0.12f * std::max(0.0f, bf - 0.28f) +
          0.03f * std::max(0.0f, gyn_and_bias),
      0.07f, 0.48f);
  st.visceral_fat_kg = storage_fat_kg * vat_frac_of_storage;
  st.subcutaneous_fat_kg = std::max(0.1f, storage_fat_kg - st.visceral_fat_kg);
  st.vat_to_sat_ratio = st.visceral_fat_kg / std::max(0.1f, st.subcutaneous_fat_kg);

  // 2. Superficial Fascia Compliance (Camper/Scarpa Retinacula Cutis) & Regional SAT Redistribution
  // Superficial fascia retinacula lose elastic recoil (elastin + fibrillin-1 + collagen-III) and
  // hyaluronan hydration with aging & menopause, increasing gravitational creep in dependent depots.
  const float sup_fascia_ecm = clampf(0.55f * elastin + 0.25f * col3 + 0.20f * fib1, 0.25f, 1.45f);
  const float sup_fascia_compliance_loss = clamp01(
      (0.28f * age_u + 0.14f * postmeno_u + 0.26f * age_late) / std::max(0.45f, sup_fascia_ecm) +
      0.10f * (1.0f - clamp01(hyd)));

  // Regional SAT thickness scaling (mm) anchored to MRI/ultrasound baselines (Storchle 2018; Gibney 2010):
  // Nonagenarian peripheral SAT lipoatrophy (Tchkonia et al. 2010) selectively thins limb & facial
  // malar subcutaneous depots above 60y while central abdominal/flank depots persist.
  const float ref_bf = is_male ? 0.16f : 0.23f;
  const float sat_scale = std::pow(clampf(bf / ref_bf, 0.22f, 2.80f), 0.88f) * std::pow(h_ratio, 0.35f);
  const float limb_sen_atrophy = 1.0f - 0.14f * age_late;
  const float glute_sen_atrophy = 1.0f - 0.11f * age_late;
  const float parity_abd_lax = 1.0f + 0.03f * std::min(parity_count, 4.0f);
  const float gynoid_shift =
      (is_male ? (1.0f - 0.12f * age_u) : (1.0f - 0.16f * postmeno_u)) *
      (1.0f - 0.22f * gyn_and_bias) * glute_sen_atrophy;
  const float android_shift =
      (1.0f + (is_male ? 0.28f : 0.24f) * age_u + 0.06f * postmeno_u + 0.04f * age_late +
       0.25f * visc_bias) *
      (1.0f + 0.22f * gyn_and_bias) * parity_abd_lax;
  const float liped_limb = 1.0f + 0.85f * liped;

  auto& s = st.sat_mm;
  // Facial malar & suborbital fat pads deflate substantially in 70-95y senescence (Rohrich & Pessa 2007)
  s.facial_malar_mm         = clampf((is_male ? 3.8f : 4.8f) * (0.72f + 0.28f * sat_scale) * (1.0f - 0.18f * age_u - 0.14f * age_late), 1.5f, 9.5f);
  s.submental_neck_mm       = clampf((is_male ? 3.6f : 4.2f) * sat_scale * (1.0f + 0.18f * age_u + 0.06f * sup_fascia_compliance_loss), 1.6f, 14.5f);
  s.anterior_chest_mm       = clampf((is_male ? 5.4f : 6.5f) * sat_scale * (1.0f - 0.08f * age_late), 1.8f, 22.0f);
  s.anterior_abdomen_mm     = clampf((is_male ? 11.2f : 15.5f) * sat_scale * android_shift, 2.8f, 52.0f);
  s.suprailiac_flank_mm     = clampf((is_male ? 10.6f : 13.8f) * sat_scale * android_shift, 2.6f, 46.0f);
  s.posterior_upper_back_mm = clampf((is_male ? 7.4f : 9.2f) * sat_scale * (1.0f - 0.05f * age_late), 2.2f, 30.0f);
  // Regional SAT baselines aligned to Storchle (2018, PMC6214952), Gibney (2010), & Shen (2009):
  // notably thin distal forearms (1.4 mm M / 2.1 mm F) and thick gluteal depots (13.5 mm M / 26.0 mm F).
  s.gluteal_mm              = clampf((is_male ? 13.5f : 26.0f) * sat_scale * gynoid_shift * (1.0f + 0.45f * liped), 3.6f, 64.0f);
  s.trochanteric_hip_mm     = clampf((is_male ? 9.8f : 21.0f) * sat_scale * gynoid_shift * liped_limb, 3.0f, 58.0f);
  s.anterior_thigh_mm       = clampf((is_male ? 7.6f : 14.5f) * sat_scale * gynoid_shift * limb_sen_atrophy * liped_limb, 2.2f, 44.0f);
  s.posterior_thigh_mm      = clampf((is_male ? 8.4f : 16.0f) * sat_scale * gynoid_shift * limb_sen_atrophy * liped_limb, 2.4f, 48.0f);
  s.posterior_triceps_mm    = clampf((is_male ? 6.4f : 11.5f) * sat_scale * limb_sen_atrophy * (1.0f + 0.35f * liped), 1.8f, 34.0f);
  s.forearm_mm              = clampf((is_male ? 1.4f : 2.1f) * (0.65f + 0.35f * sat_scale) * limb_sen_atrophy * (1.0f + 0.25f * liped), 0.8f, 9.5f);
  s.calf_mm                 = clampf((is_male ? 4.5f : 7.4f) * sat_scale * limb_sen_atrophy * (1.0f + 0.72f * liped), 1.6f, 28.0f);
  // Calcaneal heel fat pad thins & stiffens with advanced age (Hsu et al. 2005)
  s.plantar_heel_pad_mm     = clampf((is_male ? 18.2f : 17.5f) * (1.0f - 0.14f * age_u - 0.08f * age_late) * std::pow(h_ratio, 0.4f), 11.5f, 22.0f);

  // 3. Specialized Structural Fat Pads, Cooper-Ligament Elastin Relaxation & Mammary Morphometry
  //    (Cooper 1840; Gefen & Dilmoney 2007; Avsar 2010; Rinker et al. 2010)
  st.buccal_bichat_vol_cm3_side = clampf(
      (is_male ? 9.2f : 10.2f) * (1.0f - 0.16f * age_u - 0.12f * age_late) * std::pow(sat_scale, 0.20f),
      5.4f, 13.5f);

  // Cooper's suspensory ligaments combine elastin/fibrillin recoil with collagen-I/III tensile matrix.
  // Exact 0.95f for 22y Hannah (default ECM, nulliparous), decaying cleanly across mid-life,
  // postmenopausal estrogen loss, and nonagenarian elastolysis down to ~0.22-0.26 at 90y!
  const float cooper_ecm = clampf(0.62f * elastin + 0.22f * fib1 + 0.16f * col1, 0.22f, 1.45f);
  const float parity_cooper_creep = clamp01(parity_count * 0.065f);
  const float cooper_age_decay =
      0.36f * age_u + 0.14f * postmeno_u + 0.20f * age_late + 0.16f * parity_cooper_creep;
  st.cooper_ligament_elasticity_01 = clampf((0.95f - cooper_age_decay) * cooper_ecm, 0.16f, 1.0f);

  if (is_male) {
    st.mammary_vol_cm3_side = clampf(16.0f * (0.75f + 0.45f * sat_scale), 8.0f, 65.0f);
    st.mammary_fibroglandular_frac = 0.12f;
    st.mammary_ptosis_mm = 1.5f;
  } else {
    st.mammary_vol_cm3_side = clampf(
        335.0f * cup_sc * (0.68f + 0.32f * sat_scale) * (1.0f - 0.10f * postmeno_u - 0.08f * age_late),
        120.0f, 920.0f);
    // BIRADS dense young parenchyma (62% at 22-23y) -> postmenopausal & 90y fatty involution (~12-16%)
    st.mammary_fibroglandular_frac = clampf(
        0.62f - 0.34f * std::pow(age_u, 0.85f) - 0.11f * postmeno_u - 0.05f * age_late,
        0.12f, 0.72f);
    // Regnault gravitational ptosis: preserves exact youthful 22y Hannah (~5.9 mm) while adding
    // nonagenarian dermal-envelope + superficial-fascia creep for authentic 90y Grade III-IV ptosis (~40-44 mm).
    const float cup_load = std::pow(cup_sc, 0.55f);
    const float sen_envelope_creep_mm =
        (16.5f * age_late + 3.5f * sup_fascia_compliance_loss * age_late + 4.5f * parity_cooper_creep) * cup_load;
    st.mammary_ptosis_mm = clampf(
        4.5f + 26.0f * (1.0f - st.cooper_ligament_elasticity_01) * cup_load +
            sen_envelope_creep_mm + 14.0f * ptosis_bias,
        1.0f, 68.0f);
  }

  const float vat_scale = std::pow(clampf(st.visceral_fat_kg / 1.8f, 0.30f, 3.80f), 0.55f);
  st.perirenal_fat_mm = clampf(7.8f * vat_scale * (1.0f + 0.08f * age_late), 3.2f, 25.0f);
  st.omental_thickness_mm = clampf(8.5f * vat_scale * (1.0f + 0.06f * age_late), 3.5f, 31.0f);
  // Epicardial adipose tissue thickens distinctly with cardiac aging (Iacobellis 2009)
  st.epicardial_fat_mm = clampf((3.8f + 2.4f * age_u + 1.4f * age_late) * std::pow(vat_scale, 0.65f), 2.2f, 14.5f);
  st.hoffa_pad_vol_cm3_side = clampf((is_male ? 25.5f : 22.0f) * std::pow(h_ratio, 1.6f) * (1.0f - 0.06f * age_late), 13.0f, 34.0f);
  st.heel_shock_attenuation_pct = clampf(
      29.0f * (s.plantar_heel_pad_mm / 18.0f) * (0.86f + 0.14f * elastin) *
          (1.0f - 0.12f * sup_fascia_compliance_loss * age_late),
      14.0f, 35.0f);

  // 4. Deep & Superficial Fascia Biomechanics (Stecco 2011; Schleip 2012; Wilke 2019)
  // Collagen-I cross-linking & AGE glycation stiffen deep aponeurotic fascia from 64 MPa (22y)
  // to ~125 MPa (90y), while hyaluronan polymerization and superficial fascia elastin loss reduce
  // interfacial fascial glide from 0.96 (22y) to ~0.48-0.52 (90y).
  st.deep_fascia_thickness_mm = clampf(
      (is_male ? 1.52f : 1.38f) * (1.0f + 0.09f * age_u + 0.05f * age_late) * (0.88f + 0.12f * col1),
      0.9f, 2.3f);
  st.deep_fascia_stiffness_mpa = clampf(
      64.0f * (1.0f + 0.56f * age_u + 0.26f * age_late) * (0.78f + 0.22f * col1) * crosslink *
          (1.0f + 0.08f * (1.0f - clamp01(hyd))),
      32.0f, 185.0f);
  st.fascial_glide_index_01 = clampf(
      (0.96f - 0.24f * age_u - 0.08f * postmeno_u - 0.11f * age_late) *
          (0.86f + 0.14f * sup_fascia_ecm) * hyd,
      0.26f, 1.0f);

  // 5. Adipokine Endocrinology & Lipedema Disproportion Ratio
  // Postmenopausal estrogen drop mildly attenuates leptin-per-kg-SAT while sarcopenia & VAT drive HOMA-IR.
  const float sarcopenia_ir = clampf((smmi_ref - smmi) / smmi_ref, 0.0f, 0.55f);
  st.leptin_ng_ml = clampf(
      (is_male ? 0.42f : 1.05f) * (1.0f - 0.10f * postmeno_u) * st.subcutaneous_fat_kg * (1.0f + 0.15f * bf),
      1.5f, 85.0f);
  st.adiponectin_ug_ml = clampf(
      (is_male ? 9.8f : 13.2f) * std::exp(-0.18f * std::max(0.0f, st.visceral_fat_kg - 1.2f)),
      2.5f, 22.0f);
  st.homa_ir_index = clampf(
      0.95f + 0.46f * std::max(0.0f, st.visceral_fat_kg - 1.0f) +
          0.35f * age_u + 0.28f * age_late + 0.45f * sarcopenia_ir,
      0.65f, 8.5f);
  st.lipedema_limb_trunk_ratio = (s.anterior_thigh_mm / std::max(3.0f, s.anterior_abdomen_mm)) /
                                 (is_male ? 0.68f : 0.94f);
  return st;
}

}  // namespace bs::physiology
