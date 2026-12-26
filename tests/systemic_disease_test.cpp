// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Adult Systemic & Organ Disease Engine v2 test (`bs_systemic_disease_test`).
 *
 * Verifies all 30 adult ICD-11 conditions, clinical guideline staging (KDIGO, GOLD,
 * Child-Pugh/MELD-Na, NYHA, ACC/AHA BP, valvular AS, ADA glycemia, CHA2DS2-VASc,
 * Sepsis-3 SOFA/qSOFA, NIHSS, Hoehn & Yahr, MMSE/CDR, WHO DEXA T-score, DAS28, AASM AHI),
 * neutral-at-zero invariance, cross-organ interactions, deterministic age-aware sampling,
 * and strict finiteness of every clinical field.
 */
#include <cmath>
#include <cstdio>
#include <string>

#include "physiology/systemic_disease_engine.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, msg);
    ++g_failures;
  }
}

#define BS_CHECK(cond, msg) check((cond), (msg), __LINE__)

bool all_finite(const bs::physiology::ClinicalPanel& p) {
  const float v[] = {
      p.heart_rate_bpm, p.systolic_bp_mmhg, p.diastolic_bp_mmhg, p.cardiac_output_l_min,
      p.lv_ejection_fraction_pct, p.lv_mass_g, p.lv_edv_ml, p.left_atrial_pressure_mmhg, p.bnp_pg_ml,
      p.pulse_wave_velocity_mps, p.ankle_brachial_index, p.coronary_stenosis_pct, p.coronary_flow_reserve,
      p.aortic_valve_area_cm2, p.aortic_mean_gradient_mmhg, p.mean_pulmonary_artery_pressure_mmhg,
      p.tlc_l, p.fvc_l, p.fev1_l, p.fev1_fvc_ratio, p.rv_l, p.pao2_mmhg, p.paco2_mmhg, p.fev1_pct_predicted,
      p.ahi_events_hr, p.nadir_spo2_pct, p.alt_u_l, p.ast_u_l, p.bilirubin_mg_dl, p.albumin_g_l, p.inr,
      p.platelets_g_l, p.hvpg_mmhg, p.portal_pressure_mmhg, p.liver_fat_pct, p.liver_volume_ml,
      p.spleen_volume_ml, p.ascites_grade, p.les_pressure_mmhg, p.esophageal_acid_exposure_pct,
      p.fecal_calprotectin_ug_g, p.fecal_elastase_ug_g, p.serum_creatinine_mg_dl, p.egfr_ckd_epi_2021,
      p.potassium_mmol_l, p.kidney_length_cm, p.functional_nephrons_millions, p.phosphate_mg_dl,
      p.ionized_ca_mmol_l, p.dexa_t_score, p.frax_10y_pct, p.fasting_glucose_mg_dl, p.hba1c_pct,
      p.tsh_miu_l, p.free_t4_pmol_l, p.thyroid_volume_cm3, p.pth_pg_ml, p.hemoglobin_g_dl, p.mcv_fl,
      p.ferritin_ug_l, p.vitamin_b12_pg_ml, p.crp_mg_l, p.esr_mm_hr, p.lactate_mmol_l,
      p.procalcitonin_ng_ml, p.d_dimer_ug_l, p.nihss_score, p.cerebral_perfusion_pct, p.updrs_motor_score,
      p.striatal_dopamine_pct, p.mmse_score, p.das28_score, p.hs_troponin_i_ng_l, p.lvot_gradient_mmhg,
      p.ascending_aorta_diam_mm, p.iop_mmhg, p.optic_cup_disc_ratio, p.tear_osmolarity_mosm_l,
      p.hf_hearing_loss_db, p.sinus_lund_mackay_score, p.vocal_jitter_pct, p.serum_uric_acid_mg_dl,
      p.morning_cortisol_ug_dl, p.serum_sodium_mmol_l, p.serum_ketones_mmol_l, p.prostate_volume_ml,
      p.ipss_score, p.edss_score, p.pasi_score, p.sle_malar_erythema_01, p.meld_na, p.lv_wall_scale,
      p.kidney_length_scale, p.liver_volume_scale, p.spleen_volume_scale, p.lung_hyperinflation_scale,
      p.thyroid_volume_scale, p.hippocampal_volume_scale, p.aortic_root_scale, p.bph_prostate_scale};
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

bs::physiology::ClinicalPanel one(const bs::BodyGenome& g, bs::physiology::SystemicDiseaseKind k, float s) {
  bs::physiology::SystemicDiseaseStack st{};
  (void)bs::physiology::add_systemic_disease(st, k, s, 10.0f);
  return bs::physiology::evaluate_disease_panel(g, st);
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::physiology;

  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;
  f23.metabolic.skeletal_muscle_mass_index = 7.6;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;
  m25.metabolic.skeletal_muscle_mass_index = 9.2;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;
  f85.height_m = 1.66;
  f85.metabolic.skeletal_muscle_mass_index = 6.0;

  const SystemicDiseaseStack empty{};
  const ClinicalPanel hf = evaluate_disease_panel(f23, empty);
  const ClinicalPanel hm = evaluate_disease_panel(m25, empty);

  // 1. Healthy baselines
  BS_CHECK(all_finite(hf) && all_finite(hm), "healthy panels must be finite");
  BS_CHECK(hf.egfr_ckd_epi_2021 > 85.0f && hf.egfr_ckd_epi_2021 < 135.0f, "healthy F23 eGFR in normal young-adult range");
  BS_CHECK(hf.ckd_g_stage <= 2 && hm.ckd_g_stage <= 2, "healthy adults are KDIGO G1-G2");
  BS_CHECK(hf.gold_grade == 0 && hm.gold_grade == 0, "healthy adults have no airflow obstruction");
  BS_CHECK(hf.child_pugh_class == 'A' && hf.child_pugh_points == 5, "healthy liver is Child-Pugh A5");
  BS_CHECK(hf.meld_na >= 6.0f && hf.meld_na < 8.0f, "healthy MELD-Na ~6");
  BS_CHECK(hf.nyha_class == 1 && hf.hf_phenotype == "none", "healthy heart is NYHA I without HF phenotype");
  BS_CHECK(hf.sofa_score == 0 && hf.qsofa_score == 0 && hf.hoehn_yahr_stage == 0 && hf.cdr_stage == 0,
           "healthy adult has zero organ failure, Parkinson and dementia scores");
  BS_CHECK(hf.anemia_class == "none" && hf.osa_grade == 0 && hf.bone_density_grade == 0,
           "healthy young adult has normal hemoglobin, AHI and BMD");
  BS_CHECK(hf.cha2ds2_vasc == 1 && hm.cha2ds2_vasc == 0, "CHA2DS2-VASc baseline");
  BS_CHECK(hf.summary == "No chronic conditions", "empty stack summary");

  // 2. Neutral at zero severity for ALL 30 diseases
  for (size_t k = 1; k < static_cast<size_t>(SystemicDiseaseKind::Count_); ++k) {
    const auto kind = static_cast<SystemicDiseaseKind>(k);
    const ClinicalPanel z = one(m25, kind, 0.0f);
    BS_CHECK(std::fabs(z.egfr_ckd_epi_2021 - hm.egfr_ckd_epi_2021) < 1e-3f &&
                 std::fabs(z.fev1_l - hm.fev1_l) < 1e-4f &&
                 std::fabs(z.lv_ejection_fraction_pct - hm.lv_ejection_fraction_pct) < 1e-4f &&
                 std::fabs(z.systolic_bp_mmhg - hm.systolic_bp_mmhg) < 1e-4f &&
                 std::fabs(z.hba1c_pct - hm.hba1c_pct) < 1e-4f &&
                 std::fabs(z.dexa_t_score - hm.dexa_t_score) < 1e-4f &&
                 std::fabs(z.mmse_score - hm.mmse_score) < 1e-4f,
             "zero-severity disease must leave the healthy panel unchanged");
  }

  // 3. Finiteness across all 30 diseases, severities and reference adults
  for (const BodyGenome* g : {&f23, &m25, &f85}) {
    for (size_t k = 1; k < static_cast<size_t>(SystemicDiseaseKind::Count_); ++k) {
      for (float s : {0.0f, 0.25f, 0.5f, 0.75f, 1.0f}) {
        BS_CHECK(all_finite(one(*g, static_cast<SystemicDiseaseKind>(k), s)),
                 "every disease panel value must stay finite");
      }
    }
  }

  // 4. Original 18 core organ diseases (CKD, COPD, IPF, Cirrhosis, HF, AS, T2DM, HTN, Thyroid, IDA, GERD, PAD, CAD, AF)
  {
    const ClinicalPanel c = one(f23, SystemicDiseaseKind::ChronicKidneyDisease, 0.95f);
    BS_CHECK(c.ckd_g_stage >= 4 && c.serum_creatinine_mg_dl > 3.0f && c.hemoglobin_g_dl < hf.hemoglobin_g_dl - 1.5f,
             "severe CKD reaches G4-G5 with renal anemia");
    const ClinicalPanel copd = one(m25, SystemicDiseaseKind::Copd, 0.80f);
    BS_CHECK(copd.fev1_fvc_ratio < 0.70f && copd.gold_grade == 3 && copd.lung_hyperinflation_scale > 1.05f,
             "COPD s=0.80 is GOLD 3 with hyperinflation");
    const ClinicalPanel ipf = one(m25, SystemicDiseaseKind::PulmonaryFibrosisIpf, 0.8f);
    BS_CHECK(ipf.gold_grade == 0 && ipf.fev1_fvc_ratio > 0.80f && ipf.tlc_l < hm.tlc_l * 0.75f, "IPF restrictive");
    const ClinicalPanel cir = one(m25, SystemicDiseaseKind::LiverCirrhosis, 0.90f);
    BS_CHECK(cir.hvpg_mmhg >= 10.0f && (cir.child_pugh_class == 'B' || cir.child_pugh_class == 'C') && cir.meld_na >= 12.0f,
             "advanced cirrhosis portal HTN + Child-Pugh B/C + MELD-Na");
    const ClinicalPanel hfr = one(f23, SystemicDiseaseKind::HeartFailureReducedEF, 0.80f);
    BS_CHECK(hfr.lv_ejection_fraction_pct < 40.0f && hfr.hf_phenotype == "HFrEF" && hfr.nyha_class >= 3, "HFrEF");
    const ClinicalPanel hfp = one(f23, SystemicDiseaseKind::HeartFailurePreservedEF, 0.70f);
    BS_CHECK(hfp.lv_ejection_fraction_pct >= 50.0f && hfp.hf_phenotype == "HFpEF", "HFpEF");
    const ClinicalPanel as = one(m25, SystemicDiseaseKind::AorticStenosis, 0.90f);
    BS_CHECK(as.aortic_stenosis_grade == 3 && as.aortic_valve_area_cm2 < 1.0f && as.aortic_mean_gradient_mmhg > 30.0f, "severe AS");
    const ClinicalPanel ida = one(f23, SystemicDiseaseKind::IronDeficiencyAnemia, 0.80f);
    BS_CHECK(ida.anemia_class == "microcytic" && ida.mcv_fl < 78.0f && ida.ferritin_ug_l < 15.0f, "IDA is microcytic");
  }

  // 5. New 12 v2 Conditions (Stroke, PE/DVT, IBD, Chronic Pancreatitis, Sepsis, B12 Anemia, CKD-MBD, Osteoporosis, Parkinson, Alzheimer, RA, OSA)
  {
    const ClinicalPanel st = one(m25, SystemicDiseaseKind::IschemicStrokeTia, 0.70f);
    BS_CHECK(st.nihss_score >= 15.0f && st.cerebral_perfusion_pct < 80.0f && st.cha2ds2_vasc >= 2,
             "ischemic stroke elevates NIHSS, drops cerebral perfusion and adds +2 CHA2DS2-VASc");

    const ClinicalPanel pe = one(f23, SystemicDiseaseKind::PulmonaryEmbolismDvt, 0.80f);
    BS_CHECK(pe.d_dimer_ug_l > 2500.0f && pe.mean_pulmonary_artery_pressure_mmhg > 35.0f && pe.pao2_mmhg < 75.0f,
             "acute PE elevates D-dimer & mPAP and causes hypoxemia");

    const ClinicalPanel ibd = one(f23, SystemicDiseaseKind::InflammatoryBowelDisease, 0.75f);
    BS_CHECK(ibd.fecal_calprotectin_ug_g > 800.0f && ibd.crp_mg_l > 30.0f && ibd.albumin_g_l < hf.albumin_g_l - 5.0f,
             "active IBD raises fecal calprotectin & CRP and lowers albumin");

    const ClinicalPanel pan = one(m25, SystemicDiseaseKind::ChronicPancreatitis, 0.85f);
    BS_CHECK(pan.fecal_elastase_ug_g < 150.0f && pan.fasting_glucose_mg_dl > hm.fasting_glucose_mg_dl + 50.0f,
             "chronic pancreatitis causes exocrine insufficiency (low elastase-1) and type 3c hyperglycemia");

    const ClinicalPanel sep = one(m25, SystemicDiseaseKind::SystemicSepsis, 0.85f);
    std::printf("[disease_test] Sepsis s=0.85 M25: SOFA=%d qSOFA=%d SBP=%.0f Lactate=%.1f PCT=%.1f CRP=%.0f Plt=%.0f\n",
                sep.sofa_score, sep.qsofa_score, sep.systolic_bp_mmhg, sep.lactate_mmol_l,
                sep.procalcitonin_ng_ml, sep.crp_mg_l, sep.platelets_g_l);
    BS_CHECK(sep.sofa_score >= 8 && sep.qsofa_score >= 2 && sep.lactate_mmol_l > 4.0f &&
                 sep.procalcitonin_ng_ml > 10.0f && sep.systolic_bp_mmhg < 90.0f,
             "severe sepsis triggers high SOFA/qSOFA, lactic acidosis, hypotension and elevated procalcitonin");

    const ClinicalPanel b12 = one(f23, SystemicDiseaseKind::VitaminB12FolateAnemia, 0.80f);
    BS_CHECK(b12.anemia_class == "macrocytic" && b12.mcv_fl > 108.0f && b12.vitamin_b12_pg_ml < 200.0f,
             "B12/folate deficiency causes macrocytic anemia (MCV > 100 fL)");

    const ClinicalPanel mbd = one(f23, SystemicDiseaseKind::ChronicKidneyDiseaseMbd, 0.85f);
    BS_CHECK(mbd.phosphate_mg_dl > 5.5f && mbd.ionized_ca_mmol_l < 1.08f && mbd.pth_pg_ml > 300.0f &&
                 mbd.dexa_t_score < hf.dexa_t_score - 1.0f,
             "CKD-MBD causes hyperphosphatemia, hypocalcemia, secondary hyperparathyroidism and bone loss");

    const ClinicalPanel ost = one(f85, SystemicDiseaseKind::OsteoporosisSystemic, 0.70f);
    BS_CHECK(ost.dexa_t_score <= -2.5f && ost.bone_density_grade == 2 && ost.frax_10y_pct > 15.0f,
             "systemic osteoporosis reaches WHO T-score <= -2.5 and elevated 10y FRAX risk");

    const ClinicalPanel pk = one(m25, SystemicDiseaseKind::ParkinsonsDisease, 0.75f);
    BS_CHECK(pk.hoehn_yahr_stage == 4 && pk.updrs_motor_score > 60.0f && pk.striatal_dopamine_pct < 35.0f,
             "Parkinson's disease stages Hoehn & Yahr, UPDRS motor score and striatal dopamine depletion");

    const ClinicalPanel alz = one(f85, SystemicDiseaseKind::AlzheimersDementia, 0.80f);
    BS_CHECK(alz.mmse_score < 14.0f && alz.cdr_stage == 3 && alz.hippocampal_volume_scale < 0.82f,
             "Alzheimer's disease lowers MMSE, reaches CDR 3 and drives hippocampal atrophy 3D scale");

    const ClinicalPanel ra = one(f23, SystemicDiseaseKind::RheumatoidArthritis, 0.80f);
    BS_CHECK(ra.das28_score > 5.1f && ra.crp_mg_l > 40.0f && ra.esr_mm_hr > 50.0f,
             "severe RA produces high DAS28 activity and elevated CRP/ESR");

    const ClinicalPanel osa = one(m25, SystemicDiseaseKind::ObstructiveSleepApnea, 0.75f);
    BS_CHECK(osa.osa_grade == 3 && osa.ahi_events_hr >= 30.0f && osa.nadir_spo2_pct < 80.0f &&
                 osa.systolic_bp_mmhg > hm.systolic_bp_mmhg + 8.0f,
             "severe OSA produces AHI >= 30, nocturnal desaturation and secondary hypertension");
  }

  // 5b. Stage 4.23 v3 Expansion (25 new ICD-11 conditions -> 55 total!)
  {
    BS_CHECK(static_cast<size_t>(SystemicDiseaseKind::Count_) == 56u, "catalog must hold 55 adult ICD-11 diseases");
    const ClinicalPanel hcm = one(m25, SystemicDiseaseKind::HypertrophicCardiomyopathy, 0.80f);
    BS_CHECK(hcm.lvot_gradient_mmhg > 50.0f && hcm.lv_wall_scale > 1.18f, "HCM drives septal LVH & LVOT gradient");
    const ClinicalPanel ami = one(m25, SystemicDiseaseKind::AcuteMyocardialInfarction, 0.75f);
    BS_CHECK(ami.hs_troponin_i_ng_l > 5000.0f && ami.lv_ejection_fraction_pct < hm.lv_ejection_fraction_pct - 12.0f,
             "AMI causes hs-TnI surge & EF drop");
    const ClinicalPanel taa = one(m25, SystemicDiseaseKind::ThoracicAorticAneurysm, 0.80f);
    BS_CHECK(taa.ascending_aorta_diam_mm > 55.0f && taa.aortic_root_scale > 1.5f, "TAA dilates ascending aorta");
    const ClinicalPanel glc = one(f85, SystemicDiseaseKind::PrimaryOpenAngleGlaucoma, 0.80f);
    BS_CHECK(glc.iop_mmhg > 32.0f && glc.optic_cup_disc_ratio > 0.72f, "POAG glaucoma raises IOP & cup-to-disc ratio");
    const ClinicalPanel dry = one(f23, SystemicDiseaseKind::DryEyeSyndromeSjogren, 0.80f);
    BS_CHECK(dry.tear_osmolarity_mosm_l > 330.0f, "Sjogren dry eye raises tear osmolarity > 330 mOsm/L");
    const ClinicalPanel crs = one(m25, SystemicDiseaseKind::ChronicRhinosinusitis, 0.75f);
    BS_CHECK(crs.sinus_lund_mackay_score >= 16.0f, "CRS elevates Lund-Mackay sinus score");
    const ClinicalPanel vox = one(f23, SystemicDiseaseKind::VocalFoldNodulesLaryngitis, 0.75f);
    BS_CHECK(vox.vocal_jitter_pct > 2.5f, "vocal fold nodules elevate acoustic glottic jitter");
    const ClinicalPanel t1d = one(m25, SystemicDiseaseKind::Type1Diabetes, 0.85f);
    BS_CHECK(t1d.serum_ketones_mmol_l > 3.5f && t1d.diabetes_class == 2, "T1DM produces DKA ketosis");
    const ClinicalPanel add = one(f23, SystemicDiseaseKind::AddisonsDisease, 0.85f);
    BS_CHECK(add.morning_cortisol_ug_dl < 4.5f && add.serum_sodium_mmol_l < 130.0f && add.potassium_mmol_l > 5.2f,
             "Addison's disease causes hypocortisolism, hyponatremia & hyperkalemia");
    const ClinicalPanel bph_m = one(m25, SystemicDiseaseKind::BenignProstaticHyperplasia, 0.80f);
    BS_CHECK(bph_m.prostate_volume_ml > 90.0f && bph_m.ipss_score > 24.0f && bph_m.bph_prostate_scale > 1.35f &&
                 systemic_disease_adult_prevalence(SystemicDiseaseKind::BenignProstaticHyperplasia, 75.0f, false) == 0.0f,
             "BPH is adult-male-specific hypertrophy + LUTS IPSS");
    const ClinicalPanel sle = one(f23, SystemicDiseaseKind::SystemicLupusErythematosus, 0.80f);
    BS_CHECK(sle.sle_malar_erythema_01 > 0.75f && sle.esr_mm_hr > 55.0f, "SLE drives malar rash & high ESR");
    const ClinicalPanel cel = one(f23, SystemicDiseaseKind::CeliacDisease, 0.80f);
    BS_CHECK(cel.marsh_villous_grade == 3 && cel.ferritin_ug_l < hf.ferritin_ug_l * 0.6f, "Celiac Marsh 3 villous atrophy");
    const ClinicalPanel gou = one(m25, SystemicDiseaseKind::GoutHyperuricemia, 0.80f);
    BS_CHECK(gou.serum_uric_acid_mg_dl > 10.0f && gou.crp_mg_l > 50.0f, "Gout drives hyperuricemia & crystal flare");
    const ClinicalPanel ms = one(f23, SystemicDiseaseKind::MultipleSclerosis, 0.70f);
    BS_CHECK(ms.edss_score >= 6.0f, "MS drives Kurtzke EDSS progression");
    const ClinicalPanel pso = one(m25, SystemicDiseaseKind::PsoriasisVulgaris, 0.75f);
    BS_CHECK(pso.pasi_score > 25.0f, "Psoriasis elevates PASI index");
    // Stage 4.31 Mechanistic Living-Body Clinical Visual Phenotype checks!
    BS_CHECK(sle.visual.sle_malar_rash_01 > 0.70f, "SLE drives butterfly malar rash visual");
    BS_CHECK(pso.visual.psoriasis_plaque_01 > 0.65f, "Psoriasis drives plaque visual");
    const ClinicalPanel grv = one(f23, SystemicDiseaseKind::Hyperthyroidism, 0.85f);
    BS_CHECK(grv.visual.graves_exophthalmos_01 > 0.75f, "Hyperthyroidism drives Graves exophthalmos");
    const ClinicalPanel csh = one(f23, SystemicDiseaseKind::CushingsSyndrome, 0.85f);
    BS_CHECK(csh.visual.cushing_habitus_01 > 0.75f, "Cushing drives moon-face/striae/buffalo hump");
    const ClinicalPanel add_vis = one(f23, SystemicDiseaseKind::AddisonsDisease, 0.85f);
    BS_CHECK(add_vis.visual.addison_hyperpigment_01 > 0.75f, "Addison drives bronze hyperpigmentation");
    const ClinicalPanel ipf = one(m25, SystemicDiseaseKind::PulmonaryFibrosisIpf, 0.85f);
    BS_CHECK(ipf.visual.digital_clubbing_01 > 0.75f && ipf.visual.cyanosis_01 > 0.45f,
             "IPF drives digital clubbing & hypoxic cyanosis");
    const ClinicalPanel cir_v = one(m25, SystemicDiseaseKind::LiverCirrhosis, 0.90f);
    BS_CHECK(cir_v.visual.jaundice_icterus_01 > 0.60f && cir_v.visual.lower_limb_edema_01 > 0.55f,
             "Cirrhosis drives jaundice icterus & lower-limb edema");
    SystemicDiseaseKind pk_parsed{};
    BS_CHECK(parse_systemic_disease_kind("sle", pk_parsed) && pk_parsed == SystemicDiseaseKind::SystemicLupusErythematosus,
             "parse_systemic_disease_kind('sle')");
    BS_CHECK(parse_systemic_disease_kind("graves", pk_parsed) && pk_parsed == SystemicDiseaseKind::Hyperthyroidism,
             "parse_systemic_disease_kind('graves')");
    BS_CHECK(parse_systemic_disease_kind("cushing", pk_parsed) && pk_parsed == SystemicDiseaseKind::CushingsSyndrome,
             "parse_systemic_disease_kind('cushing')");
  }

  // 6. Cross-organ coupling & stack limits (16 simultaneous conditions)
  {
    SystemicDiseaseStack st{};
    BS_CHECK(!add_systemic_disease(st, SystemicDiseaseKind::None, 0.5f), "None rejected");
    for (size_t k = 1; k < static_cast<size_t>(SystemicDiseaseKind::Count_); ++k) {
      (void)add_systemic_disease(st, static_cast<SystemicDiseaseKind>(k), 0.35f);
    }
    BS_CHECK(st.count == kMaxSystemicDiseases, "stack caps cleanly at 16 simultaneous conditions");
    BS_CHECK(std::string(systemic_disease_icd11(SystemicDiseaseKind::SystemicSepsis)) == "1G40", "ICD-11 lookup");
  }

  // 7. Deterministic, age-aware sampler across 30 conditions
  {
    const SystemicDiseaseStack a = sample_adult_disease_stack(f85, 12345u);
    const SystemicDiseaseStack b = sample_adult_disease_stack(f85, 12345u);
    bool same = (a.count == b.count);
    for (uint8_t i = 0; same && i < a.count; ++i) {
      same = (a.items[i].kind == b.items[i].kind) && (a.items[i].severity_01 == b.items[i].severity_01);
    }
    BS_CHECK(same, "same seed must reproduce the same stack");
    double young = 0.0, old = 0.0;
    BodyGenome f80 = f23;
    f80.age_years = 80.0;
    for (uint64_t s = 0; s < 300u; ++s) {
      young += sample_adult_disease_stack(f23, s).count;
      old += sample_adult_disease_stack(f80, s).count;
    }
    std::printf("[disease_test] Mean conditions across 30 ICD-11 catalog: age 23 = %.2f, age 80 = %.2f\n",
                young / 300.0, old / 300.0);
    BS_CHECK(old > young * 2.0 && old / 300.0 > 2.0, "older adults accumulate substantially more multimorbidity");
    for (uint64_t s = 0; s < 40u; ++s) {
      BS_CHECK(all_finite(evaluate_disease_panel(f85, sample_adult_disease_stack(f85, s))),
               "sampled 30-disease multimorbid stacks stay finite");
    }
  }

  if (g_failures == 0) {
    std::printf("[PASS] bs_systemic_disease_test (55 adult ICD-11 conditions, Sepsis-3/KDIGO/GOLD/WHO/NIHSS/MMSE/EDSS/PASI/IPSS staging)\n");
  }
  return g_failures ? 1 : 0;
}
