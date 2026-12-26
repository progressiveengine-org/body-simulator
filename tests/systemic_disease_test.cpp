// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Adult Systemic & Organ Disease Engine test (`bs_systemic_disease_test`).
 *
 * Verifies guideline staging (KDIGO, GOLD, Child-Pugh/MELD-Na, NYHA, ACC/AHA BP, valvular AS,
 * ADA glycemia, CHA2DS2-VASc), neutral-at-zero invariance, cross-organ interactions,
 * deterministic age-aware sampling and finiteness of every panel value.
 */
#include <cmath>
#include <cstdio>
#include <vector>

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
      p.alt_u_l, p.ast_u_l, p.bilirubin_mg_dl, p.albumin_g_l, p.inr, p.platelets_g_l, p.hvpg_mmhg,
      p.portal_pressure_mmhg, p.liver_fat_pct, p.liver_volume_ml, p.spleen_volume_ml, p.ascites_grade,
      p.serum_creatinine_mg_dl, p.egfr_ckd_epi_2021, p.potassium_mmol_l, p.kidney_length_cm,
      p.functional_nephrons_millions, p.fasting_glucose_mg_dl, p.hba1c_pct, p.tsh_miu_l, p.free_t4_pmol_l,
      p.thyroid_volume_cm3, p.pth_pg_ml, p.hemoglobin_g_dl, p.ferritin_ug_l, p.les_pressure_mmhg,
      p.esophageal_acid_exposure_pct, p.meld_na, p.lv_wall_scale, p.kidney_length_scale,
      p.liver_volume_scale, p.spleen_volume_scale, p.lung_hyperinflation_scale, p.thyroid_volume_scale};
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
  BS_CHECK(hf.diabetes_class == 0 && hf.aortic_stenosis_grade == 0, "healthy glycemia and valve");
  BS_CHECK(hf.cha2ds2_vasc == 1 && hm.cha2ds2_vasc == 0, "CHA2DS2-VASc: female sex counts 1, healthy male 0");
  BS_CHECK(hf.summary == "No chronic conditions", "empty stack summary");

  // 2. Neutral at zero severity for every disease
  for (size_t k = 1; k < static_cast<size_t>(SystemicDiseaseKind::Count_); ++k) {
    const auto kind = static_cast<SystemicDiseaseKind>(k);
    const ClinicalPanel z = one(m25, kind, 0.0f);
    BS_CHECK(std::fabs(z.egfr_ckd_epi_2021 - hm.egfr_ckd_epi_2021) < 1e-3f &&
                 std::fabs(z.fev1_l - hm.fev1_l) < 1e-4f &&
                 std::fabs(z.lv_ejection_fraction_pct - hm.lv_ejection_fraction_pct) < 1e-4f &&
                 std::fabs(z.systolic_bp_mmhg - hm.systolic_bp_mmhg) < 1e-4f &&
                 std::fabs(z.hba1c_pct - hm.hba1c_pct) < 1e-4f &&
                 std::fabs(z.cardiac_output_l_min - hm.cardiac_output_l_min) < 1e-3f,
             "zero-severity disease must leave the healthy panel unchanged");
  }

  // 3. Finiteness across all diseases, severities and reference adults
  for (const BodyGenome* g : {&f23, &m25, &f85}) {
    for (size_t k = 1; k < static_cast<size_t>(SystemicDiseaseKind::Count_); ++k) {
      for (float s : {0.0f, 0.25f, 0.5f, 0.75f, 1.0f}) {
        BS_CHECK(all_finite(one(*g, static_cast<SystemicDiseaseKind>(k), s)),
                 "every disease panel value must stay finite");
      }
    }
  }

  // 4. CKD staging (KDIGO) and anemia of CKD
  {
    const ClinicalPanel c = one(f23, SystemicDiseaseKind::ChronicKidneyDisease, 0.95f);
    std::printf("[disease_test] CKD s=0.95 F23: Cr=%.2f eGFR=%.1f G%d Hb=%.1f K=%.1f PTH=%.0f kidney=%.1fcm\n",
                c.serum_creatinine_mg_dl, c.egfr_ckd_epi_2021, c.ckd_g_stage, c.hemoglobin_g_dl,
                c.potassium_mmol_l, c.pth_pg_ml, c.kidney_length_cm);
    BS_CHECK(c.ckd_g_stage >= 4 && c.serum_creatinine_mg_dl > 3.0f, "severe CKD reaches G4-G5 with high creatinine");
    BS_CHECK(c.hemoglobin_g_dl < hf.hemoglobin_g_dl - 1.5f, "CKD causes anemia");
    BS_CHECK(c.pth_pg_ml > hf.pth_pg_ml * 2.0f, "CKD causes secondary hyperparathyroidism");
    BS_CHECK(c.kidney_length_cm < hf.kidney_length_cm - 1.0f, "advanced CKD shrinks kidneys");
  }

  // 5. COPD / GOLD
  {
    const ClinicalPanel c = one(m25, SystemicDiseaseKind::Copd, 0.80f);
    std::printf("[disease_test] COPD s=0.80 M25: FEV1=%.2fL (%.0f%% pred) ratio=%.2f GOLD %d PaO2=%.0f mPAP=%.0f\n",
                c.fev1_l, c.fev1_pct_predicted, c.fev1_fvc_ratio, c.gold_grade, c.pao2_mmhg,
                c.mean_pulmonary_artery_pressure_mmhg);
    BS_CHECK(c.fev1_fvc_ratio < 0.70f && c.gold_grade == 3, "COPD s=0.8 is GOLD 3 with FEV1/FVC < 0.70");
    BS_CHECK(c.rv_l > hm.rv_l * 1.5f && c.lung_hyperinflation_scale > 1.05f, "COPD hyperinflation");
    BS_CHECK(c.pao2_mmhg < hm.pao2_mmhg - 10.0f, "COPD hypoxemia");
    const ClinicalPanel ipf = one(m25, SystemicDiseaseKind::PulmonaryFibrosisIpf, 0.8f);
    BS_CHECK(ipf.gold_grade == 0 && ipf.fev1_fvc_ratio > 0.80f && ipf.tlc_l < hm.tlc_l * 0.75f,
             "IPF is restrictive: preserved ratio, reduced TLC, no GOLD grade");
  }

  // 6. Cirrhosis: Child-Pugh, MELD-Na, portal hypertension, hypersplenism
  {
    const ClinicalPanel c = one(m25, SystemicDiseaseKind::LiverCirrhosis, 0.90f);
    std::printf("[disease_test] Cirrhosis s=0.90 M25: HVPG=%.1f bili=%.1f alb=%.0f INR=%.2f plt=%.0f spleen=%.0fmL CP=%d%c MELD-Na=%.0f ascites=%.0f\n",
                c.hvpg_mmhg, c.bilirubin_mg_dl, c.albumin_g_l, c.inr, c.platelets_g_l, c.spleen_volume_ml,
                c.child_pugh_points, c.child_pugh_class, c.meld_na, c.ascites_grade);
    BS_CHECK(c.hvpg_mmhg >= 10.0f, "clinically significant portal hypertension (HVPG >= 10)");
    BS_CHECK(c.child_pugh_class == 'B' || c.child_pugh_class == 'C', "advanced cirrhosis is Child-Pugh B/C");
    BS_CHECK(c.meld_na >= 12.0f, "advanced cirrhosis raises MELD-Na");
    BS_CHECK(c.platelets_g_l < 150.0f && c.spleen_volume_ml > hm.spleen_volume_ml * 2.0f, "hypersplenism");
    BS_CHECK(c.liver_volume_scale < 1.0f && c.spleen_volume_scale > 1.2f, "3D morph drivers follow organ volumes");
    const ClinicalPanel mild = one(m25, SystemicDiseaseKind::LiverCirrhosis, 0.30f);
    BS_CHECK(mild.child_pugh_class == 'A', "compensated early cirrhosis is Child-Pugh A");
  }

  // 7. Heart failure phenotypes
  {
    const ClinicalPanel r = one(f23, SystemicDiseaseKind::HeartFailureReducedEF, 0.80f);
    std::printf("[disease_test] HFrEF s=0.80 F23: EF=%.0f%% NYHA %d BNP=%.0f LAP=%.0f CO=%.1f %s\n",
                r.lv_ejection_fraction_pct, r.nyha_class, r.bnp_pg_ml, r.left_atrial_pressure_mmhg,
                r.cardiac_output_l_min, r.hf_phenotype.c_str());
    BS_CHECK(r.lv_ejection_fraction_pct < 40.0f && r.hf_phenotype == "HFrEF", "HFrEF has EF < 40%");
    BS_CHECK(r.nyha_class >= 3 && r.bnp_pg_ml > 1000.0f, "severe HFrEF is NYHA III-IV with high BNP");
    BS_CHECK(r.cardiac_output_l_min < hf.cardiac_output_l_min, "HFrEF lowers cardiac output");
    BS_CHECK(r.serum_creatinine_mg_dl > hf.serum_creatinine_mg_dl, "cardiorenal syndrome raises creatinine");
    const ClinicalPanel pf = one(f23, SystemicDiseaseKind::HeartFailurePreservedEF, 0.70f);
    BS_CHECK(pf.lv_ejection_fraction_pct >= 50.0f && pf.hf_phenotype == "HFpEF", "HFpEF keeps EF >= 50%");
    BS_CHECK(pf.left_atrial_pressure_mmhg > 15.0f && pf.lv_mass_g > hf.lv_mass_g, "HFpEF raises filling pressure and LV mass");
  }

  // 8. Aortic stenosis severity
  {
    const ClinicalPanel a = one(m25, SystemicDiseaseKind::AorticStenosis, 0.90f);
    std::printf("[disease_test] AS s=0.90 M25: AVA=%.2fcm2 meanGradient=%.0fmmHg grade %d LVmass=%.0fg\n",
                a.aortic_valve_area_cm2, a.aortic_mean_gradient_mmhg, a.aortic_stenosis_grade, a.lv_mass_g);
    BS_CHECK(a.aortic_stenosis_grade == 3 && a.aortic_valve_area_cm2 < 1.0f, "severe AS has AVA < 1.0 cm2");
    BS_CHECK(a.aortic_mean_gradient_mmhg > 30.0f, "severe AS has a high transvalvular gradient");
    BS_CHECK(a.lv_mass_g > hm.lv_mass_g * 1.3f, "AS causes concentric LV hypertrophy");
  }

  // 9. Diabetes / hypertension / thyroid / anemia / GERD / PAD / CAD / AF
  {
    const ClinicalPanel d = one(m25, SystemicDiseaseKind::Type2Diabetes, 0.70f);
    BS_CHECK(d.hba1c_pct >= 6.5f && d.diabetes_class == 2, "T2DM s=0.7 is diabetic range");
    const ClinicalPanel h = one(m25, SystemicDiseaseKind::ArterialHypertension, 0.60f);
    BS_CHECK(h.bp_stage >= 3 && h.lv_mass_g > hm.lv_mass_g * 1.2f, "hypertension stage 2 with LV hypertrophy");
    const ClinicalPanel hypo = one(f23, SystemicDiseaseKind::Hypothyroidism, 0.8f);
    BS_CHECK(hypo.tsh_miu_l > 10.0f && hypo.free_t4_pmol_l < hf.free_t4_pmol_l && hypo.heart_rate_bpm < hf.heart_rate_bpm,
             "hypothyroidism: high TSH, low fT4, bradycardia");
    const ClinicalPanel hyper = one(f23, SystemicDiseaseKind::Hyperthyroidism, 0.8f);
    BS_CHECK(hyper.tsh_miu_l < 0.1f && hyper.free_t4_pmol_l > hf.free_t4_pmol_l * 1.5f &&
                 hyper.heart_rate_bpm > hf.heart_rate_bpm + 20.0f && hyper.thyroid_volume_scale > 1.1f,
             "hyperthyroidism: suppressed TSH, high fT4, tachycardia, goitre");
    const ClinicalPanel ida = one(f23, SystemicDiseaseKind::IronDeficiencyAnemia, 0.8f);
    BS_CHECK(ida.hemoglobin_g_dl < 10.0f && ida.ferritin_ug_l < 15.0f && ida.heart_rate_bpm > hf.heart_rate_bpm,
             "iron deficiency: low Hb and ferritin with compensatory tachycardia");
    const ClinicalPanel ge = one(m25, SystemicDiseaseKind::Gerd, 0.8f);
    BS_CHECK(ge.esophageal_acid_exposure_pct > 6.0f && ge.les_pressure_mmhg < hm.les_pressure_mmhg * 0.7f,
             "GERD: abnormal acid exposure and hypotensive LES");
    const ClinicalPanel pad = one(m25, SystemicDiseaseKind::PeripheralArteryDisease, 0.6f);
    BS_CHECK(pad.ankle_brachial_index < 0.90f, "PAD has ABI < 0.90");
    const ClinicalPanel cad = one(m25, SystemicDiseaseKind::CoronaryArteryDisease, 0.9f);
    BS_CHECK(cad.coronary_stenosis_pct > 70.0f && cad.coronary_flow_reserve < 2.0f &&
                 cad.lv_ejection_fraction_pct < hm.lv_ejection_fraction_pct,
             "severe CAD: critical stenosis, reduced flow reserve, ischemic EF drop");
    const ClinicalPanel af = one(m25, SystemicDiseaseKind::AtrialFibrillation, 0.7f);
    BS_CHECK(af.atrial_fibrillation && af.heart_rate_bpm > hm.heart_rate_bpm, "AF flag and rapid ventricular rate");
  }

  // 10. Interactions: diabetes + hypertension accelerate nephron loss beyond CKD alone
  {
    SystemicDiseaseStack ckd_only{};
    (void)add_systemic_disease(ckd_only, SystemicDiseaseKind::ChronicKidneyDisease, 0.5f, 10.0f);
    SystemicDiseaseStack combo = ckd_only;
    (void)add_systemic_disease(combo, SystemicDiseaseKind::Type2Diabetes, 0.7f, 15.0f);
    (void)add_systemic_disease(combo, SystemicDiseaseKind::ArterialHypertension, 0.7f, 15.0f);
    const ClinicalPanel a = evaluate_disease_panel(m25, ckd_only);
    const ClinicalPanel b = evaluate_disease_panel(m25, combo);
    BS_CHECK(b.egfr_ckd_epi_2021 < a.egfr_ckd_epi_2021 - 5.0f, "diabetes + hypertension lower eGFR beyond CKD alone");
    BS_CHECK(b.cha2ds2_vasc >= 2, "diabetes + hypertension raise CHA2DS2-VASc");
    BS_CHECK(b.summary.find("Type 2 Diabetes") != std::string::npos, "summary lists active conditions");
  }

  // 11. Stack API
  {
    SystemicDiseaseStack st{};
    BS_CHECK(!add_systemic_disease(st, SystemicDiseaseKind::None, 0.5f), "None is rejected");
    BS_CHECK(add_systemic_disease(st, SystemicDiseaseKind::Copd, 0.3f), "add COPD");
    BS_CHECK(add_systemic_disease(st, SystemicDiseaseKind::Copd, 0.6f) && st.count == 1u &&
                 st.items[0].severity_01 > 0.59f,
             "duplicate kinds merge to the larger severity");
    for (size_t k = 2; k < static_cast<size_t>(SystemicDiseaseKind::Count_); ++k) {
      (void)add_systemic_disease(st, static_cast<SystemicDiseaseKind>(k), 0.4f);
    }
    BS_CHECK(st.count == kMaxSystemicDiseases, "stack caps at 12 conditions");
    BS_CHECK(std::string(systemic_disease_icd11(SystemicDiseaseKind::Copd)) == "CA22", "ICD-11 code lookup");
  }

  // 12. Deterministic, age-aware sampler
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
    std::printf("[disease_test] Mean conditions per adult: age 23 = %.2f, age 80 = %.2f\n", young / 300.0, old / 300.0);
    BS_CHECK(old > young * 2.0 && old / 300.0 > 1.5, "older adults carry more chronic conditions");
    BS_CHECK(systemic_disease_adult_prevalence(SystemicDiseaseKind::Hypothyroidism, 50.0f, false) >
                 systemic_disease_adult_prevalence(SystemicDiseaseKind::Hypothyroidism, 50.0f, true),
             "hypothyroidism is more prevalent in women");
    for (uint64_t s = 0; s < 40u; ++s) {
      BS_CHECK(all_finite(evaluate_disease_panel(f85, sample_adult_disease_stack(f85, s))),
               "sampled multimorbid stacks stay finite");
    }
  }

  if (g_failures == 0) std::printf("[PASS] bs_systemic_disease_test (18 adult conditions, guideline staging, interactions)\n");
  return g_failures ? 1 : 0;
}
