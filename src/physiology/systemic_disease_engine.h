// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Adult Systemic & Organ Disease Engine v2 (`bs_physiology`).
 *
 * A composable stack of up to 16 simultaneous adult conditions (30 ICD-11 coded diseases)
 * that mechanistically perturbs the healthy baseline produced by the existing organ
 * evaluators (cardiac, respiratory, hepatobiliary, renal, endocrine, systemic hemodynamics,
 * GI) and reports a unified clinical panel with guideline-based staging:
 *
 *   - CKD-EPI 2021 eGFR + KDIGO G-stage & CKD-MBD  (Inker et al., NEJM 2021; KDIGO 2024)
 *   - GOLD airflow-limitation grade 1-4            (GOLD report; FEV1 % predicted)
 *   - Child-Turcotte-Pugh class & MELD-Na          (Pugh 1973; Kim 2008)
 *   - Portal hypertension by HVPG                  (Baveno VII consensus)
 *   - NYHA class & HFrEF/HFmrEF/HFpEF by EF        (2022 AHA/ACC/HFSA guideline)
 *   - ACC/AHA 2017 blood-pressure staging
 *   - HbA1c from fasting glucose                   (ADA eAG relation, Nathan 2008)
 *   - Aortic stenosis severity by AVA/gradient     (2021 ESC/EACTS valvular guideline)
 *   - CHA2DS2-VASc stroke-risk score               (Lip 2010; includes prior stroke +2)
 *   - SOFA / qSOFA sepsis organ dysfunction        (Sepsis-3, Singer et al., JAMA 2016)
 *   - NIHSS stroke scale & Hoehn-Yahr / MMSE / CDR (neurological staging)
 *   - DEXA T-score / WHO osteoporosis & DAS28-CRP  (WHO 1994; Prevoo 1995)
 *   - AHI obstructive sleep apnea severity         (AASM adult criteria)
 *
 * Severity is a continuous [0, 1] knob per condition; 0 is strictly neutral (the panel
 * equals the healthy baseline). All values are simulation estimates, not diagnostic output.
 * Adults only (18-95 years).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "core/body_params.h"

namespace bs::physiology {

enum class SystemicDiseaseKind : uint8_t {
  None = 0,
  Type2Diabetes = 1,            // ICD-11 5A11
  ArterialHypertension = 2,     // ICD-11 BA00
  HeartFailureReducedEF = 3,    // ICD-11 BD11
  HeartFailurePreservedEF = 4,  // ICD-11 BD11
  ChronicKidneyDisease = 5,     // ICD-11 GB61
  Copd = 6,                     // ICD-11 CA22
  Asthma = 7,                   // ICD-11 CA23
  PulmonaryFibrosisIpf = 8,     // ICD-11 CB03.4
  LiverCirrhosis = 9,           // ICD-11 DB93
  Masld = 10,                   // ICD-11 DB92
  Hypothyroidism = 11,          // ICD-11 5A00
  Hyperthyroidism = 12,         // ICD-11 5A02
  IronDeficiencyAnemia = 13,    // ICD-11 3A00
  AtrialFibrillation = 14,      // ICD-11 BC81
  CoronaryArteryDisease = 15,   // ICD-11 BA80
  PeripheralArteryDisease = 16, // ICD-11 BD40
  AorticStenosis = 17,          // ICD-11 BB40
  Gerd = 18,                    // ICD-11 DA22
  IschemicStrokeTia = 19,       // ICD-11 8B11
  PulmonaryEmbolismDvt = 20,    // ICD-11 BB00
  InflammatoryBowelDisease = 21,// ICD-11 DD70
  ChronicPancreatitis = 22,     // ICD-11 DC32
  SystemicSepsis = 23,          // ICD-11 1G40
  VitaminB12FolateAnemia = 24,  // ICD-11 3A01
  ChronicKidneyDiseaseMbd = 25, // ICD-11 GB61.Z
  OsteoporosisSystemic = 26,    // ICD-11 FB83.1
  ParkinsonsDisease = 27,       // ICD-11 8A00
  AlzheimersDementia = 28,      // ICD-11 8A20
  RheumatoidArthritis = 29,     // ICD-11 FA20
  ObstructiveSleepApnea = 30,   // ICD-11 7A41
  Count_ = 31
};

inline constexpr size_t kMaxSystemicDiseases = 16u;

struct SystemicDiseaseSpec {
  SystemicDiseaseKind kind = SystemicDiseaseKind::None;
  float severity_01 = 0.0f;     // 0 = neutral, 1 = most severe presentation
  float duration_years = 5.0f;  // Time since onset; modulates chronic remodeling
};

struct SystemicDiseaseStack {
  std::array<SystemicDiseaseSpec, kMaxSystemicDiseases> items{};
  uint8_t count = 0u;
};

/// Appends a condition; merges with an existing entry of the same kind (keeps the larger severity).
/// Returns false when the stack is full or the kind is invalid.
[[nodiscard]] bool add_systemic_disease(SystemicDiseaseStack& stack, SystemicDiseaseKind kind,
                                        float severity_01, float duration_years = 5.0f) noexcept;

[[nodiscard]] const char* systemic_disease_name(SystemicDiseaseKind kind) noexcept;
[[nodiscard]] const char* systemic_disease_icd11(SystemicDiseaseKind kind) noexcept;

/// Approximate adult prevalence in [0, 1] (smooth age/sex curve; order-of-magnitude epidemiology).
[[nodiscard]] float systemic_disease_adult_prevalence(SystemicDiseaseKind kind, float age_years,
                                                      bool is_male) noexcept;

/// Deterministic age/sex/comorbidity-aware sampler (splitmix64; same seed -> same stack).
[[nodiscard]] SystemicDiseaseStack sample_adult_disease_stack(const BodyGenome& genome,
                                                              uint64_t seed) noexcept;

/// Unified clinical panel (healthy baseline + diseased perturbations + guideline staging).
struct ClinicalPanel {
  // Hemodynamics / heart
  float heart_rate_bpm = 66.0f;
  float systolic_bp_mmhg = 114.0f;
  float diastolic_bp_mmhg = 72.0f;
  float cardiac_output_l_min = 5.4f;
  float lv_ejection_fraction_pct = 64.8f;
  float lv_mass_g = 98.0f;
  float lv_edv_ml = 128.0f;
  float left_atrial_pressure_mmhg = 8.0f;
  float bnp_pg_ml = 25.0f;
  float pulse_wave_velocity_mps = 6.0f;
  float ankle_brachial_index = 1.12f;
  float coronary_stenosis_pct = 0.0f;
  float coronary_flow_reserve = 4.0f;
  float aortic_valve_area_cm2 = 3.0f;
  float aortic_mean_gradient_mmhg = 3.3f;
  float mean_pulmonary_artery_pressure_mmhg = 14.0f;
  bool atrial_fibrillation = false;

  // Lung & sleep breathing
  float tlc_l = 5.0f;
  float fvc_l = 3.85f;
  float fev1_l = 3.2f;
  float fev1_fvc_ratio = 0.83f;
  float rv_l = 1.1f;
  float pao2_mmhg = 95.0f;
  float paco2_mmhg = 40.0f;
  float fev1_pct_predicted = 100.0f;
  float ahi_events_hr = 1.5f;         // Apnea-Hypopnea Index (<5 normal, >=30 severe OSA)
  float nadir_spo2_pct = 95.0f;       // Nocturnal SpO2 nadir (%)

  // Liver / portal / pancreas / GI
  float alt_u_l = 24.0f;
  float ast_u_l = 24.0f;
  float bilirubin_mg_dl = 0.7f;
  float albumin_g_l = 42.0f;
  float inr = 1.0f;
  float platelets_g_l = 250.0f;
  float hvpg_mmhg = 3.5f;
  float portal_pressure_mmhg = 8.0f;
  float liver_fat_pct = 3.0f;
  float liver_volume_ml = 1350.0f;
  float spleen_volume_ml = 135.0f;
  float ascites_grade = 0.0f;         // 0 none, 1 mild, 2 moderate, 3 tense
  float les_pressure_mmhg = 22.0f;
  float esophageal_acid_exposure_pct = 1.5f;
  float fecal_calprotectin_ug_g = 28.0f;  // Normal <50; active IBD >250 ug/g
  float fecal_elastase_ug_g = 480.0f;     // Normal >200; severe pancreatic insufficiency <100 ug/g

  // Kidney & bone-mineral metabolism (CKD-MBD / Osteoporosis)
  float serum_creatinine_mg_dl = 0.75f;
  float egfr_ckd_epi_2021 = 110.0f;
  float potassium_mmol_l = 4.2f;
  float kidney_length_cm = 11.0f;
  float functional_nephrons_millions = 1.85f;
  float phosphate_mg_dl = 3.4f;       // Normal 2.5-4.5 mg/dL
  float ionized_ca_mmol_l = 1.22f;    // Normal 1.15-1.30 mmol/L
  float dexa_t_score = -0.1f;         // WHO: >=-1 normal, -1..-2.5 osteopenia, <=-2.5 osteoporosis
  float frax_10y_pct = 3.0f;          // 10-year major osteoporotic fracture risk (%)

  // Endocrine / metabolic / hematology / inflammation / coagulation
  float fasting_glucose_mg_dl = 88.0f;
  float hba1c_pct = 5.2f;
  float tsh_miu_l = 1.85f;
  float free_t4_pmol_l = 16.5f;
  float thyroid_volume_cm3 = 14.0f;
  float pth_pg_ml = 34.0f;
  float hemoglobin_g_dl = 13.5f;
  float mcv_fl = 89.0f;               // Microcytic <80 (IDA), normocytic 80-100, macrocytic >100 (B12)
  float ferritin_ug_l = 70.0f;
  float vitamin_b12_pg_ml = 480.0f;   // Normal >300 pg/mL; deficient <200 pg/mL
  float crp_mg_l = 1.2f;              // Normal <5 mg/L
  float esr_mm_hr = 9.0f;             // Normal <20 mm/hr
  float lactate_mmol_l = 1.0f;        // Normal <2.0; septic shock >4.0 mmol/L
  float procalcitonin_ng_ml = 0.05f;  // Normal <0.1; severe bacterial sepsis >2.0 ng/mL
  float d_dimer_ug_l = 220.0f;        // Normal <500 ug/L FEU; acute PE/DVT >1000-4000+ ug/L

  // Neurology & rheumatology
  float nihss_score = 0.0f;           // 0..42 (ischemic stroke neurological deficit)
  float cerebral_perfusion_pct = 100.0f;
  float updrs_motor_score = 0.0f;     // MDS-UPDRS Part III (0..132)
  float striatal_dopamine_pct = 100.0f;
  float mmse_score = 30.0f;           // Mini-Mental State Examination (30 normal .. 0 severe dementia)
  float das28_score = 1.6f;           // Rheumatoid arthritis activity (<2.6 remission .. >5.1 high)

  // Derived staging (filled by `evaluate_disease_panel`)
  int ckd_g_stage = 1;                // 1..5 (KDIGO G1-G5)
  int gold_grade = 0;                 // 0 = no obstruction, 1..4
  int child_pugh_points = 5;          // 5..15
  char child_pugh_class = 'A';        // A / B / C
  float meld_na = 6.0f;
  int nyha_class = 1;                 // 1..4
  int bp_stage = 0;                   // 0 normal, 1 elevated, 2 stage 1, 3 stage 2, 4 crisis range
  int cha2ds2_vasc = 0;
  int aortic_stenosis_grade = 0;      // 0 none, 1 mild, 2 moderate, 3 severe
  int diabetes_class = 0;             // 0 normal, 1 prediabetes, 2 diabetes
  int sofa_score = 0;                 // 0..24 (Sepsis-3 organ failure score)
  int qsofa_score = 0;                // 0..3
  int hoehn_yahr_stage = 0;           // 0 none, 1..5 Parkinson's stage
  int cdr_stage = 0;                  // 0 normal, 1 mild, 2 moderate, 3 severe dementia
  int osa_grade = 0;                  // 0 none (<5), 1 mild, 2 moderate, 3 severe (>=30 AHI)
  int bone_density_grade = 0;         // 0 normal, 1 osteopenia, 2 osteoporosis (WHO)
  std::string hf_phenotype;           // "none", "HFrEF", "HFmrEF", "HFpEF"
  std::string anemia_class;           // "none", "microcytic", "normocytic", "macrocytic"
  std::string summary;

  // Live 3D morph drivers for organ & CNS geometry (1.0 = healthy)
  float lv_wall_scale = 1.0f;
  float kidney_length_scale = 1.0f;
  float liver_volume_scale = 1.0f;
  float spleen_volume_scale = 1.0f;
  float lung_hyperinflation_scale = 1.0f;
  float thyroid_volume_scale = 1.0f;
  float hippocampal_volume_scale = 1.0f;
};

/// Evaluates the healthy baseline for `genome` and applies the whole condition stack with
/// cross-organ interactions (cardiorenal, hepatorenal, CKD-MBD/bone, sepsis multi-organ,
/// OSA-cardiovascular, IBD/B12/CKD hematologic couplings).
[[nodiscard]] ClinicalPanel evaluate_disease_panel(const BodyGenome& genome,
                                                   const SystemicDiseaseStack& stack);

/// CKD-EPI 2021 race-free creatinine equation (mL/min/1.73 m^2).
[[nodiscard]] float ckd_epi_2021_egfr(float creatinine_mg_dl, float age_years, bool is_female) noexcept;

}  // namespace bs::physiology
