// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Adult Systemic & Organ Disease Engine (`bs_physiology`).
 *
 * A composable stack of up to 12 simultaneous adult chronic conditions (ICD-11 coded) that
 * mechanistically perturbs the healthy baseline produced by the existing organ evaluators
 * (cardiac, respiratory, hepatobiliary, renal, endocrine, systemic hemodynamics, GI) and
 * reports a unified clinical panel with guideline-based staging:
 *
 *   - CKD-EPI 2021 eGFR + KDIGO G-stage         (Inker et al., NEJM 2021; KDIGO 2024)
 *   - GOLD airflow-limitation grade 1-4         (GOLD report; post-bronchodilator FEV1 % predicted)
 *   - Child-Turcotte-Pugh class and MELD-Na     (Pugh 1973; Kim 2008)
 *   - Portal hypertension by HVPG               (Baveno VII consensus)
 *   - NYHA class and HFrEF/HFmrEF/HFpEF by EF   (2022 AHA/ACC/HFSA heart failure guideline)
 *   - ACC/AHA 2017 blood-pressure staging
 *   - HbA1c from fasting glucose                (ADA eAG relation, Nathan 2008)
 *   - Aortic stenosis severity by AVA/gradient  (2021 ESC/EACTS valvular guideline)
 *   - CHA2DS2-VASc stroke-risk score            (Lip 2010)
 *
 * Severity is a continuous [0, 1] knob per condition; 0 is exactly neutral (the panel then
 * equals the healthy baseline). All values are model estimates for simulation and teaching,
 * not diagnostic output. Adults only (18-95 years).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "core/body_params.h"

namespace bs::physiology {

enum class SystemicDiseaseKind : uint8_t {
  None = 0,
  Type2Diabetes = 1,         // ICD-11 5A11
  ArterialHypertension = 2,  // ICD-11 BA00
  HeartFailureReducedEF = 3, // ICD-11 BD11
  HeartFailurePreservedEF = 4,
  ChronicKidneyDisease = 5,  // ICD-11 GB61
  Copd = 6,                  // ICD-11 CA22
  Asthma = 7,                // ICD-11 CA23
  PulmonaryFibrosisIpf = 8,  // ICD-11 CB03.4
  LiverCirrhosis = 9,        // ICD-11 DB93
  Masld = 10,                // ICD-11 DB92 (metabolic dysfunction-associated steatotic liver disease)
  Hypothyroidism = 11,       // ICD-11 5A00
  Hyperthyroidism = 12,      // ICD-11 5A02
  IronDeficiencyAnemia = 13, // ICD-11 3A00
  AtrialFibrillation = 14,   // ICD-11 BC81
  CoronaryArteryDisease = 15,// ICD-11 BA80
  PeripheralArteryDisease = 16, // ICD-11 BD40
  AorticStenosis = 17,       // ICD-11 BB40
  Gerd = 18,                 // ICD-11 DA22
  Count_ = 19
};

inline constexpr size_t kMaxSystemicDiseases = 12u;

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

/// Deterministic age/sex/comorbidity-aware sampler (xorshift; same seed -> same stack).
[[nodiscard]] SystemicDiseaseStack sample_adult_disease_stack(const BodyGenome& genome,
                                                              uint64_t seed) noexcept;

/// Unified clinical panel (healthy baseline copy + diseased values + derived staging).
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

  // Lung
  float tlc_l = 5.0f;
  float fvc_l = 3.85f;
  float fev1_l = 3.2f;
  float fev1_fvc_ratio = 0.83f;
  float rv_l = 1.1f;
  float pao2_mmhg = 95.0f;
  float paco2_mmhg = 40.0f;
  float fev1_pct_predicted = 100.0f;

  // Liver / portal system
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
  float ascites_grade = 0.0f;  // 0 none, 1 mild, 2 moderate, 3 tense

  // Kidney
  float serum_creatinine_mg_dl = 0.75f;
  float egfr_ckd_epi_2021 = 110.0f;
  float potassium_mmol_l = 4.2f;
  float kidney_length_cm = 11.0f;
  float functional_nephrons_millions = 1.85f;

  // Endocrine / metabolic / blood
  float fasting_glucose_mg_dl = 88.0f;
  float hba1c_pct = 5.2f;
  float tsh_miu_l = 1.85f;
  float free_t4_pmol_l = 16.5f;
  float thyroid_volume_cm3 = 14.0f;
  float pth_pg_ml = 34.0f;
  float hemoglobin_g_dl = 13.5f;
  float ferritin_ug_l = 70.0f;

  // GI
  float les_pressure_mmhg = 22.0f;
  float esophageal_acid_exposure_pct = 1.5f;

  // Derived staging (filled by `evaluate_disease_panel`)
  int ckd_g_stage = 1;          // 1..5 (KDIGO G1-G5)
  int gold_grade = 0;           // 0 = no obstruction, 1..4
  int child_pugh_points = 5;    // 5..15
  char child_pugh_class = 'A';  // A / B / C
  float meld_na = 6.0f;
  int nyha_class = 1;           // 1..4
  int bp_stage = 0;             // 0 normal, 1 elevated, 2 stage 1, 3 stage 2, 4 crisis range
  int cha2ds2_vasc = 0;
  int aortic_stenosis_grade = 0;  // 0 none, 1 mild, 2 moderate, 3 severe
  int diabetes_class = 0;         // 0 normal, 1 prediabetes, 2 diabetes
  std::string hf_phenotype;       // "none", "HFrEF", "HFmrEF", "HFpEF"
  std::string summary;

  // Live 3D morph drivers for organ geometry (1.0 = healthy)
  float lv_wall_scale = 1.0f;
  float kidney_length_scale = 1.0f;
  float liver_volume_scale = 1.0f;
  float spleen_volume_scale = 1.0f;
  float lung_hyperinflation_scale = 1.0f;
  float thyroid_volume_scale = 1.0f;
};

/// Evaluates the healthy baseline for `genome` and applies the whole condition stack in order,
/// including cross-organ interactions (diabetes + hypertension accelerate nephron loss, cirrhosis
/// lowers renal reserve, heart failure congests the liver, COPD raises pulmonary pressure, ...).
[[nodiscard]] ClinicalPanel evaluate_disease_panel(const BodyGenome& genome,
                                                   const SystemicDiseaseStack& stack);

/// CKD-EPI 2021 race-free creatinine equation (mL/min/1.73 m^2).
[[nodiscard]] float ckd_epi_2021_egfr(float creatinine_mg_dl, float age_years, bool is_female) noexcept;

}  // namespace bs::physiology
