// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 5: Clinical Renal, Urinary & Adrenal Physiology Engine (`bs_physiology`).
 *
 * Models adult (18.0-95.0 years) renal morphometry (bilateral kidney dimensions, physiological
 * nephrosclerosis across adult aging), glomerular filtration rate (CKD-EPI / age-adjusted GFR),
 * renal blood & plasma flow (~21% of Wave 1 cardiac output) with myogenic + tubuloglomerular
 * feedback (TGF) autoregulation across MAP 80-160 mmHg, filtration fraction, RAAS neurohormonal
 * cascade (Renin -> Angiotensin II -> Adrenal Zona Glomerulosa Aldosterone), adrenal cortisol
 * stress response, hypothalamic ADH / arginine vasopressin osmoregulation (urine osmolarity
 * 50-1200 mOsm/kg, urine specific gravity & diuresis rate), detrusor bladder compliance &
 * micturition urge curve, plus live 3D bladder distension & renal respiratory excursion drivers.
 */
#pragma once

#include <string>

#include "core/body_params.h"

namespace bs::physiology {

struct RenalPhysiologyInput {
  float map_mmhg = 92.0f;               // Mean arterial pressure (autoregulation plateau: 80-160 mmHg)
  float cardiac_output_l_min = 5.4f;    // Coupled cardiac output from Wave 1 cardiac mechanics
  float hydration_state_01 = 0.55f;     // 0.0 = dehydrated (high ADH), 0.55 = euhydrated, 1.0 = water-loaded
  float bladder_fill_01 = 0.35f;        // [0, 1]: 0.0 = post-void empty, 0.35 = comfortable, 0.90 = full urge
  float respiration_phase_01 = 0.20f;   // [0, 1): synchronized with Wave 2 diaphragmatic excursion
  float breath_effort_01 = 0.0f;        // [0, 1] quiet tidal vs deep vital-capacity renal descent
  float stress_sympathetic_01 = 0.15f;  // [0, 1]: stimulates renin, cortisol & renal arteriolar vasoconstriction
};

struct RenalPhysiologyState {
  // Adult Renal & Adrenal Morphometry
  float left_kidney_length_cm = 11.2f;
  float right_kidney_length_cm = 10.9f;
  float functional_nephrons_millions = 1.85f;  // Bilateral functional nephrons (declines mildly with age)
  float body_surface_area_m2 = 1.76f;

  // Renal Hemodynamics & Glomerular Filtration
  float renal_blood_flow_ml_min = 1120.0f;     // ~20-22% of resting CO (autoregulated across MAP 80-160 mmHg)
  float renal_plasma_flow_ml_min = 640.0f;     // RBF * (1 - Hct)
  float gfr_ml_min_173m2 = 114.0f;             // Adult eGFR (normal young adult 100-125 mL/min/1.73m^2)
  float filtration_fraction_01 = 0.19f;        // GFR / RPF (clinical normal 0.17-0.22)
  float serum_creatinine_mg_dl = 0.74f;        // Sex- & muscle-mass-calibrated adult serum creatinine
  bool autoregulation_active = true;

  // Neuroendocrine Axis (RAAS, Adrenal Cortex & Hypothalamic ADH)
  float plasma_renin_ng_ml_hr = 1.6f;          // Supine adult normal: 0.5-3.3 ng/mL/hr
  float angiotensin_ii_pg_ml = 18.0f;          // Normal adult: 8-35 pg/mL
  float aldosterone_ng_dl = 9.5f;              // Adrenal zona glomerulosa (normal 4-21 ng/dL)
  float adrenal_cortisol_ug_dl = 11.5f;        // Adrenal zona fasciculata (normal 6-22 ug/dL)
  float adh_vasopressin_pg_ml = 2.4f;          // Arginine vasopressin (0.5 overhydrated .. 14+ dehydrated)

  // Urinary Concentration & Diuresis
  float urine_osmolarity_mosm_kg = 580.0f;     // Clinical physiological range: 50-1200 mOsm/kg
  float urine_specific_gravity = 1.016f;       // 1.002 (dilute) .. 1.032 (concentrated)
  float urine_output_ml_hr = 62.0f;            // Normal adult ~0.5-1.5 mL/kg/hr (~45-90 mL/hr)
  float urine_output_l_day = 1.49f;

  // Urodynamics & Bladder Compliance
  float bladder_capacity_ml = 450.0f;          // Functional adult cystometric capacity (380-520 mL)
  float bladder_volume_ml = 158.0f;            // Current stored intravesical volume
  float detrusor_pressure_cmh2o = 8.2f;        // Low-pressure storage (<15 cmH2O) -> voiding spike (>30 cmH2O)
  float micturition_urge_01 = 0.30f;           // 0 = none, 0.35 = first sensation, >0.80 = strong urge

  // Live 3D Morph Drivers for Visceral Organ Attachment
  float bladder_distension_01 = 0.35f;         // [0, 1.15] drives 3D superior-anterior detrusor dome expansion
  float respiratory_descent_01 = 0.15f;        // [0, 1.0] drives 3D retroperitoneal kidney/adrenal excursion

  std::string hydration_status_name;
};

/// Evaluates steady-state & phase-coupled adult renal, urinary & adrenal physiology.
[[nodiscard]] RenalPhysiologyState evaluate_renal_physiology(
    const BodyGenome& genome,
    const RenalPhysiologyInput& input = {});

}  // namespace bs::physiology
