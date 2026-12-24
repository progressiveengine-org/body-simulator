// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 3: Clinical Hepatobiliary, Portal, Pancreatic & Splenic Physiology Engine.
 *
 * Models adult (18.0-95.0 years) liver morphometry (Urata/Vauthey BSA Standard Liver Volume),
 * dual hepatic blood supply (~75% low-pressure portal venous + ~25% arterial with adenosine-
 * mediated Hepatic Arterial Buffer Response), postprandial splanchnic hyperemia, CCK-driven
 * gallbladder ejection fraction & bile secretion, exocrine/endocrine pancreatic function
 * (Duct of Wirsung bicarbonate/enzyme output, insulin/glucagon glycemic homeostasis), splenic
 * perfusion & platelet sequestration pool, and diaphragmatic craniocaudal excursion coupling.
 */
#pragma once

#include <string>

#include "core/body_params.h"

namespace bs::physiology {

struct HepatobiliaryInput {
  float prandial_state_01 = 0.0f;       // 0.0 = fasting (>6h), 1.0 = peak postprandial (~45 min post-meal)
  float respiration_phase_01 = 0.25f;   // [0, 1): synchronized with Wave 2 diaphragmatic piston descent
  float breath_effort_01 = 0.0f;        // [0, 1]: quiet tidal vs deep vital-capacity excursion
  float cardiac_output_l_min = 5.4f;    // Coupled total cardiac output from Wave 1 cardiac state
  float portal_resistance_mult = 1.0f;  // 1.0 = healthy sinusoids; >2.0 = cirrhotic portal hypertension
  float map_mmhg = 88.0f;               // Mean arterial pressure driving hepatic & splenic arterial flow
};

struct HepatobiliaryState {
  // Liver Morphometry & Metabolic Reserve (Urata/Vauthey adult BSA equation)
  float bsa_m2 = 1.80f;
  float standard_liver_volume_ml = 1350.0f;
  float liver_mass_g = 1420.0f;
  float hepatic_functional_reserve_01 = 1.0f;  // Age-modulated CYP450 / hepatocyte functional index

  // Dual Hepatic Perfusion (~24-27% CO) & Hepatic Arterial Buffer Response (HABR)
  float portal_venous_flow_ml_min = 1020.0f;
  float hepatic_arterial_flow_ml_min = 340.0f;
  float total_hepatic_blood_flow_ml_min = 1360.0f;
  float portal_flow_fraction = 0.75f;
  float portal_venous_pressure_mmhg = 8.0f;    // Normal adult: 5-10 mmHg; >12 = portal hypertension
  float hepatic_venous_pressure_gradient_mmhg = 3.5f;  // Normal HVPG: 1-5 mmHg
  float portal_oxygen_saturation_pct = 71.0f;
  float hepatic_o2_delivery_ml_min = 215.0f;

  // Gallbladder & Biliary Tree Mechanics (CCK response)
  float gallbladder_resting_volume_ml = 28.0f;
  float gallbladder_current_volume_ml = 28.0f;
  float gallbladder_ejection_fraction_pct = 0.0f;  // 0% fasting -> 65-75% peak postprandial CCK
  float gallbladder_contraction_01 = 0.0f;         // Drives live 3D gallbladder contraction morph
  float bile_secretion_rate_ml_day = 720.0f;       // Normal adult: 600-1000 mL/day
  float sphincter_of_oddi_tone_mmhg = 15.0f;       // Drops to ~4-6 mmHg during postprandial CCK release

  // Exocrine & Endocrine Pancreas
  float pancreas_mass_g = 78.0f;
  float pancreatic_juice_ml_day = 1450.0f;         // Bicarbonate-rich exocrine output via Duct of Wirsung
  float plasma_glucose_mg_dl = 88.0f;              // Fasting ~86-92 -> postprandial ~124-135 mg/dL
  float plasma_insulin_uU_ml = 6.5f;               // Fasting ~5-8 -> postprandial ~45-65 uU/mL
  float plasma_glucagon_pg_ml = 68.0f;             // Fasting ~65-75 -> suppressed ~32-42 pg/mL

  // Spleen Hemodynamics & Hematology
  float spleen_volume_ml = 135.0f;
  float spleen_mass_g = 142.0f;
  float splenic_blood_flow_ml_min = 240.0f;        // ~4-5% of cardiac output
  float splenic_platelet_pool_pct = 31.0f;         // ~30% of body platelets sequestered in red pulp
  float rbc_clearance_per_sec_millions = 2.3f;     // ~2.3 million senescent RBCs culled per second

  // Coupled Respiratory-Hepatic Excursion (diaphragm piston pushing liver/spleen/GB inferiorly!)
  float craniocaudal_excursion_mm = 0.0f;          // 0 mm at FRC -> ~14 mm quiet, ~34 mm deep inspiration
  float respiratory_descent_01 = 0.0f;             // [0, 1] scale factor for live 3D organ `d_cycle`

  std::string metabolic_phase_name;
};

/// Evaluates steady-state & phase-coupled adult hepatobiliary, pancreatic, and splenic physiology.
[[nodiscard]] HepatobiliaryState evaluate_hepatobiliary_physiology(
    const BodyGenome& genome,
    const HepatobiliaryInput& input = {});

}  // namespace bs::physiology
