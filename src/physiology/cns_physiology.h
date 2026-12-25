// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 6 Clinical Adult Neurophysiology Engine (`bs_physiology`).
 *
 * Implements peer-reviewed adult cerebrovascular, intracranial pressure, and CSF dynamics:
 *   - Monro-Kellie Doctrine (Mokri 2001): fixed adult cranial vault volume partitioned among
 *     brain parenchyma (~80%), cerebrospinal fluid (~10%), and intracranial blood (~10%).
 *   - Lassen Cerebral Autoregulation Curve (Lassen 1959; Paulson et al. 1990): CBF maintained
 *     at ~50 mL/100g/min across MAP 60-150 mmHg, modulated by PaCO2 reactivity (~3%/mmHg).
 *   - Adult Brain Volume Dimorphism & Senescence (Dekaban & Sadowsky 1978; Ruigrok et al. 2014;
 *     Fotenos et al. 2005): female ~1260 cm^3 vs male ~1410 cm^3 at 23-25y, declining ~0.25%/yr
 *     after age 40 with compensatory CSF ventricular expansion (Evans index 0.24 -> 0.31).
 *   - Cardiac-Coupled Brain & Aqueduct CSF Pulsatility (Greitz 1993): systolic arterial expansion
 *     drives rhythmic +/-0.40 mm cranio-caudal brain/brainstem pulsation and aqueductal CSF flux.
 */
#pragma once

#include "core/body_params.h"

namespace bs::physiology {

struct CnsPhysiologyInput {
  float map_mmhg = 92.0f;                // Mean arterial pressure (mmHg)
  float paco2_mmhg = 40.0f;              // Arterial CO2 tension (normal 35-45 mmHg)
  float cardiac_output_l_min = 5.4f;     // Systemic cardiac output from Wave 1 (L/min)
  float cardiac_phase_01 = 0.25f;        // [0, 1) cardiac cycle phase driving CSF aqueduct pulsation
  float cognitive_load_01 = 0.25f;       // [0, 1] resting wakefulness vs intense cognitive activation
  float intracranial_mass_ml = 0.0f;     // Optional pathological space-occupying lesion volume (mL)
};

struct CnsPhysiologyState {
  // Adult intracranial compartments (Monro-Kellie)
  float brain_mass_g = 1280.0f;
  float brain_volume_cm3 = 1235.0f;
  float gray_matter_volume_cm3 = 680.0f;
  float white_matter_volume_cm3 = 555.0f;
  float csf_total_volume_ml = 140.0f;
  float ventricular_volume_ml = 26.0f;
  float intracranial_blood_ml = 130.0f;
  float evans_index = 0.245f;            // Frontal horn width / biparietal inner skull diameter (<0.30 normal)
  float age_atrophy_fraction = 0.0f;     // [0..0.16] parenchymal shrinkage factor from age 23 -> 95

  // Cerebrovascular hemodynamics & Monro-Kellie pressure
  float icp_mmhg = 10.5f;                // Normal supine adult ICP: 7-15 mmHg
  float cpp_mmhg = 81.5f;                // Cerebral Perfusion Pressure = MAP - ICP (normal 65-85 mmHg)
  float cbf_ml_100g_min = 50.0f;         // Regional CBF (normal 48-55 mL/100g/min)
  float total_cbf_ml_min = 640.0f;       // Whole-brain blood flow (~12-15% of cardiac output)
  float cbf_co_fraction_pct = 12.0f;
  float cmro2_ml_100g_min = 3.35f;       // Cerebral metabolic rate of O2 (normal ~3.2-3.8 mL/100g/min)
  float brain_power_w = 19.5f;           // ~20 W resting adult brain metabolic power

  // CSF production & live cardiac pulsatility kinematics
  float csf_production_ml_min = 0.35f;   // Choroid plexus secretion (~500 mL/day)
  float csf_daily_turnover = 3.57f;      // Complete CSF pool replacements per 24h
  float aqueduct_pulse_mm = 0.0f;        // Signed systolic-diastolic brainstem/CSF pulse displacement (mm)
  float cortical_pulse_scale = 0.0f;     // Dimensionless [-1, +1] vascular pulse phase driver
};

/// Evaluates clinical adult CNS, cerebrovascular, Monro-Kellie ICP, and CSF dynamics (`18.0-95.0` years).
[[nodiscard]] CnsPhysiologyState evaluate_cns_physiology(
    const BodyGenome& genome,
    const CnsPhysiologyInput& in = {}) noexcept;

}  // namespace bs::physiology
