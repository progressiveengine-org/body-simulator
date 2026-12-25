// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 5A Systemic Vascular Hemodynamics, 1D Pulse-Wave Velocity (Bramwell-Hill),
 * Regional Organ & Limb Perfusion Distribution, Orthostatic Hydrostatics (0-G..3-G),
 * and Murray's Law Bifurcation Morphometry (`bs_physiology`).
 *
 * Calibrated against Alastruey et al. (2007/2012) 55-artery 1D systemic model,
 * Avolio (1980), Stergiopulos/Westerhof (1992), and Reference Values Collaboration
 * carotid-femoral PWV (Eur Heart J 2010) across adult ages 18-95.
 */
#pragma once

#include <cstdint>
#include <string>

#include "core/body_params.h"

namespace bs::physiology {

struct SystemicHemodynamicsInput {
  float activity_mets = 1.15f;          // 1.0 quiet rest .. 18.0 peak aerobic exercise
  float prandial_state_01 = 0.20f;      // 0.0 fasting .. 1.0 peak postprandial splanchnic hyperemia
  float ambient_temp_c = 22.0f;         // Modulates cutaneous arteriovenous vasodilation/vasoconstriction
  float gravity_g = 1.0f;               // 0.0 microgravity (0-G), 1.0 Earth standing, up to 3.0 hyper-G
  bool supine_posture = false;          // True removes vertical hydrostatic blood column (delta_h ~ 0)
  float blood_loss_ml = 0.0f;           // Acute hemorrhage [0..3000 mL] triggering sympathetic redistribution
  float peripheral_stenosis_01 = 0.0f;  // [0..1] femoropopliteal atherosclerotic stenosis (reduces ABI!)
};

struct RegionalVascularBedFlow {
  float cerebral_ml_min = 750.0f;
  float coronary_ml_min = 240.0f;
  float splanchnic_hepatic_ml_min = 1280.0f;
  float renal_ml_min = 1120.0f;
  float upper_limb_ml_min = 480.0f;
  float lower_limb_ml_min = 850.0f;
  float pelvic_visceral_ml_min = 320.0f;
  float cutaneous_wall_ml_min = 290.0f;
  float total_flow_ml_min = 5330.0f;
};

struct SystemicVascularState {
  float cardiac_output_l_min = 5.33f;
  float heart_rate_bpm = 68.0f;
  float stroke_volume_ml = 78.0f;
  float systolic_bp_mmhg = 116.0f;
  float diastolic_bp_mmhg = 74.0f;
  float map_mmhg = 88.0f;
  float central_venous_pressure_mmhg = 4.5f;
  float systemic_vascular_resistance_wood = 15.7f;  // (MAP - CVP) / CO in Wood units (mmHg*min/L)

  // Arterial stiffness & pulse-wave propagation (Bramwell-Hill / Reference Values Collaboration 2010)
  float carotid_femoral_pwv_mps = 5.8f;      // ~5.8 m/s (23y) -> ~11.8 m/s (85y)
  float ankle_brachial_index = 1.12f;        // Healthy 1.00-1.20; PAD < 0.90
  float murray_bifurcation_ratio = 1.0f;     // (r_left^3 + r_right^3) / r_aorta^3 (ideal ~ 0.90-1.10)

  // Orthostatic hydrostatic column pressures (rho * g * delta_h; vanishes in supine or 0-G!)
  float head_arterial_pressure_mmhg = 62.0f;
  float heart_arterial_pressure_mmhg = 88.0f;
  float ankle_arterial_pressure_mmhg = 182.0f;
  float ankle_venous_pressure_mmhg = 92.0f;

  // Age-, sex-, stature- and hydrostatic-modulated benchmark lumen diameters (mm)
  float aortic_root_diameter_mm = 26.0f;
  float abdominal_aorta_diameter_mm = 16.5f;
  float common_carotid_diameter_mm = 6.5f;
  float brachial_diameter_mm = 4.3f;
  float femoral_diameter_mm = 7.7f;
  float great_saphenous_diameter_mm = 4.0f;  // Distends mildly with upright hydrostatic venous pressure!

  // Systemic blood volume partitioning (~15% arterial, ~65% venous capacitance)
  float arterial_blood_volume_ml = 720.0f;
  float venous_blood_volume_ml = 3120.0f;

  RegionalVascularBedFlow beds{};
  std::string hemodynamic_regime;
};

/// Evaluates full-body 1D systemic arterial/venous hemodynamics, pulse-wave velocity,
/// orthostatic hydrostatics, and regional organ/limb blood flow redistribution.
[[nodiscard]] SystemicVascularState evaluate_systemic_hemodynamics(
    const BodyGenome& genome,
    const SystemicHemodynamicsInput& in = {}) noexcept;

}  // namespace bs::physiology
