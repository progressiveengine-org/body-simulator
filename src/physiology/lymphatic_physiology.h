// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 8 Clinical Adult Lymphatic & Interstitial Fluid Physiology Engine (`bs_physiology`).
 *
 * Implements peer-reviewed adult microvascular Starling filtration and lymphatic transport (18-95y):
 *   - Revised Starling-Michel Transcapillary Principle (Levick & Michel 2010): balances capillary
 *     hydrostatic pressure, interstitial hydrostatic pressure, plasma colloid osmotic pressure, and
 *     sub-glycocalyx oncotic pressure to govern whole-body lymph formation (~2.5-3.6 L/day).
 *   - Thoracic Duct & Right Lymphatic Duct Flow Partitioning (Hematti & Mehran 2011): ~78% of
 *     systemic lymph returns via the Cisterna Chyli & Thoracic Duct into the Left Venous Angle;
 *     ~22% returns via the Right Lymphatic Duct into the Right Venous Angle.
 *   - Postprandial Chyle Lipid Surge (Tso & Balint 1986): intestinal lacteal absorption of dietary
 *     triglycerides elevates thoracic duct lymph flow 2.4-4.2x and shifts fluid to milky chyle.
 *   - Intrinsic Lymphangion Pumping & Adult Senescence (Zawieja 2009; Zolla et al. 2015): phasic
 *     smooth-muscle contractions (~6-11 /min) decline modestly with adult aging while preserving
 *     the ~17 mmHg Guyton interstitial edema safety factor.
 */
#pragma once

#include "core/body_params.h"

namespace bs::physiology {

struct LymphaticPhysiologyInput {
  float map_mmhg = 92.0f;                 // Mean arterial pressure (mmHg)
  float central_venous_pressure_mmhg = 4.0f; // CVP opposing venous-angle lymph drainage (normal 2-6 mmHg)
  float plasma_albumin_g_dl = 4.2f;       // Normal adult serum albumin (3.5-5.0 g/dL)
  float prandial_state_01 = 0.0f;         // [0..1] fasting (clear lymph) vs postprandial (milky chyle surge)
  float meal_fat_fraction_01 = 0.25f;     // [0..1] dietary fat fraction driving intestinal lacteal chyle flow
  float exercise_mets = 1.2f;             // [1..18] skeletal-muscle extrinsic pump enhancement
  float immune_activation_01 = 0.0f;      // [0..1] reactive lymphadenopathy / nodal hyperplasia factor
};

struct LymphaticPhysiologyState {
  // Starling microvascular balance
  float capillary_hydrostatic_mmhg = 17.5f;
  float plasma_oncotic_mmhg = 26.5f;
  float net_filtration_pressure_mmhg = 0.55f;
  float edema_safety_factor_mmhg = 17.2f; // Guyton safety margin before pitting edema (~15-19 mmHg)

  // Macroscopic duct flows & partitioning
  float total_lymph_flow_l_day = 3.0f;    // Clinical normal adult fasting: 2.4 - 3.6 L/day
  float thoracic_duct_flow_ml_hr = 98.0f; // ~78% of total return -> Left Pirogoff Venous Angle
  float right_duct_flow_ml_hr = 27.0f;    // ~22% of total return -> Right Pirogoff Venous Angle
  float chyle_triglyceride_mg_dl = 65.0f; // Fasting <120 mg/dL -> postprandial 450-1600 mg/dL (milky!)
  float chyle_opacity_01 = 0.12f;         // Visual turbidity indicator [0=clear amber, 1=milky chyle]

  // Lymphangion pump & regional nodal morphometry
  float lymphangion_rate_bpm = 7.8f;      // Intrinsic smooth-muscle contraction frequency (5-14 /min)
  float total_lymph_node_count_est = 620.0f; // Adult human ~500-700 regional lymph nodes
  float node_scale_3d = 1.0f;             // Slight enlargement during immune activation / mild senescence atrophy
  float thoracic_duct_diameter_mm = 3.1f; // Normal adult thoracic duct lumen 2.2 - 4.8 mm
};

/// Evaluates clinical adult Lymphatic & Interstitial Starling Physiology (`18.0-95.0` years).
[[nodiscard]] LymphaticPhysiologyState evaluate_lymphatic_physiology(
    const BodyGenome& genome,
    const LymphaticPhysiologyInput& in = {}) noexcept;

}  // namespace bs::physiology
