// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4.8 / Phase 5C Clinical Adult Lymphatic, Interstitial Starling & Oncology Physiology Engine (`bs_physiology`).
 *
 * Implements peer-reviewed adult microvascular Starling filtration, full-body regional lymphatic
 * basin partitioning, lymphangion peristalsis, ISL lymphedema staging, and clinical sentinel lymph
 * node drainage pathways across adult life (18-95y):
 *   - Revised Starling-Michel Transcapillary Principle (Levick & Michel 2010)
 *   - Thoracic Duct (~78%) vs Right Lymphatic Duct (~22%) Asymmetric Watershed (Hematti & Mehran 2011)
 *   - Postprandial Chyle Lipid Surge & Lacteal Transport (Tso & Balint 1986)
 *   - Intrinsic Lymphangion Pumping, Pressure & Senescence (Zawieja 2009; Zolla et al. 2015)
 *   - Suami Lymphosome Basin Flow Partitioning, ISL Stage 0-III Lymphedema & Sentinel Oncology Mapping
 *     (Suami 2017; Robbins 2008; IASLC 2009; Berg 1955; Daseler 1948; ISL 2020)
 */
#pragma once

#include <cstdint>
#include <string>

#include "core/body_params.h"

namespace bs::physiology {

enum class LymphaticPrimarySite : uint8_t {
  BreastLateralQuadrants = 0u,
  BreastMedialQuadrants = 1u,
  LungParenchyma = 2u,
  StomachPancreas = 3u,
  TestisOrOvary = 4u,
  ProstateBladderCervix = 5u,
  PerineumVulvaScrotumLowerAnus = 6u,
  FootMedialHallux = 7u,
  FootLateralHeel = 8u,
  HandUlnarDigits = 9u,
  HandRadialThumb = 10u,
  OralCavityTongue = 11u,
};

struct SentinelDrainageRoute {
  LymphaticPrimarySite site = LymphaticPrimarySite::BreastLateralQuadrants;
  std::string primary_sentinel_station;
  std::string secondary_echelon_station;
  std::string terminal_venous_duct;  // "Thoracic Duct -> Left Pirogoff" or "Right Lymphatic Duct -> Right Pirogoff"
  bool bypasses_superficial_inguinal = false;
  bool reaches_virchow_supraclavicular = false;
};

struct LymphaticBasinFlow {
  float head_neck_ml_hr = 14.0f;
  float right_upper_limb_ml_hr = 7.5f;
  float left_upper_limb_ml_hr = 7.5f;
  float thorax_lungs_breast_ml_hr = 19.0f;
  float gi_mesenteric_chyle_ml_hr = 42.0f;
  float abdominopelvic_retroperitoneal_ml_hr = 17.0f;
  float right_lower_limb_ml_hr = 9.0f;
  float left_lower_limb_ml_hr = 9.0f;
};

struct LymphaticPhysiologyInput {
  float map_mmhg = 92.0f;                    // Mean arterial pressure (mmHg)
  float central_venous_pressure_mmhg = 4.0f; // CVP opposing venous-angle lymph drainage (normal 2-6 mmHg)
  float plasma_albumin_g_dl = 4.2f;          // Normal adult serum albumin (3.5-5.0 g/dL)
  float prandial_state_01 = 0.0f;            // [0..1] fasting (clear lymph) vs postprandial (milky chyle surge)
  float meal_fat_fraction_01 = 0.25f;        // [0..1] dietary fat fraction driving intestinal lacteal chyle flow
  float exercise_mets = 1.2f;                // [1..18] skeletal-muscle extrinsic pump enhancement
  float immune_activation_01 = 0.0f;         // [0..1] reactive lymphadenopathy / nodal hyperplasia factor
  float axillary_obstruction_01 = 0.0f;      // [0..1] post-ALND / axillary nodal block -> upper limb lymphedema
  float inguinal_obstruction_01 = 0.0f;      // [0..1] pelvic/inguinal nodal block -> lower limb lymphedema
  float thoracic_duct_obstruction_01 = 0.0f; // [0..1] central thoracic duct block -> chylothorax pressure rise
};

struct LymphaticPhysiologyState {
  // Starling microvascular balance
  float capillary_hydrostatic_mmhg = 17.5f;
  float plasma_oncotic_mmhg = 26.5f;
  float net_filtration_pressure_mmhg = 0.55f;
  float edema_safety_factor_mmhg = 17.2f;    // Guyton safety margin before pitting edema (~15-19 mmHg)

  // Macroscopic duct flows & partitioning
  float total_lymph_flow_l_day = 3.0f;       // Clinical normal adult fasting: 2.4 - 3.6 L/day
  float thoracic_duct_flow_ml_hr = 98.0f;    // ~78% of basal + 100% chyle -> Left Pirogoff Venous Angle
  float right_duct_flow_ml_hr = 27.0f;       // ~22% of basal -> Right Pirogoff Venous Angle
  float chyle_triglyceride_mg_dl = 65.0f;    // Fasting <120 mg/dL -> postprandial 450-1600 mg/dL (milky!)
  float chyle_opacity_01 = 0.12f;            // Visual turbidity indicator [0=clear amber, 1=milky chyle]

  // Lymphangion pump & regional nodal morphometry
  float lymphangion_rate_bpm = 7.8f;         // Intrinsic smooth-muscle contraction frequency (5-14 /min)
  float lymphangion_ejection_fraction_01 = 0.64f; // Zawieja 2009: ~0.55-0.72 healthy, drops in senescence/obstruction
  float lymphangion_systolic_mmhg = 21.0f;   // Normal 15-30 mmHg; rises up to ~55 mmHg against outflow block
  float total_lymph_node_count_est = 620.0f; // Adult human ~500-700 regional lymph nodes
  float node_scale_3d = 1.0f;                // Slight enlargement during immune activation / mild senescence atrophy
  float waldeyer_tonsil_scale_3d = 1.0f;     // Age-dependent tonsillar involution (adult 18y -> 85y)
  float thoracic_duct_diameter_mm = 3.1f;    // Normal adult thoracic duct lumen 2.2 - 4.8 mm

  // Phase 5C Regional Basin Flows & Lymphedema Biomechanics (ISL 2020)
  LymphaticBasinFlow basins{};
  float upper_limb_interstitial_mmhg = -2.4f;
  float lower_limb_interstitial_mmhg = -2.2f;
  float upper_limb_volume_excess_pct = 0.0f;
  float lower_limb_volume_excess_pct = 0.0f;
  uint8_t upper_limb_isl_stage = 0u;         // 0=normal/latent, 1=reversible, 2=fibrotic, 3=elephantiasis
  uint8_t lower_limb_isl_stage = 0u;
  float chylothorax_risk_01 = 0.0f;
};

/// Evaluates clinical adult Lymphatic, Starling & Lymphedema Physiology (`18.0-95.0` years).
[[nodiscard]] LymphaticPhysiologyState evaluate_lymphatic_physiology(
    const BodyGenome& genome,
    const LymphaticPhysiologyInput& in = {}) noexcept;

/// Returns peer-reviewed anatomical sentinel lymph node drainage hierarchy for oncology staging.
[[nodiscard]] SentinelDrainageRoute lookup_sentinel_drainage(
    LymphaticPrimarySite site, bool right_side = false) noexcept;

}  // namespace bs::physiology
