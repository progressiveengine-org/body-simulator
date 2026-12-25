// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/lymphatic_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

uint8_t classify_isl_stage(float vol_excess_pct, float obstruction_01) noexcept {
  if (vol_excess_pct >= 40.0f || obstruction_01 >= 0.90f) return 3u;
  if (vol_excess_pct >= 20.0f || obstruction_01 >= 0.62f) return 2u;
  if (vol_excess_pct >= 5.0f  || obstruction_01 >= 0.30f) return 1u;
  return 0u;
}

}  // namespace

LymphaticPhysiologyState evaluate_lymphatic_physiology(
    const BodyGenome& genome,
    const LymphaticPhysiologyInput& in) noexcept {
  LymphaticPhysiologyState st{};
  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float h_ratio = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.78, 1.28));
  const float age_u = std::clamp((age - 23.0f) / 62.0f, 0.0f, 1.0f);

  const float map = std::clamp(in.map_mmhg, 50.0f, 160.0f);
  const float cvp = std::clamp(in.central_venous_pressure_mmhg, 0.0f, 22.0f);
  const float alb = std::clamp(in.plasma_albumin_g_dl, 1.8f, 5.5f);
  const float prand = std::clamp(in.prandial_state_01, 0.0f, 1.0f);
  const float fat = std::clamp(in.meal_fat_fraction_01, 0.0f, 1.0f);
  const float mets = std::clamp(in.exercise_mets, 1.0f, 18.0f);
  const float imm = std::clamp(in.immune_activation_01, 0.0f, 1.0f);
  const float ax_obs = std::clamp(in.axillary_obstruction_01, 0.0f, 1.0f);
  const float ing_obs = std::clamp(in.inguinal_obstruction_01, 0.0f, 1.0f);
  const float td_obs = std::clamp(in.thoracic_duct_obstruction_01, 0.0f, 1.0f);

  // 1. Revised Starling-Michel capillary filtration balance (Levick & Michel 2010):
  // Baseline supine adult Pc (~17.5), Pi (-2.5), pi_c (~26.7), pi_subglyc (~5.2), sigma=0.92 => NFP ~ 0.55 mmHg.
  st.capillary_hydrostatic_mmhg = std::clamp(13.1f + 0.048f * map + 0.55f * (cvp - 4.0f), 11.0f, 34.0f);
  st.plasma_oncotic_mmhg = std::clamp(6.35f * alb - 0.15f * age_u, 11.5f, 34.0f);
  const float p_interst = -2.5f + 0.18f * std::max(0.0f, cvp - 4.0f);
  const float pi_subglyc = st.plasma_oncotic_mmhg * 0.205f;
  const float sigma = 0.92f;
  st.net_filtration_pressure_mmhg = std::max(
      0.15f, (st.capillary_hydrostatic_mmhg - p_interst) - sigma * (st.plasma_oncotic_mmhg - pi_subglyc));

  // Guyton total interstitial edema safety factor (~17 mmHg normal: 3 mmHg P_if + 7 mmHg lymph pump + 7 mmHg washout)
  const float pump_senescence = 1.0f - 0.24f * age_u;
  const float alb_margin = (st.plasma_oncotic_mmhg - 26.5f) * 0.45f;
  st.edema_safety_factor_mmhg = std::clamp(
      (17.5f * (0.85f + 0.15f * pump_senescence)) + alb_margin - 0.72f * std::max(0.0f, cvp - 4.0f), 3.0f, 22.0f);

  // 2. Whole-body lymph formation, postprandial chyle surge & duct partitioning
  const float basal_l_day = (is_male ? 3.20f : 2.85f) * std::pow(h_ratio, 1.45f) * (1.0f - 0.14f * age_u);
  const float filt_drive = std::clamp(0.50f + 0.50f * (st.net_filtration_pressure_mmhg / 0.55f), 0.65f, 2.8f);
  const float exercise_mult = 1.0f + 0.22f * std::log1p(std::max(0.0f, mets - 1.0f));
  const float chyle_mult = 1.0f + prand * (1.15f + 1.85f * fat);
  const float cvp_brake = std::clamp(1.0f - 0.035f * std::max(0.0f, cvp - 6.0f), 0.45f, 1.0f);
  const float td_patency = std::clamp(1.0f - 0.68f * td_obs, 0.20f, 1.0f);

  const float non_chyle_l_day = basal_l_day * filt_drive * exercise_mult * cvp_brake;
  const float intestinal_extra_l_day = basal_l_day * 0.92f * (chyle_mult - 1.0f) * cvp_brake;
  st.total_lymph_flow_l_day = std::clamp(non_chyle_l_day + intestinal_extra_l_day, 1.1f, 12.5f);

  // ~78% of basal lymph + 100% of intestinal chyle drains through Cisterna Chyli -> Thoracic Duct!
  const float td_l_day = (non_chyle_l_day * 0.78f + intestinal_extra_l_day) * td_patency;
  const float rd_l_day = non_chyle_l_day * 0.22f;
  st.thoracic_duct_flow_ml_hr = (td_l_day * 1000.0f) / 24.0f;
  st.right_duct_flow_ml_hr = (rd_l_day * 1000.0f) / 24.0f;

  // Regional 8-basin Suami lymphosome flow partitioning (sums consistently to whole-body return)
  const float non_chyle_ml_hr = (non_chyle_l_day * 1000.0f) / 24.0f;
  const float chyle_extra_ml_hr = (intestinal_extra_l_day * 1000.0f) / 24.0f;
  st.basins.head_neck_ml_hr = non_chyle_ml_hr * 0.115f;
  st.basins.right_upper_limb_ml_hr = non_chyle_ml_hr * 0.062f * (1.0f - 0.55f * ax_obs);
  st.basins.left_upper_limb_ml_hr = non_chyle_ml_hr * 0.062f * (1.0f - 0.55f * ax_obs);
  st.basins.thorax_lungs_breast_ml_hr = non_chyle_ml_hr * 0.156f;
  st.basins.gi_mesenteric_chyle_ml_hr = non_chyle_ml_hr * 0.320f + chyle_extra_ml_hr;
  st.basins.abdominopelvic_retroperitoneal_ml_hr = non_chyle_ml_hr * 0.135f;
  st.basins.right_lower_limb_ml_hr = non_chyle_ml_hr * 0.075f * (1.0f - 0.60f * ing_obs);
  st.basins.left_lower_limb_ml_hr = non_chyle_ml_hr * 0.075f * (1.0f - 0.60f * ing_obs);

  // Postprandial chylomicron triglyceride surge (Tso & Balint 1986)
  st.chyle_triglyceride_mg_dl = 58.0f + prand * (420.0f + 1080.0f * fat);
  st.chyle_opacity_01 = std::clamp(0.10f + 0.85f * prand * (0.45f + 0.55f * fat), 0.08f, 0.98f);

  // 3. Lymphangion peristalsis, pumping mechanics & regional node scale (Zawieja 2009; Zolla 2015)
  const float max_obs = std::max({ax_obs, ing_obs, td_obs});
  st.lymphangion_rate_bpm = std::clamp(
      (8.4f * pump_senescence) + 1.8f * std::log1p(mets - 1.0f) + 1.4f * prand - 1.6f * max_obs, 3.5f, 16.0f);
  st.lymphangion_ejection_fraction_01 = std::clamp(
      0.66f * (1.0f - 0.22f * age_u) * (1.0f - 0.45f * max_obs), 0.18f, 0.74f);
  st.lymphangion_systolic_mmhg = std::clamp(
      21.5f * (1.0f - 0.14f * age_u) + 3.5f * std::log1p(mets - 1.0f) + 31.0f * max_obs, 12.0f, 58.0f);

  st.total_lymph_node_count_est = (is_male ? 640.0f : 610.0f) * (1.0f - 0.12f * age_u);
  st.node_scale_3d = std::clamp((1.0f - 0.14f * age_u) * (1.0f + 0.42f * imm), 0.82f, 1.50f);
  st.waldeyer_tonsil_scale_3d = std::clamp((1.0f - 0.28f * age_u) * (1.0f + 0.35f * imm), 0.68f, 1.40f);
  st.thoracic_duct_diameter_mm = std::clamp(
      (2.85f + 0.35f * (is_male ? 1.0f : 0.0f)) * std::pow(chyle_mult, 0.18f) * (1.0f + 0.24f * td_obs) * h_ratio,
      2.2f, 5.8f);

  // 4. Lymphedema ISL Staging (0-III) & Chylothorax Risk (ISL 2020)
  st.upper_limb_interstitial_mmhg = std::clamp(-2.4f + 12.5f * std::pow(ax_obs, 1.35f) + 0.18f * std::max(0.0f, cvp - 4.0f), -3.0f, 14.0f);
  st.lower_limb_interstitial_mmhg = std::clamp(-2.2f + 14.2f * std::pow(ing_obs, 1.30f) + 0.24f * std::max(0.0f, cvp - 4.0f), -3.0f, 16.0f);
  st.upper_limb_volume_excess_pct = std::clamp(48.0f * std::pow(ax_obs, 1.65f) * (1.0f + 0.18f * age_u), 0.0f, 65.0f);
  st.lower_limb_volume_excess_pct = std::clamp(54.0f * std::pow(ing_obs, 1.55f) * (1.0f + 0.20f * age_u), 0.0f, 75.0f);
  st.upper_limb_isl_stage = classify_isl_stage(st.upper_limb_volume_excess_pct, ax_obs);
  st.lower_limb_isl_stage = classify_isl_stage(st.lower_limb_volume_excess_pct, ing_obs);
  st.chylothorax_risk_01 = std::clamp(td_obs * (0.55f + 0.45f * prand * (0.4f + 0.6f * fat)), 0.0f, 1.0f);

  return st;
}

SentinelDrainageRoute lookup_sentinel_drainage(
    LymphaticPrimarySite site, bool right_side) noexcept {
  SentinelDrainageRoute r{};
  r.site = site;
  const char* side_duct = right_side
      ? "Right Lymphatic Duct -> Right Pirogoff Venous Angle"
      : "Thoracic Duct -> Left Pirogoff Venous Angle";
  switch (site) {
    case LymphaticPrimarySite::BreastLateralQuadrants:
      r.primary_sentinel_station = "Axillary Berg Level I (Anterior Pectoral / Sorgius Node)";
      r.secondary_echelon_station = "Axillary Berg Level II (Central & Rotter) -> Level III (Apical) -> Subclavian Trunk";
      r.terminal_venous_duct = side_duct;
      break;
    case LymphaticPrimarySite::BreastMedialQuadrants:
      r.primary_sentinel_station = "Parasternal (Internal Mammary, 1st-4th Intercostal Spaces)";
      r.secondary_echelon_station = "Bronchomediastinal Trunk & Contralateral Parasternal Anastomosis";
      r.terminal_venous_duct = side_duct;
      break;
    case LymphaticPrimarySite::LungParenchyma:
      r.primary_sentinel_station = "IASLC Station 11 (Interlobar) -> Station 10 (Pulmonary Hilar)";
      r.secondary_echelon_station = "Station 7 (Subcarinal) -> Stations 4R/4L & 2R/2L (Paratracheal) -> Supraclavicular";
      r.terminal_venous_duct = right_side
          ? "Right Lymphatic Duct -> Right Pirogoff Venous Angle"
          : "Thoracic Duct -> Left Pirogoff Venous Angle (lower left lobe may cross to Right)";
      break;
    case LymphaticPrimarySite::StomachPancreas:
      r.primary_sentinel_station = "Perigastric & Celiac Nodes (Left Gastric / Hepatic / Splenic Hilar)";
      r.secondary_echelon_station = "Intestinal Trunk -> Cisterna Chyli -> Thoracic Duct -> Left Supraclavicular (Virchow Node)";
      r.terminal_venous_duct = "Thoracic Duct -> Left Pirogoff Venous Angle";
      r.reaches_virchow_supraclavicular = true;
      break;
    case LymphaticPrimarySite::TestisOrOvary:
      r.primary_sentinel_station = "Para-Aortic & Interaortocaval Lumbar Nodes (L1-L2 Renal Hilum Level)";
      r.secondary_echelon_station = "Left/Right Lumbar Trunks -> Cisterna Chyli -> Thoracic Duct";
      r.terminal_venous_duct = "Thoracic Duct -> Left Pirogoff Venous Angle";
      r.bypasses_superficial_inguinal = true;
      r.reaches_virchow_supraclavicular = true;
      break;
    case LymphaticPrimarySite::ProstateBladderCervix:
      r.primary_sentinel_station = "Obturator & Internal/External Iliac Nodes (Pelvic Brim)";
      r.secondary_echelon_station = "Common Iliac -> Para-Aortic Lumbar Nodes -> Cisterna Chyli";
      r.terminal_venous_duct = "Thoracic Duct -> Left Pirogoff Venous Angle";
      r.bypasses_superficial_inguinal = true;
      break;
    case LymphaticPrimarySite::PerineumVulvaScrotumLowerAnus:
      r.primary_sentinel_station = "Superomedial Superficial Inguinal Nodes (Daseler Zone)";
      r.secondary_echelon_station = "Deep Inguinal (Node of Cloquet) -> External Iliac -> Common Iliac -> Lumbar Trunk";
      r.terminal_venous_duct = "Thoracic Duct -> Left Pirogoff Venous Angle";
      break;
    case LymphaticPrimarySite::FootMedialHallux:
      r.primary_sentinel_station = "Inferomedial/Vertical Superficial Inguinal Nodes (via Anteromedial Great Saphenous Bundle)";
      r.secondary_echelon_station = "Deep Inguinal (Cloquet) -> External/Common Iliac -> Lumbar Trunk -> Cisterna Chyli";
      r.terminal_venous_duct = "Thoracic Duct -> Left Pirogoff Venous Angle";
      break;
    case LymphaticPrimarySite::FootLateralHeel:
      r.primary_sentinel_station = "Popliteal Lymph Nodes (via Posterolateral Small Saphenous Bundle)";
      r.secondary_echelon_station = "Deep Femoral Collectors -> Deep Inguinal (Cloquet) -> External Iliac -> Cisterna Chyli";
      r.terminal_venous_duct = "Thoracic Duct -> Left Pirogoff Venous Angle";
      r.bypasses_superficial_inguinal = true;
      break;
    case LymphaticPrimarySite::HandUlnarDigits:
      r.primary_sentinel_station = "Epitrochlear (Supratrochlear) Nodes proximal to Medial Humeral Epicondyle";
      r.secondary_echelon_station = "Lateral & Central Axillary Nodes -> Apical Axillary -> Subclavian Trunk";
      r.terminal_venous_duct = side_duct;
      break;
    case LymphaticPrimarySite::HandRadialThumb:
      r.primary_sentinel_station = "Deltopectoral (Infraclavicular / Mohrenheim) Nodes along Cephalic Vein";
      r.secondary_echelon_station = "Apical Axillary (Berg Level III) -> Subclavian Trunk (bypasses Epitrochlear)";
      r.terminal_venous_duct = side_duct;
      break;
    case LymphaticPrimarySite::OralCavityTongue:
      r.primary_sentinel_station = "Robbins Level IA (Submental) / IB (Submandibular) -> Level II (Jugulodigastric)";
      r.secondary_echelon_station = "Level III (Jugulo-omohyoid) -> Level IV (Lower Jugular) -> Jugular Trunk";
      r.terminal_venous_duct = side_duct;
      break;
  }
  return r;
}

}  // namespace bs::physiology
