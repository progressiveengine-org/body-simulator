// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/lymphatic_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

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

  // 1. Revised Starling-Michel capillary filtration balance (Levick & Michel 2010):
  // Baseline supine adult Pc (~17.5), Pi (-2.5), pi_c (~26.7), pi_subglyc (~5.2), sigma=0.92 => NFP ~ 0.55 mmHg!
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

  const float non_chyle_l_day = basal_l_day * filt_drive * exercise_mult * cvp_brake;
  const float intestinal_extra_l_day = basal_l_day * 0.92f * (chyle_mult - 1.0f) * cvp_brake;
  st.total_lymph_flow_l_day = std::clamp(non_chyle_l_day + intestinal_extra_l_day, 1.1f, 12.5f);

  // ~78% of basal lymph + 100% of intestinal chyle drains through Cisterna Chyli -> Thoracic Duct!
  const float td_l_day = non_chyle_l_day * 0.78f + intestinal_extra_l_day;
  const float rd_l_day = non_chyle_l_day * 0.22f;
  st.thoracic_duct_flow_ml_hr = (td_l_day * 1000.0f) / 24.0f;
  st.right_duct_flow_ml_hr = (rd_l_day * 1000.0f) / 24.0f;

  // Postprandial chylomicron triglyceride surge (Tso & Balint 1986)
  st.chyle_triglyceride_mg_dl = 58.0f + prand * (420.0f + 1080.0f * fat);
  st.chyle_opacity_01 = std::clamp(0.10f + 0.85f * prand * (0.45f + 0.55f * fat), 0.08f, 0.98f);

  // 3. Lymphangion peristalsis & regional node scale
  st.lymphangion_rate_bpm = std::clamp((8.4f * pump_senescence) + 1.8f * std::log1p(mets - 1.0f) + 1.4f * prand, 4.0f, 16.0f);
  st.total_lymph_node_count_est = (is_male ? 640.0f : 610.0f) * (1.0f - 0.12f * age_u);
  st.node_scale_3d = std::clamp((1.0f - 0.14f * age_u) * (1.0f + 0.42f * imm), 0.82f, 1.50f);
  st.thoracic_duct_diameter_mm = std::clamp((2.85f + 0.35f * (is_male ? 1.0f : 0.0f)) * std::pow(chyle_mult, 0.18f) * h_ratio, 2.2f, 5.2f);
  return st;
}

}  // namespace bs::physiology
