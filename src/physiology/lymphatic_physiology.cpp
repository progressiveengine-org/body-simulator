// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/lymphatic_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  if (!std::isfinite(v)) return lo;
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return clampf(v, 0.0f, 1.0f);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

uint8_t classify_isl_stage(float vol_excess_pct, float obstruction_01) noexcept {
  if (vol_excess_pct >= 40.0f || obstruction_01 >= 0.90f) return 3u;
  if (vol_excess_pct >= 20.0f || obstruction_01 >= 0.62f) return 2u;
  if (vol_excess_pct >= 5.0f || obstruction_01 >= 0.30f) return 1u;
  return 0u;
}

/// Revised Starling-Michel-Weinbaum microvascular filtration balance with nonlinear Landis-Pappenheimer
/// plasma colloid osmotic pressure and Peclet-number glycocalyx washout (Levick & Michel 2010; Curry 2012).
struct StarlingGlycocalyxBalance {
  float capillary_hydrostatic_mmhg = 17.7f;
  float plasma_oncotic_mmhg = 26.6f;
  float subglycocalyx_oncotic_mmhg = 5.3f;
  float reflection_sigma = 0.925f;
  float net_filtration_pressure_mmhg = 0.55f;
  float permeability_lp_mult = 1.0f;
};

StarlingGlycocalyxBalance evaluate_starling_glycocalyx(
    float map_mmhg,
    float cvp_mmhg,
    float albumin_g_dl,
    float mets,
    float immune_01,
    float age_u,
    float age_sen) noexcept {
  StarlingGlycocalyxBalance sb{};

  // Landis-Pappenheimer precapillary-to-postcapillary resistance ratio (R_a / R_v ~ 6.8 at rest,
  // lowering during exercise vasodilation and mild 90y precapillary myogenic attenuation).
  const float ex_log = std::log1p(std::max(0.0f, mets - 1.0f));
  const float ra_rv = clampf(6.85f - 0.45f * ex_log - 0.22f * age_sen, 4.0f, 7.2f);
  const float p_venule = cvp_mmhg + 2.65f + 0.16f * std::max(0.0f, cvp_mmhg - 4.0f);
  sb.capillary_hydrostatic_mmhg = clampf((p_venule * ra_rv + map_mmhg) / (1.0f + ra_rv), 11.0f, 34.0f);

  // Nonlinear Landis-Pappenheimer Gibbs-Donnan plasma colloid osmotic pressure (albumin + globulin).
  // Total protein ~ 1.64 * albumin (~6.89 g/dL at 4.2 g/dL albumin -> ~26.7 mmHg; ~13.5 mmHg at 2.6 g/dL).
  const float total_prot = clampf(albumin_g_dl * 1.64f, 2.8f, 9.2f);
  const float pi_raw = 2.26f * total_prot + 0.172f * total_prot * total_prot +
                       0.009f * total_prot * total_prot * total_prot - 0.18f * age_u;
  sb.plasma_oncotic_mmhg = clampf(pi_raw, 10.5f, 35.0f);

  // Endothelial glycocalyx Staverman reflection coefficient sigma (~0.925 healthy 22y -> ~0.903 at 90y,
  // declining further during inflammatory glycocalyx shedding).
  sb.reflection_sigma = clampf(0.925f - 0.010f * age_u - 0.012f * age_sen - 0.055f * immune_01, 0.78f, 0.94f);
  sb.permeability_lp_mult = 1.0f + 0.06f * age_sen + 0.35f * immune_01;

  // Interstitial hydrostatic pressure and Michel-Weinbaum convective Peclet washout beneath glycocalyx:
  // elevated filtration sweeps interstitial protein away from subglycocalyx clefts (washout buffering).
  const float p_interst = -2.5f + 0.18f * std::max(0.0f, cvp_mmhg - 4.0f);
  const float filtration_excess = std::max(0.0f, (sb.capillary_hydrostatic_mmhg - 17.8f) * 0.12f);
  const float peclet_washout = std::exp(-0.22f * filtration_excess);
  sb.subglycocalyx_oncotic_mmhg = sb.plasma_oncotic_mmhg * 0.205f * peclet_washout;

  const float raw_nfp = (sb.capillary_hydrostatic_mmhg - p_interst) -
                        sb.reflection_sigma * (sb.plasma_oncotic_mmhg - sb.subglycocalyx_oncotic_mmhg);
  sb.net_filtration_pressure_mmhg = std::max(0.15f, raw_nfp);
  return sb;
}

/// Abdominothoracic respiratory bellows pump and skeletal-muscle extrinsic collector pump driving
/// Cisterna Chyli -> Thoracic Duct venous-angle return (Schmid-Schonbein 1990; Breslin et al. 2018).
struct ExtrinsicLymphPump {
  float resp_bellows_mult = 1.0f;     // Intrathoracic negative-pressure + diaphragmatic abdominal compression
  float muscle_pump_mult = 1.0f;      // Limb myofascial skeletal-muscle pump (coupled to METs & SMMI)
  float muscle_integrity_01 = 1.0f;   // Relative skeletal muscle pump reserve (sarcopenia attenuates at 90y)
  float calf_relief_01 = 0.0f;        // Active ambulation clearance of dependent ankle fluid
};

ExtrinsicLymphPump evaluate_respiratory_muscle_pump(
    const BodyGenome& genome,
    float mets,
    float age_u,
    float age_sen,
    bool is_male) noexcept {
  ExtrinsicLymphPump ep{};
  const float ex_log = std::log1p(std::max(0.0f, mets - 1.0f));
  const float exert_w = clampf(static_cast<float>(genome.physiology.metabolic_exertion_w), 60.0f, 1200.0f);
  const float exert_vent = clamp01((exert_w - 85.0f) / 420.0f);

  // Skeletal muscle mass integrity (calf/limb extrinsic pump weakens in geriatric sarcopenia).
  const float smmi = clampf(static_cast<float>(genome.metabolic.skeletal_muscle_mass_index), 4.5f, 14.0f);
  const float smmi_ref = is_male ? 9.2f : 7.6f;
  ep.muscle_integrity_01 = clampf((smmi / smmi_ref) * (1.0f - 0.14f * age_sen), 0.50f, 1.25f);

  // Respiratory thoracic bellows: inspiratory pleural suction + diaphragmatic compression of Cisterna Chyli
  // increases with ventilatory effort and attenuates modestly with 90y chest-wall stiffening.
  const float resp_sen_atten = 1.0f - 0.06f * age_u - 0.09f * age_sen;
  ep.resp_bellows_mult = (1.0f + 0.16f * ex_log + 0.12f * exert_vent) * resp_sen_atten;

  // Skeletal-muscle pump amplifies peripheral collector transport strongly during ambulation/exercise.
  ep.muscle_pump_mult = 1.0f + (0.24f * ex_log + 0.14f * exert_vent) * ep.muscle_integrity_01;

  // Dependent ankle edema clearance rises rapidly once rhythmic walking/calf contraction begins (METs > 1.3).
  ep.calf_relief_01 = clamp01(std::log1p(std::max(0.0f, mets - 1.25f)) / 1.15f) *
                      clampf(ep.muscle_integrity_01, 0.55f, 1.15f);
  return ep;
}

float upright_hydrostatic_load(PosePreset pose) noexcept {
  // Dependent ankle gravitational hydrostatic column weight (0 supine/microgravity, 1 standing).
  switch (pose) {
    case PosePreset::Standing:
      return 1.0f;
    case PosePreset::Sitting:
      return 0.78f;
    case PosePreset::CustomDynamic:
      return 0.55f;
    case PosePreset::LyingSupine:
    case PosePreset::LyingProne:
    case PosePreset::Lithotomy:
      return 0.06f;
    case PosePreset::MicrogravityNeutral:
      return 0.0f;
  }
  return 0.5f;
}

}  // namespace

LymphaticPhysiologyState evaluate_lymphatic_physiology(
    const BodyGenome& genome,
    const LymphaticPhysiologyInput& in) noexcept {
  LymphaticPhysiologyState st{};
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float height_m = clampf(static_cast<float>(genome.height_m), 1.40f, 2.20f);
  const float h_ratio = clampf(height_m / (is_male ? 1.78f : 1.74f), 0.78f, 1.28f);

  // Continuous aging ramps: strictly 0.0f at <=23y young baseline, resolving 85y -> 90y -> 95y.
  const float age_u = clamp01((age - 23.0f) / 62.0f);
  const float age_sen = smoothstep01(60.0f, 92.0f, age);

  const float map = clampf(in.map_mmhg, 50.0f, 160.0f);
  const float cvp = clampf(in.central_venous_pressure_mmhg, 0.0f, 22.0f);
  // Honor explicit `in.plasma_albumin_g_dl`; fall back to genome serum albumin only if customized away from 42 g/L.
  float raw_alb = in.plasma_albumin_g_dl;
  if (std::fabs(in.plasma_albumin_g_dl - 4.2f) < 1e-4f &&
      std::fabs(genome.metabolic.serum_albumin_g_L - 42.0) > 0.1) {
    raw_alb = static_cast<float>(genome.metabolic.serum_albumin_g_L) * 0.1f;
  }
  const float alb = clampf(raw_alb, 1.8f, 5.5f);
  const float prand = clamp01(in.prandial_state_01);
  const float fat = clamp01(in.meal_fat_fraction_01);
  const float mets = clampf(in.exercise_mets, 1.0f, 18.0f);
  const float imm = clamp01(in.immune_activation_01);
  const float ax_obs = clamp01(in.axillary_obstruction_01);
  const float ing_obs = clamp01(in.inguinal_obstruction_01);
  const float td_obs = clamp01(in.thoracic_duct_obstruction_01);
  const float elastin = clampf(static_cast<float>(genome.ecm.elastin_factor), 0.25f, 1.50f);

  // 1. Revised Starling-Michel-Weinbaum Capillary Filtration Balance & 3-Component Guyton Safety Factor
  const StarlingGlycocalyxBalance sb = evaluate_starling_glycocalyx(map, cvp, alb, mets, imm, age_u, age_sen);
  st.capillary_hydrostatic_mmhg = sb.capillary_hydrostatic_mmhg;
  st.plasma_oncotic_mmhg = sb.plasma_oncotic_mmhg;
  st.net_filtration_pressure_mmhg = sb.net_filtration_pressure_mmhg;

  const ExtrinsicLymphPump pump = evaluate_respiratory_muscle_pump(genome, mets, age_u, age_sen, is_male);

  // Intrinsic lymphangion smooth-muscle senescence (Zolla et al. 2015: loss of collecting-vessel
  // glycocalyx, eNOS/NO pump modulation, and valve leaflet elastin competence from 22y to 90y).
  const float pump_senescence = clampf(1.0f - 0.22f * age_u - 0.11f * age_sen, 0.58f, 1.0f);

  // Guyton 3-component interstitial edema safety factor (~17.2 mmHg healthy 22y -> ~13.0 mmHg at 90y):
  //   (a) Interstitial compliance/pressure buffer (~3.0 mmHg)
  //   (b) Maximal intrinsic + extrinsic lymphatic drainage reserve (~7.2 mmHg)
  //   (c) Subglycocalyx interstitial protein washout buffer (~7.0 mmHg)
  const float sf_tissue = 3.0f * (1.0f - 0.14f * age_u - 0.10f * age_sen) * (0.76f + 0.24f * elastin);
  const float sf_lymph = 7.2f * pump_senescence * clampf(0.88f + 0.12f * pump.resp_bellows_mult, 0.80f, 1.18f);
  const float sf_washout = 7.0f * clampf((sb.plasma_oncotic_mmhg * sb.reflection_sigma) / (26.6f * 0.925f), 0.28f, 1.35f);
  const float cvp_load_pen = 0.68f * std::max(0.0f, cvp - 4.0f);
  const float hypoalb_pen = 0.24f * std::max(0.0f, 26.5f - sb.plasma_oncotic_mmhg);
  st.edema_safety_factor_mmhg = clampf(sf_tissue + sf_lymph + sf_washout - cvp_load_pen - hypoalb_pen, 3.0f, 22.0f);

  // 2. Whole-Body Lymph Formation, Respiratory/Muscle-Pump Thoracic Return & Postprandial Chyle Surge
  const float basal_l_day = (is_male ? 3.20f : 2.85f) * std::pow(h_ratio, 1.45f) * (1.0f - 0.12f * age_u - 0.05f * age_sen);
  // Saturating Guyton filtration-to-lymph recruitment curve coupled to intrinsic lymphangion capacity:
  // elevated filtration recruits flow smoothly, but senescent lymphangion vessels saturate earlier
  // (filtration-clearance mismatch driving mild dependent ankle fluid accumulation at 90y).
  const float nfp_ratio = st.net_filtration_pressure_mmhg / 0.52f;
  const float filt_recruit = (nfp_ratio >= 1.0f)
      ? (1.0f + 0.58f * std::tanh((nfp_ratio - 1.0f) / 1.85f))
      : clampf(0.55f + 0.45f * nfp_ratio, 0.65f, 1.0f);
  const float filt_drive = clampf(filt_recruit * sb.permeability_lp_mult, 0.65f, 2.35f);
  const float lymph_transport_cap = 0.52f + 0.48f * pump_senescence;
  // Combined extrinsic pump drive (respiratory bellows + skeletal-muscle collector pumping)
  const float extrinsic_pump_mult = 0.52f * pump.resp_bellows_mult + 0.48f * pump.muscle_pump_mult;
  const float chyle_mult = 1.0f + prand * (1.15f + 1.85f * fat);
  // Venous-angle outflow Starling resistor: elevated CVP directly opposes Pirogoff venous-angle emptying
  const float cvp_brake = clampf(
      1.0f - (0.035f + 0.008f * age_sen) * std::max(0.0f, cvp - 5.5f), 0.40f, 1.0f);
  const float td_patency = clampf(1.0f - 0.68f * td_obs, 0.20f, 1.0f);

  const float non_chyle_l_day = basal_l_day * filt_drive * lymph_transport_cap * extrinsic_pump_mult * cvp_brake;
  const float intestinal_extra_l_day = basal_l_day * 0.92f * (chyle_mult - 1.0f) * cvp_brake;
  st.total_lymph_flow_l_day = clampf(non_chyle_l_day + intestinal_extra_l_day, 1.1f, 12.8f);

  // Asymmetric watershed (Hematti & Mehran 2011): ~78% of basal lymph + 100% of GI intestinal chyle
  // traverses Cisterna Chyli -> Thoracic Duct (boosted by abdominothoracic respiratory bellows suction),
  // while ~22% (right head/neck, right upper limb, right hemithorax) empties via Right Lymphatic Duct.
  const float td_resp_share = clampf(0.78f + 0.025f * (pump.resp_bellows_mult - 1.0f), 0.75f, 0.82f);
  const float td_l_day = (non_chyle_l_day * td_resp_share + intestinal_extra_l_day) * td_patency;
  const float rd_l_day = non_chyle_l_day * (1.0f - td_resp_share);
  st.thoracic_duct_flow_ml_hr = (td_l_day * 1000.0f) / 24.0f;
  st.right_duct_flow_ml_hr = (rd_l_day * 1000.0f) / 24.0f;

  // Regional 8-basin Suami lymphosome flow partitioning (coupled to muscle-pump extremity return)
  const float non_chyle_ml_hr = (non_chyle_l_day * 1000.0f) / 24.0f;
  const float chyle_extra_ml_hr = (intestinal_extra_l_day * 1000.0f) / 24.0f;
  const float limb_muscle_ratio = clampf(pump.muscle_pump_mult / std::max(0.5f, extrinsic_pump_mult), 0.82f, 1.25f);
  const float lower_limb_age_stasis = 1.0f - 0.10f * age_sen * upright_hydrostatic_load(genome.initial_pose) *
                                                 (1.0f - 0.70f * pump.calf_relief_01);
  st.basins.head_neck_ml_hr = non_chyle_ml_hr * 0.115f;
  st.basins.right_upper_limb_ml_hr = non_chyle_ml_hr * 0.062f * limb_muscle_ratio * (1.0f - 0.55f * ax_obs);
  st.basins.left_upper_limb_ml_hr = non_chyle_ml_hr * 0.062f * limb_muscle_ratio * (1.0f - 0.55f * ax_obs);
  st.basins.thorax_lungs_breast_ml_hr = non_chyle_ml_hr * 0.156f;
  st.basins.gi_mesenteric_chyle_ml_hr = non_chyle_ml_hr * 0.320f + chyle_extra_ml_hr;
  st.basins.abdominopelvic_retroperitoneal_ml_hr = non_chyle_ml_hr * 0.135f;
  st.basins.right_lower_limb_ml_hr =
      non_chyle_ml_hr * 0.075f * limb_muscle_ratio * lower_limb_age_stasis * (1.0f - 0.60f * ing_obs);
  st.basins.left_lower_limb_ml_hr =
      non_chyle_ml_hr * 0.075f * limb_muscle_ratio * lower_limb_age_stasis * (1.0f - 0.60f * ing_obs);

  // Postprandial chylomicron triglyceride surge (Tso & Balint 1986)
  st.chyle_triglyceride_mg_dl = 58.0f + prand * (420.0f + 1080.0f * fat);
  st.chyle_opacity_01 = clampf(0.10f + 0.85f * prand * (0.45f + 0.55f * fat), 0.08f, 0.98f);

  // 3. Lymphangion Peristalsis, Pumping Mechanics & Regional Node Morphometry (Zawieja 2009; Zolla 2015)
  const float max_obs = std::max({ax_obs, ing_obs, td_obs});
  st.lymphangion_rate_bpm = clampf(
      (8.4f * pump_senescence) + 1.8f * std::log1p(mets - 1.0f) + 1.4f * prand - 1.6f * max_obs,
      3.4f, 16.0f);
  st.lymphangion_ejection_fraction_01 = clampf(
      0.66f * (1.0f - 0.21f * age_u - 0.09f * age_sen) * (1.0f - 0.45f * max_obs), 0.16f, 0.74f);
  st.lymphangion_systolic_mmhg = clampf(
      21.5f * (1.0f - 0.13f * age_u - 0.06f * age_sen) + 3.5f * std::log1p(mets - 1.0f) + 31.0f * max_obs,
      12.0f, 58.0f);

  st.total_lymph_node_count_est = (is_male ? 640.0f : 610.0f) * (1.0f - 0.11f * age_u - 0.04f * age_sen);
  st.node_scale_3d = clampf((1.0f - 0.13f * age_u - 0.03f * age_sen) * (1.0f + 0.42f * imm), 0.82f, 1.50f);
  st.waldeyer_tonsil_scale_3d = clampf((1.0f - 0.27f * age_u - 0.05f * age_sen) * (1.0f + 0.35f * imm), 0.66f, 1.40f);
  st.thoracic_duct_diameter_mm = clampf(
      (2.85f + 0.35f * (is_male ? 1.0f : 0.0f)) * std::pow(chyle_mult, 0.18f) *
          (1.0f + 0.24f * td_obs + 0.05f * std::max(0.0f, pump.resp_bellows_mult - 1.0f)) * h_ratio,
      2.2f, 5.8f);

  // 4. Lymphedema ISL Staging (0-III), Mild 90y Dependent Ankle Edema Susceptibility & Chylothorax Risk
  // Upright gravitational hydrostatic column (~85 mmHg ankle venous pressure when standing) combined
  // with 90y venous-valve compliance loss, glycocalyx thinning, and calf-pump senescence produces a
  // mild, posture- and walking-reversible dependent ankle fluid susceptibility in 85-95y nonagenarians
  // (strictly 0.0% at <=60y and <5% sub-ISL-Stage-1 in healthy 90y, crossing higher under CHF/hypoalbuminemia).
  const float upright_w = upright_hydrostatic_load(genome.initial_pose);
  const float col_h_scale = clampf(height_m / 1.70f, 0.82f, 1.28f);
  const float safety_erosion_01 = clamp01((15.0f - st.edema_safety_factor_mmhg) / 10.0f);
  const float sen_ankle_drive =
      age_sen * upright_w * col_h_scale * (1.0f - 0.72f * pump.calf_relief_01) *
      (1.0f + 0.35f * safety_erosion_01);
  // Systemic transudative dependent edema (e.g., CHF high CVP + hypoalbuminemia) when safety margin collapses
  const float systemic_edema_pct =
      clampf(std::max(0.0f, 10.5f - st.edema_safety_factor_mmhg) * 1.15f * (0.45f + 0.55f * upright_w),
             0.0f, 18.0f);
  const float mild_90y_ankle_vol_pct = 3.2f * sen_ankle_drive;
  const float mild_90y_ankle_pif_mmhg = 1.95f * sen_ankle_drive;

  st.upper_limb_interstitial_mmhg = clampf(
      -2.4f + 12.5f * std::pow(ax_obs, 1.35f) + 0.18f * std::max(0.0f, cvp - 4.0f), -3.0f, 14.0f);
  st.lower_limb_interstitial_mmhg = clampf(
      -2.2f + 14.2f * std::pow(ing_obs, 1.30f) + 0.24f * std::max(0.0f, cvp - 4.0f) + mild_90y_ankle_pif_mmhg,
      -3.0f, 16.0f);
  st.upper_limb_volume_excess_pct = clampf(
      48.0f * std::pow(ax_obs, 1.65f) * (1.0f + 0.18f * age_u + 0.06f * age_sen), 0.0f, 65.0f);
  st.lower_limb_volume_excess_pct = clampf(
      54.0f * std::pow(ing_obs, 1.55f) * (1.0f + 0.20f * age_u + 0.08f * age_sen) +
          mild_90y_ankle_vol_pct + systemic_edema_pct,
      0.0f, 75.0f);
  st.upper_limb_isl_stage = classify_isl_stage(st.upper_limb_volume_excess_pct, ax_obs);
  st.lower_limb_isl_stage = classify_isl_stage(st.lower_limb_volume_excess_pct, ing_obs);
  st.chylothorax_risk_01 = clamp01(td_obs * (0.55f + 0.45f * prand * (0.4f + 0.6f * fat)));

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
