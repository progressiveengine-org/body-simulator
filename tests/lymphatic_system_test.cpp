// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "anatomy/lymphatic_system.h"
#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/vascular_system.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/lymphatic_physiology.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, msg);
    ++g_failures;
  }
}

#define BS_CHECK(cond, msg) check((cond), (msg), __LINE__)

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;

  // 1. Clinical Starling, 8-Basin Suami Partitioning, ISL Lymphedema & Sentinel Oncology Staging
  const auto base = evaluate_lymphatic_physiology(f23, {});
  LymphaticPhysiologyInput fed_in{};
  fed_in.prandial_state_01 = 0.90f;
  fed_in.meal_fat_fraction_01 = 0.70f;
  const auto fed = evaluate_lymphatic_physiology(f23, fed_in);

  LymphaticPhysiologyInput alnd_in{};
  alnd_in.axillary_obstruction_01 = 0.78f;
  const auto alnd = evaluate_lymphatic_physiology(f23, alnd_in);

  LymphaticPhysiologyInput ing_in{};
  ing_in.inguinal_obstruction_01 = 0.92f;
  const auto ing = evaluate_lymphatic_physiology(f23, ing_in);

  LymphaticPhysiologyInput td_blk_in{};
  td_blk_in.thoracic_duct_obstruction_01 = 0.85f;
  td_blk_in.prandial_state_01 = 0.85f;
  td_blk_in.meal_fat_fraction_01 = 0.65f;
  const auto td_blk = evaluate_lymphatic_physiology(f23, td_blk_in);

  const auto aged = evaluate_lymphatic_physiology(f85, {});

  const float basin_sum_ml_hr =
      base.basins.head_neck_ml_hr + base.basins.right_upper_limb_ml_hr + base.basins.left_upper_limb_ml_hr +
      base.basins.thorax_lungs_breast_ml_hr + base.basins.gi_mesenteric_chyle_ml_hr +
      base.basins.abdominopelvic_retroperitoneal_ml_hr + base.basins.right_lower_limb_ml_hr +
      base.basins.left_lower_limb_ml_hr;

  std::printf("[lymph5c_test] F23 Base: Flow=%.2f L/d (Basins=%.1f mL/h), EF=%.2f, Psyst=%.1f mmHg, TonsilSc=%.2f -> F85=%.2f\n",
              base.total_lymph_flow_l_day, basin_sum_ml_hr, base.lymphangion_ejection_fraction_01,
              base.lymphangion_systolic_mmhg, base.waldeyer_tonsil_scale_3d, aged.waldeyer_tonsil_scale_3d);
  std::printf("[lymph5c_test] Obstruction: ALND_UL_Vol=+%.1f%% (ISL %u), Ing_LL_Vol=+%.1f%% (ISL %u), TD_ChylothoraxRisk=%.2f\n",
              alnd.upper_limb_volume_excess_pct, static_cast<unsigned>(alnd.upper_limb_isl_stage),
              ing.lower_limb_volume_excess_pct, static_cast<unsigned>(ing.lower_limb_isl_stage),
              td_blk.chylothorax_risk_01);

  BS_CHECK(basin_sum_ml_hr >= 85.0f && basin_sum_ml_hr <= 165.0f,
           "8-basin Suami regional flows sum to physiological fasting mL/hr");
  BS_CHECK(fed.basins.gi_mesenteric_chyle_ml_hr > base.basins.gi_mesenteric_chyle_ml_hr * 2.5f,
           "Postprandial chyle surge selectively elevates GI/mesenteric basin flow");
  BS_CHECK(alnd.upper_limb_isl_stage >= 2u && alnd.upper_limb_volume_excess_pct >= 20.0f &&
           alnd.lymphangion_systolic_mmhg > base.lymphangion_systolic_mmhg + 15.0f,
           "Axillary obstruction elevates lymphangion systolic pressure and induces ISL Stage >= 2 upper limb lymphedema");
  BS_CHECK(ing.lower_limb_isl_stage == 3u && ing.lower_limb_volume_excess_pct >= 40.0f,
           "Severe inguinal obstruction induces ISL Stage 3 lower limb lymphedema");
  BS_CHECK(td_blk.chylothorax_risk_01 >= 0.70f && td_blk.thoracic_duct_diameter_mm > base.thoracic_duct_diameter_mm,
           "Thoracic duct obstruction dilates duct and raises postprandial chylothorax risk");
  BS_CHECK(aged.waldeyer_tonsil_scale_3d < base.waldeyer_tonsil_scale_3d &&
           aged.lymphangion_ejection_fraction_01 < base.lymphangion_ejection_fraction_01,
           "Adult aging involutes Waldeyer tonsils and reduces lymphangion ejection fraction");

  // Sentinel oncology drainage routes (clinical landmarks)
  const auto r_gonad  = lookup_sentinel_drainage(LymphaticPrimarySite::TestisOrOvary, false);
  const auto r_heel   = lookup_sentinel_drainage(LymphaticPrimarySite::FootLateralHeel, false);
  const auto r_stom   = lookup_sentinel_drainage(LymphaticPrimarySite::StomachPancreas, false);
  const auto r_breast = lookup_sentinel_drainage(LymphaticPrimarySite::BreastLateralQuadrants, true);
  const auto r_ulnar  = lookup_sentinel_drainage(LymphaticPrimarySite::HandUlnarDigits, false);
  const auto r_radial = lookup_sentinel_drainage(LymphaticPrimarySite::HandRadialThumb, false);
  BS_CHECK(r_gonad.bypasses_superficial_inguinal && r_gonad.primary_sentinel_station.find("Para-Aortic") != std::string::npos,
           "Testis/Ovary drains directly to Para-Aortic L1-L2 bypassing superficial inguinal nodes");
  BS_CHECK(r_heel.bypasses_superficial_inguinal && r_heel.primary_sentinel_station.find("Popliteal") != std::string::npos,
           "Lateral heel drains via Small Saphenous bundle to Popliteal sentinel nodes");
  BS_CHECK(r_stom.reaches_virchow_supraclavicular,
           "Gastric/Pancreatic lymphatics reach Left Supraclavicular Virchow node via Thoracic Duct");
  BS_CHECK(r_breast.terminal_venous_duct.find("Right Lymphatic Duct") != std::string::npos,
           "Right breast drains via Right Lymphatic Duct into Right Pirogoff Venous Angle");
  BS_CHECK(r_ulnar.primary_sentinel_station.find("Epitrochlear") != std::string::npos &&
           r_radial.primary_sentinel_station.find("Deltopectoral") != std::string::npos,
           "Ulnar hand drains via Epitrochlear while Radial thumb drains via Deltopectoral nodes");

  // 2. Load OpenSkeleton SSM & OrganAtlas, verify standalone 6-layer morph=1, rig=1 topology across F23/M25/F85
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  OsteologySsmModel ssm;
  BS_CHECK(ssm.load(ssm_path), "OpenSkeleton SSM must load");
  OrganAtlas::register_search_dir_from_file(ssm_path);

  auto sk_f23 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f23, derive_dimorphism_profile(f23), true, 0.0f);
  auto sk_m25 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, m25, derive_dimorphism_profile(m25), true, 0.0f);
  auto sk_f85 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f85, derive_dimorphism_profile(f85), true, 0.0f);

  LymphaticSystemOptions lopt{};
  const auto rf = attach_lymphatic_system_to_skeleton(sk_f23, f23, lopt);
  const auto rm = attach_lymphatic_system_to_skeleton(sk_m25, m25, lopt);
  const auto ra = attach_lymphatic_system_to_skeleton(sk_f85, f85, lopt);
  const auto cf = audit_lymphatic_system_continuity(sk_f23);
  const auto cm = audit_lymphatic_system_continuity(sk_m25);

  std::printf("[lymph5c_test] Standalone 3D: Layers=%zu, Nodes=%zu, MALT=%zu, Vessels=%zu, Verts=%zu, Tris=%zu, Pushes=%zu\n",
              rf.layers_built, rf.lymph_nodes_built, rf.malt_structures_built, rf.collecting_vessels_built,
              rf.total_vertices_added, rf.total_triangles_added, rf.bone_clearance_pushes);
  std::printf("[lymph5c_test] Continuity F23: TD_span=%.0fmm, Cisterna=%.0fmm, HandGap=%.1fmm, FootGap=%.1fmm, BonePen=%zu (M25=%zu)\n",
              cf.thoracic_duct_span_mm, cf.cisterna_chyli_span_mm,
              cf.hand_collector_reach_gap_mm, cf.foot_collector_reach_gap_mm,
              cf.bone_penetration_verts, cm.bone_penetration_verts);

  BS_CHECK(rf.layers_built == 6u, "Phase 5C must synthesize all 6 individually pickable Lymph_* layers");
  BS_CHECK(rf.lymph_nodes_built >= 150u, "Phase 5C full body must synthesize >= 150 encapsulated regional lymph nodes");
  BS_CHECK(rf.malt_structures_built >= 10u, "Waldeyer tonsillar ring + Peyer/appendiceal MALT must be synthesized");
  BS_CHECK(rf.collecting_vessels_built >= 70u, "Phase 5C must synthesize >= 70 valved collecting ducts & vessels");
  BS_CHECK(cf.valid && cf.thoracic_duct_span_mm >= 320.0f, "Thoracic Duct must span >= 320 mm from Cisterna Chyli to Pirogoff");
  BS_CHECK(cf.cisterna_chyli_span_mm >= 25.0f, "Cisterna Chyli retroperitoneal ampulla must span >= 25 mm");
  BS_CHECK(cf.hand_collector_reach_gap_mm < 15.0f, "Upper limb collectors must reach distal hand phalanges (< 15 mm)");
  BS_CHECK(cf.foot_collector_reach_gap_mm < 15.0f, "Lower limb collectors must reach pedal phalanges (< 15 mm)");
  BS_CHECK(cf.bone_penetration_verts == 0u && cm.bone_penetration_verts == 0u,
           "Zero cortical bone penetrations across F23 & M25 full-body lymphatic systems");
  BS_CHECK(rf.total_vertices_added == rm.total_vertices_added && rf.total_vertices_added == ra.total_vertices_added &&
           rf.total_triangles_added == rm.total_triangles_added && rf.total_triangles_added == ra.total_triangles_added,
           "Phase 5C Lymphatic System must preserve exact morph=1, rig=1 topology across F23/M25/F85");

  // 3. Full Live Integration Bridge Test (Phase 4 Lungs/Liver/Spleen/Kidneys/Bladder/Pirogoff + Phase 5A Vascular + Phase 5C Lymph!)
  auto sk_live = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f23, derive_dimorphism_profile(f23), true, 0.0f);
  (void)attach_respiratory_organs_to_skeleton(sk_live, f23, {});
  (void)attach_hepatobiliary_organs_to_skeleton(sk_live, f23, {});
  (void)attach_renal_organs_to_skeleton(sk_live, f23, {});
  (void)attach_lymphatic_organs_to_skeleton(sk_live, f23, {});  // Loads BP3D MRI Pirogoff Venous Angles!
  VascularBuildOptions vopt{};
  vopt.include_core_aorta_cava_trunks = true;
  (void)attach_systemic_vascular_to_skeleton(sk_live, f23, vopt);

  LymphaticSystemOptions lopt_live{};
  lopt_live.physio_in.prandial_state_01 = 0.85f;
  const auto rl = attach_lymphatic_system_to_skeleton(sk_live, f23, lopt_live);
  const auto cl = audit_lymphatic_system_continuity(sk_live);

  std::printf("[lymph5c_test] Live Bridges: L_Pirogoff=%.2fmm, R_Pirogoff=%.2fmm, Lung=%.2fmm, Spleen=%.2fmm, Kidney=%.2fmm, Bladder=%.2fmm\n",
              cl.left_pirogoff_gap_mm, cl.right_pirogoff_gap_mm, cl.lung_hilum_gap_mm,
              cl.spleen_hilum_gap_mm, cl.kidney_hilum_gap_mm, cl.bladder_pelvic_gap_mm);

  BS_CHECK(rl.bridged_live_pirogoff_veins && cl.left_pirogoff_gap_mm < 5.0f && cl.right_pirogoff_gap_mm < 5.0f,
           "Thoracic Duct & Right Lymphatic Duct must plug directly into Left & Right Pirogoff Venous Angles (< 5 mm)");
  BS_CHECK(rl.bridged_live_lungs_hilum && cl.lung_hilum_gap_mm < 15.0f,
           "IASLC Station 10/11 pulmonary hilar nodes must bridge live Phase 4 Lungs (< 15 mm)");
  BS_CHECK(rl.bridged_live_spleen_liver && cl.spleen_hilum_gap_mm < 15.0f,
           "Splenic hilar lymph nodes must bridge live Phase 4 Spleen (< 15 mm)");
  BS_CHECK(rl.bridged_live_kidneys_pelvis && cl.kidney_hilum_gap_mm < 15.0f && cl.bladder_pelvic_gap_mm < 18.0f,
           "Renal hilar & paravesical pelvic lymphatics must bridge live Phase 4 Kidneys & Bladder");
  // Also confirm postprandial mode keeps exact identical topology to fasting standalone!
  BS_CHECK(rl.total_vertices_added == rf.total_vertices_added && rl.total_triangles_added == rf.total_triangles_added,
           "Live organ-bridged & postprandial Phase 5C topology must match standalone 1:1 (morph=1, rig=1)");

  if (g_failures == 0) {
    std::printf("[PASS] bs_lymphatic_system_test (Phase 5C Full-Body 6-Layer Lymphatic & MALT System, %zu Nodes, %zu Vessels, morph=1, rig=1)\n",
                rf.lymph_nodes_built, rf.collecting_vessels_built);
  }
  return g_failures ? 1 : 0;
}
