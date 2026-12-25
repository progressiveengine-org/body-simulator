// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_ssm.h"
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

  // 1. Clinical Adult Starling-Michel & Lymphatic Physiology Verification (18-95y)
  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;

  const auto fast = evaluate_lymphatic_physiology(f23, {});
  LymphaticPhysiologyInput post_in{};
  post_in.prandial_state_01 = 0.95f;
  post_in.meal_fat_fraction_01 = 0.65f;
  const auto post = evaluate_lymphatic_physiology(f23, post_in);

  LymphaticPhysiologyInput chf_in{};
  chf_in.central_venous_pressure_mmhg = 16.0f;
  chf_in.plasma_albumin_g_dl = 2.6f;
  const auto chf = evaluate_lymphatic_physiology(f23, chf_in);

  const auto aged = evaluate_lymphatic_physiology(f85, {});

  std::printf("[lymph_test] F23 Fasting: Flow=%.2f L/d (TD=%.0f + RD=%.0f mL/h), ChyleTG=%.0f mg/dL, Rate=%.1f/m, Safety=%.1f mmHg\n",
              fast.total_lymph_flow_l_day, fast.thoracic_duct_flow_ml_hr, fast.right_duct_flow_ml_hr,
              fast.chyle_triglyceride_mg_dl, fast.lymphangion_rate_bpm, fast.edema_safety_factor_mmhg);
  std::printf("[lymph_test] F23 Postprandial Fat Meal: Flow=%.2f L/d (TD=%.0f mL/h), ChyleTG=%.0f mg/dL (opacity=%.2f)\n",
              post.total_lymph_flow_l_day, post.thoracic_duct_flow_ml_hr,
              post.chyle_triglyceride_mg_dl, post.chyle_opacity_01);
  std::printf("[lymph_test] F85 Senescence: Rate=%.1f->%.1f/m, Safety=%.1f mmHg | HighCVP+HypoAlb Safety=%.1f mmHg\n",
              fast.lymphangion_rate_bpm, aged.lymphangion_rate_bpm, aged.edema_safety_factor_mmhg,
              chf.edema_safety_factor_mmhg);

  BS_CHECK(fast.total_lymph_flow_l_day >= 2.0f && fast.total_lymph_flow_l_day <= 4.2f,
           "Adult fasting lymph flow in physiological 2.0-4.2 L/day range");
  BS_CHECK(fast.thoracic_duct_flow_ml_hr > fast.right_duct_flow_ml_hr * 2.8f,
           "Thoracic Duct carries ~75-80% of whole-body lymph return");
  BS_CHECK(fast.edema_safety_factor_mmhg >= 14.0f && fast.edema_safety_factor_mmhg <= 20.0f,
           "Healthy Guyton interstitial edema safety factor ~17 mmHg");
  BS_CHECK(post.thoracic_duct_flow_ml_hr > fast.thoracic_duct_flow_ml_hr * 1.8f &&
           post.chyle_triglyceride_mg_dl > 500.0f && post.chyle_opacity_01 > 0.65f,
           "Postprandial fatty meal drives intestinal lacteal milky chyle surge");
  BS_CHECK(chf.edema_safety_factor_mmhg < fast.edema_safety_factor_mmhg - 6.0f,
           "Elevated CVP + hypoalbuminemia erodes Guyton edema safety margin");
  BS_CHECK(aged.lymphangion_rate_bpm < fast.lymphangion_rate_bpm,
           "Lymphangion contraction rate declines with adult aging (23y -> 85y)");

  // 2. Load OpenSkeleton SSM & OrganAtlas (ALL 8/8 Phase 4 Waves!)
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  OsteologySsmModel ssm;
  BS_CHECK(ssm.load(ssm_path), "OpenSkeleton SSM must load");
  OrganAtlas::register_search_dir_from_file(ssm_path);

  auto sk_f23 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f23, derive_dimorphism_profile(f23), true, 0.0f);
  auto sk_m25 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, m25, derive_dimorphism_profile(m25), true, 0.0f);
  auto sk_f85 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f85, derive_dimorphism_profile(f85), true, 0.0f);

  LymphaticOrganOptions lopt{};
  const auto rf = attach_lymphatic_organs_to_skeleton(sk_f23, f23, lopt);
  const auto rm = attach_lymphatic_organs_to_skeleton(sk_m25, m25, lopt);
  const auto ra = attach_lymphatic_organs_to_skeleton(sk_f85, f85, lopt);

  const auto ana_f23 = audit_lymphatic_anatomy(sk_f23, f23);
  const auto clr_f23 = audit_lymphatic_bone_clearance(sk_f23, 1.5f, true);
  const auto clr_m25 = audit_lymphatic_bone_clearance(sk_m25, 1.5f, true);

  std::printf("[lymph_test] F23 3D: TD_span=%.0fmm, L_VA_gap=%.2fmm, R_VA_gap=%.2fmm, Nodes=%zu, Chains=%zu, VesVol=%.1f, NodVol=%.1f | BonePen=%zu/%zu\n",
              ana_f23.thoracic_duct_length_mm, ana_f23.thoracic_duct_to_left_venous_gap_mm,
              ana_f23.right_duct_to_right_venous_gap_mm, rf.lymph_nodes_built,
              ana_f23.regional_node_chains_present, ana_f23.lymphatic_vessel_volume_cm3,
              ana_f23.lymph_node_volume_cm3, clr_f23.penetrating_verts, clr_f23.total_organ_verts);

  BS_CHECK(rf.used_mri_atlas, "Wave 8 must load BP3D MRI Internal Jugular & Subclavian Venous Angles");
  BS_CHECK(rf.lymph_nodes_built >= 70u, "Complete lymphatic tree must synthesize >= 70 regional bean-shaped lymph nodes");
  BS_CHECK(ana_f23.valid && ana_f23.regional_node_chains_present == 7u,
           "All 7 bilateral clinical lymph node chains must be present");
  BS_CHECK(ana_f23.thoracic_duct_to_left_venous_gap_mm < 10.0f,
           "Thoracic Duct must drain directly into Left Pirogoff Venous Angle (< 10 mm)");
  BS_CHECK(ana_f23.right_duct_to_right_venous_gap_mm < 10.0f,
           "Right Lymphatic Duct must drain directly into Right Pirogoff Venous Angle (< 10 mm)");
  BS_CHECK(clr_f23.penetrating_verts == 0u, "Zero F23 Wave 8 lymphatic bone penetrations");
  BS_CHECK(clr_m25.penetrating_verts == 0u, "Zero M25 Wave 8 lymphatic bone penetrations");

  // 3. Strict morph=1, rig=1 fixed topology invariance across Female 23y, Male 25y & Female 85y!
  BS_CHECK(rf.total_vertices_added == rm.total_vertices_added && rf.total_vertices_added == ra.total_vertices_added &&
           rf.total_triangles_added == rm.total_triangles_added && rf.total_triangles_added == ra.total_triangles_added,
           "Wave 8 Lymphatic System must preserve exact morph=1, rig=1 topology across F23/M25/F85");

  if (g_failures == 0) {
    std::printf("[PASS] bs_lymphatic_organ_test (Phase 4 Wave 8 Complete Lymphatic Tree, 74 Nodes, Pirogoff Venous Angles, morph=1)\n");
  }
  return g_failures ? 1 : 0;
}
