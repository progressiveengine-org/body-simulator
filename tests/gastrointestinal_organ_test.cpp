// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "physiology/gi_physiology.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

std::string find_file(const char* rel) {
  namespace fs = std::filesystem;
  for (const auto& base : {fs::path("."), fs::path(".."), fs::path("../..")}) {
    const auto p = base / rel;
    if (fs::exists(p)) return p.string();
  }
  return rel;
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  // 1. Clinical GI Physiology Verification (Fasting vs Postprandial, Fat Brake, Stress, Adult Aging)
  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;
  f23.metabolic.skeletal_muscle_mass_index = 7.6;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;
  m25.metabolic.skeletal_muscle_mass_index = 9.4;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;
  f85.height_m = 1.66;
  f85.metabolic.skeletal_muscle_mass_index = 6.2;

  GiPhysiologyInput in_fast{};
  in_fast.prandial_state_01 = 0.0f;
  in_fast.vagal_tone_01 = 0.72f;
  const auto p_fast = evaluate_gi_physiology(f23, in_fast);

  GiPhysiologyInput in_fed = in_fast;
  in_fed.prandial_state_01 = 0.95f;
  in_fed.meal_fat_fraction_01 = 0.25f;
  in_fed.time_since_meal_min = 25.0f;
  const auto p_fed = evaluate_gi_physiology(f23, in_fed);

  GiPhysiologyInput in_fat = in_fed;
  in_fat.meal_fat_fraction_01 = 0.70f;
  const auto p_fat = evaluate_gi_physiology(f23, in_fat);

  GiPhysiologyInput in_stress = in_fed;
  in_stress.vagal_tone_01 = 0.15f;
  const auto p_stress = evaluate_gi_physiology(f23, in_stress);

  const auto p_m25 = evaluate_gi_physiology(m25, in_fast);
  const auto p_f85 = evaluate_gi_physiology(f85, in_fast);

  std::printf("[gi_test] F23 fasting: stomVol=%.0f mL, pH=%.2f, duodPH=%.2f, SMA=%.0f mL/min, load=%.2f L/d (stool=%.0f mL/d)\n",
              p_fast.gastric_current_volume_ml, p_fast.gastric_ph, p_fast.duodenum_ph,
              p_fast.sma_blood_flow_ml_min, p_fast.total_gi_fluid_load_l_day, p_fast.stool_water_output_ml_day);
  std::printf("[gi_test] F23 fed:     stomVol=%.0f mL, pH=%.2f, t50=%.0f min (fat=%.0f), SMA=%.0f mL/min (stress=%.0f)\n",
              p_fed.gastric_current_volume_ml, p_fed.gastric_ph, p_fed.gastric_emptying_t50_min,
              p_fat.gastric_emptying_t50_min, p_fed.sma_blood_flow_ml_min, p_stress.sma_blood_flow_ml_min);

  expect(p_fast.esophagus_length_cm >= 21.0f && p_fast.esophagus_length_cm <= 29.0f, "Adult esophageal length realistic");
  expect(p_fast.small_intestine_length_m >= 5.2f && p_fast.small_intestine_length_m <= 7.4f, "Adult small bowel length realistic");
  expect(p_fast.large_intestine_length_m >= 1.3f && p_fast.large_intestine_length_m <= 1.8f, "Adult colon length realistic");
  expect(p_fast.gastric_ph >= 1.4f && p_fast.gastric_ph <= 2.3f, "Fasting gastric pH strongly acidic (~1.6-2.0)");
  expect(p_fed.gastric_ph > p_fast.gastric_ph + 0.6f, "Postprandial meal buffers gastric pH upward");
  expect(p_fast.duodenum_ph >= 5.8f && p_fast.duodenum_ph <= 6.8f, "Duodenum neutralized by Brunner/bicarbonate");
  expect(p_fast.ileum_ph > p_fast.duodenum_ph, "Luminal pH rises from duodenum to ileum");
  expect(p_fast.colon_ph < p_fast.ileum_ph, "Colonic SCFA fermentation lowers pH relative to ileum");
  expect(p_fed.gastric_current_volume_ml > p_fast.gastric_current_volume_ml + 250.0f, "Fed stomach volume expands");
  expect(p_fed.gastric_distension_01 > 0.45f, "Live 3D gastric distension driver rises after meal");
  expect(p_fat.gastric_emptying_t50_min > p_fed.gastric_emptying_t50_min + 15.0f, "High-fat meal delays gastric emptying (CCK/ileal brake)");
  expect(p_fed.sma_blood_flow_ml_min > p_fast.sma_blood_flow_ml_min * 1.25f, "Postprandial SMA hyperemia active");
  expect(p_stress.sma_blood_flow_ml_min < p_fed.sma_blood_flow_ml_min * 0.82f, "Sympathetic stress shunts blood away from SMA");
  expect(p_fast.total_gi_fluid_load_l_day >= 7.5f && p_fast.total_gi_fluid_load_l_day <= 10.5f, "Guyton-Hall ~9 L/d GI fluid load");
  expect(p_fast.stool_water_output_ml_day >= 95.0f && p_fast.stool_water_output_ml_day <= 220.0f, "Healthy ~150 mL/d stool water");
  expect(p_m25.gastric_max_capacity_ml > p_fast.gastric_max_capacity_ml, "Male adult gastric capacity > female baseline");
  expect(p_f85.colonic_transit_hr > p_fast.colonic_transit_hr, "Adult aging mildly lengthens colonic transit");
  expect(p_f85.gastric_ph > p_fast.gastric_ph, "Adult aging shows mild hypochlorhydria drift");

  // 2. Load OpenSkeleton Clinical CT SSM & OrganAtlas (BORG0001 v2 Waves 1-4)
  const std::string ssm_path = find_file("vault_staging/openskeleton/bs_osteology_ssm.bin");
  OsteologySsmModel ssm;
  if (!ssm.load(ssm_path)) {
    std::printf("[gi_test] SSM not present at %s; skipping 3D atlas attachment checks.\n", ssm_path.c_str());
    return g_failures == 0 ? 0 : 1;
  }
  OrganAtlas::register_search_dir_from_file(ssm_path);
  const OrganAtlas* atlas = OrganAtlas::global();
  expect(atlas != nullptr && atlas->is_loaded(), "OrganAtlas BORG0001 loaded");

  size_t w4_count = 0u;
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::Gastrointestinal)) ++w4_count;
  }
  std::printf("[gi_test] OrganAtlas total=%zu structures, Wave 4 GI=%zu\n",
              atlas->structures().size(), w4_count);
  expect(w4_count >= 15u, "OrganAtlas contains all 15 curated Wave 4 GI structures");

  // 3. Attach Waves 1-4 onto F23, M25, F85 skeletons and verify morph=1 fixed topology + 0 bone/diaphragm piercing!
  auto build_viscera_skel = [&](const BodyGenome& g, float prandial, GastrointestinalViewMode vmode, bool inc_mes) {
    const auto dp = derive_dimorphism_profile(g);
    auto sk = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, dp, true, 0.0f);
    CardiacOrganOptions co{}; co.cardiac_phase_01 = 0.85f;
    (void)attach_cardiac_organs_to_skeleton(sk, g, co);
    RespiratoryOrganOptions ro{}; ro.respiration_phase_01 = 0.20f;
    (void)attach_respiratory_organs_to_skeleton(sk, g, ro);
    HepatobiliaryOrganOptions ho{}; ho.respiration_phase_01 = 0.20f; ho.prandial_state_01 = prandial;
    (void)attach_hepatobiliary_organs_to_skeleton(sk, g, ho);
    GastrointestinalOrganOptions go{};
    go.prandial_state_01 = prandial;
    go.view_mode = vmode;
    go.include_mesentery = inc_mes;
    go.emit_audit_warnings = true;
    const auto gres = attach_gastrointestinal_organs_to_skeleton(sk, g, go);
    return std::make_pair(std::move(sk), gres);
  };

  auto [sk_f23, res_f23] = build_viscera_skel(f23, 0.0f, GastrointestinalViewMode::Intact, true);
  auto [sk_f23_fed, res_f23_fed] = build_viscera_skel(f23, 0.95f, GastrointestinalViewMode::Intact, true);
  auto [sk_m25, res_m25] = build_viscera_skel(m25, 0.0f, GastrointestinalViewMode::Intact, true);
  auto [sk_f85, res_f85] = build_viscera_skel(f85, 0.0f, GastrointestinalViewMode::Intact, true);
  auto [sk_cut, res_cut] = build_viscera_skel(f23, 0.0f, GastrointestinalViewMode::GastricDuodenalCutaway, false);

  expect(res_f23.used_mri_atlas, "Wave 4 used MRI atlas");
  expect(res_f23.organ_mesh_parts_added == 5u, "5 GI runtime mesh parts added (UpperGI, SmallInt, LargeInt, Mesentery, Vessels)");
  expect(res_f23.total_vertices_added == res_m25.total_vertices_added &&
             res_f23.total_triangles_added == res_m25.total_triangles_added,
         "Wave 4 strict morph=1 fixed topology invariant F23 <-> M25");
  expect(res_f23.total_vertices_added == res_f85.total_vertices_added &&
             res_f23.total_triangles_added == res_f85.total_triangles_added,
         "Wave 4 strict morph=1 fixed topology invariant F23 <-> F85");
  expect(res_cut.procedural_structures_built >= 3u, "GastricDuodenalCutaway built procedural gastric rugae, duodenal plicae & Ampulla of Vater");

  const auto anat_f23 = audit_gastrointestinal_anatomy(sk_f23, f23);
  const auto anat_fed = audit_gastrointestinal_anatomy(sk_f23_fed, f23);
  const auto anat_m25 = audit_gastrointestinal_anatomy(sk_m25, m25);
  const auto clr_f23  = audit_gastrointestinal_abdominopelvic_clearance(sk_f23, 1.0f, true);
  const auto clr_m25  = audit_gastrointestinal_abdominopelvic_clearance(sk_m25, 1.0f, true);

  std::printf("[gi_test] F23 vols: Esoph=%.1f, Stom=%.1f (fed=%.1f), Duod=%.1f, Small=%.1f, Colon=%.1f, Rect=%.1f cm3\n",
              anat_f23.esophagus_volume_cm3, anat_f23.stomach_volume_cm3, anat_fed.stomach_volume_cm3,
              anat_f23.duodenum_volume_cm3, anat_f23.small_intestine_volume_cm3,
              anat_f23.large_intestine_volume_cm3, anat_f23.rectum_volume_cm3);
  std::printf("[gi_test] F23 gaps: Esoph-Stom=%.2f mm, Stom-Duod=%.2f mm, Duod-Small=%.2f mm, Small-Colon=%.2f mm, Duod-Panc=%.2f mm, RectX=%.1f mm, DiaphPierce=%zu\n",
              anat_f23.esophagus_to_stomach_gap_mm, anat_f23.stomach_to_duodenum_gap_mm,
              anat_f23.duodenum_to_small_bowel_gap_mm, anat_f23.small_to_large_bowel_gap_mm,
              anat_f23.duodenum_to_pancreas_gap_mm, anat_f23.rectum_centroid_x_mm,
              anat_f23.diaphragm_piercing_verts);
  std::printf("[gi_test] F23 BonePen=%zu/%zu (max=%.2f mm %s vs %s) | M25 BonePen=%zu/%zu (max=%.2f mm %s vs %s)\n",
              clr_f23.penetrating_verts, clr_f23.total_organ_verts, clr_f23.max_penetration_mm,
              clr_f23.worst_organ_part.c_str(), clr_f23.worst_bone_name.c_str(),
              clr_m25.penetrating_verts, clr_m25.total_organ_verts, clr_m25.max_penetration_mm,
              clr_m25.worst_organ_part.c_str(), clr_m25.worst_bone_name.c_str());

  expect(anat_f23.valid, "F23 GI anatomy audit valid");
  expect(anat_m25.valid, "M25 GI anatomy audit valid");
  expect(anat_f23.esophagus_volume_cm3 >= 18.0f && anat_f23.esophagus_volume_cm3 <= 90.0f, "Esophagus volume realistic");
  expect(anat_f23.stomach_volume_cm3 >= 280.0f && anat_f23.stomach_volume_cm3 <= 950.0f, "Stomach resting MRI volume realistic");
  expect(anat_fed.stomach_volume_cm3 > anat_f23.stomach_volume_cm3 * 1.10f, "Live 3D postprandial stomach distends visibly");
  expect(anat_f23.duodenum_volume_cm3 >= 30.0f && anat_f23.duodenum_volume_cm3 <= 160.0f, "Duodenum volume realistic");
  expect(anat_f23.large_intestine_volume_cm3 >= 450.0f && anat_f23.large_intestine_volume_cm3 <= 1800.0f, "Large intestine volume realistic");
  expect(anat_f23.rectum_volume_cm3 >= 60.0f && anat_f23.rectum_volume_cm3 <= 320.0f, "Rectum volume realistic");

  expect(anat_f23.esophagus_to_stomach_gap_mm < 6.0f, "Esophagus <-> Stomach gastroesophageal continuity (< 6 mm)");
  expect(anat_f23.stomach_to_duodenum_gap_mm < 6.0f, "Stomach <-> Duodenum pyloric continuity (< 6 mm)");
  expect(anat_f23.duodenum_to_small_bowel_gap_mm < 8.0f, "Duodenum <-> Jejunum Ligament of Treitz continuity (< 8 mm)");
  expect(anat_f23.small_to_large_bowel_gap_mm < 8.0f, "Ileum <-> Cecum/Colon ileocecal continuity (< 8 mm)");
  expect(anat_f23.duodenum_to_pancreas_gap_mm < 8.0f, "Duodenum C-loop hugs Pancreatic Head (< 8 mm)");
  expect(std::fabs(anat_f23.rectum_centroid_x_mm) < 25.0f, "Rectum seated near pelvic midline");
  expect(anat_f23.diaphragm_piercing_verts == 0u, "Zero Stomach/Colon vertices piercing live Diaphragm dome");
  expect(clr_f23.penetrating_verts == 0u, "F23 ZERO GI abdominopelvic bone penetrations");
  expect(clr_m25.penetrating_verts == 0u, "M25 ZERO GI abdominopelvic bone penetrations");

  if (g_failures == 0) {
    std::printf("[PASS] bs_gastrointestinal_organ_test passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] bs_gastrointestinal_organ_test failed with %d error(s)\n", g_failures);
  return 1;
}
