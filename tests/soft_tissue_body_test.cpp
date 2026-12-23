// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/soft_tissue_body.h"
#include "core/body_params.h"

namespace {

int g_fail = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_fail;
  }
}

bs::anatomy::ProceduralSkeleton build_eval_skel(
    const bs::anatomy::OsteologySsmModel& ssm, bool has_ssm, const bs::BodyGenome& g) {
  const auto d = bs::anatomy::derive_dimorphism_profile(g);
  auto sk = has_ssm
                ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, g, d, true, 0.0f)
                : bs::anatomy::build_isolated_bone(g, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 1.4f);
  const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk);
  bs::anatomy::assign_skeleton_joint_ids(sk, rig);
  return sk;
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;

  OsteologySsmModel ssm;
  bool has_ssm = ssm.load("vault_staging/openskeleton/bs_osteology_ssm.bin");
  if (!has_ssm) has_ssm = ssm.load("../vault_staging/openskeleton/bs_osteology_ssm.bin");

  // 1. Canonical baseline: 23y Female, 1.74m, blue eyes, 20% body fat
  BodyGenome g_f23{};
  g_f23.sex = BiologicalSex::Female;
  g_f23.age_years = 23.0;
  g_f23.height_m = 1.74;
  g_f23.metabolic.body_fat_fraction = 0.20;
  g_f23.metabolic.skeletal_muscle_mass_index = 7.8;

  const auto sk_f23 = build_eval_skel(ssm, has_ssm, g_f23);
  SoftTissueBuildOptions opts{};
  opts.build_skin_envelope = true;
  opts.build_subcutaneous_adipose = true;
  opts.build_eyeballs_and_irises = true;
  opts.build_nails = true;

  const auto res_f23 = build_soft_tissue_body(sk_f23, g_f23, opts);
  std::printf("[soft_tissue_test] F23: %u verts, %u tris, mass=%.1f kg (fat=%.1f kg), BSA=%.2f m^2, W=%.1f H=%.1f cm (WHR=%.2f), clear=%.2f mm, modesty=%d\n",
              res_f23.total_vertices, res_f23.total_triangles, res_f23.estimated_body_mass_kg,
              res_f23.estimated_adipose_mass_kg, res_f23.estimated_bsa_m2,
              res_f23.waist_circumference_cm, res_f23.hip_circumference_cm,
              res_f23.waist_to_hip_ratio, res_f23.min_bone_clearance_mm,
              static_cast<int>(res_f23.modesty_garment_applied));

  expect(res_f23.meshes.size() == 3u, "Full soft-tissue build must emit Adipose, Skin, and Eyeballs/Irises meshes");
  expect(res_f23.total_vertices > 10000u && res_f23.total_triangles > 15000u,
         "High-resolution sculpted body envelope must exceed 10k verts / 15k tris");
  expect(res_f23.min_bone_clearance_mm >= 1.19f, "Anti-poke-through guard must keep >= 1.2 mm bone clearance");
  expect(res_f23.estimated_bsa_m2 > 1.45f && res_f23.estimated_bsa_m2 < 2.20f, "Adult BSA must be physiological");

  // Verify material palette & strict edition modesty gating
  bool has_skin = false, has_fat = false, has_sclera = false, has_iris = false, has_lip = false, has_nail = false, has_modesty = false;
  for (const auto& m : res_f23.meshes) {
    const size_t nv = m.positions.size() / 3u;
    expect(m.normals.size() == nv * 3u, "Soft-tissue normals must match positions");
    expect(m.vertex_joint_id.size() == nv, "Soft-tissue must bake primary RigJointId");
    expect(m.vertex_joint_id_b.size() == nv && m.vertex_joint_w_a.size() == nv,
           "Soft-tissue must bake 2-bone LBS weights for smooth posing");
    expect(m.vertex_material.size() == nv, "Soft-tissue must bake per-vertex material");
    for (uint32_t idx : m.indices) expect(idx < nv, "Triangle index must stay in bounds");
    for (size_t i = 0; i < nv; ++i) {
      const float nl = std::sqrt(m.normals[i * 3u] * m.normals[i * 3u] +
                                 m.normals[i * 3u + 1u] * m.normals[i * 3u + 1u] +
                                 m.normals[i * 3u + 2u] * m.normals[i * 3u + 2u]);
      expect(nl > 0.90f && nl < 1.10f, "Soft-tissue normal must be unit length");
      expect(m.vertex_joint_id[i] < kRigJointCount && m.vertex_joint_id_b[i] < kRigJointCount,
             "Soft-tissue LBS joint IDs must be valid [0..19]");
      const auto mk = static_cast<BoneMaterialKind>(m.vertex_material[i]);
      if (mk == BoneMaterialKind::HumanSkin) has_skin = true;
      if (mk == BoneMaterialKind::SubcutaneousAdipose) has_fat = true;
      if (mk == BoneMaterialKind::ScleraCornea) has_sclera = true;
      if (mk == BoneMaterialKind::IrisBlue) has_iris = true;
      if (mk == BoneMaterialKind::LipMucosa) has_lip = true;
      if (mk == BoneMaterialKind::KeratinNail) has_nail = true;
      if (mk == BoneMaterialKind::ModestyGarment) has_modesty = true;
    }
  }
  expect(has_skin && has_fat && has_sclera && has_iris && has_lip && has_nail,
         "Body must emit HumanSkin, SubcutaneousAdipose, ScleraCornea, IrisBlue, LipMucosa, and KeratinNail");
#if defined(BS_EDITION_CENSORED) && (BS_EDITION_CENSORED == 1)
  expect(res_f23.modesty_garment_applied && has_modesty,
         "BS_EDITION_CENSORED MUST always apply ModestyGarment over chest & pelvis");
#else
  expect(!res_f23.modesty_garment_applied && !has_modesty,
         "BS_EDITION_FULL default unclothed build must expose uninterrupted anatomical HumanSkin");
#endif

  // 2. Verify strict morph=1 topological invariance across M28 Male Athlete, F23 High-BMI, and F82 Elderly!
  BodyGenome g_m28{};
  g_m28.sex = BiologicalSex::Male;
  g_m28.age_years = 28.0;
  g_m28.height_m = 1.82;
  g_m28.metabolic.body_fat_fraction = 0.14;
  g_m28.metabolic.skeletal_muscle_mass_index = 10.6;
  const auto sk_m28 = build_eval_skel(ssm, has_ssm, g_m28);
  const auto res_m28 = build_soft_tissue_body(sk_m28, g_m28, opts);

  BodyGenome g_fhi = g_f23;
  g_fhi.metabolic.body_fat_fraction = 0.36;
  const auto res_fhi = build_soft_tissue_body(sk_f23, g_fhi, opts);

  BodyGenome g_f82 = g_f23;
  g_f82.age_years = 82.0;
  const auto sk_f82 = build_eval_skel(ssm, has_ssm, g_f82);
  const auto res_f82 = build_soft_tissue_body(sk_f82, g_f82, opts);

  std::printf("[soft_tissue_test] M28: W=%.1f H=%.1f cm (WHR=%.2f); F36%%: H=%.1f cm; F82 elast=%.2f\n",
              res_m28.waist_circumference_cm, res_m28.hip_circumference_cm, res_m28.waist_to_hip_ratio,
              res_fhi.hip_circumference_cm, res_f82.dermal_elasticity_factor);

  expect(res_m28.total_vertices == res_f23.total_vertices && res_m28.total_triangles == res_f23.total_triangles,
         "morph=1 topology must match identically between F23 and M28");
  expect(res_fhi.total_vertices == res_f23.total_vertices && res_fhi.total_triangles == res_f23.total_triangles,
         "morph=1 topology must match identically between lean F23 and 36% body-fat F23");
  expect(res_f82.total_vertices == res_f23.total_vertices && res_f82.total_triangles == res_f23.total_triangles,
         "morph=1 topology must match identically between F23 and F82");
  expect(res_f23.waist_to_hip_ratio < res_m28.waist_to_hip_ratio - 0.04f,
         "Dimorphic female WHR must be measurably lower than male WHR");
  expect(res_fhi.hip_circumference_cm > res_f23.hip_circumference_cm + 5.0f,
         "Higher body_fat_fraction (36% vs 20%) must expand gynoid hip circumference");
  expect(res_f82.dermal_elasticity_factor < res_f23.dermal_elasticity_factor * 0.75f,
         "Dermal elastin elasticity must decline significantly by age 82y");

  // 3. Cutaway filter reduces rendered triangles cleanly
  SoftTissueBuildOptions opts_cut = opts;
  opts_cut.build_subcutaneous_adipose = false;
  opts_cut.cutaway = SoftTissueCutawayMode::HalfRightExposed;
  const auto res_cut = build_soft_tissue_body(sk_f23, g_f23, opts_cut);
  expect(res_cut.total_triangles > 2000u && res_cut.total_triangles < res_f23.total_triangles * 0.55f,
         "HalfRightExposed sagittal cutaway must clip ~half of skin/eye triangles");

  // 4. Hyperelastic contact indentation & 1-G vs 0-G viscoelastic jiggle
  const float ind_scalp = evaluate_skin_indentation_mm(g_f23, SoftTissueRegionKind::CranialScalp, 25.0f);
  const float ind_glute = evaluate_skin_indentation_mm(g_f23, SoftTissueRegionKind::GlutealHip, 25.0f);
  const float ind_glute_hi = evaluate_skin_indentation_mm(g_fhi, SoftTissueRegionKind::GlutealHip, 25.0f);
  std::printf("[soft_tissue_test] 25 kPa indentation: scalp=%.2f mm, glute(20%%)=%.2f mm, glute(36%%)=%.2f mm\n",
              ind_scalp, ind_glute, ind_glute_hi);
  expect(ind_glute > ind_scalp * 3.0f && ind_glute_hi > ind_glute * 1.25f,
         "Hyperelastic indentation must scale with regional soft-tissue stack and body fat");

  SoftTissueJiggleState jig_1g{}, jig_0g{};
  for (int i = 0; i < 400; ++i) {
    step_soft_tissue_jiggle(jig_1g, 0.0f, 9.80665f, 0.005f);
    step_soft_tissue_jiggle(jig_0g, 0.0f, 0.0f, 0.005f);
  }
  expect(jig_1g.static_sag_mm > 15.0f && jig_0g.static_sag_mm < 0.01f && std::fabs(jig_0g.disp_m) < 1e-5f,
         "Soft-tissue gravity solver must show physiological sag in 1-G and zero sag in 0-G microgravity");

  if (g_fail == 0) {
    std::cout << "[PASS] bs_soft_tissue_body_test (" << res_f23.total_vertices << " verts, "
              << res_f23.total_triangles << " tris)\n";
    return 0;
  }
  std::cerr << "[soft_tissue_body_test] " << g_fail << " assertion(s) failed\n";
  return 1;
}
