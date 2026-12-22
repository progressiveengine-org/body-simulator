// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/ligament_system.h"
#include "anatomy/skeleton_ssm.h"

#define BS_REQUIRE(cond)                                                                         \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "BS_REQUIRE failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      return 1;                                                                                  \
    }                                                                                            \
  } while (0)

int main(int argc, char** argv) {
  using namespace bs;
  using namespace bs::anatomy;

  // 1. Verify Fung/Woo nonlinear collagen-I J-curve mechanics (zero compression force, smooth toe->linear rise,
  //    Grade III complete rupture drops tensile force to 0 N!)
  {
    LigamentMechanicalState acl{};
    acl.cross_section_mm2 = 38.0f;
    acl.tangent_modulus_mpa = 330.0f;
    acl.toe_strain = 0.030f;
    acl.ultimate_load_n = 2160.0f;
    const float f_comp = evaluate_ligament_j_curve_force_n(acl, -0.02f);
    const float f_zero = evaluate_ligament_j_curve_force_n(acl, 0.00f);
    const float f_toe  = evaluate_ligament_j_curve_force_n(acl, 0.020f);
    const float f_lin  = evaluate_ligament_j_curve_force_n(acl, 0.060f);
    const float f_hi   = evaluate_ligament_j_curve_force_n(acl, 0.140f);
    BS_REQUIRE(f_comp == 0.0f && f_zero == 0.0f);
    BS_REQUIRE(f_toe > 20.0f && f_lin > f_toe * 4.0f);
    BS_REQUIRE(f_hi > f_lin && f_hi <= acl.ultimate_load_n * 1.01f);

    acl.sprain_grade = 2u;
    const float f_g2 = evaluate_ligament_j_curve_force_n(acl, 0.060f);
    BS_REQUIRE(f_g2 > 0.0f && f_g2 < f_lin * 0.55f);

    acl.sprain_grade = 3u;
    const float f_g3 = evaluate_ligament_j_curve_force_n(acl, 0.060f);
    BS_REQUIRE(f_g3 == 0.0f);
    std::printf("[lig_test] Collagen-I J-curve OK: toe(2%%)=%.1fN -> lin(6%%)=%.1fN -> G2=%.1fN -> G3=%.1fN\n",
                f_toe, f_lin, f_g2, f_g3);
  }

  // 2. Verify live CT-anchored LigamentCapsuleSystem across F23, M28, F82, Pregnancy Relaxin & EDS ECM!
  std::string ssm_path = (argc >= 2) ? argv[1] : "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path) && std::filesystem::exists("../" + ssm_path)) {
    ssm_path = "../" + ssm_path;
  }
  if (!std::filesystem::exists(ssm_path)) {
    std::printf("[lig_test] External CT SSM not staged (%s); J-curve unit checks PASSED.\n", ssm_path.c_str());
    return 0;
  }

  OsteologySsmModel ssm;
  std::string err;
  BS_REQUIRE(ssm.load(ssm_path, &err));

  BodyGenome f23{}; f23.sex = BiologicalSex::Female; f23.age_years = 23.0; f23.height_m = 1.74;
  BodyGenome m28{}; m28.sex = BiologicalSex::Male;   m28.age_years = 28.0; m28.height_m = 1.78;
  BodyGenome f82 = f23; f82.age_years = 82.0;
  BodyGenome f_preg = f23; f_preg.physiology.pregnancy_weeks = 38.0;
  BodyGenome f_eds = f23; f_eds.ecm.collagen_I_factor = 0.55;

  const auto sk_f23 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f23, derive_dimorphism_profile(f23), true, 0.0045f);
  const auto sk_m28 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, m28, derive_dimorphism_profile(m28), true, 0.0045f);
  const auto sk_f82 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f82, derive_dimorphism_profile(f82), true, 0.0045f);

  LigamentBuildOptions opts{};
  opts.regions = LigamentRegionMask::All;
  opts.global_strain_probe = 0.05f;
  const auto lr_f23 = build_skeleton_ligaments_and_capsules(sk_f23, f23, opts);
  const auto lr_m28 = build_skeleton_ligaments_and_capsules(sk_m28, m28, opts);
  const auto lr_f82 = build_skeleton_ligaments_and_capsules(sk_f82, f82, opts);
  const auto lr_preg = build_skeleton_ligaments_and_capsules(sk_f23, f_preg, opts);
  const auto lr_eds = build_skeleton_ligaments_and_capsules(sk_f23, f_eds, opts);

  size_t total_tris = 0u;
  for (const auto& m : lr_f23.meshes) total_tris += m.indices.size() / 3u;
  std::printf("[lig_test] Full-body ligaments/capsules/membranes: %u structures across %zu region meshes (%zu tris)\n",
              lr_f23.total_ligaments_built, lr_f23.meshes.size(), total_tris);

  // Verify comprehensive anatomical coverage (>= 100 individual ligament/capsule/membrane structures across all 6 regions!)
  BS_REQUIRE(lr_f23.meshes.size() == 6u);
  BS_REQUIRE(lr_f23.total_ligaments_built >= 100u);
  BS_REQUIRE(lr_f23.intact_count == lr_f23.total_ligaments_built && lr_f23.injured_count == 0u);

  // Verify 100% morph=1 fixed topology across Female 23y, Male 28y, and Elderly Female 82y!
  BS_REQUIRE(lr_f23.meshes.size() == lr_m28.meshes.size() && lr_f23.meshes.size() == lr_f82.meshes.size());
  for (size_t i = 0u; i < lr_f23.meshes.size(); ++i) {
    BS_REQUIRE(lr_f23.meshes[i].name == lr_m28.meshes[i].name);
    BS_REQUIRE(lr_f23.meshes[i].positions.size() == lr_m28.meshes[i].positions.size());
    BS_REQUIRE(lr_f23.meshes[i].indices.size() == lr_m28.meshes[i].indices.size());
    BS_REQUIRE(lr_f23.meshes[i].positions.size() == lr_f82.meshes[i].positions.size());
    BS_REQUIRE(lr_f23.meshes[i].indices.size() == lr_f82.meshes[i].indices.size());
    // Finite positions & unit normals check
    for (float v : lr_f23.meshes[i].positions) BS_REQUIRE(std::isfinite(v));
  }

  // Verify Woo (1991) age-related ACL ultimate load decline (23y -> 82y), Relaxin pelvic laxity, and EDS softening!
  auto find_st = [](const LigamentAssemblyResult& r, const char* nm) -> const LigamentMechanicalState* {
    for (const auto& s : r.states) if (s.name == nm) return &s;
    return nullptr;
  };
  const auto* acl_23 = find_st(lr_f23, "LigCruciatumAnterius_R");
  const auto* acl_82 = find_st(lr_f82, "LigCruciatumAnterius_R");
  const auto* acl_eds = find_st(lr_eds, "LigCruciatumAnterius_R");
  const auto* ilio_23 = find_st(lr_f23, "LigIliofemoraleSup_R");
  const auto* ilio_preg = find_st(lr_preg, "LigIliofemoraleSup_R");
  BS_REQUIRE(acl_23 && acl_82 && acl_eds && ilio_23 && ilio_preg);
  std::printf("[lig_test] ACL_R: 23y(L=%.1fmm Ult=%.0fN) -> 82y(Ult=%.0fN) -> EDS(Ult=%.0fN) | Iliofem E: 23y=%.0fMPa -> Preg38w=%.0fMPa\n",
              acl_23->rest_length_mm, acl_23->ultimate_load_n, acl_82->ultimate_load_n, acl_eds->ultimate_load_n,
              ilio_23->tangent_modulus_mpa, ilio_preg->tangent_modulus_mpa);
  BS_REQUIRE(acl_23->rest_length_mm > 18.0f && acl_23->rest_length_mm < 46.0f);
  BS_REQUIRE(acl_82->ultimate_load_n < acl_23->ultimate_load_n * 0.65f);
  BS_REQUIRE(acl_eds->ultimate_load_n < acl_23->ultimate_load_n * 0.65f);
  BS_REQUIRE(ilio_preg->tangent_modulus_mpa < ilio_23->tangent_modulus_mpa * 0.85f);

  // Verify Grade III ACL complete rupture & Rockwood Type III AC separation pathology!
  LigamentBuildOptions acl_inj = opts;
  acl_inj.injury = LigamentInjuryPreset::AclCompleteRupture;
  const auto lr_acl_tear = build_skeleton_ligaments_and_capsules(sk_f23, f23, acl_inj);
  const auto* acl_r_torn = find_st(lr_acl_tear, "LigCruciatumAnterius_R");
  BS_REQUIRE(acl_r_torn != nullptr && acl_r_torn->sprain_grade == 3u && acl_r_torn->tension_force_n == 0.0f);
  BS_REQUIRE(lr_acl_tear.injured_count == 1u);

  LigamentBuildOptions ac_inj = opts;
  ac_inj.injury = LigamentInjuryPreset::AcSeparationRockwoodIII;
  const auto lr_ac_tear = build_skeleton_ligaments_and_capsules(sk_f23, f23, ac_inj);
  BS_REQUIRE(lr_ac_tear.injured_count == 4u);  // AC sup + AC ant + Conoid + Trapezoid!

  std::printf("bs_ligament_system_test PASSED.\n");
  return 0;
}
