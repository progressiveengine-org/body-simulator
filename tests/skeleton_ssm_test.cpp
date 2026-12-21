// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_rig.h"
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

  // 1. Always verify forensic dimorphism profile derivation & Howells craniometric priors
  BodyGenome f28{};
  f28.age_years = 28.0;
  f28.height_m = 1.65;
  f28.sex = BiologicalSex::Female;
  f28.ancestry = AncestryCluster::NorthernNortheasternEuropean;

  BodyGenome m28{};
  m28.age_years = 28.0;
  m28.height_m = 1.78;
  m28.sex = BiologicalSex::Male;
  m28.ancestry = AncestryCluster::NorthernNortheasternEuropean;

  const auto df = derive_dimorphism_profile(f28);
  const auto dm = derive_dimorphism_profile(m28);
  BS_REQUIRE(df.sex_spectrum == 0.0f && dm.sex_spectrum == 1.0f);
  BS_REQUIRE(df.klales_ventral_arc < 2.0f && dm.klales_ventral_arc > 3.8f);
  BS_REQUIRE(df.klales_subpubic_concavity < 2.0f && dm.klales_subpubic_concavity > 3.8f);
  BS_REQUIRE(df.sciatic_notch_width_factor > dm.sciatic_notch_width_factor);
  BS_REQUIRE(df.pelvic_inlet_gynecoid > dm.pelvic_inlet_gynecoid);
  BS_REQUIRE(df.walker_glabella_brow < dm.walker_glabella_brow);
  BS_REQUIRE(df.walker_mastoid_volume < dm.walker_mastoid_volume);
  BS_REQUIRE(df.gonial_eversion_factor < dm.gonial_eversion_factor);

  BodyGenome f_ea = f28;
  f_ea.ancestry = AncestryCluster::EastAsian;
  BodyGenome f_ssa = f28;
  f_ssa.ancestry = AncestryCluster::SubSaharanAfrican;
  BS_REQUIRE(derive_dimorphism_profile(f_ea).cranial_index_shift > 0.2f);
  BS_REQUIRE(derive_dimorphism_profile(f_ssa).cranial_index_shift < -0.2f);

  // 2. If trained CT SSM binary is present locally (external OpenSkeleton vault asset),
  //    load all 182 CT bones and validate real clinical sexual dimorphism + Os pubis isolation!
  std::string ssm_path = (argc >= 2) ? argv[1] : "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) {
    // Also check parent directory when executed from build-* subdirectory
    if (std::filesystem::exists("../" + ssm_path)) ssm_path = "../" + ssm_path;
  }

  if (!std::filesystem::exists(ssm_path)) {
    std::printf("[ssm_test] External CT SSM binary not staged (%s); profile & API checks PASSED.\n",
                ssm_path.c_str());
    return 0;
  }

  OsteologySsmModel ssm;
  std::string err;
  if (!ssm.load(ssm_path, &err)) {
    std::fprintf(stderr, "FAIL: Could not load CT SSM %s: %s\n", ssm_path.c_str(), err.c_str());
    return 1;
  }
  std::printf("[ssm_test] Loaded CT SSM: %zu bones, %u PCA modes (mean F=%.3fm, M=%.3fm, age=%.1fy)\n",
              ssm.bones().size(), ssm.num_pca_modes(),
              ssm.mean_height_f_m(), ssm.mean_height_m_m(), ssm.mean_age());
  BS_REQUIRE(ssm.bones().size() == 182u);
  BS_REQUIRE(ssm.find_bone("Pelvis_R") >= 0);
  BS_REQUIRE(ssm.find_bone("Head") >= 0);
  BS_REQUIRE(ssm.find_bone("HandScaphoid_R") >= 0);
  BS_REQUIRE(ssm.find_bone("FootSesaMed_R") >= 0);

  const auto rf = ssm.measure_morphometry(f28, df);
  const auto rm = ssm.measure_morphometry(m28, dm);
  std::printf(
      "[ssm_test] CT Morphometry F28 vs M28:\n"
      "  Stature       : %.3f m vs %.3f m\n"
      "  Bi-iliac      : %.1f mm vs %.1f mm\n"
      "  Sacral breadth: %.1f mm vs %.1f mm\n"
      "  Os pubis H    : %.1f mm vs %.1f mm\n"
      "  Cranial W x L : %.1f x %.1f mm vs %.1f x %.1f mm\n"
      "  Sternum len   : %.1f mm vs %.1f mm\n"
      "  Biacromial    : %.1f mm vs %.1f mm\n"
      "  Femur length  : %.1f mm vs %.1f mm\n",
      rf.stature_m, rm.stature_m,
      rf.biiliac_breadth_mm, rm.biiliac_breadth_mm,
      rf.sacral_breadth_mm, rm.sacral_breadth_mm,
      rf.pubis_height_mm, rm.pubis_height_mm,
      rf.cranial_breadth_mm, rf.cranial_length_mm, rm.cranial_breadth_mm, rm.cranial_length_mm,
      rf.sternal_length_mm, rm.sternal_length_mm,
      rf.shoulder_biacromial_mm, rm.shoulder_biacromial_mm,
      rf.femur_length_mm, rm.femur_length_mm);

  BS_REQUIRE(rf.stature_m > 1.45f && rf.stature_m < 1.80f);
  BS_REQUIRE(rm.stature_m > rf.stature_m + 0.06f);
  BS_REQUIRE(rm.shoulder_biacromial_mm > rf.shoulder_biacromial_mm + 12.0f);
  BS_REQUIRE(rm.sternal_length_mm > rf.sternal_length_mm + 5.0f);
  BS_REQUIRE(rm.femur_length_mm > rf.femur_length_mm + 12.0f);

  // Verify realistic adult skeletal aging (28y -> 82y):
  //   1. ZERO spurious long-bone leg growth (< 0.5 mm change on Femur!)
  //   2. Realistic stature shrinkage due to intervertebral disc compression & thoracic kyphosis!
  BodyGenome f82 = f28;
  f82.age_years = 82.0;
  const auto r82 = ssm.measure_morphometry(f82, derive_dimorphism_profile(f82));
  std::printf("[ssm_test] Aging F28 -> F82: stature=%.3fm -> %.3fm (delta=%.1fmm) | femur=%.1fmm -> %.1fmm (delta=%.2fmm)\n",
              rf.stature_m, r82.stature_m, (r82.stature_m - rf.stature_m) * 1000.0f,
              rf.femur_length_mm, r82.femur_length_mm, r82.femur_length_mm - rf.femur_length_mm);
  BS_REQUIRE(std::fabs(r82.femur_length_mm - rf.femur_length_mm) < 0.5f);
  BS_REQUIRE(r82.stature_m < rf.stature_m - 0.015f);

  // Verify exact CT Os pubis / Os ilium / Os ischii sub-bone isolation + 32 CT-anchored teeth!
  const auto pubis_f = ssm.evaluate_region(BoneIsolationTarget::PubicBoneRight, f28, df, true);
  const auto ilium_f = ssm.evaluate_region(BoneIsolationTarget::IliumRight, f28, df, true);
  const auto isch_f = ssm.evaluate_region(BoneIsolationTarget::IschiumRight, f28, df, true);
  const auto hand_f = ssm.evaluate_region(BoneIsolationTarget::HandRight27, f28, df, true);
  const auto foot_f = ssm.evaluate_region(BoneIsolationTarget::FootRight26, f28, df, true);
  const auto skull_f = ssm.evaluate_region(BoneIsolationTarget::CraniumMandible, f28, df, true);
  std::printf("[ssm_test] Isolated CT tris: Pubis=%zu | Ilium=%zu | Ischium=%zu | Skull+32Teeth=%zu (%zu parts) | Hand27=%zu | Foot28=%zu\n",
              pubis_f.total_triangles(), ilium_f.total_triangles(), isch_f.total_triangles(),
              skull_f.total_triangles(), skull_f.parts.size(), hand_f.total_triangles(), foot_f.total_triangles());
  BS_REQUIRE(pubis_f.total_triangles() > 4000u);
  BS_REQUIRE(ilium_f.total_triangles() > 12000u);
  BS_REQUIRE(isch_f.total_triangles() > 4000u);
  BS_REQUIRE(skull_f.parts.size() == 4u);  // Head + Jaw + UpperDentition16 + LowerDentition16
  BS_REQUIRE(hand_f.parts.size() == 27u);
  BS_REQUIRE(foot_f.parts.size() == 28u);  // 26 canonical foot bones + 2 hallux sesamoids

  // Verify grid-LOD decimation + all 7 complementary assemblies (182 CT bones + upper/lower teeth + cartilages + discs + symphysis + coccyx + hyoid = 189 parts)
  auto lod_full = ssm.evaluate_full_skeleton(f28, df, true, 0.0042f);
  std::printf("[ssm_test] Full CT skeleton LOD1 (4.2mm): %zu parts, %zu tris (vs ~1.44M full-res)\n",
              lod_full.parts.size(), lod_full.total_triangles());
  BS_REQUIRE(lod_full.parts.size() == 189u);
  BS_REQUIRE(lod_full.total_triangles() > 150000u && lod_full.total_triangles() < 560000u);

  // Verify 20-joint anatomical CT kinematic rig pivot ordering (Cranium > Thorax > Pelvis > Knee > Ankle)
  const auto rig = extract_ct_skeleton_rig(lod_full);
  assign_skeleton_joint_ids(lod_full, rig);
  const float y_cr = rig.joints[static_cast<size_t>(RigJointId::Cranium)].pivot[1];
  const float y_th = rig.joints[static_cast<size_t>(RigJointId::Thorax)].pivot[1];
  const float y_pl = rig.joints[static_cast<size_t>(RigJointId::PelvisRoot)].pivot[1];
  const float y_kn = rig.joints[static_cast<size_t>(RigJointId::LowerLegR)].pivot[1];
  const float y_an = rig.joints[static_cast<size_t>(RigJointId::FootR)].pivot[1];
  std::printf("[ssm_test] 20-joint CT rig pivots Y(m): Cranium=%.3f > Thorax=%.3f > Pelvis=%.3f > Knee=%.3f > Ankle=%.3f\n",
              y_cr, y_th, y_pl, y_kn, y_an);
  BS_REQUIRE(y_cr > y_th && y_th > y_pl && y_pl > y_kn && y_kn > y_an);

  std::printf("bs_skeleton_ssm_test PASSED.\n");
  return 0;
}
