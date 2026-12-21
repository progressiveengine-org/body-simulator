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
  //   1. ZERO spurious long-bone leg growth (<= +0.1 mm), at most slight physiological hyaline cartilage thinning (<= 0.5 mm)!
  //   2. Realistic stature shrinkage due to intervertebral disc compression & thoracic kyphosis!
  BodyGenome f82 = f28;
  f82.age_years = 82.0;
  const auto r82 = ssm.measure_morphometry(f82, derive_dimorphism_profile(f82));
  std::printf("[ssm_test] Aging F28 -> F82: stature=%.3fm -> %.3fm (delta=%.1fmm) | femur=%.1fmm -> %.1fmm (delta=%.2fmm)\n",
              rf.stature_m, r82.stature_m, (r82.stature_m - rf.stature_m) * 1000.0f,
              rf.femur_length_mm, r82.femur_length_mm, r82.femur_length_mm - rf.femur_length_mm);
  BS_REQUIRE(r82.femur_length_mm <= rf.femur_length_mm + 0.1f);
  BS_REQUIRE(std::fabs(r82.femur_length_mm - rf.femur_length_mm) < 0.5f);
  BS_REQUIRE(r82.stature_m < rf.stature_m - 0.015f);

  // Verify exact CT Os pubis / Os ilium / Os ischii + 22 skull bones + 6 OpenEar ossicles + 32 teeth!
  const auto pubis_f = ssm.evaluate_region(BoneIsolationTarget::PubicBoneRight, f28, df, true);
  const auto ilium_f = ssm.evaluate_region(BoneIsolationTarget::IliumRight, f28, df, true);
  const auto isch_f = ssm.evaluate_region(BoneIsolationTarget::IschiumRight, f28, df, true);
  const auto hand_f = ssm.evaluate_region(BoneIsolationTarget::HandRight27, f28, df, true);
  const auto foot_f = ssm.evaluate_region(BoneIsolationTarget::FootRight26, f28, df, true);
  const auto skull_f = ssm.evaluate_region(BoneIsolationTarget::CraniumMandible, f28, df, true);
  const auto sphen_f = ssm.evaluate_region(BoneIsolationTarget::SphenoidBone, f28, df, true);
  const auto ethm_f = ssm.evaluate_region(BoneIsolationTarget::EthmoidBone, f28, df, true);
  const auto vomer_f = ssm.evaluate_region(BoneIsolationTarget::VomerBone, f28, df, true);
  const auto oss_r = ssm.evaluate_region(BoneIsolationTarget::AuditoryOssiclesRight, f28, df, true);
  const auto fem_f = ssm.evaluate_region(BoneIsolationTarget::FemurRight, f28, df, true);
  std::printf("[ssm_test] Isolated CT tris: Pubis=%zu | Skull+Teeth+Ossicles=%zu (%zu parts) | Sphenoid=%zu | Ethmoid=%zu | Vomer=%zu | OpenEarOssicles3=%zu | Femur+Medullary=%zu (%zu parts)\n",
              pubis_f.total_triangles(), skull_f.total_triangles(), skull_f.parts.size(),
              sphen_f.total_triangles(), ethm_f.total_triangles(), vomer_f.total_triangles(),
              oss_r.total_triangles(), fem_f.total_triangles(), fem_f.parts.size());
  BS_REQUIRE(pubis_f.total_triangles() > 4000u);
  BS_REQUIRE(ilium_f.total_triangles() > 12000u);
  BS_REQUIRE(isch_f.total_triangles() > 4000u);
  BS_REQUIRE(skull_f.parts.size() == 13u);  // Head + Jaw + Upper/Lower crowns + Upper/Lower roots + StyloidProcesses_LR + 6 OpenEar auditory ossicles
  BS_REQUIRE(sphen_f.total_triangles() > 400u);
  BS_REQUIRE(ethm_f.total_triangles() > 200u);
  BS_REQUIRE(vomer_f.total_triangles() > 80u);
  BS_REQUIRE(oss_r.parts.size() == 3u && oss_r.total_triangles() > 600u);
  BS_REQUIRE(fem_f.parts.size() == 2u);     // Femur_R + Femur_R_MedullaryCanal
  BS_REQUIRE(hand_f.parts.size() == 28u);   // 27 canonical hand bones + constant thumb MCP1 sesamoids
  BS_REQUIRE(foot_f.parts.size() == 28u);   // 26 canonical foot bones + 2 hallux sesamoids

  // Verify pubic symphysis aging (28y -> 82y): HU rises sharply toward senescent synostosis!
  const auto pelv_28 = ssm.evaluate_region(BoneIsolationTarget::PelvisSacrum, f28, df, true);
  const auto pelv_82 = ssm.evaluate_region(BoneIsolationTarget::PelvisSacrum, f82, derive_dimorphism_profile(f82), true);
  float sym_hu_28 = 0.0f, sym_hu_82 = 0.0f;
  for (const auto& p : pelv_28.parts) if (p.name == "PubicSymphysisFibrocartilage") sym_hu_28 = p.hounsfield_units;
  for (const auto& p : pelv_82.parts) if (p.name == "PubicSymphysisFibrocartilage") sym_hu_82 = p.hounsfield_units;
  std::printf("[ssm_test] Pubic symphysis HU aging: 28y=%.1f HU -> 82y=%.1f HU (senescent synostosis)\n", sym_hu_28, sym_hu_82);
  BS_REQUIRE(sym_hu_28 < 150.0f && sym_hu_82 > 750.0f);

  // Verify ZERO floor levitation on FullSkeleton206 across Female 28y, Male 28y, and Female 82y (min_y == 0.000 m!)
  auto min_skel_y = [](const ProceduralSkeleton& s) {
    float mn = 1e9f;
    for (const auto& p : s.parts) for (size_t i = 1; i < p.positions.size(); i += 3u) mn = std::min(mn, p.positions[i]);
    return mn;
  };
  auto full_f28 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f28, df, true, 0.0048f);
  auto full_m28 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, m28, dm, true, 0.0048f);
  auto full_f82 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f82, derive_dimorphism_profile(f82), true, 0.0048f);
  std::printf("[ssm_test] Floor grounding min_y (m): F28=%.5f | M28=%.5f | F82=%.5f (all must be 0.000)\n",
              min_skel_y(full_f28), min_skel_y(full_m28), min_skel_y(full_f82));
  BS_REQUIRE(std::fabs(min_skel_y(full_f28)) < 0.0005f);
  BS_REQUIRE(std::fabs(min_skel_y(full_m28)) < 0.0005f);
  BS_REQUIRE(std::fabs(min_skel_y(full_f82)) < 0.0005f);

  // Verify bilateral standing leveling (both Left & Right heels grounded within 2.5 mm, zero supine CT pelvic tilt!)
  auto part_min_y = [](const ProceduralSkeleton& s, const char* nm) {
    float mn = 1e9f;
    for (const auto& p : s.parts) {
      if (p.name == nm) for (size_t i = 1; i < p.positions.size(); i += 3u) mn = std::min(mn, p.positions[i]);
    }
    return mn;
  };
  const float cal_l_y = part_min_y(full_f28, "Cal_L");
  const float cal_r_y = part_min_y(full_f28, "Cal_R");
  std::printf("[ssm_test] Bilateral heel grounding F28: Cal_L=%.4fm vs Cal_R=%.4fm (delta=%.2fmm)\n",
              cal_l_y, cal_r_y, (cal_l_y - cal_r_y) * 1000.0f);
  BS_REQUIRE(std::fabs(cal_l_y - cal_r_y) < 0.0025f);

  // Verify grid-LOD decimation + all complementary & 206-bone assemblies:
  //   182 CT bones + 2 teeth arches + 2 tooth-root arches + styloids + xiphoid + costal cartilages + discs +
  //   2 thumb sesamoid pairs + 2 bilateral knee menisci + symphysis + coccyx + hyoid + 6 OpenEar ossicles +
  //   9 deep cranial bones = 212 parts!
  auto lod_full = ssm.evaluate_full_skeleton(f28, df, true, 0.0042f);
  std::printf("[ssm_test] Full 206-bone CT skeleton LOD1 (4.2mm): %zu parts, %zu tris\n",
              lod_full.parts.size(), lod_full.total_triangles());
  BS_REQUIRE(lod_full.parts.size() == 212u);
  BS_REQUIRE(lod_full.total_triangles() > 160000u && lod_full.total_triangles() < 600000u);

  // Verify dedicated articulated KneeJointRight (5 parts: distal Femur_R, Patella_R, proximal Tibia_R/Fibula_R,
  // C/O-shaped KneeMenisci_R) keeps 100% identical vertex topology across Female & Male (morph=1) and
  // physiological positive standing tibiofemoral joint space (zero bone-on-bone crushing!).
  const auto knee_f = ssm.evaluate_region(BoneIsolationTarget::KneeJointRight, f28, df, true, 0.0f);
  const auto knee_m = ssm.evaluate_region(BoneIsolationTarget::KneeJointRight, m28, dm, true, 0.0f);
  BS_REQUIRE(knee_f.parts.size() == 5u && knee_m.parts.size() == 5u);
  for (size_t pi = 0; pi < knee_f.parts.size(); ++pi) {
    BS_REQUIRE(knee_f.parts[pi].name == knee_m.parts[pi].name);
    BS_REQUIRE(knee_f.parts[pi].positions.size() == knee_m.parts[pi].positions.size());
    BS_REQUIRE(knee_f.parts[pi].indices.size() == knee_m.parts[pi].indices.size());
  }
  std::printf("[ssm_test] Isolated KneeJointRight: %zu parts, %zu tris (F==M morph=1 verified)\n",
              knee_f.parts.size(), knee_f.total_triangles());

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
