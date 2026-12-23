// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_complementary.h"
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
  BS_REQUIRE(skull_f.parts.size() == 15u);  // Head + Jaw + Upper/Lower crowns + Upper/Lower roots + Upper/Lower alveolar processes + StyloidProcesses_LR + 6 OpenEar auditory ossicles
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
  BS_REQUIRE(std::fabs(cal_l_y - cal_r_y) < 0.0020f);

  // Strict P0-1/P0-2/P0-3 Regression Gates (Full-Body Coronal Plumb Line, Bilateral Symmetry,
  // Zero Aging Joint Dislocation 28y -> 82y, Zero Spurious Cranial Growth, & Positive Major Joint Clearances!)
  auto find_part = [](const ProceduralSkeleton& s, const char* nm) -> const ProceduralBoneMesh* {
    for (const auto& p : s.parts) {
      if (p.name == nm) return &p;
    }
    return nullptr;
  };
  auto part_center = [&](const ProceduralSkeleton& s, const char* nm) -> std::array<float, 3> {
    const auto* p = find_part(s, nm);
    if (!p || p->positions.empty()) return {0.0f, 0.0f, 0.0f};
    double sx = 0.0, sy = 0.0, sz = 0.0;
    const size_t nv = p->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      sx += p->positions[i * 3u]; sy += p->positions[i * 3u + 1u]; sz += p->positions[i * 3u + 2u];
    }
    return {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
  };
  auto part_span_y = [&](const ProceduralSkeleton& s, const char* nm) -> float {
    const auto* p = find_part(s, nm);
    if (!p || p->positions.empty()) return 0.0f;
    float mn = 1e9f, mx = -1e9f;
    for (size_t i = 1; i < p->positions.size(); i += 3u) {
      mn = std::min(mn, p->positions[i]); mx = std::max(mx, p->positions[i]);
    }
    return mx - mn;
  };

  // Gate 1: Coronal Plumb Line (Head & Sternum centered over Pelvis midline within +-4.5 mm!)
  const auto hd_f28 = part_center(full_f28, "Head");
  const auto st_f28 = part_center(full_f28, "Sternum");
  const auto hd_m28 = part_center(full_m28, "Head");
  const auto st_m28 = part_center(full_m28, "Sternum");
  std::printf("[ssm_test] Coronal plumb X(mm): F28 Head=%+.1f Sternum=%+.1f | M28 Head=%+.1f Sternum=%+.1f\n",
              hd_f28[0] * 1000.0f, st_f28[0] * 1000.0f, hd_m28[0] * 1000.0f, st_m28[0] * 1000.0f);
  BS_REQUIRE(std::fabs(hd_f28[0]) < 0.0045f);
  BS_REQUIRE(std::fabs(st_f28[0]) < 0.0045f);
  BS_REQUIRE(std::fabs(hd_m28[0]) < 0.0045f);
  BS_REQUIRE(std::fabs(st_m28[0]) < 0.0045f);

  // Gate 2: Bilateral Symmetry (Zero shoulder yaw Z-offset, level Scapulae!)
  const auto hum_l = part_center(full_f28, "Humerus_L");
  const auto hum_r = part_center(full_f28, "Humerus_R");
  const float scap_l_len = part_span_y(full_f28, "Scapula_L");
  const float scap_r_len = part_span_y(full_f28, "Scapula_R");
  std::printf("[ssm_test] Bilateral symmetry F28: Humerus dZ=%.2fmm | Scapula dLenY=%.2fmm\n",
              (hum_l[2] - hum_r[2]) * 1000.0f, (scap_l_len - scap_r_len) * 1000.0f);
  BS_REQUIRE(std::fabs(hum_l[2] - hum_r[2]) < 0.0050f);
  BS_REQUIRE(std::fabs(scap_l_len - scap_r_len) < 0.0045f);

  // Gate 3: Hierarchical Adult Aging Coherence (28y -> 82y: ZERO shoulder/elbow/wrist/C0-C1 dislocation & ZERO cranial growth!)
  // Measure Euclidean inter-bone centroid separation delta (rotation-invariant under coherent rigid tilt!)
  auto joint_sep_drift_mm = [&](const char* a, const char* b) -> float {
    const auto a28 = part_center(full_f28, a), b28 = part_center(full_f28, b);
    const auto a82 = part_center(full_f82, a), b82 = part_center(full_f82, b);
    const float d28 = std::sqrt((b28[0] - a28[0]) * (b28[0] - a28[0]) +
                                (b28[1] - a28[1]) * (b28[1] - a28[1]) +
                                (b28[2] - a28[2]) * (b28[2] - a28[2]));
    const float d82 = std::sqrt((b82[0] - a82[0]) * (b82[0] - a82[0]) +
                                (b82[1] - a82[1]) * (b82[1] - a82[1]) +
                                (b82[2] - a82[2]) * (b82[2] - a82[2]));
    return std::fabs(d82 - d28) * 1000.0f;
  };
  const float dr_el = joint_sep_drift_mm("Humerus_R", "Radius_R");
  const float dr_ul = joint_sep_drift_mm("Humerus_R", "Ulna_R");
  const float dr_sh = joint_sep_drift_mm("Scapula_R", "Humerus_R");
  const float dr_hc = joint_sep_drift_mm("C1", "Head");
  const float dr_sc = joint_sep_drift_mm("T2", "Scapula_R");
  const float head_h_delta_mm = std::fabs(part_span_y(full_f82, "Head") - part_span_y(full_f28, "Head")) * 1000.0f;
  std::printf("[ssm_test] Aging 28y->82y sep-drift(mm): ElbowR=%.2f UlnaR=%.2f ShoulderR=%.2f Head-C1=%.2f T2-Scap=%.2f | HeadH_delta=%.2fmm\n",
              dr_el, dr_ul, dr_sh, dr_hc, dr_sc, head_h_delta_mm);
  BS_REQUIRE(dr_el < 1.5f);
  BS_REQUIRE(dr_ul < 1.5f);
  BS_REQUIRE(dr_sh < 2.5f);
  BS_REQUIRE(dr_hc < 1.5f);
  BS_REQUIRE(dr_sc < 1.5f);
  BS_REQUIRE(head_h_delta_mm < 3.5f);

  // Gate 4: Ulna distal TFCC clearance over HandTriquetrum (eliminates raw OpenSkeleton 18 mm wrist intrusion!)
  const auto* uln_r = find_part(full_f28, "Ulna_R");
  const auto* tri_r = find_part(full_f28, "HandTriquetrum_R");
  BS_REQUIRE(uln_r != nullptr && tri_r != nullptr);
  float uln_r_miny = 1e9f, tri_r_maxy = -1e9f;
  for (size_t i = 1; i < uln_r->positions.size(); i += 3u) uln_r_miny = std::min(uln_r_miny, uln_r->positions[i]);
  for (size_t i = 1; i < tri_r->positions.size(); i += 3u) tri_r_maxy = std::max(tri_r_maxy, tri_r->positions[i]);
  std::printf("[ssm_test] Distal Ulna-Triquetrum TFCC clearance R: %+.2f mm\n", (uln_r_miny - tri_r_maxy) * 1000.0f);
  BS_REQUIRE((uln_r_miny - tri_r_maxy) > 0.0010f);

  // Verify grid-LOD decimation + all complementary & 206-bone assemblies:
  //   182 CT bones + 2 teeth arches + 2 tooth-root arches + 2 alveolar processes + styloids + xiphoid +
  //   costal cartilages + discs + 2 thumb sesamoid pairs + 2 bilateral knee menisci + 2 glenoid labra +
  //   2 acetabular labra + symphysis + coccyx + hyoid + 6 OpenEar ossicles + 9 deep cranial bones = 218 parts!
  auto lod_full = ssm.evaluate_full_skeleton(f28, df, true, 0.0042f);
  std::printf("[ssm_test] Full 206-bone CT skeleton LOD1 (4.2mm): %zu parts, %zu tris\n",
              lod_full.parts.size(), lod_full.total_triangles());
  BS_REQUIRE(lod_full.parts.size() == 218u);
  BS_REQUIRE(lod_full.total_triangles() > 160000u && lod_full.total_triangles() < 600000u);

  // Verify bilateral Glenoid & Acetabular Fibrocartilaginous Labra exist with fixed morph=1 topology!
  for (const char* lab_nm : {"LabrumGlenoidale_L", "LabrumGlenoidale_R", "LabrumAcetabulare_L", "LabrumAcetabulare_R"}) {
    const auto* lf = find_part(full_f28, lab_nm);
    const auto* lm = find_part(full_m28, lab_nm);
    const auto* la = find_part(full_f82, lab_nm);
    BS_REQUIRE(lf != nullptr && lm != nullptr && la != nullptr);
    BS_REQUIRE(lf->indices.size() >= 800u * 3u);
    BS_REQUIRE(lf->positions.size() == lm->positions.size() && lf->indices.size() == lm->indices.size());
    BS_REQUIRE(lf->positions.size() == la->positions.size() && lf->indices.size() == la->indices.size());
  }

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

  // Gate 5: Isolated ThoracicCage Centering, Bilateral Rib Symmetry & 24-Bar True-3D Swept Costal Cartilages
  const auto tc_f28 = ssm.evaluate_region(BoneIsolationTarget::ThoracicCage, f28, df, true, 0.0f);
  const auto tc_m28 = ssm.evaluate_region(BoneIsolationTarget::ThoracicCage, m28, dm, true, 0.0f);
  const auto tc_f82 = ssm.evaluate_region(BoneIsolationTarget::ThoracicCage, f82, derive_dimorphism_profile(f82), true, 0.0f);
  const auto tc_st_f = part_center(tc_f28, "Sternum");
  const auto tc_st_m = part_center(tc_m28, "Sternum");
  double rib_dy_sum_f = 0.0, rib_dy_sum_m = 0.0;
  for (int r = 1; r <= 10; ++r) {
    const std::string rl = "Rib" + std::to_string(r) + "_L";
    const std::string rr = "Rib" + std::to_string(r) + "_R";
    rib_dy_sum_f += static_cast<double>(part_center(tc_f28, rl.c_str())[1] - part_center(tc_f28, rr.c_str())[1]);
    rib_dy_sum_m += static_cast<double>(part_center(tc_m28, rl.c_str())[1] - part_center(tc_m28, rr.c_str())[1]);
  }
  const double mean_rib_dy_f_mm = (rib_dy_sum_f / 10.0) * 1000.0;
  const double mean_rib_dy_m_mm = (rib_dy_sum_m / 10.0) * 1000.0;
  BS_REQUIRE(std::fabs(tc_st_f[0]) < 0.0030f && std::fabs(tc_st_m[0]) < 0.0030f);
  BS_REQUIRE(std::fabs(mean_rib_dy_f_mm) < 2.5 && std::fabs(mean_rib_dy_m_mm) < 2.5);

  const auto* cc_f = find_part(tc_f28, "HyalineCostalCartilages20");
  const auto* cc_m = find_part(tc_m28, "HyalineCostalCartilages20");
  const auto* cc_a = find_part(tc_f82, "HyalineCostalCartilages20");
  const auto* xp_f = find_part(tc_f28, "XiphoidProcess");
  BS_REQUIRE(cc_f != nullptr && cc_m != nullptr && cc_a != nullptr && xp_f != nullptr);
  // Fixed 24-bar watertight topology across sex & age (morph=1 invariant, 9008 verts, 17920 tris, 0 orphans)
  BS_REQUIRE(cc_f->positions.size() == 9008u * 3u && cc_f->indices.size() == 17920u * 3u);
  BS_REQUIRE(cc_m->positions.size() == cc_f->positions.size() && cc_m->indices.size() == cc_f->indices.size());
  BS_REQUIRE(cc_a->positions.size() == cc_f->positions.size() && cc_a->indices.size() == cc_f->indices.size());
  BS_REQUIRE(cc_a->hounsfield_units > cc_f->hounsfield_units + 40.0f);
  {
    const size_t ncv = cc_f->positions.size() / 3u;
    std::vector<uint8_t> used(ncv, 0u);
    for (uint32_t idx : cc_f->indices) {
      BS_REQUIRE(idx < ncv);
      used[idx] = 1u;
    }
    size_t orphans = 0u;
    for (size_t i = 0; i < ncv; ++i) {
      if (!used[i]) ++orphans;
      BS_REQUIRE(std::isfinite(cc_f->positions[i * 3u + 0u]) &&
                 std::isfinite(cc_f->positions[i * 3u + 1u]) &&
                 std::isfinite(cc_f->positions[i * 3u + 2u]));
    }
    BS_REQUIRE(orphans == 0u);
  }
  // Verify positive free-tip clearance between HyalineCostalCartilages20 and lower 60% of XiphoidProcess
  {
    float xp_ymin = 1e9f, xp_ymax = -1e9f;
    for (size_t i = 1; i < xp_f->positions.size(); i += 3u) {
      xp_ymin = std::min(xp_ymin, xp_f->positions[i]);
      xp_ymax = std::max(xp_ymax, xp_f->positions[i]);
    }
    const float free_cut_y = xp_ymin + 0.60f * (xp_ymax - xp_ymin);
    float min_d2 = 1e9f;
    for (size_t ix = 0; ix < xp_f->positions.size(); ix += 3u) {
      if (xp_f->positions[ix + 1u] > free_cut_y) continue;
      for (size_t ic = 0; ic < cc_f->positions.size(); ic += 3u) {
        const float dx = xp_f->positions[ix + 0u] - cc_f->positions[ic + 0u];
        const float dy = xp_f->positions[ix + 1u] - cc_f->positions[ic + 1u];
        const float dz = xp_f->positions[ix + 2u] - cc_f->positions[ic + 2u];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < min_d2) min_d2 = d2;
      }
    }
    const float xiph_clear_mm = std::sqrt(min_d2) * 1000.0f;
    std::printf("[ssm_test] ThoracicCage QA: St.cx=(%+.2f,%+.2f)mm, Rib_dY=(%+.2f,%+.2f)mm, CC=%zu tris (0 orphans), XiphClear=%.2fmm\n",
                tc_st_f[0] * 1000.0f, tc_st_m[0] * 1000.0f, mean_rib_dy_f_mm, mean_rib_dy_m_mm,
                cc_f->indices.size() / 3u, xiph_clear_mm);
    BS_REQUIRE(xiph_clear_mm >= 1.5f);
  }

  // Gate 6: Pyramidal Carpal Bone (TriquetrumRight, subdivided morph=1) & L4 Internal Cutaway (VertebraL4Internal, morph=1)
  {
    const auto tri_f = ssm.evaluate_region(BoneIsolationTarget::TriquetrumRight, f28, df, true, 0.0f);
    const auto tri_m = ssm.evaluate_region(BoneIsolationTarget::TriquetrumRight, m28, dm, true, 0.0f);
    BS_REQUIRE(!tri_f.parts.empty() && !tri_m.parts.empty());
    BS_REQUIRE(tri_f.total_triangles() >= 2000u);
    BS_REQUIRE(tri_f.total_vertices() == tri_m.total_vertices() &&
               tri_f.total_triangles() == tri_m.total_triangles());

    const int l4i = ssm.find_bone("L4");
    BS_REQUIRE(l4i >= 0);
    const auto l4_ref = ssm.evaluate_bone(l4i, f28, df, 0u, false);
    const auto l4i_f = ssm.evaluate_region(BoneIsolationTarget::VertebraL4Internal, f28, df, true, 0.0f, &l4_ref);
    const auto l4i_m = ssm.evaluate_region(BoneIsolationTarget::VertebraL4Internal, m28, dm, true, 0.0f, &l4_ref);
    BS_REQUIRE(l4i_f.parts.size() >= 7u);
    BS_REQUIRE(l4i_f.total_vertices() == l4i_m.total_vertices() &&
               l4i_f.total_triangles() == l4i_m.total_triangles());
    bool has_shell = false, has_trab = false, has_marrow = false, has_bv = false, has_disc = false;
    for (const auto& p : l4i_f.parts) {
      if (p.name == "L4_CorticalShellCutaway") has_shell = true;
      if (p.name == "L4_CancellousTrabecularLattice") has_trab = true;
      if (p.name == "L4_RedMarrowSpongiosaCore") has_marrow = true;
      if (p.name == "L4_BasivertebralVenousCanal") has_bv = true;
      if (p.name == "L4_IntervertebralDisc_AnnulusFibrosus") has_disc = true;
    }
    BS_REQUIRE(has_shell && has_trab && has_marrow && has_bv && has_disc);
    std::printf("[ssm_test] TriquetrumRight=%zu tris (morph=1) | VertebraL4Internal=%zu parts, %zu tris (morph=1) OK\n",
                tri_f.total_triangles(), l4i_f.parts.size(), l4i_f.total_triangles());
  }

  // Gate 7: Ruff/Jepsen Long-Bone Cortical Cross-Sectional Geometry (28y vs 82y endosteal thinning + M > F J)
  //         & Scheuer-Black 18y -> 32y Late Epiphyseal Fusion morph=1 topological invariance!
  {
    const auto* fem_f28 = find_part(full_f28, "Femur_R");
    const auto* fem_m28 = find_part(full_m28, "Femur_R");
    const auto* fem_f82 = find_part(full_f82, "Femur_R");
    BS_REQUIRE(fem_f28 != nullptr && fem_m28 != nullptr && fem_f82 != nullptr);
    const auto cs_f28 = compute_long_bone_cortical_section(*fem_f28, f28, 0.50f);
    const auto cs_m28 = compute_long_bone_cortical_section(*fem_m28, m28, 0.50f);
    const auto cs_f82 = compute_long_bone_cortical_section(*fem_f82, f82, 0.50f);
    std::printf("[ssm_test] Ruff Mid-Femur Cortical Section: F28(t=%.2fmm %%CA=%.1f%% J=%.0fmm4 M=%.0fNm) | "
                "M28(t=%.2fmm J=%.0fmm4 M=%.0fNm) | F82(t=%.2fmm %%CA=%.1f%% M=%.0fNm)\n",
                cs_f28.mean_cortical_thickness_mm, cs_f28.percent_cortical_area, cs_f28.polar_moment_j_mm4, cs_f28.estimated_bending_failure_nm,
                cs_m28.mean_cortical_thickness_mm, cs_m28.polar_moment_j_mm4, cs_m28.estimated_bending_failure_nm,
                cs_f82.mean_cortical_thickness_mm, cs_f82.percent_cortical_area, cs_f82.estimated_bending_failure_nm);
    BS_REQUIRE(cs_f28.mean_cortical_thickness_mm > 3.5f && cs_f28.mean_cortical_thickness_mm < 9.5f);
    BS_REQUIRE(cs_f28.percent_cortical_area > 60.0f && cs_f82.percent_cortical_area < cs_f28.percent_cortical_area - 12.0f);
    BS_REQUIRE(cs_m28.polar_moment_j_mm4 > cs_f28.polar_moment_j_mm4 * 1.10f);
    BS_REQUIRE(cs_f82.estimated_bending_failure_nm < cs_f28.estimated_bending_failure_nm * 0.78f);

    // Late adult epiphyseal fusion (18y open sternal clavicle epiphysis -> 32y obliterated) keeps morph=1!
    BodyGenome f18 = f28; f18.age_years = 18.5;
    BodyGenome f32 = f28; f32.age_years = 32.0;
    const auto cl18 = ssm.evaluate_region(BoneIsolationTarget::ClavicleRight, f18, derive_dimorphism_profile(f18), true, 0.0f);
    const auto cl32 = ssm.evaluate_region(BoneIsolationTarget::ClavicleRight, f32, derive_dimorphism_profile(f32), true, 0.0f);
    BS_REQUIRE(!cl18.parts.empty() && !cl32.parts.empty());
    BS_REQUIRE(cl18.total_vertices() == cl32.total_vertices() && cl18.total_triangles() == cl32.total_triangles());
  }

  // Gate 8: Zero Scapulothoracic Rib-Through-Scapula Interpenetration on BOTH L & R across F28, M28, and F82!
  {
    auto check_zero_scap_rib_clip = [&](const ProceduralSkeleton& sk, const char* tag) -> float {
      float max_pen_mm = -999.0f;
      for (int side_i = 0; side_i < 2; ++side_i) {
        const char* suf = (side_i == 0) ? "_L" : "_R";
        const auto* sc = find_part(sk, side_i == 0 ? "Scapula_L" : "Scapula_R");
        BS_REQUIRE(sc != nullptr && !sc->positions.empty());
        float sc_mny = 1e9f, sc_mxy = -1e9f, sc_mnx = 1e9f, sc_mxx = -1e9f;
        for (size_t i = 0; i < sc->positions.size(); i += 3u) {
          sc_mnx = std::min(sc_mnx, sc->positions[i]); sc_mxx = std::max(sc_mxx, sc->positions[i]);
          sc_mny = std::min(sc_mny, sc->positions[i + 1u]); sc_mxy = std::max(sc_mxy, sc->positions[i + 1u]);
        }
        const float sx = std::max(sc_mxx - sc_mnx, 1e-4f);
        const float sy = std::max(sc_mxy - sc_mny, 1e-4f);
        for (int r = 2; r <= 9; ++r) {
          const std::string rn = "Rib" + std::to_string(r) + suf;
          const auto* rb = find_part(sk, rn.c_str());
          if (!rb) continue;
          float r_mnz = 1e9f, r_mxz = -1e9f;
          for (size_t i = 2u; i < rb->positions.size(); i += 3u) {
            r_mnz = std::min(r_mnz, rb->positions[i]); r_mxz = std::max(r_mxz, rb->positions[i]);
          }
          const float z_cut = 0.5f * (r_mnz + r_mxz);
          for (size_t i = 0; i < rb->positions.size(); i += 3u) {
            const float rx = rb->positions[i], ry = rb->positions[i + 1u], rz = rb->positions[i + 2u];
            if (rz > z_cut) continue;
            for (size_t j = 0; j < sc->positions.size(); j += 3u) {
              const float x = sc->positions[j], y = sc->positions[j + 1u], z = sc->positions[j + 2u];
              const float uy = (y - sc_mny) / sy;
              const float umed = (side_i == 0) ? (sc_mxx - x) / sx : (x - sc_mnx) / sx;
              if (uy >= 0.84f || umed <= 0.18f) continue;
              if (std::fabs(x - rx) < 0.0065f && std::fabs(y - ry) < 0.0065f) {
                const float pen_mm = (z - rz) * 1000.0f;
                if (pen_mm > max_pen_mm) max_pen_mm = pen_mm;
              }
            }
          }
        }
      }
      std::printf("[ssm_test] Scapulothoracic clearance %s: worst_pen=%+.2fmm (must be <= -1.0mm -> ZERO rib clip!)\n",
                  tag, max_pen_mm);
      return max_pen_mm;
    };
    BS_REQUIRE(check_zero_scap_rib_clip(full_f28, "F28") <= -1.0f);
    BS_REQUIRE(check_zero_scap_rib_clip(full_m28, "M28") <= -1.0f);
    BS_REQUIRE(check_zero_scap_rib_clip(full_f82, "F82") <= -1.0f);
  }

  // Gate 9: Exact ANSUR II (Gordon et al. 2014) + Trotter-Gleser + Auerbach-Ruff Allometric Proportions
  //         & Bilateral Hip/Shoulder Symmetry across Female (23y 1.74m, 28y 1.65m) and Male (28y 1.78m)!
  {
    BodyGenome f23 = f28;
    f23.age_years = 23.0;
    f23.height_m = 1.74;
    const auto full_f23 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f23, derive_dimorphism_profile(f23), true, 0.0048f);

    auto check_ansur2 = [&](const ProceduralSkeleton& sk, const BodyGenome& g, bool is_male, const char* tag) -> int {
      float mn_y = 1e9f, mx_y = -1e9f;
      float acr_l = -1e9f, acr_r = 1e9f;
      float tip3_l = 1e9f, tip3_r = 1e9f;
      for (const auto& p : sk.parts) {
        for (size_t i = 1u; i < p.positions.size(); i += 3u) {
          mn_y = std::min(mn_y, p.positions[i]);
          mx_y = std::max(mx_y, p.positions[i]);
        }
        if (p.name == "Scapula_L") for (size_t i = 0u; i < p.positions.size(); i += 3u) acr_l = std::max(acr_l, p.positions[i]);
        if (p.name == "Scapula_R") for (size_t i = 0u; i < p.positions.size(); i += 3u) acr_r = std::min(acr_r, p.positions[i]);
        if (p.name == "HandDistP3_L") for (size_t i = 1u; i < p.positions.size(); i += 3u) tip3_l = std::min(tip3_l, p.positions[i]);
        if (p.name == "HandDistP3_R") for (size_t i = 1u; i < p.positions.size(); i += 3u) tip3_r = std::min(tip3_r, p.positions[i]);
      }
      const float H = mx_y - mn_y;
      const auto rig_k = extract_ct_skeleton_rig(sk);
      const float hum_l = part_span_y(sk, "Humerus_L");
      const float hum_r = part_span_y(sk, "Humerus_R");
      const float rad_l = part_span_y(sk, "Radius_L");
      const float rad_r = part_span_y(sk, "Radius_R");
      const float hum_pct = 50.0f * (hum_l + hum_r) / H;
      const float rad_pct = 50.0f * (rad_l + rad_r) / H;
      const float brachial = (rad_l + rad_r) / std::max(hum_l + hum_r, 0.1f);
      const float biacr_pct = 100.0f * (acr_l - acr_r) / H;
      const float tip3_pct = 50.0f * (tip3_l + tip3_r) / H;
      const float c7_y = rig_k.joints[static_cast<size_t>(RigJointId::Cervical)].pivot[1];
      const float hn_pct = 100.0f * (mx_y - c7_y) / H;
      const auto& gh_l = rig_k.joints[static_cast<size_t>(RigJointId::UpperArmL)].pivot;
      const auto& gh_r = rig_k.joints[static_cast<size_t>(RigJointId::UpperArmR)].pivot;
      const auto& hp_l = rig_k.joints[static_cast<size_t>(RigJointId::ThighL)].pivot;
      const auto& hp_r = rig_k.joints[static_cast<size_t>(RigJointId::ThighR)].pivot;
      const auto& kn_l = rig_k.joints[static_cast<size_t>(RigJointId::LowerLegL)].pivot;
      const auto& kn_r = rig_k.joints[static_cast<size_t>(RigJointId::LowerLegR)].pivot;
      const float hip_y = 0.5f * (hp_l[1] + hp_r[1]);
      const float leg_trunk = hip_y / std::max(c7_y - hip_y, 0.1f);
      const float inter_hip_pct = 100.0f * (hp_l[0] - hp_r[0]) / H;
      const float gh_asym_mm = std::fabs(gh_l[0] + gh_r[0]) * 1000.0f;
      const float hip_asym_mm = std::fabs(hp_l[0] + hp_r[0]) * 1000.0f;
      const float knee_asym_mm = std::fabs(kn_l[0] + kn_r[0]) * 1000.0f;

      std::printf("[ssm_test] ANSUR II %-3s (H=%.4fm): Hum=%.2f%% Rad=%.2f%% (BI=%.3f) Tip3=%.2f%% HN=%.2f%% BiAcr=%.2f%% HipW=%.2f%% L/T=%.3f | asym(mm) GH=%.2f Hip=%.2f Knee=%.2f\n",
                  tag, H, hum_pct, rad_pct, brachial, tip3_pct, hn_pct, biacr_pct, inter_hip_pct, leg_trunk,
                  gh_asym_mm, hip_asym_mm, knee_asym_mm);

      BS_REQUIRE(std::fabs(H - static_cast<float>(g.height_m - 0.016)) < 0.008f);
      BS_REQUIRE(hum_pct >= 19.3f && hum_pct <= 20.3f);
      BS_REQUIRE(std::fabs(hum_l - hum_r) < 0.0020f);
      BS_REQUIRE(rad_pct >= 13.9f && rad_pct <= 15.2f);
      BS_REQUIRE(std::fabs(rad_l - rad_r) < 0.0020f);
      BS_REQUIRE(brachial >= 0.710f && brachial <= 0.775f);
      BS_REQUIRE(tip3_pct >= 36.8f && tip3_pct <= 38.6f);
      BS_REQUIRE(hn_pct >= 14.0f && hn_pct <= 15.2f);
      if (is_male) {
        BS_REQUIRE(biacr_pct >= 22.4f && biacr_pct <= 23.6f);
        BS_REQUIRE(leg_trunk >= 1.54f && leg_trunk <= 1.65f);
      } else {
        BS_REQUIRE(biacr_pct >= 21.3f && biacr_pct <= 22.4f);
        BS_REQUIRE(inter_hip_pct >= 9.7f && inter_hip_pct <= 11.0f);
        BS_REQUIRE(leg_trunk >= 1.51f && leg_trunk <= 1.61f);
      }
      BS_REQUIRE(gh_asym_mm < 2.5f);
      BS_REQUIRE(hip_asym_mm < 2.5f);
      BS_REQUIRE(knee_asym_mm < 2.5f);
      return 0;
    };
    BS_REQUIRE(check_ansur2(full_f23, f23, false, "F23") == 0);
    BS_REQUIRE(check_ansur2(full_f28, f28, false, "F28") == 0);
    BS_REQUIRE(check_ansur2(full_m28, m28, true,  "M28") == 0);
  }

  std::printf("bs_skeleton_ssm_test PASSED.\n");
  return 0;
}
