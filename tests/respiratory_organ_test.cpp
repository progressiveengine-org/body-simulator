// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/respiratory_mechanics.h"

namespace {

#define BS_CHECK(cond, msg)                                                           \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
      return 1;                                                                       \
    }                                                                                 \
  } while (0)

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  // 1. Clinical GLI-2012 Adult Spirometry, Pleural Pressures, & Severinghaus Gas Exchange Audit
  BodyGenome gf23{};
  gf23.sex = BiologicalSex::Female;
  gf23.age_years = 23.0;
  gf23.height_m = 1.74;

  BodyGenome gm25{};
  gm25.sex = BiologicalSex::Male;
  gm25.age_years = 25.0;
  gm25.height_m = 1.78;

  BodyGenome gf85{};
  gf85.sex = BiologicalSex::Female;
  gf85.age_years = 85.0;
  gf85.height_m = 1.66;

  const auto r_frc = evaluate_respiratory_cycle(gf23, {0.00f, 1.2f, 0.0f, 0.2093f, 0.0f, 5.4f, 36.8f, 7.40f});
  const auto r_mid = evaluate_respiratory_cycle(gf23, {0.18f, 1.2f, 0.0f, 0.2093f, 0.0f, 5.4f, 36.8f, 7.40f});
  const auto r_pk  = evaluate_respiratory_cycle(gf23, {0.37f, 1.2f, 0.0f, 0.2093f, 0.0f, 5.4f, 36.8f, 7.40f});
  const auto r_exp = evaluate_respiratory_cycle(gf23, {0.55f, 1.2f, 0.0f, 0.2093f, 0.0f, 5.4f, 36.8f, 7.40f});
  const auto r_ex  = evaluate_respiratory_cycle(gf23, {0.37f, 10.0f, 0.0f, 0.2093f, 0.0f, 16.0f, 37.8f, 7.36f});
  const auto r_alt = evaluate_respiratory_cycle(gf23, {0.20f, 1.2f, 0.0f, 0.2093f, 3500.0f, 5.8f, 36.8f, 7.43f});
  const auto r_m25 = evaluate_respiratory_cycle(gm25, {0.37f, 1.2f, 0.0f, 0.2093f, 0.0f, 6.0f, 36.8f, 7.40f});
  const auto r_f85 = evaluate_respiratory_cycle(gf85, {0.37f, 1.2f, 0.0f, 0.2093f, 0.0f, 4.6f, 36.6f, 7.40f});

  std::printf("[respiratory_test] F23 GLI-2012: TLC=%.2fL, FVC=%.2fL, FEV1=%.2fL (%.1f%%), FRC=%.2fL, RV=%.2fL\n",
              r_frc.tlc_l, r_frc.fvc_l, r_frc.fev1_l, r_frc.fev1_fvc_ratio * 100.0f, r_frc.frc_l, r_frc.rv_l);
  std::printf("[respiratory_test] F23 Cycle: P_pl(FRC)=%.2f -> P_pl(Peak)=%.2f cmH2O | P_alv(Insp)=%.2f -> (Exp)=%.2f\n",
              r_frc.intrapleural_pressure_cmh2o, r_pk.intrapleural_pressure_cmh2o,
              r_mid.alveolar_pressure_cmh2o, r_exp.alveolar_pressure_cmh2o);
  std::printf("[respiratory_test] F23 Gas: PAO2=%.1f, PaO2=%.1f, PaCO2=%.1f mmHg, SaO2=%.1f%%, V/Q=%.2f | 3500m SaO2=%.1f%%\n",
              r_frc.pao2_alveolar_mmhg, r_frc.pao2_arterial_mmhg, r_frc.paco2_arterial_mmhg,
              r_frc.sao2_pct, r_frc.vq_ratio, r_alt.sao2_pct);

  BS_CHECK(r_frc.tlc_l > 4.2f && r_frc.tlc_l < 6.5f, "F23 TLC out of adult range");
  BS_CHECK(r_m25.tlc_l > r_frc.tlc_l + 0.5f, "Male TLC must exceed Female TLC");
  BS_CHECK(r_f85.fev1_fvc_ratio < r_frc.fev1_fvc_ratio - 0.05f, "85y FEV1/FVC must decline with adult aging");
  BS_CHECK(r_f85.rv_l / r_f85.tlc_l > r_frc.rv_l / r_frc.tlc_l + 0.06f, "85y RV/TLC must increase with aging");
  BS_CHECK(r_mid.airflow_l_s > 0.1f && r_mid.alveolar_pressure_cmh2o < -0.1f, "Mid-inspiration must draw negative alveolar pressure");
  BS_CHECK(r_exp.airflow_l_s < -0.1f && r_exp.alveolar_pressure_cmh2o > 0.1f, "Early expiration must generate positive alveolar pressure");
  BS_CHECK(r_pk.intrapleural_pressure_cmh2o < r_frc.intrapleural_pressure_cmh2o - 1.2f, "Intrapleural pressure must drop on inspiration");
  BS_CHECK(r_ex.minute_ventilation_l_min > r_pk.minute_ventilation_l_min * 3.0f, "Exercise must strongly raise minute ventilation");
  BS_CHECK(r_frc.sao2_pct > 95.0f && r_frc.sao2_pct <= 99.9f, "Sea-level resting SaO2 must be 95-99.9%");
  BS_CHECK(r_alt.pao2_arterial_mmhg < r_frc.pao2_arterial_mmhg - 25.0f && r_alt.sao2_pct < r_frc.sao2_pct - 3.0f,
           "High altitude (3500 m) must reduce PaO2 and SaO2");

  // 2. Clinical 3D Respiratory Atlas & Cardiopulmonary Thorax Integration Audit (F23, M25, F85)
  const char* ssm_candidates[] = {
      "vault_staging/openskeleton/bs_osteology_ssm.bin",
      "../vault_staging/openskeleton/bs_osteology_ssm.bin",
  };
  OsteologySsmModel ssm;
  for (const char* p : ssm_candidates) {
    if (std::filesystem::exists(p) && ssm.load(p)) break;
  }
  const char* atlas_candidates[] = {
      "vault_staging/bodyparts3d/bs_organ_atlas.bin",
      "../vault_staging/bodyparts3d/bs_organ_atlas.bin",
  };
  for (const char* p : atlas_candidates) {
    if (std::filesystem::exists(p)) {
      OrganAtlas::register_search_dir_from_file(p);
      break;
    }
  }

  auto build_thorax = [&](const BodyGenome& g) {
    const auto dp = derive_dimorphism_profile(g);
    return ssm.is_loaded() ? ssm.evaluate_region(BoneIsolationTarget::ThoracicCage, g, dp, true, 0.0f)
                           : build_isolated_bone(g, BoneIsolationTarget::ThoracicCage, 1.4f);
  };

  auto sk_f23 = build_thorax(gf23);
  auto sk_m25 = build_thorax(gm25);
  auto sk_f85 = build_thorax(gf85);

  // Attach Wave 1 Heart + Wave 2 Respiratory together on the same thorax!
  CardiacOrganOptions copt{};
  copt.cardiac_phase_01 = 0.85f;
  (void)attach_cardiac_organs_to_skeleton(sk_f23, gf23, copt);
  (void)attach_cardiac_organs_to_skeleton(sk_m25, gm25, copt);
  (void)attach_cardiac_organs_to_skeleton(sk_f85, gf85, copt);

  RespiratoryOrganOptions ropt{};
  ropt.respiration_phase_01 = 0.00f;  // FRC
  const auto res_f23 = attach_respiratory_organs_to_skeleton(sk_f23, gf23, ropt);
  const auto res_m25 = attach_respiratory_organs_to_skeleton(sk_m25, gm25, ropt);
  const auto res_f85 = attach_respiratory_organs_to_skeleton(sk_f85, gf85, ropt);

  BS_CHECK(res_f23.used_mri_atlas, "Expected BORG0001 Wave 2 MRI respiratory atlas to load");
  BS_CHECK(res_f23.atlas_structures_built >= 18u, "Expected 18 Wave-2 structures (5 lobes, trachea, 4 larynx, 7 bronchi, diaphragm)");
  BS_CHECK(res_f23.organ_mesh_parts_added == 5u, "Expected 5 assembled respiratory organ parts");
  // Strict morph=1 fixed topology invariant across F23, M25, F85!
  BS_CHECK(res_f23.total_vertices_added == res_m25.total_vertices_added &&
           res_f23.total_vertices_added == res_f85.total_vertices_added,
           "Wave 2 respiratory meshes must satisfy strict morph=1 fixed vertex topology across sex & age");
  BS_CHECK(res_f23.total_triangles_added == res_m25.total_triangles_added &&
           res_f23.total_triangles_added == res_f85.total_triangles_added,
           "Wave 2 respiratory meshes must satisfy strict morph=1 fixed triangle topology across sex & age");

  // Finite coordinate & unit normal hygiene across all respiratory parts
  for (const auto& pt : sk_f23.parts) {
    if (pt.name.rfind("Organ_", 0) != 0) continue;
    for (float v : pt.positions) BS_CHECK(std::isfinite(v), "Non-finite organ vertex position");
    for (float n : pt.normals) BS_CHECK(std::isfinite(n), "Non-finite organ vertex normal");
  }

  // Clearance & anatomical invariants audit
  const auto clr_f23 = audit_respiratory_thoracic_clearance(sk_f23, 1.0f, true);
  const auto anat_f23 = audit_respiratory_anatomy(sk_f23, gf23);
  const auto anat_m25 = audit_respiratory_anatomy(sk_m25, gm25);

  std::printf("[respiratory_test] F23 Anatomy: R=%.0f cm3, L=%.0f cm3, Total=%.0f cm3 (R=%.1f%%) | Diaph R-L=%+.1f mm | CarinaGap=%.2f mm | HeartOverlap=%zu\n",
              anat_f23.right_lung_volume_cm3, anat_f23.left_lung_volume_cm3, anat_f23.total_lung_volume_cm3,
              anat_f23.right_lung_fraction * 100.0f, anat_f23.diaphragm_rl_delta_mm,
              anat_f23.trachea_to_bronchi_gap_mm, anat_f23.heart_lung_overlap_verts);
  std::printf("[respiratory_test] M25 Lung Vol=%.0f cm3 | F23 Bone Pen=%zu/%zu (max=%.2f mm)\n",
              anat_m25.total_lung_volume_cm3, clr_f23.penetrating_verts, clr_f23.total_organ_verts, clr_f23.max_penetration_mm);

  BS_CHECK(anat_f23.valid, "Respiratory anatomy audit invalid");
  BS_CHECK(anat_f23.right_lung_volume_cm3 > anat_f23.left_lung_volume_cm3,
           "Anatomical Right Lung (3 lobes) must exceed Left Lung (2 lobes + cardiac notch)");
  BS_CHECK(anat_f23.total_lung_volume_cm3 > 1600.0f && anat_f23.total_lung_volume_cm3 < 4600.0f,
           "F23 resting lung volume out of adult FRC anatomical bounds");
  BS_CHECK(anat_m25.total_lung_volume_cm3 > anat_f23.total_lung_volume_cm3 * 1.05f,
           "Adult Male resting lung volume must exceed Female");
  BS_CHECK(anat_f23.diaphragm_rl_delta_mm > 6.0f && anat_f23.diaphragm_rl_delta_mm < 35.0f,
           "Right hemidiaphragm dome (over liver) must sit 6-35 mm higher than Left dome");
  BS_CHECK(anat_f23.trachea_to_bronchi_gap_mm < 6.0f, "Trachea-to-Main-Bronchi carina junction must be continuous");
  BS_CHECK(clr_f23.penetrating_verts == 0u, "Zero respiratory organ vertices may penetrate thoracic bones");

  // 3. Peak Inspiration Tidal Expansion Check (lung volume must visibly expand at phase=0.37!)
  ropt.respiration_phase_01 = 0.37f;
  ropt.breath_effort_01 = 0.45f;
  (void)attach_respiratory_organs_to_skeleton(sk_f23, gf23, ropt);
  const auto anat_insp = audit_respiratory_anatomy(sk_f23, gf23);
  std::printf("[respiratory_test] Dynamic Inspiration: FRC=%.0f cm3 -> PeakInsp=%.0f cm3 (%+.0f cm3) | DiaphR=%.3f -> %.3f m\n",
              anat_f23.total_lung_volume_cm3, anat_insp.total_lung_volume_cm3,
              anat_insp.total_lung_volume_cm3 - anat_f23.total_lung_volume_cm3,
              anat_f23.diaphragm_right_dome_y_m, anat_insp.diaphragm_right_dome_y_m);
  BS_CHECK(anat_insp.total_lung_volume_cm3 > anat_f23.total_lung_volume_cm3 + 180.0f,
           "Inspiratory expansion must enlarge 3D lung volume by >= 180 cm3");
  BS_CHECK(anat_insp.diaphragm_right_dome_y_m < anat_f23.diaphragm_right_dome_y_m - 0.008f,
           "Diaphragm dome must descend during active inspiration");

  // 4. Anterior Cutaway & AirwayOnly Mode Verification
  ropt.lung_mode = LungViewMode::AnteriorCutaway;
  const auto res_cut = attach_respiratory_organs_to_skeleton(sk_f23, gf23, ropt);
  size_t alveolar_cut_verts = 0u;
  for (const auto& pt : sk_f23.parts) {
    if (pt.name == "Organ_LungRightLobes" || pt.name == "Organ_LungLeftLobes") {
      for (uint8_t m : pt.vertex_material) {
        if (m == static_cast<uint8_t>(BoneMaterialKind::LungCutParenchyma)) ++alveolar_cut_verts;
      }
    }
  }
  BS_CHECK(res_cut.organ_mesh_parts_added == 5u && alveolar_cut_verts >= 400u,
           "AnteriorCutaway must slice anterior lobes and synthesize recessed spongy LungCutParenchyma caps");
  ropt.lung_mode = LungViewMode::AirwayOnly;
  const auto res_air = attach_respiratory_organs_to_skeleton(sk_f23, gf23, ropt);
  BS_CHECK(res_air.organ_mesh_parts_added == 3u, "AirwayOnly must emit TracheaLarynx, BronchialTree & Diaphragm");

  std::printf("[PASS] bs_respiratory_organ_test (18 Wave-2 structures, 5 lobes, 19-segment airway, diaphragm, GLI-2012)\n");
  return 0;
}
