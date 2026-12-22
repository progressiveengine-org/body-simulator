// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_micro_bones.h"
#include "anatomy/skeleton_pathology.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "core/demographics_facts.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

float mean_radius_span(const bs::anatomy::ProceduralSkeleton& s, const std::string& pfx) {
  float mn = 1e9f, mx = -1e9f;
  for (const auto& p : s.parts) {
    if (p.name.find(pfx) != std::string::npos) {
      for (size_t i = 0; i < p.positions.size(); i += 3u) {
        mn = std::min(mn, p.positions[i]);
        mx = std::max(mx, p.positions[i]);
      }
    }
  }
  return (mx > mn) ? (mx - mn) : 0.0f;
}

}  // namespace

int main() {
  // 1. Schema validation for Dental Caries (ICDAS 0..6 & FDI permanent adult tooth numbers)
  bs::BodyGenome g{};
  check(bs::validate_body_genome(g).empty(), "default genome must pass validation");
  {
    bs::BodyGenome bad = g;
    bad.skeletal_pathology.caries_icdas_stage = 7u;
    check(!bs::validate_body_genome(bad).empty(), "ICDAS stage > 6 must be rejected");
    bad.skeletal_pathology.caries_icdas_stage = 5u;
    bad.skeletal_pathology.caries_fdi_tooth = 55u;  // Pediatric primary tooth forbidden!
    check(!bs::validate_body_genome(bad).empty(), "deciduous pediatric FDI tooth 55 must be rejected");
  }

  // 2. Dental Caries clinical & biomechanical bite-force degradation (ICDAS 1 -> 6)
  bs::BodyGenome g_icdas2 = g;
  g_icdas2.skeletal_pathology.kind = bs::SkeletalPathologyKind::DentalCaries;
  g_icdas2.skeletal_pathology.severity_01 = 0.25;
  g_icdas2.skeletal_pathology.caries_icdas_stage = 2u;

  bs::BodyGenome g_icdas6 = g;
  g_icdas6.skeletal_pathology.kind = bs::SkeletalPathologyKind::DentalCaries;
  g_icdas6.skeletal_pathology.severity_01 = 0.95;
  g_icdas6.skeletal_pathology.caries_icdas_stage = 6u;
  g_icdas6.skeletal_pathology.periapical_osteolysis = true;

  const auto imp_h = bs::anatomy::compute_pathology_biomech_impact(g);
  const auto imp_2 = bs::anatomy::compute_pathology_biomech_impact(g_icdas2);
  const auto imp_6 = bs::anatomy::compute_pathology_biomech_impact(g_icdas6);
  check(imp_h.bite_force_factor == 1.0 && imp_h.icdas_stage == 0, "Healthy baseline must have 1.0 bite force & ICDAS 0");
  check(imp_2.icdas_stage == 2 && imp_6.icdas_stage == 6, "ICDAS stage must match configured stage");
  check(imp_6.icd11_code == "DA08.0", "Dental Caries ICD-11 code must be DA08.0");
  check(imp_6.bite_force_factor < 0.50 && imp_6.bite_force_factor < imp_2.bite_force_factor,
        "ICDAS 6 pulp-exposing caries must sharply reduce functional bite force vs ICDAS 2");
  check(imp_6.adult_prevalence_pct > 30.0 && imp_6.adult_prevalence_pct < 50.0,
        "global adult permanent-tooth caries prevalence must lie in physiological 30-50% band");

  const auto facts_h = bs::compute_biomechanical_facts(g);
  const auto facts_6 = bs::compute_biomechanical_facts(g_icdas6);
  check(facts_6.max_molar_bite_force_kgf < facts_h.max_molar_bite_force_kgf * 0.55,
        "Demographics/Biomechanical facts must propagate Dental Caries bite force loss");

  // 3. Multi-Layer High-Res Mandibular First Molar (`FDI 46`) Specimen Audit & Fixed-Topology Morph Check
  const auto molar_y23 = bs::anatomy::build_molar_caries_specimen(g_icdas6);
  const auto rep_m = bs::anatomy::audit_molar_caries_specimen(molar_y23, g_icdas6);
  check(rep_m.all_passed() && rep_m.has_caries_lesion && rep_m.has_periapical_osteolysis,
        "MolarCariesSpecimen must synthesize Enamel, Dentin, Pulp+Canals, CariesLesion, PeriapicalOsteolysis, AlveolarBone & IAN");

  bs::BodyGenome g_m82 = g_icdas6;
  g_m82.age_years = 82.0;
  g_m82.sex = bs::BiologicalSex::Male;
  const auto molar_m82 = bs::anatomy::build_molar_caries_specimen(g_m82);
  check(molar_m82.total_vertices() == molar_y23.total_vertices() &&
            molar_m82.total_triangles() == molar_y23.total_triangles(),
        "MolarCariesSpecimen must preserve 100% identical vertex/triangle topology across sex & age for GPU morphing");

  // 4. Proximal Femur Wolff's Law Trabeculae & Ward's Triangle (Young Singh 6 vs Elderly/Osteoporotic Singh 2-3)
  const auto fem_y23 = bs::anatomy::build_femur_proximal_trabecular(nullptr, g, nullptr);
  const auto rep_f23 = bs::anatomy::audit_femur_trabecular_specimen(fem_y23, g);
  check(rep_f23.all_passed() && rep_f23.singh_index_grade >= 5,
        "Young adult proximal femur must pass all trabecular/Ward's/nutrient checks with Singh Grade >= 5");

  bs::BodyGenome g_f82 = g;
  g_f82.age_years = 82.0;
  g_f82.skeletal_pathology.kind = bs::SkeletalPathologyKind::OsteoporosisSevere;
  g_f82.skeletal_pathology.severity_01 = 0.85;
  const auto fem_f82 = bs::anatomy::build_femur_proximal_trabecular(nullptr, g_f82, nullptr);
  const auto rep_f82 = bs::anatomy::audit_femur_trabecular_specimen(fem_f82, g_f82);
  check(rep_f82.all_passed() && rep_f82.singh_index_grade <= 3,
        "Elderly osteoporotic femur must reduce Singh Index grade <= 3");
  check(mean_radius_span(fem_f82, "WardsTriangle") > mean_radius_span(fem_y23, "WardsTriangle") * 1.35f,
        "Ward's Triangle osteopenia void must physically expand with age & osteoporosis");

  // 5. Full Clinical CT SSM Integration (MolarCaries + FemurProximalTrabecular + Cervical/Lumbar/Sacral/Mandible canals)
  const std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (std::filesystem::exists(ssm_path)) {
    bs::anatomy::OsteologySsmModel ssm;
    check(ssm.load(ssm_path), "CT SSM load must succeed");
    const auto df = bs::anatomy::derive_dimorphism_profile(g);
    const auto dm = bs::anatomy::derive_dimorphism_profile(g_m82);
    const auto fem_ref = ssm.evaluate_bone(ssm.find_bone("Femur_R"), g, df, 0u, false);

    const auto fem_ct_f = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FemurProximalTrabecular, g, df, true, 0.0f, &fem_ref);
    const auto fem_ct_m = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FemurProximalTrabecular, g_m82, dm, true, 0.0f, &fem_ref);
    check(fem_ct_f.total_vertices() == fem_ct_m.total_vertices() &&
              fem_ct_f.total_triangles() == fem_ct_m.total_triangles(),
          "CT FemurProximalTrabecular must preserve identical vertex/triangle topology for morph=1");

    const auto cerv = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CervicalSpineC1C7, g, df, true);
    const auto lum4 = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::LumbarVertebraL4, g, df, true);
    const auto sacr = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::SacrumCoccyx, g, df, true);
    const auto mand = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::Mandible, g_icdas6, df, true);

    bool has_va = false, has_l4_bv = false, has_sac_n = false, has_ian = false, has_mand_caries = false;
    for (const auto& p : cerv.parts) if (p.name.find("VertebralArteries") != std::string::npos) has_va = true;
    for (const auto& p : lum4.parts) if (p.name.find("Basivertebral") != std::string::npos) has_l4_bv = true;
    for (const auto& p : sacr.parts) if (p.name.find("CanalisSacralis") != std::string::npos) has_sac_n = true;
    for (const auto& p : mand.parts) {
      if (p.name.find("CanalisMandibulae") != std::string::npos) has_ian = true;
      if (p.material == bs::anatomy::BoneMaterialKind::CariesLesion) has_mand_caries = true;
    }
    check(has_va, "CervicalSpineC1C7 must include bilateral vertebral arteries through foramina transversaria");
    check(has_l4_bv, "LumbarVertebraL4 must include basivertebral venous foramen & cauda equina");
    check(has_sac_n, "SacrumCoccyx must include canalis sacralis & S1-S4 sacral nerve roots");
    check(has_ian && has_mand_caries, "Mandible must include inferior alveolar canals & active Dental Caries lesions");

    // 6. Verify Coccyx anatomical width (no oversized lateral wings!) + Rig Capsule Self-Collision Solver
    const auto coc = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::Coccyx, g, df, true);
    float coc_minx = 1e9f, coc_maxx = -1e9f;
    for (const auto& p : coc.parts) {
      for (size_t i = 0; i < p.positions.size(); i += 3u) {
        coc_minx = std::min(coc_minx, p.positions[i]);
        coc_maxx = std::max(coc_maxx, p.positions[i]);
      }
    }
    const float coc_width_mm = (coc_maxx - coc_minx) * 1000.0f;
    check(coc_width_mm > 12.0f && coc_width_mm < 22.5f,
          "Coccyx Co1 anatomical width must stay compact (12-22.5 mm, no protruding wing pegs)");

    const auto full_ct = ssm.evaluate_full_skeleton(g, df, true, 0.006f);
    const auto rig = bs::anatomy::extract_ct_skeleton_rig(full_ct);

    // 6a. Overhead arm raise (-168 deg) angled sharply INWARD (28 deg) straight into the skull must deflect off Cranium!
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> e_head{};
    e_head[8] = {-168.0f, 0.0f,  28.0f};  // Left arm raised overhead & angled sharply INWARD into skull!
    e_head[9] = {-168.0f, 0.0f, -28.0f};  // Right arm raised overhead & angled sharply INWARD into skull!
    const auto col_head = bs::anatomy::resolve_rig_self_collisions(rig, e_head);
    if (!(col_head.deflected_off_cranium && col_head.min_clearance_mm > -3.0f)) {
      std::fprintf(stderr, "  DEBUG col_head: deflected=%d contacts=%u min_clr=%.2f mm e8=(%.1f,%.1f,%.1f) e9=(%.1f,%.1f,%.1f)\n",
                   col_head.deflected_off_cranium ? 1 : 0, col_head.contacts_resolved, col_head.min_clearance_mm,
                   e_head[8][0], e_head[8][1], e_head[8][2], e_head[9][0], e_head[9][1], e_head[9][2]);
    }
    check(col_head.deflected_off_cranium && col_head.min_clearance_mm > -3.0f,
          "Raising arms into skull must automatically deflect shoulder cleanly around Cranium with zero clip");

    // 6b. Deep Ergonomic Squat with arms deliberately pushed inward into thighs must deflect cleanly around legs!
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> e_squat{};
    e_squat[1] = {20.0f, 0.0f, 0.0f}; e_squat[2] = {12.0f, 0.0f, 0.0f};
    e_squat[14] = {-96.0f, 12.0f, 10.0f}; e_squat[15] = {-96.0f, -12.0f, -10.0f};
    e_squat[16] = {102.0f, 0.0f, 0.0f};   e_squat[17] = {102.0f, 0.0f, 0.0f};
    e_squat[8] = {-44.0f, -22.0f, 2.0f};  e_squat[9] = {-44.0f, 22.0f, -2.0f};
    e_squat[10] = {-42.0f, 0.0f, 0.0f};   e_squat[11] = {-42.0f, 0.0f, 0.0f};
    const auto col_squat = bs::anatomy::resolve_rig_self_collisions(rig, e_squat, {18.0f, 0.0f, 0.0f});
    check(col_squat.deflected_off_thigh && col_squat.min_clearance_mm > -3.0f,
          "Ergonomic Squat must deflect arms cleanly around thighs/knees with zero interpenetration");

    std::printf("[dental_micro_test] CT Molar=%zu tris | CT FemurTrab=%zu tris | CoccyxW=%.1f mm | RigCol(head=%.1fmm, squat=%.1fmm) OK\n",
                molar_y23.total_triangles(), fem_ct_f.total_triangles(), coc_width_mm,
                col_head.min_clearance_mm, col_squat.min_clearance_mm);
  }

  std::printf("[dental_micro_test] Bite force: %.1f kgf (Healthy) -> %.1f kgf (ICDAS 6) | Singh Grade: %d -> %d\n",
              facts_h.max_molar_bite_force_kgf, facts_6.max_molar_bite_force_kgf,
              rep_f23.singh_index_grade, rep_f82.singh_index_grade);
  std::printf("bs_dental_micro_test PASSED.\n");
  return 0;
}
