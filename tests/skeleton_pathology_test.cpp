// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_pathology.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "core/demographics_facts.h"
#include "physics/ergonomic_load_solver.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

bs::anatomy::SkeletonRig make_synthetic_rig() {
  bs::anatomy::SkeletonRig r{};
  struct P { int par; float x, y, z; };
  static constexpr P kP[bs::anatomy::kRigJointCount] = {
      {-1, 0.00f, 0.96f, 0.00f}, {0, 0.00f, 1.04f, -0.02f}, {1, 0.00f, 1.24f, -0.03f},
      {2, 0.00f, 1.48f, -0.01f}, {3, 0.00f, 1.58f,  0.00f}, {4, 0.00f, 1.54f,  0.04f},
      {2, 0.10f, 1.44f,  0.00f}, {2,-0.10f, 1.44f,  0.00f}, {6, 0.19f, 1.42f, -0.01f},
      {7,-0.19f, 1.42f, -0.01f}, {8, 0.21f, 1.12f, -0.01f}, {9,-0.21f, 1.12f, -0.01f},
      {10,0.22f, 0.86f,  0.01f}, {11,-0.22f, 0.86f, 0.01f}, {0, 0.09f, 0.90f,  0.00f},
      {0,-0.09f, 0.90f,  0.00f}, {14,0.09f, 0.48f,  0.01f}, {15,-0.09f, 0.48f, 0.01f},
      {16,0.09f, 0.07f,  0.00f}, {17,-0.09f, 0.07f, 0.00f},
  };
  for (uint32_t i = 0; i < bs::anatomy::kRigJointCount; ++i) {
    r.joints[i].id = static_cast<bs::anatomy::RigJointId>(i);
    r.joints[i].parent = kP[i].par;
    r.joints[i].pivot = {kP[i].x, kP[i].y, kP[i].z};
  }
  return r;
}

bs::anatomy::ProceduralSkeleton make_minimal_skeleton() {
  bs::anatomy::ProceduralSkeleton skel;
  auto add_box = [&](const std::string& name, float cx, float cy, float cz, float hx, float hy, float hz,
                     bs::anatomy::BoneMaterialKind mat = bs::anatomy::BoneMaterialKind::CorticalBone) {
    bs::anatomy::ProceduralBoneMesh m;
    m.name = name;
    m.material = mat;
    m.hounsfield_units = (mat == bs::anatomy::BoneMaterialKind::CorticalBone) ? 1350.0f : 120.0f;
    // Subdivided cylinder/box with enough vertices for cortical deformation & lytic focus sampling
    const int ny = 14, na = 16;
    for (int iy = 0; iy <= ny; ++iy) {
      const float y = cy - hy + (2.0f * hy * static_cast<float>(iy)) / static_cast<float>(ny);
      for (int ia = 0; ia <= na; ++ia) {
        const float a = (2.0f * 3.14159265f * static_cast<float>(ia)) / static_cast<float>(na);
        const float x = cx + std::cos(a) * hx;
        const float z = cz + std::sin(a) * hz;
        m.positions.push_back(x); m.positions.push_back(y); m.positions.push_back(z);
        m.normals.push_back(std::cos(a)); m.normals.push_back(0.0f); m.normals.push_back(std::sin(a));
        m.vertex_ao.push_back(220u);
      }
    }
    const int st = na + 1;
    for (int iy = 0; iy < ny; ++iy) {
      for (int ia = 0; ia < na; ++ia) {
        const uint32_t a = static_cast<uint32_t>(iy * st + ia);
        const uint32_t b = a + 1u;
        const uint32_t c = a + static_cast<uint32_t>(st);
        const uint32_t d = c + 1u;
        m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
        m.indices.push_back(b); m.indices.push_back(d); m.indices.push_back(c);
      }
    }
    skel.parts.push_back(std::move(m));
  };

  add_box("Head",    0.00f, 1.62f, 0.00f, 0.08f, 0.10f, 0.09f);
  add_box("T1",      0.00f, 1.44f, -0.02f, 0.018f, 0.012f, 0.016f);
  add_box("T8",      0.00f, 1.28f, -0.03f, 0.020f, 0.014f, 0.018f);
  add_box("L4",      0.00f, 1.08f, -0.02f, 0.024f, 0.016f, 0.020f);
  add_box("L5",      0.00f, 1.03f, -0.02f, 0.025f, 0.016f, 0.020f);
  add_box("IntervertebralDiscs23", 0.00f, 1.055f, -0.02f, 0.023f, 0.006f, 0.018f,
          bs::anatomy::BoneMaterialKind::IntervertebralDisc);
  add_box("Pelvis_R", -0.09f, 0.94f, 0.00f, 0.06f, 0.09f, 0.06f);
  add_box("Femur_R", -0.09f, 0.69f, 0.00f, 0.020f, 0.21f, 0.020f);
  add_box("Tibia_R", -0.09f, 0.27f, 0.00f, 0.018f, 0.19f, 0.018f);
  return skel;
}

}  // namespace

int main() {
  // 1. Genome schema validation for skeletal pathologies
  bs::BodyGenome healthy{};
  check(bs::validate_body_genome(healthy).empty(), "default healthy genome must pass validation");
  check(healthy.skeletal_pathology.kind == bs::SkeletalPathologyKind::Healthy, "default pathology must be Healthy");

  {
    bs::BodyGenome bad = healthy;
    bad.skeletal_pathology.severity_01 = 1.4;
    check(!bs::validate_body_genome(bad).empty(), "severity > 1.0 must be rejected");
    bad.skeletal_pathology.severity_01 = 0.5;
    bad.skeletal_pathology.cobb_angle_deg = 85.0;
    check(!bs::validate_body_genome(bad).empty(), "cobb_angle_deg > 65.0 must be rejected");
  }

  // 2. Osteosarcoma (Distal Femur) — 3D sunburst + Codman + lytic core + Mirels + fracture collapse
  bs::BodyGenome osteo = healthy;
  osteo.skeletal_pathology.kind = bs::SkeletalPathologyKind::OsteosarcomaDistalFemur;
  osteo.skeletal_pathology.severity_01 = 0.85;
  check(bs::validate_body_genome(osteo).empty(), "valid osteosarcoma genome must pass validation");

  const auto imp_osteo = bs::anatomy::compute_pathology_biomech_impact(osteo);
  check(imp_osteo.femur_strength_factor < 0.45, "osteosarcoma must slash femoral strength by >55%");
  check(imp_osteo.mirels_score >= 9, "advanced distal femur osteosarcoma must score Mirels >= 9");
  check(imp_osteo.annual_incidence_per_million > 2.0 && imp_osteo.annual_incidence_per_million < 8.0,
        "adult osteosarcoma incidence must be clinically realistic (~3-5/million/yr)");

  auto skel_osteo = make_minimal_skeleton();
  const size_t base_parts = skel_osteo.parts.size();
  bs::anatomy::apply_skeletal_pathology_to_skeleton(skel_osteo, osteo);
  check(skel_osteo.parts.size() == base_parts + 2u, "osteosarcoma must synthesize tumor + lytic core meshes");
  bool saw_neoplastic = false, saw_lytic = false;
  for (const auto& p : skel_osteo.parts) {
    if (p.material == bs::anatomy::BoneMaterialKind::NeoplasticOsteoid && p.indices.size() > 1500u) saw_neoplastic = true;
    if (p.material == bs::anatomy::BoneMaterialKind::OsteolyticLesion && p.indices.size() > 300u) saw_lytic = true;
  }
  check(saw_neoplastic && saw_lytic, "osteosarcoma must contain both NeoplasticOsteoid sunburst & OsteolyticLesion core");

  // Biomechanics & Facts coupling: Osteosarcoma drastically cuts Femur fracture tolerance & elevates ThighR stress!
  const auto facts_h = bs::compute_biomechanical_facts(healthy);
  const auto facts_o = bs::compute_biomechanical_facts(osteo);
  check(facts_o.femur_bending_fracture_kgf < facts_h.femur_bending_fracture_kgf * 0.45,
        "facts femur fracture tolerance must drop sharply under osteosarcoma");
  check(facts_o.mirels_score >= 9, "facts must report Mirels score >= 9");

  const auto rig = make_synthetic_rig();
  bs::physics::RigPoseDegrees neutral{};
  const auto bag15 = bs::physics::make_load_preset(bs::physics::LoadAttachmentPreset::RightHandBag, 15.0);
  const auto load_h = bs::physics::evaluate_body_loads(healthy, rig, neutral, bag15);
  const auto load_o = bs::physics::evaluate_body_loads(osteo, rig, neutral, bag15);
  check(load_o.femur_fracture_limit_kgf < load_h.femur_fracture_limit_kgf * 0.45,
        "RNEA femur fracture limit must drop under osteosarcoma");
  check(load_o.joints[static_cast<size_t>(bs::anatomy::RigJointId::ThighR)].stress_ratio_01 >
            load_h.joints[static_cast<size_t>(bs::anatomy::RigJointId::ThighR)].stress_ratio_01 * 2.0,
        "RNEA right thigh stress ratio must spike >2x under distal femur osteosarcoma");
  check(load_o.pathologic_fracture_imminent, "osteosarcoma with Mirels >= 9 must flag imminent pathologic fracture");

  // 3. Multiple Myeloma — raindrop skull & lytic defects + L5/S1 strength collapse
  bs::BodyGenome myeloma = healthy;
  myeloma.age_years = 68.0;
  myeloma.skeletal_pathology = {bs::SkeletalPathologyKind::MultipleMyelomaLytic, 0.80, 0.0, true};
  auto skel_mm = make_minimal_skeleton();
  bs::anatomy::apply_skeletal_pathology_to_skeleton(skel_mm, myeloma);
  bool saw_raindrop = false;
  for (const auto& p : skel_mm.parts) {
    if (p.name == "OsteolyticCranium_Raindrop" && p.material == bs::anatomy::BoneMaterialKind::OsteolyticLesion) {
      saw_raindrop = true;
    }
  }
  check(saw_raindrop, "multiple myeloma must synthesize cranial raindrop lytic lesions");
  check(bs::anatomy::compute_pathology_biomech_impact(myeloma).l5_s1_strength_factor < 0.60,
        "multiple myeloma must reduce L5/S1 vertebral strength");

  // 4. Severe Osteoporosis — WHO T-score <= -2.5 & T8 anterior wedge height compression
  bs::BodyGenome op = healthy;
  op.age_years = 78.0;
  op.skeletal_pathology = {bs::SkeletalPathologyKind::OsteoporosisSevere, 0.85, 0.0, true};
  const auto imp_op = bs::anatomy::compute_pathology_biomech_impact(op);
  check(imp_op.bmd_t_score <= -2.5, "severe osteoporosis must yield WHO T-score <= -2.5");
  auto skel_op = make_minimal_skeleton();
  float t8_hu_before = skel_op.parts[2].hounsfield_units;
  bs::anatomy::apply_skeletal_pathology_to_skeleton(skel_op, op);
  check(skel_op.parts[2].hounsfield_units < t8_hu_before - 250.0f, "osteoporosis must reduce vertebral HU");

  // 5. Adult Scoliosis — 3D lateral coronal displacement on thoracic spine
  bs::BodyGenome scol = healthy;
  scol.skeletal_pathology = {bs::SkeletalPathologyKind::AdultScoliosis, 0.85, 42.0, false};
  auto skel_sc = make_minimal_skeleton();
  bs::anatomy::apply_skeletal_pathology_to_skeleton(skel_sc, scol);
  double t8_mean_x = 0.0;
  for (size_t i = 0; i < skel_sc.parts[2].positions.size(); i += 3u) t8_mean_x += skel_sc.parts[2].positions[i];
  t8_mean_x /= static_cast<double>(skel_sc.parts[2].positions.size() / 3u);
  check(std::fabs(t8_mean_x) > 0.008, "42-deg scoliosis must shift thoracic spine laterally in 3D");

  // 6. Ankylosing Spondylitis ("Bamboo Spine") — syndesmophytes + rigid spinal ROM in optimizer!
  bs::BodyGenome ank = healthy;
  ank.skeletal_pathology = {bs::SkeletalPathologyKind::AnkylosingSpondylitis, 0.90, 0.0, true};
  const auto imp_as = bs::anatomy::compute_pathology_biomech_impact(ank);
  check(imp_as.spinal_rom_factor < 0.30, "bamboo spine must restrict spinal ROM <30%");
  auto skel_as = make_minimal_skeleton();
  bs::anatomy::apply_skeletal_pathology_to_skeleton(skel_as, ank);
  bool saw_synd = false;
  for (const auto& p : skel_as.parts) {
    if (p.material == bs::anatomy::BoneMaterialKind::SyndesmophyteOssification) saw_synd = true;
  }
  check(saw_synd, "ankylosing spondylitis must generate SyndesmophyteOssification bamboo bridges");
  const auto opt_h = bs::physics::optimize_ergonomic_posture(healthy, rig, neutral, bag15);
  const auto opt_as = bs::physics::optimize_ergonomic_posture(ank, rig, neutral, bag15);
  check(std::fabs(opt_as.optimized_pose_deg[1][2]) <= 18.0f * static_cast<float>(imp_as.spinal_rom_factor) + 0.05f,
        "bamboo spine must strictly constrain lumbar counterbalance tilt during posture optimization");
  (void)opt_h;

  // 7. Paget's Disease ("Saber Shin") — anterior-lateral tibial bowing
  bs::BodyGenome paget = healthy;
  paget.age_years = 72.0;
  paget.skeletal_pathology = {bs::SkeletalPathologyKind::PagetsDiseaseTibia, 0.85, 0.0, false};
  auto skel_pg = make_minimal_skeleton();
  bs::anatomy::apply_skeletal_pathology_to_skeleton(skel_pg, paget);
  double tib_mean_z = 0.0;
  for (size_t i = 2; i < skel_pg.parts.back().positions.size(); i += 3u) tib_mean_z += skel_pg.parts.back().positions[i];
  tib_mean_z /= static_cast<double>(skel_pg.parts.back().positions.size() / 3u);
  check(tib_mean_z > 0.010, "Paget's disease must produce anterior 'saber shin' tibial bowing");

  // 8. v2 Expanded Bone Tumors, Dental Plaque/Calculus/Hypoplasia & Congenital Anomalies + Multi-Layer Composition!
  {
    using P = bs::SkeletalPathologyKind;
    using S = bs::anatomy::AnatomicalSiteId;
    using T = bs::anatomy::PathologyPlausibilityTier;

    // 8a. Site plausibility validator checks ("where possible vs impossible")
    const auto pl_caries_fem = bs::anatomy::evaluate_pathology_site_plausibility(P::DentalCaries, S::FemurMetaphysis);
    check(pl_caries_fem.tier == T::AnatomicallyImpossible && pl_caries_fem.relative_site_probability_pct == 0.0,
          "Dental caries on femur must be flagged AnatomicallyImpossible");
    const auto pl_caries_en = bs::anatomy::evaluate_pathology_site_plausibility(P::DentalCaries, S::DentalEnamelCrowns);
    check(pl_caries_en.tier == T::ClassicPrimary && pl_caries_en.relative_site_probability_pct > 90.0,
          "Dental caries on enamel crowns must be ClassicPrimary");
    const auto pl_calc_ging = bs::anatomy::evaluate_pathology_site_plausibility(P::DentalPlaqueAndCalculus, S::DentalGingivalCervical);
    check(pl_calc_ging.tier == T::ClassicPrimary && pl_calc_ging.relative_site_probability_pct > 85.0,
          "Dental plaque & calculus on gingival/cervical zone must be ClassicPrimary");
    const auto pl_crib_c7 = bs::anatomy::evaluate_pathology_site_plausibility(P::CervicalRibC7, S::CervicalSpineC7);
    const auto pl_crib_l = bs::anatomy::evaluate_pathology_site_plausibility(P::CervicalRibC7, S::ThoracicLumbarSpine);
    check(pl_crib_c7.tier == T::ClassicPrimary && pl_crib_l.tier == T::AnatomicallyImpossible,
          "Cervical rib must only be valid at C7");
    const auto pl_oc_skull = bs::anatomy::evaluate_pathology_site_plausibility(P::OsteochondromaExostosis, S::CraniumVault);
    check(pl_oc_skull.tier == T::AnatomicallyImpossible,
          "Osteochondroma on intramembranous cranial vault must be AnatomicallyImpossible");
    const auto pl_ew_dia = bs::anatomy::evaluate_pathology_site_plausibility(P::EwingSarcomaDiaphysis, S::FemurDiaphysis);
    check(pl_ew_dia.tier == T::ClassicPrimary, "Ewing sarcoma on femoral diaphysis must be ClassicPrimary");

    // 8b. Composable Multi-Layer Stack: Scoliosis + Dental Plaque/Calculus + Caries(FDI 16) + Ewing + Osteochondroma + Osteoma!
    bs::BodyGenome combo = healthy;
    combo.skeletal_pathology.kind = P::AdultScoliosis;
    combo.skeletal_pathology.severity_01 = 0.60;
    combo.skeletal_pathology.cobb_angle_deg = 24.0;
    bs::SkeletalPathologySpec lay_calc{};
    lay_calc.kind = P::DentalPlaqueAndCalculus;
    lay_calc.severity_01 = 0.85;
    lay_calc.calculus_grade_0to3 = 3u;
    bs::SkeletalPathologySpec lay_caries{};
    lay_caries.kind = P::DentalCaries;
    lay_caries.severity_01 = 0.75;
    lay_caries.caries_fdi_tooth = 16u;
    bs::SkeletalPathologySpec lay_ost{};
    lay_ost.kind = P::CranialOsteoma;
    lay_ost.severity_01 = 0.80;
    bs::SkeletalPathologySpec lay_ewing{};
    lay_ewing.kind = P::EwingSarcomaDiaphysis;
    lay_ewing.severity_01 = 0.80;
    check(bs::add_pathology_layer(combo, lay_calc), "add dental calculus layer must succeed");
    check(bs::add_pathology_layer(combo, lay_caries), "add dental caries layer must succeed");
    check(bs::add_pathology_layer(combo, lay_ost), "add cranial osteoma layer must succeed");
    check(bs::add_pathology_layer(combo, lay_ewing), "add Ewing sarcoma layer must succeed");
    check(bs::validate_body_genome(combo).empty(), "multi-layer pathology genome must pass validation");

    const auto imp_combo = bs::anatomy::compute_pathology_biomech_impact(combo);
    check(imp_combo.active_layer_count == 5u, "multi-layer impact must count all 5 active layers");
    check(imp_combo.dental_calculus_grade == 3 && imp_combo.dental_plaque_index_01 > 0.75,
          "multi-layer impact must preserve dental plaque & grade-3 calculus");
    check(imp_combo.icdas_stage >= 4 && imp_combo.bite_force_factor < 0.75,
          "multi-layer impact must combine caries & periodontal bite force reduction");
    check(imp_combo.mirels_score >= 9 && imp_combo.femur_strength_factor < 0.50,
          "multi-layer impact must capture Ewing femoral strength collapse");

    auto skel_c = make_minimal_skeleton();
    // Add Upper/Lower dentition proxy meshes to verify dental plaque/calculus/caries synthesis
    auto add_arch = [&](const std::string& nm, float cy) {
      bs::anatomy::ProceduralBoneMesh d;
      d.name = nm; d.material = bs::anatomy::BoneMaterialKind::DentalEnamel; d.hounsfield_units = 2650.0f;
      for (int i = 0; i < 32; ++i) {
        const float a = -1.3f + (2.6f * static_cast<float>(i)) / 31.0f;
        d.positions.push_back(std::sin(a) * 0.026f);
        d.positions.push_back(cy);
        d.positions.push_back(0.055f + std::cos(a) * 0.026f);
        d.normals.push_back(std::sin(a)); d.normals.push_back(0.0f); d.normals.push_back(std::cos(a));
        d.vertex_ao.push_back(220u);
      }
      d.indices = {0, 1, 2};
      skel_c.parts.push_back(std::move(d));
    };
    add_arch("UpperDentition16", 1.545f);
    add_arch("LowerDentition16", 1.530f);
    bs::anatomy::apply_skeletal_pathology_to_skeleton(skel_c, combo);

    bool saw_plq = false, saw_calc = false, saw_car = false, saw_ost = false, saw_onion = false;
    for (const auto& p : skel_c.parts) {
      if (p.material == bs::anatomy::BoneMaterialKind::DentalPlaque && !p.indices.empty()) saw_plq = true;
      if (p.material == bs::anatomy::BoneMaterialKind::DentalCalculus && !p.indices.empty()) saw_calc = true;
      if (p.material == bs::anatomy::BoneMaterialKind::CariesLesion && !p.indices.empty()) saw_car = true;
      if (p.name == "CranialOsteoma_FrontalIvory" && !p.indices.empty()) saw_ost = true;
      if (p.name == "EwingSarcomaFemur_R_OnionSkin" && !p.indices.empty()) saw_onion = true;
    }
    check(saw_plq && saw_calc && saw_car && saw_ost && saw_onion,
          "multi-layer stack must synthesize plaque, calculus, caries, cranial osteoma & Ewing onion-skin simultaneously");

    // 8c. Congenital anomalies impact checks (Pectus Excavatum Haller Index + Hallux Valgus HVA + Cervical Rib)
    bs::BodyGenome cong = healthy;
    cong.skeletal_pathology.kind = P::PectusExcavatum;
    cong.skeletal_pathology.severity_01 = 0.85;
    bs::SkeletalPathologySpec hv{}; hv.kind = P::HalluxValgusDeformity; hv.severity_01 = 0.90;
    bs::SkeletalPathologySpec cr{}; cr.kind = P::CervicalRibC7; cr.severity_01 = 0.85; cr.bilateral = true;
    check(bs::add_pathology_layer(cong, hv) && bs::add_pathology_layer(cong, cr), "add congenital layers must succeed");
    const auto imp_cong = bs::anatomy::compute_pathology_biomech_impact(cong);
    check(imp_cong.has_congenital_anomaly && imp_cong.haller_index > 4.5 && imp_cong.hallux_valgus_deg > 35.0,
          "congenital stack must compute elevated Haller Index & Hallux Valgus angle");
  }

  // 9. Optional CT SSM integration check when local bs_osteology_ssm.bin is staged
  const std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (std::filesystem::exists(ssm_path)) {
    bs::anatomy::OsteologySsmModel ssm;
    check(ssm.load(ssm_path), "CT SSM load must succeed");
    const auto df = bs::anatomy::derive_dimorphism_profile(healthy);
    const auto fem_tumor = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FemurRightOsteosarcoma, healthy, df, true);
    check(fem_tumor.parts.size() >= 4u, "CT FemurRightOsteosarcoma must contain cortex + marrow + sunburst + lytic core");

    // Verify real CT SSM dental plaque/calculus + polydactyly + hallux valgus + cervical rib + osteochondroma synthesis!
    bs::BodyGenome g_ct = healthy;
    g_ct.skeletal_pathology.kind = bs::SkeletalPathologyKind::DentalPlaqueAndCalculus;
    g_ct.skeletal_pathology.severity_01 = 0.85;
    const auto cm_calc = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CraniumMandible, g_ct, df, true);
    bool ct_calc = false;
    for (const auto& p : cm_calc.parts) if (p.material == bs::anatomy::BoneMaterialKind::DentalCalculus) ct_calc = true;
    check(ct_calc, "CT CraniumMandible with DentalPlaqueAndCalculus must synthesize radiopaque tartar ledges");

    bs::BodyGenome g_poly = healthy;
    g_poly.skeletal_pathology.kind = bs::SkeletalPathologyKind::PolydactylyHand;
    g_poly.skeletal_pathology.severity_01 = 0.90;
    const auto hand_poly = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::HandRight27, g_poly, df, true);
    bool ct_poly = false;
    for (const auto& p : hand_poly.parts) if (p.name == "PolydactylyHand_6thRay_R") ct_poly = true;
    check(ct_poly, "CT HandRight27 with PolydactylyHand must synthesize 6th finger ray");

    // 10. Comprehensive Restorative Dentistry & Odontopathology CT SSM check:
    //     Titanium Implant (FDI 21) + Gold Crown (FDI 12) + 3-Unit Ceramic Bridge w/ Endo (FDI 46)
    //     + Amalgam Filling (FDI 36) + Deep Cavity & Pus Abscess (FDI 16) + Bruxism Wear + Smoker's Stain!
    {
      using P = bs::SkeletalPathologyKind;
      using M = bs::DentalRestorationMaterial;
      using K = bs::anatomy::BoneMaterialKind;
      using S = bs::anatomy::AnatomicalSiteId;
      using T = bs::anatomy::PathologyPlausibilityTier;

      check(bs::anatomy::evaluate_pathology_site_plausibility(P::DentalImplantFixture, S::JawAlveolarArch).tier == T::ClassicPrimary,
            "Dental implant on jaw alveolar arch must be ClassicPrimary");
      check(bs::anatomy::evaluate_pathology_site_plausibility(P::DentalImplantFixture, S::FemurMetaphysis).tier == T::AnatomicallyImpossible,
            "Dental implant on femur must be AnatomicallyImpossible");
      check(bs::anatomy::evaluate_pathology_site_plausibility(P::DentalDeepCavityAndPus, S::HandDigits).tier == T::AnatomicallyImpossible,
            "Dental deep cavity & pus on hand must be AnatomicallyImpossible");

      bs::BodyGenome g_dent = healthy;
      g_dent.skeletal_pathology.kind = P::DentalImplantFixture;
      g_dent.skeletal_pathology.severity_01 = 0.90;
      g_dent.skeletal_pathology.caries_fdi_tooth = 21u;

      bs::SkeletalPathologySpec l_gold{};
      l_gold.kind = P::DentalCrownAndBridge; l_gold.severity_01 = 0.85; l_gold.caries_fdi_tooth = 12u;
      l_gold.restoration_material = M::GoldAlloy;
      bs::SkeletalPathologySpec l_bridge{};
      l_bridge.kind = P::DentalCrownAndBridge; l_bridge.severity_01 = 0.90; l_bridge.caries_fdi_tooth = 46u;
      l_bridge.restoration_material = M::MonolithicZirconia; l_bridge.include_fixed_bridge = true; l_bridge.include_root_canal_endo = true;
      bs::SkeletalPathologySpec l_fill{};
      l_fill.kind = P::DentalRestorativeFilling; l_fill.severity_01 = 0.85; l_fill.caries_fdi_tooth = 36u;
      l_fill.restoration_material = M::SilverAmalgam;
      bs::SkeletalPathologySpec l_pus{};
      l_pus.kind = P::DentalDeepCavityAndPus; l_pus.severity_01 = 0.90; l_pus.caries_fdi_tooth = 16u;
      bs::SkeletalPathologySpec l_wear{};
      l_wear.kind = P::DentalAttritionBruxism; l_wear.severity_01 = 0.80;
      bs::SkeletalPathologySpec l_stain{};
      l_stain.kind = P::DentalExtrinsicStaining; l_stain.severity_01 = 0.85;

      check(bs::add_pathology_layer(g_dent, l_gold) && bs::add_pathology_layer(g_dent, l_bridge) &&
            bs::add_pathology_layer(g_dent, l_fill) && bs::add_pathology_layer(g_dent, l_pus) &&
            bs::add_pathology_layer(g_dent, l_wear) && bs::add_pathology_layer(g_dent, l_stain),
            "adding 6 restorative & odontopathology layers must succeed");

      const auto imp_d = bs::anatomy::compute_pathology_biomech_impact(g_dent);
      check(imp_d.active_layer_count == 7u && imp_d.has_purulent_abscess &&
            imp_d.dental_restoration_count >= 5u && imp_d.dental_wear_mm > 2.0 && imp_d.dental_stain_index_01 > 0.8,
            "composite dental telemetry must aggregate restorations, abscess, wear & stain");

      const auto cm_dent = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CraniumMandible, g_dent, df, true);
      bool saw_ti = false, saw_gold = false, saw_cer = false, saw_endo = false, saw_am = false, saw_pus = false, saw_wd = false;
      for (const auto& p : cm_dent.parts) {
        if (p.material == K::TitaniumImplant && !p.indices.empty()) saw_ti = true;
        if (p.material == K::DentalGoldAlloy && !p.indices.empty()) saw_gold = true;
        if (p.material == K::DentalCeramicCrown && !p.indices.empty()) saw_cer = true;
        if (p.material == K::GuttaPerchaEndo && !p.indices.empty()) saw_endo = true;
        if (p.material == K::DentalAmalgam && !p.indices.empty()) saw_am = true;
        if (p.material == K::PurulentAbscessPus && !p.indices.empty()) saw_pus = true;
        if (p.name.rfind("DentalWearDentin_", 0) == 0 && !p.indices.empty()) saw_wd = true;
      }
      check(saw_ti && saw_gold && saw_cer && saw_endo && saw_am && saw_pus && saw_wd,
            "CT CraniumMandible must synthesize titanium implant, gold/ceramic crown+bridge, gutta-percha endo, amalgam filling, purulent abscess & bruxism dentin wear");
    }

    std::printf("[patho_test] CT FemurRightOsteosarcoma: %zu parts, %zu tris | CT Restorative Dentistry & Polydactyly PASSED\n",
                fem_tumor.parts.size(), fem_tumor.total_triangles());
  }

  std::printf("[patho_test] Osteosarcoma Femur limit=%.1f -> %.1f kgf (Mirels %d/12) | ThighR stress %.2f -> %.2f\n",
              load_h.femur_fracture_limit_kgf, load_o.femur_fracture_limit_kgf, load_o.mirels_score,
              load_h.joints[15].stress_ratio_01, load_o.joints[15].stress_ratio_01);
  std::printf("bs_skeleton_pathology_test PASSED.\n");
  return 0;
}
