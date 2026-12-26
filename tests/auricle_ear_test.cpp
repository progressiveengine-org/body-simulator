// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/auricle_ear_system.h"
#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/systemic_disease_engine.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Stage 4.13 (v121): SOTA External Ear Anatomy & Genetic Biodiversity ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (has_ssm) bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);

  // 1. Validate all 9 external ear biodiversity preset slugs
  const char* slugs[] = {
      "auto", "canonical", "free_lobule", "attached_lobule", "darwin_tubercle",
      "prominent_flare", "pointed_helix", "cauliflower", "franks_senior"};
  for (const char* sl : slugs) {
    bs::anatomy::AuricleBiodiversityPreset pr{};
    expect(bs::anatomy::parse_auricle_biodiversity_preset(sl, pr), "Auricle preset slug must parse");
  }

  // 2. Validate GWAS genetic coupling (`EDAR` attached earlobe + `ABCC11` dry cerumen on Timur vs free/wet on Hannah)
  //    and clinical CAD -> Frank's sign + senior male tragi hair coupling on Doc (64M)!
  auto eval_char = [&](bs::CharacterGenotypePreset cp, const bs::physiology::SystemicDiseaseStack* ds = nullptr) {
    const auto gt = bs::make_character_genotype_preset(cp);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    return bs::anatomy::evaluate_auricle_biodiversity(bg, gt, bs::anatomy::AuricleBiodiversityPreset::AutoFromCharacter, ds);
  };
  const auto ear_hannah = eval_char(bs::CharacterGenotypePreset::HannahMoeller);
  const auto ear_timur  = eval_char(bs::CharacterGenotypePreset::TimurEckhardt);
  const auto ear_doc    = eval_char(bs::CharacterGenotypePreset::HeinrichEngelhardt);
  const auto ear_maxim  = eval_char(bs::CharacterGenotypePreset::MaximWalter);

  bs::physiology::SystemicDiseaseStack cad_ds{};
  (void)bs::physiology::add_systemic_disease(cad_ds, bs::physiology::SystemicDiseaseKind::CoronaryArteryDisease, 0.90f);
  const auto ear_cad = eval_char(bs::CharacterGenotypePreset::LukasWeber, &cad_ds);

  std::printf("[Auricle GWAS] Hannah(attach=%.2f wet=%.2f flare=%.1fd) | Timur(attach=%.2f wet=%.2f) | Doc(tragi=%.2f franks=%.2f darwinL=%.2f) | CAD(franks=%.2f)\n",
              ear_hannah.earlobe_attachment_01, ear_hannah.cerumen_wet_01, ear_hannah.protrusion_angle_deg,
              ear_timur.earlobe_attachment_01, ear_timur.cerumen_wet_01,
              ear_doc.tragi_hair_density_01, ear_doc.franks_sign_crease_01, ear_doc.darwin_tubercle_l_01,
              ear_cad.franks_sign_crease_01);

  expect(ear_timur.earlobe_attachment_01 > ear_hannah.earlobe_attachment_01 + 0.50f && ear_timur.cerumen_wet_01 < 0.25f,
         "EDAR/ABCC11 genetics on Timur must yield attached earlobe & dry cerumen vs Hannah free/wet");
  expect(ear_doc.tragi_hair_density_01 > 0.50f && ear_doc.franks_sign_crease_01 > 0.40f && ear_doc.darwin_tubercle_l_01 > 0.40f,
         "Doc (64M) must present senior tragi hairs, mature Frank's crease & unilateral Darwin tubercle");
  expect(ear_maxim.darwin_tubercle_l_01 > 0.50f && ear_maxim.protrusion_angle_deg > ear_hannah.protrusion_angle_deg + 10.0f,
         "Maxim must present wider auriculocephalic flare & bilateral Darwin tubercle vs Hannah");
  expect(ear_cad.franks_sign_crease_01 > 0.80f,
         "CoronaryArteryDisease must strongly elevate Frank's sign diagonal earlobe crease");

  // 3. Validate 3D Pinna Biodiversity Morphing (`morph=1, rig=1`), Physical Protrusion Delta, Elastic Cartilage & Tragi!
  auto build_with_ear = [&](bs::CharacterGenotypePreset cp, bs::anatomy::AuricleBiodiversityPreset ear_pr, bool cart) {
    const auto gt = bs::make_character_genotype_preset(cp);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CraniumMandible, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::CraniumMandible, 2.0f);
    bs::anatomy::FaceHeadBuildOptions fopt{};
    fopt.auricle.preset = ear_pr;
    fopt.auricle.include_elastic_cartilage = cart;
    fopt.auricle.include_tragi_and_meatus = true;
    const auto frep = bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fopt);
    return std::pair{std::move(sk), frep};
  };

  auto [sk_free, rep_free] = build_with_ear(bs::CharacterGenotypePreset::HannahMoeller, bs::anatomy::AuricleBiodiversityPreset::FreePendulousLobe, false);
  auto [sk_flar, rep_flar] = build_with_ear(bs::CharacterGenotypePreset::HannahMoeller, bs::anatomy::AuricleBiodiversityPreset::ProminentFlare, false);
  auto [sk_doc,  rep_doc]  = build_with_ear(bs::CharacterGenotypePreset::HeinrichEngelhardt, bs::anatomy::AuricleBiodiversityPreset::AutoFromCharacter, true);

  if (rep_free.used_face_atlas) {
    std::printf("[3D Pinna] FreeLobe(L=%.1fmm prot=%.1fmm v=%zu) | ProminentFlare(prot=%.1fmm) | Doc(L=%.1fmm tragi=%zu cartTris=%zu)\n",
                rep_free.auricle_report.left_length_mm, rep_free.auricle_report.left_protrusion_mm,
                rep_free.auricle_report.ear_vertices_sculpted,
                rep_flar.auricle_report.left_protrusion_mm,
                rep_doc.auricle_report.left_length_mm,
                rep_doc.auricle_report.tragi_strands_emitted,
                rep_doc.auricle_report.cartilage_triangles_added);

    expect(rep_free.auricle_report.valid && rep_flar.auricle_report.valid && rep_doc.auricle_report.valid,
           "All 3D sculpted auricle morphometry audits must pass cleanly");
    expect(rep_flar.auricle_report.left_protrusion_mm > rep_free.auricle_report.left_protrusion_mm + 3.0f,
           "ProminentFlare (42 deg) must physically rotate auricle > 3.0 mm further laterally than tucked ear");
    expect(rep_doc.auricle_report.has_cartilage_layer && rep_doc.auricle_report.cartilage_triangles_added > 800u,
           "Auricle_ElasticCartilage must emit > 800 smooth triangles when enabled");
    expect(rep_doc.auricle_report.has_tragi_or_meatus && rep_doc.auricle_report.tragi_strands_emitted >= 28u,
           "Senior male Doc (64M) must emit bilateral coarse tragus/helix hairs");

    // Verify exact `morph=1` topological invariance of `Skin_HeadFace` across different ear biodiversity presets!
    size_t v_free = 0u, v_flar = 0u;
    for (const auto& pt : sk_free.parts) if (pt.name == "Skin_HeadFace") v_free = pt.positions.size();
    for (const auto& pt : sk_flar.parts) if (pt.name == "Skin_HeadFace") v_flar = pt.positions.size();
    expect(v_free > 15000u && v_free == v_flar,
           "Auricular biodiversity sculpting must preserve exact 1:1 morph=1 Skin_HeadFace vertex topology");

    // Verify `assign_skeleton_joint_ids` preserves Cranium joint ID on `Auricle_*` layers!
    const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk_doc);
    bs::anatomy::assign_skeleton_joint_ids(sk_doc, rig);
    bool aur_ok = false;
    for (const auto& pt : sk_doc.parts) {
      if (pt.name == "Auricle_ElasticCartilage" && !pt.vertex_joint_id.empty()) {
        aur_ok = (pt.vertex_joint_id[0] == static_cast<uint8_t>(bs::anatomy::RigJointId::Cranium));
      }
    }
    expect(aur_ok, "assign_skeleton_joint_ids must preserve RigJointId::Cranium on Auricle_* layers");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 4.13 (v121) SOTA External Ear Anatomy & Genetic Biodiversity checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
