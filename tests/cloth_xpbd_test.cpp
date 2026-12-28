// SPDX-License-Identifier: AGPL-3.0-only
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <tuple>

#include "anatomy/clothing/cloth_xpbd_solver.h"
#include "anatomy/clothing_props_system.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/spine_and_contact_solver.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

const bs::anatomy::ProceduralBoneMesh* find_part(const bs::anatomy::ProceduralSkeleton& sk, const char* nm) {
  for (const auto& pt : sk.parts) {
    if (pt.name == nm) return &pt;
  }
  return nullptr;
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Phase C1: SOTA Anisotropic Multi-Layer XPBD Cloth Physics Verification ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (!has_ssm) {
    bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);
    bs::anatomy::ExtremityAtlas::register_search_dir_from_file(ssm_path);
  }

  // 1. Validate physical anisotropic fabric material profiles (warp < weft < bias-shear, real areal density!)
  {
    const auto cotton = bs::anatomy::evaluate_fabric_physics_profile(
        bs::anatomy::BoneMaterialKind::ClothLayer1Shirt, bs::anatomy::CharacterOutfitPreset::HannahSurgeonScrubsVest, false);
    const auto knit = bs::anatomy::evaluate_fabric_physics_profile(
        bs::anatomy::BoneMaterialKind::ClothLayer1Knit, bs::anatomy::CharacterOutfitPreset::LukasCouncilCoat, false);
    const auto denim = bs::anatomy::evaluate_fabric_physics_profile(
        bs::anatomy::BoneMaterialKind::ClothLayer2Trousers, bs::anatomy::CharacterOutfitPreset::LukasCouncilCoat, true);
    const auto wool = bs::anatomy::evaluate_fabric_physics_profile(
        bs::anatomy::BoneMaterialKind::ClothLayer0Heavy, bs::anatomy::CharacterOutfitPreset::DocPhysicianCoatWaistcoat, false);
    const auto leather = bs::anatomy::evaluate_fabric_physics_profile(
        bs::anatomy::BoneMaterialKind::ClothLayer0Heavy, bs::anatomy::CharacterOutfitPreset::DamirOutcastLeather, false);

    expect(cotton.compliance_warp < cotton.compliance_weft && cotton.compliance_weft < cotton.compliance_bias,
           "Woven cotton must be orthotropic: warp stiffer than weft, bias-shear softest");
    expect(denim.compliance_bias >= denim.compliance_warp * 5.0f,
           "Twill denim bias shear compliance must be >= 5x warp compliance");
    expect(wool.areal_density_kg_m2 > cotton.areal_density_kg_m2 * 2.5f &&
               leather.areal_density_kg_m2 > wool.areal_density_kg_m2,
           "Areal density must follow physical ordering: cotton < heavy wool < distressed leather");
    expect(knit.cuff_rib_scale < 0.86f && denim.crease_plasticity_01 > knit.crease_plasticity_01 * 4.0f,
           "Ribbed knit must contract strongly at cuffs while denim retains much higher crease plasticity");
  }

  auto build_dressed = [&](bs::CharacterGenotypePreset preset, bool subdiv_4x, bool run_xpbd_in_attach) {
    const auto gt = bs::make_character_genotype_preset(preset);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
    bs::anatomy::SkinBuildOptions skopt{};
    skopt.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);

    bs::anatomy::FaceHeadBuildOptions fhopt{};
    const auto frep = bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fhopt);

    bs::anatomy::ExtremityBuildOptions eopt{};
    (void)bs::anatomy::attach_extremities_to_skeleton(sk, bg, eopt);

    bs::anatomy::ClothingBuildOptions copt{};
    copt.has_live_face_landmarks = frep.used_face_atlas;
    copt.live_face_landmarks = frep.live_landmarks;
    copt.enable_cloth_xpbd = run_xpbd_in_attach;
    copt.subdivide_cloth_4x = subdiv_4x;
    copt.cloth_xpbd_substeps = 12;
    const auto crep = bs::anatomy::attach_clothing_and_props_to_skeleton(sk, bg, gt, copt);
    return std::tuple{std::move(sk), bg, crep};
  };

  // 2. Test Doc (tucked shirt + tweed waistcoat + long open navy coat): 1x compact vs 4x Loop-subdivided XPBD!
  {
    auto [sk_doc, bg_doc, cr_doc] = build_dressed(bs::CharacterGenotypePreset::HeinrichEngelhardt, false, false);
    const auto* out_before = find_part(sk_doc, "Clothing_OuterLayer");
    expect(out_before != nullptr, "Doc must have Clothing_OuterLayer");
    const size_t tris_before = out_before ? (out_before->indices.size() / 3u) : 0u;

    bs::anatomy::ClothXpbdOptions xopt{};
    xopt.subdivide_cloth_4x = true;
    xopt.substeps = 16;
    xopt.outfit = cr_doc.resolved_outfit;
    const auto rep = bs::anatomy::simulate_outfit_cloth_xpbd(sk_doc, bg_doc, xopt);
    const auto* out_after = find_part(sk_doc, "Clothing_OuterLayer");
    const size_t tris_after = out_after ? (out_after->indices.size() / 3u) : 0u;

    std::printf("[cloth_xpbd Doc 4x] layers=%zu tris_out=%zu->%zu warp=%zu weft=%zu bias=%zu seams=%zu rib=%zu hinges=%zu contacts=%zu sc=%zu plastic=%zu disp=%.2f/%.2fmm pen=%.2fmm\n",
                rep.layers_simulated, tris_before, tris_after,
                rep.warp_edges, rep.weft_edges, rep.bias_edges, rep.seam_edges, rep.ribbing_edges,
                rep.total_hinges, rep.substrate_contacts_resolved, rep.self_collisions_resolved,
                rep.plastic_creases_formed, rep.mean_displacement_mm, rep.max_displacement_mm,
                rep.max_interlayer_penetration_after_mm);

    expect(rep.executed && rep.layers_simulated == 3u, "Doc must simulate Base, Lower, and Outer layers");
    expect(rep.subdivided && tris_after > tris_before * 2u,
           "4x Loop-smoothed subdivision must significantly refine open cloth shell triangles");
    expect(rep.warp_edges > 500u && rep.weft_edges > 500u && rep.bias_edges > 500u,
           "Anisotropic cloth mesh must decompose into warp, weft, and 45-deg bias shear edges");
    expect(rep.seam_edges > 40u && rep.total_hinges > 2000u,
           "Pattern seams and dihedral bending hinges must be populated cleanly");
    expect(rep.non_finite_verts == 0u, "Zero NaN/Inf vertices allowed after XPBD cloth simulation");
    expect(rep.max_displacement_mm >= 1.0f && rep.max_displacement_mm <= 85.0f,
           "Standing XPBD cloth drape must show bounded physical gravity displacement [1..85 mm]");

    const auto aud = bs::anatomy::audit_clothing_and_props(sk_doc);
    expect(aud.valid && aud.non_finite_verts == 0u, "Post-XPBD Doc clothing audit must remain 100% valid");
  }

  // 3. Test Untucked Scrubs (`Hannah`) + Live Post-Pose Gravity Relaxation (`walk_stride` + `sit_chair`)!
  {
    auto [sk_h, bg_h, cr_h] = build_dressed(bs::CharacterGenotypePreset::HannahMoeller, false, true);
    expect(cr_h.xpbd_layers_simulated == 3u, "Hannah attach_clothing_and_props must execute 3-layer XPBD");

    // Pose Hannah into a dynamic stride (`walk_stride`) and verify live-pose post-LBS cloth relaxation!
    const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk_h);
    bs::anatomy::assign_skeleton_joint_ids(sk_h, rig);
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
    std::array<float, 3> pr{};
    const bool ok_pose = bs::physics::fill_named_body_pose("walk_stride", pe, pr);
    expect(ok_pose, "walk_stride pose must resolve");
    if (ok_pose) {
      bs::physics::apply_posed_kinematics_to_skeleton(sk_h, rig, pe, pr, true, &bg_h);
      bs::anatomy::ClothXpbdOptions live_opt{};
      live_opt.post_pose_live_mode = true;
      live_opt.subdivide_cloth_4x = false;
      live_opt.substeps = 18;
      live_opt.outfit = cr_h.resolved_outfit;
      const auto lrep = bs::anatomy::simulate_outfit_cloth_xpbd(sk_h, bg_h, live_opt);
      std::printf("[cloth_xpbd Hannah walk_stride] layers=%zu disp=%.2f/%.2fmm contacts=%zu boots=%zu belts=%zu sc=%zu plastic=%zu\n",
                  lrep.layers_simulated, lrep.mean_displacement_mm, lrep.max_displacement_mm,
                  lrep.substrate_contacts_resolved, lrep.boot_stacks_resolved,
                  lrep.belt_compressions_applied, lrep.self_collisions_resolved, lrep.plastic_creases_formed);
      expect(lrep.executed && lrep.non_finite_verts == 0u, "Post-pose live-gravity XPBD must stay 100% finite");
      expect(lrep.max_displacement_mm >= 1.5f && lrep.max_displacement_mm <= 90.0f,
             "Post-pose live-gravity cloth relaxation must drape physically in walk_stride");
    }
  }

  // 4. Test Lukas (knit sweater ribbing cuffs + waist belt compression + open wool coat in seated pose `sit_chair`)!
  {
    auto [sk_l, bg_l, cr_l] = build_dressed(bs::CharacterGenotypePreset::LukasWeber, false, true);
    const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk_l);
    bs::anatomy::assign_skeleton_joint_ids(sk_l, rig);
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
    std::array<float, 3> pr{};
    const bool ok_sit = bs::physics::fill_named_body_pose("sit_chair", pe, pr);
    expect(ok_sit, "sit_chair pose must resolve");
    if (ok_sit) {
      bs::physics::apply_posed_kinematics_to_skeleton(sk_l, rig, pe, pr, true, &bg_l);
      bs::anatomy::ClothXpbdOptions sit_opt{};
      sit_opt.post_pose_live_mode = true;
      sit_opt.subdivide_cloth_4x = false;
      sit_opt.substeps = 18;
      sit_opt.outfit = cr_l.resolved_outfit;
      const auto srep = bs::anatomy::simulate_outfit_cloth_xpbd(sk_l, bg_l, sit_opt);
      std::printf("[cloth_xpbd Lukas sit_chair] layers=%zu rib=%zu belts=%zu boots=%zu disp=%.2f/%.2fmm nonFinite=%zu\n",
                  srep.layers_simulated, srep.ribbing_edges, srep.belt_compressions_applied,
                  srep.boot_stacks_resolved, srep.mean_displacement_mm, srep.max_displacement_mm,
                  srep.non_finite_verts);
      expect(srep.executed && srep.non_finite_verts == 0u, "Seated live-pose XPBD must stay 100% finite");
      expect(srep.ribbing_edges > 10u, "Lukas knit sweater & coat cuffs must activate ribbing contraction edges");
      expect(srep.max_displacement_mm >= 2.0f && srep.max_displacement_mm <= 95.0f,
             "Seated Lukas wool coat & trousers must drape physically under world gravity");
    }
  }

  // 5. Phase C2 Verification: Skirts (Klara 1910 / Kira Cargo Mini / Hannah Pleated), Summer/Athletic Cuts,
  //    Sneakers + Crew Socks, Barefoot SUP, Climbing Harness (Lina #27), Headwear (Balaclava/HoodUp) & Action Poses!
  {
    const char* c2_slugs[] = {
        "lina", "kira", "kira_halter", "kira_skirt", "kira_sup",
        "hannah_bike", "hannah_run", "hannah_skirt", "hannah_white_swimsuit",
        "hannah_navy_swimsuit", "hannah_sonnenfest", "bandit", "bandit_hood",
    };
    for (const char* sl : c2_slugs) {
      bs::anatomy::CharacterOutfitPreset op{};
      expect(bs::anatomy::parse_outfit_preset(sl, op), "Phase C2 outfit slug must parse cleanly");
    }

    auto test_c2 = [&](bs::CharacterGenotypePreset cp, bs::anatomy::CharacterOutfitPreset op,
                       const char* pose_nm, bool expect_footwear) {
      const auto gt = bs::make_character_genotype_preset(cp);
      bs::BodyGenome bg{};
      bs::apply_genotype_to_body_genome(bg, gt);
      const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
      auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                        : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
      bs::anatomy::SkinBuildOptions skopt{};
      skopt.ensure_underlying_sat = true;
      (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);
      bs::anatomy::FaceHeadBuildOptions fhopt{};
      const auto frep = bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fhopt);
      bs::anatomy::ExtremityBuildOptions eopt{};
      (void)bs::anatomy::attach_extremities_to_skeleton(sk, bg, eopt);

      bs::anatomy::ClothingBuildOptions copt{};
      copt.outfit = op;
      copt.has_live_face_landmarks = frep.used_face_atlas;
      copt.live_face_landmarks = frep.live_landmarks;
      copt.enable_cloth_xpbd = true;
      copt.subdivide_cloth_4x = false;
      copt.cloth_xpbd_substeps = 10;
      const auto crep = bs::anatomy::attach_clothing_and_props_to_skeleton(sk, bg, gt, copt);
      expect(crep.layers_built >= 2u && crep.xpbd_layers_simulated >= 2u,
             "Phase C2 outfit must build & simulate >= 2 clothing layers cleanly");
      const bool has_fw = (find_part(sk, "Clothing_Footwear") != nullptr);
      expect(has_fw == expect_footwear, "Footwear presence must match FootwearStyle (sneakers/boots vs barefoot)");

      const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk);
      bs::anatomy::assign_skeleton_joint_ids(sk, rig);
      std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
      std::array<float, 3> pr{};
      const bool ok_p = bs::physics::fill_named_body_pose(pose_nm, pe, pr);
      expect(ok_p, "Phase C2 dynamic action pose must resolve");
      if (ok_p) {
        bs::physics::apply_posed_kinematics_to_skeleton(sk, rig, pe, pr, true, &bg);
        bs::anatomy::ClothXpbdOptions lopt{};
        lopt.post_pose_live_mode = true;
        lopt.substeps = 12;
        lopt.outfit = op;
        const auto lrep = bs::anatomy::simulate_outfit_cloth_xpbd(sk, bg, lopt);
        expect(lrep.executed && lrep.non_finite_verts == 0u,
               "Phase C2 live-pose XPBD cloth must remain 100% finite in dynamic action pose");
      }
    };

    test_c2(bs::CharacterGenotypePreset::LinaBerger, bs::anatomy::CharacterOutfitPreset::LinaClimberHarness, "climb_reach", true);
    test_c2(bs::CharacterGenotypePreset::KiraNeumann, bs::anatomy::CharacterOutfitPreset::KiraSkaterBlack, "parkour_leap", true);
    test_c2(bs::CharacterGenotypePreset::KiraNeumann, bs::anatomy::CharacterOutfitPreset::KiraCargoMiniSkirt, "skate_carve", true);
    test_c2(bs::CharacterGenotypePreset::KiraNeumann, bs::anatomy::CharacterOutfitPreset::KiraSupSwimBarefoot, "sup_paddle", false);
    test_c2(bs::CharacterGenotypePreset::HannahMoeller, bs::anatomy::CharacterOutfitPreset::HannahPleatedSkirt, "trail_run", true);
    test_c2(bs::CharacterGenotypePreset::KlaraBergmann, bs::anatomy::CharacterOutfitPreset::KlaraWatchmaker1910, "sofa_lounge", true);
    test_c2(bs::CharacterGenotypePreset::DamirKovac, bs::anatomy::CharacterOutfitPreset::BanditBalaclavaRig, "contrapposto", true);
    test_c2(bs::CharacterGenotypePreset::DamirKovac, bs::anatomy::CharacterOutfitPreset::BanditHoodedDuster, "walk_stride", true);

    // Seamless one-piece white athletic swimsuit verification (`HannahWhiteSwimsuit`, barefoot, 1 unified layer!)
    {
      const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
      bs::BodyGenome bg{};
      bs::apply_genotype_to_body_genome(bg, gt);
      const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
      auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                        : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
      bs::anatomy::SkinBuildOptions skopt{};
      skopt.ensure_underlying_sat = true;
      (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);
      bs::anatomy::ClothingBuildOptions copt{};
      copt.outfit = bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit;
      copt.enable_cloth_xpbd = true;
      copt.cloth_xpbd_substeps = 8;
      const auto crep = bs::anatomy::attach_clothing_and_props_to_skeleton(sk, bg, gt, copt);
      expect(crep.layers_built == 1u && crep.total_triangles_added > 2000u && crep.xpbd_layers_simulated >= 1u,
             "HannahWhiteSwimsuit must build & simulate seamless one-piece swimsuit cleanly");
      expect(find_part(sk, "Clothing_Footwear") == nullptr, "HannahWhiteSwimsuit must be barefoot");
    }
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Phase C1+C2 SOTA Anisotropic Multi-Layer XPBD Cloth & Wardrobe checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
