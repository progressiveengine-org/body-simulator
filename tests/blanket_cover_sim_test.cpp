// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unit & Physics Verification Suite for Physical XPBD Blanket-Covering Simulation
 * (`bs_blanket_cover_sim_test`, C++23).
 *
 * Verifies in both BS_EDITION_FULL=1 and BS_EDITION_FULL=0:
 *   1. Exact 1:1 German Bettdecke metric scale (~1.55..1.65 m x 2.05 m),
 *   2. Monotonic upward cuff pull from u = 0.0 (lower thighs/knees) -> 0.5 -> 1.0 (clavicles),
 *   3. Authentic physical body-tenting relief (+12..36 cm above mattress) & soft edge drape,
 *   4. Strict ZERO skin poke-through across all animation frames (`skin_poke_count == 0`),
 *   5. ZERO NaNs/Infs, bounded woven-linen strain (`< 4.0%`), watertight manifold mesh (`open_edges == 0`),
 *   6. Accurate 2-bone arm IK + cuff grip tracking (`<= 8.0 mm`) with elbows clear of mattress,
 *   7. Clean static bedroom duvet/throw swap, soft pillow indentation, and supine hair bed-clearance.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/clothing_props_system.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/blanket_cover_sim.h"
#include "scene/apartment_world.h"

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

std::string resolve_ssm_path() {
  for (const char* p : {
           "vault_staging/openskeleton/bs_osteology_ssm.bin",
           "../vault_staging/openskeleton/bs_osteology_ssm.bin",
           "/home/user/.gemini/antigravity/scratch/body-simulator/vault_staging/openskeleton/bs_osteology_ssm.bin"}) {
    std::error_code ec;
    if (std::filesystem::exists(p, ec)) return p;
  }
  return {};
}

bs::anatomy::ProceduralSkeleton build_test_hannah(
    bs::BodyGenome& out_genome, bs::HumanGenotype& out_gt, bs::anatomy::SkeletonRig& out_rig) {
  using namespace bs::anatomy;
  out_gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  out_gt.age_years = 22.0;
  bs::apply_genotype_to_body_genome(out_genome, out_gt);

  ProceduralSkeleton skel{};
  const std::string ssm_file = resolve_ssm_path();
  OsteologySsmModel ssm{};
  std::string err;
  if (!ssm_file.empty() && ssm.load(ssm_file, &err)) {
    const auto dim = derive_dimorphism_profile(out_genome);
    skel = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, out_genome, dim, true, 0.0f);
  } else {
    skel = build_procedural_skeleton(out_genome);
  }

  out_rig = bs::physics::blanket_detail::ensure_valid_rig(extract_ct_skeleton_rig(skel), skel, out_genome);
  assign_skeleton_joint_ids(skel, out_rig);

  AdiposeFasciaOptions af{};
  af.view_mode = AdiposeFasciaViewMode::FullBody;
  (void)attach_adipose_fascia_to_skeleton(skel, out_genome, af);

  SkinBuildOptions sk{};
  sk.view_mode = SkinViewMode::FullBody;
  (void)attach_skin_to_skeleton(skel, out_genome, out_gt, sk);

  FaceHeadBuildOptions face{};
  face.include_head_skin = true;
  face.include_gullstrand_eyes = true;
  face.include_oral_cavity = false;
  face.enforce_bone_clearance = false;
  const auto face_rep = attach_face_head_to_skeleton(skel, out_genome, out_gt, face);

  HairBuildOptions hair{};
  hair.style = HairStylePreset::HannahHighPonytail;
  hair.include_scalp = true;
  hair.include_eyebrows = false;
  hair.include_eyelashes = false;
  hair.include_beard = false;
  hair.include_vellus_peach_fuzz = false;
  hair.include_body_pubic_hair = false;
  hair.physics.enable_physics = false;
  (void)attach_hair_to_skeleton(skel, out_genome, out_gt, hair);

  ExtremityBuildOptions ext{};
  ext.include_hands = true;
  ext.include_feet = true;
  (void)attach_extremities_to_skeleton(skel, out_genome, ext);

  ClothingBuildOptions cloth{};
  cloth.outfit = CharacterOutfitPreset::HannahWhiteSwimsuit;
  cloth.has_live_face_landmarks = face_rep.used_face_atlas;
  cloth.live_face_landmarks = face_rep.live_landmarks;
  cloth.enable_cloth_xpbd = false;
  cloth.subdivide_cloth_4x = false;
  (void)attach_clothing_and_props_to_skeleton(skel, out_genome, out_gt, cloth);

  assign_skeleton_joint_ids(skel, out_rig);
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    if (p.name.rfind("Skin_", 0) == 0 || p.name.rfind("Clothing_", 0) == 0 ||
        p.name.rfind("Eyes_", 0) == 0 || p.name.rfind("Hair_", 0) == 0 ||
        p.name.rfind("Auricle_", 0) == 0 || p.name.rfind("Nasal_", 0) == 0) {
      return false;
    }
    return true;
  });
  return skel;
}

}  // namespace

int main() {
  using namespace bs::physics;
  using namespace bs::scene;

  std::printf("=== bs_blanket_cover_sim_test (BS_EDITION_FULL=%d) ===\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              1
#else
              0
#endif
  );

  bs::BodyGenome genome{};
  bs::HumanGenotype gt{};
  bs::anatomy::SkeletonRig rig{};
  const auto rest_skel = build_test_hannah(genome, gt, rig);

  const BedroomBedSpec bed{};
  BlanketCoverConfig cfg{};
  cfg.nx = 58;
  cfg.nz = 50;
  cfg.substeps_per_frame = 10;

  // 1. Verify exact 1:1 German duvet metric scale
  expect_true(cfg.width_m >= 1.50f && cfg.width_m <= 1.70f, "duvet width in German Bettdecke range [1.50..1.70] m");
  expect_true(cfg.length_m >= 1.98f && cfg.length_m <= 2.15f, "duvet length in German Bettdecke range [1.98..2.15] m");

  // 2. Verify clean static duvet/throw removal from Apt_Bedroom
  auto world = build_apartment_world();
  auto& bedroom = world.meshes[kMeshIdxBedroom];
  const size_t tris_before = bedroom.indices.size() / 3u;
  const size_t removed_tris = strip_static_bedroom_duvet_and_throw(bedroom);
  const size_t tris_after = bedroom.indices.size() / 3u;
  std::printf("[BEDROOM SWAP] tris_before=%zu removed_static_duvet=%zu kept=%zu\n",
              tris_before, removed_tris, tris_after);
  expect_true(removed_tris > 1000u, "removed static bedroom duvet/cuff/throw triangles (> 1000)");
  expect_true(tris_after > 2500u, "preserved bedframe, mattress, pillows, lamps, wardrobe & bedroom decor");
  expect_true(strip_static_bedroom_duvet_and_throw(bedroom) == 0u,
              "static bedroom duvet removal is complete (0 leftover overlapping tris)");

  // 3. Roll out full physical XPBD blanket cover sequence across u = 0.0 -> 0.5 -> 1.0 (11 steps)
  constexpr int kSteps = 11;
  BlanketCoverXpbdSim sim{};
  std::vector<BlanketCoverAudit> audits;
  audits.reserve(static_cast<size_t>(kSteps));
  SupineBedPoseResult pose_final{};

  for (int s = 0; s < kSteps; ++s) {
    const float u = static_cast<float>(s) / static_cast<float>(kSteps - 1);
    const auto pose = pose_hannah_supine_in_bed(rest_skel, rig, genome, u, bed, /*run_swimsuit_xpbd=*/false);
    if (s == 0) sim.initialize(cfg, bed, pose);
    else sim.step_toward_pose(pose, u, 1.0f / 20.0f);

    BlanketCoverAudit a{};
    const auto duvet_mesh = sim.build_duvet_mesh(&a);

    size_t hair_bad = 0u;
    for (const auto& part : pose.posed_world_skel.parts) {
      if (part.name.rfind("Hair_", 0) != 0) continue;
      for (const auto& seg : part.hair_curves) {
        if (seg.p0[1] < bed.mattress_top_y || seg.p1[1] < bed.mattress_top_y ||
            seg.p0[0] < bed.headboard_front_x || seg.p1[0] < bed.headboard_front_x) {
          ++hair_bad;
        }
      }
    }
    a.hair_below_bed_count = hair_bad;

    std::printf(
        "[u=%.2f] cuff=(%.3f,%.3f)m tent=+%.3fm edge_y=%.3fm | "
        "poke=%zu min_clr=%.2fmm | strain=%.2f%% | open=%zu nonman=%zu nan=%zu | "
        "ik_wr=(%.2f,%.2f)mm grip=(%.2f,%.2f)mm el_y=(%.3f,%.3f)m | hair_bad=%zu | tris=%zu\n",
        u, a.cuff_center_x_m, a.cuff_center_y_m, a.max_body_tent_relief_m, a.min_side_edge_y_m,
        a.skin_poke_count, a.min_skin_clearance_mm, a.max_edge_strain_pct,
        a.open_edges, a.non_manifold_edges, a.non_finite_count,
        pose.left_wrist_err_mm, pose.right_wrist_err_mm,
        a.left_grip_err_mm, a.right_grip_err_mm,
        pose.left_elbow_y_m, pose.right_elbow_y_m,
        a.hair_below_bed_count, duvet_mesh.indices.size() / 3u);

    expect_true(duvet_mesh.indices.size() / 3u > 8000u, "high-resolution quilted duvet mesh (> 8000 tris)");
    expect_true(a.skin_poke_count == 0u, "zero skin poke-through on duvet frame");
    expect_true(a.non_finite_count == 0u, "zero NaN/Inf vertices on duvet frame");
    expect_true(a.open_edges == 0u, "watertight quilted duvet shell (open_edges == 0)");
    expect_true(a.non_manifold_edges == 0u, "manifold quilted duvet shell (non_manifold_edges == 0)");
    expect_true(a.max_edge_strain_pct < 4.0f, "bounded woven-linen strain (< 4.0%)");
    expect_true(a.left_grip_err_mm <= 8.0f && a.right_grip_err_mm <= 8.0f, "cuff grip tracking <= 8 mm");
    expect_true(pose.left_wrist_err_mm <= 8.0f && pose.right_wrist_err_mm <= 8.0f, "2-bone arm IK wrist <= 8 mm");
    expect_true(pose.left_elbow_y_m >= bed.mattress_top_y + 0.015f &&
                pose.right_elbow_y_m >= bed.mattress_top_y + 0.015f,
                "elbows rest cleanly above mattress surface");
    expect_true(a.max_body_tent_relief_m >= 0.12f && a.max_body_tent_relief_m <= 0.36f,
                "real physical body-tenting relief (+12..36 cm above mattress)");
    expect_true(a.min_side_edge_y_m <= bed.mattress_top_y + 0.06f,
                "duvet side/foot edges drape smoothly onto/beside mattress");
    expect_true(a.hair_below_bed_count == 0u, "supine hair stays above mattress and clear of headboard");

    audits.push_back(a);
    if (s == kSteps - 1) pose_final = pose;
  }

  // 4. Verify monotonic upward pull progression across u = 0.0 -> 0.5 -> 1.0
  const float x_u0 = audits.front().cuff_center_x_m;
  const float x_u5 = audits[static_cast<size_t>(kSteps / 2)].cuff_center_x_m;
  const float x_u1 = audits.back().cuff_center_x_m;
  const float pull_stroke = x_u0 - x_u1;
  std::printf("[PULL STROKE] x(0.0)=%.3fm -> x(0.5)=%.3fm -> x(1.0)=%.3fm (stroke=%.3fm)\n",
              x_u0, x_u5, x_u1, pull_stroke);
  expect_true(x_u0 > x_u5 + 0.10f, "cuff pulls monotonically from u=0.0 to u=0.5 toward clavicles");
  expect_true(x_u5 > x_u1 + 0.10f, "cuff pulls monotonically from u=0.5 to u=1.0 toward clavicles");
  expect_true(pull_stroke >= 0.35f, "total duvet pull stroke >= 0.35 m from knees/thighs to clavicles");
  expect_true(x_u1 >= pose_final.clavicle_world_m[0] - 0.02f && x_u1 <= pose_final.clavicle_world_m[0] + 0.18f,
              "final u=1.0 cuff rests cozily near clavicles/upper chest");

  // 5. Verify soft bedroom pillow indentation underneath Hannah's head/shoulders
  const size_t pillow_indented = apply_soft_pillow_indentation(
      bedroom, pose_final.posed_world_skel, bed, pose_final.head_center_world_m);
  std::printf("[PILLOW INDENT] indented_pillow_verts=%zu head_ctr=(%.3f,%.3f,%.3f)\n",
              pillow_indented, pose_final.head_center_world_m[0],
              pose_final.head_center_world_m[1], pose_final.head_center_world_m[2]);
  expect_true(pillow_indented > 20u, "soft bedroom pillow physically indents under Hannah's head & neck");

  std::printf("=== RESULT: %s (failures=%d) ===\n", (g_failures == 0) ? "PASS" : "FAIL", g_failures);
  return (g_failures == 0) ? 0 : 1;
}
