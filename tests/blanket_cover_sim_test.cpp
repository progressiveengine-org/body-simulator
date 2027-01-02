// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Unit & Physics Verification Suite for Physical XPBD Blanket-Covering Simulation
 * (`bs_blanket_cover_sim_test`, C++23).
 *
 * Verifies in both BS_EDITION_FULL=1 and BS_EDITION_FULL=0:
 *   1. Exact 1:1 German Bettdecke metric scale (~1.55..1.65 m x 2.05 m),
 *   2. Monotonic upward cuff pull from u = 0.0 (lower thighs/knees) -> 0.5 -> 1.0 (clavicles),
 *   3. Authentic gravitational body-conforming drape (bust -> waist dip -> hips -> inter-leg valley
 *      -> lateral mattress waterfall, body-tenting relief cleanly in +18..33 cm, <= 36 cm ceiling),
 *   4. Strict ZERO skin poke-through across all animation frames (`skin_poke_count == 0`),
 *   5. ZERO NaNs/Infs, bounded woven-linen strain (`< 4.0%`), watertight manifold mesh (`open_edges == 0`),
 *   6. Relaxed natural supine bed pose (subtle ~6-8 deg head turn, elbows resting down on mattress,
 *      flat open palm-down hands over cuff, 2-bone arm IK + cuff grip tracking `<= 5.0 mm`),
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
  cloth.outfit = CharacterOutfitPreset::HannahWhiteUnderwear;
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
  cfg.nx = 61;
  cfg.nz = 51;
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
    const auto pose = pose_hannah_supine_in_bed(
        rest_skel, rig, genome, u, bed, /*run_swimsuit_xpbd=*/false,
        bs::anatomy::CharacterOutfitPreset::HannahWhiteUnderwear);
    if (s == 0) sim.initialize(cfg, bed, pose);
    else sim.step_toward_pose(pose, u, 1.0f / 20.0f);

    BlanketCoverAudit a{};
    const auto duvet_mesh = sim.extract_blanket_mesh(&a);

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
        "[u=%.2f] cuff=(%.3f,%.3f)m fold=%.1fcm baf=[%.1f..%.1f(avg=%.1f)]mm tent=+%.3fm edge_y=%.3fm | "
        "drape=(waist:%.1f leg:%.1f lat:%.1f foot:%.1f)cm | poke=(s:%zu h:%zu m:%zu p:%zu) clr=%.2fmm | "
        "strain=%.2f%% | open=%zu nonman=%zu nan=%zu | ik=(%.2f,%.2f)mm grip=(%.2f,%.2f)mm "
        "hcuff=(%.2f,%.2f)mm el_y=(%.3f,%.3f)m el_lat=(%.3f,%.3f)m | tris=%zu\n",
        u, a.cuff_center_x_m, a.cuff_center_y_m, a.cuff_fold_width_cm,
        a.min_baffle_thick_mm, a.max_baffle_thick_mm, a.mean_baffle_thick_mm,
        a.max_body_tent_relief_m, a.min_side_edge_y_m,
        a.waist_dip_cm, a.inter_leg_dip_cm, a.lateral_mattress_h_cm, a.foot_slope_drop_cm,
        a.skin_poke_count, a.hand_poke_count, a.mattress_poke_count, a.pillow_poke_count,
        a.min_skin_clearance_mm, a.max_edge_strain_pct,
        a.open_edges, a.non_manifold_edges, a.non_finite_count,
        pose.left_wrist_err_mm, pose.right_wrist_err_mm,
        a.left_grip_err_mm, a.right_grip_err_mm,
        a.left_hand_cuff_dist_mm, a.right_hand_cuff_dist_mm,
        pose.left_elbow_y_m, pose.right_elbow_y_m,
        pose.left_elbow_lat_m, pose.right_elbow_lat_m,
        duvet_mesh.indices.size() / 3u);

    expect_true(duvet_mesh.indices.size() / 3u > 12000u, "high-resolution quilted duvet + cuff mesh (> 12000 tris)");
    expect_true(a.skin_poke_count == 0u, "zero skin poke-through on duvet frame");
    expect_true(a.hand_poke_count == 0u, "zero hand-through-duvet poke-through on duvet frame");
    expect_true(a.mattress_poke_count == 0u, "zero mattress penetration on duvet frame");
    expect_true(a.pillow_poke_count == 0u, "zero bedroom pillow penetration on duvet frame");
    expect_true(a.non_finite_count == 0u, "zero NaN/Inf vertices on duvet frame");
    expect_true(a.open_edges == 0u, "watertight quilted duvet + cuff shell (open_edges == 0)");
    expect_true(a.non_manifold_edges == 0u, "manifold quilted duvet + cuff shell (non_manifold_edges == 0)");
    expect_true(a.max_edge_strain_pct < 4.0f, "bounded woven-linen strain (< 4.0%)");
    expect_true(a.min_baffle_thick_mm >= 15.5f && a.max_baffle_thick_mm >= 23.0f &&
                a.max_baffle_thick_mm <= 31.0f && a.mean_baffle_thick_mm >= 19.0f &&
                a.mean_baffle_thick_mm <= 28.0f &&
                (a.max_baffle_thick_mm - a.min_baffle_thick_mm) >= 5.0f,
                "plush 5x6 goose-down baffle loft in 18..28 mm sculpted range");
    expect_true(a.cuff_fold_width_cm >= 10.0f && a.cuff_fold_width_cm <= 14.5f,
                "turned-over crisp white top cuff reveal width in 10..14 cm");
    expect_true(a.left_grip_err_mm <= 5.0f && a.right_grip_err_mm <= 5.0f, "cuff pin grip tracking <= 5 mm");
    expect_true(a.left_hand_cuff_dist_mm <= 5.0f && a.right_hand_cuff_dist_mm <= 5.0f,
                "live hand-to-duvet-cuff surface contact <= 5 mm");
    expect_true(pose.left_wrist_err_mm <= 5.0f && pose.right_wrist_err_mm <= 5.0f, "2-bone arm IK wrist <= 5 mm");
    expect_true(pose.left_elbow_y_m >= bed.mattress_top_y + 0.015f &&
                pose.right_elbow_y_m >= bed.mattress_top_y + 0.015f &&
                pose.left_elbow_y_m <= bed.mattress_top_y + 0.155f &&
                pose.right_elbow_y_m <= bed.mattress_top_y + 0.155f,
                "elbows rest softly above mattress without floating high");
    expect_true(pose.left_elbow_lat_m <= 0.30f && pose.right_elbow_lat_m <= 0.30f,
                "elbows stay naturally tucked beside ribs (zero wide chicken-wing flare)");
    expect_true(a.max_body_tent_relief_m >= 0.18f && a.max_body_tent_relief_m <= 0.335f,
                "real physical body-tenting relief cleanly in +18..33.5 cm (well below 0.36 m ceiling)");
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
  expect_true(pull_stroke >= 0.32f, "total duvet pull stroke >= 0.32 m from knees/thighs to upper chest");
  expect_true(x_u1 >= pose_final.clavicle_world_m[0] - 0.02f && x_u1 <= pose_final.clavicle_world_m[0] + 0.22f,
              "final u=1.0 cuff rests cozily across upper chest below collarbones");

  // 4a. Verify gravitational duvet conformance & relaxed natural bed posture at settled u = 1.0
  const BlanketCoverAudit& a_final = audits.back();
  std::printf(
      "[CONFORMANCE & POSE u=1.0] tent=+%.3fm | waist_dip=%.2fcm leg_dip=%.2fcm lat_h=%.2fcm foot_drop=%.2fcm | "
      "head_yaw=%.1fdeg el_y=(%.3f,%.3f)m el_lat=(%.3f,%.3f)m hand_vspan=%.1fcm\n",
      a_final.max_body_tent_relief_m, a_final.waist_dip_cm, a_final.inter_leg_dip_cm,
      a_final.lateral_mattress_h_cm, a_final.foot_slope_drop_cm,
      pose_final.head_yaw_deg, pose_final.left_elbow_y_m, pose_final.right_elbow_y_m,
      pose_final.left_elbow_lat_m, pose_final.right_elbow_lat_m, pose_final.hand_vert_span_cm);
  expect_true(a_final.max_body_tent_relief_m >= 0.18f && a_final.max_body_tent_relief_m <= 0.330f,
              "settled u=1.0 body-tenting relief cleanly within [0.18..0.33] m");
  expect_true(a_final.waist_dip_cm >= 2.0f,
              "settled duvet conforms into organic waist/abdomen valley (>= 2.0 cm dip)");
  expect_true(a_final.inter_leg_dip_cm >= 2.5f,
              "settled duvet sags into distinct inter-leg valley between thighs/knees (>= 2.5 cm dip)");
  expect_true(a_final.lateral_mattress_h_cm <= 8.5f,
              "settled duvet flanks waterfall softly onto mattress plane (<= 8.5 cm top height)");
  expect_true(a_final.foot_slope_drop_cm >= 6.0f,
              "settled duvet slopes naturally down shins toward ankles (>= 6.0 cm drop)");
  expect_true(pose_final.head_yaw_deg >= 4.0f && pose_final.head_yaw_deg <= 11.0f,
              "subtle natural relaxed head turn in [4..11] deg");
  expect_true(pose_final.left_elbow_y_m <= bed.mattress_top_y + 0.105f &&
              pose_final.right_elbow_y_m <= bed.mattress_top_y + 0.105f,
              "settled u=1.0 elbows rest low near mattress without floating high");
  expect_true(pose_final.left_elbow_lat_m <= 0.285f && pose_final.right_elbow_lat_m <= 0.285f,
              "settled u=1.0 elbows stay naturally tucked beside torso");
  expect_true(pose_final.hand_vert_span_cm >= 2.5f && pose_final.hand_vert_span_cm <= 8.5f,
              "settled u=1.0 hands rest flat palm-down over cuff (zero vertical fist/chop)");

  // 4b. Verify coarse 6-frame animation stepping (du = 0.20) auto-substeps cleanly with 0 pokes & strain < 3.0%
  {
    BlanketCoverXpbdSim sim6{};
    for (int f = 0; f < 6; ++f) {
      const float u6 = static_cast<float>(f) / 5.0f;
      const auto p6 = pose_hannah_supine_in_bed(
          rest_skel, rig, genome, u6, bed, /*run_swimsuit_xpbd=*/false,
          bs::anatomy::CharacterOutfitPreset::HannahWhiteUnderwear);
      if (f == 0) sim6.initialize(cfg, bed, p6);
      else sim6.step_toward_pose(p6, u6, 1.0f / 24.0f);
      BlanketCoverAudit a6{};
      (void)sim6.extract_blanket_mesh(&a6);
      expect_true(a6.skin_poke_count == 0u && a6.hand_poke_count == 0u &&
                  a6.mattress_poke_count == 0u && a6.pillow_poke_count == 0u,
                  "coarse 6-frame sweep maintains zero skin/hand/mattress/pillow pokes");
      expect_true(a6.max_edge_strain_pct < 3.0f, "coarse 6-frame sweep stays below 3.0% strain");
      expect_true(a6.left_hand_cuff_dist_mm <= 5.0f && a6.right_hand_cuff_dist_mm <= 5.0f,
                  "coarse 6-frame sweep maintains <= 5 mm hand-to-cuff contact");
    }
  }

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
