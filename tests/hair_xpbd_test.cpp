// SPDX-License-Identifier: AGPL-3.0-only
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/hair_xpbd_solver.h"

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
  std::printf("=== Body Simulator Stage 4.12 (v120): Beyond-HairWorks XPBD/Cosserat Hair Physics & Facial Vellus Peach-Fuzz ===\n");

  // 1. Standalone Cosserat/XPBD inextensibility, wind response & shoulder capsule collision test!
  bs::BodyGenome bg{};
  bg.sex = bs::BiologicalSex::Female;
  bg.age_years = 22.0;
  bg.height_m = 1.68;

  bs::anatomy::ProceduralSkeleton empty_sk{};
  const std::array<float, 3> head_c{0.0f, 0.70f, 0.0f};
  auto rig = bs::physics::build_hair_collision_rig_from_skeleton(empty_sk, bg, head_c);
  expect(rig.capsules.size() >= 4u, "HairCollisionRig must construct neck + bilateral shoulder + upper-thorax capsules");

  // Create a 12-node shoulder-length strand hanging from the left parietal scalp over the left shoulder!
  std::vector<std::array<float, 3>> rest_sp;
  for (int k = 0; k <= 11; ++k) {
    const float u = static_cast<float>(k) / 11.0f;
    rest_sp.push_back({0.095f + 0.030f * u, 0.76f - 0.34f * u, -0.02f});
  }

  // 1A. Strong lateral wind (+8 m/s in +X) must deflect tips > 25 mm while preserving exact FTL inextensibility (< 0.5%)!
  std::vector<bs::physics::HairStrandState> wind_batch;
  wind_batch.push_back(bs::physics::init_hair_strand_state(rest_sp, 42u, 0.75f, false));
  bs::physics::HairPhysicsParams wp{};
  wp.wind_mps = {8.5f, 0.0f, -1.5f};
  wp.turbulence_01 = 0.25f;
  wp.substeps = 24;
  const auto wrep = bs::physics::solve_hair_strands_xpbd(wind_batch, rig, wp);
  const float wind_dx_mm = (wind_batch[0].pos.back()[0] - rest_sp.back()[0]) * 1000.0f;
  std::printf("[XPBD wind] strands=%zu strain=%.3f%% tipDisp=%.1fmm dx=+%.1fmm colPush=%zu\n",
              wrep.strands_solved, wrep.max_length_strain_pct, wrep.max_tip_displacement_mm,
              wind_dx_mm, wrep.collision_pushes);
  expect(wrep.non_finite_nodes == 0u && wrep.max_length_strain_pct < 0.5f,
         "FTL/XPBD hair solver must preserve exact inextensibility (< 0.5% strain) with 0 NaNs");
  expect(wind_dx_mm > 25.0f, "Lateral 8.5 m/s wind must blow hair tips strongly downwind (> 25 mm)");

  // 1B. Tilted gravity (35 deg lateral head tilt) must swing hanging lock cleanly along tilted gravity vector!
  std::vector<bs::physics::HairStrandState> tilt_batch;
  tilt_batch.push_back(bs::physics::init_hair_strand_state(rest_sp, 99u, 0.50f, false));
  bs::physics::HairPhysicsParams tp{};
  tp.gravity_mps2 = {9.81f * 0.574f, -9.81f * 0.819f, 0.0f};
  tp.stiffness_01 = 0.35f;
  tp.substeps = 24;
  const auto trep = bs::physics::solve_hair_strands_xpbd(tilt_batch, rig, tp);
  const float tilt_dx_mm = (tilt_batch[0].pos.back()[0] - rest_sp.back()[0]) * 1000.0f;
  std::printf("[XPBD head-tilt] strain=%.3f%% tilt_dx=+%.1fmm\n", trep.max_length_strain_pct, tilt_dx_mm);
  expect(trep.max_length_strain_pct < 0.5f && tilt_dx_mm > 18.0f,
         "Tilted head-local gravity must drape hair tips realistically along world vertical");

  // 1C. Wet hair (+45% weight, lower stiffness) must hang heavier/lower than dry hair under identical wind!
  std::vector<bs::physics::HairStrandState> wet_batch;
  wet_batch.push_back(bs::physics::init_hair_strand_state(rest_sp, 42u, 0.75f, false));
  bs::physics::HairPhysicsParams wetp = wp;
  wetp.wetness_01 = 0.90f;
  (void)bs::physics::solve_hair_strands_xpbd(wet_batch, rig, wetp);
  std::printf("[XPBD wet vs dry] dry_tip_y=%.4f vs wet_tip_y=%.4f\n",
              wind_batch[0].pos.back()[1], wet_batch[0].pos.back()[1]);
  expect(wet_batch[0].pos.back()[1] < wind_batch[0].pos.back()[1],
         "Wet hair (+45% gravitational mass) must droop lower than dry hair under identical lateral wind");

  // 2. Full End-to-End Integration on Live Hannah Moeller (`Hair_Scalp` Ponytail XPBD + `Hair_FacialVellus` Peach-Fuzz!)
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (has_ssm) bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);

  const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  bs::apply_genotype_to_body_genome(bg, gt);
  const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
  auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                    : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
  bs::anatomy::FaceHeadBuildOptions fhopt{};
  (void)bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fhopt);

  bs::anatomy::HairBuildOptions hopt{};
  hopt.include_vellus_peach_fuzz = true;
  hopt.physics.wind_mps = {6.0f, 0.0f, -1.0f};
  hopt.physics.turbulence_01 = 0.30f;
  const auto hrep = bs::anatomy::attach_hair_to_skeleton(sk, bg, gt, hopt);
  const auto haud = bs::anatomy::audit_hair_anatomy(sk);
  std::printf("[Hannah XPBD+Vellus] valid=%d layers=%zu scalp=%zu vellus=%zu xpbd_solved=%zu strain=%.3f%% tipDisp=%.1fmm\n",
              static_cast<int>(haud.valid), hrep.layers_built, hrep.scalp_strands, hrep.vellus_strands,
              hrep.physics_report.strands_solved, hrep.physics_report.max_length_strain_pct,
              hrep.physics_report.max_tip_displacement_mm);

  expect(haud.valid && haud.non_finite_verts == 0u && haud.skull_penetrating_verts == 0u,
         "Hannah full hair + XPBD ponytail + facial vellus peach-fuzz must pass hair anatomy audit cleanly");
  expect(hrep.vellus_strands >= 1000u, "Facial peach-fuzz layer must emit >= 1000 fine translucent vellus hairs");
  expect(hrep.physics_report.strands_solved >= 100u && hrep.physics_report.max_length_strain_pct < 0.5f,
         "Hannah cascading ponytail must solve through XPBD with < 0.5% inextensibility strain");

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 4.12 (v120) Beyond-HairWorks XPBD Physics & Facial Vellus Peach-Fuzz checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
