// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/lacrimal_tear_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "core/human_genotype.h"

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
  std::printf("=== Body Simulator Stage 4.10 (v118): SOTA Lacrimal Apparatus, Tear Physiology & Physical Droplets ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (has_ssm) bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);

  // 1. Validate all 8 tear trigger preset slugs
  const char* slugs[] = {"basal", "welling", "reflex", "emotional", "sobbing", "dry_eye", "epiphora_l", "epiphora_r"};
  for (const char* sl : slugs) {
    bs::anatomy::TearTriggerKind tk{};
    expect(bs::anatomy::parse_tear_trigger_preset(sl, tk), "Tear trigger preset slug must parse");
  }

  // 2. Validate TFOS DEWS II clinical tear-film physiology curves
  bs::BodyGenome bg_f{};
  bg_f.sex = bs::BiologicalSex::Female;
  bg_f.age_years = 22.0;
  bg_f.height_m = 1.68;

  const auto ph_basal = bs::anatomy::evaluate_tear_physiology(bg_f, bs::anatomy::TearTriggerKind::Basal);
  const auto ph_dry   = bs::anatomy::evaluate_tear_physiology(bg_f, bs::anatomy::TearTriggerKind::DryEyeSicca);
  const auto ph_cry   = bs::anatomy::evaluate_tear_physiology(bg_f, bs::anatomy::TearTriggerKind::Emotional);
  const auto ph_sob   = bs::anatomy::evaluate_tear_physiology(bg_f, bs::anatomy::TearTriggerKind::Sobbing);
  const auto ph_epi_l = bs::anatomy::evaluate_tear_physiology(bg_f, bs::anatomy::TearTriggerKind::EpiphoraLeft);

  std::printf("[tear_physio] basal=%.1fuL/m (TBUT=%.1fs) | dry=%.1fuL/m (TBUT=%.1fs, %.0f mOsm) | cry=%.1fuL/m (men=%.2fmm) | sob=%.1fuL/m\n",
              ph_basal.secretion_ul_per_min, ph_basal.tear_breakup_time_s,
              ph_dry.secretion_ul_per_min, ph_dry.tear_breakup_time_s, ph_dry.osmolarity_mosm_l,
              ph_cry.secretion_ul_per_min, ph_cry.meniscus_height_mm, ph_sob.secretion_ul_per_min);

  expect(ph_dry.tear_breakup_time_s < 5.0f && ph_dry.osmolarity_mosm_l > 316.0f &&
         ph_dry.meniscus_height_mm < ph_basal.meniscus_height_mm,
         "DryEyeSicca must exhibit TBUT < 5 s, hyperosmolarity > 316 mOsm/L & collapsed tear meniscus");
  expect(ph_sob.secretion_ul_per_min > ph_cry.secretion_ul_per_min &&
         ph_cry.secretion_ul_per_min > ph_basal.secretion_ul_per_min * 10.0f,
         "Emotional & sobbing tearing must sharply elevate lacrimal secretion above basal rate");
  expect(ph_epi_l.overflow_l_01 > 0.5f && ph_epi_l.overflow_r_01 == 0.0f && ph_epi_l.periorbital_flush_01 == 0.0f,
         "Unilateral left epiphora must overflow strictly on Left side without emotional flush");

  // 3. Build full live face + eyes + internal lacrimal apparatus + geodesic crying cheek trails & sessile droplets!
  const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  bs::apply_genotype_to_body_genome(bg_f, gt);
  const auto dim = bs::anatomy::derive_dimorphism_profile(bg_f);
  auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg_f, dim, true, 0.0f)
                    : bs::anatomy::build_isolated_bone(bg_f, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
  bs::anatomy::FaceHeadBuildOptions fhopt{};
  const auto frep = bs::anatomy::attach_face_head_to_skeleton(sk, bg_f, gt, fhopt);

  bs::anatomy::LacrimalBuildOptions lopt{};
  lopt.trigger = bs::anatomy::TearTriggerKind::Sobbing;
  lopt.include_anatomy_glands = true;
  lopt.include_dynamic_tears = true;
  lopt.tear_time_s = 3.6f;
  lopt.has_live_face_landmarks = frep.used_face_atlas;
  lopt.live_face_landmarks = frep.live_landmarks;

  const auto lrep = bs::anatomy::attach_lacrimal_tears_to_skeleton(sk, bg_f, lopt);
  const auto laud = bs::anatomy::audit_lacrimal_anatomy(sk);
  std::printf("[lacrimal sobbing] valid=%d layers=%zu tris=%zu ductules=%zu trails=%zu drops=%zu maxSkinGap=%.2fmm\n",
              static_cast<int>(laud.valid), lrep.layers_built, lrep.total_triangles_added,
              lrep.ductules_emitted, lrep.trails_emitted, lrep.droplets_emitted, lrep.max_skin_gap_mm);

  expect(laud.valid && laud.has_glands_and_drainage && laud.has_dynamic_tears,
         "Both Lacrimal_GlandsAndDrainage and Lacrimal_DynamicTears must build & pass audit cleanly");
  expect(lrep.ductules_emitted == 12u && lrep.trails_emitted >= 4u && lrep.droplets_emitted >= 10u,
         "Sobbing mode must emit 12 secretory ductules, multi-stream cheek trails & sessile tear droplets");
  if (frep.used_face_atlas) {
    expect(lrep.max_skin_gap_mm < 3.0f,
           "Geodesic cheek tear trails must cling tightly (< 3 mm) onto live morphed Skin_HeadFace");
  }

  // 4. Verify `assign_skeleton_joint_ids` preserves Cranium joint IDs on `Lacrimal_*` layers!
  const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk);
  bs::anatomy::assign_skeleton_joint_ids(sk, rig);
  const auto* lt = find_part(sk, "Lacrimal_DynamicTears");
  const auto* lg = find_part(sk, "Lacrimal_GlandsAndDrainage");
  expect(lt != nullptr && lg != nullptr, "Both Lacrimal_* layers must persist cleanly on skeleton");
  bool j_ok = true;
  if (lt) {
    for (uint8_t j : lt->vertex_joint_id) {
      if (j != static_cast<uint8_t>(bs::anatomy::RigJointId::Cranium)) { j_ok = false; break; }
    }
  }
  expect(j_ok, "assign_skeleton_joint_ids must preserve RigJointId::Cranium on Lacrimal_DynamicTears");

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 4.10 (v118) SOTA Lacrimal Apparatus & Physical Tear checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
