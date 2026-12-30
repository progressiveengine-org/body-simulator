// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/envelope_atlas.h"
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
  std::printf("=== Body Simulator Stage 2 (v111): BFAC0001 Parametric Head, Face FACS & Gullstrand Eyes ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (has_ssm) {
    bs::anatomy::EnvelopeAtlas::register_search_dir_from_file(ssm_path);
    bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);
  }

  const bs::anatomy::FaceAtlas* fa = bs::anatomy::FaceAtlas::global();
  expect(fa != nullptr && fa->is_loaded(), "BFAC0001 face atlas must load cleanly");
  if (!fa || !fa->is_loaded()) {
    std::fprintf(stderr, "[SUMMARY] %d failure(s) (missing bs_face_atlas.bin)\n", g_failures);
    return 1;
  }
  std::printf("[face_test] Loaded BFAC0001: V=%u, T=%u\n", fa->num_verts_, fa->num_tris_);

  // 1. Validate all 7 FACS expression presets & all 18 adult facial identities
  const char* expr_names[] = {"neutral", "smile", "duchenne", "smirk", "frown", "squint", "open_mouth"};
  for (const char* en : expr_names) {
    bs::anatomy::FacialExpressionFacs facs{};
    expect(bs::anatomy::parse_facial_expression_preset(en, facs), "Named FACS expression preset must parse");
  }
  for (size_t i = 0; i < bs::kCharacterGenotypePresetCount; ++i) {
    const auto cp = static_cast<bs::CharacterGenotypePreset>(i);
    bs::anatomy::FacialExpressionFacs rest{};
    const auto id = bs::anatomy::make_character_facial_identity(cp, &rest);
    expect(std::isfinite(id.jaw_width) && std::isfinite(id.nose_width) && std::isfinite(rest.au12_smile_l),
           "Curated facial identity & resting FACS must be finite");
  }

  // 2. Build F23, M25, F85 full body + Phase 6B skin + Stage 2 Head/Face + Gullstrand Eyes and verify morph=1, rig=1!
  auto build_face_body = [&](bs::CharacterGenotypePreset preset, const char* expr_opt = nullptr) {
    const bs::HumanGenotype gt = bs::make_character_genotype_preset(preset);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
    bs::anatomy::SkinBuildOptions skopt{};
    skopt.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);

    bs::anatomy::FaceHeadBuildOptions fhopt{};
    if (expr_opt != nullptr) {
      fhopt.override_facs = true;
      (void)bs::anatomy::parse_facial_expression_preset(expr_opt, fhopt.facs);
    }
    const auto rep = bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fhopt);
    expect(rep.used_face_atlas && rep.layers_built == 2u, "Stage 2 must emit Skin_HeadFace + Eyes_GullstrandGlobes");
    return sk;
  };

  const auto sk_hannah = build_face_body(bs::CharacterGenotypePreset::HannahMoeller);
  const auto sk_kemal  = build_face_body(bs::CharacterGenotypePreset::KemalKeller);
  const auto sk_doc    = build_face_body(bs::CharacterGenotypePreset::HeinrichEngelhardt);
  const auto sk_anna   = build_face_body(bs::CharacterGenotypePreset::AnnaHartmann);
  const auto sk_open   = build_face_body(bs::CharacterGenotypePreset::HannahMoeller, "open_mouth");

  const auto aud_h = bs::anatomy::audit_face_head_anatomy(sk_hannah);
  const auto aud_k = bs::anatomy::audit_face_head_anatomy(sk_kemal);
  const auto aud_d = bs::anatomy::audit_face_head_anatomy(sk_doc);
  const auto aud_a = bs::anatomy::audit_face_head_anatomy(sk_anna);
  std::printf("[face_audit Hannah 22F] valid=%d faceV=%zu eyeV=%zu nonFin=%zu IPD=%.1fmm neckGap=%.2fmm\n",
              static_cast<int>(aud_h.valid), aud_h.face_vertices, aud_h.eye_vertices,
              aud_h.non_finite_verts, aud_h.interpupillary_dist_mm, aud_h.neck_seam_max_gap_mm);
  std::printf("[face_audit Kemal 23M] valid=%d IPD=%.1fmm | [Doc 64M] valid=%d | [Anna 58F] valid=%d IPD=%.1fmm\n",
              static_cast<int>(aud_k.valid), aud_k.interpupillary_dist_mm,
              static_cast<int>(aud_d.valid), static_cast<int>(aud_a.valid), aud_a.interpupillary_dist_mm);

  expect(aud_h.valid && aud_k.valid && aud_d.valid && aud_a.valid, "Hannah, Kemal, Dr. Engelhardt & Anna face/eye audits must pass");
  expect(aud_h.non_finite_verts == 0u && aud_k.non_finite_verts == 0u && aud_d.non_finite_verts == 0u && aud_a.non_finite_verts == 0u,
         "Zero NaN/Inf vertices permitted in Skin_HeadFace or Eyes_GullstrandGlobes");

  // 2B. Verify optional Stage 4.7 oral cavity (gingiva + tongue) & new portrait/geriatric named poses!
  {
    const bs::HumanGenotype gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk_oral = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                           : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
    bs::anatomy::SkinBuildOptions skopt{};
    (void)bs::anatomy::attach_skin_to_skeleton(sk_oral, bg, gt, skopt);
    bs::anatomy::FaceHeadBuildOptions fhopt{};
    fhopt.include_oral_cavity = true;
    const auto rep_oral = bs::anatomy::attach_face_head_to_skeleton(sk_oral, bg, gt, fhopt);
    expect(rep_oral.layers_built == 3u && find_part(sk_oral, "Oral_CavityGingivaTongue") != nullptr,
           "include_oral_cavity=true must emit Oral_CavityGingivaTongue");
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
    std::array<float, 3> pr{};
    expect(bs::physics::fill_named_body_pose("contrapposto_l", pe, pr), "contrapposto_l pose must parse");
    expect(bs::physics::fill_named_body_pose("portrait_relaxed", pe, pr), "portrait_relaxed pose must parse");
    expect(bs::physics::fill_named_body_pose("geriatric_standing", pe, pr), "geriatric_standing pose must parse");
    // Architectural guard: assign_skeleton_joint_ids must NEVER overwrite pre-baked per-vertex joint IDs
    // on Skin_HeadFace, Eyes_GullstrandGlobes, Skin_IntegumentLimbs, or Oral_CavityGingivaTongue!
    const auto rig_chk = bs::anatomy::extract_ct_skeleton_rig(sk_oral);
    bs::anatomy::assign_skeleton_joint_ids(sk_oral, rig_chk);
    const auto* f_chk = find_part(sk_oral, "Skin_HeadFace");
    const auto* e_chk = find_part(sk_oral, "Eyes_GullstrandGlobes");
    const auto* l_chk = find_part(sk_oral, "Skin_IntegumentLimbs");
    bool head_jid_ok = false, eye_jid_ok = false, limb_jid_ok = false;
    if (f_chk) {
      for (uint8_t j : f_chk->vertex_joint_id) if (j == static_cast<uint8_t>(bs::anatomy::RigJointId::Cranium)) { head_jid_ok = true; break; }
    }
    if (e_chk) {
      for (uint8_t j : e_chk->vertex_joint_id) if (j == static_cast<uint8_t>(bs::anatomy::RigJointId::Cranium)) { eye_jid_ok = true; break; }
    }
    if (l_chk) {
      for (uint8_t j : l_chk->vertex_joint_id) if (j == static_cast<uint8_t>(bs::anatomy::RigJointId::ForearmL)) { limb_jid_ok = true; break; }
    }
    expect(head_jid_ok && eye_jid_ok && limb_jid_ok,
           "assign_skeleton_joint_ids must preserve pre-baked Head/Forearm joint IDs on Skin_* and Eyes_*");
  }
  expect(aud_h.interpupillary_dist_mm >= 56.0f && aud_h.interpupillary_dist_mm <= 68.0f,
         "Clinical adult female IPD must lie in [56..68] mm");
  expect(aud_k.interpupillary_dist_mm >= 56.0f && aud_k.interpupillary_dist_mm <= 72.0f,
         "Clinical adult male IPD must lie in [56..72] mm");

  // 3. Verify exact 1:1 morph=1, rig=1 topology invariance across Female 22y, Male 23y & Aged 64y!
  const auto* fh = find_part(sk_hannah, "Skin_HeadFace");
  const auto* fk = find_part(sk_kemal,  "Skin_HeadFace");
  const auto* fd = find_part(sk_doc,    "Skin_HeadFace");
  const auto* fo = find_part(sk_open,   "Skin_HeadFace");
  const auto* eh = find_part(sk_hannah, "Eyes_GullstrandGlobes");
  const auto* ek = find_part(sk_kemal,  "Eyes_GullstrandGlobes");
  const auto* ed = find_part(sk_doc,    "Eyes_GullstrandGlobes");
  expect(fh && fk && fd && fo && eh && ek && ed, "Skin_HeadFace & Eyes_GullstrandGlobes must exist on all presets");
  if (fh && fk && fd && fo && eh && ek && ed) {
    expect(fh->positions.size() == fk->positions.size() && fh->positions.size() == fd->positions.size() &&
           fh->indices.size() == fk->indices.size() && fh->indices.size() == fd->indices.size(),
           "Skin_HeadFace must preserve exact 1:1 morph=1 topology across sex & age");
    expect(eh->positions.size() == ek->positions.size() && eh->positions.size() == ed->positions.size() &&
           eh->indices.size() == ek->indices.size() && eh->indices.size() == ed->indices.size(),
           "Eyes_GullstrandGlobes must preserve exact 1:1 morph=1 topology across sex & age");

    // Verify AU26 jaw drop physically lowers the chin/lower jaw vertices cleanly!
    // Use nose-tip-relative anterior threshold (`z > z_nose_max - 36 mm`) so forward cranial plumb-line
    // registration (`T_frame`) never confuses the anterior neck collar with the chin!
    float z_nose_max = -1e9f;
    for (size_t i = 0; i < fh->positions.size() / 3u; ++i) {
      if (std::fabs(fh->positions[i * 3u]) < 0.015f) {
        z_nose_max = std::max(z_nose_max, fh->positions[i * 3u + 2u]);
      }
    }
    float ymin_calm = 1e9f, ymin_open = 1e9f;
    for (size_t i = 0; i < fh->positions.size() / 3u; ++i) {
      if (std::fabs(fh->positions[i * 3u]) < 0.015f && fh->positions[i * 3u + 2u] > z_nose_max - 0.036f) {
        ymin_calm = std::min(ymin_calm, fh->positions[i * 3u + 1u]);
        ymin_open = std::min(ymin_open, fo->positions[i * 3u + 1u]);
      }
    }
    const float jaw_drop_mm = (ymin_calm - ymin_open) * 1000.0f;
    std::printf("[face_test] AU26 open_mouth chin descent = %.2f mm\n", jaw_drop_mm);
    expect(jaw_drop_mm > 6.0f, "FACS AU26 jaw drop must lower anterior chin by > 6 mm");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 2 (v111) BFAC0001 Head, Face FACS & Gullstrand Eye checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
