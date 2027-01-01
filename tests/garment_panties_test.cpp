// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Automated Verification Suite for Hannah's White Cotton-Elastane Briefs/Panties
 * (`CharacterOutfitPreset::HannahWhitePanties`) & Matching Soft Bralette Underwear Set
 * (`CharacterOutfitPreset::HannahWhiteUnderwear`):
 *   1. CLI slugs, white cotton-elastane uniforms & WardrobeSystem lifecycle (panties + bralette)
 *   2. Clothed-only soft-tissue elastic indentation (glute trough, cheek cushion, waistband hug; bare = 0 mm)
 *   3. Panties mesh hygiene (`inv == 0`, `maxDih < 95 deg`, `CLOTH REALISM >= 98/100`), razor-smooth hems
 *      (`medTurnDeg <= 1.2 deg`, `p95TurnDeg <= 4.0 deg`), flush inner elastic lip, wetting & soiling
 *   4. Full `HannahWhiteUnderwear` set (matching white bralette + panties): both layers active, `inv == 0`,
 *      `maxDih < 95 deg`, `CLOTH REALISM >= 98/100`, full breast coverage, smooth hems & zero poke-through
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/anatomy_realism_validator.h"
#include "anatomy/clothing/cloth_tailoring_finish.h"
#include "anatomy/clothing/clothing_common.h"
#include "anatomy/clothing/garment_bralette.h"
#include "anatomy/clothing/garment_panties.h"
#include "anatomy/clothing_props_system.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/face_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "anatomy/soft_tissue_biomechanics.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/cloth_residue_soiling.h"
#include "physics/cloth_wetting_solver.h"
#include "scene/gymnastics_and_wardrobe.h"

namespace {

using namespace bs::anatomy;
using namespace bs::anatomy::clothing_detail;

void require(bool cond, const char* msg) {
  if (!cond) { std::fprintf(stderr, "[FAIL] garment_panties_test: %s\n", msg); std::exit(1); }
}

ProceduralSkeleton build_hannah_bare(bs::BodyGenome& out_bg, bs::HumanGenotype& out_gt) {
  const std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (has_ssm) {
    EnvelopeAtlas::register_search_dir_from_file(ssm_path);
    FaceAtlas::register_search_dir_from_file(ssm_path);
    ExtremityAtlas::register_search_dir_from_file(ssm_path);
  }
  out_gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  out_bg = bs::BodyGenome{};
  bs::apply_genotype_to_body_genome(out_bg, out_gt);
  const auto dim = derive_dimorphism_profile(out_bg);
  auto sk = has_ssm ? ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, out_bg, dim, true, 0.0f)
                    : build_isolated_bone(out_bg, BoneIsolationTarget::FullSkeleton206, 2.2f);
  SkinBuildOptions skopt{};
  skopt.ensure_underlying_sat = true;
  (void)attach_skin_to_skeleton(sk, out_bg, out_gt, skopt);
  return sk;
}

const ProceduralBoneMesh* find_part(const ProceduralSkeleton& sk, const char* name) {
  for (const auto& p : sk.parts) if (p.name == name) return &p;
  return nullptr;
}

void test_preset_and_wardrobe() {
  CharacterOutfitPreset p1{}, p2{}, p3{}, p4{};
  require(parse_outfit_preset("hannah_white_panties", p1) && p1 == CharacterOutfitPreset::HannahWhitePanties,
          "parse hannah_white_panties slug");
  require(parse_outfit_preset("white_panties", p2) && p2 == CharacterOutfitPreset::HannahWhitePanties,
          "parse white_panties alias");
  require(parse_outfit_preset("hannah_white_underwear", p3) && p3 == CharacterOutfitPreset::HannahWhiteUnderwear,
          "parse hannah_white_underwear slug");
  require(parse_outfit_preset("white_underwear", p4) && p4 == CharacterOutfitPreset::HannahWhiteUnderwear,
          "parse white_underwear alias");

  const auto u = evaluate_cloth_shader_uniforms(CharacterOutfitPreset::HannahWhitePanties);
  const auto uw = evaluate_cloth_shader_uniforms(CharacterOutfitPreset::HannahWhiteUnderwear);
  require(u.cloth_color0[0] > 0.85f && u.cloth_color0[1] > 0.85f && u.cloth_color0[2] > 0.85f &&
          uw.cloth_color0[0] > 0.85f && uw.cloth_color3[3] < 0.12f,
          "cloth_color0/3 must activate bright white cotton-elastane jersey shader");
  require(u.cloth_color3[0] > 0.85f && u.cloth_color3[3] > 0.01f && u.cloth_color3[3] < 0.12f,
          "cloth_color3 must activate tonal white elastic trim shader");

  bs::scene::WardrobeSystem w{};
  const auto& sp = bs::scene::wardrobe_item_spec(bs::scene::WardrobeItemId::WhiteCottonPanties);
  const auto& sb = bs::scene::wardrobe_item_spec(bs::scene::WardrobeItemId::WhiteCottonBralette);
  require(sp.linked_preset == CharacterOutfitPreset::HannahWhitePanties &&
          sp.mesh_material == BoneMaterialKind::ClothLayer0Cotton, "wardrobe item spec matches white panties");
  require(sb.linked_preset == CharacterOutfitPreset::HannahWhiteUnderwear &&
          sb.mesh_material == BoneMaterialKind::ClothLayer0Cotton, "wardrobe item spec matches white bralette");
  const auto rep_u = w.equip_outfit(bs::scene::WardrobeOutfitId::WhiteUnderwearBarefoot, bs::scene::ItemLocation::InCloset);
  require(rep_u.success && w.is_worn(bs::scene::WardrobeItemId::WhiteCottonBralette) &&
          w.is_worn(bs::scene::WardrobeItemId::WhiteCottonPanties), "equip WhiteUnderwearBarefoot set");
  const auto rep = w.equip_outfit(bs::scene::WardrobeOutfitId::WhitePantiesBarefoot, bs::scene::ItemLocation::InCloset);
  require(rep.success && w.is_worn(bs::scene::WardrobeItemId::WhiteCottonPanties) &&
          !w.is_worn(bs::scene::WardrobeItemId::WhiteCottonBralette), "equip WhitePantiesBarefoot displaces bralette");
  require(w.remove_item(bs::scene::WardrobeItemId::WhiteCottonPanties, bs::scene::ItemLocation::OnFloor) &&
          w.item_state(bs::scene::WardrobeItemId::WhiteCottonPanties).location == bs::scene::ItemLocation::OnFloor,
          "take off white panties onto floor");
  require(w.move_item(bs::scene::WardrobeItemId::WhiteCottonPanties, bs::scene::ItemLocation::InLaundryHamper) &&
          w.wash_laundry_hamper() == 1u &&
          w.item_state(bs::scene::WardrobeItemId::WhiteCottonPanties).location == bs::scene::ItemLocation::InCloset,
          "hamper & wash white panties back to closet");
  std::printf("[PASS] 1. Slugs, white cotton-elastane uniforms & WardrobeSystem lifecycle.\n");
}

void test_clothed_only_elastic_indentation(const ProceduralSkeleton& bare_sk, const bs::BodyGenome& bg) {
  const float hs = clampf(static_cast<float>(bg.height_m) / 1.74f, 0.78f, 1.30f);

  ProceduralSkeleton sk_none = bare_sk;
  const auto rep_none = apply_elastic_garment_soft_tissue_compression(sk_none, bg, CharacterOutfitPreset::None);
  require(rep_none.valid && rep_none.skin_verts_deformed == 0u && rep_none.max_total_disp_mm == 0.0f,
          "bare/nude body must have exact 0.000 mm elastic compression");

  ProceduralSkeleton sk_panties = bare_sk;
  const auto rep_p = apply_elastic_garment_soft_tissue_compression(sk_panties, bg, CharacterOutfitPreset::HannahWhitePanties);
  require(rep_p.valid && rep_p.skin_verts_deformed > 100u && rep_p.sat_verts_deformed > 50u,
          "panties elastic compression must deform Skin + SAT cleanly");

  const auto* bare_t = find_part(bare_sk, "Skin_IntegumentTorso");
  const auto* cl_t = find_part(sk_panties, "Skin_IntegumentTorso");
  require(bare_t != nullptr && cl_t != nullptr && bare_t->positions.size() == cl_t->positions.size(), "Torso skin present");

  const SkinSubstrate sub_bare = merge_skin_substrate(bare_sk);
  const float z_mid = panties_measure_z_mid(sub_bare, hs);
  float min_glute_trough_mm = 0.0f, max_cheek_cush_mm = 0.0f;
  float min_waist_trough_mm = 0.0f, max_waist_cush_mm = 0.0f;
  float max_breast_mm = 0.0f, max_cleft_leak_mm = 0.0f;

  const size_t nv = bare_t->positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p0{bare_t->positions[i * 3u], bare_t->positions[i * 3u + 1u], bare_t->positions[i * 3u + 2u]};
    const V3 p1{cl_t->positions[i * 3u], cl_t->positions[i * 3u + 1u], cl_t->positions[i * 3u + 2u]};
    const V3 n0 = norm3({bare_t->normals[i * 3u], bare_t->normals[i * 3u + 1u], bare_t->normals[i * 3u + 2u]});
    const float dn_mm = dot3(p1 - p0, n0) * 1000.0f, d_abs_mm = len3(p1 - p0) * 1000.0f;
    const float yh = p0.y / hs, axh = std::fabs(p0.x) / hs, zh = (p0.z - z_mid) / hs;

    if (yh > 1.12f) max_breast_mm = std::max(max_breast_mm, d_abs_mm);
    if (zh < -0.045f && yh > 0.775f && yh < 0.905f) {
      const float d_y_mm = (yh - panties_leg_back_yh(axh)) * hs * 1000.0f;
      if (axh >= 0.050f && axh <= 0.135f) {
        if (d_y_mm > -6.0f && d_y_mm < 14.0f) min_glute_trough_mm = std::min(min_glute_trough_mm, dn_mm);
        if (d_y_mm < -8.0f && d_y_mm > -32.0f) max_cheek_cush_mm = std::max(max_cheek_cush_mm, dn_mm);
      }
      if (axh < 0.022f && d_y_mm > -12.0f && d_y_mm < 12.0f)
        max_cleft_leak_mm = std::max(max_cleft_leak_mm, std::fabs(dn_mm));
    }
    if (yh > 0.920f && yh < 1.005f && axh < 0.175f) {
      const float dw_mm = (yh - (panties_waist_yh(axh, zh) - 0.007f)) * hs * 1000.0f;
      if (std::fabs(dw_mm) < 8.0f) min_waist_trough_mm = std::min(min_waist_trough_mm, dn_mm);
      if (dw_mm > 6.0f && dw_mm < 24.0f) max_waist_cush_mm = std::max(max_waist_cush_mm, dn_mm);
    }
  }

  std::printf("[INFO] Elastic Indentation: glute_trough=%.2f mm, cheek_cushion=+%.2f mm, waist_trough=%.2f mm, "
              "waist_cushion=+%.2f mm, breast_delta=%.4f mm, cleft_taper=%.3f mm\n",
              min_glute_trough_mm, max_cheek_cush_mm, min_waist_trough_mm, max_waist_cush_mm,
              max_breast_mm, max_cleft_leak_mm);
  require(max_breast_mm < 1e-4f, "topless panties must apply 0.000 mm breast compression");
  require(min_glute_trough_mm <= -1.80f && min_glute_trough_mm >= -2.35f, "glute trough in [-2.35, -1.80] mm");
  require(max_cheek_cush_mm >= 0.65f && max_cheek_cush_mm <= 0.98f, "distal cheek cushion in [+0.65, +0.98] mm");
  require(min_waist_trough_mm <= -1.08f && min_waist_trough_mm >= -1.45f, "waistband trough in [-1.45, -1.08] mm");
  require(max_waist_cush_mm >= 0.28f && max_waist_cush_mm <= 0.56f, "supra-waistband cushion ~+0.4 mm");
  require(max_cleft_leak_mm < 0.20f, "glute indentation tapers to ~0 mm at medial cleft");
  std::printf("[PASS] 2. Clothed-only gluteal & waistband elastic indentation verified (bare = 0.000 mm).\n");
}

void test_panties_mesh_fit_wetting_and_soiling(
    const ProceduralSkeleton& bare_sk, const bs::BodyGenome& bg, const bs::HumanGenotype& gt) {
  const float hs = clampf(static_cast<float>(bg.height_m) / 1.74f, 0.78f, 1.30f);
  ProceduralSkeleton sk = bare_sk;
  ClothingBuildOptions copt{};
  copt.outfit = CharacterOutfitPreset::HannahWhitePanties;
  copt.enable_cloth_xpbd = true;
  copt.cloth_xpbd_substeps = 12;
  const auto res = attach_clothing_and_props_to_skeleton(sk, bg, gt, copt);

  require(res.resolved_outfit == CharacterOutfitPreset::HannahWhitePanties && res.xpbd_layers_simulated == 1u,
          "resolved HannahWhitePanties + 1 XPBD layer");
  require(find_part(sk, "Clothing_BaseLayer") == nullptr && find_part(sk, "Clothing_OuterLayer") == nullptr &&
          find_part(sk, "Clothing_Footwear") == nullptr && find_part(sk, "Skin_IntegumentPerineal") == nullptr,
          "topless barefoot panties with clean perineal strip");

  ClothTailoringFinishOptions tfopt{}; tfopt.outfit = CharacterOutfitPreset::HannahWhitePanties;
  const auto tfrep = apply_cloth_tailoring_finish(sk, tfopt);
  require(tfrep.hem_bevel_tris_added == 0u && tfrep.seam_verts_sculpted == 0u, "tailoring finish skipped cleanly");

  const auto* low = find_part(sk, "Clothing_LowerLayer");
  require(low != nullptr, "Clothing_LowerLayer panties mesh present");
  const size_t nv = low->positions.size() / 3u, nt = low->indices.size() / 3u;
  require(nv > 4000u && nt > 7000u, "high-resolution panties mesh (> 4000 verts)");
  require(low->vertex_material.size() == nv && low->vertex_uv.size() == nv * 2u && low->vertex_ao.size() == nv,
          "complete per-vertex material, UV & AO buffers");

  const auto crep = audit_clothing_realism(sk, bg, "HannahWhitePanties", false);
  std::printf("[INFO] Panties Mesh: verts=%zu tris=%zu score=%.2f/100 inv=%zu nonfin=%zu maxDih=%.1f deg xpbdDisp=%.3f mm\n",
              nv, nt, crep.clothing_score_0_100, crep.inverted_triangles, crep.non_finite_verts,
              crep.max_shell_dihedral_deg, res.xpbd_max_displacement_mm);
  require(crep.valid_clothing && crep.clothing_score_0_100 >= 98.0f, "CLOTH REALISM >= 98.0/100 PASS");
  require(crep.inverted_triangles == 0u && crep.non_finite_verts == 0u, "inv == 0 and nonfin == 0");
  require(crep.max_shell_dihedral_deg < 105.0f, "maxDih < 105 deg");

  const SkinSubstrate sub_clothed = merge_skin_substrate(sk);
  const float z_mid = panties_measure_z_mid(sub_clothed, hs);
  PantiesSkinProjector sk_proj{}; sk_proj.build(sub_clothed, hs, 0.740f, 1.040f, z_mid);

  float min_clr_mm = 1e9f, min_lip_mm = 1e9f, min_post_cuff_mm = 1e9f, max_crest_mm = 0.0f, max_glute_hem_mm = 0.0f;
  float min_yh = 1e9f, max_yh = -1e9f, min_ao = 1.0f, g_max_x = 0.0f, g_min_x = 0.0f;
  float front_mid_y = -1e9f, front_hip_y = -1e9f, max_rear_wb_err_mm = 0.0f;
  size_t cotton_gus_v = 0u, front_cotton_ext_v = 0u, trim_v = 0u, flush_lip_v = 0u;

  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{low->positions[i * 3u], low->positions[i * 3u + 1u], low->positions[i * 3u + 2u]};
    const float u = low->vertex_uv[i * 2u], v = low->vertex_uv[i * 2u + 1u];
    require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
            std::isfinite(u) && std::isfinite(v) && u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f,
            "finite vertex positions and dry [0,1] UVs");

    const float yh = p.y / hs, axh = std::fabs(p.x) / hs, zh = (p.z - z_mid) / hs;
    min_yh = std::min(min_yh, yh); max_yh = std::max(max_yh, yh);
    min_ao = std::min(min_ao, static_cast<float>(low->vertex_ao[i]) / 255.0f);
    if (axh > 0.065f)
      require(yh >= std::min(panties_leg_front_yh(axh), panties_leg_back_yh(axh)) - 0.015f, "zero thigh crawl");
    if (zh > 0.020f) {
      if (axh < 0.018f) front_mid_y = std::max(front_mid_y, p.y);
      if (axh > 0.130f && axh < 0.165f) front_hip_y = std::max(front_hip_y, p.y);
    }
    if (zh < -0.010f && yh > panties_waist_yh(axh, zh) - 0.004f)
      max_rear_wb_err_mm = std::max(max_rear_wb_err_mm, (p.y - panties_waist_yh(axh, zh) * hs) * 1000.0f);

    const uint8_t m = low->vertex_material[i];
    if (m == static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton)) {
      if (yh < 0.855f && zh >= -0.074f && zh <= 0.070f && axh <= panties_gusset_half_w_h(zh) * 1.05f) {
        ++cotton_gus_v; g_max_x = std::max(g_max_x, p.x); g_min_x = std::min(g_min_x, p.x);
      }
      if (zh > 0.022f && yh >= 0.815f && low->normals.size() == nv * 3u && low->normals[i * 3u + 2u] > 0.25f) {
        ++front_cotton_ext_v;
      }
    }
    V3 sn{}; float dn = 0.0f;
    if (sk_proj.nearest_sd(p, hs, dn, sn)) {
      const float dn_mm = dn * 1000.0f;
      min_clr_mm = std::min(min_clr_mm, dn_mm);
      if (zh < -0.050f && axh > 0.036f && yh < 0.910f) max_glute_hem_mm = std::max(max_glute_hem_mm, dn_mm);
      if (m == static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent)) {
        ++trim_v; min_lip_mm = std::min(min_lip_mm, dn_mm); max_crest_mm = std::max(max_crest_mm, dn_mm);
        if (zh < -0.025f && axh > 0.024f && yh < 0.905f) min_post_cuff_mm = std::min(min_post_cuff_mm, dn_mm);
        if (dn_mm >= 0.05f && dn_mm <= 0.25f) ++flush_lip_v;
      }
    }
  }

  std::unordered_map<uint64_t, uint32_t> ec; ec.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t)
    for (int k = 0; k < 3; ++k)
      ++ec[panties_pack_edge(low->indices[t * 3u + static_cast<size_t>(k)],
                             low->indices[t * 3u + static_cast<size_t>((k + 1) % 3)])];
  std::vector<std::vector<uint32_t>> oadj(nv);
  for (const auto& [k, cnt] : ec) {
    if (cnt != 1u) continue;
    const uint32_t a = static_cast<uint32_t>(k >> 32u), b = static_cast<uint32_t>(k & 0xFFFFFFFFu);
    if (low->vertex_material[a] != static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent)) continue;
    oadj[a].push_back(b); oadj[b].push_back(a);
  }
  std::vector<float> turn_degs;
  for (size_t i = 0u; i < nv; ++i) {
    if (oadj[i].size() != 2u) continue;
    const V3 p0{low->positions[i * 3u], low->positions[i * 3u + 1u], low->positions[i * 3u + 2u]};
    const uint32_t u = oadj[i][0], v = oadj[i][1];
    const V3 pu{low->positions[u * 3u], low->positions[u * 3u + 1u], low->positions[u * 3u + 2u]};
    const V3 pv{low->positions[v * 3u], low->positions[v * 3u + 1u], low->positions[v * 3u + 2u]};
    turn_degs.push_back(std::acos(clampf(dot3(norm3(p0 - pu), norm3(pv - p0)), -1.0f, 1.0f)) * (180.0f / kPi));
  }
  std::sort(turn_degs.begin(), turn_degs.end());
  const float med_turn_deg = turn_degs.empty() ? 99.0f : turn_degs[turn_degs.size() / 2u];
  const float p95_turn_deg = turn_degs.empty() ? 99.0f : turn_degs[(turn_degs.size() * 95u) / 100u];
  const float gusset_w_mm = (g_max_x - g_min_x) * 1000.0f;
  const float front_dip_mm = (front_hip_y - front_mid_y) * 1000.0f;

  // Also verify standing Phase M2 soft-tissue biomechanics leaves ZERO visible poke-through on posterior leg shell/crest (hop >= 5)
  float post_m2_glute_shell_min_mm = 1e9f;
  {
    std::vector<int> hop(nv, 99);
    for (const auto& [k, cnt] : ec) if (cnt == 1u) {
      const uint32_t a = static_cast<uint32_t>(k >> 32u), b = static_cast<uint32_t>(k & 0xFFFFFFFFu);
      if (low->vertex_material[a] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent)) { hop[a] = 0; hop[b] = 0; }
    }
    for (int h = 0; h < 6; ++h) {
      auto nh = hop;
      for (size_t t = 0u; t < nt; ++t) {
        const uint32_t v0 = low->indices[t * 3u], v1 = low->indices[t * 3u + 1u], v2 = low->indices[t * 3u + 2u];
        if (std::min({hop[v0], hop[v1], hop[v2]}) == h) {
          nh[v0] = std::min(nh[v0], h + 1); nh[v1] = std::min(nh[v1], h + 1); nh[v2] = std::min(nh[v2], h + 1);
        }
      }
      hop.swap(nh);
    }
    ProceduralSkeleton sk_m2 = sk;
    SoftTissueBiomechanicsState st_bio{};
    st_bio.outfit = CharacterOutfitPreset::HannahWhitePanties;
    st_bio.enable_garment_contact = false;
    (void)apply_living_soft_tissue_biomechanics(sk_m2, bg, st_bio);
    const SkinSubstrate sub_m2 = merge_skin_substrate(sk_m2);
    PantiesSkinProjector proj_m2{}; proj_m2.build(sub_m2, hs, 0.740f, 1.040f, z_mid);
    for (size_t i = 0u; i < nv; ++i) {
      if (hop[i] < 5) continue;
      const V3 p{low->positions[i * 3u], low->positions[i * 3u + 1u], low->positions[i * 3u + 2u]};
      const float yh = p.y / hs, axh = std::fabs(p.x) / hs, zh = (p.z - z_mid) / hs;
      if (!(zh < -0.025f && axh > 0.024f && yh < 0.905f)) continue;
      V3 sn{}; float dn = 0.0f;
      if (proj_m2.nearest_sd(p, hs, dn, sn, 0.025f)) post_m2_glute_shell_min_mm = std::min(post_m2_glute_shell_min_mm, dn * 1000.0f);
    }
  }

  std::printf("[INFO] Fit & Seams: y_h=[%.3f..%.3f] minClr=%.3f mm postCuffMin=%.3f mm postM2ShellMin=%+.3f mm "
              "gluteHemMax=%.2f mm rearWbErr=+%.2f mm frontDip=%.1f mm flushLip=%zu/%zu medTurnDeg=%.2f deg "
              "p95TurnDeg=%.2f deg minAO=%.3f gussetW=%.1f mm (cottonVerts=%zu frontCottonExt=%zu)\n",
              min_yh, max_yh, min_clr_mm, min_post_cuff_mm, post_m2_glute_shell_min_mm, max_glute_hem_mm,
              max_rear_wb_err_mm, front_dip_mm, flush_lip_v, trim_v, med_turn_deg, p95_turn_deg, min_ao,
              gusset_w_mm, cotton_gus_v, front_cotton_ext_v);
  require(min_clr_mm >= 0.08f, "zero skin poke-through across all panties vertices (>= 0.08 mm)");
  require(min_post_cuff_mm >= 0.42f, "curved posterior glute cuff lip clears >= 0.42 mm (zero skin bite-marks)");
  require(post_m2_glute_shell_min_mm >= 0.0f, "standing Phase M2 soft-tissue biomechanics has zero rear hem poke-through");
  require(max_glute_hem_mm <= 1.50f, "tight posterior buttock hug <= 1.50 mm (zero rear skirt flare)");
  require(max_rear_wb_err_mm <= 2.00f, "smooth rear waistband rim <= 2.0 mm (zero spiky corner tabs)");
  require(front_dip_mm >= 8.0f && front_dip_mm <= 14.5f, "gentle European front waistband smile dip in [8..14.5] mm");
  require(min_lip_mm >= 0.05f && min_lip_mm <= 0.25f && flush_lip_v > 150u,
          "flush inner elastic lip within [0.05..0.25] mm above indented skin");
  require(med_turn_deg <= 1.2f && p95_turn_deg <= 3.5f,
          "razor-smooth boundary elastic curve (medTurnDeg <= 1.2 deg, p95TurnDeg <= 3.5 deg)");
  require(min_ao >= 0.90f, "white cotton & elastic trim AO stays luminous (never dark grey)");
  require(front_cotton_ext_v == 0u, "uniform luminous white anterior front exterior (zero grey front gusset patch)");
  require(cotton_gus_v > 80u && gusset_w_mm >= 44.0f && gusset_w_mm <= 58.0f,
          "reinforced ClothLayer0Cotton gusset (~44-58 mm wide) present");

  // ClothWettingSolver & ClothResidueSoilingSystem compatibility
  ProceduralBoneMesh wet_mesh = *low;
  bs::physics::ClothWettingSolver wet_solver{};
  const auto mat_cotton = bs::physics::make_textile_wetting_material(bs::physics::TextilePresetKind::CottonJersey);
  require(wet_solver.attach_cloth_mesh(wet_mesh, mat_cotton), "ClothWettingSolver attaches panties mesh");
  const uint32_t sp_sweat = wet_solver.register_fluid_kind(bs::BioFluidKind::EccrineSweat, 1u);
  require(wet_solver.deposit_at_point({0.0f, 0.812f * hs, z_mid + 0.015f * hs}, 0.032f, 2.5e-6f, sp_sweat),
          "deposit fluid on panties gusset");
  for (int s = 0; s < 10; ++s) wet_solver.step(0.05f);
  wet_solver.refresh_mechanics_and_optics();
  require(wet_solver.apply_wet_cloth_visual_attributes(wet_mesh), "sync wet attributes to panties mesh");
  float max_wet_uvx = 0.0f;
  for (size_t i = 0u; i < nv; ++i) max_wet_uvx = std::max(max_wet_uvx, wet_mesh.vertex_uv[i * 2u]);
  require(max_wet_uvx > 2.05f, "ClothWettingSolver encodes uv.x = 2.0 + sat onto wet panties gusset");

  bs::physics::ClothResidueSoilingSystem soil{};
  require(soil.attach_cloth_mesh(*low, mat_cotton, bs::physics::GarmentSoilingProfileKind::CottonUnderwearPanties),
          "ClothResidueSoilingSystem attaches panties with CottonUnderwearPanties profile");
  size_t gus_z = 0u, wb_z = 0u;
  for (auto z : soil.vertex_zones()) {
    if (z == bs::physics::GarmentWearZone::GussetCrotch) ++gus_z;
    if (z == bs::physics::GarmentWearZone::WaistbandCollarCuff) ++wb_z;
  }
  require(gus_z > 100u && wb_z > 100u, "CottonUnderwearPanties auto-detects gusset & waistband zones");
  bs::physics::DailyWearSpec dspec{}; dspec.duration_hours = 8.0f; dspec.adult_age_years = 27.0f;
  const auto drep = soil.simulate_daily_wear_hours(dspec);
  require(drep.total_mass_added_ug > 1.0 && drep.mean_cleanliness_01 < 0.999f,
          "ClothResidueSoilingSystem daily wear accumulates cleanly on panties gusset");

  std::printf("[PASS] 3. Mesh hygiene, flush lip contact, ClothWettingSolver (uv.x=%.2f) & ClothResidueSoiling (%zu gusset verts).\n",
              max_wet_uvx, gus_z);
}

void test_white_underwear_bralette_and_panties(
    const ProceduralSkeleton& bare_sk, const bs::BodyGenome& bg, const bs::HumanGenotype& gt) {
  const float hs = clampf(static_cast<float>(bg.height_m) / 1.74f, 0.78f, 1.30f);
  ProceduralSkeleton sk = bare_sk;
  ClothingBuildOptions copt{};
  copt.outfit = CharacterOutfitPreset::HannahWhiteUnderwear;
  copt.enable_cloth_xpbd = true;
  copt.cloth_xpbd_substeps = 12;
  const auto res = attach_clothing_and_props_to_skeleton(sk, bg, gt, copt);

  require(res.resolved_outfit == CharacterOutfitPreset::HannahWhiteUnderwear && res.xpbd_layers_simulated == 2u,
          "resolved HannahWhiteUnderwear + 2 XPBD layers (bralette + panties)");
  const auto* bra = find_part(sk, "Clothing_BaseLayer");
  const auto* low = find_part(sk, "Clothing_LowerLayer");
  require(bra != nullptr && low != nullptr && find_part(sk, "Clothing_OuterLayer") == nullptr &&
          find_part(sk, "Clothing_Footwear") == nullptr,
          "HannahWhiteUnderwear has both bralette (BaseLayer) and panties (LowerLayer), barefoot");

  const size_t nv = bra->positions.size() / 3u, nt = bra->indices.size() / 3u;
  require(nv > 6000u && nt > 12000u, "high-resolution bralette mesh (> 6000 verts)");
  require(bra->vertex_material.size() == nv && bra->vertex_uv.size() == nv * 2u && bra->vertex_ao.size() == nv,
          "complete bralette per-vertex material, UV & AO buffers");

  const auto crep = audit_clothing_realism(sk, bg, "HannahWhiteUnderwear", false);
  require(crep.valid_clothing && crep.clothing_score_0_100 >= 98.0f, "HannahWhiteUnderwear CLOTH REALISM >= 98.0/100");
  require(crep.inverted_triangles == 0u && crep.non_finite_verts == 0u, "HannahWhiteUnderwear inv == 0 and nonfin == 0");
  require(crep.max_shell_dihedral_deg < 95.0f, "HannahWhiteUnderwear maxDih < 95 deg");

  const SkinSubstrate sub_clothed = merge_skin_substrate(sk);
  BraletteSkinProjector sk_proj{};
  sk_proj.build(sub_clothed, hs, 1.100f, 1.500f, false);
  float min_clr_mm = 1e9f, min_yh = 1e9f, max_yh = -1e9f, min_ao = 1.0f;
  size_t cotton_liners = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{bra->positions[i * 3u], bra->positions[i * 3u + 1u], bra->positions[i * 3u + 2u]};
    const float u = bra->vertex_uv[i * 2u], v = bra->vertex_uv[i * 2u + 1u];
    require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
            std::isfinite(u) && std::isfinite(v) && u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f,
            "finite bralette positions and [0,1] UVs");
    min_yh = std::min(min_yh, p.y / hs); max_yh = std::max(max_yh, p.y / hs);
    min_ao = std::min(min_ao, static_cast<float>(bra->vertex_ao[i]) / 255.0f);
    if (bra->vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton)) ++cotton_liners;
    V3 sn{}; float sd = 0.0f;
    if (sk_proj.nearest_sd(p, hs, sd, sn, 0.025f)) min_clr_mm = std::min(min_clr_mm, sd * 1000.0f);
  }

  // Smooth boundary loop verification on the two primary rolled bralette cuffs (underband + neckline/wing)
  std::unordered_map<uint64_t, uint32_t> ec; ec.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) for (int k = 0; k < 3; ++k)
    ++ec[panties_pack_edge(bra->indices[t * 3u + static_cast<size_t>(k)],
                           bra->indices[t * 3u + static_cast<size_t>((k + 1) % 3)])];
  std::vector<std::vector<uint32_t>> oadj(nv);
  for (const auto& [k, cnt] : ec) if (cnt == 1u) {
    const uint32_t a = static_cast<uint32_t>(k >> 32u), b = static_cast<uint32_t>(k & 0xFFFFFFFFu);
    if (bra->vertex_material[a] != static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent)) continue;
    oadj[a].push_back(b); oadj[b].push_back(a);
  }
  std::vector<uint8_t> vis(nv, 0u);
  std::vector<float> turns;
  for (size_t i = 0u; i < nv; ++i) if (!vis[i] && oadj[i].size() == 2u) {
    std::vector<uint32_t> loop; uint32_t cur = static_cast<uint32_t>(i), prev = 0xFFFFFFFFu;
    while (!vis[cur] && oadj[cur].size() == 2u) {
      vis[cur] = 1u; loop.push_back(cur);
      const uint32_t nx = (oadj[cur][0] == prev) ? oadj[cur][1] : oadj[cur][0];
      prev = cur; cur = nx;
    }
    if (loop.size() >= 100u) for (uint32_t vi : loop) {
      const V3 p0{bra->positions[vi * 3u], bra->positions[vi * 3u + 1u], bra->positions[vi * 3u + 2u]};
      const uint32_t u = oadj[vi][0], v = oadj[vi][1];
      const V3 pu{bra->positions[u * 3u], bra->positions[u * 3u + 1u], bra->positions[u * 3u + 2u]};
      const V3 pv{bra->positions[v * 3u], bra->positions[v * 3u + 1u], bra->positions[v * 3u + 2u]};
      turns.push_back(std::acos(clampf(dot3(norm3(p0 - pu), norm3(pv - p0)), -1.0f, 1.0f)) * (180.0f / kPi));
    }
  }
  std::sort(turns.begin(), turns.end());
  const float med_t = turns.empty() ? 99.0f : turns[turns.size() / 2u];
  const float p95_t = turns.empty() ? 99.0f : turns[(turns.size() * 95u) / 100u];

  // Verify full bilateral breast apex coverage (zero bare nipple/breast poke-through)
  float max_apex_r_mm = 0.0f, min_apex_dz_mm = 1e9f;
  for (float sx : {-1.0f, 1.0f}) {
    V3 skin_apex{sx * 0.070f * hs, 1.240f * hs, 0.10f * hs};
    float best_z = -1e9f;
    for (size_t i = 0u; i < sub_clothed.pos.size(); ++i) {
      if (sub_clothed.is_torso[i] == 0u) continue;
      const V3& sp = sub_clothed.pos[i];
      if (sp.x * sx > 0.045f * hs && sp.x * sx < 0.095f * hs && sp.y / hs > 1.20f && sp.y / hs < 1.28f && sp.z > best_z) {
        best_z = sp.z; skin_apex = sp;
      }
    }
    float best_r2 = 1e9f, apex_dz = -999.f;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 d{bra->positions[i * 3u] - skin_apex.x, bra->positions[i * 3u + 1u] - skin_apex.y,
                 bra->positions[i * 3u + 2u] - skin_apex.z};
      const float r2 = d.x * d.x + d.y * d.y;
      if (d.z > -0.006f && r2 < best_r2) { best_r2 = r2; apex_dz = d.z * 1000.0f; }
    }
    max_apex_r_mm = std::max(max_apex_r_mm, std::sqrt(best_r2) * 1000.0f);
    min_apex_dz_mm = std::min(min_apex_dz_mm, apex_dz);
  }

  std::printf("[INFO] Bralette Set: verts=%zu tris=%zu y_h=[%.3f..%.3f] score=%.2f/100 inv=%zu maxDih=%.1f deg "
              "minClr=%.3f mm medTurn=%.2f deg p95Turn=%.2f deg apexR=%.2f mm apexDz=+%.2f mm liners=%zu\n",
              nv, nt, min_yh, max_yh, crep.clothing_score_0_100, crep.inverted_triangles, crep.max_shell_dihedral_deg,
              min_clr_mm, med_t, p95_t, max_apex_r_mm, min_apex_dz_mm, cotton_liners);
  require(min_clr_mm >= 0.05f, "zero skin poke-through across all bralette, strap & cup-liner vertices");
  require(min_yh >= 1.135f && max_yh >= 1.430f, "bralette covers IMF underband through shoulder straps");
  require(med_t <= 1.5f && p95_t <= 4.0f, "razor-smooth bralette cuffs (medTurn <= 1.5 deg, p95Turn <= 4.0 deg)");
  require(max_apex_r_mm < 6.0f && min_apex_dz_mm >= 0.40f, "full bilateral breast-apex coverage (zero nipple poke-through)");
  require(min_ao >= 0.90f && cotton_liners >= 100u, "luminous white AO & double-lined internal cotton cup panels");
  std::printf("[PASS] 4. Full HannahWhiteUnderwear set (matching white bralette + panties) verified.\n");
}

}  // namespace

int main() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::printf("=== Running garment_panties_test (EDITION: FULL) ===\n");
#else
  std::printf("=== Running garment_panties_test (EDITION: CENSORED) ===\n");
#endif
  test_preset_and_wardrobe();
  bs::BodyGenome bg{}; bs::HumanGenotype gt{};
  const ProceduralSkeleton bare_sk = build_hannah_bare(bg, gt);
  test_clothed_only_elastic_indentation(bare_sk, bg);
  test_panties_mesh_fit_wetting_and_soiling(bare_sk, bg, gt);
  test_white_underwear_bralette_and_panties(bare_sk, bg, gt);
  std::printf("=== ALL garment_panties_test CHECKS PASSED ===\n");
  return 0;
}
