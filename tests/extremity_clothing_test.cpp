// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <tuple>

#include "anatomy/clothing_props_system.h"
#include "anatomy/extremity_atlas.h"
#include "anatomy/extremity_system.h"
#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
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
  std::printf("=== Body Simulator Stage 4 (v113): Fleshy Hands/Feet + 20 Nails & Layered Baunatal Clothing/Props ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (!has_ssm) {
    bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);
    bs::anatomy::ExtremityAtlas::register_search_dir_from_file(ssm_path);
  }
  const bs::anatomy::ExtremityAtlas* ea = bs::anatomy::ExtremityAtlas::global();
  expect(ea != nullptr && ea->is_loaded(), "BEXT0001 extremity atlas must load cleanly for Stage 4A hands/feet");
  if (!ea || !ea->is_loaded()) return 1;

  // 1. Validate all 12 curated Baunatal outfit slugs & shader uniforms
  const char* slugs[] = {
      "auto", "none", "lukas", "artjom", "kemal", "marek", "anna",
      "timur", "hannah", "doc", "jonas", "maxim", "nico", "leon",
  };
  for (const char* sl : slugs) {
    bs::anatomy::CharacterOutfitPreset op{};
    expect(bs::anatomy::parse_outfit_preset(sl, op), "Outfit preset slug must parse cleanly");
  }

  // 2. Build 4 diverse Baunatal characters end-to-end (Skin + Face + Hands/Feet + Clothing + Signature Props!)
  auto build_dressed = [&](bs::CharacterGenotypePreset preset, bool morph_ext_only = false) {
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
    eopt.preserve_morph_topology = morph_ext_only;
    const auto erep = bs::anatomy::attach_extremities_to_skeleton(sk, bg, eopt);
    const auto eaud = bs::anatomy::audit_extremity_anatomy(sk);

    bs::anatomy::ClothingAuditReport caud{};
    bs::anatomy::ClothingBuildResult crep{};
    if (!morph_ext_only) {
      bs::anatomy::ClothingBuildOptions copt{};
      copt.has_live_face_landmarks = frep.used_face_atlas;
      copt.live_face_landmarks = frep.live_landmarks;
      crep = bs::anatomy::attach_clothing_and_props_to_skeleton(sk, bg, gt, copt);
      caud = bs::anatomy::audit_clothing_and_props(sk);
    }
    return std::tuple{std::move(sk), erep, eaud, crep, caud};
  };

  const auto [sk_h, er_h, ea_h, cr_h, ca_h] = build_dressed(bs::CharacterGenotypePreset::HannahMoeller);
  const auto [sk_d, er_d, ea_d, cr_d, ca_d] = build_dressed(bs::CharacterGenotypePreset::HeinrichEngelhardt);
  const auto [sk_t, er_t, ea_t, cr_t, ca_t] = build_dressed(bs::CharacterGenotypePreset::TimurEckhardt);
  const auto [sk_l, er_l, ea_l, cr_l, ca_l] = build_dressed(bs::CharacterGenotypePreset::LeonDietrich);
  (void)sk_h; (void)sk_d; (void)sk_t; (void)sk_l; (void)er_d; (void)er_t; (void)er_l;

  std::printf("[ext Hannah 22F] valid=%d handsV=%zu feetV=%zu nails=%zu | [cloth] valid=%d layers=%zu tris=%zu props=%zu\n",
              static_cast<int>(ea_h.valid), ea_h.hand_vertices, ea_h.foot_vertices, ea_h.nail_vertices,
              static_cast<int>(ca_h.valid), ca_h.clothing_layer_count, ca_h.total_triangles, cr_h.prop_primitives);
  std::printf("[cloth Doc 64M] layers=%zu tris=%zu props=%zu | [Timur 20M] props=%zu | [Leon 23M] props=%zu\n",
              ca_d.clothing_layer_count, ca_d.total_triangles, cr_d.prop_primitives,
              cr_t.prop_primitives, cr_l.prop_primitives);

  expect(ea_h.valid && ea_d.valid && ea_t.valid && ea_l.valid,
         "All 4 Stage 4A hand/foot + 20 keratin nail audits must pass cleanly");
  expect(er_h.nail_vertices >= 600u, "Stage 4A hands+feet must tag all 20 biological keratin nail plates");
  expect(ca_h.valid && ca_d.valid && ca_t.valid && ca_l.valid,
         "All 4 Stage 4B layered Baunatal clothing + footwear + props audits must pass cleanly");
  expect(ca_h.has_props && ca_d.has_props && ca_t.has_props && ca_l.has_props,
         "Signature 3D props (stethoscope, tortoiseshell glasses, radio rig, fingerless gloves) must be emitted");

  // 2B. Verify all 6 Akiem Technik (S2) adult character outfits & signature props!
  for (bs::CharacterGenotypePreset s2p : {
           bs::CharacterGenotypePreset::KatjaLindemann,
           bs::CharacterGenotypePreset::HannesVogt,
           bs::CharacterGenotypePreset::MalikOeztuerk,
           bs::CharacterGenotypePreset::OlafKramer,
           bs::CharacterGenotypePreset::SabineSova2,
           bs::CharacterGenotypePreset::JensSova1}) {
    const auto [sk_s2, er_s2, ea_s2, cr_s2, ca_s2] = build_dressed(s2p);
    (void)sk_s2; (void)er_s2;
    expect(ea_s2.valid && ca_s2.valid && ca_s2.has_props && cr_s2.prop_primitives >= 5u,
           "Every Akiem Technik (S2) adult character must pass extremity, clothing & signature props audit");
  }
  // 2C. Verify all 8 Outer Zone, Kassel & Epoch (1910 / 1810) adult character outfits & signature props!
  for (bs::CharacterGenotypePreset ozp : {
           bs::CharacterGenotypePreset::IngaRichter,
           bs::CharacterGenotypePreset::ViktorKowalski,
           bs::CharacterGenotypePreset::MartaVogel,
           bs::CharacterGenotypePreset::DamirKovac,
           bs::CharacterGenotypePreset::MeiLinChen,
           bs::CharacterGenotypePreset::KarlHeinzBrenner,
           bs::CharacterGenotypePreset::KlaraBergmann,
           bs::CharacterGenotypePreset::FriedrichVonLichtenberg}) {
    const auto [sk_oz, er_oz, ea_oz, cr_oz, ca_oz] = build_dressed(ozp);
    (void)sk_oz; (void)er_oz;
    expect(ea_oz.valid && ca_oz.valid && ca_oz.has_props && cr_oz.prop_primitives >= 3u,
           "Every Outer Zone & Epoch (1910/1810) adult character must pass extremity, clothing & signature props audit");
  }

  // 3. Verify exact 1:1 morph=1, rig=1 topology invariance on Stage 4A Skin_Hands & Skin_Feet for WebGL2 export!
  const auto [sk_mf, er_mf, ea_mf, cr_mf, ca_mf] = build_dressed(bs::CharacterGenotypePreset::CanonicalFemale23, true);
  const auto [sk_mm, er_mm, ea_mm, cr_mm, ca_mm] = build_dressed(bs::CharacterGenotypePreset::LukasWeber, true);
  (void)er_mf; (void)er_mm; (void)cr_mf; (void)cr_mm; (void)ca_mf; (void)ca_mm;
  expect(ea_mf.valid && ea_mm.valid, "Morph-invariant WebGL2 Skin_Hands & Skin_Feet must pass audit");
  const auto* sh_f = find_part(sk_mf, "Skin_Hands");
  const auto* sh_m = find_part(sk_mm, "Skin_Hands");
  const auto* sf_f = find_part(sk_mf, "Skin_Feet");
  const auto* sf_m = find_part(sk_mm, "Skin_Feet");
  expect(sh_f && sh_m && sf_f && sf_m, "Morph-invariant Skin_Hands & Skin_Feet must exist");
  if (sh_f && sh_m && sf_f && sf_m) {
    expect(sh_f->positions.size() == sh_m->positions.size() && sh_f->indices.size() == sh_m->indices.size(),
           "Skin_Hands must preserve exact 1:1 morph=1 vertex/index topology");
    expect(sf_f->positions.size() == sf_m->positions.size() && sf_f->indices.size() == sf_m->indices.size(),
           "Skin_Feet must preserve exact 1:1 morph=1 vertex/index topology");
  }

  // 4. Verify Stage 4.25 Geriatric SOTA 2.0 (90F) hands/feet morph=1 invariance & active senescent sculpt!
  {
    auto gt90 = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
    gt90.age_years = 90.0;
    bs::BodyGenome bg90{};
    bs::apply_genotype_to_body_genome(bg90, gt90);
    bg90.age_years = 90.0;
    const auto dim90 = bs::anatomy::derive_dimorphism_profile(bg90);
    auto sk90 = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg90, dim90, true, 0.0f)
                        : bs::anatomy::build_isolated_bone(bg90, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
    bs::anatomy::SkinBuildOptions skopt90{};
    skopt90.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk90, bg90, gt90, skopt90);
    bs::anatomy::ExtremityBuildOptions eopt90{};
    eopt90.preserve_morph_topology = true;
    (void)bs::anatomy::attach_extremities_to_skeleton(sk90, bg90, eopt90);
    const auto ea90 = bs::anatomy::audit_extremity_anatomy(sk90);
    const auto* sh90 = find_part(sk90, "Skin_Hands");
    const auto* sf90 = find_part(sk90, "Skin_Feet");
    expect(ea90.valid && sh90 != nullptr && sf90 != nullptr, "90F geriatric extremities must pass audit cleanly");
    if (sh_f && sh90 && sf_f && sf90) {
      expect(sh_f->positions.size() == sh90->positions.size() && sf_f->positions.size() == sf90->positions.size(),
             "90F geriatric Skin_Hands & Skin_Feet must preserve exact morph=1 vertex topology");
      float max_foot_diff = 0.0f;
      for (size_t k = 0; k < sf_f->positions.size(); ++k) {
        max_foot_diff = std::max(max_foot_diff, std::fabs(sf90->positions[k] - sf_f->positions[k]));
      }
      expect(max_foot_diff > 0.0015f, "90F geriatric feet must exhibit measurable hallux valgus/tendon/onychauxis morph");
    }
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 4 (v113) Fleshy Hands/Feet + 20 Nails & Baunatal Clothing/Props checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
