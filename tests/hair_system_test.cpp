// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <tuple>

#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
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
  std::printf("=== Body Simulator Stage 3 (v112): Physical Hair, Eyebrows, Eyelashes & Beards ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (!has_ssm) {
    bs::anatomy::FaceAtlas::register_search_dir_from_file(ssm_path);
  }
  const bs::anatomy::FaceAtlas* fa = bs::anatomy::FaceAtlas::global();
  expect(fa != nullptr && fa->is_loaded(), "BFAC0001 face atlas must load cleanly for Stage 3 hair");
  if (!fa || !fa->is_loaded()) return 1;

  // 1. Validate all 13 curated hairstyle slugs and character defaults
  const char* slugs[] = {
      "auto", "waves", "lukas", "artjom", "kemal", "marek", "anna",
      "timur", "hannah", "doc", "jonas", "maxim", "nico", "leon",
      "katja", "olaf", "sabine", "hannes", "malik", "jens",
  };
  for (const char* sl : slugs) {
    bs::anatomy::HairStylePreset st{};
    expect(bs::anatomy::parse_hairstyle_preset(sl, st), "Hairstyle preset slug must parse");
  }
  for (size_t i = 0; i < bs::kCharacterGenotypePresetCount; ++i) {
    const auto cp = static_cast<bs::CharacterGenotypePreset>(i);
    const auto gt = bs::make_character_genotype_preset(cp);
    const auto hu = bs::anatomy::evaluate_hair_shader_uniforms(gt);
    expect(std::isfinite(hu.hair_color[0]) && hu.hair_color[0] > 0.0f && hu.hair_color[0] <= 1.0f,
           "Evaluated Marschner hair RGB uniform must be finite and in (0..1]");
  }

  // 2. Build 4 iconic Baunatal characters covering ponytail, silver-streaked low bun, bearded male & mature silver male!
  auto build_char_hair = [&](bs::CharacterGenotypePreset preset, bool morph_mode = false) {
    const auto gt = bs::make_character_genotype_preset(preset);
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
    bs::anatomy::FaceHeadBuildOptions fhopt{};
    (void)bs::anatomy::attach_face_head_to_skeleton(sk, bg, gt, fhopt);

    bs::anatomy::HairBuildOptions hopt{};
    hopt.preserve_morph_topology = morph_mode;
    const auto hrep = bs::anatomy::attach_hair_to_skeleton(sk, bg, gt, hopt);
    const auto haud = bs::anatomy::audit_hair_anatomy(sk);
    return std::tuple{std::move(sk), hrep, haud};
  };

  const auto [sk_hannah, rep_h, aud_h] = build_char_hair(bs::CharacterGenotypePreset::HannahMoeller);
  const auto [sk_anna,   rep_a, aud_a] = build_char_hair(bs::CharacterGenotypePreset::AnnaHartmann);
  const auto [sk_kemal,  rep_k, aud_k] = build_char_hair(bs::CharacterGenotypePreset::KemalKeller);
  const auto [sk_doc,    rep_d, aud_d] = build_char_hair(bs::CharacterGenotypePreset::HeinrichEngelhardt);
  const auto [sk_maxim,  rep_m, aud_m] = build_char_hair(bs::CharacterGenotypePreset::MaximWalter);
  (void)sk_hannah; (void)sk_anna; (void)sk_kemal; (void)sk_doc; (void)sk_maxim; (void)rep_m;

  std::printf("[hair Hannah 22F] valid=%d layers=%zu scalp=%zu brow=%zu lash=%zu beard=%zu gray=%zu tris=%zu pen=%zu\n",
              static_cast<int>(aud_h.valid), rep_h.layers_built, rep_h.scalp_strands, rep_h.eyebrow_strands,
              rep_h.eyelash_strands, rep_h.beard_strands, rep_h.gray_strands, rep_h.total_triangles_added,
              aud_h.skull_penetrating_verts);
  std::printf("[hair Anna   58F] valid=%d layers=%zu scalp=%zu gray=%zu | [Kemal 23M] beard=%zu | [Doc 64M] beard=%zu gray=%zu\n",
              static_cast<int>(aud_a.valid), rep_a.layers_built, rep_a.scalp_strands, rep_a.gray_strands,
              rep_k.beard_strands, rep_d.beard_strands, rep_d.gray_strands);

  expect(aud_h.valid && aud_a.valid && aud_k.valid && aud_d.valid && aud_m.valid,
         "All 5 Stage 3 Baunatal character hair audits must pass cleanly");
  // Verify Akiem Technik (S2) hairstyles: HighMessyBun (Katja), clean-shaven BaldShaved (Olaf), SideBraid (Sabine)!
  const auto [sk_katja, rep_kat, aud_kat] = build_char_hair(bs::CharacterGenotypePreset::KatjaLindemann);
  const auto [sk_olaf,  rep_ola, aud_ola] = build_char_hair(bs::CharacterGenotypePreset::OlafKramer);
  const auto [sk_sabi,  rep_sab, aud_sab] = build_char_hair(bs::CharacterGenotypePreset::SabineSova2);
  (void)sk_katja; (void)sk_olaf; (void)sk_sabi;
  expect(aud_kat.valid && rep_kat.scalp_strands > 2000u && rep_kat.beard_strands == 0u,
         "Katja HighMessyBun must emit rich bun & framing strands with zero beard");
  expect(aud_ola.valid && rep_ola.scalp_strands == 0u && rep_ola.eyebrow_strands > 100u,
         "Olaf BaldShaved must omit scalp strands cleanly while preserving eyebrows & lashes");
  expect(aud_sab.valid && rep_sab.scalp_strands > 2000u && rep_sab.beard_strands == 0u,
         "Sabine SideBraid must emit 3-strand copper plait cleanly with zero beard");
  // Verify Outer Zone & Epochs (1910 / 1810) representative hairstyles (bob, receding silver fringe, Regency waves)!
  const auto [sk_inga,  rep_ing, aud_ing] = build_char_hair(bs::CharacterGenotypePreset::IngaRichter);
  const auto [sk_khb,   rep_khb, aud_khb] = build_char_hair(bs::CharacterGenotypePreset::KarlHeinzBrenner);
  const auto [sk_fried, rep_fri, aud_fri] = build_char_hair(bs::CharacterGenotypePreset::FriedrichVonLichtenberg);
  (void)sk_inga; (void)sk_khb; (void)sk_fried;
  expect(aud_ing.valid && rep_ing.scalp_strands > 1000u && rep_ing.beard_strands == 0u,
         "Inga BlondeBob must pass audit cleanly with zero beard");
  expect(aud_khb.valid && rep_khb.gray_strands > 100u && rep_khb.beard_strands > 300u,
         "Karl-Heinz Brenner (67M) must synthesize silver-gray receding fringe and beard stubble");
  expect(aud_fri.valid && rep_fri.scalp_strands > 1000u && rep_fri.beard_strands == 0u,
         "Friedrich von Lichtenberg (46M, 1810) must synthesize clean-shaven Regency waves");
  expect(rep_h.beard_strands == 0u && rep_a.beard_strands == 0u,
         "Adult female presets must have zero beard strands");
  expect(rep_k.beard_strands > 800u && rep_d.beard_strands > 600u,
         "Kemal Keller and Dr. Engelhardt must synthesize dense trimmed beards");
  expect(rep_a.gray_strands > 50u && rep_d.gray_strands > rep_a.gray_strands,
         "IRF4 + age graying must generate silver-grey strands on Anna (58y) and predominantly silver on Doc (64y)");
  expect(rep_h.eyebrow_strands > 200u && rep_h.eyelash_strands > 80u,
         "Eyebrow and eyelash strand layers must populate cleanly");

  // 3. Verify exact 1:1 morph=1 topology invariance when `preserve_morph_topology = true` (WebGL2 export!)
  const auto [sk_mf, rep_mf, aud_mf] = build_char_hair(bs::CharacterGenotypePreset::CanonicalFemale23, true);
  const auto [sk_mm, rep_mm, aud_mm] = build_char_hair(bs::CharacterGenotypePreset::LukasWeber, true);
  (void)rep_mf; (void)rep_mm;
  expect(aud_mf.valid && aud_mm.valid, "Morph-invariant WebGL2 hair layers must pass audit");
  const auto* hs_f = find_part(sk_mf, "Hair_Scalp");
  const auto* hs_m = find_part(sk_mm, "Hair_Scalp");
  const auto* hb_f = find_part(sk_mf, "Hair_Eyebrows");
  const auto* hb_m = find_part(sk_mm, "Hair_Eyebrows");
  expect(hs_f && hs_m && hb_f && hb_m, "Morph-invariant Hair_Scalp and Hair_Eyebrows must exist");
  if (hs_f && hs_m && hb_f && hb_m) {
    expect(hs_f->positions.size() == hs_m->positions.size() && hs_f->indices.size() == hs_m->indices.size(),
           "Hair_Scalp must preserve exact 1:1 vertex/index topology in morph-invariant export mode");
    expect(hb_f->positions.size() == hb_m->positions.size() && hb_f->indices.size() == hb_m->indices.size(),
           "Hair_Eyebrows must preserve exact 1:1 vertex/index topology in morph-invariant export mode");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 3 (v112) Physical Hair, Eyebrow, Eyelash & Beard checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
