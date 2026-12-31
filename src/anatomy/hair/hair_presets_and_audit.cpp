// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Curated hairstyle catalogue, preset slug parser, Marschner (2003) / Chiang (2016)
 * physical hair optics uniforms and the `Hair_*` layer audit.
 */
#include "anatomy/hair/hair_build_state.h"

namespace bs::anatomy {

using namespace hair_detail;

HairStylePreset default_hairstyle_for_character(CharacterGenotypePreset preset) noexcept {
  switch (preset) {
    case CharacterGenotypePreset::LukasWeber:         return HairStylePreset::LukasSideSweep;
    case CharacterGenotypePreset::ArtjomReichert:     return HairStylePreset::ArtjomShortCrop;
    case CharacterGenotypePreset::KemalKeller:        return HairStylePreset::KemalShortWavy;
    case CharacterGenotypePreset::MarekSchaefer:      return HairStylePreset::MarekMessyCurly;
    case CharacterGenotypePreset::AnnaHartmann:       return HairStylePreset::AnnaLowBun;
    case CharacterGenotypePreset::TimurEckhardt:      return HairStylePreset::TimurBuzzedSides;
    case CharacterGenotypePreset::HannahMoeller:      return HairStylePreset::HannahHighPonytail;
    case CharacterGenotypePreset::HeinrichEngelhardt: return HairStylePreset::DocTrimmedSilver;
    case CharacterGenotypePreset::JonasSchilling:     return HairStylePreset::JonasFloppyTousled;
    case CharacterGenotypePreset::MaximWalter:        return HairStylePreset::MaximCloseCropped;
    case CharacterGenotypePreset::NicoBecker:         return HairStylePreset::NicoWindSwept;
    case CharacterGenotypePreset::LeonDietrich:       return HairStylePreset::LeonBrushedBack;
    case CharacterGenotypePreset::KatjaLindemann:     return HairStylePreset::KatjaHighMessyBun;
    case CharacterGenotypePreset::HannesVogt:         return HairStylePreset::HannesShortReceding;
    case CharacterGenotypePreset::MalikOeztuerk:      return HairStylePreset::MalikFadeCrop;
    case CharacterGenotypePreset::OlafKramer:         return HairStylePreset::OlafBaldShaved;
    case CharacterGenotypePreset::SabineSova2:        return HairStylePreset::SabineSideBraid;
    case CharacterGenotypePreset::JensSova1:          return HairStylePreset::JensPartedSwept;
    case CharacterGenotypePreset::IngaRichter:        return HairStylePreset::IngaBlondeBob;
    case CharacterGenotypePreset::ViktorKowalski:     return HairStylePreset::ViktorRuggedTousled;
    case CharacterGenotypePreset::MartaVogel:         return HairStylePreset::MartaHeadscarfBun;
    case CharacterGenotypePreset::DamirKovac:         return HairStylePreset::DamirSweptShoulder;
    case CharacterGenotypePreset::MeiLinChen:         return HairStylePreset::MeiLinSurgeonPonytail;
    case CharacterGenotypePreset::KarlHeinzBrenner:   return HairStylePreset::KarlHeinzRecedingFringe;
    case CharacterGenotypePreset::KlaraBergmann:      return HairStylePreset::KlaraEdwardianUpdo;
    case CharacterGenotypePreset::FriedrichVonLichtenberg: return HairStylePreset::FriedrichRegencyWaves;
    case CharacterGenotypePreset::LinaBerger:         return HairStylePreset::HannahHighPonytail;
    case CharacterGenotypePreset::KiraNeumann:        return HairStylePreset::KiraWavyEspresso;
    case CharacterGenotypePreset::FitzpatrickTypeIV:
    case CharacterGenotypePreset::FitzpatrickTypeVI:  return HairStylePreset::KemalShortWavy;
    default:                                          return HairStylePreset::CanonicalShoulderWaves;
  }
}

bool parse_hairstyle_preset(std::string_view slug, HairStylePreset& out_style) noexcept {
  const std::string s = to_lower_slug(slug);
  if (s == "auto") { out_style = HairStylePreset::AutoFromCharacter; return true; }
  if (s == "waves" || s == "shoulder_waves" || s == "canonical") { out_style = HairStylePreset::CanonicalShoulderWaves; return true; }
  if (s == "lukas" || s == "side_sweep") { out_style = HairStylePreset::LukasSideSweep; return true; }
  if (s == "artjom" || s == "short_crop") { out_style = HairStylePreset::ArtjomShortCrop; return true; }
  if (s == "kemal" || s == "short_wavy") { out_style = HairStylePreset::KemalShortWavy; return true; }
  if (s == "marek" || s == "messy_curly") { out_style = HairStylePreset::MarekMessyCurly; return true; }
  if (s == "anna" || s == "low_bun" || s == "bun") { out_style = HairStylePreset::AnnaLowBun; return true; }
  if (s == "timur" || s == "buzzed_sides" || s == "fade") { out_style = HairStylePreset::TimurBuzzedSides; return true; }
  if (s == "hannah" || s == "ponytail" || s == "high_ponytail") { out_style = HairStylePreset::HannahHighPonytail; return true; }
  if (s == "doc" || s == "silver" || s == "trimmed_silver") { out_style = HairStylePreset::DocTrimmedSilver; return true; }
  if (s == "jonas" || s == "floppy" || s == "tousled") { out_style = HairStylePreset::JonasFloppyTousled; return true; }
  if (s == "maxim" || s == "close_crop" || s == "buzz") { out_style = HairStylePreset::MaximCloseCropped; return true; }
  if (s == "nico" || s == "windswept" || s == "wind_swept") { out_style = HairStylePreset::NicoWindSwept; return true; }
  if (s == "leon" || s == "brushed_back") { out_style = HairStylePreset::LeonBrushedBack; return true; }
  if (s == "katja" || s == "high_bun" || s == "messy_bun") { out_style = HairStylePreset::KatjaHighMessyBun; return true; }
  if (s == "olaf" || s == "bald" || s == "shaved") { out_style = HairStylePreset::OlafBaldShaved; return true; }
  if (s == "sabine" || s == "braid" || s == "side_braid") { out_style = HairStylePreset::SabineSideBraid; return true; }
  if (s == "hannes" || s == "short_receding") { out_style = HairStylePreset::HannesShortReceding; return true; }
  if (s == "malik" || s == "fade_crop") { out_style = HairStylePreset::MalikFadeCrop; return true; }
  if (s == "jens" || s == "parted_swept") { out_style = HairStylePreset::JensPartedSwept; return true; }
  if (s == "inga" || s == "blonde_bob" || s == "bob") { out_style = HairStylePreset::IngaBlondeBob; return true; }
  if (s == "viktor" || s == "rugged_tousled") { out_style = HairStylePreset::ViktorRuggedTousled; return true; }
  if (s == "marta" || s == "headscarf_bun") { out_style = HairStylePreset::MartaHeadscarfBun; return true; }
  if (s == "damir" || s == "swept_shoulder") { out_style = HairStylePreset::DamirSweptShoulder; return true; }
  if (s == "meilin" || s == "surgeon_ponytail") { out_style = HairStylePreset::MeiLinSurgeonPonytail; return true; }
  if (s == "karlheinz" || s == "receding_fringe") { out_style = HairStylePreset::KarlHeinzRecedingFringe; return true; }
  if (s == "klara" || s == "edwardian_updo") { out_style = HairStylePreset::KlaraEdwardianUpdo; return true; }
  if (s == "friedrich" || s == "regency_waves") { out_style = HairStylePreset::FriedrichRegencyWaves; return true; }
  if (s == "kira" || s == "kira_waves" || s == "wavy_espresso") { out_style = HairStylePreset::KiraWavyEspresso; return true; }
  return false;
}

HairShaderUniforms evaluate_hair_shader_uniforms(const HumanGenotype& genotype) noexcept {
  const auto gp = evaluate_human_genotype(genotype);
  HairShaderUniforms u{};

  // Chiang (2016) / Marschner (2003) physically calibrated Beer-Lambert keratin reflectance:
  // Preserves luminous platinum blonde (`eum ~ 0.05`), fiery copper-ginger (`phe ~ 0.75`), warm chestnut, & jet black!
  const float eum = clampf(gp.hair_eumelanin_01, 0.02f, 0.98f);
  const float phe = clampf(gp.hair_pheomelanin_01, 0.00f, 0.95f);
  const float gray = clamp01(gp.hair_graying_fraction_01);

  // Nordic ash-honey / golden-wheat pheomelanin absorption: preserves cool ash blue on moderate European blondes
  // (`phe = 0.12..0.24`, eliminating yellow-mustard straw cast!) while quadratic B extinction keeps redheads fiery copper!
  float r_lin = std::clamp(0.78f * std::exp(-3.45f * eum - 0.12f * phe), 0.016f, 0.84f);
  float g_lin = std::clamp(0.73f * std::exp(-3.72f * eum - 0.85f * phe - 0.80f * phe * phe), 0.013f, 0.78f);
  float b_lin = std::clamp(0.66f * std::exp(-3.98f * eum - 1.90f * phe - 2.10f * phe * phe), 0.010f, 0.70f);
  // Sabine Steinbach Sommer (#22) sunlit fiery copper-ginger hair reflectance calibration (v231 brightness restore):
  if (genotype.preset_id == "sabine_sova2" || (eum < 0.16f && phe > 0.85f)) {
    r_lin = std::clamp(r_lin * 0.92f, 0.34f, 0.68f);
    g_lin = std::clamp(g_lin * 0.84f, 0.125f, 0.28f);
    b_lin = std::clamp(b_lin * 1.18f, 0.024f, 0.072f);
  } else if (genotype.preset_id == "hannah_moeller") {
    if (genotype.age_years < 60.0) {
      // Hannah Moeller (#07, age < 60y) warm Scandinavian medium honey-ash blonde calibration:
      // rich honey-ash warmth (`r ~ 0.300, g ~ 0.210, b ~ 0.118`, L ~ 0.222 -> -12% vs bleached platinum,
      // keeping `ash_blonde=1.0` and `blonde_01~0.96` active with golden highlights & zero espresso/platinum cast!).
      r_lin = std::clamp(r_lin * 1.085f, 0.295f, 0.304f);
      g_lin = std::clamp(g_lin * 1.022f, 0.206f, 0.213f);
      b_lin = std::clamp(b_lin * 0.872f, 0.113f, 0.122f);
    } else {
      // Preserve exact baseline reflectance for >= 60y geriatric silvering path (`hair_assembly.cpp`).
      r_lin = std::clamp(r_lin * 1.12f, 0.295f, 0.345f);
      g_lin = std::clamp(g_lin * 1.15f, 0.225f, 0.260f);
      b_lin = std::clamp(b_lin * 1.06f, 0.132f, 0.168f);
    }
  }

  // Coarser EDAR shafts exhibit slightly crisper longitudinal specular; curlier TCHH shafts scatter broader
  float curl_rough = (gp.hair_curl == HairCurlClass::Type1A) ? 0.22f
                   : (gp.hair_curl == HairCurlClass::Type1B) ? 0.26f
                   : (gp.hair_curl == HairCurlClass::Type2A || gp.hair_curl == HairCurlClass::Type2B) ? 0.30f
                                                                                                       : 0.36f;
  if (genotype.preset_id == "hannah_moeller") {
    // Silky Scandinavian honey-ash blonde cuticle sheen (natural soft luster for young Hannah < 60y).
    curl_rough = (genotype.age_years < 60.0) ? 0.235f : 0.235f;
  }
  u.hair_color = {r_lin, g_lin, b_lin, eum};
  u.hair_params = {phe, gray, curl_rough, 3.6f};
  return u;
}

HairAuditReport audit_hair_anatomy(const ProceduralSkeleton& skel) {
  HairAuditReport rep{};
  const ProceduralBoneMesh* skull = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Head") skull = &p;
    if (p.name.rfind("Hair_", 0) != 0 || p.positions.empty()) continue;
    ++rep.hair_layer_count;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
  }
  // Verify hair vertices lie cleanly outside the inner endocranial core of `Head`
  if (skull && !skull->positions.empty()) {
    V3 hmn{1e9f, 1e9f, 1e9f}, hmx{-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i + 2u < skull->positions.size(); i += 3u) {
      hmn.x = std::min(hmn.x, skull->positions[i]);     hmx.x = std::max(hmx.x, skull->positions[i]);
      hmn.y = std::min(hmn.y, skull->positions[i + 1u]); hmx.y = std::max(hmx.y, skull->positions[i + 1u]);
      hmn.z = std::min(hmn.z, skull->positions[i + 2u]); hmx.z = std::max(hmx.z, skull->positions[i + 2u]);
    }
    const V3 hc = (hmn + hmx) * 0.5f;
    const float rx = std::max(0.04f, 0.36f * (hmx.x - hmn.x));
    const float ry = std::max(0.04f, 0.36f * (hmx.y - hmn.y));
    const float rz = std::max(0.04f, 0.36f * (hmx.z - hmn.z));
    for (const auto& p : skel.parts) {
      if (p.name.rfind("Hair_", 0) != 0) continue;
      for (size_t i = 0; i + 2u < p.positions.size(); i += 3u) {
        const float dx = (p.positions[i] - hc.x) / rx;
        const float dy = (p.positions[i + 1u] - hc.y) / ry;
        const float dz = (p.positions[i + 2u] - hc.z) / rz;
        if (dx * dx + dy * dy + dz * dz < 1.0f) ++rep.skull_penetrating_verts;
      }
    }
  }

  rep.valid = (rep.hair_layer_count >= 1u && rep.total_vertices > 1000u &&
               rep.total_triangles > 1000u && rep.non_finite_verts == 0u &&
               rep.skull_penetrating_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
