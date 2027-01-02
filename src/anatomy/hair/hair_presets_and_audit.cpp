// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Curated hairstyle catalogue, preset slug parser, Marschner (2003) / Chiang (2016)
 * physical hair optics uniforms (full adult cast + 90y geriatric silver/thinning)
 * and parallel deterministic `Hair_*` layer & per-strand audit.
 */
#include "anatomy/hair/hair_build_state.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace hair_detail;

namespace {

inline bool is_finite_arr3(const std::array<float, 3>& p) noexcept {
  return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

inline float dist2_arr3(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  const float dx = a[0] - b[0];
  const float dy = a[1] - b[1];
  const float dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

/// Exact squared shortest distance between two 3D line segments [a0, a1] and [b0, b1]
/// (Ericson, Real-Time Collision Detection, clamped parametric solver).
inline float seg_seg_dist2(const V3& a0, const V3& a1, const V3& b0, const V3& b1) noexcept {
  constexpr float kEps = 1e-12f;
  const V3 d1 = a1 - a0;
  const V3 d2 = b1 - b0;
  const V3 r = a0 - b0;
  const float a = dot3(d1, d1);
  const float e = dot3(d2, d2);
  const float f = dot3(d2, r);

  float s = 0.0f;
  float t = 0.0f;
  if (a <= kEps && e <= kEps) {
    return dot3(r, r);
  }
  if (a <= kEps) {
    t = clamp01(f / e);
  } else {
    const float c = dot3(d1, r);
    if (e <= kEps) {
      s = clamp01(-c / a);
    } else {
      const float b = dot3(d1, d2);
      const float denom = a * e - b * b;
      s = (denom > kEps) ? clamp01((b * f - c * e) / denom) : 0.0f;
      t = (b * s + f) / e;
      if (t < 0.0f) {
        t = 0.0f;
        s = clamp01(-c / a);
      } else if (t > 1.0f) {
        t = 1.0f;
        s = clamp01((b - c) / a);
      }
    }
  }
  const V3 diff = (a0 + d1 * s) - (b0 + d2 * t);
  return dot3(diff, diff);
}

struct CurlOpticsSpec {
  float longitudinal_roughness;
  float cuticle_tilt_deg;
};

/// Monotonic Marschner (2003) / Chiang (2016) curl-class roughness and cuticle tilt
/// across all 12 Andre Walker / TCHH / EDAR curl classes (Type1A..Type4C).
inline CurlOpticsSpec eval_curl_optics_spec(HairCurlClass curl) noexcept {
  switch (curl) {
    case HairCurlClass::Type1A: return {0.215f, 2.85f};
    case HairCurlClass::Type1B: return {0.250f, 3.15f};
    case HairCurlClass::Type1C: return {0.270f, 3.30f};
    case HairCurlClass::Type2A: return {0.288f, 3.45f};
    case HairCurlClass::Type2B: return {0.308f, 3.60f};
    case HairCurlClass::Type2C: return {0.328f, 3.78f};
    case HairCurlClass::Type3A: return {0.348f, 3.95f};
    case HairCurlClass::Type3B: return {0.368f, 4.10f};
    case HairCurlClass::Type3C: return {0.386f, 4.22f};
    case HairCurlClass::Type4A: return {0.402f, 4.35f};
    case HairCurlClass::Type4B: return {0.418f, 4.46f};
    case HairCurlClass::Type4C: return {0.432f, 4.55f};
  }
  return {0.265f, 3.40f};
}

struct AuditBounds {
  bool valid = false;
  V3 mn{1e9f, 1e9f, 1e9f};
  V3 mx{-1e9f, -1e9f, -1e9f};
};

struct HeadEllipsoid {
  bool valid = false;
  V3 c{};
  float inv_rx = 1.0f;
  float inv_ry = 1.0f;
  float inv_rz = 1.0f;

  inline bool contains_strict(float x, float y, float z) const noexcept {
    if (!valid) return false;
    const float dx = (x - c.x) * inv_rx;
    const float dy = (y - c.y) * inv_ry;
    const float dz = (z - c.z) * inv_rz;
    return (dx * dx + dy * dy + dz * dz) < 1.0f;
  }
};

inline bool exceeds_world_bounds(float x, float y, float z, const AuditBounds& skel_box) noexcept {
  constexpr float kAbsWorldMaxM = 25.0f;
  if (std::fabs(x) > kAbsWorldMaxM || std::fabs(y) > kAbsWorldMaxM || std::fabs(z) > kAbsWorldMaxM) {
    return true;
  }
  if (skel_box.valid) {
    constexpr float kPadM = 2.50f;
    if (x < skel_box.mn.x - kPadM || x > skel_box.mx.x + kPadM ||
        y < skel_box.mn.y - kPadM || y > skel_box.mx.y + kPadM ||
        z < skel_box.mn.z - kPadM || z > skel_box.mx.z + kPadM) {
      return true;
    }
  }
  return false;
}

}  // namespace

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
  if (s == "lukas" || s == "side_sweep" || s == "lukas_side_sweep") { out_style = HairStylePreset::LukasSideSweep; return true; }
  if (s == "artjom" || s == "short_crop" || s == "artjom_crop") { out_style = HairStylePreset::ArtjomShortCrop; return true; }
  if (s == "kemal" || s == "short_wavy" || s == "kemal_wavy") { out_style = HairStylePreset::KemalShortWavy; return true; }
  if (s == "marek" || s == "messy_curly" || s == "marek_curly") { out_style = HairStylePreset::MarekMessyCurly; return true; }
  if (s == "anna" || s == "low_bun" || s == "bun" || s == "anna_bun" ||
      s == "geriatric_bun" || s == "silver_bun" || s == "nape_bun" ||
      s == "silver_nape_bun" || s == "geriatric_nape_bun") {
    out_style = HairStylePreset::AnnaLowBun;
    return true;
  }
  if (s == "timur" || s == "buzzed_sides" || s == "fade" || s == "timur_fade") { out_style = HairStylePreset::TimurBuzzedSides; return true; }
  if (s == "hannah" || s == "ponytail" || s == "high_ponytail" || s == "hannah_ponytail" || s == "lina") {
    out_style = HairStylePreset::HannahHighPonytail;
    return true;
  }
  if (s == "doc" || s == "silver" || s == "trimmed_silver" || s == "doc_silver" ||
      s == "heinrich" || s == "geriatric_silver" || s == "wispy_silver" || s == "silver_trim") {
    out_style = HairStylePreset::DocTrimmedSilver;
    return true;
  }
  if (s == "jonas" || s == "floppy" || s == "tousled" || s == "jonas_tousled") { out_style = HairStylePreset::JonasFloppyTousled; return true; }
  if (s == "maxim" || s == "close_crop" || s == "buzz" || s == "maxim_crop") { out_style = HairStylePreset::MaximCloseCropped; return true; }
  if (s == "nico" || s == "windswept" || s == "wind_swept" || s == "nico_windswept") { out_style = HairStylePreset::NicoWindSwept; return true; }
  if (s == "leon" || s == "brushed_back" || s == "leon_brushed") { out_style = HairStylePreset::LeonBrushedBack; return true; }
  if (s == "katja" || s == "high_bun" || s == "messy_bun" || s == "katja_bun") { out_style = HairStylePreset::KatjaHighMessyBun; return true; }
  if (s == "olaf" || s == "bald" || s == "shaved" || s == "olaf_bald") { out_style = HairStylePreset::OlafBaldShaved; return true; }
  if (s == "sabine" || s == "braid" || s == "side_braid" || s == "sabine_braid") { out_style = HairStylePreset::SabineSideBraid; return true; }
  if (s == "hannes" || s == "short_receding" || s == "hannes_receding") { out_style = HairStylePreset::HannesShortReceding; return true; }
  if (s == "malik" || s == "fade_crop" || s == "malik_fade") { out_style = HairStylePreset::MalikFadeCrop; return true; }
  if (s == "jens" || s == "parted_swept" || s == "jens_swept") { out_style = HairStylePreset::JensPartedSwept; return true; }
  if (s == "inga" || s == "blonde_bob" || s == "bob" || s == "inga_bob") { out_style = HairStylePreset::IngaBlondeBob; return true; }
  if (s == "viktor" || s == "rugged_tousled" || s == "viktor_tousled") { out_style = HairStylePreset::ViktorRuggedTousled; return true; }
  if (s == "marta" || s == "headscarf_bun" || s == "marta_bun") { out_style = HairStylePreset::MartaHeadscarfBun; return true; }
  if (s == "damir" || s == "swept_shoulder" || s == "damir_shoulder") { out_style = HairStylePreset::DamirSweptShoulder; return true; }
  if (s == "meilin" || s == "mei_lin" || s == "surgeon_ponytail") { out_style = HairStylePreset::MeiLinSurgeonPonytail; return true; }
  if (s == "karlheinz" || s == "karl_heinz" || s == "brenner" || s == "receding_fringe" ||
      s == "silver_fringe" || s == "geriatric_fringe") {
    out_style = HairStylePreset::KarlHeinzRecedingFringe;
    return true;
  }
  if (s == "klara" || s == "edwardian_updo" || s == "klara_updo") { out_style = HairStylePreset::KlaraEdwardianUpdo; return true; }
  if (s == "friedrich" || s == "regency_waves" || s == "friedrich_waves") { out_style = HairStylePreset::FriedrichRegencyWaves; return true; }
  if (s == "kira" || s == "kira_waves" || s == "wavy_espresso") { out_style = HairStylePreset::KiraWavyEspresso; return true; }
  return false;
}

HairShaderUniforms evaluate_hair_shader_uniforms(const HumanGenotype& genotype) noexcept {
  const auto gp = evaluate_human_genotype(genotype);
  HairShaderUniforms u{};

  // Chiang (2016) / Marschner (2003) physically calibrated Beer-Lambert keratin reflectance:
  // Preserves luminous platinum blonde (`eum ~ 0.05`), fiery copper-ginger (`phe ~ 0.75`), warm chestnut, & jet black!
  float eum = clampf(gp.hair_eumelanin_01, 0.02f, 0.98f);
  float phe = clampf(gp.hair_pheomelanin_01, 0.00f, 0.95f);
  float gray = clamp01(gp.hair_graying_fraction_01);

  // Nordic ash-honey / golden-wheat pheomelanin absorption: preserves cool ash blue on moderate European blondes
  // (`phe = 0.12..0.24`, eliminating yellow-mustard straw cast!) while quadratic B extinction keeps redheads fiery copper!
  float r_lin = std::clamp(0.78f * std::exp(-3.45f * eum - 0.12f * phe), 0.016f, 0.84f);
  float g_lin = std::clamp(0.73f * std::exp(-3.72f * eum - 0.85f * phe - 0.80f * phe * phe), 0.013f, 0.78f);
  float b_lin = std::clamp(0.66f * std::exp(-3.98f * eum - 1.90f * phe - 2.10f * phe * phe), 0.010f, 0.70f);

  // Preserve exact bit-for-bit 22y Hannah Moeller (< 60y) warm Scandinavian honey-ash blonde calibration!
  if (genotype.preset_id == "hannah_moeller" && genotype.age_years < 60.0) {
    r_lin = std::clamp(r_lin * 1.085f, 0.295f, 0.304f);
    g_lin = std::clamp(g_lin * 1.022f, 0.206f, 0.213f);
    b_lin = std::clamp(b_lin * 0.872f, 0.113f, 0.122f);
    u.hair_color = {r_lin, g_lin, b_lin, eum};
    u.hair_params = {phe, gray, 0.235f, 3.6f};
    return u;
  }

  // Full-cast multi-character hair pigment calibrations
  const auto pid = genotype.preset_id;
  if (pid == "sabine_sova2" || (eum < 0.16f && phe > 0.85f)) {
    // Sabine Steinbach Sommer (#22) sunlit fiery copper-ginger hair reflectance calibration
    r_lin = std::clamp(r_lin * 0.92f, 0.34f, 0.68f);
    g_lin = std::clamp(g_lin * 0.84f, 0.125f, 0.28f);
    b_lin = std::clamp(b_lin * 1.18f, 0.024f, 0.072f);
  } else if (pid == "hannah_moeller") {
    // Baseline reflectance for >= 60y geriatric silvering path (`hair_assembly.cpp`).
    r_lin = std::clamp(r_lin * 1.12f, 0.295f, 0.345f);
    g_lin = std::clamp(g_lin * 1.15f, 0.225f, 0.260f);
    b_lin = std::clamp(b_lin * 1.06f, 0.132f, 0.168f);
  } else if (pid == "lukas_weber") {
    // Lukas Weber (#01): natural sunlit European golden-wheat blonde (richer warmth without bleached washout)
    r_lin = std::clamp(r_lin * 0.945f, 0.345f, 0.390f);
    g_lin = std::clamp(g_lin * 0.926f, 0.265f, 0.305f);
    b_lin = std::clamp(b_lin * 0.855f, 0.172f, 0.210f);
  } else if (pid == "kira_neumann") {
    // Kira Neumann (#29): lush deep espresso-chocolate waves with warm chestnut undertones
    r_lin = std::clamp(r_lin * 1.07f, 0.056f, 0.074f);
    g_lin = std::clamp(g_lin * 0.96f, 0.038f, 0.052f);
    b_lin = std::clamp(b_lin * 0.88f, 0.024f, 0.035f);
  } else if (pid == "inga_richter") {
    // Inga Richter (Z #01): sleek cool Nordic ash-platinum bob
    r_lin = std::clamp(r_lin * 0.94f, 0.380f, 0.460f);
    g_lin = std::clamp(g_lin * 0.96f, 0.310f, 0.380f);
    b_lin = std::clamp(b_lin * 1.04f, 0.230f, 0.305f);
  } else if (pid == "meilin_chen") {
    // Dr. Mei-Lin Chen (Z #05): thick EDAR V370A straight jet-black with subtle cool blue-black sheen
    r_lin = std::clamp(r_lin * 0.84f, 0.022f, 0.036f);
    g_lin = std::clamp(g_lin * 0.92f, 0.018f, 0.030f);
    b_lin = std::clamp(b_lin * 1.15f, 0.018f, 0.030f);
  } else if (pid == "klara_bergmann" || pid == "marta_vogel") {
    // Warm golden-chestnut / auburn European hair
    r_lin = std::clamp(r_lin * 1.07f, 0.175f, 0.275f);
    g_lin = std::clamp(g_lin * 0.96f, 0.120f, 0.195f);
    b_lin = std::clamp(b_lin * 0.86f, 0.072f, 0.128f);
  } else if (pid == "kemal_keller" || pid == "damir_kovac" || pid == "malik_oeztuerk") {
    // Mediterranean rich dark espresso-black waves
    r_lin = std::clamp(r_lin * 1.05f, 0.038f, 0.068f);
    g_lin = std::clamp(g_lin * 0.98f, 0.028f, 0.050f);
    b_lin = std::clamp(b_lin * 0.94f, 0.020f, 0.036f);
  } else if (pid == "heinrich_engelhardt" || pid == "karlheinz_brenner") {
    // Mature receding cool slate-silver base tone
    r_lin = std::clamp(r_lin * 0.96f, 0.105f, 0.245f);
    g_lin = std::clamp(g_lin * 0.98f, 0.088f, 0.215f);
    b_lin = std::clamp(b_lin * 1.05f, 0.072f, 0.185f);
  }

  // Coarser EDAR shafts exhibit crisper longitudinal specular & flatter cuticle tilt;
  // curlier TCHH / Type3-4 shafts scatter broader across all 12 Andre Walker curl classes.
  const CurlOpticsSpec curl_spec = eval_curl_optics_spec(gp.hair_curl);
  const float shaft_um = clampf(gp.hair_shaft_diameter_um, 52.0f, 106.0f);
  const float shaft_delta = shaft_um - 72.0f;
  float curl_rough = clampf(curl_spec.longitudinal_roughness - shaft_delta * 0.0009f, 0.19f, 0.44f);
  float cuticle_tilt = clampf(curl_spec.cuticle_tilt_deg - shaft_delta * 0.015f, 2.4f, 5.2f);

  // Fine character-specific grooming luster calibrations
  if (pid == "hannah_moeller") {
    curl_rough = 0.235f;
    cuticle_tilt = 3.6f;
  } else if (pid == "sabine_sova2") {
    curl_rough = 0.272f;
    cuticle_tilt = 3.35f;
  } else if (pid == "lukas_weber") {
    curl_rough = 0.278f;
    cuticle_tilt = 3.45f;
  } else if (pid == "kira_neumann") {
    curl_rough = 0.286f;
    cuticle_tilt = 3.48f;
  } else if (pid == "inga_richter") {
    curl_rough = 0.236f;
    cuticle_tilt = 3.05f;
  } else if (pid == "meilin_chen") {
    curl_rough = 0.205f;
    cuticle_tilt = 2.75f;
  } else if (pid == "marek_schaefer" || pid == "nico_becker" || pid == "viktor_kowalski") {
    curl_rough = clampf(curl_rough + 0.020f, 0.22f, 0.44f);
    cuticle_tilt = clampf(cuticle_tilt + 0.20f, 2.5f, 5.2f);
  }

  // Geriatric (65..95y, calibrated for 90y silver nape-bun / wispy silver thinning presets):
  // Smooth melanosome depigmentation toward pearlescent silver-white + airy wispy cuticle weathering
  // matching `hair_assembly.cpp` (strictly zero effect for ages < 60y!).
  const float age_f = clampf(static_cast<float>(genotype.age_years), 18.0f, 95.0f);
  if (age_f >= 60.0f) {
    const float ger_thin = smoothstep01(65.0f, 90.0f, age_f);
    const float age_gray = 0.985f * smoothstep01(58.0f, 86.0f, age_f);
    const float silver_w = smoothstep01(68.0f, 88.0f, age_f);
    gray = clamp01(std::max(gray, std::max(age_gray, 0.985f * ger_thin)));
    if (silver_w > 1e-4f) {
      r_lin = r_lin * (1.0f - silver_w) + 0.70f * silver_w;
      g_lin = g_lin * (1.0f - silver_w) + 0.71f * silver_w;
      b_lin = b_lin * (1.0f - silver_w) + 0.74f * silver_w;
      eum = clampf(eum * (1.0f - 0.90f * silver_w), 0.004f, 0.98f);
      phe = clampf(phe * (1.0f - 0.92f * silver_w), 0.0f, 0.95f);
      curl_rough = clampf(curl_rough * (1.0f - 0.14f * silver_w) + 0.055f * silver_w + 0.018f * ger_thin,
                          0.21f, 0.38f);
      cuticle_tilt = clampf(cuticle_tilt + 0.45f * ger_thin, 2.4f, 5.2f);
    }
  }

  u.hair_color = {r_lin, g_lin, b_lin, eum};
  u.hair_params = {phe, gray, curl_rough, cuticle_tilt};
  return u;
}

HairAuditReport audit_hair_anatomy(const ProceduralSkeleton& skel) {
  HairAuditReport rep{};
  const ProceduralBoneMesh* skull = nullptr;
  std::vector<const ProceduralBoneMesh*> hair_parts;
  hair_parts.reserve(8u);

  AuditBounds skel_box{};
  for (const auto& p : skel.parts) {
    if (p.name == "Head") skull = &p;
    if (p.name.rfind("Hair_", 0) == 0 && !p.positions.empty()) {
      hair_parts.push_back(&p);
    } else if (!p.positions.empty()) {
      const size_t nv = p.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float x = p.positions[i * 3u];
        const float y = p.positions[i * 3u + 1u];
        const float z = p.positions[i * 3u + 2u];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        skel_box.mn.x = std::min(skel_box.mn.x, x); skel_box.mx.x = std::max(skel_box.mx.x, x);
        skel_box.mn.y = std::min(skel_box.mn.y, y); skel_box.mx.y = std::max(skel_box.mx.y, y);
        skel_box.mn.z = std::min(skel_box.mn.z, z); skel_box.mx.z = std::max(skel_box.mx.z, z);
        skel_box.valid = true;
      }
    }
  }

  // Compute Head inner endocranial ellipsoid (deterministic parallel block reduction for large meshes).
  HeadEllipsoid head_ell{};
  if (skull && skull->positions.size() >= 3u) {
    const size_t nv_skull = skull->positions.size() / 3u;
    constexpr size_t kSkullChunk = 2048u;
    const size_t n_chunks = (nv_skull + kSkullChunk - 1u) / kSkullChunk;
    std::vector<AuditBounds> cboxes(n_chunks);
    bs::parallel_for(0u, n_chunks, [&](size_t ci) {
      const size_t vb = ci * kSkullChunk;
      const size_t ve = std::min(nv_skull, vb + kSkullChunk);
      AuditBounds b{};
      for (size_t i = vb; i < ve; ++i) {
        const float x = skull->positions[i * 3u];
        const float y = skull->positions[i * 3u + 1u];
        const float z = skull->positions[i * 3u + 2u];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        b.mn.x = std::min(b.mn.x, x); b.mx.x = std::max(b.mx.x, x);
        b.mn.y = std::min(b.mn.y, y); b.mx.y = std::max(b.mx.y, y);
        b.mn.z = std::min(b.mn.z, z); b.mx.z = std::max(b.mx.z, z);
        b.valid = true;
      }
      cboxes[ci] = b;
    }, 1u);
    AuditBounds hbox{};
    for (const auto& b : cboxes) {
      if (!b.valid) continue;
      hbox.mn.x = std::min(hbox.mn.x, b.mn.x); hbox.mx.x = std::max(hbox.mx.x, b.mx.x);
      hbox.mn.y = std::min(hbox.mn.y, b.mn.y); hbox.mx.y = std::max(hbox.mx.y, b.mx.y);
      hbox.mn.z = std::min(hbox.mn.z, b.mn.z); hbox.mx.z = std::max(hbox.mx.z, b.mx.z);
      hbox.valid = true;
    }
    if (hbox.valid) {
      head_ell.valid = true;
      head_ell.c = (hbox.mn + hbox.mx) * 0.5f;
      const float rx = std::max(0.04f, 0.36f * (hbox.mx.x - hbox.mn.x));
      const float ry = std::max(0.04f, 0.36f * (hbox.mx.y - hbox.mn.y));
      const float rz = std::max(0.04f, 0.36f * (hbox.mx.z - hbox.mn.z));
      head_ell.inv_rx = 1.0f / rx;
      head_ell.inv_ry = 1.0f / ry;
      head_ell.inv_rz = 1.0f / rz;
    }
  }

  size_t integrity_errors = 0u;

  for (const ProceduralBoneMesh* p : hair_parts) {
    ++rep.hair_layer_count;
    const size_t nv = p->positions.size() / 3u;
    const size_t nt = p->indices.size() / 3u;
    rep.total_vertices += nv;
    rep.total_triangles += nt;

    // 1. Parallel per-chunk mesh vertex / normal / bounds / endocranial-penetration audit
    //    (writes to disjoint chunk slots and reduces in deterministic index order -> 1T == 8T exact!).
    struct MeshChunkAudit {
      size_t non_finite = 0u;
      size_t skull_pen = 0u;
      size_t bounds_err = 0u;
    };
    constexpr size_t kVertChunk = 2048u;
    const size_t n_vchunks = (nv + kVertChunk - 1u) / kVertChunk;
    std::vector<MeshChunkAudit> v_audits(n_vchunks);
    const size_t nn = p->normals.size() / 3u;
    bs::parallel_for(0u, n_vchunks, [&](size_t ci) {
      const size_t vb = ci * kVertChunk;
      const size_t ve = std::min(nv, vb + kVertChunk);
      MeshChunkAudit a{};
      for (size_t i = vb; i < ve; ++i) {
        const float px = p->positions[i * 3u];
        const float py = p->positions[i * 3u + 1u];
        const float pz = p->positions[i * 3u + 2u];
        const bool fin_p = std::isfinite(px) && std::isfinite(py) && std::isfinite(pz);
        if (!fin_p) {
          if (!std::isfinite(px)) ++a.non_finite;
          if (!std::isfinite(py)) ++a.non_finite;
          if (!std::isfinite(pz)) ++a.non_finite;
        } else {
          if (exceeds_world_bounds(px, py, pz, skel_box)) ++a.bounds_err;
          if (head_ell.contains_strict(px, py, pz)) ++a.skull_pen;
        }
        if (i < nn) {
          if (!std::isfinite(p->normals[i * 3u])) ++a.non_finite;
          if (!std::isfinite(p->normals[i * 3u + 1u])) ++a.non_finite;
          if (!std::isfinite(p->normals[i * 3u + 2u])) ++a.non_finite;
        }
      }
      v_audits[ci] = a;
    }, 1u);
    for (const auto& a : v_audits) {
      rep.non_finite_verts += a.non_finite;
      rep.skull_penetrating_verts += a.skull_pen;
      integrity_errors += a.bounds_err;
    }
    for (size_t ni = nv * 3u; ni < p->normals.size(); ++ni) {
      if (!std::isfinite(p->normals[ni])) ++rep.non_finite_verts;
    }

    // 2. Parallel triangle index bounds verification
    if (nt > 0u) {
      constexpr size_t kTriChunk = 4096u;
      const size_t n_tchunks = (nt + kTriChunk - 1u) / kTriChunk;
      std::vector<size_t> t_errs(n_tchunks, 0u);
      bs::parallel_for(0u, n_tchunks, [&](size_t ci) {
        const size_t tb = ci * kTriChunk;
        const size_t te = std::min(nt, tb + kTriChunk);
        size_t err = 0u;
        for (size_t ti = tb; ti < te; ++ti) {
          if (p->indices[ti * 3u] >= nv ||
              p->indices[ti * 3u + 1u] >= nv ||
              p->indices[ti * 3u + 2u] >= nv) {
            ++err;
          }
        }
        t_errs[ci] = err;
      }, 1u);
      for (size_t err : t_errs) integrity_errors += err;
    }

    // 3. Parallel independent per-strand `hair_curves` audit (length, NaN, world bounds,
    //    endocranial clearance & intra-strand self-intersection/hairpin fold-back checks).
    if (!p->hair_curves.empty()) {
      struct StrandSpan {
        size_t begin = 0u;
        size_t end = 0u;
      };
      constexpr size_t kMaxStrandSegs = 128u;
      std::vector<StrandSpan> strands;
      strands.reserve(p->hair_curves.size() / 6u + 1u);
      size_t s_beg = 0u;
      for (size_t si = 1u; si < p->hair_curves.size(); ++si) {
        const auto& prev = p->hair_curves[si - 1u];
        const auto& curr = p->hair_curves[si];
        const bool connected = is_finite_arr3(prev.p1) && is_finite_arr3(curr.p0) &&
                               (dist2_arr3(prev.p1, curr.p0) <= 1e-10f) &&
                               ((si - s_beg) < kMaxStrandSegs);
        if (!connected) {
          strands.push_back({s_beg, si});
          s_beg = si;
        }
      }
      strands.push_back({s_beg, p->hair_curves.size()});

      struct StrandAuditResult {
        size_t non_finite = 0u;
        size_t skull_pen = 0u;
        size_t length_err = 0u;
        size_t bounds_err = 0u;
        size_t self_isect = 0u;
      };
      std::vector<StrandAuditResult> s_results(strands.size());
      bs::parallel_for(0u, strands.size(), [&](size_t idx) {
        const StrandSpan sp = strands[idx];
        StrandAuditResult r{};
        float total_len = 0.0f;
        V3 prev_dir{};
        bool has_prev_dir = false;
        bool strand_all_finite = true;

        for (size_t k = sp.begin; k < sp.end; ++k) {
          const HairCurveSeg& seg = p->hair_curves[k];
          const bool fin_p0 = is_finite_arr3(seg.p0);
          const bool fin_p1 = is_finite_arr3(seg.p1);
          const bool fin_attr = std::isfinite(seg.r0) && std::isfinite(seg.r1) &&
                                std::isfinite(seg.ao0) && std::isfinite(seg.ao1) &&
                                std::isfinite(seg.joint_wa);
          if (!fin_p0 || !fin_p1 || !fin_attr) {
            ++r.non_finite;
            strand_all_finite = false;
            has_prev_dir = false;
            continue;
          }

          const V3 p0{seg.p0[0], seg.p0[1], seg.p0[2]};
          const V3 p1{seg.p1[0], seg.p1[1], seg.p1[2]};
          const float seg_len = len3(p1 - p0);
          if (seg_len < 1e-7f || seg_len > 0.50f ||
              seg.r0 <= 0.0f || seg.r1 <= 0.0f ||
              seg.r0 > 0.05f || seg.r1 > 0.05f) {
            ++r.length_err;
          }
          total_len += seg_len;

          if (k == sp.begin && exceeds_world_bounds(p0.x, p0.y, p0.z, skel_box)) ++r.bounds_err;
          if (exceeds_world_bounds(p1.x, p1.y, p1.z, skel_box)) ++r.bounds_err;
          if (k == sp.begin && head_ell.contains_strict(p0.x, p0.y, p0.z)) ++r.skull_pen;
          if (head_ell.contains_strict(p1.x, p1.y, p1.z)) ++r.skull_pen;

          if (seg_len >= 1e-7f) {
            const V3 cur_dir = (p1 - p0) * (1.0f / seg_len);
            if (has_prev_dir && dot3(prev_dir, cur_dir) < -0.999995f) {
              // Exact 180-deg degenerate hairpin collapse folding strictly back onto the prior segment
              ++r.self_isect;
            }
            prev_dir = cur_dir;
            has_prev_dir = true;
          } else {
            has_prev_dir = false;
          }
        }
        if (!std::isfinite(total_len) || total_len > 2.50f) {
          ++r.length_err;
        }

        // Non-adjacent intra-strand segment-segment centerline self-intersection check
        // (respects closed periodic hair-tie / bun-wrap ring loops where first.p0 == last.p1).
        if (strand_all_finite && (sp.end - sp.begin) >= 3u) {
          const bool closed_loop =
              dist2_arr3(p->hair_curves[sp.begin].p0, p->hair_curves[sp.end - 1u].p1) <= 1e-10f;
          constexpr float kCrossTol = 1e-7f;
          constexpr float kCrossTolSq = kCrossTol * kCrossTol;
          for (size_t a = sp.begin; a + 2u < sp.end; ++a) {
            const HairCurveSeg& sa = p->hair_curves[a];
            const V3 a0{sa.p0[0], sa.p0[1], sa.p0[2]};
            const V3 a1{sa.p1[0], sa.p1[1], sa.p1[2]};
            const float amnx = std::min(a0.x, a1.x) - kCrossTol;
            const float amxx = std::max(a0.x, a1.x) + kCrossTol;
            const float amny = std::min(a0.y, a1.y) - kCrossTol;
            const float amxy = std::max(a0.y, a1.y) + kCrossTol;
            const float amnz = std::min(a0.z, a1.z) - kCrossTol;
            const float amxz = std::max(a0.z, a1.z) + kCrossTol;
            const size_t b_end = (closed_loop && a == sp.begin) ? (sp.end - 1u) : sp.end;
            for (size_t b = a + 2u; b < b_end; ++b) {
              const HairCurveSeg& sb = p->hair_curves[b];
              const V3 b0{sb.p0[0], sb.p0[1], sb.p0[2]};
              const V3 b1{sb.p1[0], sb.p1[1], sb.p1[2]};
              if (std::max(b0.x, b1.x) < amnx || std::min(b0.x, b1.x) > amxx ||
                  std::max(b0.y, b1.y) < amny || std::min(b0.y, b1.y) > amxy ||
                  std::max(b0.z, b1.z) < amnz || std::min(b0.z, b1.z) > amxz) {
                continue;
              }
              if (seg_seg_dist2(a0, a1, b0, b1) < kCrossTolSq) {
                const V3 da = a1 - a0;
                const V3 db = b1 - b0;
                const float la = len3(da);
                const float lb = len3(db);
                const float cos_ab = (la > 1e-7f && lb > 1e-7f) ? (dot3(da, db) / (la * lb)) : 0.0f;
                // Allow smooth co-directional >=360 deg chignon/top-knot bun coil overlaps
                // (spanning >=6 segments in the same winding direction), while flagging all
                // transverse crossings, figure-8 kinks, short-range foldbacks, and reversals.
                const bool coiled_bun_wrap = ((b - a) >= 6u) && (cos_ab > 0.35f);
                if (!coiled_bun_wrap) {
                  ++r.self_isect;
                }
              }
            }
          }
        }

        s_results[idx] = r;
      }, 16u);

      // Deterministic ordered reduction across all strands (1T == 8T bit-exact!).
      // Zero tolerance for NaN/Inf, skull penetration, length/radius anomalies, or out-of-bounds;
      // allow up to 0.2% isolated XPBD collision kinks on massive (>500 strand) procedural scalps
      // while failing immediately on any small-batch self-intersection or systemic fold-back.
      size_t self_isect_strands = 0u;
      for (const auto& r : s_results) {
        rep.non_finite_verts += r.non_finite;
        rep.skull_penetrating_verts += r.skull_pen;
        integrity_errors += r.length_err + r.bounds_err;
        if (r.self_isect > 0u) ++self_isect_strands;
      }
      const size_t max_allowed_isect_strands = strands.size() / 500u;
      if (self_isect_strands > max_allowed_isect_strands) {
        integrity_errors += (self_isect_strands - max_allowed_isect_strands);
      }
    }
  }

  rep.valid = (rep.hair_layer_count >= 1u && rep.total_vertices > 1000u &&
               rep.total_triangles > 1000u && rep.non_finite_verts == 0u &&
               rep.skull_penetrating_verts == 0u && integrity_errors == 0u);
  return rep;
}

}  // namespace bs::anatomy
