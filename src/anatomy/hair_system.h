// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 3 (v112) Parametric Physical Hair, Eyebrow, Eyelash & Beard Strand Synthesizer
 * (`bs_anatomy`, C++26, strictly adults 18-95y).
 *
 * Generates 4 pickable, follicle-anchored 3D tapered strand-prism meshes directly from the live
 * morphed & FACS-deformed `Skin_HeadFace` surface and `BFAC0001` follicle emitter masks
 * (`scalp`, `brow`, `lash`, `beard`), encoding exact 3D strand tangents in `vertex_fiber_oct`
 * for Marschner (2003) / Chiang (2016) dual-lobe R/TT/TRT physical hair shading:
 *   1. `Hair_Scalp`       — Scalp follicular under-base + 1,000+ layered 3D curved clumps & wisps
 *                           with head-surface non-penetration projection, TCHH/EDAR curl & shaft
 *                           diameter coupling, IRF4 single-strand silver-grey (`HairStrandGray`),
 *                           and 13 curated adult hairstyles (all 12 Baunatal characters + baseline).
 *   2. `Hair_Eyebrows`    — Bilateral directional superciliary strands moving 1:1 with FACS AU1/2/4,
 *                           respecting healed eyebrow scars (e.g. #10 Maxim Walter's left brow scar).
 *   3. `Hair_Eyelashes`   — Upper & lower palpebral curved lash rows clearing Gullstrand corneas
 *                           and following independent L/R blink & AU6/7 lid closure.
 *   4. `Hair_FacialBeard` — Adult male androgenic stubble, short beard & mustache moving 1:1 with
 *                           FACS AU26 jaw rotation & AU12 smile (cleanly omitted on females / shaven).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physics/hair_xpbd_solver.h"

namespace bs::anatomy {

/// Curated adult hairstyle catalog covering all 12 Baunatal characters (ages 20-64) + baseline.
enum class HairStylePreset : uint8_t {
  AutoFromCharacter = 0u,
  CanonicalShoulderWaves = 1u,  // Baseline adult female: soft parted shoulder-length waves
  LukasSideSweep = 2u,          // #01 Lukas Weber: medium wheat-blonde side-swept hair
  ArtjomShortCrop = 3u,         // #02 Artjom Reichert: short practical dark-blonde machinist crop
  KemalShortWavy = 4u,          // #03 Kemal Keller: thick short wavy black hair
  MarekMessyCurly = 5u,         // #04 Marek Schaefer: tousled dark-blonde/brown curly locks
  AnnaLowBun = 6u,              // #05 Anna Hartmann: loose low nape bun w/ silver-grey streaks
  TimurBuzzedSides = 7u,        // #06 Timur Eckhardt: straight coarse short top, buzzed sides
  HannahHighPonytail = 8u,      // #07 Hannah Moeller: tight practical golden-blonde high ponytail
  DocTrimmedSilver = 9u,        // #08 Dr. Engelhardt: mature receding neatly combed silver-white
  JonasFloppyTousled = 10u,     // #09 Jonas Schilling: soft floppy tousled light-blonde hair
  MaximCloseCropped = 11u,      // #10 Maxim Walter: short sun-bleached ash-blonde close crop
  NicoWindSwept = 12u,          // #11 Nico Becker: wild wind-swept dark-chestnut layered locks
  LeonBrushedBack = 13u,        // #12 Leon Dietrich: short neatly brushed-back ash-brown hair
  KatjaHighMessyBun = 14u,      // S2 #01 Katja Lindemann: high messy top-knot bun + wispy framing strands
  OlafBaldShaved = 15u,         // S2 #04 Olaf Kramer: clean-shaven bald scalp (Norwood VII / zero scalp strands)
  SabineSideBraid = 16u,        // S2 #05 Sabine: long 3-strand copper braid draped over right shoulder
  HannesShortReceding = 17u,    // S2 #02 Hannes Vogt: mature 44M receding salt-and-pepper close crop
  MalikFadeCrop = 18u,          // S2 #03 Malik Oeztuerk: thick short dark top w/ clean high fade sides
  JensPartedSwept = 19u,        // S2 #06 Jens: neat parted wavy light-brown lookout cut
  // 8 Outer Zone, Kassel & Epoch (1910 / 1810) Hairstyles
  IngaBlondeBob = 20u,          // Z #01 Inga Richter: sleek chin-length side-parted ash-blonde bob
  ViktorRuggedTousled = 21u,    // Z #02 Viktor Kowalski: rugged short tousled graying brown hair
  MartaHeadscarfBun = 22u,      // Z #03 Marta Vogel: pulled-back outdoor low bun tucked under cloth headscarf
  DamirSweptShoulder = 23u,     // Z #04 Damir Kovac: shoulder-length swept-back dark Balkan hair
  MeiLinSurgeonPonytail = 24u,  // Z #05 Dr. Mei-Lin Chen: sleek straight black surgical ponytail
  KarlHeinzRecedingFringe = 25u,// Z #06 Karl-Heinz Brenner: mature 67M deeply receding silver-gray fringe
  KlaraEdwardianUpdo = 26u,     // Z #07 Klara Bergmann [1910]: Edwardian Gibson-girl crown updo bun
  FriedrichRegencyWaves = 27u,  // Z #08 Friedrich von Lichtenberg [1810]: collar-length wavy Regency hair
  KiraWavyEspresso = 28u,       // Z #10 Kira Neumann (#29): lush long side-parted wavy espresso locks past shoulders
};

/// GPU-ready Marschner (2003) / Chiang (2016) physical hair optics uniforms driven by HumanGenotype.
struct HairShaderUniforms {
  // uHairColor: (pigment_r_lin, pigment_g_lin, pigment_b_lin, melanin_eum_01)
  std::array<float, 4> hair_color{0.28f, 0.20f, 0.10f, 0.34f};
  // uHairParams: (pheomelanin_01, graying_01, longitudinal_roughness, cuticle_tilt_deg)
  std::array<float, 4> hair_params{0.18f, 0.0f, 0.28f, 3.5f};
};

struct HairBuildOptions {
  HairStylePreset style = HairStylePreset::AutoFromCharacter;
  bool include_scalp = true;
  bool include_eyebrows = true;
  bool include_eyelashes = true;
  bool include_beard = true;
  bool include_vellus_peach_fuzz = true;  // Stage 4.12 translucent 20-35 um facial downy peach-fuzz (Pass 2T rim halo!)
  bool include_body_pubic_hair = true;    // Stage 4.25 adult pubic & axillary hair with postmenopausal geriatric involution!
  bool preserve_morph_topology = false;   // When true, uses fixed strand counts for 1:1 morph=1 export
  float density_scale = 1.0f;             // [0.35..1.50] strand count multiplier
  float beard_override_01 = -1.0f;        // >= 0 overrides genotype.beard_grooming_01
  physics::HairPhysicsParams physics{};   // Stage 4.12 Cosserat/XPBD gravity, wind, turbulence, wetness & shoulder collisions!
};

struct HairBuildResult {
  HairShaderUniforms shader{};
  HairStylePreset resolved_style = HairStylePreset::CanonicalShoulderWaves;
  size_t layers_built = 0u;
  size_t scalp_strands = 0u;
  size_t eyebrow_strands = 0u;
  size_t eyelash_strands = 0u;
  size_t beard_strands = 0u;
  size_t vellus_strands = 0u;
  size_t gray_strands = 0u;
  physics::HairPhysicsReport physics_report{};
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
};

struct HairAuditReport {
  bool valid = false;
  size_t hair_layer_count = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t non_finite_verts = 0u;
  size_t skull_penetrating_verts = 0u;
};

/// Resolves the canonical hairstyle for any of the 18 curated adult character presets.
[[nodiscard]] HairStylePreset default_hairstyle_for_character(CharacterGenotypePreset preset) noexcept;

/// Parses a CLI/UI hairstyle slug (e.g. "hannah_ponytail", "anna_bun", "nico_windswept", "short_crop").
[[nodiscard]] bool parse_hairstyle_preset(std::string_view slug, HairStylePreset& out_style) noexcept;

/// Evaluates physically grounded hair optical uniforms directly from `HumanGenotype` (HIrisPlex-S + IRF4).
[[nodiscard]] HairShaderUniforms evaluate_hair_shader_uniforms(const HumanGenotype& genotype) noexcept;

/// Attaches Stage 3 (`Hair_Scalp`, `Hair_Eyebrows`, `Hair_Eyelashes`, `Hair_FacialBeard`) directly onto
/// live `Skin_HeadFace` on `skel` (`rig=1`, and `morph=1` when `preserve_morph_topology=true`).
[[nodiscard]] HairBuildResult attach_hair_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const HairBuildOptions& opt = {});

/// Audits finiteness, triangle integrity, and head/cranium non-penetration across all `Hair_*` layers.
[[nodiscard]] HairAuditReport audit_hair_anatomy(const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
