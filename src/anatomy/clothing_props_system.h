// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "anatomy/face_head_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/human_genotype.h"

namespace bs::anatomy {

/// Stage 4B (v113) Curated Layered Outfits & Signature Props for All 12 Adult Baunatal Characters (ages 20-64).
enum class CharacterOutfitPreset : uint8_t {
  AutoFromCharacter = 0u,
  None = 1u,
  LukasCouncilCoat = 2u,           // #01 Lukas Weber: dark-navy wool jacket + Union badge + grey knit + dark jeans + belt radio
  ArtjomMechanicVest = 3u,         // #02 Artjom Reichert: slate mechanic jacket + rolled henley + forehead safety goggles + caliper/Zollstock
  KemalGarageCoveralls = 4u,       // #03 Kemal Keller: faded olive T-shirt + waist-tied dark-graphite coveralls + wrench & shop rag
  MarekWarehouseQuilted = 5u,      // #04 Marek Schaefer: forest-green quilted utility vest + plaid flannel + ear pencil + belt keyring
  AnnaTafelCardiganApron = 6u,     // #05 Anna Hartmann: mustard-terracotta knit cardigan + cream blouse + wool shawl + slate Tafel apron
  TimurRadioHoodieRig = 7u,        // #06 Timur Eckhardt: worn black hoodie + olive chest rig w/ SMA antennas + neck boom-mic headphones
  HannahSurgeonScrubsVest = 8u,    // #07 Hannah Moeller: white V-neck scrub + olive thermal sleeves + navy trauma vest + stethoscope + nitrile gloves
  DocPhysicianCoatWaistcoat = 9u,  // #08 Dr. Engelhardt: dark-navy doctor coat + tweed waistcoat + pale-blue shirt + tortoiseshell glasses + watch
  JonasArcticParkaKnit = 10u,      // #09 Jonas Schilling: sand-grey fleece-collar arctic parka + oatmeal ribbed knit + wire glasses + satchel
  MaximHunterWaxedJacket = 11u,    // #10 Maxim Walter: olive waxed-cotton hunting jacket + wool neck gaiter + binoculars + cartridge belt + rifle
  NicoLinemanCopperJacket = 12u,   // #11 Nico Becker: charcoal lineman jacket + copper grounding strips + yellow HV stripes + analog chest meter
  LeonCharcoalAnorak = 13u,        // #12 Leon Dietrich: matte dark-charcoal high-collar windbreaker anorak + cargo pants + fingerless leather gloves
  // 6 Akiem Technik (S2) Base Characters (ages 19-44)
  KatjaTraumaScrubs = 14u,         // S2 #01 Katja Lindemann: dark-olive V-neck trauma scrub + charcoal cargo + trauma shears + blue nitrile glove
  HannesElectricianApron = 15u,    // S2 #02 Hannes Vogt: red-brown plaid flannel + heavy leather apron + copper cable coil + orange HV gloves
  MalikFpvTechVest = 16u,          // S2 #03 Malik Oeztuerk: white tee + khaki multi-pocket tech vest + forehead FPV goggles + fiber spool
  OlafBrawlerLeatherVest = 17u,    // S2 #04 Olaf Kramer: burgundy tee + open black leather vest + wrist wrap + neck pocket watch + keyring
  SabineLookoutParkaBraid = 18u,   // S2 #05 Sabine: oatmeal ribbed knit + open stone-olive hooded windbreaker + chest binoculars + pocket beanie
  JensWaxedFieldJacket = 19u,      // S2 #06 Jens: dark-brown waxed field jacket + charcoal henley + olive knit snood + tortoiseshell glasses + DSLR
  // 8 Outer Zone, Kassel & Epoch (1910 / 1810) Outfits (completes full 26/26 cast!)
  IngaPoliceTactical = 20u,        // Z #01 Inga Richter: dark-navy police uniform + tactical MOLLE vest + yellow armband
  ViktorArcticParka = 21u,         // Z #02 Viktor Kowalski: cream fur-collar winter parka + hanging fur mittens + tool belt w/ wrench
  MartaHunterFleece = 22u,         // Z #03 Marta Vogel: olive plaid flannel + cream shearling vest + cloth headscarf + hip pouch & knife
  DamirOutcastLeather = 23u,       // Z #04 Damir Kovac: distressed maroon leather jacket + right steel shoulder pauldron + chest harness
  MeiLinUndergroundScrubs = 24u,   // Z #05 Dr. Mei-Lin Chen: seafoam surgical scrubs + stone-gray jacket + glasses + headlamp + red armband
  KarlHeinzHazardCoat = 25u,       // Z #06 Karl-Heinz Brenner: heavy charcoal hazard jacket w/ dual yellow reflective stripes + gray knit
  KlaraWatchmaker1910 = 26u,       // Z #07 Klara Bergmann [1910]: burgundy Edwardian jacket + brass loupe + leather waist apron + wool skirt
  FriedrichRegencyCoat1810 = 27u,  // Z #08 Friedrich von Lichtenberg [1810]: deep navy Regency frock coat + cream cravat + brass vial bandolier
  // Phase C2 Athletic, Summer, Climber, Skater & Bandit Wardrobe Presets (#09-#25 cast coverage!)
  LinaClimberHarness = 28u,        // #09/#16 Lina Berger: olive ribbed tank + climbing harness/carabiners/chalk bag + hiking pants + trail shoes
  KiraSkaterBlack = 29u,           // #10/#21/#22 Kira Neumann: black crop top + frayed black denim shorts + striped crew socks + skate sneakers
  KiraDenimHalter = 30u,           // #11 Kira Neumann: white tie-front halter crop + light denim shorts + striped crew socks + skate sneakers
  KiraCargoMiniSkirt = 31u,        // #12 Kira Neumann: sage bralette + open cropped hoodie + khaki cargo mini skirt + crew socks + sneakers
  KiraSupSwimBarefoot = 32u,       // #23 Kira Neumann: white athletic two-piece bikini + barefoot (SUP paddleboard!)
  HannahAthleticLeggings = 33u,    // #17 Hannah Baunsberg ride: navy racerback athletic tank + white fitted leggings + running shoes
  HannahTrailRunner = 34u,         // #18 Hannah trail run: navy racerback tank + white running shorts + trail running shoes
  HannahPleatedSkirt = 35u,        // #20 Hannah terrace: sage casual tee + crisp white pleated knee-length skirt + white trainers
  BanditBalaclavaRig = 36u,        // #14 Bandit Enforcer: full-face black balaclava + tactical jacket + chest rig + cargo pants + boots
  BanditHoodedDuster = 37u,        // #14 Bandit Stalker: pulled-up hooded weathered long coat + knit beanie + dark trousers + boots
  HannahWhiteSwimsuit = 38u,       // #07 Hannah concept art: crisp white athletic U-scoop one-piece racerback swimsuit + barefoot
  HannahNavySwimsuit = 39u,        // #07 Hannah concept art: deep navy athletic U-scoop one-piece racerback swimsuit + barefoot
  HannahSonnenfestDenim = 40u,     // #07 Hannah Sonnenfest concept art: white scoop ribbed crop tank + dark-indigo denim mini skirt + white sneakers
  HannahWhitePanties = 41u,        // #07 Hannah: crisp white cotton-elastane European-cut briefs/panties + barefoot
  HannahWhiteUnderwear = 42u,      // #07 Hannah: matching white cotton-elastane soft bralette + briefs/panties + barefoot
};

/// GPU uniform block driving physical textile albedo, weave, plaid/quilt/patina & trim accents (188..196u).
struct ClothShaderUniforms {
  std::array<float, 4> cloth_color0{0.08f, 0.11f, 0.18f, 0.25f};  // Outer coat/jacket/hoodie linear RGB + sheen/wax
  std::array<float, 4> cloth_color1{0.42f, 0.44f, 0.46f, 0.50f};  // Mid shirt/scrub/knit linear RGB + rib scale
  std::array<float, 4> cloth_color2{0.07f, 0.09f, 0.13f, 0.35f};  // Trousers/denim/cargo linear RGB + twill depth
  std::array<float, 4> cloth_color3{0.12f, 0.16f, 0.22f, 0.30f};  // Accent vest/apron/fleece/stripe/gloves + leather warmth
  std::array<float, 4> cloth_pattern{0.0f, 0.0f, 0.0f, 0.0f};     // (plaid_01, quilted_01, oil_grime_01, tweed_stripe_01)
};

struct ClothingBuildOptions {
  CharacterOutfitPreset outfit = CharacterOutfitPreset::AutoFromCharacter;
  bool include_base_layer = true;
  bool include_outer_layer = true;
  bool include_lower_layer = true;
  bool include_footwear = true;
  bool include_props = true;
  bool has_live_face_landmarks = false;
  FaceAtlasLandmarks live_face_landmarks{};
  bool enable_cloth_xpbd = true;        // Phase C1: multi-layer anisotropic XPBD cloth draping & contact
  bool subdivide_cloth_4x = false;      // True = 4x Loop-smoothed cloth shells (offline studio); False = compact
  int cloth_xpbd_substeps = 14;         // Initial standing XPBD relaxation substeps
};

struct ClothingBuildResult {
  CharacterOutfitPreset resolved_outfit = CharacterOutfitPreset::None;
  ClothShaderUniforms shader{};
  size_t layers_built = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t prop_primitives = 0u;
  size_t xpbd_layers_simulated = 0u;
  float xpbd_max_displacement_mm = 0.0f;
};

struct ClothingAuditReport {
  bool valid = false;
  size_t clothing_layer_count = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t non_finite_verts = 0u;
  bool has_props = false;
};

/// Parses a CLI outfit slug (`auto`, `none`, `lukas`, `artjom`, `kemal`, `marek`, `anna`, `timur`,
/// `hannah`, `doc`, `jonas`, `maxim`, `nico`, `leon`).
[[nodiscard]] bool parse_outfit_preset(std::string_view name, CharacterOutfitPreset& out_preset) noexcept;

/// Returns the curated default outfit preset matching `08-key-characters.md` for each adult character.
[[nodiscard]] CharacterOutfitPreset default_outfit_for_character(CharacterGenotypePreset preset) noexcept;

/// Evaluates physically calibrated cloth & accent uniform colors for an outfit preset.
[[nodiscard]] ClothShaderUniforms evaluate_cloth_shader_uniforms(CharacterOutfitPreset preset) noexcept;

/// Synthesizes multi-layer draped clothing (`Clothing_BaseLayer`, `Clothing_OuterLayer`, `Clothing_LowerLayer`),
/// sculpted boots (`Clothing_Footwear`), and character signature 3D props (`Clothing_Props`) directly over
/// live morphed adult skin & facial landmarks with zero skin poke-through!
[[nodiscard]] ClothingBuildResult attach_clothing_and_props_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const ClothingBuildOptions& opt = {});

/// Audits attached Stage 4B clothing & props layers for finiteness and valid geometry counts.
[[nodiscard]] ClothingAuditReport audit_clothing_and_props(const ProceduralSkeleton& skel);

/// Phase L&H-2: Attaches live pose-locked handheld clipboards (Lukas street map / Hannah clinic chart)
/// directly to the posed `Skin_Hands` palm centroids after `apply_posed_kinematics_to_skeleton`.
void attach_hero_handheld_clipboard_after_pose(
    ProceduralSkeleton& skel,
    CharacterOutfitPreset outfit,
    std::string_view pose_name,
    float h_scale);

}  // namespace bs::anatomy
