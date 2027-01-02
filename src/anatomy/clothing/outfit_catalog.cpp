// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Outfit preset slug parser, character-to-outfit defaults, and physical textile shader uniforms
 * for all 26 adult universe characters (12 Baunatal + 6 Akiem S2 + 8 Outer Zone & 1910/1810 Epochs).
 */
#include "anatomy/clothing/clothing_common.h"

namespace bs::anatomy {

using namespace clothing_detail;

bool parse_outfit_preset(std::string_view name, CharacterOutfitPreset& out_preset) noexcept {
  const std::string s = to_lower_slug(name);
  if (s.empty() || s == "auto" || s == "full") { out_preset = CharacterOutfitPreset::AutoFromCharacter; return true; }
  if (s == "none" || s == "off") { out_preset = CharacterOutfitPreset::None; return true; }
  if (s == "lukas" || s == "lukas_weber" || s == "speaker") { out_preset = CharacterOutfitPreset::LukasCouncilCoat; return true; }
  if (s == "artjom" || s == "artjom_reichert" || s == "artjom_volkov" || s == "spindle") { out_preset = CharacterOutfitPreset::ArtjomMechanicVest; return true; }
  if (s == "kemal" || s == "kemal_keller" || s == "wrench") { out_preset = CharacterOutfitPreset::KemalGarageCoveralls; return true; }
  if (s == "marek" || s == "marek_schaefer" || s == "marek_nowak" || s == "ledger") { out_preset = CharacterOutfitPreset::MarekWarehouseQuilted; return true; }
  if (s == "anna" || s == "anna_hartmann" || s == "aunt_anna") { out_preset = CharacterOutfitPreset::AnnaTafelCardiganApron; return true; }
  if (s == "timur" || s == "timur_eckhardt" || s == "relay") { out_preset = CharacterOutfitPreset::TimurRadioHoodieRig; return true; }
  if (s == "hannah" || s == "hannah_moeller" || s == "stitch") { out_preset = CharacterOutfitPreset::HannahSurgeonScrubsVest; return true; }
  if (s == "doc" || s == "heinrich" || s == "heinrich_engelhardt") { out_preset = CharacterOutfitPreset::DocPhysicianCoatWaistcoat; return true; }
  if (s == "jonas" || s == "jonas_schilling" || s == "jonas_kaufmann" || s == "frost") { out_preset = CharacterOutfitPreset::JonasArcticParkaKnit; return true; }
  if (s == "maxim" || s == "maxim_walter" || s == "tracker") { out_preset = CharacterOutfitPreset::MaximHunterWaxedJacket; return true; }
  if (s == "nico" || s == "nico_becker" || s == "spark") { out_preset = CharacterOutfitPreset::NicoLinemanCopperJacket; return true; }
  if (s == "leon" || s == "leon_dietrich" || s == "gray" || s == "grey") { out_preset = CharacterOutfitPreset::LeonCharcoalAnorak; return true; }
  if (s == "katja" || s == "katja_lindemann" || s == "defib") { out_preset = CharacterOutfitPreset::KatjaTraumaScrubs; return true; }
  if (s == "hannes" || s == "hannes_vogt" || s == "isolator") { out_preset = CharacterOutfitPreset::HannesElectricianApron; return true; }
  if (s == "malik" || s == "malik_oeztuerk" || s == "optik") { out_preset = CharacterOutfitPreset::MalikFpvTechVest; return true; }
  if (s == "olaf" || s == "olaf_kramer" || s == "bugor") { out_preset = CharacterOutfitPreset::OlafBrawlerLeatherVest; return true; }
  if (s == "sabine" || s == "sabine_sova2" || s == "sova2") { out_preset = CharacterOutfitPreset::SabineLookoutParkaBraid; return true; }
  if (s == "jens" || s == "jens_sova1" || s == "sova1") { out_preset = CharacterOutfitPreset::JensWaxedFieldJacket; return true; }
  if (s == "inga" || s == "inga_richter" || s == "schild") { out_preset = CharacterOutfitPreset::IngaPoliceTactical; return true; }
  if (s == "viktor" || s == "viktor_kowalski" || s == "tossol") { out_preset = CharacterOutfitPreset::ViktorArcticParka; return true; }
  if (s == "marta" || s == "marta_vogel" || s == "vydelka") { out_preset = CharacterOutfitPreset::MartaHunterFleece; return true; }
  if (s == "damir" || s == "damir_kovac" || s == "rezak") { out_preset = CharacterOutfitPreset::DamirOutcastLeather; return true; }
  if (s == "meilin" || s == "meilin_chen" || s == "skalpel") { out_preset = CharacterOutfitPreset::MeiLinUndergroundScrubs; return true; }
  if (s == "karlheinz" || s == "karlheinz_brenner" || s == "brenner") { out_preset = CharacterOutfitPreset::KarlHeinzHazardCoat; return true; }
  if (s == "klara" || s == "klara_bergmann" || s == "1910") { out_preset = CharacterOutfitPreset::KlaraWatchmaker1910; return true; }
  if (s == "friedrich" || s == "friedrich_lichtenberg" || s == "1810") { out_preset = CharacterOutfitPreset::FriedrichRegencyCoat1810; return true; }
  if (s == "lina" || s == "lina_berger" || s == "climber") { out_preset = CharacterOutfitPreset::LinaClimberHarness; return true; }
  if (s == "kira" || s == "kira_neumann" || s == "kira_skater" || s == "skater") { out_preset = CharacterOutfitPreset::KiraSkaterBlack; return true; }
  if (s == "kira_halter" || s == "kira_denim") { out_preset = CharacterOutfitPreset::KiraDenimHalter; return true; }
  if (s == "kira_skirt" || s == "kira_cargo") { out_preset = CharacterOutfitPreset::KiraCargoMiniSkirt; return true; }
  if (s == "kira_sup" || s == "kira_swim" || s == "bikini") { out_preset = CharacterOutfitPreset::KiraSupSwimBarefoot; return true; }
  if (s == "hannah_bike" || s == "hannah_leggings") { out_preset = CharacterOutfitPreset::HannahAthleticLeggings; return true; }
  if (s == "hannah_run" || s == "hannah_shorts") { out_preset = CharacterOutfitPreset::HannahTrailRunner; return true; }
  if (s == "hannah_skirt" || s == "hannah_terrace") { out_preset = CharacterOutfitPreset::HannahPleatedSkirt; return true; }
  if (s == "hannah_white_swimsuit" || s == "hannah_swimsuit_white" || s == "hannah_swimsuit" ||
      s == "hannah_swim" || s == "white_swimsuit" || s == "swimsuit_white") {
    out_preset = CharacterOutfitPreset::HannahWhiteSwimsuit;
    return true;
  }
  if (s == "hannah_navy_swimsuit" || s == "hannah_swimsuit_navy" || s == "hannah_blue_swimsuit" ||
      s == "navy_swimsuit" || s == "blue_swimsuit") {
    out_preset = CharacterOutfitPreset::HannahNavySwimsuit;
    return true;
  }
  if (s == "hannah_sonnenfest" || s == "hannah_denim_skirt" || s == "hannah_summer") {
    out_preset = CharacterOutfitPreset::HannahSonnenfestDenim;
    return true;
  }
  if (s == "hannah_white_panties" || s == "white_panties" || s == "hannah_panties" ||
      s == "panties" || s == "hannah_briefs") {
    out_preset = CharacterOutfitPreset::HannahWhitePanties;
    return true;
  }
  if (s == "hannah_white_underwear" || s == "white_underwear" || s == "hannah_underwear" ||
      s == "underwear" || s == "hannah_bralette" || s == "white_bralette") {
    out_preset = CharacterOutfitPreset::HannahWhiteUnderwear;
    return true;
  }
  if (s == "bandit" || s == "bandit_balaclava" || s == "outcast_enforcer") { out_preset = CharacterOutfitPreset::BanditBalaclavaRig; return true; }
  if (s == "bandit_hood" || s == "bandit_duster" || s == "outcast_stalker") { out_preset = CharacterOutfitPreset::BanditHoodedDuster; return true; }
  return false;
}

CharacterOutfitPreset default_outfit_for_character(CharacterGenotypePreset preset) noexcept {
  switch (preset) {
    case CharacterGenotypePreset::LukasWeber: return CharacterOutfitPreset::LukasCouncilCoat;
    case CharacterGenotypePreset::ArtjomReichert: return CharacterOutfitPreset::ArtjomMechanicVest;
    case CharacterGenotypePreset::KemalKeller: return CharacterOutfitPreset::KemalGarageCoveralls;
    case CharacterGenotypePreset::MarekSchaefer: return CharacterOutfitPreset::MarekWarehouseQuilted;
    case CharacterGenotypePreset::AnnaHartmann: return CharacterOutfitPreset::AnnaTafelCardiganApron;
    case CharacterGenotypePreset::TimurEckhardt: return CharacterOutfitPreset::TimurRadioHoodieRig;
    case CharacterGenotypePreset::HannahMoeller: return CharacterOutfitPreset::HannahSurgeonScrubsVest;
    case CharacterGenotypePreset::HeinrichEngelhardt: return CharacterOutfitPreset::DocPhysicianCoatWaistcoat;
    case CharacterGenotypePreset::JonasSchilling: return CharacterOutfitPreset::JonasArcticParkaKnit;
    case CharacterGenotypePreset::MaximWalter: return CharacterOutfitPreset::MaximHunterWaxedJacket;
    case CharacterGenotypePreset::NicoBecker: return CharacterOutfitPreset::NicoLinemanCopperJacket;
    case CharacterGenotypePreset::LeonDietrich: return CharacterOutfitPreset::LeonCharcoalAnorak;
    case CharacterGenotypePreset::KatjaLindemann: return CharacterOutfitPreset::KatjaTraumaScrubs;
    case CharacterGenotypePreset::HannesVogt: return CharacterOutfitPreset::HannesElectricianApron;
    case CharacterGenotypePreset::MalikOeztuerk: return CharacterOutfitPreset::MalikFpvTechVest;
    case CharacterGenotypePreset::OlafKramer: return CharacterOutfitPreset::OlafBrawlerLeatherVest;
    case CharacterGenotypePreset::SabineSova2: return CharacterOutfitPreset::SabineLookoutParkaBraid;
    case CharacterGenotypePreset::JensSova1: return CharacterOutfitPreset::JensWaxedFieldJacket;
    case CharacterGenotypePreset::IngaRichter: return CharacterOutfitPreset::IngaPoliceTactical;
    case CharacterGenotypePreset::ViktorKowalski: return CharacterOutfitPreset::ViktorArcticParka;
    case CharacterGenotypePreset::MartaVogel: return CharacterOutfitPreset::MartaHunterFleece;
    case CharacterGenotypePreset::DamirKovac: return CharacterOutfitPreset::DamirOutcastLeather;
    case CharacterGenotypePreset::MeiLinChen: return CharacterOutfitPreset::MeiLinUndergroundScrubs;
    case CharacterGenotypePreset::KarlHeinzBrenner: return CharacterOutfitPreset::KarlHeinzHazardCoat;
    case CharacterGenotypePreset::KlaraBergmann: return CharacterOutfitPreset::KlaraWatchmaker1910;
    case CharacterGenotypePreset::FriedrichVonLichtenberg: return CharacterOutfitPreset::FriedrichRegencyCoat1810;
    case CharacterGenotypePreset::LinaBerger: return CharacterOutfitPreset::LinaClimberHarness;
    case CharacterGenotypePreset::KiraNeumann: return CharacterOutfitPreset::KiraSkaterBlack;
    default: return CharacterOutfitPreset::HannahSurgeonScrubsVest;
  }
}

ClothShaderUniforms evaluate_cloth_shader_uniforms(CharacterOutfitPreset preset) noexcept {
  ClothShaderUniforms u{};
  switch (preset) {
    case CharacterOutfitPreset::LukasCouncilCoat:
      u.cloth_color0 = {0.011f, 0.015f, 0.030f, 0.36f};   // Rich deep charcoal-navy boiled Melton wool coat (Ref 1!)
      u.cloth_color1 = {0.145f, 0.150f, 0.160f, 0.82f};   // Medium heather-grey salt-and-pepper marl crewneck sweater (Ref 1!)
      u.cloth_color2 = {0.015f, 0.025f, 0.050f, 0.55f};   // Deep worn dark-indigo whiskered denim jeans (Ref 1!)
      u.cloth_color3 = {0.065f, 0.135f, 0.058f, 0.32f};   // Dark forest-olive & gold embroidered Union council shield
      break;
    case CharacterOutfitPreset::ArtjomMechanicVest:
      u.cloth_color0 = {0.10f, 0.135f, 0.175f, 0.42f};   // Slate-blue canvas/denim mechanic jacket
      u.cloth_color1 = {0.12f, 0.13f, 0.14f, 0.42f};     // Charcoal rolled-sleeve henley
      u.cloth_color2 = {0.075f, 0.082f, 0.092f, 0.50f};  // Dark work trousers
      u.cloth_color3 = {0.72f, 0.56f, 0.11f, 0.38f};     // Yellow wooden Zollstock accent
      u.cloth_pattern = {0.0f, 0.0f, 0.35f, 0.0f};
      break;
    case CharacterOutfitPreset::KemalGarageCoveralls:
      u.cloth_color0 = {0.085f, 0.095f, 0.105f, 0.45f};  // Dark-graphite waist-tied coveralls
      u.cloth_color1 = {0.19f, 0.205f, 0.145f, 0.28f};   // Faded olive mechanic T-shirt
      u.cloth_color2 = {0.075f, 0.085f, 0.095f, 0.55f};  // Oil-stained graphite coverall legs
      u.cloth_color3 = {0.44f, 0.09f, 0.08f, 0.36f};     // Faded red shop rag at hip
      u.cloth_pattern = {0.0f, 0.0f, 0.76f, 0.0f};       // Authentic garage oil-patina!
      break;
    case CharacterOutfitPreset::MarekWarehouseQuilted:
      u.cloth_color0 = {0.048f, 0.118f, 0.068f, 0.34f};  // Deep forest-green quilted utility vest
      u.cloth_color1 = {0.20f, 0.155f, 0.092f, 0.48f};   // Muted olive-tan & charcoal plaid flannel
      u.cloth_color2 = {0.13f, 0.12f, 0.095f, 0.45f};    // Khaki-olive warehouse trousers
      u.cloth_color3 = {0.80f, 0.64f, 0.08f, 0.42f};     // Yellow carpenter's pencil
      u.cloth_pattern = {0.92f, 0.92f, 0.14f, 0.0f};     // Crisp plaid flannel + diamond quilt!
      break;
    case CharacterOutfitPreset::AnnaTafelCardiganApron:
      u.cloth_color0 = {0.48f, 0.20f, 0.058f, 0.78f};    // Warm mustard-terracotta chunky knit cardigan (`ClothLayer0Cotton`!)
      u.cloth_color1 = {0.78f, 0.72f, 0.62f, 0.28f};     // Soft warm cream cotton blouse
      u.cloth_color2 = {0.065f, 0.082f, 0.112f, 0.40f};  // Dark slate-navy trousers
      u.cloth_color3 = {0.15f, 0.17f, 0.19f, 0.42f};     // Slate-grey Tafel canvas apron & bib
      u.cloth_pattern = {0.0f, 0.0f, 0.06f, 0.18f};
      break;
    case CharacterOutfitPreset::TimurRadioHoodieRig:
      u.cloth_color0 = {0.036f, 0.038f, 0.042f, 0.28f};  // Worn matte black cotton hoodie (`ClothLayer0Cotton`!)
      u.cloth_color1 = {0.06f, 0.064f, 0.068f, 0.30f};   // Dark charcoal under-tee
      u.cloth_color2 = {0.068f, 0.074f, 0.078f, 0.45f};  // Dark tactical cargo trousers
      u.cloth_color3 = {0.18f, 0.21f, 0.145f, 0.34f};    // Olive-grey BaunaMesh chest rig pouches
      break;
    case CharacterOutfitPreset::HannahSurgeonScrubsVest:
      u.cloth_color0 = {0.038f, 0.049f, 0.072f, 0.42f};  // Weathered matte charcoal-navy ripstop surgical trauma vest (Ref 2/3!)
      u.cloth_color1 = {0.84f, 0.85f, 0.88f, 0.18f};     // Crisp bright clinical matte white cotton V-neck medical scrubs (Ref 2/3!)
      u.cloth_color2 = {0.068f, 0.082f, 0.052f, 0.45f};  // Dark olive-drab micro-waffle thermal under-shirt & bunched sleeves!
      u.cloth_color3 = {0.28f, 0.56f, 0.88f, 0.30f};     // Vivid sky-blue matte-satin nitrile exam gloves tucked over belt
      break;
    case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
      u.cloth_color0 = {0.026f, 0.040f, 0.082f, 0.32f};  // Dark-navy tailored physician's overcoat
      u.cloth_color1 = {0.54f, 0.66f, 0.78f, 0.24f};     // Crisp pale-blue dress shirt
      u.cloth_color2 = {0.052f, 0.058f, 0.070f, 0.40f};  // Charcoal tailored trousers
      u.cloth_color3 = {0.145f, 0.112f, 0.082f, 0.56f};  // Charcoal-brown herringbone tweed waistcoat
      u.cloth_pattern = {0.0f, 0.0f, 0.0f, 0.78f};       // Classic herringbone tweed pattern (< 0.84)!
      break;
    case CharacterOutfitPreset::JonasArcticParkaKnit:
      u.cloth_color0 = {0.23f, 0.235f, 0.195f, 0.38f};   // Worn sand-grey/olive-taupe arctic field parka
      u.cloth_color1 = {0.64f, 0.56f, 0.44f, 0.84f};     // Warm chunky oatmeal ribbed wool crew sweater
      u.cloth_color2 = {0.11f, 0.12f, 0.10f, 0.45f};     // Thermal olive-charcoal field trousers
      u.cloth_color3 = {0.72f, 0.67f, 0.56f, 0.62f};     // Cream sherpa fleece collar & canvas satchel
      break;
    case CharacterOutfitPreset::MaximHunterWaxedJacket:
      u.cloth_color0 = {0.095f, 0.122f, 0.062f, 0.68f};  // Matte olive waxed-cotton hunting jacket
      u.cloth_color1 = {0.058f, 0.062f, 0.056f, 0.75f};  // Dark charcoal ribbed wool neck gaiter
      u.cloth_color2 = {0.085f, 0.095f, 0.072f, 0.48f};  // Forest field trousers
      u.cloth_color3 = {0.14f, 0.105f, 0.055f, 0.62f};   // Corduroy collar trim & leather warmth
      u.cloth_pattern = {0.0f, 0.0f, 0.28f, 0.0f};
      break;
    case CharacterOutfitPreset::NicoLinemanCopperJacket:
      u.cloth_color0 = {0.105f, 0.115f, 0.105f, 0.64f};  // Weathered charcoal rubberized-canvas lineman jacket
      u.cloth_color1 = {0.065f, 0.070f, 0.074f, 0.35f};  // Dark workshop Henley undershirt
      u.cloth_color2 = {0.082f, 0.086f, 0.082f, 0.50f};  // Insulated charcoal lineman trousers
      u.cloth_color3 = {0.74f, 0.64f, 0.11f, 0.58f};     // Faded yellow high-voltage safety sleeve stripes
      u.cloth_pattern = {0.0f, 0.0f, 0.44f, 0.90f};      // `w = 0.90` activates oxidized braided copper hardware!
      break;
    case CharacterOutfitPreset::LeonCharcoalAnorak:
      u.cloth_color0 = {0.048f, 0.052f, 0.058f, 0.48f};  // Matte dark-charcoal technical high-collar anorak
      u.cloth_color1 = {0.042f, 0.045f, 0.050f, 0.35f};  // Stealth charcoal inner collar
      u.cloth_color2 = {0.072f, 0.078f, 0.080f, 0.48f};  // Dark tactical cargo trousers
      u.cloth_color3 = {0.038f, 0.040f, 0.044f, 0.18f};  // Zero emblems — matte black hardware & leather gloves
      break;
    case CharacterOutfitPreset::KatjaTraumaScrubs:
      u.cloth_color0 = {0.115f, 0.128f, 0.105f, 0.24f};  // Unused outer
      u.cloth_color1 = {0.135f, 0.148f, 0.118f, 0.24f};  // Matte olive-charcoal V-neck medical scrub top
      u.cloth_color2 = {0.120f, 0.126f, 0.116f, 0.48f};  // Grey-olive tactical cargo trousers
      u.cloth_color3 = {0.26f, 0.56f, 0.88f, 0.34f};     // Vivid blue nitrile glove tucked at belt
      break;
    case CharacterOutfitPreset::HannesElectricianApron:
      u.cloth_color0 = {0.26f, 0.14f, 0.062f, 0.62f};    // Heavy weathered saddle-brown leather apron
      u.cloth_color1 = {0.28f, 0.078f, 0.064f, 0.46f};   // Burgundy-brown plaid workshop flannel
      u.cloth_color2 = {0.068f, 0.074f, 0.082f, 0.50f};  // Dark work trousers
      u.cloth_color3 = {0.82f, 0.26f, 0.055f, 0.44f};    // Safety-orange dielectric HV lineman gloves!
      u.cloth_pattern = {0.94f, 0.0f, 0.48f, 0.0f};      // Crisp plaid flannel + weathered leather patina!
      break;
    case CharacterOutfitPreset::MalikFpvTechVest:
      u.cloth_color0 = {0.30f, 0.30f, 0.25f, 0.38f};     // Light stone-khaki multi-pocket tech utility vest
      u.cloth_color1 = {0.84f, 0.84f, 0.82f, 0.22f};     // Crisp white crewneck T-shirt
      u.cloth_color2 = {0.125f, 0.128f, 0.112f, 0.48f};  // Olive-grey cargo trousers
      u.cloth_color3 = {0.14f, 0.15f, 0.17f, 0.36f};     // Matte-black FPV headset strap & accents
      break;
    case CharacterOutfitPreset::OlafBrawlerLeatherVest:
      u.cloth_color0 = {0.042f, 0.040f, 0.044f, 0.68f};  // Worn black leather biker vest
      u.cloth_color1 = {0.155f, 0.068f, 0.074f, 0.34f};  // Faded burgundy crewneck T-shirt
      u.cloth_color2 = {0.046f, 0.052f, 0.064f, 0.52f};  // Dark charcoal denim jeans
      u.cloth_color3 = {0.78f, 0.74f, 0.64f, 0.42f};     // Natural woven cotton athletic wrist bandage!
      u.cloth_pattern = {0.0f, 0.0f, 0.38f, 0.0f};
      break;
    case CharacterOutfitPreset::SabineLookoutParkaBraid:
      // Calibrated 1:1 to Sabine daily 2K references (`front/back/side/right_side_daily_2k.png`):
      // Warm stone-taupe/greige matte technical hooded shell parka (NOT olive green!)
      u.cloth_color0 = {0.260f, 0.210f, 0.180f, 0.42f};
      // Warm oatmeal-marl chunky vertical 2x2 ribbed knit crew-neck sweater
      u.cloth_color1 = {0.460f, 0.370f, 0.295f, 0.86f};
      // Matte dark charcoal-slate technical outdoor trekking trousers
      u.cloth_color2 = {0.025f, 0.026f, 0.030f, 0.48f};
      // Rich warm mustard-ochre chunky ribbed knit beanie tucked in right hip pocket
      u.cloth_color3 = {0.420f, 0.200f, 0.020f, 0.86f};
      u.cloth_pattern = {0.0f, 0.0f, 0.0f, 0.0f};
      break;
    case CharacterOutfitPreset::JensWaxedFieldJacket:
      u.cloth_color0 = {0.135f, 0.105f, 0.074f, 0.70f};  // Dark-brown waxed-canvas field jacket
      u.cloth_color1 = {0.088f, 0.092f, 0.096f, 0.44f};  // Dark charcoal henley under-layer
      u.cloth_color2 = {0.115f, 0.122f, 0.096f, 0.48f};  // Olive-drab cargo trousers
      u.cloth_color3 = {0.135f, 0.155f, 0.098f, 0.82f};  // Chunky olive ribbed wool knit neck snood!
      u.cloth_pattern = {0.0f, 0.0f, 0.22f, 0.0f};
      break;
    case CharacterOutfitPreset::IngaPoliceTactical:
      u.cloth_color0 = {0.028f, 0.034f, 0.046f, 0.42f};  // Matte-black tactical MOLLE police vest
      u.cloth_color1 = {0.032f, 0.056f, 0.118f, 0.34f};  // Dark navy German Polizei duty shirt
      u.cloth_color2 = {0.024f, 0.036f, 0.068f, 0.46f};  // Dark navy police duty trousers
      u.cloth_color3 = {0.86f, 0.72f, 0.10f, 0.36f};     // Bright yellow police command armband!
      break;
    case CharacterOutfitPreset::ViktorArcticParka:
      u.cloth_color0 = {0.58f, 0.51f, 0.39f, 0.38f};     // Sand-cream heavy arctic expedition parka
      u.cloth_color1 = {0.34f, 0.31f, 0.27f, 0.78f};     // Thick charcoal-brown winter knit under-layer
      u.cloth_color2 = {0.14f, 0.12f, 0.10f, 0.50f};     // Heavy weathered garage work trousers
      u.cloth_color3 = {0.46f, 0.36f, 0.24f, 0.82f};     // Warm shearling fur hood trim & chest mittens!
      u.cloth_pattern = {0.0f, 0.0f, 0.32f, 0.0f};
      break;
    case CharacterOutfitPreset::MartaHunterFleece:
      u.cloth_color0 = {0.64f, 0.58f, 0.46f, 0.72f};     // Cream fleece/shearling hunter vest
      u.cloth_color1 = {0.20f, 0.24f, 0.19f, 0.48f};     // Olive-slate plaid woodsman flannel shirt
      u.cloth_color2 = {0.12f, 0.125f, 0.115f, 0.46f};   // Dark charcoal-olive trekking pants
      u.cloth_color3 = {0.42f, 0.35f, 0.26f, 0.65f};     // Woven tan headscarf & leather pouch
      u.cloth_pattern = {0.82f, 0.0f, 0.14f, 0.0f};      // Plaid flannel active!
      break;
    case CharacterOutfitPreset::DamirOutcastLeather:
      u.cloth_color0 = {0.165f, 0.054f, 0.044f, 0.78f};  // Distressed maroon-brown waxed biker leather jacket
      u.cloth_color1 = {0.095f, 0.098f, 0.102f, 0.46f};  // Dark charcoal crew under-shirt
      u.cloth_color2 = {0.072f, 0.075f, 0.068f, 0.52f};  // Oil-stained dark charcoal denim jeans
      u.cloth_color3 = {0.10f, 0.065f, 0.045f, 0.72f};   // Crossed saddle-leather chest harness!
      u.cloth_pattern = {0.0f, 0.0f, 0.46f, 0.0f};
      break;
    case CharacterOutfitPreset::MeiLinUndergroundScrubs:
      u.cloth_color0 = {0.28f, 0.30f, 0.29f, 0.42f};     // Stone-gray open utility field jacket
      u.cloth_color1 = {0.26f, 0.52f, 0.48f, 0.24f};     // Seafoam-teal clinical surgical V-neck scrub
      u.cloth_color2 = {0.24f, 0.48f, 0.44f, 0.26f};     // Matching seafoam surgical scrub trousers
      u.cloth_color3 = {0.68f, 0.08f, 0.09f, 0.30f};     // Bright crimson underground medic armband!
      break;
    case CharacterOutfitPreset::KarlHeinzHazardCoat:
      u.cloth_color0 = {0.062f, 0.068f, 0.078f, 0.44f};  // Heavy dark-charcoal bunker/firefighter coat
      u.cloth_color1 = {0.22f, 0.23f, 0.24f, 0.84f};     // Chunky heather-gray fisherman wool sweater
      u.cloth_color2 = {0.085f, 0.082f, 0.076f, 0.50f};  // Worn charcoal work trousers
      u.cloth_color3 = {0.82f, 0.74f, 0.12f, 0.34f};     // High-visibility yellow reflective hazard stripes!
      u.cloth_pattern = {0.0f, 0.0f, 0.42f, 0.0f};
      break;
    case CharacterOutfitPreset::KlaraWatchmaker1910:
      u.cloth_color0 = {0.21f, 0.045f, 0.062f, 0.32f};   // Deep burgundy 1910 Edwardian tailored wool jacket
      u.cloth_color1 = {0.72f, 0.66f, 0.56f, 0.36f};     // Cream high-neck Edwardian cotton blouse
      u.cloth_color2 = {0.14f, 0.13f, 0.11f, 0.42f};     // Heavy dark heather-brown 1910 wool skirt
      u.cloth_color3 = {0.28f, 0.14f, 0.07f, 0.88f};     // Rich saddle-brown leather watchmaker waist apron!
      break;
    case CharacterOutfitPreset::FriedrichRegencyCoat1810:
      u.cloth_color0 = {0.026f, 0.048f, 0.096f, 0.36f};  // Deep Prussian-navy 1810 double-breasted Regency frock coat
      u.cloth_color1 = {0.78f, 0.73f, 0.62f, 0.42f};     // Cream silk Regency cravat & waistcoat
      u.cloth_color2 = {0.042f, 0.048f, 0.062f, 0.42f};  // Dark charcoal-navy 1810 wool trousers
      u.cloth_color3 = {0.76f, 0.71f, 0.60f, 0.88f};     // Cream Regency cravat + brass measurement vials!
      break;
    case CharacterOutfitPreset::LinaClimberHarness:
      u.cloth_color0 = {0.20f, 0.24f, 0.16f, 0.30f};     // Trail approach shoe accents
      u.cloth_color1 = {0.26f, 0.32f, 0.22f, 0.56f};     // Ribbed sage-olive athletic climber tank top
      u.cloth_color2 = {0.14f, 0.15f, 0.14f, 0.44f};     // Charcoal technical alpine hiking pants
      u.cloth_color3 = {0.36f, 0.40f, 0.36f, 0.48f};     // Light slate-grey climbing harness webbing & chalk bag
      break;
    case CharacterOutfitPreset::KiraSkaterBlack:
      u.cloth_color0 = {0.036f, 0.038f, 0.042f, 0.34f};  // Matte-black canvas skate sneakers & sock stripes
      u.cloth_color1 = {0.040f, 0.042f, 0.046f, 0.28f};  // Fitted black skater crop top (note socks use bright white!)
      u.cloth_color2 = {0.055f, 0.058f, 0.064f, 0.52f};  // Frayed washed-black denim shorts
      u.cloth_color3 = {0.86f, 0.86f, 0.85f, 0.26f};     // Crisp white skate laces & hip radio accents
      break;
    case CharacterOutfitPreset::KiraDenimHalter:
      u.cloth_color0 = {0.045f, 0.048f, 0.052f, 0.34f};  // Black/white skate sneakers & varsity sock stripes
      u.cloth_color1 = {0.90f, 0.89f, 0.86f, 0.72f};     // Crisp sunlit white 2x2 ribbed tie-front cotton halter top + socks
      u.cloth_color2 = {0.088f, 0.178f, 0.315f, 0.62f};  // Phase K16 Richer stone-washed indigo denim shorts (Ref 1!)
      u.cloth_color3 = {0.74f, 0.69f, 0.61f, 0.28f};     // Phase K21 Warm oatmeal-suede Vans canvas uppers (white laces pop!)
      break;
    case CharacterOutfitPreset::KiraCargoMiniSkirt:
      u.cloth_color0 = {0.72f, 0.67f, 0.58f, 0.38f};     // Light oatmeal-cream open cropped zip hoodie
      u.cloth_color1 = {0.50f, 0.56f, 0.48f, 0.32f};     // Muted sage sports bralette crop top
      u.cloth_color2 = {0.58f, 0.52f, 0.40f, 0.46f};     // Khaki utility cargo mini skirt w/ thigh pockets
      u.cloth_color3 = {0.86f, 0.85f, 0.82f, 0.28f};     // Off-white canvas skate sneakers
      break;
    case CharacterOutfitPreset::KiraSupSwimBarefoot:
      u.cloth_color0 = {0.88f, 0.88f, 0.86f, 0.22f};     // Unused outer
      u.cloth_color1 = {0.88f, 0.88f, 0.86f, 0.20f};     // Crisp white athletic bikini top
      u.cloth_color2 = {0.86f, 0.86f, 0.84f, 0.20f};     // Matching crisp white athletic bikini bottom
      u.cloth_color3 = {0.88f, 0.88f, 0.86f, 0.22f};     // White bikini straps
      break;
    case CharacterOutfitPreset::HannahAthleticLeggings:
      u.cloth_color0 = {0.78f, 0.80f, 0.82f, 0.32f};     // Light grey/white athletic running shoes
      u.cloth_color1 = {0.065f, 0.095f, 0.165f, 0.28f};  // Deep navy sleeveless athletic racerback tank
      u.cloth_color2 = {0.84f, 0.85f, 0.87f, 0.22f};     // Crisp white fitted full-length athletic leggings
      u.cloth_color3 = {0.14f, 0.16f, 0.19f, 0.30f};     // Matte black sports smartwatch & shoe accents
      break;
    case CharacterOutfitPreset::HannahTrailRunner:
      u.cloth_color0 = {0.22f, 0.28f, 0.34f, 0.34f};     // Trail running sneakers
      u.cloth_color1 = {0.070f, 0.105f, 0.180f, 0.28f};  // Deep navy athletic running tank top
      u.cloth_color2 = {0.86f, 0.87f, 0.88f, 0.24f};     // Crisp white lightweight running shorts
      u.cloth_color3 = {0.86f, 0.86f, 0.86f, 0.26f};     // White running laces & sports band
      break;
    case CharacterOutfitPreset::HannahPleatedSkirt:
      u.cloth_color0 = {0.86f, 0.86f, 0.85f, 0.28f};     // Crisp white casual sneakers
      u.cloth_color1 = {0.42f, 0.48f, 0.44f, 0.26f};     // Soft muted sage casual summer T-shirt
      u.cloth_color2 = {0.88f, 0.88f, 0.87f, 0.24f};     // Crisp white knife-pleated knee-length summer skirt!
      u.cloth_color3 = {0.86f, 0.86f, 0.85f, 0.26f};     // White casual sneaker laces
      break;
    case CharacterOutfitPreset::BanditBalaclavaRig:
      u.cloth_color0 = {0.055f, 0.058f, 0.054f, 0.48f};  // Worn charcoal-black hooded tactical jacket
      u.cloth_color1 = {0.042f, 0.044f, 0.046f, 0.65f};  // Full-face ribbed black knit balaclava!
      u.cloth_color2 = {0.115f, 0.125f, 0.095f, 0.54f};  // Olive-drab tactical cargo trousers
      u.cloth_color3 = {0.58f, 0.08f, 0.07f, 0.36f};     // Crimson outcast armband & dark chest rig!
      u.cloth_pattern = {0.0f, 0.0f, 0.44f, 0.0f};
      break;
    case CharacterOutfitPreset::BanditHoodedDuster:
      u.cloth_color0 = {0.145f, 0.142f, 0.122f, 0.48f};  // Weathered olive-taupe pulled-up hooded long coat!
      u.cloth_color1 = {0.085f, 0.088f, 0.082f, 0.72f};  // Dark charcoal ribbed beanie & turtleneck
      u.cloth_color2 = {0.075f, 0.078f, 0.074f, 0.52f};  // Worn dark charcoal field trousers
      u.cloth_color3 = {0.18f, 0.16f, 0.13f, 0.50f};     // Weathered canvas rucksack straps & scarf
      u.cloth_pattern = {0.0f, 0.0f, 0.52f, 0.0f};
      break;
    case CharacterOutfitPreset::HannahWhiteSwimsuit:
      // Cool optical-brightened matte-satin polyamide/elastane white one-piece (`front_body_swimsuit_2k.png` 1:1!):
      // `w = 0.08f < 0.12f` activates silky stretch-Lycra tricot & coverstitch binding in `pt_textiles_and_docs.cpp`!
      u.cloth_color0 = {0.835f, 0.850f, 0.878f, 0.08f};
      u.cloth_color1 = {0.835f, 0.850f, 0.878f, 0.08f};
      u.cloth_color2 = {0.835f, 0.850f, 0.878f, 0.08f};
      u.cloth_color3 = {0.862f, 0.874f, 0.896f, 0.08f};
      break;
    case CharacterOutfitPreset::HannahNavySwimsuit:
      // Deep slate-navy matte-satin polyamide/elastane one-piece (`back_body_swimsuit_2k.png` & `vertical_split_blue_2k.png`!):
      u.cloth_color0 = {0.018f, 0.034f, 0.074f, 0.08f};
      u.cloth_color1 = {0.018f, 0.034f, 0.074f, 0.08f};
      u.cloth_color2 = {0.018f, 0.034f, 0.074f, 0.08f};
      u.cloth_color3 = {0.022f, 0.042f, 0.088f, 0.08f};
      break;
    case CharacterOutfitPreset::HannahSonnenfestDenim:
      // Sonnenfest casual denim: fitted white 2x2 ribbed scoop crop tank + washed indigo 5-pocket denim mini skirt
      // with warm amber-gold contrast topstitching (`cloth_color3`) & crisp white low-top sneakers (`cloth_color0`)!
      u.cloth_color0 = {0.89f, 0.89f, 0.88f, 0.28f};     // Crisp white low-top canvas sneakers
      u.cloth_color1 = {0.92f, 0.915f, 0.90f, 0.68f};    // Crisp white 2x2 ribbed scoop cotton crop tank
      u.cloth_color2 = {0.052f, 0.088f, 0.178f, 0.64f};  // Rich washed-indigo 14oz twill denim mini skirt
      u.cloth_color3 = {0.68f, 0.44f, 0.14f, 0.34f};     // Warm amber-gold contrast denim topstitching accents
      u.cloth_pattern = {0.0f, 0.0f, 0.04f, 0.0f};
      break;
    case CharacterOutfitPreset::HannahWhitePanties:
    case CharacterOutfitPreset::HannahWhiteUnderwear:
      // Crisp bright white cotton-elastane European-cut soft bralette & briefs/panties + barefoot:
      // `cloth_color0` drives `ClothLayer0Cotton` (188u) double-lined perineal gusset & inner cup panels;
      // `cloth_color3` (`w = 0.08f < 0.12f`) activates ultra-fine smooth white stretch cotton-elastane jersey & elastic trim (193u)!
      u.cloth_color0 = {0.905f, 0.908f, 0.916f, 0.20f};
      u.cloth_color1 = {0.905f, 0.908f, 0.916f, 0.20f};
      u.cloth_color2 = {0.905f, 0.908f, 0.916f, 0.20f};
      u.cloth_color3 = {0.902f, 0.905f, 0.912f, 0.08f};
      break;
    case CharacterOutfitPreset::AutoFromCharacter:
    case CharacterOutfitPreset::None:
      break;
  }
  return u;
}


}  // namespace bs::anatomy
