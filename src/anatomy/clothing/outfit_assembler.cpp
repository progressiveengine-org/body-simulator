// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-layer adult clothing assembly (Base, Lower, Outer, Footwear, Props) and geometry auditor.
 */
#include "anatomy/clothing/clothing_common.h"
#include "anatomy/clothing/cloth_xpbd_solver.h"
#include "anatomy/clothing/garment_panties.h"
#include "anatomy/clothing/garment_bralette.h"
#include "anatomy/clothing/garment_sonnenfest_denim.h"
#include "anatomy/soft_tissue_biomechanics.h"

namespace bs::anatomy {

using namespace clothing_detail;

ClothingBuildResult attach_clothing_and_props_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const ClothingBuildOptions& opt) {
  ClothingBuildResult res{};

  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Clothing_", 0) == 0;
  });

  CharacterOutfitPreset outfit = opt.outfit;
  if (outfit == CharacterOutfitPreset::AutoFromCharacter) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      outfit = default_outfit_for_character(cp);
    } else {
      outfit = (genome.sex == BiologicalSex::Male) ? CharacterOutfitPreset::LukasCouncilCoat
                                                   : CharacterOutfitPreset::HannahSurgeonScrubsVest;
    }
  }
  res.resolved_outfit = outfit;
  res.shader = evaluate_cloth_shader_uniforms(outfit);
  if (outfit == CharacterOutfitPreset::None) return res;

  // Apply real volume-conserving elastic garment compression (mammary & gluteal soft-tissue coupling)
  // synchronously across Skin + SAT + MammaryCooper BEFORE extracting the skin substrate for draping!
  const CharacterOutfitPreset comp_outfit =
      (outfit == CharacterOutfitPreset::HannahWhiteUnderwear) ? CharacterOutfitPreset::HannahWhitePanties : outfit;
  (void)apply_elastic_garment_soft_tissue_compression(skel, genome, comp_outfit);

  const SkinSubstrate sub = merge_skin_substrate(skel);
  if (sub.pos.empty()) return res;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const NeckAnchor na = measure_neck_anchor(sub, h_scale);

  V3 eye_l{0.031f * h_scale, 1.621f * h_scale, 0.051f * h_scale};
  V3 eye_r{-0.031f * h_scale, 1.621f * h_scale, 0.051f * h_scale};
  if (opt.has_live_face_landmarks) {
    eye_l = {opt.live_face_landmarks.eye_l[0], opt.live_face_landmarks.eye_l[1], opt.live_face_landmarks.eye_l[2]};
    eye_r = {opt.live_face_landmarks.eye_r[0], opt.live_face_landmarks.eye_r[1], opt.live_face_landmarks.eye_r[2]};
  }

  ProceduralBoneMesh base_mesh{};
  ProceduralBoneMesh low_mesh{};
  ProceduralBoneMesh out_mesh{};

  // ============================================================================================
  // 1. `Clothing_BaseLayer` — Inner Shirt / Scrub Top / Knit Sweater / Flannel / Henley / Mid-Layer
  // ============================================================================================
  if (opt.include_base_layer && outfit != CharacterOutfitPreset::HannahWhitePanties) {
    base_mesh.fma_id = "BS_CLOTH_BASE";
    base_mesh.name = "Clothing_BaseLayer";
    base_mesh.material = BoneMaterialKind::ClothLayer1Shirt;
    base_mesh.hounsfield_units = -420.0f;

    GarmentSpec gs{};
    gs.y_bottom_h = 0.90f;
    gs.y_top_h = 1.47f;
    gs.offset_m = 0.0072f;
    gs.sleeve_ease_m = 0.0065f;
    gs.chest_bridge_01 = 0.80f;
    gs.hang_stiffness = 0.986f;
    gs.waist_flare_m = 0.013f;
    gs.hem_flare_m = 0.015f;
    gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat:
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        gs.sleeve_min_y_h = 0.904f;
        gs.y_top_h = 1.484f;
        gs.y_bottom_h = 1.005f;
        gs.offset_m = 0.0052f;
        gs.sleeve_ease_m = 0.0038f;
        gs.waist_flare_m = 0.0f;
        gs.hem_flare_m = 0.0f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.0055f;
        gs.ribbed_waist_hem = true;
        break;
      case CharacterOutfitPreset::JonasArcticParkaKnit:
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        gs.sleeve_min_y_h = 0.865f;
        gs.y_top_h = 1.448f;
        gs.y_bottom_h = 0.975f;
        gs.offset_m = 0.0082f;
        gs.sleeve_ease_m = 0.0080f;
        gs.waist_flare_m = 0.004f;
        gs.hem_flare_m = 0.004f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.008f;
        break;
      case CharacterOutfitPreset::ArtjomMechanicVest:
        gs.sleeve_min_y_h = 1.04f;
        gs.y_top_h = 1.452f;
        gs.y_bottom_h = 0.980f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.036f;
        gs.rolled_cuff_ring = true;
        break;
      case CharacterOutfitPreset::KemalGarageCoveralls:
        gs.sleeve_min_y_h = 1.22f;
        gs.y_bottom_h = 0.94f;
        gs.offset_m = 0.0138f;
        gs.sleeve_ease_m = 0.010f;
        gs.chest_bridge_01 = 0.84f;
        gs.hang_stiffness = 0.988f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.010f;
        break;
      case CharacterOutfitPreset::MarekWarehouseQuilted:
        gs.sleeve_min_y_h = 1.02f;  // Distinct rolled olive-tan plaid flannel sleeves
        gs.y_bottom_h = 0.980f;
        gs.offset_m = 0.0085f;
        gs.sleeve_ease_m = 0.0115f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.rolled_cuff_ring = true;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.038f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::AnnaTafelCardiganApron:
        gs.sleeve_min_y_h = 0.92f;
        gs.y_top_h = 1.450f;
        gs.y_bottom_h = 0.960f;
        gs.offset_m = 0.0074f;
        gs.waist_flare_m = 0.004f;
        gs.hem_flare_m = 0.004f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.038f;
        gs.chest_bridge_01 = 0.92f;
        gs.hang_stiffness = 0.992f;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.032f;
        gs.collar_clearance_m = 0.008f;
        break;
      case CharacterOutfitPreset::HannahSurgeonScrubsVest: {
        // 1A. Inner solid dark-olive waffle-knit thermal crewneck strictly UNDER white scrub V-neck
        //     (sleek 2.4 mm scooped ribbed collar recessed cleanly inside white V-neck opening -> Ref 2 & 3!)
        GarmentSpec therm_neck{};
        therm_neck.y_top_h = 1.430f;
        // Phase H37/H58/v232 Recessed Olive Thermal Collar Bib (`y_top 1.430`, `y_bottom 1.328`, `offset 3.2 mm`):
        // Covers 100% of visible olive V-neck triangle (tip at 1.338) while keeping y_span safely below shell threshold!
        therm_neck.y_bottom_h = 1.328f;
        therm_neck.sleeve_min_y_h = 2.0f;
        therm_neck.offset_m = 0.0032f;
        therm_neck.chest_bridge_01 = 0.42f;
        therm_neck.fold_amp_m = 0.0f;
        therm_neck.hang_stiffness = 0.994f;
        therm_neck.waist_flare_m = 0.0f;
        therm_neck.hem_flare_m = 0.0f;
        therm_neck.collar_style = CollarStyle::None;
        therm_neck.collar_clearance_m = 0.0012f;
        therm_neck.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
        append_draped_garment(base_mesh, sub, na, therm_neck, h_scale);

        // 1B. Pushed-up SNUG elastic olive waffle-knit thermal forearm sleeves tucked strictly inside white scrub cuff
        //     (`y_top_h = 1.255f` keeps upper olive fabric clear of flexed deltoid shoulders in `hannah_chest`!)
        GarmentSpec therm_slv{};
        therm_slv.arm_only_sleeves = true;
        therm_slv.y_top_h = 1.240f;
        therm_slv.sleeve_min_y_h = 0.935f;
        therm_slv.offset_m = 0.0036f;
        therm_slv.sleeve_ease_m = 0.0020f;
        therm_slv.bunched_forearm_folds = true;
        therm_slv.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
        append_draped_garment(base_mesh, sub, na, therm_slv, h_scale);

        // 1C. Crisp trim untucked white short-sleeve V-neck medical scrub tunic (roomy open cuff + living cotton creases!)
        gs.v_neck = true; gs.v_neck_depth_m = 0.118f;
        gs.emit_vneck_trim = true;
        gs.belt_cinch_pleats = true;
        gs.emit_cuff_band = true;
        gs.y_top_h = 1.456f;
        gs.sleeve_min_y_h = 1.212f;
        gs.y_bottom_h = 0.878f;
        // Phase H25+H30 Sleek Tailored Feminine Surgical Scrub Short Sleeves + crisp hip-length tunic hem exposing
        // separated white scrub trouser legs below belt & blue nitrile gloves (exact Ref 2 & Ref 3 silhouette!)
        gs.offset_m = 0.0094f;
        gs.sleeve_ease_m = 0.0096f;
        gs.fold_amp_m = 0.0034f;
        gs.chest_bridge_01 = 0.95f;
        gs.hang_stiffness = 0.998f;
        gs.waist_flare_m = 0.006f;
        gs.hem_flare_m = 0.016f;
        break;
      }
      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
        gs.sleeve_min_y_h = 0.865f;
        gs.y_top_h = 1.445f;
        gs.y_bottom_h = 0.985f;
        gs.offset_m = 0.0064f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.030f;
        // Tucked inner standing shirt collar stays strictly nested inside the outer physician coat lapel (0 shoulder poke-through!)
        gs.collar_style = CollarStyle::StandingStormCollar;
        gs.collar_height_m = 0.026f;
        gs.collar_clearance_m = 0.0045f;
        break;
      case CharacterOutfitPreset::TimurRadioHoodieRig:
      case CharacterOutfitPreset::MaximHunterWaxedJacket:
      case CharacterOutfitPreset::NicoLinemanCopperJacket:
      case CharacterOutfitPreset::LeonCharcoalAnorak:
        gs.sleeve_min_y_h = 1.22f;
        gs.y_top_h = 1.445f;
        gs.y_bottom_h = 0.985f;
        gs.offset_m = 0.0062f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        break;
      case CharacterOutfitPreset::KatjaTraumaScrubs:
        gs.v_neck = true; gs.v_neck_depth_m = 0.068f;
        gs.sleeve_min_y_h = 1.24f;
        gs.y_bottom_h = 0.93f;
        gs.offset_m = 0.0142f;
        gs.sleeve_ease_m = 0.0110f;
        gs.chest_bridge_01 = 0.94f;
        gs.hang_stiffness = 0.994f;
        gs.waist_flare_m = 0.014f;
        break;
      case CharacterOutfitPreset::HannesElectricianApron:
        gs.sleeve_min_y_h = 1.04f;  // Rolled sleeves red-brown plaid flannel
        gs.y_bottom_h = 0.980f;
        gs.offset_m = 0.0084f;
        gs.sleeve_ease_m = 0.0115f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.rolled_cuff_ring = true;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.038f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::MalikFpvTechVest:
      case CharacterOutfitPreset::OlafBrawlerLeatherVest:
        gs.sleeve_min_y_h = 1.22f;
        gs.y_bottom_h = 0.980f;
        gs.offset_m = 0.0082f;
        gs.sleeve_ease_m = 0.0105f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.chest_bridge_01 = 0.86f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::SabineLookoutParkaBraid:
        // Chunky oatmeal-marl vertical 2x2 ribbed knit crew-neck sweater (hem yh=0.94 above charcoal trekking pants)
        gs.sleeve_min_y_h = 0.905f;
        gs.y_top_h = 1.448f;
        gs.y_bottom_h = 0.922f;  // +0.017 ribbed waist hem -> effective hem yh=0.939f matching 2K ref!
        gs.offset_m = 0.0092f;
        gs.sleeve_ease_m = 0.0080f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.002f;
        gs.chest_bridge_01 = 0.90f;
        gs.hang_stiffness = 0.992f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_height_m = 0.044f;
        gs.collar_clearance_m = 0.0095f;
        gs.ribbed_waist_hem = true;
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        break;
      case CharacterOutfitPreset::JensWaxedFieldJacket:
        gs.sleeve_min_y_h = 0.885f;
        gs.y_top_h = 1.448f;
        gs.y_bottom_h = 0.980f;
        gs.offset_m = 0.0076f;
        gs.sleeve_ease_m = 0.0080f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.032f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.007f;
        break;
      case CharacterOutfitPreset::IngaPoliceTactical:
        gs.sleeve_min_y_h = 0.86f;
        gs.y_bottom_h = 0.980f;
        gs.offset_m = 0.0082f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.042f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::ViktorArcticParka:
      case CharacterOutfitPreset::KarlHeinzHazardCoat:
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        gs.sleeve_min_y_h = 0.880f;
        gs.y_top_h = 1.448f;
        gs.y_bottom_h = 0.975f;
        gs.offset_m = 0.0092f;
        gs.sleeve_ease_m = 0.0085f;
        gs.waist_flare_m = 0.004f;
        gs.hem_flare_m = 0.004f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::MartaHunterFleece:
        gs.sleeve_min_y_h = 0.88f;
        gs.y_bottom_h = 0.980f;
        gs.offset_m = 0.0084f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.038f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::DamirOutcastLeather:
        gs.sleeve_min_y_h = 1.22f;
        gs.y_top_h = 1.448f;
        gs.y_bottom_h = 0.980f;
        gs.offset_m = 0.0074f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.007f;
        break;
      case CharacterOutfitPreset::MeiLinUndergroundScrubs:
        gs.v_neck = true; gs.v_neck_depth_m = 0.070f;
        gs.sleeve_min_y_h = 1.24f;
        gs.y_top_h = 1.450f;
        gs.y_bottom_h = 0.90f;
        gs.offset_m = 0.0138f;
        gs.sleeve_ease_m = 0.0095f;
        gs.chest_bridge_01 = 0.94f;
        break;
      case CharacterOutfitPreset::KlaraWatchmaker1910:
      case CharacterOutfitPreset::FriedrichRegencyCoat1810:
        gs.sleeve_min_y_h = 0.880f;
        gs.y_top_h = 1.445f;
        gs.y_bottom_h = 0.985f;
        gs.offset_m = 0.0068f;
        gs.sleeve_ease_m = 0.0075f;
        gs.waist_flare_m = 0.003f;
        gs.hem_flare_m = 0.003f;
        gs.collar_style = CollarStyle::StandingStormCollar;
        gs.collar_height_m = 0.036f;
        gs.collar_clearance_m = 0.0055f;
        break;
      case CharacterOutfitPreset::LinaClimberHarness:
        // Fitted olive ribbed climber racerback tank top (#09/#16)
        gs.sleeve_min_y_h = 2.0f;
        gs.racerback_tank = true;
        gs.v_neck = true; gs.v_neck_depth_m = 0.056f;
        gs.y_top_h = 1.44f; gs.y_bottom_h = 0.965f;
        gs.offset_m = 0.0056f; gs.chest_bridge_01 = 0.42f;
        gs.waist_flare_m = 0.002f; gs.hem_flare_m = 0.002f;
        break;
      case CharacterOutfitPreset::KiraSkaterBlack:
        // Fitted black sleeveless athletic crop top exposing midriff & navel (#10/#21/#22)
        gs.sleeve_min_y_h = 2.0f;
        gs.racerback_tank = true;
        gs.v_neck = true; gs.v_neck_depth_m = 0.044f;
        gs.y_top_h = 1.44f; gs.y_bottom_h = 1.135f;
        gs.offset_m = 0.0054f; gs.chest_bridge_01 = 0.36f;
        gs.waist_flare_m = 0.002f; gs.hem_flare_m = 0.002f;
        break;
      case CharacterOutfitPreset::KiraDenimHalter:
        // Phase K3/K20 Crisp white deep-scoop 2x2 ribbed tie-front cotton halter crop top showing natural sunlit midriff!
        gs.sleeve_min_y_h = 2.0f;
        gs.halter_crop = true;
        gs.v_neck = false;
        gs.y_top_h = 1.455f; gs.y_bottom_h = 1.178f;
        gs.offset_m = 0.0052f; gs.chest_bridge_01 = 0.28f;
        gs.waist_flare_m = 0.001f; gs.hem_flare_m = 0.001f;
        break;
      case CharacterOutfitPreset::KiraCargoMiniSkirt:
        // Sage sports bralette crop top worn under open cropped hoodie (#12)
        gs.sleeve_min_y_h = 2.0f;
        gs.racerback_tank = true;
        gs.v_neck = true; gs.v_neck_depth_m = 0.062f;
        gs.y_top_h = 1.435f; gs.y_bottom_h = 1.155f;
        gs.offset_m = 0.0052f; gs.chest_bridge_01 = 0.30f;
        gs.waist_flare_m = 0.001f; gs.hem_flare_m = 0.001f;
        break;
      case CharacterOutfitPreset::KiraSupSwimBarefoot:
        // Crisp white athletic two-piece bikini top (#23 SUP paddleboard)
        gs.sleeve_min_y_h = 2.0f;
        gs.halter_crop = true;
        gs.v_neck = true; gs.v_neck_depth_m = 0.095f;
        gs.y_top_h = 1.43f; gs.y_bottom_h = 1.175f;
        gs.offset_m = 0.0044f; gs.chest_bridge_01 = 0.22f;
        gs.waist_flare_m = 0.0f; gs.hem_flare_m = 0.0f;
        break;
      case CharacterOutfitPreset::HannahAthleticLeggings:
      case CharacterOutfitPreset::HannahTrailRunner:
        // Deep navy sleeveless athletic racerback tank (#17/#18)
        gs.sleeve_min_y_h = 2.0f;
        gs.racerback_tank = true;
        gs.v_neck = true; gs.v_neck_depth_m = 0.052f;
        gs.y_top_h = 1.44f; gs.y_bottom_h = 0.96f;
        gs.offset_m = 0.0062f; gs.chest_bridge_01 = 0.56f;
        gs.waist_flare_m = 0.006f; gs.hem_flare_m = 0.008f;
        break;
      case CharacterOutfitPreset::HannahPleatedSkirt:
        // Soft sage casual summer crewneck short-sleeve tee (#20)
        gs.sleeve_min_y_h = 1.24f;
        gs.y_top_h = 1.45f; gs.y_bottom_h = 0.985f;
        gs.offset_m = 0.0074f; gs.sleeve_ease_m = 0.0075f;
        gs.chest_bridge_01 = 0.72f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.007f;
        break;
      case CharacterOutfitPreset::HannahSonnenfestDenim:
        // Dedicated tailored ribbed white summer crop tank built below via `emit_sonnenfest_ribbed_crop_tank`.
        break;
      case CharacterOutfitPreset::BanditBalaclavaRig:
      case CharacterOutfitPreset::BanditHoodedDuster:
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        gs.sleeve_min_y_h = 0.875f;
        gs.y_top_h = 1.45f; gs.y_bottom_h = 0.975f;
        gs.offset_m = 0.0078f; gs.sleeve_ease_m = 0.0075f;
        gs.waist_flare_m = 0.003f; gs.hem_flare_m = 0.003f;
        gs.collar_style = CollarStyle::StandingStormCollar;
        gs.collar_height_m = 0.044f; gs.collar_clearance_m = 0.007f;
        break;
      default:
        break;
    }

    if (outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
        outfit == CharacterOutfitPreset::HannahNavySwimsuit) {
      // Dedicated SOTA one-piece athletic swimsuit (Marching-Triangles exact U-scoop, straps,
      // armholes, inguinal diagonal leg cut, continuous 8.5 mm folded elastic binding & side seams!).
      emit_hannah_white_swimsuit(base_mesh, sub, na, h_scale);
      // Remove external unclothed perineal/genital overlays covered cleanly by the one-piece gusset!
      std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
        return p.name == "Skin_IntegumentPerineal" || p.name == "Adipose_PerinealGenital";
      });
    } else if (outfit == CharacterOutfitPreset::HannahWhiteUnderwear) {
      // Dedicated matching white cotton-elastane European soft bralette (`garment_bralette.h`):
      // 18 mm ribbed underband in IMF, smooth V-scoop cups, 9 mm shoulder straps & double-lined cotton cups!
      base_mesh.material = BoneMaterialKind::ClothLayer0Cotton;
      emit_hannah_white_bralette(base_mesh, skel, sub, na, h_scale);
    } else if (outfit == CharacterOutfitPreset::HannahSonnenfestDenim) {
      // Dedicated tailored ribbed white summer scoop-neck crop tank (`garment_sonnenfest_denim.h`):
      // Mesh-level `ClothLayer1Shirt` gives lightweight summer-cotton XPBD stiffness while per-vertex
      // `ClothLayer1Knit` preserves knit rib shading and suppresses woven button-placket sculpting!
      base_mesh.material = BoneMaterialKind::ClothLayer1Shirt;
      emit_sonnenfest_ribbed_crop_tank(base_mesh, skel, sub, na, h_scale);
    } else {
      append_draped_garment(base_mesh, sub, na, gs, h_scale);
    }

    // Mid-Layer 1: Anna Hartmann's slate-grey Tafel canvas apron OVER her cream blouse and UNDER her open cardigan!
    if (outfit == CharacterOutfitPreset::AnnaTafelCardiganApron) {
      GarmentSpec ap{};
      ap.apron_bib_cut = true;
      ap.y_bottom_h = 0.68f;
      ap.y_top_h = 1.36f;
      ap.offset_m = 0.0145f;
      ap.chest_bridge_01 = 0.98f;
      ap.hang_stiffness = 0.998f;
      ap.waist_flare_m = 0.016f;
      ap.hem_flare_m = 0.022f;
      ap.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
      append_draped_garment(base_mesh, sub, na, ap, h_scale);
    }

    // Mid-Layer 2: Doc's charcoal-brown herringbone tweed waistcoat strictly tucked INSIDE his long navy coat!
    if (outfit == CharacterOutfitPreset::DocPhysicianCoatWaistcoat) {
      GarmentSpec ws{};
      ws.y_bottom_h = 0.95f;
      ws.y_top_h = 1.44f;
      ws.sleeve_min_y_h = 2.0f;
      ws.v_neck = true; ws.v_neck_depth_m = 0.138f;
      ws.offset_m = 0.0122f;
      ws.chest_bridge_01 = 0.88f;
      ws.hang_stiffness = 0.988f;
      ws.waist_flare_m = 0.005f;
      ws.hem_flare_m = 0.004f;
      ws.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
      append_draped_garment(base_mesh, sub, na, ws, h_scale);
    }

    if (!base_mesh.positions.empty()) {
      res.total_vertices_added += base_mesh.positions.size() / 3u;
      res.total_triangles_added += base_mesh.indices.size() / 3u;
      ++res.layers_built;
    }
  }

  // ============================================================================================
  // 2. `Clothing_LowerLayer` — Trousers, Shorts, Fitted Leggings, Bikini Bottoms & TRUE 3D Skirts!
  // ============================================================================================
  if (opt.include_lower_layer && outfit != CharacterOutfitPreset::HannahWhiteSwimsuit &&
      outfit != CharacterOutfitPreset::HannahNavySwimsuit) {
    low_mesh.fma_id = "BS_CLOTH_LOWER";
    low_mesh.name = "Clothing_LowerLayer";
    low_mesh.material = BoneMaterialKind::ClothLayer2Trousers;
    low_mesh.hounsfield_units = -380.0f;

    if (outfit == CharacterOutfitPreset::KlaraWatchmaker1910) {
      // True full-length flared 1910 Edwardian ankle wool skirt (`#07` Klara, free XPBD hem drape!)
      SkirtSpec sk{};
      sk.y_waist_h = 1.015f; sk.y_hem_h = 0.145f;
      sk.offset_m = 0.0135f; sk.hem_flare_m = 0.105f;
      sk.hang_curtain = 0.997f;
      sk.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
      emit_draped_skirt(low_mesh, sub, sk, h_scale);
    } else if (outfit == CharacterOutfitPreset::KiraCargoMiniSkirt) {
      // Khaki utility cargo mini skirt w/ twin thigh snap pockets (`#12` Kira!)
      SkirtSpec sk{};
      sk.y_waist_h = 1.005f; sk.y_hem_h = 0.635f;
      sk.offset_m = 0.0105f; sk.hem_flare_m = 0.026f;
      sk.hang_curtain = 0.992f;
      sk.emit_cargo_pockets = true;
      sk.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
      emit_draped_skirt(low_mesh, sub, sk, h_scale);
    } else if (outfit == CharacterOutfitPreset::HannahPleatedSkirt) {
      // Crisp white 20-pleat knee-length summer skirt (`#20` Hannah!)
      SkirtSpec sk{};
      sk.y_waist_h = 1.015f; sk.y_hem_h = 0.560f;
      sk.offset_m = 0.0110f; sk.hem_flare_m = 0.058f;
      sk.hang_curtain = 0.995f;
      sk.pleat_count = 20; sk.pleat_depth_m = 0.0115f;
      sk.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
      emit_draped_skirt(low_mesh, sub, sk, h_scale);
    } else if (outfit == CharacterOutfitPreset::HannahSonnenfestDenim) {
      // Dedicated authentic fitted 5-pocket washed-indigo denim mini-skirt (`garment_sonnenfest_denim.h`):
      // 38 mm waistband, 5 belt loops, brass top button, J-fly, scoop + watch + rear patch pockets & gold stitch!
      emit_sonnenfest_denim_skirt(low_mesh, sub, h_scale);
    } else if (outfit == CharacterOutfitPreset::HannahWhitePanties ||
               outfit == CharacterOutfitPreset::HannahWhiteUnderwear) {
      // Dedicated SOTA White Cotton-Elastane European-Cut Briefs/Panties (`garment_panties.h`):
      // low-to-mid-rise waist, 14 mm flat ribbed elastic band, 8 mm flush-seated rolled leg bindings,
      // bridged gluteal cleft, and double-lined internal cotton gusset (`ClothLayer0Cotton` 188u)!
      low_mesh.material = BoneMaterialKind::ClothLayer0Cotton;
      emit_hannah_white_panties(low_mesh, sub, h_scale);
    } else {
      GarmentSpec ls{};
      ls.is_lower_garment = true;
      ls.y_top_h = 1.035f;
      ls.y_bottom_h = 0.125f;
      ls.offset_m = 0.0120f;
      ls.fold_amp_m = 0.0032f;
      ls.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
      if (outfit == CharacterOutfitPreset::LukasCouncilCoat) {
        // Trim tailored wool work trousers clearing relaxed hands cleanly on side profiles
        ls.offset_m = 0.0076f;
        ls.fold_amp_m = 0.0022f;
      } else if (outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest) {
        // Crisp white cotton medical scrub trousers matching Reference Photos 1 & 2 (elastic drawstring waist, natural fold relief!)
        ls.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
        ls.offset_m = 0.0108f;
        ls.fold_amp_m = 0.0066f;
        ls.emit_waistband_hardware = false;
      } else if (outfit == CharacterOutfitPreset::KiraSkaterBlack ||
          outfit == CharacterOutfitPreset::KiraDenimHalter) {
        // High-waisted frayed denim cutoff shorts (`#10/#11/#21/#22`) with raw white cotton fringe threads!
        ls.y_top_h = 1.020f; ls.y_bottom_h = 0.720f;
        ls.offset_m = 0.0082f; ls.fold_amp_m = 0.0022f;
        ls.frayed_denim_hem = true;
      } else if (outfit == CharacterOutfitPreset::HannahTrailRunner) {
        // Lightweight athletic white running shorts (`#18`)
        ls.y_top_h = 1.015f; ls.y_bottom_h = 0.700f;
        ls.offset_m = 0.0095f; ls.fold_amp_m = 0.0028f;
      } else if (outfit == CharacterOutfitPreset::HannahAthleticLeggings) {
        // Snug white full-length compression athletic leggings (`#17`)
        ls.y_top_h = 1.025f; ls.y_bottom_h = 0.115f;
        ls.offset_m = 0.0052f; ls.fold_amp_m = 0.0008f;
        ls.fitted_leggings = true;
      } else if (outfit == CharacterOutfitPreset::KiraSupSwimBarefoot) {
        // Contoured athletic bikini bottom (`#23` SUP)
        ls.y_top_h = 0.970f; ls.y_bottom_h = 0.780f;
        ls.offset_m = 0.0044f; ls.fold_amp_m = 0.0004f;
        ls.bikini_bottom = true;
      } else if (outfit == CharacterOutfitPreset::SabineLookoutParkaBraid) {
        // Matte dark charcoal-slate technical outdoor trekking trousers (straight cuffs resting over hiking boots)
        ls.y_top_h = 1.035f;
        ls.y_bottom_h = 0.150f;
        ls.offset_m = 0.0128f;
        ls.fold_amp_m = 0.0038f;
        ls.hang_stiffness = 0.994f;
        ls.emit_waistband_hardware = false;
        ls.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
      }
      append_draped_garment(low_mesh, sub, na, ls, h_scale);

      // Sabine trekking trousers: angled black-zippered right thigh pocket + articulated knee seams
      if (outfit == CharacterOutfitPreset::SabineLookoutParkaBraid) {
        const uint8_t mat_tr = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
        const uint8_t mat_blk = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
        const uint8_t mat_met = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        std::vector<V3> zip_spine;
        for (int k = 0; k <= 8; ++k) {
          const float u = static_cast<float>(k) / 8.0f;
          const float xh = -0.028f - 0.076f * u;
          const float yh = 0.708f - 0.052f * u;
          const float z = sample_garment_front_z(low_mesh, xh * h_scale, yh * h_scale, h_scale, 0.115f * h_scale) + 0.0022f * h_scale;
          zip_spine.push_back({xh * h_scale, yh * h_scale, z});
        }
        // Recessed dark pocket welt rim + crisp matte black zipper track + brushed pull tab
        emit_tube(low_mesh, zip_spine, 0.0032f * h_scale, 0.0056f * h_scale, 6, false, mat_tr, 14u, 0.68f, true);
        emit_tube(low_mesh, zip_spine, 0.0016f * h_scale, 0.0020f * h_scale, 6, false, mat_blk, 14u, 0.42f, true);
        const V3 zp_tab = zip_spine.front() + V3{0.004f * h_scale, -0.008f * h_scale, 0.0038f * h_scale};
        emit_box(low_mesh, zp_tab, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.0038f * h_scale, 0.0095f * h_scale, 0.0022f * h_scale}, mat_met, 14u, 0.68f);
        // Articulated stitched knee panel ribs on both legs
        for (float sx : {-1.0f, 1.0f}) {
          for (float ky : {0.530f, 0.440f}) {
            std::vector<V3> kne;
            for (int k = 0; k <= 6; ++k) {
              const float u = static_cast<float>(k) / 6.0f;
              const float xh = sx * (0.032f + 0.088f * u);
              const float yh = ky - 0.008f * std::sin(u * kPi);
              const float z = sample_garment_front_z(low_mesh, xh * h_scale, yh * h_scale, h_scale, 0.095f * h_scale) + 0.0012f * h_scale;
              kne.push_back({xh * h_scale, yh * h_scale, z});
            }
            emit_tube(low_mesh, kne, 0.0018f * h_scale, 0.0030f * h_scale, 6, false, mat_tr, sx > 0.0f ? 16u : 17u, 0.74f, true);
          }
        }
      }
    }

    if (!low_mesh.positions.empty()) {
      // Remove external unclothed perineal/genital surface overlays when covered by lower garments
      // (guarantees ZERO genital poke-through on denim jeans / scrub trousers in BS_EDITION=FULL!)
      std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
        return p.name == "Skin_IntegumentPerineal" || p.name == "Adipose_PerinealGenital";
      });
      res.total_vertices_added += low_mesh.positions.size() / 3u;
      res.total_triangles_added += low_mesh.indices.size() / 3u;
      ++res.layers_built;
    }
  }

  // ============================================================================================
  // 3. `Clothing_OuterLayer` — Tailored Coats, Jackets, Parkas, Hoodies, Vests & Chunky Cardigan
  // ============================================================================================
  if (opt.include_outer_layer) {
    out_mesh.fma_id = "BS_CLOTH_OUTER";
    out_mesh.name = "Clothing_OuterLayer";
    out_mesh.material = BoneMaterialKind::ClothLayer0Heavy;
    out_mesh.hounsfield_units = -360.0f;

    GarmentSpec os{};
    os.offset_m = 0.0175f;
    os.sleeve_ease_m = 0.0145f;
    os.chest_bridge_01 = 0.94f;
    os.hang_stiffness = 0.996f;
    os.waist_flare_m = 0.018f;
    os.hem_flare_m = 0.022f;
    os.fold_amp_m = 0.0036f;
    os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);

    bool emit_outer = true;
    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat:
        // Trim tailored European boiled-wool work coat (hem 0.855 clears thumb cleanly on side profiles!)
        os.y_bottom_h = 0.855f; os.y_top_h = 1.492f; os.sleeve_min_y_h = 0.896f;
        os.open_front = true; os.front_gap_m = 0.068f;
        os.offset_m = 0.0132f; os.sleeve_ease_m = 0.0052f;
        os.waist_flare_m = 0.007f; os.hem_flare_m = 0.010f;
        os.fold_amp_m = 0.0056f;
        os.emit_cuff_band = true;
        os.emit_lapel_buttons = true;
        os.button_ao_01 = 0.68f;  // Matte dark charcoal-navy horn coat buttons matching Reference Photo 1!
        os.straight_placket = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.044f; os.collar_clearance_m = 0.0070f;
        break;
      case CharacterOutfitPreset::ArtjomMechanicVest:
        os.y_bottom_h = 0.89f; os.y_top_h = 1.47f; os.sleeve_min_y_h = 1.06f;
        os.open_front = true; os.front_gap_m = 0.040f;
        os.offset_m = 0.0165f; os.sleeve_ease_m = 0.0135f;
        os.rolled_cuff_ring = true;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.044f; os.collar_clearance_m = 0.015f;
        break;
      case CharacterOutfitPreset::KemalGarageCoveralls:
        emit_outer = false;
        break;
      case CharacterOutfitPreset::MarekWarehouseQuilted:
        os.y_bottom_h = 0.90f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.036f;
        os.offset_m = 0.0205f;
        os.collar_style = CollarStyle::StandingStormCollar;
        os.collar_height_m = 0.042f; os.collar_clearance_m = 0.017f;
        break;
      case CharacterOutfitPreset::AnnaTafelCardiganApron:
        // Warm mustard-terracotta chunky knit cardigan (`ClothLayer0Cotton = 188u` reads `uClothColor0`!)
        // draped OPEN outside her cream blouse AND slate-grey Tafel apron!
        os.y_bottom_h = 0.78f; os.y_top_h = 1.478f; os.sleeve_min_y_h = 0.87f;
        os.open_front = true; os.front_gap_m = 0.092f;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton);
        os.offset_m = 0.0235f; os.sleeve_ease_m = 0.0155f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.028f;
        os.collar_style = CollarStyle::DrapedShawlCollar;
        os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::TimurRadioHoodieRig:
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton);
        os.offset_m = 0.0175f; os.sleeve_ease_m = 0.0165f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.056f; os.collar_clearance_m = 0.015f;
        os.hood_drawstrings = true;
        break;
      case CharacterOutfitPreset::HannahSurgeonScrubsVest:
        // Phase H25/H41/H58/H60 Tailored Slim Slate-Navy Surgical Trauma Vest: 20.0 mm outer clearance clears the
        // 9.4 mm white scrub + XPBD air-loft cleanly with zero pre-solve interpenetration & zero back-panel buckling!
        os.y_bottom_h = 0.978f; os.y_top_h = 1.456f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.064f;
        os.straight_placket = true;
        os.offset_m = 0.0200f;
        os.fold_amp_m = 0.0014f;
        os.chest_bridge_01 = 0.95f; os.hang_stiffness = 0.997f;
        os.waist_flare_m = 0.0f; os.hem_flare_m = 0.0f;
        break;
      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
        os.y_bottom_h = 0.60f; os.y_top_h = 1.485f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.068f;
        os.offset_m = 0.0260f; os.sleeve_ease_m = 0.0170f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.032f;
        os.emit_lapel_buttons = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.054f; os.collar_clearance_m = 0.019f;
        break;
      case CharacterOutfitPreset::JonasArcticParkaKnit:
        os.y_bottom_h = 0.72f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = true; os.front_gap_m = 0.062f;
        os.offset_m = 0.0210f; os.sleeve_ease_m = 0.0180f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.028f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.064f; os.collar_clearance_m = 0.019f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);  // Thick cream sherpa fleece collar & hood!
        break;
      case CharacterOutfitPreset::MaximHunterWaxedJacket:
        os.y_bottom_h = 0.85f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.offset_m = 0.0180f; os.sleeve_ease_m = 0.0155f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.048f; os.collar_clearance_m = 0.018f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);  // Waxed corduroy outer collar!
        break;
      case CharacterOutfitPreset::NicoLinemanCopperJacket:
        os.y_bottom_h = 0.86f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.87f;
        os.open_front = false;
        os.offset_m = 0.0180f; os.sleeve_ease_m = 0.0160f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.052f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::LeonCharcoalAnorak:
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.offset_m = 0.0175f; os.sleeve_ease_m = 0.0160f;
        os.collar_style = CollarStyle::StandingStormCollar;
        os.collar_height_m = 0.068f; os.collar_clearance_m = 0.014f;  // Iconic tall structured storm collar!
        break;
      case CharacterOutfitPreset::KatjaTraumaScrubs:
        emit_outer = false;
        break;
      case CharacterOutfitPreset::HannesElectricianApron:
        // Heavy weathered saddle-brown leather electrician bib apron worn over rolled plaid flannel!
        os.apron_bib_cut = true;
        os.y_bottom_h = 0.64f; os.y_top_h = 1.38f;
        os.offset_m = 0.0170f;
        os.chest_bridge_01 = 0.98f; os.hang_stiffness = 0.998f;
        os.waist_flare_m = 0.018f; os.hem_flare_m = 0.024f;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
        break;
      case CharacterOutfitPreset::MalikFpvTechVest:
        os.y_bottom_h = 0.91f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.056f;
        os.offset_m = 0.0185f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.036f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::OlafBrawlerLeatherVest:
        os.y_bottom_h = 0.92f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.068f;
        os.offset_m = 0.0175f;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
        break;
      case CharacterOutfitPreset::SabineLookoutParkaBraid:
        // Open stone-taupe/greige technical hooded shell parka (worn wide open showing oatmeal knit + binoculars!)
        os.y_bottom_h = 0.805f; os.y_top_h = 1.485f; os.sleeve_min_y_h = 0.895f;
        os.open_front = true; os.front_gap_m = 0.090f; os.straight_placket = true;
        os.offset_m = 0.0215f; os.sleeve_ease_m = 0.0165f;
        os.chest_bridge_01 = 0.93f; os.hang_stiffness = 0.994f;
        os.waist_flare_m = 0.015f; os.hem_flare_m = 0.020f;
        os.fold_amp_m = 0.0036f;
        os.emit_cuff_band = true; os.emit_lapel_buttons = false;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.038f; os.collar_clearance_m = 0.012f;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
        break;
      case CharacterOutfitPreset::JensWaxedFieldJacket:
        os.y_bottom_h = 0.84f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = true; os.front_gap_m = 0.058f;
        os.offset_m = 0.0190f; os.sleeve_ease_m = 0.0160f;
        os.emit_lapel_buttons = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.048f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::IngaPoliceTactical:
        // Fitted matte-black sleeveless tactical MOLLE vest over navy Polizei uniform shirt
        os.y_bottom_h = 0.96f; os.y_top_h = 1.44f; os.sleeve_min_y_h = 2.0f;
        os.open_front = false;
        os.offset_m = 0.0195f;
        os.chest_bridge_01 = 0.96f;
        break;
      case CharacterOutfitPreset::ViktorArcticParka:
        // Heavy sand-cream winter parka with warm shearling hood collar
        os.y_bottom_h = 0.74f; os.y_top_h = 1.49f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.022f;
        os.offset_m = 0.0255f; os.sleeve_ease_m = 0.0195f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.028f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.068f; os.collar_clearance_m = 0.020f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        break;
      case CharacterOutfitPreset::MartaHunterFleece:
        // Cream shearling/fleece sleeveless hunter vest worn open over olive plaid flannel
        os.y_bottom_h = 0.90f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.054f;
        os.offset_m = 0.0195f;
        os.collar_style = CollarStyle::StandingStormCollar;
        os.collar_height_m = 0.040f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::DamirOutcastLeather:
        // Distressed maroon-brown biker leather jacket worn open with notched collar
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.062f;
        os.offset_m = 0.0180f; os.sleeve_ease_m = 0.0145f;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.050f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::MeiLinUndergroundScrubs:
        // Open stone-gray utility field jacket draped over seafoam surgical scrubs
        os.y_bottom_h = 0.80f; os.y_top_h = 1.482f; os.sleeve_min_y_h = 0.86f;
        os.open_front = true; os.front_gap_m = 0.074f;
        os.offset_m = 0.0235f; os.sleeve_ease_m = 0.0165f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.048f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::KarlHeinzHazardCoat:
        // Heavy dark-charcoal bunker/firefighter coat over chunky gray knit sweater
        os.y_bottom_h = 0.78f; os.y_top_h = 1.485f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.056f;
        os.offset_m = 0.0225f; os.sleeve_ease_m = 0.0175f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.052f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::KlaraWatchmaker1910:
        // Tailored 1910 burgundy Edwardian wool bodice jacket (buttons down center)
        os.y_bottom_h = 0.85f; os.y_top_h = 1.480f; os.sleeve_min_y_h = 0.87f;
        os.open_front = true; os.front_gap_m = 0.020f;
        os.offset_m = 0.0175f; os.sleeve_ease_m = 0.0145f;
        os.emit_lapel_buttons = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.044f; os.collar_clearance_m = 0.015f;
        break;
      case CharacterOutfitPreset::FriedrichRegencyCoat1810:
        // Long tailored 1810 Prussian-navy Regency double-breasted frock coat
        os.y_bottom_h = 0.56f; os.y_top_h = 1.490f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.052f;
        os.offset_m = 0.0205f; os.sleeve_ease_m = 0.0150f;
        os.waist_flare_m = 0.016f; os.hem_flare_m = 0.036f;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.062f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::KiraCargoMiniSkirt:
        // Open cropped oatmeal zip hoodie worn over sage bralette (#12 Kira!)
        os.y_bottom_h = 1.08f; os.y_top_h = 1.475f; os.sleeve_min_y_h = 0.88f;
        os.open_front = true; os.front_gap_m = 0.072f;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton);
        os.offset_m = 0.0155f; os.sleeve_ease_m = 0.0155f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.050f; os.collar_clearance_m = 0.014f;
        break;
      case CharacterOutfitPreset::BanditBalaclavaRig:
        // Tactical charcoal combat jacket (#14 Bandit Enforcer) + full-face black balaclava!
        os.y_bottom_h = 0.86f; os.y_top_h = 1.482f; os.sleeve_min_y_h = 0.855f;
        os.open_front = false;
        os.offset_m = 0.0190f; os.sleeve_ease_m = 0.0160f;
        os.collar_style = CollarStyle::StandingStormCollar;
        os.collar_height_m = 0.054f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::BanditHoodedDuster:
        // Weathered olive-taupe long hooded duster coat (#14 Bandit Stalker) w/ pulled-up hood!
        os.y_bottom_h = 0.54f; os.y_top_h = 1.488f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.044f;
        os.offset_m = 0.0215f; os.sleeve_ease_m = 0.0170f;
        os.waist_flare_m = 0.024f; os.hem_flare_m = 0.042f;
        break;
      case CharacterOutfitPreset::LinaClimberHarness:
      case CharacterOutfitPreset::KiraSkaterBlack:
      case CharacterOutfitPreset::KiraDenimHalter:
      case CharacterOutfitPreset::KiraSupSwimBarefoot:
      case CharacterOutfitPreset::HannahAthleticLeggings:
      case CharacterOutfitPreset::HannahTrailRunner:
      case CharacterOutfitPreset::HannahPleatedSkirt:
      case CharacterOutfitPreset::HannahWhiteSwimsuit:
      case CharacterOutfitPreset::HannahNavySwimsuit:
      case CharacterOutfitPreset::HannahSonnenfestDenim:
      case CharacterOutfitPreset::HannahWhitePanties:
      case CharacterOutfitPreset::HannahWhiteUnderwear:
        emit_outer = false;
        break;
      default:
        break;
    }

    if (emit_outer) {
      append_draped_garment(out_mesh, sub, na, os, h_scale);

      // Character-specific tailored 3D pockets, gaiter & stitched stripes mounted flush on live outer mesh!
      if (outfit == CharacterOutfitPreset::MalikFpvTechVest || outfit == CharacterOutfitPreset::JensWaxedFieldJacket) {
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.095f, 1.28f, 0.036f, 0.042f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.105f, 1.04f, 0.042f, 0.048f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
        if (outfit == CharacterOutfitPreset::JensWaxedFieldJacket) {
          // Chunky olive ribbed wool knit neck snood/scarf wrapped warmly around Jens's neck!
          GarmentSpec snood{};
          snood.collar_style = CollarStyle::StandingStormCollar;
          snood.collar_height_m = 0.068f;
          snood.collar_clearance_m = 0.013f;
          snood.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
          emit_tailored_collar(out_mesh, na, snood, h_scale);
        }
      } else if (outfit == CharacterOutfitPreset::MaximHunterWaxedJacket) {
        // Inner dark charcoal ribbed wool neck gaiter hugging Maxim's neck inside the corduroy jacket collar!
        GarmentSpec gaiter{};
        gaiter.collar_style = CollarStyle::StandingStormCollar;
        gaiter.collar_height_m = 0.060f;
        gaiter.collar_clearance_m = 0.008f;
        gaiter.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        emit_tailored_collar(out_mesh, na, gaiter, h_scale);
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.092f, 1.28f, 0.036f, 0.044f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearLeather));
        }
      } else if (outfit == CharacterOutfitPreset::ArtjomMechanicVest) {
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.102f, 1.29f, 0.036f, 0.044f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
      } else if (outfit == CharacterOutfitPreset::LukasCouncilCoat) {
        // Open-top mitered work-coat chest pocket aligned directly below Union shield (`0.136, 1.294`) + twin hip pockets!
        emit_patch_pocket(out_mesh, out_mesh, 0.134f, 1.196f, 0.044f, 0.050f, h_scale, os.primary_mat, 0u, false);
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.122f, 0.955f, 0.046f, 0.052f, h_scale, os.primary_mat, 0u, false);
        }
      } else if (outfit == CharacterOutfitPreset::SabineLookoutParkaBraid) {
        // Sabine stone-taupe technical hooded shell parka: open hip welt pockets, slate-grey inner lapel facing (ao 0.50)
        // + silver-grey zipper tracks & bottom pull tab, slate storm-hood lining rim, upper-back yoke seam, velcro cuff
        // tabs, circular left-upper-sleeve patch, and hem drawcord!
        const uint8_t m_pk = os.primary_mat, m_met = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        const uint8_t m_blk = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
        auto back_z = [&](float xh, float yh) -> float {
          float best = 1e9f;
          const size_t nv = out_mesh.positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float vx = out_mesh.positions[i * 3u], vy = out_mesh.positions[i * 3u + 1u], vz = out_mesh.positions[i * 3u + 2u];
            if (vz < -0.02f * h_scale && std::fabs(vx - xh * h_scale) <= 0.018f * h_scale &&
                std::fabs(vy - yh * h_scale) <= 0.018f * h_scale) best = std::min(best, vz);
          }
          return (best < 1e8f) ? best : -0.135f * h_scale;
        };
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.132f, 0.955f, 0.032f, 0.044f, h_scale, m_pk, 0u, false);
          std::vector<V3> zip_sp, face_p, face_n;
          constexpr int kZF = 14;
          for (int k = 0; k <= kZF; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kZF), yh = 0.818f + u * 0.618f;
            const float gap = os.front_gap_m * (0.92f + 0.12f * smoothstep01(1.38f, 0.92f, yh));
            const float zx = sx * (gap - 0.0025f) * h_scale;
            const float zz = sample_garment_front_z(out_mesh, zx, yh * h_scale, h_scale, 0.138f * h_scale);
            zip_sp.push_back({zx, yh * h_scale, zz + 0.0036f * h_scale});
            const float fA = sx * (gap + 0.003f) * h_scale, fB = sx * (gap + 0.028f) * h_scale;
            const float zm = sample_garment_front_z(out_mesh, sx * (gap + 0.015f) * h_scale, yh * h_scale, h_scale, zz);
            const V3 nF = norm3({-sx * 0.28f, 0.0f, 0.96f});
            face_p.push_back({fA, yh * h_scale, sample_garment_front_z(out_mesh, fA, yh * h_scale, h_scale, zm) + 0.0022f * h_scale});
            face_p.push_back({fB, yh * h_scale, sample_garment_front_z(out_mesh, fB, yh * h_scale, h_scale, zm) + 0.0022f * h_scale});
            face_n.push_back(nF); face_n.push_back(nF);
          }
          if (sx < 0.0f) for (int k = 0; k <= kZF; ++k) std::swap(face_p[static_cast<size_t>(k * 2)], face_p[static_cast<size_t>(k * 2 + 1)]);
          emit_thick_cloth_sheet(out_mesh, face_p, face_n, 1, kZF, 0.0020f * h_scale, m_pk, 2u, 0.50f, 0.46f, false);
          emit_tube(out_mesh, zip_sp, 0.0018f * h_scale, 0.0052f * h_scale, 6, false, m_pk, 2u, 0.86f, true);
          emit_tube(out_mesh, zip_sp, 0.0014f * h_scale, 0.0020f * h_scale, 6, false, m_met, 2u, 0.70f, true);
        }
        {
          const float pzx = (os.front_gap_m * 0.96f + 0.002f) * h_scale, pzy = 0.818f * h_scale;
          const float pzz = sample_garment_front_z(out_mesh, pzx, pzy, h_scale, 0.145f * h_scale) + 0.0055f * h_scale;
          emit_box(out_mesh, {pzx, pzy, pzz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.0040f * h_scale, 0.0070f * h_scale, 0.0024f * h_scale}, m_met, 2u, 0.70f);
          emit_box(out_mesh, {pzx, pzy - 0.019f * h_scale, pzz + 0.0008f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                   {0.0026f * h_scale, 0.0155f * h_scale, 0.0014f * h_scale}, m_met, 2u, 0.74f);
          constexpr int kHU = 16, kHV = 3;
          std::vector<V3> hp(static_cast<size_t>((kHU + 1) * (kHV + 1))), hn(hp.size());
          for (int r = 0; r <= kHV; ++r) {
            const float fv = static_cast<float>(r) / static_cast<float>(kHV);
            for (int c = 0; c <= kHU; ++c) {
              const float fu = static_cast<float>(c) / static_cast<float>(kHU), ang = 0.56f * kPi + fu * 0.88f * kPi;
              const float sa = std::sin(ang), ca = std::cos(ang), rad = (0.016f + 0.013f * fv) * h_scale;
              const size_t k = static_cast<size_t>(r * (kHU + 1) + c);
              hp[k] = {na.cx + sa * (na.rx + rad), na.y_base + (0.006f + 0.036f * fv - 0.014f * fv * fv) * h_scale,
                       na.cz + ca * (na.rz + rad * 1.15f)};
              hn[k] = norm3({sa, 0.25f, ca});
            }
          }
          emit_thick_cloth_sheet(out_mesh, hp, hn, kHU, kHV, 0.0034f * h_scale, m_pk, 3u, 0.50f, 0.46f, false);
          std::vector<V3> yoke, hem_c;
          for (int k = 0; k <= 12; ++k) {
            const float u = static_cast<float>(k) / 12.0f, xh = -0.148f + 0.296f * u, yh = 1.292f - 0.010f * std::sin(u * kPi);
            yoke.push_back({xh * h_scale, yh * h_scale, back_z(xh, yh) - 0.0020f * h_scale});
          }
          emit_tube(out_mesh, yoke, 0.0022f * h_scale, 0.0034f * h_scale, 6, false, m_pk, 2u, 0.76f, true);
          for (int k = 0; k <= 20; ++k) {
            const float ang = 0.42f * kPi + (static_cast<float>(k) / 20.0f) * 1.16f * kPi;
            V3 bp{std::sin(ang) * 0.165f * h_scale, 0.812f * h_scale, std::cos(ang) * 0.130f * h_scale};
            float bd = 1e9f;
            for (size_t i = 0; i < out_mesh.positions.size() / 3u; ++i) {
              const float px = out_mesh.positions[i * 3u], py = out_mesh.positions[i * 3u + 1u], pz = out_mesh.positions[i * 3u + 2u];
              if (std::fabs(py / h_scale - 0.812f) > 0.018f || std::fabs(px) > 0.215f * h_scale) continue;
              float da = std::fabs(std::atan2(px, pz) - ang);
              if (da > kPi) da = 2.0f * kPi - da;
              if (da < bd) { bd = da; bp = {px * 1.004f, 0.812f * h_scale, pz * 1.004f}; }
            }
            hem_c.push_back(bp);
          }
          emit_tube(out_mesh, hem_c, 0.0024f * h_scale, 0.0044f * h_scale, 6, false, m_pk, 1u, 0.76f, true);
        }
        for (int side = 0; side < 2; ++side) {
          const float sx = (side == 0) ? 1.0f : -1.0f, yt_h = (side == 0) ? 0.908f : 1.255f;
          const float x_lim = (side == 0) ? 0.16f : 0.16f, y_tol = (side == 0) ? 0.022f : 0.068f;
          V3 ctr{}; size_t cnt = 0u;
          for (size_t i = 0; i < out_mesh.positions.size() / 3u; ++i) {
            const float px = out_mesh.positions[i * 3u], py = out_mesh.positions[i * 3u + 1u], pz = out_mesh.positions[i * 3u + 2u];
            if (sx * px < x_lim * h_scale || std::fabs(py - yt_h * h_scale) > y_tol * h_scale) continue;
            if (side == 1 && std::hypot(px - 0.22f * h_scale, pz) > 0.085f * h_scale) continue;
            ctr = ctr + V3{px, py, pz}; ++cnt;
          }
          if (cnt >= 4u) {
            ctr = ctr * (1.0f / static_cast<float>(cnt));
            float rmax = 0.0f;
            const float r_cap = (side == 0) ? 0.070f : 0.068f;
            for (size_t i = 0; i < out_mesh.positions.size() / 3u; ++i) {
              const float px = out_mesh.positions[i * 3u], py = out_mesh.positions[i * 3u + 1u], pz = out_mesh.positions[i * 3u + 2u];
              if (sx * px < x_lim * h_scale || std::fabs(py - yt_h * h_scale) > 0.020f * h_scale) continue;
              const float d = std::hypot(px - ctr.x, pz - ctr.z);
              if (d < r_cap * h_scale) rmax = std::max(rmax, d);
            }
            if (side == 0) {
              const float rc = (rmax > 0.030f * h_scale) ? (rmax + 0.0022f * h_scale) : 0.044f * h_scale;
              const float ba = (sx > 0.0f) ? 0.20f : (kPi - 0.20f);
              std::vector<V3> tab;
              for (int k = 0; k <= 6; ++k) {
                const float a = ba + (static_cast<float>(k) / 6.0f - 0.5f) * 1.75f;
                tab.push_back({ctr.x + std::cos(a) * rc, yt_h * h_scale + 0.002f * h_scale * (1.0f - k / 12.0f), ctr.z + std::sin(a) * rc});
              }
              emit_tube(out_mesh, tab, 0.0020f * h_scale, 0.0085f * h_scale, 6, false, m_pk, 10u, 0.84f, true);
              emit_box(out_mesh, tab[3] + V3{sx * 0.0018f * h_scale, 0.0f, 0.002f * h_scale}, {sx, 0, 0}, {0, 1, 0}, {0, 0, 1},
                       {0.0014f * h_scale, 0.0052f * h_scale, 0.0048f * h_scale}, m_blk, 10u, 0.45f);
            } else {
              const V3 np = norm3({0.90f, 0.0f, 0.42f});
              const V3 pc = ctr + np * ((rmax > 0.025f * h_scale ? rmax : 0.052f * h_scale) + 0.0018f * h_scale);
              emit_cylinder(out_mesh, pc, pc + np * (0.0024f * h_scale), 0.019f * h_scale, 0.018f * h_scale, 16, true, m_pk, 8u, 0.66f);
              emit_cylinder(out_mesh, pc + np * (0.0020f * h_scale), pc + np * (0.0032f * h_scale), 0.0145f * h_scale, 0.0138f * h_scale, 14, true, m_pk, 8u, 0.62f);
            }
          }
        }
      } else if (outfit == CharacterOutfitPreset::MarekWarehouseQuilted ||
                 outfit == CharacterOutfitPreset::JonasArcticParkaKnit) {
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.106f, 1.02f, 0.042f, 0.050f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
      } else if (outfit == CharacterOutfitPreset::NicoLinemanCopperJacket) {
        // Razor-sharp stitched 3D faded-yellow high-voltage sleeve bands (ZERO jagged triangle stair-steps!)
        emit_sleeve_hv_stripes(out_mesh, out_mesh, h_scale, static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.095f, 1.27f, 0.036f, 0.042f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
      } else if (outfit == CharacterOutfitPreset::TimurRadioHoodieRig) {
        // Front hoodie kangaroo hand-warmer pocket
        emit_patch_pocket(out_mesh, out_mesh, 0.0f, 0.99f, 0.095f, 0.054f, h_scale, os.primary_mat, 0u);
      } else if (outfit == CharacterOutfitPreset::KarlHeinzHazardCoat) {
        // Dual high-visibility yellow reflective hazard stripes around sleeves & coat chest!
        emit_sleeve_hv_stripes(out_mesh, out_mesh, h_scale, static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
      } else if (outfit == CharacterOutfitPreset::KlaraWatchmaker1910) {
        // Saddle-brown leather multi-pocket watchmaker's waist apron layered over burgundy Edwardian jacket & skirt!
        GarmentSpec wap{};
        wap.apron_bib_cut = true;
        wap.y_bottom_h = 0.68f;
        wap.y_top_h = 1.04f;
        wap.offset_m = 0.0245f;
        wap.chest_bridge_01 = 0.92f;
        wap.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        append_draped_garment(out_mesh, sub, na, wap, h_scale);
      } else if (outfit == CharacterOutfitPreset::FriedrichRegencyCoat1810) {
        // Cream silk Regency cravat/neckcloth folded high at throat inside the Prussian-navy frock coat!
        GarmentSpec cravat{};
        cravat.collar_style = CollarStyle::StandingStormCollar;
        cravat.collar_height_m = 0.064f;
        cravat.collar_clearance_m = 0.011f;
        cravat.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        emit_tailored_collar(out_mesh, na, cravat, h_scale);
      } else if (outfit == CharacterOutfitPreset::ViktorArcticParka ||
                 outfit == CharacterOutfitPreset::JonasArcticParkaKnit) {
        // Phase C2 Volumetric 3D layered fur tufts crowning arctic parka hood collar!
        emit_volumetric_fur_trim(out_mesh, na, h_scale, os.collar_clearance_m, os.collar_height_m,
                                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
      } else if (outfit == CharacterOutfitPreset::BanditBalaclavaRig) {
        // Full-face knitted black balaclava with clean oval ocular eye-slit (#14 Bandit Enforcer)
        emit_headwear(out_mesh, skel, na, h_scale, HeadwearStyle::FullBalaclava,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit));
      } else if (outfit == CharacterOutfitPreset::BanditHoodedDuster) {
        // Knit watch beanie + spacious pulled-up duster hood framing face (#14 Bandit Stalker)
        emit_headwear(out_mesh, skel, na, h_scale, HeadwearStyle::KnitBeanie,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit));
        emit_headwear(out_mesh, skel, na, h_scale, HeadwearStyle::HoodPulledUp, os.primary_mat);
      }
    }

    if (!out_mesh.positions.empty()) {
      res.total_vertices_added += out_mesh.positions.size() / 3u;
      res.total_triangles_added += out_mesh.indices.size() / 3u;
      ++res.layers_built;
    }
  }

  // Reference outer-most surface for flush prop placement!
  const ProceduralBoneMesh& live_chest_ref = !out_mesh.positions.empty() ? out_mesh : base_mesh;

  // ============================================================================================
  // 4. `Clothing_Footwear` — Boots, Skate Sneakers + Striped Crew Socks, Trail Runners, or Barefoot!
  // ============================================================================================
  if (opt.include_footwear) {
    FootwearStyle fw_style = FootwearStyle::HeavyBoots;
    uint8_t fw_upper = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
    uint8_t fw_accent = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
    if (outfit == CharacterOutfitPreset::KiraSupSwimBarefoot ||
        outfit == CharacterOutfitPreset::HannahWhiteSwimsuit ||
        outfit == CharacterOutfitPreset::HannahNavySwimsuit ||
        outfit == CharacterOutfitPreset::HannahWhitePanties ||
        outfit == CharacterOutfitPreset::HannahWhiteUnderwear) {
      fw_style = FootwearStyle::Barefoot;
    } else if (outfit == CharacterOutfitPreset::KiraSkaterBlack ||
               outfit == CharacterOutfitPreset::KiraDenimHalter ||
               outfit == CharacterOutfitPreset::KiraCargoMiniSkirt) {
      fw_style = FootwearStyle::LowTopSneakersWithCrewSocks;
      fw_upper = (outfit == CharacterOutfitPreset::KiraCargoMiniSkirt ||
                  outfit == CharacterOutfitPreset::KiraDenimHalter)
                     ? static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent)
                     : static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
    } else if (outfit == CharacterOutfitPreset::LinaClimberHarness ||
               outfit == CharacterOutfitPreset::HannahAthleticLeggings ||
               outfit == CharacterOutfitPreset::HannahTrailRunner ||
               outfit == CharacterOutfitPreset::HannahPleatedSkirt ||
               outfit == CharacterOutfitPreset::HannahSonnenfestDenim) {
      fw_style = FootwearStyle::TrailRunningShoes;
      fw_upper = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
      if (outfit == CharacterOutfitPreset::HannahSonnenfestDenim) {
        // Keep low-top sneaker laces crisp white while `ClothLayer3Accent` drives warm amber-gold denim topstitching.
        fw_accent = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);
      }
    }

    if (fw_style != FootwearStyle::Barefoot) {
      ProceduralBoneMesh boot_mesh{};
      boot_mesh.fma_id = "BS_CLOTH_BOOTS";
      boot_mesh.name = "Clothing_Footwear";
      boot_mesh.material = BoneMaterialKind::GearLeather;
      boot_mesh.hounsfield_units = -180.0f;

      emit_footwear_variant(boot_mesh, skel, sub, h_scale, fw_style, fw_upper, fw_accent);
      if (outfit == CharacterOutfitPreset::SabineLookoutParkaBraid) {
        const ProceduralBoneMesh* feet = nullptr;
        for (const auto& p : skel.parts) if (p.name == "Skin_Feet" && !p.positions.empty()) { feet = &p; break; }
        const uint8_t m_rub = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
        const uint8_t m_hwk = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        for (int side = 0; side < 2; ++side) {
          const float sx = (side == 0) ? 1.0f : -1.0f;
          const uint8_t jf = (side == 0) ? 18u : 19u;
          V3 fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f};
          if (feet) {
            for (size_t i = 0; i < feet->positions.size() / 3u; ++i) {
              const float x = feet->positions[i * 3u];
              if ((side == 0 && x < 0.0f) || (side == 1 && x >= 0.0f)) continue;
              fmin.x = std::min(fmin.x, x); fmax.x = std::max(fmax.x, x);
              fmin.y = std::min(fmin.y, feet->positions[i * 3u + 1u]); fmax.y = std::max(fmax.y, feet->positions[i * 3u + 1u]);
              fmin.z = std::min(fmin.z, feet->positions[i * 3u + 2u]); fmax.z = std::max(fmax.z, feet->positions[i * 3u + 2u]);
            }
          }
          if (fmin.x > 1e8f) {
            fmin = {sx * 0.10f * h_scale - 0.045f * h_scale, 0.0f, -0.065f * h_scale};
            fmax = {sx * 0.10f * h_scale + 0.045f * h_scale, 0.105f * h_scale, 0.175f * h_scale};
          }
          const float cx = 0.5f * (fmin.x + fmax.x), rx = std::max(0.049f * h_scale, 0.5f * (fmax.x - fmin.x) + 0.0085f * h_scale);
          const float z0 = fmin.z - 0.011f * h_scale, z1 = fmax.z + 0.016f * h_scale;
          const float yg = std::max(0.0f, fmin.y - 0.004f * h_scale), ys = yg + 0.022f * h_scale;
          const float yt = std::max(ys + 0.036f * h_scale, fmin.y + 0.058f * h_scale), yc = std::max(0.156f * h_scale, fmax.y + 0.036f * h_scale);
          emit_cylinder(boot_mesh, {cx, ys + 0.015f * h_scale, z0 + 0.145f * h_scale}, {cx, ys + 0.012f * h_scale, z1 - 0.006f * h_scale},
                        rx * 0.96f, rx * 0.72f, 16, true, m_rub, jf, 0.42f);
          emit_cylinder(boot_mesh, {cx, ys + 0.006f * h_scale, z0 + 0.014f * h_scale}, {cx, ys + 0.068f * h_scale, z0 + 0.018f * h_scale},
                        rx * 0.88f, rx * 0.82f, 14, true, m_rub, jf, 0.44f);
          for (int li = 0; li < 8; ++li) {
            const float a = 2.0f * kPi * static_cast<float>(li) / 8.0f;
            emit_box(boot_mesh, {cx + std::cos(a) * rx * 0.98f, yg + 0.008f * h_scale, 0.5f * (z0 + z1) + std::sin(a) * 0.46f * (z1 - z0)},
                     {std::cos(a), 0, std::sin(a)}, {0, 1, 0}, {-std::sin(a), 0, std::cos(a)},
                     {0.0050f * h_scale, 0.0080f * h_scale, 0.0120f * h_scale}, m_rub, jf, 0.38f);
          }
          for (int li = 0; li < 5; ++li) {
            const float t = static_cast<float>(li) / 4.0f;
            const float ly = (yt + 0.004f * h_scale) + t * (yc - yt - 0.018f * h_scale), lz = (z0 + 0.172f * h_scale) - t * 0.048f * h_scale;
            const float lw = rx * (0.42f - 0.05f * t);
            emit_cylinder(boot_mesh, {cx - lw, ly, lz}, {cx + lw, ly + 0.005f * h_scale, lz - 0.002f * h_scale},
                          0.0026f * h_scale, 0.0026f * h_scale, 6, true, m_rub, jf, 0.66f);
            if (li >= 3) {
              for (float es : {-1.0f, 1.0f}) {
                const V3 hp{cx + es * (lw + 0.003f * h_scale), ly + 0.003f * h_scale, lz + 0.002f * h_scale};
                emit_tube(boot_mesh, {hp + V3{-es * 0.004f * h_scale, 0, 0}, hp + V3{es * 0.005f * h_scale, 0.002f * h_scale, 0},
                                      hp + V3{es * 0.003f * h_scale, -0.005f * h_scale, 0}},
                          0.0018f * h_scale, 0.0018f * h_scale, 6, false, m_hwk, jf, 0.56f, true);
              }
            }
          }
        }
      }
      if (!boot_mesh.positions.empty()) {
        res.total_vertices_added += boot_mesh.positions.size() / 3u;
        res.total_triangles_added += boot_mesh.indices.size() / 3u;
        ++res.layers_built;
        skel.parts.push_back(std::move(boot_mesh));
      }
    }
  }

  // ============================================================================================
  // 5. `Clothing_Props` — Curated 3D Signature Character Props Mounted Flush on Live Garments!
  // ============================================================================================
  if (opt.include_props) {
    ProceduralBoneMesh props{};
    props.fma_id = "BS_CLOTH_PROPS";
    props.name = "Clothing_Props";
    props.material = BoneMaterialKind::GearMetalHardware;
    props.hounsfield_units = 1200.0f;

    emit_character_signature_props(
        props, outfit, skel, sub, na, base_mesh, low_mesh, out_mesh, live_chest_ref, eye_l, eye_r, h_scale, res);
    if (!props.positions.empty()) {
      res.total_vertices_added += props.positions.size() / 3u;
      res.total_triangles_added += props.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(props));
    }
    if (outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest) {
      ProceduralBoneMesh steth{};
      steth.fma_id = "BS_CLOTH_STETHOSCOPE";
      steth.name = "Clothing_HeroStethoscope";
      steth.material = BoneMaterialKind::GearMetalHardware;
      steth.hounsfield_units = 1200.0f;
      emit_hannah_stethoscope(steth, na, base_mesh, out_mesh, live_chest_ref, h_scale, res);
      if (!steth.positions.empty()) {
        res.total_vertices_added += steth.positions.size() / 3u;
        res.total_triangles_added += steth.indices.size() / 3u;
        ++res.layers_built;
        skel.parts.push_back(std::move(steth));
      }
    }
  }

  // Push finalized cloth meshes into skeleton in monotonic base -> lower -> outer order!
  if (!base_mesh.positions.empty()) skel.parts.push_back(std::move(base_mesh));
  if (!low_mesh.positions.empty()) skel.parts.push_back(std::move(low_mesh));
  if (!out_mesh.positions.empty()) skel.parts.push_back(std::move(out_mesh));

  // Phase C1: Anisotropic Multi-Layer XPBD Cloth Physics Draping, Contact, Belt Cinching & Boot Stacking!
  if (opt.enable_cloth_xpbd) {
    if (outfit == CharacterOutfitPreset::HannahWhitePanties) {
      const auto prep = simulate_hannah_panties_xpbd(skel, genome, std::clamp(opt.cloth_xpbd_substeps, 4, 18));
      res.xpbd_layers_simulated = prep.layers_simulated;
      res.xpbd_max_displacement_mm = prep.max_displacement_mm;
    } else if (outfit == CharacterOutfitPreset::HannahWhiteUnderwear) {
      const int ns = std::clamp(opt.cloth_xpbd_substeps, 4, 18);
      const auto brep = simulate_hannah_bralette_xpbd(skel, genome, ns);
      const auto prep = simulate_hannah_panties_xpbd(skel, genome, ns);
      res.xpbd_layers_simulated = brep.layers_simulated + prep.layers_simulated;
      res.xpbd_max_displacement_mm = std::max(brep.max_displacement_mm, prep.max_displacement_mm);
    } else if (outfit == CharacterOutfitPreset::HannahSonnenfestDenim) {
      const auto srep = simulate_sonnenfest_denim_xpbd(skel, genome, std::clamp(opt.cloth_xpbd_substeps, 4, 18));
      res.xpbd_layers_simulated = srep.layers_simulated;
      res.xpbd_max_displacement_mm = srep.max_displacement_mm;
    } else {
      ClothXpbdOptions xopt{};
      xopt.enable_xpbd_draping = true;
      xopt.subdivide_cloth_4x = opt.subdivide_cloth_4x;
      xopt.substeps = std::clamp(opt.cloth_xpbd_substeps, 4, 36);
      xopt.outfit = outfit;
      const auto xrep = simulate_outfit_cloth_xpbd(skel, genome, xopt);
      res.xpbd_layers_simulated = xrep.layers_simulated;
      res.xpbd_max_displacement_mm = xrep.max_displacement_mm;
      if (xrep.subdivided) {
        // Refresh exact vertex/triangle totals after 4x Loop-smoothed cloth shell subdivision
        res.total_vertices_added = 0u;
        res.total_triangles_added = 0u;
        for (const auto& p : skel.parts) {
          if (p.name.rfind("Clothing_", 0) == 0) {
            res.total_vertices_added += p.positions.size() / 3u;
            res.total_triangles_added += p.indices.size() / 3u;
          }
        }
      }
    }
  }

  return res;
}

ClothingAuditReport audit_clothing_and_props(const ProceduralSkeleton& skel) {
  ClothingAuditReport rep{};
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Clothing_", 0) != 0 || p.positions.empty()) continue;
    ++rep.clothing_layer_count;
    if (p.name == "Clothing_Props") rep.has_props = true;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
  }
  rep.valid = (rep.clothing_layer_count >= 3u && rep.total_vertices > 2000u &&
               rep.total_triangles > 2000u && rep.non_finite_verts == 0u);
  return rep;
}


}  // namespace bs::anatomy
