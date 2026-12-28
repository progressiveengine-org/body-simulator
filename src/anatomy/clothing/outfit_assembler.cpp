// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-layer adult clothing assembly (Base, Lower, Outer, Footwear, Props) and geometry auditor.
 */
#include "anatomy/clothing/clothing_common.h"
#include "anatomy/clothing/cloth_xpbd_solver.h"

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
  if (opt.include_base_layer) {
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
        gs.sleeve_min_y_h = 0.888f;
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
        therm_neck.y_top_h = 1.442f;
        // Phase H37 Full Recessed Olive Thermal Collar Bib (`y_bottom 1.320`, `offset 4.0 mm`, `chest_bridge 0.42`):
        // Covers 100% of visible olive V-neck triangle down past V-tip with zero sternum skin holes & zero white bleed!
        therm_neck.y_bottom_h = 1.320f;
        therm_neck.sleeve_min_y_h = 2.0f;
        therm_neck.offset_m = 0.0040f;
        therm_neck.chest_bridge_01 = 0.42f;
        therm_neck.fold_amp_m = 0.0f;
        therm_neck.hang_stiffness = 0.994f;
        therm_neck.waist_flare_m = 0.0f;
        therm_neck.hem_flare_m = 0.0f;
        therm_neck.collar_style = CollarStyle::RibbedCrewNeck;
        therm_neck.collar_clearance_m = 0.0020f;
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
        gs.offset_m = 0.0096f;
        gs.sleeve_ease_m = 0.0096f;
        gs.fold_amp_m = 0.0048f;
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
        gs.sleeve_min_y_h = 0.885f;
        gs.y_top_h = 1.448f;
        gs.y_bottom_h = 0.960f;
        gs.offset_m = 0.0096f;
        gs.sleeve_ease_m = 0.0090f;
        gs.waist_flare_m = 0.004f;
        gs.hem_flare_m = 0.004f;
        gs.chest_bridge_01 = 0.92f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.009f;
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
        // Sonnenfest fitted white scoop-neck ribbed cotton crop tank (shows slim natural waist strip above denim skirt!)
        gs.sleeve_min_y_h = 2.0f;
        gs.racerback_tank = true;
        gs.v_neck = true; gs.v_neck_depth_m = 0.082f;
        gs.y_top_h = 1.445f; gs.y_bottom_h = 1.055f;
        gs.offset_m = 0.0052f; gs.chest_bridge_01 = 0.42f;
        gs.waist_flare_m = 0.002f; gs.hem_flare_m = 0.002f;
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
      // High-waisted fitted dark-indigo raw denim mini skirt (`sonnenfest_baunatal_hannah_lina_2030`)!
      SkirtSpec sk{};
      sk.y_waist_h = 1.015f; sk.y_hem_h = 0.655f;
      sk.offset_m = 0.0088f; sk.hem_flare_m = 0.012f;
      sk.hang_curtain = 0.994f;
      sk.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
      emit_draped_skirt(low_mesh, sub, sk, h_scale);
    } else {
      GarmentSpec ls{};
      ls.is_lower_garment = true;
      ls.y_top_h = 1.035f;
      ls.y_bottom_h = 0.125f;
      ls.offset_m = 0.0120f;
      ls.fold_amp_m = 0.0032f;
      ls.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
      if (outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest) {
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
      }
      append_draped_garment(low_mesh, sub, na, ls, h_scale);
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
        // Trim tailored European boiled-wool work coat (wider open front showing marled grey knit sweater like Ref 1!)
        os.y_bottom_h = 0.835f; os.y_top_h = 1.492f; os.sleeve_min_y_h = 0.858f;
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
        // Phase H25/H41 Tailored Slim Slate-Navy Surgical Trauma Vest seated cleanly along collarbones (`1.458` -> opens graceful neck-shoulder slope!)
        os.y_bottom_h = 0.978f; os.y_top_h = 1.458f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.064f;
        os.straight_placket = true;
        os.offset_m = 0.0136f;
        os.fold_amp_m = 0.0038f;
        os.chest_bridge_01 = 0.95f; os.hang_stiffness = 0.996f;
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
        os.y_bottom_h = 0.78f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.87f;
        os.open_front = true; os.front_gap_m = 0.072f;
        os.offset_m = 0.0210f; os.sleeve_ease_m = 0.0165f;
        os.waist_flare_m = 0.020f; os.hem_flare_m = 0.026f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.056f; os.collar_clearance_m = 0.018f;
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
        outfit == CharacterOutfitPreset::HannahNavySwimsuit) {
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
    }

    if (fw_style != FootwearStyle::Barefoot) {
      ProceduralBoneMesh boot_mesh{};
      boot_mesh.fma_id = "BS_CLOTH_BOOTS";
      boot_mesh.name = "Clothing_Footwear";
      boot_mesh.material = BoneMaterialKind::GearLeather;
      boot_mesh.hounsfield_units = -180.0f;

      emit_footwear_variant(boot_mesh, skel, sub, h_scale, fw_style, fw_upper, fw_accent);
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
