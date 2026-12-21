// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_spec.h"
#include "core/body_params.h"
#include "core/scene_registry.h"

#include <cmath>
#include <iostream>
#include <vector>

#define BS_REQUIRE(cond)                                                            \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::cerr << "FAIL (" << __FILE__ << ":" << __LINE__ << "): " #cond << "\n"; \
      return 1;                                                                     \
    }                                                                               \
  } while (false)

int main() {
  // 1. Default healthy young adult female baseline validates cleanly (23y <= 25y pre-symphysis stiffening, 1.74m, blue eyes).
  bs::BodyGenome baseline{};
  BS_REQUIRE(baseline.sex == bs::BiologicalSex::Female);
  BS_REQUIRE(baseline.age_years == 23.0 && baseline.age_years <= 25.0);
  BS_REQUIRE(std::abs(baseline.height_m - 1.74) < 1e-6);
  BS_REQUIRE(baseline.iris_color == bs::IrisColorPreset::Blue);
  BS_REQUIRE(baseline.ancestry == bs::AncestryCluster::NorthernNortheasternEuropean);
  BS_REQUIRE(bs::validate_body_genome(baseline).empty());

  // 2. Pediatric ages (<18) and >95 are rejected across all editions.
  bs::BodyGenome invalid_minor = baseline;
  invalid_minor.age_years = 17.5;
  BS_REQUIRE(!bs::validate_body_genome(invalid_minor).empty());

  bs::BodyGenome invalid_over_max = baseline;
  invalid_over_max.age_years = 96.0;
  BS_REQUIRE(!bs::validate_body_genome(invalid_over_max).empty());

  // 3. Three-state garment presentation, white knee-length pleated skirt, EverydaySneakers default,
  //    independent per-foot footwear & auto-removal with outerwear.
  BS_REQUIRE(baseline.garment_style.skirt_length == bs::SkirtLengthPreset::KneeLength);
  BS_REQUIRE(baseline.garment_style.skirt_style == bs::SkirtStylePreset::KnifePleated);
  BS_REQUIRE(baseline.garment_style.skirt_pleat_count == 28u);
  BS_REQUIRE(baseline.garment_style.footwear == bs::FootwearPreset::EverydaySneakers);
  BS_REQUIRE(baseline.garment_style.auto_remove_footwear_with_outerwear);
  BS_REQUIRE(baseline.garment_style.base_albedo_rgb[0] > 0.90f && baseline.garment_style.base_albedo_rgb[2] > 0.89f);
  // Without outerwear (Unclothed / UnderwearOnly), auto_remove_footwear_with_outerwear yields Barefoot on both feet.
  BS_REQUIRE(bs::resolve_effective_footwear(baseline, true) == bs::FootwearPreset::Barefoot);
  BS_REQUIRE(bs::resolve_effective_footwear(baseline, false) == bs::FootwearPreset::Barefoot);
  // With outerwear, default sneakers are worn; single-shoe removal and mismatched L/R footwear both work independently.
  bs::BodyGenome clothed_sneakers = baseline;
  clothed_sneakers.clothing = bs::ClothingPreset::CasualTshirtSkirt;
  clothed_sneakers.garment_presentation = bs::GarmentPresentationMode::ClothedVisible;
  BS_REQUIRE(bs::resolve_effective_footwear(clothed_sneakers, true) == bs::FootwearPreset::EverydaySneakers);
  BS_REQUIRE(bs::resolve_effective_footwear(clothed_sneakers, false) == bs::FootwearPreset::EverydaySneakers);
  clothed_sneakers.garment_style.footwear_left = bs::FootwearPreset::Barefoot;
  clothed_sneakers.garment_style.footwear_right = bs::FootwearPreset::LaceUpBoots;
  BS_REQUIRE(bs::resolve_effective_footwear(clothed_sneakers, true) == bs::FootwearPreset::Barefoot);
  BS_REQUIRE(bs::resolve_effective_footwear(clothed_sneakers, false) == bs::FootwearPreset::LaceUpBoots);
  const auto boots = bs::make_footwear_style(bs::FootwearPreset::LaceUpBoots);
  BS_REQUIRE(boots.sole_stack_height_mm >= 30.0 && boots.heel_to_toe_drop_mm >= 10.0 && boots.ankle_collar_height_mm >= 140.0);

  bs::BodyGenome hidden_outer = baseline;
  hidden_outer.clothing = bs::ClothingPreset::CasualTshirtSkirtChain;
  hidden_outer.garment_presentation = bs::GarmentPresentationMode::ClothedPhysicsHidden;
  hidden_outer.garment_visual_opacity = 0.0;
  hidden_outer.show_garment_contact_pressure_heatmap = true;
  hidden_outer.garment_style = boots;
  BS_REQUIRE(bs::validate_body_genome(hidden_outer).empty());
  BS_REQUIRE(bs::resolve_garment_layer_opacity(
                 bs::GarmentPresentationMode::ClothedPhysicsHidden, 0.0, false) == 0.0);

  if (bs::is_censored_edition()) {
    bs::BodyGenome unclothed = baseline;
    unclothed.clothing = bs::ClothingPreset::Unclothed;
    unclothed.garment_presentation = bs::GarmentPresentationMode::Unclothed;
    BS_REQUIRE(!bs::validate_body_genome(unclothed).empty());
    BS_REQUIRE(bs::enforce_edition_clothing(bs::ClothingPreset::Unclothed) == bs::ClothingPreset::UnderwearOnly);
    // Base underwear stays opaque (1.0) in CENSORED even if physics-hidden mode is active on outer layers.
    BS_REQUIRE(bs::resolve_garment_layer_opacity(
                   bs::GarmentPresentationMode::ClothedPhysicsHidden, 0.0, true) == 1.0);
    bs::BodyGenome hidden_underwear = baseline;
    hidden_underwear.clothing = bs::ClothingPreset::UnderwearOnly;
    hidden_underwear.garment_presentation = bs::GarmentPresentationMode::ClothedPhysicsHidden;
    BS_REQUIRE(!bs::validate_body_genome(hidden_underwear).empty());
  } else {
    // In FULL builds, even base underwear/compression wear can be inspected visually hidden with active physics.
    BS_REQUIRE(bs::resolve_garment_layer_opacity(
                   bs::GarmentPresentationMode::ClothedPhysicsHidden, 0.0, true) == 0.0);
  }

  // 4. Unbounded multi-body SceneBodyRegistry (e.g. 500 dancers in a crowd) with live hot-swap.
  bs::SceneBodyRegistry scene;
  std::vector<bs::BodyInstanceId> crowd;
  crowd.reserve(500);
  for (int i = 0; i < 500; ++i) {
    bs::BodyGenome g = baseline;
    g.age_years = 18.0 + static_cast<double>(i % 78);  // 18..95
    g.sex = (i % 2 == 0) ? bs::BiologicalSex::Female : bs::BiologicalSex::Male;
    g.clothing = bs::ClothingPreset::CasualTshirtSkirtChain;
    g.garment_presentation = bs::GarmentPresentationMode::ClothedVisible;
    g.physiology.metabolic_exertion_w = 450.0;
    g.physiology.sweat_rate_g_per_min = 12.0;
    auto id = scene.spawn(g, i == 0 ? bs::SimulationLod::Lod0Hero : bs::SimulationLod::Lod2Crowd);
    BS_REQUIRE(id.has_value());
    crowd.push_back(*id);
  }
  BS_REQUIRE(scene.active_count() == 500);

  // Live reconfiguration of a moving dancer without stopping the scene.
  bs::BodyGenome tweaked = *scene.genome(crowd[42]);
  tweaked.metabolic.body_fat_fraction = 0.05;  // Extreme dystrophy test
  tweaked.ecm.fibrillin_1_factor = 0.50;       // Marfan connective tissue profile
  BS_REQUIRE(scene.reconfigure_live(crowd[42], tweaked));
  BS_REQUIRE(scene.morph_revision(crowd[42]) == 2);

  // Microgravity toggle (0-G).
  scene.set_microgravity();
  BS_REQUIRE(scene.gravity_mps2.y == 0.0);

  // 5. Phase 2 parametric skeleton synthesis & topological guarantees across extremes.
  const auto skel_young_f = bs::anatomy::synthesize_skeleton_metrics(baseline);
  BS_REQUIRE(bs::anatomy::validate_skeleton_topology(skel_young_f));
  BS_REQUIRE(std::abs(skel_young_f.foot.first_ray_angle_deg - 8.74) < 1e-6);

  bs::BodyGenome parous_pregnant = baseline;
  parous_pregnant.age_years = 34.0;
  parous_pregnant.physiology.parity_count = 2.0;
  parous_pregnant.physiology.pregnancy_weeks = 40.0;
  const auto skel_preg = bs::anatomy::synthesize_skeleton_metrics(parous_pregnant);
  BS_REQUIRE(bs::anatomy::validate_skeleton_topology(skel_preg));
  BS_REQUIRE(std::abs(skel_preg.foot.first_ray_angle_deg - 10.44) < 1e-6);
  BS_REQUIRE(std::abs(skel_preg.foot.arch_height_drop_mm - 10.0) < 1e-6);
  BS_REQUIRE(std::abs(skel_preg.foot.ligament_relaxin_multiplier - 10.0) < 1e-6);

  bs::BodyGenome elderly_m = baseline;
  elderly_m.sex = bs::BiologicalSex::Male;
  elderly_m.age_years = 95.0;
  elderly_m.ecm.collagen_I_factor = 0.6;
  const auto skel_old_m = bs::anatomy::synthesize_skeleton_metrics(elderly_m);
  BS_REQUIRE(bs::anatomy::validate_skeleton_topology(skel_old_m));
  BS_REQUIRE(skel_old_m.pelvis.subpubic_angle_deg < skel_young_f.pelvis.subpubic_angle_deg);
  BS_REQUIRE(skel_old_m.cortical_bone_thickness_factor < skel_young_f.cortical_bone_thickness_factor);

  std::cout << "Body schema, 500-body crowd registry, and skeleton morphometry tests PASSED.\n";
  return 0;
}
