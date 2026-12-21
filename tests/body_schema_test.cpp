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
  // 1. Default healthy white European adult baseline validates cleanly.
  bs::BodyGenome baseline{};
  BS_REQUIRE(baseline.ancestry == bs::AncestryCluster::NorthernNortheasternEuropean);
  BS_REQUIRE(bs::validate_body_genome(baseline).empty());

  // 2. Pediatric ages (<18) and >95 are rejected across all editions.
  bs::BodyGenome invalid_minor = baseline;
  invalid_minor.age_years = 17.5;
  BS_REQUIRE(!bs::validate_body_genome(invalid_minor).empty());

  bs::BodyGenome invalid_over_max = baseline;
  invalid_over_max.age_years = 96.0;
  BS_REQUIRE(!bs::validate_body_genome(invalid_over_max).empty());

  // 3. Censored build structurally rejects unclothed state and enforces UnderwearOnly.
  if (bs::is_censored_edition()) {
    bs::BodyGenome unclothed = baseline;
    unclothed.clothing = bs::ClothingPreset::Unclothed;
    BS_REQUIRE(!bs::validate_body_genome(unclothed).empty());
    BS_REQUIRE(bs::enforce_edition_clothing(bs::ClothingPreset::Unclothed) == bs::ClothingPreset::UnderwearOnly);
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
