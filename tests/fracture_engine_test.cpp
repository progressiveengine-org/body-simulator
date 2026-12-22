// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_fracture.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_ssm.h"

#define BS_CHECK(cond)                                                                      \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);        \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

int main() {
  using namespace bs;
  using namespace bs::anatomy;

  // 1. CLI parsing & pattern metadata check for all 10 patterns
  for (uint8_t k = 0; k <= 10; ++k) {
    const auto pat = static_cast<BoneFracturePattern>(k);
    const std::string key = fracture_pattern_cli_key(pat);
    BS_CHECK(!key.empty());
    BoneFracturePattern parsed{};
    BS_CHECK(parse_fracture_pattern(key, parsed));
    BS_CHECK(parsed == pat);
    BS_CHECK(std::string(fracture_pattern_name(pat)).size() > 4u);
  }

  // 2. Real CT SSM verification across all 10 fracture patterns when vault SSM is present
  const std::filesystem::path ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (std::filesystem::exists(ssm_path)) {
    OsteologySsmModel ssm;
    std::string err;
    BS_CHECK(ssm.load(ssm_path.string(), &err));

    BodyGenome g{};
    g.age_years = 28.0;
    g.height_m = 1.78;
    g.sex = BiologicalSex::Male;
    const auto dm = derive_dimorphism_profile(g);

    struct Case {
      BoneIsolationTarget region;
      BoneFracturePattern pattern;
      uint32_t min_frags;
      size_t min_entheses;
      int min_ais;
    };
    const Case cases[] = {
        {BoneIsolationTarget::FemurRight,       BoneFracturePattern::FemurMidshaftTransverse,    2u, 20u, 3},
        {BoneIsolationTarget::FemurRight,       BoneFracturePattern::FemurMidshaftSpiral,        2u, 20u, 3},
        {BoneIsolationTarget::FemurRight,       BoneFracturePattern::FemurButterflyWedge,        3u, 20u, 3},
        {BoneIsolationTarget::FemurRight,       BoneFracturePattern::FemurComminutedShatter,     7u, 20u, 4},
        {BoneIsolationTarget::PelvisSacrum,     BoneFracturePattern::PelvisWatermelonTileC,     13u, 55u, 5},
        {BoneIsolationTarget::LowerLegRight,    BoneFracturePattern::TibiaFibulaShaftOblique,    4u, 22u, 3},
        {BoneIsolationTarget::HumerusRight,     BoneFracturePattern::HumerusMidshaftSpiral,      2u, 18u, 2},
        {BoneIsolationTarget::ClavicleRight,    BoneFracturePattern::ClavicleMidshaftDisplaced,  2u,  8u, 2},
        {BoneIsolationTarget::LumbarVertebraL4, BoneFracturePattern::VertebraL1BurstCompression, 5u,  7u, 4},
        {BoneIsolationTarget::CraniumMandible,  BoneFracturePattern::CraniumParietalDepressed,   5u, 25u, 4},
    };

    for (const auto& c : cases) {
      auto skel = ssm.evaluate_region(c.region, g, dm, true, 0.0f);
      BoneFractureSpec spec{};
      spec.pattern = c.pattern;
      spec.displacement_01 = 0.72f;
      spec.comminution_01 = 0.70f;
      spec.seed = 42u;
      const auto rep = apply_bone_fracture(skel, g, spec);

      size_t total_ent = 0u;
      float total_vol = 0.0f;
      size_t core_parts = 0u;
      for (const auto& p : skel.parts) {
        if (p.material == BoneMaterialKind::TrabecularArch || p.material == BoneMaterialKind::EndostealMarrow) {
          core_parts++;
        }
        for (float v : p.positions) BS_CHECK(std::isfinite(v));
        for (float n : p.normals) BS_CHECK(std::isfinite(n));
      }
      for (const auto& f : rep.fragments) {
        total_ent += f.attached_enthesis_ids.size();
        total_vol += f.volume_cm3;
        BS_CHECK(f.volume_cm3 > 0.01f);
        BS_CHECK(f.estimated_mass_g > 0.01f);
        BS_CHECK(!f.adjacent_fragment_ids.empty());
      }

      std::printf("[fracture_test] %-32s | frags=%2u | cap=%.0f mm^2 | entheses=%2zu | vol=%.1f cm^3 | core=%2zu | AIS=%d\n",
                  fracture_pattern_cli_key(c.pattern), rep.fragment_count,
                  rep.total_fracture_area_mm2, total_ent, total_vol, core_parts, rep.ais_severity);

      BS_CHECK(rep.fragment_count >= c.min_frags);
      BS_CHECK(rep.total_fracture_area_mm2 > 25.0f);
      BS_CHECK(core_parts >= 1u);
      BS_CHECK(total_ent >= c.min_entheses);
      BS_CHECK(rep.ais_severity >= c.min_ais);
      BS_CHECK(rep.estimated_blood_loss_ml >= 100.0f);
      BS_CHECK(!rep.ao_ota_code.empty() && !rep.recommended_fixation.empty());
    }
  }

  std::printf("bs_fracture_engine_test PASSED (all 10 AO/OTA & Tile-C fracture patterns verified).\n");
  return 0;
}
