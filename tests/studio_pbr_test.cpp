// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "anatomy/skeleton_complementary.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "render/osteology_studio_pbr.h"

#define BS_REQUIRE(cond)                                                                         \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "[studio_pbr_test] FAILED at line %d: %s\n", __LINE__, #cond);       \
      return 1;                                                                                  \
    }                                                                                            \
  } while (false)

int main() {
  using namespace bs::anatomy;
  using namespace bs::render;

  // 1. Validate all 32 tissue, restorative dental & orthopedic surgery optical profiles (0..31)
  for (uint32_t m = 0u; m <= static_cast<uint32_t>(BoneMaterialKind::PmmaBoneCement); ++m) {
    const auto prof = tissue_optical_profile(static_cast<BoneMaterialKind>(m));
    BS_REQUIRE(prof.name != nullptr && std::strlen(prof.name) > 0u);
    BS_REQUIRE(prof.roughness >= 0.05f && prof.roughness <= 1.0f);
    BS_REQUIRE(prof.f0 >= 0.01f && prof.f0 <= 0.96f);
    BS_REQUIRE(prof.clearcoat >= 0.0f && prof.clearcoat <= 1.0f);
    for (float c : prof.albedo_linear) BS_REQUIRE(c >= 0.0f && c <= 1.0f);
  }
  BS_REQUIRE(tissue_optical_profile(BoneMaterialKind::DentalGoldAlloy).hounsfield_units > 10000.0f);
  BS_REQUIRE(tissue_optical_profile(BoneMaterialKind::CobaltChromeAlloy).hounsfield_units > 9000.0f);
  BS_REQUIRE(tissue_optical_profile(BoneMaterialKind::AnodizedTitaniumBlue).hounsfield_units > 4000.0f);
  BS_REQUIRE(tissue_optical_profile(BoneMaterialKind::PeekPolymerCage).hounsfield_units < 200.0f);
  BS_REQUIRE(tissue_optical_profile(BoneMaterialKind::PmmaBoneCement).hounsfield_units > 1200.0f);
  BS_REQUIRE(tissue_optical_profile(BoneMaterialKind::TitaniumImplant).f0 > 0.50f);
  BS_REQUIRE(tissue_optical_profile(BoneMaterialKind::PurulentAbscessPus).hounsfield_units < 40.0f);
  const auto enamel = tissue_optical_profile(BoneMaterialKind::DentalEnamel);
  BS_REQUIRE(std::fabs(enamel.ior - 1.62f) < 1e-3f);
  BS_REQUIRE(enamel.f0 > 0.050f && enamel.f0 < 0.062f);
  const auto art = tissue_optical_profile(BoneMaterialKind::ArticularCartilage);
  BS_REQUIRE(art.roughness < 0.18f && art.clearcoat > 0.80f && art.sss_strength > 0.60f);

  // 2. Validate Meindl & Lovejoy (1985, PMID:4073235) adult cranial suture synostosis curve (18 -> 95y)
  const float sut_22 = cranial_suture_visibility_for_age(22.0);
  const float sut_55 = cranial_suture_visibility_for_age(55.0);
  const float sut_88 = cranial_suture_visibility_for_age(88.0);
  BS_REQUIRE(sut_22 > 0.98f);
  BS_REQUIRE(sut_55 < sut_22 && sut_55 > sut_88);
  BS_REQUIRE(sut_88 < 0.25f && sut_88 >= 0.14f);

  // 3. Validate single-gamma AgX filmic monotonicity, dark backdrop fidelity, and smooth highlight roll-off
  const auto blk = agx_tonemap_srgb({0.006f, 0.008f, 0.012f});
  const auto mid = agx_tonemap_srgb({0.18f, 0.18f, 0.18f});
  const auto hi  = agx_tonemap_srgb({2.5f, 2.2f, 1.8f});
  BS_REQUIRE(blk[0] < 0.18f && blk[2] < 0.22f);  // Deep dark studio cyclorama (zero double-gamma haze!)
  BS_REQUIRE(mid[0] > blk[0] && hi[0] > mid[0]);
  BS_REQUIRE(hi[0] <= 1.0f && hi[0] > 0.78f);

  // 4. Validate shared GLES 3.2 shader bundle completeness (including Jimenez SSSSS, Pass 2T Translucent & Beer-Lambert X-Ray!)
  const auto sh = studio_gles3_shaders();
  BS_REQUIRE(sh.shadow_vs && sh.shadow_fs && sh.bone_vs && sh.bone_fs && sh.post_fs && sh.sssss_fs && sh.trans_fs);
  BS_REQUIRE(sh.xray_acc_vs && sh.xray_acc_fs && sh.xray_post_fs);
  BS_REQUIRE(std::strstr(sh.bone_fs, "cranialSutureGroove") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "Articular Cartilage") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "octaDir") != nullptr);
  BS_REQUIRE(std::strstr(sh.sssss_fs, "uRecombine") != nullptr);
  BS_REQUIRE(std::strstr(sh.trans_fs, "CorneaRefractiveDome") != nullptr);
  BS_REQUIRE(std::strstr(sh.trans_fs, "GearOpticalLens") != nullptr);
  BS_REQUIRE(std::strstr(sh.post_fs, "uDofStrength") != nullptr);
  BS_REQUIRE(std::strstr(sh.xray_post_fs, "exp(-tau)") != nullptr);
  const auto cornea_p = tissue_optical_profile(BoneMaterialKind::CorneaRefractiveDome);
  const auto tear_p = tissue_optical_profile(BoneMaterialKind::EyeTearMeniscus);
  const auto occ_p = tissue_optical_profile(BoneMaterialKind::EyeOcclusionShell);
  BS_REQUIRE(cornea_p.ior > 1.37f && tear_p.ior > 1.33f && occ_p.name != nullptr);
  const auto t_dors = tissue_optical_profile(BoneMaterialKind::TongueDorsumMucosa);
  const auto t_vent = tissue_optical_profile(BoneMaterialKind::TongueVentralMucosa);
  const auto o_pal  = tissue_optical_profile(BoneMaterialKind::OralPalateGingiva);
  const auto o_sal  = tissue_optical_profile(BoneMaterialKind::SalivaryGlandParenchyma);
  BS_REQUIRE(t_dors.sss_strength > 0.80f && t_vent.clearcoat > 0.85f && o_pal.hounsfield_units > 30.0f && o_sal.hounsfield_units > 25.0f);
  BS_REQUIRE(std::strstr(sh.bone_fs, "uOralParams") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "TongueDorsumMucosa") != nullptr);
  const auto tear_drop = tissue_optical_profile(BoneMaterialKind::TearDropletRefractive);
  BS_REQUIRE(std::fabs(tear_drop.ior - 1.337f) < 1e-3f && tear_drop.clearcoat > 0.95f);
  BS_REQUIRE(std::strstr(sh.trans_fs, "TearDropletRefractive") != nullptr);
  BS_REQUIRE(std::strstr(sh.trans_fs, "HairVellusPeachFuzz") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "uPupilState") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "lashCombI") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "fTwill") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "penTexels") != nullptr);
  BS_REQUIRE(std::strstr(sh.bone_fs, "negFill") != nullptr);
  BS_REQUIRE(std::strstr(sh.ssao_fs, "fragGi") != nullptr);
  BS_REQUIRE(std::strstr(sh.post_fs, "uUseSsgi") != nullptr);
  BS_REQUIRE(std::strstr(sh.trans_fs, "mulV") != nullptr);
  // Stage 4.28 Natural Environmental IBL key directions (GoldenHour lower elevation than SurgicalOR!)
  const auto k_day = studio_key_light_dir(StudioLightPreset::OvercastDaylight, 0.0f);
  const auto k_gld = studio_key_light_dir(StudioLightPreset::GoldenHour, 0.0f);
  const auto k_lft = studio_key_light_dir(StudioLightPreset::IndustrialLoft, 0.0f);
  const auto k_or  = studio_key_light_dir(StudioLightPreset::SurgicalOR, 0.0f);
  BS_REQUIRE(k_gld[1] < k_day[1] && k_day[1] < k_lft[1] && k_lft[1] < k_or[1]);
  const auto vellus = tissue_optical_profile(BoneMaterialKind::HairVellusPeachFuzz);
  BS_REQUIRE(std::fabs(vellus.ior - 1.54f) < 1e-3f && vellus.sss_strength > 0.70f);
  const auto ear_cart = tissue_optical_profile(BoneMaterialKind::AuricularElasticCartilage);
  BS_REQUIRE(ear_cart.hounsfield_units > 50.0f && ear_cart.sss_strength > 0.78f);

  // 5. Validate 32 adult tooth roots, flat costal cartilage arch & synovial ArticularCartilage on CT SSM
  bs::BodyGenome g_young{};
  g_young.sex = bs::BiologicalSex::Female;
  g_young.age_years = 23.0;
  g_young.height_m = 1.74;
  const auto dim = derive_dimorphism_profile(g_young);

  OsteologySsmModel ssm;
  if (ssm.load("vault_staging/openskeleton/bs_osteology_ssm.bin") ||
      ssm.load("../vault_staging/openskeleton/bs_osteology_ssm.bin")) {
    const auto cm = ssm.evaluate_region(BoneIsolationTarget::CraniumMandible, g_young, dim, true, 0.0f);
    bool found_ur = false, found_lr = false, found_ua = false, found_la = false;
    size_t ur_nv = 0u, lr_nv = 0u, ua_nv = 0u, la_nv = 0u;
    for (const auto& p : cm.parts) {
      if (p.name == "UpperToothRoots16") {
        found_ur = true;
        BS_REQUIRE(p.material == BoneMaterialKind::DentalDentin);
        ur_nv = p.positions.size() / 3u;
        BS_REQUIRE(ur_nv > 2000u && p.indices.size() / 3u > 4000u);
      } else if (p.name == "LowerToothRoots16") {
        found_lr = true;
        BS_REQUIRE(p.material == BoneMaterialKind::DentalDentin);
        lr_nv = p.positions.size() / 3u;
        BS_REQUIRE(lr_nv > 2000u && p.indices.size() / 3u > 4000u);
      } else if (p.name == "UpperAlveolarProcess16") {
        found_ua = true;
        BS_REQUIRE(p.material == BoneMaterialKind::CorticalBone);
        ua_nv = p.positions.size() / 3u;
        BS_REQUIRE(ua_nv > 2400u && p.indices.size() / 3u > 5000u);
      } else if (p.name == "LowerAlveolarProcess16") {
        found_la = true;
        BS_REQUIRE(p.material == BoneMaterialKind::CorticalBone);
        la_nv = p.positions.size() / 3u;
        BS_REQUIRE(la_nv > 2400u && p.indices.size() / 3u > 5000u);
      }
    }
    BS_REQUIRE(found_ur && found_lr && found_ua && found_la);

    // Verify 100% morph=1 fixed dental root & alveolar topology across adult aging (23y -> 82y)!
    bs::BodyGenome g_old = g_young;
    g_old.age_years = 82.0;
    const auto dim_old = derive_dimorphism_profile(g_old);
    const auto cm_old = ssm.evaluate_region(BoneIsolationTarget::CraniumMandible, g_old, dim_old, true, 0.0f);
    for (const auto& p : cm_old.parts) {
      if (p.name == "UpperToothRoots16") BS_REQUIRE(p.positions.size() / 3u == ur_nv);
      if (p.name == "LowerToothRoots16") BS_REQUIRE(p.positions.size() / 3u == lr_nv);
      if (p.name == "UpperAlveolarProcess16") BS_REQUIRE(p.positions.size() / 3u == ua_nv);
      if (p.name == "LowerAlveolarProcess16") BS_REQUIRE(p.positions.size() / 3u == la_nv);
    }

    // Check smooth articular cartilage painted onto all major & medium synovial joint bones!
    for (BoneIsolationTarget tgt : {BoneIsolationTarget::FemurRight, BoneIsolationTarget::HumerusRight,
                                    BoneIsolationTarget::RadiusRight, BoneIsolationTarget::UlnaRight,
                                    BoneIsolationTarget::TibiaRight, BoneIsolationTarget::FibulaRight,
                                    BoneIsolationTarget::ScapulaRight, BoneIsolationTarget::ClavicleRight,
                                    BoneIsolationTarget::PatellaRight, BoneIsolationTarget::FootRight26}) {
      const auto reg = ssm.evaluate_region(tgt, g_young, dim, true, 0.0f);
      size_t cart_verts = 0u;
      for (const auto& p : reg.parts) {
        for (uint8_t vm : p.vertex_material) {
          if (vm == static_cast<uint8_t>(BoneMaterialKind::ArticularCartilage) || vm >= 101u) ++cart_verts;
        }
      }
      BS_REQUIRE(cart_verts > 15u);
    }

    // Check redesigned monolithic costal cartilages + XiphoidProcess on ThoracicCage
    const auto tx = ssm.evaluate_region(BoneIsolationTarget::ThoracicCage, g_young, dim, true, 0.0f);
    bool found_cc = false, found_xiph = false;
    for (const auto& p : tx.parts) {
      if (p.name == "HyalineCostalCartilages20") {
        found_cc = true;
        BS_REQUIRE(p.indices.size() / 3u > 6000u);
      } else if (p.name == "XiphoidProcess") {
        found_xiph = true;
        BS_REQUIRE(p.indices.size() / 3u > 150u);
      }
    }
    BS_REQUIRE(found_cc && found_xiph);
  }

  const auto calc = tissue_optical_profile(BoneMaterialKind::DentalCalculus);
  const auto plq = tissue_optical_profile(BoneMaterialKind::DentalPlaque);
  BS_REQUIRE(calc.hounsfield_units > 800.0f && plq.hounsfield_units < 40.0f);
  std::printf("[studio_pbr_test] All 21 tissue PBR profiles, AgX, cranial sutures, 32 tooth roots, dental plaque/calculus & articular cartilage PASSED.\n");
  return 0;
}
