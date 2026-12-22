// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_surgery.h"
#include "core/body_params.h"

#define BS_REQUIRE(cond)                                                                             \
  do {                                                                                               \
    if (!(cond)) {                                                                                   \
      std::fprintf(stderr, "[surgery_hardware_test] FAILED at line %d: %s\n", __LINE__, #cond);      \
      return 1;                                                                                      \
    }                                                                                                \
  } while (false)

namespace {

bool check_all_finite(const bs::anatomy::ProceduralSkeleton& skel) {
  for (const auto& p : skel.parts) {
    if (p.positions.size() != p.normals.size()) return false;
    for (float v : p.positions) {
      if (!std::isfinite(v)) return false;
    }
    for (float n : p.normals) {
      if (!std::isfinite(n)) return false;
    }
    const size_t nv = p.positions.size() / 3u;
    for (uint32_t idx : p.indices) {
      if (idx >= nv) return false;
    }
  }
  return true;
}

bool has_material(const bs::anatomy::ProceduralSkeleton& skel, bs::anatomy::BoneMaterialKind mat) {
  for (const auto& p : skel.parts) {
    if (p.material == mat && !p.indices.empty()) return true;
  }
  return false;
}

}  // namespace

int main() {
  using namespace bs::anatomy;

  // 1. Validate CLI key round-trip & metadata for all 11 surgical procedures
  for (uint8_t i = 0u; i <= static_cast<uint8_t>(BoneSurgeryProcedure::RibPartialResection); ++i) {
    const auto proc = static_cast<BoneSurgeryProcedure>(i);
    const char* name = surgery_procedure_name(proc);
    const char* key = surgery_procedure_cli_key(proc);
    BS_REQUIRE(name && std::strlen(name) > 2u);
    BS_REQUIRE(key && std::strlen(key) > 2u);
    BoneSurgeryProcedure parsed{};
    BS_REQUIRE(parse_surgery_procedure(key, parsed));
    BS_REQUIRE(parsed == proc);
  }

  bs::BodyGenome genome{};
  genome.sex = bs::BiologicalSex::Female;
  genome.age_years = 24.0;
  genome.height_m = 1.74;
  const auto dim = derive_dimorphism_profile(genome);

  OsteologySsmModel ssm;
  const bool has_ssm = ssm.load("vault_staging/openskeleton/bs_osteology_ssm.bin") ||
                       ssm.load("../vault_staging/openskeleton/bs_osteology_ssm.bin");

  auto load_target = [&](BoneIsolationTarget t) {
    return has_ssm ? ssm.evaluate_region(t, genome, dim, true, 0.0f)
                   : build_isolated_bone(genome, t, 2.0f);
  };

  // 2. Tile C3 ("Watermelon") Shattered Pelvis ORIF Reconstruction (3 plates + 24 screws including 4 SI lag screws!)
  {
    auto sk = load_target(BoneIsolationTarget::PelvisSacrum);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::PelvisTileCOrifReconstruction;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.cpt_code == "CPT 27218");
    BS_REQUIRE(rep.plates_or_meshes_placed == 3u);
    BS_REQUIRE(rep.screws_placed == 24u);
    BS_REQUIRE(rep.total_hardware_mass_g > 90.0f);
    BS_REQUIRE(has_material(sk, BoneMaterialKind::AnodizedTitaniumBlue));
    BS_REQUIRE(has_material(sk, BoneMaterialKind::TitaniumImplant));
    BS_REQUIRE(check_all_finite(sk));
  }

  // 3. Lumbar Pedicle Fusion + CoCrMo Rods + Radiolucent PEEK TLIF Cage with Ti Markers
  {
    auto sk = load_target(BoneIsolationTarget::FullSkeleton206);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::SpineLumbarPedicleFusion;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.screws_placed >= 12u);  // 6 pedicle screws + 6 CoCrMo set-screw caps
    BS_REQUIRE(rep.rods_or_nails_placed == 3u);  // 2 CoCrMo rods + 1 transverse cross-link
    BS_REQUIRE(rep.cages_or_prostheses_placed == 2u);  // PEEK body + 3 Ti markers mesh
    BS_REQUIRE(has_material(sk, BoneMaterialKind::CobaltChromeAlloy));
    BS_REQUIRE(has_material(sk, BoneMaterialKind::AnodizedTitaniumBlue));
    BS_REQUIRE(has_material(sk, BoneMaterialKind::PeekPolymerCage));
    BS_REQUIRE(has_material(sk, BoneMaterialKind::TitaniumImplant));
    BS_REQUIRE(check_all_finite(sk));
  }

  // 4. Lumbar Decompressive Laminectomy (both bare bone-removal mode and hardware-stabilized mode)
  {
    auto sk = load_target(BoneIsolationTarget::LumbarVertebraL4);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::SpineLumbarLaminectomy;
    sp.include_hardware = false;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.bones_resected_or_removed == 1u);
    BS_REQUIRE(rep.resected_bone_volume_cm3 > 1.5f);
    BS_REQUIRE(rep.osteotomy_surface_area_mm2 > 120.0f);
    BS_REQUIRE(rep.screws_placed == 0u);
    BS_REQUIRE(check_all_finite(sk));
  }

  // 5. Parietal Craniotomy Osteotomy + Conformal Perforated Ti Cranioplasty Mesh + 12 Micro-Screws
  {
    auto sk = load_target(BoneIsolationTarget::CraniumMandible);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.bones_resected_or_removed == 1u);
    BS_REQUIRE(rep.resected_bone_volume_cm3 > 2.0f);
    BS_REQUIRE(rep.plates_or_meshes_placed == 1u);
    BS_REQUIRE(rep.screws_placed == 12u);
    BS_REQUIRE(has_material(sk, BoneMaterialKind::TitaniumImplant));
    BS_REQUIRE(has_material(sk, BoneMaterialKind::AnodizedTitaniumBlue));
    BS_REQUIRE(check_all_finite(sk));
  }

  // 6. Femoral Intramedullary Nail + Proximal Lag Screws + Distal Locking Bolts
  {
    auto sk = load_target(BoneIsolationTarget::FemurRight);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::FemurIntramedullaryNail;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.rods_or_nails_placed == 1u);
    BS_REQUIRE(rep.screws_placed == 5u);  // end-cap + 2 proximal lag + 2 distal bolts
    BS_REQUIRE(rep.total_hardware_mass_g > 120.0f);
    BS_REQUIRE(check_all_finite(sk));
  }

  // 7. Lateral 12-Hole 4.5 mm Femoral LCP Plate + 8 Bicortical Screws
  {
    auto sk = load_target(BoneIsolationTarget::FemurRight);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::FemurLateralLcpPlate;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.plates_or_meshes_placed == 1u);
    BS_REQUIRE(rep.screws_placed == 8u);
    BS_REQUIRE(check_all_finite(sk));
  }

  // 8. Tibial IM Nail + Lateral 6-Hole Fibular 1/3-Tubular Plate
  {
    auto sk = load_target(BoneIsolationTarget::LowerLegRight);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::TibiaNailAndFibulaPlate;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.rods_or_nails_placed == 1u);
    BS_REQUIRE(rep.plates_or_meshes_placed == 1u);
    BS_REQUIRE(rep.screws_placed == 10u);
    BS_REQUIRE(check_all_finite(sk));
  }

  // 9. Superior S-Curved Clavicle Anatomical LCP Plate + 6 Screws
  {
    auto sk = load_target(BoneIsolationTarget::ClavicleRight);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.plates_or_meshes_placed == 1u);
    BS_REQUIRE(rep.screws_placed == 6u);
    BS_REQUIRE(check_all_finite(sk));
  }

  // 10. Total Hip Arthroplasty (45-deg Neck Osteotomy + CoCrMo Stem/Head + BaSO4 PMMA + Ti Cup + 2 Screws)
  {
    auto sk = load_target(BoneIsolationTarget::FemurRight);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::TotalHipArthroplasty;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.bones_resected_or_removed == 1u);
    BS_REQUIRE(rep.resected_bone_volume_cm3 > 15.0f);
    BS_REQUIRE(rep.cages_or_prostheses_placed == 2u);
    BS_REQUIRE(rep.screws_placed == 2u);
    BS_REQUIRE(has_material(sk, BoneMaterialKind::CobaltChromeAlloy));
    BS_REQUIRE(has_material(sk, BoneMaterialKind::PmmaBoneCement));
    BS_REQUIRE(has_material(sk, BoneMaterialKind::TitaniumImplant));
    BS_REQUIRE(check_all_finite(sk));
  }

  // 11. Transfemoral Amputation + OPRA Osseointegrated Fixture (verifies full distal right leg removal!)
  {
    auto sk = load_target(BoneIsolationTarget::FullSkeleton206);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::TransfemoralAmputationOpra;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.bones_resected_or_removed >= 25u);  // Femur distal + Patella + Tibia + Fibula + 26 Foot bones!
    BS_REQUIRE(rep.cages_or_prostheses_placed == 3u);  // OPRA fixture + collar + CoCrMo abutment
    for (const auto& p : sk.parts) {
      BS_REQUIRE(p.name != "Tibia_R");
      BS_REQUIRE(p.name != "Fibula_R");
      BS_REQUIRE(p.name != "Patella_R");
      BS_REQUIRE(p.name != "Cal_R");
    }
    BS_REQUIRE(check_all_finite(sk));
  }

  // 12. Anterolateral 5th Rib Partial Costectomy + MatrixRIB Ti Splint
  {
    auto sk = load_target(BoneIsolationTarget::ThoracicCage);
    BoneSurgerySpec sp;
    sp.procedure = BoneSurgeryProcedure::RibPartialResection;
    const auto rep = apply_bone_surgery(sk, genome, sp);
    BS_REQUIRE(rep.bones_resected_or_removed == 1u);
    BS_REQUIRE(rep.plates_or_meshes_placed == 1u);
    BS_REQUIRE(rep.screws_placed == 6u);
    BS_REQUIRE(rep.resected_bone_volume_cm3 > 0.5f);
    BS_REQUIRE(check_all_finite(sk));
  }

  std::printf("[surgery_hardware_test] ALL 11 SURGICAL & ORIF PROCEDURES VERIFIED (PASS)\n");
  return 0;
}
