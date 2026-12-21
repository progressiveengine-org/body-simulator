// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_temporal_micro.h"
#include "core/body_params.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

float mean_z_by_prefix(const bs::anatomy::ProceduralSkeleton& s, const std::string& pfx) {
  double sz = 0.0;
  size_t cnt = 0u;
  for (const auto& p : s.parts) {
    if (p.name.find(pfx) != std::string::npos) {
      for (size_t i = 2; i < p.positions.size(); i += 3u) {
        sz += p.positions[i];
        ++cnt;
      }
    }
  }
  return (cnt > 0u) ? static_cast<float>(sz / static_cast<double>(cnt)) : 0.0f;
}

float bbox_span_by_prefix(const bs::anatomy::ProceduralSkeleton& s, const std::string& pfx) {
  float mn = 1e9f, mx = -1e9f;
  for (const auto& p : s.parts) {
    if (p.name.find(pfx) != std::string::npos) {
      for (size_t i = 1; i < p.positions.size(); i += 3u) {
        mn = std::min(mn, p.positions[i]);
        mx = std::max(mx, p.positions[i]);
      }
    }
  }
  return (mx > mn) ? (mx - mn) : 0.0f;
}

}  // namespace

int main() {
  // 1. Validate TemporalMicroAnatomySpec schema bounds
  bs::BodyGenome g{};
  check(bs::validate_body_genome(g).empty(), "default temporal micro spec must pass validation");
  {
    bs::BodyGenome bad = g;
    bad.temporal_micro.sigmoid_sinus_depth_mm = 2.0;
    check(!bs::validate_body_genome(bad).empty(), "sigmoid_sinus_depth_mm < 4.5 mm must be rejected");
    bad.temporal_micro.sigmoid_sinus_depth_mm = 11.5;
    bad.temporal_micro.gruber_ligament_ossification_01 = 1.5;
    check(!bs::validate_body_genome(bad).empty(), "gruber_ligament_ossification_01 > 1.0 must be rejected");
  }

  // 2. Synthesize Right Petrous Temporal Pyramid (125 um OpenEar + C++26 canals) & audit all 10 required complexes
  const auto temp_pneu = bs::anatomy::build_temporal_petrous_micro(nullptr, nullptr, g);
  const auto rep = bs::anatomy::audit_temporal_micro_specimen(temp_pneu);
  check(rep.all_passed(), "TemporalPetrousMicroRight must contain all 10 surgical micro-anatomy complexes");
  check(rep.total_micro_structures >= 12u, "TemporalPetrousMicroRight must expose >= 12 distinct parts");

  // 3. Verify Sclerotic mastoid shrinks air cells & anteriorly shifts the sigmoid sinus (PMID:8891487)
  bs::BodyGenome g_scler = g;
  g_scler.temporal_micro.mastoid_pneumatization = bs::MastoidPneumatizationType::Sclerotic;
  g_scler.temporal_micro.mastoid_air_cell_volume_cm3 = 2.2;
  g_scler.temporal_micro.sigmoid_sinus_depth_mm = 6.2;  // Anteriorly displaced sigmoid sinus!
  g_scler.temporal_micro.gruber_ligament_ossification_01 = 0.15;  // Unossified fibrous ligament
  const auto temp_scler = bs::anatomy::build_temporal_petrous_micro(nullptr, nullptr, g_scler);

  const float z_sig_pneu = mean_z_by_prefix(temp_pneu, "SinusSigmoide");
  const float z_sig_scler = mean_z_by_prefix(temp_scler, "SinusSigmoide");
  check(z_sig_scler > z_sig_pneu + 0.003f,
        "anteriorly encroaching sigmoid sinus (6.2 vs 11.8 mm) must shift anteriorly (+Z) in 3D");

  const float cell_span_pneu = bbox_span_by_prefix(temp_pneu, "MastoidAirCells");
  const float cell_span_scler = bbox_span_by_prefix(temp_scler, "MastoidAirCells");
  check(cell_span_scler < cell_span_pneu * 0.92f,
        "sclerotic mastoid must reduce mastoid air cell extent vs pneumatic phenotype");

  // Verify Gruber's ligament ossification switches tissue material & Hounsfield Units cleanly
  float hu_gruber_oss = 0.0f, hu_gruber_fib = 0.0f;
  for (const auto& p : temp_pneu.parts) if (p.name.find("GruberLigament") != std::string::npos) hu_gruber_oss = p.hounsfield_units;
  for (const auto& p : temp_scler.parts) if (p.name.find("GruberLigament") != std::string::npos) hu_gruber_fib = p.hounsfield_units;
  check(hu_gruber_oss > hu_gruber_fib + 500.0f,
        "ossified petrosphenoidal ligament of Gruber must have much higher HU than fibrous ligament");

  // 4. Verify Complete Endocranial Skull Base (`CranialBaseCanals`)
  const auto skull_base = bs::anatomy::build_cranial_base_canals(nullptr, g, nullptr);
  bool saw_torcular = false, saw_cn12 = false, saw_mma = false;
  for (const auto& p : skull_base.parts) {
    if (p.name == "DuralVenousSinuses_TorcularTransverseSigmoid") saw_torcular = true;
    if (p.name == "SkullBase_CranialNerves_CN1_to_CN12") saw_cn12 = true;
    if (p.name == "ForamenSpinosum_MiddleMeningealArtery") saw_mma = true;
  }
  check(saw_torcular && saw_cn12 && saw_mma,
        "CranialBaseCanals must synthesize Torcular/Transverse/Sigmoid sinuses, CN I-XII, and Middle Meningeal Artery");

  // 5. Optional clinical CT SSM integration check when bs_osteology_ssm.bin is staged
  const std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (std::filesystem::exists(ssm_path)) {
    bs::anatomy::OsteologySsmModel ssm;
    check(ssm.load(ssm_path), "CT SSM load must succeed");
    const auto df = bs::anatomy::derive_dimorphism_profile(g);
    const auto head_ref = ssm.evaluate_bone(ssm.find_bone("Head"), g, df, 0u, false);
    const auto petrous_ct = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::TemporalPetrousMicroRight, g, df, true, 0.0f, &head_ref);
    const auto base_ct = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CranialBaseCanals, g, df, true, 0.0f, &head_ref);
    const auto rep_ct = bs::anatomy::audit_temporal_micro_specimen(petrous_ct);
    check(rep_ct.all_passed(), "CT-integrated TemporalPetrousMicroRight must pass all 10 micro-anatomy checks");
    check(base_ct.total_triangles() > 40000u, "CT CranialBaseCanals must include full CT endocranial skull-base bowl");
    std::printf("[temporal_micro_test] CT Petrous=%zu parts (%zu tris, openear=%d) | CT SkullBase=%zu parts (%zu tris)\n",
                petrous_ct.parts.size(), petrous_ct.total_triangles(), rep_ct.used_openear_125um_meshes ? 1 : 0,
                base_ct.parts.size(), base_ct.total_triangles());
  }

  std::printf("[temporal_micro_test] Sigmoid Z shift=%.2f mm | Gruber HU=%.0f vs %.0f | Mastoid span=%.1f vs %.1f mm\n",
              (z_sig_scler - z_sig_pneu) * 1000.0f, hu_gruber_oss, hu_gruber_fib,
              cell_span_pneu * 1000.0f, cell_span_scler * 1000.0f);
  std::printf("bs_temporal_micro_test PASSED.\n");
  return 0;
}
