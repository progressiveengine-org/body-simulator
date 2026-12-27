// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "anatomy/skin_thin_shell_xpbd.h"
#include "core/body_params.h"
#include "core/human_genotype.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Phase G1: XPBD Thin-Shell Cutaneous Draping & Buckling Verification ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);

  auto build_adult = [&](double age_y) {
    bs::HumanGenotype gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
    gt.sex = bs::BiologicalSex::Female;
    gt.age_years = age_y;
    gt.height_m = (age_y > 75.0) ? 1.60 : 1.68;
    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.6f);
    bs::anatomy::SkinBuildOptions skopt{};
    skopt.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);
    return std::pair{std::move(sk), bg};
  };

  // 1. Young 24y baseline MUST be a strict 0.00 mm no-op!
  {
    auto [sk24, bg24] = build_adult(24.0);
    const auto rep24 = bs::anatomy::simulate_skin_thin_shell_xpbd(sk24, bg24);
    expect(!rep24.executed && rep24.max_drape_mm == 0.0f,
           "Healthy 24y adult skin must experience zero geriatric elastosis draping");
  }

  // 2. Aged 90y topology-preserving (`morph=1`, `subdivide_4x = false`) thin-shell XPBD draping!
  {
    auto [sk90, bg90] = build_adult(90.0);
    size_t orig_tris = 0u, orig_verts = 0u;
    for (const auto& pt : sk90.parts) {
      if (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_IntegumentLimbs") {
        orig_verts += pt.positions.size() / 3u;
        orig_tris += pt.indices.size() / 3u;
      }
    }

    bs::anatomy::SkinThinShellOptions opt{};
    opt.subdivide_4x = false;
    opt.substeps = 20;
    const auto rep90 = bs::anatomy::simulate_skin_thin_shell_xpbd(sk90, bg90, opt);
    std::printf("[xpbd_skin 90F morph=1] elast=%.2f parts=%zu verts=%zu tris=%zu edges=%zu hinges=%zu mean=%.2fmm max=%.2fmm asym=%.2fmm sc=%zu\n",
                rep90.effective_elastosis_01, rep90.parts_simulated, rep90.total_vertices, rep90.total_triangles,
                rep90.total_edges, rep90.total_hinges, rep90.mean_drape_mm, rep90.max_drape_mm,
                rep90.lr_asymmetry_mm, rep90.self_collisions_resolved);

    expect(rep90.executed && rep90.parts_simulated >= 2u, "90y thin-shell XPBD must simulate torso & limb skin");
    expect(rep90.total_vertices == orig_verts && rep90.total_triangles == orig_tris,
           "subdivide_4x=false must strictly preserve 1:1 morph=1 vertex & triangle counts");
    expect(rep90.non_finite_verts == 0u, "Zero NaN/Inf vertices permitted in XPBD thin-shell skin");
    expect(rep90.max_drape_mm >= 2.0f && rep90.max_drape_mm <= 105.0f,
           "90y gravitational draping must produce realistic bounded physical displacement [2..105 mm]");
    expect(rep90.lr_asymmetry_mm > 0.02f,
           "90y biological aging must exhibit measurable non-mirror L/R draping asymmetry");
    expect(rep90.total_hinges > 1000u, "Dihedral bending hinge graph must span > 1000 interior skin edges");

    const auto sk_aud = bs::anatomy::audit_skin_anatomy(sk90, false);
    expect(sk_aud.non_finite_verts == 0u, "Post-XPBD skin mesh must stay 100% finite");
  }

  // 3. Offline Studio 4x Manifold Loop Subdivision + XPBD Draping!
  {
    auto [sk90_hi, bg90_hi] = build_adult(90.0);
    size_t base_tris = 0u;
    for (const auto& pt : sk90_hi.parts) {
      if (pt.name == "Skin_IntegumentTorso" || pt.name == "Skin_IntegumentLimbs") {
        base_tris += pt.indices.size() / 3u;
      }
    }
    bs::anatomy::SkinThinShellOptions opt_hi{};
    opt_hi.subdivide_4x = true;
    opt_hi.substeps = 12;
    const auto rep_hi = bs::anatomy::simulate_skin_thin_shell_xpbd(sk90_hi, bg90_hi, opt_hi);
    std::printf("[xpbd_skin 90F 4x-subdiv] tris=%zu (expected %zu) max=%.2fmm nonFinite=%zu\n",
                rep_hi.total_triangles, base_tris * 4u, rep_hi.max_drape_mm, rep_hi.non_finite_verts);
    expect(rep_hi.subdivided && rep_hi.total_triangles == base_tris * 4u,
           "subdivide_4x=true must quadruple triangle resolution cleanly without T-junctions");
    expect(rep_hi.non_finite_verts == 0u && rep_hi.max_drape_mm >= 1.5f,
           "4x subdivided XPBD thin-shell draping must remain 100% finite and physically active");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Phase G1 XPBD Thin-Shell Skin Draping checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
