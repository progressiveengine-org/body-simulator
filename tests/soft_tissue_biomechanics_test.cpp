// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "anatomy/soft_tissue_biomechanics.h"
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

const bs::anatomy::ProceduralBoneMesh* find_part(const bs::anatomy::ProceduralSkeleton& sk, const char* name) {
  for (const auto& p : sk.parts) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

std::vector<size_t> collect_region_indices(
    const bs::anatomy::ProceduralBoneMesh& m,
    float x_lo, float x_hi, float y_lo, float y_hi, float z_lo, float z_hi) {
  std::vector<size_t> out;
  const size_t nv = m.positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = m.positions[i * 3u];
    const float y = m.positions[i * 3u + 1u];
    const float z = m.positions[i * 3u + 2u];
    if (x >= x_lo && x <= x_hi && y >= y_lo && y <= y_hi && z >= z_lo && z <= z_hi) {
      out.push_back(i);
    }
  }
  return out;
}

float mean_indexed_coord(
    const bs::anatomy::ProceduralBoneMesh& m,
    const std::vector<size_t>& idx,
    int axis) {
  if (idx.empty()) return 0.0f;
  double s = 0.0;
  for (size_t i : idx) {
    s += static_cast<double>(m.positions[i * 3u + static_cast<size_t>(axis)]);
  }
  return static_cast<float>(s / static_cast<double>(idx.size()));
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Living Soft-Tissue Biomechanics Verification ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);

  const auto gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller);
  bs::BodyGenome bg{};
  bs::apply_genotype_to_body_genome(bg, gt);
  const auto dim = bs::anatomy::derive_dimorphism_profile(bg);

  auto build_hannah = [&]() {
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.4f);
    bs::anatomy::SkinBuildOptions skopt{};
    skopt.ensure_underlying_sat = true;
    (void)bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);
    return sk;
  };

  // 1. Standing vs Supine Cooper's Ligament Gravity Equilibrium + Synchronized SAT!
  {
    auto sk_stand = build_hannah();
    auto sk_supine = sk_stand;
    const auto* t_base = find_part(sk_stand, "Skin_IntegumentTorso");
    expect(t_base != nullptr, "Skin_IntegumentTorso must exist");
    if (t_base != nullptr) {
      const auto breast_idx = collect_region_indices(*t_base, 0.055f, 0.125f, 1.18f, 1.28f, 0.06f, 0.25f);
      expect(!breast_idx.empty(), "Mammary ROI must contain skin vertices");
      const float base_bz = mean_indexed_coord(*t_base, breast_idx, 2);
      const float base_bx = mean_indexed_coord(*t_base, breast_idx, 0);

      bs::anatomy::SoftTissueBiomechanicsState st_stand{};
      st_stand.gravity_dir = {0.0f, -1.0f, 0.0f};
      st_stand.outfit = bs::anatomy::CharacterOutfitPreset::HannahWhiteSwimsuit;
      const auto rep_st = bs::anatomy::apply_living_soft_tissue_biomechanics(sk_stand, bg, st_stand);

      bs::anatomy::SoftTissueBiomechanicsState st_sup{};
      st_sup.gravity_dir = {0.0f, 0.0f, -1.0f};
      const auto rep_su = bs::anatomy::apply_living_soft_tissue_biomechanics(sk_supine, bg, st_sup);

      const auto* t_sup = find_part(sk_supine, "Skin_IntegumentTorso");
      const float sup_bz = mean_indexed_coord(*t_sup, breast_idx, 2);
      const float sup_bx = mean_indexed_coord(*t_sup, breast_idx, 0);

      std::printf("[GRAVITY] stand(skinV=%zu satV=%zu grav=%.2fmm garm=%.2fmm) supine(dz=%.2fmm dx=%.2fmm)\n",
                  rep_st.skin_verts_deformed, rep_st.sat_verts_deformed, rep_st.max_gravity_shift_mm,
                  rep_st.max_garment_indent_mm, (sup_bz - base_bz) * 1000.0f, (sup_bx - base_bx) * 1000.0f);

      expect(rep_st.valid && rep_su.valid, "Both standing and supine soft-tissue passes must be valid");
      expect(rep_st.sat_verts_deformed > 0u, "Subcutaneous SAT must deform synchronously with skin");
      expect(rep_st.max_garment_indent_mm > 0.2f && rep_st.max_garment_indent_mm < 5.0f,
             "Swimsuit elastic indentation must be subtle and realistic (0.2..5.0 mm)");
      expect(sup_bz < base_bz - 0.0015f, "Supine gravity must settle anterior mammary projection posteriorly");
      expect(sup_bx > base_bx + 0.0010f, "Supine gravity must splay mammary soft tissue slightly laterally");
    }
  }

  // 2. Pose-Coupled Muscle Contraction (Biceps + Quad + Calf + Contralateral SCM + Inguinal Crease)
  {
    auto sk_pose = build_hannah();
    bs::anatomy::SoftTissueBiomechanicsState st_pose{};
    st_pose.head_yaw_deg = 25.0f;
    st_pose.left_shoulder_elev_deg = 120.0f;
    st_pose.left_elbow_flex_deg = 105.0f;
    st_pose.left_hip_flex_deg = 85.0f;
    st_pose.left_knee_flex_deg = 90.0f;
    st_pose.left_ankle_plantar_deg = 35.0f;
    const auto rep_p = bs::anatomy::apply_living_soft_tissue_biomechanics(sk_pose, bg, st_pose);
    const auto sk_aud = bs::anatomy::audit_skin_anatomy(sk_pose, false);

    std::printf("[POSE MUSCLE] valid=%d musBulge=%.2fmm skinV=%zu satV=%zu skinAud=%d\n",
                static_cast<int>(rep_p.valid), rep_p.max_muscle_bulge_mm,
                rep_p.skin_verts_deformed, rep_p.sat_verts_deformed, static_cast<int>(sk_aud.valid));

    expect(rep_p.valid && rep_p.non_finite_verts == 0u, "Pose muscle contraction pass must be 100% finite");
    expect(rep_p.max_muscle_bulge_mm >= 1.5f && rep_p.max_muscle_bulge_mm <= 10.0f,
           "Active muscle contraction bulge must sit in realistic physiological range (1.5..10 mm)");
    expect(sk_aud.valid, "Skin anatomy audit must stay 100% valid after living soft-tissue deformation");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Living Soft-Tissue Biomechanics checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
