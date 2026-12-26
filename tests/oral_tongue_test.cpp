// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>

#include "anatomy/oral_tongue_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/systemic_disease_engine.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

const bs::anatomy::ProceduralBoneMesh* find_part(const bs::anatomy::ProceduralSkeleton& sk, const char* nm) {
  for (const auto& pt : sk.parts) {
    if (pt.name == nm) return &pt;
  }
  return nullptr;
}

float max_z_of(const bs::anatomy::ProceduralBoneMesh& m) {
  float mz = -1e9f;
  for (size_t i = 2u; i < m.positions.size(); i += 3u) mz = std::max(mz, m.positions[i]);
  return mz;
}

float max_y_anterior_of(const bs::anatomy::ProceduralBoneMesh& m, float z_thresh) {
  float my = -1e9f;
  for (size_t i = 0u; i + 2u < m.positions.size(); i += 3u) {
    if (m.positions[i + 2u] >= z_thresh) my = std::max(my, m.positions[i + 1u]);
  }
  return my;
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Stage 4.9 (v118): SOTA Anatomical Tongue, Muscular Hydrostat & Oral Cavity ===\n");

  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  bs::anatomy::OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);

  // 1. Validate all 8 named muscular-hydrostat articulation presets
  const char* presets[] = {"rest", "open_neutral", "protrude", "tip_up", "lateral_l", "lateral_r", "groove", "velar"};
  for (const char* p : presets) {
    bs::anatomy::TongueArticulationParams art{};
    expect(bs::anatomy::parse_tongue_articulation_preset(p, art), "Tongue articulation preset must parse");
  }

  auto build_skel = [&](bs::BiologicalSex sex, double age, double height_m) {
    bs::BodyGenome bg{};
    bg.sex = sex;
    bg.age_years = age;
    bg.height_m = height_m;
    const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
    auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::CraniumMandible, bg, dim, true, 0.0f)
                      : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::CraniumMandible, 2.0f);
    return std::pair{bg, std::move(sk)};
  };

  // 2. Build resting Female 22y, Male 25y & Aged 64y SOTA Oral/Tongue systems & verify live CT registration + morph=1!
  auto [bg_f, sk_f] = build_skel(bs::BiologicalSex::Female, 22.0, 1.68);
  auto [bg_m, sk_m] = build_skel(bs::BiologicalSex::Male, 25.0, 1.80);
  auto [bg_o, sk_o] = build_skel(bs::BiologicalSex::Male, 64.0, 1.77);

  bs::anatomy::OralTongueBuildOptions opt_rest{};
  const auto rep_f = bs::anatomy::attach_oral_tongue_to_skeleton(sk_f, bg_f, opt_rest);
  const auto rep_m = bs::anatomy::attach_oral_tongue_to_skeleton(sk_m, bg_m, opt_rest);
  const auto rep_o = bs::anatomy::attach_oral_tongue_to_skeleton(sk_o, bg_o, opt_rest);
  const auto aud_f = bs::anatomy::audit_oral_tongue_anatomy(sk_f);
  const auto aud_m = bs::anatomy::audit_oral_tongue_anatomy(sk_m);
  const auto aud_o = bs::anatomy::audit_oral_tongue_anatomy(sk_o);

  std::printf("[oral F22 rest] valid=%d layers=%zu tris=%zu vol=%.1fcm3 len=%.1fmm wid=%.1fmm vall=%zu fungi=%zu foli=%zu rugae=%zu mus=%zu ggErr=%.2fmm hgErr=%.2fmm\n",
              static_cast<int>(aud_f.valid), rep_f.layers_built, rep_f.total_triangles_added,
              rep_f.tongue_volume_cm3, rep_f.tongue_length_mm, rep_f.tongue_max_width_mm,
              rep_f.papillae_vallatae_count, rep_f.papillae_fungiformes_count,
              rep_f.papillae_foliatae_ridges, rep_f.palatine_rugae_pairs, rep_f.muscles_built,
              rep_f.genioglossus_anchor_err_mm, rep_f.hyoglossus_anchor_err_mm);

  expect(aud_f.valid && aud_m.valid && aud_o.valid && rep_m.layers_built == 4u && rep_o.layers_built == 4u,
         "All 3 adult SOTA oral/tongue audits must pass");
  expect(rep_f.layers_built == 4u && aud_f.has_papillae_relief && aud_f.has_frenulum &&
         aud_f.has_uvula && aud_f.has_intrinsic_muscles && aud_f.has_extrinsic_muscles,
         "Must emit all 4 SOTA oral layers (TongueBody, IntrinsicMuscles, ExtrinsicMuscles, PalateGingivaUvula)");
  expect(rep_f.papillae_vallatae_count == 9u && rep_f.papillae_fungiformes_count == 48u &&
         rep_f.papillae_foliatae_ridges == 12u && rep_f.palatine_rugae_pairs == 5u && rep_f.muscles_built == 10u,
         "Exact anatomical papillae (9 vallate, 48 fungiform, 12 foliate), 5 rugae pairs & 10 muscle groups required");
  expect(rep_f.tongue_volume_cm3 >= 30.0f && rep_f.tongue_volume_cm3 <= 115.0f,
         "Physiological adult tongue volume must lie in [30..115] cm^3");
  expect(rep_f.tongue_length_mm >= 60.0f && rep_f.tongue_length_mm <= 115.0f &&
         rep_f.tongue_max_width_mm >= 30.0f && rep_f.tongue_max_width_mm <= 60.0f,
         "Adult tongue length & width must match clinical morphometry");
  expect(rep_f.genioglossus_anchor_err_mm < 6.0f && rep_f.hyoglossus_anchor_err_mm < 8.0f,
         "M. genioglossus & M. hyoglossus must anchor cleanly onto live CT mental spines & hyoid");

  // 3. Exact `morph=1, rig=1` topological invariance across Female 22y, Male 25y & Aged 64y!
  const char* layer_names[] = {"Oral_TongueBody", "Oral_TongueIntrinsicMuscles",
                               "Oral_TongueExtrinsicMuscles", "Oral_PalateGingivaUvula"};
  for (const char* ln : layer_names) {
    const auto* pf = find_part(sk_f, ln);
    const auto* pm = find_part(sk_m, ln);
    const auto* po = find_part(sk_o, ln);
    expect(pf && pm && po, "Every Oral_* layer must exist on all adult presets");
    if (pf && pm && po) {
      expect(pf->positions.size() == pm->positions.size() && pf->positions.size() == po->positions.size() &&
             pf->indices.size() == pm->indices.size() && pf->indices.size() == po->indices.size(),
             "All Oral_* layers must preserve exact 1:1 morph=1 topology across sex & age");
    }
  }

  // 4. Verify Constant-Volume Kier & Smith (1985) Muscular Hydrostat Protrusion & Tip Elevation!
  auto [bg_p, sk_prot] = build_skel(bs::BiologicalSex::Female, 22.0, 1.68);
  bs::anatomy::OralTongueBuildOptions opt_prot{};
  expect(bs::anatomy::parse_tongue_articulation_preset("protrude", opt_prot.articulation), "protrude must parse");
  opt_prot.articulation.jaw_open_01 = 0.0f;  // Pure horizontal comparison without jaw rotation bias
  const auto rep_prot = bs::anatomy::attach_oral_tongue_to_skeleton(sk_prot, bg_p, opt_prot);

  const auto* tb_rest = find_part(sk_f, "Oral_TongueBody");
  const auto* tb_prot = find_part(sk_prot, "Oral_TongueBody");
  expect(tb_rest && tb_prot, "Rest & protruded tongue bodies must exist");
  if (tb_rest && tb_prot) {
    const float dz_mm = (max_z_of(*tb_prot) - max_z_of(*tb_rest)) * 1000.0f;
    const float vol_err = std::fabs(rep_prot.tongue_volume_cm3 - rep_f.tongue_volume_cm3) /
                          std::max(1.0f, rep_f.tongue_volume_cm3);
    std::printf("[hydrostat protrude] rest_vol=%.2fcm3 -> prot_vol=%.2fcm3 (rel_err=%.2f%%), tip_advance=+%.1fmm\n",
                rep_f.tongue_volume_cm3, rep_prot.tongue_volume_cm3, vol_err * 100.0f, dz_mm);
    expect(dz_mm > 18.0f, "Protrusion must advance tongue apex anteriorly by > 18 mm");
    expect(vol_err < 0.12f, "Constant-volume muscular hydrostat must conserve tongue volume within 12%");
  }

  auto [bg_u, sk_up] = build_skel(bs::BiologicalSex::Female, 22.0, 1.68);
  bs::anatomy::OralTongueBuildOptions opt_up{};
  expect(bs::anatomy::parse_tongue_articulation_preset("tip_up", opt_up.articulation), "tip_up must parse");
  opt_up.articulation.jaw_open_01 = 0.0f;
  (void)bs::anatomy::attach_oral_tongue_to_skeleton(sk_up, bg_u, opt_up);
  const auto* tb_up = find_part(sk_up, "Oral_TongueBody");
  if (tb_rest && tb_up) {
    const float z_mid = max_z_of(*tb_rest) - 0.025f;
    const float dy_mm = (max_y_anterior_of(*tb_up, z_mid) - max_y_anterior_of(*tb_rest, z_mid)) * 1000.0f;
    std::printf("[hydrostat tip_up] anterior tip elevation = +%.1fmm\n", dy_mm);
    expect(dy_mm > 8.0f, "tip_up articulation must elevate anterior tongue apex by > 8 mm to expose frenulum & veins");
  }

  // 5. Verify Sagittal Cutaway Mode & Clinical Systemic Disease Coupling (Anemia -> Atrophic Glossitis, COPD -> Cyanosis!)
  {
    auto [bg_cut, sk_cut] = build_skel(bs::BiologicalSex::Male, 25.0, 1.78);
    bs::anatomy::OralTongueBuildOptions opt_cut{};
    opt_cut.sagittal_cutaway_mode = true;
    const auto rep_cut = bs::anatomy::attach_oral_tongue_to_skeleton(sk_cut, bg_cut, opt_cut);
    expect(rep_cut.layers_built == 4u && rep_cut.total_triangles_added > 4000u,
           "Sagittal cutaway mode must cleanly expose internal intrinsic/extrinsic hydrostat fibers");

    bs::physiology::SystemicDiseaseStack ds{};
    (void)bs::physiology::add_systemic_disease(ds, bs::physiology::SystemicDiseaseKind::VitaminB12FolateAnemia, 0.90f);
    (void)bs::physiology::add_systemic_disease(ds, bs::physiology::SystemicDiseaseKind::Copd, 0.85f);
    (void)bs::physiology::add_systemic_disease(ds, bs::physiology::SystemicDiseaseKind::Hypothyroidism, 0.80f);
    const auto clin = bs::anatomy::evaluate_tongue_clinical_state(bg_f, {}, &ds);
    const auto shu  = bs::anatomy::evaluate_oral_tongue_shader_uniforms(clin);
    std::printf("[clinical coupling] atrophic=%.2f cyanosis=%.2f macro=%.2f coating=%.2f hydration=%.2f\n",
                clin.atrophic_glossitis_01, clin.cyanosis_01, clin.macroglossia_01, clin.coating_01, clin.hydration_01);
    expect(clin.atrophic_glossitis_01 > 0.60f && clin.cyanosis_01 > 0.50f && clin.macroglossia_01 > 0.50f && shu.oral_params2[3] > 0.5f,
           "Systemic B12 anemia, COPD & hypothyroidism must drive atrophic glossitis, cyanosis & macroglossia uniforms");
  }

  // 6. Verify `assign_skeleton_joint_ids` preserves Mandible/Cranium joint IDs on ALL `Oral_*` layers!
  {
    const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk_f);
    bs::anatomy::assign_skeleton_joint_ids(sk_f, rig);
    const auto* tb = find_part(sk_f, "Oral_TongueBody");
    const auto* pal = find_part(sk_f, "Oral_PalateGingivaUvula");
    bool has_mand = false, has_cran = false;
    if (tb) {
      for (uint8_t j : tb->vertex_joint_id) if (j == static_cast<uint8_t>(bs::anatomy::RigJointId::Mandible)) { has_mand = true; break; }
    }
    if (pal) {
      for (uint8_t j : pal->vertex_joint_id) if (j == static_cast<uint8_t>(bs::anatomy::RigJointId::Cranium)) { has_cran = true; break; }
    }
    expect(has_mand && has_cran, "assign_skeleton_joint_ids must preserve Mandible/Cranium joint IDs on Oral_* meshes");
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Stage 4.9 (v118) SOTA Tongue, Muscular Hydrostat & Oral Cavity checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
