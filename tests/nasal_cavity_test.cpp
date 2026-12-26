// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "anatomy/face_atlas.h"
#include "anatomy/face_head_system.h"
#include "anatomy/nasal_cavity_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/systemic_disease_engine.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] nasal_cavity_test: %s\n", msg);
    std::exit(1);
  }
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;

  // 1. Preset parser coverage (all 8 slugs + aliases + negative test)
  NasalBiodiversityPreset pr{};
  check(parse_nasal_biodiversity_preset("auto", pr) && pr == NasalBiodiversityPreset::AutoFromCharacter, "parse auto");
  check(parse_nasal_biodiversity_preset("canonical", pr) && pr == NasalBiodiversityPreset::CanonicalBalanced, "parse canonical");
  check(parse_nasal_biodiversity_preset("aquiline_hump", pr) && pr == NasalBiodiversityPreset::AquilineDorsalHump, "parse aquiline");
  check(parse_nasal_biodiversity_preset("concave_upturned", pr) && pr == NasalBiodiversityPreset::ConcaveUpturned, "parse concave");
  check(parse_nasal_biodiversity_preset("platyrrhine_broad", pr) && pr == NasalBiodiversityPreset::PlatyrrhineBroad, "parse platyrrhine");
  check(parse_nasal_biodiversity_preset("bifid_bulbous", pr) && pr == NasalBiodiversityPreset::BifidBulbousTip, "parse bifid");
  check(parse_nasal_biodiversity_preset("deviated_rhinitis", pr) && pr == NasalBiodiversityPreset::DeviatedSeptumRhinitis, "parse deviated");
  check(parse_nasal_biodiversity_preset("geriatric_ptosis", pr) && pr == NasalBiodiversityPreset::GeriatricSeniorPtosis, "parse geriatric");
  check(!parse_nasal_biodiversity_preset("nonexistent_nose", pr), "reject unknown slug");

  // 2. GWAS / ancestry / character biodiversity, geriatric tip ptosis, nasal cycle & systemic disease coupling
  auto eval_char = [](CharacterGenotypePreset cp, const physiology::SystemicDiseaseStack* ds = nullptr, float cry = 0.0f) {
    const HumanGenotype gt = make_character_genotype_preset(cp);
    BodyGenome g{};
    apply_genotype_to_body_genome(g, gt);
    return evaluate_nasal_biodiversity(g, gt, NasalBiodiversityPreset::AutoFromCharacter, ds, cry);
  };

  const auto np_hannah = eval_char(CharacterGenotypePreset::HannahMoeller);
  const auto np_kemal  = eval_char(CharacterGenotypePreset::KemalKeller);
  const auto np_doc    = eval_char(CharacterGenotypePreset::HeinrichEngelhardt);
  const auto np_fitz6  = eval_char(CharacterGenotypePreset::FitzpatrickTypeVI);

  check(np_kemal.dorsal_profile > np_hannah.dorsal_profile + 0.50f, "Kemal dorsal profile more convex than Hannah");
  check(np_fitz6.alar_width > np_hannah.alar_width + 0.80f, "Fitz VI platyrrhine alar width broader than leptorrhine Hannah");
  check(np_doc.vibrissae_density_01 > 0.65f && np_doc.vibrissae_density_01 > np_hannah.vibrissae_density_01 + 0.50f,
        "Mature 64M Doc has denser vibrissae than 22F Hannah");
  check(np_doc.vibrissae_gray_01 > 0.50f, "Mature 64M Doc exhibits graying vibrissae");

  // Geriatric 90y tip ptosis vs 22y baseline
  BodyGenome g22{}, g90{};
  g22.sex = BiologicalSex::Female; g22.age_years = 22.0; g22.height_m = 1.70;
  g90.sex = BiologicalSex::Female; g90.age_years = 90.0; g90.height_m = 1.66;
  const HumanGenotype gt22 = make_character_genotype_preset(CharacterGenotypePreset::CanonicalFemale23);
  const auto np22 = evaluate_nasal_biodiversity(g22, gt22, NasalBiodiversityPreset::CanonicalBalanced);
  const auto np90 = evaluate_nasal_biodiversity(g90, gt22, NasalBiodiversityPreset::CanonicalBalanced);
  check(np90.tip_rotation_deg < np22.tip_rotation_deg - 6.0f, "90y geriatric scroll-ligament tip ptosis descends tip rotation");

  // SystemicDiseaseStack (Asthma -> rhinitis & sinus fluid, Hypertension -> Kiesselbach hyperemia) & Crying -> rhinorrhea!
  physiology::SystemicDiseaseStack asthma_ds{};
  check(physiology::add_systemic_disease(asthma_ds, physiology::SystemicDiseaseKind::Asthma, 0.90f), "add Asthma");
  const auto np_asthma = eval_char(CharacterGenotypePreset::HannahMoeller, &asthma_ds, 0.0f);
  check(np_asthma.rhinitis_congestion_01 > 0.60f && np_asthma.sinus_fluid_level_01 > 0.40f,
        "Asthma drives allergic rhinitis turbinate congestion & sinus fluid");

  physiology::SystemicDiseaseStack htn_ds{};
  check(physiology::add_systemic_disease(htn_ds, physiology::SystemicDiseaseKind::ArterialHypertension, 0.90f), "add Hypertension");
  const auto np_htn = eval_char(CharacterGenotypePreset::HannahMoeller, &htn_ds, 0.0f);
  check(np_htn.epistaxis_hyperemia_01 > 0.70f, "Hypertension elevates Kiesselbach plexus hyperemia");

  const auto np_cry = eval_char(CharacterGenotypePreset::HannahMoeller, nullptr, 0.90f);
  check(np_cry.rhinorrhea_01 > 0.70f, "Emotional crying drives nasolacrimal watery rhinorrhea");

  // 3. Alternating physiological nasal cycle (Eccles 1996/2021) reciprocal L vs R turbinate engorgement
  NasalBiodiversityParams cyc_l{}, cyc_r{};
  cyc_l.nasal_cycle_phase_01 = 0.0f;   // Left engorged
  cyc_r.nasal_cycle_phase_01 = 0.5f;   // Right engorged
  const auto ph_l = evaluate_nasal_physiology(g22, cyc_l);
  const auto ph_r = evaluate_nasal_physiology(g22, cyc_r);
  check(ph_l.turbinate_swelling_l_01 > ph_l.turbinate_swelling_r_01 + 0.30f, "Phase 0.0 engorges Left turbinates");
  check(ph_r.turbinate_swelling_r_01 > ph_r.turbinate_swelling_l_01 + 0.30f, "Phase 0.5 reciprocally engorges Right turbinates");
  check(ph_l.airway_resistance_l_pa_s_l > ph_l.airway_resistance_r_pa_s_l, "Engorged side raises rhinomanometry resistance");
  check(ph_l.maxillary_sinus_vol_ml > 8.0f && ph_l.maxillary_sinus_vol_ml < 22.0f, "Physiological adult maxillary sinus volume");

  // 4. Standalone internal 3D nasal dissection meshes (works both with & without binary FaceAtlas!)
  {
    const HumanGenotype gt = make_character_genotype_preset(CharacterGenotypePreset::KemalKeller);
    BodyGenome g{};
    apply_genotype_to_body_genome(g, gt);
    auto sk_full = build_isolated_bone(g, BoneIsolationTarget::CraniumMandible, 2.0f);
    auto sk_sag  = build_isolated_bone(g, BoneIsolationTarget::CraniumMandible, 2.0f);
    const auto np_dev = evaluate_nasal_biodiversity(g, gt, NasalBiodiversityPreset::DeviatedSeptumRhinitis);
    FaceAtlasLandmarks empty_lm{};
    empty_lm.nose_tip = {0.0f, 0.0f, 0.0f};
    NasalBuildOptions nopt{};
    nopt.include_hyaline_cartilages = true;
    nopt.include_mucosa_turbinates = true;
    nopt.include_paranasal_sinuses = true;
    nopt.include_vibrissae = true;
    nopt.sagittal_cutaway_mode = false;
    const auto rep_full = attach_nasal_cavity_to_skeleton(sk_full, g, gt, empty_lm, np_dev, nopt);
    nopt.sagittal_cutaway_mode = true;
    const auto rep_sag = attach_nasal_cavity_to_skeleton(sk_sag, g, gt, empty_lm, np_dev, nopt);

    check(rep_full.valid && rep_full.non_finite_verts == 0u, "Standalone internal nasal anatomy valid & finite");
    check(rep_full.has_cartilage_layer && rep_full.cartilage_triangles > 400u, "Hyaline cartilage framework built");
    check(rep_full.has_mucosa_layer && rep_full.mucosa_turbinate_triangles > 800u, "Erectile turbinates/mucosa built");
    check(rep_full.olfactory_filaments_count == 24u, "12 pairs (24) CN I Fila olfactoria built bilaterally");
    check(rep_full.kiesselbach_branches_count == 15u, "5 feeding + 10 anastomotic Kiesselbach branches built");
    check(rep_full.has_sinus_layer && rep_full.sinus_pairs_built == 4u && rep_full.sinus_triangles > 800u,
          "All 4 bilateral paranasal sinus pairs built");
    // Verify Cranial Cortical Containment Guard: paranasal sinuses must stay strictly posterior to anterior skull bone!
    float bone_max_z = -1e9f, sinus_max_z = -1e9f;
    for (const auto& pt : sk_full.parts) {
      if (pt.name == "Head" || pt.name == "cranium_mandible" || pt.name == "FrontalBone" ||
          pt.name == "Frontal bone" || pt.name.rfind("Maxilla", 0) == 0 || pt.name.rfind("Zygomatic", 0) == 0) {
        for (size_t i = 2u; i < pt.positions.size(); i += 3u) bone_max_z = std::max(bone_max_z, pt.positions[i]);
      } else if (pt.name == "Nasal_ParanasalSinuses") {
        for (size_t i = 2u; i < pt.positions.size(); i += 3u) sinus_max_z = std::max(sinus_max_z, pt.positions[i]);
      }
    }
    check(bone_max_z > -100.0f && sinus_max_z < bone_max_z - 0.0015f,
          "Paranasal sinuses stay strictly recessed behind anterior cranial cortical bone");
    check(rep_full.has_vibrissae_layer && rep_full.vibrissae_strands_emitted >= 12u, "Nasal vestibule vibrissae built");
    check(rep_sag.olfactory_filaments_count == 12u && rep_sag.valid, "Sagittal cutaway clips right half cleanly");
    std::printf("[PASS] nasal_cavity_test (internal): cart=%zu muco=%zu sinu=%zu CN1=%zu Kiessel=%zu vib=%zu cyc(L=%.2f->%.2f)\n",
                rep_full.cartilage_triangles, rep_full.mucosa_turbinate_triangles, rep_full.sinus_triangles,
                rep_full.olfactory_filaments_count, rep_full.kiesselbach_branches_count, rep_full.vibrissae_strands_emitted,
                ph_l.turbinate_swelling_l_01, ph_r.turbinate_swelling_l_01);
  }

  // 5. External 14-axis GWAS sculpting & live morphometry when `bs_face_atlas.bin` is available
  const FaceAtlas* atlas = FaceAtlas::global();
  if (atlas != nullptr && atlas->is_loaded()) {
    auto run_face_preset = [&](NasalBiodiversityPreset preset) {
      const HumanGenotype gt = make_character_genotype_preset(CharacterGenotypePreset::KemalKeller);
      BodyGenome g{};
      apply_genotype_to_body_genome(g, gt);
      auto skel = build_isolated_bone(g, BoneIsolationTarget::CraniumMandible, 2.0f);
      FaceHeadBuildOptions fopt{};
      fopt.include_head_skin = true;
      fopt.include_gullstrand_eyes = true;
      fopt.nasal.preset = preset;
      fopt.nasal.include_vibrissae = true;
      const auto fres = attach_face_head_to_skeleton(skel, g, gt, fopt);
      check(fres.used_face_atlas, "used_face_atlas");
      check(fres.nasal_report.valid && fres.nasal_report.non_finite_verts == 0u, "nasal morphometry valid & finite");
      return fres.nasal_report;
    };

    const auto rep_aqui = run_face_preset(NasalBiodiversityPreset::AquilineDorsalHump);
    const auto rep_conc = run_face_preset(NasalBiodiversityPreset::ConcaveUpturned);
    const auto rep_plat = run_face_preset(NasalBiodiversityPreset::PlatyrrhineBroad);

    check(rep_aqui.dorsal_hump_mm > rep_conc.dorsal_hump_mm + 2.5f,
          "Aquiline preset produces measurable dorsal hump prominence over concave ski-slope profile");
    check(rep_plat.alar_width_mm > rep_aqui.alar_width_mm + 4.0f,
          "Platyrrhine preset widens alar breadth significantly over leptorrhine aquiline nose");
    check(rep_plat.nasal_index_pct > rep_aqui.nasal_index_pct + 10.0f,
          "Platyrrhine nasal index exceeds leptorrhine nasal index");

    std::printf("[PASS] nasal_cavity_test (external atlas): aqui(hump=%+.2fmm,w=%.1fmm,NI=%.1f%%) conc(hump=%+.2fmm) plat(w=%.1fmm,NI=%.1f%%)\n",
                rep_aqui.dorsal_hump_mm, rep_aqui.alar_width_mm, rep_aqui.nasal_index_pct,
                rep_conc.dorsal_hump_mm, rep_plat.alar_width_mm, rep_plat.nasal_index_pct);
  }
  return 0;
}
