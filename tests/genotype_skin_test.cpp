// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "anatomy/adipose_fascia_system.h"
#include "anatomy/envelope_atlas.h"
#include "anatomy/muscle_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skin_system.h"
#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/skin_physiology.h"
#include "physiology/systemic_disease_engine.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

bool part_exists(const bs::anatomy::ProceduralSkeleton& sk, const char* nm) {
  for (const auto& pt : sk.parts) {
    if (pt.name == nm && !pt.positions.empty() && !pt.indices.empty()) return true;
  }
  return false;
}

const bs::anatomy::ProceduralBoneMesh* find_part(const bs::anatomy::ProceduralSkeleton& sk, const char* nm) {
  for (const auto& pt : sk.parts) {
    if (pt.name == nm) return &pt;
  }
  return nullptr;
}

}  // namespace

int main() {
  std::printf("=== Body Simulator Phase 6B: HumanGenotype & Biological Skin Verification ===\n");

  // 1. Validate all 18 presets (Canonical + 12 Adult Baunatal Characters ages 20-64 + Fitzpatrick I-VI)
  for (size_t i = 0; i < bs::kCharacterGenotypePresetCount; ++i) {
    const auto preset = static_cast<bs::CharacterGenotypePreset>(i);
    const bs::HumanGenotype gt = bs::make_character_genotype_preset(preset);
    const auto err_gt = bs::validate_human_genotype(gt);
    expect(err_gt.empty(), "Every curated HumanGenotype preset must pass strict adult validation");
    expect(gt.age_years >= 18.0 && gt.age_years <= 95.0, "Strict adult age invariant [18..95] on every preset");

    bs::CharacterGenotypePreset parsed{};
    expect(bs::parse_character_genotype_preset(gt.preset_id, parsed) && parsed == preset,
           "Preset slug round-trip parsing must succeed");

    bs::BodyGenome bg{};
    bs::apply_genotype_to_body_genome(bg, gt);
    const auto err_bg = bs::validate_body_genome(bg);
    expect(err_bg.empty(), "BodyGenome synchronized from HumanGenotype must pass validate_body_genome");

    const auto gp = bs::evaluate_human_genotype(gt);
    expect(gp.fitzpatrick_type >= 1u && gp.fitzpatrick_type <= 6u, "Fitzpatrick phototype must lie in [1..6]");
    expect(std::isfinite(gp.ita_deg) && gp.ita_deg >= -55.0f && gp.ita_deg <= 68.0f, "ITA deg within clinical range");
    expect(gp.sss_radius_mm[0] > gp.sss_radius_mm[1] && gp.sss_radius_mm[1] > gp.sss_radius_mm[2],
           "Physical skin SSS scattering radius must satisfy R > G > B");
  }

  // Verify adult Baunatal cast highlights (Hannah 22y blue eyes + freckles, Kemal 23y brown eyes + Fitz IV,
  // Anna 58y graying, Dr. Heinrich Engelhardt 64y heavy graying, Timur 20y EDAR straight thick hair)
  const auto gp_hannah = bs::evaluate_human_genotype(bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HannahMoeller));
  const auto gp_kemal  = bs::evaluate_human_genotype(bs::make_character_genotype_preset(bs::CharacterGenotypePreset::KemalKeller));
  const auto gp_anna   = bs::evaluate_human_genotype(bs::make_character_genotype_preset(bs::CharacterGenotypePreset::AnnaHartmann));
  const auto gp_doc    = bs::evaluate_human_genotype(bs::make_character_genotype_preset(bs::CharacterGenotypePreset::HeinrichEngelhardt));
  const auto gp_timur  = bs::evaluate_human_genotype(bs::make_character_genotype_preset(bs::CharacterGenotypePreset::TimurEckhardt));

  expect(gp_hannah.iris_color == bs::IrisColorPreset::Blue, "Hannah Moeller must derive blue eyes from HERC2 GG");
  expect(gp_hannah.freckle_density_01 > 0.25f, "Hannah Moeller must derive visible MC1R/IRF4 freckles");
  expect(gp_kemal.iris_color == bs::IrisColorPreset::DarkBrown, "Kemal Keller must derive dark brown eyes from HERC2 AA");
  expect(gp_kemal.effective_eumelanin_01 > gp_hannah.effective_eumelanin_01 * 2.5f,
         "Kemal olive-tan skin must have substantially higher eumelanin than Hannah fair skin");
  expect(gp_kemal.beard_density_01 > 0.70f && gp_hannah.beard_density_01 == 0.0f,
         "Male androgenic beard density active for Kemal and strictly 0 for female");
  expect(gp_doc.hair_graying_fraction_01 > gp_anna.hair_graying_fraction_01 &&
         gp_anna.hair_graying_fraction_01 > gp_hannah.hair_graying_fraction_01 + 0.35f,
         "Age + IRF4 follicular graying must increase monotonically 22y < 58y < 64y");
  expect(gp_timur.hair_shaft_diameter_um > gp_hannah.hair_shaft_diameter_um + 10.0f,
         "EDAR V370A heterozygote Timur must have thicker straight hair shaft");

  // 2. Verify monotonic Fitzpatrick I -> II -> III -> IV -> V -> VI melanin & optical albedo ordering
  const bs::CharacterGenotypePreset fitz_seq[6] = {
      bs::CharacterGenotypePreset::FitzpatrickTypeI,
      bs::CharacterGenotypePreset::CanonicalFemale23,
      bs::CharacterGenotypePreset::FitzpatrickTypeIII,
      bs::CharacterGenotypePreset::FitzpatrickTypeIV,
      bs::CharacterGenotypePreset::FitzpatrickTypeV,
      bs::CharacterGenotypePreset::FitzpatrickTypeVI,
  };
  float prev_mel = 0.0f;
  float prev_ita = 999.0f;
  float prev_r = 999.0f;
  for (int k = 0; k < 6; ++k) {
    const auto gp = bs::evaluate_human_genotype(bs::make_character_genotype_preset(fitz_seq[k]));
    std::printf("[fitz%d] type=%u ITA=%.1f deg constMel=%.3f effMel=%.3f albedo=(%.3f,%.3f,%.3f) sss=(%.2f,%.2f,%.2f)mm\n",
                k + 1, static_cast<unsigned>(gp.fitzpatrick_type), gp.ita_deg, gp.constitutive_eumelanin_01,
                gp.effective_eumelanin_01, gp.skin_albedo_linear[0], gp.skin_albedo_linear[1], gp.skin_albedo_linear[2],
                gp.sss_radius_mm[0], gp.sss_radius_mm[1], gp.sss_radius_mm[2]);
    expect(gp.fitzpatrick_type == static_cast<uint8_t>(k + 1), "Fitzpatrick I-VI benchmark must classify into exact clinical phototype");
    expect(gp.constitutive_eumelanin_01 > prev_mel, "Constitutive eumelanin must increase strictly from Type I to VI");
    expect(gp.ita_deg < prev_ita, "ITA deg must decrease strictly from Type I to VI");
    expect(gp.skin_albedo_linear[0] < prev_r, "Beer-Lambert linear red reflectance must decrease from Type I to VI");
    prev_mel = gp.constitutive_eumelanin_01;
    prev_ita = gp.ita_deg;
    prev_r = gp.skin_albedo_linear[0];
  }

  // 3. Verify HIrisPlex-S single-SNP causal interventions & invalid-allele rejection
  {
    bs::HumanGenotype bad = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
    bad.snps.rs12913832_herc2_g = 3u;
    expect(!bs::validate_human_genotype(bad).empty(), "Diploid SNP dosage > 2 must be rejected");
    bad.snps.rs12913832_herc2_g = 2u;
    bad.age_years = 16.0;
    expect(!bs::validate_human_genotype(bad).empty(), "Under-18 age must be strictly rejected");

    bs::HumanGenotype g_blue = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
    bs::HumanGenotype g_brown = g_blue;
    g_brown.snps.rs12913832_herc2_g = 0u;
    expect(bs::evaluate_human_genotype(g_blue).iris_melanin_01 < 0.15f &&
           bs::evaluate_human_genotype(g_brown).iris_melanin_01 > 0.55f,
           "Flipping HERC2 rs12913832 GG->AA must switch blue iris to dark brown");
  }

  // 4. Verify Phase 6B Skin Physiology (Lee & Hwang 18-site thickness, Shuster aging, disease coupling!)
  {
    const auto gt_f23 = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
    bs::BodyGenome bg_f23{};
    bs::apply_genotype_to_body_genome(bg_f23, gt_f23);
    const auto sp_f23 = bs::physiology::evaluate_skin_physiology(bg_f23, gt_f23);

    bs::HumanGenotype gt_f85 = gt_f23;
    gt_f85.age_years = 85.0;
    bs::BodyGenome bg_f85{};
    bs::apply_genotype_to_body_genome(bg_f85, gt_f85);
    const auto sp_f85 = bs::physiology::evaluate_skin_physiology(bg_f85, gt_f85);

    bs::HumanGenotype gt_m25 = gt_f23;
    gt_m25.sex = bs::BiologicalSex::Male;
    gt_m25.age_years = 25.0;
    gt_m25.height_m = 1.80;
    bs::BodyGenome bg_m25{};
    bs::apply_genotype_to_body_genome(bg_m25, gt_m25);
    const auto sp_m25 = bs::physiology::evaluate_skin_physiology(bg_m25, gt_m25);

    expect(sp_f23.thickness_mm.upper_back_mm > sp_f23.thickness_mm.abdomen_mm &&
           sp_f23.thickness_mm.abdomen_mm > sp_f23.thickness_mm.forearm_mm &&
           sp_f23.thickness_mm.forearm_mm > sp_f23.thickness_mm.eyelid_mm,
           "Lee & Hwang 18-site thickness hierarchy must hold (upper back > abdomen > forearm > eyelid)");
    expect(sp_m25.mean_dermis_mm > sp_f23.mean_dermis_mm, "Male dermis must be thicker than female dermis");
    expect(sp_f85.mean_dermis_mm < sp_f23.mean_dermis_mm &&
           sp_f85.dermal_collagen_density_01 < sp_f23.dermal_collagen_density_01 &&
           sp_f85.sebum_production_01 < sp_f23.sebum_production_01,
           "Shuster aging (23y -> 85y) must thin dermis, reduce collagen & lower sebum");

    // Clinical disease chromophore coupling: Cirrhosis -> jaundice, Anemia -> pallor, COPD -> cyanosis
    bs::physiology::SystemicDiseaseStack st_cirr{};
    expect(bs::physiology::add_systemic_disease(st_cirr, bs::physiology::SystemicDiseaseKind::LiverCirrhosis, 0.90f),
           "Adding LiverCirrhosis to disease stack must succeed");
    const auto do_cirr = bs::physiology::evaluate_disease_panel(bg_f23, st_cirr);
    const auto sp_cirr = bs::physiology::evaluate_skin_physiology(bg_f23, gt_f23, &do_cirr);
    expect(sp_cirr.clinical_jaundice_01 > 0.35f && sp_cirr.shader.pigment[3] > 0.35f,
           "Decompensated cirrhosis must drive cutaneous jaundice uniform");

    bs::physiology::SystemicDiseaseStack st_ida{};
    expect(bs::physiology::add_systemic_disease(st_ida, bs::physiology::SystemicDiseaseKind::IronDeficiencyAnemia, 0.90f),
           "Adding IronDeficiencyAnemia to disease stack must succeed");
    const auto do_ida = bs::physiology::evaluate_disease_panel(bg_f23, st_ida);
    const auto sp_ida = bs::physiology::evaluate_skin_physiology(bg_f23, gt_f23, &do_ida);
    expect(sp_ida.clinical_pallor_01 > 0.35f && sp_ida.shader.pigment[2] < sp_f23.shader.pigment[2],
           "Severe iron-deficiency anemia must drive cutaneous pallor & reduced dermal Hb");

    bs::physiology::SystemicDiseaseStack st_copd{};
    expect(bs::physiology::add_systemic_disease(st_copd, bs::physiology::SystemicDiseaseKind::Copd, 0.95f),
           "Adding Copd to disease stack must succeed");
    expect(bs::physiology::add_systemic_disease(st_copd, bs::physiology::SystemicDiseaseKind::PulmonaryEmbolismDvt, 0.70f),
           "Adding PulmonaryEmbolismDvt to disease stack must succeed");
    const auto do_copd = bs::physiology::evaluate_disease_panel(bg_f23, st_copd);
    const auto sp_copd = bs::physiology::evaluate_skin_physiology(bg_f23, gt_f23, &do_copd);
    expect(sp_copd.clinical_cyanosis_01 > 0.25f && sp_copd.shader.surface[2] > 0.25f,
           "Severe hypoxemia (COPD + PE) must drive cutaneous cyanosis uniform");
  }

  // 5. Phase 6B 3D Biological Skin Geometry, Exact morph=1/rig=1 Invariance & Mons Pubis Elevation Audit!
  {
    std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
    if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
    bs::anatomy::OsteologySsmModel ssm;
    const bool has_ssm = ssm.load(ssm_path);
    if (has_ssm) {
      bs::anatomy::EnvelopeAtlas::register_search_dir_from_file(ssm_path);
    }

    auto build_body = [&](bs::BiologicalSex sex, double age_y, double h_m) {
      bs::HumanGenotype gt = bs::make_character_genotype_preset(bs::CharacterGenotypePreset::CanonicalFemale23);
      gt.sex = sex;
      gt.age_years = age_y;
      gt.height_m = h_m;
      bs::BodyGenome bg{};
      bs::apply_genotype_to_body_genome(bg, gt);
      const auto dim = bs::anatomy::derive_dimorphism_profile(bg);
      auto sk = has_ssm ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, bg, dim, true, 0.0f)
                        : bs::anatomy::build_isolated_bone(bg, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 2.2f);
      bs::anatomy::SkinBuildOptions skopt{};
      skopt.ensure_underlying_sat = true;
      const auto rep = bs::anatomy::attach_skin_to_skeleton(sk, bg, gt, skopt);
      expect(rep.conformed_to_live_sat, "Phase 6B skin must conform cleanly to live SAT substrate");
      expect(rep.layers_built >= 2u, "Phase 6B skin must emit torso and limb integument layers");
      return sk;
    };

    const auto sk_f23 = build_body(bs::BiologicalSex::Female, 23.0, 1.74);
    const auto sk_m25 = build_body(bs::BiologicalSex::Male, 25.0, 1.80);
    const auto sk_f85 = build_body(bs::BiologicalSex::Female, 85.0, 1.70);

    const auto aud_f = bs::anatomy::audit_skin_anatomy(sk_f23, false);
    const auto aud_m = bs::anatomy::audit_skin_anatomy(sk_m25, true);
    const auto aud_a = bs::anatomy::audit_skin_anatomy(sk_f85, false);

    std::printf("[skin_audit F23] layers=%zu verts=%zu tris=%zu nonFinite=%zu minClr=%.2fmm back=%.2fmm forearm=%.2fmm monsAboveComm=%.1fmm\n",
                aud_f.skin_layer_count, aud_f.total_vertices, aud_f.total_triangles, aud_f.non_finite_verts,
                aud_f.min_sat_clearance_mm, aud_f.mean_back_thickness_mm, aud_f.mean_forearm_thickness_mm,
                aud_f.female_mons_peak_above_commissure_mm);
    std::printf("[skin_audit M25] valid=%d minClr=%.2fmm back=%.2fmm forearm=%.2fmm | [F85] valid=%d minClr=%.2fmm\n",
                static_cast<int>(aud_m.valid), aud_m.min_sat_clearance_mm, aud_m.mean_back_thickness_mm,
                aud_m.mean_forearm_thickness_mm, static_cast<int>(aud_a.valid), aud_a.min_sat_clearance_mm);

    expect(aud_f.valid && aud_m.valid && aud_a.valid, "All three adult skin audits (F23, M25, F85) must pass");
    expect(aud_f.non_finite_verts == 0u && aud_m.non_finite_verts == 0u && aud_a.non_finite_verts == 0u,
           "Zero NaN/Inf vertices permitted in Phase 6B biological skin meshes");
    expect(aud_f.min_sat_clearance_mm >= 0.45f && aud_m.min_sat_clearance_mm >= 0.45f,
           "Strict non-penetration skin clearance over SAT >= 0.45 mm");
    if (aud_f.mean_back_thickness_mm > 0.1f && aud_f.mean_forearm_thickness_mm > 0.1f) {
      expect(aud_f.mean_back_thickness_mm > aud_f.mean_forearm_thickness_mm * 1.4f,
             "Upper-back biological dermis must be significantly thicker than forearm skin");
    }

    // Verify exact morph=1, rig=1 vertex & index invariance across F23, M25, F85!
    const auto* ft = find_part(sk_f23, "Skin_IntegumentTorso");
    const auto* mt = find_part(sk_m25, "Skin_IntegumentTorso");
    const auto* at = find_part(sk_f85, "Skin_IntegumentTorso");
    const auto* fl = find_part(sk_f23, "Skin_IntegumentLimbs");
    const auto* ml = find_part(sk_m25, "Skin_IntegumentLimbs");
    const auto* al = find_part(sk_f85, "Skin_IntegumentLimbs");
    expect(ft && mt && at && fl && ml && al, "Skin_IntegumentTorso and Skin_IntegumentLimbs must exist on F/M/Aged");
    if (ft && mt && at && fl && ml && al) {
      expect(ft->positions.size() == mt->positions.size() && ft->positions.size() == at->positions.size() &&
             ft->indices.size() == mt->indices.size() && ft->indices.size() == at->indices.size(),
             "Skin_IntegumentTorso must preserve exact 1:1 morph=1 topology across F23/M25/F85");
      expect(fl->positions.size() == ml->positions.size() && fl->positions.size() == al->positions.size() &&
             fl->indices.size() == ml->indices.size() && fl->indices.size() == al->indices.size(),
             "Skin_IntegumentLimbs must preserve exact 1:1 morph=1 topology across F23/M25/F85");
    }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    expect(part_exists(sk_f23, "Skin_IntegumentPerineal") && part_exists(sk_m25, "Skin_IntegumentPerineal"),
           "FULL edition must include morph-invariant Skin_IntegumentPerineal");
    const auto* fp = find_part(sk_f23, "Skin_IntegumentPerineal");
    const auto* mp = find_part(sk_m25, "Skin_IntegumentPerineal");
    const auto* ap = find_part(sk_f85, "Skin_IntegumentPerineal");
    if (fp && mp && ap) {
      expect(fp->positions.size() == mp->positions.size() && fp->positions.size() == ap->positions.size() &&
             fp->indices.size() == mp->indices.size() && fp->indices.size() == ap->indices.size(),
             "Skin_IntegumentPerineal must preserve exact 1:1 morph=1 topology across F23/M25/F85");
    }
    if (aud_f.female_mons_peak_above_commissure_mm > 0.1f) {
      expect(aud_f.female_mons_peak_above_commissure_mm >= 38.0f,
             "Female suprapubic mons pubis peak must sit anatomically superior (>= 38 mm above anterior commissure)");
    }
#else
    expect(!part_exists(sk_f23, "Skin_IntegumentPerineal"),
           "CENSORED edition must strictly exclude Skin_IntegumentPerineal");
#endif
  }

  if (g_failures == 0) {
    std::printf("[PASS] All Phase 6B HumanGenotype & Biological Skin checks passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[SUMMARY] %d failure(s)\n", g_failures);
  return 1;
}
