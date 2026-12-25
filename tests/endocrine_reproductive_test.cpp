// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/endocrine_reproductive_physiology.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, msg);
    ++g_failures;
  }
}

#define BS_CHECK(cond, msg) check((cond), (msg), __LINE__)

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  // 1. Clinical Adult Endocrine & Reproductive Physiology Verification (18-95y)
  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;

  BodyGenome m85 = m25;
  m85.age_years = 85.0;

  const auto pf23 = evaluate_endocrine_reproductive_physiology(f23, {14.0f, 0.15f, 1.0f, 0.25f});
  const auto pf85 = evaluate_endocrine_reproductive_physiology(f85, {14.0f, 0.15f, 1.0f, 0.25f});
  const auto pm25 = evaluate_endocrine_reproductive_physiology(m25, {14.0f, 0.15f, 1.0f, 0.25f});
  const auto pm85 = evaluate_endocrine_reproductive_physiology(m85, {14.0f, 0.15f, 1.0f, 0.25f});

  std::printf("[endo_test] F23: TSH=%.2f fT4=%.1f Thyr=%.1fcm3 Thym=%.1fcm3(%.0f%% lymph) E2=%.0f LH=%.1f Ut=%.1f Ov=%.1f\n",
              pf23.tsh_miu_l, pf23.free_t4_pmol_l, pf23.thyroid_volume_cm3,
              pf23.thymus_volume_cm3, pf23.thymus_lymphoid_fraction * 100.0f,
              pf23.estradiol_pg_ml, pf23.lh_iu_l, pf23.uterus_volume_cm3, pf23.bilateral_ovary_volume_cm3);
  std::printf("[endo_test] F85: PostMeno=%d FSH=%.1f E2=%.1f Thym=%.1fcm3(%.0f%% lymph) Ut=%.1f Ov=%.1f\n",
              pf85.is_postmenopausal ? 1 : 0, pf85.fsh_iu_l, pf85.estradiol_pg_ml,
              pf85.thymus_volume_cm3, pf85.thymus_lymphoid_fraction * 100.0f,
              pf85.uterus_volume_cm3, pf85.bilateral_ovary_volume_cm3);
  std::printf("[endo_test] M25->M85: T=%.0f->%.0f ng/dL, Prostate(BPH)=%.1f->%.1f cm3\n",
              pm25.total_testosterone_ng_dl, pm85.total_testosterone_ng_dl,
              pm25.prostate_volume_cm3, pm85.prostate_volume_cm3);

  BS_CHECK(pf23.tsh_miu_l >= 0.4f && pf23.tsh_miu_l <= 4.0f, "F23 euthyroid TSH in [0.4, 4.0] mIU/L");
  BS_CHECK(pf23.free_t4_pmol_l >= 12.0f && pf23.free_t4_pmol_l <= 22.0f, "F23 Free T4 in [12, 22] pmol/L");
  BS_CHECK(pf23.ionized_ca_mmol_l >= 1.15f && pf23.ionized_ca_mmol_l <= 1.30f, "Ionized Ca2+ tightly regulated");
  BS_CHECK(pm25.thyroid_volume_cm3 > pf23.thyroid_volume_cm3, "Adult male thyroid volume > female");
  BS_CHECK(pf85.thymus_volume_cm3 < pf23.thymus_volume_cm3 * 0.65f, "Steinmann thymic involution shrinks volume by age 85");
  BS_CHECK(pf85.thymus_lymphoid_fraction < 0.12f && pf23.thymus_lymphoid_fraction > 0.45f,
           "Thymus undergoes progressive lymphoid-to-adipose involution");
  BS_CHECK(!pf23.is_postmenopausal && pf85.is_postmenopausal, "Menopausal transition across 51y");
  BS_CHECK(pf85.fsh_iu_l > 40.0f && pf85.estradiol_pg_ml < 25.0f, "Post-menopausal hypergonadotropic hypoestrogenism");
  BS_CHECK(pf85.uterus_volume_cm3 < pf23.uterus_volume_cm3 * 0.65f, "Post-menopausal uterine involution");
  BS_CHECK(pm85.prostate_volume_cm3 > pm25.prostate_volume_cm3 * 1.75f, "Berry BPH prostate growth 25y -> 85y");
  BS_CHECK(pm85.total_testosterone_ng_dl < pm25.total_testosterone_ng_dl, "Male testosterone declines with adult aging");

  // 2. Load OpenSkeleton SSM & OrganAtlas
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  OsteologySsmModel ssm;
  BS_CHECK(ssm.load(ssm_path), "OpenSkeleton SSM must load");
  OrganAtlas::register_search_dir_from_file(ssm_path);

  auto sk_f23 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f23, derive_dimorphism_profile(f23), true, 0.0f);
  auto sk_f85 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, f85, derive_dimorphism_profile(f85), true, 0.0f);
  auto sk_m25 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, m25, derive_dimorphism_profile(m25), true, 0.0f);
  auto sk_m85 = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, m85, derive_dimorphism_profile(m85), true, 0.0f);

  // Attach Airway + GI Rectum + Urinary Bladder on F23/M25 to test exact live 3-compartment pelvimetry!
  RespiratoryOrganOptions ropt{};
  ropt.lung_mode = LungViewMode::AirwayOnly;
  ropt.include_diaphragm = false;
  ropt.include_bronchial_tree = false;
  (void)attach_respiratory_organs_to_skeleton(sk_f23, f23, ropt);
  GastrointestinalOrganOptions gopt{};
  gopt.view_mode = GastrointestinalViewMode::LowerGiColonFocus;
  gopt.include_gi_vessels = false;
  (void)attach_gastrointestinal_organs_to_skeleton(sk_f23, f23, gopt);
  (void)attach_gastrointestinal_organs_to_skeleton(sk_m25, m25, gopt);
  RenalOrganOptions rnopt{};
  rnopt.view_mode = RenalViewMode::UrinaryTractOnly;
  (void)attach_renal_organs_to_skeleton(sk_f23, f23, rnopt);
  (void)attach_renal_organs_to_skeleton(sk_m25, m25, rnopt);

  // Also verify isolated PelvisSacrum (no bladder/rectum attached) uses the exact same S4-S5 pelvimetry!
  auto sk_pf = ssm.evaluate_region(BoneIsolationTarget::PelvisSacrum, f23, derive_dimorphism_profile(f23), true, 0.0f);
  auto sk_pm = ssm.evaluate_region(BoneIsolationTarget::PelvisSacrum, m25, derive_dimorphism_profile(m25), true, 0.0f);

  EndocrineReproductiveOptions eopt{};
  const auto res_f23 = attach_endocrine_reproductive_organs_to_skeleton(sk_f23, f23, eopt);
  const auto res_f85 = attach_endocrine_reproductive_organs_to_skeleton(sk_f85, f85, eopt);
  const auto res_m25 = attach_endocrine_reproductive_organs_to_skeleton(sk_m25, m25, eopt);
  const auto res_m85 = attach_endocrine_reproductive_organs_to_skeleton(sk_m85, m85, eopt);
  EndocrineReproductiveOptions pe_opt{};
  pe_opt.view_mode = EndocrineViewMode::ReproductiveOnly;
  (void)attach_endocrine_reproductive_organs_to_skeleton(sk_pf, f23, pe_opt);
  (void)attach_endocrine_reproductive_organs_to_skeleton(sk_pm, m25, pe_opt);
  (void)res_f85; (void)res_m25; (void)res_m85;

  const auto ana_f23 = audit_endocrine_reproductive_anatomy(sk_f23, f23);
  const auto ana_f85 = audit_endocrine_reproductive_anatomy(sk_f85, f85);
  const auto ana_m25 = audit_endocrine_reproductive_anatomy(sk_m25, m25);
  const auto ana_m85 = audit_endocrine_reproductive_anatomy(sk_m85, m85);
  const auto ana_pf  = audit_endocrine_reproductive_anatomy(sk_pf, f23);
  const auto ana_pm  = audit_endocrine_reproductive_anatomy(sk_pm, m25);
  (void)ana_m85; (void)ana_pf; (void)ana_pm;
  const auto clr_f23 = audit_endocrine_reproductive_clearance(sk_f23, 1.5f, true);
  const auto clr_m25 = audit_endocrine_reproductive_clearance(sk_m25, 1.5f, true);
  const auto clr_pf  = audit_endocrine_reproductive_clearance(sk_pf, 1.5f, true);
  const auto clr_pm  = audit_endocrine_reproductive_clearance(sk_pm, 1.5f, true);

  std::printf("[endo_test] F23 3D: Thyr=%.1fcm3 (midErr=%.2fmm, trachGap=%.2fmm) Thym=%.1f->%.1fcm3 | BonePen=%zu/%zu\n",
              ana_f23.thyroid_volume_cm3, ana_f23.thyroid_midline_err_mm, ana_f23.thyroid_to_trachea_gap_mm,
              ana_f23.thymus_volume_cm3, ana_f85.thymus_volume_cm3,
              clr_f23.penetrating_verts, clr_f23.total_organ_verts);

  BS_CHECK(res_f23.used_mri_atlas, "Wave 7 must load BP3D MRI Thymus/Artery/Prostate/SV from OrganAtlas");
  BS_CHECK(ana_f23.valid, "F23 endocrine anatomy must be valid");
  BS_CHECK(ana_f23.thyroid_volume_cm3 >= 8.0f && ana_f23.thyroid_volume_cm3 <= 30.0f, "F23 Thyroid 3D volume physiological");
  BS_CHECK(ana_f23.thyroid_midline_err_mm < 5.0f, "Thyroid centered cleanly on cervical midline");
  BS_CHECK(ana_f23.thyroid_to_trachea_gap_mm < 6.0f, "Thyroid tightly hugs live trachea");
  BS_CHECK(ana_f85.thymus_volume_cm3 < ana_f23.thymus_volume_cm3 * 0.72f, "3D Thymus shrinks cleanly from 23y to 85y");
  BS_CHECK(clr_f23.penetrating_verts == 0u, "Zero F23 Wave 7 bone penetrations");
  BS_CHECK(clr_m25.penetrating_verts == 0u, "Zero M25 Wave 7 bone penetrations");
  BS_CHECK(clr_pf.penetrating_verts == 0u && clr_pm.penetrating_verts == 0u,
           "Zero isolated PelvisSacrum bone penetrations");

#if BS_EDITION_FULL
  std::printf("[endo_test] FULL Edition Repro 3D: F23 Ut=%.1f->%.1fcm3, Ov=%.1f->%.1fcm3 (tris=%zu) | M25 Pr=%.1f->%.1fcm3, SV=%.1fcm3, Testes=%.1fcm3 (tris=%zu)\n",
              ana_f23.uterus_volume_cm3, ana_f85.uterus_volume_cm3,
              ana_f23.ovaries_volume_cm3, ana_f85.ovaries_volume_cm3, res_f23.total_triangles_added,
              ana_m25.prostate_volume_cm3, ana_m85.prostate_volume_cm3,
              ana_m25.seminal_vesicles_volume_cm3, ana_m25.testes_volume_cm3, res_m25.total_triangles_added);
  std::printf("[endo_test] Pelvimetry F23 Full: retropubicClr=%.1fmm, fundusAboveSym=%.1fmm, postToBlad=%.1fmm, antToRect=%.1fmm | PelvisSacrum: retropubicClr=%.1fmm, fundusAboveSym=%.1fmm\n",
              ana_f23.uterus_retropubic_clearance_mm, ana_f23.uterus_fundus_above_symphysis_mm,
              ana_f23.uterus_posterior_to_bladder_mm, ana_f23.uterus_anterior_to_rectum_mm,
              ana_pf.uterus_retropubic_clearance_mm, ana_pf.uterus_fundus_above_symphysis_mm);
  std::printf("[endo_test] Pelvimetry M25 Full: prostRetropubicClr=%.1fmm | PelvisSacrum: prostRetropubicClr=%.1fmm\n",
              ana_m25.prostate_retropubic_clearance_mm, ana_pm.prostate_retropubic_clearance_mm);
  BS_CHECK(ana_f23.uterus_volume_cm3 >= 35.0f && ana_f23.uterus_volume_cm3 <= 125.0f, "F23 Uterus 3D volume physiological");
  BS_CHECK(ana_f85.uterus_volume_cm3 < ana_f23.uterus_volume_cm3 * 0.70f, "F85 3D Uterus menopausal involution");
  BS_CHECK(ana_f23.ovaries_volume_cm3 >= 4.0f && ana_f23.ovaries_volume_cm3 <= 28.0f, "F23 bilateral ovaries 3D volume");
  BS_CHECK(ana_f23.uterus_between_bladder_rectum_ok > 0.5f, "Female Uterus strictly seated between Bladder and Rectum");
  BS_CHECK(ana_f23.uterus_retropubic_clearance_mm > 3.0f && ana_pf.uterus_retropubic_clearance_mm > 3.0f,
           "Female Uterus strictly posterior to Pubic Symphysis (zero uterine prolapse!)");
  BS_CHECK(ana_f23.uterus_fundus_above_symphysis_mm >= 45.0f && ana_pf.uterus_fundus_above_symphysis_mm >= 45.0f,
           "Female Uterus fundus elevated cleanly above superior pubic border");
  BS_CHECK(ana_f23.uterus_posterior_to_bladder_mm >= 12.0f, "Female Uterus centroid strictly posterior to Urinary Bladder");
  BS_CHECK(ana_f23.uterus_anterior_to_rectum_mm >= 20.0f, "Female Uterus centroid strictly anterior to Rectum");
  BS_CHECK(ana_m25.prostate_volume_cm3 >= 10.0f && ana_m25.prostate_volume_cm3 <= 36.0f, "M25 Prostate 3D volume");
  BS_CHECK(ana_m85.prostate_volume_cm3 > ana_m25.prostate_volume_cm3 * 1.60f, "M85 3D Prostate Berry BPH enlargement");
  BS_CHECK(ana_m25.seminal_vesicles_volume_cm3 >= 2.0f, "M25 bilateral 9-coil Seminal Vesicles + pelvic Vas 3D volume");
  BS_CHECK(ana_m25.testes_volume_cm3 >= 20.0f && ana_m25.testes_volume_cm3 <= 62.0f,
           "M25 bilateral Testes + Epididymides 3D volume physiological");
  BS_CHECK(ana_m25.prostate_inferior_to_bladder_ok > 0.5f, "Male Prostate seated cleanly below urinary bladder neck");
  BS_CHECK(ana_m25.prostate_retropubic_clearance_mm >= 6.0f && ana_pm.prostate_retropubic_clearance_mm >= 6.0f,
           "Male Prostate retains clinical retropubic Space of Retzius clearance (>= 6 mm)");
  BS_CHECK(res_f23.total_triangles_added > 30000u && res_m25.total_triangles_added > 28000u,
           "Sub-millimeter v78 Female & Male reproductive meshes must satisfy clinical-atlas triangle fidelity");

  // Verify PelvicSagittalCutaway mode on both Female & Male
  EndocrineReproductiveOptions cut_opt{};
  cut_opt.view_mode = EndocrineViewMode::PelvicSagittalCutaway;
  const auto cut_f = attach_endocrine_reproductive_organs_to_skeleton(sk_f23, f23, cut_opt);
  const auto cut_m = attach_endocrine_reproductive_organs_to_skeleton(sk_m25, m25, cut_opt);
  BS_CHECK(cut_f.total_triangles_added > 15000u && cut_m.total_triangles_added > 14000u,
           "PelvicSagittalCutaway must build sub-mm 4-layer Uterus+Ovary & McNeal Prostate+Testis cutaways");

  // Verify strict morph=1, rig=1 fixed topology across Female/Male/Age85 when preserve_morph_topology=true!
  EndocrineReproductiveOptions m_opt{};
  m_opt.preserve_morph_topology = true;
  const auto mf = attach_endocrine_reproductive_organs_to_skeleton(sk_f23, f23, m_opt);
  const auto mm = attach_endocrine_reproductive_organs_to_skeleton(sk_m25, m25, m_opt);
  const auto ma = attach_endocrine_reproductive_organs_to_skeleton(sk_f85, f85, m_opt);
  BS_CHECK(mf.total_vertices_added == mm.total_vertices_added && mf.total_vertices_added == ma.total_vertices_added &&
           mf.total_triangles_added == mm.total_triangles_added && mf.total_triangles_added == ma.total_triangles_added,
           "preserve_morph_topology=true must enforce exact morph=1, rig=1 topology across F23/M25/F85");
#else
  BS_CHECK(res_f23.organ_mesh_parts_added == 1u && res_m25.organ_mesh_parts_added == 1u,
           "CENSORED edition must emit strictly medical-neutral Organ_EndocrineGlands only");
  BS_CHECK(ana_f23.uterus_volume_cm3 == 0.0f && ana_m25.prostate_volume_cm3 == 0.0f,
           "CENSORED edition must omit reproductive meshes");
#endif

  if (g_failures == 0) {
    std::printf("[PASS] bs_endocrine_reproductive_test (Phase 4 Wave 7 Thyroid/Parathyroids/Thymus + Edition-Aware Repro + morph=1)\n");
  }
  return g_failures ? 1 : 0;
}
