// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "anatomy/pharynx_larynx_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/systemic_disease_engine.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] pharynx_larynx_test: %s\n", msg);
    std::exit(1);
  }
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;

  // 1. State & pathology parsers
  LarynxGlotticState gs{};
  check(parse_larynx_glottic_state("breathing", gs) && gs == LarynxGlotticState::QuietBreathing, "parse breathing");
  check(parse_larynx_glottic_state("inspiration", gs) && gs == LarynxGlotticState::DeepInspiration, "parse inspiration");
  check(parse_larynx_glottic_state("phonation", gs) && gs == LarynxGlotticState::PhonationModal, "parse phonation");
  check(parse_larynx_glottic_state("falsetto", gs) && gs == LarynxGlotticState::FalsettoHighPitch, "parse falsetto");
  check(parse_larynx_glottic_state("whisper", gs) && gs == LarynxGlotticState::Whisper, "parse whisper");
  check(parse_larynx_glottic_state("swallow", gs) && gs == LarynxGlotticState::SwallowingProtective, "parse swallow");
  check(!parse_larynx_glottic_state("invalid_state", gs), "reject invalid state");

  LarynxClinicalParams cp{};
  check(parse_larynx_pathology_preset("nodules", cp) && cp.vocal_nodules_01 > 0.8f, "parse nodules");
  check(parse_larynx_pathology_preset("reinke_edema", cp) && cp.reinke_edema_01 > 0.8f, "parse reinke");
  check(parse_larynx_pathology_preset("rln_paralysis", cp) && cp.rln_paralysis_l_01 > 0.8f, "parse rln");
  check(parse_larynx_pathology_preset("osa_tonsils", cp) && cp.tonsillar_hypertrophy_01 > 0.8f, "parse osa");

  // 2. Sexually dimorphic thyroid angle (90 deg male vs 120 deg female), vocal fold length & Titze F0 acoustics
  BodyGenome gm{}, gf{}, g90{};
  gm.sex = BiologicalSex::Male;   gm.age_years = 26.0; gm.height_m = 1.78;
  gf.sex = BiologicalSex::Female; gf.age_years = 24.0; gf.height_m = 1.68;
  g90.sex = BiologicalSex::Female; g90.age_years = 90.0; g90.height_m = 1.64;

  const LarynxClinicalParams healthy{};
  const auto ph_m_modal = evaluate_larynx_physiology(gm, LarynxGlotticState::PhonationModal, healthy);
  const auto ph_f_modal = evaluate_larynx_physiology(gf, LarynxGlotticState::PhonationModal, healthy);
  const auto ph_f_fals  = evaluate_larynx_physiology(gf, LarynxGlotticState::FalsettoHighPitch, healthy);
  const auto ph_m_insp  = evaluate_larynx_physiology(gm, LarynxGlotticState::DeepInspiration, healthy);
  const auto ph_m_quiet = evaluate_larynx_physiology(gm, LarynxGlotticState::QuietBreathing, healthy);
  const auto ph_m_whisp = evaluate_larynx_physiology(gm, LarynxGlotticState::Whisper, healthy);
  const auto ph_m_swal  = evaluate_larynx_physiology(gm, LarynxGlotticState::SwallowingProtective, healthy);

  check(ph_m_modal.thyroid_angle_deg < 95.0f && ph_f_modal.thyroid_angle_deg > 115.0f,
        "Male 90 deg Adam's apple vs female 120 deg thyroid arch");
  check(ph_m_modal.vocal_fold_length_mm > ph_f_modal.vocal_fold_length_mm + 4.0f,
        "Adult male vocal folds longer than female vocal folds");
  check(ph_m_modal.fundamental_freq_hz > 90.0f && ph_m_modal.fundamental_freq_hz < 145.0f,
        "Male modal F0 in physiological ~115 Hz range");
  check(ph_f_modal.fundamental_freq_hz > 180.0f && ph_f_modal.fundamental_freq_hz < 250.0f,
        "Female modal F0 in physiological ~215 Hz range");
  check(ph_f_fals.vocal_fold_length_mm > ph_f_modal.vocal_fold_length_mm * 1.12f &&
        ph_f_fals.fundamental_freq_hz > ph_f_modal.fundamental_freq_hz * 1.65f,
        "Falsetto cricothyroid elongation stretches folds & raises F0 sharply");
  check(ph_m_insp.glottic_area_mm2 > ph_m_quiet.glottic_area_mm2 * 1.45f &&
        ph_m_quiet.glottic_area_mm2 > ph_m_whisp.glottic_area_mm2 &&
        ph_m_swal.glottic_area_mm2 == 0.0f,
        "Strict glottic airway area ordering: DeepInspiration > Quiet > Whisper > Swallowing (0 mm^2)");
  check(ph_m_swal.epiglottis_tilt_deg > 70.0f && ph_m_insp.epiglottis_tilt_deg < 15.0f,
        "Swallowing retroflexes epiglottis > 70 deg over laryngeal vestibule");

  // 3. Systemic disease & geriatric presbyphonia coupling (GERD, COPD, OSA, RLN paralysis, 90y)
  physiology::SystemicDiseaseStack ds{};
  check(physiology::add_systemic_disease(ds, physiology::SystemicDiseaseKind::Gerd, 0.90f), "add GERD");
  check(physiology::add_systemic_disease(ds, physiology::SystemicDiseaseKind::Copd, 0.85f), "add COPD");
  check(physiology::add_systemic_disease(ds, physiology::SystemicDiseaseKind::ObstructiveSleepApnea, 0.90f), "add OSA");
  LarynxClinicalParams res_clin{};
  const auto ph_dis = evaluate_larynx_physiology(gm, LarynxGlotticState::PhonationModal, healthy, &ds, &res_clin);
  check(res_clin.laryngitis_gerd_01 > 0.70f && res_clin.reinke_edema_01 > 0.55f &&
        res_clin.tonsillar_hypertrophy_01 > 0.65f && ph_dis.brodsky_tonsil_grade >= 3u,
        "GERD/COPD/OSA couple cleanly into laryngitis, Reinke's edema & Brodsky Grade 3-4 tonsils");
  check(ph_dis.fundamental_freq_hz < ph_m_modal.fundamental_freq_hz - 12.0f,
        "Reinke's edema lowers phonation F0 via increased fold mass");

  LarynxClinicalParams rln_c{};
  rln_c.rln_paralysis_l_01 = 1.0f;
  const auto ph_rln = evaluate_larynx_physiology(gm, LarynxGlotticState::DeepInspiration, rln_c);
  check(ph_rln.arytenoid_abduction_r_01 > 0.90f && ph_rln.arytenoid_abduction_l_01 < 0.20f,
        "Unilateral Left RLN palsy fixes Left vocal fold paramedian while Right abducts fully");

  LarynxClinicalParams c90{};
  (void)evaluate_larynx_physiology(g90, LarynxGlotticState::PhonationModal, healthy, nullptr, &c90);
  check(c90.presbyphonia_bowing_01 > 0.60f, "Geriatric 90y induces presbyphonia vocal fold bowing");

  // 4. Full 3D anatomical mesh synthesis across healthy, laryngoscopy cutaway, sagittal cutaway & pathology!
  auto sk_full = build_isolated_bone(gm, BoneIsolationTarget::CraniumMandible, 2.0f);
  PharynxLarynxBuildOptions opt{};
  opt.state = LarynxGlotticState::PhonationModal;
  opt.clinical.vocal_nodules_01 = 0.90f;
  opt.clinical.tonsillar_hypertrophy_01 = 0.80f;
  const auto rep_full = attach_pharynx_larynx_to_skeleton(sk_full, gm, opt);
  check(rep_full.valid && rep_full.non_finite_verts == 0u && rep_full.layers_built == 4u,
        "All 4 pharynx/larynx 3D layers valid & finite");

  auto sk_sag = build_isolated_bone(gf, BoneIsolationTarget::CraniumMandible, 2.0f);
  opt.state = LarynxGlotticState::SwallowingProtective;
  opt.sagittal_cutaway_mode = true;
  const auto rep_sag = attach_pharynx_larynx_to_skeleton(sk_sag, gf, opt);
  check(rep_sag.valid && rep_sag.non_finite_verts == 0u && rep_sag.framework_triangles < rep_full.framework_triangles,
        "Sagittal cutaway clips right half cleanly with zero NaN");

  std::printf("[PASS] pharynx_larynx_test: M(L=%.1fmm F0=%.0fHz th=%.0fdeg) F(L=%.1fmm F0=%.0fHz fals=%.0fHz) "
              "| area(insp=%.0f quiet=%.0f whisp=%.0f swal=%.0fmm2) | tris(fw=%zu muc=%zu vf=%zu mus=%zu)\n",
              ph_m_modal.vocal_fold_length_mm, ph_m_modal.fundamental_freq_hz, ph_m_modal.thyroid_angle_deg,
              ph_f_modal.vocal_fold_length_mm, ph_f_modal.fundamental_freq_hz, ph_f_fals.fundamental_freq_hz,
              ph_m_insp.glottic_area_mm2, ph_m_quiet.glottic_area_mm2, ph_m_whisp.glottic_area_mm2, ph_m_swal.glottic_area_mm2,
              rep_full.framework_triangles, rep_full.mucosa_tonsil_triangles, rep_full.vocal_fold_triangles, rep_full.muscle_triangles);
  return 0;
}
