// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "physiology/renal_physiology.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

std::string find_file(const char* rel) {
  namespace fs = std::filesystem;
  for (const auto& base : {fs::path("."), fs::path(".."), fs::path("../..")}) {
    const auto p = base / rel;
    if (fs::exists(p)) return p.string();
  }
  return rel;
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  // 1. Clinical Renal, Urinary & Adrenal Physiology Verification
  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;
  f23.metabolic.skeletal_muscle_mass_index = 7.6;

  BodyGenome m25{};
  m25.sex = BiologicalSex::Male;
  m25.age_years = 25.0;
  m25.height_m = 1.78;
  m25.metabolic.skeletal_muscle_mass_index = 9.4;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;
  f85.height_m = 1.66;
  f85.metabolic.skeletal_muscle_mass_index = 6.2;

  RenalPhysiologyInput in_norm{};
  in_norm.map_mmhg = 92.0f;
  in_norm.hydration_state_01 = 0.55f;
  in_norm.bladder_fill_01 = 0.35f;
  const auto p_norm = evaluate_renal_physiology(f23, in_norm);

  RenalPhysiologyInput in_hi_map = in_norm;
  in_hi_map.map_mmhg = 135.0f;
  const auto p_hi_map = evaluate_renal_physiology(f23, in_hi_map);

  RenalPhysiologyInput in_hypo = in_norm;
  in_hypo.map_mmhg = 62.0f;
  const auto p_hypo = evaluate_renal_physiology(f23, in_hypo);

  RenalPhysiologyInput in_dehyd = in_norm;
  in_dehyd.hydration_state_01 = 0.08f;
  const auto p_dehyd = evaluate_renal_physiology(f23, in_dehyd);

  RenalPhysiologyInput in_water = in_norm;
  in_water.hydration_state_01 = 0.96f;
  const auto p_water = evaluate_renal_physiology(f23, in_water);

  RenalPhysiologyInput in_full = in_norm;
  in_full.bladder_fill_01 = 0.92f;
  const auto p_full = evaluate_renal_physiology(f23, in_full);

  const auto p_m25 = evaluate_renal_physiology(m25, in_norm);
  const auto p_f85 = evaluate_renal_physiology(f85, in_norm);

  std::printf("[renal_test] F23 norm: GFR=%.1f mL/min/1.73m2, RBF=%.0f mL/min, FF=%.2f, Cr=%.2f, ADH=%.2f, uOsm=%.0f, UOP=%.1f mL/h\n",
              p_norm.gfr_ml_min_173m2, p_norm.renal_blood_flow_ml_min, p_norm.filtration_fraction_01,
              p_norm.serum_creatinine_mg_dl, p_norm.adh_vasopressin_pg_ml, p_norm.urine_osmolarity_mosm_kg,
              p_norm.urine_output_ml_hr);
  std::printf("[renal_test] Dehyd uOsm=%.0f (UOP=%.1f) vs Water uOsm=%.0f (UOP=%.1f) | Hypo MAP62 Renin=%.2f vs Norm=%.2f | F85 GFR=%.1f\n",
              p_dehyd.urine_osmolarity_mosm_kg, p_dehyd.urine_output_ml_hr,
              p_water.urine_osmolarity_mosm_kg, p_water.urine_output_ml_hr,
              p_hypo.plasma_renin_ng_ml_hr, p_norm.plasma_renin_ng_ml_hr, p_f85.gfr_ml_min_173m2);

  expect(p_norm.gfr_ml_min_173m2 >= 98.0f && p_norm.gfr_ml_min_173m2 <= 128.0f, "Young adult eGFR healthy (98-128)");
  expect(p_norm.renal_blood_flow_ml_min >= 900.0f && p_norm.renal_blood_flow_ml_min <= 1350.0f, "Resting RBF ~20-22% CO");
  expect(p_norm.filtration_fraction_01 >= 0.16f && p_norm.filtration_fraction_01 <= 0.24f, "Filtration fraction ~18-21%");
  expect(p_norm.autoregulation_active && p_hi_map.autoregulation_active, "Myogenic/TGF autoregulation active 92-135 mmHg");
  expect(std::fabs(p_hi_map.gfr_ml_min_173m2 - p_norm.gfr_ml_min_173m2) < 6.0f, "GFR stays autoregulated across MAP 92 -> 135 mmHg");
  expect(!p_hypo.autoregulation_active && p_hypo.gfr_ml_min_173m2 < p_norm.gfr_ml_min_173m2 * 0.78f, "Hypotension MAP 62 drops GFR below autoregulation");
  expect(p_hypo.plasma_renin_ng_ml_hr > p_norm.plasma_renin_ng_ml_hr * 2.0f, "Hypotension stimulates RAAS renin surge");
  expect(p_hypo.aldosterone_ng_dl > p_norm.aldosterone_ng_dl * 1.4f, "RAAS raises adrenal zona glomerulosa aldosterone");
  expect(p_dehyd.adh_vasopressin_pg_ml > p_water.adh_vasopressin_pg_ml * 8.0f, "Dehydration surges hypothalamic ADH");
  expect(p_dehyd.urine_osmolarity_mosm_kg > 950.0f && p_water.urine_osmolarity_mosm_kg < 160.0f, "ADH controls urine osmolarity (55-1200 mOsm/kg)");
  expect(p_water.urine_output_ml_hr > p_dehyd.urine_output_ml_hr * 4.0f, "Water diuresis exceeds antidiuresis output");
  expect(p_full.detrusor_pressure_cmh2o > p_norm.detrusor_pressure_cmh2o + 3.0f && p_full.micturition_urge_01 > 0.85f, "Full bladder elevates detrusor pressure & urge");
  expect(p_m25.serum_creatinine_mg_dl > p_norm.serum_creatinine_mg_dl, "Adult male serum creatinine > female baseline");
  expect(p_f85.gfr_ml_min_173m2 < p_norm.gfr_ml_min_173m2 - 25.0f && p_f85.functional_nephrons_millions < p_norm.functional_nephrons_millions, "Adult aging shows physiological GFR & nephron decline");

  // 2. Load OpenSkeleton Clinical CT SSM & OrganAtlas (BORG0001 v2 Waves 1-5)
  const std::string ssm_path = find_file("vault_staging/openskeleton/bs_osteology_ssm.bin");
  OsteologySsmModel ssm;
  if (!ssm.load(ssm_path)) {
    std::printf("[renal_test] SSM not present at %s; skipping 3D atlas attachment checks.\n", ssm_path.c_str());
    return g_failures == 0 ? 0 : 1;
  }
  OrganAtlas::register_search_dir_from_file(ssm_path);
  const OrganAtlas* atlas = OrganAtlas::global();
  expect(atlas != nullptr && atlas->is_loaded(), "OrganAtlas BORG0001 loaded");

  size_t w5_count = 0u;
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::RenalUrinary)) ++w5_count;
  }
  std::printf("[renal_test] OrganAtlas total=%zu structures, Wave 5 Renal=%zu\n",
              atlas->structures().size(), w5_count);
  expect(w5_count >= 14u, "OrganAtlas contains all 14 curated Wave 5 renal/urinary/adrenal structures");

  // 3. Attach Waves 1-5 onto F23, M25, F85 skeletons and verify morph=1 fixed topology + 0 bone penetrations!
  auto build_full_viscera = [&](const BodyGenome& g, float bladder_fill, RenalViewMode vmode) {
    const auto dp = derive_dimorphism_profile(g);
    auto sk = ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, dp, true, 0.0f);
    CardiacOrganOptions co{}; co.cardiac_phase_01 = 0.85f;
    (void)attach_cardiac_organs_to_skeleton(sk, g, co);
    RespiratoryOrganOptions ro{}; ro.respiration_phase_01 = 0.20f;
    (void)attach_respiratory_organs_to_skeleton(sk, g, ro);
    HepatobiliaryOrganOptions ho{}; ho.respiration_phase_01 = 0.20f;
    (void)attach_hepatobiliary_organs_to_skeleton(sk, g, ho);
    GastrointestinalOrganOptions go{};
    (void)attach_gastrointestinal_organs_to_skeleton(sk, g, go);
    RenalOrganOptions rno{};
    rno.bladder_fill_01 = bladder_fill;
    rno.view_mode = vmode;
    rno.emit_audit_warnings = true;
    const auto rres = attach_renal_organs_to_skeleton(sk, g, rno);
    return std::make_pair(std::move(sk), rres);
  };

  auto [sk_f23, res_f23]       = build_full_viscera(f23, 0.30f, RenalViewMode::Intact);
  auto [sk_f23_full, res_full] = build_full_viscera(f23, 0.95f, RenalViewMode::Intact);
  auto [sk_m25, res_m25]       = build_full_viscera(m25, 0.30f, RenalViewMode::Intact);
  auto [sk_f85, res_f85]       = build_full_viscera(f85, 0.30f, RenalViewMode::Intact);
  auto [sk_cut, res_cut]       = build_full_viscera(f23, 0.35f, RenalViewMode::RenalCoronalCutaway);

  expect(res_f23.used_mri_atlas, "Wave 5 used MRI atlas");
  expect(res_f23.organ_mesh_parts_added == 4u, "4 Renal runtime mesh parts added (Kidneys, Adrenals, UretersBladder, RenalVessels)");
  expect(res_f23.total_vertices_added == res_m25.total_vertices_added &&
             res_f23.total_triangles_added == res_m25.total_triangles_added,
         "Wave 5 strict morph=1 fixed topology invariant F23 <-> M25");
  expect(res_f23.total_vertices_added == res_f85.total_vertices_added &&
             res_f23.total_triangles_added == res_f85.total_triangles_added,
         "Wave 5 strict morph=1 fixed topology invariant F23 <-> F85");
  expect(res_cut.procedural_structures_built >= 2u, "RenalCoronalCutaway built sculpted bilateral cortex & Malpighi pyramids section");

  const auto anat_f23  = audit_renal_anatomy(sk_f23, f23);
  const auto anat_full = audit_renal_anatomy(sk_f23_full, f23);
  const auto anat_m25  = audit_renal_anatomy(sk_m25, m25);
  const auto clr_f23   = audit_renal_abdominopelvic_clearance(sk_f23, 1.0f, true);
  const auto clr_full  = audit_renal_abdominopelvic_clearance(sk_f23_full, 1.0f, true);
  const auto clr_m25   = audit_renal_abdominopelvic_clearance(sk_m25, 1.0f, true);

  std::printf("[renal_test] F23 vols: LKid=%.1f, RKid=%.1f, Adrenals=%.1f, Bladder=%.1f (full=%.1f) cm3 | R-L Y=%.1f mm\n",
              anat_f23.left_kidney_volume_cm3, anat_f23.right_kidney_volume_cm3,
              anat_f23.adrenals_volume_cm3, anat_f23.bladder_volume_cm3, anat_full.bladder_volume_cm3,
              anat_f23.right_minus_left_kidney_y_mm);
  std::printf("[renal_test] F23 gaps: Kid-Adr=%.2f, Kid-Ure=%.2f, Ure-Blad=%.2f, Blad-Uthr=%.2f, Ves-AoIVC=%.2f mm | Blad-Rect dZ=%+.1f mm\n",
              anat_f23.kidney_to_adrenal_gap_mm, anat_f23.kidney_to_ureter_gap_mm,
              anat_f23.ureter_to_bladder_gap_mm, anat_f23.bladder_to_urethra_gap_mm,
              anat_f23.renal_vessel_to_great_vessel_gap_mm, anat_f23.bladder_anterior_to_rectum_mm);
  std::printf("[renal_test] BonePen: F23=%zu/%zu (max=%.2f mm) | FullBlad=%zu/%zu | M25=%zu/%zu (max=%.2f mm)\n",
              clr_f23.penetrating_verts, clr_f23.total_organ_verts, clr_f23.max_penetration_mm,
              clr_full.penetrating_verts, clr_full.total_organ_verts,
              clr_m25.penetrating_verts, clr_m25.total_organ_verts, clr_m25.max_penetration_mm);

  expect(anat_f23.valid, "F23 renal anatomy audit valid");
  expect(anat_m25.valid, "M25 renal anatomy audit valid");
  expect(anat_f23.left_kidney_volume_cm3 >= 70.0f && anat_f23.left_kidney_volume_cm3 <= 210.0f, "Left kidney volume realistic");
  expect(anat_f23.right_kidney_volume_cm3 >= 70.0f && anat_f23.right_kidney_volume_cm3 <= 210.0f, "Right kidney volume realistic");
  expect(anat_f23.right_minus_left_kidney_y_mm <= -8.0f && anat_f23.right_minus_left_kidney_y_mm >= -32.0f,
         "Right kidney sits ~10-25 mm lower than Left kidney (hepatic displacement)");
  expect(anat_f23.adrenals_volume_cm3 >= 8.0f && anat_f23.adrenals_volume_cm3 <= 30.0f, "Bilateral adrenal glands volume realistic");
  expect(anat_full.bladder_volume_cm3 > anat_f23.bladder_volume_cm3 * 1.25f, "Live 3D bladder visibly distends when filled");
  expect(anat_f23.kidney_to_adrenal_gap_mm < 6.0f, "Adrenal glands cap superior renal poles (< 6 mm)");
  expect(anat_f23.kidney_to_ureter_gap_mm < 5.0f, "Ureters/renal pelvis nest inside renal hilum (< 5 mm)");
  expect(anat_f23.ureter_to_bladder_gap_mm < 8.0f, "Ureters insert into bladder trigone (< 8 mm)");
  expect(anat_f23.bladder_to_urethra_gap_mm < 5.0f, "Urethra attaches seamlessly to bladder neck (< 5 mm)");
  expect(anat_f23.renal_vessel_to_great_vessel_gap_mm < 8.0f, "Renal/iliac vessels connect seamlessly to Aorta/IVC (< 8 mm)");
  expect(anat_f23.bladder_anterior_to_rectum_mm > 15.0f, "Urinary bladder sits strictly retropubic anterior to Rectum");
  expect(clr_f23.penetrating_verts == 0u, "F23 ZERO renal/urinary bone penetrations");
  expect(clr_full.penetrating_verts == 0u, "F23 distended bladder ZERO pelvic bone penetrations");
  expect(clr_m25.penetrating_verts == 0u, "M25 ZERO renal/urinary bone penetrations");

  if (g_failures == 0) {
    std::printf("[PASS] bs_renal_organ_test passed!\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] bs_renal_organ_test failed with %d error(s)\n", g_failures);
  return 1;
}
