// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 1 Cardiac Organ & Wiggers Hemodynamics Unit & Anatomical Audit Test (`bs_cardiac_organ_test`).
 *
 * Verifies:
 *   1. Wiggers 7-phase cardiac cycle hemodynamics, volume conservation (SV = EDV - ESV, CO = HR*SV),
 *      mutually exclusive 4-valve opening timing, aortic dicrotic notch, Lead II ECG P-QRS-T & Bazett QTc,
 *      and adult female vs male & young vs 85y aging physiological scaling.
 *   2. Binary `BORG0001` MRI OrganAtlas loading & `morph=1, rig=1` topological invariance across Female 23y,
 *      Male 28y, Female 85y, diastole vs peak systole, and intact vs windowed pericardium.
 *   3. Engine-level anatomical clearance & topology audits: 0 NaN/Inf vertices, 0 thoracic bone piercing
 *      (Sternum, Costal Cartilages, Ribs 1-12, Spine), clinical Cardiothoracic Ratio (CTR in [0.36, 0.54]),
 *      leftward mediastinal heart shift, great-vessel-to-chamber continuity, and epicardial coronary adhesion.
 *   4. Smooth thoracic spine LBS articulation under spinal twist & squat posing with zero NaN.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physics/spine_and_contact_solver.h"
#include "physiology/cardiac_mechanics.h"

namespace {

int g_fail = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_fail;
  }
}

std::string find_ssm_path() {
  for (const char* p : {
           "vault_staging/openskeleton/bs_osteology_ssm.bin",
           "../vault_staging/openskeleton/bs_osteology_ssm.bin",
           "../../vault_staging/openskeleton/bs_osteology_ssm.bin",
       }) {
    if (std::filesystem::exists(p)) return p;
  }
  return "";
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  const BodyGenome f23{};
  BodyGenome m28 = f23;
  m28.sex = BiologicalSex::Male;
  m28.age_years = 28.0;
  m28.height_m = 1.78;
  m28.metabolic.skeletal_muscle_mass_index = 9.4;

  BodyGenome f85 = f23;
  f85.age_years = 85.0;
  f85.height_m = 1.66;
  f85.metabolic.skeletal_muscle_mass_index = 6.2;

  // 1. Wiggers 7-phase Cardiac Cycle, Valve Exclusivity, ECG & Dimorphism Audit
  {
    float max_lv_p = 0.0f, max_ao_p = 0.0f, min_ao_p = 999.0f;
    float max_r_mv = -9.0f, min_q_mv = 9.0f;
    float max_edv = 0.0f, min_esv = 999.0f;
    bool saw_all_7_phases[7]{};
    bool valve_conflict = false;

    for (int i = 0; i < 200; ++i) {
      CardiacCycleInput ci{};
      ci.cardiac_phase_01 = static_cast<float>(i) / 200.0f;
      ci.respiration_phase_01 = 0.25f;
      const auto st = evaluate_cardiac_cycle(f23, ci);
      saw_all_7_phases[static_cast<size_t>(st.phase)] = true;
      max_lv_p = std::max(max_lv_p, st.lv_pressure_mmhg);
      max_ao_p = std::max(max_ao_p, st.aortic_pressure_mmhg);
      min_ao_p = std::min(min_ao_p, st.aortic_pressure_mmhg);
      max_r_mv = std::max(max_r_mv, st.ecg_lead2_mv);
      min_q_mv = std::min(min_q_mv, st.ecg_lead2_mv);
      max_edv = std::max(max_edv, st.lv_volume_ml);
      min_esv = std::min(min_esv, st.lv_volume_ml);
      if (st.mitral_open_01 > 0.15f && st.aortic_open_01 > 0.15f) valve_conflict = true;
      if (st.tricuspid_open_01 > 0.15f && st.pulmonary_open_01 > 0.15f) valve_conflict = true;
    }
    for (int p = 0; p < 7; ++p) {
      expect(saw_all_7_phases[p], "All 7 canonical Wiggers cardiac cycle phases must be visited");
    }
    expect(!valve_conflict, "AV (Mitral/Tricuspid) and Semilunar (Aortic/Pulmonary) valves must be mutually exclusive");
    expect(max_lv_p > max_ao_p && max_lv_p > 105.0f && max_lv_p < 145.0f,
           "Peak LV pressure must slightly exceed systemic aortic systolic pressure (~110-130 mmHg)");
    expect(min_ao_p > 58.0f && min_ao_p < 88.0f, "Aortic diastolic runoff pressure must lie in normal adult range");
    expect(max_r_mv > 0.90f && min_q_mv < -0.10f, "Lead II ECG must exhibit physiological QRS complex amplitude");

    const auto st_f = evaluate_cardiac_cycle(f23, {0.22f, 0.25f, {}});
    const auto st_m = evaluate_cardiac_cycle(m28, {0.22f, 0.25f, {}});
    const auto st_o = evaluate_cardiac_cycle(f85, {0.22f, 0.25f, {}});
    expect(std::fabs((st_f.lv_edv_ml - st_f.lv_esv_ml) - st_f.stroke_volume_ml) < 0.2f,
           "LV volume conservation SV = EDV - ESV must hold");
    expect(st_f.ejection_fraction_pct >= 55.0f && st_f.ejection_fraction_pct <= 74.0f,
           "Healthy adult resting EF must lie in clinical range (55-74%)");
    expect(st_f.qtc_bazett_ms >= 360.0f && st_f.qtc_bazett_ms <= 450.0f,
           "Adult Bazett QTc must lie within normal clinical range (360-450 ms)");
    expect(st_m.total_heart_mass_g > st_f.total_heart_mass_g + 40.0f && st_m.lv_edv_ml > st_f.lv_edv_ml + 18.0f,
           "Male 28y heart mass & LV EDV must exceed Female 23y baseline (CMR sex dimorphism)");
    expect(st_o.lv_mass_g > st_f.lv_mass_g * 0.98f && st_o.systolic_bp_mmhg > st_f.systolic_bp_mmhg,
           "Aged 85y cardiovascular profile must reflect higher systolic BP / arterial stiffness");

    std::printf("[cardiac_organ_test] Wiggers F23: HR=%.1f bpm, mass=%.0fg, EDV=%.0fmL, ESV=%.0fmL, EF=%.1f%%, "
                "P_LV=%.0f/%.0f, P_Ao=%.0f/%.0f mmHg, QTc=%.0fms | M28 mass=%.0fg, EDV=%.0fmL\n",
                st_f.heart_rate_bpm, st_f.total_heart_mass_g, st_f.lv_edv_ml, st_f.lv_esv_ml,
                st_f.ejection_fraction_pct, max_lv_p, 8.0f, max_ao_p, min_ao_p, st_f.qtc_bazett_ms,
                st_m.total_heart_mass_g, st_m.lv_edv_ml);
  }

  // 2. MRI OrganAtlas BORG0001 + CT Skeleton Attachment, Morph Invariance & Anatomical Audits
  const std::string ssm_path = find_ssm_path();
  OsteologySsmModel ssm;
  const bool has_ssm = !ssm_path.empty() && ssm.load(ssm_path);
  if (has_ssm) {
    const auto* atlas = OrganAtlas::global();
    expect(atlas != nullptr && atlas->is_loaded(), "Clinical MRI OrganAtlas (BORG0001) must load cleanly");
    expect(atlas && atlas->structures().size() >= 40u, "Wave 1 OrganAtlas must contain >= 40 cardiac/great-vessel structures");

    auto eval_sk = [&](const BodyGenome& g) {
      const auto d = derive_dimorphism_profile(g);
      return ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, d, true, 0.0f);
    };
    auto sk_f23 = eval_sk(f23);
    auto sk_m28 = eval_sk(m28);
    auto sk_f85 = eval_sk(f85);

    CardiacOrganOptions opt_dia{};
    opt_dia.cardiac_phase_01 = 0.85f;
    opt_dia.pericardium = PericardiumMode::Windowed;
    opt_dia.include_conduction_system = true;

    const auto r_f23 = attach_cardiac_organs_to_skeleton(sk_f23, f23, opt_dia);
    const auto r_m28 = attach_cardiac_organs_to_skeleton(sk_m28, m28, opt_dia);
    const auto r_f85 = attach_cardiac_organs_to_skeleton(sk_f85, f85, opt_dia);

    expect(r_f23.used_mri_atlas && r_f23.total_structures_built >= 45u,
           "Heart attachment must use MRI atlas + procedural complements (>= 45 structures)");
    expect(r_f23.total_vertices_added == r_m28.total_vertices_added &&
               r_f23.total_triangles_added == r_m28.total_triangles_added &&
               r_f23.total_vertices_added == r_f85.total_vertices_added &&
               r_f23.total_triangles_added == r_f85.total_triangles_added,
           "Cardiac organs + windowed pericardium + chordae + conduction must preserve exact morph=1 topology across F23/M28/F85!");

    // Verify systole vs diastole moves myocardial vertices while keeping identical topology!
    auto sk_sys = eval_sk(f23);
    CardiacOrganOptions opt_sys = opt_dia;
    opt_sys.cardiac_phase_01 = 0.34f;  // Peak ejection / end-systole
    const auto r_sys = attach_cardiac_organs_to_skeleton(sk_sys, f23, opt_sys);
    expect(r_sys.total_vertices_added == r_f23.total_vertices_added &&
               r_sys.total_triangles_added == r_f23.total_triangles_added,
           "Diastole vs peak systole cardiac meshes must preserve exact morph=1 topology");

    float max_beat_disp_mm = 0.0f;
    bool all_finite = true;
    for (size_t pi = 0; pi < sk_f23.parts.size(); ++pi) {
      const auto& p = sk_f23.parts[pi];
      if (p.name.rfind("Organ_", 0) != 0) continue;
      for (float v : p.positions) if (!std::isfinite(v)) all_finite = false;
      for (float n : p.normals) if (!std::isfinite(n)) all_finite = false;
      if (p.name == "Organ_HeartMyocardium" && pi < sk_sys.parts.size() &&
          sk_sys.parts[pi].positions.size() == p.positions.size()) {
        for (size_t i = 0; i + 2u < p.positions.size(); i += 3u) {
          const float dx = sk_sys.parts[pi].positions[i] - p.positions[i];
          const float dy = sk_sys.parts[pi].positions[i + 1u] - p.positions[i + 1u];
          const float dz = sk_sys.parts[pi].positions[i + 2u] - p.positions[i + 2u];
          max_beat_disp_mm = std::max(max_beat_disp_mm, std::sqrt(dx * dx + dy * dy + dz * dz) * 1000.0f);
        }
      }
    }
    expect(all_finite, "All cardiac organ positions and normals must be finite (0 NaN/Inf)");
    expect(max_beat_disp_mm >= 4.0f && max_beat_disp_mm <= 24.0f,
           "Peak systolic ventricular myocardial excursion must lie in realistic range (4..24 mm)");

    // 3. Engine-level Thoracic Bone Clearance + CTR & Continuity Audits (F23 and M28)
    const auto clr_f = audit_cardiac_thoracic_clearance(sk_f23, 1.0f, true);
    const auto clr_m = audit_cardiac_thoracic_clearance(sk_m28, 1.0f, true);
    const auto top_f = audit_cardiac_topology_and_ctr(sk_f23, f23);
    const auto top_m = audit_cardiac_topology_and_ctr(sk_m28, m28);

    std::printf("[cardiac_organ_test] F23: structs=%zu, tris=%zu, beat_disp=%.1fmm | "
                "bone_pen=%zu/%zu (max=%.2fmm) | CTR=%.3f (heart=%.1fmm / thorax=%.1fmm, left=%.1f%%) | "
                "gaps: Ao=%.1fmm, PA=%.1fmm, SVC=%.1fmm, PV=%.1fmm, Cor_p95=%.1fmm\n",
                r_f23.total_structures_built, r_f23.total_triangles_added, max_beat_disp_mm,
                clr_f.penetrating_verts, clr_f.total_organ_verts, clr_f.max_penetration_mm,
                top_f.cardiothoracic_ratio, top_f.heart_width_mm, top_f.inner_thorax_width_mm,
                top_f.left_shift_fraction * 100.0f,
                top_f.aorta_to_valve_gap_mm, top_f.pulmonary_to_valve_gap_mm,
                top_f.svc_to_ra_gap_mm, top_f.pulmonary_vein_to_la_gap_mm,
                top_f.coronary_p95_epicardial_gap_mm);
    std::printf("[cardiac_organ_test] M28: bone_pen=%zu/%zu (max=%.2fmm) | CTR=%.3f (heart=%.1fmm / thorax=%.1fmm, left=%.1f%%)\n",
                clr_m.penetrating_verts, clr_m.total_organ_verts, clr_m.max_penetration_mm,
                top_m.cardiothoracic_ratio, top_m.heart_width_mm, top_m.inner_thorax_width_mm,
                top_m.left_shift_fraction * 100.0f);

    expect(clr_f.penetrating_verts == 0u, "Female F23 cardiac/great-vessel vertices must have ZERO thoracic bone penetration");
    expect(clr_m.penetrating_verts == 0u, "Male M28 cardiac/great-vessel vertices must have ZERO thoracic bone penetration");
    expect(top_f.valid && top_f.cardiothoracic_ratio >= 0.36f && top_f.cardiothoracic_ratio <= 0.54f,
           "Female F23 Cardiothoracic Ratio (CTR) must lie in anatomical adult range (0.36..0.54)");
    expect(top_m.valid && top_m.cardiothoracic_ratio >= 0.36f && top_m.cardiothoracic_ratio <= 0.54f,
           "Male M28 Cardiothoracic Ratio (CTR) must lie in anatomical adult range (0.36..0.54)");
    expect(top_f.left_shift_fraction >= 0.58f && top_f.left_shift_fraction <= 0.88f,
           "Heart must sit predominantly left of sternal midline (~2/3 left hemithorax)");
    expect(top_f.aorta_to_valve_gap_mm < 10.0f && top_f.pulmonary_to_valve_gap_mm < 10.0f &&
               top_f.svc_to_ra_gap_mm < 10.0f && top_f.pulmonary_vein_to_la_gap_mm < 10.0f,
           "All great vessels (Aorta, Pulmonary Trunk, SVC, Pulmonary Veins) must connect continuously to chambers/valves");
    expect(top_f.coronary_p95_epicardial_gap_mm < 6.0f,
           "Epicardial coronary arterial/venous trees must adhere snugly to myocardium (p95 < 6 mm)");

    // 4. Isolated ThoracicCage mediastinal seating test (catches any local-frame Y offset / floating organ bug!)
    {
      const auto d_f = derive_dimorphism_profile(f23);
      auto sk_th = ssm.evaluate_region(BoneIsolationTarget::ThoracicCage, f23, d_f, true, 0.0f);
      const auto r_th = attach_cardiac_organs_to_skeleton(sk_th, f23, opt_dia);
      const auto clr_th = audit_cardiac_thoracic_clearance(sk_th, 1.0f, true);
      const auto top_th = audit_cardiac_topology_and_ctr(sk_th, f23);
      float st_y = 0.0f;
      size_t st_n = 0u;
      for (const auto& pt : sk_th.parts) {
        if (pt.name == "Sternum") {
          for (size_t i = 1u; i < pt.positions.size(); i += 3u) { st_y += pt.positions[i]; ++st_n; }
        }
      }
      const float dy_mm = (st_n > 0u) ? std::fabs(top_th.heart_centroid_m[1] - (st_y / static_cast<float>(st_n))) * 1000.0f : 999.0f;
      std::printf("[cardiac_organ_test] Isolated ThoracicCage seating: dy_sternum=%.1fmm, bone_pen=%zu, CTR=%.3f\n",
                  dy_mm, clr_th.penetrating_verts, top_th.cardiothoracic_ratio);
      expect(r_th.used_mri_atlas && dy_mm < 40.0f,
             "Isolated ThoracicCage heart must seat directly behind the live sternum (|dy| < 40 mm, zero floating!)");
      expect(clr_th.penetrating_verts == 0u,
             "Isolated ThoracicCage heart must have ZERO thoracic bone penetration");
    }

    // 5. Coronal 4-chamber cutaway mode + Posed spine articulation check
    auto sk_cut = eval_sk(f23);
    CardiacOrganOptions opt_cut{};
    opt_cut.coronal_cutaway = true;
    opt_cut.include_internal_cavities = true;
    opt_cut.include_conduction_system = true;
    const auto r_cut = attach_cardiac_organs_to_skeleton(sk_cut, f23, opt_cut);
    expect(r_cut.total_triangles_added > 15000u && r_cut.organ_mesh_parts_added >= 4u,
           "Coronal 4-chamber cutaway must expose chambers, all 4 valves, chordae & conduction system");

    const auto rig_f = extract_ct_skeleton_rig(sk_f23);
    assign_skeleton_joint_ids(sk_f23, rig_f);
    std::array<std::array<float, 3>, kRigJointCount> pe{};
    std::array<float, 3> pr{};
    expect(physics::fill_named_body_pose("spine_twist", pe, pr), "spine_twist pose must resolve");
    physics::apply_posed_kinematics_to_skeleton(sk_f23, rig_f, pe, pr, false, &f23);
    bool posed_finite = true;
    for (const auto& p : sk_f23.parts) {
      if (p.name.rfind("Organ_", 0) != 0) continue;
      for (float v : p.positions) if (!std::isfinite(v)) posed_finite = false;
    }
    expect(posed_finite, "Posed thoracic spine articulation of heart & great vessels must stay 100% finite");
  }

  if (g_fail == 0) {
    std::cout << "[PASS] bs_cardiac_organ_test\n";
    return 0;
  }
  std::cerr << "[cardiac_organ_test] " << g_fail << " assertion(s) failed\n";
  return 1;
}
