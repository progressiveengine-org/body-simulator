// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/vascular_system.h"
#include "anatomy/visceral_organ_system.h"
#include "core/body_params.h"
#include "physiology/systemic_hemodynamics.h"

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physiology;

  // 1. Clinical 1D Systemic Hemodynamics, PWV Aging, Orthostatic Hydrostatics & Exercise Redistribution
  BodyGenome f23{};
  f23.sex = BiologicalSex::Female; f23.age_years = 23.0; f23.height_m = 1.74;
  BodyGenome f85 = f23; f85.age_years = 85.0;
  BodyGenome m25{};
  m25.sex = BiologicalSex::Male; m25.age_years = 25.0; m25.height_m = 1.78;

  const auto st_f23 = evaluate_systemic_hemodynamics(f23);
  const auto st_f85 = evaluate_systemic_hemodynamics(f85);
  const auto st_m25 = evaluate_systemic_hemodynamics(m25);

  // Conservation of cardiac output across all 8 regional beds
  const float bed_sum = st_f23.beds.cerebral_ml_min + st_f23.beds.coronary_ml_min +
                        st_f23.beds.splanchnic_hepatic_ml_min + st_f23.beds.renal_ml_min +
                        st_f23.beds.upper_limb_ml_min + st_f23.beds.lower_limb_ml_min +
                        st_f23.beds.pelvic_visceral_ml_min + st_f23.beds.cutaneous_wall_ml_min;
  expect_true(std::fabs(bed_sum - st_f23.beds.total_flow_ml_min) < 2.0f, "Regional vascular bed flow sum == CO");
  expect_true(st_f23.carotid_femoral_pwv_mps >= 5.0f && st_f23.carotid_femoral_pwv_mps <= 6.8f, "F23 cfPWV ~5.8 m/s");
  expect_true(st_f85.carotid_femoral_pwv_mps >= 10.5f && st_f85.carotid_femoral_pwv_mps <= 14.0f, "F85 cfPWV rises to ~11.8 m/s");
  expect_true(st_f85.carotid_femoral_pwv_mps > st_f23.carotid_femoral_pwv_mps + 4.5f, "Age arterial stiffening increases cfPWV");
  expect_true(st_f23.ankle_brachial_index >= 1.00f && st_f23.ankle_brachial_index <= 1.25f, "Healthy ABI ~1.12");
  expect_true(st_f23.murray_bifurcation_ratio >= 0.95f && st_f23.murray_bifurcation_ratio <= 1.05f, "Murray's Law r0^3 == r1^3+r2^3");
  expect_true(st_m25.aortic_root_diameter_mm > st_f23.aortic_root_diameter_mm, "Male aortic diameter > Female");

  // Standing vs Supine vs 0-G Microgravity hydrostatic column check
  SystemicHemodynamicsInput in_0g{}; in_0g.gravity_g = 0.0f;
  SystemicHemodynamicsInput in_sup{}; in_sup.supine_posture = true;
  const auto st_0g = evaluate_systemic_hemodynamics(f23, in_0g);
  const auto st_sup = evaluate_systemic_hemodynamics(f23, in_sup);
  expect_true(st_f23.ankle_arterial_pressure_mmhg > st_sup.ankle_arterial_pressure_mmhg + 70.0f,
              "Standing hydrostatic column elevates ankle arterial pressure (>+70 mmHg)");
  expect_true(std::fabs(st_0g.ankle_arterial_pressure_mmhg - st_0g.heart_arterial_pressure_mmhg) < 5.0f,
              "0-G microgravity eliminates vertical hydrostatic gradient");
  expect_true(st_0g.head_arterial_pressure_mmhg > st_f23.head_arterial_pressure_mmhg + 18.0f,
              "0-G cephalad shift elevates head arterial pressure");

  // Exercise hyperemia & PAD stenosis checks
  SystemicHemodynamicsInput in_ex{}; in_ex.activity_mets = 10.0f;
  const auto st_ex = evaluate_systemic_hemodynamics(f23, in_ex);
  expect_true(st_ex.beds.lower_limb_ml_min > st_f23.beds.lower_limb_ml_min * 3.5f,
              "Aerobic exercise dramatically increases lower-limb perfusion (>3.5x)");
  SystemicHemodynamicsInput in_pad{}; in_pad.peripheral_stenosis_01 = 0.70f;
  const auto st_pad = evaluate_systemic_hemodynamics(f23, in_pad);
  expect_true(st_pad.ankle_brachial_index < 0.80f, "Femoropopliteal stenosis drops ABI < 0.80");

  std::printf("[vasc_test] Hemodynamics: F23 CO=%.2fL/m cfPWV=%.2f->%.2fm/s(85y) ABI=%.2f(PAD=%.2f) AnkleBP=%.0f(0G=%.0f)mmHg\n",
              st_f23.cardiac_output_l_min, st_f23.carotid_femoral_pwv_mps, st_f85.carotid_femoral_pwv_mps,
              st_f23.ankle_brachial_index, st_pad.ankle_brachial_index,
              st_f23.ankle_arterial_pressure_mmhg, st_0g.ankle_arterial_pressure_mmhg);

  // 2. Full-Body 3D Systemic Vascular Tree + Organ-Hilum Bridging + morph=1, rig=1 Topological Invariance!
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path)) ssm_path = "../vault_staging/openskeleton/bs_osteology_ssm.bin";
  OsteologySsmModel ssm;
  const bool has_ssm = ssm.load(ssm_path);
  if (has_ssm) OrganAtlas::register_search_dir_from_file(ssm_path);

  auto build_skel = [&](const BodyGenome& g) -> ProceduralSkeleton {
    if (has_ssm) {
      const auto dp = derive_dimorphism_profile(g);
      return ssm.evaluate_region(BoneIsolationTarget::FullSkeleton206, g, dp, true, 0.0f, nullptr);
    }
    return build_procedural_skeleton(g);
  };

  ProceduralSkeleton sk_f23 = build_skel(f23);
  ProceduralSkeleton sk_m25 = build_skel(m25);
  ProceduralSkeleton sk_f85 = build_skel(f85);

  // Standalone full systemic vascular cast check (F23)
  VascularBuildOptions opt_full{};
  opt_full.include_core_aorta_cava_trunks = true;
  const auto res_f23 = attach_systemic_vascular_to_skeleton(sk_f23, f23, opt_full);
  const auto res_m25 = attach_systemic_vascular_to_skeleton(sk_m25, m25, opt_full);
  const auto res_f85 = attach_systemic_vascular_to_skeleton(sk_f85, f85, opt_full);

  expect_true(res_f23.parts_added == 2u, "Vascular_Arteries + Vascular_Veins emitted");
  expect_true(res_f23.arterial_trunks_built >= 65u, "At least 65 named arterial trunks synthesized");
  expect_true(res_f23.venous_trunks_built >= 55u, "At least 55 named venous trunks synthesized");
  expect_true(res_f23.total_triangles_added >= 20000u, "High-resolution smooth vascular mesh (>=20k tris)");

  // Exact `morph=1, rig=1` topological invariance across Female 23y, Male 25y, and Adult 85y!
  expect_true(res_f23.total_vertices_added == res_m25.total_vertices_added &&
              res_f23.total_vertices_added == res_f85.total_vertices_added,
              "morph=1 exact identical vertex count across F23, M25, F85");
  expect_true(res_f23.total_triangles_added == res_m25.total_triangles_added &&
              res_f23.total_triangles_added == res_f85.total_triangles_added,
              "morph=1 exact identical triangle count across F23, M25, F85");

  // Verify every vascular vertex carries valid 2-bone LBS joint skinning (`0..19`, `w_a in [0, 1]`)
  bool rig_ok = true;
  for (const auto& pt : sk_f23.parts) {
    if (pt.name != "Vascular_Arteries" && pt.name != "Vascular_Veins") continue;
    const size_t nv = pt.positions.size() / 3u;
    if (pt.vertex_joint_id.size() != nv || pt.vertex_joint_id_b.size() != nv || pt.vertex_joint_w_a.size() != nv) {
      rig_ok = false;
      break;
    }
    for (size_t i = 0; i < nv; ++i) {
      if (pt.vertex_joint_id[i] >= kRigJointCount || pt.vertex_joint_id_b[i] >= kRigJointCount ||
          pt.vertex_joint_w_a[i] < 0.0f || pt.vertex_joint_w_a[i] > 1.0f) {
        rig_ok = false;
        break;
      }
    }
  }
  expect_true(rig_ok, "rig=1 valid 2-bone LBS skinning on 100% of arterial & venous vertices");

  const auto aud_f23 = audit_systemic_vascular_anatomy(sk_f23, f23, 2.0f);
  expect_true(aud_f23.valid, "Standalone vascular audit valid");
  expect_true(aud_f23.great_saphenous_span_mm >= 580.0f, "Great Saphenous Vein spans full medial leg (>=580 mm)");
  if (has_ssm) {
    expect_true(aud_f23.hand_digital_reach_gap_mm < 28.0f, "Palmar digital arteries reach distal hand phalanges (<28 mm)");
    expect_true(aud_f23.foot_pedal_reach_gap_mm < 30.0f, "Dorsalis Pedis & Plantar arches reach foot metatarsals (<30 mm)");
  }

  std::printf("[vasc_test] Standalone F23: art=%zu trunks, vein=%zu trunks, verts=%zu, tris=%zu, pushes=%zu, GSV=%.0fmm, HandGap=%.1fmm, FootGap=%.1fmm, BonePen=%zu (max=%.2fmm %s)\n",
              res_f23.arterial_trunks_built, res_f23.venous_trunks_built,
              res_f23.total_vertices_added, res_f23.total_triangles_added,
              res_f23.bone_clearance_pushes, aud_f23.great_saphenous_span_mm,
              aud_f23.hand_digital_reach_gap_mm, aud_f23.foot_pedal_reach_gap_mm,
              aud_f23.bone_penetration_verts, aud_f23.max_bone_penetration_mm,
              aud_f23.worst_penetrated_bone.c_str());

  // 3. Organ-Hilum Vascular Bridging Audit (Heart + CNS + Renal + Endocrine + Lymphatics + Systemic Vascular!)
  if (has_ssm) {
    ProceduralSkeleton sk_visc = build_skel(f23);
    CardiacOrganOptions copt{};
    (void)attach_cardiac_organs_to_skeleton(sk_visc, f23, copt);
    RenalOrganOptions ropt{};
    (void)attach_renal_organs_to_skeleton(sk_visc, f23, ropt);
    CnsOrganOptions cnsopt{};
    (void)attach_cns_organs_to_skeleton(sk_visc, f23, cnsopt);
    EndocrineReproductiveOptions eopt{};
    (void)attach_endocrine_reproductive_organs_to_skeleton(sk_visc, f23, eopt);
    LymphaticOrganOptions lopt{};
    (void)attach_lymphatic_organs_to_skeleton(sk_visc, f23, lopt);

    VascularBuildOptions vopt{};
    vopt.include_core_aorta_cava_trunks = false;  // Bridge seamlessly onto live Phase 4 MRI Aorta/IVC/Renal/Pirogoff!
    const auto vrep = attach_systemic_vascular_to_skeleton(sk_visc, f23, vopt);
    const auto vaud = audit_systemic_vascular_anatomy(sk_visc, f23, 2.0f);

    expect_true(vrep.bridged_live_heart_vessels, "Bridged live Organ_GreatVessels aortic arch & SVC");
    expect_true(vrep.bridged_live_brain_vessels, "Bridged live Organ_CerebralVessels Circle of Willis");
    expect_true(vrep.bridged_live_pirogoff_veins, "Bridged live Organ_LymphVenousConfluence Pirogoff angles");
    expect_true(vaud.carotid_to_brain_gap_mm < 10.0f, "ICA/Vertebral -> Brain Circle of Willis gap < 10 mm");
    expect_true(vaud.arch_to_heart_gap_mm < 10.0f, "Carotid/Subclavian -> Heart Great Vessels gap < 10 mm");
    expect_true(vaud.jugular_to_pirogoff_gap_mm < 10.0f, "IJV/Subclavian Vein -> Pirogoff Venous Angle gap < 10 mm");
    expect_true(vaud.thyroid_artery_gap_mm < 15.0f, "Superior Thyroid Artery -> Thyroid Gland gap < 15 mm");
    expect_true(vaud.pelvic_to_bladder_gap_mm < 15.0f, "Superior Vesical Artery -> Urinary Bladder gap < 15 mm");

    std::printf("[vasc_test] Organ-Hilum Bridges: BrainGap=%.2fmm HeartGap=%.2fmm PirogoffGap=%.2fmm ThyroidGap=%.2fmm BladderGap=%.2fmm\n",
                vaud.carotid_to_brain_gap_mm, vaud.arch_to_heart_gap_mm,
                vaud.jugular_to_pirogoff_gap_mm, vaud.thyroid_artery_gap_mm,
                vaud.pelvic_to_bladder_gap_mm);
  }

  if (g_failures > 0) {
    std::fprintf(stderr, "[FAILED] bs_vascular_system_test: %d failures\n", g_failures);
    return EXIT_FAILURE;
  }
  std::printf("[PASS] bs_vascular_system_test (Phase 5A Systemic Vascular Tree + 1D Hemodynamics + Organ-Hilum Bridges + morph=1/rig=1)\n");
  return EXIT_SUCCESS;
}
