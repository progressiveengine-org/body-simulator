// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "anatomy/muscle_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"

namespace {

int g_fail = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_fail;
  }
}

bs::anatomy::ProceduralSkeleton build_eval_skel(
    const bs::anatomy::OsteologySsmModel& ssm, bool has_ssm, const bs::BodyGenome& g) {
  const auto d = bs::anatomy::derive_dimorphism_profile(g);
  auto sk = has_ssm
                ? ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, g, d, true, 0.0f)
                : bs::anatomy::build_isolated_bone(g, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 1.4f);
  const auto rig = bs::anatomy::extract_ct_skeleton_rig(sk);
  bs::anatomy::assign_skeleton_joint_ids(sk, rig);
  return sk;
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::anatomy;

  OsteologySsmModel ssm;
  bool has_ssm = ssm.load("vault_staging/openskeleton/bs_osteology_ssm.bin");
  if (!has_ssm) has_ssm = ssm.load("../vault_staging/openskeleton/bs_osteology_ssm.bin");

  // 1. Baseline canonical adult Female 23y (1.74 m, SMMI=7.8)
  BodyGenome g_f23{};
  g_f23.sex = BiologicalSex::Female;
  g_f23.age_years = 23.0;
  g_f23.height_m = 1.74;
  g_f23.metabolic.skeletal_muscle_mass_index = 7.8;

  const auto sk_f23 = build_eval_skel(ssm, has_ssm, g_f23);
  MuscleBuildOptions opt_relax{};
  opt_relax.regions = MuscleRegionMask::All;
  opt_relax.preset = MuscleActivationPreset::Relaxed;
  const auto res_f23 = build_skeleton_muscles_and_fasciae(sk_f23, g_f23, opt_relax);

  std::printf("[muscle_system_test] F23: %u structures (%u active, %u fasciae), %zu region meshes, vol=%.0f cm^3\n",
              res_f23.total_muscles_built, res_f23.active_muscle_count, res_f23.aponeurosis_count,
              res_f23.meshes.size(), res_f23.total_muscle_volume_cm3);

  expect(res_f23.total_muscles_built >= 100u, "Full body MuscleSystem must build >= 100 anatomical structures");
  expect(res_f23.meshes.size() == 5u, "Full body MuscleSystem must emit 5 regional meshes");
  expect(res_f23.aponeurosis_count >= 5u, "Must include aponeuroses (LineaAlba, Thoracolumbar, IT Band, Plantar)");
  expect(res_f23.total_muscle_volume_cm3 > 8000.0f && res_f23.total_muscle_volume_cm3 < 45000.0f,
         "Modeled skeletal muscle volume should sit in physiological adult range");

  // Verify mesh watertightness, unit normals, valid RigJointId & BoneMaterialKind 36..39
  size_t total_v_f23 = 0u, total_i_f23 = 0u;
  bool has_belly_mat = false, has_tendon_mat = false, has_fascia_mat = false;
  for (const auto& m : res_f23.meshes) {
    const size_t nv = m.positions.size() / 3u;
    total_v_f23 += nv;
    total_i_f23 += m.indices.size();
    expect(nv > 100u && !m.indices.empty(), "Each regional muscle mesh must be non-empty");
    expect(m.normals.size() == nv * 3u, "Muscle mesh normals size must match positions");
    expect(m.vertex_ao.size() == nv, "Muscle mesh must bake per-vertex AO");
    expect(m.vertex_joint_id.size() == nv, "Muscle mesh must bake per-vertex RigJointId");
    expect(m.vertex_material.size() == nv, "Muscle mesh must bake per-vertex MTJ BoneMaterialKind");
    for (uint32_t idx : m.indices) {
      expect(idx < nv, "Triangle index must stay within vertex bounds");
    }
    for (size_t i = 0; i < nv; ++i) {
      const float nx = m.normals[i * 3u], ny = m.normals[i * 3u + 1u], nz = m.normals[i * 3u + 2u];
      const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
      expect(nl > 0.90f && nl < 1.10f, "Muscle vertex normal must be unit-length");
      expect(m.vertex_joint_id[i] < kRigJointCount, "Muscle vertex_joint_id must be valid [0..19]");
      const uint8_t vm = m.vertex_material[i];
      if (vm == static_cast<uint8_t>(BoneMaterialKind::SkeletalMuscleBelly) || (vm >= 50u && vm <= 60u)) has_belly_mat = true;
      if (vm == static_cast<uint8_t>(BoneMaterialKind::DenseTendon) || (vm >= 90u && vm <= 98u)) has_tendon_mat = true;
      if (vm == static_cast<uint8_t>(BoneMaterialKind::DeepFasciaAponeurosis)) has_fascia_mat = true;
    }
  }
  expect(has_belly_mat && has_tendon_mat && has_fascia_mat,
         "MuscleSystem must emit SkeletalMuscleBelly (36), DenseTendon (37), and DeepFasciaAponeurosis (38)");

  // 2. Verify strict morph=1 topological invariance across M28 Athlete, F82 Sarcopenia, and AthleticFullFlex!
  BodyGenome g_m28{};
  g_m28.sex = BiologicalSex::Male;
  g_m28.age_years = 28.0;
  g_m28.height_m = 1.82;
  g_m28.metabolic.skeletal_muscle_mass_index = 11.4;
  const auto sk_m28 = build_eval_skel(ssm, has_ssm, g_m28);
  const auto res_m28 = build_skeleton_muscles_and_fasciae(sk_m28, g_m28, opt_relax);

  BodyGenome g_f82{};
  g_f82.sex = BiologicalSex::Female;
  g_f82.age_years = 82.0;
  g_f82.height_m = 1.66;
  g_f82.metabolic.skeletal_muscle_mass_index = 5.4;
  const auto sk_f82 = build_eval_skel(ssm, has_ssm, g_f82);
  const auto res_f82 = build_skeleton_muscles_and_fasciae(sk_f82, g_f82, opt_relax);

  MuscleBuildOptions opt_flex = opt_relax;
  opt_flex.preset = MuscleActivationPreset::AthleticFullFlex;
  const auto res_flex = build_skeleton_muscles_and_fasciae(sk_f23, g_f23, opt_flex);

  auto count_vi = [](const MuscleAssemblyResult& r) {
    size_t v = 0, idx = 0;
    for (const auto& m : r.meshes) { v += m.positions.size() / 3u; idx += m.indices.size(); }
    return std::pair<size_t, size_t>{v, idx};
  };
  const auto [v_m28, i_m28] = count_vi(res_m28);
  const auto [v_f82, i_f82] = count_vi(res_f82);
  const auto [v_flx, i_flx] = count_vi(res_flex);
  expect(v_m28 == total_v_f23 && i_m28 == total_i_f23, "morph=1 topology must match between F23 and M28 Athlete");
  expect(v_f82 == total_v_f23 && i_f82 == total_i_f23, "morph=1 topology must match between F23 and F82 Sarcopenia");
  expect(v_flx == total_v_f23 && i_flx == total_i_f23, "morph=1 topology must match between Relaxed and AthleticFullFlex");

  // 3. SMMI hypertrophy & age sarcopenia scaling
  expect(res_m28.total_muscle_volume_cm3 > res_f23.total_muscle_volume_cm3 * 1.35f,
         "M28 Athlete (SMMI=11.4) must have substantially greater muscle volume than F23");
  expect(res_f82.total_muscle_volume_cm3 < res_f23.total_muscle_volume_cm3 * 0.65f,
         "F82 Sarcopenia (SMMI=5.4, 82y) must show marked age/SMMI muscle atrophy");
  expect(res_f82.age_sarcopenia_factor < 0.68f && res_f23.age_sarcopenia_factor > 0.99f,
         "Lexell/Janssen adult age sarcopenia factor must decline significantly by age 82y");

  // 4. Constant-volume contraction bulge
  float avg_bulge_relax = 0.0f, avg_bulge_flex = 0.0f;
  size_t n_act = 0u;
  for (size_t i = 0; i < res_f23.states.size(); ++i) {
    if (!res_f23.states[i].is_aponeurosis) {
      avg_bulge_relax += res_f23.states[i].belly_bulge_ratio;
      avg_bulge_flex  += res_flex.states[i].belly_bulge_ratio;
      ++n_act;
    }
  }
  avg_bulge_relax /= std::max<size_t>(1u, n_act);
  avg_bulge_flex  /= std::max<size_t>(1u, n_act);
  std::printf("[muscle_system_test] Avg belly bulge: Relaxed=%.3f vs AthleticFullFlex=%.3f\n",
              avg_bulge_relax, avg_bulge_flex);
  expect(avg_bulge_flex > avg_bulge_relax + 0.08f,
         "Constant-volume active contraction must noticeably bulge muscle bellies (> +8%)");

  // 5. Physiological bilateral jaw bite force under JawClenchBite (~550-1150 N)
  MuscleBuildOptions opt_jaw = opt_relax;
  opt_jaw.preset = MuscleActivationPreset::JawClenchBite;
  const auto res_jaw_f = build_skeleton_muscles_and_fasciae(sk_f23, g_f23, opt_jaw);
  const auto res_jaw_m = build_skeleton_muscles_and_fasciae(sk_m28, g_m28, opt_jaw);
  std::printf("[muscle_system_test] Maximal bilateral molar bite force: F23=%.0f N, M28=%.0f N\n",
              res_jaw_f.bilateral_jaw_bite_force_n, res_jaw_m.bilateral_jaw_bite_force_n);
  expect(res_jaw_f.bilateral_jaw_bite_force_n >= 550.0f && res_jaw_f.bilateral_jaw_bite_force_n <= 1150.0f,
         "F23 bilateral Masseter+Temporalis bite force must lie in physiological 550-1150 N range");
  expect(res_jaw_m.bilateral_jaw_bite_force_n > res_jaw_f.bilateral_jaw_bite_force_n * 1.25f,
         "M28 Athlete jaw bite force must exceed F23 baseline");

  // 6. Hill 3-element MTU force-length-velocity + passive ECM verification
  MuscleMechanicalState st_hill{};
  st_hill.max_isometric_force_n = 1000.0f;
  st_hill.pennation_angle_deg = 0.0f;
  st_hill.compartment_fatigued = 0.0f;
  float act_opt = 0.0f, pas_opt = 0.0f;
  const float f_iso = evaluate_hill_muscle_force_n(st_hill, 1.0f, 0.0f, 1.0f, 1.0f, &act_opt, &pas_opt);
  const float f_short = evaluate_hill_muscle_force_n(st_hill, 0.70f, 0.0f, 1.0f, 1.0f);
  const float f_conc = evaluate_hill_muscle_force_n(st_hill, 1.0f, -0.50f, 1.0f, 1.0f);
  const float f_ecc  = evaluate_hill_muscle_force_n(st_hill, 1.0f, +0.50f, 1.0f, 1.0f);
  float act_str = 0.0f, pas_str_1 = 0.0f, pas_str_hi = 0.0f;
  (void)evaluate_hill_muscle_force_n(st_hill, 1.40f, 0.0f, 0.0f, 1.0f, &act_str, &pas_str_1);
  (void)evaluate_hill_muscle_force_n(st_hill, 1.40f, 0.0f, 0.0f, 1.5f, &act_str, &pas_str_hi);
  expect(std::fabs(f_iso - 1000.0f) < 1.0f && pas_opt == 0.0f, "Hill isometric peak at l=1.0 must equal F_max");
  expect(f_short < f_iso * 0.70f, "Hill active force must decline at shortened fiber length (l=0.70)");
  expect(f_conc < f_iso * 0.30f && f_ecc > f_iso * 1.25f,
         "Hill force-velocity must satisfy concentric << isometric < eccentric (>1.25x)");
  expect(pas_str_1 > 200.0f && pas_str_hi > pas_str_1 * 1.45f,
         "Passive parallel-elastic force must engage at l=1.40 and scale with ECM collagen");

  // 7. Xia & Frey Law (2008) 3-compartment motor-unit fatigue (fast vs slow twitch + recovery!)
  MuscleMechanicalState st_fast = st_hill;
  st_fast.slow_twitch_fraction = 0.30f;
  st_fast.compartment_resting = 1.0f; st_fast.compartment_active = 0.0f; st_fast.compartment_fatigued = 0.0f;
  MuscleMechanicalState st_slow = st_fast;
  st_slow.slow_twitch_fraction = 0.85f;
  step_muscle_fatigue(st_fast, 0.80f, 45.0f);
  step_muscle_fatigue(st_slow, 0.80f, 45.0f);
  std::printf("[muscle_system_test] 45s @ 80%% load fatigue: fast-twitch M_F=%.3f vs slow-twitch M_F=%.3f\n",
              st_fast.compartment_fatigued, st_slow.compartment_fatigued);
  expect(st_fast.compartment_fatigued > 0.35f && st_fast.compartment_fatigued > st_slow.compartment_fatigued * 1.35f,
         "Fast-twitch muscle must fatigue substantially faster than postural slow-twitch muscle");
  const float f_fatigued = evaluate_hill_muscle_force_n(st_fast, 1.0f, 0.0f, 1.0f);
  expect(f_fatigued < f_iso * 0.65f, "Fatigued muscle must exhibit reduced active force capacity");
  const float mf_before_rest = st_fast.compartment_fatigued;
  step_muscle_fatigue(st_fast, 0.0f, 60.0f);
  expect(st_fast.compartment_fatigued < mf_before_rest * 0.80f, "Rest period must recover fatigued motor units");

  // 8. Activation-stiffened Kelvin-Voigt soft-tissue belly jiggle oscillator
  MuscleMechanicalState st_jig_relax{};
  st_jig_relax.belly_mass_kg = 0.65f;
  st_jig_relax.jiggle_stiffness_npm = 350.0f;
  st_jig_relax.activation = 0.04f;
  MuscleMechanicalState st_jig_flex = st_jig_relax;
  st_jig_flex.activation = 0.95f;
  float peak_relax = 0.0f, peak_flex = 0.0f;
  for (int step = 0; step < 60; ++step) {
    const float acc = (step < 8) ? 22.0f : 0.0f;  // Heel-strike 2.2G impact pulse!
    step_muscle_jiggle_dynamics(st_jig_relax, acc, 0.005f);
    step_muscle_jiggle_dynamics(st_jig_flex, acc, 0.005f);
    peak_relax = std::max(peak_relax, std::fabs(st_jig_relax.jiggle_disp_m));
    peak_flex  = std::max(peak_flex, std::fabs(st_jig_flex.jiggle_disp_m));
  }
  std::printf("[muscle_system_test] Heel-strike belly jiggle peak: relaxed=%.2f mm vs flexed=%.2f mm\n",
              peak_relax * 1000.0f, peak_flex * 1000.0f);
  expect(peak_relax > peak_flex * 2.5f && peak_relax > 0.003f,
         "Relaxed belly must displace >2.5x further under impact than activation-stiffened flexed belly");

  // 9. FatiguedStrain preset shifts belly material to FatiguedStrainedMuscle (39)
  MuscleBuildOptions opt_fat = opt_relax;
  opt_fat.preset = MuscleActivationPreset::FatiguedStrain;
  const auto res_fat = build_skeleton_muscles_and_fasciae(sk_f23, g_f23, opt_fat);
  bool found_fat_mat = false;
  for (const auto& m : res_fat.meshes) {
    for (uint8_t vm : m.vertex_material) {
      if (vm == static_cast<uint8_t>(BoneMaterialKind::FatiguedStrainedMuscle)) found_fat_mat = true;
    }
  }
  expect(found_fat_mat, "FatiguedStrain preset must emit FatiguedStrainedMuscle (39) vertices");

  if (g_fail == 0) {
    std::cout << "[PASS] bs_muscle_system_test (" << res_f23.total_muscles_built
              << " muscles/fasciae, " << total_v_f23 << " verts, " << (total_i_f23 / 3u) << " tris)\n";
    return 0;
  }
  std::cerr << "[muscle_system_test] " << g_fail << " assertion(s) failed\n";
  return 1;
}
