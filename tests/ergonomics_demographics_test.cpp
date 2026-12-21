// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>

#include "anatomy/skeleton_rig.h"
#include "core/demographics_facts.h"
#include "physics/ergonomic_load_solver.h"

#define BS_REQUIRE(cond)                                                                         \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "BS_REQUIRE failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      return 1;                                                                                  \
    }                                                                                            \
  } while (0)

int main() {
  using namespace bs;
  using namespace bs::anatomy;
  using namespace bs::physics;

  // Build synthetic anatomical rest rig (meters, floor Y=0, 1.74 m female default)
  SkeletonRig rig{};
  const std::array<std::pair<int, std::array<float, 3>>, kRigJointCount> kRef = {{
      {-1, { 0.00f, 0.92f,  0.00f}},  // 0 PelvisRoot
      { 0, { 0.00f, 1.00f, -0.02f}},  // 1 Lumbar L5/S1
      { 1, { 0.00f, 1.18f, -0.04f}},  // 2 Thorax
      { 2, { 0.00f, 1.44f, -0.02f}},  // 3 Cervical
      { 3, { 0.00f, 1.56f, -0.01f}},  // 4 Cranium
      { 4, { 0.00f, 1.54f,  0.03f}},  // 5 Mandible
      { 2, { 0.04f, 1.40f,  0.02f}},  // 6 ShoulderL
      { 2, {-0.04f, 1.40f,  0.02f}},  // 7 ShoulderR
      { 6, { 0.17f, 1.38f, -0.02f}},  // 8 UpperArmL
      { 7, {-0.17f, 1.38f, -0.02f}},  // 9 UpperArmR
      { 8, { 0.19f, 1.09f, -0.02f}},  // 10 ForearmL
      { 9, {-0.19f, 1.09f, -0.02f}},  // 11 ForearmR
      {10, { 0.22f, 0.85f,  0.00f}},  // 12 HandL
      {11, {-0.22f, 0.85f,  0.00f}},  // 13 HandR
      { 0, { 0.09f, 0.89f,  0.00f}},  // 14 ThighL
      { 0, {-0.09f, 0.89f,  0.00f}},  // 15 ThighR
      {14, { 0.07f, 0.48f,  0.00f}},  // 16 LowerLegL
      {15, {-0.07f, 0.48f,  0.00f}},  // 17 LowerLegR
      {16, { 0.06f, 0.07f,  0.00f}},  // 18 FootL
      {17, {-0.06f, 0.07f,  0.00f}},  // 19 FootR
  }};
  for (uint32_t i = 0; i < kRigJointCount; ++i) {
    rig.joints[i].id = static_cast<RigJointId>(i);
    rig.joints[i].parent = kRef[i].first;
    rig.joints[i].pivot = kRef[i].second;
  }

  BodyGenome g{};  // Default: 23y Female, 1.74m, blue eyes, NorthernNortheasternEuropean
  RigPoseDegrees neutral{};
  for (auto& e : neutral) e = {0.0f, 0.0f, 0.0f};

  // 1. Unloaded standing equilibrium: ground force == body weight!
  const auto r0 = evaluate_body_loads(g, rig, neutral, {});
  const double expected_w_n = r0.body_mass_kg * 9.80665;
  BS_REQUIRE(std::fabs(r0.total_ground_force_n - expected_w_n) < 1e-2);
  BS_REQUIRE(std::fabs(r0.left_foot_share_pct - 50.0) < 2.0);

  // 2. Heavy 15 kg bag in Right Hand -> asymmetric load, higher L5/S1 compression & right foot load!
  const auto bag15 = make_load_preset(LoadAttachmentPreset::RightHandBag, 15.0);
  const auto r_bag = evaluate_body_loads(g, rig, neutral, bag15);
  std::printf("[ergo_test] Neutral vs 15kg Right-Hand Bag: L5/S1=%.1f kgf (%.2f MPa) -> %.1f kgf (%.2f MPa), R-foot=%.1f%%\n",
              r0.l5_s1_compression_kgf, r0.l5_s1_disc_pressure_mpa,
              r_bag.l5_s1_compression_kgf, r_bag.l5_s1_disc_pressure_mpa, r_bag.right_foot_share_pct);
  BS_REQUIRE(std::fabs(r_bag.total_ground_force_n - (r_bag.body_mass_kg + 15.0) * 9.80665) < 1e-2);
  BS_REQUIRE(r_bag.l5_s1_compression_kgf > r0.l5_s1_compression_kgf + 50.0);
  BS_REQUIRE(r_bag.right_foot_share_pct > 62.0);

  // 3. Ergonomic Posture Optimizer strictly reduces spinal injury cost & re-centers CoM!
  const auto opt = optimize_ergonomic_posture(g, rig, neutral, bag15);
  std::printf("[ergo_test] Optimized 15kg Bag Posture (%u iters): L5/S1=%.1f -> %.1f kgf | CoM err=%.1f -> %.1f mm | cost=%.2f -> %.2f\n",
              opt.iterations, opt.before.l5_s1_compression_kgf, opt.after.l5_s1_compression_kgf,
              opt.before.com_balance_err_mm, opt.after.com_balance_err_mm,
              opt.before.objective_cost, opt.after.objective_cost);
  BS_REQUIRE(opt.after.objective_cost < opt.before.objective_cost * 0.72);
  BS_REQUIRE(opt.after.l5_s1_compression_kgf < opt.before.l5_s1_compression_kgf);
  BS_REQUIRE(opt.after.com_balance_err_mm < opt.before.com_balance_err_mm);

  // 3b. Extreme 50 kg Right-Hand load held out to the side: optimizer MUST physically reposition the
  //     right arm downward/medially toward midline/between widened legs, straighten the elbow, and slash torque!
  RigPoseDegrees bad50 = neutral;
  bad50[9] = {-20.0f, 0.0f, -35.0f};   // Unrealistically abducted out to the side with 50 kg!
  bad50[11] = {-70.0f, 0.0f, 0.0f};    // Bent elbow under 50 kg!
  const auto bag50 = make_load_preset(LoadAttachmentPreset::RightHandBag, 50.0);
  const auto opt50 = optimize_ergonomic_posture(g, rig, bad50, bag50);
  std::printf("[ergo_test] 50kg Heavy Bag Optimize: R-ShAbd %.1f -> %.1f deg | R-Elb %.1f -> %.1f deg | HipStance %.1f deg | R-ShTorque %.1f -> %.1f N*m\n",
              bad50[9][2], opt50.optimized_pose_deg[9][2], bad50[11][0], opt50.optimized_pose_deg[11][0],
              opt50.optimized_pose_deg[14][2],
              opt50.before.joints[9].torque_nm, opt50.after.joints[9].torque_nm);
  BS_REQUIRE(opt50.optimized_pose_deg[9][2] > bad50[9][2] + 25.0f);   // Pulls right arm sharply inward from -35 deg!
  BS_REQUIRE(opt50.optimized_pose_deg[11][0] > bad50[11][0] + 35.0f); // Straightens elbow under 50 kg gravity!
  BS_REQUIRE(opt50.after.joints[9].torque_nm < opt50.before.joints[9].torque_nm * 0.65);
  BS_REQUIRE(opt50.after.objective_cost < opt50.before.objective_cost * 0.45);

  // 4. 0-G Microgravity check: zero weight, non-zero inertial reaction under dynamic acceleration!
  const auto dyn0g = make_load_preset(LoadAttachmentPreset::RightHandBag, 15.0, {0.0f, 4.0f, 0.0f});
  const auto r0g = evaluate_body_loads(g, rig, neutral, dyn0g, 0.0);
  BS_REQUIRE(r0g.joints[static_cast<size_t>(RigJointId::HandR)].reaction_force_n > 55.0);

  // 5. Biomechanical Facts & Global/Regional/City Demographics (2027 -> 2050 -> 2100)
  const auto f23 = compute_biomechanical_facts(g);
  BodyGenome g82 = g;
  g82.age_years = 82.0;
  const auto f82 = compute_biomechanical_facts(g82);
  std::printf("[facts_test] 23y F vs 82y F: Bite=%.1f vs %.1f kgf | L5/S1 limit=%.1f vs %.1f kgf | Hairs for body=%.0u\n",
              f23.max_molar_bite_force_kgf, f82.max_molar_bite_force_kgf,
              f23.l5_s1_fracture_tolerance_kgf, f82.l5_s1_fracture_tolerance_kgf,
              f23.hairs_to_hold_body_weight);
  BS_REQUIRE(f23.max_molar_bite_force_kgf > 45.0 && f23.max_molar_bite_force_kgf < 85.0);
  BS_REQUIRE(f23.l5_s1_fracture_tolerance_kgf > f82.l5_s1_fracture_tolerance_kgf + 180.0);
  BS_REQUIRE(f23.hairs_to_hold_body_weight > 400u && f23.hairs_to_hold_body_weight < 1200u);

  const auto dem = compute_demographic_prevalence(g);
  BS_REQUIRE(dem.breakdown.size() >= 12u);
  BS_REQUIRE(dem.global_matching_adults_2027 > 100000.0);
  BS_REQUIRE(dem.global_population_2050 > dem.global_population_2027);
  bool has_city = false;
  for (const auto& b : dem.breakdown) {
    if (b.scope == "City" && b.matching_adults_2027 > 10.0) has_city = true;
  }
  BS_REQUIRE(has_city);

  std::printf("bs_ergonomics_demographics_test PASSED.\n");
  return 0;
}
