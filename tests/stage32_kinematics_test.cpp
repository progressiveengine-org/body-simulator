// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_registry.h"
#include "physics/drivesim_cockpit_ik.h"
#include "physics/spine_and_contact_solver.h"

#define BS_REQUIRE(cond)                                                              \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "BS_REQUIRE failed at %s:%d: %s\n", __FILE__, __LINE__,    \
                   #cond);                                                            \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)

int main() {
  // Build a live clinical CT adult female 23y 1.74m skeleton rig (or procedural fallback)
  bs::BodyGenome f23{};
  f23.sex = bs::BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;
  f23.metabolic.body_fat_fraction = 0.21;

  bs::anatomy::OsteologySsmModel ssm;
  std::string ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  if (!std::filesystem::exists(ssm_path) && std::filesystem::exists("../" + ssm_path)) {
    ssm_path = "../" + ssm_path;
  }
  const bool has_ssm = std::filesystem::exists(ssm_path) && ssm.load(ssm_path);
  bs::anatomy::SkeletonRig rig{};
  if (has_ssm) {
    const auto df = bs::anatomy::derive_dimorphism_profile(f23);
    const auto skel = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, f23, df, true, 0.0f);
    rig = bs::anatomy::extract_ct_skeleton_rig(skel);
  } else {
    // Clean canonical anthropometric adult female 1.74 m rig when running in CI without external CT SSM
    const auto skel = bs::anatomy::build_isolated_bone(f23, bs::anatomy::BoneIsolationTarget::FullSkeleton206, 6.0f);
    rig = bs::anatomy::extract_ct_skeleton_rig(skel);
    rig.joints[0].pivot  = { 0.000f, 0.920f,  0.000f};  // PelvisRoot
    rig.joints[1].pivot  = { 0.000f, 0.990f, -0.025f};  // Lumbar L5/S1
    rig.joints[2].pivot  = { 0.000f, 1.150f, -0.032f};  // Thorax T12/L1
    rig.joints[3].pivot  = { 0.000f, 1.440f, -0.035f};  // Cervical C7/T1
    rig.joints[4].pivot  = { 0.000f, 1.565f, -0.020f};  // Cranium C1/Occiput
    rig.joints[5].pivot  = { 0.000f, 1.585f,  0.015f};  // Mandible TMJ
    rig.joints[6].pivot  = { 0.022f, 1.415f,  0.055f};  // ShoulderL SC
    rig.joints[7].pivot  = {-0.022f, 1.415f,  0.055f};  // ShoulderR SC
    rig.joints[8].pivot  = { 0.178f, 1.410f, -0.020f};  // UpperArmL GH
    rig.joints[9].pivot  = {-0.178f, 1.410f, -0.020f};  // UpperArmR GH
    rig.joints[10].pivot = { 0.195f, 1.115f, -0.025f};  // ForearmL Elbow
    rig.joints[11].pivot = {-0.195f, 1.115f, -0.025f};  // ForearmR Elbow
    rig.joints[12].pivot = { 0.228f, 0.865f, -0.015f};  // HandL Wrist
    rig.joints[13].pivot = {-0.228f, 0.865f, -0.015f};  // HandR Wrist
    rig.joints[14].pivot = { 0.092f, 0.890f,  0.005f};  // ThighL Hip
    rig.joints[15].pivot = {-0.092f, 0.890f,  0.005f};  // ThighR Hip
    rig.joints[16].pivot = { 0.088f, 0.465f,  0.000f};  // LowerLegL Knee
    rig.joints[17].pivot = {-0.088f, 0.465f,  0.000f};  // LowerLegR Knee
    rig.joints[18].pivot = { 0.085f, 0.075f, -0.010f};  // FootL Ankle
    rig.joints[19].pivot = {-0.085f, 0.075f, -0.010f};  // FootR Ankle
  }

  // ---------------------------------------------------------------------------
  // 1. Distributed 24-Vertebra Spine Kinematics (White & Panjabi 1990)
  // ---------------------------------------------------------------------------
  {
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> e{};
    std::array<float, 3> root_r{};
    BS_REQUIRE(bs::physics::fill_named_body_pose("spine_twist", e, root_r));
    const auto sp = bs::physics::solve_distributed_spine_24(rig, e, root_r, {0.0f, 0.0f, 0.0f}, &f23);
    // Total commanded thoracolumbar twist = 18 + 34 = 52 deg, smoothly distributed across 17 segments!
    BS_REQUIRE(std::fabs(sp.total_thoracolumbar_twist_deg - 52.0f) < 2.0f);
    // ZERO sharp local hinge kink: no single lumbar vertebra twists > 2.6 deg, no thoracic > 5.5 deg!
    float lum_sum = 0.0f, thx_sum = 0.0f;
    for (uint32_t k = 0u; k < 5u; ++k) {
      lum_sum += sp.segments[k].local_euler_deg[1];
      BS_REQUIRE(std::fabs(sp.segments[k].local_euler_deg[1]) < 2.6f);
    }
    for (uint32_t k = 5u; k < 17u; ++k) {
      thx_sum += sp.segments[k].local_euler_deg[1];
      BS_REQUIRE(std::fabs(sp.segments[k].local_euler_deg[1]) < 5.5f);
    }
    // Thoracic carries ~85% of trunk twist, lumbar ~15%; C1-C2 carries ~48% of neck twist!
    BS_REQUIRE(thx_sum > lum_sum * 4.0f);
    BS_REQUIRE(sp.segments[23].local_euler_deg[1] > sp.segments[18].local_euler_deg[1] * 4.0f);
    std::printf("[stage32_test] 24-vertebra spine twist OK: Lumbar=%.1f deg (max %.2f/lvl), Thoracic=%.1f deg (max %.2f/lvl), C1-C2=%.1f deg\n",
                lum_sum, std::fabs(sp.segments[4].local_euler_deg[1]), thx_sum, sp.max_single_level_twist_deg,
                sp.segments[23].local_euler_deg[1]);
  }

  // ---------------------------------------------------------------------------
  // 2. Overhead Arm Raise vs Cranium Self-Collision ("part around skull")
  // ---------------------------------------------------------------------------
  {
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> e{};
    std::array<float, 3> root_r{};
    BS_REQUIRE(bs::physics::fill_named_body_pose("overhead_reach", e, root_r));
    const auto rep = bs::physics::solve_body_self_collisions(rig, e, root_r);
    BS_REQUIRE(rep.deflected_off_cranium);
    BS_REQUIRE(rep.max_penetration_before_mm > 15.0f);
    BS_REQUIRE(rep.max_penetration_after_mm < 2.0f);
    std::printf("[stage32_test] Overhead vs Cranium OK: pen %.1f mm -> %.2f mm (resolved=%u, iters=%u)\n",
                rep.max_penetration_before_mm, rep.max_penetration_after_mm,
                rep.contacts_resolved, rep.iterations_used);
  }

  // ---------------------------------------------------------------------------
  // 3. Ergonomic Squat Arm vs Thigh/Knee Self-Collision
  // ---------------------------------------------------------------------------
  {
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> e{};
    std::array<float, 3> root_r{};
    BS_REQUIRE(bs::physics::fill_named_body_pose("squat", e, root_r));
    const auto rep = bs::physics::solve_body_self_collisions(rig, e, root_r);
    BS_REQUIRE(rep.deflected_off_thigh_knee);
    BS_REQUIRE(rep.max_penetration_before_mm > 10.0f);
    BS_REQUIRE(rep.max_penetration_after_mm < 2.5f);
    std::printf("[stage32_test] Ergonomic Squat vs Thigh OK: pen %.1f mm -> %.2f mm (resolved=%u, iters=%u)\n",
                rep.max_penetration_before_mm, rep.max_penetration_after_mm,
                rep.contacts_resolved, rep.iterations_used);
  }

  // ---------------------------------------------------------------------------
  // 4. Left Arm vs Right Arm Crossover Self-Collision
  // ---------------------------------------------------------------------------
  {
    std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> e{};
    // Cross both forearms straight inward into the midline directly colliding!
    e[8]  = {-48.0f, -58.0f, -14.0f};
    e[9]  = {-48.0f,  58.0f,  14.0f};
    e[10] = {-78.0f, 0.0f, 0.0f};
    e[11] = {-78.0f, 0.0f, 0.0f};
    const auto rep = bs::physics::solve_body_self_collisions(rig, e);
    BS_REQUIRE(rep.deflected_arm_vs_arm || rep.deflected_off_thorax);
    BS_REQUIRE(rep.max_penetration_after_mm < 3.5f);
    std::printf("[stage32_test] Arm-vs-Arm Crossover OK: pen %.1f mm -> %.2f mm (arm_vs_arm=%d)\n",
                rep.max_penetration_before_mm, rep.max_penetration_after_mm,
                static_cast<int>(rep.deflected_arm_vs_arm));
  }

  // ---------------------------------------------------------------------------
  // 5. DriveSim.org Cockpit IK (Steering, Crossover, Gear Shifter, Stalk, Pedals)
  // ---------------------------------------------------------------------------
  {
    bs::physics::CockpitSpec cock{};
    bs::physics::DriveSimControlInputs inp{};
    inp.steer_angle_deg = 25.0f;
    inp.throttle_01 = 0.40f;
    const auto p_steer = bs::physics::solve_drivesim_cockpit_pose(rig, cock, inp, true);
    BS_REQUIRE(p_steer.left_hand_reach_err_mm < 15.0f);
    BS_REQUIRE(p_steer.right_hand_reach_err_mm < 15.0f);
    BS_REQUIRE(!p_steer.hand_over_hand_crossover_active);
    BS_REQUIRE(p_steer.hand_left.grip == bs::physics::HandGripKind::SteeringWheelRimGrip);
    BS_REQUIRE(p_steer.hand_left.estimated_grip_force_n > 40.0f);

    // Sharp 220 deg turn triggers automatic hand-over-hand crossover!
    inp.steer_angle_deg = 220.0f;
    const auto p_xover = bs::physics::solve_drivesim_cockpit_pose(rig, cock, inp, true);
    BS_REQUIRE(p_xover.hand_over_hand_crossover_active);
    BS_REQUIRE(p_xover.collision_report.max_penetration_after_mm < 3.5f);

    // Right-hand shifting into Gear 5 + Left-hand turn-signal stalk flick + Clutch pressed!
    inp.steer_angle_deg = -12.0f;
    inp.gear = bs::physics::GearSelector::Gear5;
    inp.shifting_blend_01 = 1.0f;
    inp.turn_signal = -1;
    inp.clutch_01 = 0.90f;
    inp.throttle_01 = 0.0f;
    const auto p_shift = bs::physics::solve_drivesim_cockpit_pose(rig, cock, inp, true);
    BS_REQUIRE(p_shift.hand_right.grip == bs::physics::HandGripKind::GearKnobPalmGrip);
    BS_REQUIRE(p_shift.hand_left.grip == bs::physics::HandGripKind::StalkFingerFlick);
    BS_REQUIRE(p_shift.right_hand_reach_err_mm < 18.0f);
    BS_REQUIRE(p_shift.left_hand_reach_err_mm < 18.0f);

    const auto props = bs::physics::build_drivesim_cockpit_props_mesh(rig, cock, inp, 0.0f);
    BS_REQUIRE(props.indices.size() >= 1800u);
    BS_REQUIRE(p_steer.left_palm_grip_err_mm < 15.0f && p_steer.right_palm_grip_err_mm < 15.0f);
    std::printf("[stage32_test] DriveSim Cockpit IK OK: palm_err=(%.1f,%.1f)mm, xover=%d, shift_err=%.1fmm, props=%zu tris\n",
                p_steer.left_palm_grip_err_mm, p_steer.right_palm_grip_err_mm,
                static_cast<int>(p_xover.hand_over_hand_crossover_active),
                p_shift.right_palm_grip_err_mm, props.indices.size() / 3u);

    // Multi-vehicle ergonomics sweep (CompactCar, CityBus 62-deg flat wheel, Motorcycle handlebars, FormulaGT yoke, Rally sequential)
    for (auto vp : {bs::physics::VehiclePresetKind::CompactCar, bs::physics::VehiclePresetKind::CityBus,
                    bs::physics::VehiclePresetKind::Motorcycle, bs::physics::VehiclePresetKind::FormulaGT,
                    bs::physics::VehiclePresetKind::RallySequential}) {
      const auto vc = bs::physics::make_vehicle_cockpit_preset(vp);
      const auto vi = bs::physics::evaluate_drivesim_animation_inputs(vp, 3.0f);
      const auto vpose = bs::physics::solve_drivesim_cockpit_pose(rig, vc, vi, true);
      const auto vprops = bs::physics::build_drivesim_cockpit_props_mesh(rig, vc, vi, 0.0f);
      std::printf("[stage32_test] Vehicle preset %d: palm_err=(%.1f,%.1f)mm, pron=(%.0f,%.0f)deg, wr_tw=(%.1f,%.1f)deg, wr_sw=(%.1f,%.1f)deg, pen=%.2fmm, props=%zu tris\n",
                  static_cast<int>(vp), vpose.left_palm_grip_err_mm, vpose.right_palm_grip_err_mm,
                  vpose.left_forearm_pronation_deg, vpose.right_forearm_pronation_deg,
                  vpose.left_wrist_axial_twist_deg, vpose.right_wrist_axial_twist_deg,
                  vpose.left_wrist_swing_deg, vpose.right_wrist_swing_deg,
                  vpose.collision_report.max_penetration_after_mm, vprops.indices.size() / 3u);
      BS_REQUIRE(vpose.left_palm_grip_err_mm < 15.0f && vpose.right_palm_grip_err_mm < 15.0f);
      BS_REQUIRE(std::fabs(vpose.left_wrist_axial_twist_deg) < 12.0f && std::fabs(vpose.right_wrist_axial_twist_deg) < 12.0f);
      BS_REQUIRE(vprops.indices.size() >= 900u);
    }

    // Verify 38-bone 5-finger tangent-wrap curls tightly around the EXACT curved Torus rim with ZERO penetration!
    if (has_ssm) {
      const auto df = bs::anatomy::derive_dimorphism_profile(f23);
      auto sk_wrap = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, f23, df, true, 0.0f);
      bs::anatomy::assign_skeleton_joint_ids(sk_wrap, rig);
      bs::physics::apply_posed_kinematics_to_skeleton(sk_wrap, rig, p_steer.joint_euler_deg, p_steer.root_rot_deg, false, &f23);
      auto tip_pos = [&]() -> std::array<float, 3> {
        for (const auto& pt : sk_wrap.parts) {
          if (pt.name == "HandDistP3_L" && !pt.positions.empty()) {
            return {pt.positions[0], pt.positions[1], pt.positions[2]};
          }
        }
        return {0, 0, 0};
      };
      const auto before_tip = tip_pos();
      bs::physics::apply_drivesim_hand_articulation_to_skeleton(sk_wrap, rig, p_steer, 0.0f);
      const auto after_tip = tip_pos();
      const float curl_disp_mm = std::sqrt(
          (after_tip[0] - before_tip[0]) * (after_tip[0] - before_tip[0]) +
          (after_tip[1] - before_tip[1]) * (after_tip[1] - before_tip[1]) +
          (after_tip[2] - before_tip[2]) * (after_tip[2] - before_tip[2])) * 1000.0f;

      // Measure worst vertex-level bone penetration across ALL finger & thumb bones against the EXACT Torus/Cylinder/Sphere!
      auto prim_pen_mm = [](const bs::physics::GripContactPrimitive& pr, float x, float y, float z) -> float {
        const float dx = x - pr.center_m[0], dy = y - pr.center_m[1], dz = z - pr.center_m[2];
        float d = 0.0f;
        if (pr.kind == bs::physics::GripPrimitiveKind::Sphere) {
          d = std::sqrt(dx * dx + dy * dy + dz * dz);
        } else {
          const float dot = dx * pr.axis_u[0] + dy * pr.axis_u[1] + dz * pr.axis_u[2];
          const float px = dx - pr.axis_u[0] * dot, py = dy - pr.axis_u[1] * dot, pz = dz - pr.axis_u[2] * dot;
          const float rad_l = std::sqrt(px * px + py * py + pz * pz);
          if (pr.kind == bs::physics::GripPrimitiveKind::Torus) {
            const float qx = rad_l - pr.major_radius_m;
            d = std::sqrt(qx * qx + dot * dot);
          } else {
            d = rad_l;
          }
        }
        return std::max(0.0f, (pr.radius_m - d) * 1000.0f);
      };
      float max_pen_l = 0.0f, max_pen_r = 0.0f;
      std::string worst_bone;
      for (const auto& pt : sk_wrap.parts) {
        const bool is_finger = (pt.name.rfind("HandProxP", 0) == 0 || pt.name.rfind("HandMidP", 0) == 0 ||
                                pt.name.rfind("HandDistP", 0) == 0 || pt.name.rfind("HandMeta", 0) == 0);
        if (!is_finger) continue;
        const bool is_l = (pt.name.size() >= 2 && pt.name.substr(pt.name.size() - 2) == "_L");
        const auto& pr = is_l ? p_steer.left_grip_prim : p_steer.right_grip_prim;
        const size_t nv = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float pen = prim_pen_mm(pr, pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]);
          float& slot = is_l ? max_pen_l : max_pen_r;
          if (pen > slot) {
            slot = pen;
            if (pen >= std::max(max_pen_l, max_pen_r)) worst_bone = pt.name;
          }
        }
      }
      std::printf("[stage32_test] 38-bone exact-torus tangent-wrap OK: curl_disp=%.1f mm, worst_vertex_pen=(L=%.2f, R=%.2f) mm [%s]\n",
                  curl_disp_mm, max_pen_l, max_pen_r, worst_bone.c_str());
      BS_REQUIRE(curl_disp_mm > 20.0f && curl_disp_mm < 140.0f);
      BS_REQUIRE(max_pen_l < 0.8f && max_pen_r < 0.8f);

      // Strict per-digit contact-gap AND zero-penetration audit across CityBus (both hands) & Motorcycle (lever + grip)!
      auto prim_sdf_mm = [](const bs::physics::GripContactPrimitive& pr, float x, float y, float z, bool inc_sec) -> float {
        const float dx = x - pr.center_m[0], dy = y - pr.center_m[1], dz = z - pr.center_m[2];
        float d_main = 1000.0f;
        if (pr.kind == bs::physics::GripPrimitiveKind::Sphere) {
          d_main = (std::sqrt(dx * dx + dy * dy + dz * dz) - pr.radius_m) * 1000.0f;
        } else {
          const float dot = dx * pr.axis_u[0] + dy * pr.axis_u[1] + dz * pr.axis_u[2];
          const float px = dx - pr.axis_u[0] * dot, py = dy - pr.axis_u[1] * dot, pz = dz - pr.axis_u[2] * dot;
          const float rad_l = std::sqrt(px * px + py * py + pz * pz);
          if (pr.kind == bs::physics::GripPrimitiveKind::Torus) {
            const float qx = rad_l - pr.major_radius_m;
            d_main = (std::sqrt(qx * qx + dot * dot) - pr.radius_m) * 1000.0f;
          } else {
            d_main = (rad_l - pr.radius_m) * 1000.0f;
          }
        }
        if (inc_sec && pr.has_secondary) {
          const float ax = pr.secondary_pt_b_m[0] - pr.secondary_pt_m[0];
          const float ay = pr.secondary_pt_b_m[1] - pr.secondary_pt_m[1];
          const float az = pr.secondary_pt_b_m[2] - pr.secondary_pt_m[2];
          const float ab2 = ax * ax + ay * ay + az * az;
          const float t = (ab2 > 1e-8f) ? std::clamp(((x - pr.secondary_pt_m[0]) * ax +
                                                      (y - pr.secondary_pt_m[1]) * ay +
                                                      (z - pr.secondary_pt_m[2]) * az) / ab2, 0.0f, 1.0f) : 0.0f;
          const float qx = x - (pr.secondary_pt_m[0] + ax * t);
          const float qy = y - (pr.secondary_pt_m[1] + ay * t);
          const float qz = z - (pr.secondary_pt_m[2] + az * t);
          const float d_sec = (std::sqrt(qx * qx + qy * qy + qz * qz) - pr.secondary_radius_m) * 1000.0f;
          return std::min(d_main, d_sec);
        }
        return d_main;
      };

      auto audit_vehicle_grip = [&](const char* label, bs::physics::VehiclePresetKind vp,
                                    const bs::physics::DriveSimControlInputs& vi) {
        const auto vc = bs::physics::make_vehicle_cockpit_preset(vp);
        const auto vpose = bs::physics::solve_drivesim_cockpit_pose(rig, vc, vi, true);
        auto sk_v = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, f23, df, true, 0.0f);
        bs::anatomy::assign_skeleton_joint_ids(sk_v, rig);
        bs::physics::apply_posed_kinematics_to_skeleton(sk_v, rig, vpose.joint_euler_deg, vpose.root_rot_deg, false, &f23);
        bs::physics::apply_drivesim_hand_articulation_to_skeleton(sk_v, rig, vpose, 0.0f);

        for (int side = 0; side < 2; ++side) {
          const char* suf = (side == 0) ? "_L" : "_R";
          const auto& pr = (side == 0) ? vpose.left_grip_prim : vpose.right_grip_prim;
          float max_pen = 0.0f;
          std::string max_pen_bone;
          float worst_digit_gap = 0.0f;
          for (int d = 1; d <= 5; ++d) {
            const bool is_lev = pr.has_secondary;
            float best_d_mm = 999.0f;
            for (const char* pre : {"HandProxP", "HandMidP", "HandDistP"}) {
              const std::string bn = std::string(pre) + std::to_string(d) + suf;
              for (const auto& pt : sk_v.parts) {
                if (pt.name != bn) continue;
                const size_t nv = pt.positions.size() / 3u;
                for (size_t i = 0; i < nv; ++i) {
                  const float s_mm = prim_sdf_mm(pr, pt.positions[i*3u], pt.positions[i*3u+1u], pt.positions[i*3u+2u], is_lev);
                  if (s_mm < 0.0f && -s_mm > max_pen) { max_pen = -s_mm; max_pen_bone = bn; }
                  best_d_mm = std::min(best_d_mm, s_mm);
                }
              }
            }
            worst_digit_gap = std::max(worst_digit_gap, best_d_mm);
          }
          std::printf("[stage32_test] Grip contact %-12s %s: worst_pen=%.2f mm [%s], worst_5digit_gap=%.2f mm\n",
                      label, suf, max_pen, max_pen_bone.c_str(), worst_digit_gap);
          BS_REQUIRE(max_pen < 0.8f);
          BS_REQUIRE(worst_digit_gap < 4.5f);
        }
      };

      {
        bs::physics::DriveSimControlInputs bus_in{};
        bus_in.steer_angle_deg = 22.0f;
        audit_vehicle_grip("CityBus", bs::physics::VehiclePresetKind::CityBus, bus_in);
      }
      {
        bs::physics::DriveSimControlInputs moto_in{};
        moto_in.brake_01 = 0.72f;
        moto_in.throttle_01 = 0.25f;
        audit_vehicle_grip("MotoBrake", bs::physics::VehiclePresetKind::Motorcycle, moto_in);

        // Explicit shorty 2-finger motorcycle brake lever zero-pinch gate at 72% AND 100% emergency pull:
        // Ring (d=4) & Pinky (d=5) fingers MUST stay >= 6.0 mm clear of the lever blade AND ball tip!
        for (float pull : {0.72f, 1.00f}) {
          bs::physics::DriveSimControlInputs mp = moto_in;
          mp.brake_01 = pull;
          const auto vc = bs::physics::make_vehicle_cockpit_preset(bs::physics::VehiclePresetKind::Motorcycle);
          const auto vp = bs::physics::solve_drivesim_cockpit_pose(rig, vc, mp, true);
          auto sk_m = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, f23, df, true, 0.0f);
          bs::anatomy::assign_skeleton_joint_ids(sk_m, rig);
          bs::physics::apply_posed_kinematics_to_skeleton(sk_m, rig, vp.joint_euler_deg, vp.root_rot_deg, false, &f23);
          bs::physics::apply_drivesim_hand_articulation_to_skeleton(sk_m, rig, vp, 0.0f);

          const auto& pr = vp.right_grip_prim;
          BS_REQUIRE(pr.has_secondary);
          float min_ring_pinky_lever_mm = 999.0f;
          for (int d : {4, 5}) {
            for (const char* pre : {"HandProxP", "HandMidP", "HandDistP"}) {
              const std::string bn = std::string(pre) + std::to_string(d) + "_R";
              for (const auto& pt : sk_m.parts) {
                if (pt.name != bn) continue;
                const size_t nv = pt.positions.size() / 3u;
                for (size_t i = 0; i < nv; ++i) {
                  const float x = pt.positions[i * 3u], y = pt.positions[i * 3u + 1u], z = pt.positions[i * 3u + 2u];
                  const float ax = pr.secondary_pt_b_m[0] - pr.secondary_pt_m[0];
                  const float ay = pr.secondary_pt_b_m[1] - pr.secondary_pt_m[1];
                  const float az = pr.secondary_pt_b_m[2] - pr.secondary_pt_m[2];
                  const float ab2 = ax * ax + ay * ay + az * az;
                  const float t = (ab2 > 1e-8f) ? std::clamp(((x - pr.secondary_pt_m[0]) * ax +
                                                              (y - pr.secondary_pt_m[1]) * ay +
                                                              (z - pr.secondary_pt_m[2]) * az) / ab2, 0.0f, 1.0f) : 0.0f;
                  const float qx = x - (pr.secondary_pt_m[0] + ax * t);
                  const float qy = y - (pr.secondary_pt_m[1] + ay * t);
                  const float qz = z - (pr.secondary_pt_m[2] + az * t);
                  const float d_blade = (std::sqrt(qx * qx + qy * qy + qz * qz) - pr.secondary_radius_m) * 1000.0f;
                  const float bx = x - pr.secondary_pt_b_m[0];
                  const float by = y - pr.secondary_pt_b_m[1];
                  const float bz = z - pr.secondary_pt_b_m[2];
                  const float d_ball = (std::sqrt(bx * bx + by * by + bz * bz) - 0.0056f) * 1000.0f;
                  min_ring_pinky_lever_mm = std::min({min_ring_pinky_lever_mm, d_blade, d_ball});
                }
              }
            }
          }
          // Also verify BOTH Index (d=2) and Middle (d=3) sit squarely ON the lever blade (not slipping off ball tip!)
          // AND Ring (d=4) & Pinky (d=5) wrap tightly around the handlebar cylinder (`gap <= 3.0 mm`)!
          float worst_lever_digit_gap_mm = 0.0f;
          float worst_lever_digit_t = 0.0f;
          for (int d : {2, 3}) {
            float d_min = 999.0f;
            float d_t_at_min = 0.0f;
            for (const char* pre : {"HandMidP", "HandDistP"}) {
              const std::string bn = std::string(pre) + std::to_string(d) + "_R";
              for (const auto& pt : sk_m.parts) {
                if (pt.name != bn) continue;
                const size_t nv = pt.positions.size() / 3u;
                for (size_t i = 0; i < nv; ++i) {
                  const float x = pt.positions[i * 3u], y = pt.positions[i * 3u + 1u], z = pt.positions[i * 3u + 2u];
                  const float ax = pr.secondary_pt_b_m[0] - pr.secondary_pt_m[0];
                  const float ay = pr.secondary_pt_b_m[1] - pr.secondary_pt_m[1];
                  const float az = pr.secondary_pt_b_m[2] - pr.secondary_pt_m[2];
                  const float ab2 = ax * ax + ay * ay + az * az;
                  const float t_raw = (ab2 > 1e-8f) ? (((x - pr.secondary_pt_m[0]) * ax +
                                                        (y - pr.secondary_pt_m[1]) * ay +
                                                        (z - pr.secondary_pt_m[2]) * az) / ab2) : 0.0f;
                  const float t = std::clamp(t_raw, 0.0f, 1.0f);
                  const float qx = x - (pr.secondary_pt_m[0] + ax * t);
                  const float qy = y - (pr.secondary_pt_m[1] + ay * t);
                  const float qz = z - (pr.secondary_pt_m[2] + az * t);
                  const float dist_mm = (std::sqrt(qx * qx + qy * qy + qz * qz) - pr.secondary_radius_m) * 1000.0f;
                  if (dist_mm < d_min) { d_min = dist_mm; d_t_at_min = t_raw; }
                }
              }
            }
            worst_lever_digit_gap_mm = std::max(worst_lever_digit_gap_mm, d_min);
            worst_lever_digit_t = std::max(worst_lever_digit_t, d_t_at_min);
          }
          float pinky_grip_gap_mm = 999.0f;
          for (const char* pre : {"HandProxP5_R", "HandMidP5_R", "HandDistP5_R"}) {
            for (const auto& pt : sk_m.parts) {
              if (pt.name != pre) continue;
              const size_t nv = pt.positions.size() / 3u;
              for (size_t i = 0; i < nv; ++i) {
                const float dx = pt.positions[i * 3u] - pr.center_m[0];
                const float dy = pt.positions[i * 3u + 1u] - pr.center_m[1];
                const float dz = pt.positions[i * 3u + 2u] - pr.center_m[2];
                const float along = dx * pr.axis_u[0] + dy * pr.axis_u[1] + dz * pr.axis_u[2];
                const float rx = dx - pr.axis_u[0] * along;
                const float ry = dy - pr.axis_u[1] * along;
                const float rz = dz - pr.axis_u[2] * along;
                const float gd = (std::sqrt(rx * rx + ry * ry + rz * rz) - pr.radius_m) * 1000.0f;
                pinky_grip_gap_mm = std::min(pinky_grip_gap_mm, gd);
              }
            }
          }
          std::printf("[stage32_test] Moto shorty lever pull=%.2f Ring/Pinky clr=%.2f mm | Idx/Mid gap=%.2f mm (t=%.2f) | Pinky grip gap=%.2f mm\n",
                      pull, min_ring_pinky_lever_mm, worst_lever_digit_gap_mm, worst_lever_digit_t, pinky_grip_gap_mm);
          BS_REQUIRE(min_ring_pinky_lever_mm >= 6.0f);
          BS_REQUIRE(worst_lever_digit_gap_mm <= 3.0f && worst_lever_digit_t <= 0.98f);
          BS_REQUIRE(pinky_grip_gap_mm <= 2.5f);
        }
      }
      {
        bs::physics::DriveSimControlInputs car_in{};
        car_in.steer_angle_deg = -18.0f;
        audit_vehicle_grip("CompactCar", bs::physics::VehiclePresetKind::CompactCar, car_in);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 6. Data-Oriented Multi-Body `BodyRegistry` SoA (32 concurrent adults + invariant guard!)
  // ---------------------------------------------------------------------------
  {
    bs::BodyRegistry reg(32u);

    // Hard adult invariant check: spawning a minor (<18y) MUST fail!
    bs::BodyGenome minor = f23;
    minor.age_years = 16.5;
    BS_REQUIRE(!reg.spawn(minor, rig).valid());
    BS_REQUIRE(reg.active_count() == 0u);

    std::vector<bs::BodyHandle> handles;
    for (int i = 0; i < 32; ++i) {
      bs::BodyGenome g = f23;
      g.age_years = 19.0 + static_cast<double>(i) * 2.1;
      g.sex = (i % 2 == 0) ? bs::BiologicalSex::Female : bs::BiologicalSex::Male;
      g.metabolic.body_fat_fraction = 0.14 + static_cast<double>(i % 8) * 0.035;
      const auto h = reg.spawn(g, rig, {static_cast<float>(i) * 1.2f, 0.0f, 0.0f}, 0.0f);
      BS_REQUIRE(h.valid());
      std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> pe{};
      std::array<float, 3> pr{};
      bs::physics::fill_named_body_pose((i % 3 == 0) ? "squat" : ((i % 3 == 1) ? "overhead_reach" : "spine_twist"), pe, pr);
      BS_REQUIRE(reg.set_pose(h, pe, pr));
      handles.push_back(h);
    }
    BS_REQUIRE(reg.active_count() == 32u);

    const auto stats = reg.step_all_kinematics_and_collisions(true);
    BS_REQUIRE(stats.active_bodies_stepped == 32u);
    BS_REQUIRE(stats.total_contacts_resolved > 20u);
    BS_REQUIRE(stats.worst_residual_penetration_mm < 3.5f);

    // Generational safety on despawn & slot reuse
    const auto stale = handles[5];
    BS_REQUIRE(reg.despawn(stale));
    BS_REQUIRE(!reg.is_alive(stale));
    BS_REQUIRE(reg.active_count() == 31u);
    const auto fresh = reg.spawn(f23, rig);
    BS_REQUIRE(fresh.valid() && fresh.index == stale.index && fresh.generation > stale.generation);
    BS_REQUIRE(!reg.is_alive(stale));
    BS_REQUIRE(reg.is_alive(fresh));

    std::printf("[stage32_test] BodyRegistry SoA OK: 32 adult bodies stepped in %.2f ms (%.3f ms/body, contacts=%u, max_res=%.2f mm)\n",
                stats.elapsed_ms, stats.elapsed_ms / 32.0, stats.total_contacts_resolved,
                stats.worst_residual_penetration_mm);
  }

  std::printf("bs_stage32_kinematics_test PASSED.\n");
  return 0;
}
