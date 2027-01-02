// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"
#include "physics/garment_interaction_system.h"

namespace {

using bs::anatomy::BoneMaterialKind;
using bs::anatomy::ProceduralBoneMesh;
using bs::anatomy::RigJointId;
using bs::anatomy::kRigJointCount;
using bs::physics::FloorWetContactFootprint;
using bs::physics::GarmentActionPoseOverlay;
using bs::physics::GarmentArchetype;
using bs::physics::GarmentHandSide;
using bs::physics::GarmentInteractionConfig;
using bs::physics::GarmentInteractionController;
using bs::physics::GarmentInteractionStats;
using bs::physics::GarmentLifecycleState;
using bs::physics::GarmentPeelBridgeSample;
using bs::physics::GarmentPeelSeparationEvent;
using bs::physics::UndressStage;
using bs::physics::garment_lifecycle_state_name;
using bs::physics::undress_stage_name;

constexpr float kPi = 3.14159265358979323846f;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] garment_interaction_system_test: %s\n", msg);
    std::exit(1);
  }
}

/// Builds a smooth watertight-style procedural one-piece athletic swimsuit mesh in standing
/// character-local coordinates (Y-up, standing floor at `floor_y_m`, torso spanning
/// `floor_y + 0.76 m` groin hem up to `floor_y + 1.44 m` shoulder straps).
ProceduralBoneMesh make_procedural_swimsuit_mesh(
    int n_theta = 40,
    int n_rows = 36,
    float floor_y_m = 0.0f) {
  ProceduralBoneMesh m{};
  m.name = "Clothing_Swimsuit_Test";
  m.fma_id = "TEST_SWIMSUIT_01";
  m.material = BoneMaterialKind::ClothLayer1Shirt;
  m.hounsfield_units = -350.0f;

  const float y_lo = floor_y_m + 0.76f;
  const float y_hi = floor_y_m + 1.44f;
  const size_t nv = static_cast<size_t>(n_theta * (n_rows + 1));
  m.positions.reserve(nv * 3u);
  m.normals.reserve(nv * 3u);
  m.vertex_ao.assign(nv, 240u);
  m.vertex_uv.reserve(nv * 2u);

  for (int r = 0; r <= n_rows; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(n_rows);
    const float y = y_lo + v * (y_hi - y_lo);

    // Anthropometric female athletic torso cross-section radii (groin -> hip -> waist -> bust -> shoulders).
    const float hip_bulge = 0.030f * std::exp(-((v - 0.22f) * (v - 0.22f)) / 0.018f);
    const float waist_cinch = -0.024f * std::exp(-((v - 0.48f) * (v - 0.48f)) / 0.016f);
    const float bust_bulge = 0.026f * std::exp(-((v - 0.74f) * (v - 0.74f)) / 0.015f);
    const float groin_taper = 0.48f + 0.52f * std::clamp(v / 0.16f, 0.0f, 1.0f);
    const float rx = (0.148f + hip_bulge + waist_cinch + 0.014f * v) * groin_taper;
    const float rz_base = (0.098f + 0.55f * hip_bulge + 0.7f * waist_cinch) * groin_taper;

    for (int c = 0; c < n_theta; ++c) {
      const float u = static_cast<float>(c) / static_cast<float>(n_theta);
      const float th = u * 2.0f * kPi;
      const float st = std::sin(th);
      const float ct = std::cos(th);
      const float front_bust = (ct > 0.0f) ? (bust_bulge * ct * ct) : 0.0f;
      const float x = rx * st;
      const float z = (rz_base + front_bust) * ct;

      const float nx = st / std::max(rx, 0.02f);
      const float nz = ct / std::max(rz_base + front_bust, 0.02f);
      const float nl = std::sqrt(nx * nx + nz * nz);
      m.positions.push_back(x);
      m.positions.push_back(y);
      m.positions.push_back(z);
      m.normals.push_back((nl > 1.0e-6f) ? (nx / nl) : 0.0f);
      m.normals.push_back(0.0f);
      m.normals.push_back((nl > 1.0e-6f) ? (nz / nl) : 1.0f);
      m.vertex_uv.push_back(u);
      m.vertex_uv.push_back(v);
    }
  }

  for (int r = 0; r < n_rows; ++r) {
    for (int c = 0; c < n_theta; ++c) {
      const int c_next = (c + 1) % n_theta;
      const uint32_t a = static_cast<uint32_t>(r * n_theta + c);
      const uint32_t b = static_cast<uint32_t>(r * n_theta + c_next);
      const uint32_t d = static_cast<uint32_t>((r + 1) * n_theta + c);
      const uint32_t e = static_cast<uint32_t>((r + 1) * n_theta + c_next);
      // Outward CCW winding when viewed from outside cylinder.
      m.indices.push_back(a);
      m.indices.push_back(b);
      m.indices.push_back(e);
      m.indices.push_back(a);
      m.indices.push_back(e);
      m.indices.push_back(d);
    }
  }
  return m;
}

/// Builds a compact shorts mesh (`y` spanning `floor_y + 0.66 m .. floor_y + 1.04 m`).
ProceduralBoneMesh make_procedural_shorts_mesh(int n_theta = 28, int n_rows = 16, float floor_y_m = 0.0f) {
  ProceduralBoneMesh m = make_procedural_swimsuit_mesh(n_theta, n_rows, floor_y_m);
  m.name = "Clothing_Shorts_Test";
  const float old_lo = floor_y_m + 0.76f;
  const float old_hi = floor_y_m + 1.44f;
  const float new_lo = floor_y_m + 0.66f;
  const float new_hi = floor_y_m + 1.04f;
  const size_t nv = m.positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    const float u = (m.positions[i * 3u + 1u] - old_lo) / (old_hi - old_lo);
    m.positions[i * 3u + 1u] = new_lo + u * (new_hi - new_lo);
  }
  return m;
}

void verify_mesh_and_pose_integrity(
    const GarmentInteractionController& ctrl,
    size_t expected_nv,
    size_t expected_tri_indices,
    float floor_y_m) {
  const ProceduralBoneMesh& mesh = ctrl.current_mesh();
  require(mesh.positions.size() == expected_nv * 3u, "mesh position buffer size mismatch");
  require(mesh.normals.size() == expected_nv * 3u, "mesh normal buffer size mismatch");
  require(mesh.indices.size() == expected_tri_indices, "mesh triangle index buffer size mismatch");

  for (size_t i = 0u; i < expected_nv; ++i) {
    const float x = mesh.positions[i * 3u];
    const float y = mesh.positions[i * 3u + 1u];
    const float z = mesh.positions[i * 3u + 2u];
    require(std::isfinite(x) && std::isfinite(y) && std::isfinite(z), "non-finite vertex position");
    require(y >= floor_y_m - 1.0e-5f, "vertex penetrated below floor_y");

    const float nx = mesh.normals[i * 3u];
    const float ny = mesh.normals[i * 3u + 1u];
    const float nz = mesh.normals[i * 3u + 2u];
    require(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz), "non-finite vertex normal");
    const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    require(std::fabs(nl - 1.0f) < 1.0e-3f, "non-unit vertex normal");
  }
  for (uint32_t idx : mesh.indices) {
    require(idx < expected_nv, "triangle index out of range");
  }

  const GarmentActionPoseOverlay& ov = ctrl.pose_overlay();
  require(std::isfinite(ov.pelvis_y_offset_m), "non-finite pelvis_y_offset_m");
  require(std::isfinite(ov.overall_blend_weight_01) &&
              ov.overall_blend_weight_01 >= 0.0f && ov.overall_blend_weight_01 <= 1.0f,
          "invalid overall_blend_weight_01");
  for (size_t j = 0u; j < kRigJointCount; ++j) {
    for (size_t a = 0u; a < 3u; ++a) {
      require(std::isfinite(ov.joint_euler_deg[j][a]), "non-finite joint Euler angle");
      require(std::fabs(ov.joint_euler_deg[j][a]) <= 180.0f, "joint Euler angle exceeds 180 deg");
    }
    require(std::isfinite(ov.joint_blend_weights[j]) &&
                ov.joint_blend_weights[j] >= 0.0f && ov.joint_blend_weights[j] <= 1.0f,
            "invalid joint_blend_weights");
  }
  for (size_t a = 0u; a < 3u; ++a) {
    require(std::isfinite(ov.root_rot_deg[a]), "non-finite root_rot_deg");
    require(std::isfinite(ov.left_hand_target_world[a]), "non-finite left_hand_target_world");
    require(std::isfinite(ov.right_hand_target_world[a]), "non-finite right_hand_target_world");
  }
}

std::array<float, 3> expected_worn_world_vertex(
    const ProceduralBoneMesh& rest_mesh,
    size_t idx,
    const std::array<float, 3>& char_pos,
    float yaw_rad) {
  const float lx = rest_mesh.positions[idx * 3u];
  const float ly = rest_mesh.positions[idx * 3u + 1u];
  const float lz = rest_mesh.positions[idx * 3u + 2u];
  const float cy = std::cos(yaw_rad);
  const float sy = std::sin(yaw_rad);
  return {
      char_pos[0] + lx * cy + lz * sy,
      char_pos[1] + ly,
      char_pos[2] - lx * sy + lz * cy,
  };
}

float max_worn_vertex_error_m(
    const ProceduralBoneMesh& current,
    const ProceduralBoneMesh& rest,
    const std::array<float, 3>& char_pos,
    float yaw_rad) {
  const size_t nv = rest.positions.size() / 3u;
  float max_err = 0.0f;
  for (size_t i = 0u; i < nv; ++i) {
    const auto exp_p = expected_worn_world_vertex(rest, i, char_pos, yaw_rad);
    const float dx = current.positions[i * 3u] - exp_p[0];
    const float dy = current.positions[i * 3u + 1u] - exp_p[1];
    const float dz = current.positions[i * 3u + 2u] - exp_p[2];
    const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (d > max_err) max_err = d;
  }
  return max_err;
}

// ============================================================================
// Test 1: Full Undress -> Floor Pile -> Walk-Away Persistence & Wet Transfer
// ============================================================================
void test_undress_floor_pile_and_walk_away_persistence() {
  const ProceduralBoneMesh rest_mesh = make_procedural_swimsuit_mesh(40, 36, 0.0f);
  const size_t nv = rest_mesh.positions.size() / 3u;
  const size_t n_idx = rest_mesh.indices.size();

  GarmentInteractionConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.undress_duration_s = 3.8f;

  GarmentInteractionController ctrl(cfg);
  require(ctrl.attach_garment(rest_mesh, GarmentArchetype::OnePieceSwimsuit), "attach_garment failed");
  require(ctrl.state() == GarmentLifecycleState::WornOnBody, "initial state must be WornOnBody");
  require(ctrl.vertex_count() == nv, "vertex_count mismatch");

  // Give garment realistic wet saturation across lower groin/hip band.
  std::vector<float> sat(nv, 0.15f);
  for (size_t i = 0u; i < nv; ++i) {
    if (rest_mesh.positions[i * 3u + 1u] < 1.02f) sat[i] = 0.85f;
  }
  require(ctrl.set_vertex_wetness_01(sat, 4.5e-5f), "set_vertex_wetness_01 failed");

  const std::array<float, 3> char_start{0.20f, 0.0f, -0.15f};
  const float char_yaw = 0.25f;
  ctrl.reset_to_worn(char_start, char_yaw);
  verify_mesh_and_pose_integrity(ctrl, nv, n_idx, cfg.floor_y_m);

  require(ctrl.begin_undress(), "begin_undress failed from WornOnBody");
  require(ctrl.state() == GarmentLifecycleState::Undressing, "state must transition to Undressing");
  require(!ctrl.begin_undress(), "duplicate begin_undress must be rejected");

  const float dt = 1.0f / 60.0f;
  const std::array<float, 3> lh{char_start[0] + 0.24f, 0.86f, char_start[2] + 0.08f};
  const std::array<float, 3> rh{char_start[0] - 0.24f, 0.86f, char_start[2] + 0.08f};

  bool saw_stage1 = false;
  bool saw_stage2 = false;
  bool saw_stage3 = false;
  bool saw_stage4 = false;
  bool saw_full_body_pose = false;
  uint64_t hip_groin_peel_events = 0u;
  uint32_t max_active_bridges = 0u;
  float max_peel_gap = 0.0f;

  for (int step = 0; step < 260; ++step) {
    ctrl.step(dt, char_start, char_yaw, lh, rh, 1.45f);
    if ((step % 15) == 0 || ctrl.state() == GarmentLifecycleState::RestingOnFloor) {
      verify_mesh_and_pose_integrity(ctrl, nv, n_idx, cfg.floor_y_m);
    }

    const UndressStage stg = ctrl.undress_stage();
    if (stg == UndressStage::ShoulderStrapPeel) saw_stage1 = true;
    if (stg == UndressStage::TorsoAndHipRoll) saw_stage2 = true;
    if (stg == UndressStage::LegSlideAndStepOut) {
      saw_stage3 = true;
      if (!ctrl.pose_overlay().upper_body_only_mask) saw_full_body_pose = true;
    }
    if (stg == UndressStage::AnkleDropAndCrumple) saw_stage4 = true;

    for (const GarmentPeelSeparationEvent& ev : ctrl.last_step_peel_events()) {
      require(ev.gap_m > 0.0f && std::isfinite(ev.gap_m), "peel event must have positive finite gap");
      require(ev.separation_speed_m_s > 0.0f && std::isfinite(ev.separation_speed_m_s),
              "peel event must have positive finite separation speed");
      if (ev.is_groin_or_hip_zone != 0u) {
        ++hip_groin_peel_events;
        if (ev.gap_m > max_peel_gap) max_peel_gap = ev.gap_m;
      }
    }
    const auto& bridges = ctrl.active_peel_bridges();
    if (static_cast<uint32_t>(bridges.size()) > max_active_bridges) {
      max_active_bridges = static_cast<uint32_t>(bridges.size());
    }
    for (const GarmentPeelBridgeSample& br : bridges) {
      require(br.active && br.gap_m > 0.0f, "active peel bridge must be valid");
    }

    if (ctrl.state() == GarmentLifecycleState::RestingOnFloor) break;
  }

  require(saw_stage1 && saw_stage2 && saw_stage3 && saw_stage4,
          "all 4 undressing stages must execute");
  require(saw_full_body_pose, "Stage 3 step-out must engage full-body pose overlay");
  require(ctrl.state() == GarmentLifecycleState::RestingOnFloor,
          "undressing must finish in RestingOnFloor");
  require(hip_groin_peel_events > 20u, "must emit substantial hip/groin GarmentPeelSeparationEvent records");
  require(max_active_bridges >= 4u, "must export live GarmentPeelBridgeSample anchors during peel");

  // Validate floor pile height, zero floor penetration, and wet floor transfer.
  const GarmentInteractionStats floor_stats = ctrl.compute_stats();
  require(floor_stats.aabb_min_world[1] >= cfg.floor_y_m + 0.0014f,
          "floor pile must stay cleanly above floor_y with zero penetration");
  require(floor_stats.aabb_max_world[1] < cfg.floor_y_m + 0.08f,
          "floor pile max_y must remain under floor_y + 0.08 m");
  require(floor_stats.pile_height_m >= 0.012f && floor_stats.pile_height_m <= 0.055f,
          "floor pile height must sit in realistic crumpled range (~12..55 mm)");

  // Let wet garment dwell slightly on floor and confirm wet floor footprint transfer.
  for (int i = 0; i < 30; ++i) {
    ctrl.step(dt, char_start, char_yaw, lh, rh, 1.45f);
  }
  const FloorWetContactFootprint fp = ctrl.floor_wet_footprint();
  require(fp.active && fp.floor_wet_footprint_volume_m3 > 0.0f,
          "wet garment on floor must transfer positive floor_wet_footprint_volume_m3");
  require(fp.contact_area_m2 > 0.01f && fp.radius_m > 0.05f,
          "floor wet contact footprint must have positive area and radius");

  // Walk character +3.0 m away while turning; floor garment centroid must stay fixed (< 1 mm)!
  const std::array<float, 3> drop_centroid = ctrl.compute_stats().centroid_world;
  const std::array<float, 3> drop_floor_center = ctrl.floor_center_world();
  for (int i = 1; i <= 120; ++i) {
    const float t = static_cast<float>(i) / 120.0f;
    const std::array<float, 3> walk_pos{char_start[0] + 3.0f * t, 0.0f, char_start[2] - 1.1f * t};
    const float walk_yaw = char_yaw + 1.6f * t;
    const std::array<float, 3> wlh{walk_pos[0] + 0.24f, 0.88f, walk_pos[2] + 0.12f};
    const std::array<float, 3> wrh{walk_pos[0] - 0.24f, 0.88f, walk_pos[2] + 0.12f};
    ctrl.step(dt, walk_pos, walk_yaw, wlh, wrh, 1.45f);
  }
  const std::array<float, 3> after_walk_centroid = ctrl.compute_stats().centroid_world;
  const float drift_m = std::sqrt(
      (after_walk_centroid[0] - drop_centroid[0]) * (after_walk_centroid[0] - drop_centroid[0]) +
      (after_walk_centroid[1] - drop_centroid[1]) * (after_walk_centroid[1] - drop_centroid[1]) +
      (after_walk_centroid[2] - drop_centroid[2]) * (after_walk_centroid[2] - drop_centroid[2]));
  require(drift_m < 0.001f, "RestingOnFloor garment centroid drifted when character walked +3 m away");
  require(std::fabs(ctrl.floor_center_world()[0] - drop_floor_center[0]) < 1.0e-5f,
          "floor_center_world must remain decoupled from character locomotion");

  std::printf("[PASS] Test 1: Undress -> Floor Pile (h=%.1f mm, hip_events=%llu, bridges=%u, "
              "wet_vol=%.2e m^3, walk_drift=%.4f mm)\n",
              static_cast<double>(floor_stats.pile_height_m * 1000.0f),
              static_cast<unsigned long long>(hip_groin_peel_events),
              max_active_bridges,
              static_cast<double>(fp.floor_wet_footprint_volume_m3),
              static_cast<double>(drift_m * 1000.0f));
}

// ============================================================================
// Test 2: Proximity Gate -> Pick Up -> Carry & Inertial Swing -> Toss/Drop
// ============================================================================
void test_pickup_carry_inertial_swing_and_toss_drop() {
  const ProceduralBoneMesh rest_mesh = make_procedural_swimsuit_mesh(36, 32, 0.0f);
  const size_t nv = rest_mesh.positions.size() / 3u;
  const size_t n_idx = rest_mesh.indices.size();

  GarmentInteractionConfig cfg{};
  cfg.floor_y_m = 0.0f;
  GarmentInteractionController ctrl(cfg);
  require(ctrl.attach_garment(rest_mesh, GarmentArchetype::OnePieceSwimsuit), "attach failed");

  const float dt = 1.0f / 60.0f;
  std::array<float, 3> char_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> lh{0.24f, 0.90f, 0.12f};
  std::array<float, 3> rh{-0.24f, 0.90f, 0.12f};

  require(ctrl.begin_undress(), "begin_undress failed");
  for (int i = 0; i < 250 && ctrl.state() != GarmentLifecycleState::RestingOnFloor; ++i) {
    ctrl.step(dt, char_pos, 0.0f, lh, rh, 1.0f);
  }
  require(ctrl.state() == GarmentLifecycleState::RestingOnFloor, "must settle to RestingOnFloor");

  // Too far (3.0 m): proximity gate must reject pickup!
  const std::array<float, 3> far_pos{ctrl.floor_center_world()[0] + 3.0f, 0.0f, ctrl.floor_center_world()[2]};
  require(!ctrl.can_pick_up(far_pos, 1.15f), "can_pick_up must be false at 3.0 m distance");
  require(!ctrl.begin_pickup(GarmentHandSide::Right, far_pos), "begin_pickup must reject at 3.0 m");
  require(ctrl.state() == GarmentLifecycleState::RestingOnFloor, "state must remain RestingOnFloor");

  // Walk back within 0.6 m -> pick up into Right hand!
  const std::array<float, 3> near_pos{ctrl.floor_center_world()[0] + 0.50f, 0.0f, ctrl.floor_center_world()[2] - 0.25f};
  require(ctrl.distance_to_floor_garment_m(near_pos) < 0.60f, "expected distance < 0.60 m");
  require(ctrl.can_pick_up(near_pos, 1.15f), "can_pick_up must succeed within 0.6 m");
  require(ctrl.begin_pickup(GarmentHandSide::Right, near_pos), "begin_pickup must succeed");
  require(ctrl.state() == GarmentLifecycleState::PickingUp, "state must enter PickingUp");

  std::array<float, 3> carry_lh{near_pos[0] + 0.22f, 0.96f, near_pos[2] + 0.14f};
  std::array<float, 3> carry_rh{near_pos[0] - 0.22f, 0.96f, near_pos[2] + 0.14f};
  for (int i = 0; i < 120 && ctrl.state() != GarmentLifecycleState::HeldInHand; ++i) {
    ctrl.step(dt, near_pos, 0.0f, carry_lh, carry_rh, 1.15f);
    if ((i % 20) == 0) verify_mesh_and_pose_integrity(ctrl, nv, n_idx, cfg.floor_y_m);
  }
  require(ctrl.state() == GarmentLifecycleState::HeldInHand, "must transition PickingUp -> HeldInHand");
  require(ctrl.pose_overlay().upper_body_only_mask, "HeldInHand pose must be upper_body_only_mask");

  // Let hanging garment settle briefly at stationary hand.
  for (int i = 0; i < 30; ++i) {
    ctrl.step(dt, near_pos, 0.0f, carry_lh, carry_rh, 1.15f);
  }
  const GarmentInteractionStats hang_rest = ctrl.compute_stats();
  require(hang_rest.aabb_min_world[1] >= cfg.floor_y_m + 0.0014f, "hanging cloth must stay above floor_y");
  require(hang_rest.centroid_world[1] < carry_rh[1] - 0.08f, "hanging cloth centroid must drape below hand");

  // Move hand dynamically forward (+X at 1.8 m/s) to test inertial pendulum trail & swing!
  float peak_trail_lag_x = 0.0f;
  float peak_swing_deg = 0.0f;
  std::array<float, 3> move_char = near_pos;
  std::array<float, 3> move_lh = carry_lh;
  std::array<float, 3> move_rh = carry_rh;
  for (int i = 0; i < 45; ++i) {
    const float dx = 1.8f * dt;
    move_char[0] += dx;
    move_lh[0] += dx;
    move_rh[0] += dx;
    ctrl.step(dt, move_char, 0.0f, move_lh, move_rh, 1.15f);
    const GarmentInteractionStats st = ctrl.compute_stats();
    require(st.aabb_min_world[1] >= cfg.floor_y_m + 0.0014f, "moving hand cloth penetrated floor");
    const float trail_x = move_rh[0] - st.centroid_world[0];  // Positive = trailing behind +X motion
    if (trail_x > peak_trail_lag_x) peak_trail_lag_x = trail_x;
    if (st.pendulum_swing_angle_deg > peak_swing_deg) peak_swing_deg = st.pendulum_swing_angle_deg;
  }
  require(peak_trail_lag_x > 0.025f && peak_trail_lag_x < 0.70f,
          "hanging cloth must trail moving hand with realistic finite inertial lag");
  require(peak_swing_deg > 3.0f && peak_swing_deg < 75.0f,
          "pendulum swing angle must be physically finite and non-zero");

  // Stop hand and allow partial damped swing recovery.
  for (int i = 0; i < 40; ++i) {
    ctrl.step(dt, move_char, 0.0f, move_lh, move_rh, 1.15f);
  }
  verify_mesh_and_pose_integrity(ctrl, nv, n_idx, cfg.floor_y_m);

  // Toss garment forward with velocity {0.6, 0.2, 0.0} m/s -> DroppingToFloor -> RestingOnFloor!
  const std::array<float, 3> release_centroid = ctrl.compute_stats().centroid_world;
  require(ctrl.begin_drop({0.6f, 0.2f, 0.0f}), "begin_drop must succeed from HeldInHand");
  require(ctrl.state() == GarmentLifecycleState::DroppingToFloor, "state must enter DroppingToFloor");

  bool landed = false;
  for (int i = 0; i < 240; ++i) {
    ctrl.step(dt, move_char, 0.0f, move_lh, move_rh, 1.15f);
    if ((i % 20) == 0 || ctrl.state() == GarmentLifecycleState::RestingOnFloor) {
      verify_mesh_and_pose_integrity(ctrl, nv, n_idx, cfg.floor_y_m);
    }
    if (ctrl.state() == GarmentLifecycleState::RestingOnFloor) {
      landed = true;
      break;
    }
  }
  require(landed, "tossed garment must settle back to RestingOnFloor");
  const GarmentInteractionStats landed_stats = ctrl.compute_stats();
  const float forward_travel_x = landed_stats.centroid_world[0] - release_centroid[0];
  require(forward_travel_x > 0.08f, "tossed garment must land forward of release point");
  require(landed_stats.aabb_min_world[1] >= cfg.floor_y_m + 0.0014f,
          "dropped floor pile must stay above floor_y");
  require(landed_stats.aabb_max_world[1] < cfg.floor_y_m + 0.08f,
          "dropped floor pile must settle below floor_y + 0.08 m");
  require(landed_stats.rms_vertex_speed_m_s < 0.01f, "settled floor pile must have near-zero speed");

  std::printf("[PASS] Test 2: Pickup & Carry (trail=%.1f mm, swing=%.1f deg) -> Toss (+%.1f cm X, "
              "settled_h=%.1f mm)\n",
              static_cast<double>(peak_trail_lag_x * 1000.0f),
              static_cast<double>(peak_swing_deg),
              static_cast<double>(forward_travel_x * 100.0f),
              static_cast<double>(landed_stats.pile_height_m * 1000.0f));
}

// ============================================================================
// Test 3: Full Put-On Reverse Cycle (Both from Floor AND from HeldInHand)
// ============================================================================
void test_put_on_reverse_cycle_from_floor_and_hand() {
  const ProceduralBoneMesh rest_mesh = make_procedural_swimsuit_mesh(36, 32, 0.0f);
  const size_t nv = rest_mesh.positions.size() / 3u;
  const size_t n_idx = rest_mesh.indices.size();

  GarmentInteractionConfig cfg{};
  cfg.floor_y_m = 0.0f;
  cfg.put_on_duration_s = 4.2f;
  GarmentInteractionController ctrl(cfg);
  require(ctrl.attach_garment(rest_mesh, GarmentArchetype::OnePieceSwimsuit), "attach failed");

  const float dt = 1.0f / 60.0f;
  const std::array<float, 3> char_a{0.40f, 0.0f, 0.30f};
  const float yaw_a = -0.35f;
  const std::array<float, 3> lh_a{char_a[0] + 0.22f, 0.90f, char_a[2] + 0.10f};
  const std::array<float, 3> rh_a{char_a[0] - 0.22f, 0.90f, char_a[2] + 0.10f};
  ctrl.reset_to_worn(char_a, yaw_a);

  // Undress onto floor first.
  require(ctrl.begin_undress(), "undress failed");
  for (int i = 0; i < 260 && ctrl.state() != GarmentLifecycleState::RestingOnFloor; ++i) {
    ctrl.step(dt, char_a, yaw_a, lh_a, rh_a, 1.0f);
  }
  require(ctrl.state() == GarmentLifecycleState::RestingOnFloor, "expected RestingOnFloor");

  // Path A: Put on directly from nearby RestingOnFloor!
  require(!ctrl.begin_put_on({char_a[0] + 4.0f, 0.0f, char_a[2]}),
          "begin_put_on from floor must reject when character is out of reach");
  require(ctrl.begin_put_on(char_a), "begin_put_on from nearby floor must succeed");
  require(ctrl.state() == GarmentLifecycleState::PuttingOn, "state must enter PuttingOn");

  for (int i = 0; i < 280 && ctrl.state() != GarmentLifecycleState::WornOnBody; ++i) {
    ctrl.step(dt, char_a, yaw_a, lh_a, rh_a, 1.0f);
    if ((i % 25) == 0) verify_mesh_and_pose_integrity(ctrl, nv, n_idx, cfg.floor_y_m);
  }
  require(ctrl.state() == GarmentLifecycleState::WornOnBody,
          "Path A PuttingOn must restore WornOnBody");
  const float err_floor_m = max_worn_vertex_error_m(ctrl.current_mesh(), rest_mesh, char_a, yaw_a);
  require(err_floor_m < 0.0005f, "Path A restored worn geometry error must be < 0.5 mm");

  // Path B: Undress -> Pick up into LEFT hand -> Walk & rotate -> Put on from HeldInHand!
  require(ctrl.begin_undress(), "second undress failed");
  for (int i = 0; i < 260 && ctrl.state() != GarmentLifecycleState::RestingOnFloor; ++i) {
    ctrl.step(dt, char_a, yaw_a, lh_a, rh_a, 1.0f);
  }
  require(ctrl.state() == GarmentLifecycleState::RestingOnFloor, "expected second RestingOnFloor");

  require(ctrl.begin_pickup(GarmentHandSide::Left, char_a), "Left hand pickup failed");
  for (int i = 0; i < 110 && ctrl.state() != GarmentLifecycleState::HeldInHand; ++i) {
    ctrl.step(dt, char_a, yaw_a, lh_a, rh_a, 1.0f);
  }
  require(ctrl.state() == GarmentLifecycleState::HeldInHand, "expected HeldInHand (Left)");
  require(ctrl.held_hand() == GarmentHandSide::Left, "held_hand must report Left");

  // Move to a brand-new world position and yaw before putting on from hand.
  const std::array<float, 3> char_b{-1.25f, 0.0f, 0.90f};
  const float yaw_b = 0.85f;
  const std::array<float, 3> lh_b{char_b[0] + 0.20f, 0.92f, char_b[2] + 0.12f};
  const std::array<float, 3> rh_b{char_b[0] - 0.20f, 0.92f, char_b[2] + 0.12f};
  for (int i = 0; i < 15; ++i) {
    ctrl.step(dt, char_b, yaw_b, lh_b, rh_b, 1.0f);
  }

  require(ctrl.begin_put_on(char_b), "begin_put_on from HeldInHand must succeed");
  require(ctrl.state() == GarmentLifecycleState::PuttingOn, "state must enter PuttingOn from hand");
  for (int i = 0; i < 280 && ctrl.state() != GarmentLifecycleState::WornOnBody; ++i) {
    ctrl.step(dt, char_b, yaw_b, lh_b, rh_b, 1.0f);
    if ((i % 25) == 0) verify_mesh_and_pose_integrity(ctrl, nv, n_idx, cfg.floor_y_m);
  }
  require(ctrl.state() == GarmentLifecycleState::WornOnBody,
          "Path B PuttingOn must restore WornOnBody");
  const float err_hand_m = max_worn_vertex_error_m(ctrl.current_mesh(), rest_mesh, char_b, yaw_b);
  require(err_hand_m < 0.0005f, "Path B restored worn geometry error must be < 0.5 mm");

  // Also test write_to_mesh export helper.
  ProceduralBoneMesh exported{};
  require(ctrl.write_to_mesh(exported), "write_to_mesh failed");
  require(exported.positions == ctrl.current_mesh().positions, "write_to_mesh positions mismatch");

  std::printf("[PASS] Test 3: Put-On Reverse Cycle (from_floor max_err=%.4f mm, "
              "from_hand max_err=%.4f mm)\n",
              static_cast<double>(err_floor_m * 1000.0f),
              static_cast<double>(err_hand_m * 1000.0f));
}

// ============================================================================
// Test 4: 1T vs 8T Bit-Exact Parity, Performance Budget & Edge Cases
// ============================================================================
void test_multithreaded_parity_performance_and_edge_cases() {
  const ProceduralBoneMesh rest_mesh = make_procedural_swimsuit_mesh(44, 40, 0.0f);
  const size_t nv = rest_mesh.positions.size() / 3u;
  const size_t n_idx = rest_mesh.indices.size();

  GarmentInteractionConfig cfg{};
  cfg.floor_y_m = 0.0f;
  GarmentInteractionController c1(cfg);
  GarmentInteractionController c8(cfg);
  c1.set_thread_count(1u);
  c8.set_thread_count(8u);

  require(c1.attach_garment(rest_mesh, GarmentArchetype::OnePieceSwimsuit), "c1 attach failed");
  require(c8.attach_garment(rest_mesh, GarmentArchetype::OnePieceSwimsuit), "c8 attach failed");

  const float dt = 1.0f / 60.0f;
  std::array<float, 3> cp{0.0f, 0.0f, 0.0f};
  std::array<float, 3> lh{0.24f, 0.94f, 0.12f};
  std::array<float, 3> rh{-0.24f, 0.94f, 0.12f};

  double total_8t_ms = 0.0;
  uint32_t total_8t_steps = 0u;

  auto step_both = [&](int n_steps, float vx_hand, float wet_mf) {
    for (int s = 0; s < n_steps; ++s) {
      cp[0] += vx_hand * dt;
      lh[0] += vx_hand * dt;
      rh[0] += vx_hand * dt;
      c1.step(dt, cp, 0.15f, lh, rh, wet_mf);
      c8.step(dt, cp, 0.15f, lh, rh, wet_mf);
      total_8t_ms += c8.compute_stats().last_step_ms;
      ++total_8t_steps;
    }
  };

  auto check_parity = [&](const char* phase_label) {
    require(c1.state() == c8.state(), phase_label);
    require(c1.undress_stage() == c8.undress_stage(), phase_label);
    const auto& p1 = c1.current_mesh().positions;
    const auto& p8 = c8.current_mesh().positions;
    const auto& n1 = c1.current_mesh().normals;
    const auto& n8 = c8.current_mesh().normals;
    float max_p_diff = 0.0f;
    float max_n_diff = 0.0f;
    for (size_t i = 0u; i < p1.size(); ++i) {
      max_p_diff = std::max(max_p_diff, std::fabs(p1[i] - p8[i]));
      max_n_diff = std::max(max_n_diff, std::fabs(n1[i] - n8[i]));
    }
    require(max_p_diff < 1.0e-6f, "1T vs 8T vertex position parity violation");
    require(max_n_diff < 1.0e-6f, "1T vs 8T vertex normal parity violation");
    const auto s1 = c1.compute_stats();
    const auto s8 = c8.compute_stats();
    require(s1.total_peel_events_emitted == s8.total_peel_events_emitted,
            "1T vs 8T peel event count parity violation");
    require(std::fabs(s1.floor_wet_footprint_volume_m3 - s8.floor_wet_footprint_volume_m3) < 1.0e-9f,
            "1T vs 8T floor wet footprint volume parity violation");
  };

  // Drive both controllers identically across all 7 lifecycle states!
  require(c1.begin_undress() && c8.begin_undress(), "undress start parity failed");
  step_both(120, 0.0f, 1.35f);
  check_parity("mid-undressing parity");
  step_both(130, 0.0f, 1.35f);
  check_parity("resting-on-floor parity");

  require(c1.begin_pickup(GarmentHandSide::Right, cp) &&
              c8.begin_pickup(GarmentHandSide::Right, cp),
          "pickup start parity failed");
  step_both(95, 0.0f, 1.35f);
  check_parity("held-in-hand parity");

  step_both(35, 1.4f, 1.35f);
  check_parity("moving-hand swing parity");

  require(c1.begin_drop({0.55f, 0.15f, -0.10f}) &&
              c8.begin_drop({0.55f, 0.15f, -0.10f}),
          "drop start parity failed");
  step_both(150, 0.0f, 1.35f);
  check_parity("post-toss floor settle parity");

  const std::array<float, 3> land_cp{c8.floor_center_world()[0], 0.0f, c8.floor_center_world()[2]};
  cp = land_cp;
  lh = {cp[0] + 0.24f, 0.94f, cp[2] + 0.12f};
  rh = {cp[0] - 0.24f, 0.94f, cp[2] + 0.12f};
  require(c1.begin_put_on(cp) && c8.begin_put_on(cp), "put_on start parity failed");
  step_both(265, 0.0f, 1.35f);
  check_parity("put_on completion parity");
  verify_mesh_and_pose_integrity(c8, nv, n_idx, cfg.floor_y_m);

  const double mean_ms = total_8t_ms / static_cast<double>(std::max<uint32_t>(1u, total_8t_steps));
  require(mean_ms < 2.5, "real-time cloth evaluation exceeded safe performance ceiling");

  // Extra archetype + non-zero skeleton floor_y (-0.91 m) + NaN/zero-dt guard test.
  const float skel_floor_y = -0.91f;
  const ProceduralBoneMesh shorts = make_procedural_shorts_mesh(28, 16, skel_floor_y);
  GarmentInteractionConfig skel_cfg{};
  skel_cfg.floor_y_m = skel_floor_y;
  GarmentInteractionController shorts_ctrl(skel_cfg);
  require(shorts_ctrl.attach_garment(shorts, GarmentArchetype::ShortsOrTrousers),
          "shorts attach failed");
  require(shorts_ctrl.begin_undress(), "shorts undress failed");
  // Guard against non-positive dt and non-finite inputs.
  shorts_ctrl.step(0.0f, {0.0f, 0.0f, 0.0f}, 0.0f, {0.2f, 0.0f, 0.1f}, {-0.2f, 0.0f, 0.1f}, 1.0f);
  shorts_ctrl.step(-0.01f, {0.0f, 0.0f, 0.0f}, 0.0f, {0.2f, 0.0f, 0.1f}, {-0.2f, 0.0f, 0.1f}, 1.0f);
  for (int i = 0; i < 250 && shorts_ctrl.state() != GarmentLifecycleState::RestingOnFloor; ++i) {
    shorts_ctrl.step(dt, {0.0f, 0.0f, 0.0f}, 0.0f, {0.22f, -0.05f, 0.1f}, {-0.22f, -0.05f, 0.1f}, 1.0f);
  }
  require(shorts_ctrl.state() == GarmentLifecycleState::RestingOnFloor,
          "shorts must finish in RestingOnFloor at elevated/negative floor_y");
  const auto shorts_stats = shorts_ctrl.compute_stats();
  require(shorts_stats.aabb_min_world[1] >= skel_floor_y + 0.0014f &&
              shorts_stats.aabb_max_world[1] < skel_floor_y + 0.08f,
          "shorts floor pile must sit cleanly on custom floor_y = -0.91 m");
  verify_mesh_and_pose_integrity(
      shorts_ctrl,
      shorts.positions.size() / 3u,
      shorts.indices.size(),
      skel_floor_y);

  // Check string helper names are non-empty ASCII.
  require(std::string(garment_lifecycle_state_name(GarmentLifecycleState::HeldInHand)) == "HeldInHand",
          "garment_lifecycle_state_name mismatch");
  require(std::string(undress_stage_name(UndressStage::TorsoAndHipRoll)) == "TorsoAndHipRoll",
          "undress_stage_name mismatch");

  std::printf("[PASS] Test 4: 1T vs 8T Bit-Exact Parity (%zu verts, mean=%.3f ms/frame), "
              "Shorts + Custom floor_y=%.2f m, & Guard Checks\n",
              nv, mean_ms, static_cast<double>(skel_floor_y));
}

// ============================================================================
// Test 5: Anti-Mega-Hump Squat Kinematics & Continuous Strap-Removal Hand Audit
// ============================================================================
void test_swimsuit_anti_mega_hump_and_strap_hand_kinematics() {
  const ProceduralBoneMesh swimsuit = make_procedural_swimsuit_mesh(40, 36, 0.0f);
  const size_t nv = swimsuit.positions.size() / 3u;
  const size_t n_idx = swimsuit.indices.size();

  GarmentInteractionConfig cfg{};
  cfg.floor_y_m = 0.0f;
  GarmentInteractionController ctrl(cfg);
  require(ctrl.attach_garment(swimsuit, GarmentArchetype::OnePieceSwimsuit),
          "swimsuit attach failed for anti-mega-hump test");

  const float dt = 1.0f / 60.0f;
  const std::array<float, 3> cp{0.0f, 0.0f, 0.0f};
  const std::array<float, 3> lh{0.24f, 0.94f, 0.12f};
  const std::array<float, 3> rh{-0.24f, 0.94f, 0.12f};

  auto check_overlay_finite_and_bounded = [&](const GarmentActionPoseOverlay& ov, const char* stage_tag) {
    require(std::isfinite(ov.overall_blend_weight_01) && ov.overall_blend_weight_01 >= -1e-4f &&
                ov.overall_blend_weight_01 <= 1.0001f,
            stage_tag);
    require(std::isfinite(ov.pelvis_y_offset_m) && ov.pelvis_y_offset_m >= -0.75f &&
                ov.pelvis_y_offset_m <= 0.25f,
            stage_tag);
    for (int a = 0; a < 3; ++a) {
      const size_t ua = static_cast<size_t>(a);
      require(std::isfinite(ov.root_rot_deg[ua]) && std::fabs(ov.root_rot_deg[ua]) <= 90.0f, stage_tag);
      require(std::isfinite(ov.left_hand_target_world[ua]) &&
                  std::fabs(ov.left_hand_target_world[ua]) <= 2.5f,
              stage_tag);
      require(std::isfinite(ov.right_hand_target_world[ua]) &&
                  std::fabs(ov.right_hand_target_world[ua]) <= 2.5f,
              stage_tag);
    }
    for (size_t j = 0u; j < kRigJointCount; ++j) {
      require(std::isfinite(ov.joint_blend_weights[j]) && ov.joint_blend_weights[j] >= -1e-4f &&
                  ov.joint_blend_weights[j] <= 1.0001f,
              stage_tag);
      for (int a = 0; a < 3; ++a) {
        const float deg = ov.joint_euler_deg[j][static_cast<size_t>(a)];
        require(std::isfinite(deg) && std::fabs(deg) <= 175.0f, stage_tag);
      }
    }
  };

  // Phase A: Undressing (ShoulderStrapPeel hand continuity + SteppingOut spine audit)
  require(ctrl.begin_undress(), "begin_undress failed in Test 5");
  size_t strap_frames = 0u;
  size_t step_out_frames = 0u;
  float max_strap_hand_step_m = 0.0f;
  float min_strap_hand_sep_m = 1e9f;
  float strap_start_y_m = 0.0f;
  float strap_end_y_m = 0.0f;
  float max_step_out_spine_deg = 0.0f;
  float max_undress_spine_deg = 0.0f;
  std::array<float, 3> prev_lh{}, prev_rh{};
  bool have_prev_strap = false;

  for (int f = 0; f < 300 && ctrl.state() == GarmentLifecycleState::Undressing; ++f) {
    ctrl.step(dt, cp, 0.0f, lh, rh, 1.0f);
    const auto& ov = ctrl.pose_overlay();
    check_overlay_finite_and_bounded(ov, "Undressing pose overlay must stay finite and bounded");

    const float lum_x = ov.joint_euler_deg[static_cast<size_t>(RigJointId::Lumbar)][0];
    const float thx_x = ov.joint_euler_deg[static_cast<size_t>(RigJointId::Thorax)][0];
    const float spine_flex = lum_x + thx_x;
    max_undress_spine_deg = std::max(max_undress_spine_deg, spine_flex);

    if (ov.undress_stage == UndressStage::ShoulderStrapPeel) {
      ++strap_frames;
      const float lx = ov.left_hand_target_world[0];
      const float ly = ov.left_hand_target_world[1];
      const float rx = ov.right_hand_target_world[0];
      const float ry = ov.right_hand_target_world[1];
      const float avg_y = 0.5f * (ly + ry);
      if (strap_frames == 1u) strap_start_y_m = avg_y;
      strap_end_y_m = avg_y;
      require(lx > 0.04f && rx < -0.04f, "strap-peel hand targets must stay bilaterally separated on L/R shoulders");
      min_strap_hand_sep_m = std::min(min_strap_hand_sep_m, lx - rx);
      require(ly >= 0.65f && ly <= 1.75f && ry >= 0.65f && ry <= 1.75f,
              "strap-peel hand targets must stay within upper-body reach envelope");
      if (have_prev_strap) {
        const float dl = std::sqrt(
            (ov.left_hand_target_world[0] - prev_lh[0]) * (ov.left_hand_target_world[0] - prev_lh[0]) +
            (ov.left_hand_target_world[1] - prev_lh[1]) * (ov.left_hand_target_world[1] - prev_lh[1]) +
            (ov.left_hand_target_world[2] - prev_lh[2]) * (ov.left_hand_target_world[2] - prev_lh[2]));
        const float dr = std::sqrt(
            (ov.right_hand_target_world[0] - prev_rh[0]) * (ov.right_hand_target_world[0] - prev_rh[0]) +
            (ov.right_hand_target_world[1] - prev_rh[1]) * (ov.right_hand_target_world[1] - prev_rh[1]) +
            (ov.right_hand_target_world[2] - prev_rh[2]) * (ov.right_hand_target_world[2] - prev_rh[2]));
        max_strap_hand_step_m = std::max(max_strap_hand_step_m, std::max(dl, dr));
      }
      prev_lh = ov.left_hand_target_world;
      prev_rh = ov.right_hand_target_world;
      have_prev_strap = true;
    } else if (ov.undress_stage == UndressStage::LegSlideAndStepOut) {
      ++step_out_frames;
      max_step_out_spine_deg = std::max(max_step_out_spine_deg, spine_flex);
    }
  }
  require(ctrl.state() == GarmentLifecycleState::RestingOnFloor, "undress cycle must finish on floor");
  require(strap_frames >= 20u && step_out_frames >= 20u,
          "must sample sufficient ShoulderStrapPeel and SteppingOut keyframes");
  require(max_strap_hand_step_m <= 0.08f,
          "strap-removal hand kinematics must stay continuous (<= 0.08 m/step at 60 Hz, zero snaps/explosions)");
  require(min_strap_hand_sep_m >= 0.12f,
          "left and right hands must stay clearly separated during shoulder strap removal");
  require(strap_start_y_m >= 1.12f && strap_end_y_m < strap_start_y_m - 0.015f,
          "strap-removal hand targets must start at shoulder strap height and descend smoothly");
  require(max_step_out_spine_deg <= 46.0f && max_undress_spine_deg <= 46.0f,
          "SteppingOut and Undressing keyframes must avoid extreme hunchback spine curvature");
  verify_mesh_and_pose_integrity(ctrl, nv, n_idx, 0.0f);

  // Phase B: PickingUp anti-mega-hump squat kinematics audit for BOTH Right and Left hands!
  float worst_pickup_spine_deg = 0.0f;
  float peak_pickup_hip_deg = 0.0f;
  float peak_pickup_knee_deg = 0.0f;
  float deepest_pickup_pelvis_m = 0.0f;

  for (GarmentHandSide side : {GarmentHandSide::Right, GarmentHandSide::Left}) {
    require(ctrl.begin_pickup(side, cp), "begin_pickup failed in anti-mega-hump audit");
    float max_sp_side = 0.0f;
    float max_lum_side = 0.0f;
    float max_thx_side = 0.0f;
    float max_hip_side = 0.0f;
    float max_knee_side = 0.0f;
    float min_pel_y_side = 0.0f;
    float max_roll_side = 0.0f;
    float max_hand_step_side = 0.0f;
    std::array<float, 3> prev_h{};
    bool have_prev_h = false;
    bool checked_peak_ratio = false;

    for (int f = 0; f < 160 && ctrl.state() == GarmentLifecycleState::PickingUp; ++f) {
      ctrl.step(dt, cp, 0.0f, lh, rh, 1.0f);
      const auto& ov = ctrl.pose_overlay();
      check_overlay_finite_and_bounded(ov, "PickingUp pose overlay must stay finite and bounded");

      const float lum_x = ov.joint_euler_deg[static_cast<size_t>(RigJointId::Lumbar)][0];
      const float thx_x = ov.joint_euler_deg[static_cast<size_t>(RigJointId::Thorax)][0];
      const float spine_flex = lum_x + thx_x;
      const float hip_l = -ov.joint_euler_deg[static_cast<size_t>(RigJointId::ThighL)][0];
      const float hip_r = -ov.joint_euler_deg[static_cast<size_t>(RigJointId::ThighR)][0];
      const float knee_l = ov.joint_euler_deg[static_cast<size_t>(RigJointId::LowerLegL)][0];
      const float knee_r = ov.joint_euler_deg[static_cast<size_t>(RigJointId::LowerLegR)][0];

      max_sp_side = std::max(max_sp_side, spine_flex);
      max_lum_side = std::max(max_lum_side, lum_x);
      max_thx_side = std::max(max_thx_side, thx_x);
      max_hip_side = std::max(max_hip_side, std::min(hip_l, hip_r));
      max_knee_side = std::max(max_knee_side, std::min(knee_l, knee_r));
      min_pel_y_side = std::min(min_pel_y_side, ov.pelvis_y_offset_m);
      max_roll_side = std::max(max_roll_side, std::fabs(ov.root_rot_deg[2]));

      const auto& active_h = (side == GarmentHandSide::Left) ? ov.left_hand_target_world : ov.right_hand_target_world;
      if (have_prev_h) {
        const float dh = std::sqrt(
            (active_h[0] - prev_h[0]) * (active_h[0] - prev_h[0]) +
            (active_h[1] - prev_h[1]) * (active_h[1] - prev_h[1]) +
            (active_h[2] - prev_h[2]) * (active_h[2] - prev_h[2]));
        max_hand_step_side = std::max(max_hand_step_side, dh);
      }
      prev_h = active_h;
      have_prev_h = true;

      if (ov.action_progress_01 >= 0.36f && ov.action_progress_01 <= 0.56f) {
        require(!ov.upper_body_only_mask, "PickingUp squat must engage full-body lower-limb kinematics");
        require(std::min(hip_l, hip_r) >= 2.0f * std::max(0.0f, spine_flex) &&
                    std::min(knee_l, knee_r) >= 2.0f * std::max(0.0f, spine_flex),
                "PickingUp must drive descent via hip/knee squat (>= 2x spine flexion), not mega-hump stoop");
        checked_peak_ratio = true;
      }
    }

    require(ctrl.state() == GarmentLifecycleState::HeldInHand, "pickup must finish in HeldInHand");
    require(checked_peak_ratio, "must verify peak PickingUp squat ratio keyframes");
    require(max_sp_side <= 35.0f && max_lum_side <= 28.0f && max_thx_side <= 20.0f,
            "PickingUp anti-mega-hump gate: Lumbar + Thorax spine flexion MUST be <= 35.0 deg");
    require(max_hip_side >= 70.0f && max_knee_side >= 75.0f && min_pel_y_side <= -0.25f,
            "PickingUp must execute healthy deep hip/knee squat (hip>=70deg, knee>=75deg, pelvis_y<=-0.25m)");
    require(max_roll_side <= 5.0f, "PickingUp squat must avoid lateral root roll instability");
    require(max_hand_step_side <= 0.25f, "PickingUp grasping hand trajectory must remain continuous without spikes");

    worst_pickup_spine_deg = std::max(worst_pickup_spine_deg, max_sp_side);
    peak_pickup_hip_deg = std::max(peak_pickup_hip_deg, max_hip_side);
    peak_pickup_knee_deg = std::max(peak_pickup_knee_deg, max_knee_side);
    deepest_pickup_pelvis_m = std::min(deepest_pickup_pelvis_m, min_pel_y_side);

    if (side == GarmentHandSide::Right) {
      // Drop back cleanly to floor to test Left-hand pickup next.
      require(ctrl.begin_drop({0.0f, 0.0f, 0.0f}), "drop between R/L pickup checks failed");
      for (int f = 0; f < 180 && ctrl.state() != GarmentLifecycleState::RestingOnFloor; ++f) {
        ctrl.step(dt, cp, 0.0f, lh, rh, 1.0f);
      }
      require(ctrl.state() == GarmentLifecycleState::RestingOnFloor, "garment must resettle on floor");
    }
  }

  // Phase C: PuttingOn (SteppingIn & PullingUp spine & hand continuity audit)
  require(ctrl.begin_put_on(cp), "begin_put_on failed in Test 5");
  size_t step_in_frames = 0u;
  size_t pull_up_frames = 0u;
  float max_step_in_spine_deg = 0.0f;
  float max_pull_up_spine_deg = 0.0f;

  for (int f = 0; f < 300 && ctrl.state() == GarmentLifecycleState::PuttingOn; ++f) {
    ctrl.step(dt, cp, 0.0f, lh, rh, 1.0f);
    const auto& ov = ctrl.pose_overlay();
    check_overlay_finite_and_bounded(ov, "PuttingOn pose overlay must stay finite and bounded");
    const float spine_flex =
        ov.joint_euler_deg[static_cast<size_t>(RigJointId::Lumbar)][0] +
        ov.joint_euler_deg[static_cast<size_t>(RigJointId::Thorax)][0];
    if (ov.action_progress_01 < 0.44f) {
      ++step_in_frames;
      max_step_in_spine_deg = std::max(max_step_in_spine_deg, spine_flex);
    } else {
      ++pull_up_frames;
      max_pull_up_spine_deg = std::max(max_pull_up_spine_deg, spine_flex);
    }
  }
  require(ctrl.state() == GarmentLifecycleState::WornOnBody, "PuttingOn must complete in WornOnBody");
  require(step_in_frames >= 20u && pull_up_frames >= 20u,
          "must sample both SteppingIn and PullingUp keyframes");
  require(max_step_in_spine_deg <= 46.0f && max_pull_up_spine_deg <= 36.0f,
          "SteppingIn and PullingUp spine flexion must remain non-hunched (<= 46 / <= 36 deg)");
  verify_mesh_and_pose_integrity(ctrl, nv, n_idx, 0.0f);

  std::printf("[PASS] Test 5: Anti-Mega-Hump & Strap-Peel Kinematics | PickingUp spine=%.1fdeg (<=35) "
              "hip=%.1fdeg knee=%.1fdeg pelY=%.2fm | StepOut=%.1fdeg StepIn=%.1fdeg PullUp=%.1fdeg | "
              "StrapHand maxStep=%.4fm sep=%.3fm y=%.2f->%.2fm\n",
              worst_pickup_spine_deg, peak_pickup_hip_deg, peak_pickup_knee_deg, deepest_pickup_pelvis_m,
              max_step_out_spine_deg, max_step_in_spine_deg, max_pull_up_spine_deg,
              max_strap_hand_step_m, min_strap_hand_sep_m, strap_start_y_m, strap_end_y_m);
}

}  // namespace

int main() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::printf("=== garment_interaction_system_test (BS_EDITION_FULL=1, threads=%zu) ===\n",
              bs::default_num_threads());
#else
  std::printf("=== garment_interaction_system_test (BS_EDITION_FULL=0, threads=%zu) ===\n",
              bs::default_num_threads());
#endif

  test_undress_floor_pile_and_walk_away_persistence();
  test_pickup_carry_inertial_swing_and_toss_drop();
  test_put_on_reverse_cycle_from_floor_and_hand();
  test_multithreaded_parity_performance_and_edge_cases();
  test_swimsuit_anti_mega_hump_and_strap_hand_kinematics();

  std::printf("=== ALL garment_interaction_system_test CHECKS PASSED ===\n");
  return 0;
}
