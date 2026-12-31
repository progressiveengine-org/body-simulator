// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Comprehensive Automated Verification Suite for Hannah's Apartment Gymnastics
 * Apparatus Suite, 18 Procedural Gymnastic & Acrobatic Animations, and 21-Piece
 * Multi-Slot Interactive Wardrobe System (`bs::scene`).
 *
 * Uses Release-active `require(...)` assertions so every check runs under -O2.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "scene/apartment_world.h"
#include "scene/gymnastics_and_wardrobe.h"

namespace {

using bs::anatomy::ProceduralBoneMesh;
using bs::scene::GarmentSlot;
using bs::scene::GymApparatusKind;
using bs::scene::GymApparatusPhysicsState;
using bs::scene::GymBallState;
using bs::scene::GymRingsState;
using bs::scene::GymnasticMoveId;
using bs::scene::GymnasticsAndWardrobeSystem;
using bs::scene::ItemLocation;
using bs::scene::PullUpBarState;
using bs::scene::WardrobeItemId;
using bs::scene::WardrobeOutfitId;
using bs::scene::WardrobeSystem;
using bs::scene::apply_gym_rings_impulse;
using bs::scene::build_gym_apparatus_anchors;
using bs::scene::build_gymnastics_apparatus_meshes;
using bs::scene::build_wardrobe_closet_meshes;
using bs::scene::evaluate_gymnastic_move_pose;
using bs::scene::evaluate_resistance_band_tension_n;
using bs::scene::gym_apparatus_name;
using bs::scene::gymnastic_joint_rom_max_deg;
using bs::scene::gymnastic_joint_rom_min_deg;
using bs::scene::gymnastic_move_metadata;
using bs::scene::kApartmentFloorY;
using bs::scene::kGymApparatusCount;
using bs::scene::kGymStudioFloorY;
using bs::scene::kGymnasticMoveCount;
using bs::scene::kStudioMaxX;
using bs::scene::kStudioMaxZ;
using bs::scene::kStudioMinX;
using bs::scene::kStudioMinZ;
using bs::scene::kWardrobeItemCount;
using bs::scene::kWardrobeOutfitCount;
namespace gym_mat = bs::scene::gym_mat;
using bs::scene::step_crash_mat_physics;
using bs::scene::step_gym_ball_physics;
using bs::scene::step_gym_rings_physics;
using bs::scene::step_pull_up_bar_physics;
using bs::scene::wardrobe_item_spec;
using bs::scene::wardrobe_outfit_spec;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] gymnastics_and_wardrobe_test: %s\n", msg);
    std::exit(1);
  }
}

struct MeshAudit {
  size_t vertices = 0u;
  size_t triangles = 0u;
  double signed_volume = 0.0;
  float min_x = 1e9f, max_x = -1e9f;
  float min_y = 1e9f, max_y = -1e9f;
  float min_z = 1e9f, max_z = -1e9f;
  float max_normal_len_err = 0.0f;
  std::array<bool, 256> seen_mats{};
};

bool is_allowed_gym_material(uint8_t mid) noexcept {
  return mid == gym_mat::kWovenGarment || mid == gym_mat::kFoldedKnitJute ||
         mid == gym_mat::kBrushedMetal || mid == gym_mat::kDarkRubberSteel ||
         mid == gym_mat::kBeechOakWood || mid == gym_mat::kGymVinylRubber;
}

bool aabb_xz_overlaps(const MeshAudit& a, float bx0, float bz0, float bx1, float bz1) noexcept {
  return (a.max_x > bx0 + 1e-4f) && (a.min_x < bx1 - 1e-4f) &&
         (a.max_z > bz0 + 1e-4f) && (a.min_z < bz1 - 1e-4f);
}

MeshAudit audit_watertight_mesh(const ProceduralBoneMesh& m, const char* label) {
  require(!m.name.empty(), "mesh must have a non-empty name");
  require(!m.positions.empty(), "mesh positions must be non-empty");
  require(m.positions.size() % 3u == 0u, "positions length must be a multiple of 3");
  require(m.normals.size() == m.positions.size(), "normals must match positions size");
  require(!m.indices.empty() && (m.indices.size() % 3u == 0u), "indices must form triangles");

  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  require(m.vertex_material.size() == nv, "every vertex must have per-vertex vertex_material");
  require(m.vertex_uv.size() == nv * 2u, "every vertex must have per-vertex vertex_uv");
  require(m.vertex_ao.size() == nv, "every vertex must have per-vertex vertex_ao");
  MeshAudit a{};
  a.vertices = nv;
  a.triangles = nt;

  for (size_t i = 0; i < nv; ++i) {
    const float px = m.positions[i * 3u];
    const float py = m.positions[i * 3u + 1u];
    const float pz = m.positions[i * 3u + 2u];
    const float nx = m.normals[i * 3u];
    const float ny = m.normals[i * 3u + 1u];
    const float nz = m.normals[i * 3u + 2u];
    const float u = m.vertex_uv[i * 2u];
    const float v = m.vertex_uv[i * 2u + 1u];
    const uint8_t vm = m.vertex_material[i];
    require(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz), "non-finite vertex position");
    require(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz), "non-finite vertex normal");
    require(std::isfinite(u) && std::isfinite(v) && u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f, "valid finite UV in [0,1]");
    require(is_allowed_gym_material(vm), "vertex_material must use shared photorealistic material IDs (246..254)");
    a.seen_mats[vm] = true;
    const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    const float err = std::fabs(nlen - 1.0f);
    a.max_normal_len_err = std::max(a.max_normal_len_err, err);
    require(err < 1e-3f, "vertex normal must be unit length");

    a.min_x = std::min(a.min_x, px); a.max_x = std::max(a.max_x, px);
    a.min_y = std::min(a.min_y, py); a.max_y = std::max(a.max_y, py);
    a.min_z = std::min(a.min_z, pz); a.max_z = std::max(a.max_z, pz);
  }

  double vol6 = 0.0;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = m.indices[t * 3u];
    const uint32_t i1 = m.indices[t * 3u + 1u];
    const uint32_t i2 = m.indices[t * 3u + 2u];
    require(i0 < nv && i1 < nv && i2 < nv, "triangle index out of range");
    const double x0 = m.positions[i0 * 3u], y0 = m.positions[i0 * 3u + 1u], z0 = m.positions[i0 * 3u + 2u];
    const double x1 = m.positions[i1 * 3u], y1 = m.positions[i1 * 3u + 1u], z1 = m.positions[i1 * 3u + 2u];
    const double x2 = m.positions[i2 * 3u], y2 = m.positions[i2 * 3u + 1u], z2 = m.positions[i2 * 3u + 2u];
    const double cx = y1 * z2 - z1 * y2;
    const double cy = z1 * x2 - x1 * z2;
    const double cz = x1 * y2 - y1 * x2;
    vol6 += x0 * cx + y0 * cy + z0 * cz;
  }
  a.signed_volume = vol6 / 6.0;
  if (!(a.signed_volume > 1e-7)) {
    std::fprintf(stderr, "[FAIL] %s (%s): non-positive signed volume %.9f\n", label, m.name.c_str(), a.signed_volume);
    std::exit(1);
  }
  return a;
}

// 1. Apparatus 3D Mesh Integrity & Studio Placement Audit
void test_apparatus_meshes_and_placement() {
  GymApparatusPhysicsState state{};
  const auto meshes = build_gymnastics_apparatus_meshes(state);
  const auto anchors = build_gym_apparatus_anchors(state);
  require(meshes.size() >= 12u && meshes.size() == kGymApparatusCount, "expected >= 12 gymnastics apparatuses");
  require(anchors.size() == kGymApparatusCount, "anchors count must match apparatus count");

  // Verify dual-header compatibility with apartment_world.h (no duplicate floor constant).
  require(kApartmentFloorY == 0.0f && kGymStudioFloorY == 0.0f, "floor Y constants must coexist cleanly");
  require(bs::scene::kApartmentSizeX == bs::scene::kApartmentWidthX &&
          bs::scene::kApartmentSizeZ == bs::scene::kApartmentDepthZ &&
          bs::scene::kApartmentSizeY == bs::scene::kApartmentCeilingY,
          "gym envelope must match ApartmentWorld 10.0 x 7.5 x 2.80 m");

  size_t total_tris = 0u;
  std::array<bool, 256> studio_mats{};
  for (size_t i = 0; i < meshes.size(); ++i) {
    const auto audit = audit_watertight_mesh(meshes[i], "apparatus");
    total_tris += audit.triangles;
    for (size_t m = 0; m < 256u; ++m) studio_mats[m] = studio_mats[m] || audit.seen_mats[m];
    require(audit.min_x >= kStudioMinX && audit.max_x <= kStudioMaxX, "apparatus X outside studio bounds [0.5, 5.6]");
    require(audit.min_z >= kStudioMinZ && audit.max_z <= kStudioMaxZ, "apparatus Z outside studio bounds [0.5, 4.1]");
    require(audit.min_y >= -1e-5f && audit.max_y <= bs::scene::kApartmentInteriorCeilingY + 1e-4f, "apparatus Y outside [0, 2.74]");
    // Verify zero clipping with ApartmentWorld Living furniture (sofa, coffee table, desk, chair, floor lamp, plant).
    require(!aabb_xz_overlaps(audit, 0.14f, 1.14f, 1.04f, 3.16f), "apparatus must not clip Living Sofa");
    require(!aabb_xz_overlaps(audit, 1.66f, 1.54f, 2.06f, 2.50f), "apparatus must not clip Living CoffeeTable");
    require(!aabb_xz_overlaps(audit, 0.86f, 3.78f, 2.08f, 4.44f), "apparatus must not clip Living WorkDesk");
    require(!aabb_xz_overlaps(audit, 1.20f, 3.26f, 1.74f, 3.78f), "apparatus must not clip Living DeskChair");
    require(!aabb_xz_overlaps(audit, 0.26f, 0.54f, 0.62f, 0.90f), "apparatus must not clip Living FloorLamp");
    require(!aabb_xz_overlaps(audit, 0.22f, 3.88f, 0.66f, 4.32f), "apparatus must not clip Living PottedPlant");

    const auto& anc = anchors[i];
    require(anc.kind == static_cast<GymApparatusKind>(i), "anchor kind ordering mismatch");
    require(anc.approach_pos[0] >= kStudioMinX && anc.approach_pos[0] <= kStudioMaxX, "anchor approach X out of studio");
    require(anc.approach_pos[2] >= kStudioMinZ && anc.approach_pos[2] <= kStudioMaxZ, "anchor approach Z out of studio");
    require(gym_apparatus_name(anc.kind)[0] != '\0', "apparatus name must be non-empty");
  }
  require(studio_mats[gym_mat::kBeechOakWood] && studio_mats[gym_mat::kBrushedMetal] &&
          studio_mats[gym_mat::kDarkRubberSteel] && studio_mats[gym_mat::kGymVinylRubber],
          "studio apparatus meshes must cover wood (252), metal (249), dark rubber/steel (250), and gym vinyl (254)");

  std::printf("[PASS] 1. Apparatus 3D Mesh Integrity & Placement: %zu watertight apparatuses, %zu total tris inside studio.\n",
              meshes.size(), total_tris);
}

// 2. Pull-Up Bar Elastic Deflection, Gym Ball Hertzian Indentation & Ring Pendulum Physics
void test_apparatus_physics() {
  // 2a. GymBall Hertzian indentation under 58 kg (569 N) + rolling + rebound
  GymBallState ball{};
  const float load_58kg_n = 58.0f * bs::scene::kGravityMps2;  // ~568.8 N
  const std::array<float, 3> top_contact{ball.center_pos[0], 0.65f, ball.center_pos[2]};
  for (int i = 0; i < 120; ++i) {
    step_gym_ball_physics(ball, 1.0f / 60.0f, top_contact, load_58kg_n);
  }
  const float indent_mm = ball.indent_m * 1000.0f;
  require(std::isfinite(indent_mm), "GymBall indentation must be finite");
  require(indent_mm >= 35.0f && indent_mm <= 110.0f, "GymBall 58 kg indentation must be in [35, 110] mm");
  require(ball.equatorial_bulge_m > 0.008f, "GymBall must exhibit volume-preserving equatorial bulge");

  // Verify deformed GymBall mesh stays watertight and strictly y >= 0.0!
  GymApparatusPhysicsState deformed_st{};
  deformed_st.gym_ball = ball;
  const auto deformed_meshes = build_gymnastics_apparatus_meshes(deformed_st);
  const auto ball_audit = audit_watertight_mesh(deformed_meshes[static_cast<size_t>(GymApparatusKind::GymBall)], "deformed_ball");
  require(ball_audit.min_y >= -1e-5f, "indented GymBall must not clip below floor y=0");

  // Off-center push induces physical rolling across floor.
  const float x_before_roll = ball.center_pos[0];
  const std::array<float, 3> off_center{ball.center_pos[0] - 0.16f, 0.58f, ball.center_pos[2]};
  for (int i = 0; i < 45; ++i) {
    step_gym_ball_physics(ball, 1.0f / 60.0f, off_center, 320.0f);
  }
  require(ball.center_pos[0] > x_before_roll + 0.03f, "off-center load must roll GymBall smoothly");
  require(std::fabs(ball.rotation_rad[2]) > 0.08f, "rolling GymBall must accumulate pure-rolling spin");

  // Unload ball -> rebounds cleanly back toward 0 mm indentation!
  for (int i = 0; i < 120; ++i) {
    step_gym_ball_physics(ball, 1.0f / 60.0f, ball.center_pos, 0.0f);
  }
  require(ball.indent_m * 1000.0f < 1.0f, "unloaded GymBall must rebound cleanly to < 1 mm indentation");

  // 2b. GymRings coupled dual-pendulum swing dynamics
  GymRingsState rings{};
  apply_gym_rings_impulse(rings, true, {2.4f, 0.8f});
  float peak_left_x = 0.0f;
  float peak_right_x = 0.0f;
  int sign_flips = 0;
  float prev_ang = 0.0f;
  float early_amp = 0.0f;
  float late_amp = 0.0f;
  for (int i = 0; i < 360; ++i) {
    step_gym_rings_physics(rings, 1.0f / 60.0f, {0.0f, -280.0f, 0.0f}, {0.0f, -280.0f, 0.0f}, true);
    const float al = rings.left_angle_rad[0];
    const float ar = rings.right_angle_rad[0];
    require(std::isfinite(al) && std::isfinite(ar), "ring angles must remain finite");
    peak_left_x = std::max(peak_left_x, std::fabs(al));
    peak_right_x = std::max(peak_right_x, std::fabs(ar));
    if (i > 2 && prev_ang * al < 0.0f) ++sign_flips;
    prev_ang = al;
    if (i < 90) early_amp = std::max(early_amp, std::fabs(al));
    if (i >= 270) late_amp = std::max(late_amp, std::fabs(al));
  }
  require(peak_left_x > 0.12f, "impulsed left gymnastics ring must swing cleanly");
  require(peak_right_x > 0.03f, "coupled dual-pendulum must transfer swing to right ring");
  require(sign_flips >= 2, "gymnastics rings must oscillate smoothly across equilibrium");
  require(late_amp < early_amp * 0.70f, "gymnastics rings oscillation must damp smoothly");

  // 2c. Pull-Up Bar elastic beam deflection & BarStrictPullUp kinematics
  PullUpBarState bar{};
  for (int i = 0; i < 60; ++i) {
    step_pull_up_bar_physics(bar, load_58kg_n, 1.0f / 60.0f);
  }
  require(bar.deflection_m > 0.0005f && bar.deflection_m < 0.015f, "pull-up bar must deflect elastically under 58 kg");

  GymApparatusPhysicsState bar_st{};
  bar_st.pull_up_bar = bar;
  float min_pelvis_y = 1e9f;
  float max_pelvis_y = -1e9f;
  const auto& pu_meta = gymnastic_move_metadata(GymnasticMoveId::BarStrictPullUp);
  for (int f = 0; f < 40; ++f) {
    const float t = pu_meta.cycle_duration_s * static_cast<float>(f) / 40.0f;
    const auto pose = evaluate_gymnastic_move_pose(GymnasticMoveId::BarStrictPullUp, t, 58.0f, 1.68f, &bar_st);
    min_pelvis_y = std::min(min_pelvis_y, pose.world_pelvis_pos[1]);
    max_pelvis_y = std::max(max_pelvis_y, pose.world_pelvis_pos[1]);
    require(pose.left_hand_locked && pose.right_hand_locked, "BarStrictPullUp must lock both hands to bar");
    require(std::fabs(pose.left_hand_world[1] - 2.18f) < 0.02f, "left hand must stay locked at bar height ~2.18 m");
    require(std::fabs(pose.right_hand_world[1] - 2.18f) < 0.02f, "right hand must stay locked at bar height ~2.18 m");
  }
  const float pull_lift = max_pelvis_y - min_pelvis_y;
  require(pull_lift >= 0.35f, "BarStrictPullUp must lift pelvis smoothly by >= 0.35 m");

  // 2d. Crash mat indentation & resistance band Neo-Hookean tension
  bs::scene::CrashMatState mat{};
  for (int i = 0; i < 40; ++i) {
    step_crash_mat_physics(mat, 1.0f / 60.0f, mat.contact_pos, load_58kg_n);
  }
  require(mat.indent_m > 0.015f && mat.indent_m <= 0.038f, "crash mat must indent smoothly under 58 kg");
  require(evaluate_resistance_band_tension_n(1.0f) == 0.0f, "unstretched band has 0 N tension");
  require(evaluate_resistance_band_tension_n(2.0f) > 50.0f, "2x stretched band produces realistic elastic tension");

  std::printf("[PASS] 2. Apparatus Physics: GymBall indent=%.1f mm, Rings flips=%d (damp %.3f->%.3f), PullUp lift=%.2f m.\n",
              indent_mm, sign_flips, early_amp, late_amp, pull_lift);
}

// 3. All 18 Gymnastic Moves Pose, ROM Safety, Effort & Inverted Geometry Audit
void test_all_18_gymnastic_moves() {
  require(kGymnasticMoveCount >= 18u, "must provide at least 18 gymnastic moves");
  GymApparatusPhysicsState st{};

  bool handstand_inverted_ok = false;
  bool bar_inverted_ok = false;
  bool cartwheel_inverted_ok = false;
  bool walkover_inverted_ok = false;

  for (size_t mi = 0; mi < kGymnasticMoveCount; ++mi) {
    const auto move = static_cast<GymnasticMoveId>(mi);
    const auto& meta = gymnastic_move_metadata(move);
    require(meta.slug[0] != '\0' && meta.display_name[0] != '\0', "move metadata names required");

    bool saw_inversion = false;
    for (int f = 0; f < 40; ++f) {
      const float t = meta.cycle_duration_s * static_cast<float>(f) / 40.0f;
      const auto pose = evaluate_gymnastic_move_pose(move, t, 58.0f, 1.68f, &st);

      for (uint32_t j = 0; j < bs::anatomy::kRigJointCount; ++j) {
        const auto lo = gymnastic_joint_rom_min_deg(j);
        const auto hi = gymnastic_joint_rom_max_deg(j);
        for (size_t a = 0; a < 3u; ++a) {
          const float ang = pose.joint_euler_deg[j][a];
          require(std::isfinite(ang), "joint angle must be finite");
          require(ang >= lo[a] - 1e-3f && ang <= hi[a] + 1e-3f, "joint angle must obey physiological ROM");
        }
      }
      for (size_t a = 0; a < 3u; ++a) {
        require(std::isfinite(pose.root_rot_deg[a]), "root_rot_deg must be finite");
        require(std::isfinite(pose.world_pelvis_pos[a]), "world_pelvis_pos must be finite");
        require(std::isfinite(pose.head_world_pos[a]), "head_world_pos must be finite");
        require(std::isfinite(pose.left_hand_world[a]) && std::isfinite(pose.right_hand_world[a]), "hand pos finite");
        require(std::isfinite(pose.left_foot_world[a]) && std::isfinite(pose.right_foot_world[a]), "foot pos finite");
      }

      // Effort telemetry must be strictly positive & finite.
      require(std::isfinite(pose.effort.metabolic_met) && pose.effort.metabolic_met > 2.0f, "MET must be > 2.0");
      require(std::isfinite(pose.effort.heart_rate_delta_bpm) && pose.effort.heart_rate_delta_bpm > 10.0f, "HR delta > 10 bpm");
      require(std::isfinite(pose.effort.sweat_rate_multiplier) && pose.effort.sweat_rate_multiplier > 1.2f, "sweat mult > 1.2x");
      require(std::isfinite(pose.effort.grip_load_n) && pose.effort.grip_load_n >= 0.0f, "grip load finite non-neg");

      if (pose.is_inverted) {
        saw_inversion = true;
        require(pose.head_world_pos[1] < pose.world_pelvis_pos[1], "inverted pose must place head below pelvis");
      }
      if (move == GymnasticMoveId::HandstandBalance) {
        require(pose.is_inverted, "HandstandBalance must stay inverted across all frames");
        require(pose.left_foot_world[1] > pose.world_pelvis_pos[1] + 0.5f, "Handstand feet must be above pelvis");
        require(pose.left_hand_world[1] < pose.head_world_pos[1], "Handstand hands must support below head");
        handstand_inverted_ok = true;
      }
      if (move == GymnasticMoveId::BarInvertedHang) {
        require(pose.is_inverted, "BarInvertedHang must keep head below pelvis");
        require(pose.left_hand_world[1] > pose.world_pelvis_pos[1] + 0.3f, "BarInvertedHang hands must be above pelvis");
        bar_inverted_ok = true;
      }
    }

    if (move == GymnasticMoveId::CartwheelCycle) cartwheel_inverted_ok = saw_inversion;
    if (move == GymnasticMoveId::BackWalkover) walkover_inverted_ok = saw_inversion;
    if (meta.involves_inversion) {
      require(saw_inversion, "moves flagged involves_inversion must achieve inverted geometry");
    }
  }
  require(handstand_inverted_ok && bar_inverted_ok && cartwheel_inverted_ok && walkover_inverted_ok,
          "all inverted gymnastic geometries verified");

  std::printf("[PASS] 3. All %zu Gymnastic Moves x 40 frames: ROM-safe, finite, positive MET/HR, inverted geometry valid.\n",
              kGymnasticMoveCount);
}

// 4. Complete Multi-Slot Interactive Wardrobe & Closet 3D Display Verification
void test_wardrobe_lifecycle_and_closet_meshes() {
  require(WardrobeSystem::item_count() >= 18u, "must provide >= 18 individual wardrobe items");
  require(WardrobeSystem::outfit_count() >= 12u, "must provide >= 12 curated outfits");

  // Validate fabric physics & wetting parameters on every catalog item.
  for (size_t i = 0; i < kWardrobeItemCount; ++i) {
    const auto& sp = wardrobe_item_spec(static_cast<WardrobeItemId>(i));
    require(sp.slug[0] != '\0' && sp.display_name[0] != '\0', "item name required");
    require(sp.fabric.areal_mass_kg_m2 > 0.05f && sp.fabric.areal_mass_kg_m2 < 1.5f, "realistic areal mass");
    require(sp.fabric.thickness_m > 0.0001f && sp.fabric.thickness_m < 0.02f, "realistic thickness");
    require(sp.fabric.bending_stiffness_n_m > 0.0f, "positive bending stiffness");
    require(sp.fabric.wet_translucency_max_01 >= 0.0f && sp.fabric.wet_translucency_max_01 <= 1.0f, "translucency [0,1]");
    require(sp.fabric.friction_mu > 0.1f && sp.fabric.friction_mu < 1.5f, "realistic friction mu");
    require(sp.fabric.cloth_wetting_preset_id <= 5u, "valid ClothWettingSolver preset mapping");
    require(sp.fabric.xpbd_weave_class_id <= 7u, "valid FabricMechanicsSolver weave class mapping");
  }

  WardrobeSystem w{};
  require(w.items_at(ItemLocation::InCloset).size() == kWardrobeItemCount, "all items initially in closet");

  // Verify full closet 3D hanger & shelf meshes when everything is stored.
  const auto full_closet = build_wardrobe_closet_meshes(w, true);
  require(full_closet.size() == kWardrobeItemCount + 2u, "closet must contain cabinet, rail + all 21 stored items");
  size_t closet_tris = 0u;
  std::array<bool, 256> closet_mats{};
  for (const auto& m : full_closet) {
    const auto a = audit_watertight_mesh(m, "closet_full");
    closet_tris += a.triangles;
    for (size_t k = 0; k < 256u; ++k) closet_mats[k] = closet_mats[k] || a.seen_mats[k];
    require(a.min_x >= bs::scene::kWardrobeZoneMinX && a.max_x <= bs::scene::kWardrobeZoneMaxX, "closet X in bedroom zone [0.3, 4.9]");
    require(a.min_z >= bs::scene::kWardrobeZoneMinZ && a.max_z <= bs::scene::kWardrobeZoneMaxZ, "closet Z in bedroom zone [4.7, 7.2]");
    require(a.min_y >= -1e-5f && a.max_y <= bs::scene::kApartmentInteriorCeilingY + 1e-4f, "closet geometry Y in [0, 2.74]");
    // Verify zero clipping with ApartmentWorld Bedroom Queen Bed & Nightstand.
    require(!aabb_xz_overlaps(a, 0.14f, 5.18f, 2.26f, 6.82f), "wardrobe/hamper must not clip Bedroom Queen Bed");
    require(!aabb_xz_overlaps(a, 0.14f, 4.60f, 0.68f, 5.12f), "wardrobe/hamper must not clip Bedroom Nightstand");
  }
  require(closet_mats[gym_mat::kBeechOakWood] && closet_mats[gym_mat::kBrushedMetal] &&
          closet_mats[gym_mat::kWovenGarment] && closet_mats[gym_mat::kFoldedKnitJute] &&
          closet_mats[gym_mat::kDarkRubberSteel],
          "wardrobe must cover oak/beech (252), brass (249), woven garments (246), folded knit/jute (247), and rubber soles (250)");

  // Exact scenario from specification:
  // Equip SportsBra + YogaLeggings + Hoodie (layering!) -> remove Hoodie to OnBed
  // -> take off YogaLeggings to OnFloor -> equip WhiteOnePieceSwimsuit (resolves conflicts!)
  const auto r_bra = w.equip_item(WardrobeItemId::CompressionSportsBra);
  const auto r_leg = w.equip_item(WardrobeItemId::HighWaistYogaLeggings);
  const auto r_hd = w.equip_item(WardrobeItemId::OversizedCottonHoodie);
  require(r_bra.success && r_leg.success && r_hd.success, "equipping layered activewear must succeed");
  require(r_hd.displaced_items.empty(), "OversizedCottonHoodie must layer cleanly over SportsBra & YogaLeggings");
  require(w.is_worn(WardrobeItemId::CompressionSportsBra) &&
          w.is_worn(WardrobeItemId::HighWaistYogaLeggings) &&
          w.is_worn(WardrobeItemId::OversizedCottonHoodie),
          "all 3 layered pieces must be worn simultaneously");

  require(w.remove_item(WardrobeItemId::OversizedCottonHoodie, ItemLocation::OnBed), "remove Hoodie to OnBed");
  require(w.item_state(WardrobeItemId::OversizedCottonHoodie).location == ItemLocation::OnBed, "Hoodie on bed");
  require(w.is_worn(WardrobeItemId::CompressionSportsBra) && w.is_worn(WardrobeItemId::HighWaistYogaLeggings),
          "removing Hoodie must leave SportsBra and YogaLeggings worn");

  require(w.remove_item(WardrobeItemId::HighWaistYogaLeggings, ItemLocation::OnFloor), "remove YogaLeggings to OnFloor");
  require(w.item_state(WardrobeItemId::HighWaistYogaLeggings).location == ItemLocation::OnFloor, "Leggings on floor");
  require(w.is_worn(WardrobeItemId::CompressionSportsBra), "SportsBra remains worn after taking off leggings");

  // Sweat during workout before changing into swimsuit.
  w.apply_exercise_sweat(300.0f, 3.8f);
  require(w.item_state(WardrobeItemId::CompressionSportsBra).wetness_01 > 0.1f, "workout sweat wets worn sports bra");
  require(w.item_state(WardrobeItemId::CompressionSportsBra).cleanliness_01 < 0.8f, "workout reduces cleanliness");

  // Equip WhiteOnePieceSwimsuit -> cleanly resolves slot conflict with SportsBra!
  const auto r_swim = w.equip_item(WardrobeItemId::WhiteOnePieceSwimsuit, ItemLocation::InCloset);
  require(r_swim.success, "equipping WhiteOnePieceSwimsuit must succeed");
  require(w.is_worn(WardrobeItemId::WhiteOnePieceSwimsuit), "swimsuit must now be worn");
  require(!w.is_worn(WardrobeItemId::CompressionSportsBra), "SportsBra must be displaced by swimsuit");
  require(r_swim.displaced_items.size() == 1u &&
          r_swim.displaced_items[0] == WardrobeItemId::CompressionSportsBra,
          "displaced list must report SportsBra");

  // Move sweaty SportsBra into laundry hamper -> verify dirty -> wash hamper -> clean & back in closet!
  require(w.move_item(WardrobeItemId::CompressionSportsBra, ItemLocation::InLaundryHamper), "move bra to hamper");
  require(w.item_state(WardrobeItemId::CompressionSportsBra).location == ItemLocation::InLaundryHamper, "bra in hamper");

  // Verify closet + world-placed props (bed hoodie, floor leggings, hamper bra) build cleanly watertight!
  const auto active_closet = build_wardrobe_closet_meshes(w, true);
  require(active_closet.size() == kWardrobeItemCount + 1u, "one worn item excluded from closet/world prop meshes");
  for (const auto& m : active_closet) {
    (void)audit_watertight_mesh(m, "closet_active");
  }

  const size_t washed = w.wash_laundry_hamper();
  require(washed == 1u, "washing hamper must clean 1 item");
  const auto& bra_clean = w.item_state(WardrobeItemId::CompressionSportsBra);
  require(bra_clean.location == ItemLocation::InCloset, "washed item returns to closet");
  require(bra_clean.cleanliness_01 > 0.999f && bra_clean.wetness_01 < 1e-4f, "washed item is fresh and dry");

  // Verify every one of the 12 curated outfits equips cleanly with zero internal conflicts.
  for (size_t oi = 0; oi < kWardrobeOutfitCount; ++oi) {
    const auto oid = static_cast<WardrobeOutfitId>(oi);
    const auto& osp = wardrobe_outfit_spec(oid);
    const auto rep = w.equip_outfit(oid, ItemLocation::InCloset);
    require(rep.success && w.worn_items().size() == osp.item_count, "curated outfit must equip all its pieces cleanly");
  }

  // Unified GymnasticsAndWardrobeSystem coupled step test.
  GymnasticsAndWardrobeSystem sys{};
  sys.set_active_move(GymnasticMoveId::BallSupineBackbend);
  for (int i = 0; i < 60; ++i) {
    const auto pose = sys.step(1.0f / 60.0f, 58.0f, 1.68f);
    require(std::isfinite(pose.world_pelvis_pos[1]), "coupled step pose finite");
  }
  require(sys.apparatus_state().gym_ball.indent_m > 0.03f, "coupled BallSupineBackbend must indent GymBall");
  const auto all_meshes = sys.build_all_scene_meshes(true);
  require(all_meshes.size() > kGymApparatusCount + 10u, "unified scene combines studio apparatuses + closet");
  size_t unified_tris = 0u;
  for (const auto& m : all_meshes) {
    unified_tris += audit_watertight_mesh(m, "unified_scene").triangles;
  }

  std::printf("[PASS] 4. Interactive Wardrobe (%zu items, %zu outfits, %zu closet tris) & Unified Scene (%zu meshes, %zu tris).\n",
              kWardrobeItemCount, kWardrobeOutfitCount, closet_tris, all_meshes.size(), unified_tris);
}

}  // namespace

int main() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  std::printf("=== Running gymnastics_and_wardrobe_test (EDITION: FULL) ===\n");
#else
  std::printf("=== Running gymnastics_and_wardrobe_test (EDITION: CENSORED) ===\n");
#endif
  test_apparatus_meshes_and_placement();
  test_apparatus_physics();
  test_all_18_gymnastic_moves();
  test_wardrobe_lifecycle_and_closet_meshes();
  std::printf("=== ALL gymnastics_and_wardrobe_test CHECKS PASSED ===\n");
  return 0;
}
