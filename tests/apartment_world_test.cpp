// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Release-active verification suite for `bs::scene::ApartmentWorld`.
 *
 * Audits:
 *   1. Mesh integrity, watertight closed signed volume, unit outward normals,
 *      edge manifoldness on dynamic liquid solids, and strict 1:1 metric bounds
 *      ([0..10.0] x [0..2.80] x [0..7.5] m = 75 m^2).
 *   2. Walkable 2D collision guard, anti-tunneling sub-stepping, wall sliding,
 *      >= 4.5 m x 4.0 m unobstructed gymnastics studio clearance, door toggling,
 *      and collision-free doorway pathfinding across all 4 rooms.
 *   3. Smart interactive object registry (17 objects including ToothbrushSet &
 *      BidetHandShower), approach clearance, exact ergonomic elevations, and
 *      contextual `[E]` nearest-object selection.
 *   4. Dynamic tilting 300 mL WaterGlass liquid, swirling & tinted ToiletBowlWater,
 *      hinged toilet seat/lid articulation, and NaN/Inf resilience.
 */
#include "scene/apartment_world.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace bs::scene;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] apartment_world_test: %s\n", msg);
    std::exit(1);
  }
}

struct MeshAuditStats {
  size_t vertices = 0u;
  size_t triangles = 0u;
  double signed_volume = 0.0;
  double min_x = 1e9, max_x = -1e9;
  double min_y = 1e9, max_y = -1e9;
  double min_z = 1e9, max_z = -1e9;
  size_t open_boundary_edges = 0u;
  size_t spatial_open_edges = 0u;
};

struct QPos {
  int32_t x, y, z;
  bool operator<(const QPos& o) const noexcept {
    if (x != o.x) return x < o.x;
    if (y != o.y) return y < o.y;
    return z < o.z;
  }
  bool operator==(const QPos& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

QPos quantize_pos(float px, float py, float pz) noexcept {
  return {static_cast<int32_t>(std::llround(static_cast<double>(px) * 100000.0)),
          static_cast<int32_t>(std::llround(static_cast<double>(py) * 100000.0)),
          static_cast<int32_t>(std::llround(static_cast<double>(pz) * 100000.0))};
}

// Audits every vertex, normal, index, envelope bound, winding sign & optional watertightness.
MeshAuditStats audit_mesh(const bs::anatomy::ProceduralBoneMesh& m, bool check_watertight_edges) {
  require(!m.name.empty(), "mesh part must have non-empty name");
  require(!m.positions.empty() && (m.positions.size() % 3u == 0u), "positions must be non-empty 3-tuples");
  require(m.normals.size() == m.positions.size(), "normals size must match positions");
  require(!m.indices.empty() && (m.indices.size() % 3u == 0u), "indices must be non-empty 3-tuples");

  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  require(m.vertex_material.size() == nv, "vertex_material must match vertex count");
  require(m.vertex_ao.size() == nv, "vertex_ao must match vertex count");
  require(m.vertex_uv.size() == nv * 2u, "vertex_uv must match 2 * vertex count");

  MeshAuditStats st{};
  st.vertices = nv;
  st.triangles = nt;

  for (size_t i = 0u; i < nv; ++i) {
    const float px = m.positions[i * 3u];
    const float py = m.positions[i * 3u + 1u];
    const float pz = m.positions[i * 3u + 2u];
    require(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz), "non-finite vertex position");
    require(px >= -1e-4f && px <= kTwinApartmentMaxX + 1e-4f, "vertex X out of [0..17.2] twin envelope");
    require(py >= -1e-4f && py <= kApartmentCeilingY + 1e-4f, "vertex Y out of [0..2.80] envelope");
    require(pz >= -1e-4f && pz <= kApartmentDepthZ + 1e-4f, "vertex Z out of [0..7.5] envelope");

    st.min_x = std::min<double>(st.min_x, px);
    st.max_x = std::max<double>(st.max_x, px);
    st.min_y = std::min<double>(st.min_y, py);
    st.max_y = std::max<double>(st.max_y, py);
    st.min_z = std::min<double>(st.min_z, pz);
    st.max_z = std::max<double>(st.max_z, pz);

    const float nx = m.normals[i * 3u];
    const float ny = m.normals[i * 3u + 1u];
    const float nz = m.normals[i * 3u + 2u];
    require(std::isfinite(nx) && std::isfinite(ny) && std::isfinite(nz), "non-finite vertex normal");
    const float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    require(std::fabs(nlen - 1.0f) < 2e-3f, "vertex normal must be unit-length");

    require(std::isfinite(m.vertex_uv[i * 2u]) && std::isfinite(m.vertex_uv[i * 2u + 1u]), "non-finite UV");
  }

  std::map<std::pair<uint32_t, uint32_t>, int> edge_balance;
  std::map<std::pair<QPos, QPos>, int> spatial_edge_balance;
  double aligned_area = 0.0;
  double total_area = 0.0;

  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t ia = m.indices[t * 3u];
    const uint32_t ib = m.indices[t * 3u + 1u];
    const uint32_t ic = m.indices[t * 3u + 2u];
    require(ia < nv && ib < nv && ic < nv, "triangle index out of range");
    require(ia != ib && ib != ic && ia != ic, "degenerate repeated triangle index");

    const double ax = m.positions[ia * 3u], ay = m.positions[ia * 3u + 1u], az = m.positions[ia * 3u + 2u];
    const double bx = m.positions[ib * 3u], by = m.positions[ib * 3u + 1u], bz = m.positions[ib * 3u + 2u];
    const double cx = m.positions[ic * 3u], cy = m.positions[ic * 3u + 1u], cz = m.positions[ic * 3u + 2u];

    const double e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const double e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const double crx = e1y * e2z - e1z * e2y;
    const double cry = e1z * e2x - e1x * e2z;
    const double crz = e1x * e2y - e1y * e2x;
    const double area2 = std::sqrt(crx * crx + cry * cry + crz * crz);
    require(std::isfinite(area2) && area2 > 1e-11, "degenerate zero-area triangle");

    // Signed volume contribution of outward-wound closed solid
    const double det = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    st.signed_volume += det / 6.0;

    // Check face normal aligns with averaged vertex normals
    const double avg_nx = (m.normals[ia * 3u] + m.normals[ib * 3u] + m.normals[ic * 3u]) / 3.0;
    const double avg_ny = (m.normals[ia * 3u + 1u] + m.normals[ib * 3u + 1u] + m.normals[ic * 3u + 1u]) / 3.0;
    const double avg_nz = (m.normals[ia * 3u + 2u] + m.normals[ib * 3u + 2u] + m.normals[ic * 3u + 2u]) / 3.0;
    const double dot_fn = (crx * avg_nx + cry * avg_ny + crz * avg_nz) / area2;
    total_area += 0.5 * area2;
    if (dot_fn > 0.25) aligned_area += 0.5 * area2;

    if (check_watertight_edges) {
      const uint32_t tri_e[3][2] = {{ia, ib}, {ib, ic}, {ic, ia}};
      for (int e = 0; e < 3; ++e) {
        const uint32_t u = tri_e[e][0], v = tri_e[e][1];
        if (u < v) {
          edge_balance[{u, v}] += 1;
        } else {
          edge_balance[{v, u}] -= 1;
        }
      }
    }
    const QPos qp[3] = {
        quantize_pos(m.positions[ia * 3u], m.positions[ia * 3u + 1u], m.positions[ia * 3u + 2u]),
        quantize_pos(m.positions[ib * 3u], m.positions[ib * 3u + 1u], m.positions[ib * 3u + 2u]),
        quantize_pos(m.positions[ic * 3u], m.positions[ic * 3u + 1u], m.positions[ic * 3u + 2u]),
    };
    for (int e = 0; e < 3; ++e) {
      const QPos& u = qp[e];
      const QPos& v = qp[(e + 1) % 3];
      if (u == v) continue;
      if (u < v) {
        spatial_edge_balance[{u, v}] += 1;
      } else {
        spatial_edge_balance[{v, u}] -= 1;
      }
    }
  }

  require(st.signed_volume > 0.0, "outward-wound closed mesh must have strictly positive signed volume");
  require(aligned_area > 0.95 * total_area, "face winding must agree with outward vertex normals");

  for (const auto& [edge, bal] : spatial_edge_balance) {
    (void)edge;
    if (bal != 0) ++st.spatial_open_edges;
  }
  require(st.spatial_open_edges == 0u, "every apartment mesh group must be geometrically watertight (zero open edges)");

  if (check_watertight_edges) {
    for (const auto& [edge, bal] : edge_balance) {
      (void)edge;
      if (bal != 0) ++st.open_boundary_edges;
    }
    require(st.open_boundary_edges == 0u, "watertight fluid mesh must have zero unbalanced boundary edges");
  }
  return st;
}

void test_mesh_integrity_and_scale(const ApartmentWorld& world) {
  require(world.meshes.size() == kApartmentMeshGroupCount, "must export exactly 8 logical mesh groups");
  require(world.materials.size() == kApartmentMeshGroupCount, "materials must pair 1:1 with meshes");

  const std::array<const char*, kApartmentMeshGroupCount> expected_names{{
      "Apt_FloorAndWalls",
      "Apt_LivingFurniture",
      "Apt_KitchenAndGlass",
      "Apt_Bedroom",
      "Apt_BathroomToilet",
      "Apt_BathroomShowerVanity",
      "Apt_DynamicWaterGlassFluid",
      "Apt_DynamicToiletBowlWater",
  }};

  size_t total_verts = 0u;
  size_t total_tris = 0u;
  for (size_t i = 0u; i < kApartmentMeshGroupCount; ++i) {
    require(world.meshes[i].name == expected_names[i], "unexpected logical mesh group name");
    require(world.materials[i].part_name == expected_names[i], "material part_name mismatch");
    for (float c : world.materials[i].base_color_linear) {
      require(std::isfinite(c) && c >= 0.0f && c <= 1.0f, "material base_color_linear out of [0..1]");
    }
    const bool check_edges =
        (i == kMeshIdxDynamicWaterGlassFluid || i == kMeshIdxDynamicToiletBowlWater);
    const MeshAuditStats st = audit_mesh(world.meshes[i], check_edges);
    std::printf("  [group %zu] %-28s verts=%5zu tris=%5zu vol=%.4f m^3 open_edges=%zu\n",
                i, world.meshes[i].name.c_str(), st.vertices, st.triangles,
                st.signed_volume, st.spatial_open_edges);
    total_verts += st.vertices;
    total_tris += st.triangles;
  }

  // Verify 1:1 architectural shell spans the merged 17.2 m x 7.5 m x 2.80 m Baunatal twin envelope
  const MeshAuditStats shell = audit_mesh(world.meshes[kMeshIdxFloorAndWalls], false);
  require(shell.min_x <= 0.01 && shell.max_x >= kTwinApartmentMaxX - 0.01, "merged twin apartment X span must be 17.2 m");
  require(shell.min_y <= 0.01 && shell.max_y >= 2.79, "apartment Y span must be 2.80 m");
  require(shell.min_z <= 0.01 && shell.max_z >= 7.49, "apartment Z span must be 7.5 m");
  require(kApartmentDoorWidthM >= 0.90f && kApartmentDoorHeightM >= 2.10f, "doorways must be >= 0.90 x 2.10 m");
  require(std::fabs(kKitchenCounterDepthM - 0.62f) < 1e-4f, "kitchen counter depth must be 0.62 m");
  require(std::fabs(kShowerWidthX - 1.10f) < 1e-4f && std::fabs(kShowerDepthZ - 1.00f) < 1e-4f,
          "shower enclosure must be 1.10 m x 1.00 m");

  std::printf("[PASS] Test 1: Mesh Integrity & 1:1 Scale (8 groups, %zu verts, %zu tris, 10.0x7.5x2.80 m)\n",
              total_verts, total_tris);
}

void verify_path_collision_free(
    const ApartmentWorld& world,
    const std::vector<std::array<float, 2>>& path,
    const std::array<float, 2>& expected_goal,
    const char* label) {
  require(path.size() >= 2u, label);
  for (size_t i = 0u; i < path.size(); ++i) {
    require(is_walkable_point_2d(world.obstacles, path[i][0], path[i][1]),
            "path waypoint must be collision-free");
    require(classify_room_at(path[i][0], path[i][1]) != ApartmentRoomId::Outside,
            "path waypoint must lie inside a valid room");
    if (i + 1u < path.size()) {
      const float dx = path[i + 1u][0] - path[i][0];
      const float dz = path[i + 1u][1] - path[i][1];
      const int seg_steps = std::max(2, static_cast<int>(std::ceil(std::hypot(dx, dz) / 0.05f)));
      for (int s = 0; s <= seg_steps; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(seg_steps);
        const float x = path[i][0] + dx * t;
        const float z = path[i][1] + dz * t;
        require(is_walkable_point_2d(world.obstacles, x, z), "interpolated path segment clipped obstacle");
        require(classify_room_at(x, z) != ApartmentRoomId::Outside, "path segment left apartment");
      }
    }
  }
  const float err = std::hypot(path.back()[0] - expected_goal[0], path.back()[1] - expected_goal[1]);
  require(err < 0.12f, "path must terminate at target goal");
}

void test_walkability_collision_and_pathfinding(ApartmentWorld& world) {
  // Room classification checks
  require(classify_room_at(4.35f, 2.25f) == ApartmentRoomId::LivingStudio, "YogaMat must be in LivingStudio");
  require(classify_room_at(8.50f, 1.80f) == ApartmentRoomId::Kitchenette, "Kitchen center must be Kitchenette");
  require(classify_room_at(3.00f, 6.00f) == ApartmentRoomId::Bedroom, "Bedroom center must be Bedroom");
  require(classify_room_at(7.20f, 6.00f) == ApartmentRoomId::Bathroom, "Bathroom center must be Bathroom");
  require(classify_room_at(-0.5f, 2.0f) == ApartmentRoomId::Outside, "negative X must be Outside");
  require(classify_room_at(10.5f, 2.0f) == ApartmentRoomId::TwinStudyArchive, "Twin North Wing must be TwinStudyArchive");
  require(classify_room_at(14.0f, 6.0f) == ApartmentRoomId::TwinGuestPantry, "Twin South Wing must be TwinGuestPantry");
  require(classify_room_at(11.2f, 6.0f) == ApartmentRoomId::Outside, "Open-sky Lichthof courtyard must be Outside");
  require(classify_room_at(17.5f, 2.0f) == ApartmentRoomId::Outside, "X > 17.2 must be Outside");
  require(classify_room_at(5.0f, 7.9f) == ApartmentRoomId::Outside, "Z > 7.5 must be Outside");

  // Exterior wall containment (even with huge single-frame velocity / teleport attempts)
  const float r = kApartmentDefaultCharRadiusM;
  const auto hit_e = world.resolve_walk_collision({8.50f, 2.00f}, {15.0f, 2.00f}, r);
  require(hit_e.collided && hit_e.resolved_xz[0] <= 9.22f - r + 1e-3f,
          "must not pass through east counter or exterior wall");
  const auto hit_w = world.resolve_walk_collision({1.35f, 2.15f}, {-5.0f, 2.15f}, r);
  require(hit_w.collided && hit_w.resolved_xz[0] >= 1.04f + r - 1e-3f,
          "must not pass through sofa or west exterior wall");
  const auto hit_n = world.resolve_walk_collision({8.15f, 1.40f}, {8.15f, -3.0f}, r);
  require(hit_n.collided && hit_n.resolved_xz[1] >= 0.78f + r - 1e-3f,
          "must not pass through solid north kitchen counter");
  const auto hit_s = world.resolve_walk_collision({6.80f, 6.00f}, {6.80f, 10.0f}, r);
  require(hit_s.collided && hit_s.resolved_xz[1] <= 6.56f - r + 1e-3f,
          "must not pass through toilet or south exterior wall");

  // Smooth tangential sliding along north kitchen counter
  const auto slide = world.resolve_walk_collision({8.15f, 1.10f}, {8.85f, 0.30f}, r);
  require(slide.collided, "diagonal move into counter must collide");
  require(slide.resolved_xz[0] > 8.45f, "sliding collision must preserve tangential X motion");
  require(slide.resolved_xz[1] >= 0.78f + r - 1e-3f, "sliding collision must keep Z outside counter");

  // Verify spacious >= 4.5 m x 4.0 m unobstructed gymnastics studio floor
  // Floor span x in [2.06..6.62] (4.56 m) x z in [0.14..4.44] (4.30 m)
  for (float gx = 2.34f; gx <= 6.34f; gx += 0.25f) {
    for (float gz = 0.42f; gz <= 4.16f; gz += 0.25f) {
      require(is_walkable_point_2d(world.obstacles, gx, gz, r),
              "4.5 m x 4.0 m gymnastics clear zone must be 100% obstacle-free");
    }
  }

  // Multi-room doorway pathfinding audit: Living -> Kitchen -> Bedroom -> Bathroom Toilet -> Shower
  const auto* yoga = world.find_smart_object(SmartObjectKind::YogaMat);
  const auto* glass = world.find_smart_object(SmartObjectKind::WaterGlass);
  const auto* bed = world.find_smart_object(SmartObjectKind::Bed);
  const auto* toilet = world.find_smart_object(SmartObjectKind::Toilet);
  const auto* shower = world.find_smart_object(SmartObjectKind::Shower);
  require(yoga && glass && bed && toilet && shower, "core room smart objects must exist");

  const std::array<float, 2> p_living{yoga->approach_pos[0], yoga->approach_pos[2]};
  const std::array<float, 2> p_kitchen{glass->approach_pos[0], glass->approach_pos[2]};
  const std::array<float, 2> p_bedroom{bed->approach_pos[0], bed->approach_pos[2]};
  const std::array<float, 2> p_toilet{toilet->approach_pos[0], toilet->approach_pos[2]};
  const std::array<float, 2> p_shower{shower->approach_pos[0], shower->approach_pos[2]};

  const auto path_lk = world.plan_walk_path(p_living, p_kitchen);
  verify_path_collision_free(world, path_lk, p_kitchen, "Living -> Kitchen path failed");

  const auto path_kb = world.plan_walk_path(p_kitchen, p_bedroom);
  verify_path_collision_free(world, path_kb, p_bedroom, "Kitchen -> Bedroom path failed");

  const auto path_bt = world.plan_walk_path(p_bedroom, p_toilet);
  verify_path_collision_free(world, path_bt, p_toilet, "Bedroom -> Bathroom Toilet path failed");

  const auto path_lt = world.plan_walk_path(p_living, p_toilet);
  verify_path_collision_free(world, path_lt, p_toilet, "Living -> Bathroom Toilet path failed");

  const auto path_ts = world.plan_walk_path(p_toilet, p_shower);
  verify_path_collision_free(world, path_ts, p_shower, "Bathroom Toilet -> Walk-In Shower path failed");

  // Verify closing BathroomDoor seals Bathroom; reopening restores full navigation
  world.update_bathroom_door(0.0f);
  const auto blocked_path = world.plan_walk_path(p_living, p_toilet);
  require(blocked_path.empty(), "closed bathroom door must block room-to-room path into bathroom");
  world.update_bathroom_door(1.0f);
  const auto reopened_path = world.plan_walk_path(p_living, p_toilet);
  verify_path_collision_free(world, reopened_path, p_toilet, "reopened bathroom door must restore path");

  // Verify clean walkable transit through the East party-wall Wanddurchbruch (x = 10.0, z = 3.60)
  // into the adjoining Baunatal Twin Wing (Study/Archive & South Guest/Pantry Suite)
  require(is_walkable_point_2d(world.obstacles, 10.0f, 3.60f, r),
          "Wanddurchbruch archway center (10.0, 3.6) must be unobstructed");
  const auto thru_arch = world.resolve_walk_collision({9.60f, 3.60f}, {11.40f, 3.60f}, r);
  require(!thru_arch.collided && thru_arch.resolved_xz[0] >= 11.35f &&
              thru_arch.room == ApartmentRoomId::TwinStudyArchive,
          "must walk cleanly through x = 10.0, z = 3.6 Wanddurchbruch into TwinStudyArchive");
  const auto hit_lichthof = world.resolve_walk_collision({11.40f, 3.60f}, {11.40f, 5.80f}, r);
  require(hit_lichthof.collided && hit_lichthof.resolved_xz[1] <= 4.44f - r + 1e-3f,
          "must not walk south into the open-sky Lichthof courtyard");
  const std::array<float, 2> p_twin_study{13.65f, 2.60f};
  const std::array<float, 2> p_twin_south{14.80f, 5.80f};
  const auto path_twin_n = world.plan_walk_path(p_living, p_twin_study);
  verify_path_collision_free(world, path_twin_n, p_twin_study, "Living -> TwinStudyArchive path failed");
  const auto path_twin_s = world.plan_walk_path(p_twin_study, p_twin_south);
  verify_path_collision_free(world, path_twin_s, p_twin_south, "TwinStudyArchive -> TwinGuestPantry path failed");

  std::printf("[PASS] Test 2: Walkability, Sliding Collision & 6-Room Twin Pathfinding (paths: %zu, %zu, %zu, %zu, %zu, %zu, %zu wps)\n",
              path_lk.size(), path_kb.size(), path_bt.size(), path_lt.size(), path_ts.size(),
              path_twin_n.size(), path_twin_s.size());
}

void test_smart_objects_and_selection(const ApartmentWorld& world) {
  require(world.smart_objects.size() >= 17u, "must register all 17 smart objects incl. ToothbrushSet & BidetHandShower");

  std::set<uint8_t> seen_kinds;
  for (const auto& obj : world.smart_objects) {
    require(!obj.id.empty() && !obj.display_name.empty(), "smart object must have id and display_name");
    require(!obj.supported_action_slugs.empty(), "smart object must list supported_action_slugs");
    require(seen_kinds.insert(static_cast<uint8_t>(obj.kind)).second, "duplicate SmartObjectKind registered");
    require(std::fabs(obj.approach_pos[1]) < 1e-4f, "approach_pos must rest on floor y = 0.0");
    require(is_walkable_point_2d(world.obstacles, obj.approach_pos[0], obj.approach_pos[2]),
            "every smart object approach_pos must be strictly collision-free");
    require(classify_room_at(obj.approach_pos[0], obj.approach_pos[2]) != ApartmentRoomId::Outside,
            "every smart object approach_pos must be inside apartment");

    // Verify contextual `[E]` selector selects this exact object from its own approach point & heading
    const SmartObjectQueryHit hit = world.find_nearest_smart_object(
        obj.approach_pos, obj.interaction_yaw_rad, 1.80f);
    require(hit.object != nullptr && hit.object->kind == obj.kind,
            "find_nearest_smart_object must select target object from its approach_pos");
  }

  // Ergonomic real-world 1:1 height audits
  const auto* toilet = world.find_smart_object(SmartObjectKind::Toilet);
  const auto* bed = world.find_smart_object(SmartObjectKind::Bed);
  const auto* glass = world.find_smart_object(SmartObjectKind::WaterGlass);
  const auto* sink = world.find_smart_object(SmartObjectKind::BathroomSink);
  const auto* brush = world.find_smart_object(SmartObjectKind::ToothbrushSet);
  const auto* bidet = world.find_smart_object(SmartObjectKind::BidetHandShower);
  const auto* shower = world.find_smart_object(SmartObjectKind::Shower);
  require(toilet && bed && glass && sink && brush && bidet && shower, "key smart objects missing");

  require(toilet->seat_or_surface_y >= 0.40f && toilet->seat_or_surface_y <= 0.45f,
          "toilet seat height must lie in [0.40, 0.45] m");
  require(bed->seat_or_surface_y >= 0.45f && bed->seat_or_surface_y <= 0.60f,
          "bed mattress height must lie in [0.45, 0.60] m");
  require(std::fabs(glass->seat_or_surface_y - 0.90f) < 1e-3f, "WaterGlass must sit on 0.90 m counter");
  require(std::fabs(sink->seat_or_surface_y - 0.86f) < 1e-3f, "BathroomSink must sit at 0.86 m");
  require(std::fabs(brush->seat_or_surface_y - 0.86f) < 1e-3f, "ToothbrushSet must sit on 0.86 m vanity");
  require(std::fabs(bidet->seat_or_surface_y - 0.65f) < 1e-3f, "BidetHandShower must be mounted at 0.65 m");
  require(std::fabs(shower->world_pos[1] - 2.15f) < 1e-3f, "Shower rain head must be at 2.15 m");

  // Explicit contextual checks: standing in front of Toilet and at kitchen counter for WaterGlass
  const auto hit_toilet = world.find_nearest_smart_object(toilet->approach_pos, toilet->interaction_yaw_rad, 1.50f);
  require(hit_toilet.object != nullptr && hit_toilet.object->kind == SmartObjectKind::Toilet,
          "standing in front of toilet must select Toilet");
  const auto hit_glass = world.find_nearest_smart_object(glass->approach_pos, glass->interaction_yaw_rad, 1.50f);
  require(hit_glass.object != nullptr && hit_glass.object->kind == SmartObjectKind::WaterGlass,
          "standing at kitchen counter must select WaterGlass");

  std::printf("[PASS] Test 3: Smart Object Registry & Contextual `[E]` Selection (%zu objects, all verified)\n",
              world.smart_objects.size());
}

void test_dynamic_fluid_props_and_articulation(ApartmentWorld& world) {
  // 1. Dynamic WaterGlass tilt, fill & hand-carry updates
  const MeshAuditStats glass_upright = audit_mesh(world.meshes[kMeshIdxDynamicWaterGlassFluid], true);
  WaterGlassPose carried_pose{};
  carried_pose.world_pos = {4.35f, 1.32f, 2.25f};
  carried_pose.yaw_rad = 0.65f;
  carried_pose.tilt_rad = 0.72f;
  world.update_water_glass_mesh(carried_pose, 0.55f, 0.72f);

  const MeshAuditStats glass_tilted = audit_mesh(world.meshes[kMeshIdxDynamicWaterGlassFluid], true);
  const MeshAuditStats kitchen_updated = audit_mesh(world.meshes[kMeshIdxKitchenAndGlass], false);
  (void)kitchen_updated;
  require(glass_tilted.min_x >= 4.20 && glass_tilted.max_x <= 4.55,
          "tilted water glass liquid must follow carried world pose");
  require(glass_tilted.signed_volume < glass_upright.signed_volume,
          "lower fill_01 (0.55 vs 0.72) must reduce watertight liquid volume");

  // Extreme tilt and low fill still produce valid watertight meshes
  update_water_glass_mesh(world, carried_pose, 0.05f, 1.15f);
  (void)audit_mesh(world.meshes[kMeshIdxDynamicWaterGlassFluid], true);

  // 2. Dynamic ToiletBowlWater fill, turbidity tinting & flush swirl updates
  const float y_initial = world.state.toilet.bowl_water_y;
  const std::vector<float> pos_before = world.meshes[kMeshIdxDynamicToiletBowlWater].positions;
  const std::array<float, 3> amber_tint{0.92f, 0.80f, 0.24f};
  world.update_toilet_water_mesh(0.82f, amber_tint, 2.40f);

  const MeshAuditStats bowl_swirl = audit_mesh(world.meshes[kMeshIdxDynamicToiletBowlWater], true);
  require(world.state.toilet.bowl_water_y > y_initial + 0.03f,
          "increasing toilet bowl fill_01 must raise bowl_water_y");
  require(bowl_swirl.min_y >= kToiletBowlTrapY && bowl_swirl.max_y < kToiletRimHeightM,
          "toilet bowl water must remain strictly inside concave ceramic bowl cavity");
  require(std::fabs(world.materials[kMeshIdxDynamicToiletBowlWater].base_color_linear[0] - 0.92f) < 1e-3f,
          "toilet bowl water material must reflect updated turbidity RGB");

  // Advance swirl phase and verify active surface ripple deformation
  const std::vector<float> pos_phase_a = world.meshes[kMeshIdxDynamicToiletBowlWater].positions;
  update_toilet_water_mesh(world, 0.82f, amber_tint, 4.10f);
  (void)audit_mesh(world.meshes[kMeshIdxDynamicToiletBowlWater], true);
  const std::vector<float> pos_phase_b = world.meshes[kMeshIdxDynamicToiletBowlWater].positions;
  require(pos_phase_a.size() == pos_phase_b.size() && pos_before.size() == pos_phase_a.size(),
          "toilet bowl water topology should stay consistent across swirl frames");
  double max_dy = 0.0;
  for (size_t i = 1u; i < pos_phase_a.size(); i += 3u) {
    max_dy = std::max<double>(max_dy, std::fabs(pos_phase_b[i] - pos_phase_a[i]));
  }
  require(max_dy > 5e-4, "advancing swirl_phase must visibly deform bowl water ripples");

  // 3. Hinged toilet seat & lid articulation
  world.update_toilet_seat_and_lid(0.0f, 0.0f);
  const MeshAuditStats closed_lid = audit_mesh(world.meshes[kMeshIdxBathroomToilet], false);
  world.update_toilet_seat_and_lid(1.0f, 1.0f);
  const MeshAuditStats open_both = audit_mesh(world.meshes[kMeshIdxBathroomToilet], false);
  require(closed_lid.triangles == open_both.triangles && open_both.max_y >= closed_lid.max_y,
          "raising hinged toilet seat & lid must produce valid outward-wound mesh");

  // 4. NaN/Inf resilience checks across dynamic & query APIs
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float inf_v = std::numeric_limits<float>::infinity();
  WaterGlassPose bad_pose{{nan_v, inf_v, -inf_v}, nan_v, inf_v};
  world.update_water_glass_mesh(bad_pose, nan_v, inf_v);
  (void)audit_mesh(world.meshes[kMeshIdxDynamicWaterGlassFluid], true);
  world.update_toilet_water_mesh(nan_v, {nan_v, inf_v, -1.0f}, nan_v);
  (void)audit_mesh(world.meshes[kMeshIdxDynamicToiletBowlWater], true);
  const auto bad_col = world.resolve_walk_collision({nan_v, 2.0f}, {inf_v, nan_v});
  require(std::isfinite(bad_col.resolved_xz[0]) && std::isfinite(bad_col.resolved_xz[1]),
          "collision resolver must sanitize NaN/Inf inputs");
  const auto bad_hit = world.find_nearest_smart_object({nan_v, 0.0f, 2.0f}, nan_v);
  require(bad_hit.object == nullptr, "smart object lookup must ignore NaN character positions");

  std::printf("[PASS] Test 4: Dynamic Fluid Props, Toilet Articulation & NaN Resilience (swirl max_dy=%.4f m)\n",
              max_dy);
}

void test_photorealistic_materials_and_layout_fixes(const ApartmentWorld& world) {
  std::map<uint8_t, size_t> mat_counts;
  size_t living_leaf_verts = 0u;
  size_t living_mirror_verts = 0u;
  size_t bath_mirror_verts = 0u;
  double shower_glass_min_x = 1e9, shower_glass_max_x = -1e9;
  size_t shower_glass_verts = 0u;

  for (size_t g = 0u; g < world.meshes.size(); ++g) {
    const auto& m = world.meshes[g];
    const size_t nv = m.vertex_material.size();
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t mid = m.vertex_material[i];
      ++mat_counts[mid];
      // Ensure zero legacy speckled dark-blind glass or legacy sphere-plant foliage remain
      require(mid != apartment_mat::kReflectiveGlass, "legacy speckled dark-blind material 223 must not be used");
      require(mid != apartment_mat::kPlantFoliage, "legacy sphere-foliage material 225 must not be used");

      const float px = m.positions[i * 3u];
      const float py = m.positions[i * 3u + 1u];
      const float pz = m.positions[i * 3u + 2u];
      if (g == kMeshIdxLivingFurniture) {
        if (mid == apartment_mat::kBotanicalLeaf && px < 1.15f && pz > 3.50f) ++living_leaf_verts;
        if (mid == apartment_mat::kSilveredMirror) ++living_mirror_verts;
        // Verify duplicate pink gym ball at (1.55, 0.325, 0.52) is completely removed
        const float dx = px - 1.55f, dy = py - 0.325f, dz = pz - 0.52f;
        require(dx * dx + dy * dy + dz * dz > 0.34f * 0.34f,
                "duplicate gym ball must be removed from apartment_world");
      }
      if (g == kMeshIdxBathroomShowerVanity) {
        if (mid == apartment_mat::kSilveredMirror) ++bath_mirror_verts;
        if (mid == apartment_mat::kClearArchGlass && px > 8.70f && px < 8.82f && py > 0.20f) {
          shower_glass_min_x = std::min<double>(shower_glass_min_x, px);
          shower_glass_max_x = std::max<double>(shower_glass_max_x, px);
          ++shower_glass_verts;
        }
      }
    }
  }

  // Verify ALL 15 photorealistic Scandinavian interior material IDs (240..254) are actively populated
  for (uint8_t mid = apartment_mat::kOakParquetFloor; mid <= apartment_mat::kPebbledGymVinyl; ++mid) {
    require(mat_counts[mid] > 0u, "every photorealistic Scandinavian material ID (240..254) must be populated");
  }
  require(living_leaf_verts >= 200u, "living room potted plant must use sculpted multi-leaf botanical geometry");
  require(living_mirror_verts >= 8u, "full-length studio wall mirror must use kSilveredMirror (245)");
  require(bath_mirror_verts >= 16u, "backlit bathroom vanity mirror must use kSilveredMirror (245)");
  require(shower_glass_verts >= 8u && (shower_glass_max_x - shower_glass_min_x) <= 0.012,
          "frameless shower glass must be clean thin single-sheet kClearArchGlass (~8 mm)");

  // Verify duplicate gym ball obstacle removed & properly oriented Living_MediaConsole registered
  bool found_gym_ball_obs = false;
  bool found_media_console_obs = false;
  for (const auto& o : world.obstacles) {
    if (o.name == "Living_GymBall") found_gym_ball_obs = true;
    if (o.name == "Living_MediaConsole") {
      found_media_console_obs = true;
      require(o.min_x >= 6.58f, "media console must stay strictly outside 4.5x4.0 m gymnastics clear zone");
      require(o.min_z <= 2.15f && o.max_z >= 2.15f, "media console must align with living sofa center z = 2.15");
      require(o.max_z < 3.50f, "media console must not block or intrude on bathroom doorway");
    }
  }
  require(!found_gym_ball_obs, "Living_GymBall obstacle must be removed from apartment_world");
  require(found_media_console_obs, "Living_MediaConsole obstacle must be present");

  std::printf("[PASS] Test 5: Photorealistic Materials (240..254 all active), Sculpted Plant (%zu leaf verts), "
              "8mm Shower Glass (%.1f mm) & Layout Fixes\n",
              living_leaf_verts, (shower_glass_max_x - shower_glass_min_x) * 1000.0);
}

}  // namespace

int main() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const char* edition_label = "FULL";
#else
  const char* edition_label = "CENSORED";
#endif
  std::printf("=== apartment_world_test (%s edition) ===\n", edition_label);

  ApartmentWorld world = build_apartment_world();
  test_mesh_integrity_and_scale(world);
  test_walkability_collision_and_pathfinding(world);
  test_smart_objects_and_selection(world);
  test_dynamic_fluid_props_and_articulation(world);
  test_photorealistic_materials_and_layout_fixes(world);

  std::printf("=== ALL apartment_world_test CHECKS PASSED (%s) ===\n", edition_label);
  return 0;
}
