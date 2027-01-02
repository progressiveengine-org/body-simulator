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
MeshAuditStats audit_mesh(
    const bs::anatomy::ProceduralBoneMesh& m,
    bool check_watertight_edges,
    bool allow_architectural_extension = false) {
  require(!m.name.empty(), "mesh part must have non-empty name");
  require(!m.positions.empty() && (m.positions.size() % 3u == 0u), "positions must be non-empty 3-tuples");
  require(m.normals.size() == m.positions.size(), "normals size must match positions");
  require(!m.indices.empty() && (m.indices.size() % 3u == 0u), "indices must be non-empty 3-tuples");

  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  require(m.vertex_material.size() == nv, "vertex_material must match vertex count");
  require(m.vertex_ao.size() == nv, "vertex_ao must match vertex count");
  require(m.vertex_uv.size() == nv * 2u, "vertex_uv must match 2 * vertex count");

  const float min_x_lim = allow_architectural_extension ? -6.0f : -1e-4f;
  const float max_x_lim = allow_architectural_extension ? (kTwinApartmentMaxX + 6.0f) : (kTwinApartmentMaxX + 1e-4f);
  const float min_y_lim = allow_architectural_extension ? -4.5f : -1e-4f;
  const float max_y_lim = allow_architectural_extension ? (kApartmentCeilingY + 4.5f) : (kApartmentCeilingY + 1e-4f);
  const float min_z_lim = allow_architectural_extension ? -8.0f : -1e-4f;
  const float max_z_lim = allow_architectural_extension ? (kApartmentDepthZ + 6.0f) : (kApartmentDepthZ + 1e-4f);

  MeshAuditStats st{};
  st.vertices = nv;
  st.triangles = nt;

  for (size_t i = 0u; i < nv; ++i) {
    const float px = m.positions[i * 3u];
    const float py = m.positions[i * 3u + 1u];
    const float pz = m.positions[i * 3u + 2u];
    require(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz), "non-finite vertex position");
    require(px >= min_x_lim && px <= max_x_lim, "vertex X out of twin apartment envelope");
    require(py >= min_y_lim && py <= max_y_lim, "vertex Y out of apartment vertical envelope");
    require(pz >= min_z_lim && pz <= max_z_lim, "vertex Z out of apartment depth envelope");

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
  const std::array<const char*, 8> core_names{{
      "Apt_FloorAndWalls",
      "Apt_LivingFurniture",
      "Apt_KitchenAndGlass",
      "Apt_Bedroom",
      "Apt_BathroomToilet",
      "Apt_BathroomShowerVanity",
      "Apt_DynamicWaterGlassFluid",
      "Apt_DynamicToiletBowlWater",
  }};
  require(world.meshes.size() == kApartmentMeshGroupCount && world.meshes.size() >= core_names.size(),
          "must export all canonical logical mesh groups");
  require(world.materials.size() == world.meshes.size(), "materials must pair 1:1 with meshes");

  size_t total_verts = 0u;
  size_t total_tris = 0u;
  for (size_t i = 0u; i < world.meshes.size(); ++i) {
    if (i < core_names.size()) {
      require(world.meshes[i].name == core_names[i], "unexpected logical mesh group name");
      require(world.materials[i].part_name == core_names[i], "material part_name mismatch");
    } else {
      require(!world.meshes[i].name.empty() && world.materials[i].part_name == world.meshes[i].name,
              "extended architectural mesh group must pair cleanly with material");
    }
    for (float c : world.materials[i].base_color_linear) {
      require(std::isfinite(c) && c >= 0.0f && c <= 1.0f, "material base_color_linear out of [0..1]");
    }
    const bool check_edges =
        (i == kMeshIdxDynamicWaterGlassFluid || i == kMeshIdxDynamicToiletBowlWater);
    const bool allow_ext = (i == kMeshIdxFloorAndWalls || i >= core_names.size());
    const MeshAuditStats st = audit_mesh(world.meshes[i], check_edges, allow_ext);
    std::printf("  [group %zu] %-28s verts=%5zu tris=%5zu vol=%.4f m^3 open_edges=%zu\n",
                i, world.meshes[i].name.c_str(), st.vertices, st.triangles,
                st.signed_volume, st.spatial_open_edges);
    total_verts += st.vertices;
    total_tris += st.triangles;
  }

  // Verify 1:1 architectural shell spans the merged 17.2 m x 7.5 m x 2.80 m Baunatal twin envelope
  const MeshAuditStats shell = audit_mesh(world.meshes[kMeshIdxFloorAndWalls], false, true);
  require(shell.min_x <= 0.01 && shell.max_x >= kTwinApartmentMaxX - 0.01, "merged twin apartment X span must be >= 17.2 m");
  require(shell.min_y <= 0.01 && shell.max_y >= 2.79, "apartment Y span must cover 2.80 m ceiling");
  require(shell.min_z <= 0.01 && shell.max_z >= 7.49, "apartment Z span must cover 7.5 m depth");
  require(kApartmentDoorWidthM >= 0.90f && kApartmentDoorHeightM >= 2.10f, "doorways must be >= 0.90 x 2.10 m");
  require(std::fabs(kKitchenCounterDepthM - 0.62f) < 1e-4f, "kitchen counter depth must be 0.62 m");
  require(std::fabs(kShowerWidthX - 1.10f) < 1e-4f && std::fabs(kShowerDepthZ - 1.00f) < 1e-4f,
          "shower enclosure must be 1.10 m x 1.00 m");

  std::printf("[PASS] Test 1: Mesh Integrity & 1:1 Scale (%zu groups, %zu verts, %zu tris, >=17.2x7.5x2.80 m)\n",
              world.meshes.size(), total_verts, total_tris);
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

void test_twin_apartment_and_stairwell_integrity(const ApartmentWorld& world) {
  // 1. Verify all 6 interior twin-apartment rooms + Outside have valid names and walkable interior hubs
  const std::array<ApartmentRoomId, 7> all_rooms{{
      ApartmentRoomId::LivingStudio,
      ApartmentRoomId::Kitchenette,
      ApartmentRoomId::Bedroom,
      ApartmentRoomId::Bathroom,
      ApartmentRoomId::Outside,
      ApartmentRoomId::TwinStudyArchive,
      ApartmentRoomId::TwinGuestPantry,
  }};
  for (ApartmentRoomId rid : all_rooms) {
    const char* rname = apartment_room_name(rid);
    require(rname != nullptr && rname[0] != '\0', "every ApartmentRoomId must return a non-empty room name");
  }

  struct RoomHub {
    float x;
    float z;
    ApartmentRoomId expected;
    const char* label;
  };
  const std::array<RoomHub, 6> hubs{{
      {4.35f, 2.25f, ApartmentRoomId::LivingStudio, "West LivingStudio hub"},
      {8.30f, 2.30f, ApartmentRoomId::Kitchenette, "West Kitchenette hub"},
      {3.50f, 5.80f, ApartmentRoomId::Bedroom, "West Bedroom hub"},
      {7.10f, 5.80f, ApartmentRoomId::Bathroom, "West Bathroom hub"},
      {13.65f, 2.60f, ApartmentRoomId::TwinStudyArchive, "East TwinStudyArchive hub"},
      {14.80f, 5.80f, ApartmentRoomId::TwinGuestPantry, "East TwinGuestPantry hub"},
  }};
  for (const auto& h : hubs) {
    require(classify_room_at(h.x, h.z) == h.expected, h.label);
    require(is_walkable_point_2d(world.obstacles, h.x, h.z, kApartmentDefaultCharRadiusM),
            "every West & East room interior hub must be collision-free");
  }

  // 2. Verify geometric presence of West & East shell + furniture, Wanddurchbruch framing, entry doors & stairwell
  size_t west_shell_verts = 0u, east_shell_verts = 0u;
  size_t west_furn_verts = 0u, east_furn_north_verts = 0u, east_furn_south_verts = 0u;
  size_t arch_frame_verts = 0u;
  size_t west_entry_door_verts = 0u, east_entry_door_verts = 0u;
  double east_door_max_y = -1e9;
  size_t stairwell_ext_verts = 0u;
  double stair_min_y = 1e9, stair_max_y = -1e9;

  auto is_door_mat = [](uint8_t mid) noexcept -> bool {
    return mid == apartment_mat::kTurnedOakWood || mid == apartment_mat::kWarmOakWood ||
           mid == apartment_mat::kDarkAnodizedMetal || mid == apartment_mat::kBrushedChromeBrass ||
           mid == apartment_mat::kDarkFrame || mid == apartment_mat::kWhiteCabinet;
  };
  auto has_stair_keyword = [](const std::string& s) noexcept -> bool {
    return s.find("Stair") != std::string::npos || s.find("stair") != std::string::npos ||
           s.find("Treppen") != std::string::npos || s.find("Landing") != std::string::npos ||
           s.find("Hallway") != std::string::npos;
  };

  bool has_stairwell_named = false;
  for (size_t g = 0u; g < world.meshes.size(); ++g) {
    const auto& m = world.meshes[g];
    const bool is_shell = (g == kMeshIdxFloorAndWalls);
    const bool is_fluid = (g == kMeshIdxDynamicWaterGlassFluid || g == kMeshIdxDynamicToiletBowlWater);
    const bool is_extra_arch = (g >= 8u);
    if (has_stair_keyword(m.name)) has_stairwell_named = true;

    const size_t nv = m.positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      const float px = m.positions[i * 3u + 0u];
      const float py = m.positions[i * 3u + 1u];
      const float pz = m.positions[i * 3u + 2u];
      const uint8_t mid = m.vertex_material[i];

      if (is_shell) {
        if (px < kTwinApartmentMinX) ++west_shell_verts;
        else ++east_shell_verts;

        if (px >= kTwinApartmentMinX - 0.22f && px <= kTwinApartmentMinX + 0.22f &&
            pz >= kWanddurchbruchZMin - 0.14f && pz <= kWanddurchbruchZMax + 0.14f &&
            py >= kWanddurchbruchHeightY - 0.10f) {
          ++arch_frame_verts;
        }
      } else if (!is_fluid && !is_extra_arch) {
        if (px < kTwinApartmentMinX) {
          ++west_furn_verts;
        } else if (pz < 4.50f) {
          ++east_furn_north_verts;
        } else {
          ++east_furn_south_verts;
        }
      }

      if (is_shell || is_extra_arch) {
        if (pz >= -0.25f && pz <= 0.30f && py >= 1.10f && py <= 2.20f && is_door_mat(mid)) {
          if (px > 0.30f && px < kTwinApartmentMinX - 0.30f) {
            ++west_entry_door_verts;
          } else if (px > kTwinApartmentMinX + 0.15f && px < kTwinApartmentMaxX - 0.30f) {
            ++east_entry_door_verts;
            east_door_max_y = std::max<double>(east_door_max_y, py);
          }
        }
        if (is_extra_arch || pz < -0.05f || py < -0.05f || py > kApartmentCeilingY + 0.05f) {
          ++stairwell_ext_verts;
          stair_min_y = std::min<double>(stair_min_y, py);
          stair_max_y = std::max<double>(stair_max_y, py);
        }
      }
    }
  }

  require(west_shell_verts >= 500u && east_shell_verts >= 200u,
          "both West and East twin apartment architectural shells must contain valid geometry");
  require(west_furn_verts >= 1000u && east_furn_north_verts >= 100u && east_furn_south_verts >= 100u,
          "West apartment and BOTH East twin rooms (TwinStudyArchive & TwinGuestPantry) must have valid furniture");
  require(arch_frame_verts >= 16u,
          "Wanddurchbruch party-wall structural archway header/framing must be present");
  require(west_entry_door_verts >= 16u,
          "West apartment North entrance door geometry must be present");

  // 3. Verify valid obstacle AABBs on both West & East sides and zero Wanddurchbruch blockage
  size_t west_obs = 0u, east_obs = 0u;
  for (const auto& o : world.obstacles) {
    require(std::isfinite(o.min_x) && std::isfinite(o.max_x) && std::isfinite(o.min_z) && std::isfinite(o.max_z),
            "every obstacle AABB must have finite bounds");
    require(o.min_x < o.max_x && o.min_z < o.max_z, "every obstacle AABB must have positive X and Z extents");
    if (has_stair_keyword(o.name)) has_stairwell_named = true;
    if (!o.enabled) continue;
    const float mid_x = 0.5f * (o.min_x + o.max_x);
    if (mid_x < kTwinApartmentMinX) ++west_obs;
    else ++east_obs;

    const bool hits_arch_core =
        (o.max_x > kTwinApartmentMinX - 0.12f && o.min_x < kTwinApartmentMinX + 0.12f &&
         o.max_z > kWanddurchbruchZMin + 0.25f && o.min_z < kWanddurchbruchZMax - 0.25f);
    require(!hits_arch_core, "no active obstacle may block the central Wanddurchbruch inter-apartment passage");
  }
  require(west_obs >= 8u && east_obs >= 4u,
          "both West and East twin apartments must register active collision obstacles");

  // 4. Verify Wanddurchbruch passage geometry dimensions & bidirectional West <-> East pathfinding
  require((kWanddurchbruchZMax - kWanddurchbruchZMin) >= 1.50f && kWanddurchbruchHeightY >= 2.10f,
          "Wanddurchbruch opening must be >= 1.50 m wide x >= 2.10 m tall");
  for (float ax : {9.75f, 10.00f, 10.25f}) {
    for (float az : {3.15f, 3.60f, 4.05f}) {
      require(is_walkable_point_2d(world.obstacles, ax, az, kApartmentDefaultCharRadiusM),
              "Wanddurchbruch corridor must stay collision-free across its full walkable width");
    }
  }
  const std::array<float, 2> p_kitchen{8.30f, 2.30f};
  const std::array<float, 2> p_bath{7.10f, 5.80f};
  const std::array<float, 2> p_bedroom{3.50f, 5.80f};
  const std::array<float, 2> p_study{13.65f, 2.60f};
  const std::array<float, 2> p_guest{14.80f, 5.80f};

  auto assert_crosses_wanddurchbruch = [](const std::vector<std::array<float, 2>>& path, const char* msg) {
    bool crossed = false;
    for (size_t i = 0u; i + 1u < path.size(); ++i) {
      const float x0 = path[i][0], x1 = path[i + 1u][0];
      if ((x0 <= kTwinApartmentMinX && x1 >= kTwinApartmentMinX) ||
          (x0 >= kTwinApartmentMinX && x1 <= kTwinApartmentMinX)) {
        const float dx = x1 - x0;
        const float t = (std::fabs(dx) > 1e-5f) ? std::clamp((kTwinApartmentMinX - x0) / dx, 0.0f, 1.0f) : 0.5f;
        const float z_cross = path[i][1] + (path[i + 1u][1] - path[i][1]) * t;
        require(z_cross >= kWanddurchbruchZMin && z_cross <= kWanddurchbruchZMax,
                "inter-apartment path must cross x = 10.0 strictly inside Wanddurchbruch Z span");
        crossed = true;
      }
    }
    require(crossed, msg);
  };

  const auto p_kg = world.plan_walk_path(p_kitchen, p_guest);
  verify_path_collision_free(world, p_kg, p_guest, "Kitchenette -> TwinGuestPantry path failed");
  assert_crosses_wanddurchbruch(p_kg, "Kitchenette -> TwinGuestPantry path must traverse Wanddurchbruch");

  const auto p_bs = world.plan_walk_path(p_bath, p_study);
  verify_path_collision_free(world, p_bs, p_study, "Bathroom -> TwinStudyArchive path failed");
  assert_crosses_wanddurchbruch(p_bs, "Bathroom -> TwinStudyArchive path must traverse Wanddurchbruch");

  const auto p_gb = world.plan_walk_path(p_guest, p_bedroom);
  verify_path_collision_free(world, p_gb, p_bedroom, "TwinGuestPantry -> Bedroom return path failed");
  assert_crosses_wanddurchbruch(p_gb, "TwinGuestPantry -> Bedroom return path must traverse Wanddurchbruch");

  // 5. Validate dual-entrance doors (Whg. 3A West & Whg. 3B East) & standalone Shared German Stairwell mesh
  require(east_entry_door_verts >= 16u && east_door_max_y >= 1.95,
          "East twin apartment (Whg. 3B) independent North front entrance door must be present (>= 1.95 m)");

  require(!world.stairwell_mesh.positions.empty(),
          "ApartmentWorld::stairwell_mesh (Shared German Treppenhaus / Podest) must be built");
  const MeshAuditStats sw_full = audit_mesh(world.stairwell_mesh, false, true);
  require(sw_full.min_x <= kWestEntryDoorMinX + 0.05 && sw_full.max_x >= kEastEntryDoorMaxX - 0.05,
          "Shared stairwell landing must span across both West (Whg. 3A) and East (Whg. 3B) entry doors");
  require(sw_full.min_z <= kStairwellMinZ + 0.05 && sw_full.max_z <= 0.05,
          "Shared stairwell must sit outside North facade (z in [kStairwellMinZ..0.0])");
  require(sw_full.min_y <= kStairwellPitMinY + 0.05 && sw_full.max_y >= 2.75,
          "Shared stairwell must span from lower stair pit up to full story ceiling");

  const bs::anatomy::ProceduralBoneMesh sw_cutaway_mesh = build_shared_stairwell_mesh(true);
  const MeshAuditStats sw_cut = audit_mesh(sw_cutaway_mesh, false, true);
  require(sw_cut.triangles > 0u && sw_cut.triangles < sw_full.triangles,
          "Cutaway-ceiling shared stairwell variant must remain watertight with fewer ceiling triangles");

  const bool has_stairwell = (sw_full.vertices >= 24u) || (stairwell_ext_verts >= 24u) || has_stairwell_named;
  if (stairwell_ext_verts > 0u) {
    require(stairwell_ext_verts >= 24u && (stair_max_y - stair_min_y) >= 0.40,
            "inline stairwell architectural geometry must have valid multi-step/landing vertical span (>= 0.40 m)");
  }

  std::printf("[PASS] Test 6: Twin-Apartment & Dual-Entrance/Stairwell Integrity | West(shell=%zu furn=%zu obs=%zu) "
              "East(shell=%zu furnN=%zu furnS=%zu obs=%zu) | ArchFrame=%zu | EntryDoors(W=%zu E=%zu) | "
              "Stairwell(present=%d verts=%zu tris=%zu cutTris=%zu z=[%.2f..%.2f] y=[%.2f..%.2f])\n",
              west_shell_verts, west_furn_verts, west_obs, east_shell_verts, east_furn_north_verts,
              east_furn_south_verts, east_obs, arch_frame_verts, west_entry_door_verts, east_entry_door_verts,
              has_stairwell ? 1 : 0, sw_full.vertices, sw_full.triangles, sw_cut.triangles,
              sw_full.min_z, sw_full.max_z, sw_full.min_y, sw_full.max_y);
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
  test_twin_apartment_and_stairwell_integrity(world);

  std::printf("=== ALL apartment_world_test CHECKS PASSED (%s) ===\n", edition_label);
  return 0;
}
