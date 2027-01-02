// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Hannah's 3D Modern Daylight Apartment World (`bs::scene`, C++20/C++23).
 *
 * Synthesizes a complete 1:1 real-world metric Baunatal Union merged twin
 * apartment (primary 10.0 m x 7.5 m = 75.0 m^2 Unit 3A + 28 cm structural
 * masonry party wall with framed Wanddurchbruch archway into adjoining
 * 7.2 m x 7.5 m Unit 3B with open-sky European Lichthof courtyard setback,
 * plus shared North German stairwell Treppenhaus / Podest with independent
 * security entrance doors for Whg. 3A and Whg. 3B, floor y = 0.0 m,
 * 1.0 unit == 1.0 real meter) across six connected walkable spaces:
 *   1. LivingStudio      (x:  0.0..6.6,  z: 0.0..4.5, >= 4.5 m x 4.0 m clear gym studio)
 *   2. Kitchenette       (x:  6.6..10.0, z: 0.0..4.5, 0.90 m x 0.62 m counters)
 *   3. Bedroom           (x:  0.0..5.4,  z: 4.5..7.5, 2.00 m x 1.60 m queen bed + wardrobe)
 *   4. Bathroom          (x:  5.4..10.0, z: 4.5..7.5, 1.10 m x 1.00 m shower, toilet, vanity)
 *   5. TwinStudyArchive  (x: 10.0..17.2, z: 0.0..4.5, medical archive & engineering workshop)
 *   6. TwinGuestPantry   (x: 12.6..17.2, z: 4.5..7.5, guest/pantry suite beside Lichthof)
 *
 * Provides:
 *   - Watertight, outward-wound 3D procedural geometry exported as logical
 *     `bs::anatomy::ProceduralBoneMesh` groups compatible with both the
 *     C++/GPU Monte Carlo Path Tracer (`pt_env_mat` / `BoneMaterialKind`) and
 *     real-time WebGL2 viewers (via paired linear-sRGB `ApartmentMaterialStyle`),
 *   - Real-time dynamic liquid prop meshes for the tilting 300 mL drinking
 *     glass (`update_water_glass_mesh`) and swirling/tinted toilet bowl water
 *     (`update_toilet_water_mesh`), plus articulated toilet seat/lid and door,
 *   - 2D walkable obstacle AABB map with sub-stepped capsule-vs-AABB sliding
 *     collision (`resolve_apartment_walk_collision`) and doorway-aware
 *     grid pathfinding (`plan_apartment_walk_path`),
 *   - Smart interactive object registry (`ApartmentSmartObject`, 17 objects
 *     including `ToothbrushSet` and `BidetHandShower`) with verified
 *     collision-free approach coordinates and contextual `[E]` nearest-object
 *     lookup (`find_nearest_smart_object`).
 *
 * Compiles identically under both BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace bs::scene {

// ============================================================================
// 1. Strict 1:1 Architectural Envelope & Reference Elevation Constants (meters)
// ============================================================================

inline constexpr float kApartmentWidthX = 10.0f;
inline constexpr float kApartmentDepthZ = 7.5f;
inline constexpr float kApartmentCeilingY = 2.80f;
inline constexpr float kApartmentInteriorCeilingY = 2.74f;
inline constexpr float kApartmentFloorY = 0.0f;
inline constexpr float kApartmentFloorSurfaceY = 0.004f;
inline constexpr float kApartmentExteriorWallThick = 0.14f;
inline constexpr float kApartmentInteriorWallThick = 0.12f;
inline constexpr float kApartmentDoorWidthM = 0.90f;
inline constexpr float kApartmentDoorHeightM = 2.10f;
inline constexpr float kApartmentDefaultCharRadiusM = 0.24f;

// Canonical Baunatal Union merged Twin Apartment (Wanddurchbruch) constants.
inline constexpr float kTwinApartmentMinX = 10.0f;
inline constexpr float kTwinApartmentMaxX = 17.2f;
inline constexpr float kPartyWallMinX = 9.86f;
inline constexpr float kPartyWallMaxX = 10.14f;
inline constexpr float kPartyWallThickM = 0.28f;
inline constexpr float kWanddurchbruchZMin = 2.80f;
inline constexpr float kWanddurchbruchZMax = 4.40f;
inline constexpr float kWanddurchbruchHeightY = 2.20f;
inline constexpr float kTwinLichthofMaxX = 12.60f;
inline constexpr float kTwinSouthDoorMinX = 12.90f;
inline constexpr float kTwinSouthDoorMaxX = 13.85f;

// Independent Apartment Front Entrance Doors (Wohnungseingangstueren) on North z = 0 facade.
inline constexpr float kWestEntryDoorMinX = 5.68f;
inline constexpr float kWestEntryDoorMaxX = 6.54f;
inline constexpr float kEastEntryDoorMinX = 10.28f;
inline constexpr float kEastEntryDoorMaxX = 11.14f;

// Shared German Apartment Stairwell & Landing (Treppenhaus / Podest) outside North wall (z < 0).
inline constexpr float kStairwellMinX = 5.35f;
inline constexpr float kStairwellMaxX = 11.45f;
inline constexpr float kStairwellMinZ = -2.85f;
inline constexpr float kStairwellMaxZ = 0.00f;
inline constexpr float kStairwellLandingMinZ = -1.35f;
inline constexpr float kStairwellWallThickM = 0.18f;
inline constexpr float kStairwellPitMinY = -1.55f;

inline constexpr float kToiletSeatHeightM = 0.42f;
inline constexpr float kToiletRimHeightM = 0.405f;
inline constexpr float kToiletBowlTrapY = 0.185f;
inline constexpr float kBidetMountHeightM = 0.65f;
inline constexpr float kBedMattressHeightM = 0.52f;
inline constexpr float kKitchenCounterHeightM = 0.90f;
inline constexpr float kKitchenCounterDepthM = 0.62f;
inline constexpr float kBathroomSinkHeightM = 0.86f;
inline constexpr float kShowerRainHeadHeightM = 2.15f;
inline constexpr float kShowerWidthX = 1.10f;
inline constexpr float kShowerDepthZ = 1.00f;
inline constexpr float kWaterGlassCapacityMl = 300.0f;

// Canonical logical mesh indices in `ApartmentWorld::meshes` & `materials`.
inline constexpr size_t kMeshIdxFloorAndWalls = 0u;
inline constexpr size_t kMeshIdxLivingFurniture = 1u;
inline constexpr size_t kMeshIdxKitchenAndGlass = 2u;
inline constexpr size_t kMeshIdxBedroom = 3u;
inline constexpr size_t kMeshIdxBathroomToilet = 4u;
inline constexpr size_t kMeshIdxBathroomShowerVanity = 5u;
inline constexpr size_t kMeshIdxDynamicWaterGlassFluid = 6u;
inline constexpr size_t kMeshIdxDynamicToiletBowlWater = 7u;
inline constexpr size_t kApartmentMeshGroupCount = 8u;

// Path-tracer compatible environment material IDs (`pt_env_mat` 220..254).
namespace apartment_mat {
// Legacy environment material IDs (kept intact for backward compatibility).
inline constexpr uint8_t kDarkFrame = 222u;
inline constexpr uint8_t kReflectiveGlass = 223u;
inline constexpr uint8_t kPlantFoliage = 225u;
inline constexpr uint8_t kWallPlaster = 227u;
inline constexpr uint8_t kBathroomTile = 228u;
inline constexpr uint8_t kWhiteCabinet = 229u;
inline constexpr uint8_t kDaylightWindow = 230u;
inline constexpr uint8_t kCeilingLight = 231u;
inline constexpr uint8_t kChromeStainless = 232u;
inline constexpr uint8_t kAccentCeramic = 233u;
inline constexpr uint8_t kWarmOakWood = 235u;
inline constexpr uint8_t kTerracottaPot = 236u;

// Photorealistic Scandinavian interior material IDs (shared with PT interior shader).
inline constexpr uint8_t kOakParquetFloor = 240u;
inline constexpr uint8_t kWallPlasterFine = 241u;
inline constexpr uint8_t kLimestoneTile = 242u;
inline constexpr uint8_t kSubwayWallTile = 243u;
inline constexpr uint8_t kClearArchGlass = 244u;
inline constexpr uint8_t kSilveredMirror = 245u;
inline constexpr uint8_t kLinenFabric = 246u;
inline constexpr uint8_t kWovenRugTowel = 247u;
inline constexpr uint8_t kGlazedPorcelain = 248u;
inline constexpr uint8_t kBrushedChromeBrass = 249u;
inline constexpr uint8_t kDarkAnodizedMetal = 250u;
inline constexpr uint8_t kWarmPracticalLamp = 251u;
inline constexpr uint8_t kTurnedOakWood = 252u;
inline constexpr uint8_t kBotanicalLeaf = 253u;
inline constexpr uint8_t kPebbledGymVinyl = 254u;
}  // namespace apartment_mat

// ============================================================================
// 2. Room Classification & Smart Interactive Object Taxonomy
// ============================================================================

enum class ApartmentRoomId : uint8_t {
  LivingStudio = 0u,
  Kitchenette = 1u,
  Bedroom = 2u,
  Bathroom = 3u,
  Outside = 4u,
  TwinStudyArchive = 5u,
  TwinGuestPantry = 6u,
};

[[nodiscard]] const char* apartment_room_name(ApartmentRoomId room) noexcept;

enum class SmartObjectKind : uint8_t {
  Toilet = 0u,
  WaterGlass = 1u,
  KitchenFaucet = 2u,
  FoodPlate = 3u,
  Shower = 4u,
  BathroomSink = 5u,
  BathTowel = 6u,
  Bed = 7u,
  Sofa = 8u,
  DeskChair = 9u,
  YogaMat = 10u,
  Wardrobe = 11u,
  LaundryHamper = 12u,
  WallMirror = 13u,
  BathroomDoor = 14u,
  ToothbrushSet = 15u,
  BidetHandShower = 16u,
};

[[nodiscard]] const char* smart_object_kind_name(SmartObjectKind kind) noexcept;

// ============================================================================
// 3. PBR Material Metadata, Dynamic Prop States & Collision / Smart Objects
// ============================================================================

/// Linear-sRGB PBR material descriptor paired 1:1 with each apartment mesh group.
struct ApartmentMaterialStyle {
  std::string part_name;
  std::array<float, 3> base_color_linear{0.78f, 0.74f, 0.66f};
  float roughness = 0.55f;
  float metallic = 0.0f;
  float opacity = 1.0f;
  float ior = 1.50f;
  std::array<float, 3> emissive_linear{0.0f, 0.0f, 0.0f};
  uint8_t pt_material_id = apartment_mat::kWallPlaster;
};

/// World pose of the interactive 300 mL drinking glass (bottom center in meters).
struct WaterGlassPose {
  std::array<float, 3> world_pos{9.42f, kKitchenCounterHeightM, 1.58f};
  float yaw_rad = 0.0f;
  float tilt_rad = 0.0f;
};

/// Dynamic state of the interactive 300 mL drinking glass and liquid fill.
struct WaterGlassState {
  WaterGlassPose pose{};
  float water_fill_01 = 0.72f;
  float capacity_ml = kWaterGlassCapacityMl;
  std::array<float, 3> liquid_tint_rgb{0.80f, 0.93f, 0.98f};
};

/// Dynamic state of the anatomical ceramic toilet seat, lid, and bowl water.
struct ToiletDynamicState {
  float seat_open_01 = 0.0f;  // 0 = lowered horizontally at y = 0.42 m; 1 = raised
  float lid_open_01 = 1.0f;   // 0 = closed flat; 1 = raised upright against cistern
  float bowl_fill_01 = 0.45f; // [0..1] bowl standing water volume fraction
  float bowl_water_y = 0.269f;
  std::array<float, 3> turbidity_rgb{0.80f, 0.93f, 0.98f};
  float swirl_phase = 0.0f;
};

/// Complete dynamic state snapshot driving procedural apartment geometry.
struct ApartmentDynamicState {
  WaterGlassState water_glass{};
  ToiletDynamicState toilet{};
  float bathroom_door_open_01 = 1.0f;  // 1.0 = open inward against west wall
  bool shower_running = false;
  bool kitchen_faucet_running = false;
  bool bathroom_faucet_running = false;
};

/// Axis-aligned 2D walkable collision obstacle on the XZ floor plane.
struct WalkObstacle2D {
  std::string name;
  float min_x = 0.0f;
  float min_z = 0.0f;
  float max_x = 0.0f;
  float max_z = 0.0f;
  float height_m = kApartmentCeilingY;
  bool is_wall = false;
  bool enabled = true;
};

/// Outcome of resolving a character step against the apartment collision map.
struct WalkCollisionResult {
  std::array<float, 2> resolved_xz{0.0f, 0.0f};
  bool collided = false;
  bool clamped_to_bounds = false;
  int hit_obstacle_index = -1;
  ApartmentRoomId room = ApartmentRoomId::LivingStudio;
};

/// Smart interactive apartment object entry for contextual `[E]` actions.
struct ApartmentSmartObject {
  SmartObjectKind kind = SmartObjectKind::Toilet;
  std::string id;
  std::string display_name;
  ApartmentRoomId room = ApartmentRoomId::LivingStudio;
  std::array<float, 3> world_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> approach_pos{0.0f, 0.0f, 0.0f};
  float interaction_yaw_rad = 0.0f;  // Forward = (sin(yaw), 0, cos(yaw))
  float seat_or_surface_y = 0.0f;
  float interact_radius_m = 1.25f;
  std::vector<std::string> supported_action_slugs;
};

/// Result returned by `find_nearest_smart_object(...)`.
struct SmartObjectQueryHit {
  const ApartmentSmartObject* object = nullptr;
  size_t index = 0u;
  float distance_m = 0.0f;
  float facing_cos = 0.0f;
  float score = 0.0f;
};

// ============================================================================
// 4. Complete Apartment World Aggregate & Dynamic Update API
// ============================================================================

struct ApartmentWorld {
  ApartmentDynamicState state{};
  std::vector<WalkObstacle2D> obstacles;
  std::vector<ApartmentSmartObject> smart_objects;
  std::vector<bs::anatomy::ProceduralBoneMesh> meshes;
  std::vector<ApartmentMaterialStyle> materials;
  /// Standalone strictly watertight Shared German Stairwell (`Treppenhaus` / Podest)
  /// outside the North entry facade (`z in [-2.85..0.00]`, serving Whg. 3A & Whg. 3B).
  bs::anatomy::ProceduralBoneMesh stairwell_mesh{};

  /// Updates the dynamic tilting liquid mesh (`Apt_DynamicWaterGlassFluid`) and
  /// glass pose/fill state (clamps inputs against NaN/Inf).
  void update_water_glass_mesh(
      const WaterGlassPose& pose,
      float fill_01,
      float tilt_rad);

  /// Updates the dynamic swirling & tinted toilet bowl water mesh
  /// (`Apt_DynamicToiletBowlWater`) and recomputes `state.toilet.bowl_water_y`.
  void update_toilet_water_mesh(
      float fill_01,
      const std::array<float, 3>& turbidity_rgb,
      float swirl_phase);

  /// Rebuilds the ceramic toilet mesh (`Apt_BathroomToilet`) with updated
  /// hinged seat (`seat_open_01`) and hinged lid (`lid_open_01`) angles.
  void update_toilet_seat_and_lid(float seat_open_01, float lid_open_01);

  /// Updates the bathroom door swing (`0 = closed`, `1 = open`) in both
  /// the 2D collision obstacle list and architectural wall/door geometry.
  void update_bathroom_door(float open_01);

  /// Resolves a character step smoothly against walls and furniture.
  [[nodiscard]] WalkCollisionResult resolve_walk_collision(
      const std::array<float, 2>& prev_xz,
      const std::array<float, 2>& desired_xz,
      float char_radius_m = kApartmentDefaultCharRadiusM) const noexcept;

  /// Plans a collision-free room-to-room path between two floor coordinates.
  [[nodiscard]] std::vector<std::array<float, 2>> plan_walk_path(
      const std::array<float, 2>& from_xz,
      const std::array<float, 2>& to_xz,
      float char_radius_m = kApartmentDefaultCharRadiusM) const;

  /// Looks up a registered smart object by kind (`nullptr` if absent).
  [[nodiscard]] const ApartmentSmartObject* find_smart_object(
      SmartObjectKind kind) const noexcept;

  /// Finds the best contextual smart object within `max_dist_m` for `[E]`.
  [[nodiscard]] SmartObjectQueryHit find_nearest_smart_object(
      const std::array<float, 3>& char_pos,
      float char_yaw_rad,
      float max_dist_m = 1.60f) const noexcept;
};

// ============================================================================
// 5. Free-Function Builders, Collision, Navigation & Registry Helpers
// ============================================================================

/// Builds the complete apartment world (meshes, materials, obstacles, smart objects).
[[nodiscard]] ApartmentWorld build_apartment_world(
    const ApartmentDynamicState& initial_state = ApartmentDynamicState{});

/// Synthesizes all 8 logical watertight `ProceduralBoneMesh` apartment groups.
[[nodiscard]] std::vector<bs::anatomy::ProceduralBoneMesh> build_apartment_world_meshes(
    const ApartmentDynamicState& state = ApartmentDynamicState{},
    std::vector<ApartmentMaterialStyle>* out_materials = nullptr);

/// Synthesizes the standalone strictly watertight (`open_edges == 0`) Shared German
/// Apartment Stairwell & Landing (`Treppenhaus` / Podest) outside the North entry
/// facade (`x in [5.35..11.45], y in [-1.55..2.80], z in [-2.85..0.00]`) serving both
/// independent apartment doors (`Whg. 3A` & `Whg. 3B`). Set `cutaway_ceiling = true`
/// to omit the stairwell ceiling slab for unobstructed overhead architectural views.
[[nodiscard]] bs::anatomy::ProceduralBoneMesh build_shared_stairwell_mesh(
    bool cutaway_ceiling = false);

/// Synthesizes the standalone dynamic tilting liquid mesh for the 300 mL glass.
[[nodiscard]] bs::anatomy::ProceduralBoneMesh build_water_glass_fluid_mesh(
    const WaterGlassPose& pose,
    float fill_01,
    const std::array<float, 3>& tint_rgb = {0.80f, 0.93f, 0.98f});

/// Synthesizes the standalone dynamic swirling toilet bowl water surface mesh.
[[nodiscard]] bs::anatomy::ProceduralBoneMesh build_toilet_bowl_water_mesh(
    float fill_01,
    const std::array<float, 3>& turbidity_rgb,
    float swirl_phase,
    float* out_bowl_water_y = nullptr);

/// Builds the canonical 2D obstacle AABB list for the apartment layout.
[[nodiscard]] std::vector<WalkObstacle2D> build_apartment_walk_obstacles(
    float bathroom_door_open_01 = 1.0f);

/// Builds the canonical 17-object smart interactive apartment registry.
[[nodiscard]] std::vector<ApartmentSmartObject> build_apartment_smart_objects();

/// Classifies any world-space `(x, z)` coordinate into one of the 4 rooms or Outside.
[[nodiscard]] ApartmentRoomId classify_room_at(float x, float z) noexcept;

/// Returns true iff a character capsule of radius `char_radius_m` at `(x, z)` is clear.
[[nodiscard]] bool is_walkable_point_2d(
    const std::vector<WalkObstacle2D>& obstacles,
    float x,
    float z,
    float char_radius_m = kApartmentDefaultCharRadiusM) noexcept;

/// Sub-stepped capsule-vs-AABB sliding collision resolution on the XZ floor plane.
[[nodiscard]] WalkCollisionResult resolve_apartment_walk_collision(
    const std::vector<WalkObstacle2D>& obstacles,
    const std::array<float, 2>& prev_xz,
    const std::array<float, 2>& desired_xz,
    float char_radius_m = kApartmentDefaultCharRadiusM) noexcept;

/// Computes a collision-free doorway-navigating waypoint path from `from_xz` to `to_xz`.
[[nodiscard]] std::vector<std::array<float, 2>> plan_apartment_walk_path(
    const std::vector<WalkObstacle2D>& obstacles,
    const std::array<float, 2>& from_xz,
    const std::array<float, 2>& to_xz,
    float char_radius_m = kApartmentDefaultCharRadiusM);

/// Looks up a smart object by kind in an arbitrary registry vector.
[[nodiscard]] const ApartmentSmartObject* find_smart_object_by_kind(
    const std::vector<ApartmentSmartObject>& objects,
    SmartObjectKind kind) noexcept;

/// Contextual `[E]` nearest-smart-object selector weighted by XZ distance and heading.
[[nodiscard]] SmartObjectQueryHit find_nearest_smart_object(
    const std::vector<ApartmentSmartObject>& objects,
    const std::array<float, 3>& char_pos,
    float char_yaw_rad,
    float max_dist_m = 1.60f) noexcept;

/// Convenience free-function wrappers matching direct dynamic-prop update style.
void update_water_glass_mesh(
    ApartmentWorld& world,
    const WaterGlassPose& pose,
    float fill_01,
    float tilt_rad);

void update_toilet_water_mesh(
    ApartmentWorld& world,
    float fill_01,
    const std::array<float, 3>& turbidity_rgb,
    float swirl_phase);

}  // namespace bs::scene
