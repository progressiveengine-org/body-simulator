// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Hannah's Apartment Gymnastics & Fitness Apparatus Suite, Procedural Gymnastic
 * Acrobatics Catalog, and Complete Multi-Piece Interactive Wardrobe System
 * (`bs::scene`, C++20/C++23).
 *
 * Compiles identically in both BS_EDITION_FULL=1 and BS_EDITION_FULL=0 with zero
 * non-ASCII characters and zero heavy link dependencies.
 *
 * Apartment coordinate frame (Y-up, meters, aligned with ApartmentWorld):
 *   - Overall envelope: 10.0 m (X) x 2.80 m (Y) x 7.5 m (Z), floor_y = 0.0 m.
 *   - Living / Gymnastics Studio clear zone: x in [0.5, 5.6], z in [0.5, 4.1].
 *   - Bedroom / Wardrobe zone:               x in [0.3, 4.9], z in [4.7, 7.2].
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "anatomy/clothing_props_system.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"

namespace bs::scene {

// ============================================================================
// 0. Apartment Coordinate Constants
// ============================================================================

inline constexpr float kApartmentSizeX = 10.0f;
inline constexpr float kApartmentSizeY = 2.80f;
inline constexpr float kApartmentSizeZ = 7.5f;
inline constexpr float kGymStudioFloorY = 0.0f;

inline constexpr float kStudioMinX = 0.5f;
inline constexpr float kStudioMaxX = 5.6f;
inline constexpr float kStudioMinZ = 0.5f;
inline constexpr float kStudioMaxZ = 4.1f;

inline constexpr float kWardrobeZoneMinX = 0.3f;
inline constexpr float kWardrobeZoneMaxX = 4.9f;
inline constexpr float kWardrobeZoneMinZ = 4.7f;
inline constexpr float kWardrobeZoneMaxZ = 7.2f;

inline constexpr float kGravityMps2 = 9.80665f;

// Shared photorealistic per-vertex material IDs (240..254 range).
namespace gym_mat {
inline constexpr uint8_t kWovenGarment = 246u;    // Soft woven linen/cotton/lycra hanging garments
inline constexpr uint8_t kFoldedKnitJute = 247u;  // Folded knitwear stacks & woven rope/jute basket
inline constexpr uint8_t kBrushedMetal = 249u;    // Brushed chrome/stainless steel & satin brass
inline constexpr uint8_t kDarkRubberSteel = 250u; // Matte dark anodized steel, charcoal rubber, webbing
inline constexpr uint8_t kBeechOakWood = 252u;    // Turned beechwood, laminated birch & Scandinavian oak
inline constexpr uint8_t kGymVinylRubber = 254u;  // Pebbled matte gym vinyl & anti-burst ribbed rubber
}  // namespace gym_mat

// ============================================================================
// 1. Apartment Gymnastics & Sports Apparatus Suite
// ============================================================================

enum class GymApparatusKind : uint8_t {
  PullUpBar = 0u,
  GymBall = 1u,
  SwedishWall = 2u,
  BalletBarre = 3u,
  GymRings = 4u,
  Parallettes = 5u,
  GymCrashMat = 6u,
  YogaBlocks = 7u,
  ResistanceBand = 8u,
  DumbbellsPair = 9u,
  Kettlebell = 10u,
  FoamRoller = 11u,
  JumpRope = 12u,
  Count = 13u,
};

inline constexpr size_t kGymApparatusCount = static_cast<size_t>(GymApparatusKind::Count);

enum class GymnasticMoveId : uint8_t {
  // Pull-Up Bar (4)
  BarDeadHang = 0u,
  BarStrictPullUp = 1u,
  BarHangingLegRaise = 2u,
  BarInvertedHang = 3u,
  // Gym Ball (3)
  BallSeatedBounce = 4u,
  BallSupineBackbend = 5u,
  BallPronePlankRollout = 6u,
  // Barre & Swedish Wall (4)
  BarreHighLegStretch = 7u,
  BarreAssistedVerticalSplit = 8u,
  SwedishWallBackbend = 9u,
  SwedishWallHangingPike = 10u,
  // Rings & Floor Acrobatics (7)
  RingSupportHold = 11u,
  HandstandBalance = 12u,
  CartwheelCycle = 13u,
  BackWalkover = 14u,
  NeedleScaleSplit = 15u,
  OversplitOnBlocks = 16u,
  BridgeKickover = 17u,
  Count = 18u,
};

inline constexpr size_t kGymnasticMoveCount = static_cast<size_t>(GymnasticMoveId::Count);

/// Spatial registration anchor ready to plug into ApartmentWorld interaction routing.
struct GymApparatusAnchor {
  GymApparatusKind kind = GymApparatusKind::PullUpBar;
  const char* slug = "";
  const char* display_name = "";
  std::array<float, 3> world_center{0.0f, 0.0f, 0.0f};
  std::array<float, 3> approach_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> contact_or_grip_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> left_grip_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> right_grip_pos{0.0f, 0.0f, 0.0f};
  float facing_yaw_rad = 0.0f;
  std::vector<GymnasticMoveId> supported_moves;
};

/// Live Euler-Bernoulli steel-tube elastic deflection state for the pull-up bar.
struct PullUpBarState {
  std::array<float, 3> bar_center{2.85f, 2.18f, 0.76f};
  float bar_span_m = 1.10f;
  float grip_half_width_m = 0.22f;
  float outer_radius_m = 0.016f;
  float wall_thickness_m = 0.0028f;
  float deflection_m = 0.0f;        // Downward center elastic deflection (m >= 0)
  float deflection_vel_m_s = 0.0f;
  float applied_load_n = 0.0f;

  [[nodiscard]] std::array<float, 3> left_grip_pos() const noexcept {
    return {bar_center[0] + grip_half_width_m, bar_center[1] - 0.88f * deflection_m, bar_center[2]};
  }
  [[nodiscard]] std::array<float, 3> right_grip_pos() const noexcept {
    return {bar_center[0] - grip_half_width_m, bar_center[1] - 0.88f * deflection_m, bar_center[2]};
  }
};

/// Live Hertzian elastic flattening & rolling dynamics state for the 65 cm Swiss GymBall.
struct GymBallState {
  std::array<float, 3> center_pos{2.75f, 0.325f, 2.68f};
  std::array<float, 3> velocity_m_s{0.0f, 0.0f, 0.0f};
  std::array<float, 3> rotation_rad{0.0f, 0.0f, 0.0f};
  std::array<float, 3> angular_vel_rad_s{0.0f, 0.0f, 0.0f};
  float rest_radius_m = 0.325f;     // 65 cm diameter Swiss stability ball
  float mass_kg = 1.45f;
  float indent_m = 0.0f;            // Elastic vertical indentation at contact dome (m >= 0)
  float indent_vel_m_s = 0.0f;
  float equatorial_bulge_m = 0.0f;  // Volume-preserving lateral PVC bulge (m >= 0)
  float applied_load_n = 0.0f;
  std::array<float, 3> contact_world_pos{2.75f, 0.650f, 2.68f};
};

/// Live coupled dual-pendulum swing dynamics for suspended wooden gymnastics rings.
struct GymRingsState {
  std::array<float, 3> left_anchor{4.45f, 2.70f, 1.62f};
  std::array<float, 3> right_anchor{3.95f, 2.70f, 1.62f};
  float strap_length_m = 1.20f;       // Ring center rests at y = 2.70 - 1.20 = 1.50 m
  float ring_major_radius_m = 0.118f;
  float ring_tube_radius_m = 0.014f;
  std::array<float, 2> left_angle_rad{0.0f, 0.0f};    // (swing_x, swing_z)
  std::array<float, 2> right_angle_rad{0.0f, 0.0f};
  std::array<float, 2> left_omega_rad_s{0.0f, 0.0f};
  std::array<float, 2> right_omega_rad_s{0.0f, 0.0f};
  std::array<float, 3> left_ring_pos{4.45f, 1.50f, 1.62f};
  std::array<float, 3> right_ring_pos{3.95f, 1.50f, 1.62f};
  float left_tension_n = 8.0f;
  float right_tension_n = 8.0f;
  bool grasped_both = false;
};

/// Live cushioned foam indentation state for the gymnastics crash mat.
struct CrashMatState {
  std::array<float, 3> center_pos{4.20f, 0.05f, 2.75f};
  std::array<float, 3> size_m{1.90f, 0.10f, 1.10f};
  std::array<float, 3> contact_pos{4.20f, 0.10f, 2.75f};
  float indent_m = 0.0f;
  float applied_load_n = 0.0f;
};

/// Live elastic stretch state for the latex studio resistance band.
struct ResistanceBandState {
  float rest_length_m = 0.42f;
  float stretch_ratio = 1.0f;       // >= 1.0
  float tension_n = 0.0f;
};

/// Aggregated physical state of all interactive studio apparatuses.
struct GymApparatusPhysicsState {
  PullUpBarState pull_up_bar{};
  GymBallState gym_ball{};
  GymRingsState gym_rings{};
  CrashMatState crash_mat{};
  ResistanceBandState resistance_band{};
};

/// Returns canonical ASCII display name for a GymApparatusKind.
[[nodiscard]] const char* gym_apparatus_name(GymApparatusKind kind) noexcept;

/// Advances steel pull-up bar elastic beam deflection under vertical load (Newtons).
void step_pull_up_bar_physics(PullUpBarState& bar, float load_n, float dt_s) noexcept;

/// Advances 65 cm GymBall Hertzian elastic indentation, lateral bulge & floor rolling.
void step_gym_ball_physics(
    GymBallState& ball,
    float dt_s,
    const std::array<float, 3>& body_contact_pos,
    float load_n) noexcept;

/// Advances coupled dual-pendulum swing dynamics of the suspended wooden gymnastics rings.
void step_gym_rings_physics(
    GymRingsState& rings,
    float dt_s,
    const std::array<float, 3>& left_force_n,
    const std::array<float, 3>& right_force_n,
    bool grasped_both = true) noexcept;

/// Applies an instantaneous horizontal impulse (N*s) along (X, Z) to one gymnastics ring.
void apply_gym_rings_impulse(
    GymRingsState& rings,
    bool left_ring,
    const std::array<float, 2>& horiz_impulse_n_s) noexcept;

/// Advances viscoelastic foam indentation on the gymnastics crash mat.
void step_crash_mat_physics(
    CrashMatState& mat,
    float dt_s,
    const std::array<float, 3>& contact_pos,
    float load_n) noexcept;

/// Evaluates Neo-Hookean latex resistance band restoring tension (N) for stretch >= 1.0.
[[nodiscard]] float evaluate_resistance_band_tension_n(float stretch_ratio) noexcept;

/// Builds all 13 spatial anchors for Hannah's gymnastics studio apparatuses.
[[nodiscard]] std::vector<GymApparatusAnchor> build_gym_apparatus_anchors(
    const GymApparatusPhysicsState& state = {});

/// Builds watertight, outward-wound 3D ProceduralBoneMesh assets for all 13 apparatuses
/// positioned inside Hannah's Living/Gymnastics Studio (x in [0.5..5.6], z in [0.5..4.1]).
[[nodiscard]] std::vector<bs::anatomy::ProceduralBoneMesh> build_gymnastics_apparatus_meshes(
    const GymApparatusPhysicsState& state = {});

// ============================================================================
// 2. 18 Full-Body Procedural Gymnastic & Acrobatic Animations
// ============================================================================

struct GymnasticMoveMetadata {
  GymnasticMoveId id = GymnasticMoveId::BarDeadHang;
  const char* slug = "";
  const char* display_name = "";
  GymApparatusKind apparatus = GymApparatusKind::PullUpBar;
  bool looping = true;
  float cycle_duration_s = 3.0f;
  float base_met = 4.0f;
  float peak_hr_delta_bpm = 35.0f;
  float sweat_multiplier = 2.0f;
  bool involves_inversion = false;
};

struct GymnasticEffortTelemetry {
  float metabolic_met = 1.0f;
  float heart_rate_delta_bpm = 0.0f;
  float sweat_rate_multiplier = 1.0f;
  float grip_load_n = 0.0f;
  float apparatus_load_n = 0.0f;
};

struct GymnasticPoseSample {
  GymnasticMoveId move = GymnasticMoveId::BarDeadHang;
  float normalized_phase_01 = 0.0f;
  std::array<std::array<float, 3>, bs::anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> world_pelvis_pos{0.0f, 0.91f, 0.0f};
  std::array<float, 3> head_world_pos{0.0f, 1.56f, 0.0f};
  std::array<float, 3> left_hand_world{0.22f, 0.85f, 0.0f};
  std::array<float, 3> right_hand_world{-0.22f, 0.85f, 0.0f};
  std::array<float, 3> left_foot_world{0.09f, 0.0f, 0.0f};
  std::array<float, 3> right_foot_world{-0.09f, 0.0f, 0.0f};
  bool left_hand_locked = false;
  bool right_hand_locked = false;
  bool left_foot_locked = false;
  bool right_foot_locked = false;
  bool is_inverted = false;
  GymnasticEffortTelemetry effort{};
};

/// Returns static metadata for any of the 18 cataloged gymnastic/acrobatic moves.
[[nodiscard]] const GymnasticMoveMetadata& gymnastic_move_metadata(GymnasticMoveId move) noexcept;

/// Physiological minimum/maximum Euler XYZ joint bounds (deg) aligned with skeleton_rig.h.
[[nodiscard]] std::array<float, 3> gymnastic_joint_rom_min_deg(uint32_t joint_idx) noexcept;
[[nodiscard]] std::array<float, 3> gymnastic_joint_rom_max_deg(uint32_t joint_idx) noexcept;

/// Evaluates a smooth, ROM-validated 20-joint pose, world pelvis position, grip locks,
/// and physiological effort telemetry at animation time `time_s`.
[[nodiscard]] GymnasticPoseSample evaluate_gymnastic_move_pose(
    GymnasticMoveId move,
    float time_s,
    float body_mass_kg = 58.0f,
    float stature_m = 1.68f,
    const GymApparatusPhysicsState* apparatus_state = nullptr) noexcept;

// ============================================================================
// 3. Hannah's Complete Multi-Piece Interactive Wardrobe System
// ============================================================================

enum class GarmentSlot : uint8_t {
  FullBody = 0u,
  Top = 1u,
  Bottom = 2u,
  Outerwear = 3u,
  Footwear = 4u,
  Accessory = 5u,
  TowelWrap = 6u,
  Count = 7u,
};

enum class ItemLocation : uint8_t {
  InCloset = 0u,
  WornOnBody = 1u,
  OnFloor = 2u,
  OnBed = 3u,
  InLaundryHamper = 4u,
  HeldInHand = 5u,
};

enum class FabricStretchClass : uint8_t {
  FourWayElastane = 0u,
  KnitJersey = 1u,
  HeavyFleeceKnit = 2u,
  PlainWovenLinen = 3u,
  DiagonalDenimTwill = 4u,
  FilamentSilkSatin = 5u,
  TechnicalRipstop = 6u,
  StructuredFootwear = 7u,
};

enum class WardrobeItemId : uint8_t {
  // Swimwear & Gymnastics (7)
  WhiteOnePieceSwimsuit = 0u,
  NavyCompetitionLeotard = 1u,
  LongSleeveGymLeotard = 2u,
  BikiniTop = 3u,
  BikiniBottom = 4u,
  BalletTights = 5u,
  BalletPointeShoes = 6u,
  // Activewear (4)
  CompressionSportsBra = 7u,
  HighWaistYogaLeggings = 8u,
  RunningShorts = 9u,
  AthleticSneakers = 10u,
  // Casual & Home (9)
  WhiteRibbedCropTank = 11u,
  DarkDenimMiniSkirt = 12u,
  OversizedCottonHoodie = 13u,
  SoftJerseyShorts = 14u,
  FlowingLinenSundress = 15u,
  RelaxedCottonTee = 16u,
  TailoredDenimJeans = 17u,
  SilkLoungeRobe = 18u,
  PlushTerryBathTowel = 19u,
  // Accessory (1) & Everyday Underwear (2)
  GymWristWraps = 20u,
  WhiteCottonPanties = 21u,
  WhiteCottonBralette = 22u,
  Count = 23u,
};

inline constexpr size_t kWardrobeItemCount = static_cast<size_t>(WardrobeItemId::Count);

enum class WardrobeOutfitId : uint8_t {
  WhiteSwimsuitBarefoot = 0u,
  CompetitionGymnastics = 1u,
  RhythmicBalletPractice = 2u,
  BikiniSunLounge = 3u,
  StudioYogaFlow = 4u,
  CardioRunReady = 5u,
  CozyGymWarmup = 6u,
  SonnenfestCasual = 7u,
  SummerLinenDay = 8u,
  EverydayDenimCasual = 9u,
  HomeLoungeMorning = 10u,
  PostShowerWrap = 11u,
  WhitePantiesBarefoot = 12u,
  WhiteUnderwearBarefoot = 13u,
  Count = 14u,
};

inline constexpr size_t kWardrobeOutfitCount = static_cast<size_t>(WardrobeOutfitId::Count);

/// Fabric physics & wetting specification compatible with both FabricMechanicsSolver
/// (XPBD anisotropic stretch/bend) and ClothWettingSolver (porous wicking & optics).
struct WardrobeFabricSpec {
  FabricStretchClass stretch_class = FabricStretchClass::KnitJersey;
  uint8_t cloth_wetting_preset_id = 1u;  // Maps 1:1 to bs::physics::TextilePresetKind
  uint8_t xpbd_weave_class_id = 0u;      // Maps 1:1 to bs::anatomy::FabricWeaveClass
  float warp_stretch_modulus_n_m = 450.0f;
  float weft_stretch_modulus_n_m = 320.0f;
  float shear_modulus_n_m = 95.0f;
  float areal_mass_kg_m2 = 0.185f;
  float thickness_m = 0.00075f;
  float bending_stiffness_n_m = 2.4e-5f;
  float wet_translucency_max_01 = 0.35f;
  float holding_capacity_l_m2 = 0.55f;
  float friction_mu = 0.55f;
  std::array<float, 3> base_rgb{0.85f, 0.85f, 0.85f};
};

struct WardrobeItemSpec {
  WardrobeItemId id = WardrobeItemId::WhiteOnePieceSwimsuit;
  const char* slug = "";
  const char* display_name = "";
  GarmentSlot slot = GarmentSlot::FullBody;
  bool hangs_on_hanger = true;           // False = folded neatly on closet shelf or shoe rack
  bool layers_under_leotard = false;     // True for BalletTights under gymnastics leotards
  bool is_gym_leotard = false;
  bs::anatomy::BoneMaterialKind mesh_material = bs::anatomy::BoneMaterialKind::ClothLayer1Shirt;
  bs::anatomy::CharacterOutfitPreset linked_preset = bs::anatomy::CharacterOutfitPreset::None;
  WardrobeFabricSpec fabric{};
};

struct WardrobeOutfitSpec {
  WardrobeOutfitId id = WardrobeOutfitId::WhiteSwimsuitBarefoot;
  const char* slug = "";
  const char* display_name = "";
  bs::anatomy::CharacterOutfitPreset linked_preset = bs::anatomy::CharacterOutfitPreset::None;
  uint8_t item_count = 0u;
  std::array<WardrobeItemId, 5> items{};
};

struct WardrobeItemState {
  WardrobeItemId id = WardrobeItemId::WhiteOnePieceSwimsuit;
  ItemLocation location = ItemLocation::InCloset;
  std::array<float, 3> world_pos{3.00f, 1.45f, 6.88f};
  float cleanliness_01 = 1.0f;           // 1.0 = fresh, 0.0 = sweaty/soiled
  float wetness_01 = 0.0f;               // 0.0 = dry, 1.0 = saturated
  uint8_t closet_slot_index = 0u;
};

struct WardrobeActionReport {
  bool success = false;
  std::vector<WardrobeItemId> equipped_items;
  std::vector<WardrobeItemId> displaced_items;
};

/// Returns static catalog specification for a wardrobe item or curated outfit.
[[nodiscard]] const WardrobeItemSpec& wardrobe_item_spec(WardrobeItemId id) noexcept;
[[nodiscard]] const WardrobeOutfitSpec& wardrobe_outfit_spec(WardrobeOutfitId id) noexcept;

/// Interactive multi-slot apartment wardrobe manager with conflict resolution,
/// laundry hamper lifecycle, wetness/cleanliness tracking, and closet coordinates.
class WardrobeSystem {
 public:
  WardrobeSystem() noexcept;

  /// Equips a single item on Hannah, cleanly moving any conflicting worn items to
  /// `displaced_target` (default InCloset, or OnFloor / OnBed).
  WardrobeActionReport equip_item(
      WardrobeItemId id,
      ItemLocation displaced_target = ItemLocation::InCloset);

  /// Removes a currently worn item and places it at `destination` (OnBed, OnFloor,
  /// InCloset, InLaundryHamper, or HeldInHand).
  bool remove_item(
      WardrobeItemId id,
      ItemLocation destination,
      std::optional<std::array<float, 3>> custom_world_pos = std::nullopt);

  /// Moves any garment (worn or stored) to a new apartment location.
  bool move_item(
      WardrobeItemId id,
      ItemLocation destination,
      std::optional<std::array<float, 3>> custom_world_pos = std::nullopt);

  /// Swaps to a complete curated outfit preset, resolving all slot conflicts cleanly.
  WardrobeActionReport equip_outfit(
      WardrobeOutfitId outfit,
      ItemLocation displaced_target = ItemLocation::InCloset);

  /// Updates worn garment wetness and cleanliness from physical workout perspiration.
  void apply_exercise_sweat(float duration_s, float sweat_rate_multiplier) noexcept;

  /// Sets wetness/cleanliness directly (e.g., from ClothWettingSolver telemetry).
  void set_item_condition(WardrobeItemId id, float cleanliness_01, float wetness_01) noexcept;

  /// Washes all garments currently in InLaundryHamper and hangs/folds them back InCloset.
  size_t wash_laundry_hamper() noexcept;

  /// Resets every wardrobe piece to fresh, dry, and neatly stored InCloset.
  void reset_all_to_closet() noexcept;

  [[nodiscard]] const WardrobeItemState& item_state(WardrobeItemId id) const noexcept;
  [[nodiscard]] bool is_worn(WardrobeItemId id) const noexcept;
  [[nodiscard]] std::vector<WardrobeItemId> worn_items() const;
  [[nodiscard]] std::vector<WardrobeItemId> items_at(ItemLocation loc) const;
  [[nodiscard]] std::array<float, 3> default_location_pos(
      WardrobeItemId id, ItemLocation loc) const noexcept;

  [[nodiscard]] static constexpr size_t item_count() noexcept { return kWardrobeItemCount; }
  [[nodiscard]] static constexpr size_t outfit_count() noexcept { return kWardrobeOutfitCount; }

 private:
  [[nodiscard]] bool items_conflict(WardrobeItemId incoming, WardrobeItemId existing) const noexcept;
  void assign_closet_position(WardrobeItemState& st) const noexcept;

  std::array<WardrobeItemState, kWardrobeItemCount> items_{};
};

/// Builds watertight, outward-wound 3D bedroom wardrobe cabinet, rail, shelves,
/// coat hangers, hanging garments, folded shelf stacks, shoe rack, and optional
/// bed/floor/hamper garment props reflecting the live WardrobeSystem state.
[[nodiscard]] std::vector<bs::anatomy::ProceduralBoneMesh> build_wardrobe_closet_meshes(
    const WardrobeSystem& wardrobe,
    bool include_world_placed_items = true);

// ============================================================================
// 4. Unified Apartment Gymnastics & Wardrobe Orchestrator
// ============================================================================

class GymnasticsAndWardrobeSystem {
 public:
  GymnasticsAndWardrobeSystem() noexcept;

  void set_active_move(GymnasticMoveId move) noexcept;
  [[nodiscard]] GymnasticMoveId active_move() const noexcept { return active_move_; }

  /// Advances active gymnastic move animation, feeds contact loads into studio
  /// apparatuses (bar, Swiss ball, rings, crash mat), updates worn garment sweat,
  /// and returns the synchronized 20-joint pose sample.
  [[nodiscard]] GymnasticPoseSample step(
      float dt_s,
      float body_mass_kg = 58.0f,
      float stature_m = 1.68f) noexcept;

  [[nodiscard]] GymApparatusPhysicsState& apparatus_state() noexcept { return apparatus_; }
  [[nodiscard]] const GymApparatusPhysicsState& apparatus_state() const noexcept { return apparatus_; }

  [[nodiscard]] WardrobeSystem& wardrobe() noexcept { return wardrobe_; }
  [[nodiscard]] const WardrobeSystem& wardrobe() const noexcept { return wardrobe_; }

  [[nodiscard]] std::vector<GymApparatusAnchor> build_anchors() const {
    return build_gym_apparatus_anchors(apparatus_);
  }
  [[nodiscard]] std::vector<bs::anatomy::ProceduralBoneMesh> build_all_scene_meshes(
      bool include_world_placed_garments = true) const;

 private:
  GymApparatusPhysicsState apparatus_{};
  WardrobeSystem wardrobe_{};
  GymnasticMoveId active_move_ = GymnasticMoveId::BarStrictPullUp;
  float move_time_s_ = 0.0f;
};

}  // namespace bs::scene
