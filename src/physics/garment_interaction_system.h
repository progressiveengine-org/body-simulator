// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Interactive Garment World-Lifecycle Physics Engine (`bs::physics`, C++20/C++23).
 *
 * Simulates the complete physical world-space lifecycle of wearable soft garments
 * (one-piece swimsuits, shirts, dresses, shorts, towels, and generic apparel) with
 * coupled 20-joint anatomical rig pose targets and decoupled biofluid/wetting hooks:
 *   1. WornOnBody -> Undressing (4-stage biomechanical peel: shoulder straps ->
 *      torso/chest/waist/hips/groin roll-down with per-vertex body-gap separation
 *      events -> thigh/knee/ankle slide with alternating leg step-out -> ankle
 *      detachment and gravity crumple onto the floor).
 *   2. RestingOnFloor: persistent world-space soft-cloth crumpled pile completely
 *      decoupled from character locomotion, with non-penetrating floor contact,
 *      organic multi-lobe soft folds, smooth outward normals, and wet-floor transfer.
 *   3. PickingUp -> HeldInHand: proximity-gated reach pickup lifting the crumpled
 *      garment from the floor into left or right hand pinch anchors, followed by
 *      multi-threaded XPBD cloth + LRA pendulum draping under gravity and hand inertia.
 *   4. DroppingToFloor: ballistic release/toss with air drag, impact buckling, floor
 *      friction, and soft-cloth crumple settling back to RestingOnFloor.
 *   5. PuttingOn: reverse multi-stage biomechanical dressing sequence from HeldInHand
 *      or nearby RestingOnFloor back to exact WornOnBody rest-conformal geometry.
 *
 * Compiles identically in both BS_EDITION_FULL=1 and BS_EDITION_FULL=0 with zero
 * circular dependencies on ClothWettingSolver or BioFluidSolver.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "physics/swimsuit_strap_kinematics.h"

namespace bs::physics {

// ============================================================================
// 1. Lifecycle States, Archetypes & Coupled Rig Pose Overlay
// ============================================================================

/// Physical world-space lifecycle state of an interactive garment.
enum class GarmentLifecycleState : uint8_t {
  WornOnBody = 0u,
  Undressing = 1u,
  RestingOnFloor = 2u,
  PickingUp = 3u,
  HeldInHand = 4u,
  DroppingToFloor = 5u,
  PuttingOn = 6u,
};

/// Active grasping hand when picking up or carrying a garment.
enum class GarmentHandSide : uint8_t {
  Right = 0u,
  Left = 1u,
};

/// High-level garment cut classification governing peel kinematics and pinch anchors.
enum class GarmentArchetype : uint8_t {
  OnePieceSwimsuit = 0u,
  UpperShirt = 1u,
  Dress = 2u,
  ShortsOrTrousers = 3u,
  TowelOrWrap = 4u,
  GenericGarment = 5u,
};

/// Sub-stages of the 4-phase biomechanical undressing sequence.
enum class UndressStage : uint8_t {
  None = 0u,
  ShoulderStrapPeel = 1u,   // progress_01 in [0.00, 0.26)
  TorsoAndHipRoll = 2u,     // progress_01 in [0.26, 0.60)
  LegSlideAndStepOut = 3u,  // progress_01 in [0.60, 0.84)
  AnkleDropAndCrumple = 4u, // progress_01 in [0.84, 1.00]
};

/// Human-readable ASCII name for `GarmentLifecycleState`.
[[nodiscard]] const char* garment_lifecycle_state_name(GarmentLifecycleState state) noexcept;

/// Human-readable ASCII name for `UndressStage`.
[[nodiscard]] const char* undress_stage_name(UndressStage stage) noexcept;

/// Synchronized 20-joint character rig motion targets exported every frame so arms,
/// hands, torso lean, and step-out legs move in 1:1 lockstep with garment vertices.
struct GarmentActionPoseOverlay {
  std::array<std::array<float, 3>, anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  float pelvis_y_offset_m = 0.0f;
  std::array<float, 3> left_hand_target_world{0.0f, 0.0f, 0.0f};
  std::array<float, 3> right_hand_target_world{0.0f, 0.0f, 0.0f};
  bool upper_body_only_mask = true;
  float overall_blend_weight_01 = 0.0f;
  std::array<float, anatomy::kRigJointCount> joint_blend_weights{};
  GarmentLifecycleState state = GarmentLifecycleState::WornOnBody;
  UndressStage undress_stage = UndressStage::None;
  float action_progress_01 = 0.0f;
};

// ============================================================================
// 2. Decoupled POD Wetting & BioFluid Coupling Records
// ============================================================================

/// Body-to-cloth peeling separation event emitted as fabric lifts off skin during
/// undressing (used to trigger viscoelastic liquid filaments and wet dripping).
struct GarmentPeelSeparationEvent {
  uint32_t cloth_vertex_idx = 0u;
  std::array<float, 3> cloth_world_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> body_contact_world_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> separation_dir{0.0f, -1.0f, 0.0f};
  float gap_m = 0.0f;
  float separation_speed_m_s = 0.0f;
  float peel_progress_01 = 0.0f;
  float normalized_body_height_01 = 0.0f;
  uint8_t is_groin_or_hip_zone = 0u;
  uint8_t stage = 0u;
};

/// Live separating cloth-to-body anchor bridge sample exported for BioFluidSolver
/// viscoelastic filament coupling and ClothWettingSolver Stefan/Laplace adhesion.
struct GarmentPeelBridgeSample {
  uint32_t cloth_vertex_idx = 0u;
  std::array<float, 3> body_anchor_world{0.0f, 0.0f, 0.0f};
  std::array<float, 3> cloth_anchor_world{0.0f, 0.0f, 0.0f};
  std::array<float, 3> relative_velocity_m_s{0.0f, 0.0f, 0.0f};
  float gap_m = 0.0f;
  float local_wetness_hint_01 = 0.0f;
  float peel_progress_01 = 0.0f;
  bool active = false;
};

/// World-space floor wet contact footprint tracked when a wet garment impacts or
/// rests on the floor plane (couples directly to BioFluidSolver floor puddles).
struct FloorWetContactFootprint {
  std::array<float, 3> center_world{0.0f, 0.0f, 0.0f};
  float radius_m = 0.0f;
  float contact_area_m2 = 0.0f;
  float floor_wet_footprint_volume_m3 = 0.0f;
  float delta_transferred_volume_m3 = 0.0f;
  float mean_contact_wetness_01 = 0.0f;
  uint32_t contacting_vertex_count = 0u;
  bool active = false;
};

// ============================================================================
// 3. Configuration & Telemetry
// ============================================================================

/// Physical, timing, and solver parameters for `GarmentInteractionController`.
struct GarmentInteractionConfig {
  float floor_y_m = 0.0f;                  // World floor plane Y elevation (m)
  float floor_clearance_m = 0.0020f;       // Minimum cloth thickness clearance above floor_y (>= 1.5 mm)
  float character_height_m = 1.68f;        // Reference standing stature for knee/ankle/reach scaling (m)
  float gravity_m_s2 = 9.81f;              // Gravitational acceleration magnitude (m/s^2)

  // Lifecycle transition durations (seconds)
  float undress_duration_s = 3.8f;         // Full 4-stage removal sequence duration
  float pickup_duration_s = 1.4f;          // Floor stoop + lift into hand duration
  float put_on_duration_s = 4.2f;          // Full reverse dressing duration
  float drop_release_pose_s = 0.35f;       // Arm follow-through duration on toss/drop
  float pickup_reach_m = 1.15f;            // Default horizontal reach radius to pick up floor garment

  // Multi-threaded cloth physics parameters
  uint32_t num_threads = 0u;               // Worker thread count (0 = automatic, 1 = serial)
  float max_substep_dt_s = 1.0f / 120.0f;  // Internal physics substep cap (s)
  uint32_t jacobi_iterations = 5u;         // Deterministic CSR Jacobi XPBD iterations per substep
  float structural_stiffness = 0.78f;      // 1-ring stretch constraint relaxation weight
  float bend_stiffness = 0.24f;            // 2-ring soft cloth bending weight
  float air_drag_inv_s = 1.65f;            // Aerodynamic velocity damping in air (1/s)
  float floor_friction_inv_s = 22.0f;      // Tangential floor contact friction damping (1/s)
  float floor_restitution = 0.04f;         // Damped cloth-on-floor bounce factor
  float dry_areal_mass_kg_m2 = 0.195f;     // Fabric dry areal density (kg/m^2)
  float wet_floor_transfer_rate_inv_s = 0.45f; // Rate of excess liquid transfer to floor contact
  float max_floor_transfer_fraction = 0.35f;   // Max share of carried water transferred to floor
  float pile_target_height_m = 0.032f;     // Nominal soft-cloth floor pile peak height (12..45 mm)

  // Peel separation event & filament bridge sampling thresholds
  float peel_event_gap_min_m = 0.0020f;    // Minimum skin-to-cloth gap to emit separation event (m)
  float peel_event_gap_max_m = 0.0650f;    // Maximum skin-to-cloth gap for active liquid bridge (m)
  float peel_bridge_min_spacing_m = 0.018f;// Minimum spatial spacing between exported bridges (m)
  uint32_t max_active_peel_bridges = 32u;  // Cap on simultaneous exported peel bridge samples
  uint32_t max_peel_events_per_step = 128u;// Cap on per-step separation event buffer size
};

/// Real-time diagnostic and verification telemetry for `GarmentInteractionController`.
struct GarmentInteractionStats {
  GarmentLifecycleState state = GarmentLifecycleState::WornOnBody;
  UndressStage undress_stage = UndressStage::None;
  GarmentHandSide held_hand = GarmentHandSide::Right;
  float action_progress_01 = 0.0f;
  std::array<float, 3> centroid_world{0.0f, 0.0f, 0.0f};
  std::array<float, 3> aabb_min_world{0.0f, 0.0f, 0.0f};
  std::array<float, 3> aabb_max_world{0.0f, 0.0f, 0.0f};
  float pile_height_m = 0.0f;
  float floor_clearance_min_m = 0.0f;
  float mean_body_gap_m = 0.0f;
  float max_body_gap_m = 0.0f;
  float pendulum_swing_offset_m = 0.0f;
  float pendulum_swing_angle_deg = 0.0f;
  float rms_vertex_speed_m_s = 0.0f;
  float floor_wet_footprint_volume_m3 = 0.0f;
  uint32_t peel_events_last_step = 0u;
  uint64_t total_peel_events_emitted = 0u;
  uint32_t active_peel_bridges = 0u;
  double last_step_ms = 0.0;
};

// ============================================================================
// 4. Interactive Garment World-Lifecycle Controller
// ============================================================================

/// Multi-threaded interactive garment world-lifecycle physics engine and coupled rig
/// pose generator for real-time 60 FPS undressing, floor persistence, pickup,
/// hand-held pendulum carry, tossing/dropping, and putting back on.
class GarmentInteractionController {
 public:
  explicit GarmentInteractionController(const GarmentInteractionConfig& config = {});

  void set_config(const GarmentInteractionConfig& config) noexcept {
    config_ = config;
    thread_count_ = config_.num_threads;
  }
  [[nodiscard]] const GarmentInteractionConfig& config() const noexcept { return config_; }

  /// Updates world floor plane height (m).
  void set_floor_y(float floor_y_m) noexcept { config_.floor_y_m = floor_y_m; }

  /// Sets worker thread mode: 0 = automatic (`bs::default_num_threads`), 1 = serial,
  /// >1 = multi-threaded via `bs::parallel_for_range` (bit-exact with serial 1T).
  void set_thread_count(uint32_t threads) noexcept { thread_count_ = threads; }
  [[nodiscard]] uint32_t thread_count() const noexcept { return thread_count_; }

  /// Attaches a rest-shape worn garment mesh, precomputing CSR 1-ring/2-ring cloth
  /// constraints, incident triangle normal CSR, anatomical zones, and grasp pinch anchors.
  bool attach_garment(
      const anatomy::ProceduralBoneMesh& rest_mesh,
      GarmentArchetype archetype = GarmentArchetype::OnePieceSwimsuit);

  /// Resets garment immediately to WornOnBody conformed to `(char_world_pos, char_yaw_rad)`.
  void reset_to_worn(
      const std::array<float, 3>& char_world_pos = {0.0f, 0.0f, 0.0f},
      float char_yaw_rad = 0.0f);

  /// Feeds optional per-vertex wetness saturation [0..1] (e.g., from ClothWettingSolver)
  /// and optional total carried water volume (m^3) for wet-floor transfer & peel bridges.
  bool set_vertex_wetness_01(
      const std::vector<float>& saturation_01,
      float carried_water_volume_m3 = -1.0f);

  /// Sets explicit carried water volume (m^3) available for wet floor footprint transfer.
  void set_carried_water_volume_m3(float volume_m3) noexcept;

  /// Optional override supplying externally posed world-space worn vertices (e.g. from LBS rig).
  bool set_live_worn_positions_world(const std::vector<std::array<float, 3>>& worn_positions_world);
  void clear_live_worn_positions_world() noexcept { has_live_worn_override_ = false; }

  /// Returns horizontal world-space distance (m) from character to floor garment centroid.
  [[nodiscard]] float distance_to_floor_garment_m(
      const std::array<float, 3>& char_world_pos) const noexcept;

  /// Returns true when the garment is RestingOnFloor and within `reach_m` of `char_world_pos`.
  [[nodiscard]] bool can_pick_up(
      const std::array<float, 3>& char_world_pos,
      float reach_m = 1.15f) const noexcept;

  /// Begins 4-stage biomechanical undressing from WornOnBody -> Undressing -> RestingOnFloor.
  bool begin_undress() noexcept;

  /// Begins floor pickup into the specified hand (requires RestingOnFloor + proximity check).
  bool begin_pickup(GarmentHandSide hand_side = GarmentHandSide::Right);
  bool begin_pickup(
      GarmentHandSide hand_side,
      const std::array<float, 3>& char_world_pos);

  /// Releases held garment with optional throw/toss impulse (m/s) -> DroppingToFloor -> RestingOnFloor.
  bool begin_drop(const std::array<float, 3>& toss_velocity_m_s = {0.0f, 0.0f, 0.0f});

  /// Begins reverse dressing cycle from HeldInHand or nearby RestingOnFloor -> PuttingOn -> WornOnBody.
  bool begin_put_on();
  bool begin_put_on(const std::array<float, 3>& char_world_pos);

  /// Advances garment cloth physics, world-space lifecycle state machine, peel events,
  /// floor wet footprint transfer, smooth normals, and coupled rig pose overlay by `dt_s`.
  void step(
      float dt_s,
      const std::array<float, 3>& char_world_pos,
      float char_yaw_rad,
      const std::array<float, 3>& left_hand_world,
      const std::array<float, 3>& right_hand_world,
      float wet_mass_factor = 1.0f);

  // State & output accessors
  [[nodiscard]] bool is_attached() const noexcept { return nv_ > 0u; }
  [[nodiscard]] size_t vertex_count() const noexcept { return nv_; }
  [[nodiscard]] size_t triangle_count() const noexcept { return nt_; }
  [[nodiscard]] GarmentLifecycleState state() const noexcept { return state_; }
  [[nodiscard]] UndressStage undress_stage() const noexcept { return undress_stage_; }
  [[nodiscard]] GarmentHandSide held_hand() const noexcept { return held_hand_; }
  [[nodiscard]] GarmentArchetype archetype() const noexcept { return archetype_; }
  [[nodiscard]] float action_progress_01() const noexcept { return action_progress_01_; }

  [[nodiscard]] const anatomy::ProceduralBoneMesh& current_mesh() const noexcept {
    return current_mesh_;
  }
  bool write_to_mesh(anatomy::ProceduralBoneMesh& out_mesh) const;

  [[nodiscard]] const GarmentActionPoseOverlay& pose_overlay() const noexcept {
    return pose_overlay_;
  }
  [[nodiscard]] const SwimsuitStrapKinematicsState& strap_kinematics_state() const noexcept {
    return strap_state_;
  }
  [[nodiscard]] const std::vector<uint32_t>& left_strap_edge_indices() const noexcept {
    return left_strap_edge_indices_;
  }
  [[nodiscard]] const std::vector<uint32_t>& right_strap_edge_indices() const noexcept {
    return right_strap_edge_indices_;
  }
  [[nodiscard]] const std::vector<GarmentPeelSeparationEvent>& last_step_peel_events() const noexcept {
    return peel_events_;
  }
  [[nodiscard]] const std::vector<GarmentPeelBridgeSample>& active_peel_bridges() const noexcept {
    return peel_bridges_;
  }
  [[nodiscard]] const FloorWetContactFootprint& floor_wet_footprint() const noexcept {
    return floor_wet_footprint_;
  }
  [[nodiscard]] const std::vector<float>& vertex_body_gap_m() const noexcept {
    return body_gap_m_;
  }
  [[nodiscard]] const std::vector<uint32_t>& pinch_vertex_indices() const noexcept {
    return pinch_vertex_indices_;
  }
  [[nodiscard]] std::array<float, 3> floor_center_world() const noexcept {
    return floor_center_world_;
  }
  [[nodiscard]] std::array<float, 3> pickup_pinch_floor_pos_world() const noexcept {
    return {pickup_pinch_floor_pos_.x, pickup_pinch_floor_pos_.y, pickup_pinch_floor_pos_.z};
  }
  [[nodiscard]] GarmentInteractionStats compute_stats() const noexcept;

 private:
  struct V3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
  };

  template <typename RangeFn>
  void run_parallel_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 64u) const;

  void build_topology_and_zones();
  void compute_pinch_cluster_and_geodesic();
  void compute_crumple_pile_pattern();

  float sample_body_envelope_r(float y_local, float theta, float* out_cz_shift = nullptr) const noexcept;
  void compute_live_garment_grasp_anchors(
      const V3& char_pos,
      float char_yaw_rad,
      bool strap_mode,
      V3& out_left_world,
      V3& out_right_world,
      V3* out_raw_left_strap_world = nullptr,
      V3* out_raw_right_strap_world = nullptr) const noexcept;

  V3 evaluate_undress_local_vertex(size_t idx, float progress_01, float* out_peel_local = nullptr) const noexcept;
  V3 evaluate_crumple_world_target(size_t idx, const V3& pile_center_xz, float pile_yaw_rad) const noexcept;

  void step_worn_on_body(const V3& char_pos, float char_yaw_rad);
  void step_undressing(float dt_s, const V3& char_pos, float char_yaw_rad, float wet_mass_factor);
  void step_resting_on_floor(float dt_s, float wet_mass_factor);
  void step_picking_up(
      float dt_s,
      const V3& left_hand,
      const V3& right_hand,
      float wet_mass_factor);
  void step_held_in_hand(
      float dt_s,
      const V3& left_hand,
      const V3& right_hand,
      float wet_mass_factor);
  void step_dropping_to_floor(float dt_s, float wet_mass_factor);
  void step_putting_on(float dt_s, const V3& char_pos, float char_yaw_rad);
  void finalize_settled_floor_pile(float blend_w, float cap_extra_m);

  void solve_cloth_substep(
      float sub_dt_s,
      bool pin_to_hand,
      const V3& prev_hand_anchor_world,
      const V3& hand_anchor_world,
      float pickup_gather_blend,
      bool guide_to_floor_pile,
      const V3& pile_center_world,
      float pile_yaw_rad,
      float pile_guide_strength,
      float wet_mass_factor);

  void update_peel_events_and_bridges(float dt_s, const V3& char_pos, float char_yaw_rad);
  void update_floor_wet_footprint(float dt_s, float wet_mass_factor);
  void update_pose_overlay(
      const V3& char_pos,
      float char_yaw_rad,
      const V3& left_hand,
      const V3& right_hand);
  void recompute_normals_and_sync_mesh();
  void refresh_bounds_and_speed();

  GarmentInteractionConfig config_{};
  uint32_t thread_count_ = 0u;
  GarmentArchetype archetype_ = GarmentArchetype::OnePieceSwimsuit;
  GarmentLifecycleState state_ = GarmentLifecycleState::WornOnBody;
  UndressStage undress_stage_ = UndressStage::None;
  GarmentHandSide held_hand_ = GarmentHandSide::Right;

  // Attached rest garment geometry & anatomical descriptors
  size_t nv_ = 0u;
  size_t nt_ = 0u;
  anatomy::ProceduralBoneMesh current_mesh_{};
  std::vector<V3> rest_positions_;
  std::vector<V3> rest_normals_;
  std::vector<uint32_t> indices_;
  std::vector<float> vert_area_m2_;
  std::vector<float> vert_u_height_;
  std::vector<float> vert_side_x_;
  std::vector<float> vert_theta_;
  std::vector<float> vert_rest_r_;
  std::vector<uint8_t> is_groin_hip_zone_;
  std::vector<uint8_t> is_pinch_vertex_;
  std::vector<uint32_t> pinch_vertex_indices_;
  std::vector<V3> pinch_local_offsets_;
  std::vector<float> pinch_graph_dist_m_;
  std::vector<float> pinch_gather_weight_;
  std::vector<V3> crumple_local_offsets_;
  std::vector<float> vert_wetness_01_;

  // Precomputed rest azimuthal hip/glute envelope for body-hugging gathered tubular sliding
  static constexpr size_t kAzimuthBins = 32u;
  std::array<float, kAzimuthBins> hip_contour_r_{};
  float hip_center_x_ = 0.0f;
  float hip_center_z_ = 0.0f;

  // Rest bounding metrics
  V3 rest_min_{};
  V3 rest_max_{};
  V3 rest_centroid_{};
  float total_area_m2_ = 0.0f;
  float dry_garment_mass_kg_ = 0.10f;
  float y_bottom_ = 0.76f;
  float y_top_ = 1.44f;
  float y_knee_ = 0.47f;
  float y_ankle_ = 0.09f;
  uint32_t left_strap_rep_idx_ = 0u;
  uint32_t right_strap_rep_idx_ = 0u;
  uint32_t left_waist_rep_idx_ = 0u;
  uint32_t right_waist_rep_idx_ = 0u;
  std::vector<uint32_t> left_strap_edge_indices_;
  std::vector<uint32_t> right_strap_edge_indices_;
  StrapManifoldParams strap_params_{};
  SwimsuitStrapKinematicsState strap_state_{};

  // Deterministic CSR topology (structural 1-ring + soft bending 2-ring + vertex-triangles)
  std::vector<uint32_t> adj_offsets_;
  std::vector<uint32_t> adj_neighbors_;
  std::vector<float> adj_rest_len_;
  std::vector<float> adj_stiffness_;
  std::vector<uint32_t> vert_tri_offsets_;
  std::vector<uint32_t> vert_tri_indices_;

  // Live world-space simulation state & zero-allocation scratch buffers
  std::vector<V3> positions_;
  std::vector<V3> prev_positions_;
  std::vector<V3> velocities_;
  std::vector<V3> normals_;
  std::vector<V3> scratch_positions_;
  std::vector<V3> tri_normals_;
  std::vector<V3> floor_rest_positions_;
  std::vector<V3> pickup_start_positions_;
  std::vector<V3> put_on_start_positions_;
  std::vector<V3> live_worn_override_world_;
  bool has_live_worn_override_ = false;

  // Peel separation tracking buffers
  std::vector<float> body_gap_m_;
  std::vector<float> prev_body_gap_m_;
  std::vector<uint8_t> peel_milestone_mask_;
  std::vector<GarmentPeelSeparationEvent> peel_events_;
  std::vector<GarmentPeelBridgeSample> peel_bridges_;
  uint64_t total_peel_events_emitted_ = 0u;

  // World anchors, timers & kinematics memory
  V3 last_char_world_pos_{0.0f, 0.0f, 0.0f};
  float last_char_yaw_rad_ = 0.0f;
  V3 last_left_hand_world_{0.24f, 0.85f, 0.08f};
  V3 last_right_hand_world_{-0.24f, 0.85f, 0.08f};
  V3 prev_active_hand_world_{-0.24f, 0.85f, 0.08f};
  bool has_prev_hand_world_ = false;

  std::array<float, 3> floor_center_world_{0.0f, 0.0f, 0.0f};
  float floor_pile_yaw_rad_ = 0.0f;
  V3 drop_anchor_world_pos_{0.0f, 0.0f, 0.0f};
  float drop_anchor_yaw_rad_ = 0.0f;
  bool undress_phase4_detached_ = false;
  V3 pickup_pinch_floor_pos_{0.0f, 0.0f, 0.0f};
  V3 last_pickup_anchor_world_{0.0f, 0.0f, 0.0f};
  bool put_on_started_from_floor_ = false;

  float action_elapsed_s_ = 0.0f;
  float action_progress_01_ = 0.0f;
  float drop_release_elapsed_s_ = 0.0f;
  float drop_settle_quiet_s_ = 0.0f;
  float drop_total_elapsed_s_ = 0.0f;
  bool drop_has_impacted_floor_ = false;
  V3 drop_landing_center_xz_{0.0f, 0.0f, 0.0f};
  V3 last_toss_vel_{0.0f, 0.0f, 0.0f};

  // Wetness transfer tracking
  bool has_explicit_carried_water_ = false;
  float explicit_carried_water_m3_ = 0.0f;
  float remaining_transferable_water_m3_ = 0.0f;
  FloorWetContactFootprint floor_wet_footprint_{};

  // Cached per-frame pose overlay & telemetry
  GarmentActionPoseOverlay pose_overlay_{};
  V3 cached_centroid_world_{0.0f, 0.0f, 0.0f};
  V3 cached_aabb_min_{0.0f, 0.0f, 0.0f};
  V3 cached_aabb_max_{0.0f, 0.0f, 0.0f};
  float cached_rms_speed_m_s_ = 0.0f;
  float cached_swing_offset_m_ = 0.0f;
  float cached_swing_angle_deg_ = 0.0f;
  double last_step_ms_ = 0.0;
};

}  // namespace bs::physics
