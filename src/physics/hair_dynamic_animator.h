// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Continuous-State Dynamic Hair Physics Animator (`bs_physics`, C++23).
 *
 * Drives multi-frame head/neck/shoulder/torso kinematic sequences coupled with live world-space
 * Cosserat/XPBD/FTL hair strand dynamics without resetting strand velocities between frames.
 * Key capabilities across all 28 curated hairstyles (ponytails, loose waves, bobs, braids, wisps):
 *   1. Exponential root-to-tip Cosserat rest-curvature bending memory (sleek roots/crown,
 *      supple weighted mid-shaft and tips, dt-invariant across substep rates).
 *   2. Persistent K-nearest intra-lock clump cohesion, inter-strand sliding velocity friction,
 *      and cohesive ponytail bundle centerline transport for silky, unified salon locks.
 *   3. Exact classification of scalp-to-tie bound segments (both split and continuous through-tie
 *      topologies), delicate short face-framing wisps (softly damped 12..22 mm deflection cap),
 *      weighted S-wave ponytail tails, and long loose waves.
 *   4. Anterior facial keep-out ellipsoid (lateral cheek parting around eyes/nose/mouth) paired
 *      with 72x48 rotated head heightfield and neck/clavicle/shoulder/deltoid/chest/back capsules.
 *   5. 100% deterministic Jacobi parallel execution with bit-exact 1T vs 8T parity.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"
#include "physics/hair_body_mesh_collider.h"
#include "physics/hair_xpbd_solver.h"

namespace bs::physics {

/// Curated real-time kinematic showcase clips for dynamic hair and body motion.
enum class HairAnimClip : uint8_t {
  HeadShake = 0u,     // Expressive left-right-left head turn with cervical/thorax follow
  HeadNod = 1u,       // Forward-upward-forward nod with upper-thoracic bow
  HairFlip = 2u,      // Forward dip + diagonal hair toss and graceful upright settle
  WindGust = 3u,      // Subtle idle head turn + natural lateral-posterior cross-wind gust
  TorsoTurn = 4u,     // Full upper-body 3/4 turn with natural head lead/follow and arm swing
  CombinedDemo = 5u,  // 3.0 s choreographed showcase: turn right -> counter-turn left -> nod + breeze -> settle
};

/// Evaluates a C2-smooth anatomical joint trajectory and optional gust wind at `time_s` in `[0, duration_s]`.
struct HairAnimPoseSample {
  std::array<std::array<float, 3>, anatomy::kRigJointCount> joint_euler_deg{};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  std::array<float, 3> extra_wind_mps{0.0f, 0.0f, 0.0f};
};

/// Per-frame diagnostic summary returned by `HairDynamicAnimator::step_and_pose_frame`.
struct HairDynamicFrameStats {
  size_t guide_strands = 0u;
  size_t child_strands = 0u;
  size_t rigid_strands = 0u;
  size_t collision_pushes = 0u;
  float max_length_strain_pct = 0.0f;
  float mean_tip_lag_mm = 0.0f;
  float max_tip_lag_mm = 0.0f;
  double sim_ms = 0.0;
  float max_scalp_bound_drift_mm = 0.0f;
  float mean_clump_spread_mm = 0.0f;
};

/// Parses CLI clip names ("head_shake", "head_nod", "hair_flip", "wind_gust", "torso_turn", "demo").
[[nodiscard]] bool parse_hair_anim_clip(std::string_view token, HairAnimClip& out_clip) noexcept;

/// Canonical human-readable name for a `HairAnimClip`.
[[nodiscard]] const char* hair_anim_clip_name(HairAnimClip clip) noexcept;

/// Evaluates smooth joint Euler angles and dynamic wind envelope for `clip` at `time_s`.
[[nodiscard]] HairAnimPoseSample evaluate_hair_anim_pose(
    HairAnimClip clip,
    float time_s,
    float duration_s) noexcept;

/// Stateful multi-frame hair + skeleton animator preserving world-space strand positions and velocities.
class HairDynamicAnimator {
 public:
  HairDynamicAnimator() = default;

  /// Captures the canonical rest skeleton, builds the rotated 72x48 head/face collider, facial
  /// keep-out envelope and joint-bound body capsules, classifies `Hair_Scalp.hair_curves` into
  /// scalp-bound/wisp/ponytail/loose strands, builds the persistent K-nearest clump neighbor graph,
  /// and binds child locks to their 3 nearest guide strands.
  bool initialize(
      const anatomy::ProceduralSkeleton& rest_skel,
      const anatomy::SkeletonRig& rig,
      const BodyGenome& genome,
      const HairPhysicsParams& base_params = {});

  /// Advances world-space Cosserat/XPBD/FTL hair physics smoothly from `t_prev_s` to `t_curr_s` across
  /// `substeps_per_frame` kinematic substeps, poses `out_skel` at `t_curr_s`, and writes live hair curves
  /// into `out_skel`. Set `rebuild_prism_mesh = true` for OpenGL/GLES raster ribbon parity.
  HairDynamicFrameStats step_and_pose_frame(
      anatomy::ProceduralSkeleton& out_skel,
      float t_prev_s,
      float t_curr_s,
      float duration_s,
      HairAnimClip clip,
      const HairPhysicsParams& user_params = {},
      int substeps_per_frame = 6,
      bool rebuild_prism_mesh = false);

  /// Advanced entry point accepting custom externally supplied start/end poses for unit testing or custom rigs.
  HairDynamicFrameStats step_and_pose_custom(
      anatomy::ProceduralSkeleton& out_skel,
      const HairAnimPoseSample& pose_prev,
      const HairAnimPoseSample& pose_curr,
      float frame_dt_s,
      float sim_time_s,
      const HairPhysicsParams& user_params = {},
      int substeps_per_frame = 6,
      bool rebuild_prism_mesh = false);

  /// Enables or disables K-nearest intra-lock clump cohesion and ponytail bundle coupling (default true).
  void set_clump_cohesion_enabled(bool enabled) noexcept { clump_cohesion_enabled_ = enabled; }
  [[nodiscard]] bool clump_cohesion_enabled() const noexcept { return clump_cohesion_enabled_; }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] size_t guide_count() const noexcept { return guide_states_.size(); }
  [[nodiscard]] size_t ponytail_guide_count() const noexcept { return num_ponytail_guides_; }
  [[nodiscard]] size_t wisp_guide_count() const noexcept { return num_wisp_guides_; }
  [[nodiscard]] size_t loose_guide_count() const noexcept { return num_loose_guides_; }
  [[nodiscard]] size_t total_strand_count() const noexcept { return strands_.size(); }
  [[nodiscard]] const std::vector<HairStrandState>& guide_states() const noexcept { return guide_states_; }

 private:
  enum class StrandClass : uint8_t {
    RigidScalp = 0u,
    FaceWisp = 1u,
    PonytailTail = 2u,
    LooseWave = 3u,
  };

  struct BoundCapsule {
    std::array<float, 3> a_rest{0.0f, 0.0f, 0.0f};
    std::array<float, 3> b_rest{0.0f, 0.0f, 0.0f};
    float radius_m = 0.05f;
    float friction_01 = 0.22f;
    uint8_t joint_a = 2u;
    uint8_t joint_b = 2u;
  };

  struct FacialKeepOut {
    std::array<float, 3> center_local{0.0f, -0.020f, 0.050f};
    std::array<float, 3> radii_m{0.068f, 0.078f, 0.066f};
    float z_min_local = 0.012f;
  };

  struct StrandRec {
    size_t seg_start = 0u;
    size_t seg_count = 0u;
    std::vector<std::array<float, 3>> rest_pts;
    std::vector<float> seg_len;
    std::vector<float> arc_u;
    std::vector<float> free_u;
    float total_len_m = 0.0f;
    float free_len_m = 0.0f;
    float pin_u = 0.0f;
    float side_sign = 1.0f;
    float max_deflection_m = 0.0f;
    float max_seg_radius_m = 0.0001f;
    uint16_t pin_count = 2u;
    StrandClass sclass = StrandClass::RigidScalp;
    bool is_dynamic = false;
    bool is_ponytail_tail = false;
    bool rest_near_face = false;
    int32_t guide_idx = -1;
    std::array<uint32_t, 3> bind_guides{0u, 0u, 0u};
    std::array<float, 3> bind_weights{1.0f, 0.0f, 0.0f};
    uint8_t bind_count = 0u;
  };

  struct GuideNeighbor {
    uint32_t nb_guide = 0u;
    float weight = 0.0f;
    std::vector<uint16_t> nb_node;
    std::vector<float> rest_dist;
  };

  struct GuideSimMeta {
    size_t strand_idx = 0u;
    StrandClass sclass = StrandClass::LooseWave;
    uint16_t pin_count = 2u;
    float free_len_m = 0.1f;
    float side_sign = 1.0f;
    float max_deflection_m = 0.0f;
    float max_seg_radius_m = 0.0001f;
    bool rest_near_face = false;
    std::vector<float> inv_m;
    std::vector<float> free_u;
    std::vector<GuideNeighbor> neighbors;
  };

  static constexpr int kHeadPhi = 72;
  static constexpr int kHeadTheta = 48;
  static constexpr size_t kBundleBins = 16u;

  void build_head_and_body_colliders(const anatomy::ProceduralSkeleton& rest_skel);
  void refit_interior_capsules_for_mesh(const anatomy::ProceduralSkeleton& rest_skel);
  void build_guide_clump_graph();
  void update_world_rig_for_mats(
      const std::array<std::array<float, 16>, anatomy::kRigJointCount>& joint_mats,
      HairCollisionRig& out_rig) const;
  void solve_guides_substep(
      const std::array<float, 16>& m_head,
      const HairCollisionRig& live_rig,
      const HairBodyMeshCollider* live_mesh,
      const HairPhysicsParams& params,
      float sub_dt,
      float t_sub,
      bool calm_settle,
      size_t& out_pushes,
      float& out_max_strain_pct);
  void write_live_curves_to_skeleton(
      anatomy::ProceduralSkeleton& out_skel,
      const std::array<float, 16>& m_head,
      const HairCollisionRig& live_rig,
      const HairBodyMeshCollider* live_mesh,
      float clearance_m,
      bool rebuild_prism_mesh,
      float& out_mean_lag_mm,
      float& out_max_lag_mm,
      float& out_max_scalp_drift_mm,
      float& out_mean_clump_spread_mm) const;

  bool initialized_ = false;
  bool settled_first_frame_ = false;
  bool clump_cohesion_enabled_ = true;
  anatomy::ProceduralSkeleton rest_skel_{};
  anatomy::SkeletonRig rig_{};
  BodyGenome genome_{};
  HairPhysicsParams base_params_{};

  size_t scalp_part_idx_ = 0u;
  bool has_scalp_part_ = false;
  bool has_tie_ring_ = false;
  float h_scale_ = 1.0f;
  std::array<float, 3> tie_center_rest_{0.0f, 0.0f, 0.0f};
  std::array<float, 3> head_center_rest_{0.0f, 1.62f, 0.0f};
  float head_min_radius_m_ = 0.078f;
  FacialKeepOut facial_keepout_{};
  std::vector<float> head_r_grid_;
  std::vector<BoundCapsule> bound_capsules_;
  HairBodyMeshCollider mesh_collider_{};
  HairBodyMeshCollider::PoseSnapshot prev_mesh_snap_{};
  HairBodyMeshCollider::PoseSnapshot curr_mesh_snap_{};
  HairBodyMeshCollider::PoseSnapshot mid_mesh_snap_{};
  HairAnimPoseSample last_pose_curr_{};
  bool has_prev_mesh_snap_ = false;

  std::vector<StrandRec> strands_;
  std::vector<size_t> guide_strand_indices_;
  std::vector<HairStrandState> guide_states_;
  std::vector<GuideSimMeta> guide_meta_;

  bool has_ponytail_bundle_ = false;
  size_t num_ponytail_guides_ = 0u;
  size_t num_wisp_guides_ = 0u;
  size_t num_loose_guides_ = 0u;
  size_t num_child_strands_ = 0u;
  size_t num_rigid_strands_ = 0u;
};

}  // namespace bs::physics
