// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.2: Data-Oriented Multi-Body Structure-of-Arrays (`BodyRegistry`) for Progressive Engine & DriveSim.org.
 *
 * Manages 1..N concurrent adult human bodies (drivers, passengers, pedestrians) in cache-friendly
 * contiguous SoA columns with generational handles (`BodyHandle`) — zero dangling pointers, O(1)
 * spawn/despawn/slot recycling, strict compile- & runtime adult age enforcement (18.0-95.0 years),
 * and tight batch kinematic/spine/self-collision stepping across all active bodies!
 */
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"
#include "physics/spine_and_contact_solver.h"

namespace bs {

struct BodyHandle {
  uint32_t index = 0xFFFFFFFFu;
  uint32_t generation = 0u;
  [[nodiscard]] constexpr bool valid() const noexcept { return index != 0xFFFFFFFFu; }
  [[nodiscard]] constexpr bool operator==(const BodyHandle& o) const noexcept {
    return index == o.index && generation == o.generation;
  }
};

struct BatchStepStats {
  uint32_t active_bodies_stepped = 0u;
  uint32_t total_contacts_resolved = 0u;
  float worst_residual_penetration_mm = 0.0f;
  double elapsed_ms = 0.0;
};

class BodyRegistry {
 public:
  explicit BodyRegistry(uint32_t initial_capacity = 32u);

  /// Spawns a new adult human body (strictly enforces 18.0-95.0 years; returns invalid handle if rejected!).
  [[nodiscard]] BodyHandle spawn(
      const BodyGenome& genome,
      const anatomy::SkeletonRig& rest_rig,
      const std::array<float, 3>& world_pos_m = {0.0f, 0.0f, 0.0f},
      float world_yaw_rad = 0.0f);

  /// Despawns a body and bumps its slot generation so stale handles can never alias recycled slots.
  bool despawn(BodyHandle h) noexcept;

  [[nodiscard]] bool is_alive(BodyHandle h) const noexcept;
  [[nodiscard]] uint32_t active_count() const noexcept { return active_count_; }
  [[nodiscard]] uint32_t capacity() const noexcept { return static_cast<uint32_t>(alive_.size()); }

  /// Sets target 20-joint Euler pose & root orientation for one body.
  bool set_pose(
      BodyHandle h,
      const std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
      const std::array<float, 3>& root_rot_deg = {0.0f, 0.0f, 0.0f}) noexcept;

  /// Sets world-space placement (position + yaw) for DriveSim vehicle seat / pedestrian world transform.
  bool set_world_transform(BodyHandle h, const std::array<float, 3>& pos_m, float yaw_rad) noexcept;

  /// Tight SoA batch kernel: updates 24-vertebra distributed spine kinematics & anatomical capsule
  /// self-collision resolution across ALL active bodies in a single contiguous memory pass!
  BatchStepStats step_all_kinematics_and_collisions(bool enable_collision_guard = true) noexcept;

  // Read-only direct SoA column accessors for zero-copy rendering & physics kernels
  [[nodiscard]] const std::array<std::array<float, 3>, anatomy::kRigJointCount>* joint_euler_deg(BodyHandle h) const noexcept;
  [[nodiscard]] const std::array<std::array<float, 3>, physics::kMobileVertebraCount>* spine24_euler_deg(BodyHandle h) const noexcept;
  [[nodiscard]] float min_clearance_mm(BodyHandle h) const noexcept;
  [[nodiscard]] uint32_t contacts_resolved(BodyHandle h) const noexcept;
  [[nodiscard]] float age_years(BodyHandle h) const noexcept;
  [[nodiscard]] std::array<float, 3> world_position_m(BodyHandle h) const noexcept;

 private:
  [[nodiscard]] bool check_handle(BodyHandle h) const noexcept {
    return h.index < alive_.size() && alive_[h.index] != 0u && generations_[h.index] == h.generation;
  }

  uint32_t active_count_ = 0u;
  std::vector<uint32_t> free_slots_;

  // Contiguous Structure-of-Arrays (SoA) columns
  std::vector<uint8_t> alive_;
  std::vector<uint32_t> generations_;
  std::vector<BiologicalSex> sex_;
  std::vector<float> age_years_;
  std::vector<float> height_m_;
  std::vector<float> bmi_;
  std::vector<std::array<float, 3>> world_pos_m_;
  std::vector<float> world_yaw_rad_;
  std::vector<anatomy::SkeletonRig> rest_rigs_;
  std::vector<std::array<float, 3>> root_rot_deg_;
  std::vector<std::array<std::array<float, 3>, anatomy::kRigJointCount>> joint_euler_deg_;
  std::vector<std::array<std::array<float, 3>, physics::kMobileVertebraCount>> spine24_euler_deg_;
  std::vector<float> min_clearance_mm_;
  std::vector<uint32_t> contacts_resolved_;
};

}  // namespace bs
