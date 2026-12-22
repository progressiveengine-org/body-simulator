// SPDX-License-Identifier: AGPL-3.0-only
#include "core/body_registry.h"

#include <algorithm>
#include <chrono>

#include "core/invariants.h"

namespace bs {

BodyRegistry::BodyRegistry(uint32_t initial_capacity) {
  const size_t cap = std::max<size_t>(1u, initial_capacity);
  alive_.reserve(cap);
  generations_.reserve(cap);
  sex_.reserve(cap);
  age_years_.reserve(cap);
  height_m_.reserve(cap);
  bmi_.reserve(cap);
  world_pos_m_.reserve(cap);
  world_yaw_rad_.reserve(cap);
  rest_rigs_.reserve(cap);
  root_rot_deg_.reserve(cap);
  joint_euler_deg_.reserve(cap);
  spine24_euler_deg_.reserve(cap);
  min_clearance_mm_.reserve(cap);
  contacts_resolved_.reserve(cap);
}

BodyHandle BodyRegistry::spawn(
    const BodyGenome& genome,
    const anatomy::SkeletonRig& rest_rig,
    const std::array<float, 3>& world_pos_m,
    float world_yaw_rad) {
  // Hard invariant: adults ONLY (18.0 - 95.0 years) in both CENSORED and FULL editions!
  if (!is_valid_adult_age(genome.age_years)) {
    return BodyHandle{};
  }
  if (genome.height_m < 1.30 || genome.height_m > 2.30) {
    return BodyHandle{};
  }

  const auto compute_bmi = [](const BodyGenome& g) -> float {
    const float smmi = static_cast<float>(std::clamp(g.metabolic.skeletal_muscle_mass_index, 4.0, 16.0));
    const float bf   = static_cast<float>(std::clamp(g.metabolic.body_fat_fraction, 0.04, 0.60));
    const float ffm_bmi = 12.6f + 0.55f * smmi;  // ~17.2 kg/m^2 lean mass index at smmi=8.4
    return std::clamp(ffm_bmi / (1.0f - bf), 15.0f, 48.0f);
  };
  const float derived_bmi = compute_bmi(genome);

  uint32_t slot = 0u;
  if (!free_slots_.empty()) {
    slot = free_slots_.back();
    free_slots_.pop_back();
    alive_[slot] = 1u;
  } else {
    slot = static_cast<uint32_t>(alive_.size());
    alive_.push_back(1u);
    generations_.push_back(1u);
    sex_.push_back(genome.sex);
    age_years_.push_back(static_cast<float>(genome.age_years));
    height_m_.push_back(static_cast<float>(genome.height_m));
    bmi_.push_back(derived_bmi);
    world_pos_m_.push_back(world_pos_m);
    world_yaw_rad_.push_back(world_yaw_rad);
    rest_rigs_.push_back(rest_rig);
    root_rot_deg_.push_back({0.0f, 0.0f, 0.0f});
    joint_euler_deg_.push_back({});
    spine24_euler_deg_.push_back({});
    min_clearance_mm_.push_back(100.0f);
    contacts_resolved_.push_back(0u);
    ++active_count_;
    return BodyHandle{slot, generations_[slot]};
  }

  sex_[slot] = genome.sex;
  age_years_[slot] = static_cast<float>(genome.age_years);
  height_m_[slot] = static_cast<float>(genome.height_m);
  bmi_[slot] = derived_bmi;
  world_pos_m_[slot] = world_pos_m;
  world_yaw_rad_[slot] = world_yaw_rad;
  rest_rigs_[slot] = rest_rig;
  root_rot_deg_[slot] = {0.0f, 0.0f, 0.0f};
  for (auto& v : joint_euler_deg_[slot]) v = {0.0f, 0.0f, 0.0f};
  for (auto& v : spine24_euler_deg_[slot]) v = {0.0f, 0.0f, 0.0f};
  min_clearance_mm_[slot] = 100.0f;
  contacts_resolved_[slot] = 0u;
  ++active_count_;
  return BodyHandle{slot, generations_[slot]};
}

bool BodyRegistry::despawn(BodyHandle h) noexcept {
  if (!check_handle(h)) return false;
  alive_[h.index] = 0u;
  generations_[h.index] += 1u;
  free_slots_.push_back(h.index);
  if (active_count_ > 0u) --active_count_;
  return true;
}

bool BodyRegistry::is_alive(BodyHandle h) const noexcept {
  return check_handle(h);
}

bool BodyRegistry::set_pose(
    BodyHandle h,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg) noexcept {
  if (!check_handle(h)) return false;
  joint_euler_deg_[h.index] = joint_euler_deg;
  root_rot_deg_[h.index] = root_rot_deg;
  return true;
}

bool BodyRegistry::set_world_transform(BodyHandle h, const std::array<float, 3>& pos_m, float yaw_rad) noexcept {
  if (!check_handle(h)) return false;
  world_pos_m_[h.index] = pos_m;
  world_yaw_rad_[h.index] = yaw_rad;
  return true;
}

BatchStepStats BodyRegistry::step_all_kinematics_and_collisions(bool enable_collision_guard) noexcept {
  const auto t0 = std::chrono::steady_clock::now();
  BatchStepStats st{};
  const size_t n = alive_.size();
  for (size_t i = 0u; i < n; ++i) {
    if (alive_[i] == 0u) continue;
    ++st.active_bodies_stepped;

    if (enable_collision_guard) {
      physics::BodyCollisionOptions copts{};
      copts.bmi = bmi_[i];
      copts.max_iterations = 24u;
      const auto crep = physics::solve_body_self_collisions(
          rest_rigs_[i], joint_euler_deg_[i], root_rot_deg_[i], copts);
      min_clearance_mm_[i] = crep.min_clearance_after_mm;
      contacts_resolved_[i] = crep.contacts_resolved;
      st.total_contacts_resolved += crep.contacts_resolved;
      st.worst_residual_penetration_mm = std::max(st.worst_residual_penetration_mm, crep.max_penetration_after_mm);
    } else {
      min_clearance_mm_[i] = 100.0f;
      contacts_resolved_[i] = 0u;
    }

    BodyGenome g_tmp{};
    g_tmp.age_years = age_years_[i];
    g_tmp.height_m = height_m_[i];
    g_tmp.sex = sex_[i];
    const auto sp = physics::solve_distributed_spine_24(
        rest_rigs_[i], joint_euler_deg_[i], root_rot_deg_[i], {0.0f, 0.0f, 0.0f}, &g_tmp);
    for (uint32_t k = 0u; k < physics::kMobileVertebraCount; ++k) {
      spine24_euler_deg_[i][k] = sp.segments[k].local_euler_deg;
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return st;
}

const std::array<std::array<float, 3>, anatomy::kRigJointCount>* BodyRegistry::joint_euler_deg(BodyHandle h) const noexcept {
  return check_handle(h) ? &joint_euler_deg_[h.index] : nullptr;
}

const std::array<std::array<float, 3>, physics::kMobileVertebraCount>* BodyRegistry::spine24_euler_deg(BodyHandle h) const noexcept {
  return check_handle(h) ? &spine24_euler_deg_[h.index] : nullptr;
}

float BodyRegistry::min_clearance_mm(BodyHandle h) const noexcept {
  return check_handle(h) ? min_clearance_mm_[h.index] : 0.0f;
}

uint32_t BodyRegistry::contacts_resolved(BodyHandle h) const noexcept {
  return check_handle(h) ? contacts_resolved_[h.index] : 0u;
}

float BodyRegistry::age_years(BodyHandle h) const noexcept {
  return check_handle(h) ? age_years_[h.index] : 0.0f;
}

std::array<float, 3> BodyRegistry::world_position_m(BodyHandle h) const noexcept {
  return check_handle(h) ? world_pos_m_[h.index] : std::array<float, 3>{0.0f, 0.0f, 0.0f};
}

}  // namespace bs
