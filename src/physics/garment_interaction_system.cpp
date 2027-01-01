// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/garment_interaction_system.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physics {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRadToDeg = 180.0f / kPi;
constexpr float kWaterDensityKgM3 = 998.0f;

// Note: Intentionally no unary minus operator on vector types (repo convention).
template <typename V> inline V add3(const V& a, const V& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
template <typename V> inline V sub3(const V& a, const V& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
template <typename V> inline V mul3(const V& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
template <typename V> inline float dot3(const V& a, const V& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <typename V> inline V cross3(const V& a, const V& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <typename V> inline float len_sq3(const V& a) noexcept { return dot3(a, a); }
template <typename V> inline float len3(const V& a) noexcept { const float d2 = len_sq3(a); return (d2 > 0.0f) ? std::sqrt(d2) : 0.0f; }
template <typename V> inline V norm3(const V& a, const V& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1.0e-7f) ? mul3(a, 1.0f / l) : fb;
}
template <typename V> inline V lerp3(const V& a, const V& b, float t) noexcept {
  const float u = std::clamp(t, 0.0f, 1.0f);
  return {a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u};
}
template <typename V> inline std::array<float, 3> to_arr3(const V& v) noexcept { return {v.x, v.y, v.z}; }

inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float finite_or(float v, float fb) noexcept { return std::isfinite(v) ? v : fb; }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1.0e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline float smootherstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1.0e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
inline float bell_pulse(float p, float a, float peak, float b) noexcept {
  if (p <= a || p >= b) return 0.0f;
  return (p <= peak) ? smootherstep01(a, peak, p) : (1.0f - smootherstep01(peak, b, p));
}
template <typename V> inline V sanitize_arr3(const std::array<float, 3>& a, const V& fb = {}) noexcept {
  return {finite_or(a[0], fb.x), finite_or(a[1], fb.y), finite_or(a[2], fb.z)};
}
template <typename V> inline V local_to_world_v(const V& loc, const V& orig, float yaw) noexcept {
  const float cy = std::cos(yaw), sy = std::sin(yaw);
  return {orig.x + loc.x * cy + loc.z * sy, orig.y + loc.y, orig.z - loc.x * sy + loc.z * cy};
}
template <typename V> inline V local_dir_to_world_v(const V& d, float yaw) noexcept {
  const float cy = std::cos(yaw), sy = std::sin(yaw);
  return {d.x * cy + d.z * sy, d.y, 0.0f - d.x * sy + d.z * cy};
}
inline uint64_t pack_edge_u64(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}
inline size_t jidx(anatomy::RigJointId id) noexcept { return static_cast<size_t>(id); }

struct RomBounds { std::array<float, 3> lo, hi; };
constexpr std::array<RomBounds, anatomy::kRigJointCount> kJointRomDeg = {{
    {{-180.f, -180.f, -180.f}, {180.f, 180.f, 180.f}}, {{-25.f, -20.f, -25.f}, {50.f, 20.f, 25.f}},
    {{-20.f, -35.f, -25.f}, {35.f, 35.f, 25.f}},       {{-40.f, -45.f, -35.f}, {45.f, 45.f, 35.f}},
    {{-25.f, -40.f, -18.f}, {25.f, 40.f, 18.f}},       {{0.f, -8.f, -5.f}, {38.f, 8.f, 5.f}},
    {{-15.f, -20.f, -12.f}, {15.f, 20.f, 28.f}},       {{-15.f, -20.f, -28.f}, {15.f, 20.f, 12.f}},
    {{-165.f, -70.f, -10.f}, {50.f, 85.f, 165.f}},     {{-165.f, -85.f, -165.f}, {50.f, 70.f, 10.f}},
    {{-145.f, -85.f, -8.f}, {0.f, 85.f, 8.f}},         {{-145.f, -85.f, -8.f}, {0.f, 85.f, 8.f}},
    {{-75.f, -20.f, -30.f}, {70.f, 20.f, 25.f}},       {{-75.f, -20.f, -25.f}, {70.f, 20.f, 30.f}},
    {{-130.f, -45.f, -18.f}, {25.f, 45.f, 60.f}},      {{-130.f, -45.f, -60.f}, {25.f, 45.f, 18.f}},
    {{0.f, -15.f, -4.f}, {145.f, 15.f, 4.f}},          {{0.f, -15.f, -4.f}, {145.f, 15.f, 4.f}},
    {{-38.f, -20.f, -25.f}, {50.f, 20.f, 25.f}},       {{-38.f, -20.f, -25.f}, {50.f, 20.f, 25.f}},
}};

void clamp_overlay_to_rom(GarmentActionPoseOverlay& ov) noexcept {
  for (size_t j = 0u; j < anatomy::kRigJointCount; ++j) {
    for (size_t a = 0u; a < 3u; ++a) {
      ov.joint_euler_deg[j][a] = clampf(finite_or(ov.joint_euler_deg[j][a], 0.0f),
                                        kJointRomDeg[j].lo[a], kJointRomDeg[j].hi[a]);
    }
    ov.joint_blend_weights[j] = clamp01(finite_or(ov.joint_blend_weights[j], 0.0f));
  }
  for (size_t a = 0u; a < 3u; ++a) ov.root_rot_deg[a] = clampf(finite_or(ov.root_rot_deg[a], 0.0f), -45.0f, 45.0f);
  ov.pelvis_y_offset_m = clampf(finite_or(ov.pelvis_y_offset_m, 0.0f), -0.45f, 0.15f);
  ov.overall_blend_weight_01 = clamp01(finite_or(ov.overall_blend_weight_01, 0.0f));
}

}  // namespace

// ============================================================================
// Enum Converters, Construction & Parallel Dispatch
// ============================================================================

const char* garment_lifecycle_state_name(GarmentLifecycleState state) noexcept {
  switch (state) {
    case GarmentLifecycleState::WornOnBody: return "WornOnBody";
    case GarmentLifecycleState::Undressing: return "Undressing";
    case GarmentLifecycleState::RestingOnFloor: return "RestingOnFloor";
    case GarmentLifecycleState::PickingUp: return "PickingUp";
    case GarmentLifecycleState::HeldInHand: return "HeldInHand";
    case GarmentLifecycleState::DroppingToFloor: return "DroppingToFloor";
    case GarmentLifecycleState::PuttingOn: return "PuttingOn";
  }
  return "Unknown";
}

const char* undress_stage_name(UndressStage stage) noexcept {
  switch (stage) {
    case UndressStage::None: return "None";
    case UndressStage::ShoulderStrapPeel: return "ShoulderStrapPeel";
    case UndressStage::TorsoAndHipRoll: return "TorsoAndHipRoll";
    case UndressStage::LegSlideAndStepOut: return "LegSlideAndStepOut";
    case UndressStage::AnkleDropAndCrumple: return "AnkleDropAndCrumple";
  }
  return "Unknown";
}

GarmentInteractionController::GarmentInteractionController(const GarmentInteractionConfig& config)
    : config_(config) {
  config_.floor_clearance_m = std::max(config_.floor_clearance_m, 0.0015f);
  config_.undress_duration_s = std::max(config_.undress_duration_s, 0.25f);
  config_.pickup_duration_s = std::max(config_.pickup_duration_s, 0.20f);
  config_.put_on_duration_s = std::max(config_.put_on_duration_s, 0.25f);
  config_.max_substep_dt_s = clampf(config_.max_substep_dt_s, 0.001f, 0.02f);
}

template <typename RangeFn>
void GarmentInteractionController::run_parallel_range(
    size_t begin, size_t end, RangeFn&& fn, size_t min_chunk) const {
  if (end <= begin) return;
  if (thread_count_ == 1u || (end - begin) <= min_chunk) { fn(begin, end); return; }
  bs::parallel_for_range(begin, end, std::forward<RangeFn>(fn), min_chunk);
}

// ============================================================================
// Garment Attachment & Deterministic CSR Topology Precomputation
// ============================================================================

bool GarmentInteractionController::attach_garment(
    const anatomy::ProceduralBoneMesh& rest_mesh, GarmentArchetype archetype) {
  if (rest_mesh.positions.size() < 9u || (rest_mesh.positions.size() % 3u) != 0u ||
      rest_mesh.indices.size() < 3u || (rest_mesh.indices.size() % 3u) != 0u) return false;
  const size_t nv = rest_mesh.positions.size() / 3u, nt = rest_mesh.indices.size() / 3u;
  for (float c : rest_mesh.positions) if (!std::isfinite(c)) return false;
  for (uint32_t idx : rest_mesh.indices) if (idx >= nv) return false;

  nv_ = nv; nt_ = nt; archetype_ = archetype; current_mesh_ = rest_mesh; indices_ = rest_mesh.indices;
  rest_positions_.resize(nv_); rest_normals_.resize(nv_);
  for (size_t i = 0u; i < nv_; ++i) {
    const size_t o = i * 3u;
    rest_positions_[i] = {rest_mesh.positions[o], rest_mesh.positions[o + 1u], rest_mesh.positions[o + 2u]};
    rest_normals_[i] = (rest_mesh.normals.size() == nv_ * 3u)
                           ? norm3(V3{finite_or(rest_mesh.normals[o], 0.0f),
                                      finite_or(rest_mesh.normals[o + 1u], 1.0f),
                                      finite_or(rest_mesh.normals[o + 2u], 0.0f)})
                           : V3{0.0f, 1.0f, 0.0f};
  }

  build_topology_and_zones();
  compute_pinch_cluster_and_geodesic();
  compute_crumple_pile_pattern();

  positions_.assign(nv_, V3{}); prev_positions_.assign(nv_, V3{}); velocities_.assign(nv_, V3{});
  normals_.assign(nv_, V3{0.0f, 1.0f, 0.0f}); scratch_positions_.assign(nv_, V3{});
  tri_normals_.assign(nt_, V3{0.0f, 1.0f, 0.0f}); floor_rest_positions_.assign(nv_, V3{});
  pickup_start_positions_.assign(nv_, V3{}); put_on_start_positions_.assign(nv_, V3{});
  live_worn_override_world_.clear(); has_live_worn_override_ = false;
  vert_wetness_01_.assign(nv_, 0.0f); body_gap_m_.assign(nv_, 0.0f); prev_body_gap_m_.assign(nv_, 0.0f);
  peel_milestone_mask_.assign(nv_, 0u); peel_events_.clear(); peel_bridges_.clear();
  total_peel_events_emitted_ = 0u;

  if (rest_mesh.normals.size() != nv_ * 3u) {
    positions_ = rest_positions_; recompute_normals_and_sync_mesh(); rest_normals_ = normals_;
  }
  reset_to_worn({0.0f, 0.0f, 0.0f}, 0.0f);
  return true;
}

void GarmentInteractionController::build_topology_and_zones() {
  rest_min_ = {1.0e9f, 1.0e9f, 1.0e9f}; rest_max_ = {-1.0e9f, -1.0e9f, -1.0e9f};
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (const V3& p : rest_positions_) {
    rest_min_ = {std::min(rest_min_.x, p.x), std::min(rest_min_.y, p.y), std::min(rest_min_.z, p.z)};
    rest_max_ = {std::max(rest_max_.x, p.x), std::max(rest_max_.y, p.y), std::max(rest_max_.z, p.z)};
    sx += static_cast<double>(p.x); sy += static_cast<double>(p.y); sz += static_cast<double>(p.z);
  }
  const double inv_nv = 1.0 / static_cast<double>(nv_);
  rest_centroid_ = {static_cast<float>(sx * inv_nv), static_cast<float>(sy * inv_nv), static_cast<float>(sz * inv_nv)};

  y_bottom_ = rest_min_.y; y_top_ = rest_max_.y;
  const float span_h = std::max(y_top_ - y_bottom_, 0.08f);
  const float half_w = std::max(0.5f * (rest_max_.x - rest_min_.x), 0.05f);
  const float h_char = std::max(config_.character_height_m, 1.20f);
  y_ankle_ = config_.floor_y_m + 0.055f * h_char;
  y_knee_ = std::max(y_ankle_ + 0.12f, std::min(y_bottom_ - 0.06f, config_.floor_y_m + 0.28f * h_char));

  vert_area_m2_.assign(nv_, 0.0f); vert_u_height_.resize(nv_); vert_side_x_.resize(nv_);
  vert_theta_.resize(nv_); vert_rest_r_.resize(nv_); is_groin_hip_zone_.resize(nv_);

  std::vector<uint32_t> tri_counts(nv_, 0u);
  constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
  struct SharedEdge { uint32_t opp0 = kNone, opp1 = kNone; };
  std::unordered_map<uint64_t, SharedEdge> edge_map;
  edge_map.reserve(nt_ * 2u);

  double area_acc = 0.0;
  for (size_t t = 0u; t < nt_; ++t) {
    const uint32_t i0 = indices_[t * 3u], i1 = indices_[t * 3u + 1u], i2 = indices_[t * 3u + 2u];
    ++tri_counts[i0]; ++tri_counts[i1]; ++tri_counts[i2];
    const float ta = 0.5f * len3(cross3(sub3(rest_positions_[i1], rest_positions_[i0]),
                                        sub3(rest_positions_[i2], rest_positions_[i0])));
    area_acc += static_cast<double>(ta);
    const float share = ta / 3.0f;
    vert_area_m2_[i0] += share; vert_area_m2_[i1] += share; vert_area_m2_[i2] += share;
    auto reg = [&](uint32_t a, uint32_t b, uint32_t opp) {
      if (a == b) return;
      auto& r = edge_map[pack_edge_u64(a, b)];
      if (r.opp0 == kNone) r.opp0 = opp; else if (r.opp1 == kNone && r.opp0 != opp) r.opp1 = opp;
    };
    reg(i0, i1, i2); reg(i1, i2, i0); reg(i2, i0, i1);
  }
  total_area_m2_ = static_cast<float>(std::max(area_acc, 1.0e-4));
  dry_garment_mass_kg_ = std::max(total_area_m2_ * config_.dry_areal_mass_kg_m2, 0.025f);

  vert_tri_offsets_.assign(nv_ + 1u, 0u);
  for (size_t i = 0u; i < nv_; ++i) vert_tri_offsets_[i + 1u] = vert_tri_offsets_[i] + tri_counts[i];
  vert_tri_indices_.assign(vert_tri_offsets_[nv_], 0u);
  std::vector<uint32_t> tri_cursor = vert_tri_offsets_;
  for (size_t t = 0u; t < nt_; ++t) {
    for (size_t c = 0u; c < 3u; ++c) vert_tri_indices_[tri_cursor[indices_[t * 3u + c]]++] = static_cast<uint32_t>(t);
  }

  struct EdgeEntry { uint32_t nb; float rest_len; float stiffness; };
  std::vector<std::vector<EdgeEntry>> adj_lists(nv_);
  const float k_struct = clampf(config_.structural_stiffness, 0.1f, 1.0f);
  const float k_bend = clampf(config_.bend_stiffness, 0.02f, 0.6f);
  auto add_pair = [&](uint32_t a, uint32_t b, float stiff) {
    if (a == b) return;
    const float l0 = len3(sub3(rest_positions_[b], rest_positions_[a]));
    if (l0 < 1.0e-5f) return;
    adj_lists[a].push_back({b, l0, stiff}); adj_lists[b].push_back({a, l0, stiff});
  };
  for (const auto& kv : edge_map) {
    add_pair(static_cast<uint32_t>(kv.first >> 32u), static_cast<uint32_t>(kv.first & 0xFFFFFFFFu), k_struct);
    if (kv.second.opp0 != kNone && kv.second.opp1 != kNone) add_pair(kv.second.opp0, kv.second.opp1, k_bend);
  }

  adj_offsets_.assign(nv_ + 1u, 0u);
  size_t total_adj = 0u;
  for (size_t i = 0u; i < nv_; ++i) {
    auto& lst = adj_lists[i];
    std::sort(lst.begin(), lst.end(), [](const EdgeEntry& a, const EdgeEntry& b) {
      return (a.nb != b.nb) ? (a.nb < b.nb) : (a.stiffness > b.stiffness);
    });
    size_t out_n = 0u;
    for (size_t k = 0u; k < lst.size(); ++k) if (out_n == 0u || lst[k].nb != lst[out_n - 1u].nb) lst[out_n++] = lst[k];
    lst.resize(out_n); total_adj += out_n; adj_offsets_[i + 1u] = static_cast<uint32_t>(total_adj);
  }
  adj_neighbors_.resize(total_adj); adj_rest_len_.resize(total_adj); adj_stiffness_.resize(total_adj);
  for (size_t i = 0u; i < nv_; ++i) {
    const uint32_t base = adj_offsets_[i];
    for (size_t k = 0u; k < adj_lists[i].size(); ++k) {
      adj_neighbors_[base + k] = adj_lists[i][k].nb;
      adj_rest_len_[base + k] = adj_lists[i][k].rest_len;
      adj_stiffness_[base + k] = adj_lists[i][k].stiffness;
    }
  }

  // Precompute azimuthal hip/pelvis cross-section center and 32-bin outer contour from rest fit.
  double hcx = 0.0, hcz = 0.0;
  size_t hip_cnt = 0u;
  const float hip_u_lo = (archetype_ == GarmentArchetype::ShortsOrTrousers) ? 0.20f : 0.12f;
  const float hip_u_hi = (archetype_ == GarmentArchetype::ShortsOrTrousers) ? 0.72f : 0.42f;
  for (size_t i = 0u; i < nv_; ++i) {
    const float u = clamp01((rest_positions_[i].y - y_bottom_) / span_h);
    if (u >= hip_u_lo && u <= hip_u_hi) {
      hcx += static_cast<double>(rest_positions_[i].x);
      hcz += static_cast<double>(rest_positions_[i].z);
      ++hip_cnt;
    }
  }
  hip_center_x_ = (hip_cnt >= 8u) ? static_cast<float>(hcx / static_cast<double>(hip_cnt)) : rest_centroid_.x;
  hip_center_z_ = (hip_cnt >= 8u) ? static_cast<float>(hcz / static_cast<double>(hip_cnt)) : rest_centroid_.z;
  hip_contour_r_.fill(0.0f);
  std::array<uint8_t, kAzimuthBins> bin_ok{};

  float best_ls = -1.0e9f, best_rs = -1.0e9f, best_lw = -1.0e9f, best_rw = -1.0e9f;
  left_strap_rep_idx_ = right_strap_rep_idx_ = left_waist_rep_idx_ = right_waist_rep_idx_ = 0u;
  const float groin_cut = (archetype_ == GarmentArchetype::ShortsOrTrousers) ? 0.55f : 0.38f;
  for (size_t i = 0u; i < nv_; ++i) {
    const V3& p = rest_positions_[i];
    const float u = clamp01((p.y - y_bottom_) / span_h);
    const float dx = p.x - hip_center_x_, dz = p.z - hip_center_z_;
    const float side = clampf(dx / half_w, -1.0f, 1.0f);
    const float th = std::atan2(dx, dz);
    const float rr = std::sqrt(dx * dx + dz * dz);
    vert_u_height_[i] = u; vert_side_x_[i] = side;
    vert_theta_[i] = th; vert_rest_r_[i] = rr;
    is_groin_hip_zone_[i] = (u <= groin_cut) ? 1u : 0u;

    if (u >= hip_u_lo && u <= hip_u_hi) {
      const float bf = ((th + kPi) / (2.0f * kPi)) * static_cast<float>(kAzimuthBins);
      const size_t bi = static_cast<size_t>(std::clamp(static_cast<int>(std::floor(bf)),
                                                       0, static_cast<int>(kAzimuthBins) - 1));
      hip_contour_r_[bi] = std::max(hip_contour_r_[bi], rr);
      bin_ok[bi] = 1u;
    }

    const float wp = 1.0f - std::fabs(u - 0.55f);
    if (side >= 0.0f && (u * 2.0f + side * 0.8f) > best_ls) { best_ls = u * 2.0f + side * 0.8f; left_strap_rep_idx_ = static_cast<uint32_t>(i); }
    if (side <= 0.0f && (u * 2.0f - side * 0.8f) > best_rs) { best_rs = u * 2.0f - side * 0.8f; right_strap_rep_idx_ = static_cast<uint32_t>(i); }
    if (side >= 0.0f && (wp * 1.5f + side) > best_lw) { best_lw = wp * 1.5f + side; left_waist_rep_idx_ = static_cast<uint32_t>(i); }
    if (side <= 0.0f && (wp * 1.5f - side) > best_rw) { best_rw = wp * 1.5f - side; right_waist_rep_idx_ = static_cast<uint32_t>(i); }
  }

  for (size_t b = 0u; b < kAzimuthBins; ++b) {
    if (bin_ok[b]) continue;
    float r_fill = half_w * 0.82f;
    for (size_t step = 1u; step < kAzimuthBins; ++step) {
      const size_t bp = (b + step) % kAzimuthBins;
      const size_t bm = (b + kAzimuthBins - step) % kAzimuthBins;
      if (bin_ok[bp] && bin_ok[bm]) { r_fill = 0.5f * (hip_contour_r_[bp] + hip_contour_r_[bm]); break; }
      if (bin_ok[bp]) { r_fill = hip_contour_r_[bp]; break; }
      if (bin_ok[bm]) { r_fill = hip_contour_r_[bm]; break; }
    }
    hip_contour_r_[b] = r_fill;
  }
  for (int sp = 0; sp < 3; ++sp) {
    std::array<float, kAzimuthBins> sm{};
    for (size_t b = 0u; b < kAzimuthBins; ++b) {
      const size_t bm = (b + kAzimuthBins - 1u) % kAzimuthBins;
      const size_t bp = (b + 1u) % kAzimuthBins;
      sm[b] = std::max(0.055f, 0.50f * hip_contour_r_[b] + 0.25f * (hip_contour_r_[bm] + hip_contour_r_[bp]));
    }
    hip_contour_r_ = sm;
  }
}

void GarmentInteractionController::compute_pinch_cluster_and_geodesic() {
  const float pinch_u = (archetype_ == GarmentArchetype::ShortsOrTrousers) ? 0.88f : 0.68f;
  const V3 grasp_ref{rest_centroid_.x, y_bottom_ + (y_top_ - y_bottom_) * pinch_u, rest_max_.z};
  std::vector<std::pair<float, uint32_t>> scored;
  scored.reserve(nv_);
  for (size_t i = 0u; i < nv_; ++i) scored.push_back({len_sq3(sub3(rest_positions_[i], grasp_ref)), static_cast<uint32_t>(i)});
  const size_t k_pinch = std::min<size_t>(nv_, 10u);
  std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k_pinch), scored.end(),
                    [](const auto& a, const auto& b) { return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second); });

  pinch_vertex_indices_.clear(); pinch_vertex_indices_.reserve(k_pinch); is_pinch_vertex_.assign(nv_, 0u);
  V3 pinch_mean{};
  for (size_t k = 0u; k < k_pinch; ++k) {
    const uint32_t idx = scored[k].second;
    pinch_vertex_indices_.push_back(idx); is_pinch_vertex_[idx] = 1u; pinch_mean = add3(pinch_mean, rest_positions_[idx]);
  }
  if (k_pinch > 0u) pinch_mean = mul3(pinch_mean, 1.0f / static_cast<float>(k_pinch));

  pinch_local_offsets_.assign(nv_, V3{});
  for (uint32_t idx : pinch_vertex_indices_) {
    const V3 d = sub3(rest_positions_[idx], pinch_mean);
    const float l = len3(d);
    pinch_local_offsets_[idx] = (l > 0.018f) ? mul3(d, 0.018f / l) : d;
  }

  pinch_graph_dist_m_.assign(nv_, std::numeric_limits<float>::infinity());
  using QNode = std::pair<float, uint32_t>;
  std::priority_queue<QNode, std::vector<QNode>, std::greater<QNode>> pq;
  for (uint32_t idx : pinch_vertex_indices_) { pinch_graph_dist_m_[idx] = 0.0f; pq.push({0.0f, idx}); }
  const float struct_thresh = config_.structural_stiffness * 0.65f;
  while (!pq.empty()) {
    const auto [dist_u, u] = pq.top(); pq.pop();
    if (dist_u > pinch_graph_dist_m_[u] + 1.0e-6f) continue;
    for (uint32_t e = adj_offsets_[u]; e < adj_offsets_[u + 1u]; ++e) {
      if (adj_stiffness_[e] < struct_thresh) continue;
      const uint32_t v = adj_neighbors_[e];
      const float nd = dist_u + adj_rest_len_[e];
      if (nd < pinch_graph_dist_m_[v]) { pinch_graph_dist_m_[v] = nd; pq.push({nd, v}); }
    }
  }
  // Broad Gaussian multi-vertex drape gather weights (r = 55 mm) for spike-free floor pickup.
  pinch_gather_weight_.assign(nv_, 0.0f);
  constexpr float kGatherSigmaM = 0.055f;
  const float inv_2sig2 = 0.5f / (kGatherSigmaM * kGatherSigmaM);
  for (size_t i = 0u; i < nv_; ++i) {
    if (!std::isfinite(pinch_graph_dist_m_[i])) pinch_graph_dist_m_[i] = len3(sub3(rest_positions_[i], pinch_mean));
    if (is_pinch_vertex_[i] == 0u) {
      pinch_graph_dist_m_[i] = std::max(pinch_graph_dist_m_[i], 0.018f);
      const float d = pinch_graph_dist_m_[i];
      const float gw = std::exp(0.0f - d * d * inv_2sig2);
      pinch_gather_weight_[i] = (gw > 0.025f) ? gw : 0.0f;
    } else {
      pinch_gather_weight_[i] = 1.0f;
    }
  }
}

void GarmentInteractionController::compute_crumple_pile_pattern() {
  crumple_local_offsets_.resize(nv_);
  const float w = std::max(rest_max_.x - rest_min_.x, 0.14f);
  const float h = std::max(rest_max_.y - rest_min_.y, 0.18f);
  const float d = std::max(rest_max_.z - rest_min_.z, 0.08f);
  const float pile_peak = clampf(config_.pile_target_height_m, 0.014f, 0.042f);
  const float clearance = std::max(config_.floor_clearance_m, 0.0018f);

  for (size_t i = 0u; i < nv_; ++i) {
    const V3& p = rest_positions_[i];
    const float u = vert_u_height_[i], theta = vert_theta_[i];
    const float dx = p.x - rest_centroid_.x, dz = p.z - rest_centroid_.z;
    const float ply_s = clampf(dz / std::max(0.5f * d, 0.02f), -1.0f, 1.0f);

    float fold_z = 0.0f, fold_x = 0.0f, layer_y = 0.0f;
    if (u <= 0.52f) {
      const float ul = u / 0.52f;
      fold_z = (ul - 0.5f) * (0.44f * h);
      fold_x = 0.03f * w * std::sin(kPi * ul);
    } else {
      const float uh = (u - 0.52f) / 0.48f;
      fold_z = (0.22f - 0.36f * uh) * h;
      fold_x = 0.045f * w * std::sin(kPi * uh + 0.35f);
      layer_y = 0.40f * pile_peak * smootherstep01(0.50f, 0.68f, u);
    }
    const float lobe = 0.78f + 0.14f * std::sin(3.0f * theta + 0.65f) + 0.07f * std::cos(5.0f * theta - 0.9f);
    const float px = dx * lobe + fold_x + 0.055f * w * ply_s;
    const float pz = fold_z + 0.09f * d * std::cos(2.0f * theta + 1.1f * u);
    const float ply_y = 0.25f * pile_peak * (0.5f + 0.5f * ply_s);
    const float ridge_y = 0.30f * pile_peak * (0.55f * (0.5f + 0.5f * std::sin(4.0f * theta + 3.2f * u)) +
                                               0.45f * (0.5f + 0.5f * std::cos(3.0f * theta - 2.1f * u)));
    crumple_local_offsets_[i] = {px, clearance + clampf(layer_y + ply_y + ridge_y, 0.0f, pile_peak), pz};
  }
}

// ============================================================================
// State Reset, Wetness Feed, Proximity Gate & Lifecycle Triggers
// ============================================================================

void GarmentInteractionController::reset_to_worn(
    const std::array<float, 3>& char_world_pos, float char_yaw_rad) {
  if (!is_attached()) return;
  last_char_world_pos_ = sanitize_arr3<V3>(char_world_pos);
  last_char_yaw_rad_ = finite_or(char_yaw_rad, 0.0f);
  state_ = GarmentLifecycleState::WornOnBody; undress_stage_ = UndressStage::None;
  action_elapsed_s_ = action_progress_01_ = 0.0f;
  drop_release_elapsed_s_ = drop_settle_quiet_s_ = drop_total_elapsed_s_ = 0.0f;
  drop_has_impacted_floor_ = undress_phase4_detached_ = has_prev_hand_world_ = false;
  std::fill(velocities_.begin(), velocities_.end(), V3{});
  std::fill(body_gap_m_.begin(), body_gap_m_.end(), 0.0f);
  std::fill(prev_body_gap_m_.begin(), prev_body_gap_m_.end(), 0.0f);
  std::fill(peel_milestone_mask_.begin(), peel_milestone_mask_.end(), 0u);
  peel_events_.clear(); peel_bridges_.clear(); total_peel_events_emitted_ = 0u;
  floor_wet_footprint_ = FloorWetContactFootprint{};

  step_worn_on_body(last_char_world_pos_, last_char_yaw_rad_);
  prev_positions_ = positions_;
  recompute_normals_and_sync_mesh();
  refresh_bounds_and_speed();
  update_pose_overlay(last_char_world_pos_, last_char_yaw_rad_, last_left_hand_world_, last_right_hand_world_);
}

bool GarmentInteractionController::set_vertex_wetness_01(
    const std::vector<float>& saturation_01, float carried_water_volume_m3) {
  if (!is_attached() || saturation_01.size() != nv_) return false;
  for (size_t i = 0u; i < nv_; ++i) vert_wetness_01_[i] = clamp01(finite_or(saturation_01[i], 0.0f));
  if (carried_water_volume_m3 >= 0.0f && std::isfinite(carried_water_volume_m3)) {
    set_carried_water_volume_m3(carried_water_volume_m3);
  }
  return true;
}

void GarmentInteractionController::set_carried_water_volume_m3(float volume_m3) noexcept {
  const float v = std::max(0.0f, finite_or(volume_m3, 0.0f));
  has_explicit_carried_water_ = true; explicit_carried_water_m3_ = v;
  remaining_transferable_water_m3_ = v * clamp01(config_.max_floor_transfer_fraction);
}

bool GarmentInteractionController::set_live_worn_positions_world(
    const std::vector<std::array<float, 3>>& worn_positions_world) {
  if (!is_attached() || worn_positions_world.size() != nv_) return false;
  live_worn_override_world_.resize(nv_);
  for (size_t i = 0u; i < nv_; ++i) live_worn_override_world_[i] = sanitize_arr3<V3>(worn_positions_world[i]);
  has_live_worn_override_ = true;
  return true;
}

float GarmentInteractionController::distance_to_floor_garment_m(
    const std::array<float, 3>& char_world_pos) const noexcept {
  if (!is_attached()) return std::numeric_limits<float>::infinity();
  const float dx = finite_or(char_world_pos[0], 0.0f) - floor_center_world_[0];
  const float dz = finite_or(char_world_pos[2], 0.0f) - floor_center_world_[2];
  return std::sqrt(dx * dx + dz * dz);
}

bool GarmentInteractionController::can_pick_up(
    const std::array<float, 3>& char_world_pos, float reach_m) const noexcept {
  if (!is_attached() || state_ != GarmentLifecycleState::RestingOnFloor) return false;
  const float r = std::max(0.0f, finite_or(reach_m, config_.pickup_reach_m));
  const float dy = std::fabs(finite_or(char_world_pos[1], config_.floor_y_m) - floor_center_world_[1]);
  return (distance_to_floor_garment_m(char_world_pos) <= r) && (dy <= r + 0.55f);
}

bool GarmentInteractionController::begin_undress() noexcept {
  if (!is_attached() || state_ != GarmentLifecycleState::WornOnBody) return false;
  state_ = GarmentLifecycleState::Undressing; undress_stage_ = UndressStage::ShoulderStrapPeel;
  action_elapsed_s_ = action_progress_01_ = 0.0f; undress_phase4_detached_ = false;
  std::fill(body_gap_m_.begin(), body_gap_m_.end(), 0.0f);
  std::fill(prev_body_gap_m_.begin(), prev_body_gap_m_.end(), 0.0f);
  std::fill(peel_milestone_mask_.begin(), peel_milestone_mask_.end(), 0u);
  peel_events_.clear(); peel_bridges_.clear(); floor_wet_footprint_ = FloorWetContactFootprint{};
  return true;
}

bool GarmentInteractionController::begin_pickup(GarmentHandSide hand_side) {
  return begin_pickup(hand_side, to_arr3(last_char_world_pos_));
}

bool GarmentInteractionController::begin_pickup(
    GarmentHandSide hand_side, const std::array<float, 3>& char_world_pos) {
  if (!can_pick_up(char_world_pos, config_.pickup_reach_m)) return false;
  held_hand_ = hand_side; state_ = GarmentLifecycleState::PickingUp; undress_stage_ = UndressStage::None;
  action_elapsed_s_ = action_progress_01_ = 0.0f; pickup_start_positions_ = positions_;

  V3 p_sum{};
  for (uint32_t idx : pinch_vertex_indices_) p_sum = add3(p_sum, positions_[idx]);
  if (!pinch_vertex_indices_.empty()) {
    const V3 m = mul3(p_sum, 1.0f / static_cast<float>(pinch_vertex_indices_.size()));
    pickup_pinch_floor_pos_ = {m.x, std::max(m.y, config_.floor_y_m + 0.020f), m.z};
  } else {
    pickup_pinch_floor_pos_ = {floor_center_world_[0], config_.floor_y_m + 0.025f, floor_center_world_[2]};
  }
  last_pickup_anchor_world_ = pickup_pinch_floor_pos_;
  has_prev_hand_world_ = false; floor_wet_footprint_.active = false;
  return true;
}

bool GarmentInteractionController::begin_drop(const std::array<float, 3>& toss_velocity_m_s) {
  if (!is_attached()) return false;
  if (state_ != GarmentLifecycleState::HeldInHand &&
      !(state_ == GarmentLifecycleState::PickingUp && action_progress_01_ >= 0.48f)) return false;

  const V3 toss = sanitize_arr3<V3>(toss_velocity_m_s);
  last_toss_vel_ = toss;
  const float toss_speed = len3(toss);

  // Decompose current cloth velocity into bulk momentum + internal relative flutter.
  double vx_sum = 0.0, vy_sum = 0.0, vz_sum = 0.0;
  for (const V3& v : velocities_) { vx_sum += v.x; vy_sum += v.y; vz_sum += v.z; }
  const double inv_nv = 1.0 / static_cast<double>(nv_);
  const V3 v_mean{static_cast<float>(vx_sum * inv_nv), static_cast<float>(vy_sum * inv_nv),
                  static_cast<float>(vz_sum * inv_nv)};

  const float throw_blend = (toss_speed > 1.0e-4f) ? clamp01(toss_speed / 0.35f) : 0.0f;
  const V3 toss_dir = norm3(toss, {0.0f, 1.0f, 0.0f});
  const V3 v_bulk_base = lerp3(v_mean, mul3(toss_dir, std::max(0.0f, dot3(v_mean, toss_dir))), throw_blend);
  const float rel_keep = 1.0f - 0.55f * throw_blend;

  for (size_t i = 0u; i < nv_; ++i) {
    const V3 v_rel = sub3(velocities_[i], v_mean);
    const float u = vert_u_height_[i], spin_mod = 1.0f + 0.12f * (u - 0.5f);
    velocities_[i] = {v_bulk_base.x + v_rel.x * rel_keep + toss.x * spin_mod,
                      v_bulk_base.y + v_rel.y * rel_keep + toss.y + 0.06f * toss_speed * (u - 0.5f),
                      v_bulk_base.z + v_rel.z * rel_keep + toss.z * spin_mod};
  }

  state_ = GarmentLifecycleState::DroppingToFloor; undress_stage_ = UndressStage::None;
  action_elapsed_s_ = action_progress_01_ = drop_release_elapsed_s_ = drop_settle_quiet_s_ = drop_total_elapsed_s_ = 0.0f;
  drop_has_impacted_floor_ = false; floor_pile_yaw_rad_ = last_char_yaw_rad_;
  drop_landing_center_xz_ = {cached_centroid_world_.x, config_.floor_y_m, cached_centroid_world_.z};
  return true;
}

bool GarmentInteractionController::begin_put_on() { return begin_put_on(to_arr3(last_char_world_pos_)); }

bool GarmentInteractionController::begin_put_on(const std::array<float, 3>& char_world_pos) {
  if (!is_attached()) return false;
  const bool from_hand = (state_ == GarmentLifecycleState::HeldInHand);
  const bool from_floor = can_pick_up(char_world_pos, config_.pickup_reach_m);
  if (!from_hand && !from_floor) return false;
  put_on_start_positions_ = positions_; put_on_started_from_floor_ = from_floor;
  state_ = GarmentLifecycleState::PuttingOn; undress_stage_ = UndressStage::None;
  action_elapsed_s_ = action_progress_01_ = 0.0f;
  peel_events_.clear(); peel_bridges_.clear(); floor_wet_footprint_.active = false;
  return true;
}

// ============================================================================
// Biomechanical Undress / Reverse-PutOn Kinematic Manifold
// ============================================================================

float GarmentInteractionController::sample_body_envelope_r(
    float y_local, float theta, float* out_cz_shift) const noexcept {
  const float u_bin = ((theta + kPi) / (2.0f * kPi)) * static_cast<float>(kAzimuthBins) - 0.5f;
  const int b_raw = static_cast<int>(std::floor(u_bin)), n_bins = static_cast<int>(kAzimuthBins);
  const float frac = u_bin - static_cast<float>(b_raw);
  const size_t b0 = static_cast<size_t>(((b_raw % n_bins) + n_bins) % n_bins), b1 = (b0 + 1u) % kAzimuthBins;
  const float r_hip = hip_contour_r_[b0] * (1.0f - frac) + hip_contour_r_[b1] * frac;
  const float y_hip = y_bottom_ + 0.24f * std::max(y_top_ - y_bottom_, 0.10f);
  const float leg_t = clamp01((y_hip - y_local) / std::max(y_hip - y_ankle_, 0.24f));
  const float st = std::sin(theta), ct = std::cos(theta);
  const float lat_scale = 1.00f - 0.28f * smootherstep01(0.04f, 0.96f, leg_t);
  const float ap_scale = 1.00f - 0.36f * smootherstep01(0.00f, 0.92f, leg_t) -
                         0.13f * clamp01(0.0f - ct) * smoothstep01(0.06f, 0.30f, leg_t);
  if (out_cz_shift != nullptr) *out_cz_shift = 0.012f * smootherstep01(0.08f, 0.42f, leg_t);
  return std::max(0.045f, r_hip * (st * st * lat_scale + ct * ct * ap_scale));
}

void GarmentInteractionController::compute_live_garment_grasp_anchors(
    const V3& char_pos, float char_yaw_rad, bool strap_mode,
    V3& out_left_world, V3& out_right_world) const noexcept {
  if (nv_ == 0u || positions_.size() != nv_) {
    out_left_world = last_left_hand_world_; out_right_world = last_right_hand_world_; return;
  }
  const float cy = std::cos(char_yaw_rad), sy = std::sin(char_yaw_rad);
  const float rim_y_cut = (cached_aabb_max_.y - char_pos.y) - 0.048f;
  double lx_s = 0.0, ly_s = 0.0, lz_s = 0.0, lw_s = 0.0;
  double rx_s = 0.0, ry_s = 0.0, rz_s = 0.0, rw_s = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    const float dx = positions_[i].x - char_pos.x, ly = positions_[i].y - char_pos.y, dz = positions_[i].z - char_pos.z;
    const float lx = dx * cy - dz * sy, lz = dx * sy + dz * cy;
    const float u = vert_u_height_[i], side = vert_side_x_[i];
    if (strap_mode) {
      if (u < 0.72f) continue;
      const float w_u = (u - 0.70f) * (u - 0.70f) * (lz >= -0.02f ? 1.4f : 0.45f);
      if (side >= 0.22f && lx > 0.035f) {
        const float w = w_u * (0.4f + side); lx_s += lx * w; ly_s += ly * w; lz_s += lz * w; lw_s += w;
      } else if (side <= -0.22f && lx < -0.035f) {
        const float w = w_u * (0.4f - side); rx_s += lx * w; ry_s += ly * w; rz_s += lz * w; rw_s += w;
      }
    } else {
      if (ly < rim_y_cut) continue;
      const float lat_w = (lz >= -0.06f && lz <= 0.09f) ? 1.0f : 0.25f;
      if (lx > 0.045f) {
        const float w = lx * lx * lat_w; lx_s += lx * w; ly_s += ly * w; lz_s += lz * w; lw_s += w;
      } else if (lx < -0.045f) {
        const float w = lx * lx * lat_w; rx_s += lx * w; ry_s += ly * w; rz_s += lz * w; rw_s += w;
      }
    }
  }
  const float lat_pad = strap_mode ? 0.012f : 0.014f, fwd_pad = strap_mode ? 0.014f : 0.008f;
  out_left_world = (lw_s > 1.0e-7)
                       ? local_to_world_v(V3{static_cast<float>(lx_s / lw_s) + lat_pad, static_cast<float>(ly_s / lw_s),
                                             static_cast<float>(lz_s / lw_s) + fwd_pad}, char_pos, char_yaw_rad)
                       : positions_[strap_mode ? left_strap_rep_idx_ : left_waist_rep_idx_];
  out_right_world = (rw_s > 1.0e-7)
                        ? local_to_world_v(V3{static_cast<float>(rx_s / rw_s) - lat_pad, static_cast<float>(ry_s / rw_s),
                                              static_cast<float>(rz_s / rw_s) + fwd_pad}, char_pos, char_yaw_rad)
                        : positions_[strap_mode ? right_strap_rep_idx_ : right_waist_rep_idx_];
}

GarmentInteractionController::V3 GarmentInteractionController::evaluate_undress_local_vertex(
    size_t idx, float progress_01, float* out_peel_local) const noexcept {
  const float p = clamp01(progress_01);
  const V3 p0 = rest_positions_[idx];
  const float u = vert_u_height_[idx], side = vert_side_x_[idx], theta = vert_theta_[idx];
  const float rx = std::sin(theta), rz = std::cos(theta);
  const float hs = (archetype_ == GarmentArchetype::ShortsOrTrousers) ? 0.0f : 1.0f;
  const float span_h = std::max(y_top_ - y_bottom_, 0.10f), y_hip = y_bottom_ + 0.24f * span_h;

  // Phase 1 (0.00..0.26): bilateral shoulder strap peel over deltoids onto upper chest.
  const float t1_lat = smootherstep01(0.00f, 0.15f, p), t1_drop = smootherstep01(0.09f, 0.26f, p);
  const float w_strap = hs * smoothstep01(0.60f, 0.90f, u);
  float x = p0.x + std::tanh(side * 2.2f) * (0.054f * std::sin(kPi * t1_lat) + 0.020f * t1_drop) * w_strap;
  float y = p0.y + 0.008f * std::sin(kPi * t1_lat) * w_strap - 0.145f * t1_drop * w_strap;
  float z = p0.z + rz * (0.014f * std::sin(kPi * t1_lat) + 0.010f * t1_drop) * w_strap;

  // Phase 2 (0.26..0.60): 3D gathered tubular fabric band (72-112 mm vertical height) with organic
  // stacked circumferential pleats hugging the hip & upper-thigh contour (+3..+12 mm outside skin!).
  const float t2 = smootherstep01(0.26f, 0.60f, p);
  const float peel_local = (p > 0.26f) ? clamp01((u - (1.03f - 1.19f * t2)) / 0.25f) : (0.35f * t1_lat * w_strap);
  if (out_peel_local != nullptr) *out_peel_local = peel_local;

  const float ridge_u = 0.5f + 0.5f * std::cos(5.0f * kPi * u + 1.2f * std::sin(2.0f * theta));
  // Smoothly separate outer torso/hip shell vertices from the medial crotch gusset strip (`r < 55 mm`).
  const float r_rest = vert_rest_r_[idx], w_outer = smoothstep01(0.032f, 0.088f, r_rest);
  const float dx0 = p0.x - hip_center_x_, dz0 = p0.z - hip_center_z_;
  if (t2 > 0.0f) {
    const float band_h = clampf(0.145f * span_h, 0.072f, 0.098f);
    const float y_hi = y_top_ - 0.145f * hs, y_lo_top = std::max(y_knee_ + 0.20f, y_bottom_ + 0.01f);
    const float y_band_bot = (y_hi + (y_lo_top - y_hi) * t2) - band_h;
    const float y_wave = (0.0068f * std::sin(3.0f * theta + 1.6f * t2) + 0.0042f * std::cos(5.0f * theta - 2.4f * u)) * w_outer;
    y += ((y_band_bot + band_h * u + y_wave) - y) * peel_local;

    float cz_shift = 0.0f;
    const float r_env = sample_body_envelope_r(y, theta, &cz_shift);
    const float w_below_hip = smoothstep01(y_hip + 0.16f, y_hip - 0.02f, y);
    const float r_body = std::max(r_rest, r_env * 0.88f) * (1.0f - w_below_hip) + r_env * w_below_hip;
    const float pleat_th = 0.5f + 0.5f * std::sin(6.0f * theta + 2.4f * u + 1.0f * t2);
    const float r_band = r_body + 0.0030f + 0.0052f * ridge_u + 0.0026f * pleat_th + 0.0030f * std::sin(kPi * peel_local);
    const float x_band = (hip_center_x_ + dx0 * 0.96f) * (1.0f - w_outer) + (hip_center_x_ + rx * r_band) * w_outer;
    const float z_band = hip_center_z_ + cz_shift * w_below_hip + (dz0 * 0.96f) * (1.0f - w_outer) + (rz * r_band) * w_outer;
    x += (x_band - x) * peel_local; z += (z_band - z) * peel_local;
  }

  // Phase 3 (0.60..0.84): slide gathered tubular cuff down thighs -> knees -> ankles + step-out.
  if (p > 0.60f) {
    const float t3_s = smootherstep01(0.60f, 0.74f, p);
    const float t3_l = smootherstep01(0.72f, 0.78f, p), t3_r = smootherstep01(0.78f, 0.84f, p);
    const float band_h_ank = clampf(0.105f * span_h, 0.056f, 0.072f);
    y += (((y_ankle_ + 0.020f) + band_h_ank * u + 0.007f * std::sin(3.0f * theta + 2.2f * u) * w_outer) - y) * t3_s;

    float cz_shift = 0.0f;
    const float r_env_leg = sample_body_envelope_r(y, theta, &cz_shift);
    const float step_rel = smoothstep01(-0.10f, 0.20f, side) * t3_l + (1.0f - smoothstep01(-0.10f, 0.20f, side)) * t3_r;
    const float pleat_leg = 0.5f + 0.5f * std::sin(5.0f * theta + 2.0f * u);
    const float r_leg = r_env_leg + (0.0035f + 0.0050f * ridge_u + 0.0025f * pleat_leg) * (1.0f - 0.35f * step_rel);
    const float z_step = 0.074f * (0.5f * t3_l + 0.5f * t3_r);
    const float x_leg = (hip_center_x_ + dx0 * 0.80f) * (1.0f - w_outer) + (hip_center_x_ + rx * r_leg) * w_outer;
    const float z_leg = hip_center_z_ + cz_shift + z_step + (dz0 * 0.78f) * (1.0f - w_outer) + (rz * r_leg) * w_outer;
    x += (x_leg - x) * t3_s; z += (z_leg - z) * t3_s; y -= 0.022f * step_rel;
  }

  return {x, std::max(y, config_.floor_y_m + std::max(config_.floor_clearance_m, 0.0018f)), z};
}

GarmentInteractionController::V3 GarmentInteractionController::evaluate_crumple_world_target(
    size_t idx, const V3& pile_center_xz, float pile_yaw_rad) const noexcept {
  const V3& off = crumple_local_offsets_[idx];
  const float cy = std::cos(pile_yaw_rad), sy = std::sin(pile_yaw_rad);
  return {pile_center_xz.x + off.x * cy + off.z * sy, config_.floor_y_m + off.y,
          pile_center_xz.z - off.x * sy + off.z * cy};
}

void GarmentInteractionController::finalize_settled_floor_pile(float blend_w, float cap_extra_m) {
  const float floor_min = config_.floor_y_m + std::max(config_.floor_clearance_m, 0.0018f);
  const float floor_cap = config_.floor_y_m + std::max(config_.pile_target_height_m + cap_extra_m, 0.045f);
  double sx = 0.0, sz = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    const V3 target = evaluate_crumple_world_target(i, drop_landing_center_xz_, floor_pile_yaw_rad_);
    positions_[i].y = clampf(blend_w * positions_[i].y + (1.0f - blend_w) * target.y, floor_min, floor_cap);
    prev_positions_[i] = positions_[i];
    velocities_[i] = {};
    sx += static_cast<double>(positions_[i].x); sz += static_cast<double>(positions_[i].z);
  }
  const double inv = 1.0 / static_cast<double>(nv_);
  floor_center_world_ = {static_cast<float>(sx * inv), config_.floor_y_m, static_cast<float>(sz * inv)};
  floor_rest_positions_ = positions_;
  state_ = GarmentLifecycleState::RestingOnFloor;
  undress_stage_ = UndressStage::None;
  action_progress_01_ = 1.0f;
}

// ============================================================================
// Main Real-Time Step & Per-State Physics Evaluators
// ============================================================================

void GarmentInteractionController::step(
    float dt_s, const std::array<float, 3>& char_world_pos, float char_yaw_rad,
    const std::array<float, 3>& left_hand_world, const std::array<float, 3>& right_hand_world,
    float wet_mass_factor) {
  if (!is_attached() || !std::isfinite(dt_s) || dt_s <= 0.0f) return;
  const auto t_start = std::chrono::steady_clock::now();

  const float clamped_dt = clampf(dt_s, 1.0e-5f, 0.10f);
  last_char_world_pos_ = sanitize_arr3<V3>(char_world_pos, last_char_world_pos_);
  last_char_yaw_rad_ = finite_or(char_yaw_rad, last_char_yaw_rad_);
  last_left_hand_world_ = sanitize_arr3<V3>(left_hand_world, last_left_hand_world_);
  last_right_hand_world_ = sanitize_arr3<V3>(right_hand_world, last_right_hand_world_);
  const float wet_mf = clampf(finite_or(wet_mass_factor, 1.0f), 0.75f, 4.0f);

  peel_events_.clear(); floor_wet_footprint_.delta_transferred_volume_m3 = 0.0f;
  if (!has_explicit_carried_water_) {
    const float inf_vol = (std::max(0.0f, wet_mf - 1.0f) * dry_garment_mass_kg_ / kWaterDensityKgM3) *
                          clamp01(config_.max_floor_transfer_fraction);
    remaining_transferable_water_m3_ = std::max(0.0f, inf_vol - floor_wet_footprint_.floor_wet_footprint_volume_m3);
  }

  switch (state_) {
    case GarmentLifecycleState::WornOnBody: step_worn_on_body(last_char_world_pos_, last_char_yaw_rad_); break;
    case GarmentLifecycleState::Undressing: step_undressing(clamped_dt, last_char_world_pos_, last_char_yaw_rad_, wet_mf); break;
    case GarmentLifecycleState::RestingOnFloor: step_resting_on_floor(clamped_dt, wet_mf); break;
    case GarmentLifecycleState::PickingUp: step_picking_up(clamped_dt, last_left_hand_world_, last_right_hand_world_, wet_mf); break;
    case GarmentLifecycleState::HeldInHand: step_held_in_hand(clamped_dt, last_left_hand_world_, last_right_hand_world_, wet_mf); break;
    case GarmentLifecycleState::DroppingToFloor: step_dropping_to_floor(clamped_dt, wet_mf); break;
    case GarmentLifecycleState::PuttingOn: step_putting_on(clamped_dt, last_char_world_pos_, last_char_yaw_rad_); break;
  }

  recompute_normals_and_sync_mesh();
  refresh_bounds_and_speed();
  update_pose_overlay(last_char_world_pos_, last_char_yaw_rad_, last_left_hand_world_, last_right_hand_world_);
  last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
}

void GarmentInteractionController::step_worn_on_body(const V3& char_pos, float char_yaw_rad) {
  undress_stage_ = UndressStage::None; action_progress_01_ = 0.0f; peel_bridges_.clear();
  run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      positions_[i] = prev_positions_[i] =
          has_live_worn_override_ ? live_worn_override_world_[i] : local_to_world_v(rest_positions_[i], char_pos, char_yaw_rad);
      velocities_[i] = {}; body_gap_m_[i] = prev_body_gap_m_[i] = 0.0f;
    }
  }, 64u);
}

void GarmentInteractionController::step_undressing(
    float dt_s, const V3& char_pos, float char_yaw_rad, float wet_mass_factor) {
  action_elapsed_s_ += dt_s;
  const float prev_prog = action_progress_01_;
  action_progress_01_ = clamp01(action_elapsed_s_ / config_.undress_duration_s);

  if (action_progress_01_ < 0.26f) undress_stage_ = UndressStage::ShoulderStrapPeel;
  else if (action_progress_01_ < 0.60f) undress_stage_ = UndressStage::TorsoAndHipRoll;
  else if (action_progress_01_ < 0.84f) undress_stage_ = UndressStage::LegSlideAndStepOut;
  else undress_stage_ = UndressStage::AnkleDropAndCrumple;

  if (action_progress_01_ < 0.84f) {
    const float inv_dt = 1.0f / std::max(dt_s, 1.0e-4f);
    run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        const V3 prev_p = positions_[i];
        const V3 w = local_to_world_v(evaluate_undress_local_vertex(i, action_progress_01_), char_pos, char_yaw_rad);
        prev_positions_[i] = prev_p; positions_[i] = w;
        velocities_[i] = (prev_prog > 0.0f)
                             ? V3{clampf((w.x - prev_p.x) * inv_dt, -1.5f, 1.5f),
                                  clampf((w.y - prev_p.y) * inv_dt, -1.5f, 1.5f),
                                  clampf((w.z - prev_p.z) * inv_dt, -1.5f, 1.5f)} : V3{};
      }
    }, 64u);
    update_peel_events_and_bridges(dt_s, char_pos, char_yaw_rad);
    return;
  }

  if (!undress_phase4_detached_) {
    undress_phase4_detached_ = true; drop_anchor_world_pos_ = char_pos;
    drop_anchor_yaw_rad_ = floor_pile_yaw_rad_ = char_yaw_rad;
    double sx = 0.0, sz = 0.0;
    for (const V3& p : positions_) { sx += p.x; sz += p.z; }
    const double inv = 1.0 / static_cast<double>(nv_);
    drop_landing_center_xz_ = {static_cast<float>(sx * inv), config_.floor_y_m, static_cast<float>(sz * inv)};
    peel_bridges_.clear();
  }

  const float pile_guide = 0.35f + 0.65f * smootherstep01(0.84f, 1.00f, action_progress_01_);
  const uint32_t substeps = std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(dt_s / config_.max_substep_dt_s)));
  const float sub_dt = dt_s / static_cast<float>(substeps);
  for (uint32_t s = 0u; s < substeps; ++s) {
    solve_cloth_substep(sub_dt, false, V3{}, V3{}, 0.0f, true, drop_landing_center_xz_, floor_pile_yaw_rad_,
                        pile_guide, wet_mass_factor);
  }
  update_floor_wet_footprint(dt_s, wet_mass_factor);
  if (action_progress_01_ >= 1.0f) {
    finalize_settled_floor_pile(0.55f, 0.012f);
    update_floor_wet_footprint(dt_s, wet_mass_factor);
  }
}

void GarmentInteractionController::step_resting_on_floor(float dt_s, float wet_mass_factor) {
  undress_stage_ = UndressStage::None; peel_bridges_.clear();
  run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) { positions_[i] = prev_positions_[i] = floor_rest_positions_[i]; velocities_[i] = {}; }
  }, 64u);
  update_floor_wet_footprint(dt_s, wet_mass_factor);
}

void GarmentInteractionController::step_picking_up(
    float dt_s, const V3& left_hand, const V3& right_hand, float wet_mass_factor) {
  action_elapsed_s_ += dt_s; action_progress_01_ = clamp01(action_elapsed_s_ / config_.pickup_duration_s);
  undress_stage_ = UndressStage::None; peel_bridges_.clear();
  const V3 active_hand = (held_hand_ == GarmentHandSide::Left) ? left_hand : right_hand;

  if (action_progress_01_ < 0.44f) {
    const float gather = smootherstep01(0.30f, 0.44f, action_progress_01_);
    run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        V3 p = pickup_start_positions_[i];
        const float wg = (i < pinch_gather_weight_.size()) ? pinch_gather_weight_[i] : 0.0f;
        if (gather > 0.0f && wg > 0.0f) {
          if (is_pinch_vertex_[i] != 0u) {
            p = lerp3(p, add3(pickup_pinch_floor_pos_, pinch_local_offsets_[i]), gather);
          } else {
            // Broad Gaussian multi-vertex fold gather (r = 55 mm) lifts a soft cloth crest off floor.
            const V3 gathered{p.x + (pickup_pinch_floor_pos_.x - p.x) * (0.24f * wg),
                              p.y + 0.014f * wg,
                              p.z + (pickup_pinch_floor_pos_.z - p.z) * (0.24f * wg)};
            p = lerp3(p, gathered, gather * wg);
          }
        }
        prev_positions_[i] = positions_[i]; positions_[i] = p; velocities_[i] = {};
      }
    }, 64u);
    last_pickup_anchor_world_ = pickup_pinch_floor_pos_;
    prev_active_hand_world_ = pickup_pinch_floor_pos_; has_prev_hand_world_ = true;
    return;
  }

  const V3 target_anchor = lerp3(pickup_pinch_floor_pos_, active_hand, smootherstep01(0.44f, 1.00f, action_progress_01_));
  const V3 start_anchor = has_prev_hand_world_ ? prev_active_hand_world_ : target_anchor;
  const float gather_blend = 1.0f - smootherstep01(0.76f, 1.00f, action_progress_01_);
  const uint32_t substeps = std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(dt_s / config_.max_substep_dt_s)));
  const float sub_dt = dt_s / static_cast<float>(substeps);
  V3 sub_prev = start_anchor;
  for (uint32_t s = 0u; s < substeps; ++s) {
    const V3 sub_cur = lerp3(start_anchor, target_anchor, static_cast<float>(s + 1u) / static_cast<float>(substeps));
    solve_cloth_substep(sub_dt, true, sub_prev, sub_cur, gather_blend, false, V3{}, 0.0f, 0.0f, wet_mass_factor);
    sub_prev = sub_cur;
  }
  last_pickup_anchor_world_ = target_anchor;
  prev_active_hand_world_ = target_anchor; has_prev_hand_world_ = true;
  if (action_progress_01_ >= 1.0f) { state_ = GarmentLifecycleState::HeldInHand; action_progress_01_ = 1.0f; }
}

void GarmentInteractionController::step_held_in_hand(
    float dt_s, const V3& left_hand, const V3& right_hand, float wet_mass_factor) {
  undress_stage_ = UndressStage::None; peel_bridges_.clear();
  const V3 active_hand = (held_hand_ == GarmentHandSide::Left) ? left_hand : right_hand;
  const V3 start_anchor = has_prev_hand_world_ ? prev_active_hand_world_ : active_hand;
  const uint32_t substeps = std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(dt_s / config_.max_substep_dt_s)));
  const float sub_dt = dt_s / static_cast<float>(substeps);
  V3 sub_prev = start_anchor;
  for (uint32_t s = 0u; s < substeps; ++s) {
    const V3 sub_cur = lerp3(start_anchor, active_hand, static_cast<float>(s + 1u) / static_cast<float>(substeps));
    solve_cloth_substep(sub_dt, true, sub_prev, sub_cur, 0.0f, false, V3{}, 0.0f, 0.0f, wet_mass_factor);
    sub_prev = sub_cur;
  }
  prev_active_hand_world_ = active_hand; has_prev_hand_world_ = true;
}

void GarmentInteractionController::step_dropping_to_floor(float dt_s, float wet_mass_factor) {
  undress_stage_ = UndressStage::None; peel_bridges_.clear();
  drop_release_elapsed_s_ += dt_s; drop_total_elapsed_s_ += dt_s;
  action_progress_01_ = clamp01(drop_total_elapsed_s_ / 1.5f);

  const uint32_t substeps = std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(dt_s / config_.max_substep_dt_s)));
  const float sub_dt = dt_s / static_cast<float>(substeps);
  const float floor_contact_band = config_.floor_y_m + 0.025f;

  for (uint32_t s = 0u; s < substeps; ++s) {
    size_t grounded_cnt = 0u;
    double all_sx = 0.0, all_sz = 0.0;
    for (const V3& p : positions_) { all_sx += p.x; all_sz += p.z; if (p.y <= floor_contact_band) ++grounded_cnt; }
    const double inv_nv = 1.0 / static_cast<double>(nv_);
    const float com_x = static_cast<float>(all_sx * inv_nv), com_z = static_cast<float>(all_sz * inv_nv);

    if (!drop_has_impacted_floor_ && static_cast<float>(grounded_cnt) >= 0.04f * static_cast<float>(nv_)) {
      drop_has_impacted_floor_ = true; action_elapsed_s_ = 0.0f;
      drop_landing_center_xz_ = {com_x, config_.floor_y_m, com_z};
    } else if (drop_has_impacted_floor_) {
      const float b = clamp01(sub_dt * 6.0f);
      drop_landing_center_xz_.x += (com_x - drop_landing_center_xz_.x) * b;
      drop_landing_center_xz_.z += (com_z - drop_landing_center_xz_.z) * b;
    }

    float guide_s = 0.0f;
    if (drop_has_impacted_floor_) { action_elapsed_s_ += sub_dt; guide_s = smootherstep01(0.0f, 0.55f, action_elapsed_s_); }
    solve_cloth_substep(sub_dt, false, V3{}, V3{}, 0.0f, drop_has_impacted_floor_, drop_landing_center_xz_,
                        floor_pile_yaw_rad_, guide_s, wet_mass_factor);
  }
  if (drop_has_impacted_floor_) update_floor_wet_footprint(dt_s, wet_mass_factor);

  float max_y = -1.0e9f; double sum_v2 = 0.0;
  for (size_t i = 0u; i < nv_; ++i) { max_y = std::max(max_y, positions_[i].y); sum_v2 += len_sq3(velocities_[i]); }
  const float rms_v = static_cast<float>(std::sqrt(sum_v2 / static_cast<double>(nv_)));
  const float settle_h = config_.floor_y_m + std::max(config_.pile_target_height_m + 0.030f, 0.068f);
  drop_settle_quiet_s_ = (drop_has_impacted_floor_ && max_y <= settle_h && rms_v < 0.045f) ? (drop_settle_quiet_s_ + dt_s) : 0.0f;

  if (drop_settle_quiet_s_ >= 0.14f || (drop_has_impacted_floor_ && action_elapsed_s_ >= 1.60f) || drop_total_elapsed_s_ >= 3.50f) {
    finalize_settled_floor_pile(0.50f, 0.012f);
  }
}

void GarmentInteractionController::step_putting_on(float dt_s, const V3& char_pos, float char_yaw_rad) {
  action_elapsed_s_ += dt_s; action_progress_01_ = clamp01(action_elapsed_s_ / config_.put_on_duration_s);
  undress_stage_ = UndressStage::None; peel_bridges_.clear();

  const float p = action_progress_01_;
  const float floor_min = config_.floor_y_m + std::max(config_.floor_clearance_m, 0.0018f);
  float u_rev = 0.0f;
  if (p < 0.22f) u_rev = 0.84f;
  else if (p < 0.44f) u_rev = 0.84f - 0.24f * smootherstep01(0.22f, 0.44f, p);
  else if (p < 0.76f) u_rev = 0.60f - 0.34f * smootherstep01(0.44f, 0.76f, p);
  else if (p < 0.92f) u_rev = 0.26f * (1.0f - smootherstep01(0.76f, 0.92f, p));

  const float t_bring = smootherstep01(0.00f, 0.22f, p);
  const float lift_arc = put_on_started_from_floor_ ? (0.09f * std::sin(kPi * t_bring)) : 0.0f;
  const float t_settle = smootherstep01(0.92f, 1.00f, p);
  const float inv_dt = 1.0f / std::max(dt_s, 1.0e-4f);

  run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      const V3 prev_p = positions_[i];
      const V3 rev_w = local_to_world_v(evaluate_undress_local_vertex(i, u_rev), char_pos, char_yaw_rad);
      V3 out_w = rev_w;
      if (p < 0.22f) {
        out_w = lerp3(put_on_start_positions_[i], rev_w, t_bring); out_w.y += lift_arc;
      } else if (p >= 0.92f) {
        const V3 exact_w = has_live_worn_override_ ? live_worn_override_world_[i]
                                                   : local_to_world_v(rest_positions_[i], char_pos, char_yaw_rad);
        out_w = lerp3(rev_w, exact_w, t_settle);
      }
      if (out_w.y < floor_min) out_w.y = floor_min;
      prev_positions_[i] = prev_p; positions_[i] = out_w;
      velocities_[i] = {clampf((out_w.x - prev_p.x) * inv_dt, -2.0f, 2.0f),
                        clampf((out_w.y - prev_p.y) * inv_dt, -2.0f, 2.0f),
                        clampf((out_w.z - prev_p.z) * inv_dt, -2.0f, 2.0f)};
    }
  }, 64u);

  if (action_progress_01_ >= 1.0f) {
    state_ = GarmentLifecycleState::WornOnBody; action_progress_01_ = 0.0f;
    step_worn_on_body(char_pos, char_yaw_rad);
  }
}

// ============================================================================
// Deterministic Multi-Threaded CSR Jacobi XPBD + LRA Cloth Substep Solver
// ============================================================================

void GarmentInteractionController::solve_cloth_substep(
    float sub_dt_s, bool pin_to_hand, const V3& prev_hand_anchor_world, const V3& hand_anchor_world,
    float pickup_gather_blend, bool guide_to_floor_pile, const V3& pile_center_world, float pile_yaw_rad,
    float pile_guide_strength, float wet_mass_factor) {
  const float h = clampf(sub_dt_s, 1.0e-5f, 0.02f);
  const float floor_min_y = config_.floor_y_m + std::max(config_.floor_clearance_m, 0.0018f);
  const float air_damp = std::exp(0.0f - (config_.air_drag_inv_s / std::max(wet_mass_factor, 0.75f)) * h);
  const float floor_damp = std::exp(0.0f - config_.floor_friction_inv_s * h);
  const float grav_y = 0.0f - config_.gravity_m_s2 * (0.92f + 0.08f * wet_mass_factor);
  const float lra_stretch = 1.045f + 0.025f * std::max(0.0f, wet_mass_factor - 1.0f);
  const float guide_s = clamp01(pile_guide_strength);
  const float pg_blend = clamp01(pickup_gather_blend);
  const V3 anchor_delta = sub3(hand_anchor_world, prev_hand_anchor_world);

  // Pass 1: Parallel ballistic + drag + broad Gaussian pickup fold co-lift + floor buckling prediction.
  run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      prev_positions_[i] = positions_[i];
      if (pin_to_hand && is_pinch_vertex_[i] != 0u) {
        const V3& off = pinch_local_offsets_[i];
        const V3 pinned{hand_anchor_world.x + off.x, std::max(hand_anchor_world.y + off.y, floor_min_y),
                        hand_anchor_world.z + off.z};
        positions_[i] = pinned; velocities_[i] = mul3(sub3(pinned, prev_positions_[i]), 1.0f / h);
        continue;
      }
      V3 p = positions_[i], v = velocities_[i];
      const float wg = (pin_to_hand && pg_blend > 0.0f && i < pinch_gather_weight_.size())
                           ? (pinch_gather_weight_[i] * pg_blend)
                           : 0.0f;
      v.x *= air_damp;
      v.y = (v.y + grav_y * (1.0f - 0.80f * wg) * h) * air_damp;
      v.z *= air_damp;
      if (guide_to_floor_pile && guide_s > 0.0f) {
        const float near_floor = 1.0f - smoothstep01(0.06f, 0.48f, p.y - config_.floor_y_m);
        const float eff_g = guide_s * (0.25f + 0.75f * near_floor);
        const V3 goal = evaluate_crumple_world_target(i, pile_center_world, pile_yaw_rad);
        v.x += ((goal.x - p.x) * (26.0f * eff_g) - v.x * (8.5f * eff_g)) * h;
        v.y += ((goal.y - p.y) * (48.0f * guide_s) - v.y * (10.0f * guide_s)) * h;
        v.z += ((goal.z - p.z) * (26.0f * eff_g) - v.z * (8.5f * eff_g)) * h;
      }
      p = add3(p, mul3(v, h));
      if (pin_to_hand && pg_blend > 0.0f) {
        // Two-scale smooth lift: broad 55 mm Gaussian pinch dome + gentle geodesic drape lift so
        // picking the crumpled cloth off the floor NEVER tears a sharp needle spike!
        const float d_geo = pinch_graph_dist_m_[i];
        const float w_carrier = std::exp(0.0f - d_geo * d_geo / (2.0f * 0.22f * 0.22f)) * pg_blend;
        const float lift_w = std::max(0.92f * wg, 0.55f * w_carrier);
        p = add3(p, mul3(anchor_delta, lift_w));
        const float lat_pull = clamp01((4.2f * wg + 1.8f * w_carrier) * h) * 0.45f;
        p.x += (hand_anchor_world.x - p.x) * lat_pull;
        p.z += (hand_anchor_world.z - p.z) * lat_pull;
        const float dome_min_y = hand_anchor_world.y - (d_geo * 1.00f + 0.004f);
        if (p.y < dome_min_y) p.y += (dome_min_y - p.y) * std::max(0.85f * wg, 0.65f * pg_blend);
      }
      if (p.y < floor_min_y) {
        p.y = floor_min_y; v.x *= floor_damp; v.z *= floor_damp;
        v.y = (v.y < 0.0f) ? (0.0f - v.y * config_.floor_restitution) : 0.0f;
      }
      positions_[i] = p; velocities_[i] = v;
    }
  }, 64u);

  // Pass 2: Deterministic bit-exact CSR Jacobi XPBD 1-ring + 2-ring + LRA projection.
  const uint32_t iters = std::max<uint32_t>(1u, config_.jacobi_iterations);
  for (uint32_t it = 0u; it < iters; ++it) {
    run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
      for (size_t i = vb; i < ve; ++i) {
        if (pin_to_hand && is_pinch_vertex_[i] != 0u) { scratch_positions_[i] = positions_[i]; continue; }
        const V3 pi = positions_[i];
        float cx = 0.0f, cy = 0.0f, cz = 0.0f, sum_w = 0.0f;
        for (uint32_t e = adj_offsets_[i]; e < adj_offsets_[i + 1u]; ++e) {
          const uint32_t j = adj_neighbors_[e];
          const V3 diff = sub3(positions_[j], pi);
          const float d2 = len_sq3(diff);
          if (d2 <= 1.0e-12f) continue;
          const float d = std::sqrt(d2);
          float share = (pin_to_hand && is_pinch_vertex_[j] != 0u) ? 1.0f : 0.5f;
          if (pin_to_hand && d > adj_rest_len_[e] * 1.12f) share = std::min(1.0f, share * 1.38f);
          const float coeff = (adj_stiffness_[e] * share * (d - adj_rest_len_[e])) / d;
          cx += diff.x * coeff; cy += diff.y * coeff; cz += diff.z * coeff; sum_w += adj_stiffness_[e];
        }
        V3 p_new = pi;
        if (sum_w > 1.0e-6f) {
          const float inv_n = 1.0f / std::max(1.0f, sum_w);
          p_new = {pi.x + cx * inv_n, pi.y + cy * inv_n, pi.z + cz * inv_n};
        }
        if (pin_to_hand) {
          const V3 fh = sub3(p_new, hand_anchor_world);
          const float dh = len3(fh), max_d = pinch_graph_dist_m_[i] * lra_stretch;
          if (dh > max_d && dh > 1.0e-6f) p_new = add3(hand_anchor_world, mul3(fh, max_d / dh));
        }
        if (p_new.y < floor_min_y) p_new.y = floor_min_y;
        scratch_positions_[i] = p_new;
      }
    }, 64u);
    positions_.swap(scratch_positions_);
  }

  // Pass 3: XPBD velocity update & floor contact Coulomb damping.
  const float inv_h = 1.0f / h;
  run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      if (pin_to_hand && is_pinch_vertex_[i] != 0u) continue;
      V3 v = mul3(sub3(positions_[i], prev_positions_[i]), inv_h);
      if (positions_[i].y <= floor_min_y + 0.0020f) { v.x *= floor_damp; v.z *= floor_damp; if (v.y < 0.0f) v.y = 0.0f; }
      if (pin_to_hand && pg_blend > 0.0f) {
        // Prevent upward launch overshoot when transitioning from fast pickup lift into HeldInHand.
        v.x = clampf(v.x, -1.8f, 1.8f);
        v.y = clampf(v.y, -2.5f, 1.2f);
        v.z = clampf(v.z, -1.8f, 1.8f);
      }
      const float sp2 = len_sq3(v);
      if (sp2 > 144.0f) v = mul3(v, 12.0f / std::sqrt(sp2));
      velocities_[i] = v;
    }
  }, 64u);
}

// ============================================================================
// Peel Separation Events, Filament Bridge Export & Floor Wet Transfer
// ============================================================================

void GarmentInteractionController::update_peel_events_and_bridges(
    float dt_s, const V3& char_pos, float char_yaw_rad) {
  const float inv_dt = 1.0f / std::max(dt_s, 1.0e-4f);
  run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      prev_body_gap_m_[i] = body_gap_m_[i];
      const V3 bw = has_live_worn_override_ ? live_worn_override_world_[i] : local_to_world_v(rest_positions_[i], char_pos, char_yaw_rad);
      body_gap_m_[i] = len3(sub3(positions_[i], bw));
    }
  }, 64u);

  peel_events_.clear(); peel_bridges_.clear();
  const float gap_lo = std::max(config_.peel_event_gap_min_m, 0.0010f);
  const float gap_hi = std::max(config_.peel_event_gap_max_m, gap_lo + 0.010f);
  const float spacing_sq = config_.peel_bridge_min_spacing_m * config_.peel_bridge_min_spacing_m;
  constexpr std::array<float, 3> kMilestones = {0.0025f, 0.0100f, 0.0250f};

  for (size_t i = 0u; i < nv_; ++i) {
    const float g = body_gap_m_[i];
    if (g < gap_lo || g > gap_hi) continue;
    const float sep_speed = (g - prev_body_gap_m_[i]) * inv_dt;
    const V3 bw = has_live_worn_override_ ? live_worn_override_world_[i] : local_to_world_v(rest_positions_[i], char_pos, char_yaw_rad);
    const V3 cw = positions_[i];

    uint8_t hit_mask = 0u;
    for (size_t m = 0u; m < kMilestones.size(); ++m) {
      const uint8_t bit = static_cast<uint8_t>(1u << m);
      if ((peel_milestone_mask_[i] & bit) == 0u && g >= kMilestones[m] && sep_speed > 0.002f) hit_mask = static_cast<uint8_t>(hit_mask | bit);
    }
    if (hit_mask != 0u) {
      peel_milestone_mask_[i] = static_cast<uint8_t>(peel_milestone_mask_[i] | hit_mask);
      if (peel_events_.size() < config_.max_peel_events_per_step) {
        peel_events_.push_back(GarmentPeelSeparationEvent{
            static_cast<uint32_t>(i), to_arr3(cw), to_arr3(bw), to_arr3(norm3(sub3(cw, bw), {0.0f, -1.0f, 0.0f})),
            g, sep_speed, action_progress_01_, vert_u_height_[i], is_groin_hip_zone_[i], static_cast<uint8_t>(undress_stage_)});
        ++total_peel_events_emitted_;
      }
    }

    if (peel_bridges_.size() < config_.max_active_peel_bridges && sep_speed >= 0.0f) {
      bool too_close = false;
      for (const auto& ex : peel_bridges_) {
        if (len_sq3(sub3(cw, V3{ex.cloth_anchor_world[0], ex.cloth_anchor_world[1], ex.cloth_anchor_world[2]})) < spacing_sq) {
          too_close = true; break;
        }
      }
      if (!too_close) {
        peel_bridges_.push_back(GarmentPeelBridgeSample{
            static_cast<uint32_t>(i), to_arr3(bw), to_arr3(cw), to_arr3(velocities_[i]),
            g, vert_wetness_01_[i], action_progress_01_, true});
      }
    }
  }
}

void GarmentInteractionController::update_floor_wet_footprint(float dt_s, float wet_mass_factor) {
  const float contact_y = config_.floor_y_m + std::max(config_.floor_clearance_m + 0.008f, 0.010f);
  double sx = 0.0, sz = 0.0, contact_area = 0.0, wet_sum = 0.0;
  uint32_t contact_cnt = 0u;
  const float scalar_wet = clamp01((wet_mass_factor - 1.0f) * 1.6f);

  for (size_t i = 0u; i < nv_; ++i) {
    if (positions_[i].y <= contact_y) {
      ++contact_cnt; sx += positions_[i].x; sz += positions_[i].z;
      contact_area += vert_area_m2_[i]; wet_sum += std::max(vert_wetness_01_[i], scalar_wet);
    }
  }
  if (contact_cnt == 0u) {
    floor_wet_footprint_.contacting_vertex_count = 0u;
    floor_wet_footprint_.contact_area_m2 = floor_wet_footprint_.delta_transferred_volume_m3 = 0.0f;
    return;
  }

  const float inv_c = 1.0f / static_cast<float>(contact_cnt);
  const float cx = static_cast<float>(sx) * inv_c, cz = static_cast<float>(sz) * inv_c, mean_wet = static_cast<float>(wet_sum) * inv_c;
  float max_r2 = 0.0f;
  for (size_t i = 0u; i < nv_; ++i) {
    if (positions_[i].y <= contact_y) {
      const float dx = positions_[i].x - cx, dz = positions_[i].z - cz;
      max_r2 = std::max(max_r2, dx * dx + dz * dz);
    }
  }
  floor_wet_footprint_.center_world = {cx, config_.floor_y_m, cz};
  floor_wet_footprint_.radius_m = std::sqrt(max_r2);
  floor_wet_footprint_.contact_area_m2 = static_cast<float>(contact_area);
  floor_wet_footprint_.mean_contact_wetness_01 = mean_wet;
  floor_wet_footprint_.contacting_vertex_count = contact_cnt;

  if (remaining_transferable_water_m3_ > 1.0e-12f && mean_wet > 1.0e-4f) {
    const float c_frac = clamp01(static_cast<float>(contact_area) / std::max(total_area_m2_, 1.0e-4f));
    const float step_frac = 1.0f - std::exp(0.0f - config_.wet_floor_transfer_rate_inv_s * std::max(0.25f, c_frac) * dt_s);
    const float dv = std::min(remaining_transferable_water_m3_, remaining_transferable_water_m3_ * step_frac);
    remaining_transferable_water_m3_ -= dv;
    floor_wet_footprint_.delta_transferred_volume_m3 = dv;
    floor_wet_footprint_.floor_wet_footprint_volume_m3 += dv;
    floor_wet_footprint_.active = (floor_wet_footprint_.floor_wet_footprint_volume_m3 > 0.0f);
  }
}

// ============================================================================
// Coupled 20-Joint Character Rig Pose Overlay Generator
// ============================================================================

void GarmentInteractionController::update_pose_overlay(
    const V3& char_pos, float char_yaw_rad, const V3& left_hand, const V3& right_hand) {
  GarmentActionPoseOverlay ov{};
  ov.state = state_; ov.undress_stage = undress_stage_; ov.action_progress_01 = action_progress_01_;
  ov.left_hand_target_world = to_arr3(left_hand); ov.right_hand_target_world = to_arr3(right_hand);
  ov.upper_body_only_mask = true;

  auto set_j = [&](anatomy::RigJointId id, float rx, float ry, float rz, float w) {
    ov.joint_euler_deg[jidx(id)] = {rx, ry, rz};
    ov.joint_blend_weights[jidx(id)] = clamp01(w);
  };

  auto apply_undress_pose = [&](float p, float wa) {
    const float w1 = bell_pulse(p, 0.00f, 0.14f, 0.30f), w2 = bell_pulse(p, 0.22f, 0.44f, 0.68f);
    const float w3 = bell_pulse(p, 0.56f, 0.70f, 0.90f), wl = bell_pulse(p, 0.71f, 0.75f, 0.79f);
    const float wr = bell_pulse(p, 0.77f, 0.81f, 0.86f);
    const float hs = (archetype_ == GarmentArchetype::ShortsOrTrousers) ? 0.0f : 1.0f;

    ov.overall_blend_weight_01 = wa; ov.upper_body_only_mask = (p < 0.52f || p > 0.92f);
    set_j(anatomy::RigJointId::Lumbar, 12.0f * w2 + 30.0f * w3, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::Thorax, 6.0f * w2 + 14.0f * w3, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::Cervical, 10.0f * w1 + 14.0f * w2 + 14.0f * w3, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::Cranium, 6.0f * w1 + 8.0f * w2 + 8.0f * w3, 0.0f, 0.0f, wa);

    const float sh_z = 8.0f * w1 * hs + 3.0f * w2;
    set_j(anatomy::RigJointId::ShoulderL, 0.0f, 0.0f, sh_z, wa);
    set_j(anatomy::RigJointId::ShoulderR, 0.0f, 0.0f, 0.0f - sh_z, wa);
    // Natural downward hip/thigh-hugging arm angles (never floating horizontally into empty air!).
    const float arm_x = (0.0f - 76.0f * hs - 24.0f * (1.0f - hs)) * w1 - 16.0f * w2 - 38.0f * w3;
    const float arm_y = 12.0f * w1 - 12.0f * w2 - 8.0f * w3;
    const float arm_z = (26.0f * hs + 12.0f) * w1 + 18.0f * w2 + 14.0f * w3;
    const float el_x = (0.0f - 104.0f * hs - 40.0f * (1.0f - hs)) * w1 - 32.0f * w2 - 18.0f * w3;
    set_j(anatomy::RigJointId::UpperArmL, arm_x, arm_y, arm_z, wa);
    set_j(anatomy::RigJointId::UpperArmR, arm_x, 0.0f - arm_y, 0.0f - arm_z, wa);
    set_j(anatomy::RigJointId::ForearmL, el_x, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::ForearmR, el_x, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::HandL, 14.0f * (w1 + w2), 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::HandR, 14.0f * (w1 + w2), 0.0f, 0.0f, wa);

    const float lw = ov.upper_body_only_mask ? 0.0f : wa;
    set_j(anatomy::RigJointId::ThighL, (0.0f - 24.0f * w3) - 44.0f * wl, 0.0f, 12.0f * wl, lw);
    set_j(anatomy::RigJointId::ThighR, (0.0f - 24.0f * w3) - 44.0f * wr, 0.0f, 0.0f - 12.0f * wr, lw);
    set_j(anatomy::RigJointId::LowerLegL, 34.0f * w3 + 52.0f * wl, 0.0f, 0.0f, lw);
    set_j(anatomy::RigJointId::LowerLegR, 34.0f * w3 + 52.0f * wr, 0.0f, 0.0f, lw);
    set_j(anatomy::RigJointId::FootL, 20.0f * wl, 0.0f, 0.0f, lw);
    set_j(anatomy::RigJointId::FootR, 20.0f * wr, 0.0f, 0.0f, lw);
    ov.root_rot_deg = {0.0f, 0.0f, 4.0f * (wr - wl)};
    ov.pelvis_y_offset_m = 0.0f - 0.030f * w2 - 0.115f * w3;

    V3 live_l{}, live_r{};
    compute_live_garment_grasp_anchors(char_pos, char_yaw_rad, (p < 0.26f), live_l, live_r);
    const float ret = (p < 0.84f) ? 0.0f : smootherstep01(0.84f, 1.00f, p);
    ov.left_hand_target_world = to_arr3(lerp3(live_l, left_hand, ret));
    ov.right_hand_target_world = to_arr3(lerp3(live_r, right_hand, ret));
  };

  if (state_ == GarmentLifecycleState::Undressing) {
    apply_undress_pose(action_progress_01_,
                       smootherstep01(0.00f, 0.06f, action_progress_01_) *
                           (1.0f - smootherstep01(0.88f, 1.00f, action_progress_01_)));
  } else if (state_ == GarmentLifecycleState::PickingUp) {
    const float p = action_progress_01_;
    const float stoop = smootherstep01(0.00f, 0.38f, p) * (1.0f - smootherstep01(0.56f, 0.98f, p));
    const float carry = smootherstep01(0.44f, 1.00f, p), wa = smootherstep01(0.00f, 0.08f, p);
    const bool is_l = (held_hand_ == GarmentHandSide::Left);
    const float reach_sgn = is_l ? 1.0f : -1.0f;
    ov.overall_blend_weight_01 = wa; ov.upper_body_only_mask = false;
    // Balanced flat-footed athletic deep squat + forward hip-hinge stoop: zero lateral root roll,
    // thighs near horizontal, shins pitched ~32 deg forward over midfoot (CoM inside support polygon!),
    // and matching ankle dorsiflexion so both soles stay 100% flush while right hand reaches the floor.
    ov.root_rot_deg = {24.0f * stoop, 0.0f, 0.0f};
    set_j(anatomy::RigJointId::Lumbar, 48.0f * stoop, 0.0f - 8.0f * reach_sgn * stoop, 0.0f, wa);
    set_j(anatomy::RigJointId::Thorax, 32.0f * stoop, 0.0f - 8.0f * reach_sgn * stoop, 0.0f, wa);
    set_j(anatomy::RigJointId::Cervical, 8.0f * stoop, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::ThighL, 0.0f - 108.0f * stoop, 5.0f * stoop, 6.0f * stoop, wa);
    set_j(anatomy::RigJointId::ThighR, 0.0f - 108.0f * stoop, 0.0f - 5.0f * stoop, 0.0f - 6.0f * stoop, wa);
    set_j(anatomy::RigJointId::LowerLegL, 116.0f * stoop, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::LowerLegR, 116.0f * stoop, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::FootL, 0.0f - 32.0f * stoop, 0.0f, 0.0f, wa);
    set_j(anatomy::RigJointId::FootR, 0.0f - 32.0f * stoop, 0.0f, 0.0f, wa);
    ov.pelvis_y_offset_m = 0.0f - 0.42f * stoop;

    // Grasping arm reaches smoothly downward to floor gather fold and lifts to carry height.
    set_j(is_l ? anatomy::RigJointId::UpperArmL : anatomy::RigJointId::UpperArmR,
          (0.0f - 60.0f) * stoop + (0.0f - 28.0f) * carry * (1.0f - stoop), 0.0f,
          (is_l ? 12.0f : -12.0f) * (0.4f * stoop + carry), wa);
    set_j(is_l ? anatomy::RigJointId::ForearmL : anatomy::RigJointId::ForearmR,
          (0.0f - 14.0f) * stoop + (0.0f - 58.0f) * carry * (1.0f - stoop), 0.0f, 0.0f, wa);
    set_j(is_l ? anatomy::RigJointId::HandL : anatomy::RigJointId::HandR, 22.0f * carry, 0.0f, 0.0f, wa);
    // Balanced non-grasping arm steadies naturally forward/down on the outer thigh/knee (NO flung-back arm!).
    set_j(is_l ? anatomy::RigJointId::UpperArmR : anatomy::RigJointId::UpperArmL,
          (0.0f - 26.0f) * stoop, (is_l ? 12.0f : -12.0f) * stoop,
          (is_l ? -12.0f : 12.0f) * stoop, wa);
    set_j(is_l ? anatomy::RigJointId::ForearmR : anatomy::RigJointId::ForearmL,
          (0.0f - 42.0f) * stoop, 0.0f, 0.0f, wa);
    set_j(is_l ? anatomy::RigJointId::HandR : anatomy::RigJointId::HandL, 14.0f * stoop, 0.0f, 0.0f, wa);

    const V3 carry_pt = is_l ? left_hand : right_hand;
    const V3 target_pt = (p < 0.44f) ? lerp3(carry_pt, pickup_pinch_floor_pos_, smootherstep01(0.0f, 0.44f, p))
                                     : last_pickup_anchor_world_;
    if (is_l) ov.left_hand_target_world = to_arr3(target_pt); else ov.right_hand_target_world = to_arr3(target_pt);
  } else if (state_ == GarmentLifecycleState::HeldInHand) {
    ov.overall_blend_weight_01 = 1.0f; ov.upper_body_only_mask = true;
    const bool is_l = (held_hand_ == GarmentHandSide::Left);
    const float sway = clampf(cached_swing_angle_deg_ * 0.20f, -12.0f, 12.0f);
    set_j(is_l ? anatomy::RigJointId::UpperArmL : anatomy::RigJointId::UpperArmR,
          -32.0f - 0.5f * sway, is_l ? 8.0f : -8.0f, is_l ? 14.0f : -14.0f, 1.0f);
    set_j(is_l ? anatomy::RigJointId::ForearmL : anatomy::RigJointId::ForearmR, -65.0f, 0.0f, 0.0f, 1.0f);
    set_j(is_l ? anatomy::RigJointId::HandL : anatomy::RigJointId::HandR, 26.0f, 0.0f, 0.0f, 1.0f);
  } else if (state_ == GarmentLifecycleState::DroppingToFloor) {
    const float fade = 1.0f - smootherstep01(0.0f, std::max(config_.drop_release_pose_s, 0.10f), drop_release_elapsed_s_);
    ov.overall_blend_weight_01 = fade; ov.upper_body_only_mask = true;
    const float tmag = clampf(len3(last_toss_vel_), 0.0f, 3.0f);
    const bool is_l = (held_hand_ == GarmentHandSide::Left);
    set_j(is_l ? anatomy::RigJointId::UpperArmL : anatomy::RigJointId::UpperArmR,
          (-32.0f - 18.0f * tmag) * fade, 0.0f, (is_l ? 16.0f : -16.0f) * fade, fade);
    set_j(is_l ? anatomy::RigJointId::ForearmL : anatomy::RigJointId::ForearmR, (-40.0f + 12.0f * tmag) * fade, 0.0f, 0.0f, fade);
    set_j(is_l ? anatomy::RigJointId::HandL : anatomy::RigJointId::HandR, -14.0f * fade, 0.0f, 0.0f, fade);
  } else if (state_ == GarmentLifecycleState::PuttingOn) {
    const float p = action_progress_01_;
    const float u_rev_pose = clamp01(0.84f * (1.0f - smootherstep01(0.18f, 0.92f, p)));
    apply_undress_pose(u_rev_pose,
                       smootherstep01(0.00f, 0.06f, p) * (1.0f - smootherstep01(0.92f, 1.00f, p)));
    if (p < 0.22f) {
      ov.upper_body_only_mask = false;
      ov.pelvis_y_offset_m = 0.0f - 0.15f * smootherstep01(0.0f, 0.20f, p);
      V3 live_l{}, live_r{};
      compute_live_garment_grasp_anchors(char_pos, char_yaw_rad, false, live_l, live_r);
      ov.left_hand_target_world = to_arr3(live_l);
      ov.right_hand_target_world = to_arr3(live_r);
    }
  }

  clamp_overlay_to_rom(ov);
  pose_overlay_ = ov;
}

// ============================================================================
// Race-Free Bit-Exact Normal Recomputation, Mesh Sync & Telemetry
// ============================================================================

void GarmentInteractionController::recompute_normals_and_sync_mesh() {
  run_parallel_range(0u, nt_, [&](size_t tb, size_t te) {
    for (size_t t = tb; t < te; ++t) {
      const uint32_t i0 = indices_[t * 3u], i1 = indices_[t * 3u + 1u], i2 = indices_[t * 3u + 2u];
      tri_normals_[t] = cross3(sub3(positions_[i1], positions_[i0]), sub3(positions_[i2], positions_[i0]));
    }
  }, 128u);

  current_mesh_.positions.resize(nv_ * 3u); current_mesh_.normals.resize(nv_ * 3u);
  run_parallel_range(0u, nv_, [&](size_t vb, size_t ve) {
    for (size_t i = vb; i < ve; ++i) {
      V3 acc{};
      for (uint32_t k = vert_tri_offsets_[i]; k < vert_tri_offsets_[i + 1u]; ++k) acc = add3(acc, tri_normals_[vert_tri_indices_[k]]);
      const V3 un = norm3(acc, (i < rest_normals_.size()) ? rest_normals_[i] : V3{0.0f, 1.0f, 0.0f});
      normals_[i] = un;
      const size_t o = i * 3u;
      current_mesh_.positions[o] = positions_[i].x; current_mesh_.positions[o + 1u] = positions_[i].y; current_mesh_.positions[o + 2u] = positions_[i].z;
      current_mesh_.normals[o] = un.x; current_mesh_.normals[o + 1u] = un.y; current_mesh_.normals[o + 2u] = un.z;
    }
  }, 64u);
}

void GarmentInteractionController::refresh_bounds_and_speed() {
  V3 bmin{1.0e9f, 1.0e9f, 1.0e9f}, bmax{-1.0e9f, -1.0e9f, -1.0e9f};
  double sx = 0.0, sy = 0.0, sz = 0.0, sum_v2 = 0.0;
  for (size_t i = 0u; i < nv_; ++i) {
    const V3& p = positions_[i];
    bmin = {std::min(bmin.x, p.x), std::min(bmin.y, p.y), std::min(bmin.z, p.z)};
    bmax = {std::max(bmax.x, p.x), std::max(bmax.y, p.y), std::max(bmax.z, p.z)};
    sx += p.x; sy += p.y; sz += p.z; sum_v2 += len_sq3(velocities_[i]);
  }
  const double inv = 1.0 / static_cast<double>(nv_);
  cached_aabb_min_ = bmin; cached_aabb_max_ = bmax;
  cached_centroid_world_ = {static_cast<float>(sx * inv), static_cast<float>(sy * inv), static_cast<float>(sz * inv)};
  cached_rms_speed_m_s_ = static_cast<float>(std::sqrt(sum_v2 * inv));

  if (state_ == GarmentLifecycleState::HeldInHand) {
    const V3 anchor = (held_hand_ == GarmentHandSide::Left) ? last_left_hand_world_ : last_right_hand_world_;
    const float dx = cached_centroid_world_.x - anchor.x, dz = cached_centroid_world_.z - anchor.z;
    cached_swing_offset_m_ = std::sqrt(dx * dx + dz * dz);
    cached_swing_angle_deg_ = std::atan2(cached_swing_offset_m_, std::max(anchor.y - cached_centroid_world_.y, 0.05f)) * kRadToDeg;
  } else {
    cached_swing_offset_m_ = cached_swing_angle_deg_ = 0.0f;
  }
}

bool GarmentInteractionController::write_to_mesh(anatomy::ProceduralBoneMesh& out_mesh) const {
  if (!is_attached()) return false;
  out_mesh = current_mesh_;
  return true;
}

GarmentInteractionStats GarmentInteractionController::compute_stats() const noexcept {
  GarmentInteractionStats st{};
  st.state = state_; st.undress_stage = undress_stage_; st.held_hand = held_hand_; st.action_progress_01 = action_progress_01_;
  if (!is_attached()) return st;
  st.centroid_world = to_arr3(cached_centroid_world_);
  st.aabb_min_world = to_arr3(cached_aabb_min_); st.aabb_max_world = to_arr3(cached_aabb_max_);
  st.pile_height_m = std::max(0.0f, cached_aabb_max_.y - config_.floor_y_m);
  st.floor_clearance_min_m = cached_aabb_min_.y - config_.floor_y_m;
  double gap_sum = 0.0; float gap_max = 0.0f;
  for (float g : body_gap_m_) { gap_sum += g; gap_max = std::max(gap_max, g); }
  st.mean_body_gap_m = static_cast<float>(gap_sum / static_cast<double>(nv_)); st.max_body_gap_m = gap_max;
  st.pendulum_swing_offset_m = cached_swing_offset_m_; st.pendulum_swing_angle_deg = cached_swing_angle_deg_;
  st.rms_vertex_speed_m_s = cached_rms_speed_m_s_;
  st.floor_wet_footprint_volume_m3 = floor_wet_footprint_.floor_wet_footprint_volume_m3;
  st.peel_events_last_step = static_cast<uint32_t>(peel_events_.size());
  st.total_peel_events_emitted = total_peel_events_emitted_;
  st.active_peel_bridges = static_cast<uint32_t>(peel_bridges_.size());
  st.last_step_ms = last_step_ms_;
  return st;
}

}  // namespace bs::physics
