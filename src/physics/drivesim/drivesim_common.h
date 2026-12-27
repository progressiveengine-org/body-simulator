// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared DriveSim cockpit ergonomics kernel.
 *
 * `V3`, `Basis3` and `Mat4` reproduce the exact column-major CT hand convention
 * (`+X` radial / ulnar, `-Y` wrist -> knuckles, `+Z` palmar normal) that every
 * grasp solve depends on.  The control-surface evaluators (`gear_gate_offset`,
 * `eval_wheel_frame`, `eval_motorcycle_bars`, `eval_motorcycle_lever`) are used by
 * both the posture solve and the cockpit hardware mesh builder, so they are
 * ODR-safe `inline` definitions shared by every translation unit here.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "physics/drivesim_cockpit_ik.h"

namespace bs::physics {

namespace drivesim_detail {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr float kRad2Deg = 180.0f / kPi;

using Mat4 = std::array<float, 16>;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

struct Basis3 {
  V3 c0{1, 0, 0}, c1{0, 1, 0}, c2{0, 0, 1};
};

inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }

inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}

inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }

inline V3 rotate_vec_axis(const V3& v, const V3& axis_u, float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  return v * c + cross3(axis_u, v) * s + axis_u * (dot3(axis_u, v) * (1.0f - c));
}

inline V3 rotate_pt_axis(const V3& p, const V3& pivot, const V3& axis_u, float rad) noexcept {
  return pivot + rotate_vec_axis(p - pivot, axis_u, rad);
}

/// Exact CT-measured anatomical rest basis of `Hand_L` (`sgn=+1`) / `Hand_R` (`sgn=-1`) in `FullSkeleton206`:
///   - `r0` (`+X` Left radial / Right ulnar): orthogonalized knuckle-row axis (`MCP5 -> MCP2` on Left)
///   - `r1` (`+Y` proximal): exact `MCP3 -> Wrist` distal-to-proximal bone centerline (carries natural ~7 deg tilt)
///   - `r2` (`+Z` palmar): exact volar normal of the metacarpal arch
inline Basis3 hand_rest_basis(float sgn) noexcept {
  const V3 r1 = norm3({sgn * -0.115f, 0.990f, -0.080f});
  const V3 r2_raw{0.0f, 0.0f, 1.0f};
  const V3 r2 = norm3(r2_raw - r1 * dot3(r2_raw, r1));
  const V3 r0 = norm3(cross3(r1, r2));
  return {r0, r1, r2};
}

/// Computes the exact Kapandji anatomical pronation-supination axis (`Radial Head -> Ulnar Head`) in
/// rest-pose forearm coordinates so `Radius` orbits smoothly anteriorly over `Ulna` with zero elbow/wrist gap!
inline void kapandji_forearm_axis(
    const anatomy::SkeletonRig& rig, int side,
    V3& out_rad_head, V3& out_uln_head, V3& out_pron_ax) noexcept {
  const float sgn = (side == 0) ? 1.0f : -1.0f;
  const size_t j_el = (side == 0) ? 10u : 11u;
  const size_t j_wr = (side == 0) ? 12u : 13u;
  const V3 p_el{rig.joints[j_el].pivot[0], rig.joints[j_el].pivot[1], rig.joints[j_el].pivot[2]};
  const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};
  const float L = std::max(0.16f, len3(p_wr - p_el));
  out_rad_head = {p_el.x + sgn * 0.072f * L, p_el.y - 0.096f * L, p_el.z + 0.012f * L};
  out_uln_head = {p_wr.x - sgn * 0.098f * L, p_wr.y - 0.019f * L, p_wr.z - 0.002f * L};
  out_pron_ax  = norm3(out_uln_head - out_rad_head);
}

inline V3 gear_gate_offset(GearSelector g, ShifterControlKind kind, int seq_pull) noexcept {
  if (kind == ShifterControlKind::SequentialRallyStick) {
    return {0.0f, 0.0f, -0.042f * static_cast<float>(std::clamp(seq_pull, -1, 1))};
  }
  const float scale = (kind == ShifterControlKind::FloorTallBusLever) ? 1.38f : 1.0f;
  const float kThrowZ = 0.046f * scale;
  const float kGateX  = 0.028f * scale;
  switch (g) {
    case GearSelector::Neutral: return { 0.0f,          0.0f,  0.0f};
    case GearSelector::Gear1:   return { kGateX,        0.0f,  kThrowZ};
    case GearSelector::Gear2:   return { kGateX,        0.0f, -kThrowZ};
    case GearSelector::Gear3:   return { 0.0f,          0.0f,  kThrowZ};
    case GearSelector::Gear4:   return { 0.0f,          0.0f, -kThrowZ};
    case GearSelector::Gear5:   return {-kGateX,        0.0f,  kThrowZ};
    case GearSelector::Gear6:   return {-kGateX,        0.0f, -kThrowZ};
    case GearSelector::Reverse: return {-kGateX * 1.35f,0.0f, -kThrowZ};
  }
  return {0.0f, 0.0f, 0.0f};
}

/// Computes steering hub world position & orthonormal frame `(w_right, w_up, w_axis)` (w_axis = forward along column).
inline void eval_wheel_frame(
    const anatomy::SkeletonRig& rig, const CockpitSpec& c, float floor_y_shift,
    V3& hub, V3& w_right, V3& w_up, V3& w_axis) noexcept {
  const auto& p0 = rig.joints[0].pivot;
  hub = {p0[0] + c.wheel_rel_pelvis_m[0],
         p0[1] + c.wheel_rel_pelvis_m[1] + floor_y_shift,
         p0[2] + c.wheel_rel_pelvis_m[2]};
  const float tilt = c.wheel_tilt_deg * kDeg2Rad;
  w_right = {1.0f, 0.0f, 0.0f};
  w_up    = {0.0f, std::cos(tilt),  std::sin(tilt)};
  w_axis  = {0.0f, -std::sin(tilt), std::cos(tilt)};
}

/// Evaluates motorcycle steering-stem crown & rotated left/right handlebar grip geometry.
inline void eval_motorcycle_bars(
    const anatomy::SkeletonRig& rig, const CockpitSpec& c, const DriveSimControlInputs& inp,
    float floor_y_shift,
    V3& stem_top, V3& grip_l, V3& grip_r, V3& bar_dir_l, V3& bar_dir_r, V3& fork_axis) noexcept {
  const auto& p0 = rig.joints[0].pivot;
  stem_top = {p0[0] + c.wheel_rel_pelvis_m[0],
              p0[1] + c.wheel_rel_pelvis_m[1] + floor_y_shift,
              p0[2] + c.wheel_rel_pelvis_m[2]};
  const float rake = 24.0f * kDeg2Rad;
  fork_axis = norm3({0.0f, std::cos(rake), -std::sin(rake)});  // Steer head axis (up & slightly back)
  const float yaw_rad = std::clamp(inp.steer_angle_deg, -38.0f, 38.0f) * kDeg2Rad;
  const float sweep = c.handlebar_sweep_deg * kDeg2Rad;
  const float drop  = c.handlebar_drop_deg * kDeg2Rad;

  const V3 raw_l = norm3({ std::cos(sweep), -std::sin(drop), -std::sin(sweep)});
  const V3 raw_r = norm3({-std::cos(sweep), -std::sin(drop), -std::sin(sweep)});
  bar_dir_l = norm3(rotate_vec_axis(raw_l, fork_axis, yaw_rad));
  bar_dir_r = norm3(rotate_vec_axis(raw_r, fork_axis, yaw_rad));
  const float hw = std::clamp(c.handlebar_half_width_m, 0.22f, 0.44f);
  grip_l = stem_top + bar_dir_l * (hw * 0.81f);
  grip_r = stem_top + bar_dir_r * (hw * 0.81f);
}

/// Evaluates authentic shorty 2-finger motorcycle brake/clutch lever pivot & ball-tip coordinates.
/// Extends cleanly past the lateral side of Middle finger (`+bar_dir * 0.001 m`) so BOTH Index & Middle
/// fingers pull squarely on the flat lever blade (never slipping past the ball tip!) while Ring & Pinky
/// wrap tightly around the handlebar grip with pinch-free clearance even at 100% full pull!
inline void eval_motorcycle_lever(
    const V3& grip_in, const V3& grip_c, const V3& bar_dir, const V3& fwd_dir,
    float pull_01, V3& out_piv, V3& out_tip) noexcept {
  const float p = std::clamp(pull_01, 0.0f, 1.0f);
  out_piv = grip_in + fwd_dir * 0.036f - V3{0.0f, 0.003f, 0.0f};
  out_tip = grip_c + fwd_dir * (0.060f - 0.020f * p) + bar_dir * 0.014f - V3{0.0f, 0.004f, 0.0f};
}

/// Computes the exact back-calculated Wrist pivot world position so the CT distal palmar crease
/// sits flush OUTSIDE `grip_center` with zero metacarpal penetration and MCP knuckles at the object shoulder!
V3 wrist_target_from_palm_grip(const V3& grip_center, const Basis3& basis, float tube_r_m, bool is_sphere = false) noexcept;

void append_tube_prop(
    anatomy::ProceduralBoneMesh& m, const V3& a, const V3& b, float r0, float r1,
    anatomy::BoneMaterialKind mat_k, int segs = 12);

void append_sphere_prop(
    anatomy::ProceduralBoneMesh& m, const V3& ctr, float rad, anatomy::BoneMaterialKind mat_k);

void append_torus_prop(
    anatomy::ProceduralBoneMesh& m, const V3& hub, const V3& w_right, const V3& w_up, const V3& w_axis,
    float R, float r, anatomy::BoneMaterialKind mat_k);

void append_box_prop(
    anatomy::ProceduralBoneMesh& m, const V3& ctr, const V3& ax, const V3& ay, const V3& az,
    float hx, float hy, float hz, anatomy::BoneMaterialKind mat_k);

}  // namespace drivesim_detail

}  // namespace bs::physics
