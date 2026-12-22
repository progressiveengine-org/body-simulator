// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/drivesim_cockpit_ik.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <unordered_map>

namespace bs::physics {

namespace {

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

float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }

V3 rotate_vec_axis(const V3& v, const V3& axis_u, float rad) noexcept {
  const float c = std::cos(rad);
  const float s = std::sin(rad);
  return v * c + cross3(axis_u, v) * s + axis_u * (dot3(axis_u, v) * (1.0f - c));
}

V3 rotate_pt_axis(const V3& p, const V3& pivot, const V3& axis_u, float rad) noexcept {
  return pivot + rotate_vec_axis(p - pivot, axis_u, rad);
}

V3 inv_rigid_pt(const Mat4& m, const V3& p) noexcept {
  const V3 d{p.x - m[12], p.y - m[13], p.z - m[14]};
  return {
      m[0] * d.x + m[1] * d.y + m[2]  * d.z,
      m[4] * d.x + m[5] * d.y + m[6]  * d.z,
      m[8] * d.x + m[9] * d.y + m[10] * d.z,
  };
}

V3 inv_rigid_dir(const Mat4& m, const V3& d) noexcept {
  return {
      m[0] * d.x + m[1] * d.y + m[2]  * d.z,
      m[4] * d.x + m[5] * d.y + m[6]  * d.z,
      m[8] * d.x + m[9] * d.y + m[10] * d.z,
  };
}

/// Extracts exact intrinsic/extrinsic Euler XYZ degrees from a column-major 3x3 orthogonal basis (R = Rz * Ry * Rx).
std::array<float, 3> basis_to_euler_xyz_deg(const V3& c0, const V3& c1, const V3& c2) noexcept {
  const float sy = std::clamp(-c0.z, -1.0f, 1.0f);
  const float ry = std::asin(sy);
  const float cy = std::cos(ry);
  float rx = 0.0f, rz = 0.0f;
  if (std::fabs(cy) > 1e-4f) {
    rx = std::atan2(c1.z, c2.z);
    rz = std::atan2(c0.y, c0.x);
  } else {
    rx = std::atan2(-c2.y, c1.y);
    rz = 0.0f;
  }
  return {rx * kRad2Deg, ry * kRad2Deg, rz * kRad2Deg};
}

struct Basis3 {
  V3 c0{1, 0, 0}, c1{0, 1, 0}, c2{0, 0, 1};
};

/// Builds a right-handed desired hand world basis `[c0, c1, c2]` matching our CT hand rest convention:
///   - `sgn * c0` = Radial/Thumb direction (`+X` Left, `-X` Right)
///   - `-c1`      = Distal direction (Wrist -> Knuckles -> Fingertips)
///   - `+c2`      = Palmar Normal (direction fingers curl INTO when closing!)
Basis3 build_hand_basis(float sgn, const V3& des_thumb_dir, const V3& des_palm_normal) noexcept {
  V3 c0 = norm3(des_thumb_dir) * sgn;
  V3 c2 = des_palm_normal - c0 * dot3(des_palm_normal, c0);
  if (len3(c2) < 1e-4f) c2 = cross3(c0, V3{0.0f, 0.0f, 1.0f});
  c2 = norm3(c2);
  const V3 c1 = norm3(cross3(c2, c0));
  c2 = norm3(cross3(c0, c1));
  return {c0, c1, c2};
}

/// Smooth orthonormal blend between two hand orientations (used during steer <-> gear-shift transitions!).
Basis3 blend_hand_basis(const Basis3& a, const Basis3& b, float t) noexcept {
  V3 c0 = lerp3(a.c0, b.c0, t);
  V3 c2 = lerp3(a.c2, b.c2, t);
  if (len3(c0) < 1e-4f) c0 = a.c0;
  c0 = norm3(c0);
  c2 = c2 - c0 * dot3(c2, c0);
  if (len3(c2) < 1e-4f) c2 = a.c2 - c0 * dot3(a.c2, c0);
  c2 = norm3(c2);
  const V3 c1 = norm3(cross3(c2, c0));
  c2 = norm3(cross3(c0, c1));
  return {c0, c1, c2};
}

/// Computes the exact back-calculated Wrist pivot world position so the Palm Grip Pocket lands
/// dead-center on `grip_center` with the palm facing `+basis.c2` against a cylinder/sphere of `tube_r_m`.
V3 wrist_target_from_palm_grip(const V3& grip_center, const Basis3& basis, float tube_r_m) noexcept {
  // Measured directly from clinical CT FullSkeleton206:
  //   Wrist -> Metacarpal head / proximal phalanx crease = 91 mm along distal (-c1),
  //   Palm surface thickness = 14 mm along palm normal (+c2) + grip tube radius!
  constexpr float kDistalOffsetM = 0.091f;
  const float palm_offset_m = 0.013f + std::clamp(tube_r_m, 0.010f, 0.032f);
  return grip_center + basis.c1 * kDistalOffsetM - basis.c2 * palm_offset_m;
}

/// Analytical 2-bone limb IK (`upper -> mid -> end`) in the parent joint's local rest frame.
TwoBoneIkResult solve_two_bone_limb_local(
    const V3& p_upper, const V3& p_mid, const V3& p_end,
    const V3& target_local, const V3& pole_dir_local,
    float bend_sign, float min_bend_deg, float max_bend_deg) noexcept {
  TwoBoneIkResult res{};
  const V3 u_vec = p_mid - p_upper;
  const V3 v_vec = p_end - p_mid;
  const float L1 = std::max(0.05f, len3(u_vec));
  const float L2 = std::max(0.05f, len3(v_vec));
  const V3 u_rest = u_vec * (1.0f / L1);

  V3 to_t = target_local - p_upper;
  float dist = len3(to_t);
  const float max_r = (L1 + L2) * 0.992f;
  const float min_r = std::fabs(L1 - L2) + 0.04f;
  if (dist > max_r) {
    dist = max_r;
    res.clamped_to_max_reach = true;
  } else if (dist < min_r) {
    dist = min_r;
  }
  const V3 t_dir = norm3(to_t);

  V3 bend_n = pole_dir_local - t_dir * dot3(pole_dir_local, t_dir);
  if (len3(bend_n) < 1e-4f) bend_n = cross3(t_dir, {1.0f, 0.0f, 0.0f});
  bend_n = norm3(bend_n);

  const float cos_alpha = std::clamp((L1 * L1 + dist * dist - L2 * L2) / (2.0f * L1 * dist), -1.0f, 1.0f);
  const float sin_alpha = std::sqrt(std::max(0.0f, 1.0f - cos_alpha * cos_alpha));
  const V3 u_des = norm3(t_dir * cos_alpha + bend_n * sin_alpha);
  const V3 mid_des = p_upper + u_des * L1;
  const V3 end_des = p_upper + t_dir * dist;
  const V3 v_des = norm3(end_des - mid_des);

  const float cos_bend = std::clamp(dot3(u_des, v_des), -1.0f, 1.0f);
  const float beta_deg = std::clamp(std::acos(cos_bend) * kRad2Deg, min_bend_deg, max_bend_deg);

  V3 x_des = cross3(u_des, v_des) * bend_sign;
  if (len3(x_des) < 1e-4f) x_des = cross3(u_des, bend_n) * bend_sign;
  x_des = norm3(x_des);

  const V3 y_rest = u_rest * -1.0f;
  V3 x_rest = V3{1.0f, 0.0f, 0.0f} - y_rest * dot3({1.0f, 0.0f, 0.0f}, y_rest);
  x_rest = norm3(x_rest);
  const V3 z_rest = norm3(cross3(x_rest, y_rest));

  const V3 y_des = u_des * -1.0f;
  x_des = norm3(x_des - y_des * dot3(x_des, y_des));
  const V3 z_des = norm3(cross3(x_des, y_des));

  const V3 r_c0 = x_des * x_rest.x + y_des * y_rest.x + z_des * z_rest.x;
  const V3 r_c1 = x_des * x_rest.y + y_des * y_rest.y + z_des * z_rest.y;
  const V3 r_c2 = x_des * x_rest.z + y_des * y_rest.z + z_des * z_rest.z;

  res.upper_euler_deg = basis_to_euler_xyz_deg(r_c0, r_c1, r_c2);
  res.lower_euler_deg = {bend_sign * beta_deg, 0.0f, 0.0f};
  res.mid_joint_world_m = {mid_des.x, mid_des.y, mid_des.z};
  res.end_joint_world_m = {end_des.x, end_des.y, end_des.z};
  res.reach_error_mm = len3(end_des - target_local) * 1000.0f;
  return res;
}

V3 gear_gate_offset(GearSelector g, ShifterControlKind kind, int seq_pull) noexcept {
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
void eval_wheel_frame(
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
void eval_motorcycle_bars(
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
  grip_l = stem_top + bar_dir_l * (hw * 0.86f);
  grip_r = stem_top + bar_dir_r * (hw * 0.86f);
}

void append_tube_prop(
    anatomy::ProceduralBoneMesh& m, const V3& a, const V3& b, float r0, float r1,
    anatomy::BoneMaterialKind mat_k, int segs = 12) {
  const V3 d = b - a;
  const float l = len3(d);
  if (l < 1e-4f) return;
  const V3 tang = d * (1.0f / l);
  const V3 ref = (std::fabs(tang.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 u = norm3(cross3(tang, ref));
  const V3 v = norm3(cross3(tang, u));
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int ring = 0; ring < 2; ++ring) {
    const V3 c = (ring == 0) ? a : b;
    const float r = (ring == 0) ? r0 : r1;
    for (int i = 0; i < segs; ++i) {
      const float ang = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(segs);
      const V3 n = u * std::cos(ang) + v * std::sin(ang);
      const V3 p = c + n * r;
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(n.x);   m.normals.push_back(n.y);   m.normals.push_back(n.z);
      m.vertex_ao.push_back(228u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
  }
  for (int i = 0; i < segs; ++i) {
    const int j = (i + 1) % segs;
    const uint32_t i0 = base + static_cast<uint32_t>(i);
    const uint32_t i1 = base + static_cast<uint32_t>(j);
    const uint32_t i2 = base + static_cast<uint32_t>(segs + i);
    const uint32_t i3 = base + static_cast<uint32_t>(segs + j);
    m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
    m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
  }
  const uint32_t c0 = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.push_back(a.x); m.positions.push_back(a.y); m.positions.push_back(a.z);
  m.normals.push_back(-tang.x); m.normals.push_back(-tang.y); m.normals.push_back(-tang.z);
  m.vertex_ao.push_back(220u); m.vertex_joint_id.push_back(0u); m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
  const uint32_t c1 = c0 + 1u;
  m.positions.push_back(b.x); m.positions.push_back(b.y); m.positions.push_back(b.z);
  m.normals.push_back(tang.x); m.normals.push_back(tang.y); m.normals.push_back(tang.z);
  m.vertex_ao.push_back(220u); m.vertex_joint_id.push_back(0u); m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
  for (int i = 0; i < segs; ++i) {
    const int j = (i + 1) % segs;
    m.indices.push_back(c0); m.indices.push_back(base + static_cast<uint32_t>(j)); m.indices.push_back(base + static_cast<uint32_t>(i));
    m.indices.push_back(c1); m.indices.push_back(base + static_cast<uint32_t>(segs + i)); m.indices.push_back(base + static_cast<uint32_t>(segs + j));
  }
}

void append_sphere_prop(
    anatomy::ProceduralBoneMesh& m, const V3& ctr, float rad, anatomy::BoneMaterialKind mat_k) {
  constexpr int kLat = 10, kLon = 14;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int la = 0; la <= kLat; ++la) {
    const float phi = -0.5f * kPi + kPi * static_cast<float>(la) / static_cast<float>(kLat);
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int lo = 0; lo < kLon; ++lo) {
      const float th = 2.0f * kPi * static_cast<float>(lo) / static_cast<float>(kLon);
      const V3 n{cp * std::cos(th), sp, cp * std::sin(th)};
      const V3 p = ctr + n * rad;
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(n.x);   m.normals.push_back(n.y);   m.normals.push_back(n.z);
      m.vertex_ao.push_back(235u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
  }
  for (int la = 0; la < kLat; ++la) {
    for (int lo = 0; lo < kLon; ++lo) {
      const int ln = (lo + 1) % kLon;
      const uint32_t i0 = base + static_cast<uint32_t>(la * kLon + lo);
      const uint32_t i1 = base + static_cast<uint32_t>(la * kLon + ln);
      const uint32_t i2 = base + static_cast<uint32_t>((la + 1) * kLon + lo);
      const uint32_t i3 = base + static_cast<uint32_t>((la + 1) * kLon + ln);
      m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
      m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
    }
  }
}

void append_torus_prop(
    anatomy::ProceduralBoneMesh& m, const V3& hub, const V3& w_right, const V3& w_up, const V3& w_axis,
    float R, float r, anatomy::BoneMaterialKind mat_k) {
  constexpr int kMaj = 40, kMin = 12;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int i = 0; i < kMaj; ++i) {
    const float th = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kMaj);
    const V3 rad_d = w_right * std::cos(th) + w_up * std::sin(th);
    const V3 ring_c = hub + rad_d * R;
    for (int j = 0; j < kMin; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kMin);
      const V3 n = rad_d * std::cos(ph) + w_axis * std::sin(ph);
      const V3 p = ring_c + n * r;
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(n.x);   m.normals.push_back(n.y);   m.normals.push_back(n.z);
      m.vertex_ao.push_back(230u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
  }
  for (int i = 0; i < kMaj; ++i) {
    const int in = (i + 1) % kMaj;
    for (int j = 0; j < kMin; ++j) {
      const int jn = (j + 1) % kMin;
      const uint32_t i0 = base + static_cast<uint32_t>(i * kMin + j);
      const uint32_t i1 = base + static_cast<uint32_t>(in * kMin + j);
      const uint32_t i2 = base + static_cast<uint32_t>(i * kMin + jn);
      const uint32_t i3 = base + static_cast<uint32_t>(in * kMin + jn);
      m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
      m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
    }
  }
}

void append_box_prop(
    anatomy::ProceduralBoneMesh& m, const V3& ctr, const V3& ax, const V3& ay, const V3& az,
    float hx, float hy, float hz, anatomy::BoneMaterialKind mat_k) {
  const V3 corners[8] = {
      ctr - ax * hx - ay * hy - az * hz, ctr + ax * hx - ay * hy - az * hz,
      ctr + ax * hx + ay * hy - az * hz, ctr - ax * hx + ay * hy - az * hz,
      ctr - ax * hx - ay * hy + az * hz, ctr + ax * hx - ay * hy + az * hz,
      ctr + ax * hx + ay * hy + az * hz, ctr - ax * hx + ay * hy + az * hz,
  };
  const int faces[6][4] = {
      {4, 5, 6, 7}, {1, 0, 3, 2}, {5, 1, 2, 6}, {0, 4, 7, 3}, {7, 6, 2, 3}, {0, 1, 5, 4},
  };
  const V3 fnorms[6] = {az, az * -1.0f, ax, ax * -1.0f, ay, ay * -1.0f};
  for (int f = 0; f < 6; ++f) {
    const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
    for (int k = 0; k < 4; ++k) {
      const V3& p = corners[faces[f][k]];
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(fnorms[f].x); m.normals.push_back(fnorms[f].y); m.normals.push_back(fnorms[f].z);
      m.vertex_ao.push_back(228u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
    m.indices.push_back(base + 0u); m.indices.push_back(base + 1u); m.indices.push_back(base + 2u);
    m.indices.push_back(base + 0u); m.indices.push_back(base + 2u); m.indices.push_back(base + 3u);
  }
}

std::string to_lower_ascii(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (char c : s) o.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return o;
}

}  // namespace

CockpitSpec make_vehicle_cockpit_preset(VehiclePresetKind preset) noexcept {
  CockpitSpec c{};
  c.preset = preset;
  switch (preset) {
    case VehiclePresetKind::CompactCar:
      c.steering_kind = SteeringControlKind::CircularWheel;
      c.shifter_kind = ShifterControlKind::FloorHPattern;
      c.pedal_layout = PedalLayoutKind::ThreePedalHanging;
      c.backrest_recline_deg = 15.0f;
      c.hip_straddle_splay_deg = 11.0f;
      c.wheel_radius_m = 0.175f;  // 350 mm compact hatchback wheel
      c.rim_tube_radius_m = 0.017f;
      c.wheel_tilt_deg = 22.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.42f, 0.36f};
      c.shifter_rel_pelvis_m = {-0.26f, 0.19f, 0.34f};
      c.shifter_stalk_len_m = 0.16f;
      c.pedals_rel_pelvis_m = {0.0f, -0.32f, 0.64f};
      c.pedal_spacing_m = 0.115f;
      break;
    case VehiclePresetKind::CityBus:
      c.steering_kind = SteeringControlKind::CircularWheel;
      c.shifter_kind = ShifterControlKind::FloorTallBusLever;
      c.pedal_layout = PedalLayoutKind::BusFloorHinged;
      c.backrest_recline_deg = 6.0f;   // Upright commercial bus driver posture
      c.hip_straddle_splay_deg = 13.0f;
      c.wheel_radius_m = 0.225f;       // Giant 450 mm commercial bus steering wheel!
      c.rim_tube_radius_m = 0.019f;
      c.wheel_tilt_deg = 56.0f;        // Classic flat city bus wheel tilt (clears lower ribs & thighs cleanly!)
      c.wheel_rel_pelvis_m = {0.0f, 0.39f, 0.36f};
      c.shifter_rel_pelvis_m = {-0.26f, 0.24f, 0.28f};
      c.shifter_stalk_len_m = 0.44f;   // Tall floor-mounted bus gear lever
      c.pedals_rel_pelvis_m = {0.0f, -0.39f, 0.56f};
      c.pedal_spacing_m = 0.145f;
      break;
    case VehiclePresetKind::Motorcycle:
      c.steering_kind = SteeringControlKind::Handlebars;
      c.shifter_kind = ShifterControlKind::FootToeLever;
      c.pedal_layout = PedalLayoutKind::MotorcyclePegs;
      c.backrest_recline_deg = -24.0f;  // Athletic forward sportbike torso tuck!
      c.hip_straddle_splay_deg = 25.0f; // Straddling motorcycle fuel tank!
      c.wheel_radius_m = 0.16f;
      c.rim_tube_radius_m = 0.017f;
      c.handlebar_half_width_m = 0.33f; // 660 mm clip-on / streetfighter bars
      c.handlebar_sweep_deg = 18.0f;
      c.handlebar_drop_deg = 8.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.30f, 0.44f};
      c.pedals_rel_pelvis_m = {0.0f, -0.36f, 0.12f};  // Rearset pegs underneath rider hips!
      c.pedal_spacing_m = 0.22f;
      break;
    case VehiclePresetKind::FormulaGT:
      c.steering_kind = SteeringControlKind::ButterflyYoke;
      c.shifter_kind = ShifterControlKind::WheelPaddles;
      c.pedal_layout = PedalLayoutKind::TwoPedalAutomatic;
      c.backrest_recline_deg = 30.0f;   // Deeply reclined Formula/GT racing tub
      c.hip_straddle_splay_deg = 9.0f;
      c.wheel_radius_m = 0.145f;        // Compact 290 mm F1/GT butterfly yoke!
      c.rim_tube_radius_m = 0.016f;
      c.wheel_tilt_deg = 14.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.39f, 0.29f};
      c.pedals_rel_pelvis_m = {0.0f, -0.14f, 0.70f};  // High raised racing pedal box!
      c.pedal_spacing_m = 0.120f;
      break;
    case VehiclePresetKind::RallySequential:
      c.steering_kind = SteeringControlKind::CircularWheel;
      c.shifter_kind = ShifterControlKind::SequentialRallyStick;
      c.pedal_layout = PedalLayoutKind::ThreePedalHanging;
      c.backrest_recline_deg = 12.0f;
      c.hip_straddle_splay_deg = 12.0f;
      c.wheel_radius_m = 0.165f;        // 330 mm deep-dish rally wheel
      c.rim_tube_radius_m = 0.017f;
      c.wheel_tilt_deg = 17.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.42f, 0.35f};
      c.shifter_rel_pelvis_m = {-0.23f, 0.34f, 0.35f};  // High close-to-wheel sequential rally lever!
      c.shifter_stalk_len_m = 0.34f;
      c.pedals_rel_pelvis_m = {0.0f, -0.30f, 0.65f};
      c.pedal_spacing_m = 0.105f;
      break;
  }
  return c;
}

VehiclePresetKind parse_vehicle_preset(std::string_view token) noexcept {
  const std::string t = to_lower_ascii(token);
  if (t.find("bus") != std::string::npos || t.find("truck") != std::string::npos) return VehiclePresetKind::CityBus;
  if (t.find("moto") != std::string::npos || t.find("bike") != std::string::npos || t.find("cycle") != std::string::npos) {
    return VehiclePresetKind::Motorcycle;
  }
  if (t.find("f1") != std::string::npos || t.find("form") != std::string::npos || t.find("gt") != std::string::npos ||
      t.find("yoke") != std::string::npos) {
    return VehiclePresetKind::FormulaGT;
  }
  if (t.find("rally") != std::string::npos || t.find("seq") != std::string::npos) return VehiclePresetKind::RallySequential;
  return VehiclePresetKind::CompactCar;
}

DriveSimControlInputs evaluate_drivesim_animation_inputs(VehiclePresetKind preset, float t_sec) noexcept {
  DriveSimControlInputs inp{};
  auto smooth01 = [](float a, float b, float x) {
    const float u = std::clamp((x - a) / std::max(1e-4f, b - a), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
  };

  switch (preset) {
    case VehiclePresetKind::CompactCar: {
      // 12-second city drive loop: corner left -> turn signal -> clutch + shift 2->3 -> corner right -> brake!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 12.0f);
      inp.steer_angle_deg = 165.0f * std::sin(cyc * (2.0f * kPi / 12.0f)) + 45.0f * std::sin(cyc * (4.0f * kPi / 12.0f));
      const float sh_in  = smooth01(2.6f, 3.2f, cyc) * (1.0f - smooth01(4.3f, 4.9f, cyc));
      const float sh_in2 = smooth01(8.2f, 8.8f, cyc) * (1.0f - smooth01(9.7f, 10.3f, cyc));
      inp.shifting_blend_01 = std::max(sh_in, sh_in2);
      inp.gear = (cyc < 3.7f) ? GearSelector::Gear2 : ((cyc < 9.2f) ? GearSelector::Gear3 : GearSelector::Gear4);
      inp.clutch_01 = std::clamp(inp.shifting_blend_01 * 1.15f, 0.0f, 1.0f);
      inp.brake_01 = smooth01(5.4f, 6.0f, cyc) * (1.0f - smooth01(6.8f, 7.5f, cyc));
      inp.throttle_01 = std::clamp((1.0f - inp.clutch_01) * (1.0f - inp.brake_01) * (0.35f + 0.35f * std::sin(cyc)), 0.0f, 0.9f);
      inp.turn_signal = (cyc > 0.6f && cyc < 2.2f) ? -1 : ((cyc > 6.8f && cyc < 8.0f) ? 1 : 0);
      break;
    }
    case VehiclePresetKind::CityBus: {
      // 14-second sweeping bus intersection turns (-320..+320 deg hand-over-hand) + tall bus gear shift + wide pedals!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 14.0f);
      inp.steer_angle_deg = 290.0f * std::sin(cyc * (2.0f * kPi / 14.0f));
      inp.shifting_blend_01 = smooth01(5.6f, 6.4f, cyc) * (1.0f - smooth01(7.8f, 8.6f, cyc));
      inp.gear = (cyc < 7.0f) ? GearSelector::Gear2 : GearSelector::Gear3;
      inp.clutch_01 = std::clamp(inp.shifting_blend_01 * 1.1f, 0.0f, 1.0f);
      inp.brake_01 = smooth01(10.5f, 11.4f, cyc) * (1.0f - smooth01(12.6f, 13.5f, cyc));
      inp.throttle_01 = std::clamp((1.0f - inp.clutch_01) * (1.0f - inp.brake_01) * 0.55f, 0.0f, 0.85f);
      inp.turn_signal = (cyc > 1.0f && cyc < 3.4f) ? -1 : 0;
      break;
    }
    case VehiclePresetKind::Motorcycle: {
      // 10-second canyon lean & throttle roll: lean left/right, counter-steer yaw, clutch+toe upshift, front brake pull!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 10.0f);
      const float s = std::sin(cyc * (2.0f * kPi / 10.0f));
      inp.rider_lean_deg = 16.0f * s;
      inp.steer_angle_deg = 14.0f * s;
      inp.clutch_01 = smooth01(3.8f, 4.2f, cyc) * (1.0f - smooth01(4.7f, 5.1f, cyc));
      inp.shifting_blend_01 = inp.clutch_01;
      inp.brake_01 = smooth01(7.0f, 7.6f, cyc) * (1.0f - smooth01(8.5f, 9.1f, cyc));
      inp.throttle_01 = std::clamp((1.0f - inp.brake_01) * (1.0f - inp.clutch_01) * (0.45f + 0.45f * std::cos(cyc * 1.2f)), 0.0f, 0.95f);
      break;
    }
    case VehiclePresetKind::FormulaGT: {
      // 8-second rapid chicane steering + crisp fingertip paddle upshift/downshift + 2-pedal left-foot braking!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 8.0f);
      inp.steer_angle_deg = 95.0f * std::sin(cyc * (2.0f * kPi / 8.0f)) + 30.0f * std::sin(cyc * (4.0f * kPi / 8.0f));
      inp.shifting_blend_01 = smooth01(2.2f, 2.5f, cyc) * (1.0f - smooth01(2.8f, 3.1f, cyc));
      inp.brake_01 = smooth01(4.2f, 4.7f, cyc) * (1.0f - smooth01(5.6f, 6.2f, cyc));
      inp.throttle_01 = std::clamp(1.0f - inp.brake_01, 0.0f, 1.0f);
      inp.clutch_01 = 0.0f;
      break;
    }
    case VehiclePresetKind::RallySequential: {
      // 9-second gravel stage: rapid steering corrections + crisp sequential stick pull/push!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 9.0f);
      inp.steer_angle_deg = 190.0f * std::sin(cyc * (2.0f * kPi / 9.0f));
      const float pull_u = smooth01(2.4f, 2.8f, cyc) * (1.0f - smooth01(3.4f, 3.8f, cyc));
      const float push_d = smooth01(6.2f, 6.6f, cyc) * (1.0f - smooth01(7.2f, 7.6f, cyc));
      inp.shifting_blend_01 = std::max(pull_u, push_d);
      inp.sequential_pull = (pull_u > 0.25f) ? 1 : ((push_d > 0.25f) ? -1 : 0);
      inp.clutch_01 = push_d * 0.85f;
      inp.brake_01 = push_d * 0.70f;
      inp.throttle_01 = std::clamp((1.0f - inp.brake_01) * 0.85f, 0.0f, 1.0f);
      break;
    }
  }
  return inp;
}

HandArticulation20DOF evaluate_hand_grip_20dof(
    HandGripKind grip, float closure_01, int stalk_dir) noexcept {
  HandArticulation20DOF h{};
  h.grip = grip;
  const float c = std::clamp(closure_01, 0.0f, 1.0f);
  h.grip_closure_01 = c;

  switch (grip) {
    case HandGripKind::OpenRelaxed:
      h.thumb_deg = {12.0f, 20.0f, 10.0f, 8.0f};
      h.fingers_deg = {{{14.0f, 18.0f, 10.0f, 4.0f}, {16.0f, 20.0f, 10.0f, 0.0f},
                        {18.0f, 22.0f, 12.0f, -3.0f}, {20.0f, 24.0f, 14.0f, -6.0f}}};
      h.wrist_pronation_deg = 0.0f;
      h.estimated_grip_force_n = 0.0f;
      break;
    case HandGripKind::SteeringWheelRimGrip:
      // Deep full-cylinder wrap around 32-38 mm rim: fingers curl 72/82/48 deg around rim + opposed thumb locks over!
      h.thumb_deg = {48.0f * c, 36.0f * c, 38.0f * c, 32.0f * c};
      h.fingers_deg = {{{68.0f * c, 80.0f * c, 46.0f * c,  2.0f},
                        {72.0f * c, 84.0f * c, 48.0f * c,  0.0f},
                        {74.0f * c, 84.0f * c, 50.0f * c, -2.0f},
                        {76.0f * c, 82.0f * c, 50.0f * c, -4.0f}}};
      h.wrist_pronation_deg = 22.0f;
      h.estimated_grip_force_n = 92.0f * c;
      break;
    case HandGripKind::HandlebarGrip:
      // Tight motorcycle throttle/grip power wrap (34 mm bar)
      h.thumb_deg = {52.0f * c, 34.0f * c, 42.0f * c, 34.0f * c};
      h.fingers_deg = {{{74.0f * c, 86.0f * c, 50.0f * c,  1.0f},
                        {76.0f * c, 88.0f * c, 52.0f * c,  0.0f},
                        {78.0f * c, 88.0f * c, 52.0f * c, -1.0f},
                        {78.0f * c, 86.0f * c, 50.0f * c, -3.0f}}};
      h.wrist_pronation_deg = 78.0f;
      h.estimated_grip_force_n = 115.0f * c;
      break;
    case HandGripKind::HandlebarLeverPull:
      // Authentic 2-finger motorcycle brake/clutch squeeze: Index+Middle hooked forward on lever, Ring+Pinky+Thumb on bar!
      h.thumb_deg = {50.0f, 34.0f, 40.0f, 32.0f};
      h.fingers_deg = {{{26.0f + 22.0f * c, 38.0f + 26.0f * c, 28.0f + 16.0f * c,  3.0f},
                        {28.0f + 22.0f * c, 40.0f + 26.0f * c, 30.0f + 16.0f * c,  1.0f},
                        {76.0f,             86.0f,             50.0f,             -2.0f},
                        {78.0f,             84.0f,             48.0f,             -4.0f}}};
      h.wrist_pronation_deg = 78.0f;
      h.estimated_grip_force_n = 78.0f * (0.4f + 0.6f * c);
      break;
    case HandGripKind::GearKnobPalmGrip:
      // Spherical 50 mm gear knob cupped firmly in palm with splayed fingers draping down around sphere!
      h.thumb_deg = {50.0f * c, 42.0f * c, 34.0f * c, 28.0f * c};
      h.fingers_deg = {{{48.0f * c, 56.0f * c, 36.0f * c,  8.0f},
                        {52.0f * c, 58.0f * c, 38.0f * c,  2.0f},
                        {54.0f * c, 60.0f * c, 40.0f * c, -4.0f},
                        {56.0f * c, 60.0f * c, 40.0f * c, -9.0f}}};
      h.wrist_pronation_deg = 68.0f;
      h.estimated_grip_force_n = 62.0f * c;
      break;
    case HandGripKind::SequentialStickGrip:
      // Tight vertical cylindrical grasp on tall sequential rally lever
      h.thumb_deg = {52.0f * c, 36.0f * c, 40.0f * c, 32.0f * c};
      h.fingers_deg = {{{72.0f * c, 82.0f * c, 46.0f * c,  2.0f},
                        {74.0f * c, 84.0f * c, 48.0f * c,  0.0f},
                        {76.0f * c, 84.0f * c, 48.0f * c, -2.0f},
                        {78.0f * c, 82.0f * c, 48.0f * c, -4.0f}}};
      h.wrist_pronation_deg = 12.0f;
      h.estimated_grip_force_n = 110.0f * c;
      break;
    case HandGripKind::StalkFingerFlick: {
      const float flick = (stalk_dir > 0) ? -12.0f : ((stalk_dir < 0) ? 16.0f : 0.0f);
      h.thumb_deg = {46.0f, 34.0f, 34.0f, 26.0f};
      h.fingers_deg = {{{14.0f + flick, 20.0f, 12.0f,  5.0f},
                        {18.0f + flick, 22.0f, 14.0f,  2.0f},
                        {72.0f,         82.0f, 48.0f, -2.0f},
                        {76.0f,         84.0f, 50.0f, -4.0f}}};
      h.wrist_pronation_deg = 18.0f;
      h.estimated_grip_force_n = 38.0f;
      break;
    }
    case HandGripKind::PaddleShiftPull:
      // F1/GT fingertip paddle pull: Middle & Ring fingers pull behind-wheel paddle while Thumb+Index+Pinky grip yoke!
      h.thumb_deg = {46.0f, 34.0f, 34.0f, 26.0f};
      h.fingers_deg = {{{66.0f,            76.0f,            44.0f,  2.0f},
                        {34.0f + 26.0f*c,  44.0f + 24.0f*c,  28.0f,  0.0f},
                        {36.0f + 26.0f*c,  46.0f + 24.0f*c,  30.0f, -2.0f},
                        {72.0f,            80.0f,            46.0f, -4.0f}}};
      h.wrist_pronation_deg = 14.0f;
      h.estimated_grip_force_n = 68.0f;
      break;
    case HandGripKind::PowerFist:
      h.thumb_deg = {56.0f * c, 24.0f, 52.0f * c, 58.0f * c};
      h.fingers_deg = {{{84.0f * c, 96.0f * c, 66.0f * c,  0.0f},
                        {86.0f * c, 98.0f * c, 68.0f * c,  0.0f},
                        {86.0f * c, 98.0f * c, 68.0f * c,  0.0f},
                        {88.0f * c, 96.0f * c, 66.0f * c,  0.0f}}};
      h.wrist_pronation_deg = 35.0f;
      h.estimated_grip_force_n = 320.0f * c;
      break;
    case HandGripKind::PrecisionPinch:
      h.thumb_deg = {58.0f * c, 36.0f, 28.0f * c, 34.0f * c};
      h.fingers_deg = {{{48.0f * c, 54.0f * c, 38.0f * c,  2.0f},
                        {28.0f * c, 34.0f * c, 20.0f * c, -2.0f},
                        {22.0f * c, 26.0f * c, 14.0f * c, -4.0f},
                        {20.0f * c, 24.0f * c, 12.0f * c, -6.0f}}};
      h.wrist_pronation_deg = 18.0f;
      h.estimated_grip_force_n = 48.0f * c;
      break;
  }
  return h;
}

DriveSimCockpitPose solve_drivesim_cockpit_pose(
    const anatomy::SkeletonRig& rig,
    const CockpitSpec& cockpit,
    const DriveSimControlInputs& inputs,
    bool enable_self_collision_guard) noexcept {
  DriveSimCockpitPose out{};
  for (auto& v : out.joint_euler_deg) v = {0.0f, 0.0f, 0.0f};

  // 1. Vehicle-Adaptive Spine & Torso Posture (from upright Bus / reclined F1 tub to forward Motorcycle tuck!)
  const float recline = std::clamp(cockpit.backrest_recline_deg, -34.0f, 38.0f);
  const float steer_clamped = std::clamp(inputs.steer_angle_deg, -540.0f, 540.0f);
  const float gaze_yaw = std::clamp(steer_clamped * 0.065f + inputs.rider_lean_deg * 0.55f, -22.0f, 22.0f);
  const float lean_roll = std::clamp(inputs.rider_lean_deg, -28.0f, 28.0f);

  if (recline < 0.0f) {
    // Forward sportbike/motorcycle aerodynamic tuck: pelvis pitches forward, neck extends to look up down the road!
    const float tuck = -recline;
    out.root_rot_deg       = { tuck * 0.55f, 0.0f, lean_roll * 0.40f};
    out.joint_euler_deg[1] = { tuck * 0.35f, 0.0f, lean_roll * 0.30f};
    out.joint_euler_deg[2] = { tuck * 0.35f, 0.0f, lean_roll * 0.25f};
    out.joint_euler_deg[3] = {-tuck * 0.55f, gaze_yaw * 0.6f, -lean_roll * 0.35f};
    out.joint_euler_deg[4] = {-tuck * 0.45f, gaze_yaw * 0.4f, -lean_roll * 0.25f};
    out.joint_euler_deg[6] = {-6.0f,  10.0f,  4.0f};
    out.joint_euler_deg[7] = {-6.0f, -10.0f, -4.0f};
  } else {
    const float flat_bias = std::clamp((cockpit.wheel_tilt_deg - 32.0f) / 30.0f, 0.0f, 1.0f);
    out.root_rot_deg       = {-recline * 0.44f, 0.0f, 0.0f};
    out.joint_euler_deg[1] = {-recline * 0.24f + 4.0f * flat_bias, 0.0f, 0.0f};
    out.joint_euler_deg[2] = { recline * 0.42f + 6.0f * flat_bias, 0.0f, 0.0f};
    out.joint_euler_deg[3] = { recline * 0.22f - 4.0f * flat_bias, gaze_yaw * 0.6f, 0.0f};
    out.joint_euler_deg[4] = { 2.0f,                               gaze_yaw * 0.4f, 0.0f};
    out.joint_euler_deg[6] = {-4.0f,  8.0f + 8.0f * flat_bias,  2.0f};
    out.joint_euler_deg[7] = {-4.0f, -8.0f - 8.0f * flat_bias, -2.0f};
  }

  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);

  // 2. Evaluate Exact World Grip Centers + Desired Hand Orientations for ANY Steering / Shifter Setup!
  V3 grip_l{}, grip_r{};
  Basis3 basis_l{}, basis_r{};
  float r_tube_l = cockpit.rim_tube_radius_m;
  float r_tube_r = cockpit.rim_tube_radius_m;

  if (cockpit.steering_kind == SteeringControlKind::Handlebars) {
    V3 stem, bar_l, bar_r, fork_ax;
    eval_motorcycle_bars(rig, cockpit, inputs, 0.0f, stem, grip_l, grip_r, bar_l, bar_r, fork_ax);
    // Thumbs point INWARD (-bar_dir) toward steering stem; palms face DOWN-FORWARD onto grips!
    const V3 base_palm = norm3({0.0f, -0.84f, 0.54f});
    // Right-hand twist throttle physically rolls the right wrist backward as throttle_01 increases!
    const float twist_rad = std::clamp(inputs.throttle_01, 0.0f, 1.0f) * 34.0f * kDeg2Rad;
    const V3 palm_r = norm3(rotate_vec_axis(base_palm, bar_r, twist_rad));
    basis_l = build_hand_basis(+1.0f, bar_l * -1.0f, base_palm);
    basis_r = build_hand_basis(-1.0f, bar_r * -1.0f, palm_r);

    out.hand_left = (inputs.clutch_01 > 0.12f)
                        ? evaluate_hand_grip_20dof(HandGripKind::HandlebarLeverPull, inputs.clutch_01)
                        : evaluate_hand_grip_20dof(HandGripKind::HandlebarGrip, 0.92f);
    out.hand_right = (inputs.brake_01 > 0.12f)
                         ? evaluate_hand_grip_20dof(HandGripKind::HandlebarLeverPull, inputs.brake_01)
                         : evaluate_hand_grip_20dof(HandGripKind::HandlebarGrip, 0.92f);
  } else {
    V3 hub, w_right, w_up, w_axis;
    eval_wheel_frame(rig, cockpit, 0.0f, hub, w_right, w_up, w_axis);

    const float flat_bias = std::clamp((cockpit.wheel_tilt_deg - 32.0f) / 30.0f, 0.0f, 1.0f);
    // On flat horizontal bus wheels (>35 deg tilt), drivers hold slightly closer to 8:20 / 3:40
    // so arms never hyper-extend across the far windshield edge of a 450-500 mm rim!
    const float base_l = (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) ? 0.0f : (12.0f - 28.0f * flat_bias);
    const float base_r = (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) ? 180.0f : (168.0f + 28.0f * flat_bias);
    float ang_l = base_l - steer_clamped;
    float ang_r = base_r - steer_clamped;
    float lift_l = 0.0f, lift_r = 0.0f;

    auto wrap_hand_crossover = [&](float raw_deg, float rest_deg, float min_ok, float max_ok, float& out_lift) -> float {
      if (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) {
        return std::clamp(raw_deg, rest_deg - 115.0f, rest_deg + 115.0f);
      }
      if (raw_deg < min_ok || raw_deg > max_ok) {
        out.hand_over_hand_crossover_active = true;
        const float cyc = std::fmod(std::max(0.0f, std::fabs(steer_clamped) - 86.0f), 140.0f) / 140.0f;
        if (cyc > 0.65f) {
          const float u = (cyc - 0.65f) / 0.35f;
          out_lift = 0.044f * std::sin(kPi * u);
        }
        return rest_deg + (raw_deg > max_ok ? 40.0f : -40.0f) * (1.0f - cyc);
      }
      return raw_deg;
    };
    const float span_ok = 84.0f - 18.0f * flat_bias;
    ang_l = wrap_hand_crossover(ang_l, base_l, base_l - span_ok, base_l + span_ok, lift_l);
    ang_r = wrap_hand_crossover(ang_r, base_r, base_r - span_ok, base_r + span_ok, lift_r);
    // Guarantee realistic >= 68 deg rim separation during crossovers so hands never collide on the rim!
    if (std::fabs(ang_r - ang_l) < 68.0f) {
      const float mid_a = 0.5f * (ang_l + ang_r);
      ang_l = mid_a - 34.0f;
      ang_r = mid_a + 34.0f;
    }

    auto wheel_grip = [&](float sgn, float deg, float lift_m, V3& out_pt, Basis3& out_b) {
      const float rad = deg * kDeg2Rad;
      const V3 r_out = w_right * std::cos(rad) + w_up * std::sin(rad);
      out_pt = hub + r_out * cockpit.wheel_radius_m - w_axis * lift_m;
      // Thumb runs tangent along rim (+w_up at 9 & 3 o'clock); palm faces inward toward hub & forward onto rim!
      const V3 thumb_dir = norm3(cross3(w_axis, r_out) * sgn);
      const V3 palm_dir  = norm3(r_out * -0.82f + w_axis * 0.57f);
      out_b = build_hand_basis(sgn, thumb_dir, palm_dir);
    };
    wheel_grip(+1.0f, ang_l, lift_l, grip_l, basis_l);
    wheel_grip(-1.0f, ang_r, lift_r, grip_r, basis_r);

    out.hand_left  = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, lift_l > 0.01f ? 0.22f : 0.92f);
    out.hand_right = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, lift_r > 0.01f ? 0.22f : 0.92f);

    // Turn-signal stalk finger flick (left hand extends index+middle onto stalk while keeping rim grasp!)
    if (inputs.turn_signal != 0 && lift_l < 0.005f) {
      grip_l = grip_l - w_axis * 0.010f + w_up * (inputs.turn_signal > 0 ? 0.012f : -0.012f);
      out.hand_left = evaluate_hand_grip_20dof(HandGripKind::StalkFingerFlick, 0.88f, inputs.turn_signal);
    }

    // Gear Shifting: Paddle shift (on-wheel fingertips) vs Console H-pattern / Tall Bus Lever / Rally Sequential!
    const float sh_blend = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
    if (cockpit.shifter_kind == ShifterControlKind::WheelPaddles && sh_blend > 0.10f) {
      out.hand_right = evaluate_hand_grip_20dof(HandGripKind::PaddleShiftPull, sh_blend);
    } else if (sh_blend > 0.01f &&
               (cockpit.shifter_kind == ShifterControlKind::FloorHPattern ||
                cockpit.shifter_kind == ShifterControlKind::FloorTallBusLever ||
                cockpit.shifter_kind == ShifterControlKind::SequentialRallyStick)) {
      const auto& p0 = rig.joints[0].pivot;
      const float sh_x = cockpit.right_hand_drive ? -cockpit.shifter_rel_pelvis_m[0] : cockpit.shifter_rel_pelvis_m[0];
      const V3 g_off = gear_gate_offset(inputs.gear, cockpit.shifter_kind, inputs.sequential_pull);
      const V3 knob_w{
          p0[0] + sh_x + g_off.x,
          p0[1] + cockpit.shifter_rel_pelvis_m[1] + g_off.y,
          p0[2] + cockpit.shifter_rel_pelvis_m[2] + g_off.z,
      };
      const float shift_sgn = cockpit.right_hand_drive ? +1.0f : -1.0f;
      const bool is_seq = (cockpit.shifter_kind == ShifterControlKind::SequentialRallyStick);
      const Basis3 sh_basis = is_seq
                                  ? build_hand_basis(shift_sgn, {0.0f, 0.96f, 0.28f}, {-shift_sgn * 0.78f, 0.0f, 0.62f})
                                  : build_hand_basis(shift_sgn, {-shift_sgn * 0.92f, 0.0f, -0.38f}, {0.0f, -0.92f, 0.39f});
      const float sh_r = is_seq ? 0.018f : 0.024f;
      const HandGripKind gk = is_seq ? HandGripKind::SequentialStickGrip : HandGripKind::GearKnobPalmGrip;
      if (!cockpit.right_hand_drive) {
        grip_r = lerp3(grip_r, knob_w, sh_blend);
        basis_r = blend_hand_basis(basis_r, sh_basis, sh_blend);
        r_tube_r = r_tube_r * (1.0f - sh_blend) + sh_r * sh_blend;
        if (sh_blend > 0.45f) out.hand_right = evaluate_hand_grip_20dof(gk, 0.92f);
      } else {
        grip_l = lerp3(grip_l, knob_w, sh_blend);
        basis_l = blend_hand_basis(basis_l, sh_basis, sh_blend);
        r_tube_l = r_tube_l * (1.0f - sh_blend) + sh_r * sh_blend;
        if (sh_blend > 0.45f) out.hand_left = evaluate_hand_grip_20dof(gk, 0.92f);
      }
    }
  }

  // Exact back-calculated Wrist targets so the PALM POCKET sits flush on the rim/bar/knob!
  const V3 target_l = wrist_target_from_palm_grip(grip_l, basis_l, r_tube_l);
  const V3 target_r = wrist_target_from_palm_grip(grip_r, basis_r, r_tube_r);
  out.left_hand_target_world_m  = {target_l.x, target_l.y, target_l.z};
  out.right_hand_target_world_m = {target_r.x, target_r.y, target_r.z};
  out.left_grip_center_world_m  = {grip_l.x, grip_l.y, grip_l.z};
  out.right_grip_center_world_m = {grip_r.x, grip_r.y, grip_r.z};

  // 3. Solve Analytical 2-Bone Arm IK + Exact Post-FK Jacobian Refinement!
  auto fk_pt = [&](size_t j) -> V3 {
    const auto& p = rig.joints[j].pivot;
    const auto& m = mats[j];
    return {m[0]*p[0] + m[4]*p[1] + m[8]*p[2] + m[12],
            m[1]*p[0] + m[5]*p[1] + m[9]*p[2] + m[13],
            m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14]};
  };
  auto refine_limb_fk = [&](size_t j_up, size_t j_mid, size_t j_end, const V3& tgt_w,
                            float mid_min, float mid_max) {
    constexpr float kEps = 0.25f;
    for (int it = 0; it < 26; ++it) {
      compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
      const V3 cur = fk_pt(j_end);
      const V3 err = tgt_w - cur;
      if (len3(err) < 0.0004f) break;

      float* dof_ptrs[4] = {
          &out.joint_euler_deg[j_up][0],
          &out.joint_euler_deg[j_up][1],
          &out.joint_euler_deg[j_up][2],
          &out.joint_euler_deg[j_mid][0],
      };
      std::array<V3, 4> J{};
      float j2 = 1e-6f;
      for (int d = 0; d < 4; ++d) {
        const float orig = *dof_ptrs[d];
        *dof_ptrs[d] = orig + kEps;
        compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
        J[static_cast<size_t>(d)] = (fk_pt(j_end) - cur) * (1.0f / kEps);
        *dof_ptrs[d] = orig;
        j2 += dot3(J[static_cast<size_t>(d)], J[static_cast<size_t>(d)]);
      }
      for (int d = 0; d < 4; ++d) {
        const float step = std::clamp(0.76f * dot3(J[static_cast<size_t>(d)], err) / j2, -16.0f, 16.0f);
        *dof_ptrs[d] += step;
      }
      out.joint_euler_deg[j_mid][0] = std::clamp(out.joint_euler_deg[j_mid][0], mid_min, mid_max);
    }
  };

  for (int side = 0; side < 2; ++side) {
    const size_t j_par = (side == 0) ? 6u : 7u;
    const size_t j_sh  = (side == 0) ? 8u : 9u;
    const size_t j_el  = (side == 0) ? 10u : 11u;
    const size_t j_wr  = (side == 0) ? 12u : 13u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;

    const V3 p_sh{rig.joints[j_sh].pivot[0], rig.joints[j_sh].pivot[1], rig.joints[j_sh].pivot[2]};
    const V3 p_el{rig.joints[j_el].pivot[0], rig.joints[j_el].pivot[1], rig.joints[j_el].pivot[2]};
    const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};
    const V3 tgt_w = (side == 0) ? target_l : target_r;
    const V3 tgt_loc = inv_rigid_pt(mats[j_par], tgt_w);
    const V3 pole_loc = inv_rigid_dir(mats[j_par], {sgn * 0.90f, -0.74f, -0.26f});
    const auto ik = solve_two_bone_limb_local(p_sh, p_el, p_wr, tgt_loc, pole_loc, -1.0f, 8.0f, 140.0f);
    out.joint_euler_deg[j_sh] = ik.upper_euler_deg;
    out.joint_euler_deg[j_el] = ik.lower_euler_deg;
    refine_limb_fk(j_sh, j_el, j_wr, tgt_w, -142.0f, -6.0f);
  }

  // 4. Solve Exact Bilateral Foot-on-Pedal / Motorcycle Footpeg IK!
  const auto& p0 = rig.joints[0].pivot;
  const float sp_ped = std::clamp(cockpit.pedal_spacing_m, 0.08f, 0.28f);
  V3 ankle_tgt_l{}, ankle_tgt_r{};
  float ank_flex_l = 0.0f, ank_flex_r = 0.0f;

  if (cockpit.pedal_layout == PedalLayoutKind::MotorcyclePegs) {
    // Straddled motorcycle footpegs: ball/arch of foot rests directly on top of peg, toes reach forward to shift/brake levers!
    const float sh_toe = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
    const float brk_toe = std::clamp(inputs.brake_01, 0.0f, 1.0f);
    ankle_tgt_l = {p0[0] + sp_ped, p0[1] + cockpit.pedals_rel_pelvis_m[1] + 0.068f, p0[2] + cockpit.pedals_rel_pelvis_m[2] - 0.105f};
    ankle_tgt_r = {p0[0] - sp_ped, p0[1] + cockpit.pedals_rel_pelvis_m[1] + 0.068f, p0[2] + cockpit.pedals_rel_pelvis_m[2] - 0.105f};
    ank_flex_l = -10.0f - 14.0f * sh_toe;   // Left dorsiflexion hooking toe under gear lever!
    ank_flex_r = -6.0f + 18.0f * brk_toe;   // Right plantarflexion pressing rear brake lever!
  } else {
    const bool is_two = (cockpit.pedal_layout == PedalLayoutKind::TwoPedalAutomatic);
    const float ped_x_l = is_two ? (sp_ped * 0.65f) : (+sp_ped * 1.15f);
    const float ped_x_b = is_two ? (sp_ped * 0.65f) : (-sp_ped * 0.08f);
    const float ped_x_g = -sp_ped * 1.10f;

    const float l_dep = std::clamp(is_two ? inputs.brake_01 : inputs.clutch_01, 0.0f, 1.0f);
    const bool r_on_brake = (!is_two && inputs.brake_01 > 0.05f);
    const float r_dep = std::clamp(r_on_brake ? inputs.brake_01 : inputs.throttle_01, 0.0f, 1.0f);
    const float rx_ped = r_on_brake ? ped_x_b : ped_x_g;

    // Exact Ankle back-calculation: in seated posture, FootMeta1..5 ball-of-foot sits ~(+0.148 Z, -0.025 Y)
    // ahead of the talocrural ankle joint so the plantar ball of the foot presses flush onto the driver-facing pad!
    ankle_tgt_l = {
        p0[0] + cockpit.pedals_rel_pelvis_m[0] + ped_x_l,
        p0[1] + cockpit.pedals_rel_pelvis_m[1] + 0.026f - 0.016f * l_dep,
        p0[2] + cockpit.pedals_rel_pelvis_m[2] - 0.156f + 0.064f * l_dep,
    };
    ankle_tgt_r = {
        p0[0] + cockpit.pedals_rel_pelvis_m[0] + rx_ped,
        p0[1] + cockpit.pedals_rel_pelvis_m[1] + 0.026f - 0.016f * r_dep,
        p0[2] + cockpit.pedals_rel_pelvis_m[2] - 0.156f + 0.060f * r_dep,
    };
    ank_flex_l = -14.0f + 24.0f * l_dep;
    ank_flex_r = -14.0f + 24.0f * r_dep;
  }

  for (int side = 0; side < 2; ++side) {
    const size_t j_hip = (side == 0) ? 14u : 15u;
    const size_t j_kn  = (side == 0) ? 16u : 17u;
    const size_t j_an  = (side == 0) ? 18u : 19u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const V3 p_hip{rig.joints[j_hip].pivot[0], rig.joints[j_hip].pivot[1], rig.joints[j_hip].pivot[2]};
    const V3 p_kn {rig.joints[j_kn].pivot[0],  rig.joints[j_kn].pivot[1],  rig.joints[j_kn].pivot[2]};
    const V3 p_an {rig.joints[j_an].pivot[0],  rig.joints[j_an].pivot[1],  rig.joints[j_an].pivot[2]};
    const V3 tgt_w = (side == 0) ? ankle_tgt_l : ankle_tgt_r;
    const V3 tgt_loc = inv_rigid_pt(mats[0], tgt_w);
    const float knee_out = 0.22f + std::clamp((cockpit.hip_straddle_splay_deg - 10.0f) * 0.030f, 0.0f, 0.65f);
    const V3 pole_loc = inv_rigid_dir(mats[0], {sgn * knee_out, 0.72f, 0.68f});
    const auto ik = solve_two_bone_limb_local(p_hip, p_kn, p_an, tgt_loc, pole_loc, +1.0f, 14.0f, 132.0f);
    out.joint_euler_deg[j_hip] = ik.upper_euler_deg;
    out.joint_euler_deg[j_kn]  = ik.lower_euler_deg;
    refine_limb_fk(j_hip, j_kn, j_an, tgt_w, 10.0f, 135.0f);
    out.joint_euler_deg[j_an]  = {(side == 0) ? ank_flex_l : ank_flex_r, 0.0f, 0.0f};
  }

  // 5. Capsule Self-Collision Guard (keeps forearms off thighs, knees & thorax!)
  if (enable_self_collision_guard) {
    BodyCollisionOptions copts{};
    copts.enable_floor_guard = false;
    out.collision_report = solve_body_self_collisions(rig, out.joint_euler_deg, out.root_rot_deg, copts);
  }

  // 6. Exact Post-Collision Wrist Orientation Alignment (`R_wrist = R_fore^T * R_hand_des`)!
  //    Guarantees the palm faces straight INTO the steering rim / handlebar / knob in EVERY vehicle!
  compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
  for (int side = 0; side < 2; ++side) {
    const size_t j_el = (side == 0) ? 10u : 11u;
    const size_t j_wr = (side == 0) ? 12u : 13u;
    const Basis3& des = (side == 0) ? basis_l : basis_r;
    // Transform desired world columns into posed forearm frame `R_fore^T`
    const V3 lc0 = inv_rigid_dir(mats[j_el], des.c0);
    const V3 lc1 = inv_rigid_dir(mats[j_el], des.c1);
    const V3 lc2 = inv_rigid_dir(mats[j_el], des.c2);
    out.joint_euler_deg[j_wr] = basis_to_euler_xyz_deg(lc0, lc1, lc2);
  }

  // 7. Ground-truth Post-FK Wrist & Palm-Grip Reach Audit!
  compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
  auto eval_palm_w = [&](size_t j_wr, float tube_r) -> V3 {
    const V3 wr = fk_pt(j_wr);
    const auto& m = mats[j_wr];
    const V3 c1{m[4], m[5], m[6]};
    const V3 c2{m[8], m[9], m[10]};
    return wr - c1 * 0.091f + c2 * (0.013f + std::clamp(tube_r, 0.010f, 0.032f));
  };
  out.left_hand_reach_err_mm  = len3(fk_pt(12u) - target_l) * 1000.0f;
  out.right_hand_reach_err_mm = len3(fk_pt(13u) - target_r) * 1000.0f;
  out.left_palm_grip_err_mm   = len3(eval_palm_w(12u, r_tube_l) - grip_l) * 1000.0f;
  out.right_palm_grip_err_mm  = len3(eval_palm_w(13u, r_tube_r) - grip_r) * 1000.0f;
  return out;
}

void apply_drivesim_hand_articulation_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const DriveSimCockpitPose& pose,
    float floor_shift_y_m) {
  // Compute exact posed hand world frames so finger flexion axes match each posed palm 100% identically!
  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  compute_full_rig_and_spine_matrices(rig, pose.joint_euler_deg, pose.root_rot_deg, {0.0f, floor_shift_y_m, 0.0f}, mats, sp);

  std::unordered_map<std::string, anatomy::ProceduralBoneMesh*> by_name;
  by_name.reserve(skel.parts.size());
  for (auto& p : skel.parts) by_name.emplace(p.name, &p);

  auto mesh_centroid = [](const anatomy::ProceduralBoneMesh* m) -> V3 {
    if (!m || m->positions.empty()) return {};
    const size_t nv = m->positions.size() / 3u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (size_t i = 0; i < nv; ++i) {
      sx += m->positions[i * 3u]; sy += m->positions[i * 3u + 1u]; sz += m->positions[i * 3u + 2u];
    }
    return {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
  };

  auto extremal_end = [](const anatomy::ProceduralBoneMesh* m, const V3& dir_u) -> V3 {
    if (!m || m->positions.empty()) return {};
    const size_t nv = m->positions.size() / 3u;
    float pmin = 1e9f, pmax = -1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float pr = dot3({m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]}, dir_u);
      pmin = std::min(pmin, pr);
      pmax = std::max(pmax, pr);
    }
    const float thr = pmax - 0.14f * std::max(0.002f, pmax - pmin);
    double sx = 0.0, sy = 0.0, sz = 0.0;
    size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      if (dot3(p, dir_u) >= thr) { sx += p.x; sy += p.y; sz += p.z; ++cnt; }
    }
    if (cnt == 0u) return {m->positions[0], m->positions[1], m->positions[2]};
    return {static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sz / cnt)};
  };

  auto shared_joint_pivot = [&](const anatomy::ProceduralBoneMesh* prox, const anatomy::ProceduralBoneMesh* dist) -> V3 {
    const V3 cp = mesh_centroid(prox);
    const V3 cd = mesh_centroid(dist);
    const V3 dir = norm3(cd - cp);
    const V3 ep = extremal_end(prox, dir);
    const V3 ed = extremal_end(dist, dir * -1.0f);
    return (ep + ed) * 0.5f;
  };

  auto rotate_mesh = [](anatomy::ProceduralBoneMesh* m, const V3& pivot, const V3& axis_u, float rad) {
    if (!m || std::fabs(rad) < 1e-5f) return;
    const size_t nv = m->positions.size() / 3u;
    const bool has_n = (m->normals.size() == nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      const V3 rp = rotate_pt_axis(p, pivot, axis_u, rad);
      m->positions[i * 3u] = rp.x; m->positions[i * 3u + 1u] = rp.y; m->positions[i * 3u + 2u] = rp.z;
      if (has_n) {
        const V3 n{m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]};
        const V3 rn = norm3(rotate_vec_axis(n, axis_u, rad));
        m->normals[i * 3u] = rn.x; m->normals[i * 3u + 1u] = rn.y; m->normals[i * 3u + 2u] = rn.z;
      }
    }
  };

  for (int side = 0; side < 2; ++side) {
    const char* suf = (side == 0) ? "_L" : "_R";
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const size_t j_wr = (side == 0) ? 12u : 13u;
    const HandArticulation20DOF& hd = (side == 0) ? pose.hand_left : pose.hand_right;

    const auto& mw = mats[j_wr];
    const V3 hx = norm3({mw[0], mw[1], mw[2]});   // Knuckle flexion hinge axis (-angle curls fingers INTO +hz palm!)
    const V3 hy = norm3({mw[4], mw[5], mw[6]});   // Proximal axis (fingers -> wrist)
    const V3 hz = norm3({mw[8], mw[9], mw[10]});  // Palmar normal

    // 1. Articulate Fingers 2..5 (Index, Middle, Ring, Pinky) around live CT MCP -> PIP -> DIP joints!
    for (int f = 0; f < 4; ++f) {
      const char dig = static_cast<char>('2' + f);
      auto* meta = by_name[std::string("HandMeta")  + dig + suf];
      auto* prox = by_name[std::string("HandProxP") + dig + suf];
      auto* mid  = by_name[std::string("HandMidP")  + dig + suf];
      auto* dist = by_name[std::string("HandDistP") + dig + suf];
      if (!meta || !prox) continue;

      const float mcp_r   = -hd.fingers_deg[static_cast<size_t>(f)][0] * kDeg2Rad;
      const float pip_r   = -hd.fingers_deg[static_cast<size_t>(f)][1] * kDeg2Rad;
      const float dip_r   = -hd.fingers_deg[static_cast<size_t>(f)][2] * kDeg2Rad;
      const float splay_r =  sgn * hd.fingers_deg[static_cast<size_t>(f)][3] * kDeg2Rad;

      const V3 p_mcp = shared_joint_pivot(meta, prox);
      V3 p_pip = mid  ? shared_joint_pivot(prox, mid)  : extremal_end(prox, hy * -1.0f);
      V3 p_dip = (mid && dist) ? shared_joint_pivot(mid, dist) : p_pip;

      // Apply MCP splay + flexion to ProxP, MidP, DistP
      V3 cur_hx = hx;
      if (std::fabs(splay_r) > 1e-4f) {
        for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, hz, splay_r);
        p_pip = rotate_pt_axis(p_pip, p_mcp, hz, splay_r);
        p_dip = rotate_pt_axis(p_dip, p_mcp, hz, splay_r);
        cur_hx = norm3(rotate_vec_axis(cur_hx, hz, splay_r));
      }
      for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, cur_hx, mcp_r);
      p_pip = rotate_pt_axis(p_pip, p_mcp, cur_hx, mcp_r);
      p_dip = rotate_pt_axis(p_dip, p_mcp, cur_hx, mcp_r);

      // Apply PIP flexion to MidP & DistP
      if (mid) {
        for (auto* b : {mid, dist}) rotate_mesh(b, p_pip, cur_hx, pip_r);
        p_dip = rotate_pt_axis(p_dip, p_pip, cur_hx, pip_r);
      }
      // Apply DIP flexion to DistP
      if (dist) {
        rotate_mesh(dist, p_dip, cur_hx, dip_r);
      }
    }

    // 2. Articulate Opposable Thumb (Digit 1: HandMeta1 -> HandProxP1 -> HandDistP1) around live CMC/MCP/IP joints!
    auto* t_meta = by_name[std::string("HandMeta1")  + suf];
    auto* t_prox = by_name[std::string("HandProxP1") + suf];
    auto* t_dist = by_name[std::string("HandDistP1") + suf];
    if (t_meta && t_prox) {
      const float opp_r = hd.thumb_deg[0] * kDeg2Rad;
      const float abd_r = hd.thumb_deg[1] * kDeg2Rad;
      const float mcp_r = hd.thumb_deg[2] * kDeg2Rad;
      const float ip_r  = hd.thumb_deg[3] * kDeg2Rad;

      const V3 p_cmc  = extremal_end(t_meta, hy);  // Proximal saddle base of 1st metacarpal
      V3 p_tmcp = shared_joint_pivot(t_meta, t_prox);
      V3 p_tip  = t_dist ? shared_joint_pivot(t_prox, t_dist) : extremal_end(t_prox, hy * -1.0f);

      // CMC palmar abduction (gentle forward swing onto driver-side rim) + medial opposition toward index!
      const float abd_clamped = std::clamp(abd_r, 0.0f, 24.0f * kDeg2Rad);
      V3 t_hz = hz;
      V3 t_hx = hx;
      for (auto* b : {t_meta, t_prox, t_dist}) rotate_mesh(b, p_cmc, hx, -abd_clamped);
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, hx, -abd_clamped);
      p_tip  = rotate_pt_axis(p_tip,  p_cmc, hx, -abd_clamped);
      t_hz = norm3(rotate_vec_axis(t_hz, hx, -abd_clamped));

      // Swing thumb metacarpal medially across the palm & grip tube toward index/middle fingers!
      const float opp_med = -sgn * opp_r * 0.45f;
      for (auto* b : {t_meta, t_prox, t_dist}) rotate_mesh(b, p_cmc, t_hz, opp_med);
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, t_hz, opp_med);
      p_tip  = rotate_pt_axis(p_tip,  p_cmc, t_hz, opp_med);
      t_hx = norm3(rotate_vec_axis(t_hx, t_hz, opp_med));

      // Thumb MCP & IP flexion curling cleanly INTO the palm (+t_hz) and medially around the grip!
      const V3 t_curl_ax = norm3(t_hx * 0.88f + t_hz * (sgn * 0.48f));
      for (auto* b : {t_prox, t_dist}) rotate_mesh(b, p_tmcp, t_curl_ax, -mcp_r * 1.15f);
      p_tip = rotate_pt_axis(p_tip, p_tmcp, t_curl_ax, -mcp_r * 1.15f);
      if (t_dist) rotate_mesh(t_dist, p_tip, t_curl_ax, -ip_r * 1.25f);
    }
  }
}

anatomy::ProceduralBoneMesh build_drivesim_cockpit_props_mesh(
    const anatomy::SkeletonRig& rig,
    const CockpitSpec& cockpit,
    const DriveSimControlInputs& inputs,
    float floor_shift_y_m) {
  anatomy::ProceduralBoneMesh m{};
  m.fma_id = "DriveSim:CockpitProps";
  m.name = "DriveSim_CockpitHardware";
  m.material = anatomy::BoneMaterialKind::CobaltChromeAlloy;
  m.hounsfield_units = 4500.0f;
  m.represented_bone_count = 0u;

  const auto& p0 = rig.joints[0].pivot;
  const float st_rad = -std::clamp(inputs.steer_angle_deg, -540.0f, 540.0f) * kDeg2Rad;

  // 1. Steering Hardware (Circular Car/Bus Wheel, F1/GT Butterfly Yoke, or Motorcycle Handlebars + Levers!)
  if (cockpit.steering_kind == SteeringControlKind::Handlebars) {
    V3 stem, grip_l, grip_r, bar_l, bar_r, fork_ax;
    eval_motorcycle_bars(rig, cockpit, inputs, floor_shift_y_m, stem, grip_l, grip_r, bar_l, bar_r, fork_ax);
    const float hw = std::clamp(cockpit.handlebar_half_width_m, 0.22f, 0.44f);
    const V3 bar_end_l = stem + bar_l * hw;
    const V3 bar_end_r = stem + bar_r * hw;
    const V3 grip_in_l = stem + bar_l * (hw * 0.64f);
    const V3 grip_in_r = stem + bar_r * (hw * 0.64f);

    // Steering triple-clamp stem + sleek twin front fork tubes
    append_tube_prop(m, stem + fork_ax * 0.02f, stem - fork_ax * 0.28f, 0.015f, 0.015f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
    const V3 fork_lat = norm3(cross3(fork_ax, V3{0.0f, 0.0f, 1.0f}));
    append_tube_prop(m, stem + fork_lat * 0.075f, stem - fork_lat * 0.075f, 0.014f, 0.014f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    append_tube_prop(m, stem + fork_lat * 0.075f + fork_ax * 0.01f, stem + fork_lat * 0.075f - fork_ax * 0.34f,
                     0.015f, 0.015f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
    append_tube_prop(m, stem - fork_lat * 0.075f + fork_ax * 0.01f, stem - fork_lat * 0.075f - fork_ax * 0.34f,
                     0.015f, 0.015f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

    // Chrome inner bars + anodized high-contrast grips
    append_tube_prop(m, stem, grip_in_l, 0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
    append_tube_prop(m, stem, grip_in_r, 0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
    append_tube_prop(m, grip_in_l, bar_end_l, cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    append_tube_prop(m, grip_in_r, bar_end_r, cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);

    // Articulated Left Clutch Lever & Right Front Brake Lever positioned cleanly IN FRONT (+Z) of grips!
    const V3 fwd_l = norm3(cross3(bar_l, V3{0.0f, 1.0f, 0.0f}));
    const V3 fwd_r = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, bar_r));
    const float cl_pull = std::clamp(inputs.clutch_01, 0.0f, 1.0f);
    const float br_pull = std::clamp(inputs.brake_01, 0.0f, 1.0f);
    const V3 cl_piv = grip_in_l + fwd_l * 0.022f - V3{0.0f, 0.004f, 0.0f};
    const V3 cl_tip = grip_l + fwd_l * (0.052f - 0.024f * cl_pull) + bar_l * 0.036f - V3{0.0f, 0.008f, 0.0f};
    append_tube_prop(m, cl_piv, cl_tip, 0.0055f, 0.0045f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_sphere_prop(m, cl_tip, 0.007f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

    const V3 br_piv = grip_in_r + fwd_r * 0.022f - V3{0.0f, 0.004f, 0.0f};
    const V3 br_tip = grip_r + fwd_r * (0.052f - 0.024f * br_pull) + bar_r * 0.036f - V3{0.0f, 0.008f, 0.0f};
    append_tube_prop(m, br_piv, br_tip, 0.0055f, 0.0045f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_sphere_prop(m, br_tip, 0.007f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
  } else {
    V3 hub, w_right, w_up, w_axis;
    eval_wheel_frame(rig, cockpit, floor_shift_y_m, hub, w_right, w_up, w_axis);
    const V3 r_rot = w_right * std::cos(st_rad) + w_up * std::sin(st_rad);
    const V3 u_rot = w_right * (-std::sin(st_rad)) + w_up * std::cos(st_rad);

    if (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) {
      // Formula / GT Butterfly Yoke: sculpted twin vertical side grips + top/bottom bars + central telemetry hub!
      const float R = cockpit.wheel_radius_m;
      const float hg = R * 0.62f;
      append_tube_prop(m, hub + r_rot * R - u_rot * hg, hub + r_rot * R + u_rot * hg,
                       cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
      append_tube_prop(m, hub - r_rot * R - u_rot * hg, hub - r_rot * R + u_rot * hg,
                       cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
      append_tube_prop(m, hub + r_rot * R + u_rot * (hg * 0.85f), hub - r_rot * R + u_rot * (hg * 0.85f),
                       0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      append_tube_prop(m, hub + r_rot * R - u_rot * (hg * 0.85f), hub - r_rot * R - u_rot * (hg * 0.85f),
                       0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      append_box_prop(m, hub, r_rot, u_rot, w_axis, R * 0.56f, hg * 0.58f, 0.014f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
      // Rotating behind-wheel shift paddles (left downshift, right upshift!)
      const float pad_pull = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
      const V3 pad_l = hub + r_rot * (R * 0.72f) + w_axis * 0.030f;
      const V3 pad_r = hub - r_rot * (R * 0.72f) + w_axis * (0.030f - 0.010f * pad_pull);
      append_box_prop(m, pad_l, r_rot, u_rot, w_axis, 0.022f, 0.036f, 0.004f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
      append_box_prop(m, pad_r, r_rot, u_rot, w_axis, 0.022f, 0.036f, 0.004f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    } else {
      // Circular Car / Compact / City Bus / Rally Wheel
      append_torus_prop(m, hub, w_right, w_up, w_axis, cockpit.wheel_radius_m, cockpit.rim_tube_radius_m,
                        anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
      const std::array<float, 3> spoke_a = {0.0f, kPi, -0.5f * kPi};
      for (float a : spoke_a) {
        const V3 dir = w_right * std::cos(a + st_rad) + w_up * std::sin(a + st_rad);
        append_tube_prop(m, hub + dir * 0.030f, hub + dir * (cockpit.wheel_radius_m - 0.012f),
                         0.012f, 0.009f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      }
      // Top-dead-center orientation marker band on rally/car wheel so rotation is super clear visually!
      append_sphere_prop(m, hub + u_rot * cockpit.wheel_radius_m, cockpit.rim_tube_radius_m * 1.15f,
                         anatomy::BoneMaterialKind::CobaltChromeAlloy);
      append_sphere_prop(m, hub, 0.038f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

      // Column Turn-Signal & Wiper Stalks
      const V3 stalk_base = hub + w_axis * 0.072f;
      const float sig_ang = static_cast<float>(std::clamp(inputs.turn_signal, -1, 1)) * 16.0f * kDeg2Rad;
      const V3 sig_dir = norm3(w_right * std::cos(sig_ang) + w_up * std::sin(sig_ang) - w_axis * 0.14f);
      append_tube_prop(m, stalk_base + w_right * 0.026f, stalk_base + sig_dir * (cockpit.wheel_radius_m * 0.78f),
                       0.0055f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      append_tube_prop(m, stalk_base - w_right * 0.026f, stalk_base - w_right * (cockpit.wheel_radius_m * 0.72f) - w_axis * 0.02f,
                       0.0055f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    }
    // Steering Column shaft
    append_tube_prop(m, hub + w_axis * 0.02f, hub + w_axis * 0.34f, 0.024f, 0.028f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 12);
  }

  // 2. Shifter Hardware (H-Pattern Console, Tall Bus Floor Lever, or Upright Rally Sequential Stick!)
  if (cockpit.shifter_kind == ShifterControlKind::FloorHPattern ||
      cockpit.shifter_kind == ShifterControlKind::FloorTallBusLever ||
      cockpit.shifter_kind == ShifterControlKind::SequentialRallyStick) {
    const float sh_x = cockpit.right_hand_drive ? -cockpit.shifter_rel_pelvis_m[0] : cockpit.shifter_rel_pelvis_m[0];
    const V3 sh_base{p0[0] + sh_x,
                     p0[1] + cockpit.shifter_rel_pelvis_m[1] + floor_shift_y_m - cockpit.shifter_stalk_len_m,
                     p0[2] + cockpit.shifter_rel_pelvis_m[2]};
    const V3 g_off = gear_gate_offset(inputs.gear, cockpit.shifter_kind, inputs.sequential_pull);
    const V3 sh_knob{p0[0] + sh_x + g_off.x,
                     p0[1] + cockpit.shifter_rel_pelvis_m[1] + floor_shift_y_m + g_off.y,
                     p0[2] + cockpit.shifter_rel_pelvis_m[2] + g_off.z};
    append_tube_prop(m, sh_base, sh_knob, 0.009f, 0.007f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    if (cockpit.shifter_kind == ShifterControlKind::SequentialRallyStick) {
      append_tube_prop(m, sh_knob - V3{0.0f, 0.055f, 0.0f}, sh_knob + V3{0.0f, 0.055f, 0.0f},
                       0.017f, 0.017f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    } else {
      append_sphere_prop(m, sh_knob, 0.024f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    }
  }

  // 3. Pedal / Motorcycle Footpeg Bank!
  const float sp_ped = std::clamp(cockpit.pedal_spacing_m, 0.08f, 0.28f);
  const float py_base = p0[1] + cockpit.pedals_rel_pelvis_m[1] + floor_shift_y_m;
  const float pz_base = p0[2] + cockpit.pedals_rel_pelvis_m[2];

  if (cockpit.pedal_layout == PedalLayoutKind::MotorcyclePegs) {
    // Bilateral machined footpegs + left toe gear shifter + right rear brake lever!
    const V3 peg_l{p0[0] + sp_ped, py_base, pz_base};
    const V3 peg_r{p0[0] - sp_ped, py_base, pz_base};
    append_tube_prop(m, peg_l - V3{0.05f, 0.0f, 0.0f}, peg_l + V3{0.055f, 0.0f, 0.0f}, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, peg_r + V3{0.05f, 0.0f, 0.0f}, peg_r - V3{0.055f, 0.0f, 0.0f}, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    const V3 toe_l = peg_l + V3{0.015f, 0.015f + 0.022f * inputs.shifting_blend_01, 0.115f};
    const V3 toe_r = peg_r + V3{-0.015f, 0.012f - 0.026f * inputs.brake_01, 0.115f};
    append_tube_prop(m, peg_l, toe_l, 0.006f, 0.006f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 8);
    append_tube_prop(m, peg_r, toe_r, 0.006f, 0.006f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 8);
  } else {
    const bool is_two = (cockpit.pedal_layout == PedalLayoutKind::TwoPedalAutomatic);
    const bool is_bus = (cockpit.pedal_layout == PedalLayoutKind::BusFloorHinged);
    auto add_pedal = [&](float px, float dep, float pad_w, float pad_h) {
      const V3 pad_c{p0[0] + cockpit.pedals_rel_pelvis_m[0] + px,
                     py_base - 0.014f * dep,
                     pz_base + 0.064f * dep};
      // Pedal arm attaches strictly on the firewall (+Z) back side of the pad and sweeps forward-upward (hanging)
      // or down-forward (bus floor hinge) so it NEVER intersects the dorsum of the foot or toes!
      const V3 arm_attach = pad_c + V3{0.0f, 0.0f, 0.010f};
      const V3 piv = is_bus ? V3{pad_c.x, py_base - 0.095f, pz_base + 0.025f}
                            : V3{pad_c.x, py_base + 0.24f,  pz_base + 0.115f};
      append_tube_prop(m, piv, arm_attach, 0.007f, 0.007f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 8);
      append_box_prop(m, pad_c, {1.0f, 0.0f, 0.0f}, {0.0f, 0.90f, -0.44f}, {0.0f, 0.44f, 0.90f},
                      pad_w * 0.5f, pad_h * 0.5f, 0.007f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    };
    if (is_two) {
      add_pedal(+sp_ped * 0.65f, std::clamp(inputs.brake_01, 0.0f, 1.0f), 0.088f, 0.068f);    // Wide Brake
      add_pedal(-sp_ped * 1.10f, std::clamp(inputs.throttle_01, 0.0f, 1.0f), 0.048f, 0.115f); // Accelerator
    } else {
      add_pedal(+sp_ped * 1.15f, std::clamp(inputs.clutch_01, 0.0f, 1.0f), is_bus ? 0.072f : 0.056f, 0.068f);
      add_pedal(-sp_ped * 0.08f, std::clamp(inputs.brake_01, 0.0f, 1.0f),  is_bus ? 0.088f : 0.066f, 0.070f);
      add_pedal(-sp_ped * 1.10f, std::clamp(inputs.throttle_01, 0.0f, 1.0f), 0.048f, is_bus ? 0.150f : 0.115f);
    }
  }

  return m;
}

}  // namespace bs::physics
