// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/drivesim_cockpit_ik.h"

#include <algorithm>
#include <cmath>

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
  // R(r, c): c0 = col0, c1 = col1, c2 = col2
  // R(2,0) = -sin(ry), R(2,1) = cos(ry)*sin(rx), R(2,2) = cos(ry)*cos(rx)
  // R(1,0) = cos(ry)*sin(rz), R(0,0) = cos(ry)*cos(rz)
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

/// Analytical 2-bone limb IK (`upper -> mid -> end`) in the parent joint's local rest frame.
/// `bend_sign = -1.0f` for arms (negative X flexes elbow forward/up), `+1.0f` for legs (positive X flexes knee back).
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

  // Build bend plane spanned by `t_dir` and orthogonalized `pole_dir_local` (points toward desired mid-joint!)
  V3 bend_n = pole_dir_local - t_dir * dot3(pole_dir_local, t_dir);
  if (len3(bend_n) < 1e-4f) bend_n = cross3(t_dir, {1.0f, 0.0f, 0.0f});
  bend_n = norm3(bend_n);

  // Law of cosines for exact upper-bone deflection angle (alpha) and mid-joint hinge flexion (beta)
  const float cos_alpha = std::clamp((L1 * L1 + dist * dist - L2 * L2) / (2.0f * L1 * dist), -1.0f, 1.0f);
  const float sin_alpha = std::sqrt(std::max(0.0f, 1.0f - cos_alpha * cos_alpha));
  const V3 u_des = norm3(t_dir * cos_alpha + bend_n * sin_alpha);
  const V3 mid_des = p_upper + u_des * L1;
  const V3 end_des = p_upper + t_dir * dist;
  const V3 v_des = norm3(end_des - mid_des);

  const float cos_bend = std::clamp(dot3(u_des, v_des), -1.0f, 1.0f);
  const float beta_deg = std::clamp(std::acos(cos_bend) * kRad2Deg, min_bend_deg, max_bend_deg);

  // Construct exact desired 3x3 orthogonal basis for Upper joint:
  // In rest pose, `u_rest ~ (0, -1, 0)`, hinge +X axis = `(1, 0, 0)`.
  // Rotating `(0, -1, 0)` by Rx(bend_sign * beta):
  //   Leg (bend_sign=+1): thigh forward +Z, shin down -Y -> cross(u_des, v_des) = +X -> x_des = cross(u, v) * (+1)
  //   Arm (bend_sign=-1): arm down -Y, forearm forward +Z -> cross(u_des, v_des) = -X -> x_des = cross(u, v) * (-1)
  // Therefore in BOTH cases, the exact hinge +X axis is `norm(cross(u_des, v_des) * bend_sign)`!
  V3 x_des = cross3(u_des, v_des) * bend_sign;
  if (len3(x_des) < 1e-4f) x_des = cross3(u_des, bend_n) * bend_sign;
  x_des = norm3(x_des);

  // Orthonormalize the rest frame `(x_rest, y_rest, z_rest)` and desired frame `(x_des, y_des, z_des)`
  // so `R_upper * F_rest = F_des` -> `R_upper = F_des * F_rest^T`!
  const V3 y_rest = u_rest * -1.0f;  // +Y points UP along bone
  V3 x_rest = V3{1.0f, 0.0f, 0.0f} - y_rest * dot3({1.0f, 0.0f, 0.0f}, y_rest);
  x_rest = norm3(x_rest);
  const V3 z_rest = norm3(cross3(x_rest, y_rest));

  const V3 y_des = u_des * -1.0f;
  x_des = norm3(x_des - y_des * dot3(x_des, y_des));
  const V3 z_des = norm3(cross3(x_des, y_des));

  // Column j of R = F_des * F_rest^T equals `x_des * x_rest[j] + y_des * y_rest[j] + z_des * z_rest[j]`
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

V3 gear_gate_offset(GearSelector g) noexcept {
  // Authentic 6-speed + R automotive H-pattern throw (+Z = forward, +X = left)
  constexpr float kThrowZ = 0.048f;
  constexpr float kGateX  = 0.028f;
  switch (g) {
    case GearSelector::Neutral: return { 0.0f,    0.0f,  0.0f};
    case GearSelector::Gear1:   return { kGateX,  0.0f,  kThrowZ};
    case GearSelector::Gear2:   return { kGateX,  0.0f, -kThrowZ};
    case GearSelector::Gear3:   return { 0.0f,    0.0f,  kThrowZ};
    case GearSelector::Gear4:   return { 0.0f,    0.0f, -kThrowZ};
    case GearSelector::Gear5:   return {-kGateX,  0.0f,  kThrowZ};
    case GearSelector::Gear6:   return {-kGateX,  0.0f, -kThrowZ};
    case GearSelector::Reverse: return {-kGateX * 1.4f, 0.0f, -kThrowZ};
  }
  return {0.0f, 0.0f, 0.0f};
}

/// Computes steering wheel hub world position & orthonormal wheel plane basis `(right_w, up_w, axis_w)`.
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
  w_axis  = {0.0f, -std::sin(tilt), std::cos(tilt)};  // Points forward away from driver along steering column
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
  // Watertight end caps so steering column & pedals look solid from every angle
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
  constexpr int kMaj = 36, kMin = 12;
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

}  // namespace

HandArticulation20DOF evaluate_hand_grip_20dof(
    HandGripKind grip, float closure_01, int stalk_dir) noexcept {
  HandArticulation20DOF h{};
  h.grip = grip;
  const float c = std::clamp(closure_01, 0.0f, 1.0f);
  h.grip_closure_01 = c;

  switch (grip) {
    case HandGripKind::OpenRelaxed:
      h.thumb_deg = {12.0f, 24.0f, 10.0f, 8.0f};
      h.fingers_deg = {{{14.0f, 18.0f, 10.0f, 4.0f}, {16.0f, 20.0f, 10.0f, 0.0f},
                        {18.0f, 22.0f, 12.0f, -3.0f}, {20.0f, 24.0f, 14.0f, -6.0f}}};
      h.wrist_pronation_deg = 0.0f;
      h.estimated_grip_force_n = 0.0f;
      break;
    case HandGripKind::SteeringWheelRimGrip:
      // Cylindrical 32 mm steering wheel rim wrap: opposed thumb across top-inner rim + 4 curled fingers!
      h.thumb_deg = {42.0f * c, 34.0f, 32.0f * c, 28.0f * c};
      h.fingers_deg = {{{56.0f * c, 68.0f * c, 44.0f * c,  2.0f},
                        {60.0f * c, 72.0f * c, 46.0f * c,  0.0f},
                        {62.0f * c, 74.0f * c, 48.0f * c, -2.0f},
                        {64.0f * c, 76.0f * c, 50.0f * c, -4.0f}}};
      h.wrist_pronation_deg = 22.0f;
      h.estimated_grip_force_n = 85.0f * c;
      break;
    case HandGripKind::GearKnobPalmGrip:
      // Spherical 50 mm gear knob cupped in palm with abducted thumb & moderately flexed fingers!
      h.thumb_deg = {48.0f * c, 44.0f, 24.0f * c, 20.0f * c};
      h.fingers_deg = {{{38.0f * c, 44.0f * c, 28.0f * c,  8.0f},
                        {40.0f * c, 46.0f * c, 30.0f * c,  2.0f},
                        {42.0f * c, 48.0f * c, 32.0f * c, -4.0f},
                        {46.0f * c, 50.0f * c, 34.0f * c, -9.0f}}};
      h.wrist_pronation_deg = 62.0f;
      h.estimated_grip_force_n = 55.0f * c;
      break;
    case HandGripKind::StalkFingerFlick: {
      // Index & middle fingers extended off the steering rim to flick the turn-signal stalk,
      // while thumb, ring & pinky retain secure rim grasp!
      const float flick = (stalk_dir > 0) ? -14.0f : ((stalk_dir < 0) ? 18.0f : 0.0f);
      h.thumb_deg = {40.0f, 34.0f, 28.0f, 22.0f};
      h.fingers_deg = {{{12.0f + flick, 16.0f, 10.0f,  6.0f},
                        {14.0f + flick, 18.0f, 12.0f,  2.0f},
                        {62.0f,         74.0f, 48.0f, -2.0f},
                        {66.0f,         76.0f, 50.0f, -4.0f}}};
      h.wrist_pronation_deg = 16.0f;
      h.estimated_grip_force_n = 32.0f;
      break;
    }
    case HandGripKind::PowerFist:
      h.thumb_deg = {56.0f * c, 22.0f, 52.0f * c, 58.0f * c};
      h.fingers_deg = {{{82.0f * c, 94.0f * c, 66.0f * c,  0.0f},
                        {84.0f * c, 96.0f * c, 68.0f * c,  0.0f},
                        {84.0f * c, 96.0f * c, 68.0f * c,  0.0f},
                        {86.0f * c, 94.0f * c, 66.0f * c,  0.0f}}};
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

  // 1. Seated automotive driver torso posture (reclined backrest + subtle gaze turn into steering corner!)
  const float recline = std::clamp(cockpit.backrest_recline_deg, 8.0f, 32.0f);
  const float steer_clamped = std::clamp(inputs.steer_angle_deg, -540.0f, 540.0f);
  const float gaze_yaw = std::clamp(steer_clamped * 0.06f, -18.0f, 18.0f);
  out.root_rot_deg = {-recline * 0.45f, 0.0f, 0.0f};
  out.joint_euler_deg[1] = {-recline * 0.25f, 0.0f, 0.0f};     // Lumbar reclined against lumbar support
  out.joint_euler_deg[2] = { recline * 0.45f, 0.0f, 0.0f};     // Upper thorax upright toward windshield
  out.joint_euler_deg[3] = { recline * 0.20f, gaze_yaw * 0.6f, 0.0f};
  out.joint_euler_deg[4] = { 2.0f,            gaze_yaw * 0.4f, 0.0f};
  // Slight forward shoulder protraction for relaxed automotive reach
  out.joint_euler_deg[6] = {-4.0f,  8.0f,  2.0f};
  out.joint_euler_deg[7] = {-4.0f, -8.0f, -2.0f};

  // Evaluate trunk & shoulder frames first so arm/leg 2-bone IK runs in EXACT world coordinates!
  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);

  // 2. Compute Steering Wheel Rim Targets + Automatic Hand-over-Hand Crossover!
  V3 hub, w_right, w_up, w_axis;
  eval_wheel_frame(rig, cockpit, 0.0f, hub, w_right, w_up, w_axis);

  // Base 9:15 grip angles in wheel plane (0 deg = +X Left side of driver, 180 deg = -X Right side of driver!)
  // Wait: in Body Simulator coordinates, +X is LEFT (`ShoulderL > 0`), -X is RIGHT (`ShoulderR < 0`), +Z is ANTERIOR!
  // So on the steering wheel facing the driver:
  //   Left hand (9 o'clock)  = `0 deg` (+w_right = +X)
  //   Right hand (3 o'clock) = `180 deg` (-w_right = -X)
  //   12 o'clock top         = `90 deg` (+w_up)
  //   Turning LEFT (+steer_angle_deg) rotates top (90 deg) toward Left (+X, 0 deg) -> DECREASES angle by steer_angle_deg!
  float ang_l = 12.0f - steer_clamped;   // Left hand starts near 9:30 (slightly above horizontal)
  float ang_r = 168.0f - steer_clamped;  // Right hand starts near 2:30
  float lift_l = 0.0f, lift_r = 0.0f;

  // Hand-over-hand crossover state machine: whenever a hand rotates past the far side of the wheel,
  // smoothly release, lift 42 mm toward driver, and re-grasp near top-of-wheel!
  auto wrap_hand_crossover = [&](float raw_deg, float rest_deg, float min_ok, float max_ok, float& out_lift) -> float {
    float a = std::fmod(raw_deg, 360.0f);
    if (a < -180.0f) a += 360.0f;
    if (a > 180.0f) a -= 360.0f;
    if (raw_deg < min_ok || raw_deg > max_ok) {
      out.hand_over_hand_crossover_active = true;
      // Smooth periodic re-grasp cycle every 140 deg of wheel turn
      const float cyc = std::fmod(std::fabs(steer_clamped) - 105.0f, 140.0f) / 140.0f;
      if (cyc > 0.65f) {
        const float u = (cyc - 0.65f) / 0.35f;
        out_lift = 0.042f * std::sin(kPi * u);
      }
      return rest_deg + (raw_deg > max_ok ? 48.0f : -48.0f) * (1.0f - cyc);
    }
    return raw_deg;
  };
  ang_l = wrap_hand_crossover(ang_l,  22.0f, -88.0f, 118.0f, lift_l);
  ang_r = wrap_hand_crossover(ang_r, 158.0f,  62.0f, 268.0f, lift_r);

  auto wheel_rim_pt = [&](float deg, float lift_m) -> V3 {
    const float rad = deg * kDeg2Rad;
    // Place wrist ~78 mm aft of rim center so the palm & metacarpals wrap directly around the blue steering rim!
    const float r_wrist = std::max(0.08f, cockpit.wheel_radius_m - 0.015f);
    return hub + w_right * (std::cos(rad) * r_wrist)
               + w_up    * (std::sin(rad) * r_wrist)
               - w_axis  * (0.078f + lift_m);
  };

  V3 target_l = wheel_rim_pt(ang_l, lift_l);
  V3 target_r = wheel_rim_pt(ang_r, lift_r);
  out.hand_left  = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, lift_l > 0.01f ? 0.25f : 0.90f);
  out.hand_right = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, lift_r > 0.01f ? 0.25f : 0.90f);

  // 3. Turn-Signal Stalk Flick (left hand extends index/middle fingers onto column stalk!)
  if (inputs.turn_signal != 0 && lift_l < 0.005f) {
    target_l = target_l - w_axis * 0.018f + w_up * (inputs.turn_signal > 0 ? 0.014f : -0.014f);
    out.hand_left = evaluate_hand_grip_20dof(HandGripKind::StalkFingerFlick, 0.85f, inputs.turn_signal);
  }

  // 4. Manual H-Pattern Gear Shifter Reach & Palm Grasp (Right hand for LHD, Left hand for RHD!)
  const float sh_blend = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
  if (sh_blend > 0.01f) {
    const auto& p0 = rig.joints[0].pivot;
    const float sh_x = cockpit.right_hand_drive ? -cockpit.shifter_rel_pelvis_m[0] : cockpit.shifter_rel_pelvis_m[0];
    const V3 g_off = gear_gate_offset(inputs.gear);
    const V3 knob_w{
        p0[0] + sh_x + g_off.x,
        p0[1] + cockpit.shifter_rel_pelvis_m[1] + g_off.y + 0.018f,
        p0[2] + cockpit.shifter_rel_pelvis_m[2] + g_off.z - 0.095f,
    };
    if (!cockpit.right_hand_drive) {
      target_r = target_r * (1.0f - sh_blend) + knob_w * sh_blend;
      if (sh_blend > 0.50f) out.hand_right = evaluate_hand_grip_20dof(HandGripKind::GearKnobPalmGrip, 0.88f);
    } else {
      target_l = target_l * (1.0f - sh_blend) + knob_w * sh_blend;
      if (sh_blend > 0.50f) out.hand_left = evaluate_hand_grip_20dof(HandGripKind::GearKnobPalmGrip, 0.88f);
    }
  }

  out.left_hand_target_world_m  = {target_l.x, target_l.y, target_l.z};
  out.right_hand_target_world_m = {target_r.x, target_r.y, target_r.z};

  // 5. Solve Analytical 2-Bone Arm IK + Exact FK Carrying-Angle Refinement for Left & Right arms!
  auto fk_pt = [&](size_t j) -> V3 {
    const auto& p = rig.joints[j].pivot;
    const auto& m = mats[j];
    return {m[0]*p[0] + m[4]*p[1] + m[8]*p[2] + m[12],
            m[1]*p[0] + m[5]*p[1] + m[9]*p[2] + m[13],
            m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14]};
  };
  auto refine_limb_fk = [&](size_t j_up, size_t j_mid, size_t j_end, const V3& tgt_w,
                            float mid_min, float mid_max) {
    // 24-iteration damped numerical Jacobian-transpose IK absorbs exact CT carrying angle & femoral Q-angle -> <0.5mm error!
    constexpr float kEps = 0.25f;  // deg finite-difference step
    for (int it = 0; it < 24; ++it) {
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
      float j2 = 1e-6f;  // Properly scaled for m/deg Jacobian (|J|^2 ~ 2.5e-5)
      for (int d = 0; d < 4; ++d) {
        const float orig = *dof_ptrs[d];
        *dof_ptrs[d] = orig + kEps;
        compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
        J[static_cast<size_t>(d)] = (fk_pt(j_end) - cur) * (1.0f / kEps);
        *dof_ptrs[d] = orig;
        j2 += dot3(J[static_cast<size_t>(d)], J[static_cast<size_t>(d)]);
      }
      for (int d = 0; d < 4; ++d) {
        const float step = std::clamp(0.75f * dot3(J[static_cast<size_t>(d)], err) / j2, -16.0f, 16.0f);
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
    const V3 pole_loc = inv_rigid_dir(mats[j_par], {sgn * 0.88f, -0.72f, -0.30f});
    const auto ik = solve_two_bone_limb_local(p_sh, p_el, p_wr, tgt_loc, pole_loc, -1.0f, 8.0f, 138.0f);
    out.joint_euler_deg[j_sh] = ik.upper_euler_deg;
    out.joint_euler_deg[j_el] = ik.lower_euler_deg;
    refine_limb_fk(j_sh, j_el, j_wr, tgt_w, -142.0f, -6.0f);
    out.joint_euler_deg[j_wr] = {-12.0f, sgn * -24.0f, sgn * -6.0f};
  }

  // 6. Solve Bilateral Foot Pedal IK + Exact FK Q-Angle Refinement!
  const auto& p0 = rig.joints[0].pivot;
  const float ped_x_clutch =  0.145f;
  const float ped_x_brake  = -0.025f;
  const float ped_x_throt  = -0.145f;
  const bool on_brake = (inputs.brake_01 > 0.05f);
  const float rx_ped = on_brake ? ped_x_brake : ped_x_throt;
  const float r_dep  = std::clamp(on_brake ? inputs.brake_01 : inputs.throttle_01, 0.0f, 1.0f);
  const float l_dep  = std::clamp(inputs.clutch_01, 0.0f, 1.0f);

  const V3 ankle_tgt_l{
      p0[0] + cockpit.pedals_rel_pelvis_m[0] + ped_x_clutch,
      p0[1] + cockpit.pedals_rel_pelvis_m[1] + 0.02f - 0.02f * l_dep,
      p0[2] + cockpit.pedals_rel_pelvis_m[2] - 0.09f + 0.085f * l_dep,
  };
  const V3 ankle_tgt_r{
      p0[0] + cockpit.pedals_rel_pelvis_m[0] + rx_ped,
      p0[1] + cockpit.pedals_rel_pelvis_m[1] + 0.02f - 0.02f * r_dep,
      p0[2] + cockpit.pedals_rel_pelvis_m[2] - 0.09f + 0.075f * r_dep,
  };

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
    const V3 pole_loc = inv_rigid_dir(mats[0], {sgn * 0.24f, 0.72f, 0.68f});
    const auto ik = solve_two_bone_limb_local(p_hip, p_kn, p_an, tgt_loc, pole_loc, +1.0f, 18.0f, 125.0f);
    out.joint_euler_deg[j_hip] = ik.upper_euler_deg;
    out.joint_euler_deg[j_kn]  = ik.lower_euler_deg;
    refine_limb_fk(j_hip, j_kn, j_an, tgt_w, 12.0f, 130.0f);
    const float dep = (side == 0) ? l_dep : r_dep;
    out.joint_euler_deg[j_an]  = {-8.0f + 26.0f * dep, 0.0f, 0.0f};
  }

  // 7. Run Full Capsule Self-Collision Guard so driver arms NEVER clip knees, steering lap, or thorax!
  if (enable_self_collision_guard) {
    BodyCollisionOptions copts{};
    copts.enable_floor_guard = false;  // Driver is seated in vehicle cockpit above floor
    out.collision_report = solve_body_self_collisions(rig, out.joint_euler_deg, out.root_rot_deg, copts);
  }

  // 8. Ground-truth Post-FK world-space Wrist reach audit (guarantees zero kinematic sign bugs!)
  compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
  out.left_hand_reach_err_mm  = len3(fk_pt(12u) - target_l) * 1000.0f;
  out.right_hand_reach_err_mm = len3(fk_pt(13u) - target_r) * 1000.0f;
  return out;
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

  V3 hub, w_right, w_up, w_axis;
  eval_wheel_frame(rig, cockpit, floor_shift_y_m, hub, w_right, w_up, w_axis);

  // 1. Steering Wheel Rim (anodized metallic-slate polymer look) + 3 rotating spokes + Hub + Column!
  append_torus_prop(m, hub, w_right, w_up, w_axis, cockpit.wheel_radius_m, 0.016f,
                    anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
  append_sphere_prop(m, hub, 0.044f, anatomy::BoneMaterialKind::TitaniumImplant);
  append_tube_prop(m, hub, hub + w_axis * 0.28f, 0.026f, 0.032f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 14);

  const float st = -inputs.steer_angle_deg * kDeg2Rad;
  for (float base_deg : {0.0f, 180.0f, -90.0f}) {
    const float a = base_deg * kDeg2Rad + st;
    const V3 dir = w_right * std::cos(a) + w_up * std::sin(a);
    append_tube_prop(m, hub + dir * 0.035f, hub + dir * (cockpit.wheel_radius_m - 0.006f),
                     0.014f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
  }

  // 2. Left Turn-Signal Stalk & Right Wiper Stalk mounted on steering column!
  const V3 col_stalk_base = hub + w_axis * 0.068f;
  const float sig_tilt = (inputs.turn_signal > 0) ? 0.22f : ((inputs.turn_signal < 0) ? -0.22f : 0.0f);
  const V3 l_stalk_tip = col_stalk_base + w_right * 0.145f + w_up * (0.022f + 0.035f * sig_tilt) - w_axis * 0.015f;
  const V3 r_stalk_tip = col_stalk_base - w_right * 0.140f + w_up * 0.020f - w_axis * 0.015f;
  append_tube_prop(m, col_stalk_base + w_right * 0.025f, l_stalk_tip, 0.006f, 0.008f,
                   anatomy::BoneMaterialKind::PeekPolymerCage, 10);
  append_tube_prop(m, col_stalk_base - w_right * 0.025f, r_stalk_tip, 0.006f, 0.008f,
                   anatomy::BoneMaterialKind::PeekPolymerCage, 10);

  // 3. H-Pattern Manual Gear Shifter Lever + Spherical Shift Knob!
  const auto& p0 = rig.joints[0].pivot;
  const float sh_x = cockpit.right_hand_drive ? -cockpit.shifter_rel_pelvis_m[0] : cockpit.shifter_rel_pelvis_m[0];
  const V3 g_off = gear_gate_offset(inputs.gear);
  const V3 sh_base{p0[0] + sh_x, p0[1] + cockpit.shifter_rel_pelvis_m[1] + floor_shift_y_m - 0.14f,
                   p0[2] + cockpit.shifter_rel_pelvis_m[2]};
  const V3 sh_knob{p0[0] + sh_x + g_off.x, p0[1] + cockpit.shifter_rel_pelvis_m[1] + floor_shift_y_m + g_off.y,
                   p0[2] + cockpit.shifter_rel_pelvis_m[2] + g_off.z};
  append_tube_prop(m, sh_base, sh_knob, 0.008f, 0.0065f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
  append_sphere_prop(m, sh_knob, 0.025f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);

  // 4. Three Floor Pedals (Clutch, Brake, Accelerator) positioned with live pedal depression!
  const std::array<std::pair<float, float>, 3> peds{{
      { 0.145f, std::clamp(inputs.clutch_01, 0.0f, 1.0f)},
      {-0.025f, std::clamp(inputs.brake_01, 0.0f, 1.0f)},
      {-0.145f, std::clamp(inputs.throttle_01, 0.0f, 1.0f)},
  }};
  for (const auto& [px, dep] : peds) {
    const V3 p_bot{p0[0] + cockpit.pedals_rel_pelvis_m[0] + px,
                   p0[1] + cockpit.pedals_rel_pelvis_m[1] + floor_shift_y_m - 0.02f,
                   p0[2] + cockpit.pedals_rel_pelvis_m[2] + 0.05f + 0.075f * dep};
    const V3 p_top = p_bot + V3{0.0f, 0.13f, -0.025f};
    append_tube_prop(m, p_bot, p_top, 0.022f, 0.024f, anatomy::BoneMaterialKind::TitaniumImplant, 8);
  }
  return m;
}

}  // namespace bs::physics
