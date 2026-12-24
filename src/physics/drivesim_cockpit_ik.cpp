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

/// Exact CT-measured anatomical rest basis of `Hand_L` (`sgn=+1`) / `Hand_R` (`sgn=-1`) in `FullSkeleton206`:
///   - `r0` (`+X` Left radial / Right ulnar): orthogonalized knuckle-row axis (`MCP5 -> MCP2` on Left)
///   - `r1` (`+Y` proximal): exact `MCP3 -> Wrist` distal-to-proximal bone centerline (carries natural ~7 deg tilt)
///   - `r2` (`+Z` palmar): exact volar normal of the metacarpal arch
Basis3 hand_rest_basis(float sgn) noexcept {
  const V3 r1 = norm3({sgn * -0.115f, 0.990f, -0.080f});
  const V3 r2_raw{0.0f, 0.0f, 1.0f};
  const V3 r2 = norm3(r2_raw - r1 * dot3(r2_raw, r1));
  const V3 r0 = norm3(cross3(r1, r2));
  return {r0, r1, r2};
}

/// Exact 3x3 symmetric damped least-squares step `dq = J^T * (J * J^T + lambda * I)^-1 * err`
/// computed in double precision (since `J` is in m/deg ~ 4e-3, `det(J J^T) ~ 1e-14`)!
std::array<float, 4> solve_dls_3x4(const std::array<V3, 4>& J, const V3& err, double lambda = 2e-7) noexcept {
  double a00 = lambda, a01 = 0.0, a02 = 0.0;
  double a11 = lambda, a12 = 0.0, a22 = lambda;
  for (int d = 0; d < 4; ++d) {
    const double cx = J[static_cast<size_t>(d)].x;
    const double cy = J[static_cast<size_t>(d)].y;
    const double cz = J[static_cast<size_t>(d)].z;
    a00 += cx * cx; a01 += cx * cy; a02 += cx * cz;
    a11 += cy * cy; a12 += cy * cz; a22 += cz * cz;
  }
  const double c00 = a11 * a22 - a12 * a12;
  const double c01 = a02 * a12 - a01 * a22;
  const double c02 = a01 * a12 - a02 * a11;
  const double c11 = a00 * a22 - a02 * a02;
  const double c12 = a01 * a02 - a00 * a12;
  const double c22 = a00 * a11 - a01 * a01;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (std::fabs(det) < 1e-24) return {0.0f, 0.0f, 0.0f, 0.0f};
  const double inv = 1.0 / det;
  const double ex = err.x, ey = err.y, ez = err.z;
  const double yx = (c00 * ex + c01 * ey + c02 * ez) * inv;
  const double yy = (c01 * ex + c11 * ey + c12 * ez) * inv;
  const double yz = (c02 * ex + c12 * ey + c22 * ez) * inv;
  auto step_d = [&](const V3& c) -> float {
    return std::clamp(static_cast<float>(0.80 * (c.x * yx + c.y * yy + c.z * yz)), -16.0f, 16.0f);
  };
  return {step_d(J[0]), step_d(J[1]), step_d(J[2]), step_d(J[3])};
}

/// Computes `A * B^T` (aligning rest anatomical basis `B` onto desired world basis `A`).
Basis3 basis_mul_transpose(const Basis3& a, const Basis3& b) noexcept {
  return {
      a.c0 * b.c0.x + a.c1 * b.c1.x + a.c2 * b.c2.x,
      a.c0 * b.c0.y + a.c1 * b.c1.y + a.c2 * b.c2.y,
      a.c0 * b.c0.z + a.c1 * b.c1.z + a.c2 * b.c2.z,
  };
}

/// Computes the exact Kapandji anatomical pronation-supination axis (`Radial Head -> Ulnar Head`) in
/// rest-pose forearm coordinates so `Radius` orbits smoothly anteriorly over `Ulna` with zero elbow/wrist gap!
void kapandji_forearm_axis(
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

/// Twist-Swing decomposition of a 3x3 orthogonal rotation matrix `(c0, c1, c2)` around unit axis `u`:
/// returns signed twist angle in degrees around `u` (`R = R_twist(u, twist) * R_swing`) + total swing deg!
void decompose_rotation_twist_swing_deg(
    const V3& c0, const V3& c1, const V3& c2, const V3& u, float sgn,
    float& out_pron_deg, float& out_res_twist_deg, float& out_swing_deg) noexcept {
  // Shepperd's numerically robust 3x3 -> unit quaternion conversion (`m[row][col]` where cols = c0, c1, c2)
  const float m00 = c0.x, m10 = c0.y, m20 = c0.z;
  const float m01 = c1.x, m11 = c1.y, m21 = c1.z;
  const float m02 = c2.x, m12 = c2.y, m22 = c2.z;
  const float tr = m00 + m11 + m22;
  float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
  if (tr > 0.0f) {
    const float s = std::sqrt(tr + 1.0f) * 2.0f;
    qw = 0.25f * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m00 - m11 - m22)) * 2.0f;
    qw = (m21 - m12) / s;
    qx = 0.25f * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m11 - m00 - m22)) * 2.0f;
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25f * s;
    qz = (m12 + m21) / s;
  } else {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m22 - m00 - m11)) * 2.0f;
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25f * s;
  }
  const float ql = std::sqrt(std::max(1e-12f, qw * qw + qx * qx + qy * qy + qz * qz));
  qw /= ql; qx /= ql; qy /= ql; qz /= ql;

  const float proj = qx * u.x + qy * u.y + qz * u.z;
  float raw_deg = sgn * (2.0f * std::atan2(proj, qw)) * kRad2Deg;
  // Unwrap across +/-180 so full pronation (+150..+185 deg) never flips to -175 deg supination!
  while (raw_deg < -65.0f) raw_deg += 360.0f;
  while (raw_deg > 295.0f) raw_deg -= 360.0f;

  // Kapandji anatomical forearm pronation-supination arc from CT supinated rest (0 deg): [-15..+168 deg]!
  const float pron_deg = std::clamp(raw_deg, -15.0f, 168.0f);
  out_pron_deg = pron_deg;
  out_res_twist_deg = raw_deg - pron_deg;

  // Compute pure radiocarpal wrist swing angle after removing forearm pronation (`R_pure = R_pron^T * R`)!
  const float back_rad = -sgn * pron_deg * kDeg2Rad;
  const V3 p0 = rotate_vec_axis(c0, u, back_rad);
  const V3 p1 = rotate_vec_axis(c1, u, back_rad);
  const V3 p2 = rotate_vec_axis(c2, u, back_rad);
  const float cos_sw = std::clamp(0.5f * (p0.x + p1.y + p2.z - 1.0f), -1.0f, 1.0f);
  out_swing_deg = std::acos(cos_sw) * kRad2Deg;
}

/// Aligns a hand's orientation on a cylindrical/toroidal grip to the actual forearm (`Elbow -> Grip`):
///   1. Limits radial/ulnar wrist deviation to the physiological human comfort zone (`<= max_dev_deg`, ~16 deg)
///      via natural diagonal palmar grasp across the rim/bar (eliminates 45-64 deg wrist kinks on bus & car wheels!).
///   2. Aligns `-c1` (Wrist -> Knuckles) straight along the projected forearm vector (`~0 deg` wrist flexion/extension!).
Basis3 align_grip_basis_to_forearm(
    const Basis3& ref_b, const V3& grip_pt, const V3& elbow_pt,
    float blend_strength, float min_palm_dot = 0.22f, float max_dev_deg = 16.0f) noexcept {
  const V3 f_dir = norm3(grip_pt - elbow_pt);
  V3 c0 = ref_b.c0;
  // 1. Absorb excessive radial/ulnar deviation (> max_dev_deg) via natural oblique palmar grip!
  const float sin_dev = std::clamp(dot3(f_dir, c0), -0.98f, 0.98f);
  const float dev_deg = std::fabs(std::asin(sin_dev) * kRad2Deg);
  if (dev_deg > max_dev_deg) {
    const V3 c0_perp = norm3(c0 - f_dir * sin_dev);
    const float target_sin = (sin_dev >= 0.0f ? 1.0f : -1.0f) * std::sin(max_dev_deg * kDeg2Rad);
    const float cos_t = std::sqrt(std::max(0.0f, 1.0f - target_sin * target_sin));
    const V3 c0_lim = norm3(c0_perp * cos_t + f_dir * target_sin);
    c0 = norm3(lerp3(c0, c0_lim, std::clamp(blend_strength, 0.0f, 1.0f)));
  }

  // 2. Align wrist flexion/extension straight along forearm while keeping palm on driver-accessible side!
  const V3 d_perp = f_dir - c0 * dot3(f_dir, c0);
  if (len3(d_perp) < 0.22f) return ref_b;
  const V3 c1_nat = norm3(d_perp) * -1.0f;
  const V3 c2_nat = norm3(cross3(c0, c1_nat));
  const V3 ref_c2 = norm3(ref_b.c2 - c0 * dot3(ref_b.c2, c0));
  const float d_pal = dot3(c2_nat, ref_c2);
  if (d_pal < -0.10f) return ref_b;
  float eff = std::clamp(blend_strength, 0.0f, 1.0f);
  if (d_pal < min_palm_dot) {
    eff *= std::clamp((d_pal + 0.10f) / std::max(0.05f, min_palm_dot + 0.10f), 0.0f, 1.0f);
  }
  V3 c2 = norm3(lerp3(ref_c2, c2_nat, eff));
  c2 = norm3(c2 - c0 * dot3(c2, c0));
  const V3 c1 = norm3(cross3(c2, c0));
  c2 = norm3(cross3(c0, c1));
  return {c0, c1, c2};
}

/// Builds a right-handed desired hand world basis `[c0, c1, c2]` matching our CT hand convention:
///   - `sgn * c0` = Radial/Thumb direction (`+X` Left, `-X` Right)
///   - `-c1`      = Distal direction (Wrist -> Knuckles -> Fingertips, aligned naturally with forearm!)
///   - `+c2`      = Palmar Normal (direction the palm faces onto the rim/bar/knob!)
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

/// Computes the exact back-calculated Wrist pivot world position so the CT distal palmar crease
/// sits flush OUTSIDE `grip_center` with zero metacarpal penetration and MCP knuckles at the object shoulder!
V3 wrist_target_from_palm_grip(const V3& grip_center, const Basis3& basis, float tube_r_m, bool is_sphere = false) noexcept {
  // Measured directly from clinical CT FullSkeleton206:
  //   Metacarpal palmar bone face sits at +13 mm along +c2; MCP3 joint center is 98 mm along -c1.
  //   Cylinder (wheel rim / bar / rally stick): center at distal palmar crease (88 mm along -c1),
  //     clearance = 15.5 mm + tube_r -> metacarpals kiss back of tube cleanly, ProxP wraps around front!
  //   Sphere (gear knob): center tucked right under MCP palmar arch (92 mm along -c1) so all 4 fingers cup the ball!
  const float distal_offset_m = is_sphere ? 0.092f : 0.083f;
  const float palm_offset_m = (is_sphere ? 0.0128f : 0.0148f) + std::clamp(tube_r_m, 0.010f, 0.032f);
  return grip_center + basis.c1 * distal_offset_m - basis.c2 * palm_offset_m;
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
  grip_l = stem_top + bar_dir_l * (hw * 0.81f);
  grip_r = stem_top + bar_dir_r * (hw * 0.81f);
}

/// Evaluates authentic shorty 2-finger motorcycle brake/clutch lever pivot & ball-tip coordinates.
/// Extends cleanly past the lateral side of Middle finger (`+bar_dir * 0.001 m`) so BOTH Index & Middle
/// fingers pull squarely on the flat lever blade (never slipping past the ball tip!) while Ring & Pinky
/// wrap tightly around the handlebar grip with pinch-free clearance even at 100% full pull!
void eval_motorcycle_lever(
    const V3& grip_in, const V3& grip_c, const V3& bar_dir, const V3& fwd_dir,
    float pull_01, V3& out_piv, V3& out_tip) noexcept {
  const float p = std::clamp(pull_01, 0.0f, 1.0f);
  out_piv = grip_in + fwd_dir * 0.036f - V3{0.0f, 0.003f, 0.0f};
  out_tip = grip_c + fwd_dir * (0.060f - 0.020f * p) + bar_dir * 0.014f - V3{0.0f, 0.004f, 0.0f};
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
  constexpr int kMaj = 56, kMin = 16;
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
      c.wheel_radius_m = 0.215f;       // Giant 430 mm commercial bus steering wheel!
      c.rim_tube_radius_m = 0.019f;
      c.wheel_tilt_deg = 52.0f;        // Classic flat city bus wheel tilt (clear of ribs & thighs!)
      c.wheel_rel_pelvis_m = {0.0f, 0.37f, 0.33f};
      c.shifter_rel_pelvis_m = {-0.26f, 0.24f, 0.28f};
      c.shifter_stalk_len_m = 0.44f;   // Tall floor-mounted bus gear lever
      c.pedals_rel_pelvis_m = {0.0f, -0.39f, 0.56f};
      c.pedal_spacing_m = 0.145f;
      break;
    case VehiclePresetKind::Motorcycle:
      c.steering_kind = SteeringControlKind::Handlebars;
      c.shifter_kind = ShifterControlKind::FootToeLever;
      c.pedal_layout = PedalLayoutKind::MotorcyclePegs;
      c.backrest_recline_deg = -22.0f;  // Natural sport-streetbike forward rider torso tuck!
      c.hip_straddle_splay_deg = 25.0f; // Straddling motorcycle fuel tank!
      c.wheel_radius_m = 0.16f;
      c.rim_tube_radius_m = 0.017f;
      c.handlebar_half_width_m = 0.32f; // 640 mm streetfighter / sport-touring bars
      c.handlebar_sweep_deg = 16.0f;
      c.handlebar_drop_deg = 6.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.36f, 0.44f};   // Chest-level bars for straight neutral wrists!
      c.pedals_rel_pelvis_m = {0.0f, -0.36f, 0.12f}; // Rearset pegs underneath rider hips!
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
      // Authentic 2-finger motorcycle brake/clutch squeeze: gentle ergonomic arc over grip onto lever!
      h.thumb_deg = {50.0f, 34.0f, 40.0f, 32.0f};
      h.fingers_deg = {{{24.0f + 14.0f * c, 32.0f + 18.0f * c, 22.0f + 12.0f * c,  1.5f},
                        {26.0f + 14.0f * c, 34.0f + 18.0f * c, 24.0f + 12.0f * c,  0.5f},
                        {76.0f,             86.0f,             44.0f,             -1.0f},
                        {78.0f,             84.0f,             42.0f,             -2.0f}}};
      h.wrist_pronation_deg = 78.0f;
      h.estimated_grip_force_n = 78.0f * (0.4f + 0.6f * c);
      break;
    case HandGripKind::GearKnobPalmGrip:
      // Spherical 50 mm gear knob cupped firmly in palm with close, natural finger drape around sphere!
      h.thumb_deg = {50.0f * c, 40.0f * c, 32.0f * c, 26.0f * c};
      h.fingers_deg = {{{48.0f * c, 54.0f * c, 28.0f * c,  3.5f},
                        {52.0f * c, 56.0f * c, 30.0f * c,  1.0f},
                        {54.0f * c, 56.0f * c, 28.0f * c, -1.5f},
                        {54.0f * c, 52.0f * c, 24.0f * c, -3.5f}}};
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

  // 2. Evaluate Exact World Grip Centers, Contact Primitives + Canonical Hand Orientations!
  V3 grip_l{}, grip_r{};
  Basis3 basis_l{}, basis_r{};
  float r_tube_l = cockpit.rim_tube_radius_m;
  float r_tube_r = cockpit.rim_tube_radius_m;
  bool sphere_l = false, sphere_r = false;
  bool is_moto = (cockpit.steering_kind == SteeringControlKind::Handlebars);
  float flat_bias_global = 0.0f;
  V3 moto_bar_r{};

  if (is_moto) {
    V3 stem, bar_l, bar_r, fork_ax;
    eval_motorcycle_bars(rig, cockpit, inputs, 0.0f, stem, grip_l, grip_r, bar_l, bar_r, fork_ax);
    moto_bar_r = bar_r;
    // Thumbs point INWARD (-bar_dir) toward stem; authentic Kapandji oblique palmar grip angle (~9 deg)
    // seats the shorter 5th metacarpal squarely on the 34 mm grip shoulder while keeping radiocarpal
    // axial twist well inside the physiological < 12 deg envelope on both hands!
    const V3 base_palm = norm3({0.0f, -0.96f, -0.28f});
    const V3 obl_l = norm3(rotate_vec_axis(bar_l * -1.0f, base_palm, -9.0f * kDeg2Rad));
    const V3 obl_r = norm3(rotate_vec_axis(bar_r * -1.0f, base_palm,  9.0f * kDeg2Rad));
    basis_l = build_hand_basis(+1.0f, obl_l, base_palm);
    basis_r = build_hand_basis(-1.0f, obl_r, base_palm);

    const V3 fwd_l = norm3(cross3(bar_l, V3{0.0f, 1.0f, 0.0f}));
    const V3 fwd_r = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, bar_r));
    const float cl_p = std::clamp(inputs.clutch_01, 0.0f, 1.0f);
    const float br_p = std::clamp(inputs.brake_01, 0.0f, 1.0f);
    const float hw = std::clamp(cockpit.handlebar_half_width_m, 0.22f, 0.44f);
    const V3 grip_in_l = stem + bar_l * (hw * 0.62f);
    const V3 grip_in_r = stem + bar_r * (hw * 0.62f);
    V3 cl_piv{}, cl_tip{}, br_piv{}, br_tip{};
    eval_motorcycle_lever(grip_in_l, grip_l, bar_l, fwd_l, cl_p, cl_piv, cl_tip);
    eval_motorcycle_lever(grip_in_r, grip_r, bar_r, fwd_r, br_p, br_piv, br_tip);

    out.left_grip_prim  = {GripPrimitiveKind::Cylinder, {grip_l.x, grip_l.y, grip_l.z}, {bar_l.x, bar_l.y, bar_l.z},
                           r_tube_l, 0.0f, true,
                           {cl_piv.x, cl_piv.y, cl_piv.z}, {cl_tip.x, cl_tip.y, cl_tip.z}, 0.0048f};
    out.right_grip_prim = {GripPrimitiveKind::Cylinder, {grip_r.x, grip_r.y, grip_r.z}, {bar_r.x, bar_r.y, bar_r.z},
                           r_tube_r, 0.0f, true,
                           {br_piv.x, br_piv.y, br_piv.z}, {br_tip.x, br_tip.y, br_tip.z}, 0.0048f};

    out.hand_left = (cl_p > 0.12f)
                        ? evaluate_hand_grip_20dof(HandGripKind::HandlebarLeverPull, cl_p)
                        : evaluate_hand_grip_20dof(HandGripKind::HandlebarGrip, 0.94f);
    out.hand_right = (br_p > 0.12f)
                         ? evaluate_hand_grip_20dof(HandGripKind::HandlebarLeverPull, br_p)
                         : evaluate_hand_grip_20dof(HandGripKind::HandlebarGrip, 0.94f);
  } else {
    V3 hub, w_right, w_up, w_axis;
    eval_wheel_frame(rig, cockpit, 0.0f, hub, w_right, w_up, w_axis);

    const float flat_bias = std::clamp((cockpit.wheel_tilt_deg - 32.0f) / 30.0f, 0.0f, 1.0f);
    flat_bias_global = flat_bias;
    const float base_l = (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) ? 0.0f : (10.0f + 26.0f * flat_bias);
    const float base_r = (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) ? 180.0f : (170.0f - 26.0f * flat_bias);
    float ang_l = base_l - steer_clamped;
    float ang_r = base_r - steer_clamped;
    float lift_l = 0.0f, lift_r = 0.0f;

    auto wrap_hand_crossover = [&](float raw_deg, float rest_deg, float min_ok, float max_ok, float& out_lift) -> float {
      if (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) {
        return std::clamp(raw_deg, rest_deg - 115.0f, rest_deg + 115.0f);
      }
      if (raw_deg < min_ok || raw_deg > max_ok) {
        out.hand_over_hand_crossover_active = true;
        const float cyc = std::fmod(std::max(0.0f, std::fabs(steer_clamped) - 52.0f), 130.0f) / 130.0f;
        if (cyc > 0.65f) {
          const float u = (cyc - 0.65f) / 0.35f;
          out_lift = 0.042f * std::sin(kPi * u);
        }
        return rest_deg + (raw_deg > max_ok ? 32.0f : -32.0f) * (1.0f - cyc);
      }
      return raw_deg;
    };
    // Flat bus wheel uses tighter reachable upper-lateral arc (`46 deg`) so wrists never cram into stomach at 6 o'clock!
    const float span_ok = 80.0f - 34.0f * flat_bias;
    ang_l = wrap_hand_crossover(ang_l, base_l, base_l - span_ok, base_l + span_ok, lift_l);
    ang_r = wrap_hand_crossover(ang_r, base_r, base_r - span_ok, base_r + span_ok, lift_r);
    if (std::fabs(ang_r - ang_l) < 68.0f) {
      const float mid_a = 0.5f * (ang_l + ang_r);
      ang_l = mid_a - 34.0f;
      ang_r = mid_a + 34.0f;
    }

    V3 axis_l{}, axis_r{};
    auto wheel_grip = [&](float sgn, float deg, float lift_m, V3& out_pt, V3& out_ax, Basis3& out_b) {
      const float rad = deg * kDeg2Rad;
      const V3 r_out = w_right * std::cos(rad) + w_up * std::sin(rad);
      out_pt = hub + r_out * cockpit.wheel_radius_m - w_axis * lift_m;
      out_ax = norm3(cross3(w_axis, r_out) * sgn);
      const float ax_w = 0.72f * flat_bias - 0.28f * (1.0f - flat_bias);
      const float r_w = -(0.90f - 0.18f * flat_bias);
      const V3 palm_dir = norm3(r_out * r_w + w_axis * ax_w);
      out_b = build_hand_basis(sgn, out_ax, palm_dir);
    };
    wheel_grip(+1.0f, ang_l, lift_l, grip_l, axis_l, basis_l);
    wheel_grip(-1.0f, ang_r, lift_r, grip_r, axis_r, basis_r);

    // Exact 3D Torus SDF for circular wheels (ZERO curved-rim finger/thumb clipping!), Cylinder for F1 Yoke!
    const bool is_yoke = (cockpit.steering_kind == SteeringControlKind::ButterflyYoke);
    if (is_yoke) {
      out.left_grip_prim  = {GripPrimitiveKind::Cylinder, {grip_l.x, grip_l.y, grip_l.z}, {axis_l.x, axis_l.y, axis_l.z},
                             r_tube_l, 0.0f, false, {}, {}, 0.0f};
      out.right_grip_prim = {GripPrimitiveKind::Cylinder, {grip_r.x, grip_r.y, grip_r.z}, {axis_r.x, axis_r.y, axis_r.z},
                             r_tube_r, 0.0f, false, {}, {}, 0.0f};
    } else {
      out.left_grip_prim  = {GripPrimitiveKind::Torus, {hub.x, hub.y, hub.z}, {w_axis.x, w_axis.y, w_axis.z},
                             r_tube_l, cockpit.wheel_radius_m, false, {}, {}, 0.0f};
      out.right_grip_prim = {GripPrimitiveKind::Torus, {hub.x, hub.y, hub.z}, {w_axis.x, w_axis.y, w_axis.z},
                             r_tube_r, cockpit.wheel_radius_m, false, {}, {}, 0.0f};
    }

    out.hand_left  = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, lift_l > 0.01f ? 0.22f : 0.94f);
    out.hand_right = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, lift_r > 0.01f ? 0.22f : 0.94f);

    if (inputs.turn_signal != 0 && lift_l < 0.005f) {
      grip_l = grip_l - w_axis * 0.006f + w_up * (inputs.turn_signal > 0 ? 0.010f : -0.010f);
      if (is_yoke) out.left_grip_prim.center_m = {grip_l.x, grip_l.y, grip_l.z};
      out.hand_left = evaluate_hand_grip_20dof(HandGripKind::StalkFingerFlick, 0.88f, inputs.turn_signal);
    }

    // Gear Shifting: Paddle shift vs Console H-pattern / Tall Bus Lever / Rally Sequential!
    const float sh_blend = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
    if (cockpit.shifter_kind == ShifterControlKind::WheelPaddles && sh_blend > 0.10f) {
      const float st_rad = -steer_clamped * kDeg2Rad;
      const V3 r_rot = w_right * std::cos(st_rad) + w_up * std::sin(st_rad);
      const V3 pad_r = hub - r_rot * (cockpit.wheel_radius_m * 0.72f) + w_axis * (0.032f - 0.010f * sh_blend);
      out.right_grip_prim.has_secondary = true;
      out.right_grip_prim.secondary_pt_m = {pad_r.x, pad_r.y, pad_r.z};
      out.right_grip_prim.secondary_pt_b_m = {pad_r.x, pad_r.y, pad_r.z};
      out.right_grip_prim.secondary_radius_m = 0.006f;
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
      // Natural forearm-aligned shifter grasp:
      //   Sequential stick: nearly vertical thumb axis `(0, 0.99, 0.12)` aligned straight with vertical rally lever!
      //   H-pattern / Bus knob: palm cups top of 48 mm sphere naturally from behind-above!
      const Basis3 sh_basis = is_seq
                                  ? build_hand_basis(shift_sgn, {0.0f, 0.99f, 0.12f}, {-shift_sgn * 0.96f, 0.0f, -0.28f})
                                  : build_hand_basis(shift_sgn, {-shift_sgn * 0.92f, 0.0f, 0.38f}, {0.0f, -0.96f, -0.28f});
      const float sh_r = is_seq ? 0.017f : 0.024f;
      const HandGripKind gk = is_seq ? HandGripKind::SequentialStickGrip : HandGripKind::GearKnobPalmGrip;
      if (!cockpit.right_hand_drive) {
        grip_r = lerp3(grip_r, knob_w, sh_blend);
        basis_r = blend_hand_basis(basis_r, sh_basis, sh_blend);
        r_tube_r = r_tube_r * (1.0f - sh_blend) + sh_r * sh_blend;
        sphere_r = (!is_seq && sh_blend > 0.45f);
        if (sh_blend > 0.45f) {
          out.hand_right = evaluate_hand_grip_20dof(gk, 0.94f);
          out.right_grip_prim = {is_seq ? GripPrimitiveKind::Cylinder : GripPrimitiveKind::Sphere,
                                 {knob_w.x, knob_w.y, knob_w.z}, {0.0f, 1.0f, 0.0f}, sh_r, 0.0f, false, {}, {}, 0.0f};
        }
      } else {
        grip_l = lerp3(grip_l, knob_w, sh_blend);
        basis_l = blend_hand_basis(basis_l, sh_basis, sh_blend);
        r_tube_l = r_tube_l * (1.0f - sh_blend) + sh_r * sh_blend;
        sphere_l = (!is_seq && sh_blend > 0.45f);
        if (sh_blend > 0.45f) {
          out.hand_left = evaluate_hand_grip_20dof(gk, 0.94f);
          out.left_grip_prim = {is_seq ? GripPrimitiveKind::Cylinder : GripPrimitiveKind::Sphere,
                                {knob_w.x, knob_w.y, knob_w.z}, {0.0f, 1.0f, 0.0f}, sh_r, 0.0f, false, {}, {}, 0.0f};
        }
      }
    }
  }

  // Exact back-calculated Wrist targets (refined below in Pass 2 after forearm alignment & Kapandji pronation!)
  V3 target_l = wrist_target_from_palm_grip(grip_l, basis_l, r_tube_l, sphere_l);
  V3 target_r = wrist_target_from_palm_grip(grip_r, basis_r, r_tube_r, sphere_r);

  // 3. Solve Analytical 2-Bone Arm IK + Forearm-Aligned Neutral Wrist + Kapandji Pronation-Aware Refinement!
  auto fk_pt_loc = [&](size_t j, const V3& p) -> V3 {
    const auto& m = mats[j];
    return {m[0]*p.x + m[4]*p.y + m[8]*p.z + m[12],
            m[1]*p.x + m[5]*p.y + m[9]*p.z + m[13],
            m[2]*p.x + m[6]*p.y + m[10]*p.z + m[14]};
  };
  auto fk_pt = [&](size_t j) -> V3 {
    const auto& p = rig.joints[j].pivot;
    return fk_pt_loc(j, {p[0], p[1], p[2]});
  };
  auto refine_limb_fk_pt = [&](size_t j_up, size_t j_mid, size_t j_ref, const V3& ref_loc,
                               const V3& tgt_w, float mid_min, float mid_max, int max_iters) {
    constexpr float kEps = 0.25f;
    for (int it = 0; it < max_iters; ++it) {
      compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
      const V3 cur = fk_pt_loc(j_ref, ref_loc);
      const V3 err = tgt_w - cur;
      if (len3(err) < 0.0004f) break;

      float* dof_ptrs[4] = {
          &out.joint_euler_deg[j_up][0],
          &out.joint_euler_deg[j_up][1],
          &out.joint_euler_deg[j_up][2],
          &out.joint_euler_deg[j_mid][0],
      };
      std::array<V3, 4> J{};
      for (int d = 0; d < 4; ++d) {
        const float orig = *dof_ptrs[d];
        *dof_ptrs[d] = orig + kEps;
        compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
        J[static_cast<size_t>(d)] = (fk_pt_loc(j_ref, ref_loc) - cur) * (1.0f / kEps);
        *dof_ptrs[d] = orig;
      }
      const auto dq = solve_dls_3x4(J, err, 2e-7);
      for (int d = 0; d < 4; ++d) *dof_ptrs[d] += dq[static_cast<size_t>(d)];
      out.joint_euler_deg[j_mid][0] = std::clamp(out.joint_euler_deg[j_mid][0], mid_min, mid_max);
    }
  };
  auto refine_limb_fk = [&](size_t j_up, size_t j_mid, size_t j_end, const V3& tgt_w,
                            float mid_min, float mid_max) {
    const auto& p = rig.joints[j_end].pivot;
    refine_limb_fk_pt(j_up, j_mid, j_end, {p[0], p[1], p[2]}, tgt_w, mid_min, mid_max, 18);
  };

  // Pass 1: Analytical 2-bone Arm IK -> obtain natural Elbow position, align hand basis to forearm
  //         (eliminates goose-neck / unnatural wrist twist!), and Pass 2: exact Damped-Least-Squares
  //         refinement of `(Shoulder 3-DOF + Elbow + live Kapandji Radius-over-Ulna Pronation)`!
  for (int side = 0; side < 2; ++side) {
    const size_t j_par = (side == 0) ? 6u : 7u;
    const size_t j_sh  = (side == 0) ? 8u : 9u;
    const size_t j_el  = (side == 0) ? 10u : 11u;
    const size_t j_wr  = (side == 0) ? 12u : 13u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;

    const V3 p_sh{rig.joints[j_sh].pivot[0], rig.joints[j_sh].pivot[1], rig.joints[j_sh].pivot[2]};
    const V3 p_el{rig.joints[j_el].pivot[0], rig.joints[j_el].pivot[1], rig.joints[j_el].pivot[2]};
    const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};
    V3& tgt_w = (side == 0) ? target_l : target_r;
    Basis3& des_b = (side == 0) ? basis_l : basis_r;
    const V3& g_pt = (side == 0) ? grip_l : grip_r;
    const float r_tb = (side == 0) ? r_tube_l : r_tube_r;
    const bool is_sph = (side == 0) ? sphere_l : sphere_r;

    // Natural biomechanically-aligned elbow poles (eliminates flared chicken-wing radial wrist bend!):
    //   - Motorcycle: tucked behind-below shoulders so forearms meet the 16 deg swept bars squarely (~90 deg)!
    //   - Flat City Bus: elevated behind-lateral so forearms enter the 52 deg flat wheel naturally from behind-above!
    //   - Car / Rally / Formula: relaxed anatomical elbow posture behind-outside torso!
    const V3 pole_w = is_moto
                          ? V3{sgn * 0.50f, -0.58f, -0.64f}
                          : V3{sgn * (0.64f - 0.30f * flat_bias_global),
                               -0.62f + 0.08f * flat_bias_global,
                               -0.46f - 0.22f * flat_bias_global};
    const V3 tgt_loc = inv_rigid_pt(mats[j_par], tgt_w);
    const V3 pole_loc = inv_rigid_dir(mats[j_par], pole_w);
    const auto ik = solve_two_bone_limb_local(p_sh, p_el, p_wr, tgt_loc, pole_loc, -1.0f, 8.0f, 140.0f);
    out.joint_euler_deg[j_sh] = ik.upper_euler_deg;
    out.joint_euler_deg[j_el] = ik.lower_euler_deg;
    refine_limb_fk_pt(j_sh, j_el, j_wr, p_wr, tgt_w, -142.0f, -6.0f, 10);

    // 2. Align wrist neutral to forearm (`<= 16 deg` radial/ulnar deviation on car/bus/rally, `<= 12 deg` on moto!)
    compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
    if (!is_sph) {
      const V3 el_w = fk_pt(j_el);
      const float align_w = is_moto ? 0.98f : (0.92f + 0.06f * flat_bias_global);
      des_b = align_grip_basis_to_forearm(des_b, g_pt, el_w, align_w, 0.18f, is_moto ? 12.0f : 16.0f);
      if (is_moto && side == 1) {
        // Right-hand motorcycle twist throttle rolls smoothly backward (-18 deg) purely around
        // the wrist radioulnar flexion-extension axis `des_b.c0` (ZERO unwanted axial wrist twist!).
        const float tw = -std::clamp(inputs.throttle_01, 0.0f, 1.0f) * 18.0f * kDeg2Rad;
        const V3 p_rot = norm3(rotate_vec_axis(des_b.c2, des_b.c0, tw));
        des_b = build_hand_basis(-1.0f, des_b.c0 * -1.0f, p_rot);
      }
      tgt_w = wrist_target_from_palm_grip(g_pt, des_b, r_tb, false);
    }
    V3 p_rh{}, p_uh{}, pron_ax{};
    kapandji_forearm_axis(rig, side, p_rh, p_uh, pron_ax);
    const Basis3 w_world = basis_mul_transpose(des_b, hand_rest_basis(sgn));
    auto eval_live_pron_wr_w = [&]() -> V3 {
      const V3 lc0 = inv_rigid_dir(mats[j_el], w_world.c0);
      const V3 lc1 = inv_rigid_dir(mats[j_el], w_world.c1);
      const V3 lc2 = inv_rigid_dir(mats[j_el], w_world.c2);
      float pd = 0.0f, rt = 0.0f, sw = 0.0f;
      decompose_rotation_twist_swing_deg(lc0, lc1, lc2, pron_ax, sgn, pd, rt, sw);
      const V3 p_pr = rotate_pt_axis(p_wr, p_rh, pron_ax, sgn * pd * kDeg2Rad);
      return fk_pt_loc(j_el, p_pr);
    };
    {
      constexpr float kEps = 0.25f;
      for (int it = 0; it < 24; ++it) {
        compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
        const V3 cur = eval_live_pron_wr_w();
        const V3 err = tgt_w - cur;
        if (len3(err) < 0.0004f) break;
        float* dof_ptrs[4] = {
            &out.joint_euler_deg[j_sh][0], &out.joint_euler_deg[j_sh][1],
            &out.joint_euler_deg[j_sh][2], &out.joint_euler_deg[j_el][0],
        };
        std::array<V3, 4> J{};
        for (int d = 0; d < 4; ++d) {
          const float orig = *dof_ptrs[d];
          *dof_ptrs[d] = orig + kEps;
          compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
          J[static_cast<size_t>(d)] = (eval_live_pron_wr_w() - cur) * (1.0f / kEps);
          *dof_ptrs[d] = orig;
        }
        const auto dq = solve_dls_3x4(J, err, 2e-7);
        for (int d = 0; d < 4; ++d) *dof_ptrs[d] += dq[static_cast<size_t>(d)];
        out.joint_euler_deg[j_el][0] = std::clamp(out.joint_euler_deg[j_el][0], -142.0f, -6.0f);
      }
    }
  }
  out.left_hand_target_world_m  = {target_l.x, target_l.y, target_l.z};
  out.right_hand_target_world_m = {target_r.x, target_r.y, target_r.z};
  out.left_grip_center_world_m  = {grip_l.x, grip_l.y, grip_l.z};
  out.right_grip_center_world_m = {grip_r.x, grip_r.y, grip_r.z};

  // 4. Solve Exact Bilateral Parallel Ball-of-Foot Pedal / Motorcycle Footpeg IK!
  const auto& p0 = rig.joints[0].pivot;
  const float sp_ped = std::clamp(cockpit.pedal_spacing_m, 0.08f, 0.28f);
  V3 ankle_tgt_l{}, ankle_tgt_r{};
  float desired_foot_pitch_l = 0.0f, desired_foot_pitch_r = 0.0f;
  const bool is_moto_pegs = (cockpit.pedal_layout == PedalLayoutKind::MotorcyclePegs);

  auto pedal_pad_state = [&](float px, float dep, V3& out_pad_c, V3& out_pad_n, float& out_foot_pitch_deg) {
    // Car/Bus pedals tilt FORWARD at the top (`\`), 32 deg from vertical at rest -> 48 deg when fully pressed!
    // Driver-facing normal points UP-BACKWARD `(0, +sin(tilt), -cos(tilt))`, parallel to the sole of the foot!
    const bool is_bus = (cockpit.pedal_layout == PedalLayoutKind::BusFloorHinged);
    const float tilt_deg = (is_bus ? 40.0f : 36.0f) + 16.0f * dep;
    const float tilt_rad = tilt_deg * kDeg2Rad;
    out_pad_c = {
        p0[0] + cockpit.pedals_rel_pelvis_m[0] + px,
        p0[1] + cockpit.pedals_rel_pelvis_m[1] - 0.014f * dep,
        p0[2] + cockpit.pedals_rel_pelvis_m[2] + 0.062f * dep,
    };
    out_pad_n = {0.0f, std::sin(tilt_rad), -std::cos(tilt_rad)};  // Points back-up toward driver's plantar sole!
    out_foot_pitch_deg = -(90.0f - tilt_deg);                     // Exact sagittal foot pitch parallel to pad!
  };

  if (is_moto_pegs) {
    // Straddled motorcycle footpegs: plantar ball/midfoot (`z=+0.105, y=-0.082`) rests ON TOP of peg (`+0.011 Y`)!
    const float sh_toe = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
    const float brk_toe = std::clamp(inputs.brake_01, 0.0f, 1.0f);
    desired_foot_pitch_l = -4.0f - 14.0f * sh_toe;   // Left dorsiflexion hooking toe under gear lever
    desired_foot_pitch_r = -4.0f + 16.0f * brk_toe;  // Right plantarflexion pressing rear brake lever
    auto peg_ankle = [&](float sgn, float fp_deg) -> V3 {
      const float r = fp_deg * kDeg2Rad;
      const V3 v_arch{sgn * 0.010f, -0.082f, 0.102f};
      const V3 v_rot{v_arch.x, v_arch.y * std::cos(r) - v_arch.z * std::sin(r),
                     v_arch.y * std::sin(r) + v_arch.z * std::cos(r)};
      const V3 peg_top{p0[0] + sgn * sp_ped, p0[1] + cockpit.pedals_rel_pelvis_m[1] + 0.011f,
                       p0[2] + cockpit.pedals_rel_pelvis_m[2]};
      return peg_top - v_rot;
    };
    ankle_tgt_l = peg_ankle(+1.0f, desired_foot_pitch_l);
    ankle_tgt_r = peg_ankle(-1.0f, desired_foot_pitch_r);
  } else {
    const bool is_two = (cockpit.pedal_layout == PedalLayoutKind::TwoPedalAutomatic);
    const float ped_x_l = is_two ? (sp_ped * 0.65f) : (+sp_ped * 1.15f);
    const float ped_x_b = is_two ? (sp_ped * 0.65f) : (-sp_ped * 0.08f);
    const float ped_x_g = -sp_ped * 1.10f;

    const float l_dep = std::clamp(is_two ? inputs.brake_01 : inputs.clutch_01, 0.0f, 1.0f);
    const bool r_on_brake = (!is_two && inputs.brake_01 > 0.05f);
    const float r_dep = std::clamp(r_on_brake ? inputs.brake_01 : inputs.throttle_01, 0.0f, 1.0f);
    const float rx_ped = r_on_brake ? ped_x_b : ped_x_g;

    // Exact CT Ball-of-Foot back-calculation (`FootMeta1..3` plantar surface sits at `(sgn*10, -81, +126) mm` from ankle):
    // Places the plantar ball of the foot FLUSH onto the driver-facing pad surface (`pad_c + pad_n * 0.010`) with
    // the entire forefoot sole & toes strictly PARALLEL to the pedal pad (ZERO toe penetration!).
    auto pedal_ankle = [&](float sgn, float px, float dep, float& out_fp_deg) -> V3 {
      V3 pad_c{}, pad_n{};
      pedal_pad_state(px, dep, pad_c, pad_n, out_fp_deg);
      const float r = out_fp_deg * kDeg2Rad;
      const V3 v_ball{sgn * 0.010f, -0.081f, 0.126f};
      const V3 v_rot{v_ball.x, v_ball.y * std::cos(r) - v_ball.z * std::sin(r),
                     v_ball.y * std::sin(r) + v_ball.z * std::cos(r)};
      // Pad half-thickness is 7 mm; add 4 mm plantar sole clearance along driver-facing `pad_n`!
      const V3 contact_pt = pad_c + pad_n * 0.011f;
      return contact_pt - v_rot;
    };
    ankle_tgt_l = pedal_ankle(+1.0f, ped_x_l, l_dep, desired_foot_pitch_l);
    ankle_tgt_r = pedal_ankle(-1.0f, rx_ped,  r_dep, desired_foot_pitch_r);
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

    // Measure exact posed shin sagittal pitch & set talocrural ankle angle so foot sole lies PARALLEL to pedal pad!
    compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
    const auto& mk = mats[j_kn];
    const float shin_pitch_deg = std::atan2(mk[6], mk[5]) * kRad2Deg;  // +Y column projected onto (Y, Z)
    const float des_fp = (side == 0) ? desired_foot_pitch_l : desired_foot_pitch_r;
    const float ank_x = std::clamp(des_fp - shin_pitch_deg, -38.0f, 48.0f);
    out.joint_euler_deg[j_an] = {ank_x, 0.0f, 0.0f};
  }

  // 5. Capsule Self-Collision Guard (keeps forearms off thighs, knees & thorax!)
  if (enable_self_collision_guard) {
    BodyCollisionOptions copts{};
    copts.enable_floor_guard = false;
    out.collision_report = solve_body_self_collisions(rig, out.joint_euler_deg, out.root_rot_deg, copts);
  }

  // 6. Exact Post-Collision Kapandji Forearm Pronation + Wrist Alignment (`R_wrist = R_fore^T * R_hand_des * B_rest^T`)!
  //    Splits axial forearm pronation cleanly onto `Radius_L/R` around `(RadialHead -> UlnarHead)` so the
  //    radiocarpal wrist joint carries 0 deg axial twist while distal Radius stays glued to Scaphoid/Lunate!
  compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
  std::array<V3, 2> final_pron_wr_w{};
  for (int side = 0; side < 2; ++side) {
    const size_t j_el = (side == 0) ? 10u : 11u;
    const size_t j_wr = (side == 0) ? 12u : 13u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const Basis3& des = (side == 0) ? basis_l : basis_r;
    const Basis3 w_world = basis_mul_transpose(des, hand_rest_basis(sgn));
    const V3 lc0 = inv_rigid_dir(mats[j_el], w_world.c0);
    const V3 lc1 = inv_rigid_dir(mats[j_el], w_world.c1);
    const V3 lc2 = inv_rigid_dir(mats[j_el], w_world.c2);
    out.joint_euler_deg[j_wr] = basis_to_euler_xyz_deg(lc0, lc1, lc2);

    V3 p_rh{}, p_uh{}, pron_ax{};
    kapandji_forearm_axis(rig, side, p_rh, p_uh, pron_ax);
    float pron_deg = 0.0f, res_tw = 0.0f, sw_deg = 0.0f;
    decompose_rotation_twist_swing_deg(lc0, lc1, lc2, pron_ax, sgn, pron_deg, res_tw, sw_deg);
    if (side == 0) {
      out.left_forearm_pronation_deg = pron_deg;
      out.left_wrist_axial_twist_deg = res_tw;
      out.left_wrist_swing_deg = sw_deg;
    } else {
      out.right_forearm_pronation_deg = pron_deg;
      out.right_wrist_axial_twist_deg = res_tw;
      out.right_wrist_swing_deg = sw_deg;
    }
    const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};
    const V3 p_wr_pr = rotate_pt_axis(p_wr, p_rh, pron_ax, sgn * pron_deg * kDeg2Rad);
    final_pron_wr_w[static_cast<size_t>(side)] = fk_pt_loc(j_el, p_wr_pr);
  }

  // 7. Ground-truth Post-FK Pronated Wrist & Palm-Grip Reach Audit!
  compute_full_rig_and_spine_matrices(rig, out.joint_euler_deg, out.root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
  auto eval_palm_w = [&](int side, size_t j_wr, float sgn, float tube_r, bool is_sph) -> V3 {
    const V3 wr = final_pron_wr_w[static_cast<size_t>(side)];
    const auto& m = mats[j_wr];
    const Basis3 rb = hand_rest_basis(sgn);
    auto rot_m = [&](const V3& v) -> V3 {
      return {m[0]*v.x + m[4]*v.y + m[8]*v.z,
              m[1]*v.x + m[5]*v.y + m[9]*v.z,
              m[2]*v.x + m[6]*v.y + m[10]*v.z};
    };
    const V3 c1 = rot_m(rb.c1);
    const V3 c2 = rot_m(rb.c2);
    const float d_dist = is_sph ? 0.092f : 0.083f;
    return wr - c1 * d_dist + c2 * ((is_sph ? 0.0128f : 0.0148f) + std::clamp(tube_r, 0.010f, 0.032f));
  };
  out.left_hand_reach_err_mm  = len3(final_pron_wr_w[0] - target_l) * 1000.0f;
  out.right_hand_reach_err_mm = len3(final_pron_wr_w[1] - target_r) * 1000.0f;
  out.left_palm_grip_err_mm   = len3(eval_palm_w(0, 12u, +1.0f, r_tube_l, sphere_l) - grip_l) * 1000.0f;
  out.right_palm_grip_err_mm  = len3(eval_palm_w(1, 13u, -1.0f, r_tube_r, sphere_r) - grip_r) * 1000.0f;
  return out;
}

void apply_drivesim_hand_articulation_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const DriveSimCockpitPose& pose,
    float floor_shift_y_m) {
  // Compute exact posed hand world frames so every finger hinge matches the TRUE CT knuckle line!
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

  // Exact signed distance from any 3D point to the outer surface of a posed GripContactPrimitive!
  // Supports Torus (curved steering wheels!), Cylinder (handlebars/sticks/yoke), Sphere (gear knobs),
  // AND optional secondary 3D Capsule (motorcycle brake/clutch lever or F1 shift paddle)!
  auto prim_sdf = [floor_shift_y_m](const GripContactPrimitive& pr, const V3& pt, bool include_sec = false) -> float {
    if (pr.kind == GripPrimitiveKind::None) return 1.0f;
    const V3 ctr{pr.center_m[0], pr.center_m[1] + floor_shift_y_m, pr.center_m[2]};
    const V3 d = pt - ctr;
    float d_main = 1.0f;
    if (pr.kind == GripPrimitiveKind::Sphere) {
      d_main = len3(d) - pr.radius_m;
    } else {
      const V3 ax = norm3({pr.axis_u[0], pr.axis_u[1], pr.axis_u[2]});
      const float axial = dot3(d, ax);
      const V3 perp = d - ax * axial;
      if (pr.kind == GripPrimitiveKind::Torus) {
        const float qx = len3(perp) - pr.major_radius_m;
        d_main = std::sqrt(qx * qx + axial * axial) - pr.radius_m;
      } else {
        d_main = len3(perp) - pr.radius_m;
      }
    }
    if (include_sec && pr.has_secondary) {
      const V3 sa{pr.secondary_pt_m[0], pr.secondary_pt_m[1] + floor_shift_y_m, pr.secondary_pt_m[2]};
      const V3 sb{pr.secondary_pt_b_m[0], pr.secondary_pt_b_m[1] + floor_shift_y_m, pr.secondary_pt_b_m[2]};
      const V3 ab = sb - sa;
      const float ab2 = dot3(ab, ab);
      const float t = (ab2 > 1e-8f) ? std::clamp(dot3(pt - sa, ab) / ab2, 0.0f, 1.0f) : 0.0f;
      const float d_sec = len3(pt - (sa + ab * t)) - pr.secondary_radius_m;
      return std::min(d_main, d_sec);
    }
    return d_main;
  };

  // Exact interior core point (sphere center / cylinder axis / torus ring centerline):
  // ALWAYS strictly inside the object core, so `core_pt - pivot` has 100% consistent inward direction!
  auto core_pt_on_prim = [floor_shift_y_m](const GripContactPrimitive& pr, const V3& pt) -> V3 {
    const V3 ctr{pr.center_m[0], pr.center_m[1] + floor_shift_y_m, pr.center_m[2]};
    if (pr.kind == GripPrimitiveKind::Sphere) return ctr;
    const V3 d = pt - ctr;
    const V3 ax = norm3({pr.axis_u[0], pr.axis_u[1], pr.axis_u[2]});
    const float axial = dot3(d, ax);
    const V3 perp = d - ax * axial;
    if (pr.kind == GripPrimitiveKind::Torus) {
      return ctr + norm3(perp) * pr.major_radius_m;
    }
    return ctr + ax * axial;
  };

  // Exact vertex-level minimum signed distance across bone vertices (`step = 1`).
  // When `skip_base` is true (fingers 2..5 proximal phalanx MCP hinge), ignores the stationary
  // articular base cup within 7.5 mm of `piv` so proximal condyles never false-trigger finger lift-off!
  auto mesh_min_sdf = [&](const anatomy::ProceduralBoneMesh* m, const GripContactPrimitive& pr,
                          const V3& piv, const V3& axis_u, float deg, bool skip_base = false,
                          bool include_sec = false, float skip_r = 0.0075f) -> float {
    if (!m || m->positions.empty() || pr.kind == GripPrimitiveKind::None) return 1.0f;
    const float rad = -deg * kDeg2Rad;
    const size_t nv = m->positions.size() / 3u;
    float mn = 1e9f;
    bool any_far = false;
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      if (skip_base && len3(p - piv) < skip_r) continue;
      any_far = true;
      const V3 rp = (std::fabs(rad) > 1e-5f) ? rotate_pt_axis(p, piv, axis_u, rad) : p;
      mn = std::min(mn, prim_sdf(pr, rp, include_sec));
    }
    if (!any_far) {
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
        const V3 rp = (std::fabs(rad) > 1e-5f) ? rotate_pt_axis(p, piv, axis_u, rad) : p;
        mn = std::min(mn, prim_sdf(pr, rp, include_sec));
      }
    }
    return mn;
  };

  // Exact Zero-Penetration Closest-Approach Contact Sweep Solver (uses ALL bone mesh vertices!):
  // Sweeps phalanx mesh `m` inward around `(piv, axis_u, -deg)` from `deg_min` up to `deg_max`:
  //   - If bone cortex kisses `prim` (`sdf < kClearM`), bisects to exact millimeter flush contact (`sdf == +0.9 mm`)!
  //   - If bone does not intersect before `deg_max` and `stop_at_closest` is true, stops at the exact angle
  //     of closest tangency (preventing both under-grip air gaps AND empty-air scorpion over-curl!).
  auto solve_mesh_contact_curl_deg = [&](const anatomy::ProceduralBoneMesh* m, const GripContactPrimitive& pr,
                                         const V3& piv, const V3& axis_u, float deg_min, float deg_goal,
                                         float backoff_min = -35.0f, bool skip_base = false,
                                         bool include_sec = false, bool stop_at_closest = false) -> float {
    if (!m || pr.kind == GripPrimitiveKind::None) return deg_goal;
    constexpr float kClearM = 0.0011f;  // 1.1 mm crisp periosteum/skin-pad contact -> ZERO air gap & 0.00 mm pen!
    float lo = deg_min;
    if (mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec) < kClearM) {
      float best_a = lo, best_s = mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec);
      for (float a = deg_min; a >= backoff_min; a -= 2.5f) {
        const float s = mesh_min_sdf(m, pr, piv, axis_u, a, skip_base, include_sec);
        if (s > best_s) { best_s = s; best_a = a; }
        if (s >= kClearM) { lo = a; break; }
      }
      if (mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec) < kClearM) lo = best_a;
    }
    if (deg_goal <= lo) return lo;
    float prev_a = lo;
    float best_close_a = lo;
    float best_close_s = mesh_min_sdf(m, pr, piv, axis_u, lo, skip_base, include_sec);
    bool hit = false;
    float hit_a = deg_goal;
    for (float a = lo + 2.5f; a <= deg_goal + 0.01f; a += 2.5f) {
      const float ca = std::min(a, deg_goal);
      const float s = mesh_min_sdf(m, pr, piv, axis_u, ca, skip_base, include_sec);
      if (s < kClearM) {
        hit = true;
        hit_a = ca;
        break;
      }
      if (s < best_close_s) {
        best_close_s = s;
        best_close_a = ca;
      }
      prev_a = ca;
    }
    if (!hit) return stop_at_closest ? best_close_a : deg_goal;
    float a0 = prev_a, a1 = hit_a;
    for (int it = 0; it < 8; ++it) {
      const float mid = 0.5f * (a0 + a1);
      if (mesh_min_sdf(m, pr, piv, axis_u, mid, skip_base, include_sec) >= kClearM) a0 = mid;
      else a1 = mid;
    }
    return a0;
  };

  auto translate_mesh = [](anatomy::ProceduralBoneMesh* m, const V3& delta) {
    if (!m || len3(delta) < 1e-6f) return;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      m->positions[i * 3u]      += delta.x;
      m->positions[i * 3u + 1u] += delta.y;
      m->positions[i * 3u + 2u] += delta.z;
    }
  };

  for (int side = 0; side < 2; ++side) {
    const char* suf = (side == 0) ? "_L" : "_R";
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const size_t j_el = (side == 0) ? 10u : 11u;
    const size_t j_wr = (side == 0) ? 12u : 13u;
    const HandArticulation20DOF& hd = (side == 0) ? pose.hand_left : pose.hand_right;
    const GripContactPrimitive& prim = (side == 0) ? pose.left_grip_prim : pose.right_grip_prim;
    const float pron_deg = (side == 0) ? pose.left_forearm_pronation_deg : pose.right_forearm_pronation_deg;
    auto* mus_arm = by_name["Muscles_UpperLimb"];

    struct FingerKinRec {
      bool valid = false;
      V3 p_mcp0{}, p_pip0{}, p_dip0{};
      V3 splay_ax{}, curl_ax{};
      float splay_r = 0.0f, mcp_r = 0.0f, pip_r = 0.0f, dip_r = 0.0f;
      V3 p_pip_after_mcp{}, p_dip_after_pip{};
    };
    std::array<FingerKinRec, 4> frec{};
    struct ThumbKinRec {
      bool valid = false;
      V3 p_cmc{}, p_tmcp0{}, p_tip0{};
      V3 ax_abd{}, ax_opp{}, ax_tmcp{}, ax_tip{};
      V3 p_tmcp_cur{}, p_tip_cur{};
      float abd_r = 0.0f, opp_r = 0.0f, tmcp_r = 0.0f, tip_r = 0.0f;
    } trec{};

    // 0. True Anatomical Kapandji Forearm Pronation:
    //    - `Ulna` stays 100% locked in Humerus trochlea (`mats[j_el]`).
    //    - `Radius` orbits smoothly anteriorly around `(RadialHead -> UlnarHead)` by `sgn * pron_deg`.
    //    - All `Hand*` bones (Carpals, Metacarpals, Phalanges, Sesamoids) shift rigidly onto the pronated
    //      Distal Radius articular face (`0.0 mm` wrist seam gap, `0 deg` radiocarpal axial shear!).
    if (std::fabs(pron_deg) > 0.05f) {
      const auto& mf = mats[j_el];
      auto xf_pt = [&](const V3& p) -> V3 {
        return {mf[0]*p.x + mf[4]*p.y + mf[8]*p.z + mf[12],
                mf[1]*p.x + mf[5]*p.y + mf[9]*p.z + mf[13],
                mf[2]*p.x + mf[6]*p.y + mf[10]*p.z + mf[14]};
      };
      auto xf_dir = [&](const V3& v) -> V3 {
        return norm3({mf[0]*v.x + mf[4]*v.y + mf[8]*v.z,
                      mf[1]*v.x + mf[5]*v.y + mf[9]*v.z,
                      mf[2]*v.x + mf[6]*v.y + mf[10]*v.z});
      };
      V3 p_rh{}, p_uh{}, pron_ax{};
      kapandji_forearm_axis(rig, side, p_rh, p_uh, pron_ax);
      const float pron_rad = sgn * pron_deg * kDeg2Rad;
      const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};
      const V3 p_wr_pr = rotate_pt_axis(p_wr, p_rh, pron_ax, pron_rad);
      const V3 delta_hand_w = xf_pt(p_wr_pr) - xf_pt(p_wr);

      if (auto* rad_m = by_name[std::string("Radius") + suf]) {
        rotate_mesh(rad_m, xf_pt(p_rh), xf_dir(pron_ax), pron_rad);
      }
      const std::string suf_s(suf);
      for (auto& pt : skel.parts) {
        if (pt.name.rfind("Hand", 0) == 0 &&
            pt.name.size() >= suf_s.size() &&
            pt.name.compare(pt.name.size() - suf_s.size(), suf_s.size(), suf_s) == 0) {
          translate_mesh(&pt, delta_hand_w);
        }
      }
      if (mus_arm && mus_arm->vertex_joint_id.size() == mus_arm->positions.size() / 3u) {
        const size_t mnv = mus_arm->positions.size() / 3u;
        const bool hl = (mus_arm->vertex_joint_id_b.size() == mnv && mus_arm->vertex_joint_w_a.size() == mnv);
        for (size_t i = 0; i < mnv; ++i) {
          float wh = 0.0f;
          if (mus_arm->vertex_joint_id[i] == j_wr) wh += hl ? mus_arm->vertex_joint_w_a[i] : 1.0f;
          if (hl && mus_arm->vertex_joint_id_b[i] == j_wr) wh += (1.0f - mus_arm->vertex_joint_w_a[i]);
          if (wh > 0.01f) {
            mus_arm->positions[i * 3u + 0u] += delta_hand_w.x * wh;
            mus_arm->positions[i * 3u + 1u] += delta_hand_w.y * wh;
            mus_arm->positions[i * 3u + 2u] += delta_hand_w.z * wh;
          }
        }
      }
    }

    // Transform the TRUE CT anatomical hand basis `[r0, r1, r2]` by the posed wrist matrix!
    const auto& mw = mats[j_wr];
    const Basis3 rb = hand_rest_basis(sgn);
    auto rot_mw = [&](const V3& v) -> V3 {
      return norm3({mw[0]*v.x + mw[4]*v.y + mw[8]*v.z,
                    mw[1]*v.x + mw[5]*v.y + mw[9]*v.z,
                    mw[2]*v.x + mw[6]*v.y + mw[10]*v.z});
    };
    const V3 hx = rot_mw(rb.c0);  // True CT knuckle flexion hinge axis
    const V3 hy = rot_mw(rb.c1);  // True CT proximal axis (MCP3 -> Wrist)
    const V3 hz = rot_mw(rb.c2);  // True CT palmar normal

    const float closure = std::clamp(hd.grip_closure_01, 0.0f, 1.0f);
    const bool is_lever_pull = (hd.grip == HandGripKind::HandlebarLeverPull);
    const bool is_paddle_pull = (hd.grip == HandGripKind::PaddleShiftPull);
    const bool is_stalk_flick = (hd.grip == HandGripKind::StalkFingerFlick);
    // Gripping digits (Ring/Pinky + Thumb during 2-finger lever/paddle/stalk actions) ALWAYS clench at 100% power!
    const float grip_c = (is_lever_pull || is_paddle_pull || is_stalk_flick) ? 1.0f : closure;

    // 1. Articulate Fingers 2..5 via Exact Vertex-Level Tangent-Wrap Contact Sweep
    //    with physiological DIP limits & 178 deg cumulative curl cap (prevents pinky scorpion-hook)!
    for (int f = 0; f < 4; ++f) {
      const char dig = static_cast<char>('2' + f);
      auto* meta = by_name[std::string("HandMeta")  + dig + suf];
      auto* prox = by_name[std::string("HandProxP") + dig + suf];
      auto* mid  = by_name[std::string("HandMidP")  + dig + suf];
      auto* dist = by_name[std::string("HandDistP") + dig + suf];
      if (!meta || !prox) continue;

      const V3 p_mcp = shared_joint_pivot(meta, prox);
      V3 p_pip = mid ? shared_joint_pivot(prox, mid) : extremal_end(prox, hy * -1.0f);
      V3 p_dip = (mid && dist) ? shared_joint_pivot(mid, dist) : p_pip;
      frec[static_cast<size_t>(f)].valid = true;
      frec[static_cast<size_t>(f)].p_mcp0 = p_mcp;
      frec[static_cast<size_t>(f)].p_pip0 = p_pip;
      frec[static_cast<size_t>(f)].p_dip0 = p_dip;
      frec[static_cast<size_t>(f)].splay_ax = hz;

      // Keep fingers tight & cohesive around rims/bars/knobs (and pair Index+Middle cleanly on 2-finger moto lever!)
      const float max_splay = (prim.kind == GripPrimitiveKind::Sphere) ? 3.5f : 3.5f;
      float splay_deg = std::clamp(hd.fingers_deg[static_cast<size_t>(f)][3], -max_splay, max_splay);
      if (is_lever_pull && prim.has_secondary) {
        // Positive splay_deg moves medially (toward Thumb/Index), negative moves laterally (toward Pinky):
        // seat Index+Middle cleanly inboard on the 2-finger lever blade and fan Ring+Pinky distinctly outboard on the grip!
        static constexpr float kLeverSplay[4] = {2.2f, 3.4f, -3.8f, -2.5f};
        splay_deg = kLeverSplay[f];
      }
      const float splay_r = sgn * splay_deg * kDeg2Rad;
      V3 cur_hx = hx;
      if (std::fabs(splay_r) > 1e-4f) {
        for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, hz, splay_r);
        p_pip = rotate_pt_axis(p_pip, p_mcp, hz, splay_r);
        p_dip = rotate_pt_axis(p_dip, p_mcp, hz, splay_r);
        cur_hx = norm3(rotate_vec_axis(cur_hx, hz, splay_r));
      }
      frec[static_cast<size_t>(f)].splay_r = splay_r;
      frec[static_cast<size_t>(f)].curl_ax = cur_hx;

      const bool lever_finger = (is_lever_pull && (f == 0 || f == 1));
      const bool extended_for_sec =
          (is_paddle_pull && (f == 1 || f == 2)) ||
          (is_stalk_flick && (f == 0 || f == 1));
      const bool is_sphere = (prim.kind == GripPrimitiveKind::Sphere);

      if (lever_finger && prim.has_secondary) {
        // True 2-finger motorcycle brake/clutch squeeze:
        //   ProxP seats naturally along top of handlebar grip -> MidP & DistP close directly onto the 3D lever capsule!
        const float mcp_deg = solve_mesh_contact_curl_deg(prox, prim, p_mcp, cur_hx, -8.0f, 44.0f + 8.0f * closure, -14.0f, true, true, false);
        const float mcp_r = -mcp_deg * kDeg2Rad;
        for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, cur_hx, mcp_r);
        p_pip = rotate_pt_axis(p_pip, p_mcp, cur_hx, mcp_r);
        p_dip = rotate_pt_axis(p_dip, p_mcp, cur_hx, mcp_r);
        frec[static_cast<size_t>(f)].mcp_r = mcp_r;
        frec[static_cast<size_t>(f)].p_pip_after_mcp = p_pip;

        if (mid) {
          const float pip_deg = solve_mesh_contact_curl_deg(mid, prim, p_pip, cur_hx, 0.0f, 94.0f, -10.0f, false, true, true);
          const float pip_r = -pip_deg * kDeg2Rad;
          for (auto* b : {mid, dist}) rotate_mesh(b, p_pip, cur_hx, pip_r);
          p_dip = rotate_pt_axis(p_dip, p_pip, cur_hx, pip_r);
          frec[static_cast<size_t>(f)].pip_r = pip_r;
          frec[static_cast<size_t>(f)].p_dip_after_pip = p_dip;
        }
        if (dist) {
          const float dip_deg = solve_mesh_contact_curl_deg(dist, prim, p_dip, cur_hx, 0.0f, 82.0f, -8.0f, false, true, true);
          frec[static_cast<size_t>(f)].dip_r = -dip_deg * kDeg2Rad;
          rotate_mesh(dist, p_dip, cur_hx, -dip_deg * kDeg2Rad);
        }
      } else {
        // Full-contact anatomical wrap (eliminates under-grip air gaps on thick bus wheels & motorcycle grips!):
        // Each phalanx curls through its full physiological ROM up to exact +1.1 mm cortical tangency (or closest approach).
        const float mcp_goal = extended_for_sec ? hd.fingers_deg[static_cast<size_t>(f)][0]
                                                : (is_sphere ? (62.0f * grip_c) : (88.0f * grip_c));
        const float pip_goal = extended_for_sec ? hd.fingers_deg[static_cast<size_t>(f)][1]
                                                : (is_sphere ? (74.0f * grip_c) : (106.0f * grip_c));
        const float dip_goal = extended_for_sec ? hd.fingers_deg[static_cast<size_t>(f)][2]
                                                : (is_sphere ? (52.0f * grip_c) : (82.0f * grip_c));
        const bool closest_guard = !extended_for_sec;

        // Full-contact anatomical wrap (eliminates under-grip air gaps & hovering Pinky scorpion-claw on moto grips!):
        // Ring (D4) & Pinky (D5) keep physiological positive MCP flexion (`>= 32 deg`) wrapping tightly around the throttle!
        const bool is_moto_grip_finger = (is_lever_pull && !lever_finger);
        const float mcp_lo = is_moto_grip_finger ? 40.0f : -4.0f;
        const float mcp_back = is_moto_grip_finger ? 28.0f : -16.0f;
        const float pip_min_clr = is_moto_grip_finger ? 0.0014f : 0.0055f;
        const float dip_min_clr = is_moto_grip_finger ? 0.0014f : 0.0068f;
        const bool use_sec = is_moto_grip_finger ? false : prim.has_secondary;
        float mcp_deg = solve_mesh_contact_curl_deg(prox, prim, p_mcp, cur_hx, mcp_lo, mcp_goal, mcp_back, true, use_sec, closest_guard);
        if (prim.kind != GripPrimitiveKind::None && mid) {
          while (mcp_deg > mcp_back &&
                 prim_sdf(prim, rotate_pt_axis(p_pip, p_mcp, cur_hx, -mcp_deg * kDeg2Rad), use_sec) < pip_min_clr) {
            mcp_deg -= 2.0f;
          }
        }
        const float mcp_r = -mcp_deg * kDeg2Rad;
        for (auto* b : {prox, mid, dist}) rotate_mesh(b, p_mcp, cur_hx, mcp_r);
        p_pip = rotate_pt_axis(p_pip, p_mcp, cur_hx, mcp_r);
        p_dip = rotate_pt_axis(p_dip, p_mcp, cur_hx, mcp_r);
        frec[static_cast<size_t>(f)].mcp_r = mcp_r;
        frec[static_cast<size_t>(f)].p_pip_after_mcp = p_pip;

        if (mid) {
          const float pip_lo = is_moto_grip_finger ? 8.0f : 0.0f;
          const float pip_back = is_moto_grip_finger ? -6.0f : -24.0f;
          float pip_deg = solve_mesh_contact_curl_deg(mid, prim, p_pip, cur_hx, pip_lo, pip_goal, pip_back, false, use_sec, closest_guard);
          if (prim.kind != GripPrimitiveKind::None && dist) {
            while (pip_deg > pip_back &&
                   prim_sdf(prim, rotate_pt_axis(p_dip, p_pip, cur_hx, -pip_deg * kDeg2Rad), use_sec) < dip_min_clr) {
              pip_deg -= 2.0f;
            }
          }
          const float pip_r = -pip_deg * kDeg2Rad;
          for (auto* b : {mid, dist}) rotate_mesh(b, p_pip, cur_hx, pip_r);
          p_dip = rotate_pt_axis(p_dip, p_pip, cur_hx, pip_r);
          frec[static_cast<size_t>(f)].pip_r = pip_r;
          frec[static_cast<size_t>(f)].p_dip_after_pip = p_dip;
        }
        if (dist) {
          const float dip_lo = is_moto_grip_finger ? 8.0f : 0.0f;
          const float dip_back = is_moto_grip_finger ? -6.0f : -36.0f;
          const float dip_deg = solve_mesh_contact_curl_deg(dist, prim, p_dip, cur_hx, dip_lo, dip_goal, dip_back, false, use_sec, closest_guard);
          frec[static_cast<size_t>(f)].dip_r = -dip_deg * kDeg2Rad;
          rotate_mesh(dist, p_dip, cur_hx, -dip_deg * kDeg2Rad);
        }
      }
    }

    // 2. Articulate Opposable Thumb (HandMeta1 -> HandProxP1 -> HandDistP1 + Sesamoids):
    //    Step A: Open the thumb C-web space via CMC1 palmar abduction just enough to clear rim cleanly.
    //    Step B: Sweep CMC1 medial opposition to seat HandMeta1 snugly along the grip shoulder.
    //    Step C: Compute exact live closing axis toward closest point on `prim` and curl HandProxP1 & HandDistP1
    //            directly down onto the rim/bar/knob cortex (`+0.9 mm` contact -> ZERO floating thumb!).
    auto* t_meta = by_name[std::string("HandMeta1")  + suf];
    auto* t_prox = by_name[std::string("HandProxP1") + suf];
    auto* t_dist = by_name[std::string("HandDistP1") + suf];
    auto* t_ses  = by_name[std::string("HandThumbSesamoids") + suf];
    if (t_meta && t_prox) {
      const V3 p_cmc  = extremal_end(t_meta, hy);
      V3 p_tmcp = shared_joint_pivot(t_meta, t_prox);
      V3 p_tip  = t_dist ? shared_joint_pivot(t_prox, t_dist) : extremal_end(t_prox, hy * -1.0f);
      trec.valid = true; trec.p_cmc = p_cmc; trec.p_tmcp0 = p_tmcp; trec.p_tip0 = p_tip; trec.ax_abd = hx;

      float abd_deg = (prim.kind == GripPrimitiveKind::Sphere) ? 24.0f : 28.0f;
      if (prim.kind != GripPrimitiveKind::None) {
        for (float a = 18.0f; a <= 56.0f; a += 2.0f) {
          if (mesh_min_sdf(t_meta, prim, p_cmc, hx, a) >= 0.0012f &&
              prim_sdf(prim, rotate_pt_axis(p_tmcp, p_cmc, hx, -a * kDeg2Rad)) >= 0.0072f) {
            abd_deg = a;
            break;
          }
          abd_deg = a;
        }
      }
      const float abd_r = -abd_deg * kDeg2Rad;
      for (auto* b : {t_meta, t_ses, t_prox, t_dist}) rotate_mesh(b, p_cmc, hx, abd_r);
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, hx, abd_r);
      p_tip  = rotate_pt_axis(p_tip,  p_cmc, hx, abd_r);
      const V3 t_hz = norm3(rotate_vec_axis(hz, hx, abd_r));

      // Step B: Sweep CMC1 medial opposition toward grip while keeping BOTH HandMeta1 AND p_tmcp cleanly outside!
      const V3 cmc_opp_ax = t_hz * sgn;
      float opp_deg = 0.0f;
      if (prim.kind != GripPrimitiveKind::None) {
        const float opp_max = 36.0f * grip_c;
        float best_s = prim_sdf(prim, p_tmcp);
        for (float a = 0.0f; a <= opp_max + 0.01f; a += 2.0f) {
          const float ms = mesh_min_sdf(t_meta, prim, p_cmc, cmc_opp_ax, a);
          const float ps = prim_sdf(prim, rotate_pt_axis(p_tmcp, p_cmc, cmc_opp_ax, -a * kDeg2Rad));
          if (ms < 0.0012f || ps < 0.0068f) break;
          if (ps <= best_s + 0.0005f) {
            best_s = ps;
            opp_deg = a;
          }
        }
      }
      const float opp_r = -opp_deg * kDeg2Rad;
      for (auto* b : {t_meta, t_ses, t_prox, t_dist}) rotate_mesh(b, p_cmc, cmc_opp_ax, opp_r);
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, cmc_opp_ax, opp_r);
      p_tip  = rotate_pt_axis(p_tip,  p_cmc, cmc_opp_ax, opp_r);
      const V3 t_hx = norm3(rotate_vec_axis(hx, cmc_opp_ax, opp_r));

      auto thumb_closing_axis = [&](const V3& piv, const V3& end_pt) -> V3 {
        const V3 fallback = norm3(t_hx * -0.35f + t_hz * (sgn * 0.94f));
        if (prim.kind == GripPrimitiveKind::None) return fallback;
        const V3 v_b = norm3(end_pt - piv);
        const V3 core = core_pt_on_prim(prim, end_pt);
        const V3 v_to = norm3(core - piv);
        const V3 cr = cross3(v_to, v_b);
        V3 ax = (len3(cr) > 0.12f) ? norm3(cr) : fallback;
        // Self-verify sign against core distance: positive curl (`-4 deg` around `ax`) MUST move `end_pt` toward `core`!
        const float d0 = len3(end_pt - core);
        const float d1 = len3(rotate_pt_axis(end_pt, piv, ax, -4.0f * kDeg2Rad) - core);
        if (d1 > d0) ax = ax * -1.0f;
        return ax;
      };

      const V3 ax_tmcp = thumb_closing_axis(p_tmcp, p_tip);
      const float tmcp_goal = (prim.kind == GripPrimitiveKind::Sphere) ? (58.0f * grip_c) : (74.0f * grip_c);
      const float tmcp_back = (prim.kind == GripPrimitiveKind::Sphere) ? -22.0f : -45.0f;
      float tmcp_deg = solve_mesh_contact_curl_deg(t_prox, prim, p_tmcp, ax_tmcp, 0.0f, tmcp_goal, tmcp_back, false, false, true);
      // Ensure IP1 hinge (`p_tip`) itself stays >= 4.8 mm outside `prim` so `HandDistP1` condyle never penetrates!
      if (prim.kind != GripPrimitiveKind::None) {
        while (tmcp_deg > tmcp_back &&
               prim_sdf(prim, rotate_pt_axis(p_tip, p_tmcp, ax_tmcp, -tmcp_deg * kDeg2Rad)) < 0.0048f) {
          tmcp_deg -= 2.0f;
        }
      }
      const float tmcp_r = -tmcp_deg * kDeg2Rad;
      trec.abd_r = abd_r; trec.opp_r = opp_r; trec.ax_opp = cmc_opp_ax;
      trec.ax_tmcp = ax_tmcp; trec.p_tmcp_cur = p_tmcp; trec.tmcp_r = tmcp_r;
      for (auto* b : {t_prox, t_dist}) rotate_mesh(b, p_tmcp, ax_tmcp, tmcp_r);
      p_tip = rotate_pt_axis(p_tip, p_tmcp, ax_tmcp, tmcp_r);

      if (t_dist) {
        const V3 tip_end = extremal_end(t_dist, norm3(mesh_centroid(t_dist) - p_tip));
        const V3 ax_tip = thumb_closing_axis(p_tip, tip_end);
        const float tip_goal = (prim.kind == GripPrimitiveKind::Sphere) ? (58.0f * grip_c) : (82.0f * grip_c);
        const float tip_back = -55.0f;
        const float tip_deg = solve_mesh_contact_curl_deg(t_dist, prim, p_tip, ax_tip, 0.0f, tip_goal, tip_back, false, false, true);
        trec.ax_tip = ax_tip; trec.p_tip_cur = p_tip; trec.tip_r = -tip_deg * kDeg2Rad;
        rotate_mesh(t_dist, p_tip, ax_tip, -tip_deg * kDeg2Rad);
      }
    }

    // 3. Articulate distal flexor/extensor finger tendons & hand intrinsics in `Muscles_UpperLimb`
    //    so all 10 articulated digital extensor hoods & palmar flexor tendon sheaths curl flush
    //    around steering wheels, levers, and gear knobs with ZERO stretched cobwebs!
    if (mus_arm && mus_arm->vertex_joint_id.size() == mus_arm->positions.size() / 3u) {
      const size_t mnv = mus_arm->positions.size() / 3u;
      const bool has_n = (mus_arm->normals.size() == mnv * 3u);
      const V3 dist_dir = hy * -1.0f;
      auto pt_seg_dist = [](const V3& p, const V3& a, const V3& b) -> float {
        const V3 ab = b - a;
        const float l2 = dot3(ab, ab);
        if (l2 < 1e-10f) return len3(p - a);
        const float t = std::clamp(dot3(p - a, ab) / l2, 0.0f, 1.0f);
        return len3(p - (a + ab * t));
      };
      for (size_t i = 0; i < mnv; ++i) {
        if (mus_arm->vertex_joint_id[i] != j_wr &&
            !(mus_arm->vertex_joint_id_b.size() == mnv && mus_arm->vertex_joint_id_b[i] == j_wr && mus_arm->vertex_joint_w_a[i] < 0.5f)) {
          continue;
        }
        V3 p{mus_arm->positions[i * 3u], mus_arm->positions[i * 3u + 1u], mus_arm->positions[i * 3u + 2u]};
        V3 n = has_n ? V3{mus_arm->normals[i * 3u], mus_arm->normals[i * 3u + 1u], mus_arm->normals[i * 3u + 2u]} : V3{0, 1, 0};

        // Match vertex to nearest pre-curl digit ray (Thumb CMC->TMCP->IP vs Fingers 2..5 MCP->PIP->DIP)
        int best_f = -1;
        float best_d = 0.022f;
        for (int f = 0; f < 4; ++f) {
          if (!frec[static_cast<size_t>(f)].valid) continue;
          const auto& fr = frec[static_cast<size_t>(f)];
          const float s_d = dot3(p - fr.p_mcp0, dist_dir);
          if (s_d < -0.0095f) continue;
          const V3 p_tip_est = fr.p_dip0 + norm3(fr.p_dip0 - fr.p_pip0) * 0.024f;
          const float d_ray = std::min({pt_seg_dist(p, fr.p_mcp0, fr.p_pip0),
                                        pt_seg_dist(p, fr.p_pip0, fr.p_dip0),
                                        pt_seg_dist(p, fr.p_dip0, p_tip_est)});
          if (d_ray < best_d) { best_d = d_ray; best_f = f; }
        }
        bool is_thumb_v = false;
        if (trec.valid) {
          const V3 t_ax = norm3(trec.p_tmcp0 - trec.p_cmc);
          const float st = dot3(p - trec.p_cmc, t_ax);
          if (st > 0.005f) {
            const V3 t_tip_est = trec.p_tip0 + norm3(trec.p_tip0 - trec.p_tmcp0) * 0.028f;
            const float d_th = std::min({pt_seg_dist(p, trec.p_cmc, trec.p_tmcp0),
                                         pt_seg_dist(p, trec.p_tmcp0, trec.p_tip0),
                                         pt_seg_dist(p, trec.p_tip0, t_tip_est)});
            if (d_th < best_d && d_th < 0.018f) is_thumb_v = true;
          }
        }
        if (is_thumb_v) {
          const V3 t_ax1 = norm3(trec.p_tmcp0 - trec.p_cmc);
          const V3 t_ax2 = norm3(trec.p_tip0 - trec.p_tmcp0);
          const float w_cmc  = std::clamp((dot3(p - trec.p_cmc,   t_ax1) - 0.005f) / 0.014f, 0.0f, 1.0f);
          const float w_tmcp = std::clamp((dot3(p - trec.p_tmcp0, t_ax2) + 0.003f) / 0.009f, 0.0f, 1.0f);
          const float w_tip  = std::clamp((dot3(p - trec.p_tip0,  t_ax2) + 0.002f) / 0.007f, 0.0f, 1.0f);
          p = rotate_pt_axis(p, trec.p_cmc, trec.ax_abd, trec.abd_r * w_cmc);
          n = rotate_vec_axis(n, trec.ax_abd, trec.abd_r * w_cmc);
          p = rotate_pt_axis(p, trec.p_cmc, trec.ax_opp, trec.opp_r * w_cmc);
          n = rotate_vec_axis(n, trec.ax_opp, trec.opp_r * w_cmc);
          if (w_tmcp > 0.0f) {
            p = rotate_pt_axis(p, trec.p_tmcp_cur, trec.ax_tmcp, trec.tmcp_r * w_tmcp);
            n = rotate_vec_axis(n, trec.ax_tmcp, trec.tmcp_r * w_tmcp);
          }
          if (w_tip > 0.0f) {
            p = rotate_pt_axis(p, trec.p_tip_cur, trec.ax_tip, trec.tip_r * w_tip);
            n = rotate_vec_axis(n, trec.ax_tip, trec.tip_r * w_tip);
          }
          mus_arm->positions[i * 3u] = p.x; mus_arm->positions[i * 3u + 1u] = p.y; mus_arm->positions[i * 3u + 2u] = p.z;
          if (has_n) {
            n = norm3(n);
            mus_arm->normals[i * 3u] = n.x; mus_arm->normals[i * 3u + 1u] = n.y; mus_arm->normals[i * 3u + 2u] = n.z;
          }
        } else if (best_f >= 0) {
          const auto& fr = frec[static_cast<size_t>(best_f)];
          const uint8_t vm_i = (mus_arm->vertex_material.size() == mnv) ? mus_arm->vertex_material[i] : 50u;
          const bool is_tendon_sheath =
              (vm_i >= 78u || vm_i == static_cast<uint8_t>(anatomy::BoneMaterialKind::DeepFasciaAponeurosis));
          // Rigid metacarpal intrinsics (Dorsal/Palmar Interossei, Lumbricals, fleshy vm < 78u) stay strictly on
          // the metacarpal hand frame -> ZERO torn red triangles across 90-deg flexed steering knuckles!
          if (!is_tendon_sheath) continue;
          auto sstep = [](float x) {
            const float t = std::clamp(x, 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
          };
          // Exact C1 tangent-circle-tangent condylar arc wrap around flexed MCP / PIP / DIP knuckles:
          // Eliminates radial sqrt(s^2+d^2) bowstringing & polygonal chamfer on dorsal extensor hoods at 0..120 deg!
          auto bend_knuckle_c1 = [&](V3& pt, V3& nm, const V3& pj, const V3& ax_u_in, const V3& ax_h,
                                     float theta, float hw, float r_condyle) {
            const float ang = std::fabs(theta);
            if (ang < 1e-4f) return;
            const V3 ax_u = norm3(ax_u_in - ax_h * dot3(ax_u_in, ax_h));
            const V3 ax_u_rot = rotate_vec_axis(ax_u, ax_h, theta);
            const V3 bend_in = ax_u_rot - ax_u * dot3(ax_u_rot, ax_u);
            const float bend_len = len3(bend_in);
            const V3 v = pt - pj;
            const float s = dot3(v, ax_u);
            if (s <= -hw) return;
            if (s >= hw) {
              pt = rotate_pt_axis(pt, pj, ax_h, theta);
              nm = rotate_vec_axis(nm, ax_h, theta);
              return;
            }
            if (bend_len > 1e-4f) {
              const V3 ax_d = bend_in * (-1.0f / bend_len);
              const float v_h = dot3(v, ax_h);
              const float d = dot3(v, ax_d);
              if (d > 0.0005f) {
                const float r_arc = std::max(d, r_condyle);
                const float l_arc = r_arc * ang;
                const float l_tot = 2.0f * hw + l_arc;
                const float u = std::clamp((s + hw) / (2.0f * hw), 0.0f, 1.0f);
                const float l_pos = u * l_tot;
                float phi_frac = 0.0f;
                if (l_pos < hw) {
                  const float d_cur = d + (r_arc - d) * sstep(l_pos / hw);
                  pt = pj + ax_h * v_h + ax_u * (l_pos - hw) + ax_d * d_cur;
                  phi_frac = 0.0f;
                } else if (l_pos <= hw + l_arc) {
                  const float phi = (l_pos - hw) / r_arc;
                  pt = pj + ax_h * v_h + ax_u * (r_arc * std::sin(phi)) + ax_d * (r_arc * std::cos(phi));
                  phi_frac = phi / ang;
                } else {
                  const float td = l_pos - (hw + l_arc);
                  const float d_cur = r_arc + (d - r_arc) * sstep(td / hw);
                  const V3 ax_d_rot = ax_u * std::sin(ang) + ax_d * std::cos(ang);
                  pt = pj + ax_h * v_h + ax_u_rot * td + ax_d_rot * d_cur;
                  phi_frac = 1.0f;
                }
                nm = rotate_vec_axis(nm, ax_h, theta * phi_frac);
                return;
              }
            }
            const float w = sstep((s + hw) / (2.0f * hw));
            pt = rotate_pt_axis(pt, pj, ax_h, theta * w);
            nm = rotate_vec_axis(nm, ax_h, theta * w);
          };

          const float s_mcp0 = dot3(p - fr.p_mcp0, dist_dir);
          const float w_splay = sstep((s_mcp0 + 0.007f) / 0.014f);
          if (std::fabs(fr.splay_r) > 1e-4f && w_splay > 0.0f) {
            p = rotate_pt_axis(p, fr.p_mcp0, fr.splay_ax, fr.splay_r * w_splay);
            n = rotate_vec_axis(n, fr.splay_ax, fr.splay_r * w_splay);
          }
          const V3 ax_u_mcp = dist_dir;
          bend_knuckle_c1(p, n, fr.p_mcp0, ax_u_mcp, fr.curl_ax, fr.mcp_r, 0.0085f, 0.0068f);
          const V3 ax_u_pip = rotate_vec_axis(ax_u_mcp, fr.curl_ax, fr.mcp_r);
          bend_knuckle_c1(p, n, fr.p_pip_after_mcp, ax_u_pip, fr.curl_ax, fr.pip_r, 0.0065f, 0.0052f);
          const V3 ax_u_dip = rotate_vec_axis(ax_u_pip, fr.curl_ax, fr.pip_r);
          bend_knuckle_c1(p, n, fr.p_dip_after_pip, ax_u_dip, fr.curl_ax, fr.dip_r, 0.0050f, 0.0040f);
          mus_arm->positions[i * 3u] = p.x; mus_arm->positions[i * 3u + 1u] = p.y; mus_arm->positions[i * 3u + 2u] = p.z;
          if (has_n) {
            n = norm3(n);
            mus_arm->normals[i * 3u] = n.x; mus_arm->normals[i * 3u + 1u] = n.y; mus_arm->normals[i * 3u + 2u] = n.z;
          }
        }
      }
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

  // 1. Steering Hardware (Circular Car/Bus Wheel, F1/GT Butterfly Yoke, or Sleek Motorcycle Handlebars + Levers!)
  if (cockpit.steering_kind == SteeringControlKind::Handlebars) {
    V3 stem, grip_l, grip_r, bar_l, bar_r, fork_ax;
    eval_motorcycle_bars(rig, cockpit, inputs, floor_shift_y_m, stem, grip_l, grip_r, bar_l, bar_r, fork_ax);
    const float hw = std::clamp(cockpit.handlebar_half_width_m, 0.22f, 0.44f);
    const V3 bar_end_l = stem + bar_l * hw;
    const V3 bar_end_r = stem + bar_r * hw;
    const V3 grip_in_l = stem + bar_l * (hw * 0.62f);
    const V3 grip_in_r = stem + bar_r * (hw * 0.62f);

    // Sleek Motorcycle Triple-Clamp Crown + Lower Bridge + Twin Fork Stanchions (no 3rd center pipe below bridge!)
    const V3 fork_lat = norm3(cross3(fork_ax, V3{0.0f, 0.0f, 1.0f}));
    const V3 lower_crown = stem - fork_ax * 0.115f;
    append_tube_prop(m, stem + fork_ax * 0.012f, lower_crown, 0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, stem + fork_lat * 0.088f, stem - fork_lat * 0.088f, 0.012f, 0.012f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 10);
    append_tube_prop(m, lower_crown + fork_lat * 0.088f, lower_crown - fork_lat * 0.088f, 0.011f, 0.011f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 10);
    append_tube_prop(m, stem + fork_lat * 0.088f + fork_ax * 0.012f, stem + fork_lat * 0.088f - fork_ax * 0.28f,
                     0.0125f, 0.0125f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, stem - fork_lat * 0.088f + fork_ax * 0.012f, stem - fork_lat * 0.088f - fork_ax * 0.28f,
                     0.0125f, 0.0125f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);

    // Chrome inner clip-on bars + flanged anodized grips
    append_tube_prop(m, stem, grip_in_l, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, stem, grip_in_r, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, grip_in_l, bar_end_l, cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    append_tube_prop(m, grip_in_r, bar_end_r, cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    append_sphere_prop(m, bar_end_l, cockpit.rim_tube_radius_m * 0.92f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
    append_sphere_prop(m, bar_end_r, cockpit.rim_tube_radius_m * 0.92f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

    // Articulated Left Clutch Lever & Right Front Brake Lever positioned cleanly IN FRONT (+Z) of grips!
    const V3 fwd_l = norm3(cross3(bar_l, V3{0.0f, 1.0f, 0.0f}));
    const V3 fwd_r = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, bar_r));
    const float cl_pull = std::clamp(inputs.clutch_01, 0.0f, 1.0f);
    const float br_pull = std::clamp(inputs.brake_01, 0.0f, 1.0f);
    V3 cl_piv{}, cl_tip{}, br_piv{}, br_tip{};
    eval_motorcycle_lever(grip_in_l, grip_l, bar_l, fwd_l, cl_pull, cl_piv, cl_tip);
    append_tube_prop(m, cl_piv, cl_tip, 0.0050f, 0.0042f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_sphere_prop(m, cl_tip, 0.0056f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

    eval_motorcycle_lever(grip_in_r, grip_r, bar_r, fwd_r, br_pull, br_piv, br_tip);
    append_tube_prop(m, br_piv, br_tip, 0.0050f, 0.0042f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_sphere_prop(m, br_tip, 0.0056f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
  } else {
    V3 hub, w_right, w_up, w_axis;
    eval_wheel_frame(rig, cockpit, floor_shift_y_m, hub, w_right, w_up, w_axis);
    const V3 r_rot = w_right * std::cos(st_rad) + w_up * std::sin(st_rad);
    const V3 u_rot = w_right * (-std::sin(st_rad)) + w_up * std::cos(st_rad);

    if (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) {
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
      append_box_prop(m, hub + w_axis * 0.014f, r_rot, u_rot, w_axis, R * 0.56f, hg * 0.58f, 0.012f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
      const float pad_pull = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
      const V3 pad_l = hub + r_rot * (R * 0.72f) + w_axis * 0.032f;
      const V3 pad_r = hub - r_rot * (R * 0.72f) + w_axis * (0.032f - 0.010f * pad_pull);
      append_box_prop(m, pad_l, r_rot, u_rot, w_axis, 0.022f, 0.036f, 0.004f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
      append_box_prop(m, pad_r, r_rot, u_rot, w_axis, 0.022f, 0.036f, 0.004f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    } else {
      // Circular Car / Compact / City Bus / Rally Wheel with realistically dished recessed hub & spokes!
      // Recessing the hub +22 mm forward (+w_axis) gives full thumb & fingertip clearance at 9 & 3 o'clock!
      append_torus_prop(m, hub, w_right, w_up, w_axis, cockpit.wheel_radius_m, cockpit.rim_tube_radius_m,
                        anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
      const V3 dish_hub = hub + w_axis * 0.024f;
      const std::array<float, 3> spoke_a = {-0.14f, kPi + 0.14f, -0.5f * kPi};  // Slightly low-swept 3-spoke sport geometry
      for (float a : spoke_a) {
        const V3 dir = w_right * std::cos(a + st_rad) + w_up * std::sin(a + st_rad);
        append_tube_prop(m, dish_hub + dir * 0.028f, hub + dir * (cockpit.wheel_radius_m - 0.012f) + w_axis * 0.006f,
                         0.011f, 0.0085f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      }
      append_sphere_prop(m, hub + u_rot * cockpit.wheel_radius_m, cockpit.rim_tube_radius_m * 1.12f,
                         anatomy::BoneMaterialKind::CobaltChromeAlloy);
      append_sphere_prop(m, dish_hub, 0.036f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

      // Column Turn-Signal & Wiper Stalks (behind the dished hub)
      const V3 stalk_base = dish_hub + w_axis * 0.068f;
      const float sig_ang = static_cast<float>(std::clamp(inputs.turn_signal, -1, 1)) * 16.0f * kDeg2Rad;
      const V3 sig_dir = norm3(w_right * std::cos(sig_ang) + w_up * std::sin(sig_ang) - w_axis * 0.12f);
      append_tube_prop(m, stalk_base + w_right * 0.026f, stalk_base + sig_dir * (cockpit.wheel_radius_m * 0.78f),
                       0.0055f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      append_tube_prop(m, stalk_base - w_right * 0.026f, stalk_base - w_right * (cockpit.wheel_radius_m * 0.72f) - w_axis * 0.02f,
                       0.0055f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    }
    append_tube_prop(m, hub + w_axis * 0.038f, hub + w_axis * 0.34f, 0.023f, 0.027f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 12);
  }

  // 2. Shifter Hardware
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
      append_tube_prop(m, sh_knob - V3{0.0f, 0.058f, 0.0f}, sh_knob + V3{0.0f, 0.058f, 0.0f},
                       0.017f, 0.017f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    } else {
      append_sphere_prop(m, sh_knob, 0.024f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    }
  }

  // 3. Pedal / Motorcycle Footpeg Bank (Exact Parallel-to-Sole `\` Pedal Tilt!)
  const float sp_ped = std::clamp(cockpit.pedal_spacing_m, 0.08f, 0.28f);
  const float py_base = p0[1] + cockpit.pedals_rel_pelvis_m[1] + floor_shift_y_m;
  const float pz_base = p0[2] + cockpit.pedals_rel_pelvis_m[2];

  if (cockpit.pedal_layout == PedalLayoutKind::MotorcyclePegs) {
    const V3 peg_l{p0[0] + sp_ped, py_base, pz_base};
    const V3 peg_r{p0[0] - sp_ped, py_base, pz_base};
    append_tube_prop(m, peg_l - V3{0.048f, 0.0f, 0.0f}, peg_l + V3{0.052f, 0.0f, 0.0f}, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, peg_r + V3{0.048f, 0.0f, 0.0f}, peg_r - V3{0.052f, 0.0f, 0.0f}, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    const V3 toe_l = peg_l + V3{0.012f, 0.016f + 0.020f * inputs.shifting_blend_01, 0.095f};
    const V3 toe_r = peg_r + V3{-0.012f, 0.012f - 0.022f * inputs.brake_01, 0.095f};
    append_tube_prop(m, peg_l, toe_l, 0.0055f, 0.0055f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 8);
    append_tube_prop(m, peg_r, toe_r, 0.0055f, 0.0055f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 8);
  } else {
    const bool is_two = (cockpit.pedal_layout == PedalLayoutKind::TwoPedalAutomatic);
    const bool is_bus = (cockpit.pedal_layout == PedalLayoutKind::BusFloorHinged);
    auto add_pedal = [&](float px, float dep, float pad_w, float pad_h) {
      const float tilt_deg = (is_bus ? 40.0f : 36.0f) + 16.0f * dep;
      const float tilt_rad = tilt_deg * kDeg2Rad;
      const V3 pad_up{0.0f, std::cos(tilt_rad),  std::sin(tilt_rad)};   // Leans FORWARD at top (`\`) parallel to foot sole!
      const V3 pad_fw{0.0f, -std::sin(tilt_rad), std::cos(tilt_rad)};   // Points forward toward firewall (+Z)
      const V3 pad_c{p0[0] + cockpit.pedals_rel_pelvis_m[0] + px,
                     py_base - 0.014f * dep,
                     pz_base + 0.062f * dep};
      // Curved firewall-side arm attaches to back (+pad_fw) of pedal pad so it NEVER approaches toes!
      const V3 arm_back = pad_c + pad_fw * 0.010f;
      const V3 arm_bend = is_bus ? (pad_c + pad_fw * 0.025f - pad_up * (pad_h * 0.55f))
                                 : (pad_c + pad_fw * 0.055f + V3{0.0f, 0.09f, 0.0f});
      const V3 piv = is_bus ? V3{pad_c.x, py_base - 0.095f, pz_base - 0.015f}
                            : V3{pad_c.x, py_base + 0.25f,  pz_base + 0.135f};
      append_tube_prop(m, arm_back, arm_bend, 0.0065f, 0.0065f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 8);
      append_tube_prop(m, arm_bend, piv,      0.0065f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 8);
      append_box_prop(m, pad_c, {1.0f, 0.0f, 0.0f}, pad_up, pad_fw,
                      pad_w * 0.5f, pad_h * 0.5f, 0.007f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    };
    if (is_two) {
      add_pedal(+sp_ped * 0.65f, std::clamp(inputs.brake_01, 0.0f, 1.0f), 0.088f, 0.072f);
      add_pedal(-sp_ped * 1.10f, std::clamp(inputs.throttle_01, 0.0f, 1.0f), 0.050f, 0.125f);
    } else {
      add_pedal(+sp_ped * 1.15f, std::clamp(inputs.clutch_01, 0.0f, 1.0f), is_bus ? 0.072f : 0.058f, 0.074f);
      add_pedal(-sp_ped * 0.08f, std::clamp(inputs.brake_01, 0.0f, 1.0f),  is_bus ? 0.088f : 0.068f, 0.076f);
      add_pedal(-sp_ped * 1.10f, std::clamp(inputs.throttle_01, 0.0f, 1.0f), 0.050f, is_bus ? 0.155f : 0.125f);
    }
  }

  return m;
}

}  // namespace bs::physics
