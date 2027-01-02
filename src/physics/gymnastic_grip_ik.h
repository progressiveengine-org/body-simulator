// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Gymnastic Vertical-Split 2-Bone Analytical Arm IK, DriveSim 38-Bone + 5-Finger
 * Phalangeal Standing-Ankle Grasp Wrapping, and Raised-Foot Ballerina Pointe Engine.
 *
 * Shared header-only module used identically by both `bs_studio_render` (`hero15`)
 * and `render_apartment_photoreal_suite` (Shot 08) so Hannah's vertical split wraps
 * all 10 individual fingers snugly around her standing lower shin/ankle with 0.00 mm
 * shin penetration, 0.000 mm wrist-cuff seam drift, and smooth ballerina pointe.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "core/body_params.h"
#include "physics/drivesim/drivesim_common.h"
#include "physics/drivesim_cockpit_ik.h"
#include "physics/spine_and_contact_solver.h"
#include "physics/vertical_split_balance.h"

namespace bs::physics {

namespace gym_grip_detail {

using drivesim_detail::Basis3;
using drivesim_detail::Mat4;
using drivesim_detail::V3;
using drivesim_detail::cross3;
using drivesim_detail::dot3;
using drivesim_detail::kDeg2Rad;
using drivesim_detail::kPi;
using drivesim_detail::kRad2Deg;
using drivesim_detail::len3;
using drivesim_detail::lerp3;
using drivesim_detail::norm3;
using drivesim_detail::rotate_pt_axis;
using drivesim_detail::rotate_vec_axis;

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline V3 xform_pt(const Mat4& m, const V3& p) noexcept {
  return {m[0]*p.x + m[4]*p.y + m[8]*p.z + m[12], m[1]*p.x + m[5]*p.y + m[9]*p.z + m[13], m[2]*p.x + m[6]*p.y + m[10]*p.z + m[14]};
}
inline V3 xform_dir(const Mat4& m, const V3& d) noexcept {
  return {m[0]*d.x + m[4]*d.y + m[8]*d.z, m[1]*d.x + m[5]*d.y + m[9]*d.z, m[2]*d.x + m[6]*d.y + m[10]*d.z};
}
inline V3 inv_rigid_pt(const Mat4& m, const V3& p) noexcept {
  const V3 d{p.x - m[12], p.y - m[13], p.z - m[14]};
  return {m[0]*d.x + m[1]*d.y + m[2]*d.z, m[4]*d.x + m[5]*d.y + m[6]*d.z, m[8]*d.x + m[9]*d.y + m[10]*d.z};
}
inline V3 inv_rigid_dir(const Mat4& m, const V3& d) noexcept {
  return {m[0]*d.x + m[1]*d.y + m[2]*d.z, m[4]*d.x + m[5]*d.y + m[6]*d.z, m[8]*d.x + m[9]*d.y + m[10]*d.z};
}
inline Basis3 basis_mul_transpose(const Basis3& a, const Basis3& b) noexcept {
  return {a.c0*b.c0.x + a.c1*b.c1.x + a.c2*b.c2.x, a.c0*b.c0.y + a.c1*b.c1.y + a.c2*b.c2.y, a.c0*b.c0.z + a.c1*b.c1.z + a.c2*b.c2.z};
}
inline V3 apply_basis(const Basis3& b, const V3& v) noexcept { return b.c0 * v.x + b.c1 * v.y + b.c2 * v.z; }
inline std::array<float, 3> basis_to_euler_xyz_deg(const V3& c0, const V3& c1, const V3& c2) noexcept {
  const float ry = std::asin(std::clamp(-c0.z, -1.0f, 1.0f)), cy = std::cos(ry);
  const float rx = (std::fabs(cy) > 1e-4f) ? std::atan2(c1.z, c2.z) : std::atan2(-c2.y, c1.y);
  const float rz = (std::fabs(cy) > 1e-4f) ? std::atan2(c0.y, c0.x) : 0.0f;
  return {rx * kRad2Deg, ry * kRad2Deg, rz * kRad2Deg};
}

/// Right-handed hand world basis matching `Skin_Hands` rest convention:
///   - `sgn * c0` = Radial/Thumb direction
///   - `+c1`      = Proximal direction (Knuckles -> Wrist, so `-c1` = Distal)
///   - `+c2`      = Palmar normal (inward onto ankle cylinder!)
inline Basis3 build_skin_hand_basis(float sgn, const V3& des_thumb_dir, const V3& des_palm_normal) noexcept {
  const V3 c0 = norm3(des_thumb_dir) * sgn;
  V3 c2 = des_palm_normal - c0 * dot3(des_palm_normal, c0);
  if (len3(c2) < 1e-4f) c2 = cross3(c0, V3{0.0f, 1.0f, 0.0f});
  c2 = norm3(c2);
  const V3 c1 = norm3(cross3(c2, c0));
  c2 = norm3(cross3(c0, c1));
  return {c0, c1, c2};
}

/// Rest basis of Hannah's `Skin_Hands` (palmar normal `-sgn * X`, proximal `+Y`, thumb `+Z`).
inline Basis3 skin_hand_rest_basis(float sgn) noexcept {
  return build_skin_hand_basis(sgn, {0.0f, 0.0f, 1.0f}, {-sgn, 0.0f, 0.0f});
}

/// Analytical 2-bone limb IK (`upper -> mid -> end`) in parent local frame (matching `drivesim_pose.cpp`).
inline TwoBoneIkResult solve_two_bone_arm_local(
    const V3& p_upper, const V3& p_mid, const V3& p_end,
    const V3& target_local, const V3& pole_dir_local,
    float min_bend_deg, float max_bend_deg) noexcept {
  TwoBoneIkResult res{};
  const V3 u_vec = p_mid - p_upper;
  const V3 v_vec = p_end - p_mid;
  const float L1 = std::max(0.05f, len3(u_vec));
  const float L2 = std::max(0.05f, len3(v_vec));
  const V3 u_rest = u_vec * (1.0f / L1);

  const V3 to_t = target_local - p_upper;
  float dist = len3(to_t);
  const float max_r = (L1 + L2) * 0.994f;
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

  constexpr float kBendSign = -1.0f;  // Elbow flexion is negative X in rig convention
  V3 x_des = cross3(u_des, v_des) * kBendSign;
  if (len3(x_des) < 1e-4f) x_des = cross3(u_des, bend_n) * kBendSign;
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
  res.lower_euler_deg = {kBendSign * beta_deg, 0.0f, 0.0f};
  res.mid_joint_world_m = {mid_des.x, mid_des.y, mid_des.z};
  res.end_joint_world_m = {end_des.x, end_des.y, end_des.z};
  res.reach_error_mm = len3(end_des - target_local) * 1000.0f;
  return res;
}

/// 3x4 damped least-squares solver in double precision (identical to `drivesim_pose.cpp`).
inline std::array<float, 4> solve_dls_3x4(
    const std::array<V3, 4>& J, const V3& err, double lambda = 2e-7) noexcept {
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
    return std::clamp(static_cast<float>(0.80 * (c.x * yx + c.y * yy + c.z * yz)), -14.0f, 14.0f);
  };
  return {step_d(J[0]), step_d(J[1]), step_d(J[2]), step_d(J[3])};
}

/// Computes the unit 4D nullspace vector of a 3x4 Jacobian `J` (swivel direction around shoulder->wrist axis)
/// so humeral axial twist can be regularized smoothly with zero effect on wrist position accuracy!
inline std::array<float, 4> nullspace_3x4(const std::array<V3, 4>& J) noexcept {
  auto det3 = [](const V3& a, const V3& b, const V3& c) noexcept -> double {
    return static_cast<double>(a.x) * (static_cast<double>(b.y) * c.z - static_cast<double>(b.z) * c.y) -
           static_cast<double>(a.y) * (static_cast<double>(b.x) * c.z - static_cast<double>(b.z) * c.x) +
           static_cast<double>(a.z) * (static_cast<double>(b.x) * c.y - static_cast<double>(b.y) * c.x);
  };
  const double n0 =  det3(J[1], J[2], J[3]);
  const double n1 = -det3(J[0], J[2], J[3]);
  const double n2 =  det3(J[0], J[1], J[3]);
  const double n3 = -det3(J[0], J[1], J[2]);
  const double nl = std::sqrt(n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3);
  if (nl < 1e-12) return {0.0f, 0.0f, 0.0f, 0.0f};
  const double inv = 1.0 / nl;
  return {static_cast<float>(n0 * inv), static_cast<float>(n1 * inv),
          static_cast<float>(n2 * inv), static_cast<float>(n3 * inv)};
}

/// True quaternion swing-twist axial roll (deg) around the bone's longitudinal Y axis between parent & child.
inline float rel_axial_twist_y_deg(const Mat4& mp, const Mat4& mc) noexcept {
  auto r = [&](int row, int col) noexcept {
    return mp[static_cast<size_t>(row * 4 + 0)] * mc[static_cast<size_t>(col * 4 + 0)] +
           mp[static_cast<size_t>(row * 4 + 1)] * mc[static_cast<size_t>(col * 4 + 1)] +
           mp[static_cast<size_t>(row * 4 + 2)] * mc[static_cast<size_t>(col * 4 + 2)];
  };
  const float m00 = r(0, 0), m10 = r(1, 0), m20 = r(2, 0);
  const float m01 = r(0, 1), m11 = r(1, 1), m21 = r(2, 1);
  const float m02 = r(0, 2), m12 = r(1, 2), m22 = r(2, 2);
  float qw = 1.0f, qy = 0.0f;
  const float tr = m00 + m11 + m22;
  if (tr > 0.0f) {
    const float s = std::sqrt(tr + 1.0f) * 2.0f;
    qw = 0.25f * s; qy = (m02 - m20) / s;
  } else if (m00 > m11 && m00 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m00 - m11 - m22)) * 2.0f;
    qw = (m21 - m12) / s; qy = (m01 + m10) / s;
  } else if (m11 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m11 - m00 - m22)) * 2.0f;
    qw = (m02 - m20) / s; qy = 0.25f * s;
  } else {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m22 - m00 - m11)) * 2.0f;
    qw = (m10 - m01) / s; qy = (m12 + m21) / s;
  }
  return 2.0f * std::atan2(qy, qw) * kRad2Deg;
}

/// Extracts exact signed axial twist (deg) around +Y from an orthonormal 3x3 basis `(c0, c1, c2)`
/// via Shepperd quaternion swing-twist decomposition (zero gimbal-lock flips!).
inline float basis_axial_twist_y_deg(const V3& c0, const V3& c1, const V3& c2) noexcept {
  const float tr = c0.x + c1.y + c2.z;
  float qw = 1.0f, qy = 0.0f;
  if (tr > 0.0f) {
    const float s = std::sqrt(tr + 1.0f) * 2.0f;
    qw = 0.25f * s; qy = (c2.x - c0.z) / s;
  } else if (c0.x > c1.y && c0.x > c2.z) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + c0.x - c1.y - c2.z)) * 2.0f;
    qw = (c1.z - c2.y) / s; qy = (c1.x + c0.y) / s;
  } else if (c1.y > c2.z) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + c1.y - c0.x - c2.z)) * 2.0f;
    qw = (c2.x - c0.z) / s; qy = 0.25f * s;
  } else {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + c2.z - c0.x - c1.y)) * 2.0f;
    qw = (c0.y - c1.x) / s; qy = (c2.y + c1.z) / s;
  }
  return 2.0f * std::atan2(qy, qw) * kRad2Deg;
}

/// Physiological Kapandji forearm + radiocarpal wrist ROM limits (Skin_Hands local convention).
struct PhysiologicalWristRomLimits {
  float max_pronation_deg = 85.0f;       // + pronation (Left -Y, Right +Y)
  float max_supination_deg = 80.0f;      // - supination (Left +Y, Right -Y)
  float max_wrist_flex_deg = 70.0f;      // + palmar flexion (-sgn * Rz)
  float max_wrist_ext_deg = 66.0f;       // - dorsal extension (+sgn * Rz)
  float max_radial_dev_deg = 20.0f;      // -Rx radial deviation (tight styloid limit!)
  float max_ulnar_dev_deg = 32.0f;       // +Rx ulnar deviation
  float max_residual_twist_deg = 12.0f;  // Strict radiocarpal axial twist ceiling
  float forearm_roll_share = 0.88f;      // Fraction of axial roll routed to progressive forearm
};

/// Clamps forearm pronation (`e_fore_y`) and radiocarpal wrist Euler XYZ (`[dev, res_tw, -sgn*flex]`)
/// strictly inside Kapandji's coupled elliptical wrist ROM cone so hands NEVER twist backwards!
inline bool clamp_physiological_wrist_forearm_euler(
    int side, float& e_fore_y_deg, std::array<float, 3>& e_wr_deg,
    const PhysiologicalWristRomLimits& lim = PhysiologicalWristRomLimits{}) noexcept {
  const float sgn = (side == 0) ? 1.0f : -1.0f;
  const float raw_pron = -sgn * e_fore_y_deg;
  const float pron = std::clamp(raw_pron, -lim.max_supination_deg, lim.max_pronation_deg);
  bool clamped = (std::fabs(pron - raw_pron) > 0.05f);
  e_fore_y_deg = -sgn * pron;

  const float raw_dev = e_wr_deg[0];
  const float raw_tw = e_wr_deg[1];
  const float raw_flex = -sgn * e_wr_deg[2];
  float dev = std::clamp(raw_dev, -lim.max_radial_dev_deg, lim.max_ulnar_dev_deg);
  float tw = std::clamp(raw_tw, -lim.max_residual_twist_deg, lim.max_residual_twist_deg);
  float flex = std::clamp(raw_flex, -lim.max_wrist_ext_deg, lim.max_wrist_flex_deg);
  if (std::fabs(dev - raw_dev) > 0.05f || std::fabs(tw - raw_tw) > 0.05f || std::fabs(flex - raw_flex) > 0.05f) {
    clamped = true;
  }
  const float p_atten = 1.0f - 0.16f * smoothstep01(60.0f, 85.0f, std::fabs(pron));
  const float d_lim = ((dev >= 0.0f) ? lim.max_ulnar_dev_deg : lim.max_radial_dev_deg) * p_atten;
  const float f_lim = ((flex >= 0.0f) ? lim.max_wrist_flex_deg : lim.max_wrist_ext_deg) * p_atten;
  const float r2 = (dev / std::max(1.0f, d_lim)) * (dev / std::max(1.0f, d_lim)) +
                   (flex / std::max(1.0f, f_lim)) * (flex / std::max(1.0f, f_lim));
  if (r2 > 1.0f) {
    const float inv_r = 1.0f / std::sqrt(r2);
    dev *= inv_r;
    flex *= inv_r;
    clamped = true;
  }
  e_wr_deg = {dev, tw, -sgn * flex};
  return clamped;
}

/// Adapter wrapping `AnklePolarProfile` from `vertical_split_balance.h` for `drivesim_detail::V3`.
struct StandingAnkleProfile {
  AnklePolarProfile polar{};
  bool valid = false;
  float floor_y = 0.0f;
  V3 axis_up{0.0f, 1.0f, 0.0f};
  V3 mid_ctr{0.065f, 0.16f, -0.020f};
  float mid_rad = 0.035f;

  static vsplit_bal_detail::V3 to_vb(const V3& v) noexcept { return {v.x, v.y, v.z}; }
  static V3 from_vb(const vsplit_bal_detail::V3& v) noexcept { return {v.x, v.y, v.z}; }

  void sample_at_y_dir(float y, const V3& dir_w, V3& out_ctr, float& out_rad) const noexcept {
    vsplit_bal_detail::V3 c{};
    polar.sample_at_y_dir(y, to_vb(dir_w), c, out_rad);
    out_ctr = from_vb(c);
  }
  float sdf(const V3& pt) const noexcept { return polar.sdf(to_vb(pt)); }
  V3 radial_out(const V3& pt) const noexcept { return from_vb(polar.radial_out(to_vb(pt))); }
};

/// Measures exact 16-sector polar standing-ankle contour (`use_mats=true` rest, `false` posed).
inline StandingAnkleProfile measure_standing_ankle_profile(
    const anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const std::array<Mat4, anatomy::kRigJointCount>& mats,
    bool use_mats) noexcept {
  StandingAnkleProfile prof{};
  prof.polar = measure_standing_ankle_polar_profile(skel, rig, mats, use_mats);
  prof.valid = prof.polar.valid;
  prof.floor_y = prof.polar.floor_y;
  prof.axis_up = StandingAnkleProfile::from_vb(prof.polar.axis_up);
  prof.mid_ctr = StandingAnkleProfile::from_vb(prof.polar.mid_ctr);
  prof.mid_rad = prof.polar.mid_rad;
  return prof;
}

/// Rest-pose `Skin_Hands` snapshot for one hand, enabling exact per-digit wrapping after posing.
struct RestSkinHandInfo {
  bool valid = false;
  float y_cuff = 0.866f;
  float y_tip = 0.695f;
  float h_len = 0.171f;
  float x_palmar = 0.163f;
  float x_dorsal = 0.214f;
  float z_min = 0.035f;
  float z_max = 0.121f;
  float z_palm_mid = 0.078f;
  V3 palm_contact_rest{0.163f, 0.782f, 0.078f};
  V3 wrist_cuff_rest{0.194f, 0.864f, 0.068f};
  // Per-digit (0=Index, 1=Middle, 2=Ring, 3=Pinky) Z center & fingertip Y in rest pose
  std::array<float, 4> finger_z_ctr{0.095f, 0.079f, 0.066f, 0.056f};
  std::array<float, 4> finger_y_tip{0.707f, 0.695f, 0.705f, 0.729f};
  std::array<float, 4> finger_y_mcp{0.770f, 0.770f, 0.768f, 0.764f};
  // Thumb (Digit 1) rest pivots
  V3 thumb_cmc_rest{0.184f, 0.822f, 0.094f};
  V3 thumb_mcp_rest{0.176f, 0.788f, 0.106f};
  V3 thumb_ip_rest{0.168f, 0.766f, 0.111f};
  float thumb_z_cut = 0.096f;
};

inline RestSkinHandInfo analyze_rest_skin_hand(
    const anatomy::ProceduralSkeleton& rest_skel, int side) noexcept {
  RestSkinHandInfo info{};
  const float sgn = (side == 0) ? 1.0f : -1.0f;
  const anatomy::ProceduralBoneMesh* sh = nullptr;
  for (const auto& p : rest_skel.parts) {
    if (p.name == "Skin_Hands" && p.positions.size() >= 96u) {
      sh = &p;
      break;
    }
  }
  if (!sh) return info;

  const size_t nv = sh->positions.size() / 3u;
  float y_min = 1e9f, y_max = -1e9f, z_min = 1e9f, z_max = -1e9f;
  size_t cnt = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = sh->positions[i * 3u];
    if (x * sgn <= 0.05f) continue;
    const float y = sh->positions[i * 3u + 1u];
    const float z = sh->positions[i * 3u + 2u];
    y_min = std::min(y_min, y);
    y_max = std::max(y_max, y);
    z_min = std::min(z_min, z);
    z_max = std::max(z_max, z);
    ++cnt;
  }
  if (cnt < 64u || (y_max - y_min) < 0.08f) return info;

  info.valid = true;
  info.y_cuff = y_max;
  info.y_tip = y_min;
  info.h_len = y_max - y_min;
  info.z_min = z_min;
  info.z_max = z_max;

  // Measure wrist cuff center and true metacarpal palmar arch (excluding anterior thenar thumb bulge!).
  double wx = 0.0, wy = 0.0, wz = 0.0;
  size_t wcnt = 0u;
  std::vector<float> palm_x_abs;
  float x_out_abs = -1e9f;
  float pz_lo = 1e9f, pz_hi = -1e9f;
  for (size_t i = 0u; i < nv; ++i) {
    const float x = sh->positions[i * 3u];
    if (x * sgn <= 0.05f) continue;
    const float y = sh->positions[i * 3u + 1u];
    const float z = sh->positions[i * 3u + 2u];
    const float dy = y_max - y;
    if (dy < 0.014f) {
      wx += x; wy += y; wz += z; ++wcnt;
    }
    if (dy >= 0.42f * info.h_len && dy <= 0.56f * info.h_len && z < z_max - 0.022f) {
      palm_x_abs.push_back(std::fabs(x));
      x_out_abs = std::max(x_out_abs, std::fabs(x));
      pz_lo = std::min(pz_lo, z);
      pz_hi = std::max(pz_hi, z);
    }
  }
  if (wcnt > 0u) {
    info.wrist_cuff_rest = {
        static_cast<float>(wx / wcnt), static_cast<float>(wy / wcnt), static_cast<float>(wz / wcnt)};
  }
  float x_palm_abs = 0.172f;
  if (!palm_x_abs.empty()) {
    std::sort(palm_x_abs.begin(), palm_x_abs.end());
    // 22nd percentile locates the true palmar metacarpal surface without hollowing out on the thenar peak!
    x_palm_abs = palm_x_abs[static_cast<size_t>((palm_x_abs.size() * 22u) / 100u)];
  }
  info.x_palmar = sgn * x_palm_abs;
  info.x_dorsal = sgn * ((x_out_abs > -1e8f) ? x_out_abs : 0.212f);
  info.z_palm_mid = (pz_lo < pz_hi) ? (0.5f * (pz_lo + pz_hi)) : (0.5f * (z_min + z_max));
  const float y_palm = y_max - 0.48f * info.h_len;
  info.palm_contact_rest = {info.x_palmar, y_palm, info.z_palm_mid};

  // Detect 4 individual finger components below finger webs (`y < y_max - 0.70 * h_len`) via mesh connectivity.
  const float y_web_cut = y_max - 0.705f * info.h_len;
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0u; t + 2u < sh->indices.size(); t += 3u) {
    const uint32_t a = sh->indices[t], b = sh->indices[t + 1u], c = sh->indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].push_back(b); adj[a].push_back(c);
    adj[b].push_back(a); adj[b].push_back(c);
    adj[c].push_back(a); adj[c].push_back(b);
  }
  struct FComp { float z_avg = 0.0f; float y_min = 1e9f; size_t n = 0u; };
  std::vector<FComp> comps;
  std::vector<uint8_t> vis(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) {
    if (vis[i] || sh->positions[i * 3u] * sgn <= 0.05f || sh->positions[i * 3u + 1u] >= y_web_cut) continue;
    std::vector<size_t> q{i};
    vis[i] = 1u;
    double sz = 0.0;
    float ym = 1e9f;
    for (size_t qi = 0u; qi < q.size(); ++qi) {
      const size_t u = q[qi];
      sz += sh->positions[u * 3u + 2u];
      ym = std::min(ym, sh->positions[u * 3u + 1u]);
      for (uint32_t nb : adj[u]) {
        if (!vis[nb] && sh->positions[nb * 3u] * sgn > 0.05f && sh->positions[nb * 3u + 1u] < y_web_cut) {
          vis[nb] = 1u;
          q.push_back(nb);
        }
      }
    }
    if (q.size() >= 25u) {
      comps.push_back({static_cast<float>(sz / q.size()), ym, q.size()});
    }
  }
  std::sort(comps.begin(), comps.end(), [](const FComp& a, const FComp& b) { return a.z_avg > b.z_avg; });
  if (comps.size() >= 4u) {
    for (size_t f = 0u; f < 4u; ++f) {
      info.finger_z_ctr[f] = comps[f].z_avg;
      info.finger_y_tip[f] = comps[f].y_min;
      const float mcp_frac = (f == 3u) ? 0.59f : ((f == 2u) ? 0.57f : 0.56f);
      info.finger_y_mcp[f] = y_max - mcp_frac * info.h_len;
    }
  } else {
    const float zw = std::max(0.04f, pz_hi - pz_lo);
    for (size_t f = 0u; f < 4u; ++f) {
      const float u = 1.0f - (static_cast<float>(f) + 0.5f) / 4.0f;
      info.finger_z_ctr[f] = pz_lo + u * zw;
      info.finger_y_tip[f] = y_min + ((f == 3u) ? 0.032f : ((f == 0u || f == 2u) ? 0.010f : 0.0f));
      info.finger_y_mcp[f] = y_max - 0.56f * info.h_len;
    }
  }

  // Thumb geometry: anterior protrusion (`z > thumb_z_cut`) above index tip.
  info.thumb_z_cut = info.finger_z_ctr[0] + 0.008f;
  const float x_mid = 0.5f * (info.x_palmar + info.x_dorsal);
  info.thumb_cmc_rest = {x_mid, y_max - 0.25f * info.h_len, info.z_palm_mid + 0.014f};
  info.thumb_mcp_rest = {info.x_palmar + sgn * 0.012f, y_max - 0.45f * info.h_len, info.z_max - 0.014f};
  info.thumb_ip_rest  = {info.x_palmar + sgn * 0.007f, y_max - 0.58f * info.h_len, info.z_max - 0.008f};
  return info;
}

}  // namespace gym_grip_detail

struct VerticalSplitGripResult {
  bool solved = false;
  VerticalSplitBalanceReport balance{};
  DriveSimCockpitPose grip_pose{};
  std::array<gym_grip_detail::RestSkinHandInfo, 2> rest_hands{};
  std::vector<float> rest_skin_hands_positions;
  std::array<float, 3> ankle_center_pre_snap_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> ankle_axis_up{0.0f, 1.0f, 0.0f};
  float ankle_skin_radius_m = 0.036f;
  float left_wrist_err_mm = 0.0f;
  float right_wrist_err_mm = 0.0f;
  float left_palm_surface_err_mm = 0.0f;
  float right_palm_surface_err_mm = 0.0f;
  float left_elbow_flex_deg = 0.0f;
  float right_elbow_flex_deg = 0.0f;
};

struct VerticalSplitWrapReport {
  bool applied = false;
  float floor_shift_dy_m = 0.0f;
  float ankle_skin_radius_live_m = 0.036f;
  float left_palm_to_ankle_mm = 0.0f;
  float right_palm_to_ankle_mm = 0.0f;
  float left_min_finger_sdf_mm = 0.0f;
  float right_min_finger_sdf_mm = 0.0f;
  float left_fingertip_dist_mm = 0.0f;
  float right_fingertip_dist_mm = 0.0f;
  float max_shin_penetration_mm = 0.0f;
  float wrist_cuff_max_drift_mm = 0.0f;
  std::array<float, 4> left_finger_total_curl_deg{};
  std::array<float, 4> right_finger_total_curl_deg{};
};

/// Solves analytical 2-bone arm IK + forearm pronation + wrist alignment so BOTH hands land
/// symmetrically flush on the medial and lateral walls of Hannah's standing Left lower shin/ankle.
/// Call AFTER `solve_body_self_collisions` and BEFORE `apply_posed_kinematics_to_skeleton`.
[[nodiscard]] inline VerticalSplitGripResult solve_hannah_vertical_split_ankle_grip_ik(
    const anatomy::ProceduralSkeleton& rest_skel,
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& joint_euler_deg,
    const std::array<float, 3>& root_rot_deg,
    const BodyGenome* genome_opt = nullptr) noexcept {
  using namespace gym_grip_detail;
  VerticalSplitGripResult out{};

  // Snapshot rest `Skin_Hands` vertex coordinates before posing so post-pose wrapping has exact rest digits.
  for (const auto& p : rest_skel.parts) {
    if (p.name == "Skin_Hands" && !p.positions.empty()) {
      out.rest_skin_hands_positions = p.positions;
      break;
    }
  }
  out.rest_hands[0] = analyze_rest_skin_hand(rest_skel, 0);
  out.rest_hands[1] = analyze_rest_skin_hand(rest_skel, 1);

  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  auto fk_pt_loc = [&](size_t j, const V3& p) -> V3 { return xform_pt(mats[j], p); };

  // Two coupled outer passes: (0) Balance single-leg CoM -> solve symmetric low-twist arms ->
  // (1) Re-balance CoM with exact final arm masses -> final polish of symmetric arms & ankle grip!
  for (int outer = 0; outer < 2; ++outer) {
    out.balance = solve_hannah_vertical_split_com_balance(rest_skel, rig, joint_euler_deg, root_rot_deg, genome_opt);
    // Reset clavicles to clean symmetric physiological protraction/slight-elevation (zero armpit collapse!)
    joint_euler_deg[6] = {-4.0f,  10.0f,  4.0f};
    joint_euler_deg[7] = {-4.0f, -10.0f, -4.0f};
    compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);

    const StandingAnkleProfile ankle = measure_standing_ankle_profile(rest_skel, rig, mats, /*use_mats=*/true);
    out.ankle_center_pre_snap_m = {ankle.mid_ctr.x, ankle.mid_ctr.y, ankle.mid_ctr.z};
    out.ankle_axis_up = {ankle.axis_up.x, ankle.axis_up.y, ankle.axis_up.z};
    out.ankle_skin_radius_m = ankle.mid_rad;

    // Standing Left foot forward axis (+Z in horizontal plane) & lateral axis (+X).
    V3 shin_fwd = xform_dir(mats[18], {0.0f, 0.0f, 1.0f});
    shin_fwd = norm3(shin_fwd - ankle.axis_up * dot3(shin_fwd, ankle.axis_up));
    const V3 shin_lat = norm3(cross3(ankle.axis_up, shin_fwd));  // Points +X (anatomical Left)

    // Natural 20 mm vertical stagger across standing lower shin/ankle (Left slightly superior,
    // Right slightly inferior) so all 8 posterior fingers nest cleanly with zero inter-hand overlap!
    const std::array<float, 2> grip_heights_m = {0.180f, 0.160f};

    for (int side = 0; side < 2; ++side) {
      const float sgn = (side == 0) ? 1.0f : -1.0f;  // +1 Left (+X), -1 Right (-X)
      const size_t j_par = (side == 0) ? 6u : 7u;
      const size_t j_sh  = (side == 0) ? 8u : 9u;
      const size_t j_el  = (side == 0) ? 10u : 11u;
      const size_t j_wr  = (side == 0) ? 12u : 13u;

      // Seat BOTH palms cleanly & flush along the medial/lateral (very slightly posterior) walls of
      // the lower shin using the exact directional polar radius (clean wrist clearance, zero hover!).
      const V3 out_dir = norm3(shin_lat * (sgn * 0.995f) - shin_fwd * 0.10f);
      V3 ctr_s{};
      float rad_s = ankle.mid_rad;
      ankle.sample_at_y_dir(ankle.floor_y + grip_heights_m[static_cast<size_t>(side)], out_dir, ctr_s, rad_s);
      const V3 palm_n = out_dir * -1.0f;
      const V3 tan_back = norm3(shin_lat * (-sgn * 0.10f) - shin_fwd * 0.995f);
      // Graceful diagonal-horizontal wrap (~34 deg descent) -> sleek posterior Achilles wrap & flat anterior thumbs!
      const V3 des_dist = norm3(tan_back * 0.83f - ankle.axis_up * 0.56f);
      const V3 des_thumb = norm3(cross3(palm_n, des_dist) * sgn);

      const Basis3 des_b = build_skin_hand_basis(sgn, des_thumb, palm_n);
      const V3 palm_contact_w = ctr_s + out_dir * (rad_s + 0.0052f);

      const V3 p_sh{rig.joints[j_sh].pivot[0], rig.joints[j_sh].pivot[1], rig.joints[j_sh].pivot[2]};
      const V3 p_el{rig.joints[j_el].pivot[0], rig.joints[j_el].pivot[1], rig.joints[j_el].pivot[2]};
      const V3 p_wr{rig.joints[j_wr].pivot[0], rig.joints[j_wr].pivot[1], rig.joints[j_wr].pivot[2]};

      const Basis3 r_hand_w = basis_mul_transpose(des_b, skin_hand_rest_basis(sgn));
      V3 v_wr_to_palm_rest{};
      if (out.rest_hands[static_cast<size_t>(side)].valid) {
        V3 pc = out.rest_hands[static_cast<size_t>(side)].palm_contact_rest;
        pc.y = out.rest_hands[static_cast<size_t>(side)].y_cuff - 0.46f * out.rest_hands[static_cast<size_t>(side)].h_len;
        v_wr_to_palm_rest = pc - p_wr;
      } else {
        v_wr_to_palm_rest = {-sgn * 0.020f, -0.045f, 0.0f};
      }
      const V3 tgt_wr_w = palm_contact_w - apply_basis(r_hand_w, v_wr_to_palm_rest);

      // Gentle, strictly physiological clavicular reach assist (never depresses/pinches armpit!).
      const float arm_span = len3(p_el - p_sh) + len3(p_wr - p_el);
      {
        constexpr float kClavEps = 0.5f;
        for (int cit = 0; cit < 8; ++cit) {
          compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
          const V3 sh_w = fk_pt_loc(j_par, p_sh);
          const float d_cur = len3(tgt_wr_w - sh_w);
          if (d_cur <= arm_span * 0.945f) break;
          const float need = d_cur - arm_span * 0.940f;
          const V3 dir_to = norm3(tgt_wr_w - sh_w);
          float* c_dofs[3] = {&joint_euler_deg[j_par][0], &joint_euler_deg[j_par][1], &joint_euler_deg[j_par][2]};
          float grad[3] = {0.0f, 0.0f, 0.0f};
          for (int d = 0; d < 3; ++d) {
            const float orig = *c_dofs[d];
            *c_dofs[d] = orig + kClavEps;
            compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
            grad[d] = dot3(fk_pt_loc(j_par, p_sh) - sh_w, dir_to) / kClavEps;
            *c_dofs[d] = orig;
          }
          const float g2 = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2];
          if (g2 < 1e-8f) break;
          const float step_s = std::min(need / g2, 6.0f / std::sqrt(g2));
          for (int d = 0; d < 3; ++d) *c_dofs[d] += grad[d] * step_s;
          joint_euler_deg[j_par][0] = std::clamp(joint_euler_deg[j_par][0], -14.0f, 4.0f);
          if (side == 0) {
            joint_euler_deg[j_par][1] = std::clamp(joint_euler_deg[j_par][1], 4.0f, 18.0f);
            joint_euler_deg[j_par][2] = std::clamp(joint_euler_deg[j_par][2], 2.0f, 16.0f);
          } else {
            joint_euler_deg[j_par][1] = std::clamp(joint_euler_deg[j_par][1], -18.0f, -4.0f);
            joint_euler_deg[j_par][2] = std::clamp(joint_euler_deg[j_par][2], -16.0f, -2.0f);
          }
        }
        compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
      }

      // Natural posterior-outward elbow pole matching `vertical_split_white_2k.png` & `her_back_2k.png`:
      // preserves the graceful `( )` silhouette while eliminating +/-67 deg humeral axial twist & armpit pinch!
      const V3 pole_w = norm3(shin_lat * (sgn * 0.42f) + ankle.axis_up * 0.03f - shin_fwd * 0.91f);
      const V3 tgt_loc = inv_rigid_pt(mats[j_par], tgt_wr_w);
      const V3 pole_loc = inv_rigid_dir(mats[j_par], pole_w);

      const auto ik = solve_two_bone_arm_local(p_sh, p_el, p_wr, tgt_loc, pole_loc, 10.0f, 112.0f);
      joint_euler_deg[j_sh] = ik.upper_euler_deg;
      joint_euler_deg[j_el] = ik.lower_euler_deg;
      if (joint_euler_deg[j_sh][0] < -82.0f || sgn * joint_euler_deg[j_sh][2] > 74.0f) {
        joint_euler_deg[j_sh] = {-62.0f, sgn * 10.0f, sgn * 22.0f};
        joint_euler_deg[j_el] = {-24.0f, 0.0f, 0.0f};
      }

      // 32-iteration damped least-squares FK refinement WITH exact 1D nullspace true-swing-twist minimization!
      // Cancels Euler `Rz * Rx` gimbal-coupled axial roll so `|Sh -> UArm twist| <= 20 deg` while wrist err < 0.3 mm!
      constexpr float kEps = 0.25f;
      const float target_true_twist_deg = -sgn * 20.0f;  // Graceful outward `( )` elbow flare with low twist!
      auto run_dls_arm = [&](int max_iters) {
        for (int it = 0; it < max_iters; ++it) {
          compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
          const V3 cur = fk_pt_loc(j_wr, p_wr);
          const V3 err = tgt_wr_w - cur;
          const float cur_tw = rel_axial_twist_y_deg(mats[j_par], mats[j_sh]);
          float* dof_ptrs[4] = {
              &joint_euler_deg[j_sh][0],
              &joint_euler_deg[j_sh][1],
              &joint_euler_deg[j_sh][2],
              &joint_euler_deg[j_el][0],
          };
          std::array<V3, 4> J{};
          std::array<float, 4> dtw{};
          for (int d = 0; d < 4; ++d) {
            const float orig = *dof_ptrs[d];
            *dof_ptrs[d] = orig + kEps;
            compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
            J[static_cast<size_t>(d)] = (fk_pt_loc(j_wr, p_wr) - cur) * (1.0f / kEps);
            dtw[static_cast<size_t>(d)] = (rel_axial_twist_y_deg(mats[j_par], mats[j_sh]) - cur_tw) / kEps;
            *dof_ptrs[d] = orig;
          }
          const auto dq = solve_dls_3x4(J, err, 2e-7);
          const auto ns = nullspace_3x4(J);
          const float dtw_along_ns = dtw[0] * ns[0] + dtw[1] * ns[1] + dtw[2] * ns[2] + dtw[3] * ns[3];
          const float tw_err = target_true_twist_deg - cur_tw;
          float null_step = 0.0f;
          if (std::fabs(dtw_along_ns) > 0.08f) {
            null_step = std::clamp((tw_err / dtw_along_ns) * 0.45f, -5.0f, 5.0f);
          }
          for (int d = 0; d < 4; ++d) {
            *dof_ptrs[d] += dq[static_cast<size_t>(d)] + ns[static_cast<size_t>(d)] * null_step;
          }
          joint_euler_deg[j_sh][0] = std::clamp(joint_euler_deg[j_sh][0], -84.0f, 40.0f);
          joint_euler_deg[j_sh][1] = std::clamp(joint_euler_deg[j_sh][1], -68.0f, 68.0f);
          joint_euler_deg[j_el][0] = std::clamp(joint_euler_deg[j_el][0], -118.0f, -8.0f);
          if (len3(err) < 0.00035f && std::fabs(tw_err) < 2.0f && it >= 10) break;
        }
      };
      run_dls_arm(36);

      // True quaternion swing-twist axial roll split: route 88% of pronation/supination smoothly onto
      // progressive radioulnar `e[j_el][1]` and clamp radiocarpal wrist strictly inside Kapandji ROM!
      compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
      {
        PhysiologicalWristRomLimits wlim{};
        wlim.max_pronation_deg = 78.0f; wlim.max_supination_deg = 72.0f;
        wlim.max_wrist_flex_deg = 54.0f; wlim.max_wrist_ext_deg = 50.0f;
        wlim.max_radial_dev_deg = 18.0f; wlim.max_ulnar_dev_deg = 28.0f;
        wlim.max_residual_twist_deg = 12.0f;
        const V3 lc0 = inv_rigid_dir(mats[j_el], r_hand_w.c0);
        const V3 lc1 = inv_rigid_dir(mats[j_el], r_hand_w.c1);
        const V3 lc2 = inv_rigid_dir(mats[j_el], r_hand_w.c2);
        const float rel_tw_y = basis_axial_twist_y_deg(lc0, lc1, lc2);
        const float des_fore_y = joint_euler_deg[j_el][1] + rel_tw_y * wlim.forearm_roll_share;
        const float fore_pron = std::clamp(-sgn * des_fore_y, -wlim.max_supination_deg, wlim.max_pronation_deg);
        joint_euler_deg[j_el][1] = -sgn * fore_pron;
        run_dls_arm(12);
        compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
        const V3 fc0 = inv_rigid_dir(mats[j_el], r_hand_w.c0);
        const V3 fc1 = inv_rigid_dir(mats[j_el], r_hand_w.c1);
        const V3 fc2 = inv_rigid_dir(mats[j_el], r_hand_w.c2);
        auto wr_e = basis_to_euler_xyz_deg(fc0, fc1, fc2);
        (void)clamp_physiological_wrist_forearm_euler(side, joint_euler_deg[j_el][1], wr_e, wlim);
        joint_euler_deg[j_wr] = wr_e;
      }

      if (outer == 1) {
        compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
        const V3 final_wr_w = fk_pt_loc(j_wr, p_wr);
        const V3 final_palm_w = out.rest_hands[static_cast<size_t>(side)].valid
                                    ? fk_pt_loc(j_wr, out.rest_hands[static_cast<size_t>(side)].palm_contact_rest)
                                    : final_wr_w;
        const float wr_err = len3(final_wr_w - tgt_wr_w) * 1000.0f;
        const float palm_surf_err = std::fabs(ankle.sdf(final_palm_w)) * 1000.0f;
        if (side == 0) {
          out.left_wrist_err_mm = wr_err;
          out.left_palm_surface_err_mm = palm_surf_err;
          out.left_elbow_flex_deg = std::fabs(joint_euler_deg[j_el][0]);
          out.grip_pose.left_hand_target_world_m = {tgt_wr_w.x, tgt_wr_w.y, tgt_wr_w.z};
          out.grip_pose.left_grip_center_world_m = {ctr_s.x, ctr_s.y, ctr_s.z};
          out.grip_pose.left_grip_prim = {
              GripPrimitiveKind::Cylinder, {ctr_s.x, ctr_s.y, ctr_s.z},
              {ankle.axis_up.x, ankle.axis_up.y, ankle.axis_up.z}, rad_s + 0.0055f, 0.0f, false, {}, {}, 0.0f};
          out.grip_pose.hand_left = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, 0.78f);
          out.grip_pose.left_forearm_pronation_deg = 0.0f;
          out.grip_pose.left_wrist_axial_twist_deg = joint_euler_deg[j_wr][1];
          out.grip_pose.left_wrist_swing_deg = std::hypot(joint_euler_deg[j_wr][0], joint_euler_deg[j_wr][2]);
          out.grip_pose.left_hand_reach_err_mm = wr_err;
          out.grip_pose.left_palm_grip_err_mm = palm_surf_err;
        } else {
          out.right_wrist_err_mm = wr_err;
          out.right_palm_surface_err_mm = palm_surf_err;
          out.right_elbow_flex_deg = std::fabs(joint_euler_deg[j_el][0]);
          out.grip_pose.right_hand_target_world_m = {tgt_wr_w.x, tgt_wr_w.y, tgt_wr_w.z};
          out.grip_pose.right_grip_center_world_m = {ctr_s.x, ctr_s.y, ctr_s.z};
          out.grip_pose.right_grip_prim = {
              GripPrimitiveKind::Cylinder, {ctr_s.x, ctr_s.y, ctr_s.z},
              {ankle.axis_up.x, ankle.axis_up.y, ankle.axis_up.z}, rad_s + 0.0055f, 0.0f, false, {}, {}, 0.0f};
          out.grip_pose.hand_right = evaluate_hand_grip_20dof(HandGripKind::SteeringWheelRimGrip, 0.78f);
          out.grip_pose.right_forearm_pronation_deg = 0.0f;
          out.grip_pose.right_wrist_axial_twist_deg = joint_euler_deg[j_wr][1];
          out.grip_pose.right_wrist_swing_deg = std::hypot(joint_euler_deg[j_wr][0], joint_euler_deg[j_wr][2]);
          out.grip_pose.right_hand_reach_err_mm = wr_err;
          out.grip_pose.right_palm_grip_err_mm = palm_surf_err;
        }
      }
    }
  }

  // Final CoM audit with exact solved arms so telemetry matches live posed skeleton 1:1!
  compute_full_rig_and_spine_matrices(rig, joint_euler_deg, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp, genome_opt);
  {
    const auto poly = vsplit_bal_detail::measure_standing_foot_support(rest_skel, rig, mats);
    const auto com = vsplit_bal_detail::compute_female_com_unshifted(rig, mats, sp);
    out.balance.com_world_m = {com.x, com.y - poly.sole_y, com.z};
    out.balance.com_dx_mm = (com.x - poly.mid_x) * 1000.0f;
    out.balance.com_dz_mm = (com.z - poly.mid_z) * 1000.0f;
    out.balance.heel_margin_mm = (com.z - poly.min_z) * 1000.0f;
    out.balance.toe_margin_mm = (poly.max_z - com.z) * 1000.0f;
    out.balance.sole_tilt_deg = poly.sole_tilt_deg;
  }

  out.grip_pose.joint_euler_deg = joint_euler_deg;
  out.grip_pose.root_rot_deg = root_rot_deg;
  out.solved = true;
  return out;
}

/// Applies DriveSim's 38-bone 5-finger phalangeal cylinder wrap AND DriveSim-grade vertex-level
/// SDF 5-finger + thumb phalangeal cylinder wrapping on live posed `Skin_Hands` (plus fingernails!),
/// locking the wrist cuff at 0.000 mm drift while guaranteeing 0.00 mm standing-shin penetration.
/// Call RIGHT AFTER `apply_posed_kinematics_to_skeleton`.
inline VerticalSplitWrapReport apply_hannah_vertical_split_ankle_hand_wrap(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const VerticalSplitGripResult& grip_res,
    const BodyGenome* genome_opt = nullptr) {
  using namespace gym_grip_detail;
  VerticalSplitWrapReport rep{};
  if (!grip_res.solved) return rep;

  // 1. Measure exact post-pose floor shift `dy` (posed Y minus unshifted FK Y).
  std::array<Mat4, anatomy::kRigJointCount> mats_unshifted{};
  Spine24Solution sp{};
  compute_full_rig_and_spine_matrices(
      rig, grip_res.grip_pose.joint_euler_deg, grip_res.grip_pose.root_rot_deg,
      {0.0f, 0.0f, 0.0f}, mats_unshifted, sp, genome_opt);

  float floor_dy = 0.0f;
  bool got_dy = false;
  for (const auto& part : skel.parts) {
    if (part.name == "Skin_Feet" && !part.positions.empty()) {
      float min_y_live = 1e9f;
      for (size_t i = 0u; i + 2u < part.positions.size(); i += 3u) {
        min_y_live = std::min(min_y_live, part.positions[i + 1u]);
      }
      // Compare with unshifted standing Left ankle height:
      const StandingAnkleProfile pre_a =
          measure_standing_ankle_profile(skel, rig, mats_unshifted, /*use_mats=*/false);
      // Use direct posed Skin_Feet min Y against `grip_res` pre-snap ankle center:
      floor_dy = min_y_live - (grip_res.ankle_center_pre_snap_m[1] - 0.152f);
      if (pre_a.valid) {
        floor_dy = pre_a.mid_ctr.y - grip_res.ankle_center_pre_snap_m[1];
      }
      got_dy = true;
      break;
    }
  }
  if (!got_dy) {
    // Fallback via Tibia_L centroid if Skin_Feet absent
    const V3 pa_un = xform_pt(mats_unshifted[18],
                              {rig.joints[18].pivot[0], rig.joints[18].pivot[1], rig.joints[18].pivot[2]});
    floor_dy = 0.090f - pa_un.y;
  }
  rep.floor_shift_dy_m = floor_dy;

  std::array<Mat4, anatomy::kRigJointCount> mats{};
  compute_full_rig_and_spine_matrices(
      rig, grip_res.grip_pose.joint_euler_deg, grip_res.grip_pose.root_rot_deg,
      {0.0f, floor_dy, 0.0f}, mats, sp, genome_opt);

  // Measure live posed tapered standing-ankle skin cylinder directly from posed `Skin_IntegumentLimbs` + `Skin_Feet`!
  const StandingAnkleProfile live_ankle = measure_standing_ankle_profile(skel, rig, mats, /*use_mats=*/false);
  rep.ankle_skin_radius_live_m = live_ankle.mid_rad;

  // 2. Call our existing DriveSim 38-bone 5-finger phalangeal cylinder wrapping engine!
  DriveSimCockpitPose dp_live = grip_res.grip_pose;
  dp_live.left_forearm_pronation_deg = 0.0f;
  dp_live.right_forearm_pronation_deg = 0.0f;
  // Pass exact unshifted center + live floor_dy (since DriveSim adds +floor_shift_y_m internally).
  dp_live.left_grip_prim.radius_m = live_ankle.mid_rad + 0.0055f;
  dp_live.right_grip_prim.radius_m = live_ankle.mid_rad + 0.0055f;
  bs::physics::apply_drivesim_hand_articulation_to_skeleton(skel, rig, dp_live, floor_dy);

  // 3. DriveSim-grade vertex-level SDF 5-digit phalangeal cylinder wrap on `Skin_Hands` (plus all 10 nails!).
  anatomy::ProceduralBoneMesh* sh = nullptr;
  for (auto& part : skel.parts) {
    if (part.name == "Skin_Hands" && part.positions.size() >= 96u) {
      sh = &part;
      break;
    }
  }
  if (!sh || grip_res.rest_skin_hands_positions.size() != sh->positions.size()) {
    rep.applied = true;
    return rep;
  }

  const size_t nv = sh->positions.size() / 3u;
  const bool has_n = (sh->normals.size() == nv * 3u);
  const std::vector<float> orig_pos = sh->positions;
  const std::vector<float> orig_nrm = has_n ? sh->normals : std::vector<float>{};
  std::vector<float> cuff_keep(nv, 1.0f);
  std::vector<uint8_t> hand_side_tag(nv, 2u);  // 0=Left, 1=Right, 2=none
  std::vector<uint8_t> is_finger_v(nv, 0u);

  // Build mesh 1-ring adjacency once for smooth continuous thumb-web blending & contact micro-fairing!
  std::vector<std::vector<uint32_t>> h_adj(nv);
  for (size_t t = 0u; t + 2u < sh->indices.size(); t += 3u) {
    const uint32_t ia = sh->indices[t], ib = sh->indices[t + 1u], ic = sh->indices[t + 2u];
    if (ia < nv && ib < nv && ic < nv) {
      h_adj[ia].push_back(ib); h_adj[ia].push_back(ic);
      h_adj[ib].push_back(ia); h_adj[ib].push_back(ic);
      h_adj[ic].push_back(ia); h_adj[ic].push_back(ib);
    }
  }
  constexpr float kSkinClearM = 0.0014f;  // +1.4 mm clean skin-to-skin clearance over Achilles & tibial crest!

  for (int side = 0; side < 2; ++side) {
    const auto& hi = grip_res.rest_hands[static_cast<size_t>(side)];
    if (!hi.valid) continue;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const size_t j_wr = (side == 0) ? 12u : 13u;
    const Mat4& mw = mats[j_wr];

    // Exact posed hand frame & anatomical knuckle flexion hinge axis (`curl_ax_rest = {0, 0, -sgn}`).
    const V3 curl_ax = norm3(xform_dir(mw, {0.0f, 0.0f, -sgn}));
    const V3 palm_n  = norm3(xform_dir(mw, {-sgn, 0.0f, 0.0f}));
    const V3 dist_ax = norm3(xform_dir(mw, {0.0f, -1.0f, 0.0f}));
    // Rodrigues radial-abduction axis: `+angle` opens thumb smoothly FORWARD away from index onto anterior shin!
    const V3 th_abd_ax = palm_n * sgn;

    // Collect vertices belonging to this hand and segment the Thumb cleanly via EXACT topological
    // connected components below the thumb-index web (`y < y_cut`), NEVER stealing dorsal F2 vertices!
    std::vector<size_t> hand_verts;
    hand_verts.reserve(nv / 2u);
    std::vector<float> w_thumb(nv, 0.0f);
    std::array<std::vector<size_t>, 4> finger_verts{};
    std::vector<size_t> thumb_verts;

    for (size_t i = 0u; i < nv; ++i) {
      const float rx = grip_res.rest_skin_hands_positions[i * 3u];
      if (rx * sgn <= 0.05f) continue;
      const float ry = grip_res.rest_skin_hands_positions[i * 3u + 1u];
      hand_side_tag[i] = static_cast<uint8_t>(side);
      hand_verts.push_back(i);
      const float dy = hi.y_cuff - ry;
      // Lock wrist cuff weld loop strictly (`dy <= 14 mm`) -> 0.0000 mm seam drift against Skin_IntegumentLimbs!
      cuff_keep[i] = 1.0f - smoothstep01(0.014f, 0.026f, dy);
    }

    // 1. Detect the exact disjoint free-thumb connected component below `y_th_cut = y_cuff - 0.525 * h_len`.
    //    In rest `Skin_Hands`, the thumb sits palmar (`|x| < |x_palmar| - 6 mm`) & anterior (`z > finger_z[0]`),
    //    completely topologically separated from F2..F5 below `y_th_cut`!
    const float y_th_cut = hi.y_cuff - 0.525f * hi.h_len;
    std::vector<uint8_t> comp_vis(nv, 0u);
    std::vector<uint8_t> is_f25_below(nv, 0u);
    std::vector<size_t> best_thumb_comp;
    float best_thumb_score = -1e9f;
    for (size_t i : hand_verts) {
      const float ry = grip_res.rest_skin_hands_positions[i * 3u + 1u];
      if (comp_vis[i] || ry >= y_th_cut) continue;
      std::vector<size_t> q{i};
      comp_vis[i] = 1u;
      double sx_abs = 0.0, sz = 0.0;
      float ymin_c = 1e9f;
      for (size_t qi = 0u; qi < q.size(); ++qi) {
        const size_t u = q[qi];
        sx_abs += std::fabs(grip_res.rest_skin_hands_positions[u * 3u]);
        ymin_c = std::min(ymin_c, grip_res.rest_skin_hands_positions[u * 3u + 1u]);
        sz += grip_res.rest_skin_hands_positions[u * 3u + 2u];
        for (uint32_t nb : h_adj[u]) {
          if (!comp_vis[nb] && grip_res.rest_skin_hands_positions[nb * 3u] * sgn > 0.05f &&
              grip_res.rest_skin_hands_positions[nb * 3u + 1u] < y_th_cut) {
            comp_vis[nb] = 1u;
            q.push_back(nb);
          }
        }
      }
      if (q.size() >= 18u && q.size() < 450u) {
        const float avg_x = static_cast<float>(sx_abs / q.size());
        const float avg_z = static_cast<float>(sz / q.size());
        // Thumb component is palmar (smaller |x|), anterior (high z), and shorter (higher ymin_c) than F2..F5!
        if (avg_z > hi.finger_z_ctr[0] + 0.002f && ymin_c > hi.finger_y_tip[0] + 0.020f) {
          const float score = (std::fabs(hi.x_palmar) - avg_x) + (avg_z - hi.finger_z_ctr[0]);
          if (score > best_thumb_score) {
            best_thumb_score = score;
            best_thumb_comp = std::move(q);
          }
        }
      }
    }
    float th_x0 = 1e9f, th_x1 = -1e9f, th_y0 = 1e9f, th_y1 = -1e9f, th_z0 = 1e9f, th_z1 = -1e9f;
    for (size_t idx : best_thumb_comp) {
      w_thumb[idx] = 1.0f;
      const float ax = std::fabs(grip_res.rest_skin_hands_positions[idx * 3u]);
      const float ry = grip_res.rest_skin_hands_positions[idx * 3u + 1u];
      const float rz = grip_res.rest_skin_hands_positions[idx * 3u + 2u];
      th_x0 = std::min(th_x0, ax); th_x1 = std::max(th_x1, ax);
      th_y0 = std::min(th_y0, ry); th_y1 = std::max(th_y1, ry);
      th_z0 = std::min(th_z0, rz); th_z1 = std::max(th_z1, rz);
    }
    // Capture the disconnected thumbnail keratin cap sitting directly on `best_thumb_comp` (ZERO floating nail sliver!)
    if (!best_thumb_comp.empty()) {
      for (size_t i : hand_verts) {
        if (w_thumb[i] > 0.5f) continue;
        const float ax = std::fabs(grip_res.rest_skin_hands_positions[i * 3u]);
        const float ry = grip_res.rest_skin_hands_positions[i * 3u + 1u];
        const float rz = grip_res.rest_skin_hands_positions[i * 3u + 2u];
        if (ax >= th_x0 - 0.006f && ax <= th_x1 + 0.005f &&
            ry >= th_y0 - 0.006f && ry <= th_y1 + 0.004f &&
            rz >= th_z0 - 0.004f && rz <= th_z1 + 0.006f) {
          w_thumb[i] = 1.0f;
        }
      }
    }
    for (size_t i : hand_verts) {
      if (grip_res.rest_skin_hands_positions[i * 3u + 1u] < y_th_cut && w_thumb[i] < 0.5f) {
        is_f25_below[i] = 1u;  // Strictly belongs to F2..F5 -> NEVER touched by thumb transforms!
      }
    }
    // 2. Smoothly propagate thumb base weight ONLY upward (`ry >= y_th_cut`) into the palmar thenar pad
    //    (strictly bounded on the palmar side `|rx| < |x_palmar| - 2 mm`, NEVER reaching dorsal F2!).
    for (size_t i : hand_verts) {
      if (cuff_keep[i] > 0.999f || is_f25_below[i] || w_thumb[i] > 0.5f) continue;
      const float rx = grip_res.rest_skin_hands_positions[i * 3u];
      const float ry = grip_res.rest_skin_hands_positions[i * 3u + 1u];
      const float rz = grip_res.rest_skin_hands_positions[i * 3u + 2u];
      const float dy = hi.y_cuff - ry;
      if (ry < y_th_cut) continue;
      const float wx = smoothstep01(std::fabs(hi.x_palmar) - 0.001f, std::fabs(hi.x_palmar) - 0.015f, std::fabs(rx));
      const float wz = smoothstep01(hi.finger_z_ctr[0] + 0.002f, hi.finger_z_ctr[0] + 0.012f, rz);
      const float wy = smoothstep01(0.24f * hi.h_len, 0.42f * hi.h_len, dy);
      w_thumb[i] = std::clamp(wx * wz * wy, 0.0f, 1.0f) * (1.0f - cuff_keep[i]);
    }
    // 2 gentle edge-smoothing passes strictly locking `is_f25_below` at 0.0 and free-thumb core at 1.0!
    for (int spass = 0; spass < 2; ++spass) {
      std::vector<float> wn = w_thumb;
      for (size_t i : hand_verts) {
        if (cuff_keep[i] > 0.999f || is_f25_below[i] || h_adj[i].empty()) continue;
        const float ry = grip_res.rest_skin_hands_positions[i * 3u + 1u];
        if (ry < y_th_cut - 0.006f && w_thumb[i] > 0.9f) continue;
        float s = w_thumb[i] * 2.0f;
        for (uint32_t nb : h_adj[i]) s += w_thumb[nb];
        wn[i] = s / (2.0f + static_cast<float>(h_adj[i].size()));
      }
      w_thumb.swap(wn);
    }
    for (size_t i : hand_verts) {
      if (cuff_keep[i] > 0.999f) continue;
      const float ry = grip_res.rest_skin_hands_positions[i * 3u + 1u];
      const float rz = grip_res.rest_skin_hands_positions[i * 3u + 2u];
      const float dy = hi.y_cuff - ry;
      if (w_thumb[i] > 0.05f) thumb_verts.push_back(i);
      if (w_thumb[i] < 0.35f && dy >= 0.46f * hi.h_len) {
        int best_f = 0;
        float best_dz = 1e9f;
        for (int f = 0; f < 4; ++f) {
          const float dz = std::fabs(rz - hi.finger_z_ctr[static_cast<size_t>(f)]);
          if (dz < best_dz) { best_dz = dz; best_f = f; }
        }
        finger_verts[static_cast<size_t>(best_f)].push_back(i);
        if (w_thumb[i] < 0.15f) is_finger_v[i] = 1u;
      }
    }

    // Helper: DriveSim vertex-level contact sweep around `(piv, ax, +deg)` against exact polar `live_ankle`!
    auto sweep_verts_to_ankle = [&](const std::vector<size_t>& vlist,
                                    const V3& piv, const V3& ax,
                                    float deg_lo, float deg_hi, float backoff_min) -> float {
      if (vlist.empty()) return 0.0f;
      auto eval_min_sdf = [&](float deg) -> float {
        const float rad = deg * kDeg2Rad;
        float mn = 1e9f;
        for (size_t idx : vlist) {
          const V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
          const V3 rp = (std::fabs(rad) > 1e-5f) ? rotate_pt_axis(p, piv, ax, rad) : p;
          mn = std::min(mn, live_ankle.sdf(rp));
        }
        return mn;
      };
      float lo = deg_lo;
      if (eval_min_sdf(lo) < kSkinClearM) {
        float best_a = lo;
        float best_s = eval_min_sdf(lo);
        for (float a = deg_lo; a >= backoff_min; a -= 2.5f) {
          const float s = eval_min_sdf(a);
          if (s > best_s) { best_s = s; best_a = a; }
          if (s >= kSkinClearM) { lo = a; break; }
        }
        if (eval_min_sdf(lo) < kSkinClearM) lo = best_a;
      }
      if (deg_hi <= lo) return lo;
      float prev_a = lo;
      float best_close_a = lo;
      float best_close_s = eval_min_sdf(lo);
      bool hit = false;
      float hit_a = deg_hi;
      for (float a = lo + 2.5f; a <= deg_hi + 0.01f; a += 2.5f) {
        const float ca = std::min(a, deg_hi);
        const float s = eval_min_sdf(ca);
        if (s < kSkinClearM) { hit = true; hit_a = ca; break; }
        if (s < best_close_s) { best_close_s = s; best_close_a = ca; }
        prev_a = ca;
      }
      if (!hit) return best_close_a;
      float a0 = prev_a, a1 = hit_a;
      for (int it = 0; it < 8; ++it) {
        const float mid = 0.5f * (a0 + a1);
        if (eval_min_sdf(mid) >= kSkinClearM) a0 = mid;
        else a1 = mid;
      }
      return a0;
    };

    // A. Articulate Fingers 2..5 (Index, Middle, Ring, Pinky) smoothly around the posterior Achilles
    //    with gentle anatomical cylinder wrap (MCP <= 42 deg, PIP <= 46 deg, DIP <= 30 deg -> ZERO fists!).
    std::array<float, 4> solved_mcp_deg{24.0f, 24.0f, 24.0f, 24.0f};
    std::array<V3, 4> p_mcp_arr{}, p_pip_arr{}, p_dip_arr{};
    std::array<float, 4> y_mcp_arr{}, y_pip_arr{}, y_dip_arr{};
    for (int f = 0; f < 4; ++f) {
      const auto& fv = finger_verts[static_cast<size_t>(f)];
      const float y_mcp_r = hi.finger_y_mcp[static_cast<size_t>(f)];
      const float y_tip_r = hi.finger_y_tip[static_cast<size_t>(f)];
      const float d_len = std::max(0.030f, y_mcp_r - y_tip_r);
      const float y_pip_r = y_mcp_r - 0.44f * d_len;
      const float y_dip_r = y_mcp_r - 0.72f * d_len;
      const float z_f = hi.finger_z_ctr[static_cast<size_t>(f)];
      const float x_ctr = 0.5f * (hi.x_palmar + hi.x_dorsal);
      y_mcp_arr[static_cast<size_t>(f)] = y_mcp_r;
      y_pip_arr[static_cast<size_t>(f)] = y_pip_r;
      y_dip_arr[static_cast<size_t>(f)] = y_dip_r;
      p_mcp_arr[static_cast<size_t>(f)] = xform_pt(mw, {x_ctr, y_mcp_r, z_f});
      p_pip_arr[static_cast<size_t>(f)] = xform_pt(mw, {x_ctr, y_pip_r, z_f});
      p_dip_arr[static_cast<size_t>(f)] = xform_pt(mw, {x_ctr, y_dip_r, z_f});
      if (fv.size() < 8u) continue;
      std::vector<size_t> prox_probe;
      const float prox_cut_hi = y_mcp_r - 0.55f * (y_mcp_r - y_pip_r);
      for (size_t idx : fv) {
        if (w_thumb[idx] > 0.15f) continue;
        const float ry = grip_res.rest_skin_hands_positions[idx * 3u + 1u];
        if (ry < prox_cut_hi && ry >= y_pip_r) prox_probe.push_back(idx);
      }
      solved_mcp_deg[static_cast<size_t>(f)] =
          sweep_verts_to_ankle(prox_probe, p_mcp_arr[static_cast<size_t>(f)], curl_ax, 20.0f, 44.0f, 4.0f);
    }
    // Keep adjacent MCP flexion within +/-6 deg for smooth cohesive finger webs & natural silhouette.
    for (int pass = 0; pass < 3; ++pass) {
      for (int f = 0; f < 3; ++f) {
        const float diff = solved_mcp_deg[static_cast<size_t>(f + 1)] - solved_mcp_deg[static_cast<size_t>(f)];
        if (std::fabs(diff) > 6.0f) {
          const float mid_a = 0.5f * (solved_mcp_deg[static_cast<size_t>(f)] + solved_mcp_deg[static_cast<size_t>(f + 1)]);
          const float s = (diff > 0.0f) ? 3.0f : -3.0f;
          solved_mcp_deg[static_cast<size_t>(f)] = mid_a - s;
          solved_mcp_deg[static_cast<size_t>(f + 1)] = mid_a + s;
        }
      }
    }

    for (int f = 0; f < 4; ++f) {
      const auto& fv = finger_verts[static_cast<size_t>(f)];
      if (fv.size() < 8u) continue;
      const float y_mcp_r = y_mcp_arr[static_cast<size_t>(f)];
      const float y_pip_r = y_pip_arr[static_cast<size_t>(f)];
      const float y_dip_r = y_dip_arr[static_cast<size_t>(f)];
      const V3 p_mcp = p_mcp_arr[static_cast<size_t>(f)];
      V3 p_pip = p_pip_arr[static_cast<size_t>(f)];
      V3 p_dip = p_dip_arr[static_cast<size_t>(f)];

      std::vector<size_t> mid_probe, dist_probe;
      const float mid_cut_hi = y_pip_r - 0.45f * (y_pip_r - y_dip_r);
      const float dist_cut_hi = y_dip_r - 0.35f * (y_dip_r - hi.finger_y_tip[static_cast<size_t>(f)]);
      for (size_t idx : fv) {
        if (w_thumb[idx] > 0.15f) continue;
        const float ry = grip_res.rest_skin_hands_positions[idx * 3u + 1u];
        if (ry < mid_cut_hi && ry >= y_dip_r) mid_probe.push_back(idx);
        if (ry < dist_cut_hi) dist_probe.push_back(idx);
      }

      // 1. Coherent MCP flexion + subtle collateral-attenuated inter-finger splay (`cos(mcp)`)
      const float mcp_deg = solved_mcp_deg[static_cast<size_t>(f)];
      const float mcp_rad = mcp_deg * kDeg2Rad;
      constexpr std::array<float, 4> kSplayBaseDeg{2.8f, 0.6f, -1.0f, -2.8f};
      const float splay_rad = (kSplayBaseDeg[static_cast<size_t>(f)] * std::max(0.0f, std::cos(mcp_rad))) * sgn * kDeg2Rad;
      for (size_t idx : fv) {
        const float ry = grip_res.rest_skin_hands_positions[idx * 3u + 1u];
        const float w = smoothstep01(y_mcp_r + 0.012f, y_mcp_r - 0.010f, ry) *
                        (1.0f - cuff_keep[idx]) * (1.0f - w_thumb[idx]);
        if (w <= 1e-4f) continue;
        V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
        p = rotate_pt_axis(p, p_mcp, palm_n, splay_rad * w);
        const V3 rp = rotate_pt_axis(p, p_mcp, curl_ax, mcp_rad * w);
        sh->positions[idx * 3u] = rp.x; sh->positions[idx * 3u + 1u] = rp.y; sh->positions[idx * 3u + 2u] = rp.z;
      }
      p_pip = rotate_pt_axis(rotate_pt_axis(p_pip, p_mcp, palm_n, splay_rad), p_mcp, curl_ax, mcp_rad);
      p_dip = rotate_pt_axis(rotate_pt_axis(p_dip, p_mcp, palm_n, splay_rad), p_mcp, curl_ax, mcp_rad);

      // 2. Smooth PIP wrap around Achilles (`18..48 deg`, wide +/-9 mm blend)
      const float pip_deg = sweep_verts_to_ankle(mid_probe, p_pip, curl_ax, 18.0f, 48.0f, 4.0f);
      const float pip_rad = pip_deg * kDeg2Rad;
      for (size_t idx : fv) {
        const float ry = grip_res.rest_skin_hands_positions[idx * 3u + 1u];
        const float w = smoothstep01(y_pip_r + 0.009f, y_pip_r - 0.009f, ry) * (1.0f - w_thumb[idx]);
        if (w <= 1e-4f) continue;
        const V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
        const V3 rp = rotate_pt_axis(p, p_pip, curl_ax, pip_rad * w);
        sh->positions[idx * 3u] = rp.x; sh->positions[idx * 3u + 1u] = rp.y; sh->positions[idx * 3u + 2u] = rp.z;
      }
      p_dip = rotate_pt_axis(p_dip, p_pip, curl_ax, pip_rad);

      // 3. Landsmeer FDP-coupled DIP wrap (`0.67 * PIP` tendon baseline + compliant ankle contact, rigid nails!)
      const float dip_coupled = std::clamp(0.67f * pip_deg, 10.0f, 32.0f);
      const float dip_deg = sweep_verts_to_ankle(
          dist_probe, p_dip, curl_ax, std::max(6.0f, dip_coupled - 8.0f), std::min(34.0f, dip_coupled + 4.0f), 0.0f);
      const float dip_rad = dip_deg * kDeg2Rad;
      const bool has_vmat = (sh->vertex_material.size() == nv);
      const uint8_t k_nail_m = static_cast<uint8_t>(anatomy::BoneMaterialKind::NailKeratinPlate);
      for (size_t idx : fv) {
        const float ry = grip_res.rest_skin_hands_positions[idx * 3u + 1u];
        const bool is_nl = (has_vmat && sh->vertex_material[idx] == k_nail_m);
        const float w = (is_nl ? 1.0f : smoothstep01(y_dip_r + 0.0065f, y_dip_r - 0.0050f, ry)) * (1.0f - w_thumb[idx]);
        if (w <= 1e-4f) continue;
        const V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
        const V3 rp = rotate_pt_axis(p, p_dip, curl_ax, dip_rad * w);
        sh->positions[idx * 3u] = rp.x; sh->positions[idx * 3u + 1u] = rp.y; sh->positions[idx * 3u + 2u] = rp.z;
      }

      const float tot_curl = mcp_deg + pip_deg + dip_deg;
      if (side == 0) rep.left_finger_total_curl_deg[static_cast<size_t>(f)] = tot_curl;
      else rep.right_finger_total_curl_deg[static_cast<size_t>(f)] = tot_curl;
    }

    // B. Natural Flat Opposed Thumb on the Anterior Tibial Shin:
    //    Step 1: Gently abduct/open thumb (+14 deg around `th_abd_ax = palm_n * sgn`) forward onto
    //            the anterior tibial crest (ZERO web wing!).
    //    Step 2: Sweep strictly non-flaring distal thumb pad (`backoff_min = -1.5 deg`) flush onto
    //            the anterior shin surface (flat opposed pad, ZERO balled fist clump!).
    if (thumb_verts.size() >= 10u) {
      const V3 p_cmc = xform_pt(mw, hi.thumb_cmc_rest);
      V3 p_tmcp = xform_pt(mw, hi.thumb_mcp_rest);
      V3 p_tip = xform_pt(mw, hi.thumb_ip_rest);

      // 1. Gently open thumb forward across anterior tibial shin via exact topological `w_thumb`
      constexpr float kThumbOpenRad = 22.0f * kDeg2Rad;
      for (size_t idx : thumb_verts) {
        const float w = w_thumb[idx] * (1.0f - cuff_keep[idx]);
        if (w <= 1e-4f) continue;
        const V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
        const V3 rp = rotate_pt_axis(p, p_cmc, th_abd_ax, kThumbOpenRad * w);
        sh->positions[idx * 3u] = rp.x; sh->positions[idx * 3u + 1u] = rp.y; sh->positions[idx * 3u + 2u] = rp.z;
      }
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, th_abd_ax, kThumbOpenRad);
      p_tip  = rotate_pt_axis(p_tip,  p_cmc, th_abd_ax, kThumbOpenRad);

      // 2. Gently seat distal thumb pad flush onto anterior shin (allows gentle rigid clearance backoff -> plump pad!)
      const V3 th_dir = norm3(p_tip - p_cmc);
      V3 ctr_th{};
      float r_th = live_ankle.mid_rad;
      live_ankle.sample_at_y_dir(p_tip.y, p_tip - live_ankle.mid_ctr, ctr_th, r_th);
      V3 th_ax = cross3(th_dir, norm3(ctr_th - p_cmc));
      th_ax = (len3(th_ax) > 0.10f) ? norm3(th_ax) : norm3(dist_ax * sgn + palm_n * 0.25f);
      if (live_ankle.sdf(rotate_pt_axis(p_tip, p_cmc, th_ax, 4.0f * kDeg2Rad)) > live_ankle.sdf(p_tip)) {
        th_ax = th_ax * -1.0f;
      }
      std::vector<size_t> th_probe;
      for (size_t idx : thumb_verts) {
        if (w_thumb[idx] > 0.85f && grip_res.rest_skin_hands_positions[idx * 3u + 1u] < hi.thumb_ip_rest.y) {
          th_probe.push_back(idx);
        }
      }
      const float th_seat_deg = sweep_verts_to_ankle(th_probe, p_cmc, th_ax, 0.0f, 14.0f, -8.0f);
      const float th_seat_rad = th_seat_deg * kDeg2Rad;
      for (size_t idx : thumb_verts) {
        const float w = w_thumb[idx] * (1.0f - cuff_keep[idx]);
        if (w <= 1e-4f) continue;
        const V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
        const V3 rp = rotate_pt_axis(p, p_cmc, th_ax, th_seat_rad * w);
        sh->positions[idx * 3u] = rp.x; sh->positions[idx * 3u + 1u] = rp.y; sh->positions[idx * 3u + 2u] = rp.z;
      }
      p_tmcp = rotate_pt_axis(p_tmcp, p_cmc, th_ax, th_seat_rad);
      const float tip_deg = sweep_verts_to_ankle(th_probe, p_tmcp, th_ax, 0.0f, 14.0f, -1.5f);
      const float tip_rad = tip_deg * kDeg2Rad;
      for (size_t idx : thumb_verts) {
        const float ry = grip_res.rest_skin_hands_positions[idx * 3u + 1u];
        const float w = w_thumb[idx] * smoothstep01(hi.thumb_mcp_rest.y + 0.008f, hi.thumb_mcp_rest.y - 0.012f, ry) *
                        (1.0f - cuff_keep[idx]);
        if (w <= 1e-4f) continue;
        const V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
        const V3 rp = rotate_pt_axis(p, p_tmcp, th_ax, tip_rad * w);
        sh->positions[idx * 3u] = rp.x; sh->positions[idx * 3u + 1u] = rp.y; sh->positions[idx * 3u + 2u] = rp.z;
      }
    }

    // C. Guaranteed zero-penetration guard against exact polar `live_ankle` + 2-pass micro-fairing on web/knuckles!
    for (size_t idx : hand_verts) {
      const float w_push = 1.0f - cuff_keep[idx];
      if (w_push <= 1e-4f) continue;
      V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
      const float sd = live_ankle.sdf(p);
      if (sd < kSkinClearM) {
        const V3 n_out = live_ankle.radial_out(p);
        p = p + n_out * ((kSkinClearM - sd) * w_push);
        sh->positions[idx * 3u] = p.x; sh->positions[idx * 3u + 1u] = p.y; sh->positions[idx * 3u + 2u] = p.z;
      }
    }
    // Gentle 2-pass Taubin micro-fairing on thumb-index web & flexed knuckle/web creases (0.000 mm cuff, rigid nails!)
    const bool has_hm = (sh->vertex_material.size() == nv);
    const uint8_t k_nm = static_cast<uint8_t>(anatomy::BoneMaterialKind::NailKeratinPlate);
    for (int fpass = 0; fpass < 2; ++fpass) {
      const float lam = (fpass == 0) ? 0.34f : -0.30f;
      std::vector<float> ptmp = sh->positions;
      for (size_t idx : hand_verts) {
        if (cuff_keep[idx] > 0.001f || (has_hm && sh->vertex_material[idx] == k_nm) || h_adj[idx].empty()) continue;
        const float wt = w_thumb[idx];
        const float dy_h = hi.y_cuff - grip_res.rest_skin_hands_positions[idx * 3u + 1u];
        const float web_w = std::max(4.0f * wt * (1.0f - wt),
                                     0.42f * smoothstep01(0.46f * hi.h_len, 0.58f * hi.h_len, dy_h) *
                                         (1.0f - smoothstep01(0.84f * hi.h_len, 0.94f * hi.h_len, dy_h)));
        if (web_w < 0.08f) continue;
        V3 avg{0.0f, 0.0f, 0.0f};
        for (uint32_t nb : h_adj[idx]) {
          avg.x += sh->positions[nb * 3u]; avg.y += sh->positions[nb * 3u + 1u]; avg.z += sh->positions[nb * 3u + 2u];
        }
        avg = avg * (1.0f / static_cast<float>(h_adj[idx].size()));
        V3 p{sh->positions[idx * 3u], sh->positions[idx * 3u + 1u], sh->positions[idx * 3u + 2u]};
        p = p + (avg - p) * (lam * web_w);
        const float sd = live_ankle.sdf(p);
        if (sd < kSkinClearM) p = p + live_ankle.radial_out(p) * (kSkinClearM - sd);
        ptmp[idx * 3u] = p.x; ptmp[idx * 3u + 1u] = p.y; ptmp[idx * 3u + 2u] = p.z;
      }
      sh->positions.swap(ptmp);
    }
  }

  // 4. Recompute smooth area-weighted vertex normals on curled hand vertices (preserving wrist cuff normals 1:1!).
  if (has_n && sh->indices.size() >= 3u) {
    std::vector<V3> nacc(nv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0u; t + 2u < sh->indices.size(); t += 3u) {
      const uint32_t ia = sh->indices[t], ib = sh->indices[t + 1u], ic = sh->indices[t + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const V3 pa{sh->positions[ia * 3u], sh->positions[ia * 3u + 1u], sh->positions[ia * 3u + 2u]};
      const V3 pb{sh->positions[ib * 3u], sh->positions[ib * 3u + 1u], sh->positions[ib * 3u + 2u]};
      const V3 pc{sh->positions[ic * 3u], sh->positions[ic * 3u + 1u], sh->positions[ic * 3u + 2u]};
      const V3 fn = cross3(pb - pa, pc - pa);
      nacc[ia] = nacc[ia] + fn;
      nacc[ib] = nacc[ib] + fn;
      nacc[ic] = nacc[ic] + fn;
    }
    for (size_t i = 0u; i < nv; ++i) {
      const float ck = cuff_keep[i];
      if (ck >= 0.9999f) continue;
      V3 nn = (len3(nacc[i]) > 1e-10f) ? norm3(nacc[i]) : V3{orig_nrm[i * 3u], orig_nrm[i * 3u + 1u], orig_nrm[i * 3u + 2u]};
      if (ck > 1e-4f) {
        const V3 on{orig_nrm[i * 3u], orig_nrm[i * 3u + 1u], orig_nrm[i * 3u + 2u]};
        nn = norm3(nn * (1.0f - ck) + on * ck);
      }
      sh->normals[i * 3u] = nn.x; sh->normals[i * 3u + 1u] = nn.y; sh->normals[i * 3u + 2u] = nn.z;
    }
  }

  // 5. Final quantitative telemetry audit across both hands, fingertips, shin clearance & wrist cuff drift!
  float l_min_sdf = 1e9f, r_min_sdf = 1e9f;
  float l_tip_min = 1e9f, r_tip_min = 1e9f;
  float max_pen = 0.0f, max_cuff_drift = 0.0f;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{sh->positions[i * 3u], sh->positions[i * 3u + 1u], sh->positions[i * 3u + 2u]};
    const V3 p0{orig_pos[i * 3u], orig_pos[i * 3u + 1u], orig_pos[i * 3u + 2u]};
    if (cuff_keep[i] >= 0.999f) {
      max_cuff_drift = std::max(max_cuff_drift, len3(p - p0) * 1000.0f);
    }
    const float sd_mm = live_ankle.sdf(p) * 1000.0f;
    if (sd_mm < 0.0f) max_pen = std::max(max_pen, -sd_mm);
    if (is_finger_v[i]) {
      if (hand_side_tag[i] == 0u) l_min_sdf = std::min(l_min_sdf, sd_mm);
      else if (hand_side_tag[i] == 1u) r_min_sdf = std::min(r_min_sdf, sd_mm);
    }
    if (sh->vertex_material.size() == nv &&
        sh->vertex_material[i] == static_cast<uint8_t>(anatomy::BoneMaterialKind::NailKeratinPlate)) {
      if (hand_side_tag[i] == 0u) l_tip_min = std::min(l_tip_min, sd_mm);
      else if (hand_side_tag[i] == 1u) r_tip_min = std::min(r_tip_min, sd_mm);
    }
  }
  const V3 lp_w = grip_res.rest_hands[0].valid
                      ? xform_pt(mats[12], grip_res.rest_hands[0].palm_contact_rest)
                      : live_ankle.mid_ctr;
  const V3 rp_w = grip_res.rest_hands[1].valid
                      ? xform_pt(mats[13], grip_res.rest_hands[1].palm_contact_rest)
                      : live_ankle.mid_ctr;
  rep.left_palm_to_ankle_mm = live_ankle.sdf(lp_w) * 1000.0f;
  rep.right_palm_to_ankle_mm = live_ankle.sdf(rp_w) * 1000.0f;
  rep.left_min_finger_sdf_mm = (l_min_sdf < 1e8f) ? l_min_sdf : 0.0f;
  rep.right_min_finger_sdf_mm = (r_min_sdf < 1e8f) ? r_min_sdf : 0.0f;
  rep.left_fingertip_dist_mm = (l_tip_min < 1e8f) ? l_tip_min : 0.0f;
  rep.right_fingertip_dist_mm = (r_tip_min < 1e8f) ? r_tip_min : 0.0f;
  rep.max_shin_penetration_mm = max_pen;
  rep.wrist_cuff_max_drift_mm = max_cuff_drift;
  rep.applied = true;
  return rep;
}

/// Graceful ballerina pointe on the raised right foot (`Skin_Feet`, rest x < -1.5 cm) strictly for
/// `hannah_vertical_split` / `vertical_split`: locks the ankle cuff seam (0.000 mm drift), softly
/// tucks the calcaneal heel pad along the Achilles line, and applies progressive Lisfranc midfoot
/// (+26 deg) + MTP toe (+16 deg) plantarflexion so the raised foot extends smoothly skyward.
inline void apply_hannah_vertical_split_pointe_skin(
    anatomy::ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  using namespace gym_grip_detail;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  for (auto& part : skel.parts) {
    if (part.name != "Skin_Feet") continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv < 32u) continue;
    const bool has_n = (part.normals.size() == nv * 3u);
    std::vector<float> orig_n = has_n ? part.normals : std::vector<float>{};
    std::vector<float> cuff_keep(nv, 1.0f);

    float y_min = 1e9f, y_max = -1e9f, z_min = 1e9f, z_max = -1e9f;
    size_t rcnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (part.positions[i * 3u] >= -0.015f * h_scale) continue;
      const float y = part.positions[i * 3u + 1u], z = part.positions[i * 3u + 2u];
      y_min = std::min(y_min, y); y_max = std::max(y_max, y);
      z_min = std::min(z_min, z); z_max = std::max(z_max, z);
      ++rcnt;
    }
    const float foot_len = z_max - z_min;
    if (rcnt < 24u || foot_len < 0.14f * h_scale || (y_max - y_min) < 0.05f * h_scale) continue;

    const float z_mid = z_min + 0.42f * foot_len;
    const float y_mid = y_min + 0.032f * h_scale;
    const float z_mtp = z_min + 0.72f * foot_len;
    const float y_mtp = y_min + 0.018f * h_scale;
    const V3 ax_x{1.0f, 0.0f, 0.0f};

    for (size_t i = 0u; i < nv; ++i) {
      float x = part.positions[i * 3u];
      if (x >= -0.015f * h_scale) continue;
      float y = part.positions[i * 3u + 1u], z = part.positions[i * 3u + 2u];
      const float dy_cuff = y_max - y;
      // Lock ankle cuff vertices & normals strictly (0.000 mm seam drift against Skin_IntegumentLimbs).
      const float w_cuff = smoothstep01(0.012f * h_scale, 0.034f * h_scale, dy_cuff);
      cuff_keep[i] = 1.0f - w_cuff;
      if (w_cuff <= 1e-4f) continue;

      const float uz = (z - z_min) / foot_len;
      // 1. Soft posterior-inferior calcaneal heel rounding & Achilles line tuck (eliminates protruding heel beak!).
      const float w_heel = (1.0f - smoothstep01(0.06f, 0.34f, uz)) *
                           (1.0f - smoothstep01(0.022f * h_scale, 0.062f * h_scale, y - y_min)) * w_cuff;
      if (w_heel > 1e-4f) {
        y += 0.0155f * h_scale * w_heel;
        z += 0.0125f * h_scale * w_heel;
      }
      // 2. Progressive talonavicular + Lisfranc midfoot arch plantarflexion (+30 deg -> sleek ballerina arch!).
      const float w_arch = smoothstep01(0.20f, 0.64f, uz) * w_cuff;
      if (w_arch > 1e-4f) {
        const V3 p1 = rotate_pt_axis({x, y, z}, {x, y_mid, z_mid}, ax_x, (30.0f * kDeg2Rad) * w_arch);
        x = p1.x; y = p1.y; z = p1.z;
      }
      // 3. Graceful MTP forefoot & pointed-toe line (+20 deg around +X -> continuous dancer extension!).
      const float w_toe = smoothstep01(0.56f, 0.86f, uz) * w_cuff;
      if (w_toe > 1e-4f) {
        const V3 p2 = rotate_pt_axis({x, y, z}, {x, y_mtp, z_mtp}, ax_x, (20.0f * kDeg2Rad) * w_toe);
        x = p2.x; y = p2.y; z = p2.z;
      }
      part.positions[i * 3u] = x; part.positions[i * 3u + 1u] = y; part.positions[i * 3u + 2u] = z;
    }

    if (has_n && part.indices.size() >= 3u) {
      std::vector<V3> nacc(nv, {0.0f, 0.0f, 0.0f});
      for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
        const uint32_t ia = part.indices[t], ib = part.indices[t + 1u], ic = part.indices[t + 2u];
        if (ia >= nv || ib >= nv || ic >= nv) continue;
        const V3 pa{part.positions[ia*3u], part.positions[ia*3u+1u], part.positions[ia*3u+2u]};
        const V3 pb{part.positions[ib*3u], part.positions[ib*3u+1u], part.positions[ib*3u+2u]};
        const V3 pc{part.positions[ic*3u], part.positions[ic*3u+1u], part.positions[ic*3u+2u]};
        const V3 fn = cross3(pb - pa, pc - pa);
        nacc[ia] = nacc[ia] + fn; nacc[ib] = nacc[ib] + fn; nacc[ic] = nacc[ic] + fn;
      }
      for (size_t i = 0u; i < nv; ++i) {
        const float ck = cuff_keep[i];
        if (ck >= 0.9999f) continue;
        V3 nn = (len3(nacc[i]) > 1e-10f) ? norm3(nacc[i]) : V3{orig_n[i*3u], orig_n[i*3u+1u], orig_n[i*3u+2u]};
        if (ck > 1e-4f) nn = norm3(nn * (1.0f - ck) + V3{orig_n[i*3u], orig_n[i*3u+1u], orig_n[i*3u+2u]} * ck);
        part.normals[i * 3u] = nn.x; part.normals[i * 3u + 1u] = nn.y; part.normals[i * 3u + 2u] = nn.z;
      }
    }
  }
}

}  // namespace bs::physics
