// SPDX-License-Identifier: AGPL-3.0-only
#include "physics/spine_and_contact_solver.h"
#include "physics/geriatric_90y_poses.h"
#include "physics/vertical_split_balance.h"
#include "anatomy/muscle_system.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <tuple>

namespace bs::anatomy {
void smooth_body_skin_weights(ProceduralSkeleton& skel, const SkeletonRig& rig);
std::array<float, 3> blend_deep_hip_flex_lbs(
    uint8_t ja, uint8_t jb, float wa, const std::array<float, 3>& p_rest, const std::array<float, 3>& wp_dqs,
    const std::array<float, 16>& ma, const std::array<float, 16>& mb, const SkeletonRig& rig) noexcept;
void apply_post_pose_joint_crease_fairing(
    ProceduralSkeleton& skel, const SkeletonRig& rig,
    const std::array<std::array<float, 3>, kRigJointCount>& joint_euler_deg,
    const std::array<std::array<float, 16>, kRigJointCount>& joint_mats, float floor_shift_y);
void apply_posed_hair_gravity_drape(
    ProceduralSkeleton& skel, const ProceduralBoneMesh& rest_scalp, const SkeletonRig& rig,
    const std::array<std::array<float, 16>, kRigJointCount>& joint_mats, float floor_shift_y);
}  // namespace bs::anatomy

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

Mat4 mat4_id() noexcept { return {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}; }

Mat4 mat4_mul(const Mat4& a, const Mat4& b) noexcept {
  Mat4 o{};
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += a[static_cast<size_t>(k * 4 + r)] * b[static_cast<size_t>(c * 4 + k)];
      o[static_cast<size_t>(c * 4 + r)] = s;
    }
  }
  return o;
}

Mat4 mat4_trans(float x, float y, float z) noexcept {
  Mat4 o = mat4_id();
  o[12] = x; o[13] = y; o[14] = z;
  return o;
}

Mat4 mat4_euler_xyz(float rx_deg, float ry_deg, float rz_deg) noexcept {
  const float x = rx_deg * kDeg2Rad, y = ry_deg * kDeg2Rad, z = rz_deg * kDeg2Rad;
  const float cx = std::cos(x), sx = std::sin(x);
  const float cy = std::cos(y), sy = std::sin(y);
  const float cz = std::cos(z), sz = std::sin(z);
  Mat4 mx = mat4_id(); mx[5] = cx; mx[6] = sx; mx[9] = -sx; mx[10] = cx;
  Mat4 my = mat4_id(); my[0] = cy; my[2] = -sy; my[8] = sy; my[10] = cy;
  Mat4 mz = mat4_id(); mz[0] = cz; mz[1] = sz; mz[4] = -sz; mz[5] = cz;
  return mat4_mul(mz, mat4_mul(my, mx));
}

V3 xform_pt(const Mat4& m, const V3& p) noexcept {
  return {
      m[0] * p.x + m[4] * p.y + m[8]  * p.z + m[12],
      m[1] * p.x + m[5] * p.y + m[9]  * p.z + m[13],
      m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14],
  };
}

V3 xform_dir(const Mat4& m, const V3& d) noexcept {
  return {
      m[0] * d.x + m[4] * d.y + m[8]  * d.z,
      m[1] * d.x + m[5] * d.y + m[9]  * d.z,
      m[2] * d.x + m[6] * d.y + m[10] * d.z,
  };
}

/// Rigid-frame blend with Gram-Schmidt re-orthonormalization (zero volume shrink/shear under 75 deg twists!).
Mat4 blend_rigid_mat4(const Mat4& a, const Mat4& b, float t) noexcept {
  const float w0 = 1.0f - t, w1 = t;
  V3 c0 = norm3({a[0]*w0 + b[0]*w1, a[1]*w0 + b[1]*w1, a[2]*w0 + b[2]*w1});
  V3 c1 = {a[4]*w0 + b[4]*w1, a[5]*w0 + b[5]*w1, a[6]*w0 + b[6]*w1};
  c1 = norm3(c1 - c0 * dot3(c0, c1));
  V3 c2 = norm3(cross3(c0, c1));
  Mat4 o = mat4_id();
  o[0] = c0.x; o[1] = c0.y; o[2] = c0.z;
  o[4] = c1.x; o[5] = c1.y; o[6] = c1.z;
  o[8] = c2.x; o[9] = c2.y; o[10] = c2.z;
  o[12] = a[12]*w0 + b[12]*w1;
  o[13] = a[13]*w0 + b[13]*w1;
  o[14] = a[14]*w0 + b[14]*w1;
  return o;
}

// Exact Unit Dual-Quaternion Skinning (Kavan et al. 2007): 100% volume-preserving rigid
// 2-bone blending across extreme flexion (100 deg knees, 104 deg elbows, 156 deg overhead shoulders!)
struct Quat4 {
  float w = 1.0f, x = 0.0f, y = 0.0f, z = 0.0f;
};
struct DualQuat {
  Quat4 r{};  // Unit rotation quaternion
  Quat4 d{};  // Dual translation quaternion: 0.5 * (0, tx, ty, tz) * r
};

DualQuat mat4_to_dq(const Mat4& m) noexcept {
  // Column-major 3x3 rotation part: col0=(m[0],m[1],m[2]), col1=(m[4],m[5],m[6]), col2=(m[8],m[9],m[10])
  const float m00 = m[0], m10 = m[1], m20 = m[2];
  const float m01 = m[4], m11 = m[5], m21 = m[6];
  const float m02 = m[8], m12 = m[9], m22 = m[10];
  Quat4 q{};
  const float tr = m00 + m11 + m22;
  if (tr > 0.0f) {
    const float s = std::sqrt(tr + 1.0f) * 2.0f;
    q.w = 0.25f * s;
    q.x = (m21 - m12) / s;
    q.y = (m02 - m20) / s;
    q.z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m00 - m11 - m22)) * 2.0f;
    q.w = (m21 - m12) / s;
    q.x = 0.25f * s;
    q.y = (m01 + m10) / s;
    q.z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m11 - m00 - m22)) * 2.0f;
    q.w = (m02 - m20) / s;
    q.x = (m01 + m10) / s;
    q.y = 0.25f * s;
    q.z = (m12 + m21) / s;
  } else {
    const float s = std::sqrt(std::max(1e-8f, 1.0f + m22 - m00 - m11)) * 2.0f;
    q.w = (m10 - m01) / s;
    q.x = (m02 + m20) / s;
    q.y = (m12 + m21) / s;
    q.z = 0.25f * s;
  }
  const float inv = 1.0f / std::max(1e-8f, std::sqrt(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z));
  q.w *= inv; q.x *= inv; q.y *= inv; q.z *= inv;
  const float tx = m[12], ty = m[13], tz = m[14];
  DualQuat dq{};
  dq.r = q;
  dq.d.w = -0.5f * ( tx * q.x + ty * q.y + tz * q.z);
  dq.d.x =  0.5f * ( tx * q.w + ty * q.z - tz * q.y);
  dq.d.y =  0.5f * (-tx * q.z + ty * q.w + tz * q.x);
  dq.d.z =  0.5f * ( tx * q.y - ty * q.x + tz * q.w);
  return dq;
}

V3 dq_xform_pt_and_dir(const Mat4& ma, const Mat4& mb, float wa, const V3& p,
                       const V3* n_in, V3* n_out) noexcept {
  const DualQuat a = mat4_to_dq(ma);
  DualQuat b = mat4_to_dq(mb);
  const float dot_ab = a.r.w*b.r.w + a.r.x*b.r.x + a.r.y*b.r.y + a.r.z*b.r.z;
  const float wb = (dot_ab < 0.0f) ? -(1.0f - wa) : (1.0f - wa);
  Quat4 qr{wa*a.r.w + wb*b.r.w, wa*a.r.x + wb*b.r.x, wa*a.r.y + wb*b.r.y, wa*a.r.z + wb*b.r.z};
  Quat4 qd{wa*a.d.w + wb*b.d.w, wa*a.d.x + wb*b.d.x, wa*a.d.y + wb*b.d.y, wa*a.d.z + wb*b.d.z};
  const float rlen = std::sqrt(qr.w*qr.w + qr.x*qr.x + qr.y*qr.y + qr.z*qr.z);
  const float inv = 1.0f / std::max(1e-8f, rlen);
  qr.w *= inv; qr.x *= inv; qr.y *= inv; qr.z *= inv;
  qd.w *= inv; qd.x *= inv; qd.y *= inv; qd.z *= inv;
  // Orthogonalize dual part so translation stays strictly rigid
  const float rd = qr.w*qd.w + qr.x*qd.x + qr.y*qd.y + qr.z*qd.z;
  qd.w -= qr.w * rd; qd.x -= qr.x * rd; qd.y -= qr.y * rd; qd.z -= qr.z * rd;
  const V3 qv{qr.x, qr.y, qr.z};
  const V3 dv{qd.x, qd.y, qd.z};
  const V3 rot_p = p + cross3(qv, cross3(qv, p) + p * qr.w) * 2.0f;
  const V3 trans = (dv * qr.w - qv * qd.w + cross3(qv, dv)) * 2.0f;
  if (n_in && n_out) {
    const V3 rn = (*n_in) + cross3(qv, cross3(qv, *n_in) + (*n_in) * qr.w) * 2.0f;
    *n_out = norm3(rn);
  }
  return rot_p + trans;
}

struct SegDist {
  float dist = 1e9f;
  V3 pa{};
  V3 pb{};
};

SegDist seg_seg_dist(const V3& p0, const V3& p1, const V3& q0, const V3& q1) noexcept {
  const V3 d1 = p1 - p0;
  const V3 d2 = q1 - q0;
  const V3 r = p0 - q0;
  const float a = dot3(d1, d1);
  const float e = dot3(d2, d2);
  const float f = dot3(d2, r);
  float s = 0.0f, t = 0.0f;
  if (a <= 1e-10f && e <= 1e-10f) return {len3(p0 - q0), p0, q0};
  if (a <= 1e-10f) {
    t = std::clamp(f / e, 0.0f, 1.0f);
  } else {
    const float c = dot3(d1, r);
    if (e <= 1e-10f) {
      s = std::clamp(-c / a, 0.0f, 1.0f);
    } else {
      const float b = dot3(d1, d2);
      const float denom = a * e - b * b;
      s = (denom > 1e-10f) ? std::clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
      t = (b * s + f) / e;
      if (t < 0.0f) { t = 0.0f; s = std::clamp(-c / a, 0.0f, 1.0f); }
      else if (t > 1.0f) { t = 1.0f; s = std::clamp((b - c) / a, 0.0f, 1.0f); }
    }
  }
  const V3 ca = p0 + d1 * s;
  const V3 cb = q0 + d2 * t;
  return {len3(ca - cb), ca, cb};
}

// White & Panjabi (1990) physiological segmental weights across all 24 mobile vertebrae:
// Thoracolumbar (L5..L1 = 0..4, T12..T1 = 5..16) sum to 1.000 per axis.
// Cervical      (C7..C1 = 17..23)               sum to 1.000 per axis.
constexpr std::array<float, kMobileVertebraCount> kWFlex = {
    // L5..L1 (peaks at L5/S1 & L4/L5, sums 0.505)
    0.135f, 0.115f, 0.095f, 0.085f, 0.075f,
    // T12..T1 (ribcage-restrained mid-thoracic, sums 0.495)
    0.068f, 0.060f, 0.050f, 0.042f, 0.038f, 0.036f, 0.035f, 0.034f, 0.033f, 0.033f, 0.033f, 0.033f,
    // C7..C1 (sums 1.000)
    0.110f, 0.140f, 0.170f, 0.160f, 0.140f, 0.130f, 0.150f,
};

constexpr std::array<float, kMobileVertebraCount> kWTwist = {
    // L5..L1 (sagittal lumbar facets resist axial twist: sums 0.150 -> ~1-2 deg/level!)
    0.020f, 0.025f, 0.030f, 0.035f, 0.040f,
    // T12..T1 (thoracic spine carries 85% of trunk twist, smooth bell peaking at T6-T9!)
    0.045f, 0.055f, 0.072f, 0.085f, 0.090f, 0.092f, 0.090f, 0.085f, 0.075f, 0.065f, 0.055f, 0.041f,
    // C7..C1 (C1-C2 atlanto-axial joint carries 48% of head rotation; sums 1.000!)
    0.050f, 0.070f, 0.090f, 0.100f, 0.100f, 0.110f, 0.480f,
};

constexpr std::array<float, kMobileVertebraCount> kWBend = {
    // L5..L1 (sums 0.380)
    0.055f, 0.075f, 0.085f, 0.085f, 0.080f,
    // T12..T1 (sums 0.620)
    0.065f, 0.062f, 0.056f, 0.052f, 0.050f, 0.050f, 0.050f, 0.050f, 0.048f, 0.047f, 0.045f, 0.045f,
    // C7..C1 (sums 1.000)
    0.120f, 0.150f, 0.180f, 0.180f, 0.160f, 0.120f, 0.090f,
};

int parse_vertebra_index(const std::string& name) noexcept {
  if (name.size() < 2u || name.size() > 3u) return -1;
  const char c = name[0];
  if (c != 'L' && c != 'T' && c != 'C') return -1;
  for (size_t i = 1u; i < name.size(); ++i) {
    if (name[i] < '0' || name[i] > '9') return -1;
  }
  const int num = std::atoi(name.c_str() + 1);
  if (c == 'L' && num >= 1 && num <= 5) return 5 - num;        // L5->0 .. L1->4
  if (c == 'T' && num >= 1 && num <= 12) return 5 + (12 - num);// T12->5 .. T1->16
  if (c == 'C' && num >= 1 && num <= 7) return 17 + (7 - num); // C7->17 .. C1->23
  return -1;
}

int parse_rib_vertebra_index(const std::string& name) noexcept {
  if (name.rfind("Rib", 0) != 0) return -1;
  size_t pos = 3u;
  int num = 0;
  while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
    num = num * 10 + (name[pos] - '0');
    ++pos;
  }
  if (num >= 1 && num <= 12) return 5 + (12 - num);  // Rib12->T12(5) .. Rib1->T1(16)
  return -1;
}

}  // namespace

Spine24Solution solve_distributed_spine_24(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    const std::array<float, 3>& root_rot_deg,
    const std::array<float, 3>& root_trans_m,
    const BodyGenome* genome_opt) noexcept {
  Spine24Solution sol{};

  const auto& p0 = rig.joints[0].pivot;
  const auto& pL = rig.joints[1].pivot;  // L5/S1
  const auto& pT = rig.joints[2].pivot;  // T12/L1
  const auto& pC = rig.joints[3].pivot;  // C7/T1
  const auto& pH = rig.joints[4].pivot;  // C1/Occiput

  const Mat4 m_root = mat4_mul(
      mat4_trans(p0[0] + root_trans_m[0], p0[1] + root_trans_m[1], p0[2] + root_trans_m[2]),
      mat4_mul(mat4_euler_xyz(root_rot_deg[0] + e[0][0], root_rot_deg[1] + e[0][1], root_rot_deg[2] + e[0][2]),
               mat4_trans(-p0[0], -p0[1], -p0[2])));

  // Total commanded trunk (Lumbar+Thorax) & cervical (Cervical+Cranium) angles
  const float tot_flex  = e[1][0] + e[2][0];
  const float tot_twist = e[1][1] + e[2][1];
  const float tot_bend  = e[1][2] + e[2][2];
  const float n_flex    = e[3][0] + e[4][0];
  const float n_twist   = e[3][1] + e[4][1];
  const float n_bend    = e[3][2] + e[4][2];

  // Adult age stiffness attenuation (mild natural stiffening above 55y, zero sharp kinks)
  const float age_y = genome_opt ? static_cast<float>(std::clamp(genome_opt->age_years, 18.0, 95.0)) : 23.0f;
  const float age_rom_scale = 1.0f - 0.14f * std::clamp((age_y - 50.0f) / 45.0f, 0.0f, 1.0f);

  auto lerp3 = [](const std::array<float, 3>& a, const std::array<float, 3>& b, float t) -> std::array<float, 3> {
    return {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
  };

  Mat4 parent_m = m_root;
  for (uint32_t k = 0u; k < kMobileVertebraCount; ++k) {
    auto& seg = sol.segments[k];
    seg.level_name = kMobileVertebraNames[k];

    // Exact smoothly interpolated vertebral disc pivot along the physiological S-curve
    if (k < 5u) {
      seg.rest_pivot_m = lerp3(pL, pT, static_cast<float>(k) / 5.0f);
    } else if (k < 17u) {
      seg.rest_pivot_m = lerp3(pT, pC, static_cast<float>(k - 5u) / 12.0f);
    } else {
      seg.rest_pivot_m = lerp3(pC, pH, static_cast<float>(k - 17u) / 7.0f);
    }

    const bool is_cerv = (k >= 17u);
    const bool s_curve = (!is_cerv && e[1][0] * e[2][0] < 0.0f);
    const bool c_curve = (is_cerv && e[3][0] * e[4][0] < 0.0f);
    const float w_fx = s_curve ? ((k < 5u) ? (e[1][0] * (kWFlex[k] / 0.505f))
                                           : (e[2][0] * (0.010f + 0.013333f * static_cast<float>(k - 5u))))
                               : (c_curve ? ((k < 23u) ? (e[3][0] * (kWFlex[k] / 0.850f)) : e[4][0])
                                          : ((is_cerv ? n_flex : tot_flex) * kWFlex[k]));
    float rx = w_fx * age_rom_scale;
    float ry = (is_cerv ? n_twist : tot_twist) * kWTwist[k] * age_rom_scale;
    float rz = (is_cerv ? n_bend  : tot_bend)  * kWBend[k]  * age_rom_scale;
    // Fryette / Lovett physiological lateral-bend <-> axial-twist coupling!
    if (is_cerv) ry += rz * 0.12f; else if (k >= 5u) ry -= rz * 0.08f;

    seg.local_euler_deg = {rx, ry, rz};
    const auto& pk = seg.rest_pivot_m;
    const Mat4 loc = mat4_mul(mat4_trans(pk[0], pk[1], pk[2]),
                              mat4_mul(mat4_euler_xyz(rx, ry, rz), mat4_trans(-pk[0], -pk[1], -pk[2])));
    seg.world_mat = mat4_mul(parent_m, loc);
    parent_m = seg.world_mat;

    if (!is_cerv) {
      sol.max_single_level_twist_deg = std::max(sol.max_single_level_twist_deg, std::fabs(ry));
      sol.max_single_level_flex_deg  = std::max(sol.max_single_level_flex_deg,  std::fabs(rx));
      sol.max_single_level_bend_deg  = std::max(sol.max_single_level_bend_deg,  std::fabs(rz));
      sol.total_thoracolumbar_twist_deg += ry;
    } else {
      sol.total_cervical_twist_deg += ry;
    }
  }
  return sol;
}

void compute_full_rig_and_spine_matrices(
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    const std::array<float, 3>& root_rot_deg,
    const std::array<float, 3>& root_trans_m,
    std::array<std::array<float, 16>, anatomy::kRigJointCount>& out_joint_mats,
    Spine24Solution& out_spine,
    const BodyGenome* genome_opt) noexcept {
  out_spine = solve_distributed_spine_24(rig, e, root_rot_deg, root_trans_m, genome_opt);

  const auto& p0 = rig.joints[0].pivot;
  out_joint_mats[0] = mat4_mul(
      mat4_trans(p0[0] + root_trans_m[0], p0[1] + root_trans_m[1], p0[2] + root_trans_m[2]),
      mat4_mul(mat4_euler_xyz(root_rot_deg[0] + e[0][0], root_rot_deg[1] + e[0][1], root_rot_deg[2] + e[0][2]),
               mat4_trans(-p0[0], -p0[1], -p0[2])));

  // Representative spine joint frames from the continuous 24-vertebra chain:
  out_joint_mats[1] = out_spine.segments[2].world_mat;   // Lumbar rep = L3
  out_joint_mats[2] = out_spine.segments[11].world_mat;  // Thorax rep = T6
  out_joint_mats[3] = out_spine.segments[20].world_mat;  // Cervical rep = C4
  out_joint_mats[4] = out_spine.segments[23].world_mat;  // Cranium anchored cleanly at C1/Occiput!

  // Physiological 2:1 Scapulohumeral Rhythm (Codman 1934 / Inman 1944 / McClure 2001):
  // When an arm is elevated overhead (> 85 deg) with low manual scapular upward rotation,
  // share ~1/3 of excess elevation onto clavicle/scapula (`ShoulderL/R`) and add mild external
  // humeral rotation to clear the greater tuberosity smoothly beneath the acromion (zero deltoid kink!).
  std::array<std::array<float, 3>, anatomy::kRigJointCount> e_eff = e;
  for (int side = 0; side < 2; ++side) {
    const size_t j_sh = (side == 0) ? 6u : 7u;
    const size_t j_ua = (side == 0) ? 8u : 9u;
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    const float flex_elev = std::max(0.0f, -e_eff[j_ua][0]);
    const float abd_elev  = std::max(0.0f, sgn * e_eff[j_ua][2]);
    const float elev = std::max(flex_elev, abd_elev);
    if (elev > 85.0f && std::fabs(e_eff[j_sh][2]) < 26.0f && std::fabs(e_eff[j_sh][0]) < 16.0f) {
      const float excess = elev - 60.0f;
      const float share_z = std::clamp(excess * 0.30f, 0.0f, 34.0f);
      const float share_x = (flex_elev > abd_elev) ? std::clamp(excess * 0.28f, 0.0f, 32.0f) : 0.0f;
      e_eff[j_sh][0] -= share_x;
      e_eff[j_sh][2] += sgn * share_z;
      e_eff[j_ua][0] += share_x;
      if (abd_elev >= flex_elev) e_eff[j_ua][2] -= sgn * share_z;
      if (std::fabs(e_eff[j_ua][1]) < 12.0f) e_eff[j_ua][1] += sgn * std::clamp(excess * 0.18f, 0.0f, 18.0f);
    }
  }

  for (uint32_t i = 5u; i < anatomy::kRigJointCount; ++i) {
    const auto& j = rig.joints[i];
    const auto& p = j.pivot;
    const Mat4 loc = mat4_mul(mat4_trans(p[0], p[1], p[2]),
                              mat4_mul(mat4_euler_xyz(e_eff[i][0], e_eff[i][1], e_eff[i][2]),
                                       mat4_trans(-p[0], -p[1], -p[2])));
    // Anchor left/right clavicles & scapulae directly to T2 (index 15) so shoulders track upper thorax cleanly!
    const Mat4& par_m = (i == 6u || i == 7u)
                            ? out_spine.segments[15].world_mat
                            : ((j.parent >= 0) ? out_joint_mats[static_cast<size_t>(j.parent)] : mat4_id());
    out_joint_mats[i] = mat4_mul(par_m, loc);
  }
}

BodyContactReport solve_body_self_collisions(
    const anatomy::SkeletonRig& rig,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    const std::array<float, 3>& root_rot_deg,
    const BodyCollisionOptions& opts) noexcept {
  BodyContactReport rep{};

  // Soft-tissue & BMI envelope scaling (e.g. BMI 21.5 -> 1.0x, BMI 32 -> ~1.22x torso/thigh radius)
  const float bmi_s = 1.0f + std::clamp((opts.bmi - 21.5f) * 0.018f, -0.10f, 0.35f);
  const float env = std::clamp(opts.soft_tissue_margin_scale, 0.85f, 1.45f);
  const float kHeadR  = 0.098f * env;
  const float kThxR   = 0.126f * env * bmi_s;
  const float kPelR   = 0.090f * env * (0.5f + 0.5f * bmi_s);
  const float kThighR = 0.058f * env * bmi_s;
  const float kShinR  = 0.044f * env * (0.6f + 0.4f * bmi_s);
  const float kArmR   = 0.030f * env * (0.7f + 0.3f * bmi_s);
  const float kForeR  = 0.027f * env * (0.7f + 0.3f * bmi_s);
  const float kHandR  = 0.033f * env;

  std::array<Mat4, anatomy::kRigJointCount> mats{};
  Spine24Solution sp{};
  std::array<V3, anatomy::kRigJointCount> pw{};

  auto eval_pose = [&]() {
    compute_full_rig_and_spine_matrices(rig, e, root_rot_deg, {0.0f, 0.0f, 0.0f}, mats, sp);
    for (uint32_t i = 0u; i < anatomy::kRigJointCount; ++i) {
      const auto& pv = rig.joints[i].pivot;
      pw[i] = xform_pt(mats[i], {pv[0], pv[1], pv[2]});
    }
  };

  auto audit_contacts = [&](std::vector<ContactPairHit>& out_hits, float& out_max_pen, float& out_min_clr) {
    out_hits.clear();
    out_max_pen = 0.0f;
    out_min_clr = 1000.0f;
    const V3 head_c0 = pw[4] + xform_dir(mats[4], {0.0f, 0.068f, 0.010f});
    const V3 head_c1 = pw[4] + xform_dir(mats[4], {0.0f, 0.130f, 0.008f});
    const V3 thx_c0  = pw[1] + xform_dir(mats[2], {0.0f, 0.060f, 0.024f});
    const V3 thx_c1  = pw[3] + xform_dir(mats[2], {0.0f, -0.050f, 0.018f});
    const V3 pel_l   = pw[0] + xform_dir(mats[0], { 0.085f, 0.020f, 0.015f});
    const V3 pel_r   = pw[0] + xform_dir(mats[0], {-0.085f, 0.020f, 0.015f});

    auto check = [&](const char* na, const char* nb, const V3& a0, const V3& a1, float ra,
                     const V3& b0, const V3& b1, float rb) {
      const auto d = seg_seg_dist(a0, a1, b0, b1);
      const float clr_mm = (d.dist - (ra + rb)) * 1000.0f;
      out_min_clr = std::min(out_min_clr, clr_mm);
      if (clr_mm < -0.5f) {
        const float pen_mm = -clr_mm;
        out_max_pen = std::max(out_max_pen, pen_mm);
        const V3 n = norm3(d.pa - d.pb);
        out_hits.push_back({na, nb, {d.pa.x, d.pa.y, d.pa.z}, {d.pb.x, d.pb.y, d.pb.z},
                            {n.x, n.y, n.z}, pen_mm, pen_mm * 18.0f});
      }
    };

    check("Thigh_L", "Thigh_R", pw[14], pw[16], kThighR, pw[15], pw[17], kThighR);

    struct ArmInfo { V3 sh, el, wr, ht; };
    std::array<ArmInfo, 2> arms{};
    for (int side = 0; side < 2; ++side) {
      const size_t j_sh = (side == 0) ? 8u : 9u;
      const size_t j_el = (side == 0) ? 10u : 11u;
      const size_t j_wr = (side == 0) ? 12u : 13u;
      arms[static_cast<size_t>(side)] = {
          pw[j_sh] + (pw[j_el] - pw[j_sh]) * 0.22f,
          pw[j_el], pw[j_wr],
          pw[j_wr] + xform_dir(mats[j_wr], {0.0f, -0.145f, 0.0f}),
      };
      const char* s_tag = (side == 0) ? "_L" : "_R";
      const std::string nm_ua = std::string("UpperArm") + s_tag;
      const std::string nm_fa = std::string("Forearm") + s_tag;
      const std::string nm_ha = std::string("Hand") + s_tag;
      const auto& ar = arms[static_cast<size_t>(side)];
      const std::array<std::tuple<const char*, V3, V3, float>, 3> segs{{
          {nm_ua.c_str(), ar.sh, ar.el, kArmR},
          {nm_fa.c_str(), ar.el, ar.wr, kForeR},
          {nm_ha.c_str(), ar.wr, ar.ht, kHandR},
      }};
      for (const auto& [nm, sa, sb, sr] : segs) {
        check(nm, "Cranium", sa, sb, sr, head_c0, head_c1, kHeadR);
        check(nm, "Thorax",  sa, sb, sr, thx_c0, thx_c1, kThxR);
        check(nm, "Pelvis",  sa, sb, sr, pel_l, pel_r, kPelR);
        check(nm, "Thigh_L", sa, sb, sr, pw[14], pw[16], kThighR);
        check(nm, "Thigh_R", sa, sb, sr, pw[15], pw[17], kThighR);
        check(nm, "Shin_L",  sa, sb, sr, pw[16], pw[18], kShinR);
        check(nm, "Shin_R",  sa, sb, sr, pw[17], pw[19], kShinR);
      }
    }
    if (opts.enable_arm_vs_arm) {
      check("Forearm_L", "Forearm_R", arms[0].el, arms[0].wr, kForeR, arms[1].el, arms[1].wr, kForeR);
      check("Hand_L",    "Hand_R",    arms[0].wr, arms[0].ht, kHandR, arms[1].wr, arms[1].ht, kHandR);
      check("Forearm_L", "Hand_R",    arms[0].el, arms[0].wr, kForeR, arms[1].wr, arms[1].ht, kHandR);
      check("Hand_L",    "Forearm_R", arms[0].wr, arms[0].ht, kHandR, arms[1].el, arms[1].wr, kForeR);
    }
  };

  eval_pose();
  float init_clr = 100.0f;
  audit_contacts(rep.initial_hits, rep.max_penetration_before_mm, init_clr);

  const uint32_t max_it = std::clamp(opts.max_iterations, 1u, 64u);
  for (uint32_t iter = 0u; iter < max_it; ++iter) {
    eval_pose();
    bool any_pen = false;

    const V3 head_c0 = pw[4] + xform_dir(mats[4], {0.0f, 0.068f, 0.010f});
    const V3 head_c1 = pw[4] + xform_dir(mats[4], {0.0f, 0.130f, 0.008f});
    const V3 thx_c0  = pw[1] + xform_dir(mats[2], {0.0f, 0.060f, 0.024f});
    const V3 thx_c1  = pw[3] + xform_dir(mats[2], {0.0f, -0.050f, 0.018f});
    const V3 pel_l   = pw[0] + xform_dir(mats[0], { 0.085f, 0.020f, 0.015f});
    const V3 pel_r   = pw[0] + xform_dir(mats[0], {-0.085f, 0.020f, 0.015f});

    // 1. Bilateral Thigh-vs-Thigh / Knee-vs-Knee guard
    const auto d_legs = seg_seg_dist(pw[14], pw[16], pw[15], pw[17]);
    const float pen_legs = (2.0f * kThighR) - d_legs.dist;
    if (pen_legs > 0.0008f) {
      const float push = std::clamp(pen_legs * 185.0f, 0.5f, 12.0f);
      e[14][2] = std::min(rig.joints[14].rom_max_deg[2], e[14][2] + push * 0.5f);
      e[15][2] = std::max(rig.joints[15].rom_min_deg[2], e[15][2] - push * 0.5f);
      rep.deflected_legs_midline = true;
      ++rep.contacts_resolved;
      any_pen = true;
    }

    // 2. Bilateral Arm-vs-Body (Cranium, Thorax, Pelvis, Thighs, Shins) with 3-DOF Shoulder + Elbow Jacobian!
    std::array<std::array<V3, 4>, 2> arm_pts{};
    for (int side = 0; side < 2; ++side) {
      const size_t j_sh = (side == 0) ? 8u : 9u;
      const size_t j_par = static_cast<size_t>(rig.joints[j_sh].parent);
      const size_t j_el = (side == 0) ? 10u : 11u;
      const size_t j_wr = (side == 0) ? 12u : 13u;
      const float sgn = (side == 0) ? 1.0f : -1.0f;

      const V3 p_sh = pw[j_sh];
      const V3 p_el = pw[j_el];
      const V3 p_wr = pw[j_wr];
      const V3 p_ht = p_wr + xform_dir(mats[j_wr], {0.0f, -0.145f, 0.0f});
      arm_pts[static_cast<size_t>(side)] = {p_sh, p_el, p_wr, p_ht};

      const V3 z_ax = norm3(xform_dir(mats[j_par], {0.0f, 0.0f, 1.0f}));
      const V3 y_ax = norm3(xform_dir(mats[j_sh],  {0.0f, 1.0f, 0.0f}));
      const V3 x_ax = norm3(xform_dir(mats[j_sh],  {1.0f, 0.0f, 0.0f}));
      const V3 el_x = norm3(xform_dir(mats[j_el],  {1.0f, 0.0f, 0.0f}));

      struct ArmSeg { V3 a, b; float r; bool is_distal; };
      const std::array<ArmSeg, 3> segs = {{
          {p_sh + (p_el - p_sh) * 0.22f, p_el, kArmR, false},
          {p_el, p_wr, kForeR, true},
          {p_wr, p_ht, kHandR, true},
      }};

      auto resolve_arm = [&](const SegDist& d, float pen_m, float gain,
                             bool allow_flex, bool allow_rot_y, bool is_distal, bool bias_outward_side) {
        const V3 raw_n = d.pa - d.pb;
        V3 n_out = (len3(raw_n) > 1e-5f) ? norm3(raw_n) : V3{sgn, 0.0f, 0.25f};
        // If arm started deeply buried inside torso centerline, force ejection toward its own anatomical side!
        if (bias_outward_side && (d.dist < 0.045f || (n_out.x * sgn < -0.25f && n_out.z < 0.35f))) {
          n_out = norm3({sgn * 0.85f, 0.0f, 0.52f});
        }
        const V3 r_sh = d.pa - p_sh;
        const float jz = dot3(cross3(z_ax, r_sh), n_out);
        const float jx = allow_flex ? dot3(cross3(x_ax, r_sh), n_out) : 0.0f;
        const float jy = allow_rot_y ? (dot3(cross3(y_ax, r_sh), n_out) * 0.65f) : 0.0f;
        const float je = (opts.enable_elbow_deflection && is_distal)
                             ? (dot3(cross3(el_x, d.pa - p_el), n_out) * 0.65f) : 0.0f;
        const float denom = std::max(0.010f, jz*jz + jx*jx + jy*jy + je*je);
        const float scale = (pen_m * gain / denom) * kRad2Deg;

        // Respect physiological non-chest-penetrating Z bounds unless arm is elevated overhead (flexX < -90 deg)!
        const bool overhead = (e[j_sh][0] < -90.0f);
        const float z_lo = overhead ? std::min(rig.joints[j_sh].rom_min_deg[2], -55.0f) : rig.joints[j_sh].rom_min_deg[2];
        const float z_hi = overhead ? std::max(rig.joints[j_sh].rom_max_deg[2],  55.0f) : rig.joints[j_sh].rom_max_deg[2];
        e[j_sh][2] = std::clamp(e[j_sh][2] + std::clamp(jz * scale, -14.0f, 14.0f), z_lo, z_hi);
        if (allow_flex) {
          e[j_sh][0] = std::clamp(e[j_sh][0] + std::clamp(jx * scale, -14.0f, 14.0f),
                                  rig.joints[j_sh].rom_min_deg[0], rig.joints[j_sh].rom_max_deg[0]);
        }
        if (allow_rot_y) {
          e[j_sh][1] = std::clamp(e[j_sh][1] + std::clamp(jy * scale, -14.0f, 14.0f),
                                  rig.joints[j_sh].rom_min_deg[1], rig.joints[j_sh].rom_max_deg[1]);
        }
        if (opts.enable_elbow_deflection && is_distal) {
          e[j_el][0] = std::clamp(e[j_el][0] + std::clamp(je * scale, -12.0f, 12.0f),
                                  rig.joints[j_el].rom_min_deg[0], rig.joints[j_el].rom_max_deg[0]);
        }
      };

      for (const auto& sg : segs) {
        // Cranium: spread arms cleanly laterally around skull!
        const auto dh = seg_seg_dist(sg.a, sg.b, head_c0, head_c1);
        if ((sg.r + kHeadR) - dh.dist > 0.0008f) {
          resolve_arm(dh, (sg.r + kHeadR) - dh.dist, 1.15f, false, true, sg.is_distal, true);
          rep.deflected_off_cranium = true; ++rep.contacts_resolved; any_pen = true;
        }
        // Thorax
        const auto dt = seg_seg_dist(sg.a, sg.b, thx_c0, thx_c1);
        if ((sg.r + kThxR) - dt.dist > 0.0008f) {
          resolve_arm(dt, (sg.r + kThxR) - dt.dist, 1.15f, true, true, sg.is_distal, true);
          rep.deflected_off_thorax = true; ++rep.contacts_resolved; any_pen = true;
        }
        // Pelvis
        const auto dp = seg_seg_dist(sg.a, sg.b, pel_l, pel_r);
        if ((sg.r + kPelR) - dp.dist > 0.0008f) {
          resolve_arm(dp, (sg.r + kPelR) - dp.dist, 1.12f, true, true, sg.is_distal, true);
          rep.deflected_off_pelvis = true; ++rep.contacts_resolved; any_pen = true;
        }
        // Thighs & Shins (completely eliminates Ergonomic Squat arm-through-thigh clipping!)
        const std::array<std::tuple<V3, V3, float>, 4> legs = {{
            {pw[14], pw[16], kThighR}, {pw[15], pw[17], kThighR},
            {pw[16], pw[18], kShinR},  {pw[17], pw[19], kShinR},
        }};
        for (const auto& [la, lb, lr] : legs) {
          const auto dl = seg_seg_dist(sg.a, sg.b, la, lb);
          if ((sg.r + lr) - dl.dist > 0.0008f) {
            resolve_arm(dl, (sg.r + lr) - dl.dist, 1.18f, true, true, sg.is_distal, false);
            rep.deflected_off_thigh_knee = true; ++rep.contacts_resolved; any_pen = true;
          }
        }
      }

      // 3. Floor plane guard (prevent hands sinking below floor in deep squat/prone)
      if (opts.enable_floor_guard) {
        const float min_foot_y = std::min(pw[18].y, pw[19].y) - 0.055f;
        const float floor_y = std::min(0.0f, min_foot_y);
        if (p_ht.y < floor_y + kHandR) {
          const float lift = std::clamp(((floor_y + kHandR) - p_ht.y) * 140.0f, 1.0f, 10.0f);
          e[j_el][0] = std::clamp(e[j_el][0] - lift, rig.joints[j_el].rom_min_deg[0], rig.joints[j_el].rom_max_deg[0]);
          rep.deflected_floor = true; ++rep.contacts_resolved; any_pen = true;
        }
      }
    }

    // 4. Left-Arm vs Right-Arm self-collision guard (hand-over-hand steering, clapping, crossing arms!)
    if (opts.enable_arm_vs_arm) {
      const float pen_hh = (2.0f * kHandR) - seg_seg_dist(arm_pts[0][2], arm_pts[0][3], arm_pts[1][2], arm_pts[1][3]).dist;
      const float pen_ff = (2.0f * kForeR) - seg_seg_dist(arm_pts[0][1], arm_pts[0][2], arm_pts[1][1], arm_pts[1][2]).dist;
      const float pen_fh = (kForeR + kHandR) - seg_seg_dist(arm_pts[0][1], arm_pts[0][2], arm_pts[1][2], arm_pts[1][3]).dist;
      const float pen_hf = (kHandR + kForeR) - seg_seg_dist(arm_pts[0][2], arm_pts[0][3], arm_pts[1][1], arm_pts[1][2]).dist;
      const float pen_aa = std::max({pen_hh, pen_ff, pen_fh, pen_hf});
      if (pen_aa > 0.0008f) {
        const float sep = std::clamp(pen_aa * 175.0f, 1.0f, 14.0f);
        // Respect overhead orientation: when arms are raised overhead (flexX < -85 deg), opposite Z signs separate them!
        const float ov_sgn = (e[8][0] < -85.0f || e[9][0] < -85.0f) ? -1.0f : 1.0f;
        e[8][2]  = std::clamp(e[8][2]  + ov_sgn * sep * 0.45f, -55.0f, 165.0f);
        e[9][2]  = std::clamp(e[9][2]  - ov_sgn * sep * 0.45f, -165.0f, 55.0f);
        e[8][1]  = std::clamp(e[8][1]  + sep * 0.65f, rig.joints[8].rom_min_deg[1], rig.joints[8].rom_max_deg[1]);
        e[9][1]  = std::clamp(e[9][1]  - sep * 0.65f, rig.joints[9].rom_min_deg[1], rig.joints[9].rom_max_deg[1]);
        e[10][0] = std::clamp(e[10][0] - sep * 0.20f, rig.joints[10].rom_min_deg[0], rig.joints[10].rom_max_deg[0]);
        rep.deflected_arm_vs_arm = true;
        ++rep.contacts_resolved;
        any_pen = true;
      }
    }

    rep.iterations_used = iter + 1u;
    if (!any_pen) break;
  }

  eval_pose();
  audit_contacts(rep.residual_hits, rep.max_penetration_after_mm, rep.min_clearance_after_mm);
  return rep;
}

bool fill_named_body_pose(
    const std::string& preset_name,
    std::array<std::array<float, 3>, anatomy::kRigJointCount>& out_euler_deg,
    std::array<float, 3>& out_root_rot_deg) noexcept {
  for (auto& v : out_euler_deg) v = {0.0f, 0.0f, 0.0f};
  out_root_rot_deg = {0.0f, 0.0f, 0.0f};

  if (preset_name == "standing" || preset_name == "neutral") return true;
  if (preset_name == "standing_relaxed" || preset_name == "hannah_swimsuit_front") {
    // Natural relaxed upright studio stance matching `front_body_swimsuit_2k.png` 1:1.
    out_euler_deg[3]  = { 2.0f,   0.0f,  0.0f}; out_euler_deg[4]  = { 2.4f,   0.0f,  0.0f};
    out_euler_deg[6]  = { 0.0f,   0.0f, -1.6f}; out_euler_deg[7]  = { 0.0f,   0.0f,  1.6f};
    out_euler_deg[8]  = {-4.5f, -10.0f, -8.6f}; out_euler_deg[9]  = {-4.5f,  10.0f,  8.6f};
    out_euler_deg[10] = {-4.0f,   0.0f,  0.0f}; out_euler_deg[11] = {-4.0f,   0.0f,  0.0f};
    return true;
  }
  if (preset_name == "hannah_swimsuit_side_straps" || preset_name == "swimsuit_side_straps") {
    // Reference-locked side swimsuit pose (`left/right_side_body_swimsuit_full_leg_2k.png`):
    // smooth elbow bend (-118 deg, zero crease pinch), hands resting up at shoulder straps, staggered barefoot stance!
    out_euler_deg[3]  = {  1.5f,   0.0f,  0.0f}; out_euler_deg[4]  = {  1.5f,   0.0f,  0.0f};
    out_euler_deg[6]  = {  0.0f,   0.0f,  2.0f}; out_euler_deg[7]  = {  0.0f,   0.0f, -2.0f};
    out_euler_deg[8]  = {-12.0f, -24.0f,  6.0f}; out_euler_deg[9]  = {-12.0f,  24.0f, -6.0f};
    out_euler_deg[10] = {-118.0f,  0.0f,  0.0f}; out_euler_deg[11] = {-118.0f,  0.0f,  0.0f};
    out_euler_deg[12] = {-10.0f,   0.0f,  0.0f}; out_euler_deg[13] = {-10.0f,   0.0f,  0.0f};
    out_euler_deg[14] = {  2.0f,   2.0f,  1.2f}; out_euler_deg[15] = { -6.5f,  -2.0f, -1.2f};
    out_euler_deg[16] = {  3.0f,   0.0f,  0.0f}; out_euler_deg[17] = {  6.5f,   0.0f,  0.0f};
    out_euler_deg[18] = { -5.0f,   0.0f,  0.0f};
    return true;
  }
  if (preset_name == "hannah_swimsuit_back_hands_front" || preset_name == "swimsuit_back") {
    // Reference-locked back swimsuit pose (`back_body_swimsuit_2k.png`): elbows hugging waist,
    // forearms tapering softly forward in front of lower pelvis, exposing full racerback & glutes!
    out_euler_deg[3]  = {  1.5f,   0.0f,  0.0f}; out_euler_deg[4]  = {  1.5f,   0.0f,  0.0f};
    out_euler_deg[6]  = {  0.0f,   0.0f, -1.5f}; out_euler_deg[7]  = {  0.0f,   0.0f,  1.5f};
    out_euler_deg[8]  = {  2.0f, -32.0f,  2.5f}; out_euler_deg[9]  = {  2.0f,  32.0f, -2.5f};
    out_euler_deg[10] = {-50.0f,   0.0f,  0.0f}; out_euler_deg[11] = {-50.0f,   0.0f,  0.0f};
    out_euler_deg[14] = {  0.0f,   5.0f,  1.2f}; out_euler_deg[15] = {  0.0f,  -5.0f, -1.2f};
    return true;
  }
  if (preset_name == "hannah_vertical_split" || preset_name == "vertical_split") {
    // CoM-balanced single-leg vertical split: organic trunk fold (~16 mm chest clearance), distributed cervical
    // extension, level sole (0 deg tilt), flush ankle grasp, and graceful moderated-hinge en-pointe foot.
    out_root_rot_deg  = {143.66f,   0.00f,  -1.50f};
    out_euler_deg[1]  = {  3.00f,   0.00f,  -0.80f}; out_euler_deg[2]  = {-22.53f,   0.00f,  -1.02f};
    out_euler_deg[3]  = {-57.69f,   0.00f,   0.82f}; out_euler_deg[4]  = {-22.44f,   0.00f,   0.54f};
    out_euler_deg[6]  = { -4.00f,  10.00f,   4.00f}; out_euler_deg[7]  = { -4.00f, -10.00f,  -4.00f};
    out_euler_deg[8]  = {-54.90f, -23.50f,  -7.10f}; out_euler_deg[9]  = {-51.30f,  25.00f,  11.20f};
    out_euler_deg[10] = {-34.40f,  -2.60f,   0.00f}; out_euler_deg[11] = {-39.40f,  -6.00f,   0.00f};
    out_euler_deg[12] = { 23.80f,  -0.20f,   6.30f}; out_euler_deg[13] = { 23.10f,   1.30f, -14.30f};
    out_euler_deg[14] = {-148.46f, -3.96f,   5.05f}; out_euler_deg[15] = { 34.52f,  -8.45f,  -0.58f};
    out_euler_deg[17] = {  0.00f,   0.00f,   0.00f};
    out_euler_deg[18] = {  6.46f,  -0.72f,   6.36f}; out_euler_deg[19] = { 46.00f,   0.00f,   0.00f};
    return true;
  }
  if (preset_name == "squat" || preset_name == "ergonomic_squat") {
    out_root_rot_deg = {18.0f, 0.0f, 0.0f};
    out_euler_deg[1]  = {18.0f, 0.0f, 0.0f};
    out_euler_deg[2]  = {12.0f, 0.0f, 0.0f};
    out_euler_deg[3]  = {-15.0f, 0.0f, 0.0f};
    out_euler_deg[4]  = {-10.0f, 0.0f, 0.0f};
    // Deliberately narrow arms to stress-test thigh collision deflection!
    out_euler_deg[8]  = {-54.0f, -12.0f, -6.0f};
    out_euler_deg[9]  = {-54.0f,  12.0f,  6.0f};
    out_euler_deg[10] = {-48.0f, 0.0f, 0.0f};
    out_euler_deg[11] = {-48.0f, 0.0f, 0.0f};
    out_euler_deg[14] = {-94.0f,  18.0f,  16.0f};
    out_euler_deg[15] = {-94.0f, -18.0f, -16.0f};
    out_euler_deg[16] = {100.0f, 0.0f, 0.0f};
    out_euler_deg[17] = {100.0f, 0.0f, 0.0f};
    out_euler_deg[18] = {-22.0f, 0.0f, 0.0f};
    out_euler_deg[19] = {-22.0f, 0.0f, 0.0f};
    return true;
  }
  if (preset_name == "overhead_reach" || preset_name == "overhead") {
    // Physiological 2:1 Scapulohumeral Rhythm overhead reach (~24 deg clavicle/scapula upward rotation +
    // ~136 deg glenohumeral elevation + external rotation clearance; 100% symmetric cranium parting for Female & Male!)
    out_euler_deg[6]  = {-18.0f, 0.0f,  24.0f};
    out_euler_deg[7]  = {-18.0f, 0.0f, -24.0f};
    out_euler_deg[8]  = {-136.0f,  12.0f,   8.0f};
    out_euler_deg[9]  = {-136.0f, -12.0f,  -8.0f};
    out_euler_deg[10] = {-12.0f, 0.0f, 0.0f};
    out_euler_deg[11] = {-12.0f, 0.0f, 0.0f};
    return true;
  }
  if (preset_name == "spine_twist" || preset_name == "twist") {
    // Full physiological trunk + cervical twist distributed smoothly across 24 vertebrae!
    out_euler_deg[1]  = {2.0f,  18.0f,  4.0f};
    out_euler_deg[2]  = {4.0f,  34.0f,  6.0f};
    out_euler_deg[3]  = {0.0f,  22.0f,  3.0f};
    out_euler_deg[4]  = {0.0f,  18.0f,  0.0f};
    out_euler_deg[8]  = {-18.0f, -10.0f,  16.0f};
    out_euler_deg[9]  = { 14.0f,  10.0f, -16.0f};
    out_euler_deg[10] = {-28.0f, 0.0f, 0.0f};
    out_euler_deg[11] = {-22.0f, 0.0f, 0.0f};
    return true;
  }
  if (preset_name == "sitting" || preset_name == "sit_chair") {
    out_root_rot_deg = {-6.0f, 0.0f, 0.0f};
    out_euler_deg[1]  = {10.0f, 0.0f, 0.0f};
    out_euler_deg[2]  = { 6.0f, 0.0f, 0.0f};
    out_euler_deg[3]  = {-4.0f, 0.0f, 0.0f};
    out_euler_deg[8]  = {-26.0f, -24.0f,  8.0f};
    out_euler_deg[9]  = {-26.0f,  24.0f, -8.0f};
    out_euler_deg[10] = {-64.0f, 0.0f, 0.0f};
    out_euler_deg[11] = {-64.0f, 0.0f, 0.0f};
    out_euler_deg[14] = {-88.0f,  6.0f,  8.0f};
    out_euler_deg[15] = {-88.0f, -6.0f, -8.0f};
    out_euler_deg[16] = { 86.0f, 0.0f, 0.0f};
    out_euler_deg[17] = { 86.0f, 0.0f, 0.0f};
    return true;
  }
  if (preset_name == "running" || preset_name == "running_stride" || preset_name == "stride" ||
      preset_name == "walk_stride" || preset_name == "trail_run") {
    // Dynamic contralateral gait propulsion: right hip flexed forward, left hip extended back, counter-swinging arms!
    out_root_rot_deg = {10.0f, -6.0f, 0.0f};
    out_euler_deg[1]  = {6.0f,  -8.0f,  2.0f};
    out_euler_deg[2]  = {6.0f, -12.0f,  2.0f};
    out_euler_deg[3]  = {-8.0f,  8.0f,  0.0f};
    out_euler_deg[4]  = {-4.0f,  6.0f,  0.0f};
    out_euler_deg[8]  = {-48.0f, -10.0f,  10.0f};  // Left arm forward swing
    out_euler_deg[9]  = { 38.0f,   8.0f, -12.0f};  // Right arm back swing
    out_euler_deg[10] = {-86.0f,   0.0f,   0.0f};
    out_euler_deg[11] = {-74.0f,   0.0f,   0.0f};
    out_euler_deg[14] = { 24.0f,   0.0f,   4.0f};  // Left hip trailing extension
    out_euler_deg[15] = {-56.0f,   0.0f,  -4.0f};  // Right hip leading flexion
    out_euler_deg[16] = { 52.0f,   0.0f,   0.0f};  // Left knee drive
    out_euler_deg[17] = { 62.0f,   0.0f,   0.0f};  // Right knee flexion
    out_euler_deg[18] = { 26.0f,   0.0f,   0.0f};  // Left plantarflexion push-off
    out_euler_deg[19] = {-12.0f,   0.0f,   0.0f};  // Right dorsiflexion swing
    return true;
  }
  if (preset_name == "bicep_curl" || preset_name == "bicep_flex" || preset_name == "athletic_flex") {
    // Classic double-biceps / concentric elbow flexion pose (tests deltoid, biceps, brachialis, forearm wrap!)
    out_euler_deg[1]  = {-3.0f, 0.0f, 0.0f};
    out_euler_deg[2]  = {-4.0f, 0.0f, 0.0f};
    out_euler_deg[6]  = {0.0f, 0.0f,  16.0f};
    out_euler_deg[7]  = {0.0f, 0.0f, -16.0f};
    out_euler_deg[8]  = {-18.0f, -12.0f,  58.0f};  // Physiological 2:1 abducted shoulders
    out_euler_deg[9]  = {-18.0f,  12.0f, -58.0f};
    out_euler_deg[10] = {-104.0f, 0.0f,   0.0f};   // Deep elbow flexion
    out_euler_deg[11] = {-104.0f, 0.0f,   0.0f};
    out_euler_deg[14] = {-6.0f,  8.0f,  6.0f};
    out_euler_deg[15] = {-6.0f, -8.0f, -6.0f};
    out_euler_deg[16] = {10.0f,  0.0f,  0.0f};
    out_euler_deg[17] = {10.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "standing_abducted" || preset_name == "perineal_exam") {
    // Upright standing posture with gentle 19 deg bilateral hip abduction for unobstructed clinical perineal inspection!
    out_euler_deg[8]  = { 0.0f,  0.0f,  12.0f};
    out_euler_deg[9]  = { 0.0f,  0.0f, -12.0f};
    out_euler_deg[14] = {-4.0f,  8.0f,  19.0f};
    out_euler_deg[15] = {-4.0f, -8.0f, -19.0f};
    out_euler_deg[16] = { 4.0f,  0.0f,   0.0f};
    out_euler_deg[17] = { 4.0f,  0.0f,   0.0f};
    return true;
  }
  if (preset_name == "lithotomy" || preset_name == "pelvic_floor") {
    // Clinical supine/reclined lithotomy posture for unobstructed Pelvic Floor (Levator ani / Perineum) inspection!
    out_root_rot_deg  = {-76.0f, 0.0f, 0.0f};
    out_euler_deg[1]  = {6.0f, 0.0f, 0.0f};
    out_euler_deg[2]  = {4.0f, 0.0f, 0.0f};
    out_euler_deg[3]  = {8.0f, 0.0f, 0.0f};
    out_euler_deg[8]  = {12.0f,  10.0f,  24.0f};
    out_euler_deg[9]  = {12.0f, -10.0f, -24.0f};
    out_euler_deg[10] = {-24.0f, 0.0f, 0.0f};
    out_euler_deg[11] = {-24.0f, 0.0f, 0.0f};
    out_euler_deg[14] = {-82.0f,  26.0f,  38.0f};  // Wide bilateral hip flexion + abduction + external rotation
    out_euler_deg[15] = {-82.0f, -26.0f, -38.0f};
    out_euler_deg[16] = { 92.0f, 0.0f, 0.0f};
    out_euler_deg[17] = { 92.0f, 0.0f, 0.0f};
    out_euler_deg[18] = { 12.0f, 0.0f, 0.0f};
    out_euler_deg[19] = { 12.0f, 0.0f, 0.0f};
    return true;
  }
  if (preset_name == "lunge" || preset_name == "split_lunge") {
    // Deep athletic split lunge testing asymmetric hip flexion/extension, glute stretch & quadriceps drive!
    out_root_rot_deg  = {10.0f, 0.0f, 0.0f};
    out_euler_deg[1]  = {-4.0f, 0.0f, 0.0f};
    out_euler_deg[2]  = {-4.0f, 0.0f, 0.0f};
    out_euler_deg[8]  = {-34.0f, -8.0f,  14.0f};
    out_euler_deg[9]  = { 24.0f,  8.0f, -14.0f};
    out_euler_deg[10] = {-68.0f, 0.0f, 0.0f};
    out_euler_deg[11] = {-56.0f, 0.0f, 0.0f};
    out_euler_deg[14] = {-84.0f,  6.0f,  6.0f};   // Left leading thigh flexed
    out_euler_deg[15] = { 26.0f, -4.0f, -6.0f};   // Right trailing thigh extended
    out_euler_deg[16] = { 88.0f, 0.0f, 0.0f};
    out_euler_deg[17] = { 54.0f, 0.0f, 0.0f};
    out_euler_deg[18] = {-10.0f, 0.0f, 0.0f};
    out_euler_deg[19] = { 28.0f, 0.0f, 0.0f};
    return true;
  }
  if (preset_name == "bridge" || preset_name == "glute_bridge") {
    // Supine posterior-chain hip bridge testing gluteal/hamstring engagement & lumbar/pelvic floor visibility!
    out_root_rot_deg  = {-70.0f, 0.0f, 0.0f};
    out_euler_deg[1]  = {-12.0f, 0.0f, 0.0f};
    out_euler_deg[2]  = {-12.0f, 0.0f, 0.0f};
    out_euler_deg[3]  = { 14.0f, 0.0f, 0.0f};
    out_euler_deg[8]  = { 18.0f,  8.0f,  16.0f};
    out_euler_deg[9]  = { 18.0f, -8.0f, -16.0f};
    out_euler_deg[10] = {-14.0f, 0.0f, 0.0f};
    out_euler_deg[11] = {-14.0f, 0.0f, 0.0f};
    out_euler_deg[14] = {-12.0f,  8.0f,  12.0f};
    out_euler_deg[15] = {-12.0f, -8.0f, -12.0f};
    out_euler_deg[16] = { 96.0f, 0.0f, 0.0f};
    out_euler_deg[17] = { 96.0f, 0.0f, 0.0f};
    out_euler_deg[18] = {-18.0f, 0.0f, 0.0f};
    out_euler_deg[19] = {-18.0f, 0.0f, 0.0f};
    return true;
  }
  if (preset_name == "contrapposto_l" || preset_name == "contrapposto") {
    // Classic natural human contrapposto: weight shifted onto Left leg, gentle 3.5 deg pelvic tilt,
    // counter-tilted shoulders, softly bent right knee & relaxed elbows (eliminates stiff mannequin posture!)
    out_root_rot_deg  = { 1.5f,  4.0f, -3.5f};
    out_euler_deg[1]  = {-1.0f, -2.0f,  2.5f};
    out_euler_deg[2]  = { 1.5f, -3.5f,  3.0f};
    out_euler_deg[3]  = {-1.0f,  3.0f, -1.5f};
    out_euler_deg[4]  = { 1.0f,  5.0f, -2.0f};
    out_euler_deg[8]  = { 4.0f, -3.0f,  6.5f};
    out_euler_deg[9]  = {-5.0f,  4.0f, -7.5f};
    out_euler_deg[10] = {-14.0f, 0.0f,  0.0f};
    out_euler_deg[11] = {-18.0f, 0.0f,  0.0f};
    out_euler_deg[14] = { 1.0f,  2.0f,  3.5f};   // Left weight-bearing leg
    out_euler_deg[15] = {-10.0f,-8.0f, -5.5f};   // Right relaxed leg slightly forward & externally rotated
    out_euler_deg[16] = { 2.0f,  0.0f,  0.0f};
    out_euler_deg[17] = {15.0f,  0.0f,  0.0f};
    out_euler_deg[18] = {-1.0f,  0.0f,  0.0f};
    out_euler_deg[19] = {-5.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "contrapposto_r") {
    // Mirrored natural contrapposto: weight shifted onto Right leg
    out_root_rot_deg  = {  1.5f, -4.0f,  3.5f}; out_euler_deg[1]  = { -1.0f,  2.0f, -2.5f};
    out_euler_deg[2]  = {  1.5f,  3.5f, -3.0f}; out_euler_deg[3]  = { -1.0f, -3.0f,  1.5f};
    out_euler_deg[4]  = {  1.0f, -5.0f,  2.0f}; out_euler_deg[8]  = { -5.0f, -4.0f,  7.5f};
    out_euler_deg[9]  = {  4.0f,  3.0f, -6.5f}; out_euler_deg[10] = {-18.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-14.0f,  0.0f,  0.0f}; out_euler_deg[14] = {-10.0f,  8.0f,  5.5f};
    out_euler_deg[15] = {  1.0f, -2.0f, -3.5f}; out_euler_deg[16] = { 15.0f,  0.0f,  0.0f};
    out_euler_deg[17] = {  2.0f,  0.0f,  0.0f}; out_euler_deg[18] = { -5.0f,  0.0f,  0.0f};
    out_euler_deg[19] = { -1.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "portrait_relaxed") {
    // Stage 4.38 Natural 35mm editorial frontal stance: relaxed adducted shoulders (eliminates stiff A-pose wings!),
    // subtle natural head/shoulder counter-turn, and relaxed asymmetric elbow flexion!
    out_root_rot_deg  = { 0.5f,  4.0f, -1.8f};
    out_euler_deg[1]  = { 0.0f, -2.0f,  1.4f};
    out_euler_deg[2]  = { 1.0f, -5.5f,  1.8f};
    out_euler_deg[3]  = {-1.5f,  4.5f, -1.6f};
    out_euler_deg[4]  = { 1.5f,  7.0f, -2.4f};
    out_euler_deg[8]  = { 3.5f, -3.0f, -3.5f};   // Naturally lowered arms hugging sides cleanly
    out_euler_deg[9]  = {-4.5f,  4.0f,  3.0f};
    out_euler_deg[10] = {-16.0f, 0.0f,  0.0f};
    out_euler_deg[11] = {-24.0f, 0.0f,  0.0f};
    out_euler_deg[14] = { 0.0f,  3.0f,  2.5f};
    out_euler_deg[15] = {-5.0f, -5.0f, -3.5f};
    out_euler_deg[16] = { 2.0f,  0.0f,  0.0f};
    out_euler_deg[17] = { 9.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "portrait_3q_l") {
    // Stage 4.38 Editorial 3/4 Portrait (Left shoulder angled forward, head counter-turned straight into lens!)
    out_root_rot_deg  = { 0.8f,  9.5f, -2.2f};
    out_euler_deg[1]  = {-0.5f,  2.5f,  1.8f};
    out_euler_deg[2]  = { 1.0f,  3.5f,  2.2f};
    out_euler_deg[3]  = {-1.5f, -6.5f, -1.8f};
    out_euler_deg[4]  = { 1.2f, -8.5f, -2.2f};
    out_euler_deg[8]  = {-6.0f, -4.0f, -3.0f};
    out_euler_deg[9]  = { 5.0f,  4.0f,  3.5f};
    out_euler_deg[10] = {-26.0f, 0.0f,  0.0f};
    out_euler_deg[11] = {-14.0f, 0.0f,  0.0f};
    out_euler_deg[14] = {-4.0f,  4.0f,  2.5f};
    out_euler_deg[15] = { 2.0f, -4.0f, -3.0f};
    out_euler_deg[16] = { 6.0f,  0.0f,  0.0f};
    out_euler_deg[17] = { 2.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "portrait_3q_r") {
    // Stage 4.38 Editorial 3/4 Portrait (Right shoulder angled forward, head counter-turned straight into lens!)
    out_root_rot_deg  = {  0.8f, -9.5f,  2.2f}; out_euler_deg[1]  = { -0.5f, -2.5f, -1.8f};
    out_euler_deg[2]  = {  1.0f, -3.5f, -2.2f}; out_euler_deg[3]  = { -1.5f,  6.5f,  1.8f};
    out_euler_deg[4]  = {  1.2f,  8.5f,  2.2f}; out_euler_deg[8]  = {  5.0f, -4.0f, -3.5f};
    out_euler_deg[9]  = { -6.0f,  4.0f,  3.0f}; out_euler_deg[10] = {-14.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-26.0f,  0.0f,  0.0f}; out_euler_deg[14] = {  2.0f,  4.0f,  3.0f};
    out_euler_deg[15] = { -4.0f, -4.0f, -2.5f}; out_euler_deg[16] = {  2.0f,  0.0f,  0.0f};
    out_euler_deg[17] = {  6.0f,  0.0f,  0.0f};
    return true;
  }
  if (fill_geriatric_90y_body_pose(preset_name, out_euler_deg, out_root_rot_deg)) {
    return true;
  }
  if (preset_name == "parkour_leap" || preset_name == "rooftop_leap") {
    // Phase C2 Dynamic Airborne Parkour Vault/Leap (#21 Kira): forward trunk lean, tucked trailing knee,
    // extended lead stride & counter-balancing arms!
    out_root_rot_deg  = {16.0f, -8.0f,  3.0f};
    out_euler_deg[1]  = {10.0f, -6.0f,  2.0f};
    out_euler_deg[2]  = { 8.0f,-10.0f,  2.0f};
    out_euler_deg[3]  = {-12.0f, 8.0f, -2.0f};
    out_euler_deg[4]  = { -6.0f, 8.0f, -2.0f};
    out_euler_deg[8]  = {-68.0f,-14.0f, 22.0f};
    out_euler_deg[9]  = { 32.0f, 16.0f,-28.0f};
    out_euler_deg[10] = {-74.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-52.0f,  0.0f,  0.0f};
    out_euler_deg[14] = {-76.0f,  6.0f,  8.0f};
    out_euler_deg[15] = { 24.0f, -4.0f, -6.0f};
    out_euler_deg[16] = { 88.0f,  0.0f,  0.0f};
    out_euler_deg[17] = {104.0f,  0.0f,  0.0f};
    out_euler_deg[18] = { 18.0f,  0.0f,  0.0f};
    out_euler_deg[19] = { 28.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "skate_carve" || preset_name == "skate_crouch") {
    // Phase C2 Deep Bowl-Carving Skateboard Crouch (#22 Kira): rotated athletic trunk, wide flexed knees,
    // outstretched balance arms & low center of gravity!
    out_root_rot_deg  = {14.0f, 22.0f, -6.0f};
    out_euler_deg[1]  = {12.0f,  8.0f,  3.0f};
    out_euler_deg[2]  = {10.0f, 12.0f,  4.0f};
    out_euler_deg[3]  = {-10.0f,-18.0f, 0.0f};
    out_euler_deg[4]  = { -6.0f,-20.0f, 0.0f};
    out_euler_deg[8]  = {-36.0f,-18.0f, 44.0f};
    out_euler_deg[9]  = { 14.0f, 18.0f,-38.0f};
    out_euler_deg[10] = {-38.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-44.0f,  0.0f,  0.0f};
    out_euler_deg[14] = {-62.0f, 16.0f, 18.0f};
    out_euler_deg[15] = {-56.0f,-18.0f,-16.0f};
    out_euler_deg[16] = { 74.0f,  0.0f,  0.0f};
    out_euler_deg[17] = { 68.0f,  0.0f,  0.0f};
    out_euler_deg[18] = {-18.0f,  0.0f,  0.0f};
    out_euler_deg[19] = {-16.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "sup_paddle" || preset_name == "paddleboard") {
    // Phase C2 Balanced Stand-Up Paddleboard Stance (#23 Kira): athletic micro-flexed knees & asymmetric paddle hold!
    out_root_rot_deg  = { 4.0f,  8.0f,  0.0f};
    out_euler_deg[1]  = { 3.0f,  6.0f,  0.0f};
    out_euler_deg[2]  = { 4.0f, 10.0f,  0.0f};
    out_euler_deg[3]  = {-4.0f, -8.0f,  0.0f};
    out_euler_deg[8]  = {-64.0f,-18.0f, 16.0f};  // Upper T-grip hand raised
    out_euler_deg[9]  = {-28.0f, 16.0f,-10.0f};  // Lower shaft pull hand
    out_euler_deg[10] = {-42.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-34.0f,  0.0f,  0.0f};
    out_euler_deg[14] = {-12.0f,  8.0f, 10.0f};
    out_euler_deg[15] = {-12.0f, -8.0f,-10.0f};
    out_euler_deg[16] = { 16.0f,  0.0f,  0.0f};
    out_euler_deg[17] = { 16.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "sofa_lounge" || preset_name == "casual_seated") {
    // Phase C2 Relaxed Asymmetric Seated Lounge (#24 Kira): reclined lumbar, one knee tucked, one leg relaxed!
    out_root_rot_deg  = {-16.0f,  6.0f, -3.0f};
    out_euler_deg[1]  = {  8.0f, -4.0f,  2.0f};
    out_euler_deg[2]  = {  6.0f, -4.0f,  2.0f};
    out_euler_deg[3]  = { -4.0f,  4.0f, -2.0f};
    out_euler_deg[8]  = {-18.0f,-16.0f, 18.0f};
    out_euler_deg[9]  = {-24.0f, 18.0f,-14.0f};
    out_euler_deg[10] = {-44.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-58.0f,  0.0f,  0.0f};
    out_euler_deg[14] = {-96.0f, 18.0f, 22.0f};  // Left leg tucked comfortably
    out_euler_deg[15] = {-68.0f,-10.0f,-12.0f};  // Right leg extended
    out_euler_deg[16] = {112.0f,  0.0f,  0.0f};
    out_euler_deg[17] = { 62.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "climb_reach" || preset_name == "climbing") {
    // Phase C2 Steep Rock-Face Climbing Stance (#16 Lina): high hip step + reaching forward/upward!
    out_root_rot_deg  = {12.0f, -14.0f, 4.0f};
    out_euler_deg[1]  = { 6.0f,  -6.0f,-2.0f};
    out_euler_deg[2]  = { 4.0f,  -8.0f,-2.0f};
    out_euler_deg[3]  = {-8.0f,  12.0f, 0.0f};
    out_euler_deg[8]  = {-112.0f,-14.0f, 18.0f}; // High left hand reach onto rock/Meshtastic node
    out_euler_deg[9]  = { -52.0f, 18.0f,-16.0f}; // Stabilizing right hand hold
    out_euler_deg[10] = { -32.0f,  0.0f,  0.0f};
    out_euler_deg[11] = { -78.0f,  0.0f,  0.0f};
    out_euler_deg[14] = { -68.0f, 22.0f, 22.0f}; // High left footholds
    out_euler_deg[15] = { -16.0f,-12.0f,-10.0f};
    out_euler_deg[16] = {  86.0f,  0.0f,  0.0f};
    out_euler_deg[17] = {  24.0f,  0.0f,  0.0f};
    return true;
  }
  if (preset_name == "lukas_courtyard_clipboard" || preset_name == "lukas_ref" || preset_name == "lukas_courtyard") {
    // Reference Photo 1 (#01 Lukas Weber): upright courtyard stance, poised head turn toward viewer's right (+X)
    // with level-tucked chin (+3.8 deg hides staring nostrils!), right elbow bent ~68 deg cradling birch map clipboard!
    out_root_rot_deg  = { 0.4f, -5.5f,  0.8f};
    out_euler_deg[1]  = { 0.0f,  1.2f, -0.5f};
    out_euler_deg[2]  = { 0.5f,  2.0f, -0.6f};
    out_euler_deg[3]  = { 1.8f,  3.5f, -0.4f};
    out_euler_deg[4]  = { 2.0f,  7.5f, -0.6f};
    out_euler_deg[8]  = { 2.0f, -2.0f, -4.5f};   // Left arm (viewer's RIGHT) relaxed naturally beside hip radio
    out_euler_deg[9]  = {-12.0f, 18.0f, -2.0f};  // Right upper arm (viewer's LEFT) angled cleanly forward
    out_euler_deg[10] = {-10.0f, 0.0f,   0.0f};
    out_euler_deg[11] = {-68.0f, 0.0f,   0.0f};  // Right elbow flexed across waist/lower chest holding birch clipboard
    out_euler_deg[14] = { 0.0f,  2.0f,   1.5f};
    out_euler_deg[15] = {-2.5f, -3.5f,  -2.0f};
    out_euler_deg[16] = { 1.5f,  0.0f,   0.0f};
    out_euler_deg[17] = { 4.5f,  0.0f,   0.0f};
    return true;
  }
  if (preset_name == "hannah_clinic_hip_clipboard" || preset_name == "hannah_ref1" || preset_name == "hannah_hip") {
    // Reference Photo 2 (#07 Hannah Moeller #1) & 1:1 2K macro: calm frontal infirmary stance, poised level gaze
    // (0.3 deg roll, -1.5 deg yaw, +2.6 deg subtle chin tuck -- eliminates the -4.6 mm crooked eye tilt!),
    // right arm relaxed along hip beside blue nitrile gloves, left arm cradling aluminum clipboard!
    out_root_rot_deg  = { 0.3f,  0.5f, -0.3f};
    out_euler_deg[1]  = { 0.0f, -0.3f,  0.2f};
    out_euler_deg[2]  = { 0.3f, -0.3f,  0.2f};
    out_euler_deg[3]  = { 1.0f, -0.5f,  0.1f};
    out_euler_deg[4]  = { 1.0f, -0.9f,  0.1f};
    out_euler_deg[8]  = { -4.0f, -8.0f,   4.0f};  // Left arm (viewer's RIGHT) tucked cleanly inside 3:4 frame
    out_euler_deg[9]  = {  2.0f,  0.0f,  -2.0f};  // Right arm (viewer's LEFT) naturally draped straight down by hip!
    out_euler_deg[10] = {-16.0f,  0.0f,   0.0f};
    out_euler_deg[11] = {  0.0f,  0.0f,   0.0f};
    out_euler_deg[14] = { 0.0f,  2.0f,   1.5f};
    out_euler_deg[15] = {-2.0f, -2.5f,  -1.8f};
    out_euler_deg[16] = { 1.5f,  0.0f,   0.0f};
    out_euler_deg[17] = { 3.5f,  0.0f,   0.0f};
    return true;
  }
  if (preset_name == "hannah_clinic_chest_clipboard" || preset_name == "hannah_ref2" || preset_name == "hannah_chest") {
    // Reference Photo 3 (#07 Hannah Moeller #2): calm frontal infirmary stance, poised level chin tuck (+5.6 deg),
    // both forearms brought neatly inward so right & left fingers clasp cleanly onto tilted brushed-aluminum clipboard!
    out_root_rot_deg  = { 0.4f,  0.0f,  0.0f};
    out_euler_deg[1]  = { 0.0f,  0.0f,  0.0f};
    out_euler_deg[2]  = { 0.5f,  0.0f,  0.0f};
    out_euler_deg[3]  = { 2.6f,  0.0f,  0.0f};
    out_euler_deg[4]  = { 3.0f,  0.0f,  0.0f};
    out_euler_deg[8]  = {-10.0f,-36.0f,  4.0f};  // Left upper arm gently adducted to clasp tilted clipboard bottom edge
    out_euler_deg[9]  = {-10.0f, 34.0f, -4.0f};  // Right upper arm cradling left rim of tilted aluminum clipboard
    out_euler_deg[10] = {-62.0f,  0.0f,  0.0f};  // Left forearm seated naturally along bottom-center clipboard rim
    out_euler_deg[11] = {-64.0f,  0.0f,  0.0f};  // Right forearm cradling left side of clipboard (Ref 3!)
    out_euler_deg[14] = { 0.0f,  1.5f,   1.2f};
    out_euler_deg[15] = { 0.0f, -1.5f,  -1.2f};
    out_euler_deg[16] = { 1.5f,  0.0f,   0.0f};
    out_euler_deg[17] = { 1.5f,  0.0f,   0.0f};
    return true;
  }
  if (preset_name == "kira_skatepark_portrait" || preset_name == "kira_ref1" || preset_name == "kira_portrait") {
    // Phase K4 (#29 Kira Neumann Main Concept Contrapposto Skater Stance!):
    // Warm buoyant head tilt (~ -5.2 deg roll), left elbow casually bent outward tucking hand into left denim pocket,
    // right arm relaxed by hip & walkie-talkie, right knee casually bent over popped skateboard tail!
    out_root_rot_deg  = { 0.5f, -4.5f,  3.8f};
    out_euler_deg[1]  = { 0.0f,  0.5f, -2.0f};
    out_euler_deg[2]  = { 0.4f,  0.8f, -1.8f};
    out_euler_deg[3]  = { 0.5f,  0.6f, -1.8f};
    out_euler_deg[4]  = { 0.7f,  1.2f, -2.6f};
    out_euler_deg[8]  = {  4.0f,-34.0f,-24.0f};  // Phase K17 Left elbow winged casually out, hand tucked flush at left denim front pocket!
    out_euler_deg[9]  = {  2.0f,  4.0f,  5.0f};  // Right arm hanging relaxed along hip & clipped walkie-talkie
    out_euler_deg[10] = {-46.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-10.0f,  0.0f,  0.0f};
    out_euler_deg[14] = { -1.5f,  2.5f, -2.8f};
    out_euler_deg[15] = {-36.0f, 18.0f,-20.0f};  // Phase K17 True Ref 1 abducted contrapposto skater knee over skateboard tail!
    out_euler_deg[16] = {  2.0f,  0.0f,  0.0f};
    out_euler_deg[17] = { 56.0f,  0.0f, 12.0f};
    return true;
  }
  if (preset_name == "parkinson_stooped" || preset_name == "parkinson") {
    // Stage 4.31 Hoehn-Yahr Stage 3-4 Parkinson's stooped posture (camptocormia + flexed elbows/knees + adducted arms)
    out_root_rot_deg  = {-4.0f, 0.0f,  0.0f};
    out_euler_deg[1]  = { 8.5f, 0.0f,  0.0f};
    out_euler_deg[2]  = {22.0f, 0.0f,  0.0f};
    out_euler_deg[3]  = { 9.5f, 0.0f,  0.0f};
    out_euler_deg[4]  = {-26.0f, 0.0f, 0.0f};
    out_euler_deg[8]  = {-14.0f, -8.0f,  4.0f};
    out_euler_deg[9]  = {-14.0f,  8.0f, -4.0f};
    out_euler_deg[10] = {-34.0f,  0.0f,  0.0f};
    out_euler_deg[11] = {-32.0f,  0.0f,  0.0f};
    out_euler_deg[14] = {-7.5f,   2.0f,  1.5f};
    out_euler_deg[15] = {-7.5f,  -2.0f, -1.5f};
    out_euler_deg[16] = {12.5f,   0.0f,  0.0f};
    out_euler_deg[17] = {12.5f,   0.0f,  0.0f};
    out_euler_deg[18] = {-5.0f,   0.0f,  0.0f};
    out_euler_deg[19] = {-5.0f,   0.0f,  0.0f};
    return true;
  }
  return false;
}

void apply_posed_kinematics_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const anatomy::SkeletonRig& rig,
    const std::array<std::array<float, 3>, anatomy::kRigJointCount>& e,
    const std::array<float, 3>& root_rot_deg,
    bool snap_to_floor,
    const BodyGenome* genome_opt) {
  // Ensure continuous harmonic joint weights across Torso/Limbs/Hands/Feet/Neck seams before DQS skinning!
  anatomy::smooth_body_skin_weights(skel, rig);

  std::array<Mat4, anatomy::kRigJointCount> jmats{};
  Spine24Solution sp{};
  compute_full_rig_and_spine_matrices(rig, e, root_rot_deg, {0.0f, 0.0f, 0.0f}, jmats, sp, genome_opt);

  // Patellofemoral tracking (62% of knee flexion around bicondylar axis)
  auto build_pat_mat = [&](size_t j_thigh, size_t j_knee) -> Mat4 {
    const float flex = e[j_knee][0];
    if (std::fabs(flex) < 0.25f) return jmats[j_thigh];
    const auto& pk = rig.joints[j_knee].pivot;
    const float cz = 0.0024f * std::sin(std::clamp(flex * kDeg2Rad, 0.0f, kPi));
    const Mat4 loc = mat4_mul(mat4_trans(pk[0], pk[1], pk[2] + cz),
                              mat4_mul(mat4_euler_xyz(flex * 0.44f, 0.0f, 0.0f),
                                       mat4_trans(-pk[0], -pk[1], -pk[2])));
    return mat4_mul(jmats[j_thigh], loc);
  };
  const Mat4 pat_l = build_pat_mat(14u, 16u);
  const Mat4 pat_r = build_pat_mat(15u, 17u);

  // Measure exact rest Patella centroids so anterior knee extensor tendons (`PatellarTendon` + distal
  // `Quadriceps`) track `pat_l`/`pat_r` cleanly across 90-100 deg seated/squat flexion (zero detachment!)
  V3 pat_c_l{rig.joints[16].pivot[0], rig.joints[16].pivot[1] + 0.018f, rig.joints[16].pivot[2] + 0.044f};
  V3 pat_c_r{rig.joints[17].pivot[0], rig.joints[17].pivot[1] + 0.018f, rig.joints[17].pivot[2] + 0.044f};
  for (const auto& pt : skel.parts) {
    if ((pt.name == "Patella_L" || pt.name == "Patella_R") && pt.positions.size() >= 9u) {
      double sx = 0.0, sy = 0.0, sz = 0.0;
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        sx += pt.positions[i * 3u]; sy += pt.positions[i * 3u + 1u]; sz += pt.positions[i * 3u + 2u];
      }
      const V3 c{static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
      if (pt.name == "Patella_L") pat_c_l = c; else pat_c_r = c;
    }
  }
  auto smooth01_f = [](float e0, float e1, float x) -> float {
    const float t = std::clamp((x - e0) / std::max(1e-4f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  };

  const float yL = rig.joints[1].pivot[1];
  const float yT = rig.joints[2].pivot[1];
  const float yC = rig.joints[3].pivot[1];
  const float yH = rig.joints[4].pivot[1];
  const float zSpine = rig.joints[2].pivot[2];

  auto sample_spine_mat_by_y = [&](float y, float z, bool is_anterior_coupled) -> Mat4 {
    float ye = y;
    if (is_anterior_coupled && z > zSpine + 0.015f) {
      const float top_fade = 1.0f - smooth01_f(yC - 0.085f, yC - 0.015f, y);
      const float bot_fade = smooth01_f(yL - 0.035f, yL + 0.025f, y);
      ye = std::min(yC - 0.008f, y + std::clamp((z - zSpine) * 0.28f, 0.0f, 0.085f) * top_fade * bot_fade);
    }
    if (ye < yL) return blend_rigid_mat4(jmats[0], sp.segments[0].world_mat, smooth01_f(yL - 0.032f, yL, ye));
    float sf = 0.0f;
    if (ye <= yT) sf = std::clamp((ye - yL) / std::max(0.02f, yT - yL), 0.0f, 1.0f) * 5.0f;
    else if (ye <= yC) sf = 5.0f + std::clamp((ye - yT) / std::max(0.02f, yC - yT), 0.0f, 1.0f) * 12.0f;
    else sf = 17.0f + std::clamp((ye - yC) / std::max(0.02f, yH - yC), 0.0f, 1.0f) * 6.0f;
    const int i0 = std::clamp(static_cast<int>(std::floor(sf)), 0, static_cast<int>(kMobileVertebraCount) - 2);
    return blend_rigid_mat4(sp.segments[static_cast<size_t>(i0)].world_mat,
                            sp.segments[static_cast<size_t>(i0 + 1)].world_mat,
                            std::clamp(sf - static_cast<float>(i0), 0.0f, 1.0f));
  };

  const V3 head_up_chk = norm3(xform_dir(jmats[4], {0.0f, 1.0f, 0.0f}));
  const V3 thx_up_chk = norm3(xform_dir(jmats[2], {0.0f, 1.0f, 0.0f}));
  const bool need_hair_drape = (head_up_chk.y < 0.92f || thx_up_chk.y < 0.35f);
  anatomy::ProceduralBoneMesh rest_scalp_snap{};
  if (need_hair_drape) {
    for (const auto& pt : skel.parts) {
      if (pt.name == "Hair_Scalp" && (!pt.hair_curves.empty() || !pt.positions.empty())) {
        rest_scalp_snap = pt;
        break;
      }
    }
  }

  std::atomic<float> min_y_a{1e9f};
  auto merge_min_y = [&](float v) noexcept {
    float cur = min_y_a.load(std::memory_order_relaxed);
    while (v < cur && !min_y_a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
  };
  for (auto& part : skel.parts) {
    const size_t nv = part.positions.size() / 3u;
    if (nv == 0u && part.hair_curves.empty()) continue;
    const bool has_n = (part.normals.size() == nv * 3u);
    const bool has_fib = (part.vertex_fiber_oct.size() == nv * 2u);
    const bool has_jid = (part.vertex_joint_id.size() == nv);
    const bool has_lbs = (has_jid && part.vertex_joint_id_b.size() == nv && part.vertex_joint_w_a.size() == nv);
    const int exact_v = parse_vertebra_index(part.name);
    const int exact_rib_v = parse_rib_vertebra_index(part.name);
    const bool is_pat_l = (part.name == "Patella_L");
    const bool is_pat_r = (part.name == "Patella_R");
    const bool is_sternum_cc = (part.name == "Sternum" || part.name == "XiphoidProcess" ||
                                part.name == "HyalineCostalCartilages20");
    const bool is_spline_part = (part.name == "IntervertebralDiscs23" ||
                                 part.name == "Ligaments_SpineAxial" || is_sternum_cc);
    const uint8_t def_jid = static_cast<uint8_t>(anatomy::classify_bone_joint(part.name));

    const bool is_soft_part = (part.name.rfind("Skin_", 0) == 0 || part.name.rfind("Adipose_", 0) == 0 ||
                               part.name.rfind("Muscles_", 0) == 0 || part.name.rfind("Clothing_", 0) == 0);
    auto mat_for_joint = [&](uint8_t jid, const V3& pt) -> Mat4 {
      const uint8_t cj = std::min<uint8_t>(jid, anatomy::kRigJointCount - 1u);
      if (cj >= 1u && cj <= 3u) return sample_spine_mat_by_y(pt.y, pt.z, cj == 1u || cj == 2u);
      if (is_soft_part && (cj == 10u || cj == 11u) && std::fabs(e[cj][1]) > 0.5f) {
        return eval_progressive_forearm_mat(rig, jmats, e, cj, {pt.x, pt.y, pt.z});
      }
      return jmats[cj];
    };

    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      float loc_min_y = 1e9f;
      for (size_t i = vb; i < ve; ++i) {
        const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
        Mat4 m;
        if (exact_v >= 0) {
          m = sp.segments[static_cast<size_t>(exact_v)].world_mat;
        } else if (exact_rib_v >= 0) {
          m = sp.segments[static_cast<size_t>(exact_rib_v)].world_mat;
        } else if (is_pat_l) {
          m = pat_l;
        } else if (is_pat_r) {
          m = pat_r;
        } else if (is_spline_part) {
          m = sample_spine_mat_by_y(p.y, p.z, is_sternum_cc);
        } else if (has_lbs) {
          const uint8_t ja = part.vertex_joint_id[i];
          const uint8_t jb = part.vertex_joint_id_b[i];
          const float wa = std::clamp(part.vertex_joint_w_a[i], 0.0f, 1.0f);

          // Exact Patellofemoral Tracking for Anterior Knee Extensor Mechanism (`PatellarTendon` + distal
          // `Quadriceps` in `Muscles_HipThigh`): tracks `Thigh -> Patella -> LowerLeg` smoothly so bent knees
          // at 90-100 deg never detach the patellar tendon or overlap chaotic layers behind the patella!
          const bool is_knee_l = (ja == 14u && jb == 16u) || (ja == 16u && jb == 14u) ||
                                 (ja == 14u && ja == jb && p.y < pat_c_l.y + 0.075f && p.y > pat_c_l.y - 0.075f && p.x > 0.0f);
          const bool is_knee_r = (ja == 15u && jb == 17u) || (ja == 17u && jb == 15u) ||
                                 (ja == 15u && ja == jb && p.y < pat_c_r.y + 0.075f && p.y > pat_c_r.y - 0.075f && p.x < 0.0f);
          if (part.name == "Muscles_HipThigh" && (is_knee_l || is_knee_r)) {
            const bool is_l = is_knee_l;
            const float kflex = std::fabs(e[is_l ? 16u : 17u][0]);
            const V3& pk = is_l ? V3{rig.joints[16].pivot[0], rig.joints[16].pivot[1], rig.joints[16].pivot[2]}
                                : V3{rig.joints[17].pivot[0], rig.joints[17].pivot[1], rig.joints[17].pivot[2]};
            const V3& pc = is_l ? pat_c_l : pat_c_r;
            if (kflex > 3.0f && p.z > pk.z + 0.008f && std::fabs(p.y - pc.y) < 0.095f && std::fabs(p.x - pc.x) < 0.055f) {
              const Mat4& m_th = jmats[is_l ? 14u : 15u];
              const Mat4& m_lg = jmats[is_l ? 16u : 17u];
              const Mat4& m_pt = is_l ? pat_l : pat_r;
              const V3 n_in = has_n ? V3{part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]} : V3{0.0f, 1.0f, 0.0f};
              V3 wp{}, wn{};
              if (p.y >= pc.y) {
                // Above patella center: 1.0 at patella top -> 0.0 on distal thigh (strictly e0 < e1!)
                const float t_pat = 1.0f - smooth01_f(pc.y + 0.012f, pc.y + 0.088f, p.y);
                wp = dq_xform_pt_and_dir(m_th, m_pt, 1.0f - t_pat, p, has_n ? &n_in : nullptr, has_n ? &wn : nullptr);
              } else {
                // Below patella center: 0.0 at patella bottom -> 1.0 at tibial tuberosity (strictly e0 < e1!)
                const float t_leg = 1.0f - smooth01_f(pc.y - 0.078f, pc.y - 0.010f, p.y);
                wp = dq_xform_pt_and_dir(m_pt, m_lg, 1.0f - t_leg, p, has_n ? &n_in : nullptr, has_n ? &wn : nullptr);
              }
              part.positions[i * 3u + 0u] = wp.x;
              part.positions[i * 3u + 1u] = wp.y;
              part.positions[i * 3u + 2u] = wp.z;
              loc_min_y = std::min(loc_min_y, wp.y);
              if (has_n) {
                part.normals[i * 3u + 0u] = wn.x;
                part.normals[i * 3u + 1u] = wn.y;
                part.normals[i * 3u + 2u] = wn.z;
              }
              if (has_fib) {
                const auto df = anatomy::decode_oct_fiber_i8(part.vertex_fiber_oct[i * 2u], part.vertex_fiber_oct[i * 2u + 1u]);
                const V3 fin{df[0], df[1], df[2]};
                V3 wf{};
                if (p.y >= pc.y) {
                  const float t_pat = 1.0f - smooth01_f(pc.y + 0.012f, pc.y + 0.088f, p.y);
                  (void)dq_xform_pt_and_dir(m_th, m_pt, 1.0f - t_pat, p, &fin, &wf);
                } else {
                  const float t_leg = 1.0f - smooth01_f(pc.y - 0.078f, pc.y - 0.010f, p.y);
                  (void)dq_xform_pt_and_dir(m_pt, m_lg, 1.0f - t_leg, p, &fin, &wf);
                }
                const auto eo = anatomy::encode_oct_fiber_i8(wf.x, wf.y, wf.z);
                part.vertex_fiber_oct[i * 2u + 0u] = eo[0];
                part.vertex_fiber_oct[i * 2u + 1u] = eo[1];
              }
              continue;
            }
          }

          const Mat4 ma = mat_for_joint(ja, p);
          if (ja == jb || wa >= 0.999f) {
            m = ma;
          } else if (wa <= 0.001f) {
            m = mat_for_joint(jb, p);
          } else {
            // Volume-preserving Dual-Quaternion Skinning (Kavan et al. 2007): eliminates candy-wrapper
            // pinch & bowstring collapse across 100+ deg elbow/knee/shoulder flexion!
            const Mat4 mb = mat_for_joint(jb, p);
            V3 wn{};
            const V3 n_in = has_n ? V3{part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]} : V3{0.0f, 1.0f, 0.0f};
            V3 wp = dq_xform_pt_and_dir(ma, mb, wa, p, has_n ? &n_in : nullptr, has_n ? &wn : nullptr);
            if ((ja == 0u && (jb == 14u || jb == 15u)) || (jb == 0u && (ja == 14u || ja == 15u))) {
              const auto hb = anatomy::blend_deep_hip_flex_lbs(ja, jb, wa, {p.x, p.y, p.z}, {wp.x, wp.y, wp.z}, ma, mb, rig);
              wp = {hb[0], hb[1], hb[2]};
            }
            part.positions[i * 3u + 0u] = wp.x;
            part.positions[i * 3u + 1u] = wp.y;
            part.positions[i * 3u + 2u] = wp.z;
            loc_min_y = std::min(loc_min_y, wp.y);
            if (has_n) {
              part.normals[i * 3u + 0u] = wn.x;
              part.normals[i * 3u + 1u] = wn.y;
              part.normals[i * 3u + 2u] = wn.z;
            }
            if (has_fib) {
              const auto df = anatomy::decode_oct_fiber_i8(part.vertex_fiber_oct[i * 2u], part.vertex_fiber_oct[i * 2u + 1u]);
              const V3 fin{df[0], df[1], df[2]};
              V3 wf{};
              (void)dq_xform_pt_and_dir(ma, mb, wa, p, &fin, &wf);
              const auto eo = anatomy::encode_oct_fiber_i8(wf.x, wf.y, wf.z);
              part.vertex_fiber_oct[i * 2u + 0u] = eo[0];
              part.vertex_fiber_oct[i * 2u + 1u] = eo[1];
            }
            continue;
          }
        } else {
          const uint8_t jid = has_jid ? std::min<uint8_t>(part.vertex_joint_id[i], anatomy::kRigJointCount - 1u) : def_jid;
          m = mat_for_joint(jid, p);
        }
        const V3 wp = xform_pt(m, p);
        part.positions[i * 3u + 0u] = wp.x;
        part.positions[i * 3u + 1u] = wp.y;
        part.positions[i * 3u + 2u] = wp.z;
        loc_min_y = std::min(loc_min_y, wp.y);
        if (has_n) {
          const V3 n{part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]};
          const V3 wn = norm3(xform_dir(m, n));
          part.normals[i * 3u + 0u] = wn.x;
          part.normals[i * 3u + 1u] = wn.y;
          part.normals[i * 3u + 2u] = wn.z;
        }
        if (has_fib) {
          const auto df = anatomy::decode_oct_fiber_i8(part.vertex_fiber_oct[i * 2u], part.vertex_fiber_oct[i * 2u + 1u]);
          const V3 wf = norm3(xform_dir(m, {df[0], df[1], df[2]}));
          const auto eo = anatomy::encode_oct_fiber_i8(wf.x, wf.y, wf.z);
          part.vertex_fiber_oct[i * 2u + 0u] = eo[0];
          part.vertex_fiber_oct[i * 2u + 1u] = eo[1];
        }
      }
      merge_min_y(loc_min_y);
    }, 256u);
    if (!part.hair_curves.empty()) {
      auto xform_curve_pt = [&](const V3& pt, uint8_t ja, uint8_t jb, float wa) -> V3 {
        const Mat4 ma = mat_for_joint(ja, pt);
        if (ja == jb || wa >= 0.999f) return xform_pt(ma, pt);
        if (wa <= 0.001f) return xform_pt(mat_for_joint(jb, pt), pt);
        const Mat4 mb = mat_for_joint(jb, pt);
        return dq_xform_pt_and_dir(ma, mb, wa, pt, nullptr, nullptr);
      };
      bs::parallel_for_range(0u, part.hair_curves.size(), [&](size_t hb, size_t he) {
        float loc_min_y = 1e9f;
        for (size_t hi = hb; hi < he; ++hi) {
          auto& seg = part.hair_curves[hi];
          const V3 p0 = xform_curve_pt({seg.p0[0], seg.p0[1], seg.p0[2]}, seg.joint_a, seg.joint_b, seg.joint_wa);
          const V3 p1 = xform_curve_pt({seg.p1[0], seg.p1[1], seg.p1[2]}, seg.joint_a, seg.joint_b, seg.joint_wa);
          seg.p0 = {p0.x, p0.y, p0.z};
          seg.p1 = {p1.x, p1.y, p1.z};
          loc_min_y = std::min(loc_min_y, std::min(p0.y, p1.y));
        }
        merge_min_y(loc_min_y);
      }, 256u);
    }
  }

  const float min_y = min_y_a.load(std::memory_order_relaxed);
  const float floor_shift_y = (snap_to_floor && min_y < 1e8f && std::fabs(min_y) > 1e-6f) ? min_y : 0.0f;
  if (floor_shift_y != 0.0f) {
    for (auto& part : skel.parts) {
      const size_t nv = part.positions.size() / 3u;
      bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
        for (size_t i = vb; i < ve; ++i) part.positions[i * 3u + 1u] -= floor_shift_y;
      }, 1024u);
      bs::parallel_for_range(0u, part.hair_curves.size(), [&](size_t hb, size_t he) {
        for (size_t i = hb; i < he; ++i) {
          part.hair_curves[i].p0[1] -= floor_shift_y;
          part.hair_curves[i].p1[1] -= floor_shift_y;
        }
      }, 1024u);
    }
  }

  // Systemic pose-aware crease fairing & anti-self-fold unfolding across exterior skin, synchronized SAT,
  // extremities, neck collar, AND Muscles_HipThigh before internal muscle-vs-bone clearance!
  anatomy::apply_post_pose_joint_crease_fairing(skel, rig, e, jmats, floor_shift_y);
  apply_deep_pose_cervical_shoulder_pointe_fairing(skel, rig, e, jmats, floor_shift_y);
  if (need_hair_drape && (!rest_scalp_snap.hair_curves.empty() || !rest_scalp_snap.positions.empty())) {
    anatomy::apply_posed_hair_gravity_drape(skel, rest_scalp_snap, rig, jmats, floor_shift_y);
  }

  // Systemic post-pose muscle-vs-bone cortical clearance + same-facing ITB/fascia drape solver:
  // prevents ribs, clavicles, scapula, limb shafts, or Vastus Lateralis from ever poking through
  // deformed muscle bellies or overlying deep fasciae across ANY dynamic pose (squat, bridge, lithotomy)!
  bool has_muscles = false;
  for (const auto& part : skel.parts) {
    if (part.name.rfind("Muscles_", 0) == 0) { has_muscles = true; break; }
  }
  if (has_muscles) {
    (void)anatomy::resolve_muscle_bone_penetrations(skel, 1.4f, 3);
    (void)anatomy::resolve_muscle_muscle_contacts(skel, 0.4f, 2);
    (void)anatomy::resolve_muscle_bone_penetrations(skel, 1.2f, 1);
  }
}

}  // namespace bs::physics
