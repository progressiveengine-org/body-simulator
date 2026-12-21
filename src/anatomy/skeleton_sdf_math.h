// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace bs::anatomy::detail {

constexpr float kPi = 3.14159265359f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(float s, Vec3 a) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
inline float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(Vec3 a) {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}
inline Vec3 cross3(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float signf(float x) {
  return (x < 0.0f) ? -1.0f : (x > 0.0f ? 1.0f : 0.0f);
}
inline Vec3 lerp3(Vec3 a, Vec3 b, float t) { return a * (1.0f - t) + b * t; }

inline float smin(float a, float b, float k) {
  if (k <= 1e-6f) return std::min(a, b);
  const float h = std::clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return b * (1.0f - h) + a * h - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) {
  return -smin(-a, -b, k);
}

inline float sd_sphere(Vec3 p, Vec3 c, float r) {
  return len3(p - c) - r;
}

inline float sd_capsule(Vec3 p, Vec3 a, Vec3 b, float r) {
  const Vec3 pa = p - a, ba = b - a;
  const float h = std::clamp(dot3(pa, ba) / std::max(dot3(ba, ba), 1e-10f), 0.0f, 1.0f);
  return len3(pa - ba * h) - r;
}

inline float sd_tapered_capsule(Vec3 p, Vec3 a, Vec3 b, float r0, float r1) {
  const Vec3 pa = p - a, ba = b - a;
  const float h = std::clamp(dot3(pa, ba) / std::max(dot3(ba, ba), 1e-10f), 0.0f, 1.0f);
  const float r = r0 + (r1 - r0) * h;
  return len3(pa - ba * h) - r;
}

/// Bone shaft primitive with waisted midshaft (narrower diaphysis, flared metaphyses/epiphyses).
inline float sd_waisted_bone(Vec3 p, Vec3 a, Vec3 b, float r0, float r_mid, float r1) {
  const Vec3 pa = p - a, ba = b - a;
  const float h = std::clamp(dot3(pa, ba) / std::max(dot3(ba, ba), 1e-10f), 0.0f, 1.0f);
  const float r_lin = r0 + (r1 - r0) * h;
  const float waist_w = 4.0f * h * (1.0f - h);  // 0 at ends, 1 at center
  const float r = r_lin * (1.0f - waist_w) + r_mid * waist_w;
  return len3(pa - ba * h) - r;
}

/// Flat-ribbon oriented capsule segment (essential for realistic anatomical flat ribs & clavicle!).
inline float sd_flat_segment(Vec3 p, Vec3 a, Vec3 b, Vec3 normal_dir, float r_width, float r_thick) {
  const Vec3 ba = b - a;
  const float ba2 = std::max(dot3(ba, ba), 1e-10f);
  const Vec3 pa = p - a;
  const float h = std::clamp(dot3(pa, ba) / ba2, 0.0f, 1.0f);
  const Vec3 d = pa - ba * h;
  const Vec3 t_ax = norm3(ba);
  const Vec3 n_ax = norm3(normal_dir - t_ax * dot3(normal_dir, t_ax));
  const Vec3 w_ax = cross3(t_ax, n_ax);
  const float dn = dot3(d, n_ax) / std::max(r_thick, 1e-5f);
  const float dw = dot3(d, w_ax) / std::max(r_width, 1e-5f);
  const float dt = dot3(d, t_ax) / std::max(r_thick, 1e-5f);
  const float q = std::sqrt(dn * dn + dw * dw + dt * dt);
  return (q - 1.0f) * std::min(r_thick, r_width);
}

inline float sd_ellipsoid(Vec3 p, Vec3 c, Vec3 r) {
  const Vec3 q{(p.x - c.x) / r.x, (p.y - c.y) / r.y, (p.z - c.z) / r.z};
  const float k0 = len3(q);
  if (k0 < 1e-6f) return -std::min({r.x, r.y, r.z});
  const Vec3 q2{q.x / r.x, q.y / r.y, q.z / r.z};
  const float k1 = len3(q2);
  return k0 * (k0 - 1.0f) / std::max(k1, 1e-6f);
}

inline float sd_round_box(Vec3 p, Vec3 c, Vec3 half_ext, float radius) {
  const Vec3 q{std::fabs(p.x - c.x) - half_ext.x,
               std::fabs(p.y - c.y) - half_ext.y,
               std::fabs(p.z - c.z) - half_ext.z};
  const Vec3 qp{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
  return len3(qp) + std::min(std::max({q.x, q.y, q.z}), 0.0f) - radius;
}

inline float sd_elliptic_cyl_z(Vec3 p, Vec3 c, float rx, float ry, float half_z) {
  const float dx = (p.x - c.x) / rx;
  const float dy = (p.y - c.y) / ry;
  const float d_xy = (std::sqrt(dx * dx + dy * dy) - 1.0f) * std::min(rx, ry);
  const float d_z = std::fabs(p.z - c.z) - half_z;
  return std::min(std::max(d_xy, d_z), 0.0f) +
         std::sqrt(std::max(d_xy, 0.0f) * std::max(d_xy, 0.0f) + std::max(d_z, 0.0f) * std::max(d_z, 0.0f));
}

inline float sd_elliptic_cyl_y(Vec3 p, Vec3 c, float rx, float rz, float half_y) {
  const float dx = (p.x - c.x) / rx;
  const float dz = (p.z - c.z) / rz;
  const float d_xz = (std::sqrt(dx * dx + dz * dz) - 1.0f) * std::min(rx, rz);
  const float d_y = std::fabs(p.y - c.y) - half_y;
  return std::min(std::max(d_xz, d_y), 0.0f) +
         std::sqrt(std::max(d_xz, 0.0f) * std::max(d_xz, 0.0f) + std::max(d_y, 0.0f) * std::max(d_y, 0.0f));
}

inline float sd_elliptic_cyl_x(Vec3 p, Vec3 c, float ry, float rz, float half_x) {
  const float dy = (p.y - c.y) / ry;
  const float dz = (p.z - c.z) / rz;
  const float d_yz = (std::sqrt(dy * dy + dz * dz) - 1.0f) * std::min(ry, rz);
  const float d_x = std::fabs(p.x - c.x) - half_x;
  return std::min(std::max(d_yz, d_x), 0.0f) +
         std::sqrt(std::max(d_yz, 0.0f) * std::max(d_yz, 0.0f) + std::max(d_x, 0.0f) * std::max(d_x, 0.0f));
}

/// Exact unsigned 3D distance from point `p` to triangle `(a, b, c)`.
inline float ud_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  const Vec3 ba = b - a, pa = p - a;
  const Vec3 cb = c - b, pb = p - b;
  const Vec3 ac = a - c, pc = p - c;
  const Vec3 nor = cross3(ba, ac);
  const float s = signf(dot3(cross3(ba, nor), pa)) +
                  signf(dot3(cross3(cb, nor), pb)) +
                  signf(dot3(cross3(ac, nor), pc));
  if (s < 2.0f) {
    auto edge_d2 = [](Vec3 e, Vec3 v) {
      const float t = std::clamp(dot3(e, v) / std::max(dot3(e, e), 1e-10f), 0.0f, 1.0f);
      const Vec3 d = e * t - v;
      return dot3(d, d);
    };
    return std::sqrt(std::min({edge_d2(ba, pa), edge_d2(cb, pb), edge_d2(ac, pc)}));
  }
  const float n2 = std::max(dot3(nor, nor), 1e-10f);
  const float dp = dot3(nor, pa);
  return std::sqrt((dp * dp) / n2);
}

// ============================================================================
// Complete 206-Bone Parametric Joint & Landmark Layout (driven by BodyGenome)
// ============================================================================

struct SpineNode {
  Vec3 center;     // Center of vertebral body (or C1 atlas ring center)
  Vec3 canal;      // Center of spinal canal (posterior to body)
  float pitch_rad; // Sagittal spinous tilt
  float body_rx;
  float body_ry;
  float body_rz;
  float canal_r;
  float spinous_len;
  float trans_len;
  int level;       // 0 = L5 .. 4 = L1, 5 = T12 .. 16 = T1, 17 = C7 .. 23 = C1
};

struct SkeletalLayout {
  SkeletonMorphometry m{};
  bool is_female = true;
  float h_scale = 1.0f;
  float shoulder_half_w = 0.172f;
  float inlet_rx = 0.067f;
  float inlet_rz = 0.058f;
  float bispinous_half = 0.053f;
  float outlet_half = 0.056f;
  float subpubic_rad = 1.57f;
  float obt_rx = 0.0175f;
  float obt_ry = 0.024f;
  float isch_x = 0.064f;
  float isch_y = -0.106f;

  // Pelvis & Axial Landmarks (right half X > 0)
  Vec3 acetabulum_r{0.094f, -0.044f, 0.006f};
  Vec3 obturator_r{0.040f, -0.068f, 0.034f};
  Vec3 iliac_fossa_r{0.115f, 0.036f, -0.002f};
  Vec3 inf_ramus_r_mid{0.036f, -0.090f, 0.040f};
  Vec3 symphysis{0.0f, -0.058f, 0.066f};
  Vec3 sacrum_top{0.0f, 0.028f, -0.064f};
  Vec3 manubrium_top{0.0f, 0.450f, 0.052f};
  Vec3 xiphoid_tip{0.0f, 0.285f, 0.072f};
  Vec3 hyoid_center{0.0f, 0.562f, 0.020f};
  Vec3 cranium_center{0.0f, 0.680f, 0.008f};
  Vec3 foramen_magnum{0.0f, 0.600f, -0.018f};
  Vec3 zygomatic_gap_r{0.056f, 0.648f, 0.016f};
  std::vector<SpineNode> spine;  // 24 vertebrae (L5 -> C1)

  // Right Upper Limb Landmarks (X > 0; left mirrored cleanly)
  Vec3 sternoclavicular_r{0.017f, 0.458f, 0.052f};
  Vec3 acromion_r{0.184f, 0.468f, -0.026f};
  Vec3 glenoid_r{0.158f, 0.440f, -0.024f};
  Vec3 humerus_head_r{0.175f, 0.438f, -0.022f};
  Vec3 scapula_blade_r{0.105f, 0.390f, -0.088f};
  Vec3 elbow_r{0.214f, 0.130f, -0.028f};
  Vec3 wrist_r{0.242f, -0.112f, 0.006f};
  Vec3 hand_center_r{0.252f, -0.185f, 0.022f};

  // Right Lower Limb Landmarks (X > 0; left mirrored cleanly)
  Vec3 femur_neck_base_r{0.128f, -0.076f, 0.004f};
  Vec3 femur_troch_maj_r{0.138f, -0.052f, 0.000f};
  Vec3 knee_r{0.082f, -0.466f, 0.005f};
  Vec3 patella_r{0.082f, -0.454f, 0.042f};
  Vec3 tibia_top_r{0.082f, -0.490f, 0.003f};
  Vec3 ankle_r{0.078f, -0.848f, -0.004f};
  Vec3 foot_center_r{0.078f, -0.892f, 0.068f};
  float floor_y = -0.920f;
  float cranial_vertex_y = 0.770f;
};

SkeletalLayout build_complete_layout(const BodyGenome& genome);

// Axial & Cranial SDF Evaluators (implemented in skeleton_axial.cpp)
float eval_pelvis_sacrum_sdf(const SkeletalLayout& L, Vec3 p);
float eval_pubic_symphysis_sdf(const SkeletalLayout& L, Vec3 p);
float eval_pubic_bone_r_isolated_sdf(const SkeletalLayout& L, Vec3 p);
float eval_single_vertebra_sdf(const SkeletalLayout& L, int level, Vec3 p);
float eval_spine_bones_sdf(const SkeletalLayout& L, Vec3 p);
float eval_discs_sdf(const SkeletalLayout& L, Vec3 p);
float eval_ribcage_bones_sdf(const SkeletalLayout& L, Vec3 p);
float eval_costal_cartilage_sdf(const SkeletalLayout& L, Vec3 p);
float eval_cranium_mandible_sdf(const SkeletalLayout& L, Vec3 p);
float eval_teeth_32_sdf(const SkeletalLayout& L, Vec3 p);
float eval_hyoid_sdf(const SkeletalLayout& L, Vec3 p);

// Appendicular Right-Side SDF Evaluators (X >= 0; implemented in skeleton_appendicular.cpp)
float eval_scapula_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_clavicle_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_humerus_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_forearm_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_hand_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_femur_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_patella_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_lower_leg_r_sdf(const SkeletalLayout& L, Vec3 p);
float eval_foot_r_sdf(const SkeletalLayout& L, Vec3 p);

// Fast 8x8x8 Brick-Skipped Parallel Marching Tetrahedra Extractor (implemented in skeleton_mesh.cpp)
ProceduralBoneMesh extract_sdf_mesh(
    const std::string& fma_id, const std::string& name, BoneMaterialKind mat, float hu,
    uint32_t bone_count, Vec3 bmin, Vec3 bmax, float voxel_size,
    const std::function<float(Vec3)>& sdf);

// Appends a clean X-mirrored copy (flipping X positions, X normals, and triangle winding) into `dst`.
void append_mirrored_x(ProceduralBoneMesh& dst, const ProceduralBoneMesh& src);

}  // namespace bs::anatomy::detail
