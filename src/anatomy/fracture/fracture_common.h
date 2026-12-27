// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared watertight solid-fragment kernel for 3D bone fracture simulation.
 *
 * `SolidFragment` carries the exterior cortical triangles plus a per-triangle tag
 * separating original cortex (0), the cortical fracture collar (1) and the exposed
 * spongy cancellous / marrow core (2).  The antisymmetric cleavage field that makes
 * adjacent Voronoi cells interlock as a jigsaw, the half-space clipper and the
 * fragment emitters are shared by every translation unit in this directory.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace fracture_detail {

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};
struct Vec2f {
  float x = 0.0f, y = 0.0f;
};

struct BBox3 {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  Vec3f span{0.01f, 0.01f, 0.01f};
};

/// Watertight solid fragment carrying exterior cortical triangles & interior fracture-cap tags.
/// Tag per triangle: 0 = original cortical surface, 1 = cortical fracture collar, 2 = spongy cancellous/marrow core.
struct SolidFragment {
  std::vector<float> pos;
  std::vector<uint8_t> ao;
  std::vector<uint8_t> jid;
  std::vector<uint32_t> idx;
  std::vector<uint8_t> tri_tag;
};

struct EnthesisAnchor {
  uint16_t id = 0;
  Vec3f pos{};
};

struct FragmentPlan {
  SolidFragment rest_solid;
  std::string role;
  Vec3f translation{0.0f, 0.0f, 0.0f};
  Vec3f rotation{0.0f, 0.0f, 0.0f};
  std::vector<uint32_t> local_adj;
};

inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }

inline float dot3(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3f cross3(Vec3f a, Vec3f b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float len3(Vec3f a) noexcept { return std::sqrt(dot3(a, a)); }

inline Vec3f norm3(Vec3f a, Vec3f fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : fb;
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

// Deterministic multi-octave organic cortical cleavage roughness (Haversian osteon fracture grain)
inline float cleavage_roughness(Vec3f p, uint32_t pair_hash, float amp_m) noexcept {
  if (amp_m <= 1e-6f) return 0.0f;
  const float ph1 = static_cast<float>(hash_u32(pair_hash ^ 0x13579bdfu) & 0xFFFFu) * (6.283185f / 65536.0f);
  const float ph2 = static_cast<float>(hash_u32(pair_hash ^ 0x2468ace1u) & 0xFFFFu) * (6.283185f / 65536.0f);
  const float ph3 = static_cast<float>(hash_u32(pair_hash ^ 0x9e3779b9u) & 0xFFFFu) * (6.283185f / 65536.0f);
  const float w1 = std::sin(p.x * 165.0f + p.y * 130.0f - p.z * 145.0f + ph1) *
                   std::cos(p.z * 155.0f - p.x * 115.0f + p.y * 95.0f + ph2);
  const float w2 = std::sin(p.x * 380.0f - p.y * 340.0f + p.z * 310.0f + ph2);
  const float w3 = std::cos(p.x * 740.0f + p.y * 680.0f - p.z * 620.0f + ph3);
  return amp_m * (0.58f * w1 + 0.28f * w2 + 0.14f * w3);
}

inline float cross2d(Vec2f a, Vec2f b, Vec2f c) noexcept {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

inline bool pt_in_tri_2d(Vec2f p, Vec2f a, Vec2f b, Vec2f c) noexcept {
  const float c1 = cross2d(a, b, p);
  const float c2 = cross2d(b, c, p);
  const float c3 = cross2d(c, a, p);
  return (c1 >= -1e-9f && c2 >= -1e-9f && c3 >= -1e-9f);
}

inline float point_seg_dist2_2d(Vec2f p, Vec2f a, Vec2f b) noexcept {
  const float vx = b.x - a.x, vy = b.y - a.y;
  const float wx = p.x - a.x, wy = p.y - a.y;
  const float l2 = vx * vx + vy * vy;
  const float t = (l2 > 1e-12f) ? std::clamp((wx * vx + wy * vy) / l2, 0.0f, 1.0f) : 0.0f;
  const float dx = p.x - (a.x + t * vx), dy = p.y - (a.y + t * vy);
  return dx * dx + dy * dy;
}

BBox3 compute_mesh_bbox(const std::vector<float>& pos);

SolidFragment from_bone_mesh(const ProceduralBoneMesh& b, uint8_t fallback_jid);

// Signed mesh volume (m^3) & volume-weighted centroid via divergence theorem on closed mesh
void compute_solid_volume_and_centroid(
    const SolidFragment& f, float& out_vol_cm3, Vec3f& out_ctr, float& out_cap_area_mm2);

/// Robust 2D Ear-Clipping triangulation for arbitrary (possibly concave) closed fracture loops.
/// Guarantees complete triangulation with outward CCW winding and zero un-capped holes.
std::vector<std::array<uint32_t, 3>> ear_clip_polygon_2d(const std::vector<Vec2f>& poly);

/// Clips a watertight `SolidFragment` keeping the half-space `field(p) <= 0` (`keep_neg == true`)
/// or `field(p) >= 0` (`keep_neg == false`), sealing all cut loops with ear-clipped dual-zone
/// cortical-collar + cancellous-interior fracture faces that lie strictly on `field(p) == 0`!
SolidFragment clip_solid_by_field(
    const SolidFragment& in,
    const std::function<float(Vec3f)>& field,
    Vec3f approx_grad_dir,
    bool keep_neg,
    float cortical_wall_mm,
    bool bridge_thin_shell_loops = false);

/// Applies rigid translation + Euler XYZ rotation around fragment rest centroid.
void transform_solid_fragment(SolidFragment& f, Vec3f pivot, Vec3f trans, Vec3f rot_rad);

void recompute_mesh_normals(ProceduralBoneMesh& m);

/// Emits a watertight `SolidFragment` into 1-2 renderable `ProceduralBoneMesh` parts:
///   - Cortical exterior + cortical fracture collar (`BoneMaterialKind::CorticalBone`)
///   - Exposed internal fracture core (`BoneMaterialKind::TrabecularArch` or `EndostealMarrow`)
void emit_fragment_meshes(
    const SolidFragment& frag,
    const std::string& base_name,
    uint32_t frag_idx,
    BoneMaterialKind core_material,
    float base_hu,
    std::vector<ProceduralBoneMesh>& out_parts);

/// Antisymmetric 3D perturbed Voronoi fracture of `base` around `seeds`:
/// Adjacent cells share IDENTICAL jagged cleavage fields `f_ij(p) = -f_ji(p)` -> 100% interlocking jigsaw fit!
std::vector<SolidFragment> voronoi_shatter_solid(
    const SolidFragment& base,
    const std::vector<Vec3f>& seeds,
    uint32_t seed_salt,
    float rough_amp_m,
    float cortical_wall_mm,
    std::vector<std::vector<uint32_t>>& out_adj);

void commit_fractured_bone(
    const ProceduralBoneMesh& orig_bone,
    const BodyGenome& genome,
    BoneMaterialKind core_material,
    float density_g_per_cm3,
    std::vector<FragmentPlan>& plans,
    std::vector<ProceduralBoneMesh>& out_parts,
    FractureReport& rep);

}  // namespace fracture_detail

}  // namespace bs::anatomy
