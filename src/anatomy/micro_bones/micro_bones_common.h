// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared vector math, bounding box, tube/ellipsoid mesh builders, and ICDAS caries staging
 * helpers for the modular `src/anatomy/micro_bones/` micro-osteology subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_complementary.h"
#include "anatomy/skeleton_micro_bones.h"
#include "anatomy/trabecular_mc.h"

namespace bs::anatomy::micro_bones_detail {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float dot(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline float length(const Vec3& a) noexcept {
  return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}
inline Vec3 normalize(const Vec3& a) noexcept {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

struct BBox {
  Vec3 mn{1e9f, 1e9f, 1e9f};
  Vec3 mx{-1e9f, -1e9f, -1e9f};
  Vec3 ctr{0.0f, 0.0f, 0.0f};
  bool valid = false;
};

void compute_normals(ProceduralBoneMesh& mesh, uint8_t default_ao = 232u);
void append_tube(
    ProceduralBoneMesh& dst, const std::vector<Vec3>& pts, const std::vector<float>& radii,
    int segs = 10, uint8_t ao = 230u, bool cap_ends = true);
void append_ellipsoid(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& rad,
    int lat = 10, int lon = 14, uint8_t ao = 225u);
BBox mesh_bbox(const ProceduralBoneMesh& m);
uint32_t resolve_specimen_icdas_stage(const BodyGenome& g) noexcept;

}  // namespace bs::anatomy::micro_bones_detail
