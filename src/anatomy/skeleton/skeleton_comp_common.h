// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Shared math helpers, mesh stats, and procedural surface/tube builders for the modular
 * `src/anatomy/skeleton/` complementary osteology subsystem.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_complementary.h"
#include "anatomy/thorax_reference_blueprint.h"

namespace bs::anatomy::skel_comp_detail {

constexpr float kPi = 3.14159265359f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a) {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

inline void compute_normals_and_ao(ProceduralBoneMesh& mesh, uint8_t default_ao = 235u) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  mesh.vertex_ao.assign(nv, default_ao);
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
    const uint32_t i0 = mesh.indices[t], i1 = mesh.indices[t + 1], i2 = mesh.indices[t + 2];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3 p0{mesh.positions[i0 * 3u], mesh.positions[i0 * 3u + 1u], mesh.positions[i0 * 3u + 2u]};
    const Vec3 p1{mesh.positions[i1 * 3u], mesh.positions[i1 * 3u + 1u], mesh.positions[i1 * 3u + 2u]};
    const Vec3 p2{mesh.positions[i2 * 3u], mesh.positions[i2 * 3u + 1u], mesh.positions[i2 * 3u + 2u]};
    const Vec3 fn = cross(p1 - p0, p2 - p0);
    for (uint32_t k : {i0, i1, i2}) {
      mesh.normals[k * 3u + 0u] += fn.x;
      mesh.normals[k * 3u + 1u] += fn.y;
      mesh.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 n = normalize({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]});
    mesh.normals[i * 3u] = n.x;
    mesh.normals[i * 3u + 1u] = n.y;
    mesh.normals[i * 3u + 2u] = n.z;
  }
}

inline void append_grid_surface(
    ProceduralBoneMesh& mesh, int rows, int cols, bool closed_u, bool cap_ends,
    const std::vector<Vec3>& grid) {
  const uint32_t base = static_cast<uint32_t>(mesh.positions.size() / 3u);
  for (const auto& p : grid) {
    mesh.positions.push_back(p.x);
    mesh.positions.push_back(p.y);
    mesh.positions.push_back(p.z);
  }
  const int c_end = closed_u ? cols : (cols - 1);
  for (int r = 0; r < rows - 1; ++r) {
    for (int c = 0; c < c_end; ++c) {
      const int cn = (c + 1) % cols;
      const uint32_t a = base + static_cast<uint32_t>(r * cols + c);
      const uint32_t b = base + static_cast<uint32_t>(r * cols + cn);
      const uint32_t d = base + static_cast<uint32_t>((r + 1) * cols + c);
      const uint32_t e = base + static_cast<uint32_t>((r + 1) * cols + cn);
      mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(e);
      mesh.indices.push_back(a); mesh.indices.push_back(e); mesh.indices.push_back(d);
    }
  }
  if (cap_ends && closed_u) {
    // Bottom cap (row 0) & top cap (row rows-1)
    Vec3 c0{}, c1{};
    for (int c = 0; c < cols; ++c) {
      c0 = c0 + grid[static_cast<size_t>(c)];
      c1 = c1 + grid[static_cast<size_t>((rows - 1) * cols + c)];
    }
    c0 = c0 * (1.0f / static_cast<float>(cols));
    c1 = c1 * (1.0f / static_cast<float>(cols));
    const uint32_t id0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(c0.x); mesh.positions.push_back(c0.y); mesh.positions.push_back(c0.z);
    const uint32_t id1 = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(c1.x); mesh.positions.push_back(c1.y); mesh.positions.push_back(c1.z);
    for (int c = 0; c < cols; ++c) {
      const int cn = (c + 1) % cols;
      mesh.indices.push_back(id0);
      mesh.indices.push_back(base + static_cast<uint32_t>(cn));
      mesh.indices.push_back(base + static_cast<uint32_t>(c));
      mesh.indices.push_back(id1);
      mesh.indices.push_back(base + static_cast<uint32_t>((rows - 1) * cols + c));
      mesh.indices.push_back(base + static_cast<uint32_t>((rows - 1) * cols + cn));
    }
  }
}

inline void append_hermite_tube(
    ProceduralBoneMesh& mesh, Vec3 p0, Vec3 t0, Vec3 p1, Vec3 t1,
    float rx0, float ry0, float rx1, float ry1, int segs, int rings) {
  std::vector<Vec3> grid(static_cast<size_t>((segs + 1) * rings));
  for (int i = 0; i <= segs; ++i) {
    const float u = static_cast<float>(i) / static_cast<float>(segs);
    const float u2 = u * u, u3 = u2 * u;
    const float h00 = 2.0f * u3 - 3.0f * u2 + 1.0f;
    const float h10 = u3 - 2.0f * u2 + u;
    const float h01 = -2.0f * u3 + 3.0f * u2;
    const float h11 = u3 - u2;
    const Vec3 pos = p0 * h00 + t0 * h10 + p1 * h01 + t1 * h11;

    const float dh00 = 6.0f * u2 - 6.0f * u;
    const float dh10 = 3.0f * u2 - 4.0f * u + 1.0f;
    const float dh01 = -6.0f * u2 + 6.0f * u;
    const float dh11 = 3.0f * u2 - 2.0f * u;
    const Vec3 tang = normalize(p0 * dh00 + t0 * dh10 + p1 * dh01 + t1 * dh11);
    Vec3 up_ref = (std::fabs(tang.y) < 0.90f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
    const Vec3 side = normalize(cross(up_ref, tang));
    const Vec3 up = normalize(cross(tang, side));

    const float rx = rx0 * (1.0f - u) + rx1 * u;
    const float ry = ry0 * (1.0f - u) + ry1 * u;
    for (int j = 0; j < rings; ++j) {
      const float th = (2.0f * kPi * static_cast<float>(j)) / static_cast<float>(rings);
      grid[static_cast<size_t>(i * rings + j)] = pos + side * (std::cos(th) * rx) + up * (std::sin(th) * ry);
    }
  }
  append_grid_surface(mesh, segs + 1, rings, true, true, grid);
}

struct MeshStats {
  Vec3 bmin{1e9f, 1e9f, 1e9f};
  Vec3 bmax{-1e9f, -1e9f, -1e9f};
  Vec3 mean{0, 0, 0};
};

inline MeshStats compute_stats(const ProceduralBoneMesh& m) {
  MeshStats s{};
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return s;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
    s.bmin.x = std::min(s.bmin.x, x); s.bmax.x = std::max(s.bmax.x, x);
    s.bmin.y = std::min(s.bmin.y, y); s.bmax.y = std::max(s.bmax.y, y);
    s.bmin.z = std::min(s.bmin.z, z); s.bmax.z = std::max(s.bmax.z, z);
    s.mean.x += x; s.mean.y += y; s.mean.z += z;
  }
  s.mean = s.mean * (1.0f / static_cast<float>(nv));
  return s;
}

inline float smoothstepf_local(float e0, float e1, float x) noexcept {
  const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}



inline constexpr int kCartRingVerts = 20;

struct ThoracicBarrel {
  float cx = 0.0f;         // Coronal midline X (Sternum centroid X)
  float cz_back = -0.08f;  // Posterior thoracic vertical axis Z (midpoint of T6 & T10)
  float sgn = 1.0f;        // +1.0f Left (+X), -1.0f Right (-X)

  // Barrel-locked canonical orthonormal frame (n_out, b_sup) perpendicular to unit tangent t.
  // Satisfies det(n_out, b_sup, t) == sgn (+1 Left, -1 Right) with zero PCA or Frenet flips.
  void eval_frame(Vec3 pos, Vec3 t, Vec3& out_n, Vec3& out_b) const noexcept {
    const float dz = (pos.z < cz_back + 0.025f) ? (pos.z - cz_back)
                                                 : std::max(0.025f, pos.z - cz_back);
    const Vec3 r_out = normalize({pos.x - cx, 0.0f, dz});
    Vec3 n = r_out - t * dot(r_out, t);
    n = (dot(n, n) > 1e-6f) ? normalize(n) : normalize({sgn, 0.0f, 0.5f});
    Vec3 b = cross(t, n) * sgn;  // Strictly superior (+Y) on BOTH Left and Right sides
    b = (dot(b, b) > 1e-6f) ? normalize(b) : Vec3{0.0f, 1.0f, 0.0f};
    n = normalize(cross(b, t) * sgn);
    out_n = n;
    out_b = b;
  }
};

struct RibEndCap {
  Vec3 c_collar{};   // Perpendicular shaft centroid [L-11.0mm .. L-5.5mm]
  Vec3 c_tip{};      // Anterior bony tip centroid [L-4.5mm .. L]
  Vec3 t_exit{};     // Unit 2nd-order C1 exit tangent pointing out of bony rib cup
  Vec3 n_out{};      // Barrel-locked outward normal at c_collar
  Vec3 b_sup{};      // Barrel-locked superior (+Y) binormal at c_collar
  float half_th = 0.0038f;
  float half_h  = 0.0062f;
  float d_cap   = 0.0050f;
  float cap_min_y = 0.0f;
  float cap_lat_ext = 0.0f;
  std::array<float, kCartRingVerts> bone_sector_r{};
  bool valid = false;
};

RibEndCap extract_rib_end_cap(
    const ProceduralBoneMesh& rib, const Vec3& vert_anchor,
    const ThoracicBarrel& barrel, int rib_num);

}  // namespace bs::anatomy::skel_comp_detail
