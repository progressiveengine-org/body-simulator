// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_temporal_micro.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "anatomy/skeleton_cranium22.h"
#include "anatomy/skeleton_ossicles.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

float dot(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(const Vec3& a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
Vec3 normalize(const Vec3& a) noexcept {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

void compute_normals(ProceduralBoneMesh& mesh, uint8_t ao = 232u) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  if (mesh.vertex_ao.size() != nv) mesh.vertex_ao.assign(nv, ao);
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
    const uint32_t i0 = mesh.indices[t], i1 = mesh.indices[t + 1u], i2 = mesh.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3 a{mesh.positions[i0 * 3u], mesh.positions[i0 * 3u + 1u], mesh.positions[i0 * 3u + 2u]};
    const Vec3 b{mesh.positions[i1 * 3u], mesh.positions[i1 * 3u + 1u], mesh.positions[i1 * 3u + 2u]};
    const Vec3 c{mesh.positions[i2 * 3u], mesh.positions[i2 * 3u + 1u], mesh.positions[i2 * 3u + 2u]};
    const Vec3 fn = cross(b - a, c - a);
    for (uint32_t k : {i0, i1, i2}) {
      mesh.normals[k * 3u + 0u] += fn.x;
      mesh.normals[k * 3u + 1u] += fn.y;
      mesh.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3 n = normalize({mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]});
    mesh.normals[i * 3u + 0u] = n.x;
    mesh.normals[i * 3u + 1u] = n.y;
    mesh.normals[i * 3u + 2u] = n.z;
  }
}

bool load_openear_ply_mm(const std::filesystem::path& path, ProceduralBoneMesh& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::string line;
  uint32_t nv = 0u, nf = 0u;
  bool is_bin_le = false;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("format binary_little_endian", 0) == 0) is_bin_le = true;
    else if (line.rfind("element vertex ", 0) == 0) nv = static_cast<uint32_t>(std::stoul(line.substr(15)));
    else if (line.rfind("element face ", 0) == 0) nf = static_cast<uint32_t>(std::stoul(line.substr(13)));
    else if (line == "end_header") break;
  }
  if (!is_bin_le || nv == 0u || nf == 0u) return false;
  out.positions.resize(static_cast<size_t>(nv) * 3u);
  if (!f.read(reinterpret_cast<char*>(out.positions.data()),
              static_cast<std::streamsize>(out.positions.size() * sizeof(float)))) {
    return false;
  }
  out.indices.reserve(static_cast<size_t>(nf) * 3u);
  for (uint32_t i = 0; i < nf; ++i) {
    uint8_t cnt = 0u;
    if (!f.read(reinterpret_cast<char*>(&cnt), 1)) return false;
    std::vector<int32_t> face(cnt);
    if (!f.read(reinterpret_cast<char*>(face.data()), static_cast<std::streamsize>(cnt * sizeof(int32_t)))) {
      return false;
    }
    for (uint8_t k = 1u; k + 1u < cnt; ++k) {
      out.indices.push_back(static_cast<uint32_t>(face[0]));
      out.indices.push_back(static_cast<uint32_t>(face[k]));
      out.indices.push_back(static_cast<uint32_t>(face[k + 1u]));
    }
  }
  return !out.indices.empty();
}

/// Appends a smooth watertight swept tube along a 3D polyline with hemispherical dome endcaps (zero flat polygonal pipe cuts!).
void append_tube(
    ProceduralBoneMesh& dst, const std::vector<Vec3>& pts, const std::vector<float>& radii,
    int segs = 16, uint8_t ao = 230u, bool cap_ends = true) {
  if (pts.size() < 2u || pts.size() != radii.size()) return;
  segs = std::max(segs, 16);
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t n = pts.size();
  Vec3 prev_u{1.0f, 0.0f, 0.0f};
  Vec3 t_first{0.0f, 1.0f, 0.0f}, u_first{1.0f, 0.0f, 0.0f}, v_first{0.0f, 0.0f, 1.0f};
  Vec3 t_last{0.0f, 1.0f, 0.0f}, u_last{1.0f, 0.0f, 0.0f}, v_last{0.0f, 0.0f, 1.0f};
  for (size_t i = 0; i < n; ++i) {
    const Vec3 t = normalize((i == 0) ? (pts[1] - pts[0])
                                      : ((i + 1 == n) ? (pts[n - 1] - pts[n - 2]) : (pts[i + 1] - pts[i - 1])));
    Vec3 u;
    if (i == 0) {
      const Vec3 ref = (std::fabs(t.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
      u = normalize(cross(t, ref));
    } else {
      // Parallel transport frame (prevents twisting kinks along curved vascular/neural canals!)
      u = prev_u - t * (prev_u.x * t.x + prev_u.y * t.y + prev_u.z * t.z);
      u = (length(u) > 1e-5f) ? normalize(u) : normalize(cross(t, Vec3{0.0f, 1.0f, 0.0f}));
    }
    prev_u = u;
    const Vec3 v = cross(t, u);
    if (i == 0) { t_first = t; u_first = u; v_first = v; }
    if (i + 1 == n) { t_last = t; u_last = u; v_last = v; }
    const float r = radii[i];
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3 q = pts[i] + u * (std::cos(th) * r) + v * (std::sin(th) * r);
      dst.positions.push_back(q.x);
      dst.positions.push_back(q.y);
      dst.positions.push_back(q.z);
      dst.vertex_ao.push_back(ao);
    }
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i1 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      const uint32_t i2 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i3 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      // Right-handed (t, u, v) basis: cross(T_s (+v), T_i (+t)) = +u strictly outward!
      dst.indices.push_back(i0); dst.indices.push_back(i1); dst.indices.push_back(i2);
      dst.indices.push_back(i1); dst.indices.push_back(i3); dst.indices.push_back(i2);
    }
  }
  if (cap_ends) {
    // 3-ring smooth hemispherical dome caps at both ends (zero chopped flat pipe rims!)
    static constexpr float kPhi[3] = {0.52f, 1.02f, 1.38f};
    // Start dome extending along -t_first
    uint32_t prev_ring = base;
    const float r0 = radii.front();
    for (float phi : kPhi) {
      const uint32_t ring = static_cast<uint32_t>(dst.positions.size() / 3u);
      const float rr = r0 * std::cos(phi);
      const Vec3 c = pts.front() - t_first * (r0 * std::sin(phi) * 0.85f);
      for (int s = 0; s < segs; ++s) {
        const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
        const Vec3 q = c + u_first * (std::cos(th) * rr) + v_first * (std::sin(th) * rr);
        dst.positions.push_back(q.x); dst.positions.push_back(q.y); dst.positions.push_back(q.z);
        dst.vertex_ao.push_back(ao);
      }
      for (int s = 0; s < segs; ++s) {
        const int sn = (s + 1) % segs;
        const uint32_t i0 = ring + static_cast<uint32_t>(s), i1 = ring + static_cast<uint32_t>(sn);
        const uint32_t i2 = prev_ring + static_cast<uint32_t>(s), i3 = prev_ring + static_cast<uint32_t>(sn);
        dst.indices.push_back(i0); dst.indices.push_back(i1); dst.indices.push_back(i2);
        dst.indices.push_back(i1); dst.indices.push_back(i3); dst.indices.push_back(i2);
      }
      prev_ring = ring;
    }
    const uint32_t pole0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    const Vec3 p0_tip = pts.front() - t_first * (r0 * 0.85f);
    dst.positions.push_back(p0_tip.x); dst.positions.push_back(p0_tip.y); dst.positions.push_back(p0_tip.z);
    dst.vertex_ao.push_back(ao);
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      dst.indices.push_back(pole0); dst.indices.push_back(prev_ring + static_cast<uint32_t>(sn)); dst.indices.push_back(prev_ring + static_cast<uint32_t>(s));
    }

    // End dome extending along +t_last
    prev_ring = base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
    const float r1 = radii.back();
    for (float phi : kPhi) {
      const uint32_t ring = static_cast<uint32_t>(dst.positions.size() / 3u);
      const float rr = r1 * std::cos(phi);
      const Vec3 c = pts.back() + t_last * (r1 * std::sin(phi) * 0.85f);
      for (int s = 0; s < segs; ++s) {
        const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
        const Vec3 q = c + u_last * (std::cos(th) * rr) + v_last * (std::sin(th) * rr);
        dst.positions.push_back(q.x); dst.positions.push_back(q.y); dst.positions.push_back(q.z);
        dst.vertex_ao.push_back(ao);
      }
      for (int s = 0; s < segs; ++s) {
        const int sn = (s + 1) % segs;
        const uint32_t i0 = prev_ring + static_cast<uint32_t>(s), i1 = prev_ring + static_cast<uint32_t>(sn);
        const uint32_t i2 = ring + static_cast<uint32_t>(s), i3 = ring + static_cast<uint32_t>(sn);
        dst.indices.push_back(i0); dst.indices.push_back(i1); dst.indices.push_back(i2);
        dst.indices.push_back(i1); dst.indices.push_back(i3); dst.indices.push_back(i2);
      }
      prev_ring = ring;
    }
    const uint32_t pole1 = static_cast<uint32_t>(dst.positions.size() / 3u);
    const Vec3 p1_tip = pts.back() + t_last * (r1 * 0.85f);
    dst.positions.push_back(p1_tip.x); dst.positions.push_back(p1_tip.y); dst.positions.push_back(p1_tip.z);
    dst.vertex_ao.push_back(ao);
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      dst.indices.push_back(pole1); dst.indices.push_back(prev_ring + static_cast<uint32_t>(s)); dst.indices.push_back(prev_ring + static_cast<uint32_t>(sn));
    }
  }
}

/// Chaikin corner-cutting spline refinement for smooth C2 organic dural sinuses, arteries & cranial nerves!
void append_smooth_tube(
    ProceduralBoneMesh& dst, const std::vector<Vec3>& ctrl_pts, const std::vector<float>& ctrl_rads,
    int segs = 14, int chaikin_iters = 3, uint8_t ao = 230u, bool cap_ends = true) {
  if (ctrl_pts.size() < 2u || ctrl_pts.size() != ctrl_rads.size()) return;
  std::vector<Vec3> pts = ctrl_pts;
  std::vector<float> rads = ctrl_rads;
  for (int it = 0; it < chaikin_iters && pts.size() >= 3u; ++it) {
    std::vector<Vec3> np;
    std::vector<float> nr;
    np.reserve(pts.size() * 2u);
    nr.reserve(rads.size() * 2u);
    np.push_back(pts.front());
    nr.push_back(rads.front());
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
      np.push_back(pts[i] * 0.75f + pts[i + 1u] * 0.25f);
      nr.push_back(rads[i] * 0.75f + rads[i + 1u] * 0.25f);
      np.push_back(pts[i] * 0.25f + pts[i + 1u] * 0.75f);
      nr.push_back(rads[i] * 0.25f + rads[i + 1u] * 0.75f);
    }
    np.push_back(pts.back());
    nr.push_back(rads.back());
    pts = std::move(np);
    rads = std::move(nr);
  }
  append_tube(dst, pts, rads, segs, ao, cap_ends);
}

/// Appends a watertight, strictly outward-wound manifold ellipsoid on an orthonormal frame (u, v, w = cross(u, v)).
void append_oriented_ellipsoid(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& ax_u, const Vec3& ax_v,
    float ru, float rv, float rw, int lat = 14, int lon = 20, uint8_t ao = 220u) {
  lat = std::max(lat, 8);
  lon = std::max(lon, 12);
  const Vec3 u = normalize(ax_u);
  const Vec3 v_raw = ax_v - u * dot(ax_v, u);
  const Vec3 v = (length(v_raw) > 1e-6f) ? normalize(v_raw) : normalize(cross(u, Vec3{0.0f, 1.0f, 0.0f}));
  const Vec3 w = cross(u, v);

  auto push_v = [&](const Vec3& p) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(dst.positions.size() / 3u);
    dst.positions.push_back(p.x);
    dst.positions.push_back(p.y);
    dst.positions.push_back(p.z);
    dst.vertex_ao.push_back(ao);
    return id;
  };

  // Single top/bottom poles + welded longitude seam -> 0 degenerate triangles, 0 boundary edges, strictly outward!
  const uint32_t pole_top = push_v(ctr + v * rv);
  const uint32_t rings_base = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int iy = 1; iy < lat; ++iy) {
    const float phi = (static_cast<float>(iy) / static_cast<float>(lat)) * kPi;
    const float sp = std::sin(phi), cp = std::cos(phi);
    for (int ix = 0; ix < lon; ++ix) {
      const float th = (static_cast<float>(ix) / static_cast<float>(lon)) * 2.0f * kPi;
      push_v(ctr + u * (sp * std::cos(th) * ru) + v * (cp * rv) + w * (sp * std::sin(th) * rw));
    }
  }
  const uint32_t pole_bot = push_v(ctr - v * rv);

  for (int ix = 0; ix < lon; ++ix) {
    const int ixn = (ix + 1) % lon;
    dst.indices.push_back(pole_top);
    dst.indices.push_back(rings_base + static_cast<uint32_t>(ixn));
    dst.indices.push_back(rings_base + static_cast<uint32_t>(ix));
  }
  for (int iy = 0; iy + 2 < lat; ++iy) {
    const uint32_t r0 = rings_base + static_cast<uint32_t>(iy * lon);
    const uint32_t r1 = rings_base + static_cast<uint32_t>((iy + 1) * lon);
    for (int ix = 0; ix < lon; ++ix) {
      const int ixn = (ix + 1) % lon;
      const uint32_t a = r0 + static_cast<uint32_t>(ix), b = r0 + static_cast<uint32_t>(ixn);
      const uint32_t c = r1 + static_cast<uint32_t>(ix), d = r1 + static_cast<uint32_t>(ixn);
      dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
      dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
    }
  }
  const uint32_t last_ring = rings_base + static_cast<uint32_t>((lat - 2) * lon);
  for (int ix = 0; ix < lon; ++ix) {
    const int ixn = (ix + 1) % lon;
    dst.indices.push_back(pole_bot);
    dst.indices.push_back(last_ring + static_cast<uint32_t>(ix));
    dst.indices.push_back(last_ring + static_cast<uint32_t>(ixn));
  }
}

void append_ellipsoid(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& rad, int lat = 14, int lon = 20, uint8_t ao = 220u) {
  append_oriented_ellipsoid(dst, ctr, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, rad.x, rad.y, rad.z,
                            std::max(lat, 12), std::max(lon, 18), ao);
}

/// Appends a watertight closed elliptical torus collar (zero boundary/non-manifold edges, strictly outward-wound)
/// for the vestibule oval window (Fenestra vestibuli) and round window (Fenestra cochleae) bony rims.
void append_closed_torus(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& u_in, const Vec3& v_in,
    float rx, float ry, float minor_r, int steps = 28, int segs = 14, uint8_t ao = 234u) {
  steps = std::max(steps, 16);
  segs = std::max(segs, 10);
  const Vec3 u = normalize(u_in);
  const Vec3 v_raw = v_in - u * dot(v_in, u);
  const Vec3 v = (length(v_raw) > 1e-6f) ? normalize(v_raw) : normalize(cross(u, Vec3{0.0f, 1.0f, 0.0f}));
  const Vec3 w = cross(u, v);

  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int i = 0; i < steps; ++i) {
    const float a = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(steps);
    const float ca = std::cos(a), sa = std::sin(a);
    const Vec3 c = ctr + u * (ca * rx) + v * (sa * ry);
    const Vec3 t = normalize(u * (-sa * rx) + v * (ca * ry));
    const Vec3 n_rad = normalize(cross(t, w));  // Outward in ellipse plane
    const Vec3 b_rad = cross(t, n_rad);         // Right-handed (t, n_rad, b_rad)
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3 q = c + n_rad * (std::cos(th) * minor_r) + b_rad * (std::sin(th) * minor_r);
      dst.positions.push_back(q.x);
      dst.positions.push_back(q.y);
      dst.positions.push_back(q.z);
      dst.vertex_ao.push_back(ao);
    }
  }
  for (int i = 0; i < steps; ++i) {
    const int in = (i + 1) % steps;
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = base + static_cast<uint32_t>(i * segs + s);
      const uint32_t i1 = base + static_cast<uint32_t>(i * segs + sn);
      const uint32_t i2 = base + static_cast<uint32_t>(in * segs + s);
      const uint32_t i3 = base + static_cast<uint32_t>(in * segs + sn);
      // Right-handed (t, n_rad, b_rad): cross(+b_rad, +t) = +n_rad strictly outward!
      dst.indices.push_back(i0); dst.indices.push_back(i1); dst.indices.push_back(i2);
      dst.indices.push_back(i1); dst.indices.push_back(i3); dst.indices.push_back(i2);
    }
  }
}

struct HeadAnchor {
  Vec3 ctr{0.0f, 0.666f, -0.015f};
  Vec3 half{0.070f, 0.076f, 0.096f};
  Vec3 tymp_r{-0.039f, 0.633f, -0.030f};
  float oss_scale = 0.001f;
};

HeadAnchor compute_head_anchor(const ProceduralBoneMesh* ct_head, const BodyGenome& genome) {
  HeadAnchor a{};
  if (ct_head && !ct_head->positions.empty()) {
    Vec3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
    const size_t nv = ct_head->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      mn.x = std::min(mn.x, ct_head->positions[i * 3u]);
      mx.x = std::max(mx.x, ct_head->positions[i * 3u]);
      mn.y = std::min(mn.y, ct_head->positions[i * 3u + 1u]);
      mx.y = std::max(mx.y, ct_head->positions[i * 3u + 1u]);
      mn.z = std::min(mn.z, ct_head->positions[i * 3u + 2u]);
      mx.z = std::max(mx.z, ct_head->positions[i * 3u + 2u]);
    }
    a.ctr = (mn + mx) * 0.5f;
    a.half = (mx - mn) * 0.5f;
  }
  a.tymp_r = {
      a.ctr.x - a.half.x * 0.56f,
      a.ctr.y - a.half.y * 0.44f,
      a.ctr.z - a.half.z * 0.16f,
  };
  a.oss_scale = 0.001f * static_cast<float>(0.97 + 0.06 * std::clamp((genome.height_m - 1.50) / 0.45, 0.0, 1.0));
  return a;
}

/// Maps OpenEar ZETA right-ear millimeter coordinates cleanly into Body Simulator CT Head meters (+X Left, +Y Up, +Z Anterior).
Vec3 map_openear_mm_to_ct(const HeadAnchor& a, float ox_mm, float oy_mm, float oz_mm, bool mirror_left = false) noexcept {
  constexpr float kOx0 = 24.4f, kOy0 = 20.2f, kOz0 = 31.8f;
  const float rx = a.tymp_r.x + (oz_mm - kOz0) * a.oss_scale;
  const float ry = a.tymp_r.y - (oy_mm - kOy0) * a.oss_scale;
  const float rz = a.tymp_r.z + (ox_mm - kOx0) * a.oss_scale;
  if (mirror_left) return {2.0f * a.ctr.x - rx, ry, rz};
  return {rx, ry, rz};
}

/// Deterministic uniform millimeter-grid reduction on raw OpenEar PLY meshes BEFORE CT registration/scaling.
/// Because raw PLY coordinates are invariant across sex/height/age/mirroring, every morph target produces
/// 100% bit-identical vertex and triangle counts -> guaranteed morph=1 on TemporalPetrousMicroRight & CranialBaseCanals!
void simplify_raw_openear_mm(ProceduralBoneMesh& m, float cell_mm) {
  const size_t nv = m.positions.size() / 3u;
  if (nv < 6000u || cell_mm <= 0.05f) return;
  Vec3 mn{1e9f, 1e9f, 1e9f};
  for (size_t i = 0; i < nv; ++i) {
    mn.x = std::min(mn.x, m.positions[i * 3u]);
    mn.y = std::min(mn.y, m.positions[i * 3u + 1u]);
    mn.z = std::min(mn.z, m.positions[i * 3u + 2u]);
  }
  const float inv = 1.0f / std::max(cell_mm, 0.25f);

  std::unordered_map<uint64_t, uint32_t> cmap;
  cmap.reserve(nv / 3u);
  std::vector<uint32_t> remap(nv, 0u);
  std::vector<double> sx, sy, sz;
  std::vector<uint32_t> cnt;
  for (size_t i = 0; i < nv; ++i) {
    const uint64_t ix = static_cast<uint64_t>(std::max(0, static_cast<int>((m.positions[i * 3u] - mn.x) * inv)));
    const uint64_t iy = static_cast<uint64_t>(std::max(0, static_cast<int>((m.positions[i * 3u + 1u] - mn.y) * inv)));
    const uint64_t iz = static_cast<uint64_t>(std::max(0, static_cast<int>((m.positions[i * 3u + 2u] - mn.z) * inv)));
    const uint64_t key = (ix << 40) ^ (iy << 20) ^ iz;
    auto it = cmap.find(key);
    if (it == cmap.end()) {
      const uint32_t nid = static_cast<uint32_t>(cnt.size());
      cmap.emplace(key, nid);
      sx.push_back(m.positions[i * 3u]); sy.push_back(m.positions[i * 3u + 1u]); sz.push_back(m.positions[i * 3u + 2u]);
      cnt.push_back(1u);
      remap[i] = nid;
    } else {
      const uint32_t nid = it->second;
      sx[nid] += m.positions[i * 3u]; sy[nid] += m.positions[i * 3u + 1u]; sz[nid] += m.positions[i * 3u + 2u];
      cnt[nid] += 1u;
      remap[i] = nid;
    }
  }
  std::vector<uint32_t> nidx;
  nidx.reserve(m.indices.size());
  // Enforce strictly manifold, duplicate-free triangle emission after vertex clustering
  std::unordered_map<uint64_t, uint8_t> undir_edge_cnt;
  std::unordered_map<uint64_t, uint8_t> dir_edge_seen;
  undir_edge_cnt.reserve(m.indices.size());
  dir_edge_seen.reserve(m.indices.size());
  auto ekey = [](uint32_t u, uint32_t v) noexcept -> uint64_t {
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
  };
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t a = remap[m.indices[t]], b = remap[m.indices[t + 1u]], c = remap[m.indices[t + 2u]];
    if (a == b || b == c || c == a) continue;
    const uint64_t d0 = ekey(a, b), d1 = ekey(b, c), d2 = ekey(c, a);
    const uint64_t u0 = ekey(std::min(a, b), std::max(a, b));
    const uint64_t u1 = ekey(std::min(b, c), std::max(b, c));
    const uint64_t u2 = ekey(std::min(c, a), std::max(c, a));
    if (dir_edge_seen.count(d0) || dir_edge_seen.count(d1) || dir_edge_seen.count(d2)) continue;
    if (undir_edge_cnt[u0] >= 2u || undir_edge_cnt[u1] >= 2u || undir_edge_cnt[u2] >= 2u) continue;
    dir_edge_seen[d0] = 1u; dir_edge_seen[d1] = 1u; dir_edge_seen[d2] = 1u;
    ++undir_edge_cnt[u0]; ++undir_edge_cnt[u1]; ++undir_edge_cnt[u2];
    nidx.push_back(a); nidx.push_back(b); nidx.push_back(c);
  }
  if (nidx.empty()) return;
  const size_t nnv = cnt.size();
  m.positions.resize(nnv * 3u);
  for (size_t i = 0; i < nnv; ++i) {
    const double ic = 1.0 / static_cast<double>(cnt[i]);
    m.positions[i * 3u + 0u] = static_cast<float>(sx[i] * ic);
    m.positions[i * 3u + 1u] = static_cast<float>(sy[i] * ic);
    m.positions[i * 3u + 2u] = static_cast<float>(sz[i] * ic);
  }
  m.indices = std::move(nidx);
}

/// Loads one real 125 um OpenEar PLY mesh registered into CT Head space (optional mirror to Left ear).
bool load_registered_openear_mesh(
    const std::filesystem::path& ply_path, const HeadAnchor& anchor, const std::string& name,
    const std::string& fma, BoneMaterialKind mat, float hu, bool mirror_left,
    const Vec3& extra_shift_m, ProceduralBoneMesh& out, float simplify_cell_mm = 0.0f) {
  ProceduralBoneMesh raw;
  if (!std::filesystem::exists(ply_path) || !load_openear_ply_mm(ply_path, raw)) return false;
  if (simplify_cell_mm > 0.05f) simplify_raw_openear_mm(raw, simplify_cell_mm);

  out.fma_id = fma;
  out.name = name;
  out.material = mat;
  out.hounsfield_units = hu;
  out.represented_bone_count = 0u;
  out.indices = std::move(raw.indices);
  const size_t nv = raw.positions.size() / 3u;
  out.positions.resize(nv * 3u);
  for (size_t i = 0; i < nv; ++i) {
    Vec3 p = map_openear_mm_to_ct(
        anchor, raw.positions[i * 3u], raw.positions[i * 3u + 1u], raw.positions[i * 3u + 2u], mirror_left);
    p = p + extra_shift_m;
    out.positions[i * 3u + 0u] = p.x;
    out.positions[i * 3u + 1u] = p.y;
    out.positions[i * 3u + 2u] = p.z;
  }
  if (mirror_left) {
    for (size_t t = 0; t + 2 < out.indices.size(); t += 3u) {
      std::swap(out.indices[t + 1u], out.indices[t + 2u]);
    }
  }
  compute_normals(out, 228u);
  return true;
}

/// Synthesizes procedural anatomical petrous bone shell when no CT Temporal_R mesh is passed.
ProceduralBoneMesh make_fallback_petrous_pyramid(const HeadAnchor& a) {
  ProceduralBoneMesh m;
  m.fma_id = "FMA:52737";
  m.name = "Temporal_R_PetrousFallback";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1520.0f;
  m.represented_bone_count = 1u;
  // Petrous pyramid wedge extending anteromedially from mastoid base to petrous apex
  const Vec3 base_lat = a.tymp_r + Vec3{-0.018f, -0.002f, -0.012f};
  const Vec3 mid_pyr = a.tymp_r + Vec3{0.006f, 0.001f, 0.000f};
  const Vec3 apex_med = a.tymp_r + Vec3{0.028f, 0.003f, 0.014f};
  append_tube(m, {base_lat, mid_pyr, apex_med}, {0.018f, 0.013f, 0.0065f}, 14, 226u, true);
  // Squamous temporal plate rising laterally
  append_ellipsoid(m, a.tymp_r + Vec3{-0.017f, 0.020f, 0.004f}, {0.004f, 0.026f, 0.028f}, 10, 14, 232u);
  // Mastoid process descending posterolaterally
  append_ellipsoid(m, a.tymp_r + Vec3{-0.014f, -0.018f, -0.014f}, {0.011f, 0.016f, 0.012f}, 10, 12, 220u);
  compute_normals(m, 228u);
  return m;
}

/// Appends the complete set of petrous apex & skull-base surgical micro-canals for one side (Right or Left).
void append_petrous_apex_micro_structures(
    ProceduralSkeleton& skel, const HeadAnchor& a, const BodyGenome& genome, bool mirror_left,
    bool include_mastoid_air_cells, bool include_openear_fallbacks, const std::filesystem::path& oe_dir) {
  const std::string sfx = mirror_left ? "_L" : "_R";
  const float sx = mirror_left ? -1.0f : 1.0f;  // +1 on Right (medial is +X), -1 on Left (medial is -X)
  auto pt = [&](float dx_med, float dy_sup, float dz_ant) -> Vec3 {
    // Local anatomical offsets in meters relative to tympanic cavity center!
    const Vec3 r{a.tymp_r.x + dx_med, a.tymp_r.y + dy_sup, a.tymp_r.z + dz_ant};
    return mirror_left ? Vec3{2.0f * a.ctr.x - r.x, r.y, r.z} : r;
  };
  (void)sx;

  const auto& tm = genome.temporal_micro;
  // Anterior sigmoid sinus displacement relative to nominal 11.8 mm EAC-sigmoid distance (PMID:8891487)
  const float sig_shift_z = static_cast<float>((11.8 - tm.sigmoid_sinus_depth_mm) * 0.001);
  const float sig_shift_x = static_cast<float>((11.8 - tm.sigmoid_sinus_depth_mm) * 0.00045) * (mirror_left ? 1.0f : -1.0f);

  // 1. Real 125 um OpenEar inner ear labyrinth + neurovascular channels (with exact anatomical fallbacks)
  const bool have_st = std::filesystem::exists(oe_dir / "01_Scala_Tympani.ply");
  const bool have_sv = std::filesystem::exists(oe_dir / "02_Scala_Vestibuli.ply");
  const bool have_fn = std::filesystem::exists(oe_dir / "06_Facial_Nerve.ply");
  const bool have_ct = std::filesystem::exists(oe_dir / "07_Chorda_Tympani.ply");
  const bool have_cv = std::filesystem::exists(oe_dir / "08_Cochleovestibular_Nerve.ply");
  const bool have_tm = std::filesystem::exists(oe_dir / "09_Tympanic_Membrane.ply");
  const bool have_eac = std::filesystem::exists(oe_dir / "10_External_Auditory_Canal.ply");
  const bool have_sd = std::filesystem::exists(oe_dir / "11_Sinus_Dura.ply");
  const bool have_ica = std::filesystem::exists(oe_dir / "12_Carotis_Interna.ply");

  auto dir_pt = [&](float dx_med, float dy_sup, float dz_ant) -> Vec3 {
    return {mirror_left ? -dx_med : dx_med, dy_sup, dz_ant};
  };

  // Labyrinth (2.5-turn Cochlea + Vestibule + 3 Orthogonal Semicircular Canals directly under Eminentia Arcuata!)
  if (have_st && have_sv) {
    ProceduralBoneMesh m_st, m_sv;
    // Preserve native 125 um manifold OpenEar resolution (0.0f) so cochlear turns & ampullae stay crisp and non-manifold-free
    if (load_registered_openear_mesh(
            oe_dir / "01_Scala_Tympani.ply", a, "OpenEar_ScalaTympani" + sfx, "FMA:61337",
            BoneMaterialKind::LabyrinthMembrane, 165.0f, mirror_left, {}, m_st, 0.0f)) {
      skel.parts.push_back(std::move(m_st));
    }
    if (load_registered_openear_mesh(
            oe_dir / "02_Scala_Vestibuli.ply", a, "OpenEar_VestibuleSemicircularCanals" + sfx, "FMA:60184",
            BoneMaterialKind::LabyrinthMembrane, 170.0f, mirror_left, {}, m_sv, 0.0f)) {
      skel.parts.push_back(std::move(m_sv));
    }
  } else if (include_openear_fallbacks) {
    ProceduralBoneMesh lab;
    lab.fma_id = "FMA:60184";
    lab.name = "BonyLabyrinth_EminentiaArcuata" + sfx;
    lab.material = BoneMaterialKind::LabyrinthMembrane;
    lab.hounsfield_units = 170.0f;

    // 1a. Vestibule (Vestibulum) positioned directly medial to the Stapes footplate / Oval Window (+3.48, -0.88, -2.69 mm)
    const Vec3 vest_ctr = pt(0.0044f, -0.0002f, -0.0036f);
    append_oriented_ellipsoid(lab, vest_ctr, dir_pt(1.0f, 0.0f, 0.0f), dir_pt(0.0f, 1.0f, 0.0f),
                              0.0023f, 0.0028f, 0.0026f, 14, 22, 236u);

    // 1b. Three strictly mutually orthogonal Semicircular Canals in clinical Reid's-plane basis + distinct Ampullae & Crus commune
    // Compute basis in right-ear local coordinates first, then mirror via dir_pt so L/R ears are exact chiral mirror images!
    const Vec3 n_lat_r = normalize({-0.08f, 0.866f, 0.494f});
    const Vec3 n_ant_r = normalize(cross(n_lat_r, {-0.707f, 0.0f, 0.707f}));
    const Vec3 n_post_r = cross(n_lat_r, n_ant_r);
    const Vec3 n_lat = dir_pt(n_lat_r.x, n_lat_r.y, n_lat_r.z);
    const Vec3 n_ant = dir_pt(n_ant_r.x, n_ant_r.y, n_ant_r.z);
    const Vec3 n_post = dir_pt(n_post_r.x, n_post_r.y, n_post_r.z);
    const Vec3 crus_top = pt(0.0028f, 0.0042f, -0.0068f);

    auto append_scc_with_ampulla = [&](const Vec3& arc_ctr, const Vec3& ax_u, const Vec3& ax_v,
                                       float major_r, float minor_r, float amp_r, float ang0, float ang1) {
      constexpr int kSteps = 28;
      std::vector<Vec3> pts;
      std::vector<float> rads;
      pts.reserve(kSteps + 1);
      rads.reserve(kSteps + 1);
      for (int i = 0; i <= kSteps; ++i) {
        const float f = static_cast<float>(i) / static_cast<float>(kSteps);
        const float ang = ang0 + (ang1 - ang0) * f;
        pts.push_back(arc_ctr + ax_u * (std::cos(ang) * major_r) + ax_v * (std::sin(ang) * major_r));
        // Smooth physiological dilation at the ampullary end (f ~ 0.10) tapering cleanly to slender canal duct
        const float amp_env = std::exp(-std::pow((f - 0.10f) / 0.11f, 2.0f));
        rads.push_back(minor_r + (amp_r - minor_r) * amp_env);
      }
      append_tube(lab, pts, rads, 16, 236u, true);
      // Distinct osseous ampulla bulb (Ampulla ossea)
      append_oriented_ellipsoid(lab, pts[3], ax_u, ax_v, amp_r * 1.08f, amp_r * 1.08f, amp_r * 0.96f, 12, 18, 238u);
    };

    // Anterior (Superior) semicircular canal directly under Eminentia arcuata (plane normal = n_ant)
    append_scc_with_ampulla(pt(0.0022f, 0.0042f, -0.0052f), n_post, n_lat, 0.0036f, 0.00062f, 0.00105f, -0.45f, kPi + 0.35f);
    // Posterior semicircular canal strictly orthogonal to anterior canal (plane normal = n_post)
    append_scc_with_ampulla(pt(0.0008f, 0.0012f, -0.0074f), n_ant, n_lat, 0.0034f, 0.00060f, 0.00102f, -1.35f, 1.85f);
    // Lateral (Horizontal) semicircular canal strictly orthogonal to anterior & posterior (plane normal = n_lat)
    append_scc_with_ampulla(pt(-0.0002f, 0.0004f, -0.0068f), n_ant, n_post, 0.0030f, 0.00058f, 0.00098f, -1.15f, 2.25f);
    // Shared Crus osseum commune uniting anterior & posterior canals into the posterior-superior vestibule
    append_smooth_tube(lab, {crus_top, pt(0.0036f, 0.0022f, -0.0052f), vest_ctr},
                       {0.00072f, 0.00084f, 0.00105f}, 16, 2, 236u, true);

    // 1c. True 2.5-turn logarithmic-helical Cochlear Spiral Canal (Canalis spiralis cochleae, Erixon PMID:18957901)
    const Vec3 mod_base = pt(0.0046f, -0.0024f, -0.0028f);
    const Vec3 mod_apex = pt(0.0106f, -0.0021f, -0.0021f);
    const Vec3 mod_ax_r = normalize({0.0060f, 0.0003f, 0.0007f});
    const Vec3 coch_u_r = normalize(cross(mod_ax_r, {0.0f, 1.0f, 0.0f}));
    const Vec3 coch_v_r = cross(mod_ax_r, coch_u_r);
    const Vec3 mod_ax = dir_pt(mod_ax_r.x, mod_ax_r.y, mod_ax_r.z);
    const float mod_len = length(mod_apex - mod_base);
    const Vec3 coch_u = dir_pt(coch_u_r.x, coch_u_r.y, coch_u_r.z);
    const Vec3 coch_v = dir_pt(coch_v_r.x, coch_v_r.y, coch_v_r.z);
    constexpr int kCochSteps = 96;
    std::vector<Vec3> coch_pts;
    std::vector<float> coch_r;
    coch_pts.reserve(kCochSteps + 1);
    coch_r.reserve(kCochSteps + 1);
    for (int i = 0; i <= kCochSteps; ++i) {
      const float t = static_cast<float>(i) / static_cast<float>(kCochSteps);
      const float ang = -0.35f + t * 5.0f * kPi;  // Exact 2.5 turns (900 deg) from basal hook to helicotrema!
      const float r_spiral = 0.00335f * std::pow(1.0f - 0.81f * t, 0.92f);
      const float axial = mod_len * std::pow(t, 0.88f);
      coch_pts.push_back(mod_base + mod_ax * axial + coch_u * (std::cos(ang) * r_spiral) + coch_v * (std::sin(ang) * r_spiral));
      coch_r.push_back(0.00102f * (1.0f - 0.56f * t));
    }
    append_tube(lab, coch_pts, coch_r, 16, 238u, true);
    // Central conical Modiolus core + basal vestibular hook connecting cochlea to vestibule
    append_tube(lab, {mod_base, mod_base + mod_ax * (mod_len * 0.55f), mod_apex},
                {0.00165f, 0.00105f, 0.00048f}, 16, 232u, true);
    append_smooth_tube(lab, {vest_ctr, pt(0.0040f, -0.0018f, -0.0030f), coch_pts.front()},
                       {0.00125f, 0.00112f, 0.00102f}, 16, 2, 236u, true);
    compute_normals(lab, 236u);
    skel.parts.push_back(std::move(lab));
  }

  // 1d. Vestibule Oval Window (Fenestra vestibuli) & Round Window (Fenestra cochleae) Bony Annular Rims +
  //     Secondary Tympanic Membrane & Promontory Bridge (always synthesized for exact Stapes footplate seating!)
  {
    ProceduralBoneMesh win;
    win.fma_id = "FMA:56947";
    win.name = "VestibuleWindows_OvalRoundRim" + sfx;
    win.material = BoneMaterialKind::LabyrinthMembrane;
    win.hounsfield_units = 185.0f;

    // Oval window rim seated flush around Stapes footplate at (+3.48, -0.88, -2.69 mm)
    // OpenEar stapes footplate major/minor axes mapped via (dx=+oz, dy=-oy, dz=+ox)
    const Vec3 ow_ctr = pt(0.00348f, -0.00088f, -0.00269f);
    const Vec3 ow_u = normalize(dir_pt(-0.14f, -0.52f, 0.84f));
    const Vec3 ow_v_raw = dir_pt(-0.06f, -0.85f, -0.52f);
    const Vec3 ow_v = normalize(ow_v_raw - ow_u * dot(ow_v_raw, ow_u));
    append_closed_torus(win, ow_ctr, ow_u, ow_v, 0.00148f, 0.00076f, 0.00022f, 32, 14, 240u);

    // Round window niche rim (Fenestra cochleae) posterinferior at Scala Tympani basal end (+3.01, -3.21, -3.92 mm)
    const Vec3 rw_ctr = pt(0.00301f, -0.00321f, -0.00392f);
    const Vec3 rw_u = normalize(dir_pt(-0.22f, 0.35f, 0.91f));
    const Vec3 rw_v_raw = dir_pt(0.32f, 0.92f, -0.22f);
    const Vec3 rw_v = normalize(rw_v_raw - rw_u * dot(rw_v_raw, rw_u));
    append_closed_torus(win, rw_ctr, rw_u, rw_v, 0.00095f, 0.00082f, 0.00020f, 28, 14, 236u);
    // Secondary tympanic membrane sealing round window niche (flattened convex-inward dome)
    append_oriented_ellipsoid(win, rw_ctr, rw_u, rw_v, 0.00082f, 0.00070f, 0.00014f, 12, 18, 224u);

    // Subiculum / cochlear promontory bony septum ridge bridging oval and round window niches
    append_smooth_tube(win, {
        pt(0.00335f, -0.00170f, -0.00295f),
        pt(0.00310f, -0.00215f, -0.00335f),
        pt(0.00325f, -0.00255f, -0.00370f),
    }, {0.00026f, 0.00032f, 0.00024f}, 12, 1, 230u, true);

    compute_normals(win, 236u);
    skel.parts.push_back(std::move(win));
  }

  // Facial Nerve (CN VII) + Chorda Tympani + Cochleovestibular Nerve (CN VIII in Meatus Acusticus Internus!)
  if (have_fn) {
    ProceduralBoneMesh m_fn;
    if (load_registered_openear_mesh(
            oe_dir / "06_Facial_Nerve.ply", a, "OpenEar_FacialNerve_CN7" + sfx, "FMA:50868",
            BoneMaterialKind::NeuralCanal, 55.0f, mirror_left, {}, m_fn, 0.55f)) {
      skel.parts.push_back(std::move(m_fn));
    }
  } else if (include_openear_fallbacks) {
    ProceduralBoneMesh fn;
    fn.fma_id = "FMA:50868";
    fn.name = "FacialNerveCanal_CN7" + sfx;
    fn.material = BoneMaterialKind::NeuralCanal;
    fn.hounsfield_units = 55.0f;
    // IAM -> labyrinthine segment -> Ganglion geniculi -> tympanic segment -> mastoid segment -> stylomastoid foramen!
    append_tube(fn, {
        pt(0.017f, 0.002f, -0.003f), pt(0.010f, 0.003f, 0.001f), pt(0.007f, 0.0045f, 0.0045f),
        pt(0.002f, 0.0025f, 0.001f), pt(-0.003f, -0.001f, -0.004f), pt(-0.004f, -0.014f, -0.005f),
    }, {0.0013f, 0.0011f, 0.0018f, 0.0012f, 0.0013f, 0.0014f}, 10, 236u, true);
    compute_normals(fn, 235u);
    skel.parts.push_back(std::move(fn));
  }
  if (have_ct) {
    ProceduralBoneMesh m_ct;
    if (load_registered_openear_mesh(
            oe_dir / "07_Chorda_Tympani.ply", a, "OpenEar_ChordaTympani" + sfx, "FMA:53214",
            BoneMaterialKind::NeuralCanal, 50.0f, mirror_left, {}, m_ct)) {
      skel.parts.push_back(std::move(m_ct));
    }
  }
  if (have_cv) {
    ProceduralBoneMesh m_cv;
    if (load_registered_openear_mesh(
            oe_dir / "08_Cochleovestibular_Nerve.ply", a, "OpenEar_MeatusAcusticusInternus_CN8" + sfx, "FMA:50869",
            BoneMaterialKind::NeuralCanal, 55.0f, mirror_left, {}, m_cv, 0.55f)) {
      skel.parts.push_back(std::move(m_cv));
    }
  } else if (include_openear_fallbacks) {
    ProceduralBoneMesh cv;
    cv.fma_id = "FMA:50869";
    cv.name = "MeatusAcusticusInternus_CN8" + sfx;
    cv.material = BoneMaterialKind::NeuralCanal;
    cv.hounsfield_units = 55.0f;
    // Posterior petrous face porus acusticus internus (~5 mm dia, ~10 mm canal length)
    append_tube(cv, {pt(0.018f, 0.001f, -0.005f), pt(0.013f, 0.001f, -0.002f), pt(0.008f, 0.000f, 0.001f)},
                {0.0024f, 0.0021f, 0.0017f}, 10, 232u, true);
    compute_normals(cv, 232u);
    skel.parts.push_back(std::move(cv));
  }

  // Tympanic Membrane & External Auditory Canal (only in unilateral temporal specimen to avoid cluttering full skull base)
  if (include_mastoid_air_cells) {
    if (have_tm) {
      ProceduralBoneMesh m_tm;
      if (load_registered_openear_mesh(
              oe_dir / "09_Tympanic_Membrane.ply", a, "OpenEar_TympanicMembrane" + sfx, "FMA:9595",
              BoneMaterialKind::LabyrinthMembrane, 90.0f, mirror_left, {}, m_tm, 0.0f)) {
        skel.parts.push_back(std::move(m_tm));
      }
    }
    if (have_eac) {
      ProceduralBoneMesh m_eac;
      if (load_registered_openear_mesh(
              oe_dir / "10_External_Auditory_Canal.ply", a, "OpenEar_ExternalAuditoryCanal" + sfx, "FMA:61734",
              BoneMaterialKind::AirCellCavity, -900.0f, mirror_left, {}, m_eac, 0.0f)) {
        skel.parts.push_back(std::move(m_eac));
      }
    }
  }

  // Internal Carotid Artery inside Canalis Caroticus -> Foramen Lacerum (PMID:31347511)
  if (have_ica) {
    ProceduralBoneMesh m_ica;
    if (load_registered_openear_mesh(
            oe_dir / "12_Carotis_Interna.ply", a, "OpenEar_CanalisCaroticus_ICA" + sfx, "FMA:3947",
            BoneMaterialKind::ArterialCanal, 60.0f, mirror_left, {}, m_ica, 0.65f)) {
      skel.parts.push_back(std::move(m_ica));
    }
  } else if (include_openear_fallbacks) {
    ProceduralBoneMesh ica;
    ica.fma_id = "FMA:3947";
    ica.name = "CanalisCaroticus_ICA" + sfx;
    ica.material = BoneMaterialKind::ArterialCanal;
    ica.hounsfield_units = 60.0f;
    // Vertical petrous ascent -> genu -> horizontal petrous course anteromedially to Foramen Lacerum!
    append_tube(ica, {
        pt(0.005f, -0.018f, 0.005f), pt(0.007f, -0.007f, 0.007f), pt(0.012f, -0.003f, 0.011f),
        pt(0.022f, -0.001f, 0.016f), pt(0.029f, 0.003f, 0.019f),
    }, {0.0029f, 0.0028f, 0.0027f, 0.0027f, 0.0026f}, 12, 232u, true);
    compute_normals(ica, 232u);
    skel.parts.push_back(std::move(ica));
  }

  // Dural Sigmoid Sinus & Transverse Junction (Sulcus sinus sigmoidei) — smooth multi-station S-curve
  // hugging the posterior mastoid groove (displaced by `sigmoid_sinus_depth_mm`, avoids OpenEar microtome box)!
  (void)have_sd;
  if (include_mastoid_air_cells) {
    ProceduralBoneMesh sig;
    sig.fma_id = "FMA:50772";
    sig.name = "SulcusSinusSigmoidei" + sfx;
    sig.material = BoneMaterialKind::VenousSinusGroove;
    sig.hounsfield_units = 65.0f;
    // Smooth C2 multi-station S-curve along the posterior mastoid groove into the jugular bulb (radius 2.9-3.6 mm)
    append_smooth_tube(sig, {
        pt( 0.006f + sig_shift_x,  0.0115f, -0.0290f + sig_shift_z),
        pt(-0.001f + sig_shift_x,  0.0110f, -0.0265f + sig_shift_z),
        pt(-0.007f + sig_shift_x,  0.0095f, -0.0235f + sig_shift_z),
        pt(-0.010f + sig_shift_x,  0.0060f, -0.0205f + sig_shift_z),
        pt(-0.010f + sig_shift_x,  0.0015f, -0.0180f + sig_shift_z),
        pt(-0.009f + sig_shift_x, -0.0030f, -0.0160f + sig_shift_z),
        pt(-0.006f + sig_shift_x, -0.0075f, -0.0145f + sig_shift_z),
        pt(-0.002f + sig_shift_x, -0.0110f, -0.0130f + sig_shift_z),
        pt( 0.002f + sig_shift_x * 0.5f, -0.0135f, -0.0108f + sig_shift_z * 0.5f),
        pt( 0.006f,               -0.0150f, -0.0085f),
        pt( 0.009f,               -0.0155f, -0.0065f),
    }, {0.0029f, 0.0031f, 0.0033f, 0.0035f, 0.0035f, 0.0034f, 0.0033f, 0.0033f, 0.0035f, 0.0038f, 0.0036f},
                16, 2, 226u, true);
    compute_normals(sig, 226u);
    skel.parts.push_back(std::move(sig));
  }

  // 2. C++26 Synthesized Petrous Pyramid Surgical Micro-Structures (covering 100% of MedUniver 682!)
  // 2a. Petrosphenoidal Ligament of Gruber (`lig. petrosphenoidale`, PMID:35095019, PMID:24294562)
  {
    ProceduralBoneMesh gruber;
    gruber.fma_id = "FMA:59090";
    gruber.name = "GruberLigament_Petrosphenoidale" + sfx;
    gruber.material = (tm.gruber_ligament_ossification_01 >= 0.40)
                          ? BoneMaterialKind::SyndesmophyteOssification
                          : BoneMaterialKind::CostalCartilage;
    gruber.hounsfield_units = static_cast<float>(120.0 + 1250.0 * tm.gruber_ligament_ossification_01);
    const float rad = static_cast<float>(0.00085 + 0.00095 * tm.gruber_ligament_ossification_01);
    // Bridges petrous apex spine to dorsum sellae / posterior clinoid process above Dorello's canal!
    append_tube(gruber, {
        pt(0.025f, 0.0055f, 0.010f), pt(0.030f, 0.0072f, 0.014f), pt(0.034f, 0.0082f, 0.017f),
    }, {rad * 1.25f, rad, rad * 1.15f}, 10, 236u, true);
    compute_normals(gruber, 235u);
    skel.parts.push_back(std::move(gruber));
  }

  // 2b. Dorello's Canal contents: Abducens Nerve (CN VI) + Inferior Petrosal Sinus directly UNDER Gruber's ligament!
  {
    ProceduralBoneMesh cn6;
    cn6.fma_id = "FMA:50867";
    cn6.name = "DorelloCanal_AbducensNerve_CN6" + sfx;
    cn6.material = BoneMaterialKind::NeuralCanal;
    cn6.hounsfield_units = 52.0f;
    append_tube(cn6, {
        pt(0.029f, -0.001f, 0.003f), pt(0.029f, 0.0035f, 0.012f), pt(0.029f, 0.0050f, 0.020f),
    }, {0.0010f, 0.0010f, 0.0010f}, 8, 238u, true);
    compute_normals(cn6, 236u);
    skel.parts.push_back(std::move(cn6));

    ProceduralBoneMesh ips;
    ips.fma_id = "FMA:50774";
    ips.name = "DorelloCanal_InferiorPetrosalSinus" + sfx;
    ips.material = BoneMaterialKind::VenousSinusGroove;
    ips.hounsfield_units = 62.0f;
    // Runs along petroclival fissure from cavernous sinus through Dorello's canal down to jugular bulb!
    append_smooth_tube(ips, {
        pt(0.030f, 0.0040f, 0.018f), pt(0.027f, 0.0022f, 0.011f),
        pt(0.020f, -0.0055f, 0.001f), pt(0.011f, -0.0120f, -0.007f),
    }, {0.0016f, 0.0015f, 0.0017f, 0.0021f}, 12, 2, 226u, true);
    compute_normals(ips, 226u);
    skel.parts.push_back(std::move(ips));
  }

  // 2c. Hiatus Canalis Facialis (GSPN groove on anterior petrous surface -> Foramen Lacerum) + Impressio Trigemini (Meckel's cave!)
  {
    ProceduralBoneMesh gspn;
    gspn.fma_id = "FMA:53226";
    gspn.name = "HiatusCanalisFacialis_GSPN" + sfx;
    gspn.material = BoneMaterialKind::NeuralCanal;
    gspn.hounsfield_units = 50.0f;
    // Subtle geniculate ganglion -> smooth curved GSPN hugging anterior petrous slope into foramen lacerum
    append_ellipsoid(gspn, pt(0.0090f, 0.0032f, 0.0050f), {0.0013f, 0.0010f, 0.0013f}, 8, 10, 236u);
    append_smooth_tube(gspn, {
        pt(0.0095f, 0.0032f, 0.0055f), pt(0.0155f, 0.0022f, 0.0100f), pt(0.0225f, 0.0012f, 0.0145f),
    }, {0.00070f, 0.00062f, 0.00050f}, 10, 2, 235u, true);
    compute_normals(gspn, 235u);
    skel.parts.push_back(std::move(gspn));

    ProceduralBoneMesh trig;
    trig.fma_id = "FMA:52616";
    trig.name = "ImpressioTrigemini_MeckelCave_CN5" + sfx;
    trig.material = BoneMaterialKind::NeuralCanal;
    trig.hounsfield_units = 56.0f;
    // Semilunar Gasserian trigeminal ganglion nestled smoothly in Impressio trigemini on anterior petrous apex!
    append_ellipsoid(trig, pt(0.023f, 0.0032f, 0.0105f), {0.0040f, 0.0019f, 0.0036f}, 10, 14, 236u);
    // Smooth Chaikin-curved sensory root + V1/V2/V3 branches tapering gracefully into their foramina!
    append_smooth_tube(trig, {
        pt(0.0215f, 0.0022f, 0.0020f), pt(0.0225f, 0.0030f, 0.0065f), pt(0.0230f, 0.0032f, 0.0100f),
    }, {0.0016f, 0.0018f, 0.0019f}, 10, 2, 234u, true);
    append_smooth_tube(trig, {
        pt(0.0240f, 0.0032f, 0.0120f), pt(0.0252f, 0.0036f, 0.0170f), pt(0.0262f, 0.0040f, 0.0220f),
    }, {0.0012f, 0.0010f, 0.00075f}, 10, 2, 234u, true);  // V1 -> SOF
    append_smooth_tube(trig, {
        pt(0.0220f, 0.0028f, 0.0120f), pt(0.0220f, 0.0020f, 0.0170f), pt(0.0220f, 0.0012f, 0.0220f),
    }, {0.0013f, 0.0011f, 0.00085f}, 10, 2, 234u, true);  // V2 -> foramen rotundum
    append_smooth_tube(trig, {
        pt(0.0195f, 0.0024f, 0.0110f), pt(0.0182f, -0.0005f, 0.0140f), pt(0.0170f, -0.0045f, 0.0165f),
    }, {0.0015f, 0.0013f, 0.0010f}, 10, 2, 234u, true);  // V3 -> foramen ovale
    compute_normals(trig, 235u);
    skel.parts.push_back(std::move(trig));
  }

  // 2d. Apertura Externa Aquaeductus Vestibuli & Saccus Endolymphaticus (posterior petrous face below fossa subarcuata!)
  {
    ProceduralBoneMesh aq;
    aq.fma_id = "FMA:61294";
    aq.name = "AquaeductusVestibuli_EndolymphaticSac" + sfx;
    aq.material = BoneMaterialKind::LabyrinthMembrane;
    aq.hounsfield_units = 140.0f;
    append_smooth_tube(aq, {
        pt(0.0055f, 0.0015f, -0.002f), pt(0.0065f, 0.0005f, -0.0075f), pt(0.0075f, -0.0015f, -0.0115f),
    }, {0.00075f, 0.00085f, 0.0015f}, 16, 3, 234u, true);
    append_ellipsoid(aq, pt(0.0075f, -0.0025f, -0.0125f), {0.0026f, 0.0032f, 0.0011f}, 14, 20, 234u);
    compute_normals(aq, 234u);
    skel.parts.push_back(std::move(aq));
  }

  // 2e. Canalis Musculotubarius (lateral to internal carotid canal: Eustachian tube + m. tensor tympani semicanals!)
  {
    ProceduralBoneMesh mt;
    mt.fma_id = "FMA:55638";
    mt.name = "CanalisMusculotubarius" + sfx;
    mt.material = BoneMaterialKind::AirCellCavity;
    mt.hounsfield_units = -780.0f;
    append_smooth_tube(mt, {
        pt(0.003f, -0.002f, 0.005f), pt(0.010f, -0.004f, 0.012f), pt(0.017f, -0.006f, 0.019f),
    }, {0.0017f, 0.0016f, 0.0019f}, 18, 3, 214u, true);
    compute_normals(mt, 214u);
    skel.parts.push_back(std::move(mt));
  }

  // 2f. Superior Petrosal Sinus hugging the superior petrous crest & terminating cleanly INTO the transverse-sigmoid junction!
  {
    ProceduralBoneMesh sps;
    sps.fma_id = "FMA:50773";
    sps.name = "SinusPetrosusSuperior" + sfx;
    sps.material = BoneMaterialKind::VenousSinusGroove;
    sps.hounsfield_units = 62.0f;
    // Lateral endpoint anchored directly inside the transverse-sigmoid sinus elbow (zero overshooting blue stick!)
    const Vec3 ts_junc{
        a.ctr.x + (mirror_left ? 1.0f : -1.0f) * a.half.x * 0.63f,
        a.ctr.y - a.half.y * 0.39f,
        a.ctr.z - a.half.z * 0.44f + sig_shift_z * 0.6f,
    };
    append_smooth_tube(sps, {
        pt(0.028f, 0.0032f, 0.013f),
        pt(0.016f, 0.0038f, 0.004f),
        pt(0.004f, 0.0040f, -0.005f),
        ts_junc,
    }, {0.0013f, 0.0014f, 0.0016f, 0.0019f}, 12, 3, 226u, true);
    compute_normals(sps, 226u);
    skel.parts.push_back(std::move(sps));
  }

  // 2g. Antrum Mastoideum & Cellulae Mastoideae (fixed topology scaled smoothly by MastoidPneumatizationType!)
  if (include_mastoid_air_cells) {
    ProceduralBoneMesh cells;
    cells.fma_id = "FMA:55640";
    cells.name = "MastoidAirCells_Antrum" + sfx;
    cells.material = BoneMaterialKind::AirCellCavity;
    cells.hounsfield_units = -920.0f;
    const float pneu_scale =
        (tm.mastoid_pneumatization == MastoidPneumatizationType::Sclerotic)
            ? 0.42f
            : ((tm.mastoid_pneumatization == MastoidPneumatizationType::Diploic) ? 0.72f : 1.0f);
    const float vol_fac = std::clamp(static_cast<float>(std::cbrt(tm.mastoid_air_cell_volume_cm3 / 11.5)), 0.50f, 1.35f) * pneu_scale;
    // Mastoid antrum immediately posterior to epitympanum (aditus ad antrum)
    append_ellipsoid(cells, pt(-0.005f, 0.003f, -0.010f), {0.0038f * vol_fac, 0.0042f * vol_fac, 0.0045f * vol_fac}, 16, 24, 200u);
    // 14 honeycomb mastoid air cells descending posterolaterally toward mastoid tip (always fixed count for morph=1!)
    static constexpr std::array<std::array<float, 4>, 14> kCells = {{
        {-0.009f, -0.001f, -0.013f, 0.0028f}, {-0.012f, -0.005f, -0.016f, 0.0025f},
        {-0.007f, -0.006f, -0.012f, 0.0024f}, {-0.011f, -0.010f, -0.014f, 0.0026f},
        {-0.014f, -0.013f, -0.017f, 0.0024f}, {-0.009f, -0.015f, -0.012f, 0.0022f},
        {-0.012f, -0.018f, -0.015f, 0.0023f}, {-0.007f,  0.006f, -0.014f, 0.0022f},
        {-0.011f,  0.004f, -0.017f, 0.0024f}, {-0.013f, -0.002f, -0.020f, 0.0022f},
        {-0.015f, -0.008f, -0.019f, 0.0021f}, {-0.010f, -0.012f, -0.021f, 0.0020f},
        {-0.005f,  0.000f, -0.016f, 0.0021f}, {-0.013f, -0.016f, -0.012f, 0.0020f},
    }};
    for (const auto& c : kCells) {
      const float r = c[3] * vol_fac;
      append_ellipsoid(cells, pt(c[0], c[1], c[2]), {r, r * 1.08f, r * 0.96f}, 14, 20, 198u);
    }
    compute_normals(cells, 192u);
    skel.parts.push_back(std::move(cells));
  }
}

}  // namespace

/// Synthesizes a watertight sculpted 3-sided Pars Petrosa bony pyramid housing (anterior cerebral face
/// with Eminentia arcuata, Tegmen tympani & Impressio trigemini; posterior cerebellar face with Porus
/// acusticus internus collar; inferior carotid/jugular base; seamlessly fused to the lateral CT Temporal_R
/// squamous/mastoid shell so Bone mode shows a real solid anatomical pyramid and X-Ray/Slice reveal all canals!).
ProceduralBoneMesh make_sculpted_petrous_pyramid_housing(const HeadAnchor& a, const BodyGenome& genome) {
  ProceduralBoneMesh m;
  m.fma_id = "FMA:52879";
  m.name = "Temporal_R_PetrousPyramidHousing";
  m.material = BoneMaterialKind::CorticalBone;
  m.hounsfield_units = 1580.0f;  // Petrous bone is the densest cortical bone in the adult human body!
  m.represented_bone_count = 0u;

  // Axis sweeps from posterolateral mastoid junction (-21.5, -2.2, -13 mm) anteromedially to petrous apex (+25.5, +2.0, +11.5 mm)
  const Vec3 p_base = a.tymp_r + Vec3{-0.0215f, -0.0022f, -0.0130f};
  const Vec3 p_apex = a.tymp_r + Vec3{ 0.0255f,  0.0020f,  0.0115f};
  const Vec3 axis = normalize(p_apex - p_base);
  const Vec3 up_ref{0.0f, 1.0f, 0.0f};
  const Vec3 side = normalize(cross(axis, up_ref));  // Anterolateral vs posteromedial perpendicular
  const Vec3 up = normalize(cross(side, axis));

  constexpr int kRings = 32;
  constexpr int kSegs = 44;
  const uint32_t base_v = 0u;
  const float tegmen_fac = static_cast<float>(std::clamp(genome.temporal_micro.tegmen_tympani_thickness_mm / 1.1, 0.55, 1.45));

  for (int r = 0; r <= kRings; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRings);  // 0 = lateral mastoid base .. 1 = medial petrous apex
    const Vec3 ctr = p_base * (1.0f - u) + p_apex * u;
    // Pyramid tapers organically from flared mastoid base (~18x16.5 mm, sealing flush into Temporal_R) to rounded petrous apex (~5.5x4.8 mm)
    const float taper = std::pow(1.0f - 0.66f * u, 0.85f);
    // Smooth spherical-dome rounding at both lateral base and medial apex (zero flat faceted rims!)
    const float cap_env = std::sqrt(std::max(0.03f, 4.0f * u * (1.0f - u)));
    const float r_side = (0.0180f * taper) * (0.28f + 0.72f * std::pow(cap_env, 0.42f));
    const float r_up   = (0.0165f * taper) * (0.28f + 0.72f * std::pow(cap_env, 0.42f));

    for (int s = 0; s < kSegs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
      const float cs = std::cos(th), sn = std::sin(th);
      // 3-sided rounded triangular prism profile: smooth superior petrous crest (sn ~ +1), broad inferior base
      const float tri_mod = 1.0f + 0.13f * std::sin(3.0f * th - 0.5f * kPi);
      float ls = cs * r_side * tri_mod;
      float lu = sn * r_up * tri_mod;

      // Sculpt Eminentia arcuata ridge directly over the superior semicircular canal (u ~ 0.48..0.60, superior face sn > 0.4)
      const float u_em = (u - 0.52f) / 0.11f;
      if (sn > 0.35f && std::fabs(u_em) < 2.2f) {
        const float em_env = std::exp(-u_em * u_em) * (sn - 0.35f) / 0.65f;
        lu += (genome.temporal_micro.superior_canal_dehiscence ? -0.0012f : 0.0024f) * em_env;
      }
      // Sculpt Tegmen tympani thin roof plateau laterally over tympanic cavity (u ~ 0.28..0.46, anterosuperior)
      const float u_teg = (u - 0.36f) / 0.12f;
      if (sn > 0.25f && cs > 0.15f && std::fabs(u_teg) < 1.8f) {
        lu += (0.0010f * (tegmen_fac - 1.0f)) * std::exp(-u_teg * u_teg);
      }
      // Sculpt shallow Impressio trigemini (Meckel's cave depression) near anterosuperior petrous apex (u ~ 0.78..0.94)
      const float u_trig = (u - 0.85f) / 0.10f;
      if (sn > 0.20f && cs > 0.0f && std::fabs(u_trig) < 1.8f) {
        lu -= 0.0018f * std::exp(-u_trig * u_trig) * sn;
      }
      // Sculpt shallow Porus acusticus internus depression on posterior cerebellar face (u ~ 0.62..0.76, cs < -0.3)
      const float u_iam = (u - 0.68f) / 0.09f;
      if (cs < -0.35f && std::fabs(sn) < 0.55f && std::fabs(u_iam) < 1.8f) {
        ls += 0.0022f * std::exp(-u_iam * u_iam) * (-cs);
      }

      const Vec3 q = ctr + side * ls + up * lu;
      m.positions.push_back(q.x);
      m.positions.push_back(q.y);
      m.positions.push_back(q.z);
      // Warm ivory cortical AO matching CT Temporal_R (no grey tonal drop!)
      const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(224.0f + 18.0f * sn), 205, 244));
      m.vertex_ao.push_back(ao);
    }
  }

  for (int r = 0; r < kRings; ++r) {
    for (int s = 0; s < kSegs; ++s) {
      const int sn = (s + 1) % kSegs;
      const uint32_t i0 = base_v + static_cast<uint32_t>(r * kSegs + s);
      const uint32_t i1 = base_v + static_cast<uint32_t>(r * kSegs + sn);
      const uint32_t i2 = base_v + static_cast<uint32_t>((r + 1) * kSegs + s);
      const uint32_t i3 = base_v + static_cast<uint32_t>((r + 1) * kSegs + sn);
      // Right-handed (axis, side, up): cross(T_s (+up), T_r (+axis)) = +side strictly outward!
      m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
      m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
    }
  }
  // Watertight outward-wound rounded endpoles at lateral mastoid junction and medial petrous apex
  const uint32_t c_base = static_cast<uint32_t>(m.positions.size() / 3u);
  const Vec3 p_base_pole = p_base - axis * 0.0022f;
  m.positions.push_back(p_base_pole.x); m.positions.push_back(p_base_pole.y); m.positions.push_back(p_base_pole.z);
  m.vertex_ao.push_back(224u);
  const uint32_t c_apex = c_base + 1u;
  const Vec3 p_apex_pole = p_apex + axis * 0.0018f;
  m.positions.push_back(p_apex_pole.x); m.positions.push_back(p_apex_pole.y); m.positions.push_back(p_apex_pole.z);
  m.vertex_ao.push_back(234u);
  const uint32_t last_ring = static_cast<uint32_t>(kRings * kSegs);
  for (int s = 0; s < kSegs; ++s) {
    const int sn = (s + 1) % kSegs;
    m.indices.push_back(c_base); m.indices.push_back(static_cast<uint32_t>(sn)); m.indices.push_back(static_cast<uint32_t>(s));
    m.indices.push_back(c_apex); m.indices.push_back(last_ring + static_cast<uint32_t>(s)); m.indices.push_back(last_ring + static_cast<uint32_t>(sn));
  }

  // Posterior-inferior mastoid cortex dome joining cleanly behind the external auditory canal
  append_ellipsoid(m, a.tymp_r + Vec3{-0.0115f, -0.0110f, -0.0155f}, {0.0105f, 0.0155f, 0.0125f}, 16, 24, 224u);
  // Styloid process descending inferiorly from tympanic base (anatomical landmark!)
  append_smooth_tube(m, {
      a.tymp_r + Vec3{-0.002f, -0.011f, -0.002f},
      a.tymp_r + Vec3{ 0.002f, -0.022f,  0.003f},
      a.tymp_r + Vec3{ 0.005f, -0.031f,  0.007f},
  }, {0.0024f, 0.0014f, 0.00055f}, 16, 2, 226u, true);

  compute_normals(m, 228u);
  return m;
}

ProceduralSkeleton build_temporal_petrous_micro(
    const ProceduralBoneMesh* ct_head, const ProceduralBoneMesh* ct_temporal_r,
    const BodyGenome& genome, const std::string& openear_dir) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);
  const HeadAnchor anchor = compute_head_anchor(ct_head, genome);

  // 1. Lateral CT Temporal_R squamous/mastoid shell + solid watertight sculpted Pars Petrosa Pyramid housing!
  if (ct_temporal_r && !ct_temporal_r->indices.empty()) {
    ProceduralBoneMesh temp_bone = *ct_temporal_r;
    // Sculpt sigmoid sinus concavity on posterior mastoid wall scaled by `sigmoid_sinus_depth_mm`
    const float sig_shift_z = static_cast<float>((11.8 - genome.temporal_micro.sigmoid_sinus_depth_mm) * 0.001);
    const Vec3 sig_ctr{anchor.tymp_r.x - 0.009f, anchor.tymp_r.y - 0.002f, anchor.tymp_r.z - 0.018f + sig_shift_z};
    const size_t nv = temp_bone.positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const Vec3 p{temp_bone.positions[i * 3u], temp_bone.positions[i * 3u + 1u], temp_bone.positions[i * 3u + 2u]};
      const float ds = length(p - sig_ctr);
      if (ds < 0.014f && temp_bone.normals.size() == nv * 3u) {
        const float env = std::exp(-(ds * ds) / 0.000065f);
        temp_bone.positions[i * 3u + 0u] -= temp_bone.normals[i * 3u + 0u] * (0.0022f * env);
        temp_bone.positions[i * 3u + 2u] -= temp_bone.normals[i * 3u + 2u] * (0.0022f * env);
      }
    }
    compute_normals(temp_bone, 228u);
    skel.parts.push_back(std::move(temp_bone));
    skel.parts.push_back(make_sculpted_petrous_pyramid_housing(anchor, genome));
  } else {
    skel.parts.push_back(make_fallback_petrous_pyramid(anchor));
    skel.parts.push_back(make_sculpted_petrous_pyramid_housing(anchor, genome));
  }

  // 2. Real 125 um OpenEar Right Auditory Ossicles (Malleus, Incus, Stapes)
  auto oss = build_auditory_ossicles_6(ct_head, genome, true, openear_dir);
  for (auto& om : oss) skel.parts.push_back(std::move(om));

  // 3. Complete 125 um OpenEar + C++26 Petrous Apex Micro-Canals, Nerves, Arteries, Sinuses & Mastoid Air Cells!
  append_petrous_apex_micro_structures(skel, anchor, genome, false, true, true, std::filesystem::path(openear_dir));

  skel.canonical_bones_synthesized = 4u;  // Temporal + Malleus + Incus + Stapes
  return skel;
}

ProceduralSkeleton build_cranial_base_canals(
    const ProceduralBoneMesh* ct_head, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_head, const std::string& openear_dir) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);
  const HeadAnchor anchor = compute_head_anchor(ct_head, genome);

  // 1. Cut clinical CT Head cleanly open horizontally above supraorbital margin & occipital protuberance
  //    to expose the complete Endocranial Skull Base (Anterior, Middle & Posterior Cranial Fossae) from above!
  if (ct_head && !ct_head->positions.empty()) {
    const ProceduralBoneMesh& ref = (mask_ref_head && mask_ref_head->positions.size() == ct_head->positions.size())
                                        ? *mask_ref_head
                                        : *ct_head;
    const HeadAnchor ref_a = compute_head_anchor(&ref, genome);
    // Exact deterministic surgical calvariotomy plane clip evaluated strictly on canonical `ref`
    // -> razor-clean laser-straight osteotomy rim (ZERO jagged sawtooth triangles!) AND 100% morph=1!
    const size_t nv = ct_head->positions.size() / 3u;
    const float inv_hy = 1.0f / std::max(0.04f, ref_a.half.y);
    const float inv_hz = 1.0f / std::max(0.05f, ref_a.half.z);
    std::vector<float> d_ref(nv, 0.0f);
    for (size_t i = 0; i < nv; ++i) {
      const float uy = (ref.positions[i * 3u + 1u] - ref_a.ctr.y) * inv_hy;
      const float uz = (ref.positions[i * 3u + 2u] - ref_a.ctr.z) * inv_hz;
      // Keep entire cranial base & facial base below smooth surgical calvariotomy plane
      d_ref[i] = uy - (-0.01f + 0.12f * uz);
    }

    std::vector<int32_t> vmap(nv, -1);
    std::unordered_map<uint64_t, uint32_t> edge_vmap;
    edge_vmap.reserve(nv / 8u);
    ProceduralBoneMesh bowl;
    bowl.fma_id = "FMA:52801";
    bowl.name = "EndocranialSkullBase_CT";
    bowl.material = BoneMaterialKind::CorticalBone;
    bowl.hounsfield_units = ct_head->hounsfield_units;
    bowl.represented_bone_count = 6u;

    const bool has_ao = (ct_head->vertex_ao.size() == nv);
    auto get_orig_v = [&](uint32_t k) -> uint32_t {
      if (vmap[k] >= 0) return static_cast<uint32_t>(vmap[k]);
      const uint32_t nid = static_cast<uint32_t>(bowl.positions.size() / 3u);
      vmap[k] = static_cast<int32_t>(nid);
      bowl.positions.push_back(ct_head->positions[k * 3u + 0u]);
      bowl.positions.push_back(ct_head->positions[k * 3u + 1u]);
      bowl.positions.push_back(ct_head->positions[k * 3u + 2u]);
      bowl.vertex_ao.push_back(has_ao ? ct_head->vertex_ao[k] : 228u);
      return nid;
    };
    auto get_cut_v = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint32_t lo = std::min(a, b), hi = std::max(a, b);
      const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
      auto it = edge_vmap.find(key);
      if (it != edge_vmap.end()) return it->second;
      const float da = d_ref[lo], db = d_ref[hi];
      const float denom = da - db;
      const float t = (std::fabs(denom) > 1e-8f) ? std::clamp(da / denom, 0.0f, 1.0f) : 0.5f;
      const uint32_t nid = static_cast<uint32_t>(bowl.positions.size() / 3u);
      edge_vmap.emplace(key, nid);
      for (int c = 0; c < 3; ++c) {
        bowl.positions.push_back(ct_head->positions[lo * 3u + static_cast<size_t>(c)] * (1.0f - t) +
                                 ct_head->positions[hi * 3u + static_cast<size_t>(c)] * t);
      }
      const float ao_a = has_ao ? static_cast<float>(ct_head->vertex_ao[lo]) : 228.0f;
      const float ao_b = has_ao ? static_cast<float>(ct_head->vertex_ao[hi]) : 228.0f;
      // Subtle diploe cut-rim contrast along surgical osteotomy edge
      const int ao_cut = std::clamp(static_cast<int>(ao_a * (1.0f - t) + ao_b * t) - 10, 180, 238);
      bowl.vertex_ao.push_back(static_cast<uint8_t>(ao_cut));
      return nid;
    };

    for (size_t t = 0; t + 2 < ct_head->indices.size(); t += 3u) {
      const uint32_t idx[3] = {ct_head->indices[t], ct_head->indices[t + 1u], ct_head->indices[t + 2u]};
      if (idx[0] >= nv || idx[1] >= nv || idx[2] >= nv) continue;
      const bool in[3] = {d_ref[idx[0]] <= 0.0f, d_ref[idx[1]] <= 0.0f, d_ref[idx[2]] <= 0.0f};
      const int n_in = (in[0] ? 1 : 0) + (in[1] ? 1 : 0) + (in[2] ? 1 : 0);
      if (n_in == 0) continue;
      if (n_in == 3) {
        bowl.indices.push_back(get_orig_v(idx[0]));
        bowl.indices.push_back(get_orig_v(idx[1]));
        bowl.indices.push_back(get_orig_v(idx[2]));
      } else if (n_in == 1) {
        // Rotate so v0 is the single kept vertex (preserves exact outward winding!)
        int r = in[0] ? 0 : (in[1] ? 1 : 2);
        const uint32_t v0 = idx[r], v1 = idx[(r + 1) % 3], v2 = idx[(r + 2) % 3];
        bowl.indices.push_back(get_orig_v(v0));
        bowl.indices.push_back(get_cut_v(v0, v1));
        bowl.indices.push_back(get_cut_v(v0, v2));
      } else {
        // n_in == 2: rotate so v2 is the single dropped vertex (emit quad as 2 triangles preserving winding!)
        int r = !in[0] ? 1 : (!in[1] ? 2 : 0);
        const uint32_t v0 = idx[r], v1 = idx[(r + 1) % 3], v2 = idx[(r + 2) % 3];
        const uint32_t o0 = get_orig_v(v0);
        const uint32_t o1 = get_orig_v(v1);
        const uint32_t c12 = get_cut_v(v1, v2);
        const uint32_t c20 = get_cut_v(v2, v0);
        bowl.indices.push_back(o0); bowl.indices.push_back(o1);  bowl.indices.push_back(c12);
        bowl.indices.push_back(o0); bowl.indices.push_back(c12); bowl.indices.push_back(c20);
      }
    }
    compute_normals(bowl, 228u);
    if (!bowl.indices.empty()) skel.parts.push_back(std::move(bowl));

    // Add deep internal Sphenoid (sella turcica & clinoids) & Ethmoid (crista galli & cribriform plate)
    auto skull21 = decompose_ct_head_into_21_bones(*ct_head, genome);
    for (auto& sb : skull21) {
      if (sb.name == "SphenoidBone" || sb.name == "EthmoidBone") {
        skel.parts.push_back(std::move(sb));
      }
    }
  } else {
    skel.parts.push_back(make_fallback_petrous_pyramid(anchor));
  }

  // 2. Bilateral Petrous Micro-Canals (L & R: OpenEar 125 um labyrinth, CN VII/VIII, ICA, Gruber/Dorello, Meckel's cave!)
  const std::filesystem::path oe_dir(openear_dir);
  append_petrous_apex_micro_structures(skel, anchor, genome, false, false, true, oe_dir);
  append_petrous_apex_micro_structures(skel, anchor, genome, true, false, true, oe_dir);

  // 3. Complete Bilateral Dural Venous Sinus Tree: Confluens Sinuum (Torcular Herophili) ->
  //    Smooth C2 Transverse Sinuses -> Sigmoid Sinuses -> Jugular Bulbs (Foramen Jugulare)!
  auto base_pt = [&](float ux, float uy, float uz) -> Vec3 {
    return {
        anchor.ctr.x + ux * anchor.half.x,
        anchor.ctr.y + uy * anchor.half.y,
        anchor.ctr.z + uz * anchor.half.z,
    };
  };
  {
    ProceduralBoneMesh sinuses;
    sinuses.fma_id = "FMA:50771";
    sinuses.name = "DuralVenousSinuses_TorcularTransverseSigmoid";
    sinuses.material = BoneMaterialKind::VenousSinusGroove;
    sinuses.hounsfield_units = 68.0f;

    // Confluens sinuum (Torcular Herophili) nested cleanly inside internal occipital protuberance
    const Vec3 torcular = base_pt(0.0f, -0.34f, -0.78f);
    append_ellipsoid(sinuses, torcular, {0.0072f, 0.0056f, 0.0052f}, 10, 14, 228u);

    const float sig_encroach = static_cast<float>((11.8 - genome.temporal_micro.sigmoid_sinus_depth_mm) * 0.001);
    const float sig_uz = sig_encroach / std::max(0.05f, anchor.half.z);
    for (float sgn : {-1.0f, 1.0f}) {
      // Right transverse sinus is classically slightly dominant (~1.12x radius, PMID:25991486)
      const float dom = (sgn < 0.0f) ? 1.12f : 0.94f;
      append_smooth_tube(sinuses, {
          torcular,
          base_pt(sgn * 0.28f, -0.34f, -0.74f),
          base_pt(sgn * 0.56f, -0.35f, -0.60f),
          base_pt(sgn * 0.65f, -0.39f, -0.44f + sig_uz * 0.6f),
          base_pt(sgn * 0.63f, -0.46f, -0.33f + sig_uz),
          base_pt(sgn * 0.52f, -0.56f, -0.25f + sig_uz * 0.7f),
          base_pt(sgn * 0.37f, -0.63f, -0.19f),  // Jugular bulb inside Foramen Jugulare!
      }, {0.0040f * dom, 0.0042f * dom, 0.0044f * dom, 0.0046f * dom, 0.0046f * dom, 0.0045f * dom, 0.0052f * dom},
      16, 3, 226u, true);
    }
    compute_normals(sinuses, 226u);
    skel.parts.push_back(std::move(sinuses));
  }

  // 4. Complete Bilateral Skull-Base Cranial Nerve & Foramina Atlas (Anterior, Middle & Posterior Fossae!)
  {
    ProceduralBoneMesh nerves;
    nerves.fma_id = "FMA:50860";
    nerves.name = "SkullBase_CranialNerves_CN1_to_CN12";
    nerves.material = BoneMaterialKind::NeuralCanal;
    nerves.hounsfield_units = 52.0f;

    // Optic Chiasm (Chiasma opticum) bridging bilateral CN II above Tuberculum sellae
    append_ellipsoid(nerves, base_pt(0.0f, -0.27f, 0.14f), {0.0058f, 0.0020f, 0.0032f}, 10, 14, 238u);

    for (float sgn : {-1.0f, 1.0f}) {
      // Anterior Fossa: Paired CN I Olfactory Bulbs & Tracts seated symmetrically ABOVE Lamina cribrosa flanking Crista galli!
      append_ellipsoid(nerves, base_pt(sgn * 0.082f, -0.125f, 0.44f), {0.0022f, 0.0015f, 0.0044f}, 10, 12, 238u);
      append_smooth_tube(nerves, {
          base_pt(sgn * 0.082f, -0.130f, 0.42f),
          base_pt(sgn * 0.078f, -0.175f, 0.31f),
          base_pt(sgn * 0.068f, -0.230f, 0.20f),
      }, {0.0014f, 0.0011f, 0.0009f}, 10, 3, 236u, true);
      // Optic Canal: CN II Optic nerve curving smoothly from orbit into Optic Chiasm (tapered organic ends)
      append_smooth_tube(nerves, {
          base_pt(sgn * 0.21f, -0.255f, 0.28f),
          base_pt(sgn * 0.13f, -0.262f, 0.21f),
          base_pt(sgn * 0.05f, -0.270f, 0.14f),
      }, {0.0018f, 0.0020f, 0.0019f}, 12, 3, 238u, true);
      // Superior Orbital Fissure: CN III / IV / V1 bundle
      append_smooth_tube(nerves, {
          base_pt(sgn * 0.25f, -0.31f, 0.24f),
          base_pt(sgn * 0.20f, -0.32f, 0.16f),
          base_pt(sgn * 0.15f, -0.33f, 0.08f),
      }, {0.0012f, 0.0014f, 0.0013f}, 10, 3, 234u, true);
      // Foramen Rotundum (CN V2, PMID:35241388)
      append_smooth_tube(nerves, {
          base_pt(sgn * 0.24f, -0.37f, 0.17f),
          base_pt(sgn * 0.23f, -0.38f, 0.11f),
          base_pt(sgn * 0.22f, -0.38f, 0.06f),
      }, {0.0011f, 0.0013f, 0.0012f}, 10, 2, 234u, true);
      // Foramen Ovale (CN V3, PMID:31903352)
      append_smooth_tube(nerves, {
          base_pt(sgn * 0.30f, -0.40f, 0.04f),
          base_pt(sgn * 0.31f, -0.47f, 0.04f),
          base_pt(sgn * 0.32f, -0.54f, 0.04f),
      }, {0.0018f, 0.0018f, 0.0015f}, 10, 2, 234u, true);
      // Posterior Fossa: Foramen Jugulare (CN IX, X, XI descending anteromedial to jugular bulb!)
      append_smooth_tube(nerves, {
          base_pt(sgn * 0.20f, -0.48f, -0.18f),
          base_pt(sgn * 0.28f, -0.56f, -0.19f),
          base_pt(sgn * 0.34f, -0.64f, -0.20f),
      }, {0.0014f, 0.0016f, 0.0016f}, 10, 2, 234u, true);
      // Canalis Hypoglossi (CN XII motor nerve to the tongue, PMID:26288545!)
      append_smooth_tube(nerves, {
          base_pt(sgn * 0.12f, -0.58f, -0.20f),
          base_pt(sgn * 0.18f, -0.62f, -0.19f),
          base_pt(sgn * 0.24f, -0.65f, -0.18f),
      }, {0.0013f, 0.0014f, 0.0013f}, 10, 2, 236u, true);
    }
    compute_normals(nerves, 235u);
    skel.parts.push_back(std::move(nerves));
  }

  // 5. Middle Meningeal Arteries emerging through Foramen Spinosum (PMID:36556942) & hugging the concave middle
  //    cranial fossa floor & lateral wall with organic Y-bifurcation & slender tapered tips (ZERO wall poke-through!)
  {
    ProceduralBoneMesh mma;
    mma.fma_id = "FMA:49650";
    mma.name = "ForamenSpinosum_MiddleMeningealArtery";
    mma.material = BoneMaterialKind::ArterialCanal;
    mma.hounsfield_units = 62.0f;
    for (float sgn : {-1.0f, 1.0f}) {
      // Main trunk curving gracefully from Foramen Spinosum -> anterior (frontal) pterion branch
      append_smooth_tube(mma, {
          base_pt(sgn * 0.37f, -0.52f, -0.02f),
          base_pt(sgn * 0.41f, -0.43f,  0.00f),
          base_pt(sgn * 0.54f, -0.40f,  0.04f),
          base_pt(sgn * 0.63f, -0.31f,  0.10f),
          base_pt(sgn * 0.65f, -0.19f,  0.14f),
      }, {0.0011f, 0.0011f, 0.0010f, 0.00075f, 0.00040f}, 12, 3, 232u, true);
      // Smooth Y-bifurcating posterior (parietal) meningeal branch hugging inner temporal squama
      append_smooth_tube(mma, {
          base_pt(sgn * 0.48f, -0.41f,  0.02f),
          base_pt(sgn * 0.57f, -0.38f,  0.01f),
          base_pt(sgn * 0.64f, -0.31f, -0.05f),
          base_pt(sgn * 0.66f, -0.21f, -0.13f),
      }, {0.00095f, 0.00085f, 0.00068f, 0.00038f}, 12, 3, 232u, true);
    }
    compute_normals(mma, 232u);
    skel.parts.push_back(std::move(mma));
  }

  skel.canonical_bones_synthesized = 8u;
  return skel;
}

TemporalMicroAuditReport audit_temporal_micro_specimen(const ProceduralSkeleton& skel) noexcept {
  TemporalMicroAuditReport r{};
  for (const auto& p : skel.parts) {
    if (p.indices.empty()) continue;
    ++r.total_micro_structures;
    if (p.name.rfind("OpenEar_", 0) == 0) r.used_openear_125um_meshes = true;
    if (p.name.rfind("Temporal_", 0) == 0 || p.name == "EndocranialSkullBase_CT") r.has_petrous_bone = true;
    if (p.name.rfind("Malleus_", 0) == 0 || p.name.rfind("Incus_", 0) == 0 || p.name.rfind("Stapes_", 0) == 0) {
      r.has_ossicular_chain = true;
    }
    if (p.name.find("Scala") != std::string::npos || p.name.find("Vestibule") != std::string::npos ||
        p.name.find("BonyLabyrinth") != std::string::npos) {
      r.has_bony_labyrinth = true;
    }
    if (p.name.find("FacialNerve") != std::string::npos || p.name.find("HiatusCanalisFacialis") != std::string::npos) {
      r.has_facial_nerve_canal = true;
    }
    if (p.name.find("CanalisCaroticus") != std::string::npos) r.has_carotid_canal = true;
    if (p.name.find("SinusSigmoideus") != std::string::npos || p.name.find("SulcusSinusSigmoidei") != std::string::npos ||
        p.name.find("DuralVenousSinuses") != std::string::npos) {
      r.has_sigmoid_sinus_groove = true;
    }
    if (p.name.find("GruberLigament") != std::string::npos || p.name.find("DorelloCanal") != std::string::npos) {
      r.has_gruber_dorello_complex = true;
    }
    if (p.name.find("AquaeductusVestibuli") != std::string::npos) r.has_vestibular_aqueduct = true;
    if (p.name.find("MastoidAirCells") != std::string::npos) r.has_mastoid_air_cells = true;
    if (p.name.find("ImpressioTrigemini") != std::string::npos) r.has_trigeminal_meckel_cave = true;
  }
  return r;
}

}  // namespace bs::anatomy
