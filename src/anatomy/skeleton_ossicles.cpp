// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_ossicles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

float dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float length(const Vec3& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
Vec3 normalize(const Vec3& a) {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

/// Ensures positive signed volume (strictly outward triangle winding) and removes degenerate triangles.
void sanitize_and_orient_outward(ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u;
  if (nv < 3u || mesh.indices.size() < 3u) return;
  std::vector<uint32_t> clean;
  clean.reserve(mesh.indices.size());
  double vol6 = 0.0;
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
    const uint32_t i0 = mesh.indices[t], i1 = mesh.indices[t + 1u], i2 = mesh.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv || i0 == i1 || i1 == i2 || i2 == i0) continue;
    const Vec3 a{mesh.positions[i0 * 3u], mesh.positions[i0 * 3u + 1u], mesh.positions[i0 * 3u + 2u]};
    const Vec3 b{mesh.positions[i1 * 3u], mesh.positions[i1 * 3u + 1u], mesh.positions[i1 * 3u + 2u]};
    const Vec3 c{mesh.positions[i2 * 3u], mesh.positions[i2 * 3u + 1u], mesh.positions[i2 * 3u + 2u]};
    const Vec3 cr = cross(b - a, c - a);
    if (dot(cr, cr) < 1e-18f) continue;
    clean.push_back(i0);
    clean.push_back(i1);
    clean.push_back(i2);
    vol6 += static_cast<double>(dot(a, cross(b, c)));
  }
  mesh.indices = std::move(clean);
  if (vol6 < 0.0) {
    for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
      std::swap(mesh.indices[t + 1u], mesh.indices[t + 2u]);
    }
  }
}

void compute_normals_and_ao(ProceduralBoneMesh& mesh, uint8_t base_ao = 234u) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  mesh.vertex_ao.assign(nv, base_ao);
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

/// Fast, zero-dependency binary little-endian PLY loader for OpenEar 125 um ossicle meshes.
bool load_binary_ply_mm(const std::filesystem::path& path, ProceduralBoneMesh& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;

  std::string line;
  uint32_t nv = 0u, nf = 0u;
  bool is_binary_le = false;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("format binary_little_endian", 0) == 0) is_binary_le = true;
    else if (line.rfind("element vertex ", 0) == 0) nv = static_cast<uint32_t>(std::stoul(line.substr(15)));
    else if (line.rfind("element face ", 0) == 0) nf = static_cast<uint32_t>(std::stoul(line.substr(13)));
    else if (line == "end_header") break;
  }
  if (!is_binary_le || nv == 0u || nf == 0u) return false;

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

/// Appends a watertight, strictly outward-wound manifold ellipsoid on an orthonormal frame (u, v, w = cross(u, v)).
void append_oriented_ellipsoid_mm(
    ProceduralBoneMesh& m, const Vec3& ctr, const Vec3& ax_u, const Vec3& ax_v,
    float ru, float rv, float rw, int lat = 14, int lon = 20) {
  lat = std::max(lat, 8);
  lon = std::max(lon, 12);
  const Vec3 u = normalize(ax_u);
  const Vec3 v_orth = ax_v - u * dot(ax_v, u);
  const Vec3 v = (length(v_orth) > 1e-6f) ? normalize(v_orth) : normalize(cross(u, Vec3{0.0f, 1.0f, 0.0f}));
  const Vec3 w = cross(u, v);

  auto push_v = [&](const Vec3& p) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(m.positions.size() / 3u);
    m.positions.push_back(p.x);
    m.positions.push_back(p.y);
    m.positions.push_back(p.z);
    return id;
  };

  // Canonical local sphere (sp*cos(th)*ru along u, cp*rv along v, sp*sin(th)*rw along w)
  // Right-handed (u, v, w): at phi=pi/2, th=0 -> d/dth = +w, d/dphi = -v, cross(+w, -v) = +u strictly outward!
  const uint32_t pole_top = push_v(ctr + v * rv);
  const uint32_t rings_base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int iy = 1; iy < lat; ++iy) {
    const float phi = (static_cast<float>(iy) / static_cast<float>(lat)) * kPi;
    const float sp = std::sin(phi), cp = std::cos(phi);
    for (int ix = 0; ix < lon; ++ix) {
      const float th = (static_cast<float>(ix) / static_cast<float>(lon)) * 2.0f * kPi;
      const Vec3 p = ctr + u * (sp * std::cos(th) * ru) + v * (cp * rv) + w * (sp * std::sin(th) * rw);
      push_v(p);
    }
  }
  const uint32_t pole_bot = push_v(ctr - v * rv);

  for (int ix = 0; ix < lon; ++ix) {
    const int ixn = (ix + 1) % lon;
    m.indices.push_back(pole_top);
    m.indices.push_back(rings_base + static_cast<uint32_t>(ixn));
    m.indices.push_back(rings_base + static_cast<uint32_t>(ix));
  }
  for (int iy = 0; iy + 2 < lat; ++iy) {
    const uint32_t r0 = rings_base + static_cast<uint32_t>(iy * lon);
    const uint32_t r1 = rings_base + static_cast<uint32_t>((iy + 1) * lon);
    for (int ix = 0; ix < lon; ++ix) {
      const int ixn = (ix + 1) % lon;
      const uint32_t a = r0 + static_cast<uint32_t>(ix);
      const uint32_t b = r0 + static_cast<uint32_t>(ixn);
      const uint32_t c = r1 + static_cast<uint32_t>(ix);
      const uint32_t d = r1 + static_cast<uint32_t>(ixn);
      m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
      m.indices.push_back(b); m.indices.push_back(d); m.indices.push_back(c);
    }
  }
  const uint32_t last_ring = rings_base + static_cast<uint32_t>((lat - 2) * lon);
  for (int ix = 0; ix < lon; ++ix) {
    const int ixn = (ix + 1) % lon;
    m.indices.push_back(pole_bot);
    m.indices.push_back(last_ring + static_cast<uint32_t>(ix));
    m.indices.push_back(last_ring + static_cast<uint32_t>(ixn));
  }
}

/// Appends a watertight, strictly outward-wound swept tube with smooth 3-ring hemispherical dome caps.
void append_tube_mm(
    ProceduralBoneMesh& m, const std::vector<Vec3>& pts, const std::vector<float>& radii, int segs = 14) {
  if (pts.size() < 2u || pts.size() != radii.size()) return;
  segs = std::max(segs, 10);
  const size_t n = pts.size();
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);

  Vec3 prev_u{1.0f, 0.0f, 0.0f};
  Vec3 t_first{0.0f, 1.0f, 0.0f}, u_first{1.0f, 0.0f, 0.0f}, v_first{0.0f, 0.0f, 1.0f};
  Vec3 t_last{0.0f, 1.0f, 0.0f}, u_last{1.0f, 0.0f, 0.0f}, v_last{0.0f, 0.0f, 1.0f};
  for (size_t i = 0; i < n; ++i) {
    const Vec3 seg_v = (i == 0) ? (pts[1] - pts[0])
                                : ((i + 1 == n) ? (pts[n - 1] - pts[n - 2]) : (pts[i + 1] - pts[i - 1]));
    const Vec3 t = normalize(seg_v);
    Vec3 u;
    if (i == 0) {
      const Vec3 ref = (std::fabs(t.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
      u = normalize(cross(t, ref));
    } else {
      u = prev_u - t * dot(prev_u, t);
      u = (length(u) > 1e-5f) ? normalize(u) : normalize(cross(t, Vec3{0.0f, 1.0f, 0.0f}));
    }
    prev_u = u;
    const Vec3 v = cross(t, u);  // Right-handed (t, u, v): cross(+v, +t) = +u strictly outward!
    if (i == 0) { t_first = t; u_first = u; v_first = v; }
    if (i + 1 == n) { t_last = t; u_last = u; v_last = v; }
    const float r = std::max(radii[i], 0.04f);
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3 p = pts[i] + u * (std::cos(th) * r) + v * (std::sin(th) * r);
      m.positions.push_back(p.x);
      m.positions.push_back(p.y);
      m.positions.push_back(p.z);
    }
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i1 = base + static_cast<uint32_t>(i * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      const uint32_t i2 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(s));
      const uint32_t i3 = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(sn));
      m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
      m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
    }
  }

  static constexpr float kPhi[3] = {0.50f, 1.00f, 1.38f};
  // Start hemispherical dome extending along -t_first
  uint32_t prev_ring = base;
  const float r0 = std::max(radii.front(), 0.04f);
  for (float phi : kPhi) {
    const uint32_t ring = static_cast<uint32_t>(m.positions.size() / 3u);
    const float rr = r0 * std::cos(phi);
    const Vec3 c = pts.front() - t_first * (r0 * std::sin(phi) * 0.85f);
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3 p = c + u_first * (std::cos(th) * rr) + v_first * (std::sin(th) * rr);
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
    }
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = ring + static_cast<uint32_t>(s), i1 = ring + static_cast<uint32_t>(sn);
      const uint32_t i2 = prev_ring + static_cast<uint32_t>(s), i3 = prev_ring + static_cast<uint32_t>(sn);
      m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
      m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
    }
    prev_ring = ring;
  }
  const uint32_t pole0 = static_cast<uint32_t>(m.positions.size() / 3u);
  const Vec3 p0_tip = pts.front() - t_first * (r0 * 0.85f);
  m.positions.push_back(p0_tip.x); m.positions.push_back(p0_tip.y); m.positions.push_back(p0_tip.z);
  for (int s = 0; s < segs; ++s) {
    const int sn = (s + 1) % segs;
    m.indices.push_back(pole0);
    m.indices.push_back(prev_ring + static_cast<uint32_t>(sn));
    m.indices.push_back(prev_ring + static_cast<uint32_t>(s));
  }

  // End hemispherical dome extending along +t_last
  prev_ring = base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
  const float r1 = std::max(radii.back(), 0.04f);
  for (float phi : kPhi) {
    const uint32_t ring = static_cast<uint32_t>(m.positions.size() / 3u);
    const float rr = r1 * std::cos(phi);
    const Vec3 c = pts.back() + t_last * (r1 * std::sin(phi) * 0.85f);
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const Vec3 p = c + u_last * (std::cos(th) * rr) + v_last * (std::sin(th) * rr);
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
    }
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = prev_ring + static_cast<uint32_t>(s), i1 = prev_ring + static_cast<uint32_t>(sn);
      const uint32_t i2 = ring + static_cast<uint32_t>(s), i3 = ring + static_cast<uint32_t>(sn);
      m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
      m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
    }
    prev_ring = ring;
  }
  const uint32_t pole1 = static_cast<uint32_t>(m.positions.size() / 3u);
  const Vec3 p1_tip = pts.back() + t_last * (r1 * 0.85f);
  m.positions.push_back(p1_tip.x); m.positions.push_back(p1_tip.y); m.positions.push_back(p1_tip.z);
  for (int s = 0; s < segs; ++s) {
    const int sn = (s + 1) % segs;
    m.indices.push_back(pole1);
    m.indices.push_back(prev_ring + static_cast<uint32_t>(s));
    m.indices.push_back(prev_ring + static_cast<uint32_t>(sn));
  }
}

void append_smooth_tube_mm(
    ProceduralBoneMesh& m, const std::vector<Vec3>& ctrl_pts, const std::vector<float>& ctrl_rads,
    int segs = 14, int chaikin_iters = 2) {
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
  append_tube_mm(m, pts, rads, segs);
}

/// Appends a watertight sculpted reniform oval Stapes footplate (Basis stapedis) seating flush in the oval window.
void append_stapes_footplate_mm(
    ProceduralBoneMesh& m, const Vec3& ctr, const Vec3& ax_major_in, const Vec3& ax_minor_in,
    float rx, float ry, float half_thick, int segs = 24) {
  segs = std::max(segs, 16);
  const Vec3 u = normalize(ax_major_in);
  const Vec3 v_raw = ax_minor_in - u * dot(ax_minor_in, u);
  const Vec3 v = (length(v_raw) > 1e-6f) ? normalize(v_raw) : normalize(cross(u, Vec3{0.0f, 0.0f, 1.0f}));
  const Vec3 w = cross(u, v);  // Right-handed (u, v, w): w points medially into vestibule!

  auto push_v = [&](const Vec3& p) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(m.positions.size() / 3u);
    m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
    return id;
  };

  // 5-ring beveled oval profile: lateral tympanic face -> raised annular rim -> medial vestibular face
  static constexpr float kRScale[5] = {0.58f, 0.94f, 1.00f, 0.95f, 0.58f};
  static constexpr float kZScale[5] = {-1.00f, -0.82f, 0.00f, 0.84f, 1.00f};

  const uint32_t pole_lat = push_v(ctr - w * (half_thick * 0.92f));
  const uint32_t ring_base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int k = 0; k < 5; ++k) {
    for (int s = 0; s < segs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      const float cs = std::cos(th), sn = std::sin(th);
      // Authentic reniform (kidney-bean) stapes footplate contour: subtle inferior concavity
      const float reniform = 1.0f - 0.09f * std::max(0.0f, sn) * cs * cs;
      const float rs = kRScale[k] * reniform;
      // Subtle raised annular labrum around perimeter for crisp oval-window seating
      const float rim_lip = (k == 1 || k == 3) ? (0.14f * half_thick * (k == 1 ? -1.0f : 1.0f)) : 0.0f;
      const Vec3 p = ctr + u * (cs * rx * rs) + v * (sn * ry * rs) + w * (kZScale[k] * half_thick + rim_lip);
      push_v(p);
    }
  }
  const uint32_t pole_med = push_v(ctr + w * (half_thick * 1.04f));

  for (int s = 0; s < segs; ++s) {
    const int sn = (s + 1) % segs;
    m.indices.push_back(pole_lat);
    m.indices.push_back(ring_base + static_cast<uint32_t>(sn));
    m.indices.push_back(ring_base + static_cast<uint32_t>(s));
  }
  for (int k = 0; k < 4; ++k) {
    const uint32_t r0 = ring_base + static_cast<uint32_t>(k * segs);
    const uint32_t r1 = ring_base + static_cast<uint32_t>((k + 1) * segs);
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      const uint32_t i0 = r0 + static_cast<uint32_t>(s), i1 = r0 + static_cast<uint32_t>(sn);
      const uint32_t i2 = r1 + static_cast<uint32_t>(s), i3 = r1 + static_cast<uint32_t>(sn);
      m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
      m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
    }
  }
  const uint32_t last_ring = ring_base + static_cast<uint32_t>(4 * segs);
  for (int s = 0; s < segs; ++s) {
    const int sn = (s + 1) % segs;
    m.indices.push_back(pole_med);
    m.indices.push_back(last_ring + static_cast<uint32_t>(s));
    m.indices.push_back(last_ring + static_cast<uint32_t>(sn));
  }
}

ProceduralBoneMesh make_procedural_ossicle_mm(int kind) {
  // Anatomically articulated fallback in OpenEar ZETA millimeter frame (+Z medial, +Y inferior, +X anterior),
  // calibrated directly to OpenEar 125 um landmark centroids so Malleus -> Incus -> Stapes footplate seats
  // cleanly inside the vestibule oval window (Fenestra vestibuli at ~(21.71, 21.08, 35.28) mm).
  ProceduralBoneMesh m;
  if (kind == 0) {
    // Malleus (~8.2 mm): ovoid Caput mallei with posterior incudomalleolar saddle facet, Collum,
    // Processus lateralis & anterior, and smoothly curved Manubrium terminating in spatulate Umbo.
    append_oriented_ellipsoid_mm(m, {26.20f, 17.65f, 31.05f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 1.18f, 1.38f, 1.08f, 14, 20);
    // Posterior-medial incudomalleolar articular facet meeting Incus corpus at (25.70, 18.85, 30.60)
    append_oriented_ellipsoid_mm(m, {25.82f, 18.45f, 30.72f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.62f, 0.72f, 0.56f, 10, 14);
    // Neck -> gently curved Manubrium mallei -> Umbo
    append_smooth_tube_mm(m, {
        {26.25f, 18.10f, 31.10f}, {26.40f, 19.45f, 31.35f},
        {26.38f, 22.10f, 31.80f}, {26.25f, 24.85f, 32.15f},
    }, {0.88f, 0.62f, 0.44f, 0.36f}, 14, 2);
    append_oriented_ellipsoid_mm(m, {26.24f, 24.92f, 32.16f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.46f, 0.38f, 0.24f, 10, 14);
    // Lateral (short) process & Anterior (Folian) process
    append_smooth_tube_mm(m, {
        {26.40f, 19.50f, 31.35f}, {26.52f, 19.72f, 30.80f}, {26.62f, 19.88f, 30.32f},
    }, {0.46f, 0.32f, 0.20f}, 12, 1);
    append_smooth_tube_mm(m, {
        {26.42f, 19.35f, 31.30f}, {27.30f, 19.50f, 30.90f}, {28.02f, 19.65f, 30.52f},
    }, {0.42f, 0.26f, 0.14f}, 10, 1);
  } else if (kind == 1) {
    // Incus (~6.5 mm): Corpus incudis articulating with Malleus head, conical Crus breve,
    // descending Crus longum, and medially angled Processus lenticularis meeting Stapes head.
    append_oriented_ellipsoid_mm(m, {25.08f, 18.18f, 30.18f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 1.24f, 1.32f, 1.14f, 14, 20);
    // Anterior-medial saddle facet contacting Malleus head cleanly at (25.70, 18.85, 30.60)
    append_oriented_ellipsoid_mm(m, {25.56f, 18.78f, 30.52f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.56f, 0.62f, 0.54f, 10, 14);
    // Short crus (Crus breve) tapering posteriorly into fossa incudis
    append_smooth_tube_mm(m, {
        {24.55f, 18.55f, 29.85f}, {23.75f, 18.72f, 28.72f}, {22.98f, 18.85f, 27.58f},
    }, {0.82f, 0.54f, 0.24f}, 12, 2);
    // Long crus (Crus longum) descending smoothly to Lenticular process (22.95, 22.30, 31.96)
    append_smooth_tube_mm(m, {
        {24.78f, 18.78f, 30.40f}, {24.18f, 20.62f, 31.12f},
        {23.42f, 22.12f, 31.68f}, {22.96f, 22.30f, 31.95f},
    }, {0.66f, 0.45f, 0.34f, 0.26f}, 12, 2);
    append_oriented_ellipsoid_mm(m, {22.95f, 22.30f, 31.96f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.36f, 0.32f, 0.22f, 10, 14);
  } else {
    // Stapes (~3.5 mm): Caput stapedis (incudostapedial cup), Collum, bowed Crus anterius & Crus posterius
    // framing the obturator foramen, and reniform oval Basis stapedis seated flush in the Oval Window!
    const Vec3 fp_ctr{21.71f, 21.08f, 35.28f};
    const Vec3 fp_maj = normalize({0.84f, 0.52f, -0.14f});   // Anterior-inferior to posterior-superior oval axis
    const Vec3 fp_min_raw = Vec3{-0.52f, 0.85f, -0.06f};
    const Vec3 fp_min = normalize(fp_min_raw - fp_maj * dot(fp_min_raw, fp_maj));

    // Head (cup articulating with Incus lenticular process at (22.95, 22.30, 31.96)) & Neck
    append_oriented_ellipsoid_mm(m, {22.84f, 22.24f, 32.16f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, 0.44f, 0.40f, 0.28f, 12, 16);
    append_smooth_tube_mm(m, {
        {22.80f, 22.20f, 32.22f}, {22.58f, 22.10f, 32.52f}, {22.36f, 21.98f, 32.82f},
    }, {0.34f, 0.28f, 0.30f}, 12, 1);

    // Anterior crus (straighter, slenderer) & Posterior crus (stronger bow) fusing onto footplate lateral rim
    const Vec3 fp_ant = fp_ctr + fp_maj * 0.92f - cross(fp_maj, fp_min) * 0.12f;
    const Vec3 fp_post = fp_ctr - fp_maj * 0.92f - cross(fp_maj, fp_min) * 0.12f;
    append_smooth_tube_mm(m, {
        {22.36f, 21.98f, 32.82f}, {22.62f, 21.82f, 33.95f}, fp_ant,
    }, {0.24f, 0.19f, 0.21f}, 12, 2);
    append_smooth_tube_mm(m, {
        {22.36f, 21.98f, 32.82f}, {21.22f, 21.28f, 34.02f}, fp_post,
    }, {0.26f, 0.22f, 0.23f}, 12, 2);

    // Sculpted reniform oval footplate (2.84 x 1.38 x 0.34 mm) seated directly inside the Oval Window rim!
    append_stapes_footplate_mm(m, fp_ctr, fp_maj, fp_min, 1.42f, 0.69f, 0.17f, 24);
  }
  sanitize_and_orient_outward(m);
  return m;
}

}  // namespace

std::vector<ProceduralBoneMesh> build_auditory_ossicles_6(
    const ProceduralBoneMesh* ct_head, const BodyGenome& genome,
    bool right_only, const std::string& openear_dir) {
  struct OssicleSpec {
    const char* ply_name;
    const char* name_r;
    const char* name_l;
    const char* fma_r;
    const char* fma_l;
    float hu;
    int kind;
  };
  static constexpr OssicleSpec kSpecs[3] = {
      {"03_Malleus.ply", "Malleus_R", "Malleus_L", "FMA:52753", "FMA:52753", 1580.0f, 0},
      {"04_Incus.ply",   "Incus_R",   "Incus_L",   "FMA:52752", "FMA:52752", 1490.0f, 1},
      {"05_Stapes.ply",  "Stapes_R",  "Stapes_L",  "FMA:52751", "FMA:52751", 1420.0f, 2},
  };

  // Determine exact CT temporal bone tympanic cavity origin from live CT Head bounding box!
  // On CT Head: +X = Left, -X = Right, +Y = Superior, +Z = Anterior.
  // Right tympanic cavity sits ~16 mm medial to the External Acoustic Meatus (~54% of half-width from midline).
  Vec3 head_ctr{0.0f, 0.666f, -0.015f};
  Vec3 head_half{0.070f, 0.076f, 0.096f};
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
    head_ctr = (mn + mx) * 0.5f;
    head_half = (mx - mn) * 0.5f;
  }

  // Right tympanic cavity center in meters
  const Vec3 tymp_r{
      head_ctr.x - head_half.x * 0.56f,
      head_ctr.y - head_half.y * 0.44f,
      head_ctr.z - head_half.z * 0.16f,
  };

  // Subtle biological size scaling (human ossicles reach adult size in utero, minimal stature correlation ~2-3%)
  const float oss_scale = 0.001f * static_cast<float>(0.97 + 0.06 * std::clamp((genome.height_m - 1.50) / 0.45, 0.0, 1.0));

  // OpenEar ZETA right-ear chain centroid in mm:
  //   Malleus=(26.45, 20.34, 31.50), Incus=(24.79, 19.10, 30.11), Stapes=(21.47, 21.42, 33.72)
  // Axis mapping from OpenEar ZETA right ear -> Body Simulator (+X Left, +Y Up, +Z Anterior):
  //   OpenEar +Z points MEDIALLY (EAC z=23.9 -> TM z=31.7 -> Stapes z=33.7 -> Cochlea z=35.0) => +X (towards midline!)
  //   OpenEar +Y points INFERIORLY (Malleus head -> manubrium tip)                             => -Y (downward!)
  //   OpenEar +X points ANTERIORLY (Incus short crus posterior -> Malleus anterior)            => +Z (forward!)
  const Vec3 openear_ctr_mm{24.4f, 20.2f, 31.8f};

  std::vector<ProceduralBoneMesh> out;
  out.reserve(right_only ? 3u : 6u);
  const std::filesystem::path base_dir(openear_dir);

  for (const auto& sp : kSpecs) {
    ProceduralBoneMesh raw;
    const auto ply_path = base_dir / sp.ply_name;
    if (!std::filesystem::exists(ply_path) || !load_binary_ply_mm(ply_path, raw)) {
      raw = make_procedural_ossicle_mm(sp.kind);
    } else {
      sanitize_and_orient_outward(raw);
    }

    // Transform Right ossicle into Body Simulator meters inside the Right tympanic cavity
    ProceduralBoneMesh right_m;
    right_m.fma_id = sp.fma_r;
    right_m.name = sp.name_r;
    right_m.material = BoneMaterialKind::CorticalBone;
    right_m.hounsfield_units = sp.hu;
    right_m.represented_bone_count = 1u;
    right_m.indices = raw.indices;
    const size_t nv = raw.positions.size() / 3u;
    right_m.positions.resize(nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      const float ox = raw.positions[i * 3u + 0u] - openear_ctr_mm.x;
      const float oy = raw.positions[i * 3u + 1u] - openear_ctr_mm.y;
      const float oz = raw.positions[i * 3u + 2u] - openear_ctr_mm.z;
      // Right ear mapping: (+Z_oe -> +X medial, +Y_oe -> -Y inferior, +X_oe -> +Z anterior)
      // Determinant of [[0,0,1],[0,-1,0],[1,0,0]] = +1 (orientation-preserving SO(3) rotation!)
      right_m.positions[i * 3u + 0u] = tymp_r.x + oz * oss_scale;
      right_m.positions[i * 3u + 1u] = tymp_r.y - oy * oss_scale;
      right_m.positions[i * 3u + 2u] = tymp_r.z + ox * oss_scale;
    }
    compute_normals_and_ao(right_m, 238u);

    if (!right_only) {
      // Mirror cleanly across cranial midline X = head_ctr.x to form Left ear ossicle (flip triangle winding!)
      ProceduralBoneMesh left_m = right_m;
      left_m.fma_id = sp.fma_l;
      left_m.name = sp.name_l;
      for (size_t i = 0; i < nv; ++i) {
        left_m.positions[i * 3u + 0u] = 2.0f * head_ctr.x - right_m.positions[i * 3u + 0u];
      }
      for (size_t t = 0; t + 2 < left_m.indices.size(); t += 3u) {
        std::swap(left_m.indices[t + 1u], left_m.indices[t + 2u]);
      }
      compute_normals_and_ao(left_m, 238u);
      out.push_back(std::move(left_m));
    }
    out.push_back(std::move(right_m));
  }

  return out;
}

}  // namespace bs::anatomy
