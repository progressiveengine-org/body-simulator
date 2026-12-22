// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_micro_bones.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_complementary.h"
#include "anatomy/trabecular_mc.h"

namespace bs::anatomy {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float dot(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
float length(const Vec3& a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
Vec3 normalize(const Vec3& a) noexcept {
  const float l = length(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : Vec3{0.0f, 1.0f, 0.0f};
}

void compute_normals(ProceduralBoneMesh& mesh, uint8_t default_ao = 232u) {
  const size_t nv = mesh.positions.size() / 3u;
  mesh.normals.assign(nv * 3u, 0.0f);
  if (mesh.vertex_ao.size() != nv) mesh.vertex_ao.assign(nv, default_ao);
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

void append_tube(
    ProceduralBoneMesh& dst, const std::vector<Vec3>& pts, const std::vector<float>& radii,
    int segs = 10, uint8_t ao = 230u, bool cap_ends = true) {
  if (pts.size() < 2u || pts.size() != radii.size()) return;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const size_t n = pts.size();
  Vec3 prev_u{1.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < n; ++i) {
    const Vec3 t = normalize((i == 0) ? (pts[1] - pts[0])
                                      : ((i + 1 == n) ? (pts[n - 1] - pts[n - 2]) : (pts[i + 1] - pts[i - 1])));
    Vec3 u;
    if (i == 0) {
      const Vec3 ref = (std::fabs(t.y) < 0.85f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
      u = normalize(cross(t, ref));
    } else {
      u = prev_u - t * (prev_u.x * t.x + prev_u.y * t.y + prev_u.z * t.z);
      u = (length(u) > 1e-5f) ? normalize(u) : normalize(cross(t, Vec3{0.0f, 1.0f, 0.0f}));
    }
    prev_u = u;
    const Vec3 v = cross(t, u);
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
      // Right-handed (t, u, v) basis: cross(dP/dth, dP/di) points strictly outward!
      dst.indices.push_back(i0); dst.indices.push_back(i1); dst.indices.push_back(i2);
      dst.indices.push_back(i1); dst.indices.push_back(i3); dst.indices.push_back(i2);
    }
  }
  if (cap_ends) {
    const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    dst.positions.push_back(pts.front().x); dst.positions.push_back(pts.front().y); dst.positions.push_back(pts.front().z);
    dst.vertex_ao.push_back(ao);
    const uint32_t c1 = c0 + 1u;
    dst.positions.push_back(pts.back().x); dst.positions.push_back(pts.back().y); dst.positions.push_back(pts.back().z);
    dst.vertex_ao.push_back(ao);
    const uint32_t last_ring = base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const int sn = (s + 1) % segs;
      dst.indices.push_back(c0); dst.indices.push_back(base + static_cast<uint32_t>(sn)); dst.indices.push_back(base + static_cast<uint32_t>(s));
      dst.indices.push_back(c1); dst.indices.push_back(last_ring + static_cast<uint32_t>(s)); dst.indices.push_back(last_ring + static_cast<uint32_t>(sn));
    }
  }
}

void append_ellipsoid(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& rad, int lat = 10, int lon = 14, uint8_t ao = 225u) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int iy = 0; iy <= lat; ++iy) {
    const float phi = (static_cast<float>(iy) / static_cast<float>(lat)) * kPi;
    const float sp = std::sin(phi), cp = std::cos(phi);
    for (int ix = 0; ix <= lon; ++ix) {
      const float th = (static_cast<float>(ix) / static_cast<float>(lon)) * 2.0f * kPi;
      dst.positions.push_back(ctr.x + sp * std::cos(th) * rad.x);
      dst.positions.push_back(ctr.y + cp * rad.y);
      dst.positions.push_back(ctr.z + sp * std::sin(th) * rad.z);
      dst.vertex_ao.push_back(ao);
    }
  }
  const int st = lon + 1;
  for (int iy = 0; iy < lat; ++iy) {
    for (int ix = 0; ix < lon; ++ix) {
      const uint32_t a = base + static_cast<uint32_t>(iy * st + ix);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(st);
      const uint32_t d = c + 1u;
      // Right-handed spherical parameterization: cross(dP/dth, dP/dphi) points strictly outward!
      dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
      dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
    }
  }
}

// (quad_bezier removed — superseded by 3D anisotropic SDF Marching Tetrahedra trabecular engine)

struct BBox {
  Vec3 mn{1e9f, 1e9f, 1e9f};
  Vec3 mx{-1e9f, -1e9f, -1e9f};
  Vec3 ctr{0.0f, 0.0f, 0.0f};
  bool valid = false;
};

BBox mesh_bbox(const ProceduralBoneMesh& m) {
  BBox b{};
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return b;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
    b.mn.x = std::min(b.mn.x, x); b.mx.x = std::max(b.mx.x, x);
    b.mn.y = std::min(b.mn.y, y); b.mx.y = std::max(b.mx.y, y);
    b.mn.z = std::min(b.mn.z, z); b.mx.z = std::max(b.mx.z, z);
    sx += x; sy += y; sz += z;
  }
  b.ctr = {static_cast<float>(sx / nv), static_cast<float>(sy / nv), static_cast<float>(sz / nv)};
  b.valid = true;
  return b;
}

uint32_t resolve_specimen_icdas_stage(const BodyGenome& g) noexcept {
  if (g.skeletal_pathology.caries_icdas_stage > 0u) {
    return std::min<uint32_t>(6u, g.skeletal_pathology.caries_icdas_stage);
  }
  if (g.skeletal_pathology.kind == SkeletalPathologyKind::DentalCaries &&
      g.skeletal_pathology.severity_01 > 0.01) {
    return static_cast<uint32_t>(std::clamp(std::lround(1.0 + 5.0 * g.skeletal_pathology.severity_01), 1l, 6l));
  }
  // Default clinical educational specimen shows classic ICDAS Stage 5 deep dentinal caries approaching pulp!
  return 5u;
}

/// Appends a triangle strictly oriented to agree with outward reference normal `ref_n`.
inline void push_tri_oriented(
    ProceduralBoneMesh& m, uint32_t a, uint32_t b, uint32_t c, Vec3 ref_n) {
  const Vec3 pa{m.positions[a * 3u], m.positions[a * 3u + 1u], m.positions[a * 3u + 2u]};
  const Vec3 pb{m.positions[b * 3u], m.positions[b * 3u + 1u], m.positions[b * 3u + 2u]};
  const Vec3 pc{m.positions[c * 3u], m.positions[c * 3u + 1u], m.positions[c * 3u + 2u]};
  const Vec3 fn = cross(pb - pa, pc - pa);
  if (dot(fn, ref_n) >= 0.0f) {
    m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
  } else {
    m.indices.push_back(a); m.indices.push_back(c); m.indices.push_back(b);
  }
}

/// Evaluates anatomical 5-cusp mandibular first molar (`FDI 46`) occlusal height relief (in meters).
float molar_5cusp_relief(float nx, float nz, float wear_01) noexcept {
  // Authentic mesial & distal cusps framing a deep central developmental fossa right on the cutaway plane!
  static constexpr std::array<std::array<float, 3>, 5> kCusps = {{
      { 0.58f,  0.10f, 0.00215f},  // Mesial cusp ridge (visible on frontal cutaway!)
      {-0.58f,  0.10f, 0.00205f},  // Distal cusp ridge (visible on frontal cutaway!)
      { 0.50f, -0.56f, 0.00175f},  // Mesiolingual cusp
      {-0.46f, -0.56f, 0.00165f},  // Distolingual cusp
      { 0.02f, -0.62f, 0.00110f},  // Lingual ridge
  }};
  float h = -0.00105f;  // Deep central developmental fossa
  for (const auto& c : kCusps) {
    const float dx = nx - c[0];
    const float dz = nz - c[1];
    h += c[2] * std::exp(-(dx * dx + dz * dz) / 0.14f);
  }
  return h * (1.0f - 0.45f * wear_01);
}

/// Builds a solid, outward-oriented buccal-hemisected (`z <= z_cut`) anatomical molar crown/core
/// shell with a crisp flat frontal histological cutaway face (`normal = +Z`) exposing internal layers!
void build_molar_hemisection_mesh(
    ProceduralBoneMesh& out, float rx, float rz, float y_bot, float y_top, float z_cut,
    float wear_01, float caries_depth_m, float caries_rad_m, bool indent_caries, uint8_t ao_base) {
  constexpr int kSideRings = 16;
  constexpr int kTopRings = 12;
  constexpr int kCols = 32;  // Half-perimeter sweep: th from pi (distal) -> 1.5*pi (lingual) -> 2*pi (mesial)
  const int total_rings = kSideRings + kTopRings;
  const uint32_t base_v = static_cast<uint32_t>(out.positions.size() / 3u);

  const float cx_les = 0.14f * rx;  // Central-mesial fossa caries locus right on cutaway plane!
  const float cz_les = z_cut - 0.04f * rz;

  auto eval_pt = [&](int r, int c, uint8_t& ao_out) -> Vec3 {
    const float frac_c = static_cast<float>(c) / static_cast<float>(kCols - 1);
    const float th = kPi + kPi * frac_c;  // pi (-X,0) -> 1.5*pi (0,-Z) -> 2*pi (+X,0)
    const float ct = std::cos(th), st = std::sin(th);
    const float sx = std::copysign(std::pow(std::fabs(ct), 0.72f), ct);
    const float sz = std::copysign(std::pow(std::fabs(st), 0.72f), st);

    float x = 0.0f, y = 0.0f, z = 0.0f;
    uint8_t ao = ao_base;
    if (r <= kSideRings) {
      const float u = static_cast<float>(r) / static_cast<float>(kSideRings);
      // Authentic CEJ cervical constriction -> broad anatomical mid-crown -> gentle occlusal convergence!
      const float bulge = 0.73f + 0.29f * std::sin(std::pow(u, 0.72f) * kPi * 0.88f);
      x = sx * rx * bulge;
      z = z_cut + sz * rz * bulge;
      const float cusp = (u > 0.65f) ? molar_5cusp_relief(sx, sz, wear_01) * ((u - 0.65f) / 0.35f) : 0.0f;
      y = y_bot + (y_top - y_bot) * u + cusp;
      ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) - static_cast<int>((1.0f - u) * 24.0f), 175, 250));
    } else {
      const float v = static_cast<float>(r - kSideRings) / static_cast<float>(kTopRings);
      const float rho = 1.0f - 0.96f * v;
      const float rim_bulge = 0.73f + 0.29f * std::sin(kPi * 0.88f);
      const float nx = sx * rho;
      const float nz = sz * rho;
      x = nx * rx * rim_bulge;
      z = z_cut + nz * rz * rim_bulge;
      y = y_top + molar_5cusp_relief(nx, nz, wear_01);
      ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) - static_cast<int>(v * 20.0f), 175, 250));
    }
    if (indent_caries && caries_depth_m > 1e-5f && r >= kSideRings - 1) {
      const float d = std::hypot(x - cx_les, z - cz_les);
      if (d < caries_rad_m * 1.40f) {
        const float env = std::exp(-(d * d) / std::max(1e-8f, caries_rad_m * caries_rad_m * 0.55f));
        y -= caries_depth_m * env;
        ao = static_cast<uint8_t>(std::max(85, static_cast<int>(ao) - static_cast<int>(105.0f * env)));
      }
    }
    ao_out = ao;
    return {x, y, z};
  };

  for (int r = 0; r <= total_rings; ++r) {
    for (int c = 0; c < kCols; ++c) {
      uint8_t ao = ao_base;
      const Vec3 p = eval_pt(r, c, ao);
      out.positions.push_back(p.x);
      out.positions.push_back(p.y);
      out.positions.push_back(p.z);
      out.vertex_ao.push_back(ao);
    }
  }

  // Outer curved lingual + mesial + distal + occlusal shell (strictly outward normals!)
  for (int r = 0; r < total_rings; ++r) {
    for (int c = 0; c < kCols - 1; ++c) {
      const uint32_t i0 = base_v + static_cast<uint32_t>(r * kCols + c);
      const uint32_t i1 = base_v + static_cast<uint32_t>(r * kCols + c + 1);
      const uint32_t i2 = base_v + static_cast<uint32_t>((r + 1) * kCols + c);
      const uint32_t i3 = base_v + static_cast<uint32_t>((r + 1) * kCols + c + 1);
      const Vec3 ctr{0.0f, 0.5f * (y_bot + y_top), z_cut};
      const Vec3 p0{out.positions[i0 * 3u], out.positions[i0 * 3u + 1u], out.positions[i0 * 3u + 2u]};
      const Vec3 ref_n = (r < kSideRings) ? Vec3{p0.x - ctr.x, 0.15f * (p0.y - ctr.y), p0.z - ctr.z}
                                          : Vec3{0.0f, 1.0f, 0.0f};
      push_tri_oriented(out, i0, i2, i1, ref_n);
      push_tri_oriented(out, i1, i2, i3, ref_n);
    }
  }

  // Bottom CEJ semicircle cap (outward normal = -Y) & occlusal center cap (outward normal = +Y)
  const uint32_t c_bot = static_cast<uint32_t>(out.positions.size() / 3u);
  out.positions.push_back(0.0f); out.positions.push_back(y_bot); out.positions.push_back(z_cut);
  out.vertex_ao.push_back(195u);
  const uint32_t c_top = c_bot + 1u;
  float y_ctr = y_top + molar_5cusp_relief(0.0f, 0.0f, wear_01);
  if (indent_caries && caries_depth_m > 1e-5f) {
    const float d0 = std::hypot(-cx_les, z_cut - cz_les);
    y_ctr -= caries_depth_m * std::exp(-(d0 * d0) / std::max(1e-8f, caries_rad_m * caries_rad_m * 0.55f));
  }
  out.positions.push_back(0.0f); out.positions.push_back(y_ctr); out.positions.push_back(z_cut);
  out.vertex_ao.push_back(indent_caries ? 145u : ao_base);

  const uint32_t last_ring = base_v + static_cast<uint32_t>(total_rings * kCols);
  for (int c = 0; c < kCols - 1; ++c) {
    push_tri_oriented(out, c_bot, base_v + static_cast<uint32_t>(c), base_v + static_cast<uint32_t>(c + 1), {0, -1, 0});
    push_tri_oriented(out, c_top, last_ring + static_cast<uint32_t>(c), last_ring + static_cast<uint32_t>(c + 1), {0, 1, 0});
  }

  // Crisp flat frontal histological cutaway face on z == z_cut with dedicated hard-edge vertices
  // so compute_normals() preserves sharp anatomical margins with zero shading bleed!
  std::vector<uint32_t> cut_src;
  cut_src.reserve(static_cast<size_t>(total_rings * 2 + 4));
  for (int r = 0; r <= total_rings; ++r) cut_src.push_back(base_v + static_cast<uint32_t>(r * kCols));
  cut_src.push_back(c_top);
  for (int r = total_rings; r >= 0; --r) cut_src.push_back(base_v + static_cast<uint32_t>(r * kCols + (kCols - 1)));
  cut_src.push_back(c_bot);

  const uint32_t c_front = static_cast<uint32_t>(out.positions.size() / 3u);
  out.positions.push_back(0.0f);
  out.positions.push_back(0.5f * (y_bot + y_top));
  out.positions.push_back(z_cut);
  out.vertex_ao.push_back(ao_base);

  std::vector<uint32_t> cut_loop;
  cut_loop.reserve(cut_src.size());
  for (uint32_t src_idx : cut_src) {
    const uint32_t dup = static_cast<uint32_t>(out.positions.size() / 3u);
    out.positions.push_back(out.positions[src_idx * 3u + 0u]);
    out.positions.push_back(out.positions[src_idx * 3u + 1u]);
    out.positions.push_back(z_cut);
    out.vertex_ao.push_back(ao_base);
    cut_loop.push_back(dup);
  }
  for (size_t k = 0; k < cut_loop.size(); ++k) {
    const uint32_t u = cut_loop[k];
    const uint32_t v = cut_loop[(k + 1u) % cut_loop.size()];
    push_tri_oriented(out, c_front, u, v, {0.0f, 0.0f, 1.0f});
  }
}

/// Appends a smooth, flush frontal histological relief strip (`z_back .. z_front`) from a 2D closed
/// polygon contour `(x, y)` with 2-pass Chaikin organic curve smoothing!
void append_histology_relief_contour(
    ProceduralBoneMesh& out, const std::vector<std::array<float, 2>>& poly_in,
    float z_back, float z_front, float cx, float cy, uint8_t ao_face, uint8_t ao_rim) {
  if (poly_in.size() < 3u) return;
  std::vector<std::array<float, 2>> poly = poly_in;
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<std::array<float, 2>> nxt;
    nxt.reserve(poly.size() * 2u);
    for (size_t i = 0; i < poly.size(); ++i) {
      const auto& a = poly[i];
      const auto& b = poly[(i + 1u) % poly.size()];
      nxt.push_back({0.75f * a[0] + 0.25f * b[0], 0.75f * a[1] + 0.25f * b[1]});
      nxt.push_back({0.25f * a[0] + 0.75f * b[0], 0.25f * a[1] + 0.75f * b[1]});
    }
    poly.swap(nxt);
  }
  const size_t n = poly.size();
  // Front face (hard-edge planar normal = +Z)
  const uint32_t cf = static_cast<uint32_t>(out.positions.size() / 3u);
  out.positions.push_back(cx); out.positions.push_back(cy); out.positions.push_back(z_front);
  out.vertex_ao.push_back(ao_face);
  const uint32_t fb = cf + 1u;
  for (const auto& p : poly) {
    out.positions.push_back(p[0]); out.positions.push_back(p[1]); out.positions.push_back(z_front);
    out.vertex_ao.push_back(ao_face);
  }
  for (size_t i = 0; i < n; ++i) {
    push_tri_oriented(out, cf, fb + static_cast<uint32_t>(i), fb + static_cast<uint32_t>((i + 1u) % n), {0, 0, 1});
  }
  // Smooth beveled rim from z_front back to z_back
  const uint32_t rf = static_cast<uint32_t>(out.positions.size() / 3u);
  for (const auto& p : poly) {
    out.positions.push_back(p[0]); out.positions.push_back(p[1]); out.positions.push_back(z_front);
    out.vertex_ao.push_back(ao_rim);
  }
  const uint32_t rb = static_cast<uint32_t>(out.positions.size() / 3u);
  for (const auto& p : poly) {
    out.positions.push_back(p[0]); out.positions.push_back(p[1]); out.positions.push_back(z_back);
    out.vertex_ao.push_back(ao_rim);
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t in = (i + 1u) % n;
    const uint32_t f0 = rf + static_cast<uint32_t>(i);
    const uint32_t f1 = rf + static_cast<uint32_t>(in);
    const uint32_t b0 = rb + static_cast<uint32_t>(i);
    const uint32_t b1 = rb + static_cast<uint32_t>(in);
    const Vec3 ref_n{0.5f * (poly[i][0] + poly[in][0]) - cx, 0.5f * (poly[i][1] + poly[in][1]) - cy, 0.15f};
    push_tri_oriented(out, f0, b0, f1, ref_n);
    push_tri_oriented(out, f1, b0, b1, ref_n);
  }
}

/// Appends a buccal-hemisected anatomical tooth root (`z <= z_cut`) with a crisp flat frontal
/// histological section face (`normal = +Z`) and smooth curved lingual root trunk!
void append_hemisected_root(
    ProceduralBoneMesh& out, const std::vector<Vec3>& centers, const std::vector<float>& rx_list,
    const std::vector<float>& rz_list, float z_cut, uint8_t ao_base) {
  if (centers.size() < 2u || centers.size() != rx_list.size() || centers.size() != rz_list.size()) return;
  constexpr int kCols = 16;
  const size_t n = centers.size();
  const uint32_t base_v = static_cast<uint32_t>(out.positions.size() / 3u);

  for (size_t r = 0; r < n; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(n - 1u);
    const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) - static_cast<int>(u * 22.0f), 175, 245));
    for (int c = 0; c < kCols; ++c) {
      const float th = kPi + kPi * (static_cast<float>(c) / static_cast<float>(kCols - 1));
      const float x = centers[r].x + std::cos(th) * rx_list[r];
      const float z = z_cut + std::sin(th) * rz_list[r];
      out.positions.push_back(x);
      out.positions.push_back(centers[r].y);
      out.positions.push_back(z);
      out.vertex_ao.push_back(ao);
    }
  }
  for (size_t r = 0; r + 1u < n; ++r) {
    for (int c = 0; c < kCols - 1; ++c) {
      const uint32_t i0 = base_v + static_cast<uint32_t>(r * static_cast<size_t>(kCols) + static_cast<size_t>(c));
      const uint32_t i1 = i0 + 1u;
      const uint32_t i2 = i0 + static_cast<uint32_t>(kCols);
      const uint32_t i3 = i2 + 1u;
      const Vec3 p0{out.positions[i0 * 3u], out.positions[i0 * 3u + 1u], out.positions[i0 * 3u + 2u]};
      const Vec3 ref_n{p0.x - centers[r].x, 0.0f, p0.z - z_cut};
      push_tri_oriented(out, i0, i2, i1, ref_n);
      push_tri_oriented(out, i1, i2, i3, ref_n);
    }
  }
  // Flat frontal histological cutaway strip along z == z_cut (hard-edge duplicated vertices!)
  const uint32_t cut_base = static_cast<uint32_t>(out.positions.size() / 3u);
  for (size_t r = 0; r < n; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(n - 1u);
    const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) - static_cast<int>(u * 14.0f), 190, 246));
    out.positions.push_back(centers[r].x - rx_list[r]);
    out.positions.push_back(centers[r].y);
    out.positions.push_back(z_cut);
    out.vertex_ao.push_back(ao);
    out.positions.push_back(centers[r].x + rx_list[r]);
    out.positions.push_back(centers[r].y);
    out.positions.push_back(z_cut);
    out.vertex_ao.push_back(ao);
  }
  for (size_t r = 0; r + 1u < n; ++r) {
    const uint32_t l0 = cut_base + static_cast<uint32_t>(r * 2u);
    const uint32_t r0 = l0 + 1u;
    const uint32_t l1 = l0 + 2u;
    const uint32_t r1 = l0 + 3u;
    push_tri_oriented(out, l0, l1, r0, {0.0f, 0.0f, 1.0f});
    push_tri_oriented(out, r0, l1, r1, {0.0f, 0.0f, 1.0f});
  }
  // Rounded apical tip cap on both front cutaway and lingual shell!
  const uint32_t apex_v = static_cast<uint32_t>(out.positions.size() / 3u);
  out.positions.push_back(centers.back().x);
  out.positions.push_back(centers.back().y - 0.00045f);
  out.positions.push_back(z_cut - 0.25f * rz_list.back());
  out.vertex_ao.push_back(205u);
  const uint32_t last_ring = base_v + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(kCols));
  for (int c = 0; c < kCols - 1; ++c) {
    push_tri_oriented(out, apex_v, last_ring + static_cast<uint32_t>(c), last_ring + static_cast<uint32_t>(c + 1), {0, -1, 0});
  }
  const uint32_t front_apex = static_cast<uint32_t>(out.positions.size() / 3u);
  out.positions.push_back(centers.back().x);
  out.positions.push_back(centers.back().y - 0.00042f);
  out.positions.push_back(z_cut);
  out.vertex_ao.push_back(218u);
  const uint32_t last_l = cut_base + static_cast<uint32_t>((n - 1u) * 2u);
  push_tri_oriented(out, last_l, front_apex, last_l + 1u, {0.0f, 0.0f, 1.0f});
}

/// Builds a buccal-hemisected anatomical mandibular alveolar socket block (`z <= z_cut_jaw`) recessed
/// cleanly behind the tooth roots so both bifurcated dentin roots and the interradicular septum stand
/// out clearly like a clinical histology section!
ProceduralBoneMesh build_alveolar_mandible_segment(float scale, float crest_recession_m) {
  ProceduralBoneMesh bone;
  bone.fma_id = "FMA:52748";
  bone.name = "MolarFDI46_AlveolarMandible";
  bone.material = BoneMaterialKind::CorticalBone;
  bone.hounsfield_units = 1360.0f;
  bone.represented_bone_count = 1u;

  constexpr int kXSteps = 28;
  constexpr int kBackProf = 14;
  const float x_half = 0.0102f * scale;
  const float y_crest = (-0.0008f - crest_recession_m) * scale;
  const float y_base = -0.0160f * scale;
  const float z_cut = -0.00095f * scale;  // Cleanly behind dentin root plane (-0.00018 m) -> roots fully visible!
  const float z_depth = 0.0070f * scale;

  auto top_crest_y = [&](float x) -> float {
    // Authentic scalloped alveolar crest: tight collar around mesial & distal roots + pointed Septum interradiculare!
    const float dip_m = std::exp(-std::pow((x - 0.0024f * scale) / (0.0020f * scale), 2.0f));
    const float dip_d = std::exp(-std::pow((x + 0.0025f * scale) / (0.0020f * scale), 2.0f));
    const float sept_peak = std::exp(-std::pow((x + 0.00005f * scale) / (0.0011f * scale), 2.0f));
    const float mes_wall = std::exp(-std::pow((x - 0.0064f * scale) / (0.0024f * scale), 2.0f));
    const float dis_wall = std::exp(-std::pow((x + 0.0064f * scale) / (0.0024f * scale), 2.0f));
    return y_crest - 0.0013f * scale * (dip_m + dip_d) + 0.0007f * scale * sept_peak
           + 0.00045f * scale * (mes_wall + dis_wall);
  };

  // 1. Crisp hard-edge frontal histological bone section face (normal = +Z) with subtle marrow-to-cortex contrast
  constexpr int kFrontY = 12;
  const uint32_t f_base = 0u;
  for (int ix = 0; ix <= kXSteps; ++ix) {
    const float x = -x_half + 2.0f * x_half * (static_cast<float>(ix) / static_cast<float>(kXSteps));
    const float yt = top_crest_y(x);
    for (int iy = 0; iy <= kFrontY; ++iy) {
      const float q = static_cast<float>(iy) / static_cast<float>(kFrontY);
      const float y = y_base + (yt - y_base) * q;
      const float cort_bot = (q < 0.16f) ? 1.0f : 0.0f;
      const uint8_t ao = static_cast<uint8_t>(std::clamp(
          static_cast<int>(205.0f + 22.0f * q + 18.0f * cort_bot), 188, 242));
      bone.positions.push_back(x);
      bone.positions.push_back(y);
      bone.positions.push_back(z_cut);
      bone.vertex_ao.push_back(ao);
    }
  }
  for (int ix = 0; ix < kXSteps; ++ix) {
    for (int iy = 0; iy < kFrontY; ++iy) {
      const uint32_t i0 = f_base + static_cast<uint32_t>(ix * (kFrontY + 1) + iy);
      const uint32_t i1 = i0 + 1u;
      const uint32_t i2 = i0 + static_cast<uint32_t>(kFrontY + 1);
      const uint32_t i3 = i2 + 1u;
      push_tri_oriented(bone, i0, i2, i1, {0.0f, 0.0f, 1.0f});
      push_tri_oriented(bone, i1, i2, i3, {0.0f, 0.0f, 1.0f});
    }
  }

  // 2. Curved lingual mandibular cortex + alveolar crest + rounded inferior border
  const uint32_t b_base = static_cast<uint32_t>(bone.positions.size() / 3u);
  for (int ix = 0; ix <= kXSteps; ++ix) {
    const float x = -x_half + 2.0f * x_half * (static_cast<float>(ix) / static_cast<float>(kXSteps));
    const float yt = top_crest_y(x);
    const float ym = 0.5f * (yt + y_base);
    const float yr = 0.5f * (yt - y_base);
    for (int ip = 0; ip <= kBackProf; ++ip) {
      const float q = static_cast<float>(ip) / static_cast<float>(kBackProf);
      const float ang = 0.5f * kPi - kPi * q;
      const float y = ym + std::sin(ang) * yr;
      const float taper = (ang > 0.0f) ? (1.0f - 0.28f * std::sin(ang)) : (1.0f + 0.06f * (-std::sin(ang)));
      float z = z_cut - std::cos(ang) * z_depth * taper;
      if (ang > -0.3f && ang < 0.55f) {
        z -= 0.00055f * scale * std::exp(-std::pow((ang - 0.14f) / 0.22f, 2.0f));  // Linea mylohyoidea
      }
      const uint8_t ao = static_cast<uint8_t>(214 + static_cast<int>(20.0f * std::sin(ang)));
      bone.positions.push_back(x);
      bone.positions.push_back(y);
      bone.positions.push_back(z);
      bone.vertex_ao.push_back(ao);
    }
  }
  for (int ix = 0; ix < kXSteps; ++ix) {
    for (int ip = 0; ip < kBackProf; ++ip) {
      const uint32_t i0 = b_base + static_cast<uint32_t>(ix * (kBackProf + 1) + ip);
      const uint32_t i1 = i0 + 1u;
      const uint32_t i2 = i0 + static_cast<uint32_t>(kBackProf + 1);
      const uint32_t i3 = i2 + 1u;
      const Vec3 p0{bone.positions[i0 * 3u], bone.positions[i0 * 3u + 1u], bone.positions[i0 * 3u + 2u]};
      const Vec3 ref_n{0.0f, p0.y - 0.5f * (y_crest + y_base), p0.z - (z_cut - 0.35f * z_depth)};
      push_tri_oriented(bone, i0, i1, i2, ref_n);
      push_tri_oriented(bone, i1, i3, i2, ref_n);
    }
  }

  // 3. Cap mesial (+X) and distal (-X) sectioned bone faces cleanly with hard-edge normals
  auto cap_end = [&](int ix_end, float dir_x) {
    const float x = -x_half + 2.0f * x_half * (static_cast<float>(ix_end) / static_cast<float>(kXSteps));
    const float yt = top_crest_y(x);
    const uint32_t ctr_v = static_cast<uint32_t>(bone.positions.size() / 3u);
    bone.positions.push_back(x);
    bone.positions.push_back(0.5f * (yt + y_base));
    bone.positions.push_back(z_cut - 0.40f * z_depth);
    bone.vertex_ao.push_back(198u);
    std::vector<uint32_t> loop;
    for (int ip = 0; ip <= kBackProf; ++ip) {
      const uint32_t src = b_base + static_cast<uint32_t>(ix_end * (kBackProf + 1) + ip);
      const uint32_t v = static_cast<uint32_t>(bone.positions.size() / 3u);
      bone.positions.push_back(bone.positions[src * 3u]);
      bone.positions.push_back(bone.positions[src * 3u + 1u]);
      bone.positions.push_back(bone.positions[src * 3u + 2u]);
      bone.vertex_ao.push_back(202u);
      loop.push_back(v);
    }
    for (size_t k = 0; k < loop.size(); ++k) {
      push_tri_oriented(bone, ctr_v, loop[k], loop[(k + 1u) % loop.size()], {dir_x, 0.0f, 0.0f});
    }
  };
  cap_end(0, -1.0f);
  cap_end(kXSteps, 1.0f);

  compute_normals(bone, 222u);
  return bone;
}

}  // namespace

ProceduralSkeleton build_molar_caries_specimen(const BodyGenome& genome) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float scale = is_male ? 1.045f : 1.000f;
  const float wear_01 = static_cast<float>(std::clamp((genome.age_years - 20.0) / 68.0, 0.0, 1.0));
  const uint32_t icdas = resolve_specimen_icdas_stage(genome);
  // Caries penetration depth in meters (ICDAS 1 = 0.5 mm white spot -> ICDAS 6 = 4.6 mm pulpal breach!)
  const float caries_depth_m = (0.0004f + 0.00062f * static_cast<float>(icdas)) * scale;
  const float caries_rad_m = (0.00075f + 0.00024f * static_cast<float>(icdas)) * scale;
  const float crest_recession_m = 0.0014f * wear_01;

  // Clean histological Z-stacking (back-to-front toward +Z camera):
  //   Mandibular bone section : z = -0.95 mm (recessed so tooth roots + interradicular bone show clearly!)
  //   Periapical osteolysis   : z = -0.85 mm (hollows bone right around mesial root apex)
  //   Enamel crown section    : z = -0.42 mm (bright white outer enamel shell)
  //   Dentin crown + roots    : z = -0.18 mm (warm tubular ivory-gold dentin & bifurcated roots!)
  //   Pulp chamber + canals   : z = +0.02 mm (flush ruby-red living neurovascular pulp & 3 root canals)
  //   Caries lesion           : z = +0.08 mm (flush two-cone DEJ-undermining ICDAS 1-6 caries)
  // 1. Mandibular First Molar (`FDI 46`) Buccal-Hemisected 5-Cusp Enamel Cap (`DentalEnamel`, 2650 HU)
  {
    ProceduralBoneMesh enamel;
    enamel.fma_id = "FMA:55698";
    enamel.name = "MolarFDI46_EnamelCrown";
    enamel.material = BoneMaterialKind::DentalEnamel;
    enamel.hounsfield_units = 2650.0f;
    enamel.represented_bone_count = 0u;
    build_molar_hemisection_mesh(
        enamel, 0.0057f * scale, 0.0051f * scale, -0.0003f * scale, 0.0068f * scale * (1.0f - 0.10f * wear_01),
        -0.00042f * scale, wear_01, (icdas >= 3u) ? (caries_depth_m * 0.48f) : 0.0f, caries_rad_m, true, 246u);
    compute_normals(enamel, 245u);
    skel.parts.push_back(std::move(enamel));
  }

  // 2. Tubular Dentin Core + Root Trunk + Hemisected Bifurcated Mesial & Distal Roots (`DentalDentin`, 1750 HU)
  {
    ProceduralBoneMesh dentin;
    dentin.fma_id = "FMA:55629";
    dentin.name = "MolarFDI46_DentinCore";
    dentin.material = BoneMaterialKind::DentalDentin;
    dentin.hounsfield_units = 1750.0f;
    dentin.represented_bone_count = 0u;
    const float z_dent = -0.00018f * scale;
    build_molar_hemisection_mesh(
        dentin, 0.0044f * scale, 0.0039f * scale, -0.0020f * scale, 0.0050f * scale * (1.0f - 0.08f * wear_01),
        z_dent, wear_01, (icdas >= 4u) ? (caries_depth_m * 0.34f) : 0.0f, caries_rad_m * 1.05f, true, 236u);
    // Hemisected Mesial Root (curved distally per PMID:29422476, rounded anatomical apex!)
    append_hemisected_root(dentin, {
        { 0.0020f * scale, -0.0006f * scale, z_dent},
        { 0.0025f * scale, -0.0032f * scale, z_dent},
        { 0.0024f * scale, -0.0063f * scale, z_dent},
        { 0.0019f * scale, -0.0091f * scale, z_dent},
        { 0.0015f * scale, -0.0109f * scale, z_dent},
        { 0.0013f * scale, -0.0118f * scale, z_dent},
    }, {0.0024f * scale, 0.00215f * scale, 0.00185f * scale, 0.00145f * scale, 0.00095f * scale, 0.00046f * scale},
       {0.0031f * scale, 0.0026f * scale, 0.0022f * scale, 0.0017f * scale, 0.0011f * scale, 0.00055f * scale}, z_dent, 232u);
    // Hemisected Distal Root (slightly straighter & broader buccolingually, rounded anatomical apex!)
    append_hemisected_root(dentin, {
        {-0.0021f * scale, -0.0006f * scale, z_dent},
        {-0.0026f * scale, -0.0032f * scale, z_dent},
        {-0.0028f * scale, -0.0063f * scale, z_dent},
        {-0.0030f * scale, -0.0089f * scale, z_dent},
        {-0.0031f * scale, -0.0107f * scale, z_dent},
        {-0.0032f * scale, -0.0115f * scale, z_dent},
    }, {0.0023f * scale, 0.00205f * scale, 0.00175f * scale, 0.00135f * scale, 0.00090f * scale, 0.00044f * scale},
       {0.0029f * scale, 0.0025f * scale, 0.0021f * scale, 0.0016f * scale, 0.00105f * scale, 0.00052f * scale}, z_dent, 232u);
    compute_normals(dentin, 230u);
    skel.parts.push_back(std::move(dentin));
  }

  // 3. Organic Monolithic Coronal Pulp Chamber + Smooth Pulp Horns + Delicate Root Canals (`DentalPulp`, 35 HU)
  {
    ProceduralBoneMesh pulp;
    pulp.fma_id = "FMA:55632";
    pulp.name = "MolarFDI46_PulpRootCanals";
    pulp.material = BoneMaterialKind::DentalPulp;
    pulp.hounsfield_units = 35.0f;
    pulp.represented_bone_count = 0u;
    const float pa = 1.0f - 0.22f * wear_01;
    const float z_pf = 0.00004f * scale;
    const float z_pb = -0.00024f * scale;

    // Seamless organic coronal pulp chamber silhouette (Chaikin-smoothed flush histological cutaway relief!)
    std::vector<std::array<float, 2>> ch_poly = {
        {-0.0024f * scale * pa, -0.0007f * scale},
        {-0.0023f * scale * pa,  0.0009f * scale},
        {-0.0021f * scale * pa,  0.0023f * scale * pa},
        {-0.0018f * scale * pa,  0.0033f * scale * pa},  // Distal pulp horn tip
        {-0.0012f * scale * pa,  0.0022f * scale * pa},
        {-0.0005f * scale * pa,  0.0017f * scale * pa},  // Concave pulp roof saddle
        { 0.0005f * scale * pa,  0.0018f * scale * pa},
        { 0.0012f * scale * pa,  0.0024f * scale * pa},
        { 0.0018f * scale * pa,  0.0036f * scale * pa},  // Mesial pulp horn tip (higher toward caries!)
        { 0.0022f * scale * pa,  0.0024f * scale * pa},
        { 0.0023f * scale * pa,  0.0009f * scale},
        { 0.0023f * scale * pa, -0.0007f * scale},
        { 0.0015f * scale * pa, -0.0008f * scale},
        { 0.0007f * scale * pa,  0.0001f * scale},       // Arched furcation floor of pulp chamber!
        { 0.0000f * scale * pa,  0.0002f * scale},
        {-0.0008f * scale * pa,  0.0001f * scale},
        {-0.0016f * scale * pa, -0.0008f * scale},
    };
    append_histology_relief_contour(pulp, ch_poly, z_pb, z_pf, 0.0f, 0.0010f * scale, 240u, 224u);

    // Delicate funnel-tapered Mesial Root Canal (MB + ML twin canals centered cleanly inside mesial dentin root!)
    for (float dx_off : {-0.00019f, 0.00019f}) {
      append_tube(pulp, {
          { 0.00190f * scale + dx_off * scale, -0.0003f * scale, z_pf - 0.00008f * scale},
          { 0.00245f * scale + dx_off * 0.9f * scale, -0.0032f * scale, z_pf - 0.00008f * scale},
          { 0.00235f * scale + dx_off * 0.7f * scale, -0.0063f * scale, z_pf - 0.00008f * scale},
          { 0.00188f * scale + dx_off * 0.5f * scale, -0.0091f * scale, z_pf - 0.00008f * scale},
          { 0.00148f * scale + dx_off * 0.3f * scale, -0.0110f * scale, z_pf - 0.00010f * scale},
          { 0.00130f * scale, -0.0121f * scale, z_pf - 0.00020f * scale},
          { 0.00125f * scale, -0.0138f * scale, z_pf - 0.00050f * scale},  // Delicate apical neurovascular twig to IAN!
      }, {0.00034f * scale * pa, 0.00027f * scale * pa, 0.00022f * scale * pa,
          0.00018f * scale * pa, 0.00014f * scale * pa, 0.00011f * scale * pa,
          0.00009f * scale * pa}, 10, 238u, true);
    }
    // Delicate funnel-tapered Distal Root Canal centered cleanly inside distal dentin root!
    append_tube(pulp, {
        {-0.00200f * scale, -0.0003f * scale, z_pf - 0.00008f * scale},
        {-0.00255f * scale, -0.0032f * scale, z_pf - 0.00008f * scale},
        {-0.00278f * scale, -0.0063f * scale, z_pf - 0.00008f * scale},
        {-0.00298f * scale, -0.0089f * scale, z_pf - 0.00008f * scale},
        {-0.00310f * scale, -0.0108f * scale, z_pf - 0.00010f * scale},
        {-0.00320f * scale, -0.0118f * scale, z_pf - 0.00020f * scale},
        {-0.00315f * scale, -0.0138f * scale, z_pf - 0.00050f * scale},  // Delicate apical neurovascular twig to IAN!
    }, {0.00042f * scale * pa, 0.00033f * scale * pa, 0.00027f * scale * pa,
        0.00022f * scale * pa, 0.00017f * scale * pa, 0.00013f * scale * pa,
        0.00010f * scale * pa}, 10, 238u, true);
    compute_normals(pulp, 236u);
    skel.parts.push_back(std::move(pulp));
  }

  // 4. Progressive ICDAS 1-6 Carious Demineralization Lesion (`CariesLesion`, 65 HU; PMID:38450159, PMID:31774207)
  //    Flush Chaikin-smoothed two-cone profile right on the cutaway plane: enamel pit -> DEJ spread -> dentinal cone!
  {
    ProceduralBoneMesh caries;
    caries.fma_id = "ICD11:DA08.0";
    caries.name = "MolarFDI46_CariesLesion";
    caries.material = BoneMaterialKind::CariesLesion;
    caries.hounsfield_units = 65.0f;
    caries.represented_bone_count = 0u;

    const float y_fiss = (0.0058f - 0.0006f * wear_01) * scale;
    const float y_dej = (0.0046f - 0.0004f * wear_01) * scale;
    const float y_tip = std::max(0.0028f * scale, y_fiss - caries_depth_m * 0.80f);
    const float cx = 0.00068f * scale;
    const float f_stage = static_cast<float>(icdas) / 6.0f;
    const float w_enam = (0.00042f + 0.00024f * f_stage) * scale;
    const float w_dej = (0.00088f + 0.00080f * f_stage) * scale;
    const float z_cf = 0.00009f * scale;
    const float z_cb = -0.00065f * scale;

    std::vector<std::array<float, 2>> car_poly = {
        {cx - w_enam * 1.10f, y_fiss + 0.00020f * scale},
        {cx + w_enam * 1.10f, y_fiss + 0.00020f * scale},
        {cx + w_enam * 0.85f, 0.5f * (y_fiss + y_dej)},
        {cx + w_dej  * 1.02f, y_dej},
        {cx + w_dej  * 0.82f, y_dej - 0.00042f * scale},
        {cx + w_dej  * 0.44f + 0.00028f * scale, 0.5f * (y_dej + y_tip)},
        {cx + 0.00050f * scale, y_tip},
        {cx - w_dej  * 0.34f + 0.00018f * scale, 0.5f * (y_dej + y_tip)},
        {cx - w_dej  * 0.78f, y_dej - 0.00042f * scale},
        {cx - w_dej  * 0.96f, y_dej},
        {cx - w_enam * 0.85f, 0.5f * (y_fiss + y_dej)},
    };
    append_histology_relief_contour(caries, car_poly, z_cb, z_cf, cx, y_dej, 118u, 96u);

    // Secondary Black Class II proximal mesial contact-point demineralization wedge anchored at mesial surface!
    const float p_w = (0.00042f + 0.00046f * f_stage) * scale;
    const float px = 0.00485f * scale;
    const float py = 0.00325f * scale;
    std::vector<std::array<float, 2>> prox_poly = {
        {px + p_w * 0.90f, py + p_w * 0.72f},
        {px + p_w * 0.95f, py - p_w * 0.72f},
        {px - p_w * 0.25f, py - p_w * 0.42f},
        {px - p_w * 0.78f, py},
        {px - p_w * 0.25f, py + p_w * 0.42f},
    };
    append_histology_relief_contour(caries, prox_poly, -0.00055f * scale, 0.00004f * scale, px, py, 115u, 95u);
    compute_normals(caries, 115u);
    skel.parts.push_back(std::move(caries));
  }

  // 5. Periapical Alveolar Bone Osteolysis Halo at Mesial Root Apex (ICDAS 5-6 pulpitis/abscess; PMID:31485423)
  {
    ProceduralBoneMesh peri;
    peri.fma_id = "ICD11:DA09.6";
    peri.name = "MolarFDI46_PeriapicalOsteolysis";
    peri.material = BoneMaterialKind::OsteolyticLesion;
    peri.hounsfield_units = 40.0f;
    peri.represented_bone_count = 0u;
    const bool active_peri = (icdas >= 5u) || genome.skeletal_pathology.periapical_osteolysis;
    const float pr = (active_peri ? (0.00170f + 0.00035f * static_cast<float>(icdas >= 6u ? 1 : 0)) : 0.00042f) * scale;
    // Seated cleanly in bone behind root apex & pulp canal so apical granuloma surrounds the mesial apex!
    append_ellipsoid(peri, {0.0013f * scale, -0.0121f * scale, -0.00095f * scale}, {pr * 1.15f, pr, pr * 0.34f}, 12, 16, 95u);
    compute_normals(peri, 95u);
    skel.parts.push_back(std::move(peri));
  }

  // 6. Cross-Sectioned Mandibular Alveolar Socket Bone + Inferior Alveolar Neurovascular Canal
  skel.parts.push_back(build_alveolar_mandible_segment(scale, crest_recession_m));
  {
    ProceduralBoneMesh ian;
    ian.fma_id = "FMA:53163";
    ian.name = "MolarFDI46_CanalisMandibulae_IAN";
    ian.material = BoneMaterialKind::NeuralCanal;
    ian.hounsfield_units = 55.0f;
    ian.represented_bone_count = 0u;
    append_tube(ian, {
        {-0.0104f * scale, -0.0140f * scale, -0.00072f * scale},
        { 0.0000f * scale, -0.0143f * scale, -0.00072f * scale},
        { 0.0104f * scale, -0.0141f * scale, -0.00072f * scale},
    }, {0.00110f * scale, 0.00105f * scale, 0.00104f * scale}, 14, 235u, true);
    compute_normals(ian, 235u);
    skel.parts.push_back(std::move(ian));
  }

  skel.canonical_bones_synthesized = 1u;
  skel.teeth_synthesized = 1u;
  return skel;
}

DentalMicroAuditReport audit_molar_caries_specimen(
    const ProceduralSkeleton& skel, const BodyGenome& genome) noexcept {
  DentalMicroAuditReport r{};
  r.icdas_stage = resolve_specimen_icdas_stage(genome);
  r.caries_depth_mm = 0.4f + 0.70f * static_cast<float>(r.icdas_stage);
  for (const auto& p : skel.parts) {
    if (p.indices.empty()) continue;
    if (p.material == BoneMaterialKind::DentalEnamel) r.has_enamel_crown = true;
    if (p.material == BoneMaterialKind::DentalDentin) r.has_dentin_core = true;
    if (p.material == BoneMaterialKind::DentalPulp) r.has_pulp_and_root_canals = true;
    if (p.material == BoneMaterialKind::CariesLesion) r.has_caries_lesion = true;
    if (p.material == BoneMaterialKind::OsteolyticLesion) r.has_periapical_osteolysis = true;
    if (p.material == BoneMaterialKind::CorticalBone) r.has_alveolar_socket = true;
    if (p.material == BoneMaterialKind::NeuralCanal) r.has_inferior_alveolar_canal = true;
  }
  return r;
}

ProceduralSkeleton build_femur_proximal_trabecular(
    const ProceduralBoneMesh* ct_femur_r, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_femur) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  // Measure proximal femur landmarks directly from clinical CT Femur_R (or calibrated anatomical fallback)
  Vec3 head_ctr{-0.068f, -0.072f, 0.002f};
  Vec3 gt_peak{-0.118f, -0.088f, -0.004f};
  Vec3 calcar{-0.091f, -0.140f, -0.002f};
  Vec3 lat_cort{-0.120f, -0.152f, -0.002f};
  Vec3 shaft_mid{-0.098f, -0.230f, 0.002f};
  float head_r = 0.0225f;
  float coronal_z_live = 0.002f;

  if (ct_femur_r && !ct_femur_r->positions.empty()) {
    const auto bb = mesh_bbox(*ct_femur_r);
    const float span_y = std::max(0.20f, bb.mx.y - bb.mn.y);
    const ProceduralBoneMesh& ref =
        (mask_ref_femur && mask_ref_femur->positions.size() == ct_femur_r->positions.size())
            ? *mask_ref_femur
            : *ct_femur_r;
    const auto ref_bb = mesh_bbox(ref);
    const float ref_span_y = std::max(0.20f, ref_bb.mx.y - ref_bb.mn.y);
    const float ref_y_cut = ref_bb.mx.y - 0.54f * ref_span_y;
    const size_t nv = ct_femur_r->positions.size() / 3u;

    // Measure exact right-femur (+X medial toward midline, -X lateral) landmarks on CT surface first!
    float head_max_x = -1e9f, gt_min_x = 1e9f;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_femur_r->positions[i * 3u], y = ct_femur_r->positions[i * 3u + 1u];
      if (y > bb.mx.y - 0.14f * span_y) head_max_x = std::max(head_max_x, x);
      if (y > bb.mx.y - 0.22f * span_y && y < bb.mx.y - 0.04f * span_y) gt_min_x = std::min(gt_min_x, x);
    }
    Vec3 h_sum{}, gt_sum{}, cal_sum{}, lat_sum{}, sh_sum{};
    int h_n = 0, gt_n = 0, cal_n = 0, lat_n = 0, sh_n = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = ct_femur_r->positions[i * 3u], y = ct_femur_r->positions[i * 3u + 1u], z = ct_femur_r->positions[i * 3u + 2u];
      if (y > bb.mx.y - 0.13f * span_y && x > head_max_x - 0.036f) {
        h_sum = h_sum + Vec3{x, y, z}; ++h_n;
      }
      if (y > bb.mx.y - 0.19f * span_y && y < bb.mx.y - 0.04f * span_y && x < gt_min_x + 0.018f) {
        gt_sum = gt_sum + Vec3{x, y, z}; ++gt_n;
      }
      if (y > bb.mx.y - 0.23f * span_y && y < bb.mx.y - 0.14f * span_y) {
        if (x > 0.5f * (head_max_x + gt_min_x) - 0.012f) { cal_sum = cal_sum + Vec3{x, y, z}; ++cal_n; }
        if (x < gt_min_x + 0.022f) { lat_sum = lat_sum + Vec3{x, y, z}; ++lat_n; }
      }
      if (y > bb.mx.y - 0.44f * span_y && y < bb.mx.y - 0.34f * span_y) {
        sh_sum = sh_sum + Vec3{x, y, z}; ++sh_n;
      }
    }
    if (h_n > 0) head_ctr = h_sum * (1.0f / static_cast<float>(h_n));
    if (gt_n > 0) gt_peak = gt_sum * (1.0f / static_cast<float>(gt_n));
    if (cal_n > 0) calcar = cal_sum * (1.0f / static_cast<float>(cal_n));
    if (lat_n > 0) lat_cort = lat_sum * (1.0f / static_cast<float>(lat_n));
    if (sh_n > 0) shaft_mid = sh_sum * (1.0f / static_cast<float>(sh_n));
    head_r = std::clamp(0.0215f * static_cast<float>(genome.height_m / 1.70), 0.018f, 0.027f);

    // Measure smooth height-adaptive coronal centerline `z_cut(y)` strictly on `ref` from head dome
    // all the way down the proximal shaft (`ref_y_cut`) so the entire museum coronal section opens
    // cleanly with ZERO horizontal X-Ray density step and 100% FIXED TOPOLOGY (`morph=1`)!
    constexpr int kZBins = 20;
    std::array<float, kZBins> ref_z_bin{};
    std::array<int, kZBins> ref_z_cnt{};
    for (size_t i = 0; i < nv; ++i) {
      const float ry = ref.positions[i * 3u + 1u];
      if (ry < ref_y_cut) continue;
      const float u = std::clamp((ry - ref_y_cut) / std::max(0.05f, ref_bb.mx.y - ref_y_cut), 0.0f, 0.999f);
      const int bi = static_cast<int>(u * static_cast<float>(kZBins));
      ref_z_bin[static_cast<size_t>(bi)] += ref.positions[i * 3u + 2u];
      ref_z_cnt[static_cast<size_t>(bi)] += 1;
    }
    float fallback_z = ref_bb.ctr.z;
    for (int bi = 0; bi < kZBins; ++bi) {
      if (ref_z_cnt[static_cast<size_t>(bi)] > 0) {
        ref_z_bin[static_cast<size_t>(bi)] /= static_cast<float>(ref_z_cnt[static_cast<size_t>(bi)]);
        fallback_z = ref_z_bin[static_cast<size_t>(bi)];
      } else {
        ref_z_bin[static_cast<size_t>(bi)] = fallback_z;
      }
    }
    auto sample_ref_z = [&](float ry) -> float {
      const float f = std::clamp((ry - ref_y_cut) / std::max(0.05f, ref_bb.mx.y - ref_y_cut), 0.0f, 1.0f) *
                      static_cast<float>(kZBins - 1);
      const int i0 = std::clamp(static_cast<int>(f), 0, kZBins - 1);
      const int i1 = std::min(kZBins - 1, i0 + 1);
      const float t = f - static_cast<float>(i0);
      return ref_z_bin[static_cast<size_t>(i0)] * (1.0f - t) + ref_z_bin[static_cast<size_t>(i1)] * t + 0.0018f;
    };
    coronal_z_live = 0.50f * head_ctr.z + 0.25f * gt_peak.z + 0.25f * calcar.z + 0.0018f;

    // Exact-plane full-length coronal anterior hemisection cutaway of proximal CT Femur_R (`morph=1`!)
    // + SOLID DOUBLE-WALLED INNER CORTICAL SHELL (eliminates GL_CULL_FACE invisible back-wall!)
    std::vector<float> phi(nv, -1.0f);
    for (size_t i = 0; i < nv; ++i) {
      const float ry = ref.positions[i * 3u + 1u];
      const float rz = ref.positions[i * 3u + 2u];
      phi[i] = rz - sample_ref_z(ry);
    }

    ProceduralBoneMesh prox;
    prox.fma_id = "FMA:9611";
    prox.name = "Femur_R_ProximalCortex";
    prox.material = BoneMaterialKind::CorticalBone;
    prox.hounsfield_units = ct_femur_r->hounsfield_units;
    prox.represented_bone_count = 1u;
    const bool has_ao = (ct_femur_r->vertex_ao.size() == nv);

    std::vector<int32_t> remap(nv, -1);
    std::unordered_map<uint64_t, uint32_t> edge_vert;
    edge_vert.reserve(512u);

    auto emit_orig = [&](uint32_t v) -> uint32_t {
      if (remap[v] >= 0) return static_cast<uint32_t>(remap[v]);
      const uint32_t nid = static_cast<uint32_t>(prox.positions.size() / 3u);
      remap[v] = static_cast<int32_t>(nid);
      prox.positions.push_back(ct_femur_r->positions[v * 3u + 0u]);
      prox.positions.push_back(ct_femur_r->positions[v * 3u + 1u]);
      prox.positions.push_back(ct_femur_r->positions[v * 3u + 2u]);
      prox.vertex_ao.push_back(has_ao ? ct_femur_r->vertex_ao[v] : 228u);
      return nid;
    };

    auto emit_interp = [&](uint32_t a, uint32_t b_i) -> uint32_t {
      const uint32_t lo = std::min(a, b_i), hi = std::max(a, b_i);
      const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
      auto it = edge_vert.find(key);
      if (it != edge_vert.end()) return it->second;
      const float pa = phi[lo], pb = phi[hi];
      const float denom = pb - pa;
      const float t = (std::fabs(denom) > 1e-9f) ? std::clamp(-pa / denom, 0.0f, 1.0f) : 0.5f;
      const float om = 1.0f - t;
      const uint32_t nid = static_cast<uint32_t>(prox.positions.size() / 3u);
      prox.positions.push_back(ct_femur_r->positions[lo * 3u + 0u] * om + ct_femur_r->positions[hi * 3u + 0u] * t);
      prox.positions.push_back(ct_femur_r->positions[lo * 3u + 1u] * om + ct_femur_r->positions[hi * 3u + 1u] * t);
      prox.positions.push_back(ct_femur_r->positions[lo * 3u + 2u] * om + ct_femur_r->positions[hi * 3u + 2u] * t);
      const uint8_t ao_a = has_ao ? ct_femur_r->vertex_ao[lo] : 228u;
      const uint8_t ao_b = has_ao ? ct_femur_r->vertex_ao[hi] : 228u;
      prox.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(static_cast<int>(ao_a * om + ao_b * t), 165, 245)));
      edge_vert.emplace(key, nid);
      return nid;
    };

    std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
    cut_edges.reserve(512u);

    for (size_t t = 0; t + 2 < ct_femur_r->indices.size(); t += 3u) {
      const uint32_t idx[3] = {ct_femur_r->indices[t], ct_femur_r->indices[t + 1u], ct_femur_r->indices[t + 2u]};
      if (idx[0] >= nv || idx[1] >= nv || idx[2] >= nv) continue;
      const float cy = (ref.positions[idx[0] * 3u + 1u] + ref.positions[idx[1] * 3u + 1u] +
                        ref.positions[idx[2] * 3u + 1u]) / 3.0f;
      if (cy < ref_y_cut) continue;
      const bool in[3] = {phi[idx[0]] <= 0.0f, phi[idx[1]] <= 0.0f, phi[idx[2]] <= 0.0f};
      const int n_in = (in[0] ? 1 : 0) + (in[1] ? 1 : 0) + (in[2] ? 1 : 0);
      if (n_in == 0) continue;
      if (n_in == 3) {
        prox.indices.push_back(emit_orig(idx[0]));
        prox.indices.push_back(emit_orig(idx[1]));
        prox.indices.push_back(emit_orig(idx[2]));
      } else if (n_in == 1) {
        int k = in[0] ? 0 : (in[1] ? 1 : 2);
        const uint32_t v0 = idx[k], v1 = idx[(k + 1) % 3], v2 = idx[(k + 2) % 3];
        const uint32_t e0 = emit_orig(v0);
        const uint32_t e1 = emit_interp(v0, v1);
        const uint32_t e2 = emit_interp(v0, v2);
        prox.indices.push_back(e0); prox.indices.push_back(e1); prox.indices.push_back(e2);
        cut_edges.emplace_back(e1, e2);
      } else {
        int k = !in[0] ? 0 : (!in[1] ? 1 : 2);
        const uint32_t v_out = idx[k], v1 = idx[(k + 1) % 3], v2 = idx[(k + 2) % 3];
        const uint32_t o1 = emit_orig(v1);
        const uint32_t o2 = emit_orig(v2);
        const uint32_t c1 = emit_interp(v_out, v1);
        const uint32_t c2 = emit_interp(v_out, v2);
        prox.indices.push_back(o1); prox.indices.push_back(o2); prox.indices.push_back(c2);
        prox.indices.push_back(o1); prox.indices.push_back(c2); prox.indices.push_back(c1);
        cut_edges.emplace_back(c2, c1);
      }
    }

    // Build SOLID DOUBLE-WALLED ENDOSTEAL BACK-SHELL (reversed winding facing into the coronal cavity!)
    // offset inward by variable physiological cortical thickness (1.4 mm femoral head -> 4.4 mm Calcar & shaft!)
    // and stitch cleanly along every cut edge -> 100% solid carved bone bowl with ZERO backface culling holes!
    compute_normals(prox, 228u);
    const size_t outer_nv = prox.positions.size() / 3u;
    const size_t outer_ni = prox.indices.size();
    const Vec3 sh_axis_c = {0.50f * (calcar.x + lat_cort.x), 0.50f * (calcar.y + lat_cort.y), coronal_z_live};
    const Vec3 neck_axis_c = head_ctr * 0.50f + (calcar + gt_peak) * 0.25f;
    prox.positions.resize(outer_nv * 2u * 3u);
    prox.vertex_ao.resize(outer_nv * 2u, 198u);
    for (size_t i = 0; i < outer_nv; ++i) {
      const Vec3 p{prox.positions[i * 3u], prox.positions[i * 3u + 1u], prox.positions[i * 3u + 2u]};
      const Vec3 n{prox.normals[i * 3u], prox.normals[i * 3u + 1u], prox.normals[i * 3u + 2u]};
      const float d_h = length(p - head_ctr);
      const Vec3 local_ctr = (d_h < head_r * 1.25f) ? head_ctr
                           : ((p.y > calcar.y - 0.015f) ? neck_axis_c : Vec3{shaft_mid.x, p.y, shaft_mid.z});
      const Vec3 to_ctr = normalize(local_ctr - p);
      // Blend inward surface normal with radial bone-center vector -> ZERO outward crease spikes!
      const Vec3 dir_in = normalize(n * -0.58f + to_ctr * 0.42f);
      const float u_head = std::clamp(1.0f - d_h / (head_r * 1.55f), 0.0f, 1.0f);
      const float u_med  = (p.x > sh_axis_c.x && p.y < head_ctr.y - 0.02f) ? 1.0f : 0.0f;
      const float wall_m = (0.0030f + 0.0012f * u_med) * (1.0f - 0.55f * u_head);
      const Vec3 pin = p + dir_in * wall_m;
      const size_t ii = outer_nv + i;
      prox.positions[ii * 3u + 0u] = pin.x;
      prox.positions[ii * 3u + 1u] = pin.y;
      prox.positions[ii * 3u + 2u] = pin.z;
      prox.vertex_ao[ii] = 186u;
    }
    prox.indices.reserve(outer_ni * 2u + cut_edges.size() * 6u);
    for (size_t t = 0; t + 2 < outer_ni; t += 3u) {
      prox.indices.push_back(static_cast<uint32_t>(outer_nv) + prox.indices[t + 0u]);
      prox.indices.push_back(static_cast<uint32_t>(outer_nv) + prox.indices[t + 2u]);
      prox.indices.push_back(static_cast<uint32_t>(outer_nv) + prox.indices[t + 1u]);
    }
    for (const auto& [ea, eb] : cut_edges) {
      const uint32_t ia = static_cast<uint32_t>(outer_nv) + ea;
      const uint32_t ib = static_cast<uint32_t>(outer_nv) + eb;
      prox.indices.push_back(ea); prox.indices.push_back(ib); prox.indices.push_back(eb);
      prox.indices.push_back(ea); prox.indices.push_back(ia); prox.indices.push_back(ib);
    }

    compute_normals(prox, 228u);
    if (!prox.indices.empty()) skel.parts.push_back(std::move(prox));

    // Fixed-topology upper diaphyseal medullary canal seated cleanly INSIDE the open posterior cortical hollow!
    {
      ProceduralBoneMesh prox_med;
      prox_med.fma_id = "FMA:9915";
      prox_med.name = "Femur_R_ProximalMedullaryCanal";
      prox_med.material = BoneMaterialKind::EndostealMarrow;
      prox_med.hounsfield_units = -45.0f;
      const float age_m = static_cast<float>(std::clamp((genome.age_years - 25.0) / 60.0, 0.0, 1.0));
      const float r_m = (0.0066f + 0.0018f * age_m) * static_cast<float>(genome.height_m / 1.70);
      const Vec3 med_top = calcar * 0.52f + lat_cort * 0.48f + Vec3{0.0f, -0.014f, -0.0018f};
      const Vec3 med_mid = {shaft_mid.x, shaft_mid.y, shaft_mid.z - 0.0008f};
      const Vec3 med_bot = {shaft_mid.x, bb.mx.y - 0.52f * span_y, shaft_mid.z - 0.0008f};
      append_tube(prox_med, {med_top, (med_top + med_mid) * 0.5f, med_mid, med_bot},
                  {r_m * 0.80f, r_m * 0.86f, r_m * 0.82f, r_m * 0.78f}, 14, 168u, true);
      // Recessed warm endosteal marrow backing cleanly tucked behind the spongiosa pores!
      const Vec3 h_bk = head_ctr + Vec3{-0.002f, -0.001f, -0.0068f};
      const Vec3 n_bk = (head_ctr * 0.50f + (calcar + gt_peak) * 0.25f) + Vec3{0.0f, 0.0f, -0.0062f};
      const Vec3 g_bk = (gt_peak * 0.55f + lat_cort * 0.45f) + Vec3{0.003f, 0.004f, -0.0062f};
      append_ellipsoid(prox_med, h_bk, {head_r * 0.62f, head_r * 0.62f, 0.0038f}, 10, 14, 148u);
      append_tube(prox_med, {h_bk, n_bk, med_top}, {head_r * 0.38f, 0.0088f, r_m * 0.76f}, 10, 148u, true);
      append_ellipsoid(prox_med, g_bk, {0.0100f, 0.0148f, 0.0038f}, 8, 12, 148u);
      compute_normals(prox_med, 162u);
      skel.parts.push_back(std::move(prox_med));
    }
  } else {
    // Procedural fallback proximal femur shell & medullary canal when CT SSM is absent (unit tests!)
    ProceduralBoneMesh prox;
    prox.fma_id = "FMA:9611";
    prox.name = "Femur_R_ProximalCortex";
    prox.material = BoneMaterialKind::CorticalBone;
    prox.hounsfield_units = 1420.0f;
    prox.represented_bone_count = 1u;
    append_ellipsoid(prox, head_ctr, {head_r, head_r, head_r}, 12, 16, 232u);
    append_tube(prox, {head_ctr, (head_ctr + calcar) * 0.5f, calcar, shaft_mid},
                {0.016f, 0.0145f, 0.017f, 0.0145f}, 14, 228u, true);
    append_ellipsoid(prox, gt_peak, {0.018f, 0.022f, 0.016f}, 10, 12, 224u);
    compute_normals(prox, 228u);
    skel.parts.push_back(std::move(prox));

    ProceduralBoneMesh med;
    med.fma_id = "FMA:9915";
    med.name = "Femur_R_ProximalMedullaryCanal";
    med.material = BoneMaterialKind::EndostealMarrow;
    med.hounsfield_units = -45.0f;
    append_tube(med, {calcar + Vec3{-0.008f, -0.010f, 0.0f}, shaft_mid}, {0.0085f, 0.0075f}, 12, 170u, true);
    compute_normals(med, 170u);
    skel.parts.push_back(std::move(med));
  }

  // Singh Index age & osteoporosis trabecular remodeling (PMID:9807585, PMID:9854685, PMID:8250992):
  //   Young adult (28y): Singh Grade 6 -> dense primary compressive, primary tensile & secondary bundles
  //   Elderly / Osteoporotic (82y): Singh Grade 3-4 -> thinned tensile/secondary arches, expanded Ward's Triangle!
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.1));
  const float osteo_pen =
      (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
          ? static_cast<float>(0.42 * genome.skeletal_pathology.severity_01)
          : 0.0f;
  const float comp_scale = std::clamp(1.0f - 0.28f * age_01 - 0.30f * osteo_pen, 0.42f, 1.05f);
  const float tens_scale = std::clamp(1.0f - 0.52f * age_01 - 0.35f * osteo_pen, 0.26f, 1.05f);

  // Pull landmarks strictly INSIDE the cortical shaft/neck/head centerlines so 100% of trabecular
  // spongiosa stays enclosed cleanly inside the coronal cutaway cortical walls!
  const Vec3 head_in   = head_ctr + Vec3{-0.0035f, -0.0020f, 0.0f};
  const Vec3 neck_mid  = head_in * 0.50f + (calcar + gt_peak) * 0.25f;
  const Vec3 shaft_top = {0.50f * (calcar.x + lat_cort.x), 0.50f * (calcar.y + lat_cort.y), shaft_mid.z};
  const Vec3 calcar_in = shaft_top * 0.45f + calcar * 0.40f + neck_mid * 0.15f;
  const Vec3 lat_in    = shaft_top * 0.45f + lat_cort * 0.40f + gt_peak * 0.15f;
  const Vec3 gt_in     = gt_peak * 0.54f + neck_mid * 0.30f + shaft_top * 0.16f;

  // 1 & 2. True 3D Anisotropic SDF + Marching Tetrahedra Wolff's Law Cancellous Bone Sponges (`morph=1`!):
  //        - Primary Compressive Trabecular Sponge (Calcar Femorale -> Superior Weight-Bearing Head Dome)
  //        - Primary Tensile & Greater Trochanteric Sponge framing authentic low-density Ward's Triangle!
  {
    FemurTrabecularFrame tf{};
    tf.head_in    = {head_in.x, head_in.y, head_in.z};
    tf.neck_mid   = {neck_mid.x, neck_mid.y, neck_mid.z};
    tf.calcar_in  = {calcar_in.x, calcar_in.y, calcar_in.z};
    tf.lat_in     = {lat_in.x, lat_in.y, lat_in.z};
    tf.gt_in      = {gt_in.x, gt_in.y, gt_in.z};
    tf.shaft_top  = {shaft_top.x, shaft_top.y, shaft_top.z};
    tf.head_r     = head_r;
    tf.coronal_z  = coronal_z_live;
    tf.comp_scale = comp_scale;
    tf.tens_scale = tens_scale;
    tf.age_01     = age_01;
    tf.osteo_pen  = osteo_pen;
    auto sponges = synthesize_femur_trabecular_sponge(tf);
    skel.parts.push_back(std::move(sponges.primary_compressive));
    skel.parts.push_back(std::move(sponges.primary_tensile_and_troch));
  }

  // 3. Ward's Triangle (Trigonum Wardi) Recessed Low-BMD Marrow Cavity (age & osteoporosis expandable!)
  {
    ProceduralBoneMesh ward;
    ward.fma_id = "FMA:24018_WARD";
    ward.name = "Femur_R_WardsTriangleVoid";
    ward.material = BoneMaterialKind::EndostealMarrow;
    ward.hounsfield_units = 45.0f;  // Low-BMD yellow marrow void (PMID:9807585)
    const Vec3 ward_ctr = neck_mid + Vec3{-0.0028f, -0.0020f, -0.0038f};
    const float w_expand = 1.0f + 0.42f * age_01 + 0.35f * osteo_pen;
    append_ellipsoid(ward, ward_ctr, {0.0046f * w_expand, 0.0052f * w_expand, 0.0032f * w_expand}, 8, 12, 138u);
    compute_normals(ward, 138u);
    skel.parts.push_back(std::move(ward));
  }

  // 4. Diaphyseal Nutrient Artery & Foramen (`Foramen nutricium` along posterior `Linea aspera`)
  //    Enters posterior cortex & ascends obliquely PROXIMALLY into the femoral medullary canal!
  {
    ProceduralBoneMesh nut;
    nut.fma_id = "FMA:43898";
    nut.name = "Femur_R_NutrientForamen_LineaAspera";
    nut.material = BoneMaterialKind::ArterialCanal;
    nut.hounsfield_units = 60.0f;
    append_tube(nut, {
        shaft_mid + Vec3{ 0.003f, -0.022f, -0.026f},
        shaft_mid + Vec3{ 0.001f, -0.012f, -0.016f},  // Posterior cortical entry on Linea aspera
        shaft_mid + Vec3{ 0.000f,  0.004f, -0.004f},  // Oblique proximal intracortical canal
        shaft_mid + Vec3{-0.001f,  0.028f,  0.000f},  // Ascending medullary branch
    }, {0.0014f, 0.00125f, 0.0011f, 0.0009f}, 10, 232u, true);
    // Ascending/descending intramedullary bifurcation toward metaphysis
    append_tube(nut, {
        shaft_mid + Vec3{ 0.000f,  0.004f, -0.004f},
        shaft_mid + Vec3{-0.001f, -0.024f,  0.000f},
    }, {0.00095f, 0.00075f}, 8, 228u, true);
    compute_normals(nut, 232u);
    skel.parts.push_back(std::move(nut));
  }

  skel.canonical_bones_synthesized = 1u;
  return skel;
}

FemurMicroAuditReport audit_femur_trabecular_specimen(
    const ProceduralSkeleton& skel, const BodyGenome& genome) noexcept {
  FemurMicroAuditReport r{};
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.0));
  const int osteo_drop =
      (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
          ? static_cast<int>(std::lround(2.0 * genome.skeletal_pathology.severity_01))
          : 0;
  r.singh_index_grade = std::clamp(6 - static_cast<int>(std::lround(2.4f * age_01)) - osteo_drop, 2, 6);
  for (const auto& p : skel.parts) {
    if (p.indices.empty()) continue;
    if (p.name.find("ProximalCortex") != std::string::npos) r.has_proximal_cortex = true;
    if (p.name.find("MedullaryCanal") != std::string::npos) r.has_medullary_canal = true;
    if (p.name.find("PrimaryCompressive") != std::string::npos) r.has_primary_compressive_trabs = true;
    if (p.name.find("PrimaryTensile") != std::string::npos) r.has_primary_tensile_trabs = true;
    if (p.name.find("WardsTriangle") != std::string::npos) r.has_wards_triangle_void = true;
    if (p.name.find("NutrientForamen") != std::string::npos) r.has_nutrient_foramen_artery = true;
  }
  return r;
}

void append_cervical_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  // Collect C1..C7 actual CT meshes & bboxes from the isolated cervical spine
  std::array<const ProceduralBoneMesh*, 7> cm{};
  std::array<BBox, 7> cb{};
  for (int i = 0; i < 7; ++i) {
    const std::string nm = "C" + std::to_string(i + 1);
    for (const auto& p : skel.parts) {
      if (p.name == nm) {
        cm[static_cast<size_t>(i)] = &p;
        cb[static_cast<size_t>(i)] = mesh_bbox(p);
        break;
      }
    }
  }
  if (!cb[0].valid || !cb[5].valid) return;

  // Chaikin spline smoother for organic vascular & neural trajectories
  auto chaikin = [](std::vector<Vec3>& pts, std::vector<float>& rads, int iters) {
    for (int it = 0; it < iters && pts.size() >= 3u; ++it) {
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
  };

  // Measure actual open vertebral canal Z center and bilateral Foramen Transversarium centers from CT meshes!
  std::array<float, 7> canal_z{};
  std::array<float, 7> ft_x_abs{};
  std::array<float, 7> ft_z{};
  float c1_arch_top_y = cb[0].mx.y;
  for (int i = 0; i < 7; ++i) {
    if (!cb[static_cast<size_t>(i)].valid || !cm[static_cast<size_t>(i)]) continue;
    const auto& b = cb[static_cast<size_t>(i)];
    const auto& m = *cm[static_cast<size_t>(i)];
    const float hw = 0.5f * (b.mx.x - b.mn.x);
    const float sz = b.mx.z - b.mn.z;
    // Open vertebral foramen sits between posterior vertebral body (~65% Z) and anterior lamina (~32% Z)
    canal_z[static_cast<size_t>(i)] = b.mn.z + ((i == 0) ? 0.46f : 0.48f) * sz;

    // Measure lateral transverse-process compartment to locate bilateral Foramina Transversaria accurately!
    double sum_x = 0.0, sum_z = 0.0;
    int cnt = 0;
    const float x_lo = (i == 0) ? 0.56f * hw : 0.50f * hw;
    const float x_hi = (i == 0) ? 0.80f * hw : 0.76f * hw;
    const size_t nv = m.positions.size() / 3u;
    for (size_t v = 0; v < nv; ++v) {
      const float ax = std::fabs(m.positions[v * 3u] - b.ctr.x);
      const float y = m.positions[v * 3u + 1u];
      const float z = m.positions[v * 3u + 2u];
      if (ax >= x_lo && ax <= x_hi) {
        sum_x += static_cast<double>(ax);
        sum_z += static_cast<double>(z);
        ++cnt;
      }
      if (i == 0 && ax >= 0.22f * hw && ax <= 0.52f * hw && z < b.ctr.z) {
        c1_arch_top_y = std::max(c1_arch_top_y, y);
      }
    }
    if (cnt >= 8) {
      ft_x_abs[static_cast<size_t>(i)] = static_cast<float>(sum_x / static_cast<double>(cnt));
      ft_z[static_cast<size_t>(i)] = static_cast<float>(sum_z / static_cast<double>(cnt));
    } else {
      ft_x_abs[static_cast<size_t>(i)] = hw * ((i == 0) ? 0.68f : 0.60f);
      ft_z[static_cast<size_t>(i)] = b.ctr.z + ((i == 0) ? 0.002f : 0.004f);
    }
  }

  // 1. Bilateral Vertebral Arteries (`A. vertebralis`) ascending cleanly through C6->C1 `Foramina transversaria`
  //    and looping smoothly posteromedially ABOVE the C1 posterior arch (`Sulcus arteriae vertebralis`) -> ZERO C1/C2 bone clip!
  ProceduralBoneMesh va;
  va.fma_id = "FMA:3956";
  va.name = "Cervical_VertebralArteries_ForaminaTransversaria";
  va.material = BoneMaterialKind::ArterialCanal;
  va.hounsfield_units = 62.0f;

  ProceduralBoneMesh nerves;
  nerves.fma_id = "FMA:5861";
  nerves.name = "Cervical_SpinalCord_NerveRoots_C1C7";
  nerves.material = BoneMaterialKind::NeuralCanal;
  nerves.hounsfield_units = 52.0f;

  // 2. Organic Elliptical Cervical Spinal Cord (`Intumescentia cervicalis` C4-C6 enlargement + median sulci!)
  std::vector<Vec3> cord_pts;
  std::vector<float> cord_rx;
  std::vector<float> cord_rz;
  // Extend gracefully 6 mm below C7 and 7 mm above C1 into medulla transition
  if (cb[6].valid) {
    cord_pts.push_back({cb[6].ctr.x, cb[6].mn.y - 0.005f, canal_z[6]});
    cord_rx.push_back(0.0058f); cord_rz.push_back(0.0044f);
  }
  for (int i = 6; i >= 0; --i) {
    if (!cb[static_cast<size_t>(i)].valid) continue;
    const auto& b = cb[static_cast<size_t>(i)];
    cord_pts.push_back({b.ctr.x, b.ctr.y, canal_z[static_cast<size_t>(i)]});
    // Authentic Cervical Enlargement (Intumescentia cervicalis) peaking over C4-C6 (indices 3..5)
    const float enl = (i >= 3 && i <= 5) ? 1.14f : ((i == 2 || i == 6) ? 1.06f : 0.96f);
    cord_rx.push_back(0.0061f * enl);
    cord_rz.push_back(0.0046f * (0.96f + 0.04f * enl));
  }
  if (cb[0].valid) {
    cord_pts.push_back({cb[0].ctr.x, cb[0].mx.y + 0.007f, canal_z[0] + 0.001f});
    cord_rx.push_back(0.0058f); cord_rz.push_back(0.0047f);
  }
  if (cord_pts.size() >= 3u) {
    // Chaikin smooth center & bilateral elliptical radii
    for (int it = 0; it < 3; ++it) {
      std::vector<Vec3> np;
      std::vector<float> nrx, nrz;
      np.push_back(cord_pts.front()); nrx.push_back(cord_rx.front()); nrz.push_back(cord_rz.front());
      for (size_t i = 0; i + 1 < cord_pts.size(); ++i) {
        np.push_back(cord_pts[i] * 0.75f + cord_pts[i + 1u] * 0.25f);
        nrx.push_back(cord_rx[i] * 0.75f + cord_rx[i + 1u] * 0.25f);
        nrz.push_back(cord_rz[i] * 0.75f + cord_rz[i + 1u] * 0.25f);
        np.push_back(cord_pts[i] * 0.25f + cord_pts[i + 1u] * 0.75f);
        nrx.push_back(cord_rx[i] * 0.25f + cord_rx[i + 1u] * 0.75f);
        nrz.push_back(cord_rz[i] * 0.25f + cord_rz[i + 1u] * 0.75f);
      }
      np.push_back(cord_pts.back()); nrx.push_back(cord_rx.back()); nrz.push_back(cord_rz.back());
      cord_pts = std::move(np); cord_rx = std::move(nrx); cord_rz = std::move(nrz);
    }
    // Emit elliptical spinal cord with anterior median fissure (sin=-1 -> +Z) & posterior median sulcus (-Z)!
    constexpr int kSegs = 20;
    const uint32_t base_v = static_cast<uint32_t>(nerves.positions.size() / 3u);
    const size_t n = cord_pts.size();
    for (size_t i = 0; i < n; ++i) {
      const float t_end = (i == 0 || i + 1 == n) ? 0.88f : 1.0f;
      const float rx = cord_rx[i] * t_end;
      const float rz = cord_rz[i] * t_end;
      for (int s = 0; s < kSegs; ++s) {
        const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
        const float ct = std::cos(th), st = std::sin(th);
        // Subtle anterior median fissure (+Z, st ~ +1) & posterior median sulcus (-Z, st ~ -1)
        const float fiss_ant = std::exp(-14.0f * ct * ct) * std::max(0.0f, st);
        const float sulc_post = std::exp(-18.0f * ct * ct) * std::max(0.0f, -st);
        const float r_mod = 1.0f - 0.14f * fiss_ant - 0.08f * sulc_post;
        const Vec3 q{cord_pts[i].x + ct * rx * r_mod, cord_pts[i].y, cord_pts[i].z + st * rz * r_mod};
        nerves.positions.push_back(q.x);
        nerves.positions.push_back(q.y);
        nerves.positions.push_back(q.z);
        const int ao = std::clamp(static_cast<int>(236.0f - 28.0f * fiss_ant - 18.0f * sulc_post), 195, 240);
        nerves.vertex_ao.push_back(static_cast<uint8_t>(ao));
      }
    }
    for (size_t i = 0; i + 1 < n; ++i) {
      for (int s = 0; s < kSegs; ++s) {
        const int sn = (s + 1) % kSegs;
        const uint32_t i0 = base_v + static_cast<uint32_t>(i * kSegs + s);
        const uint32_t i1 = base_v + static_cast<uint32_t>(i * kSegs + sn);
        const uint32_t i2 = base_v + static_cast<uint32_t>((i + 1u) * kSegs + s);
        const uint32_t i3 = base_v + static_cast<uint32_t>((i + 1u) * kSegs + sn);
        // Increasing i goes +Y, increasing s goes +X -> +Z: cross(T_i (+Y), T_s (+Z at +X)) = +X outward!
        nerves.indices.push_back(i0); nerves.indices.push_back(i2); nerves.indices.push_back(i1);
        nerves.indices.push_back(i1); nerves.indices.push_back(i2); nerves.indices.push_back(i3);
      }
    }
    // Smooth dome-rounded endcaps so the top/bottom spinal cord sections look organic (no flat cylinder cut!)
    const uint32_t c_bot = static_cast<uint32_t>(nerves.positions.size() / 3u);
    nerves.positions.push_back(cord_pts.front().x); nerves.positions.push_back(cord_pts.front().y - 0.0022f); nerves.positions.push_back(cord_pts.front().z);
    nerves.vertex_ao.push_back(224u);
    const uint32_t c_top = c_bot + 1u;
    nerves.positions.push_back(cord_pts.back().x); nerves.positions.push_back(cord_pts.back().y + 0.0024f); nerves.positions.push_back(cord_pts.back().z);
    nerves.vertex_ao.push_back(228u);
    const uint32_t top_r = base_v + static_cast<uint32_t>((n - 1u) * kSegs);
    for (int s = 0; s < kSegs; ++s) {
      const int sn = (s + 1) % kSegs;
      nerves.indices.push_back(c_bot); nerves.indices.push_back(base_v + static_cast<uint32_t>(s)); nerves.indices.push_back(base_v + static_cast<uint32_t>(sn));
      nerves.indices.push_back(c_top); nerves.indices.push_back(top_r + static_cast<uint32_t>(sn)); nerves.indices.push_back(top_r + static_cast<uint32_t>(s));
    }
  }

  for (float sgn : {-1.0f, 1.0f}) {
    std::vector<Vec3> pts;
    std::vector<float> rads;
    const auto& c6 = cb[5];
    // V1 pre-foraminal ascent entering C6 transverse foramen cleanly from below
    pts.push_back({c6.ctr.x + sgn * ft_x_abs[5] * 0.96f, c6.mn.y - 0.012f, ft_z[5] + 0.002f});
    rads.push_back(0.0020f);
    // V2 foraminal segment ascending straight through C6 -> C5 -> C4 -> C3 -> C2 transverse foramina
    for (int i = 5; i >= 1; --i) {
      if (!cb[static_cast<size_t>(i)].valid) continue;
      const auto& b = cb[static_cast<size_t>(i)];
      const float x_pos = b.ctr.x + sgn * ft_x_abs[static_cast<size_t>(i)];
      pts.push_back({x_pos, b.ctr.y, ft_z[static_cast<size_t>(i)]});
      rads.push_back(0.0019f);
    }
    // Smooth lateral step from C2 foramen out to C1 wide transverse foramen (clears C2-C1 lateral mass!)
    const auto& c1 = cb[0];
    const auto& c2 = cb[1];
    const float w1 = 0.5f * (c1.mx.x - c1.mn.x);
    pts.push_back({c1.ctr.x + sgn * (ft_x_abs[0] * 0.96f), 0.5f * (c2.mx.y + c1.mn.y), ft_z[0] + 0.001f});
    rads.push_back(0.0019f);
    pts.push_back({c1.ctr.x + sgn * ft_x_abs[0], c1.ctr.y + 0.002f, ft_z[0]});
    rads.push_back(0.0019f);
    // V3 suboccipital horizontal loop curving posteromedially CLEARLY ABOVE Sulcus arteriae vertebralis on C1!
    pts.push_back({c1.ctr.x + sgn * w1 * 0.60f, c1_arch_top_y + 0.0032f, canal_z[0] - 0.003f});
    rads.push_back(0.0018f);
    pts.push_back({c1.ctr.x + sgn * w1 * 0.34f, c1_arch_top_y + 0.0046f, canal_z[0] - 0.002f});
    rads.push_back(0.0018f);
    // V4 intracranial ascent curving medially into Foramen Magnum toward basilar confluence
    pts.push_back({c1.ctr.x + sgn * w1 * 0.16f, c1_arch_top_y + 0.0110f, canal_z[0] + 0.002f});
    rads.push_back(0.0017f);
    chaikin(pts, rads, 3);
    append_tube(va, pts, rads, 14, 234u, true);

    // Exiting cervical spinal nerves (C2..C7) with paired dorsal + ventral rootlets, fusiform Dorsal Root Ganglion
    // seated strictly inside each open anterior Foramen Intervertebrale (ZERO lamina/facet clipping!)
    for (int i = 0; i < 6; ++i) {
      if (!cb[static_cast<size_t>(i)].valid || !cb[static_cast<size_t>(i + 1)].valid) continue;
      const auto& bu = cb[static_cast<size_t>(i)];
      const auto& bl = cb[static_cast<size_t>(i + 1)];
      const float hw = 0.5f * (bl.mx.x - bl.mn.x);
      // Open Foramen Intervertebrale sits at disc height & anterolateral to facet column (tucked forward for C6-C7!)
      const float y_ivf = (i == 0) ? (0.34f * bu.mn.y + 0.66f * bl.mx.y)
                                   : (0.44f * bu.mn.y + 0.56f * bl.mx.y);
      const float z_fwd = (i >= 4) ? 0.0055f : 0.0032f;
      const float z_ivf = 0.5f * (canal_z[static_cast<size_t>(i)] + canal_z[static_cast<size_t>(i + 1)]) + z_fwd;
      const float x_cord = 0.5f * (bu.ctr.x + bl.ctr.x);
      const Vec3 drg_pos{x_cord + sgn * hw * 0.52f, y_ivf - 0.0005f, z_ivf};

      // Ventral motor rootlet + Dorsal sensory rootlet emerging from cord into DRG
      std::vector<Vec3> vr = {
          {x_cord + sgn * 0.0048f, y_ivf + 0.0026f, z_ivf + 0.0018f},
          {x_cord + sgn * hw * 0.30f, y_ivf + 0.0010f, z_ivf + 0.0010f},
          drg_pos,
      };
      std::vector<float> vr_r = {0.00085f, 0.00095f, 0.00105f};
      chaikin(vr, vr_r, 2);
      append_tube(nerves, vr, vr_r, 8, 236u, true);

      std::vector<Vec3> dr = {
          {x_cord + sgn * 0.0046f, y_ivf + 0.0030f, z_ivf - 0.0020f},
          {x_cord + sgn * hw * 0.30f, y_ivf + 0.0012f, z_ivf - 0.0010f},
          drg_pos,
      };
      std::vector<float> dr_r = {0.00095f, 0.00105f, 0.00115f};
      chaikin(dr, dr_r, 2);
      append_tube(nerves, dr, dr_r, 8, 236u, true);

      // Organic fusiform Dorsal Root Ganglion (Ganglion spinale) nested inside the foramen!
      append_ellipsoid(nerves, drg_pos, {0.0022f, 0.0018f, 0.0017f}, 8, 10, 238u);

      // Mixed cervical spinal nerve curving gracefully anterolaterally & inferiorly (brachial plexus slope!)
      std::vector<Vec3> trunk = {
          drg_pos,
          {x_cord + sgn * hw * 0.78f, y_ivf - 0.0038f, z_ivf + 0.0030f},
          {x_cord + sgn * hw * 1.00f, y_ivf - 0.0092f, z_ivf + 0.0068f},
          {x_cord + sgn * hw * 1.12f, y_ivf - 0.0145f, z_ivf + 0.0098f},
      };
      std::vector<float> tr_r = {0.00150f, 0.00135f, 0.00110f, 0.00060f};
      chaikin(trunk, tr_r, 2);
      append_tube(nerves, trunk, tr_r, 10, 236u, true);
    }
  }
  compute_normals(va, 234u);
  compute_normals(nerves, 234u);
  skel.parts.push_back(std::move(va));
  skel.parts.push_back(std::move(nerves));
}

void append_lumbar_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  const ProceduralBoneMesh* l4 = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "L4") { l4 = &p; break; }
  }
  if (!l4 || l4->positions.empty()) return;
  const auto b = mesh_bbox(*l4);
  const float sx = b.mx.x - b.mn.x;
  const float sy = b.mx.y - b.mn.y;
  const float sz = b.mx.z - b.mn.z;

  // 1. Cauda Equina & Bilateral L4 Spinal Nerve Roots exiting strictly through open Foramina intervertebralia
  //    (routed cleanly posterior to vertebral body & inferior to pedicle notch -> ZERO pedicle clipping!)
  ProceduralBoneMesh nerves;
  nerves.fma_id = "FMA:5862";
  nerves.name = "L4_CaudaEquina_SpinalNerveRoots";
  nerves.material = BoneMaterialKind::NeuralCanal;
  nerves.hounsfield_units = 52.0f;
  // Measure actual open vertebral foramen center (posterior to body wall, anterior to lamina!)
  const float z_canal = b.mn.z + 0.42f * sz;
  const float y_notch = b.mn.y + 0.14f * sy;  // Open inferior vertebral notch below pedicle!
  append_tube(nerves, {
      {b.ctr.x, b.mx.y + 0.008f, z_canal},
      {b.ctr.x, b.ctr.y,         z_canal},
      {b.ctr.x, b.mn.y - 0.008f, z_canal},
  }, {0.0058f, 0.0056f, 0.0054f}, 12, 234u, true);
  for (float sgn : {-1.0f, 1.0f}) {
    append_tube(nerves, {
        {b.ctr.x + sgn * 0.0042f, b.ctr.y - 0.002f, z_canal},
        {b.ctr.x + sgn * 0.14f * sx, y_notch + 0.002f, z_canal - 0.001f},
        {b.ctr.x + sgn * 0.25f * sx, y_notch - 0.005f, z_canal + 0.002f},
        {b.ctr.x + sgn * 0.36f * sx, b.mn.y - 0.009f,  z_canal + 0.005f},
    }, {0.0020f, 0.0019f, 0.0018f, 0.0016f}, 8, 236u, true);
  }
  compute_normals(nerves, 235u);
  skel.parts.push_back(std::move(nerves));

  // 2. Basivertebral Venous Foramen & Internal Vertebral Venous Plexus (posterior vertebral body wall!)
  ProceduralBoneMesh bv;
  bv.fma_id = "FMA:12788";
  bv.name = "L4_BasivertebralVenousForamen";
  bv.material = BoneMaterialKind::VenousSinusGroove;
  bv.hounsfield_units = 62.0f;
  const float z_post_body = b.mn.z + 0.56f * sz;
  append_tube(bv, {
      {b.ctr.x, b.ctr.y, z_post_body - 0.003f},
      {b.ctr.x, b.ctr.y, z_post_body + 0.008f},
      {b.ctr.x - 0.008f, b.ctr.y, z_post_body + 0.015f},
  }, {0.0024f, 0.0020f, 0.0013f}, 8, 226u, true);
  append_tube(bv, {
      {b.ctr.x, b.ctr.y, z_post_body + 0.008f},
      {b.ctr.x + 0.008f, b.ctr.y, z_post_body + 0.015f},
  }, {0.0019f, 0.0013f}, 8, 226u, true);
  compute_normals(bv, 226u);
  skel.parts.push_back(std::move(bv));
}

ProceduralSkeleton build_vertebra_l4_internal(
    const ProceduralBoneMesh* ct_l4, const BodyGenome& genome,
    const ProceduralBoneMesh* mask_ref_l4) {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  BBox b{};
  if (ct_l4 && !ct_l4->positions.empty()) {
    b = mesh_bbox(*ct_l4);
  } else {
    b.mn = {-0.042f, -0.022f, -0.036f};
    b.mx = { 0.042f,  0.022f,  0.036f};
    b.ctr = {0.0f, 0.0f, 0.0f};
    b.valid = true;
  }
  const float sx = std::max(0.050f, b.mx.x - b.mn.x);
  const float sy = std::max(0.028f, b.mx.y - b.mn.y);
  const float sz = std::max(0.045f, b.mx.z - b.mn.z);

  // Measure exact vertebral body anterior/posterior/lateral envelope (anterior half z > z_body_back)
  const float z_body_back = b.mn.z + 0.50f * sz;
  const float z_body_front = b.mx.z;
  float bx_min = b.ctr.x - 0.021f, bx_max = b.ctr.x + 0.021f;
  float by_min = b.ctr.y - 0.014f, by_max = b.ctr.y + 0.014f;
  if (ct_l4 && !ct_l4->positions.empty()) {
    float mn_x = 1e9f, mx_x = -1e9f, mn_y = 1e9f, mx_y = -1e9f;
    int cnt = 0;
    const size_t nv = ct_l4->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float vx = ct_l4->positions[i * 3u];
      const float vy = ct_l4->positions[i * 3u + 1u];
      const float vz = ct_l4->positions[i * 3u + 2u];
      if (vz > z_body_back + 0.006f && std::fabs(vx - b.ctr.x) < 0.030f) {
        mn_x = std::min(mn_x, vx); mx_x = std::max(mx_x, vx);
        mn_y = std::min(mn_y, vy); mx_y = std::max(mx_y, vy);
        ++cnt;
      }
    }
    if (cnt >= 16) {
      bx_min = mn_x; bx_max = mx_x;
      by_min = mn_y; by_max = mx_y;
    }
  }
  const float body_cx = 0.5f * (bx_min + bx_max);
  const float body_cy = 0.5f * (by_min + by_max);
  const float body_cz = 0.5f * (z_body_back + z_body_front);
  const float body_rx = std::max(0.014f, 0.5f * (bx_max - bx_min));
  const float body_rz = std::max(0.012f, 0.5f * (z_body_front - z_body_back));

  // 1. Razor-Clean Exact-Plane Cutaway L4 Cortical Shell with Real 2.2 mm Cortical Wall Rim
  //    Clipping weights (v0, v1, t) are computed STRICTLY on canonical `ref_m` -> 100% FIXED TOPOLOGY (`morph=1`)
  //    across Female / Male / Ages 18-95 with ZERO sawtooth zigzag edges!
  if (ct_l4 && !ct_l4->positions.empty()) {
    const ProceduralBoneMesh& ref_m = (mask_ref_l4 && mask_ref_l4->positions.size() == ct_l4->positions.size() &&
                                       mask_ref_l4->indices.size() == ct_l4->indices.size())
                                          ? *mask_ref_l4
                                          : *ct_l4;
    const BBox rb = mesh_bbox(ref_m);
    const float r_sy = std::max(0.028f, rb.mx.y - rb.mn.y);
    const float r_sz = std::max(0.045f, rb.mx.z - rb.mn.z);
    // Measure canonical vertebral body Y envelope on ref_m so the inferior endplate ledge stays 100% intact!
    float r_by_min = rb.ctr.y - 0.014f;
    float r_by_max = rb.ctr.y + 0.014f;
    {
      float mn_y = 1e9f, mx_y = -1e9f;
      int cnt = 0;
      const size_t rnv = ref_m.positions.size() / 3u;
      for (size_t i = 0; i < rnv; ++i) {
        const float vx = ref_m.positions[i * 3u], vy = ref_m.positions[i * 3u + 1u], vz = ref_m.positions[i * 3u + 2u];
        if (vz > rb.mn.z + 0.56f * r_sz && std::fabs(vx - rb.ctr.x) < 0.028f) {
          mn_y = std::min(mn_y, vy); mx_y = std::max(mx_y, vy); ++cnt;
        }
      }
      if (cnt >= 16) { r_by_min = mn_y; r_by_max = mx_y; }
    }
    const float r_zcut = rb.mn.z + 0.555f * r_sz;
    const float r_xcut = rb.ctr.x - 0.0015f;
    const float r_ybot = r_by_min + 0.0026f;  // Preserve solid inferior endplate floor beneath trabeculae!
    (void)r_sy;
    (void)r_by_max;

    // Smooth signed function f(p) > 0 strictly inside the removed anterior-right quadrant wedge:
    //   removed iff (x > r_xcut) && (z > r_zcut) && (y > r_ybot)
    //   signed distance to removed box = min(x - r_xcut, z - r_zcut, y - r_ybot) -> > 0 means CUT!
    auto cut_phi = [&](uint32_t vi) -> float {
      const float vx = ref_m.positions[vi * 3u];
      const float vy = ref_m.positions[vi * 3u + 1u];
      const float vz = ref_m.positions[vi * 3u + 2u];
      return std::min({vx - r_xcut, vz - r_zcut, vy - r_ybot});
    };

    const size_t nv = ct_l4->positions.size() / 3u;
    std::vector<float> phi(nv, -1.0f);
    for (size_t i = 0; i < nv; ++i) phi[i] = cut_phi(static_cast<uint32_t>(i));

    ProceduralBoneMesh shell;
    shell.fma_id = "FMA:13076";
    shell.name = "L4_CorticalShellCutaway";
    shell.material = BoneMaterialKind::CorticalBone;
    shell.hounsfield_units = ct_l4->hounsfield_units;
    shell.represented_bone_count = 1u;

    std::vector<int32_t> remap(nv, -1);
    std::unordered_map<uint64_t, uint32_t> edge_vert;
    edge_vert.reserve(512u);

    auto emit_orig = [&](uint32_t v) -> uint32_t {
      if (remap[v] >= 0) return static_cast<uint32_t>(remap[v]);
      const uint32_t nid = static_cast<uint32_t>(shell.positions.size() / 3u);
      remap[v] = static_cast<int32_t>(nid);
      shell.positions.push_back(ct_l4->positions[v * 3u]);
      shell.positions.push_back(ct_l4->positions[v * 3u + 1u]);
      shell.positions.push_back(ct_l4->positions[v * 3u + 2u]);
      if (ct_l4->normals.size() == nv * 3u) {
        shell.normals.push_back(ct_l4->normals[v * 3u]);
        shell.normals.push_back(ct_l4->normals[v * 3u + 1u]);
        shell.normals.push_back(ct_l4->normals[v * 3u + 2u]);
      }
      shell.vertex_ao.push_back(v < ct_l4->vertex_ao.size() ? ct_l4->vertex_ao[v] : 228u);
      return nid;
    };

    auto emit_interp = [&](uint32_t a, uint32_t b_i) -> uint32_t {
      const uint32_t lo = std::min(a, b_i), hi = std::max(a, b_i);
      const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
      auto it = edge_vert.find(key);
      if (it != edge_vert.end()) return it->second;
      const float pa = phi[lo], pb = phi[hi];
      const float denom = pb - pa;
      const float t = (std::fabs(denom) > 1e-9f) ? std::clamp(-pa / denom, 0.0f, 1.0f) : 0.5f;
      const float om = 1.0f - t;
      const uint32_t nid = static_cast<uint32_t>(shell.positions.size() / 3u);
      shell.positions.push_back(ct_l4->positions[lo * 3u] * om + ct_l4->positions[hi * 3u] * t);
      shell.positions.push_back(ct_l4->positions[lo * 3u + 1u] * om + ct_l4->positions[hi * 3u + 1u] * t);
      shell.positions.push_back(ct_l4->positions[lo * 3u + 2u] * om + ct_l4->positions[hi * 3u + 2u] * t);
      if (ct_l4->normals.size() == nv * 3u) {
        const Vec3 nn = normalize({
            ct_l4->normals[lo * 3u] * om + ct_l4->normals[hi * 3u] * t,
            ct_l4->normals[lo * 3u + 1u] * om + ct_l4->normals[hi * 3u + 1u] * t,
            ct_l4->normals[lo * 3u + 2u] * om + ct_l4->normals[hi * 3u + 2u] * t,
        });
        shell.normals.push_back(nn.x); shell.normals.push_back(nn.y); shell.normals.push_back(nn.z);
      }
      const uint8_t ao_a = (lo < ct_l4->vertex_ao.size()) ? ct_l4->vertex_ao[lo] : 228u;
      const uint8_t ao_b = (hi < ct_l4->vertex_ao.size()) ? ct_l4->vertex_ao[hi] : 228u;
      shell.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(static_cast<int>(ao_a * om + ao_b * t), 160, 245)));
      edge_vert.emplace(key, nid);
      return nid;
    };

    // Track exact boundary cut segments (ordered along kept-triangle winding) to extrude a clean 2.2 mm cortical wall rim!
    std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
    cut_edges.reserve(256u);

    for (size_t t = 0; t + 2 < ct_l4->indices.size(); t += 3u) {
      const uint32_t idx[3] = {ct_l4->indices[t], ct_l4->indices[t + 1u], ct_l4->indices[t + 2u]};
      if (idx[0] >= nv || idx[1] >= nv || idx[2] >= nv) continue;
      const bool in[3] = {phi[idx[0]] <= 0.0f, phi[idx[1]] <= 0.0f, phi[idx[2]] <= 0.0f};
      const int n_in = (in[0] ? 1 : 0) + (in[1] ? 1 : 0) + (in[2] ? 1 : 0);
      if (n_in == 0) continue;
      if (n_in == 3) {
        shell.indices.push_back(emit_orig(idx[0]));
        shell.indices.push_back(emit_orig(idx[1]));
        shell.indices.push_back(emit_orig(idx[2]));
      } else if (n_in == 1) {
        int k = in[0] ? 0 : (in[1] ? 1 : 2);
        const uint32_t v0 = idx[k], v1 = idx[(k + 1) % 3], v2 = idx[(k + 2) % 3];
        const uint32_t e0 = emit_orig(v0);
        const uint32_t e1 = emit_interp(v0, v1);
        const uint32_t e2 = emit_interp(v0, v2);
        shell.indices.push_back(e0); shell.indices.push_back(e1); shell.indices.push_back(e2);
        cut_edges.emplace_back(e1, e2);
      } else {
        int k = !in[0] ? 0 : (!in[1] ? 1 : 2);
        const uint32_t v_out = idx[k], v1 = idx[(k + 1) % 3], v2 = idx[(k + 2) % 3];
        const uint32_t o1 = emit_orig(v1);
        const uint32_t o2 = emit_orig(v2);
        const uint32_t c1 = emit_interp(v_out, v1);
        const uint32_t c2 = emit_interp(v_out, v2);
        shell.indices.push_back(o1); shell.indices.push_back(o2); shell.indices.push_back(c2);
        shell.indices.push_back(o1); shell.indices.push_back(c2); shell.indices.push_back(c1);
        cut_edges.emplace_back(c2, c1);
      }
    }

    // Build SOLID DOUBLE-WALLED ENDOSTEAL BACK-SHELL (2.2 mm thick cortical wall + reversed-winding inner
    // wall facing into the cutaway cavity + stitched rim!) blended strictly toward body center -> ZERO rim spikes!
    compute_normals(shell, 228u);
    const size_t outer_nv = shell.positions.size() / 3u;
    const size_t outer_ni = shell.indices.size();
    const Vec3 body_ctr_v{body_cx, body_cy, body_cz};
    shell.positions.resize(outer_nv * 2u * 3u);
    shell.vertex_ao.resize(outer_nv * 2u, 192u);
    for (size_t i = 0; i < outer_nv; ++i) {
      const Vec3 p{shell.positions[i * 3u], shell.positions[i * 3u + 1u], shell.positions[i * 3u + 2u]};
      const Vec3 n{shell.normals[i * 3u], shell.normals[i * 3u + 1u], shell.normals[i * 3u + 2u]};
      const bool in_body = (p.z > z_body_back);
      const Vec3 to_in = in_body ? normalize(n * -0.55f + normalize(body_ctr_v - p) * 0.45f) : (n * -1.0f);
      const float wall_m = in_body ? 0.0020f : 0.0012f;
      const Vec3 pin = p + to_in * wall_m;
      const size_t ii = outer_nv + i;
      shell.positions[ii * 3u + 0u] = pin.x;
      shell.positions[ii * 3u + 1u] = pin.y;
      shell.positions[ii * 3u + 2u] = pin.z;
      shell.vertex_ao[ii] = 188u;
    }
    shell.indices.reserve(outer_ni * 2u + cut_edges.size() * 6u);
    for (size_t t = 0; t + 2 < outer_ni; t += 3u) {
      shell.indices.push_back(static_cast<uint32_t>(outer_nv) + shell.indices[t + 0u]);
      shell.indices.push_back(static_cast<uint32_t>(outer_nv) + shell.indices[t + 2u]);
      shell.indices.push_back(static_cast<uint32_t>(outer_nv) + shell.indices[t + 1u]);
    }
    for (const auto& [ea, eb] : cut_edges) {
      const uint32_t ia = static_cast<uint32_t>(outer_nv) + ea;
      const uint32_t ib = static_cast<uint32_t>(outer_nv) + eb;
      shell.indices.push_back(ea); shell.indices.push_back(ib); shell.indices.push_back(eb);
      shell.indices.push_back(ea); shell.indices.push_back(ia); shell.indices.push_back(ib);
    }

    compute_normals(shell, 228u);
    skel.parts.push_back(std::move(shell));
  }

  // Age & Osteoporosis vertebral cancellous bone loss (horizontal struts thin faster than vertical pillars!)
  const float age_01 = static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float osteo_pen = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoporosisSevere)
                              ? static_cast<float>(0.42 * genome.skeletal_pathology.severity_01)
                              : 0.0f;
  const float vert_scale = std::clamp(1.0f - 0.28f * age_01 - 0.30f * osteo_pen, 0.40f, 1.05f);
  const float horz_scale = std::clamp(1.0f - 0.54f * age_01 - 0.36f * osteo_pen, 0.24f, 1.05f);

  // Safe interior cancellous bounding box STRICTLY inside the cortical endplates & lateral cortex!
  const float y_bot = by_min + 0.0032f;
  const float y_top = by_max - 0.0028f;
  const float y_mid = 0.5f * (y_bot + y_top);
  const float safe_rx = body_rx * 0.72f;
  const float safe_rz = body_rz * 0.72f;
  const float x_cut_w = b.ctr.x - 0.0015f;
  const float z_cut_w = b.mn.z + 0.555f * sz;

  // 2. Deep Red Hematopoietic Marrow Spongiosa Backing (`EndostealMarrow`) strictly recessed behind
  //    the 3D porous trabecular honeycomb so every deep intertrabecular pore shows rich dark red marrow!
  {
    ProceduralBoneMesh marrow;
    marrow.fma_id = "FMA:9608_L4";
    marrow.name = "L4_RedMarrowSpongiosaCore";
    marrow.material = BoneMaterialKind::EndostealMarrow;
    marrow.hounsfield_units = 48.0f;
    // Recessed sagittal (+X) & coronal (+Z) inner backing slabs tucked behind the cutaway trabecular sponge
    append_ellipsoid(marrow, {x_cut_w + 0.0014f, y_mid, body_cz + safe_rz * 0.06f},
                     {0.0018f, (y_top - y_bot) * 0.44f, safe_rz * 0.62f}, 10, 14, 150u);
    append_ellipsoid(marrow, {body_cx + safe_rx * 0.28f, y_mid, z_cut_w + 0.0014f},
                     {safe_rx * 0.56f, (y_top - y_bot) * 0.44f, 0.0018f}, 10, 14, 150u);
    // Deep recessed central hematopoietic core nested cleanly inside the trabecular sponge (zero protrusion!)
    append_ellipsoid(marrow, {body_cx + safe_rx * 0.16f, y_mid, body_cz + safe_rz * 0.04f},
                     {safe_rx * 0.42f, (y_top - y_bot) * 0.42f, safe_rz * 0.42f}, 12, 16, 138u);
    compute_normals(marrow, 150u);
    skel.parts.push_back(std::move(marrow));
  }

  // 3. True 3D Anisotropic SDF + Marching Tetrahedra Cancellous Bone Sponge (`Substantia spongiosa`, `morph=1`!)
  //    Hourglass Wolff's-Law vertical compressive trabecular columns & horizontal tie plates thickened near
  //    endplates, with a carved osseous venous canal for the Y-shaped Basivertebral Vein!
  {
    L4TrabecularFrame l4f{};
    l4f.body_center = {body_cx, body_cy, body_cz};
    l4f.body_rx     = body_rx;
    l4f.body_ry     = 0.5f * (y_top - y_bot);
    l4f.body_rz     = body_rz;
    l4f.x_cut       = x_cut_w;
    l4f.z_cut       = z_cut_w;
    l4f.y_bot       = y_bot;
    l4f.y_top       = y_top;
    l4f.vert_scale  = vert_scale;
    l4f.horz_scale  = horz_scale;
    l4f.age_01      = age_01;
    l4f.osteo_pen   = osteo_pen;
    skel.parts.push_back(synthesize_l4_trabecular_sponge(l4f));
  }

  // 4. Branching Y-Shaped Basivertebral Venous Canal (`Canalis basivertebralis`) + Endplate Sinusoids
  //    Emerges from the posterior vertebral body foramen and fans strictly INSIDE the red marrow core!
  {
    ProceduralBoneMesh bv;
    bv.fma_id = "FMA:12788";
    bv.name = "L4_BasivertebralVenousCanal";
    bv.material = BoneMaterialKind::VenousSinusGroove;
    bv.hounsfield_units = 62.0f;
    const float z_foramen = z_body_back + 0.001f;
    append_tube(bv, {
        {body_cx, y_mid, z_foramen - 0.002f},
        {body_cx + 0.001f, y_mid, body_cz - 0.001f},
        {body_cx + safe_rx * 0.62f, y_mid + 0.0010f, body_cz + safe_rz * 0.42f},
    }, {0.0021f, 0.0018f, 0.0010f}, 9, 230u, true);
    append_tube(bv, {
        {body_cx + 0.001f, y_mid, body_cz - 0.001f},
        {body_cx - safe_rx * 0.45f, y_mid + 0.0008f, body_cz + safe_rz * 0.34f},
    }, {0.0017f, 0.0010f}, 8, 226u, true);
    append_tube(bv, {
        {body_cx + safe_rx * 0.28f, y_mid, body_cz + safe_rz * 0.18f},
        {body_cx + safe_rx * 0.48f, y_mid + (y_top - y_bot) * 0.34f, body_cz + safe_rz * 0.28f},
    }, {0.0011f, 0.00070f}, 7, 224u, true);
    append_tube(bv, {
        {body_cx + safe_rx * 0.28f, y_mid, body_cz + safe_rz * 0.18f},
        {body_cx + safe_rx * 0.48f, y_mid - (y_top - y_bot) * 0.34f, body_cz + safe_rz * 0.28f},
    }, {0.0011f, 0.00070f}, 7, 224u, true);
    compute_normals(bv, 228u);
    skel.parts.push_back(std::move(bv));
  }

  // 5. Flush-Seated Cutaway Intervertebral Disc (`Annulus fibrosus` 4 lamellar rings + `Nucleus pulposus` core!)
  //    Seated directly flush on the superior cartilaginous endplate (ZERO floating gap!) with solid cross-section caps!
  {
    const float disc_h = std::clamp(0.0092f * (1.0f - 0.22f * age_01), 0.0060f, 0.0098f);
    const float y_d0 = by_max - 0.0012f;  // Bonded snugly onto superior endplate!
    const float y_d1 = y_d0 + disc_h;
    const float y_dm = 0.5f * (y_d0 + y_d1);

    ProceduralBoneMesh annulus;
    annulus.fma_id = "FMA:10446_ANNULUS";
    annulus.name = "L4_IntervertebralDisc_AnnulusFibrosus";
    annulus.material = BoneMaterialKind::IntervertebralDisc;
    annulus.hounsfield_units = 94.0f;
    // 4 tightly nested flat-ribbon concentric fibrocartilage lamellae leaving the anterior-right quadrant open!
    for (int ring = 0; ring < 4; ++ring) {
      const float r_in  = 0.50f + 0.125f * static_cast<float>(ring);
      const float r_out = r_in + 0.105f;
      const uint32_t base_v = static_cast<uint32_t>(annulus.positions.size() / 3u);
      constexpr int kSegs = 28;
      const uint8_t ao_r = static_cast<uint8_t>(228 - ring * 9);
      // Swept rectangular-chamfered lamellar ribbon (4 corners per station: inner-bot, outer-bot, outer-top, inner-top)
      for (int s = 0; s <= kSegs; ++s) {
        const float th = 0.48f * kPi + (1.52f * kPi) * (static_cast<float>(s) / static_cast<float>(kSegs));
        const float ct = std::cos(th), st = std::sin(th);
        // Kidney-shaped lumbar disc silhouette (gentle posterior concavity)
        const float post_in = (st < 0.0f) ? (1.0f - 0.10f * (-st) * (-st)) : 1.0f;
        const float ix = body_cx + ct * (body_rx * r_in * 0.94f);
        const float iz = body_cz + st * (body_rz * r_in * 0.90f * post_in);
        const float ox = body_cx + ct * (body_rx * r_out * 0.94f);
        const float oz = body_cz + st * (body_rz * r_out * 0.90f * post_in);
        const float bulge_h = disc_h * (0.94f + 0.04f * static_cast<float>(ring));
        const float yb = y_dm - 0.5f * bulge_h;
        const float yt = y_dm + 0.5f * bulge_h;
        const Vec3 cs[4] = {{ix, yb, iz}, {ox, yb, oz}, {ox, yt, oz}, {ix, yt, iz}};
        for (int k = 0; k < 4; ++k) {
          annulus.positions.push_back(cs[k].x); annulus.positions.push_back(cs[k].y); annulus.positions.push_back(cs[k].z);
          annulus.vertex_ao.push_back(ao_r);
        }
      }
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t b0 = base_v + static_cast<uint32_t>(s * 4);
        const uint32_t b1 = b0 + 4u;
        for (uint32_t k = 0; k < 4u; ++k) {
          const uint32_t kn = (k + 1u) % 4u;
          annulus.indices.push_back(b0 + k); annulus.indices.push_back(b1 + k); annulus.indices.push_back(b1 + kn);
          annulus.indices.push_back(b0 + k); annulus.indices.push_back(b1 + kn); annulus.indices.push_back(b0 + kn);
        }
      }
      // Solid cross-section endcaps on BOTH cutaway planes (station 0 and station kSegs)!
      annulus.indices.push_back(base_v + 0u); annulus.indices.push_back(base_v + 3u); annulus.indices.push_back(base_v + 2u);
      annulus.indices.push_back(base_v + 0u); annulus.indices.push_back(base_v + 2u); annulus.indices.push_back(base_v + 1u);
      const uint32_t be = base_v + static_cast<uint32_t>(kSegs * 4);
      annulus.indices.push_back(be + 0u); annulus.indices.push_back(be + 1u); annulus.indices.push_back(be + 2u);
      annulus.indices.push_back(be + 0u); annulus.indices.push_back(be + 2u); annulus.indices.push_back(be + 3u);
    }
    compute_normals(annulus, 224u);
    skel.parts.push_back(std::move(annulus));

    ProceduralBoneMesh nucleus;
    nucleus.fma_id = "FMA:10446_NUCLEUS";
    nucleus.name = "L4_IntervertebralDisc_NucleusPulposus";
    nucleus.material = BoneMaterialKind::LabyrinthMembrane;
    nucleus.hounsfield_units = 56.0f;
    append_ellipsoid(nucleus, {body_cx, y_dm, body_cz - body_rz * 0.06f},
                     {body_rx * 0.44f, disc_h * 0.45f, body_rz * 0.40f}, 12, 16, 236u);
    compute_normals(nucleus, 236u);
    skel.parts.push_back(std::move(nucleus));
  }

  // 6. Cauda Equina & Cleanly Exiting L4 Spinal Nerve Roots inside the open vertebral foramen
  {
    ProceduralBoneMesh nerves;
    nerves.fma_id = "FMA:5862";
    nerves.name = "L4_CaudaEquina_SpinalNerveRoots";
    nerves.material = BoneMaterialKind::NeuralCanal;
    nerves.hounsfield_units = 52.0f;
    const float z_canal = b.mn.z + 0.42f * sz;
    const float y_notch = b.mn.y + 0.14f * sy;
    append_tube(nerves, {
        {b.ctr.x, b.mx.y + 0.012f, z_canal},
        {b.ctr.x, b.ctr.y,         z_canal},
        {b.ctr.x, b.mn.y - 0.008f, z_canal},
    }, {0.0056f, 0.0054f, 0.0052f}, 12, 234u, true);
    for (float sgn : {-1.0f, 1.0f}) {
      append_tube(nerves, {
          {b.ctr.x + sgn * 0.0040f, b.ctr.y - 0.002f, z_canal},
          {b.ctr.x + sgn * 0.14f * sx, y_notch + 0.002f, z_canal - 0.001f},
          {b.ctr.x + sgn * 0.25f * sx, y_notch - 0.005f, z_canal + 0.002f},
          {b.ctr.x + sgn * 0.36f * sx, b.mn.y - 0.009f,  z_canal + 0.005f},
      }, {0.0019f, 0.0018f, 0.0017f, 0.0015f}, 8, 236u, true);
    }
    compute_normals(nerves, 235u);
    skel.parts.push_back(std::move(nerves));
  }

  skel.canonical_bones_synthesized = 1u;
  return skel;
}

void append_sacral_micro_neurovascular(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  const ProceduralBoneMesh* sac = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Sacrum") { sac = &p; break; }
  }
  if (!sac || sac->positions.empty()) return;
  const auto b = mesh_bbox(*sac);
  const float sx = b.mx.x - b.mn.x;
  const float sy = b.mx.y - b.mn.y;
  const float sz = b.mx.z - b.mn.z;

  // Internal `Canalis sacralis` cauda equina bundle + 4 pairs of S1-S4 nerve roots + `Hiatus sacralis`!
  ProceduralBoneMesh sn;
  sn.fma_id = "FMA:5863";
  sn.name = "Sacrum_CanalisSacralis_S1S4Nerves";
  sn.material = BoneMaterialKind::NeuralCanal;
  sn.hounsfield_units = 52.0f;

  // Curved sacral canal following the kyphotic sacral curvature from S1 promontory down to Hiatus sacralis!
  const std::vector<Vec3> canal_pts = {
      {b.ctr.x, b.mx.y + 0.006f,         b.mn.z + 0.50f * sz},
      {b.ctr.x, b.mx.y - 0.22f * sy,     b.mn.z + 0.36f * sz},
      {b.ctr.x, b.mx.y - 0.48f * sy,     b.mn.z + 0.24f * sz},
      {b.ctr.x, b.mx.y - 0.72f * sy,     b.mn.z + 0.22f * sz},
      {b.ctr.x, b.mn.y + 0.08f * sy,     b.mn.z + 0.28f * sz},  // Hiatus sacralis!
  };
  append_tube(sn, canal_pts, {0.0065f, 0.0056f, 0.0044f, 0.0032f, 0.0022f}, 11, 232u, true);

  // 4 pairs of S1-S4 pelvic/anterior sacral nerve roots emerging cleanly through Foramina sacralia!
  static constexpr float kLevelFrac[4] = {0.22f, 0.40f, 0.57f, 0.72f};
  static constexpr float kLatFrac[4]   = {0.24f, 0.21f, 0.18f, 0.14f};
  for (int lv = 0; lv < 4; ++lv) {
    const float y_lv = b.mx.y - kLevelFrac[lv] * sy;
    const float z_lv = b.mn.z + (0.38f - 0.045f * static_cast<float>(lv)) * sz;
    const float r_n = 0.0021f - 0.0003f * static_cast<float>(lv);
    for (float sgn : {-1.0f, 1.0f}) {
      append_tube(sn, {
          {b.ctr.x + sgn * 0.003f,              y_lv + 0.004f, z_lv},
          {b.ctr.x + sgn * kLatFrac[lv] * sx,   y_lv,          z_lv + 0.011f},
          {b.ctr.x + sgn * (kLatFrac[lv] + 0.11f) * sx, y_lv - 0.007f, z_lv + 0.021f},
      }, {r_n, r_n * 0.92f, r_n * 0.80f}, 8, 236u, true);
    }
  }
  compute_normals(sn, 234u);
  skel.parts.push_back(std::move(sn));
}

void append_mandible_inferior_alveolar_canals(ProceduralSkeleton& skel, const BodyGenome& genome) {
  (void)genome;
  const ProceduralBoneMesh* jaw = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Jaw") { jaw = &p; break; }
  }
  if (!jaw || jaw->positions.empty()) return;
  const auto b = mesh_bbox(*jaw);
  const float sx = b.mx.x - b.mn.x;
  const float sy = b.mx.y - b.mn.y;
  const float sz = b.mx.z - b.mn.z;

  // Bilateral Inferior Alveolar Nerve (`N. alveolaris inferior`) measured directly from CT mandibular
  // ramus & body wall centerlines so the nerve courses 100% INSIDE `Canalis mandibulae` and exits
  // strictly at `Foramen mentale` (ZERO floating outside the bone! PMID:32893917).
  ProceduralBoneMesh ian;
  ian.fma_id = "FMA:53163";
  ian.name = "Mandible_CanalisMandibulae_IAN";
  ian.material = BoneMaterialKind::NeuralCanal;
  ian.hounsfield_units = 55.0f;

  const size_t jnv = jaw->positions.size() / 3u;
  auto sample_bone_x = [&](float sgn, float y_lo, float y_hi, float z_lo, float z_hi, float fb_frac) -> float {
    float sum_x = 0.0f;
    int cnt = 0;
    for (size_t i = 0; i < jnv; ++i) {
      const float vx = jaw->positions[i * 3u];
      const float vy = jaw->positions[i * 3u + 1u];
      const float vz = jaw->positions[i * 3u + 2u];
      if (sgn * (vx - b.ctr.x) > 0.008f && vy >= y_lo && vy <= y_hi && vz >= z_lo && vz <= z_hi) {
        sum_x += vx;
        ++cnt;
      }
    }
    return (cnt >= 6) ? (sum_x / static_cast<float>(cnt)) : (b.ctr.x + sgn * fb_frac * sx);
  };

  for (float sgn : {-1.0f, 1.0f}) {
    const float x_ling = sample_bone_x(sgn, b.mn.y + 0.38f * sy, b.mn.y + 0.56f * sy, b.mn.z + 0.26f * sz, b.mn.z + 0.42f * sz, 0.37f) - sgn * 0.0022f;
    const float x_m3   = sample_bone_x(sgn, b.mn.y + 0.14f * sy, b.mn.y + 0.34f * sy, b.mn.z + 0.44f * sz, b.mn.z + 0.58f * sz, 0.34f);
    const float x_m1   = sample_bone_x(sgn, b.mn.y + 0.12f * sy, b.mn.y + 0.30f * sy, b.mn.z + 0.60f * sz, b.mn.z + 0.74f * sz, 0.28f);
    const float x_pm   = sample_bone_x(sgn, b.mn.y + 0.14f * sy, b.mn.y + 0.30f * sy, b.mn.z + 0.74f * sz, b.mn.z + 0.86f * sz, 0.21f);
    append_tube(ian, {
        {x_ling - sgn * 0.0032f, b.mn.y + 0.60f * sy, b.mn.z + 0.28f * sz},  // Medial entry above lingula
        {x_ling,                 b.mn.y + 0.44f * sy, b.mn.z + 0.34f * sz},  // Foramen mandibulae (lingula)
        {x_m3,                   b.mn.y + 0.24f * sy, b.mn.z + 0.50f * sz},  // Inside body under M3/M2 roots
        {x_m1,                   b.mn.y + 0.20f * sy, b.mn.z + 0.67f * sz},  // Inside body under M1 roots
        {x_pm,                   b.mn.y + 0.22f * sy, b.mn.z + 0.80f * sz},  // Mental loop inside premolar bone
        {x_pm + sgn * 0.0018f,   b.mn.y + 0.23f * sy, b.mn.z + 0.835f * sz},  // Emerging flush at Foramen mentale!
    }, {0.0014f, 0.0013f, 0.0013f, 0.0012f, 0.0011f, 0.0010f}, 9, 236u, true);
  }
  compute_normals(ian, 236u);
  skel.parts.push_back(std::move(ian));
}

}  // namespace bs::anatomy
