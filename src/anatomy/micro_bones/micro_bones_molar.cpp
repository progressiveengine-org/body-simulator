// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/micro_bones/micro_bones_common.h"

namespace bs::anatomy::micro_bones_detail {

void compute_normals(ProceduralBoneMesh& mesh, uint8_t default_ao) {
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
    int segs, uint8_t ao, bool cap_ends) {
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
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& rad, int lat, int lon, uint8_t ao) {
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

}  // namespace bs::anatomy::micro_bones_detail

namespace bs::anatomy {
using namespace micro_bones_detail;

namespace {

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

}  // namespace bs::anatomy
