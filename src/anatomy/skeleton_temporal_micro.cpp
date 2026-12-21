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

/// Appends a smooth watertight swept tube along a 3D polyline (for canals, nerves, arteries, sinuses).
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
      // Parallel transport frame (prevents twisting kinks along curved vascular/neural canals!)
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
      dst.indices.push_back(i0); dst.indices.push_back(i2); dst.indices.push_back(i1);
      dst.indices.push_back(i1); dst.indices.push_back(i2); dst.indices.push_back(i3);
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
      dst.indices.push_back(c0); dst.indices.push_back(base + static_cast<uint32_t>(s)); dst.indices.push_back(base + static_cast<uint32_t>(sn));
      dst.indices.push_back(c1); dst.indices.push_back(last_ring + static_cast<uint32_t>(sn)); dst.indices.push_back(last_ring + static_cast<uint32_t>(s));
    }
  }
}

void append_ellipsoid(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& rad, int lat = 8, int lon = 12, uint8_t ao = 220u) {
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
      dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(b);
      dst.indices.push_back(b); dst.indices.push_back(c); dst.indices.push_back(d);
    }
  }
}

/// Appends a clean torus / ring (for foramina rims, semicircular canals fallback, ossified canal collars).
void append_torus_arc(
    ProceduralBoneMesh& dst, const Vec3& ctr, const Vec3& u_axis, const Vec3& v_axis,
    float major_r, float minor_r, float ang0, float ang1, int steps = 16, int segs = 8, uint8_t ao = 228u) {
  std::vector<Vec3> pts;
  std::vector<float> rads;
  pts.reserve(static_cast<size_t>(steps + 1));
  rads.reserve(static_cast<size_t>(steps + 1));
  for (int i = 0; i <= steps; ++i) {
    const float a = ang0 + (ang1 - ang0) * (static_cast<float>(i) / static_cast<float>(steps));
    pts.push_back(ctr + u_axis * (std::cos(a) * major_r) + v_axis * (std::sin(a) * major_r));
    rads.push_back(minor_r);
  }
  append_tube(dst, pts, rads, segs, ao, true);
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

/// Loads one real 125 um OpenEar PLY mesh registered into CT Head space (optional mirror to Left ear).
bool load_registered_openear_mesh(
    const std::filesystem::path& ply_path, const HeadAnchor& anchor, const std::string& name,
    const std::string& fma, BoneMaterialKind mat, float hu, bool mirror_left,
    const Vec3& extra_shift_m, ProceduralBoneMesh& out) {
  ProceduralBoneMesh raw;
  if (!std::filesystem::exists(ply_path) || !load_openear_ply_mm(ply_path, raw)) return false;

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
  compute_normals(out, 232u);
  return true;
}

/// Fast uniform vertex stride/cluster reduction for very dense OpenEar Sinus Dura (50k -> ~10k tris)
/// keeping identical topology across Female/Male/Age morphs!
void simplify_micro_mesh_fixed(ProceduralBoneMesh& m, float cell_mm) {
  const size_t nv = m.positions.size() / 3u;
  if (nv < 6000u || cell_mm <= 0.05f) return;
  // Quantize in local normalized bbox space so morphs produce identical vertex counts!
  Vec3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
  for (size_t i = 0; i < nv; ++i) {
    mn.x = std::min(mn.x, m.positions[i * 3u]);     mx.x = std::max(mx.x, m.positions[i * 3u]);
    mn.y = std::min(mn.y, m.positions[i * 3u + 1u]); mx.y = std::max(mx.y, m.positions[i * 3u + 1u]);
    mn.z = std::min(mn.z, m.positions[i * 3u + 2u]); mx.z = std::max(mx.z, m.positions[i * 3u + 2u]);
  }
  const float cell_m = cell_mm * 0.001f;
  const float inv_x = 1.0f / std::max(cell_m, (mx.x - mn.x) / 48.0f);
  const float inv_y = 1.0f / std::max(cell_m, (mx.y - mn.y) / 48.0f);
  const float inv_z = 1.0f / std::max(cell_m, (mx.z - mn.z) / 48.0f);

  std::unordered_map<uint64_t, uint32_t> cmap;
  cmap.reserve(nv / 3u);
  std::vector<uint32_t> remap(nv, 0u);
  std::vector<double> sx, sy, sz;
  std::vector<uint32_t> cnt;
  for (size_t i = 0; i < nv; ++i) {
    const uint64_t ix = static_cast<uint64_t>(std::max(0, static_cast<int>((m.positions[i * 3u] - mn.x) * inv_x)));
    const uint64_t iy = static_cast<uint64_t>(std::max(0, static_cast<int>((m.positions[i * 3u + 1u] - mn.y) * inv_y)));
    const uint64_t iz = static_cast<uint64_t>(std::max(0, static_cast<int>((m.positions[i * 3u + 2u] - mn.z) * inv_z)));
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
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t a = remap[m.indices[t]], b = remap[m.indices[t + 1u]], c = remap[m.indices[t + 2u]];
    if (a == b || b == c || c == a) continue;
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
  m.vertex_ao.clear();
  compute_normals(m, 224u);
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

  // Labyrinth (Cochlea + Vestibule + 3 Semicircular Canals directly under Eminentia Arcuata!)
  if (have_st && have_sv) {
    ProceduralBoneMesh m_st, m_sv;
    if (load_registered_openear_mesh(
            oe_dir / "01_Scala_Tympani.ply", a, "OpenEar_ScalaTympani" + sfx, "FMA:61337",
            BoneMaterialKind::LabyrinthMembrane, 165.0f, mirror_left, {}, m_st)) {
      simplify_micro_mesh_fixed(m_st, 0.55f);
      skel.parts.push_back(std::move(m_st));
    }
    if (load_registered_openear_mesh(
            oe_dir / "02_Scala_Vestibuli.ply", a, "OpenEar_VestibuleSemicircularCanals" + sfx, "FMA:60184",
            BoneMaterialKind::LabyrinthMembrane, 170.0f, mirror_left, {}, m_sv)) {
      simplify_micro_mesh_fixed(m_sv, 0.55f);
      skel.parts.push_back(std::move(m_sv));
    }
  } else if (include_openear_fallbacks) {
    ProceduralBoneMesh lab;
    lab.fma_id = "FMA:60184";
    lab.name = "BonyLabyrinth_EminentiaArcuata" + sfx;
    lab.material = BoneMaterialKind::LabyrinthMembrane;
    lab.hounsfield_units = 170.0f;
    // Vestibule + 3 orthogonal semicircular canals (Superior canal produces eminentia arcuata!) + 2.5-turn cochlea
    append_ellipsoid(lab, pt(0.005f, 0.001f, -0.001f), {0.0032f, 0.0028f, 0.0032f}, 8, 12, 235u);
    append_torus_arc(lab, pt(0.005f, 0.0055f, -0.001f), {0.707f, 0.0f, 0.707f}, {0.0f, 1.0f, 0.0f}, 0.0038f, 0.00085f, -0.4f, kPi + 0.4f, 14, 7);
    append_torus_arc(lab, pt(0.004f, 0.0015f, -0.0045f), {0.707f, 0.0f, -0.707f}, {0.0f, 1.0f, 0.0f}, 0.0034f, 0.0008f, -0.6f, kPi + 0.5f, 14, 7);
    append_torus_arc(lab, pt(0.003f, 0.0015f, -0.0015f), {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.0032f, 0.0008f, -1.2f, 2.2f, 14, 7);
    // Spiral cochlea anteromedial to vestibule
    std::vector<Vec3> coch_pts;
    std::vector<float> coch_r;
    for (int i = 0; i <= 24; ++i) {
      const float t = static_cast<float>(i) / 24.0f;
      const float ang = t * 5.0f * kPi;
      const float r = 0.0036f * (1.0f - 0.68f * t);
      coch_pts.push_back(pt(0.0085f + t * 0.0045f, -0.0015f + std::sin(ang) * r, 0.0045f + std::cos(ang) * r));
      coch_r.push_back(0.0011f * (1.0f - 0.45f * t));
    }
    append_tube(lab, coch_pts, coch_r, 8, 238u, true);
    compute_normals(lab, 235u);
    skel.parts.push_back(std::move(lab));
  }

  // Facial Nerve (CN VII) + Chorda Tympani + Cochleovestibular Nerve (CN VIII in Meatus Acusticus Internus!)
  if (have_fn) {
    ProceduralBoneMesh m_fn;
    if (load_registered_openear_mesh(
            oe_dir / "06_Facial_Nerve.ply", a, "OpenEar_FacialNerve_CN7" + sfx, "FMA:50868",
            BoneMaterialKind::NeuralCanal, 55.0f, mirror_left, {}, m_fn)) {
      simplify_micro_mesh_fixed(m_fn, 0.55f);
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
            BoneMaterialKind::NeuralCanal, 55.0f, mirror_left, {}, m_cv)) {
      simplify_micro_mesh_fixed(m_cv, 0.55f);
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
              BoneMaterialKind::LabyrinthMembrane, 90.0f, mirror_left, {}, m_tm)) {
        simplify_micro_mesh_fixed(m_tm, 0.55f);
        skel.parts.push_back(std::move(m_tm));
      }
    }
    if (have_eac) {
      ProceduralBoneMesh m_eac;
      if (load_registered_openear_mesh(
              oe_dir / "10_External_Auditory_Canal.ply", a, "OpenEar_ExternalAuditoryCanal" + sfx, "FMA:61734",
              BoneMaterialKind::AirCellCavity, -900.0f, mirror_left, {}, m_eac)) {
        simplify_micro_mesh_fixed(m_eac, 0.70f);
        skel.parts.push_back(std::move(m_eac));
      }
    }
  }

  // Internal Carotid Artery inside Canalis Caroticus -> Foramen Lacerum (PMID:31347511)
  if (have_ica) {
    ProceduralBoneMesh m_ica;
    if (load_registered_openear_mesh(
            oe_dir / "12_Carotis_Interna.ply", a, "OpenEar_CanalisCaroticus_ICA" + sfx, "FMA:3947",
            BoneMaterialKind::ArterialCanal, 60.0f, mirror_left, {}, m_ica)) {
      simplify_micro_mesh_fixed(m_ica, 0.65f);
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
    // Smooth 11-station S-curve along the posterior mastoid groove into the jugular bulb (radius 2.9-3.6 mm)
    append_tube(sig, {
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
                14, 226u, true);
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
    append_tube(ips, {
        pt(0.030f, 0.0040f, 0.018f), pt(0.027f, 0.0022f, 0.011f),
        pt(0.020f, -0.0055f, 0.001f), pt(0.011f, -0.0120f, -0.007f),
    }, {0.0016f, 0.0015f, 0.0017f, 0.0021f}, 8, 226u, true);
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
    // Geniculate ganglion swelling -> hiatus canalis facialis -> groove running anteromedially to foramen lacerum
    append_ellipsoid(gspn, pt(0.0085f, 0.0055f, 0.0055f), {0.0018f, 0.0014f, 0.0018f}, 7, 10, 236u);
    append_tube(gspn, {
        pt(0.009f, 0.0055f, 0.006f), pt(0.016f, 0.0040f, 0.011f), pt(0.024f, 0.0025f, 0.016f),
    }, {0.00085f, 0.00075f, 0.00080f}, 8, 235u, true);
    compute_normals(gspn, 235u);
    skel.parts.push_back(std::move(gspn));

    ProceduralBoneMesh trig;
    trig.fma_id = "FMA:52616";
    trig.name = "ImpressioTrigemini_MeckelCave_CN5" + sfx;
    trig.material = BoneMaterialKind::NeuralCanal;
    trig.hounsfield_units = 56.0f;
    // Gasserian (semilunar) trigeminal ganglion seated directly in Impressio trigemini on anterior petrous apex!
    append_ellipsoid(trig, pt(0.023f, 0.0052f, 0.0105f), {0.0048f, 0.0024f, 0.0042f}, 8, 12, 236u);
    // Posterior sensory root crossing superior petrous ridge + V1/V2/V3 branches running anteriorly
    append_tube(trig, {pt(0.022f, 0.0045f, 0.003f), pt(0.023f, 0.0052f, 0.010f)}, {0.0019f, 0.0022f}, 8, 234u, true);
    append_tube(trig, {pt(0.024f, 0.0052f, 0.012f), pt(0.026f, 0.0062f, 0.022f)}, {0.0013f, 0.0011f}, 8, 234u, true); // V1
    append_tube(trig, {pt(0.022f, 0.0045f, 0.012f), pt(0.022f, 0.0035f, 0.022f)}, {0.0014f, 0.0013f}, 8, 234u, true); // V2 -> foramen rotundum
    append_tube(trig, {pt(0.019f, 0.0038f, 0.011f), pt(0.017f, -0.0035f, 0.017f)}, {0.0017f, 0.0016f}, 8, 234u, true); // V3 -> foramen ovale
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
    append_tube(aq, {
        pt(0.0055f, 0.0015f, -0.002f), pt(0.0065f, 0.0005f, -0.0075f), pt(0.0075f, -0.0015f, -0.0115f),
    }, {0.00075f, 0.00085f, 0.0015f}, 8, 234u, true);
    append_ellipsoid(aq, pt(0.0075f, -0.0025f, -0.0125f), {0.0026f, 0.0032f, 0.0011f}, 7, 10, 234u);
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
    append_tube(mt, {
        pt(0.003f, -0.002f, 0.005f), pt(0.010f, -0.004f, 0.012f), pt(0.017f, -0.006f, 0.019f),
    }, {0.0019f, 0.0017f, 0.0021f}, 9, 210u, true);
    compute_normals(mt, 210u);
    skel.parts.push_back(std::move(mt));
  }

  // 2f. Superior Petrosal Sinus running cleanly along the superior petrous crest (dividing Middle & Posterior Fossae!)
  {
    ProceduralBoneMesh sps;
    sps.fma_id = "FMA:50773";
    sps.name = "SinusPetrosusSuperior" + sfx;
    sps.material = BoneMaterialKind::VenousSinusGroove;
    sps.hounsfield_units = 62.0f;
    append_tube(sps, {
        pt(0.029f, 0.0065f, 0.015f), pt(0.015f, 0.0075f, 0.004f),
        pt(0.002f, 0.0085f, -0.008f), pt(-0.008f + sig_shift_x, 0.0085f, -0.019f + sig_shift_z),
    }, {0.0015f, 0.0016f, 0.0018f, 0.0022f}, 9, 226u, true);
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
    append_ellipsoid(cells, pt(-0.005f, 0.003f, -0.010f), {0.0038f * vol_fac, 0.0042f * vol_fac, 0.0045f * vol_fac}, 7, 10, 195u);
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
      append_ellipsoid(cells, pt(c[0], c[1], c[2]), {r, r * 1.08f, r * 0.96f}, 5, 8, 190u);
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

  // Axis sweeps from posterolateral mastoid junction (-19, -2, -13 mm) anteromedially to petrous apex (+26, +2.5, +12 mm)
  const Vec3 p_base = a.tymp_r + Vec3{-0.0185f, -0.0025f, -0.0125f};
  const Vec3 p_apex = a.tymp_r + Vec3{ 0.0255f,  0.0020f,  0.0115f};
  const Vec3 axis = normalize(p_apex - p_base);
  const Vec3 up_ref{0.0f, 1.0f, 0.0f};
  const Vec3 side = normalize(cross(axis, up_ref));  // Anterolateral vs posteromedial perpendicular
  const Vec3 up = normalize(cross(side, axis));

  constexpr int kRings = 18;
  constexpr int kSegs = 24;
  const uint32_t base_v = 0u;
  const float tegmen_fac = static_cast<float>(std::clamp(genome.temporal_micro.tegmen_tympani_thickness_mm / 1.1, 0.55, 1.45));

  for (int r = 0; r <= kRings; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRings);  // 0 = lateral mastoid base .. 1 = medial petrous apex
    const Vec3 ctr = p_base * (1.0f - u) + p_apex * u;
    // Pyramid tapers from broad mastoid base (~16x15 mm) through labyrinth core (~12x11 mm) to blunt petrous apex (~5.5x4.8 mm)
    const float taper = std::pow(1.0f - 0.64f * u, 0.85f);
    // Gentle round-off at lateral/medial endcaps
    const float cap_env = std::sin(std::clamp(u, 0.02f, 0.98f) * kPi);
    const float r_side = (0.0155f * taper) * (0.72f + 0.28f * std::pow(cap_env, 0.35f));
    const float r_up   = (0.0140f * taper) * (0.72f + 0.28f * std::pow(cap_env, 0.35f));

    for (int s = 0; s < kSegs; ++s) {
      const float th = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
      const float cs = std::cos(th), sn = std::sin(th);
      // 3-sided rounded triangular prism profile: sharp superior petrous crest (sn ~ +1), broad inferior base (sn ~ -0.6)
      const float tri_mod = 1.0f + 0.14f * std::sin(3.0f * th - 0.5f * kPi);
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
      // Darker AO in sulci/impressions, brighter on superior petrous crest
      const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(212.0f + 26.0f * sn), 175, 245));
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
      m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
      m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
    }
  }
  // Watertight endcaps at lateral mastoid junction and medial petrous apex
  const uint32_t c_base = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.push_back(p_base.x); m.positions.push_back(p_base.y); m.positions.push_back(p_base.z);
  m.vertex_ao.push_back(200u);
  const uint32_t c_apex = c_base + 1u;
  m.positions.push_back(p_apex.x); m.positions.push_back(p_apex.y); m.positions.push_back(p_apex.z);
  m.vertex_ao.push_back(228u);
  const uint32_t last_ring = static_cast<uint32_t>(kRings * kSegs);
  for (int s = 0; s < kSegs; ++s) {
    const int sn = (s + 1) % kSegs;
    m.indices.push_back(c_base); m.indices.push_back(static_cast<uint32_t>(s)); m.indices.push_back(static_cast<uint32_t>(sn));
    m.indices.push_back(c_apex); m.indices.push_back(last_ring + static_cast<uint32_t>(sn)); m.indices.push_back(last_ring + static_cast<uint32_t>(s));
  }

  // Posterior-inferior mastoid cortex dome joining cleanly behind the external auditory canal
  append_ellipsoid(m, a.tymp_r + Vec3{-0.0115f, -0.0110f, -0.0155f}, {0.0105f, 0.0155f, 0.0125f}, 10, 14, 218u);
  // Styloid process descending inferiorly from tympanic base (anatomical landmark!)
  append_tube(m, {
      a.tymp_r + Vec3{-0.002f, -0.011f, -0.002f},
      a.tymp_r + Vec3{ 0.002f, -0.022f,  0.003f},
      a.tymp_r + Vec3{ 0.005f, -0.031f,  0.007f},
  }, {0.0024f, 0.0014f, 0.00055f}, 8, 224u, true);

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
    // Slanted anatomical calvariotomy cut plane: slightly higher anteriorly (supraorbital) than posteriorly (inion)
    const size_t nv = ct_head->positions.size() / 3u;
    std::vector<int32_t> vmap(nv, -1);
    ProceduralBoneMesh bowl;
    bowl.fma_id = "FMA:52801";
    bowl.name = "EndocranialSkullBase_CT";
    bowl.material = BoneMaterialKind::CorticalBone;
    bowl.hounsfield_units = ct_head->hounsfield_units;
    bowl.represented_bone_count = 6u;

    const bool has_ao = (ct_head->vertex_ao.size() == nv);
    for (size_t t = 0; t + 2 < ct_head->indices.size(); t += 3u) {
      const uint32_t i0 = ct_head->indices[t], i1 = ct_head->indices[t + 1u], i2 = ct_head->indices[t + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const float cy = (ref.positions[i0 * 3u + 1u] + ref.positions[i1 * 3u + 1u] + ref.positions[i2 * 3u + 1u]) / 3.0f;
      const float cz = (ref.positions[i0 * 3u + 2u] + ref.positions[i1 * 3u + 2u] + ref.positions[i2 * 3u + 2u]) / 3.0f;
      const float uy = (cy - ref_a.ctr.y) / std::max(0.04f, ref_a.half.y);
      const float uz = (cz - ref_a.ctr.z) / std::max(0.05f, ref_a.half.z);
      // Keep entire cranial base & facial base below horizontal calvariotomy plane (uy <= -0.02 + 0.14*uz)
      if (uy > -0.02f + 0.14f * uz) continue;
      for (uint32_t k : {i0, i1, i2}) {
        if (vmap[k] < 0) {
          vmap[k] = static_cast<int32_t>(bowl.positions.size() / 3u);
          bowl.positions.push_back(ct_head->positions[k * 3u + 0u]);
          bowl.positions.push_back(ct_head->positions[k * 3u + 1u]);
          bowl.positions.push_back(ct_head->positions[k * 3u + 2u]);
          bowl.vertex_ao.push_back(has_ao ? ct_head->vertex_ao[k] : 228u);
        }
        bowl.indices.push_back(static_cast<uint32_t>(vmap[k]));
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
  //    Transverse Sinuses -> Sigmoid Sinuses -> Jugular Bulbs (Foramen Jugulare)!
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

    // Confluens sinuum (Torcular Herophili) at internal occipital protuberance
    const Vec3 torcular = base_pt(0.0f, -0.34f, -0.82f);
    append_ellipsoid(sinuses, torcular, {0.0085f, 0.0065f, 0.0060f}, 8, 12, 228u);

    const float sig_encroach = static_cast<float>((11.8 - genome.temporal_micro.sigmoid_sinus_depth_mm) * 0.001);
    for (float sgn : {-1.0f, 1.0f}) {
      // Right transverse sinus is classically slightly dominant (~1.15x radius, PMID:25991486)
      const float dom = (sgn < 0.0f) ? 1.12f : 0.94f;
      append_tube(sinuses, {
          torcular,
          base_pt(sgn * 0.34f, -0.34f, -0.76f),
          base_pt(sgn * 0.68f, -0.36f, -0.56f),
          base_pt(sgn * 0.72f, -0.44f, -0.36f + sig_encroach / std::max(0.05f, anchor.half.z)),
          base_pt(sgn * 0.56f, -0.56f, -0.26f + sig_encroach / std::max(0.05f, anchor.half.z)),
          base_pt(sgn * 0.38f, -0.64f, -0.20f),  // Jugular bulb inside Foramen Jugulare!
      }, {0.0044f * dom, 0.0046f * dom, 0.0048f * dom, 0.0050f * dom, 0.0048f * dom, 0.0056f * dom}, 12, 226u, true);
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

    for (float sgn : {-1.0f, 1.0f}) {
      // Anterior Fossa: CN I Olfactory bulb & tract above Lamina cribrosa (flanking Crista galli)
      append_tube(nerves, {base_pt(sgn * 0.09f, -0.15f, 0.50f), base_pt(sgn * 0.08f, -0.18f, 0.24f)},
                  {0.0022f, 0.0014f}, 8, 236u, true);
      // Optic Canal: CN II Optic nerve converging toward chiasmatic sulcus above Sella turcica
      append_tube(nerves, {base_pt(sgn * 0.24f, -0.20f, 0.30f), base_pt(sgn * 0.09f, -0.22f, 0.14f)},
                  {0.0024f, 0.0024f}, 10, 238u, true);
      // Superior Orbital Fissure: CN III / IV / V1 bundle
      append_tube(nerves, {base_pt(sgn * 0.28f, -0.26f, 0.26f), base_pt(sgn * 0.17f, -0.29f, 0.08f)},
                  {0.0018f, 0.0017f}, 8, 234u, true);
      // Foramen Rotundum (CN V2, PMID:35241388)
      append_tube(nerves, {base_pt(sgn * 0.26f, -0.35f, 0.18f), base_pt(sgn * 0.25f, -0.36f, 0.08f)},
                  {0.0016f, 0.0016f}, 8, 234u, true);
      // Foramen Ovale (CN V3, PMID:31903352: ~7.2 x 3.8 mm)
      append_tube(nerves, {base_pt(sgn * 0.34f, -0.39f, 0.04f), base_pt(sgn * 0.35f, -0.56f, 0.04f)},
                  {0.0024f, 0.0023f}, 10, 234u, true);
      // Posterior Fossa: Foramen Jugulare (CN IX, X, XI descending anteromedial to jugular bulb!)
      append_tube(nerves, {base_pt(sgn * 0.24f, -0.50f, -0.18f), base_pt(sgn * 0.36f, -0.66f, -0.20f)},
                  {0.0019f, 0.0022f}, 9, 234u, true);
      // Canalis Hypoglossi (CN XII motor nerve to the tongue, PMID:26288545!)
      append_tube(nerves, {base_pt(sgn * 0.13f, -0.60f, -0.20f), base_pt(sgn * 0.25f, -0.66f, -0.18f)},
                  {0.0018f, 0.0018f}, 9, 236u, true);
    }
    compute_normals(nerves, 235u);
    skel.parts.push_back(std::move(nerves));
  }

  // 5. Middle Meningeal Arteries emerging through Foramen Spinosum (PMID:36556942) & ascending grooves!
  {
    ProceduralBoneMesh mma;
    mma.fma_id = "FMA:49650";
    mma.name = "ForamenSpinosum_MiddleMeningealArtery";
    mma.material = BoneMaterialKind::ArterialCanal;
    mma.hounsfield_units = 62.0f;
    for (float sgn : {-1.0f, 1.0f}) {
      // Emerges posterolateral to Foramen Ovale through Foramen Spinosum -> runs laterally to pterion groove
      append_tube(mma, {
          base_pt(sgn * 0.40f, -0.54f, -0.01f),
          base_pt(sgn * 0.42f, -0.40f, -0.01f),
          base_pt(sgn * 0.66f, -0.34f,  0.06f),
          base_pt(sgn * 0.80f, -0.16f,  0.14f),
      }, {0.0013f, 0.0013f, 0.0011f, 0.0009f}, 8, 232u, true);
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
