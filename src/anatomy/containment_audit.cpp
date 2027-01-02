// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/containment_audit.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bs::anatomy {
namespace {

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept { const float l = len3(a); return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 0.0f, 1.0f}; }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline bool is_finite3(const V3& v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline V3 mesh_v3(const ProceduralBoneMesh& m, size_t vi) noexcept { return {m.positions[vi * 3u], m.positions[vi * 3u + 1u], m.positions[vi * 3u + 2u]}; }
inline V3 mesh_n3(const ProceduralBoneMesh& m, size_t vi) noexcept { return {m.normals[vi * 3u], m.normals[vi * 3u + 1u], m.normals[vi * 3u + 2u]}; }
inline void set_v3(std::vector<float>& b, size_t vi, const V3& v) noexcept { b[vi * 3u] = v.x; b[vi * 3u + 1u] = v.y; b[vi * 3u + 2u] = v.z; }

static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);

/// Lock-free exact max for strictly positive finite floats (IEEE-754 order-preserving bit_cast).
inline void atomic_max_pos_f(std::atomic<uint32_t>& dst, float v) noexcept {
  if (!(v > 0.0f)) return;
  const uint32_t vb = std::bit_cast<uint32_t>(v);
  uint32_t cur = dst.load(std::memory_order_relaxed);
  while (vb > cur && !dst.compare_exchange_weak(cur, vb, std::memory_order_relaxed, std::memory_order_relaxed)) {}
}

struct GridScratch {
  std::vector<uint32_t> stamp;
  uint32_t cur = 0u;
  uint32_t next(size_t n) {
    if (stamp.size() < n) stamp.resize(n, 0u);
    if (++cur == 0u) { std::fill(stamp.begin(), stamp.end(), 0u); cur = 1u; }
    return cur;
  }
};
inline GridScratch& grid_scratch() { thread_local GridScratch s; return s; }
inline bool starts_with(std::string_view s, std::string_view pfx) noexcept { return s.size() >= pfx.size() && s.substr(0u, pfx.size()) == pfx; }
inline bool contains_sv(std::string_view s, std::string_view sub) noexcept { return s.find(sub) != std::string_view::npos; }
inline int64_t quant_seam_key(const V3& p) noexcept {
  const int64_t ix = static_cast<int64_t>(std::llround(p.x * 4000.0f)) + 100000,
                iy = static_cast<int64_t>(std::llround(p.y * 4000.0f)) + 100000,
                iz = static_cast<int64_t>(std::llround(p.z * 4000.0f)) + 100000;
  return ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
}
inline float box_dist2(const V3& p, const V3& b0, const V3& b1) noexcept {
  const float dx = (p.x < b0.x) ? (b0.x - p.x) : ((p.x > b1.x) ? (p.x - b1.x) : 0.0f),
              dy = (p.y < b0.y) ? (b0.y - p.y) : ((p.y > b1.y) ? (p.y - b1.y) : 0.0f),
              dz = (p.z < b0.z) ? (b0.z - p.z) : ((p.z > b1.z) ? (p.z - b1.z) : 0.0f);
  return dx * dx + dy * dy + dz * dz;
}

/// Skin shell group classification (0=BodySkin, 1=HeadSkin, 2=HandsSkin, 3=FeetSkin, -1=other).
int skin_group_for_part(std::string_view name) noexcept {
  // Strictly closed manifold skin groups only (exclude small open external overlays like Skin_IntegumentPerineal).
  if (name == "Skin_IntegumentTorso" || name == "Skin_IntegumentLimbs") return 0;
  if (name == "Skin_HeadFace") return 1;
  if (name == "Skin_Hands") return 2;
  if (name == "Skin_Feet") return 3;
  return -1;
}

/// External, orifice-exposed, or cosmetic layers that are legitimately outside the skin envelope.
bool is_external_or_exempt_part(std::string_view name, BoneMaterialKind mat) noexcept {
  if (starts_with(name, "Skin_") || starts_with(name, "Hair_") || starts_with(name, "Clothing_") ||
      starts_with(name, "Cloth_") || starts_with(name, "Gear_") || starts_with(name, "Prop_") ||
      starts_with(name, "Eyes_") || starts_with(name, "Modesty_") || starts_with(name, "Tears_") ||
      starts_with(name, "Lacrimal_Tear") || starts_with(name, "Nail")) return true;
  const uint32_t m = static_cast<uint32_t>(mat);
  return m == static_cast<uint32_t>(BoneMaterialKind::HumanSkin) ||
         m == static_cast<uint32_t>(BoneMaterialKind::ScleraCornea) ||
         m == static_cast<uint32_t>(BoneMaterialKind::IrisBlue) ||
         m == static_cast<uint32_t>(BoneMaterialKind::KeratinNail) ||
         m == static_cast<uint32_t>(BoneMaterialKind::ModestyGarment) ||
         (m >= static_cast<uint32_t>(BoneMaterialKind::HairStrand) &&
          m <= static_cast<uint32_t>(BoneMaterialKind::CorneaRefractiveDome));
}

AnatomicalLayerKind classify_part_layer(const ProceduralBoneMesh& pt) noexcept {
  const std::string_view n = pt.name;
  if (starts_with(n, "Muscles_")) return AnatomicalLayerKind::Muscle;
  if (starts_with(n, "Ligaments_")) return AnatomicalLayerKind::Ligament;
  if (starts_with(n, "Fascia_")) return AnatomicalLayerKind::Fascia;
  if (starts_with(n, "Adipose_")) return AnatomicalLayerKind::Adipose;
  if (starts_with(n, "Vascular_")) return AnatomicalLayerKind::Vessel;
  if (starts_with(n, "Nerves_")) return AnatomicalLayerKind::Nerve;
  if (starts_with(n, "Lymph_")) return AnatomicalLayerKind::Lymphatic;
  if (starts_with(n, "Organ_") || starts_with(n, "Oral_") || starts_with(n, "Lacrimal_") ||
      starts_with(n, "Pharynx_") || starts_with(n, "Larynx_")) return AnatomicalLayerKind::Organ;
  if (starts_with(n, "UpperDentition") || starts_with(n, "LowerDentition") || starts_with(n, "Teeth") ||
      starts_with(n, "Tooth") || pt.material == BoneMaterialKind::DentalEnamel ||
      pt.material == BoneMaterialKind::DentalDentin) return AnatomicalLayerKind::Dentition;
  if (starts_with(n, "CostalCartilage") || starts_with(n, "IntervertebralDisc") || starts_with(n, "PubicSymphysis") ||
      starts_with(n, "Menisc") || starts_with(n, "Labr") || starts_with(n, "Auricle_") || starts_with(n, "Nasal_") ||
      pt.material == BoneMaterialKind::CostalCartilage || pt.material == BoneMaterialKind::IntervertebralDisc ||
      pt.material == BoneMaterialKind::ArticularCartilage) return AnatomicalLayerKind::Cartilage;
  if (pt.material == BoneMaterialKind::CorticalBone || pt.material == BoneMaterialKind::PubicSymphysis) return AnatomicalLayerKind::Bone;
  return AnatomicalLayerKind::Other;
}

bool part_is_cranial_head(std::string_view n) noexcept {
  return n == "Head" || n == "Jaw" || n == "Mandible" || n == "Cranium" || n == "cranium_mandible" ||
         n == "Hyoid" || n == "C1" || n == "C2" || n == "Adipose_FacialPads" || n == "Muscles_HeadNeck" ||
         starts_with(n, "Frontal") || starts_with(n, "Parietal") || starts_with(n, "Temporal") ||
         starts_with(n, "Occipital") || starts_with(n, "Sphenoid") || starts_with(n, "Ethmoid") ||
         starts_with(n, "Maxilla") || starts_with(n, "Zygomatic") || starts_with(n, "Nasal") ||
         starts_with(n, "Lacrimal") || starts_with(n, "Vomer") || starts_with(n, "Palatine") ||
         starts_with(n, "UpperDentition") || starts_with(n, "LowerDentition") || starts_with(n, "Tooth") ||
         starts_with(n, "Teeth") || starts_with(n, "Oral_") || starts_with(n, "Auricle_") ||
         starts_with(n, "Pharynx_") || starts_with(n, "Larynx_") || starts_with(n, "Organ_Cerebr") ||
         starts_with(n, "Organ_DeepBrain") || starts_with(n, "Organ_Meninges");
}
bool part_is_hand(std::string_view n) noexcept { return starts_with(n, "Hand"); }
bool part_is_foot(std::string_view n) noexcept {
  return starts_with(n, "Foot") || starts_with(n, "Tal_") || starts_with(n, "Cal_") ||
         starts_with(n, "Nav_") || starts_with(n, "Cub_") || contains_sv(n, "Cun_");
}
bool part_is_oral_internal(std::string_view n) noexcept {
  return starts_with(n, "UpperDentition") || starts_with(n, "LowerDentition") ||
         starts_with(n, "Tooth") || starts_with(n, "Teeth") || starts_with(n, "Oral_");
}

struct ClosestTriResult { V3 point{}; float u = 0.0f, v = 0.0f, w = 0.0f, dist2 = 1e30f; };

/// Christer Ericson (Real-Time Collision Detection, Sec. 5.1.5) exact closest point on triangle (a, b, c).
ClosestTriResult closest_point_on_triangle(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return {a, 1.0f, 0.0f, 0.0f, len2_3(p - a)};
  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return {b, 0.0f, 1.0f, 0.0f, len2_3(p - b)};
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    const V3 q = a + ab * v;
    return {q, 1.0f - v, v, 0.0f, len2_3(p - q)};
  }
  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return {c, 0.0f, 0.0f, 1.0f, len2_3(p - c)};
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6);
    const V3 q = a + ac * w;
    return {q, 1.0f - w, 0.0f, w, len2_3(p - q)};
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    const V3 q = b + (c - b) * w;
    return {q, 0.0f, 1.0f - w, w, len2_3(p - q)};
  }
  const float denom = 1.0f / std::max(1e-12f, va + vb + vc), v = vb * denom, w = vc * denom;
  const V3 q = a + ab * v + ac * w;
  return {q, 1.0f - v - w, v, w, len2_3(p - q)};
}

struct SkinTri {
  V3 a{}, b{}, c{}, na{}, nb{}, nc{}, fn{}, bmin{}, bmax{};
  size_t part_idx = 0u;
  uint32_t i0 = 0u, i1 = 0u, i2 = 0u;
};

struct ActiveCell { uint32_t flat_idx = 0u; uint16_t lx = 0u, ly = 0u, lz = 0u; };

struct SkinShellGrid {
  bool present = false;
  float cell_size = 0.016f, inv_h = 62.5f;
  V3 bmin{1e9f, 1e9f, 1e9f}, bmax{-1e9f, -1e9f, -1e9f};
  int ox = 0, oy = 0, oz = 0, nx = 0, ny = 0, nz = 0;
  size_t first_part_idx = 0u;
  std::vector<SkinTri> tris;
  std::vector<uint32_t> cell_off, cell_tris;
  std::vector<ActiveCell> active_cells;

  inline size_t flat_cell(int lx, int ly, int lz) const noexcept {
    return (static_cast<size_t>(lx) * static_cast<size_t>(ny) + static_cast<size_t>(ly)) * static_cast<size_t>(nz) +
           static_cast<size_t>(lz);
  }
  inline float cell_box_d2(const V3& p, int lx, int ly, int lz) const noexcept {
    const float x0 = static_cast<float>(ox + lx) * cell_size, y0 = static_cast<float>(oy + ly) * cell_size,
                z0 = static_cast<float>(oz + lz) * cell_size;
    return box_dist2(p, {x0, y0, z0}, {x0 + cell_size, y0 + cell_size, z0 + cell_size});
  }

  void build_parts(const ProceduralSkeleton& skel, const std::vector<size_t>& part_indices, float h_m) {
    cell_size = std::max(0.002f, h_m);
    tris.clear(); cell_off.clear(); cell_tris.clear(); active_cells.clear();
    bmin = {1e9f, 1e9f, 1e9f}; bmax = {-1e9f, -1e9f, -1e9f};
    ox = oy = oz = nx = ny = nz = 0;
    present = false;

    for (size_t pi : part_indices) {
      if (pi >= skel.parts.size()) continue;
      const auto& pt = skel.parts[pi];
      if (pt.positions.empty() || pt.indices.size() < 3u) continue;
      if (!present) first_part_idx = pi;
      const size_t nv = pt.positions.size() / 3u;
      const bool has_n = (pt.normals.size() == pt.positions.size());
      for (size_t t = 0u; t + 2u < pt.indices.size(); t += 3u) {
        const uint32_t i0 = pt.indices[t], i1 = pt.indices[t + 1u], i2 = pt.indices[t + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const V3 a = mesh_v3(pt, i0), b = mesh_v3(pt, i1), c = mesh_v3(pt, i2);
        if (!is_finite3(a) || !is_finite3(b) || !is_finite3(c)) continue;
        const V3 cr = cross3(b - a, c - a);
        const float area2 = len3(cr);
        if (area2 < 1e-10f) continue;
        const V3 fn = cr * (1.0f / area2);
        V3 na = has_n ? norm3(mesh_n3(pt, i0)) : fn;
        V3 nb = has_n ? norm3(mesh_n3(pt, i1)) : fn;
        V3 nc = has_n ? norm3(mesh_n3(pt, i2)) : fn;
        if (dot3(na, fn) < 0.0f) na = fn;
        if (dot3(nb, fn) < 0.0f) nb = fn;
        if (dot3(nc, fn) < 0.0f) nc = fn;
        const V3 tmin{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
        const V3 tmax{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
        bmin = {std::min(bmin.x, tmin.x), std::min(bmin.y, tmin.y), std::min(bmin.z, tmin.z)};
        bmax = {std::max(bmax.x, tmax.x), std::max(bmax.y, tmax.y), std::max(bmax.z, tmax.z)};
        tris.push_back({a, b, c, na, nb, nc, fn, tmin, tmax, pi, i0, i1, i2});
        present = true;
      }
    }
    if (!present || tris.empty()) { present = false; return; }

    auto setup_dims = [&]() -> int64_t {
      inv_h = 1.0f / cell_size;
      ox = static_cast<int>(std::floor(bmin.x * inv_h));
      oy = static_cast<int>(std::floor(bmin.y * inv_h));
      oz = static_cast<int>(std::floor(bmin.z * inv_h));
      nx = std::max(1, static_cast<int>(std::floor(bmax.x * inv_h)) - ox + 1);
      ny = std::max(1, static_cast<int>(std::floor(bmax.y * inv_h)) - oy + 1);
      nz = std::max(1, static_cast<int>(std::floor(bmax.z * inv_h)) - oz + 1);
      return static_cast<int64_t>(nx) * static_cast<int64_t>(ny) * static_cast<int64_t>(nz);
    };
    while (setup_dims() > 1200000LL || nx > 65000 || ny > 65000 || nz > 65000) cell_size *= 1.5f;

    const size_t ncells = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
    cell_off.assign(ncells + 1u, 0u);
    auto tri_cell_box = [&](const SkinTri& tr, int& x0, int& x1, int& y0, int& y1, int& z0, int& z1) noexcept {
      x0 = std::clamp(static_cast<int>(std::floor(tr.bmin.x * inv_h)) - ox, 0, nx - 1);
      x1 = std::clamp(static_cast<int>(std::floor(tr.bmax.x * inv_h)) - ox, 0, nx - 1);
      y0 = std::clamp(static_cast<int>(std::floor(tr.bmin.y * inv_h)) - oy, 0, ny - 1);
      y1 = std::clamp(static_cast<int>(std::floor(tr.bmax.y * inv_h)) - oy, 0, ny - 1);
      z0 = std::clamp(static_cast<int>(std::floor(tr.bmin.z * inv_h)) - oz, 0, nz - 1);
      z1 = std::clamp(static_cast<int>(std::floor(tr.bmax.z * inv_h)) - oz, 0, nz - 1);
    };
    for (const auto& tr : tris) {
      int x0, x1, y0, y1, z0, z1;
      tri_cell_box(tr, x0, x1, y0, y1, z0, z1);
      for (int ix = x0; ix <= x1; ++ix)
        for (int iy = y0; iy <= y1; ++iy) {
          const size_t row = (static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) * static_cast<size_t>(nz);
          for (int iz = z0; iz <= z1; ++iz) ++cell_off[row + static_cast<size_t>(iz) + 1u];
        }
    }
    for (size_t ci = 0u; ci < ncells; ++ci) cell_off[ci + 1u] += cell_off[ci];
    active_cells.reserve(std::min<size_t>(ncells, tris.size()));
    for (int ix = 0; ix < nx; ++ix)
      for (int iy = 0; iy < ny; ++iy) {
        const size_t row = (static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) * static_cast<size_t>(nz);
        for (int iz = 0; iz < nz; ++iz)
          if (const size_t ci = row + static_cast<size_t>(iz); cell_off[ci + 1u] > cell_off[ci])
            active_cells.push_back({static_cast<uint32_t>(ci), static_cast<uint16_t>(ix), static_cast<uint16_t>(iy), static_cast<uint16_t>(iz)});
      }
    cell_tris.resize(cell_off[ncells]);
    std::vector<uint32_t> cur(cell_off.begin(), cell_off.begin() + static_cast<ptrdiff_t>(ncells));
    for (uint32_t tid = 0u; tid < static_cast<uint32_t>(tris.size()); ++tid) {
      int x0, x1, y0, y1, z0, z1;
      tri_cell_box(tris[tid], x0, x1, y0, y1, z0, z1);
      for (int ix = x0; ix <= x1; ++ix)
        for (int iy = y0; iy <= y1; ++iy) {
          const size_t row = (static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) * static_cast<size_t>(nz);
          for (int iz = z0; iz <= z1; ++iz) cell_tris[cur[row + static_cast<size_t>(iz)]++] = tid;
        }
    }
  }

  void build(const ProceduralSkeleton& skel, int target_group, float h_m) {
    std::vector<size_t> idxs;
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi)
      if (skin_group_for_part(skel.parts[pi].name) == target_group) idxs.push_back(pi);
    build_parts(skel, idxs, h_m);
  }

  struct QueryHit {
    bool found = false;
    float signed_dist_m = -999.0f, abs_dist_m = 999.0f;  // > 0 outside skin, < 0 inside skin
    V3 closest_pt{}, skin_normal{0.0f, 0.0f, 1.0f};
    size_t skin_part_idx = 0u;
    int group_idx = -1;
  };

  struct RayRes { bool winding_in = false, outer_exit = false; };

  /// Casts one axis-aligned horizontal ray (+X, -X, +Z, or -Z) through the flat 3D CSR grid.
  /// Signed winding (exits - enters > 0) stays exact across overlapping closed manifolds (e.g. torso+limb caps),
  /// while `outer_exit` identifies vertices enclosed strictly inside an internal cranial oral/nasal mucosa pouch.
  RayRes eval_horizontal_ray(const V3& p, int axis_dir, float jy, float jo) const {
    const bool along_x = (axis_dir == 0 || axis_dir == 1);
    const float dir_s = (axis_dir == 0 || axis_dir == 2) ? 1.0f : -1.0f;
    const V3 orig{along_x ? p.x : (p.x + jo), p.y + jy, along_x ? (p.z + jo) : p.z};
    const int ly = static_cast<int>(std::floor(orig.y * inv_h)) - oy;
    if (ly < 0 || ly >= ny) return {};
    const int lx0 = static_cast<int>(std::floor(orig.x * inv_h)) - ox;
    const int lz0 = static_cast<int>(std::floor(orig.z * inv_h)) - oz;
    if (along_x ? (lz0 < 0 || lz0 >= nz) : (lx0 < 0 || lx0 >= nx)) return {};

    const int c_begin = along_x ? ((dir_s > 0.0f) ? std::max(0, lx0) : std::min(nx - 1, lx0))
                                : ((dir_s > 0.0f) ? std::max(0, lz0) : std::min(nz - 1, lz0));
    const int c_end = along_x ? ((dir_s > 0.0f) ? (nx - 1) : 0) : ((dir_s > 0.0f) ? (nz - 1) : 0);
    const int c_step = (dir_s > 0.0f) ? 1 : -1;
    if ((c_step > 0) ? (c_begin > c_end) : (c_begin < c_end)) return {};

    auto& sc = grid_scratch();
    const uint32_t tag = sc.next(tris.size());
    uint32_t* stamp = sc.stamp.data();
    const V3 rdir{along_x ? dir_s : 0.0f, 0.0f, along_x ? 0.0f : dir_s};

    int winding = 0;
    float max_t = -1.0f, max_t_nd = 0.0f;
    for (int c = c_begin; (c_step > 0) ? (c <= c_end) : (c >= c_end); c += c_step) {
      const size_t ci = flat_cell(along_x ? c : lx0, ly, along_x ? lz0 : c);
      const uint32_t cb = cell_off[ci], ce = cell_off[ci + 1u];
      for (uint32_t k = cb; k < ce; ++k) {
        const uint32_t tid = cell_tris[k];
        if (stamp[tid] == tag) continue;
        stamp[tid] = tag;
        const auto& tr = tris[tid];
        if (orig.y < tr.bmin.y || orig.y > tr.bmax.y) continue;
        if (along_x) {
          if (orig.z < tr.bmin.z || orig.z > tr.bmax.z) continue;
          if ((dir_s > 0.0f) ? (tr.bmax.x < orig.x) : (tr.bmin.x > orig.x)) continue;
        } else {
          if (orig.x < tr.bmin.x || orig.x > tr.bmax.x) continue;
          if ((dir_s > 0.0f) ? (tr.bmax.z < orig.z) : (tr.bmin.z > orig.z)) continue;
        }
        const V3 e1 = tr.b - tr.a, e2 = tr.c - tr.a, h = cross3(rdir, e2);
        const float a_det = dot3(e1, h);
        if (std::fabs(a_det) < 1e-10f) continue;
        const float f = 1.0f / a_det;
        const V3 s = orig - tr.a;
        const float u = f * dot3(s, h);
        if (u < 0.0f || u > 1.0f) continue;
        const V3 q = cross3(s, e1);
        const float v = f * dot3(rdir, q);
        if (v < 0.0f || (u + v) > 1.0f) continue;
        const float t_ray = f * dot3(e2, q);
        if (t_ray > 1e-6f) {
          const float nd = along_x ? (tr.fn.x * dir_s) : (tr.fn.z * dir_s);
          winding += (nd > 0.0f) ? 1 : -1;
          if (t_ray > max_t) { max_t = t_ray; max_t_nd = nd; }
        }
      }
    }
    return {winding > 0, (max_t > 0.0f && max_t_nd > 0.0f)};
  }

  int count_horizontal_inside_votes(const V3& p, bool allow_enclosed_cavity = false) const {
    if (!present || p.x < bmin.x || p.x > bmax.x || p.y < bmin.y || p.y > bmax.y || p.z < bmin.z || p.z > bmax.z) return 0;
    const RayRes r[4] = {
        eval_horizontal_ray(p, 0,  1.37e-5f,  2.11e-5f), eval_horizontal_ray(p, 1, -1.73e-5f,  1.91e-5f),
        eval_horizontal_ray(p, 2,  1.59e-5f, -2.27e-5f), eval_horizontal_ray(p, 3, -1.41e-5f, -1.83e-5f),
    };
    int votes = 0, enc = 0;
    for (int i = 0; i < 4; ++i) { if (r[i].winding_in) ++votes; if (r[i].outer_exit) ++enc; }
    // All 4 rays exit outward-facing outer skin: enclosed inside cranial oral/nasal mucosa pouch (group 1)
    // or inside torso armhole/hip overlap where +-X passes through an open torso cuff into closed limb skin (votes >= 2).
    if (enc == 4 && (allow_enclosed_cavity || votes >= 2)) return 4;
    return votes;
  }

  bool is_inside_ray_parity(const V3& p, bool allow_enclosed_cavity = false) const {
    return count_horizontal_inside_votes(p, allow_enclosed_cavity) >= 2;
  }

  QueryHit query_local(const V3& p, int group_id, int max_ring = 2) const {
    QueryHit out{};
    out.group_idx = group_id;
    if (!present) return out;
    const float margin = static_cast<float>(max_ring + 1) * cell_size;
    if (p.x < bmin.x - margin || p.x > bmax.x + margin || p.y < bmin.y - margin ||
        p.y > bmax.y + margin || p.z < bmin.z - margin || p.z > bmax.z + margin) return out;

    const int lx = static_cast<int>(std::floor(p.x * inv_h)) - ox,
              ly = static_cast<int>(std::floor(p.y * inv_h)) - oy,
              lz = static_cast<int>(std::floor(p.z * inv_h)) - oz;
    auto& sc = grid_scratch();
    const uint32_t tag = sc.next(tris.size());
    uint32_t* stamp = sc.stamp.data();

    float best_d2 = 1e30f;
    uint32_t best_tid = 0u;
    ClosestTriResult best_res{};
    bool any = false;
    for (int ring = 0; ring <= max_ring; ++ring) {
      if (any && ring >= 2) {
        const float r_lb = static_cast<float>(ring - 1) * cell_size;
        if (best_d2 <= r_lb * r_lb) break;
      }
      const int ix0 = std::max(0, lx - ring), ix1 = std::min(nx - 1, lx + ring),
                iy0 = std::max(0, ly - ring), iy1 = std::min(ny - 1, ly + ring),
                iz0 = std::max(0, lz - ring), iz1 = std::min(nz - 1, lz + ring);
      for (int ix = ix0; ix <= ix1; ++ix) {
        const bool bx = (std::abs(ix - lx) == ring);
        for (int iy = iy0; iy <= iy1; ++iy) {
          const bool bxy = bx || (std::abs(iy - ly) == ring);
          const size_t row = (static_cast<size_t>(ix) * static_cast<size_t>(ny) + static_cast<size_t>(iy)) * static_cast<size_t>(nz);
          for (int iz = iz0; iz <= iz1; ++iz) {
            if (ring > 0 && !bxy && std::abs(iz - lz) < ring) continue;
            const size_t ci = row + static_cast<size_t>(iz);
            const uint32_t cb = cell_off[ci], ce = cell_off[ci + 1u];
            if (cb == ce || (any && cell_box_d2(p, ix, iy, iz) >= best_d2)) continue;
            for (uint32_t k = cb; k < ce; ++k) {
              const uint32_t tid = cell_tris[k];
              if (stamp[tid] == tag) continue;
              stamp[tid] = tag;
              const auto& tr = tris[tid];
              if (any && box_dist2(p, tr.bmin, tr.bmax) >= best_d2) continue;
              const auto r = closest_point_on_triangle(p, tr.a, tr.b, tr.c);
              if (r.dist2 < best_d2) { best_d2 = r.dist2; best_tid = tid; best_res = r; any = true; }
            }
          }
        }
      }
    }
    const float safe_r = static_cast<float>(max_ring) * cell_size;
    if (!any || best_d2 > safe_r * safe_r) return out;
    const auto& tr = tris[best_tid];
    const float dist = std::sqrt(std::max(0.0f, best_d2));
    const bool on_int = (best_res.u > 1e-4f && best_res.v > 1e-4f && best_res.w > 1e-4f);
    const V3 n_pseudo = on_int ? tr.fn : norm3(tr.na * best_res.u + tr.nb * best_res.v + tr.nc * best_res.w);
    float sd = (dot3(p - best_res.point, n_pseudo) > 0.0f) ? dist : -dist;
    if (sd > 0.00004f && count_horizontal_inside_votes(p, group_id == 1) >= 3) sd = -dist;
    out.found = true; out.abs_dist_m = dist; out.signed_dist_m = sd;
    out.closest_pt = best_res.point; out.skin_normal = n_pseudo; out.skin_part_idx = tr.part_idx;
    return out;
  }

  /// Exact closest exterior surface triangle over sparse active surface cells (branch-and-bound pruned).
  QueryHit query_exact_far(const V3& p, int group_id, float upper_d2) const {
    QueryHit out{};
    out.group_idx = group_id;
    if (!present || active_cells.empty() || box_dist2(p, bmin, bmax) >= upper_d2) return out;
    auto& sc = grid_scratch();
    const uint32_t tag = sc.next(tris.size());
    uint32_t* stamp = sc.stamp.data();
    float best_d2 = upper_d2;
    uint32_t best_tid = 0u;
    ClosestTriResult best_res{};
    bool any = false;
    for (const auto& ac : active_cells) {
      if (cell_box_d2(p, ac.lx, ac.ly, ac.lz) >= best_d2) continue;
      for (uint32_t k = cell_off[ac.flat_idx], ce = cell_off[ac.flat_idx + 1u]; k < ce; ++k) {
        const uint32_t tid = cell_tris[k];
        if (stamp[tid] == tag) continue;
        stamp[tid] = tag;
        const auto& tr = tris[tid];
        if (box_dist2(p, tr.bmin, tr.bmax) >= best_d2) continue;
        const auto r = closest_point_on_triangle(p, tr.a, tr.b, tr.c);
        if (r.dist2 < best_d2) { best_d2 = r.dist2; best_tid = tid; best_res = r; any = true; }
      }
    }
    if (!any) return out;
    const auto& tr = tris[best_tid];
    const float dist = std::sqrt(std::max(0.0f, best_d2));
    const bool on_int = (best_res.u > 1e-4f && best_res.v > 1e-4f && best_res.w > 1e-4f);
    out.found = true; out.abs_dist_m = dist; out.signed_dist_m = dist; out.closest_pt = best_res.point;
    out.skin_normal = on_int ? tr.fn : norm3(tr.na * best_res.u + tr.nb * best_res.v + tr.nc * best_res.w);
    out.skin_part_idx = tr.part_idx;
    return out;
  }

  /// Returns exact penetration depth in meters if `p` is strictly inside this closed mesh beyond `tol_m`, else 0.
  float query_inside_depth_m(const V3& p, float tol_m, int min_votes = 3) const {
    if (!present || p.x < bmin.x || p.x > bmax.x || p.y < bmin.y || p.y > bmax.y || p.z < bmin.z || p.z > bmax.z) return 0.0f;
    const int votes = count_horizontal_inside_votes(p, false);
    if (votes < min_votes) return 0.0f;
    if (const auto h = query_local(p, 0, 2); h.found) {
      return (min_votes < 3 && h.signed_dist_m >= 0.0f) ? 0.0f : ((h.abs_dist_m > tol_m) ? h.abs_dist_m : 0.0f);
    }
    if (votes < 3) return 0.0f;
    if (const auto hw = query_local(p, 0, 4); hw.found) return (hw.abs_dist_m > tol_m) ? hw.abs_dist_m : 0.0f;
    const auto hf = query_exact_far(p, 0, 1e30f);
    const float dist = hf.found ? hf.abs_dist_m : (4.0f * cell_size);
    return (dist > tol_m) ? dist : 0.0f;
  }
};

struct EnvelopeIndex {
  std::array<SkinShellGrid, 4> groups;
  size_t skin_parts = 0u, skin_tris = 0u, default_skin_part_idx = 0u;
  V3 global_bmin{1e9f, 1e9f, 1e9f}, global_bmax{-1e9f, -1e9f, -1e9f};

  void build(const ProceduralSkeleton& skel) {
    skin_parts = 0u; skin_tris = 0u; default_skin_part_idx = 0u;
    global_bmin = {1e9f, 1e9f, 1e9f}; global_bmax = {-1e9f, -1e9f, -1e9f};
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      const auto& pt = skel.parts[pi];
      if (skin_group_for_part(pt.name) >= 0 && !pt.positions.empty() && pt.indices.size() >= 3u) {
        if (skin_parts == 0u) default_skin_part_idx = pi;
        ++skin_parts;
      }
    }
    const float cell_h[4] = {0.018f, 0.014f, 0.012f, 0.012f};
    bs::parallel_for(0u, 4u, [&](size_t g) { groups[g].build(skel, static_cast<int>(g), cell_h[g]); }, 1u);
    for (int g = 0; g < 4; ++g) {
      const auto& gr = groups[static_cast<size_t>(g)];
      if (!gr.present) continue;
      skin_tris += gr.tris.size();
      global_bmin = {std::min(global_bmin.x, gr.bmin.x), std::min(global_bmin.y, gr.bmin.y), std::min(global_bmin.z, gr.bmin.z)};
      global_bmax = {std::max(global_bmax.x, gr.bmax.x), std::max(global_bmax.y, gr.bmax.y), std::max(global_bmax.z, gr.bmax.z)};
    }
  }

  /// Evaluates CSG-union signed distance `min_g SDF_g(p)` across all present overlapping skin manifolds.
  SkinShellGrid::QueryHit query_union(const V3& p) const {
    SkinShellGrid::QueryHit best{};
    bool any_local = false;
    for (int g = 0; g < 4; ++g) {
      const auto& gr = groups[static_cast<size_t>(g)];
      if (!gr.present) continue;
      const auto h = gr.query_local(p, g, 2);
      if (h.found && (!any_local || h.signed_dist_m < best.signed_dist_m)) { best = h; any_local = true; }
    }
    if (any_local) {
      if (best.signed_dist_m > 0.0f) {
        for (int g = 0; g < 4; ++g) {
          if (g != best.group_idx && groups[static_cast<size_t>(g)].is_inside_ray_parity(p, g == 1)) {
            best.signed_dist_m = -0.025f; best.abs_dist_m = 0.025f;
            best.group_idx = g; best.skin_part_idx = groups[static_cast<size_t>(g)].first_part_idx;
            return best;
          }
        }
      }
      return best;
    }
    for (int g = 0; g < 4; ++g) {
      if (groups[static_cast<size_t>(g)].is_inside_ray_parity(p, g == 1)) {
        best.found = true; best.signed_dist_m = -0.040f; best.abs_dist_m = 0.040f;
        best.group_idx = g; best.skin_part_idx = groups[static_cast<size_t>(g)].first_part_idx;
        return best;
      }
    }
    // Strictly outside all skin groups beyond local ring radius: resolve EXACT nearest skin shell in AABB order
    // (fast ring-4 probe first, then exact active-cell search) so hand/foot bones match Skin_Hands/Skin_Feet!
    std::pair<float, int> ord[4]{};
    size_t n_ord = 0u;
    for (int g = 0; g < 4; ++g) {
      const auto& gr = groups[static_cast<size_t>(g)];
      if (gr.present) ord[n_ord++] = {box_dist2(p, gr.bmin, gr.bmax), g};
    }
    for (size_t i = 1u; i < n_ord; ++i) {
      auto key = ord[i]; size_t j = i;
      while (j > 0u && ord[j - 1u].first > key.first) { ord[j] = ord[j - 1u]; --j; }
      ord[j] = key;
    }
    float best_d2 = 1e30f;
    for (size_t k = 0u; k < n_ord; ++k) {
      if (ord[k].first >= best_d2) break;
      const int g = ord[k].second;
      const auto& gr = groups[static_cast<size_t>(g)];
      auto h = gr.query_local(p, g, 4);
      if (h.found) {
        h.signed_dist_m = h.abs_dist_m;
      } else {
        h = gr.query_exact_far(p, g, best_d2);
      }
      if (h.found && h.abs_dist_m * h.abs_dist_m < best_d2) { best_d2 = h.abs_dist_m * h.abs_dist_m; best = h; }
    }
    if (best.found) return best;
    best.found = true; best.signed_dist_m = std::max(0.037f, std::sqrt(box_dist2(p, global_bmin, global_bmax)));
    best.abs_dist_m = best.signed_dist_m; best.closest_pt = p; best.skin_normal = {0.0f, 0.0f, 1.0f};
    best.group_idx = 0; best.skin_part_idx = default_skin_part_idx;
    return best;
  }
};

bool should_audit_part(const ProceduralBoneMesh& pt, const EnvelopeIndex& env,
                       const ContainmentAuditOptions& opt, AnatomicalLayerKind& out_kind) noexcept {
  if (pt.positions.empty() || is_external_or_exempt_part(pt.name, pt.material)) return false;
  if (!env.groups[1].present && part_is_cranial_head(pt.name)) return false;
  if (!env.groups[2].present && part_is_hand(pt.name)) return false;
  if (!env.groups[3].present && part_is_foot(pt.name)) return false;
  if (opt.allow_open_oral_aperture && part_is_oral_internal(pt.name)) return false;
  out_kind = classify_part_layer(pt);
  switch (out_kind) {
    case AnatomicalLayerKind::Bone: case AnatomicalLayerKind::Cartilage: return opt.check_bones_and_cartilage;
    case AnatomicalLayerKind::Dentition: return opt.check_dentition;
    case AnatomicalLayerKind::Muscle: case AnatomicalLayerKind::Ligament: return opt.check_muscles_and_ligaments;
    case AnatomicalLayerKind::Vessel: case AnatomicalLayerKind::Nerve:
    case AnatomicalLayerKind::Lymphatic: case AnatomicalLayerKind::Organ: return opt.check_organs_vessels_nerves;
    case AnatomicalLayerKind::Fascia: case AnatomicalLayerKind::Adipose: return opt.check_fascia_and_adipose;
    default: return opt.check_bones_and_cartilage;
  }
}

/// Checks if a vertex falls outside open cuffs of a partial skin build (when Head/Hands/Feet aren't attached).
bool vertex_outside_partial_skin_cuffs(const V3& p, const EnvelopeIndex& env) noexcept {
  if (!env.groups[0].present) return false;
  const auto& body = env.groups[0];
  if (!env.groups[1].present && p.y > body.bmax.y - 0.018f) return true;  // Open neck cuff
  if (!env.groups[3].present && p.y < body.bmin.y + 0.025f) return true;  // Open ankle cuff
  return !env.groups[2].present && std::fabs(p.x) > 0.24f && p.y < body.bmin.y + 0.74f && p.y > body.bmin.y + 0.50f;
}

void recompute_smooth_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u || m.indices.size() < 3u) return;
  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 p0 = mesh_v3(m, i0), fn = cross3(mesh_v3(m, i1) - p0, mesh_v3(m, i2) - p0);
    acc[i0] = acc[i0] + fn; acc[i1] = acc[i1] + fn; acc[i2] = acc[i2] + fn;
  }
  m.normals.resize(nv * 3u);
  bs::parallel_for(0u, nv, [&](size_t i) { set_v3(m.normals, i, norm3(acc[i])); }, 512u);
}

void unify_torso_limb_seam_normals(ProceduralBoneMesh* tor, ProceduralBoneMesh* lmb) {
  if (!tor || !lmb || tor->positions.empty() || lmb->positions.empty()) return;
  std::unordered_map<int64_t, V3> seam_n;
  auto push_n = [&](const ProceduralBoneMesh& m) {
    for (size_t i = 0u, nv = m.positions.size() / 3u; i < nv; ++i) {
      auto& a = seam_n[quant_seam_key(mesh_v3(m, i))];
      a = a + mesh_n3(m, i);
    }
  };
  push_n(*tor); push_n(*lmb);
  for (auto& kv : seam_n) kv.second = norm3(kv.second);
  auto apply_n = [&](ProceduralBoneMesh& m) {
    bs::parallel_for(0u, m.positions.size() / 3u, [&](size_t i) {
      if (const auto it = seam_n.find(quant_seam_key(mesh_v3(m, i))); it != seam_n.end()) set_v3(m.normals, i, it->second);
    }, 512u);
  };
  apply_n(*tor); apply_n(*lmb);
}

inline float wendland_c2(float r01) noexcept {
  if (r01 >= 1.0f) return 0.0f;
  const float q = 1.0f - r01, q2 = q * q;
  return q2 * q2 * (1.0f + 4.0f * r01);
}

struct AuditPartRef {
  size_t part_idx = 0u, nv = 0u, chunk_begin = 0u, chunk_end = 0u;
  AnatomicalLayerKind kind = AnatomicalLayerKind::Other;
};
struct AuditChunkTask { size_t part_slot = 0u, v_begin = 0u, v_end = 0u; };
struct AuditWorkPlan {
  std::vector<AuditPartRef> parts;
  std::vector<AuditChunkTask> tasks;
  std::vector<size_t> order;
  size_t total_verts = 0u;
};

AuditWorkPlan build_audit_work(
    const ProceduralSkeleton& skel, const EnvelopeIndex& env, const ContainmentAuditOptions& opt) {
  AuditWorkPlan wp{};
  for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
    AnatomicalLayerKind kind = AnatomicalLayerKind::Other;
    if (!should_audit_part(skel.parts[pi], env, opt, kind)) continue;
    const size_t nv = skel.parts[pi].positions.size() / 3u;
    if (nv == 0u) continue;
    wp.parts.push_back({pi, nv, 0u, 0u, kind});
    wp.total_verts += nv;
  }
  if (wp.parts.empty()) return wp;
  const size_t nt = std::max<size_t>(1u, bs::default_num_threads());
  const size_t chunk_v = std::clamp<size_t>(wp.total_verts / (nt * 12u), 256u, 1024u);
  for (size_t ps = 0u; ps < wp.parts.size(); ++ps) {
    auto& pr = wp.parts[ps];
    pr.chunk_begin = wp.tasks.size();
    for (size_t vb = 0u; vb < pr.nv; vb += chunk_v) {
      wp.tasks.push_back({ps, vb, std::min(pr.nv, vb + chunk_v)});
    }
    pr.chunk_end = wp.tasks.size();
  }
  wp.order.resize(wp.tasks.size());
  for (size_t i = 0u; i < wp.order.size(); ++i) wp.order[i] = i;
  std::stable_sort(wp.order.begin(), wp.order.end(), [&](size_t a, size_t b) {
    return (wp.tasks[a].v_end - wp.tasks[a].v_begin) > (wp.tasks[b].v_end - wp.tasks[b].v_begin);
  });
  return wp;
}

enum class OrganGroup : uint8_t {
  Unknown = 0u, Heart, LungL, LungR, RespShared, Diaphragm, Liver, Pancreas, Spleen,
  UpperGI, SmallIntestine, LargeIntestine, GiShared, KidneyL, KidneyR, Kidneys,
  RenalShared, Adrenal, Brain, SpinalCord, Endocrine, Reproductive, Lymphatic,
};

OrganGroup classify_organ_group(std::string_view n) noexcept {
  if (starts_with(n, "Organ_Heart") || starts_with(n, "Organ_Pericard") || starts_with(n, "Organ_Coronary") ||
      starts_with(n, "Organ_Cardiac") || n == "Organ_GreatVessels") return OrganGroup::Heart;
  if (starts_with(n, "Organ_LungL") || starts_with(n, "Organ_LeftLung") || starts_with(n, "Organ_PleuraL")) return OrganGroup::LungL;
  if (starts_with(n, "Organ_LungR") || starts_with(n, "Organ_RightLung") || starts_with(n, "Organ_PleuraR")) return OrganGroup::LungR;
  if (n == "Organ_BronchialTree" || n == "Organ_ParietalPleura" || n == "Organ_TracheaLarynx" || starts_with(n, "Organ_Pleura")) return OrganGroup::RespShared;
  if (n == "Organ_Diaphragm") return OrganGroup::Diaphragm;
  if (n == "Organ_Liver" || n == "Organ_PortalHepaticVessels" || n == "Organ_GallbladderBiliary") return OrganGroup::Liver;
  if (n == "Organ_Pancreas") return OrganGroup::Pancreas;
  if (n == "Organ_Spleen") return OrganGroup::Spleen;
  if (n == "Organ_UpperGI" || starts_with(n, "Organ_Stomach") || starts_with(n, "Organ_Esophagus") || starts_with(n, "Organ_Duodenum")) return OrganGroup::UpperGI;
  if (n == "Organ_SmallIntestine") return OrganGroup::SmallIntestine;
  if (n == "Organ_LargeIntestine") return OrganGroup::LargeIntestine;
  if (n == "Organ_GiMesentery" || n == "Organ_GiVessels") return OrganGroup::GiShared;
  if (starts_with(n, "Organ_KidneyL") || starts_with(n, "Organ_LeftKidney")) return OrganGroup::KidneyL;
  if (starts_with(n, "Organ_KidneyR") || starts_with(n, "Organ_RightKidney")) return OrganGroup::KidneyR;
  if (n == "Organ_Kidneys") return OrganGroup::Kidneys;
  if (n == "Organ_RenalVessels" || n == "Organ_UretersBladder") return OrganGroup::RenalShared;
  if (starts_with(n, "Organ_Adrenal")) return OrganGroup::Adrenal;
  if (starts_with(n, "Organ_Cerebr") || starts_with(n, "Organ_DeepBrain") || starts_with(n, "Organ_Meninges") || starts_with(n, "Organ_Brain")) return OrganGroup::Brain;
  if (n == "Organ_SpinalCord") return OrganGroup::SpinalCord;
  if (starts_with(n, "Organ_Endocrine")) return OrganGroup::Endocrine;
  if (starts_with(n, "Organ_Reproductive")) return OrganGroup::Reproductive;
  if (starts_with(n, "Organ_Lymph")) return OrganGroup::Lymphatic;
  return OrganGroup::Unknown;
}

bool is_enclosing_organ_sac(std::string_view n) noexcept {
  return n == "Organ_Pericardium" || n == "Organ_HeartPericardium" ||
         n == "Organ_ParietalPleura" || starts_with(n, "Organ_Meninges");
}

bool are_organ_parts_exempt(std::string_view a, OrganGroup ga, std::string_view b, OrganGroup gb) noexcept {
  if (a == b || (ga != OrganGroup::Unknown && ga == gb)) return true;
  auto sym = [&](OrganGroup x, OrganGroup y) noexcept { return (ga == x && gb == y) || (ga == y && gb == x); };
  return sym(OrganGroup::RespShared, OrganGroup::LungL) || sym(OrganGroup::RespShared, OrganGroup::LungR) ||
         sym(OrganGroup::GiShared, OrganGroup::UpperGI) || sym(OrganGroup::GiShared, OrganGroup::SmallIntestine) ||
         sym(OrganGroup::GiShared, OrganGroup::LargeIntestine) || sym(OrganGroup::RenalShared, OrganGroup::Kidneys) ||
         sym(OrganGroup::RenalShared, OrganGroup::KidneyL) || sym(OrganGroup::RenalShared, OrganGroup::KidneyR) ||
         sym(OrganGroup::Brain, OrganGroup::SpinalCord);
}

bool is_rib_cage_part(std::string_view n) noexcept {
  return starts_with(n, "Rib") || starts_with(n, "Sternum") || starts_with(n, "Manubrium") ||
         starts_with(n, "Xiphoid") || starts_with(n, "CostalCartilage");
}

bool is_skeletal_cage_bone(const ProceduralBoneMesh& pt) noexcept {
  const std::string_view n = pt.name;
  if (is_external_or_exempt_part(n, pt.material) || starts_with(n, "Organ_") || starts_with(n, "Muscles_") ||
      starts_with(n, "Adipose_") || starts_with(n, "Fascia_") || starts_with(n, "Vascular_") ||
      starts_with(n, "Nerves_") || starts_with(n, "Lymph_") || starts_with(n, "Ligaments_")) return false;
  if (is_rib_cage_part(n) || starts_with(n, "Pelvis") || n == "Sacrum" ||
      starts_with(n, "Coccyx") || starts_with(n, "PubicSymphysis") || starts_with(n, "Vertebra")) return true;
  return n.size() >= 2u && (n[0] == 'T' || n[0] == 'L') && n[1] >= '0' && n[1] <= '9' &&
         !contains_sv(n, "CaudaEquina") && !contains_sv(n, "Nerve");
}

inline bool aabb_overlaps(const V3& a0, const V3& a1, const V3& b0, const V3& b1) noexcept {
  return a0.x <= b1.x && a1.x >= b0.x && a0.y <= b1.y && a1.y >= b0.y && a0.z <= b1.z && a1.z >= b0.z;
}

float compute_mesh_volume_and_centroid(const ProceduralBoneMesh& m, V3& out_ctr, V3& out_bmin, V3& out_bmax, size_t& non_finite) noexcept {
  out_bmin = {1e9f, 1e9f, 1e9f}; out_bmax = {-1e9f, -1e9f, -1e9f}; out_ctr = {};
  const size_t nv = m.positions.size() / 3u;
  double sx = 0.0, sy = 0.0, sz = 0.0; size_t valid_v = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p = mesh_v3(m, i);
    if (!is_finite3(p)) { ++non_finite; continue; }
    out_bmin = {std::min(out_bmin.x, p.x), std::min(out_bmin.y, p.y), std::min(out_bmin.z, p.z)};
    out_bmax = {std::max(out_bmax.x, p.x), std::max(out_bmax.y, p.y), std::max(out_bmax.z, p.z)};
    sx += static_cast<double>(p.x); sy += static_cast<double>(p.y); sz += static_cast<double>(p.z); ++valid_v;
  }
  if (valid_v == 0u) return 0.0f;
  const double inv_v = 1.0 / static_cast<double>(valid_v);
  const V3 ref{static_cast<float>(sx * inv_v), static_cast<float>(sy * inv_v), static_cast<float>(sz * inv_v)};
  out_ctr = ref;
  double v6 = 0.0, cx6 = 0.0, cy6 = 0.0, cz6 = 0.0;
  for (size_t t = 0u; t + 2u < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 a = mesh_v3(m, i0) - ref, b = mesh_v3(m, i1) - ref, c = mesh_v3(m, i2) - ref;
    if (!is_finite3(a) || !is_finite3(b) || !is_finite3(c)) continue;
    const double dv6 = static_cast<double>(dot3(a, cross3(b, c)));
    v6 += dv6;
    cx6 += dv6 * static_cast<double>(a.x + b.x + c.x); cy6 += dv6 * static_cast<double>(a.y + b.y + c.y); cz6 += dv6 * static_cast<double>(a.z + b.z + c.z);
  }
  if (std::fabs(v6) > 1e-12) {
    const double inv4v = 1.0 / (4.0 * v6);
    out_ctr = {ref.x + static_cast<float>(cx6 * inv4v), ref.y + static_cast<float>(cy6 * inv4v), ref.z + static_cast<float>(cz6 * inv4v)};
  }
  return static_cast<float>(std::fabs(v6) / 6.0);
}

}  // namespace

const char* anatomical_layer_kind_name(AnatomicalLayerKind kind) noexcept {
  switch (kind) {
    case AnatomicalLayerKind::Bone: return "Bone";           case AnatomicalLayerKind::Cartilage: return "Cartilage";
    case AnatomicalLayerKind::Dentition: return "Dentition"; case AnatomicalLayerKind::Muscle: return "Muscle";
    case AnatomicalLayerKind::Ligament: return "Ligament";   case AnatomicalLayerKind::Fascia: return "Fascia";
    case AnatomicalLayerKind::Adipose: return "Adipose";     case AnatomicalLayerKind::Vessel: return "Vessel";
    case AnatomicalLayerKind::Nerve: return "Nerve";         case AnatomicalLayerKind::Lymphatic: return "Lymphatic";
    case AnatomicalLayerKind::Organ: return "Organ";         default: return "Other";
  }
}

void print_containment_report(const ContainmentAuditReport& report, const std::string& context_label, size_t max_lines) {
  if (!report.has_skin_envelope) return;
  if (report.clean_all) {
    std::printf("[CONTAINMENT OK] %-24s: 0 poke-throughs, 0 thin warnings (%zu parts, %zu verts, min_clr=%.2f mm)\n",
                context_label.c_str(), report.parts_audited, report.vertices_audited, report.global_min_clearance_mm);
    return;
  }
  const char* hdr = (report.error_part_count > 0u) ? "[CONTAINMENT ERROR]" : "[CONTAINMENT WARNING]";
  std::fprintf(stderr, "%s %-24s: %zu POKE-THROUGH parts (%zu verts, max=+%.2f mm) | %zu THIN-CLEARANCE parts (%zu verts, min=%.2f mm)\n",
               hdr, context_label.c_str(), report.error_part_count, report.total_poke_vertices,
               report.global_max_poke_mm, report.warning_part_count, report.total_thin_vertices, report.global_min_clearance_mm);
  const size_t n_show = std::min(max_lines, report.issues.size());
  for (size_t i = 0u; i < n_show; ++i) {
    const auto& iss = report.issues[i];
    std::fprintf(stderr, "  [%s] %-26s (%-9s) vs %-22s: poke_v=%4zu (max=+%.2f mm) thin_v=%4zu (min=%.2f mm) @ (%.3f, %.3f, %.3f)\n",
                 (iss.severity == ContainmentSeverity::PokeThroughError) ? "POKE" : "THIN", iss.part_name.c_str(),
                 anatomical_layer_kind_name(iss.layer_kind), iss.nearest_skin_part.c_str(), iss.poke_through_vertices,
                 iss.max_poke_mm, iss.thin_clearance_vertices, iss.min_clearance_mm,
                 iss.worst_pos_m[0], iss.worst_pos_m[1], iss.worst_pos_m[2]);
  }
  if (report.issues.size() > n_show) std::fprintf(stderr, "  ... (%zu additional containment issues omitted)\n", report.issues.size() - n_show);
}

ContainmentAuditReport audit_skin_containment(
    const ProceduralSkeleton& skel,
    const ContainmentAuditOptions& opt) {
  ContainmentAuditReport rep{};
  EnvelopeIndex env{};
  env.build(skel);
  rep.skin_parts_indexed = env.skin_parts;
  rep.skin_triangles_indexed = env.skin_tris;
  rep.has_skin_envelope = (env.skin_parts > 0u && env.skin_tris > 0u);
  if (!rep.has_skin_envelope) return rep;

  const float poke_tol_m = std::max(0.0f, opt.poke_tolerance_mm) * 0.001f;
  const float thin_warn_m = std::max(0.0f, opt.thin_warning_mm) * 0.001f;
  const AuditWorkPlan wp = build_audit_work(skel, env, opt);
  rep.parts_audited = wp.parts.size();
  rep.vertices_audited = wp.total_verts;

  struct alignas(64) AuditChunkOut {
    size_t poke_verts = 0u, thin_verts = 0u;
    size_t worst_skin_part_idx = std::numeric_limits<size_t>::max();
    float max_poke_mm = 0.0f, worst_sd_m = -999.0f;
    V3 worst_pos{}, worst_normal{0.0f, 0.0f, 1.0f};
  };
  std::vector<AuditChunkOut> chunks(wp.tasks.size());

  bs::parallel_for(0u, wp.order.size(), [&](size_t oi) {
    const size_t ti = wp.order[oi];
    const auto& tk = wp.tasks[ti];
    const auto& pt = skel.parts[wp.parts[tk.part_slot].part_idx];
    AuditChunkOut loc{};
    for (size_t i = tk.v_begin; i < tk.v_end; ++i) {
      const V3 p = mesh_v3(pt, i);
      if (!is_finite3(p) || vertex_outside_partial_skin_cuffs(p, env)) continue;
      const auto h = env.query_union(p);
      if (!h.found) continue;
      const float sd_m = h.signed_dist_m;  // > 0 outside skin, < 0 inside skin
      if (sd_m > poke_tol_m) {
        ++loc.poke_verts;
        loc.max_poke_mm = std::max(loc.max_poke_mm, sd_m * 1000.0f);
      } else if (sd_m > -thin_warn_m) {
        ++loc.thin_verts;
      }
      if (sd_m > loc.worst_sd_m) {
        loc.worst_sd_m = sd_m;
        loc.worst_pos = p;
        loc.worst_normal = h.skin_normal;
        loc.worst_skin_part_idx = h.skin_part_idx;
      }
    }
    chunks[ti] = loc;
  }, 1u);

  for (const auto& pr : wp.parts) {
    PartContainmentIssue iss{};
    iss.part_name = skel.parts[pr.part_idx].name;
    iss.layer_kind = pr.kind;
    iss.total_vertices = pr.nv;
    iss.min_clearance_mm = 999.0f;
    float worst_sd_m = -999.0f;
    for (size_t ti = pr.chunk_begin; ti < pr.chunk_end; ++ti) {
      const auto& c = chunks[ti];
      iss.poke_through_vertices += c.poke_verts;
      iss.thin_clearance_vertices += c.thin_verts;
      iss.max_poke_mm = std::max(iss.max_poke_mm, c.max_poke_mm);
      if (c.worst_sd_m > worst_sd_m) {
        worst_sd_m = c.worst_sd_m;
        iss.min_clearance_mm = -c.worst_sd_m * 1000.0f;
        iss.worst_pos_m = {c.worst_pos.x, c.worst_pos.y, c.worst_pos.z};
        iss.worst_skin_normal = {c.worst_normal.x, c.worst_normal.y, c.worst_normal.z};
        if (c.worst_skin_part_idx < skel.parts.size()) {
          iss.nearest_skin_part = skel.parts[c.worst_skin_part_idx].name;
        }
      }
    }
    rep.global_min_clearance_mm = std::min(rep.global_min_clearance_mm, iss.min_clearance_mm);
    if (iss.poke_through_vertices > 0u) {
      iss.severity = ContainmentSeverity::PokeThroughError;
      ++rep.error_part_count;
      rep.total_poke_vertices += iss.poke_through_vertices;
      rep.global_max_poke_mm = std::max(rep.global_max_poke_mm, iss.max_poke_mm);
      rep.issues.push_back(std::move(iss));
    } else if (iss.thin_clearance_vertices > 0u) {
      iss.severity = ContainmentSeverity::ThinClearanceWarning;
      ++rep.warning_part_count;
      rep.total_thin_vertices += iss.thin_clearance_vertices;
      rep.issues.push_back(std::move(iss));
    }
  }

  std::sort(rep.issues.begin(), rep.issues.end(), [](const PartContainmentIssue& a, const PartContainmentIssue& b) {
    if (a.severity != b.severity) return static_cast<uint8_t>(a.severity) > static_cast<uint8_t>(b.severity);
    if (a.max_poke_mm != b.max_poke_mm) return a.max_poke_mm > b.max_poke_mm;
    return a.min_clearance_mm < b.min_clearance_mm;
  });

  rep.clean_no_poke_through = (rep.error_part_count == 0u);
  rep.clean_all = (rep.error_part_count == 0u && rep.warning_part_count == 0u);
  if (opt.emit_console_warnings) {
    print_containment_report(rep, opt.context_label, opt.max_console_lines);
  }
  return rep;
}

ContainmentClearanceResult enforce_skin_containment_clearance(
    ProceduralSkeleton& skel,
    const ContainmentClearanceOptions& opt) {
  ContainmentClearanceResult out{};

  ContainmentAuditOptions aopt{};
  aopt.thin_warning_mm = std::min(1.8f, opt.target_soft_tissue_clearance_mm);
  aopt.check_bones_and_cartilage = true; aopt.check_dentition = true;
  aopt.check_muscles_and_ligaments = opt.check_muscles_and_ligaments;
  aopt.check_organs_vessels_nerves = opt.check_organs_vessels_nerves;
  aopt.allow_open_oral_aperture = opt.allow_open_oral_aperture;
  aopt.emit_console_warnings = opt.emit_console_warnings; aopt.max_console_lines = opt.max_console_lines;
  aopt.context_label = opt.context_label + " (RAW)";

  out.raw_before = audit_skin_containment(skel, aopt);
  if (!out.raw_before.has_skin_envelope || out.raw_before.clean_all) { out.resolved_after = out.raw_before; return out; }

  const float max_push_m = std::max(0.002f, opt.max_vertex_push_mm * 0.001f);
  const int passes = std::clamp(opt.max_passes, 1, 3);
  ProceduralBoneMesh *sat_tor = nullptr, *sat_lmb = nullptr, *skin_tor = nullptr, *skin_lmb = nullptr;
  for (auto& pt : skel.parts) {
    if (pt.name == "Adipose_TorsoSubcutaneous") sat_tor = &pt;
    else if (pt.name == "Adipose_LimbsGluteal") sat_lmb = &pt;
    else if (pt.name == "Skin_IntegumentTorso") skin_tor = &pt;
    else if (pt.name == "Skin_IntegumentLimbs") skin_lmb = &pt;
  }
  std::vector<uint8_t> ever_adjusted_part(skel.parts.size(), 0u);
  std::vector<std::vector<float>> total_push_per_part(skel.parts.size());
  for (size_t pi = 0u; pi < skel.parts.size(); ++pi)
    if (skin_group_for_part(skel.parts[pi].name) >= 0) total_push_per_part[pi].assign(skel.parts[pi].positions.size() / 3u, 0.0f);

  for (int pass = 0; pass < passes; ++pass) {
    EnvelopeIndex env{};
    env.build(skel);
    if (env.skin_parts == 0u || env.skin_tris == 0u) break;

    // Build flat 3D CSR spatial grid of skin VERTICES per skin part for fast C2 Wendland radial splatting
    struct SkinVertGrid {
      size_t part_idx = 0u;
      int group_id = -1, ox = 0, oy = 0, oz = 0, nx = 0, ny = 0, nz = 0;
      float radius_m = 0.024f, cell_h = 0.024f, inv_h = 41.6f;
      std::vector<uint32_t> voff, vidx;
      std::vector<float> push_m;
      std::unique_ptr<std::atomic<uint32_t>[]> push_bits;
    };
    std::vector<SkinVertGrid> sgrids;
    std::vector<size_t> part_to_sg(skel.parts.size(), std::numeric_limits<size_t>::max());
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      const int g = skin_group_for_part(skel.parts[pi].name);
      if (g < 0 || skel.parts[pi].positions.empty()) continue;
      SkinVertGrid sg{};
      sg.part_idx = pi;
      sg.group_id = g;
      sg.radius_m = (g == 0) ? (opt.body_smooth_radius_mm * 0.001f)
                             : ((g == 1) ? (opt.head_smooth_radius_mm * 0.001f)
                                         : (opt.extremity_smooth_radius_mm * 0.001f));
      sg.cell_h = std::max(0.006f, sg.radius_m);
      part_to_sg[pi] = sgrids.size();
      sgrids.push_back(std::move(sg));
    }
    bs::parallel_for(0u, sgrids.size(), [&](size_t si) {
      auto& sg = sgrids[si];
      const auto& pt = skel.parts[sg.part_idx];
      const size_t nv = pt.positions.size() / 3u;
      sg.push_m.assign(nv, 0.0f);
      sg.push_bits = std::make_unique<std::atomic<uint32_t>[]>(nv);
      V3 b0{1e9f, 1e9f, 1e9f}, b1{-1e9f, -1e9f, -1e9f};
      bool any_v = false;
      for (size_t vi = 0u; vi < nv; ++vi) {
        sg.push_bits[vi].store(0u, std::memory_order_relaxed);
        const V3 p = mesh_v3(pt, vi);
        if (!is_finite3(p)) continue;
        b0 = {std::min(b0.x, p.x), std::min(b0.y, p.y), std::min(b0.z, p.z)};
        b1 = {std::max(b1.x, p.x), std::max(b1.y, p.y), std::max(b1.z, p.z)};
        any_v = true;
      }
      if (!any_v) return;
      auto setup = [&]() -> int64_t {
        sg.inv_h = 1.0f / sg.cell_h;
        sg.ox = static_cast<int>(std::floor(b0.x * sg.inv_h)); sg.oy = static_cast<int>(std::floor(b0.y * sg.inv_h)); sg.oz = static_cast<int>(std::floor(b0.z * sg.inv_h));
        sg.nx = std::max(1, static_cast<int>(std::floor(b1.x * sg.inv_h)) - sg.ox + 1);
        sg.ny = std::max(1, static_cast<int>(std::floor(b1.y * sg.inv_h)) - sg.oy + 1);
        sg.nz = std::max(1, static_cast<int>(std::floor(b1.z * sg.inv_h)) - sg.oz + 1);
        return static_cast<int64_t>(sg.nx) * static_cast<int64_t>(sg.ny) * static_cast<int64_t>(sg.nz);
      };
      while (setup() > 800000LL) sg.cell_h *= 1.5f;
      const size_t nc = static_cast<size_t>(sg.nx) * static_cast<size_t>(sg.ny) * static_cast<size_t>(sg.nz);
      sg.voff.assign(nc + 1u, 0u);
      auto vcell = [&](const V3& p) noexcept -> size_t {
        const int ix = std::clamp(static_cast<int>(std::floor(p.x * sg.inv_h)) - sg.ox, 0, sg.nx - 1),
                  iy = std::clamp(static_cast<int>(std::floor(p.y * sg.inv_h)) - sg.oy, 0, sg.ny - 1),
                  iz = std::clamp(static_cast<int>(std::floor(p.z * sg.inv_h)) - sg.oz, 0, sg.nz - 1);
        return (static_cast<size_t>(ix) * static_cast<size_t>(sg.ny) + static_cast<size_t>(iy)) * static_cast<size_t>(sg.nz) + static_cast<size_t>(iz);
      };
      for (size_t vi = 0u; vi < nv; ++vi) if (const V3 p = mesh_v3(pt, vi); is_finite3(p)) ++sg.voff[vcell(p) + 1u];
      for (size_t ci = 0u; ci < nc; ++ci) sg.voff[ci + 1u] += sg.voff[ci];
      sg.vidx.resize(sg.voff[nc]);
      std::vector<uint32_t> cur(sg.voff.begin(), sg.voff.begin() + static_cast<ptrdiff_t>(nc));
      for (size_t vi = 0u; vi < nv; ++vi) if (const V3 p = mesh_v3(pt, vi); is_finite3(p)) sg.vidx[cur[vcell(p)]++] = static_cast<uint32_t>(vi);
    }, 1u);

    const AuditWorkPlan wp = build_audit_work(skel, env, aopt);
    const float pass_gain = (pass == 0) ? 1.06f : 1.04f;
    bs::parallel_for(0u, wp.order.size(), [&](size_t oi) {
      const auto& tk = wp.tasks[wp.order[oi]];
      const auto& pr = wp.parts[tk.part_slot];
      const auto& pt = skel.parts[pr.part_idx];
      const bool is_rigid = (pr.kind == AnatomicalLayerKind::Bone ||
                             pr.kind == AnatomicalLayerKind::Cartilage ||
                             pr.kind == AnatomicalLayerKind::Dentition);
      const float target_m = (is_rigid ? opt.target_bone_clearance_mm : opt.target_soft_tissue_clearance_mm) * 0.001f;
      for (size_t i = tk.v_begin; i < tk.v_end; ++i) {
        const V3 p = mesh_v3(pt, i);
        if (!is_finite3(p) || vertex_outside_partial_skin_cuffs(p, env)) continue;

        const auto h = env.query_union(p);
        // Only apply local conformal splatting for genuine near-surface breaches (<= max safe_r 36 mm) --
        // never distort unrelated skin toward a far-outside detached fallback coordinate!
        if (!h.found || h.signed_dist_m <= -target_m || h.abs_dist_m > 0.0365f) continue;
        if (h.skin_part_idx >= part_to_sg.size()) continue;
        const size_t sg_idx = part_to_sg[h.skin_part_idx];
        if (sg_idx == std::numeric_limits<size_t>::max()) continue;

        auto& sg = sgrids[sg_idx];
        if (sg.nx <= 0) continue;
        const auto& smesh = skel.parts[sg.part_idx];
        const bool has_n = (smesh.normals.size() == smesh.positions.size());
        const float need_m = std::min(max_push_m, (h.signed_dist_m + target_m) * pass_gain);
        if (need_m <= 1e-5f) continue;

        const V3 q = h.closest_pt, push_dir = norm3(h.skin_normal);
        const float inv_r = 1.0f / sg.radius_m;
        const int lx = static_cast<int>(std::floor(q.x * sg.inv_h)) - sg.ox,
                  ly = static_cast<int>(std::floor(q.y * sg.inv_h)) - sg.oy,
                  lz = static_cast<int>(std::floor(q.z * sg.inv_h)) - sg.oz;
        const int ix0 = std::max(0, lx - 1), ix1 = std::min(sg.nx - 1, lx + 1);
        const int iy0 = std::max(0, ly - 1), iy1 = std::min(sg.ny - 1, ly + 1);
        const int iz0 = std::max(0, lz - 1), iz1 = std::min(sg.nz - 1, lz + 1);
        for (int ix = ix0; ix <= ix1; ++ix) {
          for (int iy = iy0; iy <= iy1; ++iy) {
            const size_t row = (static_cast<size_t>(ix) * static_cast<size_t>(sg.ny) + static_cast<size_t>(iy)) * static_cast<size_t>(sg.nz);
            for (int iz = iz0; iz <= iz1; ++iz) {
              const size_t ci = row + static_cast<size_t>(iz);
              for (uint32_t k = sg.voff[ci], ke = sg.voff[ci + 1u]; k < ke; ++k) {
                const uint32_t vi = sg.vidx[k];
                const float d = len3(mesh_v3(smesh, vi) - q);
                if (d >= sg.radius_m) continue;
                float align = 1.0f;
                if (has_n) {
                  align = clamp01((dot3(norm3(mesh_n3(smesh, vi)), push_dir) - 0.15f) / 0.85f);
                  if (align <= 0.01f) continue;
                }
                const float w = wendland_c2(d * inv_r) * align;
                atomic_max_pos_f(sg.push_bits[vi], need_m * w);
              }
            }
          }
        }
      }
    }, 1u);

    bool any_splat = false;
    for (auto& sg : sgrids) {
      for (size_t vi = 0u; vi < sg.push_m.size(); ++vi) {
        const uint32_t bits = sg.push_bits[vi].load(std::memory_order_relaxed);
        if (bits != 0u) {
          sg.push_m[vi] = std::bit_cast<float>(bits);
          any_splat = true;
        }
      }
    }
    if (!any_splat) break;

    // Weld torso/limb seam push values so the torso-to-limb skin boundary never cracks!
    std::unordered_map<int64_t, float> seam_push;
    for (const auto& sg : sgrids) {
      if (sg.group_id != 0) continue;
      const auto& sm = skel.parts[sg.part_idx];
      const size_t nv = sm.positions.size() / 3u;
      for (size_t vi = 0u; vi < nv; ++vi) {
        if (sg.push_m[vi] <= 0.0f) continue;
        const int64_t k = quant_seam_key(mesh_v3(sm, vi));
        auto it = seam_push.find(k);
        if (it == seam_push.end() || sg.push_m[vi] > it->second) seam_push[k] = sg.push_m[vi];
      }
    }
    auto apply_seam_push = [&](SkinVertGrid& sg) {
      if (sg.group_id != 0 || seam_push.empty()) return;
      const auto& sm = skel.parts[sg.part_idx];
      bs::parallel_for(0u, sm.positions.size() / 3u, [&](size_t vi) {
        const auto it = seam_push.find(quant_seam_key(mesh_v3(sm, vi)));
        if (it != seam_push.end()) sg.push_m[vi] = std::max(sg.push_m[vi], it->second);
      }, 512u);
    };
    for (auto& sg : sgrids) apply_seam_push(sg);

    // Apply C1/C2 Laplacian smoothing of displacement field & displace vertices cleanly along outward normals
    const int smooth_iters = std::max(0, opt.laplacian_smooth_iters);
    for (auto& sg : sgrids) {
      auto& sm = skel.parts[sg.part_idx];
      const size_t nv = sm.positions.size() / 3u;
      if (nv == 0u || sm.normals.size() != sm.positions.size()) continue;
      if (smooth_iters > 0 && sm.indices.size() >= 3u) {
        std::vector<uint32_t> off(nv + 1u, 0u);
        for (size_t t = 0u; t + 2u < sm.indices.size(); t += 3u) {
          const uint32_t i0 = sm.indices[t], i1 = sm.indices[t + 1u], i2 = sm.indices[t + 2u];
          if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
          ++off[i0 + 1u]; ++off[i1 + 1u]; ++off[i2 + 1u];
        }
        for (size_t vi = 0u; vi < nv; ++vi) off[vi + 1u] += off[vi];
        std::vector<std::array<uint32_t, 2>> adj(off[nv]);
        std::vector<uint32_t> cur(off.begin(), off.begin() + static_cast<ptrdiff_t>(nv));
        for (size_t t = 0u; t + 2u < sm.indices.size(); t += 3u) {
          const uint32_t i0 = sm.indices[t], i1 = sm.indices[t + 1u], i2 = sm.indices[t + 2u];
          if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
          adj[cur[i0]++] = {i1, i2}; adj[cur[i1]++] = {i0, i2}; adj[cur[i2]++] = {i0, i1};
        }
        std::vector<float> next_push(nv, 0.0f);
        for (int it = 0; it < smooth_iters; ++it) {
          bs::parallel_for(0u, nv, [&](size_t vi) {
            const uint32_t b = off[vi], e = off[vi + 1u];
            if (b == e) { next_push[vi] = sg.push_m[vi]; return; }
            float s = 0.0f;
            for (uint32_t k = b; k < e; ++k) s += sg.push_m[adj[k][0]] + sg.push_m[adj[k][1]];
            const float avg = s / static_cast<float>((e - b) * 2u);
            // Preserve local clearance peaks while feathering skirts smoothly!
            next_push[vi] = std::max(sg.push_m[vi] * 0.90f, 0.55f * sg.push_m[vi] + 0.45f * avg);
          }, 512u);
          sg.push_m.swap(next_push);
        }
      }

      // Re-weld torso/limb seams after smoothing so shared boundary vertices stay bit-exact!
      apply_seam_push(sg);

      ProceduralBoneMesh* sat_match = nullptr;
      if (opt.also_update_underlying_sat) {
        if (&sm == skin_tor && sat_tor && sat_tor->positions.size() == sm.positions.size()) sat_match = sat_tor;
        if (&sm == skin_lmb && sat_lmb && sat_lmb->positions.size() == sm.positions.size()) sat_match = sat_lmb;
      }

      auto& total_push = total_push_per_part[sg.part_idx];
      std::atomic<uint8_t> part_modified{0u};
      bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
        bool mod = false;
        for (size_t vi = vb; vi < ve; ++vi) {
          const float rem_cap = std::max(0.0f, max_push_m - total_push[vi]);
          const float dp = std::min(sg.push_m[vi], rem_cap);
          if (dp <= 1e-6f) continue;
          const V3 n = norm3(mesh_n3(sm, vi));
          const V3 p_sk_old = mesh_v3(sm, vi), p_sk_new = p_sk_old + n * dp;
          if (sat_match) {
            const V3 p_sat_old = mesh_v3(*sat_match, vi), d_orig = p_sk_old - p_sat_old;
            V3 p_sat_new = p_sat_old + n * (dp * 0.85f);
            // Preserve >= original dermal thickness so sharp geriatric creases never compress Skin-to-SAT clearance!
            if (len2_3(p_sk_new - p_sat_new) < len2_3(d_orig)) p_sat_new = p_sk_new - d_orig;
            set_v3(sat_match->positions, vi, p_sat_new);
          }
          set_v3(sm.positions, vi, p_sk_new);
          total_push[vi] += dp;
          mod = true;
        }
        if (mod) part_modified.store(1u, std::memory_order_relaxed);
      }, 512u);
      if (part_modified.load(std::memory_order_relaxed) != 0u) {
        recompute_smooth_normals(sm);
        if (sat_match) recompute_smooth_normals(*sat_match);
        ever_adjusted_part[sg.part_idx] = 1u;
      }
    }

    if (skin_tor && skin_lmb) unify_torso_limb_seam_normals(skin_tor, skin_lmb);
    if (sat_tor && sat_lmb && opt.also_update_underlying_sat) unify_torso_limb_seam_normals(sat_tor, sat_lmb);
  }

    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      if (!ever_adjusted_part[pi]) continue;
      for (float p_m : total_push_per_part[pi])
        if (p_m > 1e-5f) { ++out.skin_vertices_adjusted; out.max_skin_push_mm = std::max(out.max_skin_push_mm, p_m * 1000.0f); }
    }

  aopt.context_label = opt.context_label + " (RESOLVED)";
  out.resolved_after = audit_skin_containment(skel, aopt);
  if (opt.emit_console_warnings) {
    std::printf("[CONTAINMENT SOLVER] %-20s: raw(err=%zu, warn=%zu, max=+%.2f mm) -> resolved(err=%zu, warn=%zu, max=+%.2f mm) | adjusted %zu skin verts (max push=%.2f mm)\n",
                opt.context_label.c_str(),
                out.raw_before.error_part_count, out.raw_before.warning_part_count, out.raw_before.global_max_poke_mm,
                out.resolved_after.error_part_count, out.resolved_after.warning_part_count, out.resolved_after.global_max_poke_mm,
                out.skin_vertices_adjusted, out.max_skin_push_mm);
  }
  return out;
}

InternalOrganPackingAuditReport audit_internal_organ_packing(
    const ProceduralSkeleton& skel,
    const InternalOrganPackingAuditOptions& opt) {
  InternalOrganPackingAuditReport rep{};
  const float tol_m = std::max(0.0f, opt.overlap_tolerance_mm) * 0.001f;
  size_t non_finite = 0u;

  struct OrganEntry {
    size_t part_idx = 0u;
    OrganGroup group = OrganGroup::Unknown;
    bool is_sac = false, is_cns = false, grid_built = false;
    float vol_m3 = 0.0f;
    V3 ctr{}, bmin{}, bmax{};
    SkinShellGrid grid{};
  };

  std::vector<OrganEntry> organs;
  std::array<bool, 32> group_has_solid{};
  for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
    const auto& pt = skel.parts[pi];
    if (!starts_with(pt.name, "Organ_") || pt.positions.empty() || pt.indices.size() < 3u) continue;
    OrganEntry oe{};
    oe.part_idx = pi; oe.group = classify_organ_group(pt.name);
    oe.is_sac = is_enclosing_organ_sac(pt.name);
    oe.is_cns = (oe.group == OrganGroup::Brain || oe.group == OrganGroup::SpinalCord);
    const size_t gi = static_cast<size_t>(oe.group);
    if (!oe.is_sac && gi < group_has_solid.size()) group_has_solid[gi] = true;
    organs.push_back(std::move(oe));
  }
  std::vector<size_t> org_nf(organs.size(), 0u);
  bs::parallel_for(0u, organs.size(), [&](size_t oi) {
    auto& oe = organs[oi];
    oe.vol_m3 = compute_mesh_volume_and_centroid(skel.parts[oe.part_idx], oe.ctr, oe.bmin, oe.bmax, org_nf[oi]);
  }, 1u);
  for (size_t nf : org_nf) non_finite += nf;
  rep.organs_audited = organs.size();

  double total_vol_m3 = 0.0;
  for (const auto& oe : organs) {
    const size_t gi = static_cast<size_t>(oe.group);
    if (!(oe.is_sac && gi < group_has_solid.size() && group_has_solid[gi])) total_vol_m3 += static_cast<double>(oe.vol_m3);
  }
  rep.total_visceral_volume_liters = static_cast<float>(total_vol_m3 * 1000.0);

  // Pre-build grids in parallel for all organs participating in any AABB-overlapping pair.
  std::vector<std::pair<size_t, size_t>> ov_pairs;
  std::vector<uint8_t> need_grid(organs.size(), 0u);
  for (size_t i = 0u; i < organs.size(); ++i) {
    for (size_t j = i + 1u; j < organs.size(); ++j) {
      const auto& pt_a = skel.parts[organs[i].part_idx];
      const auto& pt_b = skel.parts[organs[j].part_idx];
      if (are_organ_parts_exempt(pt_a.name, organs[i].group, pt_b.name, organs[j].group)) continue;
      ++rep.organ_pairs_checked;
      if (!aabb_overlaps(organs[i].bmin, organs[i].bmax, organs[j].bmin, organs[j].bmax)) continue;
      ov_pairs.emplace_back(i, j);
      need_grid[i] = 1u; need_grid[j] = 1u;
    }
  }
  bs::parallel_for(0u, organs.size(), [&](size_t oi) {
    if (!need_grid[oi]) return;
    auto& oe = organs[oi];
    oe.grid_built = true;
    if (oe.vol_m3 <= 1e-8f) return;
    const V3 ext = oe.bmax - oe.bmin;
    oe.grid.build_parts(skel, {oe.part_idx}, std::clamp(std::max({ext.x, ext.y, ext.z}) * 0.10f, 0.006f, 0.022f));
  }, 1u);

  auto check_verts_in_grid = [&](const ProceduralBoneMesh& src, const SkinShellGrid& dst, int min_votes,
                                 size_t& hit_verts, float& max_d_m) {
    if (!dst.present) return;
    const size_t nv = src.positions.size() / 3u;
    std::atomic<size_t> a_hits{0u};
    std::atomic<uint32_t> a_max{0u};
    bs::parallel_for_range(0u, nv, [&](size_t vb, size_t ve) {
      size_t lh = 0u; float lm = 0.0f;
      for (size_t vi = vb; vi < ve; ++vi) {
        const V3 p = mesh_v3(src, vi);
        if (!is_finite3(p)) continue;
        const float d_m = dst.query_inside_depth_m(p, tol_m, min_votes);
        if (d_m > 0.0f) { ++lh; lm = std::max(lm, d_m); }
      }
      if (lh > 0u) { a_hits.fetch_add(lh, std::memory_order_relaxed); atomic_max_pos_f(a_max, lm); }
    }, 256u);
    hit_verts += a_hits.load(std::memory_order_relaxed);
    max_d_m = std::max(max_d_m, std::bit_cast<float>(a_max.load(std::memory_order_relaxed)));
  };

  // 1. Inter-organ 3D interpenetration audit (exempting intra-organ sub-parts).
  for (const auto& [i, j] : ov_pairs) {
    const auto& pt_a = skel.parts[organs[i].part_idx];
    const auto& pt_b = skel.parts[organs[j].part_idx];
    size_t pair_verts = 0u; float pair_max_m = 0.0f;
    check_verts_in_grid(pt_a, organs[j].grid, 3, pair_verts, pair_max_m);
    check_verts_in_grid(pt_b, organs[i].grid, 3, pair_verts, pair_max_m);
    if (pair_verts > 0u) {
      const float depth_mm = pair_max_m * 1000.0f;
      ++rep.organ_organ_overlap_pairs;
      rep.organ_organ_overlap_verts += pair_verts;
      rep.max_organ_overlap_mm = std::max(rep.max_organ_overlap_mm, depth_mm);
      rep.top_overlaps.push_back({pt_a.name, pt_b.name, pair_verts, depth_mm});
    }
  }
  std::sort(rep.top_overlaps.begin(), rep.top_overlaps.end(),
            [](const OrganOverlapRecord& a, const OrganOverlapRecord& b) {
              return (a.max_depth_mm != b.max_depth_mm) ? (a.max_depth_mm > b.max_depth_mm)
                                                        : (a.overlap_verts > b.overlap_verts);
            });
  if (rep.top_overlaps.size() > 16u) rep.top_overlaps.resize(16u);

  // 2. Organ-to-skeletal-cage cortical intrusion audit (ribs, sternum, spine, pelvis).
  if (opt.check_organ_bone && !organs.empty()) {
    std::vector<size_t> cage_bones;
    for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
      const auto& pt = skel.parts[pi];
      if (!pt.positions.empty() && pt.indices.size() >= 3u && is_skeletal_cage_bone(pt)) cage_bones.push_back(pi);
    }
    if (!cage_bones.empty()) {
      SkinShellGrid bone_grid{};
      bone_grid.build_parts(skel, cage_bones, 0.012f);
      float max_bone_m = 0.0f;
      for (const auto& oe : organs) {
        if (!oe.is_cns && aabb_overlaps(oe.bmin, oe.bmax, bone_grid.bmin, bone_grid.bmax)) {
          check_verts_in_grid(skel.parts[oe.part_idx], bone_grid, 2, rep.organ_bone_overlap_verts, max_bone_m);
        }
      }
      rep.max_organ_bone_overlap_mm = max_bone_m * 1000.0f;
    }
  }

  // 3. Cavity centering symmetry & rib/viscera dermal clearances inside live outer skin envelope.
  if (opt.check_cavity_centering) {
    const ProceduralBoneMesh* skin_tor = nullptr;
    for (const auto& pt : skel.parts)
      if (pt.name == "Skin_IntegumentTorso" && !pt.positions.empty() && pt.indices.size() >= 3u) { skin_tor = &pt; break; }
    double ox_w = 0.0, oz_w = 0.0, ow_sum = 0.0;
    float org_y0 = 1e9f, org_y1 = -1e9f;
    for (const auto& oe : organs) {
      if (oe.is_cns || oe.is_sac) continue;
      const double w = (oe.vol_m3 > 1e-8f) ? static_cast<double>(oe.vol_m3) : 1e-6;
      ox_w += static_cast<double>(oe.ctr.x) * w; oz_w += static_cast<double>(oe.ctr.z) * w; ow_sum += w;
      org_y0 = std::min(org_y0, oe.bmin.y); org_y1 = std::max(org_y1, oe.bmax.y);
    }
    if (skin_tor && ow_sum > 0.0) {
      const float org_cx = static_cast<float>(ox_w / ow_sum), org_cz = static_cast<float>(oz_w / ow_sum);
      const size_t snv = skin_tor->positions.size() / 3u;
      auto skin_xz_center = [&](bool clamp_y, float& sx, float& sz) -> bool {
        double ax = 0.0, az = 0.0, asum = 0.0;
        for (size_t t = 0u; t + 2u < skin_tor->indices.size(); t += 3u) {
          const uint32_t i0 = skin_tor->indices[t], i1 = skin_tor->indices[t + 1u], i2 = skin_tor->indices[t + 2u];
          if (i0 >= snv || i1 >= snv || i2 >= snv) continue;
          const V3 p0 = mesh_v3(*skin_tor, i0), p1 = mesh_v3(*skin_tor, i1), p2 = mesh_v3(*skin_tor, i2);
          const V3 tc = (p0 + p1 + p2) * (1.0f / 3.0f);
          if (clamp_y && (tc.y < org_y0 || tc.y > org_y1)) continue;
          const double w = static_cast<double>(len3(cross3(p1 - p0, p2 - p0)));
          if (w <= 1e-12 || !std::isfinite(w)) continue;
          ax += static_cast<double>(tc.x) * w; az += static_cast<double>(tc.z) * w; asum += w;
        }
        if (asum <= 1e-9) return false;
        sx = static_cast<float>(ax / asum); sz = static_cast<float>(az / asum);
        return true;
      };
      float sk_cx = 0.0f, sk_cz = 0.0f;
      if (skin_xz_center(true, sk_cx, sk_cz) || skin_xz_center(false, sk_cx, sk_cz)) {
        rep.cavity_center_offset_mm = std::hypot(org_cx - sk_cx, org_cz - sk_cz) * 1000.0f;
      }
    }

    EnvelopeIndex env{};
    env.build(skel);
    if (env.skin_parts > 0u && env.skin_tris > 0u) {
      auto min_part_clr = [&](const ProceduralBoneMesh& pt, float& cur_min) {
        const size_t nv = pt.positions.size() / 3u;
        if (nv == 0u) return;
        const size_t nb = (nv + 255u) / 256u;
        std::vector<float> bmin_v(nb, cur_min);
        bs::parallel_for(0u, nb, [&](size_t bi) {
          const size_t vb = bi * 256u, ve = std::min(nv, vb + 256u);
          float lm = cur_min;
          for (size_t vi = vb; vi < ve; ++vi) {
            const V3 p = mesh_v3(pt, vi);
            if (!is_finite3(p) || vertex_outside_partial_skin_cuffs(p, env)) continue;
            if (const auto h = env.query_union(p); h.found) lm = std::min(lm, -h.signed_dist_m * 1000.0f);
          }
          bmin_v[bi] = lm;
        }, 1u);
        for (float v : bmin_v) cur_min = std::min(cur_min, v);
      };
      for (const auto& oe : organs) {
        const auto& pt = skel.parts[oe.part_idx];
        if (env.groups[1].present || !part_is_cranial_head(pt.name)) {
          min_part_clr(pt, rep.min_viscera_skin_clearance_mm);
        }
      }
      for (const auto& pt : skel.parts) {
        if (!pt.positions.empty() && is_rib_cage_part(pt.name)) min_part_clr(pt, rep.min_rib_skin_clearance_mm);
      }
    }
  }

  rep.valid = (non_finite == 0u);
  if (opt.emit_console_report) {
    std::printf(
        "[ORGAN PACKING] organs=%zu pairs=%zu overlap_pairs=%zu overlap_verts=%zu max_overlap=%.2f mm | "
        "bone_verts=%zu max_bone=%.2f mm | center_off=%.2f mm | min_clr(rib=%.2f, visc=%.2f mm) | vol=%.2f L\n",
        rep.organs_audited, rep.organ_pairs_checked, rep.organ_organ_overlap_pairs,
        rep.organ_organ_overlap_verts, rep.max_organ_overlap_mm, rep.organ_bone_overlap_verts,
        rep.max_organ_bone_overlap_mm, rep.cavity_center_offset_mm, rep.min_rib_skin_clearance_mm,
        rep.min_viscera_skin_clearance_mm, rep.total_visceral_volume_liters);
    const size_t n_show = std::min<size_t>(8u, rep.top_overlaps.size());
    for (size_t i = 0u; i < n_show; ++i) {
      const auto& ov = rep.top_overlaps[i];
      std::printf("  [OVERLAP] %-26s <-> %-26s: verts=%4zu max=%.2f mm\n",
                  ov.organ_a.c_str(), ov.organ_b.c_str(), ov.overlap_verts, ov.max_depth_mm);
    }
  }
  return rep;
}

}  // namespace bs::anatomy
