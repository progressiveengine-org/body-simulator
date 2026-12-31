// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Volumetric Shell-to-Internal-Anatomy Adaptation Engine Implementation (`bs_core`, C++26).
 */
#include "anatomy/volumetric_shell_adapter.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "anatomy/containment_audit.h"
#include "anatomy/visceral_packing_solver.h"
#include "anatomy/volumetric_cavity_warp.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace {

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : V3{0.0f, 0.0f, 1.0f};
}

inline bool starts_with(std::string_view s, std::string_view pfx) noexcept {
  return s.size() >= pfx.size() && s.substr(0u, pfx.size()) == pfx;
}
inline bool contains_sv(std::string_view s, std::string_view sub) noexcept {
  return s.find(sub) != std::string_view::npos;
}

inline int64_t cell_key(int ix, int iy, int iz) noexcept {
  const int64_t kx = static_cast<int64_t>(ix + 100000);
  const int64_t ky = static_cast<int64_t>(iy + 100000);
  const int64_t kz = static_cast<int64_t>(iz + 100000);
  return ((kx & 0x1FFFFFLL) << 42) | ((ky & 0x1FFFFFLL) << 21) | (kz & 0x1FFFFFLL);
}

int skin_group_for_part(std::string_view name) noexcept {
  if (name == "Skin_IntegumentTorso" || name == "Skin_IntegumentLimbs") return 0;
  if (name == "Skin_HeadFace") return 1;
  if (name == "Skin_Hands") return 2;
  if (name == "Skin_Feet") return 3;
  return -1;
}

bool is_external_or_exempt(std::string_view name, BoneMaterialKind mat) noexcept {
  if (starts_with(name, "Skin_") || starts_with(name, "Hair_") || starts_with(name, "Clothing_") ||
      starts_with(name, "Cloth_") || starts_with(name, "Gear_") || starts_with(name, "Prop_") ||
      starts_with(name, "Eyes_") || starts_with(name, "Modesty_") || starts_with(name, "Tears_") ||
      starts_with(name, "Lacrimal_Tear") || starts_with(name, "Nail")) {
    return true;
  }
  const uint32_t m = static_cast<uint32_t>(mat);
  if (m == static_cast<uint32_t>(BoneMaterialKind::HumanSkin) ||
      m == static_cast<uint32_t>(BoneMaterialKind::ScleraCornea) ||
      m == static_cast<uint32_t>(BoneMaterialKind::IrisBlue) ||
      m == static_cast<uint32_t>(BoneMaterialKind::KeratinNail) ||
      m == static_cast<uint32_t>(BoneMaterialKind::ModestyGarment) ||
      (m >= static_cast<uint32_t>(BoneMaterialKind::HairStrand) &&
       m <= static_cast<uint32_t>(BoneMaterialKind::CorneaRefractiveDome))) {
    return true;
  }
  return false;
}

AnatomicalLayerKind classify_layer(const ProceduralBoneMesh& pt) noexcept {
  const std::string_view n = pt.name;
  if (starts_with(n, "Muscles_")) return AnatomicalLayerKind::Muscle;
  if (starts_with(n, "Ligaments_")) return AnatomicalLayerKind::Ligament;
  if (starts_with(n, "Fascia_")) return AnatomicalLayerKind::Fascia;
  if (starts_with(n, "Adipose_")) return AnatomicalLayerKind::Adipose;
  if (starts_with(n, "Vascular_")) return AnatomicalLayerKind::Vessel;
  if (starts_with(n, "Nerves_")) return AnatomicalLayerKind::Nerve;
  if (starts_with(n, "Lymph_")) return AnatomicalLayerKind::Lymphatic;
  if (starts_with(n, "Organ_") || starts_with(n, "Oral_") || starts_with(n, "Lacrimal_") ||
      starts_with(n, "Pharynx_") || starts_with(n, "Larynx_")) {
    return AnatomicalLayerKind::Organ;
  }
  if (starts_with(n, "UpperDentition") || starts_with(n, "LowerDentition") ||
      starts_with(n, "Teeth") || starts_with(n, "Tooth") ||
      pt.material == BoneMaterialKind::DentalEnamel || pt.material == BoneMaterialKind::DentalDentin) {
    return AnatomicalLayerKind::Dentition;
  }
  if (starts_with(n, "CostalCartilage") || starts_with(n, "IntervertebralDisc") ||
      starts_with(n, "PubicSymphysis") || starts_with(n, "Menisc") || starts_with(n, "Labr") ||
      starts_with(n, "Auricle_") || starts_with(n, "Nasal_") ||
      pt.material == BoneMaterialKind::CostalCartilage ||
      pt.material == BoneMaterialKind::IntervertebralDisc ||
      pt.material == BoneMaterialKind::ArticularCartilage) {
    return AnatomicalLayerKind::Cartilage;
  }
  if (pt.material == BoneMaterialKind::CorticalBone || pt.material == BoneMaterialKind::PubicSymphysis) {
    return AnatomicalLayerKind::Bone;
  }
  return AnatomicalLayerKind::Other;
}

bool part_is_cranial_head(std::string_view n) noexcept {
  return n == "Head" || n == "Jaw" || n == "Mandible" || n == "Cranium" || n == "cranium_mandible" ||
         n == "Hyoid" || n == "C1" || n == "C2" ||
         starts_with(n, "Frontal") || starts_with(n, "Parietal") || starts_with(n, "Temporal") ||
         starts_with(n, "Occipital") || starts_with(n, "Sphenoid") || starts_with(n, "Ethmoid") ||
         starts_with(n, "Maxilla") || starts_with(n, "Zygomatic") || starts_with(n, "Nasal") ||
         starts_with(n, "Lacrimal") || starts_with(n, "Vomer") || starts_with(n, "Palatine") ||
         starts_with(n, "UpperDentition") || starts_with(n, "LowerDentition") ||
         starts_with(n, "Tooth") || starts_with(n, "Teeth") ||
         starts_with(n, "Oral_") || starts_with(n, "Auricle_") ||
         starts_with(n, "Pharynx_") || starts_with(n, "Larynx_") ||
         n == "Adipose_FacialPads" || n == "Muscles_HeadNeck" ||
         starts_with(n, "Organ_Cerebr") || starts_with(n, "Organ_DeepBrain") ||
         starts_with(n, "Organ_Meninges");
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

struct ClosestTriResult {
  V3 point{};
  float u = 0.0f;
  float v = 0.0f;
  float w = 0.0f;
  float dist2 = 1e30f;
};

ClosestTriResult closest_point_on_triangle(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a;
  const V3 ac = c - a;
  const V3 ap = p - a;
  const float d1 = dot3(ab, ap);
  const float d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return {a, 1.0f, 0.0f, 0.0f, len2_3(p - a)};

  const V3 bp = p - b;
  const float d3 = dot3(ab, bp);
  const float d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return {b, 0.0f, 1.0f, 0.0f, len2_3(p - b)};

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    const V3 q = a + ab * v;
    return {q, 1.0f - v, v, 0.0f, len2_3(p - q)};
  }

  const V3 cp = p - c;
  const float d5 = dot3(ab, cp);
  const float d6 = dot3(ac, cp);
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

  const float denom = 1.0f / std::max(1e-12f, va + vb + vc);
  const float v = vb * denom;
  const float w = vc * denom;
  const float u = 1.0f - v - w;
  const V3 q = a + ab * v + ac * w;
  return {q, u, v, w, len2_3(p - q)};
}

struct ShellTri {
  V3 a{}, b{}, c{};
  V3 na{}, nb{}, nc{};
  V3 fn{};
};

struct StampScratch {
  std::vector<uint32_t> stamp;
  uint32_t cur = 0u;

  uint32_t next(size_t n) {
    if (stamp.size() < n) {
      stamp.assign(n, 0u);
      cur = 1u;
      return cur;
    }
    if (++cur == 0u) {
      std::fill(stamp.begin(), stamp.end(), 0u);
      cur = 1u;
    }
    return cur;
  }
};

inline StampScratch& tls_shell_stamp() {
  thread_local StampScratch s;
  return s;
}

struct ShellGrid {
  bool present = false;
  float cell_size = 0.018f;
  V3 bmin{1e9f, 1e9f, 1e9f};
  V3 bmax{-1e9f, -1e9f, -1e9f};
  int min_cx = 0;
  int max_cx = 0;
  int min_cz = 0;
  int max_cz = 0;
  std::vector<ShellTri> tris;
  std::unordered_map<int64_t, std::vector<uint32_t>> cells;

  void build(const ProceduralSkeleton& skel, int target_group, float h_m) {
    cell_size = h_m;
    tris.clear();
    cells.clear();
    bmin = {1e9f, 1e9f, 1e9f};
    bmax = {-1e9f, -1e9f, -1e9f};
    present = false;

    for (const auto& pt : skel.parts) {
      if (skin_group_for_part(pt.name) != target_group) continue;
      if (pt.positions.empty() || pt.indices.size() < 3u) continue;
      present = true;
      const size_t nv = pt.positions.size() / 3u;
      const bool has_n = (pt.normals.size() == pt.positions.size());
      const float inv_h = 1.0f / cell_size;

      for (size_t t = 0u; t + 2u < pt.indices.size(); t += 3u) {
        const uint32_t i0 = pt.indices[t];
        const uint32_t i1 = pt.indices[t + 1u];
        const uint32_t i2 = pt.indices[t + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;

        const V3 a{pt.positions[i0 * 3u], pt.positions[i0 * 3u + 1u], pt.positions[i0 * 3u + 2u]};
        const V3 b{pt.positions[i1 * 3u], pt.positions[i1 * 3u + 1u], pt.positions[i1 * 3u + 2u]};
        const V3 c{pt.positions[i2 * 3u], pt.positions[i2 * 3u + 1u], pt.positions[i2 * 3u + 2u]};
        if (!std::isfinite(a.x) || !std::isfinite(b.x) || !std::isfinite(c.x)) continue;

        const V3 cr = cross3(b - a, c - a);
        const float area2 = len3(cr);
        if (area2 < 1e-10f) continue;
        const V3 fn = cr * (1.0f / area2);

        V3 na = has_n ? norm3({pt.normals[i0 * 3u], pt.normals[i0 * 3u + 1u], pt.normals[i0 * 3u + 2u]}) : fn;
        V3 nb = has_n ? norm3({pt.normals[i1 * 3u], pt.normals[i1 * 3u + 1u], pt.normals[i1 * 3u + 2u]}) : fn;
        V3 nc = has_n ? norm3({pt.normals[i2 * 3u], pt.normals[i2 * 3u + 1u], pt.normals[i2 * 3u + 2u]}) : fn;
        if (dot3(na, fn) < 0.0f) na = fn;
        if (dot3(nb, fn) < 0.0f) nb = fn;
        if (dot3(nc, fn) < 0.0f) nc = fn;

        const uint32_t tid = static_cast<uint32_t>(tris.size());
        tris.push_back({a, b, c, na, nb, nc, fn});

        const V3 tmin{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
        const V3 tmax{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
        bmin = {std::min(bmin.x, tmin.x), std::min(bmin.y, tmin.y), std::min(bmin.z, tmin.z)};
        bmax = {std::max(bmax.x, tmax.x), std::max(bmax.y, tmax.y), std::max(bmax.z, tmax.z)};

        const int ix0 = static_cast<int>(std::floor(tmin.x * inv_h));
        const int ix1 = static_cast<int>(std::floor(tmax.x * inv_h));
        const int iy0 = static_cast<int>(std::floor(tmin.y * inv_h));
        const int iy1 = static_cast<int>(std::floor(tmax.y * inv_h));
        const int iz0 = static_cast<int>(std::floor(tmin.z * inv_h));
        const int iz1 = static_cast<int>(std::floor(tmax.z * inv_h));
        for (int ix = ix0; ix <= ix1; ++ix) {
          for (int iy = iy0; iy <= iy1; ++iy) {
            for (int iz = iz0; iz <= iz1; ++iz) {
              cells[cell_key(ix, iy, iz)].push_back(tid);
            }
          }
        }
      }
    }
    min_cx = present ? static_cast<int>(std::floor(bmin.x / cell_size)) - 1 : 0;
    max_cx = present ? static_cast<int>(std::floor(bmax.x / cell_size)) + 1 : 0;
    min_cz = present ? static_cast<int>(std::floor(bmin.z / cell_size)) - 1 : 0;
    max_cz = present ? static_cast<int>(std::floor(bmax.z / cell_size)) + 1 : 0;
  }

  struct Hit {
    bool found = false;
    bool has_surface = false;
    float signed_dist_m = -999.0f;  // > 0 outside skin, < 0 inside skin
    float abs_dist_m = 999.0f;
    V3 closest_pt{};
    V3 skin_normal{0.0f, 0.0f, 1.0f};
    int group_idx = -1;
  };

  bool cast_horizontal_ray_odd(const V3& p, int axis_dir, float jy, float jo) const {
    if (tris.empty()) return false;
    const float inv_h = 1.0f / cell_size;
    const int cx0 = static_cast<int>(std::floor(p.x * inv_h));
    const int cy = static_cast<int>(std::floor((p.y + jy) * inv_h));
    const int cz0 = static_cast<int>(std::floor(p.z * inv_h));
    auto& scratch = tls_shell_stamp();
    const uint32_t tag = scratch.next(tris.size());
    uint32_t* stamp = scratch.stamp.data();

    const bool along_x = (axis_dir == 0 || axis_dir == 1);
    const float dir_s = (axis_dir == 0 || axis_dir == 2) ? 1.0f : -1.0f;
    const V3 orig{along_x ? p.x : (p.x + jo), p.y + jy, along_x ? (p.z + jo) : p.z};
    const V3 rdir{along_x ? dir_s : 0.0f, 0.0f, along_x ? 0.0f : dir_s};

    int hits = 0;
    const int c_begin = along_x ? cx0 : cz0;
    const int c_end = (axis_dir == 0) ? max_cx : ((axis_dir == 1) ? min_cx : ((axis_dir == 2) ? max_cz : min_cz));
    const int c_step = (dir_s > 0.0f) ? 1 : -1;
    for (int c = c_begin; (c_step > 0) ? (c <= c_end) : (c >= c_end); c += c_step) {
      const int ix = along_x ? c : cx0;
      const int iz = along_x ? cz0 : c;
      const auto it = cells.find(cell_key(ix, cy, iz));
      if (it == cells.end()) continue;
      for (uint32_t tid : it->second) {
        if (stamp[tid] == tag) continue;
        stamp[tid] = tag;
        const auto& tr = tris[tid];
        const V3 e1 = tr.b - tr.a;
        const V3 e2 = tr.c - tr.a;
        const V3 h = cross3(rdir, e2);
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
        if (t_ray > 1e-6f) ++hits;
      }
    }
    return (hits & 1) != 0;
  }

  int count_horizontal_inside_votes(const V3& p) const {
    if (!present || tris.empty()) return 0;
    if (p.x < bmin.x || p.x > bmax.x || p.y < bmin.y || p.y > bmax.y || p.z < bmin.z || p.z > bmax.z) {
      return 0;
    }
    int votes = 0;
    if (cast_horizontal_ray_odd(p, 0,  1.37e-5f,  2.11e-5f)) ++votes;
    if (cast_horizontal_ray_odd(p, 1, -1.73e-5f,  1.91e-5f)) ++votes;
    if (cast_horizontal_ray_odd(p, 2,  1.59e-5f, -2.27e-5f)) ++votes;
    if (cast_horizontal_ray_odd(p, 3, -1.41e-5f, -1.83e-5f)) ++votes;
    return votes;
  }

  bool is_inside_ray_parity(const V3& p) const { return count_horizontal_inside_votes(p) >= 2; }

  Hit query_local(const V3& p, int group_id, int max_ring = 3) const {
    Hit out{};
    out.group_idx = group_id;
    if (!present || tris.empty()) return out;
    const float margin = static_cast<float>(max_ring + 1) * cell_size;
    if (p.x < bmin.x - margin || p.x > bmax.x + margin ||
        p.y < bmin.y - margin || p.y > bmax.y + margin ||
        p.z < bmin.z - margin || p.z > bmax.z + margin) {
      return out;
    }

    const float inv_h = 1.0f / cell_size;
    const int cx = static_cast<int>(std::floor(p.x * inv_h));
    const int cy = static_cast<int>(std::floor(p.y * inv_h));
    const int cz = static_cast<int>(std::floor(p.z * inv_h));

    float best_d2 = 1e30f;
    uint32_t best_tid = 0u;
    ClosestTriResult best_res{};
    bool any = false;

    {
      auto& scratch = tls_shell_stamp();
      const uint32_t tag = scratch.next(tris.size());
      uint32_t* stamp = scratch.stamp.data();

      for (int ring = 1; ring <= max_ring; ++ring) {
        for (int dx = -ring; dx <= ring; ++dx) {
          for (int dy = -ring; dy <= ring; ++dy) {
            for (int dz = -ring; dz <= ring; ++dz) {
              if (ring > 1 && std::abs(dx) < ring && std::abs(dy) < ring && std::abs(dz) < ring) continue;
              const auto it = cells.find(cell_key(cx + dx, cy + dy, cz + dz));
              if (it == cells.end()) continue;
              for (uint32_t tid : it->second) {
                if (stamp[tid] == tag) continue;
                stamp[tid] = tag;
                const auto& tr = tris[tid];
                const auto r = closest_point_on_triangle(p, tr.a, tr.b, tr.c);
                if (r.dist2 < best_d2) {
                  best_d2 = r.dist2;
                  best_tid = tid;
                  best_res = r;
                  any = true;
                }
              }
            }
          }
        }
        if (any && best_d2 < cell_size * cell_size * static_cast<float>(ring * ring) * 0.85f) break;
      }
    }

    if (!any) return out;
    const float safe_r = static_cast<float>(max_ring) * cell_size;
    if (best_d2 > safe_r * safe_r) return out;

    const auto& tr = tris[best_tid];
    const float dist = std::sqrt(std::max(0.0f, best_d2));
    const bool on_interior = (best_res.u > 1e-4f && best_res.v > 1e-4f && best_res.w > 1e-4f);
    const V3 n_pseudo = on_interior
                            ? tr.fn
                            : norm3(tr.na * best_res.u + tr.nb * best_res.v + tr.nc * best_res.w);
    const float proj = dot3(p - best_res.point, n_pseudo);
    float sd = (proj > 0.0f) ? dist : -dist;

    if (sd > 0.008f && count_horizontal_inside_votes(p) >= 3) {
      sd = -dist;
    }

    out.found = true;
    out.has_surface = true;
    out.abs_dist_m = dist;
    out.signed_dist_m = sd;
    out.closest_pt = best_res.point;
    out.skin_normal = n_pseudo;
    return out;
  }
};

/// Vertical cross-section centroid lookup over the outer skin shell for far-field inward fallback.
struct CavityCenterline {
  static constexpr size_t kSlices = 64u;
  float y_min = 0.0f;
  float y_max = 1.74f;
  std::array<V3, kSlices> center{};
  std::array<uint8_t, kSlices> valid{};

  void build(const ProceduralSkeleton& skel) {
    y_min = 1e9f;
    y_max = -1e9f;
    for (const auto& pt : skel.parts) {
      if (skin_group_for_part(pt.name) < 0) continue;
      for (size_t i = 1u; i < pt.positions.size(); i += 3u) {
        const float y = pt.positions[i];
        if (!std::isfinite(y)) continue;
        y_min = std::min(y_min, y);
        y_max = std::max(y_max, y);
      }
    }
    if (y_max <= y_min + 1e-3f) {
      y_min = 0.0f;
      y_max = 1.74f;
      return;
    }
    std::array<double, kSlices> sx{}, sy{}, sz{};
    std::array<size_t, kSlices> cnt{};
    for (const auto& pt : skel.parts) {
      if (skin_group_for_part(pt.name) < 0) continue;
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const float px = pt.positions[i * 3u];
        const float py = pt.positions[i * 3u + 1u];
        const float pz = pt.positions[i * 3u + 2u];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
        const size_t b = static_cast<size_t>(std::clamp(
            static_cast<int>(((py - y_min) / (y_max - y_min)) * static_cast<float>(kSlices)),
            0, static_cast<int>(kSlices) - 1));
        sx[b] += static_cast<double>(px);
        sy[b] += static_cast<double>(py);
        sz[b] += static_cast<double>(pz);
        ++cnt[b];
      }
    }
    for (size_t b = 0u; b < kSlices; ++b) {
      if (cnt[b] > 0u) {
        const double inv = 1.0 / static_cast<double>(cnt[b]);
        center[b] = {static_cast<float>(sx[b] * inv), static_cast<float>(sy[b] * inv),
                     static_cast<float>(sz[b] * inv)};
        valid[b] = 1u;
      } else {
        center[b] = {0.0f, y_min + (y_max - y_min) * (static_cast<float>(b) + 0.5f) / static_cast<float>(kSlices),
                     0.0f};
        valid[b] = 0u;
      }
    }
  }

  V3 query_at_y(float y) const noexcept {
    const size_t b = static_cast<size_t>(std::clamp(
        static_cast<int>(((y - y_min) / std::max(1e-4f, y_max - y_min)) * static_cast<float>(kSlices)),
        0, static_cast<int>(kSlices) - 1));
    return {center[b].x, y, center[b].z};
  }
};

struct ShellUnionIndex {
  std::array<ShellGrid, 4> groups;
  CavityCenterline centerline;
  size_t skin_tris = 0u;
  V3 global_bmin{1e9f, 1e9f, 1e9f};
  V3 global_bmax{-1e9f, -1e9f, -1e9f};

  void build(const ProceduralSkeleton& skel) {
    skin_tris = 0u;
    global_bmin = {1e9f, 1e9f, 1e9f};
    global_bmax = {-1e9f, -1e9f, -1e9f};
    const float cell_h[4] = {0.018f, 0.014f, 0.012f, 0.012f};
    bs::parallel_for(
        0u, 5u,
        [&](size_t task) {
          if (task < 4u) {
            groups[task].build(skel, static_cast<int>(task), cell_h[task]);
          } else {
            centerline.build(skel);
          }
        },
        1u);
    for (int g = 0; g < 4; ++g) {
      const auto& gr = groups[static_cast<size_t>(g)];
      if (gr.present) {
        skin_tris += gr.tris.size();
        global_bmin = {std::min(global_bmin.x, gr.bmin.x), std::min(global_bmin.y, gr.bmin.y),
                       std::min(global_bmin.z, gr.bmin.z)};
        global_bmax = {std::max(global_bmax.x, gr.bmax.x), std::max(global_bmax.y, gr.bmax.y),
                       std::max(global_bmax.z, gr.bmax.z)};
      }
    }
  }

  ShellGrid::Hit query_union(const V3& p) const {
    ShellGrid::Hit best{};
    bool any_local = false;
    for (int g = 0; g < 4; ++g) {
      const auto& gr = groups[static_cast<size_t>(g)];
      if (!gr.present) continue;
      const auto h = gr.query_local(p, g, 3);
      if (!h.found) continue;
      if (!any_local || h.signed_dist_m < best.signed_dist_m) {
        best = h;
        any_local = true;
      }
    }
    if (any_local) {
      if (best.signed_dist_m > 0.0f) {
        for (int g = 0; g < 4; ++g) {
          if (g == best.group_idx) continue;
          if (groups[static_cast<size_t>(g)].is_inside_ray_parity(p)) {
            best.signed_dist_m = -0.025f;
            best.abs_dist_m = 0.025f;
            best.has_surface = false;
            best.group_idx = g;
            return best;
          }
        }
      }
      return best;
    }

    for (int g = 0; g < 4; ++g) {
      if (groups[static_cast<size_t>(g)].is_inside_ray_parity(p)) {
        best.found = true;
        best.has_surface = false;
        best.signed_dist_m = -0.050f;
        best.abs_dist_m = 0.050f;
        best.group_idx = g;
        return best;
      }
    }

    // Far outside skin envelope: only report if inside vertical body span & near AABB (never drag un-skinned hands/feet!)
    const bool in_y_span = (p.y >= global_bmin.y - 0.015f && p.y <= global_bmax.y + 0.015f);
    if (!in_y_span || (!groups[2].present && std::fabs(p.x) > 0.24f && p.y < 1.00f) ||
        (!groups[3].present && p.y < 0.12f)) {
      return best;  // found = false -> outside covered skin domain
    }
    const V3 ctr = centerline.query_at_y(p.y);
    const V3 out_dir = norm3(p - ctr);
    const float dx = std::max({global_bmin.x - p.x, 0.0f, p.x - global_bmax.x});
    const float dy = std::max({global_bmin.y - p.y, 0.0f, p.y - global_bmax.y});
    const float dz = std::max({global_bmin.z - p.z, 0.0f, p.z - global_bmax.z});
    const float aabb_d = std::sqrt(dx * dx + dy * dy + dz * dz);
    best.found = true;
    best.has_surface = false;
    best.signed_dist_m = std::max(0.045f, aabb_d);
    best.abs_dist_m = best.signed_dist_m;
    best.closest_pt = ctr;
    best.skin_normal = out_dir;
    best.group_idx = 0;
    return best;
  }
};

void recompute_smooth_normals(ProceduralBoneMesh& part) {
  const size_t nv = part.positions.size() / 3u;
  if (nv < 3u || part.indices.size() < 3u) return;
  part.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t ia = part.indices[t];
    const uint32_t ib = part.indices[t + 1u];
    const uint32_t ic = part.indices[t + 2u];
    if (ia >= nv || ib >= nv || ic >= nv) continue;
    const V3 a{part.positions[ia * 3u], part.positions[ia * 3u + 1u], part.positions[ia * 3u + 2u]};
    const V3 b{part.positions[ib * 3u], part.positions[ib * 3u + 1u], part.positions[ib * 3u + 2u]};
    const V3 c{part.positions[ic * 3u], part.positions[ic * 3u + 1u], part.positions[ic * 3u + 2u]};
    const V3 fn = cross3(b - a, c - a);
    for (uint32_t idx : {ia, ib, ic}) {
      part.normals[idx * 3u] += fn.x;
      part.normals[idx * 3u + 1u] += fn.y;
      part.normals[idx * 3u + 2u] += fn.z;
    }
  }
  bs::parallel_for_range(
      0u, nv,
      [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const V3 n{part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]};
          const V3 u = norm3(n);
          part.normals[i * 3u] = u.x;
          part.normals[i * 3u + 1u] = u.y;
          part.normals[i * 3u + 2u] = u.z;
        }
      },
      2048u);
}

bool select_tier_clearance(
    AnatomicalLayerKind kind,
    const VolumetricShellAdaptOptions& opt,
    float& out_clearance_m,
    float& out_max_shift_m) noexcept {
  switch (kind) {
    case AnatomicalLayerKind::Adipose:
      if (!opt.adapt_adipose) return false;
      out_clearance_m = opt.sat_min_clearance_mm * 0.001f;
      out_max_shift_m = opt.max_soft_retract_mm * 0.001f;
      return true;
    case AnatomicalLayerKind::Fascia:
      if (!opt.adapt_fascia) return false;
      out_clearance_m = opt.fascia_min_clearance_mm * 0.001f;
      out_max_shift_m = opt.max_soft_retract_mm * 0.001f;
      return true;
    case AnatomicalLayerKind::Muscle:
    case AnatomicalLayerKind::Ligament:
      if (!opt.adapt_muscles) return false;
      out_clearance_m = opt.muscle_min_clearance_mm * 0.001f;
      out_max_shift_m = opt.max_soft_retract_mm * 0.001f;
      return true;
    case AnatomicalLayerKind::Organ:
      if (!opt.adapt_viscera) return false;
      out_clearance_m = opt.viscera_min_clearance_mm * 0.001f;
      out_max_shift_m = opt.max_soft_retract_mm * 0.001f;
      return true;
    case AnatomicalLayerKind::Vessel:
    case AnatomicalLayerKind::Nerve:
    case AnatomicalLayerKind::Lymphatic:
      if (!opt.adapt_vessels_nerves) return false;
      out_clearance_m = opt.vessel_nerve_min_clearance_mm * 0.001f;
      out_max_shift_m = opt.max_soft_retract_mm * 0.001f;
      return true;
    case AnatomicalLayerKind::Bone:
    case AnatomicalLayerKind::Cartilage:
      if (!opt.adapt_bones) return false;
      out_clearance_m = opt.bone_min_clearance_mm * 0.001f;
      out_max_shift_m = opt.max_bone_retract_mm * 0.001f;
      return true;
    default:
      return false;
  }
}

struct FlatAdjacency {
  std::vector<uint32_t> offsets;
  std::vector<uint32_t> neighbors;

  bool empty() const noexcept { return neighbors.empty(); }
};

void build_part_adjacency(const ProceduralBoneMesh& part, FlatAdjacency& adj) {
  const size_t nv = part.positions.size() / 3u;
  adj.offsets.assign(nv + 1u, 0u);
  adj.neighbors.clear();
  if (nv == 0u || part.indices.size() < 3u) return;

  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t a = part.indices[t];
    const uint32_t b = part.indices[t + 1u];
    const uint32_t c = part.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj.offsets[a + 1u] += 2u;
    adj.offsets[b + 1u] += 2u;
    adj.offsets[c + 1u] += 2u;
  }
  for (size_t i = 0u; i < nv; ++i) {
    adj.offsets[i + 1u] += adj.offsets[i];
  }
  adj.neighbors.resize(adj.offsets[nv]);
  if (adj.neighbors.empty()) return;

  std::vector<uint32_t> cursor(adj.offsets.begin(), adj.offsets.begin() + static_cast<std::ptrdiff_t>(nv));
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t a = part.indices[t];
    const uint32_t b = part.indices[t + 1u];
    const uint32_t c = part.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj.neighbors[cursor[a]++] = b;
    adj.neighbors[cursor[a]++] = c;
    adj.neighbors[cursor[b]++] = a;
    adj.neighbors[cursor[b]++] = c;
    adj.neighbors[cursor[c]++] = a;
    adj.neighbors[cursor[c]++] = b;
  }
}

/// Cavity-level coherent packing for visceral organs: first translates cleanly away from wall contact,
/// then applies physiologically bounded isotropic compression (`scale >= min_organ_scale`) if bilateral
/// cavity walls pinch the organ, keeping authentic organ volume and morphology before local fairing!
float pack_visceral_organ_into_cavity(
    ProceduralBoneMesh& part,
    const ShellUnionIndex& shell,
    float target_clr_m,
    float min_organ_scale,
    float max_shift_m) {
  const size_t nv = part.positions.size() / 3u;
  if (nv == 0u) return 0.0f;

  V3 centroid{0.0f, 0.0f, 0.0f};
  size_t finite_cnt = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
    centroid = centroid + p;
    ++finite_cnt;
  }
  if (finite_cnt == 0u) return 0.0f;
  centroid = centroid * (1.0f / static_cast<float>(finite_cnt));

  // Pass 1: Sample organ vertices in parallel and reduce deterministically in original index order
  const size_t stride = (nv > 1500u) ? 2u : 1u;
  const size_t n_samples = (nv + stride - 1u) / stride;
  struct OrganSample {
    V3 push_vec{};
    float viol = 0.0f;
    float rad = 0.0f;
    uint8_t is_viol = 0u;
  };
  std::vector<OrganSample> samples(n_samples);
  bs::parallel_for_range(
      0u, n_samples,
      [&](size_t sb, size_t se) {
        for (size_t s = sb; s < se; ++s) {
          const size_t i = s * stride;
          const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
          if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
          OrganSample rec{};
          rec.rad = len3(p - centroid);
          const auto hit = shell.query_union(p);
          if (hit.found) {
            const float viol = hit.signed_dist_m + target_clr_m;
            if (viol > 0.0f) {
              rec.push_vec = hit.skin_normal * (-viol);
              rec.viol = viol;
              rec.is_viol = 1u;
            }
          }
          samples[s] = rec;
        }
      },
      64u);

  V3 push_sum{0.0f, 0.0f, 0.0f};
  float max_viol = 0.0f;
  size_t viol_cnt = 0u;
  float max_rad = 1e-4f;
  for (const auto& rec : samples) {
    if (rec.rad > max_rad) max_rad = rec.rad;
    if (rec.is_viol) {
      push_sum = push_sum + rec.push_vec;
      if (rec.viol > max_viol) max_viol = rec.viol;
      ++viol_cnt;
    }
  }
  if (viol_cnt == 0u) return 0.0f;

  float peak_applied = 0.0f;

  // Step 1A: Coherent rigid shift inward away from contacting wall!
  // Compute directional headroom ONLY against surfaces opposing `push_dir` (`dot(skin_normal, push_dir) > 0.15`)
  // so vertices moving parallel to or AWAY from a nearby wall never falsely clamp rigid cavity centering!
  const V3 mean_push = push_sum * (1.0f / static_cast<float>(viol_cnt));
  const float push_len = len3(mean_push);
  if (push_len > 1e-4f) {
    const V3 push_dir = mean_push * (1.0f / push_len);
    float min_lead_dist = 999.0f;
    std::mutex lead_mtx;
    bs::parallel_for_range(
        0u, n_samples,
        [&](size_t sb, size_t se) {
          float loc_min = 999.0f;
          for (size_t s = sb; s < se; ++s) {
            const size_t i = s * stride;
            const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
            if (dot3(p - centroid, push_dir) <= 0.10f * max_rad) continue;
            const auto hit = shell.query_union(p);
            if (!hit.found) continue;
            if (hit.has_surface) {
              const float opp_cos = dot3(hit.skin_normal, push_dir);
              if (opp_cos <= 0.15f) continue;  // Moving away from or tangent to this wall
              const float margin = -(hit.signed_dist_m + target_clr_m);
              loc_min = std::min(loc_min, margin / opp_cos);
            } else {
              const float margin = -(hit.signed_dist_m + target_clr_m);
              loc_min = std::min(loc_min, margin);
            }
          }
          if (loc_min < 999.0f) {
            std::lock_guard<std::mutex> lk(lead_mtx);
            min_lead_dist = std::min(min_lead_dist, loc_min);
          }
        },
        64u);
    const float headroom = (min_lead_dist > 900.0f) ? (max_viol * 1.05f) : std::max(0.0f, min_lead_dist * 0.90f);
    const float shift_mag = std::min({max_viol * 1.02f, headroom, max_shift_m * 0.90f});
    if (shift_mag > 1e-4f) {
      const V3 shift = push_dir * shift_mag;
      bs::parallel_for_range(
          0u, nv,
          [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) {
              part.positions[i * 3u] += shift.x;
              part.positions[i * 3u + 1u] += shift.y;
              part.positions[i * 3u + 2u] += shift.z;
            }
          },
          2048u);
      centroid = centroid + shift;
      peak_applied = std::max(peak_applied, shift_mag);
    }
  }

  // Step 1B: Re-check if bilateral cavity walls still pinch; apply physiologically bounded scale around centroid
  float post_viol = 0.0f;
  std::mutex pv_mtx;
  bs::parallel_for_range(
      0u, n_samples,
      [&](size_t sb, size_t se) {
        float loc_max = 0.0f;
        for (size_t s = sb; s < se; ++s) {
          const size_t i = s * stride;
          const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
          if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
          const auto hit = shell.query_union(p);
          if (hit.found) {
            loc_max = std::max(loc_max, hit.signed_dist_m + target_clr_m);
          }
        }
        if (loc_max > 0.0f) {
          std::lock_guard<std::mutex> lk(pv_mtx);
          post_viol = std::max(post_viol, loc_max);
        }
      },
      64u);
  if (post_viol > 0.0005f && max_rad > 0.005f) {
    const float req_scale = std::clamp(1.0f - (post_viol / max_rad), std::clamp(min_organ_scale, 0.65f, 1.0f), 1.0f);
    if (req_scale < 0.999f) {
      std::mutex pk_mtx;
      bs::parallel_for_range(
          0u, nv,
          [&](size_t b, size_t e) {
            float loc_pk = 0.0f;
            for (size_t i = b; i < e; ++i) {
              const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
              const V3 np = centroid + (p - centroid) * req_scale;
              const float d = len3(np - p);
              if (d > loc_pk) loc_pk = d;
              part.positions[i * 3u] = np.x;
              part.positions[i * 3u + 1u] = np.y;
              part.positions[i * 3u + 2u] = np.z;
            }
            if (loc_pk > 0.0f) {
              std::lock_guard<std::mutex> lk(pk_mtx);
              if (loc_pk > peak_applied) peak_applied = loc_pk;
            }
          },
          2048u);
    }
  }

  return peak_applied;
}

struct PartAdaptStats {
  AnatomicalLayerKind kind = AnatomicalLayerKind::Other;
  size_t non_finite_verts = 0u;
  size_t pokes_before = 0u;
  size_t pokes_after = 0u;
  size_t verts_moved = 0u;
  float max_shift_mm = 0.0f;
};

PartAdaptStats adapt_one_part(
    ProceduralBoneMesh& part,
    const ShellUnionIndex& shell,
    AnatomicalLayerKind kind,
    float target_clr_m,
    float max_shift_m,
    int outer_iters,
    int smooth_passes,
    const VolumetricShellAdaptOptions& opt) {
  PartAdaptStats st{};
  st.kind = kind;
  const size_t nv = part.positions.size() / 3u;
  if (nv == 0u) return st;

  const bool cache_iter0 = (kind != AnatomicalLayerKind::Organ);
  std::vector<V3> orig_pos(nv);
  std::vector<V3> init_delta;
  std::vector<uint8_t> init_has_viol;
  if (cache_iter0) {
    init_delta.assign(nv, {0.0f, 0.0f, 0.0f});
    init_has_viol.assign(nv, 0u);
  }

  std::atomic<size_t> init_nf{0u};
  std::atomic<size_t> init_pokes{0u};
  std::atomic<bool> part_needs_work{false};

  bs::parallel_for_range(
      0u, nv,
      [&](size_t b, size_t e) {
        size_t loc_nf = 0u;
        size_t loc_pokes = 0u;
        bool loc_needs = false;
        for (size_t i = b; i < e; ++i) {
          const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
          orig_pos[i] = p;
          if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            ++loc_nf;
            continue;
          }
          const auto h = shell.query_union(p);
          if (h.found) {
            if (h.signed_dist_m > 0.00005f) ++loc_pokes;
            const float viol = h.signed_dist_m + target_clr_m;
            if (viol > 0.0f) {
              loc_needs = true;
              if (cache_iter0) {
                const float push_m = std::min(viol * 1.06f, max_shift_m);
                init_delta[i] = h.skin_normal * (-push_m);
                init_has_viol[i] = 1u;
              }
            }
          }
        }
        if (loc_nf > 0u) init_nf.fetch_add(loc_nf, std::memory_order_relaxed);
        if (loc_pokes > 0u) init_pokes.fetch_add(loc_pokes, std::memory_order_relaxed);
        if (loc_needs) part_needs_work.store(true, std::memory_order_relaxed);
      },
      64u);

  st.non_finite_verts = init_nf.load(std::memory_order_relaxed);
  st.pokes_before = init_pokes.load(std::memory_order_relaxed);
  if (!part_needs_work.load(std::memory_order_relaxed)) return st;

  // Stage 1: Cavity-level coherent packing for visceral organs before local fairing
  if (kind == AnatomicalLayerKind::Organ) {
    (void)pack_visceral_organ_into_cavity(part, shell, target_clr_m, opt.min_organ_scale, max_shift_m);
  }

  // Stage 2: Smooth C2 graph-faired inward conformal adaptation strictly inside skin shell
  FlatAdjacency adj;
  if (smooth_passes > 0 && part.indices.size() >= 3u) {
    build_part_adjacency(part, adj);
  }

  std::vector<V3> delta;
  std::vector<uint8_t> has_viol;
  std::vector<V3> nxt;
  if (!adj.empty() && smooth_passes > 0) {
    nxt.resize(nv);
  }

  bool broke_clean = false;
  for (int iter = 0; iter < outer_iters; ++iter) {
    bool any_viol = false;
    if (iter == 0 && cache_iter0) {
      delta.swap(init_delta);
      has_viol.swap(init_has_viol);
      any_viol = true;
    } else {
      delta.assign(nv, {0.0f, 0.0f, 0.0f});
      has_viol.assign(nv, 0u);
      std::atomic<bool> iter_any{false};
      bs::parallel_for_range(
          0u, nv,
          [&](size_t b, size_t e) {
            bool loc_any = false;
            for (size_t i = b; i < e; ++i) {
              const V3 p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
              if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
              const auto h = shell.query_union(p);
              if (!h.found) continue;
              const float viol = h.signed_dist_m + target_clr_m;
              if (viol > 0.0f) {
                // Slight +6% safety headroom ensures harmonic smoothing never lets the crest drift back outside
                const float push_m = std::min(viol * 1.06f, max_shift_m);
                delta[i] = h.skin_normal * (-push_m);
                has_viol[i] = 1u;
                loc_any = true;
              }
            }
            if (loc_any) iter_any.store(true, std::memory_order_relaxed);
          },
          64u);
      any_viol = iter_any.load(std::memory_order_relaxed);
    }
    if (!any_viol) {
      broke_clean = true;
      break;
    }

    // Inward-dominant harmonic fairing spreads transition smoothly over neighbors without losing clearance!
    if (!adj.empty() && smooth_passes > 0) {
      for (int sp = 0; sp < smooth_passes; ++sp) {
        bs::parallel_for_range(
            0u, nv,
            [&](size_t b, size_t e) {
              for (size_t i = b; i < e; ++i) {
                const uint32_t nb0 = adj.offsets[i];
                const uint32_t nb1 = adj.offsets[i + 1u];
                if (nb0 == nb1) {
                  nxt[i] = delta[i];
                  continue;
                }
                V3 avg = delta[i];
                for (uint32_t k = nb0; k < nb1; ++k) avg = avg + delta[adj.neighbors[k]];
                avg = avg * (1.0f / static_cast<float>((nb1 - nb0) + 1u));
                if (has_viol[i]) {
                  // Keep full required inward magnitude on violating vertices while aligning direction smoothly
                  nxt[i] = (len2_3(avg) > len2_3(delta[i])) ? avg : (delta[i] * 0.88f + avg * 0.12f);
                } else {
                  nxt[i] = delta[i] * 0.35f + avg * 0.65f;
                }
              }
            },
            512u);
        delta.swap(nxt);
      }
    }

    bs::parallel_for_range(
        0u, nv,
        [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            const V3 cur{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
            V3 cand = cur + delta[i];
            // Enforce cumulative per-vertex retraction cap relative to original rest pose
            const V3 total_d = cand - orig_pos[i];
            const float td_len = len3(total_d);
            if (td_len > max_shift_m && td_len > 1e-8f) {
              cand = orig_pos[i] + total_d * (max_shift_m / td_len);
            }
            if (std::isfinite(cand.x) && std::isfinite(cand.y) && std::isfinite(cand.z)) {
              part.positions[i * 3u] = cand.x;
              part.positions[i * 3u + 1u] = cand.y;
              part.positions[i * 3u + 2u] = cand.z;
            }
          }
        },
        1024u);
  }

  if (opt.recompute_normals && part.indices.size() >= 3u) {
    recompute_smooth_normals(part);
  }

  // Measure post-adaptation shift & residual pokes for this part
  const bool skip_post_query = (broke_clean && target_clr_m >= 0.0f);
  std::mutex post_mtx;
  bs::parallel_for_range(
      0u, nv,
      [&](size_t b, size_t e) {
        size_t loc_nf = 0u;
        size_t loc_moved = 0u;
        size_t loc_pokes = 0u;
        float loc_max_mm = 0.0f;
        for (size_t i = b; i < e; ++i) {
          const V3 np{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
          if (!std::isfinite(np.x) || !std::isfinite(np.y) || !std::isfinite(np.z)) {
            ++loc_nf;
            continue;
          }
          const float d_mm = len3(np - orig_pos[i]) * 1000.0f;
          if (d_mm > 0.02f) {
            ++loc_moved;
            if (d_mm > loc_max_mm) loc_max_mm = d_mm;
          }
          if (!skip_post_query) {
            const auto h = shell.query_union(np);
            if (h.found && h.signed_dist_m > 0.00005f) {
              ++loc_pokes;
            }
          }
        }
        if (loc_nf > 0u || loc_moved > 0u || loc_pokes > 0u) {
          std::lock_guard<std::mutex> lk(post_mtx);
          st.non_finite_verts += loc_nf;
          st.verts_moved += loc_moved;
          st.pokes_after += loc_pokes;
          if (loc_max_mm > st.max_shift_mm) st.max_shift_mm = loc_max_mm;
        }
      },
      skip_post_query ? 1024u : 64u);

  return st;
}

}  // namespace

VolumetricShellAdaptReport adapt_internal_anatomy_to_skin_shell(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const VolumetricShellAdaptOptions& opt) {
  VolumetricShellAdaptReport rep{};
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);

  ShellUnionIndex shell;
  shell.build(skel);
  rep.skin_triangles_indexed = shell.skin_tris;
  rep.has_skin_envelope = (shell.skin_tris > 0u);
  if (!rep.has_skin_envelope) {
    rep.valid = true;
    return rep;
  }

  // Snapshot visceral organ rest centroids & signed volumes BEFORE any warp or shell adaptation so
  // Stage 3 vascular hilum retargeting couples cleanly to the cumulative organ displacement!
  std::vector<OrganShiftRecord> organ_snapshots;
  if (opt.enable_inter_organ_packing) {
    organ_snapshots = snapshot_visceral_organ_states(skel);
  }

  // Stage 1: Bidirectional Volumetric Cavity Warp & Joint-Safe Skeletal Cage Adaptation (shrinks OR expands
  // ribs, sternum, scapulae, clavicles, pelvis, cranium & internal soft cavities to match outer skin 1:1!)
  if (opt.enable_cavity_warp) {
    VolumetricCavityWarpOptions cw_opt{};
    cw_opt.adapt_skeletal_cage = opt.adapt_skeletal_cage;
    cw_opt.adapt_soft_layers = (opt.adapt_adipose || opt.adapt_fascia || opt.adapt_muscles ||
                                opt.adapt_viscera || opt.adapt_vessels_nerves);
    cw_opt.recompute_normals = opt.recompute_normals;
    const auto cw_rep = apply_volumetric_cavity_warp(skel, genome, cw_opt);
    rep.cavity_bones_warped = cw_rep.bone_parts_warped;
    rep.cavity_soft_warped = cw_rep.soft_parts_warped;
    rep.cavity_max_joint_drift_mm = cw_rep.max_joint_drift_mm;
    rep.bone_parts_adapted += cw_rep.bone_parts_warped;
    rep.max_bone_shift_mm = std::max(rep.max_bone_shift_mm, cw_rep.max_bone_shift_mm);
    rep.non_finite_verts += cw_rep.non_finite_verts;
  }

  const int outer_iters = std::clamp(opt.max_outer_iters, 1, 4);
  const int smooth_passes = std::clamp(opt.smooth_passes, 0, 8);

  struct EligiblePart {
    size_t part_idx = 0u;
    AnatomicalLayerKind kind = AnatomicalLayerKind::Other;
    float target_clr_m = 0.0f;
    float max_shift_m = 0.0f;
    size_t nv = 0u;
  };

  std::vector<EligiblePart> eligible;
  eligible.reserve(skel.parts.size());
  for (size_t pi = 0u; pi < skel.parts.size(); ++pi) {
    const auto& part = skel.parts[pi];
    if (part.positions.empty()) continue;
    if (is_external_or_exempt(part.name, part.material)) continue;
    if (!shell.groups[1].present && part_is_cranial_head(part.name)) continue;
    if (!shell.groups[2].present && part_is_hand(part.name)) continue;
    if (!shell.groups[3].present && part_is_foot(part.name)) continue;
    if (opt.allow_open_oral_aperture && part_is_oral_internal(part.name)) continue;

    const AnatomicalLayerKind kind = classify_layer(part);
    float target_clr_m = 0.0f;
    float max_shift_m = 0.0f;
    if (!select_tier_clearance(kind, opt, target_clr_m, max_shift_m)) continue;
    target_clr_m *= h_scale;
    max_shift_m *= h_scale;

    eligible.push_back({pi, kind, target_clr_m, max_shift_m, part.positions.size() / 3u});
  }

  constexpr size_t kLargePartVertThreshold = 4096u;
  std::vector<size_t> small_order;
  std::vector<size_t> large_order;
  small_order.reserve(eligible.size());
  for (size_t ei = 0u; ei < eligible.size(); ++ei) {
    if (eligible[ei].nv >= kLargePartVertThreshold) {
      large_order.push_back(ei);
    } else {
      small_order.push_back(ei);
    }
  }
  // Longest-processing-time-first ordering minimizes tail imbalance across small/medium parts.
  std::sort(small_order.begin(), small_order.end(), [&](size_t a, size_t b) {
    if (eligible[a].nv != eligible[b].nv) return eligible[a].nv > eligible[b].nv;
    return a < b;
  });

  const ShellUnionIndex& const_shell = shell;
  std::vector<PartAdaptStats> part_stats(eligible.size());
  bs::parallel_for(
      0u, small_order.size(),
      [&](size_t idx) {
        const size_t ei = small_order[idx];
        const auto& ep = eligible[ei];
        part_stats[ei] = adapt_one_part(
            skel.parts[ep.part_idx], const_shell, ep.kind, ep.target_clr_m, ep.max_shift_m,
            outer_iters, smooth_passes, opt);
      },
      1u);

  // Process large parts sequentially at the outer level so inner per-vertex parallel_for_range
  // saturates all threads on 20K-60K vertex muscles/adipose without single-thread stragglers.
  for (size_t ei : large_order) {
    const auto& ep = eligible[ei];
    part_stats[ei] = adapt_one_part(
        skel.parts[ep.part_idx], const_shell, ep.kind, ep.target_clr_m, ep.max_shift_m,
        outer_iters, smooth_passes, opt);
  }

  // Deterministic reduction into report in exact original part order.
  for (const auto& st : part_stats) {
    rep.non_finite_verts += st.non_finite_verts;
    rep.pokes_before += st.pokes_before;
    rep.pokes_after += st.pokes_after;
    if (st.verts_moved > 0u) {
      rep.total_verts_adapted += st.verts_moved;
      switch (st.kind) {
        case AnatomicalLayerKind::Adipose:
        case AnatomicalLayerKind::Fascia:
          ++rep.sat_parts_adapted;
          rep.max_sat_shift_mm = std::max(rep.max_sat_shift_mm, st.max_shift_mm);
          break;
        case AnatomicalLayerKind::Muscle:
        case AnatomicalLayerKind::Ligament:
          ++rep.muscle_parts_adapted;
          rep.max_muscle_shift_mm = std::max(rep.max_muscle_shift_mm, st.max_shift_mm);
          break;
        case AnatomicalLayerKind::Organ:
          ++rep.viscera_parts_adapted;
          rep.max_viscera_shift_mm = std::max(rep.max_viscera_shift_mm, st.max_shift_mm);
          break;
        case AnatomicalLayerKind::Vessel:
        case AnatomicalLayerKind::Nerve:
        case AnatomicalLayerKind::Lymphatic:
          ++rep.vessel_nerve_parts_adapted;
          rep.max_vessel_nerve_shift_mm = std::max(rep.max_vessel_nerve_shift_mm, st.max_shift_mm);
          break;
        case AnatomicalLayerKind::Bone:
        case AnatomicalLayerKind::Cartilage:
          ++rep.bone_parts_adapted;
          rep.max_bone_shift_mm = std::max(rep.max_bone_shift_mm, st.max_shift_mm);
          break;
        default:
          break;
      }
    }
  }

  // Stage 3: Coupled Multi-Organ & Organ-to-Bone PBD Packing, Signed-Volume Conservation & Vascular Hilum Coupling!
  if (opt.enable_inter_organ_packing) {
    VisceralPackingOptions vp_opt{};
    vp_opt.recompute_normals = opt.recompute_normals;
    const auto vp_rep = solve_visceral_inter_organ_packing(skel, genome, organ_snapshots, vp_opt);
    rep.organ_contacts_before = vp_rep.organ_organ_contacts_before;
    rep.organ_contacts_after = vp_rep.organ_organ_contacts_after;
    rep.organ_bone_contacts_before = vp_rep.organ_bone_contacts_before;
    rep.organ_bone_contacts_after = vp_rep.organ_bone_contacts_after;
    rep.min_organ_volume_retention_01 = vp_rep.min_volume_retention_01;
    rep.vascular_parts_retargeted = vp_rep.vascular_parts_retargeted;
    rep.max_hilum_follow_mm = vp_rep.max_hilum_follow_mm;
    rep.non_finite_verts += vp_rep.non_finite_verts;
  }

  rep.outer_skin_drift_mm = 0.0f;
  rep.valid = (rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
