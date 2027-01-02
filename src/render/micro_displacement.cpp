// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT2: Real 3D Geometric Micro-Displacement & Silhouette Subdivision Implementation.
 */
#include "render/micro_displacement.h"

#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"
#include "render/hannah_skin_detail.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace bs::render {

namespace {

constexpr float kPiMd = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float vdot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 vcross(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float vlen(Vec3 a) noexcept { return std::sqrt(std::max(0.0f, vdot(a, a))); }
inline Vec3 vnorm(Vec3 a, Vec3 fallback = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = vlen(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : fallback;
}

inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::array<float, 4> sample_map_bilinear(
    const std::vector<uint8_t>& buf,
    int res,
    float u,
    float v) noexcept {
  if (res <= 1 || buf.size() < static_cast<size_t>(res) * static_cast<size_t>(res) * 4u) {
    return {0.5f, 0.5f, 1.0f, 0.0f};
  }
  const float fu = clamp01(u) * static_cast<float>(res - 1);
  const float fv = clamp01(v) * static_cast<float>(res - 1);
  const int x0 = std::clamp(static_cast<int>(fu), 0, res - 1);
  const int y0 = std::clamp(static_cast<int>(fv), 0, res - 1);
  const int x1 = std::min(x0 + 1, res - 1);
  const int y1 = std::min(y0 + 1, res - 1);
  const float tx = fu - static_cast<float>(x0);
  const float ty = fv - static_cast<float>(y0);
  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;
  const size_t i00 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i10 = (static_cast<size_t>(y0) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  const size_t i01 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x0)) * 4u;
  const size_t i11 = (static_cast<size_t>(y1) * static_cast<size_t>(res) + static_cast<size_t>(x1)) * 4u;
  constexpr float kInv255 = 1.0f / 255.0f;
  std::array<float, 4> out{};
  for (size_t c = 0u; c < 4u; ++c) {
    out[c] = (w00 * static_cast<float>(buf[i00 + c]) + w10 * static_cast<float>(buf[i10 + c]) +
              w01 * static_cast<float>(buf[i01 + c]) + w11 * static_cast<float>(buf[i11 + c])) * kInv255;
  }
  return out;
}

void subdivide_part_4x_watertight(bs::anatomy::ProceduralBoneMesh& part) {
  const size_t nv_orig = part.positions.size() / 3u;
  const size_t nt_orig = part.indices.size() / 3u;
  if (nv_orig < 3u || nt_orig == 0u) return;

  const bool has_n  = (part.normals.size() == nv_orig * 3u), has_ao = (part.vertex_ao.size() == nv_orig);
  const bool has_vm = (part.vertex_material.size() == nv_orig), has_uv = (part.vertex_uv.size() == nv_orig * 2u);
  const bool has_fb = (part.vertex_fiber_oct.size() == nv_orig * 2u), has_ja = (part.vertex_joint_id.size() == nv_orig);
  const bool has_jb = (part.vertex_joint_id_b.size() == nv_orig), has_jw = (part.vertex_joint_w_a.size() == nv_orig);

  std::unordered_map<uint64_t, uint32_t> edge_mid;
  edge_mid.reserve(nt_orig * 2u);
  std::vector<std::pair<uint32_t, uint32_t>> uniq_edges;
  uniq_edges.reserve(nt_orig * 2u);

  auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint64_t key = (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
    const auto [it, ins] = edge_mid.emplace(key, static_cast<uint32_t>(nv_orig + uniq_edges.size()));
    if (ins) uniq_edges.emplace_back(a, b);
    return it->second;
  };

  std::vector<uint32_t> new_idx;
  new_idx.reserve(nt_orig * 12u);
  for (size_t t = 0u; t + 2u < part.indices.size(); t += 3u) {
    const uint32_t a = part.indices[t], b = part.indices[t + 1u], c = part.indices[t + 2u];
    const uint32_t mab = get_mid(a, b), mbc = get_mid(b, c), mca = get_mid(c, a);
    new_idx.insert(new_idx.end(), {a, mab, mca, mab, b, mbc, mca, mbc, c, mab, mbc, mca});
  }

  const size_t ne = uniq_edges.size(), nv_new = nv_orig + ne;
  part.positions.resize(nv_new * 3u);
  if (has_n)  part.normals.resize(nv_new * 3u);
  if (has_ao) part.vertex_ao.resize(nv_new);
  if (has_vm) part.vertex_material.resize(nv_new);
  if (has_uv) part.vertex_uv.resize(nv_new * 2u);
  if (has_fb) part.vertex_fiber_oct.resize(nv_new * 2u);
  if (has_ja) part.vertex_joint_id.resize(nv_new);
  if (has_jb) part.vertex_joint_id_b.resize(nv_new);
  if (has_jw) part.vertex_joint_w_a.resize(nv_new);

  bs::parallel_for_range(0u, ne, [&](size_t eb, size_t ee) {
    for (size_t e = eb; e < ee; ++e) {
      const uint32_t a = uniq_edges[e].first, b = uniq_edges[e].second;
      const size_t m = nv_orig + e;
      const float ax = part.positions[a * 3u], ay = part.positions[a * 3u + 1u], az = part.positions[a * 3u + 2u];
      const float bx = part.positions[b * 3u], by = part.positions[b * 3u + 1u], bz = part.positions[b * 3u + 2u];
      float mx = 0.5f * (ax + bx), my = 0.5f * (ay + by), mz = 0.5f * (az + bz);
      if (has_n) {
        // Phase H1 Vlachos (2001) Cubic PN-Triangle curved edge midpoint (watertight shared-edge symmetry!)
        const float nax = part.normals[a * 3u], nay = part.normals[a * 3u + 1u], naz = part.normals[a * 3u + 2u];
        const float nbx = part.normals[b * 3u], nby = part.normals[b * 3u + 1u], nbz = part.normals[b * 3u + 2u];
        const float smooth_w = clamp01((nax * nbx + nay * nby + naz * nbz - 0.30f) / 0.42f);
        if (smooth_w > 0.01f) {
          const float dx = bx - ax, dy = by - ay, dz = bz - az;
          const float edge_len = std::sqrt(dx * dx + dy * dy + dz * dz);
          const float d_na = dx * nax + dy * nay + dz * naz;
          const float d_nb = dx * nbx + dy * nby + dz * nbz;
          float ox = -0.125f * (nax * d_na - nbx * d_nb) * smooth_w;
          float oy = -0.125f * (nay * d_na - nby * d_nb) * smooth_w;
          float oz = -0.125f * (naz * d_na - nbz * d_nb) * smooth_w;
          const float olen = std::sqrt(ox * ox + oy * oy + oz * oz);
          const float omax = edge_len * 0.10f;
          if (olen > omax && olen > 1e-8f) { const float sc = omax / olen; ox *= sc; oy *= sc; oz *= sc; }
          mx += ox; my += oy; mz += oz;
        }
        float nx = nax + nbx, ny = nay + nby, nz = naz + nbz;
        const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl > 1e-8f) { nx /= nl; ny /= nl; nz /= nl; }
        part.normals[m * 3u] = nx; part.normals[m * 3u + 1u] = ny; part.normals[m * 3u + 2u] = nz;
      }
      part.positions[m * 3u] = mx; part.positions[m * 3u + 1u] = my; part.positions[m * 3u + 2u] = mz;
      if (has_ao) part.vertex_ao[m] = static_cast<uint8_t>((static_cast<int>(part.vertex_ao[a]) + static_cast<int>(part.vertex_ao[b])) / 2);
      if (has_vm) part.vertex_material[m] = part.vertex_material[a];
      if (has_uv) {
        part.vertex_uv[m * 2u] = 0.5f * (part.vertex_uv[a * 2u] + part.vertex_uv[b * 2u]);
        part.vertex_uv[m * 2u + 1u] = 0.5f * (part.vertex_uv[a * 2u + 1u] + part.vertex_uv[b * 2u + 1u]);
      }
      if (has_fb) { part.vertex_fiber_oct[m * 2u] = part.vertex_fiber_oct[a * 2u]; part.vertex_fiber_oct[m * 2u + 1u] = part.vertex_fiber_oct[a * 2u + 1u]; }
      if (has_ja) part.vertex_joint_id[m] = part.vertex_joint_id[a];
      if (has_jb) part.vertex_joint_id_b[m] = part.vertex_joint_id_b[a];
      if (has_jw) part.vertex_joint_w_a[m] = 0.5f * (part.vertex_joint_w_a[a] + part.vertex_joint_w_a[b]);
    }
  }, 4096u);
  part.indices.swap(new_idx);
}

/// Deterministic 1T==NT bit-exact 2-barrier parallel area-weighted vertex normal solver via int64 fixed-point accumulation.
void recompute_normals_parallel(bs::anatomy::ProceduralBoneMesh& part, const std::vector<uint8_t>* locked = nullptr) {
  const size_t nv = part.positions.size() / 3u, nt = part.indices.size() / 3u;
  if (nv < 3u || nt == 0u || (locked != nullptr && part.normals.size() != nv * 3u)) return;
  if (locked == nullptr) part.normals.resize(nv * 3u);
  constexpr double kNormScale = 1.0e14;
  std::vector<int64_t> acc(nv * 3u, 0);
  bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
    for (size_t t = tb; t < te; ++t) {
      const uint32_t ia = part.indices[t * 3u], ib = part.indices[t * 3u + 1u], ic = part.indices[t * 3u + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const float ax = part.positions[ia * 3u], ay = part.positions[ia * 3u + 1u], az = part.positions[ia * 3u + 2u];
      const float e1x = part.positions[ib * 3u] - ax, e1y = part.positions[ib * 3u + 1u] - ay, e1z = part.positions[ib * 3u + 2u] - az;
      const float e2x = part.positions[ic * 3u] - ax, e2y = part.positions[ic * 3u + 1u] - ay, e2z = part.positions[ic * 3u + 2u] - az;
      const int64_t qx = std::llround(std::clamp(static_cast<double>(e1y * e2z - e1z * e2y) * kNormScale, -1.0e15, 1.0e15));
      const int64_t qy = std::llround(std::clamp(static_cast<double>(e1z * e2x - e1x * e2z) * kNormScale, -1.0e15, 1.0e15));
      const int64_t qz = std::llround(std::clamp(static_cast<double>(e1x * e2y - e1y * e2x) * kNormScale, -1.0e15, 1.0e15));
      for (uint32_t idx : {ia, ib, ic}) {
        std::atomic_ref<int64_t>(acc[idx * 3u]).fetch_add(qx, std::memory_order_relaxed);
        std::atomic_ref<int64_t>(acc[idx * 3u + 1u]).fetch_add(qy, std::memory_order_relaxed);
        std::atomic_ref<int64_t>(acc[idx * 3u + 2u]).fetch_add(qz, std::memory_order_relaxed);
      }
    }
  }, 4096u);
  const double eps = ((locked != nullptr) ? 1e-7 : 1e-8) * kNormScale;
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      if (locked != nullptr && i < locked->size() && (*locked)[i]) continue;
      const double dx = static_cast<double>(acc[i * 3u]), dy = static_cast<double>(acc[i * 3u + 1u]), dz = static_cast<double>(acc[i * 3u + 2u]);
      const double l = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (l > eps) {
        part.normals[i * 3u] = static_cast<float>(dx / l); part.normals[i * 3u + 1u] = static_cast<float>(dy / l); part.normals[i * 3u + 2u] = static_cast<float>(dz / l);
      } else if (locked == nullptr) {
        part.normals[i * 3u] = 0.0f; part.normals[i * 3u + 1u] = 1.0f; part.normals[i * 3u + 2u] = 0.0f;
      } else {
        const Vec3 fb = vnorm({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]});
        part.normals[i * 3u] = fb.x; part.normals[i * 3u + 1u] = fb.y; part.normals[i * 3u + 2u] = fb.z;
      }
    }
  }, 4096u);
}
inline void recompute_area_normals(bs::anatomy::ProceduralBoneMesh& part) { recompute_normals_parallel(part, nullptr); }
inline void recompute_interior_normals(bs::anatomy::ProceduralBoneMesh& part, const std::vector<uint8_t>& locked) { recompute_normals_parallel(part, &locked); }

struct PeriodicTile { float u_a = 0.0f, u_b = 0.0f, u0 = 0.0f, uW = 0.1f, v0 = 0.672f, vH = 0.064f; };

// Exact lateral UV side-band tiles synchronized 1:1 with `eval_body_atlas_texel` in procedural_skin_maps.cpp
constexpr PeriodicTile kTileTorso{0.009f, 0.215f, 0.024f, 0.176f, 0.672f, 0.064f};
constexpr PeriodicTile kTileLegs {0.009f, 0.215f, 0.024f, 0.176f, 0.750f, 0.064f};
constexpr PeriodicTile kTileArms {0.785f, 0.991f, 0.800f, 0.176f, 0.672f, 0.064f};
constexpr PeriodicTile kTileHands{0.785f, 0.885f, 0.793f, 0.084f, 0.750f, 0.064f};
constexpr PeriodicTile kTileFeet {0.893f, 0.991f, 0.901f, 0.082f, 0.750f, 0.064f};

inline Vec3 read_pos(const bs::anatomy::ProceduralBoneMesh& m, size_t i) noexcept {
  return {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
}

inline Vec3 read_nrm(const bs::anatomy::ProceduralBoneMesh& m, size_t i) noexcept {
  if (m.normals.size() != m.positions.size()) return {0.0f, 1.0f, 0.0f};
  return vnorm({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
}

inline void write_ao(bs::anatomy::ProceduralBoneMesh& m, size_t i, float ao_01, long lo = 48L, long hi = 252L) noexcept {
  if (i < m.vertex_ao.size()) {
    m.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), lo, hi));
  }
}

uint32_t duplicate_vertex_with_uv(bs::anatomy::ProceduralBoneMesh& part, uint32_t src, float new_u, float new_v) {
  const size_t nv = part.positions.size() / 3u;
  const bool has_n  = (part.normals.size() == nv * 3u), has_ao = (part.vertex_ao.size() == nv);
  const bool has_vm = (part.vertex_material.size() == nv), has_uv = (part.vertex_uv.size() == nv * 2u);
  const bool has_fb = (part.vertex_fiber_oct.size() == nv * 2u), has_ja = (part.vertex_joint_id.size() == nv);
  const bool has_jb = (part.vertex_joint_id_b.size() == nv), has_jw = (part.vertex_joint_w_a.size() == nv);
  const uint32_t dst = static_cast<uint32_t>(nv);
  const float px = part.positions[src * 3u], py = part.positions[src * 3u + 1u], pz = part.positions[src * 3u + 2u];
  part.positions.insert(part.positions.end(), {px, py, pz});
  if (has_n) { const float nx = part.normals[src * 3u], ny = part.normals[src * 3u + 1u], nz = part.normals[src * 3u + 2u]; part.normals.insert(part.normals.end(), {nx, ny, nz}); }
  if (has_ao) { const uint8_t v = part.vertex_ao[src]; part.vertex_ao.push_back(v); }
  if (has_vm) { const uint8_t v = part.vertex_material[src]; part.vertex_material.push_back(v); }
  if (has_uv) { part.vertex_uv.push_back(new_u); part.vertex_uv.push_back(new_v); }
  if (has_fb) { const int8_t f0 = part.vertex_fiber_oct[src * 2u], f1 = part.vertex_fiber_oct[src * 2u + 1u]; part.vertex_fiber_oct.push_back(f0); part.vertex_fiber_oct.push_back(f1); }
  if (has_ja) { const uint8_t v = part.vertex_joint_id[src]; part.vertex_joint_id.push_back(v); }
  if (has_jb) { const uint8_t v = part.vertex_joint_id_b[src]; part.vertex_joint_id_b.push_back(v); }
  if (has_jw) { const float v = part.vertex_joint_w_a[src]; part.vertex_joint_w_a.push_back(v); }
  return dst;
}

/// Detects open mesh boundary vertices + expands a 1-ring watertight lock in parallel (bit-exact!).
std::vector<uint8_t> collect_open_boundary_lock(
    const bs::anatomy::ProceduralBoneMesh& part,
    std::vector<uint8_t>* out_open_rim = nullptr) {
  const size_t nv = part.positions.size() / 3u, nt = part.indices.size() / 3u;
  std::vector<uint8_t> locked(nv, 0u);
  if (nv < 3u || nt == 0u) {
    if (out_open_rim != nullptr) *out_open_rim = locked;
    return locked;
  }
  std::vector<uint64_t> edges(nt * 3u);
  bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
    for (size_t t = tb; t < te; ++t) {
      const uint32_t tr[3] = {part.indices[t * 3u], part.indices[t * 3u + 1u], part.indices[t * 3u + 2u]};
      for (int e = 0; e < 3; ++e) {
        const uint32_t a = std::min(tr[e], tr[(e + 1) % 3]), b = std::max(tr[e], tr[(e + 1) % 3]);
        edges[t * 3u + static_cast<size_t>(e)] = (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
      }
    }
  }, 16384u);
  auto mark_range = [&](auto it0, auto it1) {
    std::sort(it0, it1);
    for (auto it = it0; it < it1;) {
      auto it2 = it + 1;
      while (it2 < it1 && *it2 == *it) ++it2;
      if (it2 - it == 1) {
        const uint32_t a = static_cast<uint32_t>(*it >> 32u), bv = static_cast<uint32_t>(*it & 0xFFFFFFFFu);
        if (a < nv) std::atomic_ref<uint8_t>(locked[a]).store(1u, std::memory_order_relaxed);
        if (bv < nv) std::atomic_ref<uint8_t>(locked[bv]).store(1u, std::memory_order_relaxed);
      }
      it = it2;
    }
  };
  if (nt < 16384u) {
    mark_range(edges.begin(), edges.end());
  } else {
    constexpr size_t kB = 16u;
    std::array<size_t, kB> cnt{}, off{};
    for (uint64_t ek : edges) ++cnt[(ek >> 32u) & (kB - 1u)];
    size_t sum = 0u;
    for (size_t b = 0u; b < kB; ++b) { off[b] = sum; sum += cnt[b]; }
    std::vector<uint64_t> bucketed(edges.size());
    auto cur = off;
    for (uint64_t ek : edges) bucketed[cur[(ek >> 32u) & (kB - 1u)]++] = ek;
    bs::parallel_for(0u, kB, [&](size_t b) {
      auto it0 = bucketed.begin() + static_cast<ptrdiff_t>(off[b]);
      mark_range(it0, it0 + static_cast<ptrdiff_t>(cnt[b]));
    }, 1u);
  }
  if (out_open_rim != nullptr) *out_open_rim = locked;
  std::vector<uint8_t> exp_lock = locked;
  bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
    for (size_t t = tb; t < te; ++t) {
      const uint32_t a = part.indices[t * 3u], b = part.indices[t * 3u + 1u], c = part.indices[t * 3u + 2u];
      if (a < nv && b < nv && c < nv && (locked[a] || locked[b] || locked[c])) {
        std::atomic_ref<uint8_t>(exp_lock[a]).store(1u, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(exp_lock[b]).store(1u, std::memory_order_relaxed);
        std::atomic_ref<uint8_t>(exp_lock[c]).store(1u, std::memory_order_relaxed);
      }
    }
  }, 16384u);
  return exp_lock;
}

/// Unwraps cylindrical periodic UV seams cleanly into each tile's padded apron (`[u_a, u_b]`), duplicating only
/// seam-crossing vertices so ZERO triangles ever streak across the atlas.
void unwrap_periodic_tile_seams(
    bs::anatomy::ProceduralBoneMesh& part,
    const PeriodicTile& tile,
    const std::vector<float>& raw_tu,
    const std::vector<uint8_t>& tri_active) {
  const size_t nt = part.indices.size() / 3u;
  if (nt == 0u || part.vertex_uv.empty()) return;
  std::unordered_map<uint64_t, uint32_t> seam_dup;
  seam_dup.reserve(256u);

  auto get_shifted = [&](uint32_t v_idx, int shift_dir) -> uint32_t {
    const uint64_t key = (static_cast<uint64_t>(v_idx) << 2u) | static_cast<uint64_t>(shift_dir > 0 ? 1u : 2u);
    const auto it = seam_dup.find(key);
    if (it != seam_dup.end()) return it->second;
    const float tu_new = raw_tu[v_idx] + static_cast<float>(shift_dir);
    const float u_new = std::clamp(tile.u0 + tu_new * tile.uW, tile.u_a, tile.u_b);
    const float v_orig = part.vertex_uv[v_idx * 2u + 1u];
    const uint32_t nv_id = duplicate_vertex_with_uv(part, v_idx, u_new, v_orig);
    seam_dup.emplace(key, nv_id);
    return nv_id;
  };

  for (size_t t = 0u; t < nt; ++t) {
    if (t >= tri_active.size() || !tri_active[t]) continue;
    uint32_t* tri = &part.indices[t * 3u];
    if (tri[0] >= raw_tu.size() || tri[1] >= raw_tu.size() || tri[2] >= raw_tu.size()) continue;
    const float ta = raw_tu[tri[0]], tb = raw_tu[tri[1]], tc = raw_tu[tri[2]];
    const float mn = std::min({ta, tb, tc});
    const float mx = std::max({ta, tb, tc});
    if (mx - mn <= 0.50f) continue;
    // Shift vertices on the minor side into the periodic apron `[u_a, u_b]`
    int n_lo = (ta < 0.5f ? 1 : 0) + (tb < 0.5f ? 1 : 0) + (tc < 0.5f ? 1 : 0);
    const bool shift_lo_up = (n_lo <= 1) || ((mn + 1.0f) <= 1.09f);
    for (int k = 0; k < 3; ++k) {
      const float tk = raw_tu[tri[k]];
      if (shift_lo_up && tk < 0.5f) {
        tri[k] = get_shifted(tri[k], +1);
      } else if (!shift_lo_up && tk >= 0.5f) {
        tri[k] = get_shifted(tri[k], -1);
      }
    }
  }
}

/// Refines 4x-subdivided ear pinna `vertex_ao` strictly on lateral auricle vertices (`adu >= 0.228`),
/// enhancing concha/scapha/meatus depth & thin-cartilage helix/lobule warm translucency with ZERO front-face touch.
void refine_auricle_pinna_micro_shading(bs::anatomy::ProceduralBoneMesh& head) {
  const size_t nv = head.positions.size() / 3u;
  if (nv < 100u || head.vertex_uv.size() != nv * 2u || head.vertex_ao.size() != nv) return;
  struct Box { Vec3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f}; size_t cnt = 0u; };
  Box bL{}, bR{};
  for (size_t i = 0u; i < nv; ++i) {
    const float adu = std::fabs(head.vertex_uv[i * 2u] - 0.50f), v = head.vertex_uv[i * 2u + 1u];
    if (adu < 0.228f || v < 0.415f || v > 0.650f) continue;
    const Vec3 p = read_pos(head, i);
    Box& bx = (p.x >= 0.0f) ? bL : bR;
    bx.mn.x = std::min(bx.mn.x, p.x); bx.mx.x = std::max(bx.mx.x, p.x);
    bx.mn.y = std::min(bx.mn.y, p.y); bx.mx.y = std::max(bx.mx.y, p.y);
    bx.mn.z = std::min(bx.mn.z, p.z); bx.mx.z = std::max(bx.mx.z, p.z);
    ++bx.cnt;
  }
  if (bL.cnt < 20u || bR.cnt < 20u) return;

  bs::parallel_for(0u, nv, [&](size_t i) {
    const float adu = std::fabs(head.vertex_uv[i * 2u] - 0.50f);
    const float v = head.vertex_uv[i * 2u + 1u];
    const float ear_g = smoothstep01(0.228f, 0.242f, adu) * smoothstep01(0.415f, 0.445f, v) *
                        (1.0f - smoothstep01(0.618f, 0.650f, v));
    if (ear_g < 0.01f) return;
    const Vec3 p = read_pos(head, i);
    const Vec3 n = read_nrm(head, i);
    const bool is_l = (p.x >= 0.0f);
    const float sx = is_l ? 1.0f : -1.0f;
    const Box& b = is_l ? bL : bR;
    const float v_y = clamp01((p.y - b.mn.y) / std::max(0.025f, b.mx.y - b.mn.y));
    const float u_z = clamp01((b.mx.z - p.z) / std::max(0.012f, b.mx.z - b.mn.z));
    const float lat_front = smoothstep01(-0.25f, 0.28f, n.z * 0.48f + (n.x * sx) * 0.88f);
    const float meatus_w = std::exp(-std::pow((u_z - 0.26f) / 0.10f, 2.0f)) * std::exp(-std::pow((v_y - 0.41f) / 0.095f, 2.0f));
    const float concha_w = std::exp(-std::pow((u_z - 0.34f) / 0.15f, 2.0f)) * std::exp(-std::pow((v_y - 0.47f) / 0.155f, 2.0f));
    const float scapha_w = std::exp(-std::pow((u_z - 0.75f) / 0.075f, 2.0f)) * smoothstep01(0.32f, 0.48f, v_y) * (1.0f - smoothstep01(0.80f, 0.94f, v_y));
    const float tri_w = std::exp(-std::pow((u_z - 0.46f) / 0.105f, 2.0f)) * std::exp(-std::pow((v_y - 0.77f) / 0.075f, 2.0f));
    const float helix_w = clamp01(std::max(smoothstep01(0.79f, 0.94f, u_z) * smoothstep01(0.24f, 0.42f, v_y),
                                           smoothstep01(0.81f, 0.95f, v_y) * smoothstep01(0.24f, 0.82f, u_z)));
    const float lobe_w = (1.0f - smoothstep01(0.08f, 0.30f, v_y)) * smoothstep01(0.15f, 0.55f, u_z);
    float ao = static_cast<float>(head.vertex_ao[i]) / 255.0f;
    ao -= (0.20f * meatus_w + 0.14f * concha_w + 0.10f * scapha_w + 0.09f * tri_w) * lat_front * ear_g;
    ao += (0.048f * helix_w + 0.042f * lobe_w) * lat_front * ear_g;
    write_ao(head, i, clamp01(ao), 26L, 253L);
  }, 4096u);
}

/// Applies subtle pose-invariant anatomical relief, AO & seamless periodic atlas UVs to Torso, Limbs, Hands & Feet.
void apply_body_and_limb_skin_atlas_and_relief(
    bs::anatomy::ProceduralSkeleton& skel,
    float head_collar_y,
    float age_years,
    bool is_male_skin) {
  using J = bs::anatomy::RigJointId;
  using M = bs::anatomy::BoneMaterialKind;
  const float age_01 = clamp01((age_years - 20.0f) / 60.0f);
  const float ger_90 = smoothstep01(58.0f, 92.0f, age_years);
  const float hs = std::clamp(skel.landmarks.height_scale, 0.75f, 1.35f);

  // 1. Torso (`Skin_IntegumentTorso` -> Tile 0)
  for (auto& part : skel.parts) {
    if (part.name != "Skin_IntegumentTorso") continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv < 20u || part.indices.size() < 3u) continue;
    if (part.normals.size() != nv * 3u) recompute_area_normals(part);
    if (part.vertex_ao.size() != nv) part.vertex_ao.assign(nv, 234u);

    float y_lo = 1e9f, y_hi = -1e9f;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    Vec3 c_pel{}, c_thx{}, c_crv{};
    size_t n_pel = 0u, n_thx = 0u, n_crv = 0u;
    const bool has_tj = (part.vertex_joint_id.size() == nv);
    const bool has_tjb = (part.vertex_joint_id_b.size() == nv), has_twa = (part.vertex_joint_w_a.size() == nv);
    for (size_t i = 0u; i < nv; ++i) {
      const Vec3 p = read_pos(part, i);
      y_lo = std::min(y_lo, p.y); y_hi = std::max(y_hi, p.y);
      sx += p.x; sy += p.y; sz += p.z;
      if (has_tj) {
        const uint8_t ja = part.vertex_joint_id[i], jb = has_tjb ? part.vertex_joint_id_b[i] : ja;
        const uint8_t dj = (has_tjb && has_twa && part.vertex_joint_w_a[i] < 0.5f) ? jb : ja;
        if (dj == static_cast<uint8_t>(J::PelvisRoot)) { c_pel = c_pel + p; ++n_pel; }
        else if (dj == static_cast<uint8_t>(J::Thorax)) { c_thx = c_thx + p; ++n_thx; }
        else if (dj == static_cast<uint8_t>(J::Cervical)) { c_crv = c_crv + p; ++n_crv; }
      }
    }
    const float cx = static_cast<float>(sx / static_cast<double>(nv));
    const float cy = static_cast<float>(sy / static_cast<double>(nv));
    const float cz = static_cast<float>(sz / static_cast<double>(nv));
    const Vec3 c_tor{cx, cy, cz};
    Vec3 ax_up{0.0f, 1.0f, 0.0f};
    if (n_pel >= 8u && (n_crv >= 8u || n_thx >= 8u)) {
      const Vec3 p_lo = c_pel * (1.0f / static_cast<float>(n_pel));
      const Vec3 p_hi = (n_crv >= 8u) ? (c_crv * (1.0f / static_cast<float>(n_crv))) : (c_thx * (1.0f / static_cast<float>(n_thx)));
      if (vlen(p_hi - p_lo) > 0.12f * hs) ax_up = vnorm(p_hi - p_lo, {0.0f, 1.0f, 0.0f});
    }
    // Preserve bit-exact world-Y in upright poses; use live Pelvis->Cervical axis in inverted/folded poses!
    const bool torso_upright = (ax_up.y > 0.70f);
    const Vec3 ref_r = (std::fabs(ax_up.x) < 0.85f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f};
    const Vec3 ax_right = torso_upright ? Vec3{1.0f, 0.0f, 0.0f} : vnorm(ref_r - ax_up * vdot(ref_r, ax_up), {1.0f, 0.0f, 0.0f});
    const Vec3 ax_fwd = torso_upright ? Vec3{0.0f, 0.0f, 1.0f} : vnorm(vcross(ax_right, ax_up), {0.0f, 0.0f, 1.0f});
    float s_lo = 1e9f, s_hi = -1e9f;
    if (!torso_upright) {
      for (size_t i = 0u; i < nv; ++i) {
        const float sv = vdot(read_pos(part, i) - c_tor, ax_up);
        s_lo = std::min(s_lo, sv); s_hi = std::max(s_hi, sv);
      }
    }
    const float y_top = (head_collar_y < 1e8f) ? std::min(y_hi, head_collar_y + 0.025f * hs) : y_hi;
    const float y_span = torso_upright ? std::max(0.25f, y_top - y_lo) : std::max(0.25f, (s_hi - 0.020f * hs) - s_lo);

    part.vertex_uv.resize(nv * 2u, 0.0f);
    std::vector<float> raw_tu(nv, 0.5f);
    const std::vector<uint8_t> tor_locked = (ger_90 > 0.0f) ? collect_open_boundary_lock(part) : std::vector<uint8_t>{};
    std::atomic<bool> tor_disp{false};
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    bool loc_disp = false;
    for (size_t i = b; i < e; ++i) {
      const Vec3 p = read_pos(part, i), n = read_nrm(part, i), rel_t = p - c_tor;
      const float v_n = torso_upright ? clamp01((p.y - y_lo) / y_span) : clamp01((vdot(rel_t, ax_up) - s_lo) / y_span);
      const float dx_loc = torso_upright ? (p.x - cx) : vdot(rel_t, ax_right);
      const float dz_loc = torso_upright ? (p.z - cz) : vdot(rel_t, ax_fwd);
      const float nz_loc = torso_upright ? n.z : vdot(n, ax_fwd);
      const float th = std::atan2(dx_loc, dz_loc);
      const float t_u = clamp01(0.5f + th / (2.0f * kPiMd));
      raw_tu[i] = t_u;
      part.vertex_uv[i * 2u + 0u] = std::clamp(kTileTorso.u0 + t_u * kTileTorso.uW, kTileTorso.u_a, kTileTorso.u_b);
      part.vertex_uv[i * 2u + 1u] = kTileTorso.v0 + v_n * kTileTorso.vH;

      // Subtle posterior spinal erector-spinae midline furrow & scapular border AO (strictly below neck collar!)
      if (v_n > 0.20f && v_n < 0.86f && nz_loc < -0.25f) {
        const float back_w = smoothstep01(-0.25f, -0.72f, nz_loc);
        const float dx_m = std::fabs(dx_loc) / hs;
        const float spine_ao = std::exp(-std::pow(dx_m / 0.022f, 2.0f)) * smoothstep01(0.22f, 0.36f, v_n) *
                               (1.0f - smoothstep01(0.74f, 0.86f, v_n)) * back_w;
        const float scap_ao = std::exp(-std::pow((dx_m - 0.088f) / 0.028f, 2.0f)) *
                              std::exp(-std::pow((v_n - 0.62f) / 0.065f, 2.0f)) * back_w;
        if (spine_ao > 0.01f || scap_ao > 0.01f) {
          const float ao0 = static_cast<float>(part.vertex_ao[i]) / 255.0f;
          write_ao(part, i, clamp01(ao0 - spine_ao * 0.048f - scap_ao * 0.032f), 96L, 252L);
        }
      }
      // 90y locked-cuff-safe torso micro-relief (0.20-0.38 mm) & deepened crepe/umbilical AO (zero for age <= 58!)
      if (ger_90 > 0.0f && !tor_locked[i] && v_n > 0.08f && v_n < 0.89f) {
        const float cth = std::cos(th);
        const float sth = std::sin(th);
        const float front_w = smoothstep01(0.15f, 0.65f, nz_loc);
        const float back_w = smoothstep01(0.15f, 0.65f, -nz_loc);
        const float decol_e = smoothstep01(0.56f, 0.64f, v_n) * (1.0f - smoothstep01(0.80f, 0.86f, v_n)) * front_w;
        const float decol_w = std::sin(std::fabs(sth) * 110.0f + v_n * 85.0f) * decol_e;
        const float abd_e = smoothstep01(0.16f, 0.24f, v_n) * (1.0f - smoothstep01(0.44f, 0.50f, v_n)) *
                            front_w * (1.0f - smoothstep01(0.55f, 0.80f, std::fabs(sth)));
        const float abd_w = std::sin((v_n - 0.20f) * 165.0f + 0.35f * std::sin(sth * 8.0f)) * abd_e;
        const float umb_e = std::exp(-std::pow(sth / 0.085f, 2.0f)) *
                            std::exp(-std::pow((v_n - 0.355f) / 0.020f, 2.0f)) * smoothstep01(0.65f, 0.95f, cth);
        const float back_f = std::sin(v_n * 145.0f + std::fabs(sth) * 48.0f) * back_w *
                             smoothstep01(0.10f, 0.18f, v_n) * (1.0f - smoothstep01(0.66f, 0.74f, v_n));
        const float disp_t = std::clamp(
            (decol_w * 0.00022f + abd_w * 0.00030f - umb_e * 0.00038f + back_f * 0.00022f) * ger_90 * hs,
            -0.00040f, 0.00040f);
        if (std::fabs(disp_t) > 1e-6f && std::isfinite(disp_t)) {
          part.positions[i * 3u]      += n.x * disp_t;
          part.positions[i * 3u + 1u] += n.y * disp_t;
          part.positions[i * 3u + 2u] += n.z * disp_t;
          loc_disp = true;
        }
        const float ao_t = (decol_e * 0.024f + std::max(0.0f, -abd_w) * 0.044f +
                            umb_e * 0.105f + std::max(0.0f, -back_f) * 0.036f) * ger_90;
        if (ao_t > 0.003f) {
          const float ao0 = static_cast<float>(part.vertex_ao[i]) / 255.0f;
          write_ao(part, i, clamp01(ao0 - ao_t), 72L, 252L);
        }
      }
    }
    if (loc_disp) tor_disp.store(true, std::memory_order_relaxed);
    }, 2048u);
    if (tor_disp.load(std::memory_order_relaxed)) recompute_interior_normals(part, tor_locked);
    const std::vector<uint8_t> all_active(part.indices.size() / 3u, 1u);
    unwrap_periodic_tile_seams(part, kTileTorso, raw_tu, all_active);
    hannah_skin_detail::sculpt_female_nac_on_torso(skel, part, age_years, hs, is_male_skin);
  }

  // 2. Limbs (`Skin_IntegumentLimbs` -> Tile 1 Legs + Tile 2 Arms)
  for (auto& part : skel.parts) {
    if (part.name != "Skin_IntegumentLimbs") continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv < 20u || part.indices.size() < 3u) continue;
    if (part.normals.size() != nv * 3u) recompute_area_normals(part);
    if (part.vertex_ao.size() != nv) part.vertex_ao.assign(nv, 234u);
    const bool has_j = (part.vertex_joint_id.size() == nv);
    const bool has_jb = (part.vertex_joint_id_b.size() == nv);
    const bool has_wa = (part.vertex_joint_w_a.size() == nv);
    const std::vector<uint8_t> locked = collect_open_boundary_lock(part);

    // 4 anatomical limb slots: 0=ArmL, 1=ArmR, 2=LegL, 3=LegR
    struct LimbStats {
      Vec3 sum_up{}, sum_lo{}, sum_mid{};
      size_t n_up = 0u, n_lo = 0u, n_mid = 0u;
      Vec3 c_mid{}, axis_up{0.0f, 1.0f, 0.0f}, axis_lo{0.0f, -1.0f, 0.0f};
      float len_up = 0.25f, len_lo = 0.25f;
    };
    std::array<LimbStats, 4> ls{};
    std::vector<uint8_t> v_slot(nv, 2u);
    for (size_t i = 0u; i < nv; ++i) {
      const Vec3 p = read_pos(part, i);
      uint8_t slot = (p.x >= 0.0f) ? 2u : 3u;
      bool is_up_seg = true, is_blend = false, classified = false;
      if (has_j) {
        const uint8_t ja_raw = part.vertex_joint_id[i];
        const uint8_t jb_raw = has_jb ? part.vertex_joint_id_b[i] : ja_raw;
        const bool swap_dom = (has_jb && has_wa && part.vertex_joint_w_a[i] < 0.5f && jb_raw != ja_raw);
        const uint8_t ja = swap_dom ? jb_raw : ja_raw;
        const uint8_t jb = swap_dom ? ja_raw : jb_raw;
        const bool a_ul = (ja == static_cast<uint8_t>(J::UpperArmL) || ja == static_cast<uint8_t>(J::ShoulderL)) ||
                          (ja == static_cast<uint8_t>(J::Thorax) &&
                           (jb == static_cast<uint8_t>(J::ShoulderL) || jb == static_cast<uint8_t>(J::UpperArmL)));
        const bool a_fl = (ja == static_cast<uint8_t>(J::ForearmL) || ja == static_cast<uint8_t>(J::HandL));
        const bool a_ur = (ja == static_cast<uint8_t>(J::UpperArmR) || ja == static_cast<uint8_t>(J::ShoulderR)) ||
                          (ja == static_cast<uint8_t>(J::Thorax) &&
                           (jb == static_cast<uint8_t>(J::ShoulderR) || jb == static_cast<uint8_t>(J::UpperArmR)));
        const bool a_fr = (ja == static_cast<uint8_t>(J::ForearmR) || ja == static_cast<uint8_t>(J::HandR));
        const bool l_tl = (ja == static_cast<uint8_t>(J::ThighL));
        const bool l_sl = (ja == static_cast<uint8_t>(J::LowerLegL) || ja == static_cast<uint8_t>(J::FootL));
        const bool l_tr = (ja == static_cast<uint8_t>(J::ThighR));
        const bool l_sr = (ja == static_cast<uint8_t>(J::LowerLegR) || ja == static_cast<uint8_t>(J::FootR));
        if (a_ul || a_fl) {
          slot = 0u; is_up_seg = a_ul; classified = true;
          is_blend = (ja == static_cast<uint8_t>(J::UpperArmL) && jb == static_cast<uint8_t>(J::ForearmL)) ||
                     (ja == static_cast<uint8_t>(J::ForearmL) && jb == static_cast<uint8_t>(J::UpperArmL));
        } else if (a_ur || a_fr) {
          slot = 1u; is_up_seg = a_ur; classified = true;
          is_blend = (ja == static_cast<uint8_t>(J::UpperArmR) && jb == static_cast<uint8_t>(J::ForearmR)) ||
                     (ja == static_cast<uint8_t>(J::ForearmR) && jb == static_cast<uint8_t>(J::UpperArmR));
        } else if (l_tl || l_sl) {
          slot = 2u; is_up_seg = l_tl; classified = true;
          is_blend = (ja == static_cast<uint8_t>(J::ThighL) && jb == static_cast<uint8_t>(J::LowerLegL)) ||
                     (ja == static_cast<uint8_t>(J::LowerLegL) && jb == static_cast<uint8_t>(J::ThighL));
        } else if (l_tr || l_sr) {
          slot = 3u; is_up_seg = l_tr; classified = true;
          is_blend = (ja == static_cast<uint8_t>(J::ThighR) && jb == static_cast<uint8_t>(J::LowerLegR)) ||
                     (ja == static_cast<uint8_t>(J::LowerLegR) && jb == static_cast<uint8_t>(J::ThighR));
        } else if (ja == static_cast<uint8_t>(J::PelvisRoot) || ja == static_cast<uint8_t>(J::Lumbar)) {
          // Upper-hip / trochanteric limb cuff vertices weighted to Pelvis ALWAYS belong to Legs, never Arms!
          if (jb == static_cast<uint8_t>(J::ThighL)) slot = 2u;
          else if (jb == static_cast<uint8_t>(J::ThighR)) slot = 3u;
          else slot = (p.x >= 0.0f) ? 2u : 3u;
          is_up_seg = true;
          classified = true;
        }
      }
      if (!classified) {
        const float y_arm_min = skel.landmarks.symphysis_center[1] + 0.24f * hs;
        const bool arm_fb = (std::fabs(p.x) > 0.155f * hs && p.y > y_arm_min);
        slot = arm_fb ? ((p.x >= 0.0f) ? 0u : 1u) : ((p.x >= 0.0f) ? 2u : 3u);
        is_up_seg = (p.y > (arm_fb ? (y_arm_min + 0.18f * hs) : (skel.landmarks.symphysis_center[1] - 0.36f * hs)));
      }
      v_slot[i] = slot;
      auto& st = ls[slot];
      if (is_up_seg) { st.sum_up = st.sum_up + p; ++st.n_up; }
      else           { st.sum_lo = st.sum_lo + p; ++st.n_lo; }
      if (is_blend)  { st.sum_mid = st.sum_mid + p; ++st.n_mid; }
    }
    for (size_t s = 0u; s < 4u; ++s) {
      auto& st = ls[s];
      const Vec3 cu = (st.n_up > 0u) ? (st.sum_up * (1.0f / static_cast<float>(st.n_up))) : Vec3{0.0f, 0.0f, 0.0f};
      const Vec3 cl = (st.n_lo > 0u) ? (st.sum_lo * (1.0f / static_cast<float>(st.n_lo))) : Vec3{0.0f, -0.3f, 0.0f};
      st.c_mid = (st.n_mid >= 6u) ? (st.sum_mid * (1.0f / static_cast<float>(st.n_mid))) : ((cu + cl) * 0.5f);
      st.axis_up = vnorm(cu - st.c_mid, {0.0f, 1.0f, 0.0f});
      st.axis_lo = vnorm(cl - st.c_mid, {0.0f, -1.0f, 0.0f});
    }
    std::array<float, 4> max_up{0.15f, 0.15f, 0.25f, 0.25f};
    std::array<float, 4> max_lo{0.15f, 0.15f, 0.25f, 0.25f};
    for (size_t i = 0u; i < nv; ++i) {
      const uint8_t s = v_slot[i];
      const Vec3 d = read_pos(part, i) - ls[s].c_mid;
      max_up[s] = std::max(max_up[s], vdot(d, ls[s].axis_up));
      max_lo[s] = std::max(max_lo[s], vdot(d, ls[s].axis_lo));
    }
    for (size_t s = 0u; s < 4u; ++s) {
      ls[s].len_up = std::max(0.12f, max_up[s]);
      ls[s].len_lo = std::max(0.12f, max_lo[s]);
    }

    part.vertex_uv.resize(nv * 2u, 0.0f);
    std::vector<float> raw_tu(nv, 0.5f);
    std::atomic<bool> any_disp{false};
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    bool loc_disp = false;
    for (size_t i = b; i < e; ++i) {
      const uint8_t s = v_slot[i];
      const bool is_arm = (s <= 1u);
      const bool is_left = (s == 0u || s == 2u);
      const auto& st = ls[s];
      const Vec3 p = read_pos(part, i);
      const Vec3 n = read_nrm(part, i);
      const Vec3 d = p - st.c_mid;
      const float tu_p = vdot(d, st.axis_up) / st.len_up;
      const float tl_p = vdot(d, st.axis_lo) / st.len_lo;
      // C1-smooth blend across bent elbow/knee joint (`tu_p == tl_p`) so UV azimuth `th` and `v_n`
      // never snap discontinuously by 90 deg across flexed joints!
      const float w_up = smoothstep01(-0.08f, 0.08f, tu_p - tl_p);
      const float v_n = clamp01(0.50f + 0.50f * (w_up * clamp01(tu_p) - (1.0f - w_up) * clamp01(tl_p)));
      const Vec3 seg_ax = vnorm(st.axis_up * w_up + (st.axis_lo * -1.0f) * (1.0f - w_up), st.axis_up);
      const Vec3 p_up = st.c_mid + st.axis_up * std::max(0.0f, vdot(d, st.axis_up));
      const Vec3 p_lo = st.c_mid + st.axis_lo * std::max(0.0f, vdot(d, st.axis_lo));
      const Vec3 p_axis = p_up * w_up + p_lo * (1.0f - w_up);
      const Vec3 r_vec = p - p_axis;
      const Vec3 ref_fwd = is_arm ? Vec3{0.0f, 0.0f, -1.0f} : Vec3{0.0f, 0.0f, 1.0f};
      const Vec3 e_fwd = vnorm(ref_fwd - seg_ax * vdot(ref_fwd, seg_ax), {0.0f, 0.0f, is_arm ? -1.0f : 1.0f});
      const Vec3 lat_raw = {is_left ? 1.0f : -1.0f, 0.0f, 0.0f};
      const Vec3 e_lat = vnorm(lat_raw - seg_ax * vdot(lat_raw, seg_ax), lat_raw);
      const float th = std::atan2(vdot(r_vec, e_lat), vdot(r_vec, e_fwd));
      const float t_u = clamp01(0.5f + th / (2.0f * kPiMd));
      raw_tu[i] = t_u;
      const PeriodicTile& tile = is_arm ? kTileArms : kTileLegs;
      part.vertex_uv[i * 2u + 0u] = std::clamp(tile.u0 + t_u * tile.uW, tile.u_a, tile.u_b);
      part.vertex_uv[i * 2u + 1u] = tile.v0 + v_n * tile.vH;

      // Subtle 3D articular & anatomical surface micro-relief & contour AO on unlocked interior vertices
      if (!locked[i] && v_n > 0.04f && v_n < 0.90f) {
        const float cth = std::cos(th);
        const float sth = std::sin(th);
        float disp_m = 0.0f;
        float ao_drop = 0.0f;
        if (!is_arm) {
          // Legs: patella rim, parapatellar hollows, tibial tuberosity & crest, popliteal fossa,
          // gastrocnemius inter-head groove & distal Achilles tendon / retromalleolar paratenon grooves
          const float post_w = smoothstep01(0.25f, 0.80f, -cth);
          const float ant_w = smoothstep01(0.25f, 0.80f, cth);
          const float pop_env = std::exp(-std::pow((v_n - 0.50f) / 0.042f, 2.0f)) * post_w;
          const float pop_wave = std::pow(1.0f - std::fabs(std::sin((v_n - 0.50f) * 115.0f)), 3.2f) * pop_env;
          const float pat_dome = std::exp(-std::pow(sth / 0.38f, 2.0f)) *
                                 std::exp(-std::pow((v_n - 0.495f) / 0.038f, 2.0f)) * ant_w;
          const float pat_ring = std::exp(-std::pow((std::fabs(sth) - 0.58f) / 0.22f, 2.0f)) *
                                 std::exp(-std::pow((v_n - 0.490f) / 0.052f, 2.0f)) * ant_w;
          const float sup_pat = std::sin((v_n - 0.545f) * 95.0f) * std::exp(-std::pow((v_n - 0.545f) / 0.036f, 2.0f)) * ant_w;
          const float tib_tub = std::exp(-std::pow(sth / 0.30f, 2.0f)) *
                                std::exp(-std::pow((v_n - 0.435f) / 0.028f, 2.0f)) * ant_w;
          const float shin_env = smoothstep01(0.11f, 0.17f, v_n) * (1.0f - smoothstep01(0.37f, 0.42f, v_n));
          const float tib_crest = std::exp(-std::pow(sth / 0.22f, 2.0f)) * shin_env * smoothstep01(0.55f, 0.92f, cth);
          const float gas_grv = std::exp(-std::pow(sth / 0.20f, 2.0f)) *
                                smoothstep01(0.27f, 0.32f, v_n) * (1.0f - smoothstep01(0.39f, 0.44f, v_n)) * post_w;
          const float ach_env = smoothstep01(0.05f, 0.10f, v_n) * (1.0f - smoothstep01(0.21f, 0.27f, v_n)) * post_w;
          const float ach_cord = std::exp(-std::pow(sth / 0.22f, 2.0f)) * ach_env;
          const float ach_grv = std::exp(-std::pow((std::fabs(sth) - 0.58f) / 0.18f, 2.0f)) * ach_env;
          disp_m = std::clamp(
              (-pop_wave * (0.00024f + 0.00014f * age_01) + sup_pat * (0.00010f + 0.00008f * age_01) +
               pat_dome * 0.00026f - pat_ring * 0.00022f + tib_tub * 0.00020f + tib_crest * 0.00026f -
               gas_grv * 0.00020f + ach_cord * 0.00026f - ach_grv * 0.00026f) * hs,
              -0.00042f * hs, 0.00042f * hs);
          ao_drop = pop_env * 0.058f + pop_wave * 0.045f + pat_ring * 0.050f + gas_grv * 0.032f + ach_grv * 0.048f;
        } else {
          // Arms: posterior olecranon tip + para-olecranon dimples, antecubital crease & wrist tendons
          const float ext_w = smoothstep01(0.25f, 0.80f, cth);
          const float flx_w = smoothstep01(0.25f, 0.80f, -cth);
          const float olec_env = std::exp(-std::pow((v_n - 0.50f) / 0.050f, 2.0f)) * ext_w;
          const float ante_env = std::exp(-std::pow((v_n - 0.50f) / 0.038f, 2.0f)) * flx_w;
          const float olec_w = std::sin((v_n - 0.50f) * 120.0f) * olec_env;
          const float olec_tip = std::exp(-std::pow(sth / 0.34f, 2.0f)) *
                                 std::exp(-std::pow((v_n - 0.505f) / 0.034f, 2.0f)) * ext_w;
          const float olec_dim = std::exp(-std::pow((std::fabs(sth) - 0.62f) / 0.18f, 2.0f)) * olec_env;
          const float ante_c = std::pow(1.0f - std::fabs(std::sin((v_n - 0.50f) * 135.0f)), 3.6f) * ante_env;
          const float wr_ten = std::cos(sth * 14.0f) * smoothstep01(0.06f, 0.11f, v_n) *
                               (1.0f - smoothstep01(0.24f, 0.30f, v_n)) * (0.5f * flx_w + 0.35f * ext_w);
          disp_m = std::clamp(
              (olec_w * (0.00015f + 0.00010f * age_01) + olec_tip * 0.00022f - olec_dim * 0.00018f -
               ante_c * (0.00018f + 0.00009f * age_01) + wr_ten * 0.00014f) * hs,
              -0.00038f * hs, 0.00038f * hs);
          ao_drop = olec_env * 0.036f + olec_dim * 0.038f + ante_env * 0.052f + ante_c * 0.040f;
        }
        if (std::fabs(disp_m) > 1e-6f && std::isfinite(disp_m)) {
          part.positions[i * 3u]      += n.x * disp_m;
          part.positions[i * 3u + 1u] += n.y * disp_m;
          part.positions[i * 3u + 2u] += n.z * disp_m;
          loc_disp = true;
        }
        if (ao_drop > 0.003f) {
          const float ao0 = static_cast<float>(part.vertex_ao[i]) / 255.0f;
          write_ao(part, i, clamp01(ao0 - ao_drop), 96L, 252L);
        }
      }
      // 90y locked-cuff-safe limb micro-relief (0.20-0.38 mm) & deepened knee/elbow/crepe AO (zero for age <= 58!)
      if (ger_90 > 0.0f && !locked[i] && v_n > 0.06f && v_n < 0.94f) {
        const float cth = std::cos(th);
        const float sth = std::sin(th);
        float disp_g = 0.0f;
        float ao_g = 0.0f;
        if (!is_arm) {
          const float sup_e = smoothstep01(0.490f, 0.525f, v_n) * (1.0f - smoothstep01(0.585f, 0.625f, v_n)) *
                              smoothstep01(0.18f, 0.75f, cth);
          const float sup_r = std::sin(((v_n - 0.50f) + 0.022f * sth * sth) * 145.0f) * sup_e;
          const float pop_e = std::exp(-std::pow((v_n - 0.50f) / 0.046f, 2.0f)) * smoothstep01(0.18f, 0.75f, -cth);
          const float pop_r = std::pow(1.0f - std::fabs(std::sin((v_n - 0.50f) * 115.0f)), 2.8f) * pop_e;
          const float med_e = smoothstep01(0.58f, 0.66f, v_n) * (1.0f - smoothstep01(0.84f, 0.90f, v_n)) *
                              smoothstep01(-0.10f, 0.68f, -sth);
          const float med_r = std::sin(sth * 85.0f + cth * 55.0f + v_n * 32.0f) * med_e;
          disp_g = std::clamp((sup_r * 0.00020f - pop_r * 0.00018f + med_r * 0.00016f) * ger_90 * hs,
                              -0.00028f, 0.00028f);
          ao_g = (sup_e * 0.028f + std::max(0.0f, -sup_r) * 0.025f + pop_r * 0.042f + med_e * 0.018f) * ger_90;
        } else {
          const float bat_e = smoothstep01(0.54f, 0.62f, v_n) * (1.0f - smoothstep01(0.82f, 0.88f, v_n)) *
                              clamp01(smoothstep01(0.05f, 0.70f, cth) * 0.80f + smoothstep01(-0.10f, 0.68f, -sth) * 0.90f);
          const float bat_r = std::sin(sth * 85.0f + cth * 70.0f + v_n * 28.0f) * bat_e;
          const float ol_e = std::exp(-std::pow((v_n - 0.50f) / 0.056f, 2.0f)) * smoothstep01(0.15f, 0.75f, cth);
          const float ol_r = std::sin((v_n - 0.50f) * 125.0f) * ol_e;
          const float an_e = std::exp(-std::pow((v_n - 0.50f) / 0.044f, 2.0f)) * smoothstep01(0.15f, 0.75f, -cth);
          const float an_r = std::pow(1.0f - std::fabs(std::sin((v_n - 0.50f) * 130.0f)), 3.0f) * an_e;
          const float fr_e = smoothstep01(0.08f, 0.14f, v_n) * (1.0f - smoothstep01(0.40f, 0.46f, v_n));
          const float fr_r = std::sin(v_n * 125.0f + sth * 60.0f) * fr_e;
          disp_g = std::clamp((bat_r * 0.00018f + ol_r * 0.00020f - an_r * 0.00016f + fr_r * 0.00014f) * ger_90 * hs,
                              -0.00028f, 0.00028f);
          ao_g = (bat_e * 0.020f + ol_e * 0.032f + an_r * 0.038f + std::max(0.0f, -fr_r) * 0.015f) * ger_90;
        }
        if (std::fabs(disp_g) > 1e-6f && std::isfinite(disp_g)) {
          part.positions[i * 3u]      += n.x * disp_g;
          part.positions[i * 3u + 1u] += n.y * disp_g;
          part.positions[i * 3u + 2u] += n.z * disp_g;
          loc_disp = true;
        }
        if (ao_g > 0.003f) {
          const float ao0 = static_cast<float>(part.vertex_ao[i]) / 255.0f;
          write_ao(part, i, clamp01(ao0 - ao_g), 72L, 252L);
        }
      }
    }
    if (loc_disp) any_disp.store(true, std::memory_order_relaxed);
    }, 2048u);
    if (any_disp.load(std::memory_order_relaxed)) recompute_interior_normals(part, locked);

    const size_t nt = part.indices.size() / 3u;
    std::vector<uint8_t> arm_tris(nt, 0u), leg_tris(nt, 0u);
    bs::parallel_for_range(0u, nt, [&](size_t tb, size_t te) {
      for (size_t t = tb; t < te; ++t) {
        const uint32_t a = part.indices[t * 3u], b = part.indices[t * 3u + 1u], c = part.indices[t * 3u + 2u];
        if (a >= nv || b >= nv || c >= nv) continue;
        const int n_arm = (v_slot[a] <= 1u ? 1 : 0) + (v_slot[b] <= 1u ? 1 : 0) + (v_slot[c] <= 1u ? 1 : 0);
        if (n_arm == 3) arm_tris[t] = 1u;
        else if (n_arm == 0) leg_tris[t] = 1u;
      }
    }, 16384u);
    unwrap_periodic_tile_seams(part, kTileArms, raw_tu, arm_tris);
    unwrap_periodic_tile_seams(part, kTileLegs, raw_tu, leg_tris);
  }

  // 3. Hands & Feet (`Skin_Hands` -> Tile 3A, `Skin_Feet` -> Tile 3B; 100% protects `NailKeratinPlate` UVs!)
  for (auto& part : skel.parts) {
    const bool is_hands = (part.name == "Skin_Hands");
    const bool is_feet  = (part.name == "Skin_Feet");
    if (!is_hands && !is_feet) continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv < 20u || part.indices.size() < 3u) continue;
    if (part.normals.size() != nv * 3u) recompute_area_normals(part);
    if (part.vertex_ao.size() != nv) part.vertex_ao.assign(nv, 234u);
    if (part.vertex_uv.size() != nv * 2u) part.vertex_uv.assign(nv * 2u, 0.0f);
    const bool has_vm = (part.vertex_material.size() == nv);
    const bool has_j  = (part.vertex_joint_id.size() == nv);
    std::vector<uint8_t> open_rim;
    std::vector<uint8_t> locked = collect_open_boundary_lock(part, &open_rim);

    auto is_nail_v = [&](size_t i) noexcept -> bool {
      if (!has_vm) return false;
      const uint8_t m = part.vertex_material[i];
      return m == static_cast<uint8_t>(M::NailKeratinPlate) || m == static_cast<uint8_t>(M::KeratinNail);
    };
    // Lock nail vertices & their 1-ring skin cuticle borders from 3D displacement
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) { if (is_nail_v(i)) locked[i] = 1u; }
    }, 16384u);
    bs::parallel_for_range(0u, part.indices.size() / 3u, [&](size_t tb, size_t te) {
      for (size_t t = tb; t < te; ++t) {
        const uint32_t a = part.indices[t * 3u], b = part.indices[t * 3u + 1u], c = part.indices[t * 3u + 2u];
        if (a < nv && b < nv && c < nv && (is_nail_v(a) || is_nail_v(b) || is_nail_v(c))) {
          std::atomic_ref<uint8_t>(locked[a]).store(1u, std::memory_order_relaxed);
          std::atomic_ref<uint8_t>(locked[b]).store(1u, std::memory_order_relaxed);
          std::atomic_ref<uint8_t>(locked[c]).store(1u, std::memory_order_relaxed);
        }
      }
    }, 16384u);

    // Extract pose-invariant Left (0) / Right (1) anatomical frames anchored directly to NailKeratinPlate normals!
    struct ExtFrame {
      Vec3 sum_all{}, sum_nail{}, sum_nail_n{}, sum_cuff{};
      size_t n_all = 0u, n_nail = 0u, n_cuff = 0u;
      Vec3 center{}, origin{}, axis_dist{}, axis_dors{}, axis_lat{};
      float span_dist = 0.16f, min_up = 0.0f, span_up = 0.08f, min_fwd = 0.0f;
    };
    std::array<ExtFrame, 2> ef{};
    std::vector<uint8_t> side_id(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      const Vec3 p = read_pos(part, i);
      uint8_t sd = (p.x >= 0.0f) ? 0u : 1u;
      if (has_j) {
        const uint8_t j = part.vertex_joint_id[i];
        if (is_hands) {
          if (j == static_cast<uint8_t>(J::HandL) || j == static_cast<uint8_t>(J::ForearmL)) sd = 0u;
          else if (j == static_cast<uint8_t>(J::HandR) || j == static_cast<uint8_t>(J::ForearmR)) sd = 1u;
        } else {
          if (j == static_cast<uint8_t>(J::FootL) || j == static_cast<uint8_t>(J::LowerLegL)) sd = 0u;
          else if (j == static_cast<uint8_t>(J::FootR) || j == static_cast<uint8_t>(J::LowerLegR)) sd = 1u;
        }
      }
      side_id[i] = sd;
      auto& f = ef[sd];
      f.sum_all = f.sum_all + p; ++f.n_all;
      if (is_nail_v(i)) {
        f.sum_nail = f.sum_nail + p;
        f.sum_nail_n = f.sum_nail_n + read_nrm(part, i);
        ++f.n_nail;
      } else if (i < open_rim.size() && open_rim[i]) {
        f.sum_cuff = f.sum_cuff + p; ++f.n_cuff;
      }
    }
    for (uint8_t sd = 0u; sd < 2u; ++sd) {
      auto& f = ef[sd];
      if (f.n_all == 0u) continue;
      f.center = f.sum_all * (1.0f / static_cast<float>(f.n_all));
      const Vec3 c_nail = (f.n_nail > 0u) ? (f.sum_nail * (1.0f / static_cast<float>(f.n_nail))) : (f.center + (is_hands ? Vec3{0.0f, -0.09f, 0.0f} : Vec3{0.0f, -0.02f, 0.09f}));
      f.origin = (f.n_cuff >= 4u) ? (f.sum_cuff * (1.0f / static_cast<float>(f.n_cuff))) : (f.center + Vec3{0.0f, 0.08f * hs, 0.0f});
      const Vec3 fb_dors = is_hands ? Vec3{sd == 0u ? 1.0f : -1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
      f.axis_dors = (f.n_nail >= 4u) ? vnorm(f.sum_nail_n, fb_dors) : fb_dors;
      if (is_hands) {
        f.axis_dist = vnorm(c_nail - f.origin, {0.0f, -1.0f, 0.0f});
        f.axis_dors = vnorm(f.axis_dors - f.axis_dist * vdot(f.axis_dors, f.axis_dist), fb_dors);
        f.axis_lat  = vnorm(vcross(f.axis_dist, f.axis_dors), {0.0f, 0.0f, 1.0f});
      } else {
        Vec3 fwd = c_nail - f.origin;
        fwd = fwd - f.axis_dors * vdot(fwd, f.axis_dors);
        f.axis_dist = vnorm(fwd, {0.0f, 0.0f, 1.0f});
        f.axis_lat  = vnorm(vcross(f.axis_dors, f.axis_dist), {sd == 0u ? 1.0f : -1.0f, 0.0f, 0.0f});
        if (vdot(f.axis_lat, Vec3{sd == 0u ? 1.0f : -1.0f, 0.0f, 0.0f}) < 0.0f) f.axis_lat = f.axis_lat * -1.0f;
      }
      float mn_d = 1e9f, mx_d = -1e9f, mn_u = 1e9f, mx_u = -1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        if (side_id[i] != sd) continue;
        const Vec3 rel = read_pos(part, i) - f.origin;
        const float pd = vdot(rel, f.axis_dist);
        const float pu = vdot(rel, f.axis_dors);
        mn_d = std::min(mn_d, pd); mx_d = std::max(mx_d, pd);
        mn_u = std::min(mn_u, pu); mx_u = std::max(mx_u, pu);
      }
      f.min_fwd = mn_d;
      f.span_dist = std::max(0.08f, mx_d - mn_d);
      f.min_up = mn_u;
      f.span_up = std::max(0.04f, mx_u - mn_u);
    }

    // Compute per-vertex skin UV coordinates & subtle 3D anatomical knuckle/tendon micro-relief
    const PeriodicTile& tile = is_hands ? kTileHands : kTileFeet;
    std::vector<float> skin_u(nv, tile.u0 + 0.5f * tile.uW);
    std::vector<float> skin_v(nv, tile.v0 + 0.5f * tile.vH);
    std::vector<float> raw_tu(nv, 0.5f);
    std::atomic<bool> any_disp{false};
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    bool loc_disp = false;
    for (size_t i = b; i < e; ++i) {
      const auto& f = ef[side_id[i]];
      const Vec3 p = read_pos(part, i);
      const Vec3 n = read_nrm(part, i);
      const Vec3 rel = p - f.origin;
      const float s_d = clamp01((vdot(rel, f.axis_dist) - f.min_fwd) / f.span_dist);
      const float s_u = clamp01((vdot(rel, f.axis_dors) - f.min_up) / f.span_up);
      const float v_n = is_hands ? (1.0f - s_d) : clamp01(0.74f * (1.0f - s_d) + 0.34f * s_u);
      const Vec3 rc = p - f.center;
      const float dors_c = vdot(n, f.axis_dors) + 0.16f * (vdot(rc, f.axis_dors) / 0.030f);
      const float lat_c  = vdot(n, f.axis_lat)  + 0.16f * (vdot(rc, f.axis_lat) / 0.040f);
      const float th = std::atan2(lat_c, dors_c);
      const float t_u = clamp01(0.5f + th / (2.0f * kPiMd));
      raw_tu[i] = t_u;
      skin_u[i] = std::clamp(tile.u0 + t_u * tile.uW, tile.u_a, tile.u_b);
      skin_v[i] = tile.v0 + v_n * tile.vH;

      if (!locked[i]) {
        const float cth = std::cos(th);
        const float sth = std::sin(th);
        const float dors_w = smoothstep01(0.10f, 0.65f, cth);
        float disp_m = 0.0f;
        float ao_drop = 0.0f;
        if (is_hands) {
          // Dorsal PIP/DIP/MCP creases + bilaterally symmetric metacarpal extensor tendons, MCP domes & ulnar styloid
          const float pip_e = std::exp(-std::pow((v_n - 0.295f) / 0.040f, 2.0f)) * dors_w;
          const float dip_e = std::exp(-std::pow((v_n - 0.135f) / 0.030f, 2.0f)) * dors_w;
          const float mcp_e = std::exp(-std::pow((v_n - 0.485f) / 0.046f, 2.0f)) * dors_w;
          const float kn_w = std::sin((v_n - 0.295f) * 145.0f) * pip_e +
                             std::sin((v_n - 0.135f) * 165.0f) * dip_e * 0.80f +
                             std::sin((v_n - 0.485f) * 115.0f) * mcp_e * 0.70f;
          const float pl_s = (vdot(rc, f.axis_lat) * (side_id[i] == 0u ? 1.0f : -1.0f)) / hs;
          const float ten_env = smoothstep01(0.41f, 0.48f, v_n) * (1.0f - smoothstep01(0.80f, 0.88f, v_n)) * dors_w;
          const float t_fan = clamp01((0.84f - v_n) / 0.42f);
          constexpr std::array<float, 4> kHandPl0{+0.011f, 0.000f, -0.010f, -0.020f};
          constexpr std::array<float, 4> kHandPl1{+0.025f, 0.000f, -0.020f, -0.039f};
          float ext_ten = 0.0f, mcp_dome = 0.0f, inter_val = 0.0f;
          for (size_t d = 0u; d < 4u; ++d) {
            const float pl_c = kHandPl0[d] + (kHandPl1[d] - kHandPl0[d]) * t_fan;
            ext_ten = std::max(ext_ten, std::exp(-std::pow((pl_s - pl_c) / 0.0046f, 2.0f)));
            mcp_dome = std::max(mcp_dome, std::exp(-std::pow((pl_s - kHandPl1[d]) / 0.0072f, 2.0f)));
            if (d < 3u) {
              const float pl_n = kHandPl0[d + 1u] + (kHandPl1[d + 1u] - kHandPl0[d + 1u]) * t_fan;
              inter_val = std::max(inter_val, std::exp(-std::pow((pl_s - 0.5f * (pl_c + pl_n)) / 0.0045f, 2.0f)));
            }
          }
          mcp_dome *= std::exp(-std::pow((v_n - 0.425f) / 0.036f, 2.0f)) * dors_w;
          const float uln_sty = std::exp(-std::pow((v_n - 0.835f) / 0.042f, 2.0f)) *
                                std::exp(-std::pow((pl_s + 0.022f) / 0.009f, 2.0f)) * dors_w;
          disp_m = (kn_w * (0.00012f + 0.00008f * age_01) +
                    ext_ten * ten_env * (0.00022f + 0.00010f * age_01) -
                    inter_val * ten_env * 0.00012f + mcp_dome * 0.00024f + uln_sty * 0.00020f) * hs;
          const float palm_cr = std::exp(-std::pow((v_n - 0.54f) / 0.035f, 2.0f)) * smoothstep01(0.15f, 0.70f, -cth);
          ao_drop = (pip_e * 0.034f + dip_e * 0.026f + mcp_e * 0.028f + palm_cr * 0.046f +
                     inter_val * ten_env * 0.034f);
        } else {
          // Dorsal foot extensor tendons, medial/lateral ankle malleoli & Achilles paratenon hollows
          const float pl_f = vdot(rc, f.axis_lat) / hs;
          const float inst_env = smoothstep01(0.32f, 0.40f, s_d) * (1.0f - smoothstep01(0.74f, 0.82f, s_d)) * dors_w;
          const float tf_fan = clamp01((s_d - 0.34f) / 0.44f);
          constexpr std::array<float, 4> kFootPl0{-0.011f, -0.004f, +0.004f, +0.012f};
          constexpr std::array<float, 4> kFootPl1{-0.033f, -0.014f, +0.002f, +0.017f};
          float f_ten = 0.0f, f_val = 0.0f;
          for (size_t d = 0u; d < 4u; ++d) {
            const float pl_c = kFootPl0[d] + (kFootPl1[d] - kFootPl0[d]) * tf_fan;
            f_ten = std::max(f_ten, std::exp(-std::pow((pl_f - pl_c) / 0.0048f, 2.0f)));
            if (d < 3u) {
              const float pl_n = kFootPl0[d + 1u] + (kFootPl1[d + 1u] - kFootPl0[d + 1u]) * tf_fan;
              f_val = std::max(f_val, std::exp(-std::pow((pl_f - 0.5f * (pl_c + pl_n)) / 0.0048f, 2.0f)));
            }
          }
          const float cuff_guard = 1.0f - smoothstep01(0.82f, 0.90f, s_u);
          const float med_mal = std::exp(-std::pow((s_d - 0.22f) / 0.095f, 2.0f)) *
                                std::exp(-std::pow((s_u - 0.68f) / 0.13f, 2.0f)) *
                                smoothstep01(0.25f, 0.80f, -sth) * smoothstep01(-0.012f, -0.020f, pl_f) * cuff_guard;
          const float lat_mal = std::exp(-std::pow((s_d - 0.20f) / 0.095f, 2.0f)) *
                                std::exp(-std::pow((s_u - 0.58f) / 0.13f, 2.0f)) *
                                smoothstep01(0.25f, 0.80f, sth) * smoothstep01(0.012f, 0.020f, pl_f) * cuff_guard;
          const float post_f = (1.0f - smoothstep01(-0.08f, 0.42f, cth)) *
                               (1.0f - smoothstep01(0.14f, 0.22f, s_d)) *
                               smoothstep01(0.28f, 0.40f, s_u) * cuff_guard;
          const float ach_c = std::exp(-std::pow(pl_f / 0.0085f, 2.0f)) * post_f;
          const float ach_g = std::exp(-std::pow((std::fabs(pl_f) - 0.018f) / 0.0075f, 2.0f)) * post_f;
          const float ach_h = smoothstep01(0.66f, 0.88f, v_n) * smoothstep01(0.35f, 0.80f, std::fabs(sth)) *
                              (1.0f - smoothstep01(0.05f, 0.50f, cth));
          const float ank_c = std::exp(-std::pow((v_n - 0.80f) / 0.042f, 2.0f)) * dors_w;
          disp_m = (f_ten * inst_env * (0.00025f + 0.00010f * age_01) - f_val * inst_env * 0.00014f +
                    (med_mal + lat_mal) * 0.00032f + ach_c * 0.00026f - ach_g * 0.00026f) * hs;
          ao_drop = ach_h * 0.044f + ank_c * 0.036f + f_val * inst_env * 0.036f + ach_g * 0.048f;
        }
        if (ger_90 > 0.0f) {
          if (is_hands) {
            const float wr_e = smoothstep01(0.74f, 0.82f, v_n) * (1.0f - smoothstep01(0.90f, 0.96f, v_n)) * dors_w;
            const float wr_r = std::sin((v_n - 0.80f) * 225.0f) * wr_e;
            const float kn_g = std::sin((v_n - 0.295f) * 215.0f) * std::exp(-std::pow((v_n - 0.295f) / 0.044f, 2.0f)) * dors_w +
                               std::sin((v_n - 0.135f) * 240.0f) * std::exp(-std::pow((v_n - 0.135f) / 0.034f, 2.0f)) * dors_w * 0.85f +
                               std::sin((v_n - 0.485f) * 175.0f) * std::exp(-std::pow((v_n - 0.485f) / 0.050f, 2.0f)) * dors_w * 0.80f;
            disp_m += std::clamp((kn_g * 0.00024f + wr_r * 0.00024f) * ger_90 * hs, -0.00038f, 0.00038f);
            ao_drop += (std::fabs(kn_g) * 0.058f + wr_e * 0.046f) * ger_90;
          } else {
            const float ank_e = std::exp(-std::pow((v_n - 0.80f) / 0.055f, 2.0f)) * dors_w;
            const float toe_e = std::exp(-std::pow((v_n - 0.18f) / 0.045f, 2.0f)) * dors_w;
            disp_m += std::clamp((std::sin((v_n - 0.80f) * 195.0f) * ank_e * 0.00026f +
                                  std::sin((v_n - 0.18f) * 215.0f) * toe_e * 0.00022f) * ger_90 * hs,
                                 -0.00038f, 0.00038f);
            ao_drop += (ank_e * 0.054f + toe_e * 0.044f) * ger_90;
          }
        }
        disp_m = std::clamp(disp_m, -0.00046f * hs, 0.00046f * hs);
        if (std::fabs(disp_m) > 1e-6f && std::isfinite(disp_m)) {
          part.positions[i * 3u]      += n.x * disp_m;
          part.positions[i * 3u + 1u] += n.y * disp_m;
          part.positions[i * 3u + 2u] += n.z * disp_m;
          loc_disp = true;
        }
        if (ao_drop > 0.003f) {
          const float ao0 = static_cast<float>(part.vertex_ao[i]) / 255.0f;
          write_ao(part, i, clamp01(ao0 - ao_drop), 110L, 252L);
        }
      }
    }
    if (loc_disp) any_disp.store(true, std::memory_order_relaxed);
    }, 2048u);
    if (any_disp.load(std::memory_order_relaxed)) recompute_interior_normals(part, locked);

    // Separate shared Skin<->Nail border vertices cleanly before writing skin UVs so nail UVs stay 100% intact!
    const size_t nt = part.indices.size() / 3u;
    std::vector<uint8_t> skin_tris(nt, 0u);
    std::unordered_map<uint32_t, uint32_t> nail_to_skin_dup;
    std::unordered_map<uint32_t, uint32_t> skin_to_nail_dup;
    for (size_t t = 0u; t < nt; ++t) {
      uint32_t* tri = &part.indices[t * 3u];
      if (tri[0] >= nv || tri[1] >= nv || tri[2] >= nv) continue;
      const uint8_t tri_mat = has_vm ? part.vertex_material[tri[0]] : static_cast<uint8_t>(part.material);
      const bool tri_is_nail = (tri_mat == static_cast<uint8_t>(M::NailKeratinPlate) ||
                                tri_mat == static_cast<uint8_t>(M::KeratinNail));
      if (tri_is_nail) {
        // Keep any skin vertex referenced by a nail triangle at its original nail-border UV
        for (int k = 0; k < 3; ++k) {
          if (!is_nail_v(tri[k])) {
            auto it = skin_to_nail_dup.find(tri[k]);
            if (it == skin_to_nail_dup.end()) {
              const uint32_t orig_v = tri[k];
              const float u_orig = part.vertex_uv[orig_v * 2u];
              const float v_orig = part.vertex_uv[orig_v * 2u + 1u];
              const float tu_orig = raw_tu[orig_v];
              const uint32_t nid = duplicate_vertex_with_uv(part, orig_v, u_orig, v_orig);
              raw_tu.push_back(tu_orig);
              skin_to_nail_dup.emplace(orig_v, nid);
              tri[k] = nid;
            } else {
              tri[k] = it->second;
            }
          }
        }
      } else {
        skin_tris[t] = 1u;
        // Duplicate any nail vertex referenced by a skin triangle with its pure skin atlas UV
        for (int k = 0; k < 3; ++k) {
          if (is_nail_v(tri[k])) {
            auto it = nail_to_skin_dup.find(tri[k]);
            if (it == nail_to_skin_dup.end()) {
              const uint32_t orig_v = tri[k];
              const float tu_orig = raw_tu[orig_v];
              const uint32_t nid = duplicate_vertex_with_uv(part, orig_v, skin_u[orig_v], skin_v[orig_v]);
              if (has_vm && nid < part.vertex_material.size()) {
                part.vertex_material[nid] = static_cast<uint8_t>(M::HumanSkin);
              }
              raw_tu.push_back(tu_orig);
              nail_to_skin_dup.emplace(orig_v, nid);
              tri[k] = nid;
            } else {
              tri[k] = it->second;
            }
          }
        }
      }
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        if (!is_nail_v(i)) { part.vertex_uv[i * 2u + 0u] = skin_u[i]; part.vertex_uv[i * 2u + 1u] = skin_v[i]; }
      }
    }, 16384u);
    unwrap_periodic_tile_seams(part, tile, raw_tu, skin_tris);
  }
}

}  // namespace

MicroDisplacementReport apply_head_micro_displacement(
    bs::anatomy::ProceduralSkeleton& skel,
    const ProceduralSkinMapPack& maps,
    const MicroDisplacementOptions& opt) {
  MicroDisplacementReport rep{};
  if (maps.face_res <= 8 || maps.face_micro_rgba.empty() || maps.face_chromo_rgba.empty()) return rep;
  float head_collar_y = 1e9f;

  for (auto& p : skel.parts) {
    if (p.name != "Skin_HeadFace") continue;
    const size_t nv0 = p.positions.size() / 3u;
    if (nv0 < 100u || p.vertex_uv.size() != nv0 * 2u) continue;
    rep.verts_before = nv0;
    rep.tris_before = p.indices.size() / 3u;

    if (opt.subdivide_head_4x && rep.tris_before < 45000u) {
      subdivide_part_4x_watertight(p);
    }

    const size_t nv = p.positions.size() / 3u;
    if (p.normals.size() != nv * 3u) recompute_area_normals(p);

    // Detect the full 360-deg open neck-collar boundary loop geometrically via shared boundary helper.
    std::vector<uint8_t> is_neck_open;
    (void)collect_open_boundary_lock(p, &is_neck_open);
    float neck_y_lo = 1e9f;
    std::vector<std::array<float, 3>> collar_pts;
    collar_pts.reserve(512u);
    for (size_t i = 0u; i < nv; ++i) {
      if (is_neck_open[i]) {
        neck_y_lo = std::min(neck_y_lo, p.positions[i * 3u + 1u]);
        collar_pts.push_back({p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]});
      }
    }
    // Precompute nearest distance to the open collar rim for lower-neck vertices (cheap: only y < neck_y_lo+0.14)
    std::vector<float> d_col_near;
    if (!collar_pts.empty() && neck_y_lo < 1e8f) {
      d_col_near.assign(nv, 1.0f);
      bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const float py = p.positions[i * 3u + 1u];
          if (py > neck_y_lo + 0.140f) continue;
          const float px = p.positions[i * 3u], pz = p.positions[i * 3u + 2u];
          float best_d2 = 1e9f;
          for (const auto& cp : collar_pts) {
            const float dx = px - cp[0], dy = py - cp[1], dz = pz - cp[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) best_d2 = d2;
          }
          d_col_near[i] = std::sqrt(best_d2);
        }
      }, 2048u);
    }

    const float age_w = clamp01((opt.age_years - 35.0f) / 55.0f);
    const float ger_90_h = smoothstep01(58.0f, 92.0f, opt.age_years);
    const float furrow_amp_m = std::min(opt.max_disp_mm, 0.38f + 0.12f * std::max(age_w, opt.elastosis_01)) * 0.001f;
    const float max_clamp_m = std::max(0.0001f, opt.max_disp_mm * 0.001f);

    std::mutex max_mtx;
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      float loc_max = 0.0f;
      for (size_t i = b; i < e; ++i) {
        const float u = p.vertex_uv[i * 2u];
        const float v = p.vertex_uv[i * 2u + 1u];
        if ((u + v) <= 0.002f) continue;

        // Protect thin eyelid margin rim, inner nostril opening & lower neck/chin stitch seam from cracking!
        const float adu = std::fabs(u - 0.50f);
        const float eye_guard = std::exp(-std::pow((adu - 0.056f) / 0.028f, 2.0f)) *
                                std::exp(-std::pow((v - 0.568f) / 0.018f, 2.0f));
        // Keep the entire 360-deg welded neck-collar ring 100% locked to `Skin_IntegumentTorso` (ZERO seam crack!)
        const float d_col = is_neck_open[i] ? 0.0f : (i < d_col_near.size() ? d_col_near[i] : 1.0f);
        if (v < 0.18f || d_col < 0.015f) continue;
        const float col_fade = (i < d_col_near.size()) ? smoothstep01(0.015f, 0.078f, d_col) : 1.0f;
        const float neck_fade = col_fade * (1.0f - clamp01((v - 0.84f) / 0.08f));
        const float mask = (1.0f - 0.85f * eye_guard) * neck_fade;
        if (mask < 0.02f) continue;

        const auto ch = sample_map_bilinear(maps.face_chromo_rgba, maps.face_res, u, v);
        const auto mi = sample_map_bilinear(maps.face_micro_rgba, maps.face_res, u, v);
        const float mel_delta = (ch[0] - 0.5f) * 2.0f;
        const float lip_mask  = ch[3];
        const float cav_occ   = mi[2];

        // 1. Sculpted 3D Cupid's-bow vermilion white-roll border ridge strictly along upper lip Cupid's bow
        //    (eliminates protruding lower-lip chalk ring while keeping authentic delicate upper bow highlight!)
        const float lip_border = 4.0f * lip_mask * (1.0f - lip_mask);
        const float upper_bow = smoothstep01(0.354f, 0.366f, v) * (1.0f - smoothstep01(0.022f, 0.036f, adu));
        float disp_m = 0.00022f * lip_border * upper_bow;

        // 2. Real 3D geometric furrows inside deep wrinkles, pores, nasolabial & glabellar grooves!
        if (cav_occ < 0.90f) {
          disp_m -= ((0.90f - cav_occ) / 0.90f) * furrow_amp_m;
        } else if (cav_occ > 0.95f) {
          disp_m += ((cav_occ - 0.95f) / 0.05f) * 0.00014f;
        }

        // 3. Subtle raised healed fibrotic scar tissue (`mel_delta < -0.20` outside lips)
        if (mel_delta < -0.22f && lip_mask < 0.1f) {
          disp_m += clamp01((-mel_delta - 0.22f) / 0.45f) * 0.00022f;
        }

        disp_m = std::clamp(disp_m * mask, -max_clamp_m, max_clamp_m);
        if (std::fabs(disp_m) > 1e-6f) {
          p.positions[i * 3u]      += p.normals[i * 3u] * disp_m;
          p.positions[i * 3u + 1u] += p.normals[i * 3u + 1u] * disp_m;
          p.positions[i * 3u + 2u] += p.normals[i * 3u + 2u] * disp_m;
          loc_max = std::max(loc_max, std::fabs(disp_m) * 1000.0f);
        }
        if (ger_90_h > 0.0f && cav_occ < 0.78f && i < p.vertex_ao.size()) {
          const float ao0 = static_cast<float>(p.vertex_ao[i]) / 255.0f;
          write_ao(p, i, clamp01(ao0 - (0.78f - cav_occ) * 0.08f * ger_90_h * mask), 96L, 252L);
        }
      }
      if (loc_max > 0.0f) {
        std::lock_guard<std::mutex> lk(max_mtx);
        rep.max_disp_mm = std::max(rep.max_disp_mm, loc_max);
      }
    }, 2048u);

    recompute_area_normals(p);

    // Phase L&H-7 + H12 Post-Pose Watertight Neck Collar Weld (100% eliminates the 1-px black horizontal neck crack!):
    // Runs AFTER skeletal posing & 4x subdivision so every open neck boundary vertex locks flush onto `Skin_IntegumentTorso`
    // while recessing the redundant upper neck stub of `Skin_IntegumentTorso` strictly INSIDE `Skin_HeadFace` so ZERO
    // 0.05 mm double-shell RW-SSS crossing wafer exists!
    bs::anatomy::ProceduralBoneMesh* live_torso = nullptr;
    for (auto& sp_part : skel.parts) {
      if (sp_part.name == "Skin_IntegumentTorso" && !sp_part.positions.empty() && !sp_part.indices.empty()) {
        live_torso = &sp_part;
        break;
      }
    }
    if (live_torso != nullptr) {
      // Collect upper-neck INTERIOR triangles of live posed `Skin_IntegumentTorso` (excluding overlapped rim).
      struct TTri { Vec3 a, b, c, na, nb, nc; float aoa, aob, aoc; };
      std::vector<TTri> t_tris;
      std::vector<TTri> t_tris_all;
      const size_t tnv = live_torso->positions.size() / 3u;
      std::vector<uint8_t> tor_open_rim;
      (void)collect_open_boundary_lock(*live_torso, &tor_open_rim);
      std::vector<uint8_t> is_tor_open(tnv, 0u);
      bs::parallel_for_range(0u, tnv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (tor_open_rim[i] && live_torso->positions[i * 3u + 1u] >= neck_y_lo - 0.045f &&
              std::fabs(live_torso->positions[i * 3u]) < 0.095f) {
            is_tor_open[i] = 1u;
          }
        }
      }, 16384u);
      const bool has_tn = (live_torso->normals.size() == live_torso->positions.size());
      const bool has_tao = (live_torso->vertex_ao.size() == tnv);
      auto rtp = [&](uint32_t j) -> Vec3 { return read_pos(*live_torso, j); };
      auto rtn = [&](uint32_t j) -> Vec3 {
        return has_tn ? vnorm({live_torso->normals[j * 3u], live_torso->normals[j * 3u + 1u], live_torso->normals[j * 3u + 2u]})
                      : Vec3{0.0f, 0.0f, 1.0f};
      };
      auto rtao = [&](uint32_t j) -> float {
        return has_tao ? (static_cast<float>(live_torso->vertex_ao[j]) / 255.0f) : 0.90f;
      };
      for (size_t t = 0u; t + 2u < live_torso->indices.size(); t += 3u) {
        const uint32_t ia = live_torso->indices[t], ib = live_torso->indices[t + 1u], ic = live_torso->indices[t + 2u];
        if (ia >= tnv || ib >= tnv || ic >= tnv) continue;
        const Vec3 a = rtp(ia), b = rtp(ib), c = rtp(ic);
        if (std::max({a.y, b.y, c.y}) < neck_y_lo - 0.085f) continue;
        const TTri rec{a, b, c, rtn(ia), rtn(ib), rtn(ic), rtao(ia), rtao(ib), rtao(ic)};
        t_tris_all.push_back(rec);
        if (!is_tor_open[ia] && !is_tor_open[ib] && !is_tor_open[ic]) t_tris.push_back(rec);
      }
      if (t_tris.size() < 48u) t_tris = t_tris_all;

      auto closest_tri = [&](Vec3 pt, const TTri& tr, Vec3& out_q, Vec3& out_n, float& out_ao) -> float {
        const Vec3 ab = tr.b - tr.a, ac = tr.c - tr.a, ap = pt - tr.a;
        const float d1 = vdot(ab, ap), d2 = vdot(ac, ap);
        float u = 0.0f, v = 0.0f;
        if (d1 <= 0.0f && d2 <= 0.0f) {
          u = 0.0f; v = 0.0f;
        } else {
          const Vec3 bp = pt - tr.b;
          const float d3 = vdot(ab, bp), d4 = vdot(ac, bp);
          if (d3 >= 0.0f && d4 <= d3) {
            u = 1.0f; v = 0.0f;
          } else {
            const float vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
              u = d1 / std::max(1e-9f, d1 - d3); v = 0.0f;
            } else {
              const Vec3 cp = pt - tr.c;
              const float d5 = vdot(ab, cp), d6 = vdot(ac, cp);
              if (d6 >= 0.0f && d5 <= d6) {
                u = 0.0f; v = 1.0f;
              } else {
                const float vb = d5 * d2 - d1 * d6;
                if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
                  u = 0.0f; v = d2 / std::max(1e-9f, d2 - d6);
                } else {
                  const float va = d3 * d6 - d5 * d4;
                  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
                    const float w = (d4 - d3) / std::max(1e-9f, (d4 - d3) + (d5 - d6));
                    u = 1.0f - w; v = w;
                  } else {
                    const float denom = 1.0f / std::max(1e-9f, va + vb + vc);
                    u = vb * denom; v = vc * denom;
                  }
                }
              }
            }
          }
        }
        const float w = 1.0f - u - v;
        out_q = tr.a * w + tr.b * u + tr.c * v;
        out_n = vnorm(tr.na * w + tr.nb * u + tr.nc * v);
        out_ao = tr.aoa * w + tr.aob * u + tr.aoc * v;
        const Vec3 df = out_q - pt;
        return vdot(df, df);
      };

      struct NMatch { Vec3 orig; Vec3 delta; Vec3 tn; float tao; };
      std::vector<NMatch> matches;
      matches.reserve(256u);
      if (!t_tris.empty()) {
        std::vector<size_t> open_ids;
        open_ids.reserve(512u);
        for (size_t i = 0u; i < nv; ++i) {
          if (is_neck_open[i]) open_ids.push_back(i);
        }
        std::vector<NMatch> raw_m(open_ids.size());
        std::vector<uint8_t> valid_m(open_ids.size(), 0u);
        bs::parallel_for(0u, open_ids.size(), [&](size_t k) {
          const size_t i = open_ids[k];
          const Vec3 pt = read_pos(p, i);
          float best_d2 = 1e9f;
          Vec3 best_q = pt, best_n{0.0f, 0.0f, 1.0f};
          float best_ao = 0.90f;
          for (const auto& tr : t_tris) {
            Vec3 q{}, qn{};
            float qao = 0.90f;
            const float d2 = closest_tri(pt, tr, q, qn, qao);
            if (d2 < best_d2) { best_d2 = d2; best_q = q; best_n = qn; best_ao = qao; }
          }
          if (best_d2 < 0.040f * 0.040f) {
            raw_m[k] = {pt, best_q - pt, best_n, best_ao};
            valid_m[k] = 1u;
          }
        }, 8u);
        for (size_t k = 0u; k < open_ids.size(); ++k) {
          if (valid_m[k]) matches.push_back(raw_m[k]);
        }
      }
      if (!matches.empty()) {
        constexpr float kFeatherPos = 0.032f;
        constexpr float kFeatherNrm = 0.026f;
        const bool has_pao = (p.vertex_ao.size() == nv);
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          if (p.positions[i * 3u + 1u] > neck_y_lo + 0.115f) continue;
          const Vec3 pt = read_pos(p, i);
          float best_d2 = kFeatherPos * kFeatherPos;
          const NMatch* best_m = nullptr;
          for (const auto& m : matches) {
            const Vec3 df = pt - m.orig;
            const float d2 = vdot(df, df);
            if (d2 < best_d2) { best_d2 = d2; best_m = &m; }
          }
          if (best_m != nullptr) {
            const float d = std::sqrt(best_d2);
            const float wp = 1.0f - smoothstep01(0.0f, kFeatherPos, d);
            const float rim_clear = 0.00004f + 0.00008f * smoothstep01(0.005f, 0.015f, d);
            const float tuck_n = rim_clear * wp;
            p.positions[i * 3u]      += best_m->delta.x * wp + best_m->tn.x * tuck_n;
            p.positions[i * 3u + 1u] += best_m->delta.y * wp + best_m->tn.y * tuck_n;
            p.positions[i * 3u + 2u] += best_m->delta.z * wp + best_m->tn.z * tuck_n;
            if (d < kFeatherNrm) {
              const float wn = 1.0f - smoothstep01(0.0f, kFeatherNrm, d);
              const Vec3 nn = vnorm(Vec3{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]} * (1.0f - wn) +
                                    best_m->tn * wn);
              p.normals[i * 3u] = nn.x;
              p.normals[i * 3u + 1u] = nn.y;
              p.normals[i * 3u + 2u] = nn.z;
              if (has_pao) {
                const float ao0 = static_cast<float>(p.vertex_ao[i]) / 255.0f;
                const float ao1 = ao0 * (1.0f - wn) + best_m->tao * wn;
                p.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao1 * 255.0f), 80L, 255L));
              }
            }
          }
        }
        }, 2048u);
        // Wide Neighborhood-Max Hidden Upper-Neck Recess (`32 mm` XZ max + `>15 mm` above rim; upright torso only!)
        bool torso_neck_upright = true;
        if (live_torso->vertex_joint_id.size() == tnv) {
          double y_pel_s = 0.0; size_t pel_c = 0u;
          for (size_t j = 0u; j < tnv; ++j) if (live_torso->vertex_joint_id[j] == 0u) { y_pel_s += live_torso->positions[j * 3u + 1u]; ++pel_c; }
          if (pel_c >= 8u && (y_pel_s / static_cast<double>(pel_c)) > static_cast<double>(neck_y_lo) - 0.12) torso_neck_upright = false;
        }
        if (torso_neck_upright) {
        bs::parallel_for_range(0u, tnv, [&](size_t b, size_t e) {
        for (size_t j = b; j < e; ++j) {
          const Vec3 tp = rtp(static_cast<uint32_t>(j));
          if (tp.y < neck_y_lo - 0.005f) continue;
          constexpr float kRadXz2 = 0.032f * 0.032f;
          float ref_y = -1e9f;
          for (const auto& m : matches) {
            const float dx = tp.x - (m.orig.x + m.delta.x);
            const float dz = tp.z - (m.orig.z + m.delta.z);
            if (dx * dx + dz * dz < kRadXz2) {
              ref_y = std::max(ref_y, m.orig.y + m.delta.y);
            }
          }
          if (ref_y > -1e8f && tp.y > ref_y + 0.015f) {
            const float above_w = smoothstep01(0.015f, 0.028f, tp.y - ref_y);
            const Vec3 tn = rtn(static_cast<uint32_t>(j));
            live_torso->positions[j * 3u]      -= tn.x * (0.0055f * above_w);
            live_torso->positions[j * 3u + 1u] -= tn.y * (0.0055f * above_w);
            live_torso->positions[j * 3u + 2u] -= tn.z * (0.0055f * above_w);
          }
        }
        }, 2048u);
        }
      }
    }

    if (neck_y_lo < 1e8f) head_collar_y = std::min(head_collar_y, neck_y_lo);
    refine_auricle_pinna_micro_shading(p);
    rep.verts_after = nv;
    rep.tris_after = p.indices.size() / 3u;
    rep.executed = true;
  }
  const bool is_male_skin = (maps.face_chromo_rgba.size() >= 4u && maps.face_chromo_rgba[2] > 128u);
  apply_body_and_limb_skin_atlas_and_relief(skel, head_collar_y, opt.age_years, is_male_skin);
  return rep;
}

}  // namespace bs::render
