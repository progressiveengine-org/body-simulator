// SPDX-License-Identifier: AGPL-3.0-only
/**
 * SOTA Anatomical & Craniofacial Realism Validator (`bs_anatomy`, C++26).
 *
 * Implements exact Moller-Trumbore polar cylindrical cross-section scanning, exterior
 * smooth-zone dihedral crease & folded-triangle detection, local geodesic-vs-Euclidean
 * surface tortuosity, clinical craniofacial anthropometry, bilateral symmetry, and
 * bidirectional multi-mesh neck/wrist/ankle seam continuity verification.
 */
#include "anatomy/anatomy_realism_validator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kRad2Deg = 180.0f / kPi;
constexpr float kDeg2Rad = kPi / 180.0f;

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
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline uint64_t edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = std::min(a, b);
  const uint32_t hi = std::max(a, b);
  return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

struct MaxHit {
  float val = 0.0f;
  V3 pos{};
  void update(float v, const V3& p) noexcept { if (v > val) { val = v; pos = p; } }
};
inline void merge_max_hit(MaxHit& a, const MaxHit& b) noexcept { a.update(b.val, b.pos); }

template <typename T, typename BlockFn, typename MergeFn>
T parallel_reduce_blocks(size_t n, size_t bsz, T init, BlockFn&& fn, MergeFn&& merge) {
  if (n == 0u) return init;
  const size_t nb = (n + bsz - 1u) / bsz;
  if (nb <= 1u || bs::default_num_threads() <= 1u) { fn(0u, n, init); return init; }
  std::vector<T> parts(nb, init);
  bs::parallel_for(0u, nb, [&](size_t bi) {
    fn(bi * bsz, std::min(n, (bi + 1u) * bsz), parts[bi]);
  });
  for (const T& p : parts) merge(init, p);
  return init;
}

struct TriCache {
  V3 v0;
  V3 e1;
  V3 e2;
  float y_min = 0.0f;
  float y_max = 0.0f;
};

/// Exact Moller-Trumbore outermost positive ray-triangle intersection radius (in meters).
bool cast_outermost_ray_yband(
    const std::vector<TriCache>& tris,
    const std::vector<uint32_t>& band_ids,
    const V3& origin,
    const V3& dir,
    float t_min,
    float& out_t_max) noexcept {
  float best_t = -1.0f;
  for (uint32_t ti : band_ids) {
    const TriCache& tr = tris[ti];
    const V3 h = cross3(dir, tr.e2);
    const float det = dot3(tr.e1, h);
    if (std::fabs(det) < 1e-9f) continue;
    const float inv_det = 1.0f / det;
    const V3 s = origin - tr.v0;
    const float u = dot3(s, h) * inv_det;
    if (u < -1e-5f || u > 1.0f + 1e-5f) continue;
    const V3 q = cross3(s, tr.e1);
    const float v = dot3(dir, q) * inv_det;
    if (v < -1e-5f || (u + v) > 1.0f + 1e-5f) continue;
    const float t = dot3(tr.e2, q) * inv_det;
    if (t > t_min && t > best_t) best_t = t;
  }
  if (best_t > t_min) {
    out_t_max = best_t;
    return true;
  }
  return false;
}

struct HeadFrame {
  float eye_y = 0.0f;
  float eye_x = 0.0315f;
  float ipd_mm = 0.0f;
  float y_min = 0.0f;
  float y_max = 0.0f;
  V3 head_c{};
  bool has_eyes = false;
};

HeadFrame extract_head_frame(
    const ProceduralBoneMesh& face,
    const ProceduralBoneMesh* eyes,
    float h_scale) {
  HeadFrame hf{};
  const size_t nv = face.positions.size() / 3u;
  float ymin = 1e9f, ymax = -1e9f;
  double z_sum = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    const float y = face.positions[i * 3u + 1u];
    const float z = face.positions[i * 3u + 2u];
    if (!std::isfinite(y) || !std::isfinite(z)) continue;
    ymin = std::min(ymin, y);
    ymax = std::max(ymax, y);
    z_sum += static_cast<double>(z);
  }
  hf.y_min = ymin;
  hf.y_max = ymax;
  const float z_mean = (nv > 0u) ? static_cast<float>(z_sum / static_cast<double>(nv)) : 0.0f;

  if (eyes && !eyes->positions.empty()) {
    const size_t env = eyes->positions.size() / 3u;
    double lx = 0.0, ly = 0.0, lz = 0.0;
    double rx = 0.0, ry = 0.0, rz = 0.0;
    size_t lc = 0u, rc = 0u;
    for (size_t i = 0u; i < env; ++i) {
      if (i < eyes->vertex_material.size() &&
          eyes->vertex_material[i] == static_cast<uint8_t>(BoneMaterialKind::IrisBlue)) {
        const float px = eyes->positions[i * 3u];
        const float py = eyes->positions[i * 3u + 1u];
        const float pz = eyes->positions[i * 3u + 2u];
        if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
        if (px > 0.0f) { lx += px; ly += py; lz += pz; ++lc; }
        else { rx += px; ry += py; rz += pz; ++rc; }
      }
    }
    if (lc > 0u && rc > 0u) {
      const float mlx = static_cast<float>(lx / static_cast<double>(lc));
      const float mrx = static_cast<float>(rx / static_cast<double>(rc));
      const float mey = 0.5f * (static_cast<float>(ly / static_cast<double>(lc)) +
                                static_cast<float>(ry / static_cast<double>(rc)));
      const float mez = 0.5f * (static_cast<float>(lz / static_cast<double>(lc)) +
                                static_cast<float>(rz / static_cast<double>(rc)));
      hf.eye_y = mey;
      hf.eye_x = 0.5f * (std::fabs(mlx) + std::fabs(mrx));
      hf.ipd_mm = (mlx - mrx) * 1000.0f;
      hf.head_c = {0.0f, mey - 0.012f * h_scale, mez - 0.072f * h_scale};
      hf.has_eyes = true;
    }
  }
  if (!hf.has_eyes) {
    hf.eye_y = ymax - 0.112f * h_scale;
    hf.eye_x = 0.0315f * h_scale;
    hf.head_c = {0.0f, hf.eye_y - 0.012f * h_scale, z_mean};
  }
  return hf;
}

struct OpenLoopGeom {
  std::vector<V3> verts;
};

/// Extracts all undirected open boundary edges `(u, v)` of `mesh` once (parallel edge key generation).
std::vector<std::pair<uint32_t, uint32_t>> extract_all_open_edges(const ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u, nt = mesh.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return {};
  // Weld identical/sub-0.05mm UV-split seam twins so periodic UV seams never masquerade as open cuffs.
  std::vector<uint32_t> canon(nv);
  std::unordered_map<int64_t, uint32_t> pos_id;
  pos_id.reserve(nv);
  for (size_t i = 0u; i < nv; ++i) {
    const int64_t ix = static_cast<int64_t>(std::llround(mesh.positions[i * 3u] * 20000.0f)) + 1000000LL;
    const int64_t iy = static_cast<int64_t>(std::llround(mesh.positions[i * 3u + 1u] * 20000.0f)) + 1000000LL;
    const int64_t iz = static_cast<int64_t>(std::llround(mesh.positions[i * 3u + 2u] * 20000.0f)) + 1000000LL;
    const int64_t pk = ((ix & 0x1FFFFFLL) << 42) | ((iy & 0x1FFFFFLL) << 21) | (iz & 0x1FFFFFLL);
    canon[i] = pos_id.emplace(pk, static_cast<uint32_t>(i)).first->second;
  }
  constexpr uint64_t kBad = ~uint64_t{0};
  std::vector<uint64_t> edges(nt * 3u, kBad);
  bs::parallel_for_range(0u, nt, [&](size_t beg, size_t end) {
    for (size_t t = beg; t < end; ++t) {
      const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const uint32_t ca = canon[a], cb = canon[b], cc = canon[c];
      if (ca == cb || cb == cc || cc == ca) continue;
      edges[t * 3u] = edge_key(ca, cb); edges[t * 3u + 1u] = edge_key(cb, cc); edges[t * 3u + 2u] = edge_key(cc, ca);
    }
  }, 2048u);
  std::sort(edges.begin(), edges.end());
  std::vector<std::pair<uint32_t, uint32_t>> out;
  for (size_t i = 0u; i < edges.size() && edges[i] != kBad;) {
    size_t j = i + 1u;
    while (j < edges.size() && edges[j] == edges[i]) ++j;
    if (j - i == 1u) out.emplace_back(static_cast<uint32_t>(edges[i] >> 32u), static_cast<uint32_t>(edges[i] & 0xFFFFFFFFu));
    i = j;
  }
  return out;
}

/// Filters pre-extracted open boundary edges of a mesh by X sign, Y band, joint mask, and optional anchor loop.
OpenLoopGeom extract_open_loop_from_edges(
    const ProceduralBoneMesh& mesh,
    const std::vector<std::pair<uint32_t, uint32_t>>& all_open_edges,
    int x_sign_filter,
    float y_min_f,
    float y_max_f,
    uint32_t valid_joint_mask,
    const V3* anchor_ctr = nullptr) {
  const size_t nv = mesh.positions.size() / 3u;
  const bool has_j = (mesh.vertex_joint_id.size() == nv);
  auto vert_ok = [&](uint32_t idx) -> bool {
    if (idx >= nv) return false;
    if (has_j && valid_joint_mask != 0u) {
      const uint8_t jid = mesh.vertex_joint_id[idx];
      if (jid >= 32u || ((valid_joint_mask >> jid) & 1u) == 0u) return false;
    }
    const V3 p{mesh.positions[idx * 3u], mesh.positions[idx * 3u + 1u], mesh.positions[idx * 3u + 2u]};
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    if (x_sign_filter > 0 && p.x < 0.01f) return false;
    if (x_sign_filter < 0 && p.x > -0.01f) return false;
    if (p.y < y_min_f || p.y > y_max_f) return false;
    return true;
  };
  std::vector<std::pair<uint32_t, uint32_t>> open_edges;
  for (const auto& [u, v] : all_open_edges) {
    if (vert_ok(u) && vert_ok(v)) open_edges.emplace_back(u, v);
  }
  if (open_edges.empty()) return {};

  std::vector<std::pair<uint32_t, uint32_t>> chosen_edges;
  if (anchor_ctr != nullptr) {
    std::unordered_map<uint32_t, std::vector<size_t>> e_adj;
    for (size_t ei = 0u; ei < open_edges.size(); ++ei) {
      e_adj[open_edges[ei].first].push_back(ei);
      e_adj[open_edges[ei].second].push_back(ei);
    }
    std::vector<uint8_t> vis(open_edges.size(), 0u);
    float best_d2 = 1e9f;
    for (size_t ei = 0u; ei < open_edges.size(); ++ei) {
      if (vis[ei]) continue;
      std::vector<size_t> q{ei};
      vis[ei] = 1u;
      for (size_t qi = 0u; qi < q.size(); ++qi) {
        const auto [u, v] = open_edges[q[qi]];
        for (size_t ne : e_adj[u]) { if (!vis[ne]) { vis[ne] = 1u; q.push_back(ne); } }
        for (size_t ne : e_adj[v]) { if (!vis[ne]) { vis[ne] = 1u; q.push_back(ne); } }
      }
      if (q.size() < 6u) continue;
      V3 csum{};
      for (size_t qei : q) {
        const uint32_t u = open_edges[qei].first;
        csum = csum + V3{mesh.positions[u * 3u], mesh.positions[u * 3u + 1u], mesh.positions[u * 3u + 2u]};
      }
      const V3 ctr = csum * (1.0f / static_cast<float>(q.size()));
      const float d2 = len2_3(ctr - *anchor_ctr);
      if (d2 < best_d2) {
        best_d2 = d2;
        chosen_edges.clear();
        chosen_edges.reserve(q.size());
        for (size_t qei : q) chosen_edges.push_back(open_edges[qei]);
      }
    }
  } else {
    chosen_edges = open_edges;
  }

  OpenLoopGeom out{};
  std::vector<uint8_t> seen(nv, 0u);
  for (const auto& [u, v] : chosen_edges) {
    if (!seen[u]) { seen[u] = 1u; out.verts.push_back({mesh.positions[u * 3u], mesh.positions[u * 3u + 1u], mesh.positions[u * 3u + 2u]}); }
    if (!seen[v]) { seen[v] = 1u; out.verts.push_back({mesh.positions[v * 3u], mesh.positions[v * 3u + 1u], mesh.positions[v * 3u + 2u]}); }
  }
  return out;
}

OpenLoopGeom extract_open_loop_geom(
    const ProceduralBoneMesh& mesh, int x_sign_filter, float y_min_f, float y_max_f,
    uint32_t valid_joint_mask, const V3* anchor_ctr = nullptr) {
  return extract_open_loop_from_edges(mesh, extract_all_open_edges(mesh), x_sign_filter, y_min_f, y_max_f, valid_joint_mask, anchor_ctr);
}

V3 centroid_of(const std::vector<V3>& pts) noexcept {
  if (pts.empty()) return {};
  V3 s{};
  for (const V3& p : pts) s = s + p;
  return s * (1.0f / static_cast<float>(pts.size()));
}

/// Closest point distance squared from `p` to triangle `(a, b, c)` (Ericson RTCD).
float point_tri_dist2(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return len2_3(p - a);
  const V3 bp = p - b;
  const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return len2_3(p - b);
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-9f, d1 - d3);
    return len2_3(p - (a + ab * v));
  }
  const V3 cp = p - c;
  const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return len2_3(p - c);
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-9f, d2 - d6);
    return len2_3(p - (a + ac * w));
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-9f, (d4 - d3) + (d5 - d6));
    return len2_3(p - (b + (c - b) * w));
  }
  const float denom = 1.0f / std::max(1e-9f, va + vb + vc);
  const float v = vb * denom, w = vc * denom;
  return len2_3(p - (a + ab * v + ac * w));
}

/// Exact max 3D point-to-surface-triangle distance (in mm) from every open-rim vertex in `rim`
/// to local surface triangles of `target` within `[y_lo..y_hi]` and optional `x_sign_filter`.
/// Works seamlessly with intentional internal proximal overlap skirts (`Skin_Hands`, `Skin_Feet`, `Skin_HeadFace`)
/// while catching ANY overhanging forearm/ankle cuff OR detached extremity at 30x+ SNR!
float rim_to_surface_max_gap_mm(
    const std::vector<V3>& rim,
    const ProceduralBoneMesh& target,
    int x_sign_filter,
    float y_lo,
    float y_hi,
    float max_abs_x = 10.0f) {
  if (rim.empty() || target.positions.empty() || target.indices.size() < 3u) return 0.0f;
  struct SurfTri { V3 a; V3 b; V3 c; };
  std::vector<SurfTri> tris;
  const size_t tnv = target.positions.size() / 3u;
  const size_t tnt = target.indices.size() / 3u;
  tris.reserve(1024u);
  for (size_t ti = 0u; ti < tnt; ++ti) {
    const uint32_t i0 = target.indices[ti * 3u], i1 = target.indices[ti * 3u + 1u], i2 = target.indices[ti * 3u + 2u];
    if (i0 >= tnv || i1 >= tnv || i2 >= tnv) continue;
    const V3 a{target.positions[i0 * 3u], target.positions[i0 * 3u + 1u], target.positions[i0 * 3u + 2u]};
    const V3 b{target.positions[i1 * 3u], target.positions[i1 * 3u + 1u], target.positions[i1 * 3u + 2u]};
    const V3 c{target.positions[i2 * 3u], target.positions[i2 * 3u + 1u], target.positions[i2 * 3u + 2u]};
    if (std::max({a.y, b.y, c.y}) < y_lo || std::min({a.y, b.y, c.y}) > y_hi) continue;
    if (x_sign_filter > 0 && std::max({a.x, b.x, c.x}) < 0.0f) continue;
    if (x_sign_filter < 0 && std::min({a.x, b.x, c.x}) > 0.0f) continue;
    if (std::min({std::fabs(a.x), std::fabs(b.x), std::fabs(c.x)}) > max_abs_x) continue;
    tris.push_back({a, b, c});
  }
  if (tris.empty()) return 0.0f;
  const float max_d2 = parallel_reduce_blocks(
      rim.size(), 8u, 0.0f,
      [&](size_t beg, size_t end, float& loc_max) {
        for (size_t i = beg; i < end; ++i) {
          float best = 1e9f;
          for (const auto& tr : tris) best = std::min(best, point_tri_dist2(rim[i], tr.a, tr.b, tr.c));
          if (best < 1e8f && best > loc_max) loc_max = best;
        }
      },
      [](float& a, float b) { a = std::max(a, b); });
  return std::sqrt(max_d2) * 1000.0f;
}

void push_issue(
    AnatomyRealismReport& rep,
    RealismIssueKind kind,
    RealismSeverity sev,
    const char* zone,
    const std::string& msg,
    float measured,
    float limit,
    const char* units,
    const V3& pos) {
  rep.issues.push_back({kind, sev, zone, msg, measured, limit, units, {pos.x, pos.y, pos.z}});
  if (sev == RealismSeverity::Error) {
    ++rep.error_count;
    rep.valid_realism = false;
    rep.realism_score_0_100 = std::max(0.0f, rep.realism_score_0_100 - 18.0f);
  } else if (sev == RealismSeverity::Warning) {
    ++rep.warning_count;
    rep.realism_score_0_100 = std::max(0.0f, rep.realism_score_0_100 - 5.0f);
  }
}

/// Evaluates local 12-deg concave scoop depth (rollercoaster trough!) & max 2nd-diff wave on a 1D radius sweep.
void measure_1d_wave_metrics(
    const std::vector<float>& r_m,
    const std::vector<V3>& hit_pos,
    float& out_local_dip_mm,
    V3& out_dip_pos,
    float& out_d2_mm,
    V3& out_d2_pos,
    float& out_step_mm) noexcept {
  const size_t n = r_m.size();
  for (size_t k = 1u; k + 1u < n; ++k) {
    if (r_m[k - 1u] <= 0.0f || r_m[k] <= 0.0f || r_m[k + 1u] <= 0.0f) continue;
    const float d2 = std::fabs(r_m[k + 1u] - 2.0f * r_m[k] + r_m[k - 1u]) * 1000.0f;
    if (d2 > out_d2_mm) {
      out_d2_mm = d2;
      out_d2_pos = hit_pos[k];
    }
    const float st = std::max(std::fabs(r_m[k] - r_m[k - 1u]), std::fabs(r_m[k + 1u] - r_m[k])) * 1000.0f;
    if (st > out_step_mm) out_step_mm = st;
  }
  // Local 12-deg span (k-2 .. k+2) trough depth removes global cranial ellipse bias completely!
  for (size_t k = 2u; k + 2u < n; ++k) {
    if (r_m[k - 2u] <= 0.0f || r_m[k] <= 0.0f || r_m[k + 2u] <= 0.0f) continue;
    const float chord = 0.5f * (r_m[k - 2u] + r_m[k + 2u]);
    const float dip = (chord - r_m[k]) * 1000.0f;
    if (dip > out_local_dip_mm) {
      out_local_dip_mm = dip;
      out_dip_pos = hit_pos[k];
    }
  }
}

}  // namespace

AnatomyRealismReport audit_anatomy_realism(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const AnatomyRealismOptions& opt) {
  AnatomyRealismReport rep{};
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));
  const float ger_age = smoothstep01(62.0f, 90.0f, static_cast<float>(genome.age_years));

  const ProceduralBoneMesh* face = nullptr;
  const ProceduralBoneMesh* eyes = nullptr;
  const ProceduralBoneMesh* torso = nullptr;
  const ProceduralBoneMesh* limbs = nullptr;
  const ProceduralBoneMesh* hands = nullptr;
  const ProceduralBoneMesh* feet = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace" && !p.positions.empty()) face = &p;
    else if (p.name == "Eyes_GullstrandGlobes" && !p.positions.empty()) eyes = &p;
    else if (p.name == "Skin_IntegumentTorso" && !p.positions.empty()) torso = &p;
    else if (p.name == "Skin_IntegumentLimbs" && !p.positions.empty()) limbs = &p;
    else if (p.name == "Skin_Hands" && !p.positions.empty()) hands = &p;
    else if (p.name == "Skin_Feet" && !p.positions.empty()) feet = &p;
  }

  // ============================================================================================
  // PART A: Craniofacial Surface Smoothness, Polar Wave Scanner, Tortuosity & Anthropometry
  // ============================================================================================
  if (face != nullptr) {
    rep.audited_face = true;
    const size_t nv = face->positions.size() / 3u;
    const size_t nt = face->indices.size() / 3u;
    std::vector<V3> pts(nv);
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{face->positions[i * 3u], face->positions[i * 3u + 1u], face->positions[i * 3u + 2u]};
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        ++rep.non_finite_verts;
        pts[i] = {0.0f, 0.0f, 0.0f};
      } else {
        pts[i] = p;
      }
    }
    if (rep.non_finite_verts > 0u) {
      push_issue(rep, RealismIssueKind::NonFiniteGeometry, RealismSeverity::Error, "Skin_HeadFace",
                 "Non-finite NaN/Inf vertex coordinates detected in Skin_HeadFace",
                 static_cast<float>(rep.non_finite_verts), 0.0f, "verts", {});
    }

    const HeadFrame hf = extract_head_frame(*face, eyes, h_scale);
    rep.interpupillary_dist_mm = hf.ipd_mm;
    rep.crown_above_eye_mm = (hf.y_max - hf.eye_y) * 1000.0f;

    // Precompute triangle cache + face normals in parallel + 1D Y-bucket index for O(1) slice lookups
    std::vector<TriCache> tcache(nt);
    std::vector<V3> fn_raw(nt, {0.0f, 0.0f, 0.0f});
    std::vector<V3> fn_u(nt, {0.0f, 0.0f, 1.0f});
    std::vector<V3> vn_u(nv, {0.0f, 0.0f, 0.0f});
    bs::parallel_for_range(0u, nt, [&](size_t beg, size_t end) {
      for (size_t ti = beg; ti < end; ++ti) {
        const uint32_t i0 = face->indices[ti * 3u], i1 = face->indices[ti * 3u + 1u], i2 = face->indices[ti * 3u + 2u];
        if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
        const V3 a = pts[i0], b = pts[i1], c = pts[i2];
        tcache[ti].v0 = a;
        tcache[ti].e1 = b - a;
        tcache[ti].e2 = c - a;
        tcache[ti].y_min = std::min({a.y, b.y, c.y});
        tcache[ti].y_max = std::max({a.y, b.y, c.y});
        const V3 fn = cross3(tcache[ti].e1, tcache[ti].e2);
        fn_raw[ti] = fn;
        fn_u[ti] = norm3(fn);
      }
    }, 2048u);
    constexpr size_t kYBuckets = 128u;
    const float yb_lo = hf.y_min - 2e-4f, yb_inv = static_cast<float>(kYBuckets) / std::max(1e-4f, (hf.y_max + 2e-4f) - yb_lo);
    std::array<std::vector<uint32_t>, kYBuckets> y_buckets;
    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(nt); ++ti) {
      const uint32_t i0 = face->indices[ti * 3u], i1 = face->indices[ti * 3u + 1u], i2 = face->indices[ti * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const V3& fn = fn_raw[ti];
      vn_u[i0] = vn_u[i0] + fn; vn_u[i1] = vn_u[i1] + fn; vn_u[i2] = vn_u[i2] + fn;
      const int b0 = std::clamp(static_cast<int>((tcache[ti].y_min - 1e-4f - yb_lo) * yb_inv), 0, static_cast<int>(kYBuckets) - 1);
      const int b1 = std::clamp(static_cast<int>((tcache[ti].y_max + 1e-4f - yb_lo) * yb_inv), 0, static_cast<int>(kYBuckets) - 1);
      for (int b = b0; b <= b1; ++b) y_buckets[static_cast<size_t>(b)].push_back(ti);
    }
    bs::parallel_for(0u, nv, [&](size_t i) { vn_u[i] = norm3(vn_u[i]); }, 512u);

    // Helper: collect exact triangles overlapping horizontal slice `y_slice` via 1D Y-bucket index
    auto gather_yband = [&](float y_slice) {
      std::vector<uint32_t> ids;
      const int b = std::clamp(static_cast<int>((y_slice - yb_lo) * yb_inv), 0, static_cast<int>(kYBuckets) - 1);
      const auto& buck = y_buckets[static_cast<size_t>(b)];
      ids.reserve(buck.size());
      for (uint32_t ti : buck) {
        if (tcache[ti].y_min <= y_slice + 1e-4f && tcache[ti].y_max >= y_slice - 1e-4f) ids.push_back(ti);
      }
      return ids;
    };

    // ------------------------------------------------------------------------------------------
    // 1. Moller-Trumbore Polar Cylindrical Cross-Section Scanner (Cheeks, Temples, Occiput, Jaw)
    // ------------------------------------------------------------------------------------------
    if (opt.check_polar_waves && nt > 100u) {
      V3 worst_ch_dip_p{}, worst_ch_d2_p{}, worst_tm_p{}, worst_occ_p{}, worst_jw_p{}, worst_asym_p{};
      double asym_sq_sum = 0.0;
      size_t asym_cnt = 0u;

      // 1A. Horizontal Cheek Sweeps (5 rows dy = +24..+64 mm, azimuth 24..66 deg step 3 deg, L & R)
      constexpr float kCheekRows[5] = {0.024f, 0.034f, 0.044f, 0.054f, 0.064f};
      constexpr size_t kCheekAngles = 15u;  // 24, 27, ..., 66 deg
      std::array<std::vector<uint32_t>, 5> ch_bands;
      bs::parallel_for(0u, 5u, [&](size_t ri) { ch_bands[ri] = gather_yband(hf.eye_y - kCheekRows[ri] * h_scale); });
      std::array<std::vector<float>, 5> ch_rL, ch_rR;
      std::array<std::vector<V3>, 5> ch_pL, ch_pR;
      for (size_t ri = 0u; ri < 5u; ++ri) {
        ch_rL[ri].assign(kCheekAngles, -1.0f); ch_rR[ri].assign(kCheekAngles, -1.0f);
        ch_pL[ri].resize(kCheekAngles); ch_pR[ri].resize(kCheekAngles);
      }
      bs::parallel_for(0u, 5u * kCheekAngles, [&](size_t idx) {
        const size_t ri = idx / kCheekAngles, k = idx % kCheekAngles;
        const float y_s = hf.eye_y - kCheekRows[ri] * h_scale;
        const V3 orig{0.0f, y_s, hf.head_c.z};
        const float th = (24.0f + 3.0f * static_cast<float>(k)) * kDeg2Rad;
        const V3 dL{std::sin(th), 0.0f, std::cos(th)}, dR{-std::sin(th), 0.0f, std::cos(th)};
        float tL = 0.0f, tR = 0.0f;
        if (cast_outermost_ray_yband(tcache, ch_bands[ri], orig, dL, 0.032f * h_scale, tL)) {
          ch_rL[ri][k] = tL; ch_pL[ri][k] = orig + dL * tL;
        }
        if (cast_outermost_ray_yband(tcache, ch_bands[ri], orig, dR, 0.032f * h_scale, tR)) {
          ch_rR[ri][k] = tR; ch_pR[ri][k] = orig + dR * tR;
        }
      });
      for (size_t ri = 0u; ri < 5u; ++ri) {
        for (size_t k = 0u; k < kCheekAngles; ++k) {
          if (ch_rL[ri][k] > 0.0f && ch_rR[ri][k] > 0.0f) {
            const float diff_mm = std::fabs(ch_rL[ri][k] - ch_rR[ri][k]) * 1000.0f;
            asym_sq_sum += static_cast<double>(diff_mm * diff_mm);
            ++asym_cnt;
            if (diff_mm > rep.bilateral_cheek_max_mm) {
              rep.bilateral_cheek_max_mm = diff_mm;
              worst_asym_p = ch_pL[ri][k];
            }
          }
        }
        float dummy_step = 0.0f;
        measure_1d_wave_metrics(ch_rL[ri], ch_pL[ri], rep.cheek_local_dip_mm, worst_ch_dip_p,
                                rep.cheek_wave_d2_mm, worst_ch_d2_p, dummy_step);
        measure_1d_wave_metrics(ch_rR[ri], ch_pR[ri], rep.cheek_local_dip_mm, worst_ch_dip_p,
                                rep.cheek_wave_d2_mm, worst_ch_d2_p, dummy_step);
      }
      if (asym_cnt > 0u) {
        rep.bilateral_cheek_rms_mm = static_cast<float>(std::sqrt(asym_sq_sum / static_cast<double>(asym_cnt)));
      }

      // 1A-V. Vertical Cheek Column Sweeps (theta = +-36, +-46, +-56 deg, dy = +28..+76 mm step 3 mm):
      // Catches horizontal rollercoaster trenches/ridges smeared across lower cheeks (like v226 mouth-level groove)!
      V3 worst_cv_dip_p{}, worst_cv_d2_p{};
      constexpr float kCheekColsDeg[3] = {36.0f, 46.0f, 56.0f};
      constexpr size_t kCheekVRows = 17u;
      std::array<std::vector<float>, 6> rVs;
      std::array<std::vector<V3>, 6> pVs;
      for (size_t c = 0u; c < 6u; ++c) { rVs[c].assign(kCheekVRows, -1.0f); pVs[c].resize(kCheekVRows); }
      bs::parallel_for(0u, kCheekVRows, [&](size_t k) {
        const float y_s = hf.eye_y - (0.028f + 0.003f * static_cast<float>(k)) * h_scale;
        const auto band = gather_yband(y_s);
        const V3 orig{0.0f, y_s, hf.head_c.z};
        for (size_t ci = 0u; ci < 3u; ++ci) {
          const float th = kCheekColsDeg[ci] * kDeg2Rad;
          for (size_t si = 0u; si < 2u; ++si) {
            const float sgn = (si == 0u) ? 1.0f : -1.0f;
            const V3 d{sgn * std::sin(th), 0.0f, std::cos(th)};
            float t = 0.0f;
            if (cast_outermost_ray_yband(tcache, band, orig, d, 0.032f * h_scale, t)) {
              rVs[ci * 2u + si][k] = t; pVs[ci * 2u + si][k] = orig + d * t;
            }
          }
        }
      });
      for (size_t c = 0u; c < 6u; ++c) {
        float dummy_st = 0.0f;
        measure_1d_wave_metrics(rVs[c], pVs[c], rep.cheek_vert_dip_mm, worst_cv_dip_p,
                                rep.cheek_vert_d2_mm, worst_cv_d2_p, dummy_st);
      }

      auto run_horiz_sweep = [&](const float* rows, size_t n_rows, bool two_sided, size_t n_ang,
                                 float th0_deg, float step_deg, auto&& on_curve) {
        const size_t n_sides = two_sided ? 2u : 1u;
        const size_t n_curves = n_rows * n_sides;
        std::vector<std::vector<uint32_t>> bands(n_rows);
        bs::parallel_for(0u, n_rows, [&](size_t ri) { bands[ri] = gather_yband(hf.eye_y - rows[ri] * h_scale); });
        std::vector<std::vector<float>> rs(n_curves, std::vector<float>(n_ang, -1.0f));
        std::vector<std::vector<V3>> ps(n_curves, std::vector<V3>(n_ang));
        bs::parallel_for(0u, n_curves * n_ang, [&](size_t idx) {
          const size_t c = idx / n_ang, k = idx % n_ang, ri = c / n_sides;
          const float sgn = (two_sided && (c & 1u) != 0u) ? -1.0f : 1.0f;
          const V3 orig{0.0f, hf.eye_y - rows[ri] * h_scale, hf.head_c.z};
          const float th = (th0_deg + step_deg * static_cast<float>(k)) * kDeg2Rad;
          const V3 d{sgn * std::sin(th), 0.0f, std::cos(th)};
          float t = 0.0f;
          if (cast_outermost_ray_yband(tcache, bands[ri], orig, d, 0.032f * h_scale, t)) {
            rs[c][k] = t; ps[c][k] = orig + d * t;
          }
        });
        for (size_t c = 0u; c < n_curves; ++c) on_curve(rs[c], ps[c]);
      };

      // 1B. Forehead & Temple Horizontal Sweeps (dy = -66, -48, -32 mm, azimuth 0..78 deg step 3 deg)
      constexpr float kTempleRows[3] = {-0.066f, -0.048f, -0.032f};
      run_horiz_sweep(kTempleRows, 3u, true, 27u, 0.0f, 3.0f, [&](const auto& rT, const auto& pT) {
        float dummy_dip = 0.0f, dummy_st = 0.0f; V3 dummy_p{};
        measure_1d_wave_metrics(rT, pT, dummy_dip, dummy_p, rep.temple_wave_d2_mm, worst_tm_p, dummy_st);
      });

      // 1C. Pre-Auricular Transition Step Sweep (dy = +10, +26, +42 mm, azimuth 54..72 deg step 2 deg)
      constexpr float kPreRows[3] = {0.010f, 0.026f, 0.042f};
      run_horiz_sweep(kPreRows, 3u, true, 10u, 54.0f, 2.0f, [&](const auto& rP, const auto& pP) {
        float dummy_dip = 0.0f, dummy_d2 = 0.0f; V3 dummy_p{};
        measure_1d_wave_metrics(rP, pP, dummy_dip, dummy_p, dummy_d2, dummy_p, rep.preauricular_step_mm);
      });

      // 1D. Posterior Occiput Sweep (dy = -48, -20, +10 mm, azimuth 140..178 deg step 4 deg -- strictly behind pinna!)
      constexpr float kOccRows[3] = {-0.048f, -0.020f, 0.010f};
      run_horiz_sweep(kOccRows, 3u, false, 10u, 140.0f, 4.0f, [&](const auto& rO, const auto& pO) {
        float dummy_dip = 0.0f, dummy_st = 0.0f; V3 dummy_p{};
        measure_1d_wave_metrics(rO, pO, dummy_dip, dummy_p, rep.occiput_wave_d2_mm, worst_occ_p, dummy_st);
      });

      // 1E. Vertical Chin / Jaw Profile Scan (theta = 0, +-16 deg, dy = +82..+102 mm step 2.5 mm -- stops before throat drop!)
      constexpr float kJawAnglesDeg[3] = {0.0f, 16.0f, -16.0f};
      constexpr size_t kJawRows = 9u;
      std::array<std::vector<float>, 3> rJs;
      std::array<std::vector<V3>, 3> pJs;
      for (size_t ai = 0u; ai < 3u; ++ai) { rJs[ai].assign(kJawRows, -1.0f); pJs[ai].resize(kJawRows); }
      bs::parallel_for(0u, kJawRows, [&](size_t k) {
        const float y_s = hf.eye_y - (0.082f + 0.0025f * static_cast<float>(k)) * h_scale;
        const auto band = gather_yband(y_s);
        const V3 orig{0.0f, y_s, hf.head_c.z};
        for (size_t ai = 0u; ai < 3u; ++ai) {
          const float th = kJawAnglesDeg[ai] * kDeg2Rad;
          const V3 d{std::sin(th), 0.0f, std::cos(th)};
          float t = 0.0f;
          if (cast_outermost_ray_yband(tcache, band, orig, d, 0.032f * h_scale, t)) {
            rJs[ai][k] = t; pJs[ai][k] = orig + d * t;
          }
        }
      });
      for (size_t ai = 0u; ai < 3u; ++ai) {
        float dummy_d2 = 0.0f, dummy_st = 0.0f;
        V3 dummy_p{};
        measure_1d_wave_metrics(rJs[ai], pJs[ai], rep.jaw_shelf_dip_mm, worst_jw_p, dummy_d2, dummy_p, dummy_st);
      }

      // 1E. Sagittal Midline Nasal Dorsum Saddle/Hook Scanner (x = 0, dy = +6..+36 mm step 2 mm):
      // Catches unphysical crushed boxer saddle-nose craters and sharp nasal bridge cliffs!
      V3 worst_nas_dip_p{}, worst_nas_d2_p{};
      {
        constexpr size_t kNasRows = 16u;
        std::vector<float> rN(kNasRows, -1.0f);
        std::vector<V3> pN(kNasRows);
        const V3 d_fwd{0.0f, 0.0f, 1.0f};
        bs::parallel_for(0u, kNasRows, [&](size_t k) {
          const float y_s = hf.eye_y - (0.006f + 0.002f * static_cast<float>(k)) * h_scale;
          const auto band = gather_yband(y_s);
          const V3 orig{0.0f, y_s, hf.head_c.z};
          float t = 0.0f;
          if (cast_outermost_ray_yband(tcache, band, orig, d_fwd, 0.045f * h_scale, t)) {
            rN[k] = t; pN[k] = orig + d_fwd * t;
          }
        });
        float dummy_nst = 0.0f;
        measure_1d_wave_metrics(rN, pN, rep.nasal_dorsum_dip_mm, worst_nas_dip_p,
                                rep.nasal_dorsum_d2_mm, worst_nas_d2_p, dummy_nst);
      }

      // Enforce calibrated polar wave limits!
      const float lim_ch_dip = (3.40f + 1.60f * ger_age) * h_scale;
      const float lim_ch_d2 = (1.50f + 0.90f * ger_age) * h_scale;
      const float lim_cv_dip = (2.60f + 1.40f * ger_age) * h_scale;
      const float lim_cv_d2 = (1.55f + 0.85f * ger_age) * h_scale;
      const float lim_nas_dip = 2.20f * h_scale;
      const float lim_nas_d2 = 1.65f * h_scale;
      const float lim_tm_d2 = (1.95f + 0.85f * ger_age) * h_scale;
      const float lim_occ_d2 = 2.60f * h_scale;
      const float lim_jw_dip = (4.80f + 1.80f * ger_age) * h_scale;

      if (rep.cheek_local_dip_mm > lim_ch_dip) {
        push_issue(rep, RealismIssueKind::CheekRollercoasterWave, RealismSeverity::Error, "SmoothCheek",
                   "Unphysical rollercoaster concave scoop detected along horizontal cheek profile",
                   rep.cheek_local_dip_mm, lim_ch_dip, "mm", worst_ch_dip_p);
      }
      if (rep.cheek_wave_d2_mm > lim_ch_d2) {
        push_issue(rep, RealismIssueKind::CheekRollercoasterWave, RealismSeverity::Error, "SmoothCheek",
                   "High-frequency second-order surface wave oscillation detected on cheek plane",
                   rep.cheek_wave_d2_mm, lim_ch_d2, "mm", worst_ch_d2_p);
      }
      if (rep.cheek_vert_dip_mm > lim_cv_dip) {
        push_issue(rep, RealismIssueKind::CheekRollercoasterWave, RealismSeverity::Error, "SmoothCheekVertical",
                   "Unphysical horizontal rollercoaster trench detected across vertical cheek profile",
                   rep.cheek_vert_dip_mm, lim_cv_dip, "mm", worst_cv_dip_p);
      }
      if (rep.cheek_vert_d2_mm > lim_cv_d2) {
        push_issue(rep, RealismIssueKind::CheekRollercoasterWave, RealismSeverity::Error, "SmoothCheekVertical",
                   "High-frequency vertical surface wave oscillation detected across cheek plane",
                   rep.cheek_vert_d2_mm, lim_cv_d2, "mm", worst_cv_d2_p);
      }
      if (rep.nasal_dorsum_dip_mm > lim_nas_dip) {
        push_issue(rep, RealismIssueKind::NasalDorsumDeformity, RealismSeverity::Error, "NasalDorsum",
                   "Unphysical concave saddle-nose crater detected along sagittal nasal bridge",
                   rep.nasal_dorsum_dip_mm, lim_nas_dip, "mm", worst_nas_dip_p);
      }
      if (rep.nasal_dorsum_d2_mm > lim_nas_d2) {
        push_issue(rep, RealismIssueKind::NasalDorsumDeformity, RealismSeverity::Error, "NasalDorsum",
                   "Sharp sagittal kink/step discontinuity detected along nasal dorsum",
                   rep.nasal_dorsum_d2_mm, lim_nas_d2, "mm", worst_nas_d2_p);
      }
      if (rep.temple_wave_d2_mm > lim_tm_d2) {
        push_issue(rep, RealismIssueKind::TempleOrForeheadWave, RealismSeverity::Error, "SmoothForeheadTemple",
                   "Unphysical bump/wave detected on forehead or supra-auricular temple vault",
                   rep.temple_wave_d2_mm, lim_tm_d2, "mm", worst_tm_p);
      }
      if (rep.occiput_wave_d2_mm > lim_occ_d2) {
        push_issue(rep, RealismIssueKind::TempleOrForeheadWave, RealismSeverity::Warning, "SmoothOcciput",
                   "Localized ridge or dent detected on posterior cranial occiput",
                   rep.occiput_wave_d2_mm, lim_occ_d2, "mm", worst_occ_p);
      }
      if (rep.jaw_shelf_dip_mm > lim_jw_dip) {
        push_issue(rep, RealismIssueKind::JawOrChinShelf, RealismSeverity::Error, "SmoothJawChin",
                   "Unphysical horizontal chin/mandible pancake shelf dip detected",
                   rep.jaw_shelf_dip_mm, lim_jw_dip, "mm", worst_jw_p);
      }
      if (opt.check_bilateral_symmetry && !opt.allow_asymmetric_expression) {
        const float lim_asym = 6.50f * h_scale;
        if (rep.bilateral_cheek_max_mm > lim_asym) {
          push_issue(rep, RealismIssueKind::BilateralAsymmetry, RealismSeverity::Error, "SmoothCheek",
                     "Excessive bilateral L/R cheek surface asymmetry in neutral resting pose",
                     rep.bilateral_cheek_max_mm, lim_asym, "mm", worst_asym_p);
        }
      }
    }

    // ------------------------------------------------------------------------------------------
    // 2. Clinical Craniofacial Anthropometry (Direct Through-Distances via Exact Ray Casts!)
    // ------------------------------------------------------------------------------------------
    if (opt.check_anthropometry && nt > 100u) {
      float r_gl = 0.0f, r_oc = 0.0f, r_wl = 0.0f, r_wr = 0.0f;
      {
        const float y_gl = hf.eye_y + 0.012f * h_scale;
        const auto b_gl = gather_yband(y_gl);
        (void)cast_outermost_ray_yband(tcache, b_gl, {0.0f, y_gl, hf.head_c.z}, {0.0f, 0.0f, 1.0f}, 0.032f * h_scale, r_gl);
      }
      for (float dy_o : {-0.010f, 0.015f, 0.040f}) {
        const float y_o = hf.eye_y + dy_o * h_scale;
        const auto b_o = gather_yband(y_o);
        float t_o = 0.0f;
        if (cast_outermost_ray_yband(tcache, b_o, {0.0f, y_o, hf.head_c.z}, {0.0f, 0.0f, -1.0f}, 0.032f * h_scale, t_o)) {
          r_oc = std::max(r_oc, t_o);
        }
      }
      {
        const float y_w = hf.eye_y + 0.042f * h_scale;
        const auto b_w = gather_yband(y_w);
        (void)cast_outermost_ray_yband(tcache, b_w, {0.0f, y_w, hf.head_c.z}, {1.0f, 0.0f, 0.0f}, 0.032f * h_scale, r_wl);
        (void)cast_outermost_ray_yband(tcache, b_w, {0.0f, y_w, hf.head_c.z}, {-1.0f, 0.0f, 0.0f}, 0.032f * h_scale, r_wr);
      }
      if (r_gl > 0.0f && r_oc > 0.0f) {
        rep.cranial_ap_depth_mm = (r_gl + r_oc) * 1000.0f;
      }
      if (r_wl > 0.0f && r_wr > 0.0f) {
        rep.cranial_width_mm = (r_wl + r_wr) * 1000.0f;
      }
      if (rep.cranial_ap_depth_mm > 1.0f && rep.cranial_width_mm > 1.0f) {
        rep.cephalic_index = (rep.cranial_width_mm / rep.cranial_ap_depth_mm) * 100.0f;
      }
      // Measure anterior midline menton (lowest anterior chin point with |x| < 12 mm, z > head_c.z + 32 mm)
      float chin_y_min = 1e9f;
      for (size_t i = 0u; i < nv; ++i) {
        const V3& p = pts[i];
        if (std::fabs(p.x) < 0.014f * h_scale && p.z > hf.head_c.z + 0.036f * h_scale &&
            p.y < hf.eye_y - 0.070f * h_scale && p.y > hf.eye_y - 0.145f * h_scale) {
          chin_y_min = std::min(chin_y_min, p.y);
        }
      }
      if (chin_y_min < 1e8f) {
        rep.chin_below_eye_mm = (hf.eye_y - chin_y_min) * 1000.0f;
      }

      // Human cranial size scales allometrically (`h_scale^0.35`, Farkas 1994), NOT linearly with body stature!
      const float head_allom = std::pow(h_scale, 0.35f);
      const float ap_norm = rep.cranial_ap_depth_mm / head_allom;
      const float crn_norm = rep.crown_above_eye_mm / head_allom;
      if (hf.has_eyes && (rep.interpupillary_dist_mm < 52.0f || rep.interpupillary_dist_mm > 74.0f)) {
        push_issue(rep, RealismIssueKind::AnthropometryOutOfBounds, RealismSeverity::Error, "Anthropometry",
                   "Interpupillary distance (IPD) outside adult clinical range [52..74 mm]",
                   rep.interpupillary_dist_mm, 74.0f, "mm", hf.head_c);
      }
      if (rep.cranial_ap_depth_mm > 1.0f && (ap_norm < 160.0f || ap_norm > 224.0f)) {
        push_issue(rep, RealismIssueKind::AnthropometryOutOfBounds, RealismSeverity::Error, "Anthropometry",
                   "Cranial AP depth (glabella-occiput) outside human adult bounds [160..224 mm]",
                   ap_norm, 224.0f, "mm", hf.head_c);
      }
      if (rep.cephalic_index > 1.0f && (rep.cephalic_index < 65.0f || rep.cephalic_index > 95.0f)) {
        push_issue(rep, RealismIssueKind::AnthropometryOutOfBounds, RealismSeverity::Error, "Anthropometry",
                   "Cephalic Index (width/AP * 100) outside human adult bounds [65..95]",
                   rep.cephalic_index, 95.0f, "index", hf.head_c);
      }
      if (crn_norm < 76.0f || crn_norm > 134.0f) {
        push_issue(rep, RealismIssueKind::AnthropometryOutOfBounds, RealismSeverity::Error, "Anthropometry",
                   "Cranial vault height above eyes outside adult bounds [76..134 mm]",
                   crn_norm, 134.0f, "mm", {0.0f, hf.y_max, hf.head_c.z});
      }
    }

    // ------------------------------------------------------------------------------------------
    // 3. Smooth-Zone Dihedral Crease, Folded-Triangle, Laplacian & Geodesic Tortuosity Audit
    // ------------------------------------------------------------------------------------------
    if ((opt.check_smooth_creases || opt.check_surface_tortuosity) && nt > 100u) {
      // Classify exterior smooth facial zones strictly from topology-independent 3D geometry!
      // Zone codes: 0=Feature/Internal, 1=SmoothCheek, 2=SmoothForeheadTemple, 3=SmoothJawChin, 4=SmoothOcciput
      std::vector<uint8_t> zone(nv, 0u);
      // Fast 2D polar exterior-envelope lookup table (36 Y-bands x 64 azimuth bins) so internal
      // oral/labial mucosa vertices (sitting > 4.5 mm inside exterior skin) are 100% excluded
      // WITHOUT discarding folded-back exterior crease triangles!
      constexpr size_t kEnvY = 36u;
      constexpr size_t kEnvA = 64u;
      std::array<float, kEnvY * kEnvA> env_rmax{};
      env_rmax.fill(0.0f);
      const float env_y0 = hf.eye_y - 0.135f * h_scale;
      const float env_y1 = hf.eye_y + 0.125f * h_scale;
      auto env_bin = [&](const V3& p) -> size_t {
        const int iy = std::clamp(static_cast<int>(((p.y - env_y0) / std::max(1e-4f, env_y1 - env_y0)) * static_cast<float>(kEnvY)),
                                  0, static_cast<int>(kEnvY) - 1);
        float ang = std::atan2(p.x, p.z - hf.head_c.z);
        if (ang < 0.0f) ang += 2.0f * kPi;
        const int ia = std::clamp(static_cast<int>((ang / (2.0f * kPi)) * static_cast<float>(kEnvA)),
                                  0, static_cast<int>(kEnvA) - 1);
        return static_cast<size_t>(iy) * kEnvA + static_cast<size_t>(ia);
      };
      for (size_t i = 0u; i < nv; ++i) {
        const float r = std::hypot(pts[i].x, pts[i].z - hf.head_c.z);
        const size_t b = env_bin(pts[i]);
        if (r > env_rmax[b]) env_rmax[b] = r;
      }

      bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
          const V3& p = pts[i];
          const float ax = std::fabs(p.x);
          const float dy = hf.eye_y - p.y;
          const float dz_c = p.z - hf.head_c.z;
          const float r_xz = std::hypot(p.x, dz_c);
          const float th_deg = std::atan2(ax, dz_c) * kRad2Deg;
          // Must sit strictly on the outermost visible skin shell (within 4.5 mm of local polar max radius!)
          if (r_xz < env_rmax[env_bin(p)] - 0.0045f * h_scale) continue;
          if (len3(p - hf.head_c) < 0.068f * h_scale) continue;
          // Exclude full auricle pinna + posterior helix sulcus (`theta in [70..140 deg], dy in [-24..68 mm]`)
          const bool in_ear = (th_deg > 70.0f && th_deg < 140.0f && dy > -0.024f * h_scale && dy < 0.068f * h_scale);
          if (in_ear) continue;

          if (ax >= 0.034f * h_scale && ax <= 0.062f * h_scale &&
              dy >= 0.020f * h_scale && dy <= 0.060f * h_scale && th_deg <= 68.0f) {
            zone[i] = 1u;  // SmoothCheek (cleanly lateral to mouth commissure & anterior to ear!)
          } else if (dy >= -0.084f * h_scale && dy <= -0.028f * h_scale && th_deg <= 82.0f) {
            zone[i] = 2u;  // SmoothForeheadTemple
          } else if (dy >= 0.090f * h_scale && dy <= 0.104f * h_scale &&
                     ax <= 0.044f * h_scale && dz_c > 0.022f * h_scale && th_deg <= 60.0f) {
            zone[i] = 3u;  // SmoothJawChin (anterior chin/mandible face below oral vestibule, above throat turn!)
          } else if (th_deg >= 140.0f && dy >= -0.075f * h_scale && dy <= 0.022f * h_scale) {
            zone[i] = 4u;  // SmoothOcciput (strictly posterior to auricle helix!)
          }
        }
      }, 512u);

      // Build shared edge -> triangle adjacency & 1-ring vertex adjacency + folded-triangle count in parallel
      struct SharedEdge { uint64_t ek; uint32_t t0; uint32_t t1; };
      struct FoldAcc { size_t cnt = 0u; V3 last_p{}; };
      constexpr uint64_t kInvalidEdge = ~uint64_t{0};
      std::vector<std::pair<uint64_t, uint32_t>> raw_edges(nt * 3u, {kInvalidEdge, 0u});
      const FoldAcc fold_res = parallel_reduce_blocks(
          nt, 2048u, FoldAcc{},
          [&](size_t beg, size_t end, FoldAcc& acc) {
            for (size_t ti = beg; ti < end; ++ti) {
              const uint32_t i0 = face->indices[ti * 3u];
              const uint32_t i1 = face->indices[ti * 3u + 1u];
              const uint32_t i2 = face->indices[ti * 3u + 2u];
              if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
              // Check folded-back / inverted exterior smooth-zone triangles
              if (zone[i0] != 0u && zone[i1] != 0u && zone[i2] != 0u) {
                const V3 ctr = (pts[i0] + pts[i1] + pts[i2]) * (1.0f / 3.0f);
                if (dot3(fn_u[ti], norm3(ctr - hf.head_c)) < -0.18f) { ++acc.cnt; acc.last_p = ctr; }
              }
              const uint32_t t32 = static_cast<uint32_t>(ti);
              raw_edges[ti * 3u]      = {edge_key(i0, i1), t32};
              raw_edges[ti * 3u + 1u] = {edge_key(i1, i2), t32};
              raw_edges[ti * 3u + 2u] = {edge_key(i2, i0), t32};
            }
          },
          [](FoldAcc& a, const FoldAcc& b) { if (b.cnt > 0u) { a.cnt += b.cnt; a.last_p = b.last_p; } });
      rep.smooth_folded_triangles += fold_res.cnt;
      const V3 worst_fold_p = fold_res.last_p;

      std::sort(raw_edges.begin(), raw_edges.end());
      std::vector<std::vector<uint32_t>> adj(nv);
      std::vector<SharedEdge> shared_edges;
      shared_edges.reserve(nt * 3u / 2u);
      for (size_t e = 0u; e < raw_edges.size() && raw_edges[e].first != kInvalidEdge;) {
        size_t e2 = e + 1u;
        while (e2 < raw_edges.size() && raw_edges[e2].first == raw_edges[e].first) ++e2;
        const uint64_t ek = raw_edges[e].first;
        const uint32_t u = static_cast<uint32_t>(ek >> 32u);
        const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
        adj[u].push_back(v); adj[v].push_back(u);
        if (e2 - e >= 2u) shared_edges.push_back({ek, raw_edges[e].second, raw_edges[e + 1u].second});
        e = e2;
      }

      if (opt.check_smooth_creases) {
        struct DihAcc { std::array<MaxHit, 4> z{}; };
        const DihAcc dih = parallel_reduce_blocks(
            shared_edges.size(), 2048u, DihAcc{},
            [&](size_t beg, size_t end, DihAcc& acc) {
              for (size_t ei = beg; ei < end; ++ei) {
                const auto& se = shared_edges[ei];
                const uint32_t u = static_cast<uint32_t>(se.ek >> 32u);
                const uint32_t v = static_cast<uint32_t>(se.ek & 0xFFFFFFFFu);
                if (zone[u] == 0u || zone[u] != zone[v]) continue;
                const float c = std::clamp(dot3(fn_u[se.t0], fn_u[se.t1]), -1.0f, 1.0f);
                acc.z[zone[u] - 1u].update(std::acos(c) * kRad2Deg, (pts[u] + pts[v]) * 0.5f);
              }
            },
            [](DihAcc& a, const DihAcc& b) {
              for (size_t k = 0u; k < 4u; ++k) a.z[k].update(b.z[k].val, b.z[k].pos);
            });
        rep.cheek_max_dihedral_deg = dih.z[0].val;
        rep.forehead_temple_max_dihedral_deg = dih.z[1].val;
        rep.jaw_chin_max_dihedral_deg = dih.z[2].val;
        rep.occiput_max_dihedral_deg = dih.z[3].val;
        const V3 worst_ch_dih_p = dih.z[0].pos, worst_fh_dih_p = dih.z[1].pos;
        const V3 worst_jw_dih_p = dih.z[2].pos, worst_occ_dih_p = dih.z[3].pos;

        const MaxHit lap = parallel_reduce_blocks(
            nv, 1024u, MaxHit{},
            [&](size_t beg, size_t end, MaxHit& acc) {
              for (size_t i = beg; i < end; ++i) {
                if (zone[i] == 0u || adj[i].size() < 3u) continue;
                V3 avg{};
                for (uint32_t nb : adj[i]) avg = avg + pts[nb];
                avg = avg * (1.0f / static_cast<float>(adj[i].size()));
                acc.update(std::fabs(dot3(pts[i] - avg, vn_u[i])) * 1000.0f, pts[i]);
              }
            },
            merge_max_hit);
        rep.smooth_max_laplacian_mm = lap.val;
        const V3 worst_lap_p = lap.pos;

        const float lim_ch_dih = 40.0f + 16.0f * ger_age;
        const float lim_fh_dih = 36.0f + 14.0f * ger_age;
        const float lim_jw_dih = 64.0f + 14.0f * ger_age;
        const float lim_occ_dih = 44.0f;
        const float lim_lap_mm = (2.10f + 0.90f * ger_age) * h_scale;

        if (rep.cheek_max_dihedral_deg > lim_ch_dih) {
          push_issue(rep, RealismIssueKind::SmoothZoneCrease, RealismSeverity::Error, "SmoothCheek",
                     "Sharp non-anatomical dihedral crease detected on cheek surface",
                     rep.cheek_max_dihedral_deg, lim_ch_dih, "deg", worst_ch_dih_p);
        }
        if (rep.forehead_temple_max_dihedral_deg > lim_fh_dih) {
          push_issue(rep, RealismIssueKind::SmoothZoneCrease, RealismSeverity::Error, "SmoothForeheadTemple",
                     "Sharp crease or bump detected on forehead/temple surface",
                     rep.forehead_temple_max_dihedral_deg, lim_fh_dih, "deg", worst_fh_dih_p);
        }
        if (rep.jaw_chin_max_dihedral_deg > lim_jw_dih) {
          push_issue(rep, RealismIssueKind::JawOrChinShelf, RealismSeverity::Error, "SmoothJawChin",
                     "Sharp horizontal shelf or crease detected on chin/mandible surface",
                     rep.jaw_chin_max_dihedral_deg, lim_jw_dih, "deg", worst_jw_dih_p);
        }
        if (rep.occiput_max_dihedral_deg > lim_occ_dih) {
          push_issue(rep, RealismIssueKind::SmoothZoneCrease, RealismSeverity::Error, "SmoothOcciput",
                     "Sharp crease or pinch detected on posterior cranial occiput",
                     rep.occiput_max_dihedral_deg, lim_occ_dih, "deg", worst_occ_dih_p);
        }
        if (rep.smooth_max_laplacian_mm > lim_lap_mm) {
          push_issue(rep, RealismIssueKind::SmoothZoneCrease, RealismSeverity::Error, "SmoothFace",
                     "Localized normal-height Laplacian spike detected in smooth facial zone",
                     rep.smooth_max_laplacian_mm, lim_lap_mm, "mm", worst_lap_p);
        }
        if (rep.smooth_folded_triangles > 0u) {
          push_issue(rep, RealismIssueKind::FoldedSmoothTriangle, RealismSeverity::Error, "SmoothFace",
                     "Folded-back / inverted exterior triangles detected in smooth facial zone",
                     static_cast<float>(rep.smooth_folded_triangles), 0.0f, "tris", worst_fold_p);
        }
      }

      // 3B. Geodesic Surface-Path vs Euclidean Through-Distance Tortuosity (`L_geo / L_euc`)
      if (opt.check_surface_tortuosity) {
        auto eval_zone_tortuosity = [&](uint8_t target_z, V3& worst_p) -> float {
          std::vector<uint32_t> seeds;
          size_t stride_cnt = 0u;
          for (uint32_t s = 0u; s < static_cast<uint32_t>(nv); ++s) {
            if (zone[s] == target_z && (stride_cnt++ & 3u) == 0u) seeds.push_back(s);
          }
          const MaxHit res = parallel_reduce_blocks(
              seeds.size(), 64u, MaxHit{1.0f, {}},
              [&](size_t beg, size_t end, MaxHit& acc) {
                std::vector<uint32_t> stamp(nv, 0u), visited, fr, nf;
                std::vector<float> dist(nv, 0.0f);
                visited.reserve(96u); fr.reserve(64u); nf.reserve(64u);
                uint32_t cur_tag = 0u;
                for (size_t si = beg; si < end; ++si) {
                  const uint32_t s = seeds[si];
                  if (++cur_tag == 0u) { std::fill(stamp.begin(), stamp.end(), 0u); cur_tag = 1u; }
                  visited.clear(); fr.clear();
                  stamp[s] = cur_tag; dist[s] = 0.0f;
                  visited.push_back(s); fr.push_back(s);
                  for (int hop = 0; hop < 4; ++hop) {
                    nf.clear();
                    for (uint32_t u : fr) {
                      const float du = dist[u];
                      for (uint32_t v : adj[u]) {
                        const float nd = du + len3(pts[v] - pts[u]);
                        if (stamp[v] != cur_tag) {
                          stamp[v] = cur_tag; dist[v] = nd;
                          visited.push_back(v); nf.push_back(v);
                        } else if (nd < dist[v]) {
                          dist[v] = nd; nf.push_back(v);
                        }
                      }
                    }
                    fr.swap(nf);
                    if (fr.empty()) break;
                  }
                  for (uint32_t v : visited) {
                    if (zone[v] != target_z) continue;
                    const float le = len3(pts[v] - pts[s]);
                    if (le >= 0.014f * h_scale) acc.update(dist[v] / le, pts[s]);
                  }
                }
              },
              merge_max_hit);
          worst_p = res.pos;
          return res.val;
        };

        V3 worst_tc_p{}, worst_tj_p{};
        rep.cheek_max_tortuosity = eval_zone_tortuosity(1u, worst_tc_p);
        rep.jaw_max_tortuosity = eval_zone_tortuosity(3u, worst_tj_p);
        const float lim_tc = 1.75f + 0.15f * ger_age;
        const float lim_tj = 1.85f + 0.15f * ger_age;
        if (rep.cheek_max_tortuosity > lim_tc) {
          push_issue(rep, RealismIssueKind::ExcessiveSurfaceTortuosity, RealismSeverity::Error, "SmoothCheek",
                     "Excessive geodesic-vs-Euclidean surface folding/pinching on cheek",
                     rep.cheek_max_tortuosity, lim_tc, "ratio", worst_tc_p);
        }
        if (rep.jaw_max_tortuosity > lim_tj) {
          push_issue(rep, RealismIssueKind::ExcessiveSurfaceTortuosity, RealismSeverity::Error, "SmoothJawChin",
                     "Excessive geodesic-vs-Euclidean surface folding/shelf on jaw/chin",
                     rep.jaw_max_tortuosity, lim_tj, "ratio", worst_tj_p);
        }
      }
    }
  }

  // ============================================================================================
  // PART B: Bidirectional Multi-Mesh Anatomical Seam Continuity (Neck, L/R Wrists, L/R Ankles!)
  // ============================================================================================
  if (opt.check_seam_continuity) {
    auto bit = [](RigJointId j) -> uint32_t { return 1u << static_cast<uint8_t>(j); };
    const float lim_seam = 4.80f * h_scale;
    // Internal Phase H52 8 mm proximal overlap skirt tucks `1.8 mm + 8 mm * sin(arm_tilt)` (~5-6.5 mm) inside tilted forearms/shins!
    const float lim_skirt = 8.20f * h_scale;

    if (face != nullptr && torso != nullptr) {
      rep.audited_seams = true;
      float f_ymin = 1e9f;
      const size_t fnv = face->positions.size() / 3u;
      for (size_t i = 0u; i < fnv; ++i) f_ymin = std::min(f_ymin, face->positions[i * 3u + 1u]);
      const V3 neck_anchor{0.0f, f_ymin + 0.008f * h_scale, 0.0f};
      const auto face_collar = extract_open_loop_geom(*face, 0, f_ymin - 0.003f, f_ymin + 0.055f * h_scale, 0u, &neck_anchor);
      if (!face_collar.verts.empty()) {
        // `Skin_HeadFace` neck collar welds flush onto `Skin_IntegumentTorso` surface triangles (not an open rim!).
        struct TorTri { V3 a; V3 b; V3 c; };
        std::vector<TorTri> tor_tris;
        const size_t tnv = torso->positions.size() / 3u;
        const size_t tnt = torso->indices.size() / 3u;
        tor_tris.reserve(1024u);
        for (size_t ti = 0u; ti < tnt; ++ti) {
          const uint32_t i0 = torso->indices[ti * 3u], i1 = torso->indices[ti * 3u + 1u], i2 = torso->indices[ti * 3u + 2u];
          if (i0 >= tnv || i1 >= tnv || i2 >= tnv) continue;
          const V3 a{torso->positions[i0 * 3u], torso->positions[i0 * 3u + 1u], torso->positions[i0 * 3u + 2u]};
          const V3 b{torso->positions[i1 * 3u], torso->positions[i1 * 3u + 1u], torso->positions[i1 * 3u + 2u]};
          const V3 c{torso->positions[i2 * 3u], torso->positions[i2 * 3u + 1u], torso->positions[i2 * 3u + 2u]};
          const float ty_max = std::max({a.y, b.y, c.y});
          const float ty_min = std::min({a.y, b.y, c.y});
          if (ty_max < f_ymin - 0.035f * h_scale || ty_min > f_ymin + 0.095f * h_scale) continue;
          if (std::min({std::fabs(a.x), std::fabs(b.x), std::fabs(c.x)}) > 0.130f * h_scale) continue;
          tor_tris.push_back({a, b, c});
        }
        if (!tor_tris.empty()) {
          const MaxHit nh = parallel_reduce_blocks(
              face_collar.verts.size(), 8u, MaxHit{0.0f, face_collar.verts.front()},
              [&](size_t beg, size_t end, MaxHit& acc) {
                for (size_t ci = beg; ci < end; ++ci) {
                  const V3& cp = face_collar.verts[ci];
                  float best = 1e9f;
                  for (const auto& tr : tor_tris) best = std::min(best, point_tri_dist2(cp, tr.a, tr.b, tr.c));
                  if (best < 1e8f) acc.update(best, cp);
                }
              },
              merge_max_hit);
          rep.neck_seam_max_gap_mm = std::sqrt(nh.val) * 1000.0f;
          if (rep.neck_seam_max_gap_mm > lim_seam) {
            push_issue(rep, RealismIssueKind::AnatomicalSeamGap, RealismSeverity::Error, "NeckCollarSeam",
                       "Neck collar surface gap between Skin_HeadFace and Skin_IntegumentTorso",
                       rep.neck_seam_max_gap_mm, lim_seam, "mm", nh.pos);
          }
        }
      }
    }

    const auto limbs_open_edges = (limbs != nullptr && (hands != nullptr || feet != nullptr))
                                      ? extract_all_open_edges(*limbs)
                                      : std::vector<std::pair<uint32_t, uint32_t>>{};
    if (hands != nullptr && limbs != nullptr) {
      rep.audited_seams = true;
      const uint32_t j_arm_l = bit(RigJointId::ForearmL) | bit(RigJointId::HandL) | bit(RigJointId::UpperArmL);
      const uint32_t j_arm_r = bit(RigJointId::ForearmR) | bit(RigJointId::HandR) | bit(RigJointId::UpperArmR);
      const auto hands_open = extract_all_open_edges(*hands);
      const auto hl = extract_open_loop_from_edges(*hands, hands_open, +1, 0.55f * h_scale, 1.35f * h_scale, 0u);
      const auto hr = extract_open_loop_from_edges(*hands, hands_open, -1, 0.55f * h_scale, 1.35f * h_scale, 0u);
      if (!hl.verts.empty()) {
        const V3 hc = centroid_of(hl.verts);
        const auto ll = extract_open_loop_from_edges(*limbs, limbs_open_edges, +1, hc.y - 0.12f * h_scale, hc.y + 0.12f * h_scale, j_arm_l, &hc);
        if (!ll.verts.empty()) {
          const float g_l2h = rim_to_surface_max_gap_mm(ll.verts, *hands, +1, hc.y - 0.045f * h_scale, hc.y + 0.045f * h_scale);
          const float g_h2l = rim_to_surface_max_gap_mm(hl.verts, *limbs, +1, hc.y - 0.045f * h_scale, hc.y + 0.045f * h_scale);
          rep.wrist_l_max_gap_mm = g_l2h;
          if (g_l2h > lim_seam || g_h2l > lim_skirt) {
            push_issue(rep, RealismIssueKind::AnatomicalSeamGap, RealismSeverity::Error, "WristSeam_L",
                       "Bidirectional open-cuff gap/overhang at Left wrist (Skin_Hands <-> Skin_IntegumentLimbs)",
                       (g_l2h > lim_seam) ? g_l2h : g_h2l, (g_l2h > lim_seam) ? lim_seam : lim_skirt, "mm", hc);
          }
        }
      }
      if (!hr.verts.empty()) {
        const V3 hc = centroid_of(hr.verts);
        const auto lr = extract_open_loop_from_edges(*limbs, limbs_open_edges, -1, hc.y - 0.12f * h_scale, hc.y + 0.12f * h_scale, j_arm_r, &hc);
        if (!lr.verts.empty()) {
          const float g_l2h = rim_to_surface_max_gap_mm(lr.verts, *hands, -1, hc.y - 0.045f * h_scale, hc.y + 0.045f * h_scale);
          const float g_h2l = rim_to_surface_max_gap_mm(hr.verts, *limbs, -1, hc.y - 0.045f * h_scale, hc.y + 0.045f * h_scale);
          rep.wrist_r_max_gap_mm = g_l2h;
          if (g_l2h > lim_seam || g_h2l > lim_skirt) {
            push_issue(rep, RealismIssueKind::AnatomicalSeamGap, RealismSeverity::Error, "WristSeam_R",
                       "Bidirectional open-cuff gap/overhang at Right wrist (Skin_Hands <-> Skin_IntegumentLimbs)",
                       (g_l2h > lim_seam) ? g_l2h : g_h2l, (g_l2h > lim_seam) ? lim_seam : lim_skirt, "mm", hc);
          }
        }
      }
    }

    if (feet != nullptr && limbs != nullptr) {
      rep.audited_seams = true;
      const uint32_t j_leg_l = bit(RigJointId::LowerLegL) | bit(RigJointId::FootL) | bit(RigJointId::ThighL);
      const uint32_t j_leg_r = bit(RigJointId::LowerLegR) | bit(RigJointId::FootR) | bit(RigJointId::ThighR);
      const auto feet_open = extract_all_open_edges(*feet);
      const auto fl = extract_open_loop_from_edges(*feet, feet_open, +1, -0.05f, 0.30f * h_scale, 0u);
      const auto fr = extract_open_loop_from_edges(*feet, feet_open, -1, -0.05f, 0.30f * h_scale, 0u);
      if (!fl.verts.empty()) {
        const V3 fc = centroid_of(fl.verts);
        const auto ll = extract_open_loop_from_edges(*limbs, limbs_open_edges, +1, fc.y - 0.10f * h_scale, fc.y + 0.10f * h_scale, j_leg_l, &fc);
        if (!ll.verts.empty()) {
          const float g_l2f = rim_to_surface_max_gap_mm(ll.verts, *feet, +1, fc.y - 0.045f * h_scale, fc.y + 0.045f * h_scale);
          const float g_f2l = rim_to_surface_max_gap_mm(fl.verts, *limbs, +1, fc.y - 0.045f * h_scale, fc.y + 0.045f * h_scale);
          rep.ankle_l_max_gap_mm = g_l2f;
          if (g_l2f > lim_seam || g_f2l > lim_skirt) {
            push_issue(rep, RealismIssueKind::AnatomicalSeamGap, RealismSeverity::Error, "AnkleSeam_L",
                       "Bidirectional open-cuff gap/overhang at Left ankle (Skin_Feet <-> Skin_IntegumentLimbs)",
                       (g_l2f > lim_seam) ? g_l2f : g_f2l, (g_l2f > lim_seam) ? lim_seam : lim_skirt, "mm", fc);
          }
        }
      }
      if (!fr.verts.empty()) {
        const V3 fc = centroid_of(fr.verts);
        const auto lr = extract_open_loop_from_edges(*limbs, limbs_open_edges, -1, fc.y - 0.10f * h_scale, fc.y + 0.10f * h_scale, j_leg_r, &fc);
        if (!lr.verts.empty()) {
          const float g_l2f = rim_to_surface_max_gap_mm(lr.verts, *feet, -1, fc.y - 0.045f * h_scale, fc.y + 0.045f * h_scale);
          const float g_f2l = rim_to_surface_max_gap_mm(fr.verts, *limbs, -1, fc.y - 0.045f * h_scale, fc.y + 0.045f * h_scale);
          rep.ankle_r_max_gap_mm = g_l2f;
          if (g_l2f > lim_seam || g_f2l > lim_skirt) {
            push_issue(rep, RealismIssueKind::AnatomicalSeamGap, RealismSeverity::Error, "AnkleSeam_R",
                       "Bidirectional open-cuff gap/overhang at Right ankle (Skin_Feet <-> Skin_IntegumentLimbs)",
                       (g_l2f > lim_seam) ? g_l2f : g_f2l, (g_l2f > lim_seam) ? lim_seam : lim_skirt, "mm", fc);
          }
        }
      }
    }
  }

  // ============================================================================================
  // PART C: Full-Body Limb Bilateral Symmetry & Torso/Limb Surface Spike Audit (T-Pose / A-Pose)
  // ============================================================================================
  if (opt.check_body_limbs && !opt.allow_asymmetric_expression && limbs != nullptr && !limbs->positions.empty()) {
    const size_t lnv = limbs->positions.size() / 3u;
    const size_t lnt = limbs->indices.size() / 3u;
    // 7A. Resting L/R Leg Cross-Section Bilateral Width Symmetry at Thigh, Knee & Calf (`y = 0.65, 0.48, 0.30 * h_scale`)
    constexpr float kLegSlices[3] = {0.65f, 0.48f, 0.30f};
    struct SliceAcc {
      std::array<float, 3> lmn{1e9f, 1e9f, 1e9f}, lmx{-1e9f, -1e9f, -1e9f};
      std::array<float, 3> rmn{1e9f, 1e9f, 1e9f}, rmx{-1e9f, -1e9f, -1e9f};
      std::array<size_t, 3> lcnt{}, rcnt{};
    };
    const float band = 0.018f * h_scale;
    const SliceAcc sa = parallel_reduce_blocks(
        lnv, 2048u, SliceAcc{},
        [&](size_t beg, size_t end, SliceAcc& a) {
          for (size_t i = beg; i < end; ++i) {
            const float px = limbs->positions[i * 3u], py = limbs->positions[i * 3u + 1u];
            for (size_t s = 0u; s < 3u; ++s) {
              if (std::fabs(py - kLegSlices[s] * h_scale) > band) continue;
              if (px > 0.005f * h_scale) { a.lmn[s] = std::min(a.lmn[s], px); a.lmx[s] = std::max(a.lmx[s], px); ++a.lcnt[s]; }
              else if (px < -0.005f * h_scale) { a.rmn[s] = std::min(a.rmn[s], -px); a.rmx[s] = std::max(a.rmx[s], -px); ++a.rcnt[s]; }
            }
          }
        },
        [](SliceAcc& a, const SliceAcc& b) {
          for (size_t s = 0u; s < 3u; ++s) {
            a.lmn[s] = std::min(a.lmn[s], b.lmn[s]); a.lmx[s] = std::max(a.lmx[s], b.lmx[s]); a.lcnt[s] += b.lcnt[s];
            a.rmn[s] = std::min(a.rmn[s], b.rmn[s]); a.rmx[s] = std::max(a.rmx[s], b.rmx[s]); a.rcnt[s] += b.rcnt[s];
          }
        });
    V3 worst_la_p{};
    for (size_t s = 0u; s < 3u; ++s) {
      if (sa.lcnt[s] >= 8u && sa.rcnt[s] >= 8u) {
        const float asym_mm = std::fabs((sa.lmx[s] - sa.lmn[s]) - (sa.rmx[s] - sa.rmn[s])) * 1000.0f;
        if (asym_mm > rep.body_limb_asym_mm) {
          rep.body_limb_asym_mm = asym_mm;
          worst_la_p = {0.5f * (sa.lmn[s] + sa.lmx[s]), kLegSlices[s] * h_scale, 0.0f};
        }
      }
    }
    const float lim_la = 11.5f * h_scale;
    if (rep.body_limb_asym_mm > lim_la) {
      push_issue(rep, RealismIssueKind::BodyLimbSurfaceDefect, RealismSeverity::Error, "LimbBilateralSymmetry",
                 "Excessive L/R bilateral leg cross-section asymmetry detected on Skin_IntegumentLimbs",
                 rep.body_limb_asym_mm, lim_la, "mm", worst_la_p);
    }

    // 7B. Interior 1-Ring Laplacian Spike Detector across Skin_IntegumentLimbs & Skin_IntegumentTorso
    V3 worst_sp_p{};
    auto scan_body_spikes = [&](const ProceduralBoneMesh* m) {
      if (!m || m->positions.empty() || m->indices.size() < 9u) return;
      const size_t mnv = m->positions.size() / 3u, mnt = m->indices.size() / 3u;
      constexpr uint64_t kBad = ~uint64_t{0};
      std::vector<uint64_t> eds(mnt * 3u, kBad);
      bs::parallel_for_range(0u, mnt, [&](size_t beg, size_t end) {
        for (size_t t = beg; t < end; ++t) {
          const uint32_t a = m->indices[t * 3u], b = m->indices[t * 3u + 1u], c = m->indices[t * 3u + 2u];
          if (a >= mnv || b >= mnv || c >= mnv) continue;
          eds[t * 3u] = edge_key(a, b); eds[t * 3u + 1u] = edge_key(b, c); eds[t * 3u + 2u] = edge_key(c, a);
        }
      }, 2048u);
      std::sort(eds.begin(), eds.end());
      std::vector<uint8_t> bnd(mnv, 0u);
      std::vector<uint32_t> off(mnv + 1u, 0u);
      std::vector<uint64_t> ueds;
      ueds.reserve(mnt * 3u / 2u);
      for (size_t e = 0u; e < eds.size() && eds[e] != kBad;) {
        size_t e2 = e + 1u;
        while (e2 < eds.size() && eds[e2] == eds[e]) ++e2;
        const uint32_t u = static_cast<uint32_t>(eds[e] >> 32u), v = static_cast<uint32_t>(eds[e] & 0xFFFFFFFFu);
        ueds.push_back(eds[e]);
        ++off[u + 1u]; ++off[v + 1u];
        if (e2 - e == 1u) { bnd[u] = 1u; bnd[v] = 1u; }
        e = e2;
      }
      for (size_t i = 0u; i < mnv; ++i) off[i + 1u] += off[i];
      std::vector<uint32_t> nbr(off[mnv]), cur(off.begin(), off.begin() + static_cast<ptrdiff_t>(mnv));
      for (uint64_t ek : ueds) {
        const uint32_t u = static_cast<uint32_t>(ek >> 32u), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
        nbr[cur[u]++] = v; nbr[cur[v]++] = u;
      }
      const MaxHit sp_hit = parallel_reduce_blocks(
          mnv, 1024u, MaxHit{},
          [&](size_t beg, size_t end, MaxHit& acc) {
            for (size_t i = beg; i < end; ++i) {
              const uint32_t b0 = off[i], b1 = off[i + 1u], deg = b1 - b0;
              if (bnd[i] || deg < 4u) continue;
              const V3 pi{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
              const bool in_crotch = (pi.y > 0.72f * h_scale && pi.y < 0.86f * h_scale && std::fabs(pi.x) < 0.08f * h_scale);
              const bool in_axilla = (pi.y > 1.24f * h_scale && pi.y < 1.40f * h_scale &&
                                      std::fabs(pi.x) > 0.09f * h_scale && std::fabs(pi.x) < 0.18f * h_scale);
              if (pi.y < 0.16f * h_scale || in_crotch || in_axilla) continue;
              V3 avg{};
              for (uint32_t k = b0; k < b1; ++k) {
                const uint32_t nb = nbr[k];
                avg = avg + V3{m->positions[nb * 3u], m->positions[nb * 3u + 1u], m->positions[nb * 3u + 2u]};
              }
              avg = avg * (1.0f / static_cast<float>(deg));
              acc.update(len3(pi - avg) * 1000.0f, pi);
            }
          },
          merge_max_hit);
      if (sp_hit.val > rep.body_max_spike_mm) { rep.body_max_spike_mm = sp_hit.val; worst_sp_p = sp_hit.pos; }
    };
    if (lnt > 30u) scan_body_spikes(limbs);
    scan_body_spikes(torso);
    const float lim_sp = 10.5f * h_scale;
    if (rep.body_max_spike_mm > lim_sp) {
      push_issue(rep, RealismIssueKind::BodyLimbSurfaceDefect, RealismSeverity::Error, "BodySurfaceSpike",
                 "Unphysical localized skin spike detected on torso/limb integument surface",
                 rep.body_max_spike_mm, lim_sp, "mm", worst_sp_p);
    }
  }

  if (opt.emit_console_report) {
    std::printf(
        "[REALISM AUDIT %s] %s score=%.1f/100 err=%zu warn=%zu | "
        "cheek(dip=%.2fmm d2=%.2fmm vdip=%.2fmm vd2=%.2fmm dih=%.1fdeg tort=%.2f) nose(dip=%.2fmm d2=%.2fmm) "
        "temple(d2=%.2fmm dih=%.1fdeg) jaw(dip=%.2fmm dih=%.1fdeg) | AP=%.1fmm W=%.1fmm CI=%.1f crn=%.1fmm | "
        "body(asym=%.2fmm spk=%.2fmm) seams(neck=%.2f wrL=%.2f wrR=%.2f anL=%.2f anR=%.2f mm)\n",
        opt.context_label.c_str(), rep.valid_realism ? "PASS" : "FAIL",
        rep.realism_score_0_100, rep.error_count, rep.warning_count,
        rep.cheek_local_dip_mm, rep.cheek_wave_d2_mm, rep.cheek_vert_dip_mm, rep.cheek_vert_d2_mm,
        rep.cheek_max_dihedral_deg, rep.cheek_max_tortuosity, rep.nasal_dorsum_dip_mm, rep.nasal_dorsum_d2_mm,
        rep.temple_wave_d2_mm, rep.forehead_temple_max_dihedral_deg,
        rep.jaw_shelf_dip_mm, rep.jaw_chin_max_dihedral_deg,
        rep.cranial_ap_depth_mm, rep.cranial_width_mm, rep.cephalic_index, rep.crown_above_eye_mm,
        rep.body_limb_asym_mm, rep.body_max_spike_mm,
        rep.neck_seam_max_gap_mm, rep.wrist_l_max_gap_mm, rep.wrist_r_max_gap_mm,
        rep.ankle_l_max_gap_mm, rep.ankle_r_max_gap_mm);
    for (const auto& iss : rep.issues) {
      std::fprintf(
          stderr, "  [%s %s] %s: %s (measured=%.2f %s, limit=%.2f %s @ [%.3f, %.3f, %.3f])\n",
          (iss.severity == RealismSeverity::Error) ? "REALISM ERROR" : "REALISM WARN",
          iss.zone_name.c_str(), opt.context_label.c_str(), iss.message.c_str(),
          iss.measured_value, iss.units.c_str(), iss.limit_value, iss.units.c_str(),
          iss.worst_pos_m[0], iss.worst_pos_m[1], iss.worst_pos_m[2]);
    }
  }

  return rep;
}

size_t apply_smooth_zone_realism_guard(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    int max_passes) {
  ProceduralBoneMesh* face = nullptr;
  const ProceduralBoneMesh* eyes = nullptr;
  for (auto& p : skel.parts) {
    if (p.name == "Skin_HeadFace" && !p.positions.empty()) face = &p;
    else if (p.name == "Eyes_GullstrandGlobes" && !p.positions.empty()) eyes = &p;
  }
  if (!face || max_passes <= 0) return 0u;

  const float h_scale = static_cast<float>(std::clamp(genome.height_m / 1.74, 0.78, 1.30));
  const float ger_age = smoothstep01(62.0f, 90.0f, static_cast<float>(genome.age_years));
  const HeadFrame hf = extract_head_frame(*face, eyes, h_scale);
  const size_t nv = face->positions.size() / 3u;
  const size_t nt = face->indices.size() / 3u;
  if (nv < 100u || nt < 100u) return 0u;

  std::vector<V3> pts(nv);
  for (size_t i = 0u; i < nv; ++i) pts[i] = {face->positions[i * 3u], face->positions[i * 3u + 1u], face->positions[i * 3u + 2u]};

  // Build adjacency via parallel edge sort (no unordered_map) & strictly smooth exterior zone mask
  constexpr uint64_t kBadE = ~uint64_t{0};
  std::vector<uint64_t> guard_eds(nt * 3u, kBadE);
  bs::parallel_for_range(0u, nt, [&](size_t beg, size_t end) {
    for (size_t ti = beg; ti < end; ++ti) {
      const uint32_t i0 = face->indices[ti * 3u], i1 = face->indices[ti * 3u + 1u], i2 = face->indices[ti * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      guard_eds[ti * 3u] = edge_key(i0, i1); guard_eds[ti * 3u + 1u] = edge_key(i1, i2); guard_eds[ti * 3u + 2u] = edge_key(i2, i0);
    }
  }, 2048u);
  std::sort(guard_eds.begin(), guard_eds.end());
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t e = 0u; e < guard_eds.size() && guard_eds[e] != kBadE;) {
    const uint64_t ek = guard_eds[e];
    const uint32_t u = static_cast<uint32_t>(ek >> 32u), v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
    adj[u].push_back(v); adj[v].push_back(u);
    while (e < guard_eds.size() && guard_eds[e] == ek) ++e;
  }

  std::vector<uint8_t> is_smooth(nv, 0u);
  bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
    for (size_t i = beg; i < end; ++i) {
      const V3& p = pts[i];
      const float ax = std::fabs(p.x), dy = hf.eye_y - p.y, dz_c = p.z - hf.head_c.z;
      const float th_deg = std::atan2(ax, dz_c) * kRad2Deg;
      if (p.y < hf.y_min + 0.018f * h_scale || len3(p - hf.head_c) < 0.068f * h_scale) continue;
      if (th_deg > 72.0f && th_deg < 126.0f && dy > -0.024f * h_scale && dy < 0.068f * h_scale) continue;
      if ((ax >= 0.028f * h_scale && ax <= 0.062f * h_scale && dy >= 0.020f * h_scale && dy <= 0.064f * h_scale && th_deg <= 70.0f) ||
          (dy >= -0.084f * h_scale && dy <= -0.024f * h_scale && th_deg <= 82.0f) ||
          (dy >= 0.086f * h_scale && dy <= 0.114f * h_scale && ax <= 0.050f * h_scale && th_deg <= 66.0f)) is_smooth[i] = 1u;
    }
  }, 512u);

  const float spike_thr_m = (0.00145f + 0.00075f * ger_age) * h_scale;
  std::vector<uint8_t> flagged(nv, 0u);
  size_t flagged_cnt = parallel_reduce_blocks(nv, 1024u, size_t{0u}, [&](size_t beg, size_t end, size_t& cnt) {
    for (size_t i = beg; i < end; ++i) {
      if (!is_smooth[i] || adj[i].size() < 3u) continue;
      V3 avg{};
      for (uint32_t nb : adj[i]) avg = avg + pts[nb];
      if (len3(pts[i] - avg * (1.0f / static_cast<float>(adj[i].size()))) > spike_thr_m) { flagged[i] = 1u; ++cnt; }
    }
  }, [](size_t& a, size_t b) { a += b; });
  if (flagged_cnt == 0u) return 0u;
  {
    std::vector<uint8_t> nxt = flagged;
    flagged_cnt += parallel_reduce_blocks(nv, 1024u, size_t{0u}, [&](size_t beg, size_t end, size_t& cnt) {
      for (size_t i = beg; i < end; ++i) {
        if (!is_smooth[i] || flagged[i]) continue;
        for (uint32_t nb : adj[i]) { if (flagged[nb]) { nxt[i] = 1u; ++cnt; break; } }
      }
    }, [](size_t& a, size_t b) { a += b; });
    flagged.swap(nxt);
  }
  const int passes = std::clamp(max_passes, 1, 8);
  for (int cyc = 0; cyc < passes; ++cyc) {
    for (float lam : {0.38f, -0.34f}) {
      std::vector<V3> nxt = pts;
      bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
          if (!flagged[i] || adj[i].empty()) continue;
          V3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + pts[nb];
          nxt[i] = pts[i] + (avg * (1.0f / static_cast<float>(adj[i].size())) - pts[i]) * lam;
        }
      }, 512u);
      pts.swap(nxt);
    }
  }
  for (size_t i = 0u; i < nv; ++i) {
    if (!flagged[i]) continue;
    face->positions[i * 3u] = pts[i].x; face->positions[i * 3u + 1u] = pts[i].y; face->positions[i * 3u + 2u] = pts[i].z;
  }
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  for (size_t ti = 0u; ti < nt; ++ti) {
    const uint32_t i0 = face->indices[ti * 3u], i1 = face->indices[ti * 3u + 1u], i2 = face->indices[ti * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 fn = cross3(pts[i1] - pts[i0], pts[i2] - pts[i0]);
    nrm[i0] = nrm[i0] + fn; nrm[i1] = nrm[i1] + fn; nrm[i2] = nrm[i2] + fn;
  }
  if (face->normals.size() == nv * 3u) {
    bs::parallel_for_range(0u, nv, [&](size_t beg, size_t end) {
      for (size_t i = beg; i < end; ++i) {
        const V3 nu = norm3(nrm[i]);
        face->normals[i * 3u] = nu.x; face->normals[i * 3u + 1u] = nu.y; face->normals[i * 3u + 2u] = nu.z;
      }
    }, 512u);
  }
  return flagged_cnt;
}

}  // namespace bs::anatomy
