// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton_fracture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace {

struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};
struct Vec2f {
  float x = 0.0f, y = 0.0f;
};

inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(Vec3f a, Vec3f b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3f a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3f norm3(Vec3f a, Vec3f fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-8f) ? (a * (1.0f / l)) : fb;
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

// Deterministic multi-octave organic cortical cleavage roughness (Haversian osteon fracture grain)
inline float cleavage_roughness(Vec3f p, uint32_t pair_hash, float amp_m) noexcept {
  if (amp_m <= 1e-6f) return 0.0f;
  const float ph1 = static_cast<float>(hash_u32(pair_hash ^ 0x13579bdfu) & 0xFFFFu) * (6.283185f / 65536.0f);
  const float ph2 = static_cast<float>(hash_u32(pair_hash ^ 0x2468ace1u) & 0xFFFFu) * (6.283185f / 65536.0f);
  const float ph3 = static_cast<float>(hash_u32(pair_hash ^ 0x9e3779b9u) & 0xFFFFu) * (6.283185f / 65536.0f);
  const float w1 = std::sin(p.x * 165.0f + p.y * 130.0f - p.z * 145.0f + ph1) *
                   std::cos(p.z * 155.0f - p.x * 115.0f + p.y * 95.0f + ph2);
  const float w2 = std::sin(p.x * 380.0f - p.y * 340.0f + p.z * 310.0f + ph2);
  const float w3 = std::cos(p.x * 740.0f + p.y * 680.0f - p.z * 620.0f + ph3);
  return amp_m * (0.58f * w1 + 0.28f * w2 + 0.14f * w3);
}

struct BBox3 {
  Vec3f mn{1e9f, 1e9f, 1e9f};
  Vec3f mx{-1e9f, -1e9f, -1e9f};
  Vec3f ctr{0.0f, 0.0f, 0.0f};
  Vec3f span{0.01f, 0.01f, 0.01f};
};

BBox3 compute_mesh_bbox(const std::vector<float>& pos) {
  BBox3 bb;
  for (size_t i = 0; i + 2 < pos.size(); i += 3u) {
    bb.mn.x = std::min(bb.mn.x, pos[i + 0u]); bb.mx.x = std::max(bb.mx.x, pos[i + 0u]);
    bb.mn.y = std::min(bb.mn.y, pos[i + 1u]); bb.mx.y = std::max(bb.mx.y, pos[i + 1u]);
    bb.mn.z = std::min(bb.mn.z, pos[i + 2u]); bb.mx.z = std::max(bb.mx.z, pos[i + 2u]);
  }
  bb.ctr = (bb.mn + bb.mx) * 0.5f;
  bb.span = {std::max(1e-4f, bb.mx.x - bb.mn.x),
             std::max(1e-4f, bb.mx.y - bb.mn.y),
             std::max(1e-4f, bb.mx.z - bb.mn.z)};
  return bb;
}

/// Watertight solid fragment carrying exterior cortical triangles & interior fracture-cap tags.
/// Tag per triangle: 0 = original cortical surface, 1 = cortical fracture collar, 2 = spongy cancellous/marrow core.
struct SolidFragment {
  std::vector<float> pos;
  std::vector<uint8_t> ao;
  std::vector<uint8_t> jid;
  std::vector<uint32_t> idx;
  std::vector<uint8_t> tri_tag;
};

SolidFragment from_bone_mesh(const ProceduralBoneMesh& b, uint8_t fallback_jid) {
  SolidFragment f;
  const size_t nv = b.positions.size() / 3u;
  f.pos = b.positions;
  f.ao.resize(nv, 224u);
  if (b.vertex_ao.size() == nv) f.ao = b.vertex_ao;
  f.jid.resize(nv, fallback_jid);
  if (b.vertex_joint_id.size() == nv) f.jid = b.vertex_joint_id;
  f.idx = b.indices;
  f.tri_tag.assign(f.idx.size() / 3u, 0u);
  return f;
}

// Signed mesh volume (m^3) & volume-weighted centroid via divergence theorem on closed mesh
void compute_solid_volume_and_centroid(
    const SolidFragment& f, float& out_vol_cm3, Vec3f& out_ctr, float& out_cap_area_mm2) {
  const size_t nv = f.pos.size() / 3u;
  double vol6 = 0.0;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  double cap_area = 0.0;
  double vsum_x = 0.0, vsum_y = 0.0, vsum_z = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    vsum_x += f.pos[i * 3u + 0u];
    vsum_y += f.pos[i * 3u + 1u];
    vsum_z += f.pos[i * 3u + 2u];
  }
  const size_t nt = f.idx.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = f.idx[t * 3u + 0u], i1 = f.idx[t * 3u + 1u], i2 = f.idx[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f p0{f.pos[i0 * 3u], f.pos[i0 * 3u + 1u], f.pos[i0 * 3u + 2u]};
    const Vec3f p1{f.pos[i1 * 3u], f.pos[i1 * 3u + 1u], f.pos[i1 * 3u + 2u]};
    const Vec3f p2{f.pos[i2 * 3u], f.pos[i2 * 3u + 1u], f.pos[i2 * 3u + 2u]};
    const double dv = static_cast<double>(dot3(p0, cross3(p1, p2)));
    vol6 += dv;
    cx += dv * static_cast<double>(p0.x + p1.x + p2.x) * 0.25;
    cy += dv * static_cast<double>(p0.y + p1.y + p2.y) * 0.25;
    cz += dv * static_cast<double>(p0.z + p1.z + p2.z) * 0.25;
    if (t < f.tri_tag.size() && f.tri_tag[t] != 0u) {
      cap_area += 0.5 * static_cast<double>(len3(cross3(p1 - p0, p2 - p0)));
    }
  }
  const double vol_m3 = std::fabs(vol6) / 6.0;
  out_vol_cm3 = static_cast<float>(vol_m3 * 1e6);
  out_cap_area_mm2 = static_cast<float>(cap_area * 1e6);
  if (std::fabs(vol6) > 1e-12) {
    out_ctr = {static_cast<float>(cx / vol6), static_cast<float>(cy / vol6), static_cast<float>(cz / vol6)};
  } else if (nv > 0u) {
    out_ctr = {static_cast<float>(vsum_x / nv), static_cast<float>(vsum_y / nv), static_cast<float>(vsum_z / nv)};
  } else {
    out_ctr = {0.0f, 0.0f, 0.0f};
  }
}

inline float cross2d(Vec2f a, Vec2f b, Vec2f c) noexcept {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

inline bool pt_in_tri_2d(Vec2f p, Vec2f a, Vec2f b, Vec2f c) noexcept {
  const float c1 = cross2d(a, b, p);
  const float c2 = cross2d(b, c, p);
  const float c3 = cross2d(c, a, p);
  return (c1 >= -1e-9f && c2 >= -1e-9f && c3 >= -1e-9f);
}

inline float point_seg_dist2_2d(Vec2f p, Vec2f a, Vec2f b) noexcept {
  const float vx = b.x - a.x, vy = b.y - a.y;
  const float wx = p.x - a.x, wy = p.y - a.y;
  const float l2 = vx * vx + vy * vy;
  const float t = (l2 > 1e-12f) ? std::clamp((wx * vx + wy * vy) / l2, 0.0f, 1.0f) : 0.0f;
  const float dx = p.x - (a.x + t * vx), dy = p.y - (a.y + t * vy);
  return dx * dx + dy * dy;
}

/// Robust 2D Ear-Clipping triangulation for arbitrary (possibly concave) closed fracture loops.
/// Guarantees complete triangulation with outward CCW winding and zero un-capped holes.
std::vector<std::array<uint32_t, 3>> ear_clip_polygon_2d(const std::vector<Vec2f>& poly) {
  std::vector<std::array<uint32_t, 3>> tris;
  const size_t n = poly.size();
  if (n < 3u) return tris;
  tris.reserve(n - 2u);

  std::vector<uint32_t> rem(n);
  for (size_t i = 0; i < n; ++i) rem[i] = static_cast<uint32_t>(i);

  // Ensure strictly CCW signed area
  double area2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const Vec2f& a = poly[i];
    const Vec2f& b = poly[(i + 1u) % n];
    area2 += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  const bool flipped = (area2 < 0.0);
  if (flipped) std::reverse(rem.begin(), rem.end());

  size_t guard = 0u;
  const size_t max_guard = n * n + 16u;
  while (rem.size() > 3u && guard++ < max_guard) {
    const size_t m = rem.size();
    bool clipped = false;
    for (size_t i = 0; i < m; ++i) {
      const uint32_t ia = rem[(i + m - 1u) % m];
      const uint32_t ib = rem[i];
      const uint32_t ic = rem[(i + 1u) % m];
      const Vec2f& a = poly[ia];
      const Vec2f& b = poly[ib];
      const Vec2f& c = poly[ic];
      if (cross2d(a, b, c) <= 1e-11f) continue;
      bool contains = false;
      for (size_t j = 0; j < m; ++j) {
        const uint32_t ip = rem[j];
        if (ip == ia || ip == ib || ip == ic) continue;
        if (pt_in_tri_2d(poly[ip], a, b, c)) {
          contains = true;
          break;
        }
      }
      if (!contains) {
        tris.push_back(flipped ? std::array<uint32_t, 3>{ic, ib, ia}
                               : std::array<uint32_t, 3>{ia, ib, ic});
        rem.erase(rem.begin() + static_cast<std::ptrdiff_t>(i));
        clipped = true;
        break;
      }
    }
    if (!clipped) {
      // Degenerate/self-touching jagged micro-ear fallback: pick sharpest convex/least-bad ear
      size_t best_i = 0u;
      float best_c = -1e30f;
      for (size_t i = 0; i < m; ++i) {
        const float c = cross2d(poly[rem[(i + m - 1u) % m]], poly[rem[i]], poly[rem[(i + 1u) % m]]);
        if (c > best_c) { best_c = c; best_i = i; }
      }
      const uint32_t ia = rem[(best_i + m - 1u) % m];
      const uint32_t ib = rem[best_i];
      const uint32_t ic = rem[(best_i + 1u) % m];
      tris.push_back(flipped ? std::array<uint32_t, 3>{ic, ib, ia}
                             : std::array<uint32_t, 3>{ia, ib, ic});
      rem.erase(rem.begin() + static_cast<std::ptrdiff_t>(best_i));
    }
  }
  if (rem.size() == 3u) {
    tris.push_back(flipped ? std::array<uint32_t, 3>{rem[2], rem[1], rem[0]}
                           : std::array<uint32_t, 3>{rem[0], rem[1], rem[2]});
  }
  return tris;
}

/// Clips a watertight `SolidFragment` keeping the half-space `field(p) <= 0` (`keep_neg == true`)
/// or `field(p) >= 0` (`keep_neg == false`), sealing all cut loops with ear-clipped dual-zone
/// cortical-collar + cancellous-interior fracture faces that lie strictly on `field(p) == 0`!
SolidFragment clip_solid_by_field(
    const SolidFragment& in,
    const std::function<float(Vec3f)>& field,
    Vec3f approx_grad_dir,
    bool keep_neg,
    float cortical_wall_mm,
    bool bridge_thin_shell_loops = false) {
  SolidFragment out;
  const size_t nv = in.pos.size() / 3u;
  if (nv == 0u || in.idx.empty()) return out;

  const float sign = keep_neg ? 1.0f : -1.0f;
  // Evaluate signed field (`s < 0` = inside kept side, `s > 0` = clipped away)
  std::vector<float> fval(nv);
  bool any_in = false, any_out = false;
  for (size_t i = 0; i < nv; ++i) {
    float v = sign * field({in.pos[i * 3u], in.pos[i * 3u + 1u], in.pos[i * 3u + 2u]});
    if (std::fabs(v) < 1e-6f) v = -1e-6f;  // Break exact-zero ties consistently into kept half
    fval[i] = v;
    if (v < 0.0f) any_in = true;
    else any_out = true;
  }
  if (!any_in) return out;
  if (!any_out) return in;

  out.pos.reserve(in.pos.size());
  out.ao.reserve(in.ao.size());
  out.jid.reserve(in.jid.size());
  out.idx.reserve(in.idx.size());
  out.tri_tag.reserve(in.tri_tag.size());

  std::vector<int32_t> vmap(nv, -1);
  auto copy_vert = [&](uint32_t vi) -> uint32_t {
    if (vmap[vi] >= 0) return static_cast<uint32_t>(vmap[vi]);
    const uint32_t nid = static_cast<uint32_t>(out.pos.size() / 3u);
    vmap[vi] = static_cast<int32_t>(nid);
    out.pos.push_back(in.pos[vi * 3u + 0u]);
    out.pos.push_back(in.pos[vi * 3u + 1u]);
    out.pos.push_back(in.pos[vi * 3u + 2u]);
    out.ao.push_back(in.ao[vi]);
    out.jid.push_back(in.jid[vi]);
    return nid;
  };

  // Canonical undirected edge -> interpolated crossing vertex ID on `field == 0`
  std::unordered_map<uint64_t, uint32_t> edge_cross;
  edge_cross.reserve(nv / 4u + 64u);
  auto get_crossing = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint32_t lo = std::min(a, b), hi = std::max(a, b);
    const uint64_t key = (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
    auto it = edge_cross.find(key);
    if (it != edge_cross.end()) return it->second;
    const float fa = fval[a], fb = fval[b];
    const float t = std::clamp(fa / (fa - fb), 0.001f, 0.999f);
    const uint32_t nid = static_cast<uint32_t>(out.pos.size() / 3u);
    out.pos.push_back(in.pos[a * 3u + 0u] + t * (in.pos[b * 3u + 0u] - in.pos[a * 3u + 0u]));
    out.pos.push_back(in.pos[a * 3u + 1u] + t * (in.pos[b * 3u + 1u] - in.pos[a * 3u + 1u]));
    out.pos.push_back(in.pos[a * 3u + 2u] + t * (in.pos[b * 3u + 2u] - in.pos[a * 3u + 2u]));
    // Subtle fracture-edge AO darkening right along broken cortical lip
    const float ao_m = (1.0f - t) * static_cast<float>(in.ao[a]) + t * static_cast<float>(in.ao[b]);
    out.ao.push_back(static_cast<uint8_t>(std::max(135, static_cast<int>(ao_m) - 24)));
    out.jid.push_back(in.jid[a]);
    edge_cross.emplace(key, nid);
    return nid;
  };

  // Collect directed cut boundary edges in CAP orientation (opposite of kept triangle edge!)
  std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
  cut_edges.reserve(512u);

  const size_t nt = in.idx.size() / 3u;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = in.idx[t * 3u + 0u];
    const uint32_t i1 = in.idx[t * 3u + 1u];
    const uint32_t i2 = in.idx[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const uint8_t tag = (t < in.tri_tag.size()) ? in.tri_tag[t] : 0u;
    const bool in0 = (fval[i0] < 0.0f);
    const bool in1 = (fval[i1] < 0.0f);
    const bool in2 = (fval[i2] < 0.0f);
    const int cnt = static_cast<int>(in0) + static_cast<int>(in1) + static_cast<int>(in2);
    if (cnt == 0) continue;
    if (cnt == 3) {
      out.idx.push_back(copy_vert(i0));
      out.idx.push_back(copy_vert(i1));
      out.idx.push_back(copy_vert(i2));
      out.tri_tag.push_back(tag);
      continue;
    }
    // Rotate indices so unique vertex is first
    uint32_t a = i0, b = i1, c = i2;
    if (cnt == 1) {
      if (in1) { a = i1; b = i2; c = i0; }
      else if (in2) { a = i2; b = i0; c = i1; }
      const uint32_t na = copy_vert(a);
      const uint32_t pab = get_crossing(a, b);
      const uint32_t pac = get_crossing(a, c);
      out.idx.push_back(na); out.idx.push_back(pab); out.idx.push_back(pac);
      out.tri_tag.push_back(tag);
      // Kept edge is pab -> pac, so outward cap boundary edge is pac -> pab
      if (pac != pab) cut_edges.emplace_back(pac, pab);
    } else {
      // cnt == 2: rotate so the lone OUT vertex is `a`
      if (!in1) { a = i1; b = i2; c = i0; }
      else if (!in2) { a = i2; b = i0; c = i1; }
      const uint32_t nb = copy_vert(b);
      const uint32_t nc = copy_vert(c);
      const uint32_t pab = get_crossing(a, b);
      const uint32_t pac = get_crossing(a, c);
      out.idx.push_back(nb); out.idx.push_back(nc); out.idx.push_back(pac);
      out.tri_tag.push_back(tag);
      out.idx.push_back(nb); out.idx.push_back(pac); out.idx.push_back(pab);
      out.tri_tag.push_back(tag);
      // Kept edge is pac -> pab, so outward cap boundary edge is pab -> pac
      if (pab != pac) cut_edges.emplace_back(pab, pac);
    }
  }

  // Chain directed cut edges into closed loops & seal each loop with dual-zone cortical + cancellous cap!
  if (cut_edges.size() >= 3u) {
    std::unordered_map<uint32_t, std::vector<size_t>> adj_out;
    adj_out.reserve(cut_edges.size() * 2u);
    for (size_t ei = 0; ei < cut_edges.size(); ++ei) {
      adj_out[cut_edges[ei].first].push_back(ei);
    }
    std::vector<uint8_t> used(cut_edges.size(), 0u);
    const Vec3f cap_n = norm3(approx_grad_dir * sign, {0.0f, 1.0f, 0.0f});
    const Vec3f ref_up = (std::fabs(cap_n.y) < 0.90f) ? Vec3f{0.0f, 1.0f, 0.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    const Vec3f u_ax = norm3(cross3(ref_up, cap_n));
    const Vec3f v_ax = norm3(cross3(cap_n, u_ax));
    const uint8_t cap_jid = out.jid.empty() ? 0u : out.jid[0];
    const float wall_m = std::max(0.0008f, cortical_wall_mm * 0.001f);

    // Snap any newly inserted cap interior vertex cleanly onto the exact jagged cleavage surface `field == 0`
    auto snap_to_cleavage = [&](Vec3f p) -> Vec3f {
      const float eps = 0.00025f;
      for (int it = 0; it < 2; ++it) {
        const float f0 = sign * field(p);
        if (std::fabs(f0) < 1e-5f) break;
        const float fp = sign * field(p + cap_n * eps);
        const float df = (fp - f0) / eps;
        if (std::fabs(df) > 0.25f) {
          const float step = std::clamp(-f0 / df, -0.0045f, 0.0045f);
          p = p + cap_n * step;
        }
      }
      return p;
    };

    struct CleanCutLoop {
      std::vector<uint32_t> verts;
      std::vector<Vec2f> poly2d;
      Vec3f ctr{};
      double signed_area2 = 0.0;
    };
    std::vector<CleanCutLoop> loops;

    for (size_t start_e = 0; start_e < cut_edges.size(); ++start_e) {
      if (used[start_e]) continue;
      std::vector<uint32_t> loop;
      loop.reserve(64u);
      size_t cur_e = start_e;
      const uint32_t start_v = cut_edges[start_e].first;
      while (!used[cur_e]) {
        used[cur_e] = 1u;
        loop.push_back(cut_edges[cur_e].first);
        const uint32_t nxt_v = cut_edges[cur_e].second;
        if (nxt_v == start_v) break;
        auto it = adj_out.find(nxt_v);
        if (it == adj_out.end()) break;
        size_t pick = std::numeric_limits<size_t>::max();
        for (size_t cand : it->second) {
          if (!used[cand]) { pick = cand; break; }
        }
        if (pick == std::numeric_limits<size_t>::max()) break;
        cur_e = pick;
      }
      if (loop.size() < 3u) continue;

      // Remove micro-duplicate vertices (< 0.05 mm) to keep ear-clipping rock solid
      std::vector<uint32_t> clean_loop;
      clean_loop.reserve(loop.size());
      for (uint32_t vi : loop) {
        if (!clean_loop.empty()) {
          const uint32_t pv = clean_loop.back();
          const Vec3f d{out.pos[vi * 3u] - out.pos[pv * 3u],
                        out.pos[vi * 3u + 1u] - out.pos[pv * 3u + 1u],
                        out.pos[vi * 3u + 2u] - out.pos[pv * 3u + 2u]};
          if (dot3(d, d) < 2.5e-9f) continue;
        }
        clean_loop.push_back(vi);
      }
      if (clean_loop.size() >= 3u) {
        const uint32_t first_v = clean_loop.front(), last_v = clean_loop.back();
        const Vec3f d{out.pos[first_v * 3u] - out.pos[last_v * 3u],
                      out.pos[first_v * 3u + 1u] - out.pos[last_v * 3u + 1u],
                      out.pos[first_v * 3u + 2u] - out.pos[last_v * 3u + 2u]};
        if (dot3(d, d) < 2.5e-9f) clean_loop.pop_back();
      }
      if (clean_loop.size() < 3u) continue;

      Vec3f lctr{0.0f, 0.0f, 0.0f};
      for (uint32_t vi : clean_loop) {
        lctr = lctr + Vec3f{out.pos[vi * 3u], out.pos[vi * 3u + 1u], out.pos[vi * 3u + 2u]};
      }
      lctr = lctr * (1.0f / static_cast<float>(clean_loop.size()));

      std::vector<Vec2f> poly2d;
      poly2d.reserve(clean_loop.size());
      for (uint32_t vi : clean_loop) {
        const Vec3f r = Vec3f{out.pos[vi * 3u], out.pos[vi * 3u + 1u], out.pos[vi * 3u + 2u]} - lctr;
        poly2d.push_back({dot3(r, u_ax), dot3(r, v_ax)});
      }
      double a2 = 0.0;
      for (size_t i = 0; i < poly2d.size(); ++i) {
        const Vec2f& p = poly2d[i];
        const Vec2f& q = poly2d[(i + 1u) % poly2d.size()];
        a2 += static_cast<double>(p.x) * q.y - static_cast<double>(q.x) * p.y;
      }
      if (std::fabs(a2) < 1e-9) continue;
      loops.push_back({std::move(clean_loop), std::move(poly2d), lctr, a2});
    }

    // Thin double-walled cranial shell mode: bridge outer-table & inner-table concentric loops into a
    // clean ~6 mm anatomical diploe fracture wall instead of solid-capping across the cranial cavity!
    if (bridge_thin_shell_loops && loops.size() >= 2u) {
      std::sort(loops.begin(), loops.end(), [](const CleanCutLoop& a, const CleanCutLoop& b) {
        return std::fabs(a.signed_area2) > std::fabs(b.signed_area2);
      });
      auto& lA = loops[0];
      auto& lB = loops[1];
      const Vec3f shared_ctr = (lA.ctr + lB.ctr) * 0.5f;
      // Order both loops in the same angular direction around `shared_ctr` in `(u_ax, v_ax)`
      auto angle_of = [&](uint32_t vi) -> float {
        const Vec3f r = Vec3f{out.pos[vi * 3u], out.pos[vi * 3u + 1u], out.pos[vi * 3u + 2u]} - shared_ctr;
        return std::atan2(dot3(r, v_ax), dot3(r, u_ax));
      };
      auto make_copy = [&](uint32_t src) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(out.pos.size() / 3u);
        out.pos.push_back(out.pos[src * 3u + 0u]);
        out.pos.push_back(out.pos[src * 3u + 1u]);
        out.pos.push_back(out.pos[src * 3u + 2u]);
        out.ao.push_back(166u);
        out.jid.push_back(out.jid[src]);
        return nid;
      };
      const size_t nA = lA.verts.size(), nB = lB.verts.size();
      std::vector<uint32_t> cA(nA), cB(nB);
      std::vector<float> angB(nB);
      for (size_t i = 0; i < nA; ++i) cA[i] = make_copy(lA.verts[i]);
      for (size_t i = 0; i < nB; ++i) {
        cB[i] = make_copy(lB.verts[i]);
        angB[i] = angle_of(lB.verts[i]);
      }
      auto nearest_b = [&](float ang) -> size_t {
        size_t best = 0u;
        float bd = 1e9f;
        for (size_t j = 0; j < nB; ++j) {
          float da = std::fabs(angB[j] - ang);
          if (da > 3.1415926f) da = 6.2831853f - da;
          if (da < bd) { bd = da; best = j; }
        }
        return best;
      };
      for (size_t i = 0; i < nA; ++i) {
        const uint32_t a0 = cA[i], a1 = cA[(i + 1u) % nA];
        const size_t j0 = nearest_b(angle_of(lA.verts[i]));
        const size_t j1 = nearest_b(angle_of(lA.verts[(i + 1u) % nA]));
        const uint32_t b0 = cB[j0], b1 = cB[j1];
        if (b0 == b1) {
          out.idx.push_back(a0); out.idx.push_back(a1); out.idx.push_back(b0);
          out.tri_tag.push_back(2u);
        } else {
          out.idx.push_back(a0); out.idx.push_back(a1); out.idx.push_back(b1);
          out.tri_tag.push_back(2u);
          out.idx.push_back(a0); out.idx.push_back(b1); out.idx.push_back(b0);
          out.tri_tag.push_back(2u);
        }
      }
      return out;
    }

    for (auto& cl : loops) {
      auto& clean_loop = cl.verts;
      auto& poly2d = cl.poly2d;
      const Vec3f lctr = cl.ctr;
      if (cl.signed_area2 < 0.0) {
        std::reverse(clean_loop.begin(), clean_loop.end());
        std::reverse(poly2d.begin(), poly2d.end());
      }

      // Create dedicated crisp-normal cap copies of loop vertices so fracture rims stay razor-sharp!
      std::vector<uint32_t> cap_v(clean_loop.size());
      for (size_t i = 0; i < clean_loop.size(); ++i) {
        const uint32_t src = clean_loop[i];
        const uint32_t nid = static_cast<uint32_t>(out.pos.size() / 3u);
        out.pos.push_back(out.pos[src * 3u + 0u]);
        out.pos.push_back(out.pos[src * 3u + 1u]);
        out.pos.push_back(out.pos[src * 3u + 2u]);
        out.ao.push_back(168u);
        out.jid.push_back(out.jid[src]);
        cap_v[i] = nid;
      }

      const auto base_tris = ear_clip_polygon_2d(poly2d);

      // Compute minimum distance from a 2D cap point to the outer cortical loop border
      auto dist_to_border = [&](Vec2f pt) -> float {
        float md2 = 1e30f;
        const size_t m = poly2d.size();
        for (size_t i = 0; i < m; ++i) {
          md2 = std::min(md2, point_seg_dist2_2d(pt, poly2d[i], poly2d[(i + 1u) % m]));
        }
        return std::sqrt(md2);
      };

      // Emit refined cap triangles snapped to `field(p) == 0`, tagging cortical collar (1) vs spongy core (2)!
      auto emit_cap_tri = [&](uint32_t va, uint32_t vb, uint32_t vc) {
        const Vec3f pa{out.pos[va * 3u], out.pos[va * 3u + 1u], out.pos[va * 3u + 2u]};
        const Vec3f pb{out.pos[vb * 3u], out.pos[vb * 3u + 1u], out.pos[vb * 3u + 2u]};
        const Vec3f pc{out.pos[vc * 3u], out.pos[vc * 3u + 1u], out.pos[vc * 3u + 2u]};
        const Vec3f mid = (pa + pb + pc) * (1.0f / 3.0f);
        const Vec3f rel = mid - lctr;
        const float d_edge = dist_to_border({dot3(rel, u_ax), dot3(rel, v_ax)});
        const uint8_t tag = (d_edge < wall_m) ? 1u : 2u;
        out.idx.push_back(va); out.idx.push_back(vb); out.idx.push_back(vc);
        out.tri_tag.push_back(tag);
      };

      // 1-level centroid refinement on large cap triangles so interior cancellous fracture surface
      // follows the 3D jagged cleavage contour cleanly and cleanly separates cortical rim from spongy core!
      std::unordered_map<uint64_t, uint32_t> cap_mid;
      auto get_cap_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
        const uint32_t lo = std::min(a, b), hi = std::max(a, b);
        const uint64_t key = (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
        auto it = cap_mid.find(key);
        if (it != cap_mid.end()) return it->second;
        const Vec3f pa{out.pos[a * 3u], out.pos[a * 3u + 1u], out.pos[a * 3u + 2u]};
        const Vec3f pb{out.pos[b * 3u], out.pos[b * 3u + 1u], out.pos[b * 3u + 2u]};
        const Vec3f pm = snap_to_cleavage((pa + pb) * 0.5f);
        const uint32_t nid = static_cast<uint32_t>(out.pos.size() / 3u);
        out.pos.push_back(pm.x); out.pos.push_back(pm.y); out.pos.push_back(pm.z);
        out.ao.push_back(182u);
        out.jid.push_back(cap_jid);
        cap_mid.emplace(key, nid);
        return nid;
      };

      for (const auto& tri : base_tris) {
        const uint32_t va = cap_v[tri[0]], vb = cap_v[tri[1]], vc = cap_v[tri[2]];
        const Vec3f pa{out.pos[va * 3u], out.pos[va * 3u + 1u], out.pos[va * 3u + 2u]};
        const Vec3f pb{out.pos[vb * 3u], out.pos[vb * 3u + 1u], out.pos[vb * 3u + 2u]};
        const Vec3f pc{out.pos[vc * 3u], out.pos[vc * 3u + 1u], out.pos[vc * 3u + 2u]};
        const float max_e = std::max({len3(pb - pa), len3(pc - pb), len3(pa - pc)});
        if (max_e > 0.0045f) {
          const uint32_t mab = get_cap_mid(va, vb);
          const uint32_t mbc = get_cap_mid(vb, vc);
          const uint32_t mca = get_cap_mid(vc, va);
          emit_cap_tri(va, mab, mca);
          emit_cap_tri(mab, vb, mbc);
          emit_cap_tri(mca, mbc, vc);
          emit_cap_tri(mab, mbc, mca);
        } else {
          emit_cap_tri(va, vb, vc);
        }
      }
    }
  }
  return out;
}

/// Applies rigid translation + Euler XYZ rotation around fragment rest centroid.
void transform_solid_fragment(SolidFragment& f, Vec3f pivot, Vec3f trans, Vec3f rot_rad) {
  const float cx = std::cos(rot_rad.x), sx = std::sin(rot_rad.x);
  const float cy = std::cos(rot_rad.y), sy = std::sin(rot_rad.y);
  const float cz = std::cos(rot_rad.z), sz = std::sin(rot_rad.z);
  const size_t nv = f.pos.size() / 3u;
  for (size_t i = 0; i < nv; ++i) {
    float x = f.pos[i * 3u + 0u] - pivot.x;
    float y = f.pos[i * 3u + 1u] - pivot.y;
    float z = f.pos[i * 3u + 2u] - pivot.z;
    // Rx
    const float y1 = y * cx - z * sx;
    const float z1 = y * sx + z * cx;
    // Ry
    const float x2 = x * cy + z1 * sy;
    const float z2 = -x * sy + z1 * cy;
    // Rz
    const float x3 = x2 * cz - y1 * sz;
    const float y3 = x2 * sz + y1 * cz;
    f.pos[i * 3u + 0u] = x3 + pivot.x + trans.x;
    f.pos[i * 3u + 1u] = y3 + pivot.y + trans.y;
    f.pos[i * 3u + 2u] = z2 + pivot.z + trans.z;
  }
}

void recompute_mesh_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3u) {
    const uint32_t i0 = m.indices[t], i1 = m.indices[t + 1u], i2 = m.indices[t + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
    const Vec3f p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
    const Vec3f p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
    const Vec3f fn = cross3(p1 - p0, p2 - p0);
    for (uint32_t k : {i0, i1, i2}) {
      m.normals[k * 3u + 0u] += fn.x;
      m.normals[k * 3u + 1u] += fn.y;
      m.normals[k * 3u + 2u] += fn.z;
    }
  }
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f nn = norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
    m.normals[i * 3u + 0u] = nn.x;
    m.normals[i * 3u + 1u] = nn.y;
    m.normals[i * 3u + 2u] = nn.z;
  }
}

/// Emits a watertight `SolidFragment` into 1-2 renderable `ProceduralBoneMesh` parts:
///   - Cortical exterior + cortical fracture collar (`BoneMaterialKind::CorticalBone`)
///   - Exposed internal fracture core (`BoneMaterialKind::TrabecularArch` or `EndostealMarrow`)
void emit_fragment_meshes(
    const SolidFragment& frag,
    const std::string& base_name,
    uint32_t frag_idx,
    BoneMaterialKind core_material,
    float base_hu,
    std::vector<ProceduralBoneMesh>& out_parts) {
  const size_t nv = frag.pos.size() / 3u;
  const size_t nt = frag.idx.size() / 3u;
  if (nv == 0u || nt == 0u) return;

  auto extract_subset = [&](bool want_core, const std::string& suffix, BoneMaterialKind mat, float hu) {
    ProceduralBoneMesh m;
    m.fma_id = "FRAC:" + base_name + "_" + std::to_string(frag_idx);
    m.name = base_name + "_Frac" + std::to_string(frag_idx) + suffix;
    m.material = mat;
    m.hounsfield_units = hu;
    m.represented_bone_count = 0u;
    std::vector<int32_t> remap(nv, -1);
    for (size_t t = 0; t < nt; ++t) {
      const bool is_core = (t < frag.tri_tag.size() && frag.tri_tag[t] == 2u);
      if (is_core != want_core) continue;
      const uint32_t a = frag.idx[t * 3u + 0u], b = frag.idx[t * 3u + 1u], c = frag.idx[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      for (uint32_t k : {a, b, c}) {
        if (remap[k] < 0) {
          remap[k] = static_cast<int32_t>(m.positions.size() / 3u);
          m.positions.push_back(frag.pos[k * 3u + 0u]);
          m.positions.push_back(frag.pos[k * 3u + 1u]);
          m.positions.push_back(frag.pos[k * 3u + 2u]);
          m.vertex_ao.push_back(frag.ao[k]);
          m.vertex_joint_id.push_back(frag.jid[k]);
        }
        m.indices.push_back(static_cast<uint32_t>(remap[k]));
      }
    }
    if (!m.indices.empty()) {
      recompute_mesh_normals(m);
      out_parts.push_back(std::move(m));
    }
  };

  extract_subset(false, "", BoneMaterialKind::CorticalBone, base_hu);
  const float core_hu = (core_material == BoneMaterialKind::EndostealMarrow) ? 45.0f : 380.0f;
  extract_subset(true, "_Core", core_material, core_hu);
}

/// Antisymmetric 3D perturbed Voronoi fracture of `base` around `seeds`:
/// Adjacent cells share IDENTICAL jagged cleavage fields `f_ij(p) = -f_ji(p)` -> 100% interlocking jigsaw fit!
std::vector<SolidFragment> voronoi_shatter_solid(
    const SolidFragment& base,
    const std::vector<Vec3f>& seeds,
    uint32_t seed_salt,
    float rough_amp_m,
    float cortical_wall_mm,
    std::vector<std::vector<uint32_t>>& out_adj) {
  const size_t k = seeds.size();
  std::vector<SolidFragment> cells(k);
  out_adj.assign(k, {});

  for (size_t i = 0; i < k; ++i) {
    SolidFragment cur = base;
    for (size_t j = 0; j < k; ++j) {
      if (i == j || cur.idx.empty()) continue;
      const Vec3f mid = (seeds[i] + seeds[j]) * 0.5f;
      const Vec3f sep = norm3(seeds[j] - seeds[i], {0.0f, 1.0f, 0.0f});
      const uint32_t lo = static_cast<uint32_t>(std::min(i, j));
      const uint32_t hi = static_cast<uint32_t>(std::max(i, j));
      const uint32_t ph = hash_u32((lo * 73856093u) ^ (hi * 19349663u) ^ seed_salt);
      const float antisym = (i < j) ? 1.0f : -1.0f;
      auto field = [mid, sep, ph, antisym, rough_amp_m](Vec3f p) noexcept -> float {
        return dot3(p - mid, sep) + antisym * cleavage_roughness(p, ph, rough_amp_m);
      };
      const size_t before_nt = cur.idx.size() / 3u;
      SolidFragment next = clip_solid_by_field(cur, field, sep, true, cortical_wall_mm);
      if (next.idx.size() / 3u != before_nt && !next.idx.empty()) {
        out_adj[i].push_back(static_cast<uint32_t>(j));
      }
      cur = std::move(next);
    }
    cells[i] = std::move(cur);
  }
  return cells;
}

struct EnthesisAnchor {
  uint16_t id = 0;
  Vec3f pos{};
};

std::vector<EnthesisAnchor> resolve_bone_enthesis_anchors(
    const ProceduralBoneMesh& bone, const BodyGenome& genome) {
  std::vector<EnthesisAnchor> out;
  ProceduralSkeleton tmp;
  tmp.parts.push_back(bone);
  const auto res = resolve_skeleton_entheses(tmp, genome);
  out.reserve(res.size());
  for (const auto& r : res) {
    if (r.surface_matched) {
      out.push_back({r.id, {r.center_m[0], r.center_m[1], r.center_m[2]}});
    }
  }
  return out;
}

/// Assigns each resolved enthesis on the intact bone to the exact fragment containing its 3D surface anchor.
void bind_entheses_to_fragments(
    const std::vector<EnthesisAnchor>& anchors,
    const std::vector<SolidFragment>& rest_frags,
    std::vector<FractureFragmentInfo>& infos,
    size_t info_base_idx) {
  for (const auto& ea : anchors) {
    size_t best_f = 0u;
    float best_d2 = 1e30f;
    for (size_t fi = 0; fi < rest_frags.size(); ++fi) {
      const auto& rf = rest_frags[fi];
      const size_t nv = rf.pos.size() / 3u;
      for (size_t vi = 0; vi < nv; ++vi) {
        const float dx = rf.pos[vi * 3u + 0u] - ea.pos.x;
        const float dy = rf.pos[vi * 3u + 1u] - ea.pos.y;
        const float dz = rf.pos[vi * 3u + 2u] - ea.pos.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) { best_d2 = d2; best_f = fi; }
      }
    }
    if (best_d2 < 1e20f && info_base_idx + best_f < infos.size()) {
      infos[info_base_idx + best_f].attached_enthesis_ids.push_back(ea.id);
    }
  }
}

struct FragmentPlan {
  SolidFragment rest_solid;
  std::string role;
  Vec3f translation{0.0f, 0.0f, 0.0f};
  Vec3f rotation{0.0f, 0.0f, 0.0f};
  std::vector<uint32_t> local_adj;
};

void commit_fractured_bone(
    const ProceduralBoneMesh& orig_bone,
    const BodyGenome& genome,
    BoneMaterialKind core_material,
    float density_g_per_cm3,
    std::vector<FragmentPlan>& plans,
    std::vector<ProceduralBoneMesh>& out_parts,
    FractureReport& rep) {
  const auto anchors = resolve_bone_enthesis_anchors(orig_bone, genome);
  const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(orig_bone.name));

  // Filter out empty Voronoi cells and remap local adjacency IDs
  std::vector<int32_t> valid_map(plans.size(), -1);
  std::vector<SolidFragment> valid_rest;
  std::vector<size_t> valid_indices;
  for (size_t i = 0; i < plans.size(); ++i) {
    if (plans[i].rest_solid.idx.size() >= 12u) {
      valid_map[i] = static_cast<int32_t>(valid_indices.size());
      valid_indices.push_back(i);
      valid_rest.push_back(plans[i].rest_solid);
    }
  }
  if (valid_indices.empty()) {
    out_parts.push_back(orig_bone);
    return;
  }

  const size_t base_frag_id = rep.fragments.size();
  for (size_t k = 0; k < valid_indices.size(); ++k) {
    auto& pl = plans[valid_indices[k]];
    float vol_cm3 = 0.0f, cap_mm2 = 0.0f;
    Vec3f rest_ctr{};
    compute_solid_volume_and_centroid(pl.rest_solid, vol_cm3, rest_ctr, cap_mm2);

    SolidFragment disp_solid = pl.rest_solid;
    transform_solid_fragment(disp_solid, rest_ctr, pl.translation, pl.rotation);
    emit_fragment_meshes(disp_solid, orig_bone.name, static_cast<uint32_t>(k),
                         core_material, orig_bone.hounsfield_units, out_parts);

    FractureFragmentInfo info;
    info.fragment_id = static_cast<uint32_t>(base_frag_id + k);
    info.parent_bone = orig_bone.name;
    info.role = pl.role;
    info.joint_id = jid;
    info.rest_centroid_m = {rest_ctr.x, rest_ctr.y, rest_ctr.z};
    info.displaced_centroid_m = {rest_ctr.x + pl.translation.x,
                                 rest_ctr.y + pl.translation.y,
                                 rest_ctr.z + pl.translation.z};
    info.translation_m = {pl.translation.x, pl.translation.y, pl.translation.z};
    info.rotation_rad = {pl.rotation.x, pl.rotation.y, pl.rotation.z};
    info.volume_cm3 = vol_cm3;
    info.estimated_mass_g = vol_cm3 * density_g_per_cm3;
    info.fracture_surface_area_mm2 = cap_mm2;
    for (uint32_t nb : pl.local_adj) {
      if (nb < valid_map.size() && valid_map[nb] >= 0) {
        info.adjacent_fragment_ids.push_back(static_cast<uint32_t>(base_frag_id + static_cast<size_t>(valid_map[nb])));
      }
    }
    const float dm = len3(pl.translation) * 1000.0f;
    rep.max_displacement_mm = std::max(rep.max_displacement_mm, dm);
    rep.total_fracture_area_mm2 += cap_mm2;
    rep.fragments.push_back(std::move(info));
  }

  bind_entheses_to_fragments(anchors, valid_rest, rep.fragments, base_frag_id);
  rep.affected_bone_count++;
}

}  // namespace

FractureReport apply_bone_fracture(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneFractureSpec& spec) {
  FractureReport rep;
  rep.pattern = spec.pattern;
  if (spec.pattern == BoneFracturePattern::None || skel.parts.empty()) return rep;

  const float disp = std::clamp(spec.displacement_01, 0.0f, 1.0f);
  const float comm = std::clamp(spec.comminution_01, 0.0f, 1.0f);
  const float lvl = std::clamp(spec.level_01, 0.18f, 0.82f);
  const float env_cap = spec.closed_envelope ? 1.0f : 1.55f;
  const std::string side_suf = spec.right_side ? "_R" : "_L";
  const float sgn_lat = spec.right_side ? -1.0f : 1.0f;  // -X = Right lateral, +X = Left lateral

  // Helper to remove obsolete internal medullary liner when a long bone is fractured
  auto should_drop_part = [&](const ProceduralBoneMesh& p) -> bool {
    if (p.material == BoneMaterialKind::EndostealMarrow) {
      if (spec.pattern >= BoneFracturePattern::FemurMidshaftTransverse &&
          spec.pattern <= BoneFracturePattern::FemurComminutedShatter &&
          p.name.find("Femur") != std::string::npos) return true;
      if (spec.pattern == BoneFracturePattern::TibiaFibulaShaftOblique &&
          (p.name.find("Tibia") != std::string::npos || p.name.find("Fibula") != std::string::npos)) return true;
      if (spec.pattern == BoneFracturePattern::HumerusMidshaftSpiral &&
          p.name.find("Humerus") != std::string::npos) return true;
    }
    return false;
  };

  std::vector<ProceduralBoneMesh> next_parts;
  next_parts.reserve(skel.parts.size() + 32u);

  for (const auto& p : skel.parts) {
    if (should_drop_part(p)) continue;

    bool handled = false;
    const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
    const BBox3 bb = compute_mesh_bbox(p.positions);

    switch (spec.pattern) {
      case BoneFracturePattern::FemurMidshaftTransverse: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const float rough = (0.0014f + 0.0018f * comm);
          const uint32_t ph = hash_u32(spec.seed ^ 0x32A3u);
          auto field = [y_cut, ph, rough](Vec3f v) noexcept {
            return (v.y - y_cut) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, {0.0f, 1.0f, 0.0f}, false, 2.4f);
          plans[0].role = "Proximal Femoral Shaft (Iliopsoas/Gluteus Medius Pull)";
          plans[0].translation = {sgn_lat * 0.0035f * disp * env_cap, 0.0015f * disp, 0.0055f * disp * env_cap};
          plans[0].rotation = {0.11f * disp, 0.0f, -sgn_lat * 0.08f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, {0.0f, 1.0f, 0.0f}, true, 2.4f);
          plans[1].role = "Distal Femoral Shaft (Adductor Medial Shift & Shortening)";
          plans[1].translation = {-sgn_lat * 0.0085f * disp * env_cap, 0.0095f * disp * env_cap, -0.0040f * disp};
          plans[1].rotation = {-0.07f * disp, 0.0f, sgn_lat * 0.06f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::FemurMidshaftSpiral: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const float rough = (0.0012f + 0.0014f * comm);
          const uint32_t ph = hash_u32(spec.seed ^ 0x32A1u);
          // Steep dramatic 3D helicoidal torsional cleavage surface (~85 mm spiral spike wrapping shaft!)
          const Vec3f ctr = bb.ctr;
          const Vec3f approx_n = norm3({sgn_lat * 0.65f, 0.58f, 0.48f});
          auto field = [y_cut, ctr, sgn_lat, ph, rough](Vec3f v) noexcept {
            const float dx = v.x - ctr.x, dz = v.z - ctr.z;
            const float ang = std::atan2(dz, sgn_lat * dx);
            const float spiral_y = 0.044f * std::sin(ang) + 0.014f * std::sin(2.0f * ang + 0.70f);
            return (v.y - (y_cut + spiral_y)) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, approx_n, false, 2.4f);
          plans[0].role = "Proximal Spiral Beak Fragment";
          plans[0].translation = {sgn_lat * 0.0052f * disp * env_cap, 0.0045f * disp, 0.0042f * disp * env_cap};
          plans[0].rotation = {0.06f * disp, sgn_lat * 0.14f * disp, -sgn_lat * 0.06f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, approx_n, true, 2.4f);
          plans[1].role = "Distal Torsional Spiral Fragment";
          plans[1].translation = {-sgn_lat * 0.0065f * disp * env_cap, -0.0038f * disp * env_cap, -0.0035f * disp};
          plans[1].rotation = {-0.05f * disp, -sgn_lat * 0.12f * disp, sgn_lat * 0.05f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::FemurButterflyWedge: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const float rough = (0.0012f + 0.0015f * comm);
          const uint32_t ph1 = hash_u32(spec.seed ^ 0x32B21u);
          const uint32_t ph2 = hash_u32(spec.seed ^ 0x32B22u);
          // Two converging oblique planes meeting on lateral tension wall -> large ~55 mm medial triangular Butterfly Wedge!
          // For medial vertices `(v.x - apex.x)*sgn_lat < 0`: BOTH `f_up < 0` and `f_dn < 0` -> isolates medial wedge!
          const Vec3f apex{bb.ctr.x + sgn_lat * 0.013f, y_cut, bb.ctr.z};
          const Vec3f n_up = norm3({sgn_lat * 0.56f, 0.82f, 0.08f});
          const Vec3f n_dn = norm3({sgn_lat * 0.56f, -0.82f, -0.08f});
          auto f_up = [apex, n_up, ph1, rough](Vec3f v) noexcept {
            return dot3(v - apex, n_up) + cleavage_roughness(v, ph1, rough);
          };
          auto f_dn = [apex, n_dn, ph2, rough](Vec3f v) noexcept {
            return dot3(v - apex, n_dn) + cleavage_roughness(v, ph2, rough);
          };
          const SolidFragment prox = clip_solid_by_field(base, f_up, n_up, false, 2.4f);
          const SolidFragment below_up = clip_solid_by_field(base, f_up, n_up, true, 2.4f);
          const SolidFragment wedge = clip_solid_by_field(below_up, f_dn, n_dn, true, 2.4f);
          const SolidFragment dist = clip_solid_by_field(below_up, f_dn, n_dn, false, 2.4f);

          std::vector<FragmentPlan> plans(3);
          plans[0].rest_solid = prox;
          plans[0].role = "Proximal Femoral Shaft";
          plans[0].translation = {sgn_lat * 0.0042f * disp * env_cap, 0.0042f * disp, 0.0035f * disp};
          plans[0].rotation = {0.07f * disp, 0.0f, -sgn_lat * 0.06f * disp};
          plans[0].local_adj = {1u, 2u};

          plans[1].rest_solid = dist;
          plans[1].role = "Distal Femoral Shaft";
          plans[1].translation = {sgn_lat * 0.0020f * disp * env_cap, -0.0038f * disp * env_cap, -0.0028f * disp};
          plans[1].rotation = {-0.05f * disp, 0.0f, sgn_lat * 0.05f * disp};
          plans[1].local_adj = {0u, 2u};

          plans[2].rest_solid = wedge;
          plans[2].role = "Medial Compression Butterfly Wedge";
          plans[2].translation = {-sgn_lat * 0.0125f * disp * env_cap, -0.0010f * disp, 0.0055f * disp * env_cap};
          plans[2].rotation = {0.10f * disp, sgn_lat * 0.14f * disp, -sgn_lat * 0.18f * disp};
          plans[2].local_adj = {0u, 1u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::FemurComminutedShatter: {
        if (p.name == ("Femur" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + lvl * bb.span.y;
          const Vec3f c0{bb.ctr.x, y_cut, bb.ctr.z};
          const int n_shards = (comm > 0.55f) ? 6 : 4;
          std::vector<Vec3f> seeds;
          seeds.reserve(static_cast<size_t>(n_shards + 2));
          seeds.push_back(c0 + Vec3f{0.0f, +0.062f, 0.0f});  // 0: Proximal shaft
          seeds.push_back(c0 + Vec3f{0.0f, -0.062f, 0.0f});  // 1: Distal shaft
          for (int si = 0; si < n_shards; ++si) {
            const float ang = static_cast<float>(si) * (6.283185f / static_cast<float>(n_shards)) + 0.35f;
            const float dy = ((si % 2 == 0) ? 0.017f : -0.017f) +
                             ((hash_u32(spec.seed + static_cast<uint32_t>(si) * 19u) & 255u) / 255.0f - 0.5f) * 0.014f;
            seeds.push_back(c0 + Vec3f{std::cos(ang) * 0.013f, dy, std::sin(ang) * 0.013f});
          }
          std::vector<std::vector<uint32_t>> adj;
          auto cells = voronoi_shatter_solid(base, seeds, spec.seed ^ 0x32C3u, 0.0014f + 0.0012f * comm, 2.2f, adj);
          std::vector<FragmentPlan> plans(cells.size());
          for (size_t i = 0; i < cells.size(); ++i) {
            plans[i].rest_solid = std::move(cells[i]);
            plans[i].local_adj = std::move(adj[i]);
            if (i == 0u) {
              plans[i].role = "Proximal Femoral Shaft";
              plans[i].translation = {sgn_lat * 0.0035f * disp, 0.0030f * disp, 0.0040f * disp};
              plans[i].rotation = {0.07f * disp, 0.0f, -sgn_lat * 0.06f * disp};
            } else if (i == 1u) {
              plans[i].role = "Distal Femoral Shaft";
              plans[i].translation = {-sgn_lat * 0.0045f * disp, 0.0085f * disp * env_cap, -0.0030f * disp};
              plans[i].rotation = {-0.05f * disp, 0.0f, sgn_lat * 0.05f * disp};
            } else {
              plans[i].role = "Comminuted Diaphyseal Shard #" + std::to_string(i - 1u);
              const Vec3f out_dir = norm3({seeds[i].x - c0.x, (seeds[i].y - c0.y) * 0.25f, seeds[i].z - c0.z});
              const float jitter = 0.72f + 0.56f * ((hash_u32(spec.seed + static_cast<uint32_t>(i) * 97u) & 255u) / 255.0f);
              plans[i].translation = out_dir * (0.0085f * disp * env_cap * jitter);
              plans[i].rotation = {
                  ((i % 2 == 0) ? 1.0f : -1.0f) * 0.14f * disp * jitter,
                  ((i % 3 == 0) ? 1.0f : -1.0f) * 0.12f * disp,
                  ((i % 2 == 1) ? 1.0f : -1.0f) * 0.16f * disp * jitter,
              };
            }
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::PelvisWatermelonTileC: {
        // High-Energy Closed Pelvic Ring Shatter (AO 61-C3 / Tile C3 / Young-Burgess VS+LC3 — "Watermelon Drop")!
        if (p.name == "Pelvis_R" || p.name == "Pelvis_L") {
          handled = true;
          const bool primary = (p.name == "Pelvis_R");
          const float psgn = primary ? -1.0f : 1.0f;  // +1 = Left lateral (+X), -1 = Right lateral (-X)
          const float d_scale = primary ? 1.0f : 0.68f;
          const SolidFragment base = from_bone_mesh(p, jid);
          auto pt_u = [&](float ux_m2l, float uy, float uz) -> Vec3f {
            const float x = (psgn > 0.0f) ? (bb.mn.x + ux_m2l * bb.span.x) : (bb.mx.x - ux_m2l * bb.span.x);
            return {x, bb.mn.y + uy * bb.span.y, bb.mn.z + uz * bb.span.z};
          };
          std::vector<Vec3f> seeds;
          std::vector<std::string> roles;
          if (primary) {
            // 7-shard primary impact hemipelvis: iliac crest, posterior SI crescent, ASIS anterior column,
            // acetabular roof, ischial posterior column, superior pubic ramus, inferior pubic ramus!
            seeds = {
                pt_u(0.76f, 0.86f, 0.56f),  // 0: Superior Iliac Crest Wing
                pt_u(0.40f, 0.72f, 0.16f),  // 1: Posterior Iliac / SI Crescent
                pt_u(0.86f, 0.68f, 0.82f),  // 2: Anterior Column / ASIS-AIIS
                pt_u(0.66f, 0.44f, 0.58f),  // 3: Acetabular Dome / Central Column
                pt_u(0.46f, 0.14f, 0.34f),  // 4: Posterior Column / Ischial Tuberosity
                pt_u(0.28f, 0.32f, 0.84f),  // 5: Superior Pubic Ramus
                pt_u(0.14f, 0.14f, 0.86f),  // 6: Pubic Body & Inferior Ramus
            };
            roles = {
                "Right Iliac Crest Burst Fragment",
                "Right Posterior SI Crescent Fragment",
                "Right Anterior Column / ASIS Fragment",
                "Right Acetabular Dome Fragment",
                "Right Ischial Tuberosity Fragment",
                "Right Superior Pubic Ramus Shard",
                "Right Pubic Symphysis / Inferior Ramus Shard",
            };
          } else {
            // 5-shard contralateral counter-impact hemipelvis (oblique LC3 iliac wing fracture + straddle pubic rami!)
            seeds = {
                pt_u(0.84f, 0.80f, 0.74f),  // 0: Left Anterior Iliac Wing / ASIS
                pt_u(0.46f, 0.74f, 0.20f),  // 1: Left Posterior Iliac / SI Crescent
                pt_u(0.64f, 0.40f, 0.54f),  // 2: Left Acetabular Column
                pt_u(0.44f, 0.14f, 0.36f),  // 3: Left Ischial Pillar
                pt_u(0.20f, 0.22f, 0.84f),  // 4: Left Pubic Rami Straddle Fragment
            };
            roles = {
                "Left Anterior Iliac Wing Oblique Fragment",
                "Left Posterior Iliac SI Fragment",
                "Left Acetabular Column Fragment",
                "Left Ischial Pillar Fragment",
                "Left Pubic Straddle Fragment",
            };
          }
          std::vector<std::vector<uint32_t>> adj;
          auto cells = voronoi_shatter_solid(base, seeds, spec.seed ^ (primary ? 0x61C31u : 0x61C32u),
                                             0.0022f + 0.0018f * comm, 1.45f, adj);
          std::vector<FragmentPlan> plans(cells.size());
          for (size_t i = 0; i < cells.size(); ++i) {
            plans[i].rest_solid = std::move(cells[i]);
            plans[i].role = roles[i];
            plans[i].local_adj = std::move(adj[i]);
            // Closed soft-tissue "watermelon" burst excursions: cranial vertical shear + subtle outward clefts
            const Vec3f rad = norm3(seeds[i] - bb.ctr, {psgn, 0.2f, 0.2f});
            const float vs_up = (primary && i <= 3u) ? (0.0095f * disp * env_cap) : (0.0030f * disp * d_scale);
            const float burst_r = (0.0048f + 0.0022f * ((i % 3u) * 0.5f)) * disp * env_cap * d_scale;
            Vec3f tr = rad * burst_r + Vec3f{psgn * 0.0032f * disp * d_scale, vs_up, 0.0f};
            // Pubic rami diastasis / anterior ring opening
            if ((primary && i >= 5u) || (!primary && i == 4u)) {
              tr.x += psgn * 0.0055f * disp * env_cap;
              tr.z += 0.0045f * disp * env_cap;
              tr.y -= 0.0035f * disp * d_scale;
            }
            plans[i].translation = tr;
            const float rj = ((i % 2u == 0u) ? 1.0f : -1.0f) * disp * d_scale;
            plans[i].rotation = {0.09f * rj, psgn * 0.11f * disp * d_scale, -psgn * 0.08f * rj};
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.55f, plans, next_parts, rep);
        } else if (p.name == "Sacrum") {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          // Denis Zone II vertical transforaminal sacral fracture (right ala) + S3 transverse U-fracture!
          const float x_split = bb.ctr.x - 0.24f * bb.span.x;  // Right sacral foraminal vertical plane
          const float y_trans = bb.mn.y + 0.44f * bb.span.y;   // S3 transverse line
          const uint32_t ph1 = hash_u32(spec.seed ^ 0x5AC1u);
          const uint32_t ph2 = hash_u32(spec.seed ^ 0x5AC2u);
          const float rough = 0.0014f + 0.0012f * comm;
          auto f_vert = [x_split, ph1, rough](Vec3f v) noexcept {
            return (v.x - x_split) + cleavage_roughness(v, ph1, rough);
          };
          auto f_hor = [y_trans, ph2, rough](Vec3f v) noexcept {
            return (v.y - y_trans) + cleavage_roughness(v, ph2, rough);
          };
          const SolidFragment r_ala = clip_solid_by_field(base, f_vert, {1.0f, 0.0f, 0.0f}, true, 1.4f);
          const SolidFragment body_l = clip_solid_by_field(base, f_vert, {1.0f, 0.0f, 0.0f}, false, 1.4f);
          const SolidFragment body_sup = clip_solid_by_field(body_l, f_hor, {0.0f, 1.0f, 0.0f}, false, 1.4f);
          const SolidFragment body_inf = clip_solid_by_field(body_l, f_hor, {0.0f, 1.0f, 0.0f}, true, 1.4f);

          std::vector<FragmentPlan> plans(3);
          plans[0].rest_solid = r_ala;
          plans[0].role = "Right Sacral Ala (Denis Zone II Vertical Shear)";
          plans[0].translation = {-0.0055f * disp * env_cap, 0.0085f * disp * env_cap, -0.0032f * disp};
          plans[0].rotation = {0.05f * disp, -0.08f * disp, 0.07f * disp};
          plans[0].local_adj = {1u, 2u};

          plans[1].rest_solid = body_sup;
          plans[1].role = "Central Sacral Body S1-S2 (Spino-Pelvic Keystone)";
          plans[1].translation = {0.0012f * disp, -0.0020f * disp, 0.0018f * disp};
          plans[1].rotation = {0.04f * disp, 0.0f, 0.0f};
          plans[1].local_adj = {0u, 2u};

          plans[2].rest_solid = body_inf;
          plans[2].role = "Distal Sacrum S3-S5 (Transverse U-Fracture)";
          plans[2].translation = {0.0005f * disp, -0.0045f * disp, 0.0055f * disp * env_cap};
          plans[2].rotation = {-0.14f * disp, 0.0f, 0.0f};
          plans[2].local_adj = {0u, 1u};

          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.45f, plans, next_parts, rep);
        } else if (p.name == "PubicSymphysisFibrocartilage" && disp > 0.15f) {
          // Ruptured pubic symphysis fibrocartilage split into left/right torn halves during Tile C diastasis!
          handled = true;
          const SolidFragment sbase = from_bone_mesh(p, jid);
          const float sx_mid = bb.ctr.x;
          const uint32_t ph_s = hash_u32(spec.seed ^ 0x57AFu);
          auto f_sym = [sx_mid, ph_s](Vec3f v) noexcept {
            return (v.x - sx_mid) + cleavage_roughness(v, ph_s, 0.0008f);
          };
          SolidFragment sym_r = clip_solid_by_field(sbase, f_sym, {1.0f, 0.0f, 0.0f}, true, 0.8f);
          SolidFragment sym_l = clip_solid_by_field(sbase, f_sym, {1.0f, 0.0f, 0.0f}, false, 0.8f);
          transform_solid_fragment(sym_r, bb.ctr, {-0.0065f * disp * env_cap, 0.0030f * disp, 0.0040f * disp}, {0, 0, 0});
          transform_solid_fragment(sym_l, bb.ctr, {+0.0055f * disp * env_cap, -0.0018f * disp, 0.0032f * disp}, {0, 0, 0});
          auto emit_sym = [&](const SolidFragment& sf, const char* suf) {
            if (sf.idx.empty()) return;
            ProceduralBoneMesh m;
            m.fma_id = p.fma_id; m.name = p.name + suf;
            m.material = BoneMaterialKind::PubicSymphysis;
            m.hounsfield_units = p.hounsfield_units;
            m.positions = sf.pos; m.vertex_ao = sf.ao; m.vertex_joint_id = sf.jid; m.indices = sf.idx;
            recompute_mesh_normals(m);
            next_parts.push_back(std::move(m));
          };
          emit_sym(sym_r, "_R");
          emit_sym(sym_l, "_L");
        }
        break;
      }
      case BoneFracturePattern::TibiaFibulaShaftOblique: {
        if (p.name == ("Tibia" + side_suf) || p.name == ("Fibula" + side_suf)) {
          handled = true;
          const bool is_tib = (p.name.rfind("Tibia", 0) == 0);
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + (is_tib ? lvl : std::min(0.84f, lvl + 0.14f)) * bb.span.y;
          const Vec3f n_cut = norm3({sgn_lat * 0.56f, 0.72f, 0.40f});
          const Vec3f c0{bb.ctr.x, y_cut, bb.ctr.z};
          const uint32_t ph = hash_u32(spec.seed ^ (is_tib ? 0x42A21u : 0x42A22u));
          const float rough = (is_tib ? 0.0014f : 0.0008f) * (0.7f + 0.6f * comm);
          auto field = [c0, n_cut, ph, rough](Vec3f v) noexcept {
            return dot3(v - c0, n_cut) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, n_cut, false, is_tib ? 2.2f : 1.1f);
          plans[0].role = is_tib ? "Proximal Tibial Shaft" : "Proximal Fibular Shaft";
          plans[0].translation = {-sgn_lat * 0.0030f * disp, 0.0012f * disp, 0.0042f * disp * env_cap};
          plans[0].rotation = {0.06f * disp, 0.0f, sgn_lat * 0.05f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, n_cut, true, is_tib ? 2.2f : 1.1f);
          plans[1].role = is_tib ? "Distal Tibial Shaft (Posterior-Lateral Override)" : "Distal Fibular Shaft";
          plans[1].translation = {sgn_lat * 0.0055f * disp * env_cap, 0.0068f * disp * env_cap, -0.0040f * disp};
          plans[1].rotation = {-0.07f * disp, 0.0f, -sgn_lat * 0.06f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.85f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::HumerusMidshaftSpiral: {
        if (p.name == ("Humerus" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float y_cut = bb.mn.y + std::clamp(lvl - 0.12f, 0.24f, 0.68f) * bb.span.y;  // Holstein-Lewis distal-third
          const Vec3f ctr = bb.ctr;
          const uint32_t ph = hash_u32(spec.seed ^ 0x12A1u);
          const float rough = 0.0010f + 0.0010f * comm;
          const Vec3f approx_n = norm3({sgn_lat * 0.60f, 0.65f, 0.46f});
          auto field = [y_cut, ctr, sgn_lat, ph, rough](Vec3f v) noexcept {
            const float ang = std::atan2(v.z - ctr.z, sgn_lat * (v.x - ctr.x));
            const float sy = 0.022f * std::sin(ang) + 0.008f * std::sin(2.0f * ang + 0.5f);
            return (v.y - (y_cut + sy)) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, approx_n, false, 1.9f);
          plans[0].role = "Proximal Humeral Shaft (Deltoid Abduction)";
          plans[0].translation = {sgn_lat * 0.0045f * disp * env_cap, 0.0018f * disp, 0.0032f * disp};
          plans[0].rotation = {0.06f * disp, sgn_lat * 0.12f * disp, -sgn_lat * 0.09f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, approx_n, true, 1.9f);
          plans[1].role = "Distal Humeral Spiral Beak (Radial Nerve Risk Zone)";
          plans[1].translation = {-sgn_lat * 0.0052f * disp * env_cap, 0.0062f * disp * env_cap, -0.0028f * disp};
          plans[1].rotation = {-0.05f * disp, -sgn_lat * 0.10f * disp, sgn_lat * 0.07f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::EndostealMarrow, 1.80f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::ClavicleMidshaftDisplaced: {
        if (p.name == ("Clavicula" + side_suf)) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          const float x_cut = (sgn_lat > 0.0f) ? (bb.mn.x + 0.52f * bb.span.x) : (bb.mx.x - 0.52f * bb.span.x);
          const Vec3f c0{x_cut, bb.ctr.y, bb.ctr.z};
          const Vec3f n_cut = norm3({sgn_lat * 0.80f, 0.48f, 0.35f});
          const uint32_t ph = hash_u32(spec.seed ^ 0x152Au);
          const float rough = 0.0009f + 0.0008f * comm;
          auto field = [c0, n_cut, ph, rough](Vec3f v) noexcept {
            return dot3(v - c0, n_cut) + cleavage_roughness(v, ph, rough);
          };
          std::vector<FragmentPlan> plans(2);
          plans[0].rest_solid = clip_solid_by_field(base, field, n_cut, true, 1.4f);
          plans[0].role = "Medial Clavicle Fragment (SCM Superior-Posterior Tenting)";
          plans[0].translation = {0.0f, 0.0095f * disp * env_cap, -0.0032f * disp};
          plans[0].rotation = {-0.08f * disp, 0.0f, -sgn_lat * 0.14f * disp};
          plans[0].local_adj = {1u};

          plans[1].rest_solid = clip_solid_by_field(base, field, n_cut, false, 1.4f);
          plans[1].role = "Lateral Clavicle Fragment (Arm-Weight Droop & Pec Major Override)";
          plans[1].translation = {-sgn_lat * 0.0075f * disp * env_cap, -0.0082f * disp * env_cap, 0.0038f * disp};
          plans[1].rotation = {0.06f * disp, 0.0f, sgn_lat * 0.10f * disp};
          plans[1].local_adj = {0u};

          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.75f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::VertebraL1BurstCompression: {
        // Target L1 on full spine, or L4 when inspecting isolated LumbarVertebraL4!
        const bool is_target = (p.name == "L1") ||
                               (p.name == "L4" &&
                                std::none_of(skel.parts.begin(), skel.parts.end(),
                                             [](const auto& q) { return q.name == "L1"; }));
        if (is_target) {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          auto pt_u = [&](float ux, float uy, float uz) -> Vec3f {
            return {bb.mn.x + ux * bb.span.x, bb.mn.y + uy * bb.span.y, bb.mn.z + uz * bb.span.z};
          };
          // 5-seed AO Spine A4 complete burst: anterior superior wedge, anterior inferior body,
          // left/right lateral burst walls, and retropulsed posterior wall + intact posterior arch!
          std::vector<Vec3f> seeds = {
              pt_u(0.50f, 0.72f, 0.84f),  // 0: Anterior-Superior Collapsed Wedge
              pt_u(0.50f, 0.30f, 0.80f),  // 1: Anterior-Inferior Vertebral Body
              pt_u(0.72f, 0.52f, 0.72f),  // 2: Left Lateral Burst Cheek
              pt_u(0.28f, 0.52f, 0.72f),  // 3: Right Lateral Burst Cheek
              pt_u(0.50f, 0.54f, 0.24f),  // 4: Retropulsed Posterior Wall & Neural Arch
          };
          std::vector<std::string> roles = {
              p.name + " Anterior-Superior Wedge Fragment",
              p.name + " Inferior Body Fragment",
              p.name + " Left Lateral Burst Fragment",
              p.name + " Right Lateral Burst Fragment",
              p.name + " Posterior Retropulsed Wall & Arch",
          };
          std::vector<std::vector<uint32_t>> adj;
          auto cells = voronoi_shatter_solid(base, seeds, spec.seed ^ 0x52A4u, 0.0010f + 0.0008f * comm, 1.2f, adj);
          std::vector<FragmentPlan> plans(cells.size());
          for (size_t i = 0; i < cells.size(); ++i) {
            plans[i].rest_solid = std::move(cells[i]);
            plans[i].role = roles[i];
            plans[i].local_adj = std::move(adj[i]);
            if (i == 0u) {
              plans[i].translation = {0.0f, -0.0068f * disp * env_cap, 0.0045f * disp};
              plans[i].rotation = {0.18f * disp, 0.0f, 0.0f};
            } else if (i == 1u) {
              plans[i].translation = {0.0f, -0.0015f * disp, 0.0022f * disp};
            } else if (i == 2u) {
              plans[i].translation = {0.0048f * disp * env_cap, -0.0032f * disp, 0.0018f * disp};
              plans[i].rotation = {0.05f * disp, 0.0f, -0.10f * disp};
            } else if (i == 3u) {
              plans[i].translation = {-0.0048f * disp * env_cap, -0.0032f * disp, 0.0018f * disp};
              plans[i].rotation = {0.05f * disp, 0.0f, 0.10f * disp};
            } else {
              plans[i].translation = {0.0f, 0.0008f * disp, -0.0042f * disp * env_cap};  // Canal retropulsion!
            }
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.35f, plans, next_parts, rep);
        }
        break;
      }
      case BoneFracturePattern::CraniumParietalDepressed: {
        if (p.name == "Head" || p.name == "Parietal_R" || p.name == "Parietal_L") {
          handled = true;
          const SolidFragment base = from_bone_mesh(p, jid);
          // Localized right/left parietal boss depressed comminuted skull fracture (~44 mm impact crater)
          const Vec3f impact_ctr{
              (p.name == "Head") ? (bb.ctr.x + sgn_lat * 0.38f * bb.span.x) : bb.ctr.x,
              bb.mn.y + 0.72f * bb.span.y,
              bb.mn.z + 0.44f * bb.span.z,
          };
          const Vec3f inward = norm3({-sgn_lat * 0.78f, -0.58f, 0.22f});
          const float crater_r = 0.025f + 0.007f * comm;
          const uint32_t ph_r = hash_u32(spec.seed ^ 0x91C0u);
          auto f_ring = [impact_ctr, crater_r, ph_r](Vec3f v) noexcept {
            return len3(v - impact_ctr) - crater_r + cleavage_roughness(v, ph_r, 0.0016f);
          };
          const SolidFragment intact_vault = clip_solid_by_field(base, f_ring, inward * -1.0f, false, 1.3f, true);
          const SolidFragment depressed_plug = clip_solid_by_field(base, f_ring, inward * -1.0f, true, 1.3f, true);

          // Split the depressed crater plug into 4 interlocking radial pie-wedge fragments!
          const Vec3f t1 = norm3(cross3(inward, {0.0f, 0.0f, 1.0f}));
          const Vec3f t2 = norm3(cross3(inward, t1));
          std::vector<Vec3f> w_seeds;
          for (int k = 0; k < 4; ++k) {
            const float a = static_cast<float>(k) * 1.570796f + 0.45f;
            w_seeds.push_back(impact_ctr + (t1 * std::cos(a) + t2 * std::sin(a)) * 0.011f);
          }
          std::vector<std::vector<uint32_t>> adj;
          auto wedges = voronoi_shatter_solid(depressed_plug, w_seeds, spec.seed ^ 0x91C1u, 0.0010f, 1.2f, adj);

          std::vector<FragmentPlan> plans;
          plans.reserve(1u + wedges.size());
          FragmentPlan main_p;
          main_p.rest_solid = intact_vault;
          main_p.role = "Intact Cranial Vault";
          for (size_t k = 0; k < wedges.size(); ++k) main_p.local_adj.push_back(static_cast<uint32_t>(1u + k));
          plans.push_back(std::move(main_p));

          for (size_t k = 0; k < wedges.size(); ++k) {
            FragmentPlan wp;
            wp.rest_solid = std::move(wedges[k]);
            wp.role = "Depressed Parietal Vault Wedge #" + std::to_string(k + 1u);
            const float depth = (0.0065f + 0.0022f * ((k % 2u) ? 1.0f : 0.4f)) * disp * env_cap;
            wp.translation = inward * depth;
            const float a = static_cast<float>(k) * 1.570796f + 0.45f;
            wp.rotation = {std::sin(a) * 0.16f * disp, 0.0f, std::cos(a) * 0.16f * disp};
            wp.local_adj.push_back(0u);
            for (uint32_t nb : adj[k]) wp.local_adj.push_back(1u + nb);
            plans.push_back(std::move(wp));
          }
          commit_fractured_bone(p, genome, BoneMaterialKind::TrabecularArch, 1.75f, plans, next_parts, rep);
        }
        break;
      }
      default:
        break;
    }

    if (!handled) {
      next_parts.push_back(p);
    }
  }

  skel.parts = std::move(next_parts);
  rep.fragment_count = static_cast<uint32_t>(rep.fragments.size());

  // Clinical orthopedic classification, hemorrhage estimate, AIS severity & Stage-3 ORIF roadmap
  switch (spec.pattern) {
    case BoneFracturePattern::FemurMidshaftTransverse:
      rep.ao_ota_code = "AO/OTA 32-A3";
      rep.classification_name = "Femoral Diaphyseal Transverse Bending Fracture";
      rep.recommended_fixation = "Antegrade Intramedullary (IM) Nail + proximal/distal interlocking screws";
      rep.estimated_blood_loss_ml = 850.0f + 450.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::FemurMidshaftSpiral:
      rep.ao_ota_code = "AO/OTA 32-A1";
      rep.classification_name = "Femoral Diaphyseal Helicoidal Spiral Fracture";
      rep.recommended_fixation = "Closed reduction + Antegrade IM Nail (optional cerclage wire)";
      rep.estimated_blood_loss_ml = 900.0f + 500.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::FemurButterflyWedge:
      rep.ao_ota_code = "AO/OTA 32-B2";
      rep.classification_name = "Femoral Shaft Wedge (Butterfly) Bending Fracture";
      rep.recommended_fixation = "Locked Antegrade IM Nail or Broad 4.5 mm LCP Bridging Plate";
      rep.estimated_blood_loss_ml = 1050.0f + 550.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::FemurComminutedShatter:
      rep.ao_ota_code = "AO/OTA 32-C3";
      rep.classification_name = "High-Energy Comminuted Femoral Shaft Shatter";
      rep.recommended_fixation = "Static Locked Intramedullary Nail (length/rotation bridge fixation)";
      rep.estimated_blood_loss_ml = 1350.0f + 700.0f * disp;
      rep.ais_severity = 4;
      break;
    case BoneFracturePattern::PelvisWatermelonTileC:
      rep.ao_ota_code = "AO/OTA 61-C3 (Tile C / Young-Burgess VS+LC3)";
      rep.classification_name = "Closed High-Energy Pelvic Ring Shatter (Vertical Shear + Bilateral Rami)";
      rep.recommended_fixation = "Anterior symphyseal & iliopectineal recon plates + bilateral percutaneous SI screws";
      rep.estimated_blood_loss_ml = 1950.0f + 1550.0f * disp;
      rep.ais_severity = 5;
      break;
    case BoneFracturePattern::TibiaFibulaShaftOblique:
      rep.ao_ota_code = "AO/OTA 42-A2";
      rep.classification_name = "Coupled Oblique Tibial & Fibular Diaphyseal Fracture";
      rep.recommended_fixation = "Suprapatellar Tibial IM Nail + distal locking bolts";
      rep.estimated_blood_loss_ml = 420.0f + 280.0f * disp;
      rep.ais_severity = 3;
      break;
    case BoneFracturePattern::HumerusMidshaftSpiral:
      rep.ao_ota_code = "AO/OTA 12-A1 (Holstein-Lewis)";
      rep.classification_name = "Distal-Third Humeral Spiral Fracture (Radial Nerve Groove)";
      rep.recommended_fixation = "Posterior/Anterolateral 4.5 mm LCP Locking Plate + radial nerve exploration";
      rep.estimated_blood_loss_ml = 320.0f + 220.0f * disp;
      rep.ais_severity = 2;
      break;
    case BoneFracturePattern::ClavicleMidshaftDisplaced:
      rep.ao_ota_code = "AO/OTA 15-2A";
      rep.classification_name = "Displaced Midshaft Clavicular Fracture";
      rep.recommended_fixation = "Pre-contoured Superior 3.5 mm Anatomical Clavicle LCP Plate";
      rep.estimated_blood_loss_ml = 140.0f + 110.0f * disp;
      rep.ais_severity = 2;
      break;
    case BoneFracturePattern::VertebraL1BurstCompression:
      rep.ao_ota_code = "AO Spine A4";
      rep.classification_name = "Complete Vertebral Burst Fracture with Posterior Wall Retropulsion";
      rep.recommended_fixation = "Posterior T12-L2 Pedicle Screws + Dual Ti Rods + Anterior/Lateral Cage";
      rep.estimated_blood_loss_ml = 480.0f + 340.0f * disp;
      rep.ais_severity = 4;
      break;
    case BoneFracturePattern::CraniumParietalDepressed:
      rep.ao_ota_code = "ICD-11 NA02.0";
      rep.classification_name = "Comminuted Depressed Parietal Cranial Vault Fracture";
      rep.recommended_fixation = "Craniotomy Elevation + Titanium Mesh / Microplate Cranioplasty";
      rep.estimated_blood_loss_ml = 260.0f + 240.0f * disp;
      rep.ais_severity = 4;
      break;
    case BoneFracturePattern::None:
      break;
  }
  return rep;
}

const char* fracture_pattern_name(BoneFracturePattern p) noexcept {
  switch (p) {
    case BoneFracturePattern::None: return "Intact Skeleton";
    case BoneFracturePattern::FemurMidshaftTransverse: return "Femur Transverse (AO 32-A3)";
    case BoneFracturePattern::FemurMidshaftSpiral: return "Femur Spiral (AO 32-A1)";
    case BoneFracturePattern::FemurButterflyWedge: return "Femur Butterfly Wedge (AO 32-B2)";
    case BoneFracturePattern::FemurComminutedShatter: return "Femur Comminuted Shatter (AO 32-C3)";
    case BoneFracturePattern::PelvisWatermelonTileC: return "Pelvis Closed Shatter (Tile C3 / Watermelon)";
    case BoneFracturePattern::TibiaFibulaShaftOblique: return "Tibia & Fibula Oblique (AO 42-A2)";
    case BoneFracturePattern::HumerusMidshaftSpiral: return "Humerus Spiral (Holstein-Lewis)";
    case BoneFracturePattern::ClavicleMidshaftDisplaced: return "Clavicle Midshaft Displaced (AO 15-2A)";
    case BoneFracturePattern::VertebraL1BurstCompression: return "Vertebra L1 Burst (AO Spine A4)";
    case BoneFracturePattern::CraniumParietalDepressed: return "Parietal Skull Depressed Fracture";
  }
  return "Unknown";
}

const char* fracture_pattern_cli_key(BoneFracturePattern p) noexcept {
  switch (p) {
    case BoneFracturePattern::None: return "none";
    case BoneFracturePattern::FemurMidshaftTransverse: return "femur_transverse";
    case BoneFracturePattern::FemurMidshaftSpiral: return "femur_spiral";
    case BoneFracturePattern::FemurButterflyWedge: return "femur_butterfly";
    case BoneFracturePattern::FemurComminutedShatter: return "femur_comminuted";
    case BoneFracturePattern::PelvisWatermelonTileC: return "pelvis_tile_c";
    case BoneFracturePattern::TibiaFibulaShaftOblique: return "tibia_fibula_oblique";
    case BoneFracturePattern::HumerusMidshaftSpiral: return "humerus_spiral";
    case BoneFracturePattern::ClavicleMidshaftDisplaced: return "clavicle_midshaft";
    case BoneFracturePattern::VertebraL1BurstCompression: return "vertebra_burst";
    case BoneFracturePattern::CraniumParietalDepressed: return "skull_depressed";
  }
  return "none";
}

bool parse_fracture_pattern(const std::string& key, BoneFracturePattern& out) noexcept {
  if (key == "none") { out = BoneFracturePattern::None; return true; }
  if (key == "femur_transverse" || key == "transverse") { out = BoneFracturePattern::FemurMidshaftTransverse; return true; }
  if (key == "femur_spiral" || key == "spiral") { out = BoneFracturePattern::FemurMidshaftSpiral; return true; }
  if (key == "femur_butterfly" || key == "butterfly") { out = BoneFracturePattern::FemurButterflyWedge; return true; }
  if (key == "femur_comminuted" || key == "comminuted") { out = BoneFracturePattern::FemurComminutedShatter; return true; }
  if (key == "pelvis_tile_c" || key == "pelvis_watermelon" || key == "watermelon") {
    out = BoneFracturePattern::PelvisWatermelonTileC; return true;
  }
  if (key == "tibia_fibula_oblique" || key == "tibia_oblique") { out = BoneFracturePattern::TibiaFibulaShaftOblique; return true; }
  if (key == "humerus_spiral") { out = BoneFracturePattern::HumerusMidshaftSpiral; return true; }
  if (key == "clavicle_midshaft" || key == "clavicle") { out = BoneFracturePattern::ClavicleMidshaftDisplaced; return true; }
  if (key == "vertebra_burst" || key == "l1_burst" || key == "burst") { out = BoneFracturePattern::VertebraL1BurstCompression; return true; }
  if (key == "skull_depressed" || key == "depressed") { out = BoneFracturePattern::CraniumParietalDepressed; return true; }
  return false;
}

float compute_bone_mesh_volume_cm3(const ProceduralBoneMesh& src) noexcept {
  const size_t nv = src.positions.size() / 3u;
  const size_t nt = src.indices.size() / 3u;
  double vol6 = 0.0;
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t i0 = src.indices[t * 3u + 0u];
    const uint32_t i1 = src.indices[t * 3u + 1u];
    const uint32_t i2 = src.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const Vec3f p0{src.positions[i0 * 3u], src.positions[i0 * 3u + 1u], src.positions[i0 * 3u + 2u]};
    const Vec3f p1{src.positions[i1 * 3u], src.positions[i1 * 3u + 1u], src.positions[i1 * 3u + 2u]};
    const Vec3f p2{src.positions[i2 * 3u], src.positions[i2 * 3u + 1u], src.positions[i2 * 3u + 2u]};
    vol6 += static_cast<double>(dot3(p0, cross3(p1, p2)));
  }
  return static_cast<float>((std::fabs(vol6) / 6.0) * 1e6);
}

void clip_bone_mesh_by_field(
    const ProceduralBoneMesh& src,
    const std::function<float(std::array<float, 3>)>& field,
    std::array<float, 3> approx_grad_dir,
    bool keep_neg,
    BoneMaterialKind core_material,
    const std::string& name_suffix,
    std::vector<ProceduralBoneMesh>& out_parts,
    float cortical_wall_mm,
    bool bridge_thin_shell_loops,
    float* kept_volume_cm3_out,
    float* cut_area_mm2_out) {
  const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(src.name));
  const SolidFragment base = from_bone_mesh(src, jid);
  auto f_vec3 = [&field](Vec3f p) -> float { return field({p.x, p.y, p.z}); };
  const SolidFragment clipped = clip_solid_by_field(
      base, f_vec3, {approx_grad_dir[0], approx_grad_dir[1], approx_grad_dir[2]},
      keep_neg, cortical_wall_mm, bridge_thin_shell_loops);
  float vol_cm3 = 0.0f, cap_mm2 = 0.0f;
  Vec3f ctr{};
  compute_solid_volume_and_centroid(clipped, vol_cm3, ctr, cap_mm2);
  if (kept_volume_cm3_out) *kept_volume_cm3_out = vol_cm3;
  if (cut_area_mm2_out) *cut_area_mm2_out = cap_mm2;
  if (clipped.idx.empty()) return;

  const size_t nv = clipped.pos.size() / 3u;
  const size_t nt = clipped.idx.size() / 3u;
  auto emit_sub = [&](bool want_core, const std::string& suf, BoneMaterialKind mat, float hu) {
    ProceduralBoneMesh m;
    m.fma_id = src.fma_id;
    m.name = src.name + name_suffix + suf;
    m.material = mat;
    m.hounsfield_units = hu;
    m.represented_bone_count = want_core ? 0u : src.represented_bone_count;
    std::vector<int32_t> remap(nv, -1);
    for (size_t t = 0; t < nt; ++t) {
      const bool is_core = (t < clipped.tri_tag.size() && clipped.tri_tag[t] == 2u);
      if (is_core != want_core) continue;
      const uint32_t a = clipped.idx[t * 3u + 0u];
      const uint32_t b = clipped.idx[t * 3u + 1u];
      const uint32_t c = clipped.idx[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      for (uint32_t k : {a, b, c}) {
        if (remap[k] < 0) {
          remap[k] = static_cast<int32_t>(m.positions.size() / 3u);
          m.positions.push_back(clipped.pos[k * 3u + 0u]);
          m.positions.push_back(clipped.pos[k * 3u + 1u]);
          m.positions.push_back(clipped.pos[k * 3u + 2u]);
          m.vertex_ao.push_back(clipped.ao[k]);
          m.vertex_joint_id.push_back(clipped.jid[k]);
        }
        m.indices.push_back(static_cast<uint32_t>(remap[k]));
      }
    }
    if (!m.indices.empty()) {
      recompute_mesh_normals(m);
      out_parts.push_back(std::move(m));
    }
  };
  emit_sub(false, "", src.material, src.hounsfield_units);
  const float core_hu = (core_material == BoneMaterialKind::EndostealMarrow) ? 45.0f : 380.0f;
  emit_sub(true, "_OstCore", core_material, core_hu);
}

}  // namespace bs::anatomy
