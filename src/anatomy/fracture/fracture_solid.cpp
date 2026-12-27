// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Watertight solid-fragment construction, half-space clipping and mesh emission.
 *
 * Verbatim slice of `src/anatomy/skeleton_fracture.cpp` (solid fragments, ear-clipped cut caps, dual-zone fracture faces).
 */
#include "anatomy/fracture/fracture_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_rig.h"

namespace bs::anatomy {

namespace fracture_detail {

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
    bool bridge_thin_shell_loops){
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

}  // namespace fracture_detail

}  // namespace bs::anatomy
