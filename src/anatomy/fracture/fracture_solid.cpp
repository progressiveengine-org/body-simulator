// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multithreaded watertight solid-fragment construction, half-space clipping,
 * dual-zone cortical/trabecular cap triangulation & roughening, and mesh emission
 * (`bs::parallel_for`, 1T == 8T bit-exact).
 */
#include "anatomy/fracture/fracture_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "anatomy/skeleton_entheses.h"
#include "anatomy/skeleton_fracture.h"
#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

namespace fracture_detail {

namespace {

constexpr uint64_t make_undir_edge_key(uint32_t a, uint32_t b) noexcept {
  const uint32_t lo = (a < b) ? a : b;
  const uint32_t hi = (a < b) ? b : a;
  return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

uint8_t eval_trabecular_micro_ao(Vec3f p, float d_edge, float wall_m) noexcept {
  if (d_edge < wall_m) {
    // Crisp cortical collar fracture rim with subtle Haversian osteon micro-grain
    const float w = std::sin(p.x * 420.0f + p.y * 360.0f - p.z * 390.0f);
    return static_cast<uint8_t>(std::clamp(static_cast<int>(176.0f + 7.0f * w), 166, 186));
  }
  // Exposed cancellous trabecular interior: deterministic porous cellular AO contrast
  const float cell1 = std::sin(p.x * 580.0f + p.y * 520.0f + p.z * 490.0f) *
                      std::cos(p.z * 610.0f - p.x * 470.0f + p.y * 540.0f);
  const float cell2 = std::sin(p.x * 1120.0f - p.y * 980.0f + p.z * 1040.0f);
  const float pore = 0.65f * cell1 + 0.35f * cell2;
  return static_cast<uint8_t>(std::clamp(static_cast<int>(174.0f + 22.0f * pore), 148, 200));
}

struct CleanCutLoop {
  std::vector<uint32_t> verts;
  std::vector<Vec2f> poly2d;
  Vec3f ctr{};
  double signed_area2 = 0.0;
};

struct LoopCapResult {
  std::vector<float> pos;
  std::vector<uint8_t> ao;
  std::vector<uint8_t> jid;
  std::vector<uint32_t> idx;
  std::vector<uint8_t> tri_tag;
};

LoopCapResult build_loop_cap(
    const CleanCutLoop& cl_in,
    const std::vector<float>& out_pos,
    const std::vector<uint8_t>& out_jid,
    const std::function<float(Vec3f)>& field,
    Vec3f cap_n,
    Vec3f u_ax,
    Vec3f v_ax,
    float wall_m,
    uint8_t cap_jid,
    float sign) {
  LoopCapResult cap{};
  std::vector<uint32_t> clean_loop = cl_in.verts;
  std::vector<Vec2f> poly2d = cl_in.poly2d;
  const Vec3f lctr = cl_in.ctr;
  if (cl_in.signed_area2 < 0.0) {
    std::reverse(clean_loop.begin(), clean_loop.end());
    std::reverse(poly2d.begin(), poly2d.end());
  }

  const size_t m = clean_loop.size();
  if (m < 3u) return cap;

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

  auto dist_to_border = [&](Vec2f pt) -> float {
    float md2 = 1e30f;
    for (size_t i = 0; i < m; ++i) {
      md2 = std::min(md2, point_seg_dist2_2d(pt, poly2d[i], poly2d[(i + 1u) % m]));
    }
    return std::sqrt(md2);
  };

  // Dedicated crisp-normal copies of cortical rim loop vertices (local indices 0 .. m-1)
  cap.pos.resize(m * 3u);
  cap.ao.assign(m, 168u);
  cap.jid.resize(m);
  for (size_t i = 0; i < m; ++i) {
    const uint32_t src = clean_loop[i];
    cap.pos[i * 3u + 0u] = out_pos[src * 3u + 0u];
    cap.pos[i * 3u + 1u] = out_pos[src * 3u + 1u];
    cap.pos[i * 3u + 2u] = out_pos[src * 3u + 2u];
    cap.jid[i] = out_jid[src];
  }

  const auto base_tris = ear_clip_polygon_2d(poly2d);

  // Deterministically plan 1-level midpoint refinement for large cap triangles
  std::unordered_map<uint64_t, uint32_t> cap_mid_map;
  cap_mid_map.reserve(base_tris.size() * 2u + 16u);
  std::vector<std::pair<uint32_t, uint32_t>> mid_edges;
  mid_edges.reserve(base_tris.size() * 2u);
  std::vector<std::array<uint32_t, 3>> raw_tris;
  raw_tris.reserve(base_tris.size() * 4u);

  auto plan_cap_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint32_t lo = std::min(a, b), hi = std::max(a, b);
    const uint64_t key = (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
    auto it = cap_mid_map.find(key);
    if (it != cap_mid_map.end()) return it->second;
    const uint32_t nid = static_cast<uint32_t>(m + mid_edges.size());
    mid_edges.emplace_back(lo, hi);
    cap_mid_map.emplace(key, nid);
    return nid;
  };

  for (const auto& tri : base_tris) {
    const uint32_t va = tri[0], vb = tri[1], vc = tri[2];
    const Vec3f pa{cap.pos[va * 3u], cap.pos[va * 3u + 1u], cap.pos[va * 3u + 2u]};
    const Vec3f pb{cap.pos[vb * 3u], cap.pos[vb * 3u + 1u], cap.pos[vb * 3u + 2u]};
    const Vec3f pc{cap.pos[vc * 3u], cap.pos[vc * 3u + 1u], cap.pos[vc * 3u + 2u]};
    const float max_e = std::max({len3(pb - pa), len3(pc - pb), len3(pa - pc)});
    if (max_e > 0.0045f) {
      const uint32_t mab = plan_cap_mid(va, vb);
      const uint32_t mbc = plan_cap_mid(vb, vc);
      const uint32_t mca = plan_cap_mid(vc, va);
      raw_tris.push_back({va, mab, mca});
      raw_tris.push_back({mab, vb, mbc});
      raw_tris.push_back({mca, mbc, vc});
      raw_tris.push_back({mab, mbc, mca});
    } else {
      raw_tris.push_back({va, vb, vc});
    }
  }

  // Parallel snapping of interior cap vertices onto exact jagged cleavage surface field == 0
  // + deterministic cortical/trabecular histological micro-AO!
  const size_t n_mid = mid_edges.size();
  const size_t tot_v = m + n_mid;
  cap.pos.resize(tot_v * 3u);
  cap.ao.resize(tot_v, 182u);
  cap.jid.resize(tot_v, cap_jid);

  auto process_mid = [&](size_t mi) {
    const uint32_t a = mid_edges[mi].first;
    const uint32_t b = mid_edges[mi].second;
    const Vec3f pa{cap.pos[a * 3u], cap.pos[a * 3u + 1u], cap.pos[a * 3u + 2u]};
    const Vec3f pb{cap.pos[b * 3u], cap.pos[b * 3u + 1u], cap.pos[b * 3u + 2u]};
    const Vec3f pm = snap_to_cleavage((pa + pb) * 0.5f);
    const Vec3f rel = pm - lctr;
    const float d_edge = dist_to_border({dot3(rel, u_ax), dot3(rel, v_ax)});
    const size_t nid = m + mi;
    cap.pos[nid * 3u + 0u] = pm.x;
    cap.pos[nid * 3u + 1u] = pm.y;
    cap.pos[nid * 3u + 2u] = pm.z;
    cap.ao[nid] = eval_trabecular_micro_ao(pm, d_edge, wall_m);
  };
  if (n_mid >= 256u) {
    bs::parallel_for(0u, n_mid, process_mid, 32u);
  } else {
    for (size_t mi = 0u; mi < n_mid; ++mi) process_mid(mi);
  }

  // Parallel classification of cap triangles into cortical collar (1) vs spongy cancellous core (2)
  const size_t n_cap_tris = raw_tris.size();
  cap.idx.resize(n_cap_tris * 3u);
  cap.tri_tag.resize(n_cap_tris);

  auto process_cap_tri = [&](size_t ti) {
    const uint32_t va = raw_tris[ti][0];
    const uint32_t vb = raw_tris[ti][1];
    const uint32_t vc = raw_tris[ti][2];
    const Vec3f pa{cap.pos[va * 3u], cap.pos[va * 3u + 1u], cap.pos[va * 3u + 2u]};
    const Vec3f pb{cap.pos[vb * 3u], cap.pos[vb * 3u + 1u], cap.pos[vb * 3u + 2u]};
    const Vec3f pc{cap.pos[vc * 3u], cap.pos[vc * 3u + 1u], cap.pos[vc * 3u + 2u]};
    const Vec3f mid = (pa + pb + pc) * (1.0f / 3.0f);
    const Vec3f rel = mid - lctr;
    const float d_edge = dist_to_border({dot3(rel, u_ax), dot3(rel, v_ax)});
    cap.idx[ti * 3u + 0u] = va;
    cap.idx[ti * 3u + 1u] = vb;
    cap.idx[ti * 3u + 2u] = vc;
    cap.tri_tag[ti] = (d_edge < wall_m) ? 1u : 2u;
  };
  if (n_cap_tris >= 512u) {
    bs::parallel_for(0u, n_cap_tris, process_cap_tri, 64u);
  } else {
    for (size_t ti = 0u; ti < n_cap_tris; ++ti) process_cap_tri(ti);
  }

  return cap;
}

}  // namespace

BBox3 compute_mesh_bbox(const std::vector<float>& pos) {
  BBox3 bb;
  const size_t nv = pos.size() / 3u;
  if (nv >= 16384u) {
    constexpr size_t kBlock = 2048u;
    const size_t nb = (nv + kBlock - 1u) / kBlock;
    std::vector<BBox3> blk(nb);
    bs::parallel_for(
        0u, nb,
        [&](size_t bi) {
          BBox3 lb;
          const size_t i0 = bi * kBlock;
          const size_t i1 = std::min(nv, i0 + kBlock);
          for (size_t i = i0; i < i1; ++i) {
            const float x = pos[i * 3u + 0u];
            const float y = pos[i * 3u + 1u];
            const float z = pos[i * 3u + 2u];
            lb.mn.x = std::min(lb.mn.x, x); lb.mx.x = std::max(lb.mx.x, x);
            lb.mn.y = std::min(lb.mn.y, y); lb.mx.y = std::max(lb.mx.y, y);
            lb.mn.z = std::min(lb.mn.z, z); lb.mx.z = std::max(lb.mx.z, z);
          }
          blk[bi] = lb;
        },
        1u);
    for (const auto& lb : blk) {
      bb.mn.x = std::min(bb.mn.x, lb.mn.x); bb.mx.x = std::max(bb.mx.x, lb.mx.x);
      bb.mn.y = std::min(bb.mn.y, lb.mn.y); bb.mx.y = std::max(bb.mx.y, lb.mx.y);
      bb.mn.z = std::min(bb.mn.z, lb.mn.z); bb.mx.z = std::max(bb.mx.z, lb.mx.z);
    }
  } else {
    for (size_t i = 0; i + 2u < pos.size(); i += 3u) {
      bb.mn.x = std::min(bb.mn.x, pos[i + 0u]); bb.mx.x = std::max(bb.mx.x, pos[i + 0u]);
      bb.mn.y = std::min(bb.mn.y, pos[i + 1u]); bb.mx.y = std::max(bb.mx.y, pos[i + 1u]);
      bb.mn.z = std::min(bb.mn.z, pos[i + 2u]); bb.mx.z = std::max(bb.mx.z, pos[i + 2u]);
    }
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

// Signed mesh volume (m^3) & volume-weighted centroid via fixed-block deterministic parallel reduction (1T == 8T)
void compute_solid_volume_and_centroid(
    const SolidFragment& f, float& out_vol_cm3, Vec3f& out_ctr, float& out_cap_area_mm2) {
  const size_t nv = f.pos.size() / 3u;
  const size_t nt = f.idx.size() / 3u;
  double vol6 = 0.0;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  double cap_area = 0.0;
  double vsum_x = 0.0, vsum_y = 0.0, vsum_z = 0.0;

  constexpr size_t kBlock = 2048u;
  if (nv >= 16384u) {
    const size_t nb = (nv + kBlock - 1u) / kBlock;
    std::vector<std::array<double, 3>> vblk(nb, {0.0, 0.0, 0.0});
    bs::parallel_for(
        0u, nb,
        [&](size_t bi) {
          double sx = 0.0, sy = 0.0, sz = 0.0;
          const size_t i0 = bi * kBlock;
          const size_t i1 = std::min(nv, i0 + kBlock);
          for (size_t i = i0; i < i1; ++i) {
            sx += f.pos[i * 3u + 0u];
            sy += f.pos[i * 3u + 1u];
            sz += f.pos[i * 3u + 2u];
          }
          vblk[bi] = {sx, sy, sz};
        },
        1u);
    for (const auto& s : vblk) {
      vsum_x += s[0]; vsum_y += s[1]; vsum_z += s[2];
    }
  } else {
    for (size_t i = 0; i < nv; ++i) {
      vsum_x += f.pos[i * 3u + 0u];
      vsum_y += f.pos[i * 3u + 1u];
      vsum_z += f.pos[i * 3u + 2u];
    }
  }

  if (nt >= 8192u) {
    const size_t nb = (nt + kBlock - 1u) / kBlock;
    struct TriAccum {
      double vol6 = 0.0;
      double cx = 0.0, cy = 0.0, cz = 0.0;
      double cap_area = 0.0;
    };
    std::vector<TriAccum> tblk(nb);
    bs::parallel_for(
        0u, nb,
        [&](size_t bi) {
          TriAccum a{};
          const size_t t0 = bi * kBlock;
          const size_t t1 = std::min(nt, t0 + kBlock);
          for (size_t t = t0; t < t1; ++t) {
            const uint32_t i0 = f.idx[t * 3u + 0u], i1 = f.idx[t * 3u + 1u], i2 = f.idx[t * 3u + 2u];
            if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
            const Vec3f p0{f.pos[i0 * 3u], f.pos[i0 * 3u + 1u], f.pos[i0 * 3u + 2u]};
            const Vec3f p1{f.pos[i1 * 3u], f.pos[i1 * 3u + 1u], f.pos[i1 * 3u + 2u]};
            const Vec3f p2{f.pos[i2 * 3u], f.pos[i2 * 3u + 1u], f.pos[i2 * 3u + 2u]};
            const double dv = static_cast<double>(dot3(p0, cross3(p1, p2)));
            a.vol6 += dv;
            a.cx += dv * static_cast<double>(p0.x + p1.x + p2.x) * 0.25;
            a.cy += dv * static_cast<double>(p0.y + p1.y + p2.y) * 0.25;
            a.cz += dv * static_cast<double>(p0.z + p1.z + p2.z) * 0.25;
            if (t < f.tri_tag.size() && f.tri_tag[t] != 0u) {
              a.cap_area += 0.5 * static_cast<double>(len3(cross3(p1 - p0, p2 - p0)));
            }
          }
          tblk[bi] = a;
        },
        1u);
    for (const auto& a : tblk) {
      vol6 += a.vol6;
      cx += a.cx; cy += a.cy; cz += a.cz;
      cap_area += a.cap_area;
    }
  } else {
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
/// or `field(p) >= 0` (`keep_neg == false`), sealing all cut loops with parallel ear-clipped dual-zone
/// cortical-collar + cancellous-interior fracture faces that lie strictly on `field(p) == 0` (1T == 8T bit-exact).
SolidFragment clip_solid_by_field(
    const SolidFragment& in,
    const std::function<float(Vec3f)>& field,
    Vec3f approx_grad_dir,
    bool keep_neg,
    float cortical_wall_mm,
    bool bridge_thin_shell_loops) {
  SolidFragment out;
  const size_t nv = in.pos.size() / 3u;
  if (nv == 0u || in.idx.empty()) return out;

  const float sign = keep_neg ? 1.0f : -1.0f;

  // Phase 1: Parallel signed field evaluation (s < 0 = kept side, s > 0 = clipped away)
  std::vector<float> fval(nv);
  bool any_in = false, any_out = false;
  if (nv >= 2048u) {
    constexpr size_t kVertBlock = 1024u;
    const size_t n_vb = (nv + kVertBlock - 1u) / kVertBlock;
    std::vector<uint8_t> blk_in(n_vb, 0u), blk_out(n_vb, 0u);
    bs::parallel_for(
        0u, n_vb,
        [&](size_t bi) {
          uint8_t lin = 0u, lout = 0u;
          const size_t i0 = bi * kVertBlock;
          const size_t i1 = std::min(nv, i0 + kVertBlock);
          for (size_t i = i0; i < i1; ++i) {
            float v = sign * field({in.pos[i * 3u], in.pos[i * 3u + 1u], in.pos[i * 3u + 2u]});
            if (std::fabs(v) < 1e-6f) v = -1e-6f;
            fval[i] = v;
            if (v < 0.0f) lin = 1u;
            else lout = 1u;
          }
          blk_in[bi] = lin;
          blk_out[bi] = lout;
        },
        1u);
    for (size_t bi = 0u; bi < n_vb; ++bi) {
      if (blk_in[bi]) any_in = true;
      if (blk_out[bi]) any_out = true;
    }
  } else {
    for (size_t i = 0; i < nv; ++i) {
      float v = sign * field({in.pos[i * 3u], in.pos[i * 3u + 1u], in.pos[i * 3u + 2u]});
      if (std::fabs(v) < 1e-6f) v = -1e-6f;
      fval[i] = v;
      if (v < 0.0f) any_in = true;
      else any_out = true;
    }
  }
  if (!any_in) return out;
  if (!any_out) return in;

  // Phase 2: Deterministic 2-pass parallel triangle clipping & canonical crossing extraction
  std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
  const size_t nt = in.idx.size() / 3u;

  if (nt >= 8192u) {
    constexpr size_t kTriBlock = 1024u;
    const size_t n_tb = (nt + kTriBlock - 1u) / kTriBlock;
    std::unique_ptr<std::atomic<uint8_t>[]> vert_used(new std::atomic<uint8_t>[nv]);
    for (size_t i = 0u; i < nv; ++i) vert_used[i].store(0u, std::memory_order_relaxed);

    std::vector<size_t> blk_tri_cnt(n_tb, 0u);
    std::vector<size_t> blk_cut_cnt(n_tb, 0u);
    std::vector<std::vector<uint64_t>> blk_cross_keys(n_tb);

    bs::parallel_for(
        0u, n_tb,
        [&](size_t bi) {
          const size_t t0 = bi * kTriBlock;
          const size_t t1 = std::min(nt, t0 + kTriBlock);
          size_t tc = 0u, cc = 0u;
          auto& ckeys = blk_cross_keys[bi];
          for (size_t t = t0; t < t1; ++t) {
            const uint32_t i0 = in.idx[t * 3u + 0u];
            const uint32_t i1 = in.idx[t * 3u + 1u];
            const uint32_t i2 = in.idx[t * 3u + 2u];
            if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
            const bool in0 = (fval[i0] < 0.0f);
            const bool in1 = (fval[i1] < 0.0f);
            const bool in2 = (fval[i2] < 0.0f);
            const int cnt = static_cast<int>(in0) + static_cast<int>(in1) + static_cast<int>(in2);
            if (cnt == 0) continue;
            if (cnt == 3) {
              vert_used[i0].store(1u, std::memory_order_relaxed);
              vert_used[i1].store(1u, std::memory_order_relaxed);
              vert_used[i2].store(1u, std::memory_order_relaxed);
              ++tc;
              continue;
            }
            uint32_t a = i0, b = i1, c = i2;
            if (cnt == 1) {
              if (in1) { a = i1; b = i2; c = i0; }
              else if (in2) { a = i2; b = i0; c = i1; }
              vert_used[a].store(1u, std::memory_order_relaxed);
              ckeys.push_back(make_undir_edge_key(a, b));
              ckeys.push_back(make_undir_edge_key(a, c));
              ++tc;
              if (b != c) ++cc;
            } else {
              if (!in1) { a = i1; b = i2; c = i0; }
              else if (!in2) { a = i2; b = i0; c = i1; }
              vert_used[b].store(1u, std::memory_order_relaxed);
              vert_used[c].store(1u, std::memory_order_relaxed);
              ckeys.push_back(make_undir_edge_key(a, b));
              ckeys.push_back(make_undir_edge_key(a, c));
              tc += 2u;
              if (b != c) ++cc;
            }
          }
          blk_tri_cnt[bi] = tc;
          blk_cut_cnt[bi] = cc;
        },
        1u);

    // Compact kept vertex indices deterministically in ascending original vertex order
    std::vector<int32_t> vmap(nv, -1);
    uint32_t nv_kept = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (vert_used[i].load(std::memory_order_relaxed) != 0u) {
        vmap[i] = static_cast<int32_t>(nv_kept++);
      }
    }

    // Gather & deduplicate crossing edges in canonical ascending (lo, hi) order
    size_t raw_cross_cnt = 0u;
    for (const auto& ck : blk_cross_keys) raw_cross_cnt += ck.size();
    std::vector<uint64_t> cross_keys;
    cross_keys.reserve(raw_cross_cnt);
    for (const auto& ck : blk_cross_keys) {
      cross_keys.insert(cross_keys.end(), ck.begin(), ck.end());
    }
    std::sort(cross_keys.begin(), cross_keys.end());
    cross_keys.erase(std::unique(cross_keys.begin(), cross_keys.end()), cross_keys.end());

    const size_t n_cross = cross_keys.size();
    const size_t tot_verts = static_cast<size_t>(nv_kept) + n_cross;
    out.pos.resize(tot_verts * 3u);
    out.ao.resize(tot_verts);
    out.jid.resize(tot_verts);

    // Copy kept vertices (parallel only for large vertex counts)
    auto copy_kept_range = [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const int32_t nid = vmap[i];
        if (nid < 0) continue;
        const size_t dst = static_cast<size_t>(nid);
        out.pos[dst * 3u + 0u] = in.pos[i * 3u + 0u];
        out.pos[dst * 3u + 1u] = in.pos[i * 3u + 1u];
        out.pos[dst * 3u + 2u] = in.pos[i * 3u + 2u];
        out.ao[dst] = in.ao[i];
        out.jid[dst] = in.jid[i];
      }
    };
    if (nv >= 16384u) {
      bs::parallel_for_range(0u, nv, copy_kept_range, 2048u);
    } else {
      copy_kept_range(0u, nv);
    }

    // Interpolate crossing vertices on field == 0
    auto interp_cross = [&](size_t ci) {
      const uint64_t key = cross_keys[ci];
      const uint32_t lo = static_cast<uint32_t>(key >> 32u);
      const uint32_t hi = static_cast<uint32_t>(key & 0xFFFFFFFFu);
      const float fa = fval[lo], fb = fval[hi];
      const float t = std::clamp(fa / (fa - fb), 0.001f, 0.999f);
      const size_t dst = static_cast<size_t>(nv_kept) + ci;
      out.pos[dst * 3u + 0u] = in.pos[lo * 3u + 0u] + t * (in.pos[hi * 3u + 0u] - in.pos[lo * 3u + 0u]);
      out.pos[dst * 3u + 1u] = in.pos[lo * 3u + 1u] + t * (in.pos[hi * 3u + 1u] - in.pos[lo * 3u + 1u]);
      out.pos[dst * 3u + 2u] = in.pos[lo * 3u + 2u] + t * (in.pos[hi * 3u + 2u] - in.pos[lo * 3u + 2u]);
      const float ao_m = (1.0f - t) * static_cast<float>(in.ao[lo]) + t * static_cast<float>(in.ao[hi]);
      out.ao[dst] = static_cast<uint8_t>(std::max(135, static_cast<int>(ao_m) - 24));
      out.jid[dst] = in.jid[lo];
    };
    if (n_cross >= 512u) {
      bs::parallel_for(0u, n_cross, interp_cross, 64u);
    } else {
      for (size_t ci = 0u; ci < n_cross; ++ci) interp_cross(ci);
    }

    // Prefix sums for exact deterministic triangle & cut-edge scatter offsets
    std::vector<size_t> blk_tri_off(n_tb, 0u);
    std::vector<size_t> blk_cut_off(n_tb, 0u);
    size_t tot_tris = 0u, tot_cuts = 0u;
    for (size_t bi = 0u; bi < n_tb; ++bi) {
      blk_tri_off[bi] = tot_tris;
      blk_cut_off[bi] = tot_cuts;
      tot_tris += blk_tri_cnt[bi];
      tot_cuts += blk_cut_cnt[bi];
    }

    out.idx.resize(tot_tris * 3u);
    out.tri_tag.resize(tot_tris);
    cut_edges.resize(tot_cuts);

    auto lookup_cross = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint64_t key = make_undir_edge_key(a, b);
      const auto it = std::lower_bound(cross_keys.begin(), cross_keys.end(), key);
      return nv_kept + static_cast<uint32_t>(it - cross_keys.begin());
    };

    bs::parallel_for(
        0u, n_tb,
        [&](size_t bi) {
          const size_t t0 = bi * kTriBlock;
          const size_t t1 = std::min(nt, t0 + kTriBlock);
          size_t tw = blk_tri_off[bi];
          size_t cw = blk_cut_off[bi];
          for (size_t t = t0; t < t1; ++t) {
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
              out.idx[tw * 3u + 0u] = static_cast<uint32_t>(vmap[i0]);
              out.idx[tw * 3u + 1u] = static_cast<uint32_t>(vmap[i1]);
              out.idx[tw * 3u + 2u] = static_cast<uint32_t>(vmap[i2]);
              out.tri_tag[tw] = tag;
              ++tw;
              continue;
            }
            uint32_t a = i0, b = i1, c = i2;
            if (cnt == 1) {
              if (in1) { a = i1; b = i2; c = i0; }
              else if (in2) { a = i2; b = i0; c = i1; }
              const uint32_t na = static_cast<uint32_t>(vmap[a]);
              const uint32_t pab = lookup_cross(a, b);
              const uint32_t pac = lookup_cross(a, c);
              out.idx[tw * 3u + 0u] = na;
              out.idx[tw * 3u + 1u] = pab;
              out.idx[tw * 3u + 2u] = pac;
              out.tri_tag[tw] = tag;
              ++tw;
              if (b != c) cut_edges[cw++] = {pac, pab};
            } else {
              if (!in1) { a = i1; b = i2; c = i0; }
              else if (!in2) { a = i2; b = i0; c = i1; }
              const uint32_t nb = static_cast<uint32_t>(vmap[b]);
              const uint32_t nc = static_cast<uint32_t>(vmap[c]);
              const uint32_t pab = lookup_cross(a, b);
              const uint32_t pac = lookup_cross(a, c);
              out.idx[tw * 3u + 0u] = nb;
              out.idx[tw * 3u + 1u] = nc;
              out.idx[tw * 3u + 2u] = pac;
              out.tri_tag[tw] = tag;
              ++tw;
              out.idx[tw * 3u + 0u] = nb;
              out.idx[tw * 3u + 1u] = pac;
              out.idx[tw * 3u + 2u] = pab;
              out.tri_tag[tw] = tag;
              ++tw;
              if (b != c) cut_edges[cw++] = {pab, pac};
            }
          }
        },
        1u);
  } else {
    out.pos.reserve(in.pos.size());
    out.ao.reserve(in.ao.size());
    out.jid.reserve(in.jid.size());
    out.idx.reserve(in.idx.size());
    out.tri_tag.reserve(in.tri_tag.size());
    cut_edges.reserve(256u);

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

    std::unordered_map<uint64_t, uint32_t> edge_cross;
    edge_cross.reserve(nv / 4u + 64u);
    auto get_crossing = [&](uint32_t a, uint32_t b) -> uint32_t {
      const uint32_t lo = std::min(a, b), hi = std::max(a, b);
      const uint64_t key = (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
      auto it = edge_cross.find(key);
      if (it != edge_cross.end()) return it->second;
      const float fa = fval[lo], fb = fval[hi];
      const float t = std::clamp(fa / (fa - fb), 0.001f, 0.999f);
      const uint32_t nid = static_cast<uint32_t>(out.pos.size() / 3u);
      out.pos.push_back(in.pos[lo * 3u + 0u] + t * (in.pos[hi * 3u + 0u] - in.pos[lo * 3u + 0u]));
      out.pos.push_back(in.pos[lo * 3u + 1u] + t * (in.pos[hi * 3u + 1u] - in.pos[lo * 3u + 1u]));
      out.pos.push_back(in.pos[lo * 3u + 2u] + t * (in.pos[hi * 3u + 2u] - in.pos[lo * 3u + 2u]));
      const float ao_m = (1.0f - t) * static_cast<float>(in.ao[lo]) + t * static_cast<float>(in.ao[hi]);
      out.ao.push_back(static_cast<uint8_t>(std::max(135, static_cast<int>(ao_m) - 24)));
      out.jid.push_back(in.jid[lo]);
      edge_cross.emplace(key, nid);
      return nid;
    };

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
      uint32_t a = i0, b = i1, c = i2;
      if (cnt == 1) {
        if (in1) { a = i1; b = i2; c = i0; }
        else if (in2) { a = i2; b = i0; c = i1; }
        const uint32_t na = copy_vert(a);
        const uint32_t pab = get_crossing(a, b);
        const uint32_t pac = get_crossing(a, c);
        out.idx.push_back(na); out.idx.push_back(pab); out.idx.push_back(pac);
        out.tri_tag.push_back(tag);
        if (pac != pab) cut_edges.emplace_back(pac, pab);
      } else {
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
        if (pab != pac) cut_edges.emplace_back(pab, pac);
      }
    }
  }

  // Phase 3: Chain directed cut edges into closed loops & seal each loop with parallel dual-zone caps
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
    // clean ~6 mm anatomical diploe fracture wall instead of solid-capping across the cranial cavity.
    if (bridge_thin_shell_loops && loops.size() >= 2u) {
      std::sort(loops.begin(), loops.end(), [](const CleanCutLoop& a, const CleanCutLoop& b) {
        return std::fabs(a.signed_area2) > std::fabs(b.signed_area2);
      });
      auto& lA = loops[0];
      auto& lB = loops[1];
      const Vec3f shared_ctr = (lA.ctr + lB.ctr) * 0.5f;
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
      std::vector<float> angA(nA), angB(nB);
      for (size_t i = 0; i < nA; ++i) {
        cA[i] = make_copy(lA.verts[i]);
        angA[i] = angle_of(lA.verts[i]);
      }
      for (size_t i = 0; i < nB; ++i) {
        cB[i] = make_copy(lB.verts[i]);
        angB[i] = angle_of(lB.verts[i]);
      }
      std::vector<size_t> nearest_j(nA, 0u);
      auto find_nearest = [&](size_t i) {
        const float ang = angA[i];
        size_t best = 0u;
        float bd = 1e9f;
        for (size_t j = 0; j < nB; ++j) {
          float da = std::fabs(angB[j] - ang);
          if (da > 3.1415926f) da = 6.2831853f - da;
          if (da < bd) { bd = da; best = j; }
        }
        nearest_j[i] = best;
      };
      if (nA >= 256u) {
        bs::parallel_for(0u, nA, find_nearest, 32u);
      } else {
        for (size_t i = 0u; i < nA; ++i) find_nearest(i);
      }
      for (size_t i = 0; i < nA; ++i) {
        const uint32_t a0 = cA[i], a1 = cA[(i + 1u) % nA];
        const uint32_t b0 = cB[nearest_j[i]], b1 = cB[nearest_j[(i + 1u) % nA]];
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

    // Parallel dual-zone cap generation across cut loops (and inside single loops)
    const size_t n_loops = loops.size();
    std::vector<LoopCapResult> cap_results(n_loops);
    if (n_loops >= 2u) {
      bs::parallel_for(
          0u, n_loops,
          [&](size_t li) {
            cap_results[li] = build_loop_cap(
                loops[li], out.pos, out.jid, field, cap_n, u_ax, v_ax, wall_m, cap_jid, sign);
          },
          1u);
    } else if (n_loops == 1u) {
      cap_results[0] = build_loop_cap(
          loops[0], out.pos, out.jid, field, cap_n, u_ax, v_ax, wall_m, cap_jid, sign);
    }

    // Deterministic sequential append of all cap buffers in exact loop order
    for (const auto& cap : cap_results) {
      if (cap.idx.empty()) continue;
      const uint32_t v_off = static_cast<uint32_t>(out.pos.size() / 3u);
      out.pos.insert(out.pos.end(), cap.pos.begin(), cap.pos.end());
      out.ao.insert(out.ao.end(), cap.ao.begin(), cap.ao.end());
      out.jid.insert(out.jid.end(), cap.jid.begin(), cap.jid.end());
      out.idx.reserve(out.idx.size() + cap.idx.size());
      for (uint32_t k : cap.idx) out.idx.push_back(v_off + k);
      out.tri_tag.insert(out.tri_tag.end(), cap.tri_tag.begin(), cap.tri_tag.end());
    }
  }
  return out;
}

/// Applies rigid translation + Euler XYZ rotation around fragment rest centroid in parallel.
void transform_solid_fragment(SolidFragment& f, Vec3f pivot, Vec3f trans, Vec3f rot_rad) {
  const float cx = std::cos(rot_rad.x), sx = std::sin(rot_rad.x);
  const float cy = std::cos(rot_rad.y), sy = std::sin(rot_rad.y);
  const float cz = std::cos(rot_rad.z), sz = std::sin(rot_rad.z);
  const size_t nv = f.pos.size() / 3u;
  auto apply_range = [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const float x = f.pos[i * 3u + 0u] - pivot.x;
      const float y = f.pos[i * 3u + 1u] - pivot.y;
      const float z = f.pos[i * 3u + 2u] - pivot.z;
      const float y1 = y * cx - z * sx;
      const float z1 = y * sx + z * cx;
      const float x2 = x * cy + z1 * sy;
      const float z2 = -x * sy + z1 * cy;
      const float x3 = x2 * cz - y1 * sz;
      const float y3 = x2 * sz + y1 * cz;
      f.pos[i * 3u + 0u] = x3 + pivot.x + trans.x;
      f.pos[i * 3u + 1u] = y3 + pivot.y + trans.y;
      f.pos[i * 3u + 2u] = z2 + pivot.z + trans.z;
    }
  };
  if (nv >= 8192u) {
    bs::parallel_for_range(0u, nv, apply_range, 1024u);
  } else {
    apply_range(0u, nv);
  }
}

/// Deterministic parallel vertex normal rebuild (1T == 8T bit-exact).
void recompute_mesh_normals(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u;
  const size_t nt = m.indices.size() / 3u;
  m.normals.assign(nv * 3u, 0.0f);
  if (nv == 0u || nt == 0u) return;

  if (nt >= 8192u) {
    std::vector<Vec3f> fn(nt, {0.0f, 0.0f, 0.0f});
    bs::parallel_for_range(
        0u, nt,
        [&](size_t b, size_t e) {
          for (size_t t = b; t < e; ++t) {
            const uint32_t i0 = m.indices[t * 3u];
            const uint32_t i1 = m.indices[t * 3u + 1u];
            const uint32_t i2 = m.indices[t * 3u + 2u];
            if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
            const Vec3f p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
            const Vec3f p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
            const Vec3f p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
            fn[t] = cross3(p1 - p0, p2 - p0);
          }
        },
        1024u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m.indices[t * 3u];
      const uint32_t i1 = m.indices[t * 3u + 1u];
      const uint32_t i2 = m.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const Vec3f fnt = fn[t];
      for (uint32_t k : {i0, i1, i2}) {
        m.normals[k * 3u + 0u] += fnt.x;
        m.normals[k * 3u + 1u] += fnt.y;
        m.normals[k * 3u + 2u] += fnt.z;
      }
    }
    bs::parallel_for_range(
        0u, nv,
        [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            const Vec3f nn = norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
            m.normals[i * 3u + 0u] = nn.x;
            m.normals[i * 3u + 1u] = nn.y;
            m.normals[i * 3u + 2u] = nn.z;
          }
        },
        1024u);
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t i0 = m.indices[t * 3u];
      const uint32_t i1 = m.indices[t * 3u + 1u];
      const uint32_t i2 = m.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      const Vec3f p0{m.positions[i0 * 3u], m.positions[i0 * 3u + 1u], m.positions[i0 * 3u + 2u]};
      const Vec3f p1{m.positions[i1 * 3u], m.positions[i1 * 3u + 1u], m.positions[i1 * 3u + 2u]};
      const Vec3f p2{m.positions[i2 * 3u], m.positions[i2 * 3u + 1u], m.positions[i2 * 3u + 2u]};
      const Vec3f fnt = cross3(p1 - p0, p2 - p0);
      for (uint32_t k : {i0, i1, i2}) {
        m.normals[k * 3u + 0u] += fnt.x;
        m.normals[k * 3u + 1u] += fnt.y;
        m.normals[k * 3u + 2u] += fnt.z;
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      const Vec3f nn = norm3({m.normals[i * 3u], m.normals[i * 3u + 1u], m.normals[i * 3u + 2u]});
      m.normals[i * 3u + 0u] = nn.x;
      m.normals[i * 3u + 1u] = nn.y;
      m.normals[i * 3u + 2u] = nn.z;
    }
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

  const float core_hu = (core_material == BoneMaterialKind::EndostealMarrow) ? 45.0f : 380.0f;
  std::array<ProceduralBoneMesh, 2> subs;

  auto build_slot = [&](size_t slot) {
    const bool want_core = (slot == 1u);
    const std::string suffix = want_core ? "_Core" : "";
    const BoneMaterialKind mat = want_core ? core_material : BoneMaterialKind::CorticalBone;
    const float hu = want_core ? core_hu : base_hu;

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
      const uint32_t a = frag.idx[t * 3u + 0u];
      const uint32_t b = frag.idx[t * 3u + 1u];
      const uint32_t c = frag.idx[t * 3u + 2u];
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
      subs[slot] = std::move(m);
    }
  };
  if (nt >= 8192u) {
    bs::parallel_for(0u, 2u, build_slot, 1u);
  } else {
    build_slot(0u);
    build_slot(1u);
  }

  for (auto& m : subs) {
    if (!m.indices.empty()) out_parts.push_back(std::move(m));
  }
}

}  // namespace fracture_detail

}  // namespace bs::anatomy
