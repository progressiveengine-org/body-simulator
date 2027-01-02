// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 3: 8 Couinaud Liver Segments, Gallbladder, Biliary Tree, Portal/Hepatic Vessels, Pancreas & Spleen.
 */
#include "anatomy/visceral_organ_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/viscera/viscera_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace viscera_detail;

namespace {

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline uint64_t uedge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(a < b ? a : b) << 32u) | static_cast<uint64_t>(a < b ? b : a);
}
inline uint64_t dedge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
}

/// Deterministically strips exact duplicate opposite-wound sliver triangle pairs {(a,b,c),(a,c,b)}
/// strictly from static atlas topology (morph=1 invariant) without ever creating an open edge.
void strip_back_to_back_tris_det(std::vector<uint32_t>& tris) {
  const size_t nt = tris.size() / 3u;
  if (nt < 2u) return;
  std::unordered_map<uint64_t, uint32_t> ecnt;
  ecnt.reserve(nt * 2u);
  struct TriKey {
    uint32_t v0, v1, v2;
    bool operator==(const TriKey& o) const noexcept { return v0 == o.v0 && v1 == o.v1 && v2 == o.v2; }
  };
  struct TriHash {
    size_t operator()(const TriKey& k) const noexcept {
      return (static_cast<size_t>(k.v0) * 73856093u) ^ (static_cast<size_t>(k.v1) * 19349663u) ^
             (static_cast<size_t>(k.v2) * 83492791u);
    }
  };
  std::unordered_map<TriKey, std::pair<std::vector<size_t>, std::vector<size_t>>, TriHash> tmap;
  tmap.reserve(nt);
  for (size_t t = 0u; t < nt; ++t) {
    uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
    if (a == b || b == c || a == c) continue;
    ++ecnt[uedge_key(a, b)]; ++ecnt[uedge_key(b, c)]; ++ecnt[uedge_key(c, a)];
    uint32_t v[3] = {a, b, c};
    int swaps = 0;
    if (v[0] > v[1]) { std::swap(v[0], v[1]); ++swaps; }
    if (v[1] > v[2]) { std::swap(v[1], v[2]); ++swaps; }
    if (v[0] > v[1]) { std::swap(v[0], v[1]); ++swaps; }
    auto& pr = tmap[{v[0], v[1], v[2]}];
    ((swaps & 1) ? pr.second : pr.first).push_back(t);
  }
  std::vector<uint8_t> drop(nt, 0u);
  size_t dropped = 0u;
  for (const auto& [tk, pr] : tmap) {
    const size_t pairs = std::min(pr.first.size(), pr.second.size());
    if (pairs == 0u) continue;
    auto& c0 = ecnt[uedge_key(tk.v0, tk.v1)];
    auto& c1 = ecnt[uedge_key(tk.v1, tk.v2)];
    auto& c2 = ecnt[uedge_key(tk.v2, tk.v0)];
    for (size_t p = 0u; p < pairs; ++p) {
      if (c0 == 3u || c1 == 3u || c2 == 3u || c0 < 2u || c1 < 2u || c2 < 2u) break;
      drop[pr.first[p]] = 1u;
      drop[pr.second[p]] = 1u;
      c0 -= 2u; c1 -= 2u; c2 -= 2u;
      dropped += 2u;
    }
  }
  if (dropped == 0u) return;
  std::vector<uint32_t> out;
  out.reserve((nt - dropped) * 3u);
  for (size_t t = 0u; t < nt; ++t) {
    if (!drop[t]) out.insert(out.end(), {tris[t * 3u], tris[t * 3u + 1u], tris[t * 3u + 2u]});
  }
  tris.swap(out);
}

struct CsrAdjacency {
  std::vector<uint32_t> off, nbrs;

  void build(size_t nv, const std::vector<uint32_t>& tris) {
    off.assign(nv + 1u, 0u);
    nbrs.clear();
    if (nv == 0u || tris.size() < 3u) return;
    for (size_t ti = 0u; ti + 2u < tris.size(); ti += 3u) {
      const uint32_t a = tris[ti], b = tris[ti + 1u], c = tris[ti + 2u];
      if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
        off[a + 1u] += 2u; off[b + 1u] += 2u; off[c + 1u] += 2u;
      }
    }
    for (size_t i = 0u; i < nv; ++i) off[i + 1u] += off[i];
    nbrs.resize(off[nv]);
    std::vector<uint32_t> cur = off;
    for (size_t ti = 0u; ti + 2u < tris.size(); ti += 3u) {
      const uint32_t a = tris[ti], b = tris[ti + 1u], c = tris[ti + 2u];
      if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
        nbrs[cur[a]++] = b; nbrs[cur[a]++] = c;
        nbrs[cur[b]++] = a; nbrs[cur[b]++] = c;
        nbrs[cur[c]++] = a; nbrs[cur[c]++] = b;
      }
    }
  }
};

/// Parallel-built L1-cache-resident deterministic CSR 3D spatial grid for O(1) thoracoabdominal bone queries.
struct FastBoneGrid {
  float cell = 0.018f;
  float inv_cell = 1.0f / 0.018f;
  V3 bmin{}, bmax{};
  int nx = 0, ny = 0, nz = 0;
  std::vector<BoneSpatialHash::Sample> samples;
  std::vector<uint32_t> cell_off, cell_items;

  void build(const ProceduralSkeleton& sk) {
    samples.clear(); cell_off.clear(); cell_items.clear();
    std::vector<size_t> bone_parts;
    for (size_t pi = 0u; pi < sk.parts.size(); ++pi) {
      if (is_thoracic_bone_part(sk.parts[pi].name)) bone_parts.push_back(pi);
    }
    if (bone_parts.empty()) return;

    std::vector<size_t> part_off(bone_parts.size() + 1u, 0u);
    for (size_t bi = 0u; bi < bone_parts.size(); ++bi) {
      const size_t nv = sk.parts[bone_parts[bi]].positions.size() / 3u;
      const size_t step = (nv > 4000u) ? 2u : 1u;
      part_off[bi + 1u] = part_off[bi] + (nv > 0u ? ((nv + step - 1u) / step) : 0u);
    }
    const size_t total = part_off.back();
    if (total == 0u) return;
    samples.resize(total);
    std::vector<V3> p_min(bone_parts.size(), {1e9f, 1e9f, 1e9f});
    std::vector<V3> p_max(bone_parts.size(), {-1e9f, -1e9f, -1e9f});
    bs::parallel_for(0u, bone_parts.size(), [&](size_t bi) {
      const size_t pi = bone_parts[bi];
      const auto& pt = sk.parts[pi];
      const size_t nv = pt.positions.size() / 3u;
      if (nv == 0u) return;
      const size_t step = (nv > 4000u) ? 2u : 1u;
      const bool has_n = (pt.normals.size() == nv * 3u);
      V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
      size_t dst_i = part_off[bi];
      for (size_t i = 0u; i < nv; i += step) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const V3 n = has_n ? V3{pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]}
                           : V3{0.0f, 0.0f, 1.0f};
        samples[dst_i++] = {p, norm3(n), static_cast<uint16_t>(pi)};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
      }
      p_min[bi] = mn; p_max[bi] = mx;
    });
    bmin = {1e9f, 1e9f, 1e9f}; bmax = {-1e9f, -1e9f, -1e9f};
    for (size_t bi = 0u; bi < bone_parts.size(); ++bi) {
      bmin.x = std::min(bmin.x, p_min[bi].x); bmin.y = std::min(bmin.y, p_min[bi].y); bmin.z = std::min(bmin.z, p_min[bi].z);
      bmax.x = std::max(bmax.x, p_max[bi].x); bmax.y = std::max(bmax.y, p_max[bi].y); bmax.z = std::max(bmax.z, p_max[bi].z);
    }
    inv_cell = 1.0f / cell;
    nx = std::clamp(static_cast<int>(std::floor((bmax.x - bmin.x) * inv_cell)) + 1, 1, 96);
    ny = std::clamp(static_cast<int>(std::floor((bmax.y - bmin.y) * inv_cell)) + 1, 1, 128);
    nz = std::clamp(static_cast<int>(std::floor((bmax.z - bmin.z) * inv_cell)) + 1, 1, 96);
    const size_t ncells = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
    cell_off.assign(ncells + 1u, 0u);
    std::vector<uint32_t> s_cell(samples.size(), 0u);
    bs::parallel_for_range(0u, samples.size(), [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const auto& p = samples[i].pos;
        const int ix = std::clamp(static_cast<int>(std::floor((p.x - bmin.x) * inv_cell)), 0, nx - 1);
        const int iy = std::clamp(static_cast<int>(std::floor((p.y - bmin.y) * inv_cell)), 0, ny - 1);
        const int iz = std::clamp(static_cast<int>(std::floor((p.z - bmin.z) * inv_cell)), 0, nz - 1);
        s_cell[i] = static_cast<uint32_t>((ix * ny + iy) * nz + iz);
      }
    }, 1024u);
    for (size_t i = 0u; i < samples.size(); ++i) ++cell_off[s_cell[i] + 1u];
    for (size_t c = 0u; c < ncells; ++c) cell_off[c + 1u] += cell_off[c];
    cell_items.resize(samples.size());
    std::vector<uint32_t> cur = cell_off;
    for (size_t i = 0u; i < samples.size(); ++i) cell_items[cur[s_cell[i]]++] = static_cast<uint32_t>(i);
  }

  bool nearest(const V3& q, float max_r, BoneSpatialHash::Sample& out_s, float& out_d) const {
    if (samples.empty() || q.x < bmin.x - max_r || q.x > bmax.x + max_r ||
        q.y < bmin.y - max_r || q.y > bmax.y + max_r || q.z < bmin.z - max_r || q.z > bmax.z + max_r) {
      return false;
    }
    const int x0 = std::clamp(static_cast<int>(std::floor((q.x - max_r - bmin.x) * inv_cell)), 0, nx - 1);
    const int x1 = std::clamp(static_cast<int>(std::floor((q.x + max_r - bmin.x) * inv_cell)), 0, nx - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor((q.y - max_r - bmin.y) * inv_cell)), 0, ny - 1);
    const int y1 = std::clamp(static_cast<int>(std::floor((q.y + max_r - bmin.y) * inv_cell)), 0, ny - 1);
    const int z0 = std::clamp(static_cast<int>(std::floor((q.z - max_r - bmin.z) * inv_cell)), 0, nz - 1);
    const int z1 = std::clamp(static_cast<int>(std::floor((q.z + max_r - bmin.z) * inv_cell)), 0, nz - 1);
    float best2 = max_r * max_r;
    uint32_t bid = UINT32_MAX;
    for (int ix = x0; ix <= x1; ++ix) {
      for (int iy = y0; iy <= y1; ++iy) {
        const int base = (ix * ny + iy) * nz;
        for (int iz = z0; iz <= z1; ++iz) {
          const uint32_t cid = static_cast<uint32_t>(base + iz);
          for (uint32_t k = cell_off[cid], e = cell_off[cid + 1u]; k < e; ++k) {
            const uint32_t id = cell_items[k];
            const V3& sp = samples[id].pos;
            const float dx = sp.x - q.x, dy = sp.y - q.y, dz = sp.z - q.z;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best2) { best2 = d2; bid = id; }
          }
        }
      }
    }
    if (bid == UINT32_MAX) return false;
    out_s = samples[bid];
    out_d = std::sqrt(best2);
    return true;
  }
};

struct PreparedHepSubmesh {
  std::vector<V3> pts, nrm;
  std::vector<uint32_t> tris;
  std::vector<uint8_t> mat, ao, ja, jb;
  std::vector<float> wa;
  int dst_group = -1;  // 0=liver, 1=gb_bile, 2=vessels, 3=pancreas, 4=spleen
  bool active = false;
};

/// Computes deterministic area-weighted smooth vertex normals (1T vs 8T bit-for-bit identical).
std::vector<V3> compute_smooth_normals_det(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  std::vector<V3> nrm(nv, {0.0f, 0.0f, 0.0f});
  if (nv < 3u || nt == 0u) return nrm;
  if (nt >= 1200u) {
    std::vector<V3> fcr(nt, {0.0f, 0.0f, 0.0f});
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
        if (a < nv && bb < nv && c < nv) fcr[t] = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
      }
    }, 128u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a < nv && bb < nv && c < nv) {
        nrm[a] = nrm[a] + fcr[t]; nrm[bb] = nrm[bb] + fcr[t]; nrm[c] = nrm[c] + fcr[t];
      }
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) nrm[i] = norm3(nrm[i]);
    }, 256u);
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a < nv && bb < nv && c < nv) {
        const V3 cr = cross3(pts[bb] - pts[a], pts[c] - pts[a]);
        nrm[a] = nrm[a] + cr; nrm[bb] = nrm[bb] + cr; nrm[c] = nrm[c] + cr;
      }
    }
    for (size_t i = 0u; i < nv; ++i) nrm[i] = norm3(nrm[i]);
  }
  return nrm;
}

void smooth_normals_crease_preserving(
    std::vector<V3>& nrm, const CsrAdjacency& adj, int iters, float cos_thresh, float blend) {
  const size_t nv = nrm.size();
  if (nv < 3u || adj.off.size() != nv + 1u) return;
  std::vector<V3> tmp(nv);
  for (int it = 0; it < iters; ++it) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const V3 n0 = nrm[i];
        const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
        if (nb1 <= nb0) { tmp[i] = n0; continue; }
        V3 acc{}; float wt = 0.0f;
        for (uint32_t k = nb0; k < nb1; ++k) {
          const V3 nn = nrm[adj.nbrs[k]];
          const float c = dot3(n0, nn);
          if (c > cos_thresh) { acc = acc + nn * c; wt += c; }
        }
        tmp[i] = (wt > 1e-4f) ? norm3(n0 * (1.0f - blend) + norm3(acc * (1.0f / wt)) * blend) : n0;
      }
    }, 256u);
    nrm.swap(tmp);
  }
}

void append_prepared_hep(MeshAccum& dst, const PreparedHepSubmesh& sub) {
  const size_t nv = sub.pts.size();
  if (nv < 3u || sub.tris.size() < 3u) return;
  auto& m = dst.mesh;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.reserve(m.positions.size() + nv * 3u);
  m.normals.reserve(m.normals.size() + nv * 3u);
  m.vertex_ao.reserve(m.vertex_ao.size() + nv);
  m.vertex_material.reserve(m.vertex_material.size() + nv);
  m.vertex_joint_id.reserve(m.vertex_joint_id.size() + nv);
  m.vertex_joint_id_b.reserve(m.vertex_joint_id_b.size() + nv);
  m.vertex_joint_w_a.reserve(m.vertex_joint_w_a.size() + nv);
  for (size_t i = 0u; i < nv; ++i) {
    const V3& p = sub.pts[i];
    const V3& n = (i < sub.nrm.size()) ? sub.nrm[i] : V3{0.0f, 1.0f, 0.0f};
    m.positions.insert(m.positions.end(), {p.x, p.y, p.z});
    m.normals.insert(m.normals.end(), {n.x, n.y, n.z});
    m.vertex_ao.push_back((i < sub.ao.size()) ? sub.ao[i] : 220u);
    m.vertex_material.push_back((i < sub.mat.size()) ? sub.mat[i] : static_cast<uint8_t>(m.material));
    m.vertex_joint_id.push_back((i < sub.ja.size()) ? sub.ja[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_id_b.push_back((i < sub.jb.size()) ? sub.jb[i] : static_cast<uint8_t>(RigJointId::Lumbar));
    m.vertex_joint_w_a.push_back((i < sub.wa.size()) ? sub.wa[i] : 0.7f);
  }
  m.indices.reserve(m.indices.size() + sub.tris.size());
  for (size_t i = 0u; i + 2u < sub.tris.size(); i += 3u) {
    const uint32_t a = sub.tris[i], b = sub.tris[i + 1u], c = sub.tris[i + 2u];
    if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
      m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
    }
  }
}

/// Deterministically seals every closed open-edge boundary loop so open_edges == 0 with morph=1 fixed topology!
void cap_open_boundary_loops_det(
    std::vector<V3>& pts, std::vector<uint32_t>& tris,
    std::vector<uint8_t>& mat, std::vector<uint8_t>& ao,
    std::vector<uint8_t>& ja, std::vector<uint8_t>& jb, std::vector<float>& wa) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  if (nv < 3u || nt == 0u) return;
  std::unordered_map<uint64_t, uint32_t> dcnt;
  dcnt.reserve(nt * 3u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
    if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
      ++dcnt[dedge_key(a, b)]; ++dcnt[dedge_key(b, c)]; ++dcnt[dedge_key(c, a)];
    }
  }
  std::vector<std::pair<uint32_t, uint32_t>> open_edges;
  for (const auto& [k, cnt] : dcnt) {
    if (cnt != 1u) continue;
    const uint32_t u = static_cast<uint32_t>(k >> 32u), v = static_cast<uint32_t>(k & 0xFFFFFFFFu);
    if (dcnt.find(dedge_key(v, u)) == dcnt.end()) open_edges.emplace_back(u, v);
  }
  if (open_edges.empty()) return;

  std::sort(open_edges.begin(), open_edges.end());
  std::unordered_map<uint32_t, std::vector<size_t>> out_map;
  for (size_t ei = 0u; ei < open_edges.size(); ++ei) out_map[open_edges[ei].first].push_back(ei);
  std::vector<uint8_t> used(open_edges.size(), 0u);
  for (size_t ei = 0u; ei < open_edges.size(); ++ei) {
    if (used[ei]) continue;
    std::vector<std::pair<uint32_t, uint32_t>> loop_edges;
    const uint32_t start_u = open_edges[ei].first;
    size_t cur_ei = ei;
    bool closed = false;
    for (size_t step = 0u; step < open_edges.size(); ++step) {
      used[cur_ei] = 1u;
      const auto [u, v] = open_edges[cur_ei];
      loop_edges.emplace_back(u, v);
      if (v == start_u) { closed = true; break; }
      auto it = out_map.find(v);
      if (it == out_map.end()) break;
      size_t nxt_ei = open_edges.size();
      for (size_t cand : it->second) if (!used[cand]) { nxt_ei = cand; break; }
      if (nxt_ei == open_edges.size()) break;
      cur_ei = nxt_ei;
    }
    if (!closed || loop_edges.size() < 3u) continue;
    V3 ctr{}; float w_sum = 0.0f;
    for (const auto& [u, v] : loop_edges) { (void)v; ctr = ctr + pts[u]; w_sum += (u < wa.size()) ? wa[u] : 0.7f; }
    const float inv_n = 1.0f / static_cast<float>(loop_edges.size());
    const uint32_t ref_v = loop_edges[0].first, cid = static_cast<uint32_t>(pts.size());
    pts.push_back(ctr * inv_n);
    mat.push_back((ref_v < mat.size()) ? mat[ref_v] : 0u);
    ao.push_back((ref_v < ao.size()) ? ao[ref_v] : 200u);
    ja.push_back((ref_v < ja.size()) ? ja[ref_v] : static_cast<uint8_t>(RigJointId::Thorax));
    jb.push_back((ref_v < jb.size()) ? jb[ref_v] : static_cast<uint8_t>(RigJointId::Lumbar));
    wa.push_back(w_sum * inv_n);
    for (const auto& [u, v] : loop_edges) tris.insert(tris.end(), {cid, v, u});
  }
}

/// Deterministic topological winding alignment (morph=1 static) + post-clearance zero-inversion unfolding (inv -> 0!)
/// with live bone & diaphragm clearance guards so no unfolded vertex ever pierces ribs, spine, or diaphragm.
void repair_manifold_and_unfold_det(
    std::vector<V3>& pts, std::vector<uint32_t>& tris, const std::vector<float>& ref_pos_female,
    const CsrAdjacency& adj, int max_unfold_passes, float max_shift_m,
    const FastBoneGrid* bone_grid, const ProceduralSkeleton& skel, const V3& abd_ctr,
    bool is_vessel, float clr_m, const LiveDiaphCeiling* diaph_ceil) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  if (nv < 4u || nt < 4u) return;

  struct EAdj { uint32_t t0 = UINT32_MAX, t1 = UINT32_MAX; uint8_t d0 = 0u, d1 = 0u; uint32_t cnt = 0u; };
  std::unordered_map<uint64_t, EAdj> emap;
  emap.reserve(nt * 2u);
  for (uint32_t t = 0u; t < static_cast<uint32_t>(nt); ++t) {
    const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    for (auto [u, v] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{a, b}, {b, c}, {c, a}}}) {
      auto& ea = emap[uedge_key(u, v)];
      ++ea.cnt;
      const uint8_t dir = (u < v) ? 1u : 0u;
      if (ea.cnt == 1u) { ea.t0 = t; ea.d0 = dir; }
      else if (ea.cnt == 2u) { ea.t1 = t; ea.d1 = dir; }
    }
  }
  std::vector<std::array<uint32_t, 3>> nbr_t(nt, {UINT32_MAX, UINT32_MAX, UINT32_MAX});
  std::vector<std::array<uint8_t, 3>> nbr_same(nt, {0u, 0u, 0u});
  std::vector<uint8_t> nbr_cnt(nt, 0u);
  bool has_conflict = false;
  for (const auto& [ek, ea] : emap) {
    (void)ek;
    if (ea.cnt != 2u) continue;
    const uint8_t same = (ea.d0 == ea.d1) ? 1u : 0u;
    if (same) has_conflict = true;
    if (nbr_cnt[ea.t0] < 3u) { const uint8_t k = nbr_cnt[ea.t0]++; nbr_t[ea.t0][k] = ea.t1; nbr_same[ea.t0][k] = same; }
    if (nbr_cnt[ea.t1] < 3u) { const uint8_t k = nbr_cnt[ea.t1]++; nbr_t[ea.t1][k] = ea.t0; nbr_same[ea.t1][k] = same; }
  }
  if (has_conflict) {
    std::vector<int8_t> vis(nt, 0);
    std::vector<uint32_t> comp;
    std::queue<uint32_t> q;
    const size_t ref_nv = ref_pos_female.size() / 3u;
    auto ref_p = [&](uint32_t idx) -> V3 {
      return (idx < ref_nv) ? V3{ref_pos_female[idx * 3u], ref_pos_female[idx * 3u + 1u], ref_pos_female[idx * 3u + 2u]}
                            : pts[idx];
    };
    for (uint32_t s = 0u; s < static_cast<uint32_t>(nt); ++s) {
      if (vis[s] != 0) continue;
      comp.clear(); vis[s] = 1; q.push(s);
      while (!q.empty()) {
        const uint32_t u = q.front(); q.pop(); comp.push_back(u);
        for (uint8_t k = 0u; k < nbr_cnt[u]; ++k) {
          const uint32_t v = nbr_t[u][k];
          if (vis[v] == 0) { vis[v] = nbr_same[u][k] ? static_cast<int8_t>(-vis[u]) : vis[u]; q.push(v); }
        }
      }
      double v6 = 0.0;
      for (uint32_t ti : comp) {
        uint32_t a = tris[ti * 3u], b = tris[ti * 3u + 1u], c = tris[ti * 3u + 2u];
        if (vis[ti] < 0) std::swap(b, c);
        if (a < nv && b < nv && c < nv) v6 += static_cast<double>(dot3(ref_p(a), cross3(ref_p(b), ref_p(c))));
      }
      const bool invert_all = (v6 < 0.0);
      for (uint32_t ti : comp) if ((vis[ti] < 0) ^ invert_all) std::swap(tris[ti * 3u + 1u], tris[ti * 3u + 2u]);
    }
  }

  if (max_unfold_passes <= 0 || adj.off.size() != nv + 1u) return;
  const std::vector<V3> pts_init = pts;
  std::vector<V3> fnu(nt), fn(nt), vn(nv);
  std::vector<uint8_t> bad_v(nv), ring_v(nv);
  for (int pass = 0; pass < max_unfold_passes; ++pass) {
    std::fill(vn.begin(), vn.end(), V3{});
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      fn[t] = cr;
      const float l = len3(cr);
      fnu[t] = (l > 1e-12f) ? (cr * (1.0f / l)) : V3{};
      vn[a] = vn[a] + cr; vn[b] = vn[b] + cr; vn[c] = vn[c] + cr;
    }
    std::fill(bad_v.begin(), bad_v.end(), 0u);
    size_t inv_cnt = 0u;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      bool bad = (dot3(fn[t], vn[a] + vn[b] + vn[c]) < 0.0f);
      if (!bad && nbr_cnt[t] > 0u) {
        V3 an{};
        for (uint8_t k = 0u; k < nbr_cnt[t]; ++k) an = an + fnu[nbr_t[t][k]];
        const float al = len3(an);
        if (al > 1e-6f && dot3(fnu[t], an * (1.0f / al)) < -0.04f) bad = true;
      }
      if (bad) { ++inv_cnt; bad_v[a] = bad_v[b] = bad_v[c] = 1u; }
    }
    if (inv_cnt == 0u) break;
    // Expand gently by 1-ring so steep pinch collars release cleanly to inv == 0
    ring_v = bad_v;
    for (size_t i = 0u; i < nv; ++i) {
      if (!bad_v[i]) continue;
      for (uint32_t k = adj.off[i]; k < adj.off[i + 1u]; ++k) ring_v[adj.nbrs[k]] = 1u;
    }
    for (size_t i = 0u; i < nv; ++i) {
      if (!ring_v[i]) continue;
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (nb1 <= nb0) continue;
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      const float lam = bad_v[i] ? 0.48f : 0.24f;
      V3 np = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * lam;
      const float cap = bad_v[i] ? max_shift_m : (max_shift_m * 0.55f);
      const V3 d = np - pts_init[i];
      const float dl = len3(d);
      if (dl > cap) np = pts_init[i] + d * (cap / dl);
      bool accept = true;
      if (bone_grid && !bone_grid->samples.empty()) {
        for (int bp = 0; bp < 4; ++bp) {
          BoneSpatialHash::Sample bs{}; float bd = 0.0f;
          if (!bone_grid->nearest(np, 0.015f, bs, bd)) break;
          const std::string& bn = skel.parts[bs.part_idx].name;
          const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                 std::isdigit(static_cast<unsigned char>(bn[1])));
          const V3 pdir = (is_vessel || is_spine) ? bs.norm : norm3(V3{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f} - bs.pos);
          const float sd = dot3(np - bs.pos, pdir);
          if (sd >= clr_m) break;
          np = np + pdir * std::min(0.012f, clr_m - sd);
        }
        BoneSpatialHash::Sample bs{}; float bd = 0.0f;
        if (bone_grid->nearest(np, 0.014f, bs, bd)) {
          const std::string& bn = skel.parts[bs.part_idx].name;
          const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                 std::isdigit(static_cast<unsigned char>(bn[1])));
          const V3 pdir = (is_vessel || is_spine) ? bs.norm : norm3(V3{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f} - bs.pos);
          if (dot3(np - bs.pos, pdir) < clr_m - 0.0006f) accept = false;
        }
      }
      if (accept && diaph_ceil && diaph_ceil->valid) {
        const float y_lim = diaph_ceil->eval(np.x, np.z) - 0.0018f;
        if (np.y > y_lim) np.y = y_lim;
      }
      if (accept) pts[i] = np;
    }
  }
}

/// Refines liver/gallbladder/pancreas/spleen surface fidelity while preserving crisp anatomical margins.
void refine_hepatobiliary_margins(
    std::vector<V3>& pts, const CsrAdjacency& adj, const std::vector<uint32_t>& tris, bool is_liver, bool is_spleen) {
  const size_t nv = pts.size();
  if (nv < 24u || adj.off.size() != nv + 1u) return;
  const std::vector<V3> nrm = compute_smooth_normals_det(pts, tris);
  float ymin = 1e9f, ymax = -1e9f;
  for (const auto& p : pts) { ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y); }
  const float yspan = std::max(0.02f, ymax - ymin);

  std::vector<float> smooth_w(nv, 0.55f);
  for (size_t i = 0u; i < nv; ++i) {
    const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
    if (nb1 <= nb0) { smooth_w[i] = 0.0f; continue; }
    V3 avg{};
    for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
    const float ridge = std::max(0.0f, -dot3(avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i], nrm[i]));
    float w = 0.72f * (1.0f - 0.78f * smoothstep01(0.0005f, 0.0022f, ridge));
    if (is_liver) {
      const float inf_margin = smoothstep01(0.32f, 0.04f, (pts[i].y - ymin) / yspan) * smoothstep01(0.0003f, 0.0014f, ridge);
      w *= (1.0f - 0.75f * inf_margin);
    } else if (is_spleen) {
      w *= 0.85f;
    }
    smooth_w[i] = std::clamp(w, 0.10f, 0.85f);
  }
  std::vector<V3> tmp(nv);
  constexpr float kStep[4] = {0.24f, -0.234f, 0.20f, -0.195f};
  for (float lam : kStep) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (nb1 <= nb0 || smooth_w[i] <= 1e-4f) { tmp[i] = pts[i]; continue; }
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      tmp[i] = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * (lam * smooth_w[i]);
    }
    pts.swap(tmp);
  }
}

/// Builds a closed watertight 3D Falciform Ligament fold + rounded Ligamentum Teres cord (open_edges==0, inv==0, morph=1!).
PreparedHepSubmesh build_watertight_falciform_ligament(
    const std::vector<V3>& liver_surf_pts, const V3& liver_ctr, const LiveDiaphCeiling& diaph_ceil) {
  PreparedHepSubmesh sub{};
  if (liver_surf_pts.empty()) return sub;

  const float x_umb = -0.002f;
  float y_mn = 1e9f, y_mx = -1e9f;
  for (const auto& p : liver_surf_pts) {
    if (std::fabs(p.x - x_umb) < 0.015f && p.z > liver_ctr.z) {
      y_mn = std::min(y_mn, p.y); y_mx = std::max(y_mx, p.y);
    }
  }
  if (y_mx <= y_mn + 0.03f) { y_mn = liver_ctr.y - 0.055f; y_mx = liver_ctr.y + 0.055f; }
  // Cap upper vertical span strictly below diaphragm dome BEFORE generating rings so top dome cap NEVER flattens!
  if (diaph_ceil.valid) {
    const float ceil_y = diaph_ceil.eval(x_umb, liver_ctr.z + 0.042f) - 0.0065f;
    y_mx = std::min(y_mx, std::max(y_mn + 0.032f, ceil_y));
  }

  constexpr int kNU = 18, kNV = 12, kRings = kNU + 2;
  std::vector<V3> spine_pts(kNU);
  for (int iu = 0; iu < kNU; ++iu) {
    const float u = static_cast<float>(iu) / static_cast<float>(kNU - 1);
    const float yk = y_mn + (y_mx - y_mn) * (0.04f + 0.88f * u);
    float z_front = -1e9f;
    for (const auto& p : liver_surf_pts) {
      if (std::fabs(p.y - yk) < 0.009f && std::fabs(p.x - x_umb) < 0.014f) z_front = std::max(z_front, p.z);
    }
    if (z_front < -100.0f) z_front = liver_ctr.z + 0.042f;
    spine_pts[iu] = {x_umb + 0.0018f * std::sin(u * 2.4f), yk, z_front + 0.0004f};
  }
  for (int sm = 0; sm < 2; ++sm) {
    auto nxt = spine_pts;
    for (int iu = 1; iu + 1 < kNU; ++iu) {
      nxt[iu].z = 0.25f * spine_pts[iu - 1].z + 0.50f * spine_pts[iu].z + 0.25f * spine_pts[iu + 1].z;
    }
    spine_pts.swap(nxt);
  }

  sub.pts.reserve(static_cast<size_t>(kRings * kNV + 2));
  const float dy_step = (y_mx - y_mn) * (0.88f / static_cast<float>(kNU - 1));
  auto emit_ring = [&](int iu, float y_off, float scale_xy, float z_bias) {
    const float u = static_cast<float>(iu) / static_cast<float>(kNU - 1);
    const float env = std::sin(std::clamp(u * 0.90f + 0.10f, 0.0f, 1.0f) * kPi);
    const float depth = (0.0042f + 0.0056f * env) * (1.0f - 0.35f * u) * scale_xy;
    const float half_t = ((iu <= 3) ? 0.0030f : 0.0020f) * scale_xy;
    const float back_d = 0.0018f * scale_xy;
    for (int iv = 0; iv < kNV; ++iv) {
      const float ang = (2.0f * kPi * static_cast<float>(iv)) / static_cast<float>(kNV);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const float sx = ca * half_t * ((sa >= 0.0f) ? (1.0f - 0.18f * sa) : 0.92f);
      const float sz = ((sa >= 0.0f) ? (sa * depth) : (sa * back_d)) + z_bias;
      sub.pts.push_back({spine_pts[iu].x + sx, spine_pts[iu].y + y_off, spine_pts[iu].z + sz});
    }
  };
  emit_ring(0, -dy_step * 0.32f, 0.62f, 0.0002f);
  for (int iu = 0; iu < kNU; ++iu) emit_ring(iu, 0.0f, 1.0f, 0.0f);
  emit_ring(kNU - 1, dy_step * 0.32f, 0.58f, 0.0f);

  sub.tris.reserve(static_cast<size_t>((kRings - 1) * kNV * 6 + kNV * 6));
  for (int ir = 0; ir + 1 < kRings; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * kNV), rB = static_cast<uint32_t>((ir + 1) * kNV);
    for (int iv = 0; iv < kNV; ++iv) {
      const uint32_t iu_v = static_cast<uint32_t>(iv), in_v = static_cast<uint32_t>((iv + 1) % kNV);
      sub.tris.insert(sub.tris.end(), {rA + iu_v, rB + iu_v, rB + in_v, rA + iu_v, rB + in_v, rA + in_v});
    }
  }
  const uint32_t p_bot = static_cast<uint32_t>(sub.pts.size());
  sub.pts.push_back({spine_pts.front().x, spine_pts.front().y - dy_step * 0.52f, spine_pts.front().z + 0.0008f});
  const uint32_t p_top = static_cast<uint32_t>(sub.pts.size());
  sub.pts.push_back({spine_pts.back().x, spine_pts.back().y + dy_step * 0.50f, spine_pts.back().z + 0.0006f});
  const uint32_t last_r = static_cast<uint32_t>((kRings - 1) * kNV);
  for (int iv = 0; iv < kNV; ++iv) {
    const uint32_t iu_v = static_cast<uint32_t>(iv), in_v = static_cast<uint32_t>((iv + 1) % kNV);
    sub.tris.insert(sub.tris.end(), {p_bot, iu_v, in_v, p_top, last_r + in_v, last_r + iu_v});
  }
  // If any vertex still approaches diaphragm dome, rigidly translate the whole fold down slightly (zero distortion!)
  if (diaph_ceil.valid) {
    float max_over = 0.0f;
    for (const auto& p : sub.pts) max_over = std::max(max_over, p.y - (diaph_ceil.eval(p.x, p.z) - 0.0022f));
    if (max_over > 0.0f) for (auto& p : sub.pts) p.y -= max_over;
  }

  const size_t nv = sub.pts.size();
  sub.nrm = compute_smooth_normals_det(sub.pts, sub.tris);
  sub.mat.assign(nv, static_cast<uint8_t>(BoneMaterialKind::HepaticFalciformLigament));
  sub.ao.assign(nv, 224u);
  sub.ja.assign(nv, static_cast<uint8_t>(RigJointId::Thorax));
  sub.jb.assign(nv, static_cast<uint8_t>(RigJointId::Thorax));
  sub.wa.assign(nv, 1.0f);
  sub.dst_group = 0; sub.active = true;
  return sub;
}

}  // namespace

// ================================================================================================
// Phase 4 Wave 3: Hepatobiliary System, Pancreas & Spleen Runtime Attachment & Clinical Audits
// ================================================================================================

HepatobiliaryOrganBuildResult attach_hepatobiliary_organs_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const HepatobiliaryOrganOptions& opt) {
  HepatobiliaryOrganBuildResult res{};
  physiology::HepatobiliaryInput hi{};
  hi.prandial_state_01 = opt.prandial_state_01;
  hi.respiration_phase_01 = opt.respiration_phase_01;
  hi.breath_effort_01 = opt.breath_effort_01;
  hi.cardiac_output_l_min = opt.cardiac_output_l_min;
  hi.portal_resistance_mult = opt.portal_resistance_mult;
  res.physio = physiology::evaluate_hepatobiliary_physiology(genome, hi);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_hepatobiliary_organ_part(p.name); }),
                   skel.parts.end());

  const float male_w = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float age_w = std::clamp(
      (static_cast<float>(genome.age_years) - atlas->ref_age_young) /
          std::max(1.0f, atlas->ref_age_old - atlas->ref_age_young),
      0.0f, 1.0f);
  const float ref_h = atlas->ref_female_height_m + (atlas->ref_male_height_m - atlas->ref_female_height_m) * male_w;
  const float h_scale = std::clamp(static_cast<float>(genome.height_m) / std::max(1.2f, ref_h), 0.78f, 1.32f);

  const ThoraxFrame tf = measure_live_thorax(skel);
  FastBoneGrid bone_grid;
  if (opt.enforce_thoracoabdominal_clearance) bone_grid.build(skel);
  LiveDiaphCeiling diaph_ceil;
  if (opt.enforce_thoracoabdominal_clearance) diaph_ceil.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.145f * h_scale, 0.008f};

  bool has_unified_liver = false;
  for (const auto& s : atlas->structures()) {
    if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen) &&
        static_cast<HepatobiliaryStructureRole>(s.role_id) == HepatobiliaryStructureRole::LiverUnifiedCapsule) {
      has_unified_liver = true; break;
    }
  }
  const bool use_unified_liver = has_unified_liver && (opt.view_mode != HepatobiliaryViewMode::CouinaudSegments);

  V3 liver_ctr_acc{}; size_t liver_v_acc = 0u;
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen)) continue;
    const auto role = static_cast<HepatobiliaryStructureRole>(s.role_id);
    const bool is_ref_liv = use_unified_liver
                                ? (role == HepatobiliaryStructureRole::LiverUnifiedCapsule)
                                : (static_cast<uint8_t>(role) >= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment1Caudate) &&
                                   static_cast<uint8_t>(role) <= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment8RightAntSup));
    if (is_ref_liv) {
      for (uint32_t i = 0u; i < s.num_verts; i += 8u) {
        V3 p{
            s.pos_female[i * 3u + 0u] + static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 1u] + static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_w,
            s.pos_female[i * 3u + 2u] + static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * male_w +
                static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_w,
        };
        liver_ctr_acc = liver_ctr_acc + (ref_med + (p - ref_med) * h_scale + anchor_shift);
        ++liver_v_acc;
      }
    }
  }
  const V3 liver_ctr = (liver_v_acc > 0u) ? (liver_ctr_acc * (1.0f / static_cast<float>(liver_v_acc)))
                                          : (abd_ctr + V3{-0.045f, 0.035f, 0.020f});

  struct HepTask {
    const OrganAtlasStructure* src = nullptr;
    HepatobiliaryStructureRole role = HepatobiliaryStructureRole::GenericHepatobiliary;
    int dst_group = 2;
    bool is_liver_seg = false, is_liver = false, is_gb_bile = false;
    bool is_vessel = false, is_panc_par = false, is_spleen = false;
  };
  std::vector<HepTask> tasks;
  tasks.reserve(28u);
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::HepatobiliarySpleen)) continue;
    const auto role = static_cast<HepatobiliaryStructureRole>(s.role_id);
    const bool is_liver_seg = (static_cast<uint8_t>(role) >= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment1Caudate) &&
                               static_cast<uint8_t>(role) <= static_cast<uint8_t>(HepatobiliaryStructureRole::LiverSegment8RightAntSup));
    const bool is_liver_unif = (role == HepatobiliaryStructureRole::LiverUnifiedCapsule);
    const bool is_liver = is_liver_seg || is_liver_unif;
    if (use_unified_liver && is_liver_seg) continue;
    if (!use_unified_liver && is_liver_unif) continue;

    const bool is_gb_bile = (role == HepatobiliaryStructureRole::Gallbladder ||
                             role == HepatobiliaryStructureRole::ExtrahepaticBiliaryDuct ||
                             role == HepatobiliaryStructureRole::IntrahepaticBiliaryTree);
    const bool is_vessel = (role == HepatobiliaryStructureRole::PortalVenousSystem ||
                            role == HepatobiliaryStructureRole::HepaticVeinSystem ||
                            role == HepatobiliaryStructureRole::CeliacHepaticSplenicArtery ||
                            role == HepatobiliaryStructureRole::AbdominalGreatVessel);
    const bool is_panc_par = (role == HepatobiliaryStructureRole::PancreasParenchyma);
    const bool is_panc_duct = (role == HepatobiliaryStructureRole::PancreaticDuct);
    const bool is_spleen = (role == HepatobiliaryStructureRole::Spleen);

    if (opt.abdominal_great_vessels_only && role != HepatobiliaryStructureRole::AbdominalGreatVessel) continue;
    if (is_liver && (!opt.include_liver || opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly)) continue;
    if (is_gb_bile && !opt.include_gallbladder_biliary) continue;
    if (is_vessel && !opt.include_portal_hepatic_vessels) continue;
    if ((is_panc_par || is_panc_duct) && !opt.include_pancreas) continue;
    if (is_panc_par && opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly) continue;
    if (is_spleen && (!opt.include_spleen || opt.view_mode == HepatobiliaryViewMode::VascularBiliaryOnly)) continue;

    const int grp = is_liver ? 0 : (is_gb_bile ? 1 : ((is_panc_par || is_panc_duct) ? 3 : (is_spleen ? 4 : 2)));
    tasks.push_back({&s, role, grp, is_liver_seg, is_liver, is_gb_bile, is_vessel, is_panc_par, is_spleen});
  }

  std::vector<size_t> exec_order(tasks.size());
  std::iota(exec_order.begin(), exec_order.end(), 0u);
  std::sort(exec_order.begin(), exec_order.end(), [&](size_t a, size_t b) {
    return (tasks[a].src->num_verts != tasks[b].src->num_verts) ? (tasks[a].src->num_verts > tasks[b].src->num_verts) : (a < b);
  });

  std::vector<PreparedHepSubmesh> prep_main(tasks.size()), prep_cut_cap(tasks.size());
  std::vector<std::vector<V3>> task_liver_pts(tasks.size());
  std::vector<size_t> task_pushes(tasks.size(), 0u);

  bs::parallel_for(0u, exec_order.size(), [&](size_t ei) {
    const size_t ti = exec_order[ei];
    const auto& tk = tasks[ti];
    const auto& s = *tk.src;
    const size_t nv = s.num_verts;

    float cyc_w = res.physio.respiratory_descent_01;
    if (tk.role == HepatobiliaryStructureRole::Gallbladder) {
      cyc_w = std::clamp(res.physio.gallbladder_contraction_01 * 0.85f + res.physio.respiratory_descent_01 * 0.25f, 0.0f, 1.15f);
    }
    std::vector<V3> pts(nv);
    V3 seg_ctr{};
    for (size_t i = 0u; i < nv; ++i) {
      const size_t k = i * 3u;
      V3 p{
          s.pos_female[k + 0u] + static_cast<float>(s.d_male[k + 0u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 0u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 0u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 1u] + static_cast<float>(s.d_male[k + 1u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 1u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 1u]) * s.scale_cycle * cyc_w,
          s.pos_female[k + 2u] + static_cast<float>(s.d_male[k + 2u]) * s.scale_male * male_w +
              static_cast<float>(s.d_age[k + 2u]) * s.scale_age * age_w +
              static_cast<float>(s.d_cycle[k + 2u]) * s.scale_cycle * cyc_w,
      };
      p = ref_med + (p - ref_med) * h_scale + anchor_shift;
      pts[i] = p;
      seg_ctr = seg_ctr + p;
    }
    if (nv > 0u) seg_ctr = seg_ctr * (1.0f / static_cast<float>(nv));
    if (tk.is_liver_seg && opt.view_mode == HepatobiliaryViewMode::CouinaudSegments) {
      for (auto& p : pts) p = seg_ctr + (p - seg_ctr) * 0.945f;
    }

    std::vector<uint32_t> tris = s.indices;
    strip_back_to_back_tris_det(tris);
    std::vector<uint8_t> mat_out = s.mat_id, ao_out = s.ao, ja_out = s.joint_id, jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0u; i < nv && i < s.joint_w_a.size(); ++i) wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;

    cap_open_boundary_loops_det(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    const size_t nv_live = pts.size();
    CsrAdjacency adj;
    adj.build(nv_live, tris);

    const bool is_parenchyma = tk.is_liver || tk.is_spleen || tk.is_panc_par ||
                               (tk.role == HepatobiliaryStructureRole::Gallbladder);
    if (is_parenchyma) refine_hepatobiliary_margins(pts, adj, tris, tk.is_liver, tk.is_spleen);

    const float clr_m = (tk.is_liver || tk.is_spleen || tk.is_panc_par) ? 0.0030f : 0.0024f;
    if (opt.enforce_thoracoabdominal_clearance) {
      if (!bone_grid.samples.empty()) {
        const std::vector<V3> orig_pts = pts;
        std::vector<uint8_t> near_mask(nv_live, 1u);
        auto run_clr = [&](int max_passes, float q_rad, float g_hi, float g_lo, int split_p, float max_step, bool count) {
          size_t tot = 0u;
          for (int pass = 0; pass < max_passes; ++pass) {
            size_t moved = 0u;
            const float gain = (pass < split_p) ? g_hi : g_lo;
            for (size_t i = 0u; i < nv_live; ++i) {
              if (pass > 0 && !near_mask[i]) continue;
              BoneSpatialHash::Sample bs{}; float bd = 0.0f;
              if (bone_grid.nearest(pts[i], q_rad, bs, bd)) {
                const std::string& bn = skel.parts[bs.part_idx].name;
                const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                       std::isdigit(static_cast<unsigned char>(bn[1])));
                const V3 pdir = (tk.is_vessel || is_spine) ? bs.norm
                                                           : norm3(V3{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f} - bs.pos);
                const float sd = dot3(pts[i] - bs.pos, pdir);
                if (sd < clr_m) {
                  pts[i] = pts[i] + pdir * std::min(max_step, (clr_m - sd) * gain);
                  near_mask[i] = 1u;
                  ++moved;
                } else {
                  near_mask[i] = 0u;
                }
              } else {
                near_mask[i] = 0u;
              }
            }
            tot += moved;
            if (moved == 0u) break;
          }
          if (count) task_pushes[ti] += tot;
          return tot;
        };
        const size_t total_moved = run_clr(16, 0.018f, 1.0f, 0.75f, 10, 0.016f, true);
        if ((tk.is_liver || tk.is_spleen || tk.is_panc_par) && total_moved > 0u && adj.off.size() == nv_live + 1u) {
          std::vector<V3> disp(nv_live), tmp(nv_live);
          for (size_t i = 0u; i < nv_live; ++i) disp[i] = pts[i] - orig_pts[i];
          for (int sm = 0; sm < 6; ++sm) {
            for (size_t i = 0u; i < nv_live; ++i) {
              V3 acc = disp[i] * 2.0f; float wt = 2.0f;
              for (uint32_t k = adj.off[i]; k < adj.off[i + 1u]; ++k) { acc = acc + disp[adj.nbrs[k]]; wt += 1.0f; }
              const V3 avg = acc * (1.0f / wt);
              tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.85f + avg * 0.15f) : avg;
            }
            disp.swap(tmp);
          }
          for (size_t i = 0u; i < nv_live; ++i) {
            pts[i] = orig_pts[i] + disp[i];
            near_mask[i] = (dot3(disp[i], disp[i]) > 1e-10f) ? 1u : 0u;
          }
          run_clr(16, 0.018f, 0.90f, 0.65f, 8, 0.014f, false);
        }
      }
      if ((tk.is_liver || tk.is_spleen) && diaph_ceil.valid) {
        size_t dhits = 0u;
        for (size_t i = 0u; i < nv_live; ++i) {
          const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
          if (pts[i].y > y_lim) { pts[i].y = y_lim; ++dhits; }
        }
        task_pushes[ti] += dhits;
        if (dhits > 0u && !bone_grid.samples.empty()) {
          for (int pass = 0; pass < 8; ++pass) {
            size_t moved = 0u;
            for (size_t i = 0u; i < nv_live; ++i) {
              BoneSpatialHash::Sample bs{}; float bd = 0.0f;
              if (bone_grid.nearest(pts[i], 0.015f, bs, bd)) {
                const std::string& bn = skel.parts[bs.part_idx].name;
                const bool is_spine = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                       std::isdigit(static_cast<unsigned char>(bn[1])));
                const V3 pdir = is_spine ? bs.norm : norm3(V3{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f} - bs.pos);
                const float sd = dot3(pts[i] - bs.pos, pdir);
                if (sd < 0.0028f) {
                  pts[i] = pts[i] + pdir * std::min(0.016f, 0.0028f - sd);
                  const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
                  if (pts[i].y > y_lim) pts[i].y = y_lim;
                  ++moved;
                }
              }
            }
            if (moved == 0u) break;
          }
        }
      }
    }

    // Post-clearance topological winding repair & guaranteed zero-inversion unfolding (open_edges==0, inv->0!)
    const bool strong_unfold = is_parenchyma || (tk.role == HepatobiliaryStructureRole::PancreaticDuct);
    repair_manifold_and_unfold_det(
        pts, tris, s.pos_female, adj, strong_unfold ? 42 : 18, strong_unfold ? 0.0110f : 0.0036f,
        opt.enforce_thoracoabdominal_clearance ? &bone_grid : nullptr, skel, abd_ctr, tk.is_vessel, clr_m,
        ((tk.is_liver || tk.is_spleen) && opt.enforce_thoracoabdominal_clearance) ? &diaph_ceil : nullptr);

    if (tk.is_liver && opt.include_falciform_ligament && opt.view_mode == HepatobiliaryViewMode::Intact) {
      task_liver_pts[ti] = pts;
    }
    if (tk.is_liver_seg && opt.view_mode == HepatobiliaryViewMode::CouinaudSegments) {
      const int seg_n = static_cast<int>(tk.role) - static_cast<int>(HepatobiliaryStructureRole::LiverSegment1Caudate);
      const float gain = (seg_n % 2 == 0) ? 1.06f : 0.78f;
      for (auto& a : ao_out) a = static_cast<uint8_t>(std::clamp(std::lround(static_cast<float>(a) * gain), 72L, 255L));
    }

    const bool cut_liver = (opt.view_mode == HepatobiliaryViewMode::LiverAnteriorCutaway) && tk.is_liver;
    const bool cut_panc = (opt.view_mode == HepatobiliaryViewMode::LiverAnteriorCutaway) && tk.is_panc_par;
    std::vector<V3> hp_cut_pts;
    const float hp_z_cut = cut_panc ? (seg_ctr.z - 0.001f) : (liver_ctr.z + 0.015f);
    if (cut_liver || cut_panc) {
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = hp_z_cut;
        pts.push_back(np);
        hp_cut_pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 210.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 210.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t tri_i = 0u; tri_i + 2u < tris.size(); tri_i += 3u) {
        const uint32_t tv[3] = {tris[tri_i], tris[tri_i + 1u], tris[tri_i + 2u]};
        const float sd[3] = {hp_z_cut - pts[tv[0]].z, hp_z_cut - pts[tv[1]].z, hp_z_cut - pts[tv[2]].z};
        uint32_t poly[4]; int pn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) poly[pn++] = interp_v(tv[e], tv[ne], std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f));
        }
        if (pn >= 3) {
          clipped.insert(clipped.end(), {poly[0], poly[1], poly[2]});
          if (pn == 4) clipped.insert(clipped.end(), {poly[0], poly[2], poly[3]});
        }
      }
      tris = std::move(clipped);
    }

    if ((cut_liver || cut_panc) && hp_cut_pts.size() >= 20u) {
      float xc = 0.0f, yc = 0.0f, xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
      for (const auto& p : hp_cut_pts) {
        xc += p.x; yc += p.y;
        xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
        ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
      }
      xc /= static_cast<float>(hp_cut_pts.size()); yc /= static_cast<float>(hp_cut_pts.size());
      const float span_x = xmax - xmin, span_y = ymax - ymin;
      if (span_x >= 0.015f && span_y >= 0.012f) {
        constexpr int kAng = 112, kRad = 16;
        std::array<float, kAng> r_bin{};
        r_bin.fill(0.0f);
        for (const auto& p : hp_cut_pts) {
          const float dx = p.x - xc, dy = p.y - yc;
          const int bi = std::clamp(static_cast<int>(std::floor((std::atan2(dy, dx) + kPi) / (2.0f * kPi) * kAng)), 0, kAng - 1);
          r_bin[bi] = std::max(r_bin[bi], std::hypot(dx, dy));
        }
        const float fb_r = 0.34f * std::min(span_x, span_y);
        for (int i = 0; i < kAng; ++i) {
          if (r_bin[i] < 0.004f) {
            float s_r = 0.0f; int c_r = 0;
            for (int d = -5; d <= 5; ++d) {
              const float v = r_bin[(i + d + kAng) % kAng];
              if (v >= 0.004f) { s_r += v; ++c_r; }
            }
            r_bin[i] = (c_r > 0) ? (s_r / static_cast<float>(c_r)) : fb_r;
          }
        }
        for (int sm = 0; sm < 3; ++sm) {
          auto tmp = r_bin;
          for (int i = 0; i < kAng; ++i) r_bin[i] = 0.25f * tmp[(i + kAng - 1) % kAng] + 0.50f * tmp[i] + 0.25f * tmp[(i + 1) % kAng];
        }
        const float recess = cut_liver ? 0.0135f : 0.0038f;
        const uint8_t rim_m = static_cast<uint8_t>(cut_liver ? BoneMaterialKind::HepaticParenchyma : BoneMaterialKind::PancreaticParenchyma);
        const uint8_t cor_m = static_cast<uint8_t>(cut_liver ? BoneMaterialKind::LiverCutParenchyma : BoneMaterialKind::PancreaticParenchyma);
        const size_t nv_f = static_cast<size_t>(1 + kRad * kAng);
        auto& cap = prep_cut_cap[ti];
        cap.pts.resize(nv_f); cap.mat.assign(nv_f, cor_m); cap.ao.assign(nv_f, 224u);
        cap.ja.assign(nv_f, static_cast<uint8_t>(RigJointId::Thorax));
        cap.jb.assign(nv_f, static_cast<uint8_t>(RigJointId::Lumbar));
        cap.wa.assign(nv_f, cut_liver ? 0.85f : 0.45f);
        cap.pts[0] = {xc, yc, hp_z_cut - recess};
        for (int ir = 0; ir < kRad; ++ir) {
          const float u = static_cast<float>(ir + 1) / static_cast<float>(kRad);
          const float z_off = -recess * (1.0f - std::pow(u, 3.0f));
          const bool is_rim = (ir == kRad - 1);
          for (int ia = 0; ia < kAng; ++ia) {
            const float ang = -kPi + (2.0f * kPi * static_cast<float>(ia)) / static_cast<float>(kAng);
            const float rr = r_bin[ia] * u * 0.992f;
            const size_t vi = static_cast<size_t>(1 + ir * kAng + ia);
            cap.pts[vi] = {xc + std::cos(ang) * rr, yc + std::sin(ang) * rr, hp_z_cut + z_off};
            cap.mat[vi] = is_rim ? rim_m : cor_m;
            cap.ao[vi] = is_rim ? 236u : static_cast<uint8_t>(std::clamp(std::lround(192.0f + 42.0f * u), 170L, 240L));
          }
        }
        cap.tris.reserve(static_cast<size_t>(kAng * (1 + (kRad - 1) * 2) * 3));
        for (int ia = 0; ia < kAng; ++ia) cap.tris.insert(cap.tris.end(), {0u, static_cast<uint32_t>(1 + ia), static_cast<uint32_t>(1 + (ia + 1) % kAng)});
        for (int ir = 0; ir + 1 < kRad; ++ir) {
          for (int ia = 0; ia < kAng; ++ia) {
            const int na = (ia + 1) % kAng;
            const uint32_t a = static_cast<uint32_t>(1 + ir * kAng + ia), b = static_cast<uint32_t>(1 + ir * kAng + na);
            const uint32_t c = static_cast<uint32_t>(1 + (ir + 1) * kAng + ia), d = static_cast<uint32_t>(1 + (ir + 1) * kAng + na);
            cap.tris.insert(cap.tris.end(), {a, c, d, a, d, b});
          }
        }
        cap.nrm = compute_smooth_normals_det(cap.pts, cap.tris);
        cap.dst_group = tk.dst_group; cap.active = true;
      }
    }

    auto& out = prep_main[ti];
    out.nrm = compute_smooth_normals_det(pts, tris);
    if (is_parenchyma && !(cut_liver || cut_panc) && adj.off.size() == pts.size() + 1u) {
      smooth_normals_crease_preserving(out.nrm, adj, 1, 0.72f, 0.20f);
    }
    out.pts = std::move(pts); out.tris = std::move(tris);
    out.mat = std::move(mat_out); out.ao = std::move(ao_out);
    out.ja = std::move(ja_out); out.jb = std::move(jb_out); out.wa = std::move(wa_f);
    out.dst_group = tk.dst_group; out.active = true;
  }, 1u);

  MeshAccum acc_liver, acc_gb_bile, acc_vessels, acc_pancreas, acc_spleen;
  acc_liver.init("FMA7197", "Organ_Liver", BoneMaterialKind::HepaticParenchyma, 60.0f);
  acc_gb_bile.init("FMA7202", "Organ_GallbladderBiliary", BoneMaterialKind::GallbladderWall, 24.0f);
  acc_vessels.init("FMA50735", "Organ_PortalHepaticVessels", BoneMaterialKind::PortalVein, 42.0f);
  acc_pancreas.init("FMA7198", "Organ_Pancreas", BoneMaterialKind::PancreaticParenchyma, 45.0f);
  acc_spleen.init("FMA7196", "Organ_Spleen", BoneMaterialKind::SplenicParenchyma, 52.0f);
  MeshAccum* groups[5] = {&acc_liver, &acc_gb_bile, &acc_vessels, &acc_pancreas, &acc_spleen};

  std::vector<V3> liver_surf_pts;
  for (size_t ti = 0u; ti < tasks.size(); ++ti) {
    res.clearance_pushes += task_pushes[ti];
    if (!task_liver_pts[ti].empty()) liver_surf_pts.insert(liver_surf_pts.end(), task_liver_pts[ti].begin(), task_liver_pts[ti].end());
    if (prep_main[ti].active) { append_prepared_hep(*groups[prep_main[ti].dst_group], prep_main[ti]); ++res.atlas_structures_built; }
    if (prep_cut_cap[ti].active) append_prepared_hep(*groups[prep_cut_cap[ti].dst_group], prep_cut_cap[ti]);
  }
  if (opt.include_liver && opt.include_falciform_ligament &&
      opt.view_mode == HepatobiliaryViewMode::Intact && !liver_surf_pts.empty()) {
    const auto falc = build_watertight_falciform_ligament(liver_surf_pts, liver_ctr, diaph_ceil);
    if (falc.active) { append_prepared_hep(acc_liver, falc); ++res.procedural_structures_built; }
  }
  for (MeshAccum* acc : groups) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;
  if (opt.emit_audit_warnings) (void)audit_hepatobiliary_thoracoabdominal_clearance(skel, 1.0f, true);
  return res;
}

OrganThoracicClearanceReport audit_hepatobiliary_thoracoabdominal_clearance(
    const ProceduralSkeleton& skel, float penetration_tol_mm, bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  FastBoneGrid bg;
  bg.build(skel);
  if (bg.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.145f, 0.008f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  std::vector<const ProceduralBoneMesh*> hep_parts;
  for (const auto& pt : skel.parts) if (is_hepatobiliary_organ_part(pt.name)) hep_parts.push_back(&pt);
  std::vector<OrganThoracicClearanceReport> part_reps(hep_parts.size());
  bs::parallel_for(0u, hep_parts.size(), [&](size_t pi) {
    const auto& pt = *hep_parts[pi];
    auto& pr = part_reps[pi];
    const bool is_ves = (pt.name == "Organ_PortalHepaticVessels");
    const size_t nv = pt.positions.size() / 3u;
    pr.total_organ_verts = nv;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{}; float bd = 0.0f;
      if (bg.nearest(p, 0.012f, bs, bd)) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_spine = (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L' || bname[0] == 'C') &&
                               std::isdigit(static_cast<unsigned char>(bname[1])));
        const V3 ref_dir = (is_ves || is_spine) ? bs.norm
                                                : norm3(V3{abd_ctr.x, bs.pos.y, abd_ctr.z + 0.012f} - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") pr.min_sternal_clearance_mm = std::min(pr.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L') && std::isdigit(static_cast<unsigned char>(bname[1]))) {
          pr.min_spine_clearance_mm = std::min(pr.min_spine_clearance_mm, sd * 1000.0f);
        }
        if (sd < -tol_m) {
          ++pr.penetrating_verts;
          const float pen_mm = (-sd) * 1000.0f;
          if (pen_mm > pr.max_penetration_mm) {
            pr.max_penetration_mm = pen_mm; pr.worst_organ_part = pt.name; pr.worst_bone_name = bname;
          }
        }
      }
    }
  });
  for (const auto& pr : part_reps) {
    rep.total_organ_verts += pr.total_organ_verts;
    rep.penetrating_verts += pr.penetrating_verts;
    rep.min_sternal_clearance_mm = std::min(rep.min_sternal_clearance_mm, pr.min_sternal_clearance_mm);
    rep.min_spine_clearance_mm = std::min(rep.min_spine_clearance_mm, pr.min_spine_clearance_mm);
    if (pr.max_penetration_mm > rep.max_penetration_mm) {
      rep.max_penetration_mm = pr.max_penetration_mm;
      rep.worst_organ_part = pr.worst_organ_part;
      rep.worst_bone_name = pr.worst_bone_name;
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[bs_hepato_validator] WARNING: %zu hepatobiliary vertices penetrate bone "
                         "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

HepatobiliaryAnatomyReport audit_hepatobiliary_anatomy(const ProceduralSkeleton& skel, const BodyGenome& /*genome*/) {
  HepatobiliaryAnatomyReport rep{};
  const ProceduralBoneMesh *lv = nullptr, *gb = nullptr, *vs = nullptr, *pa = nullptr, *sp = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_Liver") lv = &pt;
    else if (pt.name == "Organ_GallbladderBiliary") gb = &pt;
    else if (pt.name == "Organ_PortalHepaticVessels") vs = &pt;
    else if (pt.name == "Organ_Pancreas") pa = &pt;
    else if (pt.name == "Organ_Spleen") sp = &pt;
  }
  auto mesh_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u]; ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0u; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (filter_mat != 0u && ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };
  rep.liver_volume_cm3 = mesh_vol_cm3(lv, static_cast<uint8_t>(BoneMaterialKind::HepaticParenchyma));
  rep.gallbladder_volume_cm3 = mesh_vol_cm3(gb, static_cast<uint8_t>(BoneMaterialKind::GallbladderWall));
  rep.pancreas_volume_cm3 = mesh_vol_cm3(pa, static_cast<uint8_t>(BoneMaterialKind::PancreaticParenchyma));
  rep.spleen_volume_cm3 = mesh_vol_cm3(sp, 0u);
  if (rep.liver_volume_cm3 > 400.0f && rep.spleen_volume_cm3 > 40.0f) rep.valid = true;

  if (lv && !lv->positions.empty()) {
    float sx = 0.0f; const size_t n = lv->positions.size() / 3u;
    for (size_t i = 0u; i < n; ++i) sx += lv->positions[i * 3u];
    rep.liver_centroid_x_m = sx / static_cast<float>(n);
  }
  if (sp && !sp->positions.empty()) {
    float sx = 0.0f; const size_t n = sp->positions.size() / 3u;
    for (size_t i = 0u; i < n; ++i) sx += sp->positions[i * 3u];
    rep.spleen_centroid_x_m = sx / static_cast<float>(n);
  }
  if (pa && !pa->positions.empty()) {
    float xmn = 1e9f, xmx = -1e9f; const size_t n = pa->positions.size() / 3u;
    for (size_t i = 0u; i < n; ++i) { xmn = std::min(xmn, pa->positions[i * 3u]); xmx = std::max(xmx, pa->positions[i * 3u]); }
    rep.pancreas_span_x_mm = (xmx - xmn) * 1000.0f;
  }
  auto min_gap_mm = [](const ProceduralBoneMesh* a, const ProceduralBoneMesh* b) -> float {
    if (!a || !b || a->positions.empty() || b->positions.empty()) return 999.0f;
    const size_t na = a->positions.size() / 3u, nb = b->positions.size() / 3u;
    const size_t sa = std::max<size_t>(1u, na / 500u), sb = std::max<size_t>(1u, nb / 500u);
    float best = 1e9f;
    for (size_t i = 0u; i < na; i += sa) {
      const V3 pa{a->positions[i * 3u], a->positions[i * 3u + 1u], a->positions[i * 3u + 2u]};
      for (size_t j = 0u; j < nb; j += sb) {
        best = std::min(best, len3(pa - V3{b->positions[j * 3u], b->positions[j * 3u + 1u], b->positions[j * 3u + 2u]}));
      }
    }
    return best * 1000.0f;
  };
  rep.gallbladder_to_liver_gap_mm = min_gap_mm(gb, lv);
  rep.portal_to_liver_gap_mm = min_gap_mm(vs, lv);
  rep.bile_to_pancreas_gap_mm = min_gap_mm(gb, pa);

  LiveDiaphCeiling dc;
  dc.build(skel);
  if (dc.valid) {
    for (const ProceduralBoneMesh* m : {lv, sp}) {
      if (!m) continue;
      const size_t nm = m->positions.size() / 3u;
      for (size_t i = 0u; i < nm; ++i) {
        if (m->positions[i * 3u + 1u] > dc.eval(m->positions[i * 3u], m->positions[i * 3u + 2u]) + 0.001f) {
          ++rep.diaphragm_piercing_verts;
        }
      }
    }
  }
  return rep;
}

}  // namespace bs::anatomy
