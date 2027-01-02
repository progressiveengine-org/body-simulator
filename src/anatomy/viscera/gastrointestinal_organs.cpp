// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 4: Esophagus, Stomach, Small & Large Intestine, Mesentery & GI Vasculature.
 */
#include "anatomy/visceral_organ_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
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
    off.assign(nv + 1u, 0u); nbrs.clear();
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

/// Parallel-built L1-cache-resident deterministic CSR 3D spatial grid for O(1) abdominopelvic bone queries.
struct FastBoneGrid {
  float cell = 0.018f;
  float inv_cell = 1.0f / 0.018f;
  V3 bmin{}, bmax{}, pelv_ctr{0.0f, -0.02f, 0.01f};
  int nx = 0, ny = 0, nz = 0;
  std::vector<BoneSpatialHash::Sample> samples;
  std::vector<uint32_t> cell_off, cell_items;

  void build(const ProceduralSkeleton& sk, bool include_pelvis = true) {
    samples.clear(); cell_off.clear(); cell_items.clear();
    pelv_ctr = {0.0f, -0.02f, 0.01f};
    std::vector<size_t> bone_parts;
    for (size_t pi = 0u; pi < sk.parts.size(); ++pi) {
      const auto& nm = sk.parts[pi].name;
      if (is_thoracic_bone_part(nm) || (include_pelvis && is_pelvic_bone_part(nm))) bone_parts.push_back(pi);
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
    std::vector<V3> p_sac(bone_parts.size()), p_pub(bone_parts.size());
    std::vector<size_t> p_ns(bone_parts.size(), 0u), p_np(bone_parts.size(), 0u);
    bs::parallel_for(0u, bone_parts.size(), [&](size_t bi) {
      const size_t pi = bone_parts[bi];
      const auto& pt = sk.parts[pi];
      const size_t nv = pt.positions.size() / 3u;
      if (nv == 0u) return;
      const size_t step = (nv > 4000u) ? 2u : 1u;
      const bool has_n = (pt.normals.size() == nv * 3u);
      const bool is_sac = (pt.name == "Sacrum"), is_pub = (pt.name == "PubicSymphysisFibrocartilage");
      V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f}, sc{}, pc{};
      size_t ns = 0u, np = 0u, dst_i = part_off[bi];
      for (size_t i = 0u; i < nv; i += step) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        const V3 n = has_n ? V3{pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]}
                           : V3{0.0f, 0.0f, 1.0f};
        samples[dst_i++] = {p, norm3(n), static_cast<uint16_t>(pi)};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        if (is_sac) { sc = sc + p; ++ns; }
        else if (is_pub) { pc = pc + p; ++np; }
      }
      p_min[bi] = mn; p_max[bi] = mx; p_sac[bi] = sc; p_pub[bi] = pc; p_ns[bi] = ns; p_np[bi] = np;
    });
    bmin = {1e9f, 1e9f, 1e9f}; bmax = {-1e9f, -1e9f, -1e9f};
    V3 sac_c{}, pub_c{}; size_t ns = 0u, np = 0u;
    for (size_t bi = 0u; bi < bone_parts.size(); ++bi) {
      bmin.x = std::min(bmin.x, p_min[bi].x); bmin.y = std::min(bmin.y, p_min[bi].y); bmin.z = std::min(bmin.z, p_min[bi].z);
      bmax.x = std::max(bmax.x, p_max[bi].x); bmax.y = std::max(bmax.y, p_max[bi].y); bmax.z = std::max(bmax.z, p_max[bi].z);
      sac_c = sac_c + p_sac[bi]; pub_c = pub_c + p_pub[bi]; ns += p_ns[bi]; np += p_np[bi];
    }
    if (ns > 0u && np > 0u) {
      pelv_ctr = (sac_c * (1.0f / static_cast<float>(ns)) + pub_c * (1.0f / static_cast<float>(np))) * 0.5f;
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

struct PreparedGiSubmesh {
  std::vector<V3> pts, nrm;
  std::vector<uint32_t> tris;
  std::vector<uint8_t> mat, ao, ja, jb;
  std::vector<float> wa;
  int dst_group = -1;  // 0=upper, 1=small, 2=large, 3=mes, 4=ves
  bool active = false;
};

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

void append_prepared_gi(MeshAccum& dst, const PreparedGiSubmesh& sub) {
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
    m.vertex_joint_id.push_back((i < sub.ja.size()) ? sub.ja[i] : static_cast<uint8_t>(RigJointId::Lumbar));
    m.vertex_joint_id_b.push_back((i < sub.jb.size()) ? sub.jb[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_w_a.push_back((i < sub.wa.size()) ? sub.wa[i] : 0.5f);
  }
  m.indices.reserve(m.indices.size() + sub.tris.size());
  for (size_t i = 0u; i + 2u < sub.tris.size(); i += 3u) {
    const uint32_t a = sub.tris[i], b = sub.tris[i + 1u], c = sub.tris[i + 2u];
    if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
      m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
    }
  }
}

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
    for (const auto& [u, v] : loop_edges) { (void)v; ctr = ctr + pts[u]; w_sum += (u < wa.size()) ? wa[u] : 0.5f; }
    const float inv_n = 1.0f / static_cast<float>(loop_edges.size());
    const uint32_t ref_v = loop_edges[0].first, cid = static_cast<uint32_t>(pts.size());
    pts.push_back(ctr * inv_n);
    mat.push_back((ref_v < mat.size()) ? mat[ref_v] : 0u);
    ao.push_back((ref_v < ao.size()) ? ao[ref_v] : 200u);
    ja.push_back((ref_v < ja.size()) ? ja[ref_v] : static_cast<uint8_t>(RigJointId::Lumbar));
    jb.push_back((ref_v < jb.size()) ? jb[ref_v] : static_cast<uint8_t>(RigJointId::Thorax));
    wa.push_back(w_sum * inv_n);
    for (const auto& [u, v] : loop_edges) tris.insert(tris.end(), {cid, v, u});
  }
}

/// Builds a watertight outward-wound double-reflection Rotation-Minimizing Frame (Wang et al. 2008) tube sweep
/// with smooth rounded dome end caps (zero twist kinks, open_edges == 0, inv == 0).
PreparedGiSubmesh build_rmf_tube_sweep(
    const std::vector<V3>& path, float r0, float r1, int segs,
    BoneMaterialKind mat, uint8_t ao_val, uint8_t j_a, uint8_t j_b, float w_a, int dst_group) {
  PreparedGiSubmesh sub{};
  const size_t np = path.size();
  if (np < 2u || segs < 5) return sub;
  std::vector<V3> tang(np), r_vec(np), s_vec(np);
  for (size_t i = 0u; i < np; ++i) {
    tang[i] = (i == 0u) ? norm3(path[1] - path[0])
                        : ((i + 1u == np) ? norm3(path[np - 1u] - path[np - 2u]) : norm3(path[i + 1u] - path[i - 1u]));
  }
  const V3 ref0 = (std::fabs(tang[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 r_ax = norm3(ref0 - tang[0] * dot3(ref0, tang[0]));
  r_vec[0] = r_ax; s_vec[0] = norm3(cross3(tang[0], r_ax));
  for (size_t i = 0u; i + 1u < np; ++i) {
    const V3 v1 = path[i + 1u] - path[i];
    const float c1 = dot3(v1, v1);
    if (c1 > 1e-12f) {
      const V3 rL = r_ax - v1 * (2.0f / c1 * dot3(v1, r_ax));
      const V3 tL = tang[i] - v1 * (2.0f / c1 * dot3(v1, tang[i]));
      const V3 v2 = tang[i + 1u] - tL;
      const float c2 = dot3(v2, v2);
      r_ax = (c2 > 1e-12f) ? norm3(rL - v2 * (2.0f / c2 * dot3(v2, rL))) : norm3(rL);
    }
    r_ax = norm3(r_ax - tang[i + 1u] * dot3(r_ax, tang[i + 1u]));
    r_vec[i + 1u] = r_ax; s_vec[i + 1u] = norm3(cross3(tang[i + 1u], r_ax));
  }

  const size_t n_rings = np + 2u;
  sub.pts.reserve(n_rings * static_cast<size_t>(segs) + 2u);
  auto push_ring = [&](const V3& c, const V3& u, const V3& v, float rad) {
    for (int s = 0; s < segs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      sub.pts.push_back(c + (u * std::cos(a) + v * std::sin(a)) * rad);
    }
  };
  push_ring(path.front() - tang.front() * (r0 * 0.55f), r_vec.front(), s_vec.front(), r0 * 0.72f);
  for (size_t i = 0u; i < np; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(np - 1u);
    push_ring(path[i], r_vec[i], s_vec[i], r0 + (r1 - r0) * t);
  }
  push_ring(path.back() + tang.back() * (r1 * 0.55f), r_vec.back(), s_vec.back(), r1 * 0.72f);

  sub.tris.reserve((n_rings - 1u) * static_cast<size_t>(segs) * 6u + static_cast<size_t>(segs) * 6u);
  for (size_t i = 0u; i + 1u < n_rings; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * static_cast<size_t>(segs));
    const uint32_t rB = static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const uint32_t su = static_cast<uint32_t>(s), sn = static_cast<uint32_t>((s + 1) % segs);
      sub.tris.insert(sub.tris.end(), {rA + su, rA + sn, rB + sn, rA + su, rB + sn, rB + su});
    }
  }
  const uint32_t c0 = static_cast<uint32_t>(sub.pts.size());
  sub.pts.push_back(path.front() - tang.front() * r0);
  const uint32_t c1 = static_cast<uint32_t>(sub.pts.size());
  sub.pts.push_back(path.back() + tang.back() * r1);
  const uint32_t last_r = static_cast<uint32_t>((n_rings - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const uint32_t su = static_cast<uint32_t>(s), sn = static_cast<uint32_t>((s + 1) % segs);
    sub.tris.insert(sub.tris.end(), {c0, sn, su, c1, last_r + su, last_r + sn});
  }
  const size_t nv = sub.pts.size();
  sub.nrm = compute_smooth_normals_det(sub.pts, sub.tris);
  sub.mat.assign(nv, static_cast<uint8_t>(mat)); sub.ao.assign(nv, ao_val);
  sub.ja.assign(nv, j_a); sub.jb.assign(nv, j_b); sub.wa.assign(nv, w_a);
  sub.dst_group = dst_group; sub.active = true;
  return sub;
}

/// Refines tubular GI segments (esophagus, coiled small-intestine loops & haustrated colon/rectum) via Taubin fairing.
void refine_gi_tube_surface(
    std::vector<V3>& pts, std::vector<uint8_t>& ao, const CsrAdjacency& adj,
    const std::vector<uint32_t>& tris, bool preserve_haustra) {
  const size_t nv = pts.size();
  if (nv < 24u || adj.off.size() != nv + 1u) return;
  const std::vector<V3> nrm = compute_smooth_normals_det(pts, tris);
  std::vector<float> sw(nv, 0.58f);
  if (preserve_haustra) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (nb1 <= nb0) { sw[i] = 0.0f; continue; }
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      const float concav = std::max(0.0f, dot3(avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i], nrm[i]));
      const float groove_w = smoothstep01(0.0003f, 0.0018f, concav);
      sw[i] = std::clamp(0.68f - 0.44f * groove_w, 0.22f, 0.72f);
      if (i < ao.size() && groove_w > 0.35f) {
        ao[i] = static_cast<uint8_t>(std::max<int>(96, static_cast<int>(ao[i]) - static_cast<int>(std::lround(groove_w * 7.0f))));
      }
    }
  }
  std::vector<V3> tmp(nv);
  constexpr float kStep[4] = {0.22f, -0.214f, 0.18f, -0.175f};
  for (float lam : kStep) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (nb1 <= nb0 || sw[i] <= 1e-4f) { tmp[i] = pts[i]; continue; }
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      tmp[i] = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * (lam * sw[i]);
    }
    pts.swap(tmp);
  }
}

void unfold_gi_folded_faces(
    std::vector<V3>& pts, const std::vector<uint32_t>& tris, const CsrAdjacency& adj,
    const FastBoneGrid* bone_grid, const ProceduralSkeleton& skel, const V3& abd_ctr,
    bool is_tube, float clr_m, const LiveDiaphCeiling* diaph_ceil) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  if (nv < 4u || nt < 4u || adj.off.size() != nv + 1u) return;
  const std::vector<V3> pts_init = pts;
  std::vector<V3> fn(nt), fnu(nt), vn(nv);
  std::vector<uint8_t> bad_v(nv), ring_v(nv);
  std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> etris;
  etris.reserve(nt * 2u);
  for (uint32_t t = 0u; t < static_cast<uint32_t>(nt); ++t) {
    const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || a == c) continue;
    for (auto [u, v] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{a, b}, {b, c}, {c, a}}}) {
      auto [it, ins] = etris.emplace(uedge_key(u, v), std::make_pair(t, UINT32_MAX));
      if (!ins && it->second.second == UINT32_MAX) it->second.second = t;
    }
  }
  std::vector<std::array<uint32_t, 3>> nbr_t(nt, {UINT32_MAX, UINT32_MAX, UINT32_MAX});
  std::vector<uint8_t> nbr_cnt(nt, 0u);
  for (const auto& [ek, pr] : etris) {
    (void)ek;
    if (pr.second == UINT32_MAX) continue;
    if (nbr_cnt[pr.first] < 3u) nbr_t[pr.first][nbr_cnt[pr.first]++] = pr.second;
    if (nbr_cnt[pr.second] < 3u) nbr_t[pr.second][nbr_cnt[pr.second]++] = pr.first;
  }
  for (int pass = 0; pass < 18; ++pass) {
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
      V3 np = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * (bad_v[i] ? 0.44f : 0.20f);
      const float cap = bad_v[i] ? 0.0048f : 0.0028f;
      const V3 d = np - pts_init[i];
      const float dl = len3(d);
      if (dl > cap) np = pts_init[i] + d * (cap / dl);
      bool accept = true;
      if (bone_grid && !bone_grid->samples.empty()) {
        for (int bp = 0; bp < 4; ++bp) {
          BoneSpatialHash::Sample bs{}; float bd = 0.0f;
          if (!bone_grid->nearest(np, 0.015f, bs, bd)) break;
          const std::string& bn = skel.parts[bs.part_idx].name;
          const bool is_axial = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                 std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                                bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
          const float t_pelv = std::clamp(
              (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_grid->pelv_ctr.y), 0.0f, 1.0f);
          const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_grid->pelv_ctr.z * t_pelv;
          const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(V3{0.0f, bs.pos.y, cav_z} - bs.pos);
          const float sd = dot3(np - bs.pos, pdir);
          if (sd >= clr_m) break;
          np = np + pdir * std::min(0.012f, clr_m - sd);
        }
        BoneSpatialHash::Sample bs{}; float bd = 0.0f;
        if (bone_grid->nearest(np, 0.014f, bs, bd)) {
          const std::string& bn = skel.parts[bs.part_idx].name;
          const bool is_axial = (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                                 std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                                bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
          const float t_pelv = std::clamp(
              (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_grid->pelv_ctr.y), 0.0f, 1.0f);
          const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_grid->pelv_ctr.z * t_pelv;
          const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(V3{0.0f, bs.pos.y, cav_z} - bs.pos);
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

struct LiveAbdWallCeiling {
  enum { kNX = 32, kNY = 40 };
  float x_mn = -0.145f, x_mx = 0.145f, y_mn = 0.0f, y_mx = 0.35f;
  std::vector<float> z_inner;
  bool valid = false;

  void build(const ProceduralSkeleton& sk, const V3& abd_c, float pelv_y, float med_y) {
    const ProceduralBoneMesh* trunk = nullptr;
    for (const auto& pt : sk.parts) if (pt.name == "Muscles_TrunkCore") { trunk = &pt; break; }
    if (!trunk || trunk->positions.empty()) return;
    y_mn = pelv_y - 0.045f; y_mx = med_y - 0.045f;
    if (y_mx <= y_mn + 0.08f) return;
    const float z_ant_min = abd_c.z + 0.036f;
    z_inner.assign(static_cast<size_t>(kNX * kNY), 1e9f);
    const size_t nv = trunk->positions.size() / 3u;
    size_t hits = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      const float x = trunk->positions[i * 3u], y = trunk->positions[i * 3u + 1u], z = trunk->positions[i * 3u + 2u];
      if (x < x_mn || x > x_mx || y < y_mn || y > y_mx || z < z_ant_min) continue;
      const int ix = std::clamp(static_cast<int>(std::floor((x - x_mn) / (x_mx - x_mn) * (kNX - 1))), 0, kNX - 1);
      const int iy = std::clamp(static_cast<int>(std::floor((y - y_mn) / (y_mx - y_mn) * (kNY - 1))), 0, kNY - 1);
      float& cell = z_inner[static_cast<size_t>(ix * kNY + iy)];
      cell = std::min(cell, z); ++hits;
    }
    if (hits < 80u) return;
    for (int pass = 0; pass < 10; ++pass) {
      auto nxt = z_inner;
      for (int ix = 0; ix < kNX; ++ix)
        for (int iy = 0; iy < kNY; ++iy) {
          if (z_inner[static_cast<size_t>(ix * kNY + iy)] < 100.0f) continue;
          float s = 0.0f; int c = 0;
          for (int ox = -1; ox <= 1; ++ox)
            for (int oy = -1; oy <= 1; ++oy) {
              const int x2 = ix + ox, y2 = iy + oy;
              if (x2 >= 0 && x2 < kNX && y2 >= 0 && y2 < kNY) {
                const float v = z_inner[static_cast<size_t>(x2 * kNY + y2)];
                if (v < 100.0f) { s += v; ++c; }
              }
            }
          if (c > 0) nxt[static_cast<size_t>(ix * kNY + iy)] = s / static_cast<float>(c);
        }
      z_inner.swap(nxt);
    }
    for (int pass = 0; pass < 3; ++pass) {
      auto nxt = z_inner;
      for (int ix = 1; ix < kNX - 1; ++ix)
        for (int iy = 1; iy < kNY - 1; ++iy) {
          const float c0 = z_inner[static_cast<size_t>(ix * kNY + iy)];
          if (c0 > 100.0f) continue;
          float s = c0 * 4.0f, w = 4.0f;
          for (int d : {-1, 1}) {
            const float vx = z_inner[static_cast<size_t>((ix + d) * kNY + iy)];
            const float vy = z_inner[static_cast<size_t>(ix * kNY + (iy + d))];
            if (vx < 100.0f) { s += vx; w += 1.0f; }
            if (vy < 100.0f) { s += vy; w += 1.0f; }
          }
          nxt[static_cast<size_t>(ix * kNY + iy)] = s / w;
        }
      z_inner.swap(nxt);
    }
    valid = true;
  }

  float eval(float x, float y) const {
    if (!valid || x < x_mn || x > x_mx || y < y_mn || y > y_mx) return 10.0f;
    const float fx = std::clamp((x - x_mn) / (x_mx - x_mn), 0.0f, 1.0f) * (kNX - 1);
    const float fy = std::clamp((y - y_mn) / (y_mx - y_mn), 0.0f, 1.0f) * (kNY - 1);
    const int x0 = std::min(kNX - 2, static_cast<int>(std::floor(fx)));
    const int y0 = std::min(kNY - 2, static_cast<int>(std::floor(fy)));
    const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
    const float a = z_inner[static_cast<size_t>(x0 * kNY + y0)] * (1.0f - tx) +
                    z_inner[static_cast<size_t>((x0 + 1) * kNY + y0)] * tx;
    const float b = z_inner[static_cast<size_t>(x0 * kNY + y0 + 1)] * (1.0f - tx) +
                    z_inner[static_cast<size_t>((x0 + 1) * kNY + y0 + 1)] * tx;
    const float v = a * (1.0f - ty) + b * ty;
    return (v < 100.0f) ? v : 10.0f;
  }
};

}  // namespace

// ================================================================================================
// Phase 4 Wave 4: Gastrointestinal Tract Runtime Attachment & Clinical Audits
// ================================================================================================

GastrointestinalOrganBuildResult attach_gastrointestinal_organs_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const GastrointestinalOrganOptions& opt) {
  GastrointestinalOrganBuildResult res{};
  physiology::GiPhysiologyInput gi_in{};
  gi_in.prandial_state_01 = opt.prandial_state_01;
  gi_in.meal_volume_ml = opt.meal_volume_ml;
  gi_in.meal_fat_fraction_01 = opt.meal_fat_fraction_01;
  gi_in.time_since_meal_min = opt.time_since_meal_min;
  gi_in.peristalsis_phase_01 = opt.peristalsis_phase_01;
  gi_in.vagal_tone_01 = opt.vagal_tone_01;
  gi_in.cardiac_output_l_min = opt.cardiac_output_l_min;
  res.physio = physiology::evaluate_gi_physiology(genome, gi_in);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_gastrointestinal_organ_part(p.name); }),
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
  if (opt.enforce_abdominopelvic_clearance) bone_grid.build(skel, true);
  LiveDiaphCeiling diaph_ceil;
  if (opt.enforce_abdominopelvic_clearance) diaph_ceil.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f * h_scale, 0.010f};

  LiveAbdWallCeiling abd_wall;
  if (opt.enforce_abdominopelvic_clearance) {
    const V3 med_tmp = tf.valid ? tf.mediastinum_ctr : ref_med_f;
    abd_wall.build(skel, med_tmp + V3{0.0f, -0.155f * h_scale, 0.010f}, bone_grid.pelv_ctr.y, med_tmp.y);
  }

  struct GiTask {
    const OrganAtlasStructure* src = nullptr;
    GastrointestinalStructureRole role = GastrointestinalStructureRole::GenericGI;
    int dst_group = 4;
    bool is_upper = false, is_small = false, is_taenia = false, is_large = false, is_mes = false, is_ves = false;
  };
  std::vector<GiTask> tasks;
  tasks.reserve(20u);
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::Gastrointestinal)) continue;
    const auto role = static_cast<GastrointestinalStructureRole>(s.role_id);
    const bool is_upper = (role == GastrointestinalStructureRole::Esophagus ||
                           role == GastrointestinalStructureRole::Stomach ||
                           role == GastrointestinalStructureRole::Duodenum);
    const bool is_small = (role == GastrointestinalStructureRole::Jejunum || role == GastrointestinalStructureRole::Ileum);
    const bool is_taenia = (role == GastrointestinalStructureRole::TaeniaeColi);
    const bool is_large = (role == GastrointestinalStructureRole::Cecum ||
                           role == GastrointestinalStructureRole::VermiformAppendix ||
                           role == GastrointestinalStructureRole::AscendingColon ||
                           role == GastrointestinalStructureRole::TransverseColon ||
                           role == GastrointestinalStructureRole::DescendingSigmoidColon ||
                           role == GastrointestinalStructureRole::Rectum || is_taenia);
    const bool is_mes = (role == GastrointestinalStructureRole::MesenteryPeritoneum);
    const bool is_ves = (role == GastrointestinalStructureRole::GiArterialArcade ||
                         role == GastrointestinalStructureRole::GiVenousArcade);

    if (opt.view_mode == GastrointestinalViewMode::MesentericVascularOnly && !is_ves) continue;
    if (opt.view_mode == GastrointestinalViewMode::LowerGiColonFocus && !is_large && !is_ves && !is_mes) continue;
    if (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway && !is_upper && !is_ves) continue;
    if (is_upper && !opt.include_upper_gi) continue;
    if (is_small && !opt.include_small_intestine) continue;
    if (is_large && !is_taenia && !opt.include_large_intestine) continue;
    if (is_taenia && (!opt.include_large_intestine || !opt.include_taeniae_coli)) continue;
    if (is_mes && !opt.include_mesentery) continue;
    if (is_ves && !opt.include_gi_vessels) continue;

    const int grp = is_upper ? 0 : (is_small ? 1 : (is_large ? 2 : (is_mes ? 3 : 4)));
    tasks.push_back({&s, role, grp, is_upper, is_small, is_taenia, is_large, is_mes, is_ves});
  }

  std::vector<size_t> exec_order(tasks.size());
  std::iota(exec_order.begin(), exec_order.end(), 0u);
  std::sort(exec_order.begin(), exec_order.end(), [&](size_t a, size_t b) {
    return (tasks[a].src->num_verts != tasks[b].src->num_verts) ? (tasks[a].src->num_verts > tasks[b].src->num_verts) : (a < b);
  });

  std::vector<PreparedGiSubmesh> prep_main(tasks.size()), prep_mucosa(tasks.size()), prep_rim(tasks.size());
  std::vector<std::vector<PreparedGiSubmesh>> prep_rugae_tubes(tasks.size());
  std::vector<size_t> task_pushes(tasks.size(), 0u), task_proc_cnt(tasks.size(), 0u);
  std::vector<V3> task_duod_ctr(tasks.size());
  std::vector<uint8_t> task_has_duod(tasks.size(), 0u);

  bs::parallel_for(0u, exec_order.size(), [&](size_t ei) {
    const size_t ti = exec_order[ei];
    const auto& tk = tasks[ti];
    const auto& s = *tk.src;
    const size_t nv = s.num_verts;
    const float cyc_w = (tk.role == GastrointestinalStructureRole::Stomach) ? res.physio.gastric_distension_01
                                                                            : res.physio.peristaltic_wave_01;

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

    if (tk.role == GastrointestinalStructureRole::Rectum && male_w < 0.99f && nv > 0u) {
      const float fem_w = 1.0f - male_w;
      float r_ymn = 1e9f, r_ymx = -1e9f;
      for (const auto& pp : pts) { r_ymn = std::min(r_ymn, pp.y); r_ymx = std::max(r_ymx, pp.y); }
      const float r_yspan = std::max(0.03f, r_ymx - r_ymn);
      for (auto& pp : pts) {
        const float u = std::clamp((pp.y - r_ymn) / r_yspan, 0.0f, 1.0f);
        const float w_mid = std::pow(std::max(0.0f, std::sin(kPi * u)), 1.15f);
        pp.z -= 0.0085f * fem_w * w_mid * h_scale;
        if (pp.z > seg_ctr.z - 0.004f) {
          pp.z = (seg_ctr.z - 0.004f) + (pp.z - (seg_ctr.z - 0.004f)) * (1.0f - 0.14f * fem_w * w_mid);
        }
      }
    }

    std::vector<uint32_t> tris = s.indices;
    strip_back_to_back_tris_det(tris);
    std::vector<uint8_t> mat_out = s.mat_id, ao_out = s.ao, ja_out = s.joint_id, jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0u; i < nv && i < s.joint_w_a.size(); ++i) wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;

    cap_open_boundary_loops_det(pts, tris, mat_out, ao_out, ja_out, jb_out, wa_f);
    const size_t nv_live = pts.size();

    CsrAdjacency adj;
    const bool is_haustrated = (tk.role == GastrointestinalStructureRole::Cecum ||
                                tk.role == GastrointestinalStructureRole::AscendingColon ||
                                tk.role == GastrointestinalStructureRole::TransverseColon ||
                                tk.role == GastrointestinalStructureRole::DescendingSigmoidColon);
    const bool is_smooth_organ = tk.is_upper || tk.is_small || (tk.is_large && !tk.is_taenia);
    if (is_smooth_organ && !tris.empty()) {
      adj.build(nv_live, tris);
      refine_gi_tube_surface(pts, ao_out, adj, tris, is_haustrated);
    }

    if (opt.enforce_abdominopelvic_clearance && abd_wall.valid) {
      constexpr int kNB = 32;
      float y0 = 1e9f, y1 = -1e9f;
      for (const auto& p : pts) { y0 = std::min(y0, p.y); y1 = std::max(y1, p.y); }
      const float y_span = std::max(0.02f, y1 - y0), z_floor = abd_ctr.z - 0.015f;
      std::array<float, kNB> slice_dz{};
      slice_dz.fill(0.0f);
      size_t ahits = 0u;
      for (size_t i = 0u; i < nv_live; ++i) {
        const float z_lim = std::max(z_floor, abd_wall.eval(pts[i].x, pts[i].y) - 0.0045f);
        if (pts[i].z > z_lim) {
          const int b = std::clamp(static_cast<int>(std::floor((pts[i].y - y0) / y_span * (kNB - 1))), 0, kNB - 1);
          slice_dz[b] = std::min(slice_dz[b], std::max(-0.026f, z_lim - pts[i].z));
          ++ahits;
        }
      }
      if (ahits > 0u) {
        for (int sm = 0; sm < 4; ++sm) {
          auto nxt = slice_dz;
          for (int b = 0; b < kNB; ++b) {
            nxt[b] = std::min(slice_dz[b], 0.25f * slice_dz[std::max(0, b - 1)] + 0.50f * slice_dz[b] +
                                               0.25f * slice_dz[std::min(kNB - 1, b + 1)]);
          }
          slice_dz = nxt;
        }
        for (size_t i = 0u; i < nv_live; ++i) {
          const float fb = std::clamp((pts[i].y - y0) / y_span, 0.0f, 1.0f) * static_cast<float>(kNB - 1);
          const int b0 = std::min(kNB - 2, static_cast<int>(std::floor(fb)));
          const float t = fb - static_cast<float>(b0);
          pts[i].z += slice_dz[b0] * (1.0f - t) + slice_dz[b0 + 1] * t;
        }
        task_pushes[ti] += ahits;
      }
    }

    if (opt.enforce_abdominopelvic_clearance) {
      if (!bone_grid.samples.empty()) {
        const bool is_tube = (tk.role == GastrointestinalStructureRole::Esophagus || tk.is_ves || tk.is_taenia);
        const float clr_m = (tk.role == GastrointestinalStructureRole::Rectum ||
                             tk.role == GastrointestinalStructureRole::Duodenum) ? 0.0032f : 0.0026f;
        const std::vector<V3> orig_pts = pts;
        std::vector<uint8_t> near_mask(nv_live, 1u);
        auto run_clr = [&](float g_hi, float g_lo, float max_step, bool count) {
          size_t tot = 0u;
          for (int pass = 0; pass < 14; ++pass) {
            size_t moved = 0u;
            const float gain = (pass < 8) ? g_hi : g_lo;
            for (size_t i = 0u; i < nv_live; ++i) {
              if (pass > 0 && !near_mask[i]) continue;
              BoneSpatialHash::Sample bs{}; float bd = 0.0f;
              if (bone_grid.nearest(pts[i], 0.017f, bs, bd)) {
                const std::string& bn = skel.parts[bs.part_idx].name;
                const bool is_axial =
                    (bn.size() >= 2u && (bn[0] == 'T' || bn[0] == 'L' || bn[0] == 'C') &&
                     std::isdigit(static_cast<unsigned char>(bn[1]))) ||
                    bn == "Sacrum" || bn == "CoccyxCo1ToCo4";
                const float t_pelv = std::clamp(
                    (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bone_grid.pelv_ctr.y), 0.0f, 1.0f);
                const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bone_grid.pelv_ctr.z * t_pelv;
                const V3 pdir = (is_axial || is_tube) ? bs.norm : norm3(V3{0.0f, bs.pos.y, cav_z} - bs.pos);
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
        const size_t total_moved = run_clr(1.0f, 0.72f, 0.015f, true);
        if (!is_tube && total_moved > 0u && !tris.empty()) {
          if (adj.off.size() != nv_live + 1u) adj.build(nv_live, tris);
          std::vector<V3> disp(nv_live), tmp(nv_live);
          for (size_t i = 0u; i < nv_live; ++i) disp[i] = pts[i] - orig_pts[i];
          for (int sm = 0; sm < 5; ++sm) {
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
          run_clr(0.90f, 0.65f, 0.014f, false);
        }
      }
      const bool check_diaph = (tk.role == GastrointestinalStructureRole::Stomach ||
                                tk.role == GastrointestinalStructureRole::AscendingColon ||
                                tk.role == GastrointestinalStructureRole::TransverseColon ||
                                tk.role == GastrointestinalStructureRole::DescendingSigmoidColon);
      if (check_diaph && diaph_ceil.valid) {
        size_t dhits = 0u;
        for (size_t i = 0u; i < nv_live; ++i) {
          const float y_lim = diaph_ceil.eval(pts[i].x, pts[i].z) - 0.0018f;
          if (pts[i].y > y_lim) { pts[i].y = y_lim; ++dhits; }
        }
        task_pushes[ti] += dhits;
      }
    }

    if ((tk.is_upper || tk.is_small) && adj.off.size() == nv_live + 1u) {
      const bool is_tube_u = (tk.role == GastrointestinalStructureRole::Esophagus);
      const float clr_u = (tk.role == GastrointestinalStructureRole::Duodenum) ? 0.0032f : 0.0026f;
      const bool use_dc = opt.enforce_abdominopelvic_clearance && (tk.role == GastrointestinalStructureRole::Stomach);
      unfold_gi_folded_faces(pts, tris, adj, opt.enforce_abdominopelvic_clearance ? &bone_grid : nullptr,
                             skel, abd_ctr, is_tube_u, clr_u, use_dc ? &diaph_ceil : nullptr);
    }

    if (tk.role == GastrointestinalStructureRole::Duodenum) { task_duod_ctr[ti] = seg_ctr; task_has_duod[ti] = 1u; }

    const bool cut_stom = (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) &&
                          (tk.role == GastrointestinalStructureRole::Stomach);
    const bool cut_duod = (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway) &&
                          (tk.role == GastrointestinalStructureRole::Duodenum);
    if (cut_stom || cut_duod) {
      const float z_cut = seg_ctr.z + (cut_stom ? 0.006f : 0.002f);
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = z_cut;
        pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 210.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 210.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Lumbar));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t tri_i = 0u; tri_i + 2u < tris.size(); tri_i += 3u) {
        const uint32_t tv[3] = {tris[tri_i], tris[tri_i + 1u], tris[tri_i + 2u]};
        const float sd[3] = {z_cut - pts[tv[0]].z, z_cut - pts[tv[1]].z, z_cut - pts[tv[2]].z};
        uint32_t poly[4], cv[2]; int pn = 0, cn = 0;
        for (int e = 0; e < 3; ++e) {
          const int ne = (e + 1) % 3;
          const bool in0 = (sd[e] >= 0.0f), in1 = (sd[ne] >= 0.0f);
          if (in0) poly[pn++] = tv[e];
          if (in0 != in1) {
            const uint32_t nid = interp_v(tv[e], tv[ne], std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0f, 1.0f));
            poly[pn++] = nid;
            if (cn < 2) cv[cn++] = nid;
          }
        }
        if (pn >= 3) {
          clipped.insert(clipped.end(), {poly[0], poly[1], poly[2]});
          if (pn == 4) clipped.insert(clipped.end(), {poly[0], poly[2], poly[3]});
          if (cn == 2) cut_edges.emplace_back(cv[0], cv[1]);
        }
      }
      tris = std::move(clipped);

      const size_t nv_c = pts.size();
      const std::vector<V3> out_n = compute_smooth_normals_det(pts, tris);
      std::vector<V3> muc_pts(nv_c);
      std::vector<uint8_t> muc_ao(nv_c, 200u);
      for (size_t i = 0u; i < nv_c; ++i) {
        const V3 n_in = out_n[i] * -1.0f;
        const float rim_taper = std::clamp((z_cut - pts[i].z) / 0.010f, 0.0f, 1.0f);
        const float ph_s = pts[i].x * 310.0f + std::sin(pts[i].y * 135.0f) * 2.4f + pts[i].y * 115.0f;
        const float fold = cut_stom ? (0.65f * std::sin(ph_s) + 0.35f * std::cos(ph_s * 2.0f))
                                    : std::sin(pts[i].y * 440.0f + pts[i].x * 165.0f);
        const float base_wall = cut_stom ? 0.0028f : 0.0020f;
        const float rugae_amp = (cut_stom ? 0.0038f : 0.0016f) * rim_taper;
        V3 mp = pts[i] + n_in * (base_wall + rugae_amp * (0.5f + 0.5f * fold));
        if (rim_taper < 0.05f) mp.z = z_cut;
        muc_pts[i] = mp;
        muc_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(122.0f + 118.0f * (0.5f + 0.5f * fold)), 72L, 250L));
      }
      std::vector<uint32_t> muc_tris = tris;
      for (size_t tri_i = 0u; tri_i + 2u < muc_tris.size(); tri_i += 3u) std::swap(muc_tris[tri_i + 1u], muc_tris[tri_i + 2u]);
      auto& muc = prep_mucosa[ti];
      muc.nrm = compute_smooth_normals_det(muc_pts, muc_tris);
      muc.pts = std::move(muc_pts); muc.tris = std::move(muc_tris);
      muc.mat.assign(nv_c, static_cast<uint8_t>(BoneMaterialKind::GiGastricMucosa));
      muc.ao = std::move(muc_ao); muc.ja = ja_out; muc.jb = jb_out; muc.wa = wa_f;
      muc.dst_group = 0; muc.active = true;

      // Sculpted longitudinal gastric rugae primary crest RMF sweeps along opened posterior lumen!
      if (cut_stom && muc.pts.size() > 60u) {
        float x_mn = 1e9f, x_mx = -1e9f, y_mn = 1e9f, y_mx = -1e9f;
        for (const auto& mp : muc.pts) {
          if (mp.z < z_cut - 0.006f) {
            x_mn = std::min(x_mn, mp.x); x_mx = std::max(x_mx, mp.x);
            y_mn = std::min(y_mn, mp.y); y_mx = std::max(y_mx, mp.y);
          }
        }
        if (x_mx > x_mn + 0.025f && y_mx > y_mn + 0.030f) {
          const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar), j_th = static_cast<uint8_t>(RigJointId::Thorax);
          constexpr int kNumRugae = 5;
          for (int ri = 0; ri < kNumRugae; ++ri) {
            const float fx = 0.22f + 0.56f * (static_cast<float>(ri) / static_cast<float>(kNumRugae - 1));
            std::vector<V3> spine;
            spine.reserve(10u);
            for (int k = 0; k < 10; ++k) {
              const float u = static_cast<float>(k) / 9.0f;
              const float tx = x_mn + (x_mx - x_mn) * std::clamp(fx + 0.08f * std::sin(u * 2.6f + ri * 0.9f), 0.14f, 0.86f);
              const float ty = y_mn + (y_mx - y_mn) * (0.14f + 0.72f * u);
              V3 best_p = muc.pts[0], best_n{0.0f, 0.0f, 1.0f};
              float best_d2 = 1e9f;
              for (size_t vi = 0u; vi < muc.pts.size(); ++vi) {
                if (muc.pts[vi].z > z_cut - 0.005f) continue;
                const float dx = muc.pts[vi].x - tx, dy = muc.pts[vi].y - ty;
                const float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_p = muc.pts[vi]; best_n = muc.nrm[vi]; }
              }
              if (best_d2 < 0.0004f) {
                V3 rp = best_p + best_n * (0.0011f * h_scale);
                rp.z = std::min(rp.z, z_cut - 0.0030f);
                spine.push_back(rp);
              }
            }
            if (spine.size() >= 4u) {
              for (int sm = 0; sm < 2; ++sm) {
                auto nxt = spine;
                for (size_t k = 1u; k + 1u < spine.size(); ++k) {
                  nxt[k] = spine[k - 1u] * 0.25f + spine[k] * 0.50f + spine[k + 1u] * 0.25f;
                }
                spine.swap(nxt);
              }
              prep_rugae_tubes[ti].push_back(build_rmf_tube_sweep(
                  spine, 0.0015f * h_scale, 0.0013f * h_scale, 7,
                  BoneMaterialKind::GiGastricMucosa, 232u, j_lu, j_th, 0.55f, 0));
            }
          }
        }
      }

      if (!cut_edges.empty()) {
        auto& rim = prep_rim[ti];
        rim.pts.reserve(cut_edges.size() * 4u);
        rim.tris.reserve(cut_edges.size() * 6u);
        for (const auto& [ea, eb] : cut_edges) {
          const uint32_t base = static_cast<uint32_t>(rim.pts.size());
          rim.pts.insert(rim.pts.end(), {pts[ea], pts[eb], muc.pts[eb], muc.pts[ea]});
          const V3 cr = cross3(rim.pts[base + 1u] - rim.pts[base], rim.pts[base + 2u] - rim.pts[base]);
          if (cr.z >= 0.0f) rim.tris.insert(rim.tris.end(), {base, base + 1u, base + 2u, base, base + 2u, base + 3u});
          else rim.tris.insert(rim.tris.end(), {base, base + 2u, base + 1u, base, base + 3u, base + 2u});
        }
        const size_t nrv = rim.pts.size();
        const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
        rim.nrm = compute_smooth_normals_det(rim.pts, rim.tris);
        rim.mat.assign(nrv, static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa));
        rim.ao.assign(nrv, 224u); rim.ja.assign(nrv, j_lu); rim.jb.assign(nrv, j_lu); rim.wa.assign(nrv, 1.0f);
        rim.dst_group = 0; rim.active = true;
      }
      ++task_proc_cnt[ti];
    }

    auto& out = prep_main[ti];
    out.nrm = compute_smooth_normals_det(pts, tris);
    if (is_smooth_organ && !(cut_stom || cut_duod) && adj.off.size() == pts.size() + 1u) {
      smooth_normals_crease_preserving(out.nrm, adj, 1, 0.72f, 0.20f);
    }
    out.pts = std::move(pts); out.tris = std::move(tris);
    out.mat = std::move(mat_out); out.ao = std::move(ao_out);
    out.ja = std::move(ja_out); out.jb = std::move(jb_out); out.wa = std::move(wa_f);
    out.dst_group = tk.dst_group; out.active = true;
  }, 1u);

  MeshAccum acc_upper, acc_small, acc_large, acc_mes, acc_ves;
  acc_upper.init("FMA7148", "Organ_UpperGI", BoneMaterialKind::GiStomachWall, 34.0f);
  acc_small.init("FMA7200", "Organ_SmallIntestine", BoneMaterialKind::GiSmallIntestine, 25.0f);
  acc_large.init("FMA7201", "Organ_LargeIntestine", BoneMaterialKind::GiColonWall, 18.0f);
  acc_mes.init("FMA20570", "Organ_GiMesentery", BoneMaterialKind::GiMesenteryAdipose, -75.0f);
  acc_ves.init("FMA14749", "Organ_GiVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  MeshAccum* groups[5] = {&acc_upper, &acc_small, &acc_large, &acc_mes, &acc_ves};

  V3 duod_ctr_live{}; bool have_duod = false;
  for (size_t ti = 0u; ti < tasks.size(); ++ti) {
    res.clearance_pushes += task_pushes[ti];
    res.procedural_structures_built += task_proc_cnt[ti];
    if (task_has_duod[ti]) { duod_ctr_live = task_duod_ctr[ti]; have_duod = true; }
    if (prep_mucosa[ti].active) append_prepared_gi(acc_upper, prep_mucosa[ti]);
    for (const auto& rt : prep_rugae_tubes[ti]) if (rt.active) append_prepared_gi(acc_upper, rt);
    if (prep_rim[ti].active) append_prepared_gi(acc_upper, prep_rim[ti]);
    if (prep_main[ti].active) { append_prepared_gi(*groups[prep_main[ti].dst_group], prep_main[ti]); ++res.atlas_structures_built; }
  }

  if (opt.view_mode == GastrointestinalViewMode::GastricDuodenalCutaway && opt.include_upper_gi && have_duod) {
    const V3 pap_pos = duod_ctr_live + V3{-0.014f * h_scale, 0.002f * h_scale, -0.002f * h_scale};
    const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
    append_ellipsoid_node(acc_upper, pap_pos,
                          V3{0.0045f * h_scale, 0.0f, 0.0f}, V3{0.0f, 0.0055f * h_scale, 0.0f},
                          V3{0.0f, 0.0f, 0.0042f * h_scale}, BoneMaterialKind::BiliaryDuct, j_lu, j_lu, 1.0f);
    std::array<PreparedGiSubmesh, 7> plicae_subs{};
    bs::parallel_for(0u, 7u, [&](size_t idx) {
      const float fy = static_cast<float>(static_cast<int>(idx) - 3) * 0.0068f * h_scale;
      std::vector<V3> fold_arc;
      fold_arc.reserve(11u);
      for (int k = 0; k <= 10; ++k) {
        const float a = -0.45f * kPi + (static_cast<float>(k) / 10.0f) * 0.90f * kPi;
        fold_arc.push_back(duod_ctr_live + V3{(-0.014f + std::sin(a) * 0.0115f) * h_scale,
                                              fy + std::cos(a) * 0.0014f * h_scale,
                                              (-0.003f - std::cos(a) * 0.0085f) * h_scale});
      }
      plicae_subs[idx] = build_rmf_tube_sweep(fold_arc, 0.0014f * h_scale, 0.0014f * h_scale, 7,
                                              BoneMaterialKind::GiSmallIntestine, 212u, j_lu, j_lu, 1.0f, 0);
    }, 1u);
    for (const auto& ps : plicae_subs) if (ps.active) append_prepared_gi(acc_upper, ps);
    ++res.procedural_structures_built;
  }

  for (MeshAccum* acc : groups) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;
  if (opt.emit_audit_warnings) (void)audit_gastrointestinal_abdominopelvic_clearance(skel, 1.0f, true);
  return res;
}

OrganThoracicClearanceReport audit_gastrointestinal_abdominopelvic_clearance(
    const ProceduralSkeleton& skel, float penetration_tol_mm, bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  FastBoneGrid bg;
  bg.build(skel, true);
  if (bg.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f, 0.010f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  std::vector<const ProceduralBoneMesh*> gi_parts;
  for (const auto& pt : skel.parts) if (is_gastrointestinal_organ_part(pt.name)) gi_parts.push_back(&pt);
  std::vector<OrganThoracicClearanceReport> part_reps(gi_parts.size());
  bs::parallel_for(0u, gi_parts.size(), [&](size_t pi) {
    const auto& pt = *gi_parts[pi];
    auto& pr = part_reps[pi];
    const bool is_ves = (pt.name == "Organ_GiVessels");
    const size_t nv = pt.positions.size() / 3u;
    pr.total_organ_verts = nv;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const uint8_t vm = (i < pt.vertex_material.size()) ? pt.vertex_material[i] : static_cast<uint8_t>(pt.material);
      const bool is_tube = is_ves || vm == static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa) ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::GiTaeniaColi);
      BoneSpatialHash::Sample bs{}; float bd = 0.0f;
      if (bg.nearest(p, 0.012f, bs, bd)) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const bool is_axial =
            (bname.size() >= 2u && (bname[0] == 'T' || bname[0] == 'L' || bname[0] == 'C') &&
             std::isdigit(static_cast<unsigned char>(bname[1]))) ||
            bname == "Sacrum" || bname == "CoccyxCo1ToCo4";
        const float t_pelv = std::clamp(
            (abd_ctr.y - bs.pos.y) / std::max(0.08f, abd_ctr.y - bg.pelv_ctr.y), 0.0f, 1.0f);
        const float cav_z = abd_ctr.z * (1.0f - t_pelv) + bg.pelv_ctr.z * t_pelv;
        const V3 ref_dir = (is_axial || is_tube) ? bs.norm : norm3(V3{0.0f, bs.pos.y, cav_z} - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") pr.min_sternal_clearance_mm = std::min(pr.min_sternal_clearance_mm, sd * 1000.0f);
        if (is_axial) pr.min_spine_clearance_mm = std::min(pr.min_spine_clearance_mm, sd * 1000.0f);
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
    std::fprintf(stderr, "[bs_gi_validator] WARNING: %zu GI vertices penetrate abdominopelvic bone "
                         "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

GastrointestinalAnatomyReport audit_gastrointestinal_anatomy(const ProceduralSkeleton& skel, const BodyGenome& /*genome*/) {
  GastrointestinalAnatomyReport rep{};
  const ProceduralBoneMesh *up = nullptr, *sm = nullptr, *lg = nullptr, *panc = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_UpperGI") up = &pt;
    else if (pt.name == "Organ_SmallIntestine") sm = &pt;
    else if (pt.name == "Organ_LargeIntestine") lg = &pt;
    else if (pt.name == "Organ_Pancreas") panc = &pt;
  }
  auto mat_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> float {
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
  auto collect_pts = [](const ProceduralBoneMesh* m, uint8_t filter_mat) -> std::vector<V3> {
    std::vector<V3> out;
    if (!m || m->positions.empty()) return out;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      out.push_back({m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]});
    }
    return out;
  };
  auto cloud_gap_mm = [](const std::vector<V3>& a, const std::vector<V3>& b) -> float {
    if (a.empty() || b.empty()) return 999.0f;
    const size_t sa = std::max<size_t>(1u, a.size() / 600u), sb = std::max<size_t>(1u, b.size() / 600u);
    float best = 1e9f;
    for (size_t i = 0u; i < a.size(); i += sa)
      for (size_t j = 0u; j < b.size(); j += sb) best = std::min(best, len3(a[i] - b[j]));
    return best * 1000.0f;
  };

  const uint8_t m_esoph = static_cast<uint8_t>(BoneMaterialKind::GiEsophagusMucosa);
  const uint8_t m_stom = static_cast<uint8_t>(BoneMaterialKind::GiStomachWall);
  const uint8_t m_sm = static_cast<uint8_t>(BoneMaterialKind::GiSmallIntestine);
  const uint8_t m_col = static_cast<uint8_t>(BoneMaterialKind::GiColonWall);
  const uint8_t m_rect = static_cast<uint8_t>(BoneMaterialKind::GiRectumWall);

  rep.esophagus_volume_cm3 = mat_vol_cm3(up, m_esoph);
  rep.stomach_volume_cm3 = mat_vol_cm3(up, m_stom);
  rep.duodenum_volume_cm3 = mat_vol_cm3(up, m_sm);
  rep.small_intestine_volume_cm3 = mat_vol_cm3(sm, 0u);
  rep.large_intestine_volume_cm3 = mat_vol_cm3(lg, m_col);
  rep.rectum_volume_cm3 = mat_vol_cm3(lg, m_rect);

  const auto p_esoph = collect_pts(up, m_esoph), p_stom = collect_pts(up, m_stom), p_duod = collect_pts(up, m_sm);
  const auto p_small = collect_pts(sm, 0u), p_col = collect_pts(lg, m_col), p_rect = collect_pts(lg, m_rect);
  const auto p_panc = collect_pts(panc, 0u);

  rep.esophagus_to_stomach_gap_mm = cloud_gap_mm(p_esoph, p_stom);
  rep.stomach_to_duodenum_gap_mm = cloud_gap_mm(p_stom, p_duod);
  rep.duodenum_to_small_bowel_gap_mm = cloud_gap_mm(p_duod, p_small);
  rep.small_to_large_bowel_gap_mm = cloud_gap_mm(p_small, p_col);
  rep.duodenum_to_pancreas_gap_mm = cloud_gap_mm(p_duod, p_panc);

  if (!p_rect.empty()) {
    float sx = 0.0f;
    for (const auto& p : p_rect) sx += p.x;
    rep.rectum_centroid_x_mm = (sx / static_cast<float>(p_rect.size())) * 1000.0f;
  }
  LiveDiaphCeiling dc;
  dc.build(skel);
  if (dc.valid) {
    for (const auto& p : p_stom) if (p.y > dc.eval(p.x, p.z) + 0.001f) ++rep.diaphragm_piercing_verts;
    for (const auto& p : p_col)  if (p.y > dc.eval(p.x, p.z) + 0.001f) ++rep.diaphragm_piercing_verts;
  }
  rep.valid = (rep.stomach_volume_cm3 > 200.0f && rep.large_intestine_volume_cm3 > 400.0f);
  return rep;
}

}  // namespace bs::anatomy
