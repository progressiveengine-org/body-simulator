// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 2: 5 Lung Lobes, Larynx, Trachea, 19-Segment Bronchial Tree, Diaphragm & Parietal Pleura.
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

/// Deterministically removes exact duplicate opposite-wound sliver triangle pairs {(a,b,c),(a,c,b)}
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
  std::vector<uint32_t> off;
  std::vector<uint32_t> nbrs;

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

/// Parallel-built L1-cache-resident deterministic CSR 3D spatial grid for O(1) thoracic bone queries.
struct FastBoneGrid {
  float cell = 0.018f;
  float inv_cell = 1.0f / 0.018f;
  V3 bmin{}, bmax{};
  int nx = 0, ny = 0, nz = 0;
  std::vector<BoneSpatialHash::Sample> samples;
  std::vector<uint32_t> cell_off;
  std::vector<uint32_t> cell_items;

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

struct PreparedRespSubmesh {
  std::vector<V3> pts, nrm;
  std::vector<uint32_t> tris;
  std::vector<uint8_t> mat, ao, ja, jb;
  std::vector<float> wa;
  std::vector<int8_t> fiber_oct;
  int dst_group = -1;  // 0=lung_r, 1=lung_l, 2=trach, 3=bronch, 4=diaph, 5=pleura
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

/// Deterministic crease-preserving normal smoothing (preserves sharp fissure lips & cutaway rims).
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
        V3 acc{0.0f, 0.0f, 0.0f};
        float wt = 0.0f;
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

void append_prepared_submesh(MeshAccum& dst, const PreparedRespSubmesh& sub) {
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
    m.vertex_joint_id_b.push_back((i < sub.jb.size()) ? sub.jb[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_w_a.push_back((i < sub.wa.size()) ? sub.wa[i] : 0.5f);
  }
  if (sub.fiber_oct.size() == nv * 2u) {
    const size_t prev_nv = static_cast<size_t>(base);
    if (m.vertex_fiber_oct.size() < prev_nv * 2u) m.vertex_fiber_oct.resize(prev_nv * 2u, 0);
    m.vertex_fiber_oct.insert(m.vertex_fiber_oct.end(), sub.fiber_oct.begin(), sub.fiber_oct.end());
  }
  m.indices.reserve(m.indices.size() + sub.tris.size());
  for (size_t i = 0u; i + 2u < sub.tris.size(); i += 3u) {
    const uint32_t a = sub.tris[i], b = sub.tris[i + 1u], c = sub.tris[i + 2u];
    if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
      m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
    }
  }
}

void merge_mesh_accum(MeshAccum& dst, const MeshAccum& src) {
  const auto& sm = src.mesh;
  if (sm.positions.empty() || sm.indices.empty()) return;
  auto& dm = dst.mesh;
  const uint32_t base = static_cast<uint32_t>(dm.positions.size() / 3u);
  dm.positions.insert(dm.positions.end(), sm.positions.begin(), sm.positions.end());
  dm.normals.insert(dm.normals.end(), sm.normals.begin(), sm.normals.end());
  dm.vertex_ao.insert(dm.vertex_ao.end(), sm.vertex_ao.begin(), sm.vertex_ao.end());
  dm.vertex_material.insert(dm.vertex_material.end(), sm.vertex_material.begin(), sm.vertex_material.end());
  dm.vertex_joint_id.insert(dm.vertex_joint_id.end(), sm.vertex_joint_id.begin(), sm.vertex_joint_id.end());
  dm.vertex_joint_id_b.insert(dm.vertex_joint_id_b.end(), sm.vertex_joint_id_b.begin(), sm.vertex_joint_id_b.end());
  dm.vertex_joint_w_a.insert(dm.vertex_joint_w_a.end(), sm.vertex_joint_w_a.begin(), sm.vertex_joint_w_a.end());
  dm.indices.reserve(dm.indices.size() + sm.indices.size());
  for (uint32_t idx : sm.indices) dm.indices.push_back(base + idx);
}

/// Emits a watertight outward-wound double-reflection RMF tube with smooth dome caps (0 open edges, 0 twist kinks).
void append_rmf_tube(
    MeshAccum& acc, const std::vector<V3>& path, float r0, float r1, int segs,
    BoneMaterialKind mat, uint8_t ao_val, uint8_t j_a, uint8_t j_b, float w_a) {
  const size_t np = path.size();
  if (np < 2u || segs < 5) return;
  std::vector<V3> tang(np), r_vec(np), s_vec(np);
  for (size_t i = 0u; i < np; ++i) {
    tang[i] = (i == 0u) ? norm3(path[1] - path[0])
                        : ((i + 1u == np) ? norm3(path[np - 1u] - path[np - 2u]) : norm3(path[i + 1u] - path[i - 1u]));
  }
  const V3 ref0 = (std::fabs(tang[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 r_ax = norm3(ref0 - tang[0] * dot3(ref0, tang[0]));
  r_vec[0] = r_ax;
  s_vec[0] = norm3(cross3(tang[0], r_ax));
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
    r_vec[i + 1u] = r_ax;
    s_vec[i + 1u] = norm3(cross3(tang[i + 1u], r_ax));
  }

  const size_t n_rings = np + 2u;
  PreparedRespSubmesh sub{};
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
  sub.mat.assign(nv, static_cast<uint8_t>(mat));
  sub.ao.assign(nv, ao_val); sub.ja.assign(nv, j_a); sub.jb.assign(nv, j_b); sub.wa.assign(nv, w_a);
  append_prepared_submesh(acc, sub);
}

/// Builds a smooth beveled coronal cutaway cap facing +Z (anterior viewer) for spongy alveolar parenchyma.
PreparedRespSubmesh build_coronal_cut_face(
    const std::vector<V3>& cut_pts, float z_cut, float recess_m,
    uint8_t rim_mat, uint8_t core_mat, uint8_t jid_a, uint8_t jid_b, float wa_val) {
  PreparedRespSubmesh sub{};
  if (cut_pts.size() < 16u) return sub;
  float xc = 0.0f, yc = 0.0f, xmin = 1e9f, xmax = -1e9f, ymin = 1e9f, ymax = -1e9f;
  for (const auto& p : cut_pts) {
    xc += p.x; yc += p.y;
    xmin = std::min(xmin, p.x); xmax = std::max(xmax, p.x);
    ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
  }
  xc /= static_cast<float>(cut_pts.size()); yc /= static_cast<float>(cut_pts.size());
  const float span_x = xmax - xmin, span_y = ymax - ymin;
  if (span_x < 0.012f || span_y < 0.012f) return sub;

  constexpr int kAng = 96, kRad = 14;
  std::array<float, kAng> r_bin{};
  r_bin.fill(0.0f);
  for (const auto& p : cut_pts) {
    const float dx = p.x - xc, dy = p.y - yc;
    const int bi = std::clamp(static_cast<int>(std::floor((std::atan2(dy, dx) + kPi) / (2.0f * kPi) * kAng)), 0, kAng - 1);
    r_bin[bi] = std::max(r_bin[bi], std::hypot(dx, dy));
  }
  const float fb_r = 0.36f * std::min(span_x, span_y);
  for (int i = 0; i < kAng; ++i) {
    if (r_bin[i] < 0.004f) {
      float s = 0.0f; int c = 0;
      for (int d = -4; d <= 4; ++d) {
        const float v = r_bin[(i + d + kAng) % kAng];
        if (v >= 0.004f) { s += v; ++c; }
      }
      r_bin[i] = (c > 0) ? (s / static_cast<float>(c)) : fb_r;
    }
  }
  for (int sm = 0; sm < 3; ++sm) {
    auto tmp = r_bin;
    for (int i = 0; i < kAng; ++i) {
      r_bin[i] = 0.25f * tmp[(i + kAng - 1) % kAng] + 0.50f * tmp[i] + 0.25f * tmp[(i + 1) % kAng];
    }
  }
  const size_t nv = static_cast<size_t>(1 + kRad * kAng);
  sub.pts.resize(nv); sub.mat.assign(nv, core_mat); sub.ao.assign(nv, 218u);
  sub.ja.assign(nv, jid_a); sub.jb.assign(nv, jid_b); sub.wa.assign(nv, wa_val);
  sub.pts[0] = {xc, yc, z_cut - recess_m};
  for (int ir = 0; ir < kRad; ++ir) {
    const float u = static_cast<float>(ir + 1) / static_cast<float>(kRad);
    const float z_off = -recess_m * (1.0f - std::pow(u, 3.2f));
    const bool is_rim = (ir >= kRad - 2);
    for (int ia = 0; ia < kAng; ++ia) {
      const float ang = -kPi + (2.0f * kPi * static_cast<float>(ia)) / static_cast<float>(kAng);
      const float rr = r_bin[ia] * u * 0.992f;
      const size_t vi = static_cast<size_t>(1 + ir * kAng + ia);
      sub.pts[vi] = {xc + std::cos(ang) * rr, yc + std::sin(ang) * rr, z_cut + z_off};
      sub.mat[vi] = is_rim ? rim_mat : core_mat;
      sub.ao[vi] = is_rim ? 236u : static_cast<uint8_t>(std::clamp(std::lround(196.0f + 38.0f * u), 170L, 240L));
    }
  }
  sub.tris.reserve(static_cast<size_t>(kAng * (1 + (kRad - 1) * 2) * 3));
  for (int ia = 0; ia < kAng; ++ia) {
    sub.tris.insert(sub.tris.end(), {0u, static_cast<uint32_t>(1 + ia), static_cast<uint32_t>(1 + (ia + 1) % kAng)});
  }
  for (int ir = 0; ir + 1 < kRad; ++ir) {
    for (int ia = 0; ia < kAng; ++ia) {
      const int na = (ia + 1) % kAng;
      const uint32_t a = static_cast<uint32_t>(1 + ir * kAng + ia);
      const uint32_t b = static_cast<uint32_t>(1 + ir * kAng + na);
      const uint32_t c = static_cast<uint32_t>(1 + (ir + 1) * kAng + ia);
      const uint32_t d = static_cast<uint32_t>(1 + (ir + 1) * kAng + na);
      sub.tris.insert(sub.tris.end(), {a, c, d, a, d, b});
    }
  }
  sub.nrm = compute_smooth_normals_det(sub.pts, sub.tris);
  sub.active = true;
  return sub;
}

/// Refines smooth interlobar fissure contours (oblique & horizontal fissures) via volume-preserving Taubin smoothing.
void refine_lung_interlobar_fissures(
    std::vector<V3>& pts, std::vector<uint8_t>& ao, const CsrAdjacency& adj,
    const std::vector<uint32_t>& tris, RespiratoryStructureRole role) {
  const size_t nv = pts.size();
  if (nv < 24u || adj.off.size() != nv + 1u) return;

  float ymin = 1e9f, ymax = -1e9f, zmin = 1e9f, zmax = -1e9f;
  for (const auto& p : pts) {
    ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
    zmin = std::min(zmin, p.z); zmax = std::max(zmax, p.z);
  }
  const float yspan = std::max(0.02f, ymax - ymin), zspan = std::max(0.02f, zmax - zmin);
  const std::vector<V3> nrm = compute_smooth_normals_det(pts, tris);

  std::vector<float> smooth_w(nv, 0.32f);
  for (size_t i = 0u; i < nv; ++i) {
    const float uy = (pts[i].y - ymin) / yspan, uz = (pts[i].z - zmin) / zspan;
    float fiss_w = 0.0f;
    if (role == RespiratoryStructureRole::RightUpperLobe) {
      fiss_w = smoothstep01(0.45f, 0.05f, uy);
    } else if (role == RespiratoryStructureRole::RightMiddleLobe) {
      fiss_w = std::max(smoothstep01(0.55f, 0.95f, uy), smoothstep01(0.45f, 0.05f, uy));
    } else if (role == RespiratoryStructureRole::RightLowerLobe || role == RespiratoryStructureRole::LeftLowerLobe) {
      fiss_w = smoothstep01(0.48f, 0.88f, uy * 0.65f + uz * 0.35f);
    } else if (role == RespiratoryStructureRole::LeftUpperLobe) {
      fiss_w = smoothstep01(0.48f, 0.88f, (1.0f - uy) * 0.65f + (1.0f - uz) * 0.35f);
    }
    const float ao_crease = (i < ao.size()) ? smoothstep01(212.0f, 138.0f, static_cast<float>(ao[i])) : 0.0f;
    smooth_w[i] = std::clamp(0.28f + 0.52f * fiss_w + 0.20f * ao_crease, 0.28f, 1.0f);
  }

  std::vector<V3> tmp(nv);
  constexpr float kStep[4] = {0.26f, -0.252f, 0.22f, -0.214f};
  for (float lam : kStep) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (nb1 <= nb0) { tmp[i] = pts[i]; continue; }
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      tmp[i] = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * (lam * smooth_w[i]);
    }
    pts.swap(tmp);
  }
  for (size_t i = 0u; i < nv && i < ao.size(); ++i) {
    const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
    if (nb1 <= nb0 || smooth_w[i] < 0.55f) continue;
    V3 avg{};
    for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
    const float concav = dot3(avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i], nrm[i]);
    if (concav > 0.00025f) {
      const int delta = static_cast<int>(std::lround(std::min(1.0f, concav * 420.0f) * 8.0f * smooth_w[i]));
      ao[i] = static_cast<uint8_t>(std::max<int>(92, static_cast<int>(ao[i]) - delta));
    }
  }
}

/// Refines thoracic diaphragm dome curvature while preserving costal rim anchoring & right/left dome elevations.
void refine_diaphragm_dome_curvature(std::vector<V3>& pts, const CsrAdjacency& adj) {
  const size_t nv = pts.size();
  if (nv < 24u || adj.off.size() != nv + 1u) return;

  float ymin = 1e9f, ymax = -1e9f, r_max_orig = -1e9f, l_max_orig = -1e9f;
  for (const auto& p : pts) {
    ymin = std::min(ymin, p.y); ymax = std::max(ymax, p.y);
    if (p.x < -0.035f) r_max_orig = std::max(r_max_orig, p.y);
    else if (p.x > 0.035f) l_max_orig = std::max(l_max_orig, p.y);
  }
  const float yspan = std::max(0.02f, ymax - ymin);
  std::vector<float> dome_w(nv);
  for (size_t i = 0u; i < nv; ++i) dome_w[i] = smoothstep01(0.14f, 0.52f, (pts[i].y - ymin) / yspan);

  std::vector<V3> tmp(nv);
  constexpr float kStep[4] = {0.28f, -0.272f, 0.24f, -0.234f};
  for (float lam : kStep) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (dome_w[i] <= 1e-4f || nb1 <= nb0) { tmp[i] = pts[i]; continue; }
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      tmp[i] = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * (lam * dome_w[i]);
    }
    pts.swap(tmp);
  }

  float r_max_new = -1e9f, l_max_new = -1e9f;
  for (const auto& p : pts) {
    if (p.x < -0.035f) r_max_new = std::max(r_max_new, p.y);
    else if (p.x > 0.035f) l_max_new = std::max(l_max_new, p.y);
  }
  const float dr_y = (r_max_orig > -100.0f && r_max_new > -100.0f) ? (r_max_orig - r_max_new) : 0.0f;
  const float dl_y = (l_max_orig > -100.0f && l_max_new > -100.0f) ? (l_max_orig - l_max_new) : 0.0f;
  if (std::fabs(dr_y) > 1e-5f || std::fabs(dl_y) > 1e-5f) {
    for (size_t i = 0u; i < nv; ++i) {
      const float apex_w = smoothstep01(0.45f, 0.96f, (pts[i].y - ymin) / yspan);
      if (apex_w <= 1e-4f) continue;
      pts[i].y += (dr_y * smoothstep01(0.015f, -0.045f, pts[i].x) +
                   dl_y * smoothstep01(-0.015f, 0.045f, pts[i].x)) * apex_w;
    }
  }
}

/// Strictly monotone post-clearance local unfolding for pinched lobe/diaphragm faces while keeping bone clearance.
void unfold_resp_folded_faces(
    std::vector<V3>& pts, const std::vector<uint32_t>& tris, const CsrAdjacency& adj,
    const FastBoneGrid* bone_grid, const V3& push_tgt, const V3& med_ctr, bool is_diaph) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  if (nv < 4u || nt < 4u || adj.off.size() != nv + 1u) return;
  const std::vector<V3> pts_init = pts;
  std::vector<V3> fn(nt), fnu(nt), vn(nv);
  std::vector<uint8_t> bad_v(nv);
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
  for (int pass = 0; pass < 10; ++pass) {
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
        if (al > 1e-6f && dot3(fnu[t], an * (1.0f / al)) < -0.05f) bad = true;
      }
      if (bad) { ++inv_cnt; bad_v[a] = bad_v[b] = bad_v[c] = 1u; }
    }
    if (inv_cnt == 0u) break;
    for (size_t i = 0u; i < nv; ++i) {
      if (!bad_v[i]) continue;
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (nb1 <= nb0) continue;
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      V3 np = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * 0.40f;
      const V3 d = np - pts_init[i];
      const float dl = len3(d);
      if (dl > 0.0038f) np = pts_init[i] + d * (0.0038f / dl);
      bool accept = true;
      if (bone_grid && !bone_grid->samples.empty()) {
        for (int bp = 0; bp < 4; ++bp) {
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (!bone_grid->nearest(np, 0.015f, bs, bd)) break;
          const V3 tgt = is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
          const V3 pdir = norm3(tgt - bs.pos);
          const float sd = dot3(np - bs.pos, pdir);
          if (sd >= 0.0028f) break;
          np = np + pdir * std::min(0.012f, 0.0028f - sd);
        }
        BoneSpatialHash::Sample bs{};
        float bd = 0.0f;
        if (bone_grid->nearest(np, 0.014f, bs, bd)) {
          const V3 tgt = is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
          if (dot3(np - bs.pos, norm3(tgt - bs.pos)) < 0.0022f) accept = false;
        }
      }
      if (accept) pts[i] = np;
    }
  }
}

}  // namespace

// ================================================================================================
// Phase 4 Wave 2: Clinical Respiratory System (5 Lung Lobes, Larynx, C-Ringed Trachea,
//                 19-Segment Bronchial Tree, Asymmetric Thoracic Diaphragm, & Parietal Pleura)
// ================================================================================================

RespiratoryOrganBuildResult attach_respiratory_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const RespiratoryOrganOptions& opt) {
  RespiratoryOrganBuildResult res{};
  physiology::RespiratoryCycleInput ri{};
  ri.respiration_phase_01 = opt.respiration_phase_01;
  ri.metabolic_mets = opt.metabolic_mets;
  ri.breath_effort_01 = opt.breath_effort_01;
  ri.cardiac_output_l_min = opt.cardiac_output_l_min;
  res.cycle = physiology::evaluate_respiratory_cycle(genome, ri);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_respiratory_organ_part(p.name); }),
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
  if (opt.enforce_thoracic_clearance) bone_grid.build(skel);

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;

  struct RespTask {
    const OrganAtlasStructure* src = nullptr;
    RespiratoryStructureRole role = RespiratoryStructureRole::GenericRespiratory;
    int dst_group = 3;
    bool is_lobe_r = false, is_lobe_l = false, is_lobe = false;
    bool is_larynx = false, is_trach = false, is_bronch = false, is_diaph = false;
  };

  std::vector<RespTask> tasks;
  tasks.reserve(24u);
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::LungsAndAirway)) continue;
    const auto role = static_cast<RespiratoryStructureRole>(s.role_id);
    const bool is_lobe_r = (role == RespiratoryStructureRole::RightUpperLobe ||
                            role == RespiratoryStructureRole::RightMiddleLobe ||
                            role == RespiratoryStructureRole::RightLowerLobe);
    const bool is_lobe_l = (role == RespiratoryStructureRole::LeftUpperLobe ||
                            role == RespiratoryStructureRole::LeftLowerLobe);
    const bool is_lobe = is_lobe_r || is_lobe_l;
    const bool is_larynx = (role == RespiratoryStructureRole::LarynxCartilage);
    const bool is_trach = (role == RespiratoryStructureRole::Trachea);
    const bool is_bronch = (role == RespiratoryStructureRole::MainBronchus ||
                            role == RespiratoryStructureRole::LobarSegmentalBronchi);
    const bool is_diaph = (role == RespiratoryStructureRole::ThoracicDiaphragm);

    if (is_lobe && opt.lung_mode == LungViewMode::AirwayOnly) continue;
    if (is_larynx && !opt.include_larynx) continue;
    if (is_bronch && !opt.include_bronchial_tree) continue;
    if (is_diaph && !opt.include_diaphragm) continue;

    const int grp = is_lobe_r ? 0 : (is_lobe_l ? 1 : ((is_larynx || is_trach) ? 2 : (is_diaph ? 4 : 3)));
    tasks.push_back({&s, role, grp, is_lobe_r, is_lobe_l, is_lobe, is_larynx, is_trach, is_bronch, is_diaph});
  }

  std::vector<size_t> exec_order(tasks.size());
  std::iota(exec_order.begin(), exec_order.end(), 0u);
  std::sort(exec_order.begin(), exec_order.end(), [&](size_t a, size_t b) {
    return (tasks[a].src->num_verts != tasks[b].src->num_verts) ? (tasks[a].src->num_verts > tasks[b].src->num_verts) : (a < b);
  });

  std::vector<PreparedRespSubmesh> prep_main(tasks.size()), prep_cut_cap(tasks.size()), prep_pleura(tasks.size());
  std::vector<MeshAccum> prep_micro_lung(tasks.size()), prep_micro_bronch(tasks.size());
  std::vector<size_t> task_pushes(tasks.size(), 0u), task_proc_cnt(tasks.size(), 0u);

  // Parallel independent lung-lobe, bronchial-tree, airway & diaphragm generation + clearance + fairing + normals!
  bs::parallel_for(0u, exec_order.size(), [&](size_t ei) {
    const size_t ti = exec_order[ei];
    const auto& tk = tasks[ti];
    const auto& s = *tk.src;
    const size_t nv = s.num_verts;

    float cyc_w = 0.0f;
    if (tk.is_diaph) cyc_w = res.cycle.diaphragm_descent_01;
    else if (tk.is_lobe) cyc_w = res.cycle.lung_inflation_01;
    else if (tk.is_bronch) cyc_w = res.cycle.lung_inflation_01 * 0.92f;
    else if (tk.is_trach || tk.is_larynx) cyc_w = res.cycle.diaphragm_descent_01 * 0.50f;

    std::vector<V3> pts(nv);
    V3 ctr{};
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
      ctr = ctr + p;
    }
    if (nv > 0u) ctr = ctr * (1.0f / static_cast<float>(nv));

    std::vector<uint8_t> mat_out = s.mat_id, ao_out = s.ao, ja_out = s.joint_id, jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0u; i < nv && i < s.joint_w_a.size(); ++i) wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;

    std::vector<uint32_t> tris = s.indices;
    strip_back_to_back_tris_det(tris);
    CsrAdjacency adj;
    if ((tk.is_lobe || tk.is_diaph) && !tris.empty()) adj.build(nv, tris);

    if (tk.is_lobe) refine_lung_interlobar_fissures(pts, ao_out, adj, tris, tk.role);
    else if (tk.is_diaph) refine_diaphragm_dome_curvature(pts, adj);

    const V3 push_tgt = tk.is_lobe_r ? (med_ctr + V3{-0.055f, 0.0f, 0.0f})
                                     : (tk.is_lobe_l ? (med_ctr + V3{+0.055f, 0.0f, 0.0f}) : med_ctr);
    if (opt.enforce_thoracic_clearance && !bone_grid.samples.empty()) {
      constexpr float clr_m = 0.0028f;
      const std::vector<V3> orig_pts = pts;
      std::vector<uint8_t> near_mask(nv, 1u);
      auto run_clr = [&](int max_passes, float q_rad, float max_step, bool count_pushes) {
        size_t tot = 0u;
        for (int pass = 0; pass < max_passes; ++pass) {
          size_t moved = 0u;
          const float gain = (pass < 10) ? 1.0f : 0.75f;
          for (size_t i = 0u; i < nv; ++i) {
            if (pass > 0 && !near_mask[i]) continue;
            BoneSpatialHash::Sample bs{};
            float bd = 0.0f;
            if (bone_grid.nearest(pts[i], q_rad, bs, bd)) {
              const V3 tgt = tk.is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
              const V3 pdir = (tk.is_trach || tk.is_larynx || tk.is_bronch) ? bs.norm : norm3(tgt - bs.pos);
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
        if (count_pushes) task_pushes[ti] += tot;
        return tot;
      };
      const size_t total_moved = run_clr(16, 0.018f, 0.016f, true);
      if (tk.is_lobe && total_moved > 0u && adj.off.size() == nv + 1u) {
        std::vector<V3> disp(nv), tmp(nv);
        for (int cyc = 0; cyc < 2; ++cyc) {
          for (size_t i = 0u; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
          for (int sm = 0; sm < 8; ++sm) {
            for (size_t i = 0u; i < nv; ++i) {
              V3 acc = disp[i] * 2.0f;
              float wt = 2.0f;
              for (uint32_t k = adj.off[i]; k < adj.off[i + 1u]; ++k) { acc = acc + disp[adj.nbrs[k]]; wt += 1.0f; }
              const V3 avg = acc * (1.0f / wt);
              tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.85f + avg * 0.15f) : avg;
            }
            disp.swap(tmp);
          }
          for (size_t i = 0u; i < nv; ++i) {
            pts[i] = orig_pts[i] + disp[i];
            near_mask[i] = (dot3(disp[i], disp[i]) > 1e-10f) ? 1u : 0u;
          }
          run_clr(3, 0.015f, 0.014f, false);
        }
      }
    }

    if (tk.is_lobe || tk.is_diaph) {
      unfold_resp_folded_faces(pts, tris, adj,
                               opt.enforce_thoracic_clearance ? &bone_grid : nullptr, push_tgt, med_ctr, tk.is_diaph);
    }

    // Optional Analytical Coronal Surgical Cutaway
    const bool do_cut = (tk.is_lobe && opt.lung_mode == LungViewMode::AnteriorCutaway) ||
                        (tk.is_lobe_r && opt.lung_mode == LungViewMode::RightCutaway);
    std::vector<V3> lobe_cut_pts;
    const float lobe_z_cut = med_ctr.z + 0.004f;
    if (do_cut) {
      std::vector<uint32_t> clipped;
      clipped.reserve(tris.size());
      auto interp_v = [&](uint32_t u, uint32_t v, float a) -> uint32_t {
        const uint32_t nid = static_cast<uint32_t>(pts.size());
        V3 np = lerp3(pts[u], pts[v], a);
        np.z = lobe_z_cut;
        pts.push_back(np);
        lobe_cut_pts.push_back(np);
        mat_out.push_back((u < mat_out.size()) ? mat_out[u] : s.material_kind);
        ao_out.push_back(static_cast<uint8_t>(std::clamp(
            std::lround(((u < ao_out.size()) ? ao_out[u] : 220.0f) * (1.0f - a) +
                        ((v < ao_out.size()) ? ao_out[v] : 220.0f) * a), 0L, 255L)));
        ja_out.push_back((u < ja_out.size()) ? ja_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        jb_out.push_back((u < jb_out.size()) ? jb_out[u] : static_cast<uint8_t>(RigJointId::Thorax));
        wa_f.push_back((u < wa_f.size() && v < wa_f.size()) ? (wa_f[u] * (1.0f - a) + wa_f[v] * a) : 0.5f);
        return nid;
      };
      for (size_t tri_i = 0u; tri_i + 2u < tris.size(); tri_i += 3u) {
        const uint32_t tv[3] = {tris[tri_i], tris[tri_i + 1u], tris[tri_i + 2u]};
        const float sd[3] = {lobe_z_cut - pts[tv[0]].z, lobe_z_cut - pts[tv[1]].z, lobe_z_cut - pts[tv[2]].z};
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

    std::vector<V3> nrm = compute_smooth_normals_det(pts, tris);
    if ((tk.is_lobe || tk.is_diaph) && !do_cut && adj.off.size() == pts.size() + 1u) {
      smooth_normals_crease_preserving(nrm, adj, 1, 0.72f, 0.22f);
    }

    if (opt.include_parietal_pleura && tk.is_lobe && !do_cut) {
      std::vector<V3> p_out(nv);
      for (size_t i = 0u; i < nv; ++i) p_out[i] = pts[i] + nrm[i] * 0.0018f;
      std::vector<uint32_t> ptris;
      ptris.reserve(tris.size() / 2u);
      for (size_t tri_i = 0u; tri_i + 2u < tris.size(); tri_i += 3u) {
        const float zc = (p_out[tris[tri_i]].z + p_out[tris[tri_i + 1u]].z + p_out[tris[tri_i + 2u]].z) * (1.0f / 3.0f);
        if (zc < med_ctr.z + 0.010f) ptris.insert(ptris.end(), {tris[tri_i], tris[tri_i + 1u], tris[tri_i + 2u]});
      }
      auto& pl = prep_pleura[ti];
      pl.nrm = compute_smooth_normals_det(p_out, ptris);
      pl.pts = std::move(p_out); pl.tris = std::move(ptris);
      pl.mat.assign(nv, static_cast<uint8_t>(BoneMaterialKind::ParietalPleura));
      pl.ao.assign(nv, 235u); pl.ja = s.joint_id; pl.jb = s.joint_id_b; pl.wa = wa_f;
      pl.dst_group = 5; pl.active = true;
      ++task_proc_cnt[ti];
    }

    if (do_cut && lobe_cut_pts.size() >= 18u) {
      prep_cut_cap[ti] = build_coronal_cut_face(
          lobe_cut_pts, lobe_z_cut, 0.0115f,
          static_cast<uint8_t>(BoneMaterialKind::LungParenchyma),
          static_cast<uint8_t>(BoneMaterialKind::LungCutParenchyma),
          static_cast<uint8_t>(RigJointId::Thorax), static_cast<uint8_t>(RigJointId::Thorax), 1.0f);
      prep_cut_cap[ti].dst_group = tk.dst_group;

      const uint8_t j_th = static_cast<uint8_t>(RigJointId::Thorax);
      V3 c_mn{1e9f, 1e9f, 1e9f}, c_mx{-1e9f, -1e9f, -1e9f};
      for (const V3& cp : lobe_cut_pts) {
        c_mn.x = std::min(c_mn.x, cp.x); c_mx.x = std::max(c_mx.x, cp.x);
        c_mn.y = std::min(c_mn.y, cp.y); c_mx.y = std::max(c_mx.y, cp.y);
      }
      const float span_x = c_mx.x - c_mn.x, span_y = c_mx.y - c_mn.y;
      if (span_x > 0.030f && span_y > 0.040f) {
        prep_micro_lung[ti].init("FMA7309", "Organ_LungMicro", BoneMaterialKind::LungParenchyma, -780.0f);
        prep_micro_bronch[ti].init("FMA7393", "Organ_BronchialMicro", BoneMaterialKind::BronchialWall, 35.0f);
        const V3 c_mid{0.5f * (c_mn.x + c_mx.x), 0.5f * (c_mn.y + c_mx.y), lobe_z_cut - 0.0085f};
        for (int ai = 0; ai < 6; ++ai) {
          const float ang = static_cast<float>(ai) * (2.0f * kPi / 6.0f) + (tk.is_lobe_r ? 0.35f : -0.35f);
          const float rad_f = 0.24f + 0.14f * static_cast<float>(ai % 2);
          const V3 ac_ctr{c_mid.x + std::cos(ang) * span_x * rad_f, c_mid.y + std::sin(ang) * span_y * rad_f,
                          lobe_z_cut - 0.0068f};
          const V3 br_root = lerp3(ac_ctr, c_mid, 0.42f) + V3{0.0f, 0.003f, -0.002f};
          append_rmf_tube(prep_micro_bronch[ti], {br_root, lerp3(br_root, ac_ctr, 0.55f), ac_ctr},
                          0.0014f, 0.0008f, 6, BoneMaterialKind::BronchialWall, 215u, j_th, j_th, 1.0f);
          for (int bi = 0; bi < 5; ++bi) {
            const float ba = static_cast<float>(bi) * (2.0f * kPi / 5.0f) + static_cast<float>(ai) * 0.6f;
            const V3 sac_p = ac_ctr + V3{std::cos(ba) * 0.0024f, std::sin(ba) * 0.0024f, 0.0014f + 0.0005f * std::cos(ba * 2.0f)};
            const float sr = 0.0017f + 0.0003f * static_cast<float>(bi % 2);
            append_ellipsoid_node(prep_micro_lung[ti], sac_p, {sr, 0.0f, 0.0f}, {0.0f, sr * 0.94f, 0.0f},
                                  {0.0f, 0.0f, sr * 0.88f}, BoneMaterialKind::LungParenchyma, j_th, j_th, 1.0f);
          }
          const V3 cap_p0 = ac_ctr + V3{-0.0036f, -0.0018f, 0.0022f};
          const V3 cap_pm = ac_ctr + V3{ 0.0000f,  0.0034f, 0.0032f};
          const V3 cap_p1 = ac_ctr + V3{ 0.0036f, -0.0018f, 0.0022f};
          append_rmf_tube(prep_micro_bronch[ti], {cap_p0, cap_pm}, 0.00055f, 0.00042f, 6,
                          BoneMaterialKind::PulmonaryArtery, 224u, j_th, j_th, 1.0f);
          append_rmf_tube(prep_micro_bronch[ti], {cap_pm, cap_p1}, 0.00042f, 0.00055f, 6,
                          BoneMaterialKind::SystemicArtery, 232u, j_th, j_th, 1.0f);
        }
        ++task_proc_cnt[ti];
      }
    }

    auto& out = prep_main[ti];
    if (tk.is_diaph) {
      out.fiber_oct.resize(pts.size() * 2u);
      const V3 tend_ctr{ctr.x, ctr.y + 0.045f, ctr.z + 0.018f};
      for (size_t i = 0u; i < pts.size(); ++i) {
        const V3 radial = norm3(pts[i] - tend_ctr);
        const V3 tang_rad = radial - nrm[i] * dot3(radial, nrm[i]);
        const V3 fdir = (len3(tang_rad) > 1e-4f) ? norm3(tang_rad) : radial;
        const auto oct = encode_oct_fiber_i8(fdir.x, fdir.y, fdir.z);
        out.fiber_oct[i * 2u + 0u] = oct[0];
        out.fiber_oct[i * 2u + 1u] = oct[1];
      }
    }
    out.pts = std::move(pts); out.nrm = std::move(nrm); out.tris = std::move(tris);
    out.mat = std::move(mat_out); out.ao = std::move(ao_out);
    out.ja = std::move(ja_out); out.jb = std::move(jb_out); out.wa = std::move(wa_f);
    out.dst_group = tk.dst_group; out.active = true;
  }, 1u);

  MeshAccum acc_lung_r, acc_lung_l, acc_trach, acc_bronch, acc_diaph, acc_pleura;
  acc_lung_r.init("FMA7309", "Organ_LungRightLobes", BoneMaterialKind::LungParenchyma, -780.0f);
  acc_lung_l.init("FMA7310", "Organ_LungLeftLobes", BoneMaterialKind::LungParenchyma, -780.0f);
  acc_trach.init("FMA7394", "Organ_TracheaLarynx", BoneMaterialKind::TrachealCartilage, 68.0f);
  acc_bronch.init("FMA7393", "Organ_BronchialTree", BoneMaterialKind::BronchialWall, 35.0f);
  acc_diaph.init("FMA13295", "Organ_Diaphragm", BoneMaterialKind::DiaphragmMuscle, 52.0f);
  acc_pleura.init("FMA9583", "Organ_ParietalPleura", BoneMaterialKind::ParietalPleura, 20.0f);
  MeshAccum* groups[6] = {&acc_lung_r, &acc_lung_l, &acc_trach, &acc_bronch, &acc_diaph, &acc_pleura};

  for (size_t ti = 0u; ti < tasks.size(); ++ti) {
    res.thoracic_clearance_pushes += task_pushes[ti];
    res.procedural_structures_built += task_proc_cnt[ti];
    if (prep_main[ti].active) { append_prepared_submesh(*groups[prep_main[ti].dst_group], prep_main[ti]); ++res.atlas_structures_built; }
    if (prep_cut_cap[ti].active) append_prepared_submesh(*groups[prep_cut_cap[ti].dst_group], prep_cut_cap[ti]);
    if (!prep_micro_lung[ti].mesh.indices.empty()) merge_mesh_accum(*groups[tasks[ti].dst_group], prep_micro_lung[ti]);
    if (!prep_micro_bronch[ti].mesh.indices.empty()) merge_mesh_accum(acc_bronch, prep_micro_bronch[ti]);
    if (prep_pleura[ti].active) append_prepared_submesh(acc_pleura, prep_pleura[ti]);
  }
  for (MeshAccum* acc : groups) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;
  if (opt.emit_audit_warnings) (void)audit_respiratory_thoracic_clearance(skel, 1.0f, true);
  return res;
}

OrganThoracicClearanceReport audit_respiratory_thoracic_clearance(
    const ProceduralSkeleton& skel, float penetration_tol_mm, bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  FastBoneGrid bg;
  bg.build(skel);
  if (bg.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  std::vector<const ProceduralBoneMesh*> resp_parts;
  for (const auto& pt : skel.parts) if (is_respiratory_organ_part(pt.name)) resp_parts.push_back(&pt);
  std::vector<OrganThoracicClearanceReport> part_reps(resp_parts.size());
  bs::parallel_for(0u, resp_parts.size(), [&](size_t pi) {
    const auto& pt = *resp_parts[pi];
    auto& pr = part_reps[pi];
    const bool is_r = (pt.name == "Organ_LungRightLobes"), is_l = (pt.name == "Organ_LungLeftLobes");
    const bool is_diaph = (pt.name == "Organ_Diaphragm");
    const bool is_air = (pt.name == "Organ_TracheaLarynx" || pt.name == "Organ_BronchialTree");
    const V3 push_tgt = is_r ? (med_ctr + V3{-0.055f, 0.0f, 0.0f})
                             : (is_l ? (med_ctr + V3{+0.055f, 0.0f, 0.0f}) : med_ctr);
    const size_t nv = pt.positions.size() / 3u;
    pr.total_organ_verts = nv;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      BoneSpatialHash::Sample bs{}; float bd = 0.0f;
      if (bg.nearest(p, 0.012f, bs, bd)) {
        const std::string& bname = skel.parts[bs.part_idx].name;
        const V3 tgt = is_diaph ? V3{med_ctr.x, bs.pos.y + 0.012f, med_ctr.z + 0.020f} : push_tgt;
        const V3 ref_dir = is_air ? bs.norm : norm3(tgt - bs.pos);
        const float sd = dot3(p - bs.pos, ref_dir);
        if (bname == "Sternum") pr.min_sternal_clearance_mm = std::min(pr.min_sternal_clearance_mm, sd * 1000.0f);
        if (bname.size() >= 2u && bname[0] == 'T' && std::isdigit(static_cast<unsigned char>(bname[1]))) {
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
    std::fprintf(stderr, "[bs_resp_validator] WARNING: %zu respiratory vertices penetrate thoracic bone "
                         "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

RespiratoryAnatomyReport audit_respiratory_anatomy(const ProceduralSkeleton& skel, const BodyGenome& /*genome*/) {
  RespiratoryAnatomyReport rep{};
  const ProceduralBoneMesh *lr = nullptr, *ll = nullptr, *tr = nullptr, *br = nullptr, *dp = nullptr, *heart = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_LungRightLobes") lr = &pt;
    else if (pt.name == "Organ_LungLeftLobes") ll = &pt;
    else if (pt.name == "Organ_TracheaLarynx") tr = &pt;
    else if (pt.name == "Organ_BronchialTree") br = &pt;
    else if (pt.name == "Organ_Diaphragm") dp = &pt;
    else if (pt.name == "Organ_HeartMyocardium") heart = &pt;
  }
  auto mesh_vol_cm3 = [](const ProceduralBoneMesh* m) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{};
    for (size_t i = 0u; i < nv; ++i) {
      c.x += m->positions[i * 3u]; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u];
    }
    c = c * (1.0f / static_cast<float>(nv));
    double v6 = 0.0;
    for (size_t i = 0u; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };
  rep.right_lung_volume_cm3 = mesh_vol_cm3(lr);
  rep.left_lung_volume_cm3 = mesh_vol_cm3(ll);
  rep.total_lung_volume_cm3 = rep.right_lung_volume_cm3 + rep.left_lung_volume_cm3;
  if (rep.total_lung_volume_cm3 > 100.0f) {
    rep.valid = true;
    rep.right_lung_fraction = rep.right_lung_volume_cm3 / rep.total_lung_volume_cm3;
  }
  if (dp && !dp->positions.empty()) {
    float rmx = -1e9f, lmx = -1e9f;
    const size_t nd = dp->positions.size() / 3u;
    for (size_t i = 0u; i < nd; ++i) {
      const float x = dp->positions[i * 3u], y = dp->positions[i * 3u + 1u];
      if (x < -0.035f) rmx = std::max(rmx, y);
      else if (x > 0.035f) lmx = std::max(lmx, y);
    }
    if (rmx > -100.0f && lmx > -100.0f) {
      rep.diaphragm_right_dome_y_m = rmx;
      rep.diaphragm_left_dome_y_m = lmx;
      rep.diaphragm_rl_delta_mm = (rmx - lmx) * 1000.0f;
    }
  }
  if (tr && br && !tr->positions.empty() && !br->positions.empty()) {
    float best = 1e9f;
    const size_t nt = tr->positions.size() / 3u, nb = br->positions.size() / 3u;
    const size_t st = std::max<size_t>(1u, nt / 400u), sb = std::max<size_t>(1u, nb / 600u);
    for (size_t i = 0u; i < nt; i += st) {
      const V3 pt{tr->positions[i * 3u], tr->positions[i * 3u + 1u], tr->positions[i * 3u + 2u]};
      for (size_t j = 0u; j < nb; j += sb) {
        best = std::min(best, len3(pt - V3{br->positions[j * 3u], br->positions[j * 3u + 1u], br->positions[j * 3u + 2u]}));
      }
    }
    rep.trachea_to_bronchi_gap_mm = best * 1000.0f;
  }
  if (heart && !heart->positions.empty()) {
    BoneSpatialHash hh;
    hh.cell = 0.008f;
    const size_t nh = heart->positions.size() / 3u;
    for (size_t i = 0u; i < nh; ++i) {
      const V3 ph{heart->positions[i * 3u], heart->positions[i * 3u + 1u], heart->positions[i * 3u + 2u]};
      const V3 nhv = (heart->normals.size() == nh * 3u)
                         ? V3{heart->normals[i * 3u], heart->normals[i * 3u + 1u], heart->normals[i * 3u + 2u]}
                         : V3{0.0f, 1.0f, 0.0f};
      const uint32_t id = static_cast<uint32_t>(hh.samples.size());
      hh.samples.push_back({ph, nhv, 0u});
      hh.bins[BoneSpatialHash::key(static_cast<int>(std::floor(ph.x / hh.cell)),
                                   static_cast<int>(std::floor(ph.y / hh.cell)),
                                   static_cast<int>(std::floor(ph.z / hh.cell)))].push_back(id);
    }
    std::array<const ProceduralBoneMesh*, 2> lungs{lr, ll};
    std::array<size_t, 2> ov{0u, 0u};
    bs::parallel_for(0u, 2u, [&](size_t li) {
      const ProceduralBoneMesh* lm = lungs[li];
      if (!lm) return;
      const size_t nl = lm->positions.size() / 3u;
      size_t cnt = 0u;
      for (size_t i = 0u; i < nl; ++i) {
        const V3 pl{lm->positions[i * 3u], lm->positions[i * 3u + 1u], lm->positions[i * 3u + 2u]};
        BoneSpatialHash::Sample hs{}; float hd = 0.0f;
        if (hh.nearest(pl, 0.012f, hs, hd) && hd < 0.008f && dot3(pl - hs.pos, hs.norm) < -0.002f) ++cnt;
      }
      ov[li] = cnt;
    });
    rep.heart_lung_overlap_verts = ov[0] + ov[1];
  }
  return rep;
}

}  // namespace bs::anatomy
