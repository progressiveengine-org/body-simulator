// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 5: Kidneys, Adrenal Glands, Ureters, Urinary Bladder & Renal Vasculature.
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

inline uint64_t uedge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(a < b ? a : b) << 32u) | static_cast<uint64_t>(a < b ? b : a);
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

struct PreparedRenalSubmesh {
  std::vector<V3> pts, nrm;
  std::vector<uint32_t> tris;
  std::vector<uint8_t> mat, ao, ja, jb;
  std::vector<float> wa;
  int dst_group = -1;  // 0=kidneys, 1=adrenals, 2=urinary, 3=vessels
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

void append_prepared_renal(MeshAccum& dst, const PreparedRenalSubmesh& sub) {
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
    m.vertex_joint_id_b.push_back((i < sub.jb.size()) ? sub.jb[i] : static_cast<uint8_t>(RigJointId::PelvisRoot));
    m.vertex_joint_w_a.push_back((i < sub.wa.size()) ? sub.wa[i] : 0.6f);
  }
  m.indices.reserve(m.indices.size() + sub.tris.size());
  for (size_t i = 0u; i + 2u < sub.tris.size(); i += 3u) {
    const uint32_t a = sub.tris[i], b = sub.tris[i + 1u], c = sub.tris[i + 2u];
    if (a < nv && b < nv && c < nv && a != b && b != c && a != c) {
      m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
    }
  }
}

/// Builds a closed watertight outward-wound double-reflection RMF junction sleeve / calyx cup with smooth
/// hemispherical dome caps (open_edges == 0, inv == 0, strict morph=1 fixed topology).
PreparedRenalSubmesh build_watertight_rmf_sleeve(
    const std::vector<V3>& path, float r0, float r1, int segs,
    BoneMaterialKind mat, uint8_t ao_val, uint8_t j_a, uint8_t j_b, float w_a,
    int dst_group, const FastBoneGrid* bone_grid) {
  PreparedRenalSubmesh sub{};
  const size_t np = path.size();
  if (np < 2u || segs < 6) return sub;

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
    const float rad = r0 + (r1 - r0) * (0.5f - 0.5f * std::cos(t * kPi));
    push_ring(path[i], r_vec[i], s_vec[i], rad);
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
  sub.pts.push_back(path.front() - tang.front() * (r0 * 0.92f));
  const uint32_t c1 = static_cast<uint32_t>(sub.pts.size());
  sub.pts.push_back(path.back() + tang.back() * (r1 * 0.92f));
  const uint32_t last_r = static_cast<uint32_t>((n_rings - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const uint32_t su = static_cast<uint32_t>(s), sn = static_cast<uint32_t>((s + 1) % segs);
    sub.tris.insert(sub.tris.end(), {c0, sn, su, c1, last_r + su, last_r + sn});
  }

  // Enforce cortical bone clearance via rigid sleeve shift (preserves exact smooth dome curvature & inv == 0!)
  if (bone_grid && !bone_grid->samples.empty()) {
    for (int pass = 0; pass < 4; ++pass) {
      V3 best_push{}; float worst_pen = 0.0f;
      for (const auto& p : sub.pts) {
        BoneSpatialHash::Sample bs{}; float bd = 0.0f;
        if (bone_grid->nearest(p, 0.015f, bs, bd)) {
          const float sd = dot3(p - bs.pos, bs.norm);
          if (sd < 0.0032f && (0.0032f - sd) > worst_pen) {
            worst_pen = 0.0032f - sd;
            best_push = bs.norm * std::min(0.012f, worst_pen);
          }
        }
      }
      if (worst_pen <= 1e-5f) break;
      for (auto& p : sub.pts) p = p + best_push;
    }
  }

  const size_t nv = sub.pts.size();
  sub.nrm = compute_smooth_normals_det(sub.pts, sub.tris);
  sub.mat.assign(nv, static_cast<uint8_t>(mat)); sub.ao.assign(nv, ao_val);
  sub.ja.assign(nv, j_a); sub.jb.assign(nv, j_b); sub.wa.assign(nv, w_a);
  sub.dst_group = dst_group; sub.active = true;
  return sub;
}

bool find_closest_pair_det(
    const std::vector<V3>& a, const std::vector<V3>& b, V3& out_a, V3& out_b, float& out_d) {
  if (a.empty() || b.empty()) return false;
  const size_t sa = std::max<size_t>(1u, a.size() / 420u), sb = std::max<size_t>(1u, b.size() / 420u);
  float best2 = 1e9f; size_t best_i = 0u, best_j = 0u;
  for (size_t i = 0u; i < a.size(); i += sa) {
    for (size_t j = 0u; j < b.size(); j += sb) {
      const V3 d = a[i] - b[j];
      const float d2 = dot3(d, d);
      if (d2 < best2) { best2 = d2; best_i = i; best_j = j; }
    }
  }
  out_a = a[best_i]; out_b = b[best_j]; out_d = std::sqrt(best2);
  return true;
}

void refine_renal_parenchyma_surface(std::vector<V3>& pts, const CsrAdjacency& adj) {
  const size_t nv = pts.size();
  if (nv < 24u || adj.off.size() != nv + 1u) return;
  std::vector<V3> tmp(nv);
  constexpr float kStep[4] = {0.22f, -0.214f, 0.18f, -0.175f};
  for (float lam : kStep) {
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t nb0 = adj.off[i], nb1 = adj.off[i + 1u];
      if (nb1 <= nb0) { tmp[i] = pts[i]; continue; }
      V3 avg{};
      for (uint32_t k = nb0; k < nb1; ++k) avg = avg + pts[adj.nbrs[k]];
      tmp[i] = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * lam;
    }
    pts.swap(tmp);
  }
}

void unfold_renal_folded_faces(
    std::vector<V3>& pts, const std::vector<uint32_t>& tris, const CsrAdjacency& adj,
    const FastBoneGrid* bone_grid, const ProceduralSkeleton& skel, const V3& abd_ctr, bool is_tube, float clr_m) {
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
  for (int pass = 0; pass < 24; ++pass) {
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
      const float lam = bad_v[i] ? 0.45f : 0.22f;
      V3 np = pts[i] + (avg * (1.0f / static_cast<float>(nb1 - nb0)) - pts[i]) * lam;
      const float cap = bad_v[i] ? 0.0055f : 0.0032f;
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
      if (accept) pts[i] = np;
    }
  }
}

}  // namespace

// ================================================================================================
// Phase 4 Wave 5: Renal, Urinary & Adrenal System Runtime Attachment & Clinical Audits
// ================================================================================================

RenalOrganBuildResult attach_renal_organs_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const RenalOrganOptions& opt) {
  RenalOrganBuildResult res{};
  physiology::RenalPhysiologyInput ri{};
  ri.map_mmhg = opt.map_mmhg;
  ri.cardiac_output_l_min = opt.cardiac_output_l_min;
  ri.hydration_state_01 = opt.hydration_state_01;
  ri.bladder_fill_01 = opt.bladder_fill_01;
  ri.respiration_phase_01 = opt.respiration_phase_01;
  ri.breath_effort_01 = opt.breath_effort_01;
  ri.stress_sympathetic_01 = opt.stress_sympathetic_01;
  res.physio = physiology::evaluate_renal_physiology(genome, ri);

  const OrganAtlas* atlas = OrganAtlas::global();
  if (!atlas || !atlas->is_loaded()) return res;
  res.used_mri_atlas = true;

  skel.parts.erase(std::remove_if(skel.parts.begin(), skel.parts.end(),
                                  [](const ProceduralBoneMesh& p) { return is_renal_organ_part(p.name); }),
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

  const V3 ref_med_f{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
  const V3 ref_med_m{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
  const V3 ref_med_a{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
  const V3 ref_med = ref_med_f + (ref_med_m - ref_med_f) * male_w + (ref_med_a - ref_med_f) * age_w;
  const V3 anchor_shift = tf.valid ? (tf.mediastinum_ctr - ref_med) : V3{};
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : ref_med;
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f * h_scale, 0.010f};

  struct RenalTask {
    const OrganAtlasStructure* src = nullptr;
    RenalStructureRole role = RenalStructureRole::GenericRenal;
    int dst_group = 3;
    bool is_kidney = false, is_adrenal = false, is_urinary = false, is_vessel = false;
  };
  std::vector<RenalTask> tasks;
  tasks.reserve(18u);
  for (const auto& s : atlas->structures()) {
    if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::RenalUrinary)) continue;
    const auto role = static_cast<RenalStructureRole>(s.role_id);
    const bool is_kidney = (role == RenalStructureRole::LeftKidney || role == RenalStructureRole::RightKidney);
    const bool is_adrenal = (role == RenalStructureRole::LeftAdrenal || role == RenalStructureRole::RightAdrenal);
    const bool is_urinary = (role == RenalStructureRole::LeftUreterPelvis ||
                             role == RenalStructureRole::RightUreterPelvis ||
                             role == RenalStructureRole::UrinaryBladder ||
                             role == RenalStructureRole::Urethra);
    const bool is_vessel = (role == RenalStructureRole::RenalArteryTree || role == RenalStructureRole::RenalVeinTree ||
                            role == RenalStructureRole::SuprarenalArteries || role == RenalStructureRole::SuprarenalVeins ||
                            role == RenalStructureRole::CommonIliacArteries || role == RenalStructureRole::CommonIliacVeins);

    if (opt.view_mode == RenalViewMode::RenalVascularCast && !is_vessel) continue;
    if (opt.view_mode == RenalViewMode::UrinaryTractOnly && !is_kidney && !is_urinary) continue;
    if (is_kidney && !opt.include_kidneys) continue;
    if (is_adrenal && !opt.include_adrenals) continue;
    if (is_urinary && !opt.include_ureters_bladder) continue;
    if (is_vessel && !opt.include_renal_vessels) continue;

    const int grp = is_kidney ? 0 : (is_adrenal ? 1 : (is_urinary ? 2 : 3));
    tasks.push_back({&s, role, grp, is_kidney, is_adrenal, is_urinary, is_vessel});
  }

  std::vector<size_t> exec_order(tasks.size());
  std::iota(exec_order.begin(), exec_order.end(), 0u);
  std::sort(exec_order.begin(), exec_order.end(), [&](size_t a, size_t b) {
    return (tasks[a].src->num_verts != tasks[b].src->num_verts) ? (tasks[a].src->num_verts > tasks[b].src->num_verts) : (a < b);
  });

  std::vector<PreparedRenalSubmesh> prep_main(tasks.size()), prep_sec(tasks.size()), prep_sinus(tasks.size());
  std::vector<std::vector<PreparedRenalSubmesh>> prep_calyces(tasks.size());
  std::vector<size_t> task_pushes(tasks.size(), 0u), task_proc_cnt(tasks.size(), 0u);
  std::vector<V3> task_ctrs(tasks.size());

  // Parallel Pass 1: Bilateral kidneys, adrenals, ureters, bladder, vessels, clearance & coronal cutaway interior!
  bs::parallel_for(0u, exec_order.size(), [&](size_t ei) {
    const size_t ti = exec_order[ei];
    const auto& tk = tasks[ti];
    const auto& s = *tk.src;
    const size_t nv = s.num_verts;

    float cyc_w = res.physio.respiratory_descent_01;
    if (tk.role == RenalStructureRole::UrinaryBladder) cyc_w = res.physio.bladder_distension_01;
    else if (tk.role == RenalStructureRole::Urethra) cyc_w = 0.0f;
    else if (tk.role == RenalStructureRole::CommonIliacArteries || tk.role == RenalStructureRole::CommonIliacVeins) cyc_w = 0.35f;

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

    if (tk.role == RenalStructureRole::UrinaryBladder && male_w < 0.99f && nv > 0u) {
      const float fem_w = 1.0f - male_w;
      float b_ymn = 1e9f, b_ymx = -1e9f, b_zmn = 1e9f, b_zmx = -1e9f;
      for (const auto& pp : pts) {
        b_ymn = std::min(b_ymn, pp.y); b_ymx = std::max(b_ymx, pp.y);
        b_zmn = std::min(b_zmn, pp.z); b_zmx = std::max(b_zmx, pp.z);
      }
      const float b_yspan = std::max(0.02f, b_ymx - b_ymn), b_zspan = std::max(0.02f, b_zmx - b_zmn);
      for (auto& pp : pts) {
        const float uy = std::clamp((pp.y - b_ymn) / b_yspan, 0.0f, 1.0f);
        const float uz = std::clamp((pp.z - b_zmn) / b_zspan, 0.0f, 1.0f);
        const float wy = std::clamp((uy - 0.06f) / 0.28f, 0.0f, 1.0f);
        const float wy_sm = wy * wy * (3.0f - 2.0f * wy);
        const float post_w = std::pow(1.0f - uz, 1.35f);
        pp.z += (0.0165f * post_w + 0.0020f * (1.0f - post_w)) * fem_w * wy_sm * h_scale;
        pp.y -= 0.0075f * fem_w * (uy * uy) * (0.45f + 0.55f * (1.0f - uz)) * h_scale;
        pp.x = seg_ctr.x + (pp.x - seg_ctr.x) * (1.0f + 0.065f * fem_w * std::sin(kPi * uy));
      }
    }

    const bool is_tube = tk.is_vessel || tk.role == RenalStructureRole::LeftUreterPelvis ||
                         tk.role == RenalStructureRole::RightUreterPelvis ||
                         tk.role == RenalStructureRole::Urethra;
    std::vector<uint32_t> tris = s.indices;
    strip_back_to_back_tris_det(tris);
    CsrAdjacency adj;
    if (!tris.empty()) adj.build(nv, tris);
    if (tk.is_kidney || tk.role == RenalStructureRole::UrinaryBladder) refine_renal_parenchyma_surface(pts, adj);

    const float clr_m = (tk.role == RenalStructureRole::UrinaryBladder) ? 0.0034f : 0.0028f;
    if (opt.enforce_abdominopelvic_clearance && !bone_grid.samples.empty()) {
      const std::vector<V3> orig_pts = pts;
      std::vector<uint8_t> near_mask(nv, 1u);
      auto run_clr = [&](float g_hi, float g_lo, float max_step, bool count) {
        size_t tot = 0u;
        for (int pass = 0; pass < 14; ++pass) {
          size_t moved = 0u;
          const float gain = (pass < 8) ? g_hi : g_lo;
          for (size_t i = 0u; i < nv; ++i) {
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
      if (!is_tube && total_moved > 0u && adj.off.size() == nv + 1u) {
        std::vector<V3> disp(nv), tmp(nv);
        for (size_t i = 0u; i < nv; ++i) disp[i] = pts[i] - orig_pts[i];
        const int sm_iters = tk.is_kidney ? 14 : 6;
        for (int sm = 0; sm < sm_iters; ++sm) {
          for (size_t i = 0u; i < nv; ++i) {
            V3 acc = disp[i] * 2.0f; float wt = 2.0f;
            for (uint32_t k = adj.off[i]; k < adj.off[i + 1u]; ++k) { acc = acc + disp[adj.nbrs[k]]; wt += 1.0f; }
            const V3 avg = acc * (1.0f / wt);
            tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.72f + avg * 0.28f) : avg;
          }
          disp.swap(tmp);
        }
        for (size_t i = 0u; i < nv; ++i) {
          pts[i] = orig_pts[i] + disp[i];
          near_mask[i] = (dot3(disp[i], disp[i]) > 1e-10f) ? 1u : 0u;
        }
        run_clr(0.90f, 0.65f, 0.014f, false);
      }
    }

    if (!tk.is_vessel) {
      unfold_renal_folded_faces(pts, tris, adj,
                                opt.enforce_abdominopelvic_clearance ? &bone_grid : nullptr, skel, abd_ctr, is_tube, clr_m);
    }

    V3 live_ctr{};
    for (const auto& p : pts) live_ctr = live_ctr + p;
    if (nv > 0u) live_ctr = live_ctr * (1.0f / static_cast<float>(nv));
    task_ctrs[ti] = live_ctr;

    std::vector<uint8_t> mat_out = s.mat_id, ao_out = s.ao, ja_out = s.joint_id, jb_out = s.joint_id_b;
    std::vector<float> wa_f(nv, 1.0f);
    for (size_t i = 0u; i < nv && i < s.joint_w_a.size(); ++i) wa_f[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;

    const bool do_cut = (opt.view_mode == RenalViewMode::RenalCoronalCutaway) && tk.is_kidney;
    if (do_cut) {
      float xmn = 1e9f, xmx = -1e9f;
      for (const auto& p : pts) { xmn = std::min(xmn, p.x); xmx = std::max(xmx, p.x); }
      const V3 kctr = live_ctr;
      const float side_sgn = (tk.role == RenalStructureRole::LeftKidney) ? 1.0f : -1.0f;
      const float z_cut = kctr.z - 0.002f;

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

      if (!cut_edges.empty()) {
        const V3 hilum_c{(side_sgn > 0.0f) ? (xmn + 0.16f * (xmx - xmn)) : (xmx - 0.16f * (xmx - xmn)), kctr.y, z_cut};
        constexpr int kNPhi = 160, kNR = 16;
        std::array<float, kNPhi> rad_bin{}; std::array<int, kNPhi> cnt_bin{};
        rad_bin.fill(0.0f); cnt_bin.fill(0);
        for (const auto& [ea, eb] : cut_edges) {
          for (int sub = 0; sub <= 2; ++sub) {
            const V3 bp = lerp3(pts[ea], pts[eb], static_cast<float>(sub) * 0.5f);
            const float dx = (bp.x - kctr.x) * side_sgn, dy = bp.y - kctr.y;
            float phi = std::atan2(dy, dx);
            if (phi < 0.0f) phi += 2.0f * kPi;
            const int bi = std::clamp(static_cast<int>(std::floor(phi / (2.0f * kPi) * kNPhi)), 0, kNPhi - 1);
            rad_bin[bi] = std::max(rad_bin[bi], std::hypot(dx, dy));
            cnt_bin[bi] += 1;
          }
        }
        for (int pass = 0; pass < 16; ++pass) {
          auto nxt = rad_bin; auto ncnt = cnt_bin;
          for (int i = 0; i < kNPhi; ++i) {
            if (cnt_bin[i] > 0) continue;
            const int l = (i + kNPhi - 1) % kNPhi, r = (i + 1) % kNPhi;
            float s_r = 0.0f; int c_r = 0;
            if (cnt_bin[l] > 0) { s_r += rad_bin[l]; ++c_r; }
            if (cnt_bin[r] > 0) { s_r += rad_bin[r]; ++c_r; }
            if (c_r > 0) { nxt[i] = s_r / static_cast<float>(c_r); ncnt[i] = 1; }
          }
          rad_bin = nxt; cnt_bin = ncnt;
        }
        for (int sm = 0; sm < 3; ++sm) {
          auto nxt = rad_bin;
          for (int i = 0; i < kNPhi; ++i) nxt[i] = 0.25f * rad_bin[(i + kNPhi - 1) % kNPhi] + 0.50f * rad_bin[i] + 0.25f * rad_bin[(i + 1) % kNPhi];
          rad_bin = nxt;
        }

        const size_t nsv = static_cast<size_t>(kNPhi * (kNR + 1));
        auto& sec = prep_sec[ti];
        sec.pts.resize(nsv); sec.mat.resize(nsv); sec.ao.resize(nsv);
        sec.tris.reserve(static_cast<size_t>(kNPhi * kNR * 6));
        std::array<V3, 8> papilla_pts{}; std::array<uint8_t, 8> has_papilla{}; std::array<float, 8> best_lobe_d{};
        has_papilla.fill(0u); best_lobe_d.fill(1e9f);

        for (int ip = 0; ip < kNPhi; ++ip) {
          const float phi = (2.0f * kPi * static_cast<float>(ip)) / static_cast<float>(kNPhi);
          const float r_out = rad_bin[ip] * 0.992f;
          const V3 bpt{kctr.x + side_sgn * std::cos(phi) * r_out, kctr.y + std::sin(phi) * r_out, z_cut};
          const float ang = std::atan2((bpt.y - hilum_c.y) * 0.72f, (bpt.x - hilum_c.x) * side_sgn);
          const float abs_ang = std::fabs(ang);
          const float hilum_fade = std::clamp(1.0f - (abs_ang - 1.68f) / 0.82f, 0.14f, 1.0f);
          const float reach = 0.66f * hilum_fade;
          const float lobe_f = ((ang + 1.92f) / 3.84f) * 8.0f;
          const int lobe_i = static_cast<int>(std::floor(lobe_f));
          const float dist_lobe = std::fabs((lobe_f - std::floor(lobe_f)) - 0.5f) * 2.0f;
          const bool in_arc = (abs_ang < 1.90f) && (hilum_fade > 0.40f);

          for (int ir = 0; ir <= kNR; ++ir) {
            const float fr = static_cast<float>(ir) / static_cast<float>(kNR);
            V3 p = lerp3(bpt, hilum_c, fr * reach);
            const float r_pyr_t = std::clamp((fr - 0.30f) / 0.64f, 0.0f, 1.0f);
            const float pyr_half_w = 0.78f * (1.0f - 0.74f * r_pyr_t) * std::sin(std::clamp(r_pyr_t * kPi, 0.0f, kPi) * 0.58f + 0.42f);
            const bool is_pyramid = in_arc && (fr >= 0.31f && fr <= 0.94f) && (dist_lobe < pyr_half_w);
            const float core = std::clamp(1.0f - dist_lobe / std::max(0.08f, pyr_half_w), 0.0f, 1.0f);
            const float dz = is_pyramid ? (0.0012f * core - 0.0018f * fr * fr) : (-0.0002f - 0.0022f * fr * fr);
            p.z = z_cut + dz * std::clamp(fr * 4.5f, 0.0f, 1.0f);
            const size_t vi = static_cast<size_t>(ip * (kNR + 1) + ir);
            sec.pts[vi] = p;
            if (in_arc && ir == kNR - 1 && lobe_i >= 0 && lobe_i < 8 && dist_lobe < best_lobe_d[lobe_i]) {
              best_lobe_d[lobe_i] = dist_lobe; papilla_pts[lobe_i] = p; has_papilla[lobe_i] = 1u;
            }
            if (fr < 0.045f) {
              sec.mat[vi] = static_cast<uint8_t>(BoneMaterialKind::RenalCapsule); sec.ao[vi] = 222u;
            } else if (is_pyramid) {
              sec.mat[vi] = static_cast<uint8_t>(BoneMaterialKind::RenalMedullaPyramid);
              sec.ao[vi] = static_cast<uint8_t>(std::clamp(std::lround(158.0f + 68.0f * core), 120L, 236L));
            } else {
              sec.mat[vi] = static_cast<uint8_t>(BoneMaterialKind::RenalCortex);
              sec.ao[vi] = static_cast<uint8_t>(std::clamp(std::lround(234.0f - 54.0f * fr), 145L, 242L));
            }
          }
        }
        for (int ip = 0; ip < kNPhi; ++ip) {
          const int nip = (ip + 1) % kNPhi;
          for (int ir = 0; ir < kNR; ++ir) {
            const uint32_t a = static_cast<uint32_t>(ip * (kNR + 1) + ir);
            const uint32_t b = static_cast<uint32_t>(nip * (kNR + 1) + ir);
            const uint32_t c = static_cast<uint32_t>(nip * (kNR + 1) + ir + 1);
            const uint32_t d = static_cast<uint32_t>(ip * (kNR + 1) + ir + 1);
            if (cross3(sec.pts[b] - sec.pts[a], sec.pts[c] - sec.pts[a]).z >= 0.0f) {
              sec.tris.insert(sec.tris.end(), {a, b, c, a, c, d});
            } else {
              sec.tris.insert(sec.tris.end(), {a, c, b, a, d, c});
            }
          }
        }
        const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
        sec.nrm = compute_smooth_normals_det(sec.pts, sec.tris);
        sec.ja.assign(nsv, j_lu); sec.jb.assign(nsv, j_lu); sec.wa.assign(nsv, 1.0f);
        sec.dst_group = 0; sec.active = true;

        // Watertight Minor Calyx funnel cups bridging the 8 Malpighi papillae smoothly into the renal pelvis!
        const V3 pelvis_hub = hilum_c + V3{0.0f, 0.0f, -0.0022f * h_scale};
        for (int li = 0; li < 8; ++li) {
          if (!has_papilla[li]) continue;
          const V3 pap = papilla_pts[li] + V3{0.0f, 0.0f, -0.0014f * h_scale};
          if (len3(pelvis_hub - pap) < 0.004f) continue;
          const V3 mid = lerp3(pap, pelvis_hub, 0.52f) + V3{0.0f, 0.0f, -0.0008f * h_scale};
          prep_calyces[ti].push_back(build_watertight_rmf_sleeve(
              {pap, mid, pelvis_hub}, 0.0024f * h_scale, 0.0016f * h_scale, 8,
              BoneMaterialKind::RenalPelvisUreter, 224u, j_lu, j_lu, 1.0f, 0, nullptr));
        }
        ++task_proc_cnt[ti];
      }

      const size_t nv_k = pts.size();
      const std::vector<V3> n_out = compute_smooth_normals_det(pts, tris);
      auto& sin_sub = prep_sinus[ti];
      sin_sub.pts.resize(nv_k);
      for (size_t i = 0u; i < nv_k; ++i) sin_sub.pts[i] = pts[i] - n_out[i] * 0.0014f;
      sin_sub.tris = tris;
      for (size_t tri_i = 0u; tri_i + 2u < sin_sub.tris.size(); tri_i += 3u) std::swap(sin_sub.tris[tri_i + 1u], sin_sub.tris[tri_i + 2u]);
      sin_sub.nrm = compute_smooth_normals_det(sin_sub.pts, sin_sub.tris);
      sin_sub.mat.assign(nv_k, static_cast<uint8_t>(BoneMaterialKind::RenalCortex));
      sin_sub.ao.assign(nv_k, 138u); sin_sub.ja = ja_out; sin_sub.jb = jb_out; sin_sub.wa = wa_f;
      sin_sub.dst_group = 0; sin_sub.active = true;
    }

    auto& out = prep_main[ti];
    out.nrm = compute_smooth_normals_det(pts, tris);
    if (!is_tube && !do_cut && adj.off.size() == pts.size() + 1u) smooth_normals_crease_preserving(out.nrm, adj, 1, 0.72f, 0.22f);
    out.pts = std::move(pts); out.tris = std::move(tris);
    out.mat = std::move(mat_out); out.ao = std::move(ao_out);
    out.ja = std::move(ja_out); out.jb = std::move(jb_out); out.wa = std::move(wa_f);
    out.dst_group = tk.dst_group; out.active = true;
  }, 1u);

  int idx_lkid = -1, idx_rkid = -1, idx_lure = -1, idx_rure = -1, idx_blad = -1, idx_uthr = -1;
  for (size_t ti = 0u; ti < tasks.size(); ++ti) {
    switch (tasks[ti].role) {
      case RenalStructureRole::LeftKidney: idx_lkid = static_cast<int>(ti); break;
      case RenalStructureRole::RightKidney: idx_rkid = static_cast<int>(ti); break;
      case RenalStructureRole::LeftUreterPelvis: idx_lure = static_cast<int>(ti); break;
      case RenalStructureRole::RightUreterPelvis: idx_rure = static_cast<int>(ti); break;
      case RenalStructureRole::UrinaryBladder: idx_blad = static_cast<int>(ti); break;
      case RenalStructureRole::Urethra: idx_uthr = static_cast<int>(ti); break;
      default: break;
    }
  }

  // Parallel Pass 2: 5 watertight smooth anatomical junction collars (open_edges==0, inv==0, morph=1 fixed topology!)
  std::array<PreparedRenalSubmesh, 5> junction_subs{};
  const FastBoneGrid* bg_ptr = opt.enforce_abdominopelvic_clearance ? &bone_grid : nullptr;
  const uint8_t j_lu = static_cast<uint8_t>(RigJointId::Lumbar), j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  bs::parallel_for(0u, 5u, [&](size_t ji) {
    auto emit_collar = [&](int ia, int ib, float r0, float r1, BoneMaterialKind mat, uint8_t ao_v,
                           uint8_t ja_v, uint8_t jb_v, float wa_v, bool use_b_ctr) {
      if (ia < 0 || ib < 0) return;
      V3 pa{}, pb{}; float d = 0.0f;
      if (!find_closest_pair_det(prep_main[ia].pts, prep_main[ib].pts, pa, pb, d)) return;
      const V3 mid = lerp3(pa, pb, 0.50f);
      const V3 dir = use_b_ctr ? norm3(task_ctrs[ib] - pb)
                               : ((d > 1e-4f) ? norm3(pb - pa) : norm3(task_ctrs[ib] - task_ctrs[ia]));
      const float half_l = std::max(d * 0.5f + 0.0022f * h_scale, std::max(r0, r1) * 1.45f);
      junction_subs[ji] = build_watertight_rmf_sleeve(
          {mid - dir * half_l, mid, mid + dir * half_l}, r0, r1, 10, mat, ao_v, ja_v, jb_v, wa_v, 2, bg_ptr);
    };
    if (ji == 0u) emit_collar(idx_lkid, idx_lure, 0.0040f * h_scale, 0.0028f * h_scale, BoneMaterialKind::RenalPelvisUreter, 218u, j_lu, j_lu, 1.0f, false);
    else if (ji == 1u) emit_collar(idx_rkid, idx_rure, 0.0040f * h_scale, 0.0028f * h_scale, BoneMaterialKind::RenalPelvisUreter, 218u, j_lu, j_lu, 1.0f, false);
    else if (ji == 2u) emit_collar(idx_lure, idx_blad, 0.0025f * h_scale, 0.0032f * h_scale, BoneMaterialKind::RenalPelvisUreter, 214u, j_pe, j_lu, 0.78f, true);
    else if (ji == 3u) emit_collar(idx_rure, idx_blad, 0.0025f * h_scale, 0.0032f * h_scale, BoneMaterialKind::RenalPelvisUreter, 214u, j_pe, j_lu, 0.78f, true);
    else if (ji == 4u) emit_collar(idx_blad, idx_uthr, 0.0036f * h_scale, 0.0028f * h_scale, BoneMaterialKind::UrethraMucosa, 216u, j_pe, j_pe, 1.0f, false);
  }, 1u);

  MeshAccum acc_kidneys, acc_adrenals, acc_urinary, acc_vessels;
  acc_kidneys.init("FMA7203", "Organ_Kidneys", BoneMaterialKind::RenalCapsule, 48.0f);
  acc_adrenals.init("FMA9604", "Organ_AdrenalGlands", BoneMaterialKind::AdrenalGland, 22.0f);
  acc_urinary.init("FMA15900", "Organ_UretersBladder", BoneMaterialKind::UrinaryBladderWall, 24.0f);
  acc_vessels.init("FMA14751", "Organ_RenalVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  MeshAccum* groups[4] = {&acc_kidneys, &acc_adrenals, &acc_urinary, &acc_vessels};

  for (size_t ti = 0u; ti < tasks.size(); ++ti) {
    res.clearance_pushes += task_pushes[ti];
    res.procedural_structures_built += task_proc_cnt[ti];
    if (prep_sec[ti].active) append_prepared_renal(acc_kidneys, prep_sec[ti]);
    for (const auto& cal : prep_calyces[ti]) if (cal.active) append_prepared_renal(acc_kidneys, cal);
    if (prep_sinus[ti].active) append_prepared_renal(acc_kidneys, prep_sinus[ti]);
    if (prep_main[ti].active) { append_prepared_renal(*groups[prep_main[ti].dst_group], prep_main[ti]); ++res.atlas_structures_built; }
  }
  for (const auto& jsub : junction_subs) {
    if (jsub.active) { append_prepared_renal(*groups[jsub.dst_group], jsub); ++res.procedural_structures_built; }
  }
  for (MeshAccum* acc : groups) {
    if (acc->mesh.positions.empty() || acc->mesh.indices.empty()) continue;
    res.total_vertices_added += acc->mesh.positions.size() / 3u;
    res.total_triangles_added += acc->mesh.indices.size() / 3u;
    ++res.organ_mesh_parts_added;
    skel.parts.push_back(std::move(acc->mesh));
  }
  res.total_structures_built = res.atlas_structures_built + res.procedural_structures_built;
  if (opt.emit_audit_warnings) (void)audit_renal_abdominopelvic_clearance(skel, 1.0f, true);
  return res;
}

OrganThoracicClearanceReport audit_renal_abdominopelvic_clearance(
    const ProceduralSkeleton& skel, float penetration_tol_mm, bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  FastBoneGrid bg;
  bg.build(skel, true);
  if (bg.samples.empty()) return rep;
  const ThoraxFrame tf = measure_live_thorax(skel);
  const V3 med_ctr = tf.valid ? tf.mediastinum_ctr : V3{0.0f, 1.32f, 0.02f};
  const V3 abd_ctr = med_ctr + V3{0.0f, -0.155f, 0.010f};
  const float tol_m = std::max(0.0f, penetration_tol_mm) * 0.001f;

  std::vector<const ProceduralBoneMesh*> ren_parts;
  for (const auto& pt : skel.parts) if (is_renal_organ_part(pt.name)) ren_parts.push_back(&pt);
  std::vector<OrganThoracicClearanceReport> part_reps(ren_parts.size());
  bs::parallel_for(0u, ren_parts.size(), [&](size_t pi) {
    const auto& pt = *ren_parts[pi];
    auto& pr = part_reps[pi];
    const bool is_ves = (pt.name == "Organ_RenalVessels");
    const size_t nv = pt.positions.size() / 3u;
    pr.total_organ_verts = nv;
    for (size_t i = 0u; i < nv; ++i) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const uint8_t vm = (i < pt.vertex_material.size()) ? pt.vertex_material[i] : static_cast<uint8_t>(pt.material);
      const bool is_tube = is_ves || vm == static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter) ||
                           vm == static_cast<uint8_t>(BoneMaterialKind::UrethraMucosa);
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
    std::fprintf(stderr, "[bs_renal_validator] WARNING: %zu renal/urinary vertices penetrate bone "
                         "(max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

RenalAnatomyReport audit_renal_anatomy(const ProceduralSkeleton& skel, const BodyGenome& /*genome*/) {
  RenalAnatomyReport rep{};
  const ProceduralBoneMesh *kid = nullptr, *adr = nullptr, *uri = nullptr, *ves = nullptr, *hep_ves = nullptr, *lg_gi = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_Kidneys") kid = &pt;
    else if (pt.name == "Organ_AdrenalGlands") adr = &pt;
    else if (pt.name == "Organ_UretersBladder") uri = &pt;
    else if (pt.name == "Organ_RenalVessels") ves = &pt;
    else if (pt.name == "Organ_PortalHepaticVessels") hep_ves = &pt;
    else if (pt.name == "Organ_LargeIntestine") lg_gi = &pt;
  }
  auto side_vol_cm3 = [](const ProceduralBoneMesh* m, uint8_t filter_mat, int side_filter) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const float x = m->positions[i * 3u];
      if ((side_filter > 0 && x < 0.0f) || (side_filter < 0 && x > 0.0f)) continue;
      c.x += x; c.y += m->positions[i * 3u + 1u]; c.z += m->positions[i * 3u + 2u]; ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0u; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (filter_mat != 0u && ia < m->vertex_material.size() && m->vertex_material[ia] != filter_mat) continue;
      const float ax = m->positions[ia * 3u];
      if ((side_filter > 0 && ax < 0.0f) || (side_filter < 0 && ax > 0.0f)) continue;
      const V3 a = V3{ax, m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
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

  const uint8_t m_ure = static_cast<uint8_t>(BoneMaterialKind::RenalPelvisUreter);
  const uint8_t m_blad = static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall);
  const uint8_t m_uthr = static_cast<uint8_t>(BoneMaterialKind::UrethraMucosa);
  const uint8_t m_rect = static_cast<uint8_t>(BoneMaterialKind::GiRectumWall);

  rep.left_kidney_volume_cm3 = side_vol_cm3(kid, 0u, +1);
  rep.right_kidney_volume_cm3 = side_vol_cm3(kid, 0u, -1);
  rep.adrenals_volume_cm3 = side_vol_cm3(adr, 0u, +1) + side_vol_cm3(adr, 0u, -1);
  rep.bladder_volume_cm3 = side_vol_cm3(uri, m_blad, 0);

  if (kid && !kid->positions.empty()) {
    float ly = 0.0f, ry = 0.0f; size_t nl = 0u, nr = 0u;
    const size_t nv = kid->positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      if (kid->positions[i * 3u] > 0.0f) { ly += kid->positions[i * 3u + 1u]; ++nl; }
      else { ry += kid->positions[i * 3u + 1u]; ++nr; }
    }
    if (nl > 0u && nr > 0u) rep.right_minus_left_kidney_y_mm = ((ry / static_cast<float>(nr)) - (ly / static_cast<float>(nl))) * 1000.0f;
  }

  const auto p_kid = collect_pts(kid, 0u), p_adr = collect_pts(adr, 0u);
  const auto p_ure = collect_pts(uri, m_ure), p_blad = collect_pts(uri, m_blad), p_uthr = collect_pts(uri, m_uthr);
  const auto p_ves = collect_pts(ves, 0u), p_hves = collect_pts(hep_ves, 0u), p_rect = collect_pts(lg_gi, m_rect);

  rep.kidney_to_adrenal_gap_mm = cloud_gap_mm(p_kid, p_adr);
  rep.kidney_to_ureter_gap_mm = cloud_gap_mm(p_kid, p_ure);
  rep.ureter_to_bladder_gap_mm = cloud_gap_mm(p_ure, p_blad);
  rep.bladder_to_urethra_gap_mm = cloud_gap_mm(p_blad, p_uthr);
  rep.renal_vessel_to_great_vessel_gap_mm = cloud_gap_mm(p_ves, p_hves);

  if (!p_blad.empty() && !p_rect.empty()) {
    float bz = 0.0f, rz = 0.0f;
    for (const auto& p : p_blad) bz += p.z;
    for (const auto& p : p_rect) rz += p.z;
    rep.bladder_anterior_to_rectum_mm = (bz / static_cast<float>(p_blad.size()) - rz / static_cast<float>(p_rect.size())) * 1000.0f;
  }
  rep.valid = (rep.left_kidney_volume_cm3 > 60.0f && rep.right_kidney_volume_cm3 > 60.0f && rep.bladder_volume_cm3 > 40.0f);
  return rep;
}

}  // namespace bs::anatomy
