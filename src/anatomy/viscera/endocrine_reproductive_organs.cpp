// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 7: Endocrine Glands (Thyroid, Parathyroids, Inferior Thyroid Arteries,
 * Age-Involuting Fatty Thymus 22y->90y) & Internal Reproductive Systems (FULL edition).
 * Deterministic multithreaded assembly (`bs::parallel_for`) with 1T == 8T bit-exact output.
 */
#include "anatomy/visceral_organ_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/reproductive_submm.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/viscera/viscera_common.h"
#include "core/parallel_for.h"

namespace bs::anatomy {

using namespace viscera_detail;

// ================================================================================================
// Phase 4 Wave 7: Endocrine & Internal Reproductive Systems
// ================================================================================================

namespace {

inline float smoothstep_endo(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : std::clamp((x - e0) / d, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// Deterministic double-precision area-weighted smooth vertex normals (1T == 8T; safe for sub-mm tris).
std::vector<V3> compute_smooth_normals_det(const std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  std::vector<V3> nrm(nv, {0.0f, 1.0f, 0.0f});
  if (nv < 3u || nt == 0u) return nrm;
  struct D3 { double x = 0.0, y = 0.0, z = 0.0; };
  std::vector<D3> acc(nv);
  auto face_cross = [&](uint32_t a, uint32_t b, uint32_t c) -> D3 {
    const double e1x = static_cast<double>(pts[b].x) - static_cast<double>(pts[a].x);
    const double e1y = static_cast<double>(pts[b].y) - static_cast<double>(pts[a].y);
    const double e1z = static_cast<double>(pts[b].z) - static_cast<double>(pts[a].z);
    const double e2x = static_cast<double>(pts[c].x) - static_cast<double>(pts[a].x);
    const double e2y = static_cast<double>(pts[c].y) - static_cast<double>(pts[a].y);
    const double e2z = static_cast<double>(pts[c].z) - static_cast<double>(pts[a].z);
    return {e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x};
  };
  if (nt >= 1200u) {
    std::vector<D3> fcr(nt);
    bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
        if (a < nv && bb < nv && c < nv) fcr[t] = face_cross(a, bb, c);
      }
    }, 128u);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a < nv && bb < nv && c < nv) {
        for (uint32_t idx : {a, bb, c}) { acc[idx].x += fcr[t].x; acc[idx].y += fcr[t].y; acc[idx].z += fcr[t].z; }
      }
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const double l = std::sqrt(acc[i].x * acc[i].x + acc[i].y * acc[i].y + acc[i].z * acc[i].z);
        nrm[i] = (l > 1e-24) ? V3{static_cast<float>(acc[i].x / l), static_cast<float>(acc[i].y / l), static_cast<float>(acc[i].z / l)} : V3{0.0f, 1.0f, 0.0f};
      }
    }, 256u);
  } else {
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], bb = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a < nv && bb < nv && c < nv) {
        const D3 cr = face_cross(a, bb, c);
        for (uint32_t idx : {a, bb, c}) { acc[idx].x += cr.x; acc[idx].y += cr.y; acc[idx].z += cr.z; }
      }
    }
    for (size_t i = 0u; i < nv; ++i) {
      const double l = std::sqrt(acc[i].x * acc[i].x + acc[i].y * acc[i].y + acc[i].z * acc[i].z);
      nrm[i] = (l > 1e-24) ? V3{static_cast<float>(acc[i].x / l), static_cast<float>(acc[i].y / l), static_cast<float>(acc[i].z / l)} : V3{0.0f, 1.0f, 0.0f};
    }
  }
  return nrm;
}

void recompute_mesh_normals_det(ProceduralBoneMesh& m) {
  const size_t nv = m.positions.size() / 3u, nt = m.indices.size() / 3u;
  if (nv < 3u || nt == 0u || m.normals.size() != m.positions.size()) return;
  std::vector<V3> pts(nv);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) pts[i] = {m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
  }, 256u);
  const std::vector<V3> nrm = compute_smooth_normals_det(pts, m.indices);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      m.normals[i * 3u] = nrm[i].x; m.normals[i * 3u + 1u] = nrm[i].y; m.normals[i * 3u + 2u] = nrm[i].z;
    }
  }, 256u);
}

// Area-guarded sharp-crease fairing on raw decimated BP3D atlas meshes (never creates degenerate tris!).
void fair_atlas_sharp_creases(std::vector<V3>& pts, const std::vector<uint32_t>& tris) {
  const size_t nv = pts.size(), nt = tris.size() / 3u;
  if (nv < 6u || nt < 4u) return;
  std::vector<std::vector<uint32_t>> adj(nv), vtri(nv);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].insert(adj[a].end(), {b, c}); adj[b].insert(adj[b].end(), {a, c}); adj[c].insert(adj[c].end(), {a, b});
    vtri[a].push_back(static_cast<uint32_t>(t)); vtri[b].push_back(static_cast<uint32_t>(t)); vtri[c].push_back(static_cast<uint32_t>(t));
  }
  for (int pass = 0; pass < 14; ++pass) {
    const std::vector<V3> nrm = compute_smooth_normals_det(pts, tris);
    std::vector<uint8_t> flag(nv, 0u);
    size_t bad = 0u;
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t a = tris[t * 3u], b = tris[t * 3u + 1u], c = tris[t * 3u + 2u];
      if (a >= nv || b >= nv || c >= nv) continue;
      const V3 fn = cross3(pts[b] - pts[a], pts[c] - pts[a]);
      const float fl = len3(fn);
      if (fl < 1e-12f) continue;
      const V3 vn = nrm[a] + nrm[b] + nrm[c];
      if (dot3(fn, vn) < 0.05f * fl * len3(vn)) { flag[a] = flag[b] = flag[c] = 1u; ++bad; }
    }
    if (bad == 0u) break;
    std::vector<V3> nxt = pts;
    size_t moved = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (!flag[i] || adj[i].empty()) continue;
      V3 avg{};
      for (uint32_t nb : adj[i]) avg = avg + pts[nb];
      const V3 cand = lerp3(pts[i], avg * (1.0f / static_cast<float>(adj[i].size())), 0.42f);
      bool ok = true;
      for (uint32_t tid : vtri[i]) {
        const uint32_t a = tris[tid * 3u], b = tris[tid * 3u + 1u], c = tris[tid * 3u + 2u];
        const float old_a = len3(cross3(pts[b] - pts[a], pts[c] - pts[a]));
        const V3 pa = (a == i) ? cand : pts[a], pb = (b == i) ? cand : pts[b], pc = (c == i) ? cand : pts[c];
        const float new_a = len3(cross3(pb - pa, pc - pa));
        if (new_a < std::max(1.0e-10f, 0.35f * old_a)) { ok = false; break; }
      }
      if (ok) { nxt[i] = cand; ++moved; }
    }
    if (moved == 0u) break;
    pts.swap(nxt);
  }
}

// Coherent connected-component + convex harmonic bone clearance (zero tube/petal/node inversions!).
template <typename PushFn>
size_t push_clear_mesh_coherent_endo(
    ProceduralBoneMesh& m, const BoneSpatialHash& bh, float clearance_r, PushFn&& eval_push) {
  const size_t nv = m.positions.size() / 3u, nt = m.indices.size() / 3u;
  if (nv < 3u || nt == 0u || bh.samples.empty()) return 0u;
  std::vector<uint32_t> parent(nv), deg(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
  auto find_root = [&](uint32_t x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  auto unite = [&](uint32_t a, uint32_t b) { a = find_root(a); b = find_root(b); if (a != b) parent[std::max(a, b)] = std::min(a, b); };
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = m.indices[t * 3u], b = m.indices[t * 3u + 1u], c = m.indices[t * 3u + 2u];
    if (a < nv && b < nv && c < nv) { unite(a, b); unite(b, c); deg[a] += 2u; deg[b] += 2u; deg[c] += 2u; }
  }
  std::vector<uint32_t> comp_id(nv), off(nv + 1u, 0u);
  std::vector<V3> c_mn(nv, {1e9f, 1e9f, 1e9f}), c_mx(nv, {-1e9f, -1e9f, -1e9f});
  for (size_t i = 0u; i < nv; ++i) {
    const uint32_t r = find_root(static_cast<uint32_t>(i));
    comp_id[i] = r; off[i + 1u] = off[i] + deg[i];
    const float x = m.positions[i * 3u], y = m.positions[i * 3u + 1u], z = m.positions[i * 3u + 2u];
    c_mn[r].x = std::min(c_mn[r].x, x); c_mn[r].y = std::min(c_mn[r].y, y); c_mn[r].z = std::min(c_mn[r].z, z);
    c_mx[r].x = std::max(c_mx[r].x, x); c_mx[r].y = std::max(c_mx[r].y, y); c_mx[r].z = std::max(c_mx[r].z, z);
  }
  std::vector<uint8_t> is_small(nv, 0u);
  for (size_t i = 0u; i < nv; ++i) if (comp_id[i] == i && len3(c_mx[i] - c_mn[i]) < 0.125f) is_small[i] = 1u;
  std::vector<uint32_t> adj(off[nv]), cur = off;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = m.indices[t * 3u], b = m.indices[t * 3u + 1u], c = m.indices[t * 3u + 2u];
    if (a < nv && b < nv && c < nv) {
      adj[cur[a]++] = b; adj[cur[a]++] = c; adj[cur[b]++] = a; adj[cur[b]++] = c; adj[cur[c]++] = a; adj[cur[c]++] = b;
    }
  }
  constexpr size_t kChunk = 256u;
  const size_t n_chunks = (nv + kChunk - 1u) / kChunk;
  std::vector<V3> raw_disp(nv), disp(nv), disp_nxt(nv);
  std::vector<size_t> c_pushes(n_chunks, 0u);
  size_t total_moved = 0u;
  for (int pass = 0; pass < 4; ++pass) {
    bs::parallel_for(0u, n_chunks, [&](size_t ci) {
      const size_t i0 = ci * kChunk, i1 = std::min(nv, i0 + kChunk);
      size_t loc = 0u;
      for (size_t i = i0; i < i1; ++i) {
        const V3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
        BoneSpatialHash::Sample ns{}; float d = 0.0f;
        if (bh.nearest(p, clearance_r, ns, d)) { raw_disp[i] = eval_push(p, ns, d); ++loc; }
        else raw_disp[i] = {};
      }
      c_pushes[ci] = loc;
    });
    size_t pass_moved = 0u;
    for (size_t cp : c_pushes) pass_moved += cp;
    if (pass_moved == 0u) break;
    total_moved += pass_moved;

    std::vector<V3> c_dir_sum(nv, V3{});
    std::vector<float> c_max_mag(nv, 0.0f);
    bool has_large_push = false;
    for (size_t i = 0u; i < nv; ++i) {
      const float ml = len3(raw_disp[i]);
      if (ml <= 1e-7f) continue;
      const uint32_t r = comp_id[i];
      if (is_small[r]) { c_dir_sum[r] = c_dir_sum[r] + raw_disp[i]; c_max_mag[r] = std::max(c_max_mag[r], ml); }
      else has_large_push = true;
    }
    for (size_t i = 0u; i < nv; ++i) {
      const uint32_t r = comp_id[i];
      disp[i] = is_small[r] ? ((c_max_mag[r] > 1e-7f) ? (norm3(c_dir_sum[r]) * c_max_mag[r]) : V3{}) : raw_disp[i];
    }
    if (has_large_push) {
      for (int dp = 0; dp < 16; ++dp) {
        bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
          for (size_t i = b; i < e; ++i) {
            if (is_small[comp_id[i]]) { disp_nxt[i] = disp[i]; continue; }
            const uint32_t nb0 = off[i], nb1 = off[i + 1u];
            V3 sm = disp[i];
            if (nb1 > nb0) {
              V3 avg{};
              for (uint32_t k = nb0; k < nb1; ++k) avg = avg + disp[adj[k]];
              sm = disp[i] * 0.45f + (avg * (1.0f / static_cast<float>(nb1 - nb0))) * 0.55f;
            }
            const float rl = len3(raw_disp[i]);
            if (rl > 1e-7f) {
              const V3 rdir = raw_disp[i] * (1.0f / rl);
              const float proj = dot3(sm, rdir);
              if (proj < rl) sm = sm + rdir * (rl - proj);
            }
            disp_nxt[i] = sm;
          }
        }, 256u);
        disp.swap(disp_nxt);
      }
    }
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        m.positions[i * 3u] += disp[i].x; m.positions[i * 3u + 1u] += disp[i].y; m.positions[i * 3u + 2u] += disp[i].z;
      }
    }, 256u);
  }
  if (total_moved > 0u) recompute_mesh_normals_det(m);
  return total_moved;
}

void append_submesh_endo_det(
    MeshAccum& acc, const std::vector<V3>& pts, const std::vector<uint32_t>& tris,
    const std::vector<uint8_t>& mat_v, const std::vector<uint8_t>& ao_v,
    const std::vector<uint8_t>& ja_v, const std::vector<uint8_t>& jb_v, const std::vector<float>& wa_v) {
  const size_t nv = pts.size();
  if (nv < 3u || tris.size() < 3u) return;
  auto& m = acc.mesh;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  const std::vector<V3> nrm = compute_smooth_normals_det(pts, tris);
  m.positions.reserve(m.positions.size() + nv * 3u); m.normals.reserve(m.normals.size() + nv * 3u);
  m.vertex_ao.reserve(m.vertex_ao.size() + nv); m.vertex_material.reserve(m.vertex_material.size() + nv);
  m.vertex_joint_id.reserve(m.vertex_joint_id.size() + nv); m.vertex_joint_id_b.reserve(m.vertex_joint_id_b.size() + nv);
  m.vertex_joint_w_a.reserve(m.vertex_joint_w_a.size() + nv);
  for (size_t i = 0u; i < nv; ++i) {
    m.positions.insert(m.positions.end(), {pts[i].x, pts[i].y, pts[i].z});
    m.normals.insert(m.normals.end(), {nrm[i].x, nrm[i].y, nrm[i].z});
    m.vertex_ao.push_back((i < ao_v.size()) ? ao_v[i] : 220u);
    m.vertex_material.push_back((i < mat_v.size()) ? mat_v[i] : static_cast<uint8_t>(m.material));
    m.vertex_joint_id.push_back((i < ja_v.size()) ? ja_v[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_id_b.push_back((i < jb_v.size()) ? jb_v[i] : static_cast<uint8_t>(RigJointId::Thorax));
    m.vertex_joint_w_a.push_back((i < wa_v.size()) ? wa_v[i] : 0.5f);
  }
  m.indices.reserve(m.indices.size() + tris.size());
  for (size_t i = 0u; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a < nv && b < nv && c < nv && a != b && b != c && a != c) m.indices.insert(m.indices.end(), {base + a, base + b, base + c});
  }
}

void merge_mesh_accum_endo(MeshAccum& dst, const MeshAccum& src) {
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

// Parallel-extracted, deterministically binned thoracic+pelvic BoneSpatialHash builder.
void build_bone_hash_parallel(BoneSpatialHash& bh, const ProceduralSkeleton& sk, bool include_pelvis) {
  bh.samples.clear();
  bh.bins.clear();
  const size_t nparts = sk.parts.size();
  std::vector<std::vector<BoneSpatialHash::Sample>> part_samples(nparts);
  std::vector<V3> part_sac_sum(nparts), part_pub_sum(nparts);
  std::vector<size_t> part_sac_n(nparts, 0u), part_pub_n(nparts, 0u);

  bs::parallel_for(0u, nparts, [&](size_t pi) {
    const auto& pt = sk.parts[pi];
    if (!is_thoracic_bone_part(pt.name) && !(include_pelvis && is_pelvic_bone_part(pt.name))) return;
    const size_t nv = pt.positions.size() / 3u;
    if (nv == 0u) return;
    const size_t step = (nv > 4000u) ? 2u : 1u;
    auto& out = part_samples[pi];
    out.reserve((nv + step - 1u) / step);
    const bool is_sac = (pt.name == "Sacrum");
    const bool is_pub = (pt.name == "PubicSymphysisFibrocartilage");
    const bool has_nrm = (pt.normals.size() == nv * 3u);
    for (size_t i = 0u; i < nv; i += step) {
      const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      const V3 n = has_nrm
          ? norm3({pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
          : V3{0.0f, 0.0f, 1.0f};
      out.push_back({p, n, static_cast<uint16_t>(pi)});
      if (is_sac) { part_sac_sum[pi] = part_sac_sum[pi] + p; ++part_sac_n[pi]; }
      else if (is_pub) { part_pub_sum[pi] = part_pub_sum[pi] + p; ++part_pub_n[pi]; }
    }
  });

  size_t total = 0u;
  V3 sac_c{}, pub_c{};
  size_t ns = 0u, np = 0u;
  for (size_t pi = 0u; pi < nparts; ++pi) {
    total += part_samples[pi].size();
    sac_c = sac_c + part_sac_sum[pi]; ns += part_sac_n[pi];
    pub_c = pub_c + part_pub_sum[pi]; np += part_pub_n[pi];
  }
  bh.samples.reserve(total);
  bh.bins.reserve(total / 4u + 64u);
  for (size_t pi = 0u; pi < nparts; ++pi) {
    for (const auto& s : part_samples[pi]) {
      const uint32_t id = static_cast<uint32_t>(bh.samples.size());
      bh.samples.push_back(s);
      bh.bins[BoneSpatialHash::key(
          static_cast<int>(std::floor(s.pos.x / bh.cell)),
          static_cast<int>(std::floor(s.pos.y / bh.cell)),
          static_cast<int>(std::floor(s.pos.z / bh.cell)))].push_back(id);
    }
  }
  if (ns > 0u && np > 0u) {
    bh.pelv_ctr = (sac_c * (1.0f / static_cast<float>(ns)) + pub_c * (1.0f / static_cast<float>(np))) * 0.5f;
  }
}

// Single-pole watertight ellipsoid (open_edges == 0, deg == 0, inv == 0) for Parathyroids.
void append_watertight_ellipsoid_endo(
    MeshAccum& acc, const V3& ctr, const V3& rx, const V3& ry, const V3& rz,
    BoneMaterialKind mat, uint8_t j_a, uint8_t j_b, float w_a) {
  constexpr int kLat = 10, kLon = 16, n_int = kLat - 1;
  std::vector<V3> pts; std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(n_int * kLon + 2));
  pts.push_back(ctr + ry);
  for (int i = 1; i < kLat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(kLat), st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < kLon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kLon);
      pts.push_back(ctr + rx * (st * std::cos(ph)) + ry * ct + rz * (st * std::sin(ph)));
    }
  }
  const uint32_t p_south = static_cast<uint32_t>(pts.size());
  pts.push_back(ctr - ry);
  for (int j = 0; j < kLon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
    tris.insert(tris.end(), {0u, 1u + jn, 1u + static_cast<uint32_t>(j)});
  }
  for (int i = 0; i + 1 < n_int; ++i) {
    const uint32_t rA = 1u + static_cast<uint32_t>(i * kLon), rB = 1u + static_cast<uint32_t>((i + 1) * kLon);
    for (int j = 0; j < kLon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
      const uint32_t a = rA + static_cast<uint32_t>(j), b = rA + jn, c = rB + static_cast<uint32_t>(j), d = rB + jn;
      tris.insert(tris.end(), {a, d, c, a, b, d});
    }
  }
  const uint32_t r_last = 1u + static_cast<uint32_t>((n_int - 1) * kLon);
  for (int j = 0; j < kLon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kLon);
    tris.insert(tris.end(), {p_south, r_last + static_cast<uint32_t>(j), r_last + jn});
  }
  const size_t nv = pts.size();
  append_submesh_endo_det(acc, pts, tris, std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                          std::vector<uint8_t>(nv, 238u), std::vector<uint8_t>(nv, j_a),
                          std::vector<uint8_t>(nv, j_b), std::vector<float>(nv, w_a));
}

// Twist-free Bishop parallel-transport watertight domed-cap tube (open_edges == 0, inv == 0).
void append_watertight_tube_endo(
    MeshAccum& acc, const std::vector<V3>& spine, const std::vector<float>& rx_list,
    const std::vector<float>& ry_list, int segs, BoneMaterialKind mat,
    uint8_t ao_val, uint8_t j_a, uint8_t j_b, float w_a) {
  const size_t np = spine.size();
  if (np < 2u || rx_list.size() != np || ry_list.size() != np || segs < 6) return;
  std::vector<V3> u_fr(np), v_fr(np), t_fr(np);
  V3 prev_u{1.0f, 0.0f, 0.0f}, prev_t{};
  for (size_t i = 0u; i < np; ++i) {
    const V3 tang = (i == 0u) ? norm3(spine[1] - spine[0])
                              : ((i + 1u == np) ? norm3(spine[np - 1u] - spine[np - 2u]) : norm3(spine[i + 1u] - spine[i - 1u]));
    V3 u;
    if (i == 0u) {
      const V3 ref = (std::fabs(tang.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 0.0f, 1.0f};
      u = norm3(ref - tang * dot3(ref, tang));
    } else {
      const V3 b = cross3(prev_t, tang); const float bl = len3(b);
      if (bl > 1e-6f) {
        const V3 ax = b * (1.0f / bl);
        const float ca = std::clamp(dot3(prev_t, tang), -1.0f, 1.0f), sa = std::sqrt(std::max(0.0f, 1.0f - ca * ca));
        u = prev_u * ca + cross3(ax, prev_u) * sa + ax * (dot3(ax, prev_u) * (1.0f - ca));
      } else { u = prev_u; }
      u = norm3(u - tang * dot3(u, tang));
    }
    prev_u = u; prev_t = tang; t_fr[i] = tang; u_fr[i] = u; v_fr[i] = norm3(cross3(tang, u));
  }
  const size_t total_r = np + 2u;
  std::vector<V3> pts; std::vector<uint32_t> tris;
  pts.reserve(total_r * static_cast<size_t>(segs) + 2u);
  const float r0_cap = 0.50f * (rx_list.front() + ry_list.front()), r1_cap = 0.50f * (rx_list.back() + ry_list.back());
  auto emit_ring = [&](const V3& c, const V3& ua, const V3& va, float rxi, float ryi) {
    for (int s = 0; s < segs; ++s) {
      const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
      pts.push_back(c + ua * (rxi * std::cos(ang)) + va * (ryi * std::sin(ang)));
    }
  };
  emit_ring(spine.front() - t_fr.front() * (r0_cap * 0.45f), u_fr.front(), v_fr.front(), rx_list.front() * 0.68f, ry_list.front() * 0.68f);
  for (size_t i = 0u; i < np; ++i) emit_ring(spine[i], u_fr[i], v_fr[i], rx_list[i], ry_list[i]);
  emit_ring(spine.back() + t_fr.back() * (r1_cap * 0.45f), u_fr.back(), v_fr.back(), rx_list.back() * 0.68f, ry_list.back() * 0.68f);
  const uint32_t c0 = static_cast<uint32_t>(pts.size()); pts.push_back(spine.front() - t_fr.front() * (r0_cap * 0.72f));
  const uint32_t c1 = static_cast<uint32_t>(pts.size()); pts.push_back(spine.back() + t_fr.back() * (r1_cap * 0.72f));
  for (size_t i = 0u; i + 1u < total_r; ++i) {
    const uint32_t rA = static_cast<uint32_t>(i * static_cast<size_t>(segs)), rB = static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const uint32_t su = static_cast<uint32_t>(s), sn = static_cast<uint32_t>((s + 1) % segs);
      tris.insert(tris.end(), {rA + su, rA + sn, rB + sn, rA + su, rB + sn, rB + su});
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((total_r - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const uint32_t su = static_cast<uint32_t>(s), sn = static_cast<uint32_t>((s + 1) % segs);
    tris.insert(tris.end(), {c0, sn, su, c1, last_r + su, last_r + sn});
  }
  const size_t nv = pts.size();
  append_submesh_endo_det(acc, pts, tris, std::vector<uint8_t>(nv, static_cast<uint8_t>(mat)),
                          std::vector<uint8_t>(nv, ao_val), std::vector<uint8_t>(nv, j_a),
                          std::vector<uint8_t>(nv, j_b), std::vector<float>(nv, w_a));
}

/// Appends a smooth watertight sculpted Thyroid lateral lobe hugging the anterolateral trachea
/// (closed rounded inferior & superior pole domes, open_edges == 0, inv == 0!).
void append_thyroid_lobe(
    MeshAccum& acc,
    const V3& trach_ctr,
    float trach_r,
    float lobe_h,
    float lobe_thick,
    float side_sign,  // +1 = Left (+X), -1 = Right (-X)
    uint8_t j_cerv,
    uint8_t j_thor) {
  constexpr int kRings = 24;  // Interior latitude rings (plus single inferior & superior pole domes)
  constexpr int kSegs = 24;
  std::vector<V3> pts;
  std::vector<uint8_t> ao_v;
  std::vector<uint32_t> tris;
  pts.reserve(static_cast<size_t>(kRings * kSegs + 2));
  ao_v.reserve(static_cast<size_t>(kRings * kSegs + 2));

  auto lobe_center_at = [&](float u) -> V3 {
    const float y = trach_ctr.y + (u - 0.46f) * lobe_h;
    const float env = std::sin(kPi * std::clamp(u, 0.0f, 1.0f));
    const float teardrop = std::pow(std::max(0.0f, env), 0.72f) * (1.16f - 0.36f * u);
    const float r_rad = std::max(0.0005f, lobe_thick * 0.56f * teardrop);
    const float phi_c = side_sign * (0.76f + 0.22f * u);
    const float ring_r = trach_r + r_rad * 0.78f + 0.0010f;
    return {trach_ctr.x + std::sin(phi_c) * ring_r, y, trach_ctr.z + std::cos(phi_c) * ring_r};
  };

  for (int ir = 0; ir < kRings; ++ir) {
    // Cosine-paced u in [0.025, 0.975] gives plump smooth rounded poles with zero pinches!
    const float t_lin = (static_cast<float>(ir) + 0.5f) / static_cast<float>(kRings);
    const float u = 0.020f + 0.960f * (0.5f - 0.5f * std::cos(kPi * t_lin));
    const float env = std::sin(kPi * std::clamp(u, 0.0f, 1.0f));
    const float teardrop = std::pow(std::max(0.0f, env), 0.72f) * (1.16f - 0.36f * u);
    const float r_rad = std::max(0.0008f, lobe_thick * 0.56f * teardrop);
    const float r_arc = std::max(0.0008f, lobe_thick * 0.78f * teardrop);

    const float phi_c = side_sign * (0.76f + 0.22f * u);
    const V3 lobe_c = lobe_center_at(u);
    const V3 e_rad{std::sin(phi_c), 0.0f, std::cos(phi_c)};
    const V3 e_tan{std::cos(phi_c) * side_sign, 0.0f, -std::sin(phi_c) * side_sign};

    for (int s = 0; s < kSegs; ++s) {
      const float a = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kSegs);
      const float ca = std::cos(a), sa = std::sin(a);
      float rad_off = ca * r_rad;
      if (ca < 0.0f) rad_off *= 0.80f;
      const float lob = 1.0f + 0.032f * std::sin(a * 3.0f + u * 8.0f) * std::cos(u * 10.0f) * env;
      V3 p = lobe_c + e_rad * (rad_off * lob) + e_tan * (sa * r_arc * lob);
      // C2-smooth radial clearance around tracheal cylinder (ZERO sharp flat kink or inverted face!)
      const float dx = p.x - trach_ctr.x, dz = p.z - trach_ctr.z;
      const float rr = std::sqrt(dx * dx + dz * dz);
      const float min_r = trach_r + 0.0006f;
      if (rr > 1e-5f) {
        const float deficit = min_r - rr;
        const float eps = 0.0005f;
        const float push = 0.5f * (deficit + std::sqrt(deficit * deficit + eps * eps)) - 0.5f * eps;
        if (push > 0.0f) {
          const float new_r = rr + push;
          p.x = trach_ctr.x + dx * (new_r / rr);
          p.z = trach_ctr.z + dz * (new_r / rr);
        }
      }
      pts.push_back(p);
      ao_v.push_back(static_cast<uint8_t>(std::clamp(232.0f + 12.0f * (lob - 1.0f) * 20.0f - (ca < 0.0f ? 10.0f * (-ca) : 0.0f), 204.0f, 242.0f)));
    }
  }

  // Watertight inferior & superior rounded pole vertices
  const uint32_t c_inf = static_cast<uint32_t>(pts.size());
  pts.push_back(lobe_center_at(0.0f) + V3{0.0f, -0.0006f, 0.0f});
  ao_v.push_back(228u);
  const uint32_t c_sup = static_cast<uint32_t>(pts.size());
  pts.push_back(lobe_center_at(1.0f) + V3{0.0f, +0.0006f, 0.0f});
  ao_v.push_back(234u);

  for (int ir = 0; ir + 1 < kRings; ++ir) {
    const uint32_t rA = static_cast<uint32_t>(ir * kSegs);
    const uint32_t rB = static_cast<uint32_t>((ir + 1) * kSegs);
    for (int s = 0; s < kSegs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
      if (side_sign > 0.0f) {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rA + sn); tris.push_back(rB + sn);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rB + static_cast<uint32_t>(s));
      } else {
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + sn); tris.push_back(rA + sn);
        tris.push_back(rA + static_cast<uint32_t>(s)); tris.push_back(rB + static_cast<uint32_t>(s)); tris.push_back(rB + sn);
      }
    }
  }
  const uint32_t last_r = static_cast<uint32_t>((kRings - 1) * kSegs);
  for (int s = 0; s < kSegs; ++s) {
    const uint32_t su = static_cast<uint32_t>(s);
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kSegs);
    if (side_sign > 0.0f) {
      tris.push_back(c_inf); tris.push_back(sn);          tris.push_back(su);
      tris.push_back(c_sup); tris.push_back(last_r + su); tris.push_back(last_r + sn);
    } else {
      tris.push_back(c_inf); tris.push_back(su);          tris.push_back(sn);
      tris.push_back(c_sup); tris.push_back(last_r + sn); tris.push_back(last_r + su);
    }
  }

  const size_t nv = pts.size();
  append_submesh_endo_det(acc, pts, tris,
                          std::vector<uint8_t>(nv, static_cast<uint8_t>(BoneMaterialKind::EndocrineThyroid)),
                          ao_v,
                          std::vector<uint8_t>(nv, j_cerv),
                          std::vector<uint8_t>(nv, j_thor),
                          std::vector<float>(nv, 0.85f));
}

/// Applies age-accurate Steinmann/Baron thymic fatty involution (23y -> 90y; exact 0.0000 on <= 23y!).
/// Transforms convex lymphoid young-adult thymic lobes into sleek AP-thinned, gently concave-bordered
/// lobulated adipose-infiltrated mediastinal remnants while keeping `EndocrineThymus` material ID.
void apply_thymic_fatty_involution(
    std::vector<V3>& pos,
    std::vector<uint8_t>& ao,
    float age_years,
    float lymphoid_frac,
    float h_scale) {
  if (pos.size() < 8u || age_years <= 23.0f) return;
  const float fat_w = smoothstep_endo(23.0f, 90.0f, age_years);
  const float senile_60 = smoothstep_endo(60.0f, 90.0f, age_years);
  const float adipose_01 = std::clamp(1.0f - lymphoid_frac, 0.0f, 1.0f);
  if (fat_w <= 1e-5f) return;

  V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f}, ctr{};
  for (const auto& p : pos) {
    mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
    mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
    ctr = ctr + p;
  }
  ctr = ctr * (1.0f / static_cast<float>(pos.size()));
  const float span_x = std::max(0.004f, mx.x - mn.x);
  const float span_y = std::max(0.008f, mx.y - mn.y);
  const float span_z = std::max(0.004f, mx.z - mn.z);

  // Anisotropic AP thinning (young plump pyramidal lobe -> sleek flat fatty-involuted arrowhead)
  const float z_scale = 1.0f - (0.12f * fat_w + 0.08f * senile_60);
  const float x_concave = 0.07f * fat_w + 0.05f * senile_60;
  const float y_retract = 0.04f * fat_w + 0.04f * senile_60;

  for (size_t i = 0u; i < pos.size(); ++i) {
    V3 rel = pos[i] - ctr;
    const float ny = std::clamp((pos[i].y - mn.y) / span_y, 0.0f, 1.0f);
    const float mid_env = std::sin(kPi * ny);
    // Thin anteroposterior thickness + gently concave mid-height lateral borders + mild cranial retraction
    rel.z *= z_scale;
    rel.x *= (1.0f - x_concave * mid_env);
    if (rel.y > 0.0f) rel.y *= (1.0f - y_retract);
    // Subtle smooth adipose lobule undulation (strictly bounded so zero inverted triangles!)
    const float lob = std::sin((rel.x / span_x) * 8.5f + (rel.y / span_y) * 9.5f) *
                      std::cos((rel.y / span_y) * 7.0f - (rel.z / span_z) * 5.0f);
    const float lob_amp = 0.00038f * fat_w * adipose_01 * h_scale;
    const V3 rdir = norm3(rel);
    pos[i] = ctr + rel + rdir * (lob * lob_amp);
    if (i < ao.size()) {
      const float ao_delta = (6.0f * adipose_01 + 10.0f * lob * fat_w) * (0.4f + 0.6f * senile_60);
      ao[i] = static_cast<uint8_t>(std::clamp(static_cast<float>(ao[i]) + ao_delta, 145.0f, 246.0f));
    }
  }
}

/// Clinical True-Pelvis Coordinate Frame measured directly from Pubic Symphysis & S4-S5 Sacral Hollow.
struct TruePelvisFrame {
  bool valid = false;
  float mid_x = 0.0f;
  float sym_bot_y = -0.078f;
  float sym_top_y = -0.056f;
  float sym_mid_y = -0.067f;
  float sym_post_z = 0.044f;
  float sym_ant_z = 0.070f;
  float sac_hollow_z = -0.056f;
  float sac_top_y = 0.086f;
  float sac_bot_y = -0.052f;
  float ap_span = 0.100f;
  float mid_z = -0.006f;
  float ischial_y = -0.052f;
};

TruePelvisFrame measure_true_pelvis_frame(const ProceduralSkeleton& skel, float h_scale) {
  TruePelvisFrame pf{};
  const ProceduralBoneMesh* sym = nullptr;
  const ProceduralBoneMesh* sac = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "PubicSymphysisFibrocartilage" && !pt.positions.empty()) sym = &pt;
    else if (pt.name == "Sacrum" && !pt.positions.empty()) sac = &pt;
  }
  if (!sym || !sac) return pf;

  V3 sym_mn{1e9f, 1e9f, 1e9f}, sym_mx{-1e9f, -1e9f, -1e9f}, sym_c{};
  const size_t nsym = sym->positions.size() / 3u;
  for (size_t i = 0; i < nsym; ++i) {
    const V3 p{sym->positions[i * 3u], sym->positions[i * 3u + 1u], sym->positions[i * 3u + 2u]};
    sym_mn.x = std::min(sym_mn.x, p.x); sym_mn.y = std::min(sym_mn.y, p.y); sym_mn.z = std::min(sym_mn.z, p.z);
    sym_mx.x = std::max(sym_mx.x, p.x); sym_mx.y = std::max(sym_mx.y, p.y); sym_mx.z = std::max(sym_mx.z, p.z);
    sym_c = sym_c + p;
  }
  sym_c = sym_c * (1.0f / static_cast<float>(nsym));

  V3 sac_mn{1e9f, 1e9f, 1e9f}, sac_mx{-1e9f, -1e9f, -1e9f}, sac_c{};
  const size_t nsac = sac->positions.size() / 3u;
  for (size_t i = 0; i < nsac; ++i) {
    const V3 p{sac->positions[i * 3u], sac->positions[i * 3u + 1u], sac->positions[i * 3u + 2u]};
    sac_mn.x = std::min(sac_mn.x, p.x); sac_mn.y = std::min(sac_mn.y, p.y); sac_mn.z = std::min(sac_mn.z, p.z);
    sac_mx.x = std::max(sac_mx.x, p.x); sac_mx.y = std::max(sac_mx.y, p.y); sac_mx.z = std::max(sac_mx.z, p.z);
    sac_c = sac_c + p;
  }
  sac_c = sac_c * (1.0f / static_cast<float>(nsac));

  pf.mid_x = 0.5f * (sym_c.x + sac_c.x);
  pf.sym_bot_y = sym_mn.y;
  pf.sym_top_y = sym_mx.y;
  pf.sym_mid_y = sym_c.y;
  pf.sym_post_z = sym_mn.z;
  pf.sym_ant_z = sym_mx.z;
  pf.sac_bot_y = sac_mn.y;
  pf.sac_top_y = sac_mx.y;

  const float y_cut = sac_mn.y + 0.42f * (sac_mx.y - sac_mn.y);
  float hollow_z = -1e9f;
  size_t hcnt = 0u;
  for (size_t i = 0; i < nsac; ++i) {
    const float px = sac->positions[i * 3u];
    const float py = sac->positions[i * 3u + 1u];
    const float pz = sac->positions[i * 3u + 2u];
    if (std::fabs(px - pf.mid_x) < 0.022f && py <= y_cut) {
      hollow_z = std::max(hollow_z, pz);
      ++hcnt;
    }
  }
  pf.sac_hollow_z = (hcnt > 8u) ? hollow_z : (sac_c.z - 0.010f * h_scale);
  pf.ap_span = std::max(0.065f, pf.sym_post_z - pf.sac_hollow_z);
  pf.mid_z = 0.5f * (pf.sym_post_z + pf.sac_hollow_z);
  pf.ischial_y = pf.sym_top_y + 0.004f * h_scale;
  pf.valid = true;
  return pf;
}

#if BS_EDITION_FULL
/// Collapses all vertices of a MeshAccum cleanly to a 0.05 mm micro-point at `anchor`
/// so morph=1, rig=1 topology remains 100% invariant across opposite-sex states.
void collapse_mesh_to_homologue(MeshAccum& acc, const V3& anchor) {
  const size_t nv = acc.mesh.positions.size() / 3u;
  if (nv == 0u) return;
  V3 c{};
  for (size_t i = 0; i < nv; ++i) {
    c.x += acc.mesh.positions[i * 3u];
    c.y += acc.mesh.positions[i * 3u + 1u];
    c.z += acc.mesh.positions[i * 3u + 2u];
  }
  c = c * (1.0f / static_cast<float>(nv));
  for (size_t i = 0; i < nv; ++i) {
    acc.mesh.positions[i * 3u + 0u] = anchor.x + (acc.mesh.positions[i * 3u + 0u] - c.x) * 0.001f;
    acc.mesh.positions[i * 3u + 1u] = anchor.y + (acc.mesh.positions[i * 3u + 1u] - c.y) * 0.001f;
    acc.mesh.positions[i * 3u + 2u] = anchor.z + (acc.mesh.positions[i * 3u + 2u] - c.z) * 0.001f;
  }
}
#endif

}  // namespace

EndocrineReproductiveBuildResult attach_endocrine_reproductive_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const EndocrineReproductiveOptions& opt) {
  EndocrineReproductiveBuildResult res{};
  physiology::EndocrineReproductiveInput ein{};
  ein.menstrual_cycle_day = opt.menstrual_cycle_day;
  ein.stress_cortisol_01 = opt.stress_cortisol_01;
  ein.iodine_sufficiency_01 = opt.iodine_sufficiency_01;
  res.physio = physiology::evaluate_endocrine_reproductive_physiology(genome, ein);

  // Remove any previously attached Wave 7 parts so re-attachment is cleanly idempotent!
  skel.parts.erase(
      std::remove_if(skel.parts.begin(), skel.parts.end(),
                     [](const ProceduralBoneMesh& p) { return is_endocrine_repro_organ_part(p.name); }),
      skel.parts.end());

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float sex_m = is_male ? 1.0f : 0.0f;
  const float age_yr = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float age_u = static_cast<float>(std::clamp((genome.age_years - 23.0) / 62.0, 0.0, 1.0));
  const float h_scale = static_cast<float>(std::clamp(genome.height_m / (is_male ? 1.78 : 1.74), 0.80, 1.24));
  const ThoraxFrame tf = measure_live_thorax(skel);
  const OrganAtlas* atlas = OrganAtlas::global();

  BoneSpatialHash bone_hash;
  if (opt.enforce_bone_clearance) build_bone_hash_parallel(bone_hash, skel, true);

  constexpr uint8_t jCerv = static_cast<uint8_t>(RigJointId::Cervical);
  constexpr uint8_t jThor = static_cast<uint8_t>(RigJointId::Thorax);
  constexpr uint8_t jPelv = static_cast<uint8_t>(RigJointId::PelvisRoot);

  auto part_bbox = [&](const char* nm, V3& mn, V3& mx, V3& ctr) -> bool {
    for (const auto& pt : skel.parts) {
      if (pt.name != nm || pt.positions.empty()) continue;
      mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f}; ctr = {};
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0; i < nv; ++i) {
        const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
        ctr = ctr + p;
      }
      ctr = ctr * (1.0f / static_cast<float>(nv));
      return true;
    }
    return false;
  };

  const bool want_endo = (opt.view_mode == EndocrineViewMode::Intact ||
                          opt.view_mode == EndocrineViewMode::EndocrineOnly);
  const bool want_repro_opt = (opt.view_mode == EndocrineViewMode::Intact ||
                               opt.view_mode == EndocrineViewMode::ReproductiveOnly ||
                               opt.view_mode == EndocrineViewMode::PelvicSagittalCutaway) &&
                              opt.include_reproductive;
  const bool sagittal_cut = (opt.view_mode == EndocrineViewMode::PelvicSagittalCutaway);
  (void)jPelv; (void)want_repro_opt; (void)sagittal_cut;

  V3 atlas_shift{};
  if (atlas && atlas->is_loaded()) {
    const V3 ref_f23{atlas->ref_med_f23[0], atlas->ref_med_f23[1], atlas->ref_med_f23[2]};
    const V3 ref_m25{atlas->ref_med_m25[0], atlas->ref_med_m25[1], atlas->ref_med_m25[2]};
    const V3 ref_f85{atlas->ref_med_f85[0], atlas->ref_med_f85[1], atlas->ref_med_f85[2]};
    const V3 ref_med = ref_f23 + (ref_m25 - ref_f23) * sex_m + (ref_f85 - ref_f23) * age_u;
    atlas_shift = tf.mediastinum_ctr - ref_med;
  }

  auto eval_atlas_positions = [&](const OrganAtlasStructure& s, std::vector<V3>& out) {
    out.resize(s.num_verts);
    for (uint32_t i = 0; i < s.num_verts; ++i) {
      const float x = s.pos_female[i * 3u + 0u] +
                      static_cast<float>(s.d_male[i * 3u + 0u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 0u]) * s.scale_age * age_u;
      const float y = s.pos_female[i * 3u + 1u] +
                      static_cast<float>(s.d_male[i * 3u + 1u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 1u]) * s.scale_age * age_u;
      const float z = s.pos_female[i * 3u + 2u] +
                      static_cast<float>(s.d_male[i * 3u + 2u]) * s.scale_male * sex_m +
                      static_cast<float>(s.d_age[i * 3u + 2u]) * s.scale_age * age_u;
      out[i] = V3{x, y, z} + atlas_shift;
    }
  };

  // ============================================================================================
  // 1. ENDOCRINE GLANDS (BOTH FULL & CENSORED EDITIONS — PARALLEL DETERMINISTIC ASSEMBLY!):
  //    Thyroid Gland (Watertight Lobes + Isthmus + Pyramidal Lobe), 4 Watertight Parathyroids,
  //    Inferior Thyroid Arteries (BP3D), & Age-Involuting Fatty Bilobed Thymus (BP3D 22y->90y)
  // ============================================================================================
  if (want_endo && (opt.include_thyroid_parathyroids || opt.include_thymus)) {
    MeshAccum acc_endo;
    acc_endo.init("FMA9603", "Organ_EndocrineGlands", BoneMaterialKind::EndocrineThyroid, 75.0f);

    V3 c5_mn{}, c5_mx{}, c5_c{}, c6_mn{}, c6_mx{}, c6_c{}, c7_mn{}, c7_mx{}, c7_c{}, st_mn{}, st_mx{}, st_c{};
    const bool has_c5 = part_bbox("C5", c5_mn, c5_mx, c5_c);
    const bool has_c6 = part_bbox("C6", c6_mn, c6_mx, c6_c);
    const bool has_c7 = part_bbox("C7", c7_mn, c7_mx, c7_c);
    const bool has_st = part_bbox("Sternum", st_mn, st_mx, st_c);

    V3 trach_ctr{0.0f, tf.mediastinum_ctr.y + 0.180f * h_scale, tf.mediastinum_ctr.z + 0.014f * h_scale};
    float trach_r = 0.0096f * (is_male ? 1.06f : 1.0f) * h_scale;
    if (has_c6 && has_c7) {
      const float y_c67 = 0.30f * c6_c.y + 0.70f * c7_c.y - 0.009f * h_scale;
      const float z_front = std::max(c6_mx.z, c7_mx.z);
      trach_ctr = {0.5f * (c6_c.x + c7_c.x), y_c67, z_front + 0.0175f * h_scale};
    } else if (has_c5) {
      trach_ctr = {c5_c.x, c5_c.y - 0.036f * h_scale, c5_mx.z + 0.0175f * h_scale};
    }
    for (const auto& pt : skel.parts) {
      if (pt.name != "Organ_TracheaLarynx" || pt.positions.empty()) continue;
      const size_t nv = pt.positions.size() / 3u;
      float sx = 0.0f, sz = 0.0f, xmn = 1e9f, xmx = -1e9f;
      size_t cnt = 0u;
      const float y_lo = trach_ctr.y - 0.020f, y_hi = trach_ctr.y + 0.016f;
      for (size_t i = 0; i < nv; ++i) {
        const float py = pt.positions[i * 3u + 1u];
        if (py < y_lo || py > y_hi) continue;
        const float px = pt.positions[i * 3u], pz = pt.positions[i * 3u + 2u];
        sx += px; sz += pz;
        xmn = std::min(xmn, px); xmx = std::max(xmx, px);
        ++cnt;
      }
      if (cnt >= 20u) {
        trach_ctr.x = sx / static_cast<float>(cnt);
        trach_ctr.z = sz / static_cast<float>(cnt);
        trach_r = std::clamp(0.5f * (xmx - xmn), 0.0080f, 0.0135f);
      }
      break;
    }

    // Collect BP3D Atlas tasks (Thymus L/R & Inferior Thyroid Arteries) for parallel evaluation!
    std::vector<const OrganAtlasStructure*> atlas_endo_tasks;
    if (atlas && atlas->is_loaded()) {
      for (const auto& s : atlas->structures()) {
        if (s.wave_id != static_cast<uint8_t>(OrganSystemWave::ReproductiveEndocrine)) continue;
        const auto role = static_cast<EndocrineReproductiveRole>(s.role_id);
        const bool is_thym = (role == EndocrineReproductiveRole::ThymusLeft ||
                              role == EndocrineReproductiveRole::ThymusRight);
        const bool is_ita = (role == EndocrineReproductiveRole::InferiorThyroidArteries);
        if (is_thym && !opt.include_thymus) continue;
        if (is_ita && !opt.include_thyroid_parathyroids) continue;
        if (!is_thym && !is_ita) continue;
        atlas_endo_tasks.push_back(&s);
      }
    }

    // Fixed-order parallel task slots:
    //   0: Left Thyroid Lobe
    //   1: Right Thyroid Lobe
    //   2: Thyroid Isthmus + Pyramidal Lobe
    //   3: 4 Posterior Parathyroid Glands
    //   4..4+M-1: Each BP3D MRI Atlas structure (Thymus L/R + ITA)
    const size_t n_proc_slots = opt.include_thyroid_parathyroids ? 4u : 0u;
    const size_t total_slots = n_proc_slots + atlas_endo_tasks.size();
    std::vector<MeshAccum> endo_slots(total_slots);
    std::vector<size_t> slot_pushes(total_slots, 0u);
    for (auto& sl : endo_slots) {
      sl.init("FMA9603", "Organ_EndocrineGlands", BoneMaterialKind::EndocrineThyroid, 75.0f);
    }

    const float vol_s = std::cbrt(std::clamp(res.physio.thyroid_volume_cm3 / 14.2f, 0.72f, 1.55f));
    const float lobe_h = 0.045f * vol_s;
    const float lobe_t = 0.0142f * vol_s;

    bs::parallel_for(0u, total_slots, [&](size_t ti) {
      MeshAccum& sl = endo_slots[ti];
      if (ti < n_proc_slots) {
        if (ti == 0u) {
          append_thyroid_lobe(sl, trach_ctr, trach_r, lobe_h, lobe_t, +1.0f, jCerv, jThor);
        } else if (ti == 1u) {
          append_thyroid_lobe(sl, trach_ctr, trach_r, lobe_h, lobe_t, -1.0f, jCerv, jThor);
        } else if (ti == 2u) {
          // Curved Anterior Thyroid Isthmus + Pyramidal Lobe (watertight domed Bishop sweeps!)
          constexpr int kIsthPts = 17;
          std::vector<V3> isth_p(kIsthPts);
          std::vector<float> isth_rx(kIsthPts), isth_ry(kIsthPts);
          for (int k = 0; k < kIsthPts; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(kIsthPts - 1);
            const float phi = (-0.98f + 1.96f * t);
            const float rr = trach_r + 0.0046f * vol_s;
            isth_p[static_cast<size_t>(k)] = {
                trach_ctr.x + std::sin(phi) * rr,
                trach_ctr.y - 0.0045f * vol_s,
                trach_ctr.z + std::cos(phi) * rr,
            };
            const float taper = 1.0f - 0.12f * std::cos(kPi * (2.0f * t - 1.0f));
            isth_rx[static_cast<size_t>(k)] = 0.0046f * vol_s * taper;
            isth_ry[static_cast<size_t>(k)] = 0.0082f * vol_s * taper;
          }
          append_watertight_tube_endo(sl, isth_p, isth_rx, isth_ry, 14,
                                      BoneMaterialKind::EndocrineThyroid, 236u, jCerv, jThor, 0.85f);

          std::vector<V3> pyr_p;
          std::vector<float> pyr_rx, pyr_ry;
          for (int k = 0; k < 10; ++k) {
            const float t = static_cast<float>(k) / 9.0f;
            const float phi = 0.24f * (1.0f - 0.25f * t);
            const float rr = trach_r + 0.0040f * vol_s * (1.0f - 0.25f * t);
            pyr_p.push_back({
                trach_ctr.x + std::sin(phi) * rr,
                trach_ctr.y + 0.001f * vol_s + 0.017f * vol_s * t,
                trach_ctr.z + std::cos(phi) * rr,
            });
            const float r_k = 0.0034f * vol_s * (1.0f - 0.68f * t);
            pyr_rx.push_back(r_k);
            pyr_ry.push_back(r_k * 0.72f);
          }
          append_watertight_tube_endo(sl, pyr_p, pyr_rx, pyr_ry, 10,
                                      BoneMaterialKind::EndocrineThyroid, 234u, jCerv, jThor, 0.88f);
        } else {
          // 4 Distinct Posterior Parathyroid Glands (single-pole watertight ovoids!)
          for (int s_i = 0; s_i < 2; ++s_i) {
            const float sgn = (s_i == 0) ? 1.0f : -1.0f;
            for (int p_i = 0; p_i < 2; ++p_i) {
              const float y_off = (p_i == 0) ? (0.0115f * vol_s) : (-0.0125f * vol_s);
              const float phi = sgn * (1.42f + (p_i == 0 ? 0.14f : -0.06f));
              const float rr = trach_r + 0.0085f * vol_s;
              const V3 p_ctr{
                  trach_ctr.x + std::sin(phi) * rr,
                  trach_ctr.y + y_off,
                  trach_ctr.z + std::cos(phi) * rr - 0.0022f * vol_s,
              };
              append_watertight_ellipsoid_endo(sl, p_ctr,
                                               V3{0.0024f * vol_s, 0.0f, 0.0f},
                                               V3{0.0f, 0.0033f * vol_s, 0.0f},
                                               V3{0.0f, 0.0f, 0.0017f * vol_s},
                                               BoneMaterialKind::AdrenalGland, jCerv, jThor, 0.85f);
            }
          }
        }
        return;
      }

      // BP3D MRI Atlas task (Thymus L/R or Inferior Thyroid Arteries)
      const auto& s = *atlas_endo_tasks[ti - n_proc_slots];
      const auto role = static_cast<EndocrineReproductiveRole>(s.role_id);
      const bool is_thym = (role == EndocrineReproductiveRole::ThymusLeft ||
                            role == EndocrineReproductiveRole::ThymusRight);
      const bool is_ita = (role == EndocrineReproductiveRole::InferiorThyroidArteries);

      std::vector<V3> pos;
      eval_atlas_positions(s, pos);
      std::vector<uint8_t> ao_loc = s.ao;

      if (is_ita && !pos.empty()) {
        float lx_sum = 0.0f, ly_max = -1e9f, rx_sum = 0.0f, ry_max = -1e9f;
        size_t lc = 0u, rc = 0u;
        for (const auto& p : pos) {
          if (p.x >= trach_ctr.x) { lx_sum += p.x; ly_max = std::max(ly_max, p.y); ++lc; }
          else { rx_sum += p.x; ry_max = std::max(ry_max, p.y); ++rc; }
        }
        const float l_dx = lc ? ((trach_ctr.x + trach_r + 0.0155f) - (lx_sum / static_cast<float>(lc))) : 0.0f;
        const float r_dx = rc ? ((trach_ctr.x - trach_r - 0.0155f) - (rx_sum / static_cast<float>(rc))) : 0.0f;
        const float l_dy = lc ? ((trach_ctr.y - 0.008f) - ly_max) : 0.0f;
        const float r_dy = rc ? ((trach_ctr.y - 0.008f) - ry_max) : 0.0f;
        for (auto& p : pos) {
          if (p.x >= trach_ctr.x) { p.x += l_dx; p.y += l_dy; }
          else { p.x += r_dx; p.y += r_dy; }
        }
      }

      if (is_thym && !pos.empty()) {
        // Age-accurate Steinmann/Baron thymic fatty involution (23y -> 90y; exact 0 on <= 23y!)
        apply_thymic_fatty_involution(pos, ao_loc, age_yr, res.physio.thymus_lymphoid_fraction, h_scale);

        // Smooth rigid posterior shift behind manubrium cortical wall (ZERO flat-plane clamping inversions!)
        if (has_st) {
          const float manub_post_z = st_mn.z + 0.35f * (st_mx.z - st_mn.z) - 0.0042f;
          float max_excess = 0.0f;
          for (const auto& p : pos) {
            if (p.y < st_mx.y + 0.010f && p.y > st_mn.y && std::fabs(p.x - st_c.x) < 0.036f) {
              max_excess = std::max(max_excess, p.z - manub_post_z);
            }
          }
          if (max_excess > 0.0f) {
            const float rigid_shift = std::min(max_excess, 0.016f);
            for (auto& p : pos) p.z -= rigid_shift;
          }
        }
      }

      if (opt.enforce_bone_clearance && !bone_hash.samples.empty()) {
        // Coherent lobe/vessel shift away from nearby bones (preserves atlas manifold without localized pinch!)
        V3 psum{};
        float pmax = 0.0f;
        size_t pcnt = 0u;
        for (const auto& p : pos) {
          BoneSpatialHash::Sample ns{};
          float d = 0.0f;
          if (bone_hash.nearest(p, 0.0045f, ns, d)) {
            const float push = 0.0045f - d;
            const V3 inward = norm3(V3{0.0f, p.y, tf.mediastinum_ctr.z} - ns.pos);
            psum = psum + inward * push;
            pmax = std::max(pmax, push);
            ++pcnt;
          }
        }
        if (pcnt > 0u && pmax > 1e-6f) {
          const V3 shift = norm3(psum) * pmax;
          for (auto& p : pos) p = p + shift;
          slot_pushes[ti] += pcnt;
        }
      }
      // Relax raw BP3D decimation pinch creases strictly on high-dihedral slivers (`inv == 0`)
      fair_atlas_sharp_creases(pos, s.indices);
      std::vector<float> wa(s.num_verts, 1.0f);
      for (uint32_t i = 0; i < s.num_verts; ++i) wa[i] = static_cast<float>(s.joint_w_a[i]) / 255.0f;
      append_submesh_endo_det(sl, pos, s.indices, s.mat_id, ao_loc, s.joint_id, s.joint_id_b, wa);
    });

    // Deterministic serial merge of all endocrine slots (0..total_slots-1) -> 1T == 8T bit-identical!
    for (size_t ti = 0u; ti < total_slots; ++ti) {
      merge_mesh_accum_endo(acc_endo, endo_slots[ti]);
      res.clearance_pushes += slot_pushes[ti];
    }
    if (opt.include_thyroid_parathyroids) {
      res.procedural_structures_built += 2u;
      res.total_structures_built += 2u;
    }
    if (!atlas_endo_tasks.empty()) {
      res.used_mri_atlas = true;
      res.atlas_structures_built += atlas_endo_tasks.size();
      res.total_structures_built += atlas_endo_tasks.size();
    }

    // Coherent parallel bone clearance guard on Organ_EndocrineGlands (zero pinched/inverted faces!)
    if (opt.enforce_bone_clearance && !bone_hash.samples.empty()) {
      res.clearance_pushes += push_clear_mesh_coherent_endo(
          acc_endo.mesh, bone_hash, 0.0034f,
          [](const V3& p, const BoneSpatialHash::Sample& ns, float d) -> V3 {
            return norm3(p - ns.pos) * (0.0034f - d + 0.0003f);
          });
    }

    if (!acc_endo.mesh.indices.empty()) {
      res.total_vertices_added += acc_endo.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_endo.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_endo.mesh));
      ++res.organ_mesh_parts_added;
    }
  }

  // ============================================================================================
  // 2. INTERNAL PELVIC REPRODUCTIVE SYSTEMS (`#if BS_EDITION_FULL` ONLY; ZERO EXTERNAL GENITALIA!)
  //    CENSORED edition strictly omits all reproductive geometry while preserving morph=1, rig=1!
  // ============================================================================================
#if BS_EDITION_FULL
  if (want_repro_opt) {
    const TruePelvisFrame pf = measure_true_pelvis_frame(skel, h_scale);
    const V3 true_pelv_ctr = pf.valid
        ? V3{pf.mid_x, pf.ischial_y + 0.018f * h_scale, pf.mid_z}
        : V3{0.0f, -0.035f * h_scale, -0.006f * h_scale};

    bool has_blad = false, has_rect = false;
    V3 blad_mn{1e9f, 1e9f, 1e9f}, blad_mx{-1e9f, -1e9f, -1e9f}, blad_c{};
    V3 rect_mn{1e9f, 1e9f, 1e9f}, rect_mx{-1e9f, -1e9f, -1e9f}, rect_c{};
    float blad_post_z = 1e9f;
    float rect_ant_z = -1e9f;
    const float band_ylo = pf.valid ? (pf.sym_bot_y - 0.012f * h_scale) : -1e9f;
    const float band_yhi = pf.valid ? (pf.sym_top_y + 0.048f * h_scale) : 1e9f;
    for (const auto& pt : skel.parts) {
      if (pt.name == "Organ_UretersBladder") {
        size_t cnt = 0u;
        const size_t nv = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          if (i < pt.vertex_material.size() &&
              pt.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall)) continue;
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          blad_mn.x = std::min(blad_mn.x, p.x); blad_mn.y = std::min(blad_mn.y, p.y); blad_mn.z = std::min(blad_mn.z, p.z);
          blad_mx.x = std::max(blad_mx.x, p.x); blad_mx.y = std::max(blad_mx.y, p.y); blad_mx.z = std::max(blad_mx.z, p.z);
          if (p.y >= band_ylo && p.y <= band_yhi && std::fabs(p.x - pf.mid_x) < 0.024f) {
            blad_post_z = std::min(blad_post_z, p.z);
          }
          blad_c = blad_c + p; ++cnt;
        }
        if (cnt > 12u) {
          blad_c = blad_c * (1.0f / static_cast<float>(cnt));
          if (blad_post_z > 1e8f) blad_post_z = blad_mn.z;
          has_blad = true;
        }
      } else if (pt.name == "Organ_LargeIntestine") {
        size_t cnt = 0u;
        const size_t nv = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          if (i < pt.vertex_material.size() &&
              pt.vertex_material[i] != static_cast<uint8_t>(BoneMaterialKind::GiRectumWall)) continue;
          const V3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          rect_mn.x = std::min(rect_mn.x, p.x); rect_mn.y = std::min(rect_mn.y, p.y); rect_mn.z = std::min(rect_mn.z, p.z);
          rect_mx.x = std::max(rect_mx.x, p.x); rect_mx.y = std::max(rect_mx.y, p.y); rect_mx.z = std::max(rect_mx.z, p.z);
          if (p.y >= band_ylo && p.y <= band_yhi && std::fabs(p.x - pf.mid_x) < 0.024f) {
            rect_ant_z = std::max(rect_ant_z, p.z);
          }
          rect_c = rect_c + p; ++cnt;
        }
        if (cnt > 12u) {
          rect_c = rect_c * (1.0f / static_cast<float>(cnt));
          if (rect_ant_z < -1e8f) rect_ant_z = rect_mx.z;
          has_rect = true;
        }
      }
    }

    // Coherent parallel 4-pass pelvic bone clearance (rigid small components + edge-diffused large shells!)
    auto push_clear_pelvic_bones = [&](MeshAccum& acc, bool allow_scrotal_outward) -> size_t {
      if (!opt.enforce_bone_clearance || bone_hash.samples.empty()) return 0u;
      return push_clear_mesh_coherent_endo(
          acc.mesh, bone_hash, 0.0052f,
          [&](const V3& p, const BoneSpatialHash::Sample& ns, float d) -> V3 {
            const bool anterior_or_scrotal =
                allow_scrotal_outward && pf.valid &&
                (p.z > pf.sym_post_z - 0.002f || p.y < pf.sym_bot_y - 0.010f);
            const V3 pref = anterior_or_scrotal ? norm3(p - ns.pos) : norm3(true_pelv_ctr - ns.pos);
            const V3 dir = (dot3(pref, ns.norm) > 0.15f) ? ns.norm : pref;
            return dir * (0.0052f - d + 0.0005f);
          });
    };

    const PelvicReproFrame rpf{
        pf.valid, pf.mid_x, pf.sym_top_y, pf.sym_bot_y,
        pf.sym_post_z, pf.sym_ant_z, pf.sac_hollow_z, pf.ischial_y, pf.mid_z,
    };

    const bool build_female_mesh = (!is_male || opt.preserve_morph_topology);
    const bool build_male_mesh = (is_male || opt.preserve_morph_topology);

    // Precompute female & male anchors deterministically before concurrent execution
    float cx_y = pf.valid ? pf.ischial_y : (true_pelv_ctr.y - 0.012f * h_scale);
    float cx_z = pf.valid ? (pf.mid_z - 0.002f * h_scale) : (true_pelv_ctr.z - 0.004f * h_scale);
    if (has_blad && has_rect) {
      const float z_corridor = 0.44f * blad_post_z + 0.56f * rect_ant_z;
      const float z_lo = pf.valid ? (pf.sac_hollow_z + 0.036f * h_scale) : (rect_c.z + 0.018f * h_scale);
      const float z_hi = pf.valid ? (pf.sym_post_z - 0.049f * h_scale) : (blad_c.z - 0.028f * h_scale);
      cx_z = std::clamp(z_corridor, z_lo, z_hi);
    } else if (has_blad && pf.valid) {
      cx_z = std::min(blad_post_z - 0.014f * h_scale, pf.sym_post_z - 0.049f * h_scale);
    } else if (pf.valid) {
      cx_z = std::clamp(cx_z, pf.sac_hollow_z + 0.036f * h_scale, pf.sym_post_z - 0.049f * h_scale);
    }
    const V3 cervix_base{pf.valid ? pf.mid_x : 0.0f, cx_y, cx_z};
    const float f_scale = !is_male ? (res.physio.reproductive_age_scale_3d * h_scale) : h_scale;
    const float ov_scale = !is_male
        ? (std::cbrt(std::clamp(res.physio.bilateral_ovary_volume_cm3 / 13.8f, 0.22f, 1.08f)) * h_scale)
        : h_scale;

    const float bph_s = is_male ? res.physio.reproductive_age_scale_3d : 1.0f;
    const float bph_back = std::max(0.0f, bph_s - 1.0f) * 0.016f * h_scale;
    float pr_y = pf.valid ? (pf.sym_bot_y + 0.002f * h_scale) : (true_pelv_ctr.y - 0.032f * h_scale);
    float pr_z = pf.valid ? (pf.sym_post_z - 0.0265f * h_scale - bph_back) : (true_pelv_ctr.z + 0.016f * h_scale);
    if (has_blad) {
      pr_y = std::min(pr_y, blad_mn.y - 0.011f * h_scale);
      pr_z = std::clamp(blad_c.z - 0.002f * h_scale - bph_back * 0.5f, pr_z - 0.005f, pr_z + 0.003f);
    }
    if (has_rect) pr_z = std::max(pr_z, rect_ant_z + 0.020f * h_scale);
    if (pf.valid) pr_z = std::min(pr_z, pf.sym_post_z - 0.0255f * h_scale - bph_back);
    const V3 prost_target{pf.valid ? pf.mid_x : 0.0f, pr_y, pr_z};

    if (build_male_mesh && atlas && atlas->is_loaded()) {
      for (const auto& s : atlas->structures()) {
        if (s.wave_id == static_cast<uint8_t>(OrganSystemWave::ReproductiveEndocrine) &&
            (static_cast<EndocrineReproductiveRole>(s.role_id) == EndocrineReproductiveRole::MaleProstate ||
             static_cast<EndocrineReproductiveRole>(s.role_id) == EndocrineReproductiveRole::MaleSeminalVesicles)) {
          res.used_mri_atlas = true;
          if (is_male) ++res.atlas_structures_built;
        }
      }
    }

    MeshAccum acc_f, acc_m;
    size_t pushes_f = 0u, pushes_m = 0u;
    auto run_female = [&]() {
      acc_f.init("FMA17558", "Organ_ReproductiveFemale", BoneMaterialKind::ReproductiveUterusProstate, 40.0f);
      const float c_arr[3] = {cervix_base.x, cervix_base.y, cervix_base.z};
      build_female_reproductive_submm(acc_f.mesh, c_arr, rpf, f_scale, ov_scale,
                                      opt.menstrual_cycle_day, age_u,
                                      sagittal_cut && !opt.preserve_morph_topology, jPelv);
      if (is_male && opt.preserve_morph_topology) {
        const V3 utricle = has_blad ? V3{pf.mid_x, blad_mn.y - 0.012f, blad_c.z - 0.004f}
                                    : (true_pelv_ctr + V3{0.0f, -0.025f, 0.010f});
        collapse_mesh_to_homologue(acc_f, utricle);
      } else {
        pushes_f = push_clear_pelvic_bones(acc_f, false);
      }
    };
    auto run_male = [&]() {
      acc_m.init("FMA9600", "Organ_ReproductiveMale", BoneMaterialKind::ReproductiveUterusProstate, 40.0f);
      const float p_arr[3] = {prost_target.x, prost_target.y, prost_target.z};
      build_male_reproductive_submm(acc_m.mesh, p_arr, rpf, bph_s, h_scale, age_u,
                                    sagittal_cut && !opt.preserve_morph_topology, jPelv);
      if (!is_male && opt.preserve_morph_topology) {
        const V3 skene = has_blad ? V3{pf.mid_x, blad_mn.y - 0.008f, blad_c.z}
                                  : (true_pelv_ctr + V3{0.0f, -0.022f, 0.014f});
        collapse_mesh_to_homologue(acc_m, skene);
      } else {
        pushes_m = push_clear_pelvic_bones(acc_m, true);
      }
    };

    // When both female and male meshes are built (`preserve_morph_topology=true`), run them concurrently;
    // when only one sex is built, invoke directly so inner `bs::parallel_for` uses all threads!
    if (build_female_mesh && build_male_mesh) {
      bs::parallel_for(0u, 2u, [&](size_t ti) {
        if (ti == 0u) run_female();
        else run_male();
      });
    } else if (build_female_mesh) {
      run_female();
    } else if (build_male_mesh) {
      run_male();
    }

    if (build_female_mesh) {
      res.clearance_pushes += pushes_f;
      if (!(is_male && opt.preserve_morph_topology)) {
        res.procedural_structures_built += 6u;
        res.total_structures_built += 6u;
      }
      res.total_vertices_added += acc_f.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_f.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_f.mesh));
      ++res.organ_mesh_parts_added;
    }
    if (build_male_mesh) {
      res.clearance_pushes += pushes_m;
      if (!(!is_male && opt.preserve_morph_topology) && is_male) {
        res.procedural_structures_built += 5u;
        res.total_structures_built += 5u;
      }
      res.total_vertices_added += acc_m.mesh.positions.size() / 3u;
      res.total_triangles_added += acc_m.mesh.indices.size() / 3u;
      skel.parts.push_back(std::move(acc_m.mesh));
      ++res.organ_mesh_parts_added;
    }
  }
#endif

  return res;
}

OrganThoracicClearanceReport audit_endocrine_reproductive_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm,
    bool emit_stderr_warnings) {
  OrganThoracicClearanceReport rep{};
  BoneSpatialHash bh;
  build_bone_hash_parallel(bh, skel, true);
  if (bh.samples.empty()) return rep;
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);

  std::vector<const ProceduralBoneMesh*> organ_parts;
  for (const auto& pt : skel.parts) {
    if (is_endocrine_repro_organ_part(pt.name) && !pt.positions.empty()) organ_parts.push_back(&pt);
  }
  for (const auto* pt : organ_parts) {
    const size_t nv = pt->positions.size() / 3u;
    constexpr size_t kChunk = 256u;
    const size_t n_chunks = (nv + kChunk - 1u) / kChunk;
    struct ChunkRep {
      size_t pen_cnt = 0u;
      float max_mm = 0.0f;
      uint16_t worst_bone = UINT16_MAX;
    };
    std::vector<ChunkRep> creps(n_chunks);
    bs::parallel_for(0u, n_chunks, [&](size_t ci) {
      const size_t i0 = ci * kChunk;
      const size_t i1 = std::min(nv, i0 + kChunk);
      ChunkRep cr{};
      for (size_t i = i0; i < i1; ++i) {
        const V3 p{pt->positions[i * 3u], pt->positions[i * 3u + 1u], pt->positions[i * 3u + 2u]};
        BoneSpatialHash::Sample ns{};
        float d = 0.0f;
        if (bh.nearest(p, 0.004f, ns, d)) {
          const float pen_m = -dot3(p - ns.pos, ns.norm);
          if (pen_m > tol_m && d < 0.0022f) {
            ++cr.pen_cnt;
            const float pen_mm = pen_m * 1000.0f;
            if (pen_mm > cr.max_mm) {
              cr.max_mm = pen_mm;
              cr.worst_bone = ns.part_idx;
            }
          }
        }
      }
      creps[ci] = cr;
    });
    rep.total_organ_verts += nv;
    for (const auto& cr : creps) {
      rep.penetrating_verts += cr.pen_cnt;
      if (cr.max_mm > rep.max_penetration_mm) {
        rep.max_penetration_mm = cr.max_mm;
        rep.worst_organ_part = pt->name;
        if (cr.worst_bone < skel.parts.size()) rep.worst_bone_name = skel.parts[cr.worst_bone].name;
      }
    }
  }
  if (emit_stderr_warnings && rep.penetrating_verts > 0u) {
    std::fprintf(stderr, "[organ_audit] Wave 7 bone clearance warning: %zu/%zu verts (max=%.2f mm, %s vs %s)\n",
                 rep.penetrating_verts, rep.total_organ_verts, rep.max_penetration_mm,
                 rep.worst_organ_part.c_str(), rep.worst_bone_name.c_str());
  }
  return rep;
}

EndocrineReproductiveAnatomyReport audit_endocrine_reproductive_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome) {
  EndocrineReproductiveAnatomyReport rep{};
  const ProceduralBoneMesh *endo = nullptr, *rf = nullptr, *rm = nullptr;
  const ProceduralBoneMesh *trach = nullptr, *ub = nullptr, *li = nullptr;
  for (const auto& pt : skel.parts) {
    if (pt.name == "Organ_EndocrineGlands") endo = &pt;
    else if (pt.name == "Organ_ReproductiveFemale") rf = &pt;
    else if (pt.name == "Organ_ReproductiveMale") rm = &pt;
    else if (pt.name == "Organ_TracheaLarynx") trach = &pt;
    else if (pt.name == "Organ_UretersBladder") ub = &pt;
    else if (pt.name == "Organ_LargeIntestine") li = &pt;
  }

  const float h_sc = static_cast<float>(std::clamp(genome.height_m / (genome.sex == BiologicalSex::Male ? 1.78 : 1.74), 0.80, 1.24));
  const TruePelvisFrame pf = measure_true_pelvis_frame(skel, h_sc);

  auto mat_vol_cm3_y = [](const ProceduralBoneMesh* m, uint8_t mat_a, uint8_t mat_b, float y_lo, float y_hi) -> float {
    if (!m || m->positions.empty() || m->indices.empty()) return 0.0f;
    auto ok_mat = [&](size_t idx) -> bool {
      if (mat_a == 0u && mat_b == 0u) return true;
      if (idx >= m->vertex_material.size()) return true;
      const uint8_t vm = m->vertex_material[idx];
      return (mat_a != 0u && vm == mat_a) || (mat_b != 0u && vm == mat_b);
    };
    const size_t nv = m->positions.size() / 3u;
    V3 c{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (!ok_mat(i)) continue;
      const float py = m->positions[i * 3u + 1u];
      if (py < y_lo || py > y_hi) continue;
      c.x += m->positions[i * 3u]; c.y += py; c.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt < 4u) return 0.0f;
    c = c * (1.0f / static_cast<float>(cnt));
    double v6 = 0.0;
    for (size_t i = 0; i + 2u < m->indices.size(); i += 3u) {
      const uint32_t ia = m->indices[i], ib = m->indices[i + 1u], ic = m->indices[i + 2u];
      if (!ok_mat(ia)) continue;
      const float py = m->positions[ia * 3u + 1u];
      if (py < y_lo || py > y_hi) continue;
      const V3 a = V3{m->positions[ia * 3u], m->positions[ia * 3u + 1u], m->positions[ia * 3u + 2u]} - c;
      const V3 b = V3{m->positions[ib * 3u], m->positions[ib * 3u + 1u], m->positions[ib * 3u + 2u]} - c;
      const V3 d = V3{m->positions[ic * 3u], m->positions[ic * 3u + 1u], m->positions[ic * 3u + 2u]} - c;
      v6 += static_cast<double>(dot3(a, cross3(b, d)));
    }
    return static_cast<float>(std::fabs(v6 / 6.0) * 1.0e6);
  };
  auto mat_centroid_y = [](const ProceduralBoneMesh* m, uint8_t filter_mat, float y_lo, V3& out) -> bool {
    if (!m || m->positions.empty()) return false;
    const size_t nv = m->positions.size() / 3u;
    V3 s{}; size_t cnt = 0u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const float py = m->positions[i * 3u + 1u];
      if (py < y_lo) continue;
      s.x += m->positions[i * 3u]; s.y += py; s.z += m->positions[i * 3u + 2u];
      ++cnt;
    }
    if (cnt == 0u) return false;
    out = s * (1.0f / static_cast<float>(cnt));
    return true;
  };
  auto mat_bounds_y = [](const ProceduralBoneMesh* m, uint8_t filter_mat, float y_lo, V3& mn, V3& mx) -> bool {
    if (!m || m->positions.empty()) return false;
    mn = {1e9f, 1e9f, 1e9f}; mx = {-1e9f, -1e9f, -1e9f};
    size_t cnt = 0u;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      if (filter_mat != 0u && i < m->vertex_material.size() && m->vertex_material[i] != filter_mat) continue;
      const float py = m->positions[i * 3u + 1u];
      if (py < y_lo) continue;
      const V3 p{m->positions[i * 3u], py, m->positions[i * 3u + 2u]};
      mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
      mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
      ++cnt;
    }
    return cnt > 0u;
  };

  const uint8_t m_thyr = static_cast<uint8_t>(BoneMaterialKind::EndocrineThyroid);
  const uint8_t m_thym = static_cast<uint8_t>(BoneMaterialKind::EndocrineThymus);
  const uint8_t m_utpr = static_cast<uint8_t>(BoneMaterialKind::ReproductiveUterusProstate);
  const uint8_t m_gon  = static_cast<uint8_t>(BoneMaterialKind::ReproductiveGonad);
  const uint8_t m_foll = static_cast<uint8_t>(BoneMaterialKind::ReproductiveFollicleFluid);

  const float ut_y_cut = pf.valid ? pf.sym_bot_y : -1e9f;
  const float sv_y_cut = pf.valid ? (pf.sym_bot_y - 0.012f * h_sc) : -1e9f;
  rep.thyroid_volume_cm3 = mat_vol_cm3_y(endo, m_thyr, 0u, -1e9f, 1e9f);
  rep.thymus_volume_cm3  = mat_vol_cm3_y(endo, m_thym, 0u, -1e9f, 1e9f);
  rep.uterus_volume_cm3  = mat_vol_cm3_y(rf, m_utpr, 0u, ut_y_cut, 1e9f);
  rep.ovaries_volume_cm3 = mat_vol_cm3_y(rf, m_gon, m_foll, -1e9f, 1e9f);
  rep.prostate_volume_cm3 = mat_vol_cm3_y(rm, m_utpr, 0u, -1e9f, 1e9f);
  rep.seminal_vesicles_volume_cm3 = mat_vol_cm3_y(rm, m_gon, 0u, sv_y_cut, 1e9f);
  rep.testes_volume_cm3 = pf.valid ? mat_vol_cm3_y(rm, m_gon, 0u, -1e9f, sv_y_cut) : 0.0f;

  V3 thyr_c{};
  if (mat_centroid_y(endo, m_thyr, -1e9f, thyr_c)) {
    rep.thyroid_midline_err_mm = std::fabs(thyr_c.x) * 1000.0f;
  }
  if (endo && trach) {
    float best = 1e9f;
    const size_t ne = endo->positions.size() / 3u;
    const size_t nt = trach->positions.size() / 3u;
    const size_t se = std::max<size_t>(1u, ne / 400u);
    const size_t st = std::max<size_t>(1u, nt / 400u);
    for (size_t i = 0; i < ne; i += se) {
      if (i < endo->vertex_material.size() && endo->vertex_material[i] != m_thyr) continue;
      const V3 a{endo->positions[i * 3u], endo->positions[i * 3u + 1u], endo->positions[i * 3u + 2u]};
      for (size_t j = 0; j < nt; j += st) {
        const V3 b{trach->positions[j * 3u], trach->positions[j * 3u + 1u], trach->positions[j * 3u + 2u]};
        best = std::min(best, len3(a - b));
      }
    }
    if (best < 1e8f) rep.thyroid_to_trachea_gap_mm = best * 1000.0f;
  }

  V3 blad_c{}, rect_c{}, ut_c{}, pr_c{};
  const bool hb = mat_centroid_y(ub, static_cast<uint8_t>(BoneMaterialKind::UrinaryBladderWall), -1e9f, blad_c);
  const bool hr = mat_centroid_y(li, static_cast<uint8_t>(BoneMaterialKind::GiRectumWall), -1e9f, rect_c);

  V3 ut_mn{}, ut_mx{}, pr_mn{}, pr_mx{};
  const bool hut = mat_centroid_y(rf, m_utpr, ut_y_cut, ut_c) && mat_bounds_y(rf, m_utpr, ut_y_cut, ut_mn, ut_mx);
  const bool hpr = mat_centroid_y(rm, m_utpr, -1e9f, pr_c) && mat_bounds_y(rm, m_utpr, -1e9f, pr_mn, pr_mx);
  if (hut && pf.valid) {
    rep.uterus_retropubic_clearance_mm = (pf.sym_post_z - ut_mx.z) * 1000.0f;
    rep.uterus_fundus_above_symphysis_mm = (ut_mx.y - pf.sym_top_y) * 1000.0f;
  }
  if (hut && hb) rep.uterus_posterior_to_bladder_mm = (blad_c.z - ut_c.z) * 1000.0f;
  if (hut && hr) rep.uterus_anterior_to_rectum_mm = (ut_c.z - rect_c.z) * 1000.0f;
  if (hut && hb && hr) {
    rep.uterus_between_bladder_rectum_ok =
        (ut_c.z < blad_c.z - 0.008f && ut_c.z > rect_c.z + 0.015f) ? 1.0f : 0.0f;
  } else if (hut && pf.valid) {
    rep.uterus_between_bladder_rectum_ok =
        (rep.uterus_retropubic_clearance_mm > 2.0f && rep.uterus_fundus_above_symphysis_mm > 40.0f) ? 1.0f : 0.0f;
  }
  if (hpr && pf.valid) {
    rep.prostate_retropubic_clearance_mm = (pf.sym_post_z - pr_mx.z) * 1000.0f;
  }
  if (hpr && hb) {
    rep.prostate_inferior_to_bladder_ok = (pr_c.y < blad_c.y - 0.006f) ? 1.0f : 0.0f;
  } else if (hpr && pf.valid) {
    rep.prostate_inferior_to_bladder_ok = (pr_c.y < pf.sym_top_y) ? 1.0f : 0.0f;
  }

  rep.valid = (rep.thyroid_volume_cm3 > 6.0f && rep.thymus_volume_cm3 > 5.0f);
  return rep;
}

}  // namespace bs::anatomy
