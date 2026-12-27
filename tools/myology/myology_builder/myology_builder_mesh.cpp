// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Garland-Heckbert QEM mesh simplification plus PCA axis, vertex normal, and
 * signed-volume analytics (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

void simplify_qem(TriMesh& mesh, size_t target_tris) {
  if (mesh.tris.size() <= target_tris || mesh.verts.size() < 6u) return;

  // Deduplicate exact coinciding vertices first (many BP3D OBJs have duplicate seam vertices)
  {
    struct KeyHash {
      size_t operator()(const std::array<int64_t, 3>& k) const noexcept {
        return static_cast<size_t>(k[0] * 73856093LL ^ k[1] * 19349663LL ^ k[2] * 83492791LL);
      }
    };
    std::unordered_map<std::array<int64_t, 3>, uint32_t, KeyHash> vmap;
    vmap.reserve(mesh.verts.size());
    std::vector<D3> nverts;
    std::vector<uint32_t> remap(mesh.verts.size());
    for (size_t i = 0; i < mesh.verts.size(); ++i) {
      const auto& p = mesh.verts[i];
      const std::array<int64_t, 3> key{
          static_cast<int64_t>(std::llround(p.x * 1e5)),
          static_cast<int64_t>(std::llround(p.y * 1e5)),
          static_cast<int64_t>(std::llround(p.z * 1e5)),
      };
      auto it = vmap.find(key);
      if (it == vmap.end()) {
        const uint32_t id = static_cast<uint32_t>(nverts.size());
        vmap.emplace(key, id);
        nverts.push_back(p);
        remap[i] = id;
      } else {
        remap[i] = it->second;
      }
    }
    std::vector<std::array<uint32_t, 3>> ntris;
    ntris.reserve(mesh.tris.size());
    for (const auto& t : mesh.tris) {
      const uint32_t a = remap[t[0]], b = remap[t[1]], c = remap[t[2]];
      if (a != b && b != c && a != c) ntris.push_back({a, b, c});
    }
    mesh.verts = std::move(nverts);
    mesh.tris = std::move(ntris);
  }
  if (mesh.tris.size() <= target_tris) return;

  const size_t nv = mesh.verts.size();
  const size_t nt = mesh.tris.size();
  std::vector<Quadric> Q(nv);
  std::vector<uint8_t> t_alive(nt, 1u);
  std::vector<uint8_t> v_alive(nv, 1u);
  std::vector<uint32_t> v_ver(nv, 0u);
  std::vector<std::vector<uint32_t>> v_tris(nv);
  std::unordered_map<uint64_t, int> edge_cnt;
  edge_cnt.reserve(nt * 2u);

  auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
  };

  for (uint32_t ti = 0; ti < nt; ++ti) {
    const auto& t = mesh.tris[ti];
    const D3& p0 = mesh.verts[t[0]];
    const D3& p1 = mesh.verts[t[1]];
    const D3& p2 = mesh.verts[t[2]];
    const D3 cr = cross3(p1 - p0, p2 - p0);
    const double area = 0.5 * len3(cr);
    if (area < 1e-12) { t_alive[ti] = 0u; continue; }
    const D3 n = cr * (0.5 / area);
    const double d = -dot3(n, p0);
    for (int k = 0; k < 3; ++k) {
      Q[t[k]].add_plane(n.x, n.y, n.z, d, area);
      v_tris[t[k]].push_back(ti);
      edge_cnt[edge_key(t[k], t[(k + 1) % 3])]++;
    }
  }

  // Add boundary-preservation planes so open edges don't shrink away
  for (uint32_t ti = 0; ti < nt; ++ti) {
    if (!t_alive[ti]) continue;
    const auto& t = mesh.tris[ti];
    const D3& p0 = mesh.verts[t[0]];
    const D3& p1 = mesh.verts[t[1]];
    const D3& p2 = mesh.verts[t[2]];
    const D3 fn = norm3(cross3(p1 - p0, p2 - p0));
    for (int k = 0; k < 3; ++k) {
      const uint32_t a = t[k], b = t[(k + 1) % 3];
      if (edge_cnt[edge_key(a, b)] == 1) {
        const D3 e = mesh.verts[b] - mesh.verts[a];
        const double el = len3(e);
        if (el > 1e-9) {
          const D3 bn = norm3(cross3(e, fn));
          const double bd = -dot3(bn, mesh.verts[a]);
          Q[a].add_plane(bn.x, bn.y, bn.z, bd, el * el * 4.0);
          Q[b].add_plane(bn.x, bn.y, bn.z, bd, el * el * 4.0);
        }
      }
    }
  }

  struct EdgeCand {
    double cost;
    uint32_t u, v;
    uint32_t ver_u, ver_v;
    D3 pos;
    bool operator>(const EdgeCand& o) const noexcept { return cost > o.cost; }
  };

  auto eval_edge = [&](uint32_t u, uint32_t v) -> EdgeCand {
    const Quadric qsum = Q[u] + Q[v];
    const D3& pu = mesh.verts[u];
    const D3& pv = mesh.verts[v];
    const D3 pm = (pu + pv) * 0.5;
    D3 best = pm;
    double best_c = qsum.eval(pm);
    const double cu = qsum.eval(pu);
    if (cu < best_c) { best_c = cu; best = pu; }
    const double cv = qsum.eval(pv);
    if (cv < best_c) { best_c = cv; best = pv; }
    D3 opt{};
    const double elen = len3(pv - pu);
    if (qsum.solve_optimal(opt) && len3(opt - pm) <= elen * 0.50) {
      const double co = qsum.eval(opt);
      if (co < best_c) { best_c = co; best = opt; }
    }
    return {std::max(0.0, best_c) + 1e-8 * elen * elen, u, v, v_ver[u], v_ver[v], best};
  };

  std::priority_queue<EdgeCand, std::vector<EdgeCand>, std::greater<EdgeCand>> pq;
  for (const auto& [ek, cnt] : edge_cnt) {
    const uint32_t u = static_cast<uint32_t>(ek >> 32u);
    const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFu);
    pq.push(eval_edge(u, v));
  }

  size_t live_tris = 0u;
  for (uint8_t a : t_alive) live_tris += a;

  while (live_tris > target_tris && !pq.empty()) {
    const EdgeCand ec = pq.top();
    pq.pop();
    const uint32_t u = ec.u, v = ec.v;
    if (!v_alive[u] || !v_alive[v] || v_ver[u] != ec.ver_u || v_ver[v] != ec.ver_v) continue;

    // Guard against non-manifold link-condition pinch (fast flat scan  - zero heap allocations!)
    {
      uint32_t nu[128];
      size_t n_nu = 0u;
      for (uint32_t ti : v_tris[u]) {
        if (!t_alive[ti]) continue;
        for (uint32_t w : mesh.tris[ti]) {
          if (w == u || w == v) continue;
          bool dup = false;
          for (size_t k = 0; k < n_nu; ++k) if (nu[k] == w) { dup = true; break; }
          if (!dup && n_nu < 128u) nu[n_nu++] = w;
        }
      }
      uint32_t seen_v[128];
      size_t n_sv = 0u;
      int shared_nbrs = 0;
      for (uint32_t ti : v_tris[v]) {
        if (!t_alive[ti]) continue;
        for (uint32_t w : mesh.tris[ti]) {
          if (w == u || w == v) continue;
          bool dup = false;
          for (size_t k = 0; k < n_sv; ++k) if (seen_v[k] == w) { dup = true; break; }
          if (dup) continue;
          if (n_sv < 128u) seen_v[n_sv++] = w;
          for (size_t k = 0; k < n_nu; ++k) if (nu[k] == w) { ++shared_nbrs; break; }
        }
      }
      if (shared_nbrs > 2) continue;
    }

    bool flip = false;
    auto check_flip = [&](uint32_t moving, uint32_t other) {
      for (uint32_t ti : v_tris[moving]) {
        if (!t_alive[ti]) continue;
        const auto& t = mesh.tris[ti];
        if (t[0] == other || t[1] == other || t[2] == other) continue;
        const D3 p0 = mesh.verts[t[0]], p1 = mesh.verts[t[1]], p2 = mesh.verts[t[2]];
        const double max_old = std::max({len3(p1 - p0), len3(p2 - p1), len3(p0 - p2)});
        const D3 n_old = cross3(p1 - p0, p2 - p0);
        const D3 q0 = (t[0] == moving) ? ec.pos : p0;
        const D3 q1 = (t[1] == moving) ? ec.pos : p1;
        const D3 q2 = (t[2] == moving) ? ec.pos : p2;
        const double max_new = std::max({len3(q1 - q0), len3(q2 - q1), len3(q0 - q2)});
        if (max_new > std::max(0.018, max_old * 1.85)) {
          flip = true;
          return;
        }
        const D3 n_new = cross3(q1 - q0, q2 - q0);
        const double l1 = len3(n_old), l2 = len3(n_new);
        if (l2 < 1e-13 || (l1 > 1e-13 && dot3(n_old, n_new) < 0.25 * l1 * l2)) {
          flip = true;
          return;
        }
      }
    };
    check_flip(u, v);
    if (!flip) check_flip(v, u);
    if (flip) continue;

    // Collapse v -> u at ec.pos
    mesh.verts[u] = ec.pos;
    Q[u] = Q[u] + Q[v];
    v_alive[v] = 0u;
    v_ver[u]++;

    // Reassign triangles referencing v -> u and kill degenerate tris
    for (uint32_t ti : v_tris[v]) {
      if (!t_alive[ti]) continue;
      auto& t = mesh.tris[ti];
      if (t[0] == u || t[1] == u || t[2] == u) {
        t_alive[ti] = 0u;
        --live_tris;
      } else {
        for (int k = 0; k < 3; ++k) if (t[k] == v) t[k] = u;
        v_tris[u].push_back(ti);
      }
    }
    v_tris[v].clear();
    // Prune dead triangles from u's adjacency list & collect unique neighbors
    std::vector<uint32_t> alive_u;
    alive_u.reserve(v_tris[u].size());
    std::unordered_set<uint32_t> nbrs;
    for (uint32_t ti : v_tris[u]) {
      if (!t_alive[ti]) continue;
      alive_u.push_back(ti);
      for (uint32_t w : mesh.tris[ti]) {
        if (w != u && v_alive[w]) nbrs.insert(w);
      }
    }
    v_tris[u] = std::move(alive_u);
    for (uint32_t w : nbrs) pq.push(eval_edge(u, w));
  }

  // Compact surviving vertices and triangles
  std::vector<int32_t> new_id(nv, -1);
  std::vector<D3> out_v;
  out_v.reserve(nv);
  std::vector<std::array<uint32_t, 3>> out_t;
  out_t.reserve(live_tris);
  for (uint32_t ti = 0; ti < nt; ++ti) {
    if (!t_alive[ti]) continue;
    auto t = mesh.tris[ti];
    if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) continue;
    for (int k = 0; k < 3; ++k) {
      if (new_id[t[k]] < 0) {
        new_id[t[k]] = static_cast<int32_t>(out_v.size());
        out_v.push_back(mesh.verts[t[k]]);
      }
      t[k] = static_cast<uint32_t>(new_id[t[k]]);
    }
    out_t.push_back(t);
  }
  mesh.verts = std::move(out_v);
  mesh.tris = std::move(out_t);
}

// Principal component axis (power iteration on covariance matrix)
D3 compute_pca_axis(const std::vector<D3>& pts, D3& out_ctr) {
  out_ctr = {};
  if (pts.empty()) return {0, 1, 0};
  for (const auto& p : pts) out_ctr = out_ctr + p;
  out_ctr = out_ctr * (1.0 / static_cast<double>(pts.size()));
  double c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
  for (const auto& p : pts) {
    const D3 d = p - out_ctr;
    c00 += d.x * d.x; c01 += d.x * d.y; c02 += d.x * d.z;
    c11 += d.y * d.y; c12 += d.y * d.z; c22 += d.z * d.z;
  }
  D3 v = norm3({0.37, 0.89, 0.26});
  for (int it = 0; it < 24; ++it) {
    const D3 nv{c00 * v.x + c01 * v.y + c02 * v.z,
                c01 * v.x + c11 * v.y + c12 * v.z,
                c02 * v.x + c12 * v.y + c22 * v.z};
    if (len3(nv) < 1e-12) break;
    v = norm3(nv);
  }
  return v;
}

std::vector<D3> compute_vertex_normals(const std::vector<D3>& verts, const std::vector<std::array<uint32_t, 3>>& tris) {
  std::vector<D3> nrm(verts.size(), {0, 0, 0});
  for (const auto& t : tris) {
    const D3 cr = cross3(verts[t[1]] - verts[t[0]], verts[t[2]] - verts[t[0]]);
    nrm[t[0]] = nrm[t[0]] + cr;
    nrm[t[1]] = nrm[t[1]] + cr;
    nrm[t[2]] = nrm[t[2]] + cr;
  }
  for (auto& n : nrm) n = norm3(n);
  return nrm;
}

double signed_volume_m3(const std::vector<D3>& verts, const std::vector<std::array<uint32_t, 3>>& tris) {
  if (verts.empty()) return 0.0;
  D3 c{};
  for (const auto& v : verts) c = c + v;
  c = c * (1.0 / static_cast<double>(verts.size()));
  double vol6 = 0.0;
  for (const auto& t : tris) {
    vol6 += dot3(verts[t[0]] - c, cross3(verts[t[1]] - c, verts[t[2]] - c));
  }
  return vol6 / 6.0;
}

}  // namespace bs::myology_builder_detail
