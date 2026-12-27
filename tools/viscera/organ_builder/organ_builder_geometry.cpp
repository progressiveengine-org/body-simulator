// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Geometry, mesh I/O, clipping, Garland-Heckbert QEM simplification, Taubin smoothing,
 * subdivision, and 3D Thin-Plate Spline (TPS) registration helpers for bs_organ_builder.
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

std::string to_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return out;
}

/// Loads a Wavefront OBJ file in BodyParts3D mm coordinates -> Body Simulator meters (+X Left, +Y Up, +Z Ant).
bool load_bp3d_obj(const std::filesystem::path& path, TriMesh& out) {
  out.verts.clear();
  out.tris.clear();
  std::ifstream in(path);
  if (!in.is_open()) return false;
  std::string line;
  while (std::getline(in, line)) {
    if (line.size() < 3) continue;
    if (line[0] == 'v' && line[1] == ' ') {
      double bx = 0.0, by = 0.0, bz = 0.0;
      if (std::sscanf(line.c_str() + 2, "%lf %lf %lf", &bx, &by, &bz) == 3) {
        out.verts.push_back({bx * 0.001, bz * 0.001, -by * 0.001});
      }
    } else if (line[0] == 'f' && line[1] == ' ') {
      std::vector<uint32_t> face;
      const char* p = line.c_str() + 2;
      while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
        if (!*p) break;
        char* endp = nullptr;
        const long idx = std::strtol(p, &endp, 10);
        if (endp == p) break;
        if (idx > 0) face.push_back(static_cast<uint32_t>(idx - 1));
        else if (idx < 0) face.push_back(static_cast<uint32_t>(static_cast<long>(out.verts.size()) + idx));
        p = endp;
        while (*p && *p != ' ' && *p != '\t' && *p != '\r') ++p;
      }
      for (size_t k = 1u; k + 1u < face.size(); ++k) {
        if (face[0] != face[k] && face[k] != face[k + 1u] && face[0] != face[k + 1u]) {
          out.tris.push_back({face[0], face[k], face[k + 1u]});
        }
      }
    }
  }
  const uint32_t nv = static_cast<uint32_t>(out.verts.size());
  out.tris.erase(std::remove_if(out.tris.begin(), out.tris.end(),
                                [nv](const auto& t) { return t[0] >= nv || t[1] >= nv || t[2] >= nv; }),
                 out.tris.end());
  return !out.verts.empty() && !out.tris.empty();
}

void append_mesh(TriMesh& dst, const TriMesh& src) {
  const uint32_t base = static_cast<uint32_t>(dst.verts.size());
  dst.verts.insert(dst.verts.end(), src.verts.begin(), src.verts.end());
  dst.tris.reserve(dst.tris.size() + src.tris.size());
  for (const auto& t : src.tris) {
    dst.tris.push_back({t[0] + base, t[1] + base, t[2] + base});
  }
}

/// Removes flat internal end-cap triangles sitting strictly on horizontal BP3D cut plane `y_plane`.
void strip_flat_cap_at_y(TriMesh& m, double y_plane, double tol) {
  m.tris.erase(std::remove_if(m.tris.begin(), m.tris.end(),
                              [&](const std::array<uint32_t, 3>& t) {
                                return std::fabs(m.verts[t[0]].y - y_plane) < tol &&
                                       std::fabs(m.verts[t[1]].y - y_plane) < tol &&
                                       std::fabs(m.verts[t[2]].y - y_plane) < tol;
                              }),
               m.tris.end());
}

/// Exact analytical horizontal plane clip keeping `v.y >= y_min` (clean thoracic diaphragmatic cut!).
void clip_mesh_above_y(TriMesh& m, double y_min, bool add_bottom_cap) {
  std::vector<D3> out_v = m.verts;
  std::vector<std::array<uint32_t, 3>> out_t;
  out_t.reserve(m.tris.size());
  std::vector<std::pair<uint32_t, uint32_t>> cut_edges;
  auto interp = [&](uint32_t u, uint32_t v, double alpha) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(out_v.size());
    out_v.push_back(out_v[u] + (out_v[v] - out_v[u]) * alpha);
    out_v.back().y = y_min;
    return id;
  };
  for (const auto& t : m.tris) {
    const double sd[3] = {out_v[t[0]].y - y_min, out_v[t[1]].y - y_min, out_v[t[2]].y - y_min};
    uint32_t poly[4];
    int pn = 0;
    uint32_t cut_v[2];
    int cn = 0;
    for (int e = 0; e < 3; ++e) {
      const int ne = (e + 1) % 3;
      const bool in0 = (sd[e] >= 0.0), in1 = (sd[ne] >= 0.0);
      if (in0) poly[pn++] = t[e];
      if (in0 != in1) {
        const double a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0, 1.0);
        const uint32_t nv_id = interp(t[e], t[ne], a);
        poly[pn++] = nv_id;
        if (cn < 2) cut_v[cn++] = nv_id;
      }
    }
    if (pn >= 3) {
      out_t.push_back({poly[0], poly[1], poly[2]});
      if (pn == 4) out_t.push_back({poly[0], poly[2], poly[3]});
      if (add_bottom_cap && cn == 2) cut_edges.push_back({cut_v[0], cut_v[1]});
    }
  }
  if (add_bottom_cap && cut_edges.size() >= 3u) {
    D3 ctr{};
    for (const auto& [a, b] : cut_edges) ctr = ctr + out_v[a] + out_v[b];
    ctr = ctr * (1.0 / static_cast<double>(cut_edges.size() * 2u));
    ctr.y = y_min;
    const uint32_t cid = static_cast<uint32_t>(out_v.size());
    out_v.push_back(ctr);
    for (const auto& [a, b] : cut_edges) {
      // Orient bottom cap downward (-Y)
      const D3 cr = cross3(out_v[b] - out_v[a], ctr - out_v[a]);
      if (cr.y <= 0.0) out_t.push_back({a, b, cid});
      else out_t.push_back({b, a, cid});
    }
  }
  // Compact referenced vertices cleanly
  std::vector<uint32_t> remap(out_v.size(), UINT32_MAX);
  std::vector<D3> comp_v;
  for (auto& t : out_t) {
    for (int k = 0; k < 3; ++k) {
      if (remap[t[k]] == UINT32_MAX) {
        remap[t[k]] = static_cast<uint32_t>(comp_v.size());
        comp_v.push_back(out_v[t[k]]);
      }
      t[k] = remap[t[k]];
    }
  }
  m.verts = std::move(comp_v);
  m.tris = std::move(out_t);
}

/// Exact analytical horizontal plane clip keeping `v.y <= y_max` (clean seamless descending aorta arch overlap!).
void clip_mesh_below_y(TriMesh& m, double y_max) {
  std::vector<D3> out_v = m.verts;
  std::vector<std::array<uint32_t, 3>> out_t;
  out_t.reserve(m.tris.size());
  auto interp = [&](uint32_t u, uint32_t v, double alpha) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(out_v.size());
    out_v.push_back(out_v[u] + (out_v[v] - out_v[u]) * alpha);
    out_v.back().y = y_max;
    return id;
  };
  for (const auto& t : m.tris) {
    const double sd[3] = {y_max - out_v[t[0]].y, y_max - out_v[t[1]].y, y_max - out_v[t[2]].y};
    uint32_t poly[4];
    int pn = 0;
    for (int e = 0; e < 3; ++e) {
      const int ne = (e + 1) % 3;
      const bool in0 = (sd[e] >= 0.0), in1 = (sd[ne] >= 0.0);
      if (in0) poly[pn++] = t[e];
      if (in0 != in1) {
        const double a = std::clamp(sd[e] / (sd[e] - sd[ne]), 0.0, 1.0);
        poly[pn++] = interp(t[e], t[ne], a);
      }
    }
    if (pn >= 3) {
      out_t.push_back({poly[0], poly[1], poly[2]});
      if (pn == 4) out_t.push_back({poly[0], poly[2], poly[3]});
    }
  }
  std::vector<uint32_t> remap(out_v.size(), UINT32_MAX);
  std::vector<D3> comp_v;
  for (auto& t : out_t) {
    for (int k = 0; k < 3; ++k) {
      if (remap[t[k]] == UINT32_MAX) {
        remap[t[k]] = static_cast<uint32_t>(comp_v.size());
        comp_v.push_back(out_v[t[k]]);
      }
      t[k] = remap[t[k]];
    }
  }
  m.verts = std::move(comp_v);
  m.tris = std::move(out_t);
}

// ================================================================================================
// Garland-Heckbert QEM Mesh Simplifier (topology-preserving)
// ================================================================================================
void Quadric::add_plane(double a, double b, double c, double d, double w) noexcept {
  q[0] += w * a * a; q[1] += w * a * b; q[2] += w * a * c; q[3] += w * a * d;
  q[4] += w * b * b; q[5] += w * b * c; q[6] += w * b * d;
  q[7] += w * c * c; q[8] += w * c * d;
  q[9] += w * d * d;
}
Quadric Quadric::operator+(const Quadric& o) const noexcept {
  Quadric r{};
  for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
  return r;
}
double Quadric::eval(const D3& p) const noexcept {
  return q[0] * p.x * p.x + 2.0 * q[1] * p.x * p.y + 2.0 * q[2] * p.x * p.z + 2.0 * q[3] * p.x +
         q[4] * p.y * p.y + 2.0 * q[5] * p.y * p.z + 2.0 * q[6] * p.y +
         q[7] * p.z * p.z + 2.0 * q[8] * p.z + q[9];
}

void weld_duplicate_verts(TriMesh& m, double eps) {
  if (m.verts.empty()) return;
  const double inv = 1.0 / eps;
  struct Key {
    int64_t x, y, z;
    bool operator==(const Key& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const noexcept {
      return static_cast<size_t>((k.x * 73856093LL) ^ (k.y * 19349663LL) ^ (k.z * 83492791LL));
    }
  };
  std::unordered_map<Key, uint32_t, KeyHash> map;
  map.reserve(m.verts.size());
  std::vector<D3> nv;
  std::vector<uint32_t> remap(m.verts.size());
  for (size_t i = 0; i < m.verts.size(); ++i) {
    const Key k{static_cast<int64_t>(std::llround(m.verts[i].x * inv)),
                static_cast<int64_t>(std::llround(m.verts[i].y * inv)),
                static_cast<int64_t>(std::llround(m.verts[i].z * inv))};
    auto [it, ins] = map.emplace(k, static_cast<uint32_t>(nv.size()));
    if (ins) nv.push_back(m.verts[i]);
    remap[i] = it->second;
  }
  m.verts = std::move(nv);
  std::vector<std::array<uint32_t, 3>> nt;
  nt.reserve(m.tris.size());
  for (const auto& t : m.tris) {
    const uint32_t a = remap[t[0]], b = remap[t[1]], c = remap[t[2]];
    if (a != b && b != c && a != c) nt.push_back({a, b, c});
  }
  m.tris = std::move(nt);
}

void simplify_qem(TriMesh& m, size_t target_tris) {
  weld_duplicate_verts(m, 1e-5);
  if (m.tris.size() <= target_tris || m.verts.size() < 8u) return;

  const size_t nv = m.verts.size();
  const size_t nt = m.tris.size();
  std::vector<Quadric> Q(nv);
  std::vector<bool> t_alive(nt, true);
  std::vector<std::vector<uint32_t>> v_tris(nv);
  std::unordered_map<uint64_t, int> edge_cnt;
  edge_cnt.reserve(nt * 2u);
  auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
  };

  for (uint32_t ti = 0; ti < nt; ++ti) {
    const auto& t = m.tris[ti];
    const D3& p0 = m.verts[t[0]], &p1 = m.verts[t[1]], &p2 = m.verts[t[2]];
    const D3 cr = cross3(p1 - p0, p2 - p0);
    const double area = len3(cr);
    if (area < 1e-13) { t_alive[ti] = false; continue; }
    const D3 n = cr * (1.0 / area);
    const double d = -dot3(n, p0);
    for (int k = 0; k < 3; ++k) {
      Q[t[k]].add_plane(n.x, n.y, n.z, d, area * 1e4);
      v_tris[t[k]].push_back(ti);
      edge_cnt[ekey(t[k], t[(k + 1) % 3])]++;
    }
  }
  for (uint32_t ti = 0; ti < nt; ++ti) {
    if (!t_alive[ti]) continue;
    const auto& t = m.tris[ti];
    const D3 n = norm3(cross3(m.verts[t[1]] - m.verts[t[0]], m.verts[t[2]] - m.verts[t[0]]));
    for (int k = 0; k < 3; ++k) {
      const uint32_t a = t[k], b = t[(k + 1) % 3];
      if (edge_cnt[ekey(a, b)] == 1) {
        const D3 bn = norm3(cross3(m.verts[b] - m.verts[a], n));
        const double bd = -dot3(bn, m.verts[a]);
        const double w = len3(m.verts[b] - m.verts[a]) * 50.0;
        Q[a].add_plane(bn.x, bn.y, bn.z, bd, w);
        Q[b].add_plane(bn.x, bn.y, bn.z, bd, w);
      }
    }
  }

  std::vector<uint32_t> parent(nv);
  for (uint32_t i = 0; i < nv; ++i) parent[i] = i;
  auto find_v = [&](uint32_t x) -> uint32_t {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  std::vector<uint32_t> ver(nv, 0u);

  struct EdgeCand {
    double cost;
    uint32_t a, b, va, vb;
    D3 pos;
    bool operator>(const EdgeCand& o) const noexcept { return cost > o.cost; }
  };
  std::priority_queue<EdgeCand, std::vector<EdgeCand>, std::greater<EdgeCand>> pq;

  auto push_edge = [&](uint32_t u, uint32_t v) {
    u = find_v(u); v = find_v(v);
    if (u == v) return;
    if (u > v) std::swap(u, v);
    const Quadric qsum = Q[u] + Q[v];
    const D3& pu = m.verts[u], &pv = m.verts[v];
    const D3 pm = (pu + pv) * 0.5;
    D3 best_p = pm;
    double best_c = qsum.eval(pm);
    const double cu = qsum.eval(pu), cv = qsum.eval(pv);
    if (cu < best_c) { best_c = cu; best_p = pu; }
    if (cv < best_c) { best_c = cv; best_p = pv; }
    const double det = qsum.q[0] * (qsum.q[4] * qsum.q[7] - qsum.q[5] * qsum.q[5]) -
                       qsum.q[1] * (qsum.q[1] * qsum.q[7] - qsum.q[5] * qsum.q[2]) +
                       qsum.q[2] * (qsum.q[1] * qsum.q[5] - qsum.q[4] * qsum.q[2]);
    if (std::fabs(det) > 1e-14) {
      const double idet = 1.0 / det;
      const double c00 = qsum.q[4] * qsum.q[7] - qsum.q[5] * qsum.q[5];
      const double c01 = -(qsum.q[1] * qsum.q[7] - qsum.q[2] * qsum.q[5]);
      const double c02 = qsum.q[1] * qsum.q[5] - qsum.q[2] * qsum.q[4];
      const double c11 = qsum.q[0] * qsum.q[7] - qsum.q[2] * qsum.q[2];
      const double c12 = -(qsum.q[0] * qsum.q[5] - qsum.q[1] * qsum.q[2]);
      const double c22 = qsum.q[0] * qsum.q[4] - qsum.q[1] * qsum.q[1];
      const D3 opt{-(c00 * qsum.q[3] + c01 * qsum.q[6] + c02 * qsum.q[8]) * idet,
                   -(c01 * qsum.q[3] + c11 * qsum.q[6] + c12 * qsum.q[8]) * idet,
                   -(c02 * qsum.q[3] + c12 * qsum.q[6] + c22 * qsum.q[8]) * idet};
      const double elen = len3(pv - pu);
      if (len3(opt - pm) < std::max(elen * 1.5, 0.005)) {
        const double co = qsum.eval(opt);
        if (co < best_c) { best_c = co; best_p = opt; }
      }
    }
    const double elen = len3(pv - pu);
    pq.push({std::max(0.0, best_c) + elen * elen * 1e-2, u, v, ver[u], ver[v], best_p});
  };

  for (const auto& [ek, cnt] : edge_cnt) {
    push_edge(static_cast<uint32_t>(ek >> 32u), static_cast<uint32_t>(ek & 0xFFFFFFFFu));
  }

  size_t alive_tris = 0u;
  for (bool a : t_alive) if (a) ++alive_tris;

  while (alive_tris > target_tris && !pq.empty()) {
    const EdgeCand ec = pq.top();
    pq.pop();
    const uint32_t u = find_v(ec.a), v = find_v(ec.b);
    if (u == v || ec.va != ver[u] || ec.vb != ver[v]) continue;

    bool flip = false;
    for (uint32_t ti : v_tris[v]) {
      if (!t_alive[ti]) continue;
      auto t = m.tris[ti];
      for (int k = 0; k < 3; ++k) t[k] = find_v(t[k]);
      if (t[0] == u || t[1] == u || t[2] == u) continue;
      const D3 old_n = cross3(m.verts[t[1]] - m.verts[t[0]], m.verts[t[2]] - m.verts[t[0]]);
      D3 p[3] = {m.verts[t[0]], m.verts[t[1]], m.verts[t[2]]};
      for (int k = 0; k < 3; ++k) if (t[k] == v) p[k] = ec.pos;
      const D3 new_n = cross3(p[1] - p[0], p[2] - p[0]);
      if (dot3(old_n, new_n) <= 0.0) { flip = true; break; }
    }
    if (flip) continue;

    parent[v] = u;
    m.verts[u] = ec.pos;
    Q[u] = Q[u] + Q[v];
    ver[u]++;
    ver[v]++;

    std::unordered_set<uint32_t> nbrs;
    auto absorb = [&](std::vector<uint32_t>& lst) {
      for (uint32_t ti : lst) {
        if (!t_alive[ti]) continue;
        auto& t = m.tris[ti];
        t[0] = find_v(t[0]); t[1] = find_v(t[1]); t[2] = find_v(t[2]);
        if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
          t_alive[ti] = false;
          if (alive_tris > 0u) --alive_tris;
        } else {
          for (int k = 0; k < 3; ++k) if (t[k] != u) nbrs.insert(t[k]);
        }
      }
    };
    absorb(v_tris[u]);
    absorb(v_tris[v]);
    v_tris[u].insert(v_tris[u].end(), v_tris[v].begin(), v_tris[v].end());
    v_tris[v].clear();
    v_tris[u].erase(std::remove_if(v_tris[u].begin(), v_tris[u].end(),
                                   [&](uint32_t ti) { return !t_alive[ti]; }),
                    v_tris[u].end());
    for (uint32_t nb : nbrs) push_edge(u, nb);
  }

  std::vector<uint32_t> remap(nv, UINT32_MAX);
  std::vector<D3> out_v;
  std::vector<std::array<uint32_t, 3>> out_t;
  out_t.reserve(alive_tris);
  for (uint32_t ti = 0; ti < nt; ++ti) {
    if (!t_alive[ti]) continue;
    std::array<uint32_t, 3> t = {find_v(m.tris[ti][0]), find_v(m.tris[ti][1]), find_v(m.tris[ti][2])};
    if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) continue;
    for (int k = 0; k < 3; ++k) {
      if (remap[t[k]] == UINT32_MAX) {
        remap[t[k]] = static_cast<uint32_t>(out_v.size());
        out_v.push_back(m.verts[t[k]]);
      }
      t[k] = remap[t[k]];
    }
    out_t.push_back(t);
  }
  m.verts = std::move(out_v);
  m.tris = std::move(out_t);
}

void taubin_smooth(TriMesh& m, int iters, double lambda, double mu) {
  const size_t nv = m.verts.size();
  if (nv < 4u || m.tris.empty() || iters <= 0) return;
  std::vector<std::vector<uint32_t>> adj(nv);
  std::unordered_map<uint64_t, int> ec;
  auto ek = [](uint32_t a, uint32_t b) -> uint64_t {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32u) | b;
  };
  for (const auto& t : m.tris) {
    for (int k = 0; k < 3; ++k) {
      const uint32_t a = t[k], b = t[(k + 1) % 3];
      adj[a].push_back(b); adj[b].push_back(a);
      ec[ek(a, b)]++;
    }
  }
  std::vector<bool> bnd(nv, false);
  for (const auto& [k, cnt] : ec) {
    if (cnt == 1) { bnd[k >> 32u] = true; bnd[k & 0xFFFFFFFFu] = true; }
  }
  for (auto& a : adj) {
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
  }
  std::vector<D3> tmp(nv);
  for (int it = 0; it < iters; ++it) {
    for (double w : {lambda, mu}) {
      for (size_t i = 0; i < nv; ++i) {
        if (bnd[i] || adj[i].empty()) { tmp[i] = m.verts[i]; continue; }
        D3 avg{};
        for (uint32_t j : adj[i]) avg = avg + m.verts[j];
        avg = avg * (1.0 / static_cast<double>(adj[i].size()));
        tmp[i] = m.verts[i] + (avg - m.verts[i]) * w;
      }
      m.verts.swap(tmp);
    }
  }
}

std::vector<D3> compute_normals(const TriMesh& m) {
  std::vector<D3> nrm(m.verts.size(), {0.0, 0.0, 0.0});
  for (const auto& t : m.tris) {
    const D3 cr = cross3(m.verts[t[1]] - m.verts[t[0]], m.verts[t[2]] - m.verts[t[0]]);
    for (int k = 0; k < 3; ++k) nrm[t[k]] = nrm[t[k]] + cr;
  }
  for (auto& n : nrm) n = norm3(n);
  return nrm;
}

double compute_signed_volume_cm3(const TriMesh& m) {
  double v6 = 0.0;
  for (const auto& t : m.tris) {
    v6 += dot3(m.verts[t[0]], cross3(m.verts[t[1]], m.verts[t[2]]));
  }
  return std::fabs(v6) / 6.0 * 1.0e6;
}

void subdivide_once_smooth(TriMesh& m, int smooth_iters) {
      if (m.tris.empty()) return;
      weld_duplicate_verts(m, 1e-5);
      std::unordered_map<uint64_t, uint32_t> edge_mid;
      edge_mid.reserve(m.tris.size() * 2u);
      auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
        if (a > b) std::swap(a, b);
        const uint64_t k = (static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b);
        auto it = edge_mid.find(k);
        if (it != edge_mid.end()) return it->second;
        const uint32_t nid = static_cast<uint32_t>(m.verts.size());
        m.verts.push_back((m.verts[a] + m.verts[b]) * 0.5);
        edge_mid.emplace(k, nid);
        return nid;
      };
      std::vector<std::array<uint32_t, 3>> nt;
      nt.reserve(m.tris.size() * 4u);
      for (const auto& t : m.tris) {
        const uint32_t ab = get_mid(t[0], t[1]);
        const uint32_t bc = get_mid(t[1], t[2]);
        const uint32_t ca = get_mid(t[2], t[0]);
        nt.push_back({t[0], ab, ca});
        nt.push_back({ab, t[1], bc});
        nt.push_back({ca, bc, t[2]});
        nt.push_back({ab, bc, ca});
      }
      m.tris = std::move(nt);
      if (smooth_iters > 0) taubin_smooth(m, smooth_iters, 0.34, -0.35);
}

// ================================================================================================
// 3D Thin-Plate Spline (TPS) Thoracic Cage Registration
// ================================================================================================
bool Tps3D::fit(const std::vector<D3>& src, const std::vector<D3>& dst, double reg) {
  const size_t n = src.size();
  if (n < 6u || dst.size() != n) return false;
  ctrl = src;
  const size_t m = n + 4u;
  std::vector<double> A(m * m, 0.0);
  std::vector<double> Bx(m, 0.0), By(m, 0.0), Bz(m, 0.0);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      A[i * m + j] = (i == j) ? reg : len3(src[i] - src[j]);
    }
    A[i * m + n + 0] = 1.0;       A[(n + 0) * m + i] = 1.0;
    A[i * m + n + 1] = src[i].x;  A[(n + 1) * m + i] = src[i].x;
    A[i * m + n + 2] = src[i].y;  A[(n + 2) * m + i] = src[i].y;
    A[i * m + n + 3] = src[i].z;  A[(n + 3) * m + i] = src[i].z;
    Bx[i] = dst[i].x; By[i] = dst[i].y; Bz[i] = dst[i].z;
  }
  for (size_t k = 0; k < m; ++k) {
    size_t piv = k;
    double best = std::fabs(A[k * m + k]);
    for (size_t i = k + 1u; i < m; ++i) {
      if (std::fabs(A[i * m + k]) > best) { best = std::fabs(A[i * m + k]); piv = i; }
    }
    if (best < 1e-12) return false;
    if (piv != k) {
      for (size_t j = k; j < m; ++j) std::swap(A[k * m + j], A[piv * m + j]);
      std::swap(Bx[k], Bx[piv]); std::swap(By[k], By[piv]); std::swap(Bz[k], Bz[piv]);
    }
    const double diag = A[k * m + k];
    for (size_t i = k + 1u; i < m; ++i) {
      const double f = A[i * m + k] / diag;
      if (std::fabs(f) < 1e-16) continue;
      for (size_t j = k + 1u; j < m; ++j) A[i * m + j] -= f * A[k * m + j];
      Bx[i] -= f * Bx[k]; By[i] -= f * By[k]; Bz[i] -= f * Bz[k];
    }
  }
  std::vector<double> sx(m, 0.0), sy(m, 0.0), sz(m, 0.0);
  for (size_t i = m; i-- > 0;) {
    double rx = Bx[i], ry = By[i], rz = Bz[i];
    for (size_t j = i + 1u; j < m; ++j) {
      const double a = A[i * m + j];
      rx -= a * sx[j]; ry -= a * sy[j]; rz -= a * sz[j];
    }
    const double d = A[i * m + i];
    sx[i] = rx / d; sy[i] = ry / d; sz[i] = rz / d;
  }
  w.resize(n);
  for (size_t i = 0; i < n; ++i) w[i] = {sx[i], sy[i], sz[i]};
  a0 = {sx[n + 0], sy[n + 0], sz[n + 0]};
  ax = {sx[n + 1], sy[n + 1], sz[n + 1]};
  ay = {sx[n + 2], sy[n + 2], sz[n + 2]};
  az = {sx[n + 3], sy[n + 3], sz[n + 3]};
  return true;
}

D3 Tps3D::eval(const D3& p) const noexcept {
  D3 out = a0 + ax * p.x + ay * p.y + az * p.z;
  for (size_t i = 0; i < ctrl.size(); ++i) {
    out = out + w[i] * len3(p - ctrl[i]);
  }
  return out;
}

std::string map_bp3d_thorax_bone_to_os(const std::string& raw_name) {
  const std::string n = to_lower(raw_name);
  if (n == "manubrium" || n == "body of sternum" || n == "xiphoid process") return "Sternum";
  if (n == "left clavicle") return "Clavicula_L";
  if (n == "right clavicle") return "Clavicula_R";
  if (n == "left scapula") return "Scapula_L";
  if (n == "right scapula") return "Scapula_R";
  static const std::array<std::pair<const char*, const char*>, 24> kVerts{{
      {"sixth cervical vertebra", "C6"}, {"seventh cervical vertebra", "C7"},
      {"first thoracic vertebra", "T1"}, {"second thoracic vertebra", "T2"},
      {"third thoracic vertebra", "T3"}, {"fourth thoracic vertebra", "T4"},
      {"fifth thoracic vertebra", "T5"}, {"sixth thoracic vertebra", "T6"},
      {"seventh thoracic vertebra", "T7"}, {"eighth thoracic vertebra", "T8"},
      {"ninth thoracic vertebra", "T9"}, {"tenth thoracic vertebra", "T10"},
      {"eleventh thoracic vertebra", "T11"}, {"twelfth thoracic vertebra", "T12"},
      {"first lumbar vertebra", "L1"}, {"second lumbar vertebra", "L2"},
      {"third lumbar vertebra", "L3"}, {"fourth lumbar vertebra", "L4"},
      {"fifth lumbar vertebra", "L5"}, {"sacrum", "Sacrum"},
      {"fourth cervical vertebra", "C4"}, {"fifth cervical vertebra", "C5"},
      {"third cervical vertebra", "C3"}, {"second cervical vertebra", "C2"},
  }};
  for (const auto& [k, v] : kVerts) if (n == k) return v;

  static const std::array<const char*, 12> kOrd = {
      "first", "second", "third", "fourth", "fifth", "sixth",
      "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"};
  for (int r = 0; r < 12; ++r) {
    if (n == std::string("left ") + kOrd[r] + " rib") return "Rib" + std::to_string(r + 1) + "_L";
    if (n == std::string("right ") + kOrd[r] + " rib") return "Rib" + std::to_string(r + 1) + "_R";
  }
  return "";
}

std::vector<D3> extract_thorax_bone_landmarks(const std::vector<D3>& pts, const std::string& os_name) {
  if (pts.empty()) return {};
  D3 ctr{};
  for (const auto& p : pts) ctr = ctr + p;
  ctr = ctr * (1.0 / static_cast<double>(pts.size()));
  auto pick_dir = [&](const D3& dir) -> D3 {
    std::vector<std::pair<double, D3>> sc;
    sc.reserve(pts.size());
    for (const auto& p : pts) sc.push_back({dot3(p - ctr, dir), p});
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const size_t k = std::max<size_t>(1u, std::min<size_t>(10u, sc.size() / 20u + 1u));
    D3 out{};
    for (size_t i = 0; i < k; ++i) out = out + sc[i].second;
    return out * (1.0 / static_cast<double>(k));
  };

  if (os_name == "Sternum") {
    return {ctr, pick_dir({0, 1, 0}), pick_dir({0, -1, 0}), pick_dir({0, 0, 1}), pick_dir({0, 0, -1})};
  }
  if (os_name.rfind("Rib", 0) == 0) {
    const double s = (os_name.back() == 'L') ? 1.0 : -1.0;
    return {ctr, pick_dir({0, 0, 1}), pick_dir({0, 0, -1}), pick_dir({s, 0, 0})};
  }
  if (os_name.rfind("Clavicula_", 0) == 0) {
    const double s = (os_name.back() == 'L') ? 1.0 : -1.0;
    return {ctr, pick_dir({-s, 0, 0}), pick_dir({s, 0, 0})};
  }
  return {ctr};
}

D3 centroid_of(const std::vector<D3>& pts) {
  D3 c{};
  for (const auto& p : pts) c = c + p;
  return pts.empty() ? c : c * (1.0 / static_cast<double>(pts.size()));
}

std::vector<D3> extract_pelvis_lm(const std::vector<D3>& pts, double side_sgn) {
  if (pts.empty()) return {};
  D3 ctr{};
  for (const auto& p : pts) ctr = ctr + p;
  ctr = ctr * (1.0 / static_cast<double>(pts.size()));
  auto pick = [&](const D3& dir) -> D3 {
    std::vector<std::pair<double, D3>> sc;
    sc.reserve(pts.size());
    for (const auto& p : pts) sc.push_back({dot3(p - ctr, dir), p});
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const size_t k = std::max<size_t>(1u, std::min<size_t>(16u, sc.size() / 25u + 1u));
    D3 out{};
    for (size_t i = 0; i < k; ++i) out = out + sc[i].second;
    return out * (1.0 / static_cast<double>(k));
  };
  return {
      ctr,
      pick({0.0, 1.0, 0.0}),             // Iliac crest superior
      pick({0.0, -1.0, 0.0}),            // Ischial tuberosity inferior
      pick({0.0, 0.25, 1.0}),            // ASIS anterior
      pick({0.0, 0.20, -1.0}),           // PSIS posterior
      pick({side_sgn, 0.0, 0.0}),        // Lateral iliac/acetabular flare
      pick({-side_sgn, -0.35, 0.85}),    // Pubic symphysis medial margin
  };
}

}  // namespace bs::organ_builder_detail
