// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Native C++26 Clinical MRI Visceral Organ Atlas Builder (`bs_organ_builder`).
 *
 * Wave 1 (Heart, Cardiac Chambers, 4 Valves, Coronary Arterial/Venous Trees & Great Vessels):
 * Registers authentic BodyParts3D 4.0 MRI cardiovascular meshes (BodyParts3D, (c) The Database
 * Center for Life Science licensed under CC Attribution 4.0 International) onto our 102-adult
 * OpenSkeleton clinical CT statistical shape model (`bs_osteology_ssm.bin`) via thoracic-mediastinal
 * bone-anchored 3D Thin-Plate Splines, Garland-Heckbert QEM optimization, epicardial coronary
 * adhesion, thoracic cage cortical clearance, baked crevice AO, 3D Wiggers systolic contraction
 * vector fields, and strict `morph=1, rig=1` sex/age/cycle morph encoding.
 *
 * Output: `vault_staging/bodyparts3d/bs_organ_atlas.bin` (`BORG0001`).
 */
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "anatomy/organ_atlas.h"
#include "anatomy/skeleton_mesh.h"
#include "anatomy/skeleton_rig.h"
#include "anatomy/skeleton_ssm.h"
#include "core/body_params.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

struct D3 {
  double x = 0.0, y = 0.0, z = 0.0;
  D3 operator+(const D3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  D3 operator-(const D3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  D3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }
};

double dot3(const D3& a, const D3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
D3 cross3(const D3& a, const D3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double len3(const D3& a) noexcept { return std::sqrt(std::max(0.0, dot3(a, a))); }
D3 norm3(const D3& a) noexcept {
  const double l = len3(a);
  return (l > 1e-12) ? (a * (1.0 / l)) : D3{0.0, 1.0, 0.0};
}

std::string to_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return out;
}

struct TriMesh {
  std::vector<D3> verts;
  std::vector<std::array<uint32_t, 3>> tris;
};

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
struct Quadric {
  double q[10]{};
  void add_plane(double a, double b, double c, double d, double w = 1.0) noexcept {
    q[0] += w * a * a; q[1] += w * a * b; q[2] += w * a * c; q[3] += w * a * d;
    q[4] += w * b * b; q[5] += w * b * c; q[6] += w * b * d;
    q[7] += w * c * c; q[8] += w * c * d;
    q[9] += w * d * d;
  }
  Quadric operator+(const Quadric& o) const noexcept {
    Quadric r{};
    for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
    return r;
  }
  double eval(const D3& p) const noexcept {
    return q[0] * p.x * p.x + 2.0 * q[1] * p.x * p.y + 2.0 * q[2] * p.x * p.z + 2.0 * q[3] * p.x +
           q[4] * p.y * p.y + 2.0 * q[5] * p.y * p.z + 2.0 * q[6] * p.y +
           q[7] * p.z * p.z + 2.0 * q[8] * p.z + q[9];
  }
};

void weld_duplicate_verts(TriMesh& m, double eps = 1e-6) {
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

void taubin_smooth(TriMesh& m, int iters, double lambda = 0.34, double mu = -0.35) {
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

// ================================================================================================
// 3D Thin-Plate Spline (TPS) Thoracic Cage Registration
// ================================================================================================
struct Tps3D {
  std::vector<D3> ctrl;
  std::vector<D3> w;
  D3 a0{}, ax{}, ay{}, az{};

  bool fit(const std::vector<D3>& src, const std::vector<D3>& dst, double reg = 3.0e-3) {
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

  D3 eval(const D3& p) const noexcept {
    D3 out = a0 + ax * p.x + ay * p.y + az * p.z;
    for (size_t i = 0; i < ctrl.size(); ++i) {
      out = out + w[i] * len3(p - ctrl[i]);
    }
    return out;
  }
};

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

// ================================================================================================
// Spatial Hash for Cortical Bone Clearance & Epicardial Adhesion
// ================================================================================================
struct SurfaceGrid {
  double cell = 0.008;
  struct Sample { D3 pos; D3 norm; };
  std::vector<Sample> samples;
  std::unordered_map<int64_t, std::vector<uint32_t>> bins;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }
  void add(const D3& p, const D3& n) {
    const uint32_t id = static_cast<uint32_t>(samples.size());
    samples.push_back({p, norm3(n)});
    bins[key(static_cast<int>(std::floor(p.x / cell)),
             static_cast<int>(std::floor(p.y / cell)),
             static_cast<int>(std::floor(p.z / cell)))].push_back(id);
  }
  bool nearest(const D3& q, double max_r, D3& out_p, D3& out_n, double& out_d) const {
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    double best = max_r;
    uint32_t bid = UINT32_MAX;
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = bins.find(key(cx + dx, cy + dy, cz + dz));
          if (it == bins.end()) continue;
          for (uint32_t id : it->second) {
            const double d = len3(samples[id].pos - q);
            if (d < best) { best = d; bid = id; }
          }
        }
    if (bid == UINT32_MAX) return false;
    out_p = samples[bid].pos;
    out_n = samples[bid].norm;
    out_d = best;
    return true;
  }
};

SurfaceGrid build_thorax_bone_grid(const bs::anatomy::ProceduralSkeleton& sk) {
  SurfaceGrid g;
  g.cell = 0.008;
  for (const auto& pt : sk.parts) {
    const bool is_thorax_bone =
        pt.name == "Sternum" || pt.name == "CostalCartilages" ||
        pt.name.rfind("Rib", 0) == 0 || pt.name.rfind("Clavicula_", 0) == 0 ||
        (pt.name.size() >= 2u && (pt.name[0] == 'T' || pt.name[0] == 'L' || pt.name[0] == 'C') &&
         std::isdigit(static_cast<unsigned char>(pt.name[1])));
    if (!is_thorax_bone) continue;
    const size_t nv = pt.positions.size() / 3u;
    const size_t step = (nv > 4000u) ? 2u : 1u;
    for (size_t i = 0; i < nv; i += step) {
      D3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
      D3 n = (pt.normals.size() == nv * 3u)
                 ? D3{pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]}
                 : D3{0.0, 0.0, 1.0};
      g.add(p, n);
    }
  }
  return g;
}

/// Pushes any intruding visceral/vessel vertex smoothly clear of thoracic bones.
/// On hollow great vessels, diffuses the clearance shift across mesh neighbors so the ENTIRE cylindrical
/// cross-section glides smoothly clear of vertebrae/ribs with ZERO dented walls or pinched beaded ribbons!
size_t enforce_thoracic_bone_clearance(
    std::vector<D3>& verts,
    const std::vector<std::array<uint32_t, 3>>& tris,
    const SurfaceGrid& bone_grid,
    const D3& mediastinum_ctr,
    double min_clr_m,
    bool use_surface_normal_only) {
  const size_t nv = verts.size();
  size_t pushed = 0u;
  if (use_surface_normal_only && !tris.empty()) {
    std::vector<std::vector<uint32_t>> adj(nv);
    for (const auto& t : tris) {
      for (int k = 0; k < 3; ++k) {
        const uint32_t a = t[k], b = t[(k + 1) % 3];
        adj[a].push_back(b); adj[b].push_back(a);
      }
    }
    for (int outer = 0; outer < 3; ++outer) {
      std::vector<D3> shift(nv, {0.0, 0.0, 0.0});
      size_t hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
        D3 bp{}, bn{};
        double bd = 0.0;
        if (bone_grid.nearest(verts[i], 0.022, bp, bn, bd) && bd < 0.014) {
          const double sd_n = dot3(verts[i] - bp, bn);
          if (sd_n < min_clr_m) {
            shift[i] = bn * std::min(0.014, min_clr_m - sd_n);
            ++hits;
          }
        }
      }
      if (hits == 0u) break;
      pushed += hits;
      // Diffuse clearance shift across vessel tube ring so front & back walls glide together intact!
      std::vector<D3> tmp(nv);
      for (int pass = 0; pass < 8; ++pass) {
        for (size_t i = 0; i < nv; ++i) {
          D3 best = shift[i];
          double bl = len3(best);
          D3 sum = best * 2.0;
          double wt = 2.0;
          for (uint32_t nb : adj[i]) {
            sum = sum + shift[nb]; wt += 1.0;
            if (len3(shift[nb]) > bl) { bl = len3(shift[nb]); best = shift[nb]; }
          }
          const D3 avg = sum * (1.0 / wt);
          tmp[i] = (len3(best) > len3(avg)) ? (avg * 0.60 + best * 0.40) : avg;
        }
        shift.swap(tmp);
      }
      for (size_t i = 0; i < nv; ++i) verts[i] = verts[i] + shift[i];
    }
    return pushed;
  }
  for (auto& v : verts) {
    D3 bp{}, bn{};
    double bd = 0.0;
    if (bone_grid.nearest(v, min_clr_m + 0.009, bp, bn, bd)) {
      const D3 to_med = norm3(mediastinum_ctr - bp);
      const double signed_inward = dot3(v - bp, to_med);
      if (signed_inward < min_clr_m) {
        v = v + to_med * std::min(0.014, min_clr_m - signed_inward);
        ++pushed;
      }
    }
  }
  return pushed;
}

// ================================================================================================
// Crevice & Sulcus Ambient Occlusion Baking (compact, fast hemisphere check)
// ================================================================================================
std::vector<uint8_t> bake_organ_ao(const TriMesh& m, const std::vector<D3>& nrm) {
  const size_t nv = m.verts.size();
  std::vector<uint8_t> ao(nv, 215u);
  if (nv < 4u) return ao;
  SurfaceGrid g;
  g.cell = 0.010;
  for (size_t i = 0; i < nv; ++i) g.add(m.verts[i], nrm[i]);

  for (size_t i = 0; i < nv; ++i) {
    const D3& p = m.verts[i];
    const D3& n = nrm[i];
    const int cx = static_cast<int>(std::floor(p.x / g.cell));
    const int cy = static_cast<int>(std::floor(p.y / g.cell));
    const int cz = static_cast<int>(std::floor(p.z / g.cell));
    double occ = 0.0;
    int hits = 0;
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          auto it = g.bins.find(SurfaceGrid::key(cx + dx, cy + dy, cz + dz));
          if (it == g.bins.end()) continue;
          const auto& bin = it->second;
          const size_t stride = std::max<size_t>(1u, bin.size() / 16u);
          for (size_t k = 0; k < bin.size(); k += stride) {
            const uint32_t j = bin[k];
            if (j == i) continue;
            const D3 diff = m.verts[j] - p;
            const double d = len3(diff);
            if (d < 0.0012 || d > 0.018) continue;
            const double cos_t = dot3(diff, n) / d;
            if (cos_t > 0.18) {
              occ += cos_t * (1.0 - d / 0.018);
              ++hits;
            }
          }
        }
    const double val = std::clamp(1.0 - std::min(0.52, occ * 0.085), 0.42, 1.0);
    ao[i] = static_cast<uint8_t>(std::lround(val * 255.0));
  }
  return ao;
}

template <typename T>
void write_pod(std::ofstream& out, const T& v) {
  out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
void write_str(std::ofstream& out, const std::string& s) {
  const uint16_t len = static_cast<uint16_t>(std::min<size_t>(65535u, s.size()));
  write_pod(out, len);
  if (len > 0u) out.write(s.data(), len);
}

struct Wave1Spec {
  std::string key;
  std::string fma_id;
  std::string name;
  bs::anatomy::CardiacStructureRole role;
  bs::anatomy::BoneMaterialKind mat;
  int8_t side;
  float hu;
  size_t target_tris;
  int taubin_iters;
  std::vector<std::string> fj_ids;
};

}  // namespace

int main(int argc, char** argv) {
  const std::filesystem::path ssm_path =
      (argc > 1) ? argv[1] : "vault_staging/openskeleton/bs_osteology_ssm.bin";
  const std::filesystem::path bp3d_dir =
      (argc > 2) ? argv[2] : "vault_staging/bodyparts3d/bp3d_4.0";
  const std::filesystem::path out_path =
      (argc > 3) ? argv[3] : "vault_staging/bodyparts3d/bs_organ_atlas.bin";

  const std::filesystem::path obj_dir = bp3d_dir / "isa_BP3D_4.0_obj_99";
  if (!std::filesystem::exists(obj_dir)) {
    std::fprintf(stderr, "[organ_builder] Missing BP3D OBJ dir: %s\n", obj_dir.string().c_str());
    return 1;
  }

  // 1. Load OpenSkeleton Clinical CT SSM & evaluate F23, M25, F85 target thoraces
  bs::anatomy::OsteologySsmModel ssm;
  if (!ssm.load(ssm_path.string())) {
    std::fprintf(stderr, "[organ_builder] Failed to load OpenSkeleton SSM: %s\n", ssm_path.string().c_str());
    return 1;
  }
  auto eval_skel = [&](bool is_male, double age, double h_m, double smmi) {
    bs::BodyGenome g{};
    g.sex = is_male ? bs::BiologicalSex::Male : bs::BiologicalSex::Female;
    g.age_years = age;
    g.height_m = h_m;
    g.metabolic.skeletal_muscle_mass_index = smmi;
    const auto dp = bs::anatomy::derive_dimorphism_profile(g);
    return ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, g, dp, true, 0.0f);
  };
  const auto sk_f23 = eval_skel(false, 23.0, 1.74, 7.6);
  const auto sk_m25 = eval_skel(true,  25.0, 1.78, 9.4);
  const auto sk_f85 = eval_skel(false, 85.0, 1.66, 6.2);

  auto collect_os_bones = [](const bs::anatomy::ProceduralSkeleton& sk) {
    std::unordered_map<std::string, std::vector<D3>> out;
    for (const auto& pt : sk.parts) {
      const size_t nv = pt.positions.size() / 3u;
      auto& dst = out[pt.name];
      dst.reserve(nv);
      for (size_t i = 0; i < nv; ++i) {
        dst.push_back({pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]});
      }
    }
    return out;
  };
  const auto os_f23 = collect_os_bones(sk_f23);
  const auto os_m25 = collect_os_bones(sk_m25);
  const auto os_f85 = collect_os_bones(sk_f85);

  // 2. Parse BP3D thoracic skeleton bone elements & fit thoracic-mediastinal 3D TPS
  std::unordered_map<std::string, std::vector<std::string>> fma_to_els;
  std::unordered_map<std::string, std::string> fma_to_name;
  for (const char* fn : {"partof_element_parts.txt", "isa_element_parts.txt"}) {
    std::ifstream in(bp3d_dir / fn);
    std::string ln;
    while (std::getline(in, ln)) {
      std::stringstream ss(ln);
      std::string fma, nm, fj;
      if (std::getline(ss, fma, '\t') && std::getline(ss, nm, '\t') && std::getline(ss, fj, '\t')) {
        if (!fj.empty() && fj.back() == '\r') fj.pop_back();
        fma_to_name.emplace(fma, nm);
        fma_to_els[fma].push_back(fj);
      }
    }
  }
  struct ElMeta { size_t sz = 999999u; std::string name; };
  std::unordered_map<std::string, ElMeta> el_meta;
  for (const auto& [fma, els] : fma_to_els) {
    const std::string& nm = fma_to_name[fma];
    for (const auto& el : els) {
      auto& c = el_meta[el];
      if (els.size() < c.sz) c = {els.size(), nm};
    }
  }

  std::unordered_map<std::string, std::vector<D3>> bp_bones;
  for (const auto& [el, meta] : el_meta) {
    const std::string os_nm = map_bp3d_thorax_bone_to_os(meta.name);
    if (os_nm.empty()) continue;
    TriMesh tm;
    if (!load_bp3d_obj(obj_dir / (el + ".obj"), tm)) continue;
    auto& dst = bp_bones[os_nm];
    dst.insert(dst.end(), tm.verts.begin(), tm.verts.end());
  }

  std::vector<D3> s_lm, tf_lm, tm_lm, ta_lm;
  for (const auto& [os_nm, bp_pts] : bp_bones) {
    const auto itf = os_f23.find(os_nm);
    const auto itm = os_m25.find(os_nm);
    const auto ita = os_f85.find(os_nm);
    if (itf == os_f23.end() || itm == os_m25.end() || ita == os_f85.end()) continue;
    auto ls = extract_thorax_bone_landmarks(bp_pts, os_nm);
    auto lf = extract_thorax_bone_landmarks(itf->second, os_nm);
    auto lm = extract_thorax_bone_landmarks(itm->second, os_nm);
    auto la = extract_thorax_bone_landmarks(ita->second, os_nm);
    if (ls.size() != lf.size() || ls.size() != lm.size() || ls.size() != la.size()) continue;
    for (size_t k = 0; k < ls.size(); ++k) {
      bool dup = false;
      for (const auto& prev : s_lm) if (len3(ls[k] - prev) < 0.018) { dup = true; break; }
      if (dup) continue;
      s_lm.push_back(ls[k]); tf_lm.push_back(lf[k]); tm_lm.push_back(lm[k]); ta_lm.push_back(la[k]);
    }
  }

  Tps3D tps_f23, tps_m25, tps_f85;
  if (!tps_f23.fit(s_lm, tf_lm, 3.5e-3) ||
      !tps_m25.fit(s_lm, tm_lm, 3.5e-3) ||
      !tps_f85.fit(s_lm, ta_lm, 3.5e-3)) {
    std::fprintf(stderr, "[organ_builder] Thoracic TPS solve failed (landmarks=%zu)\n", s_lm.size());
    return 1;
  }
  double rms_mm = 0.0;
  for (size_t k = 0; k < s_lm.size(); ++k) {
    const double e = len3(tps_f23.eval(s_lm[k]) - tf_lm[k]);
    rms_mm += e * e;
  }
  rms_mm = std::sqrt(rms_mm / std::max<size_t>(1u, s_lm.size())) * 1000.0;
  std::printf("[organ_builder] Thoracic-Mediastinal TPS fitted: bones=%zu, landmarks=%zu, F23 RMS=%.2f mm\n",
              bp_bones.size(), s_lm.size(), rms_mm);

  // Build thoracic bone clearance grids for F23, M25, F85
  const SurfaceGrid bone_f23 = build_thorax_bone_grid(sk_f23);
  const SurfaceGrid bone_m25 = build_thorax_bone_grid(sk_m25);
  const SurfaceGrid bone_f85 = build_thorax_bone_grid(sk_f85);

  // Extract live spine Y-levels for smooth 2-bone LBS joint skinning
  auto bone_y = [&](const std::string& nm, double fallback) -> double {
    auto it = os_f23.find(nm);
    if (it == os_f23.end() || it->second.empty()) return fallback;
    double s = 0.0;
    for (const auto& p : it->second) s += p.y;
    return s / static_cast<double>(it->second.size());
  };
  const double y_l3 = bone_y("L3", 0.14);
  const double y_t11 = bone_y("T11", 0.25);
  const double y_t1 = bone_y("T1", 0.49);
  const double y_c5 = bone_y("C5", 0.56);

  // 3. Define complete curated Wave 1 Cardiovascular Inventory (Heart, Chambers, 4 Valves, Coronaries, Great Vessels)
  using R = bs::anatomy::CardiacStructureRole;
  using M = bs::anatomy::BoneMaterialKind;

  const std::vector<std::string> kLeftCoronaryFjs = {
      "FJ2737", "FJ2631", "FJ2632", "FJ2633", "FJ2634", "FJ2635", "FJ2636", "FJ2637",
      "FJ2638", "FJ2639", "FJ2640", "FJ2641", "FJ2642", "FJ2643", "FJ2644", "FJ2645",
      "FJ2646", "FJ2647", "FJ2648", "FJ2649", "FJ2650", "FJ2651", "FJ2652", "FJ2653",
      "FJ2654", "FJ2732", "FJ2733", "FJ2734"};
  const std::vector<std::string> kRightCoronaryFjs = {
      "FJ2723", "FJ2667", "FJ2668", "FJ2670", "FJ2671", "FJ2672", "FJ2673", "FJ2674",
      "FJ2675", "FJ2676", "FJ2677", "FJ2692", "FJ2693", "FJ2694", "FJ2695", "FJ2696",
      "FJ2697", "FJ2698", "FJ2699", "FJ2700", "FJ2714", "FJ2715", "FJ2716", "FJ2717",
      "FJ2718", "FJ2719", "FJ2720", "FJ2721", "FJ2722", "FJ2735", "FJ2736"};
  const std::vector<std::string> kCoronaryVeinFjs = {
      "FJ2655", "FJ2656", "FJ2657", "FJ2658", "FJ2659", "FJ2660", "FJ2661", "FJ2662",
      "FJ2663", "FJ2664", "FJ2665", "FJ2678", "FJ2679", "FJ2680", "FJ2681", "FJ2682",
      "FJ2683", "FJ2684", "FJ2685", "FJ2686", "FJ2687", "FJ2688", "FJ2689", "FJ2690",
      "FJ2691", "FJ2701", "FJ2702", "FJ2703", "FJ2704", "FJ2705", "FJ2706", "FJ2707",
      "FJ2708", "FJ2709", "FJ2710", "FJ2711", "FJ2712", "FJ2713", "FJ2724", "FJ2725",
      "FJ2727", "FJ2728", "FJ2729", "FJ2730", "FJ2731"};

  const std::vector<Wave1Spec> specs = {
      // --- Heart Myocardium & Walls (placed FIRST so we immediately capture live epicardium for coronary adhesion!) ---
      {"FJ2428", "FMA13884", "BiventricularMyocardium",       R::VentricularMyocardium, M::CardiacMyocardium,    0, 46.0f, 14000u, 1, {"FJ2428"}},
      {"FJ2429", "FMA49214", "LeftVentricleInflowWall",       R::VentricularMyocardium, M::CardiacMyocardium,    1, 46.0f,  780u, 1, {"FJ2429"}},
      {"FJ2439", "FMA9457",  "RightAtriumWall",               R::AtrialWall,            M::CardiacMyocardium,   -1, 44.0f, 4800u, 1, {"FJ2439"}},
      {"FJ2438", "FMA9531",  "LeftAtriumWall",                R::AtrialWall,            M::CardiacMyocardium,    1, 44.0f, 3800u, 1, {"FJ2438"}},

      // --- Internal Endocardial Cavities (shown in cutaway/internal view) ---
      {"FJ2422", "FMA9466",  "LeftVentricleCavity",           R::ChamberCavity,         M::CardiacMyocardium,    1, 40.0f, 1722u, 1, {"FJ2422"}},
      {"FJ2423", "FMA9291",  "RightVentricleCavity",          R::ChamberCavity,         M::CardiacMyocardium,   -1, 40.0f, 1918u, 1, {"FJ2423"}},
      {"FJ2424", "FMA11359", "RightAtriumCavity",             R::ChamberCavity,         M::CardiacMyocardium,   -1, 39.0f, 2244u, 1, {"FJ2424"}},
      {"FJ2425", "FMA9465",  "LeftAtriumCavity",              R::ChamberCavity,         M::CardiacMyocardium,    1, 39.0f, 1064u, 1, {"FJ2425"}},

      // --- Papillary Muscles (4 heads anchoring mitral & tricuspid chordae tendineae) ---
      {"FJ2418", "FMA7265",  "LV_AnterolateralPapillary",     R::PapillaryMuscle,       M::CardiacMyocardium,    1, 46.0f,  816u, 1, {"FJ2418"}},
      {"FJ2419", "FMA7260",  "RV_AnteriorPapillary",          R::PapillaryMuscle,       M::CardiacMyocardium,   -1, 46.0f,  882u, 1, {"FJ2419"}},
      {"FJ2430", "FMA7261",  "RV_PosteriorPapillary",         R::PapillaryMuscle,       M::CardiacMyocardium,   -1, 46.0f,  692u, 1, {"FJ2430"}},
      {"FJ2437", "FMA7262",  "RV_SeptalPapillary",            R::PapillaryMuscle,       M::CardiacMyocardium,    0, 46.0f,  844u, 1, {"FJ2437"}},

      // --- All 4 Cardiac Valves (11 individual cusps/leaflets) ---
      {"FJ2435", "FMA7253",  "AorticValve_AnteriorCusp",      R::AorticValveCusp,       M::CardiacValveLeaflet,  0, 58.0f,  920u, 1, {"FJ2435"}},
      {"FJ2426", "FMA7254",  "AorticValve_LeftPosteriorCusp", R::AorticValveCusp,       M::CardiacValveLeaflet,  1, 58.0f,  914u, 1, {"FJ2426"}},
      {"FJ2431", "FMA7252",  "AorticValve_RightPosteriorCusp",R::AorticValveCusp,       M::CardiacValveLeaflet, -1, 58.0f,  316u, 1, {"FJ2431"}},
      {"FJ2417", "FMA7247",  "PulmonaryValve_LeftAntCusp",    R::PulmonaryValveCusp,    M::CardiacValveLeaflet,  1, 58.0f, 1272u, 1, {"FJ2417"}},
      {"FJ2434", "FMA7249",  "PulmonaryValve_RightAntCusp",   R::PulmonaryValveCusp,    M::CardiacValveLeaflet, -1, 58.0f, 1370u, 1, {"FJ2434"}},
      {"FJ2427", "FMA7250",  "PulmonaryValve_PosteriorCusp",  R::PulmonaryValveCusp,    M::CardiacValveLeaflet,  0, 58.0f,  996u, 1, {"FJ2427"}},
      {"FJ2420", "FMA7242",  "MitralValve_AnteriorLeaflet",   R::MitralValveLeaflet,    M::CardiacValveLeaflet,  1, 58.0f, 1800u, 1, {"FJ2420"}},
      {"FJ2432", "FMA7243",  "MitralValve_PosteriorLeaflet",  R::MitralValveLeaflet,    M::CardiacValveLeaflet,  1, 58.0f, 1500u, 1, {"FJ2432"}},
      {"FJ2421", "FMA7238",  "TricuspidValve_AnteriorLeaflet",R::TricuspidValveLeaflet, M::CardiacValveLeaflet, -1, 58.0f, 1800u, 1, {"FJ2421"}},
      {"FJ2433", "FMA7239",  "TricuspidValve_PosteriorLeaflet",R::TricuspidValveLeaflet,M::CardiacValveLeaflet, -1, 58.0f, 1500u, 1, {"FJ2433"}},
      {"FJ2436", "FMA7240",  "TricuspidValve_SeptalLeaflet",  R::TricuspidValveLeaflet, M::CardiacValveLeaflet,  0, 58.0f, 1500u, 1, {"FJ2436"}},

      // --- Epicardial Coronary Arterial & Venous Trees (per-branch preserved, zero collapsed twigs!) ---
      {"COR_LCA", "FMA3855", "LeftCoronaryArteryTree",        R::CoronaryArtery,        M::SystemicArtery,       1, 42.0f, 8000u, 0, kLeftCoronaryFjs},
      {"COR_RCA", "FMA3802", "RightCoronaryArteryTree",       R::CoronaryArtery,        M::SystemicArtery,      -1, 42.0f, 8000u, 0, kRightCoronaryFjs},
      {"COR_VEN", "FMA4706", "CoronarySinusAndCardiacVeins",  R::CoronaryVein,          M::SystemicVein,         0, 38.0f, 7500u, 0, kCoronaryVeinFjs},

      // --- Systemic Great Arteries (Unified seamless Thoracic Aorta + Arch Branches; ZERO inter-segment rings!) ---
      {"THOR_AO","FMA3734",  "ThoracicAorta",                 R::SystemicGreatArtery,   M::SystemicArtery,       0, 44.0f, 3400u, 2, {"FJ3413", "FJ3411", "FJ1931"}},
      {"FJ3417", "FMA3932",  "BrachiocephalicTrunk",          R::SystemicGreatArtery,   M::SystemicArtery,      -1, 42.0f,  600u, 1, {"FJ3417"}},
      {"FJ3483", "FMA4058",  "LeftCommonCarotidArtery",       R::SystemicGreatArtery,   M::SystemicArtery,       1, 42.0f,  500u, 1, {"FJ3483"}},
      {"FJ3564", "FMA3941",  "RightCommonCarotidArtery",      R::SystemicGreatArtery,   M::SystemicArtery,      -1, 42.0f,  884u, 1, {"FJ3564"}},
      {"FJ3479", "FMA4694",  "LeftSubclavianArtery",          R::SystemicGreatArtery,   M::SystemicArtery,       1, 42.0f,  646u, 1, {"FJ3479"}},
      {"FJ3579", "FMA3953",  "RightSubclavianArtery",         R::SystemicGreatArtery,   M::SystemicArtery,      -1, 42.0f,  452u, 1, {"FJ3579"}},

      // --- Pulmonary Arteries (deoxygenated dark violet-blue!) ---
      {"FJ2966", "FMA8612",  "PulmonaryTrunk",                R::PulmonaryGreatArtery,  M::PulmonaryArtery,      0, 41.0f, 1302u, 2, {"FJ2966"}},
      {"FJ2924", "FMA50873", "LeftPulmonaryArtery",           R::PulmonaryGreatArtery,  M::PulmonaryArtery,      1, 41.0f, 2400u, 1, {"FJ2924"}},
      {"FJ3019", "FMA50872", "RightPulmonaryArtery",          R::PulmonaryGreatArtery,  M::PulmonaryArtery,     -1, 41.0f,  678u, 1, {"FJ3019"}},

      // --- Pulmonary Veins (oxygenated arterial crimson returning to Left Atrium!) ---
      {"PV_LS",  "FMA49916", "LeftSuperiorPulmonaryVein",     R::PulmonaryGreatVein,    M::SystemicArtery,       1, 42.0f,  900u, 1, {"FJ2925", "FJ2933"}},
      {"PV_LI",  "FMA49913", "LeftInferiorPulmonaryVein",     R::PulmonaryGreatVein,    M::SystemicArtery,       1, 42.0f, 1200u, 1, {"FJ2944", "FJ2950", "FJ2955"}},
      {"FJ3020", "FMA49914", "RightSuperiorPulmonaryVein",    R::PulmonaryGreatVein,    M::SystemicArtery,      -1, 42.0f,  400u, 1, {"FJ3020"}},
      {"FJ3040", "FMA49911", "RightInferiorPulmonaryVein",    R::PulmonaryGreatVein,    M::SystemicArtery,      -1, 42.0f,  300u, 1, {"FJ3040"}},

      // --- Systemic Great Veins (Thoracic Venae Cavae, Brachiocephalic, Azygos, Hemiazygos) ---
      {"FJ3645", "FMA4720",  "SuperiorVenaCava",              R::SystemicGreatVein,     M::SystemicVein,        -1, 39.0f,  600u, 2, {"FJ3645"}},
      {"FJ3441", "FMA10951", "InferiorVenaCavaThoracic",      R::SystemicGreatVein,     M::SystemicVein,        -1, 39.0f, 1410u, 2, {"FJ3441"}},
      {"FJ3482", "FMA4761",  "LeftBrachiocephalicVein",       R::SystemicGreatVein,     M::SystemicVein,         1, 38.0f,  748u, 1, {"FJ3482"}},
      {"FJ3583", "FMA4751",  "RightBrachiocephalicVein",      R::SystemicGreatVein,     M::SystemicVein,        -1, 38.0f,  546u, 1, {"FJ3583"}},
      {"FJ3416", "FMA4838",  "AzygosVein",                    R::SystemicGreatVein,     M::SystemicVein,        -1, 38.0f, 3400u, 1, {"FJ3416"}},
      {"FJ3434", "FMA4944",  "HemiazygosVein",                R::SystemicGreatVein,     M::SystemicVein,         1, 38.0f, 1600u, 1, {"FJ3434"}},
  };

  // Precompute heart anatomical frame (centroid, base, apex) from F23-warped BiventricularMyocardium
  D3 heart_ctr_f23{0.025, 0.345, 0.040};
  D3 heart_ctr_m25{0.026, 0.360, 0.042};
  D3 heart_ctr_f85{0.025, 0.320, 0.036};
  D3 heart_apex_f23{0.070, 0.295, 0.085};
  D3 heart_base_f23{0.005, 0.385, 0.015};
  D3 heart_axis_f23 = norm3(heart_apex_f23 - heart_base_f23);
  SurfaceGrid epicardium_f23, epicardium_m25, epicardium_f85;

  {
    TriMesh myo;
    if (load_bp3d_obj(obj_dir / "FJ2428.obj", myo)) {
      D3 sf{}, sm{}, sa{};
      double best_apex = -1e9, best_base = 1e9;
      for (const auto& v : myo.verts) {
        const D3 pf = tps_f23.eval(v);
        const D3 pm = tps_m25.eval(v);
        const D3 pa = tps_f85.eval(v);
        sf = sf + pf; sm = sm + pm; sa = sa + pa;
        const double sc_ap = pf.x * 0.72 - pf.y * 0.75 + pf.z * 0.55;
        if (sc_ap > best_apex) { best_apex = sc_ap; heart_apex_f23 = pf; }
        if (sc_ap < best_base) { best_base = sc_ap; heart_base_f23 = pf; }
      }
      const double inv = 1.0 / static_cast<double>(myo.verts.size());
      heart_ctr_f23 = sf * inv;
      heart_ctr_m25 = sm * inv;
      heart_ctr_f85 = sa * inv;
      heart_axis_f23 = norm3(heart_apex_f23 - heart_base_f23);
    }
  }
  std::printf("[organ_builder] Heart F23 ctr=(%+.3f,%+.3f,%+.3f) apex=(%+.3f,%+.3f,%+.3f) base=(%+.3f,%+.3f,%+.3f)\n",
              heart_ctr_f23.x, heart_ctr_f23.y, heart_ctr_f23.z,
              heart_apex_f23.x, heart_apex_f23.y, heart_apex_f23.z,
              heart_base_f23.x, heart_base_f23.y, heart_base_f23.z);

  // Analytical 3D Wiggers cardiac contraction / Windkessel pulse vector field at any F23 point!
  auto eval_vent_systole_delta = [&](const D3& p) -> D3 {
    const D3 rel = p - heart_base_f23;
    const double along = dot3(rel, heart_axis_f23);
    const double axis_len = std::max(0.06, len3(heart_apex_f23 - heart_base_f23));
    const double u_ap = std::clamp(along / axis_len, 0.0, 1.0);
    const D3 on_ax = heart_base_f23 + heart_axis_f23 * along;
    const D3 rad_v = p - on_ax;
    const double rad_l = len3(rad_v);
    // Inward radial systolic wall contraction (~12.5%, stronger at mid-ventricle/LV, gentle at fibrous base)
    const double rad_shrink = -(0.075 + 0.065 * std::sin(kPi * std::clamp(u_ap * 0.92 + 0.06, 0.0, 1.0)));
    // MAPSE/TAPSE basal descent toward apex (~9 mm at base, 0 mm at stationary apex!)
    const D3 base_descent = heart_axis_f23 * (0.0085 * (1.0 - u_ap));
    // Authentic ventricular wringing torsion (~8 deg opposing twist between base & apex)
    const double twist_rad = (u_ap - 0.35) * (8.5 * kPi / 180.0);
    const D3 tang = (rad_l > 1e-5) ? cross3(heart_axis_f23, rad_v) * twist_rad : D3{};
    return rad_v * rad_shrink + base_descent + tang;
  };

  std::vector<bs::anatomy::OrganAtlasStructure> built;
  built.reserve(specs.size());
  size_t total_tris_out = 0u;
  size_t total_bone_pushes = 0u;

  for (const auto& sp : specs) {
    TriMesh raw;
    const bool is_cor = (sp.role == R::CoronaryArtery || sp.role == R::CoronaryVein);
    for (const auto& fj : sp.fj_ids) {
      TriMesh part;
      if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
      // Seamless ThoracicAorta junction:
      // 1) FJ3413 (Ascending) <-> FJ3411 (Arch) at z=1281.9 mm: strip internal flat end-caps & tuck +1.8 mm.
      // 2) FJ1931 (Descending) <-> FJ3411 (Arch): clip protruding posterior upper cuff above z=1283.5 mm!
      if (sp.name == "ThoracicAorta") {
        if (fj == "FJ3413" || fj == "FJ3411") {
          strip_flat_cap_at_y(part, 1.2819, 0.0006);
          if (fj == "FJ3413") {
            for (auto& v : part.verts) {
              if (v.y > 1.278) v.y += 0.0018 * std::clamp((v.y - 1.278) / 0.0039, 0.0, 1.0);
            }
          }
        } else if (fj == "FJ1931") {
          clip_mesh_below_y(part, 1.2835);
        }
      }
      if (is_cor) {
        // Preserve every coronary twig cleanly while gently bounding large trunks!
        const size_t cap = (part.tris.size() > 1200u) ? 1100u : ((part.tris.size() > 360u) ? 280u : part.tris.size());
        if (part.tris.size() > cap) simplify_qem(part, cap);
      }
      append_mesh(raw, part);
    }
    // Cleanly terminate inferior thoracic great vessels at the diaphragmatic hiatus (T8-T10 level, y=1.148 m),
    // eliminating infradiaphragmatic abdominal tails (IVC retrohepatic shaft & hanging Hemiazygos ribbon)!
    if (sp.name == "ThoracicAorta" || sp.name == "InferiorVenaCavaThoracic" ||
        sp.name == "AzygosVein" || sp.name == "HemiazygosVein") {
      clip_mesh_above_y(raw, 1.150, true);
    }
    if (raw.verts.empty() || raw.tris.empty()) {
      std::fprintf(stderr, "[organ_builder] WARNING: skipped empty %s (%s)\n", sp.name.c_str(), sp.key.c_str());
      continue;
    }
    if (!is_cor) {
      if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
      else weld_duplicate_verts(raw, 1e-5);
      if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.30, -0.31);
    }

    const size_t nv = raw.verts.size();
    std::vector<D3> pf(nv), pm(nv), pa(nv);
    for (size_t i = 0; i < nv; ++i) {
      pf[i] = tps_f23.eval(raw.verts[i]);
      pm[i] = tps_m25.eval(raw.verts[i]);
      pa[i] = tps_f85.eval(raw.verts[i]);
    }

    // Clinical adult Cardiothoracic Ratio (CTR) calibration around live mediastinal heart center:
    //   - BP3D source donor is an adult male -> normalize F23 heart to CTR ~0.465 (0.86x), M25 to CTR ~0.475 (0.87x),
    //     F85 to mild senescent concentric widening CTR ~0.485 (0.89x). Smoothly blend great-vessel roots within 75 mm
    //     of heart center so Aorta/Pulmonary/SVC/IVC/Pulmonary-Vein junctions stay 100% seamless!
    auto apply_ctr_scale = [](std::vector<D3>& pts, const D3& hctr, double sc, bool is_heart) {
      for (auto& p : pts) {
        const D3 d = p - hctr;
        const double dist = len3(d);
        const double w = is_heart ? 1.0 : std::clamp(1.0 - (dist - 0.035) / 0.065, 0.0, 1.0);
        const double eff_sc = 1.0 + (sc - 1.0) * w;
        p = hctr + d * eff_sc;
      }
    };
    const bool is_heart_body =
        (sp.role == R::VentricularMyocardium || sp.role == R::AtrialWall ||
         sp.role == R::ChamberCavity || sp.role == R::PapillaryMuscle ||
         sp.role == R::AorticValveCusp || sp.role == R::PulmonaryValveCusp ||
         sp.role == R::MitralValveLeaflet || sp.role == R::TricuspidValveLeaflet ||
         sp.role == R::CoronaryArtery || sp.role == R::CoronaryVein);
    apply_ctr_scale(pf, heart_ctr_f23, 0.855, is_heart_body);
    apply_ctr_scale(pm, heart_ctr_m25, 0.865, is_heart_body);
    apply_ctr_scale(pa, heart_ctr_f85, 0.885, is_heart_body);
    if (sp.name == "ThoracicAorta") {
      // Gently dilate the upper aortic arch & ascending aorta for 85y senescent aortic unfolding
      D3 ca{};
      size_t n_arch = 0u;
      for (const auto& p : pa) {
        if (p.y > heart_ctr_f85.y + 0.015) { ca = ca + p; ++n_arch; }
      }
      if (n_arch > 0u) {
        ca = ca * (1.0 / static_cast<double>(n_arch));
        for (size_t i = 0; i < nv; ++i) {
          const double w = std::clamp((pa[i].y - (heart_ctr_f85.y + 0.005)) / 0.045, 0.0, 1.0);
          pa[i] = ca + (pa[i] - ca) * (1.0 + 0.060 * w);
        }
      }
    }
    // Seamlessly seat SVC inferior cuff & IVC superior cuff slightly into Right Atrium roof/floor (ZERO gap!)
    if (sp.name == "SuperiorVenaCava" || sp.name == "InferiorVenaCavaThoracic") {
      auto seat_cuff = [&](std::vector<D3>& pts, bool pull_down) {
        double ymn = 1e9, ymx = -1e9;
        for (const auto& p : pts) { ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y); }
        const double span = std::max(0.015, ymx - ymn);
        for (auto& p : pts) {
          const double u = pull_down ? std::clamp(1.0 - (p.y - ymn) / (span * 0.45), 0.0, 1.0)
                                     : std::clamp(1.0 - (ymx - p.y) / (span * 0.45), 0.0, 1.0);
          p.y += (pull_down ? -0.0055 : +0.0055) * u * u;
        }
      };
      const bool down = (sp.name == "SuperiorVenaCava");
      seat_cuff(pf, down); seat_cuff(pm, down); seat_cuff(pa, down);
    }

    // Record epicardial myocardium surface grid (FJ2428 + Atria) so epicardial coronaries adhere cleanly!
    if (sp.name == "BiventricularMyocardium" || sp.name == "RightAtriumWall" || sp.name == "LeftAtriumWall") {
      TriMesh mf{pf, raw.tris}, mm{pm, raw.tris}, ma{pa, raw.tris};
      const auto nf = compute_normals(mf);
      const auto nm = compute_normals(mm);
      const auto na = compute_normals(ma);
      for (size_t i = 0; i < nv; ++i) {
        epicardium_f23.add(pf[i], nf[i]);
        epicardium_m25.add(pm[i], nm[i]);
        epicardium_f85.add(pa[i], na[i]);
      }
    }

    // Tube-preserving epicardial coronary relief lift:
    // Computes required outward shift along epicardial normal and diffuses it smoothly across the local
    // cylindrical tube cross-section so coronary arteries & veins remain 100% ROUND and sit +0.9 mm proud
    // on top of the myocardium with ZERO flat triangle z-fighting specks! (Deep septal perforators untouched!)
    if (is_cor && !epicardium_f23.samples.empty()) {
      std::vector<std::vector<uint32_t>> cadj(nv);
      for (const auto& t : raw.tris) {
        for (int k = 0; k < 3; ++k) {
          const uint32_t a = t[k], b = t[(k + 1) % 3];
          cadj[a].push_back(b); cadj[b].push_back(a);
        }
      }
      auto lift_cor_tubes = [&](std::vector<D3>& pts, const SurfaceGrid& epi) {
        std::vector<D3> lift(nv, {0.0, 0.0, 0.0});
        for (size_t i = 0; i < nv; ++i) {
          D3 ep{}, en{};
          double ed = 0.0;
          if (epi.nearest(pts[i], 0.0075, ep, en, ed)) {
            const double sd = dot3(pts[i] - ep, en);
            // Only lift epicardial vessels (not deep septal perforators buried > 4.2 mm inside septum!)
            if (sd > -0.0042 && sd < 0.0014) {
              const double req = 0.0015 - sd;
              lift[i] = en * std::min(0.0042, req);
            }
          }
        }
        // Diffuse lift across tube ring neighbors (taking max-preserving blend so the whole round tube rises together!)
        std::vector<D3> tmp(nv);
        for (int pass = 0; pass < 6; ++pass) {
          for (size_t i = 0; i < nv; ++i) {
            D3 best = lift[i];
            double bl = len3(best);
            D3 sum = best * 2.0;
            double wt = 2.0;
            for (uint32_t nb : cadj[i]) {
              sum = sum + lift[nb];
              wt += 1.0;
              if (len3(lift[nb]) > bl) { bl = len3(lift[nb]); best = lift[nb]; }
            }
            const D3 avg = sum * (1.0 / wt);
            tmp[i] = (len3(best) > len3(avg)) ? (avg * 0.55 + best * 0.45) : avg;
          }
          lift.swap(tmp);
        }
        for (size_t i = 0; i < nv; ++i) {
          pts[i] = pts[i] + lift[i];
          // Final hard clearance floor so not a single back-face vertex pokes behind the myocardium skin!
          D3 ep{}, en{};
          double ed = 0.0;
          if (epi.nearest(pts[i], 0.006, ep, en, ed)) {
            const double sd = dot3(pts[i] - ep, en);
            if (sd > -0.0038 && sd < 0.00055) {
              pts[i] = ep + en * 0.00055;
            }
          }
        }
      };
      lift_cor_tubes(pf, epicardium_f23);
      lift_cor_tubes(pm, epicardium_m25);
      lift_cor_tubes(pa, epicardium_f85);
    }

    // Thoracic cage cortical clearance (0 vertices piercing Sternum, Ribs, Costal Cartilages, or Vertebrae!)
    const bool is_vessel = (sp.role == R::SystemicGreatArtery || sp.role == R::SystemicGreatVein ||
                            sp.role == R::PulmonaryGreatArtery || sp.role == R::PulmonaryGreatVein);
    const double clr_m = is_vessel ? 0.0030 : 0.0030;
    total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, clr_m, is_vessel);
    total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, clr_m, is_vessel);
    total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, clr_m, is_vessel);

    // Compute F23 normals, volume, baked AO, and 3D physiological cycle delta `d_cycle`
    TriMesh mesh_f23{pf, raw.tris};
    const auto nrm_f23 = compute_normals(mesh_f23);
    const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

    D3 part_ctr{};
    for (const auto& p : pf) part_ctr = part_ctr + p;
    part_ctr = part_ctr * (1.0 / static_cast<double>(nv));

    std::vector<D3> dc(nv);
    for (size_t i = 0; i < nv; ++i) {
      if (sp.role == R::VentricularMyocardium || sp.role == R::PapillaryMuscle ||
          sp.role == R::CoronaryArtery || sp.role == R::CoronaryVein ||
          (sp.role == R::ChamberCavity && (sp.name.find("Ventricle") != std::string::npos))) {
        dc[i] = eval_vent_systole_delta(pf[i]);
      } else if (sp.role == R::AtrialWall ||
                 (sp.role == R::ChamberCavity && sp.name.find("Atrium") != std::string::npos)) {
        // Out-of-phase atrial kick contraction toward chamber center (~-9.5% radial shrink)
        dc[i] = (pf[i] - part_ctr) * -0.095;
      } else if (sp.role == R::SystemicGreatArtery || sp.role == R::PulmonaryGreatArtery) {
        // Windkessel systolic pressure pulse expansion + seamless outflow-root annular descent tracking!
        const double amp = (sp.name == "ThoracicAorta" || sp.name == "PulmonaryTrunk")
                               ? 0.0012
                               : 0.00065;
        D3 base_follow{};
        if (sp.name == "ThoracicAorta" || sp.name == "PulmonaryTrunk") {
          const double d_base = len3(pf[i] - heart_base_f23);
          const double root_w = std::clamp(1.0 - (d_base - 0.015) / 0.045, 0.0, 1.0);
          base_follow = eval_vent_systole_delta(pf[i]) * (root_w * root_w);
        }
        dc[i] = nrm_f23[i] * amp + base_follow;
      } else if (sp.role == R::SystemicGreatVein || sp.role == R::PulmonaryGreatVein) {
        // Gentle venous preload pulse near right/left atrial junctions
        dc[i] = nrm_f23[i] * 0.00045;
      } else {
        // Valves track annular base systolic descent (their leaflet opening rotates dynamically at runtime!)
        dc[i] = heart_axis_f23 * 0.0065;
      }
    }

    // Quantize d_male, d_age, d_cycle cleanly to int16_t
    auto quantize = [](const std::vector<D3>& base, const std::vector<D3>& tgt, bool is_delta,
                       float& out_scale, std::vector<int16_t>& out_q) {
      double mx = 1e-6;
      for (size_t i = 0; i < base.size(); ++i) {
        const D3 d = is_delta ? tgt[i] : (tgt[i] - base[i]);
        mx = std::max({mx, std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
      }
      out_scale = static_cast<float>(mx / 32760.0);
      const double inv_s = 1.0 / std::max(1e-9, static_cast<double>(out_scale));
      out_q.resize(base.size() * 3u);
      for (size_t i = 0; i < base.size(); ++i) {
        const D3 d = is_delta ? tgt[i] : (tgt[i] - base[i]);
        out_q[i * 3u + 0u] = static_cast<int16_t>(std::clamp(std::llround(d.x * inv_s), -32767LL, 32767LL));
        out_q[i * 3u + 1u] = static_cast<int16_t>(std::clamp(std::llround(d.y * inv_s), -32767LL, 32767LL));
        out_q[i * 3u + 2u] = static_cast<int16_t>(std::clamp(std::llround(d.z * inv_s), -32767LL, 32767LL));
      }
    };

    bs::anatomy::OrganAtlasStructure s{};
    s.fj_id = sp.key;
    s.fma_id = sp.fma_id;
    s.name = sp.name;
    s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HeartAndGreatVessels);
    s.role_id = static_cast<uint8_t>(sp.role);
    s.material_kind = static_cast<uint8_t>(sp.mat);
    s.side = sp.side;
    s.hounsfield_units = sp.hu;
    s.volume_cm3_f = static_cast<float>(compute_signed_volume_cm3(mesh_f23));
    s.num_verts = static_cast<uint32_t>(nv);
    s.num_tris = static_cast<uint32_t>(raw.tris.size());

    s.pos_female.resize(nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
      s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
      s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
    }
    quantize(pf, pm, false, s.scale_male, s.d_male);
    quantize(pf, pa, false, s.scale_age, s.d_age);
    quantize(pf, dc, true, s.scale_cycle, s.d_cycle);

    s.mat_id.assign(nv, s.material_kind);
    s.ao = ao_f23;

    // Smooth 2-bone thoracic/lumbar/cervical spine LBS skinning (tracks breathing, twist, bridge, squat!)
    s.joint_id.resize(nv);
    s.joint_id_b.resize(nv);
    s.joint_w_a.resize(nv);
    constexpr uint8_t jLumbar = static_cast<uint8_t>(bs::anatomy::RigJointId::Lumbar);
    constexpr uint8_t jThorax = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
    constexpr uint8_t jCerv   = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
    for (size_t i = 0; i < nv; ++i) {
      const double y = pf[i].y;
      uint8_t ja = jThorax, jb = jThorax;
      double wa = 1.0;
      if (y <= y_l3) {
        ja = jLumbar; jb = jLumbar; wa = 1.0;
      } else if (y < y_t11) {
        const double t = std::clamp((y - y_l3) / std::max(0.02, y_t11 - y_l3), 0.0, 1.0);
        ja = jLumbar; jb = jThorax; wa = 1.0 - t;
      } else if (y < y_t1) {
        ja = jThorax; jb = jThorax; wa = 1.0;
      } else if (y < y_c5) {
        const double t = std::clamp((y - y_t1) / std::max(0.02, y_c5 - y_t1), 0.0, 1.0);
        ja = jThorax; jb = jCerv; wa = 1.0 - t;
      } else {
        ja = jCerv; jb = jCerv; wa = 1.0;
      }
      s.joint_id[i] = ja;
      s.joint_id_b[i] = jb;
      s.joint_w_a[i] = static_cast<uint8_t>(std::clamp(std::lround(wa * 255.0), 0L, 255L));
    }

    s.indices.resize(raw.tris.size() * 3u);
    for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
      s.indices[ti * 3u + 0u] = raw.tris[ti][0];
      s.indices[ti * 3u + 1u] = raw.tris[ti][1];
      s.indices[ti * 3u + 2u] = raw.tris[ti][2];
    }

    total_tris_out += raw.tris.size();
    std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%5.1f cm3\n",
                built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                s.num_verts, s.num_tris, s.volume_cm3_f);
    built.push_back(std::move(s));
  }

  // 4. Write binary BORG0001 atlas
  std::filesystem::create_directories(out_path.parent_path());
  std::ofstream out(out_path, std::ios::binary);
  if (!out.is_open()) {
    std::fprintf(stderr, "[organ_builder] Failed to open output: %s\n", out_path.string().c_str());
    return 1;
  }
  // Compute exact reference mediastinum anchor (`lerp(T5..T8, Sternum, 0.54)`) matching runtime `measure_live_thorax`
  // so `FullSkeleton206` gets ZERO artificial shift while isolated `ThoracicCage` tracks exact rigid translation!
  auto calc_ref_med = [](const bs::anatomy::ProceduralSkeleton& sk) -> std::array<float, 3> {
    D3 st{}, sp{};
    size_t nst = 0u, nsp = 0u;
    for (const auto& pt : sk.parts) {
      const size_t nv_p = pt.positions.size() / 3u;
      if (pt.name == "Sternum") {
        for (size_t i = 0; i < nv_p; ++i) { st = st + D3{pt.positions[i*3u], pt.positions[i*3u+1u], pt.positions[i*3u+2u]}; ++nst; }
      } else if (pt.name == "T5" || pt.name == "T6" || pt.name == "T7" || pt.name == "T8") {
        for (size_t i = 0; i < nv_p; ++i) { sp = sp + D3{pt.positions[i*3u], pt.positions[i*3u+1u], pt.positions[i*3u+2u]}; ++nsp; }
      }
    }
    if (nst == 0u || nsp == 0u) return {0.0f, 1.32f, 0.02f};
    const D3 sc = st * (1.0 / static_cast<double>(nst));
    const D3 tc = sp * (1.0 / static_cast<double>(nsp));
    const D3 m = tc + (sc - tc) * 0.54;
    return {static_cast<float>(m.x), static_cast<float>(m.y), static_cast<float>(m.z)};
  };
  const auto ref_med_f23 = calc_ref_med(sk_f23);
  const auto ref_med_m25 = calc_ref_med(sk_m25);
  const auto ref_med_f85 = calc_ref_med(sk_f85);

  const char magic[8] = {'B', 'O', 'R', 'G', '0', '0', '0', '1'};
  out.write(magic, 8);
  const uint32_t version = 2u;
  const uint32_t count = static_cast<uint32_t>(built.size());
  write_pod(out, version);
  write_pod(out, count);
  const float fh = 1.74f, mh = 1.78f, ay = 23.0f, ao_y = 85.0f;
  write_pod(out, fh); write_pod(out, mh); write_pod(out, ay); write_pod(out, ao_y);
  out.write(reinterpret_cast<const char*>(ref_med_f23.data()), sizeof(ref_med_f23));
  out.write(reinterpret_cast<const char*>(ref_med_m25.data()), sizeof(ref_med_m25));
  out.write(reinterpret_cast<const char*>(ref_med_f85.data()), sizeof(ref_med_f85));
  const std::string attr =
      "BodyParts3D 4.0 (c) The Database Center for Life Science (CC-BY-4.0) TPS-registered onto OpenSkeleton CT SSM (CC-BY-4.0)";
  write_str(out, attr);

  for (const auto& s : built) {
    write_str(out, s.fj_id);
    write_str(out, s.fma_id);
    write_str(out, s.name);
    write_pod(out, s.wave_id);
    write_pod(out, s.role_id);
    write_pod(out, s.material_kind);
    write_pod(out, s.side);
    write_pod(out, s.scale_male);
    write_pod(out, s.scale_age);
    write_pod(out, s.scale_cycle);
    write_pod(out, s.hounsfield_units);
    write_pod(out, s.volume_cm3_f);
    write_pod(out, s.num_verts);
    write_pod(out, s.num_tris);
    out.write(reinterpret_cast<const char*>(s.pos_female.data()),
              static_cast<std::streamsize>(s.pos_female.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(s.d_male.data()),
              static_cast<std::streamsize>(s.d_male.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_age.data()),
              static_cast<std::streamsize>(s.d_age.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_cycle.data()),
              static_cast<std::streamsize>(s.d_cycle.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.mat_id.data()),
              static_cast<std::streamsize>(s.mat_id.size()));
    out.write(reinterpret_cast<const char*>(s.ao.data()),
              static_cast<std::streamsize>(s.ao.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id.data()),
              static_cast<std::streamsize>(s.joint_id.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id_b.data()),
              static_cast<std::streamsize>(s.joint_id_b.size()));
    out.write(reinterpret_cast<const char*>(s.joint_w_a.data()),
              static_cast<std::streamsize>(s.joint_w_a.size()));
    out.write(reinterpret_cast<const char*>(s.indices.data()),
              static_cast<std::streamsize>(s.indices.size() * sizeof(uint32_t)));
  }
  out.close();

  const double mib = static_cast<double>(std::filesystem::file_size(out_path)) / (1024.0 * 1024.0);
  std::printf("[organ_builder] Wrote %s: %zu Wave-1 cardiac structures, %zu tris, bone_pushes=%zu (%.2f MiB)\n",
              out_path.string().c_str(), built.size(), total_tris_out, total_bone_pushes, mib);
  return 0;
}
