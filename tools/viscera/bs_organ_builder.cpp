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
        pt.name == "Sternum" || pt.name.rfind("CostalCartilage", 0) == 0 ||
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

  // ================================================================================================
  // 3B. Phase 4 Wave 2: Clinical Respiratory System (Larynx, C-Ringed Trachea, 19-Segment Bronchial
  //     Tree, 5-Lobe Pleural-Cavity Lungs w/ Crisp Oblique/Horizontal Fissures, & MRI Diaphragm)
  // ================================================================================================
  {
    using RR = bs::anatomy::RespiratoryStructureRole;
    std::printf("[organ_builder] Building Phase 4 Wave 2 Respiratory System...\n");

    // Fit F23 -> M25 and F23 -> F85 thoracic TPS for 100% morph=1 lung lobe & airway transfer
    Tps3D tps_f23_to_m25, tps_f23_to_f85;
    const bool has_f23_tps =
        tps_f23_to_m25.fit(tf_lm, tm_lm, 3.5e-3) &&
        tps_f23_to_f85.fit(tf_lm, ta_lm, 3.5e-3);
    if (!has_f23_tps) {
      std::fprintf(stderr, "[organ_builder] WARNING: F23->M25/F85 TPS fit failed; falling back to identity.\n");
    }

    auto quantize_w2 = [](const std::vector<D3>& base, const std::vector<D3>& tgt, bool is_delta,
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

    auto assign_spine_skin = [&](const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s) {
      const size_t nv = pf.size();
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
    };

    // Helper: fetch deduplicated FJ list for a partof FMA (excluding main bronchi/trachea duplicates)
    auto get_fma_fjs = [&](const std::string& fma, const std::unordered_set<std::string>& excl) {
      std::vector<std::string> res;
      std::unordered_set<std::string> seen;
      auto it = fma_to_els.find(fma);
      if (it == fma_to_els.end()) return res;
      for (const auto& fj : it->second) {
        if (excl.count(fj) || !seen.insert(fj).second) continue;
        if (std::filesystem::exists(obj_dir / (fj + ".obj"))) res.push_back(fj);
      }
      std::sort(res.begin(), res.end());
      return res;
    };

    // 1. Build Clinical MRI Thoracic Diaphragm (FJ3131) FIRST so lungs sit above & liver/spleen sit below its dome!
    std::vector<D3> diaph_pf, diaph_pm, diaph_pa;
    D3 diaph_ctr_f23{0.0, 0.255, 0.015};
    double diaph_top_r = 0.290, diaph_top_l = 0.275, diaph_top_c = 0.282;
    {
      TriMesh raw;
      if (load_bp3d_obj(obj_dir / "FJ3131.obj", raw)) {
        // Clip inferior lumbar crura tails cleanly at L2-L3 bottom so thoracic/diaphragm dome stays crisp
        if (raw.tris.size() > 7400u) simplify_qem(raw, 7400u);
        else weld_duplicate_verts(raw, 1e-5);
        taubin_smooth(raw, 1, 0.28, -0.29);
        const size_t nv = raw.verts.size();
        std::vector<D3> pf(nv), pm(nv), pa(nv);
        for (size_t i = 0; i < nv; ++i) {
          pf[i] = tps_f23.eval(raw.verts[i]);
          pm[i] = tps_m25.eval(raw.verts[i]);
          pa[i] = tps_f85.eval(raw.verts[i]);
        }
        // Gentle clearance against thoracic vertebrae & lower ribs
        total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0022, false);
        total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0022, false);
        total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0022, false);

        diaph_pf = pf;
        diaph_pm = pm;
        diaph_pa = pa;
        D3 sc{};
        double y_mn = 1e9, y_mx = -1e9;
        diaph_top_r = -1e9; diaph_top_l = -1e9; diaph_top_c = -1e9;
        for (const auto& p : pf) {
          sc = sc + p;
          y_mn = std::min(y_mn, p.y);
          y_mx = std::max(y_mx, p.y);
          if (p.x < -0.035) diaph_top_r = std::max(diaph_top_r, p.y);
          else if (p.x > 0.035) diaph_top_l = std::max(diaph_top_l, p.y);
          else diaph_top_c = std::max(diaph_top_c, p.y);
        }
        diaph_ctr_f23 = sc * (1.0 / static_cast<double>(nv));
        std::printf("[organ_builder] Diaphragm F23 domes: R=%.3fm, C=%.3fm, L=%.3fm (R-L=%.1f mm)\n",
                    diaph_top_r, diaph_top_c, diaph_top_l, (diaph_top_r - diaph_top_l) * 1000.0);

        TriMesh mesh_f23{pf, raw.tris};
        const auto nrm_f23 = compute_normals(mesh_f23);
        const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

        // Encode smooth per-vertex Trefoil Central Tendon MTJ blend (`114..134` -> `vMat=111, vCartBlend=0..1`)
        // so crimson radial diaphragm muscle fibers feather smoothly into mother-of-pearl central tendon with ZERO sawteeth!
        std::vector<uint8_t> mat_v(nv, static_cast<uint8_t>(114u));
        const double z_tend_ctr = diaph_ctr_f23.z + 0.020;
        for (size_t i = 0; i < nv; ++i) {
          const D3& p = pf[i];
          const double rel_y = (p.y - y_mn) / std::max(0.05, y_mx - y_mn);
          const double dx = p.x - diaph_ctr_f23.x;
          const double dz = p.z - z_tend_ctr;
          // Three smooth cloverleaf ellipses: anterior central leaflet + right & left dome leaflets
          const double e_ant = std::sqrt((dx * dx) / (0.046 * 0.046) + ((dz - 0.022) * (dz - 0.022)) / (0.032 * 0.032));
          const double e_r   = std::sqrt(((dx + 0.050) * (dx + 0.050)) / (0.044 * 0.044) + ((dz + 0.006) * (dz + 0.006)) / (0.032 * 0.032));
          const double e_l   = std::sqrt(((dx - 0.048) * (dx - 0.048)) / (0.042 * 0.042) + ((dz + 0.006) * (dz + 0.006)) / (0.030 * 0.030));
          const double e_min = std::min({e_ant, e_r, e_l});
          const double w_y = std::clamp((rel_y - 0.66) / 0.14, 0.0, 1.0);
          const double w_e = std::clamp((1.12 - e_min) / 0.34, 0.0, 1.0);
          const double t_tend = w_y * w_e;
          mat_v[i] = static_cast<uint8_t>(114u + std::clamp<long>(std::lround(t_tend * 20.0), 0L, 20L));
        }

        // Authentic tidal inspiratory descent (`d_cycle`): domes descend 18 mm R / 16 mm L, costal rim & crura stay anchored!
        std::vector<D3> dc(nv);
        for (size_t i = 0; i < nv; ++i) {
          const double rel_y = std::clamp((pf[i].y - (y_mn + 0.04)) / std::max(0.05, y_mx - y_mn - 0.04), 0.0, 1.0);
          const double r_lat = std::sqrt(pf[i].x * pf[i].x * 0.65 + (pf[i].z - diaph_ctr_f23.z) * (pf[i].z - diaph_ctr_f23.z));
          const double rim_pin = std::clamp(1.0 - (r_lat - 0.075) / 0.055, 0.10, 1.0);
          const double w = rel_y * rel_y * rim_pin;
          const double descent_m = (pf[i].x < 0.0) ? -0.0185 : -0.0165;
          dc[i] = {pf[i].x * 0.035 * w, descent_m * w, 0.0035 * w};
        }

        bs::anatomy::OrganAtlasStructure s{};
        s.fj_id = "FJ3131";
        s.fma_id = "FMA13295";
        s.name = "ThoracicDiaphragm";
        s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LungsAndAirway);
        s.role_id = static_cast<uint8_t>(RR::ThoracicDiaphragm);
        s.material_kind = static_cast<uint8_t>(M::DiaphragmMuscle);
        s.side = 0;
        s.hounsfield_units = 52.0f;
        s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
        s.num_verts = static_cast<uint32_t>(nv);
        s.num_tris = static_cast<uint32_t>(raw.tris.size());
        s.pos_female.resize(nv * 3u);
        for (size_t i = 0; i < nv; ++i) {
          s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
          s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
          s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
        }
        quantize_w2(pf, pm, false, s.scale_male, s.d_male);
        quantize_w2(pf, pa, false, s.scale_age, s.d_age);
        quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
        s.mat_id = std::move(mat_v);
        s.ao = ao_f23;
        assign_spine_skin(pf, s);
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
    }

    // 2. Build Larynx Cartilages, C-Ringed Trachea, Carina & Main/Lobar/Segmental Bronchial Tree
    struct RespAirwaySpec {
      std::string key;
      std::string fma_id;
      std::string name;
      RR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      bool sculpt_c_rings;
      std::vector<std::string> fj_ids;
    };
    const std::unordered_set<std::string> kMainAirwayExcl = {"FJ2541", "FJ2539", "FJ2450"};
    const std::vector<RespAirwaySpec> airway_specs = {
        {"FJ2808", "FMA55099", "Larynx_ThyroidCartilage",   RR::LarynxCartilage,     M::LaryngealCartilage, 0, 98.0f, 1600u, 1, false, {"FJ2808"}},
        {"FJ2769", "FMA9615",  "Larynx_CricoidCartilage",   RR::LarynxCartilage,     M::LaryngealCartilage, 0, 96.0f, 1100u, 1, false, {"FJ2769"}},
        {"FJ2770", "FMA55130", "Larynx_Epiglottis",         RR::LarynxCartilage,     M::LaryngealCartilage, 0, 72.0f, 1200u, 1, false, {"FJ2770"}},
        {"ARYT_LR","FMA55109", "Larynx_Arytenoids",         RR::LarynxCartilage,     M::LaryngealCartilage, 0, 88.0f,  700u, 1, false, {"FJ2775", "FJ2792"}},
        {"FJ2541", "FMA7394",  "Trachea",                   RR::Trachea,             M::TrachealCartilage,  0, 68.0f, 4600u, 1, true,  {"FJ2541"}},
        {"FJ2539", "FMA7395",  "RightMainBronchus",         RR::MainBronchus,        M::BronchialWall,     -1, 45.0f, 2200u, 1, true,  {"FJ2539"}},
        {"FJ2450", "FMA7396",  "LeftMainBronchus",          RR::MainBronchus,        M::BronchialWall,      1, 45.0f, 2200u, 1, true,  {"FJ2450"}},
        {"BR_RU",  "FMA31744", "Bronchi_RightUpperLobe",    RR::LobarSegmentalBronchi, M::BronchialWall,   -1, 35.0f, 4400u, 0, false, get_fma_fjs("FMA31744", kMainAirwayExcl)},
        {"BR_RM",  "FMA31741", "Bronchi_RightMiddleLobe",   RR::LobarSegmentalBronchi, M::BronchialWall,   -1, 35.0f, 2200u, 0, false, get_fma_fjs("FMA31741", kMainAirwayExcl)},
        {"BR_RL",  "FMA31747", "Bronchi_RightLowerLobe",    RR::LobarSegmentalBronchi, M::BronchialWall,   -1, 35.0f, 4800u, 0, false, get_fma_fjs("FMA31747", kMainAirwayExcl)},
        {"BR_LU",  "FMA31746", "Bronchi_LeftUpperLobe",     RR::LobarSegmentalBronchi, M::BronchialWall,    1, 35.0f, 3600u, 0, false, get_fma_fjs("FMA31746", kMainAirwayExcl)},
        {"BR_LL",  "FMA31748", "Bronchi_LeftLowerLobe",     RR::LobarSegmentalBronchi, M::BronchialWall,    1, 35.0f, 4200u, 0, false, get_fma_fjs("FMA31748", kMainAirwayExcl)},
    };

    // Store F23-warped segmental bronchial clouds per lobe (for exact fissure optimization + enclosure verification!)
    // and trachea surface points (for medial cupola clearance)
    std::array<std::vector<D3>, 5> lobe_bronch_pts_f23;  // 0=RU, 1=RM, 2=RL, 3=LU, 4=LL
    std::vector<D3> trachea_pts_f23;
    D3 hilum_r_f23{-0.042, 0.395, 0.005};
    D3 hilum_l_f23{+0.048, 0.392, 0.002};

    // Continuous 3D tidal inspiratory expansion vector field (anchored at pulmonary hila; matches diaphragm descent!)
    auto eval_resp_delta = [&](const D3& p, int8_t side_hint) -> D3 {
      const bool is_l = (side_hint > 0) || (side_hint == 0 && p.x >= 0.0);
      const D3& hil = is_l ? hilum_l_f23 : hilum_r_f23;
      const double y_base = is_l ? diaph_top_l : diaph_top_r;
      const double y_apex = y_t1 + 0.045;
      const double u_inf = std::clamp(1.0 - (p.y - y_base) / std::max(0.12, y_apex - y_base), 0.0, 1.0);
      const double d_hil = len3(p - hil);
      const double w_hil = std::clamp((d_hil - 0.015) / 0.055, 0.0, 1.0);
      const double sgn = is_l ? 1.0 : -1.0;
      const double dx_lat = sgn * (0.0018 + 0.0028 * u_inf) * std::clamp((std::fabs(p.x) - 0.018) / 0.085, 0.0, 1.0) * w_hil;
      const double dy_desc = -(0.0018 + 0.0220 * u_inf * u_inf) * w_hil;
      const double dz_ant = (0.0010 + 0.0022 * std::clamp((p.z - hil.z + 0.02) / 0.10, 0.0, 1.0)) * (1.0 - 0.35 * u_inf) * w_hil;
      return {dx_lat, dy_desc, dz_ant};
    };

    // Remember indices of built lobar bronchial structures so we can softly tuck any peripheral twig inside its lobe
    std::array<size_t, 5> lobar_bronch_built_idx = {SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
    std::array<std::vector<D3>, 5> lobar_bronch_pf_store;
    std::array<std::vector<D3>, 5> lobar_bronch_pm_store;
    std::array<std::vector<D3>, 5> lobar_bronch_pa_store;

    for (const auto& sp : airway_specs) {
      TriMesh raw;
      const bool is_tree = (sp.role == RR::LobarSegmentalBronchi);
      for (const auto& fj : sp.fj_ids) {
        TriMesh part;
        if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
        if (is_tree) {
          const size_t cap = (part.tris.size() > 700u) ? 480u : ((part.tris.size() > 260u) ? 210u : part.tris.size());
          if (part.tris.size() > cap) simplify_qem(part, cap);
        }
        append_mesh(raw, part);
      }
      if (raw.verts.empty() || raw.tris.empty()) {
        std::fprintf(stderr, "[organ_builder] WARNING: skipped empty respiratory %s\n", sp.name.c_str());
        continue;
      }
      if (!is_tree) {
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        else weld_duplicate_verts(raw, 1e-5);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.28, -0.29);
      } else {
        weld_duplicate_verts(raw, 1e-5);
      }

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = tps_f23.eval(raw.verts[i]);
        pm[i] = tps_m25.eval(raw.verts[i]);
        pa[i] = tps_f85.eval(raw.verts[i]);
      }

      // Compute normals before C-ring sculpting
      TriMesh mf_pre{pf, raw.tris};
      const auto nrm_pre = compute_normals(mf_pre);
      std::vector<uint8_t> mat_v(nv, static_cast<uint8_t>(sp.mat));

      // Sculpt authentic C-shaped hyaline tracheal/bronchial cartilage rings (open posteriorly at Trachealis!)
      if (sp.sculpt_c_rings) {
        double ymn = 1e9, ymx = -1e9;
        D3 ctr_a{};
        for (const auto& p : pf) { ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y); ctr_a = ctr_a + p; }
        ctr_a = ctr_a * (1.0 / static_cast<double>(nv));
        const double span_y = std::max(0.03, ymx - ymn);
        const bool is_trach = (sp.role == RR::Trachea);
        const double ring_pitch = is_trach ? (span_y / 17.5) : 0.0058;
        for (size_t i = 0; i < nv; ++i) {
          const D3& n = nrm_pre[i];
          // Posterior flat membranous wall (`Paries membranaceus`): n.z < -0.35 has NO cartilage ring!
          const double ant_mask = std::clamp((n.z + 0.42) / 0.55, 0.0, 1.0);
          const double coord = is_trach ? (pf[i].y - ymn) : len3(pf[i] - ctr_a);
          const double ph = std::sin((coord / ring_pitch) * 2.0 * kPi);
          const double ring_w = std::clamp((ph - 0.05) / 0.65, 0.0, 1.0) * ant_mask;
          const double amp = is_trach ? 0.00072 : 0.00042;
          const D3 disp = n * (amp * ring_w);
          pf[i] = pf[i] + disp;
          pm[i] = pm[i] + disp;
          pa[i] = pa[i] + disp;
          if (ring_w > 0.35) mat_v[i] = static_cast<uint8_t>(M::TrachealCartilage);
          else mat_v[i] = static_cast<uint8_t>(M::BronchialWall);
        }
      }

      total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0022, !is_tree);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0022, !is_tree);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0022, !is_tree);

      if (sp.name == "Trachea") {
        trachea_pts_f23 = pf;
      } else if (sp.name == "RightMainBronchus") {
        D3 sc{}; for (const auto& p : pf) sc = sc + p;
        hilum_r_f23 = sc * (1.0 / static_cast<double>(nv));
      } else if (sp.name == "LeftMainBronchus") {
        D3 sc{}; for (const auto& p : pf) sc = sc + p;
        hilum_l_f23 = sc * (1.0 / static_cast<double>(nv));
      } else if (sp.name == "Bronchi_RightUpperLobe") {
        lobe_bronch_pts_f23[0] = pf; lobar_bronch_built_idx[0] = built.size();
        lobar_bronch_pf_store[0] = pf; lobar_bronch_pm_store[0] = pm; lobar_bronch_pa_store[0] = pa;
      } else if (sp.name == "Bronchi_RightMiddleLobe") {
        lobe_bronch_pts_f23[1] = pf; lobar_bronch_built_idx[1] = built.size();
        lobar_bronch_pf_store[1] = pf; lobar_bronch_pm_store[1] = pm; lobar_bronch_pa_store[1] = pa;
      } else if (sp.name == "Bronchi_RightLowerLobe") {
        lobe_bronch_pts_f23[2] = pf; lobar_bronch_built_idx[2] = built.size();
        lobar_bronch_pf_store[2] = pf; lobar_bronch_pm_store[2] = pm; lobar_bronch_pa_store[2] = pa;
      } else if (sp.name == "Bronchi_LeftUpperLobe") {
        lobe_bronch_pts_f23[3] = pf; lobar_bronch_built_idx[3] = built.size();
        lobar_bronch_pf_store[3] = pf; lobar_bronch_pm_store[3] = pm; lobar_bronch_pa_store[3] = pa;
      } else if (sp.name == "Bronchi_LeftLowerLobe") {
        lobe_bronch_pts_f23[4] = pf; lobar_bronch_built_idx[4] = built.size();
        lobar_bronch_pf_store[4] = pf; lobar_bronch_pm_store[4] = pm; lobar_bronch_pa_store[4] = pa;
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == RR::LarynxCartilage) {
          dc[i] = {0.0, -0.0008, 0.0004};  // Subtle inspiratory tracheal tug
        } else if (sp.role == RR::Trachea) {
          const double w = std::clamp((y_t1 + 0.06 - pf[i].y) / 0.11, 0.0, 1.0);
          dc[i] = {0.0, -0.0022 * w, 0.0008 * w};
        } else {
          dc[i] = eval_resp_delta(pf[i], sp.side) + nrm_f23[i] * 0.00025;
        }
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LungsAndAirway);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(raw.tris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_w2(pf, pm, false, s.scale_male, s.d_male);
      quantize_w2(pf, pa, false, s.scale_age, s.d_age);
      quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id = std::move(mat_v);
      s.ao = ao_f23;
      assign_spine_skin(pf, s);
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

    // 3. Reconstruct 5 Clinical Anatomical Lung Lobes via High-Resolution Smooth Pleural-Cavity SDF
    //    + Guaranteed Outward-Normal Marching Tetrahedra + Fissure Optimization + Cross-Lobe AO!
    //    (RightUpper, RightMiddle, RightLower, LeftUpper w/ Cardiac Notch & Lingula, LeftLower)
    {
      // 3a. Measure live F23 inner ribcage radial envelope R_in(y, theta) & cervical Rib 1 aperture
      double y_rib1_top = y_t1 + 0.010, y_rib1_mid = y_t1 - 0.015;
      D3 rib1_l_ctr{}, rib1_r_ctr{};
      size_t n_r1l = 0u, n_r1r = 0u;
      std::vector<D3> ribcage_pts, spine_pts, stern_pts;
      for (const auto& pt : sk_f23.parts) {
        const bool is_rib = (pt.name.rfind("Rib", 0) == 0 && pt.name != "Rib11_L" && pt.name != "Rib11_R" &&
                             pt.name != "Rib12_L" && pt.name != "Rib12_R");
        const bool is_st = (pt.name == "Sternum" || pt.name.rfind("CostalCartilage", 0) == 0);
        const bool is_sp = (pt.name.size() >= 2u && (pt.name[0] == 'T' || pt.name[0] == 'C' || pt.name[0] == 'L') &&
                            std::isdigit(static_cast<unsigned char>(pt.name[1])));
        if (!is_rib && !is_st && !is_sp) continue;
        const size_t nv_p = pt.positions.size() / 3u;
        for (size_t i = 0; i < nv_p; ++i) {
          const D3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
          if (is_rib || is_st) ribcage_pts.push_back(p);
          if (is_st) stern_pts.push_back(p);
          if (is_sp) spine_pts.push_back(p);
          if (pt.name == "Rib1_L") { rib1_l_ctr = rib1_l_ctr + p; ++n_r1l; y_rib1_top = std::max(y_rib1_top, p.y); }
          if (pt.name == "Rib1_R") { rib1_r_ctr = rib1_r_ctr + p; ++n_r1r; y_rib1_top = std::max(y_rib1_top, p.y); }
        }
      }
      if (n_r1l > 0u) rib1_l_ctr = rib1_l_ctr * (1.0 / static_cast<double>(n_r1l));
      if (n_r1r > 0u) rib1_r_ctr = rib1_r_ctr * (1.0 / static_cast<double>(n_r1r));
      y_rib1_mid = 0.5 * (rib1_l_ctr.y + rib1_r_ctr.y);

      // Compute thoracic center Z(y) between thoracic spine & sternum
      double z_sp_avg = -0.055, z_st_avg = 0.095;
      if (!spine_pts.empty()) {
        double s = 0.0; size_t cnt = 0u;
        for (const auto& p : spine_pts) if (p.y > y_t11 && p.y < y_t1) { s += p.z; ++cnt; }
        if (cnt > 0u) z_sp_avg = s / static_cast<double>(cnt);
      }
      if (!stern_pts.empty()) {
        double s = 0.0;
        for (const auto& p : stern_pts) s += p.z;
        z_st_avg = s / static_cast<double>(stern_pts.size());
      }
      const double thorax_z0 = z_sp_avg + (z_st_avg - z_sp_avg) * 0.45;

      // Build 2D polar inner ribcage radius map R_in[ny][na]
      constexpr int kNY = 48, kNA = 72;
      const double y_cage_min = y_t11 - 0.045;
      const double y_cage_max = y_rib1_top + 0.010;
      std::vector<std::vector<double>> r_in(kNY, std::vector<double>(kNA, 1e9));
      for (const auto& p : ribcage_pts) {
        const double r = std::hypot(p.x, p.z - thorax_z0);
        if (r < 0.032) continue;
        const double th = std::atan2(p.x, p.z - thorax_z0);  // [-pi, pi]
        const int ia = (static_cast<int>(std::floor((th + kPi) / (2.0 * kPi) * kNA)) % kNA + kNA) % kNA;
        for (int iy = 0; iy < kNY; ++iy) {
          const double yk = y_cage_min + (y_cage_max - y_cage_min) * (static_cast<double>(iy) / (kNY - 1));
          if (std::fabs(p.y - yk) <= 0.017) {
            r_in[iy][ia] = std::min(r_in[iy][ia], r);
          }
        }
      }
      // Fill missing posterior / intercostal bins cleanly by angular interpolation
      for (int iy = 0; iy < kNY; ++iy) {
        std::vector<int> valid_a;
        for (int ia = 0; ia < kNA; ++ia) if (r_in[iy][ia] < 100.0) valid_a.push_back(ia);
        if (valid_a.empty()) {
          for (int ia = 0; ia < kNA; ++ia) r_in[iy][ia] = (iy > 0) ? (r_in[iy - 1][ia] * 0.88) : 0.075;
          continue;
        }
        for (int ia = 0; ia < kNA; ++ia) {
          if (r_in[iy][ia] < 100.0) continue;
          int best_l = -1, best_r = -1, dl = 999, dr = 999;
          for (int va : valid_a) {
            const int d1 = (ia - va + kNA) % kNA;
            const int d2 = (va - ia + kNA) % kNA;
            if (d1 < dl) { dl = d1; best_l = va; }
            if (d2 < dr) { dr = d2; best_r = va; }
          }
          const double t = static_cast<double>(dl) / std::max(1, dl + dr);
          r_in[iy][ia] = r_in[iy][best_l] * (1.0 - t) + r_in[iy][best_r] * t;
        }
      }
      // Enforce smooth monotonic upper-thorax conical narrowing above mid-thorax (eliminates Rib-1 flares & bunny ears!)
      const int iy_mid = kNY / 2;
      for (int iy = iy_mid + 1; iy < kNY; ++iy) {
        for (int ia = 0; ia < kNA; ++ia) {
          r_in[iy][ia] = std::min(r_in[iy][ia], r_in[iy - 1][ia]);
        }
      }
      // Subtract conservative 6.2 mm pleural + endothoracic clearance and smooth heavily for silky costal contour
      for (int iy = 0; iy < kNY; ++iy)
        for (int ia = 0; ia < kNA; ++ia) r_in[iy][ia] = std::max(0.018, r_in[iy][ia] - 0.0062);
      for (int pass = 0; pass < 4; ++pass) {
        auto nxt = r_in;
        for (int iy = 0; iy < kNY; ++iy) {
          for (int ia = 0; ia < kNA; ++ia) {
            double acc = 0.0, wsum = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
              const int yy = std::clamp(iy + dy, 0, kNY - 1);
              const double wy = (dy == 0) ? 0.5 : 0.25;
              for (int da = -2; da <= 2; ++da) {
                const int aa = (ia + da + kNA) % kNA;
                const double wa = (da == 0) ? 0.36 : ((std::abs(da) == 1) ? 0.22 : 0.10);
                acc += r_in[yy][aa] * (wy * wa);
                wsum += wy * wa;
              }
            }
            nxt[iy][ia] = acc / wsum;
          }
        }
        r_in.swap(nxt);
      }

      auto eval_r_in = [&](double y, double th) -> double {
        const double fy = std::clamp((y - y_cage_min) / (y_cage_max - y_cage_min), 0.0, 1.0) * (kNY - 1);
        const int y0 = std::min(kNY - 2, static_cast<int>(std::floor(fy)));
        const double ty = fy - y0;
        double fa = (th + kPi) / (2.0 * kPi) * kNA;
        fa = std::fmod(std::fmod(fa, kNA) + kNA, kNA);
        const int a0 = static_cast<int>(std::floor(fa)) % kNA;
        const int a1 = (a0 + 1) % kNA;
        const double ta = fa - std::floor(fa);
        const double r0 = r_in[y0][a0] * (1.0 - ta) + r_in[y0][a1] * ta;
        const double r1 = r_in[y0 + 1][a0] * (1.0 - ta) + r_in[y0 + 1][a1] * ta;
        return r0 * (1.0 - ty) + r1 * ty;
      };

      // 3b. Build smooth 2D Diaphragm upper-surface heightfield y_diaph(x, z) from F23-warped FJ3131!
      constexpr int kDX = 64, kDZ = 64;
      const double dx_mn = -0.165, dx_mx = 0.165, dz_mn = thorax_z0 - 0.145, dz_mx = thorax_z0 + 0.155;
      std::vector<std::vector<double>> d_hm(kDX, std::vector<double>(kDZ, -1e9));
      for (const auto& p : diaph_pf) {
        const int ix = static_cast<int>(std::floor((p.x - dx_mn) / (dx_mx - dx_mn) * (kDX - 1)));
        const int iz = static_cast<int>(std::floor((p.z - dz_mn) / (dz_mx - dz_mn) * (kDZ - 1)));
        for (int ox = -1; ox <= 1; ++ox)
          for (int oz = -1; oz <= 1; ++oz) {
            const int x2 = ix + ox, z2 = iz + oz;
            if (x2 >= 0 && x2 < kDX && z2 >= 0 && z2 < kDZ) {
              d_hm[x2][z2] = std::max(d_hm[x2][z2], p.y);
            }
          }
      }
      // Smoothly fill perimeter WITHOUT diving into artificial posterior stalactite pockets!
      const double y_recess_floor = std::max(y_t11 - 0.008, diaph_top_l - 0.088);
      for (int pass = 0; pass < 16; ++pass) {
        auto nxt = d_hm;
        for (int ix = 0; ix < kDX; ++ix)
          for (int iz = 0; iz < kDZ; ++iz) {
            if (d_hm[ix][iz] > -100.0) continue;
            double s = 0.0; int c = 0;
            for (int ox = -1; ox <= 1; ++ox)
              for (int oz = -1; oz <= 1; ++oz) {
                const int x2 = ix + ox, z2 = iz + oz;
                if (x2 >= 0 && x2 < kDX && z2 >= 0 && z2 < kDZ && d_hm[x2][z2] > -100.0) {
                  s += d_hm[x2][z2]; ++c;
                }
              }
            if (c > 0) nxt[ix][iz] = std::max(y_recess_floor, s / static_cast<double>(c) - 0.0012);
          }
        d_hm.swap(nxt);
      }
      for (int ix = 0; ix < kDX; ++ix)
        for (int iz = 0; iz < kDZ; ++iz) d_hm[ix][iz] = std::max(d_hm[ix][iz], y_recess_floor);
      for (int pass = 0; pass < 4; ++pass) {
        auto nxt = d_hm;
        for (int ix = 1; ix < kDX - 1; ++ix)
          for (int iz = 1; iz < kDZ - 1; ++iz) {
            nxt[ix][iz] = (d_hm[ix][iz] * 4.0 + d_hm[ix - 1][iz] + d_hm[ix + 1][iz] +
                           d_hm[ix][iz - 1] + d_hm[ix][iz + 1]) / 8.0;
          }
        d_hm.swap(nxt);
      }
      auto eval_y_diaph = [&](double x, double z) -> double {
        const double fx = std::clamp((x - dx_mn) / (dx_mx - dx_mn), 0.0, 1.0) * (kDX - 1);
        const double fz = std::clamp((z - dz_mn) / (dz_mx - dz_mn), 0.0, 1.0) * (kDZ - 1);
        const int x0 = std::min(kDX - 2, static_cast<int>(std::floor(fx)));
        const int z0 = std::min(kDZ - 2, static_cast<int>(std::floor(fz)));
        const double tx = fx - x0, tz = fz - z0;
        const double a = d_hm[x0][z0] * (1.0 - tx) + d_hm[x0 + 1][z0] * tx;
        const double b = d_hm[x0][z0 + 1] * (1.0 - tx) + d_hm[x0 + 1][z0 + 1] * tx;
        return std::max(y_recess_floor, a * (1.0 - tz) + b * tz);
      };

      // 3c. Build F23 C-infinity SMOOTH Spherical-Radial Heart Hull + Smooth Mediastinal/Vessel/Spine Exclusions!
      //     (Completely eliminates piecewise SDF jump teeth on the Left Lung cardiac notch!)
      SurfaceGrid heart_grid;
      heart_grid.cell = 0.010;
      std::vector<D3> heart_all_pts, aorta_arch_pts, svc_pts;
      for (const auto& s : built) {
        if (s.wave_id == static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HeartAndGreatVessels)) {
          const bool is_h = (s.name == "BiventricularMyocardium" || s.name == "RightAtriumWall" ||
                             s.name == "LeftAtriumWall" || s.name == "LeftVentricleInflowWall" ||
                             s.name == "PulmonaryTrunk");
          const bool is_ao = (s.name == "ThoracicAorta");
          const bool is_sv = (s.name == "SuperiorVenaCava" || s.name == "LeftBrachiocephalicVein" ||
                              s.name == "RightBrachiocephalicVein");
          if (!is_h && !is_ao && !is_sv) continue;
          for (size_t i = 0; i < s.num_verts; ++i) {
            const D3 p{s.pos_female[i * 3u], s.pos_female[i * 3u + 1u], s.pos_female[i * 3u + 2u]};
            if (is_h) { heart_all_pts.push_back(p); heart_grid.add(p, {0.0, 0.0, 1.0}); }
            else if (is_ao) aorta_arch_pts.push_back(p);
            else if (is_sv) svc_pts.push_back(p);
          }
        }
      }
      // Compute smooth spherical radial distance map R_heart[kHP][kHA] around heart_ctr_f23!
      // Exact tight 2.4 mm pericardial margin (no 3x3 bin over-inflation!) so Left Cardiac Notch & Lingula stay plump & seamless!
      constexpr int kHP = 24, kHA = 40;
      std::vector<std::vector<double>> r_heart(kHP, std::vector<double>(kHA, -1.0));
      for (const auto& p : heart_all_pts) {
        const D3 d = p - heart_ctr_f23;
        const double rad = len3(d);
        if (rad < 1e-4) continue;
        const double elev = std::asin(std::clamp(d.y / rad, -1.0, 1.0));  // [-pi/2, pi/2]
        const double az = std::atan2(d.x, d.z);                           // [-pi, pi]
        const int ip = std::clamp(static_cast<int>(std::floor((elev + 0.5 * kPi) / kPi * kHP)), 0, kHP - 1);
        const int ia = (static_cast<int>(std::floor((az + kPi) / (2.0 * kPi) * kHA)) % kHA + kHA) % kHA;
        r_heart[ip][ia] = std::max(r_heart[ip][ia], rad + 0.0024);
      }
      // Fill sparse poles/empty bins smoothly from neighboring angular bins
      for (int pass = 0; pass < 8; ++pass) {
        auto nxt = r_heart;
        for (int ip = 0; ip < kHP; ++ip)
          for (int ia = 0; ia < kHA; ++ia) {
            if (r_heart[ip][ia] > 0.0) continue;
            double s = 0.0; int c = 0;
            for (int dp = -1; dp <= 1; ++dp)
              for (int da = -1; da <= 1; ++da) {
                const int p2 = std::clamp(ip + dp, 0, kHP - 1);
                const int a2 = (ia + da + kHA) % kHA;
                if (r_heart[p2][a2] > 0.0) { s += r_heart[p2][a2]; ++c; }
              }
            if (c > 0) nxt[ip][ia] = s / static_cast<double>(c);
          }
        r_heart.swap(nxt);
      }
      for (int ip = 0; ip < kHP; ++ip)
        for (int ia = 0; ia < kHA; ++ia) if (r_heart[ip][ia] < 0.0) r_heart[ip][ia] = 0.030;
      // Spherical Gaussian smoothing -> guaranteed C-infinity velvety smooth cardiac impression & broad Lingula!
      for (int pass = 0; pass < 4; ++pass) {
        auto nxt = r_heart;
        for (int ip = 0; ip < kHP; ++ip) {
          for (int ia = 0; ia < kHA; ++ia) {
            double acc = 0.0, wsum = 0.0;
            for (int dp = -1; dp <= 1; ++dp) {
              const int p2 = std::clamp(ip + dp, 0, kHP - 1);
              const double wp = (dp == 0) ? 0.54 : 0.23;
              for (int da = -1; da <= 1; ++da) {
                const int a2 = (ia + da + kHA) % kHA;
                const double wa = (da == 0) ? 0.54 : 0.23;
                acc += r_heart[p2][a2] * (wp * wa);
                wsum += wp * wa;
              }
            }
            nxt[ip][ia] = acc / wsum;
          }
        }
        r_heart.swap(nxt);
      }
      auto eval_heart_exclusion_sdf = [&](const D3& p) -> double {
        const D3 d = p - heart_ctr_f23;
        const double rad = len3(d);
        if (rad < 1e-5) return 0.060;
        const double elev = std::asin(std::clamp(d.y / rad, -1.0, 1.0));
        const double az = std::atan2(d.x, d.z);
        const double fp = std::clamp((elev + 0.5 * kPi) / kPi, 0.0, 1.0) * (kHP - 1);
        const int p0 = std::min(kHP - 2, static_cast<int>(std::floor(fp)));
        const double tp = fp - p0;
        double fa = (az + kPi) / (2.0 * kPi) * kHA;
        fa = std::fmod(std::fmod(fa, kHA) + kHA, kHA);
        const int a0 = static_cast<int>(std::floor(fa)) % kHA;
        const int a1 = (a0 + 1) % kHA;
        const double ta = fa - std::floor(fa);
        const double r0 = r_heart[p0][a0] * (1.0 - ta) + r_heart[p0][a1] * ta;
        const double r1 = r_heart[p0 + 1][a0] * (1.0 - ta) + r_heart[p0 + 1][a1] * ta;
        const double r_lim = r0 * (1.0 - tp) + r1 * tp;
        return r_lim - rad;  // > 0 inside cardiac exclusion envelope, < 0 clear outside!
      };

      // Fit smooth centerline curve of Descending Aorta + Aortic Arch for clean left aortic groove (zero choppy voxels!)
      D3 trach_ctr_f23{0.0, y_t1 - 0.025, thorax_z0 - 0.008};
      if (!trachea_pts_f23.empty()) {
        D3 ts{}; for (const auto& p : trachea_pts_f23) ts = ts + p;
        trach_ctr_f23 = ts * (1.0 / static_cast<double>(trachea_pts_f23.size()));
      }
      D3 svc_ctr_f23{-0.022, heart_ctr_f23.y + 0.068, heart_ctr_f23.z - 0.004};
      if (!svc_pts.empty()) {
        D3 ss{}; for (const auto& p : svc_pts) ss = ss + p;
        svc_ctr_f23 = ss * (1.0 / static_cast<double>(svc_pts.size()));
      }
      D3 arch_ctr_f23{+0.012, heart_ctr_f23.y + 0.062, heart_ctr_f23.z - 0.014};
      if (!aorta_arch_pts.empty()) {
        D3 as{}; size_t ac = 0u;
        for (const auto& p : aorta_arch_pts) if (p.y > heart_ctr_f23.y + 0.035) { as = as + p; ++ac; }
        if (ac > 0u) arch_ctr_f23 = as * (1.0 / static_cast<double>(ac));
      }

      // 3d. Fit anatomical Interlobar Fissure planes directly onto F23 clinical MRI segmental bronchial clouds!
      //     Right Oblique Fissure (separates R_Lower from R_Upper + R_Middle)
      //     Right Horizontal Fissure (separates R_Upper from R_Middle)
      //     Left Oblique Fissure (separates L_Lower from L_Upper)
      auto mean_pt = [](const std::vector<D3>& pts, D3 fb) -> D3 {
        if (pts.empty()) return fb;
        D3 s{}; for (const auto& p : pts) s = s + p;
        return s * (1.0 / static_cast<double>(pts.size()));
      };
      const D3 c_ru = mean_pt(lobe_bronch_pts_f23[0], {-0.055, 0.435, 0.008});
      const D3 c_rm = mean_pt(lobe_bronch_pts_f23[1], {-0.070, 0.350, 0.045});
      const D3 c_rl = mean_pt(lobe_bronch_pts_f23[2], {-0.062, 0.345, -0.025});
      const D3 c_lu = mean_pt(lobe_bronch_pts_f23[3], {+0.072, 0.395, 0.025});
      const D3 c_ll = mean_pt(lobe_bronch_pts_f23[4], {+0.078, 0.335, -0.020});

      const double ro_slope_z = 0.88;
      const double rh_slope_z = 0.14;
      const double lo_slope_z = 0.96;

      auto opt_offset = [](const std::vector<D3>& pos_pts, const std::vector<D3>& neg_pts,
                           auto raw_fn, double init_off) -> double {
        double best_off = init_off, best_sc = -1e9;
        for (int k = -40; k <= 40; ++k) {
          const double off = init_off + k * 0.0015;
          double ok_p = 0.0, ok_n = 0.0;
          for (const auto& p : pos_pts) if (raw_fn(p) - off >= 0.0) ok_p += 1.0;
          for (const auto& p : neg_pts) if (raw_fn(p) - off < 0.0) ok_n += 1.0;
          const double sc = (pos_pts.empty() ? 0.5 : ok_p / pos_pts.size()) +
                            (neg_pts.empty() ? 0.5 : ok_n / neg_pts.size());
          if (sc > best_sc) { best_sc = sc; best_off = off; }
        }
        return best_off;
      };

      std::vector<D3> r_sup_pts = lobe_bronch_pts_f23[0];
      r_sup_pts.insert(r_sup_pts.end(), lobe_bronch_pts_f23[1].begin(), lobe_bronch_pts_f23[1].end());
      auto ro_raw = [&](const D3& p) { return p.y + ro_slope_z * (p.z - thorax_z0); };
      auto rh_raw = [&](const D3& p) { return p.y + rh_slope_z * (p.z - thorax_z0); };
      auto lo_raw = [&](const D3& p) { return p.y + lo_slope_z * (p.z - thorax_z0); };

      const double ro_off = opt_offset(r_sup_pts, lobe_bronch_pts_f23[2], ro_raw,
                                       0.5 * (ro_raw(c_rm) + ro_raw(c_rl)));
      const double rh_off = opt_offset(lobe_bronch_pts_f23[0], lobe_bronch_pts_f23[1], rh_raw,
                                       0.5 * (rh_raw(c_ru) + rh_raw(c_rm)));
      const double lo_off = opt_offset(lobe_bronch_pts_f23[3], lobe_bronch_pts_f23[4], lo_raw,
                                       0.5 * (lo_raw(c_lu) + lo_raw(c_ll)));

      // Signed fissure distances (meters, normalized by gradient norm so 1 unit == 1 meter!)
      const double inv_ro = 1.0 / std::hypot(1.0, ro_slope_z);
      const double inv_rh = 1.0 / std::hypot(1.0, rh_slope_z);
      const double inv_lo = 1.0 / std::hypot(1.0, lo_slope_z);
      auto f_ro = [&](const D3& p) {
        const double bow = 0.008 * std::sin(std::clamp((p.x + 0.075) / 0.065, -1.0, 1.0) * 1.4);
        return (ro_raw(p) - ro_off + bow) * inv_ro;
      };
      auto f_rh = [&](const D3& p) { return (rh_raw(p) - rh_off) * inv_rh; };
      auto f_lo = [&](const D3& p) {
        const double bow = 0.008 * std::sin(std::clamp((p.x - 0.075) / 0.065, -1.0, 1.0) * 1.4);
        return (lo_raw(p) - lo_off + bow) * inv_lo;
      };

      // Smooth polynomial smin / smax helpers
      auto smax = [](double a, double b, double k) -> double {
        const double h = std::max(k - std::fabs(a - b), 0.0) / std::max(1e-6, k);
        return std::max(a, b) + h * h * k * 0.25;
      };

      // 3e. C-infinity SMOOTH Hemithorax Pleural Cavity SDF (negative INSIDE right or left lung!)
      //     Every single term (ribcage, conical cupola apex, diaphragm base, cardiac spherical hull,
      //     superior mediastinum, paravertebral spine cylinder) is C-infinity smooth -> ZERO jagged teeth,
      //     ZERO bunny-ear stalks above Rib 1, ZERO stalactites!
      const double y_cupola_top = y_rib1_mid + 0.006;  // Smooth rounded apex tucked cleanly inside Rib 1 arch!
      const double y_cone_start = y_t1 - 0.085;
      auto eval_hemithorax_sdf = [&](const D3& p, bool is_left) -> double {
        const double sgn = is_left ? 1.0 : -1.0;
        const double r = std::hypot(p.x, p.z - thorax_z0);
        const double th = std::atan2(p.x, p.z - thorax_z0);
        const double r_lim = eval_r_in(p.y, th);
        double d = r - r_lim;

        // Smooth anatomical conical apical dome tapering gracefully to rounded lung cupola strictly inside Rib 1!
        {
          const double ap_x = is_left ? std::max(0.036, rib1_l_ctr.x * 0.58) : std::min(-0.036, rib1_r_ctr.x * 0.58);
          const double ap_z = 0.5 * (rib1_l_ctr.z + rib1_r_ctr.z) - 0.004;
          const double u = std::clamp((p.y - y_cone_start) / std::max(0.04, y_cupola_top - y_cone_start), 0.0, 1.5);
          if (u > 0.0) {
            // Smooth hemi-ellipsoid cupola dome (`u=0 -> wide`, `u=1 -> smooth rounded apex`)
            const double dx_a = (p.x - ap_x) / 0.068;
            const double dz_a = (p.z - ap_z) / 0.056;
            const double dy_a = std::max(0.0, u);
            const double d_dome = (std::sqrt(dx_a * dx_a + dz_a * dz_a + dy_a * dy_a) - 1.0) * 0.055;
            d = smax(d, d_dome, 0.016);
          }
          d = smax(d, p.y - y_cupola_top, 0.010);
        }

        // Concave clinical MRI Diaphragm base (`y_diaph(x, z) + 3.5 mm` pleural clearance!)
        const double y_floor = eval_y_diaph(p.x, p.z) + 0.0035;
        d = smax(d, y_floor - p.y, 0.0075);

        // Smooth anterior/superior/posterior mediastinal septum (keeps Left & Right lungs cleanly separated!)
        const double sup_widen = 0.014 * std::clamp((p.y - (heart_ctr_f23.y + 0.035)) / 0.095, 0.0, 1.0);
        const double post_widen = 0.014 * std::clamp((z_sp_avg + 0.025 - p.z) / 0.055, 0.0, 1.0);
        const double med_x = 0.013 + sup_widen + post_widen;
        d = smax(d, med_x - sgn * p.x, 0.012);

        // Smooth Paravertebral Thoracic Spine Column (preserves deep rounded posterior lung bellies!)
        {
          const double r_vb = std::hypot(p.x / 0.028, (p.z - z_sp_avg) / 0.030);
          const double d_sp = (1.0 - r_vb) * 0.028;
          d = smax(d, d_sp, 0.012);
        }

        // C-infinity Smooth Spherical-Hull Heart Exclusion (silky Left Cardiac Impression, Notch & Broad Lingula!)
        {
          const double d_heart = eval_heart_exclusion_sdf(p);
          d = smax(d, d_heart, 0.010);
        }

        // Smooth Superior Mediastinal Great-Vessel / Trachea Cylinders (gently tapered below cupola apex -> ZERO apical pinch fins!)
        {
          const double r_tr = std::hypot(p.x - trach_ctr_f23.x, p.z - trach_ctr_f23.z);
          const double w_tr = std::clamp((p.y - (heart_ctr_f23.y + 0.055)) / 0.045, 0.0, 1.0);
          if (w_tr > 0.0) d = smax(d, (0.017 - r_tr) * w_tr - (1.0 - w_tr) * 0.05, 0.012);

          const double w_ap = std::clamp((y_cupola_top - 0.010 - p.y) / 0.032, 0.0, 1.0);
          if (w_ap > 0.0) {
            if (is_left) {
              // Smooth Aortic Arch & Descending Aorta mediastinal groove on Left Lung
              const double d_arch = (0.025 - len3(D3{(p.x - arch_ctr_f23.x) * 1.0, (p.y - arch_ctr_f23.y) * 0.85, (p.z - arch_ctr_f23.z) * 0.90})) * w_ap - (1.0 - w_ap) * 0.04;
              d = smax(d, d_arch, 0.014);
            } else {
              // Smooth Superior Vena Cava groove on Right Lung
              const double d_svc = (0.022 - len3(D3{(p.x - svc_ctr_f23.x) * 1.0, (p.y - svc_ctr_f23.y) * 0.65, (p.z - svc_ctr_f23.z) * 1.0})) * w_ap - (1.0 - w_ap) * 0.04;
              d = smax(d, d_svc, 0.014);
            }
          }
        }
        return d;
      };

      // 3f. Marching Tetrahedra (6 Kuhn tets per cube, guaranteed outward winding via SDF gradient!)
      auto extract_sdf_mesh = [](const std::vector<float>& grid, int nx, int ny, int nz,
                                 const D3& gmin, double h, TriMesh& out) {
        out.verts.clear();
        out.tris.clear();
        auto idx3 = [nx, ny](int x, int y, int z) -> size_t {
          return (static_cast<size_t>(z) * ny + static_cast<size_t>(y)) * nx + static_cast<size_t>(x);
        };
        auto pos3 = [&](int x, int y, int z) -> D3 {
          return {gmin.x + x * h, gmin.y + y * h, gmin.z + z * h};
        };
        std::unordered_map<uint64_t, uint32_t> edge_vert;
        edge_vert.reserve(32000u);
        auto get_edge_v = [&](int x0, int y0, int z0, int x1, int y1, int z1) -> uint32_t {
          uint64_t a = idx3(x0, y0, z0), b = idx3(x1, y1, z1);
          if (a > b) { std::swap(a, b); std::swap(x0, x1); std::swap(y0, y1); std::swap(z0, z1); }
          const uint64_t ek = (a << 32u) | b;
          auto it = edge_vert.find(ek);
          if (it != edge_vert.end()) return it->second;
          const double v0 = grid[a], v1 = grid[b];
          const double t = (std::fabs(v1 - v0) > 1e-9) ? std::clamp(-v0 / (v1 - v0), 0.0, 1.0) : 0.5;
          const D3 p = pos3(x0, y0, z0) * (1.0 - t) + pos3(x1, y1, z1) * t;
          const uint32_t vid = static_cast<uint32_t>(out.verts.size());
          out.verts.push_back(p);
          edge_vert.emplace(ek, vid);
          return vid;
        };
        auto sample_grad = [&](const D3& p) -> D3 {
          const int ix = std::clamp(static_cast<int>(std::lround((p.x - gmin.x) / h)), 1, nx - 2);
          const int iy = std::clamp(static_cast<int>(std::lround((p.y - gmin.y) / h)), 1, ny - 2);
          const int iz = std::clamp(static_cast<int>(std::lround((p.z - gmin.z) / h)), 1, nz - 2);
          return {
              static_cast<double>(grid[idx3(ix + 1, iy, iz)] - grid[idx3(ix - 1, iy, iz)]),
              static_cast<double>(grid[idx3(ix, iy + 1, iz)] - grid[idx3(ix, iy - 1, iz)]),
              static_cast<double>(grid[idx3(ix, iy, iz + 1)] - grid[idx3(ix, iy, iz - 1)]),
          };
        };
        auto emit_tri_outward = [&](uint32_t a, uint32_t b, uint32_t c) {
          if (a == b || b == c || a == c) return;
          const D3& pa = out.verts[a], &pb = out.verts[b], &pc = out.verts[c];
          const D3 cr = cross3(pb - pa, pc - pa);
          const D3 ctr = (pa + pb + pc) * (1.0 / 3.0);
          if (dot3(cr, sample_grad(ctr)) >= 0.0) out.tris.push_back({a, b, c});
          else out.tris.push_back({a, c, b});
        };

        static constexpr int kOff[8][3] = {
            {0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
        static constexpr int kTets[6][4] = {
            {0,5,1,6},{0,1,2,6},{0,2,3,6},{0,3,7,6},{0,7,4,6},{0,4,5,6}};

        for (int z = 0; z < nz - 1; ++z) {
          for (int y = 0; y < ny - 1; ++y) {
            for (int x = 0; x < nx - 1; ++x) {
              float cv[8];
              int neg = 0;
              for (int k = 0; k < 8; ++k) {
                cv[k] = grid[idx3(x + kOff[k][0], y + kOff[k][1], z + kOff[k][2])];
                if (cv[k] < 0.0f) ++neg;
              }
              if (neg == 0 || neg == 8) continue;
              for (int ti = 0; ti < 6; ++ti) {
                int in_v[4], out_v[4], ni = 0, no = 0;
                for (int c = 0; c < 4; ++c) {
                  const int corner = kTets[ti][c];
                  if (cv[corner] < 0.0f) in_v[ni++] = corner;
                  else out_v[no++] = corner;
                }
                if (ni == 0 || no == 0) continue;
                auto ev = [&](int ca, int cb) -> uint32_t {
                  return get_edge_v(x + kOff[ca][0], y + kOff[ca][1], z + kOff[ca][2],
                                    x + kOff[cb][0], y + kOff[cb][1], z + kOff[cb][2]);
                };
                if (ni == 1) {
                  emit_tri_outward(ev(in_v[0], out_v[0]), ev(in_v[0], out_v[1]), ev(in_v[0], out_v[2]));
                } else if (no == 1) {
                  emit_tri_outward(ev(out_v[0], in_v[0]), ev(out_v[0], in_v[1]), ev(out_v[0], in_v[2]));
                } else {
                  const uint32_t e00 = ev(in_v[0], out_v[0]);
                  const uint32_t e01 = ev(in_v[0], out_v[1]);
                  const uint32_t e10 = ev(in_v[1], out_v[0]);
                  const uint32_t e11 = ev(in_v[1], out_v[1]);
                  emit_tri_outward(e00, e01, e11);
                  emit_tri_outward(e00, e11, e10);
                }
              }
            }
          }
        }
        // Keep ONLY the single largest connected component (zero stray speckles!)
        if (!out.tris.empty()) {
          const size_t nv = out.verts.size();
          std::vector<std::vector<uint32_t>> adj(nv);
          for (const auto& t : out.tris) {
            adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
            adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
            adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
          }
          std::vector<int> comp(nv, -1);
          int best_c = -1; size_t best_sz = 0u;
          int cid = 0;
          std::vector<uint32_t> q;
          for (size_t i = 0; i < nv; ++i) {
            if (comp[i] >= 0 || adj[i].empty()) continue;
            q.clear(); q.push_back(static_cast<uint32_t>(i)); comp[i] = cid;
            for (size_t qi = 0; qi < q.size(); ++qi) {
              for (uint32_t nb : adj[q[qi]]) if (comp[nb] < 0) { comp[nb] = cid; q.push_back(nb); }
            }
            if (q.size() > best_sz) { best_sz = q.size(); best_c = cid; }
            ++cid;
          }
          std::vector<std::array<uint32_t, 3>> kept;
          kept.reserve(out.tris.size());
          for (const auto& t : out.tris) if (comp[t[0]] == best_c) kept.push_back(t);
          std::vector<uint32_t> remap(nv, UINT32_MAX);
          std::vector<D3> cv2;
          for (auto& t : kept) {
            for (int k = 0; k < 3; ++k) {
              if (remap[t[k]] == UINT32_MAX) {
                remap[t[k]] = static_cast<uint32_t>(cv2.size());
                cv2.push_back(out.verts[t[k]]);
              }
              t[k] = remap[t[k]];
            }
          }
          out.verts = std::move(cv2);
          out.tris = std::move(kept);
        }
      };

      // Evaluate base Right & Left hemithorax SDF volumes ONCE on a crisp 3.4 mm voxel grid!
      const double h_vox = 0.0034;
      const D3 g_min{-0.155, y_cage_min, thorax_z0 - 0.132};
      const D3 g_max{+0.155, y_cupola_top + 0.012, thorax_z0 + 0.132};
      const int nx = static_cast<int>(std::ceil((g_max.x - g_min.x) / h_vox)) + 1;
      const int ny = static_cast<int>(std::ceil((g_max.y - g_min.y) / h_vox)) + 1;
      const int nz = static_cast<int>(std::ceil((g_max.z - g_min.z) / h_vox)) + 1;
      const size_t n_vox = static_cast<size_t>(nx) * ny * nz;
      std::vector<float> sdf_r(n_vox, 1.0f), sdf_l(n_vox, 1.0f);
      for (int iz = 0; iz < nz; ++iz) {
        const double pz = g_min.z + iz * h_vox;
        for (int iy = 0; iy < ny; ++iy) {
          const double py = g_min.y + iy * h_vox;
          for (int ix = 0; ix < nx; ++ix) {
            const double px = g_min.x + ix * h_vox;
            const size_t id = (static_cast<size_t>(iz) * ny + static_cast<size_t>(iy)) * nx + static_cast<size_t>(ix);
            if (px <= 0.008) sdf_r[id] = static_cast<float>(eval_hemithorax_sdf({px, py, pz}, false));
            if (px >= -0.008) sdf_l[id] = static_cast<float>(eval_hemithorax_sdf({px, py, pz}, true));
          }
        }
      }

      struct LobeDef {
        std::string key;
        std::string fma_id;
        std::string name;
        RR role;
        int8_t side;
        size_t target_tris;
        int lobe_idx;  // 0=RU, 1=RM, 2=RL, 3=LU, 4=LL
      };
      const std::array<LobeDef, 5> kLobes = {{
          {"LUNG_RU", "FMA7333", "Lung_RightUpperLobe",  RR::RightUpperLobe,  -1, 6200u, 0},
          {"LUNG_RM", "FMA7383", "Lung_RightMiddleLobe", RR::RightMiddleLobe, -1, 4600u, 1},
          {"LUNG_RL", "FMA7337", "Lung_RightLowerLobe",  RR::RightLowerLobe,  -1, 6800u, 2},
          {"LUNG_LU", "FMA7370", "Lung_LeftUpperLobe",   RR::LeftUpperLobe,    1, 6800u, 3},
          {"LUNG_LL", "FMA7371", "Lung_LeftLowerLobe",   RR::LeftLowerLobe,    1, 6600u, 4},
      }};

      // Extract all 5 lobes + collect global lung surface points for cross-lobe fissure AO!
      std::array<TriMesh, 5> lobe_meshes_f23;
      std::array<std::vector<D3>, 5> lobe_pm, lobe_pa;
      std::array<std::vector<D3>, 5> lobe_nrm_f23;
      SurfaceGrid all_lobes_grid;
      all_lobes_grid.cell = 0.009;

      for (int li = 0; li < 5; ++li) {
        const auto& ld = kLobes[li];
        const bool is_left = (ld.side > 0);
        const auto& base_sdf = is_left ? sdf_l : sdf_r;
        std::vector<float> lsdf(n_vox, 1.0f);
        constexpr double kGap = 0.0008;  // 1.6 mm crisp interlobar fissure cleft!
        constexpr double kRnd = 0.0050;  // Smooth 5 mm anatomical fissure edge rounding!
        for (int iz = 0; iz < nz; ++iz) {
          const double pz = g_min.z + iz * h_vox;
          for (int iy = 0; iy < ny; ++iy) {
            const double py = g_min.y + iy * h_vox;
            for (int ix = 0; ix < nx; ++ix) {
              const size_t id = (static_cast<size_t>(iz) * ny + static_cast<size_t>(iy)) * nx + static_cast<size_t>(ix);
              const double bd = static_cast<double>(base_sdf[id]);
              if (bd > 0.015) continue;
              const D3 p{g_min.x + ix * h_vox, py, pz};
              double d = bd;
              if (li == 0) {
                // Right Upper Lobe: above right oblique AND above right horizontal fissure
                d = smax(d, kGap - f_ro(p), kRnd);
                d = smax(d, kGap - f_rh(p), kRnd);
              } else if (li == 1) {
                // Right Middle Lobe: above right oblique AND below right horizontal fissure
                d = smax(d, kGap - f_ro(p), kRnd);
                d = smax(d, kGap + f_rh(p), kRnd);
              } else if (li == 2) {
                // Right Lower Lobe: below right oblique fissure
                d = smax(d, kGap + f_ro(p), kRnd);
              } else if (li == 3) {
                // Left Upper Lobe (with Cardiac Notch + Lingula): above left oblique fissure
                d = smax(d, kGap - f_lo(p), kRnd);
              } else {
                // Left Lower Lobe: below left oblique fissure
                d = smax(d, kGap + f_lo(p), kRnd);
              }
              lsdf[id] = static_cast<float>(d);
            }
          }
        }

        TriMesh lm;
        extract_sdf_mesh(lsdf, nx, ny, nz, g_min, h_vox, lm);
        taubin_smooth(lm, 4, 0.32, -0.33);
        if (lm.tris.size() > ld.target_tris) simplify_qem(lm, ld.target_tris);
        taubin_smooth(lm, 2, 0.28, -0.29);

        const size_t nv = lm.verts.size();
        std::vector<D3> pm(nv), pa(nv);
        for (size_t i = 0; i < nv; ++i) {
          pm[i] = has_f23_tps ? tps_f23_to_m25.eval(lm.verts[i]) : lm.verts[i];
          pa[i] = has_f23_tps ? tps_f23_to_f85.eval(lm.verts[i]) : lm.verts[i];
        }
        // Multi-step smooth ribcage clearance + Taubin polish so ZERO rib craters get baked in!
        const D3 h_ctr_side = is_left ? D3{+0.055, heart_ctr_f23.y, thorax_z0} : D3{-0.055, heart_ctr_f23.y, thorax_z0};
        for (int cp = 0; cp < 3; ++cp) {
          total_bone_pushes += enforce_thoracic_bone_clearance(lm.verts, lm.tris, bone_f23, h_ctr_side, 0.0038, false);
          total_bone_pushes += enforce_thoracic_bone_clearance(pm, lm.tris, bone_m25, h_ctr_side, 0.0038, false);
          total_bone_pushes += enforce_thoracic_bone_clearance(pa, lm.tris, bone_f85, h_ctr_side, 0.0038, false);
          if (cp < 2) taubin_smooth(lm, 2, 0.26, -0.27);
        }

        lobe_nrm_f23[li] = compute_normals(lm);
        for (size_t i = 0; i < nv; ++i) all_lobes_grid.add(lm.verts[i], lobe_nrm_f23[li][i]);
        lobe_meshes_f23[li] = std::move(lm);
        lobe_pm[li] = std::move(pm);
        lobe_pa[li] = std::move(pa);

        // Iteratively tuck EVERY peripheral bronchial branch tip cleanly >= 9.0 mm INSIDE its parent lung lobe
        // (along the true SDF negative gradient + lobe interior vector -> ZERO twigs ever poke through visceral pleura!)
        const size_t b_idx = lobar_bronch_built_idx[li];
        if (b_idx < built.size()) {
          auto& bs_s = built[b_idx];
          auto& bpf = lobar_bronch_pf_store[li];
          auto& bpm = lobar_bronch_pm_store[li];
          auto& bpa = lobar_bronch_pa_store[li];
          const D3& hil = is_left ? hilum_l_f23 : hilum_r_f23;
          D3 lobe_ctr{};
          for (const auto& lv : lobe_meshes_f23[li].verts) lobe_ctr = lobe_ctr + lv;
          if (!lobe_meshes_f23[li].verts.empty())
            lobe_ctr = lobe_ctr * (1.0 / static_cast<double>(lobe_meshes_f23[li].verts.size()));
          const D3 safe_anchor = hil * 0.55 + lobe_ctr * 0.45;
          size_t tucked = 0u;
          for (size_t i = 0; i < bpf.size(); ++i) {
            if (len3(bpf[i] - hil) <= 0.020) continue;
            D3 tot_shift{};
            bool moved_i = false;
            for (int it = 0; it < 10; ++it) {
              const double d_hem = eval_hemithorax_sdf(bpf[i], is_left);
              if (d_hem <= -0.0090) break;
              // Numerical SDF gradient points outward -> move along -grad blended with inward safe_anchor!
              const double eps = 0.0025;
              const D3 grad{
                  eval_hemithorax_sdf(bpf[i] + D3{eps, 0, 0}, is_left) - eval_hemithorax_sdf(bpf[i] - D3{eps, 0, 0}, is_left),
                  eval_hemithorax_sdf(bpf[i] + D3{0, eps, 0}, is_left) - eval_hemithorax_sdf(bpf[i] - D3{0, eps, 0}, is_left),
                  eval_hemithorax_sdf(bpf[i] + D3{0, 0, eps}, is_left) - eval_hemithorax_sdf(bpf[i] - D3{0, 0, eps}, is_left)};
              const D3 gn = (len3(grad) > 1e-6) ? norm3(grad * -1.0) : norm3(safe_anchor - bpf[i]);
              const D3 inward = norm3(gn * 0.72 + norm3(safe_anchor - bpf[i]) * 0.28);
              const double step = std::min(0.008, (d_hem + 0.0095) * 0.75);
              bpf[i] = bpf[i] + inward * step;
              tot_shift = tot_shift + inward * step;
              moved_i = true;
            }
            if (moved_i) {
              bpm[i] = bpm[i] + tot_shift;
              bpa[i] = bpa[i] + tot_shift;
              bs_s.pos_female[i * 3u + 0u] = static_cast<float>(bpf[i].x);
              bs_s.pos_female[i * 3u + 1u] = static_cast<float>(bpf[i].y);
              bs_s.pos_female[i * 3u + 2u] = static_cast<float>(bpf[i].z);
              ++tucked;
            }
          }
          if (tucked > 0u) {
            quantize_w2(bpf, bpm, false, bs_s.scale_male, bs_s.d_male);
            quantize_w2(bpf, bpa, false, bs_s.scale_age, bs_s.d_age);
          }
        }
      }

      // Emit all 5 lung lobes with cross-lobe interlobar fissure AO + 3D respiratory expansion `d_cycle`!
      double total_lung_vol_cm3 = 0.0;
      for (int li = 0; li < 5; ++li) {
        const auto& ld = kLobes[li];
        const auto& lm = lobe_meshes_f23[li];
        const auto& nrm = lobe_nrm_f23[li];
        const size_t nv = lm.verts.size();
        auto ao = bake_organ_ao(lm, nrm);
        // Sculpt dark anatomical AO along oblique & horizontal fissures + cardiac impression cleft!
        for (size_t i = 0; i < nv; ++i) {
          const D3& p = lm.verts[i];
          const double f_dist = (li <= 2)
                                    ? std::min(std::fabs(f_ro(p)), (li <= 1 ? std::fabs(f_rh(p)) : 1.0))
                                    : std::fabs(f_lo(p));
          double fiss_ao = 1.0 - 0.56 * std::clamp(1.0 - f_dist / 0.011, 0.0, 1.0);
          D3 hp{}, hn{}; double hd = 0.0;
          if (heart_grid.nearest(p, 0.014, hp, hn, hd)) {
            fiss_ao *= (0.72 + 0.28 * std::clamp(hd / 0.014, 0.0, 1.0));
          }
          const double combined = std::clamp((static_cast<double>(ao[i]) / 255.0) * fiss_ao, 0.26, 1.0);
          ao[i] = static_cast<uint8_t>(std::lround(combined * 255.0));
        }

        std::vector<D3> dc(nv);
        for (size_t i = 0; i < nv; ++i) dc[i] = eval_resp_delta(lm.verts[i], ld.side);

        bs::anatomy::OrganAtlasStructure s{};
        s.fj_id = ld.key;
        s.fma_id = ld.fma_id;
        s.name = ld.name;
        s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LungsAndAirway);
        s.role_id = static_cast<uint8_t>(ld.role);
        s.material_kind = static_cast<uint8_t>(M::LungParenchyma);
        s.side = ld.side;
        s.hounsfield_units = -780.0f;
        const double vol_cm3 = std::fabs(compute_signed_volume_cm3(lm));
        total_lung_vol_cm3 += vol_cm3;
        s.volume_cm3_f = static_cast<float>(vol_cm3);
        s.num_verts = static_cast<uint32_t>(nv);
        s.num_tris = static_cast<uint32_t>(lm.tris.size());
        s.pos_female.resize(nv * 3u);
        for (size_t i = 0; i < nv; ++i) {
          s.pos_female[i * 3u + 0u] = static_cast<float>(lm.verts[i].x);
          s.pos_female[i * 3u + 1u] = static_cast<float>(lm.verts[i].y);
          s.pos_female[i * 3u + 2u] = static_cast<float>(lm.verts[i].z);
        }
        quantize_w2(lm.verts, lobe_pm[li], false, s.scale_male, s.d_male);
        quantize_w2(lm.verts, lobe_pa[li], false, s.scale_age, s.d_age);
        quantize_w2(lm.verts, dc, true, s.scale_cycle, s.d_cycle);
        s.mat_id.assign(nv, static_cast<uint8_t>(M::LungParenchyma));
        s.ao = std::move(ao);
        assign_spine_skin(lm.verts, s);
        s.indices.resize(lm.tris.size() * 3u);
        for (size_t ti = 0; ti < lm.tris.size(); ++ti) {
          s.indices[ti * 3u + 0u] = lm.tris[ti][0];
          s.indices[ti * 3u + 1u] = lm.tris[ti][1];
          s.indices[ti * 3u + 2u] = lm.tris[ti][2];
        }
        total_tris_out += lm.tris.size();
        std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                    built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                    s.num_verts, s.num_tris, s.volume_cm3_f);
        built.push_back(std::move(s));
      }
      std::printf("[organ_builder] Wave 2 total F23 resting aerated 5-lobe lung volume = %.0f cm3 (%.2f L)\n",
                  total_lung_vol_cm3, total_lung_vol_cm3 * 0.001);
    }

    // ============================================================================================
    // PHASE 4 WAVE 3: HEPATOBILIARY SYSTEM (8 COUINAUD LIVER SEGMENTS, GALLBLADDER, BILIARY TREE,
    //                 PORTAL VEIN, 3 HEPATIC VEINS, CELIAC/HEPATIC/SPLENIC ARTERIES),
    //                 PANCREAS + DUCT OF WIRSUNG, AND SPLEEN
    // ============================================================================================
    std::printf("[organ_builder] Building Phase 4 Wave 3 Hepatobiliary, Pancreas & Spleen System...\n");
    using HR = bs::anatomy::HepatobiliaryStructureRole;

    // 1x Midpoint subdivision + gentle Taubin smoothing for low-poly BP3D solid capsules (Spleen, Gallbladder)
    auto subdivide_once_smooth = [](TriMesh& m, int smooth_iters) {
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
    };

    // Build smooth 2D underside heightfield of Thoracic Diaphragm for F23, M25, F85 so Liver & Spleen domes
    // seat cleanly underneath the right & left hemidiaphragms with ZERO upward diaphragm penetration!
    struct DiaphUndersideField {
      enum { kN = 56 };
      double x_mn = -0.17, x_mx = 0.17, z_mn = -0.15, z_mx = 0.17;
      std::vector<std::vector<double>> hm;
      bool valid = false;

      void build(const std::vector<D3>& dpts) {
        if (dpts.empty()) return;
        double cz = 0.0;
        for (const auto& p : dpts) cz += p.z;
        cz /= static_cast<double>(dpts.size());
        z_mn = cz - 0.155; z_mx = cz + 0.155;
        // Track the UPPER dome vault (`std::max`) minus 4.5 mm diaphragm muscle thickness — NEVER `std::min`,
        // which catches the low descending costal curtain wrapping around the outside of Liver & Spleen!
        hm.assign(kN, std::vector<double>(kN, -1e9));
        for (const auto& p : dpts) {
          const int ix = std::clamp(static_cast<int>(std::floor((p.x - x_mn) / (x_mx - x_mn) * (kN - 1))), 0, kN - 1);
          const int iz = std::clamp(static_cast<int>(std::floor((p.z - z_mn) / (z_mx - z_mn) * (kN - 1))), 0, kN - 1);
          hm[ix][iz] = std::max(hm[ix][iz], p.y - 0.0045);
        }
        // Fill empty perimeter cells from nearest valid cells
        for (int pass = 0; pass < 14; ++pass) {
          auto nxt = hm;
          for (int ix = 0; ix < kN; ++ix)
            for (int iz = 0; iz < kN; ++iz) {
              if (hm[ix][iz] > -100.0) continue;
              double s = 0.0; int c = 0;
              for (int ox = -1; ox <= 1; ++ox)
                for (int oz = -1; oz <= 1; ++oz) {
                  const int x2 = ix + ox, z2 = iz + oz;
                  if (x2 >= 0 && x2 < kN && z2 >= 0 && z2 < kN && hm[x2][z2] > -100.0) { s += hm[x2][z2]; ++c; }
                }
              if (c > 0) nxt[ix][iz] = s / static_cast<double>(c);
            }
          hm.swap(nxt);
        }
        for (int pass = 0; pass < 4; ++pass) {
          auto nxt = hm;
          for (int ix = 1; ix < kN - 1; ++ix)
            for (int iz = 1; iz < kN - 1; ++iz)
              nxt[ix][iz] = (hm[ix][iz] * 4.0 + hm[ix-1][iz] + hm[ix+1][iz] + hm[ix][iz-1] + hm[ix][iz+1]) / 8.0;
          hm.swap(nxt);
        }
        valid = true;
      }

      double eval(double x, double z) const {
        if (!valid) return 10.0;
        const double fx = std::clamp((x - x_mn) / (x_mx - x_mn), 0.0, 1.0) * (kN - 1);
        const double fz = std::clamp((z - z_mn) / (z_mx - z_mn), 0.0, 1.0) * (kN - 1);
        const int x0 = std::min(kN - 2, static_cast<int>(std::floor(fx)));
        const int z0 = std::min(kN - 2, static_cast<int>(std::floor(fz)));
        const double tx = fx - x0, tz = fz - z0;
        const double a = hm[x0][z0] * (1.0 - tx) + hm[x0 + 1][z0] * tx;
        const double b = hm[x0][z0 + 1] * (1.0 - tx) + hm[x0 + 1][z0 + 1] * tx;
        return a * (1.0 - tz) + b * tz;
      }
    };
    DiaphUndersideField duf_f23, duf_m25, duf_f85;
    duf_f23.build(diaph_pf);
    duf_m25.build(diaph_pm);
    duf_f85.build(diaph_pa);

    auto seat_below_diaphragm = [](std::vector<D3>& pts, const std::vector<std::array<uint32_t, 3>>& tris,
                                   const DiaphUndersideField& duf, double margin_m) {
      if (!duf.valid || pts.empty()) return;
      const size_t nv = pts.size();
      std::vector<double> dy(nv, 0.0);
      size_t hits = 0u;
      for (size_t i = 0; i < nv; ++i) {
        const double y_lim = duf.eval(pts[i].x, pts[i].z) - margin_m;
        if (pts[i].y > y_lim) {
          dy[i] = y_lim - pts[i].y;
          ++hits;
        }
      }
      if (hits == 0u) return;
      // Smoothly diffuse downward sub-diaphragmatic dome contour across neighbors so liver/spleen stay glossy & convex!
      std::vector<std::vector<uint32_t>> adj(nv);
      for (const auto& t : tris) {
        if (t[0] < nv && t[1] < nv && t[2] < nv) {
          adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
          adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
          adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
        }
      }
      std::vector<double> tmp(nv);
      for (int sm = 0; sm < 6; ++sm) {
        for (size_t i = 0; i < nv; ++i) {
          double acc = dy[i] * 2.0, wt = 2.0;
          for (uint32_t nb : adj[i]) { acc += dy[nb]; wt += 1.0; }
          const double avg = acc / wt;
          tmp[i] = std::min(dy[i], avg);  // Keep full needed downward clearance while feathering smoothly outward!
        }
        dy.swap(tmp);
      }
      for (size_t i = 0; i < nv; ++i) pts[i].y += dy[i];
    };

    struct Wave3Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      HR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      bool subdivide_1x;
      bool per_branch_tree;
      bool seat_diaph;
      std::vector<std::string> fj_ids;
    };

    const std::unordered_set<std::string> kExtraBileExcl = {"FJ3079", "FJ3080", "FJ3096", "FJ3123"};
    const std::unordered_set<std::string> kNoneExcl = {};
    auto merge_fjs = [](std::vector<std::string> a, const std::vector<std::string>& b) {
      std::unordered_set<std::string> seen(a.begin(), a.end());
      for (const auto& s : b) if (seen.insert(s).second) a.push_back(s);
      return a;
    };

    const std::vector<Wave3Spec> wave3_specs = {
        // --- All 8 Couinaud Liver Segments (I-VIII, ~1.44 L total clinical adult liver!) ---
        {"LIV_S1", "FMA13365", "Liver_Seg1_Caudate",       HR::LiverSegment1Caudate,    M::HepaticParenchyma,   0, 60.0f, 1800u, 1, false, false, true,  {"FJ2816"}},
        {"LIV_S2", "FMA15739", "Liver_Seg2_LeftLatSup",    HR::LiverSegment2LeftLatSup, M::HepaticParenchyma,   1, 60.0f, 2600u, 1, false, false, true,  {"FJ2818"}},
        {"LIV_S3", "FMA15741", "Liver_Seg3_LeftLatInf",    HR::LiverSegment3LeftLatInf, M::HepaticParenchyma,   1, 60.0f, 2200u, 1, false, false, true,  {"FJ2819"}},
        {"LIV_S4", "FMA15742", "Liver_Seg4_LeftMedQuad",   HR::LiverSegment4LeftMed,    M::HepaticParenchyma,   0, 60.0f, 3000u, 1, false, false, true,  {"FJ2820"}},
        {"LIV_S5", "FMA15743", "Liver_Seg5_RightAntInf",   HR::LiverSegment5RightAntInf,M::HepaticParenchyma,  -1, 60.0f, 2400u, 1, false, false, true,  {"FJ2821"}},
        {"LIV_S6", "FMA15744", "Liver_Seg6_RightPostInf",  HR::LiverSegment6RightPostInf,M::HepaticParenchyma, -1, 60.0f, 3000u, 1, false, false, true,  {"FJ2822"}},
        {"LIV_S7", "FMA15745", "Liver_Seg7_RightPostSup",  HR::LiverSegment7RightPostSup,M::HepaticParenchyma, -1, 60.0f, 3000u, 1, false, false, true,  {"FJ2823"}},
        {"LIV_S8", "FMA15746", "Liver_Seg8_RightAntSup",   HR::LiverSegment8RightAntSup, M::HepaticParenchyma, -1, 60.0f, 3400u, 1, false, false, true,  {"FJ2824"}},

        // --- Gallbladder & Complete Extra-/Intrahepatic Biliary Tree ---
        {"FJ2817", "FMA7202",  "Gallbladder",              HR::Gallbladder,             M::GallbladderWall,    -1, 22.0f, 3400u, 1, true,  false, false, {"FJ2817"}},
        {"BILE_EX","FMA14678", "ExtrahepaticBileDucts",    HR::ExtrahepaticBiliaryDuct, M::BiliaryDuct,        -1, 28.0f, 2400u, 0, false, true,  false, {"FJ3079", "FJ3080", "FJ3096", "FJ3123"}},
        {"BILE_IN","FMA68016", "IntrahepaticBiliaryTree",  HR::IntrahepaticBiliaryTree, M::BiliaryDuct,        -1, 28.0f, 3600u, 0, false, true,  false, get_fma_fjs("FMA68016", kExtraBileExcl)},

        // --- Portal Venous System (Main PV, Splenic Vein, SMV, IMV + Intrahepatic Right & Left Portal Trees) ---
        {"PV_MAIN","FMA71904", "PortalVein_PreHepatic",    HR::PortalVenousSystem,      M::PortalVein,         -1, 42.0f, 2400u, 1, false, false, false, {"FJ3082"}},
        {"PV_SPL", "FMA14331", "SplenicAndMesentericVeins",HR::PortalVenousSystem,      M::PortalVein,          0, 42.0f, 2600u, 0, false, true,  false, {"FJ3641", "FJ3647", "FJ3443"}},
        {"PV_R",   "FMA15414", "PortalVein_IntrahepaticR", HR::PortalVenousSystem,      M::PortalVein,         -1, 42.0f, 4400u, 0, false, true,  false, get_fma_fjs("FMA15414", kNoneExcl)},
        {"PV_L",   "FMA15415", "PortalVein_IntrahepaticL", HR::PortalVenousSystem,      M::PortalVein,          1, 42.0f, 4000u, 0, false, true,  false, get_fma_fjs("FMA15415", kNoneExcl)},

        // --- 3 Hepatic Veins & Segmental Tributaries (draining straight into Thoracic IVC!) ---
        {"HV_R",   "FMA14338", "HepaticVein_Right",        HR::HepaticVeinSystem,       M::SystemicVein,       -1, 40.0f, 3400u, 0, false, true,  false, merge_fjs({"FJ2416"}, get_fma_fjs("FMA15791", kNoneExcl))},
        {"HV_M",   "FMA14340", "HepaticVein_Middle",       HR::HepaticVeinSystem,       M::SystemicVein,        0, 40.0f, 2600u, 0, false, true,  false, merge_fjs({"FJ2414"}, get_fma_fjs("FMA15793", kNoneExcl))},
        {"HV_L",   "FMA14339", "HepaticVein_Left",         HR::HepaticVeinSystem,       M::SystemicVein,        1, 40.0f, 2600u, 0, false, true,  false, merge_fjs({"FJ2415"}, get_fma_fjs("FMA15794", kNoneExcl))},

        // --- Celiac Trunk, Hepatic Arterial Tree, Splenic Artery, Abdominal Aorta & Abdominal IVC ---
        {"CEL_HA", "FMA14771", "CeliacAndHepaticArteries", HR::CeliacHepaticSplenicArtery, M::SystemicArtery,   0, 44.0f, 4400u, 0, false, true,  false, merge_fjs({"FJ3421"}, get_fma_fjs("FMA14771", kNoneExcl))},
        {"SPL_ART","FMA14773", "SplenicArteryTree",        HR::CeliacHepaticSplenicArtery, M::SystemicArtery,   1, 44.0f, 2400u, 0, false, true,  false, get_fma_fjs("FMA14773", kNoneExcl)},
        {"FJ1932", "FMA3789",  "AbdominalAorta",           HR::AbdominalGreatVessel,    M::SystemicArtery,      0, 44.0f, 1800u, 1, false, false, false, {"FJ1932"}},
        {"FJ3659", "FMA10951", "AbdominalIVC",             HR::AbdominalGreatVessel,    M::SystemicVein,       -1, 40.0f, 1600u, 1, false, false, false, {"FJ3659"}},

        // --- Retroperitoneal Pancreas + Main Pancreatic Duct (Wirsung) ---
        {"FJ1895", "FMA7198",  "Pancreas",                 HR::PancreasParenchyma,      M::PancreaticParenchyma,0, 45.0f, 4200u, 1, false, false, false, {"FJ1895"}},
        {"FJ1896", "FMA10419", "PancreaticDuct_Wirsung",   HR::PancreaticDuct,          M::PancreaticDuct,      0, 30.0f, 3200u, 0, false, false, false, {"FJ1896"}},

        // --- Spleen (1x subdivided for velvety smooth diaphragmatic convexity & visceral impressions!) ---
        {"FJ2561", "FMA7196",  "Spleen",                   HR::Spleen,                  M::SplenicParenchyma,   1, 52.0f, 4800u, 1, true,  false, true,  {"FJ2561"}},
    };

    const D3 abd_ctr_f23{0.0, diaph_ctr_f23.y - 0.085, diaph_ctr_f23.z + 0.015};
    const D3 abd_ctr_m25{0.0, diaph_ctr_f23.y - 0.080, diaph_ctr_f23.z + 0.018};
    const D3 abd_ctr_f85{0.0, diaph_ctr_f23.y - 0.095, diaph_ctr_f23.z + 0.012};
    double total_liver_vol_cm3 = 0.0;
    double y_aorta_min_bp3d = 1e9;
    {
      TriMesh ao_ref;
      if (load_bp3d_obj(obj_dir / "FJ1932.obj", ao_ref)) {
        for (const auto& v : ao_ref.verts) y_aorta_min_bp3d = std::min(y_aorta_min_bp3d, v.y);
      }
    }
    // Helper: replace flattened/ribbon extrahepatic common bile duct FJ3079 with a clean cylindrical 12-sided tube
    // swept directly along FJ3079's exact BP3D anatomical centerline (Porta Hepatis -> Ampulla of Vater)!
    auto sweep_clean_bile_duct = [](const TriMesh& src) -> TriMesh {
      if (src.verts.empty()) return src;
      double ymn = 1e9, ymx = -1e9;
      for (const auto& v : src.verts) { ymn = std::min(ymn, v.y); ymx = std::max(ymx, v.y); }
      constexpr int kNB = 14;
      std::vector<D3> spine;
      for (int b = 0; b < kNB; ++b) {
        const double y0 = ymn + (ymx - ymn) * (static_cast<double>(b) / kNB);
        const double y1 = ymn + (ymx - ymn) * (static_cast<double>(b + 1) / kNB);
        D3 sum{}; size_t cnt = 0u;
        for (const auto& v : src.verts) {
          if (v.y >= y0 - 0.002 && v.y <= y1 + 0.002) { sum = sum + v; ++cnt; }
        }
        if (cnt > 0u) spine.push_back(sum * (1.0 / static_cast<double>(cnt)));
      }
      if (spine.size() < 4u) return src;
      for (int sm = 0; sm < 3; ++sm) {
        auto nxt = spine;
        for (size_t i = 1; i + 1 < spine.size(); ++i) nxt[i] = spine[i - 1] * 0.25 + spine[i] * 0.50 + spine[i + 1] * 0.25;
        spine.swap(nxt);
      }
      TriMesh out;
      constexpr int kNS = 12;
      const size_t nr = spine.size();
      for (size_t i = 0; i < nr; ++i) {
        const D3 tan = norm3(spine[std::min(nr - 1, i + 1)] - spine[i > 0 ? i - 1 : 0]);
        D3 ref = (std::fabs(tan.z) < 0.85) ? D3{0.0, 0.0, 1.0} : D3{1.0, 0.0, 0.0};
        const D3 u = norm3(cross3(tan, ref));
        const D3 w = norm3(cross3(tan, u));
        const double t_frac = static_cast<double>(i) / static_cast<double>(nr - 1);
        const double rad = 0.0021 + 0.0010 * t_frac;  // 2.1 mm at Ampulla -> 3.1 mm at Common Hepatic Duct
        for (int s = 0; s < kNS; ++s) {
          const double ang = 2.0 * kPi * static_cast<double>(s) / static_cast<double>(kNS);
          out.verts.push_back(spine[i] + u * (std::cos(ang) * rad) + w * (std::sin(ang) * rad));
        }
      }
      for (size_t i = 0; i + 1 < nr; ++i) {
        for (int s = 0; s < kNS; ++s) {
          const uint32_t a = static_cast<uint32_t>(i * kNS + s);
          const uint32_t b = static_cast<uint32_t>(i * kNS + (s + 1) % kNS);
          const uint32_t c = static_cast<uint32_t>((i + 1) * kNS + (s + 1) % kNS);
          const uint32_t d = static_cast<uint32_t>((i + 1) * kNS + s);
          out.tris.push_back({a, b, c});
          out.tris.push_back({a, c, d});
        }
      }
      return out;
    };

    // Keep all 8 warped Couinaud liver segment meshes so we can synthesize a single silky-smooth
    // watertight Glisson's Capsule unified liver shell (ZERO zigzag Couinaud seams on Intact & X-Ray!)
    std::vector<TriMesh> liver_seg_meshes_f23;
    std::vector<size_t> intrahep_built_indices;
    std::vector<std::vector<D3>> intrahep_pf_store, intrahep_pm_store, intrahep_pa_store;

    for (const auto& sp : wave3_specs) {
      TriMesh raw;
      if (sp.per_branch_tree) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(200u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          if (fj == "FJ3079") {
            part = sweep_clean_bile_duct(part);
          } else {
            weld_duplicate_verts(part, 1e-5);
            // Cleanly clip long dangling SMV / IMV tails right at the inferior abdominal aorta level!
            if ((fj == "FJ3647" || fj == "FJ3443") && y_aorta_min_bp3d < 100.0) {
              const double y_clip = y_aorta_min_bp3d + 0.010;
              std::vector<std::array<uint32_t, 3>> kt;
              for (const auto& t : part.tris) {
                if (part.verts[t[0]].y >= y_clip && part.verts[t[1]].y >= y_clip && part.verts[t[2]].y >= y_clip) {
                  kt.push_back(t);
                }
              }
              if (!kt.empty()) part.tris = std::move(kt);
            }
            if (part.tris.size() > per_br) simplify_qem(part, per_br);
          }
          append_mesh(raw, part);
        }
      } else {
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          append_mesh(raw, part);
        }
        if (sp.subdivide_1x) subdivide_once_smooth(raw, 2);
        else weld_duplicate_verts(raw, 1e-5);
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.22, -0.23);
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = tps_f23.eval(raw.verts[i]);
        pm[i] = tps_m25.eval(raw.verts[i]);
        pa[i] = tps_f85.eval(raw.verts[i]);
      }

      // Seat Liver (Segments I-VIII) & Spleen strictly below the live Thoracic Diaphragm vault domes!
      if (sp.seat_diaph) {
        seat_below_diaphragm(pf, raw.tris, duf_f23, 0.0024);
        seat_below_diaphragm(pm, raw.tris, duf_m25, 0.0024);
        seat_below_diaphragm(pa, raw.tris, duf_f85, 0.0024);
      }

      // Enforce thoraco-abdominal bone cortical clearance (Ribs 6-12, Costal Cartilages, Spine T8-L5)
      const bool is_hollow_v = (sp.role == HR::AbdominalGreatVessel || sp.role == HR::CeliacHepaticSplenicArtery ||
                                sp.role == HR::PortalVenousSystem || sp.role == HR::HepaticVeinSystem ||
                                sp.role == HR::ExtrahepaticBiliaryDuct || sp.role == HR::IntrahepaticBiliaryTree);
      const double b_clr = (sp.role == HR::PancreasParenchyma) ? 0.0040 : 0.0030;
      total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, abd_ctr_f23, b_clr, is_hollow_v);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, abd_ctr_m25, b_clr, is_hollow_v);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, abd_ctr_f85, b_clr, is_hollow_v);

      // Compute F23 centroid for physiological cycle vectors (`d_cycle`):
      D3 ctr_f{};
      for (const auto& p : pf) ctr_f = ctr_f + p;
      ctr_f = ctr_f * (1.0 / static_cast<double>(nv));

      std::vector<D3> dc(nv);
      const bool is_liver = (static_cast<uint8_t>(sp.role) >= static_cast<uint8_t>(HR::LiverSegment1Caudate) &&
                             static_cast<uint8_t>(sp.role) <= static_cast<uint8_t>(HR::LiverSegment8RightAntSup));
      const bool is_gb = (sp.role == HR::Gallbladder);
      const bool is_retro = (sp.role == HR::PancreasParenchyma || sp.role == HR::PancreaticDuct ||
                             sp.role == HR::AbdominalGreatVessel);
      for (size_t i = 0; i < nv; ++i) {
        if (is_gb) {
          const D3 neck_anchor{ctr_f.x + 0.010, ctr_f.y + 0.012, ctr_f.z - 0.008};
          dc[i] = (neck_anchor - pf[i]) * 0.34 + D3{0.0, -0.018, 0.004};
        } else if (is_retro) {
          dc[i] = {0.0, -0.0035, 0.0010};
        } else if (is_liver || sp.role == HR::Spleen) {
          dc[i] = {0.0, -0.0260, 0.0045};
        } else {
          const double w_sup = std::clamp((pf[i].y - (diaph_ctr_f23.y - 0.14)) / 0.14, 0.18, 1.0);
          dc[i] = {0.0, -0.0240 * w_sup, 0.0035 * w_sup};
        }
      }

      TriMesh mesh_f23{pf, raw.tris};
      if (is_liver) liver_seg_meshes_f23.push_back(mesh_f23);
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);
      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (is_liver) total_liver_vol_cm3 += vol_cm3;

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HepatobiliarySpleen);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(vol_cm3);
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(raw.tris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_w2(pf, pm, false, s.scale_male, s.d_male);
      quantize_w2(pf, pa, false, s.scale_age, s.d_age);
      quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
      s.ao = ao_f23;
      assign_spine_skin(pf, s);
      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      const bool is_intrahep_tree = (sp.key == "PV_R" || sp.key == "PV_L" || sp.key == "HV_R" ||
                                     sp.key == "HV_M" || sp.key == "HV_L" || sp.key == "BILE_IN");
      if (is_intrahep_tree) {
        intrahep_built_indices.push_back(built.size());
        intrahep_pf_store.push_back(pf);
        intrahep_pm_store.push_back(pm);
        intrahep_pa_store.push_back(pa);
      }
      built.push_back(std::move(s));
    }

    // Reconstruct a SINGLE silky-smooth, watertight unified Glisson's Capsule Liver shell from the 8 Couinaud
    // MRI segments via exact X-scanline voxel occupancy + 3D morphological closing + Gaussian SDF + Marching Tetrahedra!
    // Completely eliminates BP3D's zigzag Couinaud voxel seams & internal wall X-ray streaks on Intact/Cutaway views!
    if (liver_seg_meshes_f23.size() == 8u) {
      D3 bmin{1e9, 1e9, 1e9}, bmax{-1e9, -1e9, -1e9};
      for (const auto& seg : liver_seg_meshes_f23) {
        for (const auto& v : seg.verts) {
          bmin.x = std::min(bmin.x, v.x); bmin.y = std::min(bmin.y, v.y); bmin.z = std::min(bmin.z, v.z);
          bmax.x = std::max(bmax.x, v.x); bmax.y = std::max(bmax.y, v.y); bmax.z = std::max(bmax.z, v.z);
        }
      }
      const double h = 0.0028;
      bmin = bmin - D3{0.012, 0.012, 0.012};
      bmax = bmax + D3{0.012, 0.012, 0.012};
      const int nx = static_cast<int>(std::ceil((bmax.x - bmin.x) / h)) + 1;
      const int ny = static_cast<int>(std::ceil((bmax.y - bmin.y) / h)) + 1;
      const int nz = static_cast<int>(std::ceil((bmax.z - bmin.z) / h)) + 1;
      const size_t nvox = static_cast<size_t>(nx) * ny * nz;
      auto id3 = [nx, ny](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * ny + static_cast<size_t>(y)) * nx + static_cast<size_t>(x);
      };
      std::vector<uint8_t> occ(nvox, 0u);
      // Exact parity scanline voxelization per segment (union of all 8 Couinaud segments)
      for (const auto& seg : liver_seg_meshes_f23) {
        for (int iz = 1; iz < nz - 1; ++iz) {
          const double pz = bmin.z + iz * h;
          for (int iy = 1; iy < ny - 1; ++iy) {
            const double py = bmin.y + iy * h;
            std::vector<double> xs;
            for (const auto& t : seg.tris) {
              const D3& a = seg.verts[t[0]], &b = seg.verts[t[1]], &c = seg.verts[t[2]];
              const double y_lo = std::min({a.y, b.y, c.y}), y_hi = std::max({a.y, b.y, c.y});
              if (py < y_lo || py > y_hi) continue;
              const double z_lo = std::min({a.z, b.z, c.z}), z_hi = std::max({a.z, b.z, c.z});
              if (pz < z_lo || pz > z_hi) continue;
              // 2D point-in-triangle in YZ plane (with slight deterministic offset to avoid edge hits)
              const double qy = py + 1.13e-7, qz = pz + 1.71e-7;
              const double v0y = b.y - a.y, v0z = b.z - a.z;
              const double v1y = c.y - a.y, v1z = c.z - a.z;
              const double det = v0y * v1z - v0z * v1y;
              if (std::fabs(det) < 1e-14) continue;
              const double dy = qy - a.y, dz = qz - a.z;
              const double u = (dy * v1z - dz * v1y) / det;
              const double v = (v0y * dz - v0z * dy) / det;
              if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
                xs.push_back(a.x + u * (b.x - a.x) + v * (c.x - a.x));
              }
            }
            if (xs.size() < 2u) continue;
            std::sort(xs.begin(), xs.end());
            for (size_t k = 0; k + 1u < xs.size(); k += 2u) {
              const int x0 = std::clamp(static_cast<int>(std::ceil((xs[k] - bmin.x) / h)), 1, nx - 2);
              const int x1 = std::clamp(static_cast<int>(std::floor((xs[k + 1u] - bmin.x) / h)), 1, nx - 2);
              for (int ix = x0; ix <= x1; ++ix) occ[id3(ix, iy, iz)] = 1u;
            }
          }
        }
      }
      // 3D Morphological Closing (dilate 1 -> erode 1) seals every inter-segmental seam crack cleanly!
      std::vector<uint8_t> dil(nvox, 0u), clo(nvox, 0u);
      for (int iz = 1; iz < nz - 1; ++iz)
        for (int iy = 1; iy < ny - 1; ++iy)
          for (int ix = 1; ix < nx - 1; ++ix) {
            uint8_t hit = 0u;
            for (int dz = -1; dz <= 1 && !hit; ++dz)
              for (int dy = -1; dy <= 1 && !hit; ++dy)
                for (int dx = -1; dx <= 1 && !hit; ++dx)
                  if (occ[id3(ix + dx, iy + dy, iz + dz)]) hit = 1u;
            dil[id3(ix, iy, iz)] = hit;
          }
      for (int iz = 1; iz < nz - 1; ++iz)
        for (int iy = 1; iy < ny - 1; ++iy)
          for (int ix = 1; ix < nx - 1; ++ix) {
            uint8_t all1 = 1u;
            for (int dz = -1; dz <= 1 && all1; ++dz)
              for (int dy = -1; dy <= 1 && all1; ++dy)
                for (int dx = -1; dx <= 1 && all1; ++dx)
                  if (!dil[id3(ix + dx, iy + dy, iz + dz)]) all1 = 0u;
            clo[id3(ix, iy, iz)] = all1;
          }
      // Convert to signed field (-1 inside, +1 outside) & apply 4 passes of 3D Gaussian blur -> silky Glisson SDF!
      std::vector<float> lsdf(nvox, 1.0f), tmp(nvox, 1.0f);
      for (size_t i = 0; i < nvox; ++i) lsdf[i] = clo[i] ? -1.0f : 1.0f;
      for (int pass = 0; pass < 4; ++pass) {
        for (int iz = 1; iz < nz - 1; ++iz)
          for (int iy = 1; iy < ny - 1; ++iy)
            for (int ix = 1; ix < nx - 1; ++ix)
              tmp[id3(ix, iy, iz)] = 0.25f * lsdf[id3(ix - 1, iy, iz)] + 0.50f * lsdf[id3(ix, iy, iz)] + 0.25f * lsdf[id3(ix + 1, iy, iz)];
        for (int iz = 1; iz < nz - 1; ++iz)
          for (int iy = 1; iy < ny - 1; ++iy)
            for (int ix = 1; ix < nx - 1; ++ix)
              lsdf[id3(ix, iy, iz)] = 0.25f * tmp[id3(ix, iy - 1, iz)] + 0.50f * tmp[id3(ix, iy, iz)] + 0.25f * tmp[id3(ix, iy + 1, iz)];
        for (int iz = 1; iz < nz - 1; ++iz)
          for (int iy = 1; iy < ny - 1; ++iy)
            for (int ix = 1; ix < nx - 1; ++ix)
              tmp[id3(ix, iy, iz)] = 0.25f * lsdf[id3(ix, iy, iz - 1)] + 0.50f * lsdf[id3(ix, iy, iz)] + 0.25f * lsdf[id3(ix, iy, iz + 1)];
        lsdf.swap(tmp);
      }

      // Extract outward-oriented watertight liver surface via Marching Tetrahedra
      TriMesh uliv;
      {
        std::unordered_map<uint64_t, uint32_t> edge_vert;
        edge_vert.reserve(40000u);
        auto get_ev = [&](int x0, int y0, int z0, int x1, int y1, int z1) -> uint32_t {
          uint64_t a = id3(x0, y0, z0), b = id3(x1, y1, z1);
          if (a > b) { std::swap(a, b); std::swap(x0, x1); std::swap(y0, y1); std::swap(z0, z1); }
          const uint64_t ek = (a << 32u) | b;
          auto it = edge_vert.find(ek);
          if (it != edge_vert.end()) return it->second;
          const double v0 = lsdf[a], v1 = lsdf[b];
          const double t = (std::fabs(v1 - v0) > 1e-9) ? std::clamp(-v0 / (v1 - v0), 0.0, 1.0) : 0.5;
          const D3 p{bmin.x + (x0 + (x1 - x0) * t) * h,
                     bmin.y + (y0 + (y1 - y0) * t) * h,
                     bmin.z + (z0 + (z1 - z0) * t) * h};
          const uint32_t vid = static_cast<uint32_t>(uliv.verts.size());
          uliv.verts.push_back(p);
          edge_vert.emplace(ek, vid);
          return vid;
        };
        auto grad_at = [&](const D3& p) -> D3 {
          const int ix = std::clamp(static_cast<int>(std::lround((p.x - bmin.x) / h)), 1, nx - 2);
          const int iy = std::clamp(static_cast<int>(std::lround((p.y - bmin.y) / h)), 1, ny - 2);
          const int iz = std::clamp(static_cast<int>(std::lround((p.z - bmin.z) / h)), 1, nz - 2);
          return {static_cast<double>(lsdf[id3(ix + 1, iy, iz)] - lsdf[id3(ix - 1, iy, iz)]),
                  static_cast<double>(lsdf[id3(ix, iy + 1, iz)] - lsdf[id3(ix, iy - 1, iz)]),
                  static_cast<double>(lsdf[id3(ix, iy, iz + 1)] - lsdf[id3(ix, iy, iz - 1)])};
        };
        auto emit = [&](uint32_t a, uint32_t b, uint32_t c) {
          if (a == b || b == c || a == c) return;
          const D3 cr = cross3(uliv.verts[b] - uliv.verts[a], uliv.verts[c] - uliv.verts[a]);
          const D3 ctr = (uliv.verts[a] + uliv.verts[b] + uliv.verts[c]) * (1.0 / 3.0);
          if (dot3(cr, grad_at(ctr)) >= 0.0) uliv.tris.push_back({a, b, c});
          else uliv.tris.push_back({a, c, b});
        };
        static constexpr int kOff[8][3] = {{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
        static constexpr int kTets[6][4] = {{0,5,1,6},{0,1,2,6},{0,2,3,6},{0,3,7,6},{0,7,4,6},{0,4,5,6}};
        for (int z = 0; z < nz - 1; ++z)
          for (int y = 0; y < ny - 1; ++y)
            for (int x = 0; x < nx - 1; ++x) {
              float cv[8]; int neg = 0;
              for (int k = 0; k < 8; ++k) {
                cv[k] = lsdf[id3(x + kOff[k][0], y + kOff[k][1], z + kOff[k][2])];
                if (cv[k] < 0.0f) ++neg;
              }
              if (neg == 0 || neg == 8) continue;
              for (int ti = 0; ti < 6; ++ti) {
                int in_v[4], out_v[4], ni = 0, no = 0;
                for (int c = 0; c < 4; ++c) {
                  const int cn = kTets[ti][c];
                  if (cv[cn] < 0.0f) in_v[ni++] = cn; else out_v[no++] = cn;
                }
                if (ni == 0 || no == 0) continue;
                auto ev = [&](int ca, int cb) {
                  return get_ev(x + kOff[ca][0], y + kOff[ca][1], z + kOff[ca][2],
                                x + kOff[cb][0], y + kOff[cb][1], z + kOff[cb][2]);
                };
                if (ni == 1) emit(ev(in_v[0], out_v[0]), ev(in_v[0], out_v[1]), ev(in_v[0], out_v[2]));
                else if (no == 1) emit(ev(out_v[0], in_v[0]), ev(out_v[0], in_v[1]), ev(out_v[0], in_v[2]));
                else {
                  const uint32_t e00 = ev(in_v[0], out_v[0]), e01 = ev(in_v[0], out_v[1]);
                  const uint32_t e10 = ev(in_v[1], out_v[0]), e11 = ev(in_v[1], out_v[1]);
                  emit(e00, e01, e11); emit(e00, e11, e10);
                }
              }
            }
        // Keep single largest connected component
        if (!uliv.tris.empty()) {
          const size_t nv = uliv.verts.size();
          std::vector<std::vector<uint32_t>> adj(nv);
          for (const auto& t : uliv.tris) {
            adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
            adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
            adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
          }
          std::vector<int> comp(nv, -1);
          int best_c = -1, cid = 0; size_t best_sz = 0u;
          std::vector<uint32_t> q;
          for (size_t i = 0; i < nv; ++i) {
            if (comp[i] >= 0 || adj[i].empty()) continue;
            q.clear(); q.push_back(static_cast<uint32_t>(i)); comp[i] = cid;
            for (size_t qi = 0; qi < q.size(); ++qi)
              for (uint32_t nb : adj[q[qi]]) if (comp[nb] < 0) { comp[nb] = cid; q.push_back(nb); }
            if (q.size() > best_sz) { best_sz = q.size(); best_c = cid; }
            ++cid;
          }
          std::vector<std::array<uint32_t, 3>> kt;
          for (const auto& t : uliv.tris) if (comp[t[0]] == best_c) kt.push_back(t);
          std::vector<uint32_t> rm(nv, UINT32_MAX);
          std::vector<D3> nv2;
          for (auto& t : kt) for (int k = 0; k < 3; ++k) {
            if (rm[t[k]] == UINT32_MAX) { rm[t[k]] = static_cast<uint32_t>(nv2.size()); nv2.push_back(uliv.verts[t[k]]); }
            t[k] = rm[t[k]];
          }
          uliv.verts = std::move(nv2);
          uliv.tris = std::move(kt);
        }
      }
      taubin_smooth(uliv, 4, 0.34, -0.35);
      if (uliv.tris.size() > 11500u) simplify_qem(uliv, 11500u);
      taubin_smooth(uliv, 2, 0.28, -0.29);

      // Fit smooth F23 -> M25 / F85 transfer on unified liver using live OpenSkeleton thoracic+lumbar landmarks!
      const size_t nv = uliv.verts.size();
      std::vector<D3> pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pm[i] = has_f23_tps ? tps_f23_to_m25.eval(uliv.verts[i]) : uliv.verts[i];
        pa[i] = has_f23_tps ? tps_f23_to_f85.eval(uliv.verts[i]) : uliv.verts[i];
      }
      seat_below_diaphragm(uliv.verts, uliv.tris, duf_f23, 0.0024);
      seat_below_diaphragm(pm, uliv.tris, duf_m25, 0.0024);
      seat_below_diaphragm(pa, uliv.tris, duf_f85, 0.0024);
      total_bone_pushes += enforce_thoracic_bone_clearance(uliv.verts, uliv.tris, bone_f23, abd_ctr_f23, 0.0032, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, uliv.tris, bone_m25, abd_ctr_m25, 0.0032, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, uliv.tris, bone_f85, abd_ctr_f85, 0.0032, false);

      // Gently tuck any peripheral intrahepatic portal/hepatic-vein/bile twig tip strictly inside the glossy
      // unified Glisson's capsule so ZERO stray colored slivers poke out the intact anterior liver face!
      D3 liv_ctr_u{};
      for (const auto& v : uliv.verts) liv_ctr_u = liv_ctr_u + v;
      liv_ctr_u = liv_ctr_u * (1.0 / std::max<double>(1.0, static_cast<double>(nv)));
      auto sample_lsdf = [&](const D3& p) -> float {
        const int ix = std::clamp(static_cast<int>(std::lround((p.x - bmin.x) / h)), 0, nx - 1);
        const int iy = std::clamp(static_cast<int>(std::lround((p.y - bmin.y) / h)), 0, ny - 1);
        const int iz = std::clamp(static_cast<int>(std::lround((p.z - bmin.z) / h)), 0, nz - 1);
        return lsdf[id3(ix, iy, iz)];
      };
      for (size_t k = 0; k < intrahep_built_indices.size(); ++k) {
        auto& bs_s = built[intrahep_built_indices[k]];
        auto& bpf = intrahep_pf_store[k];
        auto& bpm = intrahep_pm_store[k];
        auto& bpa = intrahep_pa_store[k];
        size_t tucked = 0u;
        for (size_t i = 0; i < bpf.size(); ++i) {
          // Only pull peripheral anterior/lateral tips near the liver surface (preserve superior IVC & porta hepatis roots!)
          if (bpf[i].z > liv_ctr_u.z - 0.025 && sample_lsdf(bpf[i]) > -0.25f) {
            D3 shift{};
            for (int it = 0; it < 6; ++it) {
              if (sample_lsdf(bpf[i]) <= -0.35f) break;
              const D3 d = norm3(liv_ctr_u - bpf[i]) * 0.0025;
              bpf[i] = bpf[i] + d;
              shift = shift + d;
            }
            if (len3(shift) > 1e-6) {
              bpm[i] = bpm[i] + shift;
              bpa[i] = bpa[i] + shift;
              bs_s.pos_female[i * 3u + 0u] = static_cast<float>(bpf[i].x);
              bs_s.pos_female[i * 3u + 1u] = static_cast<float>(bpf[i].y);
              bs_s.pos_female[i * 3u + 2u] = static_cast<float>(bpf[i].z);
              ++tucked;
            }
          }
        }
        if (tucked > 0u) {
          quantize_w2(bpf, bpm, false, bs_s.scale_male, bs_s.d_male);
          quantize_w2(bpf, bpa, false, bs_s.scale_age, bs_s.d_age);
        }
      }

      const auto nrm_u = compute_normals(uliv);
      const auto ao_u = bake_organ_ao(uliv, nrm_u);
      const double vol_u = std::fabs(compute_signed_volume_cm3(uliv));
      std::vector<D3> dc_u(nv, D3{0.0, -0.0260, 0.0045});

      bs::anatomy::OrganAtlasStructure su{};
      su.fj_id = "LIV_UNIF";
      su.fma_id = "FMA7197";
      su.name = "Liver_GlissonUnified";
      su.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HepatobiliarySpleen);
      su.role_id = static_cast<uint8_t>(HR::LiverUnifiedCapsule);
      su.material_kind = static_cast<uint8_t>(M::HepaticParenchyma);
      su.side = -1;
      su.hounsfield_units = 60.0f;
      su.volume_cm3_f = static_cast<float>(vol_u);
      su.num_verts = static_cast<uint32_t>(nv);
      su.num_tris = static_cast<uint32_t>(uliv.tris.size());
      su.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        su.pos_female[i * 3u + 0u] = static_cast<float>(uliv.verts[i].x);
        su.pos_female[i * 3u + 1u] = static_cast<float>(uliv.verts[i].y);
        su.pos_female[i * 3u + 2u] = static_cast<float>(uliv.verts[i].z);
      }
      quantize_w2(uliv.verts, pm, false, su.scale_male, su.d_male);
      quantize_w2(uliv.verts, pa, false, su.scale_age, su.d_age);
      quantize_w2(uliv.verts, dc_u, true, su.scale_cycle, su.d_cycle);
      su.mat_id.assign(nv, static_cast<uint8_t>(M::HepaticParenchyma));
      su.ao = ao_u;
      assign_spine_skin(uliv.verts, su);
      su.indices.resize(uliv.tris.size() * 3u);
      for (size_t ti = 0; ti < uliv.tris.size(); ++ti) {
        su.indices[ti * 3u + 0u] = uliv.tris[ti][0];
        su.indices[ti * 3u + 1u] = uliv.tris[ti][1];
        su.indices[ti * 3u + 2u] = uliv.tris[ti][2];
      }
      total_tris_out += uliv.tris.size();
      std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, su.name.c_str(), su.fma_id.c_str(),
                  su.num_verts, su.num_tris, su.volume_cm3_f);
      built.push_back(std::move(su));
    }
    std::printf("[organ_builder] Wave 3 total F23 8-segment Couinaud liver volume = %.0f cm3 (%.2f L)\n",
                total_liver_vol_cm3, total_liver_vol_cm3 * 0.001);

    // ============================================================================================
    // PHASE 4 WAVE 4: GASTROINTESTINAL TRACT (ESOPHAGUS, STOMACH, DUODENUM, JEJUNUM, ILEUM,
    //                 CECUM, VERMIFORM APPENDIX, ASCENDING/TRANSVERSE/DESCENDING/SIGMOID COLON,
    //                 RECTUM, 3 TAENIAE COLI, MESENTERY/MESOCOLON, & GI MESENTERIC VESSELS)
    // ============================================================================================
    std::printf("[organ_builder] Building Phase 4 Wave 4 Gastrointestinal Tract & Mesenteric Vessels...\n");
    using GR = bs::anatomy::GastrointestinalStructureRole;

    // 4.1 Fit Thoraco-Abdomino-Pelvic TPS (`tps_gi_*`) extending thoracic+lumbar landmarks with live
    //     bilateral Hip Bone landmarks (`Pelvis_R` <-> FJ3152, `Pelvis_L` <-> FJ3288) so pelvic GI organs
    //     (Cecum, Appendix, Distal Ileum, Sigmoid Colon, Rectum) seat cleanly inside the dimorphic pelvic bowl!
    std::vector<D3> s_gi_lm = s_lm, tf_gi_lm = tf_lm, tm_gi_lm = tm_lm, ta_gi_lm = ta_lm;
    auto extract_pelvis_lm = [](const std::vector<D3>& pts, double side_sgn) -> std::vector<D3> {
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
    };
    const std::array<std::pair<const char*, std::pair<const char*, double>>, 2> kHipPairs{{
        {"FJ3152", {"Pelvis_R", -1.0}},
        {"FJ3288", {"Pelvis_L", +1.0}},
    }};
    for (const auto& [fj, os_pair] : kHipPairs) {
      TriMesh bp_hip;
      if (!load_bp3d_obj(obj_dir / (std::string(fj) + ".obj"), bp_hip)) continue;
      const auto itf = os_f23.find(os_pair.first);
      const auto itm = os_m25.find(os_pair.first);
      const auto ita = os_f85.find(os_pair.first);
      if (itf == os_f23.end() || itm == os_m25.end() || ita == os_f85.end()) continue;
      const auto ls = extract_pelvis_lm(bp_hip.verts, os_pair.second);
      const auto lf = extract_pelvis_lm(itf->second, os_pair.second);
      const auto lm = extract_pelvis_lm(itm->second, os_pair.second);
      const auto la = extract_pelvis_lm(ita->second, os_pair.second);
      if (ls.size() != lf.size()) continue;
      for (size_t k = 0; k < ls.size(); ++k) {
        s_gi_lm.push_back(ls[k]); tf_gi_lm.push_back(lf[k]); tm_gi_lm.push_back(lm[k]); ta_gi_lm.push_back(la[k]);
      }
    }
    Tps3D tps_gi_f23, tps_gi_m25, tps_gi_f85;
    const bool has_gi_tps = tps_gi_f23.fit(s_gi_lm, tf_gi_lm, 3.8e-3) &&
                            tps_gi_m25.fit(s_gi_lm, tm_gi_lm, 3.8e-3) &&
                            tps_gi_f85.fit(s_gi_lm, ta_gi_lm, 3.8e-3);
    if (has_gi_tps) {
      double gi_rms = 0.0;
      for (size_t k = 0; k < s_gi_lm.size(); ++k) {
        const double e = len3(tps_gi_f23.eval(s_gi_lm[k]) - tf_gi_lm[k]);
        gi_rms += e * e;
      }
      gi_rms = std::sqrt(gi_rms / std::max<size_t>(1u, s_gi_lm.size())) * 1000.0;
      std::printf("[organ_builder] Abdomino-Pelvic GI TPS fitted: landmarks=%zu, F23 RMS=%.2f mm\n",
                  s_gi_lm.size(), gi_rms);
    }

    // Measure L1 & L3 Y-heights in BP3D space so Upper GI (>=L1) locks 100% identically to Wave 1-3 TPS
    // while Lower/Pelvic GI (<=L3) smoothly transitions to the pelvis-anchored GI TPS!
    auto bp_bone_y = [&](const std::string& os_nm, double fb) -> double {
      auto it = bp_bones.find(os_nm);
      if (it == bp_bones.end() || it->second.empty()) return fb;
      double s = 0.0;
      for (const auto& p : it->second) s += p.y;
      return s / static_cast<double>(it->second.size());
    };
    const double y_l1_bp = bp_bone_y("L1", 1.075);
    const double y_l3_bp = bp_bone_y("L3", 1.010);
    const double y_l5_f23 = bone_y("L5", 0.065);
    auto eval_gi_tps = [&](const D3& v, const Tps3D& t_upper, const Tps3D& t_lower) -> D3 {
      if (!has_gi_tps) return t_upper.eval(v);
      const double u = std::clamp((y_l1_bp - v.y) / std::max(0.03, y_l1_bp - y_l3_bp), 0.0, 1.0);
      const double w = u * u * (3.0 - 2.0 * u);
      if (w <= 1e-6) return t_upper.eval(v);
      if (w >= 1.0 - 1e-6) return t_lower.eval(v);
      return t_upper.eval(v) * (1.0 - w) + t_lower.eval(v) * w;
    };

    // Build abdominopelvic bone clearance grids (Thorax + Spine + Sacrum + Coccyx + Pelvis_L/R + Pubic Symphysis)
    struct GiBoneGrid {
      double cell = 0.008;
      struct Sample { D3 pos; D3 norm; uint8_t is_axial; };
      std::vector<Sample> samples;
      std::unordered_map<int64_t, std::vector<uint32_t>> bins;
      D3 pelv_ctr{0.0, -0.02, 0.01};

      void build(const bs::anatomy::ProceduralSkeleton& sk) {
        samples.clear(); bins.clear();
        D3 sac_c{}, pub_c{}; size_t ns = 0u, np = 0u;
        for (const auto& pt : sk.parts) {
          const bool is_spine =
              (pt.name.size() >= 2u && (pt.name[0] == 'T' || pt.name[0] == 'L' || pt.name[0] == 'C') &&
               std::isdigit(static_cast<unsigned char>(pt.name[1]))) ||
              pt.name == "Sacrum" || pt.name == "CoccyxCo1ToCo4";
          const bool is_cage_pelv =
              pt.name == "Sternum" || pt.name.rfind("CostalCartilage", 0) == 0 ||
              pt.name.rfind("Rib", 0) == 0 || pt.name.rfind("Clavicula_", 0) == 0 ||
              pt.name == "Pelvis_L" || pt.name == "Pelvis_R" || pt.name == "PubicSymphysisFibrocartilage";
          if (!is_spine && !is_cage_pelv) continue;
          const size_t nv_p = pt.positions.size() / 3u;
          const size_t step = (nv_p > 5000u) ? 2u : 1u;
          for (size_t i = 0; i < nv_p; i += step) {
            const D3 p{pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]};
            const D3 n = (pt.normals.size() == nv_p * 3u)
                             ? norm3(D3{pt.normals[i * 3u], pt.normals[i * 3u + 1u], pt.normals[i * 3u + 2u]})
                             : D3{0.0, 0.0, 1.0};
            const uint32_t id = static_cast<uint32_t>(samples.size());
            samples.push_back({p, n, static_cast<uint8_t>(is_spine ? 1u : 0u)});
            bins[SurfaceGrid::key(static_cast<int>(std::floor(p.x / cell)),
                                  static_cast<int>(std::floor(p.y / cell)),
                                  static_cast<int>(std::floor(p.z / cell)))].push_back(id);
            if (pt.name == "Sacrum") { sac_c = sac_c + p; ++ns; }
            else if (pt.name == "PubicSymphysisFibrocartilage") { pub_c = pub_c + p; ++np; }
          }
        }
        if (ns > 0u && np > 0u) pelv_ctr = (sac_c * (1.0 / static_cast<double>(ns)) + pub_c * (1.0 / static_cast<double>(np))) * 0.5;
      }

      bool nearest(const D3& q, double max_r, Sample& out_s, double& out_d) const {
        const int cx = static_cast<int>(std::floor(q.x / cell));
        const int cy = static_cast<int>(std::floor(q.y / cell));
        const int cz = static_cast<int>(std::floor(q.z / cell));
        const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
        double best = max_r;
        uint32_t bid = UINT32_MAX;
        for (int dx = -rad; dx <= rad; ++dx)
          for (int dy = -rad; dy <= rad; ++dy)
            for (int dz = -rad; dz <= rad; ++dz) {
              auto it = bins.find(SurfaceGrid::key(cx + dx, cy + dy, cz + dz));
              if (it == bins.end()) continue;
              for (uint32_t id : it->second) {
                const double d = len3(samples[id].pos - q);
                if (d < best) { best = d; bid = id; }
              }
            }
        if (bid == UINT32_MAX) return false;
        out_s = samples[bid]; out_d = best;
        return true;
      }
    };
    GiBoneGrid gbone_f23, gbone_m25, gbone_f85;
    gbone_f23.build(sk_f23);
    gbone_m25.build(sk_m25);
    gbone_f85.build(sk_f85);

    auto enforce_gi_bone_clearance = [&](std::vector<D3>& pts, const std::vector<std::array<uint32_t, 3>>& tris,
                                         const GiBoneGrid& gb, const D3& abd_c, double clr_m, bool is_tube) -> size_t {
      const size_t nv = pts.size();
      if (nv == 0u || gb.samples.empty()) return 0u;
      std::vector<std::vector<uint32_t>> adj;
      if (!tris.empty()) {
        adj.resize(nv);
        for (const auto& t : tris) {
          if (t[0] < nv && t[1] < nv && t[2] < nv) {
            adj[t[0]].push_back(t[1]); adj[t[1]].push_back(t[0]);
            adj[t[1]].push_back(t[2]); adj[t[2]].push_back(t[1]);
            adj[t[2]].push_back(t[0]); adj[t[0]].push_back(t[2]);
          }
        }
      }
      size_t pushed = 0u;
      const std::vector<D3> orig = pts;
      for (int pass = 0; pass < 10; ++pass) {
        size_t hits = 0u;
        for (size_t i = 0; i < nv; ++i) {
          GiBoneGrid::Sample bs{}; double bd = 0.0;
          if (gb.nearest(pts[i], 0.024, bs, bd) && bd < 0.016) {
            const double t_pelv = std::clamp((abd_c.y - bs.pos.y) / std::max(0.08, abd_c.y - gb.pelv_ctr.y), 0.0, 1.0);
            const double cav_z = abd_c.z * (1.0 - t_pelv) + gb.pelv_ctr.z * t_pelv;
            const D3 cav_tgt{0.0, bs.pos.y, cav_z};
            const D3 pdir = (bs.is_axial || is_tube) ? bs.norm : norm3(cav_tgt - bs.pos);
            const double sd = dot3(pts[i] - bs.pos, pdir);
            if (sd < clr_m) {
              pts[i] = pts[i] + pdir * std::min(0.015, clr_m - sd);
              ++hits;
            }
          }
        }
        pushed += hits;
        if (hits == 0u) break;
      }
      if (pushed > 0u && !adj.empty()) {
        std::vector<D3> disp(nv), tmp(nv);
        for (size_t i = 0; i < nv; ++i) disp[i] = pts[i] - orig[i];
        for (int sm = 0; sm < 5; ++sm) {
          for (size_t i = 0; i < nv; ++i) {
            D3 acc = disp[i] * 2.0; double wt = 2.0;
            for (uint32_t nb : adj[i]) { acc = acc + disp[nb]; wt += 1.0; }
            const D3 avg = acc * (1.0 / wt);
            tmp[i] = (len3(disp[i]) > len3(avg)) ? (disp[i] * 0.80 + avg * 0.20) : avg;
          }
          disp.swap(tmp);
        }
        for (size_t i = 0; i < nv; ++i) pts[i] = orig[i] + disp[i];
        for (int pass = 0; pass < 8; ++pass) {
          size_t hits = 0u;
          for (size_t i = 0; i < nv; ++i) {
            GiBoneGrid::Sample bs{}; double bd = 0.0;
            if (gb.nearest(pts[i], 0.024, bs, bd) && bd < 0.016) {
              const double t_pelv = std::clamp((abd_c.y - bs.pos.y) / std::max(0.08, abd_c.y - gb.pelv_ctr.y), 0.0, 1.0);
              const double cav_z = abd_c.z * (1.0 - t_pelv) + gb.pelv_ctr.z * t_pelv;
              const D3 cav_tgt{0.0, bs.pos.y, cav_z};
              const D3 pdir = (bs.is_axial || is_tube) ? bs.norm : norm3(cav_tgt - bs.pos);
              const double sd = dot3(pts[i] - bs.pos, pdir);
              if (sd < clr_m) {
                pts[i] = pts[i] + pdir * std::min(0.014, clr_m - sd);
                ++hits;
              }
            }
          }
          if (hits == 0u) break;
        }
      }
      return pushed;
    };

    // Smooth 4-joint abdominopelvic skinning (`Pelvis <-> Lumbar <-> Thorax <-> Cervical`)
    auto assign_abdominopelvic_skin = [&](const std::vector<D3>& pf, bs::anatomy::OrganAtlasStructure& s) {
      const size_t nv = pf.size();
      s.joint_id.resize(nv); s.joint_id_b.resize(nv); s.joint_w_a.resize(nv);
      constexpr uint8_t jPelv   = static_cast<uint8_t>(bs::anatomy::RigJointId::PelvisRoot);
      constexpr uint8_t jLumbar = static_cast<uint8_t>(bs::anatomy::RigJointId::Lumbar);
      constexpr uint8_t jThorax = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
      constexpr uint8_t jCerv   = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
      for (size_t i = 0; i < nv; ++i) {
        const double y = pf[i].y;
        uint8_t ja = jLumbar, jb = jLumbar;
        double wa = 1.0;
        if (y <= y_l5_f23) {
          ja = jPelv; jb = jPelv; wa = 1.0;
        } else if (y < y_l3) {
          const double t = std::clamp((y - y_l5_f23) / std::max(0.02, y_l3 - y_l5_f23), 0.0, 1.0);
          ja = jPelv; jb = jLumbar; wa = 1.0 - t;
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
        s.joint_id[i] = ja; s.joint_id_b[i] = jb;
        s.joint_w_a[i] = static_cast<uint8_t>(std::clamp(std::lround(wa * 255.0), 0L, 255L));
      }
    };

    // Assemble deduplicated FJs for Jejunum (23 coils), Ileum (31 coils excl. FJ2599 Cecum),
    // GI Arterial Arcade (excl. FJ3432 & FJ3594 already in Wave 3), and GI Venous Arcade
    std::vector<std::string> kJejunumFjs, kIleumFjs;
    for (int id = 2606; id <= 2628; ++id) kJejunumFjs.push_back("FJ" + std::to_string(id));
    for (int id = 2574; id <= 2605; ++id) {
      if (id == 2599) continue;  // FJ2599 is Cecum / Ileocecal Junction
      kIleumFjs.push_back("FJ" + std::to_string(id));
    }
    const std::vector<std::string> kGiArterialFjs = {
        "FJ3499",  // Left gastric artery
        "FJ3596",  // Right gastroepiploic artery
        "FJ3409", "FJ3557", "FJ3401", "FJ3546", "FJ3446",  // Sup & Inf pancreaticoduodenal arteries
        "FJ3644", "FJ1928", "FJ2011", "FJ3437",            // SMA trunk + jejunal/ileal branches
        "FJ3439", "FJ2034", "FJ3414", "FJ3406", "FJ3553", "FJ3410", "FJ2025",  // Ileocolic + cecal + appendicular
        "FJ3590", "FJ3542",                                // Right colic + middle colic arteries
        "FJ3442", "FJ3494", "FJ3399", "FJ3428", "FJ3534", "FJ3638", "FJ3656",  // IMA + left colic + marginal + sigmoid + sup rectal
    };
    const std::vector<std::string> kGiVenousFjs = {
        "FJ3500", "FJ3595", "FJ3597", "FJ3502",            // Left/Right gastric & gastroepiploic veins
        "FJ3545", "FJ3646", "FJ3655",                      // Pancreaticoduodenal veins
        "FJ3438", "FJ3415", "FJ3440", "FJ3591", "FJ3543",  // Ileal, ileocolic, right & middle colic veins
        "FJ3400", "FJ3429", "FJ3495", "FJ3639", "FJ3657",  // Left colic, sigmoid & superior rectal veins
    };

    struct Wave4Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      GR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      bool subdivide_1x;
      bool per_branch_tree;
      bool seat_diaph;
      std::vector<std::string> fj_ids;
    };

    const std::vector<Wave4Spec> wave4_specs = {
        {"GI_ESOPH", "FMA7131",  "GI_Esophagus",             GR::Esophagus,             M::GiEsophagusMucosa,  0,  38.0f,  2400u, 2, true,  false, false, {"FJ2563"}},
        {"GI_STOM",  "FMA7148",  "GI_Stomach",               GR::Stomach,               M::GiStomachWall,      1,  32.0f,  5200u, 2, true,  false, true,  {"FJ2564"}},
        {"GI_DUOD",  "FMA7206",  "GI_Duodenum",              GR::Duodenum,              M::GiSmallIntestine,   0,  28.0f,  4200u, 2, true,  false, false, {"FJ2573"}},
        {"GI_JEJ",   "FMA7207",  "GI_Jejunum",               GR::Jejunum,               M::GiSmallIntestine,   1,  25.0f,  9600u, 1, true,  false, false, kJejunumFjs},
        {"GI_ILE",   "FMA7208",  "GI_Ileum",                 GR::Ileum,                 M::GiSmallIntestine,   0,  25.0f, 11200u, 1, true,  false, false, kIleumFjs},
        {"GI_CEC",   "FMA14541", "GI_CecumIleocecal",        GR::Cecum,                 M::GiColonWall,       -1,  18.0f,  1200u, 2, true,  false, false, {"FJ2599"}},
        {"GI_ASC",   "FMA14545", "GI_AscendingColon",        GR::AscendingColon,        M::GiColonWall,       -1,  15.0f,  5400u, 2, true,  false, true,  {"FJ2566"}},
        {"GI_APP",   "FMA14542", "GI_VermiformAppendix",     GR::VermiformAppendix,     M::GiColonWall,       -1,  24.0f,  1400u, 2, true,  false, false, {"FJ2565"}},
        {"GI_TRANS", "FMA14546", "GI_TransverseColon",       GR::TransverseColon,       M::GiColonWall,        0,  14.0f,  5400u, 2, true,  false, true,  {"FJ2572"}},
        {"GI_DESC",  "FMA14547", "GI_DescendingSigmoidColon",GR::DescendingSigmoidColon,M::GiColonWall,        1,  15.0f,  7200u, 2, true,  false, true,  {"FJ2567"}},
        {"GI_RECT",  "FMA14544", "GI_Rectum",                GR::Rectum,                M::GiRectumWall,       0,  36.0f,  3200u, 2, true,  false, false, {"FJ2571"}},
        {"GI_TAEN",  "FMA15041", "GI_TaeniaeColi",           GR::TaeniaeColi,           M::GiTaeniaColi,       0,  45.0f,  5200u, 1, false, true,  false, {"FJ2568", "FJ2569", "FJ2570"}},
        {"GI_MES",   "FMA20570", "GI_MesenteryAndMesocolon", GR::MesenteryPeritoneum,   M::GiMesenteryAdipose, 0, -75.0f,  9800u, 3, false, true,  false, {"FJ3396", "FJ3397", "FJ3398"}},
        {"GI_ART",   "FMA14749", "GI_MesentericArteries",    GR::GiArterialArcade,      M::SystemicArtery,     0,  44.0f,  7200u, 0, false, true,  false, kGiArterialFjs},
        {"GI_VEIN",  "FMA15396", "GI_MesentericVeins",       GR::GiVenousArcade,        M::PortalVein,         0,  40.0f,  5400u, 0, false, true,  false, kGiVenousFjs},
    };

    // Track AscendingColon/Cecum vertices for Appendix seating AND full Colon surface grid for Taeniae Coli hug!
    std::vector<D3> cecal_pts_f23, cecal_pts_m25, cecal_pts_f85;
    SurfaceGrid colon_grid_f23, colon_grid_m25, colon_grid_f85;
    colon_grid_f23.cell = 0.010; colon_grid_m25.cell = 0.010; colon_grid_f85.cell = 0.010;
    double total_gi_vol_cm3 = 0.0;

    for (const auto& sp : wave4_specs) {
      TriMesh raw;
      if (sp.per_branch_tree) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(180u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          // For Mesentery (FJ3396 is 37k tris vs 1.4k for FJ3397/3398), keep smooth organic fold resolution!
          const size_t cap = (fj == "FJ3396") ? 8200u : ((fj == "FJ2568" || fj == "FJ2569" || fj == "FJ2570") ? 1800u : per_br);
          if (part.tris.size() > cap) simplify_qem(part, cap);
          if (sp.taubin_iters > 0) taubin_smooth(part, sp.taubin_iters, 0.28, -0.29);
          append_mesh(raw, part);
        }
      } else {
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          append_mesh(raw, part);
        }
        if (sp.subdivide_1x) subdivide_once_smooth(raw, 2);
        else weld_duplicate_verts(raw, 1e-5);
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.24, -0.25);
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = eval_gi_tps(raw.verts[i], tps_f23, tps_gi_f23);
        pm[i] = eval_gi_tps(raw.verts[i], tps_m25, tps_gi_m25);
        pa[i] = eval_gi_tps(raw.verts[i], tps_f85, tps_gi_f85);
      }

      // Gently seat the proximal base of Vermiform Appendix onto the posteromedial Cecum / Ascending Colon pouch!
      if (sp.role == GR::VermiformAppendix && !cecal_pts_f23.empty()) {
        auto seat_app = [](std::vector<D3>& app, const std::vector<D3>& cec) {
          double best_d = 1e9;
          D3 best_a{}, best_c{};
          for (const auto& a : app) {
            for (size_t j = 0; j < cec.size(); j += 4u) {
              const double d = len3(a - cec[j]);
              if (d < best_d) { best_d = d; best_a = a; best_c = cec[j]; }
            }
          }
          if (best_d > 0.0018 && best_d < 0.018) {
            const D3 shift = norm3(best_c - best_a) * (best_d - 0.0008);
            for (auto& p : app) p = p + shift;
          }
        };
        seat_app(pf, cecal_pts_f23);
        seat_app(pm, cecal_pts_m25);
        seat_app(pa, cecal_pts_f85);
      }

      // Seat Stomach fundus & Hepatic/Splenic Colon Flexures strictly below the live Thoracic Diaphragm domes!
      if (sp.seat_diaph) {
        seat_below_diaphragm(pf, raw.tris, duf_f23, 0.0024);
        seat_below_diaphragm(pm, raw.tris, duf_m25, 0.0024);
        seat_below_diaphragm(pa, raw.tris, duf_f85, 0.0024);
      }

      // Enforce complete abdominopelvic bone cortical clearance (Ribs, Sternum, Spine C2-L5, Sacrum, Coccyx, Pelvis_L/R!)
      const bool is_tube_v = (sp.role == GR::Esophagus || sp.role == GR::GiArterialArcade ||
                              sp.role == GR::GiVenousArcade || sp.role == GR::TaeniaeColi);
      const double gi_clr = (sp.role == GR::Rectum || sp.role == GR::Duodenum) ? 0.0034 : 0.0028;
      total_bone_pushes += enforce_gi_bone_clearance(pf, raw.tris, gbone_f23, abd_ctr_f23, gi_clr, is_tube_v);
      total_bone_pushes += enforce_gi_bone_clearance(pm, raw.tris, gbone_m25, abd_ctr_m25, gi_clr, is_tube_v);
      total_bone_pushes += enforce_gi_bone_clearance(pa, raw.tris, gbone_f85, abd_ctr_f85, gi_clr, is_tube_v);

      if (sp.role == GR::Cecum || sp.role == GR::AscendingColon) {
        cecal_pts_f23.insert(cecal_pts_f23.end(), pf.begin(), pf.end());
        cecal_pts_m25.insert(cecal_pts_m25.end(), pm.begin(), pm.end());
        cecal_pts_f85.insert(cecal_pts_f85.end(), pa.begin(), pa.end());
      }
      if (sp.role == GR::Cecum || sp.role == GR::AscendingColon ||
          sp.role == GR::TransverseColon || sp.role == GR::DescendingSigmoidColon) {
        const auto nf_c = compute_normals(TriMesh{pf, raw.tris});
        const auto nm_c = compute_normals(TriMesh{pm, raw.tris});
        const auto na_c = compute_normals(TriMesh{pa, raw.tris});
        for (size_t i = 0; i < nv; ++i) {
          colon_grid_f23.add(pf[i], nf_c[i]);
          colon_grid_m25.add(pm[i], nm_c[i]);
          colon_grid_f85.add(pa[i], na_c[i]);
        }
      }

      // Snap any protruding Taeniae Coli ribbon flaps (e.g., distal cecal tab > 3 mm off colon wall!) cleanly
      // onto the live haustrated colon surface so all 3 pearlescent bands hug the colon seamlessly!
      if (sp.role == GR::TaeniaeColi && !colon_grid_f23.samples.empty()) {
        auto hug_colon = [](std::vector<D3>& pts, const SurfaceGrid& cg) {
          for (auto& p : pts) {
            D3 cp{}, cn{}; double cd = 0.0;
            if (cg.nearest(p, 0.035, cp, cn, cd)) {
              const double sd = dot3(p - cp, cn);
              if (cd > 0.0028 || sd < 0.00025) {
                p = cp + cn * 0.00055;
              }
            }
          }
        };
        hug_colon(pf, colon_grid_f23);
        hug_colon(pm, colon_grid_m25);
        hug_colon(pa, colon_grid_f85);
        // Trim any detached orphan taenia triangles far (> 12 mm) from the colon wall
        std::vector<std::array<uint32_t, 3>> keep_t;
        keep_t.reserve(raw.tris.size());
        for (const auto& t : raw.tris) {
          D3 cp{}, cn{}; double d0 = 9.0, d1 = 9.0, d2 = 9.0;
          const bool o0 = colon_grid_f23.nearest(pf[t[0]], 0.012, cp, cn, d0);
          const bool o1 = colon_grid_f23.nearest(pf[t[1]], 0.012, cp, cn, d1);
          const bool o2 = colon_grid_f23.nearest(pf[t[2]], 0.012, cp, cn, d2);
          if (o0 && o1 && o2 && len3(pf[t[1]] - pf[t[0]]) < 0.016 && len3(pf[t[2]] - pf[t[1]]) < 0.016) {
            keep_t.push_back(t);
          }
        }
        if (!keep_t.empty()) raw.tris = std::move(keep_t);
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

      // Authentic physiological `d_cycle` motion:
      //   - Stomach: postprandial receptive relaxation / fundus & body radial distension (+14%)
      //   - Esophagus/Bowel: gentle radial peristaltic wave + subtle superior diaphragmatic descent
      D3 ctr_f{};
      for (const auto& p : pf) ctr_f = ctr_f + p;
      ctr_f = ctr_f * (1.0 / static_cast<double>(nv));
      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == GR::Stomach) {
          const D3 rel = pf[i] - ctr_f;
          // Anchor cardia (top-medial) & pylorus (right-inferior), distend fundus + greater curvature!
          const double w_body = std::clamp(0.45 + 0.55 * std::clamp((pf[i].x - (ctr_f.x - 0.02)) / 0.06, 0.0, 1.0), 0.25, 1.0);
          dc[i] = rel * (0.145 * w_body) + D3{0.0, -0.006, 0.008 * w_body};
        } else if (sp.role == GR::Esophagus) {
          const double wv = std::sin(pf[i].y * 65.0) * 0.0012;
          dc[i] = nrm_f23[i] * wv;
        } else if (sp.role == GR::Duodenum || sp.role == GR::Jejunum || sp.role == GR::Ileum) {
          const double wv = std::sin((pf[i].x + pf[i].y * 1.4) * 95.0) * 0.0016;
          dc[i] = nrm_f23[i] * wv + D3{0.0, -0.0035, 0.0015};
        } else if (sp.role == GR::AscendingColon || sp.role == GR::TransverseColon ||
                   sp.role == GR::DescendingSigmoidColon || sp.role == GR::Cecum ||
                   sp.role == GR::VermiformAppendix || sp.role == GR::Rectum) {
          const double wv = std::sin((pf[i].x * 1.2 + pf[i].y * 1.1) * 70.0) * 0.0018;
          const double w_sup = std::clamp((pf[i].y - y_l5_f23) / 0.24, 0.0, 1.0);
          dc[i] = nrm_f23[i] * wv + D3{0.0, -0.0070 * w_sup, 0.0020 * w_sup};
        } else {
          dc[i] = {0.0, -0.0030, 0.0010};
        }
      }

      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (sp.role != GR::TaeniaeColi && sp.role != GR::MesenteryPeritoneum &&
          sp.role != GR::GiArterialArcade && sp.role != GR::GiVenousArcade) {
        total_gi_vol_cm3 += vol_cm3;
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::Gastrointestinal);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(vol_cm3);
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(raw.tris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_w2(pf, pm, false, s.scale_male, s.d_male);
      quantize_w2(pf, pa, false, s.scale_age, s.d_age);
      quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
      s.ao = ao_f23;
      assign_abdominopelvic_skin(pf, s);
      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }
    std::printf("[organ_builder] Wave 4 total F23 luminal GI organ volume = %.0f cm3 (%.2f L)\n",
                total_gi_vol_cm3, total_gi_vol_cm3 * 0.001);

    // ============================================================================================
    // PHASE 4 WAVE 5: RENAL, URINARY & ADRENAL SYSTEM (BILATERAL KIDNEYS, ADRENAL GLANDS,
    //                 URETERS W/ RENAL PELVIS & CALYCES, URINARY BLADDER, DIMORPHIC URETHRA,
    //                 RENAL/INTRARENAL/SUPRARENAL & COMMON ILIAC ARTERIES + VEINS)
    // ============================================================================================
    std::printf("[organ_builder] Building Phase 4 Wave 5 Renal, Urinary & Adrenal System...\n");
    using NR = bs::anatomy::RenalStructureRole;

    // Deduplicated arterial & venous trees (EXCLUDING duplicate proximal trunks FJ2046 & FJ2038
    // AND excluding unlabelled extraparenchymal lateral/posterior stubs FJ2042..FJ2054!)
    const std::vector<std::string> kRenalArteryFjs = {
        "FJ3476",  // Left main renal artery trunk (connects directly to Abdominal Aorta)
        "FJ3458", "FJ3459", "FJ3460", "FJ3461", "FJ3462", "FJ3463",  // Left anterior division
        "FJ3473", "FJ3474", "FJ3475",                                // Left posterior division
        "FJ3481",                                                    // Left ureteric branch
        "FJ3576",  // Right main renal artery trunk (connects directly to Abdominal Aorta)
        "FJ3558", "FJ3559", "FJ3560", "FJ3561", "FJ3562", "FJ3563",  // Right anterior division
        "FJ3573", "FJ3574", "FJ3575",                                // Right posterior division
        "FJ3581", "FJ3582",                                          // Right ureteric branches
    };
    const std::vector<std::string> kRenalVeinFjs = {
        "FJ3477", "FJ3478",  // Left renal vein (anterior to Aorta) + intrarenal venous tree
        "FJ3577", "FJ3578",  // Right renal vein + intrarenal venous tree
    };
    const std::vector<std::string> kSuprarenalArteryFjs = {"FJ3467", "FJ3472", "FJ3584", "FJ3586"};
    const std::vector<std::string> kSuprarenalVeinFjs   = {"FJ3480", "FJ3580"};
    const std::vector<std::string> kCommonIliacArtFjs   = {"FJ3464", "FJ3565"};
    const std::vector<std::string> kCommonIliacVeinFjs  = {"FJ3465", "FJ3566"};

    struct Wave5Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      NR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      int subdiv_passes;
      bool per_branch_tree;
      std::vector<std::string> fj_ids;
    };

    const std::vector<Wave5Spec> wave5_specs = {
        {"RN_LKID", "FMA7205",  "Renal_LeftKidney",         NR::LeftKidney,         M::RenalCapsule,       1, 48.0f, 5200u, 3, 1, false, {"FJ3145"}},
        {"RN_RKID", "FMA7204",  "Renal_RightKidney",        NR::RightKidney,        M::RenalCapsule,      -1, 48.0f, 4800u, 3, 1, false, {"FJ3147"}},
        {"RN_LADR", "FMA15630", "Renal_LeftAdrenalGland",   NR::LeftAdrenal,        M::AdrenalGland,       1, 22.0f, 2400u, 2, 0, false, {"FJ3129"}},
        {"RN_RADR", "FMA15629", "Renal_RightAdrenalGland",  NR::RightAdrenal,       M::AdrenalGland,      -1, 22.0f, 2200u, 2, 0, false, {"FJ3130"}},
        {"RN_LURE", "FMA15572", "Renal_LeftUreterPelvis",   NR::LeftUreterPelvis,   M::RenalPelvisUreter,  1, 30.0f, 4000u, 1, 1, false, {"FJ3144"}},
        {"RN_RURE", "FMA15571", "Renal_RightUreterPelvis",  NR::RightUreterPelvis,  M::RenalPelvisUreter, -1, 30.0f, 3800u, 1, 1, false, {"FJ3146"}},
        {"RN_BLAD", "FMA15900", "Renal_UrinaryBladder",     NR::UrinaryBladder,     M::UrinaryBladderWall, 0, 20.0f, 3800u, 6, 2, false, {"FJ3149"}},
        {"RN_RART", "FMA14751", "Renal_Arteries",           NR::RenalArteryTree,    M::SystemicArtery,     0, 44.0f, 6400u, 1, 0, true,  kRenalArteryFjs},
        {"RN_RVEI", "FMA14331", "Renal_Veins",              NR::RenalVeinTree,      M::SystemicVein,       0, 40.0f, 5600u, 1, 0, true,  kRenalVeinFjs},
        {"RN_SART", "FMA14757", "Renal_SuprarenalArteries", NR::SuprarenalArteries, M::SystemicArtery,     0, 42.0f, 2200u, 1, 0, true,  kSuprarenalArteryFjs},
        {"RN_SVEI", "FMA14341", "Renal_SuprarenalVeins",    NR::SuprarenalVeins,    M::SystemicVein,       0, 38.0f, 1600u, 1, 0, true,  kSuprarenalVeinFjs},
        {"RN_CIAR", "FMA14765", "Renal_CommonIliacArteries",NR::CommonIliacArteries,M::SystemicArtery,     0, 44.0f, 2000u, 2, 1, true,  kCommonIliacArtFjs},
        {"RN_CIVE", "FMA14337", "Renal_CommonIliacVeins",   NR::CommonIliacVeins,   M::SystemicVein,       0, 40.0f, 2200u, 2, 1, true,  kCommonIliacVeinFjs},
    };

    // Track warped Left/Right Kidney capsules so peripheral intrarenal twigs tuck cleanly inside
    // intact kidneys (ZERO stray slivers poking through lateral/anterior/posterior renal cortex!)
    struct KidneyCapsuleGuide {
      SurfaceGrid grid;
      D3 ctr{};
      double min_x = 0.0, max_x = 0.0, min_y = 0.0, max_y = 0.0;
      int8_t side = 0;  // +1 = Left (+X), -1 = Right (-X)
      bool valid = false;
    };
    KidneyCapsuleGuide lkid_f23, lkid_m25, lkid_f85;
    KidneyCapsuleGuide rkid_f23, rkid_m25, rkid_f85;
    lkid_f23.grid.cell = lkid_m25.grid.cell = lkid_f85.grid.cell = 0.008;
    rkid_f23.grid.cell = rkid_m25.grid.cell = rkid_f85.grid.cell = 0.008;

    auto record_kidney_guide = [](KidneyCapsuleGuide& g, const std::vector<D3>& pts,
                                  const std::vector<std::array<uint32_t, 3>>& tris, int8_t side) {
      g.side = side;
      g.ctr = {};
      g.min_x = 1e9; g.max_x = -1e9; g.min_y = 1e9; g.max_y = -1e9;
      const auto nrm = compute_normals(TriMesh{pts, tris});
      for (size_t i = 0; i < pts.size(); ++i) {
        g.ctr = g.ctr + pts[i];
        g.min_x = std::min(g.min_x, pts[i].x); g.max_x = std::max(g.max_x, pts[i].x);
        g.min_y = std::min(g.min_y, pts[i].y); g.max_y = std::max(g.max_y, pts[i].y);
        g.grid.add(pts[i], nrm[i]);
      }
      g.ctr = g.ctr * (1.0 / std::max<double>(1.0, static_cast<double>(pts.size())));
      g.valid = !pts.empty();
    };

    // Tuck peripheral intrarenal branch tips strictly >= 2.6 mm inside the outer kidney capsule
    // while leaving the medial renal hilum entrance (x closer to midline) 100% untouched!
    auto tuck_intrarenal_tips = [](std::vector<D3>& pts, const KidneyCapsuleGuide& kg) {
      if (!kg.valid) return;
      for (auto& p : pts) {
        // Check if vertex is in the kidney vertical & lateral zone (strictly away from medial hilum!)
        const bool on_side = (kg.side > 0) ? (p.x > kg.ctr.x - 0.012) : (p.x < kg.ctr.x + 0.012);
        if (!on_side) continue;
        if (p.y < kg.min_y - 0.004 || p.y > kg.max_y + 0.004) continue;
        D3 kp{}, kn{}; double kd = 0.0;
        if (kg.grid.nearest(p, 0.014, kp, kn, kd)) {
          // Only tuck against non-hilar outer cortex (skip medial hilum face where vessels/pelvis enter!)
          const bool medial_hilum = (kg.side > 0) ? (kn.x < -0.55) : (kn.x > 0.55);
          if (medial_hilum) continue;
          const double sd = dot3(p - kp, kn);
          if (sd > -0.0026) {
            const D3 to_c = norm3(kg.ctr - p);
            const double push = std::min(0.010, sd + 0.0030);
            p = p + (to_c * 0.65 - kn * 0.35) * push;
          }
        }
      }
    };

    D3 bladder_neck_f23{}, bladder_neck_m25{}, bladder_neck_f85{};
    D3 bladder_ctr_f23{}, bladder_ctr_m25{}, bladder_ctr_f85{};
    double total_renal_vol_cm3 = 0.0;

    for (const auto& sp : wave5_specs) {
      TriMesh raw;
      if (sp.per_branch_tree) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(200u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          // Subdivide coarse main renal & common iliac trunks once so cylindrical walls stay silky-smooth!
          const bool main_trunk = (fj == "FJ3476" || fj == "FJ3576" || fj == "FJ3477" || fj == "FJ3577" ||
                                   fj == "FJ3464" || fj == "FJ3565" || fj == "FJ3465" || fj == "FJ3566");
          if (main_trunk || sp.subdiv_passes > 0) subdivide_once_smooth(part, 1);
          const size_t cap = (fj == "FJ3478" || fj == "FJ3578") ? 2400u : (main_trunk ? 1050u : per_br);
          if (part.tris.size() > cap) simplify_qem(part, cap);
          if (sp.taubin_iters > 0) taubin_smooth(part, sp.taubin_iters, 0.24, -0.25);
          append_mesh(raw, part);
        }
      } else {
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          append_mesh(raw, part);
        }
        weld_duplicate_verts(raw, 1e-5);
        for (int p = 0; p < sp.subdiv_passes; ++p) subdivide_once_smooth(raw, 2);
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.25, -0.26);
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = eval_gi_tps(raw.verts[i], tps_f23, tps_gi_f23);
        pm[i] = eval_gi_tps(raw.verts[i], tps_m25, tps_gi_m25);
        pa[i] = eval_gi_tps(raw.verts[i], tps_f85, tps_gi_f85);
      }

      // Enforce complete retroperitoneal & retropubic bone clearance (Ribs 11-12, T11-L5, Sacrum, Pelvis_L/R, Pubic Symphysis!)
      const bool is_renal_tube = (sp.role == NR::LeftUreterPelvis || sp.role == NR::RightUreterPelvis ||
                                  sp.role == NR::RenalArteryTree || sp.role == NR::RenalVeinTree ||
                                  sp.role == NR::SuprarenalArteries || sp.role == NR::SuprarenalVeins ||
                                  sp.role == NR::CommonIliacArteries || sp.role == NR::CommonIliacVeins);
      const double rn_clr = (sp.role == NR::UrinaryBladder) ? 0.0036 : 0.0030;
      total_bone_pushes += enforce_gi_bone_clearance(pf, raw.tris, gbone_f23, abd_ctr_f23, rn_clr, is_renal_tube);
      total_bone_pushes += enforce_gi_bone_clearance(pm, raw.tris, gbone_m25, abd_ctr_m25, rn_clr, is_renal_tube);
      total_bone_pushes += enforce_gi_bone_clearance(pa, raw.tris, gbone_f85, abd_ctr_f85, rn_clr, is_renal_tube);

      if (sp.role == NR::LeftKidney) {
        record_kidney_guide(lkid_f23, pf, raw.tris, +1);
        record_kidney_guide(lkid_m25, pm, raw.tris, +1);
        record_kidney_guide(lkid_f85, pa, raw.tris, +1);
      } else if (sp.role == NR::RightKidney) {
        record_kidney_guide(rkid_f23, pf, raw.tris, -1);
        record_kidney_guide(rkid_m25, pm, raw.tris, -1);
        record_kidney_guide(rkid_f85, pa, raw.tris, -1);
      } else if (sp.role == NR::LeftUreterPelvis) {
        tuck_intrarenal_tips(pf, lkid_f23);
        tuck_intrarenal_tips(pm, lkid_m25);
        tuck_intrarenal_tips(pa, lkid_f85);
      } else if (sp.role == NR::RightUreterPelvis) {
        tuck_intrarenal_tips(pf, rkid_f23);
        tuck_intrarenal_tips(pm, rkid_m25);
        tuck_intrarenal_tips(pa, rkid_f85);
      } else if (sp.role == NR::RenalArteryTree || sp.role == NR::RenalVeinTree) {
        tuck_intrarenal_tips(pf, lkid_f23); tuck_intrarenal_tips(pf, rkid_f23);
        tuck_intrarenal_tips(pm, lkid_m25); tuck_intrarenal_tips(pm, rkid_m25);
        tuck_intrarenal_tips(pa, lkid_f85); tuck_intrarenal_tips(pa, rkid_f85);
      } else if (sp.role == NR::UrinaryBladder) {
        // Record exact inferior bladder neck centroid (bottom 14% vertices) for seamless Urethra attachment!
        auto find_neck = [](const std::vector<D3>& pts, D3& out_ctr, D3& out_neck) {
          out_ctr = {};
          double ymn = 1e9, ymx = -1e9;
          for (const auto& p : pts) {
            out_ctr = out_ctr + p;
            ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y);
          }
          out_ctr = out_ctr * (1.0 / std::max<double>(1.0, static_cast<double>(pts.size())));
          const double y_thr = ymn + 0.14 * std::max(0.01, ymx - ymn);
          D3 ns{}; size_t nc = 0u;
          for (const auto& p : pts) {
            if (p.y <= y_thr) { ns = ns + p; ++nc; }
          }
          out_neck = (nc > 0u) ? (ns * (1.0 / static_cast<double>(nc))) : D3{out_ctr.x, ymn, out_ctr.z};
          out_neck.y = ymn + 0.002;  // Seat 2 mm into inferior trigone wall for watertight visual continuity!
        };
        find_neck(pf, bladder_ctr_f23, bladder_neck_f23);
        find_neck(pm, bladder_ctr_m25, bladder_neck_m25);
        find_neck(pa, bladder_ctr_f85, bladder_neck_f85);
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

      // Authentic Wave 5 physiological `d_cycle` motion:
      //   - UrinaryBladder: full superior-anterior detrusor dome expansion (+34 mm up toward umbilicus,
      //     +24% lateral/anterior swell) while inferior trigone & neck stay firmly anchored to pelvic floor!
      //   - Kidneys, Adrenals & proximal Renal Vessels/Pelvis: respiratory descent (-14 mm on deep inspiration)
      //   - Common Iliac Arteries/Veins: Windkessel systolic radial pulse
      D3 ctr_f{};
      double y_min_f = 1e9, y_max_f = -1e9;
      for (const auto& p : pf) {
        ctr_f = ctr_f + p;
        y_min_f = std::min(y_min_f, p.y);
        y_max_f = std::max(y_max_f, p.y);
      }
      ctr_f = ctr_f * (1.0 / static_cast<double>(nv));
      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == NR::UrinaryBladder) {
          const double rel_y = std::clamp((pf[i].y - y_min_f) / std::max(0.015, y_max_f - y_min_f), 0.0, 1.0);
          const double w_dome = rel_y * rel_y * (3.0 - 2.0 * rel_y);
          const D3 rel = pf[i] - ctr_f;
          // Expand dome superiorly (+34 mm) & radially (+24% X, +16% Z), pinning the posterior-inferior trigone!
          dc[i] = {rel.x * (0.24 * w_dome),
                   0.0340 * w_dome + std::max(0.0, rel.y) * (0.18 * w_dome),
                   std::max(-0.002, rel.z * 0.16 * w_dome) + 0.0055 * w_dome};
        } else if (sp.role == NR::LeftKidney || sp.role == NR::RightKidney ||
                   sp.role == NR::LeftAdrenal || sp.role == NR::RightAdrenal ||
                   sp.role == NR::SuprarenalArteries || sp.role == NR::SuprarenalVeins) {
          // Retroperitoneal kidneys & adrenals descend ~14 mm with diaphragm inspiration!
          dc[i] = {0.0, -0.0140, 0.0020};
        } else if (sp.role == NR::LeftUreterPelvis || sp.role == NR::RightUreterPelvis) {
          // Proximal renal pelvis rides down with kidney while distal UVJ stays anchored to bladder trigone!
          const double w_sup = std::clamp((pf[i].y - y_min_f) / std::max(0.04, y_max_f - y_min_f), 0.0, 1.0);
          dc[i] = {0.0, -0.0135 * w_sup * w_sup, 0.0018 * w_sup};
        } else if (sp.role == NR::RenalArteryTree || sp.role == NR::RenalVeinTree) {
          // Medial aortic/IVC ostia anchored, lateral hilar branches track renal excursion + arterial pulse!
          const double w_lat = std::clamp((std::fabs(pf[i].x) - 0.014) / 0.045, 0.0, 1.0);
          const double pulse = (sp.role == NR::RenalArteryTree) ? 0.00045 : 0.00020;
          dc[i] = nrm_f23[i] * pulse + D3{0.0, -0.0125 * w_lat, 0.0015 * w_lat};
        } else if (sp.role == NR::CommonIliacArteries) {
          dc[i] = nrm_f23[i] * 0.00055;
        } else {
          dc[i] = nrm_f23[i] * 0.00025;
        }
      }

      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (sp.role == NR::LeftKidney || sp.role == NR::RightKidney ||
          sp.role == NR::LeftAdrenal || sp.role == NR::RightAdrenal ||
          sp.role == NR::UrinaryBladder) {
        total_renal_vol_cm3 += vol_cm3;
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::RenalUrinary);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(vol_cm3);
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(raw.tris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_w2(pf, pm, false, s.scale_male, s.d_male);
      quantize_w2(pf, pa, false, s.scale_age, s.d_age);
      quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
      s.ao = ao_f23;
      assign_abdominopelvic_skin(pf, s);
      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }

    // Synthesize watertight, smooth, dimorphic adult `Renal_Urethra` (FMA19667) seated directly into the
    // live TPS-warped inferior Urinary Bladder neck (`bladder_neck_*`):
    //   - Female 23y baseline: textbook 38 mm straight/gently anteroinferior retropubic muscular urethra
    //   - Male 25y morph: 58 mm internal pelvic (prostatic + membranous + proximal bulbar) urethra curving
    //     under the pubic arch (strictly internal inside pelvic floor, 100% compatible with FULL & CENSORED!)
    //   - 85y Aging: subtle 3.5 mm pelvic floor descent & neck tapering
    {
      constexpr int kRings = 24;
      constexpr int kSegs = 20;
      const size_t nv = static_cast<size_t>((kRings + 1) * kSegs + 2);
      auto build_urethra_verts = [&](const D3& neck, bool is_male, bool is_old) -> std::vector<D3> {
        std::vector<D3> pts(nv);
        const double len_m = is_male ? 0.056 : 0.038;
        const double age_drop = is_old ? -0.0032 : 0.0;
        auto center_at = [&](double u) -> D3 {
          const double y = neck.y + age_drop * u - len_m * u;
          // Female: gentle 6 mm anteroinferior tilt behind symphysis; Male: prostatic descent then bulbar anterior curve
          const double z_off = is_male ? (0.005 * u + 0.014 * u * u * u) : (0.0065 * u);
          return {neck.x, y, neck.z + z_off};
        };
        auto radius_at = [&](double u) -> double {
          // Flared internal urethral orifice at bladder neck -> muscular shaft -> distal pelvic sphincter
          const double neck_flare = 0.0024 * std::exp(-u * 9.0);
          if (is_male) {
            const double prost = 0.0012 * std::exp(-((u - 0.30) * (u - 0.30)) / 0.025);
            const double memb  = -0.0009 * std::exp(-((u - 0.72) * (u - 0.72)) / 0.018);
            return std::max(0.0036, 0.0046 + neck_flare + prost + memb);
          }
          return std::max(0.0036, 0.0045 + neck_flare - 0.0007 * u);
        };
        for (int r = 0; r <= kRings; ++r) {
          const double u = static_cast<double>(r) / static_cast<double>(kRings);
          const D3 c = center_at(u);
          const double du = 0.01;
          const D3 tang = norm3(center_at(std::min(1.0, u + du)) - center_at(std::max(0.0, u - du)));
          const D3 side_x{1.0, 0.0, 0.0};
          const D3 side_z = norm3(cross3(side_x, tang));
          const double rad = radius_at(u);
          for (int s = 0; s < kSegs; ++s) {
            const double ang = (2.0 * kPi * static_cast<double>(s)) / static_cast<double>(kSegs);
            pts[static_cast<size_t>(r * kSegs + s)] = c + side_x * (std::cos(ang) * rad) + side_z * (std::sin(ang) * rad);
          }
        }
        pts[nv - 2u] = center_at(0.0) + D3{0.0, 0.0012, 0.0};
        pts[nv - 1u] = center_at(1.0) - D3{0.0, 0.0010, 0.0};
        return pts;
      };

      std::vector<std::array<uint32_t, 3>> utris;
      utris.reserve(static_cast<size_t>(kRings * kSegs * 2 + kSegs * 2));
      for (int r = 0; r < kRings; ++r) {
        for (int s = 0; s < kSegs; ++s) {
          const uint32_t ns = static_cast<uint32_t>((s + 1) % kSegs);
          const uint32_t a = static_cast<uint32_t>(r * kSegs + s);
          const uint32_t b = static_cast<uint32_t>(r * kSegs + ns);
          const uint32_t c = static_cast<uint32_t>((r + 1) * kSegs + ns);
          const uint32_t d = static_cast<uint32_t>((r + 1) * kSegs + s);
          utris.push_back({a, c, b});
          utris.push_back({a, d, c});
        }
      }
      const uint32_t top_c = static_cast<uint32_t>(nv - 2u);
      const uint32_t bot_c = static_cast<uint32_t>(nv - 1u);
      for (int s = 0; s < kSegs; ++s) {
        const uint32_t ns = static_cast<uint32_t>((s + 1) % kSegs);
        utris.push_back({top_c, static_cast<uint32_t>(s), ns});
        const uint32_t b0 = static_cast<uint32_t>(kRings * kSegs + s);
        const uint32_t b1 = static_cast<uint32_t>(kRings * kSegs + ns);
        utris.push_back({bot_c, b1, b0});
      }

      std::vector<D3> pf = build_urethra_verts(bladder_neck_f23, false, false);
      std::vector<D3> pm = build_urethra_verts(bladder_neck_m25, true,  false);
      std::vector<D3> pa = build_urethra_verts(bladder_neck_f85, false, true);

      // Ensure outward winding cleanly matches positive signed volume
      {
        double v6 = 0.0;
        for (const auto& t : utris) v6 += dot3(pf[t[0]], cross3(pf[t[1]], pf[t[2]]));
        if (v6 < 0.0) {
          for (auto& t : utris) std::swap(t[1], t[2]);
        }
      }
      total_bone_pushes += enforce_gi_bone_clearance(pf, utris, gbone_f23, abd_ctr_f23, 0.0026, true);
      total_bone_pushes += enforce_gi_bone_clearance(pm, utris, gbone_m25, abd_ctr_m25, 0.0026, true);
      total_bone_pushes += enforce_gi_bone_clearance(pa, utris, gbone_f85, abd_ctr_f85, 0.0026, true);

      TriMesh mesh_f23{pf, utris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);
      std::vector<D3> dc(nv, D3{0.0, 0.0, 0.0});
      for (size_t i = 0; i < nv; ++i) dc[i] = nrm_f23[i] * 0.00035;

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = "RN_URET";
      s.fma_id = "FMA19667";
      s.name = "Renal_Urethra";
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::RenalUrinary);
      s.role_id = static_cast<uint8_t>(NR::Urethra);
      s.material_kind = static_cast<uint8_t>(M::UrethraMucosa);
      s.side = 0;
      s.hounsfield_units = 32.0f;
      s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(utris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_w2(pf, pm, false, s.scale_male, s.d_male);
      quantize_w2(pf, pa, false, s.scale_age, s.d_age);
      quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(M::UrethraMucosa));
      s.ao = ao_f23;
      assign_abdominopelvic_skin(pf, s);
      s.indices.resize(utris.size() * 3u);
      for (size_t ti = 0; ti < utris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = utris[ti][0];
        s.indices[ti * 3u + 1u] = utris[ti][1];
        s.indices[ti * 3u + 2u] = utris[ti][2];
      }
      total_tris_out += utris.size();
      std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }

    std::printf("[organ_builder] Wave 5 total F23 renal+adrenal+bladder volume = %.0f cm3 (R-L kidney Y=%.1f mm)\n",
                total_renal_vol_cm3, (rkid_f23.ctr.y - lkid_f23.ctr.y) * 1000.0);

    // ============================================================================================
    // PHASE 4 WAVE 6: CENTRAL NERVOUS SYSTEM (LEFT/RIGHT CEREBRAL HEMISPHERES, CORPUS CALLOSUM,
    //                 WHITE MATTER & INTERNAL CAPSULE, VENTRICULAR SYSTEM, CHOROID PLEXUS,
    //                 THALAMUS/HYPOTHALAMUS, BASAL GANGLIA, HIPPOCAMPUS/AMYGDALA, BILATERAL
    //                 CEREBELLUM, BRAINSTEM, PITUITARY/PINEAL, OPTIC APPARATUS, CIRCLE OF WILLIS,
    //                 & BILATERAL TENTORIUM CEREBELLI)
    // ============================================================================================
    std::printf("[organ_builder] Building Phase 4 Wave 6 Central Nervous System...\n");
    using CR = bs::anatomy::CnsStructureRole;

    // 1. Fit dedicated Neurocranial Vault 3D TPS (`tps_cns_f23 / m25 / f85`) anchoring BP3D cranium
    //    (Frontal, Parietal L/R, Occipital, Temporal L/R, Sphenoid + C1/C2) directly onto OpenSkeleton
    //    `Head` neurocranium + `C1`/`C2` so the entire encephalon, pituitary (sella turcica), cerebellum
    //    (posterior fossa), and medulla (foramen magnum) lock accurately inside every adult skull!
    auto extract_neurocranium = [](const std::vector<D3>& head_pts, const std::vector<D3>& c1_pts,
                                   std::vector<D3>& out_vault, D3& out_c1_ctr) {
      out_vault.clear();
      out_c1_ctr = {};
      double c1_max_y = -1e9;
      for (const auto& p : c1_pts) {
        out_c1_ctr = out_c1_ctr + p;
        c1_max_y = std::max(c1_max_y, p.y);
      }
      if (!c1_pts.empty()) out_c1_ctr = out_c1_ctr * (1.0 / static_cast<double>(c1_pts.size()));
      double y_max = -1e9;
      for (const auto& p : head_pts) y_max = std::max(y_max, p.y);
      const double h_vault = std::max(0.11, y_max - c1_max_y);
      // Exclude facial skeleton (orbits/maxilla/zygomatic) below brow line anterior to sphenoid
      const double y_brow = c1_max_y + 0.36 * h_vault;
      const double z_sph  = out_c1_ctr.z + 0.018;
      for (const auto& p : head_pts) {
        if (p.y >= y_brow || (p.y >= c1_max_y - 0.008 && p.z <= z_sph)) {
          out_vault.push_back(p);
        }
      }
    };

    auto extract_vault_landmarks = [](const std::vector<D3>& vault, const D3& c1_ctr, const D3& c2_ctr) -> std::vector<D3> {
      std::vector<D3> lm;
      if (vault.empty()) return lm;
      D3 ctr{};
      for (const auto& p : vault) ctr = ctr + p;
      ctr = ctr * (1.0 / static_cast<double>(vault.size()));
      auto pick_dir = [&](const D3& d) -> D3 {
        const D3 dn = norm3(d);
        std::vector<std::pair<double, D3>> sc;
        sc.reserve(vault.size());
        for (const auto& p : vault) sc.push_back({dot3(p - ctr, dn), p});
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t k = std::max<size_t>(1u, std::min<size_t>(24u, sc.size() / 45u + 1u));
        D3 out{};
        for (size_t i = 0; i < k; ++i) out = out + sc[i].second;
        return out * (1.0 / static_cast<double>(k));
      };
      // 18 neurocranial + craniocervical landmarks (centroid, 6 cardinal, 8 octants, 2 mastoid/temporal, C1, C2)
      lm.push_back(ctr);
      lm.push_back(pick_dir({ 0.0,  1.0,  0.0}));  // Vertex
      lm.push_back(pick_dir({ 0.0,  0.0,  1.0}));  // Frontal pole / glabella
      lm.push_back(pick_dir({ 0.0,  0.0, -1.0}));  // Occipital opisthocranion
      lm.push_back(pick_dir({ 1.0,  0.1,  0.0}));  // Left euryon
      lm.push_back(pick_dir({-1.0,  0.1,  0.0}));  // Right euryon
      lm.push_back(pick_dir({ 0.7,  0.7,  0.7}));  // Left superior frontal
      lm.push_back(pick_dir({-0.7,  0.7,  0.7}));  // Right superior frontal
      lm.push_back(pick_dir({ 0.7,  0.7, -0.7}));  // Left superior parietal
      lm.push_back(pick_dir({-0.7,  0.7, -0.7}));  // Right superior parietal
      lm.push_back(pick_dir({ 0.8, -0.2,  0.5}));  // Left frontotemporal
      lm.push_back(pick_dir({-0.8, -0.2,  0.5}));  // Right frontotemporal
      lm.push_back(pick_dir({ 0.7, -0.5, -0.6}));  // Left cerebellar/mastoid fossa
      lm.push_back(pick_dir({-0.7, -0.5, -0.6}));  // Right cerebellar/mastoid fossa
      lm.push_back(pick_dir({ 0.0, -0.7, -0.7}));  // Inion / inferior occipital squama
      lm.push_back(pick_dir({ 0.0,  0.8,  0.6}));  // Anterior bregma/frontal boss
      lm.push_back(c1_ctr);                         // C1 Atlas foramen magnum anchor
      lm.push_back(c2_ctr);                         // C2 Axis odontoid anchor
      return lm;
    };

    // Load BP3D neurocranium bones + C1/C2
    TriMesh bp_cran_raw, bp_c1_raw, bp_c2_raw;
    for (const char* fj : {"FJ3200", "FJ3274", "FJ3380", "FJ3309", "FJ3281", "FJ3386", "FJ3394"}) {
      TriMesh part;
      if (load_bp3d_obj(obj_dir / (std::string(fj) + ".obj"), part)) append_mesh(bp_cran_raw, part);
    }
    (void)load_bp3d_obj(obj_dir / "FJ3176.obj", bp_c1_raw);
    (void)load_bp3d_obj(obj_dir / "FJ3177.obj", bp_c2_raw);

    auto centroid_of = [](const std::vector<D3>& pts) -> D3 {
      D3 c{};
      for (const auto& p : pts) c = c + p;
      return pts.empty() ? c : c * (1.0 / static_cast<double>(pts.size()));
    };

    std::vector<D3> bp_vault, f23_vault, m25_vault, f85_vault;
    D3 bp_c1_c{}, f23_c1_c{}, m25_c1_c{}, f85_c1_c{};
    extract_neurocranium(bp_cran_raw.verts, bp_c1_raw.verts, bp_vault, bp_c1_c);
    const D3 bp_c2_c = centroid_of(bp_c2_raw.verts);

    auto get_os_pts = [](const std::unordered_map<std::string, std::vector<D3>>& m, const std::string& k) -> const std::vector<D3>& {
      static const std::vector<D3> kEmpty;
      auto it = m.find(k);
      return (it != m.end()) ? it->second : kEmpty;
    };
    extract_neurocranium(get_os_pts(os_f23, "Head"), get_os_pts(os_f23, "C1"), f23_vault, f23_c1_c);
    extract_neurocranium(get_os_pts(os_m25, "Head"), get_os_pts(os_m25, "C1"), m25_vault, m25_c1_c);
    extract_neurocranium(get_os_pts(os_f85, "Head"), get_os_pts(os_f85, "C1"), f85_vault, f85_c1_c);

    const auto lm_bp_cns  = extract_vault_landmarks(bp_vault,  bp_c1_c,  bp_c2_c);
    const auto lm_f23_cns = extract_vault_landmarks(f23_vault, f23_c1_c, centroid_of(get_os_pts(os_f23, "C2")));
    const auto lm_m25_cns = extract_vault_landmarks(m25_vault, m25_c1_c, centroid_of(get_os_pts(os_m25, "C2")));
    const auto lm_f85_cns = extract_vault_landmarks(f85_vault, f85_c1_c, centroid_of(get_os_pts(os_f85, "C2")));

    Tps3D tps_cns_f23, tps_cns_m25, tps_cns_f85;
    const bool has_cns_tps = !lm_bp_cns.empty() && lm_bp_cns.size() == lm_f23_cns.size() &&
                             tps_cns_f23.fit(lm_bp_cns, lm_f23_cns, 1.8e-3) &&
                             tps_cns_m25.fit(lm_bp_cns, lm_m25_cns, 1.8e-3) &&
                             tps_cns_f85.fit(lm_bp_cns, lm_f85_cns, 1.8e-3);
    if (has_cns_tps) {
      double rms = 0.0;
      for (size_t k = 0; k < lm_bp_cns.size(); ++k) {
        const double e = len3(tps_cns_f23.eval(lm_bp_cns[k]) - lm_f23_cns[k]);
        rms += e * e;
      }
      rms = std::sqrt(rms / static_cast<double>(lm_bp_cns.size())) * 1000.0;
      std::printf("[organ_builder] Cranial Vault CNS TPS fitted: landmarks=%zu, F23 RMS=%.2f mm\n",
                  lm_bp_cns.size(), rms);
    }

    // 2. Build strict Endocranial Inner-Table Angular Containment Shells (`64 az x 32 el`) on `Head`
    //    for F23, M25, and F85 so ZERO cerebral gyrus, cerebellum, or vessel ever pokes through skull bone!
    struct CranialVaultShell {
      enum { kAz = 64, kEl = 32 };
      D3 ctr{};
      double y_fm = 0.0;  // Foramen magnum bottom Y (medulla/vertebral arteries pass cleanly below!)
      std::array<double, kAz * kEl> r_safe{};
      bool valid = false;

      void build(const std::vector<D3>& vault, const D3& c1_c) {
        if (vault.empty()) return;
        double ymn = 1e9, ymx = -1e9, zmn = 1e9, zmx = -1e9;
        for (const auto& p : vault) {
          ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y);
          zmn = std::min(zmn, p.z); zmx = std::max(zmx, p.z);
        }
        ctr = {0.0, c1_c.y + 0.56 * (ymx - c1_c.y), 0.5 * (zmn + zmx) + 0.004};
        y_fm = c1_c.y + 0.012;
        std::array<double, kAz * kEl> rmin{}, rmax{};
        rmin.fill(1e9); rmax.fill(0.0);
        for (const auto& p : vault) {
          const D3 d = p - ctr;
          const double r = len3(d);
          if (r < 0.032) continue;
          const double az = std::atan2(d.x, d.z);  // [-pi, pi]
          const double el = std::asin(std::clamp(d.y / r, -1.0, 1.0));  // [-pi/2, pi/2]
          const int ia = std::clamp(static_cast<int>(std::floor((az + kPi) / (2.0 * kPi) * static_cast<double>(kAz))), 0, static_cast<int>(kAz) - 1);
          const int ie = std::clamp(static_cast<int>(std::floor((el + 0.5 * kPi) / kPi * static_cast<double>(kEl))), 0, static_cast<int>(kEl) - 1);
          const int idx = ie * kAz + ia;
          rmin[idx] = std::min(rmin[idx], r);
          rmax[idx] = std::max(rmax[idx], r);
        }
        // Use OUTER calvarial table (`rmax`) minus cranial diploe bone wall + CSF margin (6.8 mm)
        // so internal cranial base ridges (petrous/sphenoid/ethmoid) NEVER squash the brain inward!
        for (int ie = 0; ie < kEl; ++ie) {
          for (int ia = 0; ia < kAz; ++ia) {
            const int idx = ie * kAz + ia;
            if (rmax[idx] < 0.032) {
              double sum = 0.0; int cnt = 0;
              for (int de = -3; de <= 3; ++de) {
                const int je = std::clamp(ie + de, 0, static_cast<int>(kEl) - 1);
                for (int da = -3; da <= 3; ++da) {
                  const int ja = (ia + da + kAz) % kAz;
                  const int j = je * kAz + ja;
                  if (rmax[j] >= 0.032) {
                    sum += std::max(0.044, rmax[j] - 0.0068);
                    ++cnt;
                  }
                }
              }
              r_safe[idx] = (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.078;
            } else {
              r_safe[idx] = std::max(0.044, rmax[idx] - 0.0068);
            }
          }
        }
        // One smooth pass so radial containment follows the organic curvature of the inner cranial table
        auto tmp = r_safe;
        for (int ie = 0; ie < kEl; ++ie) {
          for (int ia = 0; ia < kAz; ++ia) {
            double s = 0.0, w = 0.0;
            for (int de = -1; de <= 1; ++de) {
              const int je = std::clamp(ie + de, 0, static_cast<int>(kEl) - 1);
              for (int da = -1; da <= 1; ++da) {
                const int ja = (ia + da + kAz) % kAz;
                const double wt = (de == 0 && da == 0) ? 4.0 : 1.0;
                s += tmp[je * kAz + ja] * wt; w += wt;
              }
            }
            r_safe[ie * kAz + ia] = s / w;
          }
        }
        valid = true;
      }

      double sample_r_safe(const D3& dir) const {
        const double az = std::atan2(dir.x, dir.z);
        const double el = std::asin(std::clamp(dir.y, -1.0, 1.0));
        const double fa = (az + kPi) / (2.0 * kPi) * static_cast<double>(kAz) - 0.5;
        const double fe = (el + 0.5 * kPi) / kPi * static_cast<double>(kEl) - 0.5;
        const int a0 = (static_cast<int>(std::floor(fa)) % kAz + kAz) % kAz;
        const int a1 = (a0 + 1) % kAz;
        const int e0 = std::clamp(static_cast<int>(std::floor(fe)), 0, static_cast<int>(kEl) - 1);
        const int e1 = std::clamp(e0 + 1, 0, static_cast<int>(kEl) - 1);
        const double wa = fa - std::floor(fa);
        const double we = std::clamp(fe - std::floor(fe), 0.0, 1.0);
        const double r00 = r_safe[e0 * kAz + a0], r10 = r_safe[e0 * kAz + a1];
        const double r01 = r_safe[e1 * kAz + a0], r11 = r_safe[e1 * kAz + a1];
        return (r00 * (1.0 - wa) + r10 * wa) * (1.0 - we) + (r01 * (1.0 - wa) + r11 * wa) * we;
      }

      size_t clamp_inside(std::vector<D3>& pts, double extra_margin_m, bool allow_foramen_magnum) const {
        if (!valid) return 0u;
        size_t pushed = 0u;
        for (auto& p : pts) {
          if (allow_foramen_magnum && p.y < y_fm && std::hypot(p.x - ctr.x, p.z - ctr.z + 0.015) < 0.022) {
            continue;
          }
          const D3 d = p - ctr;
          const double r = len3(d);
          if (r < 0.012) continue;
          const D3 dir = d * (1.0 / r);
          // Skip anterior orbital exit cone for optic nerves only when explicitly flagged via negative extra_margin
          if (extra_margin_m < -0.5) {
            if (dir.z > 0.65 && dir.y < -0.15) continue;
          }
          const double lim = std::max(0.022, sample_r_safe(dir) - std::max(0.0, extra_margin_m));
          if (r > lim) {
            p = ctr + dir * lim;
            ++pushed;
          }
        }
        return pushed;
      }
    };

    CranialVaultShell vault_f23, vault_m25, vault_f85;
    vault_f23.build(f23_vault, f23_c1_c);
    vault_m25.build(m25_vault, m25_c1_c);
    vault_f85.build(f85_vault, f85_c1_c);

    // 3. Curated BodyParts3D 4.0 CNS FJs (18 left + 18 right cortical gyri/lobes, commissures, white matter,
    //    complete ventricles, choroid plexus, deep gray nuclei, cerebellum, brainstem, pituitary/pineal,
    //    optic apparatus, Circle of Willis & cerebral arterial tree, and bilateral Tentorium Cerebelli!)
    const std::vector<std::string> kLeftCortexFjs = {
        "FJ1833", "FJ1787", "FJ1744", "FJ1793", "FJ1800",  // Frontal: SFG, MFG, IFG, Orbital, Precentral
        "FJ1797", "FJ1835", "FJ1841", "FJ1732",            // Parietal: Postcentral, SPL, Supramarginal, Angular
        "FJ1837", "FJ1839", "FJ1789", "FJ1746", "FJ1783", "FJ1785",  // Temporal: STG ant/post, MTG, ITG, Fusiform, Parahipp
        "FJ1791", "FJ1739", "FJ1748",                      // Occipital lobe, Cingulate gyrus, Insula
    };
    const std::vector<std::string> kRightCortexFjs = {
        "FJ1834", "FJ1788", "FJ1745", "FJ1794", "FJ1801",
        "FJ1798", "FJ1836", "FJ1842", "FJ1733",
        "FJ1838", "FJ1840", "FJ1790", "FJ1747", "FJ1784", "FJ1786",
        "FJ1792", "FJ1740", "FJ1749",
    };
    const std::vector<std::string> kCircleOfWillisFjs = {
        "FJ1844", "FJ1672", "FJ1675", "FJ1675M", "FJ1677", "FJ1726", "FJ1726M", "FJ1727", "FJ1727M",  // Basilar & pontine
        "FJ1725", "FJ1725M", "FJ1657", "FJ1657M",                                                      // Vertebral & Ant Spinal
        "FJ1700", "FJ1700M", "FJ1701", "FJ1701M", "FJ1656", "FJ1656M",                                // PICA & AICA
        "FJ1683", "FJ1683M", "FJ1688", "FJ1688M", "FJ1728", "FJ1728M",                                // SCA
        "FJ1723", "FJ1723M", "FJ1714", "FJ1714M", "FJ1687", "FJ1687M", "FJ1691", "FJ1691M",           // PCA P1-P4
        "FJ1713", "FJ1713M",                                                                           // PComA
        "FJ1654", "FJ1654M", "FJ1655", "FJ1699", "FJ1699M", "FJ1681", "FJ1681M", "FJ1696", "FJ1696M", // ACA, AComA, Pericallosal
        "FJ1692", "FJ1692M", "FJ1660", "FJ1660M", "FJ1694", "FJ1694M",                                // MCA M1 & Insular M2
        "FJ1664", "FJ1664M", "FJ1666", "FJ1666M", "FJ1668", "FJ1668M",                                // Central/Pre-/Postcentral MCA
        "FJ1729", "FJ1729M", "FJ1716", "FJ1716M", "FJ1724", "FJ1724M",                                // Temporal/Parietal/Prefrontal MCA
    };

    struct Wave6Spec {
      std::string key;
      std::string fma_id;
      std::string name;
      CR role;
      M mat;
      int8_t side;
      float hu;
      size_t target_tris;
      int taubin_iters;
      bool per_part_simplify;
      bool mirror_x_add;  // For unilateral tentorium FJ1843 -> mirror cleanly across BP3D sagittal midline
      std::vector<std::string> fj_ids;
    };

    const std::vector<Wave6Spec> wave6_specs = {
        {"CNS_LHEM", "FMA61817", "CNS_LeftCerebralHemisphere",  CR::LeftCerebralHemisphere,  M::CerebralCortex,      1, 36.0f, 18000u, 3, true,  false, kLeftCortexFjs},
        {"CNS_RHEM", "FMA61818", "CNS_RightCerebralHemisphere", CR::RightCerebralHemisphere, M::CerebralCortex,     -1, 36.0f, 18000u, 3, true,  false, kRightCortexFjs},
        {"CNS_CC",   "FMA86464", "CNS_CorpusCallosum",          CR::CorpusCallosum,          M::CerebralWhiteMatter, 0, 30.0f,  5200u, 2, false, false, {"FJ1742", "FJ1734", "FJ1799", "FJ1741", "FJ1832"}},
        {"CNS_LWM",  "FMA61955", "CNS_LeftWhiteMatter",         CR::LeftWhiteMatter,         M::CerebralWhiteMatter, 1, 30.0f,  4200u, 2, true,  false, {"FJ1758", "FJ1750", "FJ1756"}},
        {"CNS_RWM",  "FMA61954", "CNS_RightWhiteMatter",        CR::RightWhiteMatter,        M::CerebralWhiteMatter,-1, 30.0f,  4200u, 2, true,  false, {"FJ1806", "FJ1751", "FJ1804"}},
        {"CNS_VENT", "FMA78448", "CNS_VentricularSystem",       CR::VentricularSystem,       M::VentricularCsf,      0,  8.0f,  7600u, 2, true,  false, {"FJ1767", "FJ1814", "FJ1752", "FJ1730", "FJ1738", "FJ1731", "FJ1737"}},
        {"CNS_CHOR", "FMA61932", "CNS_ChoroidPlexus",           CR::ChoroidPlexus,           M::ChoroidPlexus,       0, 42.0f,  2600u, 1, true,  false, {"FJ1755", "FJ1803"}},
        {"CNS_THAL", "FMA62007", "CNS_ThalamusHypothalamus",    CR::ThalamusHypothalamus,    M::DeepGrayNuclei,      0, 37.0f,  3400u, 2, true,  false, {"FJ1782", "FJ1827", "FJ1760", "FJ1808", "FJ1780", "FJ1828", "FJ1768", "FJ1815", "FJ1743", "FJ1766", "FJ1813", "FJ1816", "FJ1816M"}},
        {"CNS_BG",   "FMA61834", "CNS_BasalGanglia",            CR::BasalGanglia,            M::DeepGrayNuclei,      0, 37.0f,  5200u, 2, true,  false, {"FJ1754", "FJ1802", "FJ1776", "FJ1823", "FJ1757", "FJ1805"}},
        {"CNS_LIMB", "FMA62493", "CNS_HippocampusAmygdala",     CR::HippocampusAmygdala,     M::DeepGrayNuclei,      0, 36.0f,  2400u, 2, true,  false, {"FJ1759", "FJ1807", "FJ1753", "FJ1829", "FJ1778", "FJ1825"}},
        {"CNS_LCBL", "FMA67944", "CNS_LeftCerebellum",          CR::LeftCerebellum,          M::CerebellumFolia,     1, 36.0f,  5200u, 2, false, false, {"FJ1781"}},
        {"CNS_RCBL", "FMA67945", "CNS_RightCerebellum",         CR::RightCerebellum,         M::CerebellumFolia,    -1, 36.0f,  5200u, 2, false, false, {"FJ1830"}},
        {"CNS_BSTM", "FMA79876", "CNS_Brainstem",               CR::Brainstem,               M::BrainstemSpinalCord, 0, 32.0f,  7600u, 2, true,  false, {"FJ1770", "FJ1817", "FJ1774", "FJ1821", "FJ1779", "FJ1826", "FJ1762", "FJ1810", "FJ1775", "FJ1822", "FJ1769", "FJ1831"}},
        {"CNS_PITP", "FMA13889", "CNS_PituitaryPineal",         CR::PituitaryPineal,         M::ChoroidPlexus,       0, 42.0f,  1200u, 2, true,  false, {"FJ1796", "FJ1795"}},
        {"CNS_OPT",  "FMA50863", "CNS_OpticApparatus",          CR::OpticApparatus,          M::PeripheralNerve,     0, 32.0f,  3000u, 1, true,  false, {"FJ1772", "FJ1819", "FJ1771", "FJ1818", "FJ1773", "FJ1820"}},
        {"CNS_COW",  "FMA50546", "CNS_CircleOfWillis",          CR::CircleOfWillis,          M::SystemicArtery,      0, 44.0f, 11000u, 1, true,  false, kCircleOfWillisFjs},
        {"CNS_TENT", "FMA83899", "CNS_TentoriumCerebelli",      CR::TentoriumCerebelli,      M::MeningesDura,        0, 38.0f,  3200u, 2, false, true,  {"FJ1843"}},
    };

    // Track left/right cortical envelopes so cerebral white matter tucks >= 2.8 mm strictly INSIDE cortex!
    struct CortexShellGuide {
      SurfaceGrid grid;
      D3 ctr{};
      bool valid = false;
    };
    CortexShellGuide lhem_f23, lhem_m25, lhem_f85;
    CortexShellGuide rhem_f23, rhem_m25, rhem_f85;
    lhem_f23.grid.cell = lhem_m25.grid.cell = lhem_f85.grid.cell = 0.008;
    rhem_f23.grid.cell = rhem_m25.grid.cell = rhem_f85.grid.cell = 0.008;

    auto record_cortex_guide = [](CortexShellGuide& g, const std::vector<D3>& pts,
                                  const std::vector<std::array<uint32_t, 3>>& tris) {
      g.ctr = {};
      const auto nrm = compute_normals(TriMesh{pts, tris});
      for (size_t i = 0; i < pts.size(); ++i) {
        g.ctr = g.ctr + pts[i];
        g.grid.add(pts[i], nrm[i]);
      }
      g.ctr = g.ctr * (1.0 / std::max<double>(1.0, static_cast<double>(pts.size())));
      g.valid = !pts.empty();
    };
    auto tuck_wm_inside_cortex = [](std::vector<D3>& pts, const CortexShellGuide& cg) {
      if (!cg.valid) return;
      for (auto& p : pts) {
        D3 cp{}, cn{}; double cd = 0.0;
        if (cg.grid.nearest(p, 0.012, cp, cn, cd)) {
          const double sd = dot3(p - cp, cn);
          if (sd > -0.0028) {
            const D3 to_c = norm3(cg.ctr - p);
            const double push = std::min(0.012, sd + 0.0032);
            p = p + (to_c * 0.65 - cn * 0.35) * push;
          }
        }
      }
    };

    constexpr uint8_t jCran = static_cast<uint8_t>(bs::anatomy::RigJointId::Cranium);
    constexpr uint8_t jCerv = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
    double total_cns_vol_cm3 = 0.0;
    size_t cns_vault_pushes = 0u;

    for (const auto& sp : wave6_specs) {
      TriMesh raw;
      if (sp.per_part_simplify) {
        const size_t n_br = std::max<size_t>(1u, sp.fj_ids.size());
        const size_t per_br = std::max<size_t>(140u, sp.target_tris / n_br);
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          // Trim inferior cervical vertebral artery legs neatly at C1 suboccipital entry
          if (fj == "FJ1725" || fj == "FJ1725M") {
            clip_mesh_above_y(part, bp_c1_c.y + 0.002, true);
            subdivide_once_smooth(part, 1);
          }
          // Give main ventricles, cerebral white matter, pons & medulla proportionally higher budgets
          size_t cap = per_br;
          if (fj == "FJ1767" || fj == "FJ1814") cap = 2600u;
          else if (fj == "FJ1758" || fj == "FJ1806") cap = 2600u;
          else if (fj == "FJ1775" || fj == "FJ1822") cap = 1500u;
          else if (fj == "FJ1769" || fj == "FJ1831") cap = 1200u;
          else if (fj == "FJ1725" || fj == "FJ1725M") cap = 720u;
          if (part.tris.size() > cap) simplify_qem(part, cap);
          if (sp.taubin_iters > 0) taubin_smooth(part, sp.taubin_iters, 0.26, -0.27);
          append_mesh(raw, part);
        }
      } else {
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          append_mesh(raw, part);
        }
        weld_duplicate_verts(raw, 1e-5);
        const size_t cap = sp.mirror_x_add ? (sp.target_tris / 2u) : sp.target_tris;
        if (raw.tris.size() > cap) simplify_qem(raw, cap);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.22, -0.23);
        if (sp.mirror_x_add && !raw.verts.empty()) {
          // Mirror unilateral right tentorium (FJ1843) cleanly across BP3D sagittal midline (-0.0007 m)
          TriMesh mir = raw;
          for (auto& v : mir.verts) v.x = -0.0014 - v.x;
          for (auto& t : mir.tris) std::swap(t[1], t[2]);
          append_mesh(raw, mir);
        }
      }
      if (raw.verts.empty() || raw.tris.empty()) continue;

      const size_t nv = raw.verts.size();
      std::vector<D3> pf(nv), pm(nv), pa(nv);
      for (size_t i = 0; i < nv; ++i) {
        pf[i] = has_cns_tps ? tps_cns_f23.eval(raw.verts[i]) : tps_f23.eval(raw.verts[i]);
        pm[i] = has_cns_tps ? tps_cns_m25.eval(raw.verts[i]) : tps_m25.eval(raw.verts[i]);
        pa[i] = has_cns_tps ? tps_cns_f85.eval(raw.verts[i]) : tps_f85.eval(raw.verts[i]);
      }

      // Clinical adult aging (23y -> 85y): ~4.5% parenchymal sulcal atrophy & +16% ex-vacuo ventricular enlargement!
      if (sp.role == CR::LeftCerebralHemisphere || sp.role == CR::RightCerebralHemisphere ||
          sp.role == CR::LeftCerebellum || sp.role == CR::RightCerebellum) {
        const D3 ca = centroid_of(pa);
        for (auto& p : pa) p = ca + (p - ca) * 0.955;
      } else if (sp.role == CR::VentricularSystem) {
        const D3 ca = centroid_of(pa);
        for (auto& p : pa) p = ca + (p - ca) * 1.16;
      }

      // Enforce strict Endocranial Inner-Table Containment across F23, M25, F85 (0 cortical protrusions!)
      const bool allow_fm = (sp.role == CR::Brainstem || sp.role == CR::CircleOfWillis || sp.role == CR::VentricularSystem);
      const double extra_m = (sp.role == CR::OpticApparatus) ? -1.0
                             : ((sp.role == CR::TentoriumCerebelli) ? 0.0008
                             : ((sp.role == CR::CircleOfWillis) ? 0.0018 : 0.0022));
      cns_vault_pushes += vault_f23.clamp_inside(pf, extra_m, allow_fm);
      cns_vault_pushes += vault_m25.clamp_inside(pm, extra_m, allow_fm);
      cns_vault_pushes += vault_f85.clamp_inside(pa, extra_m, allow_fm);

      if (sp.role == CR::LeftCerebralHemisphere) {
        record_cortex_guide(lhem_f23, pf, raw.tris);
        record_cortex_guide(lhem_m25, pm, raw.tris);
        record_cortex_guide(lhem_f85, pa, raw.tris);
      } else if (sp.role == CR::RightCerebralHemisphere) {
        record_cortex_guide(rhem_f23, pf, raw.tris);
        record_cortex_guide(rhem_m25, pm, raw.tris);
        record_cortex_guide(rhem_f85, pa, raw.tris);
      } else if (sp.role == CR::LeftWhiteMatter) {
        tuck_wm_inside_cortex(pf, lhem_f23);
        tuck_wm_inside_cortex(pm, lhem_m25);
        tuck_wm_inside_cortex(pa, lhem_f85);
      } else if (sp.role == CR::RightWhiteMatter) {
        tuck_wm_inside_cortex(pf, rhem_f23);
        tuck_wm_inside_cortex(pm, rhem_m25);
        tuck_wm_inside_cortex(pa, rhem_f85);
      }

      TriMesh mesh_f23{pf, raw.tris};
      const auto nrm_f23 = compute_normals(mesh_f23);
      auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);
      // Enhance sulcal crevice AO contrast on cerebral cortex & cerebellar folia so gyri & sulci pop vividly!
      if (sp.role == CR::LeftCerebralHemisphere || sp.role == CR::RightCerebralHemisphere ||
          sp.role == CR::LeftCerebellum || sp.role == CR::RightCerebellum) {
        for (auto& a : ao_f23) {
          const double f = static_cast<double>(a) / 255.0;
          const double c = std::clamp(std::pow(f, 1.38) * 1.06, 0.24, 1.0);
          a = static_cast<uint8_t>(std::lround(c * 255.0));
        }
      }

      // Authentic systolic-diastolic intracranial CSF & Windkessel pulsation `d_cycle`
      const D3 c_f = centroid_of(pf);
      std::vector<D3> dc(nv);
      for (size_t i = 0; i < nv; ++i) {
        if (sp.role == CR::CircleOfWillis) {
          dc[i] = nrm_f23[i] * 0.00028;
        } else if (sp.role == CR::VentricularSystem || sp.role == CR::Brainstem) {
          dc[i] = {0.0, -0.00042, 0.00012};
        } else {
          const D3 rel = pf[i] - c_f;
          dc[i] = rel * 0.0030 + D3{0.0, -0.00022, 0.0};
        }
      }

      const double vol_cm3 = std::fabs(compute_signed_volume_cm3(mesh_f23));
      if (sp.role == CR::LeftCerebralHemisphere || sp.role == CR::RightCerebralHemisphere ||
          sp.role == CR::LeftWhiteMatter || sp.role == CR::RightWhiteMatter ||
          sp.role == CR::CorpusCallosum || sp.role == CR::LeftCerebellum ||
          sp.role == CR::RightCerebellum || sp.role == CR::Brainstem) {
        total_cns_vol_cm3 += vol_cm3;
      }

      bs::anatomy::OrganAtlasStructure s{};
      s.fj_id = sp.key;
      s.fma_id = sp.fma_id;
      s.name = sp.name;
      s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::CentralNervous);
      s.role_id = static_cast<uint8_t>(sp.role);
      s.material_kind = static_cast<uint8_t>(sp.mat);
      s.side = sp.side;
      s.hounsfield_units = sp.hu;
      s.volume_cm3_f = static_cast<float>(vol_cm3);
      s.num_verts = static_cast<uint32_t>(nv);
      s.num_tris = static_cast<uint32_t>(raw.tris.size());
      s.pos_female.resize(nv * 3u);
      for (size_t i = 0; i < nv; ++i) {
        s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
        s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
        s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
      }
      quantize_w2(pf, pm, false, s.scale_male, s.d_male);
      quantize_w2(pf, pa, false, s.scale_age, s.d_age);
      quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
      s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
      s.ao = ao_f23;

      // Skin rigidly to Cranium (joint 4), smoothly transitioning to Cervical (joint 3) across Foramen Magnum!
      s.joint_id.resize(nv, jCran);
      s.joint_id_b.resize(nv, jCerv);
      s.joint_w_a.resize(nv, 255u);
      for (size_t i = 0; i < nv; ++i) {
        if (pf[i].y < f23_c1_c.y + 0.024) {
          const double w_cr = std::clamp((pf[i].y - (f23_c1_c.y - 0.012)) / 0.036, 0.0, 1.0);
          s.joint_w_a[i] = static_cast<uint8_t>(std::lround(w_cr * 255.0));
        }
      }

      s.indices.resize(raw.tris.size() * 3u);
      for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
        s.indices[ti * 3u + 0u] = raw.tris[ti][0];
        s.indices[ti * 3u + 1u] = raw.tris[ti][1];
        s.indices[ti * 3u + 2u] = raw.tris[ti][2];
      }
      total_tris_out += raw.tris.size();
      std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                  built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                  s.num_verts, s.num_tris, s.volume_cm3_f);
      built.push_back(std::move(s));
    }
    total_bone_pushes += cns_vault_pushes;
    std::printf("[organ_builder] Wave 6 total F23 encephalon volume = %.0f cm3 (endocranial pushes=%zu)\n",
                total_cns_vol_cm3, cns_vault_pushes);

    // ============================================================================================
    // 3.7 Phase 4 Wave 7: Endocrine & Reproductive MRI Structures (Thymus L/R, Inferior Thyroid
    //     Arteries, Male Prostate & Bilateral Seminal Vesicles — Thyroid/Parathyroids & Female
    //     Internal Reproductive organs synthesized live at runtime anchored to live Trachea/Pelvis!)
    // ============================================================================================
    {
      std::printf("[organ_builder] Building Phase 4 Wave 7 Endocrine & Reproductive MRI Structures...\n");
      using ER = bs::anatomy::EndocrineReproductiveRole;
      struct Wave7Spec {
        std::string key;
        std::string fma;
        std::string name;
        ER role;
        M mat;
        int8_t side;
        float hu;
        size_t target_tris;
        int taubin_iters;
        bool use_pelvic_tps;
        std::vector<std::string> fj_ids;
      };
      const std::vector<Wave7Spec> wave7_specs = {
          {"FJ3150", "FMA71193", "Endocrine_ThymusLeft",            ER::ThymusLeft,            M::EndocrineThymus,            1,  10.0f, 1100u, 2, false, {"FJ3150"}},
          {"FJ3151", "FMA71193", "Endocrine_ThymusRight",           ER::ThymusRight,           M::EndocrineThymus,           -1,  10.0f, 1100u, 2, false, {"FJ3151"}},
          {"ITA_LR", "FMA10662", "Endocrine_InferiorThyroidArtery", ER::InferiorThyroidArteries,M::SystemicArtery,            0,  42.0f, 1000u, 1, false, {"FJ2209", "FJ2210"}},
          {"FJ3139", "FMA9600",  "Repro_MaleProstate",              ER::MaleProstate,          M::ReproductiveUterusProstate, 0,  40.0f, 1200u, 2, true,  {"FJ3139"}},
          {"SV_LR",  "FMA19386", "Repro_MaleSeminalVesicles",       ER::MaleSeminalVesicles,   M::ReproductiveGonad,          0,  35.0f, 1000u, 2, true,  {"FJ3137", "FJ3143"}},
      };

      constexpr uint8_t jThor = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
      constexpr uint8_t jCervW7 = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
      constexpr uint8_t jPelv = static_cast<uint8_t>(bs::anatomy::RigJointId::PelvisRoot);

      for (const auto& sp : wave7_specs) {
        TriMesh raw;
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          if (sp.use_pelvic_tps && part.tris.size() < 800u) subdivide_once_smooth(part, 1);
          append_mesh(raw, part);
        }
        if (raw.verts.empty() || raw.tris.empty()) continue;
        if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
        if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.25, -0.26);

        const size_t nv = raw.verts.size();
        std::vector<D3> pf(nv), pm(nv), pa(nv), dc(nv, D3{});
        for (size_t i = 0; i < nv; ++i) {
          if (sp.use_pelvic_tps) {
            pf[i] = eval_gi_tps(raw.verts[i], tps_f23, tps_gi_f23);
            pm[i] = eval_gi_tps(raw.verts[i], tps_m25, tps_gi_m25);
            pa[i] = eval_gi_tps(raw.verts[i], tps_f85, tps_gi_f85);
          } else {
            pf[i] = tps_f23.eval(raw.verts[i]);
            pm[i] = tps_m25.eval(raw.verts[i]);
            pa[i] = tps_f85.eval(raw.verts[i]);
          }
        }

        const D3 ca = centroid_of(pa);
        if (sp.role == ER::ThymusLeft || sp.role == ER::ThymusRight) {
          // Steinmann (1985) fatty involution shrinkage (~26 -> 11 cm^3 => linear 0.74x at 85y!)
          for (size_t i = 0; i < nv; ++i) pa[i] = ca + (pa[i] - ca) * 0.74;
        } else if (sp.role == ER::MaleProstate) {
          // Berry et al. (1984) adult BPH enlargement encoded in `d_age` (~21 -> 45 cm^3 => linear 1.28x at 85y!)
          for (size_t i = 0; i < nv; ++i) pa[i] = ca + (pa[i] - ca) * 1.28;
        }

        if (!sp.use_pelvic_tps) {
          total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0022, false);
          total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0022, false);
          total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0022, false);
        }

        TriMesh mesh_f23{pf, raw.tris};
        const auto ao_f23 = bake_organ_ao(mesh_f23, compute_normals(mesh_f23));
        bs::anatomy::OrganAtlasStructure s{};
        s.fj_id = sp.key;
        s.fma_id = sp.fma;
        s.name = sp.name;
        s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::ReproductiveEndocrine);
        s.role_id = static_cast<uint8_t>(sp.role);
        s.material_kind = static_cast<uint8_t>(sp.mat);
        s.side = sp.side;
        s.hounsfield_units = sp.hu;
        s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
        s.num_verts = static_cast<uint32_t>(nv);
        s.num_tris = static_cast<uint32_t>(raw.tris.size());
        s.pos_female.resize(nv * 3u);
        for (size_t i = 0; i < nv; ++i) {
          s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
          s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
          s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
        }
        quantize_w2(pf, pm, false, s.scale_male, s.d_male);
        quantize_w2(pf, pa, false, s.scale_age, s.d_age);
        quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
        s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
        s.ao = ao_f23;

        const uint8_t j_pri = sp.use_pelvic_tps ? jPelv
                            : (sp.role == ER::InferiorThyroidArteries ? jCervW7 : jThor);
        const uint8_t j_sec = sp.use_pelvic_tps ? jPelv : jThor;
        s.joint_id.assign(nv, j_pri);
        s.joint_id_b.assign(nv, j_sec);
        s.joint_w_a.assign(nv, sp.role == ER::InferiorThyroidArteries ? 210u : 255u);

        s.indices.resize(raw.tris.size() * 3u);
        for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
          s.indices[ti * 3u + 0u] = raw.tris[ti][0];
          s.indices[ti * 3u + 1u] = raw.tris[ti][1];
          s.indices[ti * 3u + 2u] = raw.tris[ti][2];
        }
        total_tris_out += raw.tris.size();
        std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                    built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                    s.num_verts, s.num_tris, s.volume_cm3_f);
        built.push_back(std::move(s));
      }
    }

    // ============================================================================================
    // 3.8 Phase 4 Wave 8: Pirogoff Venous Angle Confluence (Internal Jugular & Subclavian Veins)
    //     for Live Thoracic Duct & Right Lymphatic Duct Venous Drainage!
    // ============================================================================================
    {
      std::printf("[organ_builder] Building Phase 4 Wave 8 Pirogoff Venous Angle Confluence...\n");
      using LR = bs::anatomy::LymphaticStructureRole;
      struct Wave8Spec {
        std::string key;
        std::string fma;
        std::string name;
        LR role;
        std::vector<std::string> fj_ids;
      };
      const std::vector<Wave8Spec> wave8_specs = {
          {"IJV_LR", "FMA4724", "Lymph_InternalJugularVeins", LR::InternalJugularVeins, {"FJ3485", "FJ3585"}},
          {"SCV_LR", "FMA4725", "Lymph_SubclavianVeins",      LR::SubclavianVeins,      {"FJ3486", "FJ3587"}},
      };
      constexpr uint8_t jThor8 = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
      constexpr uint8_t jCerv8 = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);

      for (const auto& sp : wave8_specs) {
        TriMesh raw;
        for (const auto& fj : sp.fj_ids) {
          TriMesh part;
          if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
          weld_duplicate_verts(part, 1e-5);
          append_mesh(raw, part);
        }
        if (raw.verts.empty() || raw.tris.empty()) continue;
        taubin_smooth(raw, 1, 0.24, -0.25);

        const size_t nv = raw.verts.size();
        std::vector<D3> pf(nv), pm(nv), pa(nv), dc(nv, D3{});
        for (size_t i = 0; i < nv; ++i) {
          pf[i] = tps_f23.eval(raw.verts[i]);
          pm[i] = tps_m25.eval(raw.verts[i]);
          pa[i] = tps_f85.eval(raw.verts[i]);
        }
        total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0020, true);
        total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0020, true);
        total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0020, true);

        TriMesh mesh_f23{pf, raw.tris};
        const auto ao_f23 = bake_organ_ao(mesh_f23, compute_normals(mesh_f23));
        bs::anatomy::OrganAtlasStructure s{};
        s.fj_id = sp.key;
        s.fma_id = sp.fma;
        s.name = sp.name;
        s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LymphaticVascular);
        s.role_id = static_cast<uint8_t>(sp.role);
        s.material_kind = static_cast<uint8_t>(M::SystemicVein);
        s.side = 0;
        s.hounsfield_units = 38.0f;
        s.volume_cm3_f = static_cast<float>(std::fabs(compute_signed_volume_cm3(mesh_f23)));
        s.num_verts = static_cast<uint32_t>(nv);
        s.num_tris = static_cast<uint32_t>(raw.tris.size());
        s.pos_female.resize(nv * 3u);
        for (size_t i = 0; i < nv; ++i) {
          s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
          s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
          s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
        }
        quantize_w2(pf, pm, false, s.scale_male, s.d_male);
        quantize_w2(pf, pa, false, s.scale_age, s.d_age);
        quantize_w2(pf, dc, true, s.scale_cycle, s.d_cycle);
        s.mat_id.assign(nv, static_cast<uint8_t>(M::SystemicVein));
        s.ao = ao_f23;
        s.joint_id.assign(nv, sp.role == LR::InternalJugularVeins ? jCerv8 : jThor8);
        s.joint_id_b.assign(nv, jThor8);
        s.joint_w_a.assign(nv, sp.role == LR::InternalJugularVeins ? 185u : 255u);
        s.indices.resize(raw.tris.size() * 3u);
        for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
          s.indices[ti * 3u + 0u] = raw.tris[ti][0];
          s.indices[ti * 3u + 1u] = raw.tris[ti][1];
          s.indices[ti * 3u + 2u] = raw.tris[ti][2];
        }
        total_tris_out += raw.tris.size();
        std::printf("  [%3zu] %-32s %-9s | %5u v, %5u t | vol=%6.1f cm3\n",
                    built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                    s.num_verts, s.num_tris, s.volume_cm3_f);
        built.push_back(std::move(s));
      }
    }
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
  std::printf("[organ_builder] Wrote %s: %zu Wave 1-6 organ structures, %zu tris, bone_pushes=%zu (%.2f MiB)\n",
              out_path.string().c_str(), built.size(), total_tris_out, total_bone_pushes, mib);
  return 0;
}
