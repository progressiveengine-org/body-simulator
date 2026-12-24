// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Native C++26 Clinical Whole-Body MRI Myology Atlas Builder (`bs_myology_builder`).
 *
 * Registers ~360-390 authentic whole-body MRI skeletal muscles, tendons, and deep fasciae
 * from BodyParts3D 4.0 (BodyParts3D, (c) The Database Center for Life Science licensed under
 * CC Attribution 4.0 International) onto our 102-adult OpenSkeleton clinical CT statistical
 * shape model (`bs_osteology_ssm.bin`) via 6 regional bone-anchored 3D Thin-Plate Splines,
 * Garland-Heckbert QEM mesh simplification, cortical bone clearance, automatic MTJ tendon
 * grading, baked crevice AO, and exact `morph=1, rig=1` sex/age/bulge morph encoding.
 *
 * Output: `vault_staging/bodyparts3d/bs_myology_atlas.bin` (`BMYO0001`).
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
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

bool contains(const std::string& hay, std::string_view needle) {
  return hay.find(needle) != std::string::npos;
}

struct TriMesh {
  std::vector<D3> verts;
  std::vector<std::array<uint32_t, 3>> tris;
};

/// Loads a Wavefront OBJ file in BodyParts3D mm coordinates and converts directly to
/// Body Simulator meters (`+X = Left`, `+Y = Up`, `+Z = Anterior`, proper rotation det=+1).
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
  // Remove invalid out-of-range indices
  const uint32_t nv = static_cast<uint32_t>(out.verts.size());
  out.tris.erase(std::remove_if(out.tris.begin(), out.tris.end(),
                                [nv](const auto& t) { return t[0] >= nv || t[1] >= nv || t[2] >= nv; }),
                 out.tris.end());
  return !out.verts.empty() && !out.tris.empty();
}

// ================================================================================================
// Garland-Heckbert Quadric Error Metric (QEM) Edge-Collapse Simplifier
// ================================================================================================
struct Quadric {
  double q[10]{};  // a^2, ab, ac, ad, b^2, bc, bd, c^2, cd, d^2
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
    return q[0]*p.x*p.x + 2.0*q[1]*p.x*p.y + 2.0*q[2]*p.x*p.z + 2.0*q[3]*p.x
         + q[4]*p.y*p.y + 2.0*q[5]*p.y*p.z + 2.0*q[6]*p.y
         + q[7]*p.z*p.z + 2.0*q[8]*p.z + q[9];
  }
  bool solve_optimal(D3& out) const noexcept {
    const double a00 = q[0], a01 = q[1], a02 = q[2];
    const double a11 = q[4], a12 = q[5], a22 = q[7];
    const double c00 = a11 * a22 - a12 * a12;
    const double c01 = a02 * a12 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::fabs(det) < 1e-14) return false;
    const double c11 = a00 * a22 - a02 * a02;
    const double c12 = a01 * a02 - a00 * a12;
    const double c22 = a00 * a11 - a01 * a01;
    const double inv = -1.0 / det;
    out.x = (c00 * q[3] + c01 * q[6] + c02 * q[8]) * inv;
    out.y = (c01 * q[3] + c11 * q[6] + c12 * q[8]) * inv;
    out.z = (c02 * q[3] + c12 * q[6] + c22 * q[8]) * inv;
    return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
  }
};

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

    // Guard against non-manifold link-condition pinch (fast flat scan — zero heap allocations!)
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

// ================================================================================================
// 3D Thin-Plate Spline (TPS, phi(r) = r, regularized biharmonic RBF + affine)
// ================================================================================================
struct Tps3D {
  std::vector<D3> src;
  std::vector<D3> w;   // RBF weights (size = N)
  D3 c0{}, cx{}, cy{}, cz{};  // Affine part: c0 + cx*x + cy*y + cz*z
  bool valid = false;

  bool fit(const std::vector<D3>& s_pts, const std::vector<D3>& t_pts, double lambda = 8e-4) {
    const size_t n = s_pts.size();
    if (n < 6u || n != t_pts.size()) return false;
    src = s_pts;
    const size_t m = n + 4u;
    std::vector<double> A(m * m, 0.0);
    std::vector<double> bx(m, 0.0), by(m, 0.0), bz(m, 0.0);

    for (size_t i = 0; i < n; ++i) {
      A[i * m + i] = lambda;
      for (size_t j = i + 1u; j < n; ++j) {
        // 3D biharmonic TPS kernel phi(r) = -r is conditionally POSITIVE definite,
        // so +lambda on the diagonal guarantees strictly positive regularization (zero singular blowup)!
        const double r = -len3(s_pts[i] - s_pts[j]);
        A[i * m + j] = r;
        A[j * m + i] = r;
      }
      A[i * m + n + 0] = 1.0;       A[(n + 0) * m + i] = 1.0;
      A[i * m + n + 1] = s_pts[i].x; A[(n + 1) * m + i] = s_pts[i].x;
      A[i * m + n + 2] = s_pts[i].y; A[(n + 2) * m + i] = s_pts[i].y;
      A[i * m + n + 3] = s_pts[i].z; A[(n + 3) * m + i] = s_pts[i].z;
      bx[i] = t_pts[i].x;
      by[i] = t_pts[i].y;
      bz[i] = t_pts[i].z;
    }

    // Gaussian elimination with partial pivoting (3 simultaneous RHS columns!)
    for (size_t col = 0; col < m; ++col) {
      size_t piv = col;
      double best = std::fabs(A[col * m + col]);
      for (size_t r = col + 1u; r < m; ++r) {
        const double v = std::fabs(A[r * m + col]);
        if (v > best) { best = v; piv = r; }
      }
      if (best < 1e-13) return false;
      if (piv != col) {
        for (size_t j = col; j < m; ++j) std::swap(A[col * m + j], A[piv * m + j]);
        std::swap(bx[col], bx[piv]);
        std::swap(by[col], by[piv]);
        std::swap(bz[col], bz[piv]);
      }
      const double diag = A[col * m + col];
      for (size_t r = col + 1u; r < m; ++r) {
        const double fac = A[r * m + col] / diag;
        if (std::fabs(fac) < 1e-15) continue;
        A[r * m + col] = 0.0;
        for (size_t j = col + 1u; j < m; ++j) A[r * m + j] -= fac * A[col * m + j];
        bx[r] -= fac * bx[col];
        by[r] -= fac * by[col];
        bz[r] -= fac * bz[col];
      }
    }
    std::vector<double> xx(m, 0.0), xy(m, 0.0), xz(m, 0.0);
    for (size_t ii = m; ii-- > 0;) {
      double sx = bx[ii], sy = by[ii], sz = bz[ii];
      for (size_t j = ii + 1u; j < m; ++j) {
        const double a = A[ii * m + j];
        sx -= a * xx[j]; sy -= a * xy[j]; sz -= a * xz[j];
      }
      const double inv = 1.0 / A[ii * m + ii];
      xx[ii] = sx * inv; xy[ii] = sy * inv; xz[ii] = sz * inv;
    }

    w.resize(n);
    for (size_t i = 0; i < n; ++i) w[i] = {xx[i], xy[i], xz[i]};
    c0 = {xx[n + 0], xy[n + 0], xz[n + 0]};
    cx = {xx[n + 1], xy[n + 1], xz[n + 1]};
    cy = {xx[n + 2], xy[n + 2], xz[n + 2]};
    cz = {xx[n + 3], xy[n + 3], xz[n + 3]};
    valid = true;
    return true;
  }

  D3 eval(const D3& p) const noexcept {
    D3 r = c0 + cx * p.x + cy * p.y + cz * p.z;
    for (size_t i = 0; i < src.size(); ++i) {
      const double d = -len3(p - src[i]);
      r.x += w[i].x * d;
      r.y += w[i].y * d;
      r.z += w[i].z * d;
    }
    return r;
  }
};

// Extract anatomically monotonic bone landmarks (ZERO end-swapping on long bones!):
//   mode 0 (small bones / vertebrae / carpals / tarsals / patella): centroid only
//   mode 1 (long bones: Humerus, Radius, Ulna, Femur, Tibia, Fibula, Clavicula):
//          5 strictly monotonic longitudinal slice centroids (5%, 25%, 50%, 75%, 95%)
//   mode 2 (broad bones: Head, Jaw, Sternum, Sacrum, Pelvis, Scapula):
//          centroid + 6 cardinal poles (filtered by bone-centroid consistency!)
//   mode 3 (ribs): centroid + posterior (-Z) + anterior (+Z) + lateral (+X/-X) poles
std::vector<D3> extract_bone_landmarks(const std::vector<D3>& pts, int mode, int8_t side_hint = 0) {
  std::vector<D3> lm;
  if (pts.empty()) return lm;
  D3 ctr{};
  for (const auto& p : pts) ctr = ctr + p;
  ctr = ctr * (1.0 / static_cast<double>(pts.size()));
  lm.push_back(ctr);

  auto extremal = [&](const D3& dir, double frac) -> D3 {
    double pmin = 1e18, pmax = -1e18;
    for (const auto& p : pts) {
      const double pr = dot3(p, dir);
      pmin = std::min(pmin, pr);
      pmax = std::max(pmax, pr);
    }
    const double thr = pmax - frac * std::max(1e-4, pmax - pmin);
    D3 s{};
    size_t c = 0u;
    for (const auto& p : pts) {
      if (dot3(p, dir) >= thr) { s = s + p; ++c; }
    }
    return (c > 0u) ? (s * (1.0 / static_cast<double>(c))) : ctr;
  };

  if (mode == 0) {
    return lm;  // Centroid only — zero noisy off-axis flips on small/vertebral bones!
  }

  if (mode == 1) {
    // Strictly monotonic longitudinal slices along canonical anatomical bone axis
    D3 bmin{1e18,1e18,1e18}, bmax{-1e18,-1e18,-1e18};
    for (const auto& p : pts) {
      bmin.x = std::min(bmin.x, p.x); bmax.x = std::max(bmax.x, p.x);
      bmin.y = std::min(bmin.y, p.y); bmax.y = std::max(bmax.y, p.y);
      bmin.z = std::min(bmin.z, p.z); bmax.z = std::max(bmax.z, p.z);
    }
    const D3 sp = bmax - bmin;
    const D3 ax = (sp.y >= sp.x && sp.y >= sp.z) ? D3{0,1,0} : ((sp.x >= sp.z) ? D3{1,0,0} : D3{0,0,1});
    const double p0 = dot3(bmin, ax), p1 = dot3(bmax, ax);
    lm.clear();
    for (double f : {0.05, 0.25, 0.50, 0.75, 0.95}) {
      const double target = p0 + f * (p1 - p0);
      const double band = 0.07 * std::max(1e-4, p1 - p0);
      D3 s{};
      size_t c = 0u;
      for (const auto& p : pts) {
        if (std::fabs(dot3(p, ax) - target) <= band) { s = s + p; ++c; }
      }
      if (c > 0u) lm.push_back(s * (1.0 / static_cast<double>(c)));
      else lm.push_back(ctr);
    }
    return lm;
  }

  if (mode == 3) {
    // Ribs: well-ordered posterior/anterior/lateral curve anchors
    lm.push_back(extremal({0, 0, -1}, 0.10));
    lm.push_back(extremal({0, 0,  1}, 0.10));
    if (side_hint != 0) lm.push_back(extremal({static_cast<double>(side_hint), 0, 0}, 0.10));
    return lm;
  }

  // mode == 2 (Broad irregular bones: Head, Jaw, Sternum, Sacrum, Pelvis, Scapula)
  const std::array<D3, 6> dirs{{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}}};
  for (const auto& d : dirs) lm.push_back(extremal(d, 0.10));
  return lm;
}

// ================================================================================================
// Spatial Hash Grid over CT Skeleton for Fast Cortical Clearance & Joint-ID Assignment
// ================================================================================================
struct SkelVertex {
  D3 pos;
  D3 norm;
  uint8_t jid = 0u;
};

struct SkelHash {
  double cell = 0.020;
  std::vector<SkelVertex> verts;
  std::unordered_map<int64_t, std::vector<uint32_t>> grid;

  static int64_t key(int ix, int iy, int iz) noexcept {
    return (static_cast<int64_t>(ix) * 73856093LL) ^
           (static_cast<int64_t>(iy) * 19349663LL) ^
           (static_cast<int64_t>(iz) * 83492791LL);
  }

  void build(const bs::anatomy::ProceduralSkeleton& skel) {
    verts.clear();
    grid.clear();
    for (const auto& p : skel.parts) {
      const size_t nv = p.positions.size() / 3u;
      const bool hn = (p.normals.size() == nv * 3u);
      const bool hj = (p.vertex_joint_id.size() == nv);
      const uint8_t def_j = static_cast<uint8_t>(bs::anatomy::classify_bone_joint(p.name));
      const size_t step = (nv > 12000u) ? 2u : 1u;
      for (size_t i = 0; i < nv; i += step) {
        SkelVertex sv{};
        sv.pos = {p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
        sv.norm = hn ? norm3({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]}) : D3{0, 1, 0};
        sv.jid = hj ? p.vertex_joint_id[i] : def_j;
        const uint32_t idx = static_cast<uint32_t>(verts.size());
        verts.push_back(sv);
        const int ix = static_cast<int>(std::floor(sv.pos.x / cell));
        const int iy = static_cast<int>(std::floor(sv.pos.y / cell));
        const int iz = static_cast<int>(std::floor(sv.pos.z / cell));
        grid[key(ix, iy, iz)].push_back(idx);
      }
    }
  }

  bool nearest(const D3& q, double max_r, SkelVertex& out_sv, double& out_d,
               int8_t req_side = 0, uint32_t allowed_jmask = 0xFFFFFFFFu) const {
    auto jid_allowed = [req_side, allowed_jmask](uint8_t jid) -> bool {
      if (jid >= 20u || ((allowed_jmask >> jid) & 1u) == 0u) return false;
      if (req_side == 0 || jid < 6u) return true;  // Midline joints 0..5 always valid
      const bool is_left_j = (jid % 2u == 0u);     // 6,8,10,12,14,16,18 = Left; 7,9,11,13,15,17,19 = Right
      return (req_side > 0) ? is_left_j : !is_left_j;
    };
    const int cx = static_cast<int>(std::floor(q.x / cell));
    const int cy = static_cast<int>(std::floor(q.y / cell));
    const int cz = static_cast<int>(std::floor(q.z / cell));
    const int rad = std::max(1, static_cast<int>(std::ceil(max_r / cell)));
    double best_d2 = max_r * max_r;
    uint32_t best_i = std::numeric_limits<uint32_t>::max();
    for (int dx = -rad; dx <= rad; ++dx)
      for (int dy = -rad; dy <= rad; ++dy)
        for (int dz = -rad; dz <= rad; ++dz) {
          auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
          if (it == grid.end()) continue;
          for (uint32_t idx : it->second) {
            if (!jid_allowed(verts[idx].jid)) continue;
            const D3 d = verts[idx].pos - q;
            const double d2 = dot3(d, d);
            if (d2 < best_d2) { best_d2 = d2; best_i = idx; }
          }
        }
    if (best_i == std::numeric_limits<uint32_t>::max()) return false;
    out_sv = verts[best_i];
    out_d = std::sqrt(best_d2);
    return true;
  }
};

// Map BodyParts3D anatomical bone concept name -> OpenSkeleton CT bone name
std::string map_bp3d_bone_to_os(const std::string& bp_name_raw) {
  const std::string n = to_lower(bp_name_raw);
  if (n == "frontal bone" || n == "occipital bone" || n == "sphenoid bone" || n == "ethmoid" ||
      contains(n, "parietal bone") || contains(n, "temporal bone") || contains(n, "maxilla") ||
      contains(n, "zygomatic bone") || contains(n, "nasal bone")) {
    return "Head";
  }
  if (n == "mandible") return "Jaw";
  if (n == "hyoid bone") return "Hyoid";
  if (n == "manubrium" || n == "body of sternum" || n == "xiphoid process") return "Sternum";
  if (n == "sacrum") return "Sacrum";
  if (n == "atlas") return "C1";
  if (n == "axis") return "C2";

  const std::array<std::pair<const char*, int>, 12> ords{{
      {"first ", 1}, {"second ", 2}, {"third ", 3}, {"fourth ", 4}, {"fifth ", 5}, {"sixth ", 6},
      {"seventh ", 7}, {"eighth ", 8}, {"ninth ", 9}, {"tenth ", 10}, {"eleventh ", 11}, {"twelfth ", 12},
  }};
  for (const auto& [w, num] : ords) {
    if (contains(n, w)) {
      if (contains(n, "cervical vertebra")) return "C" + std::to_string(num);
      if (contains(n, "thoracic vertebra")) return "T" + std::to_string(num);
      if (contains(n, "lumbar vertebra")) return "L" + std::to_string(num);
      if (contains(n, "rib")) {
        const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
        if (*suf) return "Rib" + std::to_string(num) + suf;
      }
      if (contains(n, "metacarpal")) {
        const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
        if (*suf) return "HandMeta" + std::to_string(num) + suf;
      }
      if (contains(n, "metatarsal")) {
        const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
        if (*suf) return "FootMeta" + std::to_string(num) + suf;
      }
    }
  }

  const char* suf = contains(n, "left ") ? "_L" : (contains(n, "right ") ? "_R" : "");
  if (!*suf) return "";
  if (contains(n, "clavicle")) return std::string("Clavicula") + suf;
  if (contains(n, "scapula") && !contains(n, "levator") && !contains(n, "subscap")) return std::string("Scapula") + suf;
  if (contains(n, "humerus")) return std::string("Humerus") + suf;
  if (contains(n, "radius")) return std::string("Radius") + suf;
  if (contains(n, "ulna")) return std::string("Ulna") + suf;
  if (contains(n, "hip bone")) return std::string("Pelvis") + suf;
  if (contains(n, "femur")) return std::string("Femur") + suf;
  if (contains(n, "patella")) return std::string("Patella") + suf;
  if (contains(n, "tibia")) return std::string("Tibia") + suf;
  if (contains(n, "fibula")) return std::string("Fibula") + suf;
  if (contains(n, "calcaneus")) return std::string("Cal") + suf;
  if (contains(n, "talus")) return std::string("Tal") + suf;
  if (contains(n, "cuboid")) return std::string("Cub") + suf;
  if (contains(n, "navicular bone of")) return std::string("Nav") + suf;
  if (contains(n, "capitate")) return std::string("HandCapitatum") + suf;
  if (contains(n, "proximal phalanx of")) {
    if (contains(n, "thumb")) return std::string("HandProxP1") + suf;
    if (contains(n, "index")) return std::string("HandProxP2") + suf;
    if (contains(n, "middle")) return std::string("HandProxP3") + suf;
    if (contains(n, "ring")) return std::string("HandProxP4") + suf;
    if (contains(n, "little finger")) return std::string("HandProxP5") + suf;
    if (contains(n, "big toe")) return std::string("FootProxP1") + suf;
    if (contains(n, "second toe")) return std::string("FootProxP2") + suf;
    if (contains(n, "third toe")) return std::string("FootProxP3") + suf;
    if (contains(n, "fourth toe")) return std::string("FootProxP4") + suf;
    if (contains(n, "little toe")) return std::string("FootProxP5") + suf;
  }
  return "";
}

int bone_landmark_mode(const std::string& os_name) {
  if (os_name == "Head" || os_name == "Jaw" || os_name == "Sternum" || os_name == "Sacrum" ||
      os_name.rfind("Pelvis_", 0) == 0 || os_name.rfind("Scapula_", 0) == 0) return 2;
  if (os_name.rfind("Femur_", 0) == 0 || os_name.rfind("Tibia_", 0) == 0 || os_name.rfind("Fibula_", 0) == 0 ||
      os_name.rfind("Humerus_", 0) == 0 || os_name.rfind("Radius_", 0) == 0 || os_name.rfind("Ulna_", 0) == 0 ||
      os_name.rfind("Clavicula_", 0) == 0) return 1;
  if (os_name.rfind("Rib", 0) == 0) return 3;
  return 0;
}

bool should_exclude_structure(const std::string& name_lower) {
  static const char* kExcl[] = {
      "lateral rectus", "medial rectus", "superior rectus", "inferior rectus",
      "superior oblique", "inferior oblique", "levator palpebrae",
      "uvular", "veli palatini", "pharyngeal constrictor", "palatopharyngeus",
      "salpingopharyngeus", "stylopharyngeus", "crico-arytenoid", "arytenoid",
      "thyro-arytenoid", "vocalis", "cricothyroid", "aryepiglotticus",
      "genioglossus", "hyoglossus", "external anal sphincter", "superficial perineal muscle",
      "set of dorsal interossei", "set of palmar interossei", "set of lumbricals",
      "interosseous membrane", "long plantar ligament", "check ligament",
      "artery", "vein", "nerve", "plexus", "ligament",
  };
  for (const char* w : kExcl) {
    if (contains(name_lower, w)) return true;
  }
  return false;
}

/// Returns: region_id (0=HeadNeck, 1=TrunkCore, 2=UpperLimb, 3=HipThigh, 4=LowerLeg)
/// and TPS chain index (0=HeadNeck, 1=TrunkCore, 2=UpperLimbL, 3=UpperLimbR, 4=LowerLimbL, 5=LowerLimbR).
void classify_muscle(const std::string& name_lower, int8_t side, uint8_t& out_region, int& out_tps,
                     size_t& out_target_tris, bool& out_is_aponeurosis, bool& out_is_tendon) {
  out_is_aponeurosis = contains(name_lower, "iliotibial") || contains(name_lower, "linea alba") ||
                       contains(name_lower, "retinaculum") || contains(name_lower, "fascia") ||
                       contains(name_lower, "aponeuro") || contains(name_lower, "decussation") ||
                       contains(name_lower, "tendinous arch");
  out_is_tendon = contains(name_lower, "calcaneal tendon") || contains(name_lower, "intermediate tendon");

  const bool is_pelvic_floor =
      contains(name_lower, "coccygeus") || contains(name_lower, "iliococcygeus") ||
      contains(name_lower, "pubococcygeus") || contains(name_lower, "puborectalis") ||
      contains(name_lower, "levator ani") || contains(name_lower, "perineal");

  // 1. Region & TPS routing
  const bool is_head_neck =
      contains(name_lower, "platysma") || contains(name_lower, "sternocleidomastoid") ||
      contains(name_lower, "scalenus") || contains(name_lower, "digastric") ||
      contains(name_lower, "mylohyoid") || contains(name_lower, "geniohyoid") ||
      contains(name_lower, "stylohyoid") || contains(name_lower, "omohyoid") ||
      contains(name_lower, "sternohyoid") || contains(name_lower, "sternothyroid") ||
      contains(name_lower, "thyrohyoid") || contains(name_lower, "longus colli") ||
      contains(name_lower, "longus capitis") || contains(name_lower, "rectus capitis") ||
      contains(name_lower, "obliquus capitis") || contains(name_lower, "splenius") ||
      contains(name_lower, "cervicis") || contains(name_lower, "capitis") ||
      contains(name_lower, "cervical") || contains(name_lower, "intermediate tendon");

  const bool is_upper_limb =
      contains(name_lower, "deltoid") || contains(name_lower, "biceps brachii") ||
      contains(name_lower, "triceps brachii") || contains(name_lower, "brachialis") ||
      contains(name_lower, "coracobrachialis") || contains(name_lower, "brachioradialis") ||
      contains(name_lower, "anconeus") || contains(name_lower, "pronator") ||
      contains(name_lower, "supinator") || contains(name_lower, "carpi") ||
      contains(name_lower, "palmaris") || contains(name_lower, "pollicis") ||
      contains(name_lower, "indicis") || contains(name_lower, "of left hand") ||
      contains(name_lower, "of right hand") || contains(name_lower, "of hand") ||
      contains(name_lower, "wrist") || contains(name_lower, "digitorum superficialis") ||
      contains(name_lower, "digitorum profundus") || (contains(name_lower, "extensor digitorum") && !contains(name_lower, "longus")) ||
      contains(name_lower, "extensor digiti minimi") || contains(name_lower, "supraspinatus") ||
      contains(name_lower, "infraspinatus") || contains(name_lower, "subscapularis") ||
      contains(name_lower, "teres major") || contains(name_lower, "teres minor") ||
      contains(name_lower, "subclavius") || contains(name_lower, "pectoralis minor");

  const bool is_trunk_shoulder_bridge =
      contains(name_lower, "pectoralis major") || contains(name_lower, "serratus anterior") ||
      contains(name_lower, "trapezius") || contains(name_lower, "rhomboid") ||
      contains(name_lower, "levator scapulae");

  const bool is_lower_leg =
      contains(name_lower, "gastrocnemius") || contains(name_lower, "soleus") ||
      contains(name_lower, "calcaneal tendon") || contains(name_lower, "plantaris") ||
      contains(name_lower, "popliteus") || contains(name_lower, "tibialis") ||
      contains(name_lower, "fibularis") || contains(name_lower, "hallucis") ||
      contains(name_lower, "of left foot") || contains(name_lower, "of right foot") ||
      contains(name_lower, "of foot") || contains(name_lower, "digitorum longus") ||
      contains(name_lower, "digitorum brevis") || contains(name_lower, "flexor accessorius");

  const bool is_hip_thigh =
      contains(name_lower, "gluteus") || contains(name_lower, "tensor fasciae") ||
      contains(name_lower, "iliotibial") || contains(name_lower, "piriformis") ||
      contains(name_lower, "obturator") || contains(name_lower, "gemellus") ||
      contains(name_lower, "quadratus femoris") || contains(name_lower, "iliacus") ||
      contains(name_lower, "psoas") || contains(name_lower, "pectineus") ||
      contains(name_lower, "sartorius") || contains(name_lower, "rectus femoris") ||
      contains(name_lower, "vastus") || (contains(name_lower, "adductor ") && !contains(name_lower, "pollicis") && !contains(name_lower, "hallucis")) ||
      contains(name_lower, "gracilis") || contains(name_lower, "biceps femoris") ||
      contains(name_lower, "semitendinosus") || contains(name_lower, "semimembranosus");

  if (is_pelvic_floor) {
    // Route clinical MRI pelvic floor to HipThigh mesh (`region=3`), warped via bilateral TrunkCore TPS (`tps=1`,
    // anchored symmetrically onto Pelvis_L + Pelvis_R + Sacrum for authentic Female/Male obstetric outlet dimorphism!)
    out_region = 3u;
    out_tps = 1;
  } else if (is_lower_leg) {
    out_region = 4u;
    out_tps = (side >= 0) ? 4 : 5;
  } else if (is_hip_thigh) {
    out_region = 3u;
    out_tps = (side >= 0) ? 4 : 5;
  } else if (is_upper_limb) {
    out_region = 2u;
    out_tps = (side >= 0) ? 2 : 3;
  } else if (is_trunk_shoulder_bridge) {
    out_region = 1u;
    out_tps = (side >= 0) ? 2 : 3;  // Uses UpperLimb TPS which includes Sternum+Spine+Ribs+Scapula+Humerus!
  } else if (is_head_neck) {
    out_region = 0u;
    out_tps = 0;
  } else {
    out_region = 1u;
    out_tps = 1;
  }

  // 2. Anatomical triangle budget (elevated on bending hero joints to prevent squat/shoulder triangular kinks!)
  const bool is_hero_hi =
      contains(name_lower, "pectoralis major") || contains(name_lower, "deltoid") ||
      contains(name_lower, "trapezius") || contains(name_lower, "gluteus maximus") ||
      contains(name_lower, "vastus lateralis") || contains(name_lower, "iliotibial") ||
      contains(name_lower, "external oblique") || contains(name_lower, "serratus anterior") ||
      contains(name_lower, "adductor magnus") || contains(name_lower, "gracilis");

  const bool is_hero =
      is_hero_hi ||
      contains(name_lower, "gluteus medius") || contains(name_lower, "rectus femoris") ||
      contains(name_lower, "vastus medialis") || contains(name_lower, "vastus intermedius") ||
      contains(name_lower, "biceps brachii") || contains(name_lower, "triceps brachii") ||
      contains(name_lower, "gastrocnemius") || contains(name_lower, "soleus") ||
      contains(name_lower, "sternocleidomastoid") || contains(name_lower, "platysma") ||
      contains(name_lower, "infraspinatus") || contains(name_lower, "biceps femoris") ||
      contains(name_lower, "semitendinosus") || contains(name_lower, "semimembranosus") ||
      contains(name_lower, "sartorius") || contains(name_lower, "tibialis anterior") ||
      contains(name_lower, "brachioradialis") || contains(name_lower, "calcaneal tendon") ||
      contains(name_lower, "tensor fasciae") || contains(name_lower, "brachialis") ||
      contains(name_lower, "teres major");

  const bool is_mid_hi =
      contains(name_lower, "adductor longus") || contains(name_lower, "adductor brevis") ||
      contains(name_lower, "adductor minimus") || contains(name_lower, "obturator") ||
      contains(name_lower, "pectineus") || contains(name_lower, "iliacus") ||
      contains(name_lower, "psoas") || contains(name_lower, "piriformis") ||
      contains(name_lower, "extensor digitorum") || contains(name_lower, "flexor digitorum") ||
      contains(name_lower, "extensor pollicis longus") || contains(name_lower, "flexor pollicis longus");

  const bool is_hand_intrinsic =
      contains(name_lower, "of left hand") || contains(name_lower, "of right hand") ||
      contains(name_lower, "pollicis brevis") || contains(name_lower, "opponens") ||
      contains(name_lower, "adductor pollicis");

  const bool is_small =
      contains(name_lower, "rotator") || contains(name_lower, "intertransversar") ||
      contains(name_lower, "interspinal") || contains(name_lower, "levatores costarum") ||
      contains(name_lower, "of left foot") || contains(name_lower, "of right foot") ||
      contains(name_lower, "hallucis brevis") || contains(name_lower, "digitorum brevis") ||
      contains(name_lower, "suboccipital") || contains(name_lower, "obliquus capitis") ||
      contains(name_lower, "rectus capitis");

  if (contains(name_lower, "gluteus maximus")) out_target_tris = 4800u;
  else if (contains(name_lower, "pectoralis major")) out_target_tris = 2400u;
  else if (is_hero_hi) out_target_tris = 1480u;
  else if (is_hero) out_target_tris = 1120u;
  else if (is_mid_hi) out_target_tris = 820u;
  else if (is_hand_intrinsic) out_target_tris = (contains(name_lower, "set of")) ? 520u : 320u;
  else if (is_pelvic_floor) out_target_tris = (contains(name_lower, "perineal") || contains(name_lower, "tendinous arch")) ? 320u : 460u;
  else if (is_small) out_target_tris = 160u;
  else out_target_tris = 380u;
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

template <typename T>
void write_pod(std::ofstream& out, const T& v) {
  out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

void write_string(std::ofstream& out, const std::string& s) {
  const uint16_t len = static_cast<uint16_t>(std::min<size_t>(s.size(), 65535u));
  write_pod(out, len);
  if (len > 0u) out.write(s.data(), len);
}

}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path bp_dir = "vault_staging/bodyparts3d/bp3d_4.0";
  std::filesystem::path ssm_path = "vault_staging/openskeleton/bs_osteology_ssm.bin";
  std::filesystem::path out_path = "vault_staging/bodyparts3d/bs_myology_atlas.bin";

  bool debug_tps = false;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--debug-tps") debug_tps = true;
    else if (k == "--bp3d-dir" && i + 1 < argc) bp_dir = argv[++i];
    else if (k == "--ssm" && i + 1 < argc) ssm_path = argv[++i];
    else if (k == "--out" && i + 1 < argc) out_path = argv[++i];
  }

  const auto obj_dir = bp_dir / "isa_BP3D_4.0_obj_99";
  if (!std::filesystem::exists(obj_dir)) {
    std::fprintf(stderr, "[myology_builder] Missing BP3D OBJ dir: %s\n", obj_dir.c_str());
    return 1;
  }

  // 1. Load OpenSkeleton 102-adult CT SSM & evaluate 3 reference adult skeletons (F23, M25, F85)
  bs::anatomy::OsteologySsmModel ssm;
  if (!ssm.load(ssm_path.string())) {
    std::fprintf(stderr, "[myology_builder] Failed to load CT SSM: %s\n", ssm_path.c_str());
    return 1;
  }
  bs::BodyGenome gf23{}; gf23.sex = bs::BiologicalSex::Female; gf23.age_years = 23.0; gf23.height_m = 1.74;
  bs::BodyGenome gm25{}; gm25.sex = bs::BiologicalSex::Male;   gm25.age_years = 25.0; gm25.height_m = 1.78;
  bs::BodyGenome gf85{}; gf85.sex = bs::BiologicalSex::Female; gf85.age_years = 85.0; gf85.height_m = 1.74;

  const auto df23 = bs::anatomy::derive_dimorphism_profile(gf23);
  const auto dm25 = bs::anatomy::derive_dimorphism_profile(gm25);
  const auto df85 = bs::anatomy::derive_dimorphism_profile(gf85);

  auto sk_f23 = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, gf23, df23, true, 0.0f);
  auto sk_m25 = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, gm25, dm25, true, 0.0f);
  auto sk_f85 = ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, gf85, df85, true, 0.0f);
  const auto rig_f23 = bs::anatomy::extract_ct_skeleton_rig(sk_f23);
  const auto rig_m25 = bs::anatomy::extract_ct_skeleton_rig(sk_m25);
  const auto rig_f85 = bs::anatomy::extract_ct_skeleton_rig(sk_f85);
  bs::anatomy::assign_skeleton_joint_ids(sk_f23, rig_f23);

  auto index_skel_pts = [](const bs::anatomy::ProceduralSkeleton& sk) {
    std::unordered_map<std::string, std::vector<D3>> out;
    for (const auto& p : sk.parts) {
      auto& dst = out[p.name];
      const size_t nv = p.positions.size() / 3u;
      dst.reserve(dst.size() + nv);
      for (size_t i = 0; i < nv; ++i) {
        dst.push_back({p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]});
      }
    }
    return out;
  };
  const auto os_f23 = index_skel_pts(sk_f23);
  const auto os_m25 = index_skel_pts(sk_m25);
  const auto os_f85 = index_skel_pts(sk_f85);

  SkelHash hash_f23, hash_m25, hash_f85;
  hash_f23.build(sk_f23);
  hash_m25.build(sk_m25);
  hash_f85.build(sk_f85);
  std::printf("[myology_builder] Evaluated 3 CT skeletons (F23=%zu parts, M25=%zu, F85=%zu; hash=%zu verts)\n",
              sk_f23.parts.size(), sk_m25.parts.size(), sk_f85.parts.size(), hash_f23.verts.size());

  // 2. Parse BodyParts3D 4.0 IS-A concept list and element table
  std::unordered_map<std::string, std::string> fma_to_name;
  {
    std::ifstream in(bp_dir / "isa_parts_list_e.txt");
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
      std::stringstream ss(line);
      std::string fma, bp, nm;
      if (std::getline(ss, fma, '\t') && std::getline(ss, bp, '\t') && std::getline(ss, nm, '\t')) {
        while (!nm.empty() && (nm.back() == '\r' || nm.back() == ' ')) nm.pop_back();
        fma_to_name[fma] = nm;
      }
    }
  }
  std::unordered_map<std::string, std::vector<std::string>> fma_to_els;
  {
    std::ifstream in(bp_dir / "isa_element_parts.txt");
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
      std::stringstream ss(line);
      std::string fma, nm, el;
      if (std::getline(ss, fma, '\t') && std::getline(ss, nm, '\t') && std::getline(ss, el, '\t')) {
        while (!el.empty() && (el.back() == '\r' || el.back() == ' ')) el.pop_back();
        fma_to_els[fma].push_back(el);
      }
    }
  }

  // Assign each element its most specific FMA concept (smallest element count)
  struct ElMeta { size_t group_sz = 999999u; std::string fma; std::string name; };
  std::unordered_map<std::string, ElMeta> el_meta;
  for (const auto& [fma, els] : fma_to_els) {
    const auto itn = fma_to_name.find(fma);
    const std::string nm = (itn != fma_to_name.end()) ? itn->second : fma;
    for (const auto& el : els) {
      auto& cur = el_meta[el];
      if (els.size() < cur.group_sz) {
        cur = {els.size(), fma, nm};
      }
    }
  }

  // 3. Load 203 BP3D reference bones & aggregate multi-piece bones (Head, Sternum)
  std::unordered_set<std::string> bone_els;
  if (auto it = fma_to_els.find("FMA5018"); it != fma_to_els.end()) {
    bone_els.insert(it->second.begin(), it->second.end());
  }
  for (const auto& [fma, nm] : fma_to_name) {
    const std::string nl = to_lower(nm);
    if (nl == "manubrium" || nl == "body of sternum" || nl == "xiphoid process" ||
        nl == "sacrum" || nl == "mandible" || nl == "hyoid bone") {
      if (auto it = fma_to_els.find(fma); it != fma_to_els.end()) {
        bone_els.insert(it->second.begin(), it->second.end());
      }
    }
  }

  std::unordered_map<std::string, std::vector<D3>> bp_bones;
  for (const auto& el : bone_els) {
    const auto itm = el_meta.find(el);
    if (itm == el_meta.end()) continue;
    const std::string os_name = map_bp3d_bone_to_os(itm->second.name);
    if (os_name.empty()) continue;
    TriMesh tm;
    if (!load_bp3d_obj(obj_dir / (el + ".obj"), tm)) continue;
    auto& dst = bp_bones[os_name];
    dst.insert(dst.end(), tm.verts.begin(), tm.verts.end());
  }

  // 4. Build 6 Regional Bone-Anchored 3D Thin-Plate Splines for (F23, M25, F85)
  auto bone_in_tps = [](const std::string& bn, int tps_id) -> bool {
    const bool is_L = bn.size() >= 2u && bn.compare(bn.size() - 2u, 2u, "_L") == 0;
    const bool is_R = bn.size() >= 2u && bn.compare(bn.size() - 2u, 2u, "_R") == 0;
    const bool is_cerv = (bn.size() == 2u && bn[0] == 'C');
    const bool is_thor = (bn.size() >= 2u && bn[0] == 'T' && std::isdigit(static_cast<unsigned char>(bn[1])));
    const bool is_lumb = (bn.size() == 2u && bn[0] == 'L');
    const bool is_rib = bn.rfind("Rib", 0) == 0;
    const bool is_hand = bn.rfind("Hand", 0) == 0;
    const bool is_foot = bn.rfind("Foot", 0) == 0 || bn.rfind("Cal_", 0) == 0 || bn.rfind("Tal_", 0) == 0 ||
                         bn.rfind("Cub_", 0) == 0 || bn.rfind("Nav_", 0) == 0;
    const bool is_arm = bn.rfind("Humerus_", 0) == 0 || bn.rfind("Radius_", 0) == 0 || bn.rfind("Ulna_", 0) == 0;
    const bool is_sh = bn.rfind("Clavicula_", 0) == 0 || bn.rfind("Scapula_", 0) == 0;
    const bool is_leg = bn.rfind("Femur_", 0) == 0 || bn.rfind("Patella_", 0) == 0 ||
                        bn.rfind("Tibia_", 0) == 0 || bn.rfind("Fibula_", 0) == 0;
    const bool is_pelv = bn.rfind("Pelvis_", 0) == 0;

    switch (tps_id) {
      case 0:  // HeadNeck
        return bn == "Head" || bn == "Jaw" || bn == "Hyoid" || bn == "Sternum" || is_cerv ||
               bn == "T1" || bn == "T2" || bn == "T3" || is_sh ||
               bn == "Rib1_L" || bn == "Rib1_R" || bn == "Rib2_L" || bn == "Rib2_R";
      case 1:  // TrunkCore
        return bn == "C6" || bn == "C7" || is_thor || is_lumb || bn == "Sacrum" || bn == "Sternum" ||
               is_rib || is_pelv || is_sh;
      case 2:  // UpperLimbL (+ ipsilateral torso bridge!)
        return bn == "Sternum" || bn == "C6" || bn == "C7" ||
               (is_thor && bn != "T11" && bn != "T12") ||
               (is_L && (is_rib || is_sh || is_arm || is_hand));
      case 3:  // UpperLimbR (+ ipsilateral torso bridge!)
        return bn == "Sternum" || bn == "C6" || bn == "C7" ||
               (is_thor && bn != "T11" && bn != "T12") ||
               (is_R && (is_rib || is_sh || is_arm || is_hand));
      case 4:  // LowerLimbL (+ pelvis/sacrum/lumbar bridge!)
        return bn == "L3" || bn == "L4" || bn == "L5" || bn == "Sacrum" ||
               (is_L && (is_pelv || is_leg || is_foot));
      case 5:  // LowerLimbR (+ pelvis/sacrum/lumbar bridge!)
        return bn == "L3" || bn == "L4" || bn == "L5" || bn == "Sacrum" ||
               (is_R && (is_pelv || is_leg || is_foot));
    }
    return false;
  };

  std::array<Tps3D, 6> tps_f23, tps_m25, tps_f85;
  size_t matched_bones_total = 0u;
  for (const auto& [os_name, bp_pts] : bp_bones) {
    if (os_f23.count(os_name) && os_m25.count(os_name) && os_f85.count(os_name)) ++matched_bones_total;
  }
  std::printf("[myology_builder] Matched %zu BP3D <-> OpenSkeleton reference bones!\n", matched_bones_total);

  for (int tid = 0; tid < 6; ++tid) {
    std::vector<D3> s_lm, tf_lm, tm_lm, ta_lm;
    for (const auto& [os_name, bp_pts] : bp_bones) {
      if (!bone_in_tps(os_name, tid)) continue;
      auto itf = os_f23.find(os_name);
      auto itm = os_m25.find(os_name);
      auto ita = os_f85.find(os_name);
      if (itf == os_f23.end() || itm == os_m25.end() || ita == os_f85.end()) continue;
      const int mode = bone_landmark_mode(os_name);
      const int8_t bside = (os_name.size() >= 2u && os_name.compare(os_name.size() - 2u, 2u, "_L") == 0)
                               ? 1
                               : ((os_name.size() >= 2u && os_name.compare(os_name.size() - 2u, 2u, "_R") == 0) ? -1 : 0);
      auto l_s = extract_bone_landmarks(bp_pts, mode, bside);
      auto l_f = extract_bone_landmarks(itf->second, mode, bside);
      auto l_m = extract_bone_landmarks(itm->second, mode, bside);
      auto l_a = extract_bone_landmarks(ita->second, mode, bside);
      if (l_s.size() != l_f.size() || l_s.size() != l_m.size() || l_s.size() != l_a.size()) continue;
      // Bone-centroid consistency filter: reject any surface pole whose displacement deviates > 55mm from its own bone centroid!
      auto c_of = [](const std::vector<D3>& v) {
        D3 s{}; for (const auto& p : v) s = s + p; return s * (1.0 / std::max<size_t>(1u, v.size()));
      };
      const D3 bone_d_f = c_of(itf->second) - c_of(bp_pts);
      for (size_t k = 0; k < l_s.size(); ++k) {
        if (len3((l_f[k] - l_s[k]) - bone_d_f) > 0.055) continue;
        bool too_close = false;
        for (const auto& prev : s_lm) {
          if (len3(l_s[k] - prev) < 0.020) { too_close = true; break; }
        }
        if (too_close) continue;
        s_lm.push_back(l_s[k]);
        tf_lm.push_back(l_f[k]);
        tm_lm.push_back(l_m[k]);
        ta_lm.push_back(l_a[k]);
      }
    }
    const double lam = 3.0e-3;
    const bool ok = tps_f23[tid].fit(s_lm, tf_lm, lam) &&
                    tps_m25[tid].fit(s_lm, tm_lm, lam) &&
                    tps_f85[tid].fit(s_lm, ta_lm, lam);
    double rms_mm = 0.0, max_w = 0.0;
    for (const auto& wi : tps_f23[tid].w) max_w = std::max(max_w, len3(wi));
    for (size_t k = 0; k < s_lm.size(); ++k) {
      const double e = len3(tps_f23[tid].eval(s_lm[k]) - tf_lm[k]);
      rms_mm += e * e;
    }
    rms_mm = std::sqrt(rms_mm / std::max<size_t>(1u, s_lm.size())) * 1000.0;
    std::printf("[myology_builder] TPS region %d: landmarks=%zu, fit=%d, F23 RMS=%.2f mm, max|w|=%.2f\n",
                tid, s_lm.size(), ok ? 1 : 0, rms_mm, max_w);
    if (debug_tps && (tid == 2 || tid == 4)) {
      std::printf("  --- Outliers in TPS %d (landmarks=%zu) ---\n", tid, s_lm.size());
      for (size_t k = 0; k < s_lm.size(); ++k) {
        const D3 dk = tf_lm[k] - s_lm[k];
        if (len3(tps_f23[tid].w[k]) > 1.5) {
          std::printf("    lm[%3zu] src=(%+.3f,%+.3f,%+.3f) dst=(%+.3f,%+.3f,%+.3f) d=(%+.3f,%+.3f,%+.3f) |w|=%.2f\n",
                      k, s_lm[k].x, s_lm[k].y, s_lm[k].z, tf_lm[k].x, tf_lm[k].y, tf_lm[k].z, dk.x, dk.y, dk.z, len3(tps_f23[tid].w[k]));
        }
      }
      // Also probe local TPS Jacobian around FJ1468M (shoulder) or FJ1421M (knee)!
      const std::string probe_el = (tid == 2) ? "FJ1468M" : "FJ1421M";
      TriMesh pm;
      if (load_bp3d_obj(obj_dir / (probe_el + ".obj"), pm)) {
        double max_ratio = 0.0;
        D3 bu0{}, bu1{}, au0{}, au1{};
        for (const auto& t : pm.tris) {
          for (int e = 0; e < 3; ++e) {
            const D3 a = pm.verts[t[e]], b = pm.verts[t[(e + 1) % 3]];
            const double d0 = len3(b - a);
            if (d0 < 1e-4) continue;
            const D3 ta = tps_f23[tid].eval(a), tb = tps_f23[tid].eval(b);
            const double d1 = len3(tb - ta);
            if (d1 / d0 > max_ratio) { max_ratio = d1 / d0; bu0 = a; bu1 = b; au0 = ta; au1 = tb; }
          }
        }
        std::printf("  PROBE %s: max_edge_stretch=%.2fx | raw=(%+.3f,%+.3f,%+.3f)->(%+.3f,%+.3f,%+.3f) [%.1fmm] => tps=(%+.3f,%+.3f,%+.3f)->(%+.3f,%+.3f,%+.3f) [%.1fmm]\n",
                    probe_el.c_str(), max_ratio, bu0.x, bu0.y, bu0.z, bu1.x, bu1.y, bu1.z, len3(bu1-bu0)*1000.0,
                    au0.x, au0.y, au0.z, au1.x, au1.y, au1.z, len3(au1-au0)*1000.0);
      }
    }
    if (!ok) {
      std::fprintf(stderr, "[myology_builder] TPS fit failed for region %d!\n", tid);
      return 1;
    }
  }
  if (debug_tps) return 0;

  // 5. Collect all unique skeletal muscle / tendon / aponeurosis / fascia OBJ elements
  std::unordered_set<std::string> mus_els;
  const std::array<const char*, 4> root_fmas{"FMA5022", "FMA85453", "FMA10474", "FMA32558"};
  for (const char* rf : root_fmas) {
    if (auto it = fma_to_els.find(rf); it != fma_to_els.end()) {
      mus_els.insert(it->second.begin(), it->second.end());
    }
  }
  for (const auto& [fma, nm] : fma_to_name) {
    const std::string nl = to_lower(nm);
    if (contains(nl, "iliotibial") || contains(nl, "calcaneal tendon") || contains(nl, "linea alba") ||
        contains(nl, "flexor retinaculum") || contains(nl, "decussation") || contains(nl, "intermediate tendon") ||
        contains(nl, "trapezius") || contains(nl, "tendinous arch of levator ani")) {
      if (auto it = fma_to_els.find(fma); it != fma_to_els.end()) {
        mus_els.insert(it->second.begin(), it->second.end());
      }
    }
  }
  // Remove legacy unilateral pelvic-floor duplicates superseded by the complete bilateral FJ2542..FJ2553 MRI set!
  for (const char* dup_el : {"FJ1449M", "FJ1450", "FJ1450M", "FJ1453M", "FJ1457M", "FJ1458M", "FJ1465", "FJ1465M"}) {
    mus_els.erase(dup_el);
  }

  std::vector<std::string> sorted_els(mus_els.begin(), mus_els.end());
  std::sort(sorted_els.begin(), sorted_els.end());

  struct BuiltStruct {
    std::string fj_id, fma_id, name;
    uint8_t region_id = 1u;
    int8_t side = 0;
    uint8_t is_aponeurosis = 0u;
    float scale_male = 0.0f, scale_age = 0.0f, scale_bulge = 0.0f;
    float vol_cm3 = 0.0f, pcsa_cm2 = 0.0f, rest_len_mm = 0.0f;
    std::vector<float> pos_f;
    std::vector<int16_t> d_male, d_age, d_bulge;
    std::vector<uint8_t> mat_id, ao, joint_id, joint_id_b, joint_w_a;
    std::vector<int8_t> fiber_oct;  // nv * 2 octahedral unit 3D anatomical fiber tangent
    std::vector<uint32_t> indices;
  };

  std::vector<BuiltStruct> built;
  built.reserve(sorted_els.size());
  size_t total_raw_tris = 0u, total_dec_tris = 0u, skipped = 0u;
  std::array<size_t, 5> region_counts{};

  for (const auto& el : sorted_els) {
    const auto itm = el_meta.find(el);
    if (itm == el_meta.end()) continue;
    std::string nm = itm->second.name;
    if (el == "FJ1448") nm = "linea alba";
    const std::string nl = to_lower(nm);
    if (should_exclude_structure(nl)) { ++skipped; continue; }

    TriMesh mesh;
    if (!load_bp3d_obj(obj_dir / (el + ".obj"), mesh)) { ++skipped; continue; }
    total_raw_tris += mesh.tris.size();

    // Determine anatomical side from physical X centroid FIRST (fixes BodyParts3D metadata typos like FJ1469/FJ1469M!)
    D3 raw_ctr{};
    for (const auto& v : mesh.verts) raw_ctr = raw_ctr + v;
    raw_ctr = raw_ctr * (1.0 / static_cast<double>(mesh.verts.size()));
    int8_t side = 0;
    if (raw_ctr.x > 0.012) side = +1;
    else if (raw_ctr.x < -0.012) side = -1;
    else if (contains(nl, "left ")) side = +1;
    else if (contains(nl, "right ")) side = -1;

    // Auto-correct swapped left/right text labels when raw geometry contradicts metadata
    if (side == -1 && contains(nl, "left ")) {
      const size_t pos = nl.find("left ");
      nm.replace(pos, 5u, "right ");
    } else if (side == +1 && contains(nl, "right ")) {
      const size_t pos = nl.find("right ");
      nm.replace(pos, 6u, "left ");
    }
    const std::string nl_fixed = to_lower(nm);

    uint8_t region_id = 1u;
    int tps_id = 1;
    size_t target_tris = 320u;
    bool is_aponeurosis = false, is_tendon = false;
    classify_muscle(nl_fixed, side, region_id, tps_id, target_tris, is_aponeurosis, is_tendon);

    auto measure_max_e = [](const std::vector<D3>& vs, const std::vector<std::array<uint32_t, 3>>& ts) {
      double me = 0.0;
      for (const auto& t : ts) {
        me = std::max({me, len3(vs[t[1]] - vs[t[0]]), len3(vs[t[2]] - vs[t[1]]), len3(vs[t[0]] - vs[t[2]])});
      }
      return me;
    };
    const double raw_me = measure_max_e(mesh.verts, mesh.tris);

    // 1. Subdivide coarse 2376-tri BP3D Gluteus maximus 1->4 before TPS/Taubin smooth (eliminates flat facets!)
    if (contains(nl_fixed, "gluteus maximus") && mesh.tris.size() < 2800u) {
      std::unordered_map<uint64_t, uint32_t> mid_cache;
      mid_cache.reserve(mesh.tris.size() * 2u);
      auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
        const uint64_t ek = (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
        auto it = mid_cache.find(ek);
        if (it != mid_cache.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(mesh.verts.size());
        mesh.verts.push_back((mesh.verts[a] + mesh.verts[b]) * 0.5);
        mid_cache.emplace(ek, idx);
        return idx;
      };
      std::vector<std::array<uint32_t, 3>> sub_tris;
      sub_tris.reserve(mesh.tris.size() * 4u);
      for (const auto& t : mesh.tris) {
        const uint32_t m01 = get_mid(t[0], t[1]);
        const uint32_t m12 = get_mid(t[1], t[2]);
        const uint32_t m20 = get_mid(t[2], t[0]);
        sub_tris.push_back({t[0], m01, m20});
        sub_tris.push_back({m01, t[1], m12});
        sub_tris.push_back({m20, m12, t[2]});
        sub_tris.push_back({m01, m12, m20});
      }
      mesh.tris = std::move(sub_tris);
    } else {
      // Garland-Heckbert QEM simplify in BP3D space before TPS warp
      simplify_qem(mesh, target_tris);
    }
    if (mesh.verts.size() < 4u || mesh.tris.size() < 2u) { ++skipped; continue; }
    const double qem_me = measure_max_e(mesh.verts, mesh.tris);

    // 2. Non-rigidly warp all vertices to F23, M25, F85 CT skeleton spaces
    const size_t nv = mesh.verts.size();
    std::vector<D3> pf(nv), pm(nv), pa(nv);
    for (size_t i = 0; i < nv; ++i) {
      pf[i] = tps_f23[tps_id].eval(mesh.verts[i]);
      pm[i] = tps_m25[tps_id].eval(mesh.verts[i]);
      pa[i] = tps_f85[tps_id].eval(mesh.verts[i]);
    }
    const double tps_me = measure_max_e(pf, mesh.tris);
    if (el == "FJ1468M" || el == "FJ1421M" || el == "FJ1480M" || el == "FJ1504M" || el == "FJ1469") {
      double y0 = 1e9, y1 = -1e9;
      for (const auto& p : pf) { y0 = std::min(y0, p.y); y1 = std::max(y1, p.y); }
      std::printf("[myology_builder] TRACE %s (%s, side=%d, tps=%d): max_e raw=%.1f -> qem=%.1f -> tps=%.1f mm | Y=[%.3f, %.3f]\n",
                  el.c_str(), nm.c_str(), side, tps_id, raw_me * 1000.0, qem_me * 1000.0, tps_me * 1000.0, y0, y1);
    }

    // Ensure outward winding via positive signed volume on F23
    double vol_m3 = signed_volume_m3(pf, mesh.tris);
    if (vol_m3 < 0.0) {
      for (auto& t : mesh.tris) std::swap(t[1], t[2]);
      vol_m3 = -vol_m3;
    }

    // 3. Principal fiber axis u in [0..1] for authentic MTJ, belly bulge & cortical clearance
    D3 ctr_f{};
    const D3 pca = compute_pca_axis(pf, ctr_f);
    double u_min = 1e18, u_max = -1e18;
    for (const auto& p : pf) {
      const double pr = dot3(p - ctr_f, pca);
      u_min = std::min(u_min, pr);
      u_max = std::max(u_max, pr);
    }
    const double u_span = std::max(0.010, u_max - u_min);

    // 4. Spatial-hash Bone Cortical Clearance + Volume-Preserving Taubin Smooth + Enthesis Pinning +
    //    Holzbaur (2007) Upper-Limb Physiological Calibration + External Oblique Linea Semilunaris Window!
    std::vector<std::vector<uint32_t>> adj(nv);
    for (const auto& t : mesh.tris) {
      adj[t[0]].push_back(t[1]); adj[t[0]].push_back(t[2]);
      adj[t[1]].push_back(t[0]); adj[t[1]].push_back(t[2]);
      adj[t[2]].push_back(t[0]); adj[t[2]].push_back(t[1]);
    }
    auto taubin_smooth = [&](std::vector<D3>& pts) {
      for (double lam : {0.33, -0.34}) {
        std::vector<D3> nxt = pts;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          D3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + pts[nb];
          avg = avg * (1.0 / static_cast<double>(adj[i].size()));
          nxt[i] = pts[i] + (avg - pts[i]) * lam;
        }
        pts = std::move(nxt);
      }
    };
    // Multi-pass Taubin smoothing on broad superficial hero sheets & proximal hip/pelvic-outlet muscles
    // to eliminate QEM sawtooth borders, blocky lithotomy adductor slabs, and lateral rib/ITB spikes!
    const bool is_prox_hip_frame =
        contains(nl_fixed, "adductor") || contains(nl_fixed, "obturator") ||
        contains(nl_fixed, "gracilis") || contains(nl_fixed, "pectineus") ||
        contains(nl_fixed, "iliacus") || contains(nl_fixed, "psoas") ||
        contains(nl_fixed, "rectus femoris") || contains(nl_fixed, "vastus lateralis") ||
        contains(nl_fixed, "iliotibial") || contains(nl_fixed, "serratus anterior");
    const int taubin_passes =
        contains(nl_fixed, "gluteus maximus") ? 7
        : (contains(nl_fixed, "serratus anterior") || contains(nl_fixed, "external oblique")) ? 4
        : (contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "trapezius") || is_prox_hip_frame) ? 3
        : (contains(nl_fixed, "of left hand") || contains(nl_fixed, "of right hand")) ? 2 : 1;
    for (int tp = 0; tp < taubin_passes; ++tp) {
      taubin_smooth(pf);
      taubin_smooth(pm);
      taubin_smooth(pa);
    }

    auto smoothstep01_d = [](double e0, double e1, double x) -> double {
      const double denom = (std::fabs(e1 - e0) < 1e-6) ? ((e1 >= e0) ? 1e-6 : -1e-6) : (e1 - e0);
      const double t = std::clamp((x - e0) / denom, 0.0, 1.0);
      return t * t * (3.0 - 2.0 * t);
    };

    // Holzbaur et al. (2007) MRI Upper-Limb Volume Calibration: BP3D donor had slim upper-arm bellies
    // (Deltoid 278 vs ~410 cm^3, Triceps 288 vs ~430 cm^3, Brachialis 86 vs ~135 cm^3) relative to legs/torso!
    // Inflate along smooth belly normals so upper arms look anatomically proportional to healthy adults!
    double arm_cal_f = 0.0, arm_cal_m = 0.0;
    if (region_id == 2u && !is_aponeurosis && !is_tendon) {
      if (contains(nl_fixed, "deltoid")) { arm_cal_f = 0.0046; arm_cal_m = 0.0068; }
      else if (contains(nl_fixed, "triceps brachii")) { arm_cal_f = 0.0050; arm_cal_m = 0.0074; }
      else if (contains(nl_fixed, "biceps brachii")) { arm_cal_f = 0.0034; arm_cal_m = 0.0054; }
      else if (contains(nl_fixed, "brachialis") || contains(nl_fixed, "coracobrachialis")) { arm_cal_f = 0.0040; arm_cal_m = 0.0058; }
      else if (contains(nl_fixed, "brachioradialis") || contains(nl_fixed, "carpi") ||
               contains(nl_fixed, "pronator") || contains(nl_fixed, "supinator") ||
               contains(nl_fixed, "palmaris") || contains(nl_fixed, "digitorum") ||
               contains(nl_fixed, "pollicis longus") || contains(nl_fixed, "indicis")) {
        arm_cal_f = 0.0020; arm_cal_m = 0.0034;
      }
    }
    if (arm_cal_f > 0.0) {
      const auto n_pre_f = compute_vertex_normals(pf, mesh.tris);
      const auto n_pre_m = compute_vertex_normals(pm, mesh.tris);
      const auto n_pre_a = compute_vertex_normals(pa, mesh.tris);
      for (size_t i = 0; i < nv; ++i) {
        const double u = std::clamp((dot3(pf[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
        const double bw = std::pow(std::sin(kPi * u), 1.10);
        pf[i] = pf[i] + n_pre_f[i] * (arm_cal_f * bw);
        pm[i] = pm[i] + n_pre_m[i] * (arm_cal_m * bw);
        pa[i] = pa[i] + n_pre_a[i] * (arm_cal_f * 0.72 * bw);
      }
    }

    // External Oblique (`FJ1452/FJ1452M`) authentic curved Linea Semilunaris window:
    // True Linea semilunaris curves smoothly from |x|~0.074m at costal margin down to |x|~0.036m at pubis!
    // Tuck the medial anterior rectus-sheath zone cleanly (-13.5 mm Z) behind our sculpted 6-pack Rectus abdominis
    // so there are ZERO lower-abdomen Z-fighting red polka-dots!
    const bool is_ext_oblique = contains(nl_fixed, "external oblique");
    const bool is_pec_major   = contains(nl_fixed, "pectoralis major");
    const bool is_glut_max    = contains(nl_fixed, "gluteus maximus");
    const bool is_deep_t2_back =
        contains(nl_fixed, "splenius") || contains(nl_fixed, "rhomboid") ||
        contains(nl_fixed, "semispinalis") || contains(nl_fixed, "spinalis") ||
        contains(nl_fixed, "iliocostalis cervicis");
    const bool is_pubo_sling =
        contains(nl_fixed, "puborectalis") || contains(nl_fixed, "pubococcygeus") ||
        contains(nl_fixed, "superficial perineal");
    auto linea_semi_x = [](double y) -> double {
      const double t = std::clamp((y - 0.86) / 0.38, 0.0, 1.0);
      return 0.052 + 0.030 * t;
    };
    if (is_ext_oblique) {
      auto tuck_rectus_window = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].z > 0.015) {
            const double xs = linea_semi_x(pts[i].y);
            const double rw = smoothstep01_d(xs + 0.010, xs - 0.016, std::fabs(pts[i].x));
            const double zw = smoothstep01_d(0.015, 0.045, pts[i].z);
            pts[i].z -= 0.0260 * rw * zw;
          }
        }
      };
      tuck_rectus_window(pf);
      tuck_rectus_window(pm);
      tuck_rectus_window(pa);
    }
    if (contains(nl_fixed, "linea alba")) {
      // Seat Linea alba flush inside the midline rectus furrow (ZERO floating vertical stick in front of pubis!)
      auto seat_linea_alba = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          const double low_w = smoothstep01_d(1.18, 0.90, pts[i].y);
          pts[i].z -= (0.0082 + 0.0032 * low_w);
          pts[i].x *= 0.76;
        }
      };
      seat_linea_alba(pf);
      seat_linea_alba(pm);
      seat_linea_alba(pa);
    }
    if (is_pec_major) {
      // Straighten MRI-voxel staircase along ENTIRE medial sternal origin & keep cleanly proud (+2.4 mm) of sternum cortex!
      auto smooth_sternal_pec = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          const double ax = std::fabs(pts[i].x);
          if (pts[i].z > 0.015 && ax < 0.052) {
            const double sgn = (pts[i].x >= 0.0) ? 1.0 : -1.0;
            const double y_curve = 0.0195 + 0.0165 * smoothstep01_d(1.32, 1.18, pts[i].y);
            if (ax < y_curve + 0.014) {
              const double ew = smoothstep01_d(y_curve + 0.014, y_curve - 0.004, ax);
              const double target_x = std::max(ax, y_curve);
              pts[i].x = sgn * (ax + (target_x - ax) * (0.98 * ew));
              pts[i].z += 0.0024 * ew;
            }
          }
        }
      };
      smooth_sternal_pec(pf);
      smooth_sternal_pec(pm);
      smooth_sternal_pec(pa);
      for (int p = 0; p < 3; ++p) {
        taubin_smooth(pf);
        taubin_smooth(pm);
        taubin_smooth(pa);
      }
    }
    if (contains(nl_fixed, "trapezius")) {
      // Drape Trapezius smoothly & symmetrically over C7-T4 spinous processes (clean diamond speculum!)
      auto smooth_trap_diamond = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y >= 1.28 && pts[i].y <= 1.46 && std::fabs(pts[i].x) < 0.056 && pts[i].z < -0.115) {
            const double yw = smoothstep01_d(1.28, 1.33, pts[i].y) * smoothstep01_d(1.46, 1.40, pts[i].y);
            const double xw = smoothstep01_d(0.056, 0.022, std::fabs(pts[i].x));
            pts[i].z -= 0.0032 * yw * xw;
          }
        }
      };
      smooth_trap_diamond(pf);
      smooth_trap_diamond(pm);
      smooth_trap_diamond(pa);
    }
    if (is_glut_max) {
      // Gently feather Gluteus maximus anterior-lateral margin over wide smooth band (ZERO abrupt diagonal step crease!)
      auto feather_glute_edge = [&](std::vector<D3>& pts) {
        const auto ng = compute_vertex_normals(pts, mesh.tris);
        for (size_t i = 0; i < nv; ++i) {
          const double lat_w = smoothstep01_d(0.095, 0.155, std::fabs(pts[i].x)) *
                               smoothstep01_d(-0.095, -0.020, pts[i].z);
          if (lat_w > 0.01) {
            pts[i] = pts[i] - ng[i] * (0.0016 * lat_w);
          }
        }
      };
      feather_glute_edge(pf);
      feather_glute_edge(pm);
      feather_glute_edge(pa);
    }
    if (contains(nl_fixed, "iliotibial")) {
      // Lift Iliotibial tract cleanly (+2.6 mm superficial/lateral) along mid-thigh so Vastus Lateralis
      // never pokes red nubs through the white aponeurotic band in Standing, Squat, or Bridge poses!
      auto lift_itb = [&](std::vector<D3>& pts) {
        const auto ni = compute_vertex_normals(pts, mesh.tris);
        for (size_t i = 0; i < nv; ++i) {
          const double u = std::clamp((dot3(pts[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
          const double w = std::pow(std::sin(kPi * u), 0.75);
          const double lat_out = (pts[i].x >= 0.0) ? 1.0 : -1.0;
          if (ni[i].x * lat_out > 0.15) {
            pts[i] = pts[i] + ni[i] * (0.0026 * w);
          }
        }
      };
      lift_itb(pf);
      lift_itb(pm);
      lift_itb(pa);
    }
    if (contains(nl_fixed, "vastus lateralis")) {
      // Gently seat the superficial-lateral Vastus Lateralis ridge (-2.0 mm medial) directly beneath the
      // Iliotibial band so the aponeurosis glides smoothly across the lateral thigh without piercing!
      auto tuck_vl_under_itb = [&](std::vector<D3>& pts) {
        const auto nv_l = compute_vertex_normals(pts, mesh.tris);
        for (size_t i = 0; i < nv; ++i) {
          const double lat_out = (pts[i].x >= 0.0) ? 1.0 : -1.0;
          if (nv_l[i].x * lat_out > 0.45 && pts[i].y > 0.46 && pts[i].y < 0.86 &&
              pts[i].z > -0.048 && pts[i].z < 0.048) {
            const double yw = smoothstep01_d(0.46, 0.54, pts[i].y) * smoothstep01_d(0.86, 0.78, pts[i].y);
            const double zw = 1.0 - smoothstep01_d(0.015, 0.048, std::fabs(pts[i].z));
            pts[i] = pts[i] - nv_l[i] * (0.0022 * yw * zw);
          }
        }
      };
      tuck_vl_under_itb(pf);
      tuck_vl_under_itb(pm);
      tuck_vl_under_itb(pa);
    }
    if (is_deep_t2_back) {
      // Keep deep upper-back/neck tendons cleanly anterior (+6.5 mm Z) beneath superficial Trapezius C7-T4 speculum
      // (eliminates asymmetric protruding grey tendon pebbles flanking the dorsal thoracic midline!)
      const double tuck_amt = contains(nl_fixed, "rhomboid") ? 0.0055 : 0.0075;
      auto tuck_under_trap = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y >= 1.22 && pts[i].y <= 1.44 && std::fabs(pts[i].x) < 0.068 && pts[i].z < -0.105) {
            const double yw = smoothstep01_d(1.22, 1.26, pts[i].y) * smoothstep01_d(1.44, 1.40, pts[i].y);
            const double xw = smoothstep01_d(0.068, 0.045, std::fabs(pts[i].x));
            pts[i].z += tuck_amt * yw * xw;
          }
        }
      };
      tuck_under_trap(pf);
      tuck_under_trap(pm);
      tuck_under_trap(pa);
    }
    if (is_pubo_sling) {
      // Fuse Left & Right Puborectalis / Pubococcygeus posterior midline smoothly into a continuous U-shaped
      // anorectal sling & anococcygeal raphe (closes the artificial 7.6 mm BP3D segmentation gap behind rectum!)
      auto fuse_anorectal_sling = [&](std::vector<D3>& pts) {
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].z < -0.036 && std::fabs(pts[i].x) < 0.014) {
            const double zw = smoothstep01_d(-0.036, -0.052, pts[i].z);
            const double xw = smoothstep01_d(0.014, 0.003, std::fabs(pts[i].x));
            pts[i].x *= (1.0 - 0.94 * zw * xw);
          }
        }
      };
      fuse_anorectal_sling(pf);
      fuse_anorectal_sling(pm);
      fuse_anorectal_sling(pa);
    }

    const bool is_thoracic_drape = is_pec_major || is_ext_oblique || contains(nl_fixed, "serratus anterior");
    auto apply_cortical_clearance = [&](std::vector<D3>& pts, const SkelHash& shash) {
      std::vector<D3> push(nv, {0, 0, 0});
      for (size_t i = 0; i < nv; ++i) {
        const double u = std::clamp((dot3(pts[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
        const double belly_w = is_thoracic_drape
                                   ? std::max(0.65, std::pow(std::sin(kPi * u), 0.85))
                                   : std::pow(std::sin(kPi * u), 1.15);
        if (belly_w < 0.15) continue;
        SkelVertex sv{};
        double d = 0.0;
        if (shash.nearest(pts[i], 0.015, sv, d)) {
          const double sd = dot3(pts[i] - sv.pos, sv.norm);
          const double min_c = is_thoracic_drape ? 0.0036 : 0.0012;
          if (sd < min_c && sd > -0.012) {
            const double mag = std::min(0.009, (min_c - sd) * belly_w);
            push[i] = sv.norm * mag;
          }
        }
      }
      for (int pass = 0; pass < 2; ++pass) {
        std::vector<D3> next_p = push;
        for (size_t i = 0; i < nv; ++i) {
          if (adj[i].empty()) continue;
          D3 avg{};
          for (uint32_t nb : adj[i]) avg = avg + push[nb];
          avg = avg * (1.0 / static_cast<double>(adj[i].size()));
          next_p[i] = push[i] * 0.55 + avg * 0.45;
        }
        push = std::move(next_p);
      }
      for (size_t i = 0; i < nv; ++i) pts[i] = pts[i] + push[i];
    };
    apply_cortical_clearance(pf, hash_f23);
    apply_cortical_clearance(pm, hash_m25);
    apply_cortical_clearance(pa, hash_f85);

    // Region-aware skeletal joint mask so hanging forearms never steal thigh vertices and
    // thorax ribs never steal upper-arm/forearm shafts during nearest-bone joint lookup!
    auto bit = [](uint8_t j) -> uint32_t { return 1u << j; };
    uint32_t jmask = 0xFFFFFFFFu;
    const bool is_pelvic_floor_m =
        contains(nl_fixed, "coccygeus") || contains(nl_fixed, "iliococcygeus") ||
        contains(nl_fixed, "pubococcygeus") || contains(nl_fixed, "puborectalis") ||
        contains(nl_fixed, "levator ani") || contains(nl_fixed, "perineal");
    const bool is_forearm_or_hand = (region_id == 2u) && (
        contains(nl_fixed, "carpi") || contains(nl_fixed, "pollicis") || contains(nl_fixed, "indicis") ||
        contains(nl_fixed, "digitorum") || contains(nl_fixed, "digiti minimi") ||
        contains(nl_fixed, "pronator") || contains(nl_fixed, "supinator") ||
        contains(nl_fixed, "palmaris") || contains(nl_fixed, "brachioradialis") ||
        contains(nl_fixed, "anconeus") || contains(nl_fixed, "of left hand") ||
        contains(nl_fixed, "of right hand") || contains(nl_fixed, "wrist"));
    const bool is_arm_shaft = (region_id == 2u) && (
        contains(nl_fixed, "deltoid") || contains(nl_fixed, "biceps brachii") ||
        contains(nl_fixed, "triceps brachii") || contains(nl_fixed, "brachialis") ||
        contains(nl_fixed, "coracobrachialis"));
    const bool is_pec_bridge =
        contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "pectoralis minor");
    if (is_pelvic_floor_m) {
      jmask = bit(0);  // Strictly PelvisRoot (Pelvis_L/R + Sacrum) -> ZERO hip-flex tearing in Squat/Lithotomy!
    } else if (is_forearm_or_hand) {
      jmask = bit(8) | bit(9) | bit(10) | bit(11) | bit(12) | bit(13);
    } else if (is_arm_shaft) {
      jmask = bit(6) | bit(7) | bit(8) | bit(9) | bit(10) | bit(11);
    } else if (is_pec_bridge) {
      jmask = bit(2) | bit(6) | bit(7) | bit(8) | bit(9);
    } else if (region_id == 3u || region_id == 4u) {
      jmask = bit(0) | bit(1) | bit(14) | bit(15) | bit(16) | bit(17) | bit(18) | bit(19);
    } else if (region_id == 0u) {
      jmask = bit(2) | bit(3) | bit(4) | bit(5) | bit(6) | bit(7);
    } else if (region_id == 1u) {
      jmask = bit(0) | bit(1) | bit(2) | bit(3) | bit(6) | bit(7) | bit(8) | bit(9);
    }

    // Periosteal Tendon Enthesis Pinning + Smooth Extrinsic Digital-Tendon MCP Compression:
    // Prevents coarse BP3D forearm tendons from stretching giant cobweb triangles across flexed knuckles
    // (our high-res articulated per-phalanx Digital Extensor Hoods & Flexor Tendon Sheaths take over cleanly at MCP!).
    const bool is_extrinsic_finger_muscle = (region_id == 2u) && (
        contains(nl_fixed, "digitorum superficialis") || contains(nl_fixed, "digitorum profundus") ||
        contains(nl_fixed, "extensor digitorum") || contains(nl_fixed, "extensor digiti minimi") ||
        contains(nl_fixed, "extensor indicis") || contains(nl_fixed, "extensor pollicis") ||
        contains(nl_fixed, "flexor pollicis longus") || contains(nl_fixed, "abductor pollicis longus"));
    if (is_extrinsic_finger_muscle) {
      auto compress_past_mcp = [&](std::vector<D3>& pts, const bs::anatomy::SkeletonRig& rig_ref, const SkelHash& shash) {
        const double y_wrist = static_cast<double>(rig_ref.joints[(side >= 0) ? 12u : 13u].pivot[1]);
        // Terminate extrinsic forearm finger/thumb tendons cleanly at the carpal retinaculum handoff,
        // tapering radially toward the muscle's own carpal-band centroid so ZERO sideways flat fins poke off the wrist!
        const double y_cut = contains(nl_fixed, "pollicis") ? (y_wrist - 0.010) : (y_wrist - 0.022);
        D3 cut_ctr{};
        int cut_cnt = 0;
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y >= y_cut && pts[i].y <= y_cut + 0.026) {
            cut_ctr = cut_ctr + pts[i];
            ++cut_cnt;
          }
        }
        if (cut_cnt == 0) {
          for (size_t i = 0; i < nv; ++i) { cut_ctr = cut_ctr + pts[i]; ++cut_cnt; }
        }
        if (cut_cnt > 0) cut_ctr = cut_ctr * (1.0 / static_cast<double>(cut_cnt));
        for (size_t i = 0; i < nv; ++i) {
          if (pts[i].y < y_cut) {
            const double dy = y_cut - pts[i].y;
            const double taper = std::exp(-dy / 0.014);
            pts[i].x = cut_ctr.x + (pts[i].x - cut_ctr.x) * (0.18 + 0.82 * taper);
            pts[i].z = cut_ctr.z + (pts[i].z - cut_ctr.z) * (0.18 + 0.82 * taper);
            pts[i].y = y_cut - 0.004 * std::tanh(dy / 0.016);
            SkelVertex sv{};
            double db = 0.0;
            // Strict <= 12 mm local bone snap so carpal tendon tips seat cleanly flush against wrist bones!
            if (shash.nearest(pts[i], 0.014, sv, db, side, jmask)) {
              const D3 delta = (sv.pos + sv.norm * 0.0008) - pts[i];
              const double dl = len3(delta);
              if (dl > 1e-6) {
                pts[i] = pts[i] + delta * (std::min(0.008, dl * 0.72) / dl);
              }
            }
          }
        }
      };
      compress_past_mcp(pf, rig_f23, hash_f23);
      compress_past_mcp(pm, rig_m25, hash_m25);
      compress_past_mcp(pa, rig_f85, hash_f85);
    }

    if ((region_id == 2u || region_id == 3u || region_id == 4u || (region_id == 1u && nv < 48u)) && !is_aponeurosis && !is_pelvic_floor_m) {
      const bool is_subscap = contains(nl_fixed, "subscapularis");
      auto pin_enthesis_tips = [&](std::vector<D3>& pts, const SkelHash& shash) {
        const double y_wrist = static_cast<double>(rig_f23.joints[(side >= 0) ? 12u : 13u].pivot[1]);
        for (size_t i = 0; i < nv; ++i) {
          const double u = std::clamp((dot3(pts[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
          const double tip_w = std::max(1.0 - smoothstep01_d(0.0, is_subscap ? 0.14 : 0.075, u),
                                        smoothstep01_d(is_subscap ? 0.86 : 0.925, 1.0, u));
          const bool is_finger_tendon = (is_forearm_or_hand && pts[i].y < y_wrist - 0.010);
          if (!is_finger_tendon && tip_w < 0.05) continue;
          SkelVertex sv{};
          double db = 0.0;
          const double sr = (is_finger_tendon || is_subscap) ? 0.036 : 0.024;
          if (shash.nearest(pts[i], sr, sv, db, side, jmask)) {
            if (is_finger_tendon && db > 0.0010) {
              const D3 anchor = sv.pos + sv.norm * 0.0006;
              pts[i] = pts[i] + (anchor - pts[i]) * 0.96;
            } else if (tip_w >= 0.05 && db > 0.0014) {
              const D3 anchor = sv.pos + sv.norm * 0.0008;
              pts[i] = pts[i] + (anchor - pts[i]) * (0.94 * tip_w);
            }
          }
        }
      };
      pin_enthesis_tips(pf, hash_f23);
      pin_enthesis_tips(pm, hash_m25);
      pin_enthesis_tips(pa, hash_f85);
    }

    vol_m3 = std::fabs(signed_volume_m3(pf, mesh.tris));
    const auto nrm_f = compute_vertex_normals(pf, mesh.tris);

    // 5. Compute belly bulge vectors, adult sarcopenia atrophy on F85, MTJ material, AO, and RigJointId
    BuiltStruct bs_out{};
    bs_out.fj_id = el;
    bs_out.fma_id = itm->second.fma;
    bs_out.name = nm;
    bs_out.region_id = region_id;
    bs_out.side = side;
    bs_out.is_aponeurosis = (is_aponeurosis || is_tendon) ? 1u : 0u;
    bs_out.vol_cm3 = static_cast<float>(std::max(0.2, vol_m3 * 1e6));
    bs_out.rest_len_mm = static_cast<float>(u_span * 1000.0);
    bs_out.pcsa_cm2 = static_cast<float>(std::max(0.1, (vol_m3 * 1e6) / std::max(1.5, u_span * 100.0)));

    bs_out.pos_f.resize(nv * 3u);
    bs_out.mat_id.resize(nv);
    bs_out.ao.resize(nv);
    bs_out.joint_id.resize(nv);
    bs_out.joint_id_b.resize(nv);
    bs_out.joint_w_a.resize(nv, 255u);
    bs_out.fiber_oct.resize(nv * 2u, 0);
    std::vector<D3> dm_vec(nv), da_vec(nv), db_vec(nv);

    // 5A. True Anatomical 3D Muscle Fiber Direction Field (convergent fans, obliques, bipennate chevrons, PCA!)
    const double s_sgn = (side >= 0) ? 1.0 : -1.0;
    auto eval_anatomical_fiber = [&](const D3& p, const D3& n_v) -> D3 {
      D3 f = pca;
      if (contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "pectoralis minor")) {
        // Fan radiating from broad sternoclavicular/costal origin into humeral bicipital crest!
        const D3 ins = contains(nl_fixed, "minor") ? D3{s_sgn * 0.145, 1.410, 0.030}
                                                   : D3{s_sgn * 0.180, 1.385, 0.015};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "latissimus dorsi")) {
        // Broad dorsal fan converging superiorly-laterally onto humeral intertubercular sulcus!
        const D3 ins{s_sgn * 0.172, 1.375, -0.015};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "trapezius")) {
        // 3-part fan: upper descending to acromion, middle transverse, lower ascending to scapular spine!
        const D3 ins{s_sgn * 0.145, 1.445, -0.055};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "deltoid")) {
        // 3-head multipennate fan converging from clavicle/acromion/scapular spine down to deltoid tuberosity!
        const D3 ins{s_sgn * 0.205, 1.255, -0.008};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "external oblique")) {
        // Iconic 45-deg "hands-in-pockets" inferomedial oblique fibers!
        f = norm3({-s_sgn * 0.66, -0.69, 0.29});
      } else if (contains(nl_fixed, "internal oblique")) {
        // Perpendicular superomedial oblique fibers!
        f = norm3({-s_sgn * 0.66, +0.69, 0.29});
      } else if (contains(nl_fixed, "transversus abdominis")) {
        // Transverse circumferential belt fibers!
        f = norm3({-s_sgn * 0.90, 0.0, 0.43});
      } else if (contains(nl_fixed, "serratus anterior")) {
        // Forward-and-slightly-downward costal digitations!
        f = norm3({-s_sgn * 0.44, -0.22, 0.87});
      } else if (contains(nl_fixed, "gluteus maximus")) {
        // Iconic 45-deg inferolateral gluteal fibers from sacrum/ilium -> gluteal tuberosity & IT band!
        f = norm3({s_sgn * 0.72, -0.66, 0.20});
      } else if (contains(nl_fixed, "gluteus medius") || contains(nl_fixed, "gluteus minimus")) {
        // Fan converging down onto greater trochanter!
        const D3 ins{s_sgn * 0.165, 0.875, -0.010};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "rectus femoris")) {
        // Authentic bipennate chevron angling outward from the central anterior aponeurotic tendon!
        const double dx_mid = p.x - ctr_f.x;
        f = norm3({(dx_mid >= 0.0 ? 1.0 : -1.0) * 0.26, -0.96, 0.06});
      } else if (contains(nl_fixed, "vastus medialis")) {
        // Iconic oblique VMO fibers angling ~48 deg inferolaterally toward medial patellar border!
        const double vmo_w = std::clamp((0.68 - p.y) / 0.20, 0.0, 1.0);
        f = norm3({s_sgn * (0.34 + 0.36 * vmo_w), -(0.92 - 0.22 * vmo_w), 0.16});
      } else if (contains(nl_fixed, "vastus lateralis")) {
        // Oblique pennate fibers converging inferomedially toward lateral patella!
        f = norm3({-s_sgn * 0.30, -0.94, 0.15});
      } else if (contains(nl_fixed, "gastrocnemius")) {
        // Bipennate convergence toward the central Achilles raphe!
        const double dx_mid = p.x - ctr_f.x;
        f = norm3({(dx_mid >= 0.0 ? -1.0 : 1.0) * 0.26, -0.96, -0.08});
      } else if (contains(nl_fixed, "infraspinatus") || contains(nl_fixed, "supraspinatus") ||
                 contains(nl_fixed, "subscapularis") || contains(nl_fixed, "teres")) {
        // Rotator cuff fan converging into humeral greater/lesser tubercle!
        const D3 ins{s_sgn * 0.185, 1.405, -0.010};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "rhomboid")) {
        f = norm3({s_sgn * 0.82, -0.57, 0.04});
      } else if (contains(nl_fixed, "orbicularis")) {
        // Circular concentric sphincter tangent around local centroid!
        const D3 rel = p - ctr_f;
        f = norm3(cross3({0.0, 0.0, 1.0}, rel));
      } else if (contains(nl_fixed, "buccinator")) {
        f = norm3({-s_sgn * 0.35, -0.06, 0.93});
      } else if (contains(nl_fixed, "masseter")) {
        f = norm3({-s_sgn * 0.12, -0.92, -0.37});
      } else if (contains(nl_fixed, "temporalis")) {
        const D3 ins{s_sgn * 0.055, 1.590, 0.048};
        f = norm3(ins - p);
      } else if (contains(nl_fixed, "sternocleidomastoid")) {
        f = norm3({-s_sgn * 0.44, -0.78, 0.44});
      } else if (contains(nl_fixed, "iliotibial")) {
        f = {0.0, -1.0, 0.0};
      }
      // Project cleanly onto vertex tangent plane so normal mapping & anisotropic GGX are 100% orthogonal!
      D3 t = f - n_v * dot3(f, n_v);
      const double tl = len3(t);
      if (tl < 1e-4) {
        const D3 fb = (std::fabs(n_v.y) < 0.88) ? D3{0.0, 1.0, 0.0} : D3{1.0, 0.0, 0.0};
        t = norm3(fb - n_v * dot3(fb, n_v));
      } else {
        t = t * (1.0 / tl);
      }
      return t;
    };
    auto encode_oct = [](const D3& v) -> std::array<int8_t, 2> {
      const double l1 = std::max(1e-8, std::fabs(v.x) + std::fabs(v.y) + std::fabs(v.z));
      double ox = v.x / l1, oy = v.y / l1;
      if (v.z < 0.0) {
        const double nx = (1.0 - std::fabs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
        const double ny = (1.0 - std::fabs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
        ox = nx; oy = ny;
      }
      return {static_cast<int8_t>(std::clamp(std::llround(ox * 127.0), -127LL, 127LL)),
              static_cast<int8_t>(std::clamp(std::llround(oy * 127.0), -127LL, 127LL))};
    };
    for (size_t i = 0; i < nv; ++i) {
      const auto eo = encode_oct(eval_anatomical_fiber(pf[i], nrm_f[i]));
      bs_out.fiber_oct[i * 2u + 0u] = eo[0];
      bs_out.fiber_oct[i * 2u + 1u] = eo[1];
    }

    uint8_t dom_jid = is_pelvic_floor_m ? 0u : 2u;
    {
      SkelVertex sv{};
      double d = 0.0;
      if (hash_f23.nearest(ctr_f, 0.16, sv, d, is_pelvic_floor_m ? int8_t{0} : side, jmask)) dom_jid = sv.jid;
    }
    std::vector<uint8_t> raw_jid(nv, dom_jid);
    std::vector<double> dist_bone_v(nv, 0.08);
    for (size_t i = 0; i < nv; ++i) {
      SkelVertex sv{};
      double db = 0.08;
      if (hash_f23.nearest(pf[i], 0.14, sv, db, is_pelvic_floor_m ? int8_t{0} : side, jmask)) {
        raw_jid[i] = sv.jid;
        dist_bone_v[i] = db;
      }
    }

    // Kinematic-chain crease-zone 2-bone smooth skinning (NEVER skips intermediate bones like Thigh/Forearm/UpperArm!):
    // Every vertex stays 100% locked to its true local bone shaft, blending smoothly ONLY inside
    // each physiological joint crease zone around `rig_f23.joints[child].pivot`!
    auto jpiv = [&](uint8_t j) -> D3 {
      const auto& p = rig_f23.joints[j].pivot;
      return {static_cast<double>(p[0]), static_cast<double>(p[1]), static_cast<double>(p[2])};
    };
    struct CreaseZone {
      uint8_t parent_j, child_j;
      D3 pivot, axis_to_child;
      double radius_m;
    };
    std::vector<CreaseZone> creases;
    const uint8_t j_sh = (side >= 0) ? 6u : 7u;
    const uint8_t j_ua = (side >= 0) ? 8u : 9u;
    const uint8_t j_fa = (side >= 0) ? 10u : 11u;
    const uint8_t j_hd = (side >= 0) ? 12u : 13u;
    const uint8_t j_th = (side >= 0) ? 14u : 15u;
    const uint8_t j_ll = (side >= 0) ? 16u : 17u;
    const uint8_t j_ft = (side >= 0) ? 18u : 19u;
    if (side != 0 && !is_pelvic_floor_m) {
      const D3 p_ua = jpiv(j_ua), p_fa = jpiv(j_fa), p_hd = jpiv(j_hd);
      const D3 p_th = jpiv(j_th), p_ll = jpiv(j_ll), p_ft = jpiv(j_ft);
      const D3 ax_ua = norm3(p_fa - p_ua);
      const D3 ax_fa = norm3(p_hd - p_fa);
      const D3 ax_th = norm3(p_ll - p_th);
      const D3 ax_ll = norm3(p_ft - p_ll);
      if (is_pec_bridge) {
        creases.push_back({2u, j_ua, p_ua, norm3({static_cast<double>(side), -0.15, -0.10}), 0.068});
      } else {
        creases.push_back({j_sh, j_ua, p_ua, ax_ua, 0.072});
      }
      // Thorax <-> Shoulder crease zone so Trapezius / Rhomboids / Serratus stretch cleanly in Overhead Reach!
      const D3 p_sh_piv = jpiv(j_sh);
      creases.push_back({2u, j_sh, (p_sh_piv + p_ua) * 0.5, norm3({static_cast<double>(side), 0.10, -0.12}), 0.088});
      creases.push_back({j_ua, j_fa, p_fa, ax_fa, 0.046});
      creases.push_back({j_fa, j_hd, p_hd, ax_fa, 0.024});
      creases.push_back({0u, j_th, p_th, ax_th, 0.085});
      creases.push_back({j_th, j_ll, p_ll, ax_ll, 0.048});
      creases.push_back({j_ll, j_ft, p_ft, ax_ll, 0.028});
    }
    creases.push_back({4u, 5u, jpiv(5u), norm3({0.0, -0.75, 0.65}), 0.028});

    // Detect if this hip/thigh muscle spans BOTH PelvisRoot (0) and Thigh (14/15) (Adductors, Hamstrings,
    // Gracilis, Glutes, Sartorius, Pectineus, Iliopsoas) so we give it a WIDE continuous pelvic-to-thigh
    // weight gradient — completely eliminating jagged crotch/ischial tears in Lithotomy, Squat & Running!
    bool spans_hip_joint = false;
    if (region_id == 3u && !is_pelvic_floor_m && side != 0) {
      bool has_pelv = false, has_thigh = false;
      for (uint8_t rj : raw_jid) {
        if (rj == 0u) has_pelv = true;
        if (rj == j_th) has_thigh = true;
      }
      spans_hip_joint = (has_pelv && has_thigh);
    }
    const double y_hip_piv = (side != 0) ? jpiv(j_th).y : 0.89;

    double max_dm = 1e-6, max_da = 1e-6, max_db = 1e-6;
    const bool is_broad_sheet = contains(nl_fixed, "pectoralis major") || contains(nl_fixed, "trapezius") ||
                                contains(nl_fixed, "external oblique") || contains(nl_fixed, "platysma") ||
                                contains(nl_fixed, "deltoid") || contains(nl_fixed, "gluteus") ||
                                contains(nl_fixed, "diaphragm") || is_pelvic_floor_m ||
                                contains(nl_fixed, "adductor") || contains(nl_fixed, "obturator") ||
                                contains(nl_fixed, "pectineus") || contains(nl_fixed, "gracilis");
    const double mtj_end = (contains(nl_fixed, "serratus anterior") || contains(nl_fixed, "external oblique"))
                               ? 0.040
                               : (is_broad_sheet ? 0.075 : 0.125);
    // Physiological Hill Constant-Volume Contraction Bulge (~9-12% radius delta = 3.0..8.2 mm max!):
    // Prevents over-inflated Michelin-man arms, Gluteus border cliffs & distal ankle bulbs at 100% flex!
    const double pcsa_est = std::max(0.5, (vol_m3 * 1e6) / std::max(2.0, u_span * 100.0));
    const double bulge_amp_m = std::clamp(0.0026 + 0.00052 * std::sqrt(pcsa_est) * 2.2, 0.0024, 0.0080);

    std::vector<double> wa_f(nv, 1.0);
    for (size_t i = 0; i < nv; ++i) {
      const double u = std::clamp((dot3(pf[i] - ctr_f, pca) - u_min) / u_span, 0.0, 1.0);
      double belly_w = (is_aponeurosis || is_tendon) ? 0.0 : std::pow(std::sin(kPi * u), 1.65);
      // Taper lower-leg ankle region (y < 0.165 m) cleanly to zero bulge so malleoli stay crisp & slender!
      if (region_id == 4u && pf[i].y < 0.185) {
        belly_w *= smoothstep01_d(0.115, 0.185, pf[i].y);
      }
      // Damp bulge on Gluteus/Oblique perimeter edges so borders stay seamlessly flush with fascia!
      if (is_glut_max) {
        belly_w *= (1.0 - 0.85 * smoothstep01_d(0.105, 0.145, std::fabs(pf[i].x)));
      }
      if (is_ext_oblique) {
        belly_w *= 0.60;
      }

      // Authentic adult age-85 sarcopenia (Lexell 1995 / Janssen 2000: ~20% radial belly atrophy)
      const double sarc_m = -0.0042 * belly_w;
      const D3 pa_sarc = pa[i] + nrm_f[i] * sarc_m;

      // Hypertrophy / Hill constant-volume contraction radial bulge vector (up to 22 mm unit amplitude!)
      const D3 bulge_v = nrm_f[i] * (bulge_amp_m * belly_w);

      dm_vec[i] = pm[i] - pf[i];
      da_vec[i] = pa_sarc - pf[i];
      db_vec[i] = bulge_v;
      max_dm = std::max({max_dm, std::fabs(dm_vec[i].x), std::fabs(dm_vec[i].y), std::fabs(dm_vec[i].z)});
      max_da = std::max({max_da, std::fabs(da_vec[i].x), std::fabs(da_vec[i].y), std::fabs(da_vec[i].z)});
      max_db = std::max({max_db, std::fabs(db_vec[i].x), std::fabs(db_vec[i].y), std::fabs(db_vec[i].z)});

      bs_out.pos_f[i * 3u + 0u] = static_cast<float>(pf[i].x);
      bs_out.pos_f[i * 3u + 1u] = static_cast<float>(pf[i].y);
      bs_out.pos_f[i * 3u + 2u] = static_cast<float>(pf[i].z);

      // Continuous sub-pixel feathered Myotendinous Junction (MTJ) encoding in aMat [50..98]!
      // 50 = 100% rich crimson striated muscle belly -> 98 = 100% pearly-ivory collagen tendon!
      uint8_t encoded_mat = 50u;
      if (is_aponeurosis) {
        encoded_mat = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::DeepFasciaAponeurosis);
      } else if (is_tendon) {
        encoded_mat = 98u;
      } else {
        const D3 rel = pf[i] - ctr_f;
        const bool suppress_wave = (is_pec_major && std::fabs(pf[i].x) < 0.036);
        const double wave = suppress_wave ? 0.0 : (0.022 * std::sin(rel.x * 85.0 + rel.y * 70.0 + rel.z * 80.0));
        const double tw_prox = 1.0 - smoothstep01_d(std::max(0.0, mtj_end - 0.05 + wave), mtj_end + 0.08 + wave, u);
        const double tw_dist = smoothstep01_d(1.0 - mtj_end - 0.08 + wave, std::min(1.0, 1.0 - mtj_end + 0.05 + wave), u);
        double tw = std::clamp(std::max(tw_prox, tw_dist), 0.0, 1.0);
        // Smooth distal ankle tendon transition on lower-leg muscles (y < 0.145 m) for crisp ankle silhouette!
        if (region_id == 4u && pf[i].y < 0.155 && pf[i].y > 0.035 && !contains(nl_fixed, "brevis")) {
          tw = std::max(tw, 0.85 * smoothstep01_d(0.155, 0.095, pf[i].y));
        }
        // Smooth distal wrist tendon transition on extrinsic forearm finger muscles so they hand off seamlessly
        // as pearly-ivory collagen tendons into our procedural ExtensorHood / FlexorSheath apparatus!
        if (is_extrinsic_finger_muscle) {
          const double y_wr_f = static_cast<double>(rig_f23.joints[(side >= 0) ? 12u : 13u].pivot[1]);
          if (pf[i].y < y_wr_f + 0.048) {
            tw = std::max(tw, 0.94 * smoothstep01_d(y_wr_f + 0.048, y_wr_f - 0.004, pf[i].y));
          }
        }
        if (is_ext_oblique && pf[i].z > 0.024) {
          // Authentic curved Linea Semilunaris transition strictly medial to x_semi(y) -> rich crimson flanks!
          const double xs = linea_semi_x(pf[i].y);
          const double apo_w = smoothstep01_d(xs + 0.004, xs - 0.010, std::fabs(pf[i].x)) *
                               smoothstep01_d(0.024, 0.054, pf[i].z);
          tw = std::max(tw, 0.92 * apo_w);
        }
        encoded_mat = static_cast<uint8_t>(50 + static_cast<int>(std::lround(tw * 48.0)));
      }
      bs_out.mat_id[i] = encoded_mat;

      // Local Kinematic-Chain Joint-Crease Dual-Quaternion Skinning Weights!
      uint8_t out_ja = raw_jid[i];
      uint8_t out_jb = raw_jid[i];
      double out_wa_f = 1.0;
      if (spans_hip_joint && (raw_jid[i] == 0u || raw_jid[i] == j_th) && pf[i].y > y_hip_piv - 0.185) {
        // Continuous pelvic-to-proximal-thigh C1 blend (y_hip_piv + 0.055 = 100% PelvisRoot -> y_hip_piv - 0.175 = 100% Thigh!)
        const double t_th = smoothstep01_d(y_hip_piv + 0.055, y_hip_piv - 0.175, pf[i].y);
        out_ja = 0u;
        out_jb = j_th;
        out_wa_f = 1.0 - t_th;
      } else {
        double best_crease_d = 1e9;
        for (const auto& cz : creases) {
          if (raw_jid[i] != cz.parent_j && raw_jid[i] != cz.child_j) continue;
          const double d_piv = len3(pf[i] - cz.pivot);
          if (d_piv < cz.radius_m * 1.65 && d_piv < best_crease_d) {
            const double s_ax = dot3(pf[i] - cz.pivot, cz.axis_to_child);
            if (std::fabs(s_ax) < cz.radius_m) {
              best_crease_d = d_piv;
              const double t_child = smoothstep01_d(-cz.radius_m, +cz.radius_m, s_ax);
              out_ja = cz.parent_j;
              out_jb = cz.child_j;
              out_wa_f = 1.0 - t_child;
            }
          }
        }
      }
      bs_out.joint_id[i] = out_ja;
      bs_out.joint_id_b[i] = out_jb;
      wa_f[i] = out_wa_f;
      const double dist_bone = dist_bone_v[i];
      const double bone_ao = 0.72 + 0.28 * std::clamp(dist_bone / 0.024, 0.0, 1.0);
      const double hemi_ao = 0.80 + 0.20 * std::clamp(0.5 + 0.5 * nrm_f[i].y, 0.0, 1.0);
      const double ao_val = std::clamp(bone_ao * hemi_ao, 0.42, 0.98);
      bs_out.ao[i] = static_cast<uint8_t>(std::lround(ao_val * 255.0));
    }

    // 4-pass topological Laplacian weight smoothing across matching crease pairs (eliminates sharp shoulder/hip/knee bends!)
    for (int wp = 0; wp < 4; ++wp) {
      std::vector<double> nxt_w = wa_f;
      for (size_t i = 0; i < nv; ++i) {
        if (bs_out.joint_id[i] == bs_out.joint_id_b[i] || adj[i].empty()) continue;
        const uint8_t ja = bs_out.joint_id[i], jb = bs_out.joint_id_b[i];
        double sum_w = wa_f[i];
        int cnt = 1;
        for (uint32_t nb : adj[i]) {
          if (bs_out.joint_id[nb] == ja && bs_out.joint_id_b[nb] == jb) { sum_w += wa_f[nb]; ++cnt; }
          else if (bs_out.joint_id[nb] == ja && bs_out.joint_id_b[nb] == ja) { sum_w += 1.0; ++cnt; }
          else if (bs_out.joint_id[nb] == jb && bs_out.joint_id_b[nb] == jb) { sum_w += 0.0; ++cnt; }
        }
        nxt_w[i] = sum_w / static_cast<double>(cnt);
      }
      wa_f = std::move(nxt_w);
    }
    for (size_t i = 0; i < nv; ++i) {
      bs_out.joint_w_a[i] = static_cast<uint8_t>(std::clamp(std::lround(wa_f[i] * 255.0), 0L, 255L));
    }

    bs_out.scale_male = static_cast<float>(max_dm / 32760.0);
    bs_out.scale_age = static_cast<float>(max_da / 32760.0);
    bs_out.scale_bulge = static_cast<float>(max_db / 32760.0);
    bs_out.d_male.resize(nv * 3u);
    bs_out.d_age.resize(nv * 3u);
    bs_out.d_bulge.resize(nv * 3u);

    auto quant = [](double val, float sc) -> int16_t {
      if (sc < 1e-12f) return 0;
      return static_cast<int16_t>(std::clamp(std::llround(val / static_cast<double>(sc)), -32767LL, 32767LL));
    };
    for (size_t i = 0; i < nv; ++i) {
      bs_out.d_male[i * 3u + 0u] = quant(dm_vec[i].x, bs_out.scale_male);
      bs_out.d_male[i * 3u + 1u] = quant(dm_vec[i].y, bs_out.scale_male);
      bs_out.d_male[i * 3u + 2u] = quant(dm_vec[i].z, bs_out.scale_male);
      bs_out.d_age[i * 3u + 0u] = quant(da_vec[i].x, bs_out.scale_age);
      bs_out.d_age[i * 3u + 1u] = quant(da_vec[i].y, bs_out.scale_age);
      bs_out.d_age[i * 3u + 2u] = quant(da_vec[i].z, bs_out.scale_age);
      bs_out.d_bulge[i * 3u + 0u] = quant(db_vec[i].x, bs_out.scale_bulge);
      bs_out.d_bulge[i * 3u + 1u] = quant(db_vec[i].y, bs_out.scale_bulge);
      bs_out.d_bulge[i * 3u + 2u] = quant(db_vec[i].z, bs_out.scale_bulge);
    }

    bs_out.indices.reserve(mesh.tris.size() * 3u);
    for (const auto& t : mesh.tris) {
      bs_out.indices.push_back(t[0]);
      bs_out.indices.push_back(t[1]);
      bs_out.indices.push_back(t[2]);
    }

    total_dec_tris += mesh.tris.size();
    region_counts[region_id]++;
    built.push_back(std::move(bs_out));
  }

  // 5B. Global Cross-Muscle Intermuscular Contact Ambient Occlusion Pass (sculpted anatomical furrows!)
  // Darkens deep intermuscular clefts (deltopectoral sulcus, bicipital groove, linea semilunaris,
  // thigh/calf septa, dorsal grooves) while keeping proud convex muscle bellies crisp & bright!
  {
    struct MusSample { float x, y, z, nx, ny, nz; uint16_t sidx; };
    std::vector<MusSample> ms;
    ms.reserve(360000u);
    constexpr double kCell = 0.014;
    auto ckey = [](int ix, int iy, int iz) -> int64_t {
      return (static_cast<int64_t>(ix) * 73856093LL) ^
             (static_cast<int64_t>(iy) * 19349663LL) ^
             (static_cast<int64_t>(iz) * 83492791LL);
    };
    std::unordered_map<int64_t, std::vector<uint32_t>> mgrid;
    mgrid.reserve(65536u);
    std::vector<std::vector<D3>> all_nrms(built.size());
    for (size_t si = 0; si < built.size(); ++si) {
      const auto& s = built[si];
      const size_t nv_s = s.pos_f.size() / 3u;
      std::vector<D3> pts_s(nv_s);
      for (size_t i = 0; i < nv_s; ++i) {
        pts_s[i] = {s.pos_f[i * 3u], s.pos_f[i * 3u + 1u], s.pos_f[i * 3u + 2u]};
      }
      std::vector<std::array<uint32_t, 3>> tris_s(s.indices.size() / 3u);
      for (size_t t = 0; t < tris_s.size(); ++t) {
        tris_s[t] = {s.indices[t * 3u], s.indices[t * 3u + 1u], s.indices[t * 3u + 2u]};
      }
      all_nrms[si] = compute_vertex_normals(pts_s, tris_s);
      const size_t stride = (nv_s > 2500u) ? 2u : 1u;
      for (size_t i = 0; i < nv_s; i += stride) {
        const uint32_t sid = static_cast<uint32_t>(ms.size());
        ms.push_back({s.pos_f[i * 3u], s.pos_f[i * 3u + 1u], s.pos_f[i * 3u + 2u],
                      static_cast<float>(all_nrms[si][i].x), static_cast<float>(all_nrms[si][i].y),
                      static_cast<float>(all_nrms[si][i].z), static_cast<uint16_t>(si)});
        mgrid[ckey(static_cast<int>(std::floor(s.pos_f[i * 3u] / kCell)),
                   static_cast<int>(std::floor(s.pos_f[i * 3u + 1u] / kCell)),
                   static_cast<int>(std::floor(s.pos_f[i * 3u + 2u] / kCell)))].push_back(sid);
      }
    }
    size_t cleft_verts = 0u;
    for (size_t si = 0; si < built.size(); ++si) {
      auto& s = built[si];
      const size_t nv_s = s.pos_f.size() / 3u;
      std::vector<float> ao_f(nv_s);
      for (size_t i = 0; i < nv_s; ++i) {
        const double px = s.pos_f[i * 3u], py = s.pos_f[i * 3u + 1u], pz = s.pos_f[i * 3u + 2u];
        const D3 n = all_nrms[si][i];
        const int cx = static_cast<int>(std::floor(px / kCell));
        const int cy = static_cast<int>(std::floor(py / kCell));
        const int cz = static_cast<int>(std::floor(pz / kCell));
        double occ_other = 0.0;
        double occ_self = 0.0;
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
              auto it = mgrid.find(ckey(cx + dx, cy + dy, cz + dz));
              if (it == mgrid.end()) continue;
              const auto& bin = it->second;
              const size_t step = std::max<size_t>(1u, bin.size() / 24u);
              for (size_t k = 0; k < bin.size(); k += step) {
                const auto& o = ms[bin[k]];
                const double vx = static_cast<double>(o.x) - px;
                const double vy = static_cast<double>(o.y) - py;
                const double vz = static_cast<double>(o.z) - pz;
                const double d2 = vx * vx + vy * vy + vz * vz;
                if (d2 < 1.5e-6 || d2 > 0.022 * 0.022) continue;
                const double d = std::sqrt(d2);
                const double cos_t = (vx * n.x + vy * n.y + vz * n.z) / d;
                const double fall = 1.0 - d / 0.022;
                if (o.sidx != static_cast<uint16_t>(si)) {
                  // Neighboring muscle wall in cleft or tucked directly overhead!
                  if (cos_t > -0.10) {
                    const double w = std::clamp((cos_t + 0.10) / 1.10, 0.0, 1.0) * fall * fall;
                    occ_other += w;
                  }
                } else if (cos_t > 0.22) {
                  occ_self += (cos_t - 0.22) * fall;
                }
              }
            }
        const double cleft_dark = std::clamp(1.0 - std::min(0.68, occ_other * 0.145) - std::min(0.24, occ_self * 0.065), 0.26, 1.0);
        if (cleft_dark < 0.72) ++cleft_verts;
        const double base_ao = static_cast<double>(s.ao[i]) / 255.0;
        // Expand dynamic range cleanly: convex peaks shine at 0.96-1.00, intermuscular clefts sink to 0.28-0.46!
        ao_f[i] = static_cast<float>(std::clamp(base_ao * cleft_dark * 1.06, 0.24, 1.0));
      }
      // 1-pass topological Laplacian AO smoothing so clefts shade like velvety airbrushed anatomy!
      std::vector<std::vector<uint32_t>> aadj(nv_s);
      for (size_t t = 0; t + 2u < s.indices.size(); t += 3u) {
        const uint32_t a = s.indices[t], b = s.indices[t + 1u], c = s.indices[t + 2u];
        if (a < nv_s && b < nv_s && c < nv_s) {
          aadj[a].push_back(b); aadj[a].push_back(c);
          aadj[b].push_back(a); aadj[b].push_back(c);
          aadj[c].push_back(a); aadj[c].push_back(b);
        }
      }
      std::vector<float> ao_sm = ao_f;
      for (size_t i = 0; i < nv_s; ++i) {
        if (aadj[i].empty()) continue;
        float sum = ao_f[i] * 2.0f;
        for (uint32_t nb : aadj[i]) sum += ao_f[nb];
        ao_sm[i] = sum / static_cast<float>(aadj[i].size() + 2u);
        s.ao[i] = static_cast<uint8_t>(std::clamp(std::lround(ao_sm[i] * 255.0f), 58L, 255L));
      }
    }
    std::printf("[myology_builder] Baked global cross-muscle contact AO: %zu sculpted intermuscular cleft vertices\n",
                cleft_verts);
  }

  // 6. Write compact BMYO0001 binary atlas (v3: includes per-vertex octahedral 3D fiber direction + cross-muscle AO!)
  std::filesystem::create_directories(out_path.parent_path());
  std::ofstream out(out_path, std::ios::binary);
  if (!out.is_open()) {
    std::fprintf(stderr, "[myology_builder] Failed to open output: %s\n", out_path.c_str());
    return 1;
  }
  out.write("BMYO0001", 8);
  const uint32_t version = 3u;
  const uint32_t count = static_cast<uint32_t>(built.size());
  write_pod(out, version);
  write_pod(out, count);
  write_pod(out, 1.74f);
  write_pod(out, 1.78f);
  write_pod(out, 23.0f);
  write_pod(out, 85.0f);
  const std::string attrib =
      "BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International";
  write_string(out, attrib);

  for (const auto& s : built) {
    write_string(out, s.fj_id);
    write_string(out, s.fma_id);
    write_string(out, s.name);
    write_pod(out, s.region_id);
    write_pod(out, s.side);
    write_pod(out, s.is_aponeurosis);
    const uint8_t pad = 0u;
    write_pod(out, pad);

    write_pod(out, s.scale_male);
    write_pod(out, s.scale_age);
    write_pod(out, s.scale_bulge);
    write_pod(out, s.vol_cm3);
    write_pod(out, s.pcsa_cm2);
    write_pod(out, s.rest_len_mm);

    const uint32_t nv = static_cast<uint32_t>(s.pos_f.size() / 3u);
    const uint32_t nt = static_cast<uint32_t>(s.indices.size() / 3u);
    write_pod(out, nv);
    write_pod(out, nt);
    out.write(reinterpret_cast<const char*>(s.pos_f.data()), static_cast<std::streamsize>(s.pos_f.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(s.d_male.data()), static_cast<std::streamsize>(s.d_male.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_age.data()), static_cast<std::streamsize>(s.d_age.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_bulge.data()), static_cast<std::streamsize>(s.d_bulge.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.mat_id.data()), static_cast<std::streamsize>(s.mat_id.size()));
    out.write(reinterpret_cast<const char*>(s.ao.data()), static_cast<std::streamsize>(s.ao.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id.data()), static_cast<std::streamsize>(s.joint_id.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id_b.data()), static_cast<std::streamsize>(s.joint_id_b.size()));
    out.write(reinterpret_cast<const char*>(s.joint_w_a.data()), static_cast<std::streamsize>(s.joint_w_a.size()));
    out.write(reinterpret_cast<const char*>(s.fiber_oct.data()), static_cast<std::streamsize>(s.fiber_oct.size()));
    out.write(reinterpret_cast<const char*>(s.indices.data()), static_cast<std::streamsize>(s.indices.size() * sizeof(uint32_t)));
  }
  out.close();

  const double size_mb = static_cast<double>(std::filesystem::file_size(out_path)) / (1024.0 * 1024.0);
  std::printf("[myology_builder] SUCCESS! Wrote %zu clinical MRI structures (skipped=%zu visceral/excl)\n",
              built.size(), skipped);
  std::printf("[myology_builder] Regions: HeadNeck=%zu, TrunkCore=%zu, UpperLimb=%zu, HipThigh=%zu, LowerLeg=%zu\n",
              region_counts[0], region_counts[1], region_counts[2], region_counts[3], region_counts[4]);
  std::printf("[myology_builder] Triangles: %zu raw -> %zu QEM-decimated | Atlas size: %.2f MiB -> %s\n",
              total_raw_tris, total_dec_tris, size_mb, out_path.c_str());
  return 0;
}
