// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/biofluid_cavity_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kM3ToMl = 1.0e6f;

struct V3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
  V3 operator+(const V3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  V3 operator-(const V3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  V3 operator-() const noexcept { return {-x, -y, -z}; }
  V3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
struct V2 {
  float u = 0.0f, v = 0.0f;
  V2 operator+(const V2& o) const noexcept { return {u + o.u, v + o.v}; }
  V2 operator-(const V2& o) const noexcept { return {u - o.u, v - o.v}; }
  V2 operator*(float s) const noexcept { return {u * s, v * s}; }
};
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len2_3(const V3& a) noexcept { return dot3(a, a); }
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, len2_3(a))); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept { const float l = len3(a); return (l > 1e-8f) ? (a * (1.0f / l)) : fb; }
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return a + (b - a) * t; }
inline bool is_finite3(const V3& a) noexcept { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }
inline float cross2(const V2& a, const V2& b) noexcept { return a.u * b.v - a.v * b.u; }
inline float dot2(const V2& a, const V2& b) noexcept { return a.u * b.u + a.v * b.v; }
inline float smoothstep01(float x) noexcept { const float t = std::clamp(x, 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }
inline bool starts_with(const std::string& s, const char* pfx) noexcept { return s.rfind(pfx, 0) == 0; }
struct GravityFrame { V3 g{0.0f, -1.0f, 0.0f}, up{0.0f, 1.0f, 0.0f}, u_ax{1.0f, 0.0f, 0.0f}, v_ax{0.0f, 0.0f, 1.0f}; };
GravityFrame make_gravity_frame(const std::array<float, 3>& g_in) noexcept {
  GravityFrame f{}; const V3 raw{g_in[0], g_in[1], g_in[2]};
  f.g = is_finite3(raw) ? norm3(raw, {0.0f, -1.0f, 0.0f}) : V3{0.0f, -1.0f, 0.0f}; f.up = -f.g;
  f.v_ax = norm3(cross3(f.up, (std::fabs(f.up.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f}));
  f.u_ax = norm3(cross3(f.v_ax, f.up)); return f;
}
struct Aabb {
  V3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
  void expand(const V3& p) noexcept { mn = {std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z)}; mx = {std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z)}; }
  void expand(const Aabb& b) noexcept { expand(b.mn); expand(b.mx); }
  float dist2_point(const V3& q) const noexcept {
    const float dx = std::max({mn.x - q.x, 0.0f, q.x - mx.x}), dy = std::max({mn.y - q.y, 0.0f, q.y - mx.y}), dz = std::max({mn.z - q.z, 0.0f, q.z - mx.z});
    return dx * dx + dy * dy + dz * dz;
  }
  bool ray_hit(const V3& o, const V3& id, float tmax) const noexcept {
    const float x1 = (mn.x - o.x) * id.x, x2 = (mx.x - o.x) * id.x, y1 = (mn.y - o.y) * id.y, y2 = (mx.y - o.y) * id.y, z1 = (mn.z - o.z) * id.z, z2 = (mx.z - o.z) * id.z;
    return std::min({tmax, std::max(x1, x2), std::max(y1, y2), std::max(z1, z2)}) >= std::max({0.0f, std::min(x1, x2), std::min(y1, y2), std::min(z1, z2)});
  }
};
V3 closest_pt_tri(const V3& p, const V3& a, const V3& b, const V3& c) noexcept {
  const V3 ab = b - a, ac = c - a, ap = p - a; const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) return a;
  const V3 bp = p - b; const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) return b;
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / std::max(1e-12f, d1 - d3));
  const V3 cp = p - c; const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) return c;
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / std::max(1e-12f, d2 - d6));
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) return b + (c - b) * ((d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6)));
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc);
  return a + ab * (vb * inv) + ac * (vc * inv);
}
bool ray_tri_hit(const V3& o, const V3& d, const V3& a, const V3& b, const V3& c, float& out_t) noexcept {
  const V3 e1 = b - a, e2 = c - a, pv = cross3(d, e2); const float det = dot3(e1, pv);
  if (std::fabs(det) < 1e-10f) return false;
  const float inv = 1.0f / det; const V3 tv = o - a; const float u = dot3(tv, pv) * inv;
  if (u < -1e-6f || u > 1.0f + 1e-6f) return false;
  const V3 qv = cross3(tv, e1); const float v = dot3(d, qv) * inv;
  if (v < -1e-6f || u + v > 1.0f + 1e-6f) return false;
  const float t = dot3(e2, qv) * inv;
  if (t <= 1e-7f) return false;
  out_t = t; return true;
}

class MeshBvh {
 public:
  struct Node { Aabb box{}; int32_t left = -1, right = -1; uint32_t start = 0u, count = 0u; };
  struct Tri { V3 a, b, c, ctr; Aabb box; };
  void build(const std::vector<V3>& pts, const std::vector<uint32_t>& idx) {
    tris_.clear(); nodes_.clear(); const size_t nt = idx.size() / 3u;
    if (pts.empty() || nt == 0u) return;
    tris_.reserve(nt);
    for (size_t i = 0; i < nt; ++i) {
      const uint32_t ia = idx[i * 3u], ib = idx[i * 3u + 1u], ic = idx[i * 3u + 2u];
      if (ia >= pts.size() || ib >= pts.size() || ic >= pts.size()) continue;
      Tri t{pts[ia], pts[ib], pts[ic], (pts[ia] + pts[ib] + pts[ic]) * (1.0f / 3.0f), {}};
      t.box.expand(t.a); t.box.expand(t.b); t.box.expand(t.c); tris_.push_back(t);
    }
    if (!tris_.empty()) { nodes_.reserve(tris_.size() * 2u); build_rec(0u, static_cast<uint32_t>(tris_.size())); }
  }
  bool empty() const noexcept { return nodes_.empty(); }
  float closest_point(const V3& q, V3& out_cp, V3* out_nrm = nullptr) const noexcept {
    if (nodes_.empty()) { out_cp = q; if (out_nrm) *out_nrm = {0.0f, 1.0f, 0.0f}; return 0.0f; }
    float bd2 = 1e30f; V3 bp = q, bn{0.0f, 1.0f, 0.0f}; int32_t stk[64]; int sp = 0; stk[sp++] = 0;
    while (sp > 0) {
      const Node& nd = nodes_[static_cast<size_t>(stk[--sp])];
      if (nd.box.dist2_point(q) >= bd2) continue;
      if (nd.count > 0u) {
        for (uint32_t i = 0u; i < nd.count; ++i) {
          const Tri& t = tris_[nd.start + i]; const V3 cp = closest_pt_tri(q, t.a, t.b, t.c);
          const float d2 = len2_3(q - cp);
          if (d2 < bd2) { bd2 = d2; bp = cp; if (out_nrm) bn = norm3(cross3(t.b - t.a, t.c - t.a)); }
        }
      } else {
        const float dl = nodes_[static_cast<size_t>(nd.left)].box.dist2_point(q), dr = nodes_[static_cast<size_t>(nd.right)].box.dist2_point(q);
        if (std::max(dl, dr) < bd2) stk[sp++] = (dl < dr) ? nd.right : nd.left;
        if (std::min(dl, dr) < bd2) stk[sp++] = (dl < dr) ? nd.left : nd.right;
      }
    }
    out_cp = bp; if (out_nrm) *out_nrm = bn; return std::sqrt(std::max(0.0f, bd2));
  }
  void ray_hits(const V3& o, const V3& d, float tmax, std::vector<float>& out_ts) const {
    out_ts.clear(); if (nodes_.empty()) return;
    const V3 inv{(std::fabs(d.x) > 1e-12f) ? (1.0f / d.x) : 1e12f, (std::fabs(d.y) > 1e-12f) ? (1.0f / d.y) : 1e12f, (std::fabs(d.z) > 1e-12f) ? (1.0f / d.z) : 1e12f};
    int32_t stk[64]; int sp = 0; stk[sp++] = 0;
    while (sp > 0) {
      const Node& nd = nodes_[static_cast<size_t>(stk[--sp])];
      if (!nd.box.ray_hit(o, inv, tmax)) continue;
      if (nd.count > 0u) {
        for (uint32_t i = 0u; i < nd.count; ++i) {
          float th = 0.0f; const Tri& tr = tris_[nd.start + i];
          if (ray_tri_hit(o, d, tr.a, tr.b, tr.c, th) && th < tmax) out_ts.push_back(th);
        }
      } else { stk[sp++] = nd.left; stk[sp++] = nd.right; }
    }
    std::sort(out_ts.begin(), out_ts.end());
    size_t w = 0u; for (float t : out_ts) if (w == 0u || std::fabs(t - out_ts[w - 1u]) > 2.0e-6f) out_ts[w++] = t;
    out_ts.resize(w);
  }
  float ray_first_hit(const V3& o, const V3& d, float tmax) const { std::vector<float> h; ray_hits(o, d, tmax, h); return h.empty() ? tmax : h.front(); }
  bool is_inside(const V3& q) const {
    if (nodes_.empty()) return false;
    const Aabb& rb = nodes_[0].box;
    if (q.x < rb.mn.x - 1e-5f || q.x > rb.mx.x + 1e-5f || q.y < rb.mn.y - 1e-5f || q.y > rb.mx.y + 1e-5f || q.z < rb.mn.z - 1e-5f || q.z > rb.mx.z + 1e-5f) return false;
    static const std::array<V3, 3> kDirs = {norm3({0.7131f, 0.5179f, 0.4724f}), norm3({-0.4317f, 0.8023f, -0.4122f}), norm3({0.3291f, -0.4912f, -0.8065f})};
    std::vector<float> h; int odd = 0;
    for (const V3& d : kDirs) { ray_hits(q, d, 1e6f, h); if ((h.size() & 1u) == 1u) ++odd; }
    return odd >= 2;
  }
  float signed_distance(const V3& q, V3& out_cp, V3* out_nrm = nullptr) const { const float d = closest_point(q, out_cp, out_nrm); return is_inside(q) ? -d : d; }
 private:
  int32_t build_rec(uint32_t start, uint32_t count) {
    const int32_t id = static_cast<int32_t>(nodes_.size()); nodes_.push_back(Node{});
    Aabb box{}, cbox{}; for (uint32_t i = 0u; i < count; ++i) { box.expand(tris_[start + i].box); cbox.expand(tris_[start + i].ctr); }
    nodes_[static_cast<size_t>(id)].box = box;
    if (count <= 8u) { nodes_[static_cast<size_t>(id)].start = start; nodes_[static_cast<size_t>(id)].count = count; return id; }
    const V3 ext = cbox.mx - cbox.mn; const int ax = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : ((ext.y >= ext.z) ? 1 : 2);
    const uint32_t mid = count / 2u;
    std::nth_element(tris_.begin() + static_cast<std::ptrdiff_t>(start), tris_.begin() + static_cast<std::ptrdiff_t>(start + mid),
                     tris_.begin() + static_cast<std::ptrdiff_t>(start + count),
                     [ax](const Tri& a, const Tri& b) { return (ax == 0) ? (a.ctr.x < b.ctr.x) : ((ax == 1) ? (a.ctr.y < b.ctr.y) : (a.ctr.z < b.ctr.z)); });
    const int32_t l = build_rec(start, mid), r = build_rec(start + mid, count - mid);
    nodes_[static_cast<size_t>(id)].left = l; nodes_[static_cast<size_t>(id)].right = r; return id;
  }
  std::vector<Tri> tris_; std::vector<Node> nodes_;
};

std::vector<std::vector<uint32_t>> build_vertex_adj(size_t nv, const std::vector<uint32_t>& tris) {
  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
    const uint32_t a = tris[i], b = tris[i + 1u], c = tris[i + 2u];
    if (a < nv && b < nv && c < nv) { adj[a].push_back(b); adj[a].push_back(c); adj[b].push_back(a); adj[b].push_back(c); adj[c].push_back(a); adj[c].push_back(b); }
  }
  return adj;
}
struct VolCentroid { double volume_m3 = 0.0; V3 centroid{}; };
VolCentroid integrate_mesh_volume(const std::vector<V3>& pts, const std::vector<uint32_t>& idx, bool clip_plane, const V3& up, const V3& ref_in, float h_plane) {
  VolCentroid res{}; const size_t nt = idx.size() / 3u;
  if (pts.empty() || nt == 0u) return res;
  V3 ref = ref_in;
  if (!clip_plane) { ref = {}; for (const V3& p : pts) ref = ref + p; ref = ref * (1.0f / static_cast<float>(pts.size())); }
  else { ref = ref_in + up * (h_plane - dot3(ref_in, up)); }
  const size_t nb = std::min<size_t>(32u, std::max<size_t>(1u, (nt + 127u) / 128u)), bsz = (nt + nb - 1u) / nb;
  std::vector<double> bv(nb, 0.0), bx(nb, 0.0), by(nb, 0.0), bz(nb, 0.0);
  auto add_t = [&](const V3& pa, const V3& pb, const V3& pc, double& v6, double& mx, double& my, double& mz) {
    const double ax = pa.x - ref.x, ay = pa.y - ref.y, az = pa.z - ref.z, bx_ = pb.x - ref.x, by_ = pb.y - ref.y, bz_ = pb.z - ref.z, cx = pc.x - ref.x, cy = pc.y - ref.y, cz = pc.z - ref.z;
    const double d = ax * (by_ * cz - bz_ * cy) + ay * (bz_ * cx - bx_ * cz) + az * (bx_ * cy - by_ * cx);
    v6 += d; mx += d * (ax + bx_ + cx); my += d * (ay + by_ + cy); mz += d * (az + bz_ + cz);
  };
  bs::parallel_for(0u, nb, [&](size_t bi) {
    const size_t t0 = bi * bsz, t1 = std::min(nt, t0 + bsz);
    double v6 = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
    for (size_t t = t0; t < t1; ++t) {
      const uint32_t ia = idx[t * 3u], ib = idx[t * 3u + 1u], ic = idx[t * 3u + 2u];
      if (ia >= pts.size() || ib >= pts.size() || ic >= pts.size()) continue;
      if (!clip_plane) { add_t(pts[ia], pts[ib], pts[ic], v6, mx, my, mz); continue; }
      const V3 p[3] = {pts[ia], pts[ib], pts[ic]};
      const float s[3] = {dot3(p[0], up) - h_plane, dot3(p[1], up) - h_plane, dot3(p[2], up) - h_plane};
      const bool in[3] = {s[0] <= 0.0f, s[1] <= 0.0f, s[2] <= 0.0f};
      const int cnt = (in[0] ? 1 : 0) + (in[1] ? 1 : 0) + (in[2] ? 1 : 0);
      if (cnt == 0) continue;
      if (cnt == 3) { add_t(p[0], p[1], p[2], v6, mx, my, mz); continue; }
      V3 poly[4]; int pn = 0;
      for (int e = 0; e < 3; ++e) {
        const int ne = (e + 1) % 3;
        if (in[e]) poly[pn++] = p[e];
        if (in[e] != in[ne]) poly[pn++] = lerp3(p[e], p[ne], std::clamp(s[e] / (s[e] - s[ne]), 0.0f, 1.0f));
      }
      if (pn >= 3) add_t(poly[0], poly[1], poly[2], v6, mx, my, mz);
      if (pn == 4) add_t(poly[0], poly[2], poly[3], v6, mx, my, mz);
    }
    bv[bi] = v6; bx[bi] = mx; by[bi] = my; bz[bi] = mz;
  });
  double tv = 0.0, tx = 0.0, ty = 0.0, tz = 0.0;
  for (size_t bi = 0u; bi < nb; ++bi) { tv += bv[bi]; tx += bx[bi]; ty += by[bi]; tz += bz[bi]; }
  res.volume_m3 = clip_plane ? std::max(0.0, tv / 6.0) : (tv / 6.0);
  if (std::fabs(tv) > 1e-18) { const double inv = 1.0 / (4.0 * tv); res.centroid = {ref.x + float(tx * inv), ref.y + float(ty * inv), ref.z + float(tz * inv)}; }
  else { res.centroid = ref; }
  return res;
}
VolCentroid signed_vol_ctr(const std::vector<V3>& pts, const std::vector<uint32_t>& idx) { return integrate_mesh_volume(pts, idx, false, {}, {}, 0.0f); }
std::vector<V3> compute_vertex_normals(const std::vector<V3>& pts, const std::vector<uint32_t>& idx) {
  const size_t nv = pts.size(); std::vector<V3> nrm(nv);
  for (size_t i = 0; i + 2u < idx.size(); i += 3u) {
    const uint32_t a = idx[i], b = idx[i + 1u], c = idx[i + 2u];
    if (a < nv && b < nv && c < nv) { const V3 cr = cross3(pts[b] - pts[a], pts[c] - pts[a]); nrm[a] = nrm[a] + cr; nrm[b] = nrm[b] + cr; nrm[c] = nrm[c] + cr; }
  }
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) nrm[i] = norm3(nrm[i]); }, 128u);
  return nrm;
}
ProceduralBoneMesh pack_bone_mesh(const std::string& fma, const std::string& name, BoneMaterialKind mat, float hu,
                                  const std::vector<V3>& pts, const std::vector<uint32_t>& tris, uint8_t ao, uint8_t ja, uint8_t jb, float wa) {
  ProceduralBoneMesh m{}; m.fma_id = fma; m.name = name; m.material = mat; m.hounsfield_units = hu;
  const size_t nv = pts.size(); if (nv < 3u || tris.size() < 3u) return m;
  const auto nrm = compute_vertex_normals(pts, tris);
  m.positions.resize(nv * 3u); m.normals.resize(nv * 3u);
  m.vertex_ao.assign(nv, ao); m.vertex_joint_id.assign(nv, ja); m.vertex_joint_id_b.assign(nv, jb);
  m.vertex_joint_w_a.assign(nv, wa); m.vertex_material.assign(nv, static_cast<uint8_t>(mat));
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      m.positions[i * 3u] = pts[i].x; m.positions[i * 3u + 1u] = pts[i].y; m.positions[i * 3u + 2u] = pts[i].z;
      m.normals[i * 3u] = nrm[i].x; m.normals[i * 3u + 1u] = nrm[i].y; m.normals[i * 3u + 2u] = nrm[i].z;
    }
  }, 128u);
  m.indices = tris; return m;
}
void append_mesh_into(ProceduralBoneMesh& dst, const ProceduralBoneMesh& src) {
  if (src.positions.empty() || src.indices.empty()) return;
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.insert(dst.positions.end(), src.positions.begin(), src.positions.end());
  dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
  dst.vertex_ao.insert(dst.vertex_ao.end(), src.vertex_ao.begin(), src.vertex_ao.end());
  dst.vertex_joint_id.insert(dst.vertex_joint_id.end(), src.vertex_joint_id.begin(), src.vertex_joint_id.end());
  dst.vertex_joint_id_b.insert(dst.vertex_joint_id_b.end(), src.vertex_joint_id_b.begin(), src.vertex_joint_id_b.end());
  dst.vertex_joint_w_a.insert(dst.vertex_joint_w_a.end(), src.vertex_joint_w_a.begin(), src.vertex_joint_w_a.end());
  dst.vertex_material.insert(dst.vertex_material.end(), src.vertex_material.begin(), src.vertex_material.end());
  dst.indices.reserve(dst.indices.size() + src.indices.size());
  for (uint32_t id : src.indices) dst.indices.push_back(base + id);
}
void unpack_mesh(const ProceduralBoneMesh& m, std::vector<V3>& pts, std::vector<uint32_t>& tris) {
  const size_t nv = m.positions.size() / 3u; pts.clear(); tris.clear();
  if (nv < 3u || m.indices.size() < 3u) return;
  constexpr float kEps = 1.0e-5f, kEps2 = kEps * kEps, kInv = 1.0f / (2.0f * kEps);
  std::unordered_map<int64_t, std::vector<uint32_t>> grid; grid.reserve(nv);
  std::vector<uint32_t> rm(nv, 0u); pts.reserve(nv);
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    const int64_t cx = int64_t(std::floor(p.x * kInv)), cy = int64_t(std::floor(p.y * kInv)), cz = int64_t(std::floor(p.z * kInv));
    uint32_t fnd = UINT32_MAX;
    for (int64_t dx = -1; dx <= 1 && fnd == UINT32_MAX; ++dx)
      for (int64_t dy = -1; dy <= 1 && fnd == UINT32_MAX; ++dy)
        for (int64_t dz = -1; dz <= 1 && fnd == UINT32_MAX; ++dz) {
          if (auto it = grid.find(((cx + dx) * 73856093LL) ^ ((cy + dy) * 19349663LL) ^ ((cz + dz) * 83492791LL)); it != grid.end())
            for (uint32_t c : it->second) if (len2_3(pts[c] - p) <= kEps2) { fnd = c; break; }
        }
    if (fnd == UINT32_MAX) { fnd = static_cast<uint32_t>(pts.size()); pts.push_back(p); grid[(cx * 73856093LL) ^ (cy * 19349663LL) ^ (cz * 83492791LL)].push_back(fnd); }
    rm[i] = fnd;
  }
  tris.reserve(m.indices.size());
  for (size_t i = 0; i + 2u < m.indices.size(); i += 3u) {
    const uint32_t ia = m.indices[i], ib = m.indices[i + 1u], ic = m.indices[i + 2u];
    if (ia < nv && ib < nv && ic < nv && rm[ia] != rm[ib] && rm[ib] != rm[ic] && rm[ia] != rm[ic]) { tris.push_back(rm[ia]); tris.push_back(rm[ib]); tris.push_back(rm[ic]); }
  }
}
void ensure_outward_winding(const std::vector<V3>& pts, std::vector<uint32_t>& tris) {
  if (signed_vol_ctr(pts, tris).volume_m3 < 0.0) for (size_t i = 0; i + 2u < tris.size(); i += 3u) std::swap(tris[i + 1u], tris[i + 2u]);
}
struct ContainmentStats { float max_poke_mm = 0.0f, min_clearance_mm = 1e6f; size_t non_finite_verts = 0u; };
ContainmentStats audit_containment_parallel(const std::vector<V3>& pts, const MeshBvh& bvh_outer) {
  ContainmentStats st{}; const size_t nv = pts.size();
  if (nv == 0u || bvh_outer.empty()) { st.min_clearance_mm = 0.0f; return st; }
  const size_t nb = std::min<size_t>(32u, std::max<size_t>(1u, (nv + 63u) / 64u)), bsz = (nv + nb - 1u) / nb;
  std::vector<float> bp(nb, 0.0f), bc(nb, 1e6f); std::vector<size_t> bn(nb, 0u);
  bs::parallel_for(0u, nb, [&](size_t bi) {
    const size_t i0 = bi * bsz, i1 = std::min(nv, i0 + bsz); float mp = 0.0f, mc = 1e6f; size_t nn = 0u;
    for (size_t i = i0; i < i1; ++i) {
      if (!is_finite3(pts[i])) { ++nn; continue; }
      V3 cp{}; const float sd = bvh_outer.signed_distance(pts[i], cp);
      mp = std::max(mp, std::max(0.0f, sd) * 1000.0f); mc = std::min(mc, -sd * 1000.0f);
    }
    bp[bi] = mp; bc[bi] = mc; bn[bi] = nn;
  });
  for (size_t bi = 0u; bi < nb; ++bi) { st.max_poke_mm = std::max(st.max_poke_mm, bp[bi]); st.min_clearance_mm = std::min(st.min_clearance_mm, bc[bi]); st.non_finite_verts += bn[bi]; }
  if (st.min_clearance_mm > 1e5f) st.min_clearance_mm = 0.0f;
  return st;
}
void project_inside_shell(std::vector<V3>& pts, const MeshBvh& bvh_outer, const V3& anchor, float margin_m) {
  bs::parallel_for(0u, pts.size(), [&](size_t i) {
    V3 cp{}, tn{}; const float d = bvh_outer.closest_point(pts[i], cp, &tn); const bool ins = bvh_outer.is_inside(pts[i]);
    if ((ins ? -d : d) > -margin_m) {
      const float step = std::max(margin_m * 1.25f, 0.0004f);
      const std::array<V3, 4> cands = {cp - tn * step, cp - tn * (step * 0.55f), cp + norm3(cp - pts[i], -tn) * step, lerp3(cp, anchor, 0.08f)};
      for (const V3& c : cands) if (bvh_outer.is_inside(c)) { pts[i] = c; return; }
      if (!ins) pts[i] = cp - tn * (step * 0.35f);
    }
  }, 64u);
}

bool build_inner_lumen(
    const std::vector<V3>& o_pts, const std::vector<uint32_t>& o_tris,
    const MeshBvh& bvh_outer, float wall_m, std::vector<V3>& l_pts, std::vector<uint32_t>& l_tris) {
  const size_t nv = o_pts.size();
  const VolCentroid vc = signed_vol_ctr(o_pts, o_tris);
  if (nv < 4u || o_tris.size() < 12u || vc.volume_m3 <= 1e-12) return false;
  const float r_eq = std::cbrt(static_cast<float>(3.0 * vc.volume_m3 / (4.0 * static_cast<double>(kPi))));
  const float t_req = std::clamp(wall_m, 0.00025f, std::max(0.00030f, 0.30f * r_eq));
  const auto nrm = compute_vertex_normals(o_pts, o_tris);
  std::vector<float> max_d(nv, t_req), eff_d(nv, t_req), tmp_d(nv);
  bs::parallel_for(0u, nv, [&](size_t i) {
    const float diam = bvh_outer.ray_first_hit(o_pts[i] - nrm[i] * 1.5e-4f, -nrm[i], std::max(0.05f, r_eq * 6.0f));
    max_d[i] = eff_d[i] = std::min(t_req, (diam < r_eq * 5.5f) ? std::max(0.0002f, 0.34f * diam) : t_req);
  }, 64u);
  const auto adj = build_vertex_adj(nv, o_tris);
  for (int sm = 0; sm < 2; ++sm) {
    bs::parallel_for(0u, nv, [&](size_t i) {
      float acc = eff_d[i] * 2.0f, w = 2.0f;
      for (uint32_t nb : adj[i]) { acc += eff_d[nb]; w += 1.0f; }
      tmp_d[i] = std::min(max_d[i], acc / w);
    }, 64u);
    eff_d.swap(tmp_d);
  }
  l_pts.resize(nv); l_tris = o_tris;
  bs::parallel_for(0u, nv, [&](size_t i) {
    float d = eff_d[i]; V3 cand = o_pts[i] - nrm[i] * d;
    for (int k = 0; k < 5 && !bvh_outer.is_inside(cand); ++k) { d *= 0.5f; cand = o_pts[i] - nrm[i] * d; }
    l_pts[i] = bvh_outer.is_inside(cand) ? cand : lerp3(o_pts[i], vc.centroid, 0.04f);
  }, 64u);
  return signed_vol_ctr(l_pts, l_tris).volume_m3 > 1e-12;
}

float poly_area_2d(const std::vector<V2>& p) noexcept {
  double a = 0.0;
  for (size_t i = 0; i < p.size(); ++i) { const V2 &p0 = p[i], &p1 = p[(i + 1u) % p.size()]; a += double(p0.u) * p1.v - double(p1.u) * p0.v; }
  return static_cast<float>(0.5 * a);
}
bool pt_in_poly_2d(const V2& q, const std::vector<V2>& p) noexcept {
  bool ins = false;
  for (size_t i = 0, j = p.size() - 1u; i < p.size(); j = i++) {
    if (((p[i].v > q.v) != (p[j].v > q.v)) && (q.u < (p[j].u - p[i].u) * (q.v - p[i].v) / ((p[j].v - p[i].v) + 1e-20f) + p[i].u)) ins = !ins;
  }
  return ins;
}
float min_dist_poly_2d(const V2& q, const std::vector<V2>& p) noexcept {
  float best = 1e30f;
  for (size_t i = 0; i < p.size(); ++i) {
    const V2 a = p[i], ab = p[(i + 1u) % p.size()] - a;
    const float l2 = dot2(ab, ab), t = (l2 > 1e-16f) ? std::clamp(dot2(q - a, ab) / l2, 0.0f, 1.0f) : 0.0f;
    best = std::min(best, dot2(q - (a + ab * t), q - (a + ab * t)));
  }
  return std::sqrt(std::max(0.0f, best));
}
bool is_star_shaped(const V2& c, const std::vector<V2>& p) noexcept {
  for (size_t i = 0; i < p.size(); ++i) if (cross2(p[i] - c, p[(i + 1u) % p.size()] - c) <= 1e-10f) return false;
  return true;
}
void ear_clip_2d(const std::vector<V2>& p, const std::vector<uint32_t>& ids, std::vector<std::array<uint32_t, 3>>& out) {
  std::vector<size_t> rem(p.size()); std::iota(rem.begin(), rem.end(), 0u);
  for (int guard = static_cast<int>(p.size() * p.size()) + 16; rem.size() > 3u && --guard > 0;) {
    bool ok = false; const size_t m = rem.size();
    for (size_t k = 0; k < m; ++k) {
      const size_t i0 = rem[(k + m - 1u) % m], i1 = rem[k], i2 = rem[(k + 1u) % m];
      if (cross2(p[i1] - p[i0], p[i2] - p[i0]) <= 1e-11f) continue;
      bool hi = false;
      for (size_t j = 0; j < m && !hi; ++j) {
        const size_t ij = rem[j];
        if (ij != i0 && ij != i1 && ij != i2 && cross2(p[i1] - p[i0], p[ij] - p[i0]) >= -1e-10f &&
            cross2(p[i2] - p[i1], p[ij] - p[i1]) >= -1e-10f && cross2(p[i0] - p[i2], p[ij] - p[i2]) >= -1e-10f) hi = true;
      }
      if (!hi) { out.push_back({ids[i0], ids[i1], ids[i2]}); rem.erase(rem.begin() + static_cast<std::ptrdiff_t>(k)); ok = true; break; }
    }
    if (!ok) { out.push_back({ids[rem[0]], ids[rem[1]], ids[rem[2]]}); rem.erase(rem.begin() + 1); }
  }
  if (rem.size() == 3u) out.push_back({ids[rem[0]], ids[rem[1]], ids[rem[2]]});
}

struct SlicedMeshBuild { std::vector<V3> pts; std::vector<uint32_t> tris; float realized_meniscus_mm = 0.0f; VolCentroid vc{}; };

SlicedMeshBuild build_clipped_fluid_with_meniscus(
    const std::vector<V3>& l_pts, const std::vector<uint32_t>& l_tris,
    const MeshBvh& bvh_lumen, const MeshBvh& bvh_outer, const GravityFrame& gf,
    float h_plane, float h_min, float h_max, float men_m, float lam_m,
    float rip_m, float rip_ph, int cap_rings, bool clip_above) {
  SlicedMeshBuild out{};
  const V3 up = clip_above ? -gf.up : gf.up, u_ax = clip_above ? gf.v_ax : gf.u_ax, v_ax = clip_above ? gf.u_ax : gf.v_ax;
  const float h_lo = clip_above ? -h_max : h_min, h_hi = clip_above ? -h_min : h_max, hp = clip_above ? -h_plane : h_plane;
  const float h_men = clip_above ? 0.0f : std::min(std::max(0.0f, men_m), std::max(0.0f, 0.42f * (h_hi - hp)));
  const float h_cut = std::clamp(hp + h_men, h_lo + 1.5e-4f, h_hi - 1.5e-4f);
  out.realized_meniscus_mm = std::max(0.0f, (h_cut - hp) * 1000.0f);

  const size_t nv = l_pts.size();
  std::vector<float> sd(nv);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) { const float d = dot3(l_pts[i], up) - h_cut; sd[i] = (std::fabs(d) < 1e-7f) ? -1e-7f : d; }
  }, 128u);

  out.pts.reserve(nv + 512u); out.tris.reserve(l_tris.size() + 1024u);
  std::vector<uint32_t> o2n(nv, UINT32_MAX);
  std::unordered_map<uint64_t, uint32_t> edge_v;
  auto map_v = [&](uint32_t oi) {
    if (o2n[oi] == UINT32_MAX) { o2n[oi] = static_cast<uint32_t>(out.pts.size()); out.pts.push_back(l_pts[oi]); }
    return o2n[oi];
  };
  auto split_e = [&](uint32_t ia, uint32_t ib) {
    if (ia > ib) std::swap(ia, ib);
    const uint64_t ek = (static_cast<uint64_t>(ia) << 32u) | ib;
    if (auto it = edge_v.find(ek); it != edge_v.end()) return it->second;
    V3 np = lerp3(l_pts[ia], l_pts[ib], std::clamp(sd[ia] / (sd[ia] - sd[ib]), 0.0f, 1.0f));
    np = np + up * (h_cut - dot3(np, up));
    const uint32_t nid = static_cast<uint32_t>(out.pts.size());
    out.pts.push_back(np); edge_v.emplace(ek, nid); return nid;
  };

  std::vector<std::pair<uint32_t, uint32_t>> cap_edges;
  for (size_t ti = 0; ti + 2u < l_tris.size(); ti += 3u) {
    const uint32_t tv[3] = {l_tris[ti], l_tris[ti + 1u], l_tris[ti + 2u]};
    const bool in[3] = {sd[tv[0]] <= 0.0f, sd[tv[1]] <= 0.0f, sd[tv[2]] <= 0.0f};
    const int cnt = (in[0] ? 1 : 0) + (in[1] ? 1 : 0) + (in[2] ? 1 : 0);
    if (cnt == 0) continue;
    if (cnt == 3) { out.tris.push_back(map_v(tv[0])); out.tris.push_back(map_v(tv[1])); out.tris.push_back(map_v(tv[2])); continue; }
    uint32_t poly[4]; int pn = 0; uint32_t ce = UINT32_MAX, cx = UINT32_MAX;
    for (int e = 0; e < 3; ++e) {
      const int ne = (e + 1) % 3;
      if (in[e]) poly[pn++] = map_v(tv[e]);
      if (in[e] != in[ne]) { const uint32_t nid = split_e(tv[e], tv[ne]); poly[pn++] = nid; (in[e] ? cx : ce) = nid; }
    }
    if (pn >= 3 && poly[0] != poly[1] && poly[1] != poly[2] && poly[0] != poly[2]) { out.tris.push_back(poly[0]); out.tris.push_back(poly[1]); out.tris.push_back(poly[2]); }
    if (pn == 4 && poly[0] != poly[2] && poly[2] != poly[3] && poly[0] != poly[3]) { out.tris.push_back(poly[0]); out.tris.push_back(poly[2]); out.tris.push_back(poly[3]); }
    if (ce != UINT32_MAX && cx != UINT32_MAX && ce != cx) cap_edges.push_back({ce, cx});
  }

  std::unordered_map<uint32_t, std::vector<uint32_t>> adj_e;
  for (const auto& [a, b] : cap_edges) adj_e[a].push_back(b);
  std::unordered_map<uint32_t, size_t> used;
  const V3 porig = up * h_cut;
  struct Loop2D { std::vector<uint32_t> ids; std::vector<V2> p2; };
  std::vector<Loop2D> outer_l, hole_l;
  for (const auto& [ea, eb] : cap_edges) {
    (void)eb;
    if (used[ea] >= adj_e[ea].size()) continue;
    Loop2D l2{}; uint32_t cur = ea;
    for (size_t g = cap_edges.size() + 4u; g-- > 0u;) {
      auto it = adj_e.find(cur);
      if (it == adj_e.end() || used[cur] >= it->second.size()) break;
      l2.ids.push_back(cur);
      const V3 d = out.pts[cur] - porig; l2.p2.push_back({dot3(d, u_ax), dot3(d, v_ax)});
      cur = it->second[used[cur]++];
      if (cur == ea) break;
    }
    if (l2.ids.size() < 3u) continue;
    const float ar = poly_area_2d(l2.p2);
    if (ar > 1e-10f) outer_l.push_back(std::move(l2)); else if (ar < -1e-10f) hole_l.push_back(std::move(l2));
  }
  for (const auto& hl : hole_l) {
    for (auto& ol : outer_l) {
      if (!pt_in_poly_2d(hl.p2[0], ol.p2)) continue;
      size_t hi = 0u, oi = 0u; float bd = 1e30f;
      for (size_t i = 1u; i < hl.p2.size(); ++i) if (hl.p2[i].u > hl.p2[hi].u) hi = i;
      for (size_t i = 0u; i < ol.p2.size(); ++i) { const float d2 = dot2(ol.p2[i] - hl.p2[hi], ol.p2[i] - hl.p2[hi]); if (d2 < bd) { bd = d2; oi = i; } }
      std::vector<uint32_t> mi; std::vector<V2> mp;
      for (size_t i = 0u; i <= oi; ++i) { mi.push_back(ol.ids[i]); mp.push_back(ol.p2[i]); }
      for (size_t k = 0u; k <= hl.ids.size(); ++k) { const size_t h = (hi + k) % hl.ids.size(); mi.push_back(hl.ids[h]); mp.push_back(hl.p2[h]); }
      for (size_t i = oi; i < ol.ids.size(); ++i) { mi.push_back(ol.ids[i]); mp.push_back(ol.p2[i]); }
      ol.ids = std::move(mi); ol.p2 = std::move(mp); break;
    }
  }

  struct CapWork { uint32_t vid; V2 uv, ctr; size_t li; };
  std::vector<CapWork> cwork;
  const int nr = std::clamp(cap_rings, 3, 10);
  for (size_t li = 0u; li < outer_l.size(); ++li) {
    const auto& ol = outer_l[li]; const size_t m = ol.ids.size();
    if (m < 3u) continue;
    V2 ctr{}, bmn{1e30f, 1e30f}, bmx{-1e30f, -1e30f};
    for (const V2& p : ol.p2) { ctr = ctr + p; bmn.u = std::min(bmn.u, p.u); bmn.v = std::min(bmn.v, p.v); bmx.u = std::max(bmx.u, p.u); bmx.v = std::max(bmx.v, p.v); }
    ctr = ctr * (1.0f / static_cast<float>(m));
    bool star = is_star_shaped(ctr, ol.p2);
    if (!star) {
      float bclr = 0.0f;
      for (int gx = 1; gx <= 7; ++gx) for (int gy = 1; gy <= 7; ++gy) {
        const V2 q{bmn.u + (bmx.u - bmn.u) * (gx / 8.0f), bmn.v + (bmx.v - bmn.v) * (gy / 8.0f)};
        if (pt_in_poly_2d(q, ol.p2) && is_star_shaped(q, ol.p2)) {
          const float dc = min_dist_poly_2d(q, ol.p2); if (dc > bclr) { bclr = dc; ctr = q; star = true; }
        }
      }
    }
    if (star) {
      std::vector<std::vector<uint32_t>> rings(static_cast<size_t>(nr)); rings[0] = ol.ids;
      for (int r = 1; r < nr; ++r) {
        const float tr = std::pow(static_cast<float>(r) / static_cast<float>(nr), 1.65f);
        rings[static_cast<size_t>(r)].resize(m);
        for (size_t i = 0u; i < m; ++i) {
          const V2 uv = ol.p2[i] * (1.0f - tr) + ctr * tr;
          const uint32_t nid = static_cast<uint32_t>(out.pts.size());
          out.pts.push_back(porig + u_ax * uv.u + v_ax * uv.v);
          rings[static_cast<size_t>(r)][i] = nid; cwork.push_back({nid, uv, ctr, li});
        }
      }
      const uint32_t cid = static_cast<uint32_t>(out.pts.size());
      out.pts.push_back(porig + u_ax * ctr.u + v_ax * ctr.v); cwork.push_back({cid, ctr, ctr, li});
      for (int r = 0; r + 1 < nr; ++r) {
        const auto &rA = rings[static_cast<size_t>(r)], &rB = rings[static_cast<size_t>(r + 1)];
        for (size_t i = 0u; i < m; ++i) {
          const size_t in = (i + 1u) % m;
          out.tris.push_back(rA[i]); out.tris.push_back(rA[in]); out.tris.push_back(rB[in]);
          out.tris.push_back(rA[i]); out.tris.push_back(rB[in]); out.tris.push_back(rB[i]);
        }
      }
      for (size_t i = 0u; i < m; ++i) { out.tris.push_back(rings[static_cast<size_t>(nr - 1)][i]); out.tris.push_back(rings[static_cast<size_t>(nr - 1)][(i + 1u) % m]); out.tris.push_back(cid); }
    } else {
      std::vector<std::array<uint32_t, 3>> ctris; ear_clip_2d(ol.p2, ol.ids, ctris);
      const float su = (bmx.u - bmn.u) / 10.0f, sv = (bmx.v - bmn.v) / 10.0f, mclr = 0.28f * std::min(su, sv);
      for (int gx = 1; gx < 10; ++gx) for (int gy = 1; gy < 10; ++gy) {
        const V2 q{bmn.u + su * gx, bmn.v + sv * gy};
        if (!pt_in_poly_2d(q, ol.p2) || min_dist_poly_2d(q, ol.p2) < mclr) continue;
        for (size_t ti = 0u; ti < ctris.size(); ++ti) {
          const auto t = ctris[ti];
          const V3 d0 = out.pts[t[0]] - porig, d1 = out.pts[t[1]] - porig, d2 = out.pts[t[2]] - porig;
          const V2 a{dot3(d0, u_ax), dot3(d0, v_ax)}, b{dot3(d1, u_ax), dot3(d1, v_ax)}, c{dot3(d2, u_ax), dot3(d2, v_ax)};
          if (cross2(b - a, q - a) > 1e-10f && cross2(c - b, q - b) > 1e-10f && cross2(a - c, q - c) > 1e-10f) {
            const uint32_t nid = static_cast<uint32_t>(out.pts.size());
            out.pts.push_back(porig + u_ax * q.u + v_ax * q.v); cwork.push_back({nid, q, ctr, li});
            ctris[ti] = {t[0], t[1], nid}; ctris.push_back({t[1], t[2], nid}); ctris.push_back({t[2], t[0], nid}); break;
          }
        }
      }
      for (const auto& t : ctris) { out.tris.push_back(t[0]); out.tris.push_back(t[1]); out.tris.push_back(t[2]); }
    }
  }

  const float inv_lam = 1.0f / std::max(0.0006f, lam_m), h_drop = h_cut - hp;
  bs::parallel_for(0u, cwork.size(), [&](size_t wi) {
    const auto& w = cwork[wi];
    const float dw = min_dist_poly_2d(w.uv, outer_l[w.li].p2), rc = std::sqrt(dot2(w.uv - w.ctr, w.uv - w.ctr));
    const float rip = clip_above ? 0.0f : (rip_m * smoothstep01(dw * inv_lam * 0.55f) *
        (0.65f * std::sin(rc * 240.0f + rip_ph) + 0.35f * std::cos(w.uv.u * 185.0f - w.uv.v * 165.0f + 1.3f * rip_ph)));
    float h_des = hp + h_drop * std::exp(-dw * inv_lam) + rip;
    std::vector<float> hits;
    bvh_lumen.ray_hits(u_ax * w.uv.u + v_ax * w.uv.v + up * (h_lo - 0.05f), up, (h_hi - h_lo) + 0.15f, hits);
    if (hits.size() >= 2u) {
      float zf = h_lo, zc = h_hi, berr = 1e30f;
      for (size_t k = 0u; k + 1u < hits.size(); k += 2u) {
        const float za = (h_lo - 0.05f) + hits[k], zb = (h_lo - 0.05f) + hits[k + 1u];
        const float err = (h_cut >= za && h_cut <= zb) ? 0.0f : std::min(std::fabs(h_cut - za), std::fabs(h_cut - zb));
        if (err < berr) { berr = err; zf = za; zc = zb; }
      }
      if (zc > zf + 0.0005f) h_des = std::clamp(h_des, zf + 0.00022f, zc - 0.00022f);
    }
    V3 cand = u_ax * w.uv.u + v_ax * w.uv.v + up * h_des;
    if (!bvh_outer.is_inside(cand)) {
      const V3 sp = porig + u_ax * w.uv.u + v_ax * w.uv.v;
      for (int s = 1; s <= 4; ++s) { const V3 tp = lerp3(cand, sp, 0.25f * static_cast<float>(s)); if (bvh_outer.is_inside(tp)) { cand = tp; break; } }
    }
    out.pts[w.vid] = cand;
  }, 32u);

  out.vc = signed_vol_ctr(out.pts, out.tris);
  return out;
}

bool extract_submesh_by_materials(const ProceduralBoneMesh& src, const std::vector<BoneMaterialKind>& allowed, ProceduralBoneMesh& out) {
  out = ProceduralBoneMesh{}; out.fma_id = src.fma_id; out.name = src.name; out.hounsfield_units = src.hounsfield_units;
  out.material = allowed.empty() ? src.material : allowed[0];
  const size_t nv = src.positions.size() / 3u;
  if (nv < 4u || src.indices.size() < 12u) return false;
  if (src.vertex_material.size() != nv || allowed.empty()) { out = src; return true; }
  auto ok = [&](uint8_t mv) { for (BoneMaterialKind k : allowed) if (mv == static_cast<uint8_t>(k)) return true; return false; };
  std::vector<uint32_t> rm(nv, UINT32_MAX);
  for (size_t i = 0; i + 2u < src.indices.size(); i += 3u) {
    const uint32_t vs[3] = {src.indices[i], src.indices[i + 1u], src.indices[i + 2u]};
    if (vs[0] >= nv || vs[1] >= nv || vs[2] >= nv) continue;
    if (!ok(src.vertex_material[vs[0]]) || !ok(src.vertex_material[vs[1]]) || !ok(src.vertex_material[vs[2]])) continue;
    for (uint32_t v : vs) {
      if (rm[v] == UINT32_MAX) {
        rm[v] = static_cast<uint32_t>(out.positions.size() / 3u);
        out.positions.insert(out.positions.end(), &src.positions[v * 3u], &src.positions[v * 3u + 3u]);
        out.vertex_material.push_back(src.vertex_material[v]);
      }
      out.indices.push_back(rm[v]);
    }
  }
  return out.indices.size() >= 12u;
}

std::vector<ProceduralBoneMesh> split_connected_components(const ProceduralBoneMesh& src) {
  std::vector<ProceduralBoneMesh> comps;
  const size_t nv = src.positions.size() / 3u;
  if (nv < 4u || src.indices.size() < 12u) return comps;
  const auto adj = build_vertex_adj(nv, src.indices);
  std::vector<int32_t> cid(nv, -1); int32_t nc = 0; std::queue<uint32_t> q;
  for (size_t i = 0; i < nv; ++i) {
    if (cid[i] >= 0 || adj[i].empty()) continue;
    cid[i] = nc; q.push(static_cast<uint32_t>(i));
    while (!q.empty()) { const uint32_t u = q.front(); q.pop(); for (uint32_t v : adj[u]) if (cid[v] < 0) { cid[v] = nc; q.push(v); } }
    ++nc;
  }
  if (nc <= 1) { comps.push_back(src); return comps; }
  comps.resize(static_cast<size_t>(nc)); std::vector<uint32_t> rm(nv, UINT32_MAX);
  for (size_t i = 0; i + 2u < src.indices.size(); i += 3u) {
    const uint32_t vs[3] = {src.indices[i], src.indices[i + 1u], src.indices[i + 2u]};
    if (vs[0] >= nv || vs[1] >= nv || vs[2] >= nv || cid[vs[0]] < 0) continue;
    auto& cm = comps[static_cast<size_t>(cid[vs[0]])];
    for (uint32_t v : vs) {
      if (rm[v] == UINT32_MAX) { rm[v] = static_cast<uint32_t>(cm.positions.size() / 3u); cm.positions.insert(cm.positions.end(), &src.positions[v * 3u], &src.positions[v * 3u + 3u]); }
      cm.indices.push_back(rm[v]);
    }
  }
  std::erase_if(comps, [](const ProceduralBoneMesh& m) { return m.indices.size() < 12u; });
  return comps;
}

void append_deformed_ellipsoid(
    std::vector<V3>& pts, std::vector<uint32_t>& tris, const V3& ctr,
    const V3& ax_t, const V3& ax_u, const V3& ax_v, float rt, float ru, float rv,
    float bump, float flat_top, const V3& up_dir, int n_lat, int n_lon, uint32_t seed) {
  const uint32_t base = static_cast<uint32_t>(pts.size());
  const float fs = static_cast<float>(seed) * 1.731f;
  for (int i = 0; i <= n_lat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(n_lat), st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < n_lon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(n_lon);
      const float bmp = 1.0f + bump * (0.6f * std::sin(3.0f * ph + 2.0f * th + fs) + 0.4f * std::cos(5.0f * th - 2.0f * ph + 0.7f * fs));
      V3 off = ax_t * (ct * rt * bmp) + ax_u * (st * std::cos(ph) * ru * bmp) + ax_v * (st * std::sin(ph) * rv * bmp);
      if (flat_top > 0.01f) {
        const float hu = dot3(off, up_dir), ht = 0.25f * std::min(ru, rv) * (1.0f - 0.75f * flat_top);
        if (hu > ht) off = off - up_dir * ((hu - ht) * flat_top);
      }
      pts.push_back(ctr + off);
    }
  }
  for (int i = 0; i < n_lat; ++i)
    for (int j = 0; j < n_lon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
      const uint32_t a = base + static_cast<uint32_t>(i * n_lon + j), b = base + static_cast<uint32_t>(i * n_lon) + jn;
      const uint32_t c = base + static_cast<uint32_t>((i + 1) * n_lon + j), d = base + static_cast<uint32_t>((i + 1) * n_lon) + jn;
      if (i + 1 < n_lat) { tris.push_back(a); tris.push_back(c); tris.push_back(d); }
      if (i > 0) { tris.push_back(a); tris.push_back(d); tris.push_back(b); }
    }
}

struct TubularCenterline { std::vector<V3> pts; std::vector<float> rad; };

TubularCenterline extract_centerline(const std::vector<V3>& o_pts, const std::vector<uint32_t>& o_tris, const MeshBvh& bvh, float wall_m, size_t n_st) {
  TubularCenterline cl{};
  const size_t nv = o_pts.size();
  if (nv < 8u || o_tris.size() < 12u || n_st < 4u) return cl;
  const auto adj = build_vertex_adj(nv, o_tris);
  auto dijk = [&](uint32_t s, std::vector<float>& dist) {
    dist.assign(nv, 1e30f); dist[s] = 0.0f;
    using P = std::pair<float, uint32_t>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq; pq.push({0.0f, s});
    uint32_t fv = s; float fd = 0.0f;
    while (!pq.empty()) {
      const auto [du, u] = pq.top(); pq.pop();
      if (du > dist[u] + 1e-6f) continue;
      if (du > fd) { fd = du; fv = u; }
      for (uint32_t v : adj[u]) { const float nd = du + len3(o_pts[v] - o_pts[u]); if (nd < dist[v]) { dist[v] = nd; pq.push({nd, v}); } }
    }
    return fv;
  };
  std::vector<float> d1, d2;
  const uint32_t e0 = dijk(0u, d1), e1 = dijk(e0, d2);
  const float gmax = std::max(1e-4f, d2[e1]);
  std::vector<V3> bsum(n_st); std::vector<std::vector<uint32_t>> bv(n_st);
  for (size_t i = 0; i < nv; ++i) {
    if (d2[i] > 1e20f) continue;
    const size_t bi = std::min(n_st - 1u, static_cast<size_t>(std::floor((d2[i] / gmax) * static_cast<float>(n_st))));
    bsum[bi] = bsum[bi] + o_pts[i]; bv[bi].push_back(static_cast<uint32_t>(i));
  }
  for (size_t bi = 0u; bi < n_st; ++bi) {
    if (bv[bi].empty()) continue;
    const V3 c = bsum[bi] * (1.0f / static_cast<float>(bv[bi].size()));
    float rsum = 0.0f, rmin = 1e30f;
    for (uint32_t vi : bv[bi]) { const float r = len3(o_pts[vi] - c); rsum += r; rmin = std::min(rmin, r); }
    cl.pts.push_back(c); cl.rad.push_back(std::max(0.0018f, std::min(rsum / static_cast<float>(bv[bi].size()), rmin * 1.15f) - wall_m));
  }
  if (cl.pts.size() < 3u) return cl;
  for (int sm = 0; sm < 2; ++sm) {
    auto nxt = cl.pts;
    for (size_t i = 1u; i + 1u < cl.pts.size(); ++i) nxt[i] = cl.pts[i - 1u] * 0.25f + cl.pts[i] * 0.50f + cl.pts[i + 1u] * 0.25f;
    cl.pts.swap(nxt);
  }
  bs::parallel_for(0u, cl.pts.size(), [&](size_t i) {
    V3 cp{}; const float sd = bvh.signed_distance(cl.pts[i], cp);
    cl.rad[i] = std::min(cl.rad[i], (sd < 0.0f) ? std::max(0.0015f, -sd - wall_m * 0.45f) : 0.0020f);
  }, 16u);
  return cl;
}

float compute_surface_levelness_01(const std::vector<V3>& pts, const std::vector<uint32_t>& tris, const V3& up, float min_h = -1e30f) noexcept {
  double a_up = 0.0, a_lvl = 0.0;
  const bool filt = (min_h > -1e20f);
  const float u_th = filt ? 0.20f : 0.40f, l_th = filt ? 0.90f : 0.94f;
  for (size_t i = 0; i + 2u < tris.size(); i += 3u) {
    const V3 a = pts[tris[i]], b = pts[tris[i + 1u]], c = pts[tris[i + 2u]];
    if (filt && dot3((a + b + c) * (1.0f / 3.0f), up) < min_h) continue;
    const V3 cr = cross3(b - a, c - a); const float l = len3(cr);
    if (l < 1e-12f) continue;
    const float du = dot3(cr * (1.0f / l), up);
    if (du > u_th) { a_up += l; if (du > l_th) a_lvl += l; }
  }
  return (a_up > 1e-12) ? static_cast<float>(a_lvl / a_up) : 0.0f;
}

CavitySliceRequest make_slice_req(
    float fill, float wall_m, const GravityFrame& gf, float men_mm, float lam_mm,
    float rip_mm, float rip_ph, int rings, BoneMaterialKind mat, float hu,
    const char* name, const char* fma, RigJointId ja, RigJointId jb, float wa, bool audit, bool air = false) {
  CavitySliceRequest r{};
  r.fill_fraction_01 = std::clamp(fill, 0.0f, 0.96f); r.wall_thickness_m = wall_m;
  r.gravity_dir = {gf.g.x, gf.g.y, gf.g.z}; r.meniscus_height_mm = men_mm; r.capillary_length_mm = lam_mm;
  r.ripple_amplitude_mm = rip_mm; r.ripple_phase_rad = rip_ph; r.cap_radial_rings = rings;
  r.emit_complementary_air_dome = air; r.audit_containment = audit; r.fluid_material = mat;
  r.fluid_hounsfield_units = hu; r.output_name = name; r.output_fma_id = fma;
  r.joint_id_a = static_cast<uint8_t>(ja); r.joint_id_b = static_cast<uint8_t>(jb); r.joint_weight_a = wa;
  return r;
}

struct GiBuildOut { ProceduralBoneMesh mesh{}; GiLuminalMetrics metrics{}; float inner_lumen_ml = 0.0f; size_t non_finite = 0u; };

GiBuildOut build_colonic_bristol_content(
    const ProceduralBoneMesh& colon_mesh, const GravityFrame& gf, float bristol,
    float fill_01, float peri_ph, float wall_m, float rip_ph, bool audit) {
  GiBuildOut out{};
  const float b = std::clamp(bristol, 1.0f, 7.0f), fill = std::clamp(fill_01, 0.05f, 0.92f);
  out.metrics = evaluate_bristol_stool_metrics(b, fill);

  if (b >= 6.2f) {
    const float su = std::clamp((b - 6.2f) / 0.8f, 0.0f, 1.0f);
    const auto req = make_slice_req(
        std::clamp(fill * (0.72f + 0.22f * su), 0.15f, 0.88f), wall_m, gf, 0.95f + 0.25f * su, 2.65f, 0.22f, rip_ph, 5,
        BoneMaterialKind::BiliaryDuct, 12.0f, "BioFluid_IntestinalContent", "FMA:BioFluid_GI",
        RigJointId::Lumbar, RigJointId::PelvisRoot, 0.5f, audit);
    const CavitySliceResult sr = slice_cavity_fluid_mesh(colon_mesh, req);
    if (sr.valid) {
      out.mesh = sr.fluid_mesh; out.inner_lumen_ml = sr.inner_lumen_volume_ml;
      out.metrics.colonic_content_volume_ml = sr.actual_fluid_volume_ml; out.metrics.colonic_centroid_m = sr.fluid_centroid_m;
      out.metrics.max_poke_mm = sr.max_poke_mm; out.metrics.discrete_bolus_count = 1u; out.non_finite = sr.non_finite_verts;
      std::vector<V3> pts; std::vector<uint32_t> tris; unpack_mesh(sr.fluid_mesh, pts, tris);
      out.metrics.surface_levelness_01 = compute_surface_levelness_01(pts, tris, gf.up, sr.free_surface_plane_h_m - 0.0020f);
    }
    return out;
  }

  std::vector<V3> o_pts, pts; std::vector<uint32_t> o_tris, tris;
  unpack_mesh(colon_mesh, o_pts, o_tris);
  if (o_pts.size() < 8u || o_tris.size() < 12u) return out;
  ensure_outward_winding(o_pts, o_tris);
  MeshBvh bvh; bvh.build(o_pts, o_tris);
  const VolCentroid vc_out = signed_vol_ctr(o_pts, o_tris);
  out.inner_lumen_ml = static_cast<float>(vc_out.volume_m3 * 0.72 * static_cast<double>(kM3ToMl));
  const TubularCenterline cl = extract_centerline(o_pts, o_tris, bvh, wall_m, 48u);
  if (cl.pts.size() < 4u) return out;

  const float rad_s = std::sqrt(std::clamp(fill, 0.12f, 0.88f));
  const size_t ns = cl.pts.size();
  if (b > 2.3f && b <= 4.7f) {
    out.metrics.discrete_bolus_count = 1u;
    const float crack = std::clamp((3.8f - b) / 1.5f, 0.0f, 1.0f) * 0.15f;
    out.metrics.axial_continuity_01 = 0.78f + 0.18f * (1.0f - std::clamp(std::fabs(b - 4.0f) / 1.7f, 0.0f, 1.0f));
    const size_t s0 = 2u, s1 = (ns > 4u) ? (ns - 2u) : ns, nr = s1 - s0;
    constexpr int kS = 18; V3 prev_u = gf.u_ax;
    const uint32_t base = static_cast<uint32_t>(pts.size());
    for (size_t ri = 0u; ri < nr; ++ri) {
      const size_t ic = s0 + ri; const float ut = static_cast<float>(ri) / static_cast<float>(std::max<size_t>(1u, nr - 1u));
      const V3 tang = (ic + 1u < ns) ? norm3(cl.pts[ic + 1u] - cl.pts[ic - 1u]) : norm3(cl.pts[ic] - cl.pts[ic - 1u]);
      V3 au = prev_u - tang * dot3(prev_u, tang);
      if (len3(au) < 0.2f) au = cross3((std::fabs(tang.x) < 0.85f) ? V3{1.0f, 0.0f, 0.0f} : V3{0.0f, 1.0f, 0.0f}, tang);
      au = norm3(au); prev_u = au; const V3 av = norm3(cross3(tang, au));
      const float env = std::pow(std::max(0.15f, std::sin(kPi * std::clamp(ut, 0.02f, 0.98f))), 0.28f);
      const float peri = 1.0f - 0.14f * (0.5f + 0.5f * std::sin(2.0f * kPi * (4.0f * ut - peri_ph)));
      const float rb = std::max(0.0020f, cl.rad[ic] * 0.72f * rad_s * env * peri);
      const V3 ctr = cl.pts[ic] + gf.g * (std::max(0.0f, std::min(0.28f * cl.rad[ic], cl.rad[ic] - rb - 0.0008f)) * out.metrics.gravity_slump_01);
      for (int s = 0; s < kS; ++s) {
        const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(kS);
        const float crk = 1.0f - crack * std::pow(std::fabs(std::sin(ut * 28.0f + ang * 2.0f)), 4.0f);
        V3 off = (au * std::cos(ang) + av * std::sin(ang)) * (rb * crk);
        const float hu = dot3(off, gf.up);
        if (hu > 0.35f * rb) off = off - gf.up * ((hu - 0.35f * rb) * (0.28f * out.metrics.gravity_slump_01));
        pts.push_back(ctr + off);
      }
    }
    for (size_t ri = 0u; ri + 1u < nr; ++ri) {
      const uint32_t rA = base + static_cast<uint32_t>(ri * kS), rB = base + static_cast<uint32_t>((ri + 1u) * kS);
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        tris.push_back(rA + s); tris.push_back(rA + sn); tris.push_back(rB + sn);
        tris.push_back(rA + s); tris.push_back(rB + sn); tris.push_back(rB + s);
      }
    }
    const uint32_t c0 = static_cast<uint32_t>(pts.size()); pts.push_back(cl.pts[s0]);
    const uint32_t c1 = static_cast<uint32_t>(pts.size()); pts.push_back(cl.pts[s1 - 1u]);
    const uint32_t lr = base + static_cast<uint32_t>((nr - 1u) * kS);
    for (int s = 0; s < kS; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
      tris.push_back(c0); tris.push_back(sn + base); tris.push_back(static_cast<uint32_t>(s) + base);
      tris.push_back(c1); tris.push_back(lr + s); tris.push_back(lr + sn);
    }
  } else {
    const bool pel = (b <= 2.3f);
    const float us = pel ? std::clamp((b - 1.0f) / 1.3f, 0.0f, 1.0f) : std::clamp((b - 4.7f) / 1.5f, 0.0f, 1.0f);
    const uint32_t nb = pel ? static_cast<uint32_t>(std::clamp(std::lround((12.0f - 4.0f * us) * (0.65f + 0.50f * fill)), 6L, 16L))
                            : static_cast<uint32_t>(std::clamp(std::lround(5.0f + 2.0f * us), 4L, 8L));
    out.metrics.discrete_bolus_count = nb;
    out.metrics.axial_continuity_01 = pel ? (0.12f + 0.25f * us) : (0.52f - 0.14f * us);
    for (uint32_t bi = 0u; bi < nb; ++bi) {
      const float frac = (static_cast<float>(bi) + 0.5f) / static_cast<float>(nb);
      const float pf = std::clamp(frac * 0.88f + 0.06f, 0.04f, 0.96f) * static_cast<float>(ns - 1u);
      const size_t i0 = std::min(ns - 2u, static_cast<size_t>(std::floor(pf)));
      const float tf = pf - static_cast<float>(i0);
      const V3 ctr0 = lerp3(cl.pts[i0], cl.pts[i0 + 1u], tf), tang = norm3(cl.pts[i0 + 1u] - cl.pts[i0]);
      const float rl = std::max(0.0022f, cl.rad[i0] * (1.0f - tf) + cl.rad[i0 + 1u] * tf);
      const V3 au = norm3(cross3(tang, (std::fabs(dot3(tang, gf.up)) < 0.90f) ? gf.up : gf.u_ax)), av = norm3(cross3(tang, au));
      const float wave = 0.88f + 0.12f * std::sin(2.0f * kPi * (frac * 3.0f - peri_ph));
      const float rr = std::max(0.0016f, rl * (pel ? (0.48f + 0.14f * us) * wave : 0.68f) * rad_s);
      const float gs = pel ? std::max(0.0f, std::min(0.24f * rl, rl - rr - 0.0008f))
                           : std::max(0.0f, std::min(0.45f * rl, rl - rr * 0.72f - 0.0008f));
      append_deformed_ellipsoid(
          pts, tris, ctr0 + gf.g * gs, tang, au, av, rr * (pel ? (1.10f + 0.45f * us) : (1.65f + 0.35f * us)),
          rr, pel ? rr : (rr * (0.85f - 0.15f * us)), pel ? (0.16f - 0.05f * us) : (0.08f + 0.06f * us),
          pel ? 0.04f : (0.55f + 0.35f * us), gf.up, pel ? 8 : 9, pel ? 12 : 14, bi + (pel ? 17u : 91u));
    }
  }
  project_inside_shell(pts, bvh, vc_out.centroid, std::max(0.0006f, wall_m * 0.35f));
  ensure_outward_winding(pts, tris);
  const VolCentroid vc_gi = signed_vol_ctr(pts, tris);
  out.metrics.colonic_content_volume_ml = static_cast<float>(std::max(0.0, vc_gi.volume_m3) * static_cast<double>(kM3ToMl));
  out.metrics.colonic_centroid_m = {vc_gi.centroid.x, vc_gi.centroid.y, vc_gi.centroid.z};
  out.metrics.surface_levelness_01 = compute_surface_levelness_01(pts, tris, gf.up);
  if (audit) { const auto cs = audit_containment_parallel(pts, bvh); out.metrics.max_poke_mm = cs.max_poke_mm; out.non_finite = cs.non_finite_verts; }
  out.mesh = pack_bone_mesh("FMA:BioFluid_GI", "BioFluid_IntestinalContent",
                            (b < 5.0f) ? BoneMaterialKind::ReproductiveGlandularStroma : BoneMaterialKind::BiliaryDuct,
                            42.0f - 4.5f * (b - 1.0f), pts, tris, 210u,
                            static_cast<uint8_t>(RigJointId::Lumbar), static_cast<uint8_t>(RigJointId::PelvisRoot), 0.5f);
  return out;
}

const ProceduralBoneMesh* find_part_exact(const ProceduralSkeleton& skel, const char* name) noexcept {
  for (const auto& p : skel.parts) if (p.name == name && !p.positions.empty() && p.indices.size() >= 12u) return &p;
  return nullptr;
}
bool find_or_extract(const ProceduralSkeleton& skel, const char* exact, const char* comp,
                     const std::vector<BoneMaterialKind>& mats, ProceduralBoneMesh& out, std::string& src_nm) {
  if (const auto* p = find_part_exact(skel, exact)) { out = *p; src_nm = p->name; return true; }
  if (comp) if (const auto* c = find_part_exact(skel, comp)) { src_nm = c->name; return extract_submesh_by_materials(*c, mats, out); }
  return false;
}

}  // namespace

GiLuminalMetrics evaluate_bristol_stool_metrics(float bristol_scale_1to7, float colonic_fill_01) noexcept {
  GiLuminalMetrics m{};
  const float b = std::clamp(bristol_scale_1to7, 1.0f, 7.0f), t = (b - 1.0f) / 6.0f, fill = std::clamp(colonic_fill_01, 0.0f, 1.0f);
  m.bristol_scale_1to7 = b;
  m.water_fraction_01 = std::clamp(0.54f + 0.39f * std::pow(t, 0.85f), 0.50f, 0.96f);
  m.viscosity_pa_s = 1200.0f * std::exp(-5.8f * t - 5.5f * t * t * t);
  m.fluidity_index_01 = std::clamp(0.04f + 0.93f * (0.45f * t + 0.55f * t * t), 0.0f, 1.0f);
  m.gravity_slump_01 = std::clamp(0.06f + 0.90f * std::pow(t, 1.45f), 0.0f, 1.0f);
  static const char* kCls[7] = {
      "Type 1: Separate hard nut-like lumps", "Type 2: Lumpy coalesced sausage", "Type 3: Sausage with surface cracks",
      "Type 4: Smooth soft cohesive cylinder", "Type 5: Soft blobs with clear-cut edges",
      "Type 6: Mushy ragged semi-liquid pieces", "Type 7: Watery gravity-leveled liquid slurry"};
  static constexpr uint32_t kBol[7] = {10u, 8u, 1u, 1u, 5u, 6u, 1u};
  static constexpr float kCont[7] = {0.14f, 0.35f, 0.82f, 0.96f, 0.50f, 0.42f, 0.92f};
  const size_t idx = static_cast<size_t>(std::clamp(static_cast<int>(std::lround(b)) - 1, 0, 6));
  m.bristol_classification = kCls[idx];
  m.axial_continuity_01 = kCont[idx];
  m.discrete_bolus_count = (idx == 0u) ? static_cast<uint32_t>(std::max(6L, std::lround(12.0f * (0.65f + 0.5f * fill)))) : kBol[idx];
  return m;
}

CavitySliceResult slice_cavity_fluid_mesh(const ProceduralBoneMesh& outer_cavity_mesh, const CavitySliceRequest& req) {
  CavitySliceResult res{}; const GravityFrame gf = make_gravity_frame(req.gravity_dir);
  res.effective_gravity_dir = {gf.g.x, gf.g.y, gf.g.z};
  std::vector<V3> o_pts, l_pts; std::vector<uint32_t> o_tris, l_tris;
  unpack_mesh(outer_cavity_mesh, o_pts, o_tris);
  if (o_pts.size() < 4u || o_tris.size() < 12u) return res;
  ensure_outward_winding(o_pts, o_tris);
  const VolCentroid vc_out = signed_vol_ctr(o_pts, o_tris);
  if (vc_out.volume_m3 <= 1e-12) return res;
  res.outer_shell_volume_ml = static_cast<float>(vc_out.volume_m3 * static_cast<double>(kM3ToMl));
  MeshBvh bvh_outer, bvh_lumen; bvh_outer.build(o_pts, o_tris);
  if (!build_inner_lumen(o_pts, o_tris, bvh_outer, req.wall_thickness_m, l_pts, l_tris)) return res;
  const VolCentroid vc_lum = signed_vol_ctr(l_pts, l_tris);
  if (vc_lum.volume_m3 <= 1e-12) return res;
  res.inner_lumen_volume_ml = static_cast<float>(vc_lum.volume_m3 * static_cast<double>(kM3ToMl));
  res.lumen_centroid_m = {vc_lum.centroid.x, vc_lum.centroid.y, vc_lum.centroid.z};
  const float fill = std::clamp(req.fill_fraction_01, 0.0f, 1.0f);
  const double tgt_m3 = vc_lum.volume_m3 * static_cast<double>(fill);
  res.target_fluid_volume_ml = static_cast<float>(tgt_m3 * static_cast<double>(kM3ToMl));
  float h_min = 1e30f, h_max = -1e30f;
  for (const V3& p : l_pts) { const float h = dot3(p, gf.up); h_min = std::min(h_min, h); h_max = std::max(h_max, h); }
  if (h_max <= h_min + 1e-5f) return res;
  if (fill <= 1e-4f || fill >= 0.999f) {
    res.valid = true; res.free_surface_plane_h_m = (fill <= 1e-4f) ? h_min : h_max;
    res.fluid_centroid_m = res.air_centroid_m = res.lumen_centroid_m;
    res.actual_fluid_volume_ml = (fill >= 0.999f) ? res.inner_lumen_volume_ml : 0.0f;
    res.air_bubble_volume_ml = (fill <= 1e-4f) ? res.inner_lumen_volume_ml : 0.0f;
    if (fill >= 0.999f) {
      res.fluid_mesh = pack_bone_mesh(req.output_fma_id, req.output_name, req.fluid_material, req.fluid_hounsfield_units,
                                      l_pts, l_tris, 224u, req.joint_id_a, req.joint_id_b, req.joint_weight_a);
      if (req.audit_containment) { const auto cs = audit_containment_parallel(l_pts, bvh_outer); res.max_poke_mm = cs.max_poke_mm; res.min_wall_clearance_mm = cs.min_clearance_mm; res.non_finite_verts = cs.non_finite_verts; }
    }
    return res;
  }
  float lo = h_min, hi = h_max;
  for (int it = 0; it < 28; ++it) {
    const float mid = 0.5f * (lo + hi);
    (integrate_mesh_volume(l_pts, l_tris, true, gf.up, vc_lum.centroid, mid).volume_m3 < tgt_m3 ? lo : hi) = mid;
  }
  float h_plane = 0.5f * (lo + hi); bvh_lumen.build(l_pts, l_tris);
  const float sub_depth_m = std::max(0.0f, h_plane - h_min);
  const float men_m = std::clamp(req.meniscus_height_mm, 0.0f, 2.2f) * 1.0e-3f;
  const float lam_m = std::max(0.5f, req.capillary_length_mm) * 1.0e-3f;
  // Attenuate capillary free-surface ripples smoothly in ultra-shallow hydrostatic pools (< 8 mm).
  const float rip_m = std::clamp(req.ripple_amplitude_mm, 0.0f, 0.6f) * 1.0e-3f * smoothstep01(sub_depth_m / 0.008f);
  auto build_at = [&](float ht) { return build_clipped_fluid_with_meniscus(l_pts, l_tris, bvh_lumen, bvh_outer, gf, ht, h_min, h_max, men_m, lam_m, rip_m, req.ripple_phase_rad, req.cap_radial_rings, false); };
  SlicedMeshBuild best = build_at(h_plane);
  double berr = std::fabs(best.vc.volume_m3 - tgt_m3) / std::max(1e-12, tgt_m3);
  if (berr > 0.004) {
    float rlo = std::max(h_min + 2e-4f, h_plane - std::max(men_m * 1.8f, 0.08f * (h_max - h_min))), rhi = std::min(h_max - 2e-4f, h_plane + std::max(men_m * 1.2f, 0.08f * (h_max - h_min)));
    (best.vc.volume_m3 > tgt_m3 ? rhi : rlo) = h_plane;
    for (int it = 0; it < 7 && berr > 0.004; ++it) {
      const float mid = 0.5f * (rlo + rhi); SlicedMeshBuild cand = build_at(mid);
      const double err = std::fabs(cand.vc.volume_m3 - tgt_m3) / std::max(1e-12, tgt_m3);
      if (err < berr) { best = std::move(cand); berr = err; h_plane = mid; }
      (cand.vc.volume_m3 < tgt_m3 ? rlo : rhi) = mid;
    }
  }
  const float guard_m = std::max(0.00025f, std::min(0.0006f, req.wall_thickness_m * 0.25f));
  project_inside_shell(best.pts, bvh_outer, vc_lum.centroid, guard_m); best.vc = signed_vol_ctr(best.pts, best.tris);
  res.valid = (best.pts.size() >= 4u && best.tris.size() >= 12u); res.free_surface_plane_h_m = h_plane; res.meniscus_rim_height_mm = best.realized_meniscus_mm;
  res.actual_fluid_volume_ml = static_cast<float>(std::max(0.0, best.vc.volume_m3) * static_cast<double>(kM3ToMl));
  res.volume_error_pct = static_cast<float>(100.0 * std::fabs(best.vc.volume_m3 - tgt_m3) / std::max(1e-12, tgt_m3));
  res.fluid_centroid_m = {best.vc.centroid.x, best.vc.centroid.y, best.vc.centroid.z};
  res.fluid_mesh = pack_bone_mesh(req.output_fma_id, req.output_name, req.fluid_material, req.fluid_hounsfield_units, best.pts, best.tris, 232u, req.joint_id_a, req.joint_id_b, req.joint_weight_a);
  const VolCentroid vc_b = integrate_mesh_volume(l_pts, l_tris, true, gf.up, vc_lum.centroid, h_plane);
  const double v_air = std::max(0.0, vc_lum.volume_m3 - vc_b.volume_m3); res.air_bubble_volume_ml = static_cast<float>(v_air * static_cast<double>(kM3ToMl));
  if (v_air > 1e-12) { const V3 ac = (vc_lum.centroid * float(vc_lum.volume_m3) - vc_b.centroid * float(vc_b.volume_m3)) * float(1.0 / v_air); res.air_centroid_m = {ac.x, ac.y, ac.z}; }
  else { res.air_centroid_m = res.lumen_centroid_m; }
  if (req.emit_complementary_air_dome && fill < 0.985f) {
    SlicedMeshBuild ab = build_clipped_fluid_with_meniscus(l_pts, l_tris, bvh_lumen, bvh_outer, gf, h_plane, h_min, h_max, 0.0f, lam_m, 0.0f, 0.0f, std::max(3, req.cap_radial_rings - 2), true);
    project_inside_shell(ab.pts, bvh_outer, vc_lum.centroid, guard_m);
    if (ab.pts.size() >= 4u && ab.tris.size() >= 12u) {
      res.air_dome_mesh = pack_bone_mesh("FMA:BioFluid_GastricAir", "BioFluid_GastricAirBubble", BoneMaterialKind::AirCellCavity, -990.0f, ab.pts, ab.tris, 240u, req.joint_id_a, req.joint_id_b, req.joint_weight_a);
      const VolCentroid vca = signed_vol_ctr(ab.pts, ab.tris);
      if (vca.volume_m3 > 1e-12) { res.air_bubble_volume_ml = static_cast<float>(vca.volume_m3 * static_cast<double>(kM3ToMl)); res.air_centroid_m = {vca.centroid.x, vca.centroid.y, vca.centroid.z}; }
    }
  }
  if (req.audit_containment) { const auto cs = audit_containment_parallel(best.pts, bvh_outer); res.max_poke_mm = cs.max_poke_mm; res.min_wall_clearance_mm = cs.min_clearance_mm; res.non_finite_verts = cs.non_finite_verts; }
  return res;
}

CavityFluidAuditReport attach_biofluid_cavities_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const CavityFluidSpec& spec, const CavityFluidOptions& opt) {
  CavityFluidAuditReport rep{};
  const GravityFrame gf = make_gravity_frame(spec.gravity_dir);
  rep.gravity_dir = {gf.g.x, gf.g.y, gf.g.z};
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) { return starts_with(p.name, "BioFluid_"); });

  const float age_u = (static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0)) - 18.0f) / 77.0f;
  const float hyd_f = static_cast<float>(std::clamp(genome.metabolic.hydration_fraction, 0.70, 1.20));
  const float men_base = std::clamp(opt.meniscus_height_mm, 0.80f, 1.80f), rip_ph = spec.ripple_time_s * 3.8f;
  rep.gastric_ph = std::clamp(spec.gastric_ph, 1.2f, 6.8f);
  rep.urine_osmolarity_mosm_kg = std::clamp(spec.urine_osmolarity_mosm_kg, 50.0f, 1200.0f);
  rep.urine_specific_gravity = 1.000f + rep.urine_osmolarity_mosm_kg * 2.75e-5f;

  std::vector<ProceduralBoneMesh> emitted;
  auto push_rec = [&](CavityFluidKind k, const std::string& sn, float f, const CavitySliceResult& sr) {
    rep.cavities.push_back({k, sr.fluid_mesh.name, sn, f, sr.inner_lumen_volume_ml, sr.target_fluid_volume_ml,
                            sr.actual_fluid_volume_ml, sr.volume_error_pct, sr.meniscus_rim_height_mm, sr.fluid_centroid_m,
                            sr.max_poke_mm, sr.min_wall_clearance_mm, sr.fluid_mesh.positions.size() / 3u,
                            sr.fluid_mesh.indices.size() / 3u, sr.non_finite_verts, sr.valid});
  };
  auto slice_emit = [&](CavityFluidKind k, const ProceduralBoneMesh& src, const std::string& sn,
                        const CavitySliceRequest& req) -> CavitySliceResult {
    const CavitySliceResult sr = slice_cavity_fluid_mesh(src, req);
    if (sr.valid) { if (!sr.fluid_mesh.indices.empty()) emitted.push_back(sr.fluid_mesh); push_rec(k, sn, req.fill_fraction_01, sr); }
    return sr;
  };

  // 1. Stomach (`BioFluid_Gastric` + superior `BioFluid_GastricAirBubble`)
  if (opt.include_gastric) {
    ProceduralBoneMesh src{}; std::string sn;
    if (find_or_extract(skel, "Organ_Stomach", "Organ_UpperGI", {BoneMaterialKind::GiStomachWall, BoneMaterialKind::GiGastricMucosa}, src, sn)) {
      // Hydrostatic gastric retention scales gently with hydration & dilutes acid pH capillary tension.
      const float g_fill = std::clamp(spec.gastric_fill_01 * (0.94f + 0.06f * hyd_f), 0.0f, 0.94f);
      const float g_wall = std::clamp(opt.stomach_wall_thickness_m * (1.06f - 0.16f * g_fill), 0.0024f, 0.0045f);
      const float g_lam = std::clamp(opt.capillary_length_mm * (0.92f + 0.03f * rep.gastric_ph), 2.10f, 2.85f);
      const auto req = make_slice_req(g_fill, g_wall, gf,
          std::clamp(men_base * (1.02f - 0.03f * (rep.gastric_ph - 2.0f)), 0.80f, 1.80f), g_lam,
          spec.ripple_amplitude_mm * (0.85f + 0.30f * g_fill), rip_ph, opt.cap_radial_rings,
          BoneMaterialKind::ReproductiveFollicleFluid,
          8.0f + 2.0f * std::clamp(rep.gastric_ph - 1.5f, 0.0f, 4.0f), "BioFluid_Gastric", "FMA:BioFluid_Gastric",
          RigJointId::Thorax, RigJointId::Lumbar, 0.55f, opt.audit_containment, opt.include_gastric_air_bubble);
      const auto sr = slice_emit(CavityFluidKind::GastricJuice, src, sn, req);
      if (sr.valid) {
        rep.gastric_air_bubble_volume_ml = sr.air_bubble_volume_ml; rep.gastric_air_centroid_m = sr.air_centroid_m;
        if (opt.include_gastric_air_bubble && !sr.air_dome_mesh.indices.empty()) {
          emitted.push_back(sr.air_dome_mesh);
          rep.cavities.push_back({CavityFluidKind::GastricAirBubble, sr.air_dome_mesh.name, sn, 1.0f - req.fill_fraction_01,
                                  sr.inner_lumen_volume_ml, sr.inner_lumen_volume_ml - sr.target_fluid_volume_ml, sr.air_bubble_volume_ml,
                                  0.0f, 0.0f, sr.air_centroid_m, 0.0f, 0.0f, sr.air_dome_mesh.positions.size() / 3u, sr.air_dome_mesh.indices.size() / 3u, 0u, true});
        }
      }
    }
  }
  // 2. Urinary Bladder (`BioFluid_BladderUrine`)
  if (opt.include_bladder) {
    ProceduralBoneMesh src{}; std::string sn;
    if (find_or_extract(skel, "Organ_UrinaryBladder", "Organ_UretersBladder", {BoneMaterialKind::UrinaryBladderWall}, src, sn)) {
      const float bf = std::clamp(spec.bladder_fill_01, 0.0f, 0.96f), osm_u = (rep.urine_osmolarity_mosm_kg - 50.0f) / 1150.0f;
      // Nonlinear cystometric detrusor pressure-fill stretch progressively thins muscularis wall;
      // physical capillary length sqrt(gamma / (rho * g)) tracks osmolarity & urine specific gravity.
      const float det_stretch = std::pow(bf, 1.15f);
      const float b_wall = std::clamp(opt.bladder_wall_thickness_m * (1.14f - 0.34f * det_stretch), 0.0018f, 0.0045f);
      const float gamma_u = 0.070f - 0.008f * osm_u;
      const float lam_u = std::clamp(std::sqrt(gamma_u / (1000.0f * rep.urine_specific_gravity * 9.81f)) * 1000.0f, 2.25f, 2.75f);
      (void)slice_emit(CavityFluidKind::BladderUrine, src, sn, make_slice_req(
          bf, b_wall, gf,
          std::clamp(men_base * (0.94f + 0.16f * osm_u), 0.80f, 1.80f), lam_u, spec.ripple_amplitude_mm * 0.85f,
          rip_ph + 0.7f, opt.cap_radial_rings, BoneMaterialKind::ReproductiveFollicleFluid, 2.0f + 16.0f * osm_u,
          "BioFluid_BladderUrine", "FMA:BioFluid_Urine", RigJointId::PelvisRoot, RigJointId::PelvisRoot, 1.0f, opt.audit_containment));
    }
  }
  // 3. Gallbladder (`BioFluid_Bile`)
  if (opt.include_gallbladder) {
    ProceduralBoneMesh src{}; std::string sn;
    if (find_or_extract(skel, "Organ_Gallbladder", "Organ_GallbladderBiliary", {BoneMaterialKind::GallbladderWall}, src, sn)) {
      (void)slice_emit(CavityFluidKind::GallbladderBile, src, sn, make_slice_req(
          spec.gallbladder_fill_01, opt.gallbladder_wall_thickness_m, gf, std::clamp(men_base * 0.84f, 0.80f, 1.50f), 2.35f,
          spec.ripple_amplitude_mm * 0.65f, rip_ph + 1.4f, std::max(4, opt.cap_radial_rings - 1), BoneMaterialKind::BiliaryDuct, 18.0f,
          "BioFluid_Bile", "FMA:BioFluid_Bile", RigJointId::Thorax, RigJointId::Lumbar, 0.65f, opt.audit_containment));
    }
  }
  // 4. Small & Large Intestine (`BioFluid_IntestinalContent`, Bristol 1..7)
  rep.gi_metrics = evaluate_bristol_stool_metrics(spec.bristol_scale_1to7, spec.large_intestine_fill_01);
  ProceduralBoneMesh gi_m{}; gi_m.fma_id = "FMA:BioFluid_GI"; gi_m.name = "BioFluid_IntestinalContent";
  gi_m.material = (spec.bristol_scale_1to7 < 5.0f) ? BoneMaterialKind::ReproductiveGlandularStroma : BoneMaterialKind::BiliaryDuct;
  gi_m.hounsfield_units = 36.0f - 3.8f * (std::clamp(spec.bristol_scale_1to7, 1.0f, 7.0f) - 1.0f);
  if (opt.include_large_intestine) if (const auto* li = find_part_exact(skel, "Organ_LargeIntestine")) {
    ProceduralBoneMesh col{}; if (!extract_submesh_by_materials(*li, {BoneMaterialKind::GiColonWall, BoneMaterialKind::GiRectumWall}, col)) col = *li;
    const auto go = build_colonic_bristol_content(col, gf, spec.bristol_scale_1to7, spec.large_intestine_fill_01,
                                                  spec.peristalsis_phase_01, opt.intestine_wall_thickness_m, rip_ph + 2.1f, opt.audit_containment);
    if (!go.mesh.indices.empty()) {
      append_mesh_into(gi_m, go.mesh); rep.gi_metrics = go.metrics;
      rep.cavities.push_back({CavityFluidKind::LargeIntestineContent, gi_m.name, li->name, spec.large_intestine_fill_01,
                              go.inner_lumen_ml, go.metrics.colonic_content_volume_ml, go.metrics.colonic_content_volume_ml, 0.0f,
                              (spec.bristol_scale_1to7 >= 6.2f) ? 1.10f : 0.0f, go.metrics.colonic_centroid_m, go.metrics.max_poke_mm,
                              0.0f, go.mesh.positions.size() / 3u, go.mesh.indices.size() / 3u, go.non_finite, true});
    }
  }
  if (opt.include_small_intestine) if (const auto* si = find_part_exact(skel, "Organ_SmallIntestine")) {
    const auto go = build_colonic_bristol_content(*si, gf, std::clamp(5.6f + 0.22f * (spec.bristol_scale_1to7 - 4.0f), 5.0f, 6.8f),
                                                  spec.small_intestine_fill_01, spec.peristalsis_phase_01 + 0.35f,
                                                  opt.intestine_wall_thickness_m * 0.85f, rip_ph + 2.8f, opt.audit_containment);
    if (!go.mesh.indices.empty()) {
      append_mesh_into(gi_m, go.mesh); rep.gi_metrics.small_intestine_chyme_volume_ml = go.metrics.colonic_content_volume_ml;
      rep.gi_metrics.max_poke_mm = std::max(rep.gi_metrics.max_poke_mm, go.metrics.max_poke_mm);
      rep.cavities.push_back({CavityFluidKind::SmallIntestineChyme, gi_m.name, si->name, spec.small_intestine_fill_01,
                              go.inner_lumen_ml, go.metrics.colonic_content_volume_ml, go.metrics.colonic_content_volume_ml, 0.0f,
                              0.0f, go.metrics.colonic_centroid_m, go.metrics.max_poke_mm, 0.0f,
                              go.mesh.positions.size() / 3u, go.mesh.indices.size() / 3u, go.non_finite, true});
    }
  }
  if (!gi_m.indices.empty()) emitted.push_back(std::move(gi_m));

  // 5. Nasal Sinuses / Vestibule (`BioFluid_NasalMucus`)
  if (opt.include_nasal_mucus) {
    const float rhin = std::clamp(spec.rhinitis_01, 0.0f, 1.0f);
    const float sfill = (spec.sinus_fluid_override_01 >= 0.0f) ? std::clamp(spec.sinus_fluid_override_01, 0.0f, 0.90f)
                                                               : ((rhin > 0.02f) ? std::clamp(0.10f + 0.58f * rhin, 0.0f, 0.78f) : 0.0f);
    const ProceduralBoneMesh* sp = find_part_exact(skel, "Nasal_ParanasalSinuses");
    if (!sp) for (const auto& p : skel.parts) if (starts_with(p.name, "Nasal_") && p.indices.size() >= 12u) { sp = &p; break; }
    if (sp && sfill > 0.01f) {
      ProceduralBoneMesh nm{}; nm.fma_id = "FMA:BioFluid_NasalMucus"; nm.name = "BioFluid_NasalMucus";
      nm.material = BoneMaterialKind::ChyleLacteal; nm.hounsfield_units = 12.0f;
      float tv = 0.0f, tl = 0.0f, mpk = 0.0f, werr = 0.0f, mh = 0.0f; V3 ca{}; size_t nf = 0u;
      const auto req = make_slice_req(sfill, opt.sinus_wall_thickness_m, gf, std::clamp(men_base * 0.78f, 0.80f, 1.35f), 2.2f,
          spec.ripple_amplitude_mm * 0.4f, rip_ph + 3.2f, 4, BoneMaterialKind::ChyleLacteal, 12.0f,
          "BioFluid_NasalMucus", "FMA:BioFluid_NasalMucus", RigJointId::Cranium, RigJointId::Cranium, 1.0f, opt.audit_containment);
      for (const auto& cmp : split_connected_components(*sp)) {
        const auto sr = slice_cavity_fluid_mesh(cmp, req);
        if (sr.valid && sr.inner_lumen_volume_ml > 0.25f && !sr.fluid_mesh.indices.empty()) {
          append_mesh_into(nm, sr.fluid_mesh);
          ca = ca + V3{sr.fluid_centroid_m[0], sr.fluid_centroid_m[1], sr.fluid_centroid_m[2]} * sr.actual_fluid_volume_ml;
          tv += sr.actual_fluid_volume_ml; tl += sr.inner_lumen_volume_ml; mpk = std::max(mpk, sr.max_poke_mm);
          werr = std::max(werr, sr.volume_error_pct); mh = std::max(mh, sr.meniscus_rim_height_mm); nf += sr.non_finite_verts;
        }
      }
      if (tv > 0.0f && !nm.indices.empty()) {
        const V3 ctr = ca * (1.0f / tv);
        rep.cavities.push_back({CavityFluidKind::NasalSinusMucus, nm.name, sp->name, sfill, tl, tl * sfill, tv, werr, mh,
                                {ctr.x, ctr.y, ctr.z}, mpk, 0.0f, nm.positions.size() / 3u, nm.indices.size() / 3u, nf, true});
        emitted.push_back(std::move(nm));
      }
    }
  }
  // 6. Oral Cavity (`BioFluid_OralSaliva`)
  if (opt.include_oral_saliva) {
    const float oh = std::clamp(spec.oral_hydration_01 * hyd_f * (1.0f - 0.14f * age_u), 0.0f, 1.0f);
    const ProceduralBoneMesh* oc = find_part_exact(skel, "Oral_Cavity");
    if (!oc) oc = find_part_exact(skel, "Oral_CavityGingivaTongue");
    const ProceduralBoneMesh* oa = oc ? oc : find_part_exact(skel, "Oral_TongueBody");
    if (!oa) for (const auto& p : skel.parts) if (starts_with(p.name, "Oral_") && p.indices.size() >= 12u) { oa = &p; break; }
    if (oa && oh > 0.04f) {
      auto req = make_slice_req(std::clamp(0.04f + 0.24f * oh, 0.04f, 0.32f), 0.0014f, gf, std::clamp(men_base * 0.80f, 0.80f, 1.25f),
          2.71f, spec.ripple_amplitude_mm * 0.35f, rip_ph + 4.1f, 4, BoneMaterialKind::TearDropletRefractive, 6.0f,
          "BioFluid_OralSaliva", "FMA:BioFluid_Saliva", RigJointId::Mandible, RigJointId::Cranium, 0.75f, opt.audit_containment);
      CavitySliceResult sr = oc ? slice_cavity_fluid_mesh(*oc, req) : CavitySliceResult{};
      if (!sr.valid || sr.fluid_mesh.indices.empty()) {
        std::vector<V3> op, ep; std::vector<uint32_t> ot, et; unpack_mesh(*oa, op, ot);
        Aabb bb{}; for (const V3& p : op) bb.expand(p);
        append_deformed_ellipsoid(ep, et, {(bb.mn.x + bb.mx.x) * 0.5f, bb.mn.y + 0.18f * (bb.mx.y - bb.mn.y), bb.mn.z + 0.55f * (bb.mx.z - bb.mn.z)},
                                  {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                  std::clamp(0.32f * (bb.mx.x - bb.mn.x), 0.008f, 0.018f),
                                  std::clamp(0.14f * (bb.mx.y - bb.mn.y), 0.003f, 0.007f),
                                  std::clamp(0.30f * (bb.mx.z - bb.mn.z), 0.009f, 0.020f), 0.0f, 0.0f, gf.up, 12, 18, 3u);
        req.fill_fraction_01 = std::clamp(0.18f + 0.52f * oh, 0.15f, 0.72f); req.wall_thickness_m = 0.0005f;
        sr = slice_cavity_fluid_mesh(pack_bone_mesh("FMA:OralSub", "Oral_Sublingual", BoneMaterialKind::OralPalateGingiva, 35.0f,
                                                    ep, et, 220u, req.joint_id_a, req.joint_id_b, req.joint_weight_a), req);
      }
      if (sr.valid && !sr.fluid_mesh.indices.empty()) { emitted.push_back(sr.fluid_mesh); push_rec(CavityFluidKind::OralSaliva, oa->name, req.fill_fraction_01, sr); }
    }
  }
  // 7. Vascular & Lymphatic Luminal Columns
  if (opt.include_vascular_lymphatic_summary || opt.emit_vascular_luminal_plugs) {
    auto& vl = rep.vascular_lymphatic;
    vl.estimated_hematocrit_01 = std::clamp(((genome.sex == BiologicalSex::Male) ? 0.455f : 0.408f) / std::max(0.75f, hyd_f), 0.30f, 0.56f);
    vl.chyle_lipid_opacity_01 = std::clamp(0.25f + 0.50f * spec.gastric_fill_01, 0.20f, 0.85f);
    ProceduralBoneMesh bp{}, cp{};
    bp.fma_id = "FMA:BioFluid_Blood"; bp.name = "BioFluid_VascularBlood"; bp.material = BoneMaterialKind::SystemicArtery; bp.hounsfield_units = 45.0f;
    cp.fma_id = "FMA:BioFluid_Chyle"; cp.name = "BioFluid_LymphChyle"; cp.material = BoneMaterialKind::ChyleLacteal; cp.hounsfield_units = 12.0f;
    for (const auto& p : skel.parts) {
      if (p.indices.size() < 12u) continue;
      const bool ia = (p.name == "Vascular_Arteries" || p.name == "Organ_GreatVessels" || p.name == "Organ_CoronaryVessels" ||
                       p.name == "Organ_GiVessels" || p.name == "Organ_RenalVessels" || p.name == "Organ_CerebralVessels");
      const bool iv = (p.name == "Vascular_Veins" || p.name == "Organ_PortalHepaticVessels" || p.name == "Organ_LymphVenousConfluence");
      const bool il = (p.name == "Organ_LymphaticSystem" || starts_with(p.name, "Lymph_"));
      if (!ia && !iv && !il) continue;
      std::vector<V3> vp; std::vector<uint32_t> vt; unpack_mesh(p, vp, vt);
      const float raw_ml = static_cast<float>(std::fabs(signed_vol_ctr(vp, vt).volume_m3) * static_cast<double>(kM3ToMl));
      const float lum_ml = raw_ml * (ia ? 0.68f : (iv ? 0.81f : 0.78f));
      if (ia) { ++vl.arterial_parts_scanned; vl.arterial_lumen_volume_ml += lum_ml; }
      else if (iv) { ++vl.venous_parts_scanned; vl.venous_lumen_volume_ml += lum_ml; }
      else { ++vl.lymphatic_parts_scanned; vl.lymph_chyle_lumen_volume_ml += lum_ml; }
      if (opt.emit_vascular_luminal_plugs && raw_ml > 0.5f) {
        const auto sr = slice_cavity_fluid_mesh(p, make_slice_req(
            0.50f, ia ? 0.0011f : 0.0008f, gf, 0.45f, 2.5f, 0.0f, 0.0f, 3,
            il ? BoneMaterialKind::ChyleLacteal : (iv ? BoneMaterialKind::SystemicVein : BoneMaterialKind::SystemicArtery),
            il ? 12.0f : 44.0f, il ? "BioFluid_LymphChyle" : "BioFluid_VascularBlood", "FMA:BioFluid_Vasc",
            RigJointId::Thorax, RigJointId::Lumbar, 0.5f, opt.audit_containment));
        if (sr.valid && !sr.fluid_mesh.indices.empty()) { append_mesh_into(il ? cp : bp, sr.fluid_mesh); vl.plugs_emitted = true; }
      }
    }
    vl.total_blood_lumen_volume_ml = vl.arterial_lumen_volume_ml + vl.venous_lumen_volume_ml;
    if (!bp.indices.empty()) emitted.push_back(std::move(bp));
    if (!cp.indices.empty()) emitted.push_back(std::move(cp));
  }
  // 8. FULL Edition ONLY: Vaginal Canal (`BioFluid_VaginalPool`) + Optional Uterine Pool
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (opt.include_vaginal_pool) {
    ProceduralBoneMesh vs{}; std::string sn;
    const float arou = std::clamp(spec.arousal_01, 0.0f, 1.0f), mens = std::clamp(spec.menstrual_01, 0.0f, 1.0f);
    const float age_y = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
    const float meno_fade = smoothstep01((age_y - 48.0f) / 10.0f);
    // Nonlinear Bartholin/vestibular + Starling transudate accumulation scaled by hydration & trophic estrogen.
    const float arou_acc = 0.46f * std::pow(arou, 0.90f) * (0.78f + 0.22f * hyd_f) * (1.0f - 0.35f * meno_fade);
    const float vf = std::clamp(0.08f + arou_acc + 0.44f * mens, 0.0f, 0.88f);
    if (vf > 0.01f && find_or_extract(skel, "Organ_Vagina", (genome.sex == BiologicalSex::Female) ? "Organ_ReproductiveFemale" : nullptr,
                                      {BoneMaterialKind::ReproductiveMucosa}, vs, sn)) {
      std::vector<V3> vp; std::vector<uint32_t> vt; unpack_mesh(vs, vp, vt);
      const V3 c_ax = norm3({0.0f, -0.82f, 0.57f});
      float pmn = 1e30f, pmx = -1e30f; V3 fpt{}, ipt{};
      for (const V3& p : vp) { const float pr = dot3(p, c_ax); if (pr < pmn) { pmn = pr; fpt = p; } if (pr > pmx) { pmx = pr; ipt = p; } }
      const V3 cax = (len3(ipt - fpt) > 0.01f) ? norm3(ipt - fpt) : c_ax;
      const float lam_v = std::clamp(2.20f + 0.25f * arou - 0.15f * mens, 2.00f, 2.55f);
      const auto sr = slice_emit(CavityFluidKind::VaginalCanalFluid, vs, sn, make_slice_req(
          vf, opt.vaginal_wall_thickness_m, gf, std::clamp(men_base * (0.90f + 0.15f * arou), 0.80f, 1.65f), lam_v,
          spec.ripple_amplitude_mm * 0.5f, rip_ph + 5.0f, std::max(4, opt.cap_radial_rings - 1),
          (mens > 0.35f) ? BoneMaterialKind::CardiacMyocardium : BoneMaterialKind::TearDropletRefractive, 10.0f + 26.0f * mens,
          "BioFluid_VaginalPool", "FMA:BioFluid_VaginalPool", RigJointId::PelvisRoot, RigJointId::PelvisRoot, 1.0f, opt.audit_containment));
      if (sr.valid && !sr.fluid_mesh.indices.empty()) {
        rep.has_vaginal_pool = true; rep.vaginal_pool_volume_ml = sr.actual_fluid_volume_ml;
        // Gravity-coupled hydrostatic column head drives introital overflow when upright & pools in fornix supine.
        const float g_align = std::clamp(dot3(gf.g, cax), 0.0f, 1.0f);
        const float h_head_m = std::max(0.0f, dot3(ipt - fpt, gf.g)) * vf;
        const float p_hydro_pa = 1012.0f * 9.81f * h_head_m;
        rep.vestibular_overflow_drive_01 = g_align * std::clamp(0.75f * vf + 0.30f * smoothstep01(p_hydro_pa / 420.0f), 0.0f, 1.0f);
        const V3 ep = lerp3(ipt, {sr.fluid_centroid_m[0], sr.fluid_centroid_m[1], sr.fluid_centroid_m[2]}, 0.15f);
        const float g_w = 0.62f + 0.20f * smoothstep01(p_hydro_pa / 420.0f);
        const V3 od = norm3(gf.g * g_w + cax * (1.0f - g_w), gf.g);
        rep.vestibular_introitus_emitter_m = {ep.x, ep.y, ep.z}; rep.vestibular_overflow_dir = {od.x, od.y, od.z};
      }
    }
  }
  if (opt.include_uterine_menstrual_pool && spec.menstrual_01 > 0.02f) {
    ProceduralBoneMesh us{}; std::string sn;
    if (find_or_extract(skel, "Organ_Uterus", (genome.sex == BiologicalSex::Female) ? "Organ_ReproductiveFemale" : nullptr,
                        {BoneMaterialKind::ReproductiveUterusProstate}, us, sn)) {
      const auto sr = slice_emit(CavityFluidKind::UterineMenstrualPool, us, sn, make_slice_req(
          std::clamp(0.10f + 0.55f * spec.menstrual_01, 0.08f, 0.70f), 0.0040f, gf, 0.95f, 2.4f, 0.05f, 0.0f, 4,
          BoneMaterialKind::CardiacMyocardium, 40.0f, "BioFluid_UterineMenstrualPool", "FMA:BioFluid_UterinePool",
          RigJointId::PelvisRoot, RigJointId::PelvisRoot, 1.0f, opt.audit_containment));
      if (sr.valid && !sr.fluid_mesh.indices.empty()) { rep.has_uterine_menstrual_pool = true; rep.uterine_menstrual_volume_ml = sr.actual_fluid_volume_ml; }
    }
  }
#endif

  for (auto& m : emitted) { rep.total_vertices += m.positions.size() / 3u; rep.total_triangles += m.indices.size() / 3u; ++rep.total_biofluid_layers; skel.parts.push_back(std::move(m)); }
  for (const auto& c : rep.cavities) {
    if (c.kind != CavityFluidKind::GastricAirBubble) rep.total_fluid_volume_ml += c.volume_ml;
    rep.worst_volume_error_pct = std::max(rep.worst_volume_error_pct, c.volume_error_pct);
    rep.max_poke_mm = std::max(rep.max_poke_mm, c.max_poke_mm);
    rep.total_non_finite_verts += c.non_finite_verts;
  }
  rep.valid = (rep.total_non_finite_verts == 0u && rep.max_poke_mm <= 0.05f);
  return rep;
}

CavityFluidAuditReport audit_biofluid_cavities(const ProceduralSkeleton& skel) {
  CavityFluidAuditReport rep{};
  for (const auto& p : skel.parts) {
    if (!starts_with(p.name, "BioFluid_")) continue;
    const size_t nv = p.positions.size() / 3u, nt = p.indices.size() / 3u;
    if (nv == 0u || nt == 0u) continue;
    std::vector<V3> pts; std::vector<uint32_t> tris; unpack_mesh(p, pts, tris);
    size_t nf = 0u; for (const V3& v : pts) if (!is_finite3(v)) ++nf;
    const VolCentroid vc = signed_vol_ctr(pts, tris);
    const float vol_ml = static_cast<float>(std::fabs(vc.volume_m3) * static_cast<double>(kM3ToMl));
    CavityFluidKind k = CavityFluidKind::GastricJuice;
    if (p.name == "BioFluid_GastricAirBubble") k = CavityFluidKind::GastricAirBubble;
    else if (p.name == "BioFluid_BladderUrine") k = CavityFluidKind::BladderUrine;
    else if (p.name == "BioFluid_Bile") k = CavityFluidKind::GallbladderBile;
    else if (p.name == "BioFluid_IntestinalContent") k = CavityFluidKind::LargeIntestineContent;
    else if (p.name == "BioFluid_OralSaliva") k = CavityFluidKind::OralSaliva;
    else if (p.name == "BioFluid_NasalMucus") k = CavityFluidKind::NasalSinusMucus;
    else if (p.name == "BioFluid_VascularBlood") k = CavityFluidKind::VascularBlood;
    else if (p.name == "BioFluid_LymphChyle") k = CavityFluidKind::LymphaticChyle;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    else if (p.name == "BioFluid_VaginalPool") { k = CavityFluidKind::VaginalCanalFluid; rep.has_vaginal_pool = true; rep.vaginal_pool_volume_ml = vol_ml; }
    else if (p.name == "BioFluid_UterineMenstrualPool") { k = CavityFluidKind::UterineMenstrualPool; rep.has_uterine_menstrual_pool = true; rep.uterine_menstrual_volume_ml = vol_ml; }
#endif
    rep.cavities.push_back({k, p.name, {}, 0.0f, 0.0f, 0.0f, vol_ml, 0.0f, 0.0f, {vc.centroid.x, vc.centroid.y, vc.centroid.z}, 0.0f, 0.0f, nv, nt, nf, true});
    if (k != CavityFluidKind::GastricAirBubble) rep.total_fluid_volume_ml += vol_ml;
    else { rep.gastric_air_bubble_volume_ml = vol_ml; rep.gastric_air_centroid_m = {vc.centroid.x, vc.centroid.y, vc.centroid.z}; }
    rep.total_vertices += nv; rep.total_triangles += nt; rep.total_non_finite_verts += nf; ++rep.total_biofluid_layers;
  }
  rep.valid = (rep.total_biofluid_layers > 0u && rep.total_non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
