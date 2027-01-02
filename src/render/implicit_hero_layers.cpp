// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-Layer 100% Zero-Triangle C2 Tricubic B-Spline Implicit Hero Scene Builder & Evaluator.
 *
 * Temporary lifting BVHs exist strictly inside local builder scopes and are completely destroyed
 * before `build_implicit_hero_scene` returns: ZERO triangles survive into `ImplicitHeroScene`!
 */
#include "render/implicit_hero_layers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>

#include "core/parallel_for.h"

namespace bs::render {

namespace {

constexpr float kHeroPi = 3.14159265358979323846f;
constexpr float kHeroDegToRad = kHeroPi / 180.0f;

// Strict no-unary-minus vector helper (unary operator- intentionally omitted).
struct V3f { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline V3f to_v3f(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_arr3f(V3f v) noexcept { return {v.x, v.y, v.z}; }
inline V3f v3_add(V3f a, V3f b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3f v3_sub(V3f a, V3f b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3f v3_neg(V3f a) noexcept { return {0.0f - a.x, 0.0f - a.y, 0.0f - a.z}; }
inline V3f v3_scale(V3f a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3f v3_min(V3f a, V3f b) noexcept { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline V3f v3_max(V3f a, V3f b) noexcept { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline float v3_dot(V3f a, V3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3f v3_cross(V3f a, V3f b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float v3_len2(V3f a) noexcept { return v3_dot(a, a); }
inline float v3_len(V3f a) noexcept { return std::sqrt(std::max(0.0f, v3_dot(a, a))); }
inline V3f v3_norm(V3f a, V3f fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l2 = v3_dot(a, a);
  return (l2 > 1e-16f) ? v3_scale(a, 1.0f / std::sqrt(l2)) : fb;
}
inline V3f v3_mix(V3f a, V3f b, float t) noexcept { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }
inline float clamp01f(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float mixf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float smoothstep_f(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01f((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline bool is_finite_v3(V3f v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

inline void hero_smin_cubic(float a, float b, float k, float& out_d, float& out_h) noexcept {
  if (k <= 1e-6f) { if (a <= b) { out_d = a; out_h = 0.0f; } else { out_d = b; out_h = 1.0f; } return; }
  const float u = std::max(k - std::fabs(a - b), 0.0f) / k, m = u * u * u * 0.5f, s = m * k * (1.0f / 3.0f);
  if (a < b) { out_d = a - s; out_h = m; } else { out_d = b - s; out_h = 1.0f - m; }
}
inline void hero_smax_cubic(float a, float b, float k, float& out_d, float& out_h) noexcept {
  float nd = 0.0f, nh = 0.0f;
  hero_smin_cubic(0.0f - a, 0.0f - b, k, nd, nh);
  out_d = 0.0f - nd; out_h = nh;
}

inline float sd_aabb(V3f p, V3f bmin, V3f bmax) noexcept {
  const V3f c = v3_scale(v3_add(bmin, bmax), 0.5f), h = v3_scale(v3_sub(bmax, bmin), 0.5f);
  const V3f q{std::fabs(p.x - c.x) - h.x, std::fabs(p.y - c.y) - h.y, std::fabs(p.z - c.z) - h.z};
  return v3_len({std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)}) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
}
inline float pt_aabb_dist2(V3f p, const std::array<float, 3>& mn, const std::array<float, 3>& mx) noexcept {
  const float dx = std::max(0.0f, std::max(mn[0] - p.x, p.x - mx[0]));
  const float dy = std::max(0.0f, std::max(mn[1] - p.y, p.y - mx[1]));
  const float dz = std::max(0.0f, std::max(mn[2] - p.z, p.z - mx[2]));
  return dx * dx + dy * dy + dz * dz;
}
inline bool aabb_overlap(V3f mna, V3f mxa, const std::array<float, 3>& mnb, const std::array<float, 3>& mxb) noexcept {
  return mna.x <= mxb[0] && mxa.x >= mnb[0] && mna.y <= mxb[1] && mxa.y >= mnb[1] && mna.z <= mxb[2] && mxa.z >= mnb[2];
}

// ---------------------------------------------------------------------------
// Cubic B-Spline Basis + Exact Analytical Derivatives + Trilinear Attributes
// ---------------------------------------------------------------------------

inline void cubic_bspline_weights(float t, float w[4]) noexcept {
  const float om = 1.0f - t, t2 = t * t, t3 = t2 * t;
  w[0] = (om * om * om) * (1.0f / 6.0f); w[1] = (3.0f * t3 - 6.0f * t2 + 4.0f) * (1.0f / 6.0f);
  w[2] = (0.0f - 3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) * (1.0f / 6.0f); w[3] = t3 * (1.0f / 6.0f);
}
inline void cubic_bspline_derivs(float t, float dw[4]) noexcept {
  const float om = 1.0f - t, t2 = t * t;
  dw[0] = (0.0f - 0.5f) * om * om; dw[1] = 1.5f * t2 - 2.0f * t; dw[2] = (0.0f - 1.5f) * t2 + t + 0.5f; dw[3] = 0.5f * t2;
}
inline float eval_hero_brick_sdf_fast(const ImplicitHeroSdfBrick& brick, float ux, float uy, float uz) noexcept {
  const int ix = std::clamp(static_cast<int>(std::floor(ux)), 0, kHeroBrickInterior - 1);
  const int iy = std::clamp(static_cast<int>(std::floor(uy)), 0, kHeroBrickInterior - 1);
  const int iz = std::clamp(static_cast<int>(std::floor(uz)), 0, kHeroBrickInterior - 1);
  float wx[4], wy[4], wz[4];
  cubic_bspline_weights(clamp01f(ux - static_cast<float>(ix)), wx);
  cubic_bspline_weights(clamp01f(uy - static_cast<float>(iy)), wy);
  cubic_bspline_weights(clamp01f(uz - static_cast<float>(iz)), wz);
  const float* c = brick.coeffs.data(); constexpr int P = kHeroBrickPadded, P2 = P * P;
  float acc = 0.0f;
  for (int dz = 0; dz < 4; ++dz) {
    float sy = 0.0f; const int zo = (iz + dz) * P2;
    for (int dy = 0; dy < 4; ++dy) {
      const int yzo = zo + (iy + dy) * P + ix;
      sy += wy[dy] * (wx[0] * c[yzo] + wx[1] * c[yzo + 1] + wx[2] * c[yzo + 2] + wx[3] * c[yzo + 3]);
    }
    acc += wz[dz] * sy;
  }
  return acc;
}
inline float eval_hero_brick_sdf_and_grad(const ImplicitHeroSdfBrick& brick, float ux, float uy, float uz, float inv_vs, V3f& out_grad) noexcept {
  const int ix = std::clamp(static_cast<int>(std::floor(ux)), 0, kHeroBrickInterior - 1);
  const int iy = std::clamp(static_cast<int>(std::floor(uy)), 0, kHeroBrickInterior - 1);
  const int iz = std::clamp(static_cast<int>(std::floor(uz)), 0, kHeroBrickInterior - 1);
  const float fx = clamp01f(ux - static_cast<float>(ix)), fy = clamp01f(uy - static_cast<float>(iy)), fz = clamp01f(uz - static_cast<float>(iz));
  float wx[4], wy[4], wz[4], dxw[4], dyw[4], dzw[4];
  cubic_bspline_weights(fx, wx); cubic_bspline_weights(fy, wy); cubic_bspline_weights(fz, wz);
  cubic_bspline_derivs(fx, dxw); cubic_bspline_derivs(fy, dyw); cubic_bspline_derivs(fz, dzw);
  const float* c = brick.coeffs.data(); constexpr int P = kHeroBrickPadded, P2 = P * P;
  float val = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
  for (int dz = 0; dz < 4; ++dz) {
    float sv = 0.0f, sgx = 0.0f, sgy = 0.0f; const int zo = (iz + dz) * P2;
    for (int dy = 0; dy < 4; ++dy) {
      const int yzo = zo + (iy + dy) * P + ix;
      const float c0 = c[yzo], c1 = c[yzo + 1], c2 = c[yzo + 2], c3 = c[yzo + 3];
      const float rx = wx[0] * c0 + wx[1] * c1 + wx[2] * c2 + wx[3] * c3;
      const float drx = dxw[0] * c0 + dxw[1] * c1 + dxw[2] * c2 + dxw[3] * c3;
      sv += wy[dy] * rx; sgx += wy[dy] * drx; sgy += dyw[dy] * rx;
    }
    val += wz[dz] * sv; gx += wz[dz] * sgx; gy += wz[dz] * sgy; gz += dzw[dz] * sv;
  }
  out_grad = {gx * inv_vs, gy * inv_vs, gz * inv_vs}; return val;
}
inline uint8_t hero_uv_tile(float u, float v) noexcept {
  if (v >= 0.666f && v <= 0.820f && (u <= 0.220f || u >= 0.780f)) {
    if (u <= 0.220f) return (v <= 0.743f) ? 1u : 2u;
    if (v <= 0.743f) return 3u;
    return (u <= 0.889f) ? 4u : 5u;
  }
  return 0u;
}
inline void sample_hero_brick_attr_trilinear(
    const ImplicitHeroSdfBrick& brick, float ux, float uy, float uz,
    float& out_u, float& out_v, float& out_ao, uint8_t& out_mat, uint8_t& out_flags) noexcept {
  const int ix = std::clamp(static_cast<int>(std::floor(ux)), 0, kHeroBrickInterior - 1);
  const int iy = std::clamp(static_cast<int>(std::floor(uy)), 0, kHeroBrickInterior - 1);
  const int iz = std::clamp(static_cast<int>(std::floor(uz)), 0, kHeroBrickInterior - 1);
  const float tx = clamp01f(ux - static_cast<float>(ix)), ty = clamp01f(uy - static_cast<float>(iy)), tz = clamp01f(uz - static_cast<float>(iz));
  const int nix = std::clamp(static_cast<int>(std::lround(ux)), 0, kHeroBrickAttrSide - 1);
  const int niy = std::clamp(static_cast<int>(std::lround(uy)), 0, kHeroBrickAttrSide - 1);
  const int niz = std::clamp(static_cast<int>(std::lround(uz)), 0, kHeroBrickAttrSide - 1);
  constexpr int S = kHeroBrickAttrSide, S2 = S * S;
  const ImplicitHeroVoxelAttr& ref = brick.attrs[static_cast<size_t>(niz * S2 + niy * S + nix)];
  out_mat = ref.mat_id; out_flags = ref.flags;
  constexpr float kInv65535 = 1.0f / 65535.0f, kInv255 = 1.0f / 255.0f;
  const float ref_u = static_cast<float>(ref.u16) * kInv65535, ref_v = static_cast<float>(ref.v16) * kInv65535;
  const uint8_t ref_tile = hero_uv_tile(ref_u, ref_v);
  const bool ref_uv_ok = ((ref.flags & 1u) != 0u);
  float u_acc = 0.0f, v_acc = 0.0f, uv_wsum = 0.0f, ao_acc = 0.0f, ao_wsum = 0.0f;
  for (int dz = 0; dz < 2; ++dz) {
    const float wz = (dz == 0) ? (1.0f - tz) : tz;
    for (int dy = 0; dy < 2; ++dy) {
      const float wyz = wz * ((dy == 0) ? (1.0f - ty) : ty);
      for (int dx = 0; dx < 2; ++dx) {
        const float w = wyz * ((dx == 0) ? (1.0f - tx) : tx);
        const ImplicitHeroVoxelAttr& a = brick.attrs[static_cast<size_t>((iz + dz) * S2 + (iy + dy) * S + (ix + dx))];
        if (a.mat_id == ref.mat_id) { ao_acc += static_cast<float>(a.ao8) * kInv255 * w; ao_wsum += w; }
        if (ref_uv_ok && ((a.flags & 1u) != 0u) && a.mat_id == ref.mat_id) {
          const float cu = static_cast<float>(a.u16) * kInv65535, cv = static_cast<float>(a.v16) * kInv65535;
          if (hero_uv_tile(cu, cv) == ref_tile && std::fabs(cu - ref_u) < 0.09f && std::fabs(cv - ref_v) < 0.06f) {
            u_acc += cu * w; v_acc += cv * w; uv_wsum += w;
          }
        }
      }
    }
  }
  out_ao = (ao_wsum > 1e-4f) ? (ao_acc / ao_wsum) : (static_cast<float>(ref.ao8) * kInv255);
  out_u = (ref_uv_ok && uv_wsum > 1e-4f) ? (u_acc / uv_wsum) : ref_u;
  out_v = (ref_uv_ok && uv_wsum > 1e-4f) ? (v_acc / uv_wsum) : ref_v;
}
inline float eval_hero_grid_sdf(
    const ImplicitHeroSdfGrid& g, V3f p, ImplicitHeroLayerId layer_id,
    ImplicitHeroEvalResult* out_detail, bool need_grad_and_attr) noexcept {
  if (!g.valid()) return 1e6f;
  const float d_box = sd_aabb(p, to_v3f(g.bmin()), to_v3f(g.bmax()));
  if (d_box > 0.0f) return d_box + g.voxel_size * 0.5f;
  const float inv_vs = 1.0f / g.voxel_size;
  const float gx = (p.x - g.origin[0]) * inv_vs, gy = (p.y - g.origin[1]) * inv_vs, gz = (p.z - g.origin[2]) * inv_vs;
  const float fbx = gx * 0.125f, fby = gy * 0.125f, fbz = gz * 0.125f;
  const int bx = std::clamp(static_cast<int>(std::floor(fbx)), 0, g.nbx - 1);
  const int by = std::clamp(static_cast<int>(std::floor(fby)), 0, g.nby - 1);
  const int bz = std::clamp(static_cast<int>(std::floor(fbz)), 0, g.nbz - 1);
  const int32_t bi = g.brick_indices[static_cast<size_t>((bz * g.nby + by) * g.nbx + bx)];
  if (bi >= 0) {
    const float ux = gx - static_cast<float>(bx * kHeroBrickInterior), uy = gy - static_cast<float>(by * kHeroBrickInterior), uz = gz - static_cast<float>(bz * kHeroBrickInterior);
    const ImplicitHeroSdfBrick& br = g.bricks[static_cast<size_t>(bi)];
    if (!need_grad_and_attr || out_detail == nullptr) return eval_hero_brick_sdf_fast(br, ux, uy, uz);
    V3f gr{}; const float d = eval_hero_brick_sdf_and_grad(br, ux, uy, uz, inv_vs, gr);
    out_detail->distance = d; out_detail->grad = to_arr3f(gr); out_detail->layer = layer_id;
    sample_hero_brick_attr_trilinear(br, ux, uy, uz, out_detail->u_uv, out_detail->v_uv, out_detail->ao, out_detail->mat_id, out_detail->flags);
    return d;
  }
  const int cx = g.nbx + 1, cy = g.nby + 1;
  const float tx = clamp01f(fbx - static_cast<float>(bx)), ty = clamp01f(fby - static_cast<float>(by)), tz = clamp01f(fbz - static_cast<float>(bz));
  auto cv = [&](int x, int y, int z) noexcept { return g.coarse_corner_sdf[static_cast<size_t>((z * cy + y) * cx + x)]; };
  const float dc = mixf(mixf(mixf(cv(bx, by, bz), cv(bx + 1, by, bz), tx), mixf(cv(bx, by + 1, bz), cv(bx + 1, by + 1, bz), tx), ty),
                        mixf(mixf(cv(bx, by, bz + 1), cv(bx + 1, by, bz + 1), tx), mixf(cv(bx, by + 1, bz + 1), cv(bx + 1, by + 1, bz + 1), tx), ty), tz);
  const float smag = std::max(g.voxel_size * 1.35f, std::fabs(dc) - g.voxel_size * 4.2f);
  const float dres = (dc >= 0.0f) ? smag : (0.0f - smag);
  if (need_grad_and_attr && out_detail != nullptr) { out_detail->distance = dres; out_detail->layer = layer_id; }
  return dres;
}

// ---------------------------------------------------------------------------
// Temporary 8-Bin SAH Parallel BVH Builder (Destroyed Before Return -> 0 Tris!)
// ---------------------------------------------------------------------------

struct Aabb3 {
  V3f mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
  void grow(V3f p) noexcept { mn = v3_min(mn, p); mx = v3_max(mx, p); }
  void grow(const Aabb3& b) noexcept { mn = v3_min(mn, b.mn); mx = v3_max(mx, b.mx); }
  float half_area() const noexcept {
    const V3f e = v3_sub(mx, mn);
    return (e.x < 0.0f || e.y < 0.0f || e.z < 0.0f) ? 0.0f : (e.x * e.y + e.y * e.z + e.z * e.x);
  }
};
struct SahBin3 { Aabb3 bounds{}; uint32_t count = 0u; };

template <typename NodeT>
bool sah_split_node(std::vector<NodeT>& nodes, std::vector<uint32_t>& indices,
                    const std::vector<V3f>& centroids, const std::vector<Aabb3>& aabbs,
                    uint32_t ni, uint32_t& out_l, uint32_t& out_r) {
  NodeT& nd = nodes[ni];
  Aabb3 nb{}, cb{};
  for (uint32_t i = 0u; i < nd.count; ++i) { const uint32_t id = indices[nd.left_first + i]; nb.grow(aabbs[id]); cb.grow(centroids[id]); }
  nd.bmin = to_arr3f(nb.mn); nd.bmax = to_arr3f(nb.mx);
  if (nd.count <= 4u) return false;
  constexpr int kBins = 8;
  float best_cost = nb.half_area() * static_cast<float>(nd.count), best_split = 0.0f;
  int best_axis = -1;
  const float cmin[3] = {cb.mn.x, cb.mn.y, cb.mn.z}, cmax[3] = {cb.mx.x, cb.mx.y, cb.mx.z};
  for (int ax = 0; ax < 3; ++ax) {
    const float span = cmax[ax] - cmin[ax];
    if (span < 1e-6f) continue;
    SahBin3 bins[kBins]{}; const float sc = static_cast<float>(kBins) / span;
    for (uint32_t i = 0u; i < nd.count; ++i) {
      const uint32_t id = indices[nd.left_first + i]; const V3f c = centroids[id];
      const float cv = (ax == 0) ? c.x : ((ax == 1) ? c.y : c.z);
      const int bi = std::clamp(static_cast<int>((cv - cmin[ax]) * sc), 0, kBins - 1);
      bins[bi].bounds.grow(aabbs[id]); ++bins[bi].count;
    }
    float la[kBins - 1]{}; uint32_t lc[kBins - 1]{}; Aabb3 lb{}; uint32_t ls = 0u;
    for (int i = 0; i < kBins - 1; ++i) { ls += bins[i].count; lb.grow(bins[i].bounds); lc[i] = ls; la[i] = lb.half_area(); }
    Aabb3 rb{}; uint32_t rs = 0u;
    for (int i = kBins - 1; i >= 1; --i) {
      rs += bins[i].count; rb.grow(bins[i].bounds);
      if (lc[i - 1] == 0u || rs == 0u) continue;
      const float cost = 0.5f * nb.half_area() + la[i - 1] * static_cast<float>(lc[i - 1]) + rb.half_area() * static_cast<float>(rs);
      if (cost < best_cost) { best_cost = cost; best_axis = ax; best_split = cmin[ax] + span * (static_cast<float>(i) / static_cast<float>(kBins)); }
    }
  }
  if (best_axis < 0) return false;
  uint32_t i = nd.left_first, j = nd.left_first + nd.count - 1u;
  while (i <= j) {
    const V3f c = centroids[indices[i]];
    const float cv = (best_axis == 0) ? c.x : ((best_axis == 1) ? c.y : c.z);
    if (cv < best_split) { ++i; } else { std::swap(indices[i], indices[j]); if (j == 0u) break; --j; }
  }
  const uint32_t lcnt = i - nd.left_first;
  if (lcnt == 0u || lcnt == nd.count) return false;
  const uint32_t first0 = nd.left_first, cnt0 = nd.count, li = static_cast<uint32_t>(nodes.size()), ri = li + 1u;
  nodes.emplace_back(); nodes.emplace_back();
  nodes[li].left_first = first0; nodes[li].count = lcnt;
  nodes[ri].left_first = i;      nodes[ri].count = cnt0 - lcnt;
  nodes[ni].left_first = li;     nodes[ni].count = 0u;
  out_l = li; out_r = ri; return true;
}

template <typename NodeT>
void sah_build_rec(std::vector<NodeT>& nodes, std::vector<uint32_t>& indices,
                   const std::vector<V3f>& centroids, const std::vector<Aabb3>& aabbs, uint32_t ni) {
  uint32_t li = 0u, ri = 0u;
  if (!sah_split_node(nodes, indices, centroids, aabbs, ni, li, ri)) return;
  sah_build_rec(nodes, indices, centroids, aabbs, li); sah_build_rec(nodes, indices, centroids, aabbs, ri);
}

template <typename NodeT, typename GetBoundsFn>
void build_sah_bvh_parallel(size_t n, std::vector<uint32_t>& indices, std::vector<NodeT>& nodes, GetBoundsFn&& get_bounds) {
  nodes.clear(); indices.clear();
  if (n == 0u) return;
  indices.resize(n); std::iota(indices.begin(), indices.end(), 0u);
  std::vector<V3f> centroids(n); std::vector<Aabb3> aabbs(n);
  bs::parallel_for_range(0u, n, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) { Aabb3 bx{}; get_bounds(i, bx.mn, bx.mx); aabbs[i] = bx; centroids[i] = v3_scale(v3_add(bx.mn, bx.mx), 0.5f); }
  }, 1024u);
  nodes.reserve(n * 2u);
  NodeT root{}; root.left_first = 0u; root.count = static_cast<uint32_t>(n); nodes.push_back(root);
  const size_t n_threads = bs::default_num_threads();
  if (n_threads <= 1u || n < 4096u) { sah_build_rec(nodes, indices, centroids, aabbs, 0u); return; }
  const size_t target_f = std::clamp<size_t>(n_threads * 6u, 12u, 48u);
  std::vector<uint32_t> frontier{0u}; frontier.reserve(target_f + 2u);
  while (frontier.size() < target_f) {
    size_t bk = frontier.size(); uint32_t bc = 1024u;
    for (size_t k = 0u; k < frontier.size(); ++k) if (nodes[frontier[k]].count > bc) { bc = nodes[frontier[k]].count; bk = k; }
    if (bk == frontier.size()) break;
    uint32_t li = 0u, ri = 0u;
    if (sah_split_node(nodes, indices, centroids, aabbs, frontier[bk], li, ri)) { frontier[bk] = li; frontier.push_back(ri); }
    else { frontier.erase(frontier.begin() + static_cast<std::ptrdiff_t>(bk)); if (frontier.empty()) break; }
  }
  if (frontier.empty()) return;
  std::vector<std::vector<NodeT>> sub_trees(frontier.size());
  bs::parallel_for(0u, frontier.size(), [&](size_t k) {
    auto& loc = sub_trees[k]; const NodeT rk = nodes[frontier[k]];
    loc.reserve(static_cast<size_t>(rk.count) * 2u); loc.push_back(rk);
    sah_build_rec(loc, indices, centroids, aabbs, 0u);
  }, 1u);
  for (size_t k = 0u; k < frontier.size(); ++k) {
    const uint32_t fi = frontier[k]; const auto& sub = sub_trees[k];
    if (sub.empty()) continue;
    if (sub.size() == 1u) { nodes[fi] = sub[0]; continue; }
    const uint32_t base = static_cast<uint32_t>(nodes.size()) - 1u;
    NodeT pr = sub[0]; if (pr.count == 0u) pr.left_first += base; nodes[fi] = pr;
    for (size_t m = 1u; m < sub.size(); ++m) { NodeT nm = sub[m]; if (nm.count == 0u) nm.left_first += base; nodes.push_back(nm); }
  }
}

// ---------------------------------------------------------------------------
// Temporary Lifter Triangle Representation (NEVER stored in ImplicitHeroScene!)
// ---------------------------------------------------------------------------

struct LiftTri {
  V3f p0{}, p1{}, p2{}, fn{};
  V3f vn0{}, vn1{}, vn2{}, en01{}, en12{}, en20{}, mout01{}, mout12{}, mout20{};
  uint8_t bnd_mask = 0u, mat_id = 41u, flags = 0u;
  float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f, u2 = 0.0f, v2 = 0.0f;
  float ao0 = 0.9f, ao1 = 0.9f, ao2 = 0.9f;
  V3f bmin{}, bmax{};
};

struct ClosestTriHit {
  float d2 = 1e30f;
  V3f q{}, pseudo_n{}, bnd_mout{};
  bool on_boundary_edge = false;
  float u_b = 1.0f, v_b = 0.0f, w_b = 0.0f;
};

inline ClosestTriHit eval_closest_on_tri(const LiftTri& tr, V3f p) noexcept {
  ClosestTriHit r{};
  const V3f ab = v3_sub(tr.p1, tr.p0), ac = v3_sub(tr.p2, tr.p0), ap = v3_sub(p, tr.p0);
  const float d1 = v3_dot(ab, ap), d2 = v3_dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    r.q = tr.p0; r.d2 = v3_len2(v3_sub(p, r.q)); r.pseudo_n = tr.vn0; r.u_b = 1.0f;
    if ((tr.bnd_mask & 5u) != 0u) { r.on_boundary_edge = true; r.bnd_mout = v3_norm(v3_add(((tr.bnd_mask & 1u) != 0u) ? tr.mout01 : V3f{}, ((tr.bnd_mask & 4u) != 0u) ? tr.mout20 : V3f{}), tr.fn); }
    return r;
  }
  const V3f bp = v3_sub(p, tr.p1); const float d3 = v3_dot(ab, bp), d4 = v3_dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    r.q = tr.p1; r.d2 = v3_len2(v3_sub(p, r.q)); r.pseudo_n = tr.vn1; r.u_b = 0.0f; r.v_b = 1.0f;
    if ((tr.bnd_mask & 3u) != 0u) { r.on_boundary_edge = true; r.bnd_mout = v3_norm(v3_add(((tr.bnd_mask & 1u) != 0u) ? tr.mout01 : V3f{}, ((tr.bnd_mask & 2u) != 0u) ? tr.mout12 : V3f{}), tr.fn); }
    return r;
  }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3);
    r.q = v3_add(tr.p0, v3_scale(ab, v)); r.d2 = v3_len2(v3_sub(p, r.q)); r.pseudo_n = tr.en01;
    r.on_boundary_edge = ((tr.bnd_mask & 1u) != 0u); r.bnd_mout = tr.mout01; r.u_b = 1.0f - v; r.v_b = v; return r;
  }
  const V3f cp = v3_sub(p, tr.p2); const float d5 = v3_dot(ab, cp), d6 = v3_dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    r.q = tr.p2; r.d2 = v3_len2(v3_sub(p, r.q)); r.pseudo_n = tr.vn2; r.u_b = 0.0f; r.w_b = 1.0f;
    if ((tr.bnd_mask & 6u) != 0u) { r.on_boundary_edge = true; r.bnd_mout = v3_norm(v3_add(((tr.bnd_mask & 2u) != 0u) ? tr.mout12 : V3f{}, ((tr.bnd_mask & 4u) != 0u) ? tr.mout20 : V3f{}), tr.fn); }
    return r;
  }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6);
    r.q = v3_add(tr.p0, v3_scale(ac, w)); r.d2 = v3_len2(v3_sub(p, r.q)); r.pseudo_n = tr.en20;
    r.on_boundary_edge = ((tr.bnd_mask & 4u) != 0u); r.bnd_mout = tr.mout20; r.u_b = 1.0f - w; r.w_b = w; return r;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    r.q = v3_add(tr.p1, v3_scale(v3_sub(tr.p2, tr.p1), w)); r.d2 = v3_len2(v3_sub(p, r.q)); r.pseudo_n = tr.en12;
    r.on_boundary_edge = ((tr.bnd_mask & 2u) != 0u); r.bnd_mout = tr.mout12; r.u_b = 0.0f; r.v_b = 1.0f - w; r.w_b = w; return r;
  }
  const float inv = 1.0f / std::max(1e-12f, va + vb + vc), v = vb * inv, w = vc * inv;
  r.q = v3_add(tr.p0, v3_add(v3_scale(ab, v), v3_scale(ac, w)));
  r.d2 = v3_len2(v3_sub(p, r.q)); r.pseudo_n = tr.fn; r.u_b = 1.0f - v - w; r.v_b = v; r.w_b = w; return r;
}

inline uint64_t pack_edge_key(uint32_t a, uint32_t b) noexcept {
  return (static_cast<uint64_t>(std::min(a, b)) << 32u) | static_cast<uint64_t>(std::max(a, b));
}

inline ImplicitHeroVoxelAttr encode_voxel_attr(const LiftTri& tr, const ClosestTriHit& h) noexcept {
  ImplicitHeroVoxelAttr out{};
  const float u = clamp01f(tr.u0 * h.u_b + tr.u1 * h.v_b + tr.u2 * h.w_b);
  const float v = clamp01f(tr.v0 * h.u_b + tr.v1 * h.v_b + tr.v2 * h.w_b);
  const float ao = clamp01f(tr.ao0 * h.u_b + tr.ao1 * h.v_b + tr.ao2 * h.w_b);
  out.u16 = static_cast<uint16_t>(std::clamp(std::lround(u * 65535.0f), 0L, 65535L));
  out.v16 = static_cast<uint16_t>(std::clamp(std::lround(v * 65535.0f), 0L, 65535L));
  out.mat_id = tr.mat_id;
  out.ao8 = static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 0L, 255L));
  out.flags = tr.flags;
  return out;
}

inline float signed_dist_from_hit(const LiftTri& tr, const ClosestTriHit& h, V3f p) noexcept {
  const float dist = std::sqrt(std::max(0.0f, h.d2));
  const V3f diff = v3_sub(p, h.q);
  // Open-aperture guard (eyelids, nostrils): points extending past open boundary edges stay positive air!
  if (h.on_boundary_edge && v3_dot(diff, h.bnd_mout) > 0.0f && v3_dot(diff, tr.fn) > (0.0f - 0.65f) * dist) {
    return dist;
  }
  return ((v3_dot(diff, h.pseudo_n) >= 0.0f) ? 1.0f : -1.0f) * dist;
}

inline uint64_t pack_pos_key(V3f p) noexcept {
  // 0.05 mm spatial quantizer welds watertight shared Torso/Limb seam vertices cleanly
  const int64_t qx = std::clamp<int64_t>(std::llround(p.x * 20000.0f) + 524288LL, 0LL, 1048575LL);
  const int64_t qy = std::clamp<int64_t>(std::llround(p.y * 20000.0f) + 524288LL, 0LL, 1048575LL);
  const int64_t qz = std::clamp<int64_t>(std::llround(p.z * 20000.0f) + 524288LL, 0LL, 1048575LL);
  return (static_cast<uint64_t>(qx) << 40u) | (static_cast<uint64_t>(qy) << 20u) | static_cast<uint64_t>(qz);
}
struct PosEdgeKey {
  uint64_t lo = 0u, hi = 0u;
  bool operator==(const PosEdgeKey& o) const noexcept { return lo == o.lo && hi == o.hi; }
};
struct PosEdgeHash {
  size_t operator()(const PosEdgeKey& k) const noexcept {
    return static_cast<size_t>(k.lo * 11400714819323198485ULL ^ (k.hi * 14029467366897019727ULL >> 13u));
  }
};

// Merge co-welded skin parts (Skin_IntegumentTorso + Skin_IntegumentLimbs) with 3x3x3 open-seam
// welding (<= 1.8 mm) and unified 3D normals/AO while preserving distinct UV tiles (0 armpit cracks!).
bs::anatomy::ProceduralBoneMesh merge_welded_parts_temp(const std::vector<const bs::anatomy::ProceduralBoneMesh*>& parts) {
  bs::anatomy::ProceduralBoneMesh out{};
  if (parts.empty()) return out;
  out.name = parts[0]->name; out.material = parts[0]->material;
  bool any_uv = false;
  for (const auto* part : parts) {
    if (part && part->vertex_uv.size() == (part->positions.size() / 3u) * 2u && !part->vertex_uv.empty()) any_uv = true;
  }
  struct PosRec { V3f p{}, n_sum{}; float ao_sum = 0.0f; uint32_t cnt = 0u, head = UINT32_MAX, pmask = 0u; };
  std::unordered_map<uint64_t, PosRec> pmap;
  std::vector<uint32_t> next_dup;
  std::vector<uint64_t> out_pk;
  for (size_t pi = 0u; pi < parts.size(); ++pi) {
    const auto* part = parts[pi];
    if (!part || part->positions.empty() || part->indices.empty()) continue;
    const size_t nv = part->positions.size() / 3u, nt = part->indices.size() / 3u;
    const bool has_n = (part->normals.size() == nv * 3u), has_ao = (part->vertex_ao.size() == nv);
    const bool has_vm = (part->vertex_material.size() == nv), has_uv = (part->vertex_uv.size() == nv * 2u);
    const uint8_t def_m = static_cast<uint8_t>(part->material);
    const uint32_t pbit = 1u << std::min<size_t>(pi, 30u);
    std::vector<uint32_t> remap(nv, 0u);
    for (size_t i = 0u; i < nv; ++i) {
      const V3f p{part->positions[i * 3u], part->positions[i * 3u + 1u], part->positions[i * 3u + 2u]};
      const V3f n = has_n ? v3_norm({part->normals[i * 3u], part->normals[i * 3u + 1u], part->normals[i * 3u + 2u]}) : V3f{0, 1, 0};
      const float vu = has_uv ? part->vertex_uv[i * 2u] : 0.0f, vv = has_uv ? part->vertex_uv[i * 2u + 1u] : 0.0f;
      const uint8_t vm = has_vm ? part->vertex_material[i] : def_m;
      const uint64_t k = pack_pos_key(p);
      PosRec& rec = pmap[k];
      if (rec.cnt == 0u) rec.p = p;
      rec.n_sum = v3_add(rec.n_sum, n); rec.ao_sum += (has_ao ? static_cast<float>(part->vertex_ao[i]) : 230.0f);
      ++rec.cnt; rec.pmask |= pbit;
      uint32_t match = UINT32_MAX;
      for (uint32_t cur = rec.head; cur != UINT32_MAX; cur = next_dup[cur]) {
        if (out.vertex_material[cur] != vm) continue;
        if (!any_uv || (std::fabs(out.vertex_uv[cur * 2u] - vu) < 0.025f && std::fabs(out.vertex_uv[cur * 2u + 1u] - vv) < 0.015f)) { match = cur; break; }
      }
      if (match == UINT32_MAX) {
        const uint32_t nid = static_cast<uint32_t>(out.positions.size() / 3u);
        remap[i] = nid; out_pk.push_back(k); next_dup.push_back(rec.head); rec.head = nid;
        out.positions.insert(out.positions.end(), {p.x, p.y, p.z});
        out.vertex_material.push_back(vm);
        if (any_uv) { out.vertex_uv.push_back(vu); out.vertex_uv.push_back(vv); }
      } else { remap[i] = match; }
    }
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t ia = part->indices[t * 3u], ib = part->indices[t * 3u + 1u], ic = part->indices[t * 3u + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const uint32_t ra = remap[ia], rb = remap[ib], rc = remap[ic];
      if (ra == rb || rb == rc || rc == ra) continue;
      out.indices.insert(out.indices.end(), {ra, rb, rc});
    }
  }
  if (parts.size() >= 2u && !out.indices.empty()) {
    auto pe_k = [](uint64_t a, uint64_t b) noexcept -> PosEdgeKey { return (a <= b) ? PosEdgeKey{a, b} : PosEdgeKey{b, a}; };
    std::unordered_map<PosEdgeKey, uint32_t, PosEdgeHash> ecnt; ecnt.reserve(out.indices.size());
    for (size_t t = 0u; t + 2u < out.indices.size(); t += 3u) {
      const uint64_t ka = out_pk[out.indices[t]], kb = out_pk[out.indices[t + 1u]], kc = out_pk[out.indices[t + 2u]];
      if (ka != kb) ++ecnt[pe_k(ka, kb)];
      if (kb != kc) ++ecnt[pe_k(kb, kc)];
      if (kc != ka) ++ecnt[pe_k(kc, ka)];
    }
    std::unordered_map<uint64_t, uint8_t> is_open;
    for (const auto& kv : ecnt) if (kv.second == 1u) { is_open[kv.first.lo] = 1u; is_open[kv.first.hi] = 1u; }
    auto ckey = [](int cx, int cy, int cz) noexcept -> uint64_t {
      return (static_cast<uint64_t>(static_cast<int64_t>(cx) + 32768) << 32u) |
             (static_cast<uint64_t>(static_cast<int64_t>(cy) + 32768) << 16u) |
             static_cast<uint64_t>(static_cast<int64_t>(cz) + 32768);
    };
    std::unordered_map<uint64_t, std::vector<uint64_t>> tor_grid;
    for (const auto& kv : is_open) {
      const PosRec& r = pmap[kv.first];
      if ((r.pmask & 1u) != 0u) tor_grid[ckey(static_cast<int>(std::floor(r.p.x * 500.0f)), static_cast<int>(std::floor(r.p.y * 500.0f)), static_cast<int>(std::floor(r.p.z * 500.0f)))].push_back(kv.first);
    }
    std::unordered_map<uint64_t, uint64_t> lmb_to_tor;
    struct SnapAcc { V3f p_sum{}, n_sum{}; float ao_sum = 0.0f; uint32_t w_cnt = 0u, n_cnt = 0u; };
    std::unordered_map<uint64_t, SnapAcc> snaps;
    for (const auto& kv : is_open) {
      const PosRec& r = pmap[kv.first];
      if ((r.pmask & 1u) != 0u || r.pmask == 0u) continue;
      const int cx = static_cast<int>(std::floor(r.p.x * 500.0f)), cy = static_cast<int>(std::floor(r.p.y * 500.0f)), cz = static_cast<int>(std::floor(r.p.z * 500.0f));
      float bd2 = 0.0018f * 0.0018f; uint64_t best_k = 0u; bool found = false;
      for (int dz = -1; dz <= 1; ++dz) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        const auto it = tor_grid.find(ckey(cx + dx, cy + dy, cz + dz));
        if (it == tor_grid.end()) continue;
        for (uint64_t tk : it->second) {
          const float d2 = v3_len2(v3_sub(pmap[tk].p, r.p));
          if (d2 < bd2) { bd2 = d2; best_k = tk; found = true; }
        }
      }
      if (found) {
        lmb_to_tor[kv.first] = best_k;
        SnapAcc& sa = snaps[best_k];
        if (sa.w_cnt == 0u) { const PosRec& tr = pmap[best_k]; sa.p_sum = tr.p; sa.n_sum = tr.n_sum; sa.ao_sum = tr.ao_sum; sa.w_cnt = 1u; sa.n_cnt = tr.cnt; }
        sa.p_sum = v3_add(sa.p_sum, r.p); sa.n_sum = v3_add(sa.n_sum, r.n_sum); sa.ao_sum += r.ao_sum; ++sa.w_cnt; sa.n_cnt += r.cnt;
      }
    }
    for (auto& kv : snaps) {
      PosRec& tr = pmap[kv.first];
      tr.p = v3_scale(kv.second.p_sum, 1.0f / static_cast<float>(kv.second.w_cnt));
      tr.n_sum = kv.second.n_sum; tr.ao_sum = kv.second.ao_sum; tr.cnt = kv.second.n_cnt;
    }
    for (size_t i = 0u; i < out_pk.size(); ++i) {
      const auto it = lmb_to_tor.find(out_pk[i]);
      if (it != lmb_to_tor.end()) out_pk[i] = it->second;
      if (snaps.find(out_pk[i]) != snaps.end()) {
        const V3f sp = pmap[out_pk[i]].p;
        out.positions[i * 3u] = sp.x; out.positions[i * 3u + 1u] = sp.y; out.positions[i * 3u + 2u] = sp.z;
      }
    }
  }
  const size_t nv_out = out.positions.size() / 3u;
  out.normals.resize(nv_out * 3u); out.vertex_ao.resize(nv_out);
  for (size_t i = 0u; i < nv_out; ++i) {
    const PosRec& rec = pmap[out_pk[i]]; const V3f nn = v3_norm(rec.n_sum);
    out.normals[i * 3u] = nn.x; out.normals[i * 3u + 1u] = nn.y; out.normals[i * 3u + 2u] = nn.z;
    out.vertex_ao[i] = static_cast<uint8_t>(std::clamp(std::lround(rec.ao_sum / static_cast<float>(std::max(1u, rec.cnt))), 0L, 255L));
  }
  return out;
}

bs::anatomy::ProceduralBoneMesh subdivide_part_pn_4x_temp(const bs::anatomy::ProceduralBoneMesh& src) {
  bs::anatomy::ProceduralBoneMesh out = src;
  const size_t nv0 = src.positions.size() / 3u, nt0 = src.indices.size() / 3u;
  if (nv0 < 3u || nt0 == 0u) return out;
  const bool has_n = (src.normals.size() == nv0 * 3u), has_ao = (src.vertex_ao.size() == nv0);
  const bool has_vm = (src.vertex_material.size() == nv0), has_uv = (src.vertex_uv.size() == nv0 * 2u);
  std::unordered_map<uint64_t, uint32_t> emid; emid.reserve(nt0 * 2u);
  auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
    const uint64_t key = pack_edge_key(a, b); const auto it = emid.find(key);
    if (it != emid.end()) return it->second;
    const uint32_t m = static_cast<uint32_t>(out.positions.size() / 3u); emid.emplace(key, m);
    const V3f pa{out.positions[a * 3u], out.positions[a * 3u + 1u], out.positions[a * 3u + 2u]};
    const V3f pb{out.positions[b * 3u], out.positions[b * 3u + 1u], out.positions[b * 3u + 2u]};
    V3f pm = v3_scale(v3_add(pa, pb), 0.5f);
    if (has_n) {
      const V3f na = v3_norm({out.normals[a * 3u], out.normals[a * 3u + 1u], out.normals[a * 3u + 2u]});
      const V3f nb = v3_norm({out.normals[b * 3u], out.normals[b * 3u + 1u], out.normals[b * 3u + 2u]});
      const float sw = clamp01f((v3_dot(na, nb) - 0.30f) / 0.42f);
      if (sw > 0.01f) {
        const V3f d = v3_sub(pb, pa); const float el = v3_len(d);
        V3f off = v3_scale(v3_sub(v3_scale(na, v3_dot(d, na)), v3_scale(nb, v3_dot(d, nb))), (0.0f - 0.125f) * sw);
        const float ol = v3_len(off), omax = el * 0.10f;
        if (ol > omax && ol > 1e-8f) off = v3_scale(off, omax / ol);
        pm = v3_add(pm, off);
      }
      const V3f nm = v3_norm(v3_add(na, nb)); out.normals.insert(out.normals.end(), {nm.x, nm.y, nm.z});
    }
    out.positions.insert(out.positions.end(), {pm.x, pm.y, pm.z});
    if (has_ao) out.vertex_ao.push_back(static_cast<uint8_t>((static_cast<int>(out.vertex_ao[a]) + static_cast<int>(out.vertex_ao[b])) / 2));
    if (has_vm) out.vertex_material.push_back(out.vertex_material[a]);
    if (has_uv) {
      const float ua = out.vertex_uv[a * 2u], va = out.vertex_uv[a * 2u + 1u], ub = out.vertex_uv[b * 2u], vb = out.vertex_uv[b * 2u + 1u];
      const bool same_t = (hero_uv_tile(ua, va) == hero_uv_tile(ub, vb) && std::fabs(ua - ub) < 0.08f && std::fabs(va - vb) < 0.05f);
      out.vertex_uv.push_back(same_t ? (0.5f * (ua + ub)) : ua); out.vertex_uv.push_back(same_t ? (0.5f * (va + vb)) : va);
    }
    return m;
  };
  std::vector<uint32_t> nidx; nidx.reserve(nt0 * 12u);
  for (size_t t = 0u; t < nt0; ++t) {
    const uint32_t a = src.indices[t * 3u], b = src.indices[t * 3u + 1u], c = src.indices[t * 3u + 2u];
    if (a >= nv0 || b >= nv0 || c >= nv0) continue;
    const uint32_t mab = get_mid(a, b), mbc = get_mid(b, c), mca = get_mid(c, a);
    nidx.insert(nidx.end(), {a, mab, mca, mab, b, mbc, mca, mbc, c, mab, mbc, mca});
  }
  out.indices.swap(nidx); return out;
}

bs::anatomy::ProceduralBoneMesh fair_garment_bust_apex_temp(const bs::anatomy::ProceduralBoneMesh& src) {
  bs::anatomy::ProceduralBoneMesh out = src;
  const size_t nv = out.positions.size() / 3u, nt = out.indices.size() / 3u;
  if (nv < 64u || nt == 0u || out.normals.size() != nv * 3u) return out;
  float ymn = 1e9f, ymx = -1e9f, zmn = 1e9f, zmx = -1e9f;
  for (size_t i = 0u; i < nv; ++i) { ymn = std::min(ymn, out.positions[i * 3u + 1u]); ymx = std::max(ymx, out.positions[i * 3u + 1u]); zmn = std::min(zmn, out.positions[i * 3u + 2u]); zmx = std::max(zmx, out.positions[i * 3u + 2u]); }
  const float ys = ymx - ymn; if (ys < 0.35f) return out;
  const float y_lo = ymn + 0.54f * ys, y_hi = ymn + 0.82f * ys, z_mid = 0.5f * (zmn + zmx);
  std::vector<std::vector<uint32_t>> adj(nv); std::unordered_map<uint64_t, uint32_t> ecnt; ecnt.reserve(nt * 2u);
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = out.indices[t * 3u], b = out.indices[t * 3u + 1u], c = out.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    adj[a].insert(adj[a].end(), {b, c}); adj[b].insert(adj[b].end(), {a, c}); adj[c].insert(adj[c].end(), {a, b});
    ++ecnt[pack_edge_key(a, b)]; ++ecnt[pack_edge_key(b, c)]; ++ecnt[pack_edge_key(c, a)];
  }
  std::vector<uint8_t> is_bnd(nv, 0u);
  for (const auto& kv : ecnt) if (kv.second == 1u) { is_bnd[static_cast<uint32_t>(kv.first >> 32u)] = 1u; is_bnd[static_cast<uint32_t>(kv.first & 0xFFFFFFFFu)] = 1u; }
  for (int it = 0; it < 36; ++it) {
    std::vector<float> nxt = out.positions;
    for (size_t i = 0u; i < nv; ++i) {
      if (is_bnd[i] || adj[i].empty()) continue;
      const V3f p{out.positions[i * 3u], out.positions[i * 3u + 1u], out.positions[i * 3u + 2u]};
      const V3f p0{src.positions[i * 3u], src.positions[i * 3u + 1u], src.positions[i * 3u + 2u]};
      const V3f n{out.normals[i * 3u], out.normals[i * 3u + 1u], out.normals[i * 3u + 2u]};
      const float ax = std::fabs(p.x);
      if (n.z < 0.22f || p.z < z_mid + 0.032f || p.y < y_lo || p.y > y_hi || ax < 0.045f || ax > 0.128f) continue;
      V3f avg{}; for (uint32_t nb : adj[i]) avg = v3_add(avg, {out.positions[nb * 3u], out.positions[nb * 3u + 1u], out.positions[nb * 3u + 2u]});
      avg = v3_scale(avg, 1.0f / static_cast<float>(adj[i].size()));
      if (v3_dot(v3_sub(p, avg), n) <= 0.00002f) continue;
      const float wy = smoothstep_f(y_lo, y_lo + 0.022f, p.y) * (1.0f - smoothstep_f(y_hi - 0.022f, y_hi, p.y));
      const float wx = smoothstep_f(0.045f, 0.060f, ax) * (1.0f - smoothstep_f(0.114f, 0.128f, ax));
      V3f np = v3_mix(p, avg, 0.72f * wy * wx);
      const float sink = v3_dot(v3_sub(np, p0), n);
      if (sink < -0.0036f) np = v3_add(np, v3_scale(n, -0.0036f - sink));
      nxt[i * 3u] = np.x; nxt[i * 3u + 1u] = np.y; nxt[i * 3u + 2u] = np.z;
    }
    out.positions.swap(nxt);
  }
  return out;
}

struct TempLiftBvh {
  std::vector<LiftTri> tris; std::vector<uint32_t> indices; std::vector<ImplicitHeroHairBvhNode> nodes; Aabb3 bounds{};
  void add_part(const bs::anatomy::ProceduralBoneMesh& part, float outward_offset_m, bool is_garment_flag, size_t max_tris = 0u) {
    const size_t nv = part.positions.size() / 3u; size_t nt = part.indices.size() / 3u;
    if (max_tris > 0u && max_tris < nt) nt = max_tris;
    if (nv < 3u || nt == 0u) return;
    const bool has_n = (part.normals.size() == nv * 3u), has_uv = (part.vertex_uv.size() == nv * 2u);
    const bool has_ao = (part.vertex_ao.size() == nv), has_vm = (part.vertex_material.size() == nv);
    const uint8_t def_m = static_cast<uint8_t>(part.material);
    std::vector<V3f> pos(nv);
    for (size_t i = 0u; i < nv; ++i) {
      V3f p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      if (outward_offset_m != 0.0f && has_n) p = v3_add(p, v3_scale(v3_norm({part.normals[i * 3u], part.normals[i * 3u + 1u], part.normals[i * 3u + 2u]}), outward_offset_m));
      pos[i] = p;
    }
    tris.reserve(tris.size() + nt);
    for (size_t t = 0u; t < nt; ++t) {
      const uint32_t ia = part.indices[t * 3u], ib = part.indices[t * 3u + 1u], ic = part.indices[t * 3u + 2u];
      if (ia >= nv || ib >= nv || ic >= nv) continue;
      const V3f a = pos[ia], b = pos[ib], c = pos[ic];
      if (!is_finite_v3(a) || !is_finite_v3(b) || !is_finite_v3(c)) continue;
      const V3f cr = v3_cross(v3_sub(b, a), v3_sub(c, a)); const float cl = v3_len(cr); if (cl < 1e-11f) continue;
      const uint8_t mid = has_vm ? part.vertex_material[ia] : def_m;
      if (mid == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::EyeOcclusionShell)) continue;
      LiftTri lt{}; lt.p0 = a; lt.p1 = b; lt.p2 = c; lt.fn = v3_scale(cr, 1.0f / cl);
      if (has_uv) {
        lt.u0 = part.vertex_uv[ia * 2u]; lt.v0 = part.vertex_uv[ia * 2u + 1u];
        lt.u1 = part.vertex_uv[ib * 2u]; lt.v1 = part.vertex_uv[ib * 2u + 1u];
        lt.u2 = part.vertex_uv[ic * 2u]; lt.v2 = part.vertex_uv[ic * 2u + 1u];
        if ((lt.u0 + lt.v0 + lt.u1 + lt.v1 + lt.u2 + lt.v2) > 0.005f) lt.flags |= 1u;
      }
      if (is_garment_flag && mid == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ClothLayer3Accent)) lt.flags |= 2u;
      lt.ao0 = has_ao ? (static_cast<float>(part.vertex_ao[ia]) / 255.0f) : 0.90f;
      lt.ao1 = has_ao ? (static_cast<float>(part.vertex_ao[ib]) / 255.0f) : 0.90f;
      lt.ao2 = has_ao ? (static_cast<float>(part.vertex_ao[ic]) / 255.0f) : 0.90f;
      lt.mat_id = mid; lt.bmin = v3_min(a, v3_min(b, c)); lt.bmax = v3_max(a, v3_max(b, c));
      bounds.grow(lt.bmin); bounds.grow(lt.bmax); tris.push_back(lt);
    }
  }

  void build(bool cap_open_loops = false) {
    if (tris.empty()) return;
    auto pe_key = [](uint64_t a, uint64_t b) noexcept -> PosEdgeKey { return (a <= b) ? PosEdgeKey{a, b} : PosEdgeKey{b, a}; };

    // Close open neck/wrist/ankle collar loops with exact outward-oriented triangle fans (100% watertight solid!)
    if (cap_open_loops) {
      struct BndRec { uint64_t u = 0u, v = 0u; uint32_t cnt = 0u; };
      std::unordered_map<uint64_t, V3f> pos_of; pos_of.reserve(tris.size());
      std::unordered_map<PosEdgeKey, BndRec, PosEdgeHash> bmap; bmap.reserve(tris.size() * 2u);
      for (const auto& tr : tris) {
        const uint64_t k[3] = {pack_pos_key(tr.p0), pack_pos_key(tr.p1), pack_pos_key(tr.p2)};
        pos_of.emplace(k[0], tr.p0); pos_of.emplace(k[1], tr.p1); pos_of.emplace(k[2], tr.p2);
        const uint64_t e[3][2] = {{k[0], k[1]}, {k[1], k[2]}, {k[2], k[0]}};
        for (int s = 0; s < 3; ++s) if (e[s][0] != e[s][1]) { auto& r = bmap[pe_key(e[s][0], e[s][1])]; r.u = e[s][0]; r.v = e[s][1]; ++r.cnt; }
      }
      std::unordered_map<uint64_t, std::vector<size_t>> v2e; std::vector<std::pair<uint64_t, uint64_t>> open_e;
      for (const auto& kv : bmap) if (kv.second.cnt == 1u) { const size_t ei = open_e.size(); open_e.emplace_back(kv.second.u, kv.second.v); v2e[kv.second.u].push_back(ei); v2e[kv.second.v].push_back(ei); }
      std::vector<uint8_t> vis_e(open_e.size(), 0u);
      for (size_t s = 0u; s < open_e.size(); ++s) {
        if (vis_e[s]) continue;
        std::vector<size_t> comp, stk{s}; vis_e[s] = 1u;
        while (!stk.empty()) {
          const size_t cur = stk.back(); stk.pop_back(); comp.push_back(cur);
          const uint64_t ends[2] = {open_e[cur].first, open_e[cur].second};
          for (uint64_t ek : ends) for (size_t ne : v2e[ek]) if (!vis_e[ne]) { vis_e[ne] = 1u; stk.push_back(ne); }
        }
        if (comp.size() < 3u) continue;
        V3f ctr{}; for (size_t ei : comp) ctr = v3_add(ctr, pos_of[open_e[ei].first]);
        ctr = v3_scale(ctr, 1.0f / static_cast<float>(comp.size()));
        float rmax = 0.0f; for (size_t ei : comp) rmax = std::max(rmax, v3_len(v3_sub(pos_of[open_e[ei].first], ctr)));
        if (rmax > 0.085f) continue;  // Safety: only cap compact anatomical neck/wrist/ankle cuffs
        for (size_t ei : comp) {
          const V3f a = pos_of[open_e[ei].second], b = pos_of[open_e[ei].first], c = ctr, cr = v3_cross(v3_sub(b, a), v3_sub(c, a));
          const float cl = v3_len(cr); if (cl < 1e-11f) continue;
          LiftTri ct{}; ct.p0 = a; ct.p1 = b; ct.p2 = c; ct.fn = v3_scale(cr, 1.0f / cl);
          ct.ao0 = ct.ao1 = ct.ao2 = 0.90f; ct.mat_id = 41u; ct.flags = 4u;
          ct.bmin = v3_min(a, v3_min(b, c)); ct.bmax = v3_max(a, v3_max(b, c));
          bounds.grow(ct.bmin); bounds.grow(ct.bmax); tris.push_back(ct);
        }
      }
    }
    // Build spatially welded Baerentzen-Aanaes angle-weighted vertex & edge pseudonormals across ALL parts in this shell!
    std::unordered_map<uint64_t, V3f> vmap; struct EdgeRec { V3f n_sum{}; uint32_t cnt = 0u; };
    std::unordered_map<PosEdgeKey, EdgeRec, PosEdgeHash> emap; vmap.reserve(tris.size()); emap.reserve(tris.size() * 2u);
    for (const auto& tr : tris) {
      const uint64_t k0 = pack_pos_key(tr.p0), k1 = pack_pos_key(tr.p1), k2 = pack_pos_key(tr.p2);
      auto add_v = [&](uint64_t k, V3f e1, V3f e2) { V3f& vn = vmap[k]; vn = v3_add(vn, v3_scale(tr.fn, std::acos(std::clamp(v3_dot(v3_norm(e1, {1, 0, 0}), v3_norm(e2, {0, 1, 0})), -1.0f, 1.0f)))); };
      add_v(k0, v3_sub(tr.p1, tr.p0), v3_sub(tr.p2, tr.p0)); add_v(k1, v3_sub(tr.p2, tr.p1), v3_sub(tr.p0, tr.p1)); add_v(k2, v3_sub(tr.p0, tr.p2), v3_sub(tr.p1, tr.p2));
      auto acc_e = [&](uint64_t a, uint64_t b) { EdgeRec& er = emap[pe_key(a, b)]; er.n_sum = v3_add(er.n_sum, tr.fn); ++er.cnt; };
      acc_e(k0, k1); acc_e(k1, k2); acc_e(k2, k0);
    }
    for (auto& kv : vmap) kv.second = v3_norm(kv.second);
    for (auto& tr : tris) {
      const uint64_t k0 = pack_pos_key(tr.p0), k1 = pack_pos_key(tr.p1), k2 = pack_pos_key(tr.p2);
      tr.vn0 = vmap[k0]; tr.vn1 = vmap[k1]; tr.vn2 = vmap[k2];
      auto fill_e = [&](uint64_t ka, uint64_t kb, V3f pa, V3f pb, V3f pc, V3f& out_en, V3f& out_mout, uint8_t bit) {
        const auto it = emap.find(pe_key(ka, kb));
        if (it != emap.end() && it->second.cnt >= 2u && v3_len2(it->second.n_sum) > 1e-12f) out_en = v3_norm(it->second.n_sum, tr.fn);
        else { out_en = tr.fn; tr.bnd_mask |= bit; }
        V3f mo = v3_cross(v3_norm(v3_sub(pb, pa), {1, 0, 0}), tr.fn);
        if (v3_dot(mo, v3_sub(pc, pa)) > 0.0f) mo = v3_neg(mo);
        out_mout = v3_norm(mo, tr.fn);
      };
      fill_e(k0, k1, tr.p0, tr.p1, tr.p2, tr.en01, tr.mout01, 1u); fill_e(k1, k2, tr.p1, tr.p2, tr.p0, tr.en12, tr.mout12, 2u); fill_e(k2, k0, tr.p2, tr.p0, tr.p1, tr.en20, tr.mout20, 4u);
    }
    build_sah_bvh_parallel(tris.size(), indices, nodes, [&](size_t i, V3f& mn, V3f& mx) { mn = tris[i].bmin; mx = tris[i].bmax; });
  }

  // Exact Jordan-Brouwer odd-even ray parity with 3-ray majority tie-breaker on rare grazing edges!
  bool cast_parity_dir(V3f p, V3f dir, bool& out_ambig) const noexcept {
    const V3f invd{1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z};
    auto hit_b = [&](const std::array<float, 3>& mn, const std::array<float, 3>& mx) noexcept {
      const float tx0 = (mn[0] - p.x) * invd.x, tx1 = (mx[0] - p.x) * invd.x;
      const float ty0 = (mn[1] - p.y) * invd.y, ty1 = (mx[1] - p.y) * invd.y;
      const float tz0 = (mn[2] - p.z) * invd.z, tz1 = (mx[2] - p.z) * invd.z;
      return std::min(std::max(tx0, tx1), std::min(std::max(ty0, ty1), std::max(tz0, tz1))) >=
             std::max(std::max(std::min(tx0, tx1), std::max(std::min(ty0, ty1), std::min(tz0, tz1))), 0.0f);
    };
    if (!hit_b(nodes[0].bmin, nodes[0].bmax)) return false;
    uint32_t st[64]; int sp = 0, hits = 0; uint32_t cur = 0u;
    for (int g = 0; g < 32768; ++g) {
      const auto& nd = nodes[cur];
      if (nd.count > 0u) {
        for (uint32_t i = 0u; i < nd.count; ++i) {
          const auto& tr = tris[indices[nd.left_first + i]];
          const V3f e1 = v3_sub(tr.p1, tr.p0), e2 = v3_sub(tr.p2, tr.p0), h = v3_cross(dir, e2);
          const float a = v3_dot(e1, h);
          if (std::fabs(a) < 1e-11f) continue;
          const float f = 1.0f / a; const V3f s = v3_sub(p, tr.p0);
          const float u = f * v3_dot(s, h); if (u < 0.0f || u > 1.0f) continue;
          const V3f q = v3_cross(s, e1); const float v = f * v3_dot(dir, q);
          if (v < 0.0f || u + v > 1.0f) continue;
          if (f * v3_dot(e2, q) > 1e-6f) {
            ++hits;
            if (u < 1e-4f || v < 1e-4f || (u + v) > 0.9999f || std::fabs(a) < 1e-7f) out_ambig = true;
          }
        }
        if (sp == 0) break;
        cur = st[--sp];
      } else {
        const uint32_t c0 = nd.left_first, c1 = c0 + 1u;
        const bool h0 = hit_b(nodes[c0].bmin, nodes[c0].bmax), h1 = hit_b(nodes[c1].bmin, nodes[c1].bmax);
        if (h0 && h1) { if (sp < 64) st[sp++] = c1; cur = c0; } else if (h0) cur = c0; else if (h1) cur = c1;
        else { if (sp == 0) break; cur = st[--sp]; }
      }
    }
    return (hits & 1) != 0;
  }
  bool is_inside_ray_parity(V3f p) const noexcept {
    if (nodes.empty() || p.x < bounds.mn.x || p.x > bounds.mx.x || p.y < bounds.mn.y || p.y > bounds.mx.y || p.z < bounds.mn.z || p.z > bounds.mx.z) return false;
    bool ambig = false;
    const bool r0 = cast_parity_dir(p, {0.8314696f, 0.3917312f, 0.3939821f}, ambig);
    if (!ambig) return r0;
    bool d1 = false, d2 = false;
    const int votes = (r0 ? 1 : 0) + (cast_parity_dir(p, {-0.5174213f, 0.7812639f, 0.3491447f}, d1) ? 1 : 0) +
                      (cast_parity_dir(p, {0.2938411f, -0.4719283f, 0.8312287f}, d2) ? 1 : 0);
    return votes >= 2;
  }

  uint32_t query_closest(V3f p, uint32_t hint_tri, ClosestTriHit& out_hit) const noexcept {
    out_hit = {};
    if (nodes.empty()) return 0u;
    uint32_t best_t = 0u;
    if (hint_tri < tris.size()) { out_hit = eval_closest_on_tri(tris[hint_tri], p); best_t = hint_tri; }
    uint32_t st[64]; int sp = 0; uint32_t cur = 0u;
    for (int g = 0; g < 32768; ++g) {
      const auto& nd = nodes[cur];
      if (nd.count > 0u) {
        for (uint32_t i = 0u; i < nd.count; ++i) {
          const uint32_t ti = indices[nd.left_first + i]; const auto& tr = tris[ti];
          const float dx = std::max(0.0f, std::max(tr.bmin.x - p.x, p.x - tr.bmax.x));
          const float dy = std::max(0.0f, std::max(tr.bmin.y - p.y, p.y - tr.bmax.y));
          const float dz = std::max(0.0f, std::max(tr.bmin.z - p.z, p.z - tr.bmax.z));
          if (dx * dx + dy * dy + dz * dz >= out_hit.d2) continue;
          const ClosestTriHit h = eval_closest_on_tri(tr, p);
          if (h.d2 < out_hit.d2) { out_hit = h; best_t = ti; }
        }
        if (sp == 0) { break; }
        cur = st[--sp];
      } else {
        const uint32_t c0 = nd.left_first, c1 = c0 + 1u;
        const float d0 = pt_aabb_dist2(p, nodes[c0].bmin, nodes[c0].bmax);
        const float d1 = pt_aabb_dist2(p, nodes[c1].bmin, nodes[c1].bmax);
        if (d0 < out_hit.d2 && d1 < out_hit.d2) {
          if (d0 <= d1) { if (sp < 64) st[sp++] = c1; cur = c0; } else { if (sp < 64) st[sp++] = c0; cur = c1; }
        } else if (d0 < out_hit.d2) cur = c0;
        else if (d1 < out_hit.d2) cur = c1;
        else { if (sp == 0) break; cur = st[--sp]; }
      }
    }
    return best_t;
  }

  bool collect_box_tris(V3f qmin, V3f qmax, std::vector<uint32_t>& out_ids, size_t max_cap) const {
    out_ids.clear();
    if (nodes.empty()) return false;
    if (!aabb_overlap(qmin, qmax, nodes[0].bmin, nodes[0].bmax)) return true;
    uint32_t st[64]; int sp = 0; uint32_t cur = 0u;
    for (int g = 0; g < 32768; ++g) {
      const auto& nd = nodes[cur];
      if (nd.count > 0u) {
        for (uint32_t i = 0u; i < nd.count; ++i) {
          const uint32_t ti = indices[nd.left_first + i]; const auto& tr = tris[ti];
          if (qmin.x <= tr.bmax.x && qmax.x >= tr.bmin.x && qmin.y <= tr.bmax.y &&
              qmax.y >= tr.bmin.y && qmin.z <= tr.bmax.z && qmax.z >= tr.bmin.z) {
            out_ids.push_back(ti);
            if (out_ids.size() > max_cap) return false;
          }
        }
        if (sp == 0) { break; }
        cur = st[--sp];
      } else {
        const uint32_t c0 = nd.left_first, c1 = c0 + 1u;
        const bool h0 = aabb_overlap(qmin, qmax, nodes[c0].bmin, nodes[c0].bmax);
        const bool h1 = aabb_overlap(qmin, qmax, nodes[c1].bmin, nodes[c1].bmax);
        if (h0 && h1) { if (sp < 64) st[sp++] = c1; cur = c0; }
        else if (h0) cur = c0; else if (h1) cur = c1;
        else { if (sp == 0) break; cur = st[--sp]; }
      }
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// Fast Parallel Narrow-Band C2 Tricubic B-Spline Lifting
// ---------------------------------------------------------------------------

struct LiftGridConfig {
  float voxel_size = 0.0016f, narrow_band_voxels = 2.2f;
  int prefilter_iters = 4;
  bool unsigned_shell = false;
  float shell_half_thick_m = 0.00070f;
  float union_blend_k_m = 0.0012f;
  const std::vector<ImplicitHeroEye>* carve_eyes = nullptr;
};

// Multi-shell solid boolean union lifter: evaluates 1..3 independent shell BVHs separately and unites them via
// smooth solid union (`smin_cubic`) so buried overlapping collars (Torso neck inside HeadFace, Limbs inside Hands/Feet)
// can NEVER flip interior signs or carve chin/neck/wrist/ankle grooves!
ImplicitHeroSdfGrid lift_hero_sdf_grid_multi(
    const std::array<const TempLiftBvh*, 3>& shells, int num_shells,
    V3f reg_min, V3f reg_max, const LiftGridConfig& cfg) {
  ImplicitHeroSdfGrid grid{};
  if (num_shells <= 0 || cfg.voxel_size <= 1e-5f) return grid;
  std::array<const TempLiftBvh*, 3> valid_s{};
  int ns = 0;
  for (int i = 0; i < num_shells; ++i) {
    if (shells[static_cast<size_t>(i)] != nullptr && !shells[static_cast<size_t>(i)]->tris.empty()) {
      valid_s[static_cast<size_t>(ns++)] = shells[static_cast<size_t>(i)];
    }
  }
  if (ns == 0) return grid;

  const float vs = cfg.voxel_size, bm = vs * static_cast<float>(kHeroBrickInterior);
  const float pad = std::max(2.5f * vs, cfg.narrow_band_voxels * vs);
  const V3f orig = v3_sub(reg_min, {pad, pad, pad}), span = v3_sub(v3_add(reg_max, {pad, pad, pad}), orig);
  const int nbx = std::max(1, static_cast<int>(std::ceil(span.x / bm)));
  const int nby = std::max(1, static_cast<int>(std::ceil(span.y / bm)));
  const int nbz = std::max(1, static_cast<int>(std::ceil(span.z / bm)));

  grid.origin = to_arr3f(orig); grid.voxel_size = vs; grid.nbx = nbx; grid.nby = nby; grid.nbz = nbz;
  grid.is_unsigned_shell = cfg.unsigned_shell;
  grid.tight_bmin = to_arr3f(v3_sub(reg_min, {pad, pad, pad}));
  grid.tight_bmax = to_arr3f(v3_add(reg_max, {pad, pad, pad}));

  const size_t tot_bricks = static_cast<size_t>(nbx) * static_cast<size_t>(nby) * static_cast<size_t>(nbz);
  grid.brick_indices.assign(tot_bricks, -1);
  std::vector<uint8_t> active_mask(tot_bricks, 0u);

  const float nbm = std::max(1.8f * vs, cfg.narrow_band_voxels * vs) + (cfg.unsigned_shell ? cfg.shell_half_thick_m : 0.0f);
  const V3f rmin_pad = v3_sub(reg_min, {nbm, nbm, nbm}), rmax_pad = v3_add(reg_max, {nbm, nbm, nbm});
  for (int si = 0; si < ns; ++si) {
    for (const auto& tr : valid_s[static_cast<size_t>(si)]->tris) {
      if (tr.bmax.x < rmin_pad.x || tr.bmin.x > rmax_pad.x || tr.bmax.y < rmin_pad.y ||
          tr.bmin.y > rmax_pad.y || tr.bmax.z < rmin_pad.z || tr.bmin.z > rmax_pad.z) continue;
      const int x0 = std::clamp(static_cast<int>(std::floor((tr.bmin.x - nbm - orig.x) / bm)), 0, nbx - 1);
      const int y0 = std::clamp(static_cast<int>(std::floor((tr.bmin.y - nbm - orig.y) / bm)), 0, nby - 1);
      const int z0 = std::clamp(static_cast<int>(std::floor((tr.bmin.z - nbm - orig.z) / bm)), 0, nbz - 1);
      const int x1 = std::clamp(static_cast<int>(std::floor((tr.bmax.x + nbm - orig.x) / bm)), 0, nbx - 1);
      const int y1 = std::clamp(static_cast<int>(std::floor((tr.bmax.y + nbm - orig.y) / bm)), 0, nby - 1);
      const int z1 = std::clamp(static_cast<int>(std::floor((tr.bmax.z + nbm - orig.z) / bm)), 0, nbz - 1);
      for (int z = z0; z <= z1; ++z) for (int y = y0; y <= y1; ++y) {
        const size_t row = static_cast<size_t>((z * nby + y) * nbx);
        for (int x = x0; x <= x1; ++x) active_mask[row + static_cast<size_t>(x)] = 1u;
      }
    }
  }

  struct BCoord { int x = 0, y = 0, z = 0; };
  std::vector<BCoord> coords;
  coords.reserve(tot_bricks / 4u + 16u);
  for (int z = 0; z < nbz; ++z) for (int y = 0; y < nby; ++y) for (int x = 0; x < nbx; ++x) {
    const size_t flat = static_cast<size_t>((z * nby + y) * nbx + x);
    if (active_mask[flat] != 0u) { grid.brick_indices[flat] = static_cast<int32_t>(coords.size()); coords.push_back({x, y, z}); }
  }
  if (coords.empty()) return grid;

  const float shell_eps = 0.28f * vs;
  const float shell_raw_h = std::sqrt(cfg.shell_half_thick_m * cfg.shell_half_thick_m + shell_eps * shell_eps) - shell_eps;
  auto shell_dist = [&](const TempLiftBvh& sh, const LiftTri& tr, const ClosestTriHit& h, V3f p, bool exact_parity) noexcept -> float {
    if (cfg.unsigned_shell) return (std::sqrt(std::max(0.0f, h.d2) + shell_eps * shell_eps) - shell_eps) - shell_raw_h;
    if (exact_parity || ((tr.flags & 4u) != 0u) || h.d2 > (4.0f * vs * vs)) {
      const float dm = std::sqrt(std::max(0.0f, h.d2));
      return sh.is_inside_ray_parity(p) ? (0.0f - dm) : dm;
    }
    return signed_dist_from_hit(tr, h, p);
  };
  auto apply_eye_carve = [&](float d, V3f p) noexcept -> float {
    if (cfg.carve_eyes != nullptr) {
      // Strictly deep interior globe safety core (2.2 mm inside sclera): NEVER touches eyelid margins!
      for (const auto& eye : *cfg.carve_eyes) {
        const float de = (eye.sclera_radius - 0.0022f) - v3_len(v3_sub(p, to_v3f(eye.center)));
        if (de > d) d = de;
      }
    }
    return d;
  };
  const float uk = cfg.unsigned_shell ? 0.0f : std::max(0.0f, cfg.union_blend_k_m);

  // 1. Coarse brick-corner SDF for fast empty-space skipping
  const int cx = nbx + 1, cy = nby + 1, cz = nbz + 1;
  grid.coarse_corner_sdf.resize(static_cast<size_t>(cx) * static_cast<size_t>(cy) * static_cast<size_t>(cz));
  bs::parallel_for_range(0u, static_cast<size_t>(cz), [&](size_t zb, size_t ze) {
    std::array<uint32_t, 3> hints{0u, 0u, 0u};
    for (size_t z = zb; z < ze; ++z) {
      const float pz = orig.z + static_cast<float>(z) * bm;
      for (int y = 0; y < cy; ++y) {
        const float py = orig.y + static_cast<float>(y) * bm;
        const size_t row = (z * static_cast<size_t>(cy) + static_cast<size_t>(y)) * static_cast<size_t>(cx);
        for (int x = 0; x < cx; ++x) {
          const V3f p{orig.x + static_cast<float>(x) * bm, py, pz};
          float d_acc = 1e6f;
          for (int si = 0; si < ns; ++si) {
            const TempLiftBvh& sh = *valid_s[static_cast<size_t>(si)];
            ClosestTriHit h{}; hints[static_cast<size_t>(si)] = sh.query_closest(p, hints[static_cast<size_t>(si)], h);
            const float ds = shell_dist(sh, sh.tris[hints[static_cast<size_t>(si)]], h, p, true);
            if (si == 0) d_acc = ds;
            else { float nd = 0.0f, nh = 0.0f; hero_smin_cubic(d_acc, ds, uk, nd, nh); d_acc = nd; }
          }
          grid.coarse_corner_sdf[row + static_cast<size_t>(x)] = apply_eye_carve(d_acc, p);
        }
      }
    }
  }, 1u);

  // 2. Fine narrow-band bricks (11x11x11 SDF + 9x9x9 attr) + cross-brick synchronized C2 B-spline prefilter
  grid.bricks.resize(coords.size());
  const float r_brick = 8.6603f * vs;
  const int np = std::clamp(cfg.unsigned_shell ? std::min(cfg.prefilter_iters, 3) : cfg.prefilter_iters, 0, 8);

  bs::parallel_for_range(0u, coords.size(), [&](size_t bb, size_t be) {
    constexpr int P = kHeroBrickPadded, P2 = P * P, S = kHeroBrickAttrSide, S2 = S * S;
    std::array<float, kHeroBrickVoxels> raw{};
    std::array<std::vector<uint32_t>, 3> loc_tris;
    for (auto& v : loc_tris) v.reserve(64u);
    std::array<uint32_t, 3> bvh_hints{0u, 0u, 0u};

    for (size_t bi = bb; bi < be; ++bi) {
      const BCoord bc = coords[bi]; ImplicitHeroSdfBrick& br = grid.bricks[bi];
      const int gx0 = bc.x * kHeroBrickInterior, gy0 = bc.y * kHeroBrickInterior, gz0 = bc.z * kHeroBrickInterior;
      const V3f ctr{orig.x + static_cast<float>(gx0 + 4) * vs, orig.y + static_cast<float>(gy0 + 4) * vs, orig.z + static_cast<float>(gz0 + 4) * vs};
      std::array<bool, 3> active_s{false, false, false}, use_loc{false, false, false};
      std::array<float, 3> ctr_d{1e6f, 1e6f, 1e6f};
      float min_ctr = 1e6f;
      for (int si = 0; si < ns; ++si) {
        const TempLiftBvh& sh = *valid_s[static_cast<size_t>(si)];
        const float box_d = std::sqrt(pt_aabb_dist2(ctr, to_arr3f(sh.bounds.mn), to_arr3f(sh.bounds.mx)));
        if (ns > 1 && box_d > 2.2f * r_brick + 0.015f) continue;
        active_s[static_cast<size_t>(si)] = true;
        ClosestTriHit ch{};
        bvh_hints[static_cast<size_t>(si)] = sh.query_closest(ctr, bvh_hints[static_cast<size_t>(si)], ch);
        const float cd = std::sqrt(std::max(0.0f, ch.d2));
        ctr_d[static_cast<size_t>(si)] = cd;
        min_ctr = std::min(min_ctr, cd);
        const float rq = cd + 2.0f * r_brick + vs * 0.5f;
        use_loc[static_cast<size_t>(si)] = sh.collect_box_tris(v3_sub(ctr, {rq, rq, rq}), v3_add(ctr, {rq, rq, rq}), loc_tris[static_cast<size_t>(si)], 44u);
      }
      int active_cnt = 0;
      for (int si = 0; si < ns; ++si) {
        if (active_s[static_cast<size_t>(si)] && ns > 1 && ctr_d[static_cast<size_t>(si)] > min_ctr + 2.4f * r_brick + uk + 0.012f) {
          active_s[static_cast<size_t>(si)] = false;
        }
        if (active_s[static_cast<size_t>(si)]) ++active_cnt;
      }
      if (active_cnt == 0) {
        active_s[0] = true;
        ClosestTriHit ch{}; bvh_hints[0] = valid_s[0]->query_closest(ctr, bvh_hints[0], ch);
        use_loc[0] = false;
      }

      std::array<uint32_t, 3> vox_hints = bvh_hints;
      for (int lz = 0; lz < P; ++lz) {
        const float pz = orig.z + static_cast<float>(gz0 + lz - 1) * vs;
        for (int ly = 0; ly < P; ++ly) {
          const float py = orig.y + static_cast<float>(gy0 + ly - 1) * vs;
          for (int lx = 0; lx < P; ++lx) {
            const V3f p{orig.x + static_cast<float>(gx0 + lx - 1) * vs, py, pz};
            float d_acc = 1e6f, d_win = 1e6f, d_ext_win = 1e6f, d_body = 1e6f;
            int win_si = -1, ext_si = -1; uint32_t win_ti = 0u, ext_ti = 0u, body_ti = 0u;
            ClosestTriHit win_h{}, ext_h{}, body_h{};
            bool first_s = true, has_body = false;
            for (int si = 0; si < ns; ++si) {
              if (!active_s[static_cast<size_t>(si)]) continue;
              const TempLiftBvh& sh = *valid_s[static_cast<size_t>(si)];
              ClosestTriHit h{}; uint32_t best_ti = vox_hints[static_cast<size_t>(si)];
              if (use_loc[static_cast<size_t>(si)] && !loc_tris[static_cast<size_t>(si)].empty()) {
                h = eval_closest_on_tri(sh.tris[best_ti], p);
                for (uint32_t ti : loc_tris[static_cast<size_t>(si)]) {
                  if (ti == best_ti) continue;
                  const auto& tr = sh.tris[ti];
                  const float dx = std::max(0.0f, std::max(tr.bmin.x - p.x, p.x - tr.bmax.x));
                  const float dy = std::max(0.0f, std::max(tr.bmin.y - p.y, p.y - tr.bmax.y));
                  const float dz = std::max(0.0f, std::max(tr.bmin.z - p.z, p.z - tr.bmax.z));
                  if (dx * dx + dy * dy + dz * dz >= h.d2) continue;
                  const ClosestTriHit cand = eval_closest_on_tri(tr, p);
                  if (cand.d2 < h.d2) { h = cand; best_ti = ti; }
                }
              } else {
                best_ti = sh.query_closest(p, vox_hints[static_cast<size_t>(si)], h);
              }
              vox_hints[static_cast<size_t>(si)] = best_ti;
              const LiftTri& btr = sh.tris[best_ti];
              const float ds = shell_dist(sh, btr, h, p, false);
              if (first_s) { d_acc = ds; first_s = false; }
              else { float nd = 0.0f, nh = 0.0f; hero_smin_cubic(d_acc, ds, uk, nd, nh); d_acc = nd; }
              if (ds < d_win) { d_win = ds; win_si = si; win_ti = best_ti; win_h = h; }
              if ((btr.flags & 4u) == 0u && ds < d_ext_win) { d_ext_win = ds; ext_si = si; ext_ti = best_ti; ext_h = h; }
              if (si == 1 && (btr.flags & 4u) == 0u) { has_body = true; d_body = ds; body_ti = best_ti; body_h = h; }
            }
            raw[static_cast<size_t>(lz * P2 + ly * P + lx)] = apply_eye_carve(d_acc, p);
            if (lx >= 1 && lx <= 9 && ly >= 1 && ly <= 9 && lz >= 1 && lz <= 9 && win_si >= 0) {
              // Exclude internal cuff cap triangles (flags & 4) from skin attributes and hand off lower-neck collar
              // voxels cleanly onto kTileTorso so CPU pt_materials neck_fade never paints a pale pinkish collar ring!
              int attr_si = (ext_si >= 0) ? ext_si : win_si;
              uint32_t attr_ti = (ext_si >= 0) ? ext_ti : win_ti;
              ClosestTriHit attr_h = (ext_si >= 0) ? ext_h : win_h;
              if (attr_si == 0 && has_body && std::fabs(d_body) < 0.028f) {
                const LiftTri& htr = valid_s[0]->tris[attr_ti];
                const LiftTri& btr = valid_s[1]->tris[body_ti];
                if ((htr.flags & 1u) != 0u && (btr.flags & 1u) != 0u) {
                  const float uh = clamp01f(htr.u0 * attr_h.u_b + htr.u1 * attr_h.v_b + htr.u2 * attr_h.w_b);
                  const float vh = clamp01f(htr.v0 * attr_h.u_b + htr.v1 * attr_h.v_b + htr.v2 * attr_h.w_b);
                  const float ub = clamp01f(btr.u0 * body_h.u_b + btr.u1 * body_h.v_b + btr.u2 * body_h.w_b);
                  const float vb = clamp01f(btr.v0 * body_h.u_b + btr.v1 * body_h.v_b + btr.v2 * body_h.w_b);
                  if (hero_uv_tile(uh, vh) == 0u && hero_uv_tile(ub, vb) == 1u) {
                    const float adu_h = std::fabs(uh - 0.50f);
                    const float col_v = 0.144f + 0.30f * std::max(0.0f, adu_h - 0.08f) + 0.65f * std::max(0.0f, adu_h - 0.17f);
                    if (vh < col_v + 0.095f) { attr_si = 1; attr_ti = body_ti; attr_h = body_h; }
                  }
                }
              }
              br.attrs[static_cast<size_t>((lz - 1) * S2 + (ly - 1) * S + (lx - 1))] =
                  encode_voxel_attr(valid_s[static_cast<size_t>(attr_si)]->tris[attr_ti], attr_h);
            }
          }
        }
      }
      br.coeffs = raw;
    }
  }, 16u);
  if (np > 0) {
    constexpr int P = kHeroBrickPadded, P2 = P * P;
    const int strides[3] = {1, P, P2};
    std::vector<std::array<float, kHeroBrickVoxels>> tgt_all(coords.size()), nxt_all(coords.size());
    for (int ax = 0; ax < 3; ++ax) {
      const int st = strides[ax], dx = (ax == 0) ? 1 : 0, dy = (ax == 1) ? 1 : 0, dz = (ax == 2) ? 1 : 0;
      bs::parallel_for_range(0u, coords.size(), [&](size_t bb, size_t be) {
        for (size_t bi = bb; bi < be; ++bi) tgt_all[bi] = grid.bricks[bi].coeffs;
      }, 32u);
      for (int it = 0; it < np; ++it) {
        bs::parallel_for_range(0u, coords.size(), [&](size_t bb, size_t be) {
          for (size_t bi = bb; bi < be; ++bi) {
            const BCoord bc = coords[bi];
            const int32_t nbn = (bc.x - dx >= 0 && bc.y - dy >= 0 && bc.z - dz >= 0) ? grid.brick_indices[static_cast<size_t>(((bc.z - dz) * nby + (bc.y - dy)) * nbx + (bc.x - dx))] : -1;
            const int32_t nbp = (bc.x + dx < nbx && bc.y + dy < nby && bc.z + dz < nbz) ? grid.brick_indices[static_cast<size_t>(((bc.z + dz) * nby + (bc.y + dy)) * nbx + (bc.x + dx))] : -1;
            const auto& cur = grid.bricks[bi].coeffs; const auto& tg = tgt_all[bi]; auto& nx = nxt_all[bi];
            for (int z = 0; z < P; ++z) for (int y = 0; y < P; ++y) {
              const int yz = z * P2 + y * P;
              for (int x = 0; x < P; ++x) {
                const int i = yz + x, c = (ax == 0) ? x : ((ax == 1) ? y : z);
                const float cm = (c > 0) ? cur[static_cast<size_t>(i - st)] : ((nbn >= 0) ? grid.bricks[static_cast<size_t>(nbn)].coeffs[static_cast<size_t>(i + 7 * st)] : (2.0f * cur[static_cast<size_t>(i)] - cur[static_cast<size_t>(i + st)]));
                const float cp = (c + 1 < P) ? cur[static_cast<size_t>(i + st)] : ((nbp >= 0) ? grid.bricks[static_cast<size_t>(nbp)].coeffs[static_cast<size_t>(i - 7 * st)] : (2.0f * cur[static_cast<size_t>(i)] - cur[static_cast<size_t>(i - st)]));
                nx[static_cast<size_t>(i)] = 1.5f * tg[static_cast<size_t>(i)] - 0.25f * (cm + cp);
              }
            }
          }
        }, 16u);
        bs::parallel_for_range(0u, coords.size(), [&](size_t bb, size_t be) {
          for (size_t bi = bb; bi < be; ++bi) grid.bricks[bi].coeffs = nxt_all[bi];
        }, 32u);
      }
    }
  }
  return grid;
}

// Exact Gullstrand Eyeball & Caruncle Extractor (from Eyes_GullstrandGlobes)
void extract_hero_eyes_from_part(const bs::anatomy::ProceduralBoneMesh& part, const ImplicitHeroBuildOptions& opts, std::vector<ImplicitHeroEye>& out_eyes) {
  const size_t nv = part.positions.size() / 3u;
  if (nv < 12u) return;
  const bool has_vm = (part.vertex_material.size() == nv), has_ao = (part.vertex_ao.size() == nv), has_uv = (part.vertex_uv.size() == nv * 2u);
  const uint8_t def_m = static_cast<uint8_t>(part.material);
  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;
    bool has_apex = false, has_post = false;
    V3f apex{}, post{}, car_mn{1e30f, 1e30f, 1e30f}, car_mx{-1e30f, -1e30f, -1e30f};
    std::vector<V3f> iris_pts, globe_pts; size_t car_cnt = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      const V3f p{part.positions[i * 3u], part.positions[i * 3u + 1u], part.positions[i * 3u + 2u]};
      if ((sgn > 0.0f && p.x < 0.0f) || (sgn < 0.0f && p.x >= 0.0f)) continue;
      const uint8_t mat = has_vm ? part.vertex_material[i] : def_m, ao = has_ao ? part.vertex_ao[i] : 200u;
      const float vv = has_uv ? part.vertex_uv[i * 2u + 1u] : 0.5f;
      if (mat == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::IrisBlue)) { iris_pts.push_back(p); globe_pts.push_back(p); if (ao == 0u) { apex = p; has_apex = true; } }
      else if (mat == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::ScleraCornea)) { if (has_uv && vv > 0.98f) { post = p; has_post = true; } else globe_pts.push_back(p); }
      else if (mat == static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::LipMucosa) && ao >= 220u && ao <= 232u) { car_mn = v3_min(car_mn, p); car_mx = v3_max(car_mx, p); ++car_cnt; }
    }
    if (globe_pts.size() < 8u) continue;
    ImplicitHeroEye eye{}; eye.side_sign = sgn; eye.pupil_radius_01 = std::clamp(opts.eye_pupil_radius_01, 0.14f, 0.65f); eye.iris_color_linear = opts.eye_iris_color_linear;
    V3f ec{}, gaze{0.0f, 0.0f, 1.0f}; float r_globe = 0.01245f;
    if (has_apex && has_post) {
      const V3f axis = v3_sub(apex, post); const float d_ap = v3_len(axis);
      if (d_ap > 0.010f && d_ap < 0.040f) { gaze = v3_scale(axis, 1.0f / d_ap); const float rec = 0.00045f * (d_ap / 0.02445f); r_globe = 0.5f * (d_ap + rec); ec = v3_add(post, v3_scale(gaze, r_globe)); eye.iris_recess = rec; }
    } else {
      V3f mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
      for (const V3f& p : globe_pts) { mn = v3_min(mn, p); mx = v3_max(mx, p); }
      ec = v3_scale(v3_add(mn, mx), 0.5f); const V3f ext = v3_scale(v3_sub(mx, mn), 0.5f);
      r_globe = std::clamp((ext.x + ext.y + ext.z) / 3.0f, 0.008f, 0.018f);
    }
    const V3f right_g = v3_norm(v3_cross({0.0f, 1.0f, 0.0f}, gaze), {1.0f, 0.0f, 0.0f}), up_g = v3_norm(v3_cross(gaze, right_g), {0.0f, 1.0f, 0.0f});
    float max_ir = r_globe * 0.44f, max_th = 0.445f;
    if (iris_pts.size() >= 6u) {
      max_ir = 0.0f; max_th = 0.0f;
      for (const V3f& ip : iris_pts) { const V3f rel = v3_sub(ip, ec); const float zg = v3_dot(rel, gaze), pr = v3_len(v3_sub(rel, v3_scale(gaze, zg))); max_ir = std::max(max_ir, pr); max_th = std::max(max_th, std::atan2(pr, std::max(1e-5f, zg))); }
      max_ir = std::clamp(max_ir, r_globe * 0.34f, r_globe * 0.56f); max_th = std::clamp(max_th, 0.35f, 0.56f);
    }
    eye.center = to_arr3f(ec); eye.gaze_dir = to_arr3f(gaze); eye.right_dir = to_arr3f(right_g); eye.up_dir = to_arr3f(up_g);
    eye.sclera_radius = r_globe; eye.sclera_x_scale = 1.08f; eye.iris_radius = max_ir; eye.theta_limbus = max_th;
    eye.cornea_radius = r_globe * 0.64f; eye.cornea_offset = r_globe * 0.44f; eye.cornea_ior = 1.376f;
    if (car_cnt >= 6u) {
      eye.has_caruncle = true; eye.caruncle_center = to_arr3f(v3_scale(v3_add(car_mn, car_mx), 0.5f));
      const V3f cr = v3_scale(v3_sub(car_mx, car_mn), 0.5f);
      eye.caruncle_radii = {std::max(0.0012f, cr.x), std::max(0.0010f, cr.y), std::max(0.0008f, cr.z)};
    }
    out_eyes.push_back(eye);
  }
}

inline float hero_drop_height(const ImplicitFluidDrop& d) noexcept {
  if (d.height > 1e-5f) return d.height;
  const float th = std::clamp(d.contact_angle_deg, 20.0f, 145.0f) * kHeroDegToRad;
  return std::max(d.radius * 0.12f, d.radius * (1.0f - std::cos(th)) / std::max(0.25f, std::sin(th)));
}
inline float eval_hero_fluid_drop_sdf(const ImplicitFluidDrop& d, V3f p) noexcept {
  const V3f c = to_v3f(d.center), n = v3_norm(to_v3f(d.surface_normal), {0.0f, 1.0f, 0.0f});
  const float R = std::max(1e-4f, d.radius), H = hero_drop_height(d), rs = (R * R + H * H) / (2.0f * H);
  const float dsph = v3_len(v3_sub(p, v3_add(c, v3_scale(n, H - rs)))) - rs, dbase = (0.0f - v3_dot(v3_sub(p, c), n)) - H * 0.25f;
  float od = 0.0f, oh = 0.0f; hero_smax_cubic(dsph, dbase, std::min(R, H) * 0.18f, od, oh); return od;
}
inline float eval_hero_csg_cut_sdf(const ImplicitCsgCut& cut, V3f p, float& out_depth_m) noexcept {
  const V3f p0 = to_v3f(cut.p0), p1 = to_v3f(cut.p1), ddir = v3_norm(to_v3f(cut.depth_dir), {0, 0, -1}), seg = v3_sub(p1, p0);
  const float l2 = v3_dot(seg, seg), s = (l2 > 1e-10f) ? clamp01f(v3_dot(v3_sub(p, p0), seg) / l2) : 0.5f;
  const V3f rel = v3_sub(p, v3_add(p0, v3_scale(seg, s)));
  const float zin = v3_dot(rel, ddir), xlat = v3_len(v3_sub(rel, v3_scale(ddir, zin))), taper = std::sin(kHeroPi * std::clamp(s, 0.02f, 0.98f));
  const float ds = std::max(0.001f, cut.depth * (0.20f + 0.80f * taper)), ws = std::max(0.0004f, cut.half_width * taper * (1.0f - 0.58f * clamp01f(zin / ds)));
  out_depth_m = std::max(0.0f, zin);
  const float dx = xlat - ws, dz = std::max(zin - ds, -0.04f - zin);
  return (std::sqrt(std::max(dx, 0.0f) * std::max(dx, 0.0f) + std::max(dz, 0.0f) * std::max(dz, 0.0f)) + std::min(std::max(dx, dz), 0.0f)) * 0.68f;
}
inline bool is_garment_part(const bs::anatomy::ProceduralBoneMesh& p) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  return p.name.rfind("Clothing_", 0) == 0 || p.name.rfind("Gear_", 0) == 0 || p.name.rfind("Prop_", 0) == 0 ||
         p.material == M::ModestyGarment || p.material == M::ClothLayer0Cotton || p.material == M::ClothLayer0Heavy ||
         p.material == M::ClothLayer1Shirt || p.material == M::ClothLayer1Knit || p.material == M::ClothLayer2Trousers ||
         p.material == M::ClothLayer3Accent || p.material == M::GearLeather || p.material == M::GearMetalHardware || p.material == M::GearOpticalLens;
}
inline bool is_eye_part(const bs::anatomy::ProceduralBoneMesh& p) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  return p.name.rfind("Eyes_", 0) == 0 || p.name.rfind("Eye_", 0) == 0 || p.material == M::ScleraCornea ||
         p.material == M::IrisBlue || p.material == M::CorneaRefractiveDome || p.material == M::EyeTearMeniscus || p.material == M::EyeOcclusionShell;
}
inline bool is_hair_part(const bs::anatomy::ProceduralBoneMesh& p) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  return !p.hair_curves.empty() || p.name.rfind("Hair_", 0) == 0 ||
         p.material == M::HairStrand || p.material == M::HairStrandGray || p.material == M::HairVellusPeachFuzz;
}
inline bool is_skin_exterior_part(const bs::anatomy::ProceduralBoneMesh& p) noexcept {
  using M = bs::anatomy::BoneMaterialKind;
  return p.name.rfind("Skin_", 0) == 0 || p.name.rfind("Nail_", 0) == 0 || p.name.rfind("Auricle_", 0) == 0 ||
         p.material == M::HumanSkin || p.material == M::LipMucosa || p.material == M::KeratinNail || p.material == M::NailKeratinPlate;
}

}  // namespace

ImplicitHeroScene build_implicit_hero_scene(const bs::anatomy::ProceduralSkeleton& skel, const ImplicitHeroBuildOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  ImplicitHeroScene scene{};
  TempLiftBvh head_bvh{}, body_bvh{}, ext_bvh{}, garment_bvh{}, scalp_cap_bvh{};
  Aabb3 skin_box{}, face_box{}, garment_box{}, cap_box{};
  bool has_face_box = false, has_garment_box = false, has_cap_box = false;
  std::array<Aabb3, 4> ext_boxes{}; std::array<bool, 4> has_ext_box{false, false, false, false};
  size_t discarded_tris = 0u;

  std::vector<const bs::anatomy::ProceduralBoneMesh*> body_skin_parts;
  for (const auto& part : skel.parts) {
    discarded_tris += part.indices.size() / 3u;
    if (is_hair_part(part)) {
      if (opts.extract_hair_curves && !part.hair_curves.empty()) {
        const bool is_lash = (part.name == "Hair_Eyelashes"), is_brow = (part.name == "Hair_Eyebrows");
        const float ao_mul = is_brow ? 0.84f : 1.0f;  // Natural rich honey-taupe eyebrow root depth
        scene.hair_segments.reserve(scene.hair_segments.size() + part.hair_curves.size());
        for (const auto& hc : part.hair_curves) {
          const V3f a = to_v3f(hc.p0), b = to_v3f(hc.p1);
          if (!is_finite_v3(a) || !is_finite_v3(b) || v3_len2(v3_sub(b, a)) < 1e-12f) continue;
          // Fine silky tapered hair radii (kills coarse bristle hairline & chunky brow blocks!).
          const bool is_wisp = (!is_lash && !is_brow && hc.r0 < 0.000046f);
          const bool is_root = (!is_lash && !is_brow && hc.ao0 < 0.44f);
          const float min_r0 = is_lash ? 0.000060f : (is_brow ? 0.000054f : (is_wisp ? 0.000042f : (is_root ? 0.000060f : 0.000072f)));
          const float min_r1 = is_lash ? 0.000028f : (is_brow ? 0.000032f : (is_wisp ? 0.000024f : 0.000046f));
          const float r_mul = is_lash ? 1.12f : (is_brow ? 1.08f : (is_wisp ? 1.04f : 1.14f));
          scene.hair_segments.push_back({hc.p0, hc.p1, std::max(min_r0, hc.r0 * r_mul), std::max(min_r1, hc.r1 * (r_mul - 0.06f)),
                                         clamp01f(hc.ao0 * ao_mul), clamp01f(hc.ao1 * ao_mul), hc.mat_id});
        }
      }
      if (opts.build_scalp_cap_layer && part.hair_base_cap_tri_count > 0u && !part.indices.empty()) {
        // Compact cap vertices, detect true topological hairline boundary rings (immune to vertex_ao clamp!),
        // recess border cleanly beneath forehead skin, and PN-subdivide for a cohesive smooth crown volume!
        const size_t ce = std::min(part.indices.size(), static_cast<size_t>(part.hair_base_cap_tri_count) * 3u);
        const size_t pnv = part.positions.size() / 3u;
        const bool hn = (part.normals.size() == pnv * 3u), hao = (part.vertex_ao.size() == pnv), hvm = (part.vertex_material.size() == pnv);
        bs::anatomy::ProceduralBoneMesh cap_p{}; cap_p.name = part.name + "_Cap"; cap_p.material = part.material;
        std::unordered_map<uint32_t, uint32_t> vr; vr.reserve(ce / 2u);
        for (size_t i = 0u; i < ce; ++i) {
          const uint32_t oi = part.indices[i]; if (oi >= pnv) continue;
          auto [it, ins] = vr.emplace(oi, static_cast<uint32_t>(cap_p.positions.size() / 3u));
          if (ins) {
            cap_p.positions.insert(cap_p.positions.end(), {part.positions[oi * 3u], part.positions[oi * 3u + 1u], part.positions[oi * 3u + 2u]});
            if (hn) cap_p.normals.insert(cap_p.normals.end(), {part.normals[oi * 3u], part.normals[oi * 3u + 1u], part.normals[oi * 3u + 2u]});
            if (hao) cap_p.vertex_ao.push_back(part.vertex_ao[oi]);
            if (hvm) cap_p.vertex_material.push_back(part.vertex_material[oi]);
          }
          cap_p.indices.push_back(it->second);
        }
        const size_t cnv = cap_p.positions.size() / 3u;
        if (hn && cnv >= 3u && !cap_p.indices.empty()) {
          std::unordered_map<uint64_t, uint32_t> ec; ec.reserve(cap_p.indices.size());
          std::vector<std::vector<uint32_t>> cadj(cnv);
          for (size_t i = 0u; i + 2u < cap_p.indices.size(); i += 3u) {
            const uint32_t a = cap_p.indices[i], b = cap_p.indices[i + 1u], c = cap_p.indices[i + 2u];
            ++ec[pack_edge_key(a, b)]; ++ec[pack_edge_key(b, c)]; ++ec[pack_edge_key(c, a)];
            cadj[a].insert(cadj[a].end(), {b, c}); cadj[b].insert(cadj[b].end(), {a, c}); cadj[c].insert(cadj[c].end(), {a, b});
          }
          std::vector<uint8_t> bdist(cnv, 4u);
          for (const auto& kv : ec) if (kv.second == 1u) { bdist[static_cast<uint32_t>(kv.first >> 32u)] = 0u; bdist[static_cast<uint32_t>(kv.first & 0xFFFFFFFFu)] = 0u; }
          for (uint8_t h = 0u; h < 3u; ++h) for (size_t i = 0u; i < cnv; ++i) if (bdist[i] == h) for (uint32_t nb : cadj[i]) if (bdist[nb] > h + 1u) bdist[nb] = static_cast<uint8_t>(h + 1u);
          for (size_t i = 0u; i < cnv; ++i) {
            const float off_m = mixf(-0.00210f, -0.00018f, smoothstep_f(0.0f, 3.0f, static_cast<float>(bdist[i])));
            const V3f cn = v3_norm({cap_p.normals[i * 3u], cap_p.normals[i * 3u + 1u], cap_p.normals[i * 3u + 2u]});
            cap_p.positions[i * 3u] += cn.x * off_m; cap_p.positions[i * 3u + 1u] += cn.y * off_m; cap_p.positions[i * 3u + 2u] += cn.z * off_m;
          }
        }
        const auto smooth_cap = (cap_p.indices.size() / 3u < 12000u) ? subdivide_part_pn_4x_temp(cap_p) : cap_p;
        scalp_cap_bvh.add_part(smooth_cap, 0.0f, false);
        for (size_t i = 0u; i + 2u < smooth_cap.positions.size(); i += 3u) { cap_box.grow(V3f{smooth_cap.positions[i], smooth_cap.positions[i + 1u], smooth_cap.positions[i + 2u]}); has_cap_box = true; }
      }
      if (opts.build_garment_layer && !part.indices.empty() && part.vertex_material.size() == part.positions.size() / 3u) {
        bs::anatomy::ProceduralBoneMesh acc{}; acc.name = part.name + "_Accessory"; acc.material = bs::anatomy::BoneMaterialKind::ClothLayer3Accent;
        acc.positions = part.positions; acc.normals = part.normals; acc.vertex_ao = part.vertex_ao; acc.vertex_material = part.vertex_material;
        for (size_t i = 0u; i + 2u < part.indices.size(); i += 3u) {
          const uint8_t m = part.vertex_material[part.indices[i]];
          if (m != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairStrand) && m != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairStrandGray) && m != static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::HairVellusPeachFuzz)) {
            for (int k = 0; k < 3; ++k) { const uint32_t vi = part.indices[i + static_cast<size_t>(k)]; acc.indices.push_back(vi); garment_box.grow(V3f{part.positions[vi * 3u], part.positions[vi * 3u + 1u], part.positions[vi * 3u + 2u]}); has_garment_box = true; }
          }
        }
        if (!acc.indices.empty()) garment_bvh.add_part(acc, 0.0f, true);
      }
      continue;
    }
    if (is_eye_part(part)) { if (opts.extract_eyes && part.name == "Eyes_GullstrandGlobes") extract_hero_eyes_from_part(part, opts, scene.eyes); continue; }
    if (is_garment_part(part)) {
      if (opts.build_garment_layer && !part.indices.empty()) {
        const auto faired = (opts.smooth_garment_apex_spikes && part.name == "Clothing_BaseLayer") ? fair_garment_bust_apex_temp(part) : part;
        const bool pn_cloth = (part.name == "Clothing_BaseLayer" && (faired.indices.size() / 3u) < 35000u);
        garment_bvh.add_part(pn_cloth ? subdivide_part_pn_4x_temp(faired) : faired, (opts.smooth_garment_apex_spikes && part.name == "Clothing_BaseLayer") ? 0.00045f : 0.00025f, true);
        for (size_t i = 0u; i + 2u < part.positions.size(); i += 3u) { garment_box.grow(V3f{part.positions[i], part.positions[i + 1u], part.positions[i + 2u]}); has_garment_box = true; }
      }
      continue;
    }
    if (is_skin_exterior_part(part) && !part.indices.empty()) {
      const bool is_face = (part.name == "Skin_HeadFace" || part.name.rfind("Auricle_", 0) == 0), is_hands = (part.name == "Skin_Hands"), is_feet = (part.name == "Skin_Feet");
      if (is_face) head_bvh.add_part(part, 0.0f, false);
      else if (is_hands || is_feet) ext_bvh.add_part(opts.subdivide_body_pn_4x ? subdivide_part_pn_4x_temp(part) : part, 0.0f, false);
      else body_skin_parts.push_back(&part);
      for (size_t i = 0u; i + 2u < part.positions.size(); i += 3u) {
        const V3f p{part.positions[i], part.positions[i + 1u], part.positions[i + 2u]};
        if (!is_finite_v3(p)) continue;
        skin_box.grow(p);
        if (part.name == "Skin_HeadFace") { face_box.grow(p); has_face_box = true; }
        else if (is_hands) { const size_t sl = (p.x >= 0.0f) ? 0u : 1u; ext_boxes[sl].grow(p); has_ext_box[sl] = true; }
        else if (is_feet) { const size_t sl = (p.x >= 0.0f) ? 2u : 3u; ext_boxes[sl].grow(p); has_ext_box[sl] = true; }
      }
    }
  }
  if (!body_skin_parts.empty()) { const auto welded_body = merge_welded_parts_temp(body_skin_parts); body_bvh.add_part(opts.subdivide_body_pn_4x ? subdivide_part_pn_4x_temp(welded_body) : welded_body, 0.0f, false); }
  scene.source_triangles_discarded = discarded_tris;
  head_bvh.build(true); body_bvh.build(true); ext_bvh.build(true);
  const std::array<const TempLiftBvh*, 3> skin_shells{&head_bvh, &body_bvh, &ext_bvh};
  if (!head_bvh.tris.empty() || !body_bvh.tris.empty() || !ext_bvh.tris.empty()) {
    scene.floor_y_m = skin_box.mn.y - 0.0005f;
    LiftGridConfig body_cfg{}; body_cfg.voxel_size = std::clamp(opts.body_voxel_mm * 0.001f, 0.0008f, 0.006f);
    body_cfg.narrow_band_voxels = std::clamp(opts.narrow_band_voxels, 1.8f, 4.0f); body_cfg.prefilter_iters = opts.bspline_prefilter_iters;
    body_cfg.union_blend_k_m = 0.0036f; body_cfg.carve_eyes = scene.eyes.empty() ? nullptr : &scene.eyes;
    scene.body_skin_sdf = lift_hero_sdf_grid_multi(skin_shells, 3, skin_box.mn, skin_box.mx, body_cfg);
    if (opts.build_face_hd) {
      V3f fmin = v3_sub(has_face_box ? face_box.mn : V3f{-0.12f, skin_box.mx.y - 0.30f, -0.14f}, {0.008f, 0.014f, 0.008f});
      V3f fmax = v3_add(has_face_box ? face_box.mx : V3f{0.12f, skin_box.mx.y, 0.14f}, {0.008f, 0.008f, 0.008f});
      scene.head_bmin = to_arr3f(fmin); scene.head_bmax = to_arr3f(fmax);
      LiftGridConfig face_cfg = body_cfg; face_cfg.voxel_size = std::clamp(opts.face_voxel_mm * 0.001f, 0.00035f, 0.002f); face_cfg.union_blend_k_m = 0.0028f;
      const std::array<const TempLiftBvh*, 3> face_shells{&head_bvh, &body_bvh, nullptr};
      scene.face_head_hd_sdf = lift_hero_sdf_grid_multi(face_shells, 2, fmin, fmax, face_cfg);
    }
    if (opts.build_hands_feet_hd) {
      LiftGridConfig ext_cfg = body_cfg; ext_cfg.voxel_size = std::clamp(opts.hands_feet_voxel_mm * 0.001f, 0.0005f, 0.003f); ext_cfg.carve_eyes = nullptr;
      const std::array<const TempLiftBvh*, 3> ext_shells{&ext_bvh, &body_bvh, nullptr};
      for (size_t k = 0u; k < 4u; ++k) { if (!has_ext_box[k]) continue; auto eg = lift_hero_sdf_grid_multi(ext_shells, 2, v3_sub(ext_boxes[k].mn, {0.005f, 0.005f, 0.005f}), v3_add(ext_boxes[k].mx, {0.005f, 0.005f, 0.005f}), ext_cfg); if (eg.valid()) scene.hands_feet_hd_sdf.push_back(std::move(eg)); }
    }
  }
  if (opts.build_garment_layer && has_garment_box && !garment_bvh.tris.empty()) {
    garment_bvh.build(false);
    LiftGridConfig gcfg{}; gcfg.voxel_size = std::clamp(opts.garment_voxel_mm * 0.001f, 0.0005f, 0.003f);
    gcfg.narrow_band_voxels = std::clamp(opts.narrow_band_voxels, 1.8f, 4.0f); gcfg.prefilter_iters = opts.bspline_prefilter_iters;
    gcfg.unsigned_shell = true; gcfg.shell_half_thick_m = std::max(0.00045f, opts.garment_shell_half_mm * 0.001f);
    const std::array<const TempLiftBvh*, 3> gsh{&garment_bvh, nullptr, nullptr};
    scene.garment_sdf = lift_hero_sdf_grid_multi(gsh, 1, garment_box.mn, garment_box.mx, gcfg);
  }
  if (opts.build_scalp_cap_layer && has_cap_box && !scalp_cap_bvh.tris.empty()) {
    scalp_cap_bvh.build(false);
    LiftGridConfig ccfg{}; ccfg.voxel_size = std::clamp(opts.scalp_cap_voxel_mm * 0.001f, 0.0004f, 0.002f);
    ccfg.narrow_band_voxels = 2.0f; ccfg.prefilter_iters = 3; ccfg.unsigned_shell = true;
    ccfg.shell_half_thick_m = std::max(0.00015f, opts.scalp_cap_shell_half_mm * 0.00072f);
    const std::array<const TempLiftBvh*, 3> csh{&scalp_cap_bvh, nullptr, nullptr};
    scene.scalp_cap_sdf = lift_hero_sdf_grid_multi(csh, 1, cap_box.mn, cap_box.mx, ccfg);
  }
  finalize_implicit_hero_scene(scene);
  scene.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return scene;
}

void finalize_implicit_hero_scene(ImplicitHeroScene& scene) {
  Aabb3 glob{}; bool any = false;
  auto grow = [&](V3f a, V3f b) { glob.grow(a); glob.grow(b); any = true; };
  if (scene.body_skin_sdf.valid()) grow(to_v3f(scene.body_skin_sdf.bmin()), to_v3f(scene.body_skin_sdf.bmax()));
  if (scene.face_head_hd_sdf.valid()) grow(to_v3f(scene.face_head_hd_sdf.bmin()), to_v3f(scene.face_head_hd_sdf.bmax()));
  for (const auto& g : scene.hands_feet_hd_sdf) if (g.valid()) grow(to_v3f(g.bmin()), to_v3f(g.bmax()));
  if (scene.garment_sdf.valid()) grow(to_v3f(scene.garment_sdf.bmin()), to_v3f(scene.garment_sdf.bmax()));
  if (scene.scalp_cap_sdf.valid()) grow(to_v3f(scene.scalp_cap_sdf.bmin()), to_v3f(scene.scalp_cap_sdf.bmax()));
  for (const auto& e : scene.eyes) { const float r = e.sclera_radius * e.sclera_x_scale + e.cornea_offset + e.cornea_radius; const V3f c = to_v3f(e.center); grow(v3_sub(c, {r, r, r}), v3_add(c, {r, r, r})); }
  for (const auto& d : scene.fluid_drops) { const float r = std::max(d.radius, hero_drop_height(d)) + d.blend_k + 0.004f; const V3f c = to_v3f(d.center); grow(v3_sub(c, {r, r, r}), v3_add(c, {r, r, r})); }
  build_sah_bvh_parallel(scene.hair_segments.size(), scene.hair_indices, scene.hair_bvh, [&](size_t i, V3f& mn, V3f& mx) {
    const auto& s = scene.hair_segments[i]; const float r = std::max(s.r0, s.r1) + 1.5e-5f;
    mn = v3_sub(v3_min(to_v3f(s.p0), to_v3f(s.p1)), {r, r, r}); mx = v3_add(v3_max(to_v3f(s.p0), to_v3f(s.p1)), {r, r, r});
  });
  if (!scene.hair_bvh.empty()) grow(to_v3f(scene.hair_bvh[0].bmin), to_v3f(scene.hair_bvh[0].bmax));
  if (any) { scene.bmin = to_arr3f(glob.mn); scene.bmax = to_arr3f(glob.mx); }
}

float eval_hero_skin_sdf(const ImplicitHeroScene& scene, const std::array<float, 3>& p_arr, ImplicitHeroEvalResult* out_detail, bool need_grad_and_attr) noexcept {
  const V3f p = to_v3f(p_arr); float d_skin = 1e6f; ImplicitHeroEvalResult det{}; bool handled = false;
  auto try_hd = [&](const ImplicitHeroSdfGrid& hd, ImplicitHeroLayerId lid, float min_feath, float vmul) noexcept {
    if (!hd.valid()) return false;
    const float fdb = sd_aabb(p, to_v3f(hd.bmin()), to_v3f(hd.bmax()));
    if (fdb >= 0.0f) return false;
    const float feath = std::max(min_feath, hd.voxel_size * vmul), df = eval_hero_grid_sdf(hd, p, lid, &det, need_grad_and_attr);
    if ((0.0f - fdb) >= feath || !scene.body_skin_sdf.valid()) { d_skin = df; return true; }
    ImplicitHeroEvalResult bdet{};
    const float db = eval_hero_grid_sdf(scene.body_skin_sdf, p, ImplicitHeroLayerId::BodySkin, &bdet, need_grad_and_attr);
    const float u_bl = clamp01f((0.0f - fdb) / feath);
    const float bl = u_bl * u_bl * u_bl * (u_bl * (u_bl * 6.0f - 15.0f) + 10.0f);
    d_skin = mixf(db, df, bl);
    if (need_grad_and_attr) {
      det.distance = d_skin; det.grad = to_arr3f(v3_mix(to_v3f(bdet.grad), to_v3f(det.grad), bl));
      if (bl < 0.5f) { det.u_uv = bdet.u_uv; det.v_uv = bdet.v_uv; det.ao = bdet.ao; det.mat_id = bdet.mat_id; det.flags = bdet.flags; det.layer = bdet.layer; }
      if (bl > 0.001f && bl < 0.999f) det.flags |= 8u;  // Flag C2 feather band for exact tetrahedral gradient!
    }
    return true;
  };
  handled = try_hd(scene.face_head_hd_sdf, ImplicitHeroLayerId::FaceHeadHd, 0.010f, 8.0f);
  if (!handled) for (const auto& hg : scene.hands_feet_hd_sdf) if (try_hd(hg, ImplicitHeroLayerId::HandsFeetHd, 0.0055f, 5.5f)) { handled = true; break; }
  if (!handled && scene.body_skin_sdf.valid()) d_skin = eval_hero_grid_sdf(scene.body_skin_sdf, p, ImplicitHeroLayerId::BodySkin, &det, need_grad_and_attr);
  if (!scene.csg_cuts.empty() && d_skin < 0.05f) {
    float bcb = 0.0f, bcd = 0.0f;
    for (const auto& cut : scene.csg_cuts) {
      float dm = 0.0f, nd = 0.0f, h = 0.0f;
      hero_smax_cubic(d_skin, 0.0f - eval_hero_csg_cut_sdf(cut, p, dm), cut.bevel_k, nd, h);
      if (h > bcb) { bcb = h; bcd = dm; } d_skin = nd;
    }
    if (need_grad_and_attr) {
      det.distance = d_skin; det.cut_blend = bcb; det.cut_depth_m = bcd;
      if (bcb > 0.35f) { using M = bs::anatomy::BoneMaterialKind; det.mat_id = static_cast<uint8_t>((bcd > 0.0055f) ? M::SkeletalMuscleBelly : ((bcd > 0.0022f) ? M::SubcutaneousAdipose : M::LipMucosa)); det.flags &= static_cast<uint8_t>(~1u); }
    }
  }
  if (out_detail != nullptr) { det.distance = d_skin; *out_detail = det; }
  return d_skin;
}
float eval_hero_garment_sdf(const ImplicitHeroScene& scene, const std::array<float, 3>& p_arr, ImplicitHeroEvalResult* out_detail, bool need_grad_and_attr) noexcept {
  if (!scene.garment_sdf.valid()) { if (out_detail != nullptr) { *out_detail = {}; out_detail->distance = 1e6f; } return 1e6f; }
  return eval_hero_grid_sdf(scene.garment_sdf, to_v3f(p_arr), ImplicitHeroLayerId::Garment, out_detail, need_grad_and_attr);
}
float eval_hero_scalp_cap_sdf(const ImplicitHeroScene& scene, const std::array<float, 3>& p_arr, ImplicitHeroEvalResult* out_detail, bool need_grad_and_attr) noexcept {
  if (!scene.scalp_cap_sdf.valid()) { if (out_detail != nullptr) { *out_detail = {}; out_detail->distance = 1e6f; } return 1e6f; }
  return eval_hero_grid_sdf(scene.scalp_cap_sdf, to_v3f(p_arr), ImplicitHeroLayerId::Hair, out_detail, need_grad_and_attr);
}
float eval_hero_solid_sdf(const ImplicitHeroScene& scene, const std::array<float, 3>& p_arr, ImplicitHeroEvalResult* out_detail, bool need_grad_and_attr, bool include_fluids) noexcept {
  ImplicitHeroEvalResult sdet{}, gdet{}, cdet{};
  const float ds = eval_hero_skin_sdf(scene, p_arr, need_grad_and_attr ? &sdet : nullptr, need_grad_and_attr);
  const float dg = eval_hero_garment_sdf(scene, p_arr, need_grad_and_attr ? &gdet : nullptr, need_grad_and_attr);
  float d_solid = (dg < ds) ? dg : ds; ImplicitHeroEvalResult win = (dg < ds) ? gdet : sdet;
  if (scene.scalp_cap_sdf.valid()) { const float dc = eval_hero_scalp_cap_sdf(scene, p_arr, need_grad_and_attr ? &cdet : nullptr, need_grad_and_attr); if (dc < d_solid) { d_solid = dc; win = cdet; } }
  if (include_fluids && !scene.fluid_drops.empty()) {
    const V3f p = to_v3f(p_arr); float dfl = 1e6f, kfl = 0.0012f; int32_t bidx = -1;
    for (size_t i = 0u; i < scene.fluid_drops.size(); ++i) { const float di = eval_hero_fluid_drop_sdf(scene.fluid_drops[i], p); if (di < dfl) { dfl = di; kfl = scene.fluid_drops[i].blend_k; bidx = static_cast<int32_t>(i); } }
    if (dfl < 1e5f) {
      float nd = 0.0f, h = 0.0f; hero_smin_cubic(d_solid, dfl, std::max(0.0002f, kfl), nd, h); d_solid = nd;
      if (need_grad_and_attr) {
        win.distance = d_solid; win.fluid_coverage = h; win.fluid_drop_index = (h > 0.08f) ? bidx : -1;
        if (h > 0.45f) { win.layer = ImplicitHeroLayerId::Fluid; win.mat_id = static_cast<uint8_t>(bs::anatomy::BoneMaterialKind::TearDropletRefractive); }
      }
    }
  }
  if (out_detail != nullptr) { win.distance = d_solid; *out_detail = win; }
  return d_solid;
}

}  // namespace bs::render
