// SPDX-License-Identifier: AGPL-3.0-only
/**
 * True 100% Zero-Triangle (Triangle-Free) Implicit SDF Graphics Rendering Engine (`bs_render`).
 *
 * Implements C2 smooth-min/max (`smin_cubic`/`smax_cubic`), Path A pure analytic articulated
 * human SDFs, Path B sparse narrow-band C2 tricubic B-spline lifting (discarding ALL triangles),
 * zero-triangle hair capsule BVH + Marschner shading, exact analytic cornea/iris eyes,
 * sessile biofluid drops/puddles/filaments with Fresnel + Snell + Beer-Lambert + caustics,
 * smooth CSG soft-tissue incisions, and multi-threaded over-relaxed sphere tracing + AgX.
 */
#include "render/implicit_sdf_renderer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>

#include "core/parallel_for.h"

namespace bs::render {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 1.0f / kPi;
constexpr float kDegToRad = kPi / 180.0f;

// Strict no-unary-minus Vec3 helper (unary operator- is intentionally omitted).
struct Vec3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
inline Vec3 to_v3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
inline std::array<float, 3> to_arr3(Vec3 v) noexcept { return {v.x, v.y, v.z}; }
inline Vec3 v3_add(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 v3_sub(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 v3_neg(Vec3 a) noexcept { return {0.0f - a.x, 0.0f - a.y, 0.0f - a.z}; }
inline Vec3 v3_scale(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 v3_mul(Vec3 a, Vec3 b) noexcept { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline Vec3 v3_min(Vec3 a, Vec3 b) noexcept { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 v3_max(Vec3 a, Vec3 b) noexcept { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline float v3_dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 v3_cross(Vec3 a, Vec3 b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float v3_len2(Vec3 a) noexcept { return v3_dot(a, a); }
inline float v3_len(Vec3 a) noexcept { return std::sqrt(std::max(0.0f, v3_dot(a, a))); }
inline Vec3 v3_norm(Vec3 a, Vec3 fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l2 = v3_dot(a, a);
  return (l2 > 1e-16f) ? v3_scale(a, 1.0f / std::sqrt(l2)) : fb;
}
inline Vec3 v3_lerp(Vec3 a, Vec3 b, float t) noexcept { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }
inline Vec3 v3_clamp(Vec3 v, float lo, float hi) noexcept { return {std::clamp(v.x, lo, hi), std::clamp(v.y, lo, hi), std::clamp(v.z, lo, hi)}; }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float mix_f(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline float luma3(Vec3 c) noexcept { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
inline bool is_finite3(Vec3 v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}
inline float sign_nz(float x) noexcept { return (x < 0.0f) ? -1.0f : 1.0f; }

inline void build_onb(Vec3 n, Vec3& t, Vec3& b) noexcept {
  const float s = (n.z >= 0.0f) ? 1.0f : -1.0f, a = -1.0f / (s + n.z), bb = n.x * n.y * a;
  t = {1.0f + s * n.x * n.x * a, s * bb, 0.0f - s * n.x};
  b = {bb, s + n.y * n.y * a, 0.0f - n.y};
}
inline Vec3 reflect_dir(Vec3 inc, Vec3 n) noexcept { return v3_sub(inc, v3_scale(n, 2.0f * v3_dot(inc, n))); }
inline bool refract_dir(Vec3 inc, Vec3 n, float eta, Vec3& out_t) noexcept {
  const float cosi = v3_dot(v3_neg(inc), n), k = 1.0f - eta * eta * (1.0f - cosi * cosi);
  if (k < 0.0f) return false;
  out_t = v3_norm(v3_add(v3_scale(inc, eta), v3_scale(n, eta * cosi - std::sqrt(k))));
  return true;
}

inline float hash31(Vec3 p) noexcept {
  const float s = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453123f;
  return s - std::floor(s);
}
inline float vnoise3(Vec3 p) noexcept {
  const Vec3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
  Vec3 f{p.x - i.x, p.y - i.y, p.z - i.z};
  f = {f.x * f.x * (3.0f - 2.0f * f.x), f.y * f.y * (3.0f - 2.0f * f.y), f.z * f.z * (3.0f - 2.0f * f.z)};
  const float nx00 = mix_f(hash31(i), hash31({i.x + 1.0f, i.y, i.z}), f.x);
  const float nx10 = mix_f(hash31({i.x, i.y + 1.0f, i.z}), hash31({i.x + 1.0f, i.y + 1.0f, i.z}), f.x);
  const float nx01 = mix_f(hash31({i.x, i.y, i.z + 1.0f}), hash31({i.x + 1.0f, i.y, i.z + 1.0f}), f.x);
  const float nx11 = mix_f(hash31({i.x, i.y + 1.0f, i.z + 1.0f}), hash31({i.x + 1.0f, i.y + 1.0f, i.z + 1.0f}), f.x);
  return mix_f(mix_f(nx00, nx10, f.y), mix_f(nx01, nx11, f.y), f.z);
}

inline float sd_aabb_dist(Vec3 p, Vec3 bmin, Vec3 bmax) noexcept {
  const Vec3 c = v3_scale(v3_add(bmin, bmax), 0.5f), h = v3_scale(v3_sub(bmax, bmin), 0.5f);
  const Vec3 q{std::fabs(p.x - c.x) - h.x, std::fabs(p.y - c.y) - h.y, std::fabs(p.z - c.z) - h.z};
  return v3_len({std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)}) +
         std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
}

// ---------------------------------------------------------------------------
// Analytic SDF Primitives, Sparse C2 Tricubic Volume, BioFluid & CSG Cuts
// ---------------------------------------------------------------------------

inline float eval_primitive_sdf(const ImplicitPrimitive& pr, Vec3 p) noexcept {
  const Vec3 p0 = to_v3(pr.p0);
  if (pr.kind == ImplicitPrimitiveKind::Sphere) return v3_len(v3_sub(p, p0)) - pr.r0;
  if (pr.kind == ImplicitPrimitiveKind::Capsule) {
    const Vec3 pa = v3_sub(p, p0), ba = v3_sub(to_v3(pr.p1), p0);
    const float b2 = v3_dot(ba, ba), h = (b2 > 1e-12f) ? clamp01(v3_dot(pa, ba) / b2) : 0.0f;
    return v3_len(v3_sub(pa, v3_scale(ba, h))) - pr.r0;
  }
  if (pr.kind == ImplicitPrimitiveKind::RoundedCone) {
    const Vec3 p1 = to_v3(pr.p1), ba = v3_sub(p1, p0);
    const float l2 = v3_dot(ba, ba);
    if (l2 < 1e-10f) return v3_len(v3_sub(p, p0)) - std::max(pr.r0, pr.r1);
    const float rr = pr.r0 - pr.r1, a2 = l2 - rr * rr;
    if (a2 <= 1e-10f) return (pr.r0 >= pr.r1) ? (v3_len(v3_sub(p, p0)) - pr.r0) : (v3_len(v3_sub(p, p1)) - pr.r1);
    const float il2 = 1.0f / l2;
    const Vec3 pa = v3_sub(p, p0);
    const float y = v3_dot(pa, ba), z = y - l2;
    const Vec3 xv = v3_sub(v3_scale(pa, l2), v3_scale(ba, y));
    const float x2 = v3_dot(xv, xv), y2 = y * y * l2, z2 = z * z * l2, k = sign_nz(rr) * rr * rr * x2;
    if (sign_nz(z) * a2 * z2 > k) return std::sqrt(std::max(0.0f, x2 + z2)) * il2 - pr.r1;
    if (sign_nz(y) * a2 * y2 < k) return std::sqrt(std::max(0.0f, x2 + y2)) * il2 - pr.r0;
    return (std::sqrt(std::max(0.0f, x2 * a2 * il2)) + y * rr) * il2 - pr.r0;
  }
  const Vec3 rel = v3_sub(p, p0);
  const Vec3 q{v3_dot(rel, to_v3(pr.axis_x)), v3_dot(rel, to_v3(pr.axis_y)), v3_dot(rel, to_v3(pr.axis_z))};
  if (pr.kind == ImplicitPrimitiveKind::Torus) {
    const float qxz = std::sqrt(q.x * q.x + q.z * q.z) - pr.r0;
    return std::sqrt(qxz * qxz + q.y * q.y) - pr.r1;
  }
  const Vec3 rad{std::max(1e-4f, pr.p1[0]), std::max(1e-4f, pr.p1[1]), std::max(1e-4f, pr.p1[2])};
  if (pr.kind == ImplicitPrimitiveKind::Ellipsoid) {
    const float k0 = v3_len({q.x / rad.x, q.y / rad.y, q.z / rad.z});
    if (k0 < 1e-6f) return 0.0f - std::min(rad.x, std::min(rad.y, rad.z));
    const float k1 = v3_len({q.x / (rad.x * rad.x), q.y / (rad.y * rad.y), q.z / (rad.z * rad.z)});
    return k0 * (k0 - 1.0f) / std::max(k1, 1e-8f);
  }
  const float e1 = std::clamp(pr.e1, 0.45f, 2.0f), e2 = std::clamp(pr.e2, 0.45f, 2.0f);
  const float p2 = 2.0f / e2, p1 = 2.0f / e1;
  const float ux = std::fabs(q.x) / rad.x + 1e-7f, uy = std::fabs(q.y) / rad.y + 1e-7f, uz = std::fabs(q.z) / rad.z + 1e-7f;
  const float axz = std::pow(ux, p2) + std::pow(uz, p2), rxz = std::pow(axz, e2 / e1), stot = rxz + std::pow(uy, p1);
  const float fv = std::pow(stot, 0.5f * e1), df = 0.5f * e1 * std::pow(stot, 0.5f * e1 - 1.0f);
  const float dr = (e2 / e1) * std::pow(axz, e2 / e1 - 1.0f);
  const float gx = df * dr * p2 * std::pow(ux, p2 - 1.0f) / rad.x;
  const float gz = df * dr * p2 * std::pow(uz, p2 - 1.0f) / rad.z;
  const float gy = df * p1 * std::pow(uy, p1 - 1.0f) / rad.y;
  const float gmag = std::max(std::sqrt(gx * gx + gy * gy + gz * gz), 1.0f / std::max(rad.x, std::max(rad.y, rad.z)));
  const float d_est = (fv - 1.0f) / gmag;
  return (d_est > 0.0f) ? (d_est * 0.85f) : d_est;
}

inline void bspline_cubic_weights(float t, float w[4]) noexcept {
  const float om = 1.0f - t, t2 = t * t, t3 = t2 * t;
  w[0] = (om * om * om) * (1.0f / 6.0f);
  w[1] = (3.0f * t3 - 6.0f * t2 + 4.0f) * (1.0f / 6.0f);
  w[2] = (0.0f - 3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) * (1.0f / 6.0f);
  w[3] = t3 * (1.0f / 6.0f);
}

inline float eval_brick_tricubic(const ImplicitSdfBrick& brick, float ux, float uy, float uz) noexcept {
  const int ix = std::clamp(static_cast<int>(std::floor(ux)), 0, kImplicitBrickInterior - 1);
  const int iy = std::clamp(static_cast<int>(std::floor(uy)), 0, kImplicitBrickInterior - 1);
  const int iz = std::clamp(static_cast<int>(std::floor(uz)), 0, kImplicitBrickInterior - 1);
  float wx[4], wy[4], wz[4];
  bspline_cubic_weights(clamp01(ux - static_cast<float>(ix)), wx);
  bspline_cubic_weights(clamp01(uy - static_cast<float>(iy)), wy);
  bspline_cubic_weights(clamp01(uz - static_cast<float>(iz)), wz);
  const float* c = brick.coeffs.data();
  float acc = 0.0f;
  for (int dz = 0; dz < 4; ++dz) {
    float sy = 0.0f;
    const int zo = (iz + dz) * (kImplicitBrickPadded * kImplicitBrickPadded);
    for (int dy = 0; dy < 4; ++dy) {
      const int yzo = zo + (iy + dy) * kImplicitBrickPadded + ix;
      sy += wy[dy] * (wx[0] * c[yzo] + wx[1] * c[yzo + 1] + wx[2] * c[yzo + 2] + wx[3] * c[yzo + 3]);
    }
    acc += wz[dz] * sy;
  }
  return acc;
}

inline uint32_t encode_brick_mat(Vec3 alb, uint32_t mat_id) noexcept {
  const uint32_t r = static_cast<uint32_t>(std::clamp(std::lround(clamp01(alb.x) * 255.0f), 0L, 255L));
  const uint32_t g = static_cast<uint32_t>(std::clamp(std::lround(clamp01(alb.y) * 255.0f), 0L, 255L));
  const uint32_t b = static_cast<uint32_t>(std::clamp(std::lround(clamp01(alb.z) * 255.0f), 0L, 255L));
  return r | (g << 8u) | (b << 16u) | ((mat_id & 0xFFu) << 24u);
}

inline float eval_sparse_grid_sdf(const ImplicitSparseSdfGrid& g, Vec3 p, Vec3* out_alb = nullptr, uint32_t* out_mat = nullptr) noexcept {
  if (!g.valid()) return 1e6f;
  const float d_box = sd_aabb_dist(p, to_v3(g.bmin()), to_v3(g.bmax()));
  if (d_box > 0.0f) return d_box + g.voxel_size * 0.5f;
  const float inv_vs = 1.0f / g.voxel_size;
  const float gx = (p.x - g.origin[0]) * inv_vs, gy = (p.y - g.origin[1]) * inv_vs, gz = (p.z - g.origin[2]) * inv_vs;
  const float fbx = gx * 0.125f, fby = gy * 0.125f, fbz = gz * 0.125f;
  const int bx = std::clamp(static_cast<int>(std::floor(fbx)), 0, g.nbx - 1);
  const int by = std::clamp(static_cast<int>(std::floor(fby)), 0, g.nby - 1);
  const int bz = std::clamp(static_cast<int>(std::floor(fbz)), 0, g.nbz - 1);
  const int32_t bi = g.brick_indices[static_cast<size_t>((bz * g.nby + by) * g.nbx + bx)];
  if (bi >= 0) {
    const float ux = gx - static_cast<float>(bx * 8), uy = gy - static_cast<float>(by * 8), uz = gz - static_cast<float>(bz * 8);
    const ImplicitSdfBrick& br = g.bricks[static_cast<size_t>(bi)];
    if (out_alb != nullptr || out_mat != nullptr) {
      const int ix = std::clamp(static_cast<int>(std::floor(ux)), 0, 7);
      const int iy = std::clamp(static_cast<int>(std::floor(uy)), 0, 7);
      const int iz = std::clamp(static_cast<int>(std::floor(uz)), 0, 7);
      const uint32_t pk = br.rgba8[static_cast<size_t>((iz * 8 + iy) * 8 + ix)];
      if (out_alb != nullptr) *out_alb = {(pk & 255u) / 255.0f, ((pk >> 8u) & 255u) / 255.0f, ((pk >> 16u) & 255u) / 255.0f};
      if (out_mat != nullptr) *out_mat = (pk >> 24u) & 255u;
    }
    return eval_brick_tricubic(br, ux, uy, uz);
  }
  const int cx = g.nbx + 1, cy = g.nby + 1;
  const float tx = clamp01(fbx - static_cast<float>(bx)), ty = clamp01(fby - static_cast<float>(by)), tz = clamp01(fbz - static_cast<float>(bz));
  auto cv = [&](int x, int y, int z) noexcept { return g.coarse_corner_sdf[static_cast<size_t>((z * cy + y) * cx + x)]; };
  const float dc = mix_f(mix_f(mix_f(cv(bx, by, bz), cv(bx + 1, by, bz), tx), mix_f(cv(bx, by + 1, bz), cv(bx + 1, by + 1, bz), tx), ty),
                         mix_f(mix_f(cv(bx, by, bz + 1), cv(bx + 1, by, bz + 1), tx), mix_f(cv(bx, by + 1, bz + 1), cv(bx + 1, by + 1, bz + 1), tx), ty), tz);
  const float smag = std::max(g.voxel_size * 1.5f, std::fabs(dc) - g.voxel_size * 3.6f);
  return (dc >= 0.0f) ? smag : (0.0f - smag);
}

inline float resolve_drop_height(const ImplicitFluidDrop& d) noexcept {
  if (d.height > 1e-5f) return d.height;
  const float th = std::clamp(d.contact_angle_deg, 20.0f, 145.0f) * kDegToRad;
  return std::max(d.radius * 0.12f, d.radius * (1.0f - std::cos(th)) / std::max(0.25f, std::sin(th)));
}

inline float eval_fluid_drop_sdf(const ImplicitFluidDrop& d, Vec3 p) noexcept {
  const Vec3 c = to_v3(d.center), n = v3_norm(to_v3(d.surface_normal), {0.0f, 1.0f, 0.0f});
  const float R = std::max(1e-4f, d.radius), H = resolve_drop_height(d);
  const float rs = (R * R + H * H) / (2.0f * H);
  const float dsph = v3_len(v3_sub(p, v3_add(c, v3_scale(n, H - rs)))) - rs;
  const float dbase = (0.0f - v3_dot(v3_sub(p, c), n)) - H * 0.25f;
  float od = 0.0f, oh = 0.0f;
  smax_cubic(dsph, dbase, std::min(R, H) * 0.18f, od, oh);
  return od;
}

inline float eval_fluid_puddle_sdf(const ImplicitFluidPuddle& pd, Vec3 p) noexcept {
  const Vec3 c = to_v3(pd.center), n = v3_norm(to_v3(pd.normal), {0.0f, 1.0f, 0.0f});
  Vec3 tx{}, tz{}; build_onb(n, tx, tz);
  const Vec3 rel = v3_sub(p, c);
  const float lx = v3_dot(rel, tx) / std::max(1e-4f, pd.radius_x), lz = v3_dot(rel, tz) / std::max(1e-4f, pd.radius_z);
  const float rell = (std::sqrt(lx * lx + lz * lz) - 1.0f) * std::min(pd.radius_x, pd.radius_z);
  const float dy = std::fabs(v3_dot(rel, n) - 0.5f * pd.thickness) - 0.5f * pd.thickness;
  const float rr = std::min(pd.thickness * 0.45f, 0.002f);
  const float qx = std::max(rell + rr, 0.0f), qy = std::max(dy + rr, 0.0f);
  return std::sqrt(qx * qx + qy * qy) + std::min(std::max(rell + rr, dy + rr), 0.0f) - rr;
}

inline float eval_fluid_filament_sdf(const ImplicitFluidFilament& fl, Vec3 p) noexcept {
  const Vec3 p0 = to_v3(fl.p0), p1 = to_v3(fl.p1);
  const Vec3 pm = v3_sub(v3_scale(v3_add(p0, p1), 0.5f), {0.0f, fl.sag, 0.0f});
  const Vec3 pa = v3_sub(v3_lerp(p0, p1, 0.25f), {0.0f, fl.sag * 0.75f, 0.0f});
  const Vec3 pb = v3_sub(v3_lerp(p0, p1, 0.75f), {0.0f, fl.sag * 0.75f, 0.0f});
  auto seg = [&](Vec3 a, Vec3 b, float ra, float rb) noexcept {
    const Vec3 ap = v3_sub(p, a), ab = v3_sub(b, a);
    const float t = clamp01(v3_dot(ap, ab) / std::max(v3_dot(ab, ab), 1e-10f));
    return v3_len(v3_sub(ap, v3_scale(ab, t))) - mix_f(ra, rb, t);
  };
  const float rq = mix_f(fl.r_ends, fl.r_mid, 0.65f), k = std::max(fl.r_mid * 1.2f, 0.0008f);
  float da = 0.0f, db = 0.0f, dc = 0.0f, ht = 0.0f;
  smin_cubic(seg(p0, pa, fl.r_ends, rq), seg(pa, pm, rq, fl.r_mid), k, da, ht);
  smin_cubic(seg(pm, pb, fl.r_mid, rq), seg(pb, p1, rq, fl.r_ends), k, db, ht);
  smin_cubic(da, db, k, dc, ht);
  return dc;
}

inline float eval_csg_cut_sdf(const ImplicitCsgCut& cut, Vec3 p, float& out_depth_m) noexcept {
  const Vec3 p0 = to_v3(cut.p0), p1 = to_v3(cut.p1), ddir = v3_norm(to_v3(cut.depth_dir), {0.0f, 0.0f, -1.0f});
  const Vec3 seg = v3_sub(p1, p0);
  const float l2 = v3_dot(seg, seg), s = (l2 > 1e-10f) ? clamp01(v3_dot(v3_sub(p, p0), seg) / l2) : 0.5f;
  const Vec3 rel = v3_sub(p, v3_add(p0, v3_scale(seg, s)));
  const float zin = v3_dot(rel, ddir), xlat = v3_len(v3_sub(rel, v3_scale(ddir, zin)));
  const float taper = std::sin(kPi * std::clamp(s, 0.02f, 0.98f));
  const float ds = std::max(0.001f, cut.depth * (0.20f + 0.80f * taper));
  const float ws = std::max(0.0004f, cut.half_width * taper * (1.0f - 0.58f * clamp01(zin / ds)));
  out_depth_m = std::max(0.0f, zin);
  const float dx = xlat - ws, dz = std::max(zin - ds, -0.04f - zin);
  const float rx = std::max(dx, 0.0f), rz = std::max(dz, 0.0f);
  // Conservative 0.68x Lipschitz scale guarantees smooth over-relaxed tracing along steep tapered cut lips.
  return (std::sqrt(rx * rx + rz * rz) + std::min(std::max(dx, dz), 0.0f)) * 0.68f;
}

inline void eval_solid_body(const ImplicitScene& scene, Vec3 p, ImplicitSdfSample& out, bool fetch_mat = true) noexcept {
  float d_acc = 1e6f, rough = 0.46f, sss = 1.0f, cc = 0.12f, met = 0.0f;
  Vec3 alb{0.62f, 0.43f, 0.35f};
  uint32_t mid = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HumanSkin);

  for (const auto& pr : scene.primitives) {
    if (d_acc < 1e5f && pr.blend_op != ImplicitBlendOp::SmoothIntersect) {
      const float lb = sd_aabb_dist(p, to_v3(pr.bmin), to_v3(pr.bmax));
      if (pr.blend_op == ImplicitBlendOp::SmoothSubtract) { if (lb > pr.blend_k + 0.02f) continue; }
      else if (lb > d_acc + pr.blend_k + 0.002f) continue;
    }
    const float dp = eval_primitive_sdf(pr, p);
    if (d_acc > 1e5f) {
      d_acc = dp;
      if (fetch_mat) { alb = to_v3(pr.albedo_linear); rough = pr.roughness; sss = pr.sss_strength; cc = pr.clearcoat; met = pr.metallic; mid = pr.mat_id; }
    } else if (pr.blend_op == ImplicitBlendOp::SmoothUnion) {
      float nd = 0.0f, h = 0.0f; smin_cubic(d_acc, dp, pr.blend_k, nd, h); d_acc = nd;
      if (fetch_mat) {
        alb = v3_lerp(alb, to_v3(pr.albedo_linear), h); rough = mix_f(rough, pr.roughness, h);
        sss = mix_f(sss, pr.sss_strength, h); cc = mix_f(cc, pr.clearcoat, h); met = mix_f(met, pr.metallic, h);
        if (h > 0.5f) mid = pr.mat_id;
      }
    } else if (pr.blend_op == ImplicitBlendOp::SmoothSubtract) {
      float nd = 0.0f, h = 0.0f; smax_cubic(d_acc, 0.0f - dp, pr.blend_k, nd, h); d_acc = nd;
    } else if (pr.blend_op == ImplicitBlendOp::SmoothIntersect) {
      float nd = 0.0f, h = 0.0f; smax_cubic(d_acc, dp, pr.blend_k, nd, h); d_acc = nd;
    } else if (dp < d_acc) {
      d_acc = dp;
      if (fetch_mat) { alb = to_v3(pr.albedo_linear); rough = pr.roughness; sss = pr.sss_strength; cc = pr.clearcoat; met = pr.metallic; mid = pr.mat_id; }
    }
  }

  if (scene.body_volume.valid()) {
    Vec3 valb = alb; uint32_t vmid = mid;
    float dv = eval_sparse_grid_sdf(scene.body_volume, p, fetch_mat ? &valb : nullptr, fetch_mat ? &vmid : nullptr);
    if (scene.focus_volume.valid()) {
      const float fdb = sd_aabb_dist(p, to_v3(scene.focus_volume.bmin()), to_v3(scene.focus_volume.bmax()));
      if (fdb < 0.0f) {
        Vec3 falb = valb; uint32_t fmid = vmid;
        const float df = eval_sparse_grid_sdf(scene.focus_volume, p, fetch_mat ? &falb : nullptr, fetch_mat ? &fmid : nullptr);
        const float bl = clamp01((0.0f - fdb) / std::max(0.01f, scene.focus_volume.voxel_size * 4.0f));
        dv = mix_f(dv, df, bl);
        if (fetch_mat) { valb = v3_lerp(valb, falb, bl); if (bl > 0.5f) vmid = fmid; }
      }
    }
    if (d_acc > 1e5f || dv < d_acc) {
      d_acc = dv;
      if (fetch_mat) {
        alb = valb; mid = vmid; rough = (mid == 41u) ? 0.45f : ((mid == 44u) ? 0.24f : 0.52f);
        sss = (mid == 41u || mid == 44u) ? 1.0f : 0.15f; cc = (mid == 41u) ? 0.14f : ((mid == 44u) ? 0.48f : 0.08f); met = 0.0f;
      }
    }
  }

  float bcb = 0.0f, bcd = 0.0f, bbl = 0.0f;
  for (const auto& cut : scene.csg_cuts) {
    float dm = 0.0f, nd = 0.0f, h = 0.0f;
    const float dc = eval_csg_cut_sdf(cut, p, dm);
    smax_cubic(d_acc, 0.0f - dc, cut.bevel_k, nd, h);
    if (h > bcb) { bcb = h; bcd = dm; bbl = cut.bleeding_01; }
    d_acc = nd;
  }
  if (fetch_mat && bcb > 0.01f) {
    const float lob = vnoise3(v3_scale(p, 420.0f));
    const float stri = 0.5f + 0.5f * std::sin(p.x * 520.0f + p.y * 180.0f + lob * 2.2f);
    const Vec3 c_der{0.80f, 0.43f, 0.39f}, c_fat = v3_scale({0.88f, 0.67f, 0.22f}, 0.84f + 0.28f * lob);
    const Vec3 c_mus = v3_scale({0.46f, 0.075f, 0.070f}, 0.82f + 0.28f * stri);
    const float wf = smoothstep01(0.0014f, 0.0028f, bcd), wm = smoothstep01(0.0052f, 0.0074f, bcd);
    Vec3 cst = v3_lerp(v3_lerp(c_der, c_fat, wf), c_mus, wm);
    if (bbl > 0.01f) cst = v3_lerp(cst, {0.22f, 0.015f, 0.015f}, smoothstep01(0.0065f, 0.0105f, bcd) * bbl * 0.72f);
    alb = v3_lerp(alb, cst, bcb); rough = mix_f(rough, mix_f(0.32f, 0.16f, wm), bcb);
    cc = mix_f(cc, mix_f(0.40f, 0.86f, wm), bcb); sss = mix_f(sss, 0.55f, bcb);
  }
  out.distance = d_acc; out.albedo_linear = to_arr3(alb); out.roughness = rough;
  out.sss_strength = sss; out.clearcoat = cc; out.metallic = met; out.mat_id = mid;
  out.cut_depth_m = bcd; out.cut_blend = bcb;
}

inline void eval_scene_full(
    const ImplicitScene& scene, Vec3 p, ImplicitSdfSample& out,
    bool fetch_mat = true, BioFluidOpticalKind* out_fkind = nullptr, float* out_fmod = nullptr) noexcept {
  eval_solid_body(scene, p, out, fetch_mat);
  out.fluid_coverage = 0.0f; out.fluid_drop_index = -1;
  if (scene.fluid_drops.empty() && scene.fluid_puddles.empty() && scene.fluid_filaments.empty()) return;

  float dfl = 1e6f, kfl = 0.0012f, bmod = 0.0f;
  int32_t bdrop = -1; BioFluidOpticalKind bkind = BioFluidOpticalKind::Water;
  auto acc_fl = [&](float d, float bk, int32_t di, BioFluidOpticalKind fk, float fm) noexcept {
    if (dfl > 1e5f) { dfl = d; kfl = bk; bdrop = di; bkind = fk; bmod = fm; }
    else {
      float nd = 0.0f, h = 0.0f; smin_cubic(dfl, d, std::max(kfl, bk), nd, h); dfl = nd;
      if (h > 0.5f) { kfl = bk; bdrop = di; bkind = fk; bmod = fm; }
    }
  };
  for (size_t i = 0u; i < scene.fluid_drops.size(); ++i) {
    const auto& dr = scene.fluid_drops[i];
    acc_fl(eval_fluid_drop_sdf(dr, p), dr.blend_k, static_cast<int32_t>(i), dr.fluid_kind, dr.clinical_mod_01);
  }
  for (const auto& pd : scene.fluid_puddles) acc_fl(eval_fluid_puddle_sdf(pd, p), pd.blend_k, -1, pd.fluid_kind, pd.clinical_mod_01);
  for (const auto& fl : scene.fluid_filaments) acc_fl(eval_fluid_filament_sdf(fl, p), fl.blend_k, -1, fl.fluid_kind, fl.clinical_mod_01);

  if (dfl < 1e5f) {
    if (out.distance > 1e5f) { out.distance = dfl; out.fluid_coverage = 1.0f; out.fluid_drop_index = bdrop; }
    else {
      float nd = 0.0f, h = 0.0f; smin_cubic(out.distance, dfl, std::max(0.0002f, kfl), nd, h);
      out.distance = nd; out.fluid_coverage = h; out.fluid_drop_index = (h > 0.05f) ? bdrop : -1;
    }
    if (out_fkind != nullptr) *out_fkind = bkind;
    if (out_fmod != nullptr) *out_fmod = bmod;
  }
}

inline float eval_scene_dist(const ImplicitScene& scene, Vec3 p, uint64_t& evals) noexcept {
  ++evals; ImplicitSdfSample t{}; eval_scene_full(scene, p, t, false); return t.distance;
}
inline float eval_solid_dist(const ImplicitScene& scene, Vec3 p, uint64_t& evals) noexcept {
  ++evals; ImplicitSdfSample t{}; eval_solid_body(scene, p, t, false); return t.distance;
}

// ---------------------------------------------------------------------------
// Zero-Triangle Hair Capsule BVH & Analytic Eye Intersectors
// ---------------------------------------------------------------------------

inline bool hit_aabb(Vec3 ro, Vec3 invd, Vec3 mn, Vec3 mx, float t0, float t1, float& ot_en, float& ot_ex) noexcept {
  const float tx0 = (mn.x - ro.x) * invd.x, tx1 = (mx.x - ro.x) * invd.x;
  const float ty0 = (mn.y - ro.y) * invd.y, ty1 = (mx.y - ro.y) * invd.y;
  const float tz0 = (mn.z - ro.z) * invd.z, tz1 = (mx.z - ro.z) * invd.z;
  const float en = std::max(std::min(tx0, tx1), std::max(std::min(ty0, ty1), std::min(tz0, tz1)));
  const float ex = std::min(std::max(tx0, tx1), std::min(std::max(ty0, ty1), std::max(tz0, tz1)));
  if (ex < std::max(en, t0) || en >= t1) return false;
  ot_en = std::max(en, t0); ot_ex = std::min(ex, t1); return true;
}

// Generic median-split flat AABB BVH builder (shared by zero-triangle hair capsules & temporary Path-B lifter).
template <typename NodeT, typename GetBoundsFn>
void build_median_aabb_bvh(size_t n, std::vector<uint32_t>& indices, std::vector<NodeT>& nodes, GetBoundsFn&& get_bounds) {
  nodes.clear(); indices.clear();
  if (n == 0u) return;
  indices.resize(n); std::iota(indices.begin(), indices.end(), 0u);
  std::vector<Vec3> cmin(n), cmax(n), ccen(n);
  for (size_t i = 0u; i < n; ++i) { get_bounds(i, cmin[i], cmax[i]); ccen[i] = v3_scale(v3_add(cmin[i], cmax[i]), 0.5f); }
  nodes.reserve(n * 2u); nodes.push_back({});
  struct Task { uint32_t ni, f, c; };
  std::vector<Task> st{{0u, 0u, static_cast<uint32_t>(n)}};
  while (!st.empty()) {
    const Task t = st.back(); st.pop_back();
    Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f}, pm{1e30f, 1e30f, 1e30f}, px{-1e30f, -1e30f, -1e30f};
    for (uint32_t i = 0u; i < t.c; ++i) {
      const uint32_t id = indices[t.f + i];
      mn = v3_min(mn, cmin[id]); mx = v3_max(mx, cmax[id]); pm = v3_min(pm, ccen[id]); px = v3_max(px, ccen[id]);
    }
    nodes[t.ni].bmin = to_arr3(mn); nodes[t.ni].bmax = to_arr3(mx);
    const Vec3 ext = v3_sub(px, pm);
    if (t.c <= 4u || (ext.x < 1e-6f && ext.y < 1e-6f && ext.z < 1e-6f)) { nodes[t.ni].left_first = t.f; nodes[t.ni].count = t.c; continue; }
    int ax = (ext.y > ext.x) ? 1 : 0; if (ext.z > ((ax == 1) ? ext.y : ext.x)) ax = 2;
    const float mid = 0.5f * ((ax == 0) ? (pm.x + px.x) : ((ax == 1) ? (pm.y + px.y) : (pm.z + px.z)));
    auto it = std::partition(indices.begin() + static_cast<ptrdiff_t>(t.f), indices.begin() + static_cast<ptrdiff_t>(t.f + t.c),
                             [&](uint32_t id) { return ((ax == 0) ? ccen[id].x : ((ax == 1) ? ccen[id].y : ccen[id].z)) < mid; });
    uint32_t lc = static_cast<uint32_t>(it - (indices.begin() + static_cast<ptrdiff_t>(t.f)));
    if (lc == 0u || lc == t.c) lc = t.c / 2u;
    const uint32_t ln = static_cast<uint32_t>(nodes.size()); nodes.push_back({}); nodes.push_back({});
    nodes[t.ni].left_first = ln; nodes[t.ni].count = 0u;
    st.push_back({ln + 1u, t.f + lc, t.c - lc}); st.push_back({ln, t.f, lc});
  }
}

void build_hair_capsule_bvh(ImplicitScene& scene) {
  build_median_aabb_bvh(scene.hair_segments.size(), scene.hair_indices, scene.hair_bvh, [&](size_t i, Vec3& mn, Vec3& mx) {
    const auto& s = scene.hair_segments[i]; const float r = std::max(s.r0, s.r1) + 1e-5f;
    mn = v3_sub(v3_min(to_v3(s.p0), to_v3(s.p1)), {r, r, r}); mx = v3_add(v3_max(to_v3(s.p0), to_v3(s.p1)), {r, r, r});
  });
}

struct HairHit { bool hit = false; float t = 1e30f, s = 0.0f; uint32_t idx = 0u; Vec3 n{}, tang{}; };
inline HairHit trace_hair(const ImplicitScene& scene, Vec3 ro, Vec3 rd, Vec3 invd, float t0, float tmax) noexcept {
  HairHit best{}; best.t = tmax;
  if (scene.hair_bvh.empty()) return best;
  float te = 0.0f, tx = 0.0f;
  if (!hit_aabb(ro, invd, to_v3(scene.hair_bvh[0].bmin), to_v3(scene.hair_bvh[0].bmax), t0, best.t, te, tx)) return best;
  uint32_t st[48]; int sp = 0; uint32_t cur = 0u;
  for (int g = 0; g < 4096; ++g) {
    const auto& nd = scene.hair_bvh[cur];
    if (nd.count > 0u) {
      for (uint32_t i = 0u; i < nd.count; ++i) {
        const uint32_t si = scene.hair_indices[nd.left_first + i];
        const auto& seg = scene.hair_segments[si];
        const Vec3 p0 = to_v3(seg.p0), a = v3_sub(to_v3(seg.p1), p0);
        const float l2 = v3_dot(a, a); if (l2 < 1e-12f) continue;
        const float il = 1.0f / std::sqrt(l2); const Vec3 tg = v3_scale(a, il);
        const float dd = v3_dot(rd, tg), aq = 1.0f - dd * dd; if (aq < 1e-6f) continue;
        const Vec3 w0 = v3_sub(ro, p0); const float wdt = v3_dot(w0, tg);
        const Vec3 dp = v3_sub(rd, v3_scale(tg, dd)), wp = v3_sub(w0, v3_scale(tg, wdt));
        const float tmid = (0.0f - v3_dot(wp, dp)) / aq, isin = 1.0f / std::sqrt(aq), rmax = std::max(seg.r0, seg.r1);
        if (tmid + rmax * isin <= t0 || tmid - rmax * isin >= best.t) continue;
        const float sm = (wdt + tmid * dd) * il; if (sm < -0.02f || sm > 1.02f) continue;
        const float rs = mix_f(seg.r0, seg.r1, clamp01(sm));
        const Vec3 qp = v3_add(wp, v3_scale(dp, tmid)); const float d2 = v3_dot(qp, qp); if (d2 >= rs * rs) continue;
        const float dt = std::sqrt(std::max(0.0f, rs * rs - d2)) * isin;
        float th = tmid - dt; if (th <= t0) th = tmid + dt;
        if (th <= t0 || th >= best.t) continue;
        const float sh = clamp01((wdt + th * dd) * il);
        Vec3 rv = v3_sub(v3_add(ro, v3_scale(rd, th)), v3_add(p0, v3_scale(a, sh)));
        rv = v3_sub(rv, v3_scale(tg, v3_dot(rv, tg)));
        Vec3 nc = (v3_len2(rv) > 1e-16f) ? v3_norm(rv) : v3_norm(v3_neg(dp));
        if (v3_dot(nc, rd) > 0.0f) nc = v3_neg(nc);
        best = {true, th, sh, si, nc, tg};
      }
      if (sp == 0) { break; } else { cur = st[--sp]; }
    } else {
      const uint32_t c0 = nd.left_first, c1 = c0 + 1u; float e0 = 0.0f, x0 = 0.0f, e1 = 0.0f, x1 = 0.0f;
      const bool h0 = hit_aabb(ro, invd, to_v3(scene.hair_bvh[c0].bmin), to_v3(scene.hair_bvh[c0].bmax), t0, best.t, e0, x0);
      const bool h1 = hit_aabb(ro, invd, to_v3(scene.hair_bvh[c1].bmin), to_v3(scene.hair_bvh[c1].bmax), t0, best.t, e1, x1);
      if (h0 && h1) { if (e0 <= e1) { if (sp < 48) st[sp++] = c1; cur = c0; } else { if (sp < 48) st[sp++] = c0; cur = c1; } }
      else if (h0) cur = c0; else if (h1) cur = c1; else { if (sp == 0) { break; } else { cur = st[--sp]; } }
    }
  }
  return best;
}

inline bool hit_sphere(Vec3 ro, Vec3 rd, Vec3 c, float r, float t0, float t1, float& ot) noexcept {
  const Vec3 oc = v3_sub(ro, c); const float b = v3_dot(oc, rd), disc = b * b - (v3_dot(oc, oc) - r * r);
  if (disc < 0.0f) return false;
  const float sd = std::sqrt(disc); float t = (0.0f - b) - sd; if (t <= t0) t = (0.0f - b) + sd;
  if (t <= t0 || t >= t1) return false;
  ot = t; return true;
}

struct EyeHit { bool hit = false, is_cornea = false; float t = 1e30f; uint32_t idx = 0u; Vec3 pos{}, n{}; };
inline EyeHit trace_eyes(const ImplicitScene& scene, Vec3 ro, Vec3 rd, float t0, float tmax) noexcept {
  EyeHit best{}; best.t = tmax;
  for (size_t i = 0u; i < scene.eyes.size(); ++i) {
    const auto& e = scene.eyes[i];
    const Vec3 ec = to_v3(e.center), gz = v3_norm(to_v3(e.gaze_dir), {0.0f, 0.0f, 1.0f});
    const Vec3 cc = v3_add(ec, v3_scale(gz, e.cornea_offset));
    float ts = 0.0f, tc = 0.0f;
    if (hit_sphere(ro, rd, ec, e.sclera_radius, t0, best.t, ts)) {
      const Vec3 ps = v3_add(ro, v3_scale(rd, ts));
      best = {true, false, ts, static_cast<uint32_t>(i), ps, v3_norm(v3_sub(ps, ec))};
    }
    if (hit_sphere(ro, rd, cc, e.cornea_radius, t0, best.t, tc)) {
      const Vec3 pc = v3_add(ro, v3_scale(rd, tc));
      if (v3_dot(v3_sub(pc, ec), gz) > e.sclera_radius * 0.62f) {
        best = {true, true, tc, static_cast<uint32_t>(i), pc, v3_norm(v3_sub(pc, cc))};
      }
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Studio Lighting, Shadows, AO, SSS, Caustics, Dual-Lobe GGX, Marschner, AgX
// ---------------------------------------------------------------------------

struct StudioRig { Vec3 kd, kc, fd, fc, rd, rc; };
inline Vec3 rot_yaw(Vec3 d, float deg) noexcept {
  const float r = deg * kDegToRad, c = std::cos(r), s = std::sin(r);
  return {d.x * c + d.z * s, d.y, (0.0f - d.x) * s + d.z * c};
}
inline StudioRig make_rig(float yaw) noexcept {
  return {v3_norm(rot_yaw({-0.52f, 0.56f, 0.64f}, yaw - 28.0f)), {3.10f, 2.98f, 2.86f},
          v3_norm(rot_yaw({ 0.78f, 0.20f, 0.59f}, yaw - 28.0f)), {0.72f, 0.78f, 0.88f},
          v3_norm(rot_yaw({-0.46f, 0.52f, -0.72f}, yaw - 28.0f)), {1.55f, 1.52f, 1.48f}};
}
inline Vec3 eval_env(Vec3 dir, const StudioRig& rig, const ImplicitRenderOptions& opt) noexcept {
  Vec3 col = v3_lerp(to_v3(opt.bg_bottom_linear), to_v3(opt.bg_top_linear), clamp01(dir.y * 0.5f + 0.5f));
  const float kd = std::max(0.0f, v3_dot(dir, rig.kd)), rd = std::max(0.0f, v3_dot(dir, rig.rd)), fd = std::max(0.0f, v3_dot(dir, rig.fd));
  col = v3_add(col, v3_scale(rig.kc, 0.65f * std::pow(kd, 14.0f) + 0.08f * std::pow(kd, 3.0f)));
  col = v3_add(col, v3_scale(rig.rc, 0.45f * std::pow(rd, 12.0f)));
  return v3_add(col, v3_scale(rig.fc, 0.14f * std::pow(fd, 4.0f)));
}
inline float ggx_d(float ndh, float a) noexcept { const float a2 = a * a, d = ndh * ndh * (a2 - 1.0f) + 1.0f; return a2 / std::max(1e-7f, kPi * d * d); }
inline float smith_g(float ndv, float ndl, float a) noexcept {
  const float a2 = a * a;
  return 0.5f / std::max(1e-6f, ndl * std::sqrt(a2 + (1.0f - a2) * ndv * ndv) + ndv * std::sqrt(a2 + (1.0f - a2) * ndl * ndl));
}
inline float schlick_f(float c, float f0) noexcept { const float m = clamp01(1.0f - c), m2 = m * m; return f0 + (1.0f - f0) * (m2 * m2 * m); }

// Soft shadows trace solid body only so transparent fluids refract light via caustics instead of opaque shadowing!
inline float eval_soft_shadow(const ImplicitScene& scene, Vec3 ro, Vec3 rd, float t0, float tmax, float ks, uint64_t& ev) noexcept {
  float res = 1.0f, t = t0, prev = 1e20f;
  for (int i = 0; i < 36 && t < tmax; ++i) {
    const float h = eval_solid_dist(scene, v3_add(ro, v3_scale(rd, t)), ev);
    if (h < 1e-4f) return 0.0f;
    const float y = (i == 0) ? 0.0f : (h * h / std::max(1e-6f, 2.0f * prev));
    res = std::min(res, ks * std::sqrt(std::max(0.0f, h * h - y * y)) / std::max(1e-4f, t - y));
    prev = h; t += std::clamp(h, 0.004f, 0.25f);
    if (res < 0.005f) return 0.0f;
  }
  return clamp01(res);
}

inline float eval_ao(const ImplicitScene& scene, Vec3 p, Vec3 n, uint64_t& ev) noexcept {
  constexpr float kD[5] = {0.008f, 0.020f, 0.045f, 0.095f, 0.180f};
  float occ = 0.0f, w = 0.55f;
  for (int i = 0; i < 5; ++i) {
    const float d = eval_solid_dist(scene, v3_add(p, v3_scale(n, kD[i])), ev);
    occ += w * std::max(0.0f, kD[i] - d) / kD[i]; w *= 0.62f;
  }
  return clamp01(1.0f - 0.92f * occ);
}

inline Vec3 eval_sss(const ImplicitScene& scene, Vec3 p, Vec3 n, Vec3 ldir, Vec3 vdir, float sss_s, uint64_t& ev) noexcept {
  if (sss_s <= 0.02f) return {0.0f, 0.0f, 0.0f};
  constexpr float kD[4] = {0.004f, 0.011f, 0.024f, 0.046f};
  float thin = 0.0f, wsum = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const float di = eval_solid_dist(scene, v3_sub(p, v3_scale(n, kD[i])), ev);
    const float dl = eval_solid_dist(scene, v3_add(p, v3_scale(ldir, kD[i])), ev);
    const float wi = 1.0f / static_cast<float>(i + 1);
    thin += wi * (0.45f * clamp01((di + kD[i]) / (1.5f * kD[i])) + 0.55f * clamp01((dl + kD[i]) / (1.5f * kD[i])));
    wsum += wi;
  }
  thin = clamp01(thin / std::max(1e-4f, wsum));
  const float back = std::pow(clamp01(v3_dot(vdir, v3_neg(v3_add(ldir, v3_scale(n, 0.35f))))), 2.5f);
  const float rim = std::pow(clamp01(1.0f - std::max(0.0f, v3_dot(n, vdir))), 2.2f);
  const float g = sss_s * thin * (0.28f + 0.95f * back + 0.25f * rim);
  return {g * 0.92f, g * 0.26f, g * 0.14f};
}

inline Vec3 eval_caustics(const ImplicitScene& scene, Vec3 p, Vec3 n, Vec3 ldir) noexcept {
  Vec3 mul{1.0f, 1.0f, 1.0f};
  for (const auto& dr : scene.fluid_drops) {
    const Vec3 c = to_v3(dr.center), rel = v3_sub(p, c);
    const float R = std::max(1e-4f, dr.radius);
    if (v3_len2(rel) > 9.0f * R * R) continue;
    const Vec3 ns = v3_norm(to_v3(dr.surface_normal), n);
    const float ln = std::max(0.18f, v3_dot(ldir, ns)), H = resolve_drop_height(dr);
    const Vec3 ltan = v3_sub(ldir, v3_scale(ns, v3_dot(ldir, ns)));
    const float ltl = v3_len(ltan);
    const Vec3 opp = (ltl > 1e-4f) ? v3_scale(ltan, -1.0f / ltl) : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 trel = v3_sub(rel, v3_scale(ns, v3_dot(rel, ns)));
    const Vec3 shs = v3_scale(ltan, (0.0f - H * 0.65f) / ln), dsh = v3_sub(trel, shs);
    const float rsh = v3_len(dsh) / R, sh_att = 1.0f - 0.54f * std::exp(0.0f - rsh * rsh * 2.4f);
    const BioFluidOpticalParams fp = make_biofluid_optical_params(dr.fluid_kind, dr.clinical_mod_01);
    const auto tr = evaluate_beer_lambert_transmittance(fp, 2.0f * H);
    const float rc = v3_len(v3_sub(trel, v3_scale(shs, 1.18f))) / R;
    const float along = v3_dot(dsh, opp) / R, perp = v3_len(v3_sub(dsh, v3_scale(opp, v3_dot(dsh, opp)))) / R;
    const float ring = std::exp(0.0f - ((rc - 0.36f) / 0.24f) * ((rc - 0.36f) / 0.24f));
    const float cres = ring * smoothstep01(-0.10f, 0.42f, along) * std::exp(0.0f - perp * perp * 2.2f);
    const float lgain = clamp01((fp.ior - 1.15f) * 3.8f) * 2.45f;
    mul.x *= (sh_att + lgain * cres * tr[0]);
    mul.y *= (sh_att + lgain * cres * tr[1]);
    mul.z *= (sh_att + lgain * cres * tr[2]);
  }
  return mul;
}

inline Vec3 eval_pbr(Vec3 alb, float rgh, float cc, float met, float sss, Vec3 n, Vec3 wo, Vec3 wi, Vec3 lcol, Vec3 sss_g) noexcept {
  const float ndlr = v3_dot(n, wi), ndl = std::max(0.0f, ndlr), ndv = std::max(1e-4f, v3_dot(n, wo));
  const float wrap = 0.24f * sss, wndl = clamp01((ndlr + wrap) / (1.0f + wrap));
  const float tb = smoothstep01(-0.22f, 0.14f, ndlr) * (1.0f - smoothstep01(0.14f, 0.52f, ndlr)) * sss;
  const Vec3 tt{1.0f + 0.22f * tb, 1.0f - 0.06f * tb, 1.0f - 0.16f * tb};
  Vec3 diff = v3_mul(v3_add(v3_scale(v3_mul(alb, tt), kInvPi * (1.0f - met) * wndl), v3_mul(alb, sss_g)), lcol);
  if (ndl <= 0.0f) return diff;
  const Vec3 h = v3_norm(v3_add(wo, wi));
  const float ndh = std::max(0.0f, v3_dot(n, h)), vdh = std::max(0.0f, v3_dot(wo, h)), a = std::max(0.025f, rgh * rgh);
  const float f0s = mix_f(0.028f, 0.80f, met);
  const Vec3 f0 = v3_lerp({f0s, f0s, f0s}, alb, met);
  const float om = clamp01(1.0f - vdh), f5 = om * om * om * om * om;
  const Vec3 f{f0.x + (1.0f - f0.x) * f5, f0.y + (1.0f - f0.y) * f5, f0.z + (1.0f - f0.z) * f5};
  Vec3 spec = v3_mul(v3_scale(f, std::min(16.0f, ggx_d(ndh, a) * smith_g(ndv, ndl, a)) * ndl), lcol);
  if (cc > 0.01f) spec = v3_add(spec, v3_scale(lcol, cc * schlick_f(vdh, 0.04f) * std::min(22.0f, ggx_d(ndh, 0.045f) * smith_g(ndv, ndl, 0.045f)) * ndl));
  return v3_add(diff, spec);
}

inline Vec3 shade_solid(
    const ImplicitScene& sc, Vec3 p, Vec3 ng, Vec3 wo, const ImplicitSdfSample& sp,
    const StudioRig& rig, const ImplicitRenderOptions& opt, uint64_t& ev) noexcept {
  Vec3 n = ng;
  if (opt.enable_micro_pores && sp.mat_id == 41u && opt.pore_strength > 1e-4f) {
    Vec3 t{}, b{}; build_onb(ng, t, b); const Vec3 ps = v3_scale(p, 290.0f);
    const float gx = vnoise3(v3_add(ps, v3_scale(t, 0.22f))) - vnoise3(v3_sub(ps, v3_scale(t, 0.22f)));
    const float gy = vnoise3(v3_add(ps, v3_scale(b, 0.22f))) - vnoise3(v3_sub(ps, v3_scale(b, 0.22f)));
    n = v3_norm(v3_sub(v3_sub(ng, v3_scale(t, gx * opt.pore_strength)), v3_scale(b, gy * opt.pore_strength)), ng);
  }
  const float ao = opt.enable_ao ? eval_ao(sc, p, ng, ev) : 1.0f;
  const float sh = opt.enable_soft_shadows ? eval_soft_shadow(sc, v3_add(p, v3_scale(ng, 0.0018f)), rig.kd, 0.004f, 3.0f, opt.soft_shadow_k, ev) : 1.0f;
  const Vec3 cmul = sc.fluid_drops.empty() ? Vec3{1.0f, 1.0f, 1.0f} : eval_caustics(sc, p, ng, rig.kd);
  const Vec3 sk = opt.enable_sss ? eval_sss(sc, p, ng, rig.kd, wo, sp.sss_strength, ev) : Vec3{};
  const Vec3 sr = opt.enable_sss ? eval_sss(sc, p, ng, rig.rd, wo, sp.sss_strength, ev) : Vec3{};
  const Vec3 alb = to_v3(sp.albedo_linear);
  Vec3 rad = eval_pbr(alb, sp.roughness, sp.clearcoat, sp.metallic, sp.sss_strength, n, wo, rig.kd, v3_mul(v3_scale(rig.kc, sh), cmul), sk);
  rad = v3_add(rad, eval_pbr(alb, sp.roughness, sp.clearcoat, sp.metallic, sp.sss_strength, n, wo, rig.fd, v3_scale(rig.fc, ao), {}));
  rad = v3_add(rad, eval_pbr(alb, sp.roughness, sp.clearcoat, sp.metallic, sp.sss_strength, n, wo, rig.rd, rig.rc, sr));
  const Vec3 envd = eval_env(n, rig, opt), envs = eval_env(reflect_dir(v3_neg(wo), n), rig, opt);
  const float fe = schlick_f(std::max(0.0f, v3_dot(n, wo)), mix_f(0.03f, 0.70f, sp.metallic));
  rad = v3_add(rad, v3_scale(v3_mul(alb, envd), 0.38f * ao * (1.0f - sp.metallic)));
  return v3_add(rad, v3_scale(envs, (fe * (1.0f - sp.roughness * 0.7f) + sp.clearcoat * 0.35f) * ao * 0.55f));
}

inline Vec3 shade_eye(const ImplicitEye& eye, const EyeHit& eh, Vec3 rd, const StudioRig& rig, const ImplicitRenderOptions& opt) noexcept {
  const Vec3 wo = v3_neg(rd), ec = to_v3(eye.center), gz = v3_norm(to_v3(eye.gaze_dir), {0.0f, 0.0f, 1.0f});
  Vec3 up = v3_norm(v3_sub(to_v3(eye.up_dir), v3_scale(gz, v3_dot(to_v3(eye.up_dir), gz))), {0.0f, 1.0f, 0.0f});
  const Vec3 rt = v3_norm(v3_cross(up, gz)); up = v3_cross(gz, rt);
  const Vec3 sc_col = to_v3(eye.sclera_color_linear);
  if (!eh.is_cornea) {
    return v3_add(v3_add(eval_pbr(sc_col, 0.16f, 0.88f, 0.0f, 0.25f, eh.n, wo, rig.kd, rig.kc, {}),
                         eval_pbr(sc_col, 0.16f, 0.88f, 0.0f, 0.25f, eh.n, wo, rig.fd, rig.fc, {})),
                  v3_scale(v3_mul(sc_col, eval_env(eh.n, rig, opt)), 0.42f));
  }
  const float fc = evaluate_biofluid_fresnel(std::max(0.0f, v3_dot(eh.n, wo)), eye.cornea_ior);
  const Vec3 hk = v3_norm(v3_add(wo, rig.kd));
  const float gl = std::min(36.0f, ggx_d(std::max(0.0f, v3_dot(eh.n, hk)), 0.018f)) * std::max(0.0f, v3_dot(eh.n, rig.kd)) * 0.06f;
  const Vec3 spc = v3_add(v3_scale(eval_env(reflect_dir(rd, eh.n), rig, opt), fc * 1.4f), v3_scale(rig.kc, gl * (0.25f + fc)));
  Vec3 refr = rd; (void)refract_dir(rd, eh.n, 1.0f / std::max(1.01f, eye.cornea_ior), refr);
  const Vec3 ic = v3_add(ec, v3_scale(gz, std::sqrt(std::max(1e-6f, eye.sclera_radius * eye.sclera_radius - eye.iris_radius * eye.iris_radius))));
  const float den = v3_dot(refr, gz);
  const Vec3 pi = (std::fabs(den) > 1e-5f) ? v3_add(eh.pos, v3_scale(refr, std::clamp(v3_dot(v3_sub(ic, eh.pos), gz) / den, 0.0f, 0.015f))) : eh.pos;
  const Vec3 irel = v3_sub(pi, ic); const float ix = v3_dot(irel, rt), iy = v3_dot(irel, up);
  const float rn = std::sqrt(ix * ix + iy * iy) / std::max(1e-4f, eye.iris_radius), pr = eye.pupil_radius / std::max(1e-4f, eye.iris_radius);
  Vec3 ialb{0.002f, 0.002f, 0.003f};
  if (rn >= pr) {
    if (rn <= 1.04f) {
      const float ang = std::atan2(iy, ix);
      const float fib = 0.55f + 0.30f * std::sin(ang * 36.0f + rn * 7.0f) + 0.15f * std::cos(ang * 68.0f - rn * 11.0f);
      ialb = v3_lerp(v3_scale(to_v3(eye.iris_color_linear), (0.68f + 0.60f * fib) * (1.0f - 0.62f * smoothstep01(0.80f, 1.02f, rn)) * smoothstep01(pr, pr + 0.06f, rn)),
                     sc_col, smoothstep01(0.96f, 1.04f, rn));
    } else ialb = sc_col;
  }
  const Vec3 irad = v3_add(v3_scale(v3_mul(ialb, rig.kc), kInvPi * std::max(0.15f, v3_dot(gz, rig.kd)) * 1.15f),
                           v3_scale(v3_mul(ialb, rig.fc), kInvPi * 0.65f));
  return v3_add(spc, v3_scale(irad, 1.0f - fc));
}

inline Vec3 shade_hair(const ImplicitHairSegment& seg, const HairHit& hh, Vec3 wo, const StudioRig& rig, const ImplicitRenderOptions& opt) noexcept {
  const Vec3 alb = to_v3(seg.albedo_linear); const float ao = mix_f(seg.ao0, seg.ao1, hh.s);
  const float br = std::clamp(0.17f + 0.18f * seg.roughness, 0.16f, 0.34f), sto = std::clamp(v3_dot(wo, hh.tang), -0.999f, 0.999f);
  const Vec3 lds[3] = {rig.kd, rig.fd, rig.rd}, lcs[3] = {rig.kc, rig.fc, rig.rc};
  Vec3 rad{};
  for (int k = 0; k < 3; ++k) {
    const float sti = std::clamp(v3_dot(lds[k], hh.tang), -0.999f, 0.999f), th = 0.5f * (std::asin(sti) + std::asin(sto));
    const float rl = std::exp(0.0f - ((th + 0.055f) / br) * ((th + 0.055f) / br));
    const float trt = std::exp(0.0f - ((th - 0.082f) / (br * 1.55f)) * ((th - 0.082f) / (br * 1.55f)));
    const float tt = std::exp(0.0f - ((th - 0.025f) / (br * 1.15f)) * ((th - 0.025f) / (br * 1.15f)));
    const float wr = clamp01((v3_dot(hh.n, lds[k]) + 0.45f) / 1.45f);
    const Vec3 sum = v3_add(v3_add(v3_scale(alb, kInvPi * 0.55f * wr), v3_scale({0.46f, 0.44f, 0.41f}, 0.42f * rl * wr)),
                            v3_add(v3_scale(alb, 0.78f * trt * wr), v3_scale(alb, 0.52f * tt * clamp01(0.5f - 0.5f * v3_dot(lds[k], wo)))));
    rad = v3_add(rad, v3_mul(sum, lcs[k]));
  }
  return v3_scale(v3_add(rad, v3_scale(v3_mul(alb, eval_env(hh.n, rig, opt)), 0.25f)), 0.45f + 0.55f * ao);
}

inline Vec3 tonemap_agx_srgb(Vec3 x) noexcept {
  x = {std::max(0.0f, x.x), std::max(0.0f, x.y), std::max(0.0f, x.z)};
  auto enc = [](float c) noexcept {
    const float t = clamp01((std::log2(std::max(c, 1e-6f)) + 12.47393f) / 16.50000f), t2 = t * t, t4 = t2 * t2;
    return 15.5f * t4 * t2 - 40.14f * t4 * t + 31.96f * t4 - 6.868f * t2 * t + 0.4298f * t2 + 0.1191f * t - 0.00232f;
  };
  const Vec3 v{enc(0.84247906f * x.x + 0.07843360f * x.y + 0.07922375f * x.z),
               enc(0.04232824f * x.x + 0.87846864f * x.y + 0.07916613f * x.z),
               enc(0.04237565f * x.x + 0.07843360f * x.y + 0.87914297f * x.z)};
  const Vec3 o = v3_clamp({1.19687901f * v.x - 0.09802088f * v.y - 0.09902974f * v.z,
                           -0.05289685f * v.x + 1.15190313f * v.y - 0.09896118f * v.z,
                           -0.05297164f * v.x - 0.09804345f * v.y + 1.15107367f * v.z}, 0.0f, 1.0f);
  const float l0 = luma3(o);
  const float ls = (l0 < 0.5f) ? (0.5f * std::pow(std::max(0.0f, 2.0f * l0), 1.18f)) : (1.0f - 0.5f * std::pow(std::max(0.0f, 2.0f * (1.0f - l0)), 1.18f));
  return v3_clamp(v3_scale(o, (l0 > 1e-5f) ? (ls / l0) : 1.0f), 0.0f, 1.0f);
}

// ---------------------------------------------------------------------------
// Over-Relaxed Sphere Tracing + 5-Step Bisection + 4-Tap Tetrahedron Normal
// ---------------------------------------------------------------------------

struct SphereHit { bool hit = false; float t = 1e30f; Vec3 pos{}; };
inline SphereHit sphere_trace(const ImplicitScene& sc, Vec3 ro, Vec3 rd, Vec3 invd, float t0, float tmax, const ImplicitRenderOptions& opt, uint64_t& ev) noexcept {
  SphereHit res{}; float ten = t0, tex = tmax;
  if (!hit_aabb(ro, invd, v3_sub(to_v3(sc.bmin), {0.08f, 0.08f, 0.08f}), v3_add(to_v3(sc.bmax), {0.08f, 0.08f, 0.08f}), t0, tmax, ten, tex)) return res;
  const float omega = std::clamp(opt.over_relaxation, 1.0f, 1.6f), eps = std::max(1e-5f, opt.hit_epsilon);
  float t = ten, pr = 0.0f, sl = 0.0f, tp = ten;
  for (int k = 0; k < opt.max_steps && t < tex; ++k) {
    const float sr = eval_scene_dist(sc, v3_add(ro, v3_scale(rd, t)), ev), r = std::fabs(sr);
    if (omega > 1.0f && k > 0 && (pr + r) < sl) { t = tp + pr; sl = 0.0f; pr = 0.0f; continue; }
    if (sr < eps) {
      if (sr < 0.0f && tp < t) {
        float lo = tp, hi = t;
        for (int b = 0; b < opt.bisection_steps; ++b) {
          const float mid = 0.5f * (lo + hi);
          if (eval_scene_dist(sc, v3_add(ro, v3_scale(rd, mid)), ev) > 0.0f) lo = mid; else hi = mid;
        }
        t = 0.5f * (lo + hi);
      }
      return {true, t, v3_add(ro, v3_scale(rd, t))};
    }
    tp = t; pr = r; sl = r * omega; t += std::max(eps * 0.5f, sl);
  }
  return res;
}

inline Vec3 tetra_normal(const ImplicitScene& sc, Vec3 p, float h, uint64_t& ev, bool solid_only = false) noexcept {
  auto f = [&](Vec3 q) noexcept { return solid_only ? eval_solid_dist(sc, q, ev) : eval_scene_dist(sc, q, ev); };
  const float d0 = f({p.x + h, p.y - h, p.z - h}), d1 = f({p.x - h, p.y - h, p.z + h});
  const float d2 = f({p.x - h, p.y + h, p.z - h}), d3 = f({p.x + h, p.y + h, p.z + h});
  return v3_norm({d0 - d1 - d2 + d3, (0.0f - d0) - d1 + d2 + d3, (0.0f - d0) + d1 - d2 + d3}, {0.0f, 1.0f, 0.0f});
}

// ---------------------------------------------------------------------------
// Path A FK Helpers & Path B Temporary Local Mesh-to-SDF Lifter
// ---------------------------------------------------------------------------

struct Mat3 { Vec3 c0{1, 0, 0}, c1{0, 1, 0}, c2{0, 0, 1}; };
inline Vec3 m3_v(const Mat3& m, Vec3 v) noexcept {
  return {m.c0.x * v.x + m.c1.x * v.y + m.c2.x * v.z, m.c0.y * v.x + m.c1.y * v.y + m.c2.y * v.z, m.c0.z * v.x + m.c1.z * v.y + m.c2.z * v.z};
}
inline Mat3 m3_mul(const Mat3& a, const Mat3& b) noexcept { return {m3_v(a, b.c0), m3_v(a, b.c1), m3_v(a, b.c2)}; }
inline Mat3 m3_euler(const std::array<float, 3>& d) noexcept {
  const float cx = std::cos(d[0] * kDegToRad), sx = std::sin(d[0] * kDegToRad);
  const float cy = std::cos(d[1] * kDegToRad), sy = std::sin(d[1] * kDegToRad);
  const float cz = std::cos(d[2] * kDegToRad), sz = std::sin(d[2] * kDegToRad);
  return m3_mul({{cz, sz, 0}, {0.0f - sz, cz, 0}, {0, 0, 1}},
                m3_mul({{cy, 0, 0.0f - sy}, {0, 1, 0}, {sy, 0, cy}}, {{1, 0, 0}, {0, cx, sx}, {0, 0.0f - sx, cx}}));
}
struct JointXf { Vec3 pos{}; Mat3 rot{}; };
inline Vec3 xf_pt(const JointXf& x, Vec3 l) noexcept { return v3_add(x.pos, m3_v(x.rot, l)); }
inline float bend_rad(const std::array<float, 3>& d) noexcept { return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) * kDegToRad; }

inline void compute_prim_aabb(ImplicitPrimitive& pr) noexcept {
  const float pad = pr.blend_k + 0.005f; Vec3 mn{}, mx{};
  if (pr.kind == ImplicitPrimitiveKind::Sphere) {
    const float r = pr.r0 + pad; mn = v3_sub(to_v3(pr.p0), {r, r, r}); mx = v3_add(to_v3(pr.p0), {r, r, r});
  } else if (pr.kind == ImplicitPrimitiveKind::Capsule || pr.kind == ImplicitPrimitiveKind::RoundedCone) {
    const float r = std::max(pr.r0, pr.r1) + pad;
    mn = v3_sub(v3_min(to_v3(pr.p0), to_v3(pr.p1)), {r, r, r}); mx = v3_add(v3_max(to_v3(pr.p0), to_v3(pr.p1)), {r, r, r});
  } else {
    const float r = ((pr.kind == ImplicitPrimitiveKind::Torus) ? (pr.r0 + pr.r1) : std::max(pr.p1[0], std::max(pr.p1[1], pr.p1[2]))) + pad;
    mn = v3_sub(to_v3(pr.p0), {r, r, r}); mx = v3_add(to_v3(pr.p0), {r, r, r});
  }
  pr.bmin = to_arr3(mn); pr.bmax = to_arr3(mx);
}

struct TempTri { Vec3 p0, p1, p2, n0, n1, n2, fn, alb, bmin, bmax; uint32_t mat_id = 41u; };

inline Vec3 mat_albedo(uint32_t m) noexcept {
  switch (m) {
    case 41u: return {0.64f, 0.44f, 0.35f}; case 44u: return {0.72f, 0.36f, 0.36f};
    case 47u: return {0.13f, 0.17f, 0.28f}; case 188u: case 190u: return {0.26f, 0.40f, 0.56f};
    case 36u: case 100u: return {0.48f, 0.11f, 0.10f}; case 40u: return {0.80f, 0.62f, 0.24f};
    case 0u: case 3u: return {0.80f, 0.75f, 0.66f}; default: return {0.62f, 0.48f, 0.40f};
  }
}

inline float pt_aabb_d2(Vec3 p, const std::array<float, 3>& mn, const std::array<float, 3>& mx) noexcept {
  const float dx = std::max(0.0f, std::max(mn[0] - p.x, p.x - mx[0]));
  const float dy = std::max(0.0f, std::max(mn[1] - p.y, p.y - mx[1]));
  const float dz = std::max(0.0f, std::max(mn[2] - p.z, p.z - mx[2]));
  return dx * dx + dy * dy + dz * dz;
}

inline float closest_pt_tri(const TempTri& tr, Vec3 p, Vec3& oq, Vec3& on) noexcept {
  const Vec3 ab = v3_sub(tr.p1, tr.p0), ac = v3_sub(tr.p2, tr.p0), ap = v3_sub(p, tr.p0);
  const float d1 = v3_dot(ab, ap), d2 = v3_dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) { oq = tr.p0; on = tr.n0; return v3_len2(v3_sub(p, oq)); }
  const Vec3 bp = v3_sub(p, tr.p1); const float d3 = v3_dot(ab, bp), d4 = v3_dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) { oq = tr.p1; on = tr.n1; return v3_len2(v3_sub(p, oq)); }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(1e-12f, d1 - d3); oq = v3_add(tr.p0, v3_scale(ab, v)); on = v3_norm(v3_lerp(tr.n0, tr.n1, v), tr.fn); return v3_len2(v3_sub(p, oq));
  }
  const Vec3 cp = v3_sub(p, tr.p2); const float d5 = v3_dot(ab, cp), d6 = v3_dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) { oq = tr.p2; on = tr.n2; return v3_len2(v3_sub(p, oq)); }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(1e-12f, d2 - d6); oq = v3_add(tr.p0, v3_scale(ac, w)); on = v3_norm(v3_lerp(tr.n0, tr.n2, w), tr.fn); return v3_len2(v3_sub(p, oq));
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
    oq = v3_add(tr.p1, v3_scale(v3_sub(tr.p2, tr.p1), w)); on = v3_norm(v3_lerp(tr.n1, tr.n2, w), tr.fn); return v3_len2(v3_sub(p, oq));
  }
  const float den = 1.0f / std::max(1e-12f, va + vb + vc), v = vb * den, w = vc * den, u = 1.0f - v - w;
  oq = v3_add(tr.p0, v3_add(v3_scale(ab, v), v3_scale(ac, w)));
  on = v3_norm(v3_add(v3_scale(tr.n0, u), v3_add(v3_scale(tr.n1, v), v3_scale(tr.n2, w))), tr.fn);
  return v3_len2(v3_sub(p, oq));
}

struct TempTriBvh {
  std::vector<TempTri> tris; std::vector<uint32_t> idx; std::vector<ImplicitCapsuleBvhNode> nodes;
  void build() {
    build_median_aabb_bvh(tris.size(), idx, nodes, [&](size_t i, Vec3& mn, Vec3& mx) { mn = tris[i].bmin; mx = tris[i].bmax; });
  }
  float query_sdf(Vec3 p, Vec3& oalb, uint32_t& omat) const noexcept {
    if (nodes.empty()) return 1e6f;
    float bd2 = 1e30f; Vec3 bq = p, bn{0, 1, 0}; uint32_t bt = 0u, st[64]; int sp = 0; uint32_t cur = 0u;
    for (int g = 0; g < 16384; ++g) {
      const auto& nd = nodes[cur];
      if (nd.count > 0u) {
        for (uint32_t i = 0u; i < nd.count; ++i) {
          const uint32_t ti = idx[nd.left_first + i]; Vec3 q{}, n{};
          const float d2 = closest_pt_tri(tris[ti], p, q, n);
          if (d2 < bd2) { bd2 = d2; bq = q; bn = n; bt = ti; }
        }
        if (sp == 0) { break; } else { cur = st[--sp]; }
      } else {
        const uint32_t c0 = nd.left_first, c1 = c0 + 1u;
        const float d0 = pt_aabb_d2(p, nodes[c0].bmin, nodes[c0].bmax), d1 = pt_aabb_d2(p, nodes[c1].bmin, nodes[c1].bmax);
        if (d0 < bd2 && d1 < bd2) { if (d0 <= d1) { if (sp < 64) st[sp++] = c1; cur = c0; } else { if (sp < 64) st[sp++] = c0; cur = c1; } }
        else if (d0 < bd2) cur = c0; else if (d1 < bd2) cur = c1; else { if (sp == 0) { break; } else { cur = st[--sp]; } }
      }
    }
    oalb = tris[bt].alb; omat = tris[bt].mat_id;
    return ((v3_dot(v3_sub(p, bq), bn) >= 0.0f) ? 1.0f : -1.0f) * std::sqrt(std::max(0.0f, bd2));
  }
};

ImplicitSparseSdfGrid lift_sparse_sdf(
    const TempTriBvh& bvh, Vec3 rmin, Vec3 rmax, float vs, float nb_vox,
    int sm_iters, float sm_dt, float crease_th, int pre_iters) {
  ImplicitSparseSdfGrid grid{};
  if (bvh.tris.empty() || vs <= 1e-5f) return grid;
  const float pad = std::max(3.0f * vs, nb_vox * vs), bm = vs * 8.0f;
  const Vec3 orig = v3_sub(rmin, {pad, pad, pad}), span = v3_sub(v3_add(rmax, {pad, pad, pad}), orig);
  const int nbx = std::max(1, static_cast<int>(std::ceil(span.x / bm)));
  const int nby = std::max(1, static_cast<int>(std::ceil(span.y / bm)));
  const int nbz = std::max(1, static_cast<int>(std::ceil(span.z / bm)));
  grid.origin = to_arr3(orig); grid.voxel_size = vs; grid.nbx = nbx; grid.nby = nby; grid.nbz = nbz;
  const size_t tot = static_cast<size_t>(nbx) * static_cast<size_t>(nby) * static_cast<size_t>(nbz);
  grid.brick_indices.assign(tot, -1);
  std::vector<uint8_t> mask(tot, 0u);
  const float nbm = std::max(2.5f * vs, nb_vox * vs);
  for (const auto& tr : bvh.tris) {
    const int x0 = std::clamp(static_cast<int>(std::floor((tr.bmin.x - nbm - orig.x) / bm)), 0, nbx - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor((tr.bmin.y - nbm - orig.y) / bm)), 0, nby - 1);
    const int z0 = std::clamp(static_cast<int>(std::floor((tr.bmin.z - nbm - orig.z) / bm)), 0, nbz - 1);
    const int x1 = std::clamp(static_cast<int>(std::floor((tr.bmax.x + nbm - orig.x) / bm)), 0, nbx - 1);
    const int y1 = std::clamp(static_cast<int>(std::floor((tr.bmax.y + nbm - orig.y) / bm)), 0, nby - 1);
    const int z1 = std::clamp(static_cast<int>(std::floor((tr.bmax.z + nbm - orig.z) / bm)), 0, nbz - 1);
    for (int z = z0; z <= z1; ++z) for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x)
      mask[static_cast<size_t>((z * nby + y) * nbx + x)] = 1u;
  }
  struct BCoord { int x, y, z; };
  std::vector<BCoord> coords;
  for (int z = 0; z < nbz; ++z) for (int y = 0; y < nby; ++y) for (int x = 0; x < nbx; ++x) {
    const size_t f = static_cast<size_t>((z * nby + y) * nbx + x);
    if (mask[f]) { grid.brick_indices[f] = static_cast<int32_t>(coords.size()); coords.push_back({x, y, z}); }
  }
  if (coords.empty()) return grid;

  const int cx = nbx + 1, cy = nby + 1, cz = nbz + 1;
  grid.coarse_corner_sdf.resize(static_cast<size_t>(cx) * static_cast<size_t>(cy) * static_cast<size_t>(cz));
  bs::parallel_for_range(0u, static_cast<size_t>(cz), [&](size_t zb, size_t ze) {
    for (size_t z = zb; z < ze; ++z) for (int y = 0; y < cy; ++y) for (int x = 0; x < cx; ++x) {
      Vec3 ta{}; uint32_t tm = 41u;
      grid.coarse_corner_sdf[(z * static_cast<size_t>(cy) + static_cast<size_t>(y)) * static_cast<size_t>(cx) + static_cast<size_t>(x)] =
          bvh.query_sdf({orig.x + x * bm, orig.y + y * bm, orig.z + static_cast<float>(z) * bm}, ta, tm);
    }
  });

  grid.bricks.resize(coords.size());
  bs::parallel_for_range(0u, coords.size(), [&](size_t bb, size_t be) {
    constexpr int P = kImplicitBrickPadded, P2 = P * P;
    std::array<float, kImplicitBrickVoxels> raw{}, scr{}, tgt{};
    for (size_t bi = bb; bi < be; ++bi) {
      const BCoord bc = coords[bi]; ImplicitSdfBrick& br = grid.bricks[bi];
      const int gx0 = bc.x * 8, gy0 = bc.y * 8, gz0 = bc.z * 8;
      for (int lz = 0; lz < P; ++lz) for (int ly = 0; ly < P; ++ly) for (int lx = 0; lx < P; ++lx) {
        Vec3 alb{}; uint32_t mid = 41u;
        const float d = bvh.query_sdf({orig.x + (gx0 + lx - 1) * vs, orig.y + (gy0 + ly - 1) * vs, orig.z + (gz0 + lz - 1) * vs}, alb, mid);
        raw[static_cast<size_t>(lz * P2 + ly * P + lx)] = d;
        if (lx >= 1 && lx <= 8 && ly >= 1 && ly <= 8 && lz >= 1 && lz <= 8) {
          br.rgba8[static_cast<size_t>(((lz - 1) * 8 + (ly - 1)) * 8 + (lx - 1))] = encode_brick_mat(alb, mid);
        }
      }
      const float inv_h2 = 1.0f / (vs * vs);
      for (int it = 0; it < sm_iters; ++it) {
        scr = raw;
        for (int z = 1; z < P - 1; ++z) for (int y = 1; y < P - 1; ++y) for (int x = 1; x < P - 1; ++x) {
          const int i = z * P2 + y * P + x; const float c0 = raw[static_cast<size_t>(i)];
          const float lap = raw[static_cast<size_t>(i - 1)] + raw[static_cast<size_t>(i + 1)] + raw[static_cast<size_t>(i - P)] +
                            raw[static_cast<size_t>(i + P)] + raw[static_cast<size_t>(i - P2)] + raw[static_cast<size_t>(i + P2)] - 6.0f * c0;
          scr[static_cast<size_t>(i)] = c0 + std::clamp(sm_dt, 0.0f, 0.14f) * smoothstep01(crease_th, crease_th * 3.0f, std::fabs(lap * inv_h2)) * lap;
        }
        raw = scr;
      }
      br.coeffs = raw; const int np = std::clamp(pre_iters, 0, 8), strides[3] = {1, P, P2};
      for (int ax = 0; ax < 3; ++ax) {
        tgt = br.coeffs; const int st = strides[ax];
        for (int it = 0; it < np; ++it) {
          scr = br.coeffs;
          for (int z = (ax == 2); z < P - (ax == 2); ++z) for (int y = (ax == 1); y < P - (ax == 1); ++y) for (int x = (ax == 0); x < P - (ax == 0); ++x) {
            const int i = z * P2 + y * P + x;
            scr[static_cast<size_t>(i)] = 1.5f * tgt[static_cast<size_t>(i)] - 0.25f * (br.coeffs[static_cast<size_t>(i - st)] + br.coeffs[static_cast<size_t>(i + st)]);
          }
          br.coeffs = scr;
        }
      }
    }
  });
  return grid;
}

inline uint32_t crc32_ieee(const uint8_t* d, size_t n) noexcept {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0u; i < n; ++i) { c ^= d[i]; for (int b = 0; b < 8; ++b) c = (c & 1u) ? ((c >> 1u) ^ 0xEDB88320u) : (c >> 1u); }
  return c ^ 0xFFFFFFFFu;
}
inline void append_be32(std::vector<uint8_t>& o, uint32_t v) {
  o.insert(o.end(), {static_cast<uint8_t>(v >> 24u), static_cast<uint8_t>(v >> 16u), static_cast<uint8_t>(v >> 8u), static_cast<uint8_t>(v & 255u)});
}
inline void append_png_chunk(std::vector<uint8_t>& o, const char t[4], const std::vector<uint8_t>& p) {
  append_be32(o, static_cast<uint32_t>(p.size())); const size_t tp = o.size();
  o.insert(o.end(), {static_cast<uint8_t>(t[0]), static_cast<uint8_t>(t[1]), static_cast<uint8_t>(t[2]), static_cast<uint8_t>(t[3])});
  o.insert(o.end(), p.begin(), p.end()); append_be32(o, crc32_ieee(o.data() + tp, 4u + p.size()));
}

}  // namespace

// ---------------------------------------------------------------------------
// Public API: C2 Smooth-Min / Smooth-Max & Path A/B Builders
// ---------------------------------------------------------------------------

void smin_cubic(float a, float b, float k, float& out_d, float& out_h) noexcept {
  if (k <= 1e-6f) { if (a <= b) { out_d = a; out_h = 0.0f; } else { out_d = b; out_h = 1.0f; } return; }
  const float u = std::max(k - std::fabs(a - b), 0.0f) / k, m = u * u * u * 0.5f, s = m * k * (1.0f / 3.0f);
  if (a < b) { out_d = a - s; out_h = m; } else { out_d = b - s; out_h = 1.0f - m; }
}

void smax_cubic(float a, float b, float k, float& out_d, float& out_h) noexcept {
  float nd = 0.0f, nh = 0.0f;
  smin_cubic(0.0f - a, 0.0f - b, k, nd, nh);
  out_d = 0.0f - nd; out_h = nh;
}

AnalyticHumanPose make_analytic_pose_preset(std::string_view preset_name, bool female, float height_m) noexcept {
  AnalyticHumanPose p{}; p.female = female; p.height_m = height_m; p.root_pos = {0.0f, height_m * 0.525f, 0.0f};
  auto& e = p.joint_euler_deg;
  if (preset_name == "vertical_split" || preset_name == "hannah_vertical_split") {
    p.root_rot_deg = {124, 0, 0}; e[1] = {24, 0, 0}; e[2] = {12, 0, 0}; e[3] = {-30, 0, 0}; e[4] = {-24, 0, 0};
    e[6] = {-10, 0, 8}; e[7] = {-10, 0, -8}; e[8] = {-118, -14, 12}; e[9] = {-118, 14, -12};
    e[10] = {-10, 0, 0}; e[11] = {-10, 0, 0}; e[14] = {-124, 0, 1.5f}; e[15] = {56, -4, -2.5f}; e[19] = {42, 0, 0};
  } else if (preset_name == "squat" || preset_name == "ergonomic_squat") {
    p.root_rot_deg = {18, 0, 0}; e[1] = {16, 0, 0}; e[2] = {10, 0, 0}; e[3] = {-14, 0, 0};
    e[8] = {-52, -10, -8}; e[9] = {-52, 10, 8}; e[10] = {-44, 0, 0}; e[11] = {-44, 0, 0};
    e[14] = {-92, 14, 14}; e[15] = {-92, -14, -14}; e[16] = {96, 0, 0}; e[17] = {96, 0, 0}; e[18] = {-20, 0, 0}; e[19] = {-20, 0, 0};
  } else if (preset_name == "overhead_reach" || preset_name == "overhead") {
    e[6] = {-16, 0, 22}; e[7] = {-16, 0, -22}; e[8] = {-136, 10, 10}; e[9] = {-136, -10, -10}; e[10] = {-12, 0, 0}; e[11] = {-12, 0, 0};
  } else {
    e[8] = {-4, -8, -7}; e[9] = {-4, 8, 7}; e[10] = {-6, 0, 0}; e[11] = {-6, 0, 0};
  }
  return p;
}

ImplicitScene build_implicit_scene_analytic(const AnalyticHumanPose& pose) {
  const auto t0 = std::chrono::steady_clock::now();
  ImplicitScene scene{};
  const float sc = std::clamp(pose.height_m / 1.68f, 0.5f, 1.5f);
  const float hip_w = (pose.female ? 0.096f : 0.088f) * sc, sh_w = (pose.female ? 0.168f : 0.195f) * sc;
  constexpr int kPar[kImplicitRigJointCount] = {-1, 0, 1, 2, 3, 4, 2, 2, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17};
  const Vec3 loff[kImplicitRigJointCount] = {
      {0, 0, 0}, {0, 0.095f * sc, 0}, {0, 0.165f * sc, 0}, {0, 0.235f * sc, 0.005f * sc}, {0, 0.095f * sc, 0.008f * sc},
      {0, -0.025f * sc, 0.032f * sc}, {0.0f - sh_w * 0.45f, 0.200f * sc, -0.010f * sc}, {sh_w * 0.45f, 0.200f * sc, -0.010f * sc},
      {0.0f - sh_w * 0.55f, -0.012f * sc, 0}, {sh_w * 0.55f, -0.012f * sc, 0}, {0, -0.285f * sc, 0}, {0, -0.285f * sc, 0},
      {0, -0.245f * sc, 0}, {0, -0.245f * sc, 0}, {0.0f - hip_w, -0.055f * sc, 0}, {hip_w, -0.055f * sc, 0},
      {0, -0.415f * sc, 0}, {0, -0.415f * sc, 0}, {0, -0.395f * sc, 0}, {0, -0.395f * sc, 0}};
  std::array<JointXf, kImplicitRigJointCount> xf{};
  xf[0] = {to_v3(pose.root_pos), m3_euler(pose.root_rot_deg)};
  for (uint32_t j = 1u; j < kImplicitRigJointCount; ++j) {
    const auto& pj = xf[static_cast<size_t>(kPar[j])];
    xf[j] = {xf_pt(pj, loff[j]), m3_mul(pj.rot, m3_euler(pose.joint_euler_deg[j]))};
  }
  const Vec3 skin_alb = to_v3(pose.skin_albedo_linear), gar_alb = pose.include_swimsuit ? to_v3(pose.garment_albedo_linear) : skin_alb;
  const uint32_t skin_m = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HumanSkin);
  const uint32_t gar_m = pose.include_swimsuit ? static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::ModestyGarment) : skin_m;
  const float gar_r = pose.include_swimsuit ? 0.68f : 0.45f, gar_s = pose.include_swimsuit ? 0.10f : 1.0f;

  auto add_cone = [&](Vec3 a, Vec3 b, float ra, float rb, float bk, Vec3 alb, float rgh, float sss, uint32_t mid) {
    ImplicitPrimitive pr{}; pr.kind = ImplicitPrimitiveKind::RoundedCone; pr.p0 = to_arr3(a); pr.p1 = to_arr3(b);
    pr.r0 = ra; pr.r1 = rb; pr.blend_k = bk; pr.albedo_linear = to_arr3(alb); pr.roughness = rgh;
    pr.sss_strength = sss; pr.clearcoat = (mid == skin_m) ? 0.14f : 0.04f; pr.mat_id = mid;
    scene.primitives.push_back(pr);
  };
  auto add_ellip = [&](Vec3 c, const Mat3& rot, Vec3 rad, float bk, Vec3 alb, float rgh, float sss, uint32_t mid,
                       bool sup = false, float e1 = 1.0f, float e2 = 1.0f) {
    ImplicitPrimitive pr{}; pr.kind = sup ? ImplicitPrimitiveKind::SuperEllipsoid : ImplicitPrimitiveKind::Ellipsoid;
    pr.p0 = to_arr3(c); pr.p1 = to_arr3(rad); pr.axis_x = to_arr3(rot.c0); pr.axis_y = to_arr3(rot.c1); pr.axis_z = to_arr3(rot.c2);
    pr.e1 = e1; pr.e2 = e2; pr.blend_k = bk; pr.albedo_linear = to_arr3(alb); pr.roughness = rgh;
    pr.sss_strength = sss; pr.clearcoat = (mid == skin_m) ? 0.14f : 0.04f; pr.mat_id = mid;
    scene.primitives.push_back(pr);
  };

  // Pose-adaptive C2 blend radii eliminate joint self-folding/creases even in 180-deg vertical split!
  const float kh_l = (0.036f + 0.024f * std::sin(0.5f * std::min(kPi, bend_rad(pose.joint_euler_deg[14])))) * sc;
  const float kh_r = (0.036f + 0.024f * std::sin(0.5f * std::min(kPi, bend_rad(pose.joint_euler_deg[15])))) * sc;
  const float ks_l = (0.030f + 0.016f * std::sin(0.5f * std::min(kPi, bend_rad(pose.joint_euler_deg[8])))) * sc;
  const float ks_r = (0.030f + 0.016f * std::sin(0.5f * std::min(kPi, bend_rad(pose.joint_euler_deg[9])))) * sc;
  const float ka_l = (0.016f + 0.010f * std::sin(0.5f * std::min(kPi, bend_rad(pose.joint_euler_deg[18])))) * sc;
  const float ka_r = (0.016f + 0.010f * std::sin(0.5f * std::min(kPi, bend_rad(pose.joint_euler_deg[19])))) * sc;

  add_ellip(xf_pt(xf[0], {0, 0.005f * sc, 0}), xf[0].rot, {(pose.female ? 0.155f : 0.145f) * sc, 0.105f * sc, 0.105f * sc}, 0.032f * sc, gar_alb, gar_r, gar_s, gar_m);
  for (float sgn : {-1.0f, 1.0f}) {
    add_ellip(xf_pt(xf[0], {sgn * 0.068f * sc, -0.025f * sc, -0.056f * sc}), xf[0].rot,
              {(pose.female ? 0.088f : 0.078f) * sc, 0.090f * sc, (pose.female ? 0.088f : 0.074f) * sc}, 0.044f * sc, gar_alb, gar_r, gar_s, gar_m);
  }
  add_cone(xf[0].pos, xf[2].pos, (pose.female ? 0.106f : 0.118f) * sc, (pose.female ? 0.120f : 0.136f) * sc, 0.042f * sc, gar_alb, gar_r, gar_s, gar_m);
  add_ellip(xf_pt(xf[2], {0, 0.095f * sc, 0.005f * sc}), xf[2].rot, {(pose.female ? 0.148f : 0.172f) * sc, 0.155f * sc, (pose.female ? 0.104f : 0.116f) * sc},
            0.042f * sc, gar_alb, gar_r, gar_s, gar_m, true, 0.85f, 0.88f);
  if (pose.female) {
    for (float sgn : {-1.0f, 1.0f})
      add_ellip(xf_pt(xf[2], {sgn * 0.076f * sc, 0.090f * sc, 0.088f * sc}), xf[2].rot, {0.066f * sc, 0.062f * sc, 0.058f * sc}, 0.032f * sc, gar_alb, gar_r, gar_s, gar_m);
  }
  add_cone(xf_pt(xf[2], {0.0f - sh_w * 0.82f, 0.195f * sc, -0.005f * sc}), xf_pt(xf[2], {sh_w * 0.82f, 0.195f * sc, -0.005f * sc}),
           0.046f * sc, 0.046f * sc, 0.036f * sc, skin_alb, 0.45f, 1.0f, skin_m);
  add_cone(xf_pt(xf[2], {0, 0.215f * sc, 0}), xf_pt(xf[4], {0, 0.015f * sc, -0.005f * sc}), 0.050f * sc, 0.044f * sc, 0.026f * sc, skin_alb, 0.45f, 1.0f, skin_m);
  add_ellip(xf_pt(xf[4], {0, 0.082f * sc, 0.005f * sc}), xf[4].rot, {0.076f * sc, 0.096f * sc, 0.090f * sc}, 0.022f * sc, skin_alb, 0.43f, 1.0f, skin_m);
  add_ellip(xf_pt(xf[4], {0, 0.018f * sc, 0.032f * sc}), xf[4].rot, {0.052f * sc, 0.048f * sc, 0.056f * sc}, 0.022f * sc, skin_alb, 0.43f, 1.0f, skin_m);
  add_cone(xf_pt(xf[4], {0, 0.068f * sc, 0.082f * sc}), xf_pt(xf[4], {0, 0.045f * sc, 0.104f * sc}), 0.011f * sc, 0.013f * sc, 0.012f * sc, skin_alb, 0.40f, 1.0f, skin_m);
  add_ellip(xf_pt(xf[4], {0, 0.022f * sc, 0.086f * sc}), xf[4].rot, {0.022f * sc, 0.0085f * sc, 0.012f * sc}, 0.007f * sc,
            {0.72f, 0.34f, 0.36f}, 0.24f, 1.0f, static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::LipMucosa));
  for (float sgn : {-1.0f, 1.0f}) {
    ImplicitPrimitive ear{}; ear.kind = ImplicitPrimitiveKind::Torus;
    ear.p0 = to_arr3(xf_pt(xf[4], {sgn * 0.075f * sc, 0.060f * sc, -0.005f * sc}));
    ear.axis_x = to_arr3(xf[4].rot.c2); ear.axis_y = to_arr3(xf[4].rot.c0); ear.axis_z = to_arr3(xf[4].rot.c1);
    ear.r0 = 0.017f * sc; ear.r1 = 0.007f * sc; ear.blend_k = 0.010f * sc;
    ear.albedo_linear = to_arr3(skin_alb); ear.roughness = 0.44f; ear.sss_strength = 1.0f; ear.clearcoat = 0.14f; ear.mat_id = skin_m;
    scene.primitives.push_back(ear);
  }
  if (pose.include_eyes) {
    for (float sgn : {-1.0f, 1.0f}) {
      ImplicitPrimitive orb{}; orb.kind = ImplicitPrimitiveKind::Sphere; orb.blend_op = ImplicitBlendOp::SmoothSubtract;
      orb.p0 = to_arr3(xf_pt(xf[4], {sgn * 0.031f * sc, 0.072f * sc, 0.078f * sc})); orb.r0 = 0.015f * sc; orb.blend_k = 0.008f * sc;
      scene.primitives.push_back(orb);
      ImplicitEye eye{}; eye.center = to_arr3(xf_pt(xf[4], {sgn * 0.031f * sc, 0.072f * sc, 0.072f * sc}));
      eye.gaze_dir = to_arr3(v3_norm(xf[4].rot.c2)); eye.up_dir = to_arr3(v3_norm(xf[4].rot.c1));
      eye.sclera_radius = 0.012f * sc; eye.cornea_radius = 0.0078f * sc; eye.cornea_offset = 0.0052f * sc;
      eye.iris_radius = 0.0058f * sc; eye.pupil_radius = 0.0020f * sc;
      scene.eyes.push_back(eye);
    }
  }
  for (int side = 0; side < 2; ++side) {
    const uint32_t j_ua = side ? 9u : 8u, j_fa = side ? 11u : 10u, j_hd = side ? 13u : 12u;
    const float ksh = side ? ks_r : ks_l;
    add_ellip(xf[j_ua].pos, xf[j_ua].rot, {0.048f * sc, 0.052f * sc, 0.048f * sc}, ksh, skin_alb, 0.45f, 1.0f, skin_m);
    add_cone(xf[j_ua].pos, xf[j_fa].pos, (pose.female ? 0.042f : 0.048f) * sc, (pose.female ? 0.034f : 0.038f) * sc, ksh, skin_alb, 0.45f, 1.0f, skin_m);
    add_cone(xf[j_fa].pos, xf[j_hd].pos, (pose.female ? 0.035f : 0.040f) * sc, (pose.female ? 0.024f : 0.028f) * sc, 0.022f * sc, skin_alb, 0.45f, 1.0f, skin_m);
    add_ellip(xf_pt(xf[j_hd], {0, -0.055f * sc, 0}), xf[j_hd].rot, {0.032f * sc, 0.062f * sc, 0.015f * sc}, 0.014f * sc, skin_alb, 0.44f, 1.0f, skin_m);

    const uint32_t j_th = side ? 15u : 14u, j_ll = side ? 17u : 16u, j_ft = side ? 19u : 18u;
    const float kh = side ? kh_r : kh_l, ka = side ? ka_r : ka_l;
    add_cone(xf[j_th].pos, xf[j_ll].pos, (pose.female ? 0.084f : 0.080f) * sc, (pose.female ? 0.052f : 0.054f) * sc, kh, skin_alb, 0.45f, 1.0f, skin_m);
    add_ellip(xf_pt(xf[j_ll], {0, 0, 0.010f * sc}), xf[j_ll].rot, {0.048f * sc, 0.050f * sc, 0.050f * sc}, 0.022f * sc, skin_alb, 0.45f, 1.0f, skin_m);
    add_cone(xf[j_ll].pos, xf[j_ft].pos, (pose.female ? 0.054f : 0.056f) * sc, 0.032f * sc, 0.024f * sc, skin_alb, 0.45f, 1.0f, skin_m);
    add_cone(xf_pt(xf[j_ft], {0, -0.042f * sc, -0.024f * sc}), xf_pt(xf[j_ft], {0, -0.046f * sc, 0.145f * sc}),
             0.031f * sc, 0.022f * sc, ka, skin_alb, 0.46f, 1.0f, skin_m);
  }
  // Gravity-draped zero-triangle procedural hair curves anchored cleanly on the cranial scalp dome!
  if (pose.include_hair) {
    const Vec3 head_c = xf_pt(xf[4], {0.0f, 0.082f * sc, 0.005f * sc});
    constexpr int kStrands = 72, kSegs = 6;
    for (int s = 0; s < kStrands; ++s) {
      const float fi = (static_cast<float>(s) + 0.5f) / static_cast<float>(kStrands);
      const float phi = fi * 2.0f * kPi * 7.0f;
      const float elev = 0.25f + 0.72f * fi;  // Upper-posterior scalp dome
      const Vec3 loc_dir{std::sin(phi) * std::sqrt(std::max(0.0f, 1.0f - elev * elev)), elev,
                         std::cos(phi) * std::sqrt(std::max(0.0f, 1.0f - elev * elev))};
      if (loc_dir.z > 0.35f && loc_dir.y < 0.72f) continue;  // Keep face & eyes clear!
      const Vec3 root_loc{loc_dir.x * 0.077f * sc, 0.082f * sc + loc_dir.y * 0.097f * sc, 0.005f * sc + loc_dir.z * 0.091f * sc};
      const Vec3 root_w = xf_pt(xf[4], root_loc);
      const Vec3 out_w = v3_norm(v3_sub(root_w, head_c));
      auto pt_at = [&](float u) -> Vec3 {
        const Vec3 flow = v3_add(v3_scale(out_w, (0.015f + 0.025f * u) * sc), {0.0f, (0.0f - 0.16f * u * u) * sc, 0.0f});
        const float wave = std::sin(u * 6.0f + phi) * 0.006f * u * sc;
        return v3_add(v3_add(root_w, flow), {wave, 0.0f, wave * 0.5f});
      };
      for (int k = 0; k < kSegs; ++k) {
        const float u0 = static_cast<float>(k) / kSegs, u1 = static_cast<float>(k + 1) / kSegs;
        ImplicitHairSegment hs{}; hs.p0 = to_arr3(pt_at(u0)); hs.p1 = to_arr3(pt_at(u1));
        hs.r0 = 0.0026f * sc * (1.0f - 0.42f * u0); hs.r1 = 0.0026f * sc * (1.0f - 0.42f * u1);
        hs.ao0 = 0.42f + 0.50f * u0; hs.ao1 = 0.42f + 0.50f * u1;
        hs.albedo_linear = pose.hair_albedo_linear; hs.roughness = 0.26f;
        scene.hair_segments.push_back(hs);
      }
    }
  }
  if (pose.ground_to_floor && !scene.primitives.empty()) {
    float min_y = 1e30f;
    for (auto& pr : scene.primitives) { compute_prim_aabb(pr); min_y = std::min(min_y, pr.bmin[1] + pr.blend_k + 0.005f); }
    const float dy = pose.floor_y_m - min_y;
    for (auto& pr : scene.primitives) {
      pr.p0[1] += dy;
      if (pr.kind == ImplicitPrimitiveKind::Capsule || pr.kind == ImplicitPrimitiveKind::RoundedCone) pr.p1[1] += dy;
    }
    for (auto& e : scene.eyes) e.center[1] += dy;
    for (auto& h : scene.hair_segments) { h.p0[1] += dy; h.p1[1] += dy; }
  }
  finalize_implicit_scene(scene);
  scene.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return scene;
}

ImplicitScene build_implicit_scene_analytic(const bs::anatomy::ProceduralSkeleton& skel, const AnalyticHumanPose& pose_override) {
  AnalyticHumanPose pose = pose_override;
  if (skel.landmarks.height_scale > 0.2f) pose.height_m = 1.68f * skel.landmarks.height_scale;
  pose.floor_y_m = skel.landmarks.standing_floor_y;
  return build_implicit_scene_analytic(pose);
}

ImplicitScene build_implicit_scene_from_skeleton(const bs::anatomy::ProceduralSkeleton& skel, const ImplicitVolumeBuildOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  ImplicitScene scene{}; TempTriBvh tbvh{};
  Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
  for (const auto& part : skel.parts) {
    if (opts.extract_hair_curves && !part.hair_curves.empty()) {
      for (const auto& hc : part.hair_curves) {
        ImplicitHairSegment hs{}; hs.p0 = hc.p0; hs.p1 = hc.p1; hs.r0 = std::max(0.00015f, hc.r0); hs.r1 = std::max(0.00015f, hc.r1);
        hs.ao0 = hc.ao0; hs.ao1 = hc.ao1; hs.mat_id = hc.mat_id;
        hs.albedo_linear = (hc.mat_id == 187u) ? std::array<float, 3>{0.72f, 0.72f, 0.74f} : std::array<float, 3>{0.24f, 0.15f, 0.08f};
        scene.hair_segments.push_back(hs);
      }
      continue;
    }
    const uint32_t pm = static_cast<uint32_t>(part.material);
    if (opts.extract_analytic_eyes && (pm == 42u || pm == 200u) && part.positions.size() >= 9u) {
      Vec3 emn{1e30f, 1e30f, 1e30f}, emx{-1e30f, -1e30f, -1e30f};
      for (size_t i = 0u; i + 2u < part.positions.size(); i += 3u) {
        const Vec3 vp{part.positions[i], part.positions[i + 1u], part.positions[i + 2u]};
        emn = v3_min(emn, vp); emx = v3_max(emx, vp);
      }
      ImplicitEye eye{}; eye.center = to_arr3(v3_scale(v3_add(emn, emx), 0.5f));
      const Vec3 ext = v3_scale(v3_sub(emx, emn), 0.5f);
      const float r = std::clamp((ext.x + ext.y + ext.z) / 3.0f, 0.006f, 0.020f);
      eye.sclera_radius = r; eye.cornea_radius = r * 0.65f; eye.cornea_offset = r * 0.43f; eye.iris_radius = r * 0.48f; eye.pupil_radius = r * 0.17f;
      scene.eyes.push_back(eye); continue;
    }
    if (opts.extract_analytic_eyes && pm == 43u) continue;
    const size_t nv = part.positions.size() / 3u;
    const bool hn = (part.normals.size() == part.positions.size()), hvm = (part.vertex_material.size() == nv);
    for (size_t i = 0u; i + 2u < part.indices.size(); i += 3u) {
      const uint32_t i0 = part.indices[i], i1 = part.indices[i + 1u], i2 = part.indices[i + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      TempTri tr{};
      tr.p0 = {part.positions[i0 * 3u], part.positions[i0 * 3u + 1u], part.positions[i0 * 3u + 2u]};
      tr.p1 = {part.positions[i1 * 3u], part.positions[i1 * 3u + 1u], part.positions[i1 * 3u + 2u]};
      tr.p2 = {part.positions[i2 * 3u], part.positions[i2 * 3u + 1u], part.positions[i2 * 3u + 2u]};
      tr.fn = v3_norm(v3_cross(v3_sub(tr.p1, tr.p0), v3_sub(tr.p2, tr.p0)));
      tr.n0 = hn ? v3_norm({part.normals[i0 * 3u], part.normals[i0 * 3u + 1u], part.normals[i0 * 3u + 2u]}, tr.fn) : tr.fn;
      tr.n1 = hn ? v3_norm({part.normals[i1 * 3u], part.normals[i1 * 3u + 1u], part.normals[i1 * 3u + 2u]}, tr.fn) : tr.fn;
      tr.n2 = hn ? v3_norm({part.normals[i2 * 3u], part.normals[i2 * 3u + 1u], part.normals[i2 * 3u + 2u]}, tr.fn) : tr.fn;
      tr.mat_id = hvm ? static_cast<uint32_t>(part.vertex_material[i0]) : pm; tr.alb = mat_albedo(tr.mat_id);
      tr.bmin = v3_min(tr.p0, v3_min(tr.p1, tr.p2)); tr.bmax = v3_max(tr.p0, v3_max(tr.p1, tr.p2));
      mn = v3_min(mn, tr.bmin); mx = v3_max(mx, tr.bmax); tbvh.tris.push_back(tr);
    }
  }
  if (!tbvh.tris.empty()) {
    tbvh.build();
    scene.body_volume = lift_sparse_sdf(tbvh, mn, mx, opts.voxel_size_m, opts.narrow_band_voxels,
                                        opts.curvature_smooth_iters, opts.curvature_smooth_dt,
                                        opts.curvature_crease_threshold, opts.bspline_prefilter_iters);
    if (opts.build_cranial_focus_grid) {
      const Vec3 fmin{std::max(mn.x, -0.14f), std::max(mn.y, mx.y - 0.28f), std::max(mn.z, -0.16f)};
      const Vec3 fmax{std::min(mx.x,  0.14f), mx.y, std::min(mx.z,  0.16f)};
      if (fmax.x > fmin.x && fmax.y > fmin.y && fmax.z > fmin.z) {
        scene.focus_volume = lift_sparse_sdf(tbvh, fmin, fmax, opts.focus_voxel_size_m, opts.narrow_band_voxels,
                                             opts.curvature_smooth_iters, opts.curvature_smooth_dt,
                                             opts.curvature_crease_threshold, opts.bspline_prefilter_iters);
      }
    }
  }
  // `tbvh` is destroyed on return: ALL triangles are permanently discarded!
  finalize_implicit_scene(scene);
  scene.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return scene;
}

void finalize_implicit_scene(ImplicitScene& scene) {
  Vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f}; bool any = false;
  auto grow = [&](Vec3 a, Vec3 b) { mn = v3_min(mn, a); mx = v3_max(mx, b); any = true; };
  for (auto& pr : scene.primitives) { compute_prim_aabb(pr); grow(to_v3(pr.bmin), to_v3(pr.bmax)); }
  if (scene.body_volume.valid()) grow(to_v3(scene.body_volume.bmin()), to_v3(scene.body_volume.bmax()));
  if (scene.focus_volume.valid()) grow(to_v3(scene.focus_volume.bmin()), to_v3(scene.focus_volume.bmax()));
  for (const auto& e : scene.eyes) { const float r = e.sclera_radius + e.cornea_offset + e.cornea_radius; grow(v3_sub(to_v3(e.center), {r, r, r}), v3_add(to_v3(e.center), {r, r, r})); }
  for (const auto& d : scene.fluid_drops) { const float r = std::max(d.radius, resolve_drop_height(d)) + d.blend_k + 0.005f; grow(v3_sub(to_v3(d.center), {r, r, r}), v3_add(to_v3(d.center), {r, r, r})); }
  for (const auto& p : scene.fluid_puddles) { const float r = std::max(p.radius_x, p.radius_z) + p.blend_k + 0.01f; grow(v3_sub(to_v3(p.center), {r, p.thickness + 0.01f, r}), v3_add(to_v3(p.center), {r, p.thickness + 0.01f, r})); }
  for (const auto& f : scene.fluid_filaments) { const float r = std::max(f.r_ends, f.r_mid) + f.blend_k + f.sag + 0.01f; grow(v3_sub(v3_min(to_v3(f.p0), to_v3(f.p1)), {r, r, r}), v3_add(v3_max(to_v3(f.p0), to_v3(f.p1)), {r, r, r})); }
  build_hair_capsule_bvh(scene);
  if (!scene.hair_bvh.empty()) grow(to_v3(scene.hair_bvh[0].bmin), to_v3(scene.hair_bvh[0].bmax));
  if (any) { scene.bmin = to_arr3(mn); scene.bmax = to_arr3(mx); }
}

ImplicitSdfSample evaluate_implicit_scene(const ImplicitScene& scene, const std::array<float, 3>& p) noexcept {
  ImplicitSdfSample s{}; eval_scene_full(scene, to_v3(p), s, true); return s;
}

std::array<float, 3> evaluate_implicit_normal(const ImplicitScene& scene, const std::array<float, 3>& p, float eps) noexcept {
  uint64_t dummy = 0u; return to_arr3(tetra_normal(scene, to_v3(p), std::max(1e-5f, eps), dummy));
}

namespace {

bool render_cpu_impl(
    const ImplicitScene& scene, const ImplicitCamera& cam, const ImplicitRenderOptions& opt,
    int channels, std::vector<uint8_t>& out_buf, ImplicitRenderStats* out_stats) {
  const int W = std::clamp(opt.width, 8, 8192), H = std::clamp(opt.height, 8, 8192);
  const int spp = (opt.spp >= 4) ? 4 : ((opt.spp >= 2) ? 2 : 1);
  out_buf.assign(static_cast<size_t>(W) * static_cast<size_t>(H) * static_cast<size_t>(channels), 0u);
  const auto t0 = std::chrono::steady_clock::now();

  const Vec3 eye = to_v3(cam.eye), fwd = v3_norm(v3_sub(to_v3(cam.target), eye), {0, 0, -1});
  Vec3 right = v3_cross(fwd, v3_norm(to_v3(cam.up), {0, 1, 0}));
  if (v3_len(right) < 1e-6f) right = v3_cross(fwd, {0, 0, 1});
  right = v3_norm(right, {1, 0, 0});
  const Vec3 cam_up = v3_norm(v3_cross(right, fwd), {0, 1, 0});
  const float hh = std::tan(cam.fov_deg * 0.5f * kDegToRad), hw = hh * (static_cast<float>(W) / static_cast<float>(H));
  const float exp_mul = std::pow(2.0f, cam.exposure_ev);
  const StudioRig rig = make_rig(opt.light_yaw_deg);

  constexpr float kR2[2][2] = {{0.25f, 0.35f}, {0.75f, 0.65f}};
  constexpr float kR4[4][2] = {{0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}};
  std::atomic<uint64_t> tot_ev{0u}, lit_fg{0u}, non_fin{0u};
  std::vector<double> row_luma(static_cast<size_t>(H), 0.0);

  bs::parallel_for_range(0u, static_cast<size_t>(H), [&](size_t yb, size_t ye) {
    uint64_t lev = 0u, lfg = 0u, lnf = 0u;
    for (size_t y = yb; y < ye; ++y) {
      double rl = 0.0;
      for (int x = 0; x < W; ++x) {
        Vec3 accum{}; bool hfg = false;
        for (int s = 0; s < spp; ++s) {
          const float ox = (spp == 4) ? kR4[s][0] : ((spp == 2) ? kR2[s][0] : 0.5f);
          const float oy = (spp == 4) ? kR4[s][1] : ((spp == 2) ? kR2[s][1] : 0.5f);
          const float nx = ((static_cast<float>(x) + ox) / static_cast<float>(W)) * 2.0f - 1.0f;
          const float ny = 1.0f - ((static_cast<float>(y) + oy) / static_cast<float>(H)) * 2.0f;
          const Vec3 rd = v3_norm(v3_add(fwd, v3_add(v3_scale(right, nx * hw), v3_scale(cam_up, ny * hh))));
          const Vec3 invd{(std::fabs(rd.x) > 1e-12f) ? (1.0f / rd.x) : ((rd.x >= 0.0f) ? 1e12f : -1e12f),
                          (std::fabs(rd.y) > 1e-12f) ? (1.0f / rd.y) : ((rd.y >= 0.0f) ? 1e12f : -1e12f),
                          (std::fabs(rd.z) > 1e-12f) ? (1.0f / rd.z) : ((rd.z >= 0.0f) ? 1e12f : -1e12f)};
          const Vec3 wo = v3_neg(rd);
          const SphereHit sh = sphere_trace(scene, eye, rd, invd, 0.005f, opt.max_distance, opt, lev);
          float bt = sh.hit ? sh.t : opt.max_distance;
          const EyeHit eh = scene.eyes.empty() ? EyeHit{} : trace_eyes(scene, eye, rd, 0.005f, bt);
          if (eh.hit) bt = eh.t;
          const HairHit hh_hit = scene.hair_bvh.empty() ? HairHit{} : trace_hair(scene, eye, rd, invd, 0.005f, bt);

          Vec3 rad{};
          if (hh_hit.hit) { hfg = true; rad = shade_hair(scene.hair_segments[hh_hit.idx], hh_hit, wo, rig, opt); }
          else if (eh.hit) { hfg = true; rad = shade_eye(scene.eyes[eh.idx], eh, rd, rig, opt); }
          else if (sh.hit) {
            hfg = true;
            const Vec3 ng = tetra_normal(scene, sh.pos, 2.5e-4f, lev);
            ImplicitSdfSample sp{}; BioFluidOpticalKind fk = BioFluidOpticalKind::Water; float fm = 0.0f;
            eval_scene_full(scene, sh.pos, sp, true, &fk, &fm);
            if (sp.fluid_coverage > 0.08f) {
              const BioFluidOpticalParams fp = make_biofluid_optical_params(fk, fm);
              const float ndv = std::max(0.0f, v3_dot(ng, wo)), fres = evaluate_biofluid_fresnel(ndv, fp.ior);
              const Vec3 hk = v3_norm(v3_add(wo, rig.kd)); const float ndl = std::max(0.0f, v3_dot(ng, rig.kd));
              const float sggx = std::min(48.0f, ggx_d(std::max(0.0f, v3_dot(ng, hk)), std::max(0.010f, fp.roughness * fp.roughness))) *
                                 smith_g(std::max(1e-4f, ndv), std::max(1e-4f, ndl), 0.020f) * ndl;
              const Vec3 spf = v3_add(v3_scale(eval_env(reflect_dir(rd, ng), rig, opt), fres * 1.65f),
                                      v3_scale(rig.kc, sggx * (0.06f + 0.94f * fres) * 0.65f));
              Vec3 refr = rd; (void)refract_dir(rd, ng, 1.0f / std::max(1.01f, fp.ior), refr);
              float pm = std::max(0.0005f, fp.film_thickness_mm * 0.001f); Vec3 psub = sh.pos; ImplicitSdfSample sub{};
              for (int k = 0; k < 14; ++k) {
                psub = v3_add(sh.pos, v3_scale(refr, pm)); eval_solid_body(scene, psub, sub, true);
                if (sub.distance <= 0.00025f) break;
                pm += std::clamp(sub.distance, 0.0004f, 0.006f); if (pm > 0.04f) break;
              }
              const auto tr = evaluate_beer_lambert_transmittance(fp, pm);
              const float wd = 1.0f - fp.meniscus_wet_darkening_01 * 0.95f;
              sub.albedo_linear = {sub.albedo_linear[0] * wd, sub.albedo_linear[1] * wd, sub.albedo_linear[2] * wd};
              sub.roughness = mix_f(sub.roughness, 0.14f, 0.65f); sub.clearcoat = std::max(sub.clearcoat, 0.45f);
              const Vec3 nsub = (sub.distance < 0.02f) ? tetra_normal(scene, psub, 3.0e-4f, lev, true) : ng;
              const Vec3 bgr = (sub.distance < 0.02f) ? shade_solid(scene, psub, nsub, wo, sub, rig, opt, lev) : eval_env(refr, rig, opt);
              const float fb = 1.0f + 0.70f * clamp01(1.0f - fp.turbidity_01) * std::max(0.0f, v3_dot(ng, rig.kd));
              const Vec3 flr = v3_add(spf, v3_scale(v3_add({bgr.x * tr[0] * fb, bgr.y * tr[1] * fb, bgr.z * tr[2] * fb},
                                                           {fp.scatter_tint_rgb[0] * (1.0f - tr[0]) * fp.turbidity_01 * 0.45f,
                                                            fp.scatter_tint_rgb[1] * (1.0f - tr[1]) * fp.turbidity_01 * 0.45f,
                                                            fp.scatter_tint_rgb[2] * (1.0f - tr[2]) * fp.turbidity_01 * 0.45f}), 1.0f - fres));
              rad = (sp.fluid_coverage < 0.96f) ? v3_lerp(shade_solid(scene, sh.pos, ng, wo, sp, rig, opt, lev), flr, sp.fluid_coverage) : flr;
            } else {
              rad = shade_solid(scene, sh.pos, ng, wo, sp, rig, opt, lev);
            }
          } else {
            bool hfl = false;
            if (opt.render_floor_plane && rd.y < -1e-5f) {
              const float tf = (opt.floor_y_m - eye.y) / rd.y;
              if (tf > 0.01f && tf < opt.max_distance) {
                const Vec3 pf = v3_add(eye, v3_scale(rd, tf)); const float r2 = pf.x * pf.x + pf.z * pf.z;
                if (r2 < 24.0f) {
                  hfl = true; const float fade = 1.0f - smoothstep01(2.2f, 4.8f, std::sqrt(r2));
                  const float shf = opt.enable_soft_shadows ? eval_soft_shadow(scene, v3_add(pf, {0, 0.002f, 0}), rig.kd, 0.005f, 4.0f, opt.soft_shadow_k * 0.75f, lev) : 1.0f;
                  const float aof = opt.enable_ao ? eval_ao(scene, pf, {0, 1, 0}, lev) : 1.0f;
                  const Vec3 falb = to_v3(opt.floor_albedo_linear);
                  const Vec3 flc = v3_add(eval_pbr(falb, 0.72f, 0.06f, 0.0f, 0.0f, {0, 1, 0}, wo, rig.kd, v3_scale(rig.kc, shf), {}),
                                          v3_scale(v3_mul(falb, eval_env({0, 1, 0}, rig, opt)), 0.45f * aof));
                  rad = v3_lerp(eval_env(rd, rig, opt), flc, fade);
                }
              }
            }
            if (!hfl) rad = eval_env(rd, rig, opt);
          }
          accum = v3_add(accum, rad);
        }
        Vec3 lin = v3_scale(accum, exp_mul / static_cast<float>(spp));
        if (!is_finite3(lin)) { ++lnf; lin = {}; }
        rl += static_cast<double>(luma3(lin));
        if (hfg && luma3(lin) > 0.02f) ++lfg;
        const Vec3 srgb = tonemap_agx_srgb(lin);
        const size_t oi = (y * static_cast<size_t>(W) + static_cast<size_t>(x)) * static_cast<size_t>(channels);
        out_buf[oi + 0u] = static_cast<uint8_t>(std::clamp(std::lround(srgb.x * 255.0f), 0L, 255L));
        out_buf[oi + 1u] = static_cast<uint8_t>(std::clamp(std::lround(srgb.y * 255.0f), 0L, 255L));
        out_buf[oi + 2u] = static_cast<uint8_t>(std::clamp(std::lround(srgb.z * 255.0f), 0L, 255L));
        if (channels == 4) out_buf[oi + 3u] = 255u;
      }
      row_luma[y] = rl;
    }
    tot_ev.fetch_add(lev, std::memory_order_relaxed);
    lit_fg.fetch_add(lfg, std::memory_order_relaxed);
    non_fin.fetch_add(lnf, std::memory_order_relaxed);
  });

  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  double sum_l = 0.0; for (double v : row_luma) sum_l += v;
  if (out_stats != nullptr) {
    *out_stats = {0u, 0u, scene.primitives.size(), scene.body_volume.bricks.size() + scene.focus_volume.bricks.size(),
                  scene.hair_segments.size(), scene.fluid_drops.size() + scene.fluid_puddles.size() + scene.fluid_filaments.size(),
                  scene.csg_cuts.size(), static_cast<uint64_t>(W) * static_cast<uint64_t>(H) * static_cast<uint64_t>(spp),
                  tot_ev.load(std::memory_order_relaxed), scene.build_ms, ms,
                  static_cast<float>(sum_l / static_cast<double>(static_cast<size_t>(W) * static_cast<size_t>(H))),
                  static_cast<size_t>(lit_fg.load(std::memory_order_relaxed)), static_cast<size_t>(non_fin.load(std::memory_order_relaxed)),
                  false, "CPU Multi-Threaded Zero-Triangle SDF"};
  }
  return true;
}

}  // namespace

bool render_implicit_cpu(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgb, ImplicitRenderStats* st) { return render_cpu_impl(s, c, o, 3, rgb, st); }
bool render_implicit_cpu_rgba(const ImplicitScene& s, const ImplicitCamera& c, const ImplicitRenderOptions& o, std::vector<uint8_t>& rgba, ImplicitRenderStats* st) { return render_cpu_impl(s, c, o, 4, rgba, st); }

bool write_implicit_png(const std::string& path, int width, int height, int channels, const std::vector<uint8_t>& pixels) {
  if (width <= 0 || height <= 0 || (channels != 3 && channels != 4)) return false;
  const size_t rb = static_cast<size_t>(width) * static_cast<size_t>(channels);
  if (pixels.size() < rb * static_cast<size_t>(height)) return false;
  std::vector<uint8_t> raw; raw.reserve((rb + 1u) * static_cast<size_t>(height));
  for (int y = 0; y < height; ++y) { raw.push_back(0u); const uint8_t* r = pixels.data() + static_cast<size_t>(y) * rb; raw.insert(raw.end(), r, r + rb); }
  std::vector<uint8_t> zdat = {0x78u, 0x01u};
  for (size_t pos = 0u; pos < raw.size();) {
    const size_t ch = std::min<size_t>(65535u, raw.size() - pos);
    const uint16_t len = static_cast<uint16_t>(ch), nlen = static_cast<uint16_t>(~len);
    zdat.insert(zdat.end(), {static_cast<uint8_t>((pos + ch >= raw.size()) ? 1u : 0u), static_cast<uint8_t>(len & 255u),
                             static_cast<uint8_t>(len >> 8u), static_cast<uint8_t>(nlen & 255u), static_cast<uint8_t>(nlen >> 8u)});
    zdat.insert(zdat.end(), raw.begin() + static_cast<ptrdiff_t>(pos), raw.begin() + static_cast<ptrdiff_t>(pos + ch));
    pos += ch;
  }
  uint32_t s1 = 1u, s2 = 0u; for (uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
  append_be32(zdat, (s2 << 16u) | s1);
  std::vector<uint8_t> png = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au}, ihdr;
  append_be32(ihdr, static_cast<uint32_t>(width)); append_be32(ihdr, static_cast<uint32_t>(height));
  ihdr.insert(ihdr.end(), {8u, static_cast<uint8_t>(channels == 4 ? 6u : 2u), 0u, 0u, 0u});
  append_png_chunk(png, "IHDR", ihdr); append_png_chunk(png, "IDAT", zdat); append_png_chunk(png, "IEND", {});
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  return ofs && ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size())).good();
}

}  // namespace bs::render
