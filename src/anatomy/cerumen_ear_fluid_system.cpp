// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/cerumen_ear_fluid_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "anatomy/skeleton_rig.h"
#include "core/parallel_for.h"

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr float kRad2Deg = 180.0f / kPi;
constexpr float kM3ToMl = 1.0e6f;

struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };

inline V3 add3(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub3(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 scale3(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& a) noexcept { return {a.x * -1.0f, a.y * -1.0f, a.z * -1.0f}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline bool is_finite3(const V3& a) noexcept { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  if (!is_finite3(a)) return fb;
  const float l = len3(a);
  return (l > 1e-8f) ? scale3(a, 1.0f / l) : fb;
}
inline V3 lerp3(const V3& a, const V3& b, float t) noexcept { return add3(a, scale3(sub3(b, a), t)); }
inline std::array<float, 3> to_arr3(const V3& v) noexcept { return {v.x, v.y, v.z}; }
inline V3 from_arr3(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }

inline float clampf(float v, float lo, float hi) noexcept { return std::isfinite(v) ? std::clamp(v, lo, hi) : lo; }
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * clamp01(t); }
inline float smoothstep01(float x) noexcept { const float t = clamp01(x); return t * t * (3.0f - 2.0f * t); }
inline float clamp_adult_age(float age_years) noexcept { return clampf(std::isfinite(age_years) ? age_years : 23.0f, 18.0f, 95.0f); }
inline std::array<float, 3> lerp_rgb(const std::array<float, 3>& a, const std::array<float, 3>& b, float t) noexcept {
  const float u = clamp01(t);
  return {a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u};
}

inline uint32_t hash_u32(uint32_t x) noexcept {
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u;
  return x;
}
inline float rand01(uint32_t seed) noexcept {
  return static_cast<float>(hash_u32(seed) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}
inline float eval_carreau_local(float mu0, float mu_inf, float lambda_s, float n_idx, float a_exp, float gamma_dot) noexcept {
  const float gd = std::max(0.0f, std::isfinite(gamma_dot) ? gamma_dot : 0.0f);
  if (lambda_s <= 0.0f || mu0 <= mu_inf || n_idx >= 1.0f) return mu0;
  return mu_inf + (mu0 - mu_inf) * std::pow(1.0f + std::pow(lambda_s * gd, a_exp), (n_idx - 1.0f) / a_exp);
}
inline bool starts_with(const std::string& s, const char* pfx) noexcept { return s.rfind(pfx, 0) == 0; }
inline bool is_ear_fluid_layer_name(const std::string& name) noexcept {
  return starts_with(name, "Ear_ExternalAuditoryCanal_") || starts_with(name, "Ear_TympanicMembrane_") ||
         starts_with(name, "BioFluid_Cerumen_") || starts_with(name, "BioFluid_MiddleEarEffusion_") ||
         starts_with(name, "BioFluid_InnerEarPerilymph_") || starts_with(name, "BioFluid_InnerEarEndolymph_");
}

inline uint32_t push_vertex(
    ProceduralBoneMesh& dst, const V3& p, const V3& n, uint8_t mat_u8, uint8_t ao_u8,
    const V3& fiber_dir, float uv_u = 0.5f, float uv_v = 0.5f) {
  const uint32_t id = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.push_back(p.x); dst.positions.push_back(p.y); dst.positions.push_back(p.z);
  const V3 nn = norm3(n);
  dst.normals.push_back(nn.x); dst.normals.push_back(nn.y); dst.normals.push_back(nn.z);
  dst.vertex_ao.push_back(ao_u8);
  const uint8_t jc = static_cast<uint8_t>(RigJointId::Cranium);
  dst.vertex_joint_id.push_back(jc); dst.vertex_joint_id_b.push_back(jc); dst.vertex_joint_w_a.push_back(1.0f);
  dst.vertex_material.push_back(mat_u8);
  const auto fo = encode_oct_fiber_i8(fiber_dir.x, fiber_dir.y, fiber_dir.z);
  dst.vertex_fiber_oct.push_back(fo[0]); dst.vertex_fiber_oct.push_back(fo[1]);
  dst.vertex_uv.push_back(clamp01(uv_u)); dst.vertex_uv.push_back(clamp01(uv_v));
  return id;
}
inline void push_tri(ProceduralBoneMesh& dst, uint32_t a, uint32_t b, uint32_t c) {
  dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
}

/// Recomputes smooth area-weighted vertex normals using parallel normalization (`bs::parallel_for_range`).
void recompute_mesh_normals_parallel(ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u;
  if (nv == 0u) return;
  std::vector<V3> acc(nv, {0.0f, 0.0f, 0.0f});
  const size_t nt = mesh.indices.size() / 3u;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const V3 a{mesh.positions[i0 * 3u], mesh.positions[i0 * 3u + 1u], mesh.positions[i0 * 3u + 2u]};
    const V3 b{mesh.positions[i1 * 3u], mesh.positions[i1 * 3u + 1u], mesh.positions[i1 * 3u + 2u]};
    const V3 c{mesh.positions[i2 * 3u], mesh.positions[i2 * 3u + 1u], mesh.positions[i2 * 3u + 2u]};
    const V3 fn = cross3(sub3(b, a), sub3(c, a));
    if (!is_finite3(fn)) continue;
    acc[i0] = add3(acc[i0], fn); acc[i1] = add3(acc[i1], fn); acc[i2] = add3(acc[i2], fn);
  }
  mesh.normals.resize(nv * 3u);
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const V3 fb{mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]};
      const V3 n = (len3(acc[i]) > 1e-12f) ? norm3(acc[i]) : norm3(fb, {0.0f, 1.0f, 0.0f});
      mesh.normals[i * 3u] = n.x; mesh.normals[i * 3u + 1u] = n.y; mesh.normals[i * 3u + 2u] = n.z;
    }
  }, 64u);
}

struct MeshVolumeStats { double signed_volume_m3 = 0.0; V3 centroid_m{0.0f, 0.0f, 0.0f}; };

MeshVolumeStats compute_mesh_signed_volume(const ProceduralBoneMesh& mesh) noexcept {
  MeshVolumeStats out{};
  const size_t nv = mesh.positions.size() / 3u, nt = mesh.indices.size() / 3u;
  if (nv == 0u || nt == 0u) return out;
  double rx = 0.0, ry = 0.0, rz = 0.0;
  for (size_t i = 0u; i < nv; ++i) {
    rx += mesh.positions[i * 3u]; ry += mesh.positions[i * 3u + 1u]; rz += mesh.positions[i * 3u + 2u];
  }
  const double inv = 1.0 / static_cast<double>(nv);
  rx *= inv; ry *= inv; rz *= inv;
  double v6 = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t i0 = mesh.indices[t * 3u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
    if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
    const double ax = mesh.positions[i0 * 3u] - rx, ay = mesh.positions[i0 * 3u + 1u] - ry, az = mesh.positions[i0 * 3u + 2u] - rz;
    const double bx = mesh.positions[i1 * 3u] - rx, by = mesh.positions[i1 * 3u + 1u] - ry, bz = mesh.positions[i1 * 3u + 2u] - rz;
    const double gx = mesh.positions[i2 * 3u] - rx, gy = mesh.positions[i2 * 3u + 1u] - ry, gz = mesh.positions[i2 * 3u + 2u] - rz;
    const double d = ax * (by * gz - bz * gy) + ay * (bz * gx - bx * gz) + az * (bx * gy - by * gx);
    v6 += d; cx += d * (ax + bx + gx); cy += d * (ay + by + gy); cz += d * (az + bz + gz);
  }
  out.signed_volume_m3 = v6 / 6.0;
  if (std::fabs(v6) > 1e-18) {
    const double f = 0.25 / v6;
    out.centroid_m = {static_cast<float>(rx + cx * f), static_cast<float>(ry + cy * f), static_cast<float>(rz + cz * f)};
  } else {
    out.centroid_m = {static_cast<float>(rx), static_cast<float>(ry), static_cast<float>(rz)};
  }
  return out;
}

/// Appends a watertight pole-welded outward-wound ellipsoid.
void append_pole_welded_ellipsoid(
    ProceduralBoneMesh& dst, const V3& ctr, const V3& rad, int n_lat, int n_lon, uint8_t mat_u8, uint8_t ao_u8) {
  n_lat = std::max(8, n_lat); n_lon = std::max(12, n_lon);
  const float rx = std::max(1e-5f, rad.x), ry = std::max(1e-5f, rad.y), rz = std::max(1e-5f, rad.z);
  const uint32_t top_id = push_vertex(dst, {ctr.x, ctr.y + ry, ctr.z}, {0.0f, 1.0f, 0.0f}, mat_u8, ao_u8, {1.0f, 0.0f, 0.0f}, 0.5f, 1.0f);
  const uint32_t rbase = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int i = 1; i < n_lat; ++i) {
    const float th = kPi * static_cast<float>(i) / static_cast<float>(n_lat);
    const float st = std::sin(th), ct = std::cos(th);
    for (int j = 0; j < n_lon; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(n_lon);
      const float cp = std::cos(ph), sp = std::sin(ph);
      push_vertex(dst, {ctr.x + rx * st * cp, ctr.y + ry * ct, ctr.z + rz * st * sp},
                  norm3({(st * cp) / rx, ct / ry, (st * sp) / rz}), mat_u8, ao_u8, norm3({-sp, 0.0f, cp}),
                  static_cast<float>(j) / static_cast<float>(n_lon), 1.0f - static_cast<float>(i) / static_cast<float>(n_lat));
    }
  }
  const uint32_t bot_id = push_vertex(dst, {ctr.x, ctr.y - ry, ctr.z}, {0.0f, -1.0f, 0.0f}, mat_u8, ao_u8, {1.0f, 0.0f, 0.0f}, 0.5f, 0.0f);
  for (int j = 0; j < n_lon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
    push_tri(dst, top_id, rbase + jn, rbase + static_cast<uint32_t>(j));
  }
  for (int i = 0; i < n_lat - 2; ++i) {
    const uint32_t rA = rbase + static_cast<uint32_t>(i * n_lon), rB = rbase + static_cast<uint32_t>((i + 1) * n_lon);
    for (int j = 0; j < n_lon; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
      push_tri(dst, rA + static_cast<uint32_t>(j), rA + jn, rB + jn);
      push_tri(dst, rA + static_cast<uint32_t>(j), rB + jn, rB + static_cast<uint32_t>(j));
    }
  }
  const uint32_t last_r = rbase + static_cast<uint32_t>((n_lat - 2) * n_lon);
  for (int j = 0; j < n_lon; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % n_lon);
    push_tri(dst, bot_id, last_r + static_cast<uint32_t>(j), last_r + jn);
  }
}

/// Appends a watertight dome-capped parallel-transport swept elliptical tube (strictly outward-wound).
void append_dome_tube(
    ProceduralBoneMesh& dst, const std::vector<V3>& pts, const std::vector<float>& ru_v,
    const std::vector<float>& rv_v, int segs, uint8_t mat_u8, uint8_t ao_start, uint8_t ao_end) {
  const size_t n = pts.size();
  if (n < 2u || ru_v.size() != n || rv_v.size() != n) return;
  segs = std::max(8, segs);
  std::vector<V3> tangs(n), u_ax(n), v_ax(n);
  for (size_t i = 0u; i < n; ++i) {
    const V3 d = (i == 0u) ? sub3(pts[1], pts[0])
                           : ((i + 1u == n) ? sub3(pts[n - 1u], pts[n - 2u]) : sub3(pts[i + 1u], pts[i - 1u]));
    tangs[i] = norm3(d, {1.0f, 0.0f, 0.0f});
    if (i == 0u) {
      const V3 ref = (std::fabs(tangs[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
      u_ax[0] = norm3(cross3(tangs[0], ref));
    } else {
      const V3 proj = sub3(u_ax[i - 1u], scale3(tangs[i], dot3(u_ax[i - 1u], tangs[i])));
      const V3 fb = (std::fabs(tangs[i].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
      u_ax[i] = (len3(proj) > 1e-5f) ? norm3(proj) : norm3(cross3(tangs[i], fb));
    }
    v_ax[i] = norm3(cross3(tangs[i], u_ax[i]));
  }
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0u; i < n; ++i) {
    const float q = static_cast<float>(i) / static_cast<float>(n - 1u);
    const uint8_t ao = static_cast<uint8_t>(std::lround(lerpf(static_cast<float>(ao_start), static_cast<float>(ao_end), q)));
    const float ru = std::max(1e-5f, ru_v[i]), rv = std::max(1e-5f, rv_v[i]);
    for (int s = 0; s < segs; ++s) {
      const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
      const float c = std::cos(th), sn = std::sin(th);
      const V3 off = add3(scale3(u_ax[i], c * ru), scale3(v_ax[i], sn * rv));
      const V3 nrm = norm3(add3(scale3(u_ax[i], c / ru), scale3(v_ax[i], sn / rv)));
      push_vertex(dst, add3(pts[i], off), nrm, mat_u8, ao, tangs[i], q, static_cast<float>(s) / static_cast<float>(segs));
    }
  }
  for (size_t i = 0u; i + 1u < n; ++i) {
    const uint32_t rA = base + static_cast<uint32_t>(i * static_cast<size_t>(segs));
    const uint32_t rB = base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      push_tri(dst, rA + static_cast<uint32_t>(s), rA + sn, rB + static_cast<uint32_t>(s));
      push_tri(dst, rA + sn, rB + sn, rB + static_cast<uint32_t>(s));
    }
  }
  auto emit_cap = [&](uint32_t start_ring, const V3& end_pt, const V3& u_e, const V3& v_e,
                      const V3& cap_dir, float ru, float rv, uint8_t ao, bool is_start) {
    static constexpr float kPhi[2] = {0.58f, 1.15f};
    const float rm = 0.5f * (ru + rv);
    uint32_t prev = start_ring;
    for (float phi : kPhi) {
      const uint32_t ring = static_cast<uint32_t>(dst.positions.size() / 3u);
      const float cp = std::cos(phi), sp = std::sin(phi);
      const V3 ctr = add3(end_pt, scale3(cap_dir, rm * sp * 0.78f));
      for (int s = 0; s < segs; ++s) {
        const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
        const V3 off = add3(scale3(u_e, std::cos(th) * ru * cp), scale3(v_e, std::sin(th) * rv * cp));
        push_vertex(dst, add3(ctr, off), norm3(add3(off, scale3(cap_dir, rm * sp))), mat_u8, ao, cap_dir, is_start ? 0.0f : 1.0f, 0.5f);
      }
      for (int s = 0; s < segs; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
        const uint32_t lo = is_start ? ring : prev, hi = is_start ? prev : ring;
        push_tri(dst, lo + static_cast<uint32_t>(s), lo + sn, hi + static_cast<uint32_t>(s));
        push_tri(dst, lo + sn, hi + sn, hi + static_cast<uint32_t>(s));
      }
      prev = ring;
    }
    const uint32_t pole = push_vertex(dst, add3(end_pt, scale3(cap_dir, rm * 0.80f)), cap_dir, mat_u8, ao, cap_dir, is_start ? 0.0f : 1.0f, 0.5f);
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      if (is_start) push_tri(dst, pole, prev + sn, prev + static_cast<uint32_t>(s));
      else push_tri(dst, pole, prev + static_cast<uint32_t>(s), prev + sn);
    }
  };
  emit_cap(base, pts.front(), u_ax.front(), v_ax.front(), neg3(tangs.front()),
           std::max(1e-5f, ru_v.front()), std::max(1e-5f, rv_v.front()), ao_start, true);
  emit_cap(base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs)), pts.back(), u_ax.back(), v_ax.back(),
           tangs.back(), std::max(1e-5f, ru_v.back()), std::max(1e-5f, rv_v.back()), ao_end, false);
}

/// Appends a watertight closed hollow sleeve (outer wall + inner lumen wall + annular end caps).
void append_hollow_sleeve(
    ProceduralBoneMesh& dst, const std::vector<V3>& pts, const std::vector<float>& rx_in,
    const std::vector<float>& ry_in, const std::vector<float>& rx_out, const std::vector<float>& ry_out,
    const std::vector<uint8_t>& mat_ring, const std::vector<uint8_t>& ao_ring, int segs) {
  const size_t n = pts.size();
  if (n < 2u || rx_in.size() != n || ry_in.size() != n || rx_out.size() != n || ry_out.size() != n) return;
  segs = std::max(8, segs);
  std::vector<V3> tangs(n), u_ax(n), v_ax(n);
  for (size_t i = 0u; i < n; ++i) {
    const V3 d = (i == 0u) ? sub3(pts[1], pts[0])
                           : ((i + 1u == n) ? sub3(pts[n - 1u], pts[n - 2u]) : sub3(pts[i + 1u], pts[i - 1u]));
    tangs[i] = norm3(d, {1.0f, 0.0f, 0.0f});
    V3 u = cross3({0.0f, 1.0f, 0.0f}, tangs[i]);
    if (len3(u) < 1e-4f) u = {0.0f, 0.0f, 1.0f};
    u = norm3(u);
    if (dot3(u, {0.0f, 0.0f, 1.0f}) < 0.0f) u = neg3(u);
    u_ax[i] = u;
    v_ax[i] = norm3(cross3(tangs[i], u));
  }
  auto emit_rings = [&](const std::vector<float>& rx_v, const std::vector<float>& ry_v, bool inner) -> uint32_t {
    const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (size_t i = 0u; i < n; ++i) {
      const float q = static_cast<float>(i) / static_cast<float>(n - 1u);
      const uint8_t ao = inner ? static_cast<uint8_t>(std::max<int>(45, static_cast<int>(ao_ring[i]) - 28)) : ao_ring[i];
      for (int s = 0; s < segs; ++s) {
        const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
        const float c = std::cos(th), sn = std::sin(th);
        const V3 off = add3(scale3(u_ax[i], c * rx_v[i]), scale3(v_ax[i], sn * ry_v[i]));
        V3 nrm = norm3(add3(scale3(u_ax[i], c / std::max(1e-5f, rx_v[i])), scale3(v_ax[i], sn / std::max(1e-5f, ry_v[i]))));
        if (inner) nrm = neg3(nrm);
        push_vertex(dst, add3(pts[i], off), nrm, mat_ring[i], ao, tangs[i], q, static_cast<float>(s) / static_cast<float>(segs));
      }
    }
    return base;
  };
  const uint32_t out_base = emit_rings(rx_out, ry_out, false);
  const uint32_t in_base = emit_rings(rx_in, ry_in, true);
  for (size_t i = 0u; i + 1u < n; ++i) {
    const uint32_t oA = out_base + static_cast<uint32_t>(i * static_cast<size_t>(segs));
    const uint32_t oB = out_base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    const uint32_t iA = in_base + static_cast<uint32_t>(i * static_cast<size_t>(segs));
    const uint32_t iB = in_base + static_cast<uint32_t>((i + 1u) * static_cast<size_t>(segs));
    for (int s = 0; s < segs; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
      push_tri(dst, oA + static_cast<uint32_t>(s), oA + sn, oB + static_cast<uint32_t>(s));
      push_tri(dst, oA + sn, oB + sn, oB + static_cast<uint32_t>(s));
      push_tri(dst, iA + static_cast<uint32_t>(s), iB + static_cast<uint32_t>(s), iA + sn);
      push_tri(dst, iA + sn, iB + static_cast<uint32_t>(s), iB + sn);
    }
  }
  const uint32_t oL = out_base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
  const uint32_t iL = in_base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(segs));
  for (int s = 0; s < segs; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % segs);
    push_tri(dst, out_base + static_cast<uint32_t>(s), in_base + static_cast<uint32_t>(s), out_base + sn);
    push_tri(dst, out_base + sn, in_base + static_cast<uint32_t>(s), in_base + sn);
    push_tri(dst, oL + static_cast<uint32_t>(s), oL + sn, iL + static_cast<uint32_t>(s));
    push_tri(dst, oL + sn, iL + sn, iL + static_cast<uint32_t>(s));
  }
}

struct EarAnchorFrame {
  EarSide side = EarSide::Left;
  float sx = 1.0f, h_scale = 1.0f, oss_scale = 0.001f;
  V3 head_ctr{0.0f, 0.666f, -0.015f}, tm_center_m{0.044f, 0.633f, -0.028f};
  V3 meatus_lateral_m{0.0685f, 0.636f, -0.026f}, tympanic_cavity_m{0.040f, 0.633f, -0.029f};
  V3 vestibule_center_m{0.035f, 0.634f, -0.030f}, cochlea_base_m{0.0315f, 0.6315f, -0.0245f};
};

bool compute_part_bbox(const ProceduralBoneMesh& m, V3& out_mn, V3& out_mx, int side_filter = 0, float mid_x = 0.0f) noexcept {
  const size_t nv = m.positions.size() / 3u;
  if (nv == 0u) return false;
  V3 mn{1e9f, 1e9f, 1e9f}, mx{-1e9f, -1e9f, -1e9f};
  size_t cnt = 0u;
  for (size_t i = 0u; i < nv; ++i) {
    const V3 p{m.positions[i * 3u], m.positions[i * 3u + 1u], m.positions[i * 3u + 2u]};
    if (!is_finite3(p) || (side_filter > 0 && p.x < mid_x) || (side_filter < 0 && p.x > mid_x)) continue;
    mn = {std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z)};
    mx = {std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z)};
    ++cnt;
  }
  if (cnt == 0u) return false;
  out_mn = mn; out_mx = mx;
  return true;
}

EarAnchorFrame resolve_ear_anchor(const ProceduralSkeleton& skel, const BodyGenome& genome, EarSide side) noexcept {
  EarAnchorFrame a{};
  a.side = side;
  a.sx = (side == EarSide::Left) ? 1.0f : -1.0f;
  a.h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  a.oss_scale = 0.001f * clampf(0.97f + 0.06f * clamp01((static_cast<float>(genome.height_m) - 1.50f) / 0.45f), 0.94f, 1.06f);
  V3 head_ctr{0.0f, 0.666f * a.h_scale, -0.015f * a.h_scale};
  V3 head_half{0.070f * a.h_scale, 0.076f * a.h_scale, 0.096f * a.h_scale};
  for (const auto& p : skel.parts) {
    if (p.name == "Head" || p.name == "Cranium" || p.name == "Skin_HeadFace") {
      V3 mn{}, mx{};
      if (compute_part_bbox(p, mn, mx)) {
        head_ctr = scale3(add3(mn, mx), 0.5f); head_half = scale3(sub3(mx, mn), 0.5f);
        break;
      }
    }
  }
  a.head_ctr = head_ctr;
  a.tympanic_cavity_m = {head_ctr.x + a.sx * head_half.x * 0.56f, head_ctr.y - head_half.y * 0.44f, head_ctr.z - head_half.z * 0.16f};

  const std::string sfx = (side == EarSide::Left) ? "_L" : "_R";
  const std::string mal_n = "Malleus" + sfx, tm_n = "OpenEar_TympanicMembrane" + sfx, tmp_n = "Temporal" + sfx;
  const std::string lab_oe = "OpenEar_VestibuleSemicircularCanals" + sfx, lab_fb = "BonyLabyrinth_EminentiaArcuata" + sfx;
  bool has_mal = false, has_tm = false, has_lab = false;
  V3 lab_ctr{};
  for (const auto& p : skel.parts) {
    V3 mn{}, mx{};
    if (p.name == mal_n && compute_part_bbox(p, mn, mx)) { a.tympanic_cavity_m = scale3(add3(mn, mx), 0.5f); has_mal = true; }
    else if (p.name == tm_n && compute_part_bbox(p, mn, mx)) { a.tm_center_m = scale3(add3(mn, mx), 0.5f); has_tm = true; }
    else if ((p.name == lab_oe || p.name == lab_fb) && compute_part_bbox(p, mn, mx)) { lab_ctr = scale3(add3(mn, mx), 0.5f); has_lab = true; }
    else if (!has_mal && starts_with(p.name, tmp_n.c_str()) && compute_part_bbox(p, mn, mx)) {
      const V3 tc = scale3(add3(mn, mx), 0.5f);
      a.tympanic_cavity_m = {tc.x - a.sx * 0.002f, tc.y - 0.004f, tc.z};
    }
  }
  const float sc = a.oss_scale / 0.001f;
  if (!has_tm) a.tm_center_m = add3(a.tympanic_cavity_m, {a.sx * 0.0036f * sc, 0.0f, 0.0005f * sc});
  a.meatus_lateral_m = add3(a.tm_center_m, {a.sx * 0.0242f * sc, 0.0024f * sc, -0.0018f * sc});

  const int side_filter = (side == EarSide::Left) ? 1 : -1;
  for (const auto& p : skel.parts) {
    if (p.name == "Auricle_TragiAndCanal" || p.name == "Auricle_ElasticCartilage") {
      V3 mn{}, mx{};
      if (compute_part_bbox(p, mn, mx, side_filter, head_ctr.x)) {
        const V3 delta = sub3(scale3(add3(mn, mx), 0.5f), a.tm_center_m);
        const float dist = len3(delta);
        if (dist > 0.014f && dist < 0.048f && (delta.x * a.sx) > 0.010f) {
          a.meatus_lateral_m = add3(a.tm_center_m, scale3(norm3(delta), clampf(dist, 0.022f * sc, 0.0275f * sc)));
          break;
        }
      }
    }
  }
  a.vestibule_center_m = has_lab ? lab_ctr : add3(a.tympanic_cavity_m, {-a.sx * 0.0052f * sc, 0.0010f * sc, -0.0010f * sc});
  a.cochlea_base_m = add3(a.tympanic_cavity_m, {-a.sx * 0.0085f * sc, -0.0015f * sc, 0.0045f * sc});
  return a;
}

inline void eval_canal_radii_mm(float s, float scale_f, float& out_rx_mm, float& out_ry_mm) noexcept {
  const float u = clamp01(s);
  const float isth_dip = std::exp(-std::pow((u - 0.60f) / 0.21f, 2.0f));
  out_rx_mm = std::max(1.8f, (4.10f * (1.0f - u) + 3.55f * u - 1.28f * isth_dip) * scale_f);
  out_ry_mm = std::max(2.2f, (4.60f * (1.0f - u) + 4.40f * u - 1.18f * isth_dip) * scale_f);
}

inline V3 eval_eac_centerline(const EarAnchorFrame& a, float s) noexcept {
  const float u = clamp01(s), sc = a.oss_scale / 0.001f;
  const V3 base = lerp3(a.tm_center_m, a.meatus_lateral_m, u);
  const float arch_y = 0.0021f * std::sin(kPi * std::pow(u, 0.85f)) * sc;
  const float s_z = -0.0019f * std::sin(2.0f * kPi * (u - 0.08f)) * std::sin(kPi * u) * sc;
  return {base.x, base.y + arch_y, base.z + s_z};
}

void refresh_migration_derived_fields(CerumenMigrationState& st) noexcept {
  const float ds_mm = std::max(0.2f, st.canal_length_mm / static_cast<float>(kCerumenCanalStations));
  const float rho = lerpf(1.12f, 0.96f, clamp01(st.cerumen_wet_01));
  float total_m = 0.0f, sum_ms = 0.0f, sum_ma = 0.0f, max_occ = 0.0f;
  for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
    st.wax_mass_mg[k] = std::max(0.0f, std::isfinite(st.wax_mass_mg[k]) ? st.wax_mass_mg[k] : 0.0f);
    st.wax_age_days[k] = clampf(st.wax_age_days[k], 0.0f, 3650.0f);
    const float v_lum = kPi * st.canal_rx_mm[k] * st.canal_ry_mm[k] * ds_mm;
    const float occ = clamp01((st.wax_mass_mg[k] / rho) / std::max(1e-4f, v_lum));
    const float r_eq = std::sqrt(std::max(1e-4f, st.canal_rx_mm[k] * st.canal_ry_mm[k]));
    st.wax_thickness_mm[k] = r_eq * (1.0f - std::sqrt(1.0f - occ));
    total_m += st.wax_mass_mg[k];
    sum_ms += st.wax_mass_mg[k] * st.station_s[k];
    sum_ma += st.wax_mass_mg[k] * st.wax_age_days[k];
    max_occ = std::max(max_occ, occ);
  }
  st.total_wax_mass_mg = total_m;
  st.weighted_mean_s = (total_m > 1e-6f) ? (sum_ms / total_m) : 0.72f;
  st.weighted_mean_age_days = (total_m > 1e-6f) ? (sum_ma / total_m) : 0.0f;
  st.max_occlusion_01 = max_occ;
  st.has_impacted_plug = (max_occ >= 0.85f);
}

std::array<std::array<float, 3>, 3> compute_canal_normals(EarSide side, float reid_tilt_deg) noexcept {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  V3 n_hor = (side == EarSide::Left) ? V3{0.0f, 1.0f, 0.0f} : V3{0.0f, -1.0f, 0.0f};
  V3 n_ant = (side == EarSide::Left) ? V3{-kInvSqrt2, 0.0f, kInvSqrt2} : V3{-kInvSqrt2, 0.0f, -kInvSqrt2};
  V3 n_pos = (side == EarSide::Left) ? V3{-kInvSqrt2, 0.0f, -kInvSqrt2} : V3{-kInvSqrt2, 0.0f, kInvSqrt2};
  const float tilt = clampf(reid_tilt_deg, -35.0f, 35.0f) * kDeg2Rad;
  if (std::fabs(tilt) > 1e-5f) {
    const float c = std::cos(tilt), s = std::sin(tilt);
    auto rx = [c, s](const V3& v) noexcept -> V3 { return {v.x, v.y * c - v.z * s, v.y * s + v.z * c}; };
    n_hor = norm3(rx(n_hor)); n_ant = norm3(rx(n_ant)); n_pos = norm3(rx(n_pos));
  }
  return {to_arr3(n_hor), to_arr3(n_ant), to_arr3(n_pos)};
}

ProceduralBoneMesh build_eac_lining_mesh(
    const EarAnchorFrame& a, int axial_rings, int radial_segs, float& out_len_mm, float& out_isth_diam_mm) {
  ProceduralBoneMesh m{};
  m.fma_id = "FMA:61734";
  m.name = std::string("Ear_ExternalAuditoryCanal") + ((a.side == EarSide::Left) ? "_L" : "_R");
  m.material = BoneMaterialKind::HumanSkin;
  m.hounsfield_units = 38.0f;

  const int nr = std::clamp(axial_rings, 12, 48), ns = std::clamp(radial_segs, 10, 32);
  const float sc = a.oss_scale / 0.001f;
  std::vector<V3> pts(static_cast<size_t>(nr));
  std::vector<float> rx_in(static_cast<size_t>(nr)), ry_in(static_cast<size_t>(nr));
  std::vector<float> rx_out(static_cast<size_t>(nr)), ry_out(static_cast<size_t>(nr));
  std::vector<uint8_t> mats(static_cast<size_t>(nr)), aos(static_cast<size_t>(nr));
  float min_rx = 1e9f;
  for (int i = 0; i < nr; ++i) {
    const float s = static_cast<float>(i) / static_cast<float>(nr - 1);
    const size_t idx = static_cast<size_t>(i);
    pts[idx] = eval_eac_centerline(a, s);
    float rx_mm = 0.0f, ry_mm = 0.0f;
    eval_canal_radii_mm(s, sc, rx_mm, ry_mm);
    min_rx = std::min(min_rx, rx_mm);
    const float w_mm = (s >= 0.62f) ? 1.10f : 0.65f;
    rx_in[idx] = rx_mm * 0.001f; ry_in[idx] = ry_mm * 0.001f;
    rx_out[idx] = (rx_mm + w_mm) * 0.001f; ry_out[idx] = (ry_mm + w_mm) * 0.001f;
    mats[idx] = static_cast<uint8_t>((s >= 0.64f) ? BoneMaterialKind::AuricularElasticCartilage : BoneMaterialKind::HumanSkin);
    aos[idx] = static_cast<uint8_t>(std::lround(lerpf(110.0f, 224.0f, s)));
  }
  float arc_m = 0.0f;
  for (size_t i = 0u; i + 1u < pts.size(); ++i) arc_m += len3(sub3(pts[i + 1u], pts[i]));
  out_len_mm = arc_m * 1000.0f;
  out_isth_diam_mm = 2.0f * min_rx;
  append_hollow_sleeve(m, pts, rx_in, ry_in, rx_out, ry_out, mats, aos, ns);
  recompute_mesh_normals_parallel(m);
  return m;
}

ProceduralBoneMesh build_tympanic_membrane_mesh(
    const EarAnchorFrame& a, float& out_major_mm, float& out_minor_mm, float& out_tilt_deg,
    V3& out_umbo_m, V3& out_cone_normal, float& out_cone_align_01) {
  ProceduralBoneMesh m{};
  m.fma_id = "FMA:9595";
  m.name = std::string("Ear_TympanicMembrane") + ((a.side == EarSide::Left) ? "_L" : "_R");
  m.material = BoneMaterialKind::LabyrinthMembrane;
  m.hounsfield_units = 90.0f;

  const float sc = a.oss_scale / 0.001f;
  const float semi_v = 0.00475f * sc, semi_h = 0.00425f * sc;
  out_major_mm = semi_v * 2000.0f; out_minor_mm = semi_h * 2000.0f; out_tilt_deg = 55.0f;

  const V3 n_tm = norm3({a.sx * 0.81915f, -0.4540f, 0.3504f});
  const V3 v_sup = norm3(sub3({0.0f, 1.0f, 0.0f}, scale3(n_tm, n_tm.y)));
  V3 u_ant = norm3(cross3(v_sup, n_tm));
  if (dot3(u_ant, {0.0f, 0.0f, 1.0f}) < 0.0f) u_ant = neg3(u_ant);
  const V3 e2 = norm3(cross3(n_tm, u_ant));
  const float e2_sign = (dot3(e2, v_sup) >= 0.0f) ? 1.0f : -1.0f;

  auto eval_tm = [&](float u_n, float v_n, float& out_t) noexcept -> V3 {
    const float r_u = std::sqrt(u_n * u_n + (v_n + 0.08f) * (v_n + 0.08f));
    const float flacc = smoothstep01((v_n - 0.56f) / 0.22f) * std::exp(-std::pow(u_n / 0.58f, 2.0f));
    const float depth = 0.00180f * sc * std::pow(clamp01(1.0f - r_u), 1.15f) * (1.0f - 0.82f * flacc);
    const float d_man = std::fabs(u_n - 0.14f * std::max(0.0f, v_n + 0.08f));
    const float man_w = std::exp(-std::pow(d_man / 0.09f, 2.0f)) * smoothstep01((v_n + 0.12f) / 0.10f) *
                        (1.0f - smoothstep01((v_n - 0.58f) / 0.16f));
    const float ann = smoothstep01((std::sqrt(u_n * u_n + v_n * v_n) - 0.82f) / 0.18f);
    out_t = (0.00014f + 0.00014f * ann + 0.00008f * flacc) * sc;
    return add3(a.tm_center_m, add3(add3(scale3(u_ant, u_n * semi_h), scale3(v_sup, v_n * semi_v)),
                                    scale3(n_tm, 0.00028f * sc * man_w - depth)));
  };
  float ut = 0.0f;
  out_umbo_m = eval_tm(0.0f, -0.08f, ut);

  // Anteroinferior otoscopic cone-of-light surface normal alignment with external canal axis
  {
    float t0 = 0.0f;
    const float cu = 0.42f, cv = -0.44f, eps = 0.02f;
    V3 ncol = norm3(cross3(sub3(eval_tm(cu + eps, cv, t0), eval_tm(cu - eps, cv, t0)),
                           sub3(eval_tm(cu, cv + eps, t0), eval_tm(cu, cv - eps, t0))));
    if (dot3(ncol, n_tm) < 0.0f) ncol = neg3(ncol);
    out_cone_normal = ncol;
    out_cone_align_01 = clamp01(dot3(ncol, norm3(sub3(a.meatus_lateral_m, a.tm_center_m))));
  }

  constexpr int kR = 8, kA = 28;
  const uint8_t mat_u8 = static_cast<uint8_t>(BoneMaterialKind::LabyrinthMembrane);
  auto emit_face = [&](float fsign, uint32_t& out_c, uint32_t& out_b) {
    float ct = 0.0f;
    const V3 p0 = eval_tm(0.0f, 0.0f, ct), n0 = (fsign > 0.0f) ? n_tm : neg3(n_tm);
    out_c = push_vertex(m, add3(p0, scale3(n_tm, fsign * 0.5f * ct)), n0, mat_u8, 198u, u_ant, 0.5f, 0.5f);
    out_b = static_cast<uint32_t>(m.positions.size() / 3u);
    for (int r = 1; r <= kR; ++r) {
      const float rn = static_cast<float>(r) / static_cast<float>(kR);
      const uint8_t ao = static_cast<uint8_t>(std::lround(lerpf(188.0f, 228.0f, rn)));
      for (int s = 0; s < kA; ++s) {
        const float th = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kA);
        const float u_n = rn * std::cos(th), v_n = rn * std::sin(th) * e2_sign;
        float tk = 0.0f;
        const V3 ps = eval_tm(u_n, v_n, tk);
        push_vertex(m, add3(ps, scale3(n_tm, fsign * 0.5f * tk)), n0, mat_u8, ao,
                    norm3(add3(scale3(u_ant, u_n), scale3(v_sup, v_n)), u_ant), 0.5f + 0.5f * u_n, 0.5f + 0.5f * v_n);
      }
    }
  };
  uint32_t fc = 0u, fb = 0u, bc = 0u, bb = 0u;
  emit_face(1.0f, fc, fb); emit_face(-1.0f, bc, bb);
  for (int s = 0; s < kA; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kA);
    push_tri(m, fc, fb + static_cast<uint32_t>(s), fb + sn);
    push_tri(m, bc, bb + sn, bb + static_cast<uint32_t>(s));
  }
  for (int r = 0; r < kR - 1; ++r) {
    const uint32_t fA = fb + static_cast<uint32_t>(r * kA), fB = fb + static_cast<uint32_t>((r + 1) * kA);
    const uint32_t bA = bb + static_cast<uint32_t>(r * kA), bB = bb + static_cast<uint32_t>((r + 1) * kA);
    for (int s = 0; s < kA; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % kA);
      push_tri(m, fA + static_cast<uint32_t>(s), fB + static_cast<uint32_t>(s), fB + sn);
      push_tri(m, fA + static_cast<uint32_t>(s), fB + sn, fA + sn);
      push_tri(m, bA + static_cast<uint32_t>(s), bB + sn, bB + static_cast<uint32_t>(s));
      push_tri(m, bA + static_cast<uint32_t>(s), bA + sn, bB + sn);
    }
  }
  const uint32_t fRim = fb + static_cast<uint32_t>((kR - 1) * kA), bRim = bb + static_cast<uint32_t>((kR - 1) * kA);
  for (int s = 0; s < kA; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % kA);
    push_tri(m, fRim + static_cast<uint32_t>(s), bRim + static_cast<uint32_t>(s), bRim + sn);
    push_tri(m, fRim + static_cast<uint32_t>(s), bRim + sn, fRim + sn);
  }
  recompute_mesh_normals_parallel(m);
  return m;
}

ProceduralBoneMesh build_cerumen_mesh(
    const EarAnchorFrame& a, const CerumenMigrationState& st, const CerumenMaterialReport& mr, const V3& gravity_dir) {
  ProceduralBoneMesh m{};
  m.fma_id = "FMA:62988";
  m.name = std::string("BioFluid_Cerumen") + ((a.side == EarSide::Left) ? "_L" : "_R");
  m.material = mr.is_wet_phenotype ? BoneMaterialKind::SubcutaneousAdipose : BoneMaterialKind::DentalPlaque;
  m.hounsfield_units = mr.hounsfield_units;
  const uint8_t mat_u8 = static_cast<uint8_t>(m.material);
  const uint32_t sseed = (a.side == EarSide::Left) ? 0xC301u : 0xC302u;
  constexpr float kClr = 0.00006f;
  // Tympanic-membrane safe clearance zone (s >= 0.085, >2.1 mm lateral to eardrum umbo):
  // prevents cerumen geometry or hygiene clearance from ever penetrating the eardrum.
  constexpr float kTmSafeS = 0.085f;

  if (mr.is_flaky_lamellar) {
    for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
      if (st.station_s[k] < kTmSafeS) continue;
      const float tk_mm = st.wax_thickness_mm[k];
      if (tk_mm < 0.025f) continue;
      const float s = st.station_s[k];
      const V3 ctr = eval_eac_centerline(a, s);
      const V3 tang = norm3(sub3(eval_eac_centerline(a, std::min(1.0f, s + 0.03f)),
                                 eval_eac_centerline(a, std::max(0.0f, s - 0.03f))), {a.sx, 0.0f, 0.0f});
      V3 u_ax = cross3({0.0f, 1.0f, 0.0f}, tang);
      u_ax = (len3(u_ax) < 1e-4f) ? V3{0.0f, 0.0f, 1.0f} : norm3(u_ax);
      const V3 v_ax = norm3(cross3(tang, u_ax));
      const float rx = std::max(0.0005f, st.canal_rx_mm[k] * 0.001f - kClr);
      const float ry = std::max(0.0005f, st.canal_ry_mm[k] * 0.001f - kClr);
      const int nf = std::clamp(static_cast<int>(2.0f + tk_mm * 3.5f), 2, 6);
      const uint8_t ao = static_cast<uint8_t>(std::lround(lerpf(145.0f, 226.0f, s)));
      for (int fi = 0; fi < nf; ++fi) {
        const uint32_t sd = sseed + static_cast<uint32_t>(k * 97u + static_cast<size_t>(fi) * 31u);
        const float ang = 2.0f * kPi * (static_cast<float>(fi) + 0.7f * rand01(sd)) / static_cast<float>(nf);
        const float ft = clampf(0.00018f + 0.00028f * rand01(sd + 1u) + tk_mm * 0.00028f, 0.00016f, 0.00095f);
        const float rs = clampf(1.0f - ft / std::max(0.001f, std::min(rx, ry)) - 0.12f * rand01(sd + 2u), 0.18f, 0.90f);
        const V3 pos = add3(ctr, add3(scale3(u_ax, std::cos(ang) * rx * rs), scale3(v_ax, std::sin(ang) * ry * rs)));
        const V3 rad{clampf(0.00055f + 0.00055f * rand01(sd + 3u), 0.0004f, rx * 0.48f), ft,
                     clampf(0.00060f + 0.00050f * rand01(sd + 4u), 0.0004f, ry * 0.48f)};
        append_pole_welded_ellipsoid(m, pos, rad, 6, 10, mat_u8, ao);
      }
    }
    if (st.max_occlusion_01 >= 0.70f) {
      std::vector<V3> pts; std::vector<float> ru, rv;
      for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
        if (st.station_s[k] < kTmSafeS) continue;
        const float r_eq = std::sqrt(st.canal_rx_mm[k] * st.canal_ry_mm[k]);
        const float occ = clamp01(1.0f - std::pow(std::max(0.0f, 1.0f - st.wax_thickness_mm[k] / std::max(0.1f, r_eq)), 2.0f));
        if (occ >= 0.42f) {
          pts.push_back(eval_eac_centerline(a, st.station_s[k]));
          const float rf = clampf(std::sqrt(occ), 0.35f, 0.96f);
          ru.push_back(std::max(0.0003f, st.canal_rx_mm[k] * 0.001f * rf - kClr));
          rv.push_back(std::max(0.0003f, st.canal_ry_mm[k] * 0.001f * rf - kClr));
        }
      }
      if (pts.size() >= 2u) append_dome_tube(m, pts, ru, rv, 12, mat_u8, 160u, 210u);
    }
  } else {
    size_t k0 = kCerumenCanalStations, k1 = 0u;
    for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
      if (st.station_s[k] >= kTmSafeS && st.wax_thickness_mm[k] >= 0.025f) {
        k0 = std::min(k0, k); k1 = std::max(k1, k);
      }
    }
    if (k0 < k1) {
      if (st.max_occlusion_01 >= 0.78f) {
        std::vector<V3> pts; std::vector<float> ru, rv;
        for (size_t k = k0; k <= k1; ++k) {
          const float r_eq = std::sqrt(st.canal_rx_mm[k] * st.canal_ry_mm[k]);
          const float occ = clamp01(1.0f - std::pow(std::max(0.0f, 1.0f - st.wax_thickness_mm[k] / std::max(0.1f, r_eq)), 2.0f));
          if (occ < 0.12f) continue;
          pts.push_back(add3(eval_eac_centerline(a, st.station_s[k]), scale3(gravity_dir, 0.00025f * (1.0f - occ))));
          const float fr = clampf(std::sqrt(occ), 0.25f, 0.96f);
          ru.push_back(std::max(0.0003f, st.canal_rx_mm[k] * 0.001f * fr - kClr));
          rv.push_back(std::max(0.0003f, st.canal_ry_mm[k] * 0.001f * fr - kClr));
        }
        if (pts.size() >= 2u) append_dome_tube(m, pts, ru, rv, 14, mat_u8, 130u, 196u);
      } else {
        std::vector<V3> pts; std::vector<float> rxi, ryi, rxo, ryo; std::vector<uint8_t> mats, aos;
        for (size_t k = k0; k <= k1; ++k) {
          const float s = st.station_s[k], tk = std::max(0.00008f, st.wax_thickness_mm[k] * 0.001f);
          const float ox = std::max(0.0006f, st.canal_rx_mm[k] * 0.001f - kClr);
          const float oy = std::max(0.0006f, st.canal_ry_mm[k] * 0.001f - kClr);
          pts.push_back(eval_eac_centerline(a, s));
          rxo.push_back(ox); ryo.push_back(oy);
          rxi.push_back(std::max(0.00025f, ox - std::min(tk, ox * 0.72f)));
          ryi.push_back(std::max(0.00025f, oy - std::min(tk, oy * 0.72f)));
          mats.push_back(mat_u8); aos.push_back(static_cast<uint8_t>(std::lround(lerpf(125.0f, 208.0f, s))));
        }
        if (pts.size() >= 2u) append_hollow_sleeve(m, pts, rxi, ryi, rxo, ryo, mats, aos, 14);
      }
    }
  }
  if (m.positions.empty()) {
    append_pole_welded_ellipsoid(m, add3(eval_eac_centerline(a, 0.76f), scale3(gravity_dir, 0.0015f)),
                                 {0.0006f, 0.0004f, 0.0006f}, 8, 12, mat_u8, 190u);
  }
  recompute_mesh_normals_parallel(m);
  return m;
}

ProceduralBoneMesh build_middle_ear_effusion_mesh(
    const EarAnchorFrame& a, float fill_01, const V3& gravity_dir, float eustachian_dapa, MiddleEarEffusionReport& rep) {
  ProceduralBoneMesh m{};
  m.fma_id = "FMA:61334";
  m.name = std::string("BioFluid_MiddleEarEffusion") + ((a.side == EarSide::Left) ? "_L" : "_R");
  m.material = BoneMaterialKind::ReproductiveFollicleFluid;
  m.hounsfield_units = 15.0f;

  const float sc = a.oss_scale / 0.001f;
  const V3 crad{0.0032f * sc, 0.0072f * sc, 0.0067f * sc};
  const float cav_ml = (4.0f / 3.0f) * kPi * crad.x * crad.y * crad.z * kM3ToMl;
  const float fill = clamp01(fill_01);
  const V3 g = norm3(gravity_dir, {0.0f, -1.0f, 0.0f}), up = neg3(g);

  rep.present = (fill > 0.01f);
  rep.cavity_volume_ml = cav_ml; rep.fill_fraction_01 = fill;
  rep.effusion_volume_ml = cav_ml * fill; rep.air_volume_ml = cav_ml * (1.0f - fill);
  rep.cavity_center_m = to_arr3(a.tympanic_cavity_m); rep.fluid_centroid_m = to_arr3(a.tympanic_cavity_m);
  rep.effective_gravity_dir = to_arr3(g); rep.eustachian_pressure_dapa = clampf(eustachian_dapa, -350.0f, 150.0f);

  // Chronic Eustachian negative pressure (-80..-350 daPa) drives mucoid serous transudation.
  const float neg_et_01 = smoothstep01((-rep.eustachian_pressure_dapa - 60.0f) / 220.0f);
  BioFluidMaterialProps fp{};
  fp.kind = BioFluidKind::SerousExudate; fp.density_kg_m3 = lerpf(1016.0f, 1026.0f, neg_et_01);
  fp.zero_shear_viscosity_pa_s = lerpf(0.0022f, 0.0068f, neg_et_01);
  fp.inf_shear_viscosity_pa_s = lerpf(0.0013f, 0.0024f, neg_et_01);
  fp.carreau_relaxation_s = lerpf(0.14f, 0.42f, neg_et_01);
  fp.power_law_index_n = lerpf(0.88f, 0.68f, neg_et_01);
  fp.surface_tension_n_m = lerpf(0.057f, 0.051f, neg_et_01);
  fp.skin_contact_angle_deg = lerpf(44.0f, 36.0f, neg_et_01); fp.adhesion_01 = lerpf(0.58f, 0.74f, neg_et_01);
  fp.cohesion_01 = lerpf(0.56f, 0.72f, neg_et_01); fp.ior = lerpf(1.340f, 1.346f, neg_et_01);
  fp.base_tint_rgb = lerp_rgb({0.93f, 0.84f, 0.48f}, {0.86f, 0.72f, 0.32f}, neg_et_01);
  fp.pH = 7.40f; fp.water_fraction_01 = lerpf(0.95f, 0.90f, neg_et_01);
  fp.solid_particulate_01 = lerpf(0.025f, 0.065f, neg_et_01);
  rep.fluid_props = fp;
  if (!rep.present) return m;

  // Affine unit-sphere gravity frame: dot(A*s, up) = h_half * dot(s, n_s) -> exact plane slice!
  const V3 a_up{crad.x * up.x, crad.y * up.y, crad.z * up.z};
  const float h_half = std::max(1e-5f, len3(a_up));
  const V3 n_s = norm3(a_up);
  const V3 ref = (std::fabs(n_s.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 e1 = norm3(cross3(ref, n_s)), e2 = norm3(cross3(n_s, e1));

  float q_lo = -1.0f, q_hi = 1.0f;
  for (int it = 0; it < 32; ++it) {
    const float qm = 0.5f * (q_lo + q_hi);
    if (0.25f * (qm + 1.0f) * (qm + 1.0f) * (2.0f - qm) < fill) q_lo = qm; else q_hi = qm;
  }
  const float q_cut = clampf(0.5f * (q_lo + q_hi), -0.96f, 0.96f);
  const float r_cut = std::sin(std::acos(q_cut));
  const float men_dq = std::min(0.14f * (1.0f - q_cut), 0.00068f / h_half);
  rep.meniscus_height_mm = men_dq * h_half * 1000.0f;

  auto map_e = [&](const V3& s) noexcept -> V3 {
    return {a.tympanic_cavity_m.x + crad.x * s.x, a.tympanic_cavity_m.y + crad.y * s.y, a.tympanic_cavity_m.z + crad.z * s.z};
  };

  constexpr int kWR = 10, kCR = 5, kL = 28;
  const uint8_t mat_u8 = static_cast<uint8_t>(BoneMaterialKind::ReproductiveFollicleFluid);
  const uint32_t bot_id = push_vertex(m, map_e(neg3(n_s)), g, mat_u8, 170u, e1, 0.5f, 0.0f);
  const float phi_rim = std::acos(std::min(0.985f, q_cut + men_dq));
  const uint32_t wbase = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int i = 1; i <= kWR; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kWR);
    const float phi = kPi - t * (kPi - phi_rim), sp = std::sin(phi), cp = std::cos(phi);
    const uint8_t ao = static_cast<uint8_t>(std::lround(lerpf(172.0f, 226.0f, t)));
    for (int j = 0; j < kL; ++j) {
      const float th = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kL);
      const V3 spt = add3(add3(scale3(e1, sp * std::cos(th)), scale3(e2, sp * std::sin(th))), scale3(n_s, cp));
      push_vertex(m, map_e(spt), norm3({spt.x / crad.x, spt.y / crad.y, spt.z / crad.z}), mat_u8, ao, up,
                  static_cast<float>(j) / static_cast<float>(kL), t);
    }
  }
  const uint32_t cbase = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int r = 1; r < kCR; ++r) {
    const float rn = 1.0f - static_cast<float>(r) / static_cast<float>(kCR);
    const float qr = q_cut + men_dq * std::exp(-(1.0f - rn) * 3.8f);
    const float rr = rn * std::min(r_cut, std::sqrt(std::max(1e-4f, 1.0f - qr * qr)));
    for (int j = 0; j < kL; ++j) {
      const float th = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kL);
      const V3 spt = add3(add3(scale3(e1, rr * std::cos(th)), scale3(e2, rr * std::sin(th))), scale3(n_s, qr));
      push_vertex(m, map_e(spt), up, mat_u8, 232u, e1, 0.5f, 0.9f);
    }
  }
  const uint32_t top_c = push_vertex(m, map_e(scale3(n_s, q_cut)), up, mat_u8, 236u, e1, 0.5f, 1.0f);

  for (int j = 0; j < kL; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kL);
    push_tri(m, bot_id, wbase + jn, wbase + static_cast<uint32_t>(j));
  }
  for (int i = 0; i < kWR - 1; ++i) {
    const uint32_t rA = wbase + static_cast<uint32_t>(i * kL), rB = wbase + static_cast<uint32_t>((i + 1) * kL);
    for (int j = 0; j < kL; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kL);
      push_tri(m, rA + static_cast<uint32_t>(j), rA + jn, rB + jn);
      push_tri(m, rA + static_cast<uint32_t>(j), rB + jn, rB + static_cast<uint32_t>(j));
    }
  }
  uint32_t outer_r = wbase + static_cast<uint32_t>((kWR - 1) * kL);
  for (int r = 0; r < kCR - 1; ++r) {
    const uint32_t inner_r = cbase + static_cast<uint32_t>(r * kL);
    for (int j = 0; j < kL; ++j) {
      const uint32_t jn = static_cast<uint32_t>((j + 1) % kL);
      push_tri(m, outer_r + static_cast<uint32_t>(j), outer_r + jn, inner_r + jn);
      push_tri(m, outer_r + static_cast<uint32_t>(j), inner_r + jn, inner_r + static_cast<uint32_t>(j));
    }
    outer_r = inner_r;
  }
  for (int j = 0; j < kL; ++j) {
    const uint32_t jn = static_cast<uint32_t>((j + 1) % kL);
    push_tri(m, top_c, outer_r + static_cast<uint32_t>(j), outer_r + jn);
  }

  // Trapped otoscopic air micro-bubbles beneath/at the meniscus surface
  const uint32_t nb = (fill > 0.12f && fill < 0.90f) ? 4u : 0u;
  rep.air_microbubble_count = nb;
  for (uint32_t bi = 0u; bi < nb; ++bi) {
    const float th = -0.65f + 0.44f * static_cast<float>(bi);
    const V3 sb = add3(add3(scale3(e1, 0.56f * r_cut * std::cos(th)), scale3(e2, 0.56f * r_cut * std::sin(th))),
                       scale3(n_s, std::min(0.92f, q_cut + 0.02f)));
    const float rb = (0.00036f + 0.00008f * static_cast<float>(bi % 3u)) * sc;
    append_pole_welded_ellipsoid(m, map_e(sb), {rb, rb * 0.72f, rb}, 6, 10, static_cast<uint8_t>(BoneMaterialKind::AirCellCavity), 240u);
  }
  recompute_mesh_normals_parallel(m);
  const MeshVolumeStats vs = compute_mesh_signed_volume(m);
  rep.effusion_volume_ml = static_cast<float>(std::max(0.0, vs.signed_volume_m3) * kM3ToMl);
  rep.air_volume_ml = std::max(0.0f, cav_ml - rep.effusion_volume_ml);
  rep.fluid_centroid_m = to_arr3(vs.centroid_m);
  return m;
}

ProceduralBoneMesh build_inner_ear_perilymph_mesh(const EarAnchorFrame& a, float& out_volume_ml) {
  ProceduralBoneMesh m{};
  m.fma_id = "FMA:61337";
  m.name = std::string("BioFluid_InnerEarPerilymph") + ((a.side == EarSide::Left) ? "_L" : "_R");
  m.material = BoneMaterialKind::VentricularCsf;
  m.hounsfield_units = 8.0f;
  const float sc = a.oss_scale / 0.001f;
  const uint8_t mat_u8 = static_cast<uint8_t>(BoneMaterialKind::VentricularCsf);
  const V3 d_med{-a.sx, 0.0f, 0.0f}, d_ant{0.0f, 0.0f, 1.0f}, d_sup{0.0f, 1.0f, 0.0f};

  append_pole_welded_ellipsoid(m, a.vestibule_center_m, {0.0026f * sc, 0.0022f * sc, 0.0025f * sc}, 10, 16, mat_u8, 224u);
  const V3 ax_mod = norm3(add3(scale3(d_med, 0.72f), add3(scale3(d_ant, 0.65f), scale3(d_sup, -0.24f))));
  const V3 u_c = norm3(cross3(d_sup, ax_mod)), v_c = norm3(cross3(ax_mod, u_c));

  constexpr int kSteps = 56;
  std::vector<V3> sv_p, st_p; std::vector<float> sv_r, st_r;
  sv_p.reserve(kSteps + 1); st_p.reserve(kSteps + 1); sv_r.reserve(kSteps + 1); st_r.reserve(kSteps + 1);
  for (int i = 0; i <= kSteps; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSteps), ang = t * 5.0f * kPi;
    const float r_sp = (0.0036f * (1.0f - 0.78f * t)) * sc, sep = (0.00046f * (1.0f - 0.55f * t)) * sc;
    const V3 bp = add3(a.cochlea_base_m, add3(scale3(ax_mod, 0.0046f * t * sc),
                       add3(scale3(u_c, std::cos(ang) * r_sp), scale3(v_c, std::sin(ang) * r_sp))));
    sv_p.push_back(add3(bp, scale3(ax_mod, sep))); st_p.push_back(add3(bp, scale3(ax_mod, -sep)));
    sv_r.push_back(0.00080f * (1.0f - 0.52f * t) * sc); st_r.push_back(0.00084f * (1.0f - 0.52f * t) * sc);
  }
  append_dome_tube(m, sv_p, sv_r, sv_r, 10, mat_u8, 222u, 238u);
  append_dome_tube(m, st_p, st_r, st_r, 10, mat_u8, 214u, 234u);
  append_dome_tube(m, {a.vestibule_center_m, lerp3(a.vestibule_center_m, sv_p.front(), 0.5f), sv_p.front()},
                   {0.0012f * sc, 0.00095f * sc, 0.00082f * sc}, {0.0012f * sc, 0.00095f * sc, 0.00082f * sc}, 10, mat_u8, 222u, 224u);
  recompute_mesh_normals_parallel(m);
  out_volume_ml = static_cast<float>(std::max(0.0, compute_mesh_signed_volume(m).signed_volume_m3) * kM3ToMl);
  return m;
}

ProceduralBoneMesh build_inner_ear_endolymph_mesh(const EarAnchorFrame& a, float reid_tilt_deg, float& out_volume_ml) {
  ProceduralBoneMesh m{};
  m.fma_id = "FMA:60184";
  m.name = std::string("BioFluid_InnerEarEndolymph") + ((a.side == EarSide::Left) ? "_L" : "_R");
  m.material = BoneMaterialKind::LabyrinthMembrane;
  m.hounsfield_units = 12.0f;
  const float sc = a.oss_scale / 0.001f;
  const uint8_t mat_u8 = static_cast<uint8_t>(BoneMaterialKind::LabyrinthMembrane);
  const V3 d_med{-a.sx, 0.0f, 0.0f}, d_ant{0.0f, 0.0f, 1.0f}, d_sup{0.0f, 1.0f, 0.0f};

  // 1. Utricle, Saccule & connecting utriculosaccular duct
  const V3 utr = add3(a.vestibule_center_m, add3(scale3(d_sup, 0.0005f * sc), scale3(d_ant, -0.0006f * sc)));
  const V3 sac = add3(a.vestibule_center_m, add3(scale3(d_sup, -0.0007f * sc), scale3(d_ant, 0.0008f * sc)));
  append_pole_welded_ellipsoid(m, utr, {0.00145f * sc, 0.00110f * sc, 0.00135f * sc}, 8, 12, mat_u8, 226u);
  append_pole_welded_ellipsoid(m, sac, {0.00095f * sc, 0.00105f * sc, 0.00090f * sc}, 8, 12, mat_u8, 222u);
  append_dome_tube(m, {utr, sac}, {0.00045f * sc, 0.00042f * sc}, {0.00045f * sc, 0.00042f * sc}, 8, mat_u8, 220u, 220u);

  // 2. 2.5-turn Cochlear Duct (Scala Media)
  const V3 ax_mod = norm3(add3(scale3(d_med, 0.72f), add3(scale3(d_ant, 0.65f), scale3(d_sup, -0.24f))));
  const V3 u_c = norm3(cross3(d_sup, ax_mod)), v_c = norm3(cross3(ax_mod, u_c));
  constexpr int kSteps = 56;
  std::vector<V3> sm_p; std::vector<float> sm_r;
  sm_p.reserve(kSteps + 1); sm_r.reserve(kSteps + 1);
  for (int i = 0; i <= kSteps; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSteps), ang = t * 5.0f * kPi;
    const float r_sp = 0.00385f * (1.0f - 0.77f * t) * sc;
    sm_p.push_back(add3(a.cochlea_base_m, add3(scale3(ax_mod, 0.0046f * t * sc),
                        add3(scale3(u_c, std::cos(ang) * r_sp), scale3(v_c, std::sin(ang) * r_sp)))));
    sm_r.push_back(0.00040f * (1.0f - 0.45f * t) * sc);
  }
  append_dome_tube(m, sm_p, sm_r, sm_r, 8, mat_u8, 228u, 240u);

  // 3. Three Orthogonal Semicircular Canals with dilated Ampullae
  const auto normals = compute_canal_normals(a.side, reid_tilt_deg);
  const float maj_r[3] = {0.0030f * sc, 0.0035f * sc, 0.0033f * sc};
  const V3 hints[3] = {norm3({a.sx * 0.85f, 0.0f, -0.52f}), norm3({0.0f, 1.0f, 0.05f}), norm3({-a.sx * 0.25f, -0.15f, -0.95f})};
  for (int c = 0; c < 3; ++c) {
    const V3 nc = norm3(from_arr3(normals[static_cast<size_t>(c)]));
    V3 au = sub3(hints[c], scale3(nc, dot3(hints[c], nc)));
    if (len3(au) < 1e-4f) au = cross3(nc, (std::fabs(nc.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f});
    au = norm3(au);
    const V3 av = norm3(cross3(nc, au));
    const V3 lctr = add3(utr, scale3(au, maj_r[c] * 0.72f));
    constexpr int kArc = 22;
    std::vector<V3> ap; std::vector<float> ar;
    ap.reserve(kArc + 1); ar.reserve(kArc + 1);
    for (int i = 0; i <= kArc; ++i) {
      const float q = static_cast<float>(i) / static_cast<float>(kArc), th = -0.78f * kPi + q * 1.56f * kPi;
      ap.push_back(add3(lctr, add3(scale3(au, std::cos(th) * maj_r[c]), scale3(av, std::sin(th) * maj_r[c]))));
      ar.push_back((0.00044f + 0.00046f * std::exp(-std::pow((q - 0.14f) / 0.085f, 2.0f))) * sc);
    }
    append_dome_tube(m, ap, ar, ar, 8, mat_u8, 224u, 232u);
  }
  recompute_mesh_normals_parallel(m);
  out_volume_ml = static_cast<float>(std::max(0.0, compute_mesh_signed_volume(m).signed_volume_m3) * kM3ToMl);
  return m;
}

void audit_single_mesh_into_report(const ProceduralBoneMesh& mesh, CerumenEarAuditReport& rep) {
  const size_t nv = mesh.positions.size() / 3u, nt = mesh.indices.size() / 3u;
  rep.total_layers_emitted += 1u; rep.total_vertices += nv; rep.total_triangles += nt;
  const size_t nb = std::min<size_t>(16u, std::max<size_t>(1u, (nv + 255u) / 256u));
  const size_t bsz = (nv + nb - 1u) / nb;
  std::vector<size_t> bf(nb, 0u), bn(nb, 0u);
  const bool has_n = (mesh.normals.size() == nv * 3u);
  bs::parallel_for_range(0u, nb, [&](size_t b0, size_t b1) {
    for (size_t bi = b0; bi < b1; ++bi) {
      const size_t i0 = bi * bsz, i1 = std::min(nv, i0 + bsz);
      size_t lf = 0u, ln = 0u;
      for (size_t i = i0; i < i1; ++i) {
        if (!is_finite3({mesh.positions[i * 3u], mesh.positions[i * 3u + 1u], mesh.positions[i * 3u + 2u]})) ++lf;
        if (!has_n) { ++ln; }
        else {
          const V3 n{mesh.normals[i * 3u], mesh.normals[i * 3u + 1u], mesh.normals[i * 3u + 2u]};
          if (!is_finite3(n) || std::fabs(len3(n) - 1.0f) > 0.02f) ++ln;
        }
      }
      bf[bi] = lf; bn[bi] = ln;
    }
  }, 1u);
  for (size_t bi = 0u; bi < nb; ++bi) { rep.total_non_finite_verts += bf[bi]; rep.total_non_unit_normals += bn[bi]; }
  for (size_t t = 0u; t < nt; ++t) {
    const uint32_t a = mesh.indices[t * 3u], b = mesh.indices[t * 3u + 1u], c = mesh.indices[t * 3u + 2u];
    if (a >= nv || b >= nv || c >= nv || a == b || b == c || c == a) rep.total_invalid_indices += 1u;
  }
  if (!(compute_mesh_signed_volume(mesh).signed_volume_m3 > 0.0)) rep.non_positive_volume_meshes += 1u;
}

}  // namespace

float evaluate_abcc11_cerumen_wetness(const HumanGenotype& genotype) noexcept {
  // Yoshiura et al. (2006, Nature Genetics): ABCC11 rs17822931 (538G>A) autosomal-dominant
  // wet amber-honey lipid cerumen vs recessive dry flaky keratin cerumen cline, linked with
  // East Asian / Beringian EDAR V370A (rs3827760) haplotypes and global ancestry allele priors.
  const float edar = static_cast<float>(std::clamp<uint8_t>(genotype.snps.rs3827760_edar_g, 0u, 2u)) * 0.5f;
  float ancestry_prior = 0.93f;
  switch (genotype.ancestry) {
    case AncestryCluster::SubSaharanAfrican: ancestry_prior = 0.98f; break;
    case AncestryCluster::NorthernNortheasternEuropean:
    case AncestryCluster::CentralWesternEuropean:
    case AncestryCluster::SouthernMediterranean:
    case AncestryCluster::EasternEuropean:
    case AncestryCluster::NorthAfricanMiddleEastern: ancestry_prior = 0.95f; break;
    case AncestryCluster::IndigenousOceania: ancestry_prior = 0.90f; break;
    case AncestryCluster::SouthAsian: ancestry_prior = 0.72f; break;
    case AncestryCluster::SoutheastAsian: ancestry_prior = 0.46f; break;
    case AncestryCluster::IndigenousAmericas:
    case AncestryCluster::IndigenousCircumpolar: ancestry_prior = 0.34f; break;
    case AncestryCluster::EastAsian: ancestry_prior = 0.10f; break;
    case AncestryCluster::CustomAdmixed: ancestry_prior = 0.76f; break;
  }
  const float edar_wet = clamp01(0.95f - 0.87f * edar);
  float wet = clamp01(0.55f * edar_wet + 0.45f * ancestry_prior);
  if (genotype.ancestry == AncestryCluster::EastAsian) wet = std::min(wet, 0.12f);
  if (genotype.snps.rs3827760_edar_g == 0u && ancestry_prior >= 0.90f) wet = std::max(wet, 0.90f);
  return wet;
}

CerumenEarFluidSpec make_cerumen_ear_spec_from_genotype(const BodyGenome& genome, const HumanGenotype& genotype) noexcept {
  CerumenEarFluidSpec spec{};
  const float age_f = clamp_adult_age(static_cast<float>(genome.age_years));
  spec.cerumen_wet_01 = evaluate_abcc11_cerumen_wetness(genotype);
  spec.canal_temperature_c = clampf(static_cast<float>(genome.physiology.core_temperature_c), 33.0f, 40.5f);
  const float age_mat = smoothstep01((age_f - 55.0f) / 35.0f);
  spec.left.cerumen_load_01 = clamp01(0.12f + 0.12f * age_mat);
  spec.right.cerumen_load_01 = clamp01(0.12f + 0.12f * age_mat);
  spec.left.retention_age_days = 10.0f + 12.0f * age_mat;
  spec.right.retention_age_days = 10.0f + 12.0f * age_mat;
  return spec;
}

CerumenMaterialReport evaluate_cerumen_material(
    float cerumen_wet_01, float retention_age_days, float temperature_c, float age_years) noexcept {
  CerumenMaterialReport r{};
  const float wet = clamp01(cerumen_wet_01), age_d = clampf(retention_age_days, 0.0f, 365.0f);
  const float temp_c = clampf(temperature_c, 30.0f, 41.0f), adult_age = clamp_adult_age(age_years);
  const float age_stiff = 1.0f + 0.10f * smoothstep01((adult_age - 60.0f) / 35.0f);

  // Two-stage lipid oxidation: rapid squalene/fatty-acid peroxidation (tau1 ~ 14 d) shifting
  // golden -> honey-amber, plus slower lipofuscin/keratin condensation (tau2 ~ 52 d) -> dark brown.
  const float ox_fast = 1.0f - std::exp(-age_d / 14.0f);
  const float ox_slow = 1.0f - std::exp(-age_d / 52.0f);
  const float ox = clamp01(0.58f * ox_fast + 0.42f * ox_slow);

  const std::array<float, 3> wet_fresh{0.88f, 0.70f, 0.20f}, wet_amber{0.56f, 0.31f, 0.07f}, wet_dark{0.17f, 0.075f, 0.02f};
  const std::array<float, 3> wet_rgb = (ox < 0.50f) ? lerp_rgb(wet_fresh, wet_amber, ox * 2.0f)
                                                    : lerp_rgb(wet_amber, wet_dark, (ox - 0.50f) * 2.0f);
  const std::array<float, 3> dry_rgb = lerp_rgb({0.82f, 0.80f, 0.74f}, {0.66f, 0.62f, 0.53f}, ox);
  const std::array<float, 3> rgb = lerp_rgb(dry_rgb, wet_rgb, wet);

  // Biophysical temperature-dependent viscosity softening:
  // Wet cerumen (~50% squalene, cholesterol & long-chain wax esters) undergoes Arrhenius +
  // sigmoidal lipid melt softening across 34..40 C; dry lamellar keratin (~65% squames) softens weakly.
  const float inv_t_diff = (1.0f / (temp_c + 273.15f)) - (1.0f / 310.15f);
  const float arrh_wet = std::exp(3650.0f * inv_t_diff);
  const float lipid_melt = 1.0f + 0.24f * std::tanh((36.8f - temp_c) / 2.8f);
  const float temp_soft_wet = clampf(arrh_wet * lipid_melt, 0.42f, 2.35f);
  const float temp_soft_dry = clampf(std::exp(750.0f * inv_t_diff), 0.85f, 1.18f);

  const float wet_mu0 = clampf((115.0f + 465.0f * ox) * temp_soft_wet * age_stiff, 80.0f, 650.0f);
  const float dry_mu0 = clampf((950.0f + 450.0f * ox) * temp_soft_dry, 700.0f, 1600.0f);
  const float mu0 = lerpf(dry_mu0, wet_mu0, wet), mu_inf = mu0 * lerpf(0.32f, 0.085f, wet);
  const float lam = lerpf(0.45f, 1.85f * clampf(std::sqrt(temp_soft_wet), 0.75f, 1.35f), wet);
  const float pn = lerpf(0.68f, 0.38f, wet);

  r.cerumen_wet_01 = wet; r.oxidation_01 = ox; r.retention_age_days = age_d; r.temperature_c = temp_c;
  r.zero_shear_viscosity_pa_s = mu0; r.inf_shear_viscosity_pa_s = mu_inf;
  r.shear_viscosity_10s_pa_s = eval_carreau_local(mu0, mu_inf, lam, pn, 2.0f, 10.0f);
  const float warm_01 = smoothstep01((temp_c - 33.0f) / 7.0f);
  r.wall_adhesion_01 = lerpf(0.16f, clampf(0.89f - 0.07f * ox - 0.04f * warm_01, 0.72f, 0.92f), wet);
  r.cohesion_01 = lerpf(0.24f, clampf(0.87f - 0.05f * warm_01, 0.76f, 0.90f), wet);
  r.surface_roughness_01 = lerpf(0.73f + 0.06f * ox, clampf(0.15f + 0.14f * ox - 0.025f * warm_01, 0.11f, 0.32f), wet);
  r.glossiness_01 = 1.0f - r.surface_roughness_01;
  r.ior = lerpf(1.38f, 1.465f, wet);
  r.base_albedo_rgb = rgb;
  r.luminance_01 = 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
  r.hounsfield_units = lerpf(26.0f + 12.0f * ox, -38.0f + 18.0f * ox, wet);
  r.is_wet_phenotype = (wet >= 0.50f); r.is_flaky_lamellar = (wet < 0.50f);

  BioFluidMaterialProps bp{};
  bp.kind = BioFluidKind::Sebum; bp.density_kg_m3 = lerpf(1120.0f, 960.0f, wet);
  bp.zero_shear_viscosity_pa_s = mu0; bp.inf_shear_viscosity_pa_s = mu_inf;
  bp.carreau_relaxation_s = lam; bp.power_law_index_n = pn; bp.yasuda_exponent_a = 2.0f;
  bp.surface_tension_n_m = lerpf(0.028f, 0.034f, wet); bp.skin_contact_angle_deg = lerpf(86.0f, 34.0f, wet);
  bp.adhesion_01 = r.wall_adhesion_01; bp.cohesion_01 = r.cohesion_01;
  bp.spinnbarkeit_m = lerpf(0.0005f, 0.0065f * (0.85f + 0.30f * warm_01), wet);
  bp.elastic_modulus_pa = lerpf(420.0f, (180.0f + 220.0f * ox) * clampf(temp_soft_wet, 0.65f, 1.55f), wet);
  bp.evaporation_rate_01 = lerpf(0.04f, 0.10f, wet); bp.ior = r.ior; bp.base_tint_rgb = rgb;
  bp.absorption_sigma_a_rgb = {std::max(5.0f, (1.0f - rgb[0]) * 180.0f), std::max(8.0f, (1.0f - rgb[1]) * 260.0f), std::max(12.0f, (1.0f - rgb[2]) * 380.0f)};
  bp.scattering_sigma_s_rgb = {lerpf(90.0f, 35.0f, wet), lerpf(85.0f, 28.0f, wet), lerpf(80.0f, 22.0f, wet)};
  bp.scattering_anisotropy_g = lerpf(0.45f, 0.72f, wet); bp.pH = lerpf(6.1f, 5.6f, wet);
  bp.water_fraction_01 = lerpf(0.06f, 0.18f, wet); bp.solid_particulate_01 = lerpf(0.86f, 0.34f + 0.18f * ox, wet);
  r.biofluid_props = bp;
  return r;
}

CerumenMigrationState init_cerumen_migration_state(
    EarSide side, const CerumenEarFluidSpec& spec, const BodyGenome& genome) noexcept {
  CerumenMigrationState st{};
  const CerumenEarSideSpec& ss = (side == EarSide::Left) ? spec.left : spec.right;
  const float age_f = clamp_adult_age(static_cast<float>(genome.age_years));
  const float sc = clampf(0.97f + 0.06f * clamp01((static_cast<float>(genome.height_m) - 1.50f) / 0.45f), 0.94f, 1.06f);

  st.side = side; st.canal_length_mm = 25.0f * sc; st.cerumen_wet_01 = clamp01(spec.cerumen_wet_01);
  st.impaction_01 = clamp01(ss.impaction_01); st.secretion_rate_scale = clampf(ss.secretion_rate_scale, 0.0f, 3.0f);
  // Physiological outward epithelial migration velocity strictly in 0.05..0.10 mm/day (Alberti 1964).
  const float age_v = 0.080f - 0.024f * smoothstep01((age_f - 35.0f) / 55.0f);
  st.migration_velocity_mm_day = clampf(age_v * lerpf(1.06f, 0.96f, st.cerumen_wet_01), 0.050f, 0.100f);

  const float load = clamp01(ss.cerumen_load_01), imp = st.impaction_01;
  const float age_d = clampf(ss.retention_age_days, 0.0f, 365.0f);
  const float ds_mm = st.canal_length_mm / static_cast<float>(kCerumenCanalStations);
  const float rho = lerpf(1.12f, 0.96f, st.cerumen_wet_01);
  const float peak_occ = clamp01(0.42f * load + 0.58f * imp + 0.05f * smoothstep01((imp - 0.78f) / 0.22f));
  const float s_ctr = 0.68f - 0.26f * imp, sig = 0.13f + 0.06f * imp;

  for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
    const float s = (static_cast<float>(k) + 0.5f) / static_cast<float>(kCerumenCanalStations);
    st.station_s[k] = s;
    eval_canal_radii_mm(s, sc, st.canal_rx_mm[k], st.canal_ry_mm[k]);
    const float env = std::exp(-0.5f * std::pow((s - s_ctr) / sig, 2.0f));
    // Strict medial tympanic-membrane protection buffer (s <= 0.085 remains clear: zero TM penetration).
    const float gate = (s <= 0.085f) ? 0.0f
        : ((imp > 0.65f) ? smoothstep01((s - 0.085f) / 0.14f) : smoothstep01((s - 0.36f) / 0.20f));
    st.wax_mass_mg[k] = clamp01(peak_occ * env * gate) * kPi * st.canal_rx_mm[k] * st.canal_ry_mm[k] * ds_mm * rho;
    st.wax_age_days[k] = age_d * (0.75f + 0.50f * (1.0f - s));
  }
  refresh_migration_derived_fields(st);
  return st;
}

void step_cerumen_migration(CerumenMigrationState& state, float days, float age_years) noexcept {
  if (!std::isfinite(days) || days <= 0.0f) return;
  const float wet = clamp01(state.cerumen_wet_01);
  const float imp = clamp01(state.impaction_01);
  const float age_v = 0.080f - 0.024f * smoothstep01((clamp_adult_age(age_years) - 35.0f) / 55.0f);
  const float v0 = clampf(age_v * lerpf(1.06f, 0.96f, wet), 0.050f, 0.100f);
  state.migration_velocity_mm_day = v0;
  const float v_base = v0 * (1.0f - 0.88f * imp);
  const float ds_mm = std::max(0.2f, state.canal_length_mm / static_cast<float>(kCerumenCanalStations));
  const float rho = lerpf(1.12f, 0.96f, wet);
  const float v_max_est = std::max(0.01f, v_base * 1.18f);
  const float max_dt = std::min(1.0f, 0.36f * ds_mm / v_max_est);
  const int n_sub = std::max(1, static_cast<int>(std::ceil(days / max_dt)));
  const float dt = days / static_cast<float>(n_sub);

  for (int step = 0; step < n_sub; ++step) {
    std::array<float, kCerumenCanalStations> nm = state.wax_mass_mg, nma{};
    for (size_t k = 0u; k < kCerumenCanalStations; ++k) nma[k] = state.wax_mass_mg[k] * (state.wax_age_days[k] + dt);

    // Strictly lateral-only (medial->meatal, v >= 0) epithelial conveyor-belt advection:
    // zero retrograde medial transport toward the tympanic membrane, with local isthmus
    // bottleneck drag, lateral cartilaginous TMJ jaw-motion assist, and safe meatal shedding.
    for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
      if (state.wax_mass_mg[k] <= 1e-8f) continue;
      const float s = state.station_s[k];
      const float v_lum = kPi * state.canal_rx_mm[k] * state.canal_ry_mm[k] * ds_mm;
      const float occ_k = clamp01((state.wax_mass_mg[k] / rho) / std::max(1e-4f, v_lum));
      // Local occlusion drag at high wax burden + narrow osteocartilaginous isthmus (s ~ 0.60).
      const float isth_w = std::exp(-std::pow((s - 0.60f) / 0.14f, 2.0f));
      const float local_drag = 1.0f - (0.52f + 0.24f * isth_w) * smoothstep01((occ_k - 0.48f) / 0.44f);
      // TMJ jaw chewing peristalsis accelerates clearance in the outer cartilaginous canal (s > 0.64).
      const float jaw_assist = 1.0f + 0.14f * smoothstep01((s - 0.64f) / 0.22f) * (1.0f - imp) * lerpf(1.15f, 0.90f, wet);
      const float v_loc = std::max(0.0f, v_base * local_drag * jaw_assist);
      const float cfl = clampf((v_loc * dt) / ds_mm, 0.0f, 0.48f);
      const float fm = state.wax_mass_mg[k] * cfl, ak = state.wax_age_days[k] + dt;
      nm[k] -= fm; nma[k] -= fm * ak;
      if (k + 1u < kCerumenCanalStations) {
        nm[k + 1u] += fm; nma[k + 1u] += fm * ak;
      } else {
        // Safe external lateral meatal clearance (conchal desquamation / outer wiping, strictly at s ~ 1.0).
        const float meatal_clear = nm[k] * clampf(0.06f * (1.0f - imp) * lerpf(1.35f, 0.85f, wet) * dt, 0.0f, 0.20f);
        nm[k] -= meatal_clear;
        nma[k] -= meatal_clear * ak;
        state.total_shed_mg += fm + meatal_clear;
      }
    }
    if (state.secretion_rate_scale > 0.0f) {
      // Ceruminous/sebaceous glands exist strictly in the outer cartilaginous third (s in [0.64..0.94]).
      const float add_tot = 0.045f * state.secretion_rate_scale * dt;
      float wsum = 0.0f; std::array<float, kCerumenCanalStations> gw{};
      for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
        if (state.station_s[k] >= 0.64f && state.station_s[k] <= 0.94f) {
          gw[k] = std::sin(kPi * (state.station_s[k] - 0.64f) / 0.30f); wsum += gw[k];
        }
      }
      if (wsum > 1e-6f) {
        for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
          if (gw[k] > 0.0f) nm[k] += add_tot * (gw[k] / wsum);
        }
      }
    }
    for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
      state.wax_mass_mg[k] = std::max(0.0f, nm[k]);
      state.wax_age_days[k] = (state.wax_mass_mg[k] > 1e-7f) ? std::max(0.0f, nma[k] / state.wax_mass_mg[k]) : 0.0f;
    }
    state.elapsed_days += dt;
  }
  refresh_migration_derived_fields(state);
}

CanalAcousticsReport evaluate_canal_acoustics(const CerumenMigrationState& state, float middle_ear_effusion_fill_01) noexcept {
  CanalAcousticsReport rep{};
  const float ds_mm = std::max(0.2f, state.canal_length_mm / static_cast<float>(kCerumenCanalStations));
  float min_pat = 1.0f, sum_pat = 0.0f, plug_len = 0.0f;
  for (size_t k = 0u; k < kCerumenCanalStations; ++k) {
    const float r_eq = std::sqrt(std::max(1e-4f, state.canal_rx_mm[k] * state.canal_ry_mm[k]));
    const float rem = clamp01(1.0f - state.wax_thickness_mm[k] / r_eq), pat = rem * rem;
    min_pat = std::min(min_pat, pat); sum_pat += pat;
    if (pat < 0.25f) plug_len += ds_mm;
  }
  rep.min_lumen_patency_01 = min_pat;
  rep.mean_lumen_patency_01 = sum_pat / static_cast<float>(kCerumenCanalStations);
  rep.peak_occlusion_01 = 1.0f - min_pat;
  rep.plug_length_mm = plug_len;
  const float l_eff_m = std::max(0.008f, state.canal_length_mm * 0.001f * (1.0f - 0.35f * rep.peak_occlusion_01));
  rep.canal_resonance_hz = 352.0f / (4.0f * l_eff_m);

  const float occ = rep.peak_occlusion_01, eff_fill = clamp01(middle_ear_effusion_fill_01);
  const float s_clean = smoothstep01((occ - 0.08f) / 0.42f), s_plug = smoothstep01((occ - 0.65f) / 0.30f);
  const float len_f = 0.85f + 0.25f * clamp01(plug_len / 10.0f);
  // Wet lipid cerumen creates a slightly tighter acoustic seal than porous lamellar dry flakes at high occlusion.
  const float seal_f = lerpf(0.95f, 1.03f, clamp01(state.cerumen_wet_01) * s_plug);
  static constexpr std::array<float, kAudiometryBandCount> kPart = {2.2f, 3.2f, 4.8f, 7.6f, 9.8f, 11.2f};
  static constexpr std::array<float, kAudiometryBandCount> kPlug = {16.5f, 19.0f, 21.0f, 23.5f, 25.5f, 26.8f};
  static constexpr std::array<float, kAudiometryBandCount> kEff = {16.0f, 19.0f, 21.0f, 22.0f, 24.0f, 20.0f};
  float max_l = 0.0f;
  for (size_t b = 0u; b < kAudiometryBandCount; ++b) {
    const float cl = clampf((0.35f * occ + kPart[b] * std::pow(s_clean, 1.15f) + kPlug[b] * std::pow(s_plug, 1.25f)) *
                            (0.90f + 0.10f * len_f) * seal_f, 0.0f, 42.0f);
    const float el = kEff[b] * std::pow(eff_fill, 1.35f), tot = std::min(58.0f, cl + el);
    rep.cerumen_loss_db[b] = cl; rep.effusion_loss_db[b] = el; rep.total_conductive_loss_db[b] = tot;
    max_l = std::max(max_l, tot);
  }
  rep.pta4_cerumen_loss_db = 0.25f * (rep.cerumen_loss_db[1] + rep.cerumen_loss_db[2] + rep.cerumen_loss_db[3] + rep.cerumen_loss_db[4]);
  rep.pta4_total_loss_db = 0.25f * (rep.total_conductive_loss_db[1] + rep.total_conductive_loss_db[2] + rep.total_conductive_loss_db[3] + rep.total_conductive_loss_db[4]);
  rep.max_conductive_loss_db = max_l;
  return rep;
}

VestibularEndolymphState init_vestibular_endolymph_state(
    EarSide side, float t1_cupula_s, float t2_viscous_s, float reid_tilt_deg) noexcept {
  VestibularEndolymphState st{};
  st.side = side; st.t1_cupula_s = clampf(t1_cupula_s, 3.0f, 12.0f);
  st.t2_viscous_s = clampf(t2_viscous_s, 0.002f, 0.015f);
  st.cupula_gain_deg_per_deg_s = 0.12f; st.reid_tilt_deg = clampf(reid_tilt_deg, -35.0f, 35.0f);
  st.canal_normals = compute_canal_normals(side, st.reid_tilt_deg);
  st.afferent_firing_rate_hz = {90.0f, 90.0f, 90.0f};
  return st;
}

void step_vestibular_endolymph(
    VestibularEndolymphState& state, const std::array<float, 3>& omega_rad_s,
    const std::array<float, 3>& alpha_rad_s2, float dt_s) noexcept {
  if (!std::isfinite(dt_s) || dt_s <= 0.0f) return;
  const V3 w_curr = is_finite3(from_arr3(omega_rad_s)) ? from_arr3(omega_rad_s) : V3{};
  const V3 a_curr = is_finite3(from_arr3(alpha_rad_s2)) ? from_arr3(alpha_rad_s2) : V3{};
  const V3 dw = sub3(w_curr, from_arr3(state.prev_omega_rad_s));
  const bool w_changed = (len3(dw) > 1e-7f);

  const double t1 = static_cast<double>(clampf(state.t1_cupula_s, 3.0f, 12.0f));
  const double t2 = static_cast<double>(clampf(state.t2_viscous_s, 0.002f, 0.015f));
  const double k_mod = (t1 * t2) / std::max(1e-6, t1 - t2), dt = static_cast<double>(dt_s);
  const double e1 = std::exp(-dt / t1), e2 = std::exp(-dt / t2);

  for (size_t c = 0u; c < 3u; ++c) {
    const V3 nc = norm3(from_arr3(state.canal_normals[c]));
    const double ac = static_cast<double>(dot3(a_curr, nc));
    const double dw_step = w_changed ? (static_cast<double>(dot3(dw, nc)) - ac * dt) : 0.0;
    double z1 = (state.mode_z1[c] - k_mod * dw_step) * e1 - k_mod * ac * t1 * (1.0 - e1);
    double z2 = (state.mode_z2[c] - k_mod * dw_step) * e2 - k_mod * ac * t2 * (1.0 - e2);
    state.mode_z1[c] = z1; state.mode_z2[c] = z2;
    const double xi = z1 - z2, xi_dot = (-z1 / t1) + (z2 / t2);
    const float sensed_deg_s = static_cast<float>(-xi / t2) * kRad2Deg;
    state.endolymph_displacement_rad[c] = static_cast<float>(xi);
    state.endolymph_velocity_rad_s[c] = static_cast<float>(xi_dot);
    state.sensed_angular_velocity_deg_s[c] = sensed_deg_s;
    state.cupula_deflection_deg[c] = clampf(sensed_deg_s * state.cupula_gain_deg_per_deg_s, -45.0f, 45.0f);
    state.afferent_firing_rate_hz[c] = clampf(90.0f + 0.55f * sensed_deg_s, 0.0f, 350.0f);
  }
  state.prev_omega_rad_s = to_arr3(w_curr);
  state.elapsed_time_s += dt_s;
}

InnerEarFluidReport evaluate_inner_ear_biofluids(float temperature_c, float age_years) noexcept {
  InnerEarFluidReport r{};
  const float visc_t = std::exp(-0.021f * (clampf(temperature_c, 33.0f, 41.0f) - 37.0f));
  r.perilymph_volume_ml = 0.115f; r.endolymph_volume_ml = 0.028f; r.cochlear_turns = 2.5f;
  r.endocochlear_potential_mv = 80.0f - 6.0f * smoothstep01((clamp_adult_age(age_years) - 65.0f) / 30.0f);

  BioFluidMaterialProps peri{};
  peri.kind = BioFluidKind::CerebrospinalFluid; peri.density_kg_m3 = 1005.0f;
  peri.zero_shear_viscosity_pa_s = 0.00072f * visc_t; peri.inf_shear_viscosity_pa_s = 0.00072f * visc_t;
  peri.power_law_index_n = 1.0f; peri.surface_tension_n_m = 0.070f; peri.skin_contact_angle_deg = 65.0f;
  peri.adhesion_01 = 0.25f; peri.cohesion_01 = 0.50f; peri.ior = 1.334f;
  peri.absorption_sigma_a_rgb = {0.42f, 0.06f, 0.025f}; peri.scattering_sigma_s_rgb = {0.003f, 0.004f, 0.006f};
  peri.scattering_anisotropy_g = 0.92f; peri.base_tint_rgb = {0.93f, 0.97f, 1.00f};
  peri.pH = 7.35f; peri.water_fraction_01 = 0.99f; peri.solid_particulate_01 = 0.002f;
  r.perilymph_props = peri;

  BioFluidMaterialProps endo = peri;
  endo.density_kg_m3 = 1006.0f; endo.zero_shear_viscosity_pa_s = 0.00085f * visc_t;
  endo.inf_shear_viscosity_pa_s = 0.00085f * visc_t; endo.ior = 1.335f;
  endo.base_tint_rgb = {0.86f, 0.96f, 0.99f}; endo.pH = 7.42f;
  r.endolymph_props = endo;
  return r;
}

CerumenEarAuditReport attach_cerumen_and_inner_ear_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const CerumenEarFluidSpec& spec,
    const CerumenEarBuildOptions& opt, const CerumenMigrationState* left_state_override,
    const CerumenMigrationState* right_state_override) {
  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) { return is_ear_fluid_layer_name(p.name); });
  CerumenEarAuditReport rep{};
  rep.clamped_age_years = clamp_adult_age(static_cast<float>(genome.age_years));
  const V3 g_unit = norm3(from_arr3(spec.gravity_dir), {0.0f, -1.0f, 0.0f});
  const InnerEarFluidReport base_ie = evaluate_inner_ear_biofluids(spec.canal_temperature_c, rep.clamped_age_years);

  for (EarSide side : {EarSide::Left, EarSide::Right}) {
    EarSideAuditReport& sr = (side == EarSide::Left) ? rep.left : rep.right;
    sr.side = side;
    const CerumenEarSideSpec& ss = (side == EarSide::Left) ? spec.left : spec.right;
    const CerumenMigrationState* ov = (side == EarSide::Left) ? left_state_override : right_state_override;
    const EarAnchorFrame anchor = resolve_ear_anchor(skel, genome, side);

    sr.meatus_center_m = to_arr3(anchor.meatus_lateral_m);
    sr.cerumen_state = (ov != nullptr) ? *ov : init_cerumen_migration_state(side, spec, genome);
    const float eff_age = (sr.cerumen_state.total_wax_mass_mg > 1e-4f) ? sr.cerumen_state.weighted_mean_age_days : ss.retention_age_days;
    sr.cerumen_material = evaluate_cerumen_material(sr.cerumen_state.cerumen_wet_01, eff_age, spec.canal_temperature_c, rep.clamped_age_years);
    sr.acoustics = evaluate_canal_acoustics(sr.cerumen_state, ss.middle_ear_effusion_fill_01);
    sr.inner_ear = base_ie;

    if (opt.include_eac_lining) {
      ProceduralBoneMesh eac = build_eac_lining_mesh(anchor, opt.canal_axial_rings, opt.canal_radial_segs, sr.canal_length_mm, sr.isthmus_min_diameter_mm);
      audit_single_mesh_into_report(eac, rep); skel.parts.push_back(std::move(eac)); sr.has_eac_mesh = true;
    } else sr.canal_length_mm = sr.cerumen_state.canal_length_mm;

    if (opt.include_tympanic_membrane) {
      V3 umbo{}, cn{};
      ProceduralBoneMesh tm = build_tympanic_membrane_mesh(anchor, sr.tm_major_mm, sr.tm_minor_mm, sr.tm_tilt_deg, umbo, cn, sr.cone_of_light_alignment_01);
      sr.tm_umbo_m = to_arr3(umbo); sr.cone_of_light_normal = to_arr3(cn);
      audit_single_mesh_into_report(tm, rep); skel.parts.push_back(std::move(tm)); sr.has_tm_mesh = true;
    }
    if (opt.include_cerumen) {
      ProceduralBoneMesh wax = build_cerumen_mesh(anchor, sr.cerumen_state, sr.cerumen_material, g_unit);
      audit_single_mesh_into_report(wax, rep); skel.parts.push_back(std::move(wax)); sr.has_cerumen_mesh = true;
    }
    if (opt.include_middle_ear_effusion) {
      ProceduralBoneMesh eff = build_middle_ear_effusion_mesh(anchor, ss.middle_ear_effusion_fill_01, g_unit, ss.eustachian_pressure_dapa, sr.effusion);
      if (sr.effusion.present && !eff.positions.empty()) {
        audit_single_mesh_into_report(eff, rep); skel.parts.push_back(std::move(eff)); sr.has_effusion_mesh = true;
      }
    }
    if (opt.include_inner_ear_perilymph) {
      ProceduralBoneMesh peri = build_inner_ear_perilymph_mesh(anchor, sr.inner_ear.perilymph_volume_ml);
      audit_single_mesh_into_report(peri, rep); skel.parts.push_back(std::move(peri)); sr.has_perilymph_mesh = true;
    }
    if (opt.include_inner_ear_endolymph) {
      ProceduralBoneMesh endo = build_inner_ear_endolymph_mesh(anchor, spec.vestibular_reid_tilt_deg, sr.inner_ear.endolymph_volume_ml);
      audit_single_mesh_into_report(endo, rep); skel.parts.push_back(std::move(endo)); sr.has_endolymph_mesh = true;
    }
  }
  rep.valid = (rep.total_layers_emitted > 0u && rep.total_non_finite_verts == 0u &&
               rep.total_non_unit_normals == 0u && rep.total_invalid_indices == 0u && rep.non_positive_volume_meshes == 0u);
  return rep;
}

CerumenEarAuditReport audit_cerumen_and_inner_ear_meshes(const ProceduralSkeleton& skel) {
  CerumenEarAuditReport rep{};
  for (const auto& p : skel.parts) {
    if (!is_ear_fluid_layer_name(p.name)) continue;
    audit_single_mesh_into_report(p, rep);
    const bool is_l = (p.name.size() >= 2u && p.name.compare(p.name.size() - 2u, 2u, "_L") == 0);
    EarSideAuditReport& sr = is_l ? rep.left : rep.right;
    sr.side = is_l ? EarSide::Left : EarSide::Right;
    if (starts_with(p.name, "Ear_ExternalAuditoryCanal_")) sr.has_eac_mesh = true;
    else if (starts_with(p.name, "Ear_TympanicMembrane_")) sr.has_tm_mesh = true;
    else if (starts_with(p.name, "BioFluid_Cerumen_")) sr.has_cerumen_mesh = true;
    else if (starts_with(p.name, "BioFluid_MiddleEarEffusion_")) sr.has_effusion_mesh = true;
    else if (starts_with(p.name, "BioFluid_InnerEarPerilymph_")) sr.has_perilymph_mesh = true;
    else if (starts_with(p.name, "BioFluid_InnerEarEndolymph_")) sr.has_endolymph_mesh = true;
  }
  rep.valid = (rep.total_layers_emitted > 0u && rep.total_non_finite_verts == 0u &&
               rep.total_non_unit_normals == 0u && rep.total_invalid_indices == 0u && rep.non_positive_volume_meshes == 0u);
  return rep;
}

CerumenAndInnerEarFluidSystem::CerumenAndInnerEarFluidSystem() noexcept { configure(BodyGenome{}, CerumenEarFluidSpec{}); }
CerumenAndInnerEarFluidSystem::CerumenAndInnerEarFluidSystem(const BodyGenome& genome, const CerumenEarFluidSpec& spec) noexcept {
  configure(genome, spec);
}
void CerumenAndInnerEarFluidSystem::configure(const BodyGenome& genome, const CerumenEarFluidSpec& spec) noexcept {
  genome_ = genome;
  genome_.age_years = static_cast<double>(clamp_adult_age(static_cast<float>(genome.age_years)));
  spec_ = spec;
  spec_.cerumen_wet_01 = clamp01(spec.cerumen_wet_01);
  spec_.canal_temperature_c = clampf(spec.canal_temperature_c, 30.0f, 41.0f);
  spec_.gravity_dir = to_arr3(norm3(from_arr3(spec.gravity_dir), {0.0f, -1.0f, 0.0f}));
  left_cerumen_ = init_cerumen_migration_state(EarSide::Left, spec_, genome_);
  right_cerumen_ = init_cerumen_migration_state(EarSide::Right, spec_, genome_);
  left_vestibular_ = init_vestibular_endolymph_state(EarSide::Left, spec_.vestibular_t1_s, spec_.vestibular_t2_s, spec_.vestibular_reid_tilt_deg);
  right_vestibular_ = init_vestibular_endolymph_state(EarSide::Right, spec_.vestibular_t1_s, spec_.vestibular_t2_s, spec_.vestibular_reid_tilt_deg);
}
void CerumenAndInnerEarFluidSystem::set_gravity_dir(const std::array<float, 3>& gravity_dir) noexcept {
  spec_.gravity_dir = to_arr3(norm3(from_arr3(gravity_dir), {0.0f, -1.0f, 0.0f}));
}
void CerumenAndInnerEarFluidSystem::set_middle_ear_effusion(EarSide side, float fill_01) noexcept {
  ((side == EarSide::Left) ? spec_.left : spec_.right).middle_ear_effusion_fill_01 = clamp01(fill_01);
}
void CerumenAndInnerEarFluidSystem::step_cerumen_migration(float days) noexcept {
  const float af = clamp_adult_age(static_cast<float>(genome_.age_years));
  bs::anatomy::step_cerumen_migration(left_cerumen_, days, af);
  bs::anatomy::step_cerumen_migration(right_cerumen_, days, af);
}
void CerumenAndInnerEarFluidSystem::step_vestibular_endolymph(
    const std::array<float, 3>& omega_rad_s, const std::array<float, 3>& alpha_rad_s2, float dt_s) noexcept {
  bs::anatomy::step_vestibular_endolymph(left_vestibular_, omega_rad_s, alpha_rad_s2, dt_s);
  bs::anatomy::step_vestibular_endolymph(right_vestibular_, omega_rad_s, alpha_rad_s2, dt_s);
}
CerumenMaterialReport CerumenAndInnerEarFluidSystem::evaluate_cerumen_material(EarSide side) const noexcept {
  const CerumenMigrationState& st = migration_state(side);
  const CerumenEarSideSpec& ss = (side == EarSide::Left) ? spec_.left : spec_.right;
  const float age_d = (st.total_wax_mass_mg > 1e-4f) ? st.weighted_mean_age_days : ss.retention_age_days;
  return bs::anatomy::evaluate_cerumen_material(st.cerumen_wet_01, age_d, spec_.canal_temperature_c, static_cast<float>(genome_.age_years));
}
CanalAcousticsReport CerumenAndInnerEarFluidSystem::evaluate_canal_acoustics(EarSide side) const noexcept {
  const CerumenEarSideSpec& ss = (side == EarSide::Left) ? spec_.left : spec_.right;
  return bs::anatomy::evaluate_canal_acoustics(migration_state(side), ss.middle_ear_effusion_fill_01);
}
InnerEarFluidReport CerumenAndInnerEarFluidSystem::evaluate_inner_ear_biofluids() const noexcept {
  return bs::anatomy::evaluate_inner_ear_biofluids(spec_.canal_temperature_c, static_cast<float>(genome_.age_years));
}
CerumenEarAuditReport CerumenAndInnerEarFluidSystem::attach_to_skeleton(
    ProceduralSkeleton& skel, const CerumenEarBuildOptions& opt) const {
  return attach_cerumen_and_inner_ear_to_skeleton(skel, genome_, spec_, opt, &left_cerumen_, &right_cerumen_);
}

}  // namespace bs::anatomy
