// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/histology_micro_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace bs::anatomy {
namespace {

constexpr float kPi = 3.14159265358979323846f;

struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

inline V3 operator+(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline V3 neg3(const V3& a) noexcept { return {-a.x, -a.y, -a.z}; }
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a, const V3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : fb;
}
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline uint8_t ao_u8(float v) noexcept {
  return static_cast<uint8_t>(std::clamp(std::lround(v * 255.0f), 40L, 255L));
}

inline ProceduralBoneMesh make_part(const char* fma, const char* name, BoneMaterialKind mat, float hu) {
  ProceduralBoneMesh m{};
  m.fma_id = fma;
  m.name = name;
  m.material = mat;
  m.hounsfield_units = hu;
  return m;
}

inline uint32_t push_v(ProceduralBoneMesh& m, const V3& p, const V3& n, BoneMaterialKind mat, float ao) {
  const uint32_t idx = static_cast<uint32_t>(m.positions.size() / 3u);
  const V3 nn = norm3(n);
  m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
  m.normals.push_back(nn.x);  m.normals.push_back(nn.y);  m.normals.push_back(nn.z);
  m.vertex_material.push_back(static_cast<uint8_t>(mat));
  m.vertex_ao.push_back(ao_u8(ao));
  m.vertex_joint_id.push_back(2u);
  return idx;
}

inline void push_tri(ProceduralBoneMesh& m, uint32_t a, uint32_t b, uint32_t c) {
  m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
}

inline void push_flat_quad(
    ProceduralBoneMesh& m, const V3& p0, const V3& p1, const V3& p2, const V3& p3,
    BoneMaterialKind mat, float ao) {
  const V3 fn = norm3(cross3(p1 - p0, p2 - p0));
  const uint32_t i0 = push_v(m, p0, fn, mat, ao);
  const uint32_t i1 = push_v(m, p1, fn, mat, ao);
  const uint32_t i2 = push_v(m, p2, fn, mat, ao);
  const uint32_t i3 = push_v(m, p3, fn, mat, ao);
  push_tri(m, i0, i1, i2);
  push_tri(m, i0, i2, i3);
}

/// Emits a closed, outward-wound, watertight 2-manifold ellipsoid (single south & north poles, zero degenerates).
void emit_ellipsoid(
    ProceduralBoneMesh& m,
    const V3& c,
    const V3& r,
    int stacks,
    int slices,
    BoneMaterialKind mat,
    float ao = 0.90f) {
  const int st = std::max(4, stacks);
  const int sl = std::max(6, slices);
  const uint32_t sp = push_v(m, {c.x, c.y - r.y, c.z}, {0.0f, -1.0f, 0.0f}, mat, ao * 0.72f);
  const uint32_t ring_base = static_cast<uint32_t>(m.positions.size() / 3u);

  for (int i = 1; i < st; ++i) {
    const float phi = (static_cast<float>(i) / static_cast<float>(st) - 0.5f) * kPi;
    const float cp = std::cos(phi), sp_v = std::sin(phi);
    for (int j = 0; j < sl; ++j) {
      const float th = (static_cast<float>(j) / static_cast<float>(sl)) * 2.0f * kPi;
      const V3 dir{cp * std::cos(th), sp_v, cp * std::sin(th)};
      const V3 p{c.x + dir.x * r.x, c.y + dir.y * r.y, c.z + dir.z * r.z};
      const V3 n = norm3({dir.x / std::max(r.x, 1e-5f), dir.y / std::max(r.y, 1e-5f), dir.z / std::max(r.z, 1e-5f)});
      push_v(m, p, n, mat, ao * (0.85f + 0.15f * sp_v));
    }
  }
  const uint32_t np = push_v(m, {c.x, c.y + r.y, c.z}, {0.0f, 1.0f, 0.0f}, mat, ao);

  // South cap fan (outward -Y)
  for (int j = 0; j < sl; ++j) {
    const int jn = (j + 1) % sl;
    push_tri(m, sp, ring_base + static_cast<uint32_t>(j), ring_base + static_cast<uint32_t>(jn));
  }
  // Interior latitude strips (outward radial)
  for (int i = 0; i < st - 2; ++i) {
    const uint32_t r0 = ring_base + static_cast<uint32_t>(i * sl);
    const uint32_t r1 = r0 + static_cast<uint32_t>(sl);
    for (int j = 0; j < sl; ++j) {
      const int jn = (j + 1) % sl;
      const uint32_t a = r0 + static_cast<uint32_t>(j), b = r0 + static_cast<uint32_t>(jn);
      const uint32_t d = r1 + static_cast<uint32_t>(j), e = r1 + static_cast<uint32_t>(jn);
      push_tri(m, a, d, b);
      push_tri(m, b, d, e);
    }
  }
  // North cap fan (outward +Y)
  const uint32_t last_ring = ring_base + static_cast<uint32_t>((st - 2) * sl);
  for (int j = 0; j < sl; ++j) {
    const int jn = (j + 1) % sl;
    push_tri(m, np, last_ring + static_cast<uint32_t>(jn), last_ring + static_cast<uint32_t>(j));
  }
}

/// Emits a watertight, double-walled solid cutaway ellipsoid shell facing +Z with stitched cross-section rims.
void emit_cutaway_shell_ellipsoid(
    ProceduralBoneMesh& m,
    const V3& c,
    const V3& r_out,
    const V3& r_in,
    int stacks,
    int slices,
    BoneMaterialKind outer_mat,
    BoneMaterialKind inner_mat,
    BoneMaterialKind cut_mat,
    float ao,
    bool front_cutaway,
    float cut_lat_frac = 0.72f,
    float cut_lon_frac = 0.36f) {
  if (!front_cutaway) {
    emit_ellipsoid(m, c, r_out, stacks, slices, outer_mat, ao);
    return;
  }
  const int st = std::max(8, stacks);
  const int sl = std::max(12, slices);
  const int n_rings = st - 1;

  auto grid_pos = [&](const V3& rad, int ring_idx, int j) -> V3 {
    const float phi = (static_cast<float>(ring_idx + 1) / static_cast<float>(st) - 0.5f) * kPi;
    const float th = (static_cast<float>(j) / static_cast<float>(sl)) * 2.0f * kPi;
    const float cp = std::cos(phi);
    return {c.x + cp * std::cos(th) * rad.x, c.y + std::sin(phi) * rad.y, c.z + cp * std::sin(th) * rad.z};
  };
  auto grid_nrm = [&](const V3& rad, int ring_idx, int j) -> V3 {
    const float phi = (static_cast<float>(ring_idx + 1) / static_cast<float>(st) - 0.5f) * kPi;
    const float th = (static_cast<float>(j) / static_cast<float>(sl)) * 2.0f * kPi;
    const float cp = std::cos(phi);
    return norm3({cp * std::cos(th) / std::max(rad.x, 1e-5f),
                  std::sin(phi) / std::max(rad.y, 1e-5f),
                  cp * std::sin(th) / std::max(rad.z, 1e-5f)});
  };

  // Outer shell vertices
  const uint32_t out_sp = push_v(m, {c.x, c.y - r_out.y, c.z}, {0.0f, -1.0f, 0.0f}, outer_mat, ao * 0.75f);
  const uint32_t out_base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int r = 0; r < n_rings; ++r) {
    const float sp_v = std::sin((static_cast<float>(r + 1) / static_cast<float>(st) - 0.5f) * kPi);
    for (int j = 0; j < sl; ++j) {
      push_v(m, grid_pos(r_out, r, j), grid_nrm(r_out, r, j), outer_mat, ao * (0.85f + 0.15f * sp_v));
    }
  }
  const uint32_t out_np = push_v(m, {c.x, c.y + r_out.y, c.z}, {0.0f, 1.0f, 0.0f}, outer_mat, ao);

  // Inner shell vertices (inward-facing lumen normals)
  const uint32_t in_sp = push_v(m, {c.x, c.y - r_in.y, c.z}, {0.0f, 1.0f, 0.0f}, inner_mat, ao * 0.70f);
  const uint32_t in_base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int r = 0; r < n_rings; ++r) {
    for (int j = 0; j < sl; ++j) {
      push_v(m, grid_pos(r_in, r, j), neg3(grid_nrm(r_in, r, j)), inner_mat, ao * 0.78f);
    }
  }
  const uint32_t in_np = push_v(m, {c.x, c.y + r_in.y, c.z}, {0.0f, -1.0f, 0.0f}, inner_mat, ao * 0.74f);

  // Cutaway rectangular window in interior latitude bands [b_lo..b_hi] x longitude slices centered on +Z (th = pi/2)
  const int n_int_bands = st - 2;
  const int b_half = std::max(1, static_cast<int>(std::lround(0.5f * clampf(cut_lat_frac, 0.25f, 0.90f) *
                                                              static_cast<float>(n_int_bands))));
  const int b_mid = n_int_bands / 2;
  const int b_lo = std::clamp(b_mid - b_half, 0, n_int_bands - 1);
  const int b_hi = std::clamp(b_mid + b_half - 1, b_lo, n_int_bands - 1);
  const int j_span = std::clamp(static_cast<int>(std::lround(clampf(cut_lon_frac, 0.15f, 0.50f) *
                                                             static_cast<float>(sl))), 2, sl - 3);
  const int j_center = sl / 4;  // th = pi/2 (+Z anterior face)
  const int j_lo = (j_center - j_span / 2 + sl) % sl;

  auto in_j_cut = [&](int j) noexcept -> bool {
    const int d = (j - j_lo + sl) % sl;
    return d < j_span;
  };

  // Pole fans for both outer and inner shells
  const uint32_t out_last = out_base + static_cast<uint32_t>((n_rings - 1) * sl);
  const uint32_t in_last = in_base + static_cast<uint32_t>((n_rings - 1) * sl);
  for (int j = 0; j < sl; ++j) {
    const int jn = (j + 1) % sl;
    push_tri(m, out_sp, out_base + static_cast<uint32_t>(j), out_base + static_cast<uint32_t>(jn));
    push_tri(m, out_np, out_last + static_cast<uint32_t>(jn), out_last + static_cast<uint32_t>(j));
    push_tri(m, in_sp, in_base + static_cast<uint32_t>(jn), in_base + static_cast<uint32_t>(j));
    push_tri(m, in_np, in_last + static_cast<uint32_t>(j), in_last + static_cast<uint32_t>(jn));
  }

  // Interior quad bands (skip cutaway window on both shells)
  for (int b = 0; b < n_int_bands; ++b) {
    const uint32_t or0 = out_base + static_cast<uint32_t>(b * sl);
    const uint32_t or1 = or0 + static_cast<uint32_t>(sl);
    const uint32_t ir0 = in_base + static_cast<uint32_t>(b * sl);
    const uint32_t ir1 = ir0 + static_cast<uint32_t>(sl);
    const bool b_cut = (b >= b_lo && b <= b_hi);
    for (int j = 0; j < sl; ++j) {
      if (b_cut && in_j_cut(j)) continue;
      const int jn = (j + 1) % sl;
      push_tri(m, or0 + static_cast<uint32_t>(j), or1 + static_cast<uint32_t>(j), or0 + static_cast<uint32_t>(jn));
      push_tri(m, or0 + static_cast<uint32_t>(jn), or1 + static_cast<uint32_t>(j), or1 + static_cast<uint32_t>(jn));
      push_tri(m, ir0 + static_cast<uint32_t>(j), ir0 + static_cast<uint32_t>(jn), ir1 + static_cast<uint32_t>(j));
      push_tri(m, ir0 + static_cast<uint32_t>(jn), ir1 + static_cast<uint32_t>(jn), ir1 + static_cast<uint32_t>(j));
    }
  }

  // Stitch watertight solid cutaway cross-section walls around all 4 perimeter edges of the window
  const int r_bot = b_lo;
  const int r_top = b_hi + 1;
  const int j_end = (j_lo + j_span) % sl;
  for (int k = 0; k < j_span; ++k) {
    const int j = (j_lo + k) % sl;
    const int jn = (j + 1) % sl;
    // Top cutaway rim wall
    push_flat_quad(m, grid_pos(r_out, r_top, j), grid_pos(r_out, r_top, jn),
                   grid_pos(r_in, r_top, jn), grid_pos(r_in, r_top, j), cut_mat, ao * 0.88f);
    // Bottom cutaway rim wall
    push_flat_quad(m, grid_pos(r_out, r_bot, jn), grid_pos(r_out, r_bot, j),
                   grid_pos(r_in, r_bot, j), grid_pos(r_in, r_bot, jn), cut_mat, ao * 0.84f);
  }
  for (int b = b_lo; b <= b_hi; ++b) {
    // Left (+X) cutaway rim wall at j_lo
    push_flat_quad(m, grid_pos(r_out, b, j_lo), grid_pos(r_out, b + 1, j_lo),
                   grid_pos(r_in, b + 1, j_lo), grid_pos(r_in, b, j_lo), cut_mat, ao * 0.86f);
    // Right (-X) cutaway rim wall at j_end
    push_flat_quad(m, grid_pos(r_out, b + 1, j_end), grid_pos(r_out, b, j_end),
                   grid_pos(r_in, b, j_end), grid_pos(r_in, b + 1, j_end), cut_mat, ao * 0.86f);
  }
}

/// Emits an outward-wound, watertight variable-radius tube (supports capped open paths and twist-free closed loops).
void emit_tube_var(
    ProceduralBoneMesh& m,
    const std::vector<V3>& pts_in,
    const std::vector<float>& rads_in,
    int segs,
    BoneMaterialKind mat,
    float ao = 0.88f,
    bool cap_ends = true,
    bool closed_loop = false) {
  if (pts_in.size() < 2u || pts_in.size() != rads_in.size()) return;
  std::vector<V3> pts;
  std::vector<float> rads;
  pts.reserve(pts_in.size());
  rads.reserve(rads_in.size());
  for (size_t i = 0u; i < pts_in.size(); ++i) {
    if (pts.empty() || len3(pts_in[i] - pts.back()) > 1e-6f) {
      pts.push_back(pts_in[i]);
      rads.push_back(rads_in[i]);
    }
  }
  if (closed_loop && pts.size() >= 3u && len3(pts.back() - pts.front()) < 1e-6f) {
    pts.pop_back();
    rads.pop_back();
  }
  const size_t n = pts.size();
  if ((closed_loop && n < 3u) || n < 2u) return;

  const int sg = std::max(5, segs);
  std::vector<V3> tangs(n), u_vec(n), v_vec(n);
  for (size_t i = 0u; i < n; ++i) {
    if (closed_loop) {
      tangs[i] = norm3(pts[(i + 1u) % n] - pts[(i + n - 1u) % n]);
    } else if (i == 0u) {
      tangs[i] = norm3(pts[1] - pts[0]);
    } else if (i + 1u == n) {
      tangs[i] = norm3(pts[n - 1u] - pts[n - 2u]);
    } else {
      tangs[i] = norm3(pts[i + 1u] - pts[i - 1u]);
    }
  }

  // Exact Rodrigues Rotation-Minimizing Frame (parallel transport, immune to 180-deg flips)
  V3 init_ref = (std::fabs(tangs[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  u_vec[0] = norm3(init_ref - tangs[0] * dot3(init_ref, tangs[0]));
  v_vec[0] = norm3(cross3(tangs[0], u_vec[0]));
  auto transport_u = [](const V3& u_prev, const V3& t_prev, const V3& t_cur) noexcept -> V3 {
    const V3 axis = cross3(t_prev, t_cur);
    const float sin_a = len3(axis);
    const float cos_a = std::clamp(dot3(t_prev, t_cur), -1.0f, 1.0f);
    V3 u = u_prev;
    if (sin_a > 1e-6f) {
      const V3 k = axis * (1.0f / sin_a);
      u = u_prev * cos_a + cross3(k, u_prev) * sin_a + k * (dot3(k, u_prev) * (1.0f - cos_a));
    }
    return norm3(u - t_cur * dot3(u, t_cur), u_prev);
  };
  for (size_t i = 1u; i < n; ++i) {
    u_vec[i] = transport_u(u_vec[i - 1u], tangs[i - 1u], tangs[i]);
    v_vec[i] = norm3(cross3(tangs[i], u_vec[i]));
  }
  if (closed_loop) {
    const V3 u_back = transport_u(u_vec[n - 1u], tangs[n - 1u], tangs[0]);
    const float twist = std::atan2(dot3(u_back, v_vec[0]), dot3(u_back, u_vec[0]));
    for (size_t i = 1u; i < n; ++i) {
      const float ang = -twist * (static_cast<float>(i) / static_cast<float>(n));
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 u_rot = u_vec[i] * ca + v_vec[i] * sa;
      const V3 v_rot = v_vec[i] * ca - u_vec[i] * sa;
      u_vec[i] = u_rot;
      v_vec[i] = v_rot;
    }
  }

  std::vector<float> r_safe(n, 0.0004f);
  for (size_t i = 0u; i < n; ++i) {
    float r = std::max(0.0004f, rads[i]);
    // Exact chord-angle inner-bend guard guaranteeing zero triangle foldover along both adjacent segments
    auto clamp_for_chord = [&](const V3& seg) noexcept {
      const float L = len3(seg);
      if (L < 1e-6f) return;
      const V3 sdir = seg * (1.0f / L);
      const float sin_ang = len3(cross3(tangs[i], sdir));
      if (sin_ang > 1e-4f) {
        r = std::min(r, std::max(0.0004f, 0.25f * L / sin_ang));
      }
      r = std::min(r, std::max(0.0004f, 0.50f * L));
    };
    if (closed_loop || i > 0u) clamp_for_chord(pts[i] - pts[(i + n - 1u) % n]);
    if (closed_loop || i + 1u < n) clamp_for_chord(pts[(i + 1u) % n] - pts[i]);
    r_safe[i] = r;
  }
  // Smooth sharp single-step radius drops so frustum slope stays well below 45 deg (inv == 0)
  for (int pass = 0; pass < 3; ++pass) {
    const size_t n_seg = closed_loop ? n : (n - 1u);
    for (size_t i = 0u; i < n_seg; ++i) {
      const size_t j = (i + 1u) % n;
      const float max_dr = 0.35f * len3(pts[j] - pts[i]);
      if (r_safe[i] > r_safe[j] + max_dr) r_safe[i] = r_safe[j] + max_dr;
      if (r_safe[j] > r_safe[i] + max_dr) r_safe[j] = r_safe[i] + max_dr;
    }
  }

  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (size_t i = 0u; i < n; ++i) {
    const float r = std::max(0.0004f, r_safe[i]);
    for (int s = 0; s < sg; ++s) {
      const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sg);
      const V3 d = u_vec[i] * std::cos(a) + v_vec[i] * std::sin(a);
      push_v(m, pts[i] + d * r, d, mat, ao);
    }
  }

  const size_t n_strips = closed_loop ? n : (n - 1u);
  for (size_t i = 0u; i < n_strips; ++i) {
    const size_t inxt = (i + 1u) % n;
    const uint32_t r0 = base + static_cast<uint32_t>(i * static_cast<size_t>(sg));
    const uint32_t r1 = base + static_cast<uint32_t>(inxt * static_cast<size_t>(sg));
    for (int s = 0; s < sg; ++s) {
      const int sn = (s + 1) % sg;
      const uint32_t a0 = r0 + static_cast<uint32_t>(s);
      const uint32_t a1 = r0 + static_cast<uint32_t>(sn);
      const uint32_t b0 = r1 + static_cast<uint32_t>(s);
      const uint32_t b1 = r1 + static_cast<uint32_t>(sn);
      // Outward winding: cross(a1 - a0, b0 - a0) = cross(+v, +t) = +u (matches outward normal d)
      push_tri(m, a0, a1, b0);
      push_tri(m, a1, b1, b0);
    }
  }
  if (cap_ends && !closed_loop) {
    const V3 t0 = neg3(tangs[0]);
    const uint32_t c0 = push_v(m, pts[0], t0, mat, ao * 0.90f);
    for (int s = 0; s < sg; ++s) {
      const int sn = (s + 1) % sg;
      push_tri(m, c0, base + static_cast<uint32_t>(sn), base + static_cast<uint32_t>(s));
    }
    const V3 t1 = tangs[n - 1u];
    const uint32_t last = base + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sg));
    const uint32_t c1 = push_v(m, pts[n - 1u], t1, mat, ao * 0.90f);
    for (int s = 0; s < sg; ++s) {
      const int sn = (s + 1) % sg;
      push_tri(m, c1, last + static_cast<uint32_t>(s), last + static_cast<uint32_t>(sn));
    }
  }
}

void emit_tube_const(
    ProceduralBoneMesh& m,
    const std::vector<V3>& pts,
    float r,
    int segs,
    BoneMaterialKind mat,
    float ao = 0.88f,
    bool cap_ends = true,
    bool closed_loop = false) {
  std::vector<float> rads(pts.size(), r);
  emit_tube_var(m, pts, rads, segs, mat, ao, cap_ends, closed_loop);
}

void emit_oriented_box(
    ProceduralBoneMesh& m,
    const V3& c,
    const V3& half,
    const V3& ax,
    const V3& ay,
    const V3& az,
    BoneMaterialKind mat,
    float ao = 0.86f) {
  const V3 dx = ax * half.x, dy = ay * half.y, dz = az * half.z;
  // Precompute 8 bitwise-exact corners so adjacent faces match without float-order drift
  const std::array<V3, 8> v{{
      c - dx - dy - dz, c + dx - dy - dz, c + dx + dy - dz, c - dx + dy - dz,
      c - dx - dy + dz, c + dx - dy + dz, c + dx + dy + dz, c - dx + dy + dz,
  }};
  static constexpr std::array<std::array<int, 4>, 6> kFaces{{
      {{5, 1, 2, 6}},  // +X
      {{0, 4, 7, 3}},  // -X
      {{3, 7, 6, 2}},  // +Y
      {{0, 1, 5, 4}},  // -Y
      {{4, 5, 6, 7}},  // +Z
      {{1, 0, 3, 2}},  // -Z
  }};
  for (const auto& f : kFaces) {
    push_flat_quad(m, v[f[0]], v[f[1]], v[f[2]], v[f[3]], mat, ao);
  }
}

void emit_box(
    ProceduralBoneMesh& m,
    const V3& c,
    const V3& half,
    BoneMaterialKind mat,
    float ao = 0.86f) {
  emit_oriented_box(m, c, half, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, mat, ao);
}

/// Emits a watertight outward-wound X-aligned corrugated disc (e.g. alpha-actinin Z-disc lattice).
void emit_corrugated_disc(
    ProceduralBoneMesh& m,
    const V3& c,
    float radius,
    float half_thick,
    int segs,
    int teeth,
    float teeth_amp,
    BoneMaterialKind mat,
    float ao) {
  const int sg = std::max(12, segs);
  std::vector<V3> pL(static_cast<size_t>(sg)), pR(static_cast<size_t>(sg));
  for (int s = 0; s < sg; ++s) {
    const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sg);
    const float dx = teeth_amp * std::sin(static_cast<float>(teeth) * a);
    const float y = c.y + radius * std::cos(a);
    const float z = c.z + radius * std::sin(a);
    pL[static_cast<size_t>(s)] = {c.x - half_thick + dx, y, z};
    pR[static_cast<size_t>(s)] = {c.x + half_thick + dx, y, z};
  }
  const V3 cL{c.x - half_thick, c.y, c.z};
  const V3 cR{c.x + half_thick, c.y, c.z};
  for (int s = 0; s < sg; ++s) {
    const int sn = (s + 1) % sg;
    const V3& l0 = pL[static_cast<size_t>(s)], &l1 = pL[static_cast<size_t>(sn)];
    const V3& r0 = pR[static_cast<size_t>(s)], &r1 = pR[static_cast<size_t>(sn)];
    // Outer cylindrical corrugated rim (outward radial)
    push_flat_quad(m, l0, l1, r1, r0, mat, ao);
    // Left cap (-X outward)
    const V3 nl = norm3(cross3(l1 - cL, l0 - cL), {-1.0f, 0.0f, 0.0f});
    const uint32_t cl0 = push_v(m, cL, nl, mat, ao * 0.92f);
    const uint32_t cl1 = push_v(m, l1, nl, mat, ao * 0.94f);
    const uint32_t cl2 = push_v(m, l0, nl, mat, ao * 0.94f);
    push_tri(m, cl0, cl1, cl2);
    // Right cap (+X outward)
    const V3 nr = norm3(cross3(r0 - cR, r1 - cR), {1.0f, 0.0f, 0.0f});
    const uint32_t cr0 = push_v(m, cR, nr, mat, ao * 0.96f);
    const uint32_t cr1 = push_v(m, r0, nr, mat, ao * 0.94f);
    const uint32_t cr2 = push_v(m, r1, nr, mat, ao * 0.94f);
    push_tri(m, cr0, cr1, cr2);
  }
}

/// Emits a watertight outward-wound Kiernan hexagonal hepatic lobule prism with optional 120-deg anterior cutaway.
void emit_hex_prism(
    ProceduralBoneMesh& m,
    const V3& c,
    float r_outer,
    float height,
    BoneMaterialKind mat,
    float ao,
    bool wedge_cutaway) {
  const float y0 = c.y - 0.5f * height;
  const float y1 = c.y + 0.5f * height;
  std::array<V3, 6> ring0{}, ring1{};
  for (int i = 0; i < 6; ++i) {
    const float a = static_cast<float>(i) * (kPi / 3.0f) + (kPi / 6.0f);
    ring0[static_cast<size_t>(i)] = {c.x + r_outer * std::cos(a), y0, c.z + r_outer * std::sin(a)};
    ring1[static_cast<size_t>(i)] = {c.x + r_outer * std::cos(a), y1, c.z + r_outer * std::sin(a)};
  }
  const V3 c0{c.x, y0, c.z}, c1{c.x, y1, c.z};
  for (int i = 0; i < 6; ++i) {
    // Open front two sextants (facing +Z camera) when anterior wedge cutaway is active
    if (wedge_cutaway && (i == 0 || i == 1)) continue;
    const int j = (i + 1) % 6;
    const V3& p0 = ring0[static_cast<size_t>(i)];
    const V3& p1 = ring0[static_cast<size_t>(j)];
    const V3& q0 = ring1[static_cast<size_t>(i)];
    const V3& q1 = ring1[static_cast<size_t>(j)];
    // Side wall outward winding: cross(q0 - p0, p1 - p0) points radially outward
    push_flat_quad(m, p0, q0, q1, p1, mat, ao);
    // Top triangular wedge (outward +Y, rim edge q1 -> q0 matches side wall q0 -> q1)
    const uint32_t t0 = push_v(m, c1, {0, 1, 0}, mat, ao * 1.04f);
    const uint32_t t1 = push_v(m, q1, {0, 1, 0}, mat, ao * 1.02f);
    const uint32_t t2 = push_v(m, q0, {0, 1, 0}, mat, ao * 1.02f);
    push_tri(m, t0, t1, t2);
    // Bottom triangular wedge (outward -Y, rim edge p0 -> p1 matches side wall p1 -> p0)
    const uint32_t b0 = push_v(m, c0, {0, -1, 0}, mat, ao * 0.85f);
    const uint32_t b1 = push_v(m, p0, {0, -1, 0}, mat, ao * 0.85f);
    const uint32_t b2 = push_v(m, p1, {0, -1, 0}, mat, ao * 0.85f);
    push_tri(m, b0, b1, b2);
  }
  if (wedge_cutaway) {
    // Emit outward-wound septal cutaway walls bounding the opened anterior 120-deg wedge
    push_flat_quad(m, c0, ring0[0], ring1[0], c1, BoneMaterialKind::LiverCutParenchyma, 0.86f);
    push_flat_quad(m, c0, c1, ring1[2], ring0[2], BoneMaterialKind::LiverCutParenchyma, 0.86f);
  }
}

// =================================================================================================
// 1. KIDNEY NEPHRON FUNCTIONAL UNIT (Bowman's Capsule, Glomerulus, PCT, Henle, DCT, Collecting Duct)
// =================================================================================================
void build_renal_nephron_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float fib_01) {
  const V3 bow_c{-0.068f, 0.072f, 0.0f};
  const float bow_r = 0.036f * (1.0f - 0.14f * fib_01);

  // Part 1: Watertight Double-Walled Cutaway Bowman's Capsule + Urinary Pole Collar
  auto bowman = make_part("FMA15628", "Histology_BowmansCapsule", BoneMaterialKind::RenalCapsule, 48.0f);
  emit_cutaway_shell_ellipsoid(
      bowman, bow_c,
      {bow_r, bow_r * 0.96f, bow_r * 0.94f},
      {bow_r * 0.85f, bow_r * 0.81f, bow_r * 0.79f},
      18, 28,
      BoneMaterialKind::RenalCapsule, BoneMaterialKind::RenalCortex, BoneMaterialKind::RenalCortex,
      0.92f, opt.anterior_cutaway, 0.70f, 0.36f);
  // Smooth urinary-pole funnel transitioning into proximal tubule
  emit_tube_var(bowman,
                {{bow_c.x + bow_r * 0.72f, bow_c.y, 0.0f}, {bow_c.x + bow_r * 1.12f, bow_c.y, 0.0f}},
                {0.0115f, 0.0086f}, 12, BoneMaterialKind::RenalCapsule, 0.90f, true);
  sk.parts.push_back(std::move(bowman));

  // Part 2: Closed-Loop Fenestrated Glomerular Capillary Tuft + Afferent/Efferent Arterioles + JGA Cuff
  auto glom = make_part("FMA15624", "Histology_GlomerularTuftVessels", BoneMaterialKind::SystemicArtery, 42.0f);
  const float r_aff = 0.0068f * (1.0f - 0.25f * fib_01);
  const float r_eff = 0.0046f * (1.0f - 0.15f * fib_01);
  emit_tube_var(glom,
                {{-0.132f, 0.104f, -0.004f}, {-0.108f, 0.095f, -0.002f}, {-0.094f, 0.088f, 0.0f}, {-0.082f, 0.082f, 0.0f}},
                {r_aff, r_aff * 1.04f, r_aff * 1.24f, r_aff * 0.92f}, 12, BoneMaterialKind::SystemicArtery, 0.94f, true);
  // Juxtaglomerular renin-secreting granular cells cuffing afferent arteriole
  for (int jg = 0; jg < 6; ++jg) {
    const float a = static_cast<float>(jg) * (kPi / 3.0f);
    emit_ellipsoid(glom, {-0.096f, 0.089f + 0.0078f * std::cos(a), 0.0078f * std::sin(a)},
                   {0.0030f, 0.0028f, 0.0028f}, 6, 8, BoneMaterialKind::AdrenalGland, 0.94f);
  }
  // Efferent arteriole exiting vascular pole toward peritubular plexus
  emit_tube_const(glom, {{-0.086f, 0.062f, 0.002f}, {-0.104f, 0.048f, 0.008f}, {-0.082f, 0.022f, 0.014f},
                         {-0.046f, -0.018f, 0.012f}}, r_eff, 10, BoneMaterialKind::SystemicArtery, 0.90f, true);
  // 7 seamless watertight closed glomerular capillary lobule loops + podocyte cuffs
  for (int li = 0; li < 7; ++li) {
    std::vector<V3> loop;
    loop.reserve(32u);
    const float ph0 = static_cast<float>(li) * 0.92f;
    const float r_l = bow_r * (0.50f + 0.08f * std::sin(ph0 * 1.7f));
    for (int k = 0; k < 32; ++k) {
      const float a = (static_cast<float>(k) / 32.0f) * 2.0f * kPi;
      const float lx = bow_c.x + r_l * (0.82f * std::cos(a + ph0) + 0.14f * std::sin(2.0f * a));
      const float ly = bow_c.y + r_l * (0.78f * std::sin(a + ph0 * 0.6f));
      const float lz = bow_c.z + r_l * (0.44f * std::sin(2.0f * a + ph0));
      loop.push_back({lx, ly, lz});
    }
    const bool sclerotic = (fib_01 > 0.50f && (li % 2 == 0));
    const BoneMaterialKind cap_m = sclerotic ? BoneMaterialKind::DenseTendon : BoneMaterialKind::SystemicArtery;
    emit_tube_const(glom, loop, 0.0033f * (1.0f - 0.18f * fib_01), 8, cap_m, 0.92f, false, true);
    // Visceral podocyte cell body perched on capillary loop crown
    emit_ellipsoid(glom, loop[static_cast<size_t>((li * 5) % 32)], {0.0044f, 0.0038f, 0.0040f},
                   6, 8, sclerotic ? BoneMaterialKind::DenseTendon : BoneMaterialKind::RenalPelvisUreter, 0.90f);
  }
  sk.parts.push_back(std::move(glom));

  // Part 3: Continuous Variable-Diameter Nephron Tubule (PCT -> Henle -> TAL/Macula Densa -> DCT)
  auto tub = make_part("FMA17693", "Histology_NephronTubuleHenle", BoneMaterialKind::RenalCortex, 45.0f);
  std::vector<V3> pct, henle_thin, dct;
  std::vector<float> pct_r, henle_r, dct_r;
  for (int k = 0; k <= 34; ++k) {
    const float t = static_cast<float>(k) / 34.0f;
    pct.push_back({-0.032f + t * 0.044f + 0.014f * std::sin(t * 5.2f * kPi),
                   0.072f - t * 0.088f + 0.011f * std::cos(t * 5.2f * kPi),
                   0.008f * std::sin(t * 3.5f * kPi)});
    pct_r.push_back(0.0084f - 0.0018f * std::pow(t, 2.2f));
  }
  emit_tube_var(tub, pct, pct_r, 12, BoneMaterialKind::RenalCortex, 0.90f, true);
  for (int k = 0; k <= 34; ++k) {
    const float t = static_cast<float>(k) / 34.0f;
    const float ang = t * kPi;
    const float x = 0.0195f - 0.0085f * std::cos(ang);
    henle_thin.push_back({x, -0.016f - 0.102f * std::sin(ang), -0.006f * std::sin(ang)});
    // Smooth taper from thick descending -> thin medullary hairpin -> thick ascending limb
    const float thin_w = std::sin(ang);
    henle_r.push_back(0.0064f - 0.0024f * thin_w + 0.0008f * clamp01((t - 0.65f) / 0.35f));
  }
  emit_tube_var(tub, henle_thin, henle_r, 10, BoneMaterialKind::RenalMedullaPyramid, 0.88f, true);
  for (int k = 0; k <= 28; ++k) {
    const float t = static_cast<float>(k) / 28.0f;
    dct.push_back({0.027f + t * 0.064f + 0.012f * std::sin(t * 3.8f * kPi),
                   -0.016f + t * 0.092f + 0.009f * std::cos(t * 3.8f * kPi),
                   -0.008f + 0.010f * std::sin(t * 2.5f * kPi)});
    dct_r.push_back(0.0068f - 0.0006f * t);
  }
  emit_tube_var(tub, dct, dct_r, 12, BoneMaterialKind::UrinaryBladderWall, 0.90f, true);
  sk.parts.push_back(std::move(tub));

  // Part 4: Vertical Collecting Duct with Cortical Tributaries
  auto cd = make_part("FMA15629", "Histology_CollectingDuct", BoneMaterialKind::RenalPelvisUreter, 32.0f);
  emit_tube_var(cd,
                {{0.092f, 0.112f, 0.0f}, {0.092f, 0.030f, 0.0f}, {0.092f, -0.050f, 0.0f}, {0.092f, -0.122f, 0.0f}},
                {0.0105f, 0.0112f, 0.0120f, 0.0132f}, 14, BoneMaterialKind::RenalPelvisUreter, 0.92f, true);
  for (float ty : {0.076f, 0.032f, -0.015f, -0.062f}) {
    emit_tube_const(cd, {{0.092f, ty, 0.0f}, {0.112f, ty + 0.010f, 0.005f}}, 0.0052f, 8,
                    BoneMaterialKind::RenalPelvisUreter, 0.88f, true);
  }
  sk.parts.push_back(std::move(cd));

  // Part 5: Vasa Recta Counter-Current Capillary Loops + Peritubular Anastomotic Rungs
  auto vasa = make_part("FMA69960", "Histology_VasaRectaCapillaries", BoneMaterialKind::SystemicVein, 38.0f);
  for (int vi = 0; vi < 3; ++vi) {
    const float xoff = -0.008f + static_cast<float>(vi) * 0.018f;
    const float zoff = (vi == 1) ? 0.016f : -0.014f;
    std::vector<V3> vr;
    for (int k = 0; k <= 32; ++k) {
      const float t = static_cast<float>(k) / 32.0f;
      const float ang = t * kPi;
      const float x_smooth = xoff + 0.012f * (0.5f - 0.5f * std::cos(ang)) + 0.0032f * std::sin(t * 6.0f * kPi);
      vr.push_back({x_smooth, 0.018f - 0.122f * std::sin(ang), zoff + 0.005f * std::cos(t * 4.0f * kPi)});
    }
    emit_tube_const(vasa, vr, 0.0026f, 7,
                    (vi == 0) ? BoneMaterialKind::SystemicArtery : BoneMaterialKind::SystemicVein, 0.88f, true);
  }
  // Transverse microvascular counter-current exchange rungs bridging descending & ascending vasa recta
  for (float ry : {-0.032f, -0.068f, -0.098f}) {
    emit_tube_const(vasa, {{-0.006f, ry, -0.010f}, {0.014f, ry + 0.003f, 0.014f}, {0.034f, ry, -0.010f}},
                    0.0019f, 6, BoneMaterialKind::SystemicVein, 0.90f, true);
  }
  sk.parts.push_back(std::move(vasa));
}

// =================================================================================================
// 2. HEXAGONAL HEPATIC LOBULE (Central Vein, 6 Portal Triads, Hepatocyte Plates, Sinusoids & Bile)
// =================================================================================================
void build_hepatic_lobule_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float stea_01, float fib_01) {
  const float r_lob = 0.102f;
  const float h_lob = 0.138f;

  // Part 1: Outward-Wound Watertight Kiernan Hexagonal Hepatic Lobule + Radially Oriented Hepatocyte Plates
  auto par = make_part("FMA15839", "Histology_HepaticLobuleParenchyma", BoneMaterialKind::HepaticParenchyma, 60.0f);
  emit_hex_prism(par, {0.0f, 0.0f, 0.0f}, r_lob, h_lob,
                 (stea_01 > 0.45f) ? BoneMaterialKind::AdrenalGland : BoneMaterialKind::HepaticParenchyma,
                 0.90f, opt.anterior_cutaway);
  for (int pi = 0; pi < 9; ++pi) {
    const float a = (kPi / 6.0f) + (static_cast<float>(pi) + 0.5f) * (2.0f * kPi / 3.0f) / 9.0f;
    const V3 rad_u{std::cos(a), 0.0f, std::sin(a)};
    const V3 tan_w{-std::sin(a), 0.0f, std::cos(a)};
    for (int row = 0; row < 4; ++row) {
      const float y = -0.044f + static_cast<float>(row) * 0.029f;
      for (int seg = 0; seg < 4; ++seg) {
        const float rr = 0.024f + static_cast<float>(seg) * 0.019f;
        const V3 hc = rad_u * rr + V3{0.0f, y, 0.0f};
        const bool steatotic = (stea_01 > 0.25f && ((pi * 3 + seg * 5 + row) % 10 < static_cast<int>(stea_01 * 8.0f)));
        emit_oriented_box(par, hc, {0.0080f, 0.0084f, 0.0068f}, rad_u, {0.0f, 1.0f, 0.0f}, tan_w,
                          steatotic ? BoneMaterialKind::VisceralAdipose : BoneMaterialKind::LiverCutParenchyma, 0.88f);
      }
    }
  }
  sk.parts.push_back(std::move(par));

  // Part 2: Central Hepatic Venule + Radiating Fenestrated Hepatic Sinusoids + Kupffer Macrophages
  auto cv = make_part("FMA15714", "Histology_CentralVeinSinusoids", BoneMaterialKind::SystemicVein, 38.0f);
  emit_tube_const(cv, {{0.0f, -0.088f, 0.0f}, {0.0f, 0.095f, 0.0f}}, 0.0135f, 16, BoneMaterialKind::SystemicVein, 0.92f, true);
  for (int si = 0; si < 8; ++si) {
    const float a = (kPi / 6.0f) + static_cast<float>(si) * (2.0f * kPi / 3.0f) / 7.5f;
    const float ca = std::cos(a), sa = std::sin(a);
    for (int yi = 0; yi < 3; ++yi) {
      const float y = -0.030f + static_cast<float>(yi) * 0.031f;
      emit_tube_const(cv, {{0.012f * ca, y, 0.012f * sa},
                           {0.054f * ca, y + 0.003f, 0.054f * sa},
                           {0.095f * ca, y, 0.095f * sa}},
                      0.0028f, 7, BoneMaterialKind::PortalVein, 0.86f, true);
      if ((si + yi) % 2 == 0) {
        const float kr = 0.044f + 0.016f * static_cast<float>(yi);
        emit_ellipsoid(cv, {kr * ca, y + 0.004f, kr * sa}, {0.0036f, 0.0028f, 0.0036f},
                       6, 8, BoneMaterialKind::LymphoidMalt, 0.92f);
      }
    }
  }
  sk.parts.push_back(std::move(cv));

  // Part 3: 6 Corner Portal Triads (Portal Vein, Hepatic Artery, Interlobular Bile Duct, Canaliculi & Fibrosis Septa)
  auto triads = make_part("FMA15843", "Histology_PortalTriadsBile", BoneMaterialKind::BiliaryDuct, 32.0f);
  for (int i = 0; i < 6; ++i) {
    const float a = static_cast<float>(i) * (kPi / 3.0f) + (kPi / 6.0f);
    const float ca = std::cos(a), sa = std::sin(a);
    const V3 base_c{(r_lob + 0.012f) * ca, 0.0f, (r_lob + 0.012f) * sa};
    const V3 tang{-sa, 0.0f, ca};
    const V3 pv = base_c + tang * (-0.008f);
    emit_tube_const(triads, {{pv.x, -0.085f, pv.z}, {pv.x, 0.092f, pv.z}}, 0.0072f, 10, BoneMaterialKind::PortalVein, 0.90f, true);
    const V3 ha = base_c + tang * (0.005f) + V3{ca * 0.004f, 0.0f, sa * 0.004f};
    emit_tube_const(triads, {{ha.x, -0.085f, ha.z}, {ha.x, 0.092f, ha.z}}, 0.0046f, 10, BoneMaterialKind::SystemicArtery, 0.94f, true);
    const V3 bd = base_c + tang * (0.007f) - V3{ca * 0.005f, 0.0f, sa * 0.005f};
    emit_tube_const(triads, {{bd.x, -0.085f, bd.z}, {bd.x, 0.092f, bd.z}}, 0.0042f, 10, BoneMaterialKind::BiliaryDuct, 0.92f, true);
    if (i == 0 || i == 1 || i == 2) {
      for (float y : {-0.018f, 0.018f}) {
        emit_tube_const(triads, {{0.025f * ca, y, 0.025f * sa}, {bd.x, y, bd.z}}, 0.0018f, 6,
                        BoneMaterialKind::BiliaryDuct, 0.94f, true);
      }
    }
  }
  // Seamless closed portal-to-portal bridging collagen rings in cirrhosis (`fib_01 > 0.20`)
  if (fib_01 > 0.20f) {
    for (float fy : {-0.042f, 0.068f}) {
      std::vector<V3> ring;
      ring.reserve(24u);
      for (int k = 0; k < 24; ++k) {
        const float a = static_cast<float>(k) * (2.0f * kPi / 24.0f) + (kPi / 6.0f);
        const float hex_mod = 1.0f - 0.045f * std::pow(std::sin(3.0f * (a - kPi / 6.0f)), 2.0f);
        const float rr = (r_lob + 0.012f) * hex_mod;
        ring.push_back({rr * std::cos(a), fy, rr * std::sin(a)});
      }
      emit_tube_const(triads, ring, 0.0040f * fib_01, 8, BoneMaterialKind::DenseTendon, 0.88f, false, true);
    }
  }
  sk.parts.push_back(std::move(triads));
}

// =================================================================================================
// 3. INTESTINAL VILLUS & CRYPT OF LIEBERKUHN (Enterocytes, Rete Folds, Goblet, Lacteal & Capillaries)
// =================================================================================================
float build_intestinal_villus_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float atr_01) {
  const float v_h = 0.145f * (1.0f - 0.68f * atr_01);
  const float v_r = 0.044f * (1.0f + 0.25f * atr_01);
  const float base_y = -0.055f;

  // Part 1: Watertight Cutaway Columnar Enterocyte Villus + Rete-Ridge Mucosal Base + 2 Crypts + Goblet Cells
  auto epi = make_part("FMA14963", "Histology_EnterocyteVillusEpithelium", BoneMaterialKind::GiSmallIntestine, 28.0f);
  emit_box(epi, {0.0f, base_y - 0.026f, 0.0f}, {0.115f, 0.016f, 0.068f}, BoneMaterialKind::GiGastricMucosa, 0.84f);
  // Undulating epithelial-stromal rete-ridge basement membrane pegs along lamina propria junction
  for (int ri = 0; ri < 7; ++ri) {
    const float rx = -0.092f + static_cast<float>(ri) * 0.0306f;
    const float rh = 0.0065f + 0.0032f * std::sin(static_cast<float>(ri) * 1.6f);
    emit_ellipsoid(epi, {rx, base_y - 0.010f, 0.0f}, {0.0115f, rh, 0.046f}, 8, 12,
                   BoneMaterialKind::GiSmallIntestine, 0.86f);
  }
  // Two flanking recessed Crypts of Lieberkuhn with basal Paneth secretory cells
  const float crypt_d = 0.024f * (1.0f + 0.65f * atr_01);
  for (float sx : {-0.072f, 0.072f}) {
    emit_tube_const(epi, {{sx, base_y, 0.0f}, {sx, base_y - crypt_d, 0.0f}}, 0.018f, 14,
                    BoneMaterialKind::GiSmallIntestine, 0.82f, true);
    for (int pc = 0; pc < 4; ++pc) {
      const float pa = static_cast<float>(pc) * (0.5f * kPi) + 0.4f;
      emit_ellipsoid(epi, {sx + 0.009f * std::cos(pa), base_y - crypt_d - 0.002f, 0.009f * std::sin(pa)},
                     {0.0046f, 0.0042f, 0.0046f}, 6, 8, BoneMaterialKind::LipMucosa, 0.92f);
    }
  }
  // Watertight double-walled cutaway enterocyte shell showing columnar epithelium thickness
  const V3 v_ctr{0.0f, base_y + v_h * 0.52f, 0.0f};
  emit_cutaway_shell_ellipsoid(
      epi, v_ctr,
      {v_r, v_h * 0.56f, v_r * 0.92f},
      {v_r * 0.82f, v_h * 0.48f, v_r * 0.74f},
      18, 28,
      BoneMaterialKind::GiSmallIntestine, BoneMaterialKind::GiGastricMucosa, BoneMaterialKind::LipMucosa,
      0.92f, opt.anterior_cutaway, 0.72f, 0.36f);
  // Apical microvilli brush-border crown tuft along villus dome
  for (int mv = 0; mv < 12; ++mv) {
    const float a = kPi + (static_cast<float>(mv) + 0.5f) * (kPi / 12.0f);
    const V3 m0{v_r * 0.55f * std::cos(a), base_y + v_h * 0.98f, v_r * 0.48f * std::sin(a)};
    emit_tube_const(epi, {m0, m0 + V3{0.0f, 0.0065f * (1.0f - 0.55f * atr_01), 0.0f}},
                    0.0020f, 6, BoneMaterialKind::GiSmallIntestine, 0.96f, true);
  }
  // Mucin-filled Goblet cells dotting the absorptive enterocyte border
  for (int gi = 0; gi < 14; ++gi) {
    const float u = (static_cast<float>(gi) + 0.5f) / 14.0f;
    const float ang = kPi * 0.90f + u * 1.20f * kPi;
    const float y = base_y + (0.18f + 0.72f * static_cast<float>((gi * 37) % 11) / 10.0f) * v_h;
    const float t_y = clamp01((y - base_y) / std::max(v_h, 0.02f));
    const float rr = v_r * std::sqrt(std::max(0.15f, 1.0f - std::pow((t_y - 0.52f) / 0.56f, 2.0f)));
    emit_ellipsoid(epi, {rr * std::cos(ang), y, rr * std::sin(ang)}, {0.0055f, 0.0068f, 0.0055f},
                   8, 10, BoneMaterialKind::ReproductiveFollicleFluid, 0.96f);
  }
  sk.parts.push_back(std::move(epi));

  // Part 2: Central Domed Blind-Ending Milky Chyle Lacteal + Submucosal Lymphatic Collector
  auto lac = make_part("FMA14975", "Histology_CentralChyleLacteal", BoneMaterialKind::ChyleLacteal, 12.0f);
  emit_tube_const(lac, {{0.0f, base_y - 0.024f, 0.0f}, {0.0f, base_y + v_h * 0.84f, 0.0f}},
                  0.0092f, 14, BoneMaterialKind::ChyleLacteal, 0.96f, true);
  emit_ellipsoid(lac, {0.0f, base_y + v_h * 0.85f, 0.0f}, {0.0092f, 0.0110f, 0.0092f},
                 8, 12, BoneMaterialKind::ChyleLacteal, 0.98f);
  emit_tube_const(lac, {{-0.105f, base_y - 0.024f, 0.0f}, {0.105f, base_y - 0.024f, 0.0f}},
                  0.0068f, 10, BoneMaterialKind::LymphaticVessel, 0.92f, true);
  sk.parts.push_back(std::move(lac));

  // Part 3: Subepithelial Arteriole -> Fenestrated Microvascular Capillary Loop Arcade -> Venule
  auto vasc = make_part("FMA14977", "Histology_VillusCapillaryArcade", BoneMaterialKind::SystemicArtery, 42.0f);
  emit_tube_const(vasc, {{-0.095f, base_y - 0.015f, 0.012f}, {-0.020f, base_y - 0.010f, 0.008f},
                         {-0.020f, base_y + v_h * 0.84f, 0.006f}}, 0.0046f, 10, BoneMaterialKind::SystemicArtery, 0.94f, true);
  emit_tube_const(vasc, {{0.020f, base_y + v_h * 0.84f, 0.006f}, {0.020f, base_y - 0.010f, 0.008f},
                         {0.095f, base_y - 0.015f, 0.012f}}, 0.0052f, 10, BoneMaterialKind::SystemicVein, 0.92f, true);
  // 6 subepithelial capillary cross-loop arches + apical fountain capillary loop
  for (int ri = 0; ri < 6; ++ri) {
    const float ry = base_y + (0.16f + 0.135f * static_cast<float>(ri)) * v_h;
    const float rx = v_r * (0.64f - 0.055f * static_cast<float>(ri));
    std::vector<V3> arc;
    for (int k = 0; k <= 12; ++k) {
      const float a = kPi - (static_cast<float>(k) / 12.0f) * kPi;
      arc.push_back({rx * std::cos(a), ry + 0.005f * std::sin(a), 0.015f * std::sin(a)});
    }
    emit_tube_const(vasc, arc, 0.0026f, 7,
                    (ri % 2 == 0) ? BoneMaterialKind::SystemicArtery : BoneMaterialKind::SystemicVein, 0.92f, true);
  }
  sk.parts.push_back(std::move(vasc));
  return 680.0f * (1.0f - 0.72f * atr_01);
}

// =================================================================================================
// 4. PANCREATIC ISLET OF LANGERHANS (Beta/Alpha/Delta Cells) & EXOCRINE ACINAR ROSETTES + DUCTS
// =================================================================================================
float build_pancreatic_islet_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float beta_loss_01) {
  const float keep_beta = clampf(1.0f - 0.84f * beta_loss_01, 0.14f, 1.0f);

  // Part 1: Endocrine Islet of Langerhans (Beta core, Alpha mantle, Delta cells + Cutaway Reticular Capsule)
  auto islet = make_part("FMA16016", "Histology_IsletOfLangerhans", BoneMaterialKind::EndocrineThyroid, 40.0f);
  if (opt.anterior_cutaway) {
    emit_cutaway_shell_ellipsoid(
        islet, {0.0f, 0.0f, 0.0f},
        {0.068f, 0.064f, 0.064f}, {0.063f, 0.059f, 0.059f},
        14, 20,
        BoneMaterialKind::ReproductivePeritonealFold, BoneMaterialKind::ReproductivePeritonealFold,
        BoneMaterialKind::DenseTendon, 0.86f, true, 0.78f, 0.44f);
  }
  const int n_beta = std::max(4, static_cast<int>(std::lround(38.0f * keep_beta)));
  for (int i = 0; i < n_beta; ++i) {
    const float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(std::max(1, n_beta));
    const float y = 1.0f - 2.0f * u;
    const float r_ring = std::sqrt(std::max(0.0f, 1.0f - y * y));
    const float th = static_cast<float>(i) * 2.39996323f;
    const float rad = 0.017f + 0.027f * static_cast<float>(i % 3) * 0.5f;
    emit_ellipsoid(islet, {rad * r_ring * std::cos(th), rad * y, rad * r_ring * std::sin(th)},
                   {0.0092f, 0.0088f, 0.0092f}, 10, 12, BoneMaterialKind::EndocrineThymus, 0.92f);
  }
  for (int i = 0; i < 26; ++i) {
    const float u = (static_cast<float>(i) + 0.5f) / 26.0f;
    const float y = 1.0f - 2.0f * u;
    const float r_ring = std::sqrt(std::max(0.0f, 1.0f - y * y));
    const float th = static_cast<float>(i) * 2.39996323f + 0.7f;
    const float rad = 0.050f;
    const bool is_delta = (i % 3 == 0);
    emit_ellipsoid(islet, {rad * r_ring * std::cos(th), rad * y, rad * r_ring * std::sin(th)},
                   {0.0086f, 0.0083f, 0.0086f}, 10, 12,
                   is_delta ? BoneMaterialKind::VentricularCsf : BoneMaterialKind::EndocrineThyroid, 0.94f);
  }
  sk.parts.push_back(std::move(islet));

  // Part 2: Closed-Loop Fenestrated Glomerular Islet Capillary Microvascular Network
  auto icap = make_part("FMA16022", "Histology_IsletCapillaryNetwork", BoneMaterialKind::SystemicArtery, 42.0f);
  for (int ci = 0; ci < 5; ++ci) {
    const float ph = static_cast<float>(ci) * 1.256637f;
    const float tilt = 0.48f + 0.14f * static_cast<float>(ci % 3);
    std::vector<V3> pts;
    pts.reserve(28u);
    for (int k = 0; k < 28; ++k) {
      const float a = (static_cast<float>(k) / 28.0f) * 2.0f * kPi;
      const float cx = 0.056f * std::cos(a);
      const float cy = 0.052f * std::sin(a);
      const float cz = 0.016f * std::sin(2.0f * a);
      const float cp = std::cos(ph), sp = std::sin(ph);
      const float ct = std::cos(tilt), st = std::sin(tilt);
      const float y1 = cy * ct - cz * st;
      const float z1 = cy * st + cz * ct;
      pts.push_back({cx * cp + z1 * sp, y1, -cx * sp + z1 * cp});
    }
    emit_tube_const(icap, pts, 0.0030f, 8,
                    (ci < 3) ? BoneMaterialKind::SystemicArtery : BoneMaterialKind::SystemicVein, 0.92f, false, true);
  }
  sk.parts.push_back(std::move(icap));

  // Part 3: Flanking Exocrine Pancreatic Acinar Rosettes, Zymogen Cores & Intercalated -> Intralobular Ducts
  auto exo = make_part("FMA16014", "Histology_ExocrineAciniDucts", BoneMaterialKind::PancreaticParenchyma, 45.0f);
  const std::array<V3, 4> acini_c{{{-0.098f, 0.045f, -0.012f}, {-0.092f, -0.048f, 0.008f},
                                    {0.098f, 0.042f, 0.010f}, {0.092f, -0.046f, -0.010f}}};
  for (const auto& ac : acini_c) {
    for (int p = 0; p < 7; ++p) {
      const float a = static_cast<float>(p) * (2.0f * kPi / 7.0f);
      emit_ellipsoid(exo, ac + V3{0.016f * std::cos(a), 0.016f * std::sin(a), 0.004f * std::sin(2.0f * a)},
                     {0.0105f, 0.0105f, 0.0115f}, 9, 10, BoneMaterialKind::PancreaticParenchyma, 0.88f);
    }
    // Centroacinar lumen bulb draining into intercalated duct
    emit_ellipsoid(exo, ac, {0.0068f, 0.0068f, 0.0068f}, 7, 8, BoneMaterialKind::PancreaticDuct, 0.94f);
    emit_tube_const(exo, {ac, {ac.x * 0.72f, -0.092f, 0.0f}}, 0.0045f, 8, BoneMaterialKind::PancreaticDuct, 0.94f, true);
  }
  emit_tube_const(exo, {{-0.118f, -0.092f, 0.0f}, {0.118f, -0.092f, 0.0f}}, 0.0082f, 12,
                  BoneMaterialKind::PancreaticDuct, 0.94f, true);
  sk.parts.push_back(std::move(exo));
  return keep_beta;
}

// =================================================================================================
// 5. SKELETAL MUSCLE SARCOMERE & NEUROMUSCULAR JUNCTION (Myosin, Actin, Z-Discs, Titin, SR/T, NMJ)
// =================================================================================================
float build_sarcomere_nmj_specimen(ProceduralSkeleton& sk, const HistologyBuildOptions& opt, float contraction_01) {
  const float c01 = clamp01(contraction_01);
  const float sarc_um = 2.40f - 0.68f * c01;
  const float half_z = 0.115f * (sarc_um / 2.40f);
  const float r_myof = 0.056f;
  const float half_a = 0.074f;

  // Part 1: Corrugated Alpha-Actinin Z-Discs, Central M-Line & Elastic Titin Filaments
  auto zdisc = make_part("FMA67198", "Histology_SarcomereZDiscsMLine", BoneMaterialKind::DenseTendon, 72.0f);
  for (float sx : {-1.0f, 1.0f}) {
    emit_corrugated_disc(zdisc, {sx * half_z, -0.018f, 0.0f}, r_myof, 0.0038f, 24, 12, 0.0018f,
                         BoneMaterialKind::DenseTendon, 0.94f);
  }
  emit_corrugated_disc(zdisc, {0.0f, -0.018f, 0.0f}, r_myof * 0.92f, 0.0028f, 20, 6, 0.0008f,
                       BoneMaterialKind::CardiacConductionFiber, 0.92f);
  // 6 elastic Titin spring tethers connecting thick myosin ends to both Z-discs
  if (half_z > half_a + 0.004f) {
    for (int i = 0; i < 6; ++i) {
      const float a = static_cast<float>(i) * (kPi / 3.0f);
      const float my = -0.018f + 0.028f * std::sin(a);
      const float mz = 0.028f * std::cos(a);
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> titin;
        for (int k = 0; k <= 8; ++k) {
          const float t = static_cast<float>(k) / 8.0f;
          const float x = sx * (half_a + t * (half_z - half_a));
          const float coil = 0.0020f * std::sin(t * 4.0f * kPi);
          titin.push_back({x, my + coil * std::cos(a), mz - coil * std::sin(a)});
        }
        emit_tube_const(zdisc, titin, 0.0013f, 6, BoneMaterialKind::FibrousLigament, 0.90f, true);
      }
    }
  }
  sk.parts.push_back(std::move(zdisc));

  // Part 2: Hexagonal Thick Myosin Filaments (A-band) + Contraction-Tilted S1 Cross-Bridge Heads
  auto myosin = make_part("FMA67196", "Histology_ThickMyosinFilaments", BoneMaterialKind::SkeletalMuscleBelly, 55.0f);
  std::vector<V3> m_pos{{0.0f, -0.018f, 0.0f}};
  for (int i = 0; i < 6; ++i) {
    const float a = static_cast<float>(i) * (kPi / 3.0f);
    m_pos.push_back({0.0f, -0.018f + 0.028f * std::sin(a), 0.028f * std::cos(a)});
  }
  const float power_stroke_shift = 0.0028f * (c01 - 0.5f);
  for (const auto& mp : m_pos) {
    emit_tube_const(myosin, {{-half_a, mp.y, mp.z}, {half_a, mp.y, mp.z}}, 0.0048f, 10,
                    BoneMaterialKind::SkeletalMuscleBelly, 0.92f, true);
    for (int hi = 0; hi < 8; ++hi) {
      const float sgn = (hi < 4) ? -1.0f : 1.0f;
      const float hx = sgn * (0.016f + static_cast<float>(hi % 4) * 0.014f) - sgn * power_stroke_shift;
      const float ha = static_cast<float>(hi) * 1.15f;
      const V3 head_c{hx, mp.y + 0.0074f * std::sin(ha), mp.z + 0.0074f * std::cos(ha)};
      emit_ellipsoid(myosin, head_c, {0.0032f, 0.0026f, 0.0026f}, 6, 8,
                     BoneMaterialKind::FatiguedStrainedMuscle, 0.94f);
    }
  }
  sk.parts.push_back(std::move(myosin));

  // Part 3: Interdigitating Thin Actin Filaments anchored at +-Z-discs
  auto actin = make_part("FMA67197", "Histology_ThinActinFilaments", BoneMaterialKind::VentricularCsf, 35.0f);
  const float actin_len = 0.088f;
  for (int i = 0; i < 12; ++i) {
    const float a = static_cast<float>(i) * (kPi / 6.0f) + (kPi / 12.0f);
    const float rr = (i % 2 == 0) ? 0.0165f : 0.041f;
    const float ay = -0.018f + rr * std::sin(a);
    const float az = rr * std::cos(a);
    emit_tube_const(actin, {{-half_z, ay, az}, {std::min(-0.003f, -half_z + actin_len), ay, az}},
                    0.0022f, 7, BoneMaterialKind::VentricularCsf, 0.95f, true);
    emit_tube_const(actin, {{half_z, ay, az}, {std::max(0.003f, half_z - actin_len), ay, az}},
                    0.0022f, 7, BoneMaterialKind::VentricularCsf, 0.95f, true);
  }
  sk.parts.push_back(std::move(actin));

  // Part 4: Fenestrated Sarcoplasmic Reticulum Longitudinal Cisternae + Transverse T-Tubule Triads
  auto sr = make_part("FMA67210", "Histology_SarcoplasmicReticulumTTubules", BoneMaterialKind::AdrenalGland, 30.0f);
  const float tx_abs = half_a * 0.85f;
  const float r_sr = r_myof + 0.008f;
  for (float sx : {-1.0f, 1.0f}) {
    std::vector<V3> t_ring;
    for (int k = 0; k <= 24; ++k) {
      const float a = 0.42f * kPi + (static_cast<float>(k) / 24.0f) * 1.16f * kPi;
      t_ring.push_back({sx * tx_abs, -0.018f + r_sr * std::sin(a), r_sr * std::cos(a)});
    }
    emit_tube_const(sr, t_ring, 0.0042f, 8, BoneMaterialKind::AdrenalGland, 0.92f, true);
  }
  // Posterior longitudinal SR terminal cisternae bridges keeping anterior cutaway unobstructed
  for (int li = 0; li < 5; ++li) {
    const float a = 0.56f * kPi + static_cast<float>(li) * (0.88f * kPi / 4.0f);
    const float sy = -0.018f + (r_sr + 0.002f) * std::sin(a);
    const float sz = (r_sr + 0.002f) * std::cos(a);
    emit_tube_const(sr, {{-tx_abs, sy, sz}, {0.0f, sy, sz - 0.003f}, {tx_abs, sy, sz}},
                    0.0028f, 7, BoneMaterialKind::AdrenalGland, 0.90f, true);
  }
  sk.parts.push_back(std::move(sr));

  // Part 5: Motor Axon Terminal, Watertight Cutaway Bouton, Synaptic Vesicles & Junctional End-Plate Folds
  auto nmj = make_part("FMA67450", "Histology_NeuromuscularJunction", BoneMaterialKind::PeripheralNerve, 34.0f);
  emit_tube_const(nmj, {{-0.022f, 0.118f, 0.0f}, {-0.008f, 0.088f, 0.0f}, {0.0f, 0.068f, 0.0f}},
                  0.0110f, 12, BoneMaterialKind::PeripheralNerve, 0.94f, true);
  // Myelinated Schwann sheath cuff around descending motor axon
  emit_tube_const(nmj, {{-0.020f, 0.114f, 0.0f}, {-0.011f, 0.094f, 0.0f}},
                  0.0142f, 12, BoneMaterialKind::CerebralWhiteMatter, 0.92f, true);
  // Watertight double-walled cutaway presynaptic terminal bouton
  emit_cutaway_shell_ellipsoid(
      nmj, {0.0f, 0.062f, 0.0f},
      {0.036f, 0.016f, 0.024f}, {0.031f, 0.012f, 0.019f},
      14, 20,
      BoneMaterialKind::AutonomicGanglion, BoneMaterialKind::AutonomicGanglion, BoneMaterialKind::PeripheralNerve,
      0.94f, opt.anterior_cutaway, 0.65f, 0.38f);
  // Docked acetylcholine synaptic vesicles in active zone
  for (int vi = 0; vi < 11; ++vi) {
    const float vx = -0.024f + static_cast<float>(vi) * 0.0048f;
    const float vz = (vi % 2 == 0) ? 0.004f : -0.005f;
    emit_ellipsoid(nmj, {vx, 0.052f, vz}, {0.0028f, 0.0028f, 0.0028f}, 7, 8,
                   BoneMaterialKind::LymphaticVessel, 0.98f);
  }
  // Postsynaptic motor end-plate cushion + 7 corrugated junctional subneural fold ridges
  emit_box(nmj, {0.0f, 0.039f, 0.0f}, {0.040f, 0.0036f, 0.025f}, BoneMaterialKind::SkeletalMuscleBelly, 0.86f);
  for (int fi = 0; fi < 7; ++fi) {
    const float fx = -0.030f + static_cast<float>(fi) * 0.010f;
    emit_box(nmj, {fx, 0.044f, 0.0f}, {0.0024f, 0.0026f, 0.022f}, BoneMaterialKind::LipMucosa, 0.90f);
  }
  sk.parts.push_back(std::move(nmj));

  return sarc_um;
}

}  // namespace

bool parse_histology_specimen_kind(std::string_view name, HistologySpecimenKind& out) noexcept {
  std::string s;
  s.reserve(name.size());
  for (char c : name) {
    if (c >= 'A' && c <= 'Z') s.push_back(static_cast<char>(c - 'A' + 'a'));
    else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') s.push_back(c);
  }
  if (s == "nephron" || s == "renal_nephron" || s == "glomerulus" || s == "kidney_nephron") {
    out = HistologySpecimenKind::RenalNephron; return true;
  }
  if (s == "lobule" || s == "hepatic_lobule" || s == "liver_lobule") {
    out = HistologySpecimenKind::HepaticLobule; return true;
  }
  if (s == "villus" || s == "intestinal_villus" || s == "crypt" || s == "duodenal_villus") {
    out = HistologySpecimenKind::IntestinalVillus; return true;
  }
  if (s == "islet" || s == "pancreatic_islet" || s == "langerhans") {
    out = HistologySpecimenKind::PancreaticIslet; return true;
  }
  if (s == "sarcomere" || s == "nmj" || s == "sarcomere_nmj" || s == "myofibril") {
    out = HistologySpecimenKind::SarcomereNmj; return true;
  }
  return false;
}

const char* histology_specimen_name(HistologySpecimenKind kind) noexcept {
  switch (kind) {
    case HistologySpecimenKind::RenalNephron: return "RenalNephron";
    case HistologySpecimenKind::HepaticLobule: return "HepaticLobule";
    case HistologySpecimenKind::IntestinalVillus: return "IntestinalVillus";
    case HistologySpecimenKind::PancreaticIslet: return "PancreaticIslet";
    case HistologySpecimenKind::SarcomereNmj: return "SarcomereNmj";
  }
  return "RenalNephron";
}

HistologySpecimenResult build_histology_specimen(
    const BodyGenome& genome,
    const HistologyBuildOptions& opt) {
  HistologySpecimenResult res{};
  res.kind = opt.kind;

  // Couple optional 55-disease systemic stack mechanistically into micro-histology remodeling
  float stea = clamp01(opt.steatosis_01);
  float fib  = clamp01(opt.fibrosis_01);
  float atr  = clamp01(opt.villous_atrophy_01);
  float blos = clamp01(opt.beta_cell_loss_01);
  if (opt.disease_stack != nullptr && opt.disease_stack->count > 0u) {
    const auto panel = physiology::evaluate_disease_panel(genome, *opt.disease_stack);
    stea = std::max(stea, clamp01((panel.liver_fat_pct - 5.0f) / 35.0f));
    if (panel.child_pugh_points > 5) fib = std::max(fib, clamp01(static_cast<float>(panel.child_pugh_points - 5) / 8.0f));
    if (panel.ckd_g_stage >= 3) fib = std::max(fib, clamp01(static_cast<float>(panel.ckd_g_stage - 2) / 3.0f));
    if (panel.marsh_villous_grade > 0) atr = std::max(atr, clamp01(static_cast<float>(panel.marsh_villous_grade) / 3.0f));
    for (uint8_t i = 0; i < opt.disease_stack->count && i < physiology::kMaxSystemicDiseases; ++i) {
      if (opt.disease_stack->items[i].kind == physiology::SystemicDiseaseKind::Type1Diabetes) {
        blos = std::max(blos, clamp01(opt.disease_stack->items[i].severity_01));
      }
    }
  }

  switch (opt.kind) {
    case HistologySpecimenKind::RenalNephron:
      res.biological_span_um = 1800.0f;
      build_renal_nephron_specimen(res.specimen, opt, fib);
      break;
    case HistologySpecimenKind::HepaticLobule:
      res.biological_span_um = 1200.0f;
      build_hepatic_lobule_specimen(res.specimen, opt, stea, fib);
      break;
    case HistologySpecimenKind::IntestinalVillus:
      res.biological_span_um = 900.0f;
      res.effective_villus_height_um = build_intestinal_villus_specimen(res.specimen, opt, atr);
      break;
    case HistologySpecimenKind::PancreaticIslet:
      res.biological_span_um = 450.0f;
      res.surviving_beta_fraction = build_pancreatic_islet_specimen(res.specimen, opt, blos);
      break;
    case HistologySpecimenKind::SarcomereNmj:
      res.biological_span_um = 3.2f;
      res.effective_sarcomere_um = build_sarcomere_nmj_specimen(res.specimen, opt, opt.contraction_01);
      break;
  }

  res.layers_built = res.specimen.parts.size();
  for (const auto& pt : res.specimen.parts) {
    res.total_vertices += pt.positions.size() / 3u;
    res.total_triangles += pt.indices.size() / 3u;
    for (float c : pt.positions) if (!std::isfinite(c)) ++res.non_finite_verts;
    for (float c : pt.normals) if (!std::isfinite(c)) ++res.non_finite_verts;
  }
  return res;
}

}  // namespace bs::anatomy
