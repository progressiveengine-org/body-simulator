// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/clothing_props_system.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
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
inline float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(const V3& a) noexcept { return std::sqrt(std::max(0.0f, dot3(a, a))); }
inline V3 norm3(const V3& a) noexcept {
  const float l = len3(a);
  return (l > 1e-7f) ? (a * (1.0f / l)) : V3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

// ============================================================================================
// Stage 4.17 Outward-Wound 3D Builders for Collars, Lapels, Hoods, Cuffs, Pockets, Boots & Props
// ============================================================================================

void push_vert(
    ProceduralBoneMesh& dst,
    const V3& p,
    const V3& n,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.90f) {
  dst.positions.push_back(p.x);
  dst.positions.push_back(p.y);
  dst.positions.push_back(p.z);
  const V3 nn = norm3(n);
  dst.normals.push_back(nn.x);
  dst.normals.push_back(nn.y);
  dst.normals.push_back(nn.z);
  dst.vertex_material.push_back(mat);
  dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao_01 * 255.0f), 60L, 252L)));
  dst.vertex_joint_id.push_back(joint_id);
  dst.vertex_joint_id_b.push_back(joint_id);
  dst.vertex_joint_w_a.push_back(1.0f);
}

void emit_box(
    ProceduralBoneMesh& dst,
    const V3& ctr,
    const V3& ax_x,
    const V3& ax_y,
    const V3& ax_z,
    const V3& half_ext,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.88f) {
  const V3 ux = norm3(ax_x), uy = norm3(ax_y), uz = norm3(ax_z);
  const std::array<std::array<float, 3>, 6> f_nrm{{
      {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
  }};
  const std::array<std::array<std::array<float, 3>, 4>, 6> f_pts{{
      {{{1, -1, -1}, {1, 1, -1}, {1, 1, 1}, {1, -1, 1}}},
      {{{-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}, {-1, -1, -1}}},
      {{{-1, 1, -1}, {-1, 1, 1}, {1, 1, 1}, {1, 1, -1}}},
      {{{-1, -1, 1}, {-1, -1, -1}, {1, -1, -1}, {1, -1, 1}}},
      {{{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}},
      {{{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}}},
  }};
  for (size_t fi = 0; fi < 6u; ++fi) {
    const V3 n = ux * f_nrm[fi][0] + uy * f_nrm[fi][1] + uz * f_nrm[fi][2];
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (size_t ci = 0; ci < 4u; ++ci) {
      const V3 p = ctr + ux * (f_pts[fi][ci][0] * half_ext.x) +
                   uy * (f_pts[fi][ci][1] * half_ext.y) +
                   uz * (f_pts[fi][ci][2] * half_ext.z);
      push_vert(dst, p, n, mat, joint_id, ao_01);
    }
    dst.indices.push_back(vb); dst.indices.push_back(vb + 1u); dst.indices.push_back(vb + 2u);
    dst.indices.push_back(vb); dst.indices.push_back(vb + 2u); dst.indices.push_back(vb + 3u);
  }
}

/// Strictly outward CCW elliptical tube sweep (fixes inside-out backface winding!).
void emit_tube_var(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    const std::vector<float>& rx_v,
    const std::vector<float>& ry_v,
    int sides,
    bool closed_loop,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.88f,
    bool cap_ends = false) {
  const size_t n = spine.size();
  if (n < 2u || sides < 3 || rx_v.size() != n || ry_v.size() != n) return;
  std::vector<V3> tang(n);
  for (size_t i = 0; i < n; ++i) {
    if (closed_loop) {
      tang[i] = norm3(spine[(i + 1u) % n] - spine[(i + n - 1u) % n]);
    } else {
      tang[i] = norm3((i == 0u) ? (spine[1] - spine[0])
                                : ((i + 1u == n) ? (spine[n - 1u] - spine[n - 2u]) : (spine[i + 1u] - spine[i - 1u])));
    }
  }
  // Right-handed frame `(e1, e2, tang)` where `e1 x e2 = +tang` and `e2 x tang = +e1` (outward!).
  V3 ref = (std::fabs(tang[0].y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  V3 e1 = norm3(cross3(tang[0], ref));
  V3 e2 = norm3(cross3(tang[0], e1));

  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t i = 0; i < n; ++i) {
    if (i > 0u) {
      V3 p1 = e1 - tang[i] * dot3(e1, tang[i]);
      if (len3(p1) > 1e-5f) {
        e1 = norm3(p1);
        e2 = norm3(cross3(tang[i], e1));
      }
    }
    const float rx = std::max(1e-5f, rx_v[i]);
    const float ry = std::max(1e-5f, ry_v[i]);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      const float ca = std::cos(ang), sa = std::sin(ang);
      const V3 p = spine[i] + e1 * (ca * rx) + e2 * (sa * ry);
      const V3 nrm = norm3(e1 * (ca / rx) + e2 * (sa / ry));
      push_vert(dst, p, nrm, mat, joint_id, ao_01);
    }
  }
  const size_t segs = closed_loop ? n : (n - 1u);
  for (size_t i = 0; i < segs; ++i) {
    const uint32_t r0 = vb + static_cast<uint32_t>(i * static_cast<size_t>(sides));
    const uint32_t r1 = vb + static_cast<uint32_t>(((i + 1u) % n) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      // Outward CCW: `(r0+s -> r0+sn)` is `+e2`, `(r0+s -> r1+sn)` is `+e2 + tang`, `e2 x tang = +e1`!
      dst.indices.push_back(r0 + static_cast<uint32_t>(s));
      dst.indices.push_back(r0 + sn);
      dst.indices.push_back(r1 + sn);
      dst.indices.push_back(r0 + static_cast<uint32_t>(s));
      dst.indices.push_back(r1 + sn);
      dst.indices.push_back(r1 + static_cast<uint32_t>(s));
    }
  }
  if (cap_ends && !closed_loop) {
    const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, spine.front(), tang.front() * -1.0f, mat, joint_id, ao_01 * 0.90f);
    const uint32_t c1 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, spine.back(), tang.back(), mat, joint_id, ao_01 * 0.92f);
    const uint32_t rl = vb + static_cast<uint32_t>((n - 1u) * static_cast<size_t>(sides));
    for (int s = 0; s < sides; ++s) {
      const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
      dst.indices.push_back(c0); dst.indices.push_back(vb + sn); dst.indices.push_back(vb + static_cast<uint32_t>(s));
      dst.indices.push_back(c1); dst.indices.push_back(rl + static_cast<uint32_t>(s)); dst.indices.push_back(rl + sn);
    }
  }
}

void emit_tube(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& spine,
    float radius_x,
    float radius_y,
    int sides,
    bool closed_loop,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.88f,
    bool cap_ends = false) {
  std::vector<float> rx(spine.size(), radius_x);
  std::vector<float> ry(spine.size(), radius_y);
  emit_tube_var(dst, spine, rx, ry, sides, closed_loop, mat, joint_id, ao_01, cap_ends);
}

void emit_cylinder(
    ProceduralBoneMesh& dst,
    const V3& p0,
    const V3& p1,
    float r0,
    float r1,
    int sides,
    bool cap_ends,
    uint8_t mat,
    uint8_t joint_id,
    float ao_01 = 0.88f) {
  const V3 ax = norm3(p1 - p0);
  V3 ref = (std::fabs(ax.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 e1 = norm3(cross3(ax, ref));
  const V3 e2 = norm3(cross3(ax, e1));
  const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int s = 0; s < sides; ++s) {
    const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
    const V3 rad = e1 * std::cos(ang) + e2 * std::sin(ang);
    push_vert(dst, p0 + rad * r0, rad, mat, joint_id, ao_01);
    push_vert(dst, p1 + rad * r1, rad, mat, joint_id, ao_01);
  }
  for (int s = 0; s < sides; ++s) {
    const uint32_t sn = static_cast<uint32_t>((s + 1) % sides);
    const uint32_t a0 = vb + static_cast<uint32_t>(s * 2);
    const uint32_t a1 = a0 + 1u;
    const uint32_t b0 = vb + sn * 2u;
    const uint32_t b1 = b0 + 1u;
    dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
    dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
  }
  if (cap_ends) {
    const uint32_t c0 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, p0, ax * -1.0f, mat, joint_id, ao_01 * 0.92f);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      push_vert(dst, p0 + (e1 * std::cos(ang) + e2 * std::sin(ang)) * r0, ax * -1.0f, mat, joint_id, ao_01 * 0.92f);
    }
    for (int s = 0; s < sides; ++s) {
      dst.indices.push_back(c0);
      dst.indices.push_back(c0 + 1u + static_cast<uint32_t>((s + 1) % sides));
      dst.indices.push_back(c0 + 1u + static_cast<uint32_t>(s));
    }
    const uint32_t c1 = static_cast<uint32_t>(dst.positions.size() / 3u);
    push_vert(dst, p1, ax, mat, joint_id, ao_01);
    for (int s = 0; s < sides; ++s) {
      const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sides);
      push_vert(dst, p1 + (e1 * std::cos(ang) + e2 * std::sin(ang)) * r1, ax, mat, joint_id, ao_01);
    }
    for (int s = 0; s < sides; ++s) {
      dst.indices.push_back(c1);
      dst.indices.push_back(c1 + 1u + static_cast<uint32_t>(s));
      dst.indices.push_back(c1 + 1u + static_cast<uint32_t>((s + 1) % sides));
    }
  }
}

/// Emits a solid double-walled thick cloth grid `(nu+1) x (nv+1)` with stitched outer/inner shells & edge walls.
/// Grid convention: increasing `u` (col) goes `+T_u`, increasing `v` (row) goes `+T_v`, where `T_u x T_v` points OUTWARD!
void emit_thick_cloth_sheet(
    ProceduralBoneMesh& dst,
    const std::vector<V3>& pts,
    const std::vector<V3>& nrms,
    int nu,
    int nv,
    float thick_m,
    uint8_t mat,
    uint8_t joint_id,
    float ao_outer = 0.88f,
    float ao_inner = 0.68f,
    bool wrap_u = false) {
  const int cols = nu + 1;
  const int rows = nv + 1;
  if (static_cast<int>(pts.size()) != cols * rows || static_cast<int>(nrms.size()) != cols * rows) return;
  // Derive smooth geometric surface normals directly from grid tangents `T_u x T_v` so folded 180-deg
  // collars and bunched hoodie folds never invert or self-intersect across the top fold crease!
  std::vector<V3> g_nrm(pts.size());
  for (int r = 0; r < rows; ++r) {
    const int r0 = std::max(0, r - 1), r1 = std::min(nv, r + 1);
    for (int c = 0; c < cols; ++c) {
      const int c0 = wrap_u ? ((c + nu - 1) % nu) : std::max(0, c - 1);
      const int c1 = wrap_u ? ((c + 1) % nu) : std::min(nu, c + 1);
      const V3 tu = pts[static_cast<size_t>(r * cols + c1)] - pts[static_cast<size_t>(r * cols + c0)];
      const V3 tv = pts[static_cast<size_t>(r1 * cols + c)] - pts[static_cast<size_t>(r0 * cols + c)];
      const V3 cr = cross3(tu, tv);
      const size_t k = static_cast<size_t>(r * cols + c);
      g_nrm[k] = (len3(cr) > 1e-9f) ? norm3(cr) : norm3(nrms[k]);
    }
  }
  const float ht = 0.5f * thick_m;
  const uint32_t vo = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = g_nrm[k];
      push_vert(dst, pts[k] + n * ht, n, mat, joint_id, ao_outer);
    }
  }
  const uint32_t vi = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const size_t k = static_cast<size_t>(r * cols + c);
      const V3 n = g_nrm[k];
      push_vert(dst, pts[k] - n * ht, n * -1.0f, mat, joint_id, ao_inner);
    }
  }
  // Outer front face (CCW: a0 -> a1 -> b1, a0 -> b1 -> b0 => T_u x T_v = +N!)
  // Inner back face (reversed => -N!)
  for (int r = 0; r < nv; ++r) {
    for (int c = 0; c < nu; ++c) {
      const uint32_t a0 = static_cast<uint32_t>(r * cols + c);
      const uint32_t a1 = a0 + 1u;
      const uint32_t b0 = a0 + static_cast<uint32_t>(cols);
      const uint32_t b1 = b0 + 1u;
      dst.indices.push_back(vo + a0); dst.indices.push_back(vo + a1); dst.indices.push_back(vo + b1);
      dst.indices.push_back(vo + a0); dst.indices.push_back(vo + b1); dst.indices.push_back(vo + b0);

      dst.indices.push_back(vi + a0); dst.indices.push_back(vi + b1); dst.indices.push_back(vi + a1);
      dst.indices.push_back(vi + a0); dst.indices.push_back(vi + b0); dst.indices.push_back(vi + b1);
    }
  }
  auto stitch_strip = [&](const std::vector<uint32_t>& idx_line, bool flip) {
    for (size_t i = 0; i + 1u < idx_line.size(); ++i) {
      const uint32_t o0 = vo + idx_line[i], o1 = vo + idx_line[i + 1u];
      const uint32_t i0 = vi + idx_line[i], i1 = vi + idx_line[i + 1u];
      if (!flip) {
        dst.indices.push_back(o0); dst.indices.push_back(i0); dst.indices.push_back(i1);
        dst.indices.push_back(o0); dst.indices.push_back(i1); dst.indices.push_back(o1);
      } else {
        dst.indices.push_back(o0); dst.indices.push_back(i1); dst.indices.push_back(i0);
        dst.indices.push_back(o0); dst.indices.push_back(o1); dst.indices.push_back(i1);
      }
    }
  };
  // Top & bottom hem edges
  std::vector<uint32_t> top_e(static_cast<size_t>(cols)), bot_e(static_cast<size_t>(cols));
  for (int c = 0; c < cols; ++c) {
    bot_e[static_cast<size_t>(c)] = static_cast<uint32_t>(c);
    top_e[static_cast<size_t>(c)] = static_cast<uint32_t>(nv * cols + c);
  }
  stitch_strip(bot_e, false);
  stitch_strip(top_e, true);
  if (!wrap_u) {
    std::vector<uint32_t> left_e(static_cast<size_t>(rows)), right_e(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      left_e[static_cast<size_t>(r)] = static_cast<uint32_t>(r * cols);
      right_e[static_cast<size_t>(r)] = static_cast<uint32_t>(r * cols + nu);
    }
    stitch_strip(left_e, true);
    stitch_strip(right_e, false);
  }
}

/// Emits a sculpted eyeglasses assembly (tortoiseshell OR thin wire rims + optical lenses + bridge + temple arms)
/// locked accurately onto live `eye_l`, `eye_r`, and `nose_tip` landmarks!
void emit_eyeglasses(
    ProceduralBoneMesh& dst,
    const V3& eye_l,
    const V3& eye_r,
    float h_scale,
    bool tortoiseshell_thick,
    bool include_neck_cord) {
  const float r_lens = (tortoiseshell_thick ? 0.0205f : 0.0195f) * h_scale;
  const float r_rim = (tortoiseshell_thick ? 0.0023f : 0.0010f) * h_scale;
  const uint8_t frame_mat = tortoiseshell_thick
                                ? static_cast<uint8_t>(BoneMaterialKind::GearLeather)
                                : static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  const float z_plane = 0.5f * (eye_l.z + eye_r.z) + 0.0294f * h_scale;
  const float ey = 0.5f * (eye_l.y + eye_r.y) - 0.0008f * h_scale;
  const float ex = 0.5f * (std::fabs(eye_l.x) + std::fabs(eye_r.x));

  for (float sx : {1.0f, -1.0f}) {
    const V3 ctr{sx * ex, ey, z_plane};
    std::vector<V3> ring;
    constexpr int kSeg = 24;
    ring.reserve(kSeg);
    for (int i = 0; i < kSeg; ++i) {
      const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
      const float rx = r_lens * 1.12f;
      const float ry = r_lens * (tortoiseshell_thick ? 0.88f : 0.94f);
      const float dz = -0.0022f * h_scale * std::pow(std::cos(a), 2.0f);
      ring.push_back({ctr.x + std::cos(a) * rx, ctr.y + std::sin(a) * ry, ctr.z + dz});
    }
    emit_tube(dst, ring, r_rim, r_rim * 0.85f, 8, true, frame_mat, 4u, 0.88f);

    // True curved optical meniscus eyeglass lens (`GearOpticalLens` 196, rendered transparently in Pass 2T)
    {
      constexpr int kLR = 3;
      const uint32_t l_ctr = static_cast<uint32_t>(dst.positions.size() / 3u);
      const float rx = r_lens * 1.05f;
      const float ry = r_lens * (tortoiseshell_thick ? 0.82f : 0.88f);
      const float bulge = 0.0024f * h_scale;
      push_vert(dst, {ctr.x, ctr.y, ctr.z + bulge}, {0.0f, 0.0f, 1.0f},
                static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.98f);
      for (int ir = 1; ir <= kLR; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kLR);
        for (int i = 0; i < kSeg; ++i) {
          const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
          const float ca = std::cos(a), sa = std::sin(a);
          const float dz = bulge * (1.0f - fr * fr) - 0.0020f * h_scale * fr * fr * ca * ca;
          const V3 p{ctr.x + ca * rx * fr, ctr.y + sa * ry * fr, ctr.z + dz};
          const V3 nl = norm3({ca * 0.14f * fr, sa * 0.14f * fr, 1.0f});
          push_vert(dst, p, nl, static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.96f);
        }
      }
      for (int i = 0; i < kSeg; ++i) {
        dst.indices.push_back(l_ctr);
        dst.indices.push_back(l_ctr + 1u + static_cast<uint32_t>(i));
        dst.indices.push_back(l_ctr + 1u + static_cast<uint32_t>((i + 1) % kSeg));
      }
      for (int ir = 0; ir + 1 < kLR; ++ir) {
        const uint32_t r0 = l_ctr + 1u + static_cast<uint32_t>(ir * kSeg);
        const uint32_t r1 = r0 + static_cast<uint32_t>(kSeg);
        for (int i = 0; i < kSeg; ++i) {
          const uint32_t sn = static_cast<uint32_t>((i + 1) % kSeg);
          dst.indices.push_back(r0 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + sn);
          dst.indices.push_back(r0 + static_cast<uint32_t>(i));
          dst.indices.push_back(r1 + sn);
          dst.indices.push_back(r0 + sn);
        }
      }
    }

    // Temple arm sweeping cleanly over the superior otobasion crease ABOVE the ear helix (ZERO ear cartilage clip!)
    const V3 t0{ctr.x + sx * r_lens * 1.12f, ey + 0.004f * h_scale, z_plane - 0.001f * h_scale};
    const V3 t1{sx * 0.075f * h_scale, ey + 0.012f * h_scale, z_plane - 0.054f * h_scale};
    const V3 t2{sx * 0.074f * h_scale, ey + 0.017f * h_scale, z_plane - 0.104f * h_scale};
    const V3 t3{sx * 0.072f * h_scale, ey - 0.010f * h_scale, z_plane - 0.126f * h_scale};
    emit_tube(dst, {t0, t1, t2, t3}, r_rim * 0.82f, r_rim * 0.95f, 6, false, frame_mat, 4u, 0.84f, true);

    if (include_neck_cord) {
      std::vector<V3> cord;
      cord.push_back(t2);
      cord.push_back({sx * 0.068f * h_scale, ey - 0.065f * h_scale, z_plane - 0.090f * h_scale});
      cord.push_back({sx * 0.058f * h_scale, ey - 0.135f * h_scale, z_plane - 0.072f * h_scale});
      emit_tube(dst, cord, 0.0011f * h_scale, 0.0011f * h_scale, 5, false,
                static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.78f);
    }
  }

  std::vector<V3> bridge;
  for (int i = 0; i <= 8; ++i) {
    const float u = static_cast<float>(i) / 8.0f;
    const float x = (-ex + r_lens * 1.05f) + u * (2.0f * (ex - r_lens * 1.05f));
    const float arch = std::sin(u * kPi) * 0.0042f * h_scale;
    bridge.push_back({x, ey + 0.0025f * h_scale + arch, z_plane + 0.0015f * h_scale});
  }
  emit_tube(dst, bridge, r_rim * 0.9f, r_rim * 0.9f, 6, false, frame_mat, 4u, 0.88f);
}

// ============================================================================================
// Stage 4.17 Clothing 2.0: 2D Gravity-Curtain Drapery + Tailored Collars/Hoods/Cuffs/Pockets!
// ============================================================================================

struct SkinSubstrate {
  std::vector<V3> pos;
  std::vector<V3> nrm;
  std::vector<uint8_t> jid_a;
  std::vector<uint8_t> jid_b;
  std::vector<float> jw_a;
  std::vector<uint8_t> is_torso;  // 1=Torso, 0=Limbs
  std::vector<uint32_t> tris;
};

struct NeckAnchor {
  float cx = 0.0f;
  float cz = -0.012f;
  float rx = 0.068f;
  float rz = 0.066f;
  float y_base = 1.442f;
};

NeckAnchor measure_neck_anchor(const SkinSubstrate& sub, float h_scale) {
  NeckAnchor na{};
  na.cx = 0.0f;
  na.cz = -0.012f * h_scale;
  na.rx = 0.068f * h_scale;
  na.rz = 0.066f * h_scale;
  na.y_base = 1.442f * h_scale;

  float z_sum = 0.0f;
  size_t cnt = 0u;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float axh = std::fabs(sub.pos[i].x) / h_scale;
    if (yh >= 1.445f && yh <= 1.505f && axh < 0.095f) {
      z_sum += sub.pos[i].z;
      ++cnt;
    }
  }
  if (cnt < 12u) return na;
  const float cz = z_sum / static_cast<float>(cnt);
  float max_rx = 0.0f, max_rz = 0.0f;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float axh = std::fabs(sub.pos[i].x) / h_scale;
    if (yh >= 1.445f && yh <= 1.500f && axh < 0.095f) {
      max_rx = std::max(max_rx, std::fabs(sub.pos[i].x));
      max_rz = std::max(max_rz, std::fabs(sub.pos[i].z - cz));
    }
  }
  na.cz = clampf(cz, -0.048f * h_scale, 0.032f * h_scale);
  na.rx = clampf(max_rx, 0.056f * h_scale, 0.088f * h_scale);
  na.rz = clampf(max_rz, 0.056f * h_scale, 0.086f * h_scale);
  return na;
}

/// Samples actual anterior Z of a live built garment mesh around `(x, y)` so pockets, pouches,
/// badges, buttons, belts, stethoscopes & straps mount 100% flush with ZERO floating or clipping!
float sample_garment_front_z(const ProceduralBoneMesh& mesh, float x, float y, float h_scale, float fallback_z) {
  const size_t nv = mesh.positions.size() / 3u;
  float best_z = -1e9f;
  const float rx = 0.032f * h_scale;
  const float ry = 0.028f * h_scale;
  for (size_t i = 0; i < nv; ++i) {
    const float px = mesh.positions[i * 3u];
    const float py = mesh.positions[i * 3u + 1u];
    const float pz = mesh.positions[i * 3u + 2u];
    if (pz > 0.02f * h_scale && std::fabs(px - x) <= rx && std::fabs(py - y) <= ry) {
      best_z = std::max(best_z, pz);
    }
  }
  return (best_z > -1e8f) ? best_z : fallback_z;
}

SkinSubstrate merge_skin_substrate(const ProceduralSkeleton& skel) {
  SkinSubstrate sub{};
  std::unordered_map<int64_t, uint32_t> welded_idx;
  welded_idx.reserve(16000u);
  // Estimate standing height so medial Left-Leg (`x >= 0`) and Right-Leg (`x < 0`) vertices below the perineum
  // (`y < 0.85 * h_est`) NEVER weld across the sagittal midline (`x = 0`), preventing cross-leg stretched curtains
  // and medial shin poke-through during contrapposto, walking & running poses!
  float h_ymin = 1e9f, h_ymax = -1e9f;
  for (const auto& p : skel.parts) {
    if (p.name != "Skin_IntegumentTorso" && p.name != "Skin_IntegumentLimbs") continue;
    for (size_t i = 1u; i < p.positions.size(); i += 3u) {
      h_ymin = std::min(h_ymin, p.positions[i]);
      h_ymax = std::max(h_ymax, p.positions[i]);
    }
  }
  const float h_est_w = (h_ymax > h_ymin + 0.5f) ? ((h_ymax - h_ymin) / 0.88f) : 1.72f;
  auto quant_weld = [&](const V3& p, uint8_t jid) -> int64_t {
    const int64_t ix = static_cast<int64_t>(std::llround(p.x * 600.0f)) + 100000;
    const int64_t iy = static_cast<int64_t>(std::llround(p.y * 600.0f)) + 100000;
    const int64_t iz = static_cast<int64_t>(std::llround(p.z * 600.0f)) + 100000;
    int64_t side_salt = 0;
    if (p.y < 0.855f * h_est_w) {
      if (jid == 14u || jid == 16u || jid == 18u) side_salt = 1;
      else if (jid == 15u || jid == 17u || jid == 19u) side_salt = 2;
      else side_salt = (p.x >= 0.0f) ? 1 : 2;
    }
    return ((side_salt & 0x3LL) << 60) | ((ix & 0xFFFFFLL) << 40) | ((iy & 0xFFFFFLL) << 20) | (iz & 0xFFFFFLL);
  };
  auto append = [&](const ProceduralBoneMesh* m, uint8_t tor_flag) {
    if (!m || m->positions.empty() || m->indices.empty()) return;
    const size_t nv = m->positions.size() / 3u;
    std::vector<uint32_t> local_map(nv, 0u);
    for (size_t i = 0; i < nv; ++i) {
      const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
      const V3 n = (m->normals.size() == m->positions.size())
                       ? norm3({m->normals[i * 3u], m->normals[i * 3u + 1u], m->normals[i * 3u + 2u]})
                       : V3{0.0f, 1.0f, 0.0f};
      const uint8_t jid_i = (i < m->vertex_joint_id.size()) ? m->vertex_joint_id[i] : 2u;
      const int64_t key = quant_weld(p, jid_i);
      auto it = welded_idx.find(key);
      if (it != welded_idx.end()) {
        const uint32_t dst_i = it->second;
        sub.nrm[dst_i] = sub.nrm[dst_i] + n;
        local_map[i] = dst_i;
      } else {
        const uint32_t dst_i = static_cast<uint32_t>(sub.pos.size());
        welded_idx.emplace(key, dst_i);
        sub.pos.push_back(p);
        sub.nrm.push_back(n);
        sub.jid_a.push_back(i < m->vertex_joint_id.size() ? m->vertex_joint_id[i] : 2u);
        sub.jid_b.push_back(i < m->vertex_joint_id_b.size() ? m->vertex_joint_id_b[i] : 2u);
        sub.jw_a.push_back(i < m->vertex_joint_w_a.size() ? m->vertex_joint_w_a[i] : 1.0f);
        sub.is_torso.push_back(tor_flag);
        local_map[i] = dst_i;
      }
    }
    for (size_t t = 0; t + 2u < m->indices.size(); t += 3u) {
      const uint32_t a = local_map[m->indices[t]];
      const uint32_t b = local_map[m->indices[t + 1u]];
      const uint32_t c = local_map[m->indices[t + 2u]];
      if (a == b || b == c || c == a) continue;
      sub.tris.push_back(a);
      sub.tris.push_back(b);
      sub.tris.push_back(c);
    }
  };
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_IntegumentTorso") append(&p, 1u);
    else if (p.name == "Skin_IntegumentLimbs") append(&p, 0u);
  }
  for (auto& n : sub.nrm) n = norm3(n);

  // Smooth garment under-substrate: erases protruding nipple/areola bumps & navel dimples
  // so tailored shirts, scrubs, coats & vests NEVER print twin nipple dents onto woven fabric!
  {
    const size_t snv = sub.pos.size();
    std::vector<std::vector<uint32_t>> s_adj(snv);
    for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
      s_adj[a].push_back(b); s_adj[a].push_back(c);
      s_adj[b].push_back(a); s_adj[b].push_back(c);
      s_adj[c].push_back(a); s_adj[c].push_back(b);
    }
    float ymin_s = 1e9f, ymax_s = -1e9f;
    for (const auto& p : sub.pos) { ymin_s = std::min(ymin_s, p.y); ymax_s = std::max(ymax_s, p.y); }
    const float h_est = std::max(0.8f, (ymax_s - ymin_s) / 0.88f);
    for (int it = 0; it < 18; ++it) {
      const float lam = (it < 12) ? 0.44f : (((it & 1) == 0) ? 0.44f : -0.43f);
      auto nxt = sub.pos;
      for (size_t i = 0; i < snv; ++i) {
        if (sub.is_torso[i] == 0u || s_adj[i].empty()) continue;
        const float yh = sub.pos[i].y / h_est;
        if (yh < 0.88f || yh > 1.42f || sub.pos[i].z < 0.01f) continue;
        if (it < 12 && (yh < 1.10f || yh > 1.38f || std::fabs(sub.pos[i].x) > 0.170f * h_est)) continue;
        V3 avg{};
        for (uint32_t nb : s_adj[i]) avg = avg + sub.pos[nb];
        avg = avg * (1.0f / static_cast<float>(s_adj[i].size()));
        nxt[i] = sub.pos[i] + (avg - sub.pos[i]) * lam;
      }
      sub.pos.swap(nxt);
    }
    std::vector<V3> n_acc(snv, {0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
      const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
      const V3 fn = cross3(sub.pos[b] - sub.pos[a], sub.pos[c] - sub.pos[a]);
      n_acc[a] = n_acc[a] + fn; n_acc[b] = n_acc[b] + fn; n_acc[c] = n_acc[c] + fn;
    }
    for (size_t i = 0; i < snv; ++i) {
      if (len3(n_acc[i]) > 1e-7f) sub.nrm[i] = norm3(n_acc[i]);
    }
  }
  return sub;
}

enum class CollarStyle : uint8_t {
  None = 0u,
  RibbedCrewNeck = 1u,
  StandingStormCollar = 2u,
  TurnedDownShirtCollar = 3u,
  DrapedHoodieHood = 4u,
  DrapedShawlCollar = 5u,
};

struct GarmentSpec {
  float y_bottom_h = 0.90f;      // Hem height in normalized (y / h_scale) meters
  float y_top_h = 1.46f;         // Collar/shoulder top height
  float sleeve_min_y_h = 0.85f;  // Lowest sleeve height (0.85 long, 1.04 rolled, 1.24 short, 2.0 sleeveless!)
  bool is_lower_garment = false; // Trousers/jeans mode
  bool open_front = false;       // Open jacket/coat/cardigan/vest with split anterior lapels
  float front_gap_m = 0.042f;    // Half-gap between left & right lapels on open front
  bool v_neck = false;           // V-neck scrub or waistcoat cut
  float v_neck_depth_m = 0.055f;
  float offset_m = 0.008f;       // Minimum radial fabric clearance above live skin
  float sleeve_ease_m = 0.006f;  // Extra radial sleeve ease (relaxed woven jacket/flannel/parka sleeves!)
  float chest_bridge_01 = 0.78f; // 0=form-fitting, 1=flat coat/apron/vest gravity curtain across bust/sternum!
  float hang_stiffness = 0.992f; // Per-bin downward gravity curtain persistence (0.975 tee -> 0.998 rigid coat/apron!)
  float waist_flare_m = 0.015f;  // Natural gravity flare below ribcage/hips
  float hem_flare_m = 0.018f;    // Skirt/coat hem looseness
  float fold_amp_m = 0.0030f;    // Organic 3D gravity + joint crease fold amplitude
  int smooth_iters = 6;
  uint8_t primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
  uint8_t sleeve_mat = 0u;       // Optional distinct sleeve material
  float sleeve_split_y_h = 0.0f;
  bool apron_bib_cut = false;    // Anna Hartmann Tafel front canvas apron bib + waist wrap
  bool arm_only_sleeves = false; // Hannah Moeller dark-olive long thermal under-sleeves!
  bool rolled_cuff_ring = false; // Thick folded 3D rolled cuff band at sleeve hem (Artjom, Marek!)
  bool emit_cuff_band = true;    // Sculpted finished cuff ring on all sleeves
  bool emit_lapel_buttons = false;
  uint8_t button_mat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  CollarStyle collar_style = CollarStyle::None;
  float collar_height_m = 0.046f;
  float collar_clearance_m = 0.012f;
  uint8_t collar_mat = 0u;
  bool hood_drawstrings = false;
};

/// Builds tailored double-walled 3D collars, turned-down jacket/shirt lapels, standing storm collars,
/// draped 3D hoodie hoods w/ drawstrings, and chunky ribbed shawl collars locked to the live neck!
void emit_tailored_collar(
    ProceduralBoneMesh& dst,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  if (gs.collar_style == CollarStyle::None) return;
  const uint8_t cmat = (gs.collar_mat != 0u) ? gs.collar_mat : gs.primary_mat;
  const float rx0 = na.rx + gs.collar_clearance_m * h_scale;
  const float rz0 = na.rz + gs.collar_clearance_m * h_scale;
  const float y0 = na.y_base - 0.006f * h_scale;

  if (gs.collar_style == CollarStyle::RibbedCrewNeck) {
    // Thick rounded ribbed crew-neck collar hugging clavicles cleanly (Lukas sweater, Kemal T-shirt, Jonas knit!)
    constexpr int kS = 36;
    std::vector<V3> ring;
    ring.reserve(kS);
    for (int i = 0; i < kS; ++i) {
      const float ang = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kS);
      const float front_w = std::max(0.0f, std::cos(ang));
      const float dip = -0.022f * h_scale * front_w;
      const float px = na.cx + std::sin(ang) * (rx0 + 0.005f * h_scale);
      const float pz = na.cz + std::cos(ang) * (rz0 + 0.006f * h_scale);
      ring.push_back({px, y0 + 0.012f * h_scale + dip, pz});
    }
    emit_tube(dst, ring, 0.0046f * h_scale, 0.0105f * h_scale, 10, true, cmat, 3u, 0.86f);
    return;
  }

  if (gs.collar_style == CollarStyle::StandingStormCollar) {
    // Solid double-walled standing collar (Leon tall 66 mm anorak collar, Marek quilted vest, Maxim wool gaiter!)
    constexpr int kU = 36;
    constexpr int kV = 7;
    const float h_col = gs.collar_height_m * h_scale;
    const float a_min = gs.open_front ? (0.14f * kPi) : 0.0f;
    const float a_max = gs.open_front ? (1.86f * kPi) : (2.0f * kPi);
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      const float y = y0 + fv * h_col;
      // Subtle natural fabric stand bulge & gentle neck taper at top lip
      const float flare = 1.0f + 0.07f * std::sin(fv * kPi) + (gs.open_front ? 0.08f * fv : 0.03f * fv);
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float ripple = 0.0014f * h_scale * std::sin(ang * 7.0f + fv * 3.0f) * std::sin(fv * kPi);
        const float y_dip = -0.012f * h_scale * std::max(0.0f, ca) * (1.0f - 0.55f * fv);
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx0 * flare + ripple), y + y_dip, na.cz + ca * (rz0 * flare + ripple)};
        nrms[k] = norm3({sa, 0.08f * (fv - 0.4f), ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0052f * h_scale, cmat, 3u, 0.88f, 0.64f, !gs.open_front);
    return;
  }

  if (gs.collar_style == CollarStyle::TurnedDownShirtCollar) {
    // Genuine two-piece folded collar (inner neckband stand + curved top fold + outer pointed Revers flap!)
    // Used for Lukas wool coat, Artjom jacket, Marek flannel, Anna blouse, Doc shirt & overcoat, Maxim & Nico jackets!
    constexpr int kU = 38;
    constexpr int kV = 10;
    const float y_col_base = na.y_base + 0.012f * h_scale;
    const float stand_h = gs.collar_height_m * 0.78f * h_scale;
    const float flap_drop = gs.collar_height_m * 1.05f * h_scale;
    const float flap_flare = gs.collar_height_m * 0.94f * h_scale;
    const float a_min = (gs.open_front ? 0.15f : 0.07f) * kPi;
    const float a_max = (2.0f - (gs.open_front ? 0.15f : 0.07f)) * kPi;
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);  // 0..0.42 inner stand, 0.42..0.60 fold, 0.60..1.0 outer flap!
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        // Pointed anterior collar tips extend cleanly forward & flare visibly over clavicles/coat neckline!
        const float front_tip = smoothstep01(0.32f, 0.94f, ca);
        const float tip_len = 1.0f + 0.38f * front_tip;
        const float y_dip = -0.015f * h_scale * std::max(0.0f, ca);

        float rad_add = 0.0f;
        float dy = 0.0f;
        float ny = 0.0f;
        if (fv <= 0.42f) {
          const float t = fv / 0.42f;
          rad_add = 0.0025f * h_scale * t;
          dy = t * stand_h;
          ny = 0.05f;
        } else if (fv <= 0.60f) {
          const float t = (fv - 0.42f) / 0.18f;
          const float arc = t * kPi;
          rad_add = (0.0025f + 0.0115f * (1.0f - std::cos(arc)) * 0.5f) * h_scale;
          dy = stand_h + 0.0055f * h_scale * std::sin(arc);
          ny = std::sin(arc) * 0.85f;
        } else {
          const float t = (fv - 0.60f) / 0.40f;
          rad_add = 0.014f * h_scale + t * (flap_flare + 0.006f * h_scale * front_tip) * tip_len;
          dy = stand_h - t * flap_drop * tip_len;
          ny = 0.48f - 0.20f * t;
        }
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx0 + rad_add), y_col_base + y_dip + dy, na.cz + ca * (rz0 + rad_add)};
        nrms[k] = norm3({sa, ny, ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0046f * h_scale, cmat, 3u, 0.86f, 0.92f, false);
    return;
  }

  if (gs.collar_style == CollarStyle::DrapedHoodieHood) {
    // Bunched 3D fabric hood resting behind nape & cascading onto shoulders + optional braided drawstrings!
    // Used for Timur Eckhardt's worn black hoodie AND Jonas Schilling's cream sherpa-lined arctic parka!
    constexpr int kU = 36;
    constexpr int kV = 9;
    const float h_fold = gs.collar_height_m * h_scale;
    const float a_min = gs.open_front ? (0.14f * kPi) : (0.04f * kPi);
    const float a_max = gs.open_front ? (1.86f * kPi) : (1.96f * kPi);
    std::vector<V3> pts(static_cast<size_t>((kU + 1) * (kV + 1)));
    std::vector<V3> nrms(pts.size());
    for (int r = 0; r <= kV; ++r) {
      const float fv = static_cast<float>(r) / static_cast<float>(kV);
      for (int c = 0; c <= kU; ++c) {
        const float fu = static_cast<float>(c) / static_cast<float>(kU);
        const float ang = a_min + fu * (a_max - a_min);
        const float sa = std::sin(ang), ca = std::cos(ang);
        const float back_w = smoothstep01(-0.15f, 0.85f, -ca);  // Heavy bunched hood mass behind neck/shoulders!
        // Layered accordion fold billows behind neck
        const float billow = (0.016f + 0.042f * back_w) * h_scale * std::sin(fv * kPi * 0.92f) +
                             0.0045f * h_scale * std::sin(fv * 3.0f * kPi) * (0.4f + 0.6f * back_w);
        const float y_rise = h_fold * (0.65f + 0.45f * back_w) * std::sin(fv * kPi * 0.72f) -
                             0.024f * h_scale * fv * fv * back_w -
                             0.018f * h_scale * std::max(0.0f, ca) * (1.0f - 0.4f * fv);
        const size_t k = static_cast<size_t>(r * (kU + 1) + c);
        pts[k] = {na.cx + sa * (rx0 + 0.008f * h_scale + billow * 0.75f),
                  y0 + y_rise,
                  na.cz + ca * (rz0 + 0.008f * h_scale + billow)};
        nrms[k] = norm3({sa, 0.35f * (1.0f - fv), ca});
      }
    }
    emit_thick_cloth_sheet(dst, pts, nrms, kU, kV, 0.0085f * h_scale, cmat, 3u, 0.86f, 0.82f, false);

    // Optional braided cotton hoodie drawstrings hanging down anterior chest (`#06 Timur`)
    if (gs.hood_drawstrings) {
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> ds;
        for (int k = 0; k <= 10; ++k) {
          const float u = static_cast<float>(k) / 10.0f;
          const float sway = sx * (0.022f + 0.006f * std::sin(u * kPi)) * h_scale;
          const float y = (na.y_base - 0.004f * h_scale) - u * 0.145f * h_scale;
          const float z = na.cz + rz0 + (0.016f + 0.030f * smoothstep01(0.0f, 0.45f, u)) * h_scale;
          ds.push_back({na.cx + sway, y, z});
        }
        emit_tube(dst, ds, 0.0024f * h_scale, 0.0024f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f, true);
      }
    }
    return;
  }

  if (gs.collar_style == CollarStyle::DrapedShawlCollar) {
    // Chunky rolled ribbed knit shawl collar cascading down open cardigan front (`#05 Anna Hartmann`)!
    std::vector<V3> spine;
    std::vector<float> rx_v, ry_v;
    constexpr int kN = 32;
    for (int i = 0; i <= kN; ++i) {
      const float u = static_cast<float>(i) / static_cast<float>(kN);  // 0 = left waist -> 0.5 = nape -> 1.0 = right waist
      const float s = (u - 0.5f) * 2.0f;  // -1 .. +1
      const float as = std::fabs(s);
      if (as < 0.35f) {
        // Wrap around posterior nape & clavicles
        const float ang = kPi + (s / 0.35f) * (0.78f * kPi);
        spine.push_back({na.cx + std::sin(ang) * (rx0 + 0.014f * h_scale),
                         y0 + 0.016f * h_scale * (1.0f - as / 0.35f),
                         na.cz + std::cos(ang) * (rz0 + 0.014f * h_scale)});
        rx_v.push_back(0.011f * h_scale);
        ry_v.push_back(0.022f * h_scale);
      } else {
        const float t = (as - 0.35f) / 0.65f;  // 0 clavicle -> 1 hip hem
        const float sgn = (s >= 0.0f) ? 1.0f : -1.0f;
        const float x = sgn * (gs.front_gap_m + 0.010f + 0.014f * std::sin(t * kPi)) * h_scale;
        const float y = (y0 - 0.005f * h_scale) - t * (y0 - gs.y_bottom_h * h_scale);
        const float z = (na.cz + rz0 + 0.048f * h_scale) + 0.032f * h_scale * std::sin(t * kPi);
        spine.push_back({x, y, z});
        rx_v.push_back(0.010f * h_scale);
        ry_v.push_back((0.020f - 0.005f * t) * h_scale);
      }
    }
    emit_tube_var(dst, spine, rx_v, ry_v, 10, false, cmat, 2u, 0.88f, true);
  }
}

void append_draped_garment(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const NeckAnchor& na,
    const GarmentSpec& gs,
    float h_scale) {
  const size_t snv = sub.pos.size();
  if (snv == 0u || sub.tris.empty()) return;

  // Exact joint-based arm/leg classifier: NEVER misclassifies wide female hips (`y=0.73..0.85, |x|>0.145`) as arms!
  auto is_arm_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 8u && j <= 13u) return true;   // UpperArmL/R, ForearmL/R, HandL/R
    if (j >= 14u && j <= 19u) return false; // ThighL/R, LowerLegL/R, FootL/R
    const float yh = sub.pos[si].y / h_scale;
    const float axh = std::fabs(sub.pos[si].x) / h_scale;
    return (sub.is_torso[si] == 0u && yh > 0.94f && axh > 0.145f);
  };
  auto is_leg_vert = [&](size_t si) -> bool {
    const uint8_t j = sub.jid_a[si];
    if (j >= 14u && j <= 19u) return true;
    return (sub.is_torso[si] == 0u && (sub.pos[si].y / h_scale) <= 0.88f);
  };

  // ============================================================================================
  // Stage 4.17 2D `(X, Y)` Anterior & Posterior Gravity-Curtain Envelope!
  // Eliminates 100% of female inframammary breast shrink-wrapping (Anna, Hannah) AND male
  // pectoral/navel vacuum imprints so woven shirts, scrubs, aprons, vests & coats hang naturally!
  // ============================================================================================
  constexpr int kXB = 24;
  constexpr int kYB = 44;
  constexpr float kXSpan = 0.24f;  // [-0.24, +0.24] * h_scale
  constexpr float kYMin = 0.62f;
  constexpr float kYMax = 1.48f;
  std::array<float, kXB * kYB> ant_z{};
  std::array<float, kXB * kYB> post_z{};
  ant_z.fill(-1e5f);
  post_z.fill(1e5f);

  auto x_to_bin = [&](float x) -> int {
    return std::clamp(static_cast<int>(((x / h_scale) + kXSpan) / (2.0f * kXSpan) * static_cast<float>(kXB)), 0, kXB - 1);
  };
  auto y_to_bin = [&](float y) -> int {
    return std::clamp(static_cast<int>(((y / h_scale) - kYMin) / (kYMax - kYMin) * static_cast<float>(kYB)), 0, kYB - 1);
  };

  for (size_t i = 0; i < snv; ++i) {
    if (is_arm_vert(i)) continue;
    const float yh = sub.pos[i].y / h_scale;
    const float xh = sub.pos[i].x / h_scale;
    if (yh < kYMin || yh > kYMax || std::fabs(xh) > kXSpan) continue;
    const int ix = x_to_bin(sub.pos[i].x);
    const int iy = y_to_bin(sub.pos[i].y);
    const size_t idx = static_cast<size_t>(iy * kXB + ix);
    if (sub.pos[i].z >= 0.0f) ant_z[idx] = std::max(ant_z[idx], sub.pos[i].z);
    if (sub.pos[i].z <= 0.0f) post_z[idx] = std::min(post_z[idx], sub.pos[i].z);
  }
  // Fill sparse bins from neighbors along Y then X
  for (int pass = 0; pass < 3; ++pass) {
    auto na_z = ant_z;
    auto np_z = post_z;
    for (int iy = 0; iy < kYB; ++iy) {
      for (int ix = 0; ix < kXB; ++ix) {
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (ant_z[idx] < -1e4f) {
          float s = 0.0f; int c = 0;
          if (iy > 0 && ant_z[idx - kXB] > -1e4f) { s += ant_z[idx - kXB]; ++c; }
          if (iy + 1 < kYB && ant_z[idx + kXB] > -1e4f) { s += ant_z[idx + kXB]; ++c; }
          if (ix > 0 && ant_z[idx - 1] > -1e4f) { s += ant_z[idx - 1]; ++c; }
          if (ix + 1 < kXB && ant_z[idx + 1] > -1e4f) { s += ant_z[idx + 1]; ++c; }
          if (c > 0) na_z[idx] = s / static_cast<float>(c);
        }
        if (post_z[idx] > 1e4f) {
          float s = 0.0f; int c = 0;
          if (iy > 0 && post_z[idx - kXB] < 1e4f) { s += post_z[idx - kXB]; ++c; }
          if (iy + 1 < kYB && post_z[idx + kXB] < 1e4f) { s += post_z[idx + kXB]; ++c; }
          if (ix > 0 && post_z[idx - 1] < 1e4f) { s += post_z[idx - 1]; ++c; }
          if (ix + 1 < kXB && post_z[idx + 1] < 1e4f) { s += post_z[idx + 1]; ++c; }
          if (c > 0) np_z[idx] = s / static_cast<float>(c);
        }
      }
    }
    ant_z = na_z;
    post_z = np_z;
  }

  // Step 1: Bridge inter-mammary / sternal cleavage concavity horizontally between left & right bust apices!
  std::array<float, kXB * kYB> curtain_ant = ant_z;
  std::array<float, kXB * kYB> curtain_post = post_z;
  for (int iy = 0; iy < kYB; ++iy) {
    const float yh = kYMin + (static_cast<float>(iy) + 0.5f) / static_cast<float>(kYB) * (kYMax - kYMin);
    if (yh < 1.06f || yh > 1.40f) continue;
    float row_peak = -1e5f;
    for (int ix = 0; ix < kXB; ++ix) {
      const float xh = -kXSpan + (static_cast<float>(ix) + 0.5f) / static_cast<float>(kXB) * (2.0f * kXSpan);
      if (std::fabs(xh) < 0.135f) {
        row_peak = std::max(row_peak, ant_z[static_cast<size_t>(iy * kXB + ix)]);
      }
    }
    if (row_peak > 0.02f * h_scale) {
      for (int ix = 0; ix < kXB; ++ix) {
        const float xh = -kXSpan + (static_cast<float>(ix) + 0.5f) / static_cast<float>(kXB) * (2.0f * kXSpan);
        const float bw = 1.0f - smoothstep01(0.055f, 0.145f, std::fabs(xh));
        const size_t idx = static_cast<size_t>(iy * kXB + ix);
        if (curtain_ant[idx] > -1e4f && row_peak > curtain_ant[idx]) {
          curtain_ant[idx] += (row_peak - curtain_ant[idx]) * bw * gs.chest_bridge_01;
        }
      }
    }
  }
  // Step 2: Vertical gravity-curtain cascade from bust/chest apex DOWN to hem across every column `ix`!
  for (int iy = kYB - 2; iy >= 0; --iy) {
    const float yh = kYMin + (static_cast<float>(iy) + 0.5f) / static_cast<float>(kYB) * (kYMax - kYMin);
    if (yh > 1.33f) continue;
    for (int ix = 0; ix < kXB; ++ix) {
      const float xh = -kXSpan + (static_cast<float>(ix) + 0.5f) / static_cast<float>(kXB) * (2.0f * kXSpan);
      if (std::fabs(xh) > 0.175f) continue;
      const size_t idx = static_cast<size_t>(iy * kXB + ix);
      const size_t above = static_cast<size_t>((iy + 1) * kXB + ix);
      if (curtain_ant[above] > 0.02f * h_scale) {
        curtain_ant[idx] = std::max(curtain_ant[idx], curtain_ant[above] * gs.hang_stiffness);
      }
      // Posterior drape across lumbar lordosis hollow (down from scapulae!)
      if (curtain_post[above] < -0.02f * h_scale && yh > 0.92f) {
        curtain_post[idx] = std::min(curtain_post[idx], curtain_post[above] * (0.985f + 0.012f * gs.chest_bridge_01));
      }
    }
  }

  auto keep_vertex = [&](size_t i) -> bool {
    const V3& p = sub.pos[i];
    const float yh = p.y / h_scale;
    const float axh = std::fabs(p.x) / h_scale;
    const float zh = p.z / h_scale;
    const bool is_arm = is_arm_vert(i);
    const bool is_leg = is_leg_vert(i);

    if (gs.is_lower_garment) {
      if (is_arm) return false;
      if (yh > gs.y_top_h || yh < gs.y_bottom_h) return false;
      return true;
    }

    if (gs.arm_only_sleeves) {
      if (!is_arm) return false;
      return (yh >= gs.sleeve_min_y_h && yh <= 1.35f);
    }

    if (gs.apron_bib_cut) {
      if (is_arm) return false;
      if (yh < gs.y_bottom_h || yh > 1.36f) return false;
      if (yh > 1.03f) {
        return (zh > 0.015f && axh < 0.132f);
      }
      return (zh > -0.095f);
    }

    if (is_arm) {
      if (yh < gs.sleeve_min_y_h || yh > gs.y_top_h) return false;
      return true;
    }
    if (is_leg && gs.y_bottom_h > 0.82f) return false;
    if (yh < gs.y_bottom_h || yh > gs.y_top_h) return false;

    const float neck_cut_y = (zh > 0.0f)
                                 ? (1.445f - (gs.v_neck ? gs.v_neck_depth_m * (1.0f - clamp01(axh / 0.088f))
                                                        : 0.018f * (1.0f - clamp01(axh / 0.075f))))
                                 : 1.485f;
    if (yh > neck_cut_y && axh < 0.088f) return false;

    if (gs.open_front && zh > 0.02f) {
      const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh));
      if (axh < gap_h) return false;
    }
    return true;
  };

  std::vector<uint8_t> v_keep(snv, 0u);
  for (size_t i = 0; i < snv; ++i) v_keep[i] = keep_vertex(i) ? 1u : 0u;

  std::vector<int32_t> remap(snv, -1);
  std::vector<uint32_t> src_ids;
  std::vector<uint32_t> local_tris;
  auto is_left_leg_j = [](uint8_t j) -> bool { return j == 14u || j == 16u || j == 18u; };
  auto is_right_leg_j = [](uint8_t j) -> bool { return j == 15u || j == 17u || j == 19u; };
  for (size_t t = 0; t + 2u < sub.tris.size(); t += 3u) {
    const uint32_t a = sub.tris[t], b = sub.tris[t + 1u], c = sub.tris[t + 2u];
    if (!v_keep[a] || !v_keep[b] || !v_keep[c]) continue;
    // Stage 4.28 Guarantee ZERO cross-leg bridging triangles below the crotch (`y < 0.80 * h_scale`)!
    if (gs.is_lower_garment) {
      const float y_avg = (sub.pos[a].y + sub.pos[b].y + sub.pos[c].y) / (3.0f * h_scale);
      if (y_avg < 0.805f) {
        const bool any_l = is_left_leg_j(sub.jid_a[a]) || is_left_leg_j(sub.jid_a[b]) || is_left_leg_j(sub.jid_a[c]);
        const bool any_r = is_right_leg_j(sub.jid_a[a]) || is_right_leg_j(sub.jid_a[b]) || is_right_leg_j(sub.jid_a[c]);
        if (any_l && any_r) continue;
      }
    }
    auto add_v = [&](uint32_t si) -> uint32_t {
      if (remap[si] >= 0) return static_cast<uint32_t>(remap[si]);
      const uint32_t ni = static_cast<uint32_t>(src_ids.size());
      remap[si] = static_cast<int32_t>(ni);
      src_ids.push_back(si);
      return ni;
    };
    local_tris.push_back(add_v(a));
    local_tris.push_back(add_v(b));
    local_tris.push_back(add_v(c));
  }
  const size_t lnv = src_ids.size();
  if (lnv < 24u || local_tris.empty()) return;

  // Initial draped displacement over live skin with 2D gravity curtain + sleeve ease + joint creases!
  std::vector<V3> base_p(lnv), base_n(lnv), cur_p(lnv);
  std::vector<float> crease_ao(lnv, 0.0f);
  for (size_t li = 0; li < lnv; ++li) {
    const uint32_t si = src_ids[li];
    const V3 p0 = sub.pos[si];
    const V3 n0 = sub.nrm[si];
    base_p[li] = p0;
    base_n[li] = n0;

    const float yh = p0.y / h_scale;
    const float axh = std::fabs(p0.x) / h_scale;
    const float zh = p0.z / h_scale;
    const bool is_arm = is_arm_vert(si);

    // Prevent inframammary downward-pointing normal from tucking cloth under breasts!
    V3 push_n = n0;
    if (!gs.is_lower_garment && !is_arm && yh > 1.06f && yh < 1.32f && zh > 0.02f && n0.y < -0.15f) {
      const float inf_w = smoothstep01(-0.15f, -0.60f, n0.y);
      push_n = norm3({n0.x, n0.y * (1.0f - 0.92f * inf_w), std::max(n0.z, 0.45f * inf_w)});
    }

    float off = gs.offset_m * h_scale;
    if (!gs.is_lower_garment && !is_arm) {
      // Tailored shoulder slope: trims bulky superior trapezius/shoulder cap inflation by -38% for sleek proportions!
      const float sh_cap = smoothstep01(1.28f, 1.44f, yh) * smoothstep01(0.18f, 0.82f, n0.y);
      off *= (1.0f - 0.38f * sh_cap);
      const float waist_w = std::exp(-std::pow((yh - 1.03f) / 0.11f, 2.0f));
      const float hem_w = 1.0f - smoothstep01(gs.y_bottom_h, gs.y_bottom_h + 0.18f, yh);
      off += (gs.waist_flare_m * waist_w + gs.hem_flare_m * hem_w) * h_scale;
    } else if (is_arm) {
      // Stage 4.35 Tailored Deltoid-Seam Shoulder Cap: trims bulky upper-arm/shoulder cap inflation (-42%)
      // while preserving natural relaxed elbow/forearm sleeve ease & crisp wrist cuff!
      const float cuff_taper = smoothstep01(gs.sleeve_min_y_h, gs.sleeve_min_y_h + 0.10f, yh);
      const float cap_w = smoothstep01(1.24f, 1.43f, yh);
      const float cap_taper = 1.0f - 0.72f * cap_w;
      off *= (1.0f - 0.42f * cap_w);
      off += gs.sleeve_ease_m * (0.42f + 0.58f * cuff_taper) * cap_taper * h_scale;
    } else if (gs.is_lower_garment) {
      const float leg_w = 1.0f - smoothstep01(0.18f, 0.78f, yh);
      // Generous knee/shin + medial inner-thigh ease prevents skin poke-through during contrapposto hip adduction!
      const float knee_shin = smoothstep01(0.14f, 0.28f, yh) * (1.0f - smoothstep01(0.56f, 0.74f, yh));
      const float is_medial_leg = smoothstep01(0.40f, 0.56f, yh) * (1.0f - smoothstep01(0.76f, 0.86f, yh)) *
                                  clamp01(-(p0.x >= 0.0f ? 1.0f : -1.0f) * n0.x);
      off += (0.0102f + 0.0110f * leg_w + 0.0042f * knee_shin + 0.0072f * is_medial_leg) * h_scale;
    }

    V3 q = p0 + push_n * off;

    // Apply 2D anterior & posterior gravity-curtain envelope cleanly!
    if (!gs.is_lower_garment && !is_arm && gs.chest_bridge_01 > 0.05f &&
        yh >= std::max(kYMin, gs.y_bottom_h) && yh <= 1.40f && axh < 0.185f) {
      const int ix = x_to_bin(p0.x);
      const int iy = y_to_bin(p0.y);
      const size_t idx = static_cast<size_t>(iy * kXB + ix);
      const float lat_w = 1.0f - smoothstep01(0.115f, 0.185f, axh);
      if (zh > 0.01f && curtain_ant[idx] > 0.02f * h_scale) {
        const float z_target = curtain_ant[idx] + off;
        if (z_target > q.z) {
          q.z += (z_target - q.z) * std::max(0.86f, gs.chest_bridge_01) * lat_w;
        }
      } else if (zh < -0.01f && curtain_post[idx] < -0.02f * h_scale && yh > 0.90f) {
        const float z_target = curtain_post[idx] - off;
        if (z_target < q.z) {
          q.z += (z_target - q.z) * (0.72f * gs.chest_bridge_01) * lat_w;
        }
      }
    }

    // Bridge crotch/perineal groove on trousers so jeans & cargo pants drape cleanly across the fly/inseam!
    if (gs.is_lower_garment && yh > 0.74f && yh < 0.94f && axh < 0.095f) {
      const float g_w = (1.0f - smoothstep01(0.02f, 0.095f, axh)) *
                        smoothstep01(0.74f, 0.82f, yh) * (1.0f - smoothstep01(0.86f, 0.94f, yh));
      q.y -= 0.012f * g_w * h_scale;
      q.z += (zh >= 0.0f ? 0.015f : -0.015f) * g_w * h_scale;
    }

    // Base draped shell stored before Taubin relaxation; Stage 4.35 crisp tension folds are sculpted AFTER
    // Taubin smoothing so elbow, axilla, waist-cinch & knee creases stay razor-sharp instead of smoothed flat!
    cur_p[li] = q;
  }

  // Adjacency + open boundary detection
  std::vector<std::vector<uint32_t>> adj(lnv);
  std::vector<uint64_t> b_edges;
  b_edges.reserve(local_tris.size());
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
    adj[a].push_back(b); adj[a].push_back(c);
    adj[b].push_back(a); adj[b].push_back(c);
    adj[c].push_back(a); adj[c].push_back(b);
    auto pe = [&](uint32_t u, uint32_t v) {
      const uint32_t mn = std::min(u, v), mx = std::max(u, v);
      b_edges.push_back((static_cast<uint64_t>(mn) << 32u) | static_cast<uint64_t>(mx));
    };
    pe(a, b); pe(b, c); pe(c, a);
  }
  std::sort(b_edges.begin(), b_edges.end());
  std::vector<uint8_t> is_open_edge(lnv, 0u);
  std::vector<std::vector<uint32_t>> b_adj(lnv);
  for (size_t e = 0; e < b_edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < b_edges.size() && b_edges[e2] == b_edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t u = static_cast<uint32_t>(b_edges[e] >> 32u);
      const uint32_t v = static_cast<uint32_t>(b_edges[e] & 0xFFFFFFFFu);
      is_open_edge[u] = 1u;
      is_open_edge[v] = 1u;
      b_adj[u].push_back(v);
      b_adj[v].push_back(u);
    }
    e = e2;
  }

  // Analytical Boundary Edge Snapping & Tangential Chain Straightening
  const float min_clr = std::max(0.0044f, gs.offset_m * 0.80f) * h_scale;
  for (size_t li = 0; li < lnv; ++li) {
    if (!is_open_edge[li]) continue;
    const uint32_t si = src_ids[li];
    V3& p = cur_p[li];
    const float yh = p.y / h_scale;
    const float axh = std::fabs(p.x) / h_scale;
    const float zh = p.z / h_scale;
    const bool is_arm = is_arm_vert(si);
    const float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;

    if (gs.is_lower_garment) {
      if (std::fabs(yh - gs.y_top_h) < 0.022f) p.y = gs.y_top_h * h_scale;
      else if (std::fabs(yh - gs.y_bottom_h) < 0.022f) p.y = gs.y_bottom_h * h_scale;
    } else if (gs.arm_only_sleeves) {
      if (std::fabs(yh - gs.sleeve_min_y_h) < 0.024f) p.y = gs.sleeve_min_y_h * h_scale;
    } else if (gs.apron_bib_cut) {
      if (std::fabs(yh - gs.y_bottom_h) < 0.022f) p.y = gs.y_bottom_h * h_scale;
      else if (std::fabs(yh - 1.36f) < 0.022f) p.y = 1.36f * h_scale;
      else if (yh > 1.03f && std::fabs(axh - 0.132f) < 0.024f) p.x = sx * 0.132f * h_scale;
    } else {
      if (is_arm && std::fabs(yh - gs.sleeve_min_y_h) < 0.024f) {
        p.y = gs.sleeve_min_y_h * h_scale;
      } else if (!is_arm && std::fabs(yh - gs.y_bottom_h) < 0.024f) {
        p.y = gs.y_bottom_h * h_scale;
      } else if (!is_arm && gs.open_front && zh > 0.02f && yh < 1.40f && yh > gs.y_bottom_h + 0.014f) {
        const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh));
        if (std::fabs(axh - gap_h) < 0.028f) p.x = sx * gap_h * h_scale;
      } else if (!is_arm && yh > 1.31f && axh < 0.155f) {
        const float neck_cut_y = (zh > 0.0f)
                                     ? (1.445f - (gs.v_neck ? gs.v_neck_depth_m * (1.0f - clamp01(axh / 0.095f))
                                                            : 0.018f * (1.0f - clamp01(axh / 0.088f))))
                                     : 1.485f;
        if (std::fabs(yh - neck_cut_y) < 0.028f) p.y = neck_cut_y * h_scale;
      }
    }
    const float proj = dot3(p - base_p[li], base_n[li]);
    if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
  }
  for (int bit = 0; bit < 14; ++bit) {
    auto nxt = cur_p;
    for (size_t li = 0; li < lnv; ++li) {
      if (!is_open_edge[li] || b_adj[li].size() < 2u) continue;
      V3 bavg{};
      for (uint32_t nb : b_adj[li]) bavg = bavg + cur_p[nb];
      bavg = bavg * (1.0f / static_cast<float>(b_adj[li].size()));
      V3 p = cur_p[li] * 0.44f + bavg * 0.56f;
      const float proj = dot3(p - base_p[li], base_n[li]);
      if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
      nxt[li] = p;
    }
    cur_p.swap(nxt);
  }


  // Volume-preserving Taubin cloth relaxation (preserving 2D gravity curtain + fold geometry!)
  const int eff_iters = std::max(14, gs.smooth_iters * 2);
  for (int it = 0; it < eff_iters; ++it) {
    const float lam = ((it & 1) == 0) ? 0.42f : -0.43f;
    auto nxt = cur_p;
    for (size_t li = 0; li < lnv; ++li) {
      if (adj[li].empty() || is_open_edge[li]) continue;
      V3 avg{};
      for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
      avg = avg * (1.0f / static_cast<float>(adj[li].size()));
      V3 p = cur_p[li] + (avg - cur_p[li]) * lam;
      const float proj = dot3(p - base_p[li], base_n[li]);
      if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
      if (gs.is_lower_garment && base_p[li].y < 0.79f * h_scale) {
        if (base_p[li].x > 0.0f && p.x < 0.0015f * h_scale) p.x = 0.0015f * h_scale;
        if (base_p[li].x < 0.0f && p.x > -0.0015f * h_scale) p.x = -0.0015f * h_scale;
      }
      nxt[li] = p;
    }
    cur_p.swap(nxt);
  }

  // Stage 4.35 Post-Taubin Tailored Tension Folds & Gravity Drapery (preserves crisp Marvelous-style folds
  // instead of blurring them away during Taubin relaxation!):
  //   - Gravitational lower-torso vertical drapery flutes + waist/belt cinch radial pleats
  //   - Deep inner-elbow accordion creases + axillary tension rays + knee/ankle trouser stacking
  //   - Gentle 2-pass normal smoothing with strict skin clearance guard!
  if (gs.fold_amp_m > 1e-5f) {
    for (size_t li = 0; li < lnv; ++li) {
      if (is_open_edge[li]) continue;
      const uint32_t si = src_ids[li];
      const V3& p0 = base_p[li];
      const V3& n0 = base_n[li];
      const float yh = p0.y / h_scale;
      const float axh = std::fabs(p0.x) / h_scale;
      const bool is_arm = is_arm_vert(si);
      const float ang = std::atan2(p0.x, p0.z + 0.001f);

      float fold_disp = 0.0f;
      const float lower_w = (!is_arm && !gs.is_lower_garment)
                                ? (1.0f - smoothstep01(gs.y_bottom_h, gs.y_bottom_h + 0.32f, yh))
                                : 0.32f;
      const float drape_s = 0.58f * std::sin(ang * 7.0f + yh * 8.5f) + 0.42f * std::cos(ang * 13.0f - yh * 13.5f);
      fold_disp += std::max(0.0f, drape_s) * gs.fold_amp_m * (0.60f + 0.95f * lower_w);
      crease_ao[li] += clamp01(-drape_s) * (0.14f + 0.12f * lower_w);

      // Waist/belt cinch vertical tension pleats radiating above & below the belt line (`yh ~ 0.96..1.14`)
      if (!is_arm && !gs.is_lower_garment && yh > 0.94f && yh < 1.18f) {
        const float belt_w = std::exp(-std::pow((yh - 1.03f) / 0.068f, 2.0f));
        const float pleat = 0.5f + 0.5f * std::sin(ang * 19.0f + std::sin(yh * 28.0f) * 0.8f);
        fold_disp += pleat * 0.0032f * belt_w;
        crease_ao[li] += (1.0f - pleat) * 0.22f * belt_w;
      }
      // Sharp inner-elbow gather creases on long/rolled sleeves
      if (is_arm && yh > 1.02f && yh < 1.23f) {
        const float elb_w = std::exp(-std::pow((yh - 1.12f) / 0.058f, 2.0f));
        const float rip = 0.5f + 0.5f * std::sin(yh * 165.0f + axh * 24.0f);
        fold_disp += rip * 0.0046f * elb_w;
        crease_ao[li] += (1.0f - rip) * 0.24f * elb_w;
      }
      // Radiating shoulder/axillary tension folds
      if (!is_arm && !gs.is_lower_garment && yh > 1.22f && yh < 1.41f && axh > 0.095f && axh < 0.215f) {
        const float ax_w = std::exp(-std::pow((yh - 1.32f) / 0.058f, 2.0f)) * smoothstep01(0.095f, 0.155f, axh);
        const float ray = 0.5f + 0.5f * std::sin((yh * 98.0f - axh * 115.0f) * 1.12f);
        fold_disp += ray * 0.0036f * ax_w;
        crease_ao[li] += (1.0f - ray) * 0.22f * ax_w;
      }
      // Horizontal knee & ankle stacking creases on trousers/jeans
      if (gs.is_lower_garment) {
        const float knee_w = std::exp(-std::pow((yh - 0.50f) / 0.058f, 2.0f));
        const float ank_w = std::exp(-std::pow((yh - 0.19f) / 0.054f, 2.0f));
        const float krip = 0.5f + 0.5f * std::sin(yh * 155.0f + ang * 2.2f);
        fold_disp += krip * (0.0042f * knee_w + 0.0048f * ank_w);
        crease_ao[li] += (1.0f - krip) * 0.22f * (knee_w + ank_w);
      }
      cur_p[li] = cur_p[li] + n0 * (fold_disp * h_scale);
    }
    // 2 light passes smooth fold micro-jaggies while retaining crisp macro fold valleys!
    for (int fit = 0; fit < 2; ++fit) {
      auto nxt = cur_p;
      for (size_t li = 0; li < lnv; ++li) {
        if (adj[li].empty() || is_open_edge[li]) continue;
        V3 avg{};
        for (uint32_t nb : adj[li]) avg = avg + cur_p[nb];
        avg = avg * (1.0f / static_cast<float>(adj[li].size()));
        V3 p = cur_p[li] * 0.72f + avg * 0.28f;
        const float proj = dot3(p - base_p[li], base_n[li]);
        if (proj < min_clr) p = p + base_n[li] * (min_clr - proj);
        nxt[li] = p;
      }
      cur_p.swap(nxt);
    }
  }

  // Compute outward cloth normals
  std::vector<V3> n_acc(lnv, {0.0f, 0.0f, 0.0f});
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t a = local_tris[t], b = local_tris[t + 1u], c = local_tris[t + 2u];
    const V3 fn = cross3(cur_p[b] - cur_p[a], cur_p[c] - cur_p[a]);
    n_acc[a] = n_acc[a] + fn;
    n_acc[b] = n_acc[b] + fn;
    n_acc[c] = n_acc[c] + fn;
  }

  const uint32_t dst_vb = static_cast<uint32_t>(dst.positions.size() / 3u);
  for (size_t li = 0; li < lnv; ++li) {
    const uint32_t si = src_ids[li];
    const float yh = base_p[li].y / h_scale;
    const float axh = std::fabs(base_p[li].x) / h_scale;
    const bool is_arm = is_arm_vert(si);

    uint8_t vmat = gs.primary_mat;
    if (gs.sleeve_mat != 0u && is_arm && yh < gs.sleeve_split_y_h) {
      vmat = gs.sleeve_mat;
    }

    const V3 nn = norm3(n_acc[li]);
    dst.positions.push_back(cur_p[li].x);
    dst.positions.push_back(cur_p[li].y);
    dst.positions.push_back(cur_p[li].z);
    dst.normals.push_back(nn.x);
    dst.normals.push_back(nn.y);
    dst.normals.push_back(nn.z);
    dst.vertex_material.push_back(vmat);
    const float under_arm = (yh > 1.18f && yh < 1.35f && axh > 0.115f && axh < 0.215f) ? 0.22f : 0.0f;
    const float collar_ao = (!gs.is_lower_garment && !is_arm && yh > 1.36f && axh < 0.12f) ? 0.12f : 0.0f;
    const float ao = clampf(0.94f - under_arm - collar_ao - crease_ao[li], 0.42f, 0.97f);
    dst.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(std::lround(ao * 255.0f), 96L, 250L)));
    dst.vertex_joint_id.push_back(sub.jid_a[si]);
    dst.vertex_joint_id_b.push_back(sub.jid_b[si]);
    dst.vertex_joint_w_a.push_back(sub.jw_a[si]);
  }
  for (uint32_t idx : local_tris) dst.indices.push_back(dst_vb + idx);

  // Thickened hem/edge flange along every open boundary (zero paper-thin edges!)
  std::vector<uint64_t> edges;
  edges.reserve(local_tris.size());
  for (size_t t = 0; t + 2u < local_tris.size(); t += 3u) {
    const uint32_t tri[3] = {local_tris[t], local_tris[t + 1u], local_tris[t + 2u]};
    for (int e = 0; e < 3; ++e) {
      const uint32_t u = tri[e], v = tri[(e + 1) % 3];
      const uint32_t a = std::min(u, v), b = std::max(u, v);
      edges.push_back((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b));
    }
  }
  std::sort(edges.begin(), edges.end());
  const float rim_in = std::min(0.0062f, gs.offset_m * 0.68f) * h_scale;
  for (size_t e = 0; e < edges.size();) {
    size_t e2 = e + 1u;
    while (e2 < edges.size() && edges[e2] == edges[e]) ++e2;
    if (e2 - e == 1u) {
      const uint32_t a = static_cast<uint32_t>(edges[e] >> 32u);
      const uint32_t b = static_cast<uint32_t>(edges[e] & 0xFFFFFFFFu);
      const V3 pa = cur_p[a], pb = cur_p[b];
      const V3 na_v = norm3(n_acc[a]), nb_v = norm3(n_acc[b]);
      const V3 pa_in = pa - na_v * rim_in;
      const V3 pb_in = pb - nb_v * rim_in;
      const V3 edge_n = norm3(cross3(pb - pa, na_v));
      const uint8_t rmat = dst.vertex_material[dst_vb + a];
      const uint32_t sa = src_ids[a], sb = src_ids[b];
      const uint32_t rv = static_cast<uint32_t>(dst.positions.size() / 3u);
      auto push_hem_v = [&](const V3& pp, uint32_t s_src, float ao_v) {
        push_vert(dst, pp, edge_n, rmat, sub.jid_a[s_src], ao_v);
        dst.vertex_joint_id_b.back() = sub.jid_b[s_src];
        dst.vertex_joint_w_a.back() = sub.jw_a[s_src];
      };
      push_hem_v(pa, sa, 0.78f);
      push_hem_v(pb, sb, 0.78f);
      push_hem_v(pb_in, sb, 0.62f);
      push_hem_v(pa_in, sa, 0.62f);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 1u); dst.indices.push_back(rv + 2u);
      dst.indices.push_back(rv); dst.indices.push_back(rv + 2u); dst.indices.push_back(rv + 3u);
    }
    e = e2;
  }

  // Stage 4.17 Sculpted 3D Sleeve Cuffs / Rolled Forearm Cuffs (locked to actual sleeve boundary!)
  if (!gs.is_lower_garment && !gs.apron_bib_cut && gs.emit_cuff_band && gs.sleeve_min_y_h < 1.32f) {
    for (int side = 0; side < 2; ++side) {
      const float sx = (side == 0) ? 1.0f : -1.0f;
      V3 ctr{};
      size_t ccnt = 0u;
      std::vector<V3> pts_c;
      for (size_t li = 0; li < lnv; ++li) {
        const uint32_t si = src_ids[li];
        if (!is_arm_vert(si)) continue;
        if ((side == 0 && cur_p[li].x < 0.0f) || (side == 1 && cur_p[li].x >= 0.0f)) continue;
        if (std::fabs(cur_p[li].y / h_scale - gs.sleeve_min_y_h) < 0.024f) {
          ctr = ctr + cur_p[li];
          pts_c.push_back(cur_p[li]);
          ++ccnt;
        }
      }
      if (ccnt >= 6u) {
        ctr = ctr * (1.0f / static_cast<float>(ccnt));
        float r_avg = 0.0f;
        for (const auto& pp : pts_c) r_avg += std::hypot(pp.x - ctr.x, pp.z - ctr.z);
        r_avg = std::max(0.036f * h_scale, r_avg / static_cast<float>(ccnt));
        std::vector<V3> cuff_ring;
        constexpr int kCS = 20;
        cuff_ring.reserve(kCS);
        const float r_off = (gs.rolled_cuff_ring ? 0.0042f : 0.0018f) * h_scale;
        for (int s = 0; s < kCS; ++s) {
          const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kCS);
          cuff_ring.push_back({ctr.x + std::cos(a) * (r_avg + r_off),
                               ctr.y + (gs.rolled_cuff_ring ? 0.009f : 0.005f) * h_scale,
                               ctr.z + std::sin(a) * (r_avg + r_off)});
        }
        const uint8_t j_arm = (side == 0) ? 10u : 11u;
        const uint8_t cuff_m = (gs.sleeve_mat != 0u && gs.sleeve_min_y_h < gs.sleeve_split_y_h)
                                   ? gs.sleeve_mat
                                   : gs.primary_mat;
        const float rad_w = (gs.rolled_cuff_ring ? 0.0082f : 0.0042f) * h_scale;
        const float rad_h = (gs.rolled_cuff_ring ? 0.0145f : 0.0110f) * h_scale;
        emit_tube(dst, cuff_ring, rad_w, rad_h, 10, true, cuff_m, j_arm, 0.84f);
        (void)sx;
      }
    }
  }

  // Stage 4.17 Outward-Wound Tailored Folded Lapels (open outerwear) & Front Storm-Zip Placket (closed outerwear)!
  if (!gs.is_lower_garment && !gs.apron_bib_cut && !gs.arm_only_sleeves && gs.offset_m >= 0.014f) {
    constexpr int kLP = 16;
    const float y_lo = std::max(gs.y_bottom_h + 0.015f, 0.72f);
    const float y_hi = 1.430f;
    if (gs.open_front) {
      for (float sx : {-1.0f, 1.0f}) {
        std::vector<V3> lapel;
        std::vector<float> lrx, lry;
        lapel.reserve(static_cast<size_t>(kLP + 1));
        for (int k = 0; k <= kLP; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kLP);
          const float yh = y_lo + (y_hi - y_lo) * u;
          const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, yh));
          const float lx = sx * (gap_h + 0.008f) * h_scale;
          const float z_live = sample_garment_front_z(dst, lx, yh * h_scale, h_scale, 0.130f * h_scale);
          lapel.push_back({lx, yh * h_scale, z_live + 0.0030f * h_scale});
          // Wider notched upper lapel near chest/collar (`u > 0.65`) tapering to crisp straight placket below!
          const float notch_w = 1.0f + 0.55f * smoothstep01(0.62f, 0.96f, u);
          lrx.push_back(0.0044f * h_scale);
          lry.push_back(0.0145f * notch_w * h_scale);
        }
        emit_tube_var(dst, lapel, lrx, lry, 8, false, gs.primary_mat, 2u, 0.86f, true);
      }
      // Optional tailored coat/jacket buttons along the right anterior placket!
      if (gs.emit_lapel_buttons) {
        for (int bi = 0; bi < 4; ++bi) {
          const float by = (1.30f - static_cast<float>(bi) * 0.088f) * h_scale;
          if (by < (gs.y_bottom_h + 0.05f) * h_scale) break;
          const float gap_h = gs.front_gap_m * (0.68f + 0.48f * smoothstep01(1.38f, 0.90f, by / h_scale));
          const float bx = -(gap_h + 0.014f) * h_scale;
          const float bz = sample_garment_front_z(dst, bx, by, h_scale, 0.135f * h_scale);
          emit_cylinder(dst, {bx, by, bz + 0.002f * h_scale}, {bx, by, bz + 0.0068f * h_scale},
                        0.0072f * h_scale, 0.0068f * h_scale, 12, true, gs.button_mat, 2u, 0.86f);
        }
      }
    } else {
      // Crisp vertical front storm-flap / waterproof zipper placket + metallic zipper teeth track + brushed pull!
      std::vector<V3> placket;
      placket.reserve(static_cast<size_t>(kLP + 1));
      for (int k = 0; k <= kLP; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kLP);
        const float yh = y_lo + (y_hi - y_lo) * u;
        const float z_live = sample_garment_front_z(dst, 0.0f, yh * h_scale, h_scale, 0.132f * h_scale);
        placket.push_back({0.0f, yh * h_scale, z_live + 0.0032f * h_scale});
      }
      emit_tube(dst, placket, 0.0038f * h_scale, 0.0125f * h_scale, 8, false, gs.primary_mat, 2u, 0.84f, true);
      // Fine metallic zipper-tooth track running flush along the center placket crease
      std::vector<V3> zip_track = placket;
      for (auto& zp_i : zip_track) zp_i.z += 0.0036f * h_scale;
      emit_tube(dst, zip_track, 0.0014f * h_scale, 0.0020f * h_scale, 6, false,
                static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f, true);
      const V3 zp = placket.back();
      emit_box(dst, zp + V3{0.0f, -0.012f * h_scale, 0.0052f * h_scale}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
               {0.0046f * h_scale, 0.0110f * h_scale, 0.0025f * h_scale},
               static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
    }
  }

  // Emit sculpted tailored 3D collar / turned-down Revers / standing storm collar / hoodie hood / shawl!
  emit_tailored_collar(dst, na, gs, h_scale);
}

/// Emits a contoured 3D patch pocket + stitched top flap + optional button flush onto the live garment!
void emit_patch_pocket(
    ProceduralBoneMesh& dst,
    const ProceduralBoneMesh& ref_garment,
    float x_h,
    float y_h,
    float hw_h,
    float hh_h,
    float h_scale,
    uint8_t mat,
    uint8_t btn_mat = 0u) {
  const float cx = x_h * h_scale;
  const float cy = y_h * h_scale;
  const float zf = sample_garment_front_z(ref_garment, cx, cy, h_scale, 0.135f * h_scale);
  // Subtle lateral curvature tangent matching chest slope
  const float yaw = -x_h * 1.45f;
  const V3 ux{std::cos(yaw), 0.0f, std::sin(yaw)};
  const V3 uy{0.0f, 1.0f, 0.0f};
  const V3 uz{-std::sin(yaw), 0.0f, std::cos(yaw)};
  emit_box(dst, {cx, cy, zf + 0.0045f * h_scale}, ux, uy, uz,
           {hw_h * h_scale, hh_h * h_scale, 0.0048f * h_scale}, mat, 2u, 0.84f);
  // Folded top pocket flap
  emit_box(dst, {cx, cy + hh_h * 0.72f * h_scale, zf + 0.0072f * h_scale}, ux, uy, uz,
           {(hw_h + 0.002f) * h_scale, hh_h * 0.30f * h_scale, 0.0032f * h_scale}, mat, 2u, 0.88f);
  if (btn_mat != 0u) {
    const V3 bp{cx, cy + hh_h * 0.62f * h_scale, zf + 0.0095f * h_scale};
    emit_cylinder(dst, bp, bp + uz * (0.0035f * h_scale), 0.0046f * h_scale, 0.0044f * h_scale,
                  10, true, btn_mat, 2u, 0.92f);
  }
}

/// Emits crisp stitched 3D faded-yellow high-voltage safety stripe bands cleanly around Nico's sleeves
/// (replaces jagged per-vertex triangle stair-steps with razor-sharp tailored bands!).
void emit_sleeve_hv_stripes(
    ProceduralBoneMesh& dst,
    const ProceduralBoneMesh& outer_mesh,
    float h_scale,
    uint8_t stripe_mat) {
  const std::array<float, 2> y_bands{{1.205f, 0.995f}};
  const size_t nv = outer_mesh.positions.size() / 3u;
  const bool has_jid = (outer_mesh.vertex_joint_id.size() == nv);
  for (int side = 0; side < 2; ++side) {
    const uint8_t j_up = (side == 0) ? 8u : 9u;
    const uint8_t j_lo = (side == 0) ? 10u : 11u;
    for (float yb_h : y_bands) {
      const float yb = yb_h * h_scale;
      const uint8_t j_band = (yb_h > 1.10f) ? j_up : j_lo;
      V3 ctr{};
      std::vector<V3> pts;
      for (size_t i = 0; i < nv; ++i) {
        if (has_jid) {
          const uint8_t jid = outer_mesh.vertex_joint_id[i];
          if (jid != j_up && jid != j_lo) continue;
        }
        const float px = outer_mesh.positions[i * 3u];
        const float py = outer_mesh.positions[i * 3u + 1u];
        const float pz = outer_mesh.positions[i * 3u + 2u];
        if ((side == 0 && px < 0.165f * h_scale) || (side == 1 && px > -0.165f * h_scale)) continue;
        if (std::fabs(py - yb) < 0.020f * h_scale) {
          ctr = ctr + V3{px, py, pz};
          pts.push_back({px, py, pz});
        }
      }
      if (pts.size() < 8u) continue;
      ctr = ctr * (1.0f / static_cast<float>(pts.size()));
      float r_x = 0.036f * h_scale;
      float r_z = 0.036f * h_scale;
      for (const auto& p : pts) {
        r_x = std::max(r_x, std::fabs(p.x - ctr.x));
        r_z = std::max(r_z, std::fabs(p.z - ctr.z));
      }
      // Strictly clamp band radii to anatomical sleeve diameter so zero floating hula-hoops ever appear!
      const float r_lim = (yb_h > 1.10f ? 0.058f : 0.050f) * h_scale;
      r_x = std::clamp(r_x, 0.036f * h_scale, r_lim);
      r_z = std::clamp(r_z, 0.036f * h_scale, r_lim);
      std::vector<V3> ring;
      constexpr int kS = 24;
      for (int s = 0; s < kS; ++s) {
        const float a = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        ring.push_back({ctr.x + std::cos(a) * (r_x + 0.0018f * h_scale),
                        yb,
                        ctr.z + std::sin(a) * (r_z + 0.0018f * h_scale)});
      }
      emit_tube(dst, ring, 0.0026f * h_scale, 0.0145f * h_scale, 8, true, stripe_mat, j_band, 0.90f);
    }
  }
}

/// Stage 4.28 Anatomically Contoured 3D Adult Lace-Up Work / Field Boots around live `Skin_Feet`:
/// Rounded-almond contoured lugged outsole (ZERO flat plank rectangles!), full forefoot-to-ankle leather shell
/// enclosing 100% of `Skin_Feet`, padded ankle collar, anterior tongue & 5 pairs of criss-cross laces + eyelets!
void emit_sculpted_boots(
    ProceduralBoneMesh& dst,
    const ProceduralSkeleton& skel,
    float h_scale,
    uint8_t upper_mat) {
  const ProceduralBoneMesh* feet = nullptr;
  for (const auto& p : skel.parts) {
    if (p.name == "Skin_Feet" && !p.positions.empty()) { feet = &p; break; }
  }
  const uint8_t sole_mat = static_cast<uint8_t>(BoneMaterialKind::GearLeather);
  const uint8_t eye_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
  for (int side = 0; side < 2; ++side) {
    const float sx = (side == 0) ? 1.0f : -1.0f;
    const uint8_t j_foot = (side == 0) ? 18u : 19u;
    V3 fmin{1e9f, 1e9f, 1e9f}, fmax{-1e9f, -1e9f, -1e9f};
    if (feet) {
      const size_t fnv = feet->positions.size() / 3u;
      for (size_t i = 0; i < fnv; ++i) {
        const float x = feet->positions[i * 3u];
        if ((side == 0 && x < 0.0f) || (side == 1 && x >= 0.0f)) continue;
        fmin.x = std::min(fmin.x, x); fmax.x = std::max(fmax.x, x);
        fmin.y = std::min(fmin.y, feet->positions[i * 3u + 1u]); fmax.y = std::max(fmax.y, feet->positions[i * 3u + 1u]);
        fmin.z = std::min(fmin.z, feet->positions[i * 3u + 2u]); fmax.z = std::max(fmax.z, feet->positions[i * 3u + 2u]);
      }
    }
    if (fmin.x > 1e8f) {
      fmin = {sx > 0 ? 0.055f * h_scale : -0.145f * h_scale, 0.0f, -0.065f * h_scale};
      fmax = {sx > 0 ? 0.145f * h_scale : -0.055f * h_scale, 0.105f * h_scale, 0.175f * h_scale};
    }
    const float cx = 0.5f * (fmin.x + fmax.x);
    const float rx = std::max(0.049f * h_scale, 0.5f * (fmax.x - fmin.x) + 0.0085f * h_scale);
    const float z0 = fmin.z - 0.011f * h_scale;
    const float z1 = fmax.z + 0.016f * h_scale;
    const float y_ground = std::max(0.0f, fmin.y - 0.004f * h_scale);
    const float y_sole = y_ground + 0.022f * h_scale;
    const float y_toe_top = std::max(y_sole + 0.036f * h_scale, fmin.y + 0.058f * h_scale);
    const float y_cuff = std::max(0.156f * h_scale, fmax.y + 0.036f * h_scale);

    // Helper: contoured anatomical foot planform (`s in [0..kS)` around perimeter) — rounded toe, curved arch waist, snug heel!
    constexpr int kS = 28;
    auto eval_boot_ring = [&](float y, float z_front, float z_back, float rx_scale, float toe_round,
                              float ao_v, uint8_t mat_v) {
      const float zc = 0.5f * (z_front + z_back);
      const float rz = std::max(0.042f * h_scale, 0.5f * (z_front - z_back));
      for (int s = 0; s < kS; ++s) {
        const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(kS);
        const float ca = std::cos(ang), sa = std::sin(ang);
        // Subtle arch-waist narrowing near midfoot (`sa ~ -0.1`) & rounded almond toebox at front (`sa > 0.4`)!
        const float waist = 1.0f - 0.12f * std::exp(-std::pow((sa + 0.08f) / 0.34f, 2.0f));
        const float toe_taper = 1.0f - toe_round * smoothstep01(0.42f, 1.0f, sa);
        const float heel_taper = 1.0f - 0.16f * smoothstep01(0.45f, 1.0f, -sa);
        const float rxl = rx * rx_scale * waist * toe_taper * heel_taper;
        const float px = cx + ca * rxl;
        const float pz = zc + sa * rz;
        const V3 nrm = norm3({ca / std::max(rxl, 1e-4f), 0.10f, sa / std::max(rz, 1e-4f)});
        push_vert(dst, {px, y, pz}, nrm, mat_v, j_foot, ao_v);
      }
    };

    // 1. Contoured Dark Rubber Lugged Outsole (3 vertical rings + bottom sole cap + welt rim)
    {
      const uint32_t sb = static_cast<uint32_t>(dst.positions.size() / 3u);
      eval_boot_ring(y_ground, z1 + 0.002f * h_scale, z0 - 0.002f * h_scale, 1.04f, 0.24f, 0.42f, sole_mat);
      eval_boot_ring(y_ground + 0.011f * h_scale, z1 + 0.003f * h_scale, z0 - 0.002f * h_scale, 1.06f, 0.24f, 0.46f, sole_mat);
      eval_boot_ring(y_sole, z1, z0, 1.03f, 0.24f, 0.52f, sole_mat);
      for (int r = 0; r < 2; ++r) {
        for (int s = 0; s < kS; ++s) {
          const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
          const uint32_t a0 = sb + static_cast<uint32_t>(r * kS + s);
          const uint32_t a1 = sb + static_cast<uint32_t>(r * kS) + sn;
          const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
          const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
          dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
          dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
        }
      }
      // Flat bottom tread cap
      const uint32_t ctr_b = static_cast<uint32_t>(dst.positions.size() / 3u);
      push_vert(dst, {cx, y_ground, 0.5f * (z0 + z1)}, {0, -1, 0}, sole_mat, j_foot, 0.36f);
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        dst.indices.push_back(ctr_b); dst.indices.push_back(sb + sn); dst.indices.push_back(sb + static_cast<uint32_t>(s));
      }
    }

    // 2. Full Continuous Contoured Leather Boot Upper (v = 0..1: rounded toebox -> instep vamp -> ankle shaft!)
    //    Keeps full forefoot length `z1` well past `y_toe_top` so ZERO dorsal toe skin can ever poke out!
    constexpr int kR = 12;
    const uint32_t vb = static_cast<uint32_t>(dst.positions.size() / 3u);
    for (int r = 0; r <= kR; ++r) {
      const float v = static_cast<float>(r) / static_cast<float>(kR);
      const float y = y_sole + (y_cuff - y_sole) * v;
      // Full forefoot toebox up to `v = 0.28`, sweeping smoothly over the instep `v = 0.28..0.64` into ankle shaft!
      const float vamp_t = smoothstep01(0.24f, 0.64f, v);
      const float z_ankle_f = z0 + 0.118f * h_scale;
      const float z_f = z1 - (z1 - z_ankle_f) * vamp_t;
      const float z_b = z0 + 0.010f * h_scale * smoothstep01(0.15f, 0.85f, v);
      const float rxs = 1.01f - 0.15f * smoothstep01(0.38f, 0.92f, v);
      const float toe_r = 0.24f * (1.0f - vamp_t) + 0.08f * vamp_t;
      const float ao_v = 0.74f + 0.16f * v;
      eval_boot_ring(y, z_f, z_b, rxs, toe_r, ao_v, upper_mat);
    }
    for (int r = 0; r < kR; ++r) {
      for (int s = 0; s < kS; ++s) {
        const uint32_t sn = static_cast<uint32_t>((s + 1) % kS);
        const uint32_t a0 = vb + static_cast<uint32_t>(r * kS + s);
        const uint32_t a1 = vb + static_cast<uint32_t>(r * kS) + sn;
        const uint32_t b0 = a0 + static_cast<uint32_t>(kS);
        const uint32_t b1 = a1 + static_cast<uint32_t>(kS);
        dst.indices.push_back(a0); dst.indices.push_back(b0); dst.indices.push_back(b1);
        dst.indices.push_back(a0); dst.indices.push_back(b1); dst.indices.push_back(a1);
      }
    }

    // 3. Sculpted Dome Toe-Cap Bridge + Padded Leather Ankle Collar + 5 Criss-Cross Boot Laces & Brass Eyelets!
    const float y_mid_vamp = 0.5f * (y_sole + y_toe_top);
    const V3 toe_p0{cx, y_mid_vamp + 0.008f * h_scale, z0 + 0.135f * h_scale};
    const V3 toe_p1{cx, y_sole + 0.020f * h_scale, z1 - 0.012f * h_scale};
    emit_cylinder(dst, toe_p0, toe_p1, rx * 0.90f, rx * 0.64f, 18, true, upper_mat, j_foot, 0.86f);
    // Padded collar ring around boot top (`y_cuff`)
    {
      const float z_cf = z0 + 0.118f * h_scale;
      const float z_cb = z0 + 0.010f * h_scale;
      const float zcc = 0.5f * (z_cf + z_cb);
      const float rzc = std::max(0.044f * h_scale, 0.5f * (z_cf - z_cb));
      std::vector<V3> collar;
      for (int s = 0; s < 20; ++s) {
        const float a = 2.0f * kPi * static_cast<float>(s) / 20.0f;
        collar.push_back({cx + std::cos(a) * (rx * 0.87f), y_cuff, zcc + std::sin(a) * (rzc + 0.002f * h_scale)});
      }
      emit_tube(dst, collar, 0.0065f * h_scale, 0.0090f * h_scale, 8, true, sole_mat, j_foot, 0.78f);
    }
    // 5 pairs of criss-cross boot laces & metallic eyelets ascending the instep/tongue
    for (int li = 0; li < 5; ++li) {
      const float t = static_cast<float>(li) / 4.0f;
      const float ly = (y_toe_top + 0.004f * h_scale) + t * (y_cuff - y_toe_top - 0.018f * h_scale);
      const float lz = (z0 + 0.168f * h_scale) - t * 0.046f * h_scale;
      const float lw = rx * (0.44f - 0.06f * t);
      emit_cylinder(dst, {cx - lw, ly, lz}, {cx + lw, ly + 0.006f * h_scale, lz - 0.003f * h_scale},
                    0.0022f * h_scale, 0.0022f * h_scale, 6, true, sole_mat, j_foot, 0.65f);
      for (float es : {-1.0f, 1.0f}) {
        const V3 ep{cx + es * lw, ly, lz};
        emit_cylinder(dst, ep - V3{0, 0, 0.002f * h_scale}, ep + V3{0, 0, 0.003f * h_scale},
                      0.0028f * h_scale, 0.0028f * h_scale, 8, true, eye_mat, j_foot, 0.94f);
      }
    }
  }
}

/// Emits a sculpted leather utility belt + brushed metallic buckle wrapped strictly OUTSIDE the live built
/// garment mesh(es) at `y_belt_h` (NEVER clips or Z-fights inside jackets, scrubs or trousers!).
void emit_waist_belt_over_garments(
    ProceduralBoneMesh& dst,
    const SkinSubstrate& sub,
    const ProceduralBoneMesh* ref_a,
    const ProceduralBoneMesh* ref_b,
    float h_scale,
    float y_belt_h,
    float extra_clr_m,
    bool cartridge_loops = false,
    bool emit_buckle = true) {
  const float y_b = y_belt_h * h_scale;
  constexpr int kS = 40;
  std::array<float, kS> r_bin{};
  r_bin.fill(0.115f * h_scale);
  float z_ctr = 0.0f;
  size_t z_cnt = 0u;
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u) continue;
    if (std::fabs(sub.pos[i].y - y_b) < 0.030f * h_scale) {
      z_ctr += sub.pos[i].z;
      ++z_cnt;
    }
  }
  if (z_cnt > 0u) z_ctr /= static_cast<float>(z_cnt);

  auto scan_mesh = [&](const ProceduralBoneMesh* m) {
    if (!m) return;
    const size_t nv = m->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float px = m->positions[i * 3u];
      const float py = m->positions[i * 3u + 1u];
      const float pz = m->positions[i * 3u + 2u];
      if (std::fabs(py - y_b) > 0.036f * h_scale) continue;
      if (std::fabs(px) > 0.23f * h_scale) continue;  // Exclude hanging forearm/sleeves!
      const float dx = px;
      const float dz = pz - z_ctr;
      const float r = std::hypot(dx, dz);
      const float a = std::atan2(dx, dz);
      const int bi = (static_cast<int>(std::floor((a + kPi) / (2.0f * kPi) * static_cast<float>(kS))) % kS + kS) % kS;
      r_bin[static_cast<size_t>(bi)] = std::max(r_bin[static_cast<size_t>(bi)], r);
    }
  };
  for (size_t i = 0; i < sub.pos.size(); ++i) {
    if (sub.is_torso[i] == 0u || std::fabs(sub.pos[i].y - y_b) > 0.035f * h_scale) continue;
    const float dx = sub.pos[i].x;
    const float dz = sub.pos[i].z - z_ctr;
    const float a = std::atan2(dx, dz);
    const int bi = (static_cast<int>(std::floor((a + kPi) / (2.0f * kPi) * static_cast<float>(kS))) % kS + kS) % kS;
    r_bin[static_cast<size_t>(bi)] = std::max(r_bin[static_cast<size_t>(bi)], std::hypot(dx, dz) + 0.008f * h_scale);
  }
  scan_mesh(ref_a);
  scan_mesh(ref_b);

  for (int p = 0; p < 3; ++p) {
    auto nxt = r_bin;
    for (int i = 0; i < kS; ++i) {
      nxt[static_cast<size_t>(i)] = 0.5f * r_bin[static_cast<size_t>(i)] +
                                    0.25f * r_bin[static_cast<size_t>((i + kS - 1) % kS)] +
                                    0.25f * r_bin[static_cast<size_t>((i + 1) % kS)];
    }
    r_bin = nxt;
  }

  std::vector<V3> ring;
  ring.reserve(kS);
  for (int i = 0; i < kS; ++i) {
    const float a = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kS) * 2.0f * kPi;
    const float rr = r_bin[static_cast<size_t>(i)] + extra_clr_m * h_scale;
    ring.push_back({std::sin(a) * rr, y_b, z_ctr + std::cos(a) * rr});
  }
  emit_tube(dst, ring, 0.0052f * h_scale, 0.020f * h_scale, 8, true,
            static_cast<uint8_t>(BoneMaterialKind::GearLeather), 1u, 0.80f);

  if (emit_buckle) {
    const float r_front = r_bin[kS / 2] + (extra_clr_m + 0.0052f) * h_scale;
    emit_box(dst, {0.0f, y_b, z_ctr + r_front}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
             {0.025f * h_scale, 0.022f * h_scale, 0.0048f * h_scale},
             static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.92f);
  }

  if (cartridge_loops) {
    for (int i = 0; i < kS; i += 2) {
      const float a = -kPi + (static_cast<float>(i) + 0.5f) / static_cast<float>(kS) * 2.0f * kPi;
      if (std::fabs(a) < 0.25f || std::fabs(a) > 1.85f) continue;
      const float rr = r_bin[static_cast<size_t>(i)] + (extra_clr_m + 0.0095f) * h_scale;
      const V3 cp{std::sin(a) * rr, y_b, z_ctr + std::cos(a) * rr};
      emit_cylinder(dst, cp - V3{0, 0.017f * h_scale, 0}, cp + V3{0, 0.023f * h_scale, 0},
                    0.0050f * h_scale, 0.0044f * h_scale, 8, true,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.92f);
    }
  }
}

}  // namespace

bool parse_outfit_preset(std::string_view name, CharacterOutfitPreset& out_preset) noexcept {
  const std::string s = to_lower_slug(name);
  if (s.empty() || s == "auto" || s == "full") { out_preset = CharacterOutfitPreset::AutoFromCharacter; return true; }
  if (s == "none" || s == "off") { out_preset = CharacterOutfitPreset::None; return true; }
  if (s == "lukas" || s == "lukas_weber" || s == "speaker") { out_preset = CharacterOutfitPreset::LukasCouncilCoat; return true; }
  if (s == "artjom" || s == "artjom_reichert" || s == "artjom_volkov" || s == "spindle") { out_preset = CharacterOutfitPreset::ArtjomMechanicVest; return true; }
  if (s == "kemal" || s == "kemal_keller" || s == "wrench") { out_preset = CharacterOutfitPreset::KemalGarageCoveralls; return true; }
  if (s == "marek" || s == "marek_schaefer" || s == "marek_nowak" || s == "ledger") { out_preset = CharacterOutfitPreset::MarekWarehouseQuilted; return true; }
  if (s == "anna" || s == "anna_hartmann" || s == "aunt_anna") { out_preset = CharacterOutfitPreset::AnnaTafelCardiganApron; return true; }
  if (s == "timur" || s == "timur_eckhardt" || s == "relay") { out_preset = CharacterOutfitPreset::TimurRadioHoodieRig; return true; }
  if (s == "hannah" || s == "hannah_moeller" || s == "stitch") { out_preset = CharacterOutfitPreset::HannahSurgeonScrubsVest; return true; }
  if (s == "doc" || s == "heinrich" || s == "heinrich_engelhardt") { out_preset = CharacterOutfitPreset::DocPhysicianCoatWaistcoat; return true; }
  if (s == "jonas" || s == "jonas_schilling" || s == "jonas_kaufmann" || s == "frost") { out_preset = CharacterOutfitPreset::JonasArcticParkaKnit; return true; }
  if (s == "maxim" || s == "maxim_walter" || s == "tracker") { out_preset = CharacterOutfitPreset::MaximHunterWaxedJacket; return true; }
  if (s == "nico" || s == "nico_becker" || s == "spark") { out_preset = CharacterOutfitPreset::NicoLinemanCopperJacket; return true; }
  if (s == "leon" || s == "leon_dietrich" || s == "gray" || s == "grey") { out_preset = CharacterOutfitPreset::LeonCharcoalAnorak; return true; }
  if (s == "katja" || s == "katja_lindemann" || s == "defib") { out_preset = CharacterOutfitPreset::KatjaTraumaScrubs; return true; }
  if (s == "hannes" || s == "hannes_vogt" || s == "isolator") { out_preset = CharacterOutfitPreset::HannesElectricianApron; return true; }
  if (s == "malik" || s == "malik_oeztuerk" || s == "optik") { out_preset = CharacterOutfitPreset::MalikFpvTechVest; return true; }
  if (s == "olaf" || s == "olaf_kramer" || s == "bugor") { out_preset = CharacterOutfitPreset::OlafBrawlerLeatherVest; return true; }
  if (s == "sabine" || s == "sabine_sova2" || s == "sova2") { out_preset = CharacterOutfitPreset::SabineLookoutParkaBraid; return true; }
  if (s == "jens" || s == "jens_sova1" || s == "sova1") { out_preset = CharacterOutfitPreset::JensWaxedFieldJacket; return true; }
  if (s == "inga" || s == "inga_richter" || s == "schild") { out_preset = CharacterOutfitPreset::IngaPoliceTactical; return true; }
  if (s == "viktor" || s == "viktor_kowalski" || s == "tossol") { out_preset = CharacterOutfitPreset::ViktorArcticParka; return true; }
  if (s == "marta" || s == "marta_vogel" || s == "vydelka") { out_preset = CharacterOutfitPreset::MartaHunterFleece; return true; }
  if (s == "damir" || s == "damir_kovac" || s == "rezak") { out_preset = CharacterOutfitPreset::DamirOutcastLeather; return true; }
  if (s == "meilin" || s == "meilin_chen" || s == "skalpel") { out_preset = CharacterOutfitPreset::MeiLinUndergroundScrubs; return true; }
  if (s == "karlheinz" || s == "karlheinz_brenner" || s == "brenner") { out_preset = CharacterOutfitPreset::KarlHeinzHazardCoat; return true; }
  if (s == "klara" || s == "klara_bergmann" || s == "1910") { out_preset = CharacterOutfitPreset::KlaraWatchmaker1910; return true; }
  if (s == "friedrich" || s == "friedrich_lichtenberg" || s == "1810") { out_preset = CharacterOutfitPreset::FriedrichRegencyCoat1810; return true; }
  return false;
}

CharacterOutfitPreset default_outfit_for_character(CharacterGenotypePreset preset) noexcept {
  switch (preset) {
    case CharacterGenotypePreset::LukasWeber: return CharacterOutfitPreset::LukasCouncilCoat;
    case CharacterGenotypePreset::ArtjomReichert: return CharacterOutfitPreset::ArtjomMechanicVest;
    case CharacterGenotypePreset::KemalKeller: return CharacterOutfitPreset::KemalGarageCoveralls;
    case CharacterGenotypePreset::MarekSchaefer: return CharacterOutfitPreset::MarekWarehouseQuilted;
    case CharacterGenotypePreset::AnnaHartmann: return CharacterOutfitPreset::AnnaTafelCardiganApron;
    case CharacterGenotypePreset::TimurEckhardt: return CharacterOutfitPreset::TimurRadioHoodieRig;
    case CharacterGenotypePreset::HannahMoeller: return CharacterOutfitPreset::HannahSurgeonScrubsVest;
    case CharacterGenotypePreset::HeinrichEngelhardt: return CharacterOutfitPreset::DocPhysicianCoatWaistcoat;
    case CharacterGenotypePreset::JonasSchilling: return CharacterOutfitPreset::JonasArcticParkaKnit;
    case CharacterGenotypePreset::MaximWalter: return CharacterOutfitPreset::MaximHunterWaxedJacket;
    case CharacterGenotypePreset::NicoBecker: return CharacterOutfitPreset::NicoLinemanCopperJacket;
    case CharacterGenotypePreset::LeonDietrich: return CharacterOutfitPreset::LeonCharcoalAnorak;
    case CharacterGenotypePreset::KatjaLindemann: return CharacterOutfitPreset::KatjaTraumaScrubs;
    case CharacterGenotypePreset::HannesVogt: return CharacterOutfitPreset::HannesElectricianApron;
    case CharacterGenotypePreset::MalikOeztuerk: return CharacterOutfitPreset::MalikFpvTechVest;
    case CharacterGenotypePreset::OlafKramer: return CharacterOutfitPreset::OlafBrawlerLeatherVest;
    case CharacterGenotypePreset::SabineSova2: return CharacterOutfitPreset::SabineLookoutParkaBraid;
    case CharacterGenotypePreset::JensSova1: return CharacterOutfitPreset::JensWaxedFieldJacket;
    case CharacterGenotypePreset::IngaRichter: return CharacterOutfitPreset::IngaPoliceTactical;
    case CharacterGenotypePreset::ViktorKowalski: return CharacterOutfitPreset::ViktorArcticParka;
    case CharacterGenotypePreset::MartaVogel: return CharacterOutfitPreset::MartaHunterFleece;
    case CharacterGenotypePreset::DamirKovac: return CharacterOutfitPreset::DamirOutcastLeather;
    case CharacterGenotypePreset::MeiLinChen: return CharacterOutfitPreset::MeiLinUndergroundScrubs;
    case CharacterGenotypePreset::KarlHeinzBrenner: return CharacterOutfitPreset::KarlHeinzHazardCoat;
    case CharacterGenotypePreset::KlaraBergmann: return CharacterOutfitPreset::KlaraWatchmaker1910;
    case CharacterGenotypePreset::FriedrichVonLichtenberg: return CharacterOutfitPreset::FriedrichRegencyCoat1810;
    default: return CharacterOutfitPreset::HannahSurgeonScrubsVest;
  }
}

ClothShaderUniforms evaluate_cloth_shader_uniforms(CharacterOutfitPreset preset) noexcept {
  ClothShaderUniforms u{};
  switch (preset) {
    case CharacterOutfitPreset::LukasCouncilCoat:
      u.cloth_color0 = {0.028f, 0.044f, 0.088f, 0.28f};  // Deep dark-navy heavy wool coat
      u.cloth_color1 = {0.28f, 0.29f, 0.31f, 0.76f};     // Heather-grey ribbed wool knit sweater
      u.cloth_color2 = {0.032f, 0.052f, 0.100f, 0.55f};  // Dark indigo denim jeans
      u.cloth_color3 = {0.16f, 0.36f, 0.14f, 0.32f};     // Green-gold Union council badge
      break;
    case CharacterOutfitPreset::ArtjomMechanicVest:
      u.cloth_color0 = {0.10f, 0.135f, 0.175f, 0.42f};   // Slate-blue canvas/denim mechanic jacket
      u.cloth_color1 = {0.12f, 0.13f, 0.14f, 0.42f};     // Charcoal rolled-sleeve henley
      u.cloth_color2 = {0.075f, 0.082f, 0.092f, 0.50f};  // Dark work trousers
      u.cloth_color3 = {0.72f, 0.56f, 0.11f, 0.38f};     // Yellow wooden Zollstock accent
      u.cloth_pattern = {0.0f, 0.0f, 0.35f, 0.0f};
      break;
    case CharacterOutfitPreset::KemalGarageCoveralls:
      u.cloth_color0 = {0.085f, 0.095f, 0.105f, 0.45f};  // Dark-graphite waist-tied coveralls
      u.cloth_color1 = {0.19f, 0.205f, 0.145f, 0.28f};   // Faded olive mechanic T-shirt
      u.cloth_color2 = {0.075f, 0.085f, 0.095f, 0.55f};  // Oil-stained graphite coverall legs
      u.cloth_color3 = {0.44f, 0.09f, 0.08f, 0.36f};     // Faded red shop rag at hip
      u.cloth_pattern = {0.0f, 0.0f, 0.76f, 0.0f};       // Authentic garage oil-patina!
      break;
    case CharacterOutfitPreset::MarekWarehouseQuilted:
      u.cloth_color0 = {0.048f, 0.118f, 0.068f, 0.34f};  // Deep forest-green quilted utility vest
      u.cloth_color1 = {0.20f, 0.155f, 0.092f, 0.48f};   // Muted olive-tan & charcoal plaid flannel
      u.cloth_color2 = {0.13f, 0.12f, 0.095f, 0.45f};    // Khaki-olive warehouse trousers
      u.cloth_color3 = {0.80f, 0.64f, 0.08f, 0.42f};     // Yellow carpenter's pencil
      u.cloth_pattern = {0.92f, 0.92f, 0.14f, 0.0f};     // Crisp plaid flannel + diamond quilt!
      break;
    case CharacterOutfitPreset::AnnaTafelCardiganApron:
      u.cloth_color0 = {0.48f, 0.20f, 0.058f, 0.78f};    // Warm mustard-terracotta chunky knit cardigan (`ClothLayer0Cotton`!)
      u.cloth_color1 = {0.78f, 0.72f, 0.62f, 0.28f};     // Soft warm cream cotton blouse
      u.cloth_color2 = {0.065f, 0.082f, 0.112f, 0.40f};  // Dark slate-navy trousers
      u.cloth_color3 = {0.15f, 0.17f, 0.19f, 0.42f};     // Slate-grey Tafel canvas apron & bib
      u.cloth_pattern = {0.0f, 0.0f, 0.06f, 0.18f};
      break;
    case CharacterOutfitPreset::TimurRadioHoodieRig:
      u.cloth_color0 = {0.036f, 0.038f, 0.042f, 0.28f};  // Worn matte black cotton hoodie (`ClothLayer0Cotton`!)
      u.cloth_color1 = {0.06f, 0.064f, 0.068f, 0.30f};   // Dark charcoal under-tee
      u.cloth_color2 = {0.068f, 0.074f, 0.078f, 0.45f};  // Dark tactical cargo trousers
      u.cloth_color3 = {0.18f, 0.21f, 0.145f, 0.34f};    // Olive-grey BaunaMesh chest rig pouches
      break;
    case CharacterOutfitPreset::HannahSurgeonScrubsVest:
      u.cloth_color0 = {0.030f, 0.048f, 0.095f, 0.34f};  // Dark-navy surgical trauma utility vest
      u.cloth_color1 = {0.82f, 0.85f, 0.88f, 0.20f};     // Crisp white medical V-neck scrub top
      u.cloth_color2 = {0.105f, 0.128f, 0.092f, 0.45f};  // Dark olive thermal long under-sleeves & clinical field pants
      u.cloth_color3 = {0.36f, 0.62f, 0.84f, 0.30f};     // Pale-blue nitrile surgical gloves tucked at waist
      break;
    case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
      u.cloth_color0 = {0.026f, 0.040f, 0.082f, 0.32f};  // Dark-navy tailored physician's overcoat
      u.cloth_color1 = {0.54f, 0.66f, 0.78f, 0.24f};     // Crisp pale-blue dress shirt
      u.cloth_color2 = {0.052f, 0.058f, 0.070f, 0.40f};  // Charcoal tailored trousers
      u.cloth_color3 = {0.145f, 0.112f, 0.082f, 0.56f};  // Charcoal-brown herringbone tweed waistcoat
      u.cloth_pattern = {0.0f, 0.0f, 0.0f, 0.78f};       // Classic herringbone tweed pattern (< 0.84)!
      break;
    case CharacterOutfitPreset::JonasArcticParkaKnit:
      u.cloth_color0 = {0.23f, 0.235f, 0.195f, 0.38f};   // Worn sand-grey/olive-taupe arctic field parka
      u.cloth_color1 = {0.64f, 0.56f, 0.44f, 0.84f};     // Warm chunky oatmeal ribbed wool crew sweater
      u.cloth_color2 = {0.11f, 0.12f, 0.10f, 0.45f};     // Thermal olive-charcoal field trousers
      u.cloth_color3 = {0.72f, 0.67f, 0.56f, 0.62f};     // Cream sherpa fleece collar & canvas satchel
      break;
    case CharacterOutfitPreset::MaximHunterWaxedJacket:
      u.cloth_color0 = {0.095f, 0.122f, 0.062f, 0.68f};  // Matte olive waxed-cotton hunting jacket
      u.cloth_color1 = {0.058f, 0.062f, 0.056f, 0.75f};  // Dark charcoal ribbed wool neck gaiter
      u.cloth_color2 = {0.085f, 0.095f, 0.072f, 0.48f};  // Forest field trousers
      u.cloth_color3 = {0.14f, 0.105f, 0.055f, 0.62f};   // Corduroy collar trim & leather warmth
      u.cloth_pattern = {0.0f, 0.0f, 0.28f, 0.0f};
      break;
    case CharacterOutfitPreset::NicoLinemanCopperJacket:
      u.cloth_color0 = {0.105f, 0.115f, 0.105f, 0.64f};  // Weathered charcoal rubberized-canvas lineman jacket
      u.cloth_color1 = {0.065f, 0.070f, 0.074f, 0.35f};  // Dark workshop Henley undershirt
      u.cloth_color2 = {0.082f, 0.086f, 0.082f, 0.50f};  // Insulated charcoal lineman trousers
      u.cloth_color3 = {0.74f, 0.64f, 0.11f, 0.58f};     // Faded yellow high-voltage safety sleeve stripes
      u.cloth_pattern = {0.0f, 0.0f, 0.44f, 0.90f};      // `w = 0.90` activates oxidized braided copper hardware!
      break;
    case CharacterOutfitPreset::LeonCharcoalAnorak:
      u.cloth_color0 = {0.048f, 0.052f, 0.058f, 0.48f};  // Matte dark-charcoal technical high-collar anorak
      u.cloth_color1 = {0.042f, 0.045f, 0.050f, 0.35f};  // Stealth charcoal inner collar
      u.cloth_color2 = {0.072f, 0.078f, 0.080f, 0.48f};  // Dark tactical cargo trousers
      u.cloth_color3 = {0.038f, 0.040f, 0.044f, 0.18f};  // Zero emblems — matte black hardware & leather gloves
      break;
    case CharacterOutfitPreset::KatjaTraumaScrubs:
      u.cloth_color0 = {0.115f, 0.128f, 0.105f, 0.24f};  // Unused outer
      u.cloth_color1 = {0.135f, 0.148f, 0.118f, 0.24f};  // Matte olive-charcoal V-neck medical scrub top
      u.cloth_color2 = {0.120f, 0.126f, 0.116f, 0.48f};  // Grey-olive tactical cargo trousers
      u.cloth_color3 = {0.26f, 0.56f, 0.88f, 0.34f};     // Vivid blue nitrile glove tucked at belt
      break;
    case CharacterOutfitPreset::HannesElectricianApron:
      u.cloth_color0 = {0.26f, 0.14f, 0.062f, 0.62f};    // Heavy weathered saddle-brown leather apron
      u.cloth_color1 = {0.28f, 0.078f, 0.064f, 0.46f};   // Burgundy-brown plaid workshop flannel
      u.cloth_color2 = {0.068f, 0.074f, 0.082f, 0.50f};  // Dark work trousers
      u.cloth_color3 = {0.82f, 0.26f, 0.055f, 0.44f};    // Safety-orange dielectric HV lineman gloves!
      u.cloth_pattern = {0.94f, 0.0f, 0.48f, 0.0f};      // Crisp plaid flannel + weathered leather patina!
      break;
    case CharacterOutfitPreset::MalikFpvTechVest:
      u.cloth_color0 = {0.30f, 0.30f, 0.25f, 0.38f};     // Light stone-khaki multi-pocket tech utility vest
      u.cloth_color1 = {0.84f, 0.84f, 0.82f, 0.22f};     // Crisp white crewneck T-shirt
      u.cloth_color2 = {0.125f, 0.128f, 0.112f, 0.48f};  // Olive-grey cargo trousers
      u.cloth_color3 = {0.14f, 0.15f, 0.17f, 0.36f};     // Matte-black FPV headset strap & accents
      break;
    case CharacterOutfitPreset::OlafBrawlerLeatherVest:
      u.cloth_color0 = {0.042f, 0.040f, 0.044f, 0.68f};  // Worn black leather biker vest
      u.cloth_color1 = {0.155f, 0.068f, 0.074f, 0.34f};  // Faded burgundy crewneck T-shirt
      u.cloth_color2 = {0.046f, 0.052f, 0.064f, 0.52f};  // Dark charcoal denim jeans
      u.cloth_color3 = {0.78f, 0.74f, 0.64f, 0.42f};     // Natural woven cotton athletic wrist bandage!
      u.cloth_pattern = {0.0f, 0.0f, 0.38f, 0.0f};
      break;
    case CharacterOutfitPreset::SabineLookoutParkaBraid:
      u.cloth_color0 = {0.29f, 0.28f, 0.235f, 0.42f};    // Stone-olive hooded field windbreaker
      u.cloth_color1 = {0.62f, 0.56f, 0.46f, 0.86f};     // Warm oatmeal ribbed knit crew sweater
      u.cloth_color2 = {0.068f, 0.072f, 0.076f, 0.46f};  // Dark charcoal skinny field trousers
      u.cloth_color3 = {0.78f, 0.56f, 0.08f, 0.72f};     // Mustard-yellow knit watch beanie tucked at pocket!
      break;
    case CharacterOutfitPreset::JensWaxedFieldJacket:
      u.cloth_color0 = {0.135f, 0.105f, 0.074f, 0.70f};  // Dark-brown waxed-canvas field jacket
      u.cloth_color1 = {0.088f, 0.092f, 0.096f, 0.44f};  // Dark charcoal henley under-layer
      u.cloth_color2 = {0.115f, 0.122f, 0.096f, 0.48f};  // Olive-drab cargo trousers
      u.cloth_color3 = {0.135f, 0.155f, 0.098f, 0.82f};  // Chunky olive ribbed wool knit neck snood!
      u.cloth_pattern = {0.0f, 0.0f, 0.22f, 0.0f};
      break;
    case CharacterOutfitPreset::IngaPoliceTactical:
      u.cloth_color0 = {0.028f, 0.034f, 0.046f, 0.42f};  // Matte-black tactical MOLLE police vest
      u.cloth_color1 = {0.032f, 0.056f, 0.118f, 0.34f};  // Dark navy German Polizei duty shirt
      u.cloth_color2 = {0.024f, 0.036f, 0.068f, 0.46f};  // Dark navy police duty trousers
      u.cloth_color3 = {0.86f, 0.72f, 0.10f, 0.36f};     // Bright yellow police command armband!
      break;
    case CharacterOutfitPreset::ViktorArcticParka:
      u.cloth_color0 = {0.58f, 0.51f, 0.39f, 0.38f};     // Sand-cream heavy arctic expedition parka
      u.cloth_color1 = {0.34f, 0.31f, 0.27f, 0.78f};     // Thick charcoal-brown winter knit under-layer
      u.cloth_color2 = {0.14f, 0.12f, 0.10f, 0.50f};     // Heavy weathered garage work trousers
      u.cloth_color3 = {0.46f, 0.36f, 0.24f, 0.82f};     // Warm shearling fur hood trim & chest mittens!
      u.cloth_pattern = {0.0f, 0.0f, 0.32f, 0.0f};
      break;
    case CharacterOutfitPreset::MartaHunterFleece:
      u.cloth_color0 = {0.64f, 0.58f, 0.46f, 0.72f};     // Cream fleece/shearling hunter vest
      u.cloth_color1 = {0.20f, 0.24f, 0.19f, 0.48f};     // Olive-slate plaid woodsman flannel shirt
      u.cloth_color2 = {0.12f, 0.125f, 0.115f, 0.46f};   // Dark charcoal-olive trekking pants
      u.cloth_color3 = {0.42f, 0.35f, 0.26f, 0.65f};     // Woven tan headscarf & leather pouch
      u.cloth_pattern = {0.82f, 0.0f, 0.14f, 0.0f};      // Plaid flannel active!
      break;
    case CharacterOutfitPreset::DamirOutcastLeather:
      u.cloth_color0 = {0.165f, 0.054f, 0.044f, 0.78f};  // Distressed maroon-brown waxed biker leather jacket
      u.cloth_color1 = {0.095f, 0.098f, 0.102f, 0.46f};  // Dark charcoal crew under-shirt
      u.cloth_color2 = {0.072f, 0.075f, 0.068f, 0.52f};  // Oil-stained dark charcoal denim jeans
      u.cloth_color3 = {0.10f, 0.065f, 0.045f, 0.72f};   // Crossed saddle-leather chest harness!
      u.cloth_pattern = {0.0f, 0.0f, 0.46f, 0.0f};
      break;
    case CharacterOutfitPreset::MeiLinUndergroundScrubs:
      u.cloth_color0 = {0.28f, 0.30f, 0.29f, 0.42f};     // Stone-gray open utility field jacket
      u.cloth_color1 = {0.26f, 0.52f, 0.48f, 0.24f};     // Seafoam-teal clinical surgical V-neck scrub
      u.cloth_color2 = {0.24f, 0.48f, 0.44f, 0.26f};     // Matching seafoam surgical scrub trousers
      u.cloth_color3 = {0.68f, 0.08f, 0.09f, 0.30f};     // Bright crimson underground medic armband!
      break;
    case CharacterOutfitPreset::KarlHeinzHazardCoat:
      u.cloth_color0 = {0.062f, 0.068f, 0.078f, 0.44f};  // Heavy dark-charcoal bunker/firefighter coat
      u.cloth_color1 = {0.22f, 0.23f, 0.24f, 0.84f};     // Chunky heather-gray fisherman wool sweater
      u.cloth_color2 = {0.085f, 0.082f, 0.076f, 0.50f};  // Worn charcoal work trousers
      u.cloth_color3 = {0.82f, 0.74f, 0.12f, 0.34f};     // High-visibility yellow reflective hazard stripes!
      u.cloth_pattern = {0.0f, 0.0f, 0.42f, 0.0f};
      break;
    case CharacterOutfitPreset::KlaraWatchmaker1910:
      u.cloth_color0 = {0.21f, 0.045f, 0.062f, 0.32f};   // Deep burgundy 1910 Edwardian tailored wool jacket
      u.cloth_color1 = {0.72f, 0.66f, 0.56f, 0.36f};     // Cream high-neck Edwardian cotton blouse
      u.cloth_color2 = {0.14f, 0.13f, 0.11f, 0.42f};     // Heavy dark heather-brown 1910 wool skirt
      u.cloth_color3 = {0.28f, 0.14f, 0.07f, 0.88f};     // Rich saddle-brown leather watchmaker waist apron!
      break;
    case CharacterOutfitPreset::FriedrichRegencyCoat1810:
      u.cloth_color0 = {0.026f, 0.048f, 0.096f, 0.36f};  // Deep Prussian-navy 1810 double-breasted Regency frock coat
      u.cloth_color1 = {0.78f, 0.73f, 0.62f, 0.42f};     // Cream silk Regency cravat & waistcoat
      u.cloth_color2 = {0.042f, 0.048f, 0.062f, 0.42f};  // Dark charcoal-navy 1810 wool trousers
      u.cloth_color3 = {0.76f, 0.71f, 0.60f, 0.88f};     // Cream Regency cravat + brass measurement vials!
      break;
    case CharacterOutfitPreset::AutoFromCharacter:
    case CharacterOutfitPreset::None:
      break;
  }
  return u;
}

ClothingBuildResult attach_clothing_and_props_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const ClothingBuildOptions& opt) {
  ClothingBuildResult res{};

  std::erase_if(skel.parts, [](const ProceduralBoneMesh& p) {
    return p.name.rfind("Clothing_", 0) == 0;
  });

  CharacterOutfitPreset outfit = opt.outfit;
  if (outfit == CharacterOutfitPreset::AutoFromCharacter) {
    CharacterGenotypePreset cp{};
    if (parse_character_genotype_preset(genotype.preset_id, cp)) {
      outfit = default_outfit_for_character(cp);
    } else {
      outfit = (genome.sex == BiologicalSex::Male) ? CharacterOutfitPreset::LukasCouncilCoat
                                                   : CharacterOutfitPreset::HannahSurgeonScrubsVest;
    }
  }
  res.resolved_outfit = outfit;
  res.shader = evaluate_cloth_shader_uniforms(outfit);
  if (outfit == CharacterOutfitPreset::None) return res;

  const SkinSubstrate sub = merge_skin_substrate(skel);
  if (sub.pos.empty()) return res;

  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.78f, 1.30f);
  const NeckAnchor na = measure_neck_anchor(sub, h_scale);

  V3 eye_l{0.031f * h_scale, 1.621f * h_scale, 0.051f * h_scale};
  V3 eye_r{-0.031f * h_scale, 1.621f * h_scale, 0.051f * h_scale};
  if (opt.has_live_face_landmarks) {
    eye_l = {opt.live_face_landmarks.eye_l[0], opt.live_face_landmarks.eye_l[1], opt.live_face_landmarks.eye_l[2]};
    eye_r = {opt.live_face_landmarks.eye_r[0], opt.live_face_landmarks.eye_r[1], opt.live_face_landmarks.eye_r[2]};
  }

  ProceduralBoneMesh base_mesh{};
  ProceduralBoneMesh low_mesh{};
  ProceduralBoneMesh out_mesh{};

  // ============================================================================================
  // 1. `Clothing_BaseLayer` — Inner Shirt / Scrub Top / Knit Sweater / Flannel / Henley / Mid-Layer
  // ============================================================================================
  if (opt.include_base_layer) {
    base_mesh.fma_id = "BS_CLOTH_BASE";
    base_mesh.name = "Clothing_BaseLayer";
    base_mesh.material = BoneMaterialKind::ClothLayer1Shirt;
    base_mesh.hounsfield_units = -420.0f;

    GarmentSpec gs{};
    gs.y_bottom_h = 0.90f;
    gs.y_top_h = 1.47f;
    gs.offset_m = 0.0072f;
    gs.sleeve_ease_m = 0.0065f;
    gs.chest_bridge_01 = 0.80f;
    gs.hang_stiffness = 0.986f;
    gs.waist_flare_m = 0.013f;
    gs.hem_flare_m = 0.015f;
    gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt);

    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat:
      case CharacterOutfitPreset::JonasArcticParkaKnit:
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        gs.sleeve_min_y_h = 0.855f;
        gs.offset_m = 0.0092f;
        gs.sleeve_ease_m = 0.0085f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.010f;
        break;
      case CharacterOutfitPreset::ArtjomMechanicVest:
        gs.sleeve_min_y_h = 1.04f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.036f;
        gs.rolled_cuff_ring = true;
        break;
      case CharacterOutfitPreset::KemalGarageCoveralls:
        gs.sleeve_min_y_h = 1.22f;
        gs.y_bottom_h = 0.93f;
        gs.offset_m = 0.0090f;
        gs.sleeve_ease_m = 0.010f;
        gs.chest_bridge_01 = 0.82f;
        gs.hang_stiffness = 0.988f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.010f;
        break;
      case CharacterOutfitPreset::MarekWarehouseQuilted:
        gs.sleeve_min_y_h = 1.02f;  // Distinct rolled olive-tan plaid flannel sleeves
        gs.offset_m = 0.0088f;
        gs.sleeve_ease_m = 0.0115f;
        gs.rolled_cuff_ring = true;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.038f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::AnnaTafelCardiganApron:
        gs.sleeve_min_y_h = 0.92f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.038f;
        gs.chest_bridge_01 = 0.92f;
        gs.hang_stiffness = 0.992f;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.032f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::HannahSurgeonScrubsVest: {
        // First emit fitted dark-olive thermal long under-sleeves (`offset 0.0078m`, wrists `0.855`)
        GarmentSpec therm{};
        therm.arm_only_sleeves = true;
        therm.sleeve_min_y_h = 0.855f;
        therm.offset_m = 0.0078f;
        therm.sleeve_ease_m = 0.0055f;
        therm.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
        append_draped_garment(base_mesh, sub, na, therm, h_scale);

        // Then crisp white short-sleeve V-neck surgical scrub (`offset 0.0125m`, flat gravity drape!)
        gs.v_neck = true; gs.v_neck_depth_m = 0.072f;
        gs.sleeve_min_y_h = 1.24f;
        gs.y_bottom_h = 0.89f;
        gs.offset_m = 0.0125f;
        gs.sleeve_ease_m = 0.0120f;
        gs.chest_bridge_01 = 0.96f;
        gs.hang_stiffness = 0.995f;
        gs.waist_flare_m = 0.016f;
        break;
      }
      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
        gs.sleeve_min_y_h = 0.865f;
        gs.offset_m = 0.0068f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.025f;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.038f;
        gs.collar_clearance_m = 0.008f;
        break;
      case CharacterOutfitPreset::TimurRadioHoodieRig:
      case CharacterOutfitPreset::MaximHunterWaxedJacket:
      case CharacterOutfitPreset::NicoLinemanCopperJacket:
      case CharacterOutfitPreset::LeonCharcoalAnorak:
        gs.sleeve_min_y_h = 1.20f;
        gs.y_bottom_h = 0.95f;
        gs.offset_m = 0.0065f;
        break;
      case CharacterOutfitPreset::KatjaTraumaScrubs:
        gs.v_neck = true; gs.v_neck_depth_m = 0.068f;
        gs.sleeve_min_y_h = 1.24f;
        gs.y_bottom_h = 0.93f;
        gs.offset_m = 0.0098f;
        gs.sleeve_ease_m = 0.0110f;
        gs.chest_bridge_01 = 0.94f;
        gs.hang_stiffness = 0.994f;
        gs.waist_flare_m = 0.012f;
        break;
      case CharacterOutfitPreset::HannesElectricianApron:
        gs.sleeve_min_y_h = 1.04f;  // Rolled sleeves red-brown plaid flannel
        gs.offset_m = 0.0088f;
        gs.sleeve_ease_m = 0.0115f;
        gs.rolled_cuff_ring = true;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.038f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::MalikFpvTechVest:
      case CharacterOutfitPreset::OlafBrawlerLeatherVest:
        gs.sleeve_min_y_h = 1.22f;
        gs.y_bottom_h = 0.92f;
        gs.offset_m = 0.0086f;
        gs.sleeve_ease_m = 0.0105f;
        gs.chest_bridge_01 = 0.86f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::SabineLookoutParkaBraid:
        gs.sleeve_min_y_h = 0.88f;
        gs.y_bottom_h = 0.91f;
        gs.offset_m = 0.0115f;
        gs.sleeve_ease_m = 0.0110f;
        gs.chest_bridge_01 = 0.92f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.011f;
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        break;
      case CharacterOutfitPreset::JensWaxedFieldJacket:
        gs.sleeve_min_y_h = 0.88f;
        gs.y_bottom_h = 0.92f;
        gs.offset_m = 0.0082f;
        gs.v_neck = true; gs.v_neck_depth_m = 0.032f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::IngaPoliceTactical:
        gs.sleeve_min_y_h = 0.86f;
        gs.y_bottom_h = 0.90f;
        gs.offset_m = 0.0084f;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.042f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::ViktorArcticParka:
      case CharacterOutfitPreset::KarlHeinzHazardCoat:
        gs.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        gs.sleeve_min_y_h = 0.87f;
        gs.y_bottom_h = 0.91f;
        gs.offset_m = 0.0108f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.011f;
        break;
      case CharacterOutfitPreset::MartaHunterFleece:
        gs.sleeve_min_y_h = 0.88f;
        gs.y_bottom_h = 0.91f;
        gs.offset_m = 0.0088f;
        gs.collar_style = CollarStyle::TurnedDownShirtCollar;
        gs.collar_height_m = 0.038f;
        gs.collar_clearance_m = 0.009f;
        break;
      case CharacterOutfitPreset::DamirOutcastLeather:
        gs.sleeve_min_y_h = 1.20f;
        gs.y_bottom_h = 0.93f;
        gs.offset_m = 0.0078f;
        gs.collar_style = CollarStyle::RibbedCrewNeck;
        gs.collar_clearance_m = 0.008f;
        break;
      case CharacterOutfitPreset::MeiLinUndergroundScrubs:
        gs.v_neck = true; gs.v_neck_depth_m = 0.070f;
        gs.sleeve_min_y_h = 1.24f;
        gs.y_bottom_h = 0.90f;
        gs.offset_m = 0.0105f;
        gs.sleeve_ease_m = 0.0115f;
        gs.chest_bridge_01 = 0.94f;
        break;
      case CharacterOutfitPreset::KlaraWatchmaker1910:
      case CharacterOutfitPreset::FriedrichRegencyCoat1810:
        gs.sleeve_min_y_h = 0.87f;
        gs.y_bottom_h = 0.92f;
        gs.offset_m = 0.0076f;
        gs.collar_style = CollarStyle::StandingStormCollar;
        gs.collar_height_m = 0.044f;
        gs.collar_clearance_m = 0.008f;
        break;
      default:
        break;
    }

    append_draped_garment(base_mesh, sub, na, gs, h_scale);

    // Mid-Layer 1: Anna Hartmann's slate-grey Tafel canvas apron OVER her cream blouse and UNDER her open cardigan!
    if (outfit == CharacterOutfitPreset::AnnaTafelCardiganApron) {
      GarmentSpec ap{};
      ap.apron_bib_cut = true;
      ap.y_bottom_h = 0.68f;
      ap.y_top_h = 1.36f;
      ap.offset_m = 0.0145f;
      ap.chest_bridge_01 = 0.98f;
      ap.hang_stiffness = 0.998f;
      ap.waist_flare_m = 0.016f;
      ap.hem_flare_m = 0.022f;
      ap.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
      append_draped_garment(base_mesh, sub, na, ap, h_scale);
    }

    // Mid-Layer 2: Doc's charcoal-brown herringbone tweed waistcoat strictly tucked INSIDE his long navy coat!
    if (outfit == CharacterOutfitPreset::DocPhysicianCoatWaistcoat) {
      GarmentSpec ws{};
      ws.y_bottom_h = 0.95f;
      ws.y_top_h = 1.44f;
      ws.sleeve_min_y_h = 2.0f;
      ws.v_neck = true; ws.v_neck_depth_m = 0.138f;
      ws.offset_m = 0.0122f;
      ws.chest_bridge_01 = 0.88f;
      ws.hang_stiffness = 0.988f;
      ws.waist_flare_m = 0.005f;
      ws.hem_flare_m = 0.004f;
      ws.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
      append_draped_garment(base_mesh, sub, na, ws, h_scale);
    }

    if (!base_mesh.positions.empty()) {
      res.total_vertices_added += base_mesh.positions.size() / 3u;
      res.total_triangles_added += base_mesh.indices.size() / 3u;
      ++res.layers_built;
    }
  }

  // ============================================================================================
  // 2. `Clothing_LowerLayer` — Jeans, Cargo Trousers & Garage Coveralls
  // ============================================================================================
  if (opt.include_lower_layer) {
    low_mesh.fma_id = "BS_CLOTH_LOWER";
    low_mesh.name = "Clothing_LowerLayer";
    low_mesh.material = BoneMaterialKind::ClothLayer2Trousers;
    low_mesh.hounsfield_units = -380.0f;

    GarmentSpec ls{};
    ls.is_lower_garment = true;
    ls.y_top_h = 1.035f;
    ls.y_bottom_h = 0.125f;
    ls.offset_m = 0.0120f;
    ls.fold_amp_m = 0.0032f;
    ls.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer2Trousers);
    append_draped_garment(low_mesh, sub, na, ls, h_scale);

    if (!low_mesh.positions.empty()) {
      res.total_vertices_added += low_mesh.positions.size() / 3u;
      res.total_triangles_added += low_mesh.indices.size() / 3u;
      ++res.layers_built;
    }
  }

  // ============================================================================================
  // 3. `Clothing_OuterLayer` — Tailored Coats, Jackets, Parkas, Hoodies, Vests & Chunky Cardigan
  // ============================================================================================
  if (opt.include_outer_layer) {
    out_mesh.fma_id = "BS_CLOTH_OUTER";
    out_mesh.name = "Clothing_OuterLayer";
    out_mesh.material = BoneMaterialKind::ClothLayer0Heavy;
    out_mesh.hounsfield_units = -360.0f;

    GarmentSpec os{};
    os.offset_m = 0.0175f;
    os.sleeve_ease_m = 0.0145f;
    os.chest_bridge_01 = 0.94f;
    os.hang_stiffness = 0.996f;
    os.waist_flare_m = 0.018f;
    os.hem_flare_m = 0.022f;
    os.fold_amp_m = 0.0036f;
    os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);

    bool emit_outer = true;
    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat:
        os.y_bottom_h = 0.83f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.056f;
        os.offset_m = 0.0185f; os.sleeve_ease_m = 0.0155f;
        os.emit_lapel_buttons = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.052f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::ArtjomMechanicVest:
        os.y_bottom_h = 0.89f; os.y_top_h = 1.47f; os.sleeve_min_y_h = 1.06f;
        os.open_front = true; os.front_gap_m = 0.040f;
        os.offset_m = 0.0165f; os.sleeve_ease_m = 0.0135f;
        os.rolled_cuff_ring = true;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.044f; os.collar_clearance_m = 0.015f;
        break;
      case CharacterOutfitPreset::KemalGarageCoveralls:
        emit_outer = false;
        break;
      case CharacterOutfitPreset::MarekWarehouseQuilted:
        os.y_bottom_h = 0.90f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.036f;
        os.offset_m = 0.0205f;
        os.collar_style = CollarStyle::StandingStormCollar;
        os.collar_height_m = 0.042f; os.collar_clearance_m = 0.017f;
        break;
      case CharacterOutfitPreset::AnnaTafelCardiganApron:
        // Warm mustard-terracotta chunky knit cardigan (`ClothLayer0Cotton = 188u` reads `uClothColor0`!)
        // draped OPEN outside her cream blouse AND slate-grey Tafel apron!
        os.y_bottom_h = 0.78f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 0.87f;
        os.open_front = true; os.front_gap_m = 0.092f;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton);
        os.offset_m = 0.0235f; os.sleeve_ease_m = 0.0145f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.028f;
        os.collar_style = CollarStyle::DrapedShawlCollar;
        os.collar_clearance_m = 0.017f;
        break;
      case CharacterOutfitPreset::TimurRadioHoodieRig:
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Cotton);
        os.offset_m = 0.0175f; os.sleeve_ease_m = 0.0165f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.056f; os.collar_clearance_m = 0.015f;
        os.hood_drawstrings = true;
        break;
      case CharacterOutfitPreset::HannahSurgeonScrubsVest:
        os.y_bottom_h = 0.91f; os.y_top_h = 1.45f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.068f;
        os.offset_m = 0.0205f;
        os.chest_bridge_01 = 0.98f; os.hang_stiffness = 0.998f;
        os.waist_flare_m = 0.020f; os.hem_flare_m = 0.022f;
        break;
      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat:
        os.y_bottom_h = 0.60f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.068f;
        os.offset_m = 0.0230f; os.sleeve_ease_m = 0.0160f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.032f;
        os.emit_lapel_buttons = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.054f; os.collar_clearance_m = 0.019f;
        break;
      case CharacterOutfitPreset::JonasArcticParkaKnit:
        os.y_bottom_h = 0.72f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = true; os.front_gap_m = 0.062f;
        os.offset_m = 0.0210f; os.sleeve_ease_m = 0.0180f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.028f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.064f; os.collar_clearance_m = 0.019f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);  // Thick cream sherpa fleece collar & hood!
        break;
      case CharacterOutfitPreset::MaximHunterWaxedJacket:
        os.y_bottom_h = 0.85f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.offset_m = 0.0180f; os.sleeve_ease_m = 0.0155f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.048f; os.collar_clearance_m = 0.018f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);  // Waxed corduroy outer collar!
        break;
      case CharacterOutfitPreset::NicoLinemanCopperJacket:
        os.y_bottom_h = 0.86f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.87f;
        os.open_front = false;
        os.offset_m = 0.0180f; os.sleeve_ease_m = 0.0160f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.052f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::LeonCharcoalAnorak:
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = false;
        os.offset_m = 0.0175f; os.sleeve_ease_m = 0.0160f;
        os.collar_style = CollarStyle::StandingStormCollar;
        os.collar_height_m = 0.068f; os.collar_clearance_m = 0.014f;  // Iconic tall structured storm collar!
        break;
      case CharacterOutfitPreset::KatjaTraumaScrubs:
        emit_outer = false;
        break;
      case CharacterOutfitPreset::HannesElectricianApron:
        // Heavy weathered saddle-brown leather electrician bib apron worn over rolled plaid flannel!
        os.apron_bib_cut = true;
        os.y_bottom_h = 0.64f; os.y_top_h = 1.38f;
        os.offset_m = 0.0170f;
        os.chest_bridge_01 = 0.98f; os.hang_stiffness = 0.998f;
        os.waist_flare_m = 0.018f; os.hem_flare_m = 0.024f;
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
        break;
      case CharacterOutfitPreset::MalikFpvTechVest:
        os.y_bottom_h = 0.91f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.056f;
        os.offset_m = 0.0185f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.036f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::OlafBrawlerLeatherVest:
        os.y_bottom_h = 0.92f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.068f;
        os.offset_m = 0.0175f;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy);
        break;
      case CharacterOutfitPreset::SabineLookoutParkaBraid:
        os.y_bottom_h = 0.78f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.87f;
        os.open_front = true; os.front_gap_m = 0.072f;
        os.offset_m = 0.0210f; os.sleeve_ease_m = 0.0165f;
        os.waist_flare_m = 0.020f; os.hem_flare_m = 0.026f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.056f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::JensWaxedFieldJacket:
        os.y_bottom_h = 0.84f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = true; os.front_gap_m = 0.058f;
        os.offset_m = 0.0190f; os.sleeve_ease_m = 0.0160f;
        os.emit_lapel_buttons = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.048f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::IngaPoliceTactical:
        // Fitted matte-black sleeveless tactical MOLLE vest over navy Polizei uniform shirt
        os.y_bottom_h = 0.96f; os.y_top_h = 1.44f; os.sleeve_min_y_h = 2.0f;
        os.open_front = false;
        os.offset_m = 0.0195f;
        os.chest_bridge_01 = 0.96f;
        break;
      case CharacterOutfitPreset::ViktorArcticParka:
        // Heavy sand-cream winter parka with warm shearling hood collar
        os.y_bottom_h = 0.74f; os.y_top_h = 1.49f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.022f;
        os.offset_m = 0.0255f; os.sleeve_ease_m = 0.0195f;
        os.waist_flare_m = 0.022f; os.hem_flare_m = 0.028f;
        os.collar_style = CollarStyle::DrapedHoodieHood;
        os.collar_height_m = 0.068f; os.collar_clearance_m = 0.020f;
        os.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        break;
      case CharacterOutfitPreset::MartaHunterFleece:
        // Cream shearling/fleece sleeveless hunter vest worn open over olive plaid flannel
        os.y_bottom_h = 0.90f; os.y_top_h = 1.46f; os.sleeve_min_y_h = 2.0f;
        os.open_front = true; os.front_gap_m = 0.054f;
        os.offset_m = 0.0195f;
        os.collar_style = CollarStyle::StandingStormCollar;
        os.collar_height_m = 0.040f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::DamirOutcastLeather:
        // Distressed maroon-brown biker leather jacket worn open with notched collar
        os.y_bottom_h = 0.87f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.062f;
        os.offset_m = 0.0180f; os.sleeve_ease_m = 0.0145f;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.050f; os.collar_clearance_m = 0.016f;
        break;
      case CharacterOutfitPreset::MeiLinUndergroundScrubs:
        // Open stone-gray utility field jacket draped over seafoam surgical scrubs
        os.y_bottom_h = 0.80f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.86f;
        os.open_front = true; os.front_gap_m = 0.074f;
        os.offset_m = 0.0200f; os.sleeve_ease_m = 0.0155f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.048f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::KarlHeinzHazardCoat:
        // Heavy dark-charcoal bunker/firefighter coat over chunky gray knit sweater
        os.y_bottom_h = 0.78f; os.y_top_h = 1.48f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.056f;
        os.offset_m = 0.0220f; os.sleeve_ease_m = 0.0175f;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.052f; os.collar_clearance_m = 0.018f;
        break;
      case CharacterOutfitPreset::KlaraWatchmaker1910:
        // Tailored 1910 burgundy Edwardian wool bodice jacket (buttons down center)
        os.y_bottom_h = 0.85f; os.y_top_h = 1.47f; os.sleeve_min_y_h = 0.87f;
        os.open_front = true; os.front_gap_m = 0.020f;
        os.offset_m = 0.0160f; os.sleeve_ease_m = 0.0135f;
        os.emit_lapel_buttons = true;
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.042f; os.collar_clearance_m = 0.014f;
        break;
      case CharacterOutfitPreset::FriedrichRegencyCoat1810:
        // Long tailored 1810 Prussian-navy Regency double-breasted frock coat
        os.y_bottom_h = 0.56f; os.y_top_h = 1.49f; os.sleeve_min_y_h = 0.855f;
        os.open_front = true; os.front_gap_m = 0.052f;
        os.offset_m = 0.0195f; os.sleeve_ease_m = 0.0145f;
        os.waist_flare_m = 0.016f; os.hem_flare_m = 0.036f;
        os.emit_lapel_buttons = true;
        os.button_mat = static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware);
        os.collar_style = CollarStyle::TurnedDownShirtCollar;
        os.collar_height_m = 0.062f; os.collar_clearance_m = 0.018f;
        break;
      default:
        break;
    }

    if (emit_outer) {
      append_draped_garment(out_mesh, sub, na, os, h_scale);

      // Character-specific tailored 3D pockets, gaiter & stitched stripes mounted flush on live outer mesh!
      if (outfit == CharacterOutfitPreset::MalikFpvTechVest || outfit == CharacterOutfitPreset::JensWaxedFieldJacket) {
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.095f, 1.28f, 0.036f, 0.042f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.105f, 1.04f, 0.042f, 0.048f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
        if (outfit == CharacterOutfitPreset::JensWaxedFieldJacket) {
          // Chunky olive ribbed wool knit neck snood/scarf wrapped warmly around Jens's neck!
          GarmentSpec snood{};
          snood.collar_style = CollarStyle::StandingStormCollar;
          snood.collar_height_m = 0.068f;
          snood.collar_clearance_m = 0.013f;
          snood.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
          emit_tailored_collar(out_mesh, na, snood, h_scale);
        }
      } else if (outfit == CharacterOutfitPreset::MaximHunterWaxedJacket) {
        // Inner dark charcoal ribbed wool neck gaiter hugging Maxim's neck inside the corduroy jacket collar!
        GarmentSpec gaiter{};
        gaiter.collar_style = CollarStyle::StandingStormCollar;
        gaiter.collar_height_m = 0.060f;
        gaiter.collar_clearance_m = 0.008f;
        gaiter.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Knit);
        emit_tailored_collar(out_mesh, na, gaiter, h_scale);
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.092f, 1.28f, 0.036f, 0.044f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearLeather));
        }
      } else if (outfit == CharacterOutfitPreset::ArtjomMechanicVest) {
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.102f, 1.29f, 0.036f, 0.044f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
      } else if (outfit == CharacterOutfitPreset::LukasCouncilCoat) {
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.118f, 0.96f, 0.044f, 0.052f, h_scale, os.primary_mat, 0u);
        }
      } else if (outfit == CharacterOutfitPreset::MarekWarehouseQuilted ||
                 outfit == CharacterOutfitPreset::HannahSurgeonScrubsVest ||
                 outfit == CharacterOutfitPreset::JonasArcticParkaKnit) {
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.106f, 1.02f, 0.042f, 0.050f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
      } else if (outfit == CharacterOutfitPreset::NicoLinemanCopperJacket) {
        // Razor-sharp stitched 3D faded-yellow high-voltage sleeve bands (ZERO jagged triangle stair-steps!)
        emit_sleeve_hv_stripes(out_mesh, out_mesh, h_scale, static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(out_mesh, out_mesh, sx * 0.095f, 1.27f, 0.036f, 0.042f, h_scale,
                            os.primary_mat, static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware));
        }
      } else if (outfit == CharacterOutfitPreset::TimurRadioHoodieRig) {
        // Front hoodie kangaroo hand-warmer pocket
        emit_patch_pocket(out_mesh, out_mesh, 0.0f, 0.99f, 0.095f, 0.054f, h_scale, os.primary_mat, 0u);
      } else if (outfit == CharacterOutfitPreset::KarlHeinzHazardCoat) {
        // Dual high-visibility yellow reflective hazard stripes around sleeves & coat chest!
        emit_sleeve_hv_stripes(out_mesh, out_mesh, h_scale, static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent));
      } else if (outfit == CharacterOutfitPreset::KlaraWatchmaker1910) {
        // Saddle-brown leather multi-pocket watchmaker's waist apron layered over burgundy Edwardian jacket & skirt!
        GarmentSpec wap{};
        wap.apron_bib_cut = true;
        wap.y_bottom_h = 0.68f;
        wap.y_top_h = 1.04f;
        wap.offset_m = 0.0245f;
        wap.chest_bridge_01 = 0.92f;
        wap.primary_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        append_draped_garment(out_mesh, sub, na, wap, h_scale);
      } else if (outfit == CharacterOutfitPreset::FriedrichRegencyCoat1810) {
        // Cream silk Regency cravat/neckcloth folded high at throat inside the Prussian-navy frock coat!
        GarmentSpec cravat{};
        cravat.collar_style = CollarStyle::StandingStormCollar;
        cravat.collar_height_m = 0.064f;
        cravat.collar_clearance_m = 0.011f;
        cravat.collar_mat = static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent);
        emit_tailored_collar(out_mesh, na, cravat, h_scale);
      }
    }

    if (!out_mesh.positions.empty()) {
      res.total_vertices_added += out_mesh.positions.size() / 3u;
      res.total_triangles_added += out_mesh.indices.size() / 3u;
      ++res.layers_built;
    }
  }

  // Reference outer-most surface for flush prop placement!
  const ProceduralBoneMesh& live_chest_ref = !out_mesh.positions.empty() ? out_mesh : base_mesh;
  auto live_z = [&](float x_h, float y_h, float pad_m = 0.005f) -> float {
    return sample_garment_front_z(live_chest_ref, x_h * h_scale, y_h * h_scale, h_scale, 0.140f * h_scale) +
           pad_m * h_scale;
  };

  // ============================================================================================
  // 4. `Clothing_Footwear` — Sculpted Leather Work/Field/Clinical Boots
  // ============================================================================================
  if (opt.include_footwear) {
    ProceduralBoneMesh boot_mesh{};
    boot_mesh.fma_id = "BS_CLOTH_BOOTS";
    boot_mesh.name = "Clothing_Footwear";
    boot_mesh.material = BoneMaterialKind::GearLeather;
    boot_mesh.hounsfield_units = -180.0f;

    emit_sculpted_boots(boot_mesh, skel, h_scale, static_cast<uint8_t>(BoneMaterialKind::GearLeather));
    if (!boot_mesh.positions.empty()) {
      res.total_vertices_added += boot_mesh.positions.size() / 3u;
      res.total_triangles_added += boot_mesh.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(boot_mesh));
    }
  }

  // ============================================================================================
  // 5. `Clothing_Props` — Curated 3D Signature Character Props Mounted Flush on Live Garments!
  // ============================================================================================
  if (opt.include_props) {
    ProceduralBoneMesh props{};
    props.fma_id = "BS_CLOTH_PROPS";
    props.name = "Clothing_Props";
    props.material = BoneMaterialKind::GearMetalHardware;
    props.hounsfield_units = 1200.0f;

    switch (outfit) {
      case CharacterOutfitPreset::LukasCouncilCoat: {
        // Green-gold Union Council shield emblem with gold rim flush on left wool coat chest!
        const float bz = live_z(0.112f, 1.325f, 0.004f);
        emit_box(props, {0.112f * h_scale, 1.325f * h_scale, bz},
                 {0.98f, 0, -0.18f}, {0, 1, 0}, {0.18f, 0, 0.98f},
                 {0.017f * h_scale, 0.021f * h_scale, 0.0032f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.94f);
        emit_box(props, {0.112f * h_scale, 1.325f * h_scale, bz + 0.0022f * h_scale},
                 {0.98f, 0, -0.18f}, {0, 1, 0}, {0.18f, 0, 0.98f},
                 {0.012f * h_scale, 0.015f * h_scale, 0.0018f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        // Leather belt on trousers/sweater (inside open coat!) + BaunaMesh belt radio & whip antenna
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 1.01f, 0.005f, false, true);
        const float rz = sample_garment_front_z(low_mesh, -0.145f * h_scale, 0.99f * h_scale, h_scale, 0.085f * h_scale);
        emit_box(props, {-0.145f * h_scale, 0.99f * h_scale, rz + 0.018f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.020f * h_scale, 0.048f * h_scale, 0.015f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 1u, 0.80f);
        emit_cylinder(props, {-0.155f * h_scale, 1.035f * h_scale, rz + 0.018f * h_scale},
                      {-0.155f * h_scale, 1.185f * h_scale, rz + 0.018f * h_scale},
                      0.0025f * h_scale, 0.0018f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.90f);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::ArtjomMechanicVest: {
        // Clear safety goggles resting cleanly on forehead + elastic strap + steel vernier caliper & yellow Zollstock!
        const float gy = eye_l.y + 0.056f * h_scale;
        const float gz = eye_l.z + 0.046f * h_scale;
        for (float sx : {1.0f, -1.0f}) {
          emit_box(props, {sx * 0.032f * h_scale, gy, gz - 0.004f * h_scale},
                   {1, 0, -sx * 0.25f}, {0, 1, 0}, {sx * 0.25f, 0, 1},
                   {0.029f * h_scale, 0.016f * h_scale, 0.005f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.96f);
        }
        std::vector<V3> gstrap;
        for (int i = 0; i < 24; ++i) {
          const float a = 2.0f * kPi * static_cast<float>(i) / 24.0f;
          gstrap.push_back({std::sin(a) * 0.090f * h_scale, gy - 0.005f * h_scale,
                            (eye_l.z - 0.056f * h_scale) + std::cos(a) * 0.106f * h_scale});
        }
        emit_tube(props, gstrap, 0.0032f * h_scale, 0.0095f * h_scale, 8, true,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 4u, 0.78f);
        // Steel vernier caliper + yellow wooden Zollstock protruding crisply from left chest pocket!
        const float pz = live_z(0.102f, 1.335f, 0.008f);
        emit_box(props, {0.094f * h_scale, 1.345f * h_scale, pz},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.0065f * h_scale, 0.038f * h_scale, 0.0032f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
        emit_box(props, {0.114f * h_scale, 1.340f * h_scale, pz},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.0085f * h_scale, 0.032f * h_scale, 0.0048f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.92f);
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 1.00f, 0.005f, false, true);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::KemalGarageCoveralls: {
        // Thick outward-wound dark-graphite coverall sleeves wrapped & knotted cleanly around waist/hips
        // (NO floating belt buckle clipping through his olive T-shirt!) + red shop rag + steel wrench!
        const float y_k = 0.985f * h_scale;
        std::vector<V3> knot_wrap;
        constexpr int kKW = 36;
        for (int i = 0; i < kKW; ++i) {
          const float a = -kPi + static_cast<float>(i) / static_cast<float>(kKW) * 2.0f * kPi;
          const float sx_p = std::sin(a), cz_p = std::cos(a);
          const float r_ref = std::hypot(sx_p * 0.185f, cz_p * 0.148f) * h_scale;
          knot_wrap.push_back({sx_p * r_ref, y_k + 0.007f * std::sin(a * 3.0f) * h_scale,
                               0.015f * h_scale + cz_p * r_ref});
        }
        emit_tube(props, knot_wrap, 0.025f * h_scale, 0.030f * h_scale, 10, true,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.82f);
        const float kz = sample_garment_front_z(base_mesh, 0.0f, y_k, h_scale, 0.148f * h_scale) + 0.026f * h_scale;
        // Central thick sleeve knot + twin hanging cuffed sleeve tails!
        emit_box(props, {0.0f, y_k - 0.006f * h_scale, kz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.034f * h_scale, 0.028f * h_scale, 0.024f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.80f);
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.028f * h_scale, y_k - 0.012f * h_scale, kz},
                     {sx * 0.056f * h_scale, y_k - 0.095f * h_scale, kz - 0.006f * h_scale},
                     {sx * 0.068f * h_scale, y_k - 0.175f * h_scale, kz - 0.014f * h_scale}},
                    0.021f * h_scale, 0.015f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer0Heavy), 1u, 0.78f, true);
        }
        emit_box(props, {-0.185f * h_scale, 0.89f * h_scale, 0.045f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.016f * h_scale, 0.068f * h_scale, 0.022f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.86f);
        emit_cylinder(props, {0.185f * h_scale, 0.86f * h_scale, 0.045f * h_scale},
                      {0.192f * h_scale, 1.02f * h_scale, 0.055f * h_scale},
                      0.007f * h_scale, 0.008f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::MarekWarehouseQuilted: {
        // Yellow carpenter's pencil tucked crisply behind right ear + belt & metallic warehouse keyring!
        const V3 ear_r{-0.082f * h_scale, eye_r.y + 0.012f * h_scale, eye_r.z - 0.065f * h_scale};
        emit_cylinder(props, ear_r + V3{-0.005f * h_scale, -0.022f * h_scale, -0.058f * h_scale},
                      ear_r + V3{-0.002f * h_scale, 0.024f * h_scale, 0.058f * h_scale},
                      0.0042f * h_scale, 0.0038f * h_scale, 6, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 4u, 0.94f);
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 1.00f, 0.005f, false, true);
        emit_cylinder(props, {-0.172f * h_scale, 0.96f * h_scale, 0.055f * h_scale},
                      {-0.172f * h_scale, 0.92f * h_scale, 0.055f * h_scale},
                      0.012f * h_scale, 0.010f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 3u;
        break;
      }

      case CharacterOutfitPreset::AnnaTafelCardiganApron: {
        // Tafel canvas apron halter neck strap + central utility chest/hip pockets mounted flush on apron!
        std::vector<V3> neck_strap;
        for (int i = 0; i <= 18; ++i) {
          const float u = static_cast<float>(i) / 18.0f;
          const float ang = -0.32f * kPi + u * 1.64f * kPi;
          neck_strap.push_back({na.cx + std::sin(ang) * (na.rx + 0.018f * h_scale),
                                1.36f * h_scale + 0.112f * std::sin(u * kPi) * h_scale,
                                na.cz + std::cos(ang) * (na.rz + 0.022f * h_scale)});
        }
        emit_tube(props, neck_strap, 0.0040f * h_scale, 0.0115f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f, true);
        // Front slate canvas apron pockets (flush onto `base_mesh`, which contains the apron!)
        for (float sx : {-1.0f, 1.0f}) {
          emit_patch_pocket(props, base_mesh, sx * 0.058f, 0.97f, 0.044f, 0.052f, h_scale,
                            static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 0u);
        }
        // Wooden clothes pegs / notebook edge tucked neatly into right apron pocket!
        const float pz = sample_garment_front_z(base_mesh, -0.058f * h_scale, 1.025f * h_scale, h_scale, 0.145f * h_scale);
        emit_box(props, {-0.058f * h_scale, 1.032f * h_scale, pz + 0.009f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.024f * h_scale, 0.022f * h_scale, 0.004f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer1Shirt), 1u, 0.90f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::TimurRadioHoodieRig: {
        // Studio boom-mic headphones resting visibly around neck (OUTSIDE hoodie collar!) +
        // Olive BaunaMesh tactical chest rig with angled shoulder harness straps, 3 flap pouches & dual SMA whips!
        const float hy = na.y_base + 0.024f * h_scale;
        std::vector<V3> hband;
        for (int i = 0; i <= 18; ++i) {
          const float u = static_cast<float>(i) / 18.0f;
          const float a = 0.24f * kPi + u * 1.52f * kPi;
          hband.push_back({na.cx + std::sin(a) * (na.rx + 0.036f * h_scale),
                           hy - 0.012f * std::cos(a) * h_scale,
                           na.cz + std::cos(a) * (na.rz + 0.040f * h_scale)});
        }
        emit_tube(props, hband, 0.0075f * h_scale, 0.0130f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.80f, true);
        for (float sx : {-1.0f, 1.0f}) {
          const V3 cup{na.cx + sx * (na.rx + 0.026f * h_scale), hy - 0.008f * h_scale, na.cz + na.rz + 0.032f * h_scale};
          emit_cylinder(props, cup - V3{sx * 0.018f * h_scale, 0, 0}, cup + V3{sx * 0.018f * h_scale, 0, 0},
                        0.036f * h_scale, 0.033f * h_scale, 18, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 3u, 0.78f);
          // Angled olive-grey chest rig shoulder harness straps curving cleanly over shoulders!
          std::vector<V3> hstrap;
          for (int k = 0; k <= 12; ++k) {
            const float u = static_cast<float>(k) / 12.0f;
            const float over = smoothstep01(0.74f, 1.0f, u);
            const float xh = sx * (0.072f + 0.056f * std::min(1.0f, u * 1.25f));
            const float yh = 1.27f + 0.190f * std::min(1.0f, u * 1.20f) - 0.040f * over;
            const float zh_f = live_z(xh, yh, 0.006f);
            const float zh = zh_f * (1.0f - over) + (-0.065f * h_scale) * over;
            hstrap.push_back({xh * h_scale, yh * h_scale, zh});
          }
          emit_tube(props, hstrap, 0.0042f * h_scale, 0.0155f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f, true);
        }
        // Swivel boom mic projecting cleanly from left earcup
        emit_tube(props,
                  {{na.cx + (na.rx + 0.034f * h_scale), hy - 0.006f * h_scale, na.cz + na.rz + 0.050f * h_scale},
                   {na.cx + 0.072f * h_scale, hy + 0.026f * h_scale, na.cz + na.rz + 0.105f * h_scale}},
                  0.0028f * h_scale, 0.0028f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 3u, 0.86f, true);
        // Backing chest rig platform + 3 structured olive radio pouches w/ top flaps & dual SMA whip antennas!
        const float rig_z = live_z(0.0f, 1.22f, 0.008f);
        emit_box(props, {0.0f, 1.22f * h_scale, rig_z}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.108f * h_scale, 0.062f * h_scale, 0.008f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.76f);
        for (int pi = -1; pi <= 1; ++pi) {
          const float px = static_cast<float>(pi) * 0.064f * h_scale;
          const float pz_i = live_z(static_cast<float>(pi) * 0.064f, 1.22f, 0.022f);
          emit_box(props, {px, 1.22f * h_scale, pz_i},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.027f * h_scale, 0.054f * h_scale, 0.018f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.84f);
          emit_box(props, {px, 1.258f * h_scale, pz_i + 0.004f * h_scale},
                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.028f * h_scale, 0.018f * h_scale, 0.019f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.88f);
        }
        for (float sx : {0.072f, -0.072f}) {
          const float az = live_z(sx, 1.27f, 0.022f);
          emit_cylinder(props, {sx * h_scale, 1.27f * h_scale, az},
                        {sx * 1.08f * h_scale, 1.48f * h_scale, az - 0.006f * h_scale},
                        0.0026f * h_scale, 0.0018f * h_scale, 8, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.88f);
        }
        res.prop_primitives += 13u;
        break;
      }

      case CharacterOutfitPreset::HannahSurgeonScrubsVest: {
        // Iconic Dual-Head Medical Stethoscope draped naturally in parallel over clavicles/vest (ZERO chest X-cross!)
        std::vector<V3> steth;
        for (int i = 0; i <= 24; ++i) {
          const float u = static_cast<float>(i) / 24.0f;
          const float a = 0.24f * kPi + u * 1.52f * kPi;
          const float drop = (u < 0.24f || u > 0.76f)
                                 ? (0.135f * h_scale * (1.0f - std::min(u, 1.0f - u) / 0.24f))
                                 : 0.0f;
          const float x = na.cx + std::sin(a) * (na.rx + 0.026f * h_scale);
          const float y = na.y_base + 0.012f * h_scale - drop;
          float z = na.cz + std::cos(a) * (na.rz + 0.028f * h_scale);
          if (std::cos(a) > 0.2f && y < 1.42f * h_scale) {
            z = std::max(z, sample_garment_front_z(live_chest_ref, x, y, h_scale, z) + 0.007f * h_scale);
          }
          steth.push_back({x, y, z});
        }
        emit_tube(props, steth, 0.0046f * h_scale, 0.0046f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        // Dual-head stainless steel chestpiece flush on left trauma vest chest!
        const V3 cp{0.088f * h_scale, 1.310f * h_scale, live_z(0.088f, 1.310f, 0.010f)};
        emit_cylinder(props, cp - V3{0, 0, 0.004f * h_scale}, cp + V3{0, 0, 0.008f * h_scale},
                      0.021f * h_scale, 0.021f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        // Brushed steel binaurals resting on right chest
        const V3 bin{-0.088f * h_scale, 1.315f * h_scale, live_z(-0.088f, 1.315f, 0.010f)};
        emit_cylinder(props, bin, bin + V3{-0.012f * h_scale, -0.042f * h_scale, 0.004f * h_scale},
                      0.0032f * h_scale, 0.0032f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.95f);
        emit_cylinder(props, bin, bin + V3{0.014f * h_scale, -0.040f * h_scale, 0.004f * h_scale},
                      0.0032f * h_scale, 0.0032f * h_scale, 8, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.95f);
        // Waist utility belt cleanly OUTSIDE live trauma vest & scrub!
        emit_waist_belt_over_garments(props, sub, &out_mesh, &base_mesh, h_scale, 1.00f, 0.006f, false, true);
        // Folded pale-blue nitrile surgical gloves draped cleanly over right belt (4 contoured finger folds!)
        const float gz = live_z(-0.082f, 0.945f, 0.012f);
        for (int fi = 0; fi < 4; ++fi) {
          const float fx = (-0.102f + static_cast<float>(fi) * 0.013f) * h_scale;
          emit_tube(props,
                    {{fx, 0.995f * h_scale, gz + 0.004f * h_scale},
                     {fx + 0.003f * h_scale, 0.935f * h_scale, gz + 0.008f * h_scale},
                     {fx + 0.005f * h_scale, 0.875f * h_scale, gz + 0.003f * h_scale}},
                    0.0085f * h_scale, 0.0068f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.92f, true);
        }
        res.prop_primitives += 9u;
        break;
      }

      case CharacterOutfitPreset::DocPhysicianCoatWaistcoat: {
        // Tortoiseshell eyeglasses w/ AR lenses (clean temples, no hanging cords) + 5 waistcoat brass buttons + wristwatch!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, true, false);
        for (int bi = 0; bi < 5; ++bi) {
          const float by = (1.24f - static_cast<float>(bi) * 0.048f) * h_scale;
          const float bz = sample_garment_front_z(base_mesh, 0.0f, by, h_scale, 0.138f * h_scale);
          emit_cylinder(props, {0.0f, by, bz + 0.002f * h_scale}, {0.0f, by, bz + 0.007f * h_scale},
                        0.0056f * h_scale, 0.0056f * h_scale, 10, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.94f);
        }
        const V3 wr_l{0.250f * h_scale, 0.855f * h_scale, 0.005f * h_scale};
        emit_cylinder(props, wr_l + V3{0.020f * h_scale, 0, 0}, wr_l + V3{0.028f * h_scale, 0, 0},
                      0.016f * h_scale, 0.016f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 10u, 0.96f);
        res.prop_primitives += 8u;
        break;
      }

      case CharacterOutfitPreset::JonasArcticParkaKnit: {
        // Thin metal wire-rimmed eyeglasses + surface-conformed diagonal canvas field satchel strap!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, false, false);
        std::vector<V3> strap;
        constexpr int kST = 16;
        for (int k = 0; k <= kST; ++k) {
          const float u = static_cast<float>(k) / static_cast<float>(kST);
          const float xh = 0.118f - u * 0.305f;
          const float yh = 1.445f - u * 0.555f;
          const float zf = live_z(xh, yh, 0.008f);
          const float z_hip = 0.022f * h_scale;
          const float z = zf * (1.0f - smoothstep01(0.75f, 1.0f, u)) + z_hip * smoothstep01(0.75f, 1.0f, u);
          strap.push_back({xh * h_scale, yh * h_scale, z});
        }
        emit_tube(props, strap, 0.0048f * h_scale, 0.020f * h_scale, 8, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.82f, true);
        emit_box(props, {-0.215f * h_scale, 0.845f * h_scale, 0.010f * h_scale},
                 {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.038f * h_scale, 0.095f * h_scale, 0.092f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.82f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::MaximHunterWaxedJacket: {
        // Chest binoculars hanging cleanly on a leather neck strap + brass cartridge belt OUTSIDE waxed jacket + rifle!
        const float bin_z = live_z(0.0f, 1.235f, 0.032f);
        const V3 bin_c{0.0f, 1.235f * h_scale, bin_z};
        // Visible leather binocular neck strap looping cleanly behind collar!
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> bstrap;
          for (int k = 0; k <= 10; ++k) {
            const float u = static_cast<float>(k) / 10.0f;
            const float xh = sx * (0.036f + 0.050f * u);
            const float yh = 1.275f + 0.175f * u;
            bstrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.009f)});
          }
          emit_tube(props, bstrap, 0.0032f * h_scale, 0.0068f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f, true);
          emit_cylinder(props, bin_c + V3{sx * 0.032f * h_scale, 0.048f * h_scale, 0.0f},
                        bin_c + V3{sx * 0.038f * h_scale, -0.056f * h_scale, 0.006f * h_scale},
                        0.018f * h_scale, 0.026f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
          emit_cylinder(props, bin_c + V3{sx * 0.038f * h_scale, -0.054f * h_scale, 0.006f * h_scale},
                        bin_c + V3{sx * 0.038f * h_scale, -0.059f * h_scale, 0.006f * h_scale},
                        0.022f * h_scale, 0.022f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        }
        emit_box(props, bin_c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.032f * h_scale, 0.016f * h_scale, 0.014f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        // Leather cartridge belt + brass rounds wrapped strictly OUTSIDE the live olive hunting jacket!
        emit_waist_belt_over_garments(props, sub, &out_mesh, &low_mesh, h_scale, 0.99f, 0.006f, true, true);
        // Classic wood-stock bolt-action rifle slung diagonally behind back
        emit_cylinder(props, {-0.14f * h_scale, 0.96f * h_scale, -0.168f * h_scale},
                      {0.145f * h_scale, 1.66f * h_scale, -0.155f * h_scale},
                      0.010f * h_scale, 0.009f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        emit_box(props, {-0.08f * h_scale, 1.12f * h_scale, -0.168f * h_scale},
                 {0.93f, -0.37f, 0}, {0.37f, 0.93f, 0}, {0, 0, 1},
                 {0.022f * h_scale, 0.24f * h_scale, 0.018f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f);
        res.prop_primitives += 10u;
        break;
      }

      case CharacterOutfitPreset::NicoLinemanCopperJacket: {
        // Braided oxidized copper-bronze shoulder grounding patch plates & straps + round analog field meter
        // on visible lanyard + lineman tool belt OUTSIDE the live jacket!
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> cstrap;
          for (int k = 0; k <= 6; ++k) {
            const float u = static_cast<float>(k) / 6.0f;
            const float xh = sx * (0.095f + 0.088f * u);
            const float yh = 1.448f - 0.055f * u;
            const float z = live_z(xh, yh, 0.006f) * (1.0f - 0.55f * u);
            cstrap.push_back({xh * h_scale, yh * h_scale, z});
          }
          emit_tube(props, cstrap, 0.0055f * h_scale, 0.0175f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.92f, true);
        }
        const float mz = live_z(0.0f, 1.240f, 0.016f);
        const V3 mc{0.0f, 1.240f * h_scale, mz};
        // Visible thin lanyard up to collar
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.012f * h_scale, 1.275f * h_scale, mz},
                     {sx * 0.055f * h_scale, 1.425f * h_scale, live_z(sx * 0.055f, 1.425f, 0.006f)}},
                    0.0022f * h_scale, 0.0022f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        }
        emit_cylinder(props, mc - V3{0, 0, 0.012f * h_scale}, mc + V3{0, 0, 0.010f * h_scale},
                      0.028f * h_scale, 0.028f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.82f);
        emit_cylinder(props, mc + V3{0, 0, 0.009f * h_scale}, mc + V3{0, 0, 0.014f * h_scale},
                      0.022f * h_scale, 0.022f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        // Waist tool belt wrapped cleanly OUTSIDE the live rubberized lineman jacket!
        emit_waist_belt_over_garments(props, sub, &out_mesh, &low_mesh, h_scale, 1.00f, 0.006f, false, true);
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::LeonCharcoalAnorak: {
        // Worn fingerless dark leather gloves conformed directly onto live `Skin_Hands` + matte waist belt!
        for (const auto& p : skel.parts) {
          if (p.name != "Skin_Hands" || p.positions.empty()) continue;
          const size_t hnv = p.positions.size() / 3u;
          std::vector<int32_t> remap(hnv, -1);
          const uint32_t vb0 = static_cast<uint32_t>(props.positions.size() / 3u);
          for (size_t t = 0; t + 2u < p.indices.size(); t += 3u) {
            const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
            if (p.positions[a * 3u + 1u] < 0.725f * h_scale ||
                p.positions[b * 3u + 1u] < 0.725f * h_scale ||
                p.positions[c * 3u + 1u] < 0.725f * h_scale) {
              continue;
            }
            auto add_gv = [&](uint32_t hi) -> uint32_t {
              if (remap[hi] >= 0) return static_cast<uint32_t>(remap[hi]);
              const uint32_t ni = static_cast<uint32_t>(props.positions.size() / 3u) - vb0;
              remap[hi] = static_cast<int32_t>(ni);
              const V3 hp{p.positions[hi * 3u], p.positions[hi * 3u + 1u], p.positions[hi * 3u + 2u]};
              const V3 hn = norm3({p.normals[hi * 3u], p.normals[hi * 3u + 1u], p.normals[hi * 3u + 2u]});
              const uint8_t jid = (hi < p.vertex_joint_id.size()) ? p.vertex_joint_id[hi] : 12u;
              push_vert(props, hp + hn * (0.0020f * h_scale), hn,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), jid, 0.78f);
              return ni;
            };
            props.indices.push_back(vb0 + add_gv(a));
            props.indices.push_back(vb0 + add_gv(b));
            props.indices.push_back(vb0 + add_gv(c));
          }
          ++res.prop_primitives;
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.01f, 0.005f, false, false);
        ++res.prop_primitives;
        break;
      }

      case CharacterOutfitPreset::KatjaTraumaScrubs: {
        // Utility belt + tucked pale-blue nitrile surgical glove on left hip + metallic trauma shears on right hip!
        emit_waist_belt_over_garments(props, sub, &base_mesh, &low_mesh, h_scale, 0.99f, 0.006f, false, true);
        const float gz = live_z(0.088f, 0.940f, 0.012f);
        for (int fi = 0; fi < 4; ++fi) {
          const float fx = (0.068f + static_cast<float>(fi) * 0.013f) * h_scale;
          emit_tube(props,
                    {{fx, 0.990f * h_scale, gz + 0.004f * h_scale},
                     {fx - 0.003f * h_scale, 0.930f * h_scale, gz + 0.008f * h_scale},
                     {fx - 0.004f * h_scale, 0.870f * h_scale, gz + 0.003f * h_scale}},
                    0.0082f * h_scale, 0.0065f * h_scale, 8, false,
                    static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.92f, true);
        }
        // Stainless-steel trauma shears clipped on right waist (`x < 0`)
        const float sz = live_z(-0.088f, 0.955f, 0.012f);
        for (float sx : {-1.0f, 1.0f}) {
          emit_cylinder(props, {(-0.095f + sx * 0.012f) * h_scale, 0.985f * h_scale, sz + 0.005f * h_scale},
                        {(-0.085f - sx * 0.008f) * h_scale, 0.885f * h_scale, sz + 0.002f * h_scale},
                        0.0034f * h_scale, 0.0024f * h_scale, 8, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        }
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::HannesElectricianApron: {
        // Leather neck apron strap + waist tie + coiled copper cable on left shoulder + orange dielectric HV gloves!
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> astrap;
          for (int k = 0; k <= 8; ++k) {
            const float u = static_cast<float>(k) / 8.0f;
            const float xh = sx * (0.092f - 0.026f * u);
            const float yh = 1.36f + 0.105f * u;
            astrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.008f)});
          }
          emit_tube(props, astrap, 0.0038f * h_scale, 0.011f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        }
        // Coiled heavy copper power cable draped over left shoulder (`x > 0`)
        for (int ci = 0; ci < 3; ++ci) {
          std::vector<V3> coil;
          const float cr = (0.056f + static_cast<float>(ci) * 0.009f) * h_scale;
          for (int k = 0; k <= 16; ++k) {
            const float a = 2.0f * kPi * static_cast<float>(k) / 16.0f;
            coil.push_back({(0.145f + std::cos(a) * 0.018f) * h_scale,
                            1.365f * h_scale + std::sin(a) * cr * 1.45f,
                            std::cos(a) * cr * 1.15f});
          }
          emit_tube(props, coil, 0.0052f * h_scale, 0.0052f * h_scale, 6, true,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.84f);
        }
        // Safety-orange dielectric high-voltage lineman gloves hanging from left apron ring!
        const float hvz = live_z(0.135f, 0.86f, 0.022f);
        for (int gi = 0; gi < 2; ++gi) {
          const float gx = (0.125f + static_cast<float>(gi) * 0.032f) * h_scale;
          emit_cylinder(props, {gx, 0.96f * h_scale, hvz}, {gx + 0.008f * h_scale, 0.74f * h_scale, hvz + 0.008f * h_scale},
                        0.026f * h_scale, 0.022f * h_scale, 12, true,
                        static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.88f);
        }
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::MalikFpvTechVest: {
        // Matte-black FPV drone headset goggles with twin vertical SMA dipole antennas perched on forehead!
        const float ey = 0.5f * (eye_l.y + eye_r.y) + 0.058f * h_scale;
        const float ez = 0.5f * (eye_l.z + eye_r.z) + 0.044f * h_scale;
        emit_box(props, {0.0f, ey, ez}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.068f * h_scale, 0.028f * h_scale, 0.026f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 4u, 0.78f);
        // Twin vertical FPV omni antennas + forehead head-strap!
        for (float sx : {-1.0f, 1.0f}) {
          emit_cylinder(props, {sx * 0.050f * h_scale, ey + 0.024f * h_scale, ez},
                        {sx * 0.056f * h_scale, ey + 0.088f * h_scale, ez - 0.006f * h_scale},
                        0.0030f * h_scale, 0.0022f * h_scale, 8, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 4u, 0.86f);
          emit_cylinder(props, {sx * 0.032f * h_scale, ey, ez + 0.024f * h_scale},
                        {sx * 0.032f * h_scale, ey, ez + 0.030f * h_scale},
                        0.017f * h_scale, 0.017f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 4u, 0.94f);
        }
        std::vector<V3> fstrap;
        for (int k = 0; k <= 14; ++k) {
          const float a = -0.58f * kPi + static_cast<float>(k) / 14.0f * 1.16f * kPi;
          fstrap.push_back({std::sin(a) * 0.082f * h_scale, ey - 0.006f * h_scale * (1.0f - std::cos(a)),
                            ez - 0.092f * h_scale - std::cos(a) * 0.095f * h_scale});
        }
        emit_tube(props, fstrap, 0.0038f * h_scale, 0.014f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 4u, 0.76f, true);
        // Compact silver fiber-optic spool reel clipped to right hip (`x < 0`)
        const V3 sp_c{-0.175f * h_scale, 0.89f * h_scale, live_z(-0.14f, 0.89f, 0.018f)};
        emit_cylinder(props, sp_c - V3{0.016f * h_scale, 0, 0}, sp_c + V3{0.016f * h_scale, 0, 0},
                      0.044f * h_scale, 0.044f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 7u;
        break;
      }

      case CharacterOutfitPreset::OlafBrawlerLeatherVest: {
        // Brass pocket watch on black neck lanyard + athletic cotton wrist wrap on right wrist + belt keyring!
        const float wz = live_z(0.0f, 1.245f, 0.014f);
        const V3 wc{0.0f, 1.245f * h_scale, wz};
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{sx * 0.009f * h_scale, 1.275f * h_scale, wz},
                     {sx * 0.056f * h_scale, 1.435f * h_scale, live_z(sx * 0.056f, 1.435f, 0.006f)}},
                    0.0022f * h_scale, 0.0022f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f, true);
        }
        emit_cylinder(props, wc - V3{0, 0, 0.007f * h_scale}, wc + V3{0, 0, 0.009f * h_scale},
                      0.022f * h_scale, 0.022f * h_scale, 18, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        // Wrapped off-white athletic cotton wrist bandage around right forearm/wrist (`x < 0`)
        emit_cylinder(props, {-0.268f * h_scale, 0.880f * h_scale, 0.006f * h_scale},
                      {-0.278f * h_scale, 0.815f * h_scale, 0.008f * h_scale},
                      0.036f * h_scale, 0.032f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 11u, 0.90f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.00f, 0.006f, false, false);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::SabineLookoutParkaBraid: {
        // Chest lookout binoculars on neck strap + folded yellow watch beanie tucked at right jacket pocket!
        const float bin_z = live_z(0.0f, 1.240f, 0.028f);
        const V3 bin_c{0.0f, 1.240f * h_scale, bin_z};
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> bstrap;
          for (int k = 0; k <= 10; ++k) {
            const float u = static_cast<float>(k) / 10.0f;
            const float xh = sx * (0.032f + 0.044f * u);
            const float yh = 1.280f + 0.165f * u;
            bstrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.008f)});
          }
          emit_tube(props, bstrap, 0.0028f * h_scale, 0.0060f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f, true);
          emit_cylinder(props, bin_c + V3{sx * 0.028f * h_scale, 0.044f * h_scale, 0.0f},
                        bin_c + V3{sx * 0.034f * h_scale, -0.052f * h_scale, 0.006f * h_scale},
                        0.016f * h_scale, 0.023f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
          emit_cylinder(props, bin_c + V3{sx * 0.034f * h_scale, -0.050f * h_scale, 0.006f * h_scale},
                        bin_c + V3{sx * 0.034f * h_scale, -0.055f * h_scale, 0.006f * h_scale},
                        0.020f * h_scale, 0.020f * h_scale, 14, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        }
        emit_box(props, bin_c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.028f * h_scale, 0.014f * h_scale, 0.012f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.86f);
        // Mustard-yellow knit beanie peeking from right jacket pocket
        emit_cylinder(props, {-0.145f * h_scale, 0.945f * h_scale, live_z(-0.12f, 0.945f, 0.016f)},
                      {-0.160f * h_scale, 0.870f * h_scale, live_z(-0.12f, 0.870f, 0.022f)},
                      0.032f * h_scale, 0.026f * h_scale, 12, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 1u, 0.90f);
        res.prop_primitives += 8u;
        break;
      }

      case CharacterOutfitPreset::JensWaxedFieldJacket: {
        // Rectangular tortoiseshell glasses + black DSLR camera with lens carried on right hip strap!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, true, false);
        const V3 cam{-0.225f * h_scale, 0.865f * h_scale, 0.048f * h_scale};
        emit_box(props, cam, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.058f * h_scale, 0.040f * h_scale, 0.034f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 11u, 0.80f);
        emit_cylinder(props, cam + V3{0, 0, 0.032f * h_scale}, cam + V3{0, 0, 0.082f * h_scale},
                      0.026f * h_scale, 0.024f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 11u, 0.86f);
        emit_cylinder(props, cam + V3{0, 0, 0.080f * h_scale}, cam + V3{0, 0, 0.086f * h_scale},
                      0.021f * h_scale, 0.021f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 11u, 0.96f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 1.00f, 0.006f, false, false);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::IngaPoliceTactical: {
        // 3 tactical MOLLE chest pouches + bright yellow police command armband on left sleeve + duty belt!
        for (int pi = -1; pi <= 1; ++pi) {
          const float px = static_cast<float>(pi) * 0.058f;
          const float pz = live_z(px, 1.11f, 0.012f);
          emit_box(props, {px * h_scale, 1.11f * h_scale, pz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                   {0.024f * h_scale, 0.044f * h_scale, 0.016f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.78f);
        }
        // POLIZEI chest patch plate on upper-right vest chest
        const float chz = live_z(-0.072f, 1.295f, 0.008f);
        emit_box(props, {-0.072f * h_scale, 1.295f * h_scale, chz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.044f * h_scale, 0.016f * h_scale, 0.004f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.92f);
        // Yellow Polizei command armband wrapped cleanly around left upper arm (`x > 0`)
        emit_cylinder(props, {0.215f * h_scale, 1.275f * h_scale, -0.004f * h_scale},
                      {0.220f * h_scale, 1.215f * h_scale, -0.004f * h_scale},
                      0.056f * h_scale, 0.054f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 8u, 0.92f);
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 6u;
        break;
      }

      case CharacterOutfitPreset::ViktorArcticParka: {
        // Pair of hanging shearling fur mittens on chest cord + heavy leather tool belt w/ wrench & screwdriver!
        for (float sx : {-1.0f, 1.0f}) {
          const float mz = live_z(sx * 0.088f, 1.155f, 0.024f);
          emit_cylinder(props, {sx * 0.082f * h_scale, 1.245f * h_scale, mz},
                        {sx * 0.095f * h_scale, 1.085f * h_scale, mz + 0.010f * h_scale},
                        0.036f * h_scale, 0.042f * h_scale, 12, true,
                        static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.86f);
        }
        emit_waist_belt_over_garments(props, sub, &out_mesh, nullptr, h_scale, 0.97f, 0.008f, false, true);
        // Steel garage wrench hanging from left tool belt loop!
        const float wrz = live_z(0.115f, 0.90f, 0.022f);
        emit_cylinder(props, {0.115f * h_scale, 0.975f * h_scale, wrz},
                      {0.125f * h_scale, 0.785f * h_scale, wrz + 0.005f * h_scale},
                      0.0085f * h_scale, 0.0070f * h_scale, 10, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 1u, 0.94f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::MartaHunterFleece: {
        // Woven cloth headscarf wrapped cleanly across upper forehead & crown + leather belt w/ hip pouch & sheath!
        std::vector<V3> scarf;
        const float sy = 0.5f * (eye_l.y + eye_r.y) + 0.068f * h_scale;
        const float sz = 0.5f * (eye_l.z + eye_r.z) - 0.050f * h_scale;
        for (int k = 0; k < 28; ++k) {
          const float a = 2.0f * kPi * static_cast<float>(k) / 28.0f;
          scarf.push_back({std::sin(a) * 0.086f * h_scale, sy - 0.018f * h_scale * (1.0f - std::cos(a)),
                           sz + std::cos(a) * 0.104f * h_scale});
        }
        emit_tube(props, scarf, 0.0075f * h_scale, 0.024f * h_scale, 8, true,
                  static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 4u, 0.86f);
        emit_waist_belt_over_garments(props, sub, &out_mesh, &low_mesh, h_scale, 0.99f, 0.007f, false, true);
        const float knz = live_z(-0.085f, 0.94f, 0.020f);
        emit_box(props, {-0.085f * h_scale, 0.94f * h_scale, knz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.016f * h_scale, 0.056f * h_scale, 0.012f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearLeather), 1u, 0.84f);
        res.prop_primitives += 4u;
        break;
      }

      case CharacterOutfitPreset::DamirOutcastLeather: {
        // Sculpted hammered steel shoulder pauldron on right shoulder (`x < 0`) + crossed chest leather harness!
        emit_cylinder(props, {-0.178f * h_scale, 1.430f * h_scale, 0.0f},
                      {-0.232f * h_scale, 1.320f * h_scale, 0.0f},
                      0.072f * h_scale, 0.068f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 7u, 0.90f);
        for (float sx : {-1.0f, 1.0f}) {
          std::vector<V3> hstrap;
          for (int k = 0; k <= 10; ++k) {
            const float u = static_cast<float>(k) / 10.0f;
            const float xh = sx * (0.145f - 0.290f * u);
            const float yh = 1.425f - 0.425f * u;
            hstrap.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.008f)});
          }
          emit_tube(props, hstrap, 0.0042f * h_scale, 0.016f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::MeiLinUndergroundScrubs: {
        // Eyeglasses + forehead surgical loupe/headlamp + bright crimson medical armband on left sleeve!
        emit_eyeglasses(props, eye_l, eye_r, h_scale, false, false);
        const float gy = 0.5f * (eye_l.y + eye_r.y) + 0.056f * h_scale;
        const float gz = 0.5f * (eye_l.z + eye_r.z) + 0.042f * h_scale;
        emit_box(props, {0.0f, gy, gz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                 {0.054f * h_scale, 0.016f * h_scale, 0.016f * h_scale},
                 static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 4u, 0.90f);
        // Crimson underground surgeon armband on left upper sleeve (`x > 0`)
        emit_cylinder(props, {0.205f * h_scale, 1.270f * h_scale, -0.004f * h_scale},
                      {0.210f * h_scale, 1.210f * h_scale, -0.004f * h_scale},
                      0.054f * h_scale, 0.052f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 8u, 0.92f);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::KarlHeinzHazardCoat: {
        // Horizontal reflective chest hazard band across coat + heavy bunker keyring at waist!
        for (float sx : {-1.0f, 1.0f}) {
          const float hz = live_z(sx * 0.112f, 1.22f, 0.006f);
          emit_box(props, {sx * 0.112f * h_scale, 1.22f * h_scale, hz}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                   {0.052f * h_scale, 0.018f * h_scale, 0.004f * h_scale},
                   static_cast<uint8_t>(BoneMaterialKind::ClothLayer3Accent), 2u, 0.94f);
        }
        emit_waist_belt_over_garments(props, sub, &low_mesh, nullptr, h_scale, 0.99f, 0.007f, false, true);
        res.prop_primitives += 3u;
        break;
      }

      case CharacterOutfitPreset::KlaraWatchmaker1910: {
        // Brass watchmaker's monocle loupe hanging on thin chest chain + waist leather tool-apron tie!
        const float lz = live_z(-0.024f, 1.225f, 0.010f);
        const V3 lc{-0.024f * h_scale, 1.225f * h_scale, lz};
        emit_cylinder(props, lc - V3{0, 0, 0.008f * h_scale}, lc + V3{0, 0, 0.008f * h_scale},
                      0.018f * h_scale, 0.018f * h_scale, 16, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        emit_cylinder(props, lc + V3{0, 0, 0.007f * h_scale}, lc + V3{0, 0, 0.010f * h_scale},
                      0.014f * h_scale, 0.014f * h_scale, 14, true,
                      static_cast<uint8_t>(BoneMaterialKind::GearOpticalLens), 2u, 0.96f);
        for (float sx : {-1.0f, 1.0f}) {
          emit_tube(props,
                    {{lc.x, lc.y + 0.018f * h_scale, lz},
                     {sx * 0.048f * h_scale, 1.425f * h_scale, live_z(sx * 0.048f, 1.425f, 0.005f)}},
                    0.0018f * h_scale, 0.0018f * h_scale, 6, false,
                    static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.92f, true);
        }
        emit_waist_belt_over_garments(props, sub, &out_mesh, nullptr, h_scale, 1.03f, 0.006f, false, false);
        res.prop_primitives += 5u;
        break;
      }

      case CharacterOutfitPreset::FriedrichRegencyCoat1810: {
        // Diagonal 1810 leather chest bandolier carrying 7 brass scientific measurement vials!
        std::vector<V3> band;
        for (int k = 0; k <= 12; ++k) {
          const float u = static_cast<float>(k) / 12.0f;
          const float xh = -0.145f + 0.295f * u;
          const float yh = 1.415f - 0.415f * u;
          band.push_back({xh * h_scale, yh * h_scale, live_z(xh, yh, 0.009f)});
        }
        emit_tube(props, band, 0.0052f * h_scale, 0.022f * h_scale, 6, false,
                  static_cast<uint8_t>(BoneMaterialKind::GearLeather), 2u, 0.80f, true);
        for (int vi = 0; vi < 7; ++vi) {
          const float u = 0.16f + 0.68f * static_cast<float>(vi) / 6.0f;
          const float xh = -0.145f + 0.295f * u;
          const float yh = 1.415f - 0.415f * u;
          const float vz = live_z(xh, yh, 0.020f);
          emit_cylinder(props, {(xh - 0.008f) * h_scale, (yh + 0.020f) * h_scale, vz},
                        {(xh + 0.008f) * h_scale, (yh - 0.020f) * h_scale, vz},
                        0.0082f * h_scale, 0.0082f * h_scale, 12, true,
                        static_cast<uint8_t>(BoneMaterialKind::GearMetalHardware), 2u, 0.96f);
        }
        res.prop_primitives += 8u;
        break;
      }

      default:
        break;
    }

    if (!props.positions.empty()) {
      res.total_vertices_added += props.positions.size() / 3u;
      res.total_triangles_added += props.indices.size() / 3u;
      ++res.layers_built;
      skel.parts.push_back(std::move(props));
    }
  }

  // Push finalized cloth meshes into skeleton in monotonic base -> lower -> outer order!
  if (!base_mesh.positions.empty()) skel.parts.push_back(std::move(base_mesh));
  if (!low_mesh.positions.empty()) skel.parts.push_back(std::move(low_mesh));
  if (!out_mesh.positions.empty()) skel.parts.push_back(std::move(out_mesh));

  return res;
}

ClothingAuditReport audit_clothing_and_props(const ProceduralSkeleton& skel) {
  ClothingAuditReport rep{};
  for (const auto& p : skel.parts) {
    if (p.name.rfind("Clothing_", 0) != 0 || p.positions.empty()) continue;
    ++rep.clothing_layer_count;
    if (p.name == "Clothing_Props") rep.has_props = true;
    rep.total_vertices += p.positions.size() / 3u;
    rep.total_triangles += p.indices.size() / 3u;
    for (float c : p.positions) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
    for (float c : p.normals) {
      if (!std::isfinite(c)) ++rep.non_finite_verts;
    }
  }
  rep.valid = (rep.clothing_layer_count >= 3u && rep.total_vertices > 2000u &&
               rep.total_triangles > 2000u && rep.non_finite_verts == 0u);
  return rep;
}

}  // namespace bs::anatomy
