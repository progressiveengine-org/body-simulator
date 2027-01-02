// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Implementation of Hannah's Apartment Gymnastics & Fitness Apparatus Suite,
 * 18 Procedural Gymnastic & Acrobatic Moves, and Complete 23-Piece / 14-Outfit
 * Interactive Multi-Slot Wardrobe System (`bs::scene`), aligned cleanly with
 * `ApartmentWorld` (10.0 x 7.5 x 2.80 m) and tagged per-vertex with shared
 * photorealistic material IDs (`gym_mat::*`, 246..254).
 */
#include "scene/gymnastics_and_wardrobe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::scene {
namespace {

using bs::anatomy::BoneMaterialKind;
using bs::anatomy::CharacterOutfitPreset;
using bs::anatomy::ProceduralBoneMesh;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kDeg2Rad = kPi / 180.0f;
constexpr size_t kJoints = bs::anatomy::kRigJointCount;
constexpr size_t kLumbar = 1u, kThorax = 2u, kCervical = 3u, kCranium = 4u;
constexpr size_t kShoulderL = 6u, kShoulderR = 7u, kUpperArmL = 8u, kUpperArmR = 9u;
constexpr size_t kForearmL = 10u, kForearmR = 11u, kHandL = 12u, kHandR = 13u;
constexpr size_t kThighL = 14u, kThighR = 15u, kLowerLegL = 16u, kLowerLegR = 17u;
constexpr size_t kFootL = 18u, kFootR = 19u;

// Lightweight 3D Math (strictly NO unary -V3 operator).
struct V3 { float x = 0.0f, y = 0.0f, z = 0.0f; };
constexpr V3 add3(const V3& a, const V3& b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr V3 sub3(const V3& a, const V3& b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
constexpr V3 scale3(const V3& a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
constexpr V3 neg3(const V3& a) noexcept { return {0.0f - a.x, 0.0f - a.y, 0.0f - a.z}; }
constexpr float dot3(const V3& a, const V3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
constexpr V3 cross3(const V3& a, const V3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float len3(const V3& a) noexcept { return std::sqrt(dot3(a, a)); }
V3 norm3(const V3& a) noexcept { const float l = len3(a); return (l > 1e-8f) ? scale3(a, 1.0f / l) : V3{0.0f, 1.0f, 0.0f}; }
constexpr V3 from_arr(const std::array<float, 3>& a) noexcept { return {a[0], a[1], a[2]}; }
constexpr std::array<float, 3> to_arr(const V3& v) noexcept { return {v.x, v.y, v.z}; }
constexpr float clampf(float v, float lo, float hi) noexcept { return (v < lo) ? lo : ((v > hi) ? hi : v); }
constexpr float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
constexpr float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
float smoothstep01(float x) noexcept { const float t = clamp01(x); return t * t * (3.0f - 2.0f * t); }

// ============================================================================
// Watertight Outward-Wound 3D Mesh Primitives (Per-Vertex Material/UV/AO)
// ============================================================================

ProceduralBoneMesh make_mesh(const char* fma, const char* name, BoneMaterialKind mat) {
  ProceduralBoneMesh m{};
  m.fma_id = fma; m.name = name; m.material = mat; m.hounsfield_units = -100.0f;
  return m;
}

uint32_t push_vert(
    ProceduralBoneMesh& m, const V3& p, const V3& n, uint8_t mat_id,
    float uv_u = 0.5f, float uv_v = 0.5f, uint8_t ao = 228u) {
  const uint32_t idx = static_cast<uint32_t>(m.positions.size() / 3u);
  const V3 un = norm3(n);
  m.positions.insert(m.positions.end(), {p.x, p.y, p.z});
  m.normals.insert(m.normals.end(), {un.x, un.y, un.z});
  m.vertex_material.push_back(mat_id);
  m.vertex_uv.insert(m.vertex_uv.end(), {clamp01(uv_u), clamp01(uv_v)});
  m.vertex_ao.push_back(ao);
  return idx;
}
void push_tri(ProceduralBoneMesh& m, uint32_t a, uint32_t b, uint32_t c) { m.indices.insert(m.indices.end(), {a, b, c}); }
void push_quad(ProceduralBoneMesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
}

void recompute_smooth_normals(ProceduralBoneMesh& m, uint32_t v0, uint32_t v1, size_t i0, size_t i1) {
  const uint32_t cnt = (v1 > v0) ? (v1 - v0) : 0u;
  if (cnt == 0u) return;
  std::vector<V3> acc(cnt, V3{0.0f, 0.0f, 0.0f});
  for (size_t i = i0; i + 2u < i1; i += 3u) {
    const uint32_t a = m.indices[i], b = m.indices[i + 1u], c = m.indices[i + 2u];
    const V3 pa{m.positions[a * 3u], m.positions[a * 3u + 1u], m.positions[a * 3u + 2u]};
    const V3 pb{m.positions[b * 3u], m.positions[b * 3u + 1u], m.positions[b * 3u + 2u]};
    const V3 pc{m.positions[c * 3u], m.positions[c * 3u + 1u], m.positions[c * 3u + 2u]};
    const V3 fn = cross3(sub3(pb, pa), sub3(pc, pa));
    if (a >= v0 && a < v1) acc[a - v0] = add3(acc[a - v0], fn);
    if (b >= v0 && b < v1) acc[b - v0] = add3(acc[b - v0], fn);
    if (c >= v0 && c < v1) acc[c - v0] = add3(acc[c - v0], fn);
  }
  bs::parallel_for_range(0u, static_cast<size_t>(cnt), [&](size_t b, size_t e) {
    for (size_t k = b; k < e; ++k) {
      const uint32_t vi = v0 + static_cast<uint32_t>(k);
      const V3 un = (len3(acc[k]) > 1e-10f) ? norm3(acc[k]) : V3{0.0f, 1.0f, 0.0f};
      m.normals[vi * 3u] = un.x; m.normals[vi * 3u + 1u] = un.y; m.normals[vi * 3u + 2u] = un.z;
    }
  }, 128u);
}

void stitch_closed_rings(
    ProceduralBoneMesh& m, uint32_t bot_p, uint32_t top_p,
    const std::vector<uint32_t>& rings, size_t rc, int segs) {
  for (int i = 0; i < segs; ++i) {
    const int ni = (i + 1) % segs;
    push_tri(m, bot_p, rings[static_cast<size_t>(i)], rings[static_cast<size_t>(ni)]);
    for (size_t r = 0u; r + 1u < rc; ++r) {
      const size_t o0 = r * static_cast<size_t>(segs), o1 = (r + 1u) * static_cast<size_t>(segs);
      push_quad(m, rings[o0 + static_cast<size_t>(i)], rings[o1 + static_cast<size_t>(i)],
                   rings[o1 + static_cast<size_t>(ni)], rings[o0 + static_cast<size_t>(ni)]);
    }
    const size_t lo = (rc - 1u) * static_cast<size_t>(segs);
    push_tri(m, top_p, rings[lo + static_cast<size_t>(ni)], rings[lo + static_cast<size_t>(i)]);
  }
}

void append_oriented_box(
    ProceduralBoneMesh& m, const V3& c, const V3& ux, const V3& uy, const V3& uz,
    const V3& h, uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 228u) {
  auto pt = [&](float sx, float sy, float sz) -> V3 {
    return add3(c, add3(scale3(ux, sx * h.x), add3(scale3(uy, sy * h.y), scale3(uz, sz * h.z))));
  };
  auto face = [&](const V3& p0, const V3& p1, const V3& p2, const V3& p3, const V3& n) {
    push_quad(m, push_vert(m, p0, n, mat_id, uv_u, 0.0f, ao), push_vert(m, p1, n, mat_id, uv_u, 0.5f, ao),
                 push_vert(m, p2, n, mat_id, uv_u, 1.0f, ao), push_vert(m, p3, n, mat_id, uv_u, 0.5f, ao));
  };
  face(pt( 1, -1,  1), pt( 1, -1, -1), pt( 1,  1, -1), pt( 1,  1,  1), ux);
  face(pt(-1, -1, -1), pt(-1, -1,  1), pt(-1,  1,  1), pt(-1,  1, -1), neg3(ux));
  face(pt(-1,  1,  1), pt( 1,  1,  1), pt( 1,  1, -1), pt(-1,  1, -1), uy);
  face(pt(-1, -1, -1), pt( 1, -1, -1), pt( 1, -1,  1), pt(-1, -1,  1), neg3(uy));
  face(pt(-1, -1,  1), pt( 1, -1,  1), pt( 1,  1,  1), pt(-1,  1,  1), uz);
  face(pt( 1, -1, -1), pt(-1, -1, -1), pt(-1,  1, -1), pt( 1,  1, -1), neg3(uz));
}

void append_box(ProceduralBoneMesh& m, const V3& c, const V3& h, uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 228u) {
  append_oriented_box(m, c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, h, mat_id, uv_u, ao);
}

void append_chamfered_box(
    ProceduralBoneMesh& m, const V3& c, const V3& ux, const V3& uy, const V3& uz,
    const V3& h, float bevel, uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 230u) {
  const float b = clampf(bevel, 1e-4f, 0.42f * std::min({h.x, h.y, h.z}));
  const uint32_t v0 = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t i0 = m.indices.size();
  auto pt = [&](float lx, float ly, float lz) -> V3 {
    return add3(c, add3(scale3(ux, lx), add3(scale3(uy, ly), scale3(uz, lz))));
  };
  const float ys[4] = {-h.y, -h.y + b, h.y - b, h.y}, ins[4] = {b, 0.0f, 0.0f, b};
  const uint32_t bot_p = push_vert(m, pt(0, -h.y, 0), neg3(uy), mat_id, uv_u, 0.0f, static_cast<uint8_t>(ao - 24u));
  std::vector<uint32_t> rings(32u);
  for (int r = 0; r < 4; ++r) {
    const float hx = std::max(1e-4f, h.x - ins[r]), hz = std::max(1e-4f, h.z - ins[r]);
    const float cb = std::min(b, 0.42f * std::min(hx, hz));
    const float px[8] = {hx, hx - cb, -hx + cb, -hx, -hx, -hx + cb, hx - cb, hx};
    const float pz[8] = {hz - cb, hz, hz, hz - cb, -hz + cb, -hz, -hz, -hz + cb};
    const uint8_t r_ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao) + (r - 1) * 6, 175, 248));
    for (int k = 0; k < 8; ++k) {
      rings[static_cast<size_t>(r * 8 + k)] = push_vert(m, pt(px[k], ys[r], pz[k]), uy, mat_id, uv_u, static_cast<float>(r) / 3.0f, r_ao);
    }
  }
  const uint32_t top_p = push_vert(m, pt(0, h.y, 0), uy, mat_id, uv_u, 1.0f, ao);
  stitch_closed_rings(m, bot_p, top_p, rings, 4u, 8);
  recompute_smooth_normals(m, v0, static_cast<uint32_t>(m.positions.size() / 3u), i0, m.indices.size());
}

void append_chamfered_box_aa(
    ProceduralBoneMesh& m, const V3& c, const V3& h, float bevel, uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 230u) {
  append_chamfered_box(m, c, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, h, bevel, mat_id, uv_u, ao);
}

void append_capped_cylinder(
    ProceduralBoneMesh& m, const V3& p0, const V3& p1, float r0, float r1, int slices,
    uint8_t mat_id, float uv_u = 0.5f, int stacks = 1, uint8_t ao = 228u) {
  const V3 axis = sub3(p1, p0);
  const float length = len3(axis);
  if (length < 1e-6f || slices < 3 || stacks < 1) return;
  const V3 w = scale3(axis, 1.0f / length);
  const V3 u = norm3(cross3((std::fabs(w.y) < 0.9f) ? V3{0, 1, 0} : V3{1, 0, 0}, w)), v = norm3(cross3(w, u));
  const float dr = r0 - r1, inv_s = 1.0f / std::max(1e-6f, std::sqrt(length * length + dr * dr));
  const float n_rad = length * inv_s, n_ax = dr * inv_s;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int st = 0; st <= stacks; ++st) {
    const float t = static_cast<float>(st) / static_cast<float>(stacks), rad = lerpf(r0, r1, t);
    const V3 c = add3(p0, scale3(axis, t));
    for (int sl = 0; sl < slices; ++sl) {
      const float ang = kTwoPi * static_cast<float>(sl) / static_cast<float>(slices);
      const V3 radial = add3(scale3(u, std::cos(ang)), scale3(v, std::sin(ang)));
      push_vert(m, add3(c, scale3(radial, rad)), add3(scale3(radial, n_rad), scale3(w, n_ax)), mat_id, uv_u, t, ao);
    }
  }
  for (int st = 0; st < stacks; ++st) for (int sl = 0; sl < slices; ++sl) {
    const int sln = (sl + 1) % slices;
    push_quad(m, base + static_cast<uint32_t>(st * slices + sl), base + static_cast<uint32_t>(st * slices + sln),
                 base + static_cast<uint32_t>((st + 1) * slices + sln), base + static_cast<uint32_t>((st + 1) * slices + sl));
  }
  auto cap = [&](const V3& cp, const V3& cn, float r, bool flip) {
    const uint32_t ci = push_vert(m, cp, cn, mat_id, uv_u, flip ? 0.0f : 1.0f, ao);
    const uint32_t ri = static_cast<uint32_t>(m.positions.size() / 3u);
    for (int sl = 0; sl < slices; ++sl) {
      const float ang = kTwoPi * static_cast<float>(sl) / static_cast<float>(slices);
      push_vert(m, add3(cp, scale3(add3(scale3(u, std::cos(ang)), scale3(v, std::sin(ang))), r)), cn, mat_id, uv_u, flip ? 0.0f : 1.0f, ao);
    }
    for (int sl = 0; sl < slices; ++sl) {
      const uint32_t a = ri + static_cast<uint32_t>(sl), b = ri + static_cast<uint32_t>((sl + 1) % slices);
      if (flip) push_tri(m, ci, b, a); else push_tri(m, ci, a, b);
    }
  };
  cap(p0, neg3(w), r0, true); cap(p1, w, r1, false);
}

void append_torus(
    ProceduralBoneMesh& m, const V3& c, const V3& u_in, const V3& v_in,
    float major_r, float minor_r_rad, float minor_r_ax, int seg_u, int seg_v,
    uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 230u) {
  const V3 u = norm3(u_in), w = norm3(cross3(u, v_in)), v = norm3(cross3(w, u));
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int iu = 0; iu < seg_u; ++iu) {
    const float au = kTwoPi * static_cast<float>(iu) / static_cast<float>(seg_u);
    const V3 rh = add3(scale3(u, std::cos(au)), scale3(v, std::sin(au))), rc = add3(c, scale3(rh, major_r));
    for (int iv = 0; iv < seg_v; ++iv) {
      const float av = kTwoPi * static_cast<float>(iv) / static_cast<float>(seg_v), ca = std::cos(av), sa = std::sin(av);
      const V3 nrm = norm3(add3(scale3(rh, ca / std::max(1e-5f, minor_r_rad)), scale3(w, sa / std::max(1e-5f, minor_r_ax))));
      push_vert(m, add3(rc, add3(scale3(rh, ca * minor_r_rad), scale3(w, sa * minor_r_ax))), nrm, mat_id, uv_u, static_cast<float>(iu) / static_cast<float>(seg_u), ao);
    }
  }
  for (int iu = 0; iu < seg_u; ++iu) for (int iv = 0; iv < seg_v; ++iv) {
    const int iun = (iu + 1) % seg_u, ivn = (iv + 1) % seg_v;
    push_quad(m, base + static_cast<uint32_t>(iu * seg_v + iv), base + static_cast<uint32_t>(iun * seg_v + iv),
                 base + static_cast<uint32_t>(iun * seg_v + ivn), base + static_cast<uint32_t>(iu * seg_v + ivn));
  }
}

void append_tube_path(
    ProceduralBoneMesh& m, const std::vector<V3>& pts, float radius, int segs,
    uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 230u) {
  if (pts.size() < 2u || segs < 5 || radius <= 1e-5f) return;
  const size_t n = pts.size();
  const uint32_t v0 = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t i0 = m.indices.size();
  std::vector<V3> tan(n);
  for (size_t k = 0u; k < n; ++k) tan[k] = norm3(sub3((k + 1u < n) ? pts[k + 1u] : pts[k], (k > 0u) ? pts[k - 1u] : pts[k]));
  V3 uv = norm3(cross3((std::fabs(tan[0].y) < 0.9f) ? V3{0, 1, 0} : V3{1, 0, 0}, tan[0])), vv = norm3(cross3(tan[0], uv));
  std::vector<uint32_t> rings(n * static_cast<size_t>(segs));
  for (size_t k = 0u; k < n; ++k) {
    if (k > 0u) {
      const V3 proj = sub3(uv, scale3(tan[k], dot3(uv, tan[k])));
      uv = (len3(proj) > 1e-4f) ? norm3(proj) : norm3(cross3((std::fabs(tan[k].y) < 0.9f) ? V3{0, 1, 0} : V3{1, 0, 0}, tan[k]));
      vv = norm3(cross3(tan[k], uv));
    }
    const float tv = static_cast<float>(k) / static_cast<float>(n - 1u);
    for (int i = 0; i < segs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      const V3 rad = norm3(add3(scale3(uv, std::cos(th)), scale3(vv, std::sin(th))));
      rings[k * static_cast<size_t>(segs) + static_cast<size_t>(i)] = push_vert(m, add3(pts[k], scale3(rad, radius)), rad, mat_id, uv_u, tv, ao);
    }
  }
  const uint32_t sc = push_vert(m, pts.front(), neg3(tan.front()), mat_id, uv_u, 0.0f, ao);
  const uint32_t ec = push_vert(m, pts.back(), tan.back(), mat_id, uv_u, 1.0f, ao);
  for (int i = 0; i < segs; ++i) {
    const int ni = (i + 1) % segs;
    push_tri(m, sc, rings[static_cast<size_t>(ni)], rings[static_cast<size_t>(i)]);
    for (size_t k = 0u; k + 1u < n; ++k) {
      const size_t o0 = k * static_cast<size_t>(segs), o1 = (k + 1u) * static_cast<size_t>(segs);
      push_quad(m, rings[o0 + static_cast<size_t>(i)], rings[o0 + static_cast<size_t>(ni)],
                   rings[o1 + static_cast<size_t>(ni)], rings[o1 + static_cast<size_t>(i)]);
    }
    const size_t lo = (n - 1u) * static_cast<size_t>(segs);
    push_tri(m, ec, rings[lo + static_cast<size_t>(i)], rings[lo + static_cast<size_t>(ni)]);
  }
  recompute_smooth_normals(m, v0, static_cast<uint32_t>(m.positions.size() / 3u), i0, m.indices.size());
}

void append_lathe_closed(
    ProceduralBoneMesh& m, const V3& origin, const std::vector<std::array<float, 3>>& prof,
    int segs, uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 228u) {
  if (prof.size() < 3u || segs < 6) return;
  const uint32_t v0 = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t i0 = m.indices.size(), rc = prof.size() - 2u;
  const uint32_t bot_p = push_vert(m, {origin.x, origin.y + prof.front()[0], origin.z}, {0, -1, 0}, mat_id, uv_u, 0.0f, ao);
  std::vector<uint32_t> rings(rc * static_cast<size_t>(segs));
  for (size_t r = 0u; r < rc; ++r) {
    const float ly = prof[r + 1u][0], rx = prof[r + 1u][1], rz = prof[r + 1u][2];
    const float tv = static_cast<float>(r + 1u) / static_cast<float>(prof.size() - 1u);
    const uint8_t r_ao = static_cast<uint8_t>(std::clamp(static_cast<int>(ao) - ((r % 2u == 0u) ? 14 : 0), 170, 248));
    for (int i = 0; i < segs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      rings[r * static_cast<size_t>(segs) + static_cast<size_t>(i)] =
          push_vert(m, {origin.x + rx * std::cos(th), origin.y + ly, origin.z + rz * std::sin(th)}, {0, 1, 0}, mat_id, uv_u, tv, r_ao);
    }
  }
  const uint32_t top_p = push_vert(m, {origin.x, origin.y + prof.back()[0], origin.z}, {0, 1, 0}, mat_id, uv_u, 1.0f, static_cast<uint8_t>(ao - 30u));
  stitch_closed_rings(m, bot_p, top_p, rings, rc, segs);
  recompute_smooth_normals(m, v0, static_cast<uint32_t>(m.positions.size() / 3u), i0, m.indices.size());
}

template <typename PosFn>
void append_deformable_sphere(
    ProceduralBoneMesh& m, int stacks, int slices, PosFn&& eval_pos,
    uint8_t mat_id, float uv_u = 0.5f, uint8_t ao = 232u) {
  const uint32_t v0 = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t i0 = m.indices.size();
  const uint32_t north = push_vert(m, eval_pos({0, 1, 0}), {0, 1, 0}, mat_id, uv_u, 1.0f, ao);
  const uint32_t ring = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int st = 1; st < stacks; ++st) {
    const float phi = kPi * static_cast<float>(st) / static_cast<float>(stacks), sp = std::sin(phi), cp = std::cos(phi);
    const float tv = 1.0f - static_cast<float>(st) / static_cast<float>(stacks);
    for (int sl = 0; sl < slices; ++sl) {
      const float th = kTwoPi * static_cast<float>(sl) / static_cast<float>(slices);
      const V3 udir{sp * std::cos(th), cp, sp * std::sin(th)};
      push_vert(m, eval_pos(udir), udir, mat_id, uv_u, tv, ao);
    }
  }
  const uint32_t south = push_vert(m, eval_pos({0, -1, 0}), {0, -1, 0}, mat_id, uv_u, 0.0f, static_cast<uint8_t>(ao - 30u));
  for (int sl = 0; sl < slices; ++sl) {
    const uint32_t sln = static_cast<uint32_t>((sl + 1) % slices);
    push_tri(m, north, ring + sln, ring + static_cast<uint32_t>(sl));
    push_tri(m, south, ring + static_cast<uint32_t>((stacks - 2) * slices + sl), ring + static_cast<uint32_t>((stacks - 2) * slices) + sln);
  }
  for (int st = 0; st < stacks - 2; ++st) for (int sl = 0; sl < slices; ++sl) {
    const int sln = (sl + 1) % slices;
    push_quad(m, ring + static_cast<uint32_t>(st * slices + sl), ring + static_cast<uint32_t>(st * slices + sln),
                 ring + static_cast<uint32_t>((st + 1) * slices + sln), ring + static_cast<uint32_t>((st + 1) * slices + sl));
  }
  recompute_smooth_normals(m, v0, static_cast<uint32_t>(m.positions.size() / 3u), i0, m.indices.size());
}

template <typename TopFn>
void append_beveled_mat_slab(
    ProceduralBoneMesh& m, const V3& c, const V3& sz, int nx, int nz, float bev,
    TopFn&& top_eval, uint8_t mat_id, float uv_u = 0.18f) {
  const float b = clampf(bev, 0.004f, 0.24f * sz.y);
  const float x0 = c.x - 0.5f * sz.x + b, x1 = c.x + 0.5f * sz.x - b;
  const float z0 = c.z - 0.5f * sz.z + b, z1 = c.z + 0.5f * sz.z - b;
  const float yb = c.y - 0.5f * sz.y, yt = c.y + 0.5f * sz.y;
  const int vx = nx + 1;
  const uint32_t v0_all = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t i0_all = m.indices.size();
  auto emit_grid = [&](bool top) -> uint32_t {
    const uint32_t gv0 = static_cast<uint32_t>(m.positions.size() / 3u);
    for (int iz = 0; iz <= nz; ++iz) {
      const float fz = static_cast<float>(iz) / static_cast<float>(nz), wz = lerpf(z0, z1, fz);
      for (int ix = 0; ix <= nx; ++ix) {
        const float fx = static_cast<float>(ix) / static_cast<float>(nx), wx = lerpf(x0, x1, fx);
        float wy = yb; uint8_t ao = 185u;
        if (top) { const auto [dy, vao] = top_eval(wx, wz, fx, fz); wy = clampf(yt + dy, yb + 2.2f * b, yt + 0.012f); ao = vao; }
        push_vert(m, {wx, wy, wz}, {0, top ? 1.0f : -1.0f, 0}, mat_id, uv_u, fx, ao);
      }
    }
    for (int iz = 0; iz < nz; ++iz) for (int ix = 0; ix < nx; ++ix) {
      const uint32_t a = gv0 + static_cast<uint32_t>(iz * vx + ix), d = a + static_cast<uint32_t>(vx);
      if (top) push_quad(m, a, d, d + 1u, a + 1u); else push_quad(m, a, a + 1u, d + 1u, d);
    }
    return gv0;
  };
  const uint32_t top_v0 = emit_grid(true), bot_v0 = emit_grid(false);
  std::vector<std::array<int, 2>> perim;
  perim.reserve(static_cast<size_t>(2 * (nx + nz)));
  for (int ix = 0; ix < nx; ++ix) perim.push_back({ix, nz});
  for (int iz = nz; iz > 0; --iz) perim.push_back({nx, iz});
  for (int ix = nx; ix > 0; --ix) perim.push_back({ix, 0});
  for (int iz = 0; iz < nz; ++iz) perim.push_back({0, iz});
  const size_t np = perim.size();
  std::vector<uint32_t> r_top(np), r_ubev(np), r_lbev(np), r_bot(np);
  for (size_t k = 0u; k < np; ++k) {
    const int ix = perim[k][0], iz = perim[k][1];
    r_top[k] = top_v0 + static_cast<uint32_t>(iz * vx + ix);
    r_bot[k] = bot_v0 + static_cast<uint32_t>(iz * vx + ix);
    const float px = m.positions[r_top[k] * 3u], py = m.positions[r_top[k] * 3u + 1u], pz = m.positions[r_top[k] * 3u + 2u];
    const float ox = (ix == nx ? b : (ix == 0 ? -b : 0.0f)), oz = (iz == nz ? b : (iz == 0 ? -b : 0.0f));
    const float cf = (ox != 0.0f && oz != 0.0f) ? 0.78f : 1.0f;
    const V3 on = norm3({ox, 0.0f, oz});
    r_ubev[k] = push_vert(m, {px + ox * cf, std::max(yb + b + 0.004f, py - b), pz + oz * cf}, on, mat_id, uv_u, 0.75f, 218u);
    r_lbev[k] = push_vert(m, {px + ox * cf, yb + b, pz + oz * cf}, on, mat_id, uv_u, 0.25f, 196u);
  }
  for (size_t k = 0u; k < np; ++k) {
    const size_t kn = (k + 1u) % np;
    push_quad(m, r_top[k], r_ubev[k], r_ubev[kn], r_top[kn]);
    push_quad(m, r_ubev[k], r_lbev[k], r_lbev[kn], r_ubev[kn]);
    push_quad(m, r_lbev[k], r_bot[k], r_bot[kn], r_lbev[kn]);
  }
  recompute_smooth_normals(m, v0_all, static_cast<uint32_t>(m.positions.size() / 3u), i0_all, m.indices.size());
}

// ============================================================================
// 13 Studio Apparatus Procedural Mesh Builders (Aligned to ApartmentWorld)
// ============================================================================

ProceduralBoneMesh build_pull_up_bar_mesh(const PullUpBarState& bar) {
  auto m = make_mesh("SCENE:GYM_PULLUP_BAR", "Apparatus_PullUpBar", BoneMaterialKind::GearMetalHardware);
  const float cx = bar.bar_center[0], cy = bar.bar_center[1], cz = bar.bar_center[2];
  const float xl = cx - 0.5f * bar.bar_span_m, xr = cx + 0.5f * bar.bar_span_m;
  for (float sx : {xl, xr}) {
    append_chamfered_box_aa(m, {sx, 0.008f, cz - 0.03f}, {0.044f, 0.008f, 0.195f}, 0.003f, gym_mat::kDarkRubberSteel, 0.30f, 195u);
    append_chamfered_box_aa(m, {sx, 0.024f, cz - 0.03f}, {0.038f, 0.010f, 0.180f}, 0.003f, gym_mat::kBrushedMetal, 0.35f, 228u);
    for (float bz : {cz - 0.17f, cz + 0.11f}) append_capped_cylinder(m, {sx, 0.032f, bz}, {sx, 0.042f, bz}, 0.008f, 0.008f, 6, gym_mat::kBrushedMetal, 0.40f, 1, 236u);
    append_capped_cylinder(m, {sx, 0.032f, cz - 0.14f}, {sx, cy + 0.045f, cz - 0.14f}, 0.022f, 0.022f, 14, gym_mat::kBrushedMetal, 0.35f, 1, 232u);
    append_capped_cylinder(m, {sx, cy, cz - 0.14f}, {sx, cy, cz}, 0.019f, 0.019f, 12, gym_mat::kBrushedMetal, 0.35f, 1, 234u);
    append_capped_cylinder(m, {sx, cy - 0.24f, cz - 0.14f}, {sx, cy, cz - 0.02f}, 0.014f, 0.014f, 10, gym_mat::kBrushedMetal, 0.35f, 1, 226u);
    append_capped_cylinder(m, {sx, cy, cz - 0.015f}, {sx, cy, cz + 0.015f}, 0.024f, 0.024f, 14, gym_mat::kBrushedMetal, 0.42f, 1, 238u);
  }
  for (int i = 0; i < 14; ++i) {
    const float u0 = static_cast<float>(i) / 14.0f, u1 = static_cast<float>(i + 1) / 14.0f;
    append_capped_cylinder(m, {lerpf(xl, xr, u0), cy - bar.deflection_m * std::sin(kPi * u0), cz},
                           {lerpf(xl, xr, u1), cy - bar.deflection_m * std::sin(kPi * u1), cz},
                           bar.outer_radius_m, bar.outer_radius_m, 16, gym_mat::kBrushedMetal, 0.35f, 1, 236u);
  }
  for (const auto& g : {bar.left_grip_pos(), bar.right_grip_pos()}) {
    append_capped_cylinder(m, {g[0] - 0.090f, g[1], g[2]}, {g[0] + 0.090f, g[1], g[2]},
                           bar.outer_radius_m + 0.0048f, bar.outer_radius_m + 0.0048f, 16, gym_mat::kDarkRubberSteel, 0.28f, 3, 202u);
    for (float ox : {-0.095f, 0.087f}) {
      append_capped_cylinder(m, {g[0] + ox, g[1], g[2]}, {g[0] + ox + 0.008f, g[1], g[2]},
                             bar.outer_radius_m + 0.0056f, bar.outer_radius_m + 0.0056f, 14, gym_mat::kBrushedMetal, 0.42f, 1, 238u);
    }
  }
  return m;
}

ProceduralBoneMesh build_gym_ball_mesh(const GymBallState& ball) {
  auto m = make_mesh("SCENE:GYM_SWISS_BALL", "Apparatus_GymBall", BoneMaterialKind::ClothLayer3Accent);
  const V3 c = from_arr(ball.center_pos);
  const float r = ball.rest_radius_m, ind = clampf(ball.indent_m, 0.0f, 0.45f * r), bulge = ball.equatorial_bulge_m;
  const float crx = std::cos(ball.rotation_rad[0]), srx = std::sin(ball.rotation_rad[0]);
  const float crz = std::cos(ball.rotation_rad[2]), srz = std::sin(ball.rotation_rad[2]);
  append_deformable_sphere(m, 28, 36, [&](const V3& u) -> V3 {
    const float y2 = u.x * srz + (u.y * crx - u.z * srx) * crz;
    const float rib = 0.0018f * std::exp(-std::pow(y2 / 0.52f, 2.0f)) * std::sin(26.0f * std::asin(clampf(y2, -1.0f, 1.0f)));
    const float rx = r + rib + bulge * (1.0f - u.y * u.y);
    float wy = c.y + u.y * (r + rib);
    if (u.y > 0.25f && ind > 1e-5f) { const float t = smoothstep01((u.y - 0.25f) / 0.75f); wy -= 0.72f * ind * t * t; }
    return {c.x + u.x * rx, std::max(0.0f, wy), c.z + u.z * rx};
  }, gym_mat::kGymVinylRubber, 0.72f, 236u);
  return m;
}

ProceduralBoneMesh build_swedish_wall_mesh() {
  auto m = make_mesh("SCENE:GYM_SWEDISH_WALL", "Apparatus_SwedishWall", BoneMaterialKind::GearLeather);
  const float xb = 5.42f, zl = 1.32f, zr = 2.08f;
  for (float sz : {zl, zr}) {
    append_chamfered_box_aa(m, {xb - 0.02f, 0.008f, sz}, {0.155f, 0.008f, 0.036f}, 0.003f, gym_mat::kDarkRubberSteel, 0.28f, 195u);
    append_chamfered_box_aa(m, {xb - 0.02f, 0.032f, sz}, {0.145f, 0.018f, 0.030f}, 0.005f, gym_mat::kBeechOakWood, 0.58f, 224u);
    append_chamfered_box_aa(m, {xb, 1.18f, sz}, {0.032f, 1.15f, 0.022f}, 0.006f, gym_mat::kBeechOakWood, 0.62f, 230u);
    append_chamfered_box_aa(m, {xb - 0.10f, 2.29f, sz}, {0.115f, 0.032f, 0.022f}, 0.006f, gym_mat::kBeechOakWood, 0.62f, 234u);
    for (float by : {0.06f, 2.20f}) append_chamfered_box_aa(m, {xb - 0.045f, by, sz}, {0.026f, 0.026f, 0.026f}, 0.003f, gym_mat::kBrushedMetal, 0.36f, 234u);
    append_capped_cylinder(m, {xb - 0.02f, 2.13f, sz}, {xb - 0.14f, 2.28f, sz}, 0.009f, 0.009f, 8, gym_mat::kBrushedMetal, 0.36f, 1, 232u);
  }
  for (int i = 0; i < 10; ++i) {
    const float y = 0.25f + 2.00f * static_cast<float>(i) / 9.0f;
    append_capped_cylinder(m, {xb - 0.018f, y, zl}, {xb - 0.018f, y, zr}, 0.017f, 0.017f, 14, gym_mat::kBeechOakWood, 0.66f, 1, 232u);
  }
  append_capped_cylinder(m, {xb - 0.18f, 2.29f, zl}, {xb - 0.18f, 2.29f, zr}, 0.0185f, 0.0185f, 14, gym_mat::kBeechOakWood, 0.66f, 1, 236u);
  return m;
}

ProceduralBoneMesh build_ballet_barre_mesh() {
  auto m = make_mesh("SCENE:GYM_BALLET_BARRE", "Apparatus_BalletBarre", BoneMaterialKind::GearLeather);
  const float bz = 0.74f, x0 = 3.72f, x1 = 5.38f;
  append_capped_cylinder(m, {x0, 1.05f, bz}, {x1, 1.05f, bz}, 0.021f, 0.021f, 16, gym_mat::kBeechOakWood, 0.64f, 1, 236u);
  append_capped_cylinder(m, {x0 + 0.08f, 0.82f, bz}, {x1 - 0.08f, 0.82f, bz}, 0.018f, 0.018f, 14, gym_mat::kBeechOakWood, 0.64f, 1, 232u);
  for (float sx : {3.88f, 5.22f}) {
    append_chamfered_box_aa(m, {sx, 0.008f, bz}, {0.052f, 0.008f, 0.165f}, 0.003f, gym_mat::kDarkRubberSteel, 0.28f, 194u);
    append_chamfered_box_aa(m, {sx, 0.024f, bz}, {0.044f, 0.010f, 0.150f}, 0.003f, gym_mat::kBrushedMetal, 0.36f, 230u);
    append_capped_cylinder(m, {sx, 0.032f, bz}, {sx, 1.05f, bz}, 0.018f, 0.016f, 14, gym_mat::kBrushedMetal, 0.36f, 1, 234u);
    for (float ry : {0.82f, 1.05f}) {
      append_capped_cylinder(m, {sx - 0.026f, ry, bz}, {sx + 0.026f, ry, bz}, 0.026f, 0.026f, 14, gym_mat::kBrushedMetal, 0.42f, 1, 238u);
      append_capped_cylinder(m, {sx, ry, bz - 0.024f}, {sx, ry, bz - 0.042f}, 0.009f, 0.011f, 10, gym_mat::kDarkRubberSteel, 0.30f, 1, 206u);
    }
  }
  return m;
}

ProceduralBoneMesh build_gym_rings_mesh(const GymRingsState& rings) {
  auto m = make_mesh("SCENE:GYM_RINGS", "Apparatus_GymRings", BoneMaterialKind::GearLeather);
  auto add = [&](const std::array<float, 3>& aa, const std::array<float, 3>& ra) {
    const V3 anc = from_arr(aa), rc = from_arr(ra), dir = norm3(sub3(rc, anc));
    const V3 side = norm3(cross3({0, 0, 1}, dir)), up = neg3(dir), fwd = norm3(cross3(dir, side));
    // Bolted steel ceiling anchor plate (top at ceiling y = 2.74 m) + 4 hex lag bolts + U-shackle
    append_chamfered_box_aa(m, {anc.x, anc.y + 0.028f, anc.z}, {0.058f, 0.012f, 0.058f}, 0.003f, gym_mat::kBrushedMetal, 0.38f, 230u);
    for (float bx : {-0.038f, 0.038f}) for (float bz : {-0.038f, 0.038f}) {
      append_capped_cylinder(m, {anc.x + bx, anc.y + 0.008f, anc.z + bz}, {anc.x + bx, anc.y + 0.018f, anc.z + bz}, 0.006f, 0.006f, 6, gym_mat::kBrushedMetal, 0.44f, 1, 236u);
    }
    append_torus(m, {anc.x, anc.y + 0.006f, anc.z}, {0, 0, 1}, {0, 1, 0}, 0.017f, 0.0045f, 0.0045f, 16, 8, gym_mat::kBrushedMetal, 0.40f, 234u);
    // Flat black nylon webbing straps, brushed steel cam buckle, tail & ring wrap
    const V3 ring_top = sub3(rc, scale3(dir, rings.ring_major_radius_m));
    const float span = std::max(0.32f, len3(sub3(ring_top, anc))), buck_d = std::max(0.14f, span - 0.24f);
    const V3 buck_c = add3(anc, scale3(dir, buck_d));
    append_oriented_box(m, add3(anc, scale3(dir, 0.5f * buck_d)), side, up, fwd, {0.0032f, 0.5f * buck_d, 0.015f}, gym_mat::kDarkRubberSteel, 0.24f, 204u);
    append_chamfered_box(m, buck_c, side, up, fwd, {0.012f, 0.023f, 0.020f}, 0.003f, gym_mat::kBrushedMetal, 0.42f, 236u);
    append_oriented_box(m, add3(buck_c, scale3(side, 0.013f)), side, up, fwd, {0.004f, 0.012f, 0.014f}, gym_mat::kBrushedMetal, 0.46f, 238u);
    const float low_len = std::max(0.08f, span - buck_d);
    const V3 low_mid = add3(buck_c, scale3(dir, 0.5f * low_len));
    for (float sl : {-0.0055f, 0.0055f}) append_oriented_box(m, add3(low_mid, scale3(side, sl)), side, up, fwd, {0.0024f, 0.5f * low_len, 0.014f}, gym_mat::kDarkRubberSteel, 0.24f, 202u);
    append_oriented_box(m, add3(buck_c, add3(scale3(side, 0.015f), scale3(dir, 0.065f))), side, up, fwd, {0.0022f, 0.055f, 0.013f}, gym_mat::kDarkRubberSteel, 0.24f, 198u);
    append_chamfered_box(m, ring_top, side, up, fwd, {0.016f, 0.017f, 0.017f}, 0.004f, gym_mat::kDarkRubberSteel, 0.24f, 200u);
    append_torus(m, rc, side, up, rings.ring_major_radius_m, rings.ring_tube_radius_m, rings.ring_tube_radius_m, 32, 14, gym_mat::kBeechOakWood, 0.68f, 236u);
  };
  add(rings.left_anchor, rings.left_ring_pos);
  add(rings.right_anchor, rings.right_ring_pos);
  return m;
}

ProceduralBoneMesh build_parallettes_mesh() {
  auto m = make_mesh("SCENE:GYM_PARALLETTES", "Apparatus_Parallettes", BoneMaterialKind::GearMetalHardware);
  for (float px : {2.45f, 2.91f}) {
    append_capped_cylinder(m, {px, 0.30f, 1.32f}, {px, 0.30f, 1.84f}, 0.019f, 0.019f, 16, gym_mat::kBeechOakWood, 0.64f, 1, 236u);
    for (float pz : {1.36f, 1.80f}) {
      append_capped_cylinder(m, {px, 0.026f, pz}, {px, 0.295f, pz}, 0.015f, 0.015f, 12, gym_mat::kBrushedMetal, 0.36f, 1, 232u);
      append_capped_cylinder(m, {px, 0.295f, pz - 0.022f}, {px, 0.295f, pz + 0.022f}, 0.022f, 0.022f, 12, gym_mat::kBrushedMetal, 0.40f, 1, 236u);
      append_chamfered_box_aa(m, {px, 0.018f, pz}, {0.072f, 0.012f, 0.024f}, 0.004f, gym_mat::kBrushedMetal, 0.36f, 226u);
      for (float fx : {-0.068f, 0.068f}) append_chamfered_box_aa(m, {px + fx, 0.014f, pz}, {0.016f, 0.014f, 0.028f}, 0.004f, gym_mat::kDarkRubberSteel, 0.28f, 196u);
    }
  }
  return m;
}

ProceduralBoneMesh build_crash_mat_mesh(const CrashMatState& mat) {
  auto m = make_mesh("SCENE:GYM_CRASH_MAT", "Apparatus_GymCrashMat", BoneMaterialKind::ClothLayer0Heavy);
  const V3 c = from_arr(mat.center_pos), sz = from_arr(mat.size_m);
  const float seam_l = c.x - sz.x / 6.0f, seam_r = c.x + sz.x / 6.0f;
  append_beveled_mat_slab(m, c, sz, 24, 14, 0.016f, [&](float wx, float wz, float fx, float fz) -> std::pair<float, uint8_t> {
    const float dx = wx - mat.contact_pos[0], dz = wz - mat.contact_pos[2];
    const float dip = mat.indent_m * std::exp(-(dx * dx + dz * dz) / (2.0f * 0.24f * 0.24f));
    const float seam = std::max(std::exp(-std::pow((wx - seam_l) / 0.017f, 2.0f)), std::exp(-std::pow((wx - seam_r) / 0.017f, 2.0f)));
    const float pillow = 0.0055f * std::sin(kPi * clamp01(std::fmod(fx * 3.0f, 1.0f))) * std::sin(kPi * clamp01(fz));
    return {pillow - 0.0085f * seam - dip, static_cast<uint8_t>(std::clamp(static_cast<int>(236.0f - 54.0f * seam - 220.0f * dip), 165, 244))};
  }, gym_mat::kGymVinylRubber, 0.18f);
  for (float sgn : {-1.0f, 1.0f}) {
    const float ez = c.z + sgn * 0.5f * sz.z;
    for (float ox : {-0.105f, 0.105f}) append_chamfered_box_aa(m, {c.x + ox, c.y, ez + sgn * 0.005f}, {0.022f, 0.022f, 0.007f}, 0.002f, gym_mat::kGymVinylRubber, 0.16f, 206u);
    append_tube_path(m, {{c.x - 0.105f, c.y, ez + sgn * 0.006f}, {c.x - 0.065f, c.y, ez + sgn * 0.030f}, {c.x, c.y, ez + sgn * 0.036f},
                         {c.x + 0.065f, c.y, ez + sgn * 0.030f}, {c.x + 0.105f, c.y, ez + sgn * 0.006f}}, 0.0085f, 8, gym_mat::kGymVinylRubber, 0.15f, 212u);
  }
  return m;
}

ProceduralBoneMesh build_yoga_blocks_mesh() {
  auto m = make_mesh("SCENE:GYM_YOGA_BLOCKS", "Apparatus_YogaBlocks", BoneMaterialKind::GearLeather);
  append_chamfered_box_aa(m, {2.48f, 0.075f, 3.62f}, {0.050f, 0.075f, 0.115f}, 0.012f, gym_mat::kGymVinylRubber, 0.50f, 232u);
  append_chamfered_box_aa(m, {2.76f, 0.075f, 3.62f}, {0.050f, 0.075f, 0.115f}, 0.012f, gym_mat::kGymVinylRubber, 0.50f, 232u);
  return m;
}

ProceduralBoneMesh build_resistance_band_mesh(const ResistanceBandState& band) {
  auto m = make_mesh("SCENE:GYM_RESISTANCE_BAND", "Apparatus_ResistanceBand", BoneMaterialKind::ClothLayer3Accent);
  const float ext = clampf(0.16f * band.stretch_ratio, 0.14f, 0.34f);
  append_torus(m, {5.38f - ext, 0.92f, 1.70f}, {1, 0, 0}, {0, 1, 0}, ext, 0.0035f, 0.016f, 28, 10, gym_mat::kGymVinylRubber, 0.84f, 232u);
  return m;
}

ProceduralBoneMesh build_dumbbells_mesh() {
  auto m = make_mesh("SCENE:GYM_DUMBBELLS", "Apparatus_DumbbellsPair", BoneMaterialKind::GearMetalHardware);
  for (float dz : {2.48f, 2.74f}) {
    append_capped_cylinder(m, {5.30f, 0.052f, dz}, {5.46f, 0.052f, dz}, 0.0145f, 0.0145f, 14, gym_mat::kBrushedMetal, 0.36f, 3, 236u);
    append_capped_cylinder(m, {5.245f, 0.052f, dz}, {5.305f, 0.052f, dz}, 0.052f, 0.052f, 6, gym_mat::kDarkRubberSteel, 0.28f, 1, 206u);
    append_capped_cylinder(m, {5.455f, 0.052f, dz}, {5.515f, 0.052f, dz}, 0.052f, 0.052f, 6, gym_mat::kDarkRubberSteel, 0.28f, 1, 206u);
    append_capped_cylinder(m, {5.238f, 0.052f, dz}, {5.248f, 0.052f, dz}, 0.044f, 0.052f, 6, gym_mat::kDarkRubberSteel, 0.28f, 1, 212u);
    append_capped_cylinder(m, {5.512f, 0.052f, dz}, {5.522f, 0.052f, dz}, 0.052f, 0.044f, 6, gym_mat::kDarkRubberSteel, 0.28f, 1, 212u);
  }
  return m;
}

ProceduralBoneMesh build_kettlebell_mesh() {
  auto m = make_mesh("SCENE:GYM_KETTLEBELL", "Apparatus_Kettlebell", BoneMaterialKind::GearMetalHardware);
  const V3 bc{5.38f, 0.088f, 3.16f};
  append_deformable_sphere(m, 16, 22, [&](const V3& u) -> V3 {
    return {bc.x + u.x * 0.090f, std::max(0.0f, bc.y + u.y * 0.090f), bc.z + u.z * 0.090f};
  }, gym_mat::kDarkRubberSteel, 0.25f, 204u);
  append_torus(m, {bc.x, bc.y + 0.068f, bc.z}, {1, 0, 0}, {0, 0, 1}, 0.056f, 0.0045f, 0.0045f, 20, 8, gym_mat::kBrushedMetal, 0.42f, 236u);
  append_tube_path(m, {{bc.x - 0.056f, bc.y + 0.060f, bc.z}, {bc.x - 0.064f, bc.y + 0.118f, bc.z}, {bc.x - 0.042f, bc.y + 0.146f, bc.z},
                       {bc.x, bc.y + 0.152f, bc.z}, {bc.x + 0.042f, bc.y + 0.146f, bc.z}, {bc.x + 0.064f, bc.y + 0.118f, bc.z},
                       {bc.x + 0.056f, bc.y + 0.060f, bc.z}}, 0.0155f, 12, gym_mat::kDarkRubberSteel, 0.26f, 212u);
  return m;
}

ProceduralBoneMesh build_foam_roller_mesh() {
  auto m = make_mesh("SCENE:GYM_FOAM_ROLLER", "Apparatus_FoamRoller", BoneMaterialKind::ClothLayer0Cotton);
  const float x0 = 3.30f, x1 = 3.74f, ry = 0.077f, rz = 3.66f;
  append_capped_cylinder(m, {x0 - 0.004f, ry, rz}, {x1 + 0.004f, ry, rz}, 0.052f, 0.052f, 18, gym_mat::kDarkRubberSteel, 0.30f, 1, 190u);
  append_capped_cylinder(m, {x0, ry, rz}, {x1, ry, rz}, 0.073f, 0.073f, 22, gym_mat::kGymVinylRubber, 0.30f, 4, 226u);
  for (int i = 0; i < 6; ++i) {
    const float rx = x0 + 0.030f + 0.068f * static_cast<float>(i);
    append_capped_cylinder(m, {rx, ry, rz}, {rx + 0.032f, ry, rz}, 0.077f, 0.077f, 22, gym_mat::kGymVinylRubber, 0.32f, 1, 236u);
  }
  return m;
}

ProceduralBoneMesh build_jump_rope_mesh() {
  auto m = make_mesh("SCENE:GYM_JUMP_ROPE", "Apparatus_JumpRope", BoneMaterialKind::ClothLayer3Accent);
  const float cx = 4.18f, cz = 3.68f;
  append_torus(m, {cx, 0.010f, cz}, {1, 0, 0}, {0, 0, 1}, 0.142f, 0.0058f, 0.0058f, 30, 8, gym_mat::kGymVinylRubber, 0.88f, 232u);
  append_torus(m, {cx + 0.012f, 0.019f, cz + 0.004f}, {1, 0, 0}, {0, 0, 1}, 0.126f, 0.0058f, 0.0058f, 28, 8, gym_mat::kGymVinylRubber, 0.88f, 236u);
  for (float sgn : {-1.0f, 1.0f}) {
    const V3 h0{cx - 0.23f, 0.016f, cz + sgn * 0.085f}, h1{cx - 0.105f, 0.016f, cz + sgn * 0.045f};
    append_capped_cylinder(m, h0, h1, 0.0135f, 0.011f, 12, gym_mat::kDarkRubberSteel, 0.28f, 2, 206u);
    append_capped_cylinder(m, h1, {cx - 0.086f, 0.016f, cz + sgn * 0.038f}, 0.011f, 0.008f, 10, gym_mat::kBrushedMetal, 0.40f, 1, 238u);
  }
  return m;
}

// ============================================================================
// Unified 20-Joint Anatomical Rig Spec & Lightweight FK
// ============================================================================

struct JointSpec { int parent; V3 pivot; std::array<float, 3> rom_min; std::array<float, 3> rom_max; };

constexpr std::array<JointSpec, kJoints> kRigSpec{{
    {-1, { 0.000f,  0.000f,  0.000f}, {-180, -180, -180}, {180, 180, 180}},
    { 0, { 0.000f,  0.070f, -0.020f}, { -25,  -20,  -25}, { 50,  20,  25}},
    { 1, { 0.000f,  0.210f, -0.020f}, { -20,  -35,  -25}, { 35,  35,  25}},
    { 2, { 0.000f,  0.470f, -0.010f}, { -40,  -45,  -35}, { 45,  45,  35}},
    { 3, { 0.000f,  0.590f, -0.010f}, { -25,  -40,  -18}, { 25,  40,  18}},
    { 4, { 0.000f,  0.560f,  0.025f}, {   0,   -8,   -5}, { 38,   8,   5}},
    { 2, { 0.030f,  0.435f,  0.000f}, { -15,  -20,  -12}, { 15,  20,  28}},
    { 2, {-0.030f,  0.435f,  0.000f}, { -15,  -20,  -28}, { 15,  20,  12}},
    { 6, { 0.175f,  0.425f, -0.010f}, {-165,  -70,  -10}, { 50,  85, 165}},
    { 7, {-0.175f,  0.425f, -0.010f}, {-165,  -85, -165}, { 50,  70,  10}},
    { 8, { 0.175f,  0.125f, -0.010f}, {-145,  -85,   -8}, {  0,  85,   8}},
    { 9, {-0.175f,  0.125f, -0.010f}, {-145,  -85,   -8}, {  0,  85,   8}},
    {10, { 0.175f, -0.135f,  0.000f}, { -75,  -20,  -30}, { 70,  20,  25}},
    {11, {-0.175f, -0.135f,  0.000f}, { -75,  -20,  -25}, { 70,  20,  30}},
    { 0, { 0.090f, -0.060f,  0.000f}, {-130,  -45,  -18}, { 60,  45,  60}},
    { 0, {-0.090f, -0.060f,  0.000f}, {-130,  -45,  -60}, { 60,  45,  18}},
    {14, { 0.090f, -0.490f,  0.000f}, {   0,  -15,   -4}, {145,  15,   4}},
    {15, {-0.090f, -0.490f,  0.000f}, {   0,  -15,   -4}, {145,  15,   4}},
    {16, { 0.090f, -0.870f,  0.000f}, { -25,  -20,  -25}, { 50,  20,  25}},
    {17, {-0.090f, -0.870f,  0.000f}, { -25,  -20,  -25}, { 50,  20,  25}},
}};

struct Mat4 { std::array<float, 16> m{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}; };
Mat4 mul4(const Mat4& a, const Mat4& b) noexcept {
  Mat4 o{};
  for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) {
    float s = 0.0f;
    for (int k = 0; k < 4; ++k) s += a.m[static_cast<size_t>(k * 4 + r)] * b.m[static_cast<size_t>(c * 4 + k)];
    o.m[static_cast<size_t>(c * 4 + r)] = s;
  }
  return o;
}
Mat4 trans4(const V3& t) noexcept { Mat4 o{}; o.m[12] = t.x; o.m[13] = t.y; o.m[14] = t.z; return o; }
Mat4 euler_xyz4(const std::array<float, 3>& deg) noexcept {
  const float x = deg[0] * kDeg2Rad, y = deg[1] * kDeg2Rad, z = deg[2] * kDeg2Rad;
  const float cx = std::cos(x), sx = std::sin(x), cy = std::cos(y), sy = std::sin(y), cz = std::cos(z), sz = std::sin(z);
  Mat4 mx{}, my{}, mz{};
  mx.m[5] = cx; mx.m[6] = sx; mx.m[9] = -sx; mx.m[10] = cx;
  my.m[0] = cy; my.m[2] = -sy; my.m[8] = sy; my.m[10] = cy;
  mz.m[0] = cz; mz.m[1] = sz; mz.m[4] = -sz; mz.m[5] = cz;
  return mul4(mz, mul4(my, mx));
}
V3 xform_pt(const Mat4& m, const V3& p) noexcept {
  return {m.m[0] * p.x + m.m[4] * p.y + m.m[8] * p.z + m.m[12],
          m.m[1] * p.x + m.m[5] * p.y + m.m[9] * p.z + m.m[13],
          m.m[2] * p.x + m.m[6] * p.y + m.m[10] * p.z + m.m[14]};
}
void set_j(GymnasticPoseSample& p, size_t j, float rx, float ry = 0.0f, float rz = 0.0f) noexcept { p.joint_euler_deg[j] = {rx, ry, rz}; }
void set_sym(GymnasticPoseSample& p, size_t jl, size_t jr, float rx, float ry = 0.0f, float rz = 0.0f) noexcept {
  p.joint_euler_deg[jl] = {rx, ry, rz}; p.joint_euler_deg[jr] = {rx, -ry, -rz};
}
void set_spine(GymnasticPoseSample& p, float lum, float tho, float cerv = 0.0f, float cran = 0.0f) noexcept {
  set_j(p, kLumbar, lum); set_j(p, kThorax, tho); set_j(p, kCervical, cerv); set_j(p, kCranium, cran);
}
void set_arms(GymnasticPoseSample& p, float sh_x, float sh_z, float ua_x, float ua_y, float ua_z, float fa_x, float hd_x = 0.0f) noexcept {
  set_sym(p, kShoulderL, kShoulderR, sh_x, 0.0f, sh_z); set_sym(p, kUpperArmL, kUpperArmR, ua_x, ua_y, ua_z);
  set_sym(p, kForearmL, kForearmR, fa_x); set_sym(p, kHandL, kHandR, hd_x);
}
void set_legs(GymnasticPoseSample& p, float th_x, float th_y, float th_z, float ll_x, float ft_x) noexcept {
  set_sym(p, kThighL, kThighR, th_x, th_y, th_z); set_sym(p, kLowerLegL, kLowerLegR, ll_x); set_sym(p, kFootL, kFootR, ft_x);
}
void lock_hands(GymnasticPoseSample& p, const std::array<float, 3>& l, const std::array<float, 3>& r) noexcept {
  p.left_hand_world = l; p.right_hand_world = r; p.left_hand_locked = p.right_hand_locked = true;
}
void lock_feet(GymnasticPoseSample& p, const std::array<float, 3>& l, const std::array<float, 3>& r) noexcept {
  p.left_foot_world = l; p.right_foot_world = r; p.left_foot_locked = p.right_foot_locked = true;
}

void finalize_pose(GymnasticPoseSample& p, float hs) noexcept {
  for (size_t j = 0; j < kJoints; ++j) for (size_t a = 0; a < 3u; ++a)
    p.joint_euler_deg[j][a] = clampf(p.joint_euler_deg[j][a], kRigSpec[j].rom_min[a], kRigSpec[j].rom_max[a]);
  std::array<Mat4, kJoints> w{};
  w[0] = mul4(trans4(from_arr(p.world_pelvis_pos)), euler_xyz4(p.root_rot_deg));
  for (size_t j = 1; j < kJoints; ++j) {
    const size_t par = static_cast<size_t>(kRigSpec[j].parent);
    w[j] = mul4(w[par], mul4(trans4(scale3(sub3(kRigSpec[j].pivot, kRigSpec[par].pivot), hs)), euler_xyz4(p.joint_euler_deg[j])));
  }
  p.head_world_pos = to_arr(xform_pt(w[kCranium], {0.0f, 0.14f * hs, 0.0f}));
  if (!p.left_hand_locked) p.left_hand_world = to_arr(xform_pt(w[kHandL], {0.0f, -0.08f * hs, 0.0f}));
  if (!p.right_hand_locked) p.right_hand_world = to_arr(xform_pt(w[kHandR], {0.0f, -0.08f * hs, 0.0f}));
  if (!p.left_foot_locked) p.left_foot_world = to_arr(xform_pt(w[kFootL], {0.0f, -0.04f * hs, 0.03f * hs}));
  if (!p.right_foot_locked) p.right_foot_world = to_arr(xform_pt(w[kFootR], {0.0f, -0.04f * hs, 0.03f * hs}));
  p.is_inverted = (p.head_world_pos[1] < p.world_pelvis_pos[1] - 0.12f);
}

// ============================================================================
// Static Metadata, 23-Piece Wardrobe & 14-Outfit Catalogs + Garment Helpers
// ============================================================================

constexpr std::array<GymnasticMoveMetadata, kGymnasticMoveCount> kMoveCatalog{{
    {GymnasticMoveId::BarDeadHang, "bar_dead_hang", "Pull-Up Bar Dead Hang", GymApparatusKind::PullUpBar, true, 4.0f, 3.8f, 28.0f, 1.9f, false},
    {GymnasticMoveId::BarStrictPullUp, "bar_strict_pull_up", "Strict Pull-Up Cycle", GymApparatusKind::PullUpBar, true, 3.0f, 8.6f, 74.0f, 4.4f, false},
    {GymnasticMoveId::BarHangingLegRaise, "bar_hanging_leg_raise", "Hanging Toes-to-Bar Raise", GymApparatusKind::PullUpBar, true, 2.8f, 7.8f, 66.0f, 3.9f, false},
    {GymnasticMoveId::BarInvertedHang, "bar_inverted_hang", "Skin-the-Cat Inverted Hang", GymApparatusKind::PullUpBar, true, 4.6f, 6.8f, 58.0f, 3.2f, true},
    {GymnasticMoveId::BallSeatedBounce, "ball_seated_bounce", "Swiss Ball Seated Bounce", GymApparatusKind::GymBall, true, 1.4f, 3.4f, 24.0f, 1.7f, false},
    {GymnasticMoveId::BallSupineBackbend, "ball_supine_backbend", "Swiss Ball Supine Backbend", GymApparatusKind::GymBall, true, 4.4f, 3.6f, 26.0f, 1.8f, false},
    {GymnasticMoveId::BallPronePlankRollout, "ball_prone_plank_rollout", "Swiss Ball Plank Rollout", GymApparatusKind::GymBall, true, 3.2f, 6.4f, 52.0f, 3.1f, false},
    {GymnasticMoveId::BarreHighLegStretch, "barre_high_leg_stretch", "Ballet Barre High Leg Stretch", GymApparatusKind::BalletBarre, true, 4.0f, 3.5f, 24.0f, 1.8f, false},
    {GymnasticMoveId::BarreAssistedVerticalSplit, "barre_assisted_vertical_split", "Barre Assisted Vertical Split", GymApparatusKind::BalletBarre, true, 4.2f, 5.2f, 42.0f, 2.6f, false},
    {GymnasticMoveId::SwedishWallBackbend, "swedish_wall_backbend", "Swedish Wall Assisted Backbend", GymApparatusKind::SwedishWall, true, 4.2f, 4.4f, 34.0f, 2.2f, false},
    {GymnasticMoveId::SwedishWallHangingPike, "swedish_wall_hanging_pike", "Swedish Wall Hanging Pike", GymApparatusKind::SwedishWall, true, 3.0f, 7.6f, 64.0f, 3.8f, false},
    {GymnasticMoveId::RingSupportHold, "ring_support_hold", "Gymnastics Rings Support Hold", GymApparatusKind::GymRings, true, 3.6f, 7.4f, 62.0f, 3.7f, false},
    {GymnasticMoveId::HandstandBalance, "handstand_balance", "Freestanding Handstand Balance", GymApparatusKind::GymCrashMat, true, 4.0f, 7.2f, 60.0f, 3.5f, true},
    {GymnasticMoveId::CartwheelCycle, "cartwheel_cycle", "Gymnastics Cartwheel Cycle", GymApparatusKind::GymCrashMat, true, 2.2f, 8.8f, 78.0f, 4.6f, true},
    {GymnasticMoveId::BackWalkover, "back_walkover", "Acrobatic Back Walkover", GymApparatusKind::GymCrashMat, true, 3.2f, 9.0f, 80.0f, 4.8f, true},
    {GymnasticMoveId::NeedleScaleSplit, "needle_scale_split", "Rhythmic Needle Scale Split", GymApparatusKind::GymCrashMat, true, 4.2f, 5.6f, 46.0f, 2.8f, false},
    {GymnasticMoveId::OversplitOnBlocks, "oversplit_on_blocks", "Cork Blocks Front Oversplit", GymApparatusKind::YogaBlocks, true, 4.6f, 3.9f, 28.0f, 1.9f, false},
    {GymnasticMoveId::BridgeKickover, "bridge_kickover", "Wheel Bridge to Kickover", GymApparatusKind::GymCrashMat, true, 3.4f, 8.9f, 79.0f, 4.7f, true},
}};

constexpr std::array<WardrobeItemSpec, kWardrobeItemCount> kWardrobeCatalog{{
    {WardrobeItemId::WhiteOnePieceSwimsuit, "white_one_piece_swimsuit", "White One-Piece Swimsuit", GarmentSlot::FullBody, true, false, false, BoneMaterialKind::ClothLayer1Shirt, CharacterOutfitPreset::HannahWhiteSwimsuit, {FabricStretchClass::FourWayElastane, 0u, 7u, 180.f, 155.f, 55.f, 0.195f, 0.00045f, 1.4e-5f, 0.72f, 0.36f, 0.44f, {0.95f, 0.96f, 0.97f}}},
    {WardrobeItemId::NavyCompetitionLeotard, "navy_competition_leotard", "Navy Competition Leotard", GarmentSlot::FullBody, true, false, true, BoneMaterialKind::ClothLayer1Shirt, CharacterOutfitPreset::HannahNavySwimsuit, {FabricStretchClass::FourWayElastane, 0u, 7u, 195.f, 165.f, 58.f, 0.210f, 0.00048f, 1.6e-5f, 0.26f, 0.38f, 0.46f, {0.07f, 0.11f, 0.24f}}},
    {WardrobeItemId::LongSleeveGymLeotard, "long_sleeve_gym_leotard", "Long-Sleeve Gym Leotard", GarmentSlot::FullBody, true, false, true, BoneMaterialKind::ClothLayer1Shirt, CharacterOutfitPreset::HannahNavySwimsuit, {FabricStretchClass::FourWayElastane, 0u, 7u, 200.f, 170.f, 60.f, 0.220f, 0.00050f, 1.7e-5f, 0.24f, 0.40f, 0.46f, {0.34f, 0.11f, 0.26f}}},
    {WardrobeItemId::BikiniTop, "bikini_top", "Athletic Bikini Top", GarmentSlot::Top, false, false, false, BoneMaterialKind::ClothLayer1Shirt, CharacterOutfitPreset::KiraSupSwimBarefoot, {FabricStretchClass::FourWayElastane, 0u, 7u, 175.f, 150.f, 52.f, 0.190f, 0.00044f, 1.3e-5f, 0.64f, 0.34f, 0.44f, {0.93f, 0.94f, 0.96f}}},
    {WardrobeItemId::BikiniBottom, "bikini_bottom", "Athletic Bikini Bottom", GarmentSlot::Bottom, false, false, false, BoneMaterialKind::ClothLayer2Trousers, CharacterOutfitPreset::KiraSupSwimBarefoot, {FabricStretchClass::FourWayElastane, 0u, 7u, 175.f, 150.f, 52.f, 0.190f, 0.00044f, 1.3e-5f, 0.64f, 0.34f, 0.44f, {0.93f, 0.94f, 0.96f}}},
    {WardrobeItemId::BalletTights, "ballet_tights", "Convertible Ballet Tights", GarmentSlot::Bottom, false, true, false, BoneMaterialKind::ClothLayer2Trousers, CharacterOutfitPreset::None, {FabricStretchClass::FourWayElastane, 0u, 7u, 115.f, 95.f, 38.f, 0.088f, 0.00024f, 0.6e-5f, 0.74f, 0.24f, 0.38f, {0.92f, 0.79f, 0.76f}}},
    {WardrobeItemId::BalletPointeShoes, "ballet_pointe_shoes", "Satin Ballet Pointe Shoes", GarmentSlot::Footwear, false, false, false, BoneMaterialKind::GearLeather, CharacterOutfitPreset::None, {FabricStretchClass::FilamentSilkSatin, 5u, 4u, 920.f, 840.f, 420.f, 0.560f, 0.00280f, 1.8e-3f, 0.12f, 0.28f, 0.62f, {0.91f, 0.77f, 0.75f}}},
    {WardrobeItemId::CompressionSportsBra, "compression_sports_bra", "Compression Sports Bra", GarmentSlot::Top, false, false, false, BoneMaterialKind::ClothLayer1Shirt, CharacterOutfitPreset::HannahAthleticLeggings, {FabricStretchClass::FourWayElastane, 0u, 7u, 240.f, 210.f, 74.f, 0.235f, 0.00062f, 2.2e-5f, 0.28f, 0.44f, 0.50f, {0.14f, 0.18f, 0.28f}}},
    {WardrobeItemId::HighWaistYogaLeggings, "high_waist_yoga_leggings", "High-Waist Yoga Leggings", GarmentSlot::Bottom, false, false, false, BoneMaterialKind::ClothLayer2Trousers, CharacterOutfitPreset::HannahAthleticLeggings, {FabricStretchClass::FourWayElastane, 0u, 7u, 225.f, 195.f, 68.f, 0.245f, 0.00064f, 2.3e-5f, 0.22f, 0.46f, 0.52f, {0.16f, 0.18f, 0.22f}}},
    {WardrobeItemId::RunningShorts, "running_shorts", "Lightweight Running Shorts", GarmentSlot::Bottom, false, false, false, BoneMaterialKind::ClothLayer2Trousers, CharacterOutfitPreset::HannahTrailRunner, {FabricStretchClass::TechnicalRipstop, 2u, 6u, 520.f, 480.f, 140.f, 0.130f, 0.00038f, 1.9e-5f, 0.34f, 0.26f, 0.42f, {0.88f, 0.90f, 0.92f}}},
    {WardrobeItemId::AthleticSneakers, "athletic_sneakers", "Studio Athletic Sneakers", GarmentSlot::Footwear, false, false, false, BoneMaterialKind::GearLeather, CharacterOutfitPreset::HannahAthleticLeggings, {FabricStretchClass::StructuredFootwear, 3u, 6u, 1450.f, 1380.f, 680.f, 0.820f, 0.00650f, 4.5e-3f, 0.02f, 0.30f, 0.84f, {0.90f, 0.91f, 0.93f}}},
    {WardrobeItemId::WhiteRibbedCropTank, "white_ribbed_crop_tank", "White Ribbed Crop Tank", GarmentSlot::Top, true, false, false, BoneMaterialKind::ClothLayer1Knit, CharacterOutfitPreset::HannahSonnenfestDenim, {FabricStretchClass::KnitJersey, 1u, 1u, 310.f, 220.f, 82.f, 0.215f, 0.00085f, 2.8e-5f, 0.58f, 0.62f, 0.56f, {0.94f, 0.94f, 0.92f}}},
    {WardrobeItemId::DarkDenimMiniSkirt, "dark_denim_mini_skirt", "Dark Denim Mini Skirt", GarmentSlot::Bottom, true, false, false, BoneMaterialKind::ClothLayer2Trousers, CharacterOutfitPreset::HannahSonnenfestDenim, {FabricStretchClass::DiagonalDenimTwill, 3u, 2u, 1180.f, 940.f, 320.f, 0.395f, 0.00145f, 1.4e-4f, 0.04f, 0.68f, 0.68f, {0.09f, 0.13f, 0.23f}}},
    {WardrobeItemId::OversizedCottonHoodie, "oversized_cotton_hoodie", "Oversized Cotton Hoodie", GarmentSlot::Outerwear, true, false, false, BoneMaterialKind::ClothLayer0Heavy, CharacterOutfitPreset::None, {FabricStretchClass::HeavyFleeceKnit, 1u, 1u, 380.f, 290.f, 110.f, 0.365f, 0.00220f, 9.2e-5f, 0.10f, 1.15f, 0.64f, {0.76f, 0.73f, 0.68f}}},
    {WardrobeItemId::SoftJerseyShorts, "soft_jersey_shorts", "Soft Jersey Lounge Shorts", GarmentSlot::Bottom, false, false, false, BoneMaterialKind::ClothLayer2Trousers, CharacterOutfitPreset::None, {FabricStretchClass::KnitJersey, 1u, 0u, 290.f, 210.f, 76.f, 0.195f, 0.00078f, 2.2e-5f, 0.38f, 0.64f, 0.54f, {0.62f, 0.64f, 0.67f}}},
    {WardrobeItemId::FlowingLinenSundress, "flowing_linen_sundress", "Flowing Linen Sundress", GarmentSlot::FullBody, true, false, false, BoneMaterialKind::ClothLayer0Cotton, CharacterOutfitPreset::HannahPleatedSkirt, {FabricStretchClass::PlainWovenLinen, 2u, 0u, 860.f, 640.f, 195.f, 0.165f, 0.00058f, 3.6e-5f, 0.52f, 0.58f, 0.52f, {0.68f, 0.76f, 0.67f}}},
    {WardrobeItemId::RelaxedCottonTee, "relaxed_cotton_tee", "Relaxed Cotton Tee", GarmentSlot::Top, true, false, false, BoneMaterialKind::ClothLayer1Shirt, CharacterOutfitPreset::HannahPleatedSkirt, {FabricStretchClass::KnitJersey, 1u, 0u, 320.f, 235.f, 84.f, 0.175f, 0.00068f, 2.1e-5f, 0.48f, 0.60f, 0.55f, {0.56f, 0.65f, 0.58f}}},
    {WardrobeItemId::TailoredDenimJeans, "tailored_denim_jeans", "Tailored Denim Jeans", GarmentSlot::Bottom, true, false, false, BoneMaterialKind::ClothLayer2Trousers, CharacterOutfitPreset::None, {FabricStretchClass::DiagonalDenimTwill, 3u, 2u, 1240.f, 980.f, 340.f, 0.420f, 0.00155f, 1.6e-4f, 0.03f, 0.72f, 0.70f, {0.14f, 0.21f, 0.34f}}},
    {WardrobeItemId::SilkLoungeRobe, "silk_lounge_robe", "Silk Lounge Robe", GarmentSlot::Outerwear, true, false, false, BoneMaterialKind::ClothLayer0Cotton, CharacterOutfitPreset::None, {FabricStretchClass::FilamentSilkSatin, 5u, 0u, 540.f, 460.f, 115.f, 0.095f, 0.00026f, 0.9e-5f, 0.78f, 0.32f, 0.28f, {0.89f, 0.80f, 0.75f}}},
    {WardrobeItemId::PlushTerryBathTowel, "plush_terry_bath_towel", "Plush Terry Bath Towel", GarmentSlot::TowelWrap, false, false, false, BoneMaterialKind::ClothLayer0Heavy, CharacterOutfitPreset::None, {FabricStretchClass::HeavyFleeceKnit, 1u, 1u, 420.f, 360.f, 145.f, 0.490f, 0.00440f, 1.5e-4f, 0.08f, 1.85f, 0.74f, {0.93f, 0.91f, 0.87f}}},
    {WardrobeItemId::GymWristWraps, "gym_wrist_wraps", "Gymnastics Wrist Wraps", GarmentSlot::Accessory, false, false, false, BoneMaterialKind::ClothLayer3Accent, CharacterOutfitPreset::None, {FabricStretchClass::FourWayElastane, 1u, 7u, 460.f, 390.f, 160.f, 0.310f, 0.00180f, 6.5e-5f, 0.14f, 0.70f, 0.66f, {0.86f, 0.86f, 0.88f}}},
    {WardrobeItemId::WhiteCottonPanties, "white_cotton_panties", "White Cotton-Elastane Panties", GarmentSlot::Bottom, false, false, false, BoneMaterialKind::ClothLayer0Cotton, CharacterOutfitPreset::HannahWhitePanties, {FabricStretchClass::FourWayElastane, 1u, 0u, 220.f, 185.f, 64.f, 0.165f, 0.00055f, 1.8e-5f, 0.56f, 0.58f, 0.52f, {0.96f, 0.96f, 0.97f}}},
    {WardrobeItemId::WhiteCottonBralette, "white_cotton_bralette", "White Cotton-Elastane Soft Bralette", GarmentSlot::Top, false, false, false, BoneMaterialKind::ClothLayer0Cotton, CharacterOutfitPreset::HannahWhiteUnderwear, {FabricStretchClass::FourWayElastane, 1u, 0u, 225.f, 190.f, 66.f, 0.170f, 0.00058f, 1.9e-5f, 0.52f, 0.56f, 0.52f, {0.96f, 0.96f, 0.97f}}},
}};

constexpr std::array<WardrobeOutfitSpec, kWardrobeOutfitCount> kOutfitCatalog{{
    {WardrobeOutfitId::WhiteSwimsuitBarefoot, "white_swimsuit_barefoot", "White Swimsuit Barefoot", CharacterOutfitPreset::HannahWhiteSwimsuit, 1u, {WardrobeItemId::WhiteOnePieceSwimsuit}},
    {WardrobeOutfitId::CompetitionGymnastics, "competition_gymnastics", "Competition Gymnastics", CharacterOutfitPreset::HannahNavySwimsuit, 2u, {WardrobeItemId::NavyCompetitionLeotard, WardrobeItemId::GymWristWraps}},
    {WardrobeOutfitId::RhythmicBalletPractice, "rhythmic_ballet_practice", "Rhythmic Ballet Practice", CharacterOutfitPreset::HannahNavySwimsuit, 3u, {WardrobeItemId::LongSleeveGymLeotard, WardrobeItemId::BalletTights, WardrobeItemId::BalletPointeShoes}},
    {WardrobeOutfitId::BikiniSunLounge, "bikini_sun_lounge", "Bikini Sun Lounge", CharacterOutfitPreset::KiraSupSwimBarefoot, 2u, {WardrobeItemId::BikiniTop, WardrobeItemId::BikiniBottom}},
    {WardrobeOutfitId::StudioYogaFlow, "studio_yoga_flow", "Studio Yoga Flow", CharacterOutfitPreset::HannahAthleticLeggings, 2u, {WardrobeItemId::CompressionSportsBra, WardrobeItemId::HighWaistYogaLeggings}},
    {WardrobeOutfitId::CardioRunReady, "cardio_run_ready", "Cardio Run Ready", CharacterOutfitPreset::HannahTrailRunner, 3u, {WardrobeItemId::CompressionSportsBra, WardrobeItemId::RunningShorts, WardrobeItemId::AthleticSneakers}},
    {WardrobeOutfitId::CozyGymWarmup, "cozy_gym_warmup", "Cozy Gym Warmup", CharacterOutfitPreset::HannahAthleticLeggings, 4u, {WardrobeItemId::CompressionSportsBra, WardrobeItemId::HighWaistYogaLeggings, WardrobeItemId::OversizedCottonHoodie, WardrobeItemId::AthleticSneakers}},
    {WardrobeOutfitId::SonnenfestCasual, "sonnenfest_casual", "Sonnenfest Denim Casual", CharacterOutfitPreset::HannahSonnenfestDenim, 3u, {WardrobeItemId::WhiteRibbedCropTank, WardrobeItemId::DarkDenimMiniSkirt, WardrobeItemId::AthleticSneakers}},
    {WardrobeOutfitId::SummerLinenDay, "summer_linen_day", "Summer Linen Sundress", CharacterOutfitPreset::HannahPleatedSkirt, 2u, {WardrobeItemId::FlowingLinenSundress, WardrobeItemId::AthleticSneakers}},
    {WardrobeOutfitId::EverydayDenimCasual, "everyday_denim_casual", "Everyday Denim Casual", CharacterOutfitPreset::HannahPleatedSkirt, 3u, {WardrobeItemId::RelaxedCottonTee, WardrobeItemId::TailoredDenimJeans, WardrobeItemId::AthleticSneakers}},
    {WardrobeOutfitId::HomeLoungeMorning, "home_lounge_morning", "Home Lounge Morning", CharacterOutfitPreset::None, 3u, {WardrobeItemId::WhiteRibbedCropTank, WardrobeItemId::SoftJerseyShorts, WardrobeItemId::SilkLoungeRobe}},
    {WardrobeOutfitId::PostShowerWrap, "post_shower_wrap", "Post-Shower Bath Towel Wrap", CharacterOutfitPreset::None, 1u, {WardrobeItemId::PlushTerryBathTowel}},
    {WardrobeOutfitId::WhitePantiesBarefoot, "white_panties_barefoot", "White Cotton Panties Barefoot", CharacterOutfitPreset::HannahWhitePanties, 1u, {WardrobeItemId::WhiteCottonPanties}},
    {WardrobeOutfitId::WhiteUnderwearBarefoot, "white_underwear_barefoot", "White Cotton Bralette & Panties Barefoot", CharacterOutfitPreset::HannahWhiteUnderwear, 2u, {WardrobeItemId::WhiteCottonBralette, WardrobeItemId::WhiteCottonPanties}},
}};

constexpr float kClosetMinX = 2.74f, kClosetMaxX = 4.60f, kClosetDivX = 3.98f;
constexpr float kClosetZ = 6.88f, kClosetRailY = 1.78f;
constexpr float kHamperX = 2.50f, kHamperZ = 6.96f;

float garment_uv_tag(const WardrobeItemSpec& sp) noexcept {
  const auto& c = sp.fabric.base_rgb;
  return clamp01(0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2]);
}

void append_draped_garment(
    ProceduralBoneMesh& m, const V3& top_c, float height, float half_w, float half_t,
    float flare, float phase, float uv_u, bool is_outerwear, bool is_bar_hung) {
  constexpr int kRows = 12, kSegs = 20;
  const uint32_t v0 = static_cast<uint32_t>(m.positions.size() / 3u);
  const size_t i0 = m.indices.size();
  const float y_bot = top_c.y - height;
  const uint32_t bot_p = push_vert(m, {top_c.x, y_bot, top_c.z}, {0, -1, 0}, gym_mat::kWovenGarment, uv_u, 0.0f, 192u);
  std::vector<uint32_t> rings(static_cast<size_t>(kRows * kSegs));
  for (int r = 0; r < kRows; ++r) {
    const float v = static_cast<float>(r) / static_cast<float>(kRows - 1), grav = (1.0f - v) * (1.0f - 0.30f * v);
    const float rw = half_w * (1.0f - (is_outerwear ? 0.03f : (is_bar_hung ? 0.04f : 0.12f)) * std::sin(kPi * v) + flare * (1.0f - v));
    const float rt = half_t * (0.82f + 0.36f * (1.0f - v));
    for (int i = 0; i < kSegs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(kSegs), ct = std::cos(th), st = std::sin(th);
      const float wave = std::sin(4.0f * th + phase) * 0.65f + std::sin(7.0f * th + 1.6f * phase) * 0.35f;
      const float wy = lerpf(y_bot, top_c.y, v) - v * v * (is_bar_hung ? 0.008f : 0.048f) * st * st + (1.0f - v) * 0.006f * std::cos(5.0f * th + phase);
      const uint8_t ao = static_cast<uint8_t>(std::clamp(static_cast<int>(228.0f + 16.0f * wave - 18.0f * (1.0f - v)), 184, 246));
      rings[static_cast<size_t>(r * kSegs + i)] =
          push_vert(m, {top_c.x + rt * ct + grav * (is_outerwear ? 0.011f : 0.0085f) * wave, wy, top_c.z + rw * st * (1.0f + 0.04f * grav * wave)},
                    {ct, 0.0f, st}, gym_mat::kWovenGarment, uv_u, v, ao);
    }
  }
  const uint32_t top_p = push_vert(m, {top_c.x, top_c.y + 0.006f, top_c.z}, {0, 1, 0}, gym_mat::kWovenGarment, uv_u, 1.0f, 236u);
  stitch_closed_rings(m, bot_p, top_p, rings, static_cast<size_t>(kRows), kSegs);
  recompute_smooth_normals(m, v0, static_cast<uint32_t>(m.positions.size() / 3u), i0, m.indices.size());
}

void append_folded_knit_stack(ProceduralBoneMesh& m, const V3& base_c, float width_x, float total_h, float depth_z, int layers, float uv_u) {
  const float lh = total_h / static_cast<float>(std::max(1, layers));
  for (int l = 0; l < layers; ++l) {
    append_chamfered_box_aa(m, {base_c.x + ((l % 2 == 0) ? 0.003f : -0.003f), base_c.y + (static_cast<float>(l) + 0.5f) * lh, base_c.z},
                            {0.5f * width_x, 0.48f * lh, 0.5f * depth_z}, std::min(0.009f, 0.38f * lh),
                            gym_mat::kFoldedKnitJute, uv_u, static_cast<uint8_t>(218u + std::min(l * 8, 22)));
  }
}

void append_footwear_pair(ProceduralBoneMesh& m, const V3& base_c, bool is_pointe, float uv_u) {
  for (float dx : {-0.062f, 0.062f}) {
    const float cx = base_c.x + dx;
    if (is_pointe) {
      append_chamfered_box_aa(m, {cx, base_c.y + 0.005f, base_c.z}, {0.032f, 0.005f, 0.108f}, 0.002f, gym_mat::kBeechOakWood, 0.55f, 206u);
      append_chamfered_box_aa(m, {cx, base_c.y + 0.022f, base_c.z - 0.015f}, {0.030f, 0.014f, 0.095f}, 0.007f, gym_mat::kWovenGarment, uv_u, 236u);
      append_chamfered_box_aa(m, {cx, base_c.y + 0.024f, base_c.z - 0.092f}, {0.022f, 0.015f, 0.022f}, 0.004f, gym_mat::kWovenGarment, uv_u, 240u);
      append_tube_path(m, {{cx - 0.020f, base_c.y + 0.034f, base_c.z + 0.035f}, {cx - 0.012f, base_c.y + 0.052f, base_c.z + 0.012f},
                           {cx + 0.012f, base_c.y + 0.052f, base_c.z + 0.012f}, {cx + 0.020f, base_c.y + 0.034f, base_c.z + 0.035f}},
                       0.0045f, 6, gym_mat::kWovenGarment, uv_u, 238u);
    } else {
      append_chamfered_box_aa(m, {cx, base_c.y + 0.013f, base_c.z}, {0.043f, 0.013f, 0.120f}, 0.005f, gym_mat::kDarkRubberSteel, 0.30f, 202u);
      append_chamfered_box_aa(m, {cx, base_c.y + 0.036f, base_c.z - 0.010f}, {0.039f, 0.018f, 0.104f}, 0.011f, gym_mat::kWovenGarment, uv_u, 234u);
      append_chamfered_box_aa(m, {cx, base_c.y + 0.062f, base_c.z + 0.044f}, {0.036f, 0.024f, 0.050f}, 0.011f, gym_mat::kWovenGarment, uv_u, 236u);
      append_chamfered_box_aa(m, {cx, base_c.y + 0.072f, base_c.z - 0.002f}, {0.024f, 0.018f, 0.016f}, 0.006f, gym_mat::kWovenGarment, uv_u, 240u);
    }
  }
}

}  // namespace

// ============================================================================
// Public Apparatus Physics, Anchors & Mesh Dispatch
// ============================================================================

const char* gym_apparatus_name(GymApparatusKind kind) noexcept {
  static constexpr std::array<const char*, kGymApparatusCount> kNames{{
      "Pull-Up Bar", "65cm Swiss Gym Ball", "Swedish Stall Wall", "Ballet Barre",
      "Wooden Gymnastics Rings", "Gymnastics Parallettes", "Gymnastics Crash Mat",
      "Cork Yoga Blocks", "Latex Resistance Band", "Studio Dumbbells Pair",
      "Studio Kettlebell", "EVA Foam Roller", "Speed Jump Rope",
  }};
  const size_t i = static_cast<size_t>(kind);
  return (i < kGymApparatusCount) ? kNames[i] : "Unknown Apparatus";
}

void step_pull_up_bar_physics(PullUpBarState& bar, float load_n, float dt_s) noexcept {
  if (dt_s <= 0.0f || !std::isfinite(dt_s)) return;
  const float f = std::isfinite(load_n) ? std::max(0.0f, load_n) : 0.0f;
  bar.applied_load_n = f;
  const float r_o = std::max(0.006f, bar.outer_radius_m), r_i = std::max(0.0f, r_o - bar.wall_thickness_m);
  const float ei = 200.0e9f * std::max(1e-10f, 0.25f * kPi * (std::pow(r_o, 4.0f) - std::pow(r_i, 4.0f)));
  const float l = std::max(0.4f, bar.bar_span_m), a = clampf(0.5f * l - bar.grip_half_width_m, 0.05f, 0.45f * l);
  const float target = clampf((0.5f * f) * a * (3.0f * l * l - 4.0f * a * a) / (24.0f * ei) + f * 9.5e-7f, 0.0f, 0.025f);
  const int sub = std::max(1, static_cast<int>(std::ceil(dt_s / 0.004f)));
  const float h = dt_s / static_cast<float>(sub);
  for (int s = 0; s < sub; ++s) {
    bar.deflection_vel_m_s += (5184.0f * (target - bar.deflection_m) - 103.68f * bar.deflection_vel_m_s) * h;
    bar.deflection_m = clampf(bar.deflection_m + bar.deflection_vel_m_s * h, 0.0f, 0.025f);
  }
}

void step_gym_ball_physics(GymBallState& ball, float dt_s, const std::array<float, 3>& body_contact_pos, float load_n) noexcept {
  if (dt_s <= 0.0f || !std::isfinite(dt_s)) return;
  const float f = std::isfinite(load_n) ? clampf(load_n, 0.0f, 2200.0f) : 0.0f;
  ball.applied_load_n = f;
  if (std::isfinite(body_contact_pos[0]) && std::isfinite(body_contact_pos[1]) && std::isfinite(body_contact_pos[2])) {
    ball.contact_world_pos = body_contact_pos;
  }
  const float r = std::max(0.15f, ball.rest_radius_m), max_ind = 0.44f * r, m_roll = (5.0f / 3.0f) * std::max(0.5f, ball.mass_kg);
  const int sub = std::max(1, static_cast<int>(std::ceil(dt_s / 0.003f)));
  const float h = dt_s / static_cast<float>(sub);
  for (int s = 0; s < sub; ++s) {
    const float d = std::max(0.0f, ball.indent_m), f_rest = 5200.0f * d + 12500.0f * d * std::sqrt(d);
    ball.indent_vel_m_s += ((f - f_rest - 240.0f * ball.indent_vel_m_s) / 2.4f) * h;
    ball.indent_m += ball.indent_vel_m_s * h;
    if (ball.indent_m <= 0.0f) { ball.indent_m = 0.0f; ball.indent_vel_m_s = std::max(0.0f, ball.indent_vel_m_s); }
    if (ball.indent_m >= max_ind) { ball.indent_m = max_ind; ball.indent_vel_m_s = std::min(0.0f, ball.indent_vel_m_s); }
    const float fx = (f > 1.0f) ? (0.16f * f * clampf(ball.center_pos[0] - ball.contact_world_pos[0], -0.24f, 0.24f) / r) : 0.0f;
    const float fz = (f > 1.0f) ? (0.16f * f * clampf(ball.center_pos[2] - ball.contact_world_pos[2], -0.24f, 0.24f) / r) : 0.0f;
    const float c_roll = 4.2f + 0.008f * f;
    ball.velocity_m_s[0] += ((fx - c_roll * ball.velocity_m_s[0]) / m_roll) * h;
    ball.velocity_m_s[2] += ((fz - c_roll * ball.velocity_m_s[2]) / m_roll) * h;
    ball.velocity_m_s[1] = 0.0f;
    ball.center_pos[0] += ball.velocity_m_s[0] * h;
    ball.center_pos[2] += ball.velocity_m_s[2] * h;
    if (ball.center_pos[0] < 0.85f) { ball.center_pos[0] = 0.85f; ball.velocity_m_s[0] = std::fabs(ball.velocity_m_s[0]) * 0.4f; }
    if (ball.center_pos[0] > 5.25f) { ball.center_pos[0] = 5.25f; ball.velocity_m_s[0] = -std::fabs(ball.velocity_m_s[0]) * 0.4f; }
    if (ball.center_pos[2] < 0.85f) { ball.center_pos[2] = 0.85f; ball.velocity_m_s[2] = std::fabs(ball.velocity_m_s[2]) * 0.4f; }
    if (ball.center_pos[2] > 3.75f) { ball.center_pos[2] = 3.75f; ball.velocity_m_s[2] = -std::fabs(ball.velocity_m_s[2]) * 0.4f; }
    ball.angular_vel_rad_s = {ball.velocity_m_s[2] / r, 0.0f, -ball.velocity_m_s[0] / r};
    ball.rotation_rad[0] += ball.angular_vel_rad_s[0] * h;
    ball.rotation_rad[2] += ball.angular_vel_rad_s[2] * h;
  }
  ball.equatorial_bulge_m = 0.28f * ball.indent_m;
  ball.center_pos[1] = r - 0.28f * ball.indent_m;
}

void apply_gym_rings_impulse(GymRingsState& rings, bool left_ring, const std::array<float, 2>& horiz_impulse_n_s) noexcept {
  const float inv_ml = 1.0f / (1.85f * std::max(0.35f, rings.strap_length_m));
  auto& om = left_ring ? rings.left_omega_rad_s : rings.right_omega_rad_s;
  if (std::isfinite(horiz_impulse_n_s[0])) om[0] += clampf(horiz_impulse_n_s[0] * inv_ml, -6.0f, 6.0f);
  if (std::isfinite(horiz_impulse_n_s[1])) om[1] += clampf(horiz_impulse_n_s[1] * inv_ml, -6.0f, 6.0f);
}

void step_gym_rings_physics(
    GymRingsState& rings, float dt_s, const std::array<float, 3>& left_force_n,
    const std::array<float, 3>& right_force_n, bool grasped_both) noexcept {
  if (dt_s <= 0.0f || !std::isfinite(dt_s)) return;
  rings.grasped_both = grasped_both;
  const float l = std::max(0.35f, rings.strap_length_m), gl = kGravityMps2 / l;
  const float m_eff = grasped_both ? 3.2f : 1.85f, inv_ml = 1.0f / (m_eff * l);
  const float kc = grasped_both ? 3.6f : 0.0f, cc = grasped_both ? 0.30f : 0.0f;
  const int sub = std::max(1, static_cast<int>(std::ceil(dt_s / 0.004f)));
  const float h = dt_s / static_cast<float>(sub);
  for (int s = 0; s < sub; ++s) {
    for (size_t ax = 0; ax < 2u; ++ax) {
      const size_t fi = (ax == 0u) ? 0u : 2u;
      const float fl = std::isfinite(left_force_n[fi]) ? left_force_n[fi] : 0.0f;
      const float fr = std::isfinite(right_force_n[fi]) ? right_force_n[fi] : 0.0f;
      const float tl = rings.left_angle_rad[ax], tr = rings.right_angle_rad[ax];
      const float wl = rings.left_omega_rad_s[ax], wr = rings.right_omega_rad_s[ax];
      const float cpl = kc * (tr - tl) + cc * (wr - wl);
      rings.left_omega_rad_s[ax] = wl + (-gl * std::sin(tl) - 0.44f * wl + cpl + fl * inv_ml) * h;
      rings.right_omega_rad_s[ax] = wr + (-gl * std::sin(tr) - 0.44f * wr - cpl + fr * inv_ml) * h;
      rings.left_angle_rad[ax] = clampf(tl + rings.left_omega_rad_s[ax] * h, -0.52f, 0.52f);
      rings.right_angle_rad[ax] = clampf(tr + rings.right_omega_rad_s[ax] * h, -0.52f, 0.52f);
    }
  }
  auto rpos = [&](const std::array<float, 3>& anc, const std::array<float, 2>& ang) -> std::array<float, 3> {
    return {anc[0] + l * std::sin(ang[0]) * std::cos(ang[1]), anc[1] - l * std::cos(ang[0]) * std::cos(ang[1]), anc[2] + l * std::sin(ang[1])};
  };
  rings.left_ring_pos = rpos(rings.left_anchor, rings.left_angle_rad);
  rings.right_ring_pos = rpos(rings.right_anchor, rings.right_angle_rad);
  const float wl2 = rings.left_omega_rad_s[0] * rings.left_omega_rad_s[0] + rings.left_omega_rad_s[1] * rings.left_omega_rad_s[1];
  const float wr2 = rings.right_omega_rad_s[0] * rings.right_omega_rad_s[0] + rings.right_omega_rad_s[1] * rings.right_omega_rad_s[1];
  rings.left_tension_n = std::max(1.0f, m_eff * (kGravityMps2 + l * wl2) + std::max(0.0f, -left_force_n[1]));
  rings.right_tension_n = std::max(1.0f, m_eff * (kGravityMps2 + l * wr2) + std::max(0.0f, -right_force_n[1]));
}

void step_crash_mat_physics(CrashMatState& mat, float dt_s, const std::array<float, 3>& contact_pos, float load_n) noexcept {
  if (dt_s <= 0.0f || !std::isfinite(dt_s)) return;
  const float f = std::isfinite(load_n) ? std::max(0.0f, load_n) : 0.0f;
  mat.applied_load_n = f;
  if (std::isfinite(contact_pos[0]) && std::isfinite(contact_pos[1]) && std::isfinite(contact_pos[2])) mat.contact_pos = contact_pos;
  mat.indent_m = lerpf(mat.indent_m, clampf(f / 17500.0f, 0.0f, 0.038f), 1.0f - std::exp(-dt_s / 0.075f));
}

float evaluate_resistance_band_tension_n(float stretch_ratio) noexcept {
  if (!std::isfinite(stretch_ratio) || stretch_ratio <= 1.0f) return 0.0f;
  const float lam = clampf(stretch_ratio, 1.0f, 4.5f);
  return 38.0f * (lam - 1.0f / (lam * lam));
}

std::vector<GymApparatusAnchor> build_gym_apparatus_anchors(const GymApparatusPhysicsState& st) {
  const auto lg = st.pull_up_bar.left_grip_pos(), rg = st.pull_up_bar.right_grip_pos();
  const auto bc = st.gym_ball.center_pos, mc = st.crash_mat.center_pos;
  const float btop = bc[1] + st.gym_ball.rest_radius_m - 0.72f * st.gym_ball.indent_m;
  const float mtop = mc[1] + 0.5f * st.crash_mat.size_m[1] - st.crash_mat.indent_m;
  const std::array<float, 3> rc{0.5f * (st.gym_rings.left_ring_pos[0] + st.gym_rings.right_ring_pos[0]),
                                0.5f * (st.gym_rings.left_ring_pos[1] + st.gym_rings.right_ring_pos[1]),
                                0.5f * (st.gym_rings.left_ring_pos[2] + st.gym_rings.right_ring_pos[2])};
  return {
      {GymApparatusKind::PullUpBar, "pull_up_bar", gym_apparatus_name(GymApparatusKind::PullUpBar),
       st.pull_up_bar.bar_center, {2.85f, 0.0f, 1.18f}, st.pull_up_bar.bar_center, lg, rg, 0.0f,
       {GymnasticMoveId::BarDeadHang, GymnasticMoveId::BarStrictPullUp, GymnasticMoveId::BarHangingLegRaise, GymnasticMoveId::BarInvertedHang}},
      {GymApparatusKind::GymBall, "gym_ball", gym_apparatus_name(GymApparatusKind::GymBall),
       bc, {bc[0], 0.0f, bc[2] + 0.60f}, {bc[0], btop, bc[2]}, {bc[0] + 0.22f, btop, bc[2]}, {bc[0] - 0.22f, btop, bc[2]}, 0.0f,
       {GymnasticMoveId::BallSeatedBounce, GymnasticMoveId::BallSupineBackbend, GymnasticMoveId::BallPronePlankRollout}},
      {GymApparatusKind::SwedishWall, "swedish_wall", gym_apparatus_name(GymApparatusKind::SwedishWall),
       {5.40f, 1.25f, 1.70f}, {4.85f, 0.0f, 1.70f}, {5.24f, 2.29f, 1.70f}, {5.24f, 2.29f, 1.48f}, {5.24f, 2.29f, 1.92f}, -0.5f * kPi,
       {GymnasticMoveId::SwedishWallBackbend, GymnasticMoveId::SwedishWallHangingPike}},
      {GymApparatusKind::BalletBarre, "ballet_barre", gym_apparatus_name(GymApparatusKind::BalletBarre),
       {4.55f, 1.05f, 0.74f}, {4.55f, 0.0f, 1.20f}, {4.55f, 1.05f, 0.74f}, {4.75f, 1.05f, 0.74f}, {4.35f, 1.05f, 0.74f}, 0.0f,
       {GymnasticMoveId::BarreHighLegStretch, GymnasticMoveId::BarreAssistedVerticalSplit}},
      {GymApparatusKind::GymRings, "gym_rings", gym_apparatus_name(GymApparatusKind::GymRings),
       rc, {rc[0], 0.0f, rc[2] + 0.50f}, rc, st.gym_rings.left_ring_pos, st.gym_rings.right_ring_pos, 0.0f,
       {GymnasticMoveId::RingSupportHold}},
      {GymApparatusKind::Parallettes, "parallettes", gym_apparatus_name(GymApparatusKind::Parallettes),
       {2.68f, 0.30f, 1.58f}, {2.68f, 0.0f, 2.08f}, {2.68f, 0.30f, 1.58f}, {2.91f, 0.30f, 1.58f}, {2.45f, 0.30f, 1.58f}, 0.0f,
       {GymnasticMoveId::HandstandBalance}},
      {GymApparatusKind::GymCrashMat, "gym_crash_mat", gym_apparatus_name(GymApparatusKind::GymCrashMat),
       mc, {mc[0], 0.0f, mc[2] - 0.75f}, {mc[0], mtop, mc[2]}, {mc[0] + 0.20f, mtop, mc[2]}, {mc[0] - 0.20f, mtop, mc[2]}, 0.0f,
       {GymnasticMoveId::HandstandBalance, GymnasticMoveId::CartwheelCycle, GymnasticMoveId::BackWalkover, GymnasticMoveId::NeedleScaleSplit, GymnasticMoveId::BridgeKickover}},
      {GymApparatusKind::YogaBlocks, "yoga_blocks", gym_apparatus_name(GymApparatusKind::YogaBlocks),
       {2.62f, 0.15f, 3.62f}, {2.62f, 0.0f, 3.20f}, {2.62f, 0.15f, 3.62f}, {2.76f, 0.15f, 3.62f}, {2.48f, 0.15f, 3.62f}, 0.0f,
       {GymnasticMoveId::OversplitOnBlocks}},
      {GymApparatusKind::ResistanceBand, "resistance_band", gym_apparatus_name(GymApparatusKind::ResistanceBand),
       {5.20f, 0.92f, 1.70f}, {4.70f, 0.0f, 1.70f}, {5.08f, 0.92f, 1.70f}, {5.08f, 0.96f, 1.70f}, {5.08f, 0.88f, 1.70f}, -0.5f * kPi, {}},
      {GymApparatusKind::DumbbellsPair, "dumbbells_pair", gym_apparatus_name(GymApparatusKind::DumbbellsPair),
       {5.38f, 0.052f, 2.61f}, {4.95f, 0.0f, 2.61f}, {5.38f, 0.052f, 2.61f}, {5.38f, 0.052f, 2.74f}, {5.38f, 0.052f, 2.48f}, -0.5f * kPi, {}},
      {GymApparatusKind::Kettlebell, "kettlebell", gym_apparatus_name(GymApparatusKind::Kettlebell),
       {5.38f, 0.18f, 3.16f}, {4.95f, 0.0f, 3.16f}, {5.38f, 0.22f, 3.16f}, {5.38f, 0.22f, 3.19f}, {5.38f, 0.22f, 3.13f}, -0.5f * kPi, {}},
      {GymApparatusKind::FoamRoller, "foam_roller", gym_apparatus_name(GymApparatusKind::FoamRoller),
       {3.52f, 0.077f, 3.66f}, {3.52f, 0.0f, 3.38f}, {3.52f, 0.15f, 3.66f}, {3.68f, 0.15f, 3.66f}, {3.36f, 0.15f, 3.66f}, 0.0f, {}},
      {GymApparatusKind::JumpRope, "jump_rope", gym_apparatus_name(GymApparatusKind::JumpRope),
       {4.18f, 0.016f, 3.68f}, {4.18f, 0.0f, 3.38f}, {4.02f, 0.016f, 3.68f}, {4.02f, 0.016f, 3.74f}, {4.02f, 0.016f, 3.62f}, 0.0f, {}},
  };
}

std::vector<ProceduralBoneMesh> build_gymnastics_apparatus_meshes(const GymApparatusPhysicsState& st) {
  std::vector<ProceduralBoneMesh> meshes(kGymApparatusCount);
  bs::parallel_for_range(0u, kGymApparatusCount, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) switch (static_cast<GymApparatusKind>(i)) {
      case GymApparatusKind::PullUpBar: meshes[i] = build_pull_up_bar_mesh(st.pull_up_bar); break;
      case GymApparatusKind::GymBall: meshes[i] = build_gym_ball_mesh(st.gym_ball); break;
      case GymApparatusKind::SwedishWall: meshes[i] = build_swedish_wall_mesh(); break;
      case GymApparatusKind::BalletBarre: meshes[i] = build_ballet_barre_mesh(); break;
      case GymApparatusKind::GymRings: meshes[i] = build_gym_rings_mesh(st.gym_rings); break;
      case GymApparatusKind::Parallettes: meshes[i] = build_parallettes_mesh(); break;
      case GymApparatusKind::GymCrashMat: meshes[i] = build_crash_mat_mesh(st.crash_mat); break;
      case GymApparatusKind::YogaBlocks: meshes[i] = build_yoga_blocks_mesh(); break;
      case GymApparatusKind::ResistanceBand: meshes[i] = build_resistance_band_mesh(st.resistance_band); break;
      case GymApparatusKind::DumbbellsPair: meshes[i] = build_dumbbells_mesh(); break;
      case GymApparatusKind::Kettlebell: meshes[i] = build_kettlebell_mesh(); break;
      case GymApparatusKind::FoamRoller: meshes[i] = build_foam_roller_mesh(); break;
      case GymApparatusKind::JumpRope: meshes[i] = build_jump_rope_mesh(); break;
      default: break;
    }
  }, 1u);
  return meshes;
}

// ============================================================================
// 18 Procedural Gymnastic & Acrobatic Animations
// ============================================================================

const GymnasticMoveMetadata& gymnastic_move_metadata(GymnasticMoveId move) noexcept {
  return kMoveCatalog[(static_cast<size_t>(move) < kGymnasticMoveCount) ? static_cast<size_t>(move) : 0u];
}
std::array<float, 3> gymnastic_joint_rom_min_deg(uint32_t j) noexcept { return kRigSpec[(j < kJoints) ? j : 0u].rom_min; }
std::array<float, 3> gymnastic_joint_rom_max_deg(uint32_t j) noexcept { return kRigSpec[(j < kJoints) ? j : 0u].rom_max; }

GymnasticPoseSample evaluate_gymnastic_move_pose(
    GymnasticMoveId move, float time_s, float body_mass_kg, float stature_m,
    const GymApparatusPhysicsState* apparatus_state) noexcept {
  const GymApparatusPhysicsState def_st{};
  const GymApparatusPhysicsState& st = apparatus_state ? *apparatus_state : def_st;
  const auto& meta = gymnastic_move_metadata(move);
  const float weight_n = clampf(std::isfinite(body_mass_kg) ? body_mass_kg : 58.0f, 35.0f, 130.0f) * kGravityMps2;
  const float hs = clampf((std::isfinite(stature_m) ? stature_m : 1.68f) / 1.68f, 0.78f, 1.25f), stand_y = 0.91f * hs;
  const float dur = std::max(0.4f, meta.cycle_duration_s);
  const float u = std::fmod((std::isfinite(time_s) && time_s > 0.0f) ? time_s : 0.0f, dur) / dur;
  const float cyc = 0.5f - 0.5f * std::cos(kTwoPi * u), sw = std::sin(kTwoPi * u), sw2 = std::sin(2.0f * kTwoPi * u);

  GymnasticPoseSample p{};
  p.move = move; p.normalized_phase_01 = u;
  p.effort.metabolic_met = meta.base_met * (0.90f + 0.22f * cyc);
  p.effort.heart_rate_delta_bpm = meta.peak_hr_delta_bpm * (0.78f + 0.22f * cyc);
  p.effort.sweat_rate_multiplier = meta.sweat_multiplier * (0.88f + 0.24f * cyc);

  const auto bar_l = st.pull_up_bar.left_grip_pos(), bar_r = st.pull_up_bar.right_grip_pos();
  const float bx = st.pull_up_bar.bar_center[0], by = 0.5f * (bar_l[1] + bar_r[1]), bz = st.pull_up_bar.bar_center[2];
  const auto bc = st.gym_ball.center_pos, mc = st.crash_mat.center_pos;
  const float btop = bc[1] + st.gym_ball.rest_radius_m - 0.72f * st.gym_ball.indent_m;
  const float mtop = mc[1] + 0.5f * st.crash_mat.size_m[1] - st.crash_mat.indent_m;

  switch (move) {
    case GymnasticMoveId::BarDeadHang:
      p.world_pelvis_pos = {bx + 0.008f * sw, by - 1.04f * hs - 0.015f * cyc, bz + 0.006f * sw2};
      p.root_rot_deg = {2.0f * sw, 0.0f, 1.5f * sw};
      set_spine(p, -3.0f - 2.0f * cyc, -4.0f - 1.5f * cyc, -4.0f);
      set_arms(p, -12.0f + 4.0f * cyc, 24.0f - 4.0f * cyc, -162.0f, 8.0f, 10.0f, -5.0f, -12.0f);
      set_legs(p, -4.0f + 2.0f * sw, 0.0f, 2.0f, 14.0f, 34.0f); lock_hands(p, bar_l, bar_r);
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * (1.0f + 0.03f * cyc); break;
    case GymnasticMoveId::BarStrictPullUp:
      p.world_pelvis_pos = {bx, (by - 1.04f * hs) + 0.44f * hs * cyc, bz - 0.04f * cyc}; p.root_rot_deg = {lerpf(3.0f, -8.0f, cyc), 0.0f, 0.0f};
      set_spine(p, lerpf(-2.0f, 6.0f, cyc), lerpf(-3.0f, -10.0f, cyc), lerpf(-4.0f, -16.0f, cyc));
      set_arms(p, lerpf(-12.0f, 8.0f, cyc), lerpf(24.0f, -6.0f, cyc), lerpf(-160.0f, -34.0f, cyc),
               lerpf(8.0f, 22.0f, cyc), lerpf(10.0f, 48.0f, cyc), lerpf(-8.0f, -132.0f, cyc), lerpf(-10.0f, 18.0f, cyc));
      set_legs(p, lerpf(-4.0f, -16.0f, cyc), 0.0f, 2.0f, lerpf(16.0f, 42.0f, cyc), 38.0f); lock_hands(p, bar_l, bar_r);
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * (1.0f + 0.26f * std::max(0.0f, sw) - 0.08f * std::max(0.0f, -sw)); break;
    case GymnasticMoveId::BarHangingLegRaise:
      p.world_pelvis_pos = {bx, by - 1.02f * hs + 0.06f * cyc, bz - 0.06f * cyc}; p.root_rot_deg = {lerpf(2.0f, -30.0f, cyc), 0.0f, 0.0f};
      set_spine(p, lerpf(2.0f, 28.0f, cyc), lerpf(0.0f, 14.0f, cyc), -6.0f);
      set_arms(p, -10.0f, 20.0f, lerpf(-160.0f, -142.0f, cyc), 6.0f, 10.0f, lerpf(-6.0f, -16.0f, cyc));
      set_legs(p, lerpf(-8.0f, -124.0f, cyc), 0.0f, 3.0f, 6.0f, 44.0f); lock_hands(p, bar_l, bar_r);
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * (1.0f + 0.14f * cyc); break;
    case GymnasticMoveId::BarInvertedHang:
      p.world_pelvis_pos = {bx, by - 0.68f * hs + 0.03f * sw, bz}; p.root_rot_deg = {174.0f - 4.0f * sw, 0.0f, 0.0f};
      set_spine(p, -8.0f, -6.0f, -12.0f); set_arms(p, 6.0f, 8.0f, -28.0f, 10.0f, 16.0f, -18.0f);
      set_legs(p, -6.0f, 0.0f, 4.0f, 4.0f, 46.0f); lock_hands(p, bar_l, bar_r);
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * 1.05f; break;
    case GymnasticMoveId::BallSeatedBounce:
      p.world_pelvis_pos = {bc[0], btop + 0.06f + 0.045f * cyc, bc[2]}; p.root_rot_deg = {-4.0f, 2.0f * sw, 0.0f};
      set_spine(p, 6.0f, 4.0f); set_arms(p, 0.0f, 0.0f, -18.0f, -12.0f, 24.0f + 8.0f * cyc, -42.0f);
      set_legs(p, -84.0f + 6.0f * cyc, 10.0f, 14.0f, 88.0f - 6.0f * cyc, -4.0f);
      lock_feet(p, {bc[0] + 0.16f, 0.0f, bc[2] + 0.42f}, {bc[0] - 0.16f, 0.0f, bc[2] + 0.42f});
      p.effort.apparatus_load_n = weight_n * (0.82f + 0.28f * (1.0f - cyc)); break;
    case GymnasticMoveId::BallSupineBackbend:
      p.world_pelvis_pos = {bc[0], btop + 0.04f, bc[2] + 0.12f}; p.root_rot_deg = {-92.0f - 6.0f * cyc, 0.0f, 0.0f};
      set_spine(p, -22.0f - 3.0f * cyc, -18.0f - 2.0f * cyc, -18.0f, -12.0f);
      set_arms(p, -12.0f, 18.0f, -142.0f - 8.0f * cyc, 12.0f, 18.0f, -16.0f);
      set_legs(p, -18.0f, 6.0f, 10.0f, 76.0f, -8.0f);
      lock_feet(p, {bc[0] + 0.16f, 0.0f, bc[2] + 0.62f}, {bc[0] - 0.16f, 0.0f, bc[2] + 0.62f});
      p.effort.apparatus_load_n = weight_n * 0.88f; break;
    case GymnasticMoveId::BallPronePlankRollout: {
      const float rz = 0.014f * sw;
      p.world_pelvis_pos = {bc[0], 0.44f + 0.05f * cyc, bc[2] - 0.52f + 0.16f * cyc}; p.root_rot_deg = {78.0f + 6.0f * cyc, 0.0f, 0.0f};
      set_spine(p, -4.0f, -3.0f, -20.0f); set_arms(p, -10.0f * cyc, 10.0f, lerpf(-92.0f, -134.0f, cyc), -6.0f, 10.0f, lerpf(-84.0f, -38.0f, cyc));
      set_legs(p, -12.0f, 0.0f, 4.0f, 82.0f, 0.0f); lock_hands(p, {bc[0] + 0.14f, btop, bc[2] + rz}, {bc[0] - 0.14f, btop, bc[2] + rz});
      p.effort.grip_load_n = weight_n * 0.46f; p.effort.apparatus_load_n = weight_n * 0.58f; break;
    }
    case GymnasticMoveId::BarreHighLegStretch:
      p.world_pelvis_pos = {4.55f, stand_y - 0.02f, 1.20f}; p.root_rot_deg = {12.0f + 18.0f * cyc, 0.0f, 0.0f};
      set_spine(p, 12.0f + 16.0f * cyc, 8.0f + 10.0f * cyc, -8.0f);
      set_j(p, kUpperArmL, -85.0f - 20.0f * cyc, -10.0f, 12.0f); set_j(p, kUpperArmR, -78.0f - 18.0f * cyc, 10.0f, -12.0f);
      set_sym(p, kForearmL, kForearmR, -14.0f); set_j(p, kThighL, -10.0f - 16.0f * cyc, 0.0f, 2.0f);
      set_j(p, kThighR, -108.0f - 12.0f * cyc, -6.0f, -4.0f); set_j(p, kFootR, 44.0f);
      lock_feet(p, {4.63f, 0.0f, 1.20f}, {4.46f, 1.05f, 0.74f});
      p.effort.grip_load_n = weight_n * 0.12f; p.effort.apparatus_load_n = weight_n * 0.24f; break;
    case GymnasticMoveId::BarreAssistedVerticalSplit: {
      const float env = 0.25f + 0.75f * cyc;
      p.world_pelvis_pos = {4.55f, stand_y, 1.14f}; p.root_rot_deg = {120.0f * env, 0.0f, 0.0f};
      set_spine(p, 28.0f * env, 14.0f * env, -30.0f * env, -18.0f * env);
      set_j(p, kUpperArmL, -96.0f * env, -12.0f * env, 8.0f); set_j(p, kUpperArmR, -82.0f * env, 14.0f * env, -16.0f);
      set_sym(p, kForearmL, kForearmR, -10.0f * env); set_j(p, kThighL, -120.0f * env, 0.0f, 2.0f);
      set_j(p, kThighR, 56.0f * env, -6.0f * env, -2.0f); set_j(p, kFootR, 46.0f * env);
      p.right_hand_world = {4.35f, 1.05f, 0.74f}; p.right_hand_locked = true;
      p.left_foot_world = {4.62f, 0.0f, 1.14f}; p.left_foot_locked = true;
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * 0.22f; break;
    }
    case GymnasticMoveId::SwedishWallBackbend: {
      const float env = 0.25f + 0.75f * cyc;
      p.world_pelvis_pos = {4.88f, stand_y - 0.06f * env, 1.70f}; p.root_rot_deg = {-44.0f * env, -90.0f, 0.0f};
      set_spine(p, -23.0f * env, -19.0f * env, -22.0f * env);
      set_arms(p, -12.0f * env, 18.0f * env, -152.0f * env, 10.0f, 14.0f, -24.0f * env);
      set_legs(p, 18.0f * env, 0.0f, 6.0f, 26.0f * env, 0.0f); lock_hands(p, {5.38f, 1.36f, 1.50f}, {5.38f, 1.36f, 1.90f});
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * 0.34f; break;
    }
    case GymnasticMoveId::SwedishWallHangingPike:
      p.world_pelvis_pos = {5.22f, 2.29f - 1.02f * hs, 1.70f}; p.root_rot_deg = {-12.0f * cyc, -90.0f, 0.0f};
      set_spine(p, 16.0f * cyc, 6.0f * cyc); set_arms(p, -10.0f, 22.0f, -162.0f, 6.0f, 10.0f, -6.0f);
      set_legs(p, lerpf(-10.0f, -106.0f, cyc), 0.0f, 2.0f, 4.0f, 42.0f); lock_hands(p, {5.24f, 2.29f, 1.48f}, {5.24f, 2.29f, 1.92f});
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * (1.0f + 0.12f * cyc); break;
    case GymnasticMoveId::RingSupportHold: {
      const auto rl = st.gym_rings.left_ring_pos, rr = st.gym_rings.right_ring_pos;
      p.world_pelvis_pos = {0.5f * (rl[0] + rr[0]) + 0.012f * sw, 0.5f * (rl[1] + rr[1]) + 0.12f * hs, 0.5f * (rl[2] + rr[2]) + 0.010f * sw2};
      p.root_rot_deg = {4.0f + 1.5f * sw, 0.0f, 2.0f * sw2};
      set_spine(p, 8.0f, 6.0f); set_arms(p, 6.0f, -8.0f, 8.0f, 20.0f, 10.0f, -4.0f);
      set_legs(p, -8.0f, 0.0f, 2.0f, 4.0f, 44.0f); lock_hands(p, rl, rr);
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n * 1.04f; break;
    }
    case GymnasticMoveId::HandstandBalance:
      p.world_pelvis_pos = {mc[0] + 0.014f * sw, mtop + 0.98f * hs, mc[2] + 0.012f * sw2};
      p.root_rot_deg = {180.0f - (1.8f * sw + 0.7f * sw2), 0.0f, 1.4f * std::cos(kTwoPi * u)};
      set_spine(p, -4.0f + 1.5f * sw, -3.0f, -22.0f); set_arms(p, -12.0f, 20.0f, -162.0f, 8.0f, 8.0f, -3.0f, -70.0f + 2.0f * sw);
      set_legs(p, 2.0f, 0.0f, 1.5f, 2.0f, 46.0f); lock_hands(p, {mc[0] + 0.19f, mtop, mc[2]}, {mc[0] - 0.19f, mtop, mc[2]});
      p.effort.grip_load_n = p.effort.apparatus_load_n = weight_n; break;
    case GymnasticMoveId::CartwheelCycle: {
      const float apex = std::sin(kPi * u);
      p.world_pelvis_pos = {lerpf(mc[0] - 0.65f, mc[0] + 0.65f, u), mtop + stand_y + 0.10f * apex, mc[2]};
      p.root_rot_deg = {0.0f, 0.0f, 360.0f * u};
      set_spine(p, -4.0f * apex, 0.0f); set_arms(p, -10.0f, 18.0f, -154.0f, 8.0f, 16.0f, -6.0f, -64.0f * apex);
      set_legs(p, -10.0f * apex, 0.0f, 44.0f * apex + 8.0f, 4.0f, 44.0f * apex);
      p.effort.grip_load_n = weight_n * (0.25f + 0.95f * apex); p.effort.apparatus_load_n = weight_n * 1.15f; break;
    }
    case GymnasticMoveId::BackWalkover: {
      const float inv = std::sin(kPi * u);
      p.world_pelvis_pos = {mc[0], mtop + stand_y - 0.14f * std::sin(kTwoPi * u) + 0.12f * inv, lerpf(mc[2] + 0.35f, mc[2] - 0.35f, u)};
      p.root_rot_deg = {-360.0f * u, 0.0f, 0.0f}; set_spine(p, -22.0f * inv, -18.0f * inv, -18.0f * inv);
      set_arms(p, -12.0f * inv, 18.0f * inv, -158.0f * inv - 14.0f, 8.0f, 10.0f, -8.0f, -68.0f * inv);
      set_j(p, kThighL, -74.0f * inv, 0.0f, 4.0f); set_j(p, kThighR, 58.0f * inv, 0.0f, -4.0f);
      set_sym(p, kLowerLegL, kLowerLegR, 6.0f); set_sym(p, kFootL, kFootR, 46.0f * inv);
      p.effort.grip_load_n = weight_n * (0.20f + 0.90f * inv); p.effort.apparatus_load_n = weight_n * 1.12f; break;
    }
    case GymnasticMoveId::NeedleScaleSplit: {
      const float env = 0.25f + 0.75f * cyc;
      p.world_pelvis_pos = {mc[0], mtop + stand_y - 0.02f * env, mc[2]}; p.root_rot_deg = {126.0f * env, 0.0f, 0.0f};
      set_spine(p, 32.0f * env, 16.0f * env, -32.0f * env, -20.0f * env);
      set_arms(p, -12.0f * env, 6.0f * env, -96.0f * env, -12.0f * env, 6.0f * env, -8.0f * env);
      set_j(p, kThighL, -126.0f * env, 0.0f, 2.0f); set_j(p, kThighR, 58.0f * env, -4.0f * env, -2.0f); set_j(p, kFootR, 48.0f * env);
      p.left_foot_world = {mc[0] + 0.06f, mtop, mc[2]}; p.left_foot_locked = true;
      p.effort.grip_load_n = weight_n * 0.14f; p.effort.apparatus_load_n = weight_n; break;
    }
    case GymnasticMoveId::OversplitOnBlocks: {
      const float env = 0.30f + 0.70f * cyc;
      p.world_pelvis_pos = {2.62f, 0.19f + 0.05f * (1.0f - env), 3.62f}; p.root_rot_deg = {6.0f * env, 0.0f, 0.0f};
      set_spine(p, -10.0f * env, -6.0f * env); set_arms(p, 0.0f, 0.0f, -14.0f, 8.0f, 44.0f * env, -16.0f);
      set_j(p, kThighL, -118.0f * env, 4.0f, 4.0f); set_j(p, kThighR, 58.0f * env, -4.0f, -4.0f);
      set_sym(p, kLowerLegL, kLowerLegR, 2.0f); set_j(p, kFootL, 34.0f * env); set_j(p, kFootR, 46.0f * env);
      p.left_foot_world = {2.76f, 0.15f, 3.62f}; p.left_foot_locked = true;
      p.effort.grip_load_n = weight_n * 0.15f; p.effort.apparatus_load_n = weight_n * 0.50f; break;
    }
    case GymnasticMoveId::BridgeKickover: {
      const float kick = smoothstep01((u - 0.25f) / 0.35f) * (1.0f - smoothstep01((u - 0.65f) / 0.30f));
      p.world_pelvis_pos = {mc[0], mtop + lerpf(0.46f, 1.04f, kick) * hs, mc[2] - 0.20f * kick};
      p.root_rot_deg = {lerpf(-78.0f, -176.0f, kick), 0.0f, 0.0f};
      set_spine(p, lerpf(-22.0f, -10.0f, kick), lerpf(-18.0f, -8.0f, kick), -16.0f);
      set_arms(p, -14.0f, 18.0f, lerpf(-142.0f, -160.0f, kick), 12.0f, 14.0f, lerpf(-28.0f, -6.0f, kick), -68.0f);
      set_j(p, kThighL, lerpf(-14.0f, -68.0f, kick), 0.0f, 6.0f); set_j(p, kThighR, lerpf(-14.0f, 56.0f, kick), 0.0f, -6.0f);
      set_sym(p, kLowerLegL, kLowerLegR, lerpf(88.0f, 8.0f, kick)); set_sym(p, kFootL, kFootR, lerpf(-14.0f, 44.0f, kick));
      lock_hands(p, {mc[0] + 0.19f, mtop, mc[2] - 0.15f}, {mc[0] - 0.19f, mtop, mc[2] - 0.15f});
      p.effort.grip_load_n = weight_n * lerpf(0.54f, 1.05f, kick); p.effort.apparatus_load_n = weight_n * 1.08f; break;
    }
    default: break;
  }

  finalize_pose(p, hs);
  return p;
}

// ============================================================================
// Multi-Piece Interactive Wardrobe System & 3D Closet Display
// ============================================================================

const WardrobeItemSpec& wardrobe_item_spec(WardrobeItemId id) noexcept { return kWardrobeCatalog[(static_cast<size_t>(id) < kWardrobeItemCount) ? static_cast<size_t>(id) : 0u]; }
const WardrobeOutfitSpec& wardrobe_outfit_spec(WardrobeOutfitId id) noexcept { return kOutfitCatalog[(static_cast<size_t>(id) < kWardrobeOutfitCount) ? static_cast<size_t>(id) : 0u]; }
WardrobeSystem::WardrobeSystem() noexcept {
  uint8_t hang = 0u, shelf = 0u, shoe = 0u;
  for (size_t i = 0; i < kWardrobeItemCount; ++i) {
    const auto id = static_cast<WardrobeItemId>(i);
    const auto& sp = wardrobe_item_spec(id);
    auto& st = items_[i];
    st.id = id; st.location = ItemLocation::InCloset; st.cleanliness_01 = 1.0f; st.wetness_01 = 0.0f;
    st.closet_slot_index = (sp.slot == GarmentSlot::Footwear) ? shoe++ : (sp.hangs_on_hanger ? hang++ : shelf++);
    assign_closet_position(st);
  }
}
void WardrobeSystem::assign_closet_position(WardrobeItemState& st) const noexcept { st.world_pos = default_location_pos(st.id, ItemLocation::InCloset); }
std::array<float, 3> WardrobeSystem::default_location_pos(WardrobeItemId id, ItemLocation loc) const noexcept {
  const auto& sp = wardrobe_item_spec(id);
  const uint8_t idx = items_[static_cast<size_t>(id)].closet_slot_index;
  const float fi = static_cast<float>(static_cast<size_t>(id));
  switch (loc) {
    case ItemLocation::InCloset:
      if (sp.slot == GarmentSlot::Footwear) return {kClosetMinX + 0.30f + 0.42f * static_cast<float>(idx), 0.114f, kClosetZ};
      if (sp.hangs_on_hanger) return {kClosetMinX + 0.12f + 0.112f * static_cast<float>(idx), kClosetRailY - 0.34f, kClosetZ};
      // Keep folded WhiteCottonBralette (idx 10) on col 2 above GymWristWraps instead of overlapping tall BathTowel (idx 7, col 1).
      return {kClosetDivX + 0.115f + 0.185f * static_cast<float>((idx == 10u) ? 2u : (idx % 3u)),
              0.554f + 0.50f * static_cast<float>(std::min<uint8_t>(static_cast<uint8_t>(idx / 3u), 2u)) + ((idx >= 9u) ? 0.052f : 0.0f),
              kClosetZ};
    case ItemLocation::WornOnBody: return {3.80f, 1.05f, 2.40f};
    case ItemLocation::OnBed: return {1.05f + 0.22f * std::fmod(fi, 4.0f), 0.58f, 5.65f + 0.22f * std::floor(std::fmod(fi, 8.0f) / 4.0f)};
    case ItemLocation::OnFloor: return {2.55f + 0.24f * std::fmod(fi, 5.0f), 0.025f, 5.45f + 0.22f * std::floor(std::fmod(fi, 10.0f) / 5.0f)};
    case ItemLocation::InLaundryHamper: return {kHamperX, 0.28f + 0.025f * std::fmod(fi, 4.0f), kHamperZ};
    case ItemLocation::HeldInHand: return {3.98f, 0.92f, 2.45f};
  }
  return {3.5f, 1.0f, 6.8f};
}
bool WardrobeSystem::items_conflict(WardrobeItemId incoming, WardrobeItemId existing) const noexcept {
  if (incoming == existing) return false;
  const auto &a = wardrobe_item_spec(incoming), &b = wardrobe_item_spec(existing);
  if (a.slot == b.slot) return true;
  auto core = [](GarmentSlot s) { return s == GarmentSlot::FullBody || s == GarmentSlot::Top || s == GarmentSlot::Bottom || s == GarmentSlot::Outerwear; };
  if (a.slot == GarmentSlot::TowelWrap) return core(b.slot);
  if (b.slot == GarmentSlot::TowelWrap) return core(a.slot);
  if (a.slot == GarmentSlot::FullBody) return (b.slot == GarmentSlot::Top) || (b.slot == GarmentSlot::Bottom && !(a.is_gym_leotard && b.layers_under_leotard));
  if (b.slot == GarmentSlot::FullBody) return (a.slot == GarmentSlot::Top) || (a.slot == GarmentSlot::Bottom && !(b.is_gym_leotard && a.layers_under_leotard));
  return false;
}
WardrobeActionReport WardrobeSystem::equip_item(WardrobeItemId id, ItemLocation displaced_target) {
  WardrobeActionReport rep{};
  const size_t idx = static_cast<size_t>(id);
  if (idx >= kWardrobeItemCount) return rep;
  const ItemLocation dst = (displaced_target == ItemLocation::WornOnBody) ? ItemLocation::InCloset : displaced_target;
  for (size_t i = 0; i < kWardrobeItemCount; ++i) {
    if (i != idx && items_[i].location == ItemLocation::WornOnBody && items_conflict(id, items_[i].id)) {
      items_[i].location = dst; items_[i].world_pos = default_location_pos(items_[i].id, dst); rep.displaced_items.push_back(items_[i].id);
    }
  }
  items_[idx].location = ItemLocation::WornOnBody; items_[idx].world_pos = default_location_pos(id, ItemLocation::WornOnBody);
  rep.equipped_items.push_back(id); rep.success = true;
  return rep;
}
bool WardrobeSystem::remove_item(WardrobeItemId id, ItemLocation destination, std::optional<std::array<float, 3>> custom_world_pos) {
  const size_t idx = static_cast<size_t>(id);
  if (idx >= kWardrobeItemCount || destination == ItemLocation::WornOnBody || items_[idx].location != ItemLocation::WornOnBody) return false;
  return move_item(id, destination, custom_world_pos);
}
bool WardrobeSystem::move_item(WardrobeItemId id, ItemLocation destination, std::optional<std::array<float, 3>> custom_world_pos) {
  const size_t idx = static_cast<size_t>(id);
  if (idx >= kWardrobeItemCount) return false;
  if (destination == ItemLocation::WornOnBody) return equip_item(id, ItemLocation::InCloset).success;
  items_[idx].location = destination;
  if (custom_world_pos.has_value() && std::isfinite((*custom_world_pos)[0]) && std::isfinite((*custom_world_pos)[1]) && std::isfinite((*custom_world_pos)[2])) {
    items_[idx].world_pos = *custom_world_pos;
  } else items_[idx].world_pos = default_location_pos(id, destination);
  return true;
}
WardrobeActionReport WardrobeSystem::equip_outfit(WardrobeOutfitId outfit, ItemLocation displaced_target) {
  WardrobeActionReport rep{};
  if (static_cast<size_t>(outfit) >= kWardrobeOutfitCount) return rep;
  const auto& sp = wardrobe_outfit_spec(outfit);
  const ItemLocation dst = (displaced_target == ItemLocation::WornOnBody) ? ItemLocation::InCloset : displaced_target;
  for (auto& st : items_) {
    bool keep = false;
    for (uint8_t k = 0; k < sp.item_count; ++k) keep = keep || (sp.items[k] == st.id);
    if (st.location == ItemLocation::WornOnBody && !keep) { st.location = dst; st.world_pos = default_location_pos(st.id, dst); rep.displaced_items.push_back(st.id); }
  }
  for (uint8_t k = 0; k < sp.item_count; ++k) if (equip_item(sp.items[k], dst).success) rep.equipped_items.push_back(sp.items[k]);
  rep.success = !rep.equipped_items.empty();
  return rep;
}
void WardrobeSystem::apply_exercise_sweat(float duration_s, float sweat_rate_multiplier) noexcept {
  if (duration_s <= 0.0f || !std::isfinite(duration_s)) return;
  const float mult = clampf(std::isfinite(sweat_rate_multiplier) ? sweat_rate_multiplier : 1.0f, 0.5f, 10.0f);
  for (auto& st : items_) {
    const auto& sp = wardrobe_item_spec(st.id);
    if (st.location == ItemLocation::WornOnBody) {
      const float slot_scale = (sp.slot == GarmentSlot::Footwear) ? 0.18f : 1.0f;
      st.wetness_01 = clamp01(st.wetness_01 + (0.00055f * slot_scale * mult * duration_s) / std::max(0.20f, sp.fabric.holding_capacity_l_m2));
      st.cleanliness_01 = clamp01(st.cleanliness_01 - 0.00038f * slot_scale * mult * duration_s);
    } else if (st.wetness_01 > 0.0f) {
      // Unworn damp garments air-dry smoothly on bed/floor/closet; hampered damp clothes dry slowly and lose freshness.
      const float dry_tau_s = ((st.location == ItemLocation::InLaundryHamper) ? 7200.0f : 1800.0f) *
                              std::max(0.30f, sp.fabric.holding_capacity_l_m2);
      st.wetness_01 = clamp01(st.wetness_01 * std::exp(-duration_s / dry_tau_s));
      if (st.location == ItemLocation::InLaundryHamper && st.wetness_01 > 0.15f) {
        st.cleanliness_01 = clamp01(st.cleanliness_01 - 0.00004f * st.wetness_01 * duration_s);
      }
    }
  }
}
void WardrobeSystem::set_item_condition(WardrobeItemId id, float cleanliness_01, float wetness_01) noexcept {
  const size_t i = static_cast<size_t>(id);
  if (i < kWardrobeItemCount) { items_[i].cleanliness_01 = clamp01(cleanliness_01); items_[i].wetness_01 = clamp01(wetness_01); }
}
size_t WardrobeSystem::wash_laundry_hamper() noexcept {
  size_t washed = 0u;
  for (auto& st : items_) if (st.location == ItemLocation::InLaundryHamper) {
    st.cleanliness_01 = 1.0f; st.wetness_01 = 0.0f; st.location = ItemLocation::InCloset; assign_closet_position(st); ++washed;
  }
  return washed;
}
void WardrobeSystem::reset_all_to_closet() noexcept { for (auto& st : items_) { st.cleanliness_01 = 1.0f; st.wetness_01 = 0.0f; st.location = ItemLocation::InCloset; assign_closet_position(st); } }
const WardrobeItemState& WardrobeSystem::item_state(WardrobeItemId id) const noexcept { return items_[(static_cast<size_t>(id) < kWardrobeItemCount) ? static_cast<size_t>(id) : 0u]; }
bool WardrobeSystem::is_worn(WardrobeItemId id) const noexcept { return item_state(id).location == ItemLocation::WornOnBody; }
std::vector<WardrobeItemId> WardrobeSystem::worn_items() const { return items_at(ItemLocation::WornOnBody); }
std::vector<WardrobeItemId> WardrobeSystem::items_at(ItemLocation loc) const { std::vector<WardrobeItemId> r; for (const auto& st : items_) if (st.location == loc) r.push_back(st.id); return r; }

std::vector<ProceduralBoneMesh> build_wardrobe_closet_meshes(const WardrobeSystem& wardrobe, bool include_world_placed_items) {
  std::vector<ProceduralBoneMesh> meshes;
  meshes.reserve(kWardrobeItemCount + 2u);

  // Scandinavian light-oak open wardrobe frame, chamfered uprights, toe-kick plinth & knitwear shelves (252)
  auto cab = make_mesh("SCENE:WARDROBE_CABINET", "Wardrobe_ClosetCabinet", BoneMaterialKind::GearLeather);
  const float mx = 0.5f * (kClosetMinX + kClosetMaxX), hw = 0.5f * (kClosetMaxX - kClosetMinX);
  append_chamfered_box_aa(cab, {kClosetMinX, 1.15f, kClosetZ}, {0.018f, 1.15f, 0.29f}, 0.005f, gym_mat::kBeechOakWood, 0.60f, 224u);
  append_chamfered_box_aa(cab, {kClosetMaxX, 1.15f, kClosetZ}, {0.018f, 1.15f, 0.29f}, 0.005f, gym_mat::kBeechOakWood, 0.60f, 224u);
  append_box(cab, {mx, 1.15f, kClosetZ + 0.285f}, {hw, 1.14f, 0.014f}, gym_mat::kBeechOakWood, 0.56f, 198u);
  append_chamfered_box_aa(cab, {mx, 2.295f, kClosetZ - 0.005f}, {hw + 0.018f, 0.020f, 0.30f}, 0.006f, gym_mat::kBeechOakWood, 0.64f, 236u);
  append_chamfered_box_aa(cab, {mx, 0.038f, kClosetZ + 0.012f}, {hw, 0.038f, 0.275f}, 0.004f, gym_mat::kBeechOakWood, 0.55f, 204u);
  append_chamfered_box_aa(cab, {kClosetDivX, 1.15f, kClosetZ}, {0.016f, 1.12f, 0.275f}, 0.004f, gym_mat::kBeechOakWood, 0.60f, 212u);
  for (float sy : {0.54f, 1.04f, 1.54f}) {
    append_chamfered_box_aa(cab, {0.5f * (kClosetDivX + kClosetMaxX), sy, kClosetZ},
                            {0.5f * (kClosetMaxX - kClosetDivX) - 0.018f, 0.014f, 0.265f}, 0.004f, gym_mat::kBeechOakWood, 0.62f, 220u);
    for (float bx : {kClosetDivX + 0.022f, kClosetMaxX - 0.022f}) {
      append_capped_cylinder(cab, {bx, sy - 0.019f, kClosetZ - 0.16f}, {bx, sy - 0.014f, kClosetZ - 0.16f}, 0.005f, 0.005f, 8, gym_mat::kBrushedMetal, 0.78f, 1, 234u);
    }
  }
  append_chamfered_box_aa(cab, {0.5f * (kClosetMinX + kClosetDivX), 0.10f, kClosetZ},
                          {0.5f * (kClosetDivX - kClosetMinX) - 0.018f, 0.014f, 0.260f}, 0.004f, gym_mat::kBeechOakWood, 0.60f, 214u);
  meshes.push_back(std::move(cab));

  // Satin brass wardrobe hanging rod + end flanges (249) + woven coiled rope/jute laundry basket (247) & linen rim cuff (246)
  auto hw_m = make_mesh("SCENE:WARDROBE_RAIL", "Wardrobe_HangingRail", BoneMaterialKind::GearMetalHardware);
  append_capped_cylinder(hw_m, {kClosetMinX + 0.018f, kClosetRailY, kClosetZ}, {kClosetDivX - 0.018f, kClosetRailY, kClosetZ},
                         0.015f, 0.015f, 16, gym_mat::kBrushedMetal, 0.78f, 1, 238u);
  for (float fx : {kClosetMinX + 0.022f, kClosetDivX - 0.022f}) {
    append_capped_cylinder(hw_m, {fx - 0.006f, kClosetRailY, kClosetZ}, {fx + 0.006f, kClosetRailY, kClosetZ}, 0.032f, 0.032f, 14, gym_mat::kBrushedMetal, 0.78f, 1, 234u);
  }
  std::vector<std::array<float, 3>> bprof{{0.000f, 0.0f, 0.0f}, {0.000f, 0.152f, 0.152f}};
  for (int k = 0; k < 12; ++k) {
    const float t0 = static_cast<float>(k) / 12.0f, t1 = (static_cast<float>(k) + 0.55f) / 12.0f;
    const float r0 = lerpf(0.154f, 0.192f, t0), r1 = lerpf(0.154f, 0.192f, t1);
    bprof.push_back({0.018f + 0.485f * t0, r0 - 0.0032f, r0 - 0.0032f});
    bprof.push_back({0.018f + 0.485f * t1, r1 + 0.0046f, r1 + 0.0046f});
  }
  bprof.insert(bprof.end(), {{0.520f, 0.195f, 0.195f}, {0.534f, 0.186f, 0.186f}, {0.524f, 0.174f, 0.174f},
                             {0.280f, 0.158f, 0.158f}, {0.032f, 0.138f, 0.138f}, {0.032f, 0.0f, 0.0f}});
  append_lathe_closed(hw_m, {kHamperX, 0.0f, kHamperZ}, bprof, 24, gym_mat::kFoldedKnitJute, 0.45f, 224u);
  append_torus(hw_m, {kHamperX, 0.526f, kHamperZ}, {1, 0, 0}, {0, 0, 1}, 0.186f, 0.014f, 0.013f, 24, 10, gym_mat::kWovenGarment, 0.90f, 238u);
  for (float sgn : {-1.0f, 1.0f}) {
    append_tube_path(hw_m, {{kHamperX - 0.055f, 0.485f, kHamperZ + sgn * 0.192f}, {kHamperX - 0.032f, 0.548f, kHamperZ + sgn * 0.204f},
                            {kHamperX, 0.562f, kHamperZ + sgn * 0.206f}, {kHamperX + 0.032f, 0.548f, kHamperZ + sgn * 0.204f},
                            {kHamperX + 0.055f, 0.485f, kHamperZ + sgn * 0.192f}}, 0.009f, 8, gym_mat::kFoldedKnitJute, 0.48f, 232u);
  }
  meshes.push_back(std::move(hw_m));

  for (size_t i = 0; i < kWardrobeItemCount; ++i) {
    const auto id = static_cast<WardrobeItemId>(i);
    const auto& sp = wardrobe_item_spec(id);
    const auto& st = wardrobe.item_state(id);
    if (st.location == ItemLocation::WornOnBody || st.location == ItemLocation::HeldInHand) continue;
    if (st.location != ItemLocation::InCloset && !include_world_placed_items) continue;
    auto gm = make_mesh("SCENE:WARDROBE_ITEM", sp.display_name, sp.mesh_material);
    const V3 p = from_arr(st.world_pos);
    const float u_tag = garment_uv_tag(sp);
    if (st.location == ItemLocation::InCloset) {
      if (sp.slot == GarmentSlot::Footwear) {
        append_footwear_pair(gm, p, (id == WardrobeItemId::BalletPointeShoes), u_tag);
      } else if (sp.hangs_on_hanger) {
        const float ty = kClosetRailY - 0.055f;
        append_tube_path(gm, {{p.x, kClosetRailY + 0.005f, p.z - 0.018f}, {p.x, kClosetRailY + 0.025f, p.z - 0.006f},
                              {p.x, kClosetRailY + 0.022f, p.z + 0.016f}, {p.x, kClosetRailY - 0.010f, p.z + 0.010f}, {p.x, ty, p.z}},
                         0.0042f, 8, gym_mat::kBrushedMetal, 0.78f, 238u);
        append_tube_path(gm, {{p.x, ty - 0.072f, p.z - 0.195f}, {p.x, ty - 0.036f, p.z - 0.115f}, {p.x, ty - 0.004f, p.z},
                              {p.x, ty - 0.036f, p.z + 0.115f}, {p.x, ty - 0.072f, p.z + 0.195f}}, 0.0085f, 10, gym_mat::kBeechOakWood, 0.56f, 230u);
        append_capped_cylinder(gm, {p.x, ty - 0.074f, p.z - 0.175f}, {p.x, ty - 0.074f, p.z + 0.175f}, 0.0058f, 0.0058f, 8, gym_mat::kBeechOakWood, 0.56f, 1, 224u);
        const bool is_out = (sp.slot == GarmentSlot::Outerwear), is_bar = (sp.slot == GarmentSlot::Bottom);
        const bool is_dress = (id == WardrobeItemId::FlowingLinenSundress);
        const float gh = is_dress ? 0.90f : (sp.slot == GarmentSlot::FullBody ? 0.74f : (is_out ? 0.70f : (id == WardrobeItemId::TailoredDenimJeans ? 0.64f : 0.46f)));
        const float gw = is_out ? 0.190f : (is_bar ? 0.155f : 0.176f), gt = is_out ? 0.025f : 0.015f;
        const float flare = is_dress ? 0.24f : (id == WardrobeItemId::DarkDenimMiniSkirt ? 0.18f : (is_out ? 0.05f : 0.02f));
        append_draped_garment(gm, {p.x, is_bar ? (ty - 0.068f) : (ty - 0.016f), p.z}, gh, gw, gt, flare, static_cast<float>(i) * 1.13f, u_tag, is_out, is_bar);
      } else {
        const bool is_towel = (sp.slot == GarmentSlot::TowelWrap);
        append_folded_knit_stack(gm, p, 0.150f, is_towel ? 0.092f : 0.048f, 0.235f, is_towel ? 3 : 2, u_tag);
      }
    } else {
      const float by = std::max(0.022f, p.y);
      const uint8_t vm = (sp.slot == GarmentSlot::TowelWrap || !sp.hangs_on_hanger) ? gym_mat::kFoldedKnitJute : gym_mat::kWovenGarment;
      const int damp_ao_drop = static_cast<int>(26.0f * st.wetness_01 + 14.0f * (1.0f - st.cleanliness_01));
      const uint8_t base_ao = static_cast<uint8_t>(std::clamp(224 - damp_ao_drop, 175, 232));
      const uint8_t top_ao = static_cast<uint8_t>(std::clamp(232 - damp_ao_drop, 182, 238));
      append_chamfered_box_aa(gm, {p.x, by, p.z}, {0.135f, 0.020f, 0.105f}, 0.008f, vm, u_tag, base_ao);
      append_chamfered_box(gm, {p.x + 0.018f, by + 0.024f, p.z - 0.008f}, {0.94f, 0, 0.34f}, {0, 1, 0}, {-0.34f, 0, 0.94f},
                           {0.098f, 0.015f, 0.082f}, 0.006f, vm, u_tag, top_ao);
    }
    meshes.push_back(std::move(gm));
  }
  return meshes;
}

// ============================================================================
// Unified GymnasticsAndWardrobeSystem Orchestrator
// ============================================================================

GymnasticsAndWardrobeSystem::GymnasticsAndWardrobeSystem() noexcept {
  wardrobe_.equip_outfit(WardrobeOutfitId::StudioYogaFlow, ItemLocation::InCloset);
}
void GymnasticsAndWardrobeSystem::set_active_move(GymnasticMoveId move) noexcept { active_move_ = move; move_time_s_ = 0.0f; }

GymnasticPoseSample GymnasticsAndWardrobeSystem::step(float dt_s, float body_mass_kg, float stature_m) noexcept {
  if (dt_s > 0.0f && std::isfinite(dt_s)) move_time_s_ += dt_s;
  const auto pose = evaluate_gymnastic_move_pose(active_move_, move_time_s_, body_mass_kg, stature_m, &apparatus_);
  const auto& meta = gymnastic_move_metadata(active_move_);
  if (dt_s > 0.0f && std::isfinite(dt_s)) {
    step_pull_up_bar_physics(apparatus_.pull_up_bar, (meta.apparatus == GymApparatusKind::PullUpBar) ? pose.effort.apparatus_load_n : 0.0f, dt_s);
    const std::array<float, 3> hand_mid{
        0.5f * (pose.left_hand_world[0] + pose.right_hand_world[0]),
        0.5f * (pose.left_hand_world[1] + pose.right_hand_world[1]),
        0.5f * (pose.left_hand_world[2] + pose.right_hand_world[2])};
    const std::array<float, 3>& ball_contact =
        (active_move_ == GymnasticMoveId::BallPronePlankRollout) ? hand_mid : pose.world_pelvis_pos;
    step_gym_ball_physics(apparatus_.gym_ball, dt_s, ball_contact, (meta.apparatus == GymApparatusKind::GymBall) ? pose.effort.apparatus_load_n : 0.0f);
    const bool on_rings = (meta.apparatus == GymApparatusKind::GymRings);
    const std::array<float, 3> rf = on_rings ? std::array<float, 3>{0.0f, -0.5f * pose.effort.apparatus_load_n, 0.0f} : std::array<float, 3>{0.0f, 0.0f, 0.0f};
    step_gym_rings_physics(apparatus_.gym_rings, dt_s, rf, rf, on_rings);
    const std::array<float, 3>& mat_contact =
        (pose.left_hand_locked && pose.right_hand_locked && meta.apparatus == GymApparatusKind::GymCrashMat)
            ? hand_mid : pose.world_pelvis_pos;
    step_crash_mat_physics(apparatus_.crash_mat, dt_s, mat_contact, (meta.apparatus == GymApparatusKind::GymCrashMat) ? pose.effort.apparatus_load_n : 0.0f);
    const bool band_stretch = (active_move_ == GymnasticMoveId::BarreHighLegStretch || active_move_ == GymnasticMoveId::SwedishWallBackbend);
    const float tgt_stretch = band_stretch ? (1.25f + 0.55f * (0.5f - 0.5f * std::cos(kTwoPi * pose.normalized_phase_01))) : 1.0f;
    apparatus_.resistance_band.stretch_ratio = lerpf(apparatus_.resistance_band.stretch_ratio, tgt_stretch, 1.0f - std::exp(-dt_s / 0.12f));
    apparatus_.resistance_band.tension_n = evaluate_resistance_band_tension_n(apparatus_.resistance_band.stretch_ratio);
    wardrobe_.apply_exercise_sweat(dt_s, pose.effort.sweat_rate_multiplier);
  }
  return pose;
}

std::vector<ProceduralBoneMesh> GymnasticsAndWardrobeSystem::build_all_scene_meshes(bool include_world_placed_garments) const {
  auto out = build_gymnastics_apparatus_meshes(apparatus_);
  auto closet = build_wardrobe_closet_meshes(wardrobe_, include_world_placed_garments);
  out.reserve(out.size() + closet.size());
  for (auto& m : closet) out.push_back(std::move(m));
  return out;
}

}  // namespace bs::scene
