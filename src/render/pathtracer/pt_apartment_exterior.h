// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Exterior Balcony, Sunlit European Trees & Courtyard Neighborhood Backdrop
 * for Hannah's 1:1 Metric Modern Scandinavian Apartment (`10.0 x 7.5 x 2.80 m`).
 *
 * All geometry sits strictly OUTSIDE the canonical apartment envelope
 * `[0.0..10.0] x [0.0..2.80] x [0.0..7.5]` (translated by `origin_x, floor_y, origin_z`),
 * preserving open direct morning sunlight corridors through West, North, and East windows:
 *   1. West private Scandinavian slatted-oak balcony (`x in [-1.55, -0.05]`, `z in [0.60, 6.90]`)
 *      with matte-charcoal steel guardrail, pickets, wooden bench, bistro table, and herb planters.
 *   2. Six multi-branching sunlit European silver-birch & linden trees (`x < -2.8`, `z < -2.8`,
 *      `x > 12.2`) rising from courtyard ground (`y = floor_y - 3.20 m`) into window-level canopies.
 *   3. Sunlit German/Scandinavian courtyard paving, garden lawns, ground-floor building skirt,
 *      and 10 distant 2-story stucco townhouses with pitched terracotta clay roofs.
 *
 * Strictly English ASCII only; no unary vector negation.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "render/pathtracer/pt_apartment_materials.h"
#include "render/pathtracer/pt_environments.h"
#include "render/pathtracer/pt_scene.h"

namespace bs::render {

namespace pt_apt_ext_detail {

using F3 = std::array<float, 3>;

inline uint32_t ext_hash(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

inline float ext_rand(uint32_t& s) noexcept {
  s = ext_hash(s + 0x9e3779b9u);
  return static_cast<float>(s & 0x00ffffffu) * (1.0f / 16777216.0f);
}

inline F3 ext_unit_normal(F3 a, F3 b, F3 c) noexcept {
  const float e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
  const float e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
  const float nx = e1y * e2z - e1z * e2y;
  const float ny = e1z * e2x - e1x * e2z;
  const float nz = e1x * e2y - e1y * e2x;
  const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
  if (len < 1e-8f) return {0.0f, 1.0f, 0.0f};
  const float inv = 1.0f / len;
  return {nx * inv, ny * inv, nz * inv};
}

struct ExtBuilder {
  std::vector<PtTriangle>& out;
  float ox = 0.0f;
  float oy = 0.0f;
  float oz = 0.0f;

  F3 to_world(F3 p) const noexcept { return {p[0] + ox, p[1] + oy, p[2] + oz}; }

  void add_tri(F3 p0, F3 p1, F3 p2, uint8_t mat,
               std::array<float, 2> uv0, std::array<float, 2> uv1, std::array<float, 2> uv2,
               float ao = 0.92f, F3 fiber = {0.0f, 1.0f, 0.0f}) const {
    const F3 w0 = to_world(p0), w1 = to_world(p1), w2 = to_world(p2);
    const F3 n = ext_unit_normal(w0, w1, w2);
    PtTriangle tr{};
    tr.p0 = w0; tr.p1 = w1; tr.p2 = w2;
    tr.n0 = n; tr.n1 = n; tr.n2 = n; tr.fn = n;
    tr.f0 = fiber; tr.f1 = fiber; tr.f2 = fiber;
    tr.uv0 = uv0; tr.uv1 = uv1; tr.uv2 = uv2;
    tr.ao0 = ao; tr.ao1 = ao; tr.ao2 = ao;
    tr.mat_id = mat;
    out.push_back(tr);
  }

  void add_quad(F3 a, F3 b, F3 c, F3 d, uint8_t mat,
                float u_tag = 0.5f, float v_tag = 1.0f, float ao = 0.92f,
                F3 fiber = {0.0f, 1.0f, 0.0f}) const {
    add_tri(a, b, c, mat, {u_tag, 0.0f}, {u_tag, 0.0f}, {u_tag, v_tag}, ao, fiber);
    add_tri(a, c, d, mat, {u_tag, 0.0f}, {u_tag, v_tag}, {u_tag, v_tag}, ao, fiber);
  }

  void add_box(float x0, float y0, float z0, float x1, float y1, float z1,
               uint8_t mat, float u_tag = 0.5f, float ao = 0.92f,
               F3 fiber = {0.0f, 1.0f, 0.0f}) const {
    add_quad({x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, mat, u_tag, 1.0f, ao, fiber);
    add_quad({x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, mat, u_tag, 1.0f, ao, fiber);
    add_quad({x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, mat, u_tag, 1.0f, ao, fiber);
    add_quad({x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, mat, u_tag, 1.0f, ao, fiber);
    add_quad({x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, mat, u_tag, 1.0f, ao, fiber);
    add_quad({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, mat, u_tag, 1.0f, ao, fiber);
  }

  void add_cylinder(F3 p0, F3 p1, float r0, float r1, int segs,
                    uint8_t mat, float u_tag = 0.5f, float ao = 0.90f,
                    bool cap_top = false) const {
    const float ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
    const float len = std::sqrt(ax * ax + ay * ay + az * az);
    if (len < 1e-4f || segs < 3) return;
    const float inv = 1.0f / len;
    const F3 w{ax * inv, ay * inv, az * inv};
    const F3 ref = (std::fabs(w[1]) < 0.9f) ? F3{0.0f, 1.0f, 0.0f} : F3{1.0f, 0.0f, 0.0f};
    F3 u{ref[1] * w[2] - ref[2] * w[1], ref[2] * w[0] - ref[0] * w[2], ref[0] * w[1] - ref[1] * w[0]};
    const float ul = std::max(1e-6f, std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]));
    u = {u[0] / ul, u[1] / ul, u[2] / ul};
    const F3 v{w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]};
    constexpr float kTwoPi = 6.283185307179586f;
    for (int i = 0; i < segs; ++i) {
      const float a0 = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      const float a1 = kTwoPi * static_cast<float>(i + 1) / static_cast<float>(segs);
      const float c0 = std::cos(a0), s0 = std::sin(a0), c1 = std::cos(a1), s1 = std::sin(a1);
      const F3 d0{u[0] * c0 + v[0] * s0, u[1] * c0 + v[1] * s0, u[2] * c0 + v[2] * s0};
      const F3 d1{u[0] * c1 + v[0] * s1, u[1] * c1 + v[1] * s1, u[2] * c1 + v[2] * s1};
      const F3 q0{p0[0] + d0[0] * r0, p0[1] + d0[1] * r0, p0[2] + d0[2] * r0};
      const F3 q1{p0[0] + d1[0] * r0, p0[1] + d1[1] * r0, p0[2] + d1[2] * r0};
      const F3 q2{p1[0] + d1[0] * r1, p1[1] + d1[1] * r1, p1[2] + d1[2] * r1};
      const F3 q3{p1[0] + d0[0] * r1, p1[1] + d0[1] * r1, p1[2] + d0[2] * r1};
      add_quad(q0, q1, q2, q3, mat, u_tag, 1.0f, ao, w);
      if (cap_top && r1 > 1e-4f) {
        add_tri(p1, q3, q2, mat, {u_tag, 0.5f}, {u_tag, 0.5f}, {u_tag, 0.5f}, ao, w);
      }
    }
  }
};

// 1. West Private Scandinavian Balcony (`x in [-1.55, -0.05]`, `z in [0.60, 6.90]`)
inline void add_herb_planter(
    const ExtBuilder& b, float cx, float y_base, float cz,
    float r_bot, float r_top, float pot_h, float shrub_h, int leaf_count, uint32_t seed) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  uint32_t s = seed;
  // Tapered terracotta pot, raised rim collar, and dark potting soil disc
  b.add_cylinder({cx, y_base, cz}, {cx, y_base + pot_h - 0.032f, cz}, r_bot, r_top, 10, kTerracottaRoof, 0.50f, 0.92f);
  b.add_cylinder({cx, y_base + pot_h - 0.038f, cz}, {cx, y_base + pot_h, cz},
                 r_top + 0.012f, r_top + 0.014f, 10, kTerracottaRoof, 0.55f, 0.94f, true);
  b.add_cylinder({cx, y_base + pot_h - 0.030f, cz}, {cx, y_base + pot_h - 0.018f, cz},
                 r_top * 0.88f, r_top * 0.88f, 8, kTurnedOakWood, 0.14f, 0.52f, true);
  std::array<F3, 5> stem_base{}, stem_tip{};
  for (int st = 0; st < 5; ++st) {
    const float ang = static_cast<float>(st) * 1.256637f + ext_rand(s) * 0.45f;
    const float sp = r_top * (0.45f + 0.50f * ext_rand(s));
    const float sh = shrub_h * (0.64f + 0.36f * ext_rand(s));
    stem_base[static_cast<size_t>(st)] = {cx + std::cos(ang) * r_top * 0.18f, y_base + pot_h - 0.02f, cz + std::sin(ang) * r_top * 0.18f};
    stem_tip[static_cast<size_t>(st)]  = {cx + std::cos(ang) * sp, y_base + pot_h + sh, cz + std::sin(ang) * sp};
    b.add_cylinder(stem_base[static_cast<size_t>(st)], stem_tip[static_cast<size_t>(st)], 0.008f, 0.004f, 4, kClinicWoodTrim, 0.35f, 0.78f);
  }
  for (int k = 0; k < leaf_count; ++k) {
    const size_t si = static_cast<size_t>(k % 5);
    const float t = 0.32f + 0.68f * ext_rand(s);
    const F3 anchor{stem_base[si][0] + (stem_tip[si][0] - stem_base[si][0]) * t,
                    stem_base[si][1] + (stem_tip[si][1] - stem_base[si][1]) * t,
                    stem_base[si][2] + (stem_tip[si][2] - stem_base[si][2]) * t};
    const float th = ext_rand(s) * 6.2831853f;
    const float off = 0.014f + 0.045f * ext_rand(s);
    const float lx = anchor[0] + std::cos(th) * off;
    const float ly = anchor[1] + (ext_rand(s) - 0.35f) * 0.045f;
    const float lz = anchor[2] + std::sin(th) * off;
    const float sz = 0.018f + 0.015f * ext_rand(s);
    const float yaw = th + (ext_rand(s) - 0.5f) * 0.8f, pit = (ext_rand(s) - 0.25f) * 1.10f;
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pit), sp = std::sin(pit);
    const F3 rt{cy * sz * 0.56f, sp * sz * 0.26f, sy * sz * 0.56f};
    const F3 up{(0.0f - sy) * sp * sz * 1.25f, cp * sz * 1.25f, cy * sp * sz * 1.25f};
    const bool tip = (t > 0.72f && (k % 3 == 0));
    b.add_quad({lx - rt[0], ly - rt[1], lz - rt[2]}, {lx + up[0], ly + up[1], lz + up[2]},
               {lx + rt[0], ly + rt[1], lz + rt[2]}, {lx - up[0], ly - up[1], lz - up[2]},
               tip ? kBirchFoliage : kBotanicalLeaf,
               tip ? (0.42f + 0.38f * ext_rand(s)) : (0.30f + 0.45f * ext_rand(s)), 1.0f, 0.90f);
  }
}

inline void build_west_balcony(const ExtBuilder& b) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  const F3 zg{0.0f, 0.0f, 1.0f}, xg{1.0f, 0.0f, 0.0f};

  // Structural balcony slab, perimeter matte-charcoal steel fascia, joists & 11 oak deck slats
  b.add_box(-1.55f, -0.22f, 0.60f, -0.05f, -0.068f, 6.90f, kConcreteFacade, 0.72f, 0.88f);
  b.add_box(-1.56f, -0.23f, 0.59f, -1.52f, -0.014f, 6.91f, kDarkAnodizedMetal, 0.28f, 0.90f);
  b.add_box(-1.56f, -0.23f, 0.59f, -0.05f, -0.014f, 0.63f, kDarkAnodizedMetal, 0.28f, 0.90f);
  b.add_box(-1.56f, -0.23f, 6.87f, -0.05f, -0.014f, 6.91f, kDarkAnodizedMetal, 0.28f, 0.90f);
  for (float jz : {0.95f, 2.35f, 3.75f, 5.15f, 6.55f}) {
    b.add_box(-1.51f, -0.068f, jz - 0.025f, -0.06f, -0.042f, jz + 0.025f, kDarkAnodizedMetal, 0.28f, 0.82f);
  }
  for (int i = 0; i < 11; ++i) {
    const float px0 = -1.50f + static_cast<float>(i) * 0.131f;
    b.add_box(px0, -0.042f, 0.635f, std::min(-0.06f, px0 + 0.117f), -0.016f, 6.865f,
              kTurnedOakWood, 0.20f + 0.07f * static_cast<float>(i % 3), 0.92f, zg);
  }

  // Matte-charcoal steel guardrail + warm oiled-oak top handrail cap (`y = 1.05 m`) + bottom shoe rail
  b.add_box(-1.535f, 0.990f, 0.61f, -1.490f, 1.028f, 6.89f, kDarkAnodizedMetal, 0.28f, 0.92f);
  b.add_box(-1.545f, 1.028f, 0.60f, -1.480f, 1.052f, 6.90f, kTurnedOakWood, 0.36f, 0.94f, zg);
  b.add_box(-1.535f, 0.990f, 0.61f, -0.06f,  1.028f, 0.655f, kDarkAnodizedMetal, 0.28f, 0.92f);
  b.add_box(-1.545f, 1.028f, 0.60f, -0.06f,  1.052f, 0.665f, kTurnedOakWood, 0.36f, 0.94f, xg);
  b.add_box(-1.535f, 0.990f, 6.845f, -0.06f, 1.028f, 6.89f, kDarkAnodizedMetal, 0.28f, 0.92f);
  b.add_box(-1.545f, 1.028f, 6.835f, -0.06f, 1.052f, 6.90f, kTurnedOakWood, 0.36f, 0.94f, xg);
  b.add_box(-1.530f, 0.060f, 0.62f, -1.495f, 0.092f, 6.88f, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_box(-1.530f, 0.060f, 0.62f, -0.06f,  0.092f, 0.650f, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_box(-1.530f, 0.060f, 6.850f, -0.06f, 0.092f, 6.88f, kDarkAnodizedMetal, 0.28f, 0.88f);

  // Stanchion posts & slim 14 mm vertical architectural steel pickets
  for (float pz : {0.635f, 2.19f, 3.75f, 5.31f, 6.865f}) {
    b.add_box(-1.532f, -0.018f, pz - 0.018f, -1.492f, 0.990f, pz + 0.018f, kDarkAnodizedMetal, 0.28f, 0.90f);
  }
  for (float pz : {0.635f, 6.865f}) {
    b.add_box(-0.105f, -0.018f, pz - 0.018f, -0.065f, 0.990f, pz + 0.018f, kDarkAnodizedMetal, 0.28f, 0.90f);
  }
  for (float pz = 0.78f; pz <= 6.74f; pz += 0.155f) {
    if (std::fabs(pz - 2.19f) < 0.05f || std::fabs(pz - 3.75f) < 0.05f || std::fabs(pz - 5.31f) < 0.05f) continue;
    b.add_box(-1.520f, 0.092f, pz - 0.007f, -1.505f, 0.990f, pz + 0.007f, kDarkAnodizedMetal, 0.28f, 0.90f);
  }
  for (float px = -1.36f; px <= -0.22f; px += 0.16f) {
    b.add_box(px - 0.007f, 0.092f, 0.628f, px + 0.007f, 0.990f, 0.642f, kDarkAnodizedMetal, 0.28f, 0.90f);
    b.add_box(px - 0.007f, 0.092f, 6.858f, px + 0.007f, 0.990f, 6.872f, kDarkAnodizedMetal, 0.28f, 0.90f);
  }

  // Scandinavian slatted oak & charcoal balcony bench (visible through LivingStudio W1 `z = 1.0..3.2`)
  for (float lz : {1.44f, 2.56f}) {
    b.add_box(-1.34f, -0.016f, lz - 0.016f, -1.30f, 0.80f, lz + 0.016f, kDarkAnodizedMetal, 0.28f, 0.90f);
    b.add_box(-0.90f, -0.016f, lz - 0.016f, -0.86f, 0.43f, lz + 0.016f, kDarkAnodizedMetal, 0.28f, 0.90f);
    b.add_box(-1.34f, 0.40f, lz - 0.014f, -0.86f, 0.43f, lz + 0.014f, kDarkAnodizedMetal, 0.28f, 0.88f);
    b.add_box(-1.34f, 0.12f, lz - 0.012f, -0.86f, 0.145f, lz + 0.012f, kDarkAnodizedMetal, 0.28f, 0.86f);
  }
  for (int sl = 0; sl < 4; ++sl) {
    const float sx0 = -1.32f + static_cast<float>(sl) * 0.118f;
    b.add_box(sx0, 0.432f, 1.36f, sx0 + 0.096f, 0.460f, 2.64f, kTurnedOakWood, 0.44f, 0.94f, zg);
  }
  for (float by : {0.58f, 0.71f}) {
    b.add_box(-1.355f, by, 1.36f, -1.328f, by + 0.088f, 2.64f, kTurnedOakWood, 0.44f, 0.94f, zg);
  }

  // Round oak balcony bistro side-table (Bedroom W2) & plant stands for terracotta herb pots
  b.add_cylinder({-1.15f, -0.016f, 5.18f}, {-1.15f, 0.54f, 5.18f}, 0.020f, 0.018f, 8, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_cylinder({-1.15f, -0.016f, 5.18f}, {-1.15f, 0.012f, 5.18f}, 0.18f, 0.16f, 10, kDarkAnodizedMetal, 0.28f, 0.86f, true);
  b.add_cylinder({-1.15f, 0.54f, 5.18f}, {-1.15f, 0.568f, 5.18f}, 0.24f, 0.24f, 14, kTurnedOakWood, 0.46f, 0.94f, true);
  b.add_box(-1.42f, -0.016f, 0.92f, -1.10f, 0.45f, 0.95f, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_box(-1.42f, -0.016f, 1.21f, -1.10f, 0.45f, 1.24f, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_box(-1.42f, 0.43f, 0.92f, -1.10f, 0.46f, 1.24f, kDarkAnodizedMetal, 0.28f, 0.90f);
  b.add_box(-1.38f, -0.016f, 5.46f, -0.94f, 0.22f, 5.90f, kTurnedOakWood, 0.26f, 0.90f, zg);

  add_herb_planter(b, -1.26f, 0.46f,   1.08f, 0.11f, 0.15f, 0.26f, 0.34f, 26, 0xA101u);  // W1 north herb pot
  add_herb_planter(b, -1.18f, -0.016f, 2.98f, 0.14f, 0.20f, 0.36f, 0.54f, 34, 0xA202u);  // W1 south rosemary pot
  add_herb_planter(b, -1.16f, 0.22f,   5.68f, 0.14f, 0.21f, 0.42f, 0.72f, 40, 0xA303u);  // W2 bedroom olive pot
  add_herb_planter(b, -1.22f, -0.016f, 6.42f, 0.13f, 0.18f, 0.36f, 0.62f, 30, 0xA404u);  // W2 south herb pot
}

// 2. Multi-Branching Sunlit European Silver-Birch & Linden Courtyard Trees
inline void add_courtyard_tree(
    const ExtBuilder& b, float cx, float ground_y, float cz,
    float height_m, float crown_rad, bool is_birch, int leaf_cards, uint32_t seed) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  uint32_t s = seed;
  const uint8_t bark_mat = is_birch ? kBirchBark : kClinicWoodTrim;
  const uint8_t twig_mat = kClinicWoodTrim;  // Fine dark-brown birch/linden outer shoots
  const float bark_ao = is_birch ? 0.90f : 0.78f;  // Strictly < 0.945 for natural linden brown bark
  const float lean_x = (ext_rand(s) - 0.5f) * 0.22f, lean_z = (ext_rand(s) - 0.5f) * 0.22f;
  const F3 p0{cx, ground_y, cz};
  const F3 p1{cx + lean_x * 0.35f, ground_y + height_m * 0.34f, cz + lean_z * 0.35f};
  const F3 p2{cx + lean_x * 0.75f, ground_y + height_m * 0.66f, cz + lean_z * 0.75f};
  const F3 p3{cx + lean_x,         ground_y + height_m * 0.92f, cz + lean_z};
  const float rb = is_birch ? 0.112f : 0.162f;
  b.add_cylinder(p0, p1, rb, rb * 0.78f, 6, bark_mat, 0.50f, bark_ao);
  b.add_cylinder(p1, p2, rb * 0.78f, rb * 0.48f, 6, bark_mat, 0.50f, bark_ao);
  b.add_cylinder(p2, p3, rb * 0.48f, rb * 0.16f, 5, bark_mat, 0.50f, bark_ao);

  auto clamp_crown = [&](F3 pt) noexcept -> F3 {
    const float dx = pt[0] - cx, dz = pt[2] - cz, d_xz = std::sqrt(dx * dx + dz * dz);
    if (d_xz > crown_rad * 0.96f) {
      const float sc = (crown_rad * 0.96f) / d_xz;
      pt[0] = cx + dx * sc;
      pt[2] = cz + dz * sc;
    }
    return pt;
  };

  struct TwigSeg { F3 a, b; float rad; };
  std::vector<TwigSeg> twigs;
  const int n_boughs = is_birch ? 11 : 15;
  const int n_subs = is_birch ? 3 : 4;
  twigs.reserve(static_cast<size_t>(n_boughs * (1 + 2 * n_subs) + 10));
  for (int i = 0; i < n_boughs; ++i) {
    const float frac = (is_birch ? 0.45f : 0.40f) + (is_birch ? 0.040f : 0.034f) * static_cast<float>(i);
    const float ang = static_cast<float>(i) * 2.399963f + ext_rand(s) * 0.35f;
    const float reach = crown_rad * (0.52f + 0.28f * ext_rand(s)) * (1.06f - 0.24f * (frac - 0.42f));
    const F3 b0{cx + lean_x * frac, ground_y + height_m * frac, cz + lean_z * frac};
    const F3 b1 = clamp_crown({b0[0] + std::cos(ang) * reach, b0[1] + reach * (0.24f + 0.20f * ext_rand(s)),
                               b0[2] + std::sin(ang) * reach});
    b.add_cylinder(b0, b1, rb * 0.27f, rb * 0.11f, 5, bark_mat, 0.50f, bark_ao);
    const F3 bm{b0[0] + (b1[0] - b0[0]) * 0.36f, b0[1] + (b1[1] - b0[1]) * 0.36f, b0[2] + (b1[2] - b0[2]) * 0.36f};
    twigs.push_back({bm, b1, is_birch ? 0.12f : 0.15f});
    for (int sub = 0; sub < n_subs; ++sub) {
      const float t_b = 0.28f + 0.68f * (static_cast<float>(sub) / static_cast<float>(std::max(1, n_subs - 1)));
      const F3 s0{b0[0] + (b1[0] - b0[0]) * t_b, b0[1] + (b1[1] - b0[1]) * t_b, b0[2] + (b1[2] - b0[2]) * t_b};
      const float sa = ang + ((static_cast<float>(sub) - 0.5f * static_cast<float>(n_subs - 1)) * 0.54f) +
                       (ext_rand(s) - 0.5f) * 0.32f;
      const float sl = reach * (0.44f + 0.24f * ext_rand(s));
      const float rise = is_birch ? (sl * (0.04f + 0.18f * ext_rand(s))) : (sl * (0.14f + 0.20f * ext_rand(s)));
      const F3 s1 = clamp_crown({s0[0] + std::cos(sa) * sl, s0[1] + rise, s0[2] + std::sin(sa) * sl});
      b.add_cylinder(s0, s1, rb * 0.11f, 0.0065f, 4, twig_mat, 0.38f, 0.78f);
      twigs.push_back({s0, s1, is_birch ? 0.13f : 0.16f});
      // Delicate birch weeping outer shoot or forked linden terminal twig
      const float ta = sa + ((sub % 2 == 0) ? 0.40f : -0.40f);
      const float tl = sl * 0.68f;
      const float trise = is_birch ? (-tl * (0.34f + 0.30f * ext_rand(s))) : (tl * (0.08f + 0.16f * ext_rand(s)));
      const F3 s2 = clamp_crown({s1[0] + std::cos(ta) * tl, s1[1] + trise, s1[2] + std::sin(ta) * tl});
      b.add_cylinder(s1, s2, 0.0065f, 0.0035f, 3, twig_mat, 0.36f, 0.76f);
      twigs.push_back({s1, s2, is_birch ? 0.12f : 0.15f});
    }
  }
  // Crown leader apex twigs around p3 so top silhouette stays lushly feathered
  const int n_apex = is_birch ? 4 : 6;
  for (int ap = 0; ap < n_apex; ++ap) {
    const float aa = static_cast<float>(ap) * (6.2831853f / static_cast<float>(n_apex)) + ext_rand(s) * 0.45f;
    const F3 s0{p2[0] + (p3[0] - p2[0]) * 0.60f, p2[1] + (p3[1] - p2[1]) * 0.60f, p2[2] + (p3[2] - p2[2]) * 0.60f};
    const F3 s1 = clamp_crown({p3[0] + std::cos(aa) * crown_rad * 0.42f, p3[1] + height_m * 0.07f,
                               p3[2] + std::sin(aa) * crown_rad * 0.42f});
    b.add_cylinder(s0, s1, rb * 0.10f, 0.0045f, 3, twig_mat, 0.36f, 0.78f);
    twigs.push_back({s0, s1, 0.13f});
  }

  // Lush full-summer twig-clinging botanical leaf sprays (4-leaf birch / 6-leaf lush summer linden, diag <= 0.124 m)
  const int n_twigs = static_cast<int>(twigs.size());
  const int spray_sz = is_birch ? 4 : 6;
  const float inv_cr = 1.0f / std::max(0.5f, crown_rad);
  F3 spray_ctr{cx, ground_y + height_m * 0.65f, cz};
  float spray_az = 0.0f;
  for (int k = 0; k < leaf_cards; ++k) {
    const int in_spray = k % spray_sz;
    if (in_spray == 0) {
      const auto& tw = twigs[static_cast<size_t>((k / spray_sz) % n_twigs)];
      const float along = 0.04f + 0.96f * ext_rand(s);
      const float a1 = ext_rand(s) * 6.2831853f, a2 = (ext_rand(s) - 0.5f) * 3.1415926f;
      const float off = tw.rad * (0.10f + 0.85f * std::sqrt(ext_rand(s)));
      spray_ctr = clamp_crown({tw.a[0] + (tw.b[0] - tw.a[0]) * along + std::cos(a1) * std::cos(a2) * off,
                               tw.a[1] + (tw.b[1] - tw.a[1]) * along + std::sin(a2) * off * 0.80f,
                               tw.a[2] + (tw.b[2] - tw.a[2]) * along + std::sin(a1) * std::cos(a2) * off});
      spray_az = a1;
    }
    const float sub_a = spray_az + static_cast<float>(in_spray) * (6.2831853f / static_cast<float>(spray_sz)) +
                        (ext_rand(s) - 0.5f) * 0.58f;
    const float sub_r = (in_spray == 0) ? (0.015f * ext_rand(s)) : (0.032f + 0.056f * ext_rand(s));
    const F3 lp = clamp_crown({spray_ctr[0] + std::cos(sub_a) * sub_r,
                               spray_ctr[1] + (ext_rand(s) - 0.48f) * 0.068f,
                               spray_ctr[2] + std::sin(sub_a) * sub_r});
    const float w_lf = (is_birch ? 0.047f : 0.050f) + 0.0065f * ext_rand(s);
    const float l_lf = std::min(0.0615f, w_lf * (1.13f + 0.11f * ext_rand(s)));
    const float yaw = sub_a + (ext_rand(s) - 0.5f) * 1.25f;
    const float pit = (ext_rand(s) - 0.42f) * 1.35f;
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pit), sp = std::sin(pit);
    const F3 ax_u{cy * w_lf, sp * 0.28f * w_lf, sy * w_lf};
    const F3 ax_v{(0.0f - sy) * cp * l_lf, sp * l_lf, cy * cp * l_lf};
    const float sh = std::clamp((lp[1] - (ground_y + height_m * 0.36f)) / std::max(1.0f, height_m * 0.60f), 0.0f, 1.0f);
    const float r_frac = std::clamp(std::hypot(lp[0] - cx, lp[2] - cz) * inv_cr, 0.0f, 1.0f);
    const float sun_exp = std::clamp(0.55f * r_frac + 0.45f * sh, 0.0f, 1.0f);
    const bool deep = (!is_birch && (sun_exp < 0.60f || (k % 3 != 0))) ||
                      (is_birch && (sun_exp < 0.42f || (r_frac < 0.48f && in_spray == 0) || (k % 5 == 0)));
    b.add_quad({lp[0] - ax_v[0], lp[1] - ax_v[1], lp[2] - ax_v[2]},
               {lp[0] + ax_u[0], lp[1] + ax_u[1], lp[2] + ax_u[2]},
               {lp[0] + ax_v[0], lp[1] + ax_v[1], lp[2] + ax_v[2]},
               {lp[0] - ax_u[0], lp[1] - ax_u[1], lp[2] - ax_u[2]},
               deep ? kBotanicalLeaf : kBirchFoliage,
               deep ? (0.26f + 0.46f * sun_exp) : (0.26f + 0.64f * sun_exp),
               1.0f, deep ? (0.74f + 0.16f * sun_exp) : (0.82f + 0.14f * sun_exp));
  }
}

inline void build_courtyard_trees(const ExtBuilder& b, float ground_y) {
  // Ten full-summer trees strictly outside `x < -2.8`, `z < -2.8`, `x > 12.2`, preserving
  // 100% direct morning sun corridors across all 5 windows while framing every vista richly.
  add_courtyard_tree(b,  -4.85f, ground_y,   3.85f, 6.50f, 1.72f, true,  1440, 0x3111u);  // West Silver Birch
  add_courtyard_tree(b,  -5.25f, ground_y,  -0.35f, 6.55f, 1.68f, true,  1320, 0x3222u);  // NW Silver Birch
  add_courtyard_tree(b,  -5.55f, ground_y,   7.65f, 6.95f, 1.95f, false, 5400, 0x3333u);  // SW Bedroom Lush Linden
  add_courtyard_tree(b,   1.10f, ground_y,  -4.95f, 6.65f, 1.68f, true,  1400, 0x3444u);  // North Silver Birch
  add_courtyard_tree(b,   6.45f, ground_y,  -5.35f, 6.75f, 1.72f, false, 2160, 0x3555u);  // NE Linden
  add_courtyard_tree(b,  14.40f, ground_y,   3.95f, 6.65f, 1.65f, true,  1120, 0x3666u);  // East Silver Birch
  // Mid-ground NW courtyard park tree cluster & NE corner birch closing horizon depth cleanly
  add_courtyard_tree(b,  -8.80f, ground_y,  -8.50f, 6.90f, 1.88f, false, 3240, 0x3777u);  // NW Park Linden
  add_courtyard_tree(b, -12.20f, ground_y, -11.40f, 7.05f, 1.88f, true,  2160, 0x3888u);  // NW Park Silver Birch
  add_courtyard_tree(b, -11.40f, ground_y,  -5.80f, 6.80f, 1.82f, false, 2880, 0x3999u);  // NW Courtyard Linden
  add_courtyard_tree(b,  15.60f, ground_y,  -6.20f, 6.70f, 1.72f, true,  1440, 0x3AAAu);  // NE Park Silver Birch
}

// 3. Courtyard Ground, Lower Building Skirt & Distant European Townhouses
inline void add_townhouse(
    const ExtBuilder& b, float front_cx, float ground_y, float front_cz,
    float fwd_x, float fwd_z, float width, float wall_h, float depth, float roof_h,
    uint8_t stucco_mat, bool add_chimney, float stucco_u = 0.90f) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  const float rx = fwd_z, rz = 0.0f - fwd_x;
  auto pt = [&](float r, float y, float f) noexcept -> F3 {
    return {front_cx + rx * r + fwd_x * f, ground_y + y, front_cz + rz * r + fwd_z * f};
  };
  auto obox = [&](float r0, float y0, float f0, float r1, float y1, float f1, uint8_t m, float u, float ao) {
    b.add_quad(pt(r0, y0, f1), pt(r1, y0, f1), pt(r1, y1, f1), pt(r0, y1, f1), m, u, 1.0f, ao);
    b.add_quad(pt(r1, y0, f0), pt(r0, y0, f0), pt(r0, y1, f0), pt(r1, y1, f0), m, u, 1.0f, ao);
    b.add_quad(pt(r0, y0, f0), pt(r0, y0, f1), pt(r0, y1, f1), pt(r0, y1, f0), m, u, 1.0f, ao);
    b.add_quad(pt(r1, y0, f1), pt(r1, y0, f0), pt(r1, y1, f0), pt(r1, y1, f1), m, u, 1.0f, ao);
    b.add_quad(pt(r0, y1, f1), pt(r1, y1, f1), pt(r1, y1, f0), pt(r0, y1, f0), m, u, 1.0f, ao);
    b.add_quad(pt(r0, y0, f0), pt(r1, y0, f0), pt(r1, y0, f1), pt(r0, y0, f1), m, u, 1.0f, ao);
  };
  const float hw = 0.5f * width, f_mid = -0.5f * depth;
  const float y_eave = wall_h - 0.06f, y_ridge = wall_h + roof_h;

  // 2-story warm stucco body, stone plinth, mid-story cornice & pitched terracotta clay roof
  obox(-hw, 0.0f, -depth, hw, wall_h, 0.0f, stucco_mat, stucco_u, 0.92f);
  obox(-hw - 0.03f, 0.0f, -depth - 0.03f, hw + 0.03f, 0.48f, 0.04f, kConcreteFacade, 0.62f, 0.84f);
  obox(-hw - 0.04f, wall_h * 0.49f, -depth - 0.03f, hw + 0.04f, wall_h * 0.49f + 0.14f, 0.06f,
       kWallPlasterFine, 0.94f, 0.94f);
  b.add_quad(pt(-hw - 0.28f, y_eave, 0.32f), pt(hw + 0.28f, y_eave, 0.32f),
             pt(hw + 0.28f, y_ridge, f_mid), pt(-hw - 0.28f, y_ridge, f_mid), kTerracottaRoof, 3.0f, 2.0f, 0.94f);
  b.add_quad(pt(hw + 0.28f, y_eave, -depth - 0.32f), pt(-hw - 0.28f, y_eave, -depth - 0.32f),
             pt(-hw - 0.28f, y_ridge, f_mid), pt(hw + 0.28f, y_ridge, f_mid), kTerracottaRoof, 3.0f, 2.0f, 0.90f);
  obox(-hw - 0.28f, y_eave - 0.10f, 0.24f, hw + 0.28f, y_eave + 0.02f, 0.34f, kDarkAnodizedMetal, 0.26f, 0.84f);
  b.add_tri(pt(-hw, wall_h, -depth), pt(-hw, wall_h, 0.0f), pt(-hw, y_ridge, f_mid),
            stucco_mat, {stucco_u, 0.0f}, {stucco_u, 0.0f}, {stucco_u, 1.0f}, 0.90f);
  b.add_tri(pt(hw, wall_h, 0.0f), pt(hw, wall_h, -depth), pt(hw, y_ridge, f_mid),
            stucco_mat, {stucco_u, 0.0f}, {stucco_u, 0.0f}, {stucco_u, 1.0f}, 0.90f);

  // Two rows of recessed reflective European casement windows (mullions, lintels & upper planter boxes)
  for (int fl = 0; fl < 2; ++fl) {
    const float wy0 = (fl == 0) ? 0.96f : (wall_h * 0.54f + 0.24f), wy1 = wy0 + 1.48f;
    const float wy_tr = wy0 + 0.96f;
    for (int col = -1; col <= 1; ++col) {
      const float wr = static_cast<float>(col) * (width * 0.30f);
      b.add_quad(pt(wr - 0.44f, wy0, 0.03f), pt(wr + 0.44f, wy0, 0.03f),
                 pt(wr + 0.44f, wy1, 0.03f), pt(wr - 0.44f, wy1, 0.03f), kDarkAnodizedMetal, 0.26f, 1.0f, 0.82f);
      b.add_quad(pt(wr - 0.37f, wy0 + 0.07f, 0.05f), pt(wr + 0.37f, wy0 + 0.07f, 0.05f),
                 pt(wr + 0.37f, wy1 - 0.07f, 0.05f), pt(wr - 0.37f, wy1 - 0.07f, 0.05f),
                 kFacadeWindowGlass, 1.0f, 1.0f, 0.86f);
      // Crisp white European casement center mullion + upper transom muntin + plaster lintel & sill
      b.add_quad(pt(wr - 0.026f, wy0 + 0.06f, 0.068f), pt(wr + 0.026f, wy0 + 0.06f, 0.068f),
                 pt(wr + 0.026f, wy1 - 0.06f, 0.068f), pt(wr - 0.026f, wy1 - 0.06f, 0.068f),
                 kClinicWhiteCabinet, 0.90f, 1.0f, 0.92f);
      b.add_quad(pt(wr - 0.38f, wy_tr - 0.022f, 0.068f), pt(wr + 0.38f, wy_tr - 0.022f, 0.068f),
                 pt(wr + 0.38f, wy_tr + 0.022f, 0.068f), pt(wr - 0.38f, wy_tr + 0.022f, 0.068f),
                 kClinicWhiteCabinet, 0.90f, 1.0f, 0.92f);
      obox(wr - 0.48f, wy0 - 0.07f, 0.0f, wr + 0.48f, wy0, 0.11f, kWallPlasterFine, 0.94f, 0.92f);
      b.add_quad(pt(wr - 0.49f, wy1, 0.07f), pt(wr + 0.49f, wy1, 0.07f),
                 pt(wr + 0.49f, wy1 + 0.07f, 0.07f), pt(wr - 0.49f, wy1 + 0.07f, 0.07f),
                 kWallPlasterFine, 0.94f, 1.0f, 0.92f);
      if (fl == 1) {
        // Upper-floor terracotta windowsill planter box with compact summer greenery tufts
        obox(wr - 0.38f, wy0, 0.05f, wr + 0.38f, wy0 + 0.15f, 0.22f, kTerracottaRoof, 0.52f, 0.88f);
        uint32_t ps = static_cast<uint32_t>(col + 5) * 0x45d9f3bu ^ static_cast<uint32_t>(front_cx * 17.0f + front_cz * 31.0f);
        for (int g = 0; g < 6; ++g) {
          const float gr = wr - 0.30f + static_cast<float>(g) * 0.12f + (ext_rand(ps) - 0.5f) * 0.04f;
          const float gy = wy0 + 0.18f + 0.08f * ext_rand(ps);
          const float gf = 0.15f + 0.08f * ext_rand(ps);
          const float hs = 0.036f + 0.014f * ext_rand(ps);
          const bool lit = (g % 2 == 0);
          b.add_quad(pt(gr - hs, gy - hs * 0.7f, gf), pt(gr + hs, gy - hs * 0.5f, gf + 0.02f),
                     pt(gr + hs * 0.8f, gy + hs * 0.9f, gf + 0.01f), pt(gr - hs * 0.9f, gy + hs * 0.8f, gf - 0.02f),
                     lit ? kBirchFoliage : kBotanicalLeaf, lit ? 0.54f : 0.44f, 1.0f, 0.86f);
        }
      }
    }
  }
  if (add_chimney) {
    obox(hw * 0.32f, wall_h + roof_h * 0.55f, f_mid - 0.28f,
         hw * 0.32f + 0.56f, y_ridge + 0.72f, f_mid + 0.28f, kWallPlasterFine, 0.90f, 0.90f);
    obox(hw * 0.32f - 0.05f, y_ridge + 0.72f, f_mid - 0.33f,
         hw * 0.32f + 0.61f, y_ridge + 0.82f, f_mid + 0.33f, kTerracottaRoof, 0.55f, 0.92f);
  }
  obox(-hw + 0.15f, 0.0f, 0.12f, hw - 0.15f, 0.78f, 0.78f, kBotanicalLeaf, 0.42f, 0.84f);
}

inline void build_courtyard_neighborhood(const ExtBuilder& b, float ground_y) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  // Courtyard stone paving (`y = -3.20 m`), sunlit park lawns (`ao = 0.70`), and garden curbs
  b.add_quad({-28.0f, ground_y,  26.0f}, {34.0f, ground_y,  26.0f},
             { 34.0f, ground_y, -28.0f}, {-28.0f, ground_y, -28.0f}, kConcretePlaza, 28.0f, 28.0f, 0.92f);
  b.add_quad({-11.8f, ground_y + 0.015f,  11.8f}, {-2.2f, ground_y + 0.015f,  11.8f},
             { -2.2f, ground_y + 0.015f,  -5.5f}, {-11.8f, ground_y + 0.015f, -5.5f}, kBirchFoliage, 0.36f, 1.0f, 0.70f);
  b.add_quad({ -5.5f, ground_y + 0.015f,  -2.2f}, {15.5f, ground_y + 0.015f,  -2.2f},
             { 15.5f, ground_y + 0.015f, -11.6f}, { -5.5f, ground_y + 0.015f, -11.6f}, kBirchFoliage, 0.38f, 1.0f, 0.70f);
  b.add_quad({-18.8f, ground_y + 0.015f,  -5.2f}, {-5.4f, ground_y + 0.015f,  -5.2f},
             { -5.4f, ground_y + 0.015f, -17.6f}, {-18.8f, ground_y + 0.015f, -17.6f}, kBirchFoliage, 0.35f, 1.0f, 0.70f);
  b.add_quad({ 12.0f, ground_y + 0.015f,  11.5f}, {21.5f, ground_y + 0.015f,  11.5f},
             { 21.5f, ground_y + 0.015f,  -4.0f}, {12.0f, ground_y + 0.015f,  -4.0f}, kBirchFoliage, 0.34f, 1.0f, 0.70f);
  b.add_box(-2.22f, ground_y, -2.22f, -2.10f, ground_y + 0.09f, 11.80f, kConcreteFacade, 0.68f, 0.88f);
  b.add_box(-2.22f, ground_y, -2.22f, 12.12f, ground_y + 0.09f, -2.10f, kConcreteFacade, 0.68f, 0.88f);
  b.add_box(12.00f, ground_y, -2.22f, 12.12f, ground_y + 0.09f, 11.50f, kConcreteFacade, 0.68f, 0.88f);

  // Ground-floor building skirt strictly below `y = -0.04 m` supporting Hannah's 2nd-floor apartment
  b.add_box(0.02f, ground_y, 0.02f, 9.98f, -0.04f, 7.48f, kWallPlasterFine, 0.88f, 0.90f);
  b.add_box(-0.01f, ground_y, -0.01f, 10.01f, ground_y + 0.45f, 7.51f, kConcreteFacade, 0.56f, 0.82f);

  // Fourteen 2-story European townhouses (10 primary + 4 recessed NW/NE mid-ground corner vistas)
  struct HouseSpec { float cx, cz, fx, fz, w, h, rh; uint8_t mat; bool ch; float u; };
  const std::array<HouseSpec, 14> houses{{
      {-13.6f,  -1.6f,  1.0f,    0.0f,    5.8f, 5.65f, 1.75f, kClinicWallPlaster, true,  0.90f},
      {-13.0f,   4.2f,  1.0f,    0.0f,    5.8f, 5.85f, 1.85f, kWallPlasterFine,   false, 0.90f},
      {-13.8f,  10.0f,  1.0f,    0.0f,    5.8f, 5.55f, 1.70f, kClinicWallPlaster, true,  0.90f},
      { -6.3f, -13.2f,  0.0f,    1.0f,    6.0f, 5.55f, 1.70f, kWallPlasterFine,   false, 0.90f},
      { -0.2f, -12.8f,  0.0f,    1.0f,    6.0f, 5.80f, 1.85f, kClinicWallPlaster, true,  0.90f},
      {  5.8f, -13.4f,  0.0f,    1.0f,    6.0f, 5.60f, 1.75f, kWallPlasterFine,   false, 0.90f},
      { 11.9f, -12.7f,  0.0f,    1.0f,    6.0f, 5.90f, 1.85f, kClinicWallPlaster, true,  0.90f},
      { 23.4f,  -0.5f, -1.0f,    0.0f,    6.0f, 5.65f, 1.75f, kWallPlasterFine,   false, 0.90f},
      { 22.8f,   5.7f, -1.0f,    0.0f,    6.0f, 5.85f, 1.90f, kClinicWallPlaster, true,  0.90f},
      { 23.5f,  11.7f, -1.0f,    0.0f,    5.8f, 5.50f, 1.70f, kWallPlasterFine,   false, 0.90f},
      // Recessed mid-ground NW courtyard streetscape (sage & pale-ochre stucco + pitched terracotta roofs)
      {-13.0f, -16.8f,  0.0f,    1.0f,    7.0f, 6.00f, 1.90f, kWovenRugTowel,     true,  0.24f},
      {-19.2f, -14.8f,  0.7071f, 0.7071f, 6.8f, 6.15f, 1.95f, kClinicWallPlaster, true,  0.90f},
      {-17.6f,  -8.1f,  1.0f,    0.0f,    6.4f, 5.90f, 1.85f, kWallPlasterFine,   false, 0.90f},
      // Recessed mid-ground NE corner closure for oblique Living/Gym window vistas
      { 18.4f, -11.6f, -0.6200f, 0.7846f, 8.2f, 5.85f, 1.85f, kWovenRugTowel,     true,  0.24f},
  }};
  for (const auto& h : houses) {
    add_townhouse(b, h.cx, ground_y, h.cz, h.fx, h.fz, h.w, h.h, 4.8f, h.rh, h.mat, h.ch, h.u);
  }
}

}  // namespace pt_apt_ext_detail

/// Appends the photorealistic exterior balcony, sunlit European silver-birch & linden trees,
/// and distant German/Scandinavian courtyard neighborhood outside Hannah's `10.0 x 7.5 x 2.80 m`
/// apartment anchored at `(origin_x, floor_y, origin_z)`.
inline void append_apartment_exterior_backdrop(
    float origin_x,
    float floor_y,
    float origin_z,
    std::vector<PtTriangle>& out) {
  out.reserve(out.size() + 62000u);
  const pt_apt_ext_detail::ExtBuilder builder{out, origin_x, floor_y, origin_z};
  constexpr float kCourtyardGroundRelY = -3.20f;
  pt_apt_ext_detail::build_west_balcony(builder);
  pt_apt_ext_detail::build_courtyard_trees(builder, kCourtyardGroundRelY);
  pt_apt_ext_detail::build_courtyard_neighborhood(builder, kCourtyardGroundRelY);
}

}  // namespace bs::render
