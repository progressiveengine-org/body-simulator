// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Baunatal Neighborhood Exterior, Sunlit Summer Trees & Balcony
 * for Hannah's 1:1 Metric Modern Apartment (`10.0 x 7.5 x 2.80 m` + East Twin Wing `x <= 17.2 m`).
 *
 * All geometry sits strictly OUTSIDE the merged apartment envelope
 * `[0.0..18.5] x [0.0..2.80] x [0.0..7.5]` (translated by `origin_x, floor_y, origin_z`),
 * preserving unobstructed direct sunlight corridors across West, North, and East windows:
 *   1. West private Scandinavian slatted-oak balcony (`x in [-1.55, -0.05]`, `z in [0.60, 6.90]`)
 *      with matte-charcoal steel guardrail, pickets, oak bench, bistro table, and herb planters.
 *   2. Fifteen dense, multi-canopy summer European trees (silver birch, summer linden, and
 *      broad Hessian oak) strictly outside `x < -2.6`, `z < -3.0`, `x > 19.6`, with deep shaded
 *      interior foliage cores and warm sunlit outer leaf sprays across both wings.
 *   3. Sunlit Baunatal courtyard paving, garden lawns, curbs, ground-floor building skirt, and
 *      eighteen varied 2-story German mineral-plaster townhouses with 18 cm deep recessed windows,
 *      terracotta geranium flower boxes, overhanging rafter eaves, zinc gutters/downspouts,
 *      interlocking terracotta & anthracite roofs, ridge cap tiles, dormers, and flashed chimneys.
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

  // Two-triangle V-folded cupped ovate leaf blade: catches distinct sun/sky facets across the midrib
  // instead of reading as a flat plastic diamond flake (identical 2-triangle cost!).
  void add_folded_leaf(F3 center, F3 fwd_dir, F3 side_dir, F3 up_dir,
                       float half_len, float half_wid, float fold_lift, float tip_droop,
                       uint8_t mat, float u_tag, float ao) const {
    const F3 p_base{center[0] - fwd_dir[0] * half_len,
                    center[1] - fwd_dir[1] * half_len,
                    center[2] - fwd_dir[2] * half_len};
    const F3 p_tip{center[0] + fwd_dir[0] * half_len - up_dir[0] * tip_droop,
                   center[1] + fwd_dir[1] * half_len - up_dir[1] * tip_droop,
                   center[2] + fwd_dir[2] * half_len - up_dir[2] * tip_droop};
    const F3 p_left{center[0] - side_dir[0] * half_wid + up_dir[0] * fold_lift,
                    center[1] - side_dir[1] * half_wid + up_dir[1] * fold_lift,
                    center[2] - side_dir[2] * half_wid + up_dir[2] * fold_lift};
    const F3 p_right{center[0] + side_dir[0] * half_wid + up_dir[0] * fold_lift,
                     center[1] + side_dir[1] * half_wid + up_dir[1] * fold_lift,
                     center[2] + side_dir[2] * half_wid + up_dir[2] * fold_lift};
    add_tri(p_base, p_tip, p_left, mat, {u_tag, 0.0f}, {u_tag, 1.0f}, {u_tag, 0.5f}, ao, fwd_dir);
    add_tri(p_base, p_right, p_tip, mat, {u_tag, 0.0f}, {u_tag, 0.5f}, {u_tag, 1.0f}, ao, fwd_dir);
  }
};

// 1. West Private Scandinavian Balcony (`x in [-1.55, -0.05]`, `z in [0.60, 6.90]`)
inline void add_herb_planter(
    const ExtBuilder& b, float cx, float y_base, float cz,
    float r_bot, float r_top, float pot_h, float shrub_h, int leaf_count, uint32_t seed) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  uint32_t s = seed;
  // Tapered terracotta pot, saucer dish, thick rolled rim collar & rich dark potting soil disc
  b.add_cylinder({cx, y_base, cz}, {cx, y_base + 0.022f, cz}, r_bot * 1.12f, r_bot * 1.24f, 12, kTerracottaRoof, 0.48f, 0.86f, true);
  b.add_cylinder({cx, y_base + 0.014f, cz}, {cx, y_base + pot_h - 0.036f, cz}, r_bot, r_top, 12, kTerracottaRoof, 0.52f, 0.92f);
  b.add_cylinder({cx, y_base + pot_h - 0.042f, cz}, {cx, y_base + pot_h, cz},
                 r_top + 0.013f, r_top + 0.016f, 12, kTerracottaRoof, 0.56f, 0.94f, true);
  b.add_cylinder({cx, y_base + pot_h - 0.032f, cz}, {cx, y_base + pot_h - 0.016f, cz},
                 r_top * 0.88f, r_top * 0.86f, 10, kTurnedOakWood, 0.10f, 0.46f, true);

  std::array<F3, 9> stem_base{}, stem_mid{}, stem_tip{};
  for (int st = 0; st < 9; ++st) {
    const float ang = static_cast<float>(st) * 0.69813f + ext_rand(s) * 0.36f;
    const float sp = r_top * (0.48f + 0.68f * ext_rand(s));
    const float sh = shrub_h * (0.50f + 0.50f * ext_rand(s));
    const F3 p0{cx + std::cos(ang) * r_top * 0.18f, y_base + pot_h - 0.02f, cz + std::sin(ang) * r_top * 0.18f};
    const F3 p1{cx + std::cos(ang) * (sp * 0.58f), y_base + pot_h + sh * 0.62f, cz + std::sin(ang) * (sp * 0.58f)};
    const F3 p2{cx + std::cos(ang) * sp, y_base + pot_h + sh, cz + std::sin(ang) * sp};
    stem_base[static_cast<size_t>(st)] = p0;
    stem_mid[static_cast<size_t>(st)] = p1;
    stem_tip[static_cast<size_t>(st)] = p2;
    b.add_cylinder(p0, p1, 0.008f, 0.0055f, 4, kBotanicalLeaf, 0.18f, 0.72f);
    b.add_cylinder(p1, p2, 0.0055f, 0.0032f, 4, kBotanicalLeaf, 0.22f, 0.76f);
  }
  const int dense_leaves = leaf_count * 2;
  for (int k = 0; k < dense_leaves; ++k) {
    const size_t si = static_cast<size_t>(k % 9);
    const float t = 0.18f + 0.82f * ext_rand(s);
    const float omt = 1.0f - t;
    const F3 anchor{
        omt * omt * stem_base[si][0] + 2.0f * omt * t * stem_mid[si][0] + t * t * stem_tip[si][0],
        omt * omt * stem_base[si][1] + 2.0f * omt * t * stem_mid[si][1] + t * t * stem_tip[si][1],
        omt * omt * stem_base[si][2] + 2.0f * omt * t * stem_mid[si][2] + t * t * stem_tip[si][2],
    };
    const float th = ext_rand(s) * 6.2831853f;
    const float off = 0.012f + 0.058f * ext_rand(s);
    const F3 lp{anchor[0] + std::cos(th) * off, anchor[1] + (ext_rand(s) - 0.38f) * 0.048f, anchor[2] + std::sin(th) * off};
    const float sz = 0.028f + 0.020f * ext_rand(s);
    const float yaw = th + (ext_rand(s) - 0.5f) * 0.9f, pit = (ext_rand(s) - 0.30f) * 1.15f;
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pit), sp = std::sin(pit);
    const F3 fwd{cy * cp, sp, sy * cp};
    const F3 side{0.0f - sy, 0.0f, cy};
    const F3 up{(0.0f - cy) * sp, cp, (0.0f - sy) * sp};
    const bool bloom = (t > 0.72f && (k % 8 == 0));
    const bool tip = (!bloom && t > 0.62f && (k % 3 == 0));
    const uint8_t mat_l = bloom ? kBotanicalLeaf : (tip ? kBirchFoliage : kBotanicalLeaf);
    const float u_l = bloom ? (2.15f + 0.68f * ext_rand(s))
                            : (tip ? (0.45f + 0.42f * ext_rand(s)) : (0.24f + 0.48f * ext_rand(s)));
    b.add_folded_leaf(lp, fwd, side, up, sz * 1.25f, sz * 0.76f, sz * 0.22f, sz * 0.24f,
                      mat_l, u_l, bloom ? 0.92f : (tip ? 0.88f : 0.78f));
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

  // Scandinavian slatted oak & charcoal balcony bench + outdoor oatmeal linen cushion (LivingStudio W1)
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
  // Tailored outdoor oatmeal-linen bench seat pad & angled blush-linen lumbar pillow
  b.add_box(-1.31f, 0.460f, 1.42f, -0.875f, 0.504f, 2.58f, kLinenFabric, 0.46f, 0.90f);
  b.add_box(-1.315f, 0.504f, 1.50f, -1.215f, 0.745f, 1.88f, kLinenFabric, 0.64f, 0.90f);

  // Round oak balcony bistro side-table (Bedroom W2) with stoneware mug & book + herb plant stands
  b.add_cylinder({-1.15f, -0.016f, 5.18f}, {-1.15f, 0.54f, 5.18f}, 0.020f, 0.018f, 8, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_cylinder({-1.15f, -0.016f, 5.18f}, {-1.15f, 0.012f, 5.18f}, 0.18f, 0.16f, 10, kDarkAnodizedMetal, 0.28f, 0.86f, true);
  b.add_cylinder({-1.15f, 0.54f, 5.18f}, {-1.15f, 0.568f, 5.18f}, 0.24f, 0.24f, 14, kTurnedOakWood, 0.46f, 0.94f, true);
  b.add_cylinder({-1.11f, 0.568f, 5.12f}, {-1.11f, 0.652f, 5.12f}, 0.036f, 0.039f, 12, kGlazedPorcelain, 0.82f, 0.92f, true);
  b.add_box(-1.26f, 0.568f, 5.18f, -1.07f, 0.592f, 5.31f, kLinenFabric, 0.30f, 0.88f);
  // Warm architectural slatted oiled-oak privacy screen on far south balcony edge (`z = 6.84`)
  for (int ts = 0; ts < 7; ++ts) {
    const float ty0 = 1.09f + static_cast<float>(ts) * 0.095f;
    b.add_box(-1.49f, ty0, 6.835f, -0.14f, ty0 + 0.056f, 6.868f, kTurnedOakWood, 0.34f + 0.06f * static_cast<float>(ts % 2), 0.88f, xg);
  }
  b.add_box(-1.42f, -0.016f, 0.92f, -1.10f, 0.45f, 0.95f, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_box(-1.42f, -0.016f, 1.21f, -1.10f, 0.45f, 1.24f, kDarkAnodizedMetal, 0.28f, 0.88f);
  b.add_box(-1.42f, 0.43f, 0.92f, -1.10f, 0.46f, 1.24f, kDarkAnodizedMetal, 0.28f, 0.90f);
  b.add_box(-1.38f, -0.016f, 5.46f, -0.94f, 0.22f, 5.90f, kTurnedOakWood, 0.26f, 0.90f, zg);

  add_herb_planter(b, -1.26f, 0.46f,   1.08f, 0.11f, 0.15f, 0.26f, 0.36f, 36, 0xA101u);  // W1 north herb pot
  add_herb_planter(b, -1.18f, -0.016f, 2.98f, 0.14f, 0.20f, 0.36f, 0.56f, 44, 0xA202u);  // W1 south rosemary pot
  add_herb_planter(b, -1.16f, 0.22f,   5.68f, 0.14f, 0.21f, 0.42f, 0.74f, 52, 0xA303u);  // W2 bedroom olive pot
  add_herb_planter(b, -1.22f, -0.016f, 6.42f, 0.13f, 0.18f, 0.36f, 0.64f, 40, 0xA404u);  // W2 south herb pot
}

// 2. Lush Multi-Scale Multi-Canopy Summer German Courtyard Trees (0 = Silver Birch, 1 = Linden, 2 = Oak)
inline void add_courtyard_tree(
    const ExtBuilder& b, float cx, float ground_y, float cz,
    float height_m, float crown_rad, int species, int leaf_cards, uint32_t seed) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  uint32_t s = seed;
  const bool is_birch = (species == 0);
  const bool is_oak = (species == 2);
  const uint8_t bark_mat = is_birch ? kBirchBark : kClinicWoodTrim;
  const uint8_t twig_mat = kClinicWoodTrim;
  const float bark_ao = is_birch ? 0.88f : (is_oak ? 0.56f : 0.62f);
  const float lean_x = (ext_rand(s) - 0.5f) * 0.34f, lean_z = (ext_rand(s) - 0.5f) * 0.34f;
  const float sway_x = (ext_rand(s) - 0.5f) * 0.18f, sway_z = (ext_rand(s) - 0.5f) * 0.18f;

  // Organic 4-segment crooked trunk with flared dark lower root bark
  const F3 p0{cx, ground_y, cz};
  const F3 p1{cx + lean_x * 0.24f + sway_x * 0.5f, ground_y + height_m * 0.24f, cz + lean_z * 0.24f + sway_z * 0.5f};
  const F3 p2{cx + lean_x * 0.54f - sway_x * 0.3f, ground_y + height_m * 0.50f, cz + lean_z * 0.54f - sway_z * 0.3f};
  const F3 p3{cx + lean_x * 0.82f + sway_x * 0.2f, ground_y + height_m * 0.74f, cz + lean_z * 0.82f + sway_z * 0.2f};
  const F3 p4{cx + lean_x,                         ground_y + height_m * 0.91f, cz + lean_z};
  const float rb = is_birch ? 0.135f : (is_oak ? 0.225f : 0.185f);
  b.add_cylinder(p0, p1, rb * 1.32f, rb * 0.88f, 7, is_birch ? kClinicWoodTrim : bark_mat, 0.30f, is_birch ? 0.58f : bark_ao);
  b.add_cylinder(p1, p2, rb * 0.88f, rb * 0.62f, 7, bark_mat, 0.50f, bark_ao);
  b.add_cylinder(p2, p3, rb * 0.62f, rb * 0.36f, 6, bark_mat, 0.50f, bark_ao);
  b.add_cylinder(p3, p4, rb * 0.36f, rb * 0.12f, 5, bark_mat, 0.50f, bark_ao);

  auto clamp_crown = [&](F3 pt) noexcept -> F3 {
    const float dx = pt[0] - cx, dz = pt[2] - cz, d_xz = std::sqrt(dx * dx + dz * dz);
    if (d_xz > crown_rad * 1.02f) {
      const float sc = (crown_rad * 1.02f) / d_xz;
      pt[0] = cx + dx * sc;
      pt[2] = cz + dz * sc;
    }
    return pt;
  };

  struct FoliageLobe { F3 center; float rx, ry, rz; bool is_core; };
  std::vector<FoliageLobe> lobes;
  const int n_boughs = is_birch ? 16 : (is_oak ? 18 : 17);
  const int n_subs = is_birch ? 4 : 5;
  lobes.reserve(static_cast<size_t>(n_boughs * (2 + n_subs) + 18));

  for (int i = 0; i < n_boughs; ++i) {
    const float frac = (is_birch ? 0.34f : 0.32f) + (is_birch ? 0.036f : 0.033f) * static_cast<float>(i);
    const float ang = static_cast<float>(i) * 2.399963f + ext_rand(s) * 0.34f;
    const float env_r = 1.12f - 0.32f * std::max(0.0f, frac - 0.44f);
    const float reach = crown_rad * (0.54f + 0.36f * ext_rand(s)) * env_r;
    const F3 b0{cx + lean_x * frac, ground_y + height_m * frac, cz + lean_z * frac};
    const F3 bm = clamp_crown({b0[0] + std::cos(ang) * reach * 0.52f,
                               b0[1] + reach * (is_oak ? 0.14f : 0.22f),
                               b0[2] + std::sin(ang) * reach * 0.52f});
    const F3 b1 = clamp_crown({b0[0] + std::cos(ang + (ext_rand(s) - 0.5f) * 0.22f) * reach,
                               b0[1] + reach * (is_oak ? (0.12f + 0.22f * ext_rand(s)) : (0.24f + 0.22f * ext_rand(s))),
                               b0[2] + std::sin(ang + (ext_rand(s) - 0.5f) * 0.22f) * reach});
    b.add_cylinder(b0, bm, rb * 0.32f, rb * 0.19f, 5, bark_mat, 0.50f, bark_ao * 0.92f);
    b.add_cylinder(bm, b1, rb * 0.19f, rb * 0.09f, 4, twig_mat, 0.32f, 0.58f);

    // Dense deep shaded core canopy lobes hugging the inner boughs (eliminates see-through bare-stick look!)
    const float base_lr = crown_rad * (is_birch ? 0.32f : (is_oak ? 0.38f : 0.35f));
    lobes.push_back({bm, base_lr * 0.98f, base_lr * 0.78f, base_lr * 0.98f, true});
    lobes.push_back({b1, base_lr * 0.88f, is_birch ? (base_lr * 0.95f) : (base_lr * 0.74f), base_lr * 0.88f, false});

    for (int sub = 0; sub < n_subs; ++sub) {
      const float t_b = 0.22f + 0.74f * (static_cast<float>(sub) / static_cast<float>(std::max(1, n_subs - 1)));
      const F3 s0{b0[0] + (b1[0] - b0[0]) * t_b, b0[1] + (b1[1] - b0[1]) * t_b, b0[2] + (b1[2] - b0[2]) * t_b};
      const float sa = ang + ((static_cast<float>(sub) - 0.5f * static_cast<float>(n_subs - 1)) * 0.54f) +
                       (ext_rand(s) - 0.5f) * 0.32f;
      const float sl = reach * (0.40f + 0.26f * ext_rand(s));
      const float rise = is_birch ? (sl * (0.04f + 0.18f * ext_rand(s))) : (sl * (0.10f + 0.22f * ext_rand(s)));
      const F3 s1 = clamp_crown({s0[0] + std::cos(sa) * sl, s0[1] + rise, s0[2] + std::sin(sa) * sl});
      b.add_cylinder(s0, s1, rb * 0.095f, 0.007f, 4, twig_mat, 0.30f, 0.56f);

      // Outer weeping birch curtains or spreading linden/oak boughlets
      const float ta = sa + ((sub % 2 == 0) ? 0.38f : -0.38f);
      const float tl = sl * 0.64f;
      const float trise = is_birch ? (-tl * (0.42f + 0.34f * ext_rand(s))) : (tl * (0.04f + 0.18f * ext_rand(s)));
      const F3 s2 = clamp_crown({s1[0] + std::cos(ta) * tl, s1[1] + trise, s1[2] + std::sin(ta) * tl});
      b.add_cylinder(s1, s2, 0.007f, 0.0038f, 3, twig_mat, 0.28f, 0.54f);

      const F3 lc{0.44f * s1[0] + 0.56f * s2[0], 0.44f * s1[1] + 0.56f * s2[1], 0.44f * s1[2] + 0.56f * s2[2]};
      const float lr = base_lr * (0.72f + 0.42f * ext_rand(s));
      lobes.push_back({lc, lr, is_birch ? (lr * 1.18f) : (lr * 0.80f), lr, false});
    }
  }

  // Full billowing upper crown apex domes
  const int n_apex = is_birch ? 6 : 8;
  for (int ap = 0; ap < n_apex; ++ap) {
    const float aa = static_cast<float>(ap) * (6.2831853f / static_cast<float>(n_apex)) + ext_rand(s) * 0.42f;
    const F3 s0{p3[0] + (p4[0] - p3[0]) * 0.48f, p3[1] + (p4[1] - p3[1]) * 0.48f, p3[2] + (p4[2] - p3[2]) * 0.48f};
    const F3 s1 = clamp_crown({p4[0] + std::cos(aa) * crown_rad * 0.48f, p4[1] + height_m * 0.065f,
                               p4[2] + std::sin(aa) * crown_rad * 0.48f});
    b.add_cylinder(s0, s1, rb * 0.09f, 0.005f, 3, twig_mat, 0.30f, 0.58f);
    const float ar = crown_rad * (is_birch ? 0.34f : 0.38f);
    lobes.push_back({s1, ar, ar * 0.92f, ar, false});
  }
  lobes.push_back({{p4[0], p4[1] + height_m * 0.05f, p4[2]}, crown_rad * 0.38f, crown_rad * 0.32f, crown_rad * 0.38f, false});
  lobes.push_back({{p2[0], p2[1] + height_m * 0.08f, p2[2]}, crown_rad * 0.42f, crown_rad * 0.34f, crown_rad * 0.42f, true});

  // 3-scale lush layered organic leaf cluster engine:
  //   Layer A (~26%): larger shaded deep-emerald canopy-core fronds giving volumetric density
  //   Layer B (~44%): dense mid-canopy folded ovate botanical sprays
  //   Layer C (~30%): sunlit translucent green-gold outer feathering leaves
  const int n_lobes = static_cast<int>(lobes.size());
  const int spray_sz = is_birch ? 8 : 10;
  const float inv_cr = 1.0f / std::max(0.5f, crown_rad);
  F3 spray_ctr{cx, ground_y + height_m * 0.60f, cz};
  float spray_az = 0.0f;
  bool spray_in_core = false;

  for (int k = 0; k < leaf_cards; ++k) {
    const int in_spray = k % spray_sz;
    if (in_spray == 0) {
      const auto& lb = lobes[static_cast<size_t>((k / spray_sz) % n_lobes)];
      const float a1 = ext_rand(s) * 6.2831853f;
      const float cz_u = 2.0f * ext_rand(s) - 1.0f;
      const float st_u = std::sqrt(std::max(0.0f, 1.0f - cz_u * cz_u));
      const float rr = std::cbrt(ext_rand(s));
      spray_ctr = clamp_crown({lb.center[0] + std::cos(a1) * st_u * rr * lb.rx,
                               lb.center[1] + cz_u * rr * lb.ry,
                               lb.center[2] + std::sin(a1) * st_u * rr * lb.rz});
      spray_az = a1;
      spray_in_core = lb.is_core;
    }
    const float sub_a = spray_az + static_cast<float>(in_spray) * (6.2831853f / static_cast<float>(spray_sz)) +
                        (ext_rand(s) - 0.5f) * 0.56f;
    const float sub_r = (in_spray == 0) ? (0.014f * ext_rand(s)) : (0.032f + 0.068f * ext_rand(s));
    const F3 lp = clamp_crown({spray_ctr[0] + std::cos(sub_a) * sub_r,
                               spray_ctr[1] + (ext_rand(s) - 0.48f) * 0.088f,
                               spray_ctr[2] + std::sin(sub_a) * sub_r});

    const float sh = std::clamp((lp[1] - (ground_y + height_m * 0.30f)) / std::max(1.0f, height_m * 0.66f), 0.0f, 1.0f);
    const float r_frac = std::clamp(std::hypot(lp[0] - cx, lp[2] - cz) * inv_cr, 0.0f, 1.0f);
    const float sun_exp = std::clamp(0.52f * r_frac + 0.48f * sh, 0.0f, 1.0f);
    const bool core_shade = spray_in_core || (sun_exp < 0.44f) || (r_frac < 0.44f && sh < 0.66f);
    const bool sunlit_tip = (!core_shade) && ((is_birch && (sun_exp > 0.54f || (k % 3 == 0))) ||
                                              (!is_birch && (sun_exp > 0.62f && (k % 3 != 0))));

    // Multi-scale sizing: lush larger overlapping core fronds -> medium mid-canopy -> fine sunlit outer sprays
    float scale_mult = 1.0f;
    if (core_shade && (in_spray % 3 == 0)) {
      scale_mult = 1.72f + 0.32f * ext_rand(s);
    } else if (sunlit_tip) {
      scale_mult = 0.92f + 0.24f * ext_rand(s);
    } else {
      scale_mult = 1.24f + 0.28f * ext_rand(s);
    }
    const float w_lf = ((is_birch ? 0.056f : (is_oak ? 0.072f : 0.066f)) + 0.015f * ext_rand(s)) * scale_mult;
    const float l_lf = w_lf * (is_birch ? (1.26f + 0.16f * ext_rand(s)) : (1.18f + 0.14f * ext_rand(s)));

    const float yaw = sub_a + (ext_rand(s) - 0.5f) * 1.35f;
    const float pit = (ext_rand(s) - (is_birch ? 0.56f : 0.42f)) * 1.36f;
    const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pit), sp = std::sin(pit);
    const F3 fwd{cy * cp, sp, sy * cp};
    const F3 side{0.0f - sy, 0.0f, cy};
    const F3 up{(0.0f - cy) * sp, cp, (0.0f - sy) * sp};

    const uint8_t lmat = sunlit_tip ? kBirchFoliage : kBotanicalLeaf;
    const float lu = sunlit_tip ? (0.34f + 0.62f * sun_exp)
                                : (core_shade ? (0.04f + 0.18f * sun_exp) : (0.28f + 0.46f * sun_exp));
    const float lao = sunlit_tip ? (0.86f + 0.11f * sun_exp)
                                 : (core_shade ? (0.46f + 0.18f * sun_exp) : (0.72f + 0.14f * sun_exp));

    b.add_folded_leaf(lp, fwd, side, up, l_lf, w_lf * 0.68f, w_lf * 0.22f, l_lf * 0.18f, lmat, lu, lao);
  }
}

inline void build_courtyard_trees(const ExtBuilder& b, float ground_y) {
  // Fifteen lush multi-scale summer trees strictly outside the merged apartment + East Twin Wing
  // envelope (`x < -2.6`, `z < -3.0`, `x > 19.6`), preserving direct sunbeams through every window.
  // West & South-West garden courtyard (framing Living W1, Portrait 06 & Bedroom W2)
  add_courtyard_tree(b,  -4.80f, ground_y,   3.75f, 6.85f, 2.02f, 0, 4400, 0x3111u);  // West Silver Birch
  add_courtyard_tree(b,  -5.15f, ground_y,  -0.45f, 6.95f, 1.98f, 0, 4200, 0x3222u);  // NW Silver Birch
  add_courtyard_tree(b,  -5.40f, ground_y,   7.55f, 7.20f, 2.12f, 1, 4600, 0x3333u);  // SW Bedroom Summer Linden
  add_courtyard_tree(b,  -8.45f, ground_y,   1.65f, 7.45f, 2.20f, 2, 3600, 0x3399u);  // West Mid-Courtyard Oak

  // North courtyard (framing Living North, Kitchen North & East Twin Wing North window `x=11.4..15.8`)
  add_courtyard_tree(b,   1.05f, ground_y,  -5.05f, 7.05f, 2.08f, 0, 4600, 0x3444u);  // North Living Silver Birch
  add_courtyard_tree(b,   6.30f, ground_y,  -5.30f, 7.15f, 2.14f, 1, 4800, 0x3555u);  // North Kitchen Summer Linden
  add_courtyard_tree(b,  10.85f, ground_y,  -5.45f, 7.25f, 2.16f, 2, 4200, 0x35A5u);  // Twin-Wing NW Hessian Oak
  add_courtyard_tree(b,  14.95f, ground_y,  -5.10f, 7.00f, 2.04f, 0, 4400, 0x35E5u);  // Twin-Wing North Silver Birch
  add_courtyard_tree(b,  19.25f, ground_y,  -5.65f, 7.30f, 2.12f, 1, 3400, 0x3615u);  // Far-NE Courtyard Linden

  // East garden courtyard (strictly `x >= 20.6 m`, clearing Twin Wing `x = 17.2..18.5 m` cleanly!)
  add_courtyard_tree(b,  20.85f, ground_y,   3.45f, 7.10f, 2.00f, 0, 3400, 0x3666u);  // East Silver Birch
  add_courtyard_tree(b,  20.60f, ground_y,   7.15f, 7.45f, 2.04f, 1, 3600, 0x36B6u);  // East Bath/Wing Summer Linden

  // Mid-ground NW / North / NE park backdrop trees closing every oblique horizon depth
  add_courtyard_tree(b,  -8.90f, ground_y,  -8.60f, 7.40f, 2.18f, 2, 3200, 0x3777u);  // NW Park Oak
  add_courtyard_tree(b, -12.20f, ground_y, -11.40f, 7.30f, 2.10f, 0, 2800, 0x3888u);  // NW Park Silver Birch
  add_courtyard_tree(b, -11.40f, ground_y,  -5.75f, 7.20f, 2.12f, 1, 3200, 0x3999u);  // NW Courtyard Linden
  add_courtyard_tree(b,  16.90f, ground_y,  -9.10f, 7.35f, 2.14f, 2, 3000, 0x3AAAu);  // NE Park Oak
}

// 3. Courtyard Ground, Building Skirt & Detailed German Baunatal Neighborhood Townhouses
inline void add_townhouse(
    const ExtBuilder& b, float front_cx, float ground_y, float front_cz,
    float fwd_x, float fwd_z, float width, float wall_h, float depth, float roof_h,
    float plaster_u, float roof_u, bool add_chimney, bool add_dormer, bool add_shutters,
    uint32_t seed, float aerial_ao = 1.0f) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  uint32_t s = seed;
  const float rx = fwd_z, rz = 0.0f - fwd_x;
  auto pt = [&](float r, float y, float f) noexcept -> F3 {
    return {front_cx + rx * r + fwd_x * f, ground_y + y, front_cz + rz * r + fwd_z * f};
  };
  auto obox = [&](float r0, float y0, float f0, float r1, float y1, float f1, uint8_t m, float u, float ao) {
    if (r1 <= r0 + 1e-4f || y1 <= y0 + 1e-4f || f1 <= f0 + 1e-4f) return;
    const float eff_ao = std::clamp(ao * aerial_ao, 0.42f, 0.92f);
    b.add_quad(pt(r0, y0, f1), pt(r1, y0, f1), pt(r1, y1, f1), pt(r0, y1, f1), m, u, 1.0f, eff_ao);
    b.add_quad(pt(r1, y0, f0), pt(r0, y0, f0), pt(r0, y1, f0), pt(r1, y1, f0), m, u, 1.0f, eff_ao);
    b.add_quad(pt(r0, y0, f0), pt(r0, y0, f1), pt(r0, y1, f1), pt(r0, y1, f0), m, u, 1.0f, eff_ao);
    b.add_quad(pt(r1, y0, f1), pt(r1, y0, f0), pt(r1, y1, f0), pt(r1, y1, f1), m, u, 1.0f, eff_ao);
    b.add_quad(pt(r0, y1, f1), pt(r1, y1, f1), pt(r1, y1, f0), pt(r0, y1, f0), m, u, 1.0f, eff_ao);
    b.add_quad(pt(r0, y0, f0), pt(r1, y0, f0), pt(r1, y0, f1), pt(r0, y0, f1), m, u, 1.0f, eff_ao);
  };

  const float hw = 0.5f * width, f_mid = -0.5f * depth;
  const float ov_f = 0.48f, ov_r = 0.34f;
  const float slope_drop = roof_h * (ov_f / std::max(0.5f, 0.5f * depth));
  const float y_eave = wall_h - std::min(0.24f, slope_drop * 0.72f);
  const float y_ridge = wall_h + roof_h;
  const bool brick_accent = ((seed % 2u) == 1u);

  // Main structural rear house mass (recessed 18 cm behind front facade face for true window cavities!)
  obox(-hw, 0.0f, -depth, hw, wall_h, -0.18f, kWallPlasterFine, plaster_u, 0.84f);
  // Crisp Hessian weathered red-brown clinker-brick OR dressed sandstone base plinth (`y = 0..0.60 m`)
  if (brick_accent) {
    obox(-hw - 0.035f, 0.0f, -depth - 0.035f, hw + 0.035f, 0.62f, 0.045f, kTerracottaRoof, 0.42f, 0.82f);
    obox(-hw - 0.048f, 0.60f, -depth - 0.045f, hw + 0.048f, 0.665f, 0.062f, kConcreteFacade, 0.58f, 0.84f);
  } else {
    obox(-hw - 0.03f, 0.0f, -depth - 0.03f, hw + 0.03f, 0.56f, 0.04f, kConcreteFacade, 0.46f, 0.80f);
  }

  // True 18 cm deep recessed front masonry facade wall (`f = -0.18..0.00`) built around 2 x 3 window openings
  const float wy0_0 = 1.02f, wy1_0 = 2.40f;
  const float wy0_1 = wall_h * 0.54f + 0.22f;
  const float wy1_1 = std::min(wall_h - 0.38f, wy0_1 + 1.42f);
  const float whw = 0.45f;
  const std::array<float, 3> w_cols{-(width * 0.305f), 0.0f, width * 0.305f};

  obox(-hw, brick_accent ? 0.62f : 0.56f, -0.18f, hw, wy0_0, 0.0f, kWallPlasterFine, plaster_u, 0.85f);
  obox(-hw, wy1_0, -0.18f, hw, wy0_1, 0.0f, kWallPlasterFine, plaster_u, 0.85f);
  obox(-hw, wy1_1, -0.18f, hw, wall_h, 0.0f, kWallPlasterFine, plaster_u, 0.78f);
  // Crisp architectural mid-story stringcourse cornice & alternating sandstone/brick corner quoins
  obox(-hw - 0.04f, wall_h * 0.495f, -depth - 0.02f, hw + 0.04f, wall_h * 0.495f + 0.115f, 0.058f,
       brick_accent ? kTerracottaRoof : kConcreteFacade, brick_accent ? 0.42f : 0.62f, 0.84f);
  if (brick_accent) {
    for (int q = 0; q < 6; ++q) {
      const float qy0 = 0.76f + static_cast<float>(q) * ((wall_h - 1.10f) / 6.0f);
      const float qw = (q % 2 == 0) ? 0.26f : 0.16f;
      obox(-hw - 0.022f, qy0, -0.02f, -hw + qw, qy0 + 0.24f, 0.028f, kTerracottaRoof, 0.42f, 0.82f);
      obox(hw - qw, qy0, -0.02f, hw + 0.022f, qy0 + 0.24f, 0.028f, kTerracottaRoof, 0.42f, 0.82f);
    }
  }

  for (int fl = 0; fl < 2; ++fl) {
    const float wy0 = (fl == 0) ? wy0_0 : wy0_1;
    const float wy1 = (fl == 0) ? wy1_0 : wy1_1;
    float cur_r = -hw;
    for (int ci = 0; ci < 3; ++ci) {
      const float wl = w_cols[static_cast<size_t>(ci)] - whw;
      const float wr = w_cols[static_cast<size_t>(ci)] + whw;
      obox(cur_r, wy0, -0.18f, wl, wy1, 0.0f, kWallPlasterFine, plaster_u, 0.85f);
      cur_r = wr;
    }
    obox(cur_r, wy0, -0.18f, hw, wy1, 0.0f, kWallPlasterFine, plaster_u, 0.85f);
  }

  // Deep recessed German casement windows, sloped stone sills, brick/stone lintels & lush geranium boxes
  const uint8_t shut_mat = (seed % 3u == 0u) ? kClinicWoodTrim : kDarkAnodizedMetal;
  const float shut_u = (seed % 3u == 0u) ? 0.36f : 0.24f;
  for (int fl = 0; fl < 2; ++fl) {
    const float wy0 = (fl == 0) ? wy0_0 : wy0_1;
    const float wy1 = (fl == 0) ? wy1_0 : wy1_1;
    const float wy_tr = wy0 + (wy1 - wy0) * 0.67f;
    for (int ci = 0; ci < 3; ++ci) {
      const float wc = w_cols[static_cast<size_t>(ci)];
      const float win_u = 2.05f + 0.90f * ext_rand(s);
      // Recessed double-glazed glass pane (`f = -0.145 m`) with unique per-window interior depth & curtain drape
      b.add_quad(pt(wc - whw + 0.03f, wy0 + 0.03f, -0.145f), pt(wc + whw - 0.03f, wy0 + 0.03f, -0.145f),
                 pt(wc + whw - 0.03f, wy1 - 0.03f, -0.145f), pt(wc - whw + 0.03f, wy1 - 0.03f, -0.145f),
                 kFacadeWindowGlass, win_u, 1.0f, 0.84f * aerial_ao);
      // Slim architectural dark charcoal perimeter casement frame, center mullion & upper transom
      obox(wc - whw, wy0, -0.155f, wc + whw, wy0 + 0.048f, -0.105f, kDarkAnodizedMetal, 0.24f, 0.80f);
      obox(wc - whw, wy1 - 0.048f, -0.155f, wc + whw, wy1, -0.105f, kDarkAnodizedMetal, 0.24f, 0.78f);
      obox(wc - whw, wy0 + 0.048f, -0.155f, wc - whw + 0.048f, wy1 - 0.048f, -0.105f, kDarkAnodizedMetal, 0.24f, 0.80f);
      obox(wc + whw - 0.048f, wy0 + 0.048f, -0.155f, wc + whw, wy1 - 0.048f, -0.105f, kDarkAnodizedMetal, 0.24f, 0.80f);
      obox(wc - 0.017f, wy0 + 0.045f, -0.142f, wc + 0.017f, wy1 - 0.045f, -0.100f, kDarkAnodizedMetal, 0.26f, 0.82f);
      obox(wc - whw + 0.045f, wy_tr - 0.014f, -0.142f, wc + whw - 0.045f, wy_tr + 0.014f, -0.100f, kDarkAnodizedMetal, 0.26f, 0.82f);

      // Projected limestone/zinc windowsill + crisp soldier-brick or dressed-stone lintel header
      obox(wc - whw - 0.05f, wy0 - 0.058f, -0.15f, wc + whw + 0.05f, wy0, 0.088f, kConcreteFacade, 0.62f, 0.84f);
      obox(wc - whw - 0.055f, wy1, -0.02f, wc + whw + 0.055f, wy1 + 0.095f, 0.038f,
           brick_accent ? kTerracottaRoof : kConcreteFacade, brick_accent ? 0.42f : 0.66f, 0.84f);

      // Optional traditional German side shutters with crisp 3D horizontal louver slats
      if (add_shutters) {
        obox(wc - whw - 0.25f, wy0 + 0.02f, 0.004f, wc - whw - 0.01f, wy1 - 0.02f, 0.036f, shut_mat, shut_u, 0.82f);
        obox(wc + whw + 0.01f, wy0 + 0.02f, 0.004f, wc + whw + 0.25f, wy1 - 0.02f, 0.036f, shut_mat, shut_u, 0.82f);
        for (float ly = wy0 + 0.14f; ly < wy1 - 0.10f; ly += 0.16f) {
          obox(wc - whw - 0.22f, ly, 0.034f, wc - whw - 0.04f, ly + 0.024f, 0.046f, kDarkAnodizedMetal, 0.24f, 0.70f);
          obox(wc + whw + 0.04f, ly, 0.034f, wc + whw + 0.22f, ly + 0.024f, 0.046f, kDarkAnodizedMetal, 0.24f, 0.70f);
        }
      }

      // Lush overflowing terracotta windowsill flower boxes with folded green foliage & crimson/coral geraniums
      const bool has_box = (fl == 1) || ((seed + static_cast<uint32_t>(ci)) % 3u == 0u);
      if (has_box) {
        obox(wc - 0.36f, wy0 + 0.002f, -0.03f, wc + 0.36f, wy0 + 0.155f, 0.16f, kTerracottaRoof, 0.52f, 0.84f);
        obox(wc - 0.37f, wy0 + 0.135f, -0.04f, wc + 0.37f, wy0 + 0.162f, 0.17f, kTerracottaRoof, 0.58f, 0.88f);
        const float bloom_base = (ci % 2 == 0) ? 2.15f : 2.52f;
        for (int g = 0; g < 22; ++g) {
          const float gr = wc - 0.35f + static_cast<float>(g) * 0.033f + (ext_rand(s) - 0.5f) * 0.04f;
          const float gy = wy0 + 0.155f + 0.155f * ext_rand(s);
          const float gf = 0.05f + 0.16f * ext_rand(s);
          const float hs = 0.044f + 0.022f * ext_rand(s);
          const bool is_flower = (g % 3 == 0 && gy > wy0 + 0.205f);
          const bool is_lit_leaf = (!is_flower && (g % 2 == 0));
          const uint8_t fm = is_flower ? kBotanicalLeaf : (is_lit_leaf ? kBirchFoliage : kBotanicalLeaf);
          const float fu = is_flower ? (bloom_base + 0.28f * ext_rand(s)) : (is_lit_leaf ? 0.50f : 0.24f);
          const F3 lpos = pt(gr, gy, gf);
          const F3 lfwd{fwd_x * 0.72f + rx * ((ext_rand(s) - 0.5f) * 0.55f), (ext_rand(s) - 0.25f) * 0.55f,
                        fwd_z * 0.72f + rz * ((ext_rand(s) - 0.5f) * 0.55f)};
          const F3 lside{rx, 0.0f, rz};
          b.add_folded_leaf(lpos, lfwd, lside, {0.0f, 1.0f, 0.0f}, hs * 1.15f, hs * 0.90f,
                            hs * 0.25f, hs * 0.18f, fm, fu, (is_flower ? 0.90f : 0.78f) * aerial_ao);
        }
      }
    }
  }

  // Pitched interlocking terracotta / anthracite roof slopes with generous eaves overhang
  b.add_quad(pt(-hw - ov_r, y_eave, ov_f), pt(hw + ov_r, y_eave, ov_f),
             pt(hw + ov_r, y_ridge, f_mid), pt(-hw - ov_r, y_ridge, f_mid), kTerracottaRoof, roof_u, 2.0f, 0.90f * aerial_ao);
  b.add_quad(pt(hw + ov_r, y_eave, -depth - ov_f), pt(-hw - ov_r, y_eave, -depth - ov_f),
             pt(-hw - ov_r, y_ridge, f_mid), pt(hw + ov_r, y_ridge, f_mid), kTerracottaRoof, roof_u, 2.0f, 0.84f * aerial_ao);
  // 3D Sculpted Front Eave Pan-Tile Lip Course (`Traufziegel`) giving authentic scalloped terracotta silhouette!
  const int n_eave_tiles = std::max(14, static_cast<int>(std::round((width + 2.0f * ov_r) / 0.28f)));
  const float e_step = (width + 2.0f * ov_r) / static_cast<float>(n_eave_tiles);
  const float cap_u = (roof_u > 4.0f) ? 4.85f : 0.58f;
  for (int et = 0; et < n_eave_tiles; ++et) {
    const float er0 = -hw - ov_r + static_cast<float>(et) * e_step + 0.014f;
    const float er1 = er0 + e_step * 0.72f;
    obox(er0, y_eave - 0.018f, ov_f - 0.12f, er1, y_eave + 0.045f, ov_f + 0.032f, kTerracottaRoof, cap_u, 0.88f);
  }
  // Shaded timber eaves soffit casting a real shadow onto upper facade + exposed rafter tails + zinc gutter
  obox(-hw - ov_r, y_eave - 0.06f, 0.0f, hw + ov_r, y_eave + 0.01f, ov_f - 0.02f, kClinicWoodTrim, 0.32f, 0.54f);
  for (float rr = -hw - 0.16f; rr <= hw + 0.18f; rr += 0.76f) {
    obox(rr - 0.032f, y_eave - 0.11f, 0.02f, rr + 0.032f, y_eave - 0.03f, ov_f - 0.03f, kClinicWoodTrim, 0.34f, 0.62f);
  }
  obox(-hw - ov_r, y_eave - 0.09f, ov_f - 0.01f, hw + ov_r, y_eave + 0.02f, ov_f + 0.08f, kDarkAnodizedMetal, 0.30f, 0.80f);

  // Vertical matte zinc rain downspout (`Fallrohr`) hugging right facade corner with eave elbow
  const float dp_r = hw - 0.12f;
  b.add_cylinder(pt(dp_r, 0.08f, 0.055f), pt(dp_r, y_eave - 0.16f, 0.055f), 0.038f, 0.038f, 6, kDarkAnodizedMetal, 0.32f, 0.82f * aerial_ao);
  b.add_cylinder(pt(dp_r, y_eave - 0.16f, 0.055f), pt(dp_r, y_eave - 0.05f, ov_f + 0.03f), 0.038f, 0.038f, 6, kDarkAnodizedMetal, 0.32f, 0.82f * aerial_ao);

  // Segmented 3D rounded terracotta / anthracite ridge cap tiles (`Firstziegel`) along roof crest
  const int n_rcap = std::max(8, static_cast<int>(std::round((width + 2.0f * ov_r) / 0.38f)));
  const float r_step = (width + 2.0f * ov_r) / static_cast<float>(n_rcap);
  for (int rc = 0; rc < n_rcap; ++rc) {
    const float rr0 = -hw - ov_r + static_cast<float>(rc) * r_step;
    const float rr1 = rr0 + r_step * 0.94f;
    obox(rr0, y_ridge - 0.04f, f_mid - 0.13f, rr1, y_ridge + 0.11f, f_mid + 0.13f,
         kTerracottaRoof, cap_u, 0.90f);
  }

  // Modern German rooftop Velux skylight (`Dachfenster`) or dark photovoltaic array on non-dormer slopes
  if (!add_dormer && ((seed % 3u) != 0u)) {
    const float sf0 = 0.24f, sf1 = 0.72f;
    const float fy_lo = y_eave + (y_ridge - y_eave) * sf0;
    const float fy_hi = y_eave + (y_ridge - y_eave) * sf1;
    const float ff_lo = ov_f + (f_mid - ov_f) * sf0 + 0.055f;
    const float ff_hi = ov_f + (f_mid - ov_f) * sf1 + 0.055f;
    const float pw = (seed % 2u == 0u) ? (hw * 0.56f) : 0.44f;
    const float pc = (seed % 2u == 0u) ? (-hw * 0.10f) : 0.0f;
    b.add_quad(pt(pc - pw - 0.05f, fy_lo - 0.03f, ff_lo - 0.01f), pt(pc + pw + 0.05f, fy_lo - 0.03f, ff_lo - 0.01f),
               pt(pc + pw + 0.05f, fy_hi + 0.03f, ff_hi - 0.01f), pt(pc - pw - 0.05f, fy_hi + 0.03f, ff_hi - 0.01f),
               kDarkAnodizedMetal, 0.26f, 1.0f, 0.78f * aerial_ao);
    b.add_quad(pt(pc - pw, fy_lo, ff_lo), pt(pc + pw, fy_lo, ff_lo),
               pt(pc + pw, fy_hi, ff_hi), pt(pc - pw, fy_hi, ff_hi),
               kFacadeWindowGlass, 2.35f, 1.0f, 0.84f * aerial_ao);
  }

  // Gable wall triangles + dark timber gable verge bargeboards (`Ortgang`)
  b.add_tri(pt(-hw, wall_h, -depth), pt(-hw, wall_h, 0.0f), pt(-hw, y_ridge, f_mid),
            kWallPlasterFine, {plaster_u, 0.0f}, {plaster_u, 0.0f}, {plaster_u, 1.0f}, 0.90f);
  b.add_tri(pt(hw, wall_h, 0.0f), pt(hw, wall_h, -depth), pt(hw, y_ridge, f_mid),
            kWallPlasterFine, {plaster_u, 0.0f}, {plaster_u, 0.0f}, {plaster_u, 1.0f}, 0.90f);
  for (float sg : {-1.0f, 1.0f}) {
    const float gx = sg * (hw + ov_r);
    b.add_cylinder(pt(gx, y_eave, ov_f), pt(gx, y_ridge + 0.02f, f_mid), 0.065f, 0.065f, 4, kDarkAnodizedMetal, 0.26f, 0.80f);
    b.add_cylinder(pt(gx, y_eave, -depth - ov_f), pt(gx, y_ridge + 0.02f, f_mid), 0.065f, 0.065f, 4, kDarkAnodizedMetal, 0.26f, 0.78f);
  }

  // Optional German pitched attic dormer (`Gaube`) breaking uniform roof planes naturally
  if (add_dormer) {
    const float dr = ((seed % 2u) == 0u) ? 0.0f : (hw * 0.24f);
    const float dw = 0.64f, dy0 = wall_h + roof_h * 0.14f, dy1 = dy0 + 1.04f;
    const float df_back = f_mid * 0.85f, df_front = -0.34f;
    obox(dr - dw, dy0, df_back, dr + dw, dy1, df_front, kWallPlasterFine, plaster_u, 0.90f);
    b.add_quad(pt(dr - 0.36f, dy0 + 0.16f, df_front + 0.015f), pt(dr + 0.36f, dy0 + 0.16f, df_front + 0.015f),
               pt(dr + 0.36f, dy1 - 0.14f, df_front + 0.015f), pt(dr - 0.36f, dy1 - 0.14f, df_front + 0.015f),
               kFacadeWindowGlass, 2.08f + 0.82f * ext_rand(s), 1.0f, 0.86f);
    obox(dr - 0.38f, dy0 + 0.14f, df_front, dr + 0.38f, dy0 + 0.18f, df_front + 0.05f, kDarkAnodizedMetal, 0.24f, 0.82f);
    obox(dr - 0.016f, dy0 + 0.16f, df_front + 0.005f, dr + 0.016f, dy1 - 0.14f, df_front + 0.04f, kDarkAnodizedMetal, 0.24f, 0.84f);
    // Miniature pitched dormer roof + ridge (outward/upward winding)
    const float dry = dy1 + 0.42f;
    b.add_quad(pt(dr - dw - 0.16f, dy1 - 0.04f, df_front + 0.16f), pt(dr, dry, df_front + 0.16f),
               pt(dr, dry, df_back), pt(dr - dw - 0.16f, dy1 - 0.04f, df_back), kTerracottaRoof, roof_u, 1.5f, 0.92f);
    b.add_quad(pt(dr + dw + 0.16f, dy1 - 0.04f, df_back), pt(dr, dry, df_back),
               pt(dr, dry, df_front + 0.16f), pt(dr + dw + 0.16f, dy1 - 0.04f, df_front + 0.16f), kTerracottaRoof, roof_u, 1.5f, 0.90f);
    b.add_tri(pt(dr - dw, dy1, df_front), pt(dr + dw, dy1, df_front), pt(dr, dry, df_front),
              kWallPlasterFine, {plaster_u, 0.0f}, {plaster_u, 0.0f}, {plaster_u, 1.0f}, 0.90f);
  }

  // Authentic weathered brick/slate chimney stack with dark lead flashing apron & twin terracotta flue pots
  if (add_chimney) {
    const float cr = hw * 0.34f;
    const float cy_base = wall_h + roof_h * 0.56f;
    // Stepped dark lead/zinc flashing collar seated onto roof pitch
    obox(cr - 0.07f, cy_base - 0.08f, f_mid - 0.35f, cr + 0.65f, cy_base + 0.24f, f_mid + 0.35f,
         kDarkAnodizedMetal, 0.28f, 0.78f);
    // Textured weathered brick/mineral chimney stack
    const uint8_t ch_mat = ((seed % 2u) == 0u) ? kTerracottaRoof : kConcreteFacade;
    const float ch_u = ((seed % 2u) == 0u) ? 0.44f : 0.36f;
    obox(cr, cy_base + 0.12f, f_mid - 0.29f, cr + 0.58f, y_ridge + 0.78f, f_mid + 0.29f, ch_mat, ch_u, 0.88f);
    // Overhanging stone/zinc chimney crown slab & twin clay flue pots
    obox(cr - 0.05f, y_ridge + 0.78f, f_mid - 0.34f, cr + 0.63f, y_ridge + 0.87f, f_mid + 0.34f,
         kDarkAnodizedMetal, 0.28f, 0.86f);
    b.add_cylinder(pt(cr + 0.17f, y_ridge + 0.87f, f_mid), pt(cr + 0.17f, y_ridge + 1.08f, f_mid),
                   0.082f, 0.072f, 8, kTerracottaRoof, 0.50f, 0.90f);
    b.add_cylinder(pt(cr + 0.41f, y_ridge + 0.87f, f_mid), pt(cr + 0.41f, y_ridge + 1.08f, f_mid),
                   0.082f, 0.072f, 8, kTerracottaRoof, 0.50f, 0.90f);
  }

  // Lush organic front garden privet hedgerow along building plinth (shaded core + dense ruffled leaf clusters!)
  for (int hg = 0; hg < 4; ++hg) {
    const float hr0 = -hw + 0.16f + static_cast<float>(hg) * ((width - 0.32f) * 0.25f);
    const float hr1 = hr0 + (width - 0.32f) * 0.235f;
    const float hh = 0.72f + 0.26f * ext_rand(s);
    // Slightly inset deep shaded hedge interior core so zero gaps show through to wall base
    obox(hr0 + 0.04f, 0.0f, 0.16f, hr1 - 0.04f, hh - 0.08f, 0.72f, kBotanicalLeaf, 0.10f, 0.52f);
    for (int hl = 0; hl < 32; ++hl) {
      const float lr = hr0 - 0.04f + (hr1 - hr0 + 0.08f) * ext_rand(s);
      const float ly = 0.10f + (hh + 0.06f) * ext_rand(s);
      const float lf = (ly > hh - 0.16f) ? (0.14f + 0.66f * ext_rand(s)) : (0.64f + 0.20f * ext_rand(s));
      const float lsz = 0.085f + 0.045f * ext_rand(s);
      const bool top_sun = (ly > hh * 0.68f && (hl % 3 != 0));
      const float yaw = ext_rand(s) * 6.2831853f, pit = (ext_rand(s) - 0.35f) * 1.1f;
      const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pit), sp = std::sin(pit);
      b.add_folded_leaf(pt(lr, ly, lf), {cy * cp, sp, sy * cp}, {0.0f - sy, 0.0f, cy},
                        {(0.0f - cy) * sp, cp, (0.0f - sy) * sp}, lsz * 1.15f, lsz * 0.85f,
                        lsz * 0.24f, lsz * 0.20f, top_sun ? kBirchFoliage : kBotanicalLeaf,
                        top_sun ? (0.36f + 0.42f * ext_rand(s)) : (0.14f + 0.34f * ext_rand(s)),
                        top_sun ? 0.84f : 0.64f);
    }
  }
}

inline void build_courtyard_neighborhood(const ExtBuilder& b, float ground_y) {
  using namespace pt_env_mat;
  using namespace pt_apt_mat;
  // Wide Baunatal courtyard stone paving (`y = -3.20 m`) & lush park lawns covering primary + Twin Wing (`x <= 42 m`)
  b.add_quad({-28.0f, ground_y,  26.0f}, {44.0f, ground_y,  26.0f},
             { 44.0f, ground_y, -30.0f}, {-28.0f, ground_y, -30.0f}, kConcretePlaza, 36.0f, 28.0f, 0.92f);
  b.add_quad({-11.8f, ground_y + 0.015f,  11.8f}, {-2.2f, ground_y + 0.015f,  11.8f},
             { -2.2f, ground_y + 0.015f,  -5.5f}, {-11.8f, ground_y + 0.015f, -5.5f}, kBirchFoliage, 0.36f, 1.0f, 0.68f);
  b.add_quad({ -5.5f, ground_y + 0.015f,  -2.2f}, {25.5f, ground_y + 0.015f,  -2.2f},
             { 25.5f, ground_y + 0.015f, -11.8f}, { -5.5f, ground_y + 0.015f, -11.8f}, kBirchFoliage, 0.38f, 1.0f, 0.68f);
  b.add_quad({-18.8f, ground_y + 0.015f,  -5.2f}, {-5.4f, ground_y + 0.015f,  -5.2f},
             { -5.4f, ground_y + 0.015f, -17.6f}, {-18.8f, ground_y + 0.015f, -17.6f}, kBirchFoliage, 0.35f, 1.0f, 0.68f);
  b.add_quad({ 18.8f, ground_y + 0.015f,  12.0f}, {26.5f, ground_y + 0.015f,  12.0f},
             { 26.5f, ground_y + 0.015f,  -4.0f}, {18.8f, ground_y + 0.015f,  -4.0f}, kBirchFoliage, 0.34f, 1.0f, 0.68f);
  b.add_box(-2.22f, ground_y, -2.22f, -2.10f, ground_y + 0.09f, 11.80f, kConcreteFacade, 0.68f, 0.88f);
  b.add_box(-2.22f, ground_y, -2.22f, 25.50f, ground_y + 0.09f, -2.10f, kConcreteFacade, 0.68f, 0.88f);
  b.add_box(18.72f, ground_y, -2.22f, 18.84f, ground_y + 0.09f, 12.00f, kConcreteFacade, 0.68f, 0.88f);

  // Ground-floor building skirt strictly below `y = -0.04 m` supporting primary apartment + East Twin Wing
  b.add_box(0.02f, ground_y, 0.02f, 17.18f, -0.04f, 7.48f, kWallPlasterFine, 2.14f, 0.90f);
  b.add_box(-0.01f, ground_y, -0.01f, 17.21f, ground_y + 0.48f, 7.51f, kConcreteFacade, 0.56f, 0.82f);

  // Eighteen varied 2-story Baunatal German mineral-plaster & brick-trim townhouses
  // (foreground ring `aerial_ao = 1.0`, recessed mid-ground ring `aerial_ao = 0.86` for natural aerial depth).
  struct HouseSpec {
    float cx, cz, fx, fz, w, h, rh, plaster_u, roof_u, aerial_ao;
    bool ch, dorm, shut;
    uint32_t seed;
  };
  const std::array<HouseSpec, 18> houses{{
      // West row (visible through Living W1, Portrait 06 & Bedroom W2)
      {-13.6f,  -1.8f,  1.0f,    0.0f,    6.0f, 5.65f, 1.95f, 2.12f, 3.0f, 1.00f, true,  true,  false, 0xB101u},
      {-12.9f,   4.2f,  1.0f,    0.0f,    5.9f, 5.95f, 2.10f, 2.34f, 5.0f, 1.00f, true,  false, true,  0xB102u},
      {-13.7f,  10.2f,  1.0f,    0.0f,    6.0f, 5.60f, 1.90f, 2.72f, 3.0f, 1.00f, true,  true,  false, 0xB103u},
      // Continuous North streetscape (`x = -6.4 .. +24.8`, covering Living, Kitchen & Twin Wing North window!)
      { -6.4f, -13.3f,  0.0f,    1.0f,    6.1f, 5.60f, 1.95f, 2.52f, 3.0f, 1.00f, false, true,  true,  0xB201u},
      { -0.2f, -12.7f,  0.0f,    1.0f,    6.1f, 5.95f, 2.15f, 2.10f, 3.0f, 1.00f, true,  false, false, 0xB202u},
      {  6.0f, -13.5f,  0.0f,    1.0f,    6.0f, 5.70f, 2.00f, 2.36f, 5.0f, 1.00f, true,  true,  true,  0xB203u},
      { 12.2f, -12.8f,  0.0f,    1.0f,    6.1f, 6.00f, 2.15f, 2.76f, 3.0f, 1.00f, true,  false, false, 0xB204u},
      { 18.4f, -13.4f,  0.0f,    1.0f,    6.1f, 5.75f, 2.05f, 2.18f, 3.0f, 1.00f, true,  true,  true,  0xB205u},
      { 24.6f, -12.7f,  0.0f,    1.0f,    6.0f, 5.90f, 2.10f, 2.54f, 5.0f, 0.96f, false, false, false, 0xB206u},
      // East row (`x = 26.2..27.2`, framing Bathroom Shot 4 clerestory & East Twin Wing windows!)
      { 27.0f,  -1.2f, -1.0f,    0.0f,    6.0f, 5.85f, 2.10f, 2.32f, 5.0f, 0.96f, false, true,  false, 0xB301u},
      { 26.2f,   5.6f, -1.0f,    0.0f,    6.2f, 6.15f, 2.35f, 2.14f, 3.0f, 0.96f, true,  true,  true,  0xB302u},
      { 27.1f,  12.0f, -1.0f,    0.0f,    6.0f, 5.75f, 2.00f, 2.70f, 3.0f, 0.94f, true,  false, false, 0xB303u},
      // Recessed mid-ground NW courtyard streetscape closing diagonal West/North vistas (softened aerial perspective)
      {-13.1f, -17.0f,  0.0f,    1.0f,    7.0f, 6.10f, 2.10f, 2.56f, 3.0f, 0.86f, true,  true,  false, 0xB401u},
      {-19.3f, -14.8f,  0.7071f, 0.7071f, 6.8f, 6.20f, 2.15f, 2.12f, 5.0f, 0.84f, true,  false, true,  0xB402u},
      {-17.7f,  -8.2f,  1.0f,    0.0f,    6.4f, 5.95f, 2.05f, 2.38f, 3.0f, 0.86f, false, true,  false, 0xB403u},
      // Recessed mid-ground NE & Far-East corner closures for oblique Living & Twin Wing vistas
      { 29.8f,  -9.8f, -0.6200f, 0.7846f, 7.6f, 6.00f, 2.15f, 2.74f, 3.0f, 0.84f, true,  true,  false, 0xB501u},
      { 15.2f, -19.8f,  0.0f,    1.0f,    7.4f, 6.35f, 2.25f, 2.16f, 5.0f, 0.84f, true,  false, false, 0xB502u},
      {  2.8f, -19.6f,  0.0f,    1.0f,    7.4f, 6.25f, 2.20f, 2.50f, 3.0f, 0.84f, true,  true,  false, 0xB503u},
  }};
  for (const auto& h : houses) {
    add_townhouse(b, h.cx, ground_y, h.cz, h.fx, h.fz, h.w, h.h, 5.0f, h.rh,
                  h.plaster_u, h.roof_u, h.ch, h.dorm, h.shut, h.seed, h.aerial_ao);
  }

  // Courtyard low stone garden walls, oak privacy fences & layered understory courtyard shrubs
  // strictly outside the apartment + stairwell envelope (`z < -3.8`, `x < -3.6`, or `x > 20.0`).
  auto add_garden_shrub = [&](float sx, float sz, float rad, float h, uint32_t seed) {
    uint32_t s = seed;
    b.add_box(sx - rad * 0.55f, ground_y, sz - rad * 0.55f,
              sx + rad * 0.55f, ground_y + h * 0.65f, sz + rad * 0.55f,
              kBotanicalLeaf, 0.12f, 0.54f);
    for (int k = 0; k < 44; ++k) {
      const float a = ext_rand(s) * 6.2831853f;
      const float r = rad * (0.28f + 0.72f * std::sqrt(ext_rand(s)));
      const float ly = ground_y + 0.12f + h * ext_rand(s);
      const float lsz = 0.085f + 0.055f * ext_rand(s);
      const bool bloom = (ly > ground_y + h * 0.62f && (k % 7 == 0));
      const bool sunlit = (!bloom && ly > ground_y + h * 0.52f && (k % 2 == 0));
      const float yaw = a + (ext_rand(s) - 0.5f) * 1.1f;
      const float pit = (ext_rand(s) - 0.35f) * 1.1f;
      const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pit), sp = std::sin(pit);
      b.add_folded_leaf({sx + std::cos(a) * r, ly, sz + std::sin(a) * r},
                        {cy * cp, sp, sy * cp}, {0.0f - sy, 0.0f, cy},
                        {(0.0f - cy) * sp, cp, (0.0f - sy) * sp},
                        lsz * 1.15f, lsz * 0.82f, lsz * 0.24f, lsz * 0.18f,
                        bloom ? kBotanicalLeaf : (sunlit ? kBirchFoliage : kBotanicalLeaf),
                        bloom ? (2.25f + 0.45f * ext_rand(s)) : (sunlit ? (0.38f + 0.36f * ext_rand(s)) : (0.14f + 0.26f * ext_rand(s))),
                        bloom ? 0.88f : (sunlit ? 0.80f : 0.62f));
    }
  };
  add_garden_shrub(-6.6f,  1.2f, 0.85f, 1.35f, 0xD101u);
  add_garden_shrub(-7.2f,  6.2f, 0.92f, 1.48f, 0xD102u);
  add_garden_shrub(-2.2f, -8.2f, 0.95f, 1.50f, 0xD103u);
  add_garden_shrub( 3.6f, -8.6f, 0.88f, 1.42f, 0xD104u);
  add_garden_shrub( 9.0f, -8.4f, 0.94f, 1.55f, 0xD105u);
  add_garden_shrub(13.4f, -8.2f, 0.90f, 1.40f, 0xD106u);
  add_garden_shrub(21.4f,  0.8f, 0.86f, 1.38f, 0xD107u);
  add_garden_shrub(21.8f,  5.6f, 0.90f, 1.45f, 0xD108u);

  // Low courtyard sandstone garden walls & dark charcoal garden lamp bollards framing outdoor paths
  b.add_box(-9.8f, ground_y, -5.6f, -9.45f, ground_y + 0.72f, 8.8f, kConcreteFacade, 0.56f, 0.80f);
  b.add_box(-9.86f, ground_y + 0.72f, -5.65f, -9.39f, ground_y + 0.78f, 8.85f, kConcreteFacade, 0.66f, 0.84f);
  b.add_box(-4.8f, ground_y, -9.45f, 22.4f, ground_y + 0.68f, -9.12f, kConcreteFacade, 0.56f, 0.80f);
  b.add_box(-4.85f, ground_y + 0.68f, -9.50f, 22.45f, ground_y + 0.74f, -9.06f, kConcreteFacade, 0.66f, 0.84f);
  for (const std::array<float, 2>& lp : std::array<std::array<float, 2>, 4>{{{-3.4f, 2.2f}, {-3.4f, 5.8f}, {3.8f, -3.9f}, {13.6f, -3.9f}}}) {
    b.add_cylinder({lp[0], ground_y, lp[1]}, {lp[0], ground_y + 0.92f, lp[1]}, 0.058f, 0.052f, 8, kDarkAnodizedMetal, 0.28f, 0.82f, true);
    b.add_cylinder({lp[0], ground_y + 0.92f, lp[1]}, {lp[0], ground_y + 1.04f, lp[1]}, 0.050f, 0.050f, 8, kGlazedPorcelain, 0.90f, 0.88f, true);
    b.add_cylinder({lp[0], ground_y + 1.04f, lp[1]}, {lp[0], ground_y + 1.08f, lp[1]}, 0.068f, 0.042f, 8, kDarkAnodizedMetal, 0.28f, 0.84f, true);
  }
}

// 4. Rolling North-Hesse / Habichtswald Forested Hills & Aerial Perspective Horizon Ring
//    Sits strictly at `r = 36..64 m` (max elevation angle <= 15 deg so direct 38 deg sunbeams are 100% unobstructed!)
//    Eliminates bare overblown white horizon strips between Baunatal townhouses with natural woodland depth!
inline void build_hesse_hills_horizon(const ExtBuilder& b, float ground_y) {
  using namespace pt_env_mat;
  const float cx = 8.5f, cz = 2.0f;
  constexpr int kSegs = 44;
  constexpr float kTwoPi = 6.283185307179586f;
  uint32_t s = 0x4E55E1u;

  auto near_h = [](float ang) noexcept -> float {
    return 7.6f + 2.4f * std::sin(ang * 2.0f + 0.7f) +
           1.45f * std::cos(ang * 5.0f - 0.9f) + 0.65f * std::sin(ang * 9.0f + 1.3f);
  };
  auto far_h = [](float ang) noexcept -> float {
    return 11.4f + 3.6f * std::sin(ang * 2.0f - 0.5f) +
           1.85f * std::cos(ang * 4.0f + 1.1f) + 0.80f * std::sin(ang * 7.0f - 0.4f);
  };

  for (int i = 0; i < kSegs; ++i) {
    const float a0 = kTwoPi * static_cast<float>(i) / static_cast<float>(kSegs);
    const float a1 = kTwoPi * static_cast<float>(i + 1) / static_cast<float>(kSegs);
    const float c0 = std::cos(a0), s0 = std::sin(a0);
    const float c1 = std::cos(a1), s1 = std::sin(a1);

    // Near wooded Hessian hillside (`r = 39..41 m`, rich muted woodland olive-pine `ao < 0.70`)
    const float r_near_b = 39.0f, r_near_t = 42.5f;
    const float y_n0 = ground_y + near_h(a0);
    const float y_n1 = ground_y + near_h(a1);
    b.add_quad({cx + c0 * r_near_b, ground_y - 0.8f, cz + s0 * r_near_b},
               {cx + c1 * r_near_b, ground_y - 0.8f, cz + s1 * r_near_b},
               {cx + c1 * r_near_t, y_n1,            cz + s1 * r_near_t},
               {cx + c0 * r_near_t, y_n0,            cz + s0 * r_near_t},
               kBirchFoliage, 0.28f + 0.14f * std::sin(a0 * 3.0f), 1.0f, 0.62f);

    // Organic treeline billow canopy clusters softening the near forest ridge silhouette
    for (int cl = 0; cl < 4; ++cl) {
      const float af = a0 + (a1 - a0) * (static_cast<float>(cl) + 0.5f) * 0.25f;
      const float ca = std::cos(af), sa = std::sin(af);
      const float r_c = 41.2f + (ext_rand(s) - 0.5f) * 2.2f;
      const float y_c = ground_y + near_h(af) + 0.25f + 0.65f * ext_rand(s);
      const float rad = 1.65f + 1.10f * ext_rand(s);
      const F3 pos{cx + ca * r_c, y_c, cz + sa * r_c};
      const F3 tang{0.0f - sa, 0.0f, ca};
      const F3 in_n{0.0f - ca, 0.18f, 0.0f - sa};
      b.add_folded_leaf(pos, {0.0f, 1.0f, 0.0f}, tang, in_n, rad * 0.92f, rad * 1.18f,
                        rad * 0.24f, rad * 0.12f, kBirchFoliage,
                        0.26f + 0.34f * ext_rand(s), 0.62f + 0.07f * ext_rand(s));
    }

    // Far atmospheric aerial-perspective Hesse mountain ridge (`r = 58..64 m`, softened cool blue-stone haze)
    const float r_far_b = 58.0f, r_far_t = 63.0f;
    const float y_f0 = ground_y + far_h(a0);
    const float y_f1 = ground_y + far_h(a1);
    b.add_quad({cx + c0 * r_far_b, ground_y + 2.0f, cz + s0 * r_far_b},
               {cx + c1 * r_far_b, ground_y + 2.0f, cz + s1 * r_far_b},
               {cx + c1 * r_far_t, y_f1,            cz + s1 * r_far_t},
               {cx + c0 * r_far_t, y_f0,            cz + s0 * r_far_t},
               kConcreteFacade, 0.38f + 0.06f * std::cos(a0 * 2.0f), 1.0f, 0.62f);
  }
}

}  // namespace pt_apt_ext_detail

/// Appends the photorealistic Baunatal exterior balcony, fifteen dense sunlit summer birch,
/// linden & oak trees, eighteen detailed German neighborhood townhouses, courtyard shrubs,
/// and rolling North-Hesse forested hills outside Hannah's apartment + East Twin Wing.
inline void append_apartment_exterior_backdrop(
    float origin_x,
    float floor_y,
    float origin_z,
    std::vector<PtTriangle>& out) {
  out.reserve(out.size() + 280000u);
  const pt_apt_ext_detail::ExtBuilder builder{out, origin_x, floor_y, origin_z};
  constexpr float kCourtyardGroundRelY = -3.20f;
  pt_apt_ext_detail::build_west_balcony(builder);
  pt_apt_ext_detail::build_courtyard_trees(builder, kCourtyardGroundRelY);
  pt_apt_ext_detail::build_courtyard_neighborhood(builder, kCourtyardGroundRelY);
  pt_apt_ext_detail::build_hesse_hills_horizon(builder, kCourtyardGroundRelY);
}

}  // namespace bs::render
