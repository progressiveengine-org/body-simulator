// SPDX-License-Identifier: AGPL-3.0-only
/**
 * East Twin Guest & Dressing Suite Micro-Craft Props (`bs::scene::detail::guest_wardrobe`).
 *
 * Companion header to `apartment_twin_wing.h` adding strictly watertight (`open_edges == 0`),
 * outward-wound Scandinavian dressing & guest storytelling details inside the Twin South
 * Guest Suite (`x in [12.74..17.06], z in [4.56..7.36]`):
 *   1. Minimalist oiled-oak open clothing rack / garment stand (A-frame oak legs, brushed-brass
 *      hanging rail, lower slatted shoe shelf) holding 3 sculpted draped hangers with garments
 *      (white linen button-down shirt, soft sage knit cardigan, dark-indigo denim mini skirt)
 *      plus a neat pair of white sneakers on the slatted oak shoe shelf.
 *   2. Folded waffle-knit cashmere throw blanket draped across the foot of the guest daybed.
 *   3. Woven rattan storage basket holding rolled spare blankets beside the rack.
 *   4. Cozy oak guest nightstand with warm ceramic bedside lamp, stack of German design books,
 *      ceramic tea cup with tea meniscus, and framed minimalist architectural line-art prints.
 *   5. Sunlit corner Monstera/Ficus indoor potted greenery beside the courtyard Lichthof window.
 *
 * Strictly English ASCII only. Never uses unary `-` on 3D vectors.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "scene/apartment_botanical_props.h"
#include "scene/apartment_decor_details.h"
#include "scene/apartment_interior_microprops.h"

namespace bs::scene::detail::guest_wardrobe {

inline float smoothstep_gw(float e0, float e1, float x) noexcept {
  const float t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/// Watertight two-sided drape grid helper with upward `cross(dv, du)` outward top normal.
template <typename EvalFn>
inline void add_drape_shell_gw(ApartmentMeshBuilder& mb, int nu, int nv, EvalFn&& eval_top_thick,
                               uint8_t mat_id, float u_tag, uint8_t ao) {
  const int w = nu + 1, h = nv + 1;
  std::vector<F3> pt(static_cast<size_t>(w * h)), pb(static_cast<size_t>(w * h));
  std::vector<float> thk(static_cast<size_t>(w * h));
  for (int iv = 0; iv <= nv; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(nv);
    for (int iu = 0; iu <= nu; ++iu) {
      const auto [pos, tk] = eval_top_thick(static_cast<float>(iu) / static_cast<float>(nu), v);
      const size_t idx = static_cast<size_t>(iv * w + iu);
      pt[idx] = pos;
      thk[idx] = std::max(0.004f, tk);
    }
  }
  for (int iv = 0; iv <= nv; ++iv) {
    for (int iu = 0; iu <= nu; ++iu) {
      const size_t idx = static_cast<size_t>(iv * w + iu);
      const F3 du = sub3(pt[static_cast<size_t>(iv * w + std::min(nu, iu + 1))],
                         pt[static_cast<size_t>(iv * w + std::max(0, iu - 1))]);
      const F3 dv = sub3(pt[static_cast<size_t>(std::min(nv, iv + 1) * w + iu)],
                         pt[static_cast<size_t>(std::max(0, iv - 1) * w + iu)]);
      pb[idx] = sub3(pt[idx], mul3(norm3(cross3(dv, du), {0.0f, 1.0f, 0.0f}), thk[idx]));
    }
  }
  const uint8_t ao_bot = static_cast<uint8_t>(ao > 14u ? ao - 14u : ao);
  auto emit_side = [&](const std::vector<F3>& p, bool du_x_dv, uint8_t cur_ao) {
    const size_t vb = mb.mesh.positions.size() / 3u;
    const size_t tb = mb.mesh.indices.size() / 3u;
    std::vector<uint32_t> g(static_cast<size_t>(w * h));
    for (int iv = 0; iv < h; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(h - 1);
      for (int iu = 0; iu < w; ++iu) {
        const size_t idx = static_cast<size_t>(iv * w + iu);
        g[idx] = mb.push_vertex(p[idx], {0.0f, 1.0f, 0.0f}, mat_id, {u_tag, v}, cur_ao);
      }
    }
    for (int iv = 0; iv + 1 < h; ++iv) {
      for (int iu = 0; iu + 1 < w; ++iu) {
        const uint32_t a = g[static_cast<size_t>(iv * w + iu)];
        const uint32_t b = g[static_cast<size_t>(iv * w + iu + 1)];
        const uint32_t c = g[static_cast<size_t>((iv + 1) * w + iu + 1)];
        const uint32_t d = g[static_cast<size_t>((iv + 1) * w + iu)];
        if (du_x_dv) { mb.push_tri_idx(a, b, c); mb.push_tri_idx(a, c, d); }
        else         { mb.push_tri_idx(a, d, c); mb.push_tri_idx(a, c, b); }
      }
    }
    mb.recompute_smooth_normals(vb, tb);
  };
  emit_side(pt, false, ao);
  emit_side(pb, true, ao_bot);
  auto edge_q = [&](size_t i0, size_t i1, float v_uv, bool rev) {
    if (rev) mb.add_flat_quad(pt[i0], pt[i1], pb[i1], pb[i0], mat_id, u_tag, v_uv, ao);
    else     mb.add_flat_quad(pt[i0], pb[i0], pb[i1], pt[i1], mat_id, u_tag, v_uv, ao);
  };
  for (int iu = 0; iu + 1 < w; ++iu) {
    const size_t b0 = static_cast<size_t>(iu), t0 = static_cast<size_t>((h - 1) * w + iu);
    edge_q(b0, b0 + 1u, 0.0f, true);
    edge_q(t0, t0 + 1u, 1.0f, false);
  }
  for (int iv = 0; iv + 1 < h; ++iv) {
    const size_t l0 = static_cast<size_t>(iv * w), l1 = static_cast<size_t>((iv + 1) * w);
    edge_q(l0, l1, 0.5f, false);
    edge_q(l0 + static_cast<size_t>(w - 1), l1 + static_cast<size_t>(w - 1), 0.5f, true);
  }
}

// ============================================================================
// 1. Minimalist Oiled-Oak Open Clothing Rack & White Sneakers Pair
// ============================================================================

/// Sculpted low-top white sneaker seated flush at `(ox, base_y, oz)` pointing `+X`,
/// rotated by `yaw_rad` around +Y. Strictly watertight with cupsole, rounded toe box,
/// ankle collar, tongue & 4 clean laces.
inline void append_guest_white_sneaker(ApartmentMeshBuilder& mb,
                                       float ox, float base_y, float oz,
                                       float yaw_rad) {
  using namespace apartment_mat;
  const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  const F3 rx{cy, 0.0f, -sy}, uy{0.0f, 1.0f, 0.0f}, fz{sy, 0.0f, cy};
  const F3 o{ox, base_y, oz};
  auto ob = [&](float x0, float y0, float z0, float x1, float y1, float z1,
                uint8_t mat, float u, uint8_t ao) {
    mb.add_oriented_box(o, rx, uy, fz, x0, y0, z0, x1, y1, z1, mat, u, ao);
  };

  // Sculpted white vulcanized rubber cupsole + grounded dark rubber tread pad.
  ob(-0.116f, 0.000f, -0.044f, 0.116f, 0.024f, 0.044f, kGlazedPorcelain, 0.84f, 228u);
  ob(-0.108f, 0.020f, -0.041f, 0.112f, 0.031f, 0.041f, kGlazedPorcelain, 0.88f, 236u);
  ob(-0.108f, 0.000f, -0.039f, 0.108f, 0.005f, 0.039f, kPebbledGymVinyl, 0.34f, 214u);

  // Crisp white canvas/leather sneaker upper (heel counter, waist, rounded vamp & toe).
  ob(-0.104f, 0.030f, -0.037f, 0.040f, 0.070f, 0.037f, kLinenFabric, 0.90f, 234u);
  ob(-0.082f, 0.068f, -0.033f, 0.046f, 0.096f, 0.033f, kLinenFabric, 0.92f, 240u);
  ob(0.036f, 0.030f, -0.036f, 0.108f, 0.056f, 0.036f, kLinenFabric, 0.92f, 240u);
  ob(0.088f, 0.028f, -0.031f, 0.114f, 0.046f, 0.031f, kLinenFabric, 0.94f, 242u);
  // Rounded padded heel tab & tongue protruding neatly above the collar.
  ob(-0.106f, 0.070f, -0.024f, -0.082f, 0.102f, 0.024f, kLinenFabric, 0.90f, 236u);
  ob(0.036f, 0.074f, -0.020f, 0.076f, 0.104f, 0.020f, kLinenFabric, 0.95f, 244u);
  // Recessed charcoal inner ankle lining visible from above.
  ob(-0.078f, 0.096f, -0.024f, 0.036f, 0.100f, 0.024f, kPebbledGymVinyl, 0.32f, 200u);
  // Four crisp white flat shoelaces crisscrossing the vamp.
  for (int i = 0; i < 4; ++i) {
    const float lx = 0.044f + static_cast<float>(i) * 0.015f;
    const float ly = 0.093f - static_cast<float>(i) * 0.007f;
    ob(lx, ly, -0.022f, lx + 0.006f, ly + 0.006f, 0.022f, kGlazedPorcelain, 0.94f, 248u);
  }
  // Subtle tonal heel pull-loop tab.
  ob(-0.110f, 0.082f, -0.010f, -0.105f, 0.106f, 0.010f, kLinenFabric, 0.88f, 238u);
}

/// Minimalist oiled-oak open clothing rack / garment stand centered at `(cx, fy, cz)`
/// oriented lengthwise along X (`x = cx - 0.45..cx + 0.45, z = cz - 0.22..cz + 0.22`).
/// Holds 3 sculpted draped hangers with hanging garments (white linen button-down shirt,
/// soft sage knit cardigan, dark-indigo denim mini skirt) + neat pair of white sneakers.
inline void append_guest_garment_rack(ApartmentMeshBuilder& mb,
                                      float cx, float fy, float cz) {
  using namespace apartment_mat;
  const float y_rail = fy + 1.65f;
  const float hx_end = 0.405f;

  // 1. A-frame oiled-oak legs at West & East ends with charcoal floor glides & cross rails.
  for (float sx : {-1.0f, 1.0f}) {
    const float ex = cx + sx * hx_end;
    for (float sz : {-1.0f, 1.0f}) {
      const float x_bot = ex + sx * 0.025f;
      const float z_bot = cz + sz * 0.205f;
      const float z_top = cz + sz * 0.022f;
      mb.add_tapered_tube_path({{x_bot, fy + 0.016f, z_bot},
                                {ex + sx * 0.006f, fy + 0.72f, cz + sz * 0.112f},
                                {ex, y_rail + 0.008f, z_top}},
                               {0.019f, 0.0165f, 0.014f}, 10, kTurnedOakWood, 0.24f, 230u);
      mb.add_vertical_frustum(x_bot, z_bot, fy, fy + 0.022f, 0.021f, 0.019f, 10,
                              kDarkAnodizedMetal, 0.28f, 212u);
      mb.add_vertical_frustum(ex, z_top, y_rail - 0.028f, y_rail + 0.024f, 0.017f, 0.016f, 10,
                              kBrushedChromeBrass, 0.24f, 244u);
    }
    mb.add_tube_path({{ex + sx * 0.012f, fy + 0.24f, cz - 0.148f},
                      {ex + sx * 0.012f, fy + 0.24f, cz + 0.148f}},
                     0.012f, 8, kTurnedOakWood, 0.28f, 226u);
  }
  // Longitudinal oak side support rails beneath the lower slatted shoe shelf.
  for (float sz : {-1.0f, 1.0f}) {
    mb.add_tube_path({{cx - hx_end + 0.01f, fy + 0.265f, cz + sz * 0.148f},
                      {cx + hx_end - 0.01f, fy + 0.265f, cz + sz * 0.148f}},
                     0.012f, 8, kTurnedOakWood, 0.26f, 228u);
  }

  // 2. Five beveled oiled-oak slats forming the lower shoe shelf (`y = fy + 0.266..0.282`).
  for (int i = 0; i < 5; ++i) {
    const float lz = cz - 0.156f + static_cast<float>(i) * 0.078f;
    mb.add_rounded_box(cx - 0.365f, fy + 0.266f, lz - 0.027f,
                       cx + 0.365f, fy + 0.282f, lz + 0.027f,
                       0.006f, 0.003f, 2, kTurnedOakWood,
                       0.24f + 0.03f * static_cast<float>(i % 2), 234u);
  }

  // 3. Brushed-brass hanging rail with satin end ferrules & domed finials.
  mb.add_tube_path({{cx - 0.455f, y_rail, cz}, {cx + 0.455f, y_rail, cz}},
                   0.015f, 12, kBrushedChromeBrass, 0.24f, 246u);
  for (float sx : {-1.0f, 1.0f}) {
    mb.add_ellipsoid({cx + sx * 0.458f, y_rail, cz}, 0.022f, 0.022f, 0.022f, 6, 12,
                     kBrushedChromeBrass, 0.24f, 248u);
  }
  mb.add_lathe_oriented({cx - 0.085f, y_rail, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.020f, 0.020f}, {0.014f, 0.020f, 0.020f}, {0.014f, 0.0f, 0.0f}},
                        14, kBrushedChromeBrass, 0.24f, 246u);

  // 4. Three sculpted wooden hangers with brass hooks along the rail.
  const std::array<float, 3> hxs{{cx - 0.19f, cx + 0.03f, cx + 0.25f}};
  for (float hx : hxs) {
    mb.add_tube_path({{hx, y_rail - 0.068f, cz},
                      {hx, y_rail + 0.022f, cz},
                      {hx, y_rail + 0.076f, cz + 0.018f},
                      {hx, y_rail + 0.088f, cz},
                      {hx, y_rail + 0.068f, cz - 0.022f},
                      {hx, y_rail + 0.026f, cz - 0.024f}},
                     0.0055f, 8, kBrushedChromeBrass, 0.24f, 244u);
    mb.add_tapered_tube_path({{hx, y_rail - 0.132f, cz - 0.215f},
                              {hx, y_rail - 0.070f, cz - 0.090f},
                              {hx, y_rail - 0.062f, cz},
                              {hx, y_rail - 0.070f, cz + 0.090f},
                              {hx, y_rail - 0.132f, cz + 0.215f}},
                             {0.008f, 0.010f, 0.011f, 0.010f, 0.008f}, 8, kTurnedOakWood, 0.58f, 232u);
    mb.add_tube_path({{hx, y_rail - 0.195f, cz - 0.198f}, {hx, y_rail - 0.195f, cz + 0.198f}},
                     0.007f, 8, kTurnedOakWood, 0.54f, 228u);
    for (float sz : {-1.0f, 1.0f}) {
      mb.add_tube_path({{hx, y_rail - 0.195f, cz + sz * 0.170f}, {hx, y_rail - 0.125f, cz + sz * 0.170f}},
                       0.007f, 8, kTurnedOakWood, 0.54f, 228u);
    }
  }

  // 5. Garment 1 (West hanger): White Linen Button-Down Shirt (full 360-deg closed draped shell).
  const float hx0 = hxs[0];
  add_drape_shell_gw(mb, 14, 14, [&](float u, float v) -> std::pair<F3, float> {
    const float ang = (u - 0.5f) * kTwoPi;
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float hw_z = (0.166f + 0.022f * (1.0f - v)) *
                       (1.0f - 0.10f * smoothstep_gw(0.86f, 1.0f, v));
    const float hw_x = 0.028f * (1.0f - 0.16f * smoothstep_gw(0.86f, 1.0f, v));
    const float fold = 0.0045f * std::sin(u * 6.0f * kPi + 0.4f) * (1.0f - 0.45f * v);
    const float x_pos = hx0 + 0.028f + hw_x * ca + fold;
    const float y_pos = fy + 0.805f + 0.735f * v;
    const float z_pos = cz + hw_z * sa;
    return {{x_pos, y_pos, z_pos}, 0.011f};
  }, kLinenFabric, 0.88f, 238u);
  // Folded collar stand + pointed collar wings + front placket + 4 pearl buttons.
  mb.add_rounded_box(hx0 + 0.020f, fy + 1.545f, cz - 0.062f, hx0 + 0.052f, fy + 1.588f, cz + 0.062f,
                     0.009f, 0.003f, 2, kLinenFabric, 0.92f, 244u);
  for (float sz : {-1.0f, 1.0f}) {
    mb.add_oriented_box({hx0 + 0.058f, fy + 1.548f, cz + sz * 0.046f},
                        {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        -0.032f, -0.030f, -0.006f, 0.032f, 0.034f, 0.006f,
                        kLinenFabric, 0.95f, 246u);
  }
  mb.add_rounded_box(hx0 + 0.049f, fy + 0.820f, cz - 0.015f, hx0 + 0.062f, fy + 1.545f, cz + 0.015f,
                     0.004f, 0.002f, 2, kLinenFabric, 0.90f, 242u);
  for (int bi = 0; bi < 4; ++bi) {
    mb.add_ellipsoid({hx0 + 0.065f, fy + 0.96f + 0.125f * static_cast<float>(bi), cz},
                     0.0055f, 0.0055f, 0.0038f, 5, 10, kGlazedPorcelain, 0.94f, 248u);
  }
  // Draped linen 3/4 sleeves hanging neatly along both sides.
  for (float sz : {-1.0f, 1.0f}) {
    add_drape_shell_gw(mb, 10, 8, [&](float u, float v) -> std::pair<F3, float> {
      const float ang = (u - 0.5f) * kTwoPi;
      const float ca = std::cos(ang), sa = std::sin(ang);
      const float drop = 1.0f - v;
      const float x_pos = hx0 + 0.028f + 0.022f * ca + 0.006f * drop;
      const float y_pos = fy + 1.055f + 0.455f * v;
      const float z_pos = cz + sz * (0.174f + 0.028f * drop) + 0.025f * sa;
      return {{x_pos, y_pos, z_pos}, 0.010f};
    }, kLinenFabric, 0.86f, 236u);
  }

  // 6. Garment 2 (Middle hanger): Soft Sage Knit Cardigan (full 360-deg closed draped shell).
  const float hx1 = hxs[1];
  add_drape_shell_gw(mb, 14, 14, [&](float u, float v) -> std::pair<F3, float> {
    const float ang = (u - 0.5f) * kTwoPi;
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float hw_z = (0.172f + 0.022f * (1.0f - v)) *
                       (1.0f - 0.10f * smoothstep_gw(0.88f, 1.0f, v));
    const float hw_x = 0.029f * (1.0f - 0.15f * smoothstep_gw(0.88f, 1.0f, v));
    const float knit_rib = 0.0040f * std::sin(u * 7.0f * kPi) * (1.0f - 0.35f * v);
    const float x_pos = hx1 + 0.029f + hw_x * ca + knit_rib;
    const float y_pos = fy + 0.725f + 0.810f * v;
    const float z_pos = cz + hw_z * sa;
    return {{x_pos, y_pos, z_pos}, 0.012f};
  }, kWovenRugTowel, 0.28f, 236u);
  mb.add_rounded_box(hx1 + 0.052f, fy + 0.735f, cz - 0.022f, hx1 + 0.065f, fy + 1.520f, cz + 0.022f,
                     0.005f, 0.002f, 2, kWovenRugTowel, 0.31f, 238u);
  for (float sz : {-1.0f, 1.0f}) {
    mb.add_rounded_box(hx1 + 0.052f, fy + 0.835f, cz + sz * 0.088f - 0.034f,
                       hx1 + 0.065f, fy + 0.955f, cz + sz * 0.088f + 0.034f,
                       0.008f, 0.003f, 2, kWovenRugTowel, 0.26f, 236u);
    add_drape_shell_gw(mb, 10, 8, [&](float u, float v) -> std::pair<F3, float> {
      const float ang = (u - 0.5f) * kTwoPi;
      const float ca = std::cos(ang), sa = std::sin(ang);
      const float drop = 1.0f - v;
      const float x_pos = hx1 + 0.029f + 0.022f * ca + 0.006f * drop;
      const float y_pos = fy + 0.905f + 0.605f * v;
      const float z_pos = cz + sz * (0.180f + 0.030f * drop) + 0.026f * sa;
      return {{x_pos, y_pos, z_pos}, 0.011f};
    }, kWovenRugTowel, 0.30f, 234u);
  }
  for (int bi = 0; bi < 4; ++bi) {
    mb.add_ellipsoid({hx1 + 0.068f, fy + 0.89f + 0.145f * static_cast<float>(bi), cz},
                     0.0070f, 0.0070f, 0.0050f, 5, 10, kTurnedOakWood, 0.46f, 244u);
  }

  // 7. Garment 3 (East hanger): Dark-Indigo Denim Mini Skirt (full 360-deg closed draped shell).
  const float hx2 = hxs[2];
  add_drape_shell_gw(mb, 14, 10, [&](float u, float v) -> std::pair<F3, float> {
    const float ang = (u - 0.5f) * kTwoPi;
    const float ca = std::cos(ang), sa = std::sin(ang);
    const float hw_z = 0.158f + 0.028f * (1.0f - v);
    const float hw_x = 0.026f + 0.005f * (1.0f - v);
    const float denim_crease = 0.0032f * std::sin(u * 5.0f * kPi) * (1.0f - v);
    const float x_pos = hx2 + 0.026f + hw_x * ca + denim_crease;
    const float y_pos = fy + 1.005f + 0.430f * v;
    const float z_pos = cz + hw_z * sa;
    return {{x_pos, y_pos, z_pos}, 0.011f};
  }, kPebbledGymVinyl, 0.20f, 234u);
  mb.add_rounded_box(hx2 - 0.006f, fy + 1.430f, cz - 0.162f, hx2 + 0.052f, fy + 1.478f, cz + 0.162f,
                     0.006f, 0.003f, 2, kPebbledGymVinyl, 0.18f, 240u);
  for (float lz : {-0.115f, -0.058f, 0.0f, 0.058f, 0.115f}) {
    mb.add_box(hx2 + 0.050f, fy + 1.428f, cz + lz - 0.006f,
               hx2 + 0.057f, fy + 1.482f, cz + lz + 0.006f, kPebbledGymVinyl, 0.22f, 242u);
  }
  mb.add_ellipsoid({hx2 + 0.059f, fy + 1.454f, cz}, 0.0070f, 0.0070f, 0.0050f, 5, 10,
                   kBrushedChromeBrass, 0.24f, 246u);

  // 8. Neat Pair of White Sneakers seated cleanly atop the lower slatted oak shoe shelf.
  const float shelf_top = fy + 0.282f;
  append_guest_white_sneaker(mb, cx + 0.055f, shelf_top, cz - 0.050f, 0.14f);
  append_guest_white_sneaker(mb, cx + 0.055f, shelf_top, cz + 0.050f, -0.10f);
}

// ============================================================================
// 2. Folded Waffle-Knit Cashmere Throw & Woven Rattan Storage Basket
// ============================================================================

/// Folded double-layer waffle-knit cashmere throw draped neatly across the foot of the
/// guest daybed (`x = 13.65..14.50, z = 6.69..7.00`, cushion top `y = 0.533 m`).
inline void append_guest_folded_waffle_throw(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float cush_top = 0.533f;
  // Base draped throw sweeping smoothly from front hem (`v=0`) up over edge (`v=0.42`) onto top (`v=1`).
  add_drape_shell_gw(mb, 12, 14, [cush_top](float u, float v) -> std::pair<F3, float> {
    const float x_pos = 13.65f + 0.850f * u + 0.008f * std::sin(v * 3.0f * kPi + 0.5f);
    float y_pos = cush_top + 0.012f;
    float z_pos = 6.99f;
    if (v < 0.42f) {
      const float s = v / 0.42f;
      const float d = 1.0f - s;
      const float y_hem = cush_top - 0.245f;
      const float y_top = cush_top + 0.012f;
      y_pos = y_top - (y_top - y_hem) * d + 0.004f * std::sin(u * 5.0f * kPi) * d;
      z_pos = 6.695f - 0.032f * std::sin(d * kHalfPi) - 0.008f * d * d;
    } else {
      const float s = (v - 0.42f) / 0.58f;
      const float pleat = 0.007f * std::sin(u * 4.0f * kPi + 0.4f) * std::sin(s * kPi);
      const float lip = 0.010f * smoothstep_gw(0.0f, 0.25f, s) * (1.0f - 0.35f * s);
      z_pos = 6.695f + 0.295f * s;
      y_pos = cush_top + 0.014f + lip + pleat;
    }
    return {{x_pos, y_pos, z_pos}, 0.030f};
  }, kWovenRugTowel, 0.86f, 242u);

  // Double-folded top waffle layer resting organically atop the main throw for lush volume.
  add_drape_shell_gw(mb, 8, 8, [cush_top](float u, float v) -> std::pair<F3, float> {
    const float x_pos = 13.72f + 0.70f * u + 0.007f * std::sin(v * 2.0f * kPi);
    const float z_pos = 6.705f + 0.260f * v;
    const float ridge = std::exp(-std::pow((v - 0.48f) / 0.11f, 2.0f));
    const float wave = 0.008f * std::sin(u * 3.0f * kPi + 0.6f) * std::sin(v * kPi) + 0.007f * ridge;
    const float y_pos = cush_top + 0.042f + wave;
    return {{x_pos, y_pos, z_pos}, 0.024f};
  }, kWovenRugTowel, 0.88f, 246u);
}

/// Sculpted woven rattan floor storage basket (`(cx, fy, cz)`) holding two rolled spare
/// blankets protruding neatly above the braided rim (`radius ~0.165 m, h = 0.415 m`).
inline void append_guest_rattan_basket_with_blanket(ApartmentMeshBuilder& mb,
                                                    float cx, float fy, float cz) {
  using namespace apartment_mat;
  const float h = 0.415f;
  // Hollow tapered woven rattan basket with thick outer braided wall & inner floor.
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{fy, 0.0f, 0.0f}, {fy, 0.128f, 0.128f}, {fy + 0.12f, 0.142f, 0.142f},
       {fy + 0.28f, 0.156f, 0.156f}, {fy + h, 0.166f, 0.166f},
       {fy + h, 0.148f, 0.148f}, {fy + 0.26f, 0.138f, 0.138f}, {fy + 0.06f, 0.118f, 0.118f},
       {fy + 0.06f, 0.0f, 0.0f}},
      24, kTurnedOakWood, 0.72f, 232u);
  // Raised braided rattan coil ribs around the exterior + rolled top rim.
  for (float ry : {0.09f, 0.18f, 0.27f, 0.35f}) {
    const float r = 0.130f + (0.166f - 0.130f) * (ry / h) + 0.005f;
    mb.add_oval_ring_oriented({cx, fy + ry, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                              0.0f, -0.0075f, 0.0075f, r, r, r - 0.012f, r - 0.012f, 24,
                              kTurnedOakWood, 0.44f);
  }
  mb.add_oval_ring_oriented({cx, fy + h, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                            0.0f, -0.014f, 0.014f, 0.170f, 0.170f, 0.146f, 0.146f, 24,
                            kTurnedOakWood, 0.54f);
  // Twin braided loop handles on West/East exterior sides.
  for (float sx : {-1.0f, 1.0f}) {
    const float hx = cx + sx * 0.168f;
    mb.add_tube_path({{hx, fy + 0.325f, cz - 0.046f},
                      {hx + sx * 0.028f, fy + 0.345f, cz},
                      {hx, fy + 0.325f, cz + 0.046f}},
                     0.009f, 8, kTurnedOakWood, 0.50f, 236u);
  }
  // Rolled spare blanket 1 (cream waffle knit) nestled upright inside.
  mb.add_elliptical_lathe_closed(
      cx - 0.042f, cz - 0.018f,
      {{fy + 0.075f, 0.0f, 0.0f}, {fy + 0.075f, 0.068f, 0.068f},
       {fy + 0.32f, 0.072f, 0.072f}, {fy + 0.56f, 0.070f, 0.070f},
       {fy + 0.575f, 0.058f, 0.058f}, {fy + 0.555f, 0.0f, 0.0f}},
      20, kWovenRugTowel, 0.86f, 244u);
  mb.add_ellipsoid({cx - 0.042f, fy + 0.558f, cz - 0.018f}, 0.024f, 0.012f, 0.024f, 5, 10,
                   kWovenRugTowel, 0.72f, 226u);
  // Rolled spare blanket 2 (warm oatmeal linen) nestled beside Roll 1.
  mb.add_elliptical_lathe_closed(
      cx + 0.056f, cz + 0.030f,
      {{fy + 0.085f, 0.0f, 0.0f}, {fy + 0.085f, 0.064f, 0.064f},
       {fy + 0.32f, 0.068f, 0.068f}, {fy + 0.515f, 0.064f, 0.064f},
       {fy + 0.530f, 0.052f, 0.052f}, {fy + 0.510f, 0.0f, 0.0f}},
      18, kLinenFabric, 0.78f, 242u);
  mb.add_ellipsoid({cx + 0.056f, fy + 0.512f, cz + 0.030f}, 0.022f, 0.010f, 0.022f, 5, 10,
                   kLinenFabric, 0.62f, 224u);
}

// ============================================================================
// 3. Cozy Guest Nightstand, Bedside Lamp, German Design Books & Tea Cup
// ============================================================================

/// Oak Scandinavian guest nightstand (`x = 14.64..15.18, z = 6.68..7.18, top y = 0.54 m`)
/// with warm glowing ceramic bedside lamp, stack of 3 German design monographs & ceramic tea cup.
inline void append_guest_bedside_nightstand_and_props(ApartmentMeshBuilder& mb, float fy) {
  using namespace apartment_mat;
  const float x0 = 14.64f, x1 = 15.18f, z0 = 6.68f, z1 = 7.18f;
  const float y_b0 = fy + 0.115f, y_top = 0.540f;

  // Four splayed turned oiled-oak legs.
  for (float lx : {x0 + 0.05f, x1 - 0.05f}) {
    for (float lz : {z0 + 0.055f, z1 - 0.055f}) {
      const float sx = (lx < 14.9f) ? -1.0f : 1.0f;
      const float sz = (lz < 6.95f) ? -1.0f : 1.0f;
      mb.add_tapered_tube_path({{lx + sx * 0.018f, fy, lz + sz * 0.018f},
                                {lx, y_b0 + 0.015f, lz}},
                               {0.015f, 0.019f}, 10, kTurnedOakWood, 0.24f, 226u);
    }
  }
  // Beveled oak nightstand cabinet body.
  mb.add_rounded_box(x0, y_b0, z0, x1, y_top, z1, 0.018f, 0.007f, 3, kTurnedOakWood, 0.50f, 234u);
  // Two recessed drawer faces on North face (`z = z0`, facing camera -Z) + brushed-brass pulls.
  const float zm = 0.5f * (x0 + x1), ym = 0.5f * (y_b0 + y_top);
  mb.add_rounded_box(x0 + 0.024f, y_b0 + 0.022f, z0 - 0.012f, x1 - 0.024f, ym - 0.007f, z0 + 0.005f,
                     0.006f, 0.003f, 2, kTurnedOakWood, 0.54f, 236u);
  mb.add_rounded_box(x0 + 0.024f, ym + 0.008f, z0 - 0.012f, x1 - 0.024f, y_top - 0.022f, z0 + 0.005f,
                     0.006f, 0.003f, 2, kTurnedOakWood, 0.54f, 236u);
  for (float ky : {y_b0 + 0.108f, y_top - 0.105f}) {
    mb.add_tube_path({{zm - 0.042f, ky, z0 - 0.010f}, {zm - 0.042f, ky, z0 - 0.032f}},
                     0.0075f, 8, kBrushedChromeBrass, 0.24f, 244u);
    mb.add_tube_path({{zm + 0.042f, ky, z0 - 0.010f}, {zm + 0.042f, ky, z0 - 0.032f}},
                     0.0075f, 8, kBrushedChromeBrass, 0.24f, 244u);
  }

  // 1. Warm Bedside Ceramic Gourd Lamp (`14.80, 0.54, 7.01`).
  const float lx = 14.80f, lz = 7.01f;
  mb.add_elliptical_lathe_closed(
      lx, lz,
      {{y_top, 0.0f, 0.0f}, {y_top, 0.058f, 0.058f}, {y_top + 0.062f, 0.074f, 0.074f},
       {y_top + 0.130f, 0.060f, 0.060f}, {y_top + 0.172f, 0.030f, 0.030f},
       {y_top + 0.182f, 0.026f, 0.026f}, {y_top + 0.182f, 0.0f, 0.0f}},
      18, kGlazedPorcelain, 0.88f, 238u);
  mb.add_vertical_frustum(lx, lz, y_top + 0.182f, y_top + 0.212f, 0.015f, 0.013f, 12,
                          kBrushedChromeBrass, 0.24f, 244u);
  mb.add_elliptical_lathe_closed(
      lx, lz,
      {{y_top + 0.188f, 0.0f, 0.0f}, {y_top + 0.188f, 0.122f, 0.122f},
       {y_top + 0.282f, 0.104f, 0.104f}, {y_top + 0.368f, 0.086f, 0.086f},
       {y_top + 0.368f, 0.078f, 0.078f}, {y_top + 0.282f, 0.096f, 0.096f},
       {y_top + 0.198f, 0.111f, 0.111f}, {y_top + 0.198f, 0.0f, 0.0f}},
      20, kWarmPracticalLamp, 0.55f, 255u);

  // 2. Small Stack of 3 German Design Monographs (`15.04, 0.54, 7.05`) with brass spine bands.
  const std::array<uint8_t, 3> b_mats{{kPebbledGymVinyl, kTerracottaPot, kLinenFabric}};
  const std::array<float, 3> b_us{{0.31f, 0.48f, 0.86f}}, b_w{{0.062f, 0.058f, 0.054f}};
  const std::array<float, 3> b_d{{0.080f, 0.074f, 0.068f}}, b_h{{0.026f, 0.024f, 0.022f}};
  const std::array<float, 3> b_dx{{0.000f, 0.004f, -0.003f}}, b_dz{{0.000f, -0.004f, 0.003f}};
  float cur_y = y_top;
  for (size_t i = 0u; i < 3u; ++i) {
    const float cx = 15.04f + b_dx[i], cz = 7.05f + b_dz[i];
    mb.add_rounded_box(cx - b_w[i], cur_y, cz - b_d[i], cx + b_w[i], cur_y + b_h[i], cz + b_d[i],
                       0.004f, 0.002f, 2, b_mats[i], b_us[i], 238u);
    mb.add_box(cx - b_w[i] - 0.001f, cur_y + 0.004f, cz - 0.015f, cx - b_w[i] + 0.003f,
               cur_y + b_h[i] - 0.004f, cz + 0.015f, kBrushedChromeBrass, 0.24f, 244u);
    cur_y += b_h[i];
  }

  // 3. Ceramic Tea Cup with Warm Tea Meniscus on Turned Oak Coaster (`14.98, 0.54, 6.80`).
  const float tx = 14.98f, tz = 6.80f, cy0 = y_top + 0.008f;
  mb.add_elliptical_lathe_closed(tx, tz, {{y_top, 0.0f, 0.0f}, {y_top, 0.044f, 0.044f},
      {y_top + 0.006f, 0.046f, 0.046f}, {y_top + 0.008f, 0.043f, 0.043f}, {cy0, 0.0f, 0.0f}}, 18, kTurnedOakWood, 0.42f, 232u);
  mb.add_elliptical_lathe_closed(tx, tz, {{cy0, 0.0f, 0.0f}, {cy0, 0.024f, 0.024f},
      {cy0 + 0.034f, 0.034f, 0.034f}, {cy0 + 0.064f, 0.037f, 0.037f},
      {cy0 + 0.064f, 0.032f, 0.032f}, {cy0 + 0.011f, 0.022f, 0.022f}, {cy0 + 0.011f, 0.0f, 0.0f}}, 18, kGlazedPorcelain, 0.88f, 244u);
  mb.add_tapered_tube_path({{tx + 0.032f, cy0 + 0.052f, tz}, {tx + 0.050f, cy0 + 0.044f, tz},
                            {tx + 0.052f, cy0 + 0.022f, tz}, {tx + 0.028f, cy0 + 0.016f, tz}},
                           {0.0050f, 0.0046f, 0.0046f, 0.0050f}, 8, kGlazedPorcelain, 0.88f, 242u);
  microprops::append_teacup_liquid_meniscus(mb, tx, cy0, tz);
}

// ============================================================================
// 4. Minimalist Architectural Line-Art Framed Prints & Suite Master Builder
// ============================================================================

/// Framed minimalist architectural line-art print flush on South wall (`faces_pos_z = false`).
inline void append_guest_line_art_z(ApartmentMeshBuilder& mb, float x0, float x1,
                                    float y0, float y1, float z_wall, bool faces_pos_z) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f, fw = 0.024f;
  const float z_lo = std::min(z_wall, z_wall + dir * 0.032f), z_hi = std::max(z_wall, z_wall + dir * 0.032f);
  mb.add_box(x0, y0, z_lo, x1, y0 + fw, z_hi, kTurnedOakWood, 0.24f, 234u);
  mb.add_box(x0, y1 - fw, z_lo, x1, y1, z_hi, kTurnedOakWood, 0.24f, 234u);
  mb.add_box(x0, y0 + fw, z_lo, x0 + fw, y1 - fw, z_hi, kTurnedOakWood, 0.24f, 234u);
  mb.add_box(x1 - fw, y0 + fw, z_lo, x1, y1 - fw, z_hi, kTurnedOakWood, 0.24f, 234u);
  const float zc0 = faces_pos_z ? (z_wall + 0.004f) : (z_wall - 0.011f);
  const float zc1 = faces_pos_z ? (z_wall + 0.011f) : (z_wall - 0.004f), zf = faces_pos_z ? zc1 : zc0;
  mb.add_box(x0 + fw, y0 + fw, zc0, x1 - fw, y1 - fw, zc1, kWallPlasterFine, 0.94f, 240u);
  const float ix0 = x0 + fw + 0.004f, ix1 = x1 - fw - 0.004f, iy0 = y0 + fw + 0.004f, iy1 = y1 - fw - 0.004f;
  const float bx = 0.110f * (ix1 - ix0), by = 0.110f * (iy1 - iy0), bev = 0.0075f;
  microprops::append_beveled_mat_aperture_z(mb, ix0, ix1, iy0, iy1, zf, zf + dir * bev, dir,
                                            bx, by, bev, kWallPlasterFine, 0.96f, 244u);
  const float px0 = ix0 + bx + bev, px1 = ix1 - bx - bev, py0 = iy0 + by + bev, py1 = iy1 - by - bev;
  const float pw = px1 - px0, ph = py1 - py0;
  const float za0 = std::min(zf, zf + dir * 0.0034f), za1 = std::max(zf, zf + dir * 0.0034f);
  const float zb0 = std::min(zf, zf + dir * 0.0068f), zb1 = std::max(zf, zf + dir * 0.0068f);
  mb.add_box(px0, py0, za0, px1, py1, za1, kLinenFabric, 0.92f, 244u);
  mb.add_oval_disc_oriented({px0 + 0.68f * pw, py0 + 0.68f * ph, zf},
                            {dir, 0.0f, 0.0f}, {0.0f, 0.0f, dir}, {0.0f, -1.0f, 0.0f},
                            0.0f, 0.0034f, 0.0072f, 0.15f * std::min(pw, ph), 0.15f * std::min(pw, ph), 18, kTerracottaPot, 0.48f);
  mb.add_box(px0 + 0.14f * pw, py0 + 0.14f * ph, zb0, px0 + 0.54f * pw, py0 + 0.58f * ph, zb1, kPebbledGymVinyl, 0.20f, 236u);
  mb.add_box(px0 + 0.46f * pw, py0 + 0.14f * ph, zb0, px1 - 0.12f * pw, py0 + 0.44f * ph, zb1, kLinenFabric, 0.40f, 240u);
  const float zl0 = std::min(zf + dir * 0.0062f, zf + dir * 0.0094f), zl1 = std::max(zf + dir * 0.0062f, zf + dir * 0.0094f);
  mb.add_box(px0 + 0.08f * pw, py0 + 0.14f * ph, zl0, px1 - 0.08f * pw, py0 + 0.155f * ph, zl1, kBrushedChromeBrass, 0.24f, 246u);
  for (int m = 0; m < 3; ++m) {
    const float mx = px0 + (0.22f + 0.18f * static_cast<float>(m)) * pw;
    mb.add_box(mx - 0.005f, py0 + 0.15f * ph, zl0, mx + 0.005f, py0 + 0.56f * ph, zl1, kDarkAnodizedMetal, 0.28f, 232u);
  }
}

/// Framed minimalist architectural line-art print flush on East wall (`faces_pos_x = false`).
inline void append_guest_line_art_x(ApartmentMeshBuilder& mb, float z0, float z1,
                                    float y0, float y1, float x_wall, bool faces_pos_x) {
  using namespace apartment_mat;
  const float dir = faces_pos_x ? 1.0f : -1.0f, fw = 0.024f;
  const float x_lo = std::min(x_wall, x_wall + dir * 0.032f), x_hi = std::max(x_wall, x_wall + dir * 0.032f);
  mb.add_box(x_lo, y0, z0, x_hi, y0 + fw, z1, kTurnedOakWood, 0.24f, 234u);
  mb.add_box(x_lo, y1 - fw, z0, x_hi, y1, z1, kTurnedOakWood, 0.24f, 234u);
  mb.add_box(x_lo, y0 + fw, z0, x_hi, y1 - fw, z0 + fw, kTurnedOakWood, 0.24f, 234u);
  mb.add_box(x_lo, y0 + fw, z1 - fw, x_hi, y1 - fw, z1, kTurnedOakWood, 0.24f, 234u);
  const float xc0 = faces_pos_x ? (x_wall + 0.004f) : (x_wall - 0.011f);
  const float xc1 = faces_pos_x ? (x_wall + 0.011f) : (x_wall - 0.004f), xf = faces_pos_x ? xc1 : xc0;
  mb.add_box(xc0, y0 + fw, z0 + fw, xc1, y1 - fw, z1 - fw, kWallPlasterFine, 0.94f, 240u);
  const float iz0 = z0 + fw + 0.004f, iz1 = z1 - fw - 0.004f, iy0 = y0 + fw + 0.004f, iy1 = y1 - fw - 0.004f;
  const float bz = 0.110f * (iz1 - iz0), by = 0.110f * (iy1 - iy0), bev = 0.0075f;
  microprops::append_beveled_mat_aperture_x(mb, iz0, iz1, iy0, iy1, xf, xf + dir * bev, dir,
                                            bz, by, bev, kWallPlasterFine, 0.96f, 244u);
  const float pz0 = iz0 + bz + bev, pz1 = iz1 - bz - bev, py0 = iy0 + by + bev, py1 = iy1 - by - bev;
  const float pw = pz1 - pz0, ph = py1 - py0;
  const float xa0 = std::min(xf, xf + dir * 0.0034f), xa1 = std::max(xf, xf + dir * 0.0034f);
  const float xb0 = std::min(xf, xf + dir * 0.0068f), xb1 = std::max(xf, xf + dir * 0.0068f);
  mb.add_box(xa0, py0, pz0, xa1, py1, pz1, kLinenFabric, 0.92f, 244u);
  mb.add_oval_disc_oriented({xf, py0 + 0.68f * ph, pz0 + 0.68f * pw},
                            {0.0f, 0.0f, dir}, {dir, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                            0.0f, 0.0034f, 0.0072f, 0.15f * std::min(pw, ph), 0.15f * std::min(pw, ph), 18, kTerracottaPot, 0.48f);
  mb.add_box(xb0, py0 + 0.14f * ph, pz0 + 0.14f * pw, xb1, py0 + 0.58f * ph, pz0 + 0.54f * pw, kPebbledGymVinyl, 0.20f, 236u);
  mb.add_box(xb0, py0 + 0.14f * ph, pz0 + 0.46f * pw, xb1, py0 + 0.44f * ph, pz1 - 0.12f * pw, kLinenFabric, 0.40f, 240u);
  const float xl0 = std::min(xf + dir * 0.0062f, xf + dir * 0.0094f), xl1 = std::max(xf + dir * 0.0062f, xf + dir * 0.0094f);
  mb.add_box(xl0, py0 + 0.14f * ph, pz0 + 0.08f * pw, xl1, py0 + 0.155f * ph, pz1 - 0.08f * pw, kBrushedChromeBrass, 0.24f, 246u);
  for (int m = 0; m < 3; ++m) {
    const float mz = pz0 + (0.22f + 0.18f * static_cast<float>(m)) * pw;
    mb.add_box(xl0, py0 + 0.15f * ph, mz - 0.005f, xl1, py0 + 0.56f * ph, mz + 0.005f, kDarkAnodizedMetal, 0.28f, 232u);
  }
}

/// Master builder invoked from `twin::append_twin_wing_furniture` for the East Twin Guest
/// & Dressing Suite (strictly zero collisions with walls, radiator, daybed, doorway & shelves).
inline void append_twin_guest_dressing_suite(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float fy = kApartmentFloorSurfaceY;

  // 1. Minimalist oiled-oak open clothing rack with 3 draped garments & white sneakers
  //    (`x = 12.88..13.80, z = 5.74..6.18`, perpendicular off West wall; clear of doorway & shelf).
  append_guest_garment_rack(mb, 13.34f, fy, 5.96f);

  // 2. Folded waffle-knit cashmere throw draped neatly across the East foot of the guest daybed.
  append_guest_folded_waffle_throw(mb);

  // 3. Woven rattan floor basket with rolled spare blankets beside the garment rack (`14.12, 6.14`).
  append_guest_rattan_basket_with_blanket(mb, 14.12f, fy, 6.14f);

  // 4. Cozy oak guest nightstand with glowing warm bedside lamp, German design books & teacup.
  append_guest_bedside_nightstand_and_props(mb, fy);

  // 5. Framed minimalist architectural line-art prints on South wall pier above daybed head
  //    (`x = 12.78..13.30, y = 1.38..2.08, z = 7.36`) and East gallery wall (`x = 17.06`).
  append_guest_line_art_z(mb, 12.78f, 13.30f, 1.38f, 2.08f, 7.36f, false);
  append_guest_line_art_x(mb, 5.46f, 6.40f, 1.38f, 2.08f, 17.06f, false);

  // 6. Lush potted indoor Monstera/Ficus greenery in sunlit SW corner beside Lichthof window
  //    (`(13.00, fy, 6.48)`, scale 0.52 -> envelope x=[12.85..13.15], z=[6.33..6.63], zero clips).
  botanical::append_lush_monstera_ficus_plant(mb, 13.00f, fy, 6.48f, 0.52f, false, kTerracottaPot);

  // 7. Brushed-brass curtain rod + tailored pleated linen drapery flanking the sunlit
  //    West Lichthof courtyard window (`x = 12.74..12.88, z = 5.35..6.75, y = 0.84..2.44`).
  const float rod_x = 12.815f, rod_y = 2.56f;
  mb.add_tube_path({{rod_x, rod_y, 5.06f}, {rod_x, rod_y, 7.02f}}, 0.010f, 10, kDarkAnodizedMetal, 0.26f, 230u);
  mb.add_ellipsoid({rod_x, rod_y, 5.048f}, 0.017f, 0.017f, 0.017f, 6, 10, kBrushedChromeBrass, 0.24f, 238u);
  mb.add_ellipsoid({rod_x, rod_y, 7.032f}, 0.017f, 0.017f, 0.017f, 6, 10, kBrushedChromeBrass, 0.24f, 238u);
  for (float bz : {5.14f, 6.04f, 6.94f}) {
    mb.add_tube_path({{12.74f, rod_y, bz}, {rod_x, rod_y, bz}}, 0.007f, 8, kBrushedChromeBrass, 0.24f, 234u);
  }
  microprops::append_sculpted_pleated_curtain(mb, 12.815f, 5.10f, 12.815f, 5.50f,
                                              fy + 0.012f, 2.54f, 3, 0.022f, 0.011f,
                                              kLinenFabric, 0.84f, 238u);
  microprops::append_sculpted_pleated_curtain(mb, 12.815f, 6.58f, 12.815f, 6.98f,
                                              fy + 0.012f, 2.54f, 3, 0.022f, 0.011f,
                                              kLinenFabric, 0.84f, 238u);
}

}  // namespace bs::scene::detail::guest_wardrobe
