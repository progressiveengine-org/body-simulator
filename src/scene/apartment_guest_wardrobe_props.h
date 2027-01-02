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

// ============================================================================
// 5. Independent Apartment Security Entrance Doors (Whg. 3A & Whg. 3B)
// ============================================================================

/// Heavy German oak security apartment front door (`Wohnungseingangstuer`) spanning the
/// full North wall depth (`z = 0.00..0.14`, opening `x0..x1, y = fy..fy+2.10`).
/// Features a wrap-around dark-anodized + oiled-oak security frame (`Zarge`), 56 mm solid
/// recessed-panel oak leaf, brass peephole (`Tuerspion`), stairwell-side fixed security
/// doorknob (`Knauf`) + security escutcheon, interior brushed-brass lever handle, 3 steel
/// barrel hinges, and brushed-brass weather threshold bar.
inline void append_security_entry_door_z(ApartmentMeshBuilder& mb,
                                         float x0,
                                         float x1,
                                         bool hinge_on_west) {
  using namespace apartment_mat;
  const float fy = kApartmentFloorSurfaceY;
  const float wt = kApartmentExteriorWallThick;
  const float dh = fy + kApartmentDoorHeightM;
  const float leaf_w = x1 - x0;
  if (leaf_w < 0.60f) return;

  // 1. Wrap-around dark anodized security sub-frame + interior/exterior oak architrave casings.
  mb.add_box(x0 - 0.044f, fy, 0.000f, x0, dh + 0.044f, wt + 0.022f, kTurnedOakWood, 0.24f, 232u);
  mb.add_box(x1, fy, 0.000f, x1 + 0.044f, dh + 0.044f, wt + 0.022f, kTurnedOakWood, 0.24f, 232u);
  mb.add_box(x0 - 0.044f, dh, 0.000f, x1 + 0.044f, dh + 0.046f, wt + 0.022f, kTurnedOakWood, 0.24f, 234u);
  // Crisp inner dark-steel acoustic/fire perimeter gasket liner inside jamb reveal.
  mb.add_box(x0, fy + 0.010f, 0.014f, x0 + 0.018f, dh, wt - 0.014f, kDarkAnodizedMetal, 0.28f, 218u);
  mb.add_box(x1 - 0.018f, fy + 0.010f, 0.014f, x1, dh, wt - 0.014f, kDarkAnodizedMetal, 0.28f, 218u);
  mb.add_box(x0 + 0.018f, dh - 0.018f, 0.014f, x1 - 0.018f, dh, wt - 0.014f, kDarkAnodizedMetal, 0.28f, 218u);
  // Brushed-brass + dark-steel weather threshold bar across full North wall depth.
  mb.add_box(x0, fy, 0.000f, x1, fy + 0.010f, wt, kDarkAnodizedMetal, 0.28f, 224u);
  mb.add_box(x0 + 0.010f, fy + 0.010f, 0.022f, x1 - 0.010f, fy + 0.015f, wt - 0.022f,
             kBrushedChromeBrass, 0.24f, 242u);

  // 2. Heavy 56 mm solid oiled-oak security door leaf (`z = 0.042..0.098`, deeper walnut-oak tone).
  const float lx0 = x0 + 0.018f, lx1 = x1 - 0.018f;
  const float ly0 = fy + 0.015f, ly1 = dh - 0.018f;
  const float z_mid = 0.070f;
  const float st = 0.105f;
  // Core inner recessed panel slab (32 mm thick).
  mb.add_box(lx0 + st, ly0 + 0.01f, z_mid - 0.016f, lx1 - st, ly1 - 0.01f, z_mid + 0.016f,
             kTurnedOakWood, 0.22f, 230u);
  // Heavy outer vertical stiles (56 mm thick).
  mb.add_box(lx0, ly0, z_mid - 0.028f, lx0 + st, ly1, z_mid + 0.028f, kTurnedOakWood, 0.25f, 234u);
  mb.add_box(lx1 - st, ly0, z_mid - 0.028f, lx1, ly1, z_mid + 0.028f, kTurnedOakWood, 0.25f, 234u);
  // Heavy horizontal bottom kick-rail, mid lock-rail, upper rail & top rail (56 mm thick).
  mb.add_box(lx0 + st, ly0, z_mid - 0.028f, lx1 - st, ly0 + 0.18f, z_mid + 0.028f, kTurnedOakWood, 0.25f, 232u);
  mb.add_box(lx0 + st, 0.88f, z_mid - 0.028f, lx1 - st, 1.02f, z_mid + 0.028f, kTurnedOakWood, 0.25f, 234u);
  mb.add_box(lx0 + st, 1.44f, z_mid - 0.028f, lx1 - st, 1.54f, z_mid + 0.028f, kTurnedOakWood, 0.25f, 234u);
  mb.add_box(lx0 + st, ly1 - 0.13f, z_mid - 0.028f, lx1 - st, ly1, z_mid + 0.028f, kTurnedOakWood, 0.25f, 234u);
  // Raised chamfered oak floating panel bosses on BOTH stairwell (`-Z`) & interior (`+Z`) faces.
  for (float sgn : {-1.0f, 1.0f}) {
    const float pz0 = (sgn > 0.0f) ? (z_mid + 0.016f) : (z_mid - 0.024f);
    const float pz1 = (sgn > 0.0f) ? (z_mid + 0.024f) : (z_mid - 0.016f);
    mb.add_box(lx0 + st + 0.022f, ly0 + 0.205f, pz0, lx1 - st - 0.022f, 0.855f, pz1, kTurnedOakWood, 0.27f, 236u);
    mb.add_box(lx0 + st + 0.022f, 1.045f, pz0, lx1 - st - 0.022f, 1.415f, pz1, kTurnedOakWood, 0.27f, 236u);
    mb.add_box(lx0 + st + 0.022f, 1.565f, pz0, lx1 - st - 0.022f, ly1 - 0.155f, pz1, kTurnedOakWood, 0.27f, 236u);
  }
  // Brushed-brass bottom kick-plate on exterior stairwell face (`-Z`).
  mb.add_box(lx0 + 0.012f, ly0 + 0.008f, z_mid - 0.031f, lx1 - 0.012f, ly0 + 0.145f, z_mid - 0.028f,
             kBrushedChromeBrass, 0.24f, 240u);

  // 3. Brass optical peephole (`Tuerspion`) centered at `y = 1.51 m` through door leaf.
  const float cx = 0.5f * (lx0 + lx1);
  mb.add_lathe_oriented({cx, 1.49f, z_mid}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                        {{-0.034f, 0.0f, 0.0f}, {-0.034f, 0.016f, 0.016f}, {-0.028f, 0.018f, 0.018f},
                         {0.028f, 0.018f, 0.018f}, {0.034f, 0.014f, 0.014f}, {0.034f, 0.0f, 0.0f}},
                        16, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_ellipsoid({cx, 1.49f, z_mid - 0.035f}, 0.009f, 0.009f, 0.004f, 6, 12,
                   kDarkAnodizedMetal, 0.86f, 240u);

  // 4. German security lock escutcheon (`Schutzbeschlag`), exterior fixed brass knob & interior lever.
  const float hx = hinge_on_west ? (lx1 - 0.062f) : (lx0 + 0.062f);
  const float ldir = hinge_on_west ? -1.0f : 1.0f;
  const float hy = 1.035f;
  // Long vertical brushed-brass security backplates on both faces (covers handle + profile cylinder).
  mb.add_rounded_box(hx - 0.025f, hy - 0.145f, z_mid - 0.038f, hx + 0.025f, hy + 0.055f, z_mid + 0.038f,
                     0.008f, 0.003f, 2, kBrushedChromeBrass, 0.24f, 244u);
  // Euro profile cylinder lock barrel below handle (`hy - 0.072`).
  mb.add_lathe_oriented({hx, hy - 0.072f, z_mid}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                        {{-0.043f, 0.0f, 0.0f}, {-0.043f, 0.011f, 0.011f},
                         {0.043f, 0.011f, 0.011f}, {0.043f, 0.0f, 0.0f}},
                        12, kBrushedChromeBrass, 0.72f, 246u);
  // Exterior stairwell face (`-Z`): authentic fixed round brushed-brass security doorknob (`Knauf`).
  mb.add_lathe_oriented({hx, hy, z_mid - 0.038f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.000f, 0.0f, 0.0f}, {0.000f, 0.014f, 0.014f}, {0.026f, 0.013f, 0.013f},
                         {0.044f, 0.032f, 0.032f}, {0.058f, 0.030f, 0.030f}, {0.064f, 0.016f, 0.016f},
                         {0.064f, 0.0f, 0.0f}},
                        18, kBrushedChromeBrass, 0.24f, 248u);
  // Interior apartment face (`+Z`): ergonomic horizontal satin-brass lever handle.
  mb.add_box(hx - 0.011f, hy - 0.011f, z_mid + 0.034f, hx + 0.011f, hy + 0.011f, z_mid + 0.088f,
             kBrushedChromeBrass, 0.24f, 246u);
  const float la0 = std::min(hx + ldir * 0.125f, hx - ldir * 0.012f);
  const float la1 = std::max(hx + ldir * 0.125f, hx - ldir * 0.012f);
  mb.add_rounded_box(la0, hy - 0.012f, z_mid + 0.072f, la1, hy + 0.012f, z_mid + 0.092f,
                     0.006f, 0.003f, 2, kBrushedChromeBrass, 0.24f, 248u);

  // 5. Three heavy brushed-steel security barrel hinges (`Tuerbaender`) on interior hinge edge.
  const float hgx = hinge_on_west ? (lx0 + 0.006f) : (lx1 - 0.006f);
  for (float y_h : {0.34f, 1.05f, 1.78f}) {
    mb.add_vertical_frustum(hgx, z_mid + 0.032f, fy + y_h - 0.044f, fy + y_h + 0.044f,
                            0.010f, 0.010f, 10, kBrushedChromeBrass, 0.72f, 242u);
  }
}

// ============================================================================
// 6. Independent Interior Entry Vestibules (Flur 3A West & Flur 3B East)
// ============================================================================

/// Helper: compact wall-mounted German apartment intercom handset (`Tuersprechanlage`)
/// with speaker grille, door-release buzzer button & coiled receiver cord.
inline void append_interior_intercom_x(ApartmentMeshBuilder& mb,
                                       float x_wall,
                                       float cz,
                                       float cy,
                                       bool faces_pos_x) {
  using namespace apartment_mat;
  const float dir = faces_pos_x ? 1.0f : -1.0f;
  const float x0 = std::min(x_wall, x_wall + dir * 0.032f);
  const float x1 = std::max(x_wall, x_wall + dir * 0.032f);
  mb.add_rounded_box(x0, cy - 0.095f, cz - 0.048f, x1, cy + 0.095f, cz + 0.048f,
                     0.008f, 0.003f, 2, kGlazedPorcelain, 0.92f, 242u);
  const float xf0 = std::min(x_wall + dir * 0.030f, x_wall + dir * 0.046f);
  const float xf1 = std::max(x_wall + dir * 0.030f, x_wall + dir * 0.046f);
  // Handset grip cradle on one side + blue-grey illuminated buzzer release button.
  mb.add_rounded_box(xf0, cy - 0.082f, cz - 0.040f, xf1, cy + 0.082f, cz - 0.006f,
                     0.006f, 0.002f, 2, kGlazedPorcelain, 0.95f, 246u);
  mb.add_box(xf0, cy - 0.050f, cz + 0.010f, xf1, cy - 0.028f, cz + 0.032f,
             kPebbledGymVinyl, 0.18f, 244u);
  mb.add_box(xf0, cy + 0.015f, cz + 0.008f, xf1, cy + 0.068f, cz + 0.036f,
             kDarkAnodizedMetal, 0.28f, 224u);
}

inline void append_interior_intercom_z(ApartmentMeshBuilder& mb,
                                       float cx,
                                       float z_wall,
                                       float cy,
                                       bool faces_pos_z) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f;
  const float z0 = std::min(z_wall, z_wall + dir * 0.032f);
  const float z1 = std::max(z_wall, z_wall + dir * 0.032f);
  mb.add_rounded_box(cx - 0.048f, cy - 0.095f, z0, cx + 0.048f, cy + 0.095f, z1,
                     0.008f, 0.003f, 2, kGlazedPorcelain, 0.92f, 242u);
  const float zf0 = std::min(z_wall + dir * 0.030f, z_wall + dir * 0.046f);
  const float zf1 = std::max(z_wall + dir * 0.030f, z_wall + dir * 0.046f);
  mb.add_rounded_box(cx - 0.040f, cy - 0.082f, zf0, cx - 0.006f, cy + 0.082f, zf1,
                     0.006f, 0.002f, 2, kGlazedPorcelain, 0.95f, 246u);
  mb.add_box(cx + 0.010f, cy - 0.050f, zf0, cx + 0.032f, cy - 0.028f, zf1,
             kPebbledGymVinyl, 0.18f, 244u);
  mb.add_box(cx + 0.008f, cy + 0.015f, zf0, cx + 0.036f, cy + 0.068f, zf1,
             kDarkAnodizedMetal, 0.28f, 224u);
}

/// Appends BOTH independent apartment entry vestibules inside `[0..17.2] x [0..2.80] x [0..7.5]`:
///   - West Flur 3A (`x = 5.68..6.62, z = 0.14..0.82`): interior doormat, slim wall-mounted oak
///     coat hook bar + top shelf, intercom handset & low oak shoe tray flush along Kitchen pier
///     (zero intrusion into the 4.5 m x 4.0 m gymnastics clear zone!).
///   - East Flur 3B (`x = 10.14..11.66, z = 0.14..1.36`): interior doormat, oiled-oak shoe bench
///     with white sneakers, vertical slatted oak coat panel + 5 brass hooks + framed entry mirror
///     flush along 28 cm party wall, intercom handset beside Door 3B, and vertical oak-slat Flur
///     room-divider screen (`x = 11.58..11.64, z = 0.28..1.22`).
inline void append_entry_vestibules_3a_and_3b(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float fy = kApartmentFloorSurfaceY;
  const float cy = kApartmentInteriorCeilingY;

  // --- A. WEST APARTMENT VESTIBULE (Flur 3A: x = 5.68..6.62, z = 0.14..0.82) ---
  // Walkable flat woven entry doormat directly inside West Entry Door 3A.
  mb.add_rounded_box(5.74f, fy, 0.18f, 6.48f, fy + 0.011f, 0.62f, 0.018f, 0.003f, 2,
                     kPebbledGymVinyl, 0.34f, 228u);
  mb.add_box(5.77f, fy + 0.011f, 0.21f, 6.45f, fy + 0.014f, 0.59f, kWovenRugTowel, 0.44f, 234u);
  // Wall-mounted oak coat rail, 4 satin-brass coat hooks & slim hat/key ledge on Kitchen pier (`x = 6.62`).
  mb.add_rounded_box(6.592f, 1.56f, 0.20f, 6.620f, 1.72f, 0.78f, 0.008f, 0.003f, 2,
                     kTurnedOakWood, 0.52f, 234u);
  mb.add_rounded_box(6.48f, 1.76f, 0.20f, 6.620f, 1.792f, 0.78f, 0.008f, 0.003f, 2,
                     kTurnedOakWood, 0.56f, 238u);
  for (float hz : {0.28f, 0.42f, 0.56f, 0.70f}) {
    mb.add_tube_path({{6.592f, 1.64f, hz}, {6.555f, 1.64f, hz}, {6.550f, 1.675f, hz}},
                     0.007f, 8, kBrushedChromeBrass, 0.24f, 244u);
  }
  // Slim oak shoe tray tucked flush along the Kitchen pier (`x = 6.42..6.62, z = 0.22..0.76`) + sneakers.
  mb.add_rounded_box(6.42f, fy, 0.22f, 6.618f, fy + 0.026f, 0.76f, 0.010f, 0.003f, 2,
                     kTurnedOakWood, 0.48f, 230u);
  append_guest_white_sneaker(mb, 6.515f, fy + 0.026f, 0.42f, kHalfPi + 0.08f);
  append_guest_white_sneaker(mb, 6.515f, fy + 0.026f, 0.58f, kHalfPi - 0.12f);
  // German wall intercom handset (`Tuersprechanlage`) on Kitchen pier facing `-X`.
  append_interior_intercom_x(mb, 6.620f, 0.30f, 1.34f, false);

  // --- B. EAST APARTMENT VESTIBULE (Flur 3B: x = 10.14..11.66, z = 0.14..1.22) ---
  // Walkable flat woven entry doormat directly inside East Entry Door 3B (`x = 10.28..11.14`).
  mb.add_rounded_box(10.34f, fy, 0.18f, 11.08f, fy + 0.011f, 0.64f, 0.018f, 0.003f, 2,
                     kPebbledGymVinyl, 0.34f, 228u);
  mb.add_box(10.37f, fy + 0.011f, 0.21f, 11.05f, fy + 0.014f, 0.61f, kWovenRugTowel, 0.44f, 234u);
  // Slim oiled-oak Flur shoe bench (`x = 10.15..10.46, z = 0.24..1.20, y = fy..0.44`) along 28 cm party wall.
  for (float lx : {10.18f, 10.42f}) {
    for (float lz : {0.28f, 1.16f}) {
      mb.add_vertical_frustum(lx, lz, fy, 0.415f, 0.014f, 0.017f, 10, kTurnedOakWood, 0.44f, 226u);
    }
  }
  mb.add_rounded_box(10.15f, 0.410f, 0.24f, 10.46f, 0.445f, 1.20f, 0.014f, 0.005f, 2,
                     kTurnedOakWood, 0.56f, 238u);
  // Slatted lower shoe rack (`y = 0.135..0.155`) holding white sneakers & woven key/scarf basket.
  for (int sl = 0; sl < 4; ++sl) {
    const float sx = 10.175f + static_cast<float>(sl) * 0.072f;
    mb.add_box(sx, 0.135f, 0.27f, sx + 0.048f, 0.154f, 1.17f, kTurnedOakWood, 0.50f, 230u);
  }
  append_guest_white_sneaker(mb, 10.31f, 0.154f, 0.50f, 0.08f);
  append_guest_white_sneaker(mb, 10.31f, 0.154f, 0.63f, -0.06f);
  mb.add_rounded_box(10.18f, 0.154f, 0.82f, 10.44f, 0.355f, 1.14f, 0.018f, 0.006f, 2,
                     kWovenRugTowel, 0.54f, 232u);
  // Vertical slatted oak coat panel (`x = 10.14..10.185, z = 0.26..1.18, y = 0.45..1.98`) + brass hooks + shelf.
  mb.add_box(10.142f, 0.45f, 0.26f, 10.162f, 1.98f, 1.18f, kDarkAnodizedMetal, 0.28f, 214u);
  for (int sl = 0; sl < 11; ++sl) {
    const float sz = 0.28f + static_cast<float>(sl) * 0.082f;
    mb.add_box(10.162f, 0.46f, sz, 10.186f, 1.97f, sz + 0.052f, kTurnedOakWood, 0.54f, 234u);
  }
  mb.add_rounded_box(10.162f, 1.94f, 0.26f, 10.36f, 1.975f, 1.18f, 0.010f, 0.004f, 2,
                     kTurnedOakWood, 0.56f, 238u);
  for (float hz : {0.80f, 0.91f, 1.02f, 1.13f}) {
    mb.add_tube_path({{10.184f, 1.66f, hz}, {10.228f, 1.66f, hz}, {10.234f, 1.695f, hz}},
                     0.0075f, 8, kBrushedChromeBrass, 0.24f, 244u);
  }
  // Framed vestibule entry mirror mounted on the coat panel (`z = 0.30..0.72, y = 0.86..1.84`).
  mb.add_box(10.184f, 0.86f, 0.30f, 10.208f, 1.84f, 0.72f, kTurnedOakWood, 0.26f, 232u);
  mb.add_box(10.208f, 0.89f, 0.33f, 10.215f, 1.81f, 0.69f, kSilveredMirror, 0.50f, 252u);
  // German wall intercom handset beside East Entry Door 3B (`x = 11.23, z = 0.14`).
  append_interior_intercom_z(mb, 11.23f, kApartmentExteriorWallThick, 1.34f, true);
  // Architectural vertical oiled-oak slat Flur divider screen (`x = 11.58..11.64, z = 0.20..1.10`)
  // delineating East Apartment's independent entry hallway while leaving wide circulation to Study & Wanddurchbruch.
  mb.add_box(11.58f, fy, 0.20f, 11.64f, fy + 0.042f, 1.10f, kTurnedOakWood, 0.28f, 232u);
  mb.add_box(11.58f, cy - 0.042f, 0.20f, 11.64f, cy, 1.10f, kTurnedOakWood, 0.28f, 232u);
  for (int i = 0; i < 7; ++i) {
    const float sz = 0.215f + static_cast<float>(i) * 0.138f;
    mb.add_rounded_box(11.584f, fy + 0.042f, sz, 11.636f, cy - 0.042f, sz + 0.042f,
                       0.005f, 0.002f, 2, kTurnedOakWood, 0.54f, 236u);
  }
}

// ============================================================================
// 7. Shared German Stairwell & Landing (Treppenhaus / Podest, z in [-2.85..0])
// ============================================================================

/// Helper: 3D dark anodized slate apartment number plaque (`Whg. 3A` or `Whg. 3B`) with
/// brushed-brass frame & raised 3D vector-stroke brass characters oriented left-to-right
/// when viewed from the stairwell (`z < 0`, looking `+Z`, where `+X` is left and `-X` is right).
inline void append_stairwell_unit_plaque_z(ApartmentMeshBuilder& mb,
                                           float cx,
                                           float cy,
                                           float z_wall,
                                           bool is_unit_b) {
  using namespace apartment_mat;
  const float hw = 0.135f, hh = 0.072f;
  const float z0 = z_wall - 0.014f, z1 = z_wall;
  // Dark slate backing plaque + brushed-brass perimeter trim border.
  mb.add_rounded_box(cx - hw, cy - hh, z0, cx + hw, cy + hh, z1, 0.008f, 0.003f, 2,
                     kDarkAnodizedMetal, 0.28f, 224u);
  const float zf0 = z0 - 0.006f, zf1 = z0;
  mb.add_box(cx - hw + 0.008f, cy + hh - 0.015f, zf0, cx + hw - 0.008f, cy + hh - 0.008f, zf1, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_box(cx - hw + 0.008f, cy - hh + 0.008f, zf0, cx + hw - 0.008f, cy - hh + 0.015f, zf1, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_box(cx - hw + 0.008f, cy - hh + 0.015f, zf0, cx - hw + 0.015f, cy + hh - 0.015f, zf1, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_box(cx + hw - 0.015f, cy - hh + 0.015f, zf0, cx + hw - 0.008f, cy + hh - 0.015f, zf1, kBrushedChromeBrass, 0.24f, 246u);

  // Subtle horizontal upper header bar representing "Whg." caption above the large "3A" / "3B".
  mb.add_box(cx - 0.045f, cy + 0.036f, zf0, cx + 0.045f, cy + 0.046f, zf1, kBrushedChromeBrass, 0.24f, 244u);

  // Raised 3D brass digit '3' on viewer-left (`+X` side: x in [cx + 0.010 .. cx + 0.082]).
  const float g_y0 = cy - 0.048f, g_y1 = cy + 0.024f, g_ym = 0.5f * (g_y0 + g_y1), st = 0.012f;
  const float d_r = cx + 0.012f, d_l = cx + 0.076f;  // Viewer-left is higher X, viewer-right is lower X.
  mb.add_box(d_r, g_y1 - st, zf0, d_l, g_y1, zf1, kBrushedChromeBrass, 0.24f, 248u);  // Top bar of '3'
  mb.add_box(d_r, g_ym - 0.5f * st, zf0, d_l - 0.012f, g_ym + 0.5f * st, zf1, kBrushedChromeBrass, 0.24f, 248u);  // Mid bar
  mb.add_box(d_r, g_y0, zf0, d_l, g_y0 + st, zf1, kBrushedChromeBrass, 0.24f, 248u);  // Bottom bar of '3'
  mb.add_box(d_r, g_y0 + st, zf0, d_r + st, g_y1 - st, zf1, kBrushedChromeBrass, 0.24f, 248u);  // Right vertical spine of '3'

  // Raised 3D brass letter 'A' or 'B' on viewer-right (`-X` side: x in [cx - 0.078 .. cx - 0.012]).
  const float c_r = cx - 0.076f, c_l = cx - 0.012f;
  if (!is_unit_b) {
    // Letter 'A': left leg (`c_l`), right leg (`c_r`), top apex bridge & crossbar.
    mb.add_box(c_l - st, g_y0, zf0, c_l, g_y1 - st, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r, g_y0, zf0, c_r + st, g_y1 - st, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r + 0.006f, g_y1 - st, zf0, c_l - 0.006f, g_y1, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r + st, g_ym - 0.010f, zf0, c_l - st, g_ym + 0.002f, zf1, kBrushedChromeBrass, 0.24f, 248u);
  } else {
    // Letter 'B': left vertical spine (`c_l`), top/mid/bottom bars & dual right lobes (`c_r`).
    mb.add_box(c_l - st, g_y0, zf0, c_l, g_y1, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r + 0.008f, g_y1 - st, zf0, c_l - st, g_y1, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r + 0.008f, g_ym - 0.5f * st, zf0, c_l - st, g_ym + 0.5f * st, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r + 0.008f, g_y0, zf0, c_l - st, g_y0 + st, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r, g_ym + 0.5f * st, zf0, c_r + st, g_y1 - st, zf1, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_box(c_r, g_y0 + st, zf0, c_r + st, g_ym - 0.5f * st, zf1, kBrushedChromeBrass, 0.24f, 248u);
  }
}

/// Helper: brushed-stainless stairwell doorbell & intercom panel (`Klingeltableau`) facing `-Z`.
inline void append_stairwell_bell_panel_z(ApartmentMeshBuilder& mb,
                                          float cx,
                                          float cy,
                                          float z_wall) {
  using namespace apartment_mat;
  const float z0 = z_wall - 0.022f, z1 = z_wall;
  mb.add_rounded_box(cx - 0.075f, cy - 0.125f, z0, cx + 0.075f, cy + 0.125f, z1,
                     0.008f, 0.003f, 2, kBrushedChromeBrass, 0.62f, 242u);
  // Perforated speaker grille bars in upper half.
  for (int i = 0; i < 4; ++i) {
    const float gy = cy + 0.042f + static_cast<float>(i) * 0.016f;
    mb.add_box(cx - 0.046f, gy, z0 - 0.005f, cx + 0.046f, gy + 0.006f, z0, kDarkAnodizedMetal, 0.28f, 218u);
  }
  // Illuminated amber doorbell button + brushed-brass nameplate bar in lower half.
  mb.add_box(cx - 0.048f, cy - 0.055f, z0 - 0.006f, cx + 0.016f, cy - 0.020f, z0, kGlazedPorcelain, 0.92f, 246u);
  mb.add_box(cx + 0.024f, cy - 0.050f, z0 - 0.010f, cx + 0.052f, cy - 0.024f, z0, kWarmPracticalLamp, 0.88f, 255u);
  mb.add_box(cx - 0.046f, cy - 0.095f, z0 - 0.006f, cx + 0.046f, cy - 0.075f, z0, kDarkAnodizedMetal, 0.28f, 224u);
}

/// Helper: merges `src` mesh into `dst` preserving all attributes & watertight topology.
inline void merge_bone_mesh_into(bs::anatomy::ProceduralBoneMesh& dst,
                                 const bs::anatomy::ProceduralBoneMesh& src) {
  const uint32_t base_v = static_cast<uint32_t>(dst.positions.size() / 3u);
  dst.positions.insert(dst.positions.end(), src.positions.begin(), src.positions.end());
  dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
  dst.vertex_material.insert(dst.vertex_material.end(), src.vertex_material.begin(), src.vertex_material.end());
  dst.vertex_uv.insert(dst.vertex_uv.end(), src.vertex_uv.begin(), src.vertex_uv.end());
  dst.vertex_ao.insert(dst.vertex_ao.end(), src.vertex_ao.begin(), src.vertex_ao.end());
  dst.indices.reserve(dst.indices.size() + src.indices.size());
  for (uint32_t idx : src.indices) dst.indices.push_back(base_v + idx);
}

/// Builds the strictly watertight (`open_edges == 0`) Shared German Apartment Stairwell &
/// Landing (`Treppenhaus` / Podest) outside the North entry facade:
///   - Footprint: `x in [5.35..11.45]` (6.10 m), `z in [-2.85..0.00]` (2.85 m),
///     vertical `y in [-1.55..2.80]` (2.64 m cut walls when `cutaway_ceiling == true`).
///   - Serves BOTH independent front doors: West `Whg. 3A` (`x = 5.68..6.54`) and
///     East `Whg. 3B` (`x = 10.28..11.14`), each with coir welcome mat, 3D brass plaque
///     (`3A`/`3B`), and doorbell/intercom panel.
///   - Honed dove-grey terrazzo landing (`z = -1.35..0.00`), West descending flight
///     (`7` steps + lower half-landing `y = -1.40`), East ascending flight (`7` steps +
///     upper half-landing `y = +1.40`), matte-charcoal anti-slip stair nosing on every tread,
///     steel balusters & oiled-oak handrails, tall North stairwell daylight window flanked by
///     twin 3x10 German glass-block (`Glasbausteine`) bays, shared dual stainless mailbox bank
///     + notice board, wall sconces, radiator & corner stairwell greenery.
inline bs::anatomy::ProceduralBoneMesh build_shared_stairwell_mesh_impl(bool cutaway_ceiling) {
  using namespace apartment_mat;
  // Two positive-space sub-builders keep every vertex strictly interior to
  // `[0..17.2] x [0..2.80] x [0..7.5]` before rigid translation (ZERO clamping, ZERO open edges!).
  constexpr float kShiftZ = 3.50f;
  constexpr float kShiftYLo = 1.60f;
  const float fy = kApartmentFloorSurfaceY;
  const float wall_top = cutaway_ceiling ? 2.64f : kApartmentInteriorCeilingY;
  const float sw_x0 = kStairwellMinX, sw_x1 = kStairwellMaxX;
  const float sw_wt = kStairwellWallThickM;
  const float ix0 = sw_x0 + sw_wt;         // 5.53 m (inner West stairwell wall face)
  const float ix1 = sw_x1 - sw_wt;         // 11.27 m (inner East stairwell wall face)
  const float sw_z0 = kStairwellMinZ;      // -2.85 m (outer North facade of stairwell)
  const float iz0 = sw_z0 + sw_wt;         // -2.67 m (inner North stairwell wall face)
  const float lz0 = kStairwellLandingMinZ; // -1.35 m (North edge of main Podest landing)
  const float pit_y = kStairwellPitMinY;   // -1.55 m (bottom of lower stair shaft pit)

  ApartmentMeshBuilder mb_up;
  mb_up.init("APT:SHARED_STAIRWELL", "Apt_SharedStairwell", MatKind::DentalCeramicCrown, 320.0f);
  ApartmentMeshBuilder mb_lo;
  mb_lo.init("APT:SHARED_STAIRWELL_LO", "Apt_SharedStairwellLo", MatKind::DentalCeramicCrown, 320.0f);

  auto Z = [](float z) noexcept -> float { return z + kShiftZ; };
  auto YL = [](float y) noexcept -> float { return y + kShiftYLo; };

  // ==========================================================================
  // PART 1 (mb_lo): Sub-Floor Landing Slabs, Deep Pit Walls & West Descending Flight
  // ==========================================================================
  // Structural concrete landing sub-slab (`y = -0.18..0.00`) + honed terrazzo top slab (`0.00..fy` in mb_up).
  mb_lo.add_box(sw_x0, YL(-0.18f), Z(lz0), sw_x1, YL(0.00f), Z(0.00f), kWallPlasterFine, 0.86f, 224u);
  // East stair shaft base floor slab under ascending flight (`x = 8.40..sw_x1, y = -0.18..0.00`).
  mb_lo.add_box(8.40f, YL(-0.18f), Z(sw_z0), sw_x1, YL(0.00f), Z(lz0), kWallPlasterFine, 0.86f, 220u);
  // Descending stairwell pit enclosure walls (`y = pit_y..0.00`) framing West drop cleanly.
  mb_lo.add_box(sw_x0, YL(pit_y), Z(sw_z0), ix0, YL(-0.18f), Z(lz0), kWallPlasterFine, 0.86f, 214u);
  mb_lo.add_box(sw_x0, YL(-0.18f), Z(sw_z0), ix0, YL(0.00f), Z(lz0), kWallPlasterFine, 0.86f, 222u);
  mb_lo.add_box(ix0, YL(pit_y), Z(sw_z0), 8.40f, YL(0.00f), Z(iz0), kWallPlasterFine, 0.86f, 216u);
  mb_lo.add_box(ix0, YL(pit_y), Z(lz0), 8.40f, YL(-0.18f), Z(lz0 + 0.14f), kWallPlasterFine, 0.86f, 212u);
  mb_lo.add_box(8.15f, YL(pit_y), Z(iz0), 8.40f, YL(0.00f), Z(lz0), kWallPlasterFine, 0.86f, 214u);

  // West Descending Stair Flight (`Abgang` to 2. OG): 7 concrete/terrazzo steps (`x = 8.15 -> 6.26`,
  // step run = 0.27 m, step rise = 0.175 m) terminating on lower Zwischenpodest at `y = -1.400 m`.
  constexpr int kSteps = 7;
  constexpr float kStepRun = 0.27f;
  constexpr float kStepRise = 0.175f;
  const float desc_x_start = 8.15f;
  const float stair_z0 = iz0 + 0.02f;   // -2.65 m
  const float stair_z1 = lz0 - 0.04f;   // -1.39 m (1.26 m wide flight!)
  for (int s = 0; s < kSteps; ++s) {
    const float sx1 = desc_x_start - static_cast<float>(s) * kStepRun;
    const float sx0 = sx1 - kStepRun;
    const float yt = -static_cast<float>(s + 1) * kStepRise;
    // Solid structural concrete riser/carriage block down to pit floor.
    mb_lo.add_box(sx0, YL(pit_y), Z(stair_z0), sx1, YL(yt - 0.036f), Z(stair_z1),
                  kWallPlasterFine, 0.86f, 218u);
    // Honed dove-grey terrazzo tread slab (`36 mm` thick) overhanging `+12 mm` toward `+X`.
    mb_lo.add_box(sx0, YL(yt - 0.036f), Z(stair_z0), sx1 + 0.012f, YL(yt), Z(stair_z1),
                  kLimestoneTile, 0.54f, 236u);
    // Crisp matte-charcoal anti-slip stair nosing inlay along the leading step edge.
    mb_lo.add_box(sx1 - 0.024f, YL(yt), Z(stair_z0 + 0.025f), sx1 + 0.008f, YL(yt + 0.005f), Z(stair_z1 - 0.025f),
                  kDarkAnodizedMetal, 0.28f, 224u);
  }
  // Lower Half-Landing (`Zwischenpodest unten`) at `x = 5.53..6.26, y = -1.400 m`.
  const float desc_land_x1 = desc_x_start - static_cast<float>(kSteps) * kStepRun;  // 6.26 m
  mb_lo.add_box(ix0, YL(pit_y), Z(stair_z0), desc_land_x1, YL(-1.436f), Z(stair_z1),
                kWallPlasterFine, 0.86f, 214u);
  mb_lo.add_box(ix0, YL(-1.436f), Z(stair_z0), desc_land_x1 + 0.012f, YL(-1.400f), Z(stair_z1),
                kLimestoneTile, 0.54f, 232u);
  mb_lo.add_box(desc_land_x1 - 0.024f, YL(-1.400f), Z(stair_z0 + 0.025f), desc_land_x1 + 0.008f, YL(-1.395f),
                Z(stair_z1 - 0.025f), kDarkAnodizedMetal, 0.28f, 222u);

  // Sloped wall-mounted oak handrail on North wall (`z = -2.61`) descending with the West flight.
  mb_lo.add_tube_path({{desc_x_start, YL(0.90f), Z(iz0 + 0.06f)},
                       {desc_land_x1, YL(-0.50f), Z(iz0 + 0.06f)},
                       {ix0 + 0.14f, YL(-0.50f), Z(iz0 + 0.06f)}},
                      0.022f, 12, kTurnedOakWood, 0.44f, 236u);
  for (int br = 0; br < 4; ++br) {
    const float f = static_cast<float>(br) / 3.0f;
    const float bx = desc_x_start + (desc_land_x1 - desc_x_start) * f;
    const float by = 0.90f + (-0.50f - 0.90f) * f;
    mb_lo.add_tube_path({{bx, YL(by - 0.02f), Z(iz0)}, {bx, YL(by - 0.02f), Z(iz0 + 0.06f)}},
                        0.009f, 8, kDarkAnodizedMetal, 0.28f, 226u);
  }

  // ==========================================================================
  // PART 2 (mb_up): Main Terrazzo Landing, Perimeter Walls, Window + Glass Blocks
  // ==========================================================================
  // 1. Honed dove-grey terrazzo/limestone Main Landing (`Hauptpodest`, `z = -1.35..0.00, y = 0..fy`).
  mb_up.add_box(ix0, 0.000f, Z(lz0), ix1, fy, Z(0.00f), kLimestoneTile, 0.54f, 242u);
  // Crisp leading nosing bar at top of West descending drop (`x = 8.15`).
  mb_up.add_box(8.146f, 0.000f, Z(stair_z0 + 0.025f), 8.180f, fy + 0.005f, Z(stair_z1 - 0.025f),
                kDarkAnodizedMetal, 0.28f, 226u);
  // Honed stone top surface on central landing spine between UP and DOWN flights (`x = 8.15..8.65`).
  mb_up.add_box(8.15f, 0.000f, Z(iz0), 8.65f, fy, Z(lz0), kLimestoneTile, 0.54f, 238u);

  // 2. Stairwell West & East Structural Enclosure Walls (`18 cm` masonry plaster) + recessed
  //    cutaway wall-top stone cap strips (`y = 2.635..2.655`, visible when `y > 2.66` ceiling is stripped).
  mb_up.add_box(sw_x0, 0.000f, Z(sw_z0), ix0, wall_top, Z(0.00f), kWallPlasterFine, 0.88f, 234u);
  mb_up.add_box(ix1, 0.000f, Z(sw_z0), sw_x1, wall_top, Z(0.00f), kWallPlasterFine, 0.88f, 234u);
  if (!cutaway_ceiling) {
    mb_up.add_box(sw_x0 + 0.022f, 2.635f, Z(sw_z0 + 0.022f), ix0 - 0.022f, 2.655f, Z(-0.022f),
                  kLimestoneTile, 0.50f, 226u);
    mb_up.add_box(ix1 + 0.022f, 2.635f, Z(sw_z0 + 0.022f), sw_x1 - 0.022f, 2.655f, Z(-0.022f),
                  kLimestoneTile, 0.50f, 226u);
    mb_up.add_box(ix0, 2.635f, Z(sw_z0 + 0.022f), ix1, 2.655f, Z(iz0 - 0.022f),
                  kLimestoneTile, 0.50f, 226u);
  }
  // Stone skirting baseboards on West & East stairwell landing walls.
  mb_up.add_box(ix0, fy, Z(lz0), ix0 + 0.014f, fy + 0.085f, Z(0.00f), kLimestoneTile, 0.52f, 228u);
  mb_up.add_box(ix1 - 0.014f, fy, Z(lz0), ix1, fy + 0.085f, Z(0.00f), kLimestoneTile, 0.52f, 228u);

  // 3. North Stairwell Exterior Facade Wall (`z = -2.85..-2.67`) with Tall Clear Window Bay +
  //    Flanking Architectural German Glass-Block Columns (`Glasbausteine`)!
  const float win_y0 = 0.68f, win_y1 = std::min(2.48f, wall_top - 0.14f);
  const float gb_y0 = 0.46f, gb_y1 = win_y1;
  // Solid wall piers around West glass blocks (`5.75..6.35`), Center window (`6.50..10.30`), East glass blocks (`10.45..11.05`).
  mb_up.add_box(ix0, 0.000f, Z(sw_z0), 5.75f, wall_top, Z(iz0), kWallPlasterFine, 0.88f, 234u);
  mb_up.add_box(6.35f, 0.000f, Z(sw_z0), 6.50f, wall_top, Z(iz0), kWallPlasterFine, 0.88f, 234u);
  mb_up.add_box(10.30f, 0.000f, Z(sw_z0), 10.45f, wall_top, Z(iz0), kWallPlasterFine, 0.88f, 234u);
  mb_up.add_box(11.05f, 0.000f, Z(sw_z0), ix1, wall_top, Z(iz0), kWallPlasterFine, 0.88f, 234u);
  // Spandrel aprons below & lintel headers above window and glass-block columns.
  mb_up.add_box(5.75f, 0.000f, Z(sw_z0), 6.35f, gb_y0, Z(iz0), kWallPlasterFine, 0.88f, 232u);
  mb_up.add_box(5.75f, gb_y1, Z(sw_z0), 6.35f, wall_top, Z(iz0), kWallPlasterFine, 0.88f, 232u);
  mb_up.add_box(6.50f, 0.000f, Z(sw_z0), 10.30f, win_y0, Z(iz0), kWallPlasterFine, 0.88f, 232u);
  mb_up.add_box(6.50f, win_y1, Z(sw_z0), 10.30f, wall_top, Z(iz0), kWallPlasterFine, 0.88f, 232u);
  mb_up.add_box(10.45f, 0.000f, Z(sw_z0), 11.05f, gb_y0, Z(iz0), kWallPlasterFine, 0.88f, 232u);
  mb_up.add_box(10.45f, gb_y1, Z(sw_z0), 11.05f, wall_top, Z(iz0), kWallPlasterFine, 0.88f, 232u);

  // Central 3-pane German stairwell daylight window (`x = 6.50..10.30, y = 0.68..2.48`) w/ limestone sill.
  const float fw = 0.042f, zm_w = Z(sw_z0 + 0.068f);
  mb_up.add_box(6.50f, win_y0, Z(sw_z0 + 0.02f), 10.30f, win_y0 + fw, Z(iz0 - 0.02f), kDarkAnodizedMetal, 0.28f, 226u);
  mb_up.add_box(6.50f, win_y1 - fw, Z(sw_z0 + 0.02f), 10.30f, win_y1, Z(iz0 - 0.02f), kDarkAnodizedMetal, 0.28f, 226u);
  mb_up.add_box(6.50f, win_y0 + fw, Z(sw_z0 + 0.02f), 6.50f + fw, win_y1 - fw, Z(iz0 - 0.02f), kDarkAnodizedMetal, 0.28f, 226u);
  mb_up.add_box(10.30f - fw, win_y0 + fw, Z(sw_z0 + 0.02f), 10.30f, win_y1 - fw, Z(iz0 - 0.02f), kDarkAnodizedMetal, 0.28f, 226u);
  mb_up.add_rounded_box(6.46f, win_y0 - 0.026f, Z(iz0 - 0.04f), 10.34f, win_y0 + 0.010f, Z(iz0 + 0.042f),
                        0.008f, 0.004f, 2, kLimestoneTile, 0.62f, 238u);
  for (int p = 0; p < 3; ++p) {
    const float px0 = (p == 0) ? (6.50f + fw) : (6.50f + (10.30f - 6.50f) * static_cast<float>(p) / 3.0f + 0.014f);
    const float px1 = (p == 2) ? (10.30f - fw) : (6.50f + (10.30f - 6.50f) * static_cast<float>(p + 1) / 3.0f - 0.014f);
    mb_up.add_box(px0, win_y0 + fw, zm_w - 0.005f, px1, win_y1 - fw, zm_w + 0.005f, kClearArchGlass, 0.50f, 250u);
    if (p < 2) {
      const float mx = 6.50f + (10.30f - 6.50f) * static_cast<float>(p + 1) / 3.0f;
      mb_up.add_box(mx - 0.014f, win_y0 + fw, Z(sw_z0 + 0.03f), mx + 0.014f, win_y1 - fw, Z(iz0 - 0.03f),
                    kDarkAnodizedMetal, 0.28f, 224u);
    }
  }
  // Horizontal transom bar across upper third of stairwell window.
  const float tr_y = win_y0 + (win_y1 - win_y0) * 0.68f;
  mb_up.add_box(6.50f + fw, tr_y - 0.013f, Z(sw_z0 + 0.03f), 10.30f - fw, tr_y + 0.013f, Z(iz0 - 0.03f),
                kDarkAnodizedMetal, 0.28f, 224u);

  // Twin flanking architectural German Glass-Block Bays (`Glasbausteine`: 3 cols x 10 rows each!).
  auto add_glass_block_bay = [&](float bx0, float bx1) {
    constexpr int kCols = 3, kRows = 10;
    const float cw = (bx1 - bx0) / static_cast<float>(kCols);
    const float ch = (gb_y1 - gb_y0) / static_cast<float>(kRows);
    const float m_half = 0.009f;
    // Mortar grid bars between glass blocks.
    for (int c = 1; c < kCols; ++c) {
      const float mx = bx0 + static_cast<float>(c) * cw;
      mb_up.add_box(mx - m_half, gb_y0, Z(sw_z0 + 0.035f), mx + m_half, gb_y1, Z(iz0 - 0.035f),
                    kWallPlasterFine, 0.90f, 228u);
    }
    for (int r = 1; r < kRows; ++r) {
      const float my = gb_y0 + static_cast<float>(r) * ch;
      mb_up.add_box(bx0, my - m_half, Z(sw_z0 + 0.035f), bx1, my + m_half, Z(iz0 - 0.035f),
                    kWallPlasterFine, 0.90f, 228u);
    }
    // Thick architectural molded glass blocks seated cleanly inside mortar cells.
    for (int r = 0; r < kRows; ++r) {
      const float cy0 = gb_y0 + static_cast<float>(r) * ch + m_half;
      const float cy1 = gb_y0 + static_cast<float>(r + 1) * ch - m_half;
      for (int c = 0; c < kCols; ++c) {
        const float cx0 = bx0 + static_cast<float>(c) * cw + m_half;
        const float cx1 = bx0 + static_cast<float>(c + 1) * cw - m_half;
        mb_up.add_box(cx0, cy0, Z(sw_z0 + 0.048f), cx1, cy1, Z(iz0 - 0.048f),
                      kClearArchGlass, 0.50f, 246u);
      }
    }
  };
  add_glass_block_bay(5.75f, 6.35f);
  add_glass_block_bay(10.45f, 11.05f);

  // ==========================================================================
  // PART 3 (mb_up): East Ascending Stair Flight (`Aufgang`) + Balustrades & Handrails
  // ==========================================================================
  const float asc_x_start = 8.65f;
  for (int s = 0; s < kSteps; ++s) {
    const float sx0 = asc_x_start + static_cast<float>(s) * kStepRun;
    const float sx1 = sx0 + kStepRun;
    const float yt = static_cast<float>(s + 1) * kStepRise;
    // Solid architectural concrete stair carriage/riser grounded cleanly to y = 0.00.
    mb_up.add_box(sx0, 0.000f, Z(stair_z0), sx1, yt - 0.036f, Z(stair_z1),
                  kWallPlasterFine, 0.88f, 232u);
    // Honed dove-grey terrazzo tread slab overhanging `-12 mm` toward `-X`.
    mb_up.add_box(sx0 - 0.012f, yt - 0.036f, Z(stair_z0), sx1, yt, Z(stair_z1),
                  kLimestoneTile, 0.54f, 240u);
    // Matte-charcoal anti-slip stair nosing inlay bar on every ascending step.
    mb_up.add_box(sx0 - 0.008f, yt, Z(stair_z0 + 0.025f), sx0 + 0.024f, yt + 0.005f, Z(stair_z1 - 0.025f),
                  kDarkAnodizedMetal, 0.28f, 224u);
  }
  // Upper Half-Landing (`Zwischenpodest oben`) at `x = 10.54..11.27, y = +1.400 m`.
  const float asc_land_x0 = asc_x_start + static_cast<float>(kSteps) * kStepRun;  // 10.54 m
  mb_up.add_box(asc_land_x0, 0.000f, Z(stair_z0), ix1, 1.364f, Z(stair_z1),
                kWallPlasterFine, 0.88f, 228u);
  mb_up.add_box(asc_land_x0 - 0.012f, 1.364f, Z(stair_z0), ix1, 1.400f, Z(stair_z1),
                kLimestoneTile, 0.54f, 242u);
  mb_up.add_box(asc_land_x0 - 0.008f, 1.400f, Z(stair_z0 + 0.025f), asc_land_x0 + 0.024f, 1.405f,
                Z(stair_z1 - 0.025f), kDarkAnodizedMetal, 0.28f, 224u);

  // Protective Horizontal Landing Balustrade guarding the West descending stair drop (`z = -1.37`).
  const float r_z = Z(lz0 - 0.025f);
  for (float px : {ix0 + 0.04f, 6.84f, 8.13f}) {
    mb_up.add_box(px - 0.018f, fy, r_z - 0.018f, px + 0.018f, 0.945f, r_z + 0.018f,
                  kDarkAnodizedMetal, 0.28f, 228u);
  }
  mb_up.add_box(ix0 + 0.04f, 0.075f, r_z - 0.012f, 8.13f, 0.105f, r_z + 0.012f, kDarkAnodizedMetal, 0.28f, 224u);
  mb_up.add_box(ix0 + 0.04f, 0.910f, r_z - 0.014f, 8.13f, 0.942f, r_z + 0.014f, kDarkAnodizedMetal, 0.28f, 228u);
  mb_up.add_rounded_box(ix0 + 0.01f, 0.942f, r_z - 0.028f, 8.16f, 0.988f, r_z + 0.028f,
                        0.010f, 0.005f, 2, kTurnedOakWood, 0.44f, 240u);
  for (float bx = ix0 + 0.18f; bx < 8.05f; bx += 0.145f) {
    if (std::fabs(bx - 6.84f) < 0.05f) continue;
    mb_up.add_box(bx - 0.007f, 0.105f, r_z - 0.007f, bx + 0.007f, 0.910f, r_z + 0.007f,
                  kDarkAnodizedMetal, 0.28f, 226u);
  }

  // Ascending Sloped Steel & Oiled-Oak Balustrade climbing East flight (`x = 8.65..11.24, z = -1.39`).
  const float ar_z = Z(stair_z1);
  // Major stanchion newel posts (bottom, mid-flight, upper-landing corner & East wall anchor).
  mb_up.add_box(8.65f - 0.018f, fy, ar_z - 0.018f, 8.65f + 0.018f, 0.96f, ar_z + 0.018f, kDarkAnodizedMetal, 0.28f, 228u);
  mb_up.add_box(9.60f - 0.016f, 0.62f, ar_z - 0.016f, 9.60f + 0.016f, 1.66f, ar_z + 0.016f, kDarkAnodizedMetal, 0.28f, 228u);
  mb_up.add_box(asc_land_x0 - 0.018f, 1.40f, ar_z - 0.018f, asc_land_x0 + 0.018f, 2.34f, ar_z + 0.018f, kDarkAnodizedMetal, 0.28f, 228u);
  mb_up.add_box(ix1 - 0.05f, 1.40f, ar_z - 0.016f, ix1 - 0.018f, 2.34f, ar_z + 0.016f, kDarkAnodizedMetal, 0.28f, 228u);
  // Vertical steel balusters rising from every ascending step & across upper landing.
  for (int s = 0; s < kSteps; ++s) {
    const float bx = asc_x_start + (static_cast<float>(s) + 0.5f) * kStepRun;
    const float yb = static_cast<float>(s + 1) * kStepRise;
    const float yt = 0.96f + ((bx - asc_x_start) / (asc_land_x0 - asc_x_start)) * (2.34f - 0.96f);
    mb_up.add_box(bx - 0.007f, yb, ar_z - 0.007f, bx + 0.007f, yt, ar_z + 0.007f, kDarkAnodizedMetal, 0.28f, 226u);
  }
  for (float bx = asc_land_x0 + 0.14f; bx < ix1 - 0.08f; bx += 0.145f) {
    mb_up.add_box(bx - 0.007f, 1.40f, ar_z - 0.007f, bx + 0.007f, 2.34f, ar_z + 0.007f, kDarkAnodizedMetal, 0.28f, 226u);
  }
  // Continuous sloped oiled-oak ascending handrail + steel sub-rail.
  mb_up.add_tube_path({{asc_x_start, 0.97f, ar_z}, {asc_land_x0, 2.35f, ar_z}, {ix1 - 0.03f, 2.35f, ar_z}},
                      0.024f, 12, kTurnedOakWood, 0.44f, 240u);
  mb_up.add_tube_path({{asc_x_start, 0.92f, ar_z}, {asc_land_x0, 2.30f, ar_z}, {ix1 - 0.03f, 2.30f, ar_z}},
                      0.011f, 10, kDarkAnodizedMetal, 0.28f, 226u);
  // Wall-mounted oak handrail on North wall (`z = -2.61`) climbing parallel to East ascending flight.
  mb_up.add_tube_path({{asc_x_start, 0.92f, Z(iz0 + 0.06f)},
                       {asc_land_x0, 2.30f, Z(iz0 + 0.06f)},
                       {ix1 - 0.12f, 2.30f, Z(iz0 + 0.06f)}},
                      0.022f, 12, kTurnedOakWood, 0.44f, 238u);
  // Central dividing bridge rail between West descending & East ascending stair throats (`x = 8.15..8.65`).
  mb_up.add_box(8.15f, fy, Z(lz0 - 0.04f), 8.65f, 0.94f, Z(lz0 - 0.01f), kDarkAnodizedMetal, 0.28f, 224u);
  mb_up.add_rounded_box(8.13f, 0.94f, Z(lz0 - 0.055f), 8.67f, 0.988f, Z(lz0 + 0.005f),
                        0.008f, 0.004f, 2, kTurnedOakWood, 0.44f, 240u);

  // ==========================================================================
  // PART 4 (mb_up): Welcome Mats, Whg. 3A & 3B Plaques, Bells, Mailboxes & Sconces
  // ==========================================================================
  // 1. Dark woven coir welcome mats outside BOTH independent apartment entry doors!
  auto add_welcome_mat = [&](float mx0, float mx1) {
    mb_up.add_rounded_box(mx0, fy, Z(-0.56f), mx1, fy + 0.014f, Z(-0.08f), 0.018f, 0.004f, 2,
                          kPebbledGymVinyl, 0.34f, 224u);
    mb_up.add_box(mx0 + 0.036f, fy + 0.014f, Z(-0.525f), mx1 - 0.036f, fy + 0.018f, Z(-0.115f),
                  kWovenRugTowel, 0.42f, 232u);
  };
  add_welcome_mat(kWestEntryDoorMinX + 0.06f, kWestEntryDoorMaxX - 0.06f);  // Outside Whg. 3A
  add_welcome_mat(kEastEntryDoorMinX + 0.06f, kEastEntryDoorMaxX - 0.06f);  // Outside Whg. 3B

  // 2. 3D Apartment Number Plaques (`Whg. 3A` & `Whg. 3B`) + Doorbell/Intercom Panels (`Klingeltableaus`).
  append_stairwell_unit_plaque_z(mb_up, 6.76f, 1.66f, Z(0.00f), false);   // Whg. 3A beside West door
  append_stairwell_unit_plaque_z(mb_up, 10.04f, 1.66f, Z(0.00f), true);   // Whg. 3B beside East door
  append_stairwell_bell_panel_z(mb_up, 6.76f, 1.35f, Z(0.00f));           // West door bell/intercom
  append_stairwell_bell_panel_z(mb_up, 10.04f, 1.35f, Z(0.00f));          // East door bell/intercom

  // 3. Shared Dual Brushed-Stainless German Mailbox Bank (`Briefkastenanlage 3A | 3B`) & Notice Board
  //    mounted on solid landing pier (`x = 8.94..9.74`, strictly clear of Kitchen window `x <= 8.80`!).
  mb_up.add_rounded_box(8.94f, 1.12f, Z(-0.135f), 9.74f, 1.48f, Z(0.00f), 0.008f, 0.003f, 2,
                        kBrushedChromeBrass, 0.62f, 240u);
  mb_up.add_box(9.335f, 1.13f, Z(-0.140f), 9.345f, 1.47f, Z(-0.132f), kDarkAnodizedMetal, 0.28f, 214u);
  for (float mx : {9.14f, 9.54f}) {
    // Mail flap slot, nameplate holder & brass lock cylinder per apartment unit.
    mb_up.add_box(mx - 0.145f, 1.38f, Z(-0.142f), mx + 0.145f, 1.425f, Z(-0.134f), kDarkAnodizedMetal, 0.28f, 222u);
    mb_up.add_box(mx - 0.085f, 1.29f, Z(-0.140f), mx + 0.085f, 1.33f, Z(-0.134f), kGlazedPorcelain, 0.94f, 246u);
    mb_up.add_lathe_oriented({mx + 0.12f, 1.22f, Z(-0.136f)}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
                             {0.0f, 1.0f, 0.0f}, {{0.0f, 0.0f, 0.0f}, {0.0f, 0.010f, 0.010f},
                             {0.008f, 0.009f, 0.009f}, {0.008f, 0.0f, 0.0f}}, 10, kBrushedChromeBrass, 0.24f, 246u);
  }
  // Framed stairwell building notice board (`Hausordnung / Schwarzes Brett`) above mailbox bank.
  mb_up.add_box(8.98f, 1.56f, Z(-0.032f), 9.70f, 2.02f, Z(0.00f), kDarkAnodizedMetal, 0.28f, 226u);
  mb_up.add_box(9.01f, 1.59f, Z(-0.036f), 9.67f, 1.99f, Z(-0.030f), kGlazedPorcelain, 0.92f, 242u);
  mb_up.add_box(9.06f, 1.66f, Z(-0.040f), 9.31f, 1.94f, Z(-0.036f), kWallPlasterFine, 0.96f, 246u);
  mb_up.add_box(9.37f, 1.70f, Z(-0.040f), 9.62f, 1.94f, Z(-0.036f), kLinenFabric, 0.84f, 244u);

  // 4. Warm Architectural Stairwell Wall Sconces + Compact Landing Corner Planter.
  auto add_sconce_x = [&](float x_wall, float cz, float cy, bool faces_pos_x) {
    const float d = faces_pos_x ? 1.0f : -1.0f;
    mb_up.add_box(std::min(x_wall, x_wall + d * 0.024f), cy - 0.14f, cz - 0.045f,
                  std::max(x_wall, x_wall + d * 0.024f), cy + 0.14f, cz + 0.045f, kDarkAnodizedMetal, 0.28f, 228u);
    mb_up.add_rounded_box(std::min(x_wall + d * 0.024f, x_wall + d * 0.088f), cy - 0.11f, cz - 0.036f,
                          std::max(x_wall + d * 0.024f, x_wall + d * 0.088f), cy + 0.11f, cz + 0.036f,
                          0.012f, 0.005f, 2, kWarmPracticalLamp, 0.88f, 255u);
  };
  add_sconce_x(ix0, Z(-0.68f), 2.08f, true);
  add_sconce_x(ix1, Z(-0.68f), 2.08f, false);
  // Potted stairwell landing greenery cleanly in SE corner (11.06, -1.08), clear of Door 3B & stairs.
  botanical::append_lush_monstera_ficus_plant(mb_up, 11.04f, fy, Z(-1.08f), 0.56f, false, kTerracottaPot);

  // 5. Optional Closed Stairwell Ceiling Slab & Downlights (omitted when `cutaway_ceiling == true`).
  if (!cutaway_ceiling) {
    mb_up.add_box(sw_x0, kApartmentInteriorCeilingY, Z(sw_z0), sw_x1, kApartmentCeilingY, Z(0.00f),
                  kWallPlasterFine, 0.94f, 244u);
    for (float lx : {6.45f, 8.40f, 10.35f}) {
      mb_up.add_oval_ring_oriented({lx, kApartmentInteriorCeilingY - 0.014f, Z(-0.68f)},
                                   {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                   0.0f, 0.0f, 0.014f, 0.068f, 0.068f, 0.048f, 0.048f, 18,
                                   kDarkAnodizedMetal, 0.28f);
      mb_up.add_vertical_frustum(lx, Z(-0.68f), kApartmentInteriorCeilingY - 0.012f,
                                 kApartmentInteriorCeilingY, 0.047f, 0.047f, 16,
                                 kWarmPracticalLamp, 0.88f, 255u);
    }
  }

  // Translate `mb_up` back by `-kShiftZ` and `mb_lo` back by `(-kShiftYLo, -kShiftZ)`, then merge!
  const size_t nv_up = mb_up.mesh.positions.size() / 3u;
  for (size_t i = 0u; i < nv_up; ++i) mb_up.mesh.positions[i * 3u + 2u] -= kShiftZ;
  const size_t nv_lo = mb_lo.mesh.positions.size() / 3u;
  for (size_t i = 0u; i < nv_lo; ++i) {
    mb_lo.mesh.positions[i * 3u + 1u] -= kShiftYLo;
    mb_lo.mesh.positions[i * 3u + 2u] -= kShiftZ;
  }
  merge_bone_mesh_into(mb_up.mesh, mb_lo.mesh);
  return std::move(mb_up.mesh);
}

}  // namespace bs::scene::detail::guest_wardrobe
