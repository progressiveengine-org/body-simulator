// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Kitchen & Bathroom Editorial Prop Builders
 * (`bs::scene::detail::kb_props`, C++20/C++23).
 *
 * Synthesizes strictly watertight (`open_edges == 0`), outward-wound procedural
 * kitchen and spa bathroom storytelling details stamped with
 * `bs::scene::apartment_mat` material IDs (240..254) and calibrated ceramic/clay
 * accents. Strictly English ASCII only. Never uses unary `-` on 3D vectors.
 * Compiles identically under BS_EDITION_FULL=1 and BS_EDITION_FULL=0.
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

namespace bs::scene::detail::kb_props {

// ============================================================================
// Shared Watertight Sculpting Helpers
// ============================================================================

/// Watertight draped cloth shell from `eval_pt_thk(u, v) -> {outer_pos, thickness}`
/// where `cross(dv, du)` points strictly outward, with subtle per-fold cavity AO.
template <typename EvalFn>
inline void add_draped_towel_shell(ApartmentMeshBuilder& mb, int nu, int nv,
                                   EvalFn&& eval_pt_thk, uint8_t mat_id,
                                   float u_tag, uint8_t ao_base) {
  const int w = nu + 1, h = nv + 1;
  const size_t n = static_cast<size_t>(w * h);
  std::vector<F3> pt(n), pb(n);
  std::vector<float> thk(n);
  std::vector<uint8_t> ao_t(n, ao_base);
  std::vector<uint8_t> ao_b(n, static_cast<uint8_t>(ao_base > 16u ? ao_base - 16u : ao_base));
  for (int iv = 0; iv <= nv; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(nv);
    for (int iu = 0; iu <= nu; ++iu) {
      const float u = static_cast<float>(iu) / static_cast<float>(nu);
      const auto [pos, tk] = eval_pt_thk(u, v);
      const size_t idx = static_cast<size_t>(iv * w + iu);
      pt[idx] = pos;
      thk[idx] = std::max(0.0045f, tk);
      const float fold_ao = 7.0f * std::sin(u * 3.0f * kPi) * std::sin(v * kPi);
      ao_t[idx] = static_cast<uint8_t>(std::clamp(static_cast<int>(ao_base) + static_cast<int>(fold_ao), 196, 250));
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
  microprops::emit_two_sided_grid_ao(mb, w, h, pt, pb, ao_t, ao_b, mat_id, u_tag, false);
}

/// Sculpted Boston-round apothecary pump bottle with curved shoulder, optional optical clear glass
/// shell revealing inner amber liquid soap & dip tube, minimalist paper label & metal pump.
inline void add_apothecary_pump_bottle(ApartmentMeshBuilder& mb, float cx, float y0, float cz,
                                       float radius, float body_h, float nozzle_yaw_rad,
                                       uint8_t body_mat, float body_u,
                                       uint8_t pump_mat, float pump_u, bool add_label = true,
                                       bool translucent_glass = false) {
  using namespace apartment_mat;
  const float r = std::max(0.018f, radius), h = std::max(0.095f, body_h), rn = r * 0.40f;
  if (translucent_glass) {
    // Inner glowing amber/honey liquid soap volume (fills 72% of bottle with gentle capillary meniscus).
    const float rlq = r * 0.82f;
    const float y_l0 = y0 + 0.008f;
    const float y_l1 = y0 + h * 0.64f;
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y_l0, 0.0f, 0.0f}, {y_l0, rlq * 0.94f, rlq * 0.94f}, {y_l0 + 0.005f, rlq, rlq},
         {y_l1, rlq, rlq}, {y_l1 + 0.0025f, rlq * 0.96f, rlq * 0.96f},
         {y_l1 - 0.0010f, rlq * 0.45f, rlq * 0.45f}, {y_l1 - 0.0015f, 0.0f, 0.0f}},
        20, kTurnedOakWood, 0.36f, 240u);
    // Visible vertical translucent pump dip-tube descending through the glass body to the base.
    mb.add_vertical_frustum(cx, cz, y0 + 0.010f, y0 + h, 0.0024f, 0.0024f, 8, kGlazedPorcelain, 0.90f, 242u);
    // Thick-walled optical clear glass Boston-round bottle (`kClearArchGlass`).
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0, 0.0f, 0.0f}, {y0, r * 0.94f, r * 0.94f}, {y0 + 0.007f, r, r},
         {y0 + h * 0.68f, r, r}, {y0 + h * 0.80f, r * 0.82f, r * 0.82f},
         {y0 + h * 0.89f, rn * 1.12f, rn * 1.12f}, {y0 + h, rn, rn}, {y0 + h, 0.0f, 0.0f}},
        24, kClearArchGlass, 0.50f, 248u);
  } else {
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0, 0.0f, 0.0f}, {y0, r * 0.94f, r * 0.94f}, {y0 + 0.006f, r, r},
         {y0 + h * 0.68f, r, r}, {y0 + h * 0.80f, r * 0.82f, r * 0.82f},
         {y0 + h * 0.89f, rn * 1.12f, rn * 1.12f}, {y0 + h, rn, rn}, {y0 + h, 0.0f, 0.0f}},
        22, body_mat, body_u, 240u);
  }
  if (add_label) {
    const float rl = r + 0.0009f, yl0 = y0 + h * 0.22f, yl1 = y0 + h * 0.56f;
    mb.add_vertical_frustum(cx, cz, yl0, yl1, rl, rl, 20, kWallPlasterFine, 0.95f, 245u);
    mb.add_vertical_frustum(cx, cz, yl0 + (yl1 - yl0) * 0.66f, yl0 + (yl1 - yl0) * 0.72f,
                            rl + 0.0004f, rl + 0.0004f, 18, kDarkAnodizedMetal, 0.28f, 232u);
  }
  const float yc0 = y0 + h - 0.003f, yc1 = y0 + h + 0.014f, y_top = yc1 + 0.026f;
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{yc0, 0.0f, 0.0f}, {yc0, rn * 1.20f, rn * 1.20f}, {yc1, rn * 1.16f, rn * 1.16f},
       {yc1 + 0.003f, rn * 0.78f, rn * 0.78f}, {yc1 + 0.003f, 0.0f, 0.0f}},
      18, pump_mat, pump_u, 244u);
  mb.add_vertical_frustum(cx, cz, yc1, y_top - 0.004f, rn * 0.42f, rn * 0.40f, 12, pump_mat, pump_u, 244u);
  mb.add_vertical_frustum(cx, cz, y_top - 0.006f, y_top + 0.005f, rn * 0.88f, rn * 0.82f, 14, pump_mat, pump_u, 246u);
  const float nx = std::cos(nozzle_yaw_rad), nz = std::sin(nozzle_yaw_rad);
  mb.add_tapered_tube_path(
      {{cx + nx * (rn * 0.40f), y_top, cz + nz * (rn * 0.40f)},
       {cx + nx * (r * 0.86f), y_top - 0.001f, cz + nz * (r * 0.86f)},
       {cx + nx * (r * 1.22f), y_top - 0.009f, cz + nz * (r * 1.22f)}},
      {0.0042f, 0.0036f, 0.0028f}, 8, pump_mat, pump_u, 244u);
}

// ============================================================================
// PART A: Kitchen Storytelling & Architectural Craft (Shot 05)
// ============================================================================

/// 1. Induction Cooktop Cookware: Matte-enamel sage cast-iron Dutch oven with
///    domed lid, side loop handles & brushed-brass lid knob + copper/stainless
///    saucepan with long angled riveted handle.
inline void append_kitchen_cookware_on_cooktop(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float y0 = kKitchenCounterHeightM + 0.0115f;

  // A1. Matte-enamel sage cast-iron Dutch oven on back-left burner (9.62, 1.96).
  {
    const float cx = 9.62f, cz = 1.96f;
    mb.add_vertical_frustum(cx, cz, y0, y0 + 0.005f, 0.094f, 0.097f, 26, kDarkAnodizedMetal, 0.28f, 224u);
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0 + 0.004f, 0.0f, 0.0f}, {y0 + 0.004f, 0.097f, 0.097f}, {y0 + 0.022f, 0.107f, 0.107f},
         {y0 + 0.068f, 0.111f, 0.111f}, {y0 + 0.096f, 0.113f, 0.113f}, {y0 + 0.102f, 0.117f, 0.117f},
         {y0 + 0.104f, 0.112f, 0.112f}, {y0 + 0.100f, 0.104f, 0.104f}, {y0 + 0.100f, 0.0f, 0.0f}},
        28, kAccentCeramic, 0.56f, 240u);
    mb.add_oval_ring_oriented({cx, y0 + 0.103f, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                              0.0f, -0.0020f, 0.0020f, 0.1175f, 0.1175f, 0.1105f, 0.1105f, 26,
                              kDarkAnodizedMetal, 0.26f);
    // Concentric stepped domed lid + turned brushed-brass lid knob (`u = 0.24`).
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0 + 0.103f, 0.0f, 0.0f}, {y0 + 0.103f, 0.116f, 0.116f}, {y0 + 0.110f, 0.114f, 0.114f},
         {y0 + 0.116f, 0.098f, 0.098f}, {y0 + 0.120f, 0.094f, 0.094f}, {y0 + 0.126f, 0.072f, 0.072f},
         {y0 + 0.130f, 0.066f, 0.066f}, {y0 + 0.136f, 0.036f, 0.036f}, {y0 + 0.139f, 0.016f, 0.016f},
         {y0 + 0.139f, 0.0f, 0.0f}},
        28, kAccentCeramic, 0.56f, 244u);
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0 + 0.137f, 0.0f, 0.0f}, {y0 + 0.137f, 0.014f, 0.014f}, {y0 + 0.141f, 0.013f, 0.013f},
         {y0 + 0.146f, 0.0085f, 0.0085f}, {y0 + 0.151f, 0.0095f, 0.0095f}, {y0 + 0.155f, 0.0180f, 0.0180f},
         {y0 + 0.161f, 0.0185f, 0.0185f}, {y0 + 0.164f, 0.0155f, 0.0155f}, {y0 + 0.164f, 0.0f, 0.0f}},
        20, kBrushedChromeBrass, 0.24f, 248u);
    // Two sculpted D-shaped enameled side loop handles.
    const float ch = std::cos(-0.22f), sh = std::sin(-0.22f);
    const F3 h_ax{sh, 0.0f, ch}, h_side{ch, 0.0f, -sh};
    for (float sg : {-1.0f, 1.0f}) {
      auto hp = [&](float r_out, float lat, float dy) -> F3 {
        return add3({cx, y0 + dy, cz}, add3(mul3(h_ax, sg * r_out), mul3(h_side, lat)));
      };
      mb.add_tapered_tube_path(
          {hp(0.106f, -0.028f, 0.086f), hp(0.131f, -0.026f, 0.089f), hp(0.140f, 0.0f, 0.091f),
           hp(0.131f, 0.026f, 0.089f), hp(0.106f, 0.028f, 0.086f)},
          {0.0068f, 0.0062f, 0.0068f, 0.0062f, 0.0068f}, 10, kAccentCeramic, 0.56f, 238u);
    }
  }

  // A2. Copper/stainless saucepan with long angled riveted handle on front-right burner (9.44, 2.22).
  {
    const float cx = 9.44f, cz = 2.22f;
    mb.add_vertical_frustum(cx, cz, y0, y0 + 0.006f, 0.078f, 0.080f, 24, kBrushedChromeBrass, 0.64f, 228u);
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0 + 0.005f, 0.0f, 0.0f}, {y0 + 0.005f, 0.081f, 0.081f}, {y0 + 0.018f, 0.085f, 0.085f},
         {y0 + 0.078f, 0.087f, 0.087f}, {y0 + 0.085f, 0.091f, 0.091f}, {y0 + 0.087f, 0.088f, 0.088f},
         {y0 + 0.084f, 0.083f, 0.083f}, {y0 + 0.012f, 0.078f, 0.078f}, {y0 + 0.012f, 0.0f, 0.0f}},
        28, kBrushedChromeBrass, 0.24f, 244u);
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0 + 0.011f, 0.0f, 0.0f}, {y0 + 0.011f, 0.077f, 0.077f}, {y0 + 0.083f, 0.082f, 0.082f},
         {y0 + 0.0875f, 0.087f, 0.087f}, {y0 + 0.0875f, 0.0835f, 0.0835f}, {y0 + 0.082f, 0.0795f, 0.0795f},
         {y0 + 0.016f, 0.075f, 0.075f}, {y0 + 0.016f, 0.0f, 0.0f}},
        26, kBrushedChromeBrass, 0.74f, 246u);
    // Long angled stainless handle pointing SW (`dx=-0.56, dz=+0.828`, strictly within counter!).
    const F3 hdir = norm3({-0.56f, 0.0f, 0.828f});
    const F3 hside = norm3(cross3({0.0f, 1.0f, 0.0f}, hdir));
    const F3 rim_att = add3({cx, y0 + 0.068f, cz}, mul3(hdir, 0.084f));
    const F3 h_mid1 = add3({cx, y0 + 0.082f, cz}, mul3(hdir, 0.145f));
    const F3 h_mid2 = add3({cx, y0 + 0.095f, cz}, mul3(hdir, 0.205f));
    const F3 h_tip = add3({cx, y0 + 0.104f, cz}, mul3(hdir, 0.244f));
    mb.add_oriented_box(rim_att, hside, {0.0f, 1.0f, 0.0f}, hdir,
                        -0.018f, -0.010f, -0.004f, 0.018f, 0.010f, 0.009f, kBrushedChromeBrass, 0.76f, 242u);
    for (float rs : {-0.009f, 0.009f}) {
      mb.add_ellipsoid(add3(rim_att, add3(mul3(hside, rs), mul3(hdir, -0.007f))),
                       0.0038f, 0.0038f, 0.0038f, 4, 8, kBrushedChromeBrass, 0.80f, 246u);
    }
    mb.add_tapered_tube_path({rim_att, h_mid1, h_mid2, h_tip}, {0.0075f, 0.0078f, 0.0085f, 0.0072f},
                             10, kBrushedChromeBrass, 0.76f, 246u);
    const F3 h_up = norm3(cross3(hdir, hside));
    mb.add_oval_ring_oriented(add3(h_tip, add3(mul3(hdir, 0.013f), mul3(h_up, 0.003f))),
                              hside, h_up, hdir, 0.0f, -0.0032f, 0.0032f, 0.0105f, 0.0145f, 0.0055f, 0.0090f,
                              14, kBrushedChromeBrass, 0.78f);
  }
}

/// 2. Recessed Built-In Oven Cavity, Wire Rack, Baking Tray, Smoked Glass,
///    Stainless Handle & Soft Folded Linen Kitchen Dish Towel Draped Over Handle.
inline void append_kitchen_oven_and_dish_towel(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  mb.add_box(9.216f, 0.16f, 1.78f, 9.242f, 0.24f, 2.38f, kDarkAnodizedMetal, 0.24f, 230u);
  mb.add_box(9.216f, 0.60f, 1.78f, 9.242f, 0.79f, 2.38f, kDarkAnodizedMetal, 0.24f, 232u);
  mb.add_box(9.216f, 0.24f, 1.78f, 9.242f, 0.60f, 1.85f, kDarkAnodizedMetal, 0.24f, 230u);
  mb.add_box(9.216f, 0.24f, 2.31f, 9.242f, 0.60f, 2.38f, kDarkAnodizedMetal, 0.24f, 230u);
  mb.add_box(9.60f, 0.23f, 1.84f, 9.63f, 0.61f, 2.32f, kDarkAnodizedMetal, 0.26f, 214u);
  mb.add_box(9.24f, 0.22f, 1.84f, 9.60f, 0.24f, 2.32f, kDarkAnodizedMetal, 0.26f, 214u);
  mb.add_box(9.24f, 0.60f, 1.84f, 9.60f, 0.62f, 2.32f, kDarkAnodizedMetal, 0.26f, 218u);
  mb.add_box(9.24f, 0.24f, 1.83f, 9.60f, 0.60f, 1.85f, kDarkAnodizedMetal, 0.26f, 216u);
  mb.add_box(9.24f, 0.24f, 2.31f, 9.60f, 0.60f, 2.33f, kDarkAnodizedMetal, 0.26f, 216u);
  mb.add_ellipsoid({9.52f, 0.592f, 2.08f}, 0.026f, 0.012f, 0.026f, 6, 10, kWarmPracticalLamp, 0.52f, 255u);
  const float ry = 0.42f;
  for (float rz : {1.86f, 2.30f}) mb.add_tube_path({{9.26f, ry, rz}, {9.56f, ry, rz}}, 0.0045f, 8, kBrushedChromeBrass, 0.80f, 246u);
  for (float rx : {9.26f, 9.41f, 9.56f}) mb.add_tube_path({{rx, ry, 1.86f}, {rx, ry, 2.30f}}, 0.0045f, 8, kBrushedChromeBrass, 0.80f, 246u);
  for (int w = 1; w <= 9; ++w) {
    const float wz = 1.86f + 0.44f * (static_cast<float>(w) / 10.0f);
    mb.add_tube_path({{9.265f, ry + 0.003f, wz}, {9.555f, ry + 0.003f, wz}}, 0.0028f, 6, kBrushedChromeBrass, 0.84f, 248u);
  }
  mb.add_rounded_box(9.28f, 0.295f, 1.89f, 9.55f, 0.312f, 2.27f, 0.010f, 0.003f, 2, kDarkAnodizedMetal, 0.34f, 224u);
  mb.add_box(9.208f, 0.24f, 1.85f, 9.216f, 0.60f, 2.31f, kClearArchGlass, 0.50f, 248u);
  mb.add_tube_path({{9.216f, 0.64f, 1.84f}, {9.174f, 0.64f, 1.84f}, {9.174f, 0.64f, 2.32f}, {9.216f, 0.64f, 2.32f}},
                   0.0105f, 10, kBrushedChromeBrass, 0.74f, 246u);
  for (float kz : {1.92f, 2.04f, 2.24f}) {
    mb.add_oval_ring_oriented({9.214f, 0.73f, kz}, {0.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                              0.0f, -0.003f, 0.004f, 0.0195f, 0.0195f, 0.0155f, 0.0155f, 16, kBrushedChromeBrass, 0.76f);
    mb.add_tube_path({{9.216f, 0.73f, kz}, {9.188f, 0.73f, kz}}, 0.014f, 12, kBrushedChromeBrass, 0.76f, 244u);
  }

  // Soft folded textured linen kitchen dish towel cleanly draped over handle (`z=1.95..2.19`).
  const float tz0 = 1.95f, tz1 = 2.19f, x_bar = 9.174f, y_bar = 0.640f, r_wrap = 0.0245f;
  auto eval_dish_towel = [=](float u, float v, float x_shift) -> F3 {
    const float z_mid = 0.5f * (tz0 + tz1), half_w = 0.5f * (tz1 - tz0);
    const float dist_top = std::fabs(v - 0.48f) / 0.52f;
    const float z = z_mid + (u - 0.5f) * 2.0f * half_w * (0.94f + 0.08f * dist_top);
    const float wave = 0.0056f * std::sin(u * 3.0f * kPi + 0.35f) * std::sin(dist_top * kPi);
    const float scallop = 0.0048f * std::sin(u * 2.0f * kPi + 0.5f) * dist_top;
    if (v < 0.38f) {
      const float s = v / 0.38f;
      return {(x_bar + r_wrap) + 0.0016f * std::sin(u * 3.0f * kPi) * (1.0f - s),
              (0.355f + scallop) + (y_bar - (0.355f + scallop)) * s, z};
    }
    if (v <= 0.58f) {
      const float a = ((v - 0.38f) / 0.20f) * kPi;
      return {x_bar + r_wrap * std::cos(a),
              y_bar + r_wrap * std::sin(a) + 0.0014f * std::sin(u * 2.0f * kPi) * std::sin(a), z};
    }
    const float s = (v - 0.58f) / 0.42f;
    return {(x_bar - r_wrap) - 0.0075f * std::sin(s * kHalfPi) - wave + x_shift,
            y_bar - (0.328f + scallop) * s, z};
  };
  add_draped_towel_shell(mb, 18, 28, [=](float u, float v) -> std::pair<F3, float> {
    return {eval_dish_towel(u, v, 0.0f), (v > 0.58f) ? 0.0085f : 0.0080f};
  }, kLinenFabric, 0.80f, 240u);
  // Twin woven sage-linen Nordic decorative border stripes near lower front hem.
  add_draped_towel_shell(mb, 14, 4, [=](float u, float v) -> std::pair<F3, float> {
    return {eval_dish_towel(u, 0.84f + 0.045f * v, -0.0020f), 0.0046f};
  }, kWovenRugTowel, 0.28f, 236u);
  add_draped_towel_shell(mb, 14, 4, [=](float u, float v) -> std::pair<F3, float> {
    return {eval_dish_towel(u, 0.91f + 0.028f * v, -0.0020f), 0.0046f};
  }, kWovenRugTowel, 0.28f, 236u);
}

/// 3. Countertop Culinary Props: Warm oak knife block with 4 angled stainless
///    handles, ceramic utensil crock holding 3 wooden spoons/spatula, tinted
///    olive oil cruet with brass pour spout & turned oak salt/pepper mills.
inline void append_kitchen_countertop_culinary_props(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float cy = kKitchenCounterHeightM;

  // A3. Warm oak knife block with 4 angled brushed-stainless handles (9.18, 0.27).
  {
    const F3 kb_o{9.18f, cy, 0.27f};
    const float cyw = std::cos(-0.22f), syw = std::sin(-0.22f);
    const F3 rx_b{cyw, 0.0f, -syw}, fz_b{syw, 0.0f, cyw};
    mb.add_oriented_box(kb_o, rx_b, {0.0f, 1.0f, 0.0f}, fz_b,
                        -0.056f, 0.0f, -0.072f, 0.056f, 0.024f, 0.072f, kTurnedOakWood, 0.34f, 230u);
    const F3 ku_raw = add3(mul3({0.0f, 1.0f, 0.0f}, std::cos(0.32f)), mul3(fz_b, std::sin(0.32f)));
    const F3 kf_t = norm3(cross3(rx_b, ku_raw)), ku_t = norm3(cross3(kf_t, rx_b));
    const F3 blk_o{kb_o[0], cy + 0.022f, kb_o[2] - 0.010f};
    mb.add_oriented_box(blk_o, rx_b, ku_t, kf_t,
                        -0.052f, 0.0f, -0.064f, 0.052f, 0.206f, 0.064f, kTurnedOakWood, 0.42f, 238u);
    const std::array<float, 4> k_lens{{0.106f, 0.096f, 0.086f, 0.076f}};
    for (int k = 0; k < 4; ++k) {
      const float lx = -0.033f + static_cast<float>(k) * 0.022f;
      const float lz = -0.024f + static_cast<float>(k % 2) * 0.038f;
      const float hl = k_lens[static_cast<size_t>(k)];
      mb.add_oriented_box(blk_o, rx_b, ku_t, kf_t, lx - 0.0022f, 0.204f, lz - 0.022f, lx + 0.0022f, 0.208f, lz + 0.022f, kDarkAnodizedMetal, 0.24f, 212u);
      mb.add_oriented_box(blk_o, rx_b, ku_t, kf_t, lx - 0.0020f, 0.206f, lz - 0.015f, lx + 0.0020f, 0.220f, lz + 0.015f, kBrushedChromeBrass, 0.78f, 244u);
      mb.add_oriented_box(blk_o, rx_b, ku_t, kf_t, lx - 0.0065f, 0.218f, lz - 0.0135f, lx + 0.0065f, 0.232f, lz + 0.0135f, kBrushedChromeBrass, 0.80f, 246u);
      mb.add_oriented_box(blk_o, rx_b, ku_t, kf_t, lx - 0.0075f, 0.232f, lz - 0.0115f, lx + 0.0075f, 0.232f + hl, lz + 0.0115f, kBrushedChromeBrass, 0.56f, 244u);
      mb.add_oriented_box(blk_o, rx_b, ku_t, kf_t, lx - 0.0065f, 0.232f + hl, lz - 0.010f, lx + 0.0065f, 0.238f + hl, lz + 0.010f, kBrushedChromeBrass, 0.80f, 246u);
    }
  }

  // A4. Wheel-thrown ceramic utensil crock holding 3 wooden spoons/spatula (9.66, 2.48).
  {
    const float ux = 9.66f, uz = 2.48f;
    mb.add_elliptical_lathe_closed(
        ux, uz, {{cy, 0.0f, 0.0f}, {cy, 0.047f, 0.047f}, {cy + 0.024f, 0.052f, 0.052f}, {cy + 0.024f, 0.0f, 0.0f}},
        24, kTerracottaPot, 0.54f, 232u);
    mb.add_elliptical_lathe_closed(
        ux, uz,
        {{cy + 0.021f, 0.0f, 0.0f}, {cy + 0.021f, 0.0515f, 0.0515f}, {cy + 0.068f, 0.0565f, 0.0565f},
         {cy + 0.115f, 0.0550f, 0.0550f}, {cy + 0.146f, 0.0525f, 0.0525f}, {cy + 0.156f, 0.0555f, 0.0555f},
         {cy + 0.158f, 0.0520f, 0.0520f}, {cy + 0.155f, 0.0465f, 0.0465f}, {cy + 0.028f, 0.0445f, 0.0445f},
         {cy + 0.028f, 0.0f, 0.0f}},
        24, kGlazedPorcelain, 0.88f, 244u);
    auto add_wood_utensil = [&](const F3& off, const F3& dir_raw, float hlen, float u_wood, int kind) {
      const F3 ax_u = norm3(dir_raw);
      const F3 ref = (std::fabs(ax_u[0]) < 0.85f) ? F3{1.0f, 0.0f, 0.0f} : F3{0.0f, 0.0f, 1.0f};
      const F3 ax_r = norm3(cross3(ax_u, ref)), ax_f = norm3(cross3(ax_r, ax_u));
      const F3 p0{ux + off[0], cy + 0.030f, uz + off[2]};
      const F3 pm = add3(p0, mul3(ax_u, hlen * 0.55f)), pn = add3(p0, mul3(ax_u, hlen));
      mb.add_tapered_tube_path({p0, pm, pn}, {0.0052f, 0.0062f, 0.0054f}, 8, kTurnedOakWood, u_wood, 238u);
      if (kind == 0) {
        mb.add_lathe_oriented(add3(pn, mul3(ax_u, 0.028f)), ax_r, ax_u, ax_f,
                              {{-0.032f, 0.0f, 0.0f}, {-0.024f, 0.014f, 0.0065f}, {0.0f, 0.024f, 0.0095f},
                               {0.024f, 0.018f, 0.0075f}, {0.034f, 0.0f, 0.0f}},
                              14, kTurnedOakWood, u_wood, 242u);
      } else if (kind == 1) {
        mb.add_oriented_box(pn, ax_r, ax_u, ax_f, -0.021f, -0.004f, -0.0042f, 0.021f, 0.072f, 0.0042f,
                            kTurnedOakWood, u_wood, 240u);
      } else {
        mb.add_oriented_box(pn, ax_r, ax_u, ax_f, -0.023f, -0.004f, -0.0038f, 0.023f, 0.068f, 0.0038f,
                            kTurnedOakWood, u_wood, 240u);
        mb.add_oriented_box(pn, ax_r, ax_u, ax_f, -0.0035f, 0.016f, -0.0044f, 0.0035f, 0.054f, 0.0044f,
                            kDarkAnodizedMetal, 0.26f, 214u);
      }
    };
    add_wood_utensil({ 0.014f, 0.0f,  0.010f}, {-0.26f, 0.94f, -0.20f}, 0.228f, 0.74f, 0);
    add_wood_utensil({-0.012f, 0.0f, -0.014f}, {-0.14f, 0.95f,  0.27f}, 0.215f, 0.32f, 1);
    add_wood_utensil({-0.014f, 0.0f,  0.012f}, { 0.22f, 0.96f, -0.14f}, 0.205f, 0.56f, 2);
  }

  // A5. Tinted olive-green glass olive oil cruet with brass spout + turned oak salt/pepper mills.
  {
    const float ox = 9.66f, oz = 1.68f;
    mb.add_elliptical_lathe_closed(
        ox, oz,
        {{cy, 0.0f, 0.0f}, {cy, 0.029f, 0.029f}, {cy + 0.008f, 0.0315f, 0.0315f},
         {cy + 0.148f, 0.0315f, 0.0315f}, {cy + 0.184f, 0.0165f, 0.0165f}, {cy + 0.228f, 0.0120f, 0.0120f},
         {cy + 0.232f, 0.0145f, 0.0145f}, {cy + 0.232f, 0.0f, 0.0f}},
        20, kAccentCeramic, 0.54f, 240u);
    mb.add_vertical_frustum(ox, oz, cy + 0.052f, cy + 0.124f, 0.0323f, 0.0323f, 18, kWallPlasterFine, 0.94f, 244u);
    mb.add_vertical_frustum(ox, oz, cy + 0.098f, cy + 0.104f, 0.0327f, 0.0327f, 16, kTurnedOakWood, 0.26f, 232u);
    mb.add_vertical_frustum(ox, oz, cy + 0.231f, cy + 0.246f, 0.0135f, 0.0125f, 14, kTurnedOakWood, 0.46f, 236u);
    mb.add_vertical_frustum(ox, oz, cy + 0.244f, cy + 0.260f, 0.0128f, 0.0105f, 14, kBrushedChromeBrass, 0.24f, 246u);
    mb.add_tapered_tube_path({{ox, cy + 0.256f, oz}, {ox - 0.004f, cy + 0.284f, oz + 0.002f},
                              {ox - 0.024f, cy + 0.296f, oz + 0.005f}},
                             {0.0052f, 0.0040f, 0.0030f}, 8, kBrushedChromeBrass, 0.24f, 248u);
    mb.add_ellipsoid({ox - 0.026f, cy + 0.297f, oz + 0.005f}, 0.0045f, 0.0035f, 0.0045f,
                     5, 8, kBrushedChromeBrass, 0.24f, 246u);
  }
  auto add_turned_mill = [&](float mx, float mz, float h, float u_wood) {
    mb.add_elliptical_lathe_closed(
        mx, mz,
        {{cy, 0.0f, 0.0f}, {cy, 0.0255f, 0.0255f}, {cy + 0.018f, 0.0275f, 0.0275f},
         {cy + h * 0.48f, 0.0190f, 0.0190f}, {cy + h * 0.72f, 0.0245f, 0.0245f},
         {cy + h * 0.75f, 0.0195f, 0.0195f}, {cy + h * 0.78f, 0.0245f, 0.0245f},
         {cy + h * 0.94f, 0.0235f, 0.0235f}, {cy + h, 0.0155f, 0.0155f}, {cy + h, 0.0f, 0.0f}},
        20, kTurnedOakWood, u_wood, 240u);
    mb.add_elliptical_lathe_closed(
        mx, mz,
        {{cy + h - 0.001f, 0.0f, 0.0f}, {cy + h - 0.001f, 0.0068f, 0.0068f},
         {cy + h + 0.008f, 0.0082f, 0.0082f}, {cy + h + 0.012f, 0.0055f, 0.0055f}, {cy + h + 0.012f, 0.0f, 0.0f}},
        12, kBrushedChromeBrass, 0.24f, 246u);
  };
  add_turned_mill(9.74f, 1.55f, 0.184f, 0.22f);
  add_turned_mill(9.73f, 1.45f, 0.158f, 0.74f);

  // A9. Sculptural Scandinavian Electric Gooseneck Pour-Over Kettle (`7.64, cy, 0.54`, clear of fridge/sink/soap).
  {
    const float kx = 7.64f, kz = 0.54f;
    // Matte-charcoal cordless circular power base with subtle warm indicator LED bead.
    mb.add_elliptical_lathe_closed(
        kx, kz,
        {{cy, 0.0f, 0.0f}, {cy, 0.076f, 0.076f}, {cy + 0.016f, 0.078f, 0.078f},
         {cy + 0.020f, 0.072f, 0.072f}, {cy + 0.020f, 0.0f, 0.0f}},
        24, kDarkAnodizedMetal, 0.26f, 226u);
    mb.add_ellipsoid({kx, cy + 0.012f, kz + 0.076f}, 0.0042f, 0.0032f, 0.0032f,
                     5, 8, kWarmPracticalLamp, 0.88f, 255u);
    // Brushed-stainless base skirt collar + tapered matte-charcoal kettle body + stepped domed lid.
    mb.add_elliptical_lathe_closed(
        kx, kz,
        {{cy + 0.020f, 0.0f, 0.0f}, {cy + 0.020f, 0.071f, 0.071f}, {cy + 0.036f, 0.074f, 0.074f},
         {cy + 0.036f, 0.0f, 0.0f}},
        24, kBrushedChromeBrass, 0.62f, 240u);
    mb.add_elliptical_lathe_closed(
        kx, kz,
        {{cy + 0.035f, 0.0f, 0.0f}, {cy + 0.035f, 0.074f, 0.074f}, {cy + 0.115f, 0.066f, 0.066f},
         {cy + 0.172f, 0.056f, 0.056f}, {cy + 0.180f, 0.059f, 0.059f}, {cy + 0.184f, 0.054f, 0.054f},
         {cy + 0.184f, 0.0f, 0.0f}},
        26, kDarkAnodizedMetal, 0.28f, 236u);
    // Lid rim bezel + brushed-brass dial ring + turned oiled-oak lid finial knob.
    mb.add_elliptical_lathe_closed(
        kx, kz,
        {{cy + 0.182f, 0.0f, 0.0f}, {cy + 0.182f, 0.053f, 0.053f}, {cy + 0.194f, 0.044f, 0.044f},
         {cy + 0.200f, 0.020f, 0.020f}, {cy + 0.200f, 0.0f, 0.0f}},
        22, kBrushedChromeBrass, 0.62f, 244u);
    mb.add_elliptical_lathe_closed(
        kx, kz,
        {{cy + 0.199f, 0.0f, 0.0f}, {cy + 0.199f, 0.011f, 0.011f}, {cy + 0.214f, 0.016f, 0.016f},
         {cy + 0.222f, 0.014f, 0.014f}, {cy + 0.225f, 0.008f, 0.008f}, {cy + 0.225f, 0.0f, 0.0f}},
        16, kTurnedOakWood, 0.36f, 240u);
    // S-curved brushed-stainless gooseneck pouring spout pointing cleanly SE toward sink (`dx=+0.82, dz=+0.57`).
    const float sx_d = 0.82f, sz_d = 0.57f;
    mb.add_tapered_tube_path(
        {{kx + sx_d * 0.066f, cy + 0.046f, kz + sz_d * 0.066f},
         {kx + sx_d * 0.108f, cy + 0.064f, kz + sz_d * 0.108f},
         {kx + sx_d * 0.122f, cy + 0.128f, kz + sz_d * 0.122f},
         {kx + sx_d * 0.132f, cy + 0.184f, kz + sz_d * 0.132f},
         {kx + sx_d * 0.156f, cy + 0.196f, kz + sz_d * 0.156f}},
        {0.0105f, 0.0082f, 0.0068f, 0.0060f, 0.0054f},
        12, kBrushedChromeBrass, 0.78f, 246u);
    // Counterbalanced ergonomic turned-oak handle on rear side (`-sx_d, -sz_d`, strictly inside counter!).
    mb.add_tapered_tube_path(
        {{kx - sx_d * 0.058f, cy + 0.160f, kz - sz_d * 0.058f},
         {kx - sx_d * 0.112f, cy + 0.156f, kz - sz_d * 0.112f},
         {kx - sx_d * 0.122f, cy + 0.104f, kz - sz_d * 0.122f},
         {kx - sx_d * 0.106f, cy + 0.056f, kz - sz_d * 0.106f},
         {kx - sx_d * 0.072f, cy + 0.052f, kz - sz_d * 0.072f}},
        {0.0072f, 0.0095f, 0.0105f, 0.0088f, 0.0072f},
        10, kTurnedOakWood, 0.36f, 238u);
  }

  // A10. Lived-In Prep Details on Oak Cutting Board (`y = cy + 0.022`, strictly inside `8.66..8.96, 0.36..0.60`):
  //      Forged brushed-stainless chef's knife + crusty halved sourdough loaf + fresh citrus halves.
  {
    const float by = cy + 0.022f;
    const float ka = 0.52f, ck = std::cos(ka), sk = std::sin(ka);
    const F3 kr{ck, 0.0f, -sk}, kf{sk, 0.0f, ck}, ku{0.0f, 1.0f, 0.0f};
    const F3 ko{8.82f, by + 0.004f, 0.45f};
    // Walnut/oak riveted handle + brushed-steel bolster + tapered flat stainless chef's blade.
    mb.add_oriented_box(ko, kr, ku, kf, -0.105f, -0.004f, -0.0105f, -0.012f, 0.0085f, 0.0105f, kTurnedOakWood, 0.24f, 236u);
    mb.add_oriented_box(ko, kr, ku, kf, -0.012f, -0.004f, -0.0120f, 0.004f, 0.0085f, 0.0120f, kBrushedChromeBrass, 0.78f, 244u);
    mb.add_oriented_box(ko, kr, ku, kf, 0.004f, -0.002f, -0.0145f, 0.088f, 0.0025f, 0.0105f, kBrushedChromeBrass, 0.80f, 248u);
    mb.add_oriented_box(ko, kr, ku, kf, 0.088f, -0.002f, -0.0095f, 0.120f, 0.0022f, 0.0045f, kBrushedChromeBrass, 0.80f, 248u);
    // Warm crusty artisan sourdough half-boule + two cut slices resting beside knife.
    mb.add_ellipsoid({8.73f, by + 0.022f, 0.525f}, 0.056f, 0.032f, 0.044f, 7, 14, kTurnedOakWood, 0.34f, 236u);
    mb.add_rounded_box(8.785f, by, 0.495f, 8.802f, by + 0.046f, 0.558f, 0.006f, 0.0025f, 2, kLinenFabric, 0.76f, 242u);
    // Two fresh sculpted citrus halves resting near front-left edge of board.
    mb.add_ellipsoid({8.72f, by + 0.014f, 0.405f}, 0.024f, 0.015f, 0.024f, 6, 12, kTerracottaPot, 0.58f, 242u);
    mb.add_ellipsoid({8.765f, by + 0.013f, 0.395f}, 0.022f, 0.014f, 0.022f, 6, 12, kTerracottaPot, 0.58f, 242u);
  }

  // A11. Enriched Porcelain Fruit Bowl (`9.54, 0.50`): additional orchard fruit + woody stems & fresh leaves.
  {
    mb.add_ellipsoid({9.585f, cy + 0.065f, 0.455f}, 0.031f, 0.030f, 0.031f, 8, 14, kTerracottaPot, 0.56f, 240u);
    mb.add_ellipsoid({9.485f, cy + 0.068f, 0.535f}, 0.030f, 0.032f, 0.030f, 8, 14, kBotanicalLeaf, 0.64f, 242u);
    for (const F3& st_b : std::array<F3, 3>{{{9.50f, cy + 0.098f, 0.47f}, {9.58f, cy + 0.098f, 0.52f}, {9.53f, cy + 0.100f, 0.55f}}}) {
      mb.add_tapered_tube_path({st_b, {st_b[0] + 0.005f, st_b[1] + 0.018f, st_b[2] - 0.003f}},
                               {0.0024f, 0.0018f}, 6, kTurnedOakWood, 0.22f, 224u);
      botanical::add_cupped_organic_leaf(mb, {st_b[0] + 0.004f, st_b[1] + 0.015f, st_b[2] - 0.002f},
                                         norm3({0.78f, 0.35f, -0.52f}), {0.0f, 1.0f, 0.0f},
                                         0.026f, 0.015f, 0.005f, 0.14f, botanical::LeafBladeKind::OliveLance,
                                         kBotanicalLeaf, 0.56f, 242u);
    }
  }

  // A12. Espresso Bar Airtight Stoneware Coffee-Bean Canister (`9.70, 1.24`), Brushed-Steel Tamper (`9.68, 1.17`)
  //      & Turned-Oak Pouring Collar + Chilled Water Meniscus on Glass Water Carafe (`9.52, 1.36`).
  {
    const float cx_c = 9.70f, cz_c = 1.24f;
    mb.add_elliptical_lathe_closed(
        cx_c, cz_c,
        {{cy, 0.0f, 0.0f}, {cy, 0.043f, 0.043f}, {cy + 0.012f, 0.045f, 0.045f},
         {cy + 0.132f, 0.045f, 0.045f}, {cy + 0.136f, 0.042f, 0.042f}, {cy + 0.136f, 0.0f, 0.0f}},
        22, kGlazedPorcelain, 0.84f, 242u);
    mb.add_elliptical_lathe_closed(
        cx_c, cz_c,
        {{cy + 0.134f, 0.0f, 0.0f}, {cy + 0.134f, 0.044f, 0.044f}, {cy + 0.150f, 0.044f, 0.044f},
         {cy + 0.153f, 0.040f, 0.040f}, {cy + 0.153f, 0.0f, 0.0f}},
        22, kTurnedOakWood, 0.44f, 240u);
    // Weighted brushed-steel & oiled-oak espresso tamper beside espresso machine.
    const float tx_t = 9.67f, tz_t = 1.17f;
    mb.add_elliptical_lathe_closed(
        tx_t, tz_t,
        {{cy, 0.0f, 0.0f}, {cy, 0.023f, 0.023f}, {cy + 0.014f, 0.023f, 0.023f},
         {cy + 0.022f, 0.013f, 0.013f}, {cy + 0.022f, 0.0f, 0.0f}},
        18, kBrushedChromeBrass, 0.78f, 246u);
    mb.add_elliptical_lathe_closed(
        tx_t, tz_t,
        {{cy + 0.021f, 0.0f, 0.0f}, {cy + 0.021f, 0.0115f, 0.0115f}, {cy + 0.044f, 0.0105f, 0.0105f},
         {cy + 0.072f, 0.0175f, 0.0175f}, {cy + 0.084f, 0.0135f, 0.0135f}, {cy + 0.084f, 0.0f, 0.0f}},
        18, kTurnedOakWood, 0.34f, 240u);
    // Turned oiled-oak thermal neck collar & chilled water meniscus inside glass carafe (`9.52, 1.36`).
    mb.add_oval_ring_oriented({9.52f, cy + 0.198f, 1.36f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                              0.0f, -0.011f, 0.011f, 0.0545f, 0.0545f, 0.0485f, 0.0485f, 22, kTurnedOakWood, 0.44f);
    mb.add_elliptical_lathe_closed(
        9.52f, 1.36f,
        {{cy + 0.016f, 0.0f, 0.0f}, {cy + 0.016f, 0.0465f, 0.0465f}, {cy + 0.110f, 0.0465f, 0.0465f},
         {cy + 0.145f, 0.0455f, 0.0455f}, {cy + 0.143f, 0.022f, 0.022f}, {cy + 0.143f, 0.0f, 0.0f}},
        20, kClearArchGlass, 0.50f, 250u);
  }
}

/// 4. Two Terracotta Windowsill Herb Pots (Basil & Rosemary), Brushed-Brass
///    Minimalist Edge Pulls on Lower/Upper Cabinets & Dining-Wall Botanical Art.
inline void append_kitchen_windowsill_herbs_and_polish(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;

  // A6. Two terracotta windowsill herb pots with shallow saucers perched cleanly on oak sill (`y=1.060, z=0.152`).
  // Pot 1: Miniature sweet basil (`x = 8.38`, base strictly inside sill `z = 0.127..0.177`).
  {
    const float hx = 8.38f, hz = 0.152f, golden = 2.3999632f;
    const float sy = botanical::append_planter_vessel_with_soil(
        mb, hx, 1.060f, hz, 0.025f, 0.036f, 0.068f, kTerracottaPot, 0.54f, true);
    for (int i = 0; i < 9; ++i) {
      const float az = static_cast<float>(i) * golden + 0.32f, ca = std::cos(az), sa = std::sin(az);
      const bool outer = (i >= 3);
      const float rad = outer ? (0.024f + 0.012f * static_cast<float>(i % 3)) : (0.008f + 0.007f * static_cast<float>(i % 2));
      const float hh = outer ? (0.038f + 0.020f * static_cast<float>(i % 3)) : (0.062f + 0.018f * static_cast<float>(i % 3));
      const F3 root{hx + 0.008f * ca, sy - 0.002f, hz + 0.008f * sa};
      const F3 tip{hx + rad * ca, sy + hh, hz + rad * sa};
      (void)botanical::add_arched_petiole(mb, root, tip, 0.010f, 0.014f, 0.0020f, 0.0015f, 0.22f, 220u);
      const F3 mid{0.44f * root[0] + 0.56f * tip[0], 0.44f * root[1] + 0.56f * tip[1] + 0.006f, 0.44f * root[2] + 0.56f * tip[2]};
      for (float sg : {-1.0f, 1.0f}) {
        const float laz = az + sg * 0.78f;
        botanical::add_cupped_organic_leaf(mb, mid, norm3({std::cos(laz) * 0.86f, 0.36f, std::sin(laz) * 0.86f}),
                                           {0.0f, 1.0f, 0.0f}, 0.029f, 0.021f, 0.007f, sg * 0.16f,
                                           botanical::LeafBladeKind::HerbBasil, kBotanicalLeaf,
                                           0.46f + 0.09f * static_cast<float>(i % 3), 238u);
      }
      botanical::add_cupped_organic_leaf(mb, tip, norm3({ca * 0.72f, 0.56f, sa * 0.72f}), {0.0f, 1.0f, 0.0f},
                                         0.034f, 0.025f, 0.008f, 0.08f, botanical::LeafBladeKind::HerbBasil,
                                         kBotanicalLeaf, 0.62f + 0.08f * static_cast<float>(i % 3), 244u);
    }
  }
  // Pot 2: Miniature upright Mediterranean rosemary (x = 8.60, whorled needle sprigs).
  {
    const float rx = 8.60f, rz = 0.152f, golden = 2.3999632f;
    const float sy = botanical::append_planter_vessel_with_soil(
        mb, rx, 1.060f, rz, 0.025f, 0.035f, 0.064f, kTerracottaPot, 0.50f, true);
    for (int st = 0; st < 7; ++st) {
      const float az = static_cast<float>(st) * golden + 0.55f, ca = std::cos(az), sa = std::sin(az);
      const float lean = (st < 2) ? 0.014f : (0.026f + 0.008f * static_cast<float>(st % 3));
      const float sh = (st < 2) ? 0.112f : (0.078f + 0.016f * static_cast<float>(st % 3));
      const F3 p0{rx + 0.007f * ca, sy - 0.002f, rz + 0.007f * sa};
      const F3 p1{rx + lean * 0.48f * ca, sy + sh * 0.52f, rz + lean * 0.48f * sa};
      const F3 p2{rx + lean * ca, sy + sh, rz + lean * sa};
      mb.add_tapered_tube_path({p0, p1, p2}, {0.0024f, 0.0020f, 0.0015f}, 6, kTurnedOakWood, 0.28f, 224u);
      for (int tier = 0; tier < 3; ++tier) {
        const float f = 0.36f + 0.28f * static_cast<float>(tier);
        const F3 anc{p0[0] + (p2[0] - p0[0]) * f, p0[1] + (p2[1] - p0[1]) * f, p0[2] + (p2[2] - p0[2]) * f};
        for (int n = 0; n < 3; ++n) {
          const float naz = az + static_cast<float>(tier) * 0.95f + static_cast<float>(n) * (kTwoPi / 3.0f);
          botanical::add_cupped_organic_leaf(mb, anc, norm3({std::cos(naz) * 0.72f, 0.68f, std::sin(naz) * 0.72f}),
                                             {0.0f, 1.0f, 0.0f}, 0.025f - 0.003f * static_cast<float>(tier),
                                             0.0095f, 0.004f, 0.0f, botanical::LeafBladeKind::OliveLance,
                                             kBotanicalLeaf, 0.28f + 0.11f * static_cast<float>((st + tier) % 3), 238u);
        }
      }
    }
  }

  // A7. Brushed-brass minimalist L-profile edge pulls on all lower & upper matte-cream cabinets.
  auto add_pull_z = [&](float cx, float y_edge, float z_face, float w, bool lower) {
    const float hw = 0.5f * w;
    const float yl0 = lower ? (y_edge - 0.011f) : (y_edge + 0.001f);
    const float yl1 = lower ? (y_edge + 0.001f) : (y_edge + 0.013f);
    const float yt0 = lower ? (y_edge - 0.0045f) : (y_edge - 0.0010f);
    const float yt1 = lower ? (y_edge + 0.0015f) : (y_edge + 0.0050f);
    mb.add_rounded_box(cx - hw, yl0, z_face - 0.001f, cx + hw, yl1, z_face + 0.0045f, 0.002f, 0.001f, 2, kBrushedChromeBrass, 0.24f, 244u);
    mb.add_rounded_box(cx - hw, yt0, z_face + 0.002f, cx + hw, yt1, z_face + 0.020f, 0.003f, 0.0012f, 2, kBrushedChromeBrass, 0.24f, 248u);
  };
  auto add_pull_x = [&](float cz, float y_edge, float x_face, float w, bool lower) {
    const float hw = 0.5f * w;
    const float yl0 = lower ? (y_edge - 0.011f) : (y_edge + 0.001f);
    const float yl1 = lower ? (y_edge + 0.001f) : (y_edge + 0.013f);
    const float yt0 = lower ? (y_edge - 0.0045f) : (y_edge - 0.0010f);
    const float yt1 = lower ? (y_edge + 0.0015f) : (y_edge + 0.0050f);
    mb.add_rounded_box(x_face - 0.0045f, yl0, cz - hw, x_face + 0.001f, yl1, cz + hw, 0.002f, 0.001f, 2, kBrushedChromeBrass, 0.24f, 244u);
    mb.add_rounded_box(x_face - 0.020f, yt0, cz - hw, x_face - 0.002f, yt1, cz + hw, 0.003f, 0.0012f, 2, kBrushedChromeBrass, 0.24f, 248u);
  };
  add_pull_z(7.655f, 0.828f, 0.778f, 0.14f, true);
  add_pull_z(8.150f, 0.828f, 0.778f, 0.18f, true);
  add_pull_z(8.650f, 0.828f, 0.778f, 0.14f, true);
  add_pull_z(9.035f, 0.828f, 0.778f, 0.14f, true);
  add_pull_x(1.020f, 0.828f, 9.216f, 0.15f, true);
  add_pull_x(1.490f, 0.828f, 9.216f, 0.15f, true);
  add_pull_z(9.018f, 1.534f, 0.482f, 0.12f, false);
  add_pull_z(9.342f, 1.534f, 0.482f, 0.12f, false);
  add_pull_x(0.686f, 1.534f, 9.498f, 0.13f, false);
  add_pull_x(1.102f, 1.534f, 9.498f, 0.13f, false);
  add_pull_x(1.517f, 1.534f, 9.498f, 0.13f, false);

  // A8. Framed recessed-mat minimalist botanical wall print right of range hood (z=2.33..2.71, y=1.66..2.14).
  append_framed_wall_art_x(mb, 2.33f, 2.71f, 1.66f, 2.14f, 9.858f, false, 0.48f);
}

// ============================================================================
// PART B: Bathroom Spa Craft (Shot 04 & Shot 07)
// ============================================================================

/// 5. Three Plump Rolled Fluffy Cotton Terry Spa Towels (2 + 1 Luxury Pyramid)
///    with concentric spiral ends resting squarely on a folded linen pad atop the oiled-oak stool.
inline void append_bathroom_stool_rolled_towels(ApartmentMeshBuilder& mb,
                                                float sx, float y_seat, float sz) {
  using namespace apartment_mat;
  const float yaw = 0.56f, cyw = std::cos(yaw), syw = std::sin(yaw);
  const F3 rx_s{cyw, 0.0f, syw}, uy_s{0.0f, 1.0f, 0.0f}, fz_s{-syw, 0.0f, cyw};
  mb.add_oriented_box({sx, y_seat, sz}, rx_s, uy_s, fz_s,
                      -0.106f, 0.0f, -0.102f, 0.106f, 0.017f, 0.102f, kLinenFabric, 0.48f, 238u);
  const F3 f0 = add3({sx, y_seat + 0.009f, sz}, add3(mul3(rx_s, -0.104f), mul3(fz_s, 0.100f)));
  const F3 f1 = add3({sx, y_seat + 0.009f, sz}, add3(mul3(rx_s,  0.104f), mul3(fz_s, 0.100f)));
  mb.add_tube_path({f0, f1}, 0.009f, 10, kLinenFabric, 0.50f, 240u);

  auto add_roll = [&](float lat_off, float y_center, float len, float rh, float rv, float u_towel, float dyaw) {
    const float a = yaw + dyaw, ca = std::cos(a), sa = std::sin(a), hl = 0.5f * len;
    const F3 ax_u{ca, 0.0f, sa}, ax_f{0.0f, 1.0f, 0.0f}, ax_r{-sa, 0.0f, ca};
    const F3 c{sx + (-syw) * lat_off, y_center, sz + cyw * lat_off};
    const std::vector<F3> prof{
        {-hl + 0.0065f, 0.0f, 0.0f}, {-hl + 0.0065f, rh * 0.22f, rv * 0.22f}, {-hl + 0.0012f, rh * 0.26f, rv * 0.26f},
        {-hl + 0.0012f, rh * 0.48f, rv * 0.48f}, {-hl + 0.0055f, rh * 0.52f, rv * 0.52f}, {-hl + 0.0055f, rh * 0.68f, rv * 0.68f},
        {-hl, rh * 0.72f, rv * 0.72f}, {-hl, rh * 0.92f, rv * 0.92f}, {-hl + 0.009f, rh, rv},
        {-hl * 0.42f, rh * 1.025f, rv * 1.015f}, {0.0f, rh * 0.980f, rv * 0.980f}, {hl * 0.42f, rh * 1.025f, rv * 1.015f},
        {hl - 0.009f, rh, rv}, {hl, rh * 0.92f, rv * 0.92f}, {hl, rh * 0.72f, rv * 0.72f},
        {hl - 0.0055f, rh * 0.68f, rv * 0.68f}, {hl - 0.0055f, rh * 0.52f, rv * 0.52f}, {hl - 0.0012f, rh * 0.48f, rv * 0.48f},
        {hl - 0.0012f, rh * 0.26f, rv * 0.26f}, {hl - 0.0065f, rh * 0.22f, rv * 0.22f}, {hl - 0.0065f, 0.0f, 0.0f},
    };
    mb.add_lathe_oriented(c, ax_r, ax_u, ax_f, prof, 26, kWovenRugTowel, u_towel, 244u);
    mb.add_oval_ring_oriented(c, ax_r, ax_u, ax_f, 0.0f, -0.011f, 0.011f,
                              rh * 1.018f, rv * 1.018f, rh * 0.960f, rv * 0.960f, 22, kLinenFabric, 0.28f);
  };
  const float y_row0 = y_seat + 0.017f;
  add_roll(-0.047f, y_row0 + 0.0385f, 0.215f, 0.0425f, 0.0385f, 0.88f, -0.03f);
  add_roll( 0.047f, y_row0 + 0.0370f, 0.205f, 0.0405f, 0.0370f, 0.76f,  0.04f);
  // Third eucalyptus-sage cotton terry spa towel nestled cleanly atop the twin base rolls.
  add_roll( 0.000f, y_row0 + 0.0980f, 0.198f, 0.0395f, 0.0355f, 0.28f,  0.01f);
}

/// 6. Elevated Brushed-Brass Vanity Towel Ring with Organically Gathered Draped
///    Hand Towel, Dark-Bronze Shower Mixer Accents & Upgraded Toilet-Paper Roll Micro-Details.
inline void append_bathroom_towel_ring_and_mixer_accents(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float rx = 8.98f, y_mount = 1.18f, y_ring_c = 1.095f, z_ring = 4.626f;
  mb.add_rounded_panel_z(rx - 0.028f, y_mount - 0.028f, 4.567f, rx + 0.028f, y_mount + 0.028f, 4.584f,
                         0.024f, 0.003f, 3, kBrushedChromeBrass, 0.24f, 244u);
  mb.add_tube_path({{rx, y_mount, 4.580f}, {rx, y_mount, z_ring}}, 0.0075f, 10, kBrushedChromeBrass, 0.24f, 244u);
  mb.add_ellipsoid({rx, y_mount, z_ring}, 0.0115f, 0.0115f, 0.0115f, 6, 10, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_oval_ring_oriented({rx, y_ring_c, z_ring}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                            0.0f, -0.0055f, 0.0055f, 0.092f, 0.080f, 0.081f, 0.069f, 24, kBrushedChromeBrass, 0.24f);

  const float y_bar = y_ring_c - 0.075f, r_wrap = 0.0195f;
  auto eval_ring_towel = [=](float u, float v, float z_shift) -> F3 {
    const float dist = std::fabs(v - 0.48f) / 0.52f;
    const float flare = 0.52f + 0.48f * microprops::smoothstep_mp(0.06f, 0.88f, dist);
    const float x = rx + (u - 0.5f) * 2.0f * (0.082f * flare);
    const float pleat = (0.0072f * std::sin(u * 3.0f * kPi + 0.25f) + 0.0034f * std::cos(u * 5.0f * kPi - 0.4f)) *
                        microprops::smoothstep_mp(0.08f, 0.75f, dist);
    const float hem = 0.010f * (1.0f - 4.0f * (u - 0.5f) * (u - 0.5f)) * dist;
    if (v < 0.40f) {
      const float s = v / 0.40f, yb = 0.705f - hem;
      return {x, yb + (y_bar - yb) * s, (z_ring - r_wrap) - 0.004f * (1.0f - s) - pleat * 0.55f};
    }
    if (v <= 0.56f) {
      const float a = ((v - 0.40f) / 0.16f) * kPi;
      return {x, y_bar + r_wrap * std::sin(a), z_ring - r_wrap * std::cos(a)};
    }
    const float s = (v - 0.56f) / 0.44f;
    return {x, y_bar - (0.355f + hem) * s, (z_ring + r_wrap) + 0.009f * std::sin(s * kHalfPi) + pleat + z_shift};
  };
  add_draped_towel_shell(mb, 18, 28, [=](float u, float v) -> std::pair<F3, float> {
    return {eval_ring_towel(u, v, 0.0f), (v > 0.56f) ? 0.0092f : 0.0085f};
  }, kWovenRugTowel, 0.86f, 242u);
  add_draped_towel_shell(mb, 14, 4, [=](float u, float v) -> std::pair<F3, float> {
    return {eval_ring_towel(u, 0.84f + 0.045f * v, 0.0022f), 0.0046f};
  }, kWovenRugTowel, 0.28f, 238u);
  add_draped_towel_shell(mb, 14, 4, [=](float u, float v) -> std::pair<F3, float> {
    return {eval_ring_towel(u, 0.91f + 0.028f * v, 0.0022f), 0.0046f};
  }, kWovenRugTowel, 0.28f, 238u);

  // Dark-bronze shower mixer perimeter shadow bezel, knurled grip collars & paddle tabs.
  mb.add_box(9.826f, 1.033f, 6.713f, 9.851f, 1.040f, 7.007f, kDarkAnodizedMetal, 0.26f, 234u);
  mb.add_box(9.826f, 1.180f, 6.713f, 9.851f, 1.187f, 7.007f, kDarkAnodizedMetal, 0.26f, 234u);
  for (float kz : {6.78f, 6.94f}) {
    mb.add_oval_ring_oriented({9.784f, 1.11f, kz}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                              0.0f, -0.013f, 0.013f, 0.0225f, 0.0225f, 0.0188f, 0.0188f, 16, kDarkAnodizedMetal, 0.28f);
    mb.add_box(9.774f, 1.074f, kz - 0.0045f, 9.792f, 1.091f, kz + 0.0045f, kDarkAnodizedMetal, 0.28f, 236u);
  }

  // B9. Toilet-Paper Roll Micro-Detail Upgrade (`7.26, 0.68, 7.26`, strictly non-Z-fighting!):
  //     Kraft cardboard inner core rings, concentric wound paper-ply relief rings, softly curving
  //     2-ply hanging tissue sheet with perforation crease, chrome finial & spare-roll floor spindle.
  {
    const float tpx = 7.26f, tpy = 0.68f, tpz = 7.26f, fy = kApartmentFloorSurfaceY;
    for (float sx_end : {-0.0528f, 0.0528f}) {
      // Exposed brown kraft cardboard inner core tube lip on both roll ends.
      mb.add_oval_ring_oriented({tpx + sx_end, tpy, tpz}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                                0.0f, -0.0014f, 0.0014f, 0.0225f, 0.0225f, 0.0185f, 0.0185f, 20, kTurnedOakWood, 0.26f);
      // Four concentric wound tissue-paper ply step rings revealing layered paper roll depth.
      for (float pr : {0.0285f, 0.0365f, 0.0445f, 0.0518f}) {
        mb.add_oval_ring_oriented({tpx + sx_end, tpy, tpz}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                                  0.0f, -0.0009f, 0.0009f, pr, pr, pr - 0.0020f, pr - 0.0020f, 22, kLinenFabric, 0.94f);
      }
    }
    // Crisp brushed-chrome spindle end-stop finial & circular wall rosette escutcheon.
    mb.add_lathe_oriented({tpx + 0.064f, tpy, tpz}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                          {{0.0f, 0.0f, 0.0f}, {0.0f, 0.010f, 0.010f}, {0.012f, 0.0135f, 0.0135f},
                           {0.017f, 0.010f, 0.010f}, {0.017f, 0.0f, 0.0f}},
                          16, kBrushedChromeBrass, 0.84f, 248u);
    mb.add_rounded_panel_z(tpx - 0.092f, tpy - 0.028f, 7.334f, tpx - 0.044f, tpy + 0.028f, 7.354f,
                           0.020f, 0.003f, 3, kBrushedChromeBrass, 0.82f, 246u);
    // Softly billowing 2-ply hanging tissue sheet (`2.6 mm` thickness, strictly `z <= 7.201` -> ZERO Z-fighting!).
    add_draped_towel_shell(mb, 10, 14, [=](float u, float v) -> std::pair<F3, float> {
      const float x = (tpx - 0.050f) + 0.100f * u;
      const float y = (tpy - 0.168f) + 0.172f * v;
      const float billow = 0.0055f * std::sin((1.0f - v) * kPi) + 0.0020f * std::sin(u * 2.0f * kPi) * (1.0f - v);
      const float z = (tpz - 0.060f) - billow;
      return {{x, y, z}, 0.0046f};
    }, kLinenFabric, 0.94f, 246u);
    // Subtle embossed horizontal tear-perforation crease across mid-sheet.
    mb.add_box(tpx - 0.049f, tpy - 0.088f, tpz - 0.067f, tpx + 0.049f, tpy - 0.0855f, tpz - 0.063f,
               kLinenFabric, 0.92f, 232u);

    // Sleek brushed-chrome freestanding spare toilet-paper spindle (`7.35, fy, 7.22`, strictly `z > 7.12` outside walk zone!).
    const float spx = 7.35f, spz = 7.22f;
    mb.add_elliptical_lathe_closed(
        spx, spz, {{fy, 0.0f, 0.0f}, {fy, 0.072f, 0.072f}, {fy + 0.012f, 0.070f, 0.070f},
                   {fy + 0.016f, 0.062f, 0.062f}, {fy + 0.016f, 0.0f, 0.0f}},
        20, kBrushedChromeBrass, 0.82f, 244u);
    mb.add_vertical_frustum(spx, spz, fy + 0.014f, fy + 0.340f, 0.0085f, 0.0085f, 12, kBrushedChromeBrass, 0.84f, 248u);
    mb.add_ellipsoid({spx, fy + 0.344f, spz}, 0.012f, 0.012f, 0.012f, 6, 10, kBrushedChromeBrass, 0.84f, 248u);
    for (int sr = 0; sr < 2; ++sr) {
      const float ry0 = fy + 0.020f + static_cast<float>(sr) * 0.106f;
      mb.add_oval_ring_oriented({spx, ry0 + 0.052f, spz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                0.0f, -0.051f, 0.051f, 0.054f, 0.054f, 0.020f, 0.020f, 22, kLinenFabric, 0.94f);
      mb.add_oval_ring_oriented({spx, ry0 + 0.052f, spz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                0.0f, -0.052f, 0.052f, 0.021f, 0.021f, 0.0175f, 0.0175f, 18, kTurnedOakWood, 0.26f);
    }
  }
}

/// 7. Refined Vanity Spa Accents: Oiled-oak amenity tray, translucent optical glass
///    hand-soap pump revealing golden liquid soap, stoneware cotton-pad jar & ceramic eucalyptus vase.
inline void append_bathroom_vanity_spa_accents(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float vy = kBathroomSinkHeightM, yt = vy + 0.011f;

  // Beveled oiled-oak amenity tray grounding soap, cotton jar & bud vase (`7.26..7.51, 4.71..5.07`).
  mb.add_rounded_box(7.26f, vy, 4.71f, 7.51f, yt, 5.07f, 0.024f, 0.003f, 3, kTurnedOakWood, 0.42f, 236u);
  mb.add_box(7.278f, yt, 4.720f, 7.492f, yt + 0.006f, 4.732f, kTurnedOakWood, 0.46f, 238u);
  mb.add_box(7.278f, yt, 5.048f, 7.492f, yt + 0.006f, 5.060f, kTurnedOakWood, 0.46f, 238u);
  mb.add_box(7.268f, yt, 4.732f, 7.280f, yt + 0.006f, 5.048f, kTurnedOakWood, 0.46f, 238u);
  mb.add_box(7.490f, yt, 4.732f, 7.502f, yt + 0.006f, 5.048f, kTurnedOakWood, 0.46f, 238u);

  // Translucent glass apothecary hand-soap pump bottle revealing golden liquid soap & dip tube (`7.41, 4.79`).
  add_apothecary_pump_bottle(mb, 7.41f, yt, 4.79f, 0.036f, 0.130f, 0.48f,
                             kClearArchGlass, 0.50f, kBrushedChromeBrass, 0.24f, true, true);

  // Small glazed stoneware cotton-pad jar with recessed turned-oak lid (`7.32, yt, 4.82`, clear of soap & vase).
  {
    const float jx = 7.32f, jz = 4.82f;
    mb.add_elliptical_lathe_closed(
        jx, jz,
        {{yt, 0.0f, 0.0f}, {yt, 0.028f, 0.028f}, {yt + 0.010f, 0.030f, 0.030f},
         {yt + 0.072f, 0.030f, 0.030f}, {yt + 0.075f, 0.028f, 0.028f}, {yt + 0.075f, 0.0f, 0.0f}},
        20, kGlazedPorcelain, 0.85f, 244u);
    mb.add_elliptical_lathe_closed(
        jx, jz,
        {{yt + 0.073f, 0.0f, 0.0f}, {yt + 0.073f, 0.0295f, 0.0295f}, {yt + 0.085f, 0.0295f, 0.0295f},
         {yt + 0.088f, 0.026f, 0.026f}, {yt + 0.088f, 0.0f, 0.0f}},
        20, kTurnedOakWood, 0.46f, 242u);
    mb.add_ellipsoid({jx, yt + 0.094f, jz}, 0.0085f, 0.0075f, 0.0085f, 5, 10, kBrushedChromeBrass, 0.24f, 246u);
  }

  // Glazed ceramic bud vase & 4 arching silver-dollar eucalyptus leaf sprigs (`7.34, 4.98`).
  const float vx = 7.34f, vz = 4.98f;
  mb.add_elliptical_lathe_closed(
      vx, vz,
      {{yt, 0.0f, 0.0f}, {yt, 0.025f, 0.025f}, {yt + 0.044f, 0.040f, 0.040f},
       {yt + 0.088f, 0.031f, 0.031f}, {yt + 0.128f, 0.0145f, 0.0145f}, {yt + 0.146f, 0.0175f, 0.0175f},
       {yt + 0.148f, 0.0135f, 0.0135f}, {yt + 0.144f, 0.0110f, 0.0110f}, {yt + 0.024f, 0.0135f, 0.0135f},
       {yt + 0.024f, 0.0f, 0.0f}},
      24, kGlazedPorcelain, 0.86f, 244u);
  const std::array<F3, 4> tips{{
      {vx - 0.052f, yt + 0.285f, vz - 0.020f}, {vx + 0.006f, yt + 0.330f, vz + 0.030f},
      {vx + 0.054f, yt + 0.278f, vz - 0.014f}, {vx - 0.020f, yt + 0.255f, vz + 0.046f},
  }};
  for (int st = 0; st < 4; ++st) {
    const F3 s0{vx, yt + 0.115f, vz}, tip = tips[static_cast<size_t>(st)];
    const F3 mid{0.46f * s0[0] + 0.54f * tip[0], 0.46f * s0[1] + 0.54f * tip[1] + 0.020f, 0.46f * s0[2] + 0.54f * tip[2]};
    mb.add_tapered_tube_path({s0, mid, tip}, {0.0022f, 0.0018f, 0.0014f}, 6, kTurnedOakWood, 0.24f, 226u);
    const float stem_az = std::atan2(tip[2] - s0[2], tip[0] - s0[0]);
    for (int node = 0; node < 3; ++node) {
      const float frac = 0.44f + 0.22f * static_cast<float>(node), ls = 1.0f - 0.14f * static_cast<float>(node);
      const F3 anc{s0[0] + (tip[0] - s0[0]) * frac, s0[1] + (tip[1] - s0[1]) * frac + 0.010f * std::sin(frac * kPi),
                   s0[2] + (tip[2] - s0[2]) * frac};
      for (float sg : {-1.0f, 1.0f}) {
        const float laz = stem_az + sg * (1.15f - 0.15f * static_cast<float>(node)) + static_cast<float>(node) * 0.42f;
        botanical::add_cupped_organic_leaf(mb, anc, norm3({std::cos(laz) * 0.88f, 0.34f - 0.06f * static_cast<float>(node), std::sin(laz) * 0.88f}),
                                           {0.0f, 1.0f, 0.0f}, 0.036f * ls, 0.030f * ls, 0.007f * ls, sg * 0.20f,
                                           botanical::LeafBladeKind::TrailingPothos, kBotanicalLeaf,
                                           0.38f + 0.09f * static_cast<float>((st + node) % 3), 240u);
      }
    }
    botanical::add_cupped_organic_leaf(mb, tip, norm3({tip[0] - mid[0], 0.52f, tip[2] - mid[2]}), {0.0f, 1.0f, 0.0f},
                                       0.028f, 0.024f, 0.005f, 0.08f, botanical::LeafBladeKind::TrailingPothos,
                                       kBotanicalLeaf, 0.58f, 244u);
  }
}

/// 8. Refined Fluted Stoneware Ceramic Toothbrush Tumbler, Twin Multi-Tuft
///    Toothbrushes & Crimped Standing Toothpaste Tube (aligned with `ToothbrushSet` at 8.40, 4.82).
inline void append_bathroom_vanity_toothbrush_set(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float vy = kBathroomSinkHeightM, tx = 8.36f, tz = 4.82f;
  // Raw terracotta foot collar + wheel-thrown fluted speckled stoneware tumbler.
  mb.add_elliptical_lathe_closed(
      tx, tz, {{vy, 0.0f, 0.0f}, {vy, 0.033f, 0.033f}, {vy + 0.015f, 0.0355f, 0.0355f}, {vy + 0.015f, 0.0f, 0.0f}},
      24, kTerracottaPot, 0.54f, 234u);
  mb.add_elliptical_lathe_closed(
      tx, tz,
      {{vy + 0.013f, 0.0f, 0.0f}, {vy + 0.013f, 0.0350f, 0.0350f}, {vy + 0.036f, 0.0368f, 0.0368f},
       {vy + 0.056f, 0.0378f, 0.0378f}, {vy + 0.078f, 0.0384f, 0.0384f}, {vy + 0.098f, 0.0392f, 0.0392f},
       {vy + 0.103f, 0.0368f, 0.0368f}, {vy + 0.100f, 0.0325f, 0.0325f},
       {vy + 0.016f, 0.0295f, 0.0295f}, {vy + 0.016f, 0.0f, 0.0f}},
      26, kGlazedPorcelain, 0.85f, 246u);

  // Toothbrush #1: Ergonomic bamboo handle + tapered neck + 6 sculpted ivory bristle tuft clusters.
  mb.add_tapered_tube_path({{tx - 0.012f, vy + 0.018f, tz + 0.002f}, {tx + 0.004f, vy + 0.105f, tz + 0.006f},
                            {tx + 0.016f, vy + 0.155f, tz + 0.009f}, {tx + 0.020f, vy + 0.184f, tz + 0.011f}},
                           {0.0052f, 0.0044f, 0.0030f, 0.0042f}, 10, kTurnedOakWood, 0.68f, 244u);
  for (int row = 0; row < 3; ++row) {
    const float by_t = vy + 0.162f + static_cast<float>(row) * 0.0085f;
    for (float dz_t : {-0.0028f, 0.0028f}) {
      mb.add_rounded_box(tx + 0.020f, by_t - 0.0032f, tz + 0.010f + dz_t - 0.0022f,
                         tx + 0.030f, by_t + 0.0032f, tz + 0.010f + dz_t + 0.0022f,
                         0.0016f, 0.0008f, 2, kGlazedPorcelain, 0.96f, 248u);
    }
  }

  // Toothbrush #2: Matte eucalyptus-sage handle + tapered neck + 6 sculpted white/mint bristle tufts.
  mb.add_tapered_tube_path({{tx + 0.011f, vy + 0.018f, tz - 0.004f}, {tx - 0.004f, vy + 0.100f, tz - 0.009f},
                            {tx - 0.016f, vy + 0.146f, tz - 0.013f}, {tx - 0.021f, vy + 0.174f, tz - 0.015f}},
                           {0.0052f, 0.0044f, 0.0030f, 0.0042f}, 10, kAccentCeramic, 0.56f, 244u);
  for (int row = 0; row < 3; ++row) {
    const float by_t = vy + 0.152f + static_cast<float>(row) * 0.0085f;
    for (float dz_t : {-0.0028f, 0.0028f}) {
      mb.add_rounded_box(tx - 0.031f, by_t - 0.0032f, tz - 0.015f + dz_t - 0.0022f,
                         tx - 0.021f, by_t + 0.0032f, tz - 0.015f + dz_t + 0.0022f,
                         0.0016f, 0.0008f, 2, kGlazedPorcelain, 0.95f, 248u);
    }
  }

  // Standing toothpaste tube: octagonal flip-top cap, smooth crimped tube body, graphic stripe & tail fold bar.
  const float px = tx + 0.095f, pz = tz - 0.015f;
  mb.add_vertical_frustum(px, pz, vy, vy + 0.019f, 0.0138f, 0.0132f, 8, kGlazedPorcelain, 0.94f, 246u);
  mb.add_elliptical_lathe_closed(
      px, pz,
      {{vy + 0.018f, 0.0f, 0.0f}, {vy + 0.018f, 0.0185f, 0.0165f}, {vy + 0.068f, 0.0215f, 0.0125f},
       {vy + 0.118f, 0.0245f, 0.0065f}, {vy + 0.130f, 0.0255f, 0.0030f}, {vy + 0.130f, 0.0f, 0.0f}},
      18, kGlazedPorcelain, 0.92f, 246u);
  // Contrasting sage-slate toothpaste label band & flattened metallic top crimp-seal lip.
  mb.add_elliptical_lathe_closed(
      px, pz,
      {{vy + 0.048f, 0.0f, 0.0f}, {vy + 0.048f, 0.0212f, 0.0148f},
       {vy + 0.088f, 0.0230f, 0.0110f}, {vy + 0.088f, 0.0f, 0.0f}},
      18, kPebbledGymVinyl, 0.18f, 242u);
  mb.add_rounded_box(px - 0.026f, vy + 0.128f, pz - 0.0036f, px + 0.026f, vy + 0.135f, pz + 0.0036f,
                     0.0018f, 0.0008f, 2, kBrushedChromeBrass, 0.72f, 244u);
}

/// 9. Shower Micro-Details: Sleek Brushed-Chrome Corner Shower Caddy / Shelf Lip
///    with Translucent Glass & Amber Pump Bottles, Natural Loofah & Teak Soap Dish,
///    Chrome Fixture Wall Escutcheons, Rainhead Nozzle Face, Door Hinges & Water-Seal Strip.
inline void append_bathroom_shower_caddy_and_seals(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;

  // B7. Sleek brushed-chrome corner shower caddy (`9.555..9.848, y=1.26..1.31, z=7.115..7.344`).
  mb.add_box(9.555f, 1.260f, 7.115f, 9.848f, 1.270f, 7.344f, kClearArchGlass, 0.50f, 248u);
  mb.add_rounded_box(9.830f, 1.244f, 7.136f, 9.852f, 1.276f, 7.186f, 0.004f, 0.0015f, 2, kBrushedChromeBrass, 0.82f, 244u);
  mb.add_rounded_box(9.596f, 1.244f, 7.326f, 9.646f, 1.276f, 7.352f, 0.004f, 0.0015f, 2, kBrushedChromeBrass, 0.82f, 244u);
  const float y_rail = 1.304f;
  mb.add_tube_path({{9.848f, y_rail, 7.124f}, {9.566f, y_rail, 7.124f}, {9.566f, y_rail, 7.346f}},
                   0.0044f, 10, kBrushedChromeBrass, 0.84f, 248u);
  mb.add_box(9.554f, 1.258f, 7.113f, 9.848f, 1.272f, 7.121f, kBrushedChromeBrass, 0.80f, 244u);
  mb.add_box(9.553f, 1.258f, 7.121f, 9.561f, 1.272f, 7.346f, kBrushedChromeBrass, 0.80f, 244u);
  for (const F2& p : std::array<F2, 4>{{{9.815f, 7.124f}, {9.566f, 7.124f}, {9.566f, 7.225f}, {9.566f, 7.322f}}}) {
    mb.add_vertical_frustum(p[0], p[1], 1.256f, y_rail + 0.004f, 0.0048f, 0.0044f, 10, kBrushedChromeBrass, 0.84f, 246u);
  }
  add_apothecary_pump_bottle(mb, 9.615f, 1.270f, 7.215f, 0.027f, 0.168f, -2.35f, kClearArchGlass, 0.50f, kBrushedChromeBrass, 0.82f, true, true);
  add_apothecary_pump_bottle(mb, 9.705f, 1.270f, 7.255f, 0.027f, 0.156f, -2.55f, kAccentCeramic, 0.12f, kBrushedChromeBrass, 0.82f, true, false);
  add_apothecary_pump_bottle(mb, 9.785f, 1.270f, 7.195f, 0.025f, 0.144f, -2.85f, kGlazedPorcelain, 0.88f, kBrushedChromeBrass, 0.82f, true, false);
  mb.add_rounded_box(9.592f, 1.270f, 7.132f, 9.668f, 1.278f, 7.174f, 0.006f, 0.002f, 2, kTurnedOakWood, 0.34f, 234u);
  mb.add_rounded_box(9.600f, 1.278f, 7.138f, 9.660f, 1.298f, 7.168f, 0.009f, 0.004f, 3, kLinenFabric, 0.86f, 244u);
  // Natural woven bath loofah resting beside the teak soap dish on shower shelf.
  mb.add_ellipsoid({9.725f, 1.292f, 7.152f}, 0.032f, 0.022f, 0.024f, 7, 12, kWovenRugTowel, 0.54f, 236u);

  // B8. Crisp brushed-chrome shower wall escutcheons & overhead rainhead micro-nozzle face disc!
  mb.add_lathe_oriented({9.852f, 2.21f, 6.86f}, {0.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.032f, 0.032f}, {0.010f, 0.030f, 0.030f},
                         {0.014f, 0.018f, 0.018f}, {0.014f, 0.0f, 0.0f}},
                        18, kBrushedChromeBrass, 0.84f, 248u);
  for (float sy_m : {1.26f, 1.90f}) {
    mb.add_lathe_oriented({9.852f, sy_m, 6.58f}, {0.0f, 0.0f, 1.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                          {{0.0f, 0.0f, 0.0f}, {0.0f, 0.024f, 0.024f}, {0.008f, 0.022f, 0.022f},
                           {0.012f, 0.014f, 0.014f}, {0.012f, 0.0f, 0.0f}},
                          16, kBrushedChromeBrass, 0.82f, 246u);
  }
  // Underside rain showerhead nozzle plate + 3 concentric micro-jet rings (`9.32, 2.148, 6.86`).
  mb.add_oval_ring_oriented({9.32f, kShowerRainHeadHeightM - 0.001f, 6.86f},
                            {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                            0.0f, -0.0025f, 0.0025f, 0.136f, 0.136f, 0.124f, 0.124f, 26, kBrushedChromeBrass, 0.84f);
  for (float nr : {0.042f, 0.078f, 0.110f}) {
    mb.add_oval_ring_oriented({9.32f, kShowerRainHeadHeightM - 0.002f, 6.86f},
                              {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                              0.0f, -0.0018f, 0.0018f, nr, nr, nr - 0.0035f, nr - 0.0035f, 20, kDarkAnodizedMetal, 0.28f);
  }

  // B9. Brushed-chrome glass door hinges (`y=0.38, 1.78`), curb clamps & vertical water-seal strip.
  for (float hy : {0.38f, 1.78f}) {
    mb.add_rounded_box(8.724f, hy - 0.044f, 7.338f, 8.788f, hy + 0.044f, 7.352f, 0.005f, 0.002f, 2, kBrushedChromeBrass, 0.82f, 244u);
    mb.add_vertical_frustum(8.756f, 7.332f, hy - 0.040f, hy + 0.040f, 0.011f, 0.011f, 14, kBrushedChromeBrass, 0.84f, 248u);
    mb.add_rounded_box(8.734f, hy - 0.036f, 7.272f, 8.752f, hy + 0.036f, 7.332f, 0.005f, 0.002f, 2, kBrushedChromeBrass, 0.84f, 248u);
    mb.add_rounded_box(8.760f, hy - 0.036f, 7.272f, 8.778f, hy + 0.036f, 7.332f, 0.005f, 0.002f, 2, kBrushedChromeBrass, 0.84f, 248u);
    for (float dy_f : {-0.018f, 0.018f}) {
      mb.add_ellipsoid({8.734f, hy + dy_f, 7.296f}, 0.003f, 0.0065f, 0.0065f, 5, 10, kBrushedChromeBrass, 0.72f, 240u);
      mb.add_ellipsoid({8.778f, hy + dy_f, 7.296f}, 0.003f, 0.0065f, 0.0065f, 5, 10, kBrushedChromeBrass, 0.72f, 240u);
    }
  }
  for (float cz_c : {6.46f, 7.16f}) {
    mb.add_rounded_box(8.734f, 0.048f, cz_c - 0.026f, 8.752f, 0.094f, cz_c + 0.026f, 0.004f, 0.002f, 2, kBrushedChromeBrass, 0.82f, 246u);
    mb.add_rounded_box(8.760f, 0.048f, cz_c - 0.026f, 8.778f, 0.094f, cz_c + 0.026f, 0.004f, 0.002f, 2, kBrushedChromeBrass, 0.82f, 246u);
  }
  // Vertical translucent water-seal gasket along free glass edge (`x` strictly within `[8.752, 8.760]` for clear fin!).
  mb.add_box(8.751f, 0.074f, 6.351f, 8.761f, 2.116f, 6.361f, kGlazedPorcelain, 0.92f, 246u);
  mb.add_box(8.754f, 0.074f, 6.339f, 8.758f, 2.116f, 6.351f, kClearArchGlass, 0.50f, 250u);
  mb.add_box(8.749f, 2.115f, 6.348f, 8.763f, 2.123f, 6.362f, kBrushedChromeBrass, 0.82f, 246u);
  mb.add_box(8.749f, 0.068f, 6.348f, 8.763f, 0.076f, 6.362f, kBrushedChromeBrass, 0.82f, 246u);
}

}  // namespace bs::scene::detail::kb_props
