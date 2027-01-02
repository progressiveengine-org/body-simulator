// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Baunatal Union Twin Apartment (Wanddurchbruch) & Architectural Micro-Detail
 * Builders (`bs::scene::detail::twin`, C++20/C++23).
 *
 * Header-only companion to `apartment_world.cpp` and `apartment_decor_details.cpp`
 * providing watertight, outward-wound procedural geometry for:
 *   1. Framed structural Wanddurchbruch archway (`x = 9.86..10.00, z = 2.80..4.40`),
 *   2. Adjoining 7.2 m x 7.5 m Twin Apartment Wing (`x = 10.00..17.20`) with
 *      open-sky European Lichthof courtyard setback (`x = 10.00..12.60, z > 4.58`),
 *      North Medical Archive & Engineering Study/Workshop (BaunaMesh radio,
 *      surgical tray, oak bookcase, reading corner) & South Guest/Pantry Suite,
 *   3. Architectural & furniture micro-detail upgrades: organic multi-fold
 *      bedroom duvet + pinched pillows + waffle throw, layered relief botanical
 *      wall art / triptychs, ribbed European panel radiators & wall switches,
 *      brushed-chrome shower U-channels + drain grate + South heated towel rail,
 *      and recessed kitchen oven cavity with interior wire rack & props.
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
#include "scene/apartment_guest_wardrobe_props.h"
#include "scene/apartment_interior_microprops.h"

namespace bs::scene::detail::twin {

// ============================================================================
// 1. Watertight Cloth-Drape & Pinched-Pillow Primitives
// ============================================================================

inline void emit_two_sided_grid_tw(ApartmentMeshBuilder& mb, int w, int h,
                                   const std::vector<F3>& pt, const std::vector<F3>& pb,
                                   uint8_t mat_id, float u_tag, uint8_t ao_top, uint8_t ao_bot,
                                   bool top_is_du_x_dv) {
  auto emit_side = [&](const std::vector<F3>& p, bool du_x_dv, uint8_t ao) {
    const size_t vb = mb.mesh.positions.size() / 3u, tb = mb.mesh.indices.size() / 3u;
    std::vector<uint32_t> g(static_cast<size_t>(w * h));
    for (int iv = 0; iv < h; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(h - 1);
      for (int iu = 0; iu < w; ++iu) {
        const size_t idx = static_cast<size_t>(iv * w + iu);
        g[idx] = mb.push_vertex(p[idx], {0.0f, 1.0f, 0.0f}, mat_id, {u_tag, v}, ao);
      }
    }
    for (int iv = 0; iv + 1 < h; ++iv) {
      for (int iu = 0; iu + 1 < w; ++iu) {
        const uint32_t a = g[static_cast<size_t>(iv * w + iu)], b = g[static_cast<size_t>(iv * w + iu + 1)];
        const uint32_t c = g[static_cast<size_t>((iv + 1) * w + iu + 1)], d = g[static_cast<size_t>((iv + 1) * w + iu)];
        if (du_x_dv) { mb.push_tri_idx(a, b, c); mb.push_tri_idx(a, c, d); }
        else         { mb.push_tri_idx(a, d, c); mb.push_tri_idx(a, c, b); }
      }
    }
    mb.recompute_smooth_normals(vb, tb);
  };
  emit_side(pt, top_is_du_x_dv, ao_top);
  emit_side(pb, !top_is_du_x_dv, ao_bot);
  auto edge_q = [&](size_t i0, size_t i1, float v_uv, bool rev) {
    if (rev) mb.add_flat_quad(pt[i0], pt[i1], pb[i1], pb[i0], mat_id, u_tag, v_uv, ao_top);
    else     mb.add_flat_quad(pt[i0], pb[i0], pb[i1], pt[i1], mat_id, u_tag, v_uv, ao_top);
  };
  for (int iu = 0; iu + 1 < w; ++iu) {
    const size_t b0 = static_cast<size_t>(iu), t0 = static_cast<size_t>((h - 1) * w + iu);
    edge_q(b0, b0 + 1u, 0.0f, !top_is_du_x_dv);
    edge_q(t0, t0 + 1u, 1.0f, top_is_du_x_dv);
  }
  for (int iv = 0; iv + 1 < h; ++iv) {
    const size_t l0 = static_cast<size_t>(iv * w), l1 = static_cast<size_t>((iv + 1) * w);
    edge_q(l0, l1, 0.5f, top_is_du_x_dv);
    edge_q(l0 + static_cast<size_t>(w - 1), l1 + static_cast<size_t>(w - 1), 0.5f, !top_is_du_x_dv);
  }
}

template <typename EvalFn>
inline void add_draped_shell_tw(ApartmentMeshBuilder& mb, int nu, int nv, EvalFn&& eval_top_thick,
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
  emit_two_sided_grid_tw(mb, w, h, pt, pb, mat_id, u_tag, ao,
                         static_cast<uint8_t>(ao > 14u ? ao - 14u : ao), false);
}

inline float smoothstep_tw(float e0, float e1, float x) noexcept {
  const float t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline float spow_tw(float v, float e) noexcept {
  const float a = std::fabs(v);
  return (a < 1e-7f) ? 0.0f : ((v >= 0.0f) ? std::pow(a, e) : -std::pow(a, e));
}

/// Sculpted softly-pinched plump linen pillow with corner ears, pinched edge seam & natural creases.
inline void add_pinched_linen_pillow(ApartmentMeshBuilder& mb, const F3& center,
                                     float half_w, float half_thick, float half_h,
                                     float yaw_rad, float recline_rad, float seed,
                                     uint8_t mat_id, float u_tag, uint8_t ao) {
  const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  const float cp = std::cos(recline_rad), sp = std::sin(recline_rad);
  const F3 rx{-sy, 0.0f, cy}, uy0{cy, 0.0f, sy}, fz0{0.0f, 1.0f, 0.0f};
  const F3 uy = add3(mul3(uy0, cp), mul3(fz0, sp));
  const F3 fz = add3(mul3(uy0, -sp), mul3(fz0, cp));
  auto xf = [&](float lx, float ly, float lz) -> F3 {
    return add3(center, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };
  constexpr int kRings = 10, kSegs = 28;
  const size_t vb = mb.mesh.positions.size() / 3u, tb = mb.mesh.indices.size() / 3u;
  const uint32_t bp = mb.push_vertex(xf(0.0f, -half_thick * 0.96f, 0.0f), neg3(uy), mat_id, {u_tag, 0.0f}, ao);
  const size_t rc = static_cast<size_t>(kRings - 1);
  std::vector<uint32_t> rings(rc * static_cast<size_t>(kSegs));
  for (size_t r = 0u; r < rc; ++r) {
    const float t = static_cast<float>(r + 1u) / static_cast<float>(kRings);
    const float phi = kPi * (1.0f - t), sph = std::sin(phi), cph = std::cos(phi);
    const float eq_pinch = 0.22f + 0.78f * std::pow(std::fabs(cph), 0.70f);
    const float ly_base = half_thick * spow_tw(cph, 0.88f) * eq_pinch;
    const float r_lat = std::pow(std::max(0.001f, sph), 0.76f);
    for (int i = 0; i < kSegs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(kSegs);
      const float ct = std::cos(th), st = std::sin(th), diag = std::sin(2.0f * th);
      const float ear = 1.0f + 0.068f * (diag * diag) * sph;
      const float waist = 1.0f - 0.042f * std::pow(std::cos(2.0f * th), 2.0f) * sph;
      const float lx = half_w * r_lat * spow_tw(ct, 0.62f) * ear * waist;
      const float lz = half_h * r_lat * spow_tw(st, 0.62f) * ear * waist;
      const float dimple = (cph > 0.0f) ? (-0.11f * half_thick * cph * cph * cph) : 0.0f;
      const float crease = half_thick * (0.048f * sph * std::sin(3.0f * th + seed) +
                                         0.032f * sph * std::cos(5.0f * th - 1.3f * seed));
      const float sag_z = -0.012f * half_h * (1.0f - st) * sph;
      rings[r * static_cast<size_t>(kSegs) + static_cast<size_t>(i)] =
          mb.push_vertex(xf(lx, ly_base + dimple + crease, lz + sag_z), uy, mat_id, {u_tag, t}, ao);
    }
  }
  const uint32_t tp = mb.push_vertex(xf(0.0f, half_thick * 0.87f, 0.0f), uy, mat_id, {u_tag, 1.0f}, ao);
  mb.stitch_closed_rings(bp, tp, rings, rc, kSegs);
  mb.recompute_smooth_normals(vb, tb);
}

// ============================================================================
// 2. Organic Bedroom Bedding Upgrade (Billowing Duvet, Pinched Pillows, Throw)
// ============================================================================

inline void append_organic_bedroom_bedding(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;

  // 1. Organically draped billowing multi-fold Scandinavian linen duvet (`26 x 28`)
  add_draped_shell_tw(mb, 26, 28, [](float u, float v) -> std::pair<F3, float> {
    const float side_d = std::max(smoothstep_tw(0.18f, 0.0f, v), smoothstep_tw(0.82f, 1.0f, v));
    const float foot_d = smoothstep_tw(0.81f, 1.0f, u);
    const float ov = std::clamp(std::max(side_d, foot_d), 0.0f, 1.0f);
    const float sv = (v - 0.5f) * 2.0f, sgn_z = (sv >= 0.0f) ? 1.0f : -1.0f;
    const float ff = std::min(1.0f, std::fabs(sv) / 0.64f);
    const float sh_z = 0.778f * (ff - 0.035f * ff * ff * (1.0f - ff));
    const float pleat_z = side_d * (0.014f * std::sin(u * 5.0f * kPi + 0.4f) + 0.008f * std::cos(u * 9.0f * kPi - 0.7f));
    const float z_pos = 6.00f + sgn_z * (sh_z + 0.088f * std::sin(side_d * kHalfPi) + 0.018f * side_d * side_d) + pleat_z;
    const float u_top = std::min(1.0f, u / 0.81f);
    const float head_w = (1.0f - u_top) * (0.024f * std::sin(v * 2.6f * kPi + 0.5f) + 0.012f * std::cos(v * 5.0f * kPi));
    const float x_pos = 0.80f + 1.44f * u_top + head_w + 0.072f * std::sin(foot_d * kHalfPi) +
                        foot_d * 0.011f * std::sin(v * 6.0f * kPi + 0.3f);
    const float cm = (1.0f - ov) * smoothstep_tw(0.0f, 0.14f, u);
    const float loft = cm * (0.026f * std::sin(u_top * kPi) * std::sin(std::clamp(v, 0.0f, 1.0f) * kPi) +
                             0.014f * std::sin(u * 3.2f * kPi + v * 1.4f * kPi) +
                             0.009f * std::cos(u * 2.1f * kPi - v * 3.5f * kPi + 0.8f) +
                             0.006f * std::sin(u * 6.0f * kPi + 0.4f) * std::sin(v * 4.0f * kPi));
    const float drop_y = std::max(0.215f * std::pow(side_d, 1.65f), 0.195f * std::pow(foot_d, 1.65f)) +
                         0.016f * side_d * foot_d + 0.010f * ov * std::sin(u * 7.0f * kPi + v * 5.0f * kPi);
    return {{x_pos, kBedMattressHeightM + 0.056f + loft - drop_y, z_pos}, 0.044f - 0.020f * ov};
  }, kLinenFabric, 0.84f, 240u);

  // 2. Organically rolled/turned-back ivory linen top-sheet cuff (`x = 0.69..0.94`)
  add_draped_shell_tw(mb, 10, 22, [](float u, float v) -> std::pair<F3, float> {
    const float side_d = std::max(smoothstep_tw(0.14f, 0.0f, v), smoothstep_tw(0.86f, 1.0f, v));
    const float sv = (v - 0.5f) * 2.0f, sgn_z = (sv >= 0.0f) ? 1.0f : -1.0f;
    const float z_pos = 6.00f + sgn_z * (0.785f * std::min(1.0f, std::fabs(sv) / 0.72f) + 0.072f * std::sin(side_d * kHalfPi));
    const float x_pos = 0.69f + 0.25f * u + 0.022f * std::sin(v * 2.6f * kPi + 0.5f) + 0.009f * std::cos(v * 5.0f * kPi);
    const float y_pos = kBedMattressHeightM + 0.068f + 0.018f * std::sin(u * kPi) +
                        0.006f * std::sin(v * 4.0f * kPi + u * 2.0f) - 0.165f * side_d * side_d;
    return {{x_pos, y_pos, z_pos}, 0.020f - 0.006f * side_d};
  }, kLinenFabric, 0.90f, 244u);

  // 3. Softly pinched, curved plump sleeping, Euro & lumbar pillows
  add_pinched_linen_pillow(mb, {0.42f, kBedMattressHeightM + 0.162f, 5.60f}, 0.355f, 0.095f, 0.225f, 0.04f, 0.42f, 0.7f, kLinenFabric, 0.88f, 244u);
  add_pinched_linen_pillow(mb, {0.42f, kBedMattressHeightM + 0.162f, 6.40f}, 0.355f, 0.095f, 0.225f, -0.05f, 0.40f, 2.3f, kLinenFabric, 0.88f, 244u);
  add_pinched_linen_pillow(mb, {0.60f, kBedMattressHeightM + 0.180f, 5.66f}, 0.235f, 0.072f, 0.215f, 0.12f, 0.28f, 1.5f, kLinenFabric, 0.46f, 242u);
  add_pinched_linen_pillow(mb, {0.60f, kBedMattressHeightM + 0.180f, 6.34f}, 0.235f, 0.072f, 0.215f, -0.11f, 0.31f, 3.8f, kLinenFabric, 0.66f, 242u);
  add_pinched_linen_pillow(mb, {0.74f, kBedMattressHeightM + 0.118f, 6.00f}, 0.285f, 0.062f, 0.122f, 0.03f, 0.22f, 5.1f, kLinenFabric, 0.24f, 240u);

  // 4. Warm folded waffle-knit throw blanket casually draped over foot & NE corner
  add_draped_shell_tw(mb, 16, 24, [](float u, float v) -> std::pair<F3, float> {
    const float sl = smoothstep_tw(0.18f, 0.0f, v), sr = smoothstep_tw(0.86f, 1.0f, v), fd = smoothstep_tw(0.76f, 1.0f, u);
    const float ov = std::clamp(std::max({sl, sr, fd}), 0.0f, 1.0f);
    const float sv = (v - 0.5f) * 2.0f, sgn_z = (sv >= 0.0f) ? 1.0f : -1.0f;
    const float x_pos = 1.68f + 0.55f * std::min(1.0f, u / 0.76f) + 0.065f * (v - 0.5f) + 0.014f * std::sin(v * 3.5f * kPi) +
                        0.075f * std::sin(fd * kHalfPi) + fd * 0.012f * std::sin(v * 6.0f * kPi);
    const float z_pos = 6.00f + sgn_z * (0.805f * std::min(1.0f, std::fabs(sv) / 0.68f) +
                                         0.088f * std::sin(std::max(sl, sr) * kHalfPi)) + sl * 0.014f * std::sin(u * 5.0f * kPi);
    const float fold = (1.0f - ov) * (0.015f * std::sin(u * 3.0f * kPi + 0.4f) + 0.008f * std::cos(v * 4.0f * kPi - u * 2.0f));
    const float drop_y = 0.235f * std::pow(std::max(sl, fd), 1.6f) + 0.185f * std::pow(sr, 1.6f) + 0.012f * ov * std::sin(u * 6.0f * kPi);
    return {{x_pos, kBedMattressHeightM + 0.098f + fold - drop_y, z_pos}, 0.016f};
  }, kWovenRugTowel, 0.78f, 240u);
}

// ============================================================================
// 3. Layered Relief Botanical & Architectural Framed Wall Art / Triptych
// ============================================================================

inline void append_relief_botanical_panel_z(ApartmentMeshBuilder& mb, float px0, float px1,
                                            float py0, float py1, float z_face, float dir,
                                            float accent_u, int variant) {
  using namespace apartment_mat;
  const float w = px1 - px0, h = py1 - py0, cx = 0.5f * (px0 + px1), cy = 0.5f * (py0 + py1);
  const float z0 = (dir > 0.0f) ? z_face : (z_face - 0.0045f), z1 = (dir > 0.0f) ? (z_face + 0.0045f) : z_face;
  const float z2 = (dir > 0.0f) ? (z_face + 0.0085f) : (z_face - 0.0085f);
  const float zb0 = std::min(z_face, z2), zb1 = std::max(z_face, z2);
  mb.add_box(px0, py0, z0, px1, py1, z1, kLinenFabric, 0.84f, 242u);
  if (variant % 3 == 0) {
    const float rad = std::min(w, h) * 0.24f;
    mb.add_oval_disc_oriented({cx + 0.14f * w, cy + 0.16f * h, z_face}, {dir, 0.0f, 0.0f}, {0.0f, 0.0f, dir},
                              {0.0f, -1.0f, 0.0f}, 0.0f, 0.004f, 0.0085f, rad, rad, 20, kTerracottaPot, 0.50f);
    mb.add_box(px0 + 0.08f * w, py0 + 0.08f * h, zb0, px1 - 0.08f * w, py0 + 0.34f * h, zb1, kLinenFabric, accent_u, 236u);
    mb.add_box(px0 + 0.08f * w, py0 + 0.34f * h, zb0, px1 - 0.08f * w, py0 + 0.355f * h, zb1, kBrushedChromeBrass, 0.24f, 240u);
  } else if (variant % 3 == 1) {
    const float aw = 0.34f * w;
    mb.add_box(cx - aw, py0 + 0.10f * h, zb0, cx + aw, cy + 0.06f * h, zb1, kLinenFabric, accent_u, 236u);
    mb.add_oval_disc_oriented({cx, cy + 0.06f * h, z_face}, {dir, 0.0f, 0.0f}, {0.0f, 0.0f, dir}, {0.0f, -1.0f, 0.0f},
                              0.0f, 0.004f, 0.0085f, aw, aw * 0.92f, 20, kLinenFabric, accent_u);
    mb.add_box(cx - 0.18f * w, py0 + 0.10f * h, zb0, cx + 0.18f * w, cy - 0.06f * h, zb1, kTerracottaPot, 0.46f, 234u);
    mb.add_oval_disc_oriented({cx, cy - 0.06f * h, z_face}, {dir, 0.0f, 0.0f}, {0.0f, 0.0f, dir}, {0.0f, -1.0f, 0.0f},
                              0.0f, 0.004f, 0.0095f, 0.18f * w, 0.18f * w, 18, kTerracottaPot, 0.46f);
  } else {
    mb.add_box(px0 + 0.10f * w, py0 + 0.12f * h, zb0, cx + 0.05f * w, py0 + 0.52f * h, zb1, kLinenFabric, 0.38f, 236u);
    mb.add_box(cx - 0.08f * w, cy - 0.04f * h, zb0, px1 - 0.10f * w, py1 - 0.14f * h, zb1, kPebbledGymVinyl, 0.22f, 234u);
    mb.add_box(px0 + 0.14f * w, cy + 0.02f * h, zb0, px1 - 0.14f * w, cy + 0.040f * h, zb1, kBrushedChromeBrass, 0.24f, 240u);
    mb.add_box(cx - 0.015f * w, py0 + 0.14f * h, zb0, cx + 0.015f * w, py1 - 0.14f * h, zb1, kDarkAnodizedMetal, 0.28f, 234u);
  }
  const float zs = z_face + dir * 0.0105f, lscale = std::min(w, h);
  const F3 s0{cx - 0.16f * w, py0 + 0.12f * h, zs}, s1{cx - 0.04f * w, cy + 0.02f * h, zs}, s2{cx + 0.12f * w, py1 - 0.16f * h, zs};
  mb.add_tapered_tube_path({s0, s1, s2}, {0.0038f, 0.0030f, 0.0018f}, 6, kDarkAnodizedMetal, 0.28f, 232u);
  for (int lf = 0; lf < 5; ++lf) {
    const float frac = 0.26f + 0.16f * static_cast<float>(lf), side = (lf % 2 == 0) ? 1.0f : -1.0f;
    const F3 anc{s0[0] + (s2[0] - s0[0]) * frac, s0[1] + (s2[1] - s0[1]) * frac, zs};
    mb.add_sculpted_botanical_leaf(anc, norm3({side * 0.78f, 0.62f, 0.0f}), {0.0f, 0.0f, dir},
                                   0.20f * lscale, 0.095f * lscale, 0.003f, 0.003f,
                                   kBotanicalLeaf, 0.44f + 0.07f * static_cast<float>(lf % 3), 238u);
  }
}

inline void append_layered_wall_art_z(ApartmentMeshBuilder& mb, float x0, float x1, float y0, float y1,
                                      float z_wall, bool faces_pos_z, float accent_u_tag) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f, fw = 0.028f;
  const float z_lo = std::min(z_wall, z_wall + dir * 0.036f), z_hi = std::max(z_wall, z_wall + dir * 0.036f);
  // Deep gallery oak box frame with dark shadow-gap inner rabbet liner.
  mb.add_box(x0, y0, z_lo, x1, y0 + fw, z_hi, kTurnedOakWood, 0.56f, 232u);
  mb.add_box(x0, y1 - fw, z_lo, x1, y1, z_hi, kTurnedOakWood, 0.56f, 232u);
  mb.add_box(x0, y0 + fw, z_lo, x0 + fw, y1 - fw, z_hi, kTurnedOakWood, 0.56f, 232u);
  mb.add_box(x1 - fw, y0 + fw, z_lo, x1, y1 - fw, z_hi, kTurnedOakWood, 0.56f, 232u);
  const float zc0 = faces_pos_z ? (z_wall + 0.004f) : (z_wall - 0.012f);
  const float zc1 = faces_pos_z ? (z_wall + 0.012f) : (z_wall - 0.004f);
  const float z_face = faces_pos_z ? zc1 : zc0;
  mb.add_box(x0 + fw, y0 + fw, zc0, x1 - fw, y1 - fw, zc1, kWallPlasterFine, 0.92f, 238u);
  // Crisp dark rabbet shadow-gap trim recessed inside oak frame perimeter.
  const float zr0 = std::min(z_face, z_face + dir * 0.014f), zr1 = std::max(z_face, z_face + dir * 0.014f);
  mb.add_box(x0 + fw, y0 + fw, zr0, x1 - fw, y0 + fw + 0.005f, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(x0 + fw, y1 - fw - 0.005f, zr0, x1 - fw, y1 - fw, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(x0 + fw, y0 + fw + 0.005f, zr0, x0 + fw + 0.005f, y1 - fw - 0.005f, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(x1 - fw - 0.005f, y0 + fw + 0.005f, zr0, x1 - fw, y1 - fw - 0.005f, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  // Recessed museum-board passe-partout mat with crisp 45-degree inner bevel windows.
  const float ix0 = x0 + fw + 0.005f, ix1 = x1 - fw - 0.005f;
  const float iy0 = y0 + fw + 0.005f, iy1 = y1 - fw - 0.005f;
  const float iw = ix1 - ix0, ih = iy1 - iy0;
  const float z_mat_front = z_face + dir * 0.0085f;
  if (iw > 0.72f) {
    const float cell_w = iw / 3.0f;
    for (int p = 0; p < 3; ++p) {
      const float cx0 = ix0 + static_cast<float>(p) * cell_w;
      const float cx1 = cx0 + cell_w;
      const float bx = std::clamp(0.11f * cell_w, 0.022f, 0.044f);
      const float by = std::clamp(0.105f * ih, 0.032f, 0.062f);
      microprops::append_beveled_mat_aperture_z(mb, cx0, cx1, iy0, iy1, z_face, z_mat_front, dir,
                                                bx, by, 0.0085f, kWallPlasterFine, 0.95f, 242u);
      append_relief_botanical_panel_z(mb, cx0 + bx + 0.0085f, cx1 - bx - 0.0085f,
                                      iy0 + by + 0.0085f, iy1 - by - 0.0085f, z_face, dir, accent_u_tag, p);
    }
  } else {
    const float bx = std::clamp(0.10f * iw, 0.028f, 0.056f);
    const float by = std::clamp(0.105f * ih, 0.032f, 0.062f);
    microprops::append_beveled_mat_aperture_z(mb, ix0, ix1, iy0, iy1, z_face, z_mat_front, dir,
                                              bx, by, 0.0085f, kWallPlasterFine, 0.95f, 242u);
    append_relief_botanical_panel_z(mb, ix0 + bx + 0.0085f, ix1 - bx - 0.0085f,
                                    iy0 + by + 0.0085f, iy1 - by - 0.0085f,
                                    z_face, dir, accent_u_tag, (accent_u_tag > 0.50f) ? 1 : 0);
  }
}

inline void append_layered_wall_art_x(ApartmentMeshBuilder& mb, float z0, float z1, float y0, float y1,
                                      float x_wall, bool faces_pos_x, float accent_u_tag) {
  using namespace apartment_mat;
  const float dir = faces_pos_x ? 1.0f : -1.0f, fw = 0.028f;
  const float x_lo = std::min(x_wall, x_wall + dir * 0.036f), x_hi = std::max(x_wall, x_wall + dir * 0.036f);
  mb.add_box(x_lo, y0, z0, x_hi, y0 + fw, z1, kTurnedOakWood, 0.56f, 232u);
  mb.add_box(x_lo, y1 - fw, z0, x_hi, y1, z1, kTurnedOakWood, 0.56f, 232u);
  mb.add_box(x_lo, y0 + fw, z0, x_hi, y1 - fw, z0 + fw, kTurnedOakWood, 0.56f, 232u);
  mb.add_box(x_lo, y0 + fw, z1 - fw, x_hi, y1 - fw, z1, kTurnedOakWood, 0.56f, 232u);
  const float xc0 = faces_pos_x ? (x_wall + 0.004f) : (x_wall - 0.012f);
  const float xc1 = faces_pos_x ? (x_wall + 0.012f) : (x_wall - 0.004f);
  const float x_face = faces_pos_x ? xc1 : xc0;
  mb.add_box(xc0, y0 + fw, z0 + fw, xc1, y1 - fw, z1 - fw, kWallPlasterFine, 0.92f, 238u);
  const float xr_lo = std::min(x_face, x_face + dir * 0.014f), xr_hi = std::max(x_face, x_face + dir * 0.014f);
  mb.add_box(xr_lo, y0 + fw, z0 + fw, xr_hi, y0 + fw + 0.005f, z1 - fw, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(xr_lo, y1 - fw - 0.005f, z0 + fw, xr_hi, y1 - fw, z1 - fw, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(xr_lo, y0 + fw + 0.005f, z0 + fw, xr_hi, y1 - fw - 0.005f, z0 + fw + 0.005f, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(xr_lo, y0 + fw + 0.005f, z1 - fw - 0.005f, xr_hi, y1 - fw - 0.005f, z1 - fw, kDarkAnodizedMetal, 0.26f, 212u);
  const float iz0 = z0 + fw + 0.005f, iz1 = z1 - fw - 0.005f;
  const float iy0 = y0 + fw + 0.005f, iy1 = y1 - fw - 0.005f;
  const float iw = iz1 - iz0, ih = iy1 - iy0;
  const int panels = (iw > 0.72f) ? 2 : 1;
  const float cell_w = iw / static_cast<float>(panels);
  const float x_mat_front = x_face + dir * 0.0085f;
  const float xr0 = faces_pos_x ? x_face : (x_face - 0.0040f), xr1 = faces_pos_x ? (x_face + 0.0040f) : x_face;
  const float xb0 = faces_pos_x ? x_face : (x_face - 0.0075f), xb1 = faces_pos_x ? (x_face + 0.0075f) : x_face;
  const float xs = x_face + dir * 0.0095f;
  for (int p = 0; p < panels; ++p) {
    const float cz0 = iz0 + static_cast<float>(p) * cell_w, cz1 = cz0 + cell_w;
    const float bz = std::clamp(0.11f * cell_w, 0.026f, 0.052f);
    const float by = std::clamp(0.105f * ih, 0.032f, 0.060f);
    microprops::append_beveled_mat_aperture_x(mb, cz0, cz1, iy0, iy1, x_face, x_mat_front, dir,
                                              bz, by, 0.0085f, kWallPlasterFine, 0.95f, 242u);
    const float pz0 = cz0 + bz + 0.0085f, pz1 = cz1 - bz - 0.0085f;
    const float py0 = iy0 + by + 0.0085f, py1 = iy1 - by - 0.0085f;
    const float pw = pz1 - pz0, ph = py1 - py0;
    const float cz = 0.5f * (pz0 + pz1), cy = 0.5f * (py0 + py1), rad = std::min(pw, ph) * 0.22f;
    mb.add_box(xr0, py0, pz0, xr1, py1, pz1, kLinenFabric, 0.84f, 242u);
    mb.add_box(xb0, py0 + 0.08f * ph, pz0 + 0.12f * pw, xb1, cy + 0.08f * ph, pz1 - 0.12f * pw, kLinenFabric, accent_u_tag, 236u);
    mb.add_oval_disc_oriented({x_face, cy + 0.14f * ph, cz + 0.10f * pw}, {0.0f, 0.0f, dir}, {dir, 0.0f, 0.0f},
                              {0.0f, 1.0f, 0.0f}, 0.0f, 0.0035f, 0.0080f, rad, rad, 18,
                              (p == 0) ? kTerracottaPot : kPebbledGymVinyl, (p == 0) ? 0.48f : 0.22f);
    const F3 s0{xs, py0 + 0.12f * ph, cz - 0.14f * pw}, s1{xs, cy + 0.02f * ph, cz}, s2{xs, py1 - 0.16f * ph, cz + 0.14f * pw};
    mb.add_tapered_tube_path({s0, s1, s2}, {0.0034f, 0.0026f, 0.0018f}, 6, kDarkAnodizedMetal, 0.28f, 232u);
    const float lscale = std::min(pw, ph);
    for (int lf = 0; lf < 4; ++lf) {
      const float frac = 0.28f + 0.18f * static_cast<float>(lf), side = (lf % 2 == 0) ? 1.0f : -1.0f;
      const F3 anc{xs, s0[1] + (s2[1] - s0[1]) * frac, s0[2] + (s2[2] - s0[2]) * frac};
      mb.add_sculpted_botanical_leaf(anc, norm3({0.0f, 0.62f, side * 0.78f}), {dir, 0.0f, 0.0f},
                                     0.20f * lscale, 0.095f * lscale, 0.0025f, 0.0026f,
                                     kBotanicalLeaf, 0.46f + 0.08f * static_cast<float>(lf % 2), 238u);
    }
  }
}

// ============================================================================
// 4. Ribbed European Panel Radiators & Architectural Light-Switch Plates
// ============================================================================

inline void append_panel_radiator_z(ApartmentMeshBuilder& mb, float x0, float x1,
                                    float y0, float y1, float z_wall, bool faces_pos_z) {
  microprops::append_upgraded_panel_radiator_z(mb, x0, x1, y0, y1, z_wall, faces_pos_z);
}

inline void append_switch_plate_z(ApartmentMeshBuilder& mb, float cx, float cy, float z_wall, bool faces_pos_z) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f, zf = z_wall + dir * 0.008f, zr = z_wall + dir * 0.012f;
  mb.add_box(cx - 0.041f, cy - 0.041f, std::min(z_wall, zf), cx + 0.041f, cy + 0.041f, std::max(z_wall, zf), kGlazedPorcelain, 0.94f, 242u);
  mb.add_box(cx - 0.028f, cy - 0.028f, std::min(zf, zr), cx + 0.028f, cy + 0.028f, std::max(zf, zr), kGlazedPorcelain, 0.96f, 246u);
}

inline void append_switch_plate_x(ApartmentMeshBuilder& mb, float cz, float cy, float x_wall, bool faces_pos_x) {
  using namespace apartment_mat;
  const float dir = faces_pos_x ? 1.0f : -1.0f, xf = x_wall + dir * 0.008f, xr = x_wall + dir * 0.012f;
  mb.add_box(std::min(x_wall, xf), cy - 0.041f, cz - 0.041f, std::max(x_wall, xf), cy + 0.041f, cz + 0.041f, kGlazedPorcelain, 0.94f, 242u);
  mb.add_box(std::min(xf, xr), cy - 0.028f, cz - 0.028f, std::max(xf, xr), cy + 0.028f, cz + 0.028f, kGlazedPorcelain, 0.96f, 246u);
}

// ============================================================================
// 5. Bathroom Hardware Upgrades (Shower U-Channel, Drain Grate, South Towel Rail)
// ============================================================================

inline void append_bathroom_hardware_upgrades(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float fy = kApartmentFloorSurfaceY;

  // 1. Brushed-chrome vertical wall U-channel, bottom curb U-channel & overhead stabilizer T-bar
  mb.add_box(8.738f, 0.052f, 7.343f, 8.774f, 2.132f, 7.355f, kBrushedChromeBrass, 0.78f, 244u);
  mb.add_box(8.738f, 0.052f, 7.326f, 8.751f, 2.132f, 7.343f, kBrushedChromeBrass, 0.80f, 246u);
  mb.add_box(8.761f, 0.052f, 7.326f, 8.774f, 2.132f, 7.343f, kBrushedChromeBrass, 0.80f, 246u);
  mb.add_box(8.738f, 0.048f, 6.358f, 8.751f, 0.074f, 7.326f, kBrushedChromeBrass, 0.78f, 244u);
  mb.add_box(8.761f, 0.048f, 6.358f, 8.774f, 0.074f, 7.326f, kBrushedChromeBrass, 0.78f, 244u);
  mb.add_box(8.746f, 2.121f, 6.358f, 8.766f, 2.134f, 7.343f, kBrushedChromeBrass, 0.80f, 246u);
  mb.add_box(8.736f, 2.084f, 6.404f, 8.776f, 2.136f, 6.462f, kBrushedChromeBrass, 0.82f, 248u);
  mb.add_tube_path({{8.776f, 2.110f, 6.433f}, {9.844f, 2.110f, 6.433f}}, 0.013f, 12, kBrushedChromeBrass, 0.82f, 246u);
  mb.add_box(9.838f, 2.084f, 6.405f, 9.852f, 2.136f, 6.461f, kBrushedChromeBrass, 0.80f, 244u);

  // 2. Detailed brushed-chrome slotted linear shower drain grate (`x = 9.625..9.735, z = 6.46..7.26`)
  mb.add_box(9.634f, fy + 0.012f, 6.472f, 9.726f, fy + 0.015f, 7.248f, kDarkAnodizedMetal, 0.24f, 212u);
  mb.add_box(9.625f, fy + 0.012f, 6.460f, 9.735f, fy + 0.0195f, 6.474f, kBrushedChromeBrass, 0.78f, 242u);
  mb.add_box(9.625f, fy + 0.012f, 7.246f, 9.735f, fy + 0.0195f, 7.260f, kBrushedChromeBrass, 0.78f, 242u);
  mb.add_box(9.625f, fy + 0.012f, 6.474f, 9.638f, fy + 0.0195f, 7.246f, kBrushedChromeBrass, 0.78f, 242u);
  mb.add_box(9.722f, fy + 0.012f, 6.474f, 9.735f, fy + 0.0195f, 7.246f, kBrushedChromeBrass, 0.78f, 242u);
  for (int sl = 0; sl < 18; ++sl) {
    const float sz = 6.494f + static_cast<float>(sl) * 0.043f;
    mb.add_box(9.638f, fy + 0.015f, sz, 9.722f, fy + 0.0195f, sz + 0.022f, kBrushedChromeBrass, 0.80f, 244u);
  }

  // 3. Heated Chrome 8-Rung Ladder Towel Rail on South Wall (`x = 7.74..8.38, y = 0.76..1.72, z = 7.286`)
  const float tz = 7.286f;
  for (float rx : {7.74f, 8.38f}) {
    mb.add_tube_path({{rx, 0.74f, tz}, {rx, 1.72f, tz}}, 0.014f, 12, kBrushedChromeBrass, 0.84f, 246u);
    for (float by : {0.82f, 1.64f}) {
      mb.add_tube_path({{rx, by, tz}, {rx, by, 7.352f}}, 0.0095f, 8, kBrushedChromeBrass, 0.80f, 242u);
      mb.add_box(rx - 0.018f, by - 0.018f, 7.340f, rx + 0.018f, by + 0.018f, 7.353f, kBrushedChromeBrass, 0.80f, 242u);
    }
  }
  for (float ry : {0.84f, 0.96f, 1.08f, 1.20f, 1.32f, 1.44f, 1.56f, 1.66f}) {
    mb.add_tube_path({{7.74f, ry, tz}, {8.38f, ry, tz}}, 0.009f, 10, kBrushedChromeBrass, 0.84f, 246u);
  }
  mb.add_vertical_frustum(8.38f, tz, 0.66f, 0.74f, 0.016f, 0.014f, 12, kBrushedChromeBrass, 0.82f, 244u);
  // Plush warm-ivory bath towel (rung y = 1.44) & sage-green hand towel (rung y = 1.08)
  auto drape_towel = [&](float x0, float w, float y_bar, float drop, float thk, float u_col, int nu, int nv) {
    add_draped_shell_tw(mb, nu, nv, [=](float u, float v) -> std::pair<F3, float> {
      const float x = x0 + w * u, pl = 0.0065f * std::sin(u * 4.0f * kPi + 0.3f) * std::sin(v * kPi);
      if (v < 0.42f) { const float s = v / 0.42f; return {{x, (y_bar - drop * 0.90f) + drop * 0.90f * s, tz + 0.022f - 0.004f * s + pl * 0.6f}, thk}; }
      if (v <= 0.58f) { const float a = ((v - 0.42f) / 0.16f) * kPi; return {{x, y_bar + 0.024f * std::sin(a), tz + 0.022f * std::cos(a)}, thk}; }
      const float s = (v - 0.58f) / 0.42f;
      return {{x, y_bar - drop * s, tz - 0.022f - 0.008f * s - pl}, thk};
    }, kWovenRugTowel, u_col, 244u);
  };
  drape_towel(7.80f, 0.36f, 1.44f, 0.44f, 0.013f, 0.88f, 12, 18);
  drape_towel(8.10f, 0.23f, 1.08f, 0.30f, 0.011f, 0.28f, 10, 16);
}

// ============================================================================
// 6. Kitchen Micro-Detail Upgrades (Oven Interior Rack + Countertop Props)
// ============================================================================

inline void append_kitchen_oven_and_props(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float cy = kKitchenCounterHeightM;

  // 1. Recessed Built-In Oven Cavity with Crisp Interior Wire Rack & Baking Tray behind Glass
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
  for (float kz : {1.92f, 2.04f, 2.24f}) mb.add_tube_path({{9.216f, 0.73f, kz}, {9.190f, 0.73f, kz}}, 0.014f, 10, kBrushedChromeBrass, 0.74f, 244u);

  // 2. Olive-oil glass bottle with amber oil interior, cork collar & brass spout (`9.56, 1.66`)
  const float ox = 9.56f, oz = 1.66f;
  mb.add_elliptical_lathe_closed(ox, oz, {{cy + 0.008f, 0.0f, 0.0f}, {cy + 0.008f, 0.025f, 0.025f},
      {cy + 0.140f, 0.025f, 0.025f}, {cy + 0.140f, 0.0f, 0.0f}}, 16, kTurnedOakWood, 0.24f, 238u);
  mb.add_elliptical_lathe_closed(ox, oz, {{cy, 0.0f, 0.0f}, {cy, 0.030f, 0.030f}, {cy + 0.150f, 0.030f, 0.030f},
      {cy + 0.195f, 0.013f, 0.013f}, {cy + 0.238f, 0.012f, 0.012f}, {cy + 0.238f, 0.0f, 0.0f}}, 18, kClearArchGlass, 0.50f, 248u);
  mb.add_vertical_frustum(ox, oz, cy + 0.236f, cy + 0.252f, 0.013f, 0.012f, 12, kTurnedOakWood, 0.45f, 236u);
  mb.add_tapered_tube_path({{ox, cy + 0.250f, oz}, {ox - 0.004f, cy + 0.278f, oz}, {ox - 0.020f, cy + 0.288f, oz}},
                           {0.0055f, 0.0042f, 0.0032f}, 8, kBrushedChromeBrass, 0.24f, 244u);

  // 3. Turned wooden salt & pepper mills (`9.68, 1.54` oiled oak & `9.70, 1.43` pale beech)
  auto add_mill = [&](float mx, float mz, float h, float u_wood) {
    mb.add_elliptical_lathe_closed(mx, mz, {{cy, 0.0f, 0.0f}, {cy, 0.026f, 0.026f}, {cy + 0.020f, 0.028f, 0.028f},
        {cy + h * 0.52f, 0.019f, 0.019f}, {cy + h * 0.74f, 0.025f, 0.025f}, {cy + h * 0.78f, 0.020f, 0.020f},
        {cy + h * 0.96f, 0.024f, 0.024f}, {cy + h, 0.016f, 0.016f}, {cy + h, 0.0f, 0.0f}}, 18, kTurnedOakWood, u_wood, 238u);
    mb.add_vertical_frustum(mx, mz, cy + h, cy + h + 0.011f, 0.007f, 0.006f, 10, kBrushedChromeBrass, 0.24f, 244u);
  };
  add_mill(9.68f, 1.54f, 0.175f, 0.22f);
  add_mill(9.70f, 1.43f, 0.155f, 0.76f);

  // 4. Angled oiled-oak kitchen knife block with 4 riveted chef knives (`9.62, 0.29`)
  const F3 kb_o{9.62f, cy, 0.29f};
  const float ka = 0.34f;
  const F3 kr{std::cos(ka), 0.0f, -std::sin(ka)}, ku{0.26f * std::sin(ka), 0.965f, 0.26f * std::cos(ka)};
  const F3 kf = norm3(cross3(kr, ku)), ku_n = norm3(cross3(kf, kr));
  mb.add_oriented_box(kb_o, kr, ku_n, kf, -0.052f, 0.0f, -0.068f, 0.052f, 0.205f, 0.068f, kTurnedOakWood, 0.24f, 234u);
  for (int k = 0; k < 4; ++k) {
    const float lx = -0.032f + static_cast<float>(k) * 0.021f, hlen = 0.088f + 0.012f * static_cast<float>(k % 2);
    mb.add_oriented_box(kb_o, kr, ku_n, kf, lx - 0.005f, 0.202f, -0.012f, lx + 0.005f, 0.214f, 0.014f, kBrushedChromeBrass, 0.72f, 244u);
    mb.add_oriented_box(kb_o, kr, ku_n, kf, lx - 0.006f, 0.214f, -0.011f, lx + 0.006f, 0.214f + hlen, 0.013f, kDarkAnodizedMetal, 0.26f, 230u);
  }

  // 5. Lush fresh culinary herbs in ribbed terracotta pot with saucer beside cooktop (`9.56, 2.46`)
  botanical::append_lush_kitchen_herb_pot(mb, 9.56f, cy, 2.46f, 0.96f, kTerracottaPot, true);
}

// Framed architectural elevation print (deep oak frame, beveled museum mat, facade linework & brass datum)
inline void append_arch_elevation_print_z(ApartmentMeshBuilder& mb, float x0, float x1, float y0, float y1,
                                          float z_wall, bool faces_pos_z, int variant) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f, fw = 0.026f;
  const float z_lo = std::min(z_wall, z_wall + dir * 0.036f), z_hi = std::max(z_wall, z_wall + dir * 0.036f);
  mb.add_box(x0, y0, z_lo, x1, y0 + fw, z_hi, kTurnedOakWood, 0.54f, 232u);
  mb.add_box(x0, y1 - fw, z_lo, x1, y1, z_hi, kTurnedOakWood, 0.54f, 232u);
  mb.add_box(x0, y0 + fw, z_lo, x0 + fw, y1 - fw, z_hi, kTurnedOakWood, 0.54f, 232u);
  mb.add_box(x1 - fw, y0 + fw, z_lo, x1, y1 - fw, z_hi, kTurnedOakWood, 0.54f, 232u);
  const float zc0 = faces_pos_z ? (z_wall + 0.004f) : (z_wall - 0.012f);
  const float zc1 = faces_pos_z ? (z_wall + 0.012f) : (z_wall - 0.004f);
  const float zf = faces_pos_z ? zc1 : zc0;
  mb.add_box(x0 + fw, y0 + fw, zc0, x1 - fw, y1 - fw, zc1, kWallPlasterFine, 0.92f, 238u);
  const float zr0 = std::min(zf, zf + dir * 0.014f), zr1 = std::max(zf, zf + dir * 0.014f);
  mb.add_box(x0 + fw, y0 + fw, zr0, x1 - fw, y0 + fw + 0.005f, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(x0 + fw, y1 - fw - 0.005f, zr0, x1 - fw, y1 - fw, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(x0 + fw, y0 + fw + 0.005f, zr0, x0 + fw + 0.005f, y1 - fw - 0.005f, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  mb.add_box(x1 - fw - 0.005f, y0 + fw + 0.005f, zr0, x1 - fw, y1 - fw - 0.005f, zr1, kDarkAnodizedMetal, 0.26f, 212u);
  const float ix0 = x0 + fw + 0.005f, ix1 = x1 - fw - 0.005f;
  const float iy0 = y0 + fw + 0.005f, iy1 = y1 - fw - 0.005f;
  const float iw = ix1 - ix0, ih = iy1 - iy0;
  const float bx = 0.095f * iw, by = 0.115f * ih, bev = 0.0085f;
  microprops::append_beveled_mat_aperture_z(mb, ix0, ix1, iy0, iy1, zf, zf + dir * bev, dir,
                                            bx, by, bev, kWallPlasterFine, 0.95f, 242u);
  const float px0 = ix0 + bx + bev, px1 = ix1 - bx - bev;
  const float py0 = iy0 + by + bev, py1 = iy1 - by - bev;
  const float pw = px1 - px0, ph = py1 - py0;
  const float za0 = std::min(zf, zf + dir * 0.0038f), za1 = std::max(zf, zf + dir * 0.0038f);
  const float zb0 = std::min(zf, zf + dir * 0.0072f), zb1 = std::max(zf, zf + dir * 0.0072f);
  mb.add_box(px0, py0, za0, px1, py1, za1, kLinenFabric, 0.86f, 242u);
  // Subtle blueprint-slate sky / wash band + terracotta architectural roof & facade blocks
  mb.add_box(px0 + 0.06f * pw, py0 + 0.52f * ph, zb0, px1 - 0.06f * pw, py1 - 0.08f * ph, zb1,
             kPebbledGymVinyl, (variant % 2 == 0) ? 0.18f : 0.34f, 234u);
  mb.add_box(px0 + 0.14f * pw, py0 + 0.18f * ph, zb0, px0 + 0.58f * pw, py0 + 0.62f * ph, zb1,
             kLinenFabric, 0.44f, 238u);
  mb.add_box(px0 + 0.54f * pw, py0 + 0.18f * ph, zb0, px1 - 0.12f * pw, py0 + 0.48f * ph, zb1,
             kTerracottaPot, 0.48f, 236u);
  // Crisp structural drafting datum & vertical grid mullions
  const float zl0 = std::min(zf + dir * 0.0068f, zf + dir * 0.0102f);
  const float zl1 = std::max(zf + dir * 0.0068f, zf + dir * 0.0102f);
  mb.add_box(px0 + 0.05f * pw, py0 + 0.17f * ph, zl0, px1 - 0.05f * pw, py0 + 0.19f * ph, zl1,
             kBrushedChromeBrass, 0.24f, 244u);
  for (int m = 0; m < 3; ++m) {
    const float mx = px0 + (0.24f + 0.14f * static_cast<float>(m)) * pw;
    mb.add_box(mx - 0.006f, py0 + 0.24f * ph, zl0, mx + 0.006f, py0 + 0.56f * ph, zl1, kDarkAnodizedMetal, 0.26f, 230u);
  }
  mb.add_box(px0 + 0.12f * pw, py0 + 0.61f * ph, zl0, px0 + 0.60f * pw, py0 + 0.635f * ph, zl1, kDarkAnodizedMetal, 0.26f, 230u);
}

// ============================================================================
// 7. Structural Wanddurchbruch Archway & Twin Apartment Wing Shell (Group 0)
// ============================================================================

inline void add_twin_window_z(ApartmentMeshBuilder& mb, float x0, float x1, float y0, float y1,
                              float z_out, float z_in, int mullions, bool sill_pos_z) {
  using namespace apartment_mat;
  const float fw = 0.042f, zm = sill_pos_z ? (z_out + 0.048f) : (z_in - 0.048f);
  const float fz0 = sill_pos_z ? z_out : (z_out + 0.018f), fz1 = sill_pos_z ? (z_in - 0.018f) : z_in;
  mb.add_box(x0, y0, fz0, x1, y0 + fw, fz1, kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(x0, y1 - fw, fz0, x1, y1, fz1, kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(x0, y0 + fw, fz0, x0 + fw, y1 - fw, fz1, kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(x1 - fw, y0 + fw, fz0, x1, y1 - fw, fz1, kDarkAnodizedMetal, 0.28f, 226u);
  const float sz0 = sill_pos_z ? (z_in - 0.055f) : (z_out - 0.040f), sz1 = sill_pos_z ? (z_in + 0.040f) : (z_out + 0.055f);
  mb.add_rounded_box(x0 - 0.025f, y0 - 0.024f, sz0, x1 + 0.025f, y0 + 0.010f, sz1, 0.008f, 0.004f, 2, kTurnedOakWood, 0.64f, 238u);
  const float m_half = 0.013f;
  const int panes = mullions + 1;
  for (int p = 0; p < panes; ++p) {
    const float px0 = (p == 0) ? (x0 + fw) : (x0 + (x1 - x0) * static_cast<float>(p) / static_cast<float>(panes) + m_half);
    const float px1 = (p + 1 == panes) ? (x1 - fw) : (x0 + (x1 - x0) * static_cast<float>(p + 1) / static_cast<float>(panes) - m_half);
    if (px1 > px0 + 0.01f) mb.add_box(px0, y0 + fw, zm - 0.004f, px1, y1 - fw, zm + 0.004f, kClearArchGlass, 0.50f, 250u);
  }
  for (int m = 1; m <= mullions; ++m) {
    const float mx = x0 + (x1 - x0) * static_cast<float>(m) / static_cast<float>(panes);
    mb.add_box(mx - m_half, y0 + fw, fz0 + 0.012f, mx + m_half, y1 - fw, fz1 - 0.012f, kDarkAnodizedMetal, 0.28f, 224u);
  }
}

inline void add_twin_window_x(ApartmentMeshBuilder& mb, float z0, float z1, float y0, float y1,
                              float x_out, float x_in, int mullions, bool sill_pos_x) {
  using namespace apartment_mat;
  const float fw = 0.042f, xm = sill_pos_x ? (x_out + 0.048f) : (x_in - 0.048f);
  const float fx0 = sill_pos_x ? x_out : (x_out + 0.018f), fx1 = sill_pos_x ? (x_in - 0.018f) : x_in;
  mb.add_box(fx0, y0, z0, fx1, y0 + fw, z1, kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(fx0, y1 - fw, z0, fx1, y1, z1, kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(fx0, y0 + fw, z0, fx1, y1 - fw, z0 + fw, kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(fx0, y0 + fw, z1 - fw, fx1, y1 - fw, z1, kDarkAnodizedMetal, 0.28f, 226u);
  const float sx0 = sill_pos_x ? (x_in - 0.055f) : (x_out - 0.040f), sx1 = sill_pos_x ? (x_in + 0.040f) : (x_out + 0.055f);
  mb.add_rounded_box(sx0, y0 - 0.024f, z0 - 0.025f, sx1, y0 + 0.010f, z1 + 0.025f, 0.008f, 0.004f, 2, kTurnedOakWood, 0.64f, 238u);
  const float m_half = 0.013f;
  const int panes = mullions + 1;
  for (int p = 0; p < panes; ++p) {
    const float pz0 = (p == 0) ? (z0 + fw) : (z0 + (z1 - z0) * static_cast<float>(p) / static_cast<float>(panes) + m_half);
    const float pz1 = (p + 1 == panes) ? (z1 - fw) : (z0 + (z1 - z0) * static_cast<float>(p + 1) / static_cast<float>(panes) - m_half);
    if (pz1 > pz0 + 0.01f) mb.add_box(xm - 0.004f, y0 + fw, pz0, xm + 0.004f, y1 - fw, pz1, kClearArchGlass, 0.50f, 250u);
  }
  for (int m = 1; m <= mullions; ++m) {
    const float mz = z0 + (z1 - z0) * static_cast<float>(m) / static_cast<float>(panes);
    mb.add_box(fx0 + 0.012f, y0 + fw, mz - m_half, fx1 - 0.012f, y1 - fw, mz + m_half, kDarkAnodizedMetal, 0.28f, 224u);
  }
}

inline void add_baseboard_z_tw(ApartmentMeshBuilder& mb, float x0, float x1, float fy, float z_wall, bool faces_pos_z) {
  if (x1 <= x0 + 0.01f) return;
  mb.add_box(x0, fy, faces_pos_z ? z_wall : (z_wall - 0.018f), x1, fy + 0.074f, faces_pos_z ? (z_wall + 0.018f) : z_wall, apartment_mat::kWallPlasterFine, 0.94f, 228u);
  mb.add_box(x0, fy + 0.074f, faces_pos_z ? z_wall : (z_wall - 0.011f), x1, fy + 0.090f, faces_pos_z ? (z_wall + 0.011f) : z_wall, apartment_mat::kWallPlasterFine, 0.96f, 234u);
}

inline void add_baseboard_x_tw(ApartmentMeshBuilder& mb, float z0, float z1, float fy, float x_wall, bool faces_pos_x) {
  if (z1 <= z0 + 0.01f) return;
  mb.add_box(faces_pos_x ? x_wall : (x_wall - 0.018f), fy, z0, faces_pos_x ? (x_wall + 0.018f) : x_wall, fy + 0.074f, z1, apartment_mat::kWallPlasterFine, 0.94f, 228u);
  mb.add_box(faces_pos_x ? x_wall : (x_wall - 0.011f), fy + 0.074f, z0, faces_pos_x ? (x_wall + 0.011f) : x_wall, fy + 0.090f, z1, apartment_mat::kWallPlasterFine, 0.96f, 234u);
}

inline void add_downlight_tw(ApartmentMeshBuilder& mb, float cx, float cz, float cy) {
  mb.add_oval_ring_oriented({cx, cy - 0.014f, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                            0.0f, 0.0f, 0.014f, 0.068f, 0.068f, 0.048f, 0.048f, 18, apartment_mat::kDarkAnodizedMetal, 0.28f);
  mb.add_vertical_frustum(cx, cz, cy - 0.012f, cy, 0.047f, 0.047f, 16, apartment_mat::kWarmPracticalLamp, 0.88f, 255u);
}

inline void append_wanddurchbruch_and_twin_shell(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float fy = kApartmentFloorSurfaceY, cy = kApartmentInteriorCeilingY, wt = kApartmentExteriorWallThick;
  const float dh = fy + kApartmentDoorHeightM, z0 = kWanddurchbruchZMin, z1 = kWanddurchbruchZMax, yh = kWanddurchbruchHeightY;
  const float x_w0 = kPartyWallMinX, x_w1 = kPartyWallMaxX, x_max = kTwinApartmentMaxX, x_lh = kTwinLichthofMaxX;

  // 1. Structural 28 cm Party-Wall Wanddurchbruch Breakthrough (`x = 9.86..10.14, z = 2.80..4.40, y = 0..2.20`)
  //    Exposed dark HEB steel lintel flanges + heavy oiled-oak beam casing + bolted bearing plates +
  //    deep 32 cm structural jamb reveals + stone-and-brass twin-apartment floor threshold strip.
  mb.add_rounded_box(x_w0 - 0.042f, yh - 0.028f, z0 - 0.095f, x_w1 + 0.042f, yh + 0.145f, z1 + 0.095f,
                     0.012f, 0.006f, 2, kTurnedOakWood, 0.22f, 232u);
  // Crisp exposed structural steel I-beam bottom & top flange strips flanking the overhead lintel.
  mb.add_box(x_w0 - 0.048f, yh - 0.036f, z0 - 0.105f, x_w1 + 0.048f, yh - 0.014f, z1 + 0.105f,
             kDarkAnodizedMetal, 0.28f, 224u);
  mb.add_box(x_w0 - 0.046f, yh + 0.135f, z0 - 0.102f, x_w1 + 0.046f, yh + 0.156f, z1 + 0.102f,
             kDarkAnodizedMetal, 0.28f, 226u);
  for (float bz : {z0 - 0.052f, z1 + 0.052f}) {
    for (float sx : {x_w0 - 0.044f, x_w1 + 0.044f}) {
      const float px0 = (sx < 10.0f) ? (sx - 0.008f) : sx, px1 = (sx < 10.0f) ? sx : (sx + 0.008f);
      mb.add_box(px0, yh - 0.010f, bz - 0.038f, px1, yh + 0.132f, bz + 0.038f, kDarkAnodizedMetal, 0.28f, 226u);
      for (float dy_b : {0.018f, 0.062f, 0.106f}) {
        mb.add_box(px0 - 0.004f, yh + dy_b - 0.007f, bz - 0.007f, px1 + 0.004f, yh + dy_b + 0.007f, bz + 0.007f,
                   kBrushedChromeBrass, 0.24f, 246u);
      }
    }
  }
  // Full 32 cm deep thickened structural jamb linings & projecting stepped casings on both apartment faces.
  mb.add_rounded_box(x_w0 - 0.020f, fy + 0.006f, z0, x_w1 + 0.020f, yh - 0.036f, z0 + 0.045f,
                     0.007f, 0.003f, 2, kTurnedOakWood, 0.24f, 234u);
  mb.add_rounded_box(x_w0 - 0.020f, fy + 0.006f, z1 - 0.045f, x_w1 + 0.020f, yh - 0.036f, z1,
                     0.007f, 0.003f, 2, kTurnedOakWood, 0.24f, 234u);
  for (float cz : {z0 - 0.056f, z1}) {
    mb.add_box(x_w0 - 0.032f, fy, cz, x_w0, yh - 0.036f, cz + 0.056f, kTurnedOakWood, 0.26f, 236u);
    mb.add_box(x_w1, fy, cz, x_w1 + 0.032f, yh - 0.036f, cz + 0.056f, kTurnedOakWood, 0.26f, 236u);
  }
  // Full 28 cm wide honed-stone & twin brushed-brass expansion threshold strip marking the apartment seam.
  mb.add_box(x_w0 + 0.028f, fy, z0 + 0.045f, x_w1 - 0.028f, fy + 0.0065f, z1 - 0.045f,
             kLimestoneTile, 0.50f, 238u);
  mb.add_box(x_w0, fy, z0 + 0.045f, x_w0 + 0.028f, fy + 0.0075f, z1 - 0.045f, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_box(x_w1 - 0.028f, fy, z0 + 0.045f, x_w1, fy + 0.0075f, z1 - 0.045f, kBrushedChromeBrass, 0.24f, 246u);

  // 2. Twin Wing Floors & Ceilings (Open-Sky European Lichthof at `10.0..12.6, z > 4.58`)
  mb.add_box(kTwinApartmentMinX, 0.0f, 0.0f, x_max, fy, 4.50f, kOakParquetFloor, 0.58f, 242u);
  mb.add_box(x_lh, 0.0f, 4.50f, x_max, fy, 7.50f, kOakParquetFloor, 0.58f, 242u);
  mb.add_box(kTwinApartmentMinX, cy, 0.0f, x_max, kApartmentCeilingY, 4.50f, kWallPlasterFine, 0.94f, 244u);
  mb.add_box(x_lh, cy, 4.50f, x_max, kApartmentCeilingY, 7.50f, kWallPlasterFine, 0.94f, 244u);
  for (const auto& dl : std::array<F2, 6>{{{11.60f, 1.85f}, {14.20f, 1.85f}, {15.65f, 3.35f},
                                           {11.55f, 3.55f}, {14.15f, 5.95f}, {15.85f, 5.95f}}}) {
    add_downlight_tw(mb, dl[0], dl[1], cy);
  }

  // 3. Twin North Exterior Wall (`x = 10.14..17.2, z = 0..0.14`) with Independent East Apartment Entry Door
  //    (Whg. 3B: `x = 10.28..11.14`) + 3-Pane Window (`11.40..15.80`) & Linen Curtains
  mb.add_box(x_w1, fy, 0.0f, kEastEntryDoorMinX, cy, wt, kWallPlasterFine, 0.88f, 234u);
  mb.add_box(kEastEntryDoorMinX, dh, 0.0f, kEastEntryDoorMaxX, cy, wt, kWallPlasterFine, 0.88f, 232u);
  mb.add_box(kEastEntryDoorMaxX, fy, 0.0f, 11.40f, cy, wt, kWallPlasterFine, 0.88f, 234u);
  guest_wardrobe::append_security_entry_door_z(mb, kEastEntryDoorMinX, kEastEntryDoorMaxX, false);
  mb.add_box(11.40f, fy, 0.0f, 15.80f, 0.80f, wt, kWallPlasterFine, 0.88f, 232u);
  mb.add_box(11.40f, 2.46f, 0.0f, 15.80f, cy, wt, kWallPlasterFine, 0.88f, 232u);
  add_twin_window_z(mb, 11.40f, 15.80f, 0.80f, 2.46f, 0.0f, wt, 2, true);
  mb.add_box(15.80f, fy, 0.0f, x_max, cy, wt, kWallPlasterFine, 0.88f, 234u);
  mb.add_tube_path({{11.30f, 2.62f, 0.205f}, {16.08f, 2.62f, 0.205f}}, 0.010f, 10, kDarkAnodizedMetal, 0.26f, 230u);
  mb.add_ellipsoid({11.286f, 2.62f, 0.205f}, 0.018f, 0.018f, 0.018f, 6, 10, kBrushedChromeBrass, 0.24f, 238u);
  mb.add_ellipsoid({16.094f, 2.62f, 0.205f}, 0.018f, 0.018f, 0.018f, 6, 10, kBrushedChromeBrass, 0.24f, 238u);
  for (float bx : {11.36f, 13.60f, 15.96f}) mb.add_tube_path({{bx, 2.62f, wt}, {bx, 2.62f, 0.205f}}, 0.007f, 8, kBrushedChromeBrass, 0.24f, 234u);
  mb.add_pleated_curtain(11.32f, 0.205f, 11.68f, 0.205f, fy + 0.012f, 2.60f, 3, 0.024f, 0.011f, kLinenFabric, 0.84f, 238u);
  mb.add_pleated_curtain(15.58f, 0.205f, 16.06f, 0.205f, fy + 0.012f, 2.60f, 4, 0.026f, 0.011f, kLinenFabric, 0.84f, 238u);

  // 4. Twin East Exterior Wall (`x = 17.06..17.20`) + Lichthof Courtyard & Partition Walls
  mb.add_box(x_max - wt, fy, wt, x_max, cy, 5.10f, kWallPlasterFine, 0.88f, 234u);
  mb.add_box(x_max - wt, fy, 5.10f, x_max, 0.84f, 6.70f, kWallPlasterFine, 0.88f, 232u);
  mb.add_box(x_max - wt, 2.44f, 5.10f, x_max, cy, 6.70f, kWallPlasterFine, 0.88f, 232u);
  add_twin_window_x(mb, 5.10f, 6.70f, 0.84f, 2.44f, x_max - wt, x_max, 1, false);
  mb.add_box(x_max - wt, fy, 6.70f, x_max, cy, 7.50f, kWallPlasterFine, 0.88f, 234u);

  mb.add_box(x_w1, fy, 4.44f, 10.55f, cy, 4.58f, kWallPlasterFine, 0.88f, 234u);
  mb.add_box(10.55f, fy, 4.44f, 12.05f, 0.84f, 4.58f, kWallPlasterFine, 0.88f, 232u);
  mb.add_box(10.55f, 2.42f, 4.44f, 12.05f, cy, 4.58f, kWallPlasterFine, 0.88f, 232u);
  add_twin_window_z(mb, 10.55f, 12.05f, 0.84f, 2.42f, 4.44f, 4.58f, 1, false);
  mb.add_box(12.05f, fy, 4.44f, x_lh, cy, 4.58f, kWallPlasterFine, 0.88f, 234u);

  mb.add_box(x_lh, fy, 4.58f, x_lh + wt, cy, 5.35f, kWallPlasterFine, 0.88f, 234u);
  mb.add_box(x_lh, fy, 5.35f, x_lh + wt, 0.84f, 6.75f, kWallPlasterFine, 0.88f, 232u);
  mb.add_box(x_lh, 2.44f, 5.35f, x_lh + wt, cy, 6.75f, kWallPlasterFine, 0.88f, 232u);
  add_twin_window_x(mb, 5.35f, 6.75f, 0.84f, 2.44f, x_lh, x_lh + wt, 1, true);
  mb.add_box(x_lh, fy, 6.75f, x_lh + wt, cy, 7.50f, kWallPlasterFine, 0.88f, 234u);

  mb.add_box(x_lh, fy, 4.44f, kTwinSouthDoorMinX, cy, 4.56f, kWallPlasterFine, 0.90f, 234u);
  mb.add_box(kTwinSouthDoorMinX, dh, 4.44f, kTwinSouthDoorMaxX, cy, 4.56f, kWallPlasterFine, 0.90f, 232u);
  mb.add_box(kTwinSouthDoorMaxX, fy, 4.44f, x_max - wt, cy, 4.56f, kWallPlasterFine, 0.90f, 234u);
  mb.add_box(kTwinSouthDoorMinX - 0.036f, fy, 4.426f, kTwinSouthDoorMinX, dh + 0.036f, 4.574f, kWallPlasterFine, 0.96f, 236u);
  mb.add_box(kTwinSouthDoorMaxX, fy, 4.426f, kTwinSouthDoorMaxX + 0.036f, dh + 0.036f, 4.574f, kWallPlasterFine, 0.96f, 236u);
  mb.add_box(kTwinSouthDoorMinX - 0.036f, dh, 4.426f, kTwinSouthDoorMaxX + 0.036f, dh + 0.040f, 4.574f, kWallPlasterFine, 0.96f, 236u);
  mb.add_box(kTwinSouthDoorMinX, fy, 4.48f, kTwinSouthDoorMaxX, fy + 0.004f, 4.52f, kBrushedChromeBrass, 0.24f, 242u);

  // 5. Twin South Suite Exterior Wall (`z = 7.36..7.50`) with Sunlit South Window & Curtains
  mb.add_box(x_lh + wt, fy, 7.50f - wt, 13.60f, cy, 7.50f, kWallPlasterFine, 0.88f, 234u);
  mb.add_box(13.60f, fy, 7.50f - wt, 16.00f, 0.84f, 7.50f, kWallPlasterFine, 0.88f, 232u);
  mb.add_box(13.60f, 2.44f, 7.50f - wt, 16.00f, cy, 7.50f, kWallPlasterFine, 0.88f, 232u);
  add_twin_window_z(mb, 13.60f, 16.00f, 0.84f, 2.44f, 7.50f - wt, 7.50f, 1, false);
  mb.add_box(16.00f, fy, 7.50f - wt, x_max - wt, cy, 7.50f, kWallPlasterFine, 0.88f, 234u);
  mb.add_tube_path({{13.32f, 2.62f, 7.295f}, {16.28f, 2.62f, 7.295f}}, 0.010f, 10, kDarkAnodizedMetal, 0.26f, 230u);
  mb.add_ellipsoid({13.306f, 2.62f, 7.295f}, 0.018f, 0.018f, 0.018f, 6, 10, kBrushedChromeBrass, 0.24f, 238u);
  mb.add_ellipsoid({16.294f, 2.62f, 7.295f}, 0.018f, 0.018f, 0.018f, 6, 10, kBrushedChromeBrass, 0.24f, 238u);
  for (float bx : {13.44f, 14.80f, 16.16f}) mb.add_tube_path({{bx, 2.62f, 7.50f - wt}, {bx, 2.62f, 7.295f}}, 0.007f, 8, kBrushedChromeBrass, 0.24f, 234u);
  mb.add_pleated_curtain(13.34f, 7.295f, 13.76f, 7.295f, fy + 0.012f, 2.60f, 3, 0.024f, 0.010f, kLinenFabric, 0.84f, 238u);
  mb.add_pleated_curtain(15.84f, 7.295f, 16.26f, 7.295f, fy + 0.012f, 2.60f, 3, 0.024f, 0.010f, kLinenFabric, 0.84f, 238u);

  // 6. Baseboards, European Panel Radiators & Architectural Light-Switch Plates
  add_baseboard_z_tw(mb, kEastEntryDoorMaxX + 0.044f, x_max - wt, fy, wt, true);
  add_baseboard_x_tw(mb, wt, z0 - 0.056f, fy, x_w1, true);
  add_baseboard_x_tw(mb, wt, 4.44f, fy, x_max - wt, false);
  add_baseboard_z_tw(mb, x_w1, kTwinSouthDoorMinX - 0.036f, fy, 4.44f, false);
  add_baseboard_z_tw(mb, kTwinSouthDoorMaxX + 0.036f, x_max - wt, fy, 4.44f, false);
  add_baseboard_z_tw(mb, x_lh + wt, kTwinSouthDoorMinX - 0.036f, fy, 4.56f, true);
  add_baseboard_z_tw(mb, kTwinSouthDoorMaxX + 0.036f, x_max - wt, fy, 4.56f, true);
  add_baseboard_x_tw(mb, 4.56f, 7.50f - wt, fy, x_lh + wt, true);
  add_baseboard_x_tw(mb, 4.56f, 7.50f - wt, fy, x_max - wt, false);
  add_baseboard_z_tw(mb, x_lh + wt, x_max - wt, fy, 7.50f - wt, false);

  append_panel_radiator_z(mb, 2.65f, 4.25f, 0.16f, 0.68f, wt, true);
  append_panel_radiator_z(mb, 1.55f, 2.55f, 0.16f, 0.68f, 7.50f - wt, false);
  append_panel_radiator_z(mb, 12.60f, 14.50f, 0.16f, 0.68f, wt, true);
  append_panel_radiator_z(mb, 14.15f, 15.45f, 0.16f, 0.68f, 7.50f - wt, false);

  append_switch_plate_z(mb, 3.92f, 1.09f, 4.44f, false);
  append_switch_plate_z(mb, 5.48f, 1.09f, 4.44f, false);
  append_switch_plate_z(mb, 3.92f, 1.09f, 4.56f, true);
  append_switch_plate_z(mb, 6.72f, 1.09f, 4.56f, true);
  append_switch_plate_x(mb, 2.66f, 1.09f, x_w0, false);
  append_switch_plate_x(mb, 2.66f, 1.09f, x_w1, true);
  append_switch_plate_z(mb, 12.74f, 1.09f, 4.44f, false);
}

// ============================================================================
// 8. Adjoining Twin Wing Furniture, Medical Archive, BaunaMesh & Reading Corner
// ============================================================================

inline void append_twin_study_chair(ApartmentMeshBuilder& mb, float cx, float cz, float yaw_rad,
                                    float base_y = kApartmentFloorSurfaceY) {
  using namespace apartment_mat;
  const float fy = base_y, cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  const F3 rx{cy, 0.0f, -sy}, uy{0.0f, 1.0f, 0.0f}, fz{sy, 0.0f, cy};
  auto pt = [&](float lx, float ly, float lz) -> F3 {
    return add3({cx, fy, cz}, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };
  const std::array<F2, 4> lt{{{-0.18f, -0.18f}, {0.18f, -0.18f}, {-0.18f, 0.17f}, {0.18f, 0.17f}}};
  const std::array<F2, 4> lb{{{-0.22f, -0.22f}, {0.22f, -0.22f}, {-0.21f, 0.21f}, {0.21f, 0.21f}}};
  for (size_t i = 0u; i < 4u; ++i) {
    mb.add_tapered_tube_path({pt(lb[i][0], 0.0f, lb[i][1]), pt(lt[i][0], 0.44f, lt[i][1])}, {0.018f, 0.025f}, 12, kTurnedOakWood, 0.54f, 226u);
  }
  mb.add_tube_path({pt(-0.20f, 0.19f, -0.20f), pt(-0.19f, 0.19f, 0.19f)}, 0.012f, 8, kTurnedOakWood, 0.52f, 222u);
  mb.add_tube_path({pt(0.20f, 0.19f, -0.20f), pt(0.19f, 0.19f, 0.19f)}, 0.012f, 8, kTurnedOakWood, 0.52f, 222u);
  mb.add_tube_path({pt(-0.19f, 0.19f, 0.0f), pt(0.19f, 0.19f, 0.0f)}, 0.012f, 8, kTurnedOakWood, 0.52f, 222u);
  mb.add_oriented_box({cx, fy, cz}, rx, uy, fz, -0.22f, 0.42f, -0.21f, 0.22f, 0.455f, 0.20f, kTurnedOakWood, 0.56f, 234u);
  mb.add_plump_cushion(pt(0.0f, 0.468f, -0.005f), 0.205f, 0.024f, 0.195f, yaw_rad, 0.0f, 3.2f, 2.4f, 0.04f, 6, 16, kLinenFabric, 0.44f, 238u);
  for (float sx : {-0.18f, 0.18f}) {
    mb.add_tapered_tube_path({pt(sx, 0.44f, -0.18f), pt(sx * 1.04f, 0.65f, -0.21f), pt(sx * 1.06f, 0.80f, -0.22f)},
                             {0.019f, 0.017f, 0.015f}, 10, kTurnedOakWood, 0.58f, 234u);
  }
  mb.add_oriented_box({cx, fy, cz}, rx, uy, fz, -0.21f, 0.63f, -0.232f, 0.21f, 0.79f, -0.196f, kTurnedOakWood, 0.60f, 236u);
}

inline void append_twin_wing_furniture(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  const float fy = kApartmentFloorSurfaceY, dy = 0.76f;

  // --- NORTH ROOM: Shared Medical Archive & Engineering Study/Workshop ---
  mb.add_rounded_box(10.30f, fy, 3.00f, 12.20f, fy + 0.009f, 4.15f, 0.045f, 0.003f, 3, kWovenRugTowel, 0.48f, 238u);
  // Wide braided Scandinavian wool/jute study rug anchoring drafting desk, chair & archive gallery (flat 10 mm, walkable)
  mb.add_rounded_box(12.60f, fy, 1.35f, 16.20f, fy + 0.010f, 3.75f, 0.055f, 0.003f, 3, kWovenRugTowel, 0.50f, 236u);

  // Oiled-oak workbench/study desk (`12.20..15.20, 0.45..1.20`) + trestle legs + drawer pedestal
  mb.add_rounded_box(12.20f, dy - 0.045f, 0.45f, 15.20f, dy, 1.20f, 0.020f, 0.008f, 3, kTurnedOakWood, 0.24f, 238u);
  for (float lx : {12.34f, 14.42f}) {
    mb.add_tapered_tube_path({{lx, fy, 0.50f}, {lx, dy - 0.04f, 0.58f}}, {0.018f, 0.020f}, 10, kDarkAnodizedMetal, 0.28f, 224u);
    mb.add_tapered_tube_path({{lx, fy, 1.15f}, {lx, dy - 0.04f, 1.07f}}, {0.018f, 0.020f}, 10, kDarkAnodizedMetal, 0.28f, 224u);
    mb.add_tube_path({{lx, 0.24f, 0.52f}, {lx, 0.24f, 1.13f}}, 0.013f, 8, kDarkAnodizedMetal, 0.28f, 222u);
  }
  mb.add_box(12.34f, 0.22f, 0.80f, 14.42f, 0.26f, 0.84f, kTurnedOakWood, 0.24f, 226u);
  mb.add_rounded_box(14.54f, fy + 0.08f, 0.50f, 15.16f, dy - 0.045f, 1.16f, 0.012f, 0.005f, 2, kTurnedOakWood, 0.28f, 232u);
  for (float dpy : {0.22f, 0.40f, 0.58f}) mb.add_box(14.76f, dpy, 1.156f, 14.94f, dpy + 0.014f, 1.176f, kBrushedChromeBrass, 0.24f, 244u);
  for (float lx : {14.60f, 15.10f}) for (float lz : {0.56f, 1.10f}) mb.add_vertical_frustum(lx, lz, fy, fy + 0.085f, 0.015f, 0.018f, 8, kDarkAnodizedMetal, 0.28f, 220u);

  // Articulated brass task lamp (warm glowing diffuser + brass finial cap), blueprints, sketchbook, mug & desk plant
  mb.add_vertical_frustum(12.50f, 0.62f, dy, dy + 0.028f, 0.082f, 0.074f, 18, kBrushedChromeBrass, 0.24f, 242u);
  mb.add_tube_path({{12.50f, dy + 0.026f, 0.62f}, {12.42f, dy + 0.27f, 0.56f}, {12.64f, dy + 0.44f, 0.72f}}, 0.0085f, 8, kBrushedChromeBrass, 0.24f, 244u);
  mb.add_elliptical_lathe_closed(12.66f, 0.74f, {{dy + 0.34f, 0.0f, 0.0f}, {dy + 0.34f, 0.086f, 0.086f},
      {dy + 0.42f, 0.058f, 0.058f}, {dy + 0.45f, 0.024f, 0.024f}, {dy + 0.45f, 0.0f, 0.0f}}, 18, kWarmPracticalLamp, 0.54f, 255u);
  mb.add_vertical_frustum(12.66f, 0.74f, dy + 0.445f, dy + 0.468f, 0.024f, 0.015f, 12, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_ellipsoid({12.66f, dy + 0.365f, 0.74f}, 0.026f, 0.022f, 0.026f, 6, 12, kWarmPracticalLamp, 0.86f, 255u);
  // Unrolled architectural blueprint & drafting plan sheet (`12.34..13.14, z = 0.91..1.16`) + rolled tube + brass scale
  mb.add_box(12.36f, dy, 0.91f, 13.14f, dy + 0.0035f, 1.16f, kWallPlasterFine, 0.94f, 244u);
  mb.add_box(12.42f, dy + 0.0035f, 0.935f, 13.09f, dy + 0.0055f, 1.135f, kPebbledGymVinyl, 0.16f, 238u);
  mb.add_box(12.46f, dy + 0.0055f, 0.960f, 12.78f, dy + 0.0072f, 1.105f, kWallPlasterFine, 0.94f, 244u);
  mb.add_box(12.82f, dy + 0.0055f, 0.965f, 13.04f, dy + 0.0072f, 1.075f, kWallPlasterFine, 0.94f, 244u);
  mb.add_tube_path({{12.36f, dy + 0.018f, 0.90f}, {12.36f, dy + 0.018f, 1.165f}}, 0.017f, 12, kWallPlasterFine, 0.95f, 242u);
  mb.add_oriented_box({12.84f, dy + 0.007f, 1.11f}, {0.96f, 0.0f, -0.28f}, {0.0f, 1.0f, 0.0f}, {0.28f, 0.0f, 0.96f},
                      -0.16f, 0.0f, -0.014f, 0.16f, 0.005f, 0.014f, kBrushedChromeBrass, 0.24f, 244u);
  mb.add_tapered_tube_path({{12.92f, dy + 0.009f, 1.04f}, {13.10f, dy + 0.009f, 0.98f}}, {0.0042f, 0.0022f}, 6, kTurnedOakWood, 0.26f, 238u);
  // Stacked linen-bound reference volumes + open architectural sketchbook with elevation ink markings
  mb.add_rounded_box(12.88f, dy, 0.64f, 13.16f, dy + 0.042f, 0.86f, 0.006f, 0.002f, 2, kPebbledGymVinyl, 0.18f, 236u);
  mb.add_rounded_box(12.90f, dy + 0.042f, 0.66f, 13.14f, dy + 0.076f, 0.84f, 0.005f, 0.002f, 2, kTerracottaPot, 0.50f, 238u);
  mb.add_rounded_box(12.92f, dy + 0.076f, 0.68f, 13.12f, dy + 0.102f, 0.82f, 0.005f, 0.002f, 2, kLinenFabric, 0.42f, 240u);
  // Sculpted open hardcover architectural sketchbook with curved gull-wing pages & brass fountain pen
  microprops::append_open_hardcover_book_with_pen(
      mb, 13.45f, dy, 0.85f, 0.42f, 0.26f, -0.05f, kPebbledGymVinyl, 0.20f, true, true);
  mb.add_rounded_box(13.76f, dy, 0.84f, 13.98f, dy + 0.008f, 1.12f, 0.008f, 0.002f, 2, kTurnedOakWood, 0.44f, 236u);
  mb.add_box(13.78f, dy + 0.008f, 0.86f, 13.96f, dy + 0.012f, 1.10f, kWallPlasterFine, 0.96f, 244u);
  mb.add_box(13.83f, dy + 0.012f, 0.845f, 13.91f, dy + 0.022f, 0.875f, kBrushedChromeBrass, 0.72f, 244u);
  mb.add_rounded_box(14.04f, dy, 0.62f, 14.42f, dy + 0.008f, 0.88f, 0.020f, 0.003f, 3, kBrushedChromeBrass, 0.66f, 242u);
  mb.add_box(14.04f, dy + 0.008f, 0.62f, 14.42f, dy + 0.024f, 0.632f, kBrushedChromeBrass, 0.68f, 244u);
  mb.add_box(14.04f, dy + 0.008f, 0.868f, 14.42f, dy + 0.024f, 0.88f, kBrushedChromeBrass, 0.68f, 244u);
  mb.add_box(14.04f, dy + 0.008f, 0.632f, 14.052f, dy + 0.024f, 0.868f, kBrushedChromeBrass, 0.68f, 244u);
  mb.add_box(14.408f, dy + 0.008f, 0.632f, 14.42f, dy + 0.024f, 0.868f, kBrushedChromeBrass, 0.68f, 244u);
  mb.add_tube_path({{14.10f, dy + 0.014f, 0.67f}, {14.27f, dy + 0.014f, 0.68f}}, 0.0045f, 8, kBrushedChromeBrass, 0.82f, 246u);
  mb.add_tube_path({{14.10f, dy + 0.014f, 0.72f}, {14.28f, dy + 0.014f, 0.73f}}, 0.0040f, 8, kBrushedChromeBrass, 0.82f, 246u);
  mb.add_vertical_frustum(14.33f, 0.77f, dy + 0.008f, dy + 0.056f, 0.028f, 0.028f, 16, kLinenFabric, 0.90f, 244u);
  // Warm porcelain coffee mug with concave coffee meniscus on turned oak coaster (`14.56, 1.04`) & desk plant
  microprops::append_coffee_mug_with_meniscus(mb, 14.56f, dy, 1.04f, 0.86f, 0.42f, true);
  botanical::append_lush_monstera_ficus_plant(mb, 14.96f, dy, 1.03f, 0.40f, false, kTerracottaPot);
  // BaunaMesh Union transceiver radio console with glowing amber readout, dials & whip antenna
  mb.add_rounded_box(14.54f, dy, 0.54f, 15.02f, dy + 0.145f, 0.80f, 0.012f, 0.005f, 2, kDarkAnodizedMetal, 0.30f, 232u);
  mb.add_box(14.58f, dy + 0.082f, 0.798f, 14.78f, dy + 0.118f, 0.806f, kWarmPracticalLamp, 0.84f, 255u);
  mb.add_lathe_oriented({14.88f, dy + 0.086f, 0.80f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.024f, 0.024f}, {0.022f, 0.022f, 0.022f}, {0.022f, 0.0f, 0.0f}},
                        16, kBrushedChromeBrass, 0.64f, 244u);
  for (float kx : {14.62f, 14.70f, 14.78f}) {
    mb.add_lathe_oriented({kx, dy + 0.042f, 0.80f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                          {{0.0f, 0.0f, 0.0f}, {0.0f, 0.012f, 0.012f}, {0.016f, 0.011f, 0.011f}, {0.016f, 0.0f, 0.0f}},
                          12, kBrushedChromeBrass, 0.68f, 242u);
  }
  mb.add_vertical_frustum(14.96f, 0.58f, dy + 0.145f, dy + 0.21f, 0.010f, 0.008f, 10, kBrushedChromeBrass, 0.24f, 242u);
  mb.add_tapered_tube_path({{14.96f, dy + 0.20f, 0.58f}, {14.96f, dy + 0.72f, 0.58f}}, {0.0045f, 0.0022f}, 8, kDarkAnodizedMetal, 0.28f, 234u);
  append_twin_study_chair(mb, 13.65f, 1.56f, kPi, fy + 0.010f);
  // Hero floor Monstera/Ficus plant in sunlit NE corner between desk (`x<=15.20`) and bookcase (`x>=16.68`)
  botanical::append_lush_monstera_ficus_plant(mb, 15.86f, fy, 0.72f, 0.94f, true, kTerracottaPot);

  // Floor-to-ceiling 3-bay Scandinavian oak bookcase (`x = 16.68..17.05, z = 0.24..4.26`)
  mb.add_box(17.02f, fy, 0.24f, 17.05f, 2.52f, 4.26f, kTurnedOakWood, 0.46f, 222u);
  for (float sz : {0.24f, 1.58f, 2.92f, 4.22f}) mb.add_rounded_box(16.68f, fy, sz, 17.04f, 2.52f, sz + 0.040f, 0.008f, 0.003f, 2, kTurnedOakWood, 0.56f, 232u);
  const std::array<float, 7> shelf_y{{0.10f, 0.52f, 0.94f, 1.36f, 1.78f, 2.18f, 2.48f}};
  for (float sy : shelf_y) mb.add_box(16.68f, sy, 0.28f, 17.02f, sy + 0.032f, 4.22f, kTurnedOakWood, 0.58f, 234u);
  const uint8_t b_mats[6] = {kPebbledGymVinyl, kTerracottaPot, kLinenFabric, kPebbledGymVinyl, kGlazedPorcelain, kWovenRugTowel};
  const float b_tags[6] = {0.18f, 0.50f, 0.46f, 0.34f, 0.86f, 0.28f};
  for (int bay = 0; bay < 3; ++bay) {
    const float bz0 = 0.32f + static_cast<float>(bay) * 1.34f;
    for (int box = 0; box < 3; ++box) {
      const float cz0 = bz0 + 0.04f + static_cast<float>(box) * 0.38f;
      mb.add_rounded_box(16.71f, 0.132f, cz0, 17.00f, 0.44f, cz0 + 0.32f, 0.010f, 0.004f, 2, kLinenFabric, (box % 2 == 0) ? 0.42f : 0.26f, 236u);
      mb.add_box(16.702f, 0.275f, cz0 + 0.12f, 16.712f, 0.295f, cz0 + 0.20f, kBrushedChromeBrass, 0.24f, 244u);
    }
    for (int s_idx = 1; s_idx <= 3; ++s_idx) {
      const float by0 = shelf_y[static_cast<size_t>(s_idx)] + 0.032f;
      float cur_z = bz0 + 0.03f;
      for (int bk = 0; bk < 15 && cur_z + 0.055f < bz0 + 1.20f; ++bk) {
        if (bk == 6 && s_idx == 2) {
          // Horizontal stack of 3 architectural folios breaking up vertical rhythm naturally
          for (int hs = 0; hs < 3; ++hs) {
            mb.add_rounded_box(16.75f, by0 + 0.030f * static_cast<float>(hs), cur_z + 0.01f,
                               16.99f, by0 + 0.028f + 0.030f * static_cast<float>(hs), cur_z + 0.22f,
                               0.004f, 0.0015f, 2, b_mats[(bay + hs) % 6], b_tags[(bay + hs) % 6], 236u);
          }
          cur_z += 0.25f;
          continue;
        }
        const int h_id = (bay * 17 + s_idx * 11 + bk * 5) % 6;
        const float thick = 0.030f + 0.016f * static_cast<float>((bk + bay) % 3);
        const float height = 0.195f + 0.030f * static_cast<float>((bk * 5 + s_idx * 2 + bay) % 5);
        const float depth = 0.195f + 0.022f * static_cast<float>((bk + s_idx) % 3);
        mb.add_box(17.00f - depth, by0, cur_z, 17.00f, by0 + height, cur_z + thick, b_mats[h_id], b_tags[h_id], 234u);
        cur_z += thick + 0.007f;
      }
    }
    const float uy0 = shelf_y[4] + 0.032f;
    if (bay == 1) {
      botanical::append_lush_trailing_shelf_plant(mb, 16.84f, uy0, 2.25f, {-1.0f, 0.0f, 0.0f}, 1.0f, kTerracottaPot);
    } else {
      mb.add_elliptical_lathe_closed(16.86f, bz0 + 0.56f, {{uy0, 0.0f, 0.0f}, {uy0, 0.064f, 0.064f}, {uy0 + 0.14f, 0.095f, 0.095f},
          {uy0 + 0.24f, 0.048f, 0.048f}, {uy0 + 0.27f, 0.054f, 0.054f}, {uy0 + 0.27f, 0.0f, 0.0f}},
          18, (bay == 0) ? kGlazedPorcelain : kTerracottaPot, 0.80f, 242u);
      for (int hs = 0; hs < 2; ++hs) {
        mb.add_rounded_box(16.76f, uy0 + 0.032f * static_cast<float>(hs), bz0 + 0.82f,
                           17.00f, uy0 + 0.030f + 0.032f * static_cast<float>(hs), bz0 + 1.10f,
                           0.004f, 0.0015f, 2, b_mats[(bay * 2 + hs) % 6], b_tags[(bay * 2 + hs) % 6], 236u);
      }
    }
    // Top archival shelf (`y = 2.212`): matched linen archive boxes with brass pull tabs
    const float ty0 = shelf_y[5] + 0.032f;
    for (int box = 0; box < 3; ++box) {
      const float cz0 = bz0 + 0.05f + static_cast<float>(box) * 0.38f;
      mb.add_rounded_box(16.72f, ty0, cz0, 17.00f, ty0 + 0.22f, cz0 + 0.31f, 0.009f, 0.003f, 2,
                         kLinenFabric, ((box + bay) % 2 == 0) ? 0.38f : 0.82f, 234u);
      mb.add_box(16.712f, ty0 + 0.10f, cz0 + 0.12f, 16.722f, ty0 + 0.118f, cz0 + 0.19f, kBrushedChromeBrass, 0.24f, 244u);
    }
  }

  // Slim floor-to-ceiling Scandinavian oak Archive Bookcase Bay flush on 28 cm West party wall pier
  // (`x = 10.14..10.47, z = 1.62..2.54`, cleanly between Flur 3B `z <= 1.32` & Wanddurchbruch `z >= 2.80`)
  mb.add_box(10.142f, fy, 1.62f, 10.170f, 2.38f, 2.54f, kTurnedOakWood, 0.44f, 220u);
  for (float wz : {1.62f, 2.506f}) mb.add_rounded_box(10.142f, fy, wz, 10.47f, 2.38f, wz + 0.034f, 0.006f, 0.003f, 2, kTurnedOakWood, 0.54f, 230u);
  const std::array<float, 7> wshelf_y{{0.10f, 0.50f, 0.90f, 1.30f, 1.70f, 2.08f, 2.346f}};
  for (float sy : wshelf_y) mb.add_box(10.170f, sy, 1.654f, 10.47f, sy + 0.030f, 2.506f, kTurnedOakWood, 0.56f, 232u);
  // Bottom & top shelves: archival linen boxes with brushed-brass pull tabs
  for (float by_box : {0.130f, 2.110f}) {
    const float bh = (by_box < 1.0f) ? 0.30f : 0.20f;
    for (int bx = 0; bx < 2; ++bx) {
      const float bz0 = 1.69f + static_cast<float>(bx) * 0.41f;
      mb.add_rounded_box(10.185f, by_box, bz0, 10.45f, by_box + bh, bz0 + 0.36f, 0.009f, 0.003f, 2,
                         kLinenFabric, (bx == 0) ? 0.42f : 0.28f, 236u);
      mb.add_box(10.448f, by_box + bh * 0.48f, bz0 + 0.14f, 10.458f, by_box + bh * 0.48f + 0.018f, bz0 + 0.22f,
                 kBrushedChromeBrass, 0.24f, 244u);
    }
  }
  // Middle 3 archive shelves: dense varied-height hardcover volumes & horizontal folio stacks
  for (int si = 1; si <= 3; ++si) {
    const float by0 = wshelf_y[static_cast<size_t>(si)] + 0.030f;
    float cur_z = 1.68f;
    for (int bk = 0; bk < 12 && cur_z + 0.048f < 2.48f; ++bk) {
      if (bk == 5 && si == 2) {
        for (int hs = 0; hs < 3; ++hs) {
          mb.add_rounded_box(10.19f, by0 + 0.028f * static_cast<float>(hs), cur_z + 0.01f,
                             10.43f, by0 + 0.026f + 0.028f * static_cast<float>(hs), cur_z + 0.20f,
                             0.004f, 0.0015f, 2, b_mats[(si + hs) % 6], b_tags[(si + hs) % 6], 236u);
        }
        cur_z += 0.225f;
        continue;
      }
      const int h_id = (si * 13 + bk * 7) % 6;
      const float thick = 0.028f + 0.014f * static_cast<float>((bk + si) % 3);
      const float height = 0.190f + 0.032f * static_cast<float>((bk * 3 + si * 2) % 5);
      const float depth = 0.195f + 0.024f * static_cast<float>((bk + si) % 3);
      mb.add_box(10.175f, by0, cur_z, 10.175f + depth, by0 + height, cur_z + thick, b_mats[h_id], b_tags[h_id], 234u);
      cur_z += thick + 0.006f;
    }
  }
  // Shelf 4 (`y = 1.73`): cascading trailing Pothos planter draping softly toward the sunlit study + ceramic vase
  botanical::append_lush_trailing_shelf_plant(mb, 10.31f, wshelf_y[4] + 0.030f, 1.90f, {1.0f, 0.0f, 0.0f}, 0.86f, kTerracottaPot);
  mb.add_elliptical_lathe_closed(10.31f, 2.30f, {{wshelf_y[4] + 0.030f, 0.0f, 0.0f}, {wshelf_y[4] + 0.030f, 0.052f, 0.052f},
      {wshelf_y[4] + 0.15f, 0.072f, 0.072f}, {wshelf_y[4] + 0.24f, 0.038f, 0.038f}, {wshelf_y[4] + 0.26f, 0.044f, 0.044f},
      {wshelf_y[4] + 0.26f, 0.0f, 0.0f}}, 18, kGlazedPorcelain, 0.84f, 242u);

  // Cozy reading corner (`11.34..12.96, 1.88..3.04`, leaving a 0.92 m corridor from Flur 3B straight to Wanddurchbruch!)
  mb.add_rounded_box(11.34f, fy, 1.88f, 12.96f, fy + 0.010f, 3.04f, 0.055f, 0.003f, 3, kWovenRugTowel, 0.52f, 238u);
  const float acx = 12.06f, acz = 2.46f, ayaw = 0.48f, ac = std::cos(ayaw), as = std::sin(ayaw);
  const F3 arx{ac, 0.0f, -as}, auy{0.0f, 1.0f, 0.0f}, afz{as, 0.0f, ac};
  auto apt = [&](float lx, float ly, float lz) -> F3 {
    return add3({acx, fy + 0.010f, acz}, add3(mul3(arx, lx), add3(mul3(auy, ly), mul3(afz, lz))));
  };
  for (float sx : {-0.30f, 0.30f}) {
    mb.add_tapered_tube_path({apt(sx, 0.0f, 0.28f), apt(sx, 0.56f, 0.22f)}, {0.018f, 0.022f}, 10, kTurnedOakWood, 0.28f, 228u);
    mb.add_tapered_tube_path({apt(sx, 0.0f, -0.30f), apt(sx, 0.56f, -0.24f)}, {0.018f, 0.022f}, 10, kTurnedOakWood, 0.28f, 228u);
    mb.add_tube_path({apt(sx, 0.56f, -0.24f), apt(sx, 0.58f, 0.24f)}, 0.022f, 10, kTurnedOakWood, 0.32f, 236u);
  }
  mb.add_oriented_box({acx, fy + 0.010f, acz}, arx, auy, afz, -0.30f, 0.26f, -0.28f, 0.30f, 0.33f, 0.26f, kTurnedOakWood, 0.30f, 232u);
  mb.add_plump_cushion(apt(0.0f, 0.39f, 0.01f), 0.295f, 0.078f, 0.285f, ayaw, 0.0f, 3.0f, 2.2f, 0.06f, 7, 18, kLinenFabric, 0.82f, 242u);
  add_pinched_linen_pillow(mb, apt(0.0f, 0.62f, -0.20f), 0.285f, 0.080f, 0.215f, kHalfPi - ayaw, 0.24f, 1.8f, kLinenFabric, 0.82f, 242u);
  add_pinched_linen_pillow(mb, apt(0.02f, 0.54f, -0.07f), 0.185f, 0.052f, 0.115f, kHalfPi - ayaw + 0.10f, 0.28f, 4.2f, kLinenFabric, 0.65f, 240u);
  // Soft folded knitted sage throw blanket draped gracefully over reading chair's outer right oak armrest
  // (`u` decreases along `-afz`, `v` sweeps `+arx` over top -> `cross(dv, du) = +auy` strictly outward!).
  add_draped_shell_tw(mb, 10, 18, [&](float u, float v) -> std::pair<F3, float> {
    const float lz = 0.18f - 0.36f * u;
    const float pleat = 0.0055f * std::sin(u * 3.0f * kPi + 0.4f) * std::sin(v * kPi);
    float lx = 0.30f, ly = 0.614f;
    if (v < 0.28f) {
      const float s = v / 0.28f;
      lx = 0.215f + 0.062f * s;
      ly = 0.485f + 0.129f * s;
    } else if (v <= 0.56f) {
      const float s = (v - 0.28f) / 0.28f;
      lx = 0.277f + 0.070f * s;
      ly = 0.614f + 0.015f * std::sin(s * kPi);
    } else {
      const float s = (v - 0.56f) / 0.44f;
      lx = 0.347f + 0.020f * std::sin(std::min(1.0f, s * 1.35f) * kHalfPi) + pleat;
      ly = 0.614f - 0.315f * s;
    }
    return {apt(lx, ly + 0.003f * std::sin(u * 2.0f * kPi), lz), 0.011f};
  }, kWovenRugTowel, 0.28f, 240u);
  mb.add_elliptical_lathe_closed(12.64f, 2.16f, {{0.495f, 0.0f, 0.0f}, {0.495f, 0.19f, 0.19f}, {0.525f, 0.20f, 0.20f}, {0.525f, 0.0f, 0.0f}},
                                 22, kTurnedOakWood, 0.58f, 238u);
  for (int i = 0; i < 3; ++i) {
    const float th = kTwoPi * static_cast<float>(i) / 3.0f + 0.4f;
    mb.add_tapered_tube_path({{12.64f + 0.17f * std::cos(th), fy + 0.010f, 2.16f + 0.17f * std::sin(th)},
                              {12.64f + 0.11f * std::cos(th), 0.50f, 2.16f + 0.11f * std::sin(th)}}, {0.013f, 0.018f}, 10, kTurnedOakWood, 0.56f, 226u);
  }
  // Stacked linen hardcover monograph + glazed porcelain teacup on reading side table (`y = 0.525`)
  mb.add_rounded_box(12.54f, 0.525f, 2.12f, 12.74f, 0.548f, 2.27f, 0.005f, 0.002f, 2, kLinenFabric, 0.44f, 238u);
  mb.add_elliptical_lathe_closed(12.64f, 2.05f, {{0.525f, 0.0f, 0.0f}, {0.525f, 0.028f, 0.028f}, {0.533f, 0.048f, 0.048f},
      {0.535f, 0.046f, 0.046f}, {0.529f, 0.026f, 0.026f}, {0.529f, 0.0f, 0.0f}}, 16, kGlazedPorcelain, 0.88f, 242u);
  mb.add_elliptical_lathe_closed(12.64f, 2.05f, {{0.530f, 0.0f, 0.0f}, {0.530f, 0.023f, 0.023f}, {0.565f, 0.034f, 0.034f},
      {0.590f, 0.036f, 0.036f}, {0.590f, 0.031f, 0.031f}, {0.540f, 0.021f, 0.021f}, {0.540f, 0.0f, 0.0f}}, 16, kGlazedPorcelain, 0.90f, 244u);
  microprops::append_teacup_liquid_meniscus(mb, 12.64f, 0.530f, 2.05f);
  mb.add_vertical_frustum(11.56f, 2.06f, fy + 0.010f, fy + 0.045f, 0.145f, 0.132f, 18, kBrushedChromeBrass, 0.24f, 238u);
  mb.add_tube_path({{11.56f, fy + 0.045f, 2.06f}, {11.56f, 1.56f, 2.06f}, {11.64f, 1.72f, 2.14f}, {11.76f, 1.66f, 2.24f}},
                   0.011f, 10, kBrushedChromeBrass, 0.24f, 242u);
  mb.add_elliptical_lathe_closed(11.78f, 2.26f, {{1.44f, 0.0f, 0.0f}, {1.44f, 0.175f, 0.175f}, {1.60f, 0.142f, 0.142f},
      {1.70f, 0.115f, 0.115f}, {1.70f, 0.105f, 0.105f}, {1.455f, 0.162f, 0.162f}, {1.455f, 0.0f, 0.0f}}, 20, kWarmPracticalLamp, 0.55f, 255u);
  // Framed architectural elevation prints on South Study Archive wall & Independent Entry Vestibules (Flur 3A & 3B)
  append_arch_elevation_print_z(mb, 14.30f, 15.18f, 1.32f, 2.02f, 4.438f, false, 0);
  append_arch_elevation_print_z(mb, 15.32f, 16.20f, 1.32f, 2.02f, 4.438f, false, 1);
  guest_wardrobe::append_entry_vestibules_3a_and_3b(mb);
  // Sunlit terracotta herb planter on Lichthof courtyard windowsill (`x=11.80, y=0.850, z=4.442`)
  botanical::append_lush_kitchen_herb_pot(mb, 11.80f, 0.850f, 4.442f, 0.48f, kTerracottaPot, false);

  // --- SOUTH ROOM: Adjoining Personal / Guest & Repurposed Pantry Suite ---
  mb.add_rounded_box(13.50f, fy, 5.30f, 16.10f, fy + 0.010f, 6.65f, 0.055f, 0.003f, 3, kWovenRugTowel, 0.50f, 238u);
  for (float sx : {14.15f, 15.18f, 16.21f}) mb.add_box(sx, fy, 4.58f, sx + 0.038f, 2.18f, 5.04f, kTurnedOakWood, 0.56f, 232u);
  for (float sy : {0.10f, 0.56f, 1.04f, 1.52f, 2.00f}) mb.add_box(14.15f, sy, 4.58f, 16.25f, sy + 0.032f, 5.04f, kTurnedOakWood, 0.58f, 236u);
  for (float bx : {14.44f, 14.92f, 15.48f, 15.96f}) {
    mb.add_rounded_box(bx - 0.19f, 0.132f, 4.62f, bx + 0.19f, 0.44f, 4.99f, 0.020f, 0.007f, 2, kWovenRugTowel, 0.54f, 232u);
    mb.add_vertical_frustum(bx, 4.82f, 1.072f, 1.29f, 0.056f, 0.056f, 16, kClearArchGlass, 0.50f, 248u);
    mb.add_vertical_frustum(bx, 4.82f, 1.29f, 1.32f, 0.060f, 0.058f, 16, kTurnedOakWood, 0.58f, 240u);
  }
  for (int st = 0; st < 3; ++st) {
    mb.add_rounded_box(14.32f, 1.552f + static_cast<float>(st) * 0.062f, 4.65f, 14.84f, 1.610f + static_cast<float>(st) * 0.062f, 4.96f,
                       0.018f, 0.006f, 2, kWovenRugTowel, (st == 1) ? 0.28f : 0.86f, 240u);
  }
  // Spare linen chest / bench (`13.05..14.55, 6.68..7.22`) + Yoga/ballet rack + potted plant
  for (float lx : {13.12f, 14.48f}) for (float lz : {6.75f, 7.15f}) mb.add_vertical_frustum(lx, lz, fy, 0.14f, 0.016f, 0.022f, 10, kTurnedOakWood, 0.54f, 224u);
  mb.add_rounded_box(13.05f, 0.135f, 6.68f, 14.55f, 0.44f, 7.22f, 0.020f, 0.008f, 3, kTurnedOakWood, 0.58f, 236u);
  for (float px : {13.45f, 14.15f}) mb.add_box(px - 0.09f, 0.36f, 6.666f, px + 0.09f, 0.376f, 6.682f, kBrushedChromeBrass, 0.24f, 244u);
  mb.add_plump_cushion({13.80f, 0.485f, 6.95f}, 0.72f, 0.048f, 0.255f, 0.0f, 0.0f, 3.4f, 2.4f, 0.04f, 7, 18, kLinenFabric, 0.46f, 240u);
  add_pinched_linen_pillow(mb, {13.34f, 0.65f, 7.08f}, 0.22f, 0.062f, 0.19f, -kHalfPi + 0.18f, 0.24f, 2.1f, kLinenFabric, 0.65f, 242u);
  add_pinched_linen_pillow(mb, {14.22f, 0.65f, 7.08f}, 0.22f, 0.062f, 0.19f, -kHalfPi - 0.22f, 0.24f, 3.4f, kLinenFabric, 0.86f, 242u);
  mb.add_rounded_box(16.54f, fy, 6.74f, 17.00f, 0.045f, 7.28f, 0.012f, 0.004f, 2, kTurnedOakWood, 0.56f, 232u);
  for (float rz : {6.80f, 7.22f}) {
    mb.add_tapered_tube_path({{16.58f, 0.04f, rz}, {16.92f, 1.38f, rz}}, {0.016f, 0.014f}, 8, kTurnedOakWood, 0.58f, 234u);
    mb.add_tapered_tube_path({{16.96f, 0.04f, rz}, {16.92f, 1.38f, rz}}, {0.016f, 0.014f}, 8, kTurnedOakWood, 0.58f, 230u);
  }
  for (float ry : {0.42f, 0.84f, 1.24f}) mb.add_tube_path({{16.72f + ry * 0.12f, ry, 6.78f}, {16.72f + ry * 0.12f, ry, 7.24f}}, 0.011f, 8, kTurnedOakWood, 0.62f, 236u);
  mb.add_vertical_frustum(16.68f, 6.90f, 0.045f, 0.68f, 0.064f, 0.064f, 18, kPebbledGymVinyl, 0.18f, 240u);
  mb.add_vertical_frustum(16.68f, 7.12f, 0.045f, 0.68f, 0.062f, 0.062f, 18, kPebbledGymVinyl, 0.66f, 240u);
  mb.add_rounded_box(16.80f, 0.045f, 6.82f, 16.95f, 0.27f, 6.92f, 0.012f, 0.004f, 2, kTurnedOakWood, 0.44f, 236u);
  mb.add_rounded_box(16.80f, 0.045f, 6.96f, 16.95f, 0.27f, 7.06f, 0.012f, 0.004f, 2, kTurnedOakWood, 0.44f, 236u);
  mb.add_vertical_frustum(16.87f, 7.16f, 0.045f, 0.38f, 0.068f, 0.068f, 16, kPebbledGymVinyl, 0.34f, 232u);
  append_sculpted_potted_plant(mb, 16.55f, fy, 6.20f, 0.88f, true, kTerracottaPot);
  guest_wardrobe::append_twin_guest_dressing_suite(mb);
}

// ============================================================================
// 9. Sunlit West Balcony Folding Bistro Set & Terracotta Railing Planters
// ============================================================================

/// Sleek Scandinavian slatted oiled-oak folding bistro table with scissor X-legs,
/// brushed-brass pivot bolts, dark steel foot glides, and morning coffee still-life.
inline void append_balcony_folding_bistro_table(ApartmentMeshBuilder& mb,
                                                float cx,
                                                float deck_y,
                                                float cz) {
  using namespace apartment_mat;
  const float top_h = 0.796f;  // World y_top = -0.016 + 0.796 = 0.780 m (crisp above W1 sill)
  const float y_top = deck_y + top_h;
  const float hw = 0.230f;     // 0.46 m wide along X
  const float hl = 0.310f;     // 0.62 m long along Z
  const float slat_t = 0.020f;

  // Seven individual beveled oiled-oak tabletop slats with crisp 11 mm sunlight gaps.
  constexpr int kSlats = 7;
  const float slat_w = 0.056f;
  const float pitch = (2.0f * hw - slat_w) / static_cast<float>(kSlats - 1);
  for (int i = 0; i < kSlats; ++i) {
    const float sx0 = (cx - hw) + static_cast<float>(i) * pitch;
    mb.add_rounded_box(sx0, y_top - slat_t, cz - hl, sx0 + slat_w, y_top, cz + hl,
                       0.005f, 0.003f, 2, kTurnedOakWood, 0.24f + 0.03f * static_cast<float>(i % 3), 240u);
  }
  // Underside cross cleats & longitudinal folding hinge rails supporting the slats.
  for (float oz : {-0.230f, 0.230f}) {
    mb.add_box(cx - hw + 0.020f, y_top - slat_t - 0.026f, cz + oz - 0.018f,
               cx + hw - 0.020f, y_top - slat_t, cz + oz + 0.018f, kTurnedOakWood, 0.22f, 224u);
  }
  for (float ox : {-0.175f, 0.175f}) {
    mb.add_box(cx + ox - 0.014f, y_top - slat_t - 0.044f, cz - 0.235f,
               cx + ox + 0.014f, y_top - slat_t - 0.024f, cz + 0.235f, kTurnedOakWood, 0.22f, 222u);
  }

  // Folding X-frame oiled-oak scissor legs on North & South ends with brass pivot rivets.
  const float y_piv = deck_y + 0.375f;
  const float y_leg_top = y_top - slat_t - 0.034f;
  for (float end_z : {-0.232f, 0.232f}) {
    const float pz = cz + end_z;
    for (float sg : {-1.0f, 1.0f}) {
      const float x_bot = cx + sg * 0.205f;
      const float x_top = cx - sg * 0.185f;
      const float z_off = (sg > 0.0f) ? 0.014f : -0.014f;
      const F3 p0{x_bot, deck_y + 0.014f, pz + z_off};
      const F3 p1{x_top, y_leg_top, pz + z_off};
      const F3 ax_u = norm3(sub3(p1, p0));
      const F3 ax_f{0.0f, 0.0f, 1.0f};
      const F3 ax_r = norm3(cross3(ax_u, ax_f));
      const float leg_len = len3(sub3(p1, p0));
      mb.add_oriented_box(p0, ax_r, ax_u, ax_f, -0.016f, 0.0f, -0.011f, 0.016f, leg_len, 0.011f,
                          kTurnedOakWood, 0.24f, 232u);
      // Matte charcoal rubber/steel foot glide seated cleanly on the oak deck slats.
      mb.add_rounded_box(x_bot - 0.018f, deck_y, pz + z_off - 0.014f,
                         x_bot + 0.018f, deck_y + 0.018f, pz + z_off + 0.014f,
                         0.004f, 0.002f, 2, kDarkAnodizedMetal, 0.28f, 214u);
    }
    // Satin-brass center folding scissor pivot bolt through both crossing X-struts.
    mb.add_lathe_oriented({cx, y_piv, pz}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                          {{-0.030f, 0.0f, 0.0f}, {-0.030f, 0.0085f, 0.0085f},
                           {0.030f, 0.0085f, 0.0085f}, {0.030f, 0.0f, 0.0f}},
                          12, kBrushedChromeBrass, 0.24f, 246u);
  }
  // Longitudinal turned oak stretcher rails tying the folding scissor legs rigid.
  for (float ox : {-0.132f, 0.132f}) {
    mb.add_tube_path({{cx + ox, deck_y + 0.155f, cz - 0.232f}, {cx + ox, deck_y + 0.155f, cz + 0.232f}},
                     0.0115f, 10, kTurnedOakWood, 0.26f, 226u);
  }

  // Morning terrace coffee still-life on the bistro tabletop (visible cleanly above W1 sill!).
  // 1. Hand-thrown glazed ceramic coffee carafe/pot with lid finial & curved handle.
  const float px = cx - 0.045f, pz = cz - 0.095f;
  mb.add_elliptical_lathe_closed(
      px, pz,
      {{y_top, 0.0f, 0.0f}, {y_top, 0.046f, 0.046f}, {y_top + 0.052f, 0.058f, 0.058f},
       {y_top + 0.118f, 0.046f, 0.046f}, {y_top + 0.148f, 0.036f, 0.036f},
       {y_top + 0.160f, 0.040f, 0.040f}, {y_top + 0.166f, 0.034f, 0.034f},
       {y_top + 0.178f, 0.013f, 0.013f}, {y_top + 0.184f, 0.0f, 0.0f}},
      22, kGlazedPorcelain, 0.88f, 246u);
  mb.add_tapered_tube_path({{px + 0.038f, y_top + 0.136f, pz}, {px + 0.072f, y_top + 0.124f, pz},
                            {px + 0.076f, y_top + 0.072f, pz}, {px + 0.054f, y_top + 0.046f, pz}},
                           {0.0062f, 0.0056f, 0.0056f, 0.0064f}, 8, kGlazedPorcelain, 0.88f, 242u);
  mb.add_tapered_tube_path({{px - 0.042f, y_top + 0.118f, pz}, {px - 0.068f, y_top + 0.144f, pz}},
                           {0.0080f, 0.0050f}, 8, kGlazedPorcelain, 0.88f, 244u);
  // 2. Morning stoneware coffee mug with coffee meniscus on oak coaster + folded linen napkin.
  microprops::append_coffee_mug_with_meniscus(mb, cx + 0.068f, y_top, cz + 0.072f, 0.86f, 0.55f, true);
  mb.add_rounded_box(cx - 0.115f, y_top, cz + 0.055f, cx - 0.015f, y_top + 0.010f, cz + 0.215f,
                     0.008f, 0.0025f, 2, kLinenFabric, 0.44f, 240u);
}

/// Sleek angled slatted oiled-oak Scandinavian folding bistro chair with scissor legs,
/// brass pivot pins, 5 slatted seat boards & 3 gently reclined slatted backrest rails.
inline void append_balcony_folding_bistro_chair(ApartmentMeshBuilder& mb,
                                                float cx,
                                                float deck_y,
                                                float cz,
                                                float yaw_rad) {
  using namespace apartment_mat;
  const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  const F3 rx{cy, 0.0f, -sy}, uy{0.0f, 1.0f, 0.0f}, fz{sy, 0.0f, cy};
  const F3 orig{cx, deck_y, cz};
  auto pt = [&](float lx, float ly, float lz) -> F3 {
    return add3(orig, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };
  auto add_strut = [&](const F3& p0, const F3& p1, float half_x, float half_z, float u_wood) {
    const F3 ax_u = norm3(sub3(p1, p0));
    const F3 ax_r = rx;
    const F3 ax_f = norm3(cross3(ax_r, ax_u));
    const float len = len3(sub3(p1, p0));
    mb.add_oriented_box(p0, ax_r, ax_u, ax_f, -half_x, 0.0f, -half_z, half_x, len, half_z,
                        kTurnedOakWood, u_wood, 234u);
  };

  // Continuous rear-leg-to-backrest folding stiles + crossing angled front legs + brass pivots.
  for (float sx : {-0.175f, 0.175f}) {
    const float sgn = (sx >= 0.0f) ? 1.0f : -1.0f;
    // Main stile runs from front-floor to upper reclined backrest crown (y = deck_y + 0.920 m).
    const F3 b_foot = pt(sx, 0.012f, 0.175f);
    const F3 b_knee = pt(sx, 0.450f, -0.025f);
    const F3 b_top  = pt(sx, 0.920f, -0.220f);
    add_strut(b_foot, b_knee, 0.013f, 0.016f, 0.24f);
    add_strut(b_knee, b_top,  0.013f, 0.016f, 0.26f);
    // Folding crossing leg runs from rear-floor forward to front seat rail.
    const float fx_leg = sx + sgn * 0.022f;
    const F3 f_foot = pt(fx_leg, 0.012f, -0.170f);
    const F3 f_top  = pt(fx_leg, 0.448f,  0.165f);
    add_strut(f_foot, f_top, 0.012f, 0.015f, 0.24f);
    // Dark steel foot glides flush on balcony oak slats.
    mb.add_oriented_box(pt(sx, 0.0f, 0.175f), rx, uy, fz, -0.015f, 0.0f, -0.018f, 0.015f, 0.016f, 0.018f,
                        kDarkAnodizedMetal, 0.28f, 214u);
    mb.add_oriented_box(pt(fx_leg, 0.0f, -0.170f), rx, uy, fz, -0.014f, 0.0f, -0.017f, 0.014f, 0.016f, 0.017f,
                        kDarkAnodizedMetal, 0.28f, 214u);
    // Satin-brass scissor pivot pin where legs cross (`ly ~ 0.275, lz ~ 0.055`).
    mb.add_lathe_oriented(pt(sx + sgn * 0.011f, 0.278f, 0.052f), fz, rx, uy,
                          {{-0.024f, 0.0f, 0.0f}, {-0.024f, 0.0075f, 0.0075f},
                           {0.024f, 0.0075f, 0.0075f}, {0.024f, 0.0f, 0.0f}},
                          10, kBrushedChromeBrass, 0.24f, 246u);
    // Horizontal side seat-support cleats.
    mb.add_oriented_box(orig, rx, uy, fz, sx - 0.012f, 0.422f, -0.160f, sx + 0.012f, 0.448f, 0.170f,
                        kTurnedOakWood, 0.22f, 226u);
  }
  // Turned oak cross stretchers stabilizing front & rear legs.
  mb.add_tube_path({pt(-0.175f, 0.145f,  0.115f), pt(0.175f, 0.145f,  0.115f)}, 0.010f, 8, kTurnedOakWood, 0.24f, 224u);
  mb.add_tube_path({pt(-0.195f, 0.145f, -0.085f), pt(0.195f, 0.145f, -0.085f)}, 0.010f, 8, kTurnedOakWood, 0.24f, 224u);
  mb.add_tube_path({pt(-0.175f, 0.435f, -0.145f), pt(0.175f, 0.435f, -0.145f)}, 0.011f, 8, kTurnedOakWood, 0.24f, 226u);

  // Five individual oiled-oak seat slats with crisp daylight gaps (`ly = 0.448..0.466`).
  for (int i = 0; i < 5; ++i) {
    const float lz0 = -0.148f + static_cast<float>(i) * 0.064f;
    mb.add_oriented_box(orig, rx, uy, fz, -0.184f, 0.448f, lz0, 0.184f, 0.466f, lz0 + 0.050f,
                        kTurnedOakWood, 0.24f + 0.03f * static_cast<float>(i % 2), 240u);
  }

  // Three reclined oiled-oak backrest slats aligned smoothly along the rear backrest stiles.
  const F3 bk_u = norm3(sub3(pt(0.0f, 0.920f, -0.220f), pt(0.0f, 0.450f, -0.025f)));
  const F3 bk_f = norm3(cross3(rx, bk_u));
  for (int s = 0; s < 3; ++s) {
    const float frac = 0.42f + static_cast<float>(s) * 0.255f;
    const F3 bc = pt(0.0f, 0.450f + 0.470f * frac, -0.025f - 0.195f * frac);
    mb.add_oriented_box(bc, rx, bk_u, bk_f, -0.192f, -0.038f, 0.008f, 0.192f, 0.038f, 0.024f,
                        kTurnedOakWood, 0.25f + 0.03f * static_cast<float>(s % 2), 242u);
  }
}

/// Matte-charcoal steel J-bracket cradle hooking cleanly over the West balcony oak handrail
/// (strictly clear of the handrail & pickets) holding a watertight terracotta lavender/olive planter.
inline void append_balcony_railing_bracket_planter(ApartmentMeshBuilder& mb,
                                                   float x_rail_inner,
                                                   float y_rail_top,
                                                   float cz,
                                                   float len_z,
                                                   int variant) {
  using namespace apartment_mat;
  const float x_out0 = x_rail_inner - 0.084f;
  const float x_out1 = x_rail_inner - 0.072f;
  const float x_in0 = x_rail_inner + 0.006f;
  const float x_in1 = x_rail_inner + 0.018f;
  const float y_cradle = y_rail_top - 0.210f;

  // Twin matte-charcoal powder-coated steel J-brackets cradling the terracotta trough.
  for (float sg : {-1.0f, 1.0f}) {
    const float bz = cz + sg * (len_z * 0.30f);
    mb.add_box(x_out0, y_rail_top - 0.080f, bz - 0.012f, x_out1, y_rail_top + 0.014f, bz + 0.012f,
               kDarkAnodizedMetal, 0.28f, 224u);
    mb.add_box(x_out0, y_rail_top + 0.003f, bz - 0.012f, x_in1, y_rail_top + 0.015f, bz + 0.012f,
               kDarkAnodizedMetal, 0.28f, 232u);
    mb.add_box(x_in0, y_cradle - 0.012f, bz - 0.012f, x_in1, y_rail_top + 0.003f, bz + 0.012f,
               kDarkAnodizedMetal, 0.28f, 224u);
    mb.add_box(x_in0, y_cradle - 0.012f, bz - 0.012f, x_in1 + 0.218f, y_cradle, bz + 0.012f,
               kDarkAnodizedMetal, 0.28f, 220u);
    mb.add_box(x_in1 + 0.206f, y_cradle, bz - 0.012f, x_in1 + 0.218f, y_cradle + 0.055f, bz + 0.012f,
               kDarkAnodizedMetal, 0.28f, 224u);
  }
  botanical::append_mediterranean_balcony_planter(
      mb, x_rail_inner + 0.125f, y_cradle, cz, 0.205f, len_z, 0.195f, variant);
}

/// Builds a standalone strictly watertight (`open_edges == 0`) West balcony bistro & terracotta
/// planter prop mesh translated cleanly into canonical West balcony exterior coordinates
/// (`x in [-1.57, -0.20]`, deck `y = -0.016 m`, `z in [0.95, 3.05]`), strictly clear of the
/// West apartment exterior wall (`x >= 0.0`), balcony guardrail (`x = -1.545..-1.480`),
/// exterior bench (`x <= -0.86, y <= 0.80`), and south herb planter (`z >= 2.76, x <= -0.96`).
inline bs::anatomy::ProceduralBoneMesh build_west_balcony_bistro_mesh() {
  ApartmentMeshBuilder mb;
  mb.init("APT:WEST_BALCONY_BISTRO", "Apt_WestBalconyBistroProps", MatKind::ClothLayer0Cotton, 120.0f);
  // Build inside positive builder space so `push_vertex` never clamps negative balcony X/Y,
  // then rigidly translate into exact West balcony coordinates (`open_edges == 0` preserved!).
  constexpr float kShiftX = 2.20f;
  constexpr float kShiftY = 0.20f;
  constexpr float kDeckY = -0.016f;
  constexpr float kRailInnerX = -1.480f;
  constexpr float kRailTopY = 1.052f;

  append_balcony_folding_bistro_table(mb, -0.54f + kShiftX, kDeckY + kShiftY, 2.00f);
  append_balcony_folding_bistro_chair(mb, -0.52f + kShiftX, kDeckY + kShiftY, 1.24f, 0.34f);
  append_balcony_folding_bistro_chair(mb, -0.52f + kShiftX, kDeckY + kShiftY, 2.76f, kPi - 0.38f);
  append_balcony_railing_bracket_planter(mb, kRailInnerX + kShiftX, kRailTopY + kShiftY, 1.70f, 0.46f, 0);
  append_balcony_railing_bracket_planter(mb, kRailInnerX + kShiftX, kRailTopY + kShiftY, 2.48f, 0.42f, 1);

  const size_t nv = mb.mesh.positions.size() / 3u;
  for (size_t i = 0u; i < nv; ++i) {
    mb.mesh.positions[i * 3u + 0u] -= kShiftX;
    mb.mesh.positions[i * 3u + 1u] -= kShiftY;
  }
  return std::move(mb.mesh);
}

/// Builds the strictly watertight (`open_edges == 0`) Shared German Apartment Stairwell &
/// Landing (`Treppenhaus` / Podest) outside the North entry facade (`z in [-2.85..0.00]`).
inline bs::anatomy::ProceduralBoneMesh build_shared_stairwell_mesh(bool cutaway_ceiling = false) {
  return guest_wardrobe::build_shared_stairwell_mesh_impl(cutaway_ceiling);
}

}  // namespace bs::scene::detail::twin
