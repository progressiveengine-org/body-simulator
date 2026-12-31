// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Scandinavian Interior Architecture & Decor Detail Builders
 * (`bs::scene::detail`, C++20/C++23).
 *
 * Synthesizes watertight, outward-wound procedural 3D furniture, upholstery,
 * pleated drapery, botanical multi-leaf plants, lighting fixtures, kitchen
 * appliances, and Scandinavian architectural details stamped per-vertex with
 * `bs::scene::apartment_mat` photorealistic material IDs (240..254).
 *
 * Strictly English ASCII only. Compiles identically under BS_EDITION_FULL=1 and 0.
 */
#include "scene/apartment_decor_details.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace bs::scene::detail {

namespace {

inline float spow(float v, float e) noexcept {
  const float a = std::fabs(v);
  if (a < 1e-7f) return 0.0f;
  return (v >= 0.0f) ? std::pow(a, e) : -std::pow(a, e);
}

void add_splayed_oak_legs(ApartmentMeshBuilder& mb, float x0, float x1, float z0, float z1,
                          float y_bot, float y_top, float inset, float splay,
                          float r_bot, float r_top, uint8_t mat_id, float u_tag) {
  const float cx = 0.5f * (x0 + x1), cz = 0.5f * (z0 + z1);
  const std::array<F2, 4> corners{{{x0 + inset, z0 + inset}, {x1 - inset, z0 + inset},
                                   {x0 + inset, z1 - inset}, {x1 - inset, z1 - inset}}};
  for (const auto& c : corners) {
    const float sx = (c[0] >= cx) ? 1.0f : -1.0f;
    const float sz = (c[1] >= cz) ? 1.0f : -1.0f;
    mb.add_tapered_tube_path({{c[0] + sx * splay, y_bot, c[1] + sz * splay}, {c[0], y_top, c[1]}},
                             {r_bot, r_top}, 10, mat_id, u_tag, 222u);
  }
}

void add_scandinavian_chair(ApartmentMeshBuilder& mb, float cx, float cz, float yaw_rad,
                            float fy) {
  const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  // Local frame: +X right, +Y up, +Z forward (facing direction)
  const F3 rx{cy, 0.0f, -sy}, uy{0.0f, 1.0f, 0.0f}, fz{sy, 0.0f, cy};
  auto pt = [&](float lx, float ly, float lz) -> F3 {
    return add3({cx, fy, cz}, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };

  // Four tapered splayed turned oak legs
  const std::array<F2, 4> ltop{{{-0.17f, -0.17f}, {0.17f, -0.17f}, {-0.17f, 0.16f}, {0.17f, 0.16f}}};
  const std::array<F2, 4> lbot{{{-0.20f, -0.20f}, {0.20f, -0.20f}, {-0.19f, 0.19f}, {0.19f, 0.19f}}};
  for (size_t i = 0u; i < 4u; ++i) {
    mb.add_tapered_tube_path({pt(lbot[i][0], 0.0f, lbot[i][1]), pt(ltop[i][0], 0.43f, ltop[i][1])},
                             {0.013f, 0.019f}, 10, apartment_mat::kTurnedOakWood, 0.62f, 224u);
  }
  // Cross stretchers
  mb.add_tube_path({pt(-0.18f, 0.18f, -0.18f), pt(-0.18f, 0.18f, 0.17f)},
                   0.009f, 8, apartment_mat::kTurnedOakWood, 0.58f, 220u);
  mb.add_tube_path({pt(0.18f, 0.18f, -0.18f), pt(0.18f, 0.18f, 0.17f)},
                   0.009f, 8, apartment_mat::kTurnedOakWood, 0.58f, 220u);
  mb.add_tube_path({pt(-0.18f, 0.18f, -0.02f), pt(0.18f, 0.18f, -0.02f)},
                   0.009f, 8, apartment_mat::kTurnedOakWood, 0.58f, 220u);

  // Oak seat frame + softly padded woven oatmeal linen seat cushion (top y = 0.465 m)
  mb.add_oriented_box({cx, fy, cz}, rx, uy, fz, -0.20f, 0.415f, -0.20f, 0.20f, 0.445f, 0.19f,
                      apartment_mat::kTurnedOakWood, 0.56f, 232u);
  mb.add_plump_cushion(pt(0.0f, 0.456f, -0.005f), 0.192f, 0.022f, 0.186f,
                       yaw_rad, 0.0f, 3.2f, 2.4f, 0.05f, 6, 16,
                       apartment_mat::kLinenFabric, 0.46f, 238u);

  // Contoured rear backrest uprights rising into curved Wishbone-style steam-bent oak rail
  for (float sx : {-0.17f, 0.17f}) {
    mb.add_tapered_tube_path({pt(sx, 0.43f, -0.17f), pt(sx * 1.04f, 0.62f, -0.19f),
                              pt(sx * 1.08f, 0.77f, -0.20f)},
                             {0.016f, 0.014f, 0.013f}, 10, apartment_mat::kTurnedOakWood, 0.64f, 234u);
  }
  // Curved bentwood top backrest arc wrapping gracefully around rear & side armrests
  std::vector<F3> arc_pts;
  std::vector<float> arc_rad;
  for (int i = 0; i <= 12; ++i) {
    const float t = static_cast<float>(i) / 12.0f;
    const float a = -kPi * 0.12f + t * (kPi * 1.24f);
    const float lx = 0.22f * std::cos(a);
    const float lz = -0.02f - 0.19f * std::sin(a);
    const float ly = 0.68f + 0.10f * std::sin(std::clamp(a, 0.0f, kPi));
    arc_pts.push_back(pt(lx, ly, lz));
    arc_rad.push_back(0.015f + 0.005f * std::sin(std::clamp(a, 0.0f, kPi)));
  }
  mb.add_tapered_tube_path(arc_pts, arc_rad, 10, apartment_mat::kTurnedOakWood, 0.68f, 238u);
  // Central slatted Y-splat support
  mb.add_tapered_tube_path({pt(0.0f, 0.44f, -0.18f), pt(0.0f, 0.61f, -0.20f), pt(-0.07f, 0.77f, -0.21f)},
                           {0.013f, 0.011f, 0.010f}, 8, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  mb.add_tapered_tube_path({pt(0.0f, 0.61f, -0.20f), pt(0.07f, 0.77f, -0.21f)},
                           {0.011f, 0.010f}, 8, apartment_mat::kTurnedOakWood, 0.62f, 232u);
}

void add_ceramic_mug(ApartmentMeshBuilder& mb, float cx, float y0, float cz,
                     float u_tag, float handle_yaw_rad) {
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{y0, 0.0f, 0.0f}, {y0, 0.036f, 0.036f}, {y0 + 0.045f, 0.040f, 0.040f},
       {y0 + 0.088f, 0.039f, 0.039f}, {y0 + 0.088f, 0.034f, 0.034f},
       {y0 + 0.010f, 0.032f, 0.032f}, {y0 + 0.010f, 0.0f, 0.0f}},
      16, apartment_mat::kGlazedPorcelain, u_tag, 242u);
  const float dx = std::cos(handle_yaw_rad), dz = std::sin(handle_yaw_rad);
  mb.add_tube_path({{cx + 0.037f * dx, y0 + 0.070f, cz + 0.037f * dz},
                    {cx + 0.060f * dx, y0 + 0.064f, cz + 0.060f * dz},
                    {cx + 0.060f * dx, y0 + 0.028f, cz + 0.060f * dz},
                    {cx + 0.037f * dx, y0 + 0.022f, cz + 0.037f * dz}},
                   0.0055f, 8, apartment_mat::kGlazedPorcelain, u_tag, 238u);
}

void add_ceramic_teacup(ApartmentMeshBuilder& mb, float cx, float y0, float cz, float handle_yaw_rad) {
  mb.add_elliptical_lathe_closed(cx, cz, {{y0, 0.0f, 0.0f}, {y0, 0.030f, 0.030f}, {y0 + 0.009f, 0.052f, 0.052f},
      {y0 + 0.011f, 0.050f, 0.050f}, {y0 + 0.004f, 0.028f, 0.028f}, {y0 + 0.004f, 0.0f, 0.0f}},
      18, apartment_mat::kGlazedPorcelain, 0.88f, 242u);
  const float yc = y0 + 0.005f, dx = std::cos(handle_yaw_rad), dz = std::sin(handle_yaw_rad);
  mb.add_elliptical_lathe_closed(cx, cz, {{yc, 0.0f, 0.0f}, {yc, 0.024f, 0.024f}, {yc + 0.034f, 0.035f, 0.035f},
      {yc + 0.062f, 0.038f, 0.038f}, {yc + 0.062f, 0.033f, 0.033f}, {yc + 0.010f, 0.022f, 0.022f}, {yc + 0.010f, 0.0f, 0.0f}},
      16, apartment_mat::kGlazedPorcelain, 0.90f, 244u);
  mb.add_tube_path({{cx + 0.035f * dx, yc + 0.050f, cz + 0.035f * dz}, {cx + 0.052f * dx, yc + 0.044f, cz + 0.052f * dz},
      {cx + 0.050f * dx, yc + 0.022f, cz + 0.050f * dz}, {cx + 0.031f * dx, yc + 0.018f, cz + 0.031f * dz}},
      0.0045f, 8, apartment_mat::kGlazedPorcelain, 0.90f, 240u);
}

void add_bedside_lamp(ApartmentMeshBuilder& mb, float cx, float y0, float cz, float base_u) {
  // Sculpted matte ceramic gourd base
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{y0, 0.0f, 0.0f}, {y0, 0.058f, 0.058f}, {y0 + 0.06f, 0.074f, 0.074f},
       {y0 + 0.13f, 0.062f, 0.062f}, {y0 + 0.17f, 0.032f, 0.032f},
       {y0 + 0.18f, 0.028f, 0.028f}, {y0 + 0.18f, 0.0f, 0.0f}},
      18, apartment_mat::kGlazedPorcelain, base_u, 238u);
  // Brushed satin brass neck collar (`u < 0.35` -> warm brushed brass)
  mb.add_vertical_frustum(cx, cz, y0 + 0.18f, y0 + 0.21f, 0.015f, 0.013f, 12,
                          apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
  // Warm 2700K glowing tapered linen drum shade (`u <= 0.82` -> organic incandescent bulb gradient)
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{y0 + 0.185f, 0.0f, 0.0f}, {y0 + 0.185f, 0.122f, 0.122f},
       {y0 + 0.28f, 0.106f, 0.106f}, {y0 + 0.365f, 0.090f, 0.090f},
       {y0 + 0.365f, 0.082f, 0.082f}, {y0 + 0.28f, 0.098f, 0.098f},
       {y0 + 0.195f, 0.112f, 0.112f}, {y0 + 0.195f, 0.0f, 0.0f}},
      20, apartment_mat::kWarmPracticalLamp, 0.55f, 255u);
}

void add_bed_nightstand(ApartmentMeshBuilder& mb, float x0, float x1, float z0, float z1,
                        float fy, float lamp_u) {
  const float y_body0 = fy + 0.12f, y_body1 = 0.54f;
  add_splayed_oak_legs(mb, x0, x1, z0, z1, fy, y_body0 + 0.01f, 0.05f, 0.018f,
                       0.014f, 0.020f, apartment_mat::kTurnedOakWood, 0.52f);
  mb.add_rounded_box(x0, y_body0, z0, x1, y_body1, z1, 0.018f, 0.008f, 3,
                     apartment_mat::kTurnedOakWood, 0.55f, 234u);
  // Two drawer face panels + brushed brass knobs facing +X
  mb.add_rounded_box(x1 - 0.004f, y_body0 + 0.025f, z0 + 0.025f, x1 + 0.012f,
                     0.5f * (y_body0 + y_body1) - 0.008f, z1 - 0.025f, 0.006f, 0.004f, 2,
                     apartment_mat::kTurnedOakWood, 0.58f, 236u);
  mb.add_rounded_box(x1 - 0.004f, 0.5f * (y_body0 + y_body1) + 0.008f, z0 + 0.025f, x1 + 0.012f,
                     y_body1 - 0.025f, z1 - 0.025f, 0.006f, 0.004f, 2,
                     apartment_mat::kTurnedOakWood, 0.58f, 236u);
  const float mz = 0.5f * (z0 + z1);
  for (float ky : {y_body0 + 0.11f, y_body1 - 0.11f}) {
    mb.add_tube_path({{x1 + 0.008f, ky, mz}, {x1 + 0.026f, ky, mz}},
                     0.009f, 10, apartment_mat::kBrushedChromeBrass, 0.24f, 242u);
  }
  add_bedside_lamp(mb, x0 + 0.17f, y_body1, (z0 < 5.5f) ? (mz - 0.06f) : mz, lamp_u);
}

// Tailored rounded prism / beveled cushion in right-handed frame (rx, uy, fz); crown > 0 adds 6-ring loft.
void add_tailored_cushion(ApartmentMeshBuilder& mb, const F3& center,
                          const F3& rx, const F3& uy, const F3& fz,
                          float hx, float hy, float hz, float cr, float bev, float crown,
                          int csegs, uint8_t mat_id, float u_tag, uint8_t ao) {
  if (hx <= 5e-5f || hy <= 5e-5f || hz <= 5e-5f) return;
  const bool crowned = (crown > 1e-5f);
  const float r = std::min({cr, (crowned ? 0.42f : 0.45f) * hx, (crowned ? 0.42f : 0.45f) * hz});
  const float b = std::min({bev, (crowned ? 0.42f : 0.56f) * hy, (crowned ? 0.65f : 0.45f) * r});
  if (r < 0.002f || b < 0.0005f || csegs < 2) {
    mb.add_oriented_box(center, rx, uy, fz, -hx, -hy, -hz, hx, hy, hz, mat_id, u_tag, ao);
    return;
  }
  const float r_in = std::max(0.0008f, r - b), hx_in = std::max(0.001f, hx - b), hz_in = std::max(0.001f, hz - b);
  const float sc = 0.56f;
  const size_t rc = crowned ? 6u : 4u;
  const float ys6[6]  = {-hy - 0.16f * crown, -hy, -hy + b, hy - b, hy, hy + 0.72f * crown};
  const float hxs6[6] = {hx_in * sc, hx_in, hx, hx, hx_in, hx_in * sc};
  const float hzs6[6] = {hz_in * sc, hz_in, hz, hz, hz_in, hz_in * sc};
  const float crs6[6] = {r_in * sc,  r_in,  r,  r,  r_in,  r_in * sc};
  const size_t k0 = crowned ? 0u : 1u;
  const float qx[4] = {1.0f, -1.0f, -1.0f, 1.0f}, qz[4] = {1.0f, 1.0f, -1.0f, -1.0f};
  auto xf = [&](float lx, float ly, float lz) -> F3 {
    return add3(center, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };
  const int segs = 4 * csegs;
  const size_t vb = mb.mesh.positions.size() / 3u, tb = mb.mesh.indices.size() / 3u;
  const uint32_t bp = mb.push_vertex(xf(0.0f, -hy - 0.24f * crown, 0.0f), neg3(uy), mat_id, {u_tag, 0.0f}, ao);
  std::vector<uint32_t> rings(rc * static_cast<size_t>(segs));
  for (size_t k = 0u; k < rc; ++k) {
    const size_t pk = k + k0;
    const float v_uv = static_cast<float>(k) / static_cast<float>(rc - 1u);
    for (int q = 0; q < 4; ++q) {
      const float qcx = qx[q] * (hxs6[pk] - crs6[pk]), qcz = qz[q] * (hzs6[pk] - crs6[pk]);
      for (int j = 0; j < csegs; ++j) {
        const float a = (static_cast<float>(q) + (static_cast<float>(j) + 0.5f) / static_cast<float>(csegs)) * kHalfPi;
        const size_t idx = k * static_cast<size_t>(segs) + static_cast<size_t>(q * csegs + j);
        rings[idx] = mb.push_vertex(xf(qcx + crs6[pk] * std::cos(a), ys6[pk], qcz + crs6[pk] * std::sin(a)),
                                    uy, mat_id, {u_tag, v_uv}, ao);
      }
    }
  }
  const uint32_t tp = mb.push_vertex(xf(0.0f, hy + crown, 0.0f), uy, mat_id, {u_tag, 1.0f}, ao);
  mb.stitch_closed_rings(bp, tp, rings, rc, segs);
  mb.recompute_smooth_normals(vb, tb);
}

// Reclined rectangular pillow/backrest facing horizontal yaw (0 = +X), leaning back by recline_rad.
void add_reclined_pillow(ApartmentMeshBuilder& mb, const F3& center,
                         float half_w, float half_thick, float half_h,
                         float yaw_rad, float recline_rad, float cr, float bev, float crown,
                         uint8_t mat_id, float u_tag, uint8_t ao) {
  const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  const float cp = std::cos(recline_rad), sp = std::sin(recline_rad);
  const F3 rx{-sy, 0.0f, cy};
  const F3 uy0{cy, 0.0f, sy}, fz0{0.0f, 1.0f, 0.0f};
  const F3 uy = add3(mul3(uy0, cp), mul3(fz0, sp));
  const F3 fz = add3(mul3(uy0, -sp), mul3(fz0, cp));
  add_tailored_cushion(mb, center, rx, uy, fz, half_w, half_thick, half_h, cr, bev, crown, 3, mat_id, u_tag, ao);
}

// Shared watertight two-sided welded grid + perimeter edge stitcher (curtains, leaves, duvets, throws).
void emit_two_sided_grid_shell(ApartmentMeshBuilder& mb, int w, int h,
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

// Watertight two-sided draped cloth shell (duvets, folded bed/armrest throws) from parametric surface.
template <typename EvalFn>
void add_draped_cloth_shell(ApartmentMeshBuilder& mb, int nu, int nv, EvalFn&& eval_top_thick,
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
  emit_two_sided_grid_shell(mb, w, h, pt, pb, mat_id, u_tag, ao,
                            static_cast<uint8_t>(ao > 14u ? ao - 14u : ao), false);
}

// Luxury-spa bathroom micro-props injected cleanly into Apt_BathroomShowerVanity.
void append_bathroom_spa_micro_props(ApartmentMeshBuilder& mb) {
  using namespace apartment_mat;
  // 1. Brushed-brass towel ring beside vanity (x=8.87, z=4.57) + draped sage-green terry hand towel (`u=0.28`)
  mb.add_rounded_panel_z(8.842f, 1.022f, 4.567f, 8.898f, 1.078f, 4.584f, 0.024f, 0.003f, 3, kBrushedChromeBrass, 0.24f, 242u);
  mb.add_tube_path({{8.870f, 1.050f, 4.580f}, {8.870f, 1.050f, 4.626f}}, 0.007f, 8, kBrushedChromeBrass, 0.24f, 242u);
  mb.add_oval_ring_oriented({8.870f, 0.965f, 4.626f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                            0.0f, -0.0055f, 0.0055f, 0.094f, 0.082f, 0.083f, 0.071f, 20, kBrushedChromeBrass, 0.24f);
  add_draped_cloth_shell(mb, 8, 14, [](float u, float v) -> std::pair<F3, float> {
    const float pl = 0.0045f * std::sin(u * 3.0f * kPi) * std::sin(v * kPi);
    const float x = 8.795f + 0.150f * u;
    if (v < 0.42f) { const float s = v / 0.42f; return {{x, 0.625f + 0.258f * s, 4.611f + 0.004f * s - pl * 0.6f}, 0.008f}; }
    if (v <= 0.58f) { const float a = ((v - 0.42f) / 0.16f) * kPi; return {{x, 0.883f + 0.015f * std::sin(a), 4.626f - 0.015f * std::cos(a)}, 0.008f}; }
    const float s = (v - 0.58f) / 0.42f;
    return {{x, 0.883f - 0.315f * s, 4.641f + 0.007f * s + pl}, 0.008f};
  }, kWovenRugTowel, 0.28f, 240u);
  // 2. Dark-bronze gallery rim on glass shower shelf + 2 amber-glass apothecary pump bottles
  mb.add_box(9.556f, 1.266f, 7.115f, 9.848f, 1.284f, 7.123f, kDarkAnodizedMetal, 0.28f, 234u);
  mb.add_box(9.553f, 1.266f, 7.123f, 9.561f, 1.284f, 7.344f, kDarkAnodizedMetal, 0.28f, 234u);
  for (const F3& bt : {F3{9.605f, 0.168f, 7.162f}, F3{9.755f, 0.154f, 7.158f}}) {
    const float bx = bt[0], bh = bt[1], bz = bt[2], y0 = 1.270f;
    mb.add_elliptical_lathe_closed(bx, bz, {{y0, 0.0f, 0.0f}, {y0, 0.026f, 0.026f}, {y0 + bh * 0.72f, 0.027f, 0.027f},
        {y0 + bh * 0.88f, 0.015f, 0.015f}, {y0 + bh, 0.012f, 0.012f}, {y0 + bh, 0.0f, 0.0f}}, 16, kAccentCeramic, 0.12f, 240u);
    mb.add_vertical_frustum(bx, bz, y0 + bh * 0.22f, y0 + bh * 0.58f, 0.0278f, 0.0278f, 14, kWallPlasterFine, 0.94f, 244u);
    mb.add_tube_path({{bx, y0 + bh, bz}, {bx, y0 + bh + 0.028f, bz}, {bx - 0.026f, y0 + bh + 0.026f, bz - 0.010f}}, 0.0045f, 8, kDarkAnodizedMetal, 0.28f, 236u);
  }
  // 3. Dark-bronze shower mixer perimeter shadow bezel, knurled grip collars & precision paddle tabs
  mb.add_box(9.826f, 1.033f, 6.713f, 9.851f, 1.040f, 7.007f, kDarkAnodizedMetal, 0.26f, 234u);
  mb.add_box(9.826f, 1.180f, 6.713f, 9.851f, 1.187f, 7.007f, kDarkAnodizedMetal, 0.26f, 234u);
  for (float kz : {6.78f, 6.94f}) {
    mb.add_oval_ring_oriented({9.784f, 1.11f, kz}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                              0.0f, -0.013f, 0.013f, 0.0225f, 0.0225f, 0.0188f, 0.0188f, 16, kDarkAnodizedMetal, 0.28f);
    mb.add_box(9.774f, 1.074f, kz - 0.0045f, 9.792f, 1.091f, kz + 0.0045f, kDarkAnodizedMetal, 0.28f, 236u);
  }
}

}  // namespace

// ============================================================================
// ApartmentMeshBuilder Core & Sculpted Watertight Primitives
// ============================================================================

void ApartmentMeshBuilder::init(const char* fma, const char* name, MatKind def_mat, float hu) {
  mesh = bs::anatomy::ProceduralBoneMesh{};
  mesh.fma_id = fma;
  mesh.name = name;
  mesh.material = def_mat;
  mesh.hounsfield_units = hu;
  if (mesh.fma_id == "APT:BATHROOM_FIXTURES") append_bathroom_spa_micro_props(*this);
}

uint32_t ApartmentMeshBuilder::push_vertex(const F3& pos, const F3& nrm, uint8_t mat_id,
                                           F2 uv, uint8_t ao) {
  const F3 cp = clamp_envelope(pos);
  const F3 cn = norm3(nrm);
  const uint32_t idx = static_cast<uint32_t>(mesh.positions.size() / 3u);
  mesh.positions.insert(mesh.positions.end(), {cp[0], cp[1], cp[2]});
  mesh.normals.insert(mesh.normals.end(), {cn[0], cn[1], cn[2]});
  mesh.vertex_material.push_back(mat_id);
  mesh.vertex_uv.insert(mesh.vertex_uv.end(), {uv[0], uv[1]});
  mesh.vertex_ao.push_back(ao);
  return idx;
}

void ApartmentMeshBuilder::push_tri_idx(uint32_t a, uint32_t b, uint32_t c) {
  if (a == b || b == c || a == c) return;
  mesh.indices.insert(mesh.indices.end(), {a, b, c});
}

void ApartmentMeshBuilder::add_flat_quad(const F3& a, const F3& b, const F3& c, const F3& d,
                                         uint8_t mat_id, float u_tag, float v_tag, uint8_t ao) {
  const F3 n = face_normal(a, b, c);
  const uint32_t ia = push_vertex(a, n, mat_id, {u_tag, 0.0f}, ao);
  const uint32_t ib = push_vertex(b, n, mat_id, {u_tag, v_tag}, ao);
  const uint32_t ic = push_vertex(c, n, mat_id, {u_tag, v_tag}, ao);
  const uint32_t id = push_vertex(d, n, mat_id, {u_tag, 0.0f}, ao);
  push_tri_idx(ia, ib, ic);
  push_tri_idx(ia, ic, id);
}

void ApartmentMeshBuilder::add_box(float x0, float y0, float z0, float x1, float y1, float z1,
                                   uint8_t mat_id, float u_tag, uint8_t ao) {
  if (x1 <= x0 + 1e-5f || y1 <= y0 + 1e-5f || z1 <= z0 + 1e-5f) return;
  add_flat_quad({x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, mat_id, u_tag, 1.0f, ao);
  add_flat_quad({x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, mat_id, u_tag, 1.0f, ao);
  add_flat_quad({x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, mat_id, u_tag, 1.0f, ao);
  add_flat_quad({x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, mat_id, u_tag, 1.0f, ao);
  add_flat_quad({x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, mat_id, u_tag, 1.0f, ao);
  add_flat_quad({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, mat_id, u_tag, 1.0f, ao);
}

void ApartmentMeshBuilder::add_oriented_box(const F3& origin, const F3& rx, const F3& uy, const F3& fz,
                                            float lx0, float ly0, float lz0,
                                            float lx1, float ly1, float lz1,
                                            uint8_t mat_id, float u_tag, uint8_t ao) {
  if (lx1 <= lx0 + 1e-5f || ly1 <= ly0 + 1e-5f || lz1 <= lz0 + 1e-5f) return;
  auto pt = [&](float lx, float ly, float lz) -> F3 {
    return add3(origin, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };
  const F3 p000 = pt(lx0, ly0, lz0), p100 = pt(lx1, ly0, lz0);
  const F3 p110 = pt(lx1, ly1, lz0), p010 = pt(lx0, ly1, lz0);
  const F3 p001 = pt(lx0, ly0, lz1), p101 = pt(lx1, ly0, lz1);
  const F3 p111 = pt(lx1, ly1, lz1), p011 = pt(lx0, ly1, lz1);
  add_flat_quad(p001, p101, p111, p011, mat_id, u_tag, 1.0f, ao);
  add_flat_quad(p100, p000, p010, p110, mat_id, u_tag, 1.0f, ao);
  add_flat_quad(p000, p001, p011, p010, mat_id, u_tag, 1.0f, ao);
  add_flat_quad(p101, p100, p110, p111, mat_id, u_tag, 1.0f, ao);
  add_flat_quad(p011, p111, p110, p010, mat_id, u_tag, 1.0f, ao);
  add_flat_quad(p000, p100, p101, p001, mat_id, u_tag, 1.0f, ao);
}

void ApartmentMeshBuilder::recompute_smooth_normals(size_t v_begin, size_t t_begin) {
  const size_t v_end = mesh.positions.size() / 3u;
  const size_t t_end = mesh.indices.size() / 3u;
  if (v_end <= v_begin || t_end <= t_begin) return;
  std::vector<F3> acc(v_end - v_begin, F3{0.0f, 0.0f, 0.0f});
  for (size_t t = t_begin; t < t_end; ++t) {
    const uint32_t ia = mesh.indices[t * 3u], ib = mesh.indices[t * 3u + 1u], ic = mesh.indices[t * 3u + 2u];
    const F3 a{mesh.positions[ia * 3u], mesh.positions[ia * 3u + 1u], mesh.positions[ia * 3u + 2u]};
    const F3 b{mesh.positions[ib * 3u], mesh.positions[ib * 3u + 1u], mesh.positions[ib * 3u + 2u]};
    const F3 c{mesh.positions[ic * 3u], mesh.positions[ic * 3u + 1u], mesh.positions[ic * 3u + 2u]};
    const F3 cr = cross3(sub3(b, a), sub3(c, a));
    if (ia >= v_begin && ia < v_end) acc[ia - v_begin] = add3(acc[ia - v_begin], cr);
    if (ib >= v_begin && ib < v_end) acc[ib - v_begin] = add3(acc[ib - v_begin], cr);
    if (ic >= v_begin && ic < v_end) acc[ic - v_begin] = add3(acc[ic - v_begin], cr);
  }
  for (size_t v = v_begin; v < v_end; ++v) {
    const F3 n = norm3(acc[v - v_begin], {0.0f, 1.0f, 0.0f});
    mesh.normals[v * 3u] = n[0];
    mesh.normals[v * 3u + 1u] = n[1];
    mesh.normals[v * 3u + 2u] = n[2];
  }
}

void ApartmentMeshBuilder::stitch_closed_rings(uint32_t bot_p, uint32_t top_p,
                                               const std::vector<uint32_t>& rings,
                                               size_t rc, int segs) {
  for (int i = 0; i < segs; ++i) {
    const int ni = (i + 1) % segs;
    push_tri_idx(bot_p, rings[static_cast<size_t>(i)], rings[static_cast<size_t>(ni)]);
    for (size_t r = 0u; r + 1u < rc; ++r) {
      const uint32_t a = rings[r * static_cast<size_t>(segs) + static_cast<size_t>(i)];
      const uint32_t b = rings[r * static_cast<size_t>(segs) + static_cast<size_t>(ni)];
      const uint32_t d = rings[(r + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(i)];
      const uint32_t c = rings[(r + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(ni)];
      push_tri_idx(a, d, c);
      push_tri_idx(a, c, b);
    }
    const size_t lo = (rc - 1u) * static_cast<size_t>(segs);
    push_tri_idx(top_p, rings[lo + static_cast<size_t>(ni)], rings[lo + static_cast<size_t>(i)]);
  }
}

void ApartmentMeshBuilder::add_lathe_oriented(const F3& origin, const F3& ax_r, const F3& ax_u, const F3& ax_f,
                                              const std::vector<F3>& profile, int segs,
                                              uint8_t mat_id, float u_tag, uint8_t ao) {
  if (profile.size() < 3u || segs < 6) return;
  const size_t v_begin = mesh.positions.size() / 3u, t_begin = mesh.indices.size() / 3u;
  auto xform = [&](float lx, float ly, float lz) -> F3 {
    return add3(origin, add3(mul3(ax_r, lx), add3(mul3(ax_u, ly), mul3(ax_f, lz))));
  };
  const uint32_t bot_p = push_vertex(xform(0.0f, profile.front()[0], 0.0f), neg3(ax_u), mat_id, {u_tag, 0.0f}, ao);
  const size_t rc = profile.size() - 2u;
  std::vector<uint32_t> rings(rc * static_cast<size_t>(segs));
  for (size_t r = 0u; r < rc; ++r) {
    const float ly = profile[r + 1u][0], rx = profile[r + 1u][1], rz = profile[r + 1u][2];
    const float v_uv = static_cast<float>(r + 1u) / static_cast<float>(profile.size() - 1u);
    for (int i = 0; i < segs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      rings[r * static_cast<size_t>(segs) + static_cast<size_t>(i)] =
          push_vertex(xform(rx * std::cos(th), ly, rz * std::sin(th)), ax_u, mat_id, {u_tag, v_uv}, ao);
    }
  }
  const uint32_t top_p = push_vertex(xform(0.0f, profile.back()[0], 0.0f), ax_u, mat_id, {u_tag, 1.0f}, ao);
  stitch_closed_rings(bot_p, top_p, rings, rc, segs);
  recompute_smooth_normals(v_begin, t_begin);
}

void ApartmentMeshBuilder::add_elliptical_lathe_closed(float cx, float cz, const std::vector<F3>& profile, int segs,
                                                       uint8_t mat_id, float u_tag, uint8_t ao) {
  add_lathe_oriented({cx, 0.0f, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                     profile, segs, mat_id, u_tag, ao);
}

void ApartmentMeshBuilder::add_vertical_frustum(float cx, float cz, float y0, float y1, float r0, float r1, int segs,
                                                uint8_t mat_id, float u_tag, uint8_t ao) {
  if (y1 <= y0 + 1e-5f || r0 <= 1e-5f || r1 <= 1e-5f) return;
  const float ym = 0.5f * (y0 + y1), rm = 0.5f * (r0 + r1);
  add_elliptical_lathe_closed(cx, cz, {{y0, 0.0f, 0.0f}, {y0, r0, r0}, {ym, rm, rm}, {y1, r1, r1}, {y1, 0.0f, 0.0f}},
                              segs, mat_id, u_tag, ao);
}

void ApartmentMeshBuilder::add_ellipsoid(const F3& center, float rx, float ry, float rz, int rings, int segs,
                                         uint8_t mat_id, float u_tag, uint8_t ao) {
  if (rings < 4 || segs < 6 || rx <= 1e-5f || ry <= 1e-5f || rz <= 1e-5f) return;
  const size_t v_begin = mesh.positions.size() / 3u, t_begin = mesh.indices.size() / 3u;
  const uint32_t north = push_vertex(add3(center, {0.0f, ry, 0.0f}), {0.0f, 1.0f, 0.0f}, mat_id, {u_tag, 0.0f}, ao);
  const int ir = rings - 1;
  std::vector<uint32_t> grid(static_cast<size_t>(ir * segs));
  for (int r = 0; r < ir; ++r) {
    const float phi = kPi * static_cast<float>(r + 1) / static_cast<float>(rings);
    const float sp = std::sin(phi), cp = std::cos(phi);
    for (int i = 0; i < segs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      const float ct = std::cos(th), st = std::sin(th);
      grid[static_cast<size_t>(r * segs + i)] = push_vertex(
          {center[0] + rx * sp * ct, center[1] + ry * cp, center[2] + rz * sp * st},
          norm3({sp * ct / rx, cp / ry, sp * st / rz}), mat_id,
          {u_tag, static_cast<float>(r + 1) / static_cast<float>(rings)}, ao);
    }
  }
  const uint32_t south = push_vertex(add3(center, {0.0f, -ry, 0.0f}), {0.0f, -1.0f, 0.0f}, mat_id, {u_tag, 1.0f}, ao);
  for (int i = 0; i < segs; ++i) {
    const int ni = (i + 1) % segs;
    push_tri_idx(north, grid[static_cast<size_t>(ni)], grid[static_cast<size_t>(i)]);
    for (int r = 0; r + 1 < ir; ++r) {
      const uint32_t a = grid[static_cast<size_t>(r * segs + i)], b = grid[static_cast<size_t>(r * segs + ni)];
      const uint32_t d = grid[static_cast<size_t>((r + 1) * segs + i)], c = grid[static_cast<size_t>((r + 1) * segs + ni)];
      push_tri_idx(a, b, c);
      push_tri_idx(a, c, d);
    }
    const size_t lo = static_cast<size_t>((ir - 1) * segs);
    push_tri_idx(south, grid[lo + static_cast<size_t>(i)], grid[lo + static_cast<size_t>(ni)]);
  }
  recompute_smooth_normals(v_begin, t_begin);
}

void ApartmentMeshBuilder::add_tapered_tube_path(const std::vector<F3>& pts, const std::vector<float>& radii, int segs,
                                                 uint8_t mat_id, float u_tag, uint8_t ao) {
  if (pts.size() < 2u || radii.size() != pts.size() || segs < 6) return;
  const size_t m = pts.size();
  const size_t v_begin = mesh.positions.size() / 3u, t_begin = mesh.indices.size() / 3u;
  std::vector<F3> tangents(m);
  for (size_t k = 0u; k < m; ++k) {
    tangents[k] = norm3(sub3((k + 1u < m) ? pts[k + 1u] : pts[k], (k > 0u) ? pts[k - 1u] : pts[k]), {0.0f, 1.0f, 0.0f});
  }
  const F3 ref = (std::fabs(tangents[0][1]) < 0.9f) ? F3{0.0f, 1.0f, 0.0f} : F3{1.0f, 0.0f, 0.0f};
  F3 u_vec = norm3(cross3(ref, tangents[0]), {1.0f, 0.0f, 0.0f});
  F3 v_vec = norm3(cross3(tangents[0], u_vec), {0.0f, 0.0f, 1.0f});
  std::vector<uint32_t> rings(m * static_cast<size_t>(segs));
  for (size_t k = 0u; k < m; ++k) {
    if (k > 0u) {
      const F3 proj = sub3(u_vec, mul3(tangents[k], dot3(u_vec, tangents[k])));
      if (len3(proj) > 1e-4f) {
        u_vec = norm3(proj, u_vec);
      } else {
        const F3 alt = (std::fabs(tangents[k][1]) < 0.9f) ? F3{0.0f, 1.0f, 0.0f} : F3{1.0f, 0.0f, 0.0f};
        u_vec = norm3(cross3(alt, tangents[k]), {1.0f, 0.0f, 0.0f});
      }
      v_vec = norm3(cross3(tangents[k], u_vec), {0.0f, 0.0f, 1.0f});
    }
    const float rad = std::max(0.0015f, radii[k]);
    const float v_uv = static_cast<float>(k) / static_cast<float>(m - 1u);
    for (int i = 0; i < segs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      const F3 n = norm3(add3(mul3(u_vec, std::cos(th)), mul3(v_vec, std::sin(th))));
      rings[k * static_cast<size_t>(segs) + static_cast<size_t>(i)] =
          push_vertex(add3(pts[k], mul3(n, rad)), n, mat_id, {u_tag, v_uv}, ao);
    }
  }
  const uint32_t start_cap = push_vertex(pts.front(), neg3(tangents.front()), mat_id, {u_tag, 0.0f}, ao);
  const uint32_t end_cap = push_vertex(pts.back(), tangents.back(), mat_id, {u_tag, 1.0f}, ao);
  for (int i = 0; i < segs; ++i) {
    const int ni = (i + 1) % segs;
    push_tri_idx(start_cap, rings[static_cast<size_t>(ni)], rings[static_cast<size_t>(i)]);
    for (size_t k = 0u; k + 1u < m; ++k) {
      const uint32_t a = rings[k * static_cast<size_t>(segs) + static_cast<size_t>(i)];
      const uint32_t b = rings[k * static_cast<size_t>(segs) + static_cast<size_t>(ni)];
      const uint32_t d = rings[(k + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(i)];
      const uint32_t c = rings[(k + 1u) * static_cast<size_t>(segs) + static_cast<size_t>(ni)];
      push_tri_idx(a, b, c);
      push_tri_idx(a, c, d);
    }
    const size_t lo = (m - 1u) * static_cast<size_t>(segs);
    push_tri_idx(end_cap, rings[lo + static_cast<size_t>(i)], rings[lo + static_cast<size_t>(ni)]);
  }
  recompute_smooth_normals(v_begin, t_begin);
}

void ApartmentMeshBuilder::add_tube_path(const std::vector<F3>& pts, float radius, int segs,
                                         uint8_t mat_id, float u_tag, uint8_t ao) {
  if (pts.size() < 2u || radius <= 1e-5f) return;
  add_tapered_tube_path(pts, std::vector<float>(pts.size(), radius), segs, mat_id, u_tag, ao);
}

void ApartmentMeshBuilder::add_oval_ring_oriented(const F3& pivot, const F3& rx_axis, const F3& uy_axis, const F3& fz_axis,
                                                  float local_cz, float ly_bot, float ly_top,
                                                  float orx, float orz, float irx, float irz, int segs,
                                                  uint8_t mat_id, float u_tag) {
  if (segs < 8 || ly_top <= ly_bot + 1e-5f) return;
  auto xf = [&](float lx, float ly, float lz) -> F3 {
    return add3(pivot, add3(mul3(rx_axis, lx), add3(mul3(uy_axis, ly), mul3(fz_axis, lz))));
  };
  const size_t v_begin = mesh.positions.size() / 3u, t_begin = mesh.indices.size() / 3u;
  const float sx[4] = {orx, orx, irx, irx}, sz[4] = {orz, orz, irz, irz};
  const float sy[4] = {ly_bot, ly_top, ly_top, ly_bot};
  std::vector<uint32_t> grid(static_cast<size_t>(4 * segs));
  for (int k = 0; k < 4; ++k) {
    for (int i = 0; i < segs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      grid[static_cast<size_t>(k * segs + i)] =
          push_vertex(xf(sx[k] * std::cos(th), sy[k], local_cz + sz[k] * std::sin(th)), uy_axis, mat_id, {u_tag, 0.5f}, 240u);
    }
  }
  for (int i = 0; i < segs; ++i) {
    const int ni = (i + 1) % segs;
    for (int k = 0; k < 4; ++k) {
      const int nk = (k + 1) % 4;
      const uint32_t a = grid[static_cast<size_t>(k * segs + i)], b = grid[static_cast<size_t>(k * segs + ni)];
      const uint32_t d = grid[static_cast<size_t>(nk * segs + i)], c = grid[static_cast<size_t>(nk * segs + ni)];
      push_tri_idx(a, d, c);
      push_tri_idx(a, c, b);
    }
  }
  recompute_smooth_normals(v_begin, t_begin);
}

void ApartmentMeshBuilder::add_oval_disc_oriented(const F3& pivot, const F3& rx_axis, const F3& uy_axis, const F3& fz_axis,
                                                  float local_cz, float ly_bot, float ly_top, float rx, float rz, int segs,
                                                  uint8_t mat_id, float u_tag) {
  if (segs < 8 || ly_top <= ly_bot + 1e-5f) return;
  const F3 center = add3(pivot, mul3(fz_axis, local_cz));
  const float ym = 0.5f * (ly_bot + ly_top);
  add_lathe_oriented(center, rx_axis, uy_axis, fz_axis,
                     {{ly_bot, 0.0f, 0.0f}, {ly_bot, rx, rz}, {ym, rx, rz}, {ly_top, rx, rz}, {ly_top, 0.0f, 0.0f}},
                     segs, mat_id, u_tag, 240u);
}

void ApartmentMeshBuilder::add_rounded_box(float x0, float y0, float z0, float x1, float y1, float z1,
                                           float corner_r, float edge_bevel, int corner_segs,
                                           uint8_t mat_id, float u_tag, uint8_t ao) {
  if (x1 <= x0 + 1e-4f || y1 <= y0 + 1e-4f || z1 <= z0 + 1e-4f) return;
  add_tailored_cushion(*this, {0.5f * (x0 + x1), 0.5f * (y0 + y1), 0.5f * (z0 + z1)},
                       {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                       0.5f * (x1 - x0), 0.5f * (y1 - y0), 0.5f * (z1 - z0),
                       corner_r, edge_bevel, 0.0f, corner_segs, mat_id, u_tag, ao);
}

void ApartmentMeshBuilder::add_rounded_panel_z(float x0, float y0, float z0, float x1, float y1, float z1,
                                               float corner_r, float edge_bevel, int corner_segs,
                                               uint8_t mat_id, float u_tag, uint8_t ao) {
  if (x1 <= x0 + 1e-4f || y1 <= y0 + 1e-4f || z1 <= z0 + 1e-4f) return;
  add_tailored_cushion(*this, {0.5f * (x0 + x1), 0.5f * (y0 + y1), 0.5f * (z0 + z1)},
                       {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                       0.5f * (x1 - x0), 0.5f * (z1 - z0), 0.5f * (y1 - y0),
                       corner_r, edge_bevel, 0.0f, corner_segs, mat_id, u_tag, ao);
}

void ApartmentMeshBuilder::add_plump_cushion(const F3& center, float hx, float hy, float hz,
                                             float yaw_rad, float pitch_rad, float p_xz, float p_y,
                                             float center_indent, int rings_cnt, int segs,
                                             uint8_t mat_id, float u_tag, uint8_t ao) {
  if (rings_cnt < 4 || segs < 8 || hx < 0.004f || hy < 0.004f || hz < 0.004f) return;
  const float cy = std::cos(yaw_rad), sy = std::sin(yaw_rad);
  const float cp = std::cos(pitch_rad), sp_a = std::sin(pitch_rad);
  const F3 rx{cy, 0.0f, -sy};
  const F3 uy0{0.0f, 1.0f, 0.0f}, fz0{sy, 0.0f, cy};
  const F3 uy = add3(mul3(uy0, cp), mul3(fz0, sp_a));
  const F3 fz = add3(mul3(uy0, -sp_a), mul3(fz0, cp));
  auto xform = [&](float lx, float ly, float lz) -> F3 {
    return add3(center, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };

  const float e_xz = 2.0f / std::clamp(p_xz, 1.6f, 5.0f);
  const float e_y = 2.0f / std::clamp(p_y, 1.6f, 5.0f);
  const float ind = std::clamp(center_indent, 0.0f, 0.35f);
  const size_t v_begin = mesh.positions.size() / 3u, t_begin = mesh.indices.size() / 3u;
  const uint32_t bot_p = push_vertex(xform(0.0f, -hy, 0.0f), neg3(uy), mat_id, {u_tag, 0.0f}, ao);
  const size_t rc = static_cast<size_t>(rings_cnt - 1);
  std::vector<uint32_t> ring_idx(rc * static_cast<size_t>(segs));
  for (size_t r = 0u; r < rc; ++r) {
    const float t = static_cast<float>(r + 1u) / static_cast<float>(rings_cnt);
    const float phi = kPi * (1.0f - t);
    const float sp = std::sin(phi), cph = std::cos(phi);
    const float r_lat = spow(sp, e_y);
    float ly_base = hy * spow(cph, e_y);
    if (cph > 0.0f && ind > 1e-4f) {
      const float c2 = cph * cph;
      ly_base -= ind * hy * c2 * c2;
    }
    for (int i = 0; i < segs; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(segs);
      const float lx = hx * r_lat * spow(std::cos(th), e_xz);
      const float lz = hz * r_lat * spow(std::sin(th), e_xz);
      const float ripple = 0.022f * hy * sp * std::sin(3.0f * th + 2.0f * phi);
      ring_idx[r * static_cast<size_t>(segs) + static_cast<size_t>(i)] =
          push_vertex(xform(lx, ly_base + ripple, lz), uy, mat_id, {u_tag, t}, ao);
    }
  }
  const uint32_t top_p = push_vertex(xform(0.0f, hy * (1.0f - ind), 0.0f), uy, mat_id, {u_tag, 1.0f}, ao);
  stitch_closed_rings(bot_p, top_p, ring_idx, rc, segs);
  recompute_smooth_normals(v_begin, t_begin);
}

void ApartmentMeshBuilder::add_pleated_curtain(float x0, float z0, float x1, float z1,
                                               float y_bot, float y_top, int pleat_count, float pleat_amp,
                                               float thickness, uint8_t mat_id, float u_tag, uint8_t ao) {
  const float dx = x1 - x0, dz = z1 - z0;
  const float span = std::hypot(dx, dz);
  if (span < 0.05f || y_top <= y_bot + 0.05f || pleat_count < 1) return;
  const F3 dir{dx / span, 0.0f, dz / span};
  const F3 nrm_xz{-dir[2], 0.0f, dir[0]};
  const int nu = pleat_count * 6 + 1;
  const int nv = 6;
  const float half_t = std::max(0.004f, 0.5f * thickness);

  std::vector<F3> p_front(static_cast<size_t>(nu * nv));
  std::vector<F3> p_back(static_cast<size_t>(nu * nv));
  for (int iv = 0; iv < nv; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(nv - 1);
    const float y = y_bot + (y_top - y_bot) * v;
    const float flare = 1.0f + 0.22f * (1.0f - v);
    const float amp = pleat_amp * flare;
    const float omega = kTwoPi * static_cast<float>(pleat_count);
    for (int iu = 0; iu < nu; ++iu) {
      const float u = static_cast<float>(iu) / static_cast<float>(nu - 1);
      const float w = amp * std::sin(omega * u);
      const float dw_ds = (amp * omega / span) * std::cos(omega * u);
      const F3 tang = norm3(add3(dir, mul3(nrm_xz, dw_ds)), dir);
      const F3 surf_n{-tang[2], 0.0f, tang[0]};
      const F3 base{x0 + dx * u + nrm_xz[0] * w, y, z0 + dz * u + nrm_xz[2] * w};
      const size_t idx = static_cast<size_t>(iv * nu + iu);
      p_front[idx] = add3(base, mul3(surf_n, half_t));
      p_back[idx] = sub3(base, mul3(surf_n, half_t));
    }
  }

  emit_two_sided_grid_shell(*this, nu, nv, p_front, p_back, mat_id, u_tag, ao, ao, true);
}

void ApartmentMeshBuilder::add_sculpted_botanical_leaf(const F3& stem_tip, const F3& leaf_dir, const F3& leaf_up,
                                                       float length, float width, float arch_drop, float thickness,
                                                       uint8_t mat_id, float u_tag, uint8_t ao) {
  if (length < 0.02f || width < 0.01f) return;
  const F3 fwd = norm3(leaf_dir, {1.0f, 0.0f, 0.0f});
  const F3 ref_up = (std::fabs(dot3(fwd, norm3(leaf_up))) < 0.92f) ? norm3(leaf_up) : F3{0.0f, 1.0f, 0.0f};
  const F3 side = norm3(cross3(ref_up, fwd), {0.0f, 0.0f, 1.0f});
  const F3 up = norm3(cross3(fwd, side), {0.0f, 1.0f, 0.0f});

  constexpr int kNs = 7, kNw = 4;
  std::vector<F3> p_top(static_cast<size_t>((kNs + 1) * (kNw + 1)));
  std::vector<F3> p_bot(static_cast<size_t>((kNs + 1) * (kNw + 1)));
  for (int is = 0; is <= kNs; ++is) {
    const float s = static_cast<float>(is) / static_cast<float>(kNs);
    const float sin_s = std::sin(kPi * (0.06f + 0.88f * s));
    const float hw = 0.5f * width * (0.12f + 0.88f * std::pow(std::max(0.02f, sin_s), 0.72f));
    const float y_arch = 0.22f * length * std::sin(kPi * s) - arch_drop * s * s;
    for (int iw = 0; iw <= kNw; ++iw) {
      const float w = -1.0f + 2.0f * (static_cast<float>(iw) / static_cast<float>(kNw));
      const float y_vfold = 0.085f * width * w * w;
      const float ht = 0.5f * std::max(0.0025f, thickness * (0.65f + 0.35f * (1.0f - w * w)));
      const F3 base = add3(stem_tip, add3(mul3(fwd, s * length),
                                          add3(mul3(side, w * hw), mul3(up, y_arch + y_vfold))));
      const size_t idx = static_cast<size_t>(is * (kNw + 1) + iw);
      p_top[idx] = add3(base, mul3(up, ht));
      p_bot[idx] = sub3(base, mul3(up, ht));
    }
  }
  emit_two_sided_grid_shell(*this, kNw + 1, kNs + 1, p_top, p_bot, mat_id, u_tag, ao,
                            static_cast<uint8_t>(ao > 16u ? ao - 16u : ao), false);
}

// ============================================================================
// Framed Minimalist Wall Art & Sculpted Multi-Leaf Potted Monstera/Ficus Plant
// ============================================================================

void append_framed_wall_art_z(ApartmentMeshBuilder& mb, float x0, float x1, float y0, float y1,
                              float z_wall, bool faces_pos_z, float accent_u_tag) {
  const float dir = faces_pos_z ? 1.0f : -1.0f;
  const float zb = z_wall, zf = z_wall + dir * 0.026f;
  const float z_lo = std::min(zb, zf), z_hi = std::max(zb, zf);
  const float fw = 0.026f;
  // Thin Scandinavian oak gallery frame
  mb.add_box(x0, y0, z_lo, x1, y0 + fw, z_hi, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  mb.add_box(x0, y1 - fw, z_lo, x1, y1, z_hi, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  mb.add_box(x0, y0 + fw, z_lo, x0 + fw, y1 - fw, z_hi, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  mb.add_box(x1 - fw, y0 + fw, z_lo, x1, y1 - fw, z_hi, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  // Recessed archival off-white mat canvas
  const float zc0 = faces_pos_z ? (zb + 0.004f) : (zb - 0.016f);
  const float zc1 = faces_pos_z ? (zb + 0.016f) : (zb - 0.004f);
  mb.add_box(x0 + fw, y0 + fw, zc0, x1 - fw, y1 - fw, zc1, apartment_mat::kWallPlasterFine, 0.92f, 240u);
  // Minimalist Nordic organic geometric relief shapes on canvas
  const float cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1);
  const float w = x1 - x0 - 2.0f * fw, h = y1 - y0 - 2.0f * fw;
  const float za0 = faces_pos_z ? zc1 : (zc0 - 0.004f);
  const float za1 = faces_pos_z ? (zc1 + 0.004f) : zc0;
  mb.add_box(cx - 0.30f * w, cy - 0.28f * h, za0, cx + 0.14f * w, cy + 0.16f * h, za1,
             apartment_mat::kLinenFabric, accent_u_tag, 236u);
  mb.add_box(cx - 0.06f * w, cy - 0.04f * h, za0, cx + 0.32f * w, cy + 0.30f * h, za1,
             apartment_mat::kTerracottaPot, 0.48f, 234u);
}

void append_framed_wall_art_x(ApartmentMeshBuilder& mb, float z0, float z1, float y0, float y1,
                              float x_wall, bool faces_pos_x, float accent_u_tag) {
  const float dir = faces_pos_x ? 1.0f : -1.0f;
  const float xb = x_wall, xf = x_wall + dir * 0.026f;
  const float x_lo = std::min(xb, xf), x_hi = std::max(xb, xf);
  const float fw = 0.026f;
  mb.add_box(x_lo, y0, z0, x_hi, y0 + fw, z1, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  mb.add_box(x_lo, y1 - fw, z0, x_hi, y1, z1, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  mb.add_box(x_lo, y0 + fw, z0, x_hi, y1 - fw, z0 + fw, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  mb.add_box(x_lo, y0 + fw, z1 - fw, x_hi, y1 - fw, z1, apartment_mat::kTurnedOakWood, 0.62f, 232u);
  const float xc0 = faces_pos_x ? (xb + 0.004f) : (xb - 0.016f);
  const float xc1 = faces_pos_x ? (xb + 0.016f) : (xb - 0.004f);
  mb.add_box(xc0, y0 + fw, z0 + fw, xc1, y1 - fw, z1 - fw, apartment_mat::kWallPlasterFine, 0.92f, 240u);
  const float cz = 0.5f * (z0 + z1), cy = 0.5f * (y0 + y1);
  const float w = z1 - z0 - 2.0f * fw, h = y1 - y0 - 2.0f * fw;
  const float xa0 = faces_pos_x ? xc1 : (xc0 - 0.004f);
  const float xa1 = faces_pos_x ? (xc1 + 0.004f) : xc0;
  mb.add_box(xa0, cy - 0.24f * h, cz - 0.28f * w, xa1, cy + 0.24f * h, cz + 0.16f * w,
             apartment_mat::kLinenFabric, accent_u_tag, 236u);
  mb.add_box(xa0, cy - 0.06f * h, cz + 0.02f * w, xa1, cy + 0.30f * h, cz + 0.30f * w,
             apartment_mat::kDarkAnodizedMetal, 0.35f, 232u);
}

void append_sculpted_potted_plant(ApartmentMeshBuilder& mb, float cx, float base_y, float cz,
                                  float scale, bool on_oak_stand, uint8_t pot_mat_id) {
  const float s = std::clamp(scale, 0.25f, 1.5f);
  float pot_y0 = base_y;
  if (on_oak_stand) {
    // Low 3-legged Scandinavian turned oak plant stand
    pot_y0 = base_y + 0.10f * s;
    for (int i = 0; i < 3; ++i) {
      const float th = kTwoPi * static_cast<float>(i) / 3.0f + 0.35f;
      const float c = std::cos(th), sn = std::sin(th);
      mb.add_tapered_tube_path({{cx + 0.19f * s * c, base_y, cz + 0.19f * s * sn},
                                {cx + 0.17f * s * c, base_y + 0.24f * s, cz + 0.17f * s * sn}},
                               {0.013f * s, 0.016f * s}, 10, apartment_mat::kTurnedOakWood, 0.60f, 224u);
      mb.add_tube_path({{cx, pot_y0 - 0.01f * s, cz}, {cx + 0.175f * s * c, pot_y0 - 0.01f * s, cz + 0.175f * s * sn}},
                       0.012f * s, 8, apartment_mat::kTurnedOakWood, 0.58f, 224u);
    }
  }

  // Tapered ribbed ceramic / terracotta planter (hollow top rim + potting soil disc)
  const float ph = 0.34f * s;
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{pot_y0, 0.0f, 0.0f}, {pot_y0, 0.125f * s, 0.125f * s}, {pot_y0 + 0.10f * s, 0.155f * s, 0.155f * s},
       {pot_y0 + 0.22f * s, 0.176f * s, 0.176f * s}, {pot_y0 + ph, 0.184f * s, 0.184f * s},
       {pot_y0 + ph, 0.164f * s, 0.164f * s}, {pot_y0 + ph - 0.05f * s, 0.155f * s, 0.155f * s},
       {pot_y0 + ph - 0.05f * s, 0.0f, 0.0f}},
      22, pot_mat_id, 0.55f, 236u);
  const float soil_y = pot_y0 + ph - 0.038f * s;
  mb.add_vertical_frustum(cx, cz, soil_y - 0.012f * s, soil_y, 0.154f * s, 0.150f * s, 16,
                          apartment_mat::kDarkAnodizedMetal, 0.22f, 206u);

  // Curved woody stems radiating outward with real sculpted 3D botanical leaves (NEVER spheres!)
  struct StemSpec { float az, reach, height, leaf_len, leaf_w, droop, u_tone; };
  const std::array<StemSpec, 12> stems{{
      {0.18f, 0.22f, 0.78f, 0.26f, 0.19f, 0.11f, 0.45f},
      {0.72f, 0.26f, 0.66f, 0.25f, 0.18f, 0.12f, 0.62f},
      {1.28f, 0.20f, 0.86f, 0.27f, 0.20f, 0.10f, 0.52f},
      {1.85f, 0.28f, 0.58f, 0.24f, 0.17f, 0.13f, 0.70f},
      {2.42f, 0.23f, 0.74f, 0.26f, 0.18f, 0.11f, 0.40f},
      {3.02f, 0.18f, 0.90f, 0.25f, 0.18f, 0.09f, 0.58f},
      {3.60f, 0.25f, 0.62f, 0.23f, 0.17f, 0.12f, 0.66f},
      {4.18f, 0.21f, 0.80f, 0.26f, 0.19f, 0.10f, 0.48f},
      {4.76f, 0.27f, 0.52f, 0.22f, 0.16f, 0.12f, 0.74f},
      {5.34f, 0.20f, 0.72f, 0.24f, 0.18f, 0.11f, 0.55f},
      {5.85f, 0.15f, 0.95f, 0.23f, 0.17f, 0.08f, 0.64f},
      {0.98f, 0.12f, 0.46f, 0.20f, 0.15f, 0.10f, 0.36f},
  }};
  const int leaf_count = (s < 0.5f) ? 7 : 12;
  for (int i = 0; i < leaf_count; ++i) {
    const auto& st = stems[static_cast<size_t>(i)];
    const float ca = std::cos(st.az), sa = std::sin(st.az);
    const F3 p0{cx + 0.03f * s * ca, soil_y - 0.004f * s, cz + 0.03f * s * sa};
    const F3 p1{cx + 0.09f * s * ca, soil_y + 0.42f * st.height * s, cz + 0.09f * s * sa};
    const F3 p2{cx + st.reach * s * ca, soil_y + st.height * s, cz + st.reach * s * sa};
    mb.add_tapered_tube_path({p0, p1, p2}, {0.011f * s, 0.008f * s, 0.005f * s}, 8,
                             apartment_mat::kTurnedOakWood, 0.22f, 220u);
    const F3 ldir = norm3({ca * 0.90f, 0.28f - 0.18f * static_cast<float>(i % 3) * 0.5f, sa * 0.90f});
    mb.add_sculpted_botanical_leaf(p2, ldir, {0.0f, 1.0f, 0.0f},
                                   st.leaf_len * s, st.leaf_w * s, st.droop * s,
                                   0.005f * s, apartment_mat::kBotanicalLeaf, st.u_tone, 238u);
  }
}

// ============================================================================
// Group 1 Detail Builder: Scandinavian Living & Gymnastics Studio
// ============================================================================

void append_living_studio_furniture_details(ApartmentMeshBuilder& mb) {
  const float fy = kApartmentFloorSurfaceY;

  // 1. Woven living-room area rug beneath lounge zone (flat 10 mm beveled pad, walkable)
  using namespace apartment_mat;
  mb.add_rounded_box(0.32f, fy, 0.92f, 2.34f, fy + 0.010f, 3.38f, 0.05f, 0.003f, 3, kWovenRugTowel, 0.48f, 236u);
  mb.add_box(0.36f, fy, 0.90f, 2.30f, fy + 0.006f, 0.92f, kWovenRugTowel, 0.72f, 230u);
  mb.add_box(0.36f, fy, 3.38f, 2.30f, fy + 0.006f, 3.40f, kWovenRugTowel, 0.72f, 230u);

  // 2. Architectural Scandinavian 3-seat linen sofa along West wall (x = 0.18..1.04, z = 1.15..3.15, seat y = 0.44 m)
  add_splayed_oak_legs(mb, 0.19f, 1.02f, 1.17f, 3.13f, fy + 0.010f, fy + 0.15f, 0.05f, 0.025f, 0.016f, 0.024f, kTurnedOakWood, 0.58f);
  mb.add_rounded_box(0.18f, fy + 0.14f, 1.16f, 1.03f, 0.255f, 3.14f, 0.022f, 0.009f, 3, kTurnedOakWood, 0.62f, 228u);
  mb.add_rounded_box(0.17f, 0.245f, 1.15f, 0.33f, 0.745f, 3.15f, 0.024f, 0.012f, 3, kLinenFabric, 0.44f, 234u);
  mb.add_rounded_box(0.17f, 0.245f, 1.15f, 1.03f, 0.605f, 1.31f, 0.024f, 0.012f, 3, kLinenFabric, 0.45f, 236u);
  mb.add_rounded_box(0.17f, 0.245f, 2.99f, 1.03f, 0.605f, 3.15f, 0.024f, 0.012f, 3, kLinenFabric, 0.45f, 236u);
  for (int i = 0; i < 3; ++i) {
    const float cz = 1.592f + static_cast<float>(i) * 0.558f;
    add_tailored_cushion(mb, {0.690f, 0.345f, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                         0.348f, 0.088f, 0.268f, 0.028f, 0.020f, 0.011f, 3, kLinenFabric, 0.48f, 240u);
    add_reclined_pillow(mb, {0.425f, 0.620f, cz}, 0.266f, 0.068f, 0.195f, 0.0f, 0.19f, 0.028f, 0.020f, 0.014f, kLinenFabric, 0.50f, 240u);
  }
  add_reclined_pillow(mb, {0.58f, 0.565f, 1.49f}, 0.185f, 0.044f, 0.165f, 0.52f, 0.26f, 0.024f, 0.018f, 0.016f, kLinenFabric, 0.65f, 238u);
  add_reclined_pillow(mb, {0.57f, 0.565f, 2.79f}, 0.185f, 0.044f, 0.165f, -0.55f, 0.26f, 0.024f, 0.018f, 0.016f, kLinenFabric, 0.24f, 238u);
  add_reclined_pillow(mb, {0.63f, 0.520f, 2.52f}, 0.165f, 0.036f, 0.115f, -0.28f, 0.30f, 0.020f, 0.015f, 0.012f, kLinenFabric, 0.65f, 238u);
  // Neatly draped folded linen throw blanket wrapping smoothly over the south armrest
  add_draped_cloth_shell(mb, 8, 16, [](float u, float v) -> std::pair<F3, float> {
    const float x = 0.48f + 0.42f * u;
    const float wave = 0.005f * std::sin(u * 3.0f * kPi) * std::sin(v * kPi);
    float y = 0.618f, z = 3.07f;
    if (v < 0.25f) {
      const float s = v / 0.25f;
      z = 2.978f + 0.014f * s * s;
      y = 0.455f + 0.162f * s;
    } else if (v <= 0.56f) {
      const float s = (v - 0.25f) / 0.31f;
      z = 2.992f + 0.164f * s;
      y = 0.617f + 0.014f * std::sin(s * kPi);
    } else {
      const float s = (v - 0.56f) / 0.44f;
      z = 3.156f + 0.020f * std::sin(std::min(1.0f, s * 1.4f) * kHalfPi) + wave;
      y = 0.617f - 0.330f * s;
    }
    return {{x, y + 0.003f * std::sin(u * 2.0f * kPi), z}, 0.010f};
  }, apartment_mat::kLinenFabric, 0.26f, 238u);

  // 3. Low oval Scandinavian oak coffee table (x = 1.66..2.06, z = 1.54..2.50, top y = 0.42 m)
  const float tcx = 1.86f, tcz = 2.02f;
  mb.add_elliptical_lathe_closed(
      tcx, tcz,
      {{0.382f, 0.0f, 0.0f}, {0.382f, 0.184f, 0.452f}, {0.394f, 0.200f, 0.474f},
       {0.410f, 0.200f, 0.474f}, {0.420f, 0.188f, 0.460f}, {0.420f, 0.0f, 0.0f}},
      28, apartment_mat::kTurnedOakWood, 0.66f, 240u);
  mb.add_elliptical_lathe_closed(
      tcx, tcz,
      {{0.155f, 0.0f, 0.0f}, {0.155f, 0.135f, 0.355f}, {0.175f, 0.138f, 0.360f}, {0.175f, 0.0f, 0.0f}},
      22, apartment_mat::kTurnedOakWood, 0.58f, 226u);
  add_splayed_oak_legs(mb, 1.68f, 2.04f, 1.60f, 2.44f, fy + 0.010f, 0.388f, 0.045f, 0.024f,
                       0.013f, 0.020f, apartment_mat::kTurnedOakWood, 0.60f);
  // Tabletop architecture art books, glazed ceramic tea cup + saucer & sculptural vase with botanical sprigs
  mb.add_rounded_box(1.74f, 0.420f, 1.72f, 1.98f, 0.444f, 2.02f, 0.008f, 0.003f, 2, kWallPlasterFine, 0.88f, 240u);
  mb.add_rounded_box(1.76f, 0.444f, 1.75f, 1.96f, 0.464f, 1.99f, 0.008f, 0.003f, 2, kDarkAnodizedMetal, 0.38f, 236u);
  add_ceramic_teacup(mb, 1.85f, 0.420f, 1.635f, 0.65f);
  mb.add_elliptical_lathe_closed(1.86f, 2.24f, {{0.420f, 0.0f, 0.0f}, {0.420f, 0.048f, 0.048f}, {0.495f, 0.068f, 0.068f},
      {0.575f, 0.032f, 0.032f}, {0.610f, 0.036f, 0.036f}, {0.610f, 0.028f, 0.028f}, {0.440f, 0.030f, 0.030f}, {0.440f, 0.0f, 0.0f}},
      20, kGlazedPorcelain, 0.78f, 244u);
  for (int b = 0; b < 3; ++b) {
    const float az = 0.6f + static_cast<float>(b) * 2.1f;
    const F3 tip{1.86f + 0.07f * std::cos(az), 0.74f + 0.04f * static_cast<float>(b), 2.24f + 0.07f * std::sin(az)};
    mb.add_tapered_tube_path({{1.86f, 0.56f, 2.24f}, tip}, {0.004f, 0.0025f}, 6, kTurnedOakWood, 0.38f, 230u);
    mb.add_sculpted_botanical_leaf(tip, {std::cos(az), 0.35f, std::sin(az)}, {0.0f, 1.0f, 0.0f}, 0.095f, 0.062f, 0.035f, 0.0035f, kBotanicalLeaf, 0.55f, 240u);
  }

  // 4. Scandinavian Oak Media Console + Slim OLED TV facing Sofa (-X) at x = 6.60..7.00, z = 1.55..2.75
  add_splayed_oak_legs(mb, 6.62f, 6.98f, 1.57f, 2.73f, fy, 0.14f, 0.045f, 0.018f, 0.014f, 0.022f, kTurnedOakWood, 0.58f);
  mb.add_rounded_box(6.61f, 0.135f, 1.56f, 6.99f, 0.485f, 2.74f, 0.022f, 0.010f, 3, kTurnedOakWood, 0.64f, 236u);
  for (int s = 0; s < 14; ++s) {
    const float sz = 1.62f + static_cast<float>(s) * 0.080f;
    mb.add_box(6.602f, 0.165f, sz, 6.614f, 0.455f, sz + 0.036f, kTurnedOakWood, 0.54f, 228u);
    mb.add_box(6.986f, 0.165f, sz, 6.998f, 0.455f, sz + 0.036f, kTurnedOakWood, 0.56f, 228u);
  }
  mb.add_rounded_box(6.72f, 0.485f, 1.94f, 6.90f, 0.502f, 2.36f, 0.015f, 0.004f, 2, kDarkAnodizedMetal, 0.35f, 232u);
  mb.add_box(6.78f, 0.502f, 2.11f, 6.84f, 0.62f, 2.19f, kDarkAnodizedMetal, 0.35f, 230u);
  mb.add_rounded_box(6.786f, 0.56f, 1.60f, 6.820f, 1.19f, 2.70f, 0.010f, 0.004f, 2, kDarkAnodizedMetal, 0.88f, 236u);
  mb.add_box(6.779f, 0.56f, 1.60f, 6.786f, 0.576f, 2.70f, kDarkAnodizedMetal, 0.28f, 238u);
  mb.add_box(6.779f, 1.174f, 1.60f, 6.786f, 1.19f, 2.70f, kDarkAnodizedMetal, 0.28f, 238u);
  mb.add_box(6.779f, 0.576f, 1.60f, 6.786f, 1.174f, 1.616f, kDarkAnodizedMetal, 0.28f, 238u);
  mb.add_box(6.779f, 0.576f, 2.684f, 6.786f, 1.174f, 2.70f, kDarkAnodizedMetal, 0.28f, 238u);
  mb.add_rounded_box(6.64f, 0.485f, 1.84f, 6.71f, 0.540f, 2.46f, 0.016f, 0.006f, 3, kDarkAnodizedMetal, 0.32f, 232u);
  mb.add_elliptical_lathe_closed(6.79f, 2.61f, {{0.485f, 0.0f, 0.0f}, {0.485f, 0.042f, 0.042f}, {0.535f, 0.068f, 0.068f},
      {0.535f, 0.060f, 0.060f}, {0.495f, 0.036f, 0.036f}, {0.495f, 0.0f, 0.0f}}, 16, kGlazedPorcelain, 0.80f, 242u);

  // 5. Slender Scandinavian Work Desk, Laptop, Articulated Desk Lamp & Curved Chair (x = 0.88..2.06, z = 3.80..4.42)
  mb.add_rounded_box(0.88f, 0.705f, 3.80f, 2.06f, 0.742f, 4.42f, 0.022f, 0.009f, 3, kTurnedOakWood, 0.66f, 240u);
  mb.add_tapered_tube_path({{0.93f, fy, 3.85f}, {0.95f, 0.71f, 3.90f}}, {0.016f, 0.022f}, 10, kTurnedOakWood, 0.58f, 224u);
  mb.add_tapered_tube_path({{0.93f, fy, 4.37f}, {0.95f, 0.71f, 4.32f}}, {0.016f, 0.022f}, 10, kTurnedOakWood, 0.58f, 224u);
  mb.add_tube_path({{0.94f, 0.24f, 3.87f}, {0.94f, 0.24f, 4.35f}}, 0.012f, 8, kTurnedOakWood, 0.56f, 222u);
  mb.add_rounded_box(1.68f, fy + 0.06f, 3.84f, 2.04f, 0.705f, 4.40f, 0.014f, 0.006f, 2, kWhiteCabinet, 0.90f, 236u);
  for (float lx : {1.72f, 2.00f}) {
    for (float lz : {3.88f, 4.36f}) mb.add_vertical_frustum(lx, lz, fy, fy + 0.065f, 0.014f, 0.017f, 8, kTurnedOakWood, 0.56f, 218u);
  }
  for (float py : {0.22f, 0.42f, 0.60f}) mb.add_box(1.80f, py, 3.825f, 1.92f, py + 0.014f, 3.842f, kBrushedChromeBrass, 0.24f, 240u);
  mb.add_rounded_box(1.28f, 0.742f, 3.98f, 1.62f, 0.756f, 4.22f, 0.010f, 0.003f, 2, kBrushedChromeBrass, 0.52f, 240u);
  const float la = 0.26f;
  mb.add_oriented_box({1.28f, 0.756f, 4.22f}, {1.0f, 0.0f, 0.0f}, {0.0f, std::cos(la), std::sin(la)},
                      {0.0f, -std::sin(la), std::cos(la)}, 0.0f, 0.0f, 0.0f, 0.34f, 0.22f, 0.009f, kDarkAnodizedMetal, 0.86f, 234u);
  mb.add_vertical_frustum(1.04f, 4.26f, 0.742f, 0.766f, 0.072f, 0.066f, 16, kDarkAnodizedMetal, 0.28f, 232u);
  mb.add_tube_path({{1.04f, 0.765f, 4.26f}, {1.00f, 0.99f, 4.30f}, {1.12f, 1.15f, 4.18f}}, 0.008f, 8, kDarkAnodizedMetal, 0.28f, 234u);
  mb.add_elliptical_lathe_closed(1.13f, 4.16f, {{1.06f, 0.0f, 0.0f}, {1.06f, 0.078f, 0.078f}, {1.13f, 0.055f, 0.055f},
      {1.16f, 0.024f, 0.024f}, {1.16f, 0.0f, 0.0f}}, 16, kWarmPracticalLamp, 0.56f, 254u);
  add_ceramic_mug(mb, 1.88f, 0.742f, 4.26f, 0.82f, 0.8f);
  mb.add_box(1.66f, 0.742f, 4.02f, 1.84f, 0.758f, 4.22f, kLinenFabric, 0.45f, 238u);

  // Curved-shell ergonomic Scandinavian office chair (seat top y = 0.46 m)
  mb.add_vertical_frustum(1.47f, 3.52f, fy + 0.055f, 0.415f, 0.026f, 0.026f, 12,
                          apartment_mat::kBrushedChromeBrass, 0.76f, 232u);
  for (int leg = 0; leg < 5; ++leg) {
    const float th = kTwoPi * static_cast<float>(leg) / 5.0f;
    const float ex = 1.47f + 0.24f * std::cos(th), ez = 3.52f + 0.24f * std::sin(th);
    mb.add_tube_path({{1.47f, fy + 0.065f, 3.52f}, {ex, fy + 0.042f, ez}},
                     0.015f, 8, apartment_mat::kDarkAnodizedMetal, 0.28f, 224u);
    mb.add_vertical_frustum(ex, ez, fy, fy + 0.038f, 0.020f, 0.020f, 10,
                            apartment_mat::kDarkAnodizedMetal, 0.28f, 218u);
  }
  mb.add_plump_cushion({1.47f, 0.435f, 3.52f}, 0.225f, 0.030f, 0.220f, 0.0f, 0.0f,
                       3.2f, 2.4f, 0.06f, 7, 16, apartment_mat::kLinenFabric, 0.42f, 238u);
  mb.add_plump_cushion({1.47f, 0.72f, 3.32f}, 0.215f, 0.245f, 0.038f, 0.0f, -0.08f,
                       3.0f, 2.4f, 0.05f, 7, 16, apartment_mat::kLinenFabric, 0.42f, 238u);

  // 6. Full-length gym studio silvered wall mirror (`kSilveredMirror = 245`, strictly -Z normal, zero overlap!)
  mb.add_box(2.28f, 0.14f, 4.394f, 3.92f, 2.10f, 4.438f, apartment_mat::kTurnedOakWood, 0.54f, 234u);
  mb.add_box(2.28f, 0.14f, 4.372f, 3.92f, 0.188f, 4.394f, apartment_mat::kTurnedOakWood, 0.58f, 236u);
  mb.add_box(2.28f, 2.052f, 4.372f, 3.92f, 2.10f, 4.394f, apartment_mat::kTurnedOakWood, 0.58f, 236u);
  mb.add_box(2.28f, 0.188f, 4.372f, 2.328f, 2.052f, 4.394f, apartment_mat::kTurnedOakWood, 0.58f, 236u);
  mb.add_box(3.872f, 0.188f, 4.372f, 3.92f, 2.052f, 4.394f, apartment_mat::kTurnedOakWood, 0.58f, 236u);
  mb.add_box(2.330f, 0.190f, 4.378f, 3.870f, 2.050f, 4.388f, apartment_mat::kSilveredMirror, 0.50f, 252u);
  mb.add_tube_path({{2.32f, 1.02f, 4.31f}, {3.88f, 1.02f, 4.31f}}, 0.022f, 14,
                   apartment_mat::kTurnedOakWood, 0.76f, 240u);
  for (float bx : {2.46f, 3.10f, 3.74f}) {
    mb.add_tube_path({{bx, 1.02f, 4.435f}, {bx, 1.02f, 4.31f}}, 0.011f, 8,
                     apartment_mat::kBrushedChromeBrass, 0.24f, 236u);
    mb.add_vertical_frustum(bx, 4.43f, 0.985f, 1.055f, 0.022f, 0.022f, 10,
                            apartment_mat::kBrushedChromeBrass, 0.24f, 236u);
  }

  // 7. Overhead pull-up bar anchored cleanly into solid wall header ABOVE North window (zero glass penetration!)
  mb.add_tube_path({{3.80f, 2.24f, 0.48f}, {4.90f, 2.24f, 0.48f}}, 0.016f, 12,
                   apartment_mat::kDarkAnodizedMetal, 0.28f, 234u);
  for (float px : {3.90f, 4.80f}) {
    mb.add_tube_path({{px, 2.56f, 0.145f}, {px, 2.56f, 0.48f}, {px, 2.24f, 0.48f}},
                     0.016f, 8, apartment_mat::kDarkAnodizedMetal, 0.28f, 230u);
    mb.add_box(px - 0.035f, 2.49f, 0.140f, px + 0.035f, 2.63f, 0.160f,
               apartment_mat::kDarkAnodizedMetal, 0.28f, 228u);
  }

  // 8. Neatly rolled slate-blue yoga mat cylinder with charcoal carry straps (0.96 m clear of crash mat!)
  mb.add_elliptical_lathe_closed(
      5.32f, 4.26f,
      {{fy, 0.0f, 0.0f}, {fy, 0.068f, 0.068f}, {fy + 0.640f, 0.068f, 0.068f},
       {fy + 0.640f, 0.026f, 0.026f}, {fy + 0.560f, 0.022f, 0.022f}, {fy + 0.560f, 0.0f, 0.0f}},
      24, apartment_mat::kPebbledGymVinyl, 0.18f, 240u);
  for (float sy : {fy + 0.15f, fy + 0.49f}) {
    mb.add_oval_ring_oriented({5.32f, sy, 4.26f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                              0.0f, -0.011f, 0.011f, 0.072f, 0.072f, 0.066f, 0.066f, 22,
                              apartment_mat::kDarkAnodizedMetal, 0.28f);
  }
  mb.add_tube_path({{5.32f, fy + 0.15f, 4.188f}, {5.32f, fy + 0.32f, 4.172f}, {5.32f, fy + 0.49f, 4.188f}},
                   0.0055f, 8, apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);

  // 9. Sculpted Scandinavian Floor Lamp (0.44, 0.72) & Sculpted Multi-Leaf Monstera Plant (0.44, 4.10)
  mb.add_vertical_frustum(0.44f, 0.72f, fy, fy + 0.038f, 0.155f, 0.140f, 18,
                          apartment_mat::kDarkAnodizedMetal, 0.28f, 230u);
  mb.add_vertical_frustum(0.44f, 0.72f, fy + 0.038f, 1.54f, 0.013f, 0.011f, 12,
                          apartment_mat::kBrushedChromeBrass, 0.24f, 240u);
  mb.add_elliptical_lathe_closed(
      0.44f, 0.72f,
      {{1.46f, 0.0f, 0.0f}, {1.46f, 0.195f, 0.195f}, {1.61f, 0.162f, 0.162f}, {1.76f, 0.130f, 0.130f},
       {1.76f, 0.118f, 0.118f}, {1.61f, 0.150f, 0.150f}, {1.478f, 0.180f, 0.180f}, {1.478f, 0.0f, 0.0f}},
      22, apartment_mat::kWarmPracticalLamp, 0.55f, 255u);

  append_sculpted_potted_plant(mb, 0.44f, fy, 4.10f, 1.0f, true, apartment_mat::kTerracottaPot);

  // 10. Minimalist Nordic framed wall art above desk & on North-West solid wall
  append_framed_wall_art_z(mb, 1.02f, 1.48f, 1.38f, 1.98f, 4.438f, false, 0.42f);
  append_framed_wall_art_z(mb, 1.56f, 2.02f, 1.38f, 1.98f, 4.438f, false, 0.66f);
  append_framed_wall_art_x(mb, 0.24f, 0.72f, 1.35f, 2.05f, 0.142f, true, 0.54f);
}

// ============================================================================
// Group 2 Detail Builder: Scandinavian Kitchenette & Dining Area
// ============================================================================

void append_kitchen_and_dining_details(ApartmentMeshBuilder& mb) {
  const float fy = kApartmentFloorSurfaceY, cy = kKitchenCounterHeightM, ty = 0.75f;

  // 1. Tall brushed-stainless refrigerator with beveled doors, handles & dispenser niche
  mb.add_rounded_box(6.74f, fy, 0.16f, 7.46f, 1.98f, 0.80f, 0.018f, 0.008f, 3,
                     apartment_mat::kBrushedChromeBrass, 0.45f, 236u);
  mb.add_rounded_box(6.75f, 0.72f, 0.80f, 7.45f, 1.96f, 0.845f, 0.014f, 0.006f, 2,
                     apartment_mat::kBrushedChromeBrass, 0.52f, 240u);
  mb.add_rounded_box(6.75f, fy + 0.04f, 0.80f, 7.45f, 0.70f, 0.845f, 0.014f, 0.006f, 2,
                     apartment_mat::kBrushedChromeBrass, 0.52f, 238u);
  // Water dispenser recess & brushed tubular handles
  mb.add_box(6.98f, 1.18f, 0.836f, 7.22f, 1.46f, 0.850f, apartment_mat::kDarkAnodizedMetal, 0.25f, 224u);
  mb.add_tube_path({{6.80f, 1.02f, 0.845f}, {6.80f, 1.02f, 0.875f},
                    {6.80f, 1.54f, 0.875f}, {6.80f, 1.54f, 0.845f}},
                   0.010f, 10, apartment_mat::kBrushedChromeBrass, 0.65f, 242u);
  mb.add_tube_path({{6.80f, 0.34f, 0.845f}, {6.80f, 0.34f, 0.875f},
                    {6.80f, 0.62f, 0.875f}, {6.80f, 0.62f, 0.845f}},
                   0.010f, 10, apartment_mat::kBrushedChromeBrass, 0.65f, 240u);

  // 2. Handleless warm-white North lower cabinets, shadow-line finger pull & solid oak countertop
  mb.add_box(7.46f, fy, 0.16f, 9.84f, 0.09f, 0.71f, apartment_mat::kDarkAnodizedMetal, 0.28f, 212u);
  mb.add_box(7.46f, 0.09f, 0.16f, 7.85f, cy - 0.04f, 0.765f, apartment_mat::kWhiteCabinet, 0.92f, 236u);
  mb.add_box(7.85f, 0.09f, 0.16f, 8.45f, 0.72f, 0.765f, apartment_mat::kWhiteCabinet, 0.92f, 234u);
  mb.add_box(8.45f, 0.09f, 0.16f, 9.84f, cy - 0.04f, 0.765f, apartment_mat::kWhiteCabinet, 0.92f, 236u);
  // Recessed dark shadow-line finger-pull channel under counter + individual beveled cabinet doors
  mb.add_box(7.46f, cy - 0.068f, 0.750f, 9.84f, cy - 0.040f, 0.772f, apartment_mat::kDarkAnodizedMetal, 0.26f, 214u);
  for (float dx0 : {7.47f, 7.86f, 8.46f, 8.86f}) {
    const float dx1 = (dx0 < 7.80f) ? 7.84f : ((dx0 < 8.40f) ? 8.44f : ((dx0 < 8.80f) ? 8.84f : 9.21f));
    mb.add_rounded_box(dx0, 0.10f, 0.760f, dx1, cy - 0.072f, 0.778f, 0.006f, 0.003f, 2,
                       apartment_mat::kWhiteCabinet, 0.94f, 240u);
  }
  // Solid oak 0.62 m deep countertop flush against north backsplash around recessed stainless sink
  mb.add_rounded_box(7.46f, cy - 0.040f, 0.148f, 7.85f, cy, 0.78f, 0.008f, 0.004f, 2, apartment_mat::kTurnedOakWood, 0.66f, 240u);
  mb.add_rounded_box(8.45f, cy - 0.040f, 0.148f, 9.852f, cy, 0.78f, 0.008f, 0.004f, 2, apartment_mat::kTurnedOakWood, 0.66f, 240u);
  mb.add_box(7.85f, cy - 0.040f, 0.148f, 8.45f, cy, 0.26f, apartment_mat::kTurnedOakWood, 0.66f, 240u);
  mb.add_box(7.85f, cy - 0.040f, 0.68f, 8.45f, cy, 0.78f, apartment_mat::kTurnedOakWood, 0.66f, 240u);

  // Undermount stainless steel sink basin, drain & curved gooseneck chrome faucet
  const float st = 0.018f;
  mb.add_box(7.85f, 0.72f, 0.26f, 8.45f, 0.738f, 0.68f, apartment_mat::kBrushedChromeBrass, 0.48f, 226u);
  mb.add_box(7.85f, 0.738f, 0.26f, 7.85f + st, cy, 0.68f, apartment_mat::kBrushedChromeBrass, 0.50f, 232u);
  mb.add_box(8.45f - st, 0.738f, 0.26f, 8.45f, cy, 0.68f, apartment_mat::kBrushedChromeBrass, 0.50f, 232u);
  mb.add_box(7.85f + st, 0.738f, 0.26f, 8.45f - st, cy, 0.26f + st, apartment_mat::kBrushedChromeBrass, 0.50f, 232u);
  mb.add_box(7.85f + st, 0.738f, 0.68f - st, 8.45f - st, cy, 0.68f, apartment_mat::kBrushedChromeBrass, 0.50f, 232u);
  mb.add_vertical_frustum(8.15f, 0.47f, 0.738f, 0.746f, 0.044f, 0.044f, 16, apartment_mat::kDarkAnodizedMetal, 0.30f, 212u);
  mb.add_vertical_frustum(8.15f, 0.21f, cy, cy + 0.048f, 0.025f, 0.020f, 14, apartment_mat::kBrushedChromeBrass, 0.80f, 242u);
  mb.add_tapered_tube_path({{8.15f, cy + 0.04f, 0.21f}, {8.15f, cy + 0.22f, 0.21f}, {8.15f, cy + 0.32f, 0.26f},
                            {8.15f, cy + 0.34f, 0.34f}, {8.15f, cy + 0.30f, 0.40f}, {8.15f, cy + 0.24f, 0.42f}},
                           {0.012f, 0.011f, 0.011f, 0.011f, 0.011f, 0.014f}, 12,
                           apartment_mat::kBrushedChromeBrass, 0.80f, 246u);
  mb.add_tube_path({{8.18f, cy + 0.055f, 0.21f}, {8.25f, cy + 0.095f, 0.24f}}, 0.007f, 8,
                   apartment_mat::kBrushedChromeBrass, 0.80f, 242u);
  // Dish soap bottle beside sink
  mb.add_vertical_frustum(7.72f, 0.26f, cy, cy + 0.145f, 0.030f, 0.026f, 14, apartment_mat::kGlazedPorcelain, 0.42f, 238u);
  mb.add_tube_path({{7.72f, cy + 0.145f, 0.26f}, {7.72f, cy + 0.175f, 0.26f}, {7.72f, cy + 0.175f, 0.30f}},
                   0.0055f, 8, apartment_mat::kDarkAnodizedMetal, 0.30f, 236u);

  // 3. East countertop wing, built-in oven, 4-zone induction cooktop, stainless range hood & upper cabinets
  mb.add_box(9.28f, fy, 0.78f, 9.84f, 0.09f, 2.58f, apartment_mat::kDarkAnodizedMetal, 0.28f, 212u);
  mb.add_box(9.23f, 0.09f, 0.78f, 9.852f, cy - 0.04f, 2.58f, apartment_mat::kWhiteCabinet, 0.92f, 236u);
  mb.add_box(9.222f, cy - 0.068f, 0.78f, 9.242f, cy - 0.040f, 2.58f, apartment_mat::kDarkAnodizedMetal, 0.26f, 214u);
  mb.add_rounded_box(9.22f, cy - 0.040f, 0.78f, 9.852f, cy, 2.60f, 0.008f, 0.004f, 2, apartment_mat::kTurnedOakWood, 0.66f, 240u);
  // Lower cabinet door fronts on East wing (z = 0.80..1.72)
  for (float dz0 : {0.80f, 1.27f}) {
    mb.add_rounded_box(9.216f, 0.10f, dz0, 9.234f, cy - 0.072f, dz0 + 0.44f, 0.006f, 0.003f, 2,
                       apartment_mat::kWhiteCabinet, 0.94f, 240u);
  }
  // Built-in oven (z = 1.78..2.38, y = 0.16..0.78) with glass door, chrome handle & control dials
  mb.add_rounded_box(9.212f, 0.16f, 1.78f, 9.236f, 0.79f, 2.38f, 0.008f, 0.003f, 2,
                     apartment_mat::kDarkAnodizedMetal, 0.24f, 230u);
  mb.add_box(9.206f, 0.24f, 1.85f, 9.214f, 0.60f, 2.31f, apartment_mat::kClearArchGlass, 0.50f, 242u);
  mb.add_tube_path({{9.212f, 0.64f, 1.84f}, {9.176f, 0.64f, 1.84f},
                    {9.176f, 0.64f, 2.32f}, {9.212f, 0.64f, 2.32f}},
                   0.010f, 10, apartment_mat::kBrushedChromeBrass, 0.66f, 244u);
  for (float kz : {1.92f, 2.04f, 2.24f}) {
    mb.add_tube_path({{9.212f, 0.73f, kz}, {9.190f, 0.73f, kz}}, 0.014f, 10,
                     apartment_mat::kBrushedChromeBrass, 0.66f, 242u);
  }
  // Glossy obsidian 4-zone induction cooktop (`u >= 0.78` -> obsidian cooktop glass; z = 1.78..2.38!)
  mb.add_rounded_box(9.28f, cy, 1.78f, 9.78f, cy + 0.009f, 2.38f, 0.010f, 0.0025f, 2,
                     apartment_mat::kDarkAnodizedMetal, 0.88f, 234u);
  for (float bx : {9.42f, 9.65f}) {
    for (float bz : {1.94f, 2.22f}) {
      mb.add_oval_ring_oriented({bx, cy + 0.009f, bz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                0.0f, 0.0f, 0.0025f, 0.088f, 0.088f, 0.078f, 0.078f, 20,
                                apartment_mat::kBrushedChromeBrass, 0.55f);
    }
  }
  // Upper handleless white wall cabinets with recessed shadow-reveal seams & under-cabinet 2900K LED bars
  mb.add_box(8.86f, 1.530f, 0.148f, 9.852f, 2.30f, 0.464f, apartment_mat::kWhiteCabinet, 0.92f, 236u);
  mb.add_box(9.516f, 1.530f, 0.464f, 9.852f, 2.30f, 1.72f, apartment_mat::kWhiteCabinet, 0.92f, 236u);
  mb.add_box(8.862f, 1.520f, 0.456f, 9.500f, 1.534f, 0.474f, apartment_mat::kDarkAnodizedMetal, 0.26f, 214u);
  mb.add_box(9.506f, 1.520f, 0.480f, 9.524f, 1.534f, 1.718f, apartment_mat::kDarkAnodizedMetal, 0.26f, 214u);
  mb.add_box(9.174f, 1.534f, 0.462f, 9.186f, 2.296f, 0.472f, apartment_mat::kDarkAnodizedMetal, 0.26f, 216u);
  for (float ux0 : {8.862f, 9.186f}) {
    mb.add_rounded_box(ux0, 1.534f, 0.464f, (ux0 < 9.0f) ? 9.174f : 9.498f, 2.298f, 0.482f, 0.005f, 0.0025f, 2,
                       apartment_mat::kWhiteCabinet, 0.94f, 240u);
  }
  for (float uz0 : {0.482f, 0.901f, 1.316f}) {
    const float uz1 = (uz0 < 0.70f) ? 0.889f : ((uz0 < 1.10f) ? 1.304f : 1.718f);
    if (uz0 > 0.60f) mb.add_box(9.508f, 1.534f, uz0 - 0.012f, 9.518f, 2.296f, uz0, apartment_mat::kDarkAnodizedMetal, 0.26f, 216u);
    mb.add_rounded_box(9.498f, 1.534f, uz0, 9.516f, 2.298f, uz1, 0.005f, 0.0025f, 2, apartment_mat::kWhiteCabinet, 0.94f, 240u);
  }
  mb.add_box(8.90f, 1.504f, 0.24f, 9.78f, 1.520f, 0.29f, apartment_mat::kWarmPracticalLamp, 0.90f, 255u);
  mb.add_box(9.68f, 1.504f, 0.50f, 9.73f, 1.520f, 1.70f, apartment_mat::kWarmPracticalLamp, 0.90f, 255u);
  // Sculpted stainless range hood with shadow-reveal flue collars, obsidian control panel & grease baffle trim
  mb.add_rounded_box(9.290f, 1.544f, 1.755f, 9.850f, 1.618f, 2.405f, 0.008f, 0.0035f, 2, apartment_mat::kBrushedChromeBrass, 0.56f, 240u);
  mb.add_box(9.284f, 1.565f, 1.92f, 9.292f, 1.594f, 2.24f, apartment_mat::kDarkAnodizedMetal, 0.84f, 236u);
  mb.add_box(9.555f, 1.618f, 1.935f, 9.850f, 1.630f, 2.225f, apartment_mat::kDarkAnodizedMetal, 0.26f, 224u);
  mb.add_box(9.560f, 1.630f, 1.940f, 9.850f, kApartmentInteriorCeilingY - 0.014f, 2.220f, apartment_mat::kBrushedChromeBrass, 0.52f, 238u);
  mb.add_box(9.555f, kApartmentInteriorCeilingY - 0.014f, 1.935f, 9.850f, kApartmentInteriorCeilingY, 2.225f, apartment_mat::kDarkAnodizedMetal, 0.26f, 222u);
  mb.add_box(9.38f, 1.534f, 1.82f, 9.54f, 1.544f, 2.34f, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(9.40f, 1.528f, 1.85f, 9.52f, 1.534f, 2.31f, apartment_mat::kWarmPracticalLamp, 0.90f, 255u);
  // Subtle ceramic culinary herb pot on the sunlit oak kitchen windowsill (x=8.58, y=1.060, z=0.154)
  mb.add_elliptical_lathe_closed(
      8.58f, 0.154f, {{1.060f, 0.0f, 0.0f}, {1.060f, 0.024f, 0.024f}, {1.132f, 0.032f, 0.032f},
                      {1.132f, 0.027f, 0.027f}, {1.120f, 0.026f, 0.026f}, {1.120f, 0.0f, 0.0f}},
      16, apartment_mat::kGlazedPorcelain, 0.86f, 244u);
  for (int h = 0; h < 6; ++h) {
    const float az = -0.35f + static_cast<float>(h) * 0.72f;
    const F3 tip{8.58f + 0.022f * std::cos(az), 1.158f + 0.012f * static_cast<float>(h % 3), 0.154f + 0.018f * std::sin(az)};
    mb.add_tapered_tube_path({{8.58f, 1.120f, 0.154f}, tip}, {0.003f, 0.0018f}, 6, apartment_mat::kTurnedOakWood, 0.32f, 228u);
    mb.add_sculpted_botanical_leaf(tip, {std::cos(az) * 0.85f, 0.42f, std::max(-0.20f, std::sin(az) * 0.85f)}, {0.0f, 1.0f, 0.0f},
                                   0.056f, 0.036f, 0.016f, 0.003f, apartment_mat::kBotanicalLeaf, 0.48f + 0.06f * static_cast<float>(h % 3), 240u);
  }

  // 4. Countertop lifestyle props: Espresso machine, porcelain mugs, cutting board, fruit bowl & carafe
  // Espresso machine (x = 9.48..9.78, z = 0.88..1.16)
  mb.add_rounded_box(9.52f, cy, 0.88f, 9.78f, cy + 0.30f, 1.14f, 0.014f, 0.006f, 2,
                     apartment_mat::kBrushedChromeBrass, 0.58f, 240u);
  mb.add_box(9.42f, cy, 0.90f, 9.52f, cy + 0.032f, 1.12f, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(9.44f, cy + 0.17f, 0.92f, 9.52f, cy + 0.29f, 1.10f, apartment_mat::kBrushedChromeBrass, 0.62f, 242u);
  mb.add_tube_path({{9.47f, cy + 0.16f, 1.01f}, {9.36f, cy + 0.16f, 1.01f}}, 0.010f, 8,
                   apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);
  add_ceramic_mug(mb, 9.46f, cy + 0.032f, 1.01f, 0.84f, -0.5f);
  add_ceramic_mug(mb, 9.44f, cy, 1.24f, 0.72f, 0.4f);

  // Oak paddle cutting board (x = 8.64..9.04, z = 0.34..0.64)
  mb.add_rounded_box(8.64f, cy, 0.34f, 8.98f, cy + 0.022f, 0.62f, 0.022f, 0.005f, 3,
                     apartment_mat::kTurnedOakWood, 0.58f, 238u);
  mb.add_rounded_box(8.96f, cy, 0.45f, 9.08f, cy + 0.020f, 0.51f, 0.012f, 0.004f, 2,
                     apartment_mat::kTurnedOakWood, 0.58f, 236u);

  // Glazed porcelain fruit bowl with sculpted apples/citrus at corner (9.54, 0.50)
  mb.add_elliptical_lathe_closed(
      9.54f, 0.50f,
      {{cy, 0.0f, 0.0f}, {cy, 0.068f, 0.068f}, {cy + 0.048f, 0.132f, 0.132f},
       {cy + 0.088f, 0.148f, 0.148f}, {cy + 0.088f, 0.136f, 0.136f},
       {cy + 0.018f, 0.064f, 0.064f}, {cy + 0.018f, 0.0f, 0.0f}},
      22, apartment_mat::kGlazedPorcelain, 0.86f, 244u);
  mb.add_ellipsoid({9.50f, cy + 0.068f, 0.47f}, 0.036f, 0.034f, 0.036f, 8, 14, apartment_mat::kTerracottaPot, 0.62f, 240u);
  mb.add_ellipsoid({9.58f, cy + 0.066f, 0.52f}, 0.034f, 0.036f, 0.034f, 8, 14, apartment_mat::kBotanicalLeaf, 0.68f, 240u);
  mb.add_ellipsoid({9.53f, cy + 0.072f, 0.55f}, 0.032f, 0.032f, 0.032f, 8, 14, apartment_mat::kTerracottaPot, 0.48f, 240u);

  // Clear architectural glass water pitcher near WaterGlass (9.48, 1.38)
  mb.add_elliptical_lathe_closed(
      9.52f, 1.36f,
      {{cy, 0.0f, 0.0f}, {cy, 0.058f, 0.058f}, {cy + 0.11f, 0.064f, 0.064f}, {cy + 0.20f, 0.046f, 0.046f},
       {cy + 0.23f, 0.052f, 0.052f}, {cy + 0.23f, 0.047f, 0.047f}, {cy + 0.012f, 0.052f, 0.052f}, {cy + 0.012f, 0.0f, 0.0f}},
      20, apartment_mat::kClearArchGlass, 0.50f, 248u);
  mb.add_tube_path({{9.465f, cy + 0.19f, 1.36f}, {9.425f, cy + 0.16f, 1.36f},
                    {9.425f, cy + 0.08f, 1.36f}, {9.465f, cy + 0.055f, 1.36f}},
                   0.007f, 8, apartment_mat::kClearArchGlass, 0.50f, 244u);

  // 5. Scandinavian Oak Dining Table (x = 8.45..9.60, z = 3.25..4.05, top y = 0.75 m) + 2 curved chairs
  mb.add_rounded_box(8.45f, 0.712f, 3.25f, 9.60f, ty, 4.05f, 0.036f, 0.010f, 4,
                     apartment_mat::kTurnedOakWood, 0.66f, 240u);
  mb.add_box(8.56f, 0.665f, 3.35f, 9.49f, 0.712f, 3.95f, apartment_mat::kTurnedOakWood, 0.58f, 226u);
  add_splayed_oak_legs(mb, 8.48f, 9.57f, 3.28f, 4.02f, fy, 0.712f, 0.06f, 0.032f,
                       0.017f, 0.026f, apartment_mat::kTurnedOakWood, 0.62f);

  // Two contoured curved-back Scandinavian dining chairs (cleanly framed north seat + tucked south seat)
  add_scandinavian_chair(mb, 9.16f, 3.12f, -0.10f, fy);
  add_scandinavian_chair(mb, 9.02f, 4.04f, kPi, fy);

  // Scandinavian morning breakfast setting: linen placemat, porcelain plate, berry bowl, mug, oak napkin ring, flatware, carafe & glass
  const float py = ty + 0.004f;
  mb.add_rounded_box(8.56f, ty, 3.41f, 9.14f, py, 3.89f, 0.024f, 0.0015f, 3, apartment_mat::kLinenFabric, 0.44f, 238u);
  mb.add_elliptical_lathe_closed(
      8.85f, 3.65f,
      {{py, 0.0f, 0.0f}, {py, 0.088f, 0.088f}, {py + 0.018f, 0.132f, 0.132f}, {py + 0.022f, 0.132f, 0.132f},
       {py + 0.015f, 0.094f, 0.094f}, {py + 0.008f, 0.078f, 0.078f}, {py + 0.008f, 0.0f, 0.0f}},
      26, apartment_mat::kGlazedPorcelain, 0.92f, 246u);
  // Small sculpted stoneware breakfast bowl nestled on plate with rounded orchard berries/fruit
  mb.add_elliptical_lathe_closed(
      8.85f, 3.65f,
      {{py + 0.008f, 0.0f, 0.0f}, {py + 0.008f, 0.040f, 0.040f}, {py + 0.036f, 0.064f, 0.064f},
       {py + 0.056f, 0.067f, 0.067f}, {py + 0.056f, 0.061f, 0.061f}, {py + 0.018f, 0.036f, 0.036f},
       {py + 0.018f, 0.0f, 0.0f}},
      22, apartment_mat::kGlazedPorcelain, 0.84f, 246u);
  const std::array<F3, 7> berries{{{8.85f, py + 0.036f, 3.65f}, {8.82f, py + 0.034f, 3.63f}, {8.88f, py + 0.035f, 3.63f},
                                   {8.83f, py + 0.034f, 3.68f}, {8.87f, py + 0.035f, 3.67f}, {8.85f, py + 0.046f, 3.64f},
                                   {8.84f, py + 0.045f, 3.67f}}};
  for (size_t bi = 0u; bi < berries.size(); ++bi) {
    const bool grn = (bi % 3u == 1u);
    mb.add_ellipsoid(berries[bi], 0.014f, 0.012f, 0.014f, 6, 10,
                     grn ? apartment_mat::kBotanicalLeaf : apartment_mat::kTerracottaPot, grn ? 0.64f : 0.52f, 242u);
  }
  // Curved ceramic morning coffee mug + folded ivory linen napkin in a turned oak napkin ring
  add_ceramic_mug(mb, 9.04f, py, 3.79f, 0.86f, 0.65f);
  mb.add_rounded_box(8.590f, py + 0.003f, 3.55f, 8.654f, py + 0.021f, 3.75f, 0.008f, 0.005f, 2, apartment_mat::kLinenFabric, 0.88f, 242u);
  mb.add_oval_ring_oriented({8.622f, py + 0.013f, 3.65f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, -1.0f, 0.0f},
                            0.0f, -0.016f, 0.016f, 0.038f, 0.013f, 0.033f, 0.0095f, 18, apartment_mat::kTurnedOakWood, 0.62f);
  // Sleek brushed-steel flatware: tapered fork with tines, sculpted table knife & berry spoon
  mb.add_tapered_tube_path({{8.695f, py + 0.004f, 3.755f}, {8.695f, py + 0.004f, 3.625f}},
                           {0.0055f, 0.0032f}, 8, apartment_mat::kBrushedChromeBrass, 0.76f, 244u);
  mb.add_box(8.684f, py + 0.001f, 3.606f, 8.706f, py + 0.006f, 3.628f, apartment_mat::kBrushedChromeBrass, 0.76f, 244u);
  for (float fx : {8.686f, 8.695f, 8.704f}) {
    mb.add_box(fx - 0.0016f, py + 0.001f, 3.562f, fx + 0.0016f, py + 0.005f, 3.608f, apartment_mat::kBrushedChromeBrass, 0.78f, 246u);
  }
  mb.add_tapered_tube_path({{9.015f, py + 0.005f, 3.760f}, {9.015f, py + 0.005f, 3.655f}},
                           {0.0060f, 0.0045f}, 8, apartment_mat::kBrushedChromeBrass, 0.76f, 244u);
  mb.add_rounded_box(9.007f, py + 0.001f, 3.545f, 9.020f, py + 0.005f, 3.658f, 0.005f, 0.0012f, 2,
                     apartment_mat::kBrushedChromeBrass, 0.80f, 246u);
  mb.add_tapered_tube_path({{8.775f, py + 0.004f, 3.475f}, {8.885f, py + 0.004f, 3.475f}},
                           {0.0042f, 0.0028f}, 8, apartment_mat::kBrushedChromeBrass, 0.76f, 244u);
  mb.add_ellipsoid({8.905f, py + 0.005f, 3.475f}, 0.022f, 0.0045f, 0.013f, 6, 12, apartment_mat::kBrushedChromeBrass, 0.80f, 246u);
  // Crisp transparent hourglass water carafe & 300 mL tapered tumbler glass on dining table
  mb.add_elliptical_lathe_closed(
      9.30f, 3.58f,
      {{ty, 0.0f, 0.0f}, {ty, 0.043f, 0.043f}, {ty + 0.090f, 0.048f, 0.048f}, {ty + 0.195f, 0.029f, 0.029f},
       {ty + 0.242f, 0.036f, 0.036f}, {ty + 0.242f, 0.0335f, 0.0335f}, {ty + 0.195f, 0.0265f, 0.0265f},
       {ty + 0.090f, 0.045f, 0.045f}, {ty + 0.008f, 0.040f, 0.040f}, {ty + 0.008f, 0.0f, 0.0f}},
      26, apartment_mat::kClearArchGlass, 0.50f, 248u);
  mb.add_elliptical_lathe_closed(
      9.15f, 3.46f,
      {{ty, 0.0f, 0.0f}, {ty, 0.033f, 0.033f}, {ty + 0.056f, 0.036f, 0.036f}, {ty + 0.112f, 0.039f, 0.039f},
       {ty + 0.112f, 0.0365f, 0.0365f}, {ty + 0.056f, 0.0335f, 0.0335f}, {ty + 0.008f, 0.0305f, 0.0305f},
       {ty + 0.008f, 0.0f, 0.0f}},
      24, apartment_mat::kClearArchGlass, 0.50f, 248u);
}

// ============================================================================
// Group 3 Detail Builder: Scandinavian Calm Bedroom
// ============================================================================

void append_bedroom_furniture_details(ApartmentMeshBuilder& mb) {
  const float fy = kApartmentFloorSurfaceY;

  // 1. Woven bedroom area rug framing the queen bed (flat 10 mm beveled pad, walkable)
  mb.add_rounded_box(0.55f, fy, 4.82f, 2.86f, fy + 0.010f, 7.18f, 0.055f, 0.003f, 3,
                     apartment_mat::kWovenRugTowel, 0.52f, 238u);

  // 2. Upholstered Oak Queen Bed (x = 0.16..2.26, z = 5.18..6.82, mattress top y = 0.52 m)
  add_splayed_oak_legs(mb, 0.24f, 2.24f, 5.20f, 6.80f, fy + 0.010f, 0.16f, 0.05f, 0.022f,
                       0.020f, 0.028f, apartment_mat::kTurnedOakWood, 0.58f);
  mb.add_rounded_box(0.22f, 0.15f, 5.18f, 2.26f, 0.31f, 6.82f, 0.028f, 0.010f, 3,
                     apartment_mat::kTurnedOakWood, 0.62f, 234u);
  // Sleek oak-framed horizontal-channeled Nordic headboard (zero faceted oval patch!)
  mb.add_rounded_box(0.16f, fy + 0.01f, 5.15f, 0.235f, 1.18f, 6.85f, 0.018f, 0.008f, 3,
                     apartment_mat::kTurnedOakWood, 0.64f, 236u);
  for (int ch = 0; ch < 3; ++ch) {
    const float cy_h = 0.650f + static_cast<float>(ch) * 0.186f;
    add_reclined_pillow(mb, {0.246f, cy_h, 6.00f}, 0.775f, 0.026f, 0.088f,
                        0.0f, 0.0f, 0.018f, 0.015f, 0.010f, apartment_mat::kLinenFabric, 0.48f, 240u);
  }
  // Rounded-corner plush mattress (top at exact kBedMattressHeightM = 0.52 m)
  mb.add_rounded_box(0.24f, 0.30f, 5.20f, 2.24f, kBedMattressHeightM, 6.80f, 0.065f, 0.028f, 4,
                     apartment_mat::kLinenFabric, 0.86f, 242u);
  // Smooth organic softly-draped quilted warm-ivory duvet cascading gently over mattress sides & foot
  add_draped_cloth_shell(mb, 20, 22, [](float u, float v) -> std::pair<F3, float> {
    const float side_d = std::max(0.0f, 0.13f - v) / 0.13f + std::max(0.0f, v - 0.87f) / 0.13f;
    const float foot_d = std::max(0.0f, u - 0.86f) / 0.14f;
    const float ov = std::clamp(std::max(side_d, foot_d), 0.0f, 1.0f);
    const float sv = (v - 0.5f) * 2.0f;
    const float z_edge = 6.00f + ((sv >= 0.0f) ? 1.0f : -1.0f) *
                         (0.795f * std::min(1.0f, std::fabs(sv) / 0.74f) + 0.055f * std::sin(side_d * kHalfPi));
    const float x_pos = 0.76f + 1.48f * std::min(1.0f, u / 0.86f) + 0.030f * std::sin(foot_d * kHalfPi);
    const float quilt = (1.0f - ov) * (0.011f * std::sin(u * 3.0f * kPi) * std::sin(v * 3.0f * kPi) +
                                       0.008f * std::sin(u * 2.0f * kPi + 0.6f) * std::cos(v * 2.0f * kPi));
    const float fold_z = side_d * 0.009f * std::sin(u * 5.0f * kPi) * ((sv >= 0.0f) ? 1.0f : -1.0f);
    const float drop_y = 0.195f * ov * ov + 0.010f * ov * std::sin((u + v) * 6.0f * kPi);
    return {{x_pos, kBedMattressHeightM + 0.050f + quilt - drop_y, z_edge + fold_z}, 0.042f - 0.022f * ov};
  }, apartment_mat::kLinenFabric, 0.84f, 240u);
  // Crisp folded-back ivory linen top sheet cuff along duvet head edge (`x = 0.76..0.90`)
  add_tailored_cushion(mb, {0.82f, kBedMattressHeightM + 0.046f, 6.00f},
                       {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                       0.088f, 0.028f, 0.805f, 0.022f, 0.014f, 0.008f, 3,
                       apartment_mat::kLinenFabric, 0.90f, 244u);
  // Two wide plush horizontal sleeping pillows (~0.68 x 0.42 m) + two square Euro accent cushions + lumbar bolster
  add_reclined_pillow(mb, {0.43f, kBedMattressHeightM + 0.155f, 5.61f}, 0.340f, 0.072f, 0.210f,
                      0.03f, 0.44f, 0.042f, 0.030f, 0.024f, apartment_mat::kLinenFabric, 0.88f, 244u);
  add_reclined_pillow(mb, {0.43f, kBedMattressHeightM + 0.155f, 6.39f}, 0.340f, 0.072f, 0.210f,
                      -0.03f, 0.44f, 0.042f, 0.030f, 0.024f, apartment_mat::kLinenFabric, 0.88f, 244u);
  add_reclined_pillow(mb, {0.61f, kBedMattressHeightM + 0.175f, 5.66f}, 0.215f, 0.052f, 0.195f,
                      0.10f, 0.30f, 0.032f, 0.022f, 0.018f, apartment_mat::kLinenFabric, 0.46f, 242u);
  add_reclined_pillow(mb, {0.61f, kBedMattressHeightM + 0.175f, 6.34f}, 0.215f, 0.052f, 0.195f,
                      -0.10f, 0.30f, 0.032f, 0.022f, 0.018f, apartment_mat::kLinenFabric, 0.65f, 242u);
  add_reclined_pillow(mb, {0.73f, kBedMattressHeightM + 0.115f, 6.00f}, 0.270f, 0.044f, 0.112f,
                      0.0f, 0.20f, 0.024f, 0.018f, 0.014f, apartment_mat::kLinenFabric, 0.26f, 240u);
  // Softly draped folded flax-boucle throw blanket across the foot of the bed (exposes clean oak rails below!)
  add_draped_cloth_shell(mb, 10, 20, [](float u, float v) -> std::pair<F3, float> {
    const float side_d = std::max(0.0f, 0.14f - v) / 0.14f + std::max(0.0f, v - 0.86f) / 0.14f;
    const float sv = (v - 0.5f) * 2.0f;
    const float x = 1.72f + 0.48f * u + 0.010f * std::sin(v * 3.0f * kPi);
    const float z = 6.00f + ((sv >= 0.0f) ? 1.0f : -1.0f) *
                    (0.810f * std::min(1.0f, std::fabs(sv) / 0.72f) + 0.058f * std::sin(side_d * kHalfPi));
    const float y = kBedMattressHeightM + 0.084f + 0.008f * std::sin(u * kPi) - 0.192f * side_d * side_d;
    return {{x, y, z}, 0.012f};
  }, apartment_mat::kLinenFabric, 0.24f, 238u);
  // Chunky ribbed knitted oatmeal accent throw neatly folded & draped over the foot-right (NE) bed corner
  add_draped_cloth_shell(mb, 12, 14, [](float u, float v) -> std::pair<F3, float> {
    const float foot_d = std::max(0.0f, u - 0.76f) / 0.24f;
    const float side_d = std::max(0.0f, 0.24f - v) / 0.24f;
    const float ov = std::clamp(std::max(foot_d, side_d), 0.0f, 1.0f);
    const float x = 1.76f + 0.495f * std::min(1.0f, u / 0.76f) + 0.052f * std::sin(foot_d * kHalfPi) +
                    0.008f * std::sin(v * 4.0f * kPi);
    const float z = 5.84f - 0.688f * std::min(1.0f, (1.0f - v) / 0.76f) - 0.054f * std::sin(side_d * kHalfPi) +
                    0.007f * std::sin(u * 3.0f * kPi);
    const float fold = (1.0f - ov) * (0.009f * std::sin(u * 4.0f * kPi) * std::cos(v * 2.0f * kPi) + 0.006f * std::sin(v * kPi));
    const float y = kBedMattressHeightM + 0.114f + fold - 0.238f * ov * ov;
    return {{x, y, z}, 0.014f};
  }, apartment_mat::kWovenRugTowel, 0.78f, 240u);

  // 3. Twin Oak Nightstands with Glowing Lamps, Linen-Bound Hardcover Book, Art Books, Teacup & Brass Catchall Tray
  add_bed_nightstand(mb, 0.25f, 0.70f, 4.62f, 5.10f, fy, 0.80f);
  add_bed_nightstand(mb, 0.25f, 0.70f, 6.88f, 7.34f, fy, 0.80f);
  mb.add_rounded_box(0.46f, 0.540f, 4.90f, 0.66f, 0.562f, 5.06f, 0.006f, 0.0025f, 2, apartment_mat::kLinenFabric, 0.28f, 238u);
  mb.add_rounded_box(0.48f, 0.562f, 4.915f, 0.64f, 0.580f, 5.045f, 0.006f, 0.0025f, 2, apartment_mat::kLinenFabric, 0.65f, 240u);
  add_ceramic_teacup(mb, 0.585f, 0.540f, 4.695f, -0.55f);
  // Spun brushed-brass catchall tray on right nightstand (`u=0.24` -> warm satin brass, zero clipping!)
  mb.add_elliptical_lathe_closed(0.592f, 4.822f, {{0.540f, 0.0f, 0.0f}, {0.540f, 0.036f, 0.030f},
      {0.553f, 0.052f, 0.044f}, {0.555f, 0.049f, 0.041f}, {0.545f, 0.034f, 0.028f}, {0.545f, 0.0f, 0.0f}},
      20, apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
  mb.add_oval_ring_oriented({0.596f, 0.549f, 4.820f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
      0.0f, -0.0025f, 0.0025f, 0.011f, 0.011f, 0.008f, 0.008f, 14, apartment_mat::kBrushedChromeBrass, 0.24f);
  // Small linen-bound hardcover book with cream page block on left (South) nightstand (`0` clipping with lamp!)
  mb.add_rounded_box(0.510f, 0.540f, 6.912f, 0.654f, 0.544f, 7.038f, 0.005f, 0.0015f, 2, apartment_mat::kLinenFabric, 0.45f, 238u);
  mb.add_rounded_box(0.518f, 0.544f, 6.918f, 0.648f, 0.559f, 7.032f, 0.004f, 0.0015f, 2, apartment_mat::kWallPlasterFine, 0.94f, 242u);
  mb.add_rounded_box(0.510f, 0.559f, 6.912f, 0.654f, 0.563f, 7.038f, 0.005f, 0.0015f, 2, apartment_mat::kLinenFabric, 0.45f, 240u);
  mb.add_box(0.510f, 0.542f, 6.914f, 0.518f, 0.561f, 7.036f, apartment_mat::kLinenFabric, 0.45f, 236u);

  // 4. Walk-In Open Oak Wardrobe (x = 4.64..5.32, z = 5.45..7.32) with hanging garments & woven baskets
  mb.add_rounded_box(4.64f, fy, 5.45f, 5.32f, 2.18f, 5.50f, 0.010f, 0.004f, 2, apartment_mat::kTurnedOakWood, 0.58f, 232u);
  mb.add_rounded_box(4.64f, fy, 7.27f, 5.32f, 2.18f, 7.32f, 0.010f, 0.004f, 2, apartment_mat::kTurnedOakWood, 0.58f, 232u);
  mb.add_box(5.28f, fy, 5.50f, 5.32f, 2.18f, 7.27f, apartment_mat::kTurnedOakWood, 0.52f, 224u);
  mb.add_box(4.64f, 2.13f, 5.50f, 5.28f, 2.18f, 7.27f, apartment_mat::kTurnedOakWood, 0.62f, 236u);
  mb.add_box(4.66f, 1.82f, 5.50f, 5.28f, 1.86f, 7.27f, apartment_mat::kTurnedOakWood, 0.62f, 234u);
  mb.add_box(4.66f, 0.34f, 5.50f, 5.28f, 0.38f, 7.27f, apartment_mat::kTurnedOakWood, 0.60f, 228u);
  mb.add_box(4.66f, fy, 5.50f, 5.28f, 0.06f, 7.27f, apartment_mat::kTurnedOakWood, 0.56f, 222u);
  mb.add_tube_path({{4.94f, 1.72f, 5.50f}, {4.94f, 1.72f, 7.27f}}, 0.014f, 10,
                   apartment_mat::kBrushedChromeBrass, 0.68f, 240u);
  // Sculpted hanging garments on oak coat hangers
  const uint8_t g_mats[6] = {apartment_mat::kLinenFabric, apartment_mat::kWovenRugTowel,
                             apartment_mat::kPebbledGymVinyl, apartment_mat::kLinenFabric,
                             apartment_mat::kWovenRugTowel, apartment_mat::kLinenFabric};
  const float g_tags[6] = {0.55f, 0.64f, 0.38f, 0.80f, 0.45f, 0.62f};
  for (int g = 0; g < 6; ++g) {
    const float gz = 5.66f + static_cast<float>(g) * 0.28f;
    const float len_y = (g % 2 == 0) ? 0.78f : 0.64f;
    mb.add_tube_path({{4.76f, 1.64f, gz}, {4.94f, 1.71f, gz}, {5.12f, 1.64f, gz}}, 0.006f, 6,
                     apartment_mat::kTurnedOakWood, 0.60f, 232u);
    mb.add_rounded_box(4.74f, 1.65f - len_y, gz - 0.036f, 5.14f, 1.65f, gz + 0.036f, 0.022f, 0.012f, 3,
                       g_mats[g], g_tags[g], 234u);
  }
  // Folded sweater stacks on top shelf & woven storage baskets on lower shelf
  for (float bz : {5.76f, 6.38f, 6.96f}) {
    mb.add_rounded_box(4.72f, 0.06f, bz - 0.20f, 5.20f, 0.32f, bz + 0.20f, 0.024f, 0.008f, 3,
                       apartment_mat::kWovenRugTowel, 0.54f, 228u);
  }
  for (int k = 0; k < 3; ++k) {
    mb.add_rounded_box(4.76f, 1.86f + static_cast<float>(k) * 0.065f, 5.72f, 5.16f,
                       1.92f + static_cast<float>(k) * 0.065f, 6.12f, 0.020f, 0.008f, 2,
                       apartment_mat::kWovenRugTowel, 0.45f + 0.14f * static_cast<float>(k), 236u);
  }

  // 5. Woven Laundry Hamper (3.20, 7.06) with oak rim & folded linen
  mb.add_elliptical_lathe_closed(
      3.20f, 7.06f,
      {{fy, 0.0f, 0.0f}, {fy, 0.185f, 0.185f}, {0.30f, 0.210f, 0.210f}, {0.58f, 0.220f, 0.220f},
       {0.58f, 0.200f, 0.200f}, {fy + 0.03f, 0.168f, 0.168f}, {fy + 0.03f, 0.0f, 0.0f}},
      22, apartment_mat::kWovenRugTowel, 0.56f, 234u);
  mb.add_oval_ring_oriented({3.20f, 0.58f, 7.06f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                            0.0f, 0.0f, 0.020f, 0.224f, 0.224f, 0.196f, 0.196f, 22,
                            apartment_mat::kTurnedOakWood, 0.62f);
  mb.add_plump_cushion({3.20f, 0.50f, 7.06f}, 0.14f, 0.07f, 0.14f, 0.4f, 0.1f,
                       2.2f, 2.0f, 0.0f, 6, 12, apartment_mat::kLinenFabric, 0.72f, 236u);

  // 6. Framed minimalist Nordic gallery art on South & North bedroom walls + sculpted ceramic shelf plant
  append_framed_wall_art_z(mb, 1.65f, 2.75f, 1.32f, 2.02f, 7.358f, false, 0.58f);
  append_framed_wall_art_z(mb, 1.85f, 2.85f, 1.36f, 1.98f, 4.562f, true, 0.46f);
  append_sculpted_potted_plant(mb, 4.94f, 1.86f, 6.84f, 0.34f, false, apartment_mat::kGlazedPorcelain);
}

}  // namespace bs::scene::detail
