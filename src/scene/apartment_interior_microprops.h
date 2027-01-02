// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Architectural & Lived-In Interior Micro-Prop Builders
 * (`bs::scene::detail::microprops`, C++20/C++23).
 *
 * Synthesizes strictly watertight (`open_edges == 0`), outward-wound procedural
 * architectural and editorial storytelling details stamped with
 * `bs::scene::apartment_mat` material IDs (240..254):
 *   - Multi-wave sinusoidal pleated linen drapery with pinched header gather,
 *     brushed-brass curtain rings & header clips, fold-trough AO, and organic
 *     bottom-hem undulation.
 *   - Upgraded European Type-22 panel radiator hardware: slotted top convection
 *     grille ribs, brushed-chrome thermostatic valve head (TRV) with fluted dial
 *     and air-bleed valve, Hahnblock manifold, and dual floor-to-radiator
 *     chrome/brass supply & return pipes with floor rosette escutcheons.
 *   - Museum-grade recessed passe-partout mat apertures with true 45-degree
 *     beveled inner windows for framed botanical and architectural wall art.
 *   - Ceramic morning coffee mugs with concave capillary coffee meniscus &
 *     golden crema rim on turned oak coasters, plus teacup meniscus discs.
 *   - Open hardcover books & architectural sketchbooks with smoothly arched
 *     gull-wing pages, lifted curling top leaf, silk ribbon bookmark, and
 *     turned satin-brass fountain pen.
 *   - Lush double-folded chunky knitted sofa armrest throw with fringe tassels.
 *
 * Strictly English ASCII only. Never uses unary `-` on 3D vectors.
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

#include "scene/apartment_decor_details.h"

namespace bs::scene::detail::microprops {

inline float smoothstep_mp(float e0, float e1, float x) noexcept {
  const float t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

/// Watertight two-sided grid shell with per-vertex AO array (zero open edges).
inline void emit_two_sided_grid_ao(ApartmentMeshBuilder& mb, int w, int h,
                                   const std::vector<F3>& pt, const std::vector<F3>& pb,
                                   const std::vector<uint8_t>& ao_top,
                                   const std::vector<uint8_t>& ao_bot,
                                   uint8_t mat_id, float u_tag, bool top_is_du_x_dv) {
  auto emit_side = [&](const std::vector<F3>& p, const std::vector<uint8_t>& ao_arr, bool du_x_dv) {
    const size_t vb = mb.mesh.positions.size() / 3u;
    const size_t tb = mb.mesh.indices.size() / 3u;
    std::vector<uint32_t> g(static_cast<size_t>(w * h));
    for (int iv = 0; iv < h; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(std::max(1, h - 1));
      for (int iu = 0; iu < w; ++iu) {
        const size_t idx = static_cast<size_t>(iv * w + iu);
        g[idx] = mb.push_vertex(p[idx], {0.0f, 1.0f, 0.0f}, mat_id, {u_tag, v}, ao_arr[idx]);
      }
    }
    for (int iv = 0; iv + 1 < h; ++iv) {
      for (int iu = 0; iu + 1 < w; ++iu) {
        const uint32_t a = g[static_cast<size_t>(iv * w + iu)];
        const uint32_t b = g[static_cast<size_t>(iv * w + iu + 1)];
        const uint32_t c = g[static_cast<size_t>((iv + 1) * w + iu + 1)];
        const uint32_t d = g[static_cast<size_t>((iv + 1) * w + iu)];
        if (du_x_dv) {
          mb.push_tri_idx(a, b, c);
          mb.push_tri_idx(a, c, d);
        } else {
          mb.push_tri_idx(a, d, c);
          mb.push_tri_idx(a, c, b);
        }
      }
    }
    mb.recompute_smooth_normals(vb, tb);
  };
  emit_side(pt, ao_top, top_is_du_x_dv);
  emit_side(pb, ao_bot, !top_is_du_x_dv);

  auto edge_q = [&](size_t i0, size_t i1, float v_uv, bool rev) {
    const uint8_t e_ao = ao_top[i0];
    if (rev) {
      mb.add_flat_quad(pt[i0], pt[i1], pb[i1], pb[i0], mat_id, u_tag, v_uv, e_ao);
    } else {
      mb.add_flat_quad(pt[i0], pb[i0], pb[i1], pt[i1], mat_id, u_tag, v_uv, e_ao);
    }
  };
  for (int iu = 0; iu + 1 < w; ++iu) {
    const size_t b0 = static_cast<size_t>(iu);
    const size_t t0 = static_cast<size_t>((h - 1) * w + iu);
    edge_q(b0, b0 + 1u, 0.0f, !top_is_du_x_dv);
    edge_q(t0, t0 + 1u, 1.0f, top_is_du_x_dv);
  }
  for (int iv = 0; iv + 1 < h; ++iv) {
    const size_t l0 = static_cast<size_t>(iv * w);
    const size_t l1 = static_cast<size_t>((iv + 1) * w);
    edge_q(l0, l1, 0.5f, top_is_du_x_dv);
    edge_q(l0 + static_cast<size_t>(w - 1), l1 + static_cast<size_t>(w - 1), 0.5f, !top_is_du_x_dv);
  }
}

/// Watertight outward-wound 8-vertex hexahedron (`f0..f3` CCW seen from front, `b0..b3` behind).
inline void add_closed_hex_8(ApartmentMeshBuilder& mb,
                             const F3& f0, const F3& f1, const F3& f2, const F3& f3,
                             const F3& b0, const F3& b1, const F3& b2, const F3& b3,
                             uint8_t front_mat, float front_u, uint8_t front_ao,
                             uint8_t bevel_mat, float bevel_u, uint8_t bevel_ao,
                             int bevel_side_idx = -1) {
  mb.add_flat_quad(f0, f1, f2, f3, front_mat, front_u, 1.0f, front_ao);
  mb.add_flat_quad(b3, b2, b1, b0, front_mat, front_u, 0.0f, front_ao);
  const std::array<F3, 4> fv{f0, f1, f2, f3};
  const std::array<F3, 4> bv{b0, b1, b2, b3};
  for (int s = 0; s < 4; ++s) {
    const int ns = (s + 1) % 4;
    const bool is_bev = (s == bevel_side_idx);
    mb.add_flat_quad(fv[static_cast<size_t>(s)], bv[static_cast<size_t>(s)],
                     bv[static_cast<size_t>(ns)], fv[static_cast<size_t>(ns)],
                     is_bev ? bevel_mat : front_mat,
                     is_bev ? bevel_u : front_u,
                     is_bev ? 1.0f : 0.5f,
                     is_bev ? bevel_ao : front_ao);
  }
}

// ============================================================================
// 1. Multi-Wave Sinusoidal Pleated Linen Drapery + Pinched Header Rings
// ============================================================================

inline void append_sculpted_pleated_curtain(ApartmentMeshBuilder& mb,
                                            float x0, float z0, float x1, float z1,
                                            float y_bot, float y_top,
                                            int pleat_count, float pleat_amp,
                                            float thickness, uint8_t mat_id,
                                            float u_tag, uint8_t ao) {
  using namespace apartment_mat;
  const float dx = x1 - x0;
  const float dz = z1 - z0;
  const float span = std::hypot(dx, dz);
  if (span < 0.05f || y_top <= y_bot + 0.05f || pleat_count < 1) return;

  const F3 dir{dx / span, 0.0f, dz / span};
  const F3 nrm_xz{-dir[2], 0.0f, dir[0]};
  const int eff_pleats = std::max(2, pleat_count + 1);
  const int nu = eff_pleats * 12 + 1;
  const int nv = 18;
  const float half_t = std::max(0.0042f, 0.48f * thickness);
  // Clamp amplitude so deep multi-wave folds stay strictly clear of walls & nightstands.
  const float safe_amp = std::min(pleat_amp, 0.029f);
  const float omega = kTwoPi * static_cast<float>(eff_pleats);
  const float phase0 = 0.32f;

  std::vector<F3> p_front(static_cast<size_t>(nu * nv));
  std::vector<F3> p_back(static_cast<size_t>(nu * nv));
  std::vector<uint8_t> ao_front(static_cast<size_t>(nu * nv), ao);
  std::vector<uint8_t> ao_back(static_cast<size_t>(nu * nv), ao);

  for (int iv = 0; iv < nv; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(nv - 1);
    const float pinch_top = smoothstep_mp(0.84f, 1.0f, v);
    const float hem_t = (1.0f - v) * (1.0f - v);
    // Pinched header tape near rod relaxes gracefully into full sculptural vertical folds below.
    const float flare = (1.0f + 0.24f * (1.0f - v)) * (1.0f - 0.22f * pinch_top);
    const float amp = safe_amp * flare;
    const float mid_belly = std::sin(kPi * v);

    for (int iu = 0; iu < nu; ++iu) {
      const float u = static_cast<float>(iu) / static_cast<float>(nu - 1);
      const float ph = omega * u + phase0;
      const float primary = std::sin(ph);
      const float pinch_harm = (0.14f + 0.10f * pinch_top) * std::sin(3.0f * ph);
      const float organic_billow = 0.09f * (1.0f - 0.7f * pinch_top) * std::sin(2.0f * ph + 0.55f);
      const float gravity_sway = 0.07f * mid_belly * std::cos(0.5f * omega * u + 0.45f);
      const float w = std::clamp(amp * (primary + pinch_harm + organic_billow + gravity_sway),
                                 -0.036f, 0.036f);

      const float dw_du = amp * (omega * std::cos(ph) +
                                 (0.14f + 0.10f * pinch_top) * 3.0f * omega * std::cos(3.0f * ph) +
                                 0.09f * (1.0f - 0.7f * pinch_top) * 2.0f * omega * std::cos(2.0f * ph + 0.55f));
      const float dw_ds = dw_du / span;
      const F3 tang = norm3(add3(dir, mul3(nrm_xz, dw_ds)), dir);
      const F3 surf_n{-tang[2], 0.0f, tang[0]};

      // Organic bottom-hem linen undulation + subtle top header catenary sag between rings.
      const float hem_wave = hem_t * (0.0055f * std::cos(ph) + 0.0028f * std::sin(2.0f * ph + 0.7f));
      const float top_sag = -0.0065f * v * v * (0.5f - 0.5f * std::cos(ph));
      const float y = std::max(kApartmentFloorSurfaceY + 0.005f,
                               y_bot + (y_top - y_bot) * v + hem_wave + top_sag);

      const F3 base{x0 + dx * u + nrm_xz[0] * w, y, z0 + dz * u + nrm_xz[2] * w};
      const size_t idx = static_cast<size_t>(iv * nu + iu);
      p_front[idx] = add3(base, mul3(surf_n, half_t));
      p_back[idx] = sub3(base, mul3(surf_n, half_t));

      // Subtle per-fold cavity AO so grazing daylight emphasizes deep vertical linen pleats.
      const float crest_f = primary;
      const int ao_f = std::clamp(static_cast<int>(ao) + static_cast<int>(crest_f * 16.0f) -
                                  static_cast<int>((1.0f - v) * 8.0f), 192, 250);
      const int ao_b = std::clamp(static_cast<int>(ao) - static_cast<int>(crest_f * 16.0f) -
                                  static_cast<int>((1.0f - v) * 8.0f), 192, 250);
      ao_front[idx] = static_cast<uint8_t>(ao_f);
      ao_back[idx] = static_cast<uint8_t>(ao_b);
    }
  }

  emit_two_sided_grid_ao(mb, nu, nv, p_front, p_back, ao_front, ao_back, mat_id, u_tag, true);

  // Pinched header brushed-brass curtain rings encircling the rod (`y_rod = y_top + 0.020 m`),
  // small brass eyelet collars & short vertical pinch clasps joining each ring into the linen header.
  const float y_rod = std::min(kApartmentInteriorCeilingY - 0.025f, y_top + 0.020f);
  const int n_rings = eff_pleats + 1;
  for (int r = 0; r < n_rings; ++r) {
    const float u = 0.04f + 0.92f * (static_cast<float>(r) / static_cast<float>(std::max(1, n_rings - 1)));
    const float rx_p = x0 + dx * u;
    const float rz_p = z0 + dz * u;
    // Ring axis aligns with `dir` (`uy_axis = dir`), ring plane spans `(nrm_xz, +Y)`.
    mb.add_oval_ring_oriented({rx_p, y_rod, rz_p}, nrm_xz, dir, {0.0f, 1.0f, 0.0f},
                              0.0f, -0.0028f, 0.0028f, 0.0180f, 0.0180f, 0.0136f, 0.0136f, 18,
                              kBrushedChromeBrass, 0.24f);
    // Tiny brass swivel eyelet ring + pinch clip joining bottom of ring cleanly into curtain header.
    mb.add_ellipsoid({rx_p, y_rod - 0.0165f, rz_p}, 0.0038f, 0.0038f, 0.0038f, 4, 8,
                     kBrushedChromeBrass, 0.24f, 244u);
    mb.add_tapered_tube_path({{rx_p, y_rod - 0.017f, rz_p}, {rx_p, y_top - 0.009f, rz_p}},
                             {0.0028f, 0.0038f}, 8, kBrushedChromeBrass, 0.24f, 238u);
  }
}

// ============================================================================
// 2. Upgraded European Panel Radiator + German Schuko Duplex Wall Outlet
// ============================================================================

/// Watertight German Gira/Jung Alpine-White recessed duplex Schuko wall power socket (`152 x 81 mm`).
inline void append_german_wall_socket_outlet_z(ApartmentMeshBuilder& mb,
                                               float cx, float cy,
                                               float z_wall, bool faces_pos_z) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f;
  const float z_f0 = std::min(z_wall, z_wall + dir * 0.0095f);
  const float z_f1 = std::max(z_wall, z_wall + dir * 0.0095f);
  const float z_face = z_wall + dir * 0.0095f;
  const float z_in0 = std::min(z_wall + dir * 0.0045f, z_face + dir * 0.0022f);
  const float z_in1 = std::max(z_wall + dir * 0.0045f, z_face + dir * 0.0022f);

  // Beveled double-gang alpine-white porcelain cover frame (`152 x 81 mm`).
  mb.add_rounded_panel_z(cx - 0.076f, cy - 0.0405f, z_f0, cx + 0.076f, cy + 0.0405f, z_f1,
                         0.0055f, 0.0020f, 2, kGlazedPorcelain, 0.94f, 244u);
  // Subtle dark shadow reveal border around twin inner socket inserts.
  mb.add_box(cx - 0.064f, cy - 0.029f, std::min(z_face, z_face + dir * 0.0010f),
             cx + 0.064f, cy + 0.029f, std::max(z_face, z_face + dir * 0.0010f),
             kDarkAnodizedMetal, 0.28f, 212u);

  const F3 ax_u{0.0f, 0.0f, dir};
  const F3 ax_r{1.0f, 0.0f, 0.0f};
  const F3 ax_f{0.0f, faces_pos_z ? -1.0f : 1.0f, 0.0f};
  for (float ox : {-0.0355f, 0.0355f}) {
    const float sx = cx + ox;
    // Inner square alpine-white surround + raised Schuko circular cup rim.
    mb.add_rounded_panel_z(sx - 0.0275f, cy - 0.0275f, z_in0, sx + 0.0275f, cy + 0.0275f, z_in1,
                           0.0035f, 0.0012f, 2, kGlazedPorcelain, 0.96f, 246u);
    mb.add_oval_ring_oriented({sx, cy, z_face + dir * 0.0020f}, ax_r, ax_u, ax_f,
                              0.0f, -0.0020f, 0.0022f, 0.0215f, 0.0215f, 0.0172f, 0.0172f, 18,
                              kGlazedPorcelain, 0.92f);
    // Dark recessed Schuko socket well + twin contact pin bores + brushed-brass ground clips.
    const float zw0 = std::min(z_face + dir * 0.0016f, z_face + dir * 0.0032f);
    const float zw1 = std::max(z_face + dir * 0.0016f, z_face + dir * 0.0032f);
    mb.add_box(sx - 0.0105f, cy - 0.0026f, zw0, sx - 0.0062f, cy + 0.0026f, zw1, kDarkAnodizedMetal, 0.24f, 196u);
    mb.add_box(sx + 0.0062f, cy - 0.0026f, zw0, sx + 0.0105f, cy + 0.0026f, zw1, kDarkAnodizedMetal, 0.24f, 196u);
    const float zg0 = std::min(z_face + dir * 0.0016f, z_face + dir * 0.0044f);
    const float zg1 = std::max(z_face + dir * 0.0016f, z_face + dir * 0.0044f);
    for (float sy_g : {-0.0175f, 0.0175f}) {
      mb.add_box(sx - 0.0024f, cy + sy_g - 0.0020f, zg0, sx + 0.0024f, cy + sy_g + 0.0020f, zg1,
                 kBrushedChromeBrass, 0.24f, 244u);
    }
  }
}

/// Watertight German Gira/Jung Alpine-White recessed light switch rocker plate (`81 x 81 mm`).
inline void append_german_light_switch_z(ApartmentMeshBuilder& mb,
                                         float cx, float cy,
                                         float z_wall, bool faces_pos_z) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f;
  const float z_f0 = std::min(z_wall, z_wall + dir * 0.0095f);
  const float z_f1 = std::max(z_wall, z_wall + dir * 0.0095f);
  const float z_r0 = std::min(z_wall + dir * 0.0085f, z_wall + dir * 0.0145f);
  const float z_r1 = std::max(z_wall + dir * 0.0085f, z_wall + dir * 0.0145f);
  mb.add_rounded_panel_z(cx - 0.0405f, cy - 0.0405f, z_f0, cx + 0.0405f, cy + 0.0405f, z_f1,
                         0.0055f, 0.0020f, 2, kGlazedPorcelain, 0.94f, 244u);
  mb.add_rounded_panel_z(cx - 0.0275f, cy - 0.0275f, z_r0, cx + 0.0275f, cy + 0.0275f, z_r1,
                         0.0032f, 0.0016f, 2, kGlazedPorcelain, 0.96f, 248u);
}

inline void append_upgraded_panel_radiator_z(ApartmentMeshBuilder& mb,
                                             float x0, float x1,
                                             float y0, float y1,
                                             float z_wall, bool faces_pos_z) {
  using namespace apartment_mat;
  const float dir = faces_pos_z ? 1.0f : -1.0f;
  const float za = z_wall + dir * 0.026f;
  const float zb = z_wall + dir * 0.098f;
  const float z_lo = std::min(za, zb);
  const float z_hi = std::max(za, zb);
  const float zm = 0.5f * (z_lo + z_hi);

  // Heavy wall mounting brackets anchoring radiator chassis to plaster wall.
  for (float bx : {x0 + 0.14f, x1 - 0.14f}) {
    mb.add_box(bx - 0.014f, y0 + 0.08f, std::min(z_wall, za),
               bx + 0.014f, y1 - 0.08f, std::max(z_wall, za),
               kDarkAnodizedMetal, 0.28f, 220u);
  }

  // Main enameled Type-22 double-panel radiator body + crisp side shroud caps.
  mb.add_rounded_box(x0, y0, z_lo, x1, y1 - 0.018f, z_hi, 0.010f, 0.004f, 2,
                     kGlazedPorcelain, 0.94f, 240u);
  mb.add_box(x0 - 0.006f, y0 + 0.004f, z_lo + 0.004f, x0 + 0.004f, y1 - 0.002f, z_hi - 0.004f,
             kGlazedPorcelain, 0.92f, 236u);
  mb.add_box(x1 - 0.004f, y0 + 0.004f, z_lo + 0.004f, x1 + 0.006f, y1 - 0.002f, z_hi - 0.004f,
             kGlazedPorcelain, 0.92f, 236u);

  // Top convection grille: dark shadow plenum + perimeter enameled rail + slotted grille ribs!
  mb.add_box(x0 + 0.010f, y1 - 0.018f, z_lo + 0.010f, x1 - 0.010f, y1 - 0.008f, z_hi - 0.010f,
             kDarkAnodizedMetal, 0.24f, 194u);
  mb.add_box(x0 + 0.002f, y1 - 0.018f, z_lo + 0.002f, x1 - 0.002f, y1, z_lo + 0.011f,
             kGlazedPorcelain, 0.93f, 240u);
  mb.add_box(x0 + 0.002f, y1 - 0.018f, z_hi - 0.011f, x1 - 0.002f, y1, z_hi - 0.002f,
             kGlazedPorcelain, 0.93f, 240u);
  mb.add_box(x0 + 0.002f, y1 - 0.018f, z_lo + 0.011f, x0 + 0.016f, y1, z_hi - 0.011f,
             kGlazedPorcelain, 0.93f, 240u);
  mb.add_box(x1 - 0.016f, y1 - 0.018f, z_lo + 0.011f, x1 - 0.002f, y1, z_hi - 0.011f,
             kGlazedPorcelain, 0.93f, 240u);
  const int grille_ribs = std::max(14, static_cast<int>((x1 - x0 - 0.04f) / 0.030f));
  const float g_step = (x1 - x0 - 0.04f) / static_cast<float>(grille_ribs);
  for (int g = 0; g <= grille_ribs; ++g) {
    const float gx = x0 + 0.020f + static_cast<float>(g) * g_step;
    mb.add_box(gx - 0.0045f, y1 - 0.009f, z_lo + 0.011f, gx + 0.0045f, y1, z_hi - 0.011f,
               kGlazedPorcelain, 0.95f, 244u);
  }
  // Longitudinal center stiffening rib across top convection grille.
  mb.add_box(x0 + 0.016f, y1 - 0.010f, zm - 0.004f, x1 - 0.016f, y1 - 0.002f, zm + 0.004f,
             kGlazedPorcelain, 0.92f, 238u);

  // Vertical embossed front convection flutes.
  const float rf0 = faces_pos_z ? z_hi : (z_lo - 0.010f);
  const float rf1 = faces_pos_z ? (z_hi + 0.010f) : z_lo;
  const int ribs = std::max(6, static_cast<int>((x1 - x0 - 0.06f) / 0.065f));
  const float step = (x1 - x0 - 0.06f) / static_cast<float>(ribs);
  for (int i = 0; i <= ribs; ++i) {
    const float rx = x0 + 0.03f + static_cast<float>(i) * step;
    mb.add_box(rx - 0.014f, y0 + 0.022f, rf0, rx + 0.014f, y1 - 0.026f, rf1,
               kGlazedPorcelain, 0.96f, 244u);
  }

  // Left-side brushed-chrome air-bleed purge plug (`Entlueftungsventil`).
  const float y_trv = y1 - 0.065f;
  mb.add_lathe_oriented({x0 - 0.006f, y_trv, zm}, {0.0f, 0.0f, -1.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.012f, 0.012f}, {0.012f, 0.012f, 0.012f},
                         {0.018f, 0.007f, 0.007f}, {0.018f, 0.0f, 0.0f}},
                        12, kBrushedChromeBrass, 0.80f, 242u);

  // Brushed-chrome thermostatic radiator valve (TRV) body, union nut, index collar & fluted dial head.
  const float x_v0 = x1 + 0.006f;
  const float x_elbow = x1 + 0.036f;
  const float x_head = x1 + 0.056f;
  mb.add_tube_path({{x_v0, y_trv, zm}, {x_head, y_trv, zm}}, 0.0115f, 12, kBrushedChromeBrass, 0.80f, 244u);
  // Satin brass hex union nut + chrome coupling nut.
  mb.add_lathe_oriented({x_v0 + 0.006f, y_trv, zm}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0165f, 0.0165f}, {0.014f, 0.0165f, 0.0165f},
                         {0.014f, 0.0f, 0.0f}},
                        6, kBrushedChromeBrass, 0.24f, 244u);
  mb.add_lathe_oriented({x_head - 0.006f, y_trv, zm}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0185f, 0.0185f}, {0.013f, 0.0185f, 0.0185f},
                         {0.013f, 0.0f, 0.0f}},
                        14, kBrushedChromeBrass, 0.82f, 246u);
  // Dark matte temperature scale collar ring (`1..5`).
  mb.add_lathe_oriented({x_head + 0.007f, y_trv, zm}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0175f, 0.0175f}, {0.009f, 0.0185f, 0.0185f},
                         {0.009f, 0.0f, 0.0f}},
                        16, kDarkAnodizedMetal, 0.26f, 228u);
  // Sculpted glazed-white TRV dial body + 6 tactile grip flutes + chrome end medallion.
  mb.add_lathe_oriented({x_head + 0.015f, y_trv, zm}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0190f, 0.0190f}, {0.044f, 0.0220f, 0.0220f},
                         {0.056f, 0.0205f, 0.0205f}, {0.062f, 0.0140f, 0.0140f}, {0.062f, 0.0f, 0.0f}},
                        18, kGlazedPorcelain, 0.95f, 246u);
  for (int fl = 0; fl < 6; ++fl) {
    const float th = kTwoPi * static_cast<float>(fl) / 6.0f;
    const float fy_fl = y_trv + 0.0210f * std::sin(th);
    const float fz_fl = zm + 0.0210f * std::cos(th);
    mb.add_tube_path({{x_head + 0.022f, fy_fl, fz_fl}, {x_head + 0.066f, fy_fl, fz_fl}},
                     0.0024f, 6, kGlazedPorcelain, 0.92f, 240u);
  }
  mb.add_lathe_oriented({x_head + 0.075f, y_trv, zm}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0105f, 0.0105f}, {0.004f, 0.0105f, 0.0105f},
                         {0.004f, 0.0f, 0.0f}},
                        14, kBrushedChromeBrass, 0.84f, 248u);

  // Dual floor-to-radiator chrome/brass supply & return pipes with floor rosette escutcheons,
  // compression olive nuts, lower return elbow & vertical chrome riser feeding the upper TRV!
  const float fy = kApartmentFloorSurfaceY;
  const float px_ret = x1 - 0.048f;
  const float px_sup = x_elbow;
  const float y_ret_elb = y0 + 0.055f;

  // Floor rosette escutcheons (`Rosetten`) flush on oak floor.
  for (float px : {px_ret, px_sup}) {
    mb.add_elliptical_lathe_closed(
        px, zm,
        {{fy, 0.0f, 0.0f}, {fy, 0.022f, 0.022f}, {fy + 0.006f, 0.020f, 0.020f},
         {fy + 0.010f, 0.012f, 0.012f}, {fy + 0.010f, 0.0f, 0.0f}},
        16, kBrushedChromeBrass, 0.80f, 242u);
  }
  // Return pipe rising from floor rosette into underside lockshield manifold (`Hahnblock`).
  mb.add_vertical_frustum(px_ret, zm, fy + 0.008f, y0 + 0.005f, 0.0082f, 0.0082f, 12,
                          kBrushedChromeBrass, 0.24f, 240u);
  mb.add_vertical_frustum(px_ret, zm, y0 - 0.036f, y0 - 0.014f, 0.0135f, 0.0135f, 6,
                          kBrushedChromeBrass, 0.78f, 244u);
  // Supply copper/brass pipe rising from floor rosette through brass union into chrome TRV riser.
  mb.add_vertical_frustum(px_sup, zm, fy + 0.008f, y_ret_elb, 0.0082f, 0.0082f, 12,
                          kBrushedChromeBrass, 0.24f, 240u);
  mb.add_vertical_frustum(px_sup, zm, y_ret_elb - 0.010f, y_ret_elb + 0.010f, 0.0130f, 0.0130f, 6,
                          kBrushedChromeBrass, 0.78f, 244u);
  // Horizontal lower return coupling bridge + chrome riser straight up to TRV valve tee.
  mb.add_tube_path({{x1 + 0.004f, y_ret_elb, zm}, {px_sup, y_ret_elb, zm}},
                   0.0095f, 10, kBrushedChromeBrass, 0.80f, 242u);
  mb.add_vertical_frustum(px_sup, zm, y_ret_elb + 0.006f, y_trv, 0.0082f, 0.0082f, 12,
                          kBrushedChromeBrass, 0.78f, 244u);
  mb.add_vertical_frustum(px_sup, zm, y_trv - 0.026f, y_trv - 0.012f, 0.0132f, 0.0132f, 6,
                          kBrushedChromeBrass, 0.24f, 244u);

  // Authentic German baseboard duplex Schuko power outlet flush on the same wall (`y = 0.30 m`),
  // placed strictly clear of curtains, radiator valve, bed, hamper & walk lanes (10 mm projection!).
  const float x_sock = (x1 < 3.0f || x1 > 15.0f) ? (x1 + 0.20f) : (x0 - 0.22f);
  if (x_sock > 0.40f && x_sock < kTwinApartmentMaxX - 0.40f) {
    append_german_wall_socket_outlet_z(mb, x_sock, 0.30f, z_wall, faces_pos_z);
  }
}

// ============================================================================
// 3. Recessed Museum Passe-Partout Mat Apertures with 45-Degree Inner Bevels
// ============================================================================

inline void append_beveled_mat_aperture_z(ApartmentMeshBuilder& mb,
                                          float x0, float x1, float y0, float y1,
                                          float z_back, float z_front, float dir,
                                          float border_x, float border_y, float bevel_w,
                                          uint8_t mat_id, float mat_u, uint8_t ao) {
  const float ix0 = x0 + border_x;
  const float ix1 = x1 - border_x;
  const float iy0 = y0 + border_y;
  const float iy1 = y1 - border_y;
  const float bx0 = ix0 + bevel_w;
  const float bx1 = ix1 - bevel_w;
  const float by0 = iy0 + bevel_w;
  const float by1 = iy1 - bevel_w;
  if (bx1 <= bx0 + 0.02f || by1 <= by0 + 0.02f || std::fabs(z_front - z_back) < 0.002f) return;

  const uint8_t bev_ao = static_cast<uint8_t>(std::min(252, static_cast<int>(ao) + 8));
  auto emit_rail = [&](const F3& f0, const F3& f1, const F3& f2, const F3& f3,
                       const F3& b0, const F3& b1, const F3& b2, const F3& b3) {
    if (dir > 0.0f) {
      add_closed_hex_8(mb, f0, f1, f2, f3, b0, b1, b2, b3,
                       mat_id, mat_u, ao, mat_id, 0.98f, bev_ao, 2);
    } else {
      // Reversing quad order flips front normal to -Z; side 2 (`f2->f3`) becomes side 0 (`f3->f2`).
      add_closed_hex_8(mb, f3, f2, f1, f0, b3, b2, b1, b0,
                       mat_id, mat_u, ao, mat_id, 0.98f, bev_ao, 0);
    }
  };
  // Bottom, Top, Left, Right mitered mat strips (edge `2 -> 3` is always the 45-deg inner bevel!).
  emit_rail({x0, y0, z_front}, {x1, y0, z_front}, {ix1, iy0, z_front}, {ix0, iy0, z_front},
            {x0, y0, z_back},  {x1, y0, z_back},  {bx1, by0, z_back},  {bx0, by0, z_back});
  emit_rail({x1, y1, z_front}, {x0, y1, z_front}, {ix0, iy1, z_front}, {ix1, iy1, z_front},
            {x1, y1, z_back},  {x0, y1, z_back},  {bx0, by1, z_back},  {bx1, by1, z_back});
  emit_rail({x0, y1, z_front}, {x0, y0, z_front}, {ix0, iy0, z_front}, {ix0, iy1, z_front},
            {x0, y1, z_back},  {x0, y0, z_back},  {bx0, by0, z_back},  {bx0, by1, z_back});
  emit_rail({x1, y0, z_front}, {x1, y1, z_front}, {ix1, iy1, z_front}, {ix1, iy0, z_front},
            {x1, y0, z_back},  {x1, y1, z_back},  {bx1, by1, z_back},  {bx1, by0, z_back});
}

inline void append_beveled_mat_aperture_x(ApartmentMeshBuilder& mb,
                                          float z0, float z1, float y0, float y1,
                                          float x_back, float x_front, float dir,
                                          float border_z, float border_y, float bevel_w,
                                          uint8_t mat_id, float mat_u, uint8_t ao) {
  const float iz0 = z0 + border_z;
  const float iz1 = z1 - border_z;
  const float iy0 = y0 + border_y;
  const float iy1 = y1 - border_y;
  const float bz0 = iz0 + bevel_w;
  const float bz1 = iz1 - bevel_w;
  const float by0 = iy0 + bevel_w;
  const float by1 = iy1 - bevel_w;
  if (bz1 <= bz0 + 0.02f || by1 <= by0 + 0.02f || std::fabs(x_front - x_back) < 0.002f) return;

  const uint8_t bev_ao = static_cast<uint8_t>(std::min(252, static_cast<int>(ao) + 8));
  auto emit_rail = [&](const F3& f0, const F3& f1, const F3& f2, const F3& f3,
                       const F3& b0, const F3& b1, const F3& b2, const F3& b3) {
    // Looking from +X, `(z1,y0)->(z0,y0)->(z0,y1)->(z1,y1)` is CCW (`(-Z) x (+Y) = +X`).
    if (dir > 0.0f) {
      add_closed_hex_8(mb, f0, f1, f2, f3, b0, b1, b2, b3,
                       mat_id, mat_u, ao, mat_id, 0.98f, bev_ao, 2);
    } else {
      add_closed_hex_8(mb, f3, f2, f1, f0, b3, b2, b1, b0,
                       mat_id, mat_u, ao, mat_id, 0.98f, bev_ao, 0);
    }
  };
  emit_rail({x_front, y0, z1}, {x_front, y0, z0}, {x_front, iy0, iz0}, {x_front, iy0, iz1},
            {x_back,  y0, z1}, {x_back,  y0, z0}, {x_back,  by0, bz0}, {x_back,  by0, bz1});
  emit_rail({x_front, y1, z0}, {x_front, y1, z1}, {x_front, iy1, iz1}, {x_front, iy1, iz0},
            {x_back,  y1, z0}, {x_back,  y1, z1}, {x_back,  by1, bz1}, {x_back,  by1, bz0});
  emit_rail({x_front, y1, z1}, {x_front, y0, z1}, {x_front, iy0, iz1}, {x_front, iy1, iz1},
            {x_back,  y1, z1}, {x_back,  y0, z1}, {x_back,  by0, bz1}, {x_back,  by1, bz1});
  emit_rail({x_front, y0, z0}, {x_front, y1, z0}, {x_front, iy1, iz0}, {x_front, iy0, iz0},
            {x_back,  y0, z0}, {x_back,  y1, z0}, {x_back,  by1, bz0}, {x_back,  by0, bz0});
}

// ============================================================================
// 4. Artisan Stoneware Coffee Mug with Raw Clay Foot, Meniscus & Crema Halo
// ============================================================================

inline void append_coffee_mug_with_meniscus(ApartmentMeshBuilder& mb,
                                            float cx, float y0, float cz,
                                            float u_porcelain, float handle_yaw_rad,
                                            bool with_coaster = false) {
  using namespace apartment_mat;
  float ym = y0;
  if (with_coaster) {
    // Turned oiled-oak coaster with subtle raised perimeter drip lip.
    mb.add_elliptical_lathe_closed(
        cx, cz,
        {{y0, 0.0f, 0.0f}, {y0, 0.049f, 0.049f}, {y0 + 0.0045f, 0.052f, 0.052f},
         {y0 + 0.0082f, 0.0515f, 0.0515f}, {y0 + 0.0082f, 0.0465f, 0.0465f},
         {y0 + 0.0065f, 0.0445f, 0.0445f}, {y0 + 0.0065f, 0.0f, 0.0f}},
        24, kTurnedOakWood, 0.42f, 232u);
    ym = y0 + 0.0065f;
  }

  // Warm unglazed stoneware clay foot ring (`4.5 mm`) characteristic of handmade Nordic mugs.
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{ym, 0.0f, 0.0f}, {ym, 0.0342f, 0.0342f}, {ym + 0.0052f, 0.0365f, 0.0365f},
       {ym + 0.0052f, 0.0f, 0.0f}},
      26, kTerracottaPot, 0.54f, 228u);

  // Sculpted wheel-thrown glazed stoneware mug with tactile glaze ribs, rounded lip & deep interior cavity.
  const float mug_u = std::min(u_porcelain, 0.87f);
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{ym + 0.0045f, 0.0f, 0.0f}, {ym + 0.0045f, 0.0362f, 0.0362f},
       {ym + 0.022f, 0.0398f, 0.0398f}, {ym + 0.044f, 0.0414f, 0.0414f},
       {ym + 0.066f, 0.0406f, 0.0406f}, {ym + 0.085f, 0.0398f, 0.0398f},
       {ym + 0.0905f, 0.0378f, 0.0378f}, {ym + 0.0885f, 0.0342f, 0.0342f},
       {ym + 0.012f, 0.0318f, 0.0318f}, {ym + 0.012f, 0.0f, 0.0f}},
      26, kGlazedPorcelain, mug_u, 244u);

  // Curved ergonomic handle with subtle upper thumb-rest saddle.
  const float dx = std::cos(handle_yaw_rad);
  const float dz = std::sin(handle_yaw_rad);
  mb.add_tapered_tube_path(
      {{cx + 0.0372f * dx, ym + 0.074f, cz + 0.0372f * dz},
       {cx + 0.0565f * dx, ym + 0.072f, cz + 0.0565f * dz},
       {cx + 0.0620f * dx, ym + 0.050f, cz + 0.0620f * dz},
       {cx + 0.0565f * dx, ym + 0.029f, cz + 0.0565f * dz},
       {cx + 0.0368f * dx, ym + 0.022f, cz + 0.0368f * dz}},
      {0.0060f, 0.0054f, 0.0049f, 0.0052f, 0.0058f},
      10, kGlazedPorcelain, mug_u, 238u);

  // Warm glossy coffee meniscus curving smoothly up at the ceramic wall + golden espresso crema collar.
  const float y_c_bot = ym + 0.062f;
  const float y_c_mid = ym + 0.0715f;
  const float y_c_rim = ym + 0.0738f;
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{y_c_bot, 0.0f, 0.0f}, {y_c_bot, 0.0332f, 0.0332f},
       {y_c_rim, 0.0335f, 0.0335f}, {y_c_mid + 0.0005f, 0.0272f, 0.0272f},
       {y_c_mid, 0.0140f, 0.0140f}, {y_c_mid, 0.0f, 0.0f}},
      24, kDarkAnodizedMetal, 0.88f, 246u);
  mb.add_oval_ring_oriented({cx, y_c_rim - 0.0005f, cz},
                            {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                            0.0f, -0.0013f, 0.0013f, 0.0334f, 0.0334f, 0.0245f, 0.0245f, 22,
                            kTurnedOakWood, 0.34f);
}

/// Concave warm tea/coffee liquid meniscus tucked inside a porcelain teacup + brushed-brass saucer teaspoon.
inline void append_teacup_liquid_meniscus(ApartmentMeshBuilder& mb, float cx, float cup_y0, float cz) {
  using namespace apartment_mat;
  const float y_bot = cup_y0 + 0.036f;
  const float y_mid = cup_y0 + 0.0455f;
  const float y_rim = cup_y0 + 0.0472f;
  mb.add_elliptical_lathe_closed(
      cx, cz,
      {{y_bot, 0.0f, 0.0f}, {y_bot, 0.0285f, 0.0285f}, {y_rim, 0.0305f, 0.0305f},
       {y_mid + 0.0004f, 0.0245f, 0.0245f}, {y_mid, 0.0110f, 0.0110f}, {y_mid, 0.0f, 0.0f}},
      20, kTurnedOakWood, 0.24f, 242u);
  // Delicate brushed-brass espresso/teaspoon resting tangentially on the porcelain saucer rim.
  const float sy = cup_y0 + 0.0045f;
  mb.add_tapered_tube_path({{cx - 0.034f, sy, cz + 0.034f}, {cx + 0.012f, sy + 0.0015f, cz + 0.044f}},
                           {0.0024f, 0.0016f}, 6, kBrushedChromeBrass, 0.24f, 246u);
  mb.add_ellipsoid({cx + 0.022f, sy + 0.0025f, cz + 0.042f}, 0.0115f, 0.0028f, 0.0068f,
                   5, 10, kBrushedChromeBrass, 0.24f, 248u);
}

// ============================================================================
// 5. Open Hardcover Sketchbook/Book with Curved Pages & Brass Fountain Pen
// ============================================================================

inline void append_open_hardcover_book_with_pen(ApartmentMeshBuilder& mb,
                                                float cx, float y0, float cz,
                                                float width_x, float depth_z,
                                                float yaw_rad,
                                                uint8_t cover_mat, float cover_u,
                                                bool with_pen = true,
                                                bool with_arch_sketch = true) {
  using namespace apartment_mat;
  const float cy = std::cos(yaw_rad);
  const float sy = std::sin(yaw_rad);
  const F3 rx{cy, 0.0f, -sy};
  const F3 uy{0.0f, 1.0f, 0.0f};
  const F3 fz{sy, 0.0f, cy};
  auto xf = [&](float lx, float ly, float lz) -> F3 {
    return add3({cx, y0, cz}, add3(mul3(rx, lx), add3(mul3(uy, ly), mul3(fz, lz))));
  };

  const float hw = 0.5f * width_x;
  const float hd = 0.5f * depth_z;
  const float board_t = 0.0045f;

  // Hardcover linen-bound outer boards + central stitched cloth spine bridge.
  mb.add_oriented_box({cx, y0, cz}, rx, uy, fz, -hw, 0.0f, -hd, -0.008f, board_t, hd, cover_mat, cover_u, 232u);
  mb.add_oriented_box({cx, y0, cz}, rx, uy, fz, 0.008f, 0.0f, -hd, hw, board_t, hd, cover_mat, cover_u, 232u);
  mb.add_oriented_box({cx, y0, cz}, rx, uy, fz, -0.011f, 0.0f, -hd - 0.002f, 0.011f, board_t + 0.003f, hd + 0.002f,
                      cover_mat, cover_u, 224u);

  // Smoothly arched gull-wing left & right watertight page blocks (`12 x 6` curved shells).
  const float pw = hw - 0.010f;
  const float pd = hd - 0.007f;
  const float page_arch_h = std::clamp(0.068f * pw, 0.009f, 0.016f);
  const float base_page_t = std::clamp(0.055f * pw, 0.0065f, 0.011f);

  auto emit_arched_page_stack = [&](float side_sgn, float top_tint_u) {
    constexpr int kNu = 12;
    constexpr int kNv = 6;
    const int w = kNu + 1;
    const int h = kNv + 1;
    std::vector<F3> pt(static_cast<size_t>(w * h));
    std::vector<F3> pb(static_cast<size_t>(w * h));
    std::vector<uint8_t> ao_t(static_cast<size_t>(w * h), 246u);
    std::vector<uint8_t> ao_b(static_cast<size_t>(w * h), 224u);

    for (int iv = 0; iv <= kNv; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(kNv);
      const float lz = -pd + 2.0f * pd * v;
      for (int iu = 0; iu <= kNu; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kNu);
        // `s` sweeps [0..1] from spine toward outer edge; `u` sweeps monotonically along `+rx`
        // so `dv x du = (+fz) x (+rx) = +uy` on BOTH left and right halves!
        const float s = (side_sgn > 0.0f) ? u : (1.0f - u);
        const float lx = side_sgn * (0.0055f + (pw - 0.0055f) * s);
        const float gull = std::sin(kPi * std::pow(s, 0.78f)) * (1.0f - 0.16f * s);
        const float edge_lift = 0.0018f * std::sin(kPi * v) * s;
        const float ly_top = board_t + base_page_t * (0.55f + 0.45f * s) + page_arch_h * gull + edge_lift;
        const float ly_bot = board_t + 0.0015f;
        const size_t idx = static_cast<size_t>(iv * w + iu);
        pt[idx] = xf(lx, ly_top, lz);
        pb[idx] = xf(lx, ly_bot, lz);
        // Subtle spine gutter crease shading for crisp photorealistic open-book valley.
        ao_t[idx] = static_cast<uint8_t>(std::clamp(218 + static_cast<int>(30.0f * smoothstep_mp(0.0f, 0.30f, s)), 214, 248));
      }
    }
    emit_two_sided_grid_ao(mb, w, h, pt, pb, ao_t, ao_b, kWallPlasterFine, top_tint_u, false);
  };
  emit_arched_page_stack(-1.0f, 0.94f);
  emit_arched_page_stack(1.0f, 0.95f);

  // Delicate gently lifted & curled upper page resting across the right spread.
  {
    constexpr int kNu = 10;
    constexpr int kNv = 5;
    const int w = kNu + 1;
    const int h = kNv + 1;
    std::vector<F3> pt(static_cast<size_t>(w * h));
    std::vector<F3> pb(static_cast<size_t>(w * h));
    std::vector<uint8_t> ao_t(static_cast<size_t>(w * h), 248u);
    std::vector<uint8_t> ao_b(static_cast<size_t>(w * h), 230u);
    for (int iv = 0; iv <= kNv; ++iv) {
      const float v = static_cast<float>(iv) / static_cast<float>(kNv);
      const float lz = -pd * 0.97f + 2.0f * pd * 0.97f * v;
      for (int iu = 0; iu <= kNu; ++iu) {
        const float s = static_cast<float>(iu) / static_cast<float>(kNu);
        const float lx = 0.0055f + (pw * 0.95f - 0.0055f) * s;
        const float gull = std::sin(kPi * std::pow(s, 0.78f)) * (1.0f - 0.16f * s);
        const float flutter = (0.0055f * std::sin(kPi * s) + 0.0060f * s * s * v) *
                              (0.45f + 0.55f * v);
        const float ly_top = board_t + base_page_t * (0.55f + 0.45f * s) + page_arch_h * gull + 0.0032f + flutter;
        const size_t idx = static_cast<size_t>(iv * w + iu);
        pt[idx] = xf(lx, ly_top, lz);
        pb[idx] = xf(lx, ly_top - 0.0022f, lz);
      }
    }
    emit_two_sided_grid_ao(mb, w, h, pt, pb, ao_t, ao_b, kWallPlasterFine, 0.97f, false);
  }

  // Silk cloth spine headbands (`Kapitalband`) at top & bottom of stitched book spine.
  for (float sgn_z : {-1.0f, 1.0f}) {
    mb.add_oriented_box({cx, y0, cz}, rx, uy, fz,
                        -0.007f, board_t, sgn_z * pd - ((sgn_z > 0.0f) ? 0.003f : 0.001f),
                        0.007f, board_t + base_page_t * 0.72f, sgn_z * pd + ((sgn_z > 0.0f) ? 0.001f : 0.003f),
                        kTerracottaPot, 0.50f, 236u);
  }
  // Stepped individual page-block signature ridges along left & right outer fore-edges.
  for (float sgn_x : {-1.0f, 1.0f}) {
    for (int st = 0; st < 2; ++st) {
      const float step_y = board_t + 0.0020f + static_cast<float>(st) * (base_page_t * 0.42f);
      const float x_a = sgn_x * (pw - 0.0015f);
      const float x_b = sgn_x * (pw + 0.0014f);
      mb.add_oriented_box({cx, y0, cz}, rx, uy, fz,
                          std::min(x_a, x_b), step_y, -pd * 0.98f,
                          std::max(x_a, x_b), step_y + 0.0014f, pd * 0.98f,
                          kWallPlasterFine, 0.88f, 224u);
    }
  }

  // Optional architectural ink diagram & terracotta wash inset on left curved page crown + ruled notes on right.
  if (with_arch_sketch) {
    const float crown_y = board_t + base_page_t * 0.80f + page_arch_h * 0.88f;
    mb.add_oriented_box({cx, y0, cz}, rx, uy, fz,
                        -pw * 0.72f, crown_y - 0.0008f, -pd * 0.58f,
                        -pw * 0.24f, crown_y + 0.0018f, pd * 0.16f,
                        kDarkAnodizedMetal, 0.28f, 232u);
    mb.add_oriented_box({cx, y0, cz}, rx, uy, fz,
                        -pw * 0.68f, crown_y + 0.0004f, -pd * 0.52f,
                        -pw * 0.28f, crown_y + 0.0022f, pd * 0.10f,
                        kWallPlasterFine, 0.94f, 244u);
    mb.add_oriented_box({cx, y0, cz}, rx, uy, fz,
                        -pw * 0.62f, crown_y + 0.0012f, -pd * 0.36f,
                        -pw * 0.34f, crown_y + 0.0028f, pd * 0.02f,
                        kTerracottaPot, 0.52f, 238u);
  }

  // Silk ribbon bookmark trailing cleanly out of the spine over the front edge.
  mb.add_tapered_tube_path(
      {xf(0.0f, board_t + base_page_t * 0.60f, pd * 0.25f),
       xf(0.004f, board_t + base_page_t * 0.58f, pd * 0.96f),
       xf(0.012f, board_t + 0.0022f, hd + 0.020f),
       xf(0.026f, 0.0022f, hd + 0.044f)},
      {0.0022f, 0.0022f, 0.0022f, 0.0018f},
      6, kTerracottaPot, 0.48f, 236u);

  // Finely turned satin-brass fountain pen resting diagonally across the right spread.
  if (with_pen) {
    const float pen_len = std::clamp(0.68f * depth_z, 0.115f, 0.145f);
    const float py_top = board_t + base_page_t + page_arch_h * 0.52f + 0.009f;
    const F3 p_tail = xf(pw * 0.52f, py_top, -0.44f * pen_len);
    const F3 p_mid  = xf(pw * 0.62f, py_top + 0.001f, 0.18f * pen_len);
    const F3 p_grip = xf(pw * 0.66f, py_top - 0.001f, 0.36f * pen_len);
    const F3 p_nib  = xf(pw * 0.69f, py_top - 0.002f, 0.50f * pen_len);
    // Satin brass barrel + brass center band + matte-black grip section + tapered brass nib + pocket clip.
    mb.add_tapered_tube_path({p_tail, p_mid}, {0.0044f, 0.0053f}, 10, kBrushedChromeBrass, 0.24f, 246u);
    mb.add_ellipsoid(p_mid, 0.0058f, 0.0058f, 0.0058f, 4, 8, kBrushedChromeBrass, 0.22f, 248u);
    mb.add_tapered_tube_path({p_mid, p_grip}, {0.0048f, 0.0038f}, 10, kDarkAnodizedMetal, 0.28f, 234u);
    mb.add_tapered_tube_path({p_grip, p_nib}, {0.0036f, 0.0017f}, 8, kBrushedChromeBrass, 0.24f, 248u);
    const F3 clip0 = add3(p_tail, mul3(uy, 0.0058f));
    const F3 clip1 = add3(add3(mul3(p_tail, 0.55f), mul3(p_mid, 0.45f)), mul3(uy, 0.0062f));
    mb.add_tapered_tube_path({clip0, clip1}, {0.0018f, 0.0017f}, 6, kBrushedChromeBrass, 0.24f, 246u);
  }

  // On larger open sketchbooks (dining & study desk), tuck folded slim satin-brass reading glasses
  // cleanly within the book's own footprint on the upper-left corner (zero external collisions).
  if (width_x >= 0.20f) {
    const float gy_gl = board_t + base_page_t + page_arch_h * 0.72f + 0.009f;
    const F3 gl_l = xf(-pw * 0.56f, gy_gl, pd * 0.48f);
    const F3 gl_r = xf(-pw * 0.18f, gy_gl, pd * 0.42f);
    mb.add_oval_ring_oriented(gl_l, rx, uy, fz, 0.0f, -0.0020f, 0.0020f, 0.0175f, 0.0135f, 0.0148f, 0.0108f,
                              16, kBrushedChromeBrass, 0.24f);
    mb.add_oval_ring_oriented(gl_r, rx, uy, fz, 0.0f, -0.0020f, 0.0020f, 0.0175f, 0.0135f, 0.0148f, 0.0108f,
                              16, kBrushedChromeBrass, 0.24f);
    mb.add_tapered_tube_path({xf(-pw * 0.41f, gy_gl, pd * 0.45f), xf(-pw * 0.33f, gy_gl, pd * 0.44f)},
                             {0.0018f, 0.0018f}, 6, kBrushedChromeBrass, 0.24f, 246u);
    mb.add_tapered_tube_path({xf(-pw * 0.71f, gy_gl, pd * 0.46f), xf(-pw * 0.22f, gy_gl + 0.004f, pd * 0.58f)},
                             {0.0017f, 0.0016f}, 6, kBrushedChromeBrass, 0.24f, 244u);
  }

  // On Hannah's bedroom South nightstand (`cx < 1.0 && cz > 6.5`), add a curated 3-book bedside stack
  // with varied terracotta/blush/slate cloth spines & gilt bands in the clear rear corner (`0.295..0.435, 6.90..6.99`).
  if (cx < 1.0f && cz > 6.5f && y0 > 0.50f && y0 < 0.60f) {
    struct SpineBook { float w, d, h, yaw; uint8_t mat; float u; };
    const std::array<SpineBook, 3> stack{{
        {0.138f, 0.092f, 0.016f,  0.04f, kPebbledGymVinyl, 0.20f},
        {0.128f, 0.086f, 0.014f, -0.07f, kTerracottaPot,   0.52f},
        {0.118f, 0.080f, 0.013f,  0.09f, kLinenFabric,     0.64f},
    }};
    float sy_cur = y0;
    for (const auto& bk : stack) {
      const float bc = std::cos(bk.yaw), bs = std::sin(bk.yaw);
      const F3 brx{bc, 0.0f, -bs}, bfz{bs, 0.0f, bc};
      const F3 orig{0.365f, sy_cur, 6.945f};
      // Cloth-bound hardcover boards + crisp spine + cream page block + subtle gilt spine accent band.
      mb.add_oriented_box(orig, brx, uy, bfz, -0.5f * bk.w, 0.0f, -0.5f * bk.d,
                          0.5f * bk.w, 0.0026f, 0.5f * bk.d, bk.mat, bk.u, 232u);
      mb.add_oriented_box(orig, brx, uy, bfz, -0.5f * bk.w, bk.h - 0.0026f, -0.5f * bk.d,
                          0.5f * bk.w, bk.h, 0.5f * bk.d, bk.mat, bk.u, 240u);
      mb.add_oriented_box(orig, brx, uy, bfz, -0.5f * bk.w, 0.0024f, -0.5f * bk.d,
                          -0.5f * bk.w + 0.005f, bk.h - 0.0024f, 0.5f * bk.d, bk.mat, bk.u, 236u);
      mb.add_oriented_box(orig, brx, uy, bfz, -0.5f * bk.w + 0.0045f, 0.0026f, -0.5f * bk.d + 0.003f,
                          0.5f * bk.w - 0.003f, bk.h - 0.0026f, 0.5f * bk.d - 0.003f,
                          kWallPlasterFine, 0.94f, 244u);
      mb.add_oriented_box(orig, brx, uy, bfz, -0.5f * bk.w - 0.0008f, 0.0032f, -0.012f,
                          -0.5f * bk.w + 0.0012f, bk.h - 0.0032f, 0.012f,
                          kBrushedChromeBrass, 0.24f, 246u);
      sy_cur += bk.h;
    }
    // Satin-brass rotary reading-lamp dimmer switch knob seated neatly beside the bedside lamp base.
    mb.add_elliptical_lathe_closed(
        0.506f, 7.110f,
        {{y0, 0.0f, 0.0f}, {y0, 0.0125f, 0.0125f}, {y0 + 0.010f, 0.0115f, 0.0115f},
         {y0 + 0.018f, 0.0085f, 0.0085f}, {y0 + 0.018f, 0.0f, 0.0f}},
        14, kBrushedChromeBrass, 0.24f, 246u);
  }
}

// ============================================================================
// 6. Plush Double-Folded Cable-Knit Throw Blanket over Sofa Armrest
// ============================================================================

inline void append_knitted_armrest_throw(ApartmentMeshBuilder& mb,
                                         float x0, float x1,
                                         float y_arm_top,
                                         float z_inner, float z_outer,
                                         float drop_outer, float drop_inner,
                                         float u_tag = 0.78f) {
  using namespace apartment_mat;
  constexpr int kNu = 24;
  constexpr int kNv = 34;
  const int w = kNu + 1;
  const int h = kNv + 1;

  auto eval_throw = [&](float u, float v, float extra_y, float extra_z_out) -> F3 {
    const float x = x0 + (x1 - x0) * u;
    const float cable_rib = 0.0034f * std::sin(u * 10.0f * kPi + 0.45f * std::sin(v * 6.0f * kPi));
    const float knit_ripple = (0.0080f * std::sin(u * 4.0f * kPi + 0.35f) +
                               0.0038f * std::cos(u * 7.0f * kPi - 0.5f)) * std::sin(v * kPi);
    const float hem_scallop = 0.010f * std::sin(u * 3.0f * kPi + 0.4f);
    float y = y_arm_top + 0.015f;
    float z = 0.5f * (z_inner + z_outer);
    if (v < 0.24f) {
      const float s = v / 0.24f;
      z = z_inner - 0.012f + 0.018f * s * s - 0.004f * knit_ripple - cable_rib * 0.5f;
      y = (y_arm_top - drop_inner) + (drop_inner + 0.015f) * s;
    } else if (v <= 0.56f) {
      const float s = (v - 0.24f) / 0.32f;
      z = (z_inner + 0.006f) + (z_outer - z_inner) * s;
      y = y_arm_top + 0.015f + 0.016f * std::sin(s * kPi) + 0.0035f * std::sin(u * 3.0f * kPi) + cable_rib;
    } else {
      const float s = (v - 0.56f) / 0.44f;
      const float flare = std::sin(std::min(1.0f, s * 1.30f) * kHalfPi);
      z = (z_outer + 0.006f) + (0.022f + extra_z_out) * flare + knit_ripple + cable_rib;
      y = (y_arm_top + 0.015f) - (drop_outer + hem_scallop * s) * s;
    }
    return {x, y + extra_y, z};
  };

  std::vector<F3> pt(static_cast<size_t>(w * h));
  std::vector<F3> pb(static_cast<size_t>(w * h));
  std::vector<uint8_t> ao_t(static_cast<size_t>(w * h), 240u);
  std::vector<uint8_t> ao_b(static_cast<size_t>(w * h), 222u);

  for (int iv = 0; iv <= kNv; ++iv) {
    const float v = static_cast<float>(iv) / static_cast<float>(kNv);
    for (int iu = 0; iu <= kNu; ++iu) {
      const float u = static_cast<float>(iu) / static_cast<float>(kNu);
      const size_t idx = static_cast<size_t>(iv * w + iu);
      pt[idx] = eval_throw(u, v, 0.0f, 0.0f);
      // Subtle cable-knit trough cavity AO emphasizing sculptural chunky wool ribs.
      const float rib_shade = std::sin(u * 10.0f * kPi + 0.45f * std::sin(v * 6.0f * kPi));
      ao_t[idx] = static_cast<uint8_t>(std::clamp(236 + static_cast<int>(10.0f * rib_shade), 220, 248));
    }
  }
  for (int iv = 0; iv <= kNv; ++iv) {
    for (int iu = 0; iu <= kNu; ++iu) {
      const size_t idx = static_cast<size_t>(iv * w + iu);
      const F3 du = sub3(pt[static_cast<size_t>(iv * w + std::min(kNu, iu + 1))],
                         pt[static_cast<size_t>(iv * w + std::max(0, iu - 1))]);
      const F3 dv = sub3(pt[static_cast<size_t>(std::min(kNv, iv + 1) * w + iu)],
                         pt[static_cast<size_t>(std::max(0, iv - 1) * w + iu)]);
      const F3 n_out = norm3(cross3(dv, du), {0.0f, 1.0f, 0.0f});
      pb[idx] = sub3(pt[idx], mul3(n_out, 0.015f));
    }
  }
  emit_two_sided_grid_ao(mb, w, h, pt, pb, ao_t, ao_b, kWovenRugTowel, u_tag, false);

  // Sculpted upper folded-back blanket cuff resting casually across the top & outer shoulder.
  {
    constexpr int kCu = 18;
    constexpr int kCv = 16;
    const int cw = kCu + 1;
    const int ch = kCv + 1;
    std::vector<F3> ct(static_cast<size_t>(cw * ch));
    std::vector<F3> cb(static_cast<size_t>(cw * ch));
    std::vector<uint8_t> cao_t(static_cast<size_t>(cw * ch), 244u);
    std::vector<uint8_t> cao_b(static_cast<size_t>(cw * ch), 228u);
    for (int iv = 0; iv <= kCv; ++iv) {
      const float sv = static_cast<float>(iv) / static_cast<float>(kCv);
      const float v = 0.28f + 0.42f * sv;
      for (int iu = 0; iu <= kCu; ++iu) {
        const float su = static_cast<float>(iu) / static_cast<float>(kCu);
        const float u = 0.08f + 0.84f * su;
        const F3 base = eval_throw(u, v, 0.017f, 0.015f);
        ct[static_cast<size_t>(iv * cw + iu)] = {base[0], base[1] + 0.0045f * std::sin(sv * kPi), base[2]};
      }
    }
    for (int iv = 0; iv <= kCv; ++iv) {
      for (int iu = 0; iu <= kCu; ++iu) {
        const size_t idx = static_cast<size_t>(iv * cw + iu);
        const F3 du = sub3(ct[static_cast<size_t>(iv * cw + std::min(kCu, iu + 1))],
                           ct[static_cast<size_t>(iv * cw + std::max(0, iu - 1))]);
        const F3 dv = sub3(ct[static_cast<size_t>(std::min(kCv, iv + 1) * cw + iu)],
                           ct[static_cast<size_t>(std::max(0, iv - 1) * cw + iu)]);
        const F3 n_out = norm3(cross3(dv, du), {0.0f, 1.0f, 0.0f});
        cb[idx] = sub3(ct[idx], mul3(n_out, 0.012f));
      }
    }
    emit_two_sided_grid_ao(mb, cw, ch, ct, cb, cao_t, cao_b, kWovenRugTowel, u_tag, false);
  }

  // Thirteen knotted twisted-yarn fringe tassels along the outer bottom hem with organic sway.
  for (int t = 0; t < 13; ++t) {
    const float u = 0.04f + 0.92f * (static_cast<float>(t) / 12.0f);
    const F3 hem_pt = eval_throw(u, 1.0f, 0.0f, 0.0f);
    const float sway = ((t % 2 == 0) ? 1.0f : -1.0f) * (0.004f + 0.003f * static_cast<float>(t % 3));
    const float drop_len = 0.044f + 0.010f * static_cast<float>((t * 2) % 3);
    const F3 t0{hem_pt[0], hem_pt[1] + 0.006f, hem_pt[2] - 0.006f};
    const F3 t1{hem_pt[0] + sway, std::max(kApartmentFloorSurfaceY + 0.03f, hem_pt[1] - drop_len), hem_pt[2] - 0.004f};
    mb.add_tapered_tube_path({t0, t1}, {0.0044f, 0.0026f}, 6, kWovenRugTowel, u_tag, 234u);
    mb.add_ellipsoid(t0, 0.0060f, 0.0060f, 0.0060f, 4, 8, kWovenRugTowel, u_tag, 238u);
  }
}

}  // namespace bs::scene::detail::microprops
