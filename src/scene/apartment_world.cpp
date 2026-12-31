// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Hannah's 3D Modern Scandinavian Daylight Apartment World (`bs::scene`).
 *
 * Strict 1:1 real-world metric scale (10.0 m x 7.5 m x 2.80 m = 75.0 m^2):
 *   - All geometry is watertight, outward-wound (CCW front faces), finite,
 *     and clamped strictly within [0..10.0] x [0..2.80] x [0..7.5] m.
 *   - Stamps every vertex with dedicated photorealistic interior material IDs
 *     (`apartment_mat` 240..254) for path-tracer & WebGL2 rendering.
 *   - Uses `bs::parallel_for_range` to synthesize the 8 logical mesh groups
 *     concurrently into deterministic output slots.
 *   - Strictly English ASCII only. Never uses unary `-` on 3D vector types.
 */
#include "scene/apartment_world.h"
#include "scene/apartment_decor_details.h"
#include "scene/apartment_twin_wing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "core/parallel_for.h"

namespace bs::scene {

namespace detail {

namespace {

void add_profiled_baseboard_z(ApartmentMeshBuilder& mb, float x0, float x1, float fy,
                              float z_wall, bool faces_pos_z) {
  if (x1 <= x0 + 0.01f) return;
  const float d0 = 0.018f, d1 = 0.011f;
  const float z_a0 = faces_pos_z ? z_wall : (z_wall - d0);
  const float z_a1 = faces_pos_z ? (z_wall + d0) : z_wall;
  const float z_b0 = faces_pos_z ? z_wall : (z_wall - d1);
  const float z_b1 = faces_pos_z ? (z_wall + d1) : z_wall;
  mb.add_box(x0, fy, z_a0, x1, fy + 0.074f, z_a1, apartment_mat::kWallPlasterFine, 0.94f, 228u);
  mb.add_box(x0, fy + 0.074f, z_b0, x1, fy + 0.090f, z_b1, apartment_mat::kWallPlasterFine, 0.96f, 234u);
}

void add_profiled_baseboard_x(ApartmentMeshBuilder& mb, float z0, float z1, float fy,
                              float x_wall, bool faces_pos_x) {
  if (z1 <= z0 + 0.01f) return;
  const float d0 = 0.018f, d1 = 0.011f;
  const float x_a0 = faces_pos_x ? x_wall : (x_wall - d0);
  const float x_a1 = faces_pos_x ? (x_wall + d0) : x_wall;
  const float x_b0 = faces_pos_x ? x_wall : (x_wall - d1);
  const float x_b1 = faces_pos_x ? (x_wall + d1) : x_wall;
  mb.add_box(x_a0, fy, z0, x_a1, fy + 0.074f, z1, apartment_mat::kWallPlasterFine, 0.94f, 228u);
  mb.add_box(x_b0, fy + 0.074f, z0, x_b1, fy + 0.090f, z1, apartment_mat::kWallPlasterFine, 0.96f, 234u);
}

void add_recessed_window_z(ApartmentMeshBuilder& mb, float x0, float x1, float y0, float y1,
                           float z_out, float z_in, int mullions) {
  const float fw = 0.042f, zm = z_out + 0.048f;
  // Deep matte-black anodized perimeter frame & inner recessed sash
  mb.add_box(x0, y0, z_out, x1, y0 + fw, z_in - 0.018f, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(x0, y1 - fw, z_out, x1, y1, z_in - 0.018f, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(x0, y0 + fw, z_out, x0 + fw, y1 - fw, z_in - 0.018f, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(x1 - fw, y0 + fw, z_out, x1, y1 - fw, z_in - 0.018f, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  // Deep beveled Scandinavian oak interior windowsill
  mb.add_rounded_box(x0 - 0.025f, y0 - 0.024f, z_in - 0.055f, x1 + 0.025f, y0 + 0.010f, z_in + 0.040f,
                     0.008f, 0.004f, 2, apartment_mat::kTurnedOakWood, 0.66f, 238u);
  // Clean single-sheet thin clear architectural glass (8 mm thick, zero coplanar mullion overlap!)
  const float span = (x1 - fw) - (x0 + fw);
  const float m_half = 0.013f;
  const int panes = mullions + 1;
  for (int p = 0; p < panes; ++p) {
    const float px0 = (p == 0) ? (x0 + fw) : (x0 + (x1 - x0) * static_cast<float>(p) / static_cast<float>(panes) + m_half);
    const float px1 = (p + 1 == panes) ? (x1 - fw) : (x0 + (x1 - x0) * static_cast<float>(p + 1) / static_cast<float>(panes) - m_half);
    if (px1 > px0 + 0.01f && span > 0.05f) {
      mb.add_box(px0, y0 + fw, zm - 0.004f, px1, y1 - fw, zm + 0.004f,
                 apartment_mat::kClearArchGlass, 0.50f, 250u);
    }
  }
  for (int m = 1; m <= mullions; ++m) {
    const float mx = x0 + (x1 - x0) * static_cast<float>(m) / static_cast<float>(panes);
    mb.add_box(mx - m_half, y0 + fw, z_out + 0.012f, mx + m_half, y1 - fw, z_in - 0.028f,
               apartment_mat::kDarkAnodizedMetal, 0.28f, 224u);
  }
}

void add_recessed_window_x(ApartmentMeshBuilder& mb, float z0, float z1, float y0, float y1,
                           float x_out, float x_in, int mullions, bool sill_pos_x) {
  const float fw = 0.042f;
  const float xm = sill_pos_x ? (x_out + 0.048f) : (x_in - 0.048f);
  const float fx0 = sill_pos_x ? x_out : (x_out + 0.018f);
  const float fx1 = sill_pos_x ? (x_in - 0.018f) : x_in;
  mb.add_box(fx0, y0, z0, fx1, y0 + fw, z1, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(fx0, y1 - fw, z0, fx1, y1, z1, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(fx0, y0 + fw, z0, fx1, y1 - fw, z0 + fw, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  mb.add_box(fx0, y0 + fw, z1 - fw, fx1, y1 - fw, z1, apartment_mat::kDarkAnodizedMetal, 0.28f, 226u);
  // Deep oak interior windowsill projecting inward
  const float sx0 = sill_pos_x ? (x_in - 0.055f) : (x_out - 0.040f);
  const float sx1 = sill_pos_x ? (x_in + 0.040f) : (x_out + 0.055f);
  mb.add_rounded_box(sx0, y0 - 0.024f, z0 - 0.025f, sx1, y0 + 0.010f, z1 + 0.025f,
                     0.008f, 0.004f, 2, apartment_mat::kTurnedOakWood, 0.66f, 238u);
  const float m_half = 0.013f;
  const int panes = mullions + 1;
  for (int p = 0; p < panes; ++p) {
    const float pz0 = (p == 0) ? (z0 + fw) : (z0 + (z1 - z0) * static_cast<float>(p) / static_cast<float>(panes) + m_half);
    const float pz1 = (p + 1 == panes) ? (z1 - fw) : (z0 + (z1 - z0) * static_cast<float>(p + 1) / static_cast<float>(panes) - m_half);
    if (pz1 > pz0 + 0.01f) {
      mb.add_box(xm - 0.004f, y0 + fw, pz0, xm + 0.004f, y1 - fw, pz1,
                 apartment_mat::kClearArchGlass, 0.50f, 250u);
    }
  }
  for (int m = 1; m <= mullions; ++m) {
    const float mz = z0 + (z1 - z0) * static_cast<float>(m) / static_cast<float>(panes);
    mb.add_box(fx0 + 0.012f, y0 + fw, mz - m_half, fx1 - 0.012f, y1 - fw, mz + m_half,
               apartment_mat::kDarkAnodizedMetal, 0.28f, 224u);
  }
}

void add_curtain_rod_z(ApartmentMeshBuilder& mb, float x0, float x1, float y_rod, float z_rod, float z_wall) {
  mb.add_tube_path({{x0, y_rod, z_rod}, {x1, y_rod, z_rod}}, 0.010f, 10,
                   apartment_mat::kDarkAnodizedMetal, 0.26f, 230u);
  mb.add_ellipsoid({x0 - 0.014f, y_rod, z_rod}, 0.018f, 0.018f, 0.018f, 6, 10,
                   apartment_mat::kBrushedChromeBrass, 0.24f, 238u);
  mb.add_ellipsoid({x1 + 0.014f, y_rod, z_rod}, 0.018f, 0.018f, 0.018f, 6, 10,
                   apartment_mat::kBrushedChromeBrass, 0.24f, 238u);
  for (float bx : {x0 + 0.12f, 0.5f * (x0 + x1), x1 - 0.12f}) {
    mb.add_tube_path({{bx, y_rod, z_wall}, {bx, y_rod, z_rod}}, 0.007f, 8,
                     apartment_mat::kBrushedChromeBrass, 0.24f, 234u);
  }
}

void add_curtain_rod_x(ApartmentMeshBuilder& mb, float z0, float z1, float y_rod, float x_rod, float x_wall) {
  mb.add_tube_path({{x_rod, y_rod, z0}, {x_rod, y_rod, z1}}, 0.010f, 10,
                   apartment_mat::kDarkAnodizedMetal, 0.26f, 230u);
  mb.add_ellipsoid({x_rod, y_rod, z0 - 0.014f}, 0.018f, 0.018f, 0.018f, 6, 10,
                   apartment_mat::kBrushedChromeBrass, 0.24f, 238u);
  mb.add_ellipsoid({x_rod, y_rod, z1 + 0.014f}, 0.018f, 0.018f, 0.018f, 6, 10,
                   apartment_mat::kBrushedChromeBrass, 0.24f, 238u);
  for (float bz : {z0 + 0.12f, 0.5f * (z0 + z1), z1 - 0.12f}) {
    mb.add_tube_path({{x_wall, y_rod, bz}, {x_rod, y_rod, bz}}, 0.007f, 8,
                     apartment_mat::kBrushedChromeBrass, 0.24f, 234u);
  }
}

void add_ceiling_downlight(ApartmentMeshBuilder& mb, float cx, float cz, float cy) {
  // Recessed matte-black architectural trim ring + warm 2900K emissive diffuser lens (`u > 0.82`)
  mb.add_oval_ring_oriented({cx, cy - 0.014f, cz}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                            0.0f, 0.0f, 0.014f, 0.068f, 0.068f, 0.048f, 0.048f, 18,
                            apartment_mat::kDarkAnodizedMetal, 0.28f);
  mb.add_vertical_frustum(cx, cz, cy - 0.012f, cy, 0.047f, 0.047f, 16,
                          apartment_mat::kWarmPracticalLamp, 0.88f, 255u);
}

void add_recessed_ceiling_cove(ApartmentMeshBuilder& mb, float x0, float z0, float x1, float z1, float cy) {
  // Slim matte architectural ceiling slot bezel framing a warm 2900K spa linear light diffuser
  const float fw = 0.016f;
  mb.add_box(x0 - fw, cy - 0.014f, z0 - fw, x1 + fw, cy, z0, apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);
  mb.add_box(x0 - fw, cy - 0.014f, z1, x1 + fw, cy, z1 + fw, apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);
  mb.add_box(x0 - fw, cy - 0.014f, z0, x0, cy, z1, apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);
  mb.add_box(x1, cy - 0.014f, z0, x1 + fw, cy, z1, apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);
  mb.add_box(x0, cy - 0.010f, z0, x1, cy, z1, apartment_mat::kWarmPracticalLamp, 0.90f, 255u);
}

void add_flat_rounded_mirror_z(ApartmentMeshBuilder& mb, float x0, float y0, float z0,
                               float x1, float y1, float z1, float corner_r, int corner_segs) {
  // Optically flat watertight rounded-rectangle mirror glass with exact (0,0,+1) front normal
  // (split hard-edge perimeter prevents smooth normal blending from warping mirror reflections).
  if (x1 <= x0 + 1e-4f || y1 <= y0 + 1e-4f || z1 <= z0 + 1e-4f || corner_segs < 2) return;
  const float cx = 0.5f * (x0 + x1), cy = 0.5f * (y0 + y1);
  const float hx = 0.5f * (x1 - x0), hy = 0.5f * (y1 - y0);
  const float r = std::min({corner_r, 0.45f * hx, 0.45f * hy});
  const int segs = 4 * corner_segs;
  const float qx[4] = {1.0f, -1.0f, -1.0f, 1.0f};
  const float qy[4] = {-1.0f, -1.0f, 1.0f, 1.0f};
  std::vector<F2> perim(static_cast<size_t>(segs));
  std::vector<F2> pnrm(static_cast<size_t>(segs));
  for (int q = 0; q < 4; ++q) {
    const float qcx = cx + qx[q] * (hx - r), qcy = cy + qy[q] * (hy - r);
    for (int j = 0; j < corner_segs; ++j) {
      const float a = (static_cast<float>(q) + (static_cast<float>(j) + 0.5f) / static_cast<float>(corner_segs)) * kHalfPi;
      const float ca = std::cos(a), sa = std::sin(a);
      const size_t idx = static_cast<size_t>(q * corner_segs + j);
      perim[idx] = {qcx + r * ca, qcy - r * sa};
      pnrm[idx] = {ca, -sa};
    }
  }
  const uint8_t m = apartment_mat::kSilveredMirror;
  const uint32_t fc = mb.push_vertex({cx, cy, z1}, {0.0f, 0.0f, 1.0f}, m, {0.50f, 0.50f}, 252u);
  const uint32_t bc = mb.push_vertex({cx, cy, z0}, {0.0f, 0.0f, -1.0f}, m, {0.50f, 0.50f}, 238u);
  std::vector<uint32_t> rf(static_cast<size_t>(segs)), rb(static_cast<size_t>(segs));
  std::vector<uint32_t> sf(static_cast<size_t>(segs)), sb(static_cast<size_t>(segs));
  for (int i = 0; i < segs; ++i) {
    const auto& p = perim[static_cast<size_t>(i)];
    const auto& n = pnrm[static_cast<size_t>(i)];
    rf[static_cast<size_t>(i)] = mb.push_vertex({p[0], p[1], z1}, {0.0f, 0.0f, 1.0f}, m, {0.50f, 1.0f}, 252u);
    rb[static_cast<size_t>(i)] = mb.push_vertex({p[0], p[1], z0}, {0.0f, 0.0f, -1.0f}, m, {0.50f, 0.0f}, 238u);
    sf[static_cast<size_t>(i)] = mb.push_vertex({p[0], p[1], z1}, {n[0], n[1], 0.0f}, m, {0.50f, 1.0f}, 244u);
    sb[static_cast<size_t>(i)] = mb.push_vertex({p[0], p[1], z0}, {n[0], n[1], 0.0f}, m, {0.50f, 0.0f}, 240u);
  }
  for (int i = 0; i < segs; ++i) {
    const int ni = (i + 1) % segs;
    mb.push_tri_idx(fc, rf[static_cast<size_t>(ni)], rf[static_cast<size_t>(i)]);
    mb.push_tri_idx(bc, rb[static_cast<size_t>(i)], rb[static_cast<size_t>(ni)]);
    mb.push_tri_idx(sb[static_cast<size_t>(i)], sf[static_cast<size_t>(i)], sf[static_cast<size_t>(ni)]);
    mb.push_tri_idx(sb[static_cast<size_t>(i)], sf[static_cast<size_t>(ni)], sb[static_cast<size_t>(ni)]);
  }
}

void add_shaker_door_leaf(ApartmentMeshBuilder& mb, const F3& pivot, const F3& rx, const F3& uy, const F3& fz,
                          float width, float height, uint8_t wood_mat) {
  // Recessed 3-panel shaker door constructed with distinct stiles, rails & inset panels
  const float st = 0.095f;
  // Core inner panel slab (22 mm thick)
  mb.add_oriented_box(pivot, rx, uy, fz, st, 0.01f, -0.011f, width - st, height - 0.01f, 0.011f,
                      wood_mat, 0.56f, 236u);
  // Left & right full-height vertical stiles (40 mm thick)
  mb.add_oriented_box(pivot, rx, uy, fz, 0.0f, 0.005f, -0.020f, st, height, 0.020f, wood_mat, 0.52f, 236u);
  mb.add_oriented_box(pivot, rx, uy, fz, width - st, 0.005f, -0.020f, width, height, 0.020f, wood_mat, 0.52f, 236u);
  // Bottom, lower-mid, upper-mid & top horizontal rails (40 mm thick)
  mb.add_oriented_box(pivot, rx, uy, fz, st, 0.005f, -0.020f, width - st, 0.16f, 0.020f, wood_mat, 0.52f, 234u);
  mb.add_oriented_box(pivot, rx, uy, fz, st, 0.72f, -0.020f, width - st, 0.82f, 0.020f, wood_mat, 0.52f, 236u);
  mb.add_oriented_box(pivot, rx, uy, fz, st, 1.38f, -0.020f, width - st, 1.48f, 0.020f, wood_mat, 0.52f, 236u);
  mb.add_oriented_box(pivot, rx, uy, fz, st, height - 0.12f, -0.020f, width - st, height, 0.020f, wood_mat, 0.52f, 236u);
  // Satin brushed-brass lever handles & rose escutcheons on both faces (`u < 0.35` -> satin brass)
  const float hx = width - 0.060f, hy = 1.035f;
  mb.add_oriented_box(pivot, rx, uy, fz, hx - 0.026f, hy - 0.026f, -0.028f, hx + 0.026f, hy + 0.026f, 0.028f,
                      apartment_mat::kBrushedChromeBrass, 0.24f, 242u);
  for (float sgn : {-1.0f, 1.0f}) {
    mb.add_oriented_box(pivot, rx, uy, fz, hx - 0.010f, hy - 0.010f, std::min(0.0f, sgn * 0.062f),
                        hx + 0.010f, hy + 0.010f, std::max(0.0f, sgn * 0.062f),
                        apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
    const float lz0 = (sgn > 0.0f) ? 0.048f : -0.066f;
    const float lz1 = (sgn > 0.0f) ? 0.066f : -0.048f;
    mb.add_oriented_box(pivot, rx, uy, fz, hx - 0.125f, hy - 0.011f, lz0, hx + 0.012f, hy + 0.011f, lz1,
                        apartment_mat::kBrushedChromeBrass, 0.24f, 246u);
  }
}

}  // namespace

// ============================================================================
// Group 0 Detail Builder: Architectural Shell, Windows, Curtains, Lights, Doors
// ============================================================================

void append_architectural_shell_details(ApartmentMeshBuilder& mb, const ApartmentDynamicState& state) {
  const float fy = kApartmentFloorSurfaceY, cy = kApartmentInteriorCeilingY, wt = kApartmentExteriorWallThick;
  const float dh = fy + kApartmentDoorHeightM;

  // 1. Wide-plank oak parquet floor (Living/Kitchen/Bedroom) & honed limestone bathroom floor
  mb.add_box(0.0f, 0.0f, 0.0f, 10.0f, fy, 4.50f, apartment_mat::kOakParquetFloor, 0.58f, 242u);
  mb.add_box(0.0f, 0.0f, 4.50f, 5.40f, fy, 7.50f, apartment_mat::kOakParquetFloor, 0.58f, 242u);
  mb.add_box(5.40f, 0.0f, 4.50f, 10.0f, fy, 7.50f, apartment_mat::kLimestoneTile, 0.52f, 242u);
  // Brushed satin brass floor transition bar at Bathroom doorway
  mb.add_box(kBathDoorMinX, fy, 4.48f, kBathDoorMaxX, fy + 0.004f, 4.52f,
             apartment_mat::kBrushedChromeBrass, 0.24f, 242u);

  // 2. Eggshell architectural plaster ceiling + 8 recessed circular downlights + woven dining pendant
  mb.add_box(0.0f, cy, 0.0f, 10.0f, kApartmentCeilingY, 7.50f, apartment_mat::kWallPlasterFine, 0.94f, 244u);
  const std::array<F2, 8> downlights{{{2.20f, 1.85f}, {4.45f, 2.35f}, {7.75f, 1.65f}, {8.85f, 1.65f},
                                      {1.75f, 6.00f}, {3.65f, 6.00f}, {6.80f, 5.75f}, {8.55f, 5.75f}}};
  for (const auto& dl : downlights) add_ceiling_downlight(mb, dl[0], dl[1], cy);
  // Warm 2900K recessed spa ceiling coves brightening the bathroom vanity & walk-in rain shower
  add_recessed_ceiling_cove(mb, 6.40f, 4.96f, 8.60f, 5.14f, cy);
  add_recessed_ceiling_cove(mb, 9.00f, 6.56f, 9.56f, 7.14f, cy);

  // Sculpted woven dining pendant lamp hanging over oak dining table (8.42, 3.65)
  const float px = 8.42f, pz = 3.65f;
  mb.add_vertical_frustum(px, pz, cy - 0.028f, cy, 0.062f, 0.062f, 16, apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);
  mb.add_vertical_frustum(px, pz, 1.98f, cy - 0.028f, 0.005f, 0.005f, 8, apartment_mat::kDarkAnodizedMetal, 0.28f, 230u);
  mb.add_vertical_frustum(px, pz, 1.95f, 2.01f, 0.036f, 0.022f, 14, apartment_mat::kTurnedOakWood, 0.64f, 238u);
  mb.add_elliptical_lathe_closed(
      px, pz,
      {{1.72f, 0.0f, 0.0f}, {1.72f, 0.225f, 0.225f}, {1.82f, 0.240f, 0.240f},
       {1.92f, 0.185f, 0.185f}, {1.97f, 0.070f, 0.070f}, {1.97f, 0.056f, 0.056f},
       {1.91f, 0.168f, 0.168f}, {1.82f, 0.222f, 0.222f}, {1.735f, 0.208f, 0.208f}, {1.735f, 0.0f, 0.0f}},
      24, apartment_mat::kWovenRugTowel, 0.56f, 240u);
  mb.add_ellipsoid({px, 1.81f, pz}, 0.055f, 0.065f, 0.055f, 8, 14, apartment_mat::kWarmPracticalLamp, 0.80f, 255u);

  // 3. Exterior plaster walls with recessed architectural windows (North, West, East, South)
  mb.add_box(0.0f, fy, 0.0f, 1.80f, cy, wt, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(1.80f, fy, 0.0f, 5.60f, 0.78f, wt, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  mb.add_box(1.80f, 2.46f, 0.0f, 5.60f, cy, wt, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  add_recessed_window_z(mb, 1.80f, 5.60f, 0.78f, 2.46f, 0.0f, wt, 2);
  // North wall around recessed Apartment Entry Door niche (x = 5.68..6.54, y = fy..dh)
  mb.add_box(5.60f, fy, 0.0f, 5.68f, cy, wt, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(5.68f, fy, 0.0f, 6.54f, dh, 0.055f, apartment_mat::kWallPlasterFine, 0.86f, 224u);
  mb.add_box(5.68f, dh, 0.0f, 6.54f, cy, wt, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  mb.add_box(6.54f, fy, 0.0f, 7.30f, cy, wt, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(7.30f, fy, 0.0f, 8.80f, 1.05f, wt, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  mb.add_box(7.30f, 2.42f, 0.0f, 8.80f, cy, wt, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  add_recessed_window_z(mb, 7.30f, 8.80f, 1.05f, 2.42f, 0.0f, wt, 1);
  mb.add_box(8.80f, fy, 0.0f, 10.0f, cy, wt, apartment_mat::kWallPlasterFine, 0.88f, 234u);

  mb.add_box(0.0f, fy, wt, wt, cy, 1.00f, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(0.0f, fy, 1.00f, wt, 0.78f, 3.20f, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  mb.add_box(0.0f, 2.46f, 1.00f, wt, cy, 3.20f, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  add_recessed_window_x(mb, 1.00f, 3.20f, 0.78f, 2.46f, 0.0f, wt, 1, true);
  mb.add_box(0.0f, fy, 3.20f, wt, cy, 5.10f, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(0.0f, fy, 5.10f, wt, 0.84f, 6.70f, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  mb.add_box(0.0f, 2.44f, 5.10f, wt, cy, 6.70f, apartment_mat::kWallPlasterFine, 0.88f, 232u);
  add_recessed_window_x(mb, 5.10f, 6.70f, 0.84f, 2.44f, 0.0f, wt, 1, true);
  mb.add_box(0.0f, fy, 6.70f, wt, cy, 7.50f, apartment_mat::kWallPlasterFine, 0.88f, 234u);

  // East party wall with clean framed Wanddurchbruch opening (`z = 2.80..4.40, y = fy..2.20`)
  mb.add_box(10.0f - wt, fy, wt, 10.0f, cy, kWanddurchbruchZMin, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(10.0f - wt, kWanddurchbruchHeightY, kWanddurchbruchZMin, 10.0f, cy, kWanddurchbruchZMax,
             apartment_mat::kWallPlasterFine, 0.88f, 232u);
  mb.add_box(10.0f - wt, fy, kWanddurchbruchZMax, 10.0f, cy, 5.40f, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(10.0f - wt, fy, 5.40f, 10.0f, 1.72f, 6.60f, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(10.0f - wt, 2.42f, 5.40f, 10.0f, cy, 6.60f, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  add_recessed_window_x(mb, 5.40f, 6.60f, 1.72f, 2.42f, 10.0f - wt, 10.0f, 1, false);
  mb.add_box(10.0f - wt, fy, 6.60f, 10.0f, cy, 7.50f, apartment_mat::kWallPlasterFine, 0.88f, 234u);
  mb.add_box(wt, fy, 7.50f - wt, 10.0f - wt, cy, 7.50f, apartment_mat::kWallPlasterFine, 0.88f, 232u);

  // 4. Floor-to-ceiling pleated warm-ivory linen curtains (`u >= 0.82` -> warm ivory sheer linen)
  add_curtain_rod_z(mb, 1.44f, 5.62f, 2.62f, 0.205f, wt);
  mb.add_pleated_curtain(1.48f, 0.205f, 1.98f, 0.205f, fy + 0.012f, 2.60f, 4, 0.028f, 0.011f,
                         apartment_mat::kLinenFabric, 0.84f, 238u);
  mb.add_pleated_curtain(5.12f, 0.205f, 5.60f, 0.205f, fy + 0.012f, 2.60f, 4, 0.028f, 0.011f,
                         apartment_mat::kLinenFabric, 0.84f, 238u);
  // West Living window curtains (strictly outside sofa arms z = 1.15..3.15!)
  add_curtain_rod_x(mb, 0.76f, 3.64f, 2.62f, 0.198f, wt);
  mb.add_pleated_curtain(0.198f, 0.78f, 0.198f, 1.12f, fy + 0.012f, 2.60f, 3, 0.026f, 0.011f,
                         apartment_mat::kLinenFabric, 0.84f, 238u);
  mb.add_pleated_curtain(0.198f, 3.22f, 0.198f, 3.62f, fy + 0.012f, 2.60f, 3, 0.026f, 0.011f,
                         apartment_mat::kLinenFabric, 0.84f, 238u);
  // West Bedroom window floor-to-ceiling curtains (behind nightstands x >= 0.25, outside headboard!)
  add_curtain_rod_x(mb, 4.74f, 7.26f, 2.62f, 0.190f, wt);
  mb.add_pleated_curtain(0.190f, 4.76f, 0.190f, 5.14f, fy + 0.012f, 2.60f, 3, 0.024f, 0.010f,
                         apartment_mat::kLinenFabric, 0.86f, 238u);
  mb.add_pleated_curtain(0.190f, 6.86f, 0.190f, 7.24f, fy + 0.012f, 2.60f, 3, 0.024f, 0.010f,
                         apartment_mat::kLinenFabric, 0.86f, 238u);
  // East Bathroom clerestory rod + pleated linen side panels & Kitchen tailored Roman shade valance
  add_curtain_rod_x(mb, 5.34f, 6.66f, 2.48f, 9.812f, 10.0f - wt);
  mb.add_pleated_curtain(9.812f, 5.36f, 9.812f, 5.58f, 1.66f, 2.46f, 2, 0.018f, 0.009f,
                         apartment_mat::kLinenFabric, 0.86f, 240u);
  mb.add_pleated_curtain(9.812f, 6.42f, 9.812f, 6.64f, 1.66f, 2.46f, 2, 0.018f, 0.009f,
                         apartment_mat::kLinenFabric, 0.86f, 240u);
  mb.add_rounded_box(7.28f, 2.26f, wt + 0.005f, 8.82f, 2.44f, wt + 0.048f, 0.010f, 0.004f, 2,
                     apartment_mat::kLinenFabric, 0.86f, 240u);

  // 5. Interior partition walls (exact 0.90 m x 2.10 m Bedroom & Bathroom doorways)
  mb.add_box(wt, fy, 4.44f, kBedDoorMinX, cy, 4.56f, apartment_mat::kWallPlasterFine, 0.90f, 234u);
  mb.add_box(kBedDoorMinX, dh, 4.44f, kBedDoorMaxX, cy, 4.56f, apartment_mat::kWallPlasterFine, 0.90f, 232u);
  mb.add_box(kBedDoorMaxX, fy, 4.44f, kBathDoorMinX, cy, 4.56f, apartment_mat::kWallPlasterFine, 0.90f, 234u);
  mb.add_box(kBathDoorMinX, dh, 4.44f, kBathDoorMaxX, cy, 4.56f, apartment_mat::kWallPlasterFine, 0.90f, 232u);
  mb.add_box(kBathDoorMaxX, fy, 4.44f, 10.0f - wt, cy, 4.56f, apartment_mat::kWallPlasterFine, 0.90f, 234u);
  mb.add_box(5.34f, fy, 4.56f, 5.46f, cy, 7.50f - wt, apartment_mat::kWallPlasterFine, 0.90f, 234u);
  mb.add_box(6.62f, fy, wt, 6.74f, cy, 0.82f, apartment_mat::kWallPlasterFine, 0.90f, 232u);

  // 6. Kitchen subway tile backsplash (`kSubwayWallTile = 243`) & Bathroom tiled walls (`242` / `243`)
  mb.add_box(7.46f, kKitchenCounterHeightM, wt, 8.80f, 1.035f, wt + 0.008f, apartment_mat::kSubwayWallTile, 0.88f, 242u);
  mb.add_box(8.80f, kKitchenCounterHeightM, wt, 10.0f - wt - 0.008f, 1.52f, wt + 0.008f,
             apartment_mat::kSubwayWallTile, 0.88f, 242u);
  mb.add_box(10.0f - wt - 0.008f, kKitchenCounterHeightM, wt + 0.008f, 10.0f - wt, 1.54f, 2.60f,
             apartment_mat::kSubwayWallTile, 0.88f, 242u);
  // Bathroom walk-in shower subway tile walls (full splash height y = fy..2.58 m)
  mb.add_box(10.0f - wt - 0.008f, fy, 6.34f, 10.0f - wt, 2.58f, 7.50f - wt,
             apartment_mat::kSubwayWallTile, 0.90f, 244u);
  mb.add_box(8.76f, fy, 7.50f - wt - 0.008f, 10.0f - wt - 0.008f, 2.58f, 7.50f - wt,
             apartment_mat::kSubwayWallTile, 0.90f, 244u);
  // Bathroom lower honed 60x60 limestone wainscoting tiles (y = fy..1.25 m outside shower)
  mb.add_box(5.46f, fy, 4.56f, 5.467f, 1.25f, 7.50f - wt - 0.007f, apartment_mat::kLimestoneTile, 0.54f, 238u);
  mb.add_box(kBathDoorMaxX + 0.04f, fy, 4.56f, 10.0f - wt - 0.007f, 1.25f, 4.567f, apartment_mat::kLimestoneTile, 0.54f, 238u);
  mb.add_box(5.467f, fy, 7.50f - wt - 0.007f, 8.76f, 1.25f, 7.50f - wt, apartment_mat::kLimestoneTile, 0.54f, 238u);
  mb.add_box(10.0f - wt - 0.007f, fy, 4.567f, 10.0f - wt, 1.25f, 6.34f, apartment_mat::kLimestoneTile, 0.54f, 238u);

  // 7. Profiled 90 mm baseboards around interior Living, Kitchenette & Bedroom walls
  add_profiled_baseboard_z(mb, wt, 5.64f, fy, wt, true);
  add_profiled_baseboard_x(mb, wt, 4.44f, fy, wt, true);
  add_profiled_baseboard_z(mb, wt, kBedDoorMinX - 0.03f, fy, 4.44f, false);
  add_profiled_baseboard_z(mb, kBedDoorMaxX + 0.03f, kBathDoorMinX - 0.03f, fy, 4.44f, false);
  add_profiled_baseboard_z(mb, kBathDoorMaxX + 0.03f, 10.0f - wt, fy, 4.44f, false);
  add_profiled_baseboard_x(mb, 2.60f, kWanddurchbruchZMin - 0.044f, fy, 10.0f - wt, false);
  add_profiled_baseboard_z(mb, wt, kBedDoorMinX - 0.03f, fy, 4.56f, true);
  add_profiled_baseboard_z(mb, kBedDoorMaxX + 0.03f, 5.34f, fy, 4.56f, true);
  add_profiled_baseboard_x(mb, 4.56f, 7.50f - wt, fy, wt, true);
  add_profiled_baseboard_z(mb, wt, 5.34f, fy, 7.50f - wt, false);
  add_profiled_baseboard_x(mb, 4.56f, 7.50f - wt, fy, 5.34f, false);

  // 8. Architectural door casings, recessed Apartment Entry Door & articulated 3-panel Bathroom Door
  auto add_casing = [&](float x0, float x1) {
    mb.add_box(x0 - 0.038f, fy, 4.425f, x0, dh + 0.038f, 4.575f, apartment_mat::kWallPlasterFine, 0.96f, 236u);
    mb.add_box(x1, fy, 4.425f, x1 + 0.038f, dh + 0.038f, 4.575f, apartment_mat::kWallPlasterFine, 0.96f, 236u);
    mb.add_box(x0 - 0.038f, dh, 4.425f, x1 + 0.038f, dh + 0.042f, 4.575f, apartment_mat::kWallPlasterFine, 0.96f, 236u);
  };
  add_casing(kBedDoorMinX, kBedDoorMaxX);
  add_casing(kBathDoorMinX, kBathDoorMaxX);

  // Paneled Apartment Entry Door cleanly set inside recessed North wall niche (x = 5.68..6.54)
  mb.add_box(5.64f, fy, wt, 5.68f, dh + 0.038f, wt + 0.022f, apartment_mat::kWallPlasterFine, 0.96f, 236u);
  mb.add_box(6.54f, fy, wt, 6.58f, dh + 0.038f, wt + 0.022f, apartment_mat::kWallPlasterFine, 0.96f, 236u);
  mb.add_box(5.64f, dh, wt, 6.58f, dh + 0.040f, wt + 0.022f, apartment_mat::kWallPlasterFine, 0.96f, 236u);
  add_shaker_door_leaf(mb, {5.68f, fy, 0.112f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                       0.86f, kApartmentDoorHeightM - 0.01f, apartment_mat::kTurnedOakWood);

  // Articulated 3-panel shaker Bathroom Door swinging inward from west jamb (x = 5.65)
  const float ang = sanitize_float(state.bathroom_door_open_01, 0.0f, 1.0f, 1.0f) * 1.61f;
  const F3 pivot{kBathDoorMinX - 0.02f, fy, 4.56f};
  const F3 rx{std::cos(ang), 0.0f, std::sin(ang)}, uy{0.0f, 1.0f, 0.0f}, fz{-std::sin(ang), 0.0f, std::cos(ang)};
  add_shaker_door_leaf(mb, pivot, rx, uy, fz, 0.88f, kApartmentDoorHeightM - 0.01f, apartment_mat::kTurnedOakWood);
  for (float hy : {0.32f, 1.05f, 1.78f}) {
    mb.add_vertical_frustum(kBathDoorMinX - 0.018f, 4.565f, fy + hy - 0.035f, fy + hy + 0.035f,
                            0.008f, 0.008f, 8, apartment_mat::kBrushedChromeBrass, 0.72f, 240u);
  }

  // 9. Canonical Wanddurchbruch Oak Framing, Adjoining Twin Wing Shell, Radiators & Switches
  twin::append_wanddurchbruch_and_twin_shell(mb);
}

// ============================================================================
// Group 4 Detail Builder: Smooth Contoured Porcelain Toilet & TP Dispenser
// ============================================================================

void append_bathroom_toilet_details(ApartmentMeshBuilder& mb, const ApartmentDynamicState& state) {
  const float fy = kApartmentFloorSurfaceY, cx = kToiletCenterX, cz = kToiletCenterZ;
  const uint8_t m_cer = apartment_mat::kGlazedPorcelain;

  // Sculpted 36-segment glazed porcelain pedestal & open concave oval bowl cavity
  std::vector<F3> bowl_prof{{fy, 0.0f, 0.0f},
                            {fy, 0.132f, 0.190f},
                            {0.08f, 0.126f, 0.178f},
                            {0.16f, 0.132f, 0.184f},
                            {0.26f, 0.162f, 0.214f},
                            {0.34f, 0.180f, 0.230f},
                            {0.392f, 0.186f, 0.236f},
                            {kToiletRimHeightM, 0.184f, 0.234f},
                            {kToiletRimHeightM, 0.135f, 0.180f}};
  for (int s = 5; s >= 0; --s) {
    const float y = kToiletBowlTrapY + (kToiletRimHeightM - kToiletBowlTrapY) * (static_cast<float>(s) / 6.0f);
    const auto [irx, irz] = toilet_inner_radii(y);
    bowl_prof.push_back({y, irx, irz});
  }
  bowl_prof.push_back({kToiletBowlTrapY, 0.0f, 0.0f});
  mb.add_elliptical_lathe_closed(cx, cz, bowl_prof, 36, m_cer, 0.94f, 244u);

  // Sculpted rear ceramic shroud, rounded-corner cistern tank, beveled lid & dual chrome flush button
  mb.add_rounded_box(cx - 0.145f, fy, cz + 0.14f, cx + 0.145f, 0.425f, 7.345f, 0.035f, 0.010f, 3, m_cer, 0.92f, 236u);
  mb.add_rounded_box(cx - 0.225f, 0.420f, 7.095f, cx + 0.225f, 0.840f, 7.345f, 0.042f, 0.012f, 4, m_cer, 0.94f, 242u);
  mb.add_rounded_box(cx - 0.235f, 0.838f, 7.088f, cx + 0.235f, 0.870f, 7.350f, 0.044f, 0.010f, 4, m_cer, 0.96f, 246u);
  // Dual-flush recessed sanitary chrome bezel & twin split actuator buttons (`u >= 0.72` -> bright chrome)
  mb.add_vertical_frustum(cx, 7.22f, 0.868f, 0.880f, 0.030f, 0.028f, 18, apartment_mat::kBrushedChromeBrass, 0.82f, 248u);
  mb.add_vertical_frustum(cx - 0.010f, 7.22f, 0.878f, 0.886f, 0.010f, 0.009f, 12, apartment_mat::kBrushedChromeBrass, 0.84f, 250u);
  mb.add_vertical_frustum(cx + 0.010f, 7.22f, 0.878f, 0.887f, 0.012f, 0.011f, 12, apartment_mat::kBrushedChromeBrass, 0.84f, 250u);
  for (float hx : {cx - 0.075f, cx + 0.075f}) {
    mb.add_vertical_frustum(hx, kToiletHingeZ, kToiletRimHeightM, 0.426f, 0.012f, 0.011f, 12,
                            apartment_mat::kBrushedChromeBrass, 0.80f, 242u);
  }

  // Articulated hinged seat (`seat_open_01`: 0 = horizontal top at exact y = 0.420 m) & hinged lid
  const float sa = sanitize_float(state.toilet.seat_open_01, 0.0f, 1.0f, 0.0f) * 1.57f;
  mb.add_oval_ring_oriented({cx, kToiletRimHeightM + 0.008f, kToiletHingeZ},
                            {1.0f, 0.0f, 0.0f}, {0.0f, std::cos(sa), std::sin(sa)}, {0.0f, -std::sin(sa), std::cos(sa)},
                            cz - kToiletHingeZ, -0.008f, 0.007f, 0.185f, 0.233f, 0.122f, 0.168f, 32, m_cer, 0.94f);
  const float la = sanitize_float(state.toilet.lid_open_01, 0.0f, 1.0f, 1.0f) * 1.62f;
  mb.add_oval_disc_oriented({cx, kToiletSeatHeightM + 0.004f, kToiletHingeZ + 0.015f},
                            {1.0f, 0.0f, 0.0f}, {0.0f, std::cos(la), std::sin(la)}, {0.0f, -std::sin(la), std::cos(la)},
                            cz - (kToiletHingeZ + 0.015f), 0.0f, 0.014f, 0.185f, 0.233f, 32, m_cer, 0.96f);

  // Wall-mounted brushed-chrome toilet-paper dispenser with tissue roll beside Toilet (x = 7.26)
  const float tpx = 7.26f, tpy = 0.68f, tpz = 7.26f;
  mb.add_tube_path({{tpx - 0.068f, tpy, 7.352f}, {tpx - 0.068f, tpy, tpz}, {tpx + 0.065f, tpy, tpz}},
                   0.008f, 10, apartment_mat::kBrushedChromeBrass, 0.68f, 242u);
  mb.add_box(tpx - 0.088f, tpy - 0.025f, 7.340f, tpx - 0.048f, tpy + 0.025f, 7.355f,
             apartment_mat::kBrushedChromeBrass, 0.68f, 240u);
  // Tissue roll (oriented cylinder along X) + hanging tissue tail
  mb.add_lathe_oriented({tpx, tpy, tpz}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                        {{-0.052f, 0.0f, 0.0f}, {-0.052f, 0.055f, 0.055f}, {0.0f, 0.056f, 0.056f},
                         {0.052f, 0.055f, 0.055f}, {0.052f, 0.0f, 0.0f}},
                        18, apartment_mat::kLinenFabric, 0.92f, 246u);
  mb.add_box(tpx - 0.050f, tpy - 0.145f, tpz - 0.056f, tpx + 0.050f, tpy - 0.005f, tpz - 0.050f,
             apartment_mat::kLinenFabric, 0.92f, 244u);
}

// ============================================================================
// Group 5 Detail Builder: Frameless Shower, Floating Oak Vanity, Backlit Mirror
// ============================================================================

void append_bathroom_shower_vanity_details(ApartmentMeshBuilder& mb) {
  const float fy = kApartmentFloorSurfaceY, vy = kBathroomSinkHeightM;

  // 1. Walk-in rain shower (1.10 m x 1.00 m: x = 8.76..9.86, z = 6.36..7.36, rain head y = 2.15 m)
  mb.add_box(8.76f, fy, 6.36f, 9.852f, fy + 0.012f, 7.352f, apartment_mat::kLimestoneTile, 0.56f, 238u);
  mb.add_rounded_box(8.72f, fy, 6.34f, 8.79f, 0.052f, 7.352f, 0.010f, 0.004f, 2,
                     apartment_mat::kLimestoneTile, 0.62f, 240u);
  mb.add_rounded_box(8.79f, fy, 6.32f, 9.852f, 0.048f, 6.39f, 0.010f, 0.004f, 2,
                     apartment_mat::kLimestoneTile, 0.62f, 240u);
  // Clean single-sheet 8 mm frameless clear architectural glass (`kClearArchGlass = 244`, ZERO Z-fighting!)
  mb.add_box(8.752f, 0.052f, 6.360f, 8.760f, 2.120f, 7.342f, apartment_mat::kClearArchGlass, 0.50f, 250u);
  // Crisp chrome wall & curb U-channels, stabilizer bar, slotted drain grate & South heated towel rail
  twin::append_bathroom_hardware_upgrades(mb);

  // Overhead sanitary chrome rain showerhead (`u >= 0.72`), mixer valve, handheld wand & hose
  mb.add_tube_path({{9.852f, 2.21f, 6.86f}, {9.32f, 2.21f, 6.86f}, {9.32f, kShowerRainHeadHeightM + 0.018f, 6.86f}},
                   0.013f, 12, apartment_mat::kBrushedChromeBrass, 0.82f, 246u);
  mb.add_vertical_frustum(9.32f, 6.86f, kShowerRainHeadHeightM, kShowerRainHeadHeightM + 0.020f,
                          0.140f, 0.132f, 26, apartment_mat::kBrushedChromeBrass, 0.84f, 248u);
  // Thermostatic mixer plate & twin chrome temperature/flow knobs
  mb.add_rounded_box(9.818f, 1.04f, 6.72f, 9.852f, 1.18f, 7.00f, 0.014f, 0.005f, 2,
                     apartment_mat::kBrushedChromeBrass, 0.80f, 244u);
  for (float kz : {6.78f, 6.94f}) {
    mb.add_tube_path({{9.818f, 1.11f, kz}, {9.760f, 1.11f, kz}}, 0.018f, 12,
                     apartment_mat::kBrushedChromeBrass, 0.82f, 246u);
  }
  // Handheld shower wand on vertical slider rail & hanging braided chrome hose
  mb.add_tube_path({{9.805f, 1.24f, 6.58f}, {9.805f, 1.92f, 6.58f}}, 0.009f, 10,
                   apartment_mat::kBrushedChromeBrass, 0.82f, 244u);
  mb.add_tube_path({{9.852f, 1.26f, 6.58f}, {9.805f, 1.26f, 6.58f}}, 0.010f, 8, apartment_mat::kBrushedChromeBrass, 0.80f, 242u);
  mb.add_tube_path({{9.852f, 1.90f, 6.58f}, {9.805f, 1.90f, 6.58f}}, 0.010f, 8, apartment_mat::kBrushedChromeBrass, 0.80f, 242u);
  mb.add_tapered_tube_path({{9.775f, 1.48f, 6.58f}, {9.755f, 1.62f, 6.58f}, {9.715f, 1.69f, 6.58f}},
                           {0.010f, 0.014f, 0.032f}, 12, apartment_mat::kBrushedChromeBrass, 0.84f, 248u);
  mb.add_tube_path({{9.818f, 1.05f, 6.76f}, {9.78f, 0.78f, 6.69f}, {9.77f, 0.68f, 6.62f},
                    {9.775f, 0.88f, 6.58f}, {9.775f, 1.48f, 6.58f}},
                   0.007f, 8, apartment_mat::kBrushedChromeBrass, 0.78f, 238u);
  // Glass corner shower shelf on brushed-chrome wall brackets with 3 sculpted bath bottles
  mb.add_box(9.56f, 1.26f, 7.12f, 9.848f, 1.270f, 7.344f, apartment_mat::kClearArchGlass, 0.50f, 248u);
  mb.add_box(9.832f, 1.246f, 7.14f, 9.852f, 1.260f, 7.18f, apartment_mat::kBrushedChromeBrass, 0.68f, 242u);
  mb.add_box(9.60f, 1.246f, 7.332f, 9.64f, 1.260f, 7.352f, apartment_mat::kBrushedChromeBrass, 0.68f, 242u);
  mb.add_vertical_frustum(9.64f, 7.24f, 1.270f, 1.44f, 0.028f, 0.025f, 12, apartment_mat::kGlazedPorcelain, 0.80f, 242u);
  mb.add_vertical_frustum(9.72f, 7.22f, 1.270f, 1.42f, 0.026f, 0.024f, 12, apartment_mat::kBotanicalLeaf, 0.42f, 238u);
  mb.add_vertical_frustum(9.79f, 7.25f, 1.270f, 1.40f, 0.024f, 0.022f, 12, apartment_mat::kDarkAnodizedMetal, 0.34f, 234u);

  // 2. Handheld hygienic bidet sprayer (`BidetHandShower`) beside Toilet at y = 0.65 m
  const float bx = 6.22f, by = kBidetMountHeightM;
  mb.add_rounded_box(bx - 0.032f, by - 0.036f, 7.312f, bx + 0.032f, by + 0.036f, 7.352f, 0.008f, 0.004f, 2,
                     apartment_mat::kBrushedChromeBrass, 0.68f, 242u);
  mb.add_tube_path({{bx, by, 7.312f}, {bx, by, 7.252f}}, 0.014f, 10, apartment_mat::kBrushedChromeBrass, 0.68f, 244u);
  mb.add_tapered_tube_path({{bx, by - 0.055f, 7.255f}, {bx, by + 0.035f, 7.255f}, {bx, by + 0.078f, 7.222f}},
                           {0.011f, 0.014f, 0.018f}, 12, apartment_mat::kBrushedChromeBrass, 0.72f, 248u);
  mb.add_box(bx - 0.006f, by - 0.01f, 7.270f, bx + 0.006f, by + 0.045f, 7.285f,
             apartment_mat::kDarkAnodizedMetal, 0.28f, 232u);
  mb.add_tube_path({{bx + 0.045f, by - 0.02f, 7.318f}, {bx + 0.07f, 0.48f, 7.295f}, {bx + 0.04f, 0.35f, 7.275f},
                    {bx - 0.01f, 0.36f, 7.260f}, {bx - 0.01f, 0.50f, 7.255f}, {bx, by - 0.055f, 7.255f}},
                   0.007f, 8, apartment_mat::kBrushedChromeBrass, 0.62f, 238u);

  // 3. Floating Scandinavian Oak Vanity Cabinet (flush to tiled wall), Stone Top & Oval Washbasin
  mb.add_rounded_box(7.22f, 0.34f, 4.567f, 8.58f, vy - 0.042f, 5.12f, 0.016f, 0.007f, 3,
                     apartment_mat::kTurnedOakWood, 0.62f, 236u);
  // Two horizontal fluted drawer fronts + brushed-brass slim pulls
  mb.add_rounded_box(7.24f, 0.355f, 5.115f, 8.56f, 0.565f, 5.134f, 0.008f, 0.004f, 2,
                     apartment_mat::kTurnedOakWood, 0.66f, 238u);
  mb.add_rounded_box(7.24f, 0.580f, 5.115f, 8.56f, vy - 0.054f, 5.134f, 0.008f, 0.004f, 2,
                     apartment_mat::kTurnedOakWood, 0.66f, 238u);
  mb.add_box(7.72f, 0.535f, 5.134f, 8.08f, 0.550f, 5.154f, apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
  mb.add_box(7.72f, 0.770f, 5.134f, 8.08f, 0.785f, 5.154f, apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
  // Honed limestone vanity countertop slab flush to wall
  mb.add_rounded_box(7.20f, vy - 0.042f, 4.567f, 8.60f, vy, 5.145f, 0.012f, 0.005f, 2,
                     apartment_mat::kLimestoneTile, 0.76f, 244u);
  // Sculpted smooth concave oval porcelain washbasin (counter-mounted vessel rim at y = 0.86..0.93 m)
  mb.add_elliptical_lathe_closed(
      7.85f, 4.86f,
      {{vy - 0.01f, 0.0f, 0.0f},
       {vy - 0.01f, 0.210f, 0.140f},
       {vy + 0.025f, 0.258f, 0.172f},
       {vy + 0.068f, 0.280f, 0.186f},
       {vy + 0.072f, 0.270f, 0.178f},
       {vy + 0.068f, 0.254f, 0.166f},
       {vy + 0.028f, 0.228f, 0.148f},
       {vy + 0.005f, 0.160f, 0.105f},
       {vy + 0.005f, 0.0f, 0.0f}},
      32, apartment_mat::kGlazedPorcelain, 0.96f, 248u);
  mb.add_vertical_frustum(7.85f, 4.86f, vy + 0.004f, vy + 0.012f, 0.026f, 0.026f, 14,
                          apartment_mat::kBrushedChromeBrass, 0.70f, 244u);
  // Curved gooseneck sanitary chrome vanity faucet + side mixer lever (`u >= 0.72` -> bright chrome)
  mb.add_vertical_frustum(7.85f, 4.64f, vy, vy + 0.050f, 0.022f, 0.018f, 14,
                          apartment_mat::kBrushedChromeBrass, 0.82f, 246u);
  mb.add_tapered_tube_path({{7.85f, vy + 0.045f, 4.64f}, {7.85f, vy + 0.185f, 4.64f},
                            {7.85f, vy + 0.230f, 4.69f}, {7.85f, vy + 0.225f, 4.76f},
                            {7.85f, vy + 0.185f, 4.79f}},
                           {0.011f, 0.010f, 0.010f, 0.010f, 0.012f}, 12,
                           apartment_mat::kBrushedChromeBrass, 0.84f, 248u);
  mb.add_tube_path({{7.88f, vy + 0.055f, 4.64f}, {7.94f, vy + 0.088f, 4.66f}}, 0.0065f, 8,
                   apartment_mat::kBrushedChromeBrass, 0.84f, 244u);
  // Ceramic soap pump dispenser
  mb.add_elliptical_lathe_closed(
      7.38f, 4.78f,
      {{vy, 0.0f, 0.0f}, {vy, 0.036f, 0.036f}, {vy + 0.095f, 0.038f, 0.038f},
       {vy + 0.125f, 0.020f, 0.020f}, {vy + 0.125f, 0.0f, 0.0f}},
      16, apartment_mat::kGlazedPorcelain, 0.76f, 242u);
  mb.add_tube_path({{7.38f, vy + 0.125f, 4.78f}, {7.38f, vy + 0.155f, 4.78f}, {7.38f, vy + 0.155f, 4.825f}},
                   0.0055f, 8, apartment_mat::kBrushedChromeBrass, 0.70f, 244u);
  // Sleek matte-stoneware bud vase with 3 delicate eucalyptus stems on far-left vanity corner (7.34, 5.00)
  const float vx = 7.34f, vz = 5.00f;
  mb.add_elliptical_lathe_closed(
      vx, vz,
      {{vy, 0.0f, 0.0f}, {vy, 0.025f, 0.025f}, {vy + 0.048f, 0.037f, 0.037f},
       {vy + 0.105f, 0.021f, 0.021f}, {vy + 0.136f, 0.0115f, 0.0115f}, {vy + 0.146f, 0.0145f, 0.0145f},
       {vy + 0.146f, 0.0105f, 0.0105f}, {vy + 0.025f, 0.012f, 0.012f}, {vy + 0.025f, 0.0f, 0.0f}},
      20, apartment_mat::kWallPlasterFine, 0.86f, 224u);
  const std::array<F3, 3> euc_tips{{{vx - 0.042f, vy + 0.285f, vz - 0.014f},
                                    {vx + 0.008f, vy + 0.318f, vz + 0.024f},
                                    {vx + 0.048f, vy + 0.272f, vz - 0.018f}}};
  for (int st = 0; st < 3; ++st) {
    const F3 s0{vx, vy + 0.115f, vz};
    const F3 tip = euc_tips[static_cast<size_t>(st)];
    const F3 mid{0.5f * (s0[0] + tip[0]), 0.5f * (s0[1] + tip[1]) + 0.018f, 0.5f * (s0[2] + tip[2])};
    mb.add_tapered_tube_path({s0, mid, tip}, {0.0024f, 0.0020f, 0.0014f}, 6,
                             apartment_mat::kTurnedOakWood, 0.25f, 228u);
    const float base_az = static_cast<float>(st) * 2.094f + 0.45f;
    for (int lf = 0; lf < 4; ++lf) {
      const float frac = 0.46f + 0.17f * static_cast<float>(lf);
      const F3 anc{s0[0] + (tip[0] - s0[0]) * frac, s0[1] + (tip[1] - s0[1]) * frac, s0[2] + (tip[2] - s0[2]) * frac};
      const float az = base_az + static_cast<float>(lf) * 2.35f;
      const F3 ldir = norm3({std::cos(az) * 0.85f, 0.42f - 0.08f * static_cast<float>(lf), std::sin(az) * 0.85f});
      mb.add_sculpted_botanical_leaf(anc, ldir, {0.0f, 1.0f, 0.0f},
                                     0.038f - 0.003f * static_cast<float>(lf),
                                     0.028f - 0.002f * static_cast<float>(lf),
                                     0.010f, 0.0026f, apartment_mat::kBotanicalLeaf,
                                     0.56f + 0.06f * static_cast<float>(lf % 2), 238u);
    }
  }

  // 4. Optically Flat Rounded-Rectangle Silvered Vanity Mirror (`245`, strictly +Z normal, zero Z-fighting!)
  //    with 2900K backlit LED halo & architectural brushed-brass linear vanity wall light bar above
  mb.add_rounded_panel_z(7.28f, 1.02f, 4.570f, 8.52f, 1.96f, 4.584f, 0.13f, 0.004f, 5,
                         apartment_mat::kWarmPracticalLamp, 0.90f, 255u);
  mb.add_rounded_panel_z(7.305f, 1.045f, 4.586f, 8.495f, 1.935f, 4.598f, 0.115f, 0.003f, 5,
                         apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
  add_flat_rounded_mirror_z(mb, 7.322f, 1.062f, 4.600f, 8.478f, 1.918f, 4.608f, 0.105f, 6);
  // Slim brushed-brass & warm frosted linear vanity wall sconce bar above mirror (`y = 2.03..2.09 m`)
  mb.add_rounded_box(7.42f, 2.038f, 4.562f, 8.38f, 2.084f, 4.584f, 0.008f, 0.003f, 2,
                     apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
  for (float sx : {7.52f, 8.28f}) {
    mb.add_box(sx - 0.012f, 2.050f, 4.584f, sx + 0.012f, 2.072f, 4.608f,
               apartment_mat::kBrushedChromeBrass, 0.24f, 242u);
  }
  mb.add_rounded_box(7.38f, 2.042f, 4.608f, 8.42f, 2.082f, 4.648f, 0.012f, 0.006f, 3,
                     apartment_mat::kWarmPracticalLamp, 0.90f, 255u);
  mb.add_box(7.364f, 2.042f, 4.608f, 7.380f, 2.082f, 4.648f, apartment_mat::kBrushedChromeBrass, 0.24f, 244u);
  mb.add_box(8.420f, 2.042f, 4.608f, 8.436f, 2.082f, 4.648f, apartment_mat::kBrushedChromeBrass, 0.24f, 244u);

  // 5. ToothbrushSet (sculpted ceramic cup + 2 angled toothbrushes + toothpaste tube) at (8.36, 4.82)
  const float tx = 8.36f, tz = 4.82f;
  mb.add_elliptical_lathe_closed(
      tx, tz,
      {{vy, 0.0f, 0.0f}, {vy, 0.034f, 0.034f}, {vy + 0.098f, 0.038f, 0.038f},
       {vy + 0.098f, 0.032f, 0.032f}, {vy + 0.010f, 0.029f, 0.029f}, {vy + 0.010f, 0.0f, 0.0f}},
      18, apartment_mat::kGlazedPorcelain, 0.82f, 244u);
  mb.add_tube_path({{tx - 0.010f, vy + 0.012f, tz}, {tx + 0.015f, vy + 0.172f, tz + 0.008f}},
                   0.0045f, 8, apartment_mat::kTurnedOakWood, 0.68f, 244u);
  mb.add_box(tx + 0.012f, vy + 0.160f, tz + 0.004f, tx + 0.025f, vy + 0.184f, tz + 0.014f,
             apartment_mat::kGlazedPorcelain, 0.94f, 248u);
  mb.add_tube_path({{tx + 0.008f, vy + 0.012f, tz - 0.005f}, {tx - 0.018f, vy + 0.166f, tz - 0.014f}},
                   0.0045f, 8, apartment_mat::kBotanicalLeaf, 0.56f, 244u);
  mb.add_box(tx - 0.025f, vy + 0.154f, tz - 0.018f, tx - 0.012f, vy + 0.178f, tz - 0.008f,
             apartment_mat::kGlazedPorcelain, 0.94f, 248u);
  mb.add_vertical_frustum(tx + 0.095f, tz - 0.015f, vy, vy + 0.018f, 0.013f, 0.013f, 10,
                          apartment_mat::kGlazedPorcelain, 0.94f, 244u);
  mb.add_elliptical_lathe_closed(
      tx + 0.095f, tz - 0.015f,
      {{vy + 0.018f, 0.0f, 0.0f}, {vy + 0.018f, 0.018f, 0.016f}, {vy + 0.115f, 0.022f, 0.009f},
       {vy + 0.128f, 0.024f, 0.004f}, {vy + 0.128f, 0.0f, 0.0f}},
      14, apartment_mat::kPebbledGymVinyl, 0.72f, 244u);

  // 6. Heated Sanitary Chrome Ladder Towel Rail (`u >= 0.72`) with Draped Folded Fluffy Towels
  for (float rz : {5.96f, 6.54f}) {
    mb.add_tube_path({{5.535f, 0.68f, rz}, {5.535f, 1.62f, rz}}, 0.013f, 10,
                     apartment_mat::kBrushedChromeBrass, 0.82f, 244u);
    for (float by_b : {0.76f, 1.54f}) {
      mb.add_tube_path({{5.468f, by_b, rz}, {5.535f, by_b, rz}}, 0.009f, 8,
                       apartment_mat::kBrushedChromeBrass, 0.80f, 240u);
    }
  }
  for (float ry : {0.78f, 0.96f, 1.12f, 1.28f, 1.44f, 1.56f}) {
    mb.add_tube_path({{5.535f, ry, 5.96f}, {5.535f, ry, 6.54f}}, 0.009f, 10,
                     apartment_mat::kBrushedChromeBrass, 0.84f, 246u);
  }
  // Plush draped warm-ivory terry bath towel (`u > 0.84`) + sage accent hand towel (`u < 0.35`)
  mb.add_rounded_box(5.495f, 0.72f, 6.03f, 5.528f, 1.29f, 6.47f, 0.014f, 0.007f, 3,
                     apartment_mat::kWovenRugTowel, 0.88f, 238u);
  mb.add_rounded_box(5.542f, 0.68f, 6.02f, 5.582f, 1.295f, 6.48f, 0.016f, 0.008f, 3,
                     apartment_mat::kWovenRugTowel, 0.88f, 242u);
  mb.add_rounded_box(5.495f, 1.275f, 6.02f, 5.582f, 1.318f, 6.48f, 0.018f, 0.009f, 3,
                     apartment_mat::kWovenRugTowel, 0.88f, 244u);
  // Second folded sage-green hand towel on lower rung (y = 0.96)
  mb.add_rounded_box(5.545f, 0.78f, 6.12f, 5.595f, 0.985f, 6.38f, 0.016f, 0.008f, 3,
                     apartment_mat::kWovenRugTowel, 0.28f, 242u);

  // 7. Plush Woven Cotton Terry Bath Mats (`u > 0.72` -> ribbed cotton terry; flat 12 mm, walkable)
  mb.add_rounded_box(7.45f, fy, 5.26f, 8.35f, fy + 0.012f, 5.80f, 0.045f, 0.0035f, 3,
                     apartment_mat::kWovenRugTowel, 0.86f, 240u);
  mb.add_rounded_box(8.08f, fy, 6.48f, 8.66f, fy + 0.012f, 7.18f, 0.040f, 0.0035f, 3,
                     apartment_mat::kWovenRugTowel, 0.86f, 240u);

  // 8. Minimalist Oiled-Oak Scandinavian Spa Stool beside shower wall (9.55, 5.62; zero mat/glass overlap!)
  const float sx = 9.55f, sz = 5.62f;
  mb.add_elliptical_lathe_closed(
      sx, sz,
      {{0.418f, 0.0f, 0.0f}, {0.418f, 0.150f, 0.150f}, {0.426f, 0.158f, 0.158f},
       {0.443f, 0.158f, 0.158f}, {0.450f, 0.150f, 0.150f}, {0.450f, 0.0f, 0.0f}},
      26, apartment_mat::kTurnedOakWood, 0.26f, 238u);
  mb.add_vertical_frustum(sx, sz, 0.392f, 0.420f, 0.112f, 0.116f, 20,
                          apartment_mat::kTurnedOakWood, 0.24f, 224u);
  for (int leg = 0; leg < 3; ++leg) {
    const float th = kTwoPi * static_cast<float>(leg) / 3.0f + 0.52f;
    const float c = std::cos(th), sn = std::sin(th);
    const F3 p_bot{sx + 0.165f * c, fy, sz + 0.165f * sn};
    const F3 p_top{sx + 0.104f * c, 0.420f, sz + 0.104f * sn};
    mb.add_tapered_tube_path({p_bot, p_top}, {0.013f, 0.019f}, 10, apartment_mat::kTurnedOakWood, 0.26f, 226u);
    const float t_st = (0.165f - fy) / (0.420f - fy);
    const F3 p_mid{p_bot[0] + (p_top[0] - p_bot[0]) * t_st, 0.165f, p_bot[2] + (p_top[2] - p_bot[2]) * t_st};
    mb.add_tube_path({{sx, 0.165f, sz}, p_mid}, 0.0095f, 8, apartment_mat::kTurnedOakWood, 0.24f, 224u);
  }
  mb.add_rounded_box(sx - 0.088f, 0.450f, sz - 0.084f, sx + 0.088f, 0.478f, sz + 0.084f, 0.016f, 0.007f, 3,
                     apartment_mat::kWovenRugTowel, 0.86f, 242u);
}

}  // namespace detail

namespace {

using namespace detail;

bs::anatomy::ProceduralBoneMesh build_floor_and_walls_mesh(const ApartmentDynamicState& state) {
  ApartmentMeshBuilder mb;
  mb.init("APT:ARCH_SHELL", "Apt_FloorAndWalls", MatKind::DentalCeramicCrown, 320.0f);
  append_architectural_shell_details(mb, state);
  return std::move(mb.mesh);
}

bs::anatomy::ProceduralBoneMesh build_living_furniture_mesh() {
  ApartmentMeshBuilder mb;
  mb.init("APT:LIVING_STUDIO", "Apt_LivingFurniture", MatKind::ClothLayer0Cotton, 120.0f);
  append_living_studio_furniture_details(mb);
  twin::append_twin_wing_furniture(mb);
  return std::move(mb.mesh);
}

void append_water_glass_shell(ApartmentMeshBuilder& mb, const WaterGlassPose& pose) {
  const float yaw = sanitize_float(pose.yaw_rad, -1e4f, 1e4f, 0.0f);
  const float tilt = sanitize_float(pose.tilt_rad, -1.25f, 1.25f, 0.0f);
  const F3 ex{std::cos(yaw), 0.0f, -std::sin(yaw)}, ez{std::sin(yaw), 0.0f, std::cos(yaw)};
  const F3 ax_u = add3(mul3(ez, std::sin(tilt)), {0.0f, std::cos(tilt), 0.0f});
  const F3 ax_f = add3(mul3(ez, std::cos(tilt)), {0.0f, -std::sin(tilt), 0.0f});
  const std::vector<F3> prof{{0.000f, 0.0f, 0.0f},    {0.000f, 0.036f, 0.036f}, {0.055f, 0.0385f, 0.0385f},
                             {0.115f, 0.041f, 0.041f}, {0.115f, 0.038f, 0.038f}, {0.055f, 0.0355f, 0.0355f},
                             {0.009f, 0.033f, 0.033f}, {0.009f, 0.0f, 0.0f}};
  mb.add_lathe_oriented(sanitize_glass_base(pose.world_pos), ex, ax_u, ax_f, prof, 24,
                        apartment_mat::kClearArchGlass, 0.50f, 248u);
}

bs::anatomy::ProceduralBoneMesh build_kitchen_and_glass_mesh(const ApartmentDynamicState& state) {
  ApartmentMeshBuilder mb;
  mb.init("APT:KITCHENETTE", "Apt_KitchenAndGlass", MatKind::DentalCeramicCrown, 350.0f);
  append_kitchen_and_dining_details(mb);
  append_water_glass_shell(mb, state.water_glass.pose);
  return std::move(mb.mesh);
}

bs::anatomy::ProceduralBoneMesh build_bedroom_mesh() {
  ApartmentMeshBuilder mb;
  mb.init("APT:BEDROOM", "Apt_Bedroom", MatKind::ClothLayer0Cotton, 125.0f);
  append_bedroom_furniture_details(mb);
  return std::move(mb.mesh);
}

bs::anatomy::ProceduralBoneMesh build_bathroom_toilet_mesh(const ApartmentDynamicState& state) {
  ApartmentMeshBuilder mb;
  mb.init("APT:BATHROOM_TOILET", "Apt_BathroomToilet", MatKind::DentalCeramicCrown, 1650.0f);
  append_bathroom_toilet_details(mb, state);
  return std::move(mb.mesh);
}

bs::anatomy::ProceduralBoneMesh build_bathroom_shower_vanity_mesh() {
  ApartmentMeshBuilder mb;
  mb.init("APT:BATHROOM_FIXTURES", "Apt_BathroomShowerVanity", MatKind::GearMetalHardware, 480.0f);
  append_bathroom_shower_vanity_details(mb);
  return std::move(mb.mesh);
}

// ============================================================================
// Dynamic Fluid Mesh Builders (Tilting Water Glass & Swirling Toilet Bowl Water)
// ============================================================================

bs::anatomy::ProceduralBoneMesh build_water_glass_fluid_mesh_impl(
    const WaterGlassPose& pose, float fill_01, const std::array<float, 3>& /*tint_rgb*/) {
  ApartmentMeshBuilder mb;
  mb.init("APT:WATER_GLASS_FLUID", "Apt_DynamicWaterGlassFluid", MatKind::TearDropletRefractive, 0.0f);
  const float f01 = sanitize_float(fill_01, 0.0f, 1.0f, 0.72f);
  const float yaw = sanitize_float(pose.yaw_rad, -1e4f, 1e4f, 0.0f);
  const float tilt = sanitize_float(pose.tilt_rad, -1.25f, 1.25f, 0.0f);
  const F3 base = sanitize_glass_base(pose.world_pos);
  const F3 ex{std::cos(yaw), 0.0f, -std::sin(yaw)}, ez{std::sin(yaw), 0.0f, std::cos(yaw)};
  const F3 ax_u = add3(mul3(ez, std::sin(tilt)), {0.0f, std::cos(tilt), 0.0f});
  const F3 ax_f = add3(mul3(ez, std::cos(tilt)), {0.0f, -std::sin(tilt), 0.0f});

  constexpr float kYBot = 0.010f, kYMax = 0.111f;
  const float h_center = kYBot + std::max(0.004f, f01 * 0.094f);
  const float tan_tilt = std::tan(std::clamp(tilt, -1.18f, 1.18f));
  auto inner_r = [](float ly) noexcept -> float {
    return 0.0315f + 0.0050f * std::clamp((ly - 0.009f) / 0.106f, 0.0f, 1.0f);
  };
  auto xform = [&](float lx, float ly, float lz) -> F3 {
    return add3(base, add3(mul3(ex, lx), add3(mul3(ax_u, ly), mul3(ax_f, lz))));
  };

  constexpr int kSegs = 24, kStacks = 5;
  const uint8_t m_water = static_cast<uint8_t>(MatKind::TearDropletRefractive);
  const F2 uv_w{2.0f, 0.02f};
  const size_t v_begin = mb.mesh.positions.size() / 3u, t_begin = mb.mesh.indices.size() / 3u;
  const uint32_t bot_c = mb.push_vertex(xform(0.0f, kYBot, 0.0f), neg3(ax_u), m_water, uv_w, 240u);
  const uint32_t top_c = mb.push_vertex(xform(0.0f, std::clamp(h_center, kYBot + 0.003f, kYMax), 0.0f),
                                        {0.0f, 1.0f, 0.0f}, m_water, uv_w, 248u);
  std::vector<uint32_t> grid(static_cast<size_t>((kStacks + 1) * kSegs));
  for (int i = 0; i < kSegs; ++i) {
    const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(kSegs);
    const float ct = std::cos(th), st = std::sin(th);
    const float y_top_i = std::clamp(h_center + inner_r(h_center) * st * tan_tilt, kYBot + 0.003f, kYMax);
    for (int s = 0; s <= kStacks; ++s) {
      const float ly = kYBot + (y_top_i - kYBot) * (static_cast<float>(s) / static_cast<float>(kStacks));
      const float r = inner_r(ly);
      grid[static_cast<size_t>(s * kSegs + i)] = mb.push_vertex(xform(r * ct, ly, r * st), ax_u, m_water, uv_w, 244u);
    }
  }
  mb.stitch_closed_rings(bot_c, top_c, grid, static_cast<size_t>(kStacks + 1), kSegs);
  mb.recompute_smooth_normals(v_begin, t_begin);
  return std::move(mb.mesh);
}

bs::anatomy::ProceduralBoneMesh build_toilet_bowl_water_mesh_impl(
    float fill_01, const std::array<float, 3>& turbidity_rgb, float swirl_phase, float* out_bowl_water_y) {
  ApartmentMeshBuilder mb;
  mb.init("APT:TOILET_BOWL_WATER", "Apt_DynamicToiletBowlWater", MatKind::TearDropletRefractive, 0.0f);
  const float f01 = sanitize_float(fill_01, 0.0f, 1.0f, 0.45f);
  const float phase = sanitize_float(swirl_phase, -1e5f, 1e5f, 0.0f);
  const float water_y = 0.215f + 0.120f * f01;
  if (out_bowl_water_y != nullptr) *out_bowl_water_y = water_y;

  const float tr = sanitize_float(turbidity_rgb[0], 0.02f, 1.0f, 0.80f);
  const float tg = sanitize_float(turbidity_rgb[1], 0.02f, 1.0f, 0.93f);
  const float tb = sanitize_float(turbidity_rgb[2], 0.02f, 1.0f, 0.98f);
  const float yshift = std::clamp((tr - tb) * 1.4f + (1.0f - tg) * 0.4f, 0.0f, 1.0f);
  const F2 uv_f{2.0f + ((yshift > 0.12f) ? 3.0f : 0.0f), std::clamp(yshift, 0.02f, 0.98f)};
  const uint8_t m_water = static_cast<uint8_t>(MatKind::TearDropletRefractive);

  constexpr int kSegs = 28, kSideStacks = 3, kSurfRings = 4;
  constexpr float kYBot = kToiletBowlTrapY + 0.004f;
  const float swirl_amp = (std::fabs(phase) > 1e-4f) ? 1.0f : 0.15f;
  const auto [rx_top_raw, rz_top_raw] = toilet_inner_radii(water_y);
  const float rx_top = std::max(0.030f, rx_top_raw - 0.003f), rz_top = std::max(0.038f, rz_top_raw - 0.003f);

  const size_t v_begin = mb.mesh.positions.size() / 3u, t_begin = mb.mesh.indices.size() / 3u;
  const uint32_t bot_c = mb.push_vertex({kToiletCenterX, kYBot, kToiletCenterZ}, {0.0f, -1.0f, 0.0f}, m_water, uv_f, 224u);
  const uint32_t top_c = mb.push_vertex({kToiletCenterX, std::clamp(water_y - 0.0048f * swirl_amp, kYBot + 0.008f, kToiletRimHeightM - 0.015f), kToiletCenterZ},
                                        {0.0f, 1.0f, 0.0f}, m_water, uv_f, 248u);

  const int total_rings = kSideStacks + kSurfRings;
  std::vector<uint32_t> rings(static_cast<size_t>(total_rings * kSegs));
  for (int i = 0; i < kSegs; ++i) {
    const float th = kTwoPi * static_cast<float>(i) / static_cast<float>(kSegs);
    const float ct = std::cos(th), st = std::sin(th);
    for (int s = 0; s < kSideStacks; ++s) {
      const float frac = static_cast<float>(s) / static_cast<float>(kSideStacks);
      const float y_s = kYBot + (water_y - kYBot) * frac;
      const auto [rxs, rzs] = toilet_inner_radii(y_s);
      rings[static_cast<size_t>(s * kSegs + i)] = mb.push_vertex(
          {kToiletCenterX + std::max(0.020f, rxs - 0.003f) * ct, y_s, kToiletCenterZ + std::max(0.024f, rzs - 0.003f) * st},
          {ct, -0.2f, st}, m_water, uv_f, 232u);
    }
    for (int s = 0; s < kSurfRings; ++s) {
      const float rf = 1.0f - static_cast<float>(s) / static_cast<float>(kSurfRings);
      const float dip = -0.0045f * (1.0f - rf * rf) * swirl_amp;
      const float rip = 0.0024f * rf * (1.0f - 0.65f * rf) * std::sin(2.0f * th - phase + 3.4f * rf) * swirl_amp;
      const float ys = std::clamp(water_y + dip + rip + ((s == 0) ? 0.0018f : 0.0f), kYBot + 0.008f, kToiletRimHeightM - 0.015f);
      rings[static_cast<size_t>((kSideStacks + s) * kSegs + i)] =
          mb.push_vertex({kToiletCenterX + rx_top * rf * ct, ys, kToiletCenterZ + rz_top * rf * st},
                         {0.0f, 1.0f, 0.0f}, m_water, uv_f, 246u);
    }
  }
  mb.stitch_closed_rings(bot_c, top_c, rings, static_cast<size_t>(total_rings), kSegs);
  mb.recompute_smooth_normals(v_begin, t_begin);
  return std::move(mb.mesh);
}

std::vector<ApartmentMaterialStyle> build_apartment_materials(const ApartmentDynamicState& state) {
  return {
      {"Apt_FloorAndWalls", {0.88f, 0.85f, 0.80f}, 0.70f, 0.0f, 1.0f, 1.50f, {0.0f, 0.0f, 0.0f}, apartment_mat::kWallPlasterFine},
      {"Apt_LivingFurniture", {0.74f, 0.70f, 0.64f}, 0.80f, 0.0f, 1.0f, 1.48f, {0.0f, 0.0f, 0.0f}, apartment_mat::kLinenFabric},
      {"Apt_KitchenAndGlass", {0.84f, 0.79f, 0.70f}, 0.34f, 0.10f, 1.0f, 1.52f, {0.0f, 0.0f, 0.0f}, apartment_mat::kTurnedOakWood},
      {"Apt_Bedroom", {0.82f, 0.79f, 0.74f}, 0.78f, 0.0f, 1.0f, 1.48f, {0.0f, 0.0f, 0.0f}, apartment_mat::kLinenFabric},
      {"Apt_BathroomToilet", {0.96f, 0.96f, 0.95f}, 0.12f, 0.0f, 1.0f, 1.54f, {0.0f, 0.0f, 0.0f}, apartment_mat::kGlazedPorcelain},
      {"Apt_BathroomShowerVanity", {0.80f, 0.79f, 0.76f}, 0.22f, 0.58f, 1.0f, 1.52f, {0.0f, 0.0f, 0.0f}, apartment_mat::kBrushedChromeBrass},
      {"Apt_DynamicWaterGlassFluid", sanitize_rgb(state.water_glass.liquid_tint_rgb), 0.012f, 0.0f, 0.36f, 1.333f,
       {0.0f, 0.0f, 0.0f}, static_cast<uint8_t>(MatKind::TearDropletRefractive)},
      {"Apt_DynamicToiletBowlWater", sanitize_rgb(state.toilet.turbidity_rgb), 0.016f, 0.0f, 0.42f, 1.333f,
       {0.0f, 0.0f, 0.0f}, static_cast<uint8_t>(MatKind::TearDropletRefractive)},
  };
}

bool segment_is_walkable(const std::vector<WalkObstacle2D>& obs, const F2& a, const F2& b, float r) noexcept {
  const float dx = b[0] - a[0], dz = b[1] - a[1];
  const int steps = std::max(2, static_cast<int>(std::ceil(std::hypot(dx, dz) / 0.05f)));
  for (int i = 0; i <= steps; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(steps);
    if (!is_walkable_point_2d(obs, a[0] + dx * t, a[1] + dz * t, r)) return false;
  }
  return true;
}

}  // namespace

// ============================================================================
// Public Name Helpers & Room Classifier
// ============================================================================

const char* apartment_room_name(ApartmentRoomId room) noexcept {
  switch (room) {
    case ApartmentRoomId::LivingStudio: return "LivingStudio";
    case ApartmentRoomId::Kitchenette: return "Kitchenette";
    case ApartmentRoomId::Bedroom: return "Bedroom";
    case ApartmentRoomId::Bathroom: return "Bathroom";
    case ApartmentRoomId::Outside: return "Outside";
    case ApartmentRoomId::TwinStudyArchive: return "TwinStudyArchive";
    case ApartmentRoomId::TwinGuestPantry: return "TwinGuestPantry";
  }
  return "Outside";
}

const char* smart_object_kind_name(SmartObjectKind kind) noexcept {
  switch (kind) {
    case SmartObjectKind::Toilet: return "Toilet";
    case SmartObjectKind::WaterGlass: return "WaterGlass";
    case SmartObjectKind::KitchenFaucet: return "KitchenFaucet";
    case SmartObjectKind::FoodPlate: return "FoodPlate";
    case SmartObjectKind::Shower: return "Shower";
    case SmartObjectKind::BathroomSink: return "BathroomSink";
    case SmartObjectKind::BathTowel: return "BathTowel";
    case SmartObjectKind::Bed: return "Bed";
    case SmartObjectKind::Sofa: return "Sofa";
    case SmartObjectKind::DeskChair: return "DeskChair";
    case SmartObjectKind::YogaMat: return "YogaMat";
    case SmartObjectKind::Wardrobe: return "Wardrobe";
    case SmartObjectKind::LaundryHamper: return "LaundryHamper";
    case SmartObjectKind::WallMirror: return "WallMirror";
    case SmartObjectKind::BathroomDoor: return "BathroomDoor";
    case SmartObjectKind::ToothbrushSet: return "ToothbrushSet";
    case SmartObjectKind::BidetHandShower: return "BidetHandShower";
  }
  return "Unknown";
}

ApartmentRoomId classify_room_at(float x, float z) noexcept {
  if (!std::isfinite(x) || !std::isfinite(z) || x < 0.0f || x > kTwinApartmentMaxX || z < 0.0f || z > kApartmentDepthZ) {
    return ApartmentRoomId::Outside;
  }
  if (x <= kApartmentWidthX) {
    if (z < 4.50f) return (x < 6.60f) ? ApartmentRoomId::LivingStudio : ApartmentRoomId::Kitchenette;
    return (x < 5.40f) ? ApartmentRoomId::Bedroom : ApartmentRoomId::Bathroom;
  }
  if (z < 4.50f) return ApartmentRoomId::TwinStudyArchive;
  return (x >= kTwinLichthofMaxX) ? ApartmentRoomId::TwinGuestPantry : ApartmentRoomId::Outside;
}

// ============================================================================
// 2D Walkable Obstacle Map, Sliding Collision & Grid Pathfinder
// ============================================================================

std::vector<WalkObstacle2D> build_apartment_walk_obstacles(float bathroom_door_open_01) {
  const bool closed = (sanitize_float(bathroom_door_open_01, 0.0f, 1.0f, 1.0f) < 0.5f);
  const WalkObstacle2D door = closed
      ? WalkObstacle2D{"BathroomDoor_Leaf", kBathDoorMinX, 4.46f, kBathDoorMaxX, 4.56f, kApartmentDoorHeightM, true, true}
      : WalkObstacle2D{"BathroomDoor_Leaf", 5.50f, 4.56f, 5.62f, 5.46f, kApartmentDoorHeightM, false, true};
  return {
      {"Wall_LivingKitchen_NorthPier", 6.62f, 0.14f, 6.74f, 0.82f, kApartmentCeilingY, true, true},
      {"Wall_SouthCorridor_West", 0.14f, 4.44f, kBedDoorMinX, 4.56f, kApartmentCeilingY, true, true},
      {"Wall_SouthCorridor_Mid", kBedDoorMaxX, 4.44f, kBathDoorMinX, 4.56f, kApartmentCeilingY, true, true},
      {"Wall_SouthCorridor_East", kBathDoorMaxX, 4.44f, 9.86f, 4.56f, kApartmentCeilingY, true, true},
      {"Wall_BedroomBathroom", 5.34f, 4.44f, 5.46f, 7.36f, kApartmentCeilingY, true, true},
      door,
      {"Living_Sofa", 0.14f, 1.14f, 1.04f, 3.16f, 0.86f, false, true},
      {"Living_CoffeeTable", 1.66f, 1.54f, 2.06f, 2.50f, 0.42f, false, true},
      {"Living_MediaConsole", 6.60f, 1.55f, 7.00f, 2.75f, 1.20f, false, true},
      {"Living_FloorLamp", 0.26f, 0.54f, 0.62f, 0.90f, 1.76f, false, true},
      {"Living_PottedPlant", 0.22f, 3.88f, 0.66f, 4.32f, 1.35f, false, true},
      {"Living_WorkDesk", 0.86f, 3.78f, 2.08f, 4.44f, 1.16f, false, true},
      {"Living_DeskChair", 1.20f, 3.26f, 1.74f, 3.78f, 0.96f, false, true},
      {"Kitchen_Fridge", 6.72f, 0.14f, 7.46f, 0.84f, 1.98f, false, true},
      {"Kitchen_CounterNorth", 7.46f, 0.14f, 9.86f, 0.78f, kKitchenCounterHeightM, false, true},
      {"Kitchen_CounterEast", 9.22f, 0.76f, 9.86f, 2.60f, kKitchenCounterHeightM, false, true},
      {"Kitchen_DiningTable", 7.84f, 3.24f, 9.02f, 4.06f, 0.75f, false, true},
      {"Kitchen_DiningStool", 8.10f, 2.90f, 8.54f, 3.24f, 0.78f, false, true},
      {"Bedroom_Bed", 0.14f, 5.18f, 2.26f, 6.82f, 1.16f, false, true},
      {"Bedroom_Nightstand", 0.14f, 4.60f, 0.72f, 5.12f, 0.90f, false, true},
      {"Bedroom_SouthNightstand", 0.14f, 6.86f, 0.72f, 7.36f, 0.90f, false, true},
      {"Bedroom_Wardrobe", 4.64f, 5.44f, 5.34f, 7.34f, 2.18f, false, true},
      {"Bedroom_LaundryHamper", 2.96f, 6.82f, 3.44f, 7.30f, 0.60f, false, true},
      {"Bathroom_Toilet", 6.56f, 6.56f, 7.04f, 7.36f, 0.88f, false, true},
      {"Bathroom_Vanity", 7.18f, 4.56f, 8.62f, 5.16f, kBathroomSinkHeightM, false, true},
      {"Bathroom_ShowerGlass", 8.72f, 6.36f, 8.78f, 7.36f, 2.12f, false, true},
      {"Bathroom_SpaStool", 9.38f, 5.45f, 9.72f, 5.79f, 0.48f, false, true},
      {"Bathroom_TowelBar", 5.46f, 5.94f, 5.60f, 6.56f, 1.62f, false, true},
      {"Wall_PartyEast_North", 9.86f, 0.14f, 10.00f, kWanddurchbruchZMin + 0.036f, kApartmentCeilingY, true, true},
      {"Wall_PartyEast_South", 9.86f, kWanddurchbruchZMax - 0.036f, 10.00f, 7.36f, kApartmentCeilingY, true, true},
      {"Wall_TwinLichthof_North", 10.00f, 4.44f, kTwinLichthofMaxX + 0.14f, 4.58f, kApartmentCeilingY, true, true},
      {"Wall_TwinLichthof_Void", 10.00f, 4.58f, kTwinLichthofMaxX + 0.14f, 7.50f, kApartmentCeilingY, true, true},
      {"Wall_TwinPartition_West", kTwinLichthofMaxX, 4.44f, kTwinSouthDoorMinX, 4.56f, kApartmentCeilingY, true, true},
      {"Wall_TwinPartition_East", kTwinSouthDoorMaxX, 4.44f, kTwinApartmentMaxX - 0.14f, 4.56f, kApartmentCeilingY, true, true},
      {"Twin_StudyDesk", 12.18f, 0.43f, 15.22f, 1.22f, 0.76f, false, true},
      {"Twin_StudyChair", 13.38f, 1.32f, 13.92f, 1.82f, 0.80f, false, true},
      {"Twin_BookcaseEast", 16.66f, 0.22f, 17.06f, 4.28f, 2.52f, false, true},
      {"Twin_ReadingChair", 10.72f, 0.68f, 11.58f, 1.54f, 0.82f, false, true},
      {"Twin_SideTable", 11.66f, 0.56f, 12.10f, 1.00f, 0.53f, false, true},
      {"Twin_FloorLamp", 10.34f, 0.44f, 10.70f, 0.80f, 1.72f, false, true},
      {"Twin_PantryShelving", 14.12f, 4.56f, 16.28f, 5.06f, 2.18f, false, true},
      {"Twin_LinenChest", 13.02f, 6.66f, 14.58f, 7.26f, 0.78f, false, true},
      {"Twin_YogaRack", 16.48f, 6.70f, 17.06f, 7.34f, 1.40f, false, true},
      {"Twin_CornerPlant", 16.32f, 5.96f, 16.78f, 6.44f, 1.25f, false, true},
  };
}

bool is_walkable_point_2d(const std::vector<WalkObstacle2D>& obstacles, float x, float z, float char_radius_m) noexcept {
  if (!std::isfinite(x) || !std::isfinite(z)) return false;
  const float r = sanitize_float(char_radius_m, 0.05f, 0.45f, kApartmentDefaultCharRadiusM);
  const float lo = kApartmentExteriorWallThick + r;
  if (x < lo - 1e-4f || x > kTwinApartmentMaxX - lo + 1e-4f || z < lo - 1e-4f || z > kApartmentDepthZ - lo + 1e-4f) {
    return false;
  }
  const float r2 = (r - 1e-4f) * (r - 1e-4f);
  for (const auto& o : obstacles) {
    if (!o.enabled) continue;
    const float dx = x - std::clamp(x, o.min_x, o.max_x), dz = z - std::clamp(z, o.min_z, o.max_z);
    if (dx * dx + dz * dz < r2) return false;
  }
  return true;
}

WalkCollisionResult resolve_apartment_walk_collision(
    const std::vector<WalkObstacle2D>& obstacles, const std::array<float, 2>& prev_xz,
    const std::array<float, 2>& desired_xz, float char_radius_m) noexcept {
  const float r = sanitize_float(char_radius_m, 0.05f, 0.45f, kApartmentDefaultCharRadiusM);
  const float min_x = kApartmentExteriorWallThick + r, max_x = kTwinApartmentMaxX - min_x;
  const float min_z = kApartmentExteriorWallThick + r, max_z = kApartmentDepthZ - min_z;
  float px = sanitize_float(prev_xz[0], min_x, max_x, 4.35f), pz = sanitize_float(prev_xz[1], min_z, max_z, 2.25f);
  const float tx = sanitize_float(desired_xz[0], -100.0f, 100.0f, px), tz = sanitize_float(desired_xz[1], -100.0f, 100.0f, pz);

  WalkCollisionResult out{};
  const float tdx = tx - px, tdz = tz - pz;
  const int substeps = std::clamp(static_cast<int>(std::ceil(std::hypot(tdx, tdz) / std::max(0.04f, 0.35f * r))), 1, 128);
  const float sdx = tdx / static_cast<float>(substeps), sdz = tdz / static_cast<float>(substeps);

  for (int s = 0; s < substeps; ++s) {
    px += sdx;
    pz += sdz;
    for (int iter = 0; iter < 4; ++iter) {
      if (px < min_x) { px = min_x; out.clamped_to_bounds = out.collided = true; }
      if (px > max_x) { px = max_x; out.clamped_to_bounds = out.collided = true; }
      if (pz < min_z) { pz = min_z; out.clamped_to_bounds = out.collided = true; }
      if (pz > max_z) { pz = max_z; out.clamped_to_bounds = out.collided = true; }
      for (size_t i = 0u; i < obstacles.size(); ++i) {
        const auto& o = obstacles[i];
        if (!o.enabled) continue;
        const float vx = px - std::clamp(px, o.min_x, o.max_x), vz = pz - std::clamp(pz, o.min_z, o.max_z);
        const float d2 = vx * vx + vz * vz;
        if (d2 >= r * r) continue;
        out.collided = true;
        out.hit_obstacle_index = static_cast<int>(i);
        if (d2 > 1e-10f) {
          const float d = std::sqrt(d2), push = (r - d) + 1e-4f;
          px += (vx / d) * push;
          pz += (vz / d) * push;
        } else {
          const float dl = px - o.min_x, dr = o.max_x - px, db = pz - o.min_z, dt = o.max_z - pz;
          const float m = std::min(std::min(dl, dr), std::min(db, dt));
          if (m == dl) px = o.min_x - r - 1e-4f;
          else if (m == dr) px = o.max_x + r + 1e-4f;
          else if (m == db) pz = o.min_z - r - 1e-4f;
          else pz = o.max_z + r + 1e-4f;
        }
      }
    }
  }
  out.resolved_xz = {std::clamp(px, min_x, max_x), std::clamp(pz, min_z, max_z)};
  out.room = classify_room_at(out.resolved_xz[0], out.resolved_xz[1]);
  return out;
}

std::vector<std::array<float, 2>> plan_apartment_walk_path(
    const std::vector<WalkObstacle2D>& obstacles, const std::array<float, 2>& from_xz,
    const std::array<float, 2>& to_xz, float char_radius_m) {
  const float r = sanitize_float(char_radius_m, 0.05f, 0.45f, kApartmentDefaultCharRadiusM);
  const F2 start{sanitize_float(from_xz[0], 0.0f, kTwinApartmentMaxX, 4.35f), sanitize_float(from_xz[1], 0.0f, kApartmentDepthZ, 2.25f)};
  const F2 goal{sanitize_float(to_xz[0], 0.0f, kTwinApartmentMaxX, 4.35f), sanitize_float(to_xz[1], 0.0f, kApartmentDepthZ, 2.25f)};
  if (is_walkable_point_2d(obstacles, start[0], start[1], r) &&
      is_walkable_point_2d(obstacles, goal[0], goal[1], r) &&
      segment_is_walkable(obstacles, start, goal, r)) {
    return {start, goal};
  }

  constexpr float kCell = 0.10f;
  constexpr int kNx = 172, kNz = 75, kTotal = kNx * kNz;
  auto cc = [](int ix, int iz) noexcept -> F2 { return {(static_cast<float>(ix) + 0.5f) * kCell, (static_cast<float>(iz) + 0.5f) * kCell}; };
  auto idx_of = [](int ix, int iz) noexcept -> int { return iz * kNx + ix; };

  std::vector<uint8_t> walk(static_cast<size_t>(kTotal), 0u);
  for (int iz = 0; iz < kNz; ++iz) {
    for (int ix = 0; ix < kNx; ++ix) {
      const F2 c = cc(ix, iz);
      if (is_walkable_point_2d(obstacles, c[0], c[1], r + 0.010f)) walk[static_cast<size_t>(idx_of(ix, iz))] = 1u;
    }
  }
  auto nearest_cell = [&](const F2& p) -> int {
    const int bx = std::clamp(static_cast<int>(p[0] / kCell), 0, kNx - 1);
    const int bz = std::clamp(static_cast<int>(p[1] / kCell), 0, kNz - 1);
    if (walk[static_cast<size_t>(idx_of(bx, bz))] != 0u) return idx_of(bx, bz);
    int best = -1;
    float best_d2 = 1e30f;
    for (int dz = -4; dz <= 4; ++dz) {
      for (int dx = -4; dx <= 4; ++dx) {
        const int ix = bx + dx, iz = bz + dz;
        if (ix < 0 || ix >= kNx || iz < 0 || iz >= kNz) continue;
        const int id = idx_of(ix, iz);
        if (walk[static_cast<size_t>(id)] == 0u) continue;
        const F2 c = cc(ix, iz);
        const float d2 = (c[0] - p[0]) * (c[0] - p[0]) + (c[1] - p[1]) * (c[1] - p[1]);
        if (d2 < best_d2) { best_d2 = d2; best = id; }
      }
    }
    return best;
  };
  const int s_cell = nearest_cell(start), g_cell = nearest_cell(goal);
  if (s_cell < 0 || g_cell < 0) return {};

  std::vector<float> dist(static_cast<size_t>(kTotal), std::numeric_limits<float>::infinity());
  std::vector<int> parent(static_cast<size_t>(kTotal), -1);
  using Node = std::pair<float, int>;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
  dist[static_cast<size_t>(s_cell)] = 0.0f;
  pq.push({0.0f, s_cell});
  constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1}, kDz[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  constexpr float kCost[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};

  while (!pq.empty()) {
    const auto [d, u] = pq.top();
    pq.pop();
    if (d > dist[static_cast<size_t>(u)]) continue;
    if (u == g_cell) break;
    const int ux = u % kNx, uz = u / kNx;
    for (int dir = 0; dir < 8; ++dir) {
      const int nx = ux + kDx[dir], nz = uz + kDz[dir];
      if (nx < 0 || nx >= kNx || nz < 0 || nz >= kNz) continue;
      const int v = idx_of(nx, nz);
      if (walk[static_cast<size_t>(v)] == 0u) continue;
      if (dir >= 4 && (walk[static_cast<size_t>(idx_of(ux + kDx[dir], uz))] == 0u ||
                       walk[static_cast<size_t>(idx_of(ux, uz + kDz[dir]))] == 0u)) continue;
      const float nd = d + kCost[dir];
      if (nd < dist[static_cast<size_t>(v)]) {
        dist[static_cast<size_t>(v)] = nd;
        parent[static_cast<size_t>(v)] = u;
        pq.push({nd, v});
      }
    }
  }
  if (!std::isfinite(dist[static_cast<size_t>(g_cell)])) return {};

  std::vector<F2> raw;
  for (int cur = g_cell; cur >= 0; cur = parent[static_cast<size_t>(cur)]) raw.push_back(cc(cur % kNx, cur / kNx));
  std::reverse(raw.begin(), raw.end());
  if (is_walkable_point_2d(obstacles, start[0], start[1], r)) raw.insert(raw.begin(), start);
  if (is_walkable_point_2d(obstacles, goal[0], goal[1], r)) raw.push_back(goal);

  std::vector<F2> smooth{raw.front()};
  size_t anchor = 0u;
  while (anchor + 1u < raw.size()) {
    size_t far_idx = anchor + 1u;
    for (size_t cand = raw.size() - 1u; cand > anchor + 1u; --cand) {
      if (segment_is_walkable(obstacles, raw[anchor], raw[cand], r)) { far_idx = cand; break; }
    }
    smooth.push_back(raw[far_idx]);
    anchor = far_idx;
  }
  return smooth;
}

// ============================================================================
// Smart Interactive Object Registry (17 Objects) & Contextual `[E]` Lookup
// ============================================================================

std::vector<ApartmentSmartObject> build_apartment_smart_objects() {
  return {
      {SmartObjectKind::Toilet, "toilet", "Anatomical Ceramic Toilet", ApartmentRoomId::Bathroom,
       {kToiletCenterX, kToiletSeatHeightM, kToiletCenterZ}, {kToiletCenterX, 0.0f, 6.14f}, 0.0f, kToiletSeatHeightM, 1.30f,
       {"sit_chair", "urination_squat", "urination_stand", "squat_deep"}},
      {SmartObjectKind::BidetHandShower, "bidet_hand_shower", "Handheld Hygienic Bidet Sprayer", ApartmentRoomId::Bathroom,
       {6.22f, kBidetMountHeightM, 7.26f}, {6.20f, 0.0f, 6.72f}, 0.0f, kBidetMountHeightM, 1.15f, {"reach_grab", "sit_chair", "urination_squat"}},
      {SmartObjectKind::WaterGlass, "water_glass", "300 mL Drinking Glass", ApartmentRoomId::Kitchenette,
       {9.42f, kKitchenCounterHeightM, 1.58f}, {8.78f, 0.0f, 1.58f}, kHalfPi, kKitchenCounterHeightM, 1.25f, {"drink_cup", "reach_grab"}},
      {SmartObjectKind::KitchenFaucet, "kitchen_faucet", "Kitchen Sink & Swan-Neck Faucet", ApartmentRoomId::Kitchenette,
       {8.15f, kKitchenCounterHeightM, 0.46f}, {8.15f, 0.0f, 1.24f}, kPi, kKitchenCounterHeightM, 1.30f, {"reach_grab", "drink_cup"}},
      {SmartObjectKind::FoodPlate, "food_plate", "Ceramic Meal Plate", ApartmentRoomId::Kitchenette,
       {8.25f, 0.75f, 3.65f}, {7.75f, 0.0f, 2.86f}, 0.56f, 0.75f, 1.35f, {"eat_bite", "sit_chair", "reach_grab"}},
      {SmartObjectKind::Shower, "shower", "Walk-In Rain Shower", ApartmentRoomId::Bathroom,
       {9.32f, kShowerRainHeadHeightM, 6.86f}, {9.32f, 0.0f, 6.86f}, kHalfPi, 0.016f, 1.25f, {"idle_breathe", "overhead_stretch", "garment_peel_remove"}},
      {SmartObjectKind::BathroomSink, "bathroom_sink", "Bathroom Vanity Sink", ApartmentRoomId::Bathroom,
       {7.85f, kBathroomSinkHeightM, 4.86f}, {7.85f, 0.0f, 5.56f}, kPi, kBathroomSinkHeightM, 1.25f, {"reach_grab", "brush_hair", "tie_ponytail", "blow_nose"}},
      {SmartObjectKind::ToothbrushSet, "toothbrush_set", "Toothbrush Cup & Toothpaste Set", ApartmentRoomId::Bathroom,
       {8.40f, kBathroomSinkHeightM, 4.82f}, {8.40f, 0.0f, 5.56f}, kPi, kBathroomSinkHeightM, 1.15f, {"reach_grab", "saliva_swallow"}},
      {SmartObjectKind::BathTowel, "bath_towel", "Hanging Cotton Bath Towel", ApartmentRoomId::Bathroom,
       {5.54f, 1.15f, 6.25f}, {5.96f, 0.0f, 6.25f}, -kHalfPi, 1.28f, 1.15f, {"reach_grab", "garment_pick_up_floor", "garment_hold_carry"}},
      {SmartObjectKind::Bed, "bed", "Queen Bed", ApartmentRoomId::Bedroom,
       {1.24f, kBedMattressHeightM, 6.00f}, {2.70f, 0.0f, 6.00f}, -kHalfPi, kBedMattressHeightM, 1.75f, {"lie_supine", "lie_prone", "lie_side", "sit_chair"}},
      {SmartObjectKind::Sofa, "sofa", "Living Room 3-Seat Sofa", ApartmentRoomId::LivingStudio,
       {0.64f, 0.44f, 2.15f}, {1.35f, 0.0f, 2.15f}, -kHalfPi, 0.44f, 1.35f, {"sit_chair", "sit_cross_legged", "lie_side"}},
      {SmartObjectKind::DeskChair, "desk_chair", "Work Desk & Ergonomic Chair", ApartmentRoomId::LivingStudio,
       {1.47f, 0.46f, 3.52f}, {1.47f, 0.0f, 2.94f}, 0.0f, 0.46f, 1.25f, {"sit_chair", "type_keyboard", "check_watch"}},
      {SmartObjectKind::YogaMat, "yoga_mat", "Gymnastics & Yoga Mat", ApartmentRoomId::LivingStudio,
       {5.32f, 0.32f, 4.26f}, {5.32f, 0.0f, 3.72f}, 0.0f, 0.012f, 1.40f,
       {"vertical_split", "front_split", "backbend_bridge", "yoga_tree_balance", "pushup", "sit_cross_legged", "forward_fold", "lunge_stretch", "sway_dance"}},
      {SmartObjectKind::Wardrobe, "wardrobe", "Walk-In Open Wardrobe", ApartmentRoomId::Bedroom,
       {4.96f, 1.15f, 6.38f}, {4.16f, 0.0f, 6.38f}, kHalfPi, 0.90f, 1.35f, {"garment_put_on_wear", "garment_undress_pull_off", "garment_peel_remove", "garment_inspect_held"}},
      {SmartObjectKind::LaundryHamper, "laundry_hamper", "Woven Laundry Hamper", ApartmentRoomId::Bedroom,
       {3.20f, 0.60f, 7.06f}, {3.20f, 0.0f, 6.40f}, 0.0f, 0.60f, 1.20f, {"garment_drop_toss", "garment_pick_up_floor", "garment_hold_carry"}},
      {SmartObjectKind::WallMirror, "wall_mirror", "Full-Length Studio Mirror & Ballet Barre", ApartmentRoomId::LivingStudio,
       {3.10f, 1.12f, 4.39f}, {3.10f, 0.0f, 3.65f}, 0.0f, 1.12f, 1.45f, {"brush_hair", "tie_ponytail", "hair_flip_slow", "hands_on_hips", "sway_dance"}},
      {SmartObjectKind::BathroomDoor, "bathroom_door", "Bathroom Door", ApartmentRoomId::LivingStudio,
       {6.10f, 1.05f, 4.56f}, {6.10f, 0.0f, 3.96f}, 0.0f, 1.05f, 1.25f, {"reach_grab"}},
  };
}

const ApartmentSmartObject* find_smart_object_by_kind(
    const std::vector<ApartmentSmartObject>& objects, SmartObjectKind kind) noexcept {
  for (const auto& o : objects) {
    if (o.kind == kind) return &o;
  }
  return nullptr;
}

SmartObjectQueryHit find_nearest_smart_object(
    const std::vector<ApartmentSmartObject>& objects, const std::array<float, 3>& char_pos,
    float char_yaw_rad, float max_dist_m) noexcept {
  SmartObjectQueryHit best{};
  if (!std::isfinite(char_pos[0]) || !std::isfinite(char_pos[2])) return best;
  const float yaw = sanitize_float(char_yaw_rad, -1e5f, 1e5f, 0.0f);
  const float max_d = sanitize_float(max_dist_m, 0.05f, 10.0f, 1.60f);
  const float fx = std::sin(yaw), fz = std::cos(yaw);
  float best_score = 1e30f;
  for (size_t i = 0u; i < objects.size(); ++i) {
    const auto& obj = objects[i];
    const float dx = obj.world_pos[0] - char_pos[0], dz = obj.world_pos[2] - char_pos[2];
    const float d_xz = std::hypot(dx, dz);
    if (d_xz > max_d) continue;
    const float f_cos = (d_xz > 1e-4f) ? std::clamp((dx * fx + dz * fz) / d_xz, -1.0f, 1.0f) : 1.0f;
    const float score = d_xz - 0.25f * f_cos;
    if (score < best_score) {
      best_score = score;
      best = {&obj, i, d_xz, f_cos, score};
    }
  }
  return best;
}

// ============================================================================
// Top-Level Builders & ApartmentWorld Dynamic Update Methods
// ============================================================================

bs::anatomy::ProceduralBoneMesh build_water_glass_fluid_mesh(
    const WaterGlassPose& pose, float fill_01, const std::array<float, 3>& tint_rgb) {
  return build_water_glass_fluid_mesh_impl(pose, fill_01, tint_rgb);
}

bs::anatomy::ProceduralBoneMesh build_toilet_bowl_water_mesh(
    float fill_01, const std::array<float, 3>& turbidity_rgb, float swirl_phase, float* out_bowl_water_y) {
  return build_toilet_bowl_water_mesh_impl(fill_01, turbidity_rgb, swirl_phase, out_bowl_water_y);
}

std::vector<bs::anatomy::ProceduralBoneMesh> build_apartment_world_meshes(
    const ApartmentDynamicState& state, std::vector<ApartmentMaterialStyle>* out_materials) {
  std::vector<bs::anatomy::ProceduralBoneMesh> meshes(kApartmentMeshGroupCount);
  bs::parallel_for_range(0u, kApartmentMeshGroupCount, [&](size_t b, size_t e) {
    for (size_t idx = b; idx < e; ++idx) {
      switch (idx) {
        case kMeshIdxFloorAndWalls: meshes[idx] = build_floor_and_walls_mesh(state); break;
        case kMeshIdxLivingFurniture: meshes[idx] = build_living_furniture_mesh(); break;
        case kMeshIdxKitchenAndGlass: meshes[idx] = build_kitchen_and_glass_mesh(state); break;
        case kMeshIdxBedroom: meshes[idx] = build_bedroom_mesh(); break;
        case kMeshIdxBathroomToilet: meshes[idx] = build_bathroom_toilet_mesh(state); break;
        case kMeshIdxBathroomShowerVanity: meshes[idx] = build_bathroom_shower_vanity_mesh(); break;
        case kMeshIdxDynamicWaterGlassFluid:
          meshes[idx] = build_water_glass_fluid_mesh_impl(
              state.water_glass.pose, state.water_glass.water_fill_01, state.water_glass.liquid_tint_rgb);
          break;
        case kMeshIdxDynamicToiletBowlWater:
          meshes[idx] = build_toilet_bowl_water_mesh_impl(
              state.toilet.bowl_fill_01, state.toilet.turbidity_rgb, state.toilet.swirl_phase, nullptr);
          break;
        default: break;
      }
    }
  }, 1u);
  if (out_materials != nullptr) *out_materials = build_apartment_materials(state);
  return meshes;
}

ApartmentWorld build_apartment_world(const ApartmentDynamicState& initial_state) {
  ApartmentWorld w{};
  w.state = initial_state;
  w.state.toilet.bowl_fill_01 = sanitize_float(w.state.toilet.bowl_fill_01, 0.0f, 1.0f, 0.45f);
  w.state.toilet.bowl_water_y = 0.215f + 0.120f * w.state.toilet.bowl_fill_01;
  w.state.water_glass.water_fill_01 = sanitize_float(w.state.water_glass.water_fill_01, 0.0f, 1.0f, 0.72f);
  w.state.bathroom_door_open_01 = sanitize_float(w.state.bathroom_door_open_01, 0.0f, 1.0f, 1.0f);
  w.obstacles = build_apartment_walk_obstacles(w.state.bathroom_door_open_01);
  w.smart_objects = build_apartment_smart_objects();
  w.meshes = build_apartment_world_meshes(w.state, &w.materials);
  return w;
}

void ApartmentWorld::update_water_glass_mesh(const WaterGlassPose& pose, float fill_01, float tilt_rad) {
  WaterGlassPose eff = pose;
  eff.world_pos = sanitize_glass_base(pose.world_pos);
  eff.yaw_rad = sanitize_float(pose.yaw_rad, -1e4f, 1e4f, 0.0f);
  eff.tilt_rad = sanitize_float(tilt_rad, -1.25f, 1.25f, 0.0f);
  state.water_glass.pose = eff;
  state.water_glass.water_fill_01 = sanitize_float(fill_01, 0.0f, 1.0f, 0.72f);
  if (meshes.size() < kApartmentMeshGroupCount) {
    meshes = build_apartment_world_meshes(state, &materials);
    return;
  }
  meshes[kMeshIdxKitchenAndGlass] = build_kitchen_and_glass_mesh(state);
  meshes[kMeshIdxDynamicWaterGlassFluid] = build_water_glass_fluid_mesh_impl(
      state.water_glass.pose, state.water_glass.water_fill_01, state.water_glass.liquid_tint_rgb);
}

void ApartmentWorld::update_toilet_water_mesh(float fill_01, const std::array<float, 3>& turbidity_rgb, float swirl_phase) {
  state.toilet.bowl_fill_01 = sanitize_float(fill_01, 0.0f, 1.0f, 0.45f);
  state.toilet.turbidity_rgb = sanitize_rgb(turbidity_rgb);
  state.toilet.swirl_phase = sanitize_float(swirl_phase, -1e5f, 1e5f, 0.0f);
  if (meshes.size() < kApartmentMeshGroupCount) meshes = build_apartment_world_meshes(state, &materials);
  meshes[kMeshIdxDynamicToiletBowlWater] = build_toilet_bowl_water_mesh_impl(
      state.toilet.bowl_fill_01, state.toilet.turbidity_rgb, state.toilet.swirl_phase, &state.toilet.bowl_water_y);
  if (materials.size() == kApartmentMeshGroupCount) materials[kMeshIdxDynamicToiletBowlWater].base_color_linear = state.toilet.turbidity_rgb;
}

void ApartmentWorld::update_toilet_seat_and_lid(float seat_open_01, float lid_open_01) {
  state.toilet.seat_open_01 = sanitize_float(seat_open_01, 0.0f, 1.0f, 0.0f);
  state.toilet.lid_open_01 = sanitize_float(lid_open_01, 0.0f, 1.0f, 1.0f);
  if (meshes.size() < kApartmentMeshGroupCount) { meshes = build_apartment_world_meshes(state, &materials); return; }
  meshes[kMeshIdxBathroomToilet] = build_bathroom_toilet_mesh(state);
}

void ApartmentWorld::update_bathroom_door(float open_01) {
  state.bathroom_door_open_01 = sanitize_float(open_01, 0.0f, 1.0f, 1.0f);
  obstacles = build_apartment_walk_obstacles(state.bathroom_door_open_01);
  if (meshes.size() < kApartmentMeshGroupCount) { meshes = build_apartment_world_meshes(state, &materials); return; }
  meshes[kMeshIdxFloorAndWalls] = build_floor_and_walls_mesh(state);
}

WalkCollisionResult ApartmentWorld::resolve_walk_collision(const std::array<float, 2>& prev_xz, const std::array<float, 2>& desired_xz, float r) const noexcept {
  return resolve_apartment_walk_collision(obstacles, prev_xz, desired_xz, r);
}
std::vector<std::array<float, 2>> ApartmentWorld::plan_walk_path(const std::array<float, 2>& from_xz, const std::array<float, 2>& to_xz, float r) const {
  return plan_apartment_walk_path(obstacles, from_xz, to_xz, r);
}
const ApartmentSmartObject* ApartmentWorld::find_smart_object(SmartObjectKind kind) const noexcept {
  return find_smart_object_by_kind(smart_objects, kind);
}
SmartObjectQueryHit ApartmentWorld::find_nearest_smart_object(const std::array<float, 3>& char_pos, float char_yaw_rad, float max_dist_m) const noexcept {
  return bs::scene::find_nearest_smart_object(smart_objects, char_pos, char_yaw_rad, max_dist_m);
}
void update_water_glass_mesh(ApartmentWorld& world, const WaterGlassPose& pose, float fill_01, float tilt_rad) {
  world.update_water_glass_mesh(pose, fill_01, tilt_rad);
}
void update_toilet_water_mesh(ApartmentWorld& world, float fill_01, const std::array<float, 3>& turbidity_rgb, float swirl_phase) {
  world.update_toilet_water_mesh(fill_01, turbidity_rgb, swirl_phase);
}

}  // namespace bs::scene
