// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Scandinavian Interior Architecture & Decor Detail Builders
 * (`bs::scene::detail`, C++20/C++23).
 *
 * Companion module to `apartment_world.cpp` providing:
 *   - Shared watertight outward-wound procedural mesh builder (`ApartmentMeshBuilder`)
 *     supporting beveled rounded cabinetry, sculpted superellipsoid cushions/duvets,
 *     floor-to-ceiling pleated linen drapery, curved multi-leaf botanical foliage,
 *     tapered turned oak joinery, and smooth elliptical porcelain vessels.
 *   - Room-scale architectural & furniture detail synthesizers stamped per-vertex
 *     with the photorealistic Scandinavian material IDs (`apartment_mat` 240..254).
 *
 * Strictly English ASCII only. Compiles identically under BS_EDITION_FULL=1 and 0.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "scene/apartment_world.h"

namespace bs::scene::detail {

using F3 = std::array<float, 3>;
using F2 = std::array<float, 2>;
using MatKind = bs::anatomy::BoneMaterialKind;

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kHalfPi = 1.57079632679489661923f;

inline constexpr float kToiletCenterX = 6.80f;
inline constexpr float kToiletCenterZ = 6.82f;
inline constexpr float kToiletHingeZ = 7.05f;
inline constexpr float kBathDoorMinX = 5.65f;
inline constexpr float kBathDoorMaxX = 6.55f;
inline constexpr float kBedDoorMinX = 4.10f;
inline constexpr float kBedDoorMaxX = 5.00f;

inline float sanitize_float(float v, float lo, float hi, float fallback) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}
inline F3 add3(const F3& a, const F3& b) noexcept { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline F3 sub3(const F3& a, const F3& b) noexcept { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline F3 mul3(const F3& a, float s) noexcept { return {a[0] * s, a[1] * s, a[2] * s}; }
inline F3 neg3(const F3& a) noexcept { return {-a[0], -a[1], -a[2]}; }
inline float dot3(const F3& a, const F3& b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline F3 cross3(const F3& a, const F3& b) noexcept {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline float len3(const F3& a) noexcept { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
inline F3 norm3(const F3& a, const F3& fb = {0.0f, 1.0f, 0.0f}) noexcept {
  const float l = len3(a);
  return (!std::isfinite(l) || l < 1e-8f) ? fb : mul3(a, 1.0f / l);
}
inline F3 clamp_envelope(const F3& p) noexcept {
  return {sanitize_float(p[0], 0.0f, kApartmentWidthX, 0.0f),
          sanitize_float(p[1], 0.0f, kApartmentCeilingY, 0.0f),
          sanitize_float(p[2], 0.0f, kApartmentDepthZ, 0.0f)};
}
inline F3 sanitize_glass_base(const F3& p) noexcept {
  return {sanitize_float(p[0], 0.14f, kApartmentWidthX - 0.14f, 9.42f),
          sanitize_float(p[1], kApartmentFloorSurfaceY, kApartmentCeilingY - 0.14f, kKitchenCounterHeightM),
          sanitize_float(p[2], 0.14f, kApartmentDepthZ - 0.14f, 1.58f)};
}
inline F3 sanitize_rgb(const F3& c) noexcept {
  return {sanitize_float(c[0], 0.02f, 1.0f, 0.80f),
          sanitize_float(c[1], 0.02f, 1.0f, 0.93f),
          sanitize_float(c[2], 0.02f, 1.0f, 0.98f)};
}
inline F3 face_normal(const F3& a, const F3& b, const F3& c) noexcept {
  return norm3(cross3(sub3(b, a), sub3(c, a)));
}

inline std::pair<float, float> toilet_inner_radii(float y) noexcept {
  const float t = std::clamp((y - kToiletBowlTrapY) / (kToiletRimHeightM - kToiletBowlTrapY), 0.0f, 1.0f);
  const float s = std::pow(t, 0.62f);
  return {0.048f + (0.135f - 0.048f) * s, 0.062f + (0.180f - 0.062f) * s};
}

// ============================================================================
// Shared Watertight Outward-Wound Procedural Mesh Builder
// ============================================================================

struct ApartmentMeshBuilder {
  bs::anatomy::ProceduralBoneMesh mesh{};

  void init(const char* fma, const char* name, MatKind def_mat, float hu = 200.0f);

  uint32_t push_vertex(const F3& pos, const F3& nrm, uint8_t mat_id,
                       F2 uv = {0.5f, 0.5f}, uint8_t ao = 232u);

  void push_tri_idx(uint32_t a, uint32_t b, uint32_t c);

  void add_flat_quad(const F3& a, const F3& b, const F3& c, const F3& d,
                     uint8_t mat_id, float u_tag = 0.5f, float v_tag = 0.5f, uint8_t ao = 232u);

  void add_box(float x0, float y0, float z0, float x1, float y1, float z1,
               uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void add_oriented_box(const F3& origin, const F3& rx, const F3& uy, const F3& fz,
                        float lx0, float ly0, float lz0, float lx1, float ly1, float lz1,
                        uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void recompute_smooth_normals(size_t v_begin, size_t t_begin);

  void stitch_closed_rings(uint32_t bot_p, uint32_t top_p,
                           const std::vector<uint32_t>& rings, size_t rc, int segs);

  void add_lathe_oriented(const F3& origin, const F3& ax_r, const F3& ax_u, const F3& ax_f,
                          const std::vector<F3>& profile, int segs,
                          uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void add_elliptical_lathe_closed(float cx, float cz, const std::vector<F3>& profile, int segs,
                                   uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void add_vertical_frustum(float cx, float cz, float y0, float y1, float r0, float r1, int segs,
                            uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void add_ellipsoid(const F3& center, float rx, float ry, float rz, int rings, int segs,
                     uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void add_tube_path(const std::vector<F3>& pts, float radius, int segs,
                     uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void add_tapered_tube_path(const std::vector<F3>& pts, const std::vector<float>& radii, int segs,
                             uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 232u);

  void add_oval_ring_oriented(const F3& pivot, const F3& rx_axis, const F3& uy_axis, const F3& fz_axis,
                              float local_cz, float ly_bot, float ly_top,
                              float orx, float orz, float irx, float irz, int segs,
                              uint8_t mat_id, float u_tag = 0.92f);

  void add_oval_disc_oriented(const F3& pivot, const F3& rx_axis, const F3& uy_axis, const F3& fz_axis,
                              float local_cz, float ly_bot, float ly_top, float rx, float rz, int segs,
                              uint8_t mat_id, float u_tag = 0.92f);

  /// Watertight rounded-rectangle prism with top/bottom chamfers for modern joinery & cushions.
  void add_rounded_box(float x0, float y0, float z0, float x1, float y1, float z1,
                       float corner_r, float edge_bevel, int corner_segs,
                       uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 234u);

  /// Watertight vertical XY rounded-rectangle panel extruded along Z (e.g. backlit bathroom mirror).
  void add_rounded_panel_z(float x0, float y0, float z0, float x1, float y1, float z1,
                           float corner_r, float edge_bevel, int corner_segs,
                           uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 244u);

  /// Watertight superellipsoid cushion / pillow with optional gentle center dimple & organic loft.
  void add_plump_cushion(const F3& center, float hx, float hy, float hz,
                         float yaw_rad, float pitch_rad, float p_xz, float p_y,
                         float center_indent, int rings, int segs,
                         uint8_t mat_id, float u_tag = 0.5f, uint8_t ao = 238u);

  /// Watertight floor-to-ceiling pleated linen drapery panel spanning between two XZ endpoints.
  void add_pleated_curtain(float x0, float z0, float x1, float z1,
                           float y_bot, float y_top, int pleat_count, float pleat_amp,
                           float thickness, uint8_t mat_id, float u_tag = 0.62f, uint8_t ao = 236u);

  /// Watertight 3D sculpted arched botanical leaf blade with central V-fold & organic droop.
  void add_sculpted_botanical_leaf(const F3& stem_tip, const F3& leaf_dir, const F3& leaf_up,
                                   float length, float width, float arch_drop, float thickness,
                                   uint8_t mat_id, float u_tag = 0.55f, uint8_t ao = 236u);
};

// ============================================================================
// Modular Architectural, Furniture, Botanical & Fixture Detail Builders
// ============================================================================

/// Appends recessed architectural windows, oak sills, curtains, baseboards, downlights & pendant.
void append_architectural_shell_details(ApartmentMeshBuilder& mb, const ApartmentDynamicState& state);

/// Appends a framed minimalist Scandinavian gallery artwork flush on a wall.
void append_framed_wall_art_z(ApartmentMeshBuilder& mb, float x0, float x1, float y0, float y1,
                              float z_wall, bool faces_pos_z, float accent_u_tag);

void append_framed_wall_art_x(ApartmentMeshBuilder& mb, float z0, float z1, float y0, float y1,
                              float x_wall, bool faces_pos_x, float accent_u_tag);

/// Appends a sculpted multi-leaf potted Monstera/Ficus plant in a tapered ceramic planter.
void append_sculpted_potted_plant(ApartmentMeshBuilder& mb, float cx, float base_y, float cz,
                                  float scale, bool on_oak_stand, uint8_t pot_mat_id);

/// Appends Scandinavian LivingStudio furniture: sofa, rug, oval coffee table, media console + TV,
/// desk + laptop + chair + desk lamp, studio mirror + barre, floor lamp, Monstera plant & art.
void append_living_studio_furniture_details(ApartmentMeshBuilder& mb);

/// Appends Scandinavian Kitchenette details: handleless cabinetry, oak countertop, subway backsplash,
/// under-cabinet LEDs, induction cooktop, oven, range hood, fridge, espresso bar, dining set & props.
void append_kitchen_and_dining_details(ApartmentMeshBuilder& mb);

/// Appends Scandinavian Bedroom details: oak upholstered bed, organic-fold duvet, pillows, knit throw,
/// twin oak nightstands + warm lamps, woven rug, walk-in wardrobe, hamper, art & windowsill plant.
void append_bedroom_furniture_details(ApartmentMeshBuilder& mb);

/// Appends luxury Bathroom shower, floating oak vanity, oval basin, backlit mirror, heated towel rail,
/// draped fluffy towels, bath mats, bidet hand shower & toothbrush set.
void append_bathroom_shower_vanity_details(ApartmentMeshBuilder& mb);

/// Appends sculpted smooth porcelain toilet, rounded cistern, dual-flush chrome button,
/// articulated seat/lid & wall-mounted toilet-paper dispenser.
void append_bathroom_toilet_details(ApartmentMeshBuilder& mb, const ApartmentDynamicState& state);

}  // namespace bs::scene::detail
