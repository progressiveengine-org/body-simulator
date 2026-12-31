// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-Layer 100% Zero-Triangle (Triangle-Free) Photorealistic Hero Human Implicit Engine.
 *
 * Lifts a full-fidelity `ProceduralSkeleton` (exact CT anatomy, RBF 3D face, eyelids, lips,
 * ears, hands, separate swimsuit/clothing garments, Gullstrand eyeballs, and 20,000-100,000+
 * fine hair curves) into 4 independent high-resolution narrow-band C2 tricubic B-spline SDF
 * volumes plus exact zero-triangle analytical primitives, then permanently discards ALL
 * triangles (`triangle_count() == 0 && triangles_traced == 0`):
 *
 *   1. `body_skin_sdf`      (~1.6 mm pitch): Full-body continuous skin + packed UV/AO/MatId
 *   2. `face_head_hd_sdf`   (~0.55 mm pitch): Ultra-HD cranial/facial C2 SDF (eyelids, lips,
 *                                             nostrils, ears, philtrum) + trilinear facial UV
 *   3. `hands_feet_hd_sdf`  (~0.75 mm pitch): Compact per-extremity HD SDFs (L/R hands & feet)
 *   4. `garment_sdf`        (~0.85 mm pitch): 100% SEPARATE finite-thickness cloth shell SDF
 *                                             (NEVER blended into skin; crisp shadow seams!)
 *   5. `eyes` (`ImplicitHeroEye`): Exact Gullstrand refractive cornea (IOR 1.376), iris/sclera
 *                                  optical UV mapping, and wet pink medial caruncle
 *   6. `hair_bvh` (`ImplicitHeroHairBvh`): 8-bin SAH flat AABB BVH of all fine tapered hair
 *                                          cylinders/capsules (scalp, ponytail, brows, lashes)
 *   7. Optional analytic `fluid_drops` and `csg_cuts` layered non-destructively over skin.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "render/implicit_sdf_renderer.h"

namespace bs::render {

constexpr int kHeroBrickInterior = 8;
constexpr int kHeroBrickPadded = 11;    // [-1 .. +9] self-contained C2 cubic B-spline stencil
constexpr int kHeroBrickVoxels =
    kHeroBrickPadded * kHeroBrickPadded * kHeroBrickPadded;  // 1331 floats
constexpr int kHeroBrickAttrSide = 9;   // [0 .. 8] interior brick corners for seamless trilinear UV/AO
constexpr int kHeroBrickAttrCount =
    kHeroBrickAttrSide * kHeroBrickAttrSide * kHeroBrickAttrSide;  // 729 attrs

/// Distinct zero-triangle mathematical layer identity (strictly separate skin vs garment!).
enum class ImplicitHeroLayerId : uint8_t {
  None = 0u,
  BodySkin = 1u,
  FaceHeadHd = 2u,
  HandsFeetHd = 3u,
  Garment = 4u,
  Eye = 5u,
  Hair = 6u,
  Fluid = 7u,
  Floor = 8u,
};

/// Packed 8-byte surface attribute per brick corner voxel (zero triangles, sub-texel UV precision).
struct ImplicitHeroVoxelAttr {
  uint16_t u16 = 0u;      // Normalized [0..1] UV.u * 65535
  uint16_t v16 = 0u;      // Normalized [0..1] UV.v * 65535
  uint8_t mat_id = 41u;   // bs::anatomy::BoneMaterialKind
  uint8_t ao8 = 230u;     // Baked cavity AO [0..255]
  uint8_t flags = 0u;     // Bit 0: has_uv, Bit 1: garment_trim, Bit 2: scalp_bed
  uint8_t aux = 0u;       // Reserved auxiliary tag
};

/// Self-contained 11x11x11 C2 tricubic B-spline SDF brick + 9x9x9 trilinear attribute brick.
struct ImplicitHeroSdfBrick {
  std::array<float, kHeroBrickVoxels> coeffs{};
  std::array<ImplicitHeroVoxelAttr, kHeroBrickAttrCount> attrs{};
};

/// Sparse Narrow-Band C2 Tricubic B-Spline Implicit Volume (stores ZERO triangles!).
struct ImplicitHeroSdfGrid {
  std::array<float, 3> origin{0.0f, 0.0f, 0.0f};
  float voxel_size = 0.0016f;
  int nbx = 0;
  int nby = 0;
  int nbz = 0;
  bool is_unsigned_shell = false;
  std::vector<int32_t> brick_indices;       // nbx * nby * nbz (-1 = empty)
  std::vector<float> coarse_corner_sdf;     // (nbx+1) * (nby+1) * (nbz+1) empty-space skip field
  std::vector<ImplicitHeroSdfBrick> bricks; // Active narrow-band bricks only
  std::array<float, 3> tight_bmin{0.0f, 0.0f, 0.0f};
  std::array<float, 3> tight_bmax{0.0f, 0.0f, 0.0f};

  [[nodiscard]] bool valid() const noexcept {
    return voxel_size > 0.0f && nbx > 0 && nby > 0 && nbz > 0 && !bricks.empty();
  }
  [[nodiscard]] std::array<float, 3> bmin() const noexcept { return origin; }
  [[nodiscard]] std::array<float, 3> bmax() const noexcept {
    const float bs = voxel_size * static_cast<float>(kHeroBrickInterior);
    return {origin[0] + static_cast<float>(nbx) * bs,
            origin[1] + static_cast<float>(nby) * bs,
            origin[2] + static_cast<float>(nbz) * bs};
  }
  [[nodiscard]] size_t brick_count() const noexcept { return bricks.size(); }
  [[nodiscard]] size_t active_voxel_count() const noexcept {
    return bricks.size() * static_cast<size_t>(kHeroBrickInterior * kHeroBrickInterior * kHeroBrickInterior);
  }
};

/// Exact analytical Gullstrand eyeball + refractive cornea + medial caruncle (zero triangles).
struct ImplicitHeroEye {
  std::array<float, 3> center{0.0f, 0.0f, 0.0f};
  std::array<float, 3> gaze_dir{0.0f, 0.0f, 1.0f};
  std::array<float, 3> right_dir{1.0f, 0.0f, 0.0f};
  std::array<float, 3> up_dir{0.0f, 1.0f, 0.0f};
  float sclera_radius = 0.01245f;
  float sclera_x_scale = 1.08f;      // Subtle horizontal canthus seal matching Eyes_GullstrandGlobes
  float cornea_radius = 0.0080f;
  float cornea_offset = 0.0054f;
  float cornea_ior = 1.376f;
  float theta_limbus = 0.445f;       // Angular half-aperture of iris limbus (rad)
  float iris_radius = 0.0058f;
  float iris_recess = 0.00045f;
  float pupil_radius_01 = 0.27f;     // Pupil / iris radius ratio
  float side_sign = 1.0f;            // +1 = left (+X), -1 = right (-X)
  std::array<float, 3> iris_color_linear{0.16f, 0.42f, 0.68f};
  std::array<float, 3> sclera_color_linear{0.84f, 0.85f, 0.86f};
  bool has_caruncle = false;
  std::array<float, 3> caruncle_center{0.0f, 0.0f, 0.0f};
  std::array<float, 3> caruncle_radii{0.0022f, 0.0015f, 0.0011f};
};

/// Compact zero-triangle tapered cylindrical hair fiber segment.
struct ImplicitHeroHairSeg {
  std::array<float, 3> p0{0.0f, 0.0f, 0.0f};
  std::array<float, 3> p1{0.0f, 0.01f, 0.0f};
  float r0 = 0.000055f;
  float r1 = 0.000040f;
  float ao0 = 0.65f;
  float ao1 = 0.85f;
  uint8_t mat_id = 186u;
};

/// Flat 32-byte AABB BVH node indexing zero-triangle hair cylinders ONLY.
struct alignas(32) ImplicitHeroHairBvhNode {
  std::array<float, 3> bmin{1e30f, 1e30f, 1e30f};
  uint32_t left_first = 0u;
  std::array<float, 3> bmax{-1e30f, -1e30f, -1e30f};
  uint32_t count = 0u;  // > 0 => leaf over `hair_indices`, 0 => internal (`left_first`, `left_first + 1`)
};

/// Complete 100% Zero-Triangle Multi-Layer Hero Human Scene (ZERO triangles stored or traced!).
struct ImplicitHeroScene {
  // 4 independent narrow-band C2 tricubic B-spline SDF layers (+ compact scalp follicular cap):
  ImplicitHeroSdfGrid body_skin_sdf;
  ImplicitHeroSdfGrid face_head_hd_sdf;
  std::vector<ImplicitHeroSdfGrid> hands_feet_hd_sdf;  // Up to 4 compact HD extremity grids
  ImplicitHeroSdfGrid garment_sdf;                     // Strictly SEPARATE from skin!
  ImplicitHeroSdfGrid scalp_cap_sdf;                   // Thin follicular scalp under-cap (0 tris!)

  // Exact zero-triangle specialized primitives:
  std::vector<ImplicitHeroEye> eyes;
  std::vector<ImplicitHeroHairSeg> hair_segments;
  std::vector<uint32_t> hair_indices;
  std::vector<ImplicitHeroHairBvhNode> hair_bvh;
  std::vector<ImplicitFluidDrop> fluid_drops;
  std::vector<ImplicitCsgCut> csg_cuts;

  std::array<float, 3> bmin{-0.4f, 0.0f, -0.3f};
  std::array<float, 3> bmax{0.4f, 1.8f, 0.3f};
  std::array<float, 3> head_bmin{-0.12f, 1.45f, -0.14f};
  std::array<float, 3> head_bmax{0.12f, 1.78f, 0.14f};
  float floor_y_m = 0.0f;
  double build_ms = 0.0;
  size_t source_triangles_discarded = 0u;

  /// Hard compile-time and runtime invariant: ZERO triangles are stored or ever traced!
  [[nodiscard]] size_t triangle_count() const noexcept { return 0u; }

  [[nodiscard]] size_t total_active_bricks() const noexcept {
    size_t n = body_skin_sdf.brick_count() + face_head_hd_sdf.brick_count() +
               garment_sdf.brick_count() + scalp_cap_sdf.brick_count();
    for (const auto& g : hands_feet_hd_sdf) n += g.brick_count();
    return n;
  }

  [[nodiscard]] size_t total_active_voxels() const noexcept {
    size_t n = body_skin_sdf.active_voxel_count() + face_head_hd_sdf.active_voxel_count() +
               garment_sdf.active_voxel_count() + scalp_cap_sdf.active_voxel_count();
    for (const auto& g : hands_feet_hd_sdf) n += g.active_voxel_count();
    return n;
  }
};

/// Build configuration for lifting a full-fidelity `ProceduralSkeleton` into 4 C2 SDF layers.
struct ImplicitHeroBuildOptions {
  float body_voxel_mm = 1.6f;          // Full-body skin SDF pitch (mm)
  float face_voxel_mm = 0.55f;         // Dedicated ultra-HD cranial/facial SDF pitch (mm)
  float hands_feet_voxel_mm = 0.75f;   // Dedicated HD hands & feet SDF pitch (mm)
  float garment_voxel_mm = 0.85f;      // Separate garment shell SDF pitch (mm)
  float garment_shell_half_mm = 0.70f; // Half-thickness -> 1.40 mm finite garment shell (>= 0.8 mm)
  float scalp_cap_voxel_mm = 0.60f;    // Thin follicular scalp under-cap SDF pitch (mm)
  float scalp_cap_shell_half_mm = 0.26f;
  float narrow_band_voxels = 2.2f;     // Active brick padding around surface
  int bspline_prefilter_iters = 4;     // Separable cubic B-spline prefilter iterations
  bool build_face_hd = true;
  bool build_hands_feet_hd = true;
  bool build_garment_layer = true;
  bool build_scalp_cap_layer = true;
  bool subdivide_body_pn_4x = true;    // Temporary PN-triangle smoothing before lifting (0 tris kept!)
  bool smooth_garment_apex_spikes = true;
  bool extract_eyes = true;
  bool extract_hair_curves = true;
  float eye_pupil_radius_01 = 0.27f;
  std::array<float, 3> eye_iris_color_linear{0.16f, 0.42f, 0.68f};
};

/// Result of evaluating the multi-layer zero-triangle implicit hero SDF at world point `p`.
struct ImplicitHeroEvalResult {
  float distance = 1e6f;
  std::array<float, 3> grad{0.0f, 1.0f, 0.0f};
  float u_uv = 0.0f;
  float v_uv = 0.0f;
  float ao = 0.90f;
  uint8_t mat_id = 41u;
  uint8_t flags = 0u;
  ImplicitHeroLayerId layer = ImplicitHeroLayerId::None;
  float cut_blend = 0.0f;
  float cut_depth_m = 0.0f;
  float fluid_coverage = 0.0f;
  int32_t fluid_drop_index = -1;
};

/// Lifts a full-fidelity `ProceduralSkeleton` into 4 separate narrow-band C2 tricubic B-spline
/// SDF layers + exact analytical eyes + full-density hair capsule BVH, then permanently discards
/// 100% of triangles (`scene.triangle_count() == 0`).
[[nodiscard]] ImplicitHeroScene build_implicit_hero_scene(
    const bs::anatomy::ProceduralSkeleton& skel,
    const ImplicitHeroBuildOptions& opts = ImplicitHeroBuildOptions{});

/// Recomputes scene bounds and rebuilds the zero-triangle 8-bin SAH hair capsule BVH.
void finalize_implicit_hero_scene(ImplicitHeroScene& scene);

/// Evaluates the seamless multi-resolution skin SDF (`face_head_hd_sdf` + `hands_feet_hd_sdf`
/// + `body_skin_sdf`, plus optional CSG incisions) at point `p`.
[[nodiscard]] float eval_hero_skin_sdf(
    const ImplicitHeroScene& scene,
    const std::array<float, 3>& p,
    ImplicitHeroEvalResult* out_detail = nullptr,
    bool need_grad_and_attr = false) noexcept;

/// Evaluates the strictly SEPARATE finite-thickness garment SDF (`garment_sdf`) at point `p`.
[[nodiscard]] float eval_hero_garment_sdf(
    const ImplicitHeroScene& scene,
    const std::array<float, 3>& p,
    ImplicitHeroEvalResult* out_detail = nullptr,
    bool need_grad_and_attr = false) noexcept;

/// Evaluates the strictly SEPARATE thin follicular scalp under-cap SDF (`scalp_cap_sdf`).
[[nodiscard]] float eval_hero_scalp_cap_sdf(
    const ImplicitHeroScene& scene,
    const std::array<float, 3>& p,
    ImplicitHeroEvalResult* out_detail = nullptr,
    bool need_grad_and_attr = false) noexcept;

/// Evaluates the unified solid hero scene `min(d_skin, d_garment)` with SHARP material separation
/// (ZERO skin-cloth blending!) plus optional sessile biofluid droplets.
[[nodiscard]] float eval_hero_solid_sdf(
    const ImplicitHeroScene& scene,
    const std::array<float, 3>& p,
    ImplicitHeroEvalResult* out_detail = nullptr,
    bool need_grad_and_attr = false,
    bool include_fluids = true) noexcept;

}  // namespace bs::render
