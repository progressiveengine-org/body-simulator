// SPDX-License-Identifier: AGPL-3.0-only
/**
 * True 100% Zero-Triangle (Triangle-Free) Implicit SDF Graphics Rendering Engine (`bs_render`).
 *
 * Eliminates polygonal silhouette faceting, shadow-terminator artifacts, and triangle
 * self-folding/creasing during extreme anatomical poses (such as a 180-deg standing
 * vertical split) by tracing ZERO triangles (`triangles_traced == 0 && triangle_count == 0`):
 *
 *   - Path A (`build_implicit_scene_analytic`):
 *     Pure analytic C2 smooth-min (`smin_cubic`) articulated human body built directly from
 *     mathematical primitives (Sphere, Capsule, RoundedCone, Ellipsoid, Torus, SuperEllipsoid)
 *     with pose-adaptive joint blend radii and C2 smooth material blending.
 *
 *   - Path B (`build_implicit_scene_from_skeleton`):
 *     Lifts a posed `ProceduralSkeleton` into a Sparse Narrow-Band C2 Tricubic B-Spline
 *     Signed Distance Field (`11x11x11` self-contained bricks, cubic B-spline prefiltered to
 *     sub-millimeter accuracy, optional cranial/facial focus grid, optional mean-curvature
 *     implicit smoothing across crease zones), then discards ALL triangles permanently.
 *
 *   - First-Class Analytic Specialized Primitives (0 triangles):
 *     * `ImplicitEye`: Exact cornea sphere (IOR 1.376) + inner iris/sclera + Snell refraction
 *     * `ImplicitHairSegment`: Zero-triangle capsule AABB BVH + Marschner R/TT/TRT shading
 *     * `ImplicitFluidDrop`, `ImplicitFluidPuddle`, `ImplicitFluidFilament`: Smooth-min
 *       biofluid domes/puddles/catenary filaments with Fresnel, Beer-Lambert, wet-skin
 *       darkening, and analytic caustic crescent focusing
 *     * `ImplicitCsgCut`: Smooth CSG subtraction (`smax_cubic`) carving beveled soft-tissue
 *       incisions exposing dermis, lobular adipose, and crimson skeletal muscle strata.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "render/biofluid_optics.h"

namespace bs::render {

constexpr uint32_t kImplicitRigJointCount = 20u;
constexpr int kImplicitBrickInterior = 8;
constexpr int kImplicitBrickPadded = 11;  // [-1 .. +9] self-contained C2 cubic B-spline stencil
constexpr int kImplicitBrickVoxels = kImplicitBrickPadded * kImplicitBrickPadded * kImplicitBrickPadded;  // 1331
constexpr int kImplicitBrickMatVoxels = kImplicitBrickInterior * kImplicitBrickInterior * kImplicitBrickInterior;  // 512

/// Analytic signed-distance primitive type (zero triangles).
enum class ImplicitPrimitiveKind : uint32_t {
  Sphere = 0u,
  Capsule = 1u,
  RoundedCone = 2u,
  Ellipsoid = 3u,
  Torus = 4u,
  SuperEllipsoid = 5u,
};

/// Smooth CSG combination operator for analytic primitives.
enum class ImplicitBlendOp : uint32_t {
  SmoothUnion = 0u,      // C2 cubic polynomial smooth-min (`smin_cubic`)
  SmoothSubtract = 1u,   // C2 cubic polynomial smooth-max subtraction (`smax_cubic(a, -b, k)`)
  SmoothIntersect = 2u,  // C2 cubic polynomial smooth-max intersection (`smax_cubic(a, b, k)`)
  SharpUnion = 3u,       // Exact min(a, b)
};

/// Single analytic SDF primitive with smoothly blended material attributes.
struct ImplicitPrimitive {
  ImplicitPrimitiveKind kind = ImplicitPrimitiveKind::Capsule;
  ImplicitBlendOp blend_op = ImplicitBlendOp::SmoothUnion;
  std::array<float, 3> p0{0.0f, 0.0f, 0.0f};      // Center (Sphere/Ellipsoid/Torus/Super) or start (Capsule/Cone)
  std::array<float, 3> p1{0.0f, 0.1f, 0.0f};      // End (Capsule/Cone) or semi-axes (Ellipsoid/Super)
  std::array<float, 3> axis_x{1.0f, 0.0f, 0.0f};  // Local orthonormal X axis
  std::array<float, 3> axis_y{0.0f, 1.0f, 0.0f};  // Local orthonormal Y axis (torus axis / ellipsoid up)
  std::array<float, 3> axis_z{0.0f, 0.0f, 1.0f};  // Local orthonormal Z axis
  float r0 = 0.05f;                               // Radius / start radius / torus major radius
  float r1 = 0.05f;                               // End radius / torus minor radius
  float e1 = 1.0f;                                // SuperEllipsoid vertical exponent (1.0 = ellipsoid)
  float e2 = 1.0f;                                // SuperEllipsoid horizontal exponent (1.0 = ellipsoid)
  float blend_k = 0.025f;                         // C2 smooth-min / smooth-max blend radius (m)

  // Material properties blended smoothly via smin blend weight `h`
  std::array<float, 3> albedo_linear{0.62f, 0.43f, 0.35f};
  float roughness = 0.46f;
  float sss_strength = 1.0f;
  float clearcoat = 0.12f;
  float metallic = 0.0f;
  uint32_t mat_id = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HumanSkin);

  // Conservative world-space AABB expanded by blend_k for fast culling
  std::array<float, 3> bmin{-0.1f, -0.1f, -0.1f};
  std::array<float, 3> bmax{0.1f, 0.1f, 0.1f};
};

/// Exact mathematical eyeball: outer refractive cornea sphere + sclera/iris + pupil.
struct ImplicitEye {
  std::array<float, 3> center{0.0f, 0.0f, 0.0f};
  std::array<float, 3> gaze_dir{0.0f, 0.0f, 1.0f};
  std::array<float, 3> up_dir{0.0f, 1.0f, 0.0f};
  float sclera_radius = 0.0120f;
  float cornea_radius = 0.0078f;
  float cornea_offset = 0.0052f;
  float cornea_ior = 1.376f;
  float iris_radius = 0.0058f;
  float pupil_radius = 0.0020f;
  std::array<float, 3> iris_color_linear{0.16f, 0.42f, 0.68f};
  std::array<float, 3> sclera_color_linear{0.84f, 0.83f, 0.81f};
};

/// Zero-triangle tapered capsule/tube hair segment (accelerated by a capsule AABB BVH).
struct ImplicitHairSegment {
  std::array<float, 3> p0{0.0f, 0.0f, 0.0f};
  std::array<float, 3> p1{0.0f, 0.02f, 0.0f};
  float r0 = 0.0005f;
  float r1 = 0.0004f;
  float ao0 = 0.65f;
  float ao1 = 0.85f;
  std::array<float, 3> albedo_linear{0.24f, 0.15f, 0.08f};
  float roughness = 0.28f;
  uint32_t mat_id = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HairStrand);
};

/// Flat AABB BVH node for zero-triangle hair capsules ONLY (no triangles ever indexed!).
struct alignas(32) ImplicitCapsuleBvhNode {
  std::array<float, 3> bmin{1e30f, 1e30f, 1e30f};
  uint32_t left_first = 0u;
  std::array<float, 3> bmax{-1e30f, -1e30f, -1e30f};
  uint32_t count = 0u;  // > 0 => leaf over `hair_indices`, 0 => internal (`left_first`, `left_first + 1`)
};

/// Analytic sessile biofluid droplet pinned to skin with contact angle & caustic crescent focusing.
struct ImplicitFluidDrop {
  std::array<float, 3> center{0.0f, 0.0f, 0.0f};
  std::array<float, 3> surface_normal{0.0f, 1.0f, 0.0f};
  float radius = 0.005f;           // Footprint radius (m)
  float height = 0.0f;             // Apex height (m); <= 0 derives from contact_angle_deg
  float contact_angle_deg = 72.0f; // Wetting contact angle in [20..145] deg
  float blend_k = 0.0012f;         // Smooth meniscus blend radius (m)
  BioFluidOpticalKind fluid_kind = BioFluidOpticalKind::Water;
  float clinical_mod_01 = 0.0f;
};

/// Analytic floor or surface biofluid puddle (smooth flat-topped disc/ellipsoid, zero triangles).
struct ImplicitFluidPuddle {
  std::array<float, 3> center{0.0f, 0.0f, 0.0f};
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};
  float radius_x = 0.12f;
  float radius_z = 0.10f;
  float thickness = 0.0025f;
  float blend_k = 0.003f;
  BioFluidOpticalKind fluid_kind = BioFluidOpticalKind::Water;
  float clinical_mod_01 = 0.0f;
};

/// Analytic viscoelastic catenary biofluid filament connecting two points (zero triangles).
struct ImplicitFluidFilament {
  std::array<float, 3> p0{0.0f, 0.0f, 0.0f};
  std::array<float, 3> p1{0.05f, 0.0f, 0.0f};
  float r_ends = 0.0025f;
  float r_mid = 0.0010f;           // Viscoelastic waist thinning at midpoint
  float sag = 0.006f;              // Gravity catenary sag along -Y (m)
  float blend_k = 0.002f;
  BioFluidOpticalKind fluid_kind = BioFluidOpticalKind::Saliva;
  float clinical_mod_01 = 0.0f;
};

/// Analytic CSG soft-tissue incision carved via smooth-max subtraction (`smax_cubic`), zero triangles.
struct ImplicitCsgCut {
  std::array<float, 3> p0{0.0f, 0.0f, 0.0f};
  std::array<float, 3> p1{0.04f, 0.0f, 0.0f};
  std::array<float, 3> depth_dir{0.0f, 0.0f, -1.0f};  // Unit inward direction into body tissue
  float half_width = 0.0045f;                          // Half-width at midpoint of cut (m)
  float depth = 0.011f;                                // Peak depth of incision (m)
  float bevel_k = 0.0024f;                             // C2 smooth bevel lip radius (m)
  float bleeding_01 = 0.35f;                           // Wet blood sheen & capillary pool in deep floor [0..1]
};

/// Self-contained 11x11x11 C2 tricubic B-spline SDF brick + 8x8x8 packed material brick.
struct ImplicitSdfBrick {
  std::array<float, kImplicitBrickVoxels> coeffs{};      // Prefiltered cubic B-spline SDF control values
  std::array<uint32_t, kImplicitBrickMatVoxels> rgba8{}; // Packed R8|G8|B8|MatId8 per interior voxel
};

/// Sparse Narrow-Band C2 Tricubic B-Spline Implicit Field (stores ZERO triangles!).
struct ImplicitSparseSdfGrid {
  std::array<float, 3> origin{0.0f, 0.0f, 0.0f};
  float voxel_size = 0.008f;
  int nbx = 0;  // Number of 8-voxel bricks along X, Y, Z
  int nby = 0;
  int nbz = 0;
  std::vector<int32_t> brick_indices;       // nbx * nby * nbz; -1 = empty brick, >= 0 = index into `bricks`
  std::vector<float> coarse_corner_sdf;     // (nbx+1) * (nby+1) * (nbz+1) signed distance for fast empty-space skip
  std::vector<ImplicitSdfBrick> bricks;     // Active narrow-band bricks only

  [[nodiscard]] bool valid() const noexcept {
    return voxel_size > 0.0f && nbx > 0 && nby > 0 && nbz > 0 && !bricks.empty();
  }
  [[nodiscard]] std::array<float, 3> bmin() const noexcept { return origin; }
  [[nodiscard]] std::array<float, 3> bmax() const noexcept {
    const float bs = voxel_size * static_cast<float>(kImplicitBrickInterior);
    return {origin[0] + static_cast<float>(nbx) * bs,
            origin[1] + static_cast<float>(nby) * bs,
            origin[2] + static_cast<float>(nbz) * bs};
  }
};

/// Unified 100% Triangle-Free Implicit Scene (Path A analytic + Path B sparse C2 B-spline + specialized).
struct ImplicitScene {
  std::vector<ImplicitPrimitive> primitives;
  ImplicitSparseSdfGrid body_volume;
  ImplicitSparseSdfGrid focus_volume;  // Optional finer cranial/facial narrow-band C2 B-spline volume
  std::vector<ImplicitEye> eyes;
  std::vector<ImplicitHairSegment> hair_segments;
  std::vector<uint32_t> hair_indices;
  std::vector<ImplicitCapsuleBvhNode> hair_bvh;
  std::vector<ImplicitFluidDrop> fluid_drops;
  std::vector<ImplicitFluidPuddle> fluid_puddles;
  std::vector<ImplicitFluidFilament> fluid_filaments;
  std::vector<ImplicitCsgCut> csg_cuts;

  std::array<float, 3> bmin{-0.5f, 0.0f, -0.5f};
  std::array<float, 3> bmax{0.5f, 1.8f, 0.5f};
  double build_ms = 0.0;

  // Hard invariant: triangle_count is ALWAYS literally 0!
  [[nodiscard]] size_t triangle_count() const noexcept { return 0u; }
};

/// Standalone articulated pose specification for Path A (`build_implicit_scene_analytic`).
struct AnalyticHumanPose {
  float height_m = 1.68f;
  bool female = true;
  std::array<float, 3> root_pos{0.0f, 0.90f, 0.0f};
  std::array<float, 3> root_rot_deg{0.0f, 0.0f, 0.0f};
  std::array<std::array<float, 3>, kImplicitRigJointCount> joint_euler_deg{};
  std::array<float, 3> skin_albedo_linear{0.64f, 0.44f, 0.35f};
  std::array<float, 3> garment_albedo_linear{0.11f, 0.16f, 0.28f};
  std::array<float, 3> hair_albedo_linear{0.34f, 0.22f, 0.11f};
  bool include_eyes = true;
  bool include_swimsuit = true;
  bool include_hair = false;
  bool ground_to_floor = true;
  float floor_y_m = 0.0f;
};

/// Configuration for Path B sparse narrow-band C2 tricubic B-spline lifting.
struct ImplicitVolumeBuildOptions {
  float voxel_size_m = 0.008f;                // Base narrow-band voxel size (m)
  float narrow_band_voxels = 4.0f;            // Half-width of active narrow band in voxels
  int curvature_smooth_iters = 2;             // Mean-curvature implicit smoothing passes on crease zones
  float curvature_smooth_dt = 0.10f;          // Explicit flow timestep (<= 0.14 for 3D stability)
  float curvature_crease_threshold = 6.0f;    // Mean curvature (1/m) above which smoothing activates
  int bspline_prefilter_iters = 4;            // Cubic B-spline prefilter iterations for sub-mm accuracy
  bool build_cranial_focus_grid = false;      // Optional finer focus grid around head/face
  float focus_voxel_size_m = 0.003f;
  bool extract_hair_curves = true;            // Preserve zero-triangle HairCurveSeg in capsule BVH
  bool extract_analytic_eyes = true;          // Convert ScleraCornea/Iris meshes into exact ImplicitEye
};

/// Camera for the zero-triangle implicit renderer.
struct ImplicitCamera {
  std::array<float, 3> eye{0.0f, 0.95f, 2.35f};
  std::array<float, 3> target{0.0f, 0.90f, 0.0f};
  std::array<float, 3> up{0.0f, 1.0f, 0.0f};
  float fov_deg = 38.0f;
  float exposure_ev = 0.15f;
};

/// Rendering quality & lighting controls shared between CPU and GPU compute backends.
struct ImplicitRenderOptions {
  int width = 512;
  int height = 512;
  int spp = 1;                       // 1 (fast), 2, or 4 (deterministic RGSS supersampling)
  int max_steps = 160;               // Max sphere-tracing steps per primary ray
  float over_relaxation = 1.45f;     // Keinert over-relaxed sphere-tracing omega in [1.0..1.6]
  int bisection_steps = 5;           // Root refinement steps after sign crossing (< 1e-5 m)
  float hit_epsilon = 1.5e-4f;
  float max_distance = 12.0f;
  bool render_floor_plane = true;
  float floor_y_m = 0.0f;
  bool enable_soft_shadows = true;
  bool enable_ao = true;
  bool enable_sss = true;
  bool enable_micro_pores = true;
  float pore_strength = 0.085f;
  float soft_shadow_k = 14.0f;       // Penumbra sharpness parameter
  float light_yaw_deg = 28.0f;
  std::array<float, 3> bg_top_linear{0.18f, 0.21f, 0.26f};
  std::array<float, 3> bg_bottom_linear{0.08f, 0.09f, 0.11f};
  std::array<float, 3> floor_albedo_linear{0.24f, 0.24f, 0.25f};
};

/// Telemetry & strict zero-triangle verification stats returned by CPU and GPU renderers.
struct ImplicitRenderStats {
  size_t triangle_count = 0u;        // Guaranteed ALWAYS 0
  uint64_t triangles_traced = 0u;    // Guaranteed ALWAYS 0
  size_t analytic_primitives = 0u;
  size_t active_sdf_bricks = 0u;
  size_t hair_segments = 0u;
  size_t fluid_primitives = 0u;
  size_t csg_cuts = 0u;
  uint64_t primary_rays = 0u;
  uint64_t total_sdf_evals = 0u;
  double build_ms = 0.0;
  double render_ms = 0.0;
  float mean_luminance = 0.0f;
  size_t lit_foreground_pixels = 0u;
  size_t non_finite_pixels = 0u;
  bool used_gpu = false;
  std::string backend_name;
};

/// Result of a point SDF evaluation (used in tests, normal/curvature audits, and shading).
struct ImplicitSdfSample {
  float distance = 1e6f;
  std::array<float, 3> albedo_linear{0.62f, 0.43f, 0.35f};
  float roughness = 0.46f;
  float sss_strength = 1.0f;
  float clearcoat = 0.12f;
  float metallic = 0.0f;
  uint32_t mat_id = static_cast<uint32_t>(bs::anatomy::BoneMaterialKind::HumanSkin);
  float fluid_coverage = 0.0f;
  int32_t fluid_drop_index = -1;
  float cut_depth_m = 0.0f;
  float cut_blend = 0.0f;
};

// ---------------------------------------------------------------------------
// Core Math Helpers (C2 Smooth-Min / Smooth-Max)
// ---------------------------------------------------------------------------

/// C2-continuous cubic polynomial smooth minimum; `out_h` in [0, 1] blends `a` (0) -> `b` (1).
void smin_cubic(float a, float b, float k, float& out_d, float& out_h) noexcept;

/// C2-continuous cubic polynomial smooth maximum (dual of `smin_cubic`, for CSG subtraction).
void smax_cubic(float a, float b, float k, float& out_d, float& out_h) noexcept;

// ---------------------------------------------------------------------------
// Scene Builders (Both produce 100% ZERO-TRIANGLE ImplicitScenes!)
// ---------------------------------------------------------------------------

/// Returns calibrated anatomical pose presets ("standing", "vertical_split", "squat", "overhead_reach").
[[nodiscard]] AnalyticHumanPose make_analytic_pose_preset(
    std::string_view preset_name,
    bool female = true,
    float height_m = 1.68f) noexcept;

/// Path A: Builds a pure analytic C2 smooth-min articulated human SDF scene (ZERO triangles!).
[[nodiscard]] ImplicitScene build_implicit_scene_analytic(const AnalyticHumanPose& pose);

/// Path A overload: Builds an analytic C2 human scene aligned to a `ProceduralSkeleton`'s landmarks.
[[nodiscard]] ImplicitScene build_implicit_scene_analytic(
    const bs::anatomy::ProceduralSkeleton& skel,
    const AnalyticHumanPose& pose_override = AnalyticHumanPose{});

/// Path B: Lifts a posed `ProceduralSkeleton` into a Sparse Narrow-Band C2 Tricubic B-Spline
/// SDF volume (+ analytic eyes & zero-triangle hair capsule BVH), then discards ALL triangles!
[[nodiscard]] ImplicitScene build_implicit_scene_from_skeleton(
    const bs::anatomy::ProceduralSkeleton& skel,
    const ImplicitVolumeBuildOptions& opts = ImplicitVolumeBuildOptions{});

/// Recomputes primitive/scene conservative AABBs and rebuilds the zero-triangle hair capsule BVH.
/// Call after manually appending primitives, fluid drops/puddles/filaments, eyes, hair, or CSG cuts!
void finalize_implicit_scene(ImplicitScene& scene);

// ---------------------------------------------------------------------------
// Direct Implicit Field Evaluation & Diagnostics (Zero Triangles)
// ---------------------------------------------------------------------------

/// Evaluates the unified zero-triangle scene SDF and smoothly blended material at point `p`.
[[nodiscard]] ImplicitSdfSample evaluate_implicit_scene(
    const ImplicitScene& scene,
    const std::array<float, 3>& p) noexcept;

/// Evaluates the exact 4-tap tetrahedron C2 gradient unit normal of the implicit scene at `p`.
[[nodiscard]] std::array<float, 3> evaluate_implicit_normal(
    const ImplicitScene& scene,
    const std::array<float, 3>& p,
    float eps = 2.5e-4f) noexcept;

// ---------------------------------------------------------------------------
// Multi-Threaded CPU Zero-Triangle Sphere-Tracing Renderer & Lossless PNG Writer
// ---------------------------------------------------------------------------

/// Renders an sRGB RGB8 image (`width * height * 3` bytes) using multi-threaded CPU sphere tracing.
bool render_implicit_cpu(
    const ImplicitScene& scene,
    const ImplicitCamera& cam,
    const ImplicitRenderOptions& opt,
    std::vector<uint8_t>& out_rgb,
    ImplicitRenderStats* out_stats = nullptr);

/// Renders an sRGB RGBA8 image (`width * height * 4` bytes) using multi-threaded CPU sphere tracing.
bool render_implicit_cpu_rgba(
    const ImplicitScene& scene,
    const ImplicitCamera& cam,
    const ImplicitRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    ImplicitRenderStats* out_stats = nullptr);

/// Zero-dependency lossless PNG writer (RGB8 or RGBA8, `channels` = 3 or 4).
bool write_implicit_png(
    const std::string& path,
    int width,
    int height,
    int channels,
    const std::vector<uint8_t>& pixels);

}  // namespace bs::render
