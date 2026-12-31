// SPDX-License-Identifier: AGPL-3.0-only
/**
 * 100% Zero-Triangle Multi-Bounce Monte Carlo Photorealistic Hero Human Path Tracer.
 *
 * Traces ZERO triangles (`stats.triangles_traced == 0 && stats.triangle_count == 0`):
 *   - Exact over-relaxed sphere tracing + 6-step bisection (< 1e-5 m) against 4 independent
 *     C2 tricubic B-spline SDF layers (`body_skin_sdf`, `face_head_hd_sdf`,
 *     `hands_feet_hd_sdf`, and strictly separate `garment_sdf` -- ZERO skin-cloth blending!)
 *   - Exact analytical Gullstrand cornea refraction (IOR 1.376), braided iris stroma, sclera
 *     & medial caruncle (`ImplicitHeroEye`, 0 triangles)
 *   - Exact Woop/Phantom tapered cylindrical hair BVH traversal + Chiang/Marschner R/TT/TRT
 *     + Zinke dual-scattering + translucent blonde hair shadows (`ImplicitHeroHairBvh`, 0 tris)
 *   - Pure SDF-accelerated 3D Random-Walk Volumetric Subsurface Scattering (`0` triangles!)
 *   - Full `ProceduralSkinMapPack` 8K/2K skin pore, Langer relief, freckle, vermilion lip &
 *     optical eye map evaluation + Charlie microfiber swimsuit weave
 *   - Shared 5-pass Albedo-Demodulated Edge-Stopping A-Trous Wavelet Denoiser & Filmic AgX
 *     via `finalize_pathtraced_aovs`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "render/implicit_hero_layers.h"
#include "render/pathtracer/pt_scene.h"

namespace bs::render {

/// Rendering, lighting, material, and post-processing controls for the zero-triangle hero path tracer.
struct ImplicitHeroRenderOptions {
  int width = 480;
  int height = 600;
  int spp = 16;
  int max_bounces = 5;
  int num_threads = 0;                 // 0 = auto hardware_concurrency
  int max_sphere_steps = 160;
  float over_relaxation = 1.42f;
  int bisection_steps = 6;
  float hit_epsilon = 6.0e-5f;         // 0.06 mm hit threshold -> < 1e-5 m after bisection
  float max_distance = 16.0f;

  bool enable_random_walk_sss = true;
  bool enable_denoiser = true;
  bool render_floor_plane = true;
  float floor_y_m = 0.0f;
  float light_yaw_deg = 28.0f;
  float age_years = 26.0f;
  PtHdriPreset hdri = PtHdriPreset::ClinicDaylight;
  uint32_t seed = 0x5A301F73u;

  // Clean neutral studio cyclorama backdrop for primary miss rays & floor contact catcher
  bool use_studio_cyclorama = true;
  std::array<float, 3> studio_wall_top_linear{0.68f, 0.70f, 0.73f};
  std::array<float, 3> studio_wall_bot_linear{0.48f, 0.50f, 0.53f};
  std::array<float, 3> studio_floor_linear{0.42f, 0.43f, 0.45f};

  // Live biophysical shader uniform blocks matching `bs_studio_render` & `pt_materials.cpp`
  bs::physiology::SkinShaderUniforms skin{};
  bs::anatomy::FaceEyeShaderUniforms face{};
  bs::anatomy::HairShaderUniforms hair{};
  bs::anatomy::ClothShaderUniforms cloth{};
  bs::anatomy::OralTongueShaderUniforms oral{};

  // Optional procedural 1536px/2048px facial chromophore, micro-relief & optical eye map pack
  const ProceduralSkinMapPack* skin_maps = nullptr;
};

/// Strict zero-triangle verification and performance telemetry returned by `render_implicit_hero_pathtraced`.
struct ImplicitHeroRenderStats {
  size_t triangle_count = 0u;          // Hard invariant: ALWAYS 0
  uint64_t triangles_traced = 0u;      // Hard invariant: ALWAYS 0
  size_t body_skin_bricks = 0u;
  size_t face_hd_bricks = 0u;
  size_t hands_feet_hd_bricks = 0u;
  size_t garment_bricks = 0u;
  size_t total_active_bricks = 0u;
  size_t total_active_voxels = 0u;
  size_t hair_segments = 0u;
  size_t eyes_count = 0u;
  uint64_t primary_rays = 0u;
  uint64_t total_rays = 0u;
  uint64_t total_sdf_evals = 0u;
  double build_ms = 0.0;
  double trace_ms = 0.0;
  double denoise_ms = 0.0;
  float mean_luminance = 0.0f;
  size_t lit_foreground_pixels = 0u;
  size_t skin_pixels = 0u;
  size_t garment_pixels = 0u;
  size_t hair_pixels = 0u;
  size_t eye_pixels = 0u;
  size_t non_finite_pixels = 0u;
};

/// Renders an RGBA8 sRGB photograph (`width * height * 4` bytes, top-down) via 100% zero-triangle
/// multi-bounce Monte Carlo path tracing, SDF volumetric SSS, A-Trous denoising, and Filmic AgX.
bool render_implicit_hero_pathtraced(
    const ImplicitHeroScene& scene,
    const PtCamera& cam,
    const ImplicitHeroRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    ImplicitHeroRenderStats* out_stats = nullptr);

/// Zero-dependency lossless RGBA8 PNG writer for top-down sRGB images.
bool write_implicit_hero_png(
    const std::string& path,
    int width,
    int height,
    const std::vector<uint8_t>& rgba);

}  // namespace bs::render
