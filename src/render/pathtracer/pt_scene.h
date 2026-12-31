// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase RT1: Native C++26 Monte Carlo CPU Path Tracer (`bs_core`, zero external raytracing deps).
 *
 * Physically based offline photorealistic renderer complementing the live WebGL2/GLES studio pipeline:
 *   - 8-bin Surface Area Heuristic (SAH) flat BVH over the entire assembled adult anatomy & clothing
 *   - True 3D Random-Walk Volumetric Subsurface Scattering (wavelength-dependent R>G>B mean free path)
 *     for realistic translucent backlighting of ears, nostrils, lips, fingers & thin 90y skin folds
 *   - Exact Beer-Lambert epidermal/dermal chromophores + optional 1536px `ProceduralSkinMapPack` sampling
 *     (eyebrows, freckles, moles, vermilion lips, zonal pores/sebum & Wyatt elastic iris maps!)
 *   - Exact Snell dielectric cornea refraction (IOR 1.376), iris caustic transmission & wet tear meniscus
 *   - Multi-bounce Chiang/Marschner keratin hair scattering with true strand-to-strand self-shadowing
 *   - Estevez-Kulla (2017) Charlie microfiber cloth sheen + Oren-Nayar weave + leather/metal GGX BRDFs
 *   - 360-deg procedural photographic HDRI domes (Overcast, Golden Hour, Studio Loft, Forest, Urban)
 *   - Physical thin-lens camera (true geometric Bokeh / DoF) + albedo-demodulated 5-pass edge-stopping
 *     A-Trous wavelet denoiser (guided by Albedo, Normal & Depth AOVs) + AgX filmic tone mapping.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "anatomy/clothing_props_system.h"
#include "anatomy/face_head_system.h"
#include "anatomy/hair_system.h"
#include "anatomy/oral_tongue_system.h"
#include "anatomy/skeleton_mesh.h"
#include "physiology/skin_physiology.h"
#include "render/procedural_skin_maps.h"

namespace bs::render {

enum class PtHdriPreset : uint8_t {
  OvercastDaylight = 0u,   // Soft cloudy sky (7500K) + directional solar cloud-break + warm earth bounce
  GoldenHourOutdoor = 1u,  // Low 18-deg warm 3400K sun + cool azure zenith sky + warm ground bounce
  StudioSoftboxLoft = 2u,  // Large overhead/45-deg editorial softbox + north window fill + rim
  ForestCanopy = 3u,       // Dappled warm sunlight filtering through green forest canopy
  UrbanOvercast = 4u,      // Cool urban overcast rooftop sky + subtle concrete/glass bounce
  CourtyardAfternoon = 5u, // Late-afternoon 27-deg warm golden sun (upper-right) + pale blue sky fill (Lukas!)
  ClinicDaylight = 6u,     // Soft 6300K cool overcast daylight flooding from viewer-left clinic windows (Hannah!)
  SkateparkSunny = 7u,     // Warm afternoon German summer sun from viewer-left + clear azure sky & concrete bounce (Kira!)
  ApartmentDaylight = 8u,  // Crisp 5200K Scandinavian sunlight + 6800K north sky portal fill + warm oak bounce
};

enum class PtEnvPreset : uint8_t {
  None = 0u,            // Clean studio backdrop (HDRI sky + optional contact shadow floor)
  CourtyardLukas = 1u,  // Real 3D German Rathaus/school concrete courtyard, steps, birch trees & pedestrians
  ClinicHannah = 2u,    // Real 3D European clinic infirmary w/ giant left daylight windows, apothecary & trolley
  SkateparkKira = 3u,   // Real 3D sunlit German concrete skatepark ledge, coping, green trees & terracotta-roof village
  ApartmentHannah = 4u, // Real 3D Scandinavian daylight apartment & gymnastics studio (Hannah!)
};

struct PtCamera {
  std::array<float, 3> eye{0.0f, 1.56f, 0.85f};
  std::array<float, 3> target{0.0f, 1.56f, 0.0f};
  std::array<float, 3> up{0.0f, 1.0f, 0.0f};
  float fov_deg = 32.0f;
  float aperture_radius_m = 0.0035f; // 0 = pinhole; 0.003..0.014 m = photographic 50mm/85mm Bokeh!
  float focus_dist_m = 0.0f;         // <= 0 auto-focuses at |target - eye|
  float exposure_ev = 0.15f;
  float film_grain_01 = 0.0035f;
  float vignette_01 = 0.16f;
};

struct PtRenderOptions {
  int width = 768;
  int height = 768;
  int spp = 32;                      // Samples per pixel (24-64 spp clean with A-Trous denoiser!)
  int max_bounces = 6;               // Multi-bounce GI + cornea refraction + hair multiple scattering
  int num_threads = 0;               // 0 = auto hardware_concurrency
  bool enable_random_walk_sss = true;
  bool enable_denoiser = true;
  bool render_floor_plane = true;
  float floor_y_m = 0.0f;
  float light_yaw_deg = 28.0f;
  float age_years = 24.0f;
  PtHdriPreset hdri = PtHdriPreset::OvercastDaylight;
  PtEnvPreset env_preset = PtEnvPreset::None;
  uint32_t seed = 0xB5C26146u;

  // Live shader material uniform blocks matching the studio renderer
  bs::physiology::SkinShaderUniforms skin{};
  bs::anatomy::FaceEyeShaderUniforms face{};
  bs::anatomy::HairShaderUniforms hair{};
  bs::anatomy::ClothShaderUniforms cloth{};
  bs::anatomy::OralTongueShaderUniforms oral{};

  // Optional 1536px procedural facial chromophore/micro-relief & 512px optical eye map pack
  const ProceduralSkinMapPack* skin_maps = nullptr;
};

struct PtRenderStats {
  size_t triangles = 0u;
  size_t hair_segments = 0u;
  size_t bvh_nodes = 0u;
  uint64_t rays_traced = 0u;
  double build_ms = 0.0;
  double trace_ms = 0.0;
  double denoise_ms = 0.0;
  float mean_luminance = 0.0f;
  size_t non_finite_pixels = 0u;
};

struct PtTriangle {
  std::array<float, 3> p0{}, p1{}, p2{};
  std::array<float, 3> n0{}, n1{}, n2{};
  std::array<float, 3> fn{};      // Unit geometric face normal
  std::array<float, 3> f0{}, f1{}, f2{};  // Hair/muscle fiber tangent per vertex
  std::array<float, 2> uv0{}, uv1{}, uv2{};
  float ao0 = 0.9f, ao1 = 0.9f, ao2 = 0.9f;
  uint8_t mat_id = 0u;
};

struct PtHairSeg {
  std::array<float, 3> p0{}, p1{};
  float r0 = 0.000045f, r1 = 0.000030f;
  float ao0 = 0.65f, ao1 = 0.85f;
  uint8_t mat_id = 186u;
};

struct alignas(32) PtBvhNode {
  std::array<float, 3> bmin{1e30f, 1e30f, 1e30f};
  uint32_t left_first = 0u;  // Leaf: first prim index in `tri_indices`; Internal: left child index (right = left+1)
  std::array<float, 3> bmax{-1e30f, -1e30f, -1e30f};
  uint32_t tri_count = 0u;   // > 0 => leaf node; 0 => internal node
};

struct PtScene {
  std::vector<PtTriangle> tris;
  std::vector<PtHairSeg> hair_segs;
  std::vector<uint32_t> tri_indices;  // High bit `0x80000000u` flags index into `hair_segs`, else `tris`
  std::vector<PtBvhNode> nodes;
  std::array<float, 3> bmin{1e30f, 1e30f, 1e30f};
  std::array<float, 3> bmax{-1e30f, -1e30f, -1e30f};
  double bvh_build_ms = 0.0;
};

/// Parses a CLI HDRI environment slug (`overcast`, `golden`, `studio`, `loft`, `forest`, `urban`, `apartment`).
[[nodiscard]] bool parse_pt_hdri_preset(std::string_view slug, PtHdriPreset& out) noexcept;

/// Flattens a `ProceduralSkeleton` (skin, eyes, hair, clothing, props, organs) and builds an 8-bin SAH BVH.
[[nodiscard]] PtScene build_pathtracer_scene(const bs::anatomy::ProceduralSkeleton& skel);

/// Flattens `skel` plus an optional real 3D procedural photographic environment (`CourtyardLukas` / `ClinicHannah`).
[[nodiscard]] PtScene build_pathtracer_scene(
    const bs::anatomy::ProceduralSkeleton& skel,
    PtEnvPreset env_preset,
    float floor_y_m);

/// Builds a `PtScene` directly from pre-built `PtTriangle` geometry (for synthetic optical/SSS unit tests!).
[[nodiscard]] PtScene build_pathtracer_scene_from_triangles(std::vector<PtTriangle> tris);

/// Per-pixel linear HDR AOV record produced by CPU or GPU path integrators for shared A-Trous denoising & AgX.
struct PtAovPixel {
  std::array<float, 3> radiance{0.0f, 0.0f, 0.0f};
  std::array<float, 3> direct_spec{0.0f, 0.0f, 0.0f};
  std::array<float, 3> albedo{0.0f, 0.0f, 0.0f};
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};
  float depth = 0.0f;
  float hit_mask = 0.0f;
  float protect_spec = 0.0f;
  float detail_edge = 0.0f;
};

/// Shared 5-pass Edge-Stopping A-Trous Wavelet Denoiser, Optical Bloom, Acutance & Filmic AgX Tone Mapper.
/// Consumed by both the multi-threaded CPU integrator and the GLES 3.2 GPU Compute Path Tracer.
bool finalize_pathtraced_aovs(
    const std::vector<PtAovPixel>& aov_in,
    const PtCamera& cam,
    const PtRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    PtRenderStats* out_stats = nullptr);

/// Renders an RGBA8 sRGB photograph via multi-threaded Monte Carlo Path Tracing + A-Trous denoising.
bool render_pathtraced_frame(
    const PtScene& scene,
    const PtCamera& cam,
    const PtRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    PtRenderStats* out_stats = nullptr);

}  // namespace bs::render
