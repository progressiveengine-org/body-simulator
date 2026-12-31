// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Photorealistic Osteology Studio PBR Material System, AgX Tone Mapping & Shared Shader Library
 * (`bs_render`, C++26).
 *
 * Serves as the single source of truth shared between:
 *   1. Native C++26 desktop / headless 4K-8K studio renderer (`bs_studio_render`, EGL + GLES 3.2 /
 *      Progressive Engine `pngwrite`), and
 *   2. WebGL2 interactive clinical osteology viewer (`tools/osteology_viewer/index.html`).
 *
 * Calibrated physical optical properties:
 *   - Adult cortical bone: linear ivory albedo, periosteal micro-roughness, warm subsurface
 *     scattering (SSS) + Meindl & Lovejoy (1985, PMID:4073235) age-dependent cranial suture synostosis.
 *   - Permanent dental enamel: hydroxyapatite IOR = 1.62 (F0 = 0.056), dual-lobe clearcoat,
 *     warm translucent dentin gradient toward CEJ & root cementum (`DentalDentin`, 1750 HU).
 *   - Synovial hyaline articular cartilage (`ArticularCartilage`): pearlescent wet clearcoat,
 *     age yellowing, and osteoarthritic fibrillation / subchondral eburnation.
 *   - Single-gamma Blender 4 / Wrensch AgX filmic tone mapping (zero chalky highlight clipping).
 */
#pragma once

#include <array>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"

namespace bs::render {

enum class StudioLightPreset : uint8_t {
  PhotoStudio = 0u,       // Neutral-warm macro softbox cyclorama (default)
  MuseumWarm = 1u,        // Warm chiaroscuro museum velvet
  SurgicalOR = 2u,        // Crisp 6200K overhead surgical scialytic ring
  LabBright = 3u,         // High-key white medical publication cyclorama
  OvercastDaylight = 4u,  // Stage 4.28 Natural 6000K north-window overcast daylight + earthen bounce
  GoldenHour = 5u,        // Stage 4.28 Low 3800K warm golden-hour sun + cool azure zenith fill
  IndustrialLoft = 6u,    // Stage 4.28 Baunatal Union workshop clerestory skylight + tungsten practical fill
};

enum class StudioQualityTier : uint8_t {
  Ultra = 0u,     // 2048px 16-tap PCF shadows + dual-scale SSAO + optical bloom + AgX + FXAA
  Balanced = 1u,  // 1024px 16-tap PCF shadows + dual-scale SSAO + AgX + FXAA
  Fast = 2u,      // Direct single-pass GGX PBR + Studio IBL + AgX (low-end iGPU / laptops)
};

struct TissueOpticalProfile {
  const char* name = "cortical_bone";
  std::array<float, 3> albedo_linear{0.72f, 0.64f, 0.50f};
  std::array<float, 3> sss_tint{0.96f, 0.48f, 0.22f};
  float roughness = 0.36f;
  float ior = 1.52f;
  float f0 = 0.042f;
  float clearcoat = 0.24f;
  float coat_roughness = 0.18f;
  float sss_strength = 0.40f;
  float hounsfield_units = 1350.0f;
};

struct StudioLightingConfig {
  StudioLightPreset preset = StudioLightPreset::PhotoStudio;
  StudioQualityTier quality = StudioQualityTier::Ultra;
  float light_yaw_deg = 0.0f;
  float exposure = 1.08f;
  float ssao_strength = 1.05f;
  float bloom_strength = 0.22f;
  float relief_strength = 1.0f;
  bool show_studio_floor = true;
  bool show_metric_grid = true;
};

/// Returns the physically calibrated optical profile for any of the 19 biological tissue materials.
[[nodiscard]] TissueOpticalProfile tissue_optical_profile(anatomy::BoneMaterialKind kind) noexcept;

/// Computes Fresnel reflectance at normal incidence F0 = ((ior - 1) / (ior + 1))^2.
[[nodiscard]] float fresnel_f0_from_ior(float ior) noexcept;

/// Computes Meindl & Lovejoy (1985, PMID:4073235) adult cranial vault suture visibility [0..1]
/// (1.0 = sharp open serrate sutures in young adults 18-28y -> ~0.12 obliterated synostosis at 90-95y).
[[nodiscard]] float cranial_suture_visibility_for_age(double age_years) noexcept;

/// Single-gamma Blender 4 / Wrensch AgX filmic tone mapper (linear HDR -> display-ready sRGB [0..1]).
[[nodiscard]] std::array<float, 3> agx_tonemap_srgb(std::array<float, 3> linear_hdr) noexcept;

/// Computes normalized studio key softbox light direction from preset & user azimuth angle.
[[nodiscard]] std::array<float, 3> studio_key_light_dir(
    StudioLightPreset preset, float light_yaw_deg) noexcept;

/// Shared GLSL ES 3.00 / OpenGL ES 3.2 shader sources for the native 4-pass studio renderer.
struct StudioShaderSources {
  const char* shadow_vs = nullptr;
  const char* shadow_fs = nullptr;
  const char* bone_vs = nullptr;
  const char* bone_fs = nullptr;
  const char* exterior_bone_fs = nullptr;
  const char* quad_vs = nullptr;
  const char* bg_fs = nullptr;
  const char* floor_vs = nullptr;
  const char* floor_fs = nullptr;
  const char* ssao_fs = nullptr;
  const char* ssao_blur_fs = nullptr;
  const char* bloom_extract_fs = nullptr;
  const char* bloom_blur_fs = nullptr;
  const char* post_fs = nullptr;
  const char* xray_acc_vs = nullptr;
  const char* xray_acc_fs = nullptr;
  const char* xray_post_fs = nullptr;
  const char* sssss_fs = nullptr;
  const char* trans_fs = nullptr;
};

[[nodiscard]] StudioShaderSources studio_gles3_shaders() noexcept;

}  // namespace bs::render
