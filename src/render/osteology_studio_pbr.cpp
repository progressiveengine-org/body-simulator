// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Thin public facade for the Studio PBR shader library.
 *
 * Modular implementation lives under `src/render/studio_pbr/`:
 *   - `shaders_main_pbr.cpp` + `glsl_pbr_*.inl` (shadow pass & 6-part Studio PBR fragment shader)
 *   - `shaders_post_sssss.cpp` (backdrop, cyclorama floor, SSAO+SSGI, SSSSS, translucent optics, bloom, AgX)
 *   - `shaders_xray.cpp` (Beer-Lambert radiographic X-ray mode)
 *   - `tissue_optical_profiles.cpp` (tissue optical profiles, cranial sutures, AgX CPU tone map, light presets)
 */
#include "render/osteology_studio_pbr.h"
#include "render/studio_pbr/studio_pbr_internal.h"

namespace bs::render {

StudioShaderSources studio_gles3_shaders() noexcept {
  return StudioShaderSources{
      .shadow_vs = detail::shadow_vs_source(),
      .shadow_fs = detail::shadow_fs_source(),
      .bone_vs = detail::bone_vs_source(),
      .bone_fs = detail::bone_fs_source(),
      .exterior_bone_fs = detail::exterior_bone_fs_source(),
      .quad_vs = detail::quad_vs_source(),
      .bg_fs = detail::bg_fs_source(),
      .floor_vs = detail::floor_vs_source(),
      .floor_fs = detail::floor_fs_source(),
      .ssao_fs = detail::ssao_fs_source(),
      .ssao_blur_fs = detail::ssao_blur_fs_source(),
      .bloom_extract_fs = detail::bloom_extract_fs_source(),
      .bloom_blur_fs = detail::bloom_blur_fs_source(),
      .post_fs = detail::post_fs_source(),
      .xray_acc_vs = detail::xray_acc_vs_source(),
      .xray_acc_fs = detail::xray_acc_fs_source(),
      .xray_post_fs = detail::xray_post_fs_source(),
      .sssss_fs = detail::sssss_fs_source(),
      .trans_fs = detail::trans_fs_source(),
  };
}

}  // namespace bs::render
