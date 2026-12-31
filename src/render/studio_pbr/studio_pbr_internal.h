// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Internal shader-source accessors shared across the modular `src/render/studio_pbr/`
 * translation units and exposed through `bs::render::studio_gles3_shaders()`.
 */
#pragma once

namespace bs::render::detail {

[[nodiscard]] const char* shadow_vs_source() noexcept;
[[nodiscard]] const char* shadow_fs_source() noexcept;
[[nodiscard]] const char* bone_vs_source() noexcept;
[[nodiscard]] const char* bone_fs_source() noexcept;
[[nodiscard]] const char* exterior_bone_fs_source() noexcept;

[[nodiscard]] const char* quad_vs_source() noexcept;
[[nodiscard]] const char* bg_fs_source() noexcept;
[[nodiscard]] const char* floor_vs_source() noexcept;
[[nodiscard]] const char* floor_fs_source() noexcept;
[[nodiscard]] const char* ssao_fs_source() noexcept;
[[nodiscard]] const char* ssao_blur_fs_source() noexcept;
[[nodiscard]] const char* bloom_extract_fs_source() noexcept;
[[nodiscard]] const char* bloom_blur_fs_source() noexcept;
[[nodiscard]] const char* post_fs_source() noexcept;
[[nodiscard]] const char* sssss_fs_source() noexcept;
[[nodiscard]] const char* trans_fs_source() noexcept;

[[nodiscard]] const char* xray_acc_vs_source() noexcept;
[[nodiscard]] const char* xray_acc_fs_source() noexcept;
[[nodiscard]] const char* xray_post_fs_source() noexcept;

}  // namespace bs::render::detail
