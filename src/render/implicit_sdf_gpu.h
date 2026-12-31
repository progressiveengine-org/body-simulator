// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Intel Iris Xe / OpenGL ES 3.2 Hardware GPU Compute Zero-Triangle SDF Renderer (`bs_render`).
 *
 * Traces ZERO triangles (`triangles_traced == 0 && triangle_count == 0`):
 * uploads analytic C2 smooth-min SDF primitives, sparse narrow-band C2 tricubic B-spline
 * SDF bricks, analytic eyes, zero-triangle capsule-BVH hair curves, sessile biofluid drops,
 * puddles, catenary filaments, and smooth CSG incisions to headless EGL 1.5 + GLES 3.2
 * Compute Shaders, executes TDR-safe 8x8 tiled sphere-tracing dispatches, and reads back
 * Filmic AgX sRGB RGB8/RGBA8 images.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "render/implicit_sdf_renderer.h"

namespace bs::render {

struct ImplicitGpuDeviceInfo {
  bool available = false;
  bool is_hardware = false;
  std::string renderer;
  std::string vendor;
  std::string version;
};

class ImplicitSdfGpuEngine {
 public:
  ImplicitSdfGpuEngine() = default;
  ~ImplicitSdfGpuEngine();
  ImplicitSdfGpuEngine(const ImplicitSdfGpuEngine&) = delete;
  ImplicitSdfGpuEngine& operator=(const ImplicitSdfGpuEngine&) = delete;

  /// Initializes headless EGL 1.5 + GLES 3.2 compute context, selecting hardware GPU first
  /// via `eglQueryDevicesEXT` + `EGL_PLATFORM_DEVICE_EXT` (skipping software renderers unless allowed).
  bool initialize(bool allow_software = false);
  void shutdown();

  [[nodiscard]] bool is_ready() const noexcept;
  [[nodiscard]] const ImplicitGpuDeviceInfo& device_info() const noexcept;

  /// Renders an sRGB RGB8 image (`width * height * 3` bytes) on the GPU with ZERO triangles traced.
  bool render_rgb(
      const ImplicitScene& scene,
      const ImplicitCamera& cam,
      const ImplicitRenderOptions& opt,
      std::vector<uint8_t>& out_rgb,
      ImplicitRenderStats* out_stats = nullptr);

  /// Renders an sRGB RGBA8 image (`width * height * 4` bytes) on the GPU with ZERO triangles traced.
  bool render_rgba(
      const ImplicitScene& scene,
      const ImplicitCamera& cam,
      const ImplicitRenderOptions& opt,
      std::vector<uint8_t>& out_rgba,
      ImplicitRenderStats* out_stats = nullptr);

 private:
  struct Impl;
  ImplicitGpuDeviceInfo info_{};
  Impl* impl_ = nullptr;
};

/// Probes the host hardware GLES 3.2 compute GPU over headless EGL 1.5.
[[nodiscard]] ImplicitGpuDeviceInfo query_implicit_gpu_device(bool allow_software = false);

/// One-shot convenience renderer (reuses a process-lifetime GPU engine; falls back cleanly to CPU if `fallback_to_cpu` is true).
bool render_implicit_gpu(
    const ImplicitScene& scene,
    const ImplicitCamera& cam,
    const ImplicitRenderOptions& opt,
    std::vector<uint8_t>& out_rgb,
    ImplicitRenderStats* out_stats = nullptr,
    bool allow_software = false,
    bool fallback_to_cpu = false);

bool render_implicit_gpu_rgba(
    const ImplicitScene& scene,
    const ImplicitCamera& cam,
    const ImplicitRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    ImplicitRenderStats* out_stats = nullptr,
    bool allow_software = false,
    bool fallback_to_cpu = false);

}  // namespace bs::render
