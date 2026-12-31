// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Hardware-Accelerated OpenGL ES 3.2 GPU Compute Path Tracer over Headless EGL 1.5.
 *
 * Traces the exact same SAH flat BVH (`PtScene`: triangles + native cylindrical hair curves)
 * as the multi-threaded CPU integrator, then feeds linear HDR AOVs into the shared
 * `finalize_pathtraced_aovs(...)` 5-pass A-Trous wavelet denoiser & Filmic AgX tone mapper.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "render/pathtracer/pt_scene.h"

namespace bs::render {

struct PtGpuDeviceInfo {
  bool available = false;
  bool is_hardware = false;
  std::string renderer;
  std::string vendor;
  std::string version;
};

class PtGpuComputeEngine {
 public:
  PtGpuComputeEngine() = default;
  ~PtGpuComputeEngine();
  PtGpuComputeEngine(const PtGpuComputeEngine&) = delete;
  PtGpuComputeEngine& operator=(const PtGpuComputeEngine&) = delete;

  // Initializes headless EGL 1.5 + GLES 3.2 compute context.
  // Enumerates hardware GPU devices FIRST via `eglQueryDevicesEXT` + `EGL_PLATFORM_DEVICE_EXT`,
  // skipping software renderers (`llvmpipe`/`softpipe`/`swrast`) unless `allow_software == true`.
  bool initialize(bool allow_software = false);
  void shutdown();

  [[nodiscard]] bool is_ready() const noexcept;
  [[nodiscard]] const PtGpuDeviceInfo& device_info() const noexcept;

  // Renders an RGBA8 sRGB photograph using the GLES 3.2 GPU Compute Path Tracer + shared
  // `finalize_pathtraced_aovs(...)` (5-pass A-Trous denoiser + Filmic AgX!).
  // Caches uploaded `skin_maps` textures across animation frames when `opt.skin_maps` pointer & res match!
  bool render_frame(
      const PtScene& scene,
      const PtCamera& cam,
      const PtRenderOptions& opt,
      std::vector<uint8_t>& out_rgba,
      PtRenderStats* out_stats = nullptr);

 private:
  struct Impl;
  PtGpuDeviceInfo info_{};
  Impl* impl_ = nullptr;
};

// Convenience probe + one-shot helper using a process-lifetime reusable engine.
[[nodiscard]] PtGpuDeviceInfo query_pt_gpu_device(bool allow_software = false);
bool render_pathtraced_frame_gpu(
    const PtScene& scene,
    const PtCamera& cam,
    const PtRenderOptions& opt,
    std::vector<uint8_t>& out_rgba,
    PtRenderStats* out_stats = nullptr,
    bool allow_software = false);

}  // namespace bs::render
