// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 2 Procedural Parametric Adult Skeleton 3D Synthesizer (`bs_anatomy`).
 *
 * Synthesizes watertight, smooth-shaded 3D meshes directly from `BodyGenome` and
 * `SkeletonMorphometry` using parametric anatomical Signed Distance Fields (SDFs)
 * and parallel surface extraction — zero static GLB dependencies.
 *
 * Topologically exact features guaranteed across adult ages 18-95, sexes, statures,
 * and physiological states:
 *   - Pelvis (left/right os coxae, iliac wings/crests, pubic symphysis with dimorphic
 *     subpubic angle, twin open obturator foramina, greater sciatic notches, acetabula)
 *   - Sacrum & coccyx (with pelvic/dorsal sacral foramina)
 *   - 24-vertebra articulated spine (C1-L5) with continuous open vertebral canal,
 *     pedicles, laminae, spinous/transverse processes, and 23 intervertebral discs
 *   - Ribcage (12 pairs of curved ribs + sternum + costal arches)
 *   - Proximal femora seated accurately inside acetabular sockets
 *   - Cranium with orbital cavities, nasal aperture, zygomatic arches, mandible, and
 *     open foramen magnum at the skull base
 *   - Physically based Beer-Lambert Digital X-Ray Radiograph (DRR) synthesizer using
 *     real cortical/trabecular Hounsfield Unit (HU) attenuation.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_spec.h"

namespace bs::anatomy {

enum class BoneMaterialKind : uint32_t {
  CorticalBone = 0u,
  IntervertebralDisc = 1u,
  CostalCartilage = 2u,
  DentalEnamel = 3u,
};

struct ProceduralBoneMesh {
  std::string fma_id;
  std::string name;
  BoneMaterialKind material = BoneMaterialKind::CorticalBone;
  float hounsfield_units = 1350.0f;  // Cortical bone HU modulated by age & ECM collagen I
  std::vector<float> positions;      // 3 * num_vertices (meters, Y-up, pelvis centered at Y=0)
  std::vector<float> normals;        // 3 * num_vertices unit outward normals
  std::vector<uint32_t> indices;     // 3 * num_triangles
};

struct SkeletalLandmarks {
  std::array<float, 3> obturator_r_center{0.040f, -0.068f, 0.034f};
  std::array<float, 3> iliac_fossa_r_center{0.115f, 0.036f, 0.000f};
  std::array<float, 3> inferior_ramus_r_mid{0.036f, -0.090f, 0.040f};
  std::array<float, 3> symphysis_center{0.0f, -0.056f, 0.064f};
  std::array<float, 3> lumbar_canal_l3{0.0f, 0.095f, -0.062f};
  std::array<float, 3> lumbar_canal_l4{0.0f, 0.062f, -0.065f};
  std::array<float, 3> foramen_magnum_center{0.0f, 0.595f, -0.018f};
  float height_scale = 1.0f;
};

struct ProceduralSkeleton {
  SkeletonMorphometry morphometry{};
  SkeletalLandmarks landmarks{};
  std::vector<ProceduralBoneMesh> parts;

  [[nodiscard]] size_t total_triangles() const noexcept;
  [[nodiscard]] size_t total_vertices() const noexcept;
};

struct SkeletonBuildOptions {
  bool include_pelvis_sacrum = true;
  bool include_spine_discs = true;
  bool include_ribcage = true;
  bool include_proximal_femora = true;
  bool include_cranium = true;
  float pelvis_voxel_mm = 3.2f;    // Fine resolution for crisp obturator foramina & acetabula
  float vertebra_voxel_mm = 2.8f;  // Fine resolution for exact vertebral canal & processes
  float cranium_voxel_mm = 4.0f;
};

/// Synthesizes a full parametric 3D adult skeleton mesh directly from `BodyGenome`.
[[nodiscard]] ProceduralSkeleton build_procedural_skeleton(
    const BodyGenome& genome, const SkeletonBuildOptions& opts = SkeletonBuildOptions{});

/// Ray-casts against all bones in `skel` (returns true on hit and closest `t` in meters).
[[nodiscard]] bool raycast_skeleton(
    const ProceduralSkeleton& skel, const std::array<float, 3>& origin,
    const std::array<float, 3>& dir, float t_min, float t_max, float* t_out = nullptr) noexcept;

/// Verifies mathematically via 3D ray-casting that the generated 3D meshes have genuinely open
/// pelvic inlet, left/right obturator foramina, lumbar vertebral canal, and foramen magnum.
struct ApertureCheckReport {
  bool pelvic_inlet_open = false;
  bool left_obturator_open = false;
  bool right_obturator_open = false;
  bool iliac_wing_solid = false;
  bool inferior_ramus_closed = false;
  bool lumbar_canal_open = false;
  bool foramen_magnum_open = false;
  bool bone_rim_confirmed = false;

  [[nodiscard]] bool all_passed() const noexcept {
    return pelvic_inlet_open && left_obturator_open && right_obturator_open &&
           iliac_wing_solid && inferior_ramus_closed &&
           lumbar_canal_open && foramen_magnum_open && bone_rim_confirmed;
  }
};

[[nodiscard]] ApertureCheckReport verify_skeleton_3d_apertures(const ProceduralSkeleton& skel) noexcept;

/// Exports combined procedural skeleton to standard Wavefront `.obj` for inspection or external pipelines.
bool export_skeleton_obj(const ProceduralSkeleton& skel, const std::string& path);

struct XRayViewConfig {
  uint32_t width = 640u;
  uint32_t height = 640u;
  std::array<float, 3> region_min{-0.22f, -0.22f, -0.18f};
  std::array<float, 3> region_max{ 0.22f,  0.42f,  0.18f};
  bool lateral_view = false;        // false = AP radiograph (+Z -> -Z), true = Lateral (+X -> -X)
  float kvp_softness = 1.0f;        // Higher kVp penetrates more bone
  float exposure = 1.15f;
};

/// Synthesizes a physically based Beer-Lambert Digital X-Ray Radiograph (DRR) directly from
/// the procedural adult skeleton SDF & Hounsfield Units (returns grayscale RGBA8 bytes).
[[nodiscard]] std::vector<uint8_t> render_synthetic_skeleton_xray(
    const BodyGenome& genome, const XRayViewConfig& cfg, double* mean_bone_attenuation_out = nullptr);

}  // namespace bs::anatomy
