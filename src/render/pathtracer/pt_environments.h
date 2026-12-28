// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase L&H-1: Real 3D Procedural Photographic Environments for the CPU Monte Carlo Path Tracer.
 *
 * Synthesizes watertight 3D architectural, botanical, and clinical interior geometry directly into
 * the path-tracer BVH so thin-lens Bokeh DoF, global illumination color bleed, window reflections,
 * and corneal catchlights match real-world outdoor & interior photographs without external assets.
 */
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "render/pathtracer/pt_scene.h"

namespace bs::render {

/// Reserved path-tracer environment material IDs (`220..239`, disjoint from `BoneMaterialKind` 0..210).
namespace pt_env_mat {
inline constexpr uint8_t kMinEnvMat          = 220u;
inline constexpr uint8_t kConcretePlaza      = 220u;  // Interlocking grey concrete paving & plaza steps
inline constexpr uint8_t kConcreteFacade     = 221u;  // Warm weathered beige-grey precast school/Rathaus facade
inline constexpr uint8_t kDarkWindowFrame    = 222u;  // Anodized dark aluminum mullions, handrails & dark doorway
inline constexpr uint8_t kFacadeWindowGlass  = 223u;  // Reflective dark glass pane w/ horizontal silver blinds
inline constexpr uint8_t kBirchBark          = 224u;  // White European silver birch bark w/ dark horizontal lenticels
inline constexpr uint8_t kBirchFoliage       = 225u;  // Sunlit spring yellow-green birch leaf clusters (backlit!)
inline constexpr uint8_t kDistantFigureCloth = 226u;  // Blurred distant courtyard background pedestrian clothing
inline constexpr uint8_t kClinicWallPlaster  = 227u;  // Warm cream-ivory painted hospital/clinic plaster wall
inline constexpr uint8_t kClinicFloorLinoleum= 228u;  // Speckled pale grey-warm clinic linoleum floor
inline constexpr uint8_t kClinicWhiteCabinet = 229u;  // Matte white lacquered apothecary cabinet & window mullions
inline constexpr uint8_t kClinicWindowLight  = 230u;  // Emissive overcast daylight clinic window glass (6300K!)
inline constexpr uint8_t kClinicCeilingLight = 231u;  // Emissive recessed ceiling LED panel
inline constexpr uint8_t kClinicStainless    = 232u;  // Brushed stainless steel medical trolley & chrome fixtures
inline constexpr uint8_t kClinicMedBottle    = 233u;  // Colorful apothecary medicine bottles & supply boxes
inline constexpr uint8_t kClinicChalkboard   = 234u;  // Matte dark hospital-green noticeboard / chalkboard
inline constexpr uint8_t kClinicWoodTrim     = 235u;  // Warm light oak clinic cabinet / exam table wood trim
inline constexpr uint8_t kTerracottaRoof     = 236u;  // Warm German clay terracotta pitched roof tiles (Kira village!)
inline constexpr uint8_t kSkateparkConcrete  = 237u;  // Poured weathered German skatepark concrete slabs, coping & steps!
inline constexpr uint8_t kMaxEnvMat          = 239u;
}  // namespace pt_env_mat

/// Parses a CLI environment slug (`none`, `courtyard_lukas`, `clinic_hannah`, `skatepark_kira`).
[[nodiscard]] bool parse_pt_env_preset(std::string_view slug, PtEnvPreset& out) noexcept;

/// Appends real 3D background/enclosure triangles around a character standing on `floor_y_m`.
void append_pt_environment_triangles(
    PtEnvPreset preset,
    float floor_y_m,
    std::vector<PtTriangle>& out_tris);

}  // namespace bs::render
