// SPDX-License-Identifier: AGPL-3.0-only
/**
 * C++26 3D Anisotropic SDF & Manifold Marching Tetrahedra Trabecular Bone Engine (`trabecular_mc`).
 *
 * Synthesizes authentic open-cell human cancellous bone (`Substantia spongiosa`) aligned to
 * Wolff's Law principal stress trajectories with guaranteed watertight manifold topology and
 * 100% fixed vertex/triangle topology (`morph=1`) across sex, height, age (18-95y), and
 * osteoporotic remodeling (Singh Index 6 -> 2, physiological BV/TV trabecular thinning):
 *
 *   1. `synthesize_l4_trabecular_sponge()`:
 *        - Hourglass-warped vertical primary compressive plates & horizontal tie trabeculae
 *          inside the hemisected L4 vertebral body cutaway, thickened physiologically near
 *          superior/inferior endplates, with a smooth osseous tunnel carved around the Y-shaped
 *          `Canalis basivertebralis` venous plexus.
 *   2. `synthesize_femur_trabecular_sponge()`:
 *        - Curvilinear Wolff's Law primary compressive fan (medial `Calcar femorale` -> superior
 *          weight-bearing `Caput femoris` dome), primary tensile arch (lateral subtrochanteric
 *          cortex -> superior neck -> medial head), greater trochanteric spongiosa, and an
 *          authentic low-density porous **Ward's Triangle** (`Trigonum Wardi`) rarefaction zone
 *          modulated dynamically by age & osteoporosis severity.
 */
#pragma once

#include <array>

#include "anatomy/skeleton_mesh.h"

namespace bs::anatomy {

struct L4TrabecularFrame {
  std::array<float, 3> body_center{};  // Vertebral body center (m)
  float body_rx = 0.018f;              // Mediolateral half-width (m)
  float body_ry = 0.013f;              // Superoinferior half-height (m)
  float body_rz = 0.015f;              // Anteroposterior half-depth (m)
  float x_cut = 0.0f;                  // Anterior-right cutaway sagittal plane X (m)
  float z_cut = 0.0f;                  // Anterior-right cutaway coronal plane Z (m)
  float y_bot = 0.0f;                  // Inferior cortical endplate floor Y (m)
  float y_top = 0.0f;                  // Superior cortical endplate roof Y (m)
  float vert_scale = 1.0f;             // Vertical compressive strut retention [0.40..1.05]
  float horz_scale = 1.0f;             // Horizontal cross-strut retention [0.24..1.05]
  float age_01 = 0.0f;                 // Normalized adult age [0..1] (25y -> 90y)
  float osteo_pen = 0.0f;              // Osteoporosis severity penalty [0..0.45]
};

struct FemurTrabecularFrame {
  std::array<float, 3> head_in{};      // Femoral head interior center (m)
  std::array<float, 3> neck_mid{};     // Femoral neck centerline midpoint (m)
  std::array<float, 3> calcar_in{};    // Medial calcar femorale interior anchor (m)
  std::array<float, 3> lat_in{};       // Lateral subtrochanteric interior anchor (m)
  std::array<float, 3> gt_in{};        // Greater trochanter interior center (m)
  std::array<float, 3> shaft_top{};    // Proximal shaft-metaphysis junction center (m)
  float head_r = 0.0215f;              // Femoral head outer radius (m)
  float coronal_z = 0.0f;              // Anterior coronal cutaway plane Z (m)
  float comp_scale = 1.0f;             // Primary compressive retention (Singh Index)
  float tens_scale = 1.0f;             // Primary tensile & secondary retention (Singh Index)
  float age_01 = 0.0f;                 // Normalized adult age [0..1]
  float osteo_pen = 0.0f;              // Osteoporosis severity penalty [0..0.45]
};

/// Generates a true 3D porous open-cell cancellous bone sponge (`Substantia spongiosa`) for
/// `VertebraL4Internal` using cached canonical Marching Tetrahedra + smooth anatomical mapping +
/// age/osteoporosis normal erosion (`100% morph=1`).
[[nodiscard]] ProceduralBoneMesh synthesize_l4_trabecular_sponge(const L4TrabecularFrame& frame);

/// Generates paired true 3D porous Wolff's Law cancellous bone sponges (`PrimaryCompressive` and
/// `PrimaryTensile` + trochanteric arch + Ward's Triangle rarefaction) for `FemurProximalTrabecular`
/// using cached canonical Marching Tetrahedra (`100% morph=1`).
struct FemurTrabecularSponges {
  ProceduralBoneMesh primary_compressive;
  ProceduralBoneMesh primary_tensile_and_troch;
};
[[nodiscard]] FemurTrabecularSponges synthesize_femur_trabecular_sponge(
    const FemurTrabecularFrame& frame);

}  // namespace bs::anatomy
