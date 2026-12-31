// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase G1: Retaining-Ligament-Anchored XPBD Thin-Shell Cutaneous Draping & Buckling Solver (`bs_anatomy`, C++26).
 *
 * Replaces simplistic analytical sine-wave skin displacement with a physical Extended Position-Based
 * Dynamics (XPBD) thin-shell membrane simulation tailored for aged / dermatoporotic adult skin
 * (62-95y) and low-elastin ECM states:
 *   - Peer-reviewed anatomical retaining-ligament anchor field (clavicle, sternum, inframammary crease,
 *     ASIS/iliac crest, Scarpa/inguinal fascia, linea alba, C7-L5 midline, scapular spine, olecranon,
 *     patellar retinaculum, anterior tibial crest, and welded torso/limb seam boundaries).
 *   - Age- and ECM-coupled redundant cutaneous surface area expansion (`L_rest = L0 * (1 + excess)`)
 *     coupled to `BodyGenome::age_years` and `BodyGenome::ecm.elastin_factor`.
 *   - Isometric dihedral bending compliance scaling inversely with dermal thickness cubed
 *     (thick young dermis resists sharp buckling; thin ~0.7 mm geriatric parchment folds crisply).
 *   - Gravity (`9.81 m/s^2`), deterministic non-mirror L/R biological asymmetry, unilateral
 *     inner-substrate non-penetration, 3D spatial-hash self-collision repulsion, and fold-angle
 *     driven cavity ambient occlusion (`vertex_ao`).
 *   - Optional 1-level manifold Loop-midpoint subdivision (`4x` triangles) for offline high-detail
 *     geriatric renders while keeping `subdivide_4x = false` 100% `morph=1, rig=1` topology-invariant!
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct SkinThinShellOptions {
  bool enable_gravity_draping = true;
  bool subdivide_4x = false;            // True = 4x triangle upsample (offline studio renders); False = 100% morph=1
  bool enable_self_collision = true;    // 3D spatial-hash repulsion between non-adjacent fold walls
  bool update_fold_cavity_ao = true;    // Darkens vertex_ao naturally inside physically buckled concave creases
  int substeps = 22;                    // XPBD gravitational relaxation substeps
  float dt_s = 0.013f;                  // Integration timestep per substep
  float gravity_m_s2 = 9.81f;
  std::array<float, 3> gravity_dir = {0.0f, -1.0f, 0.0f};  // Vertical rest-pose gravity vector (post-pose gravity handled by geriatric_ptosis_physics)
  float max_drape_displacement_mm = 24.0f;  // Smooth bounded dermal laxity cap (prevents triangular corduroy buckling)
  float asymmetry_strength_01 = 1.0f;   // 1.0 = natural non-mirror L/R geriatric aging asymmetry
  uint32_t asymmetry_seed = 0x90F1A3u;
};

struct SkinThinShellReport {
  bool executed = false;
  bool subdivided = false;
  float effective_elastosis_01 = 0.0f;  // [0..1] combined age + ECM elastin degradation driver
  size_t parts_simulated = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t total_edges = 0u;
  size_t total_hinges = 0u;
  size_t self_collisions_resolved = 0u;
  size_t non_finite_verts = 0u;
  float mean_drape_mm = 0.0f;
  float max_drape_mm = 0.0f;
  float lr_asymmetry_mm = 0.0f;         // Measured mean absolute L vs R vertical draping difference (mm)
};

/// Applies 1-level manifold midpoint subdivision (`4x` triangles) to a skin mesh while linearly
/// interpolating all per-vertex attributes (normals, UVs, AO, material IDs, and dual rig weights).
void subdivide_skin_mesh_4x(ProceduralBoneMesh& mesh);

/// Runs the Phase G1 retaining-ligament-anchored XPBD thin-shell draping & buckling solver on
/// `Skin_IntegumentTorso` and `Skin_IntegumentLimbs` inside `skel`.
/// Strictly a no-op (0.00 mm displacement) for young/mid adults (`<= 58y` with normal ECM elastin).
[[nodiscard]] SkinThinShellReport simulate_skin_thin_shell_xpbd(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SkinThinShellOptions& opt = {});

/// Applies Phase G7B photo-calibrated 90y craniofacial resorption & anterior cervical cord relief
/// directly onto `Skin_HeadFace` (strictly 0.00 mm for adults `<= 66y`, 100% `morph=1, rig=1`).
void apply_geriatric_head_face_sculpt(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    float asymmetry_strength_01 = 1.0f);

}  // namespace bs::anatomy
