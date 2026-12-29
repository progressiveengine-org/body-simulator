// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase C1: SOTA Anisotropic Multi-Layer XPBD Cloth Physics Engine (`bs_anatomy`, C++26).
 *
 * Replaces static skin-offset sine-wave cloth displacement with a deterministic physical
 * Extended Position-Based Dynamics (XPBD) woven/knit textile simulation supporting:
 *   1. Physical textile material profiles (areal density kg/m^2, thickness, orthotropic warp/weft/
 *      45-deg bias-shear compliance, bending compliance, Coulomb friction, ribbing contraction,
 *      seam interfacing stiffness, and dihedral crease plasticity).
 *   2. Adaptive 1-level Loop-midpoint subdivision (`4x` cloth shell triangles, zero T-junctions,
 *      preserving 2-bone LBS weights) for offline studio renders while keeping `subdivide_cloth_4x=false`
 *      fast and topology-compact.
 *   3. Hierarchical multi-layer contact (`Skin -> BaseLayer -> LowerLayer -> OuterLayer`) using an
 *      O(1) CSR 3D spatial-hashed closest-point-on-triangle barrier with Coulomb friction.
 *   4. Live-pose world-space gravity relaxation (`post_pose_live_mode = true`) executed AFTER
 *      skeletal LBS posing so open coat hems hang vertically and bent elbows/knees buckle naturally.
 *   5. Belt, waistband, harness, and crossbody strap inward radial compression fields producing
 *      authentic waist cinching and radial blousing pleats.
 *   6. Live `Clothing_Footwear` boot-collar detection driving natural trouser ankle stacking.
 *   7. 3D spatial-hash non-adjacent cloth self-collision enforcing finite textile thickness.
 *   8. Dihedral crease plasticity + concave fold cavity AO baking + locked trim/button/flange riding.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "anatomy/clothing_props_system.h"
#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class FabricWeaveClass : uint8_t {
  LightCottonScrub = 0u,   // 145 g/m^2 poplin / surgical scrub / flannel / tee
  ChunkyRibbedKnit = 1u,   // 360 g/m^2 wool sweater / cardigan / ribbed knit
  RawDenimTwill = 2u,      // 410 g/m^2 diagonal twill denim / cargo trousers / coveralls
  HeavyWoolCoat = 3u,      // 520 g/m^2 tailored overcoat / parka / waxed field jacket
  DistressedLeather = 4u,  // 780 g/m^2 biker leather jacket / heavy leather vest or apron
  CanvasApron = 5u,        // 460 g/m^2 heavy waxed canvas apron / tactical vest
  TechnicalShell = 6u,     // 180 g/m^2 windproof ripstop anorak / technical parka shell
  StretchLycraSwim = 7u,   // 210 g/m^2 4-way stretch elastane athletic swimwear tricot
};

struct FabricPhysicsProfile {
  FabricWeaveClass weave_class = FabricWeaveClass::LightCottonScrub;
  float areal_density_kg_m2 = 0.165f;   // Physical fabric mass per square meter (kg/m^2)
  float thickness_m = 0.0012f;          // Physical single-ply fabric thickness (m)
  float compliance_warp = 2.0e-6f;      // Vertical warp grain stretch compliance (very stiff)
  float compliance_weft = 4.5e-6f;      // Circumferential weft grain stretch compliance
  float compliance_bias = 1.6e-5f;      // 45-deg diagonal bias-shear compliance (5x-8x softer!)
  float compliance_bend = 0.0090f;      // Dihedral bending compliance (high = soft drape, low = stiff)
  float friction_mu = 0.56f;            // Coulomb friction against skin & inner clothing layers
  float cuff_rib_scale = 0.90f;         // Elastic rest-length contraction at ribbed cuffs/waistbands
  float seam_stiffness_scale = 0.28f;   // Compliance multiplier along stitched pattern seams/interfacing
  float crease_plasticity_01 = 0.18f;   // [0..0.65] permanent dihedral memory beyond yield angle
  float plastic_yield_rad = 0.24f;      // Elastic dihedral bend threshold before permanent crease sets
  // Phase C1+ Anisotropic warp/weft bending, bias trellising, damping & multi-layer air-loft:
  float compliance_warp_bend = 0.0080f; // Anisotropic isometric bending compliance along warp grain
  float compliance_weft_bend = 0.0115f; // Anisotropic isometric bending compliance along weft grain
  float shear_softening_01 = 0.0f;      // [0..0.35] diagonal trellising shear-softening under compression
  float rayleigh_damping = 0.24f;       // Aerodynamic + fiber internal damping factor [0..0.50]
  float strain_limit_01 = 0.14f;        // Axial yarn-lock strain-limiting clamp [0.05..0.30]
  float seam_pucker_scale = 0.018f;     // [0.010..0.032] stitched seam & hem thread-tension micro-puckering
  float loft_m = 0.0012f;               // Resting garment-over-garment air-loft offset (m)
  float static_friction_boost = 1.35f;  // Static/kinetic Coulomb friction ratio (stiction grip)
};

struct ClothXpbdOptions {
  bool enable_xpbd_draping = true;
  bool subdivide_cloth_4x = false;         // True = 4x Loop-smoothed cloth shells (offline studio); False = compact
  bool enable_self_collision = true;       // 3D spatial-hash non-adjacent cloth fold separation
  bool enable_belt_strap_compression = true;  // Waist belts & chest straps indent underlying cloth
  bool enable_boot_top_stacking = true;    // Trousers stack naturally above live `Clothing_Footwear` collars
  bool enable_crease_plasticity = true;    // Denim/linen/leather elbow, knee & ankle crease memory
  bool enable_seam_interfacing = true;     // Stiff shoulder/outseam/scye/placket seams + cuff ribbing + button tension
  bool update_crease_ao = true;            // Recompute crisp normals & deepen `vertex_ao` in concave fold valleys
  bool post_pose_live_mode = false;        // True when called AFTER skeletal LBS posing (live world gravity!)
  int substeps = 16;                       // XPBD solver substeps per garment layer
  int constraint_iters = 2;                // Constraint Gauss-Seidel iterations per substep
  float dt_s = 0.011f;                     // Substep timestep (seconds)
  float gravity_m_s2 = 9.81f;
  std::array<float, 3> gravity_dir = {0.0f, -1.0f, 0.0f};
  float max_displacement_mm = 62.0f;       // Hard stability cap per vertex (allows natural coat hem hang!)
  CharacterOutfitPreset outfit = CharacterOutfitPreset::AutoFromCharacter;
};

struct ClothXpbdReport {
  bool executed = false;
  bool subdivided = false;
  size_t layers_simulated = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t total_edges = 0u;
  size_t warp_edges = 0u;
  size_t weft_edges = 0u;
  size_t bias_edges = 0u;
  size_t seam_edges = 0u;
  size_t ribbing_edges = 0u;
  size_t puckering_edges = 0u;
  size_t compression_edges = 0u;
  size_t total_hinges = 0u;
  size_t substrate_contacts_resolved = 0u;
  size_t interlayer_rest_contacts = 0u;
  size_t fairing_vertices_preserved = 0u;
  size_t belt_compressions_applied = 0u;
  size_t boot_stacks_resolved = 0u;
  size_t self_collisions_resolved = 0u;
  size_t plastic_creases_formed = 0u;
  size_t non_finite_verts = 0u;
  float mean_displacement_mm = 0.0f;
  float max_displacement_mm = 0.0f;
  float max_interlayer_penetration_after_mm = 0.0f;
};

/// Evaluates physically calibrated anisotropic textile properties from garment material & outfit preset.
[[nodiscard]] FabricPhysicsProfile evaluate_fabric_physics_profile(
    BoneMaterialKind mat,
    CharacterOutfitPreset outfit,
    bool is_lower_garment,
    bool is_outer_layer = false) noexcept;

/// Applies watertight 1-level Loop-smoothed midpoint subdivision (`4x` triangles) strictly to primary
/// open cloth shell connected components (skipping small hardware/buttons/pockets/collars -> zero T-junctions)
/// while faithfully preserving per-vertex materials, AO, UVs, and dual-bone LBS skinning weights.
/// Returns the number of cloth-shell triangles subdivided (0 if none qualified).
size_t subdivide_cloth_shell_4x(ProceduralBoneMesh& mesh, float h_scale = 1.0f);

/// Runs the hierarchical multi-layer anisotropic XPBD cloth physics solver across `Clothing_BaseLayer`,
/// `Clothing_LowerLayer`, and `Clothing_OuterLayer` against live posed skin (`Skin_IntegumentTorso`,
/// `Skin_IntegumentLimbs`, `Skin_Hands`, `Skin_Feet`), live `Clothing_Footwear`, and `Clothing_Props`
/// belts/straps! Keeps all trims, buttons, lapels, pockets, cuffs, waistbands & hem flanges locked flush.
[[nodiscard]] ClothXpbdReport simulate_outfit_cloth_xpbd(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const ClothXpbdOptions& opt = {});

}  // namespace bs::anatomy
