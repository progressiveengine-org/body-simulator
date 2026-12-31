// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.12 (v120) Beyond-HairWorks Cosserat/XPBD Inextensible Hair Strand Physics Engine
 * (`bs_physics`, C++26, strictly adults 18-95y).
 *
 * Grounded in:
 *   - Mueller et al. (2012, Eurographics/SIGGRAPH) — Follow-the-Leader (FTL) inextensible strand projection
 *   - Macklin et al. (2016, MIG) — Extended Position Based Dynamics (XPBD) compliance constraints
 *   - Kugelstadt & Schoemer (2016, SCA) — Position & Orientation-Based Cosserat Rods (curl/bend memory)
 *   - Ward et al. (2007) — Anisotropic aerodynamic drag, turbulent curl-wind gusts & wet-hair capillary cohesion
 *
 * Solves guide hair chains under arbitrary 3D world gravity (automatically rotated into head-local space for
 * tilted poses!), anisotropic wind + spatial turbulence, root-to-tip stiffness decay, wet-hair mass/cohesion,
 * optional ponytail/bun tie-ring pinning, and multi-primitive anatomical collisions (live cranial surface +
 * neck, bilateral clavicle/deltoid shoulder & upper-thorax capsules with Coulomb sliding friction!).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::physics {

/// Smooth anatomical collision capsule (neck, clavicle/shoulders, upper thorax) preventing hair clip-through.
struct HairCollisionCapsule {
  std::array<float, 3> a{0.0f, 0.0f, 0.0f};
  std::array<float, 3> b{0.0f, 0.0f, 0.0f};
  float radius_m = 0.05f;
  float friction_01 = 0.25f;
};

/// Optional spherical radial head surface query callback / baked lookup passed from `HeadSurfaceCollider`.
struct HairHeadSphereShell {
  std::array<float, 3> center{0.0f, 0.70f, 0.0f};
  float min_radius_m = 0.082f;
  // Optional 72x48 spherical head radius map mirroring `HeadSurfaceCollider` for sub-mm cranial clearance!
  int n_phi = 0;
  int n_theta = 0;
  const float* r_grid = nullptr;
  // Optional column-major 3x3 world rotation of the head frame (maps rest-local -> world; default = identity).
  std::array<float, 9> head_rot{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
};

/// Complete multi-body anatomical collider for dynamic hair draping over skull, face, neck, shoulders & chest.
struct HairCollisionRig {
  HairHeadSphereShell head{};
  std::vector<HairCollisionCapsule> capsules;
  bool has_tie_ring = false;
  std::array<float, 3> tie_center{0.0f, 0.0f, 0.0f};
  float tie_radius_m = 0.014f;
  size_t tie_pin_node = 0u;  // If > 0, pulls nodes near `tie_pin_node` smoothly through elastic hairband!
};

/// Physical environment & material parameters for XPBD/Cosserat hair strand simulation.
struct HairPhysicsParams {
  bool enable_physics = true;
  std::array<float, 3> gravity_mps2{0.0f, -9.81f, 0.0f};  // Head-local gravity (rotates with head tilt pose!)
  std::array<float, 3> wind_mps{0.0f, 0.0f, 0.0f};        // Ambient airflow velocity in m/s (+X Left, +Y Up, +Z Front)
  float turbulence_01 = 0.18f;                            // [0..1] spatial gust curl vortices for natural lock flutter
  float wind_time_s = 1.2f;                               // Phase clock for dynamic wind gusts (s)
  float stiffness_01 = 0.55f;                             // [0.05..1.0] Cosserat bend & curl memory stiffness
  float root_stiffness_boost = 0.45f;                     // Extra follicular root emergence stiffness (decays root->tip)
  float damping_01 = 0.14f;                               // [0..0.9] velocity damping per substep
  float wetness_01 = 0.0f;                                // [0..1] wet hair (+45% gravity weight, lower curl, sleeker locks)
  float curl_retention_01 = 0.65f;                        // [0..1] TCHH/EDAR biological wave/curl rest-shape retention
  float strand_clearance_m = 0.0022f;                     // Minimum clearance above skin/skull/shoulders
  int substeps = 18;                                      // Quasi-static equilibrium or transient XPBD integration steps
  float dt_s = 0.016f;                                    // Integration timestep per substep (s)
  float velocity_damping_override = -1.0f;                // <0 uses legacy static 0.74x retention; [0..1] for live dynamics
};

/// One simulated Cosserat/XPBD guide strand with rest-shape memory and live displaced positions/velocities.
struct HairStrandState {
  std::vector<std::array<float, 3>> rest_pos;   // Initial groomed rest positions (index 0 = pinned scalp follicle!)
  std::vector<std::array<float, 3>> pos;        // Live simulated positions
  std::vector<std::array<float, 3>> vel;        // Live node velocities (m/s)
  std::vector<float> seg_len;                   // Exact rest segment lengths (m)
  uint32_t seed = 1u;                           // Per-strand seed for subtle asynchronous turbulence phase
  float stiffness_mult = 1.0f;                  // Per-strand thickness/curl stiffness multiplier
  bool pin_second_node = false;                 // Optional clamped follicle emergence direction at root
};

/// Diagnostic metrics emitted by the XPBD/Cosserat hair solver for strict quantitative auditing.
struct HairPhysicsReport {
  size_t strands_solved = 0u;
  size_t total_nodes = 0u;
  size_t collision_pushes = 0u;
  float max_length_strain_pct = 0.0f;   // Inextensibility error: must stay < 0.5%!
  float mean_tip_displacement_mm = 0.0f;
  float max_tip_displacement_mm = 0.0f;
  size_t non_finite_nodes = 0u;
};

/// Extracts anatomical neck, bilateral shoulder/clavicle & upper-thorax collision capsules directly from live `skel`.
[[nodiscard]] HairCollisionRig build_hair_collision_rig_from_skeleton(
    const anatomy::ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const std::array<float, 3>& head_center);

/// Initializes a `HairStrandState` cleanly from a groomed rest polyline (`rest_spine[0]` is anchored to scalp).
[[nodiscard]] HairStrandState init_hair_strand_state(
    const std::vector<std::array<float, 3>>& rest_spine,
    uint32_t seed = 1u,
    float stiffness_mult = 1.0f,
    bool pin_second_node = false);

/// Solves Cosserat bend/curl memory + anisotropic wind + gravity + multi-body capsule/head collisions +
/// Follow-the-Leader (FTL) exact inextensibility over `params.substeps` for a batch of guide strands!
[[nodiscard]] HairPhysicsReport solve_hair_strands_xpbd(
    std::vector<HairStrandState>& strands,
    const HairCollisionRig& rig,
    const HairPhysicsParams& params);

/// Convenience wrapper solving a single guide strand polyline in-place (for direct integration in `hair_system.cpp`).
[[nodiscard]] HairPhysicsReport solve_single_hair_strand_xpbd(
    std::vector<std::array<float, 3>>& in_out_spine,
    const HairCollisionRig& rig,
    const HairPhysicsParams& params,
    uint32_t seed = 1u,
    float stiffness_mult = 1.0f);

}  // namespace bs::physics
