// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.4 Volumetric Subcutaneous Adipose & Multi-Layer Anatomical Skin Envelope (`bs_anatomy`).
 *
 * Synthesizes a continuous, high-resolution, anatomically sculpted adult human body envelope
 * (Head/Face/Nose/Lips/Ears + Anatomical Eyeballs & Fibrous Blue Irises + Neck/Torso/Bust/Pelvis +
 * Shoulders/Arms/Hands/5-Fingers/Nails + Thighs/Legs/Feet/5-Toes/Nails) plus a separate
 * regional Subcutaneous Adipose Hypodermis layer, anchored 100% dynamically to the live CT
 * `FullSkeleton206` landmarks and driven by `BodyGenome` (sex dimorphism, adult age 18-95,
 * stature, `body_fat_fraction`, `SMMI`, `BS_EDITION` FULL vs CENSORED gating).
 *
 * Key guarantees:
 *   - Strict `morph=1` fixed vertex & triangle topology across all adult phenotypes (F23, M28, F82,
 *     low/high BMI) so GPU vertex morphing works seamlessly.
 *   - Smooth 2-bone Linear Blend Skinning (`vertex_joint_id`, `vertex_joint_id_b`, `vertex_joint_w_a`)
 *     for crease-free deformation in Standing, Squat, Walking, and all 5 DriveSim cockpits.
 *   - Unilateral bone-SDF anti-poke-through guard (`min_dermal_barrier_mm`) preventing skeletal
 *     protrusion even in extreme cachexia/low-BMI builds.
 *   - Strict compile-time `BS_EDITION_CENSORED` enforcement (fitted technical athletic modesty garment
 *     coverage over chest and pelvis in CENSORED builds; full anatomical skin in FULL Unclothed builds).
 *   - Hyperelastic skin+adipose contact indentation & Kelvin-Voigt viscoelastic jiggle dynamics (1-G & 0-G).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class SoftTissueCutawayMode : uint8_t {
  None = 0u,             // Complete bilateral closed skin/adipose envelope
  HalfRightExposed = 1u, // Clips skin on body-right (x < 0) to reveal muscles & 206 bones inside
  HalfLeftExposed = 2u,  // Clips skin on body-left (x > 0) to reveal muscles & 206 bones inside
  TorsoWindow = 3u,      // Opens an anatomical window over anterior thorax/abdomen
};

enum class SoftTissueRegionKind : uint8_t {
  CranialScalp = 0u,
  FacialCheek = 1u,
  AnteriorThorax = 2u,
  AbdominalWall = 3u,
  GlutealHip = 4u,
  UpperArm = 5u,
  ForearmHand = 6u,
  AnteriorThigh = 7u,
  PosteriorCalf = 8u,
  PlantarFoot = 9u,
};

struct SoftTissueBuildOptions {
  bool build_skin_envelope = true;
  bool build_subcutaneous_adipose = false;
  bool build_eyeballs_and_irises = true;
  bool build_nails = true;
  bool enforce_modesty_garment =
#if defined(BS_EDITION_CENSORED) && (BS_EDITION_CENSORED == 1)
      true;
#else
      false;
#endif
  SoftTissueCutawayMode cutaway = SoftTissueCutawayMode::None;
  float gravity_mps2 = 9.80665f;  // 9.81 = 1-G Earth; 0.0 = microgravity neutral soft-tissue float
  float skin_smooth_iters = 2.0f; // Gentle Taubin smoothing passes (0..4) for organic surface continuity
};

struct SoftTissueJiggleState {
  float mass_kg = 0.48f;
  float stiffness_npm = 180.0f;
  float damping_ratio = 0.34f;
  float disp_m = 0.0f;
  float vel_mps = 0.0f;
  float static_sag_mm = 0.0f;
};

struct SoftTissueAssemblyResult {
  std::vector<ProceduralBoneMesh> meshes;  // Skin, Adipose, Eyeballs+Irises, Nails
  float estimated_body_mass_kg = 0.0f;
  float estimated_adipose_mass_kg = 0.0f;
  float estimated_bsa_m2 = 0.0f;           // Mosteller/DuBois body surface area (m^2)
  float waist_circumference_cm = 0.0f;
  float hip_circumference_cm = 0.0f;
  float chest_circumference_cm = 0.0f;
  float waist_to_hip_ratio = 0.0f;
  float dermal_elasticity_factor = 1.0f;   // Declines with adult age 18..95 & ECM elastin loss
  float min_bone_clearance_mm = 0.0f;      // Minimum measured skin-to-bone clearance after anti-poke guard
  bool modesty_garment_applied = false;
  uint32_t total_vertices = 0u;
  uint32_t total_triangles = 0u;
};

/// Evaluates hyperelastic Hertz/Ogden skin + subcutaneous adipose indentation depth (mm)
/// for a localized contact pressure (kPa) at a given anatomical region.
[[nodiscard]] float evaluate_skin_indentation_mm(
    const BodyGenome& genome,
    SoftTissueRegionKind region,
    float contact_pressure_kpa) noexcept;

/// Steps damped Kelvin-Voigt viscoelastic soft-tissue jiggle & gravitational sag dynamics (1-G & 0-G).
void step_soft_tissue_jiggle(
    SoftTissueJiggleState& st,
    float impulse_accel_mps2,
    float gravity_mps2,
    float dt_s) noexcept;

/// Synthesizes the complete Phase 3.4 parametric adult soft-tissue body envelope anchored directly
/// to the live CT `FullSkeleton206` bone landmarks and `BodyGenome`.
[[nodiscard]] SoftTissueAssemblyResult build_soft_tissue_body(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissueBuildOptions& opts = {});

/// Convenience helper: synthesizes and appends soft-tissue meshes directly onto `skel.parts`.
SoftTissueAssemblyResult attach_soft_tissue_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const SoftTissueBuildOptions& opts = {});

[[nodiscard]] SoftTissueCutawayMode parse_cutaway_mode(std::string_view token) noexcept;

}  // namespace bs::anatomy
