// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Volumetric Shell-to-Internal-Anatomy Adaptation Engine (`bs_core`, C++26).
 *
 * Implements the inverse biomechanical paradigm to traditional skin-pushing clearance:
 * when a character's external 3D skin envelope (`Skin_IntegumentTorso`, `Skin_IntegumentLimbs`,
 * `Skin_HeadFace`, `Skin_Hands`, `Skin_Feet`) is sculpted to match a target 3D scan or custom
 * body silhouette, ALL internal anatomical structures automatically adapt smoothly INSIDE the
 * finalized outer skin shell WITHOUT distorting the sculpted outer skin by even 0.001 mm:
 *
 *   1. Subcutaneous Adipose (`Adipose_*`): conforms smoothly beneath skin maintaining physiological
 *      dermal thickness (`sat_min_clearance_mm`).
 *   2. Skeletal Muscles & Ligaments (`Muscles_*`, `Ligaments_*`): smooth C2 graph-faired inward
 *      retraction inside `Skin - SAT` with zero surface ripples or inverted triangles.
 *   3. Visceral Organs (`Organ_*`, `Oral_*`, `Pharynx_*`, `Larynx_*`): cavity-level smooth
 *      translation + physiologically bounded packing (`min_organ_scale`) toward the thoracic,
 *      abdominal, pelvic, or cranial cavity core, followed by gentle local C2 fairing only on
 *      residual boundary contacts so organ morphology and volume stay realistic.
 *   4. Vessels, Nerves & Lymphatics (`Vascular_*`, `Nerves_*`, `Lymph_*`): smooth C2 retraction.
 *   5. Optional Bone/Cartilage gentle bounded retraction (opt-in via `adapt_bones`).
 *
 * Strictly topology-preserving (`morph=1, rig=1`) and compatible with both FULL & CENSORED builds.
 */
#pragma once

#include <cstddef>
#include <string>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct VolumetricShellAdaptOptions {
  // Minimum inward clearances from the finalized outer skin surface (millimeters).
  float sat_min_clearance_mm = 0.85f;
  float fascia_min_clearance_mm = 1.60f;
  float muscle_min_clearance_mm = 3.00f;
  float viscera_min_clearance_mm = 8.00f;
  float vessel_nerve_min_clearance_mm = 2.40f;
  float bone_min_clearance_mm = 2.40f;

  // Per-tier adaptation switches (outer `Skin_*` meshes are strictly READ-ONLY!).
  bool adapt_adipose = true;
  bool adapt_fascia = true;
  bool adapt_muscles = true;
  bool adapt_viscera = true;
  bool adapt_vessels_nerves = true;
  bool adapt_bones = false;               // Opt-in bounded skeletal retraction in residual shell pass
  bool enable_cavity_warp = true;         // Stage 1: Bidirectional 3D cavity & joint-safe skeletal cage warp
  bool adapt_skeletal_cage = true;        // Joint-safe ribs/sternum/scapulae/clavicles/pelvis/cranium warp
  bool enable_inter_organ_packing = true; // Stage 3: Coupled multi-organ PBD, volume conservation & vascular hila

  // Organ packing & smoothness guardrails.
  float min_organ_scale = 0.78f;          // Floor on isotropic organ compression (never flattens!)
  float max_soft_retract_mm = 38.0f;      // Safety cap for soft-tissue retraction per vertex
  float max_bone_retract_mm = 6.0f;       // Tight anatomical safety cap if `adapt_bones == true`
  int smooth_passes = 3;                  // 1-ring harmonic fairing passes over displacement field
  int max_outer_iters = 2;                // Refinement passes to guarantee zero residual poke
  bool allow_open_oral_aperture = false;  // Exempt teeth/tongue when mouth is intentionally open
  bool recompute_normals = true;
  std::string context_label = "Body";
};

struct VolumetricShellAdaptReport {
  bool has_skin_envelope = false;
  bool valid = false;
  size_t skin_triangles_indexed = 0u;

  size_t sat_parts_adapted = 0u;
  size_t muscle_parts_adapted = 0u;
  size_t viscera_parts_adapted = 0u;
  size_t vessel_nerve_parts_adapted = 0u;
  size_t bone_parts_adapted = 0u;
  size_t total_verts_adapted = 0u;

  size_t pokes_before = 0u;
  size_t pokes_after = 0u;
  float max_sat_shift_mm = 0.0f;
  float max_muscle_shift_mm = 0.0f;
  float max_viscera_shift_mm = 0.0f;
  float max_vessel_nerve_shift_mm = 0.0f;
  float max_bone_shift_mm = 0.0f;
  float outer_skin_drift_mm = 0.0f;  // Guaranteed 0.0f (outer skin shell is strictly read-only!)
  size_t non_finite_verts = 0u;

  // Stage 1 (Bidirectional Cavity Warp) & Stage 3 (Inter-Organ Packing & Vascular Hila) telemetry.
  size_t cavity_bones_warped = 0u;
  size_t cavity_soft_warped = 0u;
  float cavity_max_joint_drift_mm = 0.0f;
  size_t organ_contacts_before = 0u;
  size_t organ_contacts_after = 0u;
  size_t organ_bone_contacts_before = 0u;
  size_t organ_bone_contacts_after = 0u;
  float min_organ_volume_retention_01 = 1.0f;
  size_t vascular_parts_retargeted = 0u;
  float max_hilum_follow_mm = 0.0f;
};

/// Smoothly adapts internal anatomical layers (SAT, fascia, muscles, viscera, vessels, nerves,
/// and optionally bounded bones) INSIDE the finalized outer skin shell with 0.000 mm skin drift.
[[nodiscard]] VolumetricShellAdaptReport adapt_internal_anatomy_to_skin_shell(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const VolumetricShellAdaptOptions& opt = {});

}  // namespace bs::anatomy
