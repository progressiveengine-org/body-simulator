// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Inter-Organ Packing, Signed-Volume Conservation & Vascular Hilum Coupling Engine (`bs_core`, C++26).
 *
 * Resolves coupled multi-organ biomechanics after volumetric shell adaptation or tight-cavity
 * deformation:
 *   1. Coupled Multi-Organ & Organ-to-Bone PBD Contact Solver:
 *      Uses per-mesh triangle spatial hashes with biomechanically weighted inverse masses
 *      (rigid bones = 0.0, stiff parenchymal/muscular organs = 0.25..0.40, compliant hollow/spongy
 *      organs = 0.70..1.00) to apply coherent rigid separation impulses plus 3-pass harmonic
 *      graph-faired local surface compliance while exempting intra-organ nested sub-parts.
 *   2. Closed-Mesh Signed-Volume Conservation:
 *      Measures exact 3D signed volume before and after contact iterations and applies gentle,
 *      collision-guarded outward compensation strictly on non-contacting free surface vertices so
 *      compressed soft organs gently bulge into open cavity space instead of losing volume.
 *   3. Smooth C2 Vascular, Bronchial, Neural & Ureteral Hilum Retargeting:
 *      Combines prior cavity/shell organ shifts with PBD packing shifts and drives supplying
 *      vessels (`Vascular_*`, `Organ_*Vessels`), nerves (`Nerves_*`), lymphatics (`Lymph_*`,
 *      `Organ_Lymph*`), airways (`Organ_Trachea*`, `Organ_BronchialTree`), and ureters
 *      (`Organ_Ureter*`, ureteral vertices of `Organ_UretersBladder`) using a partition-of-unity
 *      Wendland-C2 RBF field so hilar junctions stay seamlessly attached with zero kinks.
 *
 * Strictly topology-preserving (`morph=1, rig=1`) and compatible with both FULL and CENSORED builds.
 */
#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

struct OrganShiftRecord {
  std::string name;
  std::array<float, 3> centroid_before{};
  std::array<float, 3> centroid_after{};
  std::array<float, 3> delta_m{};
  float volume_before_m3 = 0.0f;
  float volume_after_m3 = 0.0f;
};

struct VisceralPackingOptions {
  int pbd_iterations = 6;                // Coupled multi-organ PBD relaxation passes
  float min_organ_gap_mm = 0.8f;         // Minimum separation between distinct neighboring organs
  float min_bone_gap_mm = 1.5f;          // Minimum clearance from ribs, sternum, spine, and pelvis
  bool preserve_organ_volume = true;     // Signed-volume conservation via smooth free-surface bulge
  float max_volume_drift_01 = 0.08f;     // Target volume retention floor (>= 92% when cavity permits)
  bool retarget_vascular_hila = true;    // Smooth C2 deformation of vessels/nerves/bronchi/ureters
  float hilum_capture_radius_mm = 28.0f; // Full 1.0 hilum-lock radius around organ surface
  float hilum_falloff_radius_mm = 115.0f;// Smooth Wendland-C2 falloff radius to zero along trunk
  bool recompute_normals = true;         // Recompute smooth vertex normals on modified meshes
};

struct VisceralPackingReport {
  bool valid = false;
  size_t organs_processed = 0u;
  size_t organ_pairs_tested = 0u;
  size_t organ_organ_contacts_before = 0u;
  size_t organ_organ_contacts_after = 0u;
  size_t organ_bone_contacts_before = 0u;
  size_t organ_bone_contacts_after = 0u;
  float min_volume_retention_01 = 1.0f;
  float max_organ_shift_mm = 0.0f;
  size_t vascular_parts_retargeted = 0u;
  size_t vascular_verts_retargeted = 0u;
  float max_hilum_follow_mm = 0.0f;
  size_t non_finite_verts = 0u;
};

/// Snapshots visceral organ centroids and signed 3D volumes prior to cavity warp or shell adaptation
/// so `solve_visceral_inter_organ_packing` can couple vascular hila to cumulative organ displacement.
[[nodiscard]] std::vector<OrganShiftRecord> snapshot_visceral_organ_states(
    const ProceduralSkeleton& skel);

/// Solves coupled multi-organ and organ-to-bone contacts with biomechanical compliance weights,
/// preserves closed-mesh signed organ volume via free-surface compensation, and smoothly retargets
/// supplying vascular, neural, lymphatic, bronchial, and ureteral conduits to shifted organ hila.
[[nodiscard]] VisceralPackingReport solve_visceral_inter_organ_packing(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const std::vector<OrganShiftRecord>& prior_shifts = {},
    const VisceralPackingOptions& opt = {});

}  // namespace bs::anatomy
