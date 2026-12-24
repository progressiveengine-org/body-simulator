// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Visceral Organ Engine — Wave 1: Heart, Pericardium, 4 Valves, Coronaries & Great Vessels (`bs_anatomy`).
 *
 * Evaluates the clinical CT-registered MRI `OrganAtlas` (`BORG0001`) with live Wiggers cardiac cycle
 * mechanics, 4-valve aperture kinematics, procedural micro-anatomy (Fibrous/Serous Pericardial Sac,
 * Chordae Tendineae, Ligamentum Arteriosum, Cardiac Conduction System), optional 4-chamber coronal
 * cutaway slicing, automatic thoracic cage cortical clearance, and engine-level CTR & vessel-continuity audits.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"
#include "physiology/cardiac_mechanics.h"

namespace bs::anatomy {

enum class PericardiumMode : uint8_t {
  Off = 0u,       // Exposed epicardium & coronary arterial/venous trees
  Windowed = 1u,  // Anterior surgical pericardial window revealing beating heart inside sac
  Intact = 2u,    // Closed fibrous/serous pericardial sac anchored to diaphragm & great vessel roots
};

struct CardiacOrganOptions {
  float cardiac_phase_01 = 0.85f;      // [0, 1): 0.85 = end-diastole relaxed, 0.34 = peak systole contracted
  float respiration_phase_01 = 0.25f;  // [0, 1): modulates heart rate RSA & physiological S2 split
  PericardiumMode pericardium = PericardiumMode::Off;
  bool include_great_vessels = true;
  bool include_coronaries = true;
  bool include_valves_and_chordae = true;
  bool include_internal_cavities = false;  // Exposed automatically when `coronal_cutaway = true`
  bool include_conduction_system = false;  // SA/AV nodes, internodal tracts, Bundle of His & Purkinje fibers
  bool coronal_cutaway = false;            // Opens anterior cardiac wall to inspect 4 chambers, valves & chordae
  bool enforce_thoracic_clearance = true;
  bool emit_audit_warnings = false;
  physiology::HemodynamicInput hemo{};
};

struct CardiacOrganBuildResult {
  size_t total_structures_built = 0u;
  size_t atlas_structures_built = 0u;
  size_t procedural_structures_built = 0u;
  size_t organ_mesh_parts_added = 0u;
  size_t total_vertices_added = 0u;
  size_t total_triangles_added = 0u;
  size_t thoracic_clearance_pushes = 0u;
  bool used_mri_atlas = false;
  physiology::CardiacCycleState cycle{};
};

struct OrganThoracicClearanceReport {
  size_t total_organ_verts = 0u;
  size_t penetrating_verts = 0u;
  float max_penetration_mm = 0.0f;
  float min_sternal_clearance_mm = 999.0f;
  float min_spine_clearance_mm = 999.0f;
  std::string worst_organ_part;
  std::string worst_bone_name;
};

struct CardiacTopologyAndCtrReport {
  bool valid = false;
  float heart_width_mm = 0.0f;
  float inner_thorax_width_mm = 0.0f;
  float cardiothoracic_ratio = 0.0f;       // Clinical adult normal: 0.40 .. 0.50
  float left_shift_fraction = 0.0f;        // Clinical adult normal: ~0.60 .. 0.78 to the left (+X) of midline
  std::array<float, 3> heart_centroid_m{};
  std::array<float, 3> heart_apex_m{};
  float aorta_to_valve_gap_mm = 0.0f;
  float pulmonary_to_valve_gap_mm = 0.0f;
  float svc_to_ra_gap_mm = 0.0f;
  float pulmonary_vein_to_la_gap_mm = 0.0f;
  float coronary_p95_epicardial_gap_mm = 0.0f;
};

/// Attaches Phase 4 Wave 1 Heart, Pericardium, 4 Valves, Chordae Tendineae, Coronary Trees,
/// Conduction System & Thoracic Great Vessels directly onto `skel` (`morph=1, rig=1`).
[[nodiscard]] CardiacOrganBuildResult attach_cardiac_organs_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CardiacOrganOptions& opt = {});

/// Audits that zero cardiac/great-vessel vertices intrude into Sternum, Ribs 1-12, Costal Cartilages, or Spine.
[[nodiscard]] OrganThoracicClearanceReport audit_cardiac_thoracic_clearance(
    const ProceduralSkeleton& skel,
    float penetration_tol_mm = 1.0f,
    bool emit_stderr_warnings = false);

/// Audits clinical Cardiothoracic Ratio (CTR), mediastinal left-shift, great-vessel-to-chamber continuity,
/// and epicardial coronary adhesion.
[[nodiscard]] CardiacTopologyAndCtrReport audit_cardiac_topology_and_ctr(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome);

}  // namespace bs::anatomy
