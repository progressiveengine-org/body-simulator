// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Anatomical Layer Containment & Penetration Audit Engine (`bs_anatomy`, C++26).
 *
 * Systemically detects and diagnoses geometric intersections where internal anatomical
 * structures (bones, cartilages, dentition, muscles, ligaments, vessels, nerves, lymphatics,
 * or visceral organs) protrude outside (`PokeThroughError`) or approach dangerously close
 * (`ThinClearanceWarning`, Z-fighting danger zone) to the assembled biological skin envelope
 * (`Skin_IntegumentTorso`, `Skin_IntegumentLimbs`, `Skin_IntegumentPerineal`, `Skin_HeadFace`,
 * `Skin_Hands`, `Skin_Feet`).
 *
 * TWO-PHASE DIAGNOSTIC & CONFORMAL CLEARANCE ARCHITECTURE:
 *   1. `audit_skin_containment(...)`:
 *      Computes exact Bærentzen-Aanæs angle-weighted signed distance against the CSG union of all
 *      present skin shells using a 3D spatial hash grid (plus `+X` ray-parity fallback for deep
 *      or far-outlying vertices), emitting structured engine warnings (`[CONTAINMENT ERROR]` /
 *      `[CONTAINMENT WARNING]`) with part name, vertex counts, worst depth in mm, and 3D coords.
 *   2. `enforce_skin_containment_clearance(...)`:
 *      Always runs and preserves the unfiltered `raw_before` audit first (never hides model
 *      defects), then applies a topology-preserving (`morph=1, rig=1`) C2 Wendland conformal
 *      skin clearance pass over skeletal/soft-tissue prominences and re-audits `resolved_after`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace bs::anatomy {

enum class ContainmentSeverity : uint8_t {
  Clean = 0u,
  ThinClearanceWarning = 1u,  // Inside skin, but < thin_warning_mm (WebGL2 Z-fighting risk)
  PokeThroughError = 2u,      // Vertex physically protruding outside skin envelope (> poke_tolerance_mm)
};

enum class AnatomicalLayerKind : uint8_t {
  Bone = 0u,
  Cartilage = 1u,
  Dentition = 2u,
  Muscle = 3u,
  Ligament = 4u,
  Fascia = 5u,
  Adipose = 6u,
  Vessel = 7u,
  Nerve = 8u,
  Lymphatic = 9u,
  Organ = 10u,
  Other = 11u,
};

struct PartContainmentIssue {
  std::string part_name;
  std::string nearest_skin_part;
  AnatomicalLayerKind layer_kind = AnatomicalLayerKind::Other;
  ContainmentSeverity severity = ContainmentSeverity::Clean;
  size_t total_vertices = 0u;
  size_t poke_through_vertices = 0u;
  size_t thin_clearance_vertices = 0u;
  float max_poke_mm = 0.0f;         // > 0.0 mm if vertex protrudes outside skin surface
  float min_clearance_mm = 999.0f;  // < 0.0 mm if poked outside; >= 0.0 mm if safely inside
  std::array<float, 3> worst_pos_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> worst_skin_normal{0.0f, 0.0f, 1.0f};
};

struct ContainmentAuditOptions {
  float thin_warning_mm = 1.8f;      // Warn if internal structure comes closer than 1.8 mm to skin
  float poke_tolerance_mm = 0.05f;   // 50 um numerical tolerance for poke-through error
  bool check_bones_and_cartilage = true;
  bool check_dentition = true;
  bool check_muscles_and_ligaments = true;
  bool check_organs_vessels_nerves = true;
  bool check_fascia_and_adipose = false;  // SAT is intentionally 0.65-3.8 mm under skin (audited by skin_system)
  bool allow_open_oral_aperture = false;  // True only when jaw/lips are intentionally open (e.g., tongue protrusion)
  bool emit_console_warnings = true;
  size_t max_console_lines = 16u;
  std::string context_label = "Body";
};

struct ContainmentAuditReport {
  bool has_skin_envelope = false;
  bool clean_no_poke_through = true;  // Zero PokeThroughError parts
  bool clean_all = true;              // Zero errors AND zero thin-clearance warnings
  size_t skin_parts_indexed = 0u;
  size_t skin_triangles_indexed = 0u;
  size_t parts_audited = 0u;
  size_t vertices_audited = 0u;
  size_t error_part_count = 0u;
  size_t warning_part_count = 0u;
  size_t total_poke_vertices = 0u;
  size_t total_thin_vertices = 0u;
  float global_max_poke_mm = 0.0f;
  float global_min_clearance_mm = 999.0f;
  std::vector<PartContainmentIssue> issues;  // Sorted worst-first (errors before warnings, deepest first)
};

struct ContainmentClearanceOptions {
  float target_bone_clearance_mm = 2.4f;         // Guaranteed continuous periosteal+dermal cover over bones/cartilage
  float target_soft_tissue_clearance_mm = 1.6f;  // Guaranteed cover over muscles/vessels/nerves/organs
  float body_smooth_radius_mm = 24.0f;           // C2 Wendland radial support on torso/limbs
  float head_smooth_radius_mm = 14.0f;           // Tighter C2 support on face/cranium
  float extremity_smooth_radius_mm = 9.0f;       // Tight C2 support on hands/feet digits
  float max_vertex_push_mm = 16.0f;              // Safety cap preventing runaway displacement on stray vertices
  int laplacian_smooth_iters = 2;
  int max_passes = 2;
  bool check_muscles_and_ligaments = true;
  bool check_organs_vessels_nerves = true;
  bool allow_open_oral_aperture = false;
  bool also_update_underlying_sat = true;        // Keeps SAT synced beneath adjusted torso/limb skin
  bool emit_console_warnings = true;
  size_t max_console_lines = 16u;
  std::string context_label = "Body";
};

struct ContainmentClearanceResult {
  ContainmentAuditReport raw_before{};
  ContainmentAuditReport resolved_after{};
  size_t skin_vertices_adjusted = 0u;
  float max_skin_push_mm = 0.0f;
};

/// Human-readable ASCII name for an `AnatomicalLayerKind` enum value.
[[nodiscard]] const char* anatomical_layer_kind_name(AnatomicalLayerKind kind) noexcept;

/// Prints a concise, structured `[CONTAINMENT ERROR]` / `[CONTAINMENT WARNING]` summary to stdout/stderr.
void print_containment_report(
    const ContainmentAuditReport& report,
    const std::string& context_label,
    size_t max_lines = 16u);

/// Audits all internal layers in `skel` against the assembled skin envelope without modifying geometry.
[[nodiscard]] ContainmentAuditReport audit_skin_containment(
    const ProceduralSkeleton& skel,
    const ContainmentAuditOptions& opt = {});

/// Audits raw geometry first (preserving unfiltered `raw_before`), applies C2-smooth topology-preserving
/// (`morph=1, rig=1`) conformal skin clearance over breaching bones/tissues, and re-audits `resolved_after`.
[[nodiscard]] ContainmentClearanceResult enforce_skin_containment_clearance(
    ProceduralSkeleton& skel,
    const ContainmentClearanceOptions& opt = {});

struct OrganOverlapRecord {
  std::string organ_a;
  std::string organ_b;
  size_t overlap_verts = 0u;
  float max_depth_mm = 0.0f;
};

struct InternalOrganPackingAuditOptions {
  float overlap_tolerance_mm = 1.2f;
  bool check_organ_bone = true;
  bool check_cavity_centering = true;
  bool emit_console_report = false;
};

struct InternalOrganPackingAuditReport {
  bool valid = true;
  size_t organs_audited = 0u;
  size_t organ_pairs_checked = 0u;
  size_t organ_organ_overlap_pairs = 0u;
  size_t organ_organ_overlap_verts = 0u;
  float max_organ_overlap_mm = 0.0f;
  size_t organ_bone_overlap_verts = 0u;
  float max_organ_bone_overlap_mm = 0.0f;
  float cavity_center_offset_mm = 0.0f;
  float min_rib_skin_clearance_mm = 999.0f;
  float min_viscera_skin_clearance_mm = 999.0f;
  float total_visceral_volume_liters = 0.0f;
  std::vector<OrganOverlapRecord> top_overlaps;
};

/// Audits inter-organ packing overlaps, organ-to-skeletal-cage intrusions, cavity centering symmetry,
/// rib/viscera dermal clearances, and total closed-mesh visceral volume without modifying geometry.
[[nodiscard]] InternalOrganPackingAuditReport audit_internal_organ_packing(
    const ProceduralSkeleton& skel,
    const InternalOrganPackingAuditOptions& opt = {});

}  // namespace bs::anatomy
