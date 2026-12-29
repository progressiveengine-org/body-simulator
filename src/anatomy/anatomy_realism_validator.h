// SPDX-License-Identifier: AGPL-3.0-only
/**
 * SOTA Anatomical & Craniofacial Realism Validator (`bs_anatomy`, C++26).
 *
 * Systemically audits synthesized human head/face and extremity meshes against physical,
 * differential-geometric, and clinical anthropometric laws (Farkas 1994 / ISO 7250 adult
 * bounds) so unphysical surface defects CANNOT silently pass into renders or releases:
 *   1. Polar Cylindrical Cross-Section Wave & Rollercoaster Scanner (exact Moller-Trumbore
 *      outermost ray-triangle intersections along horizontal cheek, temple/forehead, occiput,
 *      and vertical paramedian jaw/chin profiles -> catches "rollercoaster cheeks", buccal
 *      scoops, supra-auricular temple bumps, horizontal chin shelves & pre-auricular cliffs!).
 *   2. Smooth-Zone Dihedral Crease & Folded-Triangle Detector (bounded triangle-to-triangle
 *      dihedral angles & 1-ring signed Laplacian relief strictly inside smooth anatomical zones
 *      while respecting legitimate high-curvature eyelids, lips, nostrils, ears & geriatric age).
 *   3. Surface-Geodesic vs Euclidean Through-Distance Tortuosity Ratio (`L_geo / L_euc`)
 *      detecting hidden folds, accordion pleats, and pinched skin ledges.
 *   4. Clinical Craniofacial Anthropometry (IPD, glabella-occiput AP depth, biparietal width,
 *      cephalic index, cranial vault height above eye, chin height below eye).
 *   5. Bilateral Resting Symmetry Audit (`|r(+theta, y) - r(-theta, y)|` across L/R face).
 *   6. Bidirectional Multi-Mesh Anatomical Seam Continuity (`Skin_HeadFace <-> Skin_IntegumentTorso`,
 *      `Skin_Hands <-> Skin_IntegumentLimbs`, `Skin_Feet <-> Skin_IntegumentLimbs` — BOTH directions
 *      so overhanging forearm cuffs & open wrist/ankle rims are caught automatically!).
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

enum class RealismSeverity : uint8_t {
  Pass = 0u,
  Warning = 1u,
  Error = 2u,
};

enum class RealismIssueKind : uint8_t {
  NonFiniteGeometry = 0u,
  CheekRollercoasterWave = 1u,
  TempleOrForeheadWave = 2u,
  JawOrChinShelf = 3u,
  SmoothZoneCrease = 4u,
  FoldedSmoothTriangle = 5u,
  ExcessiveSurfaceTortuosity = 6u,
  AnthropometryOutOfBounds = 7u,
  BilateralAsymmetry = 8u,
  AnatomicalSeamGap = 9u,
  NasalDorsumDeformity = 10u,
  BodyLimbSurfaceDefect = 11u,
  ClothingSurfaceDefect = 12u,
};

struct RealismIssue {
  RealismIssueKind kind = RealismIssueKind::SmoothZoneCrease;
  RealismSeverity severity = RealismSeverity::Warning;
  std::string zone_name;
  std::string message;
  float measured_value = 0.0f;
  float limit_value = 0.0f;
  std::string units;
  std::array<float, 3> worst_pos_m{0.0f, 0.0f, 0.0f};
};

struct AnatomyRealismOptions {
  bool check_polar_waves = true;        // Moller-Trumbore cheek/temple/occiput/jaw wave scanner
  bool check_smooth_creases = true;     // Smooth-zone dihedral crease & Laplacian spike audit
  bool check_surface_tortuosity = true; // Local geodesic/Euclidean surface distortion audit
  bool check_anthropometry = true;      // Clinical adult cranial/facial through-distance bounds
  bool check_bilateral_symmetry = true; // L/R resting facial symmetry (skip on asymmetric smirk/pose!)
  bool check_seam_continuity = true;    // Bidirectional neck, L/R wrist & L/R ankle seam audit
  bool check_body_limbs = true;         // Full-body limb bilateral symmetry & torso/limb spike guard
  bool allow_asymmetric_expression = false;
  bool emit_console_report = false;
  std::string context_label = "Subject";
};

struct AnatomyRealismReport {
  bool audited_face = false;
  bool audited_seams = false;
  bool valid_realism = true;            // True iff zero RealismSeverity::Error issues!
  float realism_score_0_100 = 100.0f;   // Composite [0..100] anatomical surface realism score

  // 1. Polar Cylindrical Cross-Section Wave & Rollercoaster metrics (mm)
  float cheek_local_dip_mm = 0.0f;      // Local 12-deg horizontal cheek concave trough depth
  float cheek_wave_d2_mm = 0.0f;        // Max horizontal 2nd-difference wave oscillation on cheeks
  float cheek_vert_dip_mm = 0.0f;       // Local 12-mm vertical cheek trough depth (catches horizontal cheek trenches!)
  float cheek_vert_d2_mm = 0.0f;        // Max vertical 2nd-difference oscillation on cheeks
  float nasal_dorsum_dip_mm = 0.0f;     // Local 8-mm sagittal nasal bridge concavity (catches boxer saddle-nose craters!)
  float nasal_dorsum_d2_mm = 0.0f;      // Max sagittal 2nd-difference kink along nasal dorsum
  float temple_wave_d2_mm = 0.0f;       // Max 2nd-difference wave oscillation on temples/forehead
  float occiput_wave_d2_mm = 0.0f;      // Max 2nd-difference wave oscillation on posterior cranium
  float jaw_shelf_dip_mm = 0.0f;        // Max vertical concave dip/shelf on chin/mandible
  float preauricular_step_mm = 0.0f;    // Max 2-deg step jump directly anterior to ear helix

  // 2. Smooth-Zone Differential Geometry metrics
  float cheek_max_dihedral_deg = 0.0f;
  float forehead_temple_max_dihedral_deg = 0.0f;
  float jaw_chin_max_dihedral_deg = 0.0f;
  float occiput_max_dihedral_deg = 0.0f;
  float smooth_max_laplacian_mm = 0.0f;
  size_t smooth_folded_triangles = 0u;
  size_t non_finite_verts = 0u;

  // 3. Surface-Geodesic vs Euclidean Through-Distance Tortuosity (`L_geo / L_euc`)
  float cheek_max_tortuosity = 1.0f;
  float jaw_max_tortuosity = 1.0f;

  // 4. Clinical Craniofacial Through-Distance Anthropometry (mm / index)
  float interpupillary_dist_mm = 0.0f;
  float cranial_ap_depth_mm = 0.0f;     // Glabella-to-opisthocranion AP depth
  float cranial_width_mm = 0.0f;        // Biparietal cranial width (excluding ears)
  float cephalic_index = 0.0f;          // (cranial_width / cranial_ap_depth) * 100
  float crown_above_eye_mm = 0.0f;      // Vertex height above eye axis
  float chin_below_eye_mm = 0.0f;       // Menton depth below eye axis

  // 5. Bilateral Resting Facial Symmetry (mm)
  float bilateral_cheek_rms_mm = 0.0f;
  float bilateral_cheek_max_mm = 0.0f;

  // 6. Bidirectional Multi-Mesh Anatomical Seam Continuity (mm)
  float neck_seam_max_gap_mm = 0.0f;
  float wrist_l_max_gap_mm = 0.0f;
  float wrist_r_max_gap_mm = 0.0f;
  float ankle_l_max_gap_mm = 0.0f;
  float ankle_r_max_gap_mm = 0.0f;

  // 7. Full-Body Torso & Limb Smoothness + Bilateral Symmetry metrics (mm)
  float body_limb_asym_mm = 0.0f;       // Max L/R resting leg radial asymmetry across thigh/knee/calf
  float body_max_spike_mm = 0.0f;       // Max 1-ring Laplacian spike on smooth torso/limb skin surfaces

  size_t error_count = 0u;
  size_t warning_count = 0u;
  std::vector<RealismIssue> issues;
};

/// Audits craniofacial surface smoothness, rollercoaster wave patterns, geodesic-vs-through-distance
/// distortion, clinical anthropometry, bilateral symmetry, and bidirectional neck/wrist/ankle seams.
[[nodiscard]] AnatomyRealismReport audit_anatomy_realism(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const AnatomyRealismOptions& opt = {});

/// Optional non-destructive C2 smooth-zone realism guard: when `audit_anatomy_realism` detects
/// local unphysical creases/spikes strictly inside smooth facial zones (cheeks/temples/jaw/occiput),
/// applies damped tangential-preserving Taubin smoothing ONLY to the flagged smooth-zone vertices
/// (0.0000 mm shift on clean faces, eyelids, lips, nostrils, ears, and neck collar; preserves `morph=1, rig=1`).
/// Returns the number of smooth-zone vertices smoothed.
size_t apply_smooth_zone_realism_guard(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    int max_passes = 3);

struct ClothingRealismReport {
  bool valid_clothing = true;           // True iff zero RealismSeverity::Error clothing issues!
  float clothing_score_0_100 = 100.0f;  // Composite [0..100] draped cloth smoothness score
  size_t layers_audited = 0u;
  size_t non_finite_verts = 0u;
  size_t inverted_triangles = 0u;       // Main-shell faces flipped opposite adjacent face normals
  float crumple_edge_pct = 0.0f;        // % of interior main-shell edges with dihedral > 65 deg
  float extreme_crumple_110_pct = 0.0f; // % of interior main-shell edges with origami fold > 110 deg
  float max_shell_dihedral_deg = 0.0f;
  float max_cloth_spike_mm = 0.0f;      // Max 1-ring Laplacian tent-spike on interior cloth shell
  size_t error_count = 0u;
  size_t warning_count = 0u;
  std::vector<RealismIssue> issues;
};

/// Audits draped cloth shells (`Clothing_BaseLayer`, `Clothing_LowerLayer`, `Clothing_OuterLayer`)
/// for origami paper-fins, extreme dihedral crumples, inverted triangles, and tent spikes.
[[nodiscard]] ClothingRealismReport audit_clothing_realism(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const std::string& context_label = "Subject",
    bool emit_console_report = false);

}  // namespace bs::anatomy
