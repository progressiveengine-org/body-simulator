// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Internal Cavity BioFluid Volumes, Gravity-Aligned Menisci & Peristaltic GI Luminal Content System
 * (`bs_anatomy`, C++23/C++26, strictly adults 18-95y).
 *
 * Synthesizes physically grounded, strictly contained 3D internal biofluid volumes inside live
 * hollow anatomical cavities of `ProceduralSkeleton`:
 *   - Stomach (`Organ_Stomach` / `Organ_UpperGI`): Gastric juice pool (`BioFluid_Gastric`) +
 *     complementary superior air fundus bubble (`BioFluid_GastricAirBubble`), tilted 1:1 with
 *     arbitrary world `gravity_dir`.
 *   - Urinary Bladder (`Organ_UrinaryBladder` / `Organ_UretersBladder`): Osmolarity-calibrated
 *     urine volume (`BioFluid_BladderUrine`) with gravity-leveled free surface and concave
 *     capillary meniscus rim.
 *   - Gallbladder (`Organ_Gallbladder` / `Organ_GallbladderBiliary`): Gravity-leveled bile
 *     reservoir (`BioFluid_Bile`).
 *   - Small & Large Intestine (`Organ_SmallIntestine`, `Organ_LargeIntestine`): Peristaltic
 *     luminal chyme and colonic content (`BioFluid_IntestinalContent`) modulated continuously by
 *     Bristol Stool Scale 1.0..7.0 (discrete hard pellets at 1 -> cohesive cylinder at 4 ->
 *     soft blobs at 5-6 -> gravity-leveled watery diarrhea slurry at 7).
 *   - Nasal Sinuses / Vestibule (`Nasal_*`) & Oral Cavity (`Oral_*`): Maxillary/sinus exudate
 *     (`BioFluid_NasalMucus`) and sublingual salivary pool (`BioFluid_OralSaliva`).
 *   - Vascular & Lymphatic Luminal Columns: Diagnostic arterial/venous blood and thoracic/lacteal
 *     chyle luminal summary, plus optional cutaway luminal fluid plugs.
 *   - FULL edition only (`BS_EDITION_FULL == 1`): Vaginal canal & vestibular reservoir
 *     (`BioFluid_VaginalPool`) and optional uterine menstrual pool (`BioFluid_UterineMenstrualPool`),
 *     gravity-oriented so standing gravity directs overflow toward the vestibular introitus emitter.
 *
 * Multi-threaded via `bs::parallel_for` / `bs::parallel_for_range` (`src/core/parallel_for.h`).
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

/// Canonical internal cavity biofluid compartment identifiers.
enum class CavityFluidKind : uint8_t {
  GastricJuice = 0u,
  GastricAirBubble = 1u,
  BladderUrine = 2u,
  GallbladderBile = 3u,
  SmallIntestineChyme = 4u,
  LargeIntestineContent = 5u,
  OralSaliva = 6u,
  NasalSinusMucus = 7u,
  VascularBlood = 8u,
  LymphaticChyle = 9u,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  VaginalCanalFluid = 10u,
  UterineMenstrualPool = 11u,
#endif
};

/// Physiological and physical state parameters driving all internal cavity biofluids.
struct CavityFluidSpec {
  // World-space unit gravity direction (automatically normalized; default standing -Y).
  // Standing = (0, -1, 0), leaning forward = (0, -0.707, -0.707), supine = (0, 0, -1).
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};

  // Stomach (`Organ_Stomach` / `Organ_UpperGI`)
  float gastric_fill_01 = 0.35f;         // [0..1] volumetric fill fraction of gastric lumen
  float gastric_ph = 2.0f;               // [1.2..6.5] fasting ~1.7, postprandial buffered ~3.5-4.5

  // Urinary Bladder (`Organ_UrinaryBladder` / `Organ_UretersBladder`)
  float bladder_fill_01 = 0.45f;         // [0..1] volumetric fill fraction of bladder lumen
  float urine_osmolarity_mosm_kg = 580.0f;  // [50..1200] mOsm/kg (dilute ~120 .. concentrated ~1100)

  // Gallbladder (`Organ_Gallbladder` / `Organ_GallbladderBiliary`)
  float gallbladder_fill_01 = 0.65f;     // [0..1] fasting ~0.75, postprandial CCK emptied ~0.25

  // Small & Large Intestine (`Organ_SmallIntestine`, `Organ_LargeIntestine`)
  float bristol_scale_1to7 = 4.0f;       // [1.0..7.0] 1=hard pellets, 4=cohesive cylinder, 7=watery diarrhea
  float small_intestine_fill_01 = 0.45f; // [0..1] jejuno-ileal liquid chyme luminal fill
  float large_intestine_fill_01 = 0.50f; // [0..1] colonic content luminal fill
  float peristalsis_phase_01 = 0.0f;     // [0..1) traveling peristaltic & haustral wave phase

  // Nasal Sinuses / Vestibule (`Nasal_*`) & Oral Cavity (`Oral_*`)
  float rhinitis_01 = 0.0f;              // [0..1] sinonasal mucosal exudate & sinus fluid severity
  float sinus_fluid_override_01 = -1.0f; // >= 0 overrides auto sinus level derived from `rhinitis_01`
  float oral_hydration_01 = 0.85f;       // [0..1] sublingual salivary pool hydration (0.15 xerostomia .. 1.0 full)

  // Free-surface capillary micro-ripples (cardiac/respiratory micro-agitation)
  float ripple_time_s = 0.0f;            // Phase time in seconds for deterministic micro-ripples
  float ripple_amplitude_mm = 0.16f;     // [0..0.45] mm gentle capillary free-surface ripple amplitude

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Female pelvic reservoir & endocervical/menstrual physiology (FULL edition only)
  float arousal_01 = 0.0f;               // [0..1] endocervical & vaginal transudate secretion
  float menstrual_01 = 0.0f;             // [0..1] menstrual effluent (vaginal reservoir & uterine cavity)
#endif
};

/// Build, wall-inset, tessellation, and diagnostic options for internal cavity biofluids.
struct CavityFluidOptions {
  bool include_gastric = true;
  bool include_gastric_air_bubble = true;
  bool include_bladder = true;
  bool include_gallbladder = true;
  bool include_small_intestine = true;
  bool include_large_intestine = true;
  bool include_oral_saliva = true;
  bool include_nasal_mucus = true;
  bool include_vascular_lymphatic_summary = true;
  bool emit_vascular_luminal_plugs = false;  // Optional cutaway blood & chyle luminal plugs

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  bool include_vaginal_pool = true;
  bool include_uterine_menstrual_pool = false;
  float vaginal_wall_thickness_m = 0.0025f;
#endif

  // Visceral wall thickness insets (meters) so fluid stays strictly inside the inner lumen wall
  float default_wall_thickness_m = 0.0030f;
  float stomach_wall_thickness_m = 0.0035f;
  float bladder_wall_thickness_m = 0.0032f;
  float gallbladder_wall_thickness_m = 0.0025f;
  float intestine_wall_thickness_m = 0.0026f;
  float sinus_wall_thickness_m = 0.0012f;

  // Concave capillary meniscus geometry along inner wetted wall boundary
  float meniscus_height_mm = 1.25f;      // Clamped to physiological [0.8..1.8] mm wetting rim
  float capillary_length_mm = 2.71f;     // Physical aqueous capillary decay length sqrt(gamma/(rho*g))
  int cap_radial_rings = 6;              // Concentric free-surface tessellation rings
  bool audit_containment = true;         // Exact BVH wall poke-through verification per cavity
};

/// Request parameters for the standalone exact gravity-aligned cavity slicer & meniscus generator.
struct CavitySliceRequest {
  float fill_fraction_01 = 0.50f;        // [0..1] target volumetric fill fraction of inner lumen
  float wall_thickness_m = 0.0030f;      // Inward normal wall inset (e.g. 0.0025..0.0040 m)
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};
  float meniscus_height_mm = 1.25f;      // Upward-curving concave rim height (+0.8..1.8 mm)
  float capillary_length_mm = 2.71f;     // Exponential inward decay length of meniscus profile
  float ripple_amplitude_mm = 0.16f;     // Gentle free-surface micro-ripple amplitude (mm)
  float ripple_phase_rad = 0.0f;         // Deterministic ripple wave phase (radians)
  int cap_radial_rings = 6;              // Concentric cap tessellation rings (>= 3)
  bool emit_complementary_air_dome = false;  // When true, builds complementary air bubble above free surface
  bool audit_containment = true;         // Runs parallel exact outer-shell BVH containment check
  BoneMaterialKind fluid_material = BoneMaterialKind::ReproductiveFollicleFluid;
  float fluid_hounsfield_units = 10.0f;
  std::string output_name = "BioFluid_Cavity";
  std::string output_fma_id = "FMA:BioFluid";
  uint8_t joint_id_a = 1u;               // RigJointId::Lumbar default
  uint8_t joint_id_b = 2u;               // RigJointId::Thorax default
  float joint_weight_a = 0.5f;
};

/// Output mesh and exact volumetric/geometric telemetry from `slice_cavity_fluid_mesh`.
struct CavitySliceResult {
  bool valid = false;
  ProceduralBoneMesh fluid_mesh{};
  ProceduralBoneMesh air_dome_mesh{};    // Populated if `emit_complementary_air_dome` is true
  float outer_shell_volume_ml = 0.0f;
  float inner_lumen_volume_ml = 0.0f;
  float target_fluid_volume_ml = 0.0f;
  float actual_fluid_volume_ml = 0.0f;
  float volume_error_pct = 0.0f;         // Relative volume error (%) vs target lumen fill
  float air_bubble_volume_ml = 0.0f;
  float free_surface_plane_h_m = 0.0f;   // Signed height dot(p, -gravity_dir) of interior free surface
  float meniscus_rim_height_mm = 0.0f;   // Realized concave meniscus climb above interior plane (mm)
  std::array<float, 3> lumen_centroid_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> fluid_centroid_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> air_centroid_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> effective_gravity_dir{0.0f, -1.0f, 0.0f};
  float max_poke_mm = 0.0f;              // Max protrusion outside enclosing outer shell (target <= 0.05 mm)
  float min_wall_clearance_mm = 0.0f;    // Minimum inward clearance to outer shell (mm)
  size_t non_finite_verts = 0u;
};

/// Continuous Bristol Stool Scale (1.0..7.0) and peristaltic GI luminal rheology metrics.
struct GiLuminalMetrics {
  float bristol_scale_1to7 = 4.0f;
  float water_fraction_01 = 0.74f;       // ~0.55 (Bristol 1) .. ~0.74 (Bristol 4) .. ~0.93 (Bristol 7)
  float viscosity_pa_s = 65.0f;          // ~1200 Pa*s (hard pellets) .. ~0.015 Pa*s (watery slurry)
  float fluidity_index_01 = 0.42f;       // Smooth monotonic fluidity index [0..1]
  float gravity_slump_01 = 0.28f;        // Tendency to slump and level perpendicular to gravity [0..1]
  float surface_levelness_01 = 0.15f;    // Realized fraction of top surface aligned with -gravity_dir
  float axial_continuity_01 = 0.90f;     // Low for discrete pellets (1), high for cohesive cylinder (4)
  uint32_t discrete_bolus_count = 1u;    // High at Bristol 1 (pellets), 1 at Bristol 4 (cylinder), 1 at 7 (slurry)
  float colonic_content_volume_ml = 0.0f;
  float small_intestine_chyme_volume_ml = 0.0f;
  float max_poke_mm = 0.0f;
  std::array<float, 3> colonic_centroid_m{0.0f, 0.0f, 0.0f};
  std::string bristol_classification;
};

/// Diagnostic luminal blood & chyle column summary across detected vascular and lymphatic meshes.
struct VascularLymphaticLuminalSummary {
  size_t arterial_parts_scanned = 0u;
  size_t venous_parts_scanned = 0u;
  size_t lymphatic_parts_scanned = 0u;
  float arterial_lumen_volume_ml = 0.0f;
  float venous_lumen_volume_ml = 0.0f;
  float total_blood_lumen_volume_ml = 0.0f;
  float lymph_chyle_lumen_volume_ml = 0.0f;
  float estimated_hematocrit_01 = 0.42f;
  float chyle_lipid_opacity_01 = 0.35f;
  bool plugs_emitted = false;
};

/// Per-cavity geometric and containment audit record.
struct CavityFluidRecord {
  CavityFluidKind kind = CavityFluidKind::GastricJuice;
  std::string layer_name;
  std::string source_organ_name;
  float fill_fraction_01 = 0.0f;
  float inner_lumen_volume_ml = 0.0f;
  float target_volume_ml = 0.0f;
  float volume_ml = 0.0f;
  float volume_error_pct = 0.0f;
  float meniscus_height_mm = 0.0f;
  std::array<float, 3> centroid_m{0.0f, 0.0f, 0.0f};
  float max_poke_mm = 0.0f;
  float min_clearance_mm = 0.0f;
  size_t vertex_count = 0u;
  size_t triangle_count = 0u;
  size_t non_finite_verts = 0u;
  bool present = false;
};

/// Complete audit telemetry across all emitted `BioFluid_*` layers.
struct CavityFluidAuditReport {
  bool valid = false;
  std::array<float, 3> gravity_dir{0.0f, -1.0f, 0.0f};
  std::vector<CavityFluidRecord> cavities;
  GiLuminalMetrics gi_metrics{};
  VascularLymphaticLuminalSummary vascular_lymphatic{};

  // Gastric & urinary clinical scalars
  float gastric_ph = 2.0f;
  float gastric_air_bubble_volume_ml = 0.0f;
  std::array<float, 3> gastric_air_centroid_m{0.0f, 0.0f, 0.0f};
  float urine_osmolarity_mosm_kg = 580.0f;
  float urine_specific_gravity = 1.016f;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Gravity-oriented female pelvic reservoir & vestibular introitus overflow telemetry (FULL only)
  bool has_vaginal_pool = false;
  bool has_uterine_menstrual_pool = false;
  std::array<float, 3> vestibular_introitus_emitter_m{0.0f, 0.0f, 0.0f};
  std::array<float, 3> vestibular_overflow_dir{0.0f, -1.0f, 0.0f};
  float vestibular_overflow_drive_01 = 0.0f;
  float vaginal_pool_volume_ml = 0.0f;
  float uterine_menstrual_volume_ml = 0.0f;
#endif

  float total_fluid_volume_ml = 0.0f;
  float worst_volume_error_pct = 0.0f;
  float max_poke_mm = 0.0f;
  size_t total_biofluid_layers = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t total_non_finite_verts = 0u;
};

/// Evaluates continuous Bristol Stool Scale (1.0..7.0) rheology, water fraction, and classification.
[[nodiscard]] GiLuminalMetrics evaluate_bristol_stool_metrics(
    float bristol_scale_1to7,
    float colonic_fill_01 = 0.50f) noexcept;

/// Exact multi-threaded gravity-aligned cavity slicer & concave capillary meniscus generator.
/// Offsets `outer_cavity_mesh` inward by `req.wall_thickness_m`, runs binary search on
/// `h = dot(p, -gravity_dir)` to conserve target lumen fill volume (< 2% error), clips submerged
/// triangles, and generates a watertight tessellated cap with concave meniscus rim & micro-ripples.
[[nodiscard]] CavitySliceResult slice_cavity_fluid_mesh(
    const ProceduralBoneMesh& outer_cavity_mesh,
    const CavitySliceRequest& req);

/// Synthesizes and attaches all requested `BioFluid_*` internal cavity layers onto `skel`
/// (strictly adult 18-95y `genome`), returning exact volumetric & containment audit telemetry.
[[nodiscard]] CavityFluidAuditReport attach_biofluid_cavities_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const CavityFluidSpec& spec = {},
    const CavityFluidOptions& opt = {});

/// Audits finiteness, triangle validity, signed volumes, and centroids across all `BioFluid_*` layers.
[[nodiscard]] CavityFluidAuditReport audit_biofluid_cavities(const ProceduralSkeleton& skel);

}  // namespace bs::anatomy
