// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Anatomically Layered Soft-Tissue Incision, Laceration & Langer-Line Retraction Geometry Engine
 * (`bs_anatomy`, C++20).
 *
 * Implements physically and anatomically grounded cutaneous and deep soft-tissue incisions:
 *   1. Regional Langer's lines (Relaxed Skin Tension Lines) tangent and dermal pre-tension
 *      field (`evaluate_langer_tension`) across 12 adult anatomical regions plus coordinate
 *      auto-inference, with chronological elastin degradation across adult age 18..95 years.
 *   2. Multi-layer adult tissue stratigraphy (`evaluate_tissue_stratigraphy`) from epidermis
 *      through papillary/reticular dermis, subcutaneous adipose, superficial & deep fascia,
 *      skeletal muscle, and periosteum/bone, modulated by region, age, and adiposity.
 *   3. Anisotropic Langer-coupled gaping biomechanics (perpendicular cuts gape ~2.5-3.5x wider
 *      than parallel cuts), acute tip tapering, asymmetric blade-bevel flap undermining,
 *      jagged laceration micro-scalloping, pose tensile strain opening, and surgical closure.
 *   4. Manifold topological skin mesh splitting (zero T-junctions, zero overlap, zero holes)
 *      with C2-smooth surrounding elastic skin retraction and lip eversion.
 *   5. Watertight multi-strata interior wound cavity mesh (`wound_interior_mesh`) with
 *      per-vertex anatomical material IDs (`BoneMaterialKind`), stratum tags, base colors,
 *      3D subcutaneous fat-lobule micro-bump relief, and lumen-facing outward normals.
 *   6. Depth-stratified transected micro-vascular emitter placement (`IncisionVesselSite`:
 *      avascular epidermis -> dermal capillaries -> subcutaneous venules -> deep arterioles)
 *      and per-vertex host-skin periwound erythema & wetness seed masks for direct coupling
 *      with `WoundHemostasisSolver` and `BioFluidSolver`.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "anatomy/skeleton_mesh.h"

namespace bs::anatomy {

/// Major adult anatomical regions governing Langer's lines, resting tension, and stratigraphy.
enum class AnatomicalCutRegion : uint8_t {
  GenericAuto = 0u,
  Forearm = 1u,
  UpperArm = 2u,
  AnteriorThigh = 3u,
  PosteriorThigh = 4u,
  LowerLeg = 5u,
  Abdomen = 6u,
  Chest = 7u,
  Back = 8u,
  Face = 9u,
  Neck = 10u,
  Hand = 11u,
  Foot = 12u,
};

/// Canonical anatomical tissue strata exposed progressively by soft-tissue incision depth.
enum class TissueStratumKind : uint8_t {
  Epidermis = 0u,
  PapillaryDermis = 1u,
  ReticularDermis = 2u,
  SubcutaneousAdipose = 3u,
  SuperficialFascia = 4u,
  DeepFascia = 5u,
  SkeletalMuscle = 6u,
  PeriosteumBone = 7u,
};

/// Number of canonical tissue strata in `TissueStratumKind`.
constexpr uint32_t kTissueStratumCount = 8u;

/// Transected micro-vascular vessel classification spawned along incised wound walls.
enum class IncisionVesselKind : uint8_t {
  Capillary = 0u,
  Venule = 1u,
  Arteriole = 2u,
};

/// Evaluated local Langer cleavage line tangent and resting dermal pre-tension.
struct LangerTensionSample {
  std::array<float, 3> langer_tangent{0.0f, 1.0f, 0.0f};  // Unit tangent along local RSTL / Langer line
  float resting_tension_n_m = 28.0f;                      // Baseline dermal pre-tension (N/m)
  float anisotropy_kappa = 2.25f;                         // Gaping anisotropy coefficient (1 + kappa * sin^2 theta)
  float elastin_recoil_01 = 0.95f;                        // Age-modulated dermal elastin recoil [0..1]
  AnatomicalCutRegion resolved_region = AnatomicalCutRegion::Forearm;
};

/// Anatomically calibrated tissue layer thicknesses and cumulative depths from skin surface (mm).
struct TissueStratigraphy {
  AnatomicalCutRegion region = AnatomicalCutRegion::Forearm;

  // Individual layer thicknesses (mm)
  float epidermis_thickness_mm = 0.10f;
  float papillary_dermis_thickness_mm = 0.34f;
  float reticular_dermis_thickness_mm = 1.11f;
  float subcutaneous_adipose_thickness_mm = 3.80f;
  float superficial_fascia_thickness_mm = 0.50f;
  float deep_fascia_thickness_mm = 0.80f;
  float skeletal_muscle_thickness_mm = 18.0f;

  // Cumulative end depths measured inward from skin surface (mm)
  float epidermis_end_mm = 0.10f;
  float papillary_dermis_end_mm = 0.44f;
  float reticular_dermis_end_mm = 1.55f;
  float subcutaneous_adipose_end_mm = 5.35f;
  float superficial_fascia_end_mm = 5.85f;
  float deep_fascia_end_mm = 6.65f;
  float skeletal_muscle_end_mm = 24.65f;
};

/// Complete geometric, anatomical, and biomechanical specification for a soft-tissue incision.
struct SoftTissueIncisionSpec {
  std::vector<std::array<float, 3>> polyline_world;  // 2+ 3D control points on/near skin (meters)
  AnatomicalCutRegion region = AnatomicalCutRegion::GenericAuto;
  float max_depth_mm = 6.0f;           // Peak cut depth (mm): 0.05 scratch .. 18+ deep surgical
  float taper_fraction = 0.18f;        // Smooth entry/exit depth taper fraction [0.05..0.48]
  float bevel_angle_deg = 0.0f;        // Blade inclination vs normal (deg): 0=perp, +-35=beveled flap
  float edge_irregularity = 0.0f;      // [0..1]: 0=clean scalpel, 0.3..1.0=jagged blunt laceration
  float pose_stretch_strain = 0.0f;    // Local mechanical tensile strain across cut (e.g. -0.2..+0.6)
  float closure_factor = 0.0f;         // [0..1] surgical approximation (0=open, 1=closed sutured seam)
  float age_years = 30.0f;             // Adult age [18..95] modulating dermal thickness & elastin
  float adiposity_factor = 1.0f;       // [0.5..2.0] modulating subcutaneous adipose layer thickness
  uint32_t station_count = 48u;        // Resampled stations along cut (clamped [24..96])
  uint32_t seed = 1337u;               // Deterministic seed for laceration scalloping & fat lobules
  std::string incision_name = "SoftTissueIncision";
};

/// Per-vertex anatomical metadata for `wound_interior_mesh` (POD, 1:1 with interior vertices).
struct IncisionStratumTag {
  TissueStratumKind stratum = TissueStratumKind::Epidermis;
  BoneMaterialKind material_kind = BoneMaterialKind::HumanSkin;
  float depth_mm = 0.0f;
  float depth_fraction_01 = 0.0f;
  float station_t = 0.0f;
  int8_t wall_side = 0;  // -1=right (-binormal), 0=wound bed/tip, +1=left (+binormal)
  std::array<float, 3> base_color_rgb{0.76f, 0.56f, 0.45f};
  float wetness_weight_01 = 0.0f;
  float vascularity_weight_01 = 0.0f;
  float roughness_01 = 0.45f;
};

/// Retracted epidermal rim vertex linking `split_skin_mesh` and `wound_interior_mesh` (POD).
struct IncisionRimVertex {
  uint32_t skin_vertex_index = 0u;
  uint32_t interior_vertex_index = 0u;
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> rest_position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};
  float retraction_mm = 0.0f;
  float eversion_mm = 0.0f;
  float station_t = 0.0f;
  int8_t wall_side = 0;  // -1=right rim, +1=left rim, 0=shared acute tip
};

/// Transected micro-vascular bleeding emitter placed along an incised wound wall (POD).
struct IncisionVesselSite {
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};  // World-space emitter origin (meters)
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};    // Unit exit vector pointing into wound lumen
  IncisionVesselKind vessel_kind = IncisionVesselKind::Capillary;
  float lumen_diameter_mm = 0.015f;
  float depth_mm = 0.0f;
  float station_t = 0.5f;
  int8_t wall_side = 1;  // -1=right wall, +1=left wall, 0=wound bed
  TissueStratumKind stratum = TissueStratumKind::PapillaryDermis;
  float baseline_pressure_mmhg = 25.0f;
  float oxygen_saturation_01 = 0.85f;
};

/// Resampled biomechanical station along the incision path (`s in [0, 1]`).
struct IncisionStationSample {
  float station_t = 0.0f;
  std::array<float, 3> surface_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> surface_normal{0.0f, 1.0f, 0.0f};
  std::array<float, 3> tangent{0.0f, 1.0f, 0.0f};
  std::array<float, 3> binormal{1.0f, 0.0f, 0.0f};
  std::array<float, 3> langer_tangent{0.0f, 1.0f, 0.0f};
  float langer_angle_rad = 0.0f;
  float resting_tension_n_m = 25.0f;
  float depth_mm = 0.0f;
  float half_gape_left_mm = 0.0f;
  float half_gape_right_mm = 0.0f;
  float total_gape_mm = 0.0f;
  float eversion_mm = 0.0f;
  float undermine_left_mm = 0.0f;
  float undermine_right_mm = 0.0f;
};

/// Complete output of `apply_soft_tissue_incision`: split skin mesh, watertight interior wound
/// cavity, per-vertex stratum metadata, retracted rim linkage, vessel emitters, and skin masks.
struct SoftTissueIncisionResult {
  bool valid = false;
  AnatomicalCutRegion resolved_region = AnatomicalCutRegion::Forearm;
  TissueStratigraphy stratigraphy{};

  ProceduralBoneMesh split_skin_mesh{};
  ProceduralBoneMesh wound_interior_mesh{};

  std::vector<IncisionStratumTag> interior_vertex_tags;  // 1:1 with wound_interior_mesh vertices
  std::vector<IncisionRimVertex> left_rim_vertices;
  std::vector<IncisionRimVertex> right_rim_vertices;
  std::vector<IncisionVesselSite> vessel_sites;

  // Per-vertex host skin masks (1:1 with split_skin_mesh vertices)
  std::vector<float> periwound_erythema;
  std::vector<float> wetness_seed;

  std::vector<IncisionStationSample> stations;

  // Summary biomechanical & geometric diagnostics
  float incision_length_mm = 0.0f;
  float max_depth_mm = 0.0f;
  float max_gape_width_mm = 0.0f;
  float mean_gape_width_mm = 0.0f;
  float mean_langer_angle_deg = 0.0f;
  float max_undermine_left_mm = 0.0f;
  float max_undermine_right_mm = 0.0f;
  float rim_roughness_rms_mm = 0.0f;
  float wound_surface_area_mm2 = 0.0f;
  float wound_volume_mm3 = 0.0f;
  uint32_t split_triangle_count = 0u;
  uint32_t capillary_count = 0u;
  uint32_t venule_count = 0u;
  uint32_t arteriole_count = 0u;
  std::array<uint32_t, kTissueStratumCount> stratum_vertex_counts{};

  [[nodiscard]] bool has_stratum(TissueStratumKind stratum) const noexcept {
    const uint32_t idx = static_cast<uint32_t>(stratum);
    return idx < kTissueStratumCount && stratum_vertex_counts[idx] > 0u;
  }
};

/// Infers the most likely adult anatomical region from canonical world coordinates (meters, Y-up)
/// and local outward surface normal. Handles both floor-grounded (`y in [0, 1.75]`) and
/// pelvis-centered (`y in [-0.91, 0.77]`) frames.
[[nodiscard]] AnatomicalCutRegion infer_anatomical_cut_region(
    const std::array<float, 3>& world_pos,
    const std::array<float, 3>& surface_normal) noexcept;

/// Evaluates the anatomical Langer's lines (RSTL) unit tangent and baseline dermal pre-tension
/// at `world_pos` with outward `surface_normal` for `region` and adult `age_years` (`18..95`).
[[nodiscard]] LangerTensionSample evaluate_langer_tension(
    const std::array<float, 3>& world_pos,
    const std::array<float, 3>& surface_normal,
    AnatomicalCutRegion region,
    float age_years = 30.0f) noexcept;

/// Evaluates anatomically calibrated adult soft-tissue layer thicknesses and cumulative depths (mm).
[[nodiscard]] TissueStratigraphy evaluate_tissue_stratigraphy(
    AnatomicalCutRegion region,
    float age_years = 30.0f,
    float adiposity_factor = 1.0f) noexcept;

/// Classifies the anatomical tissue stratum exposed at `depth_mm` below the epidermal surface.
[[nodiscard]] TissueStratumKind classify_stratum_at_depth(
    const TissueStratigraphy& strat,
    float depth_mm) noexcept;

/// Maps a soft-tissue stratum to its canonical rendering `BoneMaterialKind`.
[[nodiscard]] BoneMaterialKind stratum_to_material_kind(TissueStratumKind stratum) noexcept;

/// Returns the anatomical linear-sRGB base color for a tissue stratum.
[[nodiscard]] std::array<float, 3> stratum_base_color_rgb(TissueStratumKind stratum) noexcept;

/// Human-readable ASCII name for a `TissueStratumKind`.
[[nodiscard]] const char* tissue_stratum_name(TissueStratumKind stratum) noexcept;

/// Human-readable ASCII name for an `AnatomicalCutRegion`.
[[nodiscard]] const char* anatomical_cut_region_name(AnatomicalCutRegion region) noexcept;

/// Splits `input_skin_mesh` topologically along `spec.polyline_world`, applies anisotropic
/// Langer-line elastic retraction & margin eversion, synthesizes a watertight multi-strata
/// interior wound cavity mesh, computes periwound erythema/wetness masks, and places
/// depth-coupled transected micro-vascular bleeding sites.
[[nodiscard]] SoftTissueIncisionResult apply_soft_tissue_incision(
    const ProceduralBoneMesh& input_skin_mesh,
    const SoftTissueIncisionSpec& spec);

}  // namespace bs::anatomy
