// SPDX-License-Identifier: AGPL-3.0-only
/**
 * High-resolution, anatomically accurate adult (18-95y) female external pelvic and
 * perineal soft-tissue geometry module (`bs_anatomy`).
 *
 * Strictly guarded under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`.
 * In `CENSORED` builds (`BS_EDITION_FULL == 0`), every builder and audit entry point
 * resolves to a clean, zero-warning, zero-geometry neutral no-op stub.
 *
 * Clinical morphometry references (strictly adults 18-95y):
 *   - Lloyd et al. 2005 (BJOG, n=50): labia majora/minora, clitoral glans/hood,
 *     clitoris-to-urethra distance, and perineal body length.
 *   - Kreklau et al. 2018 (BJOG, n=657): adult vulvar distributions and age involution.
 *   - PMC12941697 (2026): labia minora length/width/asymmetry meta-analysis.
 *   - Masters & Johnson / Levin: physiological erectile vasocongestion (15-35% tumescence),
 *     hood retraction, and vestibular lubrication dynamics.
 *
 * Key architectural guarantees:
 *   - 13 individually pickable, closed watertight 2-manifold sub-regions with per-vertex
 *     `PerinealSubRegion` tags and XPBD tissue compliance hints.
 *   - Exact exported 3D BioFluid PBF emitter landmarks (`PerinealFluidLandmarks`).
 *   - 100% fixed topology (`morph=1, rig=1` invariance across sex, age, BMI, arousal,
 *     and `BodyPhenotypeParams` variations).
 *   - Parallel surface evaluation and normal recomputation via `core/parallel_for.h`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

/// Vertex-level anatomical sub-region tags for picking and XPBD soft-tissue compliance.
enum class PerinealSubRegion : uint8_t {
  None = 0u,
  MonsPubis = 1u,
  LabiaMajoraL = 2u,
  LabiaMajoraR = 3u,
  LabiaMinoraL = 4u,
  LabiaMinoraR = 5u,
  ClitoralHood = 6u,
  ClitoralGlans = 7u,
  ClitoralFrenulum = 8u,
  Vestibule = 9u,
  UrethralMeatus = 10u,
  VaginalIntroitus = 11u,
  Fourchette = 12u,
  PerinealBody = 13u,
  Count = 14u,
};

inline constexpr size_t kPerinealSubRegionCount = static_cast<size_t>(PerinealSubRegion::Count);

/// Returns canonical ASCII clinical name for a `PerinealSubRegion`.
[[nodiscard]] const char* perineal_subregion_name(PerinealSubRegion region) noexcept;

/// Returns canonical FMA identifier string for a `PerinealSubRegion`.
[[nodiscard]] const char* perineal_subregion_fma(PerinealSubRegion region) noexcept;

/// Biomechanical soft-tissue property hints per anatomical sub-region for companion XPBD solvers.
struct PerinealTissueProperties {
  float youngs_modulus_kpa = 18.0f;    // Effective local tangent stiffness (kPa)
  float xpbd_compliance = 1.0e-4f;     // XPBD compliance parameter (m^2/N scaled)
  float damping_ratio = 0.25f;         // Viscoelastic tissue damping [0..1]
  float nominal_thickness_mm = 4.0f;   // Characteristic tissue/fold thickness (mm)
  float friction_coeff = 0.35f;        // Surface sliding friction (lower on wet mucosa)
  float moisture_01 = 0.15f;           // Surface moisture film fraction [0..1]
  float vascularity_01 = 0.25f;        // Subsurface capillary bed density [0..1]
};

/// Evaluates age- and arousal-modulated soft-tissue property hints for one sub-region.
[[nodiscard]] PerinealTissueProperties evaluate_perineal_tissue_properties(
    PerinealSubRegion region,
    float age_years,
    float arousal_01) noexcept;

/// Exact exported 3D anatomical and BioFluid PBF emitter landmarks (meters, standing frame).
struct PerinealFluidLandmarks {
  bool valid = false;

  // Ordered anterior-to-posterior anatomical sequence (+Z anterior -> -Z posterior):
  std::array<float, 3> mons_pubis_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> anterior_commissure_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> clitoral_hood_apex_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> clitoral_glans_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> skene_urethral_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> introitus_emitter_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bartholin_l_pos{0.0f, 0.0f, 0.0f};  // +X (Left, ~4 o'clock)
  std::array<float, 3> bartholin_r_pos{0.0f, 0.0f, 0.0f};  // -X (Right, ~8 o'clock)
  std::array<float, 3> fourchette_pool_pos{0.0f, 0.0f, 0.0f};
  std::array<float, 3> perineal_drip_ridge_pos{0.0f, 0.0f, 0.0f};

  // Outward unit emitter / surface pooling directions:
  std::array<float, 3> introitus_emitter_normal{0.0f, -1.0f, 0.0f};
  std::array<float, 3> skene_urethral_normal{0.0f, -1.0f, 0.0f};
  std::array<float, 3> fourchette_pool_normal{0.0f, -1.0f, 0.0f};
  std::array<float, 3> perineal_drip_normal{0.0f, -1.0f, 0.0f};

  // Measured clinical morphometry outputs (mm / dimensionless):
  float clitoris_to_meatus_mm = 0.0f;
  float meatus_to_introitus_mm = 0.0f;
  float glans_width_mm = 0.0f;
  float glans_exposure_01 = 0.0f;
  float labia_minora_left_protrusion_mm = 0.0f;
  float labia_minora_right_protrusion_mm = 0.0f;
  float labia_minora_mean_thickness_mm = 0.0f;
  float labia_majora_volume_proxy_cm3 = 0.0f;
  float mons_thickness_mm = 0.0f;

  // Micro-anatomical introitus, hymenal, vestibule & recessed rugated canal metrics:
  float introitus_slit_width_mm = 0.0f;      // Narrow apposed slit at rest (<4.5 mm) -> parted (>10 mm)
  float introitus_slit_height_mm = 0.0f;     // AP introital slit/opening length (mm)
  float canal_recess_depth_mm = 0.0f;        // Deep curved posterior-superior canal depth (>=28 mm)
  float canal_rugae_amplitude_mm = 0.0f;     // 3D transverse mucosal rugae peak-to-valley amplitude (mm)
  float hymenal_carunculae_relief_mm = 0.0f; // Asymmetric hymenal carunculae petal relief (mm)
  float hymenal_lr_asymmetry_mm = 0.0f;      // Measurable Left vs Right hymenal relief asymmetry (mm)
  float urethral_carina_height_mm = 0.0f;    // Anterior suburethral vaginal cushion height (mm)
  float fossa_navicularis_depth_mm = 0.0f;   // Concave posterior vestibular fossa navicularis depth (mm)
};

/// Metadata range for one pickable anatomical sub-structure inside the unified mesh.
struct PerinealSubRegionSpan {
  PerinealSubRegion region = PerinealSubRegion::None;
  const char* name = "";
  const char* fma_id = "";
  uint32_t vertex_offset = 0u;
  uint32_t vertex_count = 0u;
  uint32_t index_offset = 0u;
  uint32_t index_count = 0u;
  BoneMaterialKind primary_material = BoneMaterialKind::SubcutaneousAdipose;
  std::array<float, 3> centroid{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bounds_min{0.0f, 0.0f, 0.0f};
  std::array<float, 3> bounds_max{0.0f, 0.0f, 0.0f};
  std::array<float, 3> mean_mucosa_rgb{0.0f, 0.0f, 0.0f};
  PerinealTissueProperties tissue{};
};

/// Live pelvic, SAT envelope, and vaginal anchor inputs for 1:1 alignment with pelvis & torso skin.
struct PerinealPelvicAnchors {
  std::array<float, 3> symphysis_center{0.0f, 0.875f, 0.064f};
  std::array<float, 3> pelvis_center{0.0f, 0.905f, 0.000f};
  std::array<float, 3> collapse_center{0.0f, 0.905f, 0.000f};
  // Optional live torso/pelvis subcutaneous mesh vertices (xyz interleaved, meters)
  const float* sat_positions_xyz = nullptr;
  size_t sat_vertex_count = 0u;
  // Optional per-vertex EnvelopeAtlas part_region (0 = torso/pelvis; excludes thighs 3/4)
  const uint8_t* sat_part_regions = nullptr;
  // Optional live Organ_Vagina / Organ_ReproductiveFemale inferior introitus anchor
  bool has_vagina_introitus = false;
  std::array<float, 3> vagina_introitus_pos{0.0f, 0.0f, 0.0f};
};

/// Configuration options for synthesizing adult (18-95y) female external perineal soft tissue.
struct FemalePerinealOptions {
  float age_years = 23.0f;            // Strictly clamped to [18.0, 95.0]
  float stature_scale = 1.0f;         // height_m / 1.74f, clamped to [0.75, 1.30]
  float body_fat_fraction = 0.22f;    // [0.08, 0.55] modulates mons & labia majora cushions
  float parity_count = 0.0f;          // [0.0, 8.0] subtle introital & fourchette remodeling
  float arousal_01 = 0.0f;            // [0.0, 1.0] erectile tumescence, hood retraction & flush
  BodyPhenotypeParams phenotype{};    // Vulvar morphometry fields from core/body_params.h
  uint8_t pelvis_joint_id = 0u;       // RigJointId::PelvisRoot
  bool collapse_to_homologue = false; // Preserves exact morph=1/rig=1 topology for male slots
  float labial_parting_01 = 0.0f;     // [0.0, 1.0] soft manual/postural labial & introital parting
  float thigh_abduction_01 = 0.0f;    // [0.0, 1.0] hip/thigh abduction tension parting vestibule & slit
};

/// Complete synthesized adult female external perineal soft-tissue output.
struct FemalePerinealBuildResult {
  bool edition_enabled = false;
  bool collapsed = false;
  float effective_age_years = 23.0f;
  float effective_arousal_01 = 0.0f;
  size_t structures_built = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  ProceduralBoneMesh mesh{};
  std::vector<PerinealSubRegion> vertex_subregion{};     // 1:1 with mesh vertices
  std::vector<std::array<float, 3>> vertex_mucosa_rgb{}; // 1:1 vascular skin/mucosa linear RGB
  std::vector<float> vertex_wetness_01{};                // 1:1 mucosal moisture [0..1]
  std::vector<PerinealSubRegionSpan> subregions{};       // Pickable sub-structure index
  PerinealFluidLandmarks landmarks{};                    // Exported BioFluid PBF landmarks
};

/// Anatomical, topological, physiological, and numerical verification report.
struct FemalePerinealAuditReport {
  bool valid = false;
  bool edition_enabled = false;
  bool bilateral_complete = false;
  bool all_subregions_present = false;
  bool landmarks_ordered_ap = false;
  bool watertight_manifold = false;
  bool outward_normals_valid = false;
  size_t subregion_count = 0u;
  size_t total_vertices = 0u;
  size_t total_triangles = 0u;
  size_t non_finite_vertices = 0u;
  size_t non_finite_normals = 0u;
  size_t degenerate_triangles = 0u;
  size_t inverted_subregions = 0u;
  size_t boundary_edges = 0u;
  size_t non_manifold_edges = 0u;
  float clitoris_to_meatus_mm = 0.0f;
  float glans_width_mm = 0.0f;
  float min_y_m = 0.0f;
  float max_z_m = 0.0f;
  float min_z_m = 0.0f;

  // Comparative physiology checks (populated by options-based audit overload)
  bool comparative_suite_ran = false;
  bool arousal_tumescence_valid = false;
  bool arousal_hood_retraction_valid = false;
  bool arousal_color_shift_valid = false;
  bool age_involution_valid = false;
  float arousal_glans_growth_pct = 0.0f;
  float age_majora_involution_pct = 0.0f;
  float age_minora_involution_pct = 0.0f;
};

/// Extracts live pubic symphysis, pelvis, SAT, and vaginal introitus anchors from a skeleton.
[[nodiscard]] PerinealPelvicAnchors extract_perineal_pelvic_anchors(
    const ProceduralSkeleton& skel,
    float stature_scale = 1.0f) noexcept;

/// Synthesizes high-resolution adult (18-95y) female external pelvic/perineal soft-tissue geometry.
/// Strictly returns an empty zero-geometry stub when `BS_EDITION_FULL == 0`.
[[nodiscard]] FemalePerinealBuildResult build_female_external_perineal_anatomy(
    const FemalePerinealOptions& opt,
    const PerinealPelvicAnchors& anchors = {});

/// Convenience overload deriving options directly from `BodyGenome`.
/// Strictly returns an empty zero-geometry stub when `BS_EDITION_FULL == 0`.
[[nodiscard]] FemalePerinealBuildResult build_female_external_perineal_anatomy(
    const BodyGenome& genome,
    const PerinealPelvicAnchors& anchors = {},
    float arousal_01 = 0.0f,
    bool collapse_to_homologue = false);

/// Extracts a standalone pickable `ProceduralBoneMesh` for one `PerinealSubRegion`.
/// Returns an empty mesh when `BS_EDITION_FULL == 0` or if the region is not present.
[[nodiscard]] ProceduralBoneMesh extract_perineal_subregion_mesh(
    const FemalePerinealBuildResult& built,
    PerinealSubRegion region);

/// Audits one synthesized `FemalePerinealBuildResult` for bilateral completeness, AP landmark
/// ordering, watertight manifoldness, outward normals, and zero NaN/degenerate geometry.
[[nodiscard]] FemalePerinealAuditReport audit_female_perineal_anatomy(
    const FemalePerinealBuildResult& built);

/// Runs full single-build + comparative arousal (0 -> 1) + age involution (22y vs 90y) audit.
[[nodiscard]] FemalePerinealAuditReport audit_female_perineal_anatomy(
    const FemalePerinealOptions& opt,
    const PerinealPelvicAnchors& anchors = {});

}  // namespace bs::anatomy
