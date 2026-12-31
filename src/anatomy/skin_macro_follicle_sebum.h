// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Macro Skin Micro-Anatomy, Hair Follicles/Bulbs, Piloerection (Goosebumps),
 * Dandruff/Corneocyte Flakes, Full-Body Vellus Peach-Fuzz & Physical Sebum Lipid-Film Engine
 * (`bs_anatomy`, C++20/C++23, strictly adults 18-95y).
 *
 * Universal non-reproductive dermatology & trichology module compiling identically under
 * both `BS_EDITION_FULL=1` and `BS_EDITION_FULL=0`.
 *
 * Core subsystems:
 *   1. Pilosebaceous Micro-Anatomy & 3D Piloerection (`HairFollicleUnit`):
 *      - Sub-dermal hair bulbs (2.0-4.5 mm terminal, 0.4-0.8 mm vellus), vascular dermal
 *        papillae, translucent outer/inner root sheaths, holocrine sebaceous gland lobules,
 *        epidermal follicular ostia (0.08-0.28 mm, with optional T-zone sebaceous filament
 *        micro-plugs), and arrector pili smooth muscle driving live 3D goosebump papules
 *        (0.30-0.85 mm elevation, ~1.2 mm radius) and hair shaft erection (~25-35 -> 65-78 deg).
 *   2. Physical Sebum Lipid Film (`PhysicalSebumField`):
 *      - Regional sebaceous gland density map (T-zone 450-900, scalp 400-700, chest/back
 *        200-400, cheeks 150-300, limbs 40-100, glabrous palms/soles 0 glands/cm^2).
 *      - Per-vertex physical mass (ug/cm^2), SI film thickness (mass / rho_sebum, 0.15-4.5 um),
 *        squalene oxidation tint shift, physical optics (IOR 1.47, F0 ~0.036, roughness
 *        0.44 -> 0.14), hydrophobicity coupling into `BioFluidSolver` (water contact angle
 *        ~54 deg washed -> ~88-94 deg oily), biphasic replenishment kinetics (fast 3-6 h
 *        rebound + 24-48 h plateau attenuated with age 60-95y), capillary hair-root sebum
 *        wicking (0-60 mm over 24-72 h), mass-conserving contact blotting/smudge transfer,
 *        and surfactant washing (85-95% strip restoring matte roughness & hydrophilicity).
 *   3. Macro Desquamating Dandruff / Corneocyte Flakes (`DandruffFlakeSystem`):
 *      - Dry pityriasis (fine crisp white-ivory 0.25-1.4 mm lamellar scales, low adhesion)
 *        vs oily seborrheic clusters (thicker yellowish 0.8-2.6 mm lipid-bound flakes coupled
 *        to scalp sebum), detachment under head-shake/scratch impulses, low-Reynolds-number
 *        aerodynamic flutter (terminal speed 0.15-0.45 m/s), shoulder/collar landing, and
 *        watertight 3D irregular polygonal wafer geometry (`Skin_DandruffFlakes`).
 *   4. Macro Full-Body Vellus Peach-Fuzz & Emerging Follicle Strands:
 *      - Synthesizes translucent 18-38 um, 1.2-4.5 mm vellus peach-fuzz and emerging terminal
 *        strands strictly anchored to each follicle's live ostium origin (zero floating roots,
 *        zero inward skin penetration) and tilting smoothly with live `piloerection_01`.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "anatomy/hair/hair_body_parametric.h"
#include "anatomy/skeleton_mesh.h"
#include "core/biofluid_catalog.h"
#include "physics/biofluid_pbf_solver.h"

namespace bs::anatomy {

/// Canonical non-reproductive dermatology & trichology skin regions.
enum class SkinAnatomyRegion : uint8_t {
  Scalp = 0u,
  Forehead = 1u,
  Nose = 2u,
  Chin = 3u,
  Cheek = 4u,
  Eyebrow = 5u,
  EarHelix = 6u,
  Neck = 7u,
  Shoulder = 8u,
  UpperChest = 9u,
  UpperBack = 10u,
  LowerBack = 11u,
  Axilla = 12u,
  Forearm = 13u,
  LowerLeg = 14u,
  DorsalHand = 15u,
  Palm = 16u,
  Sole = 17u,
  OtherSkin = 18u,
};

/// Anatomical hair follicle caliber and dermal depth class.
enum class HairFollicleKind : uint8_t {
  Terminal = 0u,      // Deep dermal/subcutaneous bulb (2.0-4.5 mm), coarse pigmented shaft
  Intermediate = 1u,  // Mid-dermal bulb (1.1-1.9 mm), moderate shaft
  Vellus = 2u,        // Shallow papillary bulb (0.4-0.8 mm), fine 18-38 um peach-fuzz
};

/// Clinical epidermal desquamation / dandruff phenotype.
enum class DandruffType : uint8_t {
  None = 0u,
  DryPityriasis = 1u,    // Crisp white-ivory lamellar scales (0.25-1.4 mm), low adhesion
  OilySeborrheic = 2u,   // Larger yellowish lipid-bound clusters (0.8-2.6 mm), high adhesion
};

/// Dynamic physical attachment & settling state of an individual corneocyte flake.
enum class FlakeAttachmentState : uint8_t {
  ScalpAdhered = 0u,
  HairShaftClung = 1u,
  AirborneFalling = 2u,
  ShoulderResting = 3u,
};

/// Complete sub-dermal and surface pilosebaceous micro-anatomy unit.
struct HairFollicleUnit {
  uint32_t follicle_id = 0u;
  SkinAnatomyRegion region = SkinAnatomyRegion::Forearm;
  HairFollicleKind kind = HairFollicleKind::Terminal;
  uint32_t host_vertex = 0u;
  uint8_t joint_a = 0u;
  uint8_t joint_b = 0u;
  float joint_wa = 1.0f;

  // World-space anatomical anchors (meters, Y-up)
  std::array<float, 3> ostium_pos{0.0f, 0.0f, 0.0f};            // Rest epidermal pore mouth
  std::array<float, 3> active_ostium_pos{0.0f, 0.0f, 0.0f};     // Live ostium lifted by papule
  std::array<float, 3> surface_normal{0.0f, 1.0f, 0.0f};        // Unit outward skin normal
  std::array<float, 3> rest_flow_tangent{0.0f, -1.0f, 0.0f};    // Unit Langer-line grain tangent
  std::array<float, 3> bulb_center{0.0f, 0.0f, 0.0f};           // Sub-dermal pear-shaped hair bulb
  std::array<float, 3> dermal_papilla_pos{0.0f, 0.0f, 0.0f};    // Vascular papilla indentation
  std::array<float, 3> sebaceous_gland_pos{0.0f, 0.0f, 0.0f};   // Holocrine gland lobule cluster
  std::array<float, 3> arrector_pili_origin{0.0f, 0.0f, 0.0f};  // Papillary dermis anchor
  std::array<float, 3> arrector_pili_insertion{0.0f, 0.0f, 0.0f};  // Follicular bulge insertion

  // Sub-dermal & follicular canal micro-dimensions
  float bulb_depth_mm = 3.2f;              // Terminal: 2.0-4.5 mm; Vellus: 0.4-0.8 mm
  float bulb_radius_mm = 0.22f;            // Pear-shaped matrix + root sheath radius
  float dermal_papilla_radius_mm = 0.075f; // Vascular papilla indentation radius
  float root_sheath_thickness_mm = 0.055f; // Translucent white Outer/Inner Root Sheath
  float sebaceous_gland_radius_mm = 0.26f; // Primary holocrine lobule radius
  uint8_t sebaceous_lobule_count = 3u;     // Multi-lobular acinar count (2-5)
  float ostium_diameter_mm = 0.16f;        // Epidermal funnel pore mouth (0.08-0.28 mm)
  float ostium_depth_mm = 0.16f;           // Epidermal funnel dimple depth
  float sebaceous_filament_plug_01 = 0.0f; // [0..1] T-zone/nose oxidized lipid micro-plug

  // Arrector pili smooth muscle & 3D cutis anserina (goosebumps)
  bool has_arrector_pili = true;
  float rest_elevation_deg = 30.0f;        // Resting shaft emergence angle (25-35 deg)
  float max_erect_elevation_deg = 72.0f;   // Erect shaft emergence angle (65-78 deg)
  float active_elevation_deg = 30.0f;      // Live emergence angle driven by piloerection_01
  float papule_max_height_mm = 0.58f;      // Peak 3D goosebump elevation (0.30-0.85 mm)
  float papule_radius_mm = 1.20f;          // Perifollicular papule footprint radius (~1.2 mm)
  float active_papule_height_mm = 0.0f;    // Live 3D papule height (mm)

  // Emerging hair shaft parameters
  float shaft_diameter_um = 70.0f;         // Terminal: 50-115 um; Vellus: 18-38 um
  float shaft_length_mm = 14.0f;           // Vellus: 1.2-4.5 mm
  float curl_01 = 0.25f;
  float root_greasiness_01 = 0.0f;         // Capillary scalp-sebum wicking factor [0..1]
  uint8_t hair_material_id = static_cast<uint8_t>(BoneMaterialKind::HairStrand);
};

/// Per-vertex physical cutaneous sebum lipid film state (SI mass-coupled, not a static scalar).
struct SebumVertexState {
  SkinAnatomyRegion region = SkinAnatomyRegion::OtherSkin;
  float vertex_area_cm2 = 0.0f;          // Exact dual barycentric area (cm^2)
  float sebaceous_density_cm2 = 0.0f;    // Regional holocrine glands/cm^2 (0 on palm/sole)
  float sebum_mass_ug_cm2 = 0.0f;        // Physical lipid areal mass (ug/cm^2, 0..350+ casual)
  float film_thickness_um = 0.0f;        // Physical lipid film thickness = mass / rho_sebum (um)
  float oxidation_01 = 0.0f;             // [0..1] squalene hydroperoxide oxidation yellowing
  float water_contact_angle_deg = 54.0f; // Hydrophilic washed ~54 deg -> oily ~88-94 deg
  float specular_roughness = 0.44f;      // Matte ~0.44 -> oily specular sheen ~0.14
  float ior = 1.47f;                     // Cutaneous sebum refractive index (~1.47)
  float fresnel_f0 = 0.0362f;            // Normal-incidence dielectric reflectance ((n-1)/(n+1))^2
  std::array<float, 3> lipid_tint_rgb{0.98f, 0.96f, 0.88f};
};

/// Physical sebum lipid field attached to a target skin triangle mesh.
struct PhysicalSebumField {
  std::vector<SebumVertexState> vertices;
  float rho_sebum_kg_m3 = 915.0f;        // Calibrated from bs::BioFluidKind::Sebum catalog
  float sebum_ior = 1.47f;               // Lipid-film optical IOR
  float hours_since_wash = 0.0f;         // Elapsed replenishment time since last wash (h)
  float last_skin_temp_c = 33.5f;
  float last_age_years = 30.0f;
  float last_hormonal_scale = 1.0f;

  [[nodiscard]] double total_mass_ug() const noexcept {
    double sum = 0.0;
    for (const auto& v : vertices) {
      if (v.vertex_area_cm2 > 0.0f && v.sebum_mass_ug_cm2 > 0.0f) {
        sum += static_cast<double>(v.sebum_mass_ug_cm2) * static_cast<double>(v.vertex_area_cm2);
      }
    }
    return sum;
  }
  [[nodiscard]] double total_area_cm2() const noexcept {
    double sum = 0.0;
    for (const auto& v : vertices) {
      if (v.vertex_area_cm2 > 0.0f) sum += static_cast<double>(v.vertex_area_cm2);
    }
    return sum;
  }
  [[nodiscard]] float mean_mass_ug_cm2() const noexcept {
    const double a = total_area_cm2();
    return (a > 1e-12) ? static_cast<float>(total_mass_ug() / a) : 0.0f;
  }
};

/// Regional summary statistics over vertices belonging to a specific `SkinAnatomyRegion`.
struct SebumRegionSummary {
  SkinAnatomyRegion region = SkinAnatomyRegion::OtherSkin;
  size_t vertex_count = 0u;
  double total_area_cm2 = 0.0;
  double total_mass_ug = 0.0;
  float mean_sebaceous_density_cm2 = 0.0f;
  float mean_mass_ug_cm2 = 0.0f;
  float mean_thickness_um = 0.0f;
  float mean_contact_angle_deg = 54.0f;
  float mean_roughness = 0.44f;
  float mean_oxidation_01 = 0.0f;
};

/// Contact probe (fingertip, glass surface, or blotting paper) for mass-conserving sebum transfer.
struct SebumTransferProbe {
  uint32_t probe_id = 1u;
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  float contact_radius_m = 0.012f;
  float contact_pressure_01 = 0.75f;     // [0..1] gentle touch -> firm blotting press
  float lipophilic_affinity_01 = 0.85f;  // [0..1] ~0.55 glass/finger, ~0.88 blotting paper
  float max_capacity_ug = 5000.0f;       // Saturation ceiling (ug)
  double oil_smudge_ug = 0.0;            // Exact conserved accumulated lipid mass (ug)
  float blotting_translucency_01 = 0.0f; // [0..1] translucent oil-saturation visual metric
  float contact_area_cm2 = 0.0f;
  uint32_t touched_vertices = 0u;
};

/// Exact mass-balance telemetry for a single sebum blotting or smudge-transfer interaction.
struct SebumBlottingReport {
  double removed_from_skin_ug = 0.0;
  double deposited_on_probe_ug = 0.0;
  double conservation_error_ug = 0.0;
  uint32_t touched_vertices = 0u;
  float blotting_translucency_01 = 0.0f;
};

/// Telemetry returned by `wash_skin_surface`.
struct SebumWashReport {
  double mass_before_ug = 0.0;
  double mass_after_ug = 0.0;
  float removed_fraction_01 = 0.0f;
  float mean_roughness_before = 0.0f;
  float mean_roughness_after = 0.0f;
  float mean_contact_angle_before_deg = 0.0f;
  float mean_contact_angle_after_deg = 0.0f;
};

/// Capillary hair-root sebum wicking & clumping report over unwashed hours.
struct HairRootGreasinessReport {
  float hours_unwashed = 0.0f;
  float scalp_sebum_ug_cm2 = 0.0f;
  float wicking_length_mm = 0.0f;        // Proximal oil migration distance (0-60 mm)
  float greasiness_01 = 0.0f;            // [0..1] overall proximal shaft greasiness
  float clump_stickiness_01 = 0.0f;      // [0..1] inter-strand capillary oil bridging
  float specular_sheen_boost_01 = 0.0f;  // [0..1] proximal oil highlight boost
  float effective_hair_roughness = 0.30f;

  /// Evaluates local shaft greasiness [0..1] at `dist_from_root_mm` along a scalp hair strand.
  [[nodiscard]] float evaluate_at_root_distance_mm(float dist_from_root_mm) const noexcept {
    if (greasiness_01 <= 1e-5f || wicking_length_mm <= 0.05f) return 0.0f;
    const float u = std::max(0.0f, dist_from_root_mm) / std::max(0.5f, wicking_length_mm);
    const float t = std::clamp((u - 0.70f) / 0.55f, 0.0f, 1.0f);
    const float front = 1.0f - t * t * (3.0f - 2.0f * t);
    return std::clamp(greasiness_01 * std::exp(-0.45f * u) * front, 0.0f, 1.0f);
  }
};

/// Single desquamating stratum corneum / dandruff lamellar flake.
struct DandruffFlake {
  uint32_t flake_id = 0u;
  DandruffType type = DandruffType::DryPityriasis;
  FlakeAttachmentState state = FlakeAttachmentState::ScalpAdhered;
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  std::array<float, 3> velocity{0.0f, 0.0f, 0.0f};
  std::array<float, 3> normal{0.0f, 1.0f, 0.0f};
  std::array<float, 3> tangent{1.0f, 0.0f, 0.0f};
  float major_span_mm = 0.70f;           // Dry: 0.25-1.4 mm; Oily Seborrheic: 0.8-2.6 mm
  float radius_mm = 0.35f;               // Half-span radius (mm)
  float thickness_um = 24.0f;            // Lamellar scale thickness (15-60 um)
  float aspect_ratio = 1.25f;            // Irregular polygonal elongation
  uint8_t polygon_sides = 6u;            // 5-8 polygonal edges
  uint32_t shape_seed = 0u;
  float adhesion_strength_mps2 = 7.0f;   // Critical detachment acceleration (m/s^2)
  float lipid_binding_01 = 0.12f;        // [0..1] low dry vs high oily sebum binding
  std::array<float, 3> albedo_rgb{0.95f, 0.94f, 0.90f};
  int32_t bound_hair_strand_idx = -1;    // >= 0 when HairShaftClung
  float bound_hair_arc_mm = 0.0f;
  uint32_t anchor_follicle_id = 0u;
  float flutter_phase_rad = 0.0f;
  float terminal_speed_mps = 0.24f;      // Low-Re lamellar settling speed (0.15-0.45 m/s)
};

/// Shoulder, collar, and floor receiving geometry for settling airborne dandruff flakes.
struct DandruffShoulderSurface {
  std::array<float, 3> center_m{0.0f, 1.40f, 0.0f};
  float half_width_x_m = 0.22f;          // Biacromial lateral span (+/- X)
  float half_depth_z_m = 0.095f;         // Clavicle-to-scapula depth (+/- Z)
  float neck_exclusion_radius_m = 0.055f;// Central cervical column exclusion radius
  float shoulder_slope_drop_m = 0.045f;  // Natural lateral deltoid downward slope
  float floor_y_m = 0.0f;                // Fallback floor plane height
};

/// Mechanical, aerodynamic, and scalp-lipid inputs for `step_dandruff_shedding`.
struct DandruffSheddingInput {
  std::array<float, 3> head_accel_mps2{0.0f, 0.0f, 0.0f};
  float scratch_or_brush_impulse_mps2 = 0.0f;
  std::array<float, 3> ambient_air_vel_mps{0.0f, 0.0f, 0.0f};
  std::array<float, 3> gravity_mps2{0.0f, -9.81f, 0.0f};
  float scalp_sebum_ug_cm2 = 90.0f;
};

/// Per-step telemetry from the dandruff shedding and settling physics solver.
struct DandruffSheddingReport {
  size_t scalp_adhered_count = 0u;
  size_t hair_clung_count = 0u;
  size_t airborne_count = 0u;
  size_t shoulder_resting_count = 0u;
  size_t detached_this_step = 0u;
  size_t landed_this_step = 0u;
  float mean_airborne_speed_mps = 0.0f;
  float max_airborne_speed_mps = 0.0f;
};

/// Configuration for initializing `SkinMacroFollicleSebumSystem` on a target skin mesh.
struct SkinMacroBuildConfig {
  float age_years = 30.0f;               // Strictly clamped to adult range [18.0, 95.0]
  BiologicalSex sex = BiologicalSex::Female;
  float height_scale = 1.0f;
  float standing_floor_y_m = 0.0f;       // Floor Y of host mesh (auto-detected if <= -1e8)
  float cranial_vertex_y_m = 1.72f;      // Crown Y of host mesh (auto-detected if <= -1e8)
  uint32_t max_follicles = 1200u;        // Deterministic cap on generated pilosebaceous units
  float follicle_density_scale = 1.0f;   // [0.1..3.0] sampling multiplier
  bool include_vellus_follicles = true;
  bool include_terminal_follicles = true;
  bool enable_tzone_sebaceous_filaments = true;
  float initial_hours_since_wash = 0.0f; // 0 = freshly washed baseline
  float initial_skin_temp_c = 33.5f;
  float hormonal_sebum_scale = 1.0f;
  float initial_piloerection_01 = 0.0f;
  DandruffType initial_dandruff = DandruffType::None;
  float dandruff_severity_01 = 0.55f;
  uint32_t random_seed = 0x5EBA2026u;
};

/// Geometric & numerical integrity audit report for any exported `ProceduralBoneMesh`.
struct SkinMacroMeshAudit {
  bool valid = false;
  size_t vertex_count = 0u;
  size_t triangle_count = 0u;
  size_t hair_curve_count = 0u;
  size_t non_finite_positions = 0u;
  size_t non_unit_normals = 0u;
  size_t out_of_range_indices = 0u;
  size_t degenerate_triangles = 0u;
  float min_normal_len = 0.0f;
  float max_normal_len = 0.0f;
};

/// Returns canonical lowercase ASCII slug for a `SkinAnatomyRegion`.
[[nodiscard]] inline std::string_view skin_anatomy_region_name(SkinAnatomyRegion region) noexcept {
  switch (region) {
    case SkinAnatomyRegion::Scalp:      return "scalp";
    case SkinAnatomyRegion::Forehead:   return "forehead";
    case SkinAnatomyRegion::Nose:       return "nose";
    case SkinAnatomyRegion::Chin:       return "chin";
    case SkinAnatomyRegion::Cheek:      return "cheek";
    case SkinAnatomyRegion::Eyebrow:    return "eyebrow";
    case SkinAnatomyRegion::EarHelix:   return "ear_helix";
    case SkinAnatomyRegion::Neck:       return "neck";
    case SkinAnatomyRegion::Shoulder:   return "shoulder";
    case SkinAnatomyRegion::UpperChest: return "upper_chest";
    case SkinAnatomyRegion::UpperBack:  return "upper_back";
    case SkinAnatomyRegion::LowerBack:  return "lower_back";
    case SkinAnatomyRegion::Axilla:     return "axilla";
    case SkinAnatomyRegion::Forearm:    return "forearm";
    case SkinAnatomyRegion::LowerLeg:   return "lower_leg";
    case SkinAnatomyRegion::DorsalHand: return "dorsal_hand";
    case SkinAnatomyRegion::Palm:       return "palm";
    case SkinAnatomyRegion::Sole:       return "sole";
    case SkinAnatomyRegion::OtherSkin:  return "other_skin";
  }
  return "other_skin";
}

/// Evaluates canonical adult regional sebaceous gland density in glands/cm^2
/// (T-zone 450-900, scalp 400-700, chest/back 200-400, cheeks 150-300, limbs 40-100, palms/soles 0).
[[nodiscard]] inline float evaluate_regional_sebaceous_density_cm2(
    SkinAnatomyRegion region,
    float local_variation_01 = 0.5f) noexcept {
  const float v = std::isfinite(local_variation_01) ? std::clamp(local_variation_01, 0.0f, 1.0f) : 0.5f;
  auto mix = [v](float lo, float hi) noexcept { return lo + (hi - lo) * v; };
  switch (region) {
    case SkinAnatomyRegion::Forehead:   return mix(560.0f, 820.0f);
    case SkinAnatomyRegion::Nose:       return mix(720.0f, 900.0f);
    case SkinAnatomyRegion::Chin:       return mix(460.0f, 640.0f);
    case SkinAnatomyRegion::Scalp:      return mix(440.0f, 680.0f);
    case SkinAnatomyRegion::Eyebrow:    return mix(420.0f, 580.0f);
    case SkinAnatomyRegion::UpperBack:  return mix(250.0f, 390.0f);
    case SkinAnatomyRegion::UpperChest: return mix(220.0f, 360.0f);
    case SkinAnatomyRegion::EarHelix:   return mix(210.0f, 310.0f);
    case SkinAnatomyRegion::Cheek:      return mix(165.0f, 285.0f);
    case SkinAnatomyRegion::Axilla:     return mix(170.0f, 260.0f);
    case SkinAnatomyRegion::Shoulder:   return mix(145.0f, 230.0f);
    case SkinAnatomyRegion::Neck:       return mix(135.0f, 215.0f);
    case SkinAnatomyRegion::LowerBack:  return mix(110.0f, 180.0f);
    case SkinAnatomyRegion::Forearm:    return mix(48.0f,  92.0f);
    case SkinAnatomyRegion::DorsalHand: return mix(44.0f,  84.0f);
    case SkinAnatomyRegion::LowerLeg:   return mix(40.0f,  76.0f);
    case SkinAnatomyRegion::Palm:       return 0.0f;
    case SkinAnatomyRegion::Sole:       return 0.0f;
    case SkinAnatomyRegion::OtherSkin:  return mix(65.0f, 115.0f);
  }
  return 80.0f;
}

/// Classifies a 3D skin vertex into a canonical non-reproductive `SkinAnatomyRegion`
/// normalized between `standing_floor_y_m` and `cranial_vertex_y_m`.
[[nodiscard]] inline SkinAnatomyRegion classify_skin_anatomy_region(
    const std::array<float, 3>& pos,
    const std::array<float, 3>& normal,
    uint8_t joint_id,
    float standing_floor_y_m = 0.0f,
    float cranial_vertex_y_m = 1.72f) noexcept {
  const float span = std::max(0.50f, cranial_vertex_y_m - standing_floor_y_m);
  const float h = (pos[1] - standing_floor_y_m) / span;
  const float ax = std::fabs(pos[0]) / (span / 1.72f);
  const float nl = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
  const float inv_n = (std::isfinite(nl) && nl > 1e-8f) ? (1.0f / nl) : 0.0f;
  const float nx = (inv_n > 0.0f) ? (normal[0] * inv_n) : 0.0f;
  const float ny = (inv_n > 0.0f) ? (normal[1] * inv_n) : 1.0f;
  const float nz = (inv_n > 0.0f) ? (normal[2] * inv_n) : 0.0f;
  if (joint_id == static_cast<uint8_t>(RigJointId::FootL) ||
      joint_id == static_cast<uint8_t>(RigJointId::FootR) || h < 0.045f) {
    return (ny < -0.45f) ? SkinAnatomyRegion::Sole : SkinAnatomyRegion::LowerLeg;
  }
  if (joint_id == static_cast<uint8_t>(RigJointId::HandL) || joint_id == static_cast<uint8_t>(RigJointId::HandR)) {
    return (nz > 0.25f) ? SkinAnatomyRegion::Palm : SkinAnatomyRegion::DorsalHand;
  }
  if (joint_id == static_cast<uint8_t>(RigJointId::ForearmL) || joint_id == static_cast<uint8_t>(RigJointId::ForearmR)) {
    return SkinAnatomyRegion::Forearm;
  }
  if (joint_id >= static_cast<uint8_t>(RigJointId::ThighL) && joint_id <= static_cast<uint8_t>(RigJointId::LowerLegR)) {
    return SkinAnatomyRegion::LowerLeg;
  }
  if (joint_id == static_cast<uint8_t>(RigJointId::Cranium) || joint_id == static_cast<uint8_t>(RigJointId::Mandible) || h >= 0.875f) {
    if (h >= 0.945f || nz < -0.15f) return SkinAnatomyRegion::Scalp;
    if (ax > 0.068f && std::fabs(nx) > 0.55f && h >= 0.905f && h <= 0.955f) return SkinAnatomyRegion::EarHelix;
    if (h >= 0.928f && nz > 0.25f) return SkinAnatomyRegion::Forehead;
    if (h >= 0.920f && h < 0.934f && ax >= 0.012f && ax <= 0.048f && nz > 0.45f) return SkinAnatomyRegion::Eyebrow;
    if (h >= 0.895f && h < 0.924f && ax < 0.019f && nz > 0.55f) return SkinAnatomyRegion::Nose;
    if (h < 0.892f && ax < 0.028f && nz > 0.35f) return SkinAnatomyRegion::Chin;
    return SkinAnatomyRegion::Cheek;
  }
  if (joint_id == static_cast<uint8_t>(RigJointId::Cervical) || (h >= 0.825f && h < 0.875f)) return SkinAnatomyRegion::Neck;
  if (h >= 0.785f && h < 0.835f && ax > 0.115f) return SkinAnatomyRegion::Shoulder;
  if (h >= 0.705f && h < 0.790f && ax > 0.115f && std::fabs(nx) > 0.45f) return SkinAnatomyRegion::Axilla;
  if (h >= 0.680f && h < 0.825f) return (nz >= 0.0f) ? SkinAnatomyRegion::UpperChest : SkinAnatomyRegion::UpperBack;
  if (h >= 0.520f && h < 0.680f && nz < -0.15f) return SkinAnatomyRegion::LowerBack;
  if (h >= 0.440f && h < 0.680f && ax > 0.175f) return SkinAnatomyRegion::Forearm;
  return (h < 0.460f) ? SkinAnatomyRegion::LowerLeg : SkinAnatomyRegion::OtherSkin;
}

/// Evaluates physical water contact angle (deg) from cutaneous sebum areal mass (ug/cm^2):
/// freshly washed hydrophilic skin ~54 deg -> oily lipid-coated skin ~88-94 deg.
[[nodiscard]] inline float evaluate_sebum_water_contact_angle_deg(float sebum_mass_ug_cm2) noexcept {
  const float m = (std::isfinite(sebum_mass_ug_cm2) && sebum_mass_ug_cm2 > 0.0f) ? sebum_mass_ug_cm2 : 0.0f;
  if (m <= 1e-5f) return 54.0f;
  const float mp = std::pow(m, 1.65f);
  const float hp = std::pow(64.0f, 1.65f);
  return std::clamp(54.0f + 40.0f * (mp / (mp + hp)), 54.0f, 94.0f);
}

/// Maps cutaneous water contact angle (deg) into `BioFluidSurfaceMesh::wettability_01` [0..1].
[[nodiscard]] inline float evaluate_sebum_coupled_wettability_01(float water_contact_angle_deg) noexcept {
  constexpr float kRad = 3.14159265358979323846f / 180.0f;
  const float a = std::isfinite(water_contact_angle_deg) ? std::clamp(water_contact_angle_deg, 20.0f, 130.0f) : 54.0f;
  return std::clamp(0.5f * (1.0f + std::cos(a * kRad)), 0.0f, 1.0f);
}

/// Evaluates skin specular roughness [0.14..0.44] from physical sebum film thickness (um).
[[nodiscard]] inline float evaluate_sebum_specular_roughness(float film_thickness_um) noexcept {
  const float h = (std::isfinite(film_thickness_um) && film_thickness_um > 0.0f) ? film_thickness_um : 0.0f;
  if (h <= 1e-5f) return 0.44f;
  const float hp = std::pow(h, 1.45f);
  const float kh = std::pow(0.58f, 1.45f);
  return std::clamp(0.44f - 0.30f * (hp / (hp + kh)), 0.14f, 0.44f);
}

/// Constructs a `SebumTransferProbe` aligned with an existing `bs::physics::BioFluidContactProbe`.
[[nodiscard]] inline SebumTransferProbe make_sebum_probe_from_biofluid_probe(
    const bs::physics::BioFluidContactProbe& bio_probe,
    float lipophilic_affinity_01 = 0.72f,
    float contact_pressure_01 = 0.75f,
    float max_capacity_ug = 5000.0f) noexcept {
  SebumTransferProbe p{};
  p.probe_id = bio_probe.probe_id;
  p.position = bio_probe.position;
  p.contact_radius_m = std::max(0.002f, bio_probe.radius_m);
  p.contact_pressure_01 = std::isfinite(contact_pressure_01) ? std::clamp(contact_pressure_01, 0.0f, 1.0f) : 0.75f;
  p.lipophilic_affinity_01 = std::isfinite(lipophilic_affinity_01) ? std::clamp(lipophilic_affinity_01, 0.0f, 1.0f) : 0.72f;
  p.max_capacity_ug = std::max(1.0f, max_capacity_ug);
  return p;
}

/// Audits finiteness, unit normals, and triangle index validity on any `ProceduralBoneMesh`.
[[nodiscard]] SkinMacroMeshAudit audit_skin_macro_mesh(const ProceduralBoneMesh& mesh) noexcept;

/// Unified macro skin micro-anatomy, pilosebaceous follicle/bulb, 3D piloerection,
/// physical sebum lipid-film, dandruff shedding & vellus peach-fuzz engine.
class SkinMacroFollicleSebumSystem {
 public:
  SkinMacroFollicleSebumSystem() = default;

  /// Sets worker thread count: 0 = automatic (`bs::default_num_threads`), 1 = deterministic serial,
  /// >1 = parallel via `bs::parallel_for_range`.
  void set_thread_count(uint32_t threads) noexcept { thread_count_ = threads; }
  [[nodiscard]] uint32_t thread_count() const noexcept { return thread_count_; }

  /// Initializes follicles, physical sebum field, and optional dandruff flakes on `skin_mesh`
  /// using explicit per-vertex `vertex_regions` (if empty, regions are auto-classified).
  void initialize_on_skin_mesh(
      const ProceduralBoneMesh& skin_mesh,
      const std::vector<SkinAnatomyRegion>& vertex_regions,
      const SkinMacroBuildConfig& cfg = {});

  /// Convenience overload that auto-classifies skin vertex regions anatomically.
  void initialize_on_skin_mesh(
      const ProceduralBoneMesh& skin_mesh,
      const SkinMacroBuildConfig& cfg = {});

  /// Appends a custom anatomical `HairFollicleUnit` directly (useful for micro-patch inspection).
  void add_follicle_unit(const HairFollicleUnit& unit);

  /// Updates live arrector pili reflex `piloerection_01` [0..1] across all follicles, smoothly
  /// elevating 3D goosebump papules (0.3-0.85 mm) and erecting hair shaft angles (~25-35 -> 65-78 deg).
  void set_piloerection(float piloerection_01) noexcept;

  /// Applies real 3D perifollicular goosebump papule elevation and micro-ostium funnel relief
  /// directly onto `skin_mesh` and recomputes exact unit vertex normals.
  void apply_piloerection_and_ostia_relief(ProceduralBoneMesh& skin_mesh) const;

  /// Advances cutaneous sebum secretion and squalene oxidation over `hours_since_wash` hours
  /// with age attenuation (clamped 18-95y), skin temperature scaling, and hormonal modulation.
  void fast_forward_sebum_hours(
      float hours_since_wash,
      float skin_temp_c = 33.5f,
      float age_years = 30.0f,
      float hormonal_sebum_scale = 1.0f);

  /// Washes skin with soap/surfactant (`surfactant_efficiency_01` in [0..0.98], default 0.92),
  /// stripping physical lipid mass and restoring matte roughness and hydrophilic contact angle.
  [[nodiscard]] SebumWashReport wash_skin_surface(float surfactant_efficiency_01 = 0.92f);

  /// Transfers conserved lipid mass (ug) from touched skin vertices onto a contacting finger,
  /// glass surface, or blotting paper probe (`conservation_error_ug < 1e-9 ug`).
  [[nodiscard]] SebumBlottingReport apply_sebum_contact_probe(SebumTransferProbe& probe);

  /// Computes capillary hair-root sebum wicking (0-60 mm over 24-72 h), strand clumping, and
  /// proximal oil sheen from current scalp sebum state and elapsed unwashed hours.
  [[nodiscard]] HairRootGreasinessReport compute_hair_root_greasiness(
      float hours_unwashed,
      float hair_curl_01 = 0.25f) const noexcept;

  /// Couples live skin sebum hydrophobicity into a `BioFluidSolver` surface mesh (and optional
  /// wetness field) so water droplets bead more strongly on oily skin than washed skin.
  void couple_hydrophobicity_to_biofluid_surface(
      bs::physics::BioFluidSurfaceMesh& surface,
      bs::physics::SurfaceWetnessField* wetness_out = nullptr) const;

  /// Seeds dry pityriasis or oily seborrheic dandruff flakes over scalp follicles & hair shafts.
  void seed_dandruff_flakes(
      DandruffType type,
      float severity_01 = 0.65f,
      uint32_t seed = 0xD4D2026u);

  /// Steps mechanical detachment, low-Re aerodynamic settling flutter, and shoulder/collar landing.
  [[nodiscard]] DandruffSheddingReport step_dandruff_shedding(
      float dt_s,
      const DandruffSheddingInput& input,
      const DandruffShoulderSurface& shoulder = {});

  /// Exports watertight 3D sub-dermal hair bulbs, vascular dermal papillae, root sheaths,
  /// holocrine sebaceous gland lobules, and arrector pili smooth muscle (`Skin_HairFollicleBulbs`).
  [[nodiscard]] ProceduralBoneMesh build_follicle_bulbs_mesh(bool include_vellus_bulbs = true) const;

  /// Exports 3D perifollicular goosebump papule collars and ostium funnels (`Skin_FollicularOstiaRelief`).
  [[nodiscard]] ProceduralBoneMesh build_ostia_and_goosebump_relief_mesh() const;

  /// Exports thin physical lipid-film overlay mesh offset by live film thickness (`Skin_SebumFilmOverlay`).
  [[nodiscard]] ProceduralBoneMesh build_sebum_film_overlay_mesh() const;

  /// Exports watertight 3D irregular polygonal lamellar corneocyte flakes (`Skin_DandruffFlakes`).
  [[nodiscard]] ProceduralBoneMesh build_dandruff_flakes_mesh() const;

  /// Synthesizes dense fine 18-38 um, 1.2-4.5 mm vellus peach-fuzz and emerging terminal strands
  /// anchored strictly to each follicle's live ostium and tilted by live `piloerection_01`.
  [[nodiscard]] ProceduralBoneMesh build_macro_vellus_and_follicle_strands(
      const BodyVellusGeometryParams& vellus_params = {},
      bool include_terminal_strands = true,
      bool emit_ribbon_triangles = true) const;

  /// Summarizes physical sebum state over all vertices belonging to `region`.
  [[nodiscard]] SebumRegionSummary summarize_sebum_region(SkinAnatomyRegion region) const noexcept;

  [[nodiscard]] double total_sebum_mass_ug() const noexcept { return sebum_field_.total_mass_ug(); }
  [[nodiscard]] float piloerection_01() const noexcept { return piloerection_01_; }
  [[nodiscard]] float hours_since_wash() const noexcept { return sebum_field_.hours_since_wash; }
  [[nodiscard]] const std::vector<HairFollicleUnit>& follicles() const noexcept { return follicles_; }
  [[nodiscard]] const PhysicalSebumField& sebum_field() const noexcept { return sebum_field_; }
  [[nodiscard]] const std::vector<DandruffFlake>& dandruff_flakes() const noexcept { return dandruff_flakes_; }

 private:
  void refresh_sebum_vertex_optics(size_t idx) noexcept;
  void update_follicle_piloerection_entry(HairFollicleUnit& f, float s) noexcept;

  template <typename RangeFn>
  void run_parallel_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 32u) const;

  uint32_t thread_count_ = 0u;
  float age_years_ = 30.0f;
  float height_scale_ = 1.0f;
  float piloerection_01_ = 0.0f;
  uint32_t random_seed_ = 0x5EBA2026u;

  // Cached copy of host skin mesh topology for sebum overlay & contact-probe spatial lookup
  std::vector<float> host_positions_;
  std::vector<float> host_normals_;
  std::vector<uint32_t> host_indices_;
  std::vector<uint8_t> host_joint_a_;
  std::vector<uint8_t> host_joint_b_;
  std::vector<float> host_joint_wa_;

  std::vector<HairFollicleUnit> follicles_;
  PhysicalSebumField sebum_field_{};
  std::vector<DandruffFlake> dandruff_flakes_;
  bs::BioFluidMaterialProps sebum_catalog_props_{};
};

}  // namespace bs::anatomy
