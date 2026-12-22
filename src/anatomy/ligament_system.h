// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.1: Adult Human Ligaments, Joint Capsules & Interosseous Membranes (`LigamentCapsuleSystem`).
 *
 * Procedurally synthesizes dense Type-I collagen fibrous ligaments, synovial joint capsule
 * sleeves, and interosseous/obturator membranes anchored 100% dynamically onto live CT bone
 * surface enthesis projections (zero hardcoded world coordinates — automatically tracks any
 * bone morph, age 18-95, sex, height, BMI, or post-factum osteological refinement!).
 *
 * Biomechanical model (Fung 1993; Woo et al. 1991, PMID:1895249; Butler et al. 1986):
 *   - Nonlinear J-curve collagen-I stress-strain law (crimp toe region + stiff linear zone)
 *   - Coupled to `BodyGenome`: age-related tensile decline (Woo 1991), `ECMMaterialProfile`
 *     (collagen I / elastin / fibrillin-1 / lysyl-oxidase crosslinks — Marfan & EDS spectrum),
 *     and pregnancy Relaxin-mediated pelvic/capsular laxity (`pregnancy_weeks`).
 *   - Clinical Grade I-III sprain & complete rupture solver with frayed hemorrhagic 3D stumps.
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

enum class LigamentRegionMask : uint32_t {
  None         = 0u,
  Shoulder     = 1u << 0u,  // AC capsule, Conoid, Trapezoid, Coracoacromial, Coracohumeral, SGHL/MGHL/IGHL, SC, Costoclavicular
  ElbowForearm = 1u << 1u,  // Annular, UCL, RCL, Forearm Interosseous Membrane & Oblique Cord
  SpineThorax  = 1u << 2u,  // ALL, PLL, Supraspinous, Nuchal, Interspinous, Ligamenta Flava
  PelvisHip    = 1u << 3u,  // Iliofemoral Y, Pubofemoral, Ischiofemoral, Capitis Femoris, Sacrotuberous/Sacrospinous, SI, Inguinal, Obturator
  KneeLeg      = 1u << 4u,  // ACL, PCL, MCL, LCL, Patellar Ligament, Crural Interosseous Membrane, AITFL/PITFL
  AnkleFoot    = 1u << 5u,  // ATFL, CFL, PTFL, Medial Deltoid complex, Long Plantar Ligament
  All          = 0x3Fu,
};

[[nodiscard]] inline constexpr LigamentRegionMask operator|(LigamentRegionMask a, LigamentRegionMask b) noexcept {
  return static_cast<LigamentRegionMask>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
[[nodiscard]] inline constexpr bool has_region(LigamentRegionMask mask, LigamentRegionMask bit) noexcept {
  return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0u;
}

enum class LigamentInjuryPreset : uint8_t {
  None = 0,
  AclCompleteRupture = 1,       // Grade III mid-substance ACL rupture (right knee)
  MclSprainGradeII = 2,         // Grade II partial superficial MCL tear (right knee)
  AnkleAtflTear = 3,            // Grade III ATFL rupture + Grade II CFL sprain (right ankle)
  AcSeparationRockwoodIII = 4,  // Rockwood Type III complete AC capsule + Conoid/Trapezoid rupture (right shoulder)
  ShoulderBankartIghlTear = 5,  // Anterior-inferior glenohumeral ligament (IGHL/MGHL) avulsion tear (right shoulder)
  CervicalWhiplashAllSprain = 6,// C5-C6 Anterior Longitudinal Ligament Grade II hyperextension sprain
};

struct LigamentBuildOptions {
  LigamentRegionMask regions = LigamentRegionMask::All;
  LigamentInjuryPreset injury = LigamentInjuryPreset::None;
  bool right_side_injury = true;
  bool include_capsules = true;
  bool include_interosseous_membranes = true;
  float global_strain_probe = 0.0f;  // Optional uniform physiological test strain [0.0..0.20] for biomechanical evaluation
};

/// Quantitative nonlinear J-curve biomechanical readout for one synthesized ligament or membrane.
struct LigamentMechanicalState {
  std::string name;
  std::string ta2_code;
  std::string latin_name;
  std::string bone_a;
  std::string bone_b;
  LigamentRegionMask region = LigamentRegionMask::Shoulder;
  BoneMaterialKind material = BoneMaterialKind::FibrousLigament;
  float rest_length_mm = 0.0f;
  float current_length_mm = 0.0f;
  float cross_section_mm2 = 0.0f;
  float tangent_modulus_mpa = 0.0f;     // Effective collagen-I linear modulus after age/ECM/Relaxin scaling
  float toe_strain = 0.032f;            // Collagen crimp uncrimping transition strain
  float failure_strain = 0.14f;         // Ultimate structural failure strain
  float ultimate_load_n = 0.0f;         // Effective ultimate failure load (N, Woo 1991 age-scaled)
  float current_strain = 0.0f;          // Active axial strain (0 = rest)
  float tension_force_n = 0.0f;         // Nonlinear J-curve restoring tensile force (N)
  float safety_factor = 100.0f;         // ultimate_load_n / max(tension_force_n, 1e-3)
  uint8_t sprain_grade = 0u;            // 0 = Intact, 1 = Grade I, 2 = Grade II partial, 3 = Grade III complete rupture
  bool is_elastin_rich = false;         // True for Ligamenta flava / Nuchal ligament (higher compliance)
  bool is_pelvic_relaxin_target = false;// True for pelvic/SI/hip ligaments softened by pregnancy Relaxin
};

/// Full output of `LigamentCapsuleSystem`: watertight fixed-topology meshes + biomechanical states.
struct LigamentAssemblyResult {
  std::vector<ProceduralBoneMesh> meshes;         // Grouped by anatomical region (fixed morph=1 topology per region!)
  std::vector<LigamentMechanicalState> states;    // Per-ligament quantitative J-curve & sprain diagnostics
  uint32_t total_ligaments_built = 0u;
  uint32_t intact_count = 0u;
  uint32_t injured_count = 0u;
  float relaxin_compliance_factor = 1.0f;         // > 1.0 during pregnancy (relaxin remodeling)
  float ecm_stiffness_factor = 1.0f;              // Modulated by collagen_I / crosslink / age
};

/// Evaluates the Fung/Woo nonlinear collagen-I J-curve tensile force (N) for a single ligament state at `strain`.
[[nodiscard]] float evaluate_ligament_j_curve_force_n(
    const LigamentMechanicalState& st, float strain) noexcept;

/// Synthesizes live bone-anchored 3D ligaments, joint capsules, and interosseous membranes directly onto `skel`
/// without hardcoding world coordinates (`100% morph=1` topological invariance for intact assemblies).
[[nodiscard]] LigamentAssemblyResult build_skeleton_ligaments_and_capsules(
    const ProceduralSkeleton& skel, const BodyGenome& genome, const LigamentBuildOptions& opts = {});

/// Convenience helper: appends all generated ligament/capsule meshes directly into `skel.parts`.
LigamentAssemblyResult attach_ligaments_to_skeleton(
    ProceduralSkeleton& skel, const BodyGenome& genome, const LigamentBuildOptions& opts = {});

/// Parses CLI/UI strings ("all", "shoulder", "knee", "pelvis", "spine", "elbow", "ankle") into a region mask.
[[nodiscard]] LigamentRegionMask parse_ligament_region_mask(std::string_view token) noexcept;

/// Parses CLI/UI injury preset strings ("none", "acl", "mcl", "atfl", "ac_rockwood3", "bankart", "whiplash").
[[nodiscard]] LigamentInjuryPreset parse_ligament_injury_preset(std::string_view token) noexcept;

}  // namespace bs::anatomy
