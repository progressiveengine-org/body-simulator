// SPDX-License-Identifier: AGPL-3.0-only
/**
 * C++26 Adult Skeletal & Bone Pathology Engine (`bs_anatomy`).
 *
 * Implements structural 3D bone remodeling, neoplastic tumor synthesis, radiological
 * Hounsfield Unit (HU) modulation, biomechanical fracture-tolerance degradation,
 * Mirels pathologic fracture scoring, and epidemiology metrics for major adult
 * skeletal pathologies:
 *   - Primary Bone Cancer: Osteosarcoma (Distal Femur & Proximal Tibia metaphyses)
 *     with 3D extra-osseous osteoid tumor mass, radiating "sunburst" periosteal
 *     spicules, Codman's triangle periosteal cuff, and internal osteolytic core
 *     (PMID:36481668, PMID:17244349, PMID:20213383, PMID:1069603).
 *   - Multiple Myeloma: Punched-out osteolytic lesions ("raindrop skull", spine,
 *     pelvis, femora) without reactive sclerosis (PMID:38468661, PMID:29429912).
 *   - Severe Osteoporosis: Cortical thinning, WHO T-score <= -2.5, Genant anterior
 *     thoracic wedge compression fractures & hyperkyphosis (PMID:38107796, PMID:33454384).
 *   - Adult Scoliosis: 3D coronal Cobb curve + coupled vertebral axial rotation &
 *     thoracic rib hump (PMID:27630444, PMID:31828343).
 *   - Ankylosing Spondylitis: "Bamboo spine" marginal syndesmophyte ossification,
 *     sacroiliac ankylosis, rigid ROM loss & chalk-stick fracture fragility
 *     (PMID:19299108, PMID:10875317, PMID:33826929).
 *   - Hip & Knee Osteoarthritis: Marginal periarticular osteophytes, subchondral
 *     sclerosis & joint space narrowing (PMID:35672094, PMID:8978176).
 *   - Paget's Disease of Bone: Anterior-lateral "saber shin" tibial bowing &
 *     hypertrophic mosaic cortical remodeling (PMID:27252741).
 */
#pragma once

#include <cstdint>
#include <string_view>

#include "anatomy/skeleton_mesh.h"
#include "core/body_params.h"

namespace bs::anatomy {

/// Anatomical target region categories for intelligent site-plausibility validation.
enum class AnatomicalSiteId : uint8_t {
  CraniumVault = 0,
  JawAlveolarArch = 1,
  DentalEnamelCrowns = 2,
  DentalGingivalCervical = 3,
  CervicalSpineC7 = 4,
  ThoracicLumbarSpine = 5,
  SternumCostalArch = 6,
  PelvisAcetabulum = 7,
  FemurMetaphysis = 8,
  FemurDiaphysis = 9,
  TibiaMetaphysis = 10,
  RadiusUlnaForearm = 11,
  HandDigits = 12,
  FootHalluxRay = 13,
};

/// Clinical anatomical plausibility rating for applying a pathology or anomaly to a target region.
enum class PathologyPlausibilityTier : uint8_t {
  ClassicPrimary = 0,         // High predilection / hallmark anatomical site
  KnownSecondary = 1,         // Recognized secondary clinical site
  RarePossible = 2,           // Biologically possible but uncommon (<3%)
  AnatomicallyImpossible = 3, // Structurally or embryologically impossible at this site
};

struct SitePlausibilityReport {
  SkeletalPathologyKind kind = SkeletalPathologyKind::Healthy;
  AnatomicalSiteId site = AnatomicalSiteId::FemurMetaphysis;
  PathologyPlausibilityTier tier = PathologyPlausibilityTier::ClassicPrimary;
  double relative_site_probability_pct = 0.0;  // 0.0..100.0%
  std::string_view rationale = "";
  std::string_view preferred_sites = "";
};

/// Evaluates whether applying `kind` at `site` is anatomically classic, secondary, rare, or impossible.
[[nodiscard]] SitePlausibilityReport evaluate_pathology_site_plausibility(
    SkeletalPathologyKind kind, AnatomicalSiteId site) noexcept;

/// Quantitative mechanical, radiological, and clinical impact of active skeletal pathology/anomaly stack.
struct PathologyBiomechImpact {
  SkeletalPathologyKind kind = SkeletalPathologyKind::Healthy;
  double effective_severity_01 = 0.0;
  uint32_t active_layer_count = 0u;

  // Multipliers applied directly to RNEA fracture limits & joint ROM (1.0 = healthy baseline)
  double l5_s1_strength_factor = 1.0;
  double femur_strength_factor = 1.0;
  double tibia_strength_factor = 1.0;
  double spinal_rom_factor = 1.0;
  double hip_knee_rom_factor = 1.0;
  double cortical_thickness_factor = 1.0;
  double bite_force_factor = 1.0;
  double mean_cortical_hu = 1350.0;

  // Clinical scoring, dental biofilm/tartar indices, congenital metrics & epidemiology
  double bmd_t_score = 0.2;                     // WHO Dual-Energy X-ray Absorptiometry (DXA) T-score
  int mirels_score = 0;                         // 0 (non-neoplastic) or 4..12 (>=9 = high pathologic fracture risk)
  int icdas_stage = 0;                          // 0 (healthy dentition) or 1..6 (ICDAS II adult dental caries stage)
  double dental_plaque_index_01 = 0.0;          // [0..1] Silness-Loe supragingival plaque biofilm coverage
  int dental_calculus_grade = 0;                // 0..3 Greene-Vermillion CI-S tartar grade
  double periodontal_bone_loss_mm = 0.0;        // 0..6.5 mm horizontal alveolar bone loss
  double dental_wear_mm = 0.0;                  // 0..3.5 mm bruxism occlusal/incisal attrition loss
  double dental_stain_index_01 = 0.0;           // 0..1.0 extrinsic smoker/tar/coffee staining intensity
  uint32_t dental_restoration_count = 0u;       // Count of active fillings, crowns, bridges & titanium implants
  bool has_purulent_abscess = false;            // Active intradental/periapical pus pocket
  double haller_index = 2.5;                    // Normal ~2.5; Pectus Excavatum >= 3.25
  double hallux_valgus_deg = 9.0;               // Normal <= 15 deg; Hallux Valgus 20..44 deg
  double annual_incidence_per_million = 0.0;    // Age/sex-adjusted adult annual incidence per 1,000,000
  double adult_prevalence_pct = 0.0;            // Estimated point prevalence (% of living adults in matching cohort)
  bool affects_right_femur = false;
  bool affects_right_tibia = false;
  bool affects_spine = false;
  bool affects_cranium = false;
  bool affects_dentition = false;
  bool has_congenital_anomaly = false;

  std::string_view clinical_name = "Healthy Adult Skeleton";
  std::string_view icd11_code = "None";
  std::string_view radiographic_hallmark = "Intact cortical walls, preserved trabecular architecture & joint spaces";
  std::string_view pmid_references = "PMID:36177864";
};

/// Evaluates combined clinical, radiological, biomechanical, and epidemiological impact from `BodyGenome`
/// (combining `skeletal_pathology` and all active `pathology_layers`).
[[nodiscard]] PathologyBiomechImpact compute_pathology_biomech_impact(const BodyGenome& genome) noexcept;

/// Synthesizes structural 3D geometry for ALL active conditions in `BodyGenome` (bone tumors, dental
/// caries/plaque/calculus/hypoplasia, metabolic/spine disorders, and congenital anomalies/hypoplasias)
/// directly onto an evaluated `ProceduralSkeleton`.
void apply_skeletal_pathology_to_skeleton(ProceduralSkeleton& skel, const BodyGenome& genome);

}  // namespace bs::anatomy
