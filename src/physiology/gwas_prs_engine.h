// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Stage 4.30 Clinical GWAS & Polygenic Risk Score (PRS) Engine (`bs_physiology`, C++26).
 *
 * Bridges peer-reviewed adult clinical GWAS loci stored in `HumanGenotype::snps` and polygenic
 * z-scores directly into:
 *   1. 13 quantitative Polygenic Risk Score (PRS) disease axes (log-odds z-score, population
 *      percentile 1-99%, odds ratio multiplier OR, and adult lifetime risk %):
 *      - CAD / AMI (9p21.3 CDKN2B-AS1, LDLR, APOE e4, FTO)
 *      - Type 2 Diabetes (TCF7L2, FTO, adiposity PRS)
 *      - Late-Onset Alzheimer's Dementia (APOE e4)
 *      - Parkinson's Disease (LRRK2 G2019S)
 *      - Venous Thromboembolism DVT/PE (Factor V Leiden R506Q)
 *      - MASLD & Liver Cirrhosis (PNPLA3 I148M, SERPINA1 Pi*Z, ADH1B, FTO)
 *      - Panacinar COPD / Emphysema (SERPINA1 Pi*Z)
 *      - Idiopathic Pulmonary Fibrosis (MUC5B promoter rs35705950)
 *      - Systemic Osteoporosis & Fracture Risk (COL1A1 Sp1, skeletal frame PRS)
 *      - Autoimmune Cluster — T1DM, RA, SLE, Graves' (PTPN22 R620W, HLA-DQ2.5)
 *      - Celiac Disease Villous Atrophy (HLA-DQ2.5)
 *      - Psoriasis Vulgaris Plaques (HLA-C*06:02)
 *      - Hyperuricemia & Gout (SLC2A9 Val253Ile)
 *   2. Per-disease Odds Ratio multipliers across all 55 ICD-11 conditions (`SystemicDiseaseKind`),
 *      enabling exact logistic-odds genotype-conditioned adult disease sampling.
 *
 * Strictly adults ONLY (18.0-95.0 years). All effect sizes are calibrated to order-of-magnitude
 * peer-reviewed GWAS / UK Biobank / ClinVar meta-analyses for mechanistic simulation.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/systemic_disease_engine.h"

namespace bs::physiology {

enum class GwasPrsAxis : uint8_t {
  CadAmi = 0u,
  Type2Diabetes = 1u,
  Alzheimers = 2u,
  Parkinsons = 3u,
  VenousThromboembolism = 4u,
  MasldCirrhosis = 5u,
  CopdEmphysema = 6u,
  PulmonaryFibrosisIpf = 7u,
  Osteoporosis = 8u,
  AutoimmuneCluster = 9u,
  CeliacDisease = 10u,
  PsoriasisVulgaris = 11u,
  GoutHyperuricemia = 12u,
  Count = 13u,
};

inline constexpr size_t kGwasPrsAxisCount = static_cast<size_t>(GwasPrsAxis::Count);
inline constexpr size_t kSystemicDiseaseKindCount = static_cast<size_t>(SystemicDiseaseKind::Count_);

struct GwasPrsAxisScore {
  GwasPrsAxis axis = GwasPrsAxis::CadAmi;
  const char* name = "";
  const char* key_loci = "";
  float z_score = 0.0f;           // Standardized PRS z-score vs general adult population [-3.5..+4.5]
  float odds_ratio = 1.0f;        // Multiplicative odds ratio relative to neutral adult genotype
  float percentile_0_100 = 50.0f; // Population risk percentile (1.0..99.9%)
  float lifetime_risk_pct = 5.0f; // Estimated adult lifetime cumulative risk (%)
};

struct GwasPrsReport {
  std::array<GwasPrsAxisScore, kGwasPrsAxisCount> axes{};
  std::array<float, kSystemicDiseaseKindCount> disease_odds_ratio{};
  float composite_cardiometabolic_z = 0.0f;
  float composite_autoimmune_z = 0.0f;
  float composite_neurodegen_z = 0.0f;
  float composite_pulmonary_z = 0.0f;
};

/// Evaluates all 13 clinical GWAS Polygenic Risk Score axes and 55-disease Odds Ratio multipliers.
[[nodiscard]] GwasPrsReport evaluate_gwas_prs(const HumanGenotype& gt) noexcept;

/// Returns the logistic-odds-scaled adult prevalence for `kind` given genotype `gt`.
[[nodiscard]] float genotype_conditioned_prevalence(
    SystemicDiseaseKind kind,
    const BodyGenome& genome,
    const GwasPrsReport& prs) noexcept;

/// Deterministically samples an adult `SystemicDiseaseStack` conditioned on both age/sex
/// epidemiology AND the individual's GWAS Polygenic Risk Scores (exact odds-ratio scaling).
[[nodiscard]] SystemicDiseaseStack sample_genotype_conditioned_disease_stack(
    const BodyGenome& genome,
    const HumanGenotype& gt,
    uint64_t seed) noexcept;

/// Applies a curated clinical GWAS risk archetype onto `gt.snps` (and returns true if recognized).
/// Supported slugs: "low_risk", "apoe4_hom", "metabolic_tcf7l2_pnpla3", "autoimmune_ptpn22_hlac",
/// "pulmonary_muc5b_serpina1", "thrombotic_f5leiden", "lrrk2_parkinsons", "hla_dq2_celiac",
/// "col1a1_osteoporosis".
[[nodiscard]] bool apply_gwas_risk_preset(std::string_view slug, HumanGenotype& gt) noexcept;

}  // namespace bs::physiology
