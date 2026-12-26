// SPDX-License-Identifier: AGPL-3.0-only
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/gwas_prs_engine.h"
#include "physiology/systemic_disease_engine.h"

#define BS_GCHECK(cond, msg)                                                                   \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      std::fprintf(stderr, "[gwas_prs_test] FAILED line %d: %s\n", __LINE__, (msg));           \
      return 1;                                                                                \
    }                                                                                          \
  } while (false)

int main() {
  using namespace bs;
  using namespace bs::physiology;

  // 1. Validate baseline neutral adult genotype (all 31 SNPs within 0..2, moderate PRS percentiles)
  HumanGenotype base = make_character_genotype_preset(CharacterGenotypePreset::CanonicalFemale23);
  BS_GCHECK(validate_human_genotype(base).empty(), "canonical genotype passes 31-SNP validation");
  const auto prs_base = evaluate_gwas_prs(base);
  for (const auto& ax : prs_base.axes) {
    BS_GCHECK(std::isfinite(ax.z_score) && std::isfinite(ax.odds_ratio) &&
                  ax.percentile_0_100 >= 0.1f && ax.percentile_0_100 <= 99.9f &&
                  ax.lifetime_risk_pct > 0.0f && ax.lifetime_risk_pct < 99.0f,
              "every GWAS PRS axis produces finite bounded scores");
  }

  // 2. Validate APOE e4 homozygosity -> ~12x Alzheimer's odds ratio & >95th percentile
  HumanGenotype g_apoe = base;
  g_apoe.age_years = 72.0;
  BS_GCHECK(apply_gwas_risk_preset("apoe4_hom", g_apoe), "apply apoe4_hom preset");
  const auto prs_apoe = evaluate_gwas_prs(g_apoe);
  const auto& alz_ax = prs_apoe.axes[static_cast<size_t>(GwasPrsAxis::Alzheimers)];
  BS_GCHECK(alz_ax.odds_ratio > 10.0f && alz_ax.percentile_0_100 > 95.0f,
            "APOE e4/e4 yields >10x Alzheimer's OR and >95th percentile");
  BS_GCHECK(prs_apoe.disease_odds_ratio[static_cast<size_t>(SystemicDiseaseKind::CoronaryArteryDisease)] > 2.2f,
            "APOE e4 + 9p21 + LDLR elevates CAD odds ratio");

  // 3. Validate Factor V Leiden, MUC5B, HLA-C*06:02, PNPLA3+TCF7L2, PTPN22, COL1A1
  {
    HumanGenotype g_vte = base;
    BS_GCHECK(apply_gwas_risk_preset("thrombotic_f5leiden", g_vte), "apply f5_leiden");
    const auto r = evaluate_gwas_prs(g_vte);
    BS_GCHECK(r.axes[static_cast<size_t>(GwasPrsAxis::VenousThromboembolism)].odds_ratio > 20.0f,
              "Homozygous Factor V Leiden dramatically raises VTE OR");
  }
  {
    HumanGenotype g_pul = base;
    BS_GCHECK(apply_gwas_risk_preset("pulmonary_muc5b_serpina1", g_pul), "apply pulmonary_muc5b_serpina1");
    const auto r = evaluate_gwas_prs(g_pul);
    BS_GCHECK(r.axes[static_cast<size_t>(GwasPrsAxis::PulmonaryFibrosisIpf)].odds_ratio > 10.0f &&
                  r.axes[static_cast<size_t>(GwasPrsAxis::CopdEmphysema)].odds_ratio > 10.0f,
              "MUC5B + SERPINA1 Pi*Z elevate IPF and panacinar COPD odds ratios");
  }
  {
    HumanGenotype g_auto = base;
    BS_GCHECK(apply_gwas_risk_preset("autoimmune_ptpn22_hlac", g_auto), "apply autoimmune_ptpn22_hlac");
    const auto r = evaluate_gwas_prs(g_auto);
    BS_GCHECK(r.axes[static_cast<size_t>(GwasPrsAxis::PsoriasisVulgaris)].odds_ratio > 7.0f &&
                  r.axes[static_cast<size_t>(GwasPrsAxis::CeliacDisease)].odds_ratio > 10.0f &&
                  r.axes[static_cast<size_t>(GwasPrsAxis::AutoimmuneCluster)].odds_ratio > 5.0f,
              "PTPN22 + HLA-DQ2.5 + HLA-C*06:02 strongly elevate autoimmune/Celiac/Psoriasis PRS");
  }
  {
    HumanGenotype g_ost = base;
    BS_GCHECK(apply_gwas_risk_preset("col1a1_osteoporosis", g_ost), "apply col1a1_osteoporosis");
    const auto ph_ost = evaluate_human_genotype(g_ost);
    const auto ph_ref = evaluate_human_genotype(base);
    BS_GCHECK(ph_ost.derived_bone_density_z < ph_ref.derived_bone_density_z - 1.0f,
              "COL1A1 Sp1 + slight frame reduces derived skeletal bone density z-score");
  }

  // 4. Monte-Carlo Adult Cohort Enrichment Check (400 deterministic seeds, 65y adults):
  //    High metabolic PRS cohort MUST develop substantially higher T2DM & MASLD incidence than low-risk cohort!
  HumanGenotype g_lo = base; g_lo.age_years = 65.0;
  HumanGenotype g_hi = base; g_hi.age_years = 65.0;
  BS_GCHECK(apply_gwas_risk_preset("low_risk", g_lo), "low_risk preset");
  BS_GCHECK(apply_gwas_risk_preset("metabolic_tcf7l2_pnpla3", g_hi), "metabolic preset");
  BodyGenome bg_lo{}, bg_hi{};
  apply_genotype_to_body_genome(bg_lo, g_lo);
  apply_genotype_to_body_genome(bg_hi, g_hi);
  int t2d_lo = 0, t2d_hi = 0, masld_lo = 0, masld_hi = 0;
  for (uint64_t seed = 1u; seed <= 400u; ++seed) {
    const auto st_lo = sample_genotype_conditioned_disease_stack(bg_lo, g_lo, seed);
    const auto st_hi = sample_genotype_conditioned_disease_stack(bg_hi, g_hi, seed);
    for (uint8_t i = 0; i < st_lo.count; ++i) {
      if (st_lo.items[i].kind == SystemicDiseaseKind::Type2Diabetes) ++t2d_lo;
      if (st_lo.items[i].kind == SystemicDiseaseKind::Masld) ++masld_lo;
    }
    for (uint8_t i = 0; i < st_hi.count; ++i) {
      if (st_hi.items[i].kind == SystemicDiseaseKind::Type2Diabetes) ++t2d_hi;
      if (st_hi.items[i].kind == SystemicDiseaseKind::Masld) ++masld_hi;
    }
  }
  std::printf("[gwas_prs_test] 400-adult cohort (65y): T2DM low=%d vs high=%d; MASLD low=%d vs high=%d\n",
              t2d_lo, t2d_hi, masld_lo, masld_hi);
  BS_GCHECK(t2d_hi > t2d_lo * 2 && masld_hi > masld_lo * 2,
            "High metabolic GWAS PRS enriches T2DM and MASLD incidence by >2x in adult cohort");

  // 5. Reject out-of-range SNP dosage (>2)
  HumanGenotype bad = base;
  bad.snps.rs429358_apoe_e4 = 3u;
  BS_GCHECK(!validate_human_genotype(bad).empty(), "rejects invalid diploid allele dosage > 2");

  std::printf("[PASS] bs_gwas_prs_test (31 SNPs, 13 GWAS PRS axes -> 55 ICD-11 diseases + cohort enrichment)\n");
  return 0;
}
