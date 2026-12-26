// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/gwas_prs_engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace bs::physiology {
namespace {

constexpr float kSqrt2 = 1.4142135623730950488f;

inline float clampf(float v, float lo, float hi) noexcept {
  return std::clamp(v, lo, hi);
}

inline float normal_cdf_pct(float z) noexcept {
  const float p = 0.5f * std::erfc(-z / kSqrt2);
  return clampf(p * 100.0f, 0.1f, 99.9f);
}

inline float odds_scale_prob(float base_p, float odds_ratio) noexcept {
  const float p = clampf(base_p, 1e-5f, 0.9999f);
  const float rr = clampf(odds_ratio, 0.05f, 60.0f);
  const float odds = (p / (1.0f - p)) * rr;
  return clampf(odds / (1.0f + odds), 0.0f, 0.985f);
}

inline uint64_t splitmix64(uint64_t& x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

inline float u01(uint64_t& rng) noexcept {
  return static_cast<float>(splitmix64(rng) >> 40) * (1.0f / 16777216.0f);
}

inline std::string lower_slug(std::string_view sv) {
  std::string s;
  s.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') s.push_back('_');
    else s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return s;
}

inline size_t d_ix(SystemicDiseaseKind k) noexcept {
  return static_cast<size_t>(k);
}

inline size_t a_ix(GwasPrsAxis a) noexcept {
  return static_cast<size_t>(a);
}

}  // namespace

GwasPrsReport evaluate_gwas_prs(const HumanGenotype& gt) noexcept {
  GwasPrsReport rep{};
  rep.disease_odds_ratio.fill(1.0f);
  const auto& s = gt.snps;

  // Extract bounded diploid dosages (0..2)
  const float d_apoe   = static_cast<float>(std::min<uint8_t>(s.rs429358_apoe_e4, 2u));
  const float d_tcf7   = static_cast<float>(std::min<uint8_t>(s.rs7903146_tcf7l2_t, 2u));
  const float d_9p21   = static_cast<float>(std::min<uint8_t>(s.rs1333049_9p21_c, 2u));
  const float d_ldlr   = static_cast<float>(std::min<uint8_t>(s.rs6511720_ldlr_g, 2u));
  const float d_serp   = static_cast<float>(std::min<uint8_t>(s.rs28929474_serpina1_z, 2u));
  const float d_pnpla3 = static_cast<float>(std::min<uint8_t>(s.rs738409_pnpla3_g, 2u));
  const float d_col1a1 = static_cast<float>(std::min<uint8_t>(s.rs1800012_col1a1_t, 2u));
  const float d_f5l    = static_cast<float>(std::min<uint8_t>(s.rs6025_f5_leiden_a, 2u));
  const float d_ptpn22 = static_cast<float>(std::min<uint8_t>(s.rs2476601_ptpn22_t, 2u));
  const float d_hladq2 = static_cast<float>(std::min<uint8_t>(s.rs2187668_hla_dq2_t, 2u));
  const float d_lrrk2  = static_cast<float>(std::min<uint8_t>(s.rs34637584_lrrk2_a, 2u));
  const float d_slc2a9 = static_cast<float>(std::min<uint8_t>(s.rs16890979_slc2a9_c, 2u));
  const float d_hlac06 = static_cast<float>(std::min<uint8_t>(s.rs10484554_hla_c06_t, 2u));
  const float d_muc5b  = static_cast<float>(std::min<uint8_t>(s.rs35705950_muc5b_t, 2u));
  const float d_fto    = static_cast<float>(std::min<uint8_t>(s.rs9939609_fto_a, 2u));
  const float d_adh1b  = static_cast<float>(std::min<uint8_t>(s.rs1229984_adh1b_t, 2u));

  const float z_adip   = clampf(gt.polygenic_adiposity_z, -3.0f, 3.0f);
  const float z_frame  = clampf(gt.polygenic_frame_z, -3.0f, 3.0f);
  const float z_musc   = clampf(gt.polygenic_muscle_z, -3.0f, 3.0f);

  auto set_axis = [&](GwasPrsAxis ax, const char* name, const char* loci,
                      float log_or, float sd_pop, float base_lifetime_p) -> float {
    const float rr = std::exp(clampf(log_or, -2.2f, 3.7f));
    const float z  = clampf(log_or / std::max(0.15f, sd_pop), -3.2f, 4.4f);
    auto& dst = rep.axes[a_ix(ax)];
    dst.axis = ax;
    dst.name = name;
    dst.key_loci = loci;
    dst.z_score = z;
    dst.odds_ratio = rr;
    dst.percentile_0_100 = normal_cdf_pct(z);
    dst.lifetime_risk_pct = odds_scale_prob(base_lifetime_p, rr) * 100.0f;
    return rr;
  };

  // 1. CAD / AMI / Atherosclerosis: 9p21.3 (OR ~1.30/allele) + LDLR (1.18) + APOE e4 (1.35) + FTO + adiposity
  const float log_cad = 0.27f * d_9p21 + 0.17f * (d_ldlr - 1.0f) + 0.30f * d_apoe + 0.10f * d_fto + 0.22f * z_adip;
  const float or_cad = set_axis(GwasPrsAxis::CadAmi, "Coronary Artery Disease & AMI",
                                "9p21.3 (rs1333049), LDLR (rs6511720), APOE e4", log_cad, 0.42f, 0.16f);

  // 2. Type 2 Diabetes: TCF7L2 (OR ~1.40/allele) + FTO (1.18/allele) + adiposity PRS
  const float log_t2d = 0.34f * d_tcf7 + 0.17f * d_fto + 0.38f * z_adip - 0.10f * z_musc;
  const float or_t2d = set_axis(GwasPrsAxis::Type2Diabetes, "Type 2 Diabetes Mellitus",
                                "TCF7L2 (rs7903146), FTO (rs9939609)", log_t2d, 0.46f, 0.14f);

  // 3. Late-Onset Alzheimer's Dementia: APOE e4 (OR ~3.2 het, ~12.0 hom — Corder et al. 1993)
  const float log_alz = (d_apoe >= 1.5f) ? std::log(12.0f) : (d_apoe >= 0.5f ? std::log(3.2f) : 0.0f);
  const float or_alz = set_axis(GwasPrsAxis::Alzheimers, "Late-Onset Alzheimer's Dementia",
                                "APOE e4 (rs429358)", log_alz, 0.72f, 0.09f);

  // 4. Parkinson's Disease: LRRK2 G2019S (OR ~6.5 het, ~14 hom)
  const float log_pk = (d_lrrk2 >= 1.5f) ? std::log(14.0f) : (d_lrrk2 >= 0.5f ? std::log(6.5f) : 0.0f);
  const float or_pk = set_axis(GwasPrsAxis::Parkinsons, "Parkinson's Disease",
                               "LRRK2 G2019S (rs34637584)", log_pk, 0.65f, 0.018f);

  // 5. Venous Thromboembolism (DVT / PE): Factor V Leiden R506Q (OR ~5.5 het, ~32 hom — Bertina 1994)
  const float log_vte = (d_f5l >= 1.5f) ? std::log(32.0f) : (d_f5l >= 0.5f ? std::log(5.5f) : 0.0f);
  const float or_vte = set_axis(GwasPrsAxis::VenousThromboembolism, "Pulmonary Embolism & DVT",
                                "Factor V Leiden R506Q (rs6025)", log_vte, 0.75f, 0.045f);

  // 6. MASLD & Liver Cirrhosis: PNPLA3 I148M (OR ~2.1/allele) + SERPINA1 Pi*Z + FTO - ADH1B (protective against alcohol)
  const float log_liv = 0.74f * d_pnpla3 + 0.68f * d_serp + 0.14f * d_fto + 0.28f * z_adip - 0.25f * d_adh1b;
  const float or_liv = set_axis(GwasPrsAxis::MasldCirrhosis, "MASLD & Liver Cirrhosis",
                                "PNPLA3 I148M (rs738409), SERPINA1 Pi*Z", log_liv, 0.58f, 0.12f);

  // 7. Panacinar COPD / Emphysema: SERPINA1 Pi*Z (OR ~2.2 het, ~16 hom — Alpha-1 Antitrypsin Deficiency)
  const float log_copd = (d_serp >= 1.5f) ? std::log(16.0f) : (d_serp >= 0.5f ? std::log(2.2f) : 0.0f);
  const float or_copd = set_axis(GwasPrsAxis::CopdEmphysema, "COPD & Alpha-1 Emphysema",
                                 "SERPINA1 Pi*Z (rs28929474)", log_copd, 0.65f, 0.08f);

  // 8. Idiopathic Pulmonary Fibrosis (IPF): MUC5B promoter rs35705950 (OR ~5.0 het, ~15 hom — Seibold 2011)
  const float log_ipf = (d_muc5b >= 1.5f) ? std::log(15.0f) : (d_muc5b >= 0.5f ? std::log(5.0f) : 0.0f);
  const float or_ipf = set_axis(GwasPrsAxis::PulmonaryFibrosisIpf, "Idiopathic Pulmonary Fibrosis",
                                "MUC5B promoter (rs35705950)", log_ipf, 0.72f, 0.008f);

  // 9. Osteoporosis & Fracture Risk: COL1A1 Sp1 (OR ~1.55/allele) - skeletal frame & muscle z-scores
  const float log_ost = 0.44f * d_col1a1 - 0.34f * z_frame - 0.16f * z_musc;
  const float or_ost = set_axis(GwasPrsAxis::Osteoporosis, "Systemic Osteoporosis & Fracture",
                                "COL1A1 Sp1 (rs1800012), Frame PRS", log_ost, 0.48f, (gt.sex == BiologicalSex::Female ? 0.24f : 0.10f));

  // 10. Autoimmune Cluster (T1DM, RA, SLE, Graves'): PTPN22 R620W (OR ~1.85/allele) + HLA-DQ2.5 (OR ~1.6/allele)
  const float log_auto = 0.62f * d_ptpn22 + 0.46f * d_hladq2;
  const float or_auto = set_axis(GwasPrsAxis::AutoimmuneCluster, "Autoimmune (T1DM, RA, SLE, Graves')",
                                 "PTPN22 R620W (rs2476601), HLA-DQ2.5", log_auto, 0.52f, 0.045f);

  // 11. Celiac Disease Villous Atrophy: HLA-DQ2.5 (OR ~6.0 het, ~18 hom)
  const float log_cel = (d_hladq2 >= 1.5f) ? std::log(18.0f) : (d_hladq2 >= 0.5f ? std::log(6.0f) : -0.45f);
  const float or_cel = set_axis(GwasPrsAxis::CeliacDisease, "Celiac Disease (Villous Atrophy)",
                                "HLA-DQA1*05 / DQ2.5 (rs2187668)", log_cel, 0.78f, 0.012f);

  // 12. Psoriasis Vulgaris: HLA-C*06:02 (OR ~3.5 het, ~9.0 hom)
  const float log_pso = (d_hlac06 >= 1.5f) ? std::log(9.0f) : (d_hlac06 >= 0.5f ? std::log(3.5f) : 0.0f);
  const float or_pso = set_axis(GwasPrsAxis::PsoriasisVulgaris, "Psoriasis Vulgaris",
                                "HLA-C*06:02 (rs10484554)", log_pso, 0.65f, 0.028f);

  // 13. Hyperuricemia & Gout: SLC2A9 Val253Ile (risk C-allele OR ~1.75/allele) + adiposity
  const float log_gou = 0.56f * (d_slc2a9 - 1.0f) + 0.20f * z_adip;
  const float or_gou = set_axis(GwasPrsAxis::GoutHyperuricemia, "Gout & Hyperuricemia",
                                "SLC2A9 Val253Ile (rs16890979)", log_gou, 0.50f, (gt.sex == BiologicalSex::Male ? 0.065f : 0.022f));

  // Map all 13 GWAS PRS axes cleanly onto the 55 ICD-11 SystemicDiseaseKind conditions!
  using K = SystemicDiseaseKind;
  rep.disease_odds_ratio[d_ix(K::CoronaryArteryDisease)]        = or_cad;
  rep.disease_odds_ratio[d_ix(K::AcuteMyocardialInfarction)]     = or_cad;
  rep.disease_odds_ratio[d_ix(K::PeripheralArteryDisease)]       = std::pow(or_cad, 0.85f);
  rep.disease_odds_ratio[d_ix(K::IschemicStrokeTia)]             = std::pow(or_cad, 0.75f);
  rep.disease_odds_ratio[d_ix(K::ThoracicAorticAneurysm)]        = std::exp(0.28f * d_9p21);
  rep.disease_odds_ratio[d_ix(K::ArterialHypertension)]          = std::exp(0.14f * d_9p21 + 0.24f * z_adip);
  rep.disease_odds_ratio[d_ix(K::HeartFailureReducedEF)]         = std::pow(or_cad, 0.65f);
  rep.disease_odds_ratio[d_ix(K::HeartFailurePreservedEF)]       = std::exp(0.25f * z_adip + 0.14f * d_tcf7);
  rep.disease_odds_ratio[d_ix(K::Type2Diabetes)]                 = or_t2d;
  rep.disease_odds_ratio[d_ix(K::ObstructiveSleepApnea)]         = std::exp(0.32f * z_adip + 0.14f * d_fto);
  rep.disease_odds_ratio[d_ix(K::PolycysticOvarySyndrome)]       = std::exp(0.20f * z_adip + 0.18f * d_tcf7);
  rep.disease_odds_ratio[d_ix(K::AlzheimersDementia)]            = or_alz;
  rep.disease_odds_ratio[d_ix(K::ParkinsonsDisease)]             = or_pk;
  rep.disease_odds_ratio[d_ix(K::PulmonaryEmbolismDvt)]          = or_vte;
  rep.disease_odds_ratio[d_ix(K::Masld)]                         = or_liv;
  rep.disease_odds_ratio[d_ix(K::LiverCirrhosis)]                = std::pow(or_liv, 0.92f);
  rep.disease_odds_ratio[d_ix(K::CholelithiasisCholecystitis)]   = std::exp(0.22f * z_adip + 0.16f * d_pnpla3);
  rep.disease_odds_ratio[d_ix(K::Copd)]                          = or_copd;
  rep.disease_odds_ratio[d_ix(K::PulmonaryFibrosisIpf)]          = or_ipf;
  rep.disease_odds_ratio[d_ix(K::OsteoporosisSystemic)]          = or_ost;
  rep.disease_odds_ratio[d_ix(K::Type1Diabetes)]                 = or_auto;
  rep.disease_odds_ratio[d_ix(K::RheumatoidArthritis)]           = std::exp(0.66f * d_ptpn22 + 0.18f * d_hladq2);
  rep.disease_odds_ratio[d_ix(K::SystemicLupusErythematosus)]    = std::exp(0.58f * d_ptpn22 + 0.42f * d_hladq2);
  rep.disease_odds_ratio[d_ix(K::Hyperthyroidism)]               = std::exp(0.56f * d_ptpn22 + 0.25f * d_hladq2);
  rep.disease_odds_ratio[d_ix(K::Hypothyroidism)]                = std::exp(0.42f * d_ptpn22 + 0.20f * d_hladq2);
  rep.disease_odds_ratio[d_ix(K::AddisonsDisease)]               = std::exp(0.45f * d_ptpn22 + 0.35f * d_hladq2);
  rep.disease_odds_ratio[d_ix(K::CeliacDisease)]                 = or_cel;
  rep.disease_odds_ratio[d_ix(K::PsoriasisVulgaris)]             = or_pso;
  rep.disease_odds_ratio[d_ix(K::GoutHyperuricemia)]             = or_gou;
  rep.disease_odds_ratio[d_ix(K::Nephrolithiasis)]               = std::pow(or_gou, 0.55f);
  rep.disease_odds_ratio[d_ix(K::ChronicKidneyDisease)]          = std::pow(or_t2d, 0.45f) * std::exp(0.16f * z_adip);

  // Composite domain z-scores for dashboard summary
  rep.composite_cardiometabolic_z =
      0.40f * rep.axes[a_ix(GwasPrsAxis::CadAmi)].z_score +
      0.35f * rep.axes[a_ix(GwasPrsAxis::Type2Diabetes)].z_score +
      0.25f * rep.axes[a_ix(GwasPrsAxis::MasldCirrhosis)].z_score;
  rep.composite_autoimmune_z =
      0.45f * rep.axes[a_ix(GwasPrsAxis::AutoimmuneCluster)].z_score +
      0.30f * rep.axes[a_ix(GwasPrsAxis::CeliacDisease)].z_score +
      0.25f * rep.axes[a_ix(GwasPrsAxis::PsoriasisVulgaris)].z_score;
  rep.composite_neurodegen_z =
      0.60f * rep.axes[a_ix(GwasPrsAxis::Alzheimers)].z_score +
      0.40f * rep.axes[a_ix(GwasPrsAxis::Parkinsons)].z_score;
  rep.composite_pulmonary_z =
      0.55f * rep.axes[a_ix(GwasPrsAxis::PulmonaryFibrosisIpf)].z_score +
      0.45f * rep.axes[a_ix(GwasPrsAxis::CopdEmphysema)].z_score;

  return rep;
}

float genotype_conditioned_prevalence(
    SystemicDiseaseKind kind,
    const BodyGenome& genome,
    const GwasPrsReport& prs) noexcept {
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool male = (genome.sex == BiologicalSex::Male);
  const float base_p = systemic_disease_adult_prevalence(kind, age, male);
  if (base_p <= 1e-6f) return 0.0f;
  const size_t idx = d_ix(kind);
  const float rr = (idx < kSystemicDiseaseKindCount) ? prs.disease_odds_ratio[idx] : 1.0f;
  return odds_scale_prob(base_p, rr);
}

SystemicDiseaseStack sample_genotype_conditioned_disease_stack(
    const BodyGenome& genome,
    const HumanGenotype& gt,
    uint64_t seed) noexcept {
  SystemicDiseaseStack out{};
  const auto prs = evaluate_gwas_prs(gt);
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  uint64_t rng = seed ^ 0x4757415350525331ULL;

  // Deterministic pass across all 55 diseases (1..Count_-1) scaled by exact GWAS logistic-odds multipliers
  for (size_t i = 1u; i < kSystemicDiseaseKindCount; ++i) {
    if (out.count >= kMaxSystemicDiseases) break;
    const auto k = static_cast<SystemicDiseaseKind>(i);
    const float p = genotype_conditioned_prevalence(k, genome, prs);
    if (p <= 0.0f) continue;
    if (u01(rng) < p) {
      // Higher genetic odds ratio mildly increases penetrant clinical severity & onset duration
      const float rr = prs.disease_odds_ratio[i];
      const float gen_boost = clampf(0.08f * std::log(std::max(1.0f, rr)), 0.0f, 0.25f);
      const float sev = clampf(0.25f + 0.55f * u01(rng) + gen_boost, 0.15f, 0.96f);
      const float max_dur = std::max(0.5f, (age - 18.0f) * 0.45f);
      const float dur = clampf(0.5f + u01(rng) * std::min(18.0f, max_dur), 0.25f, 25.0f);
      (void)add_systemic_disease(out, k, sev, dur);
    }
  }
  return out;
}

bool apply_gwas_risk_preset(std::string_view slug, HumanGenotype& gt) noexcept {
  const std::string s = lower_slug(slug);
  auto& snp = gt.snps;
  if (s == "low_risk" || s == "baseline" || s == "healthy") {
    snp.rs429358_apoe_e4 = 0u;
    snp.rs7903146_tcf7l2_t = 0u;
    snp.rs1333049_9p21_c = 0u;
    snp.rs6511720_ldlr_g = 0u;
    snp.rs28929474_serpina1_z = 0u;
    snp.rs738409_pnpla3_g = 0u;
    snp.rs1800012_col1a1_t = 0u;
    snp.rs6025_f5_leiden_a = 0u;
    snp.rs2476601_ptpn22_t = 0u;
    snp.rs2187668_hla_dq2_t = 0u;
    snp.rs34637584_lrrk2_a = 0u;
    snp.rs16890979_slc2a9_c = 0u;
    snp.rs10484554_hla_c06_t = 0u;
    snp.rs35705950_muc5b_t = 0u;
    return true;
  }
  if (s == "apoe4_hom" || s == "apoe4" || s == "alzheimers_prs") {
    snp.rs429358_apoe_e4 = 2u;
    snp.rs1333049_9p21_c = 2u;
    snp.rs6511720_ldlr_g = 2u;
    return true;
  }
  if (s == "metabolic_tcf7l2_pnpla3" || s == "metabolic" || s == "t2d_masld") {
    snp.rs7903146_tcf7l2_t = 2u;
    snp.rs738409_pnpla3_g = 2u;
    snp.rs9939609_fto_a = 2u;
    snp.rs1333049_9p21_c = 2u;
    gt.polygenic_adiposity_z = 1.6f;
    return true;
  }
  if (s == "autoimmune_ptpn22_hlac" || s == "autoimmune" || s == "psoriasis_sle") {
    snp.rs2476601_ptpn22_t = 2u;
    snp.rs2187668_hla_dq2_t = 2u;
    snp.rs10484554_hla_c06_t = 2u;
    return true;
  }
  if (s == "pulmonary_muc5b_serpina1" || s == "pulmonary" || s == "ipf_copd") {
    snp.rs35705950_muc5b_t = 2u;
    snp.rs28929474_serpina1_z = 2u;
    return true;
  }
  if (s == "thrombotic_f5leiden" || s == "f5_leiden" || s == "thrombotic") {
    snp.rs6025_f5_leiden_a = 2u;
    return true;
  }
  if (s == "lrrk2_parkinsons" || s == "parkinsons_prs") {
    snp.rs34637584_lrrk2_a = 2u;
    return true;
  }
  if (s == "hla_dq2_celiac" || s == "celiac_prs") {
    snp.rs2187668_hla_dq2_t = 2u;
    return true;
  }
  if (s == "col1a1_osteoporosis" || s == "osteoporosis_prs") {
    snp.rs1800012_col1a1_t = 2u;
    gt.polygenic_frame_z = -1.5f;
    return true;
  }
  return false;
}

}  // namespace bs::physiology
