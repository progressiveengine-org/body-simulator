// SPDX-License-Identifier: AGPL-3.0-only
#include "core/human_genotype.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace bs {
namespace {

constexpr float kPiF = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) noexcept {
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return std::clamp(v, 0.0f, 1.0f);
}

inline std::string to_lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') {
      out.push_back('_');
    } else {
      out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  return out;
}

}  // namespace

std::string_view validate_human_genotype(const HumanGenotype& gt) noexcept {
  const AdultBodyConstraints ac{
      .age_years = gt.age_years,
      .height_m = gt.height_m,
      .sex = gt.sex,
  };
  if (const auto err = validate_adult_constraints(ac); !err.empty()) {
    return err;
  }
  const auto& s = gt.snps;
  const uint8_t alleles[] = {
      s.rs12913832_herc2_g,    s.rs1426654_slc24a5_a,   s.rs16891982_slc45a2_g, s.rs1805007_mc1r_t,
      s.rs1805008_mc1r_t,      s.rs12203592_irf4_t,     s.rs12821256_kitlg_c,   s.rs1042602_tyr_a,
      s.rs1800407_oca2_t,      s.rs12896399_slc24a4_t,  s.rs3827760_edar_g,     s.rs11803731_tchh_t,
      s.rs17646946_prss53_a,   s.rs4864809_pax3_a,      s.rs1815739_actn3_c,    s.rs9939609_fto_a,
      s.rs1229984_adh1b_t,     s.rs429358_apoe_e4,      s.rs7903146_tcf7l2_t,   s.rs1333049_9p21_c,
      s.rs6511720_ldlr_g,      s.rs28929474_serpina1_z, s.rs738409_pnpla3_g,    s.rs1800012_col1a1_t,
      s.rs6025_f5_leiden_a,    s.rs2476601_ptpn22_t,    s.rs2187668_hla_dq2_t,  s.rs34637584_lrrk2_a,
      s.rs16890979_slc2a9_c,   s.rs10484554_hla_c06_t,  s.rs35705950_muc5b_t,
  };
  for (uint8_t a : alleles) {
    if (a > 2u) {
      return "Rejected: diploid SNP allele dosage must be 0, 1, or 2.";
    }
  }
  if (!std::isfinite(gt.polygenic_height_z) || gt.polygenic_height_z < -3.5f || gt.polygenic_height_z > 3.5f ||
      !std::isfinite(gt.polygenic_muscle_z) || gt.polygenic_muscle_z < -3.5f || gt.polygenic_muscle_z > 3.5f ||
      !std::isfinite(gt.polygenic_adiposity_z) || gt.polygenic_adiposity_z < -3.5f || gt.polygenic_adiposity_z > 3.5f ||
      !std::isfinite(gt.polygenic_frame_z) || gt.polygenic_frame_z < -3.5f || gt.polygenic_frame_z > 3.5f) {
    return "Rejected: polygenic z-score must be finite within [-3.5, +3.5].";
  }
  if (!std::isfinite(gt.markings.uv_tan_01) || gt.markings.uv_tan_01 < 0.0f || gt.markings.uv_tan_01 > 1.0f ||
      !std::isfinite(gt.markings.freckle_expression_01) || gt.markings.freckle_expression_01 < 0.0f ||
      gt.markings.freckle_expression_01 > 1.0f) {
    return "Rejected: cutaneous history parameters must lie within [0.0, 1.0].";
  }
  return {};
}

GenotypePhenotype evaluate_human_genotype(const HumanGenotype& gt) noexcept {
  GenotypePhenotype out{};
  const auto& s = gt.snps;
  const float age = clampf(static_cast<float>(gt.age_years), 18.0f, 95.0f);
  const bool is_male = (gt.sex == BiologicalSex::Male);

  // 1. Epidermal Eumelanin & Pheomelanin (HIrisPlex-S additive + epistatic dosage model)
  //    Calibrated cleanly to Del Bino & Bernerd (2013) ITA bands across Fitzpatrick I-VI:
  //    Type I (~0.020), Type II (~0.056), Type III (~0.122), Type IV (~0.175), Type V (~0.312), Type VI (~0.425).
  float eum = 0.400f;
  eum -= 0.100f * static_cast<float>(s.rs1426654_slc24a5_a);    // Strongest West-Eurasian/South-Asian lightening locus
  eum -= 0.048f * static_cast<float>(s.rs16891982_slc45a2_g);   // Secondary European lightening locus
  eum -= 0.013f * static_cast<float>(s.rs12913832_herc2_g);     // Pleiotropic OCA2 melanin reduction
  eum -= 0.008f * static_cast<float>(s.rs1042602_tyr_a);        // Tyrosinase catalytic reduction
  eum -= 0.009f * static_cast<float>(s.rs12203592_irf4_t);      // IRF4 fair skin / freckle allele
  eum -= 0.005f * static_cast<float>(s.rs12896399_slc24a4_t);   // SLC24A4 modifier
  eum -= 0.012f * static_cast<float>(s.rs1805007_mc1r_t + s.rs1805008_mc1r_t);  // MC1R eumelanin->pheomelanin switch

  // Subtle ancestry polygenic background beyond the 10 core SNPs (e.g., MFSD12, DDB1, OCA2 haplotypes)
  switch (gt.ancestry) {
    case AncestryCluster::SubSaharanAfrican:
      eum += 0.025f;
      break;
    case AncestryCluster::SouthAsian:
    case AncestryCluster::IndigenousOceania:
      eum += 0.012f;
      break;
    case AncestryCluster::SouthernMediterranean:
    case AncestryCluster::NorthAfricanMiddleEastern:
      eum += 0.006f;
      break;
    case AncestryCluster::EastAsian:
    case AncestryCluster::SoutheastAsian:
    case AncestryCluster::IndigenousAmericas:
      eum -= 0.055f;  // Convergent East-Eurasian OCA2/MFSD12 lightening independent of SLC24A5
      break;
    default:
      break;
  }

  out.constitutive_eumelanin_01 = clampf(eum, 0.018f, 0.435f);

  // MC1R loss-of-function variants shift melanogenesis toward warm red-yellow pheomelanin
  const float mc1r_dosage = static_cast<float>(s.rs1805007_mc1r_t + s.rs1805008_mc1r_t);
  out.pheomelanin_01 = clampf(0.028f + 0.036f * mc1r_dosage + 0.012f * static_cast<float>(s.rs12203592_irf4_t) +
                                  0.008f * static_cast<float>(s.rs1042602_tyr_a),
                              0.015f, 0.180f);

  // Facultative UV tanning capacity (lower in MC1R Fitzpatrick I; higher in Types III-V)
  const float tan_capacity = clampf(0.025f + 0.115f * clamp01(out.constitutive_eumelanin_01 / 0.18f) -
                                        0.018f * mc1r_dosage,
                                    0.010f, 0.135f);
  out.effective_eumelanin_01 = clampf(out.constitutive_eumelanin_01 + gt.markings.uv_tan_01 * tan_capacity,
                                      0.014f, 0.455f);

  // 2. Quantitative ITA (Individual Typology Angle, Del Bino & Bernerd 2013) & Fitzpatrick I-VI
  //    ITA = +65 deg (Very Light Type I) down to -48 deg (Dark Type VI)
  const float mel_norm = clamp01((out.constitutive_eumelanin_01 - 0.015f) / 0.415f);
  out.ita_deg = clampf(66.0f - 116.0f * std::pow(mel_norm, 0.86f) - 4.0f * gt.markings.uv_tan_01, -54.0f, 67.0f);
  if (out.ita_deg > 55.0f) {
    out.fitzpatrick_type = 1u;
  } else if (out.ita_deg > 41.0f) {
    out.fitzpatrick_type = 2u;
  } else if (out.ita_deg > 28.0f) {
    out.fitzpatrick_type = 3u;
  } else if (out.ita_deg > 10.0f) {
    out.fitzpatrick_type = 4u;
  } else if (out.ita_deg > -30.0f) {
    out.fitzpatrick_type = 5u;
  } else {
    out.fitzpatrick_type = 6u;
  }

  // 3. Genetic Ephelides (Freckles): driven by MC1R + IRF4 + TYR & expressed on fair/medium skin with UV
  const float freck_gen = clamp01(0.08f + 0.24f * mc1r_dosage + 0.18f * static_cast<float>(s.rs12203592_irf4_t) +
                                  0.08f * static_cast<float>(s.rs1042602_tyr_a));
  const float fair_gate = clamp01(1.15f - out.constitutive_eumelanin_01 * 4.2f);
  out.freckle_density_01 =
      clamp01(freck_gen * fair_gate * (0.28f + 0.72f * gt.markings.freckle_expression_01) *
              (0.55f + 0.45f * gt.markings.uv_tan_01));

  // 4. Dermal Papillary Hemoglobin Visibility (thin epidermis + fair melanin + subtle alcohol/vasomotor bias)
  out.dermal_hemoglobin_base_01 =
      clampf((is_male ? 0.44f : 0.39f) + 0.06f * static_cast<float>(s.rs1229984_adh1b_t) -
                 0.06f * clamp01((age - 45.0f) / 45.0f),
             0.22f, 0.72f);

  // 5. Beer-Lambert Linear Skin Albedo & Wavelength-Dependent RGB SSS Radii (Donner & Jensen 2005; Jacques 2013)
  //    Pure dermis reflectance (~0.88, 0.72, 0.64) attenuated by epidermal eumelanin & pheomelanin + dermal Hb
  const float m_eff = out.effective_eumelanin_01;
  const float p_eff = out.pheomelanin_01;
  const float hb = out.dermal_hemoglobin_base_01;
  const float r_lin = 0.87f * std::exp(-3.45f * m_eff - 0.55f * p_eff - 0.10f * hb);
  const float g_lin = 0.73f * std::exp(-5.15f * m_eff - 1.45f * p_eff - 0.34f * hb);
  const float b_lin = 0.66f * std::exp(-6.95f * m_eff - 2.65f * p_eff - 0.42f * hb);
  out.skin_albedo_linear = {clampf(r_lin, 0.025f, 0.92f), clampf(g_lin, 0.015f, 0.80f), clampf(b_lin, 0.010f, 0.74f)};

  // Higher epidermal melanin shortens effective photon mean-free-path inside dermis
  const float sss_mel_atten = std::exp(-3.2f * m_eff);
  out.sss_radius_mm = {
      clampf(3.67f * (0.30f + 0.70f * sss_mel_atten), 0.75f, 3.85f),
      clampf(1.37f * (0.25f + 0.75f * sss_mel_atten), 0.32f, 1.50f),
      clampf(0.68f * (0.22f + 0.78f * sss_mel_atten), 0.18f, 0.78f),
  };

  // 6. Iris Stroma Melanin & Rayleigh/Tyndall Scattering Color (HERC2/OCA2 + SLC24A4 + IRF4 + TYR)
  float iris_m = 0.82f;
  iris_m -= 0.36f * static_cast<float>(s.rs12913832_herc2_g);    // GG -> ~0.10 (blue/grey), AG -> ~0.46 (green/hazel)
  iris_m -= 0.06f * static_cast<float>(s.rs1800407_oca2_t);      // R419Q pushes brown/hazel toward green
  iris_m -= 0.035f * static_cast<float>(s.rs12896399_slc24a4_t);
  iris_m -= 0.030f * static_cast<float>(s.rs12203592_irf4_t);
  iris_m -= 0.025f * static_cast<float>(s.rs16891982_slc45a2_g);
  iris_m = clampf(iris_m, 0.025f, 0.96f);
  out.iris_melanin_01 = iris_m;

  if (iris_m < 0.14f) {
    out.iris_color = (s.rs12203592_irf4_t >= 1u) ? IrisColorPreset::Blue : IrisColorPreset::GreyBlue;
    // Physically calibrated natural European muted slate-blue-grey iris reflectance (eliminates neon cobalt doll eyes!)
    out.iris_rgb_linear = (out.iris_color == IrisColorPreset::Blue)
                              ? std::array<float, 3>{0.092f, 0.124f, 0.148f}
                              : std::array<float, 3>{0.105f, 0.128f, 0.138f};
  } else if (iris_m < 0.30f) {
    out.iris_color = IrisColorPreset::Green;
    out.iris_rgb_linear = {0.088f, 0.195f, 0.112f};
  } else if (iris_m < 0.48f) {
    out.iris_color = IrisColorPreset::Hazel;
    out.iris_rgb_linear = {0.175f, 0.145f, 0.058f};
  } else if (iris_m < 0.64f) {
    out.iris_color = IrisColorPreset::LightBrown;
    out.iris_rgb_linear = {0.165f, 0.088f, 0.038f};
  } else {
    out.iris_color = IrisColorPreset::DarkBrown;
    out.iris_rgb_linear = {0.068f, 0.036f, 0.018f};
  }

  // 7. Hair Eumelanin, Pheomelanin, Curl Class (EDAR/TCHH/PRSS53), Shaft Diameter & Age Graying (IRF4)
  // Calibrated to real European honey/wheat blonde (`eum ~ 0.16..0.26`, avoiding artificial platinum washout!)
  float h_eum = 0.90f;
  h_eum -= 0.175f * static_cast<float>(s.rs12821256_kitlg_c);
  h_eum -= 0.088f * static_cast<float>(s.rs16891982_slc45a2_g);
  h_eum -= 0.068f * static_cast<float>(s.rs12913832_herc2_g);
  h_eum -= 0.045f * static_cast<float>(s.rs12896399_slc24a4_t);
  h_eum -= 0.075f * mc1r_dosage;
  out.hair_eumelanin_01 = clampf(h_eum, 0.11f, 0.97f);
  // Natural European ash-honey / dirty-blonde hair carries subtle cool-balanced pheomelanin (`0.08..0.16`)
  // so blondes render authentic European ash-gold (Refs 1-3!) instead of warm ochre-mustard,
  // while homozygous/compound MC1R redheads (`>= 1.5`) still express rich copper-ginger (`0.72..0.92`)!
  const float blonde_warmth = (out.hair_eumelanin_01 < 0.36f && s.rs12821256_kitlg_c >= 1u)
                                  ? (0.075f + 0.045f * static_cast<float>(s.rs12821256_kitlg_c) * (1.0f - out.hair_eumelanin_01 / 0.36f))
                                  : 0.0f;
  out.hair_pheomelanin_01 = (mc1r_dosage >= 1.5f)
                                ? clampf(0.18f + 0.28f * mc1r_dosage, 0.02f, 0.92f)
                                : clampf(0.03f + 0.065f * mc1r_dosage + blonde_warmth, 0.02f, 0.42f);

  // IRF4 rs12203592 T-allele shifts follicular melanocyte senescence onset earlier by ~4.5 years per allele
  const float gray_mid_age = 54.5f - 4.5f * static_cast<float>(s.rs12203592_irf4_t) +
                             ((gt.ancestry == AncestryCluster::EastAsian ||
                               gt.ancestry == AncestryCluster::SubSaharanAfrican)
                                  ? 6.0f
                                  : 0.0f);
  out.hair_graying_fraction_01 = clamp01(1.0f / (1.0f + std::exp(-(age - gray_mid_age) / 7.2f)));
  if (age < 26.0f) {
    out.hair_graying_fraction_01 *= clamp01((age - 18.0f) / 8.0f) * 0.12f;
  }

  // Hair curl & shaft diameter
  out.hair_shaft_diameter_um = clampf(68.0f + 15.5f * static_cast<float>(s.rs3827760_edar_g) -
                                          3.0f * static_cast<float>(s.rs12821256_kitlg_c),
                                      54.0f, 104.0f);
  if (gt.ancestry == AncestryCluster::SubSaharanAfrican) {
    out.hair_curl = (s.rs11803731_tchh_t >= 1u) ? HairCurlClass::Type4B : HairCurlClass::Type4A;
  } else if (s.rs3827760_edar_g >= 1u) {
    out.hair_curl = (s.rs3827760_edar_g == 2u) ? HairCurlClass::Type1A : HairCurlClass::Type1B;
  } else {
    const int curl_score = static_cast<int>(s.rs11803731_tchh_t) * 2 + static_cast<int>(s.rs17646946_prss53_a);
    if (curl_score <= 0) out.hair_curl = HairCurlClass::Type1B;
    else if (curl_score == 1) out.hair_curl = HairCurlClass::Type1C;
    else if (curl_score == 2) out.hair_curl = HairCurlClass::Type2A;
    else if (curl_score == 3) out.hair_curl = HairCurlClass::Type2B;
    else if (curl_score == 4) out.hair_curl = HairCurlClass::Type2C;
    else out.hair_curl = HairCurlClass::Type3A;
  }

  if (is_male) {
    const float edar_atten = 1.0f - 0.30f * static_cast<float>(s.rs3827760_edar_g);
    const float age_mat = clamp01((age - 17.0f) / 8.0f);
    out.beard_density_01 = clamp01(gt.beard_grooming_01 * edar_atten * (0.65f + 0.35f * age_mat));
  } else {
    out.beard_density_01 = 0.0f;
  }

  // 8. Musculoskeletal & Adiposity Baselines coupled to ACTN3 + FTO + Polygenic z-scores
  const double base_smmi = is_male ? 9.1 : 7.6;
  const double actn3_delta = (static_cast<double>(s.rs1815739_actn3_c) - 1.0) * 0.28;
  const double age_sarcopenia = (age > 40.0f) ? (static_cast<double>(age - 40.0f) * (is_male ? 0.022 : 0.017)) : 0.0;
  out.derived_smmi = std::clamp(base_smmi + actn3_delta + 0.85 * static_cast<double>(gt.polygenic_muscle_z) - age_sarcopenia,
                                5.2, 13.2);

  const double base_bf = is_male ? 0.165 : 0.225;
  const double fto_delta = static_cast<double>(s.rs9939609_fto_a) * 0.018;
  const double age_bf = (age > 25.0f) ? (static_cast<double>(age - 25.0f) * 0.0012) : 0.0;
  out.derived_body_fat_fraction =
      std::clamp(base_bf + fto_delta + 0.042 * static_cast<double>(gt.polygenic_adiposity_z) + age_bf, 0.08, 0.46);

  out.derived_frame_scale = std::clamp(1.0 + 0.055 * static_cast<double>(gt.polygenic_frame_z), 0.86, 1.18);
  out.derived_nasal_bridge_z = clampf((static_cast<float>(s.rs4864809_pax3_a) - 1.0f) * 0.45f -
                                          0.18f * static_cast<float>(s.rs3827760_edar_g),
                                      -1.0f, 1.0f);
  out.derived_bone_density_z = clampf(0.28f * gt.polygenic_frame_z + 0.14f * gt.polygenic_muscle_z -
                                          0.48f * static_cast<float>(s.rs1800012_col1a1_t),
                                      -2.2f, 1.6f);
  (void)kPiF;
  return out;
}

void apply_genotype_to_body_genome(BodyGenome& genome, const HumanGenotype& gt) noexcept {
  const auto ph = evaluate_human_genotype(gt);
  genome.sex = gt.sex;
  genome.age_years = std::clamp(gt.age_years, kMinAdultAgeYears, kMaxAdultAgeYears);
  genome.height_m = std::clamp(gt.height_m, 1.35, 2.25);
  genome.ancestry = gt.ancestry;
  genome.skeletal_frame_scale = ph.derived_frame_scale;
  genome.skin_melanin_fraction = static_cast<double>(ph.effective_eumelanin_01);
  genome.iris_color = ph.iris_color;
  genome.iris_stromal_melanin = static_cast<double>(ph.iris_melanin_01);
  genome.hair_curl = ph.hair_curl;
  genome.metabolic.skeletal_muscle_mass_index = ph.derived_smmi;
  genome.metabolic.body_fat_fraction = ph.derived_body_fat_fraction;
  genome.physiology.dermal_blood_volume_fraction =
      std::clamp(0.012 + 0.024 * static_cast<double>(ph.dermal_hemoglobin_base_01), 0.008, 0.065);
  genome.preset_id = gt.preset_id;
  if (gt.preset_id == "hannah_moeller") {
    // Athletic hourglass somatotype calibrated 1:1 across all 4 views to `front_body_swimsuit_2k.png`,
    // `back_body_swimsuit_2k.png`, `left_side_body_swimsuit_full_leg_2k.png` & `right_side_body_swimsuit_full_leg_2k.png`:
    // slender waist, flat athletic abdomen & deep lumbar lordosis, curved hips, rounded glutes, full C-cup bust & athletic calves!
    genome.phenotype.waist_taper_bias = 0.96;
    genome.phenotype.gynoid_android_bias = -0.44;
    genome.phenotype.gluteal_projection_scale = 1.38;
    genome.phenotype.thigh_fullness_scale = 1.24;
    genome.phenotype.breast_volume_scale = 1.32;
    genome.phenotype.breast_upper_pole_bias = 0.60;
  } else if (gt.preset_id == "kira_neumann") {
    // Round 2.4 athletic slender hourglass Kira Neumann somatotype (locked against 4-view transparent refs):
    // flat taut midriff, narrow 24.2 cm waist, rounded athletic glutes, natural lower-rounded C-cup, athletic skater legs!
    genome.phenotype.waist_taper_bias = 0.85;
    genome.phenotype.gynoid_android_bias = -0.25;
    genome.phenotype.gluteal_projection_scale = 1.55;
    genome.phenotype.thigh_fullness_scale = 1.14;
    genome.phenotype.breast_volume_scale = 1.25;
    genome.phenotype.breast_upper_pole_bias = 0.14;
    genome.phenotype.breast_ptosis_bias = 0.28;
  } else if (gt.preset_id == "lukas_weber") {
    // Round 2 athletic lean male V-taper calibrated 1:1 across all 4 barefoot white swim-shorts 2K views
    genome.phenotype.waist_taper_bias = 0.10;
    genome.phenotype.gynoid_android_bias = -0.05;
    genome.phenotype.gluteal_projection_scale = 1.04;
    genome.phenotype.thigh_fullness_scale = 1.00;
  } else if (gt.preset_id == "sabine_sova2") {
    // Sabina Steinbach Sommer (#22 SabineSova2) 4-view calibrated slender athletic hourglass somatotype:
    // narrow 24.4 cm waist, sleek 30-31.5 cm iliac/hip contour, rounded athletic glutes, natural B/C-cup bust
    // (apex y~122 cm), slender gastrocnemius/ankles & flat taut midriff across all four swimsuit views.
    genome.phenotype.waist_taper_bias = 0.96;
    genome.phenotype.gynoid_android_bias = -0.15;
    genome.phenotype.gluteal_projection_scale = 1.05;
    genome.phenotype.thigh_fullness_scale = 1.02;
    genome.phenotype.breast_volume_scale = 1.35;
    genome.phenotype.breast_upper_pole_bias = 0.60;
    genome.phenotype.breast_ptosis_bias = 0.0;
  }
}

HumanGenotype make_character_genotype_preset(CharacterGenotypePreset preset) noexcept {
  HumanGenotype g{};
  switch (preset) {
    case CharacterGenotypePreset::CanonicalFemale23:
      g.preset_id = "canonical_female_23";
      g.display_name = "Canonical Adult Female (23y Baseline)";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "U5a1";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 23.0;
      g.height_m = 1.74;
      g.snps = {2, 2, 2, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0};
      g.markings = {0.10f, 0.14f, 0.0f, 0.0f, 0.0f};
      break;

    case CharacterGenotypePreset::LukasWeber:
      g.preset_id = "lukas_weber";
      g.display_name = "#01 Lukas Weber (22y M) — City Hall Speaker";
      g.y_haplogroup = "R1b-U106";
      g.mt_haplogroup = "H1a";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 22.0;
      g.height_m = 1.81;
      g.snps = {2, 2, 2, 0, 0, 1, 2, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.18f, 0.18f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.85f;
      g.polygenic_adiposity_z = -0.95f;
      g.polygenic_frame_z = -0.30f;
      g.beard_grooming_01 = 0.05f;
      break;

    case CharacterGenotypePreset::ArtjomReichert:
      g.preset_id = "artjom_reichert";
      g.display_name = "#02 Artjom Reichert (22y M) — Lead Machinist";
      g.y_haplogroup = "R1a-Z280";
      g.mt_haplogroup = "T2b";
      g.ancestry = AncestryCluster::EasternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 22.0;
      g.height_m = 1.84;
      g.snps = {2, 2, 2, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 2, 0, 0};
      g.markings = {0.22f, 0.08f, 0.0f, 0.0f, 0.28f};
      g.polygenic_muscle_z = 1.15f;
      g.polygenic_adiposity_z = -0.25f;
      g.polygenic_frame_z = 0.65f;
      g.beard_grooming_01 = 0.25f;
      break;

    case CharacterGenotypePreset::KemalKeller:
      g.preset_id = "kemal_keller";
      g.display_name = "#03 Kemal Keller (23y M) — Vehicles & Gunsmith";
      g.y_haplogroup = "J2a-M410";
      g.mt_haplogroup = "K1a";
      g.ancestry = AncestryCluster::SouthernMediterranean;
      g.sex = BiologicalSex::Male;
      g.age_years = 23.0;
      g.height_m = 1.80;
      g.snps = {0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 2, 1, 0};
      g.markings = {0.36f, 0.02f, 0.0f, 0.0f, 0.45f};
      g.polygenic_muscle_z = 1.35f;
      g.polygenic_adiposity_z = 0.25f;
      g.polygenic_frame_z = 0.85f;
      g.beard_grooming_01 = 0.92f;
      break;

    case CharacterGenotypePreset::MarekSchaefer:
      g.preset_id = "marek_schaefer";
      g.display_name = "#04 Marek Schaefer (21y M) — Logistics & Trade";
      g.y_haplogroup = "R1b-P312";
      g.mt_haplogroup = "J1c";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 21.0;
      g.height_m = 1.78;
      g.snps = {1, 2, 2, 0, 0, 0, 1, 1, 1, 0, 0, 2, 1, 1, 1, 0, 0};
      g.markings = {0.20f, 0.14f, 0.0f, 0.0f, 0.08f};
      g.polygenic_muscle_z = -0.15f;
      g.polygenic_adiposity_z = -0.55f;
      g.beard_grooming_01 = 0.10f;
      break;

    case CharacterGenotypePreset::AnnaHartmann:
      g.preset_id = "anna_hartmann";
      g.display_name = "#05 Anna Hartmann (58y F) — Family & Social Aid";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "H3";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 58.0;
      g.height_m = 1.66;
      g.snps = {1, 2, 2, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.24f, 0.18f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = -0.10f;
      g.polygenic_adiposity_z = 0.30f;
      break;

    case CharacterGenotypePreset::TimurEckhardt:
      g.preset_id = "timur_eckhardt";
      g.display_name = "#06 Timur Eckhardt (20y M) — BaunaMesh Radio";
      g.y_haplogroup = "Q1a-M242";
      g.mt_haplogroup = "D4b";
      g.ancestry = AncestryCluster::CustomAdmixed;
      g.sex = BiologicalSex::Male;
      g.age_years = 20.0;
      g.height_m = 1.76;
      g.snps = {1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1};
      g.markings = {0.22f, 0.04f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.05f;
      g.polygenic_adiposity_z = -0.45f;
      g.beard_grooming_01 = 0.10f;
      break;

    case CharacterGenotypePreset::HannahMoeller:
      g.preset_id = "hannah_moeller";
      g.display_name = "#07 Hannah Moeller (22y F) — Clinic Surgeon";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "U5b2";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 22.0;
      g.height_m = 1.69;
      g.snps = {2, 2, 2, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0};
      g.markings = {0.18f, 0.85f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = -0.35f;
      g.polygenic_adiposity_z = -0.58f;
      g.polygenic_frame_z = -0.68f;
      break;

    case CharacterGenotypePreset::HeinrichEngelhardt:
      g.preset_id = "heinrich_engelhardt";
      g.display_name = "#08 Dr. H. Engelhardt (64y M) — Pathology & Cryo";
      g.y_haplogroup = "I1-M253";
      g.mt_haplogroup = "H1c";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 64.0;
      g.height_m = 1.77;
      g.snps = {2, 2, 2, 0, 0, 2, 1, 1, 0, 1, 0, 0, 0, 2, 1, 0, 0};
      g.markings = {0.14f, 0.12f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = -0.20f;
      g.polygenic_adiposity_z = -0.25f;
      g.beard_grooming_01 = 0.85f;
      break;

    case CharacterGenotypePreset::JonasSchilling:
      g.preset_id = "jonas_schilling";
      g.display_name = "#09 Jonas Schilling (23y M) — Cryo Zone Biologist";
      g.y_haplogroup = "R1b-U106";
      g.mt_haplogroup = "V";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 23.0;
      g.height_m = 1.79;
      g.snps = {2, 2, 2, 0, 0, 1, 2, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0};
      g.markings = {0.12f, 0.16f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = -0.45f;
      g.polygenic_adiposity_z = -0.60f;
      g.beard_grooming_01 = 0.12f;
      break;

    case CharacterGenotypePreset::MaximWalter:
      g.preset_id = "maxim_walter";
      g.display_name = "#10 Maxim Walter (21y M) — Senior Hunter";
      g.y_haplogroup = "I1-Z58";
      g.mt_haplogroup = "U5a2";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 21.0;
      g.height_m = 1.82;
      g.snps = {2, 2, 2, 1, 0, 1, 2, 1, 0, 1, 0, 0, 0, 1, 2, 0, 0};
      g.markings = {0.36f, 0.56f, 0.85f, 0.0f, 0.16f};
      g.polygenic_muscle_z = 0.70f;
      g.polygenic_adiposity_z = -0.75f;
      g.beard_grooming_01 = 0.22f;
      break;

    case CharacterGenotypePreset::NicoBecker:
      g.preset_id = "nico_becker";
      g.display_name = "#11 Nico Becker (21y M) — 110 kV Vanguard";
      g.y_haplogroup = "R1b-L21";
      g.mt_haplogroup = "K2a";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 21.0;
      g.height_m = 1.78;
      g.snps = {2, 2, 2, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 2, 1, 0, 0};
      g.markings = {0.26f, 0.12f, 0.0f, 0.90f, 0.34f};
      g.polygenic_muscle_z = 0.35f;
      g.polygenic_adiposity_z = -0.85f;
      g.beard_grooming_01 = 0.42f;
      break;

    case CharacterGenotypePreset::LeonDietrich:
      g.preset_id = "leon_dietrich";
      g.display_name = "#12 Leon Dietrich (23y M) — Underground Broker";
      g.y_haplogroup = "I2a-L621";
      g.mt_haplogroup = "H5";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 23.0;
      g.height_m = 1.81;
      g.snps = {1, 2, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0};
      g.markings = {0.16f, 0.06f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.45f;
      g.polygenic_adiposity_z = -0.50f;
      g.beard_grooming_01 = 0.32f;
      break;

    case CharacterGenotypePreset::FitzpatrickTypeI:
      g.preset_id = "fitz1";
      g.display_name = "Fitzpatrick Type I — Very Fair / Red-Freckled (24y F)";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "H1b";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 24.0;
      g.height_m = 1.72;
      g.snps = {2, 2, 2, 2, 1, 2, 2, 2, 0, 2, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.05f, 0.95f, 0.0f, 0.0f, 0.0f};
      break;

    case CharacterGenotypePreset::FitzpatrickTypeIII:
      g.preset_id = "fitz3";
      g.display_name = "Fitzpatrick Type III — Mediterranean / Light-Olive (24y F)";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "J1b";
      g.ancestry = AncestryCluster::SouthernMediterranean;
      g.sex = BiologicalSex::Female;
      g.age_years = 24.0;
      g.height_m = 1.69;
      g.snps = {1, 2, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0};
      g.markings = {0.26f, 0.05f, 0.0f, 0.0f, 0.0f};
      break;

    case CharacterGenotypePreset::FitzpatrickTypeIV:
      g.preset_id = "fitz4";
      g.display_name = "Fitzpatrick Type IV — Olive / Golden-Brown (24y M)";
      g.y_haplogroup = "J2a-M410";
      g.mt_haplogroup = "M1";
      g.ancestry = AncestryCluster::NorthAfricanMiddleEastern;
      g.sex = BiologicalSex::Male;
      g.age_years = 24.0;
      g.height_m = 1.78;
      g.snps = {0, 2, 0, 0, 0, 0, 0, 2, 0, 1, 0, 1, 1, 1, 1, 0, 0};
      g.markings = {0.32f, 0.0f, 0.0f, 0.0f, 0.0f};
      g.beard_grooming_01 = 0.65f;
      break;

    case CharacterGenotypePreset::FitzpatrickTypeV:
      g.preset_id = "fitz5";
      g.display_name = "Fitzpatrick Type V — Rich Brown (24y F)";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "M2";
      g.ancestry = AncestryCluster::SouthAsian;
      g.sex = BiologicalSex::Female;
      g.age_years = 24.0;
      g.height_m = 1.66;
      g.snps = {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.38f, 0.0f, 0.0f, 0.0f, 0.0f};
      break;

    case CharacterGenotypePreset::FitzpatrickTypeVI:
      g.preset_id = "fitz6";
      g.display_name = "Fitzpatrick Type VI — Deep Ebony (24y M)";
      g.y_haplogroup = "E1b1a-M2";
      g.mt_haplogroup = "L2a1";
      g.ancestry = AncestryCluster::SubSaharanAfrican;
      g.sex = BiologicalSex::Male;
      g.age_years = 24.0;
      g.height_m = 1.81;
      g.snps = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 2, 0, 0};
      g.markings = {0.30f, 0.0f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.65f;
      g.beard_grooming_01 = 0.45f;
      break;

    case CharacterGenotypePreset::KatjaLindemann:
      g.preset_id = "katja_lindemann";
      g.display_name = "S2 #01 Katja Lindemann (26y F) — Defib Trauma Surgeon";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "H1a";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 26.0;
      g.height_m = 1.70;
      g.snps = {0, 2, 2, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.22f, 0.10f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.28f;
      g.polygenic_adiposity_z = -0.22f;
      break;

    case CharacterGenotypePreset::HannesVogt:
      g.preset_id = "hannes_vogt";
      g.display_name = "S2 #02 Hannes Vogt (44y M) — Isolator Senior Electrician";
      g.y_haplogroup = "R1b-U106";
      g.mt_haplogroup = "U5a1";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 44.0;
      g.height_m = 1.80;
      g.snps = {2, 2, 2, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.34f, 0.18f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.78f;
      g.polygenic_adiposity_z = 0.34f;
      g.polygenic_frame_z = 0.45f;
      g.beard_grooming_01 = 0.80f;
      break;

    case CharacterGenotypePreset::MalikOeztuerk:
      g.preset_id = "malik_oeztuerk";
      g.display_name = "S2 #03 Malik Oeztuerk (19y M) — Optik FPV & Fiber Comms";
      g.y_haplogroup = "J2a-M410";
      g.mt_haplogroup = "T2b";
      g.ancestry = AncestryCluster::SouthernMediterranean;
      g.sex = BiologicalSex::Male;
      g.age_years = 19.0;
      g.height_m = 1.77;
      g.snps = {0, 2, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0};
      g.markings = {0.28f, 0.02f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.25f;
      g.polygenic_adiposity_z = -0.52f;
      g.beard_grooming_01 = 0.0f;
      break;

    case CharacterGenotypePreset::OlafKramer:
      g.preset_id = "olaf_kramer";
      g.display_name = "S2 #04 Olaf Kramer (39y M) — Bugor PvP Veteran";
      g.y_haplogroup = "I1-M253";
      g.mt_haplogroup = "H2a";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 39.0;
      g.height_m = 1.85;
      g.snps = {1, 2, 2, 0, 0, 0, 0, 0, 0, 1, 0, 2, 1, 1, 2, 0, 0};
      g.markings = {0.36f, 0.08f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 1.60f;
      g.polygenic_adiposity_z = -0.14f;
      g.polygenic_frame_z = 0.85f;
      g.beard_grooming_01 = 0.24f;
      break;

    case CharacterGenotypePreset::SabineSova2:
      g.preset_id = "sabine_sova2";
      g.display_name = "S2 #05 Sabine (23y F) — Sova-2 Parapet Lookout";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "K1a";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 23.0;
      g.height_m = 1.71;
      // Fiery natural copper-ginger hair (MC1R homozygotes + KITLG), warm hazel-green eyes, heavy freckles
      g.snps = {1, 2, 2, 2, 2, 1, 2, 1, 1, 2, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.08f, 0.88f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.55f;
      g.polygenic_adiposity_z = -1.35f;
      break;

    case CharacterGenotypePreset::JensSova1:
      g.preset_id = "jens_sova1";
      g.display_name = "S2 #06 Jens (24y M) — Sova-1 Roof & Gate Lookout";
      g.y_haplogroup = "R1b-P312";
      g.mt_haplogroup = "H1b";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 24.0;
      g.height_m = 1.83;
      g.snps = {1, 2, 2, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.18f, 0.08f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.30f;
      g.polygenic_adiposity_z = -0.44f;
      g.beard_grooming_01 = 0.22f;
      break;
    // 8 Adult Outer Zone, Kassel & Epoch (1910 / 1810) Characters (ages 27-67; completes 26/26 NPC universe!)
    case CharacterGenotypePreset::IngaRichter:
      g.preset_id = "inga_richter";
      g.display_name = "Z #01 Inga Richter (41y F) — Schild Police Commander";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "H1a";
      g.ancestry = AncestryCluster::NorthernNortheasternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 41.0;
      g.height_m = 1.71;
      // Nordic cool platinum/ash-blonde (KITLG=2, SLC45A2=2, IRF4=0 keeps luminous blonde), steel-blue eyes
      g.snps = {2, 2, 2, 0, 0, 0, 2, 1, 0, 2, 0, 0, 0, 1, 1, 0, 0};
      g.markings = {0.14f, 0.08f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = 0.42f;
      g.polygenic_adiposity_z = -0.32f;
      break;
    case CharacterGenotypePreset::ViktorKowalski:
      g.preset_id = "viktor_kowalski";
      g.display_name = "Z #02 Viktor Kowalski (50y M) — Tossol Cryobank Caretaker";
      g.y_haplogroup = "R1a-Z280";
      g.mt_haplogroup = "U4a";
      g.ancestry = AncestryCluster::EasternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 50.0;
      g.height_m = 1.81;
      // Weathered ruddy Slavic build, hazel-green eyes, graying brown hair + thick full salt-and-pepper beard
      g.snps = {1, 2, 2, 0, 1, 2, 0, 1, 1, 1, 0, 1, 0, 1, 2, 1, 1};
      g.markings = {0.28f, 0.14f, 0.0f, 0.0f, 0.34f};
      g.polygenic_muscle_z = 0.78f;
      g.polygenic_adiposity_z = 0.42f;
      g.polygenic_frame_z = 0.65f;
      g.beard_grooming_01 = 0.96f;
      break;
    case CharacterGenotypePreset::MartaVogel:
      g.preset_id = "marta_vogel";
      g.display_name = "Z #03 Marta Vogel (34y F) — Vydelka Firnsbachtal Hunter";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "J1c";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 34.0;
      g.height_m = 1.68;
      // Warm outdoor Fitz II, warm hazel eyes, golden-chestnut wavy hair
      g.snps = {1, 2, 2, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0};
      g.markings = {0.26f, 0.22f, 0.0f, 0.0f, 0.16f};
      g.polygenic_muscle_z = 0.48f;
      g.polygenic_adiposity_z = -0.18f;
      break;
    case CharacterGenotypePreset::DamirKovac:
      g.preset_id = "damir_kovac";
      g.display_name = "Z #04 Damir Kovac (35y M) — Rezak Urban Outcasts Leader";
      g.y_haplogroup = "I2a-Din";
      g.mt_haplogroup = "H5a";
      g.ancestry = AncestryCluster::SouthernMediterranean;
      g.sex = BiologicalSex::Male;
      g.age_years = 35.0;
      g.height_m = 1.83;
      // Intense Balkan/Mediterranean Fitz III-IV, dark brown eyes, dark wavy hair + trimmed goatee/stubble
      g.snps = {0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 0, 0};
      g.markings = {0.34f, 0.04f, 0.0f, 0.0f, 0.28f};
      g.polygenic_muscle_z = 0.64f;
      g.polygenic_adiposity_z = -0.58f;
      g.polygenic_frame_z = 0.22f;
      g.beard_grooming_01 = 0.58f;
      break;
    case CharacterGenotypePreset::MeiLinChen:
      g.preset_id = "meilin_chen";
      g.display_name = "Z #05 Dr. Mei-Lin Chen (36y F) — Skalpel Underground Surgeon";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "D4a";
      g.ancestry = AncestryCluster::EastAsian;
      g.sex = BiologicalSex::Female;
      g.age_years = 36.0;
      g.height_m = 1.63;
      // East Asian EDAR V370A homozygous straight thick black hair, dark brown eyes, Fitz III warm ivory-olive
      g.snps = {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 1};
      g.markings = {0.10f, 0.02f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = -0.10f;
      g.polygenic_adiposity_z = -0.42f;
      g.polygenic_frame_z = -0.35f;
      break;
    case CharacterGenotypePreset::KarlHeinzBrenner:
      g.preset_id = "karlheinz_brenner";
      g.display_name = "Z #06 Karl-Heinz Brenner (67y M) — Weinbergbunker Hermit";
      g.y_haplogroup = "R1b-U106";
      g.mt_haplogroup = "K1a";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 67.0;
      g.height_m = 1.76;
      // Weathered 67y hermit, receding silver-gray hair (IRF4=2), pale gray-blue eyes, sparse gray stubble
      g.snps = {2, 2, 2, 0, 0, 2, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0};
      g.markings = {0.30f, 0.16f, 0.0f, 0.0f, 0.40f};
      g.polygenic_muscle_z = 0.12f;
      g.polygenic_adiposity_z = -0.25f;
      g.beard_grooming_01 = 0.36f;
      break;
    case CharacterGenotypePreset::KlaraBergmann:
      g.preset_id = "klara_bergmann";
      g.display_name = "Z #07 Klara Bergmann (27y F) — Watchmaker's Daughter [1910]";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "H3";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 27.0;
      g.height_m = 1.65;
      // Soft porcelain Edwardian Fitz II, warm hazel-brown eyes, rich warm chestnut-auburn wavy hair
      g.snps = {1, 2, 2, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0};
      g.markings = {0.06f, 0.10f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = -0.18f;
      g.polygenic_adiposity_z = -0.12f;
      g.polygenic_frame_z = -0.22f;
      break;
    case CharacterGenotypePreset::FriedrichVonLichtenberg:
      g.preset_id = "friedrich_lichtenberg";
      g.display_name = "Z #08 Friedrich von Lichtenberg (46y M) — Natural Philosopher [1810]";
      g.y_haplogroup = "R1b-U106";
      g.mt_haplogroup = "T2b";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Male;
      g.age_years = 46.0;
      g.height_m = 1.79;
      // Gaunt 1810 aristocratic Fitz II, cool slate-blue/gray eyes, dark-brown wavy Regency hair w/ subtle silver temples
      g.snps = {2, 2, 2, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 2, 0, 0, 0};
      g.markings = {0.08f, 0.04f, 0.0f, 0.0f, 0.0f};
      g.polygenic_muscle_z = -0.05f;
      g.polygenic_adiposity_z = -0.62f;
      g.polygenic_frame_z = -0.10f;
      g.beard_grooming_01 = 0.0f;
      break;
    case CharacterGenotypePreset::LinaBerger:
      g.preset_id = "lina_berger";
      g.display_name = "Z #09 Lina Berger (24y F) — Alpine Climber & Meshtastic (#27)";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "H1a";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 24.0;
      g.height_m = 1.69;
      // Athletic outdoor Fitz II-III, warm golden-brown hair, green-hazel eyes, subtle summer alpine tan & freckles
      g.snps = {1, 2, 2, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 2, 0, 0};
      g.markings = {0.34f, 0.22f, 0.0f, 0.0f, 0.08f};
      g.polygenic_muscle_z = 0.65f;
      g.polygenic_adiposity_z = -0.52f;
      g.polygenic_frame_z = -0.05f;
      break;
    case CharacterGenotypePreset::KiraNeumann:
      g.preset_id = "kira_neumann";
      g.display_name = "Z #10 Kira Neumann (21y F) — Parkour & Skateboarder (#29)";
      g.y_haplogroup = "None (XX)";
      g.mt_haplogroup = "J1c";
      g.ancestry = AncestryCluster::CentralWesternEuropean;
      g.sex = BiologicalSex::Female;
      g.age_years = 21.0;
      g.height_m = 1.67;
      // Phase K1 (1:1 8K refs): sunlit Fitz II-III warm peach tan, rich nose/cheek ephelides freckles,
      // warm olive-amber-hazel eyes (HERC2 AG + OCA2 R419Q), lush wavy deep espresso-chocolate hair (TCHH/PRSS53 2B)
      g.snps = {1, 2, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 2, 0, 0};
      g.markings = {0.18f, 0.92f, 0.0f, 0.0f, 0.04f};
      g.polygenic_muscle_z = 0.85f;
      g.polygenic_adiposity_z = -1.95f;
      g.polygenic_frame_z = -0.20f;
      break;
  }
  return g;
}

bool parse_character_genotype_preset(std::string_view slug, CharacterGenotypePreset& out_preset) noexcept {
  const std::string s = to_lower_slug(slug);
  if (s == "canonical" || s == "canonical_female_23" || s == "baseline") { out_preset = CharacterGenotypePreset::CanonicalFemale23; return true; }
  if (s == "lukas" || s == "lukas_weber" || s == "char_01")              { out_preset = CharacterGenotypePreset::LukasWeber; return true; }
  if (s == "artjom" || s == "artjom_reichert" || s == "char_02")         { out_preset = CharacterGenotypePreset::ArtjomReichert; return true; }
  if (s == "kemal" || s == "kemal_keller" || s == "char_03")             { out_preset = CharacterGenotypePreset::KemalKeller; return true; }
  if (s == "marek" || s == "marek_schaefer" || s == "char_04")           { out_preset = CharacterGenotypePreset::MarekSchaefer; return true; }
  if (s == "anna" || s == "anna_hartmann" || s == "char_05")             { out_preset = CharacterGenotypePreset::AnnaHartmann; return true; }
  if (s == "timur" || s == "timur_eckhardt" || s == "char_06")           { out_preset = CharacterGenotypePreset::TimurEckhardt; return true; }
  if (s == "hannah" || s == "hannah_moeller" || s == "char_07")          { out_preset = CharacterGenotypePreset::HannahMoeller; return true; }
  if (s == "heinrich" || s == "heinrich_engelhardt" || s == "doc" || s == "char_08") {
    out_preset = CharacterGenotypePreset::HeinrichEngelhardt;
    return true;
  }
  if (s == "jonas" || s == "jonas_schilling" || s == "char_09")          { out_preset = CharacterGenotypePreset::JonasSchilling; return true; }
  if (s == "maxim" || s == "maxim_walter" || s == "char_10")             { out_preset = CharacterGenotypePreset::MaximWalter; return true; }
  if (s == "nico" || s == "nico_becker" || s == "char_11")               { out_preset = CharacterGenotypePreset::NicoBecker; return true; }
  if (s == "leon" || s == "leon_dietrich" || s == "char_12")             { out_preset = CharacterGenotypePreset::LeonDietrich; return true; }
  if (s == "fitz1" || s == "fitzpatrick1" || s == "type1")               { out_preset = CharacterGenotypePreset::FitzpatrickTypeI; return true; }
  if (s == "fitz3" || s == "fitzpatrick3" || s == "type3")               { out_preset = CharacterGenotypePreset::FitzpatrickTypeIII; return true; }
  if (s == "fitz4" || s == "fitzpatrick4" || s == "type4")               { out_preset = CharacterGenotypePreset::FitzpatrickTypeIV; return true; }
  if (s == "fitz5" || s == "fitzpatrick5" || s == "type5")               { out_preset = CharacterGenotypePreset::FitzpatrickTypeV; return true; }
  if (s == "fitz6" || s == "fitzpatrick6" || s == "type6")               { out_preset = CharacterGenotypePreset::FitzpatrickTypeVI; return true; }
  if (s == "katja" || s == "katja_lindemann" || s == "defib" || s == "s2_01")   { out_preset = CharacterGenotypePreset::KatjaLindemann; return true; }
  if (s == "hannes" || s == "hannes_vogt" || s == "isolator" || s == "s2_02")   { out_preset = CharacterGenotypePreset::HannesVogt; return true; }
  if (s == "malik" || s == "malik_oeztuerk" || s == "optik" || s == "s2_03")    { out_preset = CharacterGenotypePreset::MalikOeztuerk; return true; }
  if (s == "olaf" || s == "olaf_kramer" || s == "bugor" || s == "s2_04")        { out_preset = CharacterGenotypePreset::OlafKramer; return true; }
  if (s == "sabine" || s == "sabine_sova2" || s == "sova2" || s == "s2_05")     { out_preset = CharacterGenotypePreset::SabineSova2; return true; }
  if (s == "jens" || s == "jens_sova1" || s == "sova1" || s == "s2_06")         { out_preset = CharacterGenotypePreset::JensSova1; return true; }
  if (s == "inga" || s == "inga_richter" || s == "schild" || s == "z_01")       { out_preset = CharacterGenotypePreset::IngaRichter; return true; }
  if (s == "viktor" || s == "viktor_kowalski" || s == "tossol" || s == "z_02")  { out_preset = CharacterGenotypePreset::ViktorKowalski; return true; }
  if (s == "marta" || s == "marta_vogel" || s == "vydelka" || s == "z_03")      { out_preset = CharacterGenotypePreset::MartaVogel; return true; }
  if (s == "damir" || s == "damir_kovac" || s == "rezak" || s == "z_04")        { out_preset = CharacterGenotypePreset::DamirKovac; return true; }
  if (s == "meilin" || s == "meilin_chen" || s == "skalpel" || s == "z_05")     { out_preset = CharacterGenotypePreset::MeiLinChen; return true; }
  if (s == "karlheinz" || s == "karlheinz_brenner" || s == "brenner" || s == "z_06") { out_preset = CharacterGenotypePreset::KarlHeinzBrenner; return true; }
  if (s == "klara" || s == "klara_bergmann" || s == "1910" || s == "z_07")      { out_preset = CharacterGenotypePreset::KlaraBergmann; return true; }
  if (s == "friedrich" || s == "friedrich_lichtenberg" || s == "1810" || s == "z_08") { out_preset = CharacterGenotypePreset::FriedrichVonLichtenberg; return true; }
  if (s == "lina" || s == "lina_berger" || s == "climber" || s == "char_27")          { out_preset = CharacterGenotypePreset::LinaBerger; return true; }
  if (s == "kira" || s == "kira_neumann" || s == "skater" || s == "char_29")          { out_preset = CharacterGenotypePreset::KiraNeumann; return true; }
  return false;
}

}  // namespace bs
