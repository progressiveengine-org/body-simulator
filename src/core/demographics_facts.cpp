// SPDX-License-Identifier: AGPL-3.0-only
#include "core/demographics_facts.h"
#include "anatomy/skeleton_pathology.h"

#include <algorithm>
#include <cmath>

namespace bs {

namespace {

constexpr double kG = 9.80665;
constexpr double kInvSqrt2 = 0.7071067811865475244;

double normal_cdf(double z) noexcept {
  return 0.5 * (1.0 + std::erf(z * kInvSqrt2));
}

double normal_band_prob(double x, double mean, double sd, double half_band) noexcept {
  const double z_hi = (x + half_band - mean) / std::max(sd, 1e-4);
  const double z_lo = (x - half_band - mean) / std::max(sd, 1e-4);
  return std::clamp(normal_cdf(z_hi) - normal_cdf(z_lo), 1e-5, 1.0);
}

struct ClusterStats {
  double mean_h_f_m;
  double mean_h_m_m;
  double sd_h_m;
  double blue_iris_prob;
  double green_hazel_prob;
};

ClusterStats cluster_stats(AncestryCluster c) noexcept {
  switch (c) {
    case AncestryCluster::NorthernNortheasternEuropean: return {1.675, 1.805, 0.065, 0.58, 0.24};
    case AncestryCluster::CentralWesternEuropean:       return {1.660, 1.790, 0.066, 0.34, 0.28};
    case AncestryCluster::EasternEuropean:              return {1.655, 1.780, 0.066, 0.36, 0.26};
    case AncestryCluster::SouthernMediterranean:        return {1.625, 1.755, 0.064, 0.10, 0.20};
    case AncestryCluster::SubSaharanAfrican:            return {1.615, 1.735, 0.070, 0.002, 0.015};
    case AncestryCluster::NorthAfricanMiddleEastern:    return {1.605, 1.735, 0.065, 0.03, 0.11};
    case AncestryCluster::EastAsian:                    return {1.595, 1.725, 0.062, 0.002, 0.01};
    case AncestryCluster::SouthAsian:                   return {1.555, 1.675, 0.064, 0.01, 0.04};
    case AncestryCluster::SoutheastAsian:               return {1.545, 1.660, 0.062, 0.002, 0.01};
    case AncestryCluster::IndigenousAmericas:           return {1.565, 1.685, 0.064, 0.005, 0.02};
    case AncestryCluster::IndigenousOceania:            return {1.620, 1.740, 0.068, 0.01, 0.03};
    case AncestryCluster::IndigenousCircumpolar:        return {1.575, 1.690, 0.063, 0.02, 0.04};
    default:                                            return {1.625, 1.750, 0.068, 0.10, 0.12};
  }
}

double iris_probability(IrisColorPreset iris, const ClusterStats& cs) noexcept {
  switch (iris) {
    case IrisColorPreset::Blue:                return cs.blue_iris_prob * 0.72;
    case IrisColorPreset::GreyBlue:            return cs.blue_iris_prob * 0.28;
    case IrisColorPreset::Green:               return cs.green_hazel_prob * 0.42;
    case IrisColorPreset::Hazel:               return cs.green_hazel_prob * 0.58;
    case IrisColorPreset::Amber:               return 0.03;
    case IrisColorPreset::LightBrown:          return std::max(0.05, (1.0 - cs.blue_iris_prob - cs.green_hazel_prob) * 0.30);
    case IrisColorPreset::DarkBrown:           return std::max(0.05, (1.0 - cs.blue_iris_prob - cs.green_hazel_prob) * 0.70);
    case IrisColorPreset::CustomHeterochromia: return 0.006;
  }
  return 0.10;
}

}  // namespace

BiomechanicalFacts compute_biomechanical_facts(const BodyGenome& g) noexcept {
  BiomechanicalFacts f{};
  const bool is_male = (g.sex == BiologicalSex::Male);
  const auto cs = cluster_stats(g.ancestry);
  const double mean_h = is_male ? cs.mean_h_m_m : cs.mean_h_f_m;
  f.stature_percentile_in_cluster = std::clamp(normal_cdf((g.height_m - mean_h) / cs.sd_h_m) * 100.0, 0.1, 99.9);

  // Body mass estimate
  const double base_bmi = is_male ? 23.2 : 21.6;
  const double fat_d = (g.metabolic.body_fat_fraction - (is_male ? 0.16 : 0.22)) * 28.0;
  const double musc_d = (g.metabolic.skeletal_muscle_mass_index - (is_male ? 9.0 : 7.4)) * 1.4;
  f.estimated_body_mass_kg = std::clamp(base_bmi + fat_d + musc_d, 13.5, 52.0) * g.height_m * g.height_m;

  const auto patho = anatomy::compute_pathology_biomech_impact(g);

  // 1. Max molar bite force (Braun et al. / van Eijden: ~540 N F, ~740 N M in young adults, modulated by muscle, age & caries!)
  const double bite_base_n = is_male ? 735.0 : 545.0;
  const double age_musc = 1.0 - 0.34 * std::clamp((g.age_years - 35.0) / 55.0, 0.0, 1.0);
  const double musc_fac = std::clamp(g.metabolic.skeletal_muscle_mass_index / (is_male ? 9.0 : 7.4), 0.55, 1.45);
  f.max_molar_bite_force_n = bite_base_n * age_musc * std::pow(musc_fac, 0.65) *
                             std::clamp(g.skeletal_frame_scale, 0.80, 1.25) * patho.bite_force_factor;
  f.max_molar_bite_force_kgf = f.max_molar_bite_force_n / kG;

  // 2. L5/S1 vertebral axial compressive fracture limit (Brinckmann / Mosekilde, coupled to skeletal pathology)
  const double vert_base_n = is_male ? 7400.0 : 6100.0;
  const double age_bmd = 1.0 - (is_male ? 0.42 : 0.56) * std::clamp((g.age_years - 32.0) / 58.0, 0.0, 1.1);
  const double vert_n = vert_base_n * (g.height_m / 1.70) * g.skeletal_frame_scale * age_bmd *
                        std::clamp(g.ecm.collagen_I_factor, 0.25, 1.35) * patho.l5_s1_strength_factor;
  f.l5_s1_fracture_tolerance_kn = std::max(0.85, vert_n * 1e-3);
  f.l5_s1_fracture_tolerance_kgf = (f.l5_s1_fracture_tolerance_kn * 1000.0) / kG;

  // 3. Femur bending/side-impact fracture load (sharply degraded by distal osteosarcoma, myeloma, osteoporosis!)
  const double fem_n = (is_male ? 7200.0 : 5900.0) * (g.height_m / 1.70) * age_bmd *
                       std::clamp(g.ecm.collagen_I_factor, 0.25, 1.35) * patho.femur_strength_factor;
  f.femur_bending_fracture_kgf = std::max(55.0, fem_n / kG);

  // Pathology telemetry & global living adult prevalence estimate (5.96B global adults in 2027)
  f.bmd_t_score = patho.bmd_t_score;
  f.mirels_score = patho.mirels_score;
  f.pathology_annual_incidence_per_million = patho.annual_incidence_per_million;
  f.pathology_adult_prevalence_pct = patho.adult_prevalence_pct;
  f.pathology_world_living_cases = 5.96e9 * (patho.adult_prevalence_pct * 0.01);
  f.pathology_name = std::string(patho.clinical_name);
  f.pathology_icd11 = std::string(patho.icd11_code);

  // 4. Single scalp hair tensile breaking load (~85-105 g for healthy keratin; thins slightly with age/curl ellipticity)
  const double curl_fac = (static_cast<uint8_t>(g.hair_curl) >= 6u) ? 0.84 : 1.00;
  const double age_hair = 1.0 - 0.16 * std::clamp((g.age_years - 35.0) / 55.0, 0.0, 1.0);
  f.single_hair_tensile_g = 94.0 * curl_fac * age_hair * std::clamp(g.ecm.collagen_I_factor, 0.6, 1.2);
  f.hairs_to_hold_body_weight = static_cast<uint32_t>(std::ceil((f.estimated_body_mass_kg * 1000.0) / std::max(25.0, f.single_hair_tensile_g)));

  return f;
}

DemographicPrevalenceReport compute_demographic_prevalence(const BodyGenome& g) {
  DemographicPrevalenceReport rep{};
  const auto cs = cluster_stats(g.ancestry);
  const bool is_male = (g.sex == BiologicalSex::Male);
  const double mean_h = is_male ? cs.mean_h_m_m : cs.mean_h_f_m;

  // Joint probability inside the matching ancestry/region cohort:
  //   P(sex ~ 0.50) * P(age within +/-3y band) * P(stature within +/-4cm) * P(iris color)
  const double p_sex = is_male ? 0.502 : 0.498;
  // Adult age density (ages 18..95): young adults ~1.45%/yr globally, ~1.15%/yr in Europe, tapering sharply >75y
  const double age_taper = (g.age_years < 60.0) ? 1.0 : std::exp(-(g.age_years - 60.0) / 18.0);
  const double p_age_global = std::clamp(0.0148 * (2.0 * rep.age_band_half_width_years) * age_taper, 0.002, 0.12);
  const double p_age_eu = std::clamp(0.0112 * (2.0 * rep.age_band_half_width_years) * age_taper, 0.002, 0.10);
  const double p_stature_local = normal_band_prob(g.height_m, mean_h, cs.sd_h_m, rep.stature_band_cm * 0.01);
  const double p_iris_local = iris_probability(g.iris_color, cs);

  // Global correlated trait prevalence (UN WPP 2024 + worldwide stature/iris priors)
  const double p_stature_global = normal_band_prob(g.height_m, is_male ? 1.72 : 1.595, 0.074, rep.stature_band_cm * 0.01);
  double p_iris_global = 0.085;  // ~8.5% global blue eyes
  if (g.iris_color == IrisColorPreset::DarkBrown) p_iris_global = 0.62;
  else if (g.iris_color == IrisColorPreset::LightBrown) p_iris_global = 0.18;
  else if (g.iris_color == IrisColorPreset::Hazel || g.iris_color == IrisColorPreset::Green) p_iris_global = 0.07;
  else if (g.iris_color == IrisColorPreset::GreyBlue) p_iris_global = 0.025;

  // Regional & City-level 2027 baseline reference table (UN WPP 2024 Medium Variant -> 2027/2050/2100, Eurostat NUTS-3)
  struct AreaSpec {
    const char* scope;
    const char* name;
    double adults_2027;
    double g2050;          // UN WPP 2050 total area multiplier relative to 2027
    double g2100;          // UN WPP 2100 total area multiplier relative to 2027
    double trait_mult_2050;// Cohort & allele trend 2027 -> 2050
    double trait_mult_2100;// Cohort & allele trend 2027 -> 2100
    double p_local_scale;  // Regional enrichment relative to Northern European/global baseline
    bool use_eu_age;
  };
  static constexpr AreaSpec kAreas[] = {
      {"Global",  "World (All Humanity)",       5.96e9,  1.157, 1.219, 0.94, 0.84, 1.00, false},
      {"Region",  "Europe (Total)",             6.13e8,  0.948, 0.793, 0.86, 0.66, 0.78, true},
      {"Region",  "Northern Europe",            8.71e7,  1.048, 1.008, 0.92, 0.78, 1.00, true},
      {"Country", "Finland",                    4.57e6,  0.992, 0.876, 0.90, 0.72, 1.12, true},
      {"Country", "Estonia",                    1.12e6,  0.960, 0.810, 0.88, 0.69, 1.14, true},
      {"Country", "Norway",                     4.50e6,  1.098, 1.108, 0.96, 0.82, 1.10, true},
      {"Country", "Ireland",                    4.14e6,  1.123, 1.064, 0.97, 0.81, 1.02, true},
      {"City",    "Helsinki Metro (Finland)",   1.30e6,  1.103, 1.132, 0.98, 0.84, 1.15, true},
      {"City",    "Tallinn (Estonia)",          3.78e5,  1.032, 0.942, 0.93, 0.76, 1.16, true},
      {"City",    "Oslo Metro (Norway)",        8.75e5,  1.160, 1.219, 1.01, 0.88, 1.11, true},
      {"City",    "Dublin Metro (Ireland)",     1.20e6,  1.170, 1.141, 1.00, 0.85, 1.04, true},
      {"City",    "Stockholm Metro (Sweden)",   1.98e6,  1.142, 1.192, 0.99, 0.85, 1.12, true},
      {"City",    "New York Metro (USA)",       1.57e7,  1.034, 1.014, 0.91, 0.79, 0.34, true},
      {"City",    "Tokyo Metro (Japan)",        3.13e7,  0.866, 0.624, 0.82, 0.56, 0.04, true},
  };

  rep.breakdown.reserve(std::size(kAreas));
  for (const auto& a : kAreas) {
    RegionalDemographicEntry e{};
    e.scope = a.scope;
    e.name = a.name;
    e.total_adults_2027 = a.adults_2027;
    e.total_humanity_or_area_2050 = a.adults_2027 * a.g2050;
    e.total_humanity_or_area_2100 = a.adults_2027 * a.g2100;

    double p_joint = 0.0;
    if (std::string(a.scope) == "Global") {
      p_joint = p_sex * p_age_global * p_stature_global * p_iris_global;
    } else {
      const double p_age = a.use_eu_age ? p_age_eu : p_age_global;
      p_joint = p_sex * p_age * p_stature_local * std::clamp(p_iris_local * a.p_local_scale, 0.0005, 0.88);
    }
    e.matching_adults_2027 = a.adults_2027 * p_joint;
    e.matching_share_pct = p_joint * 100.0;
    e.matching_adults_2050 = e.matching_adults_2027 * a.trait_mult_2050;
    e.matching_adults_2100 = e.matching_adults_2027 * a.trait_mult_2100;
    if (std::string(a.scope) == "Global") {
      rep.global_matching_adults_2027 = e.matching_adults_2027;
      rep.global_matching_adults_2050 = e.matching_adults_2050;
      rep.global_matching_adults_2100 = e.matching_adults_2100;
      rep.global_matching_pct_2027 = e.matching_share_pct;
    }
    rep.breakdown.push_back(std::move(e));
  }

  return rep;
}

}  // namespace bs
