// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Parametric Biomechanical Facts & Multi-Scale Demographic Prevalence / Projection Engine (`bs_core`).
 *
 * Computes live physiological strength facts for the currently configured `BodyGenome`
 * (max molar bite force, vertebral compressive fracture tolerance, femoral bending load,
 * scalp hair body-weight strand count) AND estimates living adult population counts,
 * geographic breakdowns (Global -> Region -> Country -> City), and 2025 -> 2050 -> 2100
 * demographic projections (grounded in UN WPP 2024, Eurostat NUTS-3 / Urban Audit, and
 * peer-reviewed anthropometric distributions).
 */
#pragma once

#include <string>
#include <vector>

#include "core/body_params.h"

namespace bs {

struct BiomechanicalFacts {
  double max_molar_bite_force_kgf = 0.0;
  double max_molar_bite_force_n = 0.0;
  double l5_s1_fracture_tolerance_kgf = 0.0;
  double l5_s1_fracture_tolerance_kn = 0.0;
  double femur_bending_fracture_kgf = 0.0;
  double single_hair_tensile_g = 0.0;
  uint32_t hairs_to_hold_body_weight = 0u;
  double estimated_body_mass_kg = 0.0;
  double stature_percentile_in_cluster = 50.0;
  // Coupled skeletal pathology clinical & epidemiological telemetry
  double bmd_t_score = 0.2;
  int mirels_score = 0;
  double pathology_annual_incidence_per_million = 0.0;
  double pathology_adult_prevalence_pct = 0.0;
  double pathology_world_living_cases = 0.0;
  std::string pathology_name = "Healthy Adult Skeleton";
  std::string pathology_icd11 = "None";
};

struct RegionalDemographicEntry {
  std::string scope;            // "Global", "Region", "Country", "City"
  std::string name;
  double total_adults_2027 = 0.0;
  double matching_adults_2027 = 0.0;
  double matching_share_pct = 0.0;
  double matching_adults_2050 = 0.0;
  double matching_adults_2100 = 0.0;
  double total_humanity_or_area_2050 = 0.0;
  double total_humanity_or_area_2100 = 0.0;
};

struct DemographicPrevalenceReport {
  double global_population_2027 = 8.35e9;
  double global_population_2050 = 9.66e9;
  double global_population_2100 = 10.18e9;
  double global_adults_2027 = 5.96e9;
  double global_matching_adults_2027 = 0.0;
  double global_matching_adults_2050 = 0.0;
  double global_matching_adults_2100 = 0.0;
  double global_matching_pct_2027 = 0.0;
  double age_band_half_width_years = 3.0;
  double stature_band_cm = 4.0;
  std::vector<RegionalDemographicEntry> breakdown;
};

[[nodiscard]] BiomechanicalFacts compute_biomechanical_facts(const BodyGenome& genome) noexcept;

[[nodiscard]] DemographicPrevalenceReport compute_demographic_prevalence(const BodyGenome& genome);

}  // namespace bs
