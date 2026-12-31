// SPDX-License-Identifier: AGPL-3.0-only
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

#include "core/biofluid_catalog.h"
#include "physiology/biofluid_secretion_physiology.h"
#include "physiology/gi_physiology.h"

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

bool is_finite_rgb(const std::array<float, 3>& c) {
  return std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]);
}

float luma_rgb(const std::array<float, 3>& c) {
  return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

}  // namespace

int main() {
  using namespace bs;
  using namespace bs::physiology;

  const auto kinds = all_biofluid_kinds();
  std::printf("[biofluid_test] Active edition=%s, fluid_count=%zu\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              "FULL",
#else
              "CENSORED",
#endif
              kinds.size());

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  expect(kinds.size() == 27u, "FULL edition exposes all 27 biological fluid kinds");
#else
  expect(kinds.size() == 22u, "CENSORED edition exposes strictly 22 non-reproductive fluid kinds");
#endif

  // 1. Validate every active BioFluidKind: finite constants, bounds, Carreau-Yasuda monotonicity, round-trip slugs
  const BioFluidStateMod default_mod{};
  const std::array<float, 7> shear_rates{0.0f, 0.05f, 0.5f, 5.0f, 50.0f, 500.0f, 5000.0f};
  size_t shear_thinning_count = 0u;
  size_t newtonian_count = 0u;

  for (const BioFluidKind k : kinds) {
    const std::string_view name = biofluid_kind_name(k);
    expect(!name.empty(), "biofluid_kind_name returns non-empty slug");
    const auto parsed_opt = parse_biofluid_kind(name);
    expect(parsed_opt.has_value() && *parsed_opt == k, "parse_biofluid_kind(opt) round-trips canonical slug");
    BioFluidKind parsed_out = BioFluidKind::Water;
    expect(parse_biofluid_kind(name, parsed_out) && parsed_out == k,
           "parse_biofluid_kind(out) round-trips canonical slug");

    const BioFluidMaterialProps m = evaluate_biofluid_material(k, default_mod);
    expect(m.kind == k, "Evaluated material preserves BioFluidKind");
    expect(std::isfinite(m.density_kg_m3) && m.density_kg_m3 >= 850.0f && m.density_kg_m3 <= 1200.0f,
           "Fluid density in realistic biological range [850, 1200] kg/m^3");
    expect(std::isfinite(m.zero_shear_viscosity_pa_s) && m.zero_shear_viscosity_pa_s > 0.0f,
           "Zero-shear viscosity finite and positive");
    expect(std::isfinite(m.inf_shear_viscosity_pa_s) && m.inf_shear_viscosity_pa_s > 0.0f &&
               m.inf_shear_viscosity_pa_s <= m.zero_shear_viscosity_pa_s + 1e-7f,
           "Infinite-shear viscosity positive and <= zero-shear viscosity");
    expect(std::isfinite(m.power_law_index_n) && m.power_law_index_n >= 0.20f && m.power_law_index_n <= 1.0f,
           "Power-law index n in [0.20, 1.0]");
    expect(std::isfinite(m.surface_tension_n_m) && m.surface_tension_n_m >= 0.025f && m.surface_tension_n_m <= 0.080f,
           "Surface tension in [0.025, 0.080] N/m");
    expect(std::isfinite(m.skin_contact_angle_deg) && m.skin_contact_angle_deg >= 10.0f &&
               m.skin_contact_angle_deg <= 110.0f,
           "Skin contact angle in [10, 110] deg");
    expect(m.adhesion_01 >= 0.0f && m.adhesion_01 <= 1.0f && m.cohesion_01 >= 0.0f && m.cohesion_01 <= 1.0f,
           "Adhesion and cohesion bounded in [0, 1]");
    expect(std::isfinite(m.spinnbarkeit_m) && m.spinnbarkeit_m >= 0.002f && m.spinnbarkeit_m <= 0.16f,
           "Spinnbarkeit stretch length bounded in [0.002, 0.16] m");
    expect(std::isfinite(m.elastic_modulus_pa) && m.elastic_modulus_pa >= 0.0f,
           "Elastic storage modulus finite and non-negative");
    expect(m.evaporation_rate_01 >= 0.0f && m.evaporation_rate_01 <= 1.0f,
           "Evaporation rate bounded in [0, 1]");
    expect(std::isfinite(m.ior) && m.ior >= 1.333f && m.ior <= 1.410f,
           "Optical IOR bounded strictly in [1.333, 1.410]");
    expect(is_finite_rgb(m.absorption_sigma_a_rgb) && m.absorption_sigma_a_rgb[0] >= 0.0f &&
               m.absorption_sigma_a_rgb[1] >= 0.0f && m.absorption_sigma_a_rgb[2] >= 0.0f,
           "Beer-Lambert absorption sigma_a finite and non-negative");
    expect(is_finite_rgb(m.scattering_sigma_s_rgb) && m.scattering_sigma_s_rgb[0] >= 0.0f &&
               m.scattering_sigma_s_rgb[1] >= 0.0f && m.scattering_sigma_s_rgb[2] >= 0.0f,
           "Mie scattering sigma_s finite and non-negative");
    expect(std::isfinite(m.scattering_anisotropy_g) && m.scattering_anisotropy_g >= -1.0f &&
               m.scattering_anisotropy_g <= 1.0f,
           "Henyey-Greenstein anisotropy g in [-1, 1]");
    expect(is_finite_rgb(m.base_tint_rgb) && m.base_tint_rgb[0] >= 0.0f && m.base_tint_rgb[0] <= 1.0f &&
               m.base_tint_rgb[1] >= 0.0f && m.base_tint_rgb[1] <= 1.0f &&
               m.base_tint_rgb[2] >= 0.0f && m.base_tint_rgb[2] <= 1.0f,
           "Base linear RGB tint bounded in [0, 1]");
    expect(std::isfinite(m.pH) && m.pH >= 1.0f && m.pH <= 9.0f, "Fluid pH in realistic range [1.0, 9.0]");
    expect(m.water_fraction_01 >= 0.0f && m.water_fraction_01 <= 1.0f &&
               m.solid_particulate_01 >= 0.0f && m.solid_particulate_01 <= 1.0f,
           "Water and particulate fractions bounded in [0, 1]");

    // Carreau-Yasuda monotonicity verification
    float prev_mu = evaluate_carreau_viscosity_pa_s(m, shear_rates[0]);
    expect(std::fabs(prev_mu - m.zero_shear_viscosity_pa_s) < 1e-6f,
           "Carreau viscosity at 0 shear equals zero-shear viscosity mu_0");
    for (size_t i = 1u; i < shear_rates.size(); ++i) {
      const float cur_mu = evaluate_carreau_viscosity_pa_s(m, shear_rates[i]);
      expect(std::isfinite(cur_mu) && cur_mu >= m.inf_shear_viscosity_pa_s - 1e-6f &&
                 cur_mu <= prev_mu + 1e-6f,
             "Carreau-Yasuda viscosity monotonically non-increasing and >= mu_inf");
      prev_mu = cur_mu;
    }

    if (m.power_law_index_n >= 0.999f) {
      ++newtonian_count;
      expect(std::fabs(prev_mu - m.zero_shear_viscosity_pa_s) < 1e-6f,
             "Newtonian fluid viscosity stays constant across shear rates");
    } else if (m.power_law_index_n <= 0.65f) {
      ++shear_thinning_count;
      expect(prev_mu < m.zero_shear_viscosity_pa_s * 0.50f,
             "Strong shear-thinning biofluid drops >50% viscosity at high shear");
    }
  }
  expect(newtonian_count >= 4u, "At least 4 Newtonian fluids (Water, Sweat, Urine, CSF)");
  expect(shear_thinning_count >= 10u, "At least 10 strong Carreau-Yasuda shear-thinning fluids");

  // Verify fallback behavior for out-of-range enum value and edition slug gating
  const auto fallback_mat = evaluate_biofluid_material(static_cast<BioFluidKind>(250u), default_mod);
  expect(fallback_mat.kind == BioFluidKind::Water, "Out-of-range BioFluidKind falls back neutrally to Water");
  expect(biofluid_kind_name(static_cast<BioFluidKind>(250u)) == "water",
         "Out-of-range biofluid_kind_name falls back cleanly to water");

#if !(defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1))
  expect(!parse_biofluid_kind("cervical_mucus").has_value(), "CENSORED rejects cervical_mucus slug");
  expect(!parse_biofluid_kind("vestibular_lubrication").has_value(), "CENSORED rejects vestibular_lubrication slug");
  expect(!parse_biofluid_kind("pre_ejaculate").has_value(), "CENSORED rejects pre_ejaculate slug");
  expect(!parse_biofluid_kind("seminal_fluid").has_value(), "CENSORED rejects seminal_fluid slug");
  expect(!parse_biofluid_kind("menstrual_fluid").has_value(), "CENSORED rejects menstrual_fluid slug");
#endif

  // 2. Urine Osmolarity Optical Darkening (50 -> 580 -> 1200 mOsm/kg)
  BioFluidStateMod mod_u_dilute{};
  mod_u_dilute.urine_osmolarity_mosm_kg = 80.0f;
  BioFluidStateMod mod_u_mid{};
  mod_u_mid.urine_osmolarity_mosm_kg = 580.0f;
  BioFluidStateMod mod_u_conc{};
  mod_u_conc.urine_osmolarity_mosm_kg = 1180.0f;
  const auto u_dil = evaluate_biofluid_material(BioFluidKind::Urine, mod_u_dilute);
  const auto u_mid = evaluate_biofluid_material(BioFluidKind::Urine, mod_u_mid);
  const auto u_con = evaluate_biofluid_material(BioFluidKind::Urine, mod_u_conc);
  std::printf("[biofluid_test] Urine sigma_a_B: dilute=%.1f, mid=%.1f, conc=%.1f m^-1 | luma=%.3f -> %.3f -> %.3f\n",
              u_dil.absorption_sigma_a_rgb[2], u_mid.absorption_sigma_a_rgb[2], u_con.absorption_sigma_a_rgb[2],
              luma_rgb(u_dil.base_tint_rgb), luma_rgb(u_mid.base_tint_rgb), luma_rgb(u_con.base_tint_rgb));
  expect(u_dil.absorption_sigma_a_rgb[2] < u_mid.absorption_sigma_a_rgb[2] &&
             u_mid.absorption_sigma_a_rgb[2] < u_con.absorption_sigma_a_rgb[2],
         "Urine blue urochrome Beer-Lambert absorption increases monotonically with osmolarity");
  expect(luma_rgb(u_dil.base_tint_rgb) > luma_rgb(u_mid.base_tint_rgb) &&
             luma_rgb(u_mid.base_tint_rgb) > luma_rgb(u_con.base_tint_rgb),
         "Urine base tint darkens optically from pale straw to dark amber with osmolarity");
  expect(u_con.density_kg_m3 > u_dil.density_kg_m3 + 20.0f,
         "Concentrated urine has realistically higher specific gravity / density");

  // 3. Arterial vs Venous Blood SpO2 Optical & Hematocrit Viscosity Shift
  BioFluidStateMod mod_blood{};
  mod_blood.blood_spo2_01 = 0.98f;
  mod_blood.hematocrit_01 = 0.44f;
  const auto b_art = evaluate_biofluid_material(BioFluidKind::BloodArterial, mod_blood);
  const auto b_ven = evaluate_biofluid_material(BioFluidKind::BloodVenous, mod_blood);
  BioFluidStateMod mod_hypox = mod_blood;
  mod_hypox.blood_spo2_01 = 0.65f;
  const auto b_hypox = evaluate_biofluid_material(BioFluidKind::BloodArterial, mod_hypox);
  BioFluidStateMod mod_poly = mod_blood;
  mod_poly.hematocrit_01 = 0.58f;
  const auto b_poly = evaluate_biofluid_material(BioFluidKind::BloodArterial, mod_poly);
  std::printf("[biofluid_test] Blood: Art R_tint=%.3f sigma_aR=%.0f | Ven R_tint=%.3f sigma_aR=%.0f | mu0(0.44)=%.4f vs mu0(0.58)=%.4f\n",
              b_art.base_tint_rgb[0], b_art.absorption_sigma_a_rgb[0],
              b_ven.base_tint_rgb[0], b_ven.absorption_sigma_a_rgb[0],
              b_art.zero_shear_viscosity_pa_s, b_poly.zero_shear_viscosity_pa_s);
  expect(b_art.base_tint_rgb[0] > b_ven.base_tint_rgb[0] + 0.15f,
         "Arterial oxygenated blood is brighter scarlet red than venous blood");
  expect(b_ven.absorption_sigma_a_rgb[0] > b_art.absorption_sigma_a_rgb[0] * 1.8f,
         "Venous deoxyhemoglobin exhibits substantially higher red-channel Beer-Lambert absorption");
  expect(b_hypox.absorption_sigma_a_rgb[0] > b_art.absorption_sigma_a_rgb[0] * 2.0f &&
             b_hypox.base_tint_rgb[0] < b_art.base_tint_rgb[0] - 0.15f,
         "Arterial hypoxemia shifts blood color darker and increases red absorption");
  expect(b_poly.zero_shear_viscosity_pa_s > b_art.zero_shear_viscosity_pa_s * 1.45f,
         "Elevated hematocrit markedly raises blood Carreau zero-shear viscosity");

  // 4. Chyle Postprandial Milky Scattering & Rhinitis Purulence Shift
  BioFluidStateMod mod_chyle_fast{};
  mod_chyle_fast.chyle_opacity_01 = 0.10f;
  BioFluidStateMod mod_chyle_fed{};
  mod_chyle_fed.chyle_opacity_01 = 0.95f;
  const auto ch_fast = evaluate_biofluid_material(BioFluidKind::ChyleMilky, mod_chyle_fast);
  const auto ch_fed = evaluate_biofluid_material(BioFluidKind::ChyleMilky, mod_chyle_fed);
  expect(ch_fed.scattering_sigma_s_rgb[0] > ch_fast.scattering_sigma_s_rgb[0] * 5.0f,
         "Postprandial chylomicron surge increases ChyleMilky Mie scattering >5x");

  BioFluidStateMod mod_rhin_clear{};
  mod_rhin_clear.rhinitis_purulence_01 = 0.0f;
  BioFluidStateMod mod_rhin_pur{};
  mod_rhin_pur.rhinitis_purulence_01 = 1.0f;
  const auto nm_clr = evaluate_biofluid_material(BioFluidKind::NasalMucusThick, mod_rhin_clear);
  const auto nm_pur = evaluate_biofluid_material(BioFluidKind::NasalMucusThick, mod_rhin_pur);
  expect(nm_pur.scattering_sigma_s_rgb[0] > nm_clr.scattering_sigma_s_rgb[0] * 2.5f &&
             nm_pur.base_tint_rgb[2] < nm_clr.base_tint_rgb[2] - 0.25f,
         "Purulent rhinitis thickens and shifts nasal mucus toward opaque yellow-green");

  // 5. GI Physiology Bristol 1 vs 4 vs 7 & Diarrhea Rheology + Water Output + Baseline Preservation
  BodyGenome f23{};
  f23.sex = BiologicalSex::Female;
  f23.age_years = 23.0;
  f23.height_m = 1.74;

  GiPhysiologyInput gi_base{};
  const auto gi_default = evaluate_gi_physiology(f23, gi_base);
  expect(gi_default.stool_water_output_ml_day >= 95.0f && gi_default.stool_water_output_ml_day <= 220.0f,
         "GI default baseline stool water preserved in healthy [95, 220] mL/day range");
  expect(std::fabs(gi_default.bristol_scale_1to7 - 3.8f) < 1e-4f,
         "GI default baseline Bristol scale is 3.8");

  GiPhysiologyInput gi_b1{};
  gi_b1.bristol_scale_1to7 = 1.0f;
  const auto st_b1 = evaluate_gi_physiology(f23, gi_b1);

  GiPhysiologyInput gi_b4{};
  gi_b4.bristol_scale_1to7 = 4.0f;
  const auto st_b4 = evaluate_gi_physiology(f23, gi_b4);

  GiPhysiologyInput gi_b7{};
  gi_b7.bristol_scale_1to7 = 7.0f;
  gi_b7.diarrhea_severity_01 = 1.0f;
  const auto st_b7 = evaluate_gi_physiology(f23, gi_b7);

  std::printf("[biofluid_test] GI Bristol: B1(H2O=%.2f, mu=%.2f, out=%.0f mL/d) | B4(H2O=%.2f, mu=%.2f, out=%.0f mL/d) | B7(H2O=%.2f, mu=%.4f, out=%.0f mL/d)\n",
              st_b1.luminal_water_fraction_01, st_b1.colonic_fluid_viscosity_pa_s, st_b1.stool_water_output_ml_day,
              st_b4.luminal_water_fraction_01, st_b4.colonic_fluid_viscosity_pa_s, st_b4.stool_water_output_ml_day,
              st_b7.luminal_water_fraction_01, st_b7.colonic_fluid_viscosity_pa_s, st_b7.stool_water_output_ml_day);

  expect(st_b1.luminal_water_fraction_01 < st_b4.luminal_water_fraction_01 &&
             st_b4.luminal_water_fraction_01 < st_b7.luminal_water_fraction_01,
         "GI luminal water fraction increases strictly from Bristol 1 -> 4 -> 7");
  expect(st_b1.colonic_fluid_viscosity_pa_s > st_b4.colonic_fluid_viscosity_pa_s * 4.0f &&
             st_b4.colonic_fluid_viscosity_pa_s > st_b7.colonic_fluid_viscosity_pa_s * 50.0f,
         "GI colonic fluid viscosity drops dramatically from Bristol 1 -> 4 -> 7");
  expect(st_b1.stool_water_output_ml_day < st_b4.stool_water_output_ml_day &&
             st_b7.stool_water_output_ml_day >= 2500.0f,
         "Severe Bristol 7 diarrhea expands stool water output to >= 2500 mL/day");
  expect(st_b1.colonic_transit_hr > st_b4.colonic_transit_hr &&
             st_b4.colonic_transit_hr > st_b7.colonic_transit_hr * 2.5f,
         "Colonic transit accelerates sharply from Bristol 1 constipation to Bristol 7 diarrhea");

  // Full Bristol 1..7 monotonic sweep
  float prev_h2o = 0.0f;
  float prev_mu = 1e9f;
  float prev_out = 0.0f;
  for (int b = 1; b <= 7; ++b) {
    GiPhysiologyInput gi_b{};
    gi_b.bristol_scale_1to7 = static_cast<float>(b);
    const auto st_b = evaluate_gi_physiology(f23, gi_b);
    expect(st_b.luminal_water_fraction_01 > prev_h2o, "Bristol 1..7 water fraction strictly increases");
    expect(st_b.colonic_fluid_viscosity_pa_s < prev_mu, "Bristol 1..7 viscosity strictly decreases");
    expect(st_b.stool_water_output_ml_day > prev_out, "Bristol 1..7 stool water output strictly increases");
    prev_h2o = st_b.luminal_water_fraction_01;
    prev_mu = st_b.colonic_fluid_viscosity_pa_s;
    prev_out = st_b.stool_water_output_ml_day;
  }

  // Verify existing GI baseline behaviors remain 100% preserved (fasting vs fed vs fat brake vs stress vs age/sex)
  {
    GiPhysiologyInput in_fast{};
    in_fast.prandial_state_01 = 0.0f;
    in_fast.vagal_tone_01 = 0.72f;
    const auto p_fast = evaluate_gi_physiology(f23, in_fast);
    GiPhysiologyInput in_fed = in_fast;
    in_fed.prandial_state_01 = 0.95f;
    in_fed.meal_fat_fraction_01 = 0.25f;
    in_fed.time_since_meal_min = 25.0f;
    const auto p_fed = evaluate_gi_physiology(f23, in_fed);
    GiPhysiologyInput in_fat = in_fed;
    in_fat.meal_fat_fraction_01 = 0.70f;
    const auto p_fat = evaluate_gi_physiology(f23, in_fat);
    GiPhysiologyInput in_stress = in_fed;
    in_stress.vagal_tone_01 = 0.15f;
    const auto p_stress = evaluate_gi_physiology(f23, in_stress);
    BodyGenome f85 = f23;
    f85.age_years = 85.0;
    f85.height_m = 1.66;
    const auto p_f85 = evaluate_gi_physiology(f85, in_fast);
    expect(p_fed.gastric_ph > p_fast.gastric_ph + 0.6f, "GI regression: fed gastric pH buffers upward");
    expect(p_fat.gastric_emptying_t50_min > p_fed.gastric_emptying_t50_min + 15.0f,
           "GI regression: high-fat meal delays gastric emptying");
    expect(p_fed.sma_blood_flow_ml_min > p_fast.sma_blood_flow_ml_min * 1.25f &&
               p_stress.sma_blood_flow_ml_min < p_fed.sma_blood_flow_ml_min * 0.82f,
           "GI regression: postprandial SMA hyperemia and sympathetic shunt intact");
    expect(p_fast.total_gi_fluid_load_l_day >= 7.5f && p_fast.total_gi_fluid_load_l_day <= 10.5f &&
               p_fast.stool_water_output_ml_day >= 95.0f && p_fast.stool_water_output_ml_day <= 220.0f,
           "GI regression: baseline Guyton-Hall 9 L/day balance and ~150 mL/day stool water intact");
    expect(p_f85.colonic_transit_hr > p_fast.colonic_transit_hr && p_f85.gastric_ph > p_fast.gastric_ph,
           "GI regression: adult aging colonic transit and hypochlorhydria intact");
  }

  // Catalog FecalSlurryDiarrhea rheology matches Bristol 1 vs 4 vs 7 ordering
  BioFluidStateMod fm_b1{}, fm_b4{}, fm_b7{};
  fm_b1.bristol_scale_1to7 = 1.0f;
  fm_b4.bristol_scale_1to7 = 4.0f;
  fm_b7.bristol_scale_1to7 = 7.0f;
  const auto mat_b1 = evaluate_biofluid_material(BioFluidKind::FecalSlurryDiarrhea, fm_b1);
  const auto mat_b4 = evaluate_biofluid_material(BioFluidKind::FecalSlurryDiarrhea, fm_b4);
  const auto mat_b7 = evaluate_biofluid_material(BioFluidKind::FecalSlurryDiarrhea, fm_b7);
  expect(mat_b1.zero_shear_viscosity_pa_s > mat_b4.zero_shear_viscosity_pa_s * 4.0f &&
             mat_b4.zero_shear_viscosity_pa_s > mat_b7.zero_shear_viscosity_pa_s * 50.0f &&
             mat_b7.water_fraction_01 > 0.92f,
         "FecalSlurryDiarrhea catalog rheology matches Bristol 1 -> 4 -> 7 transition");

  // 6. Multi-System BioFluid Secretion Physiology & Strict Adult Age Clamp [18, 95]
  BodyGenome clamped_young = f23;
  clamped_young.age_years = 10.0;  // Must clamp strictly to 18.0
  BodyGenome adult_18 = f23;
  adult_18.age_years = 18.0;
  const auto snap_clamped = evaluate_biofluid_physiology(clamped_young);
  const auto snap_18 = evaluate_biofluid_physiology(adult_18);
  expect(snap_clamped.evaluated_age_years == 18.0f &&
             std::fabs(snap_clamped.blood_volume_ml - snap_18.blood_volume_ml) < 1e-4f &&
             std::fabs(snap_clamped.eccrine_sweat_rate_ml_min - snap_18.eccrine_sweat_rate_ml_min) < 1e-5f,
         "Under-18 age strictly clamped to adult 18.0y floor");

  BodyGenome clamped_old = f23;
  clamped_old.age_years = 140.0;  // Must clamp strictly to 95.0
  const auto snap_old = evaluate_biofluid_physiology(clamped_old);
  expect(snap_old.evaluated_age_years == 95.0f, "Over-95 age strictly clamped to 95.0y ceiling");

  // Systemic coupling checks: exercise/heat sweat, crying tears, fatty meal chyle/bile, diarrhea fecal rate
  BioFluidPhysiologyInput in_rest{};
  const auto snap_rest = evaluate_biofluid_physiology(f23, in_rest);

  BioFluidPhysiologyInput in_stress{};
  in_stress.exertion_01 = 0.90f;
  in_stress.ambient_temp_c = 36.0f;
  in_stress.hydration_01 = 0.80f;
  in_stress.crying_intensity_01 = 0.85f;
  in_stress.rhinitis_severity_01 = 0.75f;
  in_stress.meal_postprandial_01 = 0.90f;
  in_stress.meal_fat_01 = 0.80f;
  in_stress.diarrhea_severity_01 = 0.95f;
  in_stress.bladder_fill_01 = 0.85f;
  const auto snap_active = evaluate_biofluid_physiology(f23, in_stress);

  std::printf("[biofluid_test] Physiology F23 rest->active: sweat=%.2f->%.2f, tear=%.4f->%.4f, chyle=%.2f->%.2f, fecal=%.3f->%.3f mL/min\n",
              snap_rest.eccrine_sweat_rate_ml_min, snap_active.eccrine_sweat_rate_ml_min,
              snap_rest.tear_film_rate_ml_min, snap_active.tear_film_rate_ml_min,
              snap_rest.chyle_flow_rate_ml_min, snap_active.chyle_flow_rate_ml_min,
              snap_rest.fecal_water_rate_ml_min, snap_active.fecal_water_rate_ml_min);
  expect(snap_active.eccrine_sweat_rate_ml_min > snap_rest.eccrine_sweat_rate_ml_min * 10.0f,
         "Exertion + heat increases eccrine sweat rate >10x");
  expect(snap_active.tear_film_rate_ml_min > snap_rest.tear_film_rate_ml_min * 20.0f,
         "Crying intensity elevates lacrimal tear film secretion >20x");
  expect(snap_active.chyle_flow_rate_ml_min > snap_rest.chyle_flow_rate_ml_min * 2.0f &&
             snap_active.state_mod.chyle_opacity_01 > 0.70f,
         "Postprandial high-fat meal elevates chyle flow and milky opacity");
  expect(snap_active.fecal_water_rate_ml_min > 1.5f && snap_active.stool_water_output_ml_day >= 2200.0f,
         "Severe diarrhea input drives high fecal water flux in BioFluidPhysiologySnapshot");
  expect(biofluid_cavity_volume_ml(snap_active, BioFluidKind::Urine) >
             biofluid_cavity_volume_ml(snap_rest, BioFluidKind::Urine) * 2.0f,
         "Higher bladder_fill_01 increases bladder urine cavity volume");

  // Dehydration raises urine osmolarity and lowers urine production rate
  BioFluidPhysiologyInput in_dehyd{};
  in_dehyd.hydration_01 = 0.05f;
  BioFluidPhysiologyInput in_water{};
  in_water.hydration_01 = 0.98f;
  const auto snap_dehyd = evaluate_biofluid_physiology(f23, in_dehyd);
  const auto snap_water = evaluate_biofluid_physiology(f23, in_water);
  expect(snap_dehyd.urine_osmolarity_mosm_kg > 900.0f && snap_water.urine_osmolarity_mosm_kg < 200.0f,
         "Dehydration concentrates urine (>900 mOsm/kg) vs water load (<200 mOsm/kg)");
  expect(snap_water.urine_production_rate_ml_min > snap_dehyd.urine_production_rate_ml_min * 3.0f,
         "Water loading markedly increases renal diuresis rate");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // 7. FULL-Edition Sustained Female Autonomic Arousal Transudate, Accumulation & Menopause Modulation
  BioFluidPhysiologyInput in_ar0{};
  in_ar0.arousal_intensity_01 = 0.95f;
  in_ar0.arousal_duration_s = 0.0f;
  in_ar0.hydration_01 = 0.80f;
  in_ar0.ovulatory_phase_01 = 0.90f;

  BioFluidPhysiologyInput in_ar30 = in_ar0;
  in_ar30.arousal_duration_s = 30.0f;

  BioFluidPhysiologyInput in_ar300 = in_ar0;
  in_ar300.arousal_duration_s = 300.0f;

  BioFluidPhysiologyInput in_ar1200 = in_ar0;
  in_ar1200.arousal_duration_s = 1200.0f;

  const auto ar_0 = evaluate_biofluid_physiology(f23, in_ar0);
  const auto ar_30 = evaluate_biofluid_physiology(f23, in_ar30);
  const auto ar_300 = evaluate_biofluid_physiology(f23, in_ar300);
  const auto ar_1200 = evaluate_biofluid_physiology(f23, in_ar1200);

  BodyGenome f70 = f23;
  f70.age_years = 70.0;
  const auto ar_f70_300 = evaluate_biofluid_physiology(f70, in_ar300);

  std::printf("[biofluid_test] FULL Arousal F23: t=0s(rate=%.3f, vol=%.2f mL) -> t=30s(rate=%.2f, vol=%.2f) -> t=300s(rate=%.2f, vol=%.2f, spin=%.3f m, mu0=%.3f) -> t=1200s(vol=%.2f mL)\n",
              ar_0.vestibular_lubrication_rate_ml_min, ar_0.vestibular_fluid_volume_ml,
              ar_30.vestibular_lubrication_rate_ml_min, ar_30.vestibular_fluid_volume_ml,
              ar_300.vestibular_lubrication_rate_ml_min, ar_300.vestibular_fluid_volume_ml,
              ar_300.vestibular_spinnbarkeit_m, ar_300.vestibular_viscosity_pa_s,
              ar_1200.vestibular_fluid_volume_ml);
  std::printf("[biofluid_test] FULL Arousal F70 (postmenopausal): t=300s(E2=%.2f, cong=%.2f, rate=%.2f mL/min, vol=%.2f mL, spin=%.3f m, mu0=%.3f)\n",
              ar_f70_300.estrogen_status_01, ar_f70_300.pelvic_vasocongestion_01,
              ar_f70_300.vestibular_lubrication_rate_ml_min, ar_f70_300.vestibular_fluid_volume_ml,
              ar_f70_300.vestibular_spinnbarkeit_m, ar_f70_300.vestibular_viscosity_pa_s);

  expect(!ar_300.is_postmenopausal && ar_f70_300.is_postmenopausal,
         "F23 is premenopausal and F70 is postmenopausal");
  expect(ar_0.vestibular_lubrication_rate_ml_min >= 0.050f && ar_0.vestibular_lubrication_rate_ml_min <= 0.10f,
         "F23 unaroused/t=0 basal vestibular lubrication rate in [0.05, 0.10] mL/min");
  expect(ar_30.pelvic_vasocongestion_01 > ar_0.pelvic_vasocongestion_01 + 0.35f &&
             ar_300.pelvic_vasocongestion_01 > ar_30.pelvic_vasocongestion_01,
         "Pelvic vascular congestion ramps monotonically over arousal_duration_s");
  expect(ar_300.vestibular_lubrication_rate_ml_min >= 1.8f && ar_300.vestibular_lubrication_rate_ml_min <= 3.5f,
         "F23 sustained arousal lubrication rate in clinical [1.8, 3.5] mL/min range");
  expect(ar_300.vaginal_transudate_rate_ml_min > ar_300.bartholin_skene_rate_ml_min,
         "Vaginal plasma transudate is the dominant component of peak lubrication");
  expect(ar_0.vestibular_fluid_volume_ml < ar_30.vestibular_fluid_volume_ml &&
             ar_30.vestibular_fluid_volume_ml < ar_300.vestibular_fluid_volume_ml &&
             ar_300.vestibular_fluid_volume_ml < ar_1200.vestibular_fluid_volume_ml &&
             ar_1200.vestibular_fluid_volume_ml <= 18.0f && ar_1200.vestibular_fluid_volume_ml >= 10.0f,
         "Cumulative arousal fluid volume increases monotonically over duration within [0, 18] mL");

  // Menopause age modulation checks (F23 vs F70)
  expect(ar_f70_300.estrogen_status_01 < 0.25f && ar_300.estrogen_status_01 > 0.80f,
         "Postmenopausal estrogen status drops sharply relative to 23y baseline");
  expect(ar_f70_300.vestibular_lubrication_rate_ml_min < ar_300.vestibular_lubrication_rate_ml_min * 0.40f,
         "Postmenopausal hypoestrogenemia markedly lowers peak lubrication rate");
  expect(ar_f70_300.vestibular_fluid_volume_ml < ar_300.vestibular_fluid_volume_ml * 0.45f,
         "Postmenopausal cumulative fluid volume markedly lower than premenopausal");
  expect(ar_f70_300.vestibular_viscosity_pa_s > ar_300.vestibular_viscosity_pa_s * 1.8f,
         "Postmenopausal vestibular fluid has higher zero-shear viscosity");
  expect(ar_f70_300.vestibular_spinnbarkeit_m < ar_300.vestibular_spinnbarkeit_m * 0.65f,
         "Postmenopausal vestibular fluid has shorter mucin spinnbarkeit");

  // Ovulatory cervical mucus spinnbarkeit peak vs luteal phase
  BioFluidStateMod cm_ovul{}, cm_lut{};
  cm_ovul.menstrual_phase_01 = 0.50f;
  cm_ovul.estrogen_status_01 = 1.0f;
  cm_lut.menstrual_phase_01 = 0.90f;
  cm_lut.estrogen_status_01 = 0.70f;
  const auto mat_cm_ovul = evaluate_biofluid_material(BioFluidKind::CervicalMucus, cm_ovul);
  const auto mat_cm_lut = evaluate_biofluid_material(BioFluidKind::CervicalMucus, cm_lut);
  expect(mat_cm_ovul.spinnbarkeit_m >= 0.08f && mat_cm_ovul.spinnbarkeit_m <= 0.145f,
         "Ovulatory cervical mucus spinnbarkeit reaches clinical 8-14 cm peak");
  expect(mat_cm_ovul.spinnbarkeit_m > mat_cm_lut.spinnbarkeit_m * 2.5f &&
             mat_cm_ovul.zero_shear_viscosity_pa_s < mat_cm_lut.zero_shear_viscosity_pa_s * 0.35f,
         "Ovulatory cervical mucus is far stretchier and thinner than luteal mucus");

  // Male adult reproductive isolation check
  BodyGenome m28{};
  m28.sex = BiologicalSex::Male;
  m28.age_years = 28.0;
  m28.height_m = 1.79;
  const auto snap_m28 = evaluate_biofluid_physiology(m28, in_ar300);
  expect(snap_m28.vestibular_lubrication_rate_ml_min == 0.0f && snap_m28.menstrual_flow_rate_ml_min == 0.0f,
         "Male physiology outputs zero female-only secretions");
  expect(snap_m28.pre_ejaculate_rate_ml_min > 0.05f && snap_m28.seminal_reserve_volume_ml >= 2.5f,
         "Male sustained arousal activates pre-ejaculate secretion and physiological seminal reserve");
#endif

  if (g_failures == 0) {
    std::printf("[PASS] biofluid_catalog_test passed (0 failures)!\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] biofluid_catalog_test failed with %d error(s)\n", g_failures);
  return 1;
}
