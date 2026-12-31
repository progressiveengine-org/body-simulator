// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone Unit Test: Unified BioFluid Optical BRDF/BSDF & Wet-Skin Clearcoat Evaluator.
 *
 * Verifies:
 *   1. Exact Fresnel bounds (F(1.0, 1.333) ~ 0.0204, F(0.0, 1.333) == 1.0, TIR > critical angle)
 *      and strict energy conservation (R + T + S <= 1.0001) across all angles and all fluid kinds.
 *   2. Beer-Lambert spectral monotonicity & clinical optical shifts:
 *      - Urine darkens monotonically and shifts amber from 100 mOsm/kg (0.0) to 1200 mOsm/kg (1.0),
 *      - Oxygenated arterial blood (1.0) exhibits significantly higher R/G ratio than venous (0.0),
 *      - Fasting lymph (0.0) transmits cleanly while milky postprandial chyle (1.0) scatters strongly,
 *      - Nasal mucus transitions clear watery (0.0) -> turbid yellow-green mucopurulent (1.0),
 *      - GI content transitions watery pale-brown Bristol 7 (0.0) -> dense dark Bristol 1-4 (1.0),
 *      - FULL edition: VestibularLubrication transmits > 90% at 2 mm while blood absorbs strongly,
 *        CervicalMucus has egg-white IOR 1.348, SeminalFluid has g_hg = 0.72, MenstrualFluid deep crimson.
 *   3. Wet-skin optical coupling lowers roughness, boosts clearcoat (>= coverage * 0.96), and
 *      physically darkens porous skin (blood tints crimson; clear fluids preserve skin hue!).
 *   4. Zero NaNs/Infs under adversarial inputs (NaN, Inf, negative path length, zero vectors).
 *   5. GLSL ES 3.20 snippet exports all required helper symbols with pure ASCII bytes.
 */
#include "render/biofluid_optics.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const char* msg) {
  if (cond) {
    ++g_pass;
  } else {
    std::fprintf(stderr, "[biofluid_optics_test] FAIL: %s\n", msg);
    ++g_fail;
  }
}

bool is_finite_rgb(const std::array<float, 3>& c) {
  return std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]);
}

float luma_rgb(const std::array<float, 3>& c) {
  return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

void test_fresnel_and_energy_conservation() {
  using namespace bs::render;

  // Exact Fresnel bounds at air -> water (IOR 1.333)
  const float f_normal = evaluate_biofluid_fresnel(1.0f, 1.333f);
  const float f_grazing = evaluate_biofluid_fresnel(0.0f, 1.333f);
  const float f_expected_normal = ((1.333f - 1.0f) / (1.333f + 1.0f)) *
                                  ((1.333f - 1.0f) / (1.333f + 1.0f));
  check(std::fabs(f_normal - f_expected_normal) < 1e-5f,
        "F(1.0, 1.333) matches analytical normal reflectance ~0.02037");
  check(f_normal > 0.0195f && f_normal < 0.0215f,
        "F(1.0, 1.333) lies tightly near 0.020");
  check(std::fabs(f_grazing - 1.0f) < 1e-6f,
        "F(0.0, 1.333) equals 1.0 exactly at grazing incidence");

  // Monotonicity with incident angle and IOR
  float prev_f = f_normal;
  for (int i = 1; i <= 20; ++i) {
    const float cos_i = 1.0f - static_cast<float>(i) / 20.0f;
    const float f_cur = evaluate_biofluid_fresnel(cos_i, 1.333f);
    check(f_cur >= prev_f - 1e-6f, "Fresnel increases monotonically toward grazing angle");
    prev_f = f_cur;
  }
  check(evaluate_biofluid_fresnel(1.0f, 1.390f) > f_normal,
        "Higher IOR (blood 1.39) reflects more at normal incidence than water (1.333)");
  check(evaluate_biofluid_fresnel(1.0f, 1.0f) == 0.0f,
        "Matched media (IOR 1.0) produces zero Fresnel reflection");

  // Total internal reflection when exiting water (1.333) -> air (1.0) past critical angle (~48.6 deg)
  const float f_tir = evaluate_biofluid_fresnel_interface(0.30f, 1.333f, 1.0f);
  check(std::fabs(f_tir - 1.0f) < 1e-6f,
        "Exiting water past critical angle triggers exact TIR (F == 1.0)");

  // Energy conservation (R + T + S <= 1.0001) across ALL fluid kinds, clinical mods, angles & path lengths
  const BioFluidOpticalKind* kinds = nullptr;
  const size_t kind_count = biofluid_optical_kind_list(kinds);
  check(kind_count >= 17u, "Active fluid kind list contains all baseline biological fluids");

  float max_energy_seen = 0.0f;
  bool all_finite = true;
  bool all_conserved = true;
  bool all_nonneg = true;

  const float mods[] = {0.0f, 0.5f, 1.0f};
  const float paths[] = {-1.0f, 0.0f, 0.0005f, 0.002f, 0.010f};
  for (size_t k = 0u; k < kind_count; ++k) {
    for (float mod : mods) {
      const auto params = make_biofluid_optical_params(kinds[k], mod);
      if (params.ior < 1.33f || params.ior > 1.45f ||
          params.roughness < 0.005f || params.roughness > 0.30f ||
          !is_finite_rgb(params.sigma_a_rgb) || !is_finite_rgb(params.sigma_s_rgb)) {
        all_finite = false;
      }
      for (float path_m : paths) {
        for (int a = 0; a <= 18; ++a) {
          const float theta = (static_cast<float>(a) / 18.0f) * 1.5707963f;
          const float s = std::sin(theta);
          const float c = std::cos(theta);
          BioFluidBsdfInput in{};
          in.normal = {0.0f, 1.0f, 0.0f};
          in.view_dir = {s, c, 0.0f};
          in.light_dir = {-s * 0.5f, std::sqrt(std::max(0.0f, 1.0f - 0.25f * s * s)), 0.0f};
          in.env_reflect_radiance = {1.0f, 1.0f, 1.0f};
          in.background_radiance = {1.0f, 1.0f, 1.0f};
          in.light_radiance = {1.0f, 1.0f, 1.0f};
          in.path_length_m = path_m;

          const auto ev = evaluate_biofluid_surface_bsdf(params, in);
          if (!std::isfinite(ev.fresnel_r) || !std::isfinite(ev.ggx_brdf_scalar) ||
              !std::isfinite(ev.hg_phase) || !is_finite_rgb(ev.total_radiance) ||
              !is_finite_rgb(ev.total_energy_rgb)) {
            all_finite = false;
          }
          for (size_t ch = 0u; ch < 3u; ++ch) {
            if (ev.specular_reflectance[ch] < -1e-6f || ev.transmitted_rgb[ch] < -1e-6f ||
                ev.mie_scatter_rgb[ch] < -1e-6f || ev.total_energy_rgb[ch] < -1e-6f) {
              all_nonneg = false;
            }
            if (ev.total_energy_rgb[ch] > max_energy_seen) {
              max_energy_seen = ev.total_energy_rgb[ch];
            }
            if (ev.total_energy_rgb[ch] > 1.0001f || ev.total_radiance[ch] > 1.0001f) {
              all_conserved = false;
            }
          }
        }
      }
    }
  }

  check(all_finite, "All fluid BSDF evaluations across all angles/mods/paths are finite");
  check(all_nonneg, "All fluid BSDF radiance and energy components are non-negative");
  check(all_conserved, "Energy conservation R + T + S <= 1.0001 holds for all fluids & angles");
  std::printf("[biofluid_optics_test] Fresnel F(1.0,1.333)=%.5f F(0.0,1.333)=%.5f max_energy=%.6f\n",
              static_cast<double>(f_normal),
              static_cast<double>(f_grazing),
              static_cast<double>(max_energy_seen));
}

void test_beer_lambert_and_clinical_optics() {
  using namespace bs::render;

  // 1. Urine spectral monotonicity & amber shift across 100 -> 1200 mOsm/kg (at 10 mm cuvette)
  const float path_10mm = 0.010f;
  std::array<float, 3> prev_t{2.0f, 2.0f, 2.0f};
  float prev_rb_ratio = 0.0f;
  for (int i = 0; i <= 10; ++i) {
    const float mod = static_cast<float>(i) / 10.0f;
    const auto u = make_biofluid_optical_params(BioFluidOpticalKind::Urine, mod);
    const auto t = evaluate_beer_lambert_transmittance(u, path_10mm);
    check(t[0] < prev_t[0] && t[1] < prev_t[1] && t[2] < prev_t[2],
          "Urine Beer-Lambert transmittance darkens monotonically with concentration");
    const float rb = t[0] / std::max(1e-6f, t[2]);
    check(rb > prev_rb_ratio,
          "Urine red/blue ratio rises monotonically (pale straw -> concentrated amber)");
    prev_t = t;
    prev_rb_ratio = rb;
  }
  const auto u_dilute = evaluate_beer_lambert_transmittance(
      make_biofluid_optical_params(BioFluidOpticalKind::Urine, 0.0f), path_10mm);
  const auto u_conc = evaluate_beer_lambert_transmittance(
      make_biofluid_optical_params(BioFluidOpticalKind::Urine, 1.0f), path_10mm);
  check(u_dilute[0] > 0.95f && u_dilute[2] > 0.75f, "Dilute urine is crystal-clear pale straw at 10 mm");
  check(u_conc[0] > 0.70f && u_conc[1] < 0.45f && u_conc[2] < 0.05f,
        "Concentrated urine transmits rich amber (high R, medium G, near-zero B) at 10 mm");

  // 2. Arterial oxygenated vs venous deoxygenated blood R/G ratio & strong bulk absorption
  const auto b_venous = make_biofluid_optical_params(BioFluidOpticalKind::Blood, 0.0f);
  const auto b_arterial = make_biofluid_optical_params(BioFluidOpticalKind::Blood, 1.0f);
  const auto t_ven_thin = evaluate_beer_lambert_transmittance(b_venous, 0.0005f);
  const auto t_art_thin = evaluate_beer_lambert_transmittance(b_arterial, 0.0005f);
  const float rg_ven_trans = t_ven_thin[0] / std::max(1e-8f, t_ven_thin[1]);
  const float rg_art_trans = t_art_thin[0] / std::max(1e-8f, t_art_thin[1]);
  check(rg_art_trans > rg_ven_trans * 3.0f,
        "Oxygenated arterial blood has >3x higher Beer-Lambert R/G ratio than dark venous blood");

  BioFluidBsdfInput blood_in{};
  blood_in.view_dir = {0.0f, 1.0f, 0.0f};
  blood_in.light_dir = {0.25f, 0.9682f, 0.0f};
  blood_in.path_length_m = 0.002f;
  const auto ev_ven = evaluate_biofluid_surface_bsdf(b_venous, blood_in);
  const auto ev_art = evaluate_biofluid_surface_bsdf(b_arterial, blood_in);
  const float rg_ven_scat = ev_ven.mie_scatter_rgb[0] / std::max(1e-6f, ev_ven.mie_scatter_rgb[1]);
  const float rg_art_scat = ev_art.mie_scatter_rgb[0] / std::max(1e-6f, ev_art.mie_scatter_rgb[1]);
  check(rg_art_scat > rg_ven_scat * 2.5f && ev_art.mie_scatter_rgb[0] > ev_ven.mie_scatter_rgb[0] * 3.0f,
        "Arterial blood scatters brighter vivid crimson with higher R/G than burgundy venous blood");
  const auto t_blood_2mm = evaluate_beer_lambert_transmittance(b_arterial, 0.002f);
  check(t_blood_2mm[0] < 0.15f && t_blood_2mm[1] < 0.001f && t_blood_2mm[2] < 0.001f,
        "Blood absorbs strongly across 2 mm path length");

  // 3. Fasting lymph (clear) vs postprandial chyle (opaque milky-white Mie scattering)
  const auto lymph = make_biofluid_optical_params(BioFluidOpticalKind::LymphChyle, 0.0f);
  const auto chyle = make_biofluid_optical_params(BioFluidOpticalKind::LymphChyle, 1.0f);
  const auto t_lymph = evaluate_beer_lambert_transmittance(lymph, 0.002f);
  const auto t_chyle = evaluate_beer_lambert_transmittance(chyle, 0.002f);
  check(t_lymph[0] > 0.95f && t_lymph[1] > 0.95f && t_lymph[2] > 0.92f,
        "Fasting lymph transmits cleanly (>92%) across 2 mm");
  check(t_chyle[0] < 0.05f && t_chyle[1] < 0.05f && t_chyle[2] < 0.05f,
        "Milky postprandial chyle extinguishes ballistic rays (<5%) across 2 mm");
  const auto ev_lymph = evaluate_biofluid_surface_bsdf(lymph, blood_in);
  const auto ev_chyle = evaluate_biofluid_surface_bsdf(chyle, blood_in);
  check(luma_rgb(ev_chyle.mie_scatter_rgb) > 0.55f &&
            luma_rgb(ev_chyle.mie_scatter_rgb) > luma_rgb(ev_lymph.mie_scatter_rgb) * 15.0f,
        "Milky chyle exhibits strong bright-white Mie scattering vs clear fasting lymph");

  // 4. Nasal mucus clear rhinorrhea -> yellow-green mucopurulent
  const auto muc_clear = make_biofluid_optical_params(BioFluidOpticalKind::NasalMucus, 0.0f);
  const auto muc_purul = make_biofluid_optical_params(BioFluidOpticalKind::NasalMucus, 1.0f);
  const auto t_muc_clear = evaluate_beer_lambert_transmittance(muc_clear, 0.002f);
  const auto t_muc_purul = evaluate_beer_lambert_transmittance(muc_purul, 0.002f);
  check(t_muc_clear[0] > 0.95f && t_muc_clear[2] > 0.95f,
        "Clear watery rhinorrhea transmits >95% at 2 mm");
  check(t_muc_purul[0] < 0.35f && muc_purul.turbidity_01 > 0.70f &&
            muc_purul.scatter_tint_rgb[1] > muc_purul.scatter_tint_rgb[2] * 2.0f,
        "Mucopurulent nasal mucus is turbid with yellow-green scatter tint");

  // 5. GI Content Bristol 7 watery -> Bristol 1-4 dense dark brown slurry
  const auto gi_b7 = make_biofluid_optical_params(BioFluidOpticalKind::GiContent, 0.0f);
  const auto gi_b1 = make_biofluid_optical_params(BioFluidOpticalKind::GiContent, 1.0f);
  check(gi_b1.roughness > 0.16f && gi_b1.roughness > gi_b7.roughness * 3.0f &&
            gi_b1.ior > 1.40f && gi_b1.sigma_a_rgb[0] > gi_b7.sigma_a_rgb[0] * 5.0f,
        "GI content transitions from watery Bristol 7 to rough dense dark Bristol 1-4 slurry");

  // 6. FULL-edition reproductive fluid optical invariants
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const auto lub = make_biofluid_optical_params(BioFluidOpticalKind::VestibularLubrication, 0.0f);
  const auto t_lub_2mm = evaluate_beer_lambert_transmittance(lub, 0.002f);
  check(std::fabs(lub.ior - 1.342f) < 1e-4f && std::fabs(lub.roughness - 0.012f) < 1e-4f,
        "VestibularLubrication has silky IOR 1.342 and roughness 0.012");
  check(t_lub_2mm[0] > 0.90f && t_lub_2mm[1] > 0.90f && t_lub_2mm[2] > 0.90f,
        "Clear VestibularLubrication transmits >90% through 2 mm across RGB");

  const auto cerv = make_biofluid_optical_params(BioFluidOpticalKind::CervicalMucus, 0.0f);
  const auto pre_ej = make_biofluid_optical_params(BioFluidOpticalKind::PreEjaculate, 0.0f);
  const auto sem = make_biofluid_optical_params(BioFluidOpticalKind::SeminalFluid, 0.0f);
  const auto mens = make_biofluid_optical_params(BioFluidOpticalKind::MenstrualFluid, 1.0f);
  check(std::fabs(cerv.ior - 1.348f) < 1e-4f, "CervicalMucus egg-white has IOR 1.348");
  check(evaluate_beer_lambert_transmittance(pre_ej, 0.002f)[2] > 0.90f,
        "PreEjaculate transmits >90% cleanly through 2 mm");
  check(std::fabs(sem.g_hg - 0.72f) < 1e-4f && sem.sigma_s_rgb[1] > 500.0f,
        "SeminalFluid has opalescent pearl-white Mie scattering with g_hg = 0.72");
  check(mens.sigma_a_rgb[1] > 5000.0f && mens.scatter_tint_rgb[0] > mens.scatter_tint_rgb[1] * 15.0f,
        "MenstrualFluid exhibits deep crimson-burgundy blood+mucin absorption & scatter");
  std::printf("[biofluid_optics_test] FULL-edition T_lub(2mm)=(%.4f,%.4f,%.4f) sem_g=%.2f\n",
              static_cast<double>(t_lub_2mm[0]),
              static_cast<double>(t_lub_2mm[1]),
              static_cast<double>(t_lub_2mm[2]),
              static_cast<double>(sem.g_hg));
#endif

  std::printf("[biofluid_optics_test] Blood R/G trans: art=%.1f vs ven=%.1f | Chyle scat=%.3f vs Lymph=%.4f\n",
              static_cast<double>(rg_art_trans),
              static_cast<double>(rg_ven_trans),
              static_cast<double>(luma_rgb(ev_chyle.mie_scatter_rgb)),
              static_cast<double>(luma_rgb(ev_lymph.mie_scatter_rgb)));
}

void test_wet_skin_optical_coupling() {
  using namespace bs::render;

  WetSkinMaterialState dry{};
  dry.albedo_linear = {0.60f, 0.42f, 0.34f};
  dry.roughness = 0.44f;
  dry.clearcoat_weight = 0.05f;
  dry.clearcoat_roughness = 0.26f;
  dry.ior = 1.40f;
  dry.subsurface_weight = 1.0f;

  // Zero coverage must be exact identity
  const auto water = make_biofluid_optical_params(BioFluidOpticalKind::Water, 0.0f);
  const auto wet_zero = apply_wet_film_to_skin_material(dry, water, 0.0f);
  check(wet_zero.roughness == dry.roughness &&
            wet_zero.clearcoat_weight == dry.clearcoat_weight &&
            wet_zero.albedo_linear[0] == dry.albedo_linear[0],
        "Zero wet-film coverage leaves dry skin material unchanged");

  // Clear water film darkens porous skin within physical [0.72..0.88], drops roughness, boosts clearcoat, preserves hue
  const auto wet_water = apply_wet_film_to_skin_material(dry, water, 0.85f, -1.0f, 0.80f);
  const float water_dark_ratio = luma_rgb(wet_water.albedo_linear) / luma_rgb(dry.albedo_linear);
  check(water_dark_ratio >= 0.72f && water_dark_ratio <= 0.92f,
        "Clear water film darkens porous skin physically via internal-reflection trapping");
  check(wet_water.roughness < dry.roughness * 0.35f,
        "Clear water film sharply lowers skin roughness");
  check(wet_water.clearcoat_weight >= 0.85f * 0.96f - 1e-5f,
        "Clear water film boosts dielectric clearcoat to >= coverage * 0.96");
  check(wet_water.clearcoat_roughness < 0.06f,
        "Clear water film produces glass-like low clearcoat roughness");

  const float dry_rg = dry.albedo_linear[0] / dry.albedo_linear[1];
  const float dry_rb = dry.albedo_linear[0] / dry.albedo_linear[2];
  const float water_rg = wet_water.albedo_linear[0] / wet_water.albedo_linear[1];
  const float water_rb = wet_water.albedo_linear[0] / wet_water.albedo_linear[2];
  check(std::fabs(water_rg - dry_rg) < 0.03f && std::fabs(water_rb - dry_rb) < 0.04f,
        "Clear water preserves underlying skin chromatic hue");

  // Blood coating skin tints strongly crimson while adding wet gloss
  const auto blood_art = make_biofluid_optical_params(BioFluidOpticalKind::Blood, 1.0f);
  const auto wet_blood = apply_wet_film_to_skin_material(dry, blood_art, 0.90f, 0.35f, 0.75f);
  const float blood_rg = wet_blood.albedo_linear[0] / std::max(1e-5f, wet_blood.albedo_linear[1]);
  check(blood_rg > dry_rg * 4.0f && wet_blood.albedo_linear[0] > 0.25f &&
            wet_blood.albedo_linear[1] < 0.10f,
        "Blood coating shifts skin albedo strongly crimson-red");
  check(wet_blood.clearcoat_weight >= 0.90f * 0.96f - 1e-5f &&
            wet_blood.roughness < dry.roughness * 0.30f,
        "Blood coating boosts glossy clearcoat and lowers roughness");
  check(wet_blood.subsurface_weight < 0.40f,
        "Opaque blood coating attenuates dermal SSS visibility beneath");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Clear lubrication preserves skin hue while adding liquid glass-like sheen
  const auto lub = make_biofluid_optical_params(BioFluidOpticalKind::VestibularLubrication, 0.0f);
  const auto wet_lub = apply_wet_film_to_skin_material(dry, lub, 0.90f, -1.0f, 0.75f);
  const float lub_rg = wet_lub.albedo_linear[0] / std::max(1e-5f, wet_lub.albedo_linear[1]);
  const float lub_rb = wet_lub.albedo_linear[0] / std::max(1e-5f, wet_lub.albedo_linear[2]);
  const float lub_dark = luma_rgb(wet_lub.albedo_linear) / luma_rgb(dry.albedo_linear);
  check(lub_dark >= 0.72f && lub_dark <= 0.92f,
        "Clear lubrication darkens porous skin within physical Lekner-Dorf bounds");
  check(std::fabs(lub_rg - dry_rg) < 0.04f && std::fabs(lub_rb - dry_rb) < 0.05f,
        "Clear lubrication preserves underlying skin hue");
  check(wet_lub.clearcoat_weight >= 0.90f * 0.96f - 1e-5f &&
            wet_lub.clearcoat_roughness < 0.05f && wet_lub.roughness < 0.08f,
        "Clear lubrication adds liquid glass-like sheen (high clearcoat, razor-low roughness)");
#endif
}

void test_nan_safety_and_glsl_snippet() {
  using namespace bs::render;

  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  const float inf_v = std::numeric_limits<float>::infinity();

  check(std::isfinite(evaluate_biofluid_fresnel(nan_v, 1.333f)), "Fresnel handles NaN cos_theta");
  check(std::isfinite(evaluate_biofluid_fresnel(0.5f, nan_v)), "Fresnel handles NaN IOR");
  check(std::isfinite(evaluate_biofluid_fresnel(-0.5f, inf_v)), "Fresnel handles negative cos & Inf IOR");
  check(std::isfinite(evaluate_henyey_greenstein_phase(nan_v, 1.5f)), "HG phase handles NaN & g > 1");

  const auto p_nan = make_biofluid_optical_params(BioFluidOpticalKind::Urine, nan_v);
  const auto t_neg = evaluate_beer_lambert_transmittance(p_nan, -10.0f);
  const auto t_inf = evaluate_beer_lambert_transmittance(p_nan, inf_v);
  check(is_finite_rgb(t_neg) && t_neg[0] == 1.0f, "Beer-Lambert clamps negative path to T=1");
  check(is_finite_rgb(t_inf), "Beer-Lambert handles Inf path length without NaN");

  BioFluidBsdfInput bad_in{};
  bad_in.normal = {0.0f, 0.0f, 0.0f};
  bad_in.view_dir = {nan_v, nan_v, nan_v};
  bad_in.light_dir = {0.0f, 0.0f, 0.0f};
  bad_in.env_reflect_radiance = {nan_v, -5.0f, 1.0f};
  bad_in.path_length_m = nan_v;
  const auto bad_ev = evaluate_biofluid_surface_bsdf(p_nan, bad_in);
  check(std::isfinite(bad_ev.fresnel_r) && is_finite_rgb(bad_ev.total_radiance) &&
            is_finite_rgb(bad_ev.total_energy_rgb),
        "Surface BSDF produces zero NaNs on zero/NaN inputs");

  WetSkinMaterialState bad_skin{};
  bad_skin.albedo_linear = {nan_v, -1.0f, 2.0f};
  bad_skin.roughness = nan_v;
  const auto safe_skin = apply_wet_film_to_skin_material(bad_skin, p_nan, 0.8f, nan_v, nan_v);
  check(is_finite_rgb(safe_skin.albedo_linear) && std::isfinite(safe_skin.roughness) &&
            std::isfinite(safe_skin.clearcoat_weight),
        "Wet-skin coupling produces zero NaNs on adversarial inputs");

  const char* glsl = biofluid_glsl_eval_snippet();
  check(glsl != nullptr && std::strlen(glsl) > 500u, "GLSL ES 3.20 snippet is non-empty");
  const std::string_view sv(glsl ? glsl : "");
  check(sv.find("evalBioFluidFresnel") != std::string_view::npos,
        "GLSL snippet defines evalBioFluidFresnel");
  check(sv.find("evalBioFluidTransmittance") != std::string_view::npos,
        "GLSL snippet defines evalBioFluidTransmittance");
  check(sv.find("applyWetFilmToSkin") != std::string_view::npos,
        "GLSL snippet defines applyWetFilmToSkin");
  check(sv.find("evalBioFluidSurfaceBsdf") != std::string_view::npos,
        "GLSL snippet defines evalBioFluidSurfaceBsdf");

  bool glsl_ascii = true;
  for (unsigned char ch : sv) {
    if (ch >= 128u) {
      glsl_ascii = false;
      break;
    }
  }
  check(glsl_ascii, "GLSL snippet is 100% pure ASCII");
}

}  // namespace

int main() {
  test_fresnel_and_energy_conservation();
  test_beer_lambert_and_clinical_optics();
  test_wet_skin_optical_coupling();
  test_nan_safety_and_glsl_snippet();

  std::printf("[biofluid_optics_test] Edition=%s | Passed=%d Failed=%d\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              "FULL",
#else
              "CENSORED",
#endif
              g_pass,
              g_fail);
  return (g_fail == 0) ? 0 : 1;
}
