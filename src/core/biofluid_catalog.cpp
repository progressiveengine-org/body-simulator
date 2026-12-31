// SPDX-License-Identifier: AGPL-3.0-only
#include "core/biofluid_catalog.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace bs {

namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  if (!std::isfinite(v)) return lo;
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return clampf(v, 0.0f, 1.0f);
}

inline float lerpf(float a, float b, float t) noexcept {
  return a + (b - a) * clamp01(t);
}

inline std::array<float, 3> lerp_rgb(
    const std::array<float, 3>& a,
    const std::array<float, 3>& b,
    float t) noexcept {
  const float u = clamp01(t);
  return {
      a[0] + (b[0] - a[0]) * u,
      a[1] + (b[1] - a[1]) * u,
      a[2] + (b[2] - a[2]) * u,
  };
}

inline std::string normalize_slug(std::string_view sv) {
  size_t b = 0u;
  size_t e = sv.size();
  while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
  while (e > b && (sv[e - 1u] == ' ' || sv[e - 1u] == '\t' || sv[e - 1u] == '\r' || sv[e - 1u] == '\n')) --e;
  std::string out;
  out.reserve(e - b);
  for (size_t i = b; i < e; ++i) {
    char c = sv[i];
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    } else if (c == '-' || c == ' ') {
      c = '_';
    }
    out.push_back(c);
  }
  return out;
}

inline BioFluidMaterialProps make_water_props() noexcept {
  BioFluidMaterialProps m{};
  m.kind = BioFluidKind::Water;
  m.density_kg_m3 = 998.0f;
  m.zero_shear_viscosity_pa_s = 0.00089f;
  m.inf_shear_viscosity_pa_s = 0.00089f;
  m.carreau_relaxation_s = 0.0f;
  m.power_law_index_n = 1.0f;
  m.yasuda_exponent_a = 2.0f;
  m.surface_tension_n_m = 0.0720f;
  m.skin_contact_angle_deg = 72.0f;
  m.adhesion_01 = 0.24f;
  m.cohesion_01 = 0.50f;
  m.spinnbarkeit_m = 0.003f;
  m.elastic_modulus_pa = 0.0f;
  m.evaporation_rate_01 = 0.90f;
  m.ior = 1.333f;
  m.absorption_sigma_a_rgb = {0.45f, 0.06f, 0.02f};
  m.scattering_sigma_s_rgb = {0.002f, 0.003f, 0.005f};
  m.scattering_anisotropy_g = 0.92f;
  m.base_tint_rgb = {0.96f, 0.985f, 1.00f};
  m.pH = 7.00f;
  m.water_fraction_01 = 1.00f;
  m.solid_particulate_01 = 0.00f;
  return m;
}

inline void apply_blood_optics_and_rheology(
    BioFluidMaterialProps& m,
    float eff_spo2_01,
    float hct_01) noexcept {
  const float spo2 = clampf(eff_spo2_01, 0.25f, 1.00f);
  const float hct = clampf(hct_01, 0.15f, 0.68f);

  // Plasma (~1025 kg/m^3) + erythrocyte (~1096 kg/m^3) mixture density
  m.density_kg_m3 = 1025.0f * (1.0f - hct) + 1096.0f * hct;

  // Cho & Kensey (1991) Carreau baseline at Hct = 0.42 scaled by Pries/Baskurt hematocrit curve.
  const float hct_delta = hct - 0.42f;
  const float mu0_scale = std::exp(3.40f * hct_delta);
  const float muinf_scale = std::exp(2.35f * hct_delta);
  // Mild deoxy-Hb erythrocyte rigidity increase (~4% higher viscosity at low SpO2)
  const float deoxy_visc = 1.0f + 0.08f * (1.0f - spo2);
  m.zero_shear_viscosity_pa_s = clampf(0.056f * mu0_scale * deoxy_visc, 0.012f, 0.240f);
  m.inf_shear_viscosity_pa_s = clampf(0.00345f * muinf_scale * deoxy_visc, 0.0016f, 0.012f);
  m.carreau_relaxation_s = clampf(3.313f * (0.75f + 0.60f * hct), 1.5f, 5.5f);
  m.power_law_index_n = clampf(0.3568f + 0.16f * (0.42f - hct), 0.28f, 0.52f);
  m.yasuda_exponent_a = 2.0f;

  m.surface_tension_n_m = 0.058f;
  m.skin_contact_angle_deg = 55.0f + 2.5f * (1.0f - spo2);
  m.adhesion_01 = 0.58f;
  m.cohesion_01 = 0.66f;
  m.spinnbarkeit_m = 0.009f;
  m.elastic_modulus_pa = 0.65f * mu0_scale;
  m.evaporation_rate_01 = 0.48f;
  m.ior = clampf(1.348f + 0.088f * hct, 1.355f, 1.405f);

  // Beer-Lambert hemoglobin absorption (Prahl 1999; Bosschaart 2014):
  // Oxyhemoglobin transmits red (660 nm) far better than deoxyhemoglobin (~6-9x red absorption jump).
  const float hb_conc_scale = hct / 0.42f;
  const float sigma_a_r = (210.0f * spo2 + 1680.0f * (1.0f - spo2)) * hb_conc_scale;
  const float sigma_a_g = (4400.0f * spo2 + 3900.0f * (1.0f - spo2)) * hb_conc_scale;
  const float sigma_a_b = (5600.0f * spo2 + 4900.0f * (1.0f - spo2)) * hb_conc_scale;
  m.absorption_sigma_a_rgb = {sigma_a_r, sigma_a_g, sigma_a_b};

  // RBC Mie scattering (strongly forward-peaked, g ~ 0.975)
  const float rbc_scatter = hb_conc_scale * (1.0f - 0.35f * std::max(0.0f, hct - 0.45f));
  m.scattering_sigma_s_rgb = {1250.0f * rbc_scatter, 1520.0f * rbc_scatter, 1780.0f * rbc_scatter};
  m.scattering_anisotropy_g = 0.975f;

  // Linear RGB tint shifts smoothly from bright scarlet arterial to deep burgundy-maroon venous
  const std::array<float, 3> arterial_tint{0.76f, 0.052f, 0.042f};
  const std::array<float, 3> venous_tint{0.26f, 0.024f, 0.052f};
  const float oxy_t = clamp01((spo2 - 0.55f) / 0.43f);
  m.base_tint_rgb = lerp_rgb(venous_tint, arterial_tint, oxy_t);

  m.pH = clampf(7.32f + 0.085f * spo2, 7.25f, 7.45f);
  m.water_fraction_01 = clampf(0.92f - 0.31f * hct, 0.68f, 0.88f);
  m.solid_particulate_01 = hct;
}

}  // namespace

float evaluate_carreau_viscosity_pa_s(
    const BioFluidMaterialProps& mat,
    float shear_rate_s) noexcept {
  const float mu_inf = std::max(1e-5f, std::isfinite(mat.inf_shear_viscosity_pa_s)
                                           ? mat.inf_shear_viscosity_pa_s
                                           : 0.00089f);
  const float mu_0_raw = std::isfinite(mat.zero_shear_viscosity_pa_s)
                             ? mat.zero_shear_viscosity_pa_s
                             : mu_inf;
  const float mu_0 = std::max(mu_inf, mu_0_raw);
  const float n = clampf(mat.power_law_index_n, 0.05f, 1.0f);
  const float lam = std::max(0.0f, std::isfinite(mat.carreau_relaxation_s)
                                       ? mat.carreau_relaxation_s
                                       : 0.0f);
  const float a = clampf(mat.yasuda_exponent_a, 0.5f, 4.0f);
  const float gd = std::max(0.0f, std::isfinite(shear_rate_s) ? shear_rate_s : 0.0f);

  if (n >= 0.9999f || lam <= 0.0f || mu_0 <= mu_inf + 1e-9f || gd <= 0.0f) {
    return mu_0;
  }

  const float x = lam * gd;
  const float term = 1.0f + std::pow(x, a);
  const float expo = (n - 1.0f) / a;
  const float factor = std::pow(term, expo);
  return mu_inf + (mu_0 - mu_inf) * factor;
}

BioFluidMaterialProps evaluate_biofluid_material(
    BioFluidKind kind,
    const BioFluidStateMod& mod) noexcept {
  const float hyd = clamp01(mod.hydration_01);
  const float dehyd = 1.0f - hyd;
  const float urine_osm = clampf(mod.urine_osmolarity_mosm_kg, 50.0f, 1200.0f);
  const float spo2_in = clampf(mod.blood_spo2_01, 0.35f, 1.00f);
  const float hct_in = clampf(mod.hematocrit_01, 0.15f, 0.68f);
  const float chyle_op = clamp01(mod.chyle_opacity_01);
  const float g_ph = clampf(mod.gastric_ph, 1.2f, 5.5f);
  const float bristol = clampf(mod.bristol_scale_1to7, 1.0f, 7.0f);
  const float purul = clamp01(mod.rhinitis_purulence_01);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const float arousal = clamp01(mod.arousal_01);
  const float m_phase = clamp01(mod.menstrual_phase_01);
  const float estro = clamp01(mod.estrogen_status_01);
#endif

  BioFluidMaterialProps m = make_water_props();
  m.kind = kind;

  switch (kind) {
    case BioFluidKind::Water:
      return m;

    case BioFluidKind::Saliva: {
      // Mucin-rich oral film (MUC5B/MUC7): shear-thinning, moderate spinnbarkeit ~4.5 cm.
      const float conc = 0.78f + 0.55f * dehyd;
      m.density_kg_m3 = 1003.0f + 3.0f * dehyd;
      m.zero_shear_viscosity_pa_s = 0.042f * conc;
      m.inf_shear_viscosity_pa_s = 0.00135f * (0.90f + 0.25f * dehyd);
      m.carreau_relaxation_s = 1.80f;
      m.power_law_index_n = 0.48f;
      m.surface_tension_n_m = 0.056f;
      m.skin_contact_angle_deg = 42.0f;
      m.adhesion_01 = clampf(0.56f + 0.18f * dehyd, 0.35f, 0.85f);
      m.cohesion_01 = 0.64f;
      m.spinnbarkeit_m = clampf(0.045f * (0.85f + 0.30f * hyd), 0.025f, 0.068f);
      m.elastic_modulus_pa = 0.85f * conc;
      m.evaporation_rate_01 = 0.62f;
      m.ior = 1.338f + 0.002f * dehyd;
      m.absorption_sigma_a_rgb = {0.70f, 0.35f, 0.28f};
      m.scattering_sigma_s_rgb = {1.8f * conc, 2.2f * conc, 2.8f * conc};
      m.scattering_anisotropy_g = 0.88f;
      m.base_tint_rgb = {0.95f, 0.96f, 0.97f};
      m.pH = clampf(6.70f + 0.35f * hyd, 6.20f, 7.40f);
      m.water_fraction_01 = clampf(0.992f - 0.008f * dehyd, 0.975f, 0.995f);
      m.solid_particulate_01 = 0.006f + 0.006f * dehyd;
      return m;
    }

    case BioFluidKind::TearFilm: {
      // 3-layer lipid/aqueous/mucin tear film (TFOS DEWS II; Holly & Lemp 1977: IOR 1.337).
      const float conc = 0.85f + 0.35f * dehyd;
      m.density_kg_m3 = 1005.0f;
      m.zero_shear_viscosity_pa_s = 0.0085f * conc;
      m.inf_shear_viscosity_pa_s = 0.00110f;
      m.carreau_relaxation_s = 0.65f;
      m.power_law_index_n = 0.62f;
      m.surface_tension_n_m = 0.044f;
      m.skin_contact_angle_deg = 38.0f;
      m.adhesion_01 = 0.44f;
      m.cohesion_01 = 0.56f;
      m.spinnbarkeit_m = 0.014f;
      m.elastic_modulus_pa = 0.18f * conc;
      m.evaporation_rate_01 = 0.68f;
      m.ior = 1.337f;
      m.absorption_sigma_a_rgb = {0.50f, 0.10f, 0.06f};
      m.scattering_sigma_s_rgb = {0.15f, 0.18f, 0.24f};
      m.scattering_anisotropy_g = 0.91f;
      m.base_tint_rgb = {0.97f, 0.985f, 1.00f};
      m.pH = 7.35f;
      m.water_fraction_01 = 0.985f;
      m.solid_particulate_01 = 0.004f;
      return m;
    }

    case BioFluidKind::EccrineSweat: {
      // Hypotonic NaCl aqueous sweat (Newtonian, slightly acidic dermal mantle pH ~5.4).
      m.density_kg_m3 = 1002.0f + 2.0f * dehyd;
      m.zero_shear_viscosity_pa_s = 0.00074f;
      m.inf_shear_viscosity_pa_s = 0.00074f;
      m.carreau_relaxation_s = 0.0f;
      m.power_law_index_n = 1.0f;
      m.surface_tension_n_m = 0.068f;
      m.skin_contact_angle_deg = 58.0f;
      m.adhesion_01 = 0.34f;
      m.cohesion_01 = 0.48f;
      m.spinnbarkeit_m = 0.003f;
      m.elastic_modulus_pa = 0.0f;
      m.evaporation_rate_01 = 0.92f;
      m.ior = 1.335f;
      m.absorption_sigma_a_rgb = {0.48f, 0.08f, 0.04f};
      m.scattering_sigma_s_rgb = {0.02f, 0.03f, 0.04f};
      m.scattering_anisotropy_g = 0.92f;
      m.base_tint_rgb = {0.97f, 0.98f, 0.99f};
      m.pH = 5.40f;
      m.water_fraction_01 = 0.992f;
      m.solid_particulate_01 = 0.002f;
      return m;
    }

    case BioFluidKind::Sebum: {
      // Cutaneous holocrine lipid mixture (triglycerides, wax esters, squalene): lipophilic spreading.
      m.density_kg_m3 = 915.0f;
      m.zero_shear_viscosity_pa_s = 0.095f;
      m.inf_shear_viscosity_pa_s = 0.028f;
      m.carreau_relaxation_s = 0.40f;
      m.power_law_index_n = 0.78f;
      m.surface_tension_n_m = 0.032f;
      m.skin_contact_angle_deg = 22.0f;
      m.adhesion_01 = 0.82f;
      m.cohesion_01 = 0.54f;
      m.spinnbarkeit_m = 0.006f;
      m.elastic_modulus_pa = 0.40f;
      m.evaporation_rate_01 = 0.04f;
      m.ior = 1.410f;
      m.absorption_sigma_a_rgb = {2.4f, 6.5f, 18.0f};
      m.scattering_sigma_s_rgb = {14.0f, 16.0f, 20.0f};
      m.scattering_anisotropy_g = 0.80f;
      m.base_tint_rgb = {0.94f, 0.89f, 0.68f};
      m.pH = 5.10f;
      m.water_fraction_01 = 0.02f;
      m.solid_particulate_01 = 0.08f;
      return m;
    }

    case BioFluidKind::BloodArterial: {
      apply_blood_optics_and_rheology(m, spo2_in, hct_in);
      return m;
    }

    case BioFluidKind::BloodVenous: {
      // Systemic arteriovenous O2 extraction (~24% saturation drop at rest)
      const float eff_svo2 = clampf(spo2_in - 0.24f, 0.25f, 0.82f);
      apply_blood_optics_and_rheology(m, eff_svo2, hct_in);
      return m;
    }

    case BioFluidKind::Plasma: {
      // Cell-free straw-yellow blood plasma (~7% albumin/globulin/fibrinogen)
      const float conc = 0.90f + 0.25f * dehyd;
      m.density_kg_m3 = 1024.0f + 4.0f * dehyd;
      m.zero_shear_viscosity_pa_s = 0.00125f * conc;
      m.inf_shear_viscosity_pa_s = 0.00120f * conc;
      m.carreau_relaxation_s = 0.02f;
      m.power_law_index_n = 0.98f;
      m.surface_tension_n_m = 0.062f;
      m.skin_contact_angle_deg = 54.0f;
      m.adhesion_01 = 0.42f;
      m.cohesion_01 = 0.52f;
      m.spinnbarkeit_m = 0.004f;
      m.elastic_modulus_pa = 0.0f;
      m.evaporation_rate_01 = 0.65f;
      m.ior = 1.348f;
      m.absorption_sigma_a_rgb = {1.8f, 8.2f, 36.0f};
      m.scattering_sigma_s_rgb = {1.4f, 1.8f, 2.5f};
      m.scattering_anisotropy_g = 0.86f;
      m.base_tint_rgb = {0.95f, 0.90f, 0.62f};
      m.pH = 7.40f;
      m.water_fraction_01 = 0.915f;
      m.solid_particulate_01 = 0.01f;
      return m;
    }

    case BioFluidKind::LymphClear: {
      // Interstitial/peripheral clear straw lymph
      m.density_kg_m3 = 1018.0f;
      m.zero_shear_viscosity_pa_s = 0.00110f * (0.92f + 0.18f * dehyd);
      m.inf_shear_viscosity_pa_s = 0.00105f * (0.92f + 0.18f * dehyd);
      m.carreau_relaxation_s = 0.02f;
      m.power_law_index_n = 0.98f;
      m.surface_tension_n_m = 0.063f;
      m.skin_contact_angle_deg = 55.0f;
      m.adhesion_01 = 0.38f;
      m.cohesion_01 = 0.50f;
      m.spinnbarkeit_m = 0.004f;
      m.elastic_modulus_pa = 0.0f;
      m.evaporation_rate_01 = 0.72f;
      m.ior = 1.343f;
      m.absorption_sigma_a_rgb = {1.1f, 4.2f, 18.0f};
      m.scattering_sigma_s_rgb = {0.8f + 4.0f * chyle_op, 1.0f + 4.5f * chyle_op, 1.4f + 5.2f * chyle_op};
      m.scattering_anisotropy_g = 0.86f;
      m.base_tint_rgb = {0.96f, 0.94f, 0.78f};
      m.pH = 7.42f;
      m.water_fraction_01 = 0.95f;
      m.solid_particulate_01 = 0.005f;
      return m;
    }

    case BioFluidKind::ChyleMilky: {
      // Intestinal lacteal/thoracic duct chyle: clear amber when fasting -> milky chylomicron emulsion post-fat
      m.density_kg_m3 = lerpf(1018.0f, 1009.0f, chyle_op);
      m.zero_shear_viscosity_pa_s = lerpf(0.0014f, 0.0042f, chyle_op);
      m.inf_shear_viscosity_pa_s = lerpf(0.0011f, 0.0017f, chyle_op);
      m.carreau_relaxation_s = lerpf(0.04f, 0.22f, chyle_op);
      m.power_law_index_n = lerpf(0.95f, 0.82f, chyle_op);
      m.surface_tension_n_m = lerpf(0.060f, 0.048f, chyle_op);
      m.skin_contact_angle_deg = lerpf(52.0f, 44.0f, chyle_op);
      m.adhesion_01 = 0.46f;
      m.cohesion_01 = 0.54f;
      m.spinnbarkeit_m = 0.005f;
      m.elastic_modulus_pa = 0.08f * chyle_op;
      m.evaporation_rate_01 = 0.58f;
      m.ior = lerpf(1.344f, 1.366f, chyle_op);
      m.absorption_sigma_a_rgb = lerp_rgb({1.2f, 4.5f, 16.0f}, {2.0f, 3.0f, 6.5f}, chyle_op);
      m.scattering_sigma_s_rgb = lerp_rgb({18.0f, 22.0f, 28.0f}, {620.0f, 680.0f, 760.0f}, chyle_op);
      m.scattering_anisotropy_g = lerpf(0.86f, 0.74f, chyle_op);
      m.base_tint_rgb = lerp_rgb({0.95f, 0.92f, 0.74f}, {0.95f, 0.93f, 0.87f}, chyle_op);
      m.pH = 7.35f;
      m.water_fraction_01 = lerpf(0.95f, 0.88f, chyle_op);
      m.solid_particulate_01 = lerpf(0.01f, 0.09f, chyle_op);
      return m;
    }

    case BioFluidKind::Urine: {
      // Newtonian urinary filtrate: urochrome Beer-Lambert blue/green absorption rises with osmolarity (50..1200)
      const float conc_u = clamp01((urine_osm - 50.0f) / 1150.0f);
      const float sg = 1.001f + urine_osm / 38000.0f;
      m.density_kg_m3 = clampf(1000.0f * sg, 1002.0f, 1034.0f);
      const float visc = 0.00072f + 0.00036f * conc_u;
      m.zero_shear_viscosity_pa_s = visc;
      m.inf_shear_viscosity_pa_s = visc;
      m.carreau_relaxation_s = 0.0f;
      m.power_law_index_n = 1.0f;
      m.surface_tension_n_m = lerpf(0.070f, 0.062f, conc_u);
      m.skin_contact_angle_deg = lerpf(66.0f, 58.0f, conc_u);
      m.adhesion_01 = 0.32f;
      m.cohesion_01 = 0.50f;
      m.spinnbarkeit_m = 0.003f;
      m.elastic_modulus_pa = 0.0f;
      m.evaporation_rate_01 = lerpf(0.88f, 0.78f, conc_u);
      m.ior = clampf(1.3335f + 0.0075f * conc_u, 1.3335f, 1.342f);

      // Urochrome absorbs blue (450 nm) strongly and green moderately; concentrated amber also absorbs red.
      const float sig_r = 0.55f + 9.5f * std::pow(conc_u, 1.8f);
      const float sig_g = 1.20f + 52.0f * std::pow(conc_u, 1.55f);
      const float sig_b = 6.00f + 245.0f * std::pow(conc_u, 1.30f);
      m.absorption_sigma_a_rgb = {sig_r, sig_g, sig_b};
      m.scattering_sigma_s_rgb = {0.06f + 0.50f * conc_u, 0.08f + 0.65f * conc_u, 0.12f + 0.85f * conc_u};
      m.scattering_anisotropy_g = 0.90f;

      const std::array<float, 3> dilute_straw{0.985f, 0.980f, 0.910f};
      const std::array<float, 3> mid_gold{0.950f, 0.860f, 0.360f};
      const std::array<float, 3> dark_amber{0.760f, 0.480f, 0.075f};
      m.base_tint_rgb = (conc_u < 0.5f)
                            ? lerp_rgb(dilute_straw, mid_gold, conc_u * 2.0f)
                            : lerp_rgb(mid_gold, dark_amber, (conc_u - 0.5f) * 2.0f);
      m.pH = lerpf(6.85f, 5.35f, conc_u);
      m.water_fraction_01 = lerpf(0.990f, 0.935f, conc_u);
      m.solid_particulate_01 = lerpf(0.001f, 0.012f, conc_u);
      return m;
    }

    case BioFluidKind::GastricJuice: {
      // HCl + pepsin + MUC5AC gastric mucus barrier; shear-thinning at low shear, pH driven by gastric_ph
      const float buf_u = clamp01((g_ph - 1.5f) / 3.0f);
      m.density_kg_m3 = 1006.0f + 4.0f * buf_u;
      m.zero_shear_viscosity_pa_s = lerpf(0.018f, 0.011f, buf_u);
      m.inf_shear_viscosity_pa_s = 0.0012f;
      m.carreau_relaxation_s = 0.80f;
      m.power_law_index_n = 0.58f;
      m.surface_tension_n_m = 0.048f;
      m.skin_contact_angle_deg = 45.0f;
      m.adhesion_01 = 0.52f;
      m.cohesion_01 = 0.58f;
      m.spinnbarkeit_m = 0.016f;
      m.elastic_modulus_pa = 0.30f;
      m.evaporation_rate_01 = 0.66f;
      m.ior = 1.338f;
      m.absorption_sigma_a_rgb = lerp_rgb({1.2f, 2.2f, 5.0f}, {3.5f, 6.2f, 14.0f}, buf_u);
      m.scattering_sigma_s_rgb = lerp_rgb({2.5f, 3.0f, 3.6f}, {18.0f, 20.0f, 24.0f}, buf_u);
      m.scattering_anisotropy_g = 0.85f;
      m.base_tint_rgb = lerp_rgb({0.93f, 0.94f, 0.86f}, {0.88f, 0.84f, 0.66f}, buf_u);
      m.pH = g_ph;
      m.water_fraction_01 = lerpf(0.988f, 0.960f, buf_u);
      m.solid_particulate_01 = lerpf(0.006f, 0.025f, buf_u);
      return m;
    }

    case BioFluidKind::Bile: {
      // Hepatic/gallbladder bilirubin + biliverdin + bile salts surfactant (low surface tension ~0.040 N/m)
      m.density_kg_m3 = 1012.0f;
      m.zero_shear_viscosity_pa_s = 0.0065f;
      m.inf_shear_viscosity_pa_s = 0.0016f;
      m.carreau_relaxation_s = 0.35f;
      m.power_law_index_n = 0.76f;
      m.surface_tension_n_m = 0.040f;
      m.skin_contact_angle_deg = 36.0f;
      m.adhesion_01 = 0.56f;
      m.cohesion_01 = 0.50f;
      m.spinnbarkeit_m = 0.008f;
      m.elastic_modulus_pa = 0.12f;
      m.evaporation_rate_01 = 0.55f;
      m.ior = 1.350f;
      m.absorption_sigma_a_rgb = {48.0f, 26.0f, 320.0f};
      m.scattering_sigma_s_rgb = {8.0f, 10.0f, 14.0f};
      m.scattering_anisotropy_g = 0.82f;
      m.base_tint_rgb = {0.42f, 0.52f, 0.09f};
      m.pH = 7.65f;
      m.water_fraction_01 = 0.94f;
      m.solid_particulate_01 = 0.02f;
      return m;
    }

    case BioFluidKind::PancreaticJuice: {
      // Alkaline bicarbonate-rich exocrine secretion (pH ~8.1)
      m.density_kg_m3 = 1008.0f;
      m.zero_shear_viscosity_pa_s = 0.0018f;
      m.inf_shear_viscosity_pa_s = 0.0011f;
      m.carreau_relaxation_s = 0.12f;
      m.power_law_index_n = 0.90f;
      m.surface_tension_n_m = 0.058f;
      m.skin_contact_angle_deg = 52.0f;
      m.adhesion_01 = 0.36f;
      m.cohesion_01 = 0.48f;
      m.spinnbarkeit_m = 0.005f;
      m.elastic_modulus_pa = 0.02f;
      m.evaporation_rate_01 = 0.74f;
      m.ior = 1.340f;
      m.absorption_sigma_a_rgb = {0.65f, 0.30f, 0.25f};
      m.scattering_sigma_s_rgb = {0.8f, 1.0f, 1.3f};
      m.scattering_anisotropy_g = 0.89f;
      m.base_tint_rgb = {0.96f, 0.97f, 0.98f};
      m.pH = 8.10f;
      m.water_fraction_01 = 0.980f;
      m.solid_particulate_01 = 0.005f;
      return m;
    }

    case BioFluidKind::NasalMucusWatery: {
      // Serous/allergic rhinorrhea: shear-thinning viscoelastic mucus, shifts slightly turbid with purulence
      const float conc = (0.82f + 0.38f * dehyd) * (1.0f + 0.90f * purul);
      m.density_kg_m3 = 1006.0f + 6.0f * purul;
      m.zero_shear_viscosity_pa_s = 0.12f * conc;
      m.inf_shear_viscosity_pa_s = 0.0035f * (1.0f + 0.70f * purul);
      m.carreau_relaxation_s = 2.40f;
      m.power_law_index_n = 0.44f;
      m.surface_tension_n_m = 0.052f;
      m.skin_contact_angle_deg = 40.0f;
      m.adhesion_01 = 0.64f;
      m.cohesion_01 = 0.70f;
      m.spinnbarkeit_m = clampf(0.055f + 0.020f * purul, 0.035f, 0.085f);
      m.elastic_modulus_pa = 2.8f * conc;
      m.evaporation_rate_01 = 0.52f;
      m.ior = 1.341f + 0.006f * purul;
      m.absorption_sigma_a_rgb = lerp_rgb({1.0f, 0.9f, 1.2f}, {18.0f, 14.0f, 65.0f}, purul);
      m.scattering_sigma_s_rgb = lerp_rgb({6.0f, 7.5f, 9.5f}, {140.0f, 155.0f, 175.0f}, purul);
      m.scattering_anisotropy_g = lerpf(0.87f, 0.78f, purul);
      m.base_tint_rgb = lerp_rgb({0.95f, 0.96f, 0.97f}, {0.84f, 0.85f, 0.58f}, purul);
      m.pH = 6.40f + 0.30f * purul;
      m.water_fraction_01 = clampf(0.972f - 0.030f * purul - 0.012f * dehyd, 0.91f, 0.985f);
      m.solid_particulate_01 = 0.012f + 0.045f * purul;
      return m;
    }

    case BioFluidKind::NasalMucusThick: {
      // Gel-phase mucin MUC5AC/MUC5B + neutrophil DNA/myeloperoxidase in purulent rhinitis
      const float conc = (0.80f + 0.45f * dehyd) * (1.0f + 0.85f * purul);
      m.density_kg_m3 = 1016.0f + 8.0f * purul;
      m.zero_shear_viscosity_pa_s = 4.80f * conc;
      m.inf_shear_viscosity_pa_s = 0.025f * (1.0f + 0.65f * purul);
      m.carreau_relaxation_s = 6.50f;
      m.power_law_index_n = 0.36f;
      m.surface_tension_n_m = 0.049f;
      m.skin_contact_angle_deg = 36.0f;
      m.adhesion_01 = 0.84f;
      m.cohesion_01 = 0.86f;
      m.spinnbarkeit_m = clampf(0.085f * (0.90f + 0.20f * hyd), 0.055f, 0.110f);
      m.elastic_modulus_pa = 24.0f * conc;
      m.evaporation_rate_01 = 0.34f;
      m.ior = 1.352f + 0.008f * purul;
      m.absorption_sigma_a_rgb = lerp_rgb({4.0f, 3.8f, 6.0f}, {32.0f, 22.0f, 125.0f}, purul);
      m.scattering_sigma_s_rgb = lerp_rgb({85.0f, 95.0f, 110.0f}, {420.0f, 450.0f, 490.0f}, purul);
      m.scattering_anisotropy_g = lerpf(0.82f, 0.72f, purul);
      m.base_tint_rgb = lerp_rgb({0.90f, 0.91f, 0.86f}, {0.72f, 0.76f, 0.36f}, purul);
      m.pH = 6.70f + 0.25f * purul;
      m.water_fraction_01 = clampf(0.925f - 0.040f * purul - 0.020f * dehyd, 0.84f, 0.95f);
      m.solid_particulate_01 = 0.045f + 0.075f * purul;
      return m;
    }

    case BioFluidKind::BronchialSputum: {
      // Lower-airway viscoelastic hydrogel (strongly shear-thinning for mucociliary / cough clearance)
      const float conc = (0.80f + 0.45f * dehyd) * (1.0f + 0.75f * purul);
      m.density_kg_m3 = 1020.0f + 8.0f * purul;
      m.zero_shear_viscosity_pa_s = 6.20f * conc;
      m.inf_shear_viscosity_pa_s = 0.032f * (1.0f + 0.60f * purul);
      m.carreau_relaxation_s = 7.20f;
      m.power_law_index_n = 0.35f;
      m.surface_tension_n_m = 0.048f;
      m.skin_contact_angle_deg = 35.0f;
      m.adhesion_01 = 0.86f;
      m.cohesion_01 = 0.88f;
      m.spinnbarkeit_m = 0.090f;
      m.elastic_modulus_pa = 32.0f * conc;
      m.evaporation_rate_01 = 0.30f;
      m.ior = 1.355f + 0.008f * purul;
      m.absorption_sigma_a_rgb = lerp_rgb({5.0f, 5.0f, 8.0f}, {36.0f, 24.0f, 140.0f}, purul);
      m.scattering_sigma_s_rgb = lerp_rgb({110.0f, 120.0f, 135.0f}, {480.0f, 510.0f, 550.0f}, purul);
      m.scattering_anisotropy_g = lerpf(0.80f, 0.70f, purul);
      m.base_tint_rgb = lerp_rgb({0.89f, 0.89f, 0.84f}, {0.70f, 0.74f, 0.34f}, purul);
      m.pH = 6.90f;
      m.water_fraction_01 = clampf(0.915f - 0.045f * purul - 0.018f * dehyd, 0.82f, 0.94f);
      m.solid_particulate_01 = 0.055f + 0.080f * purul;
      return m;
    }

    case BioFluidKind::SynovialFluid: {
      // Hyaluronan-lubricin joint ultrafiltrate: classic dramatic shear-thinning + long elastic stringiness
      const float conc = 0.88f + 0.24f * dehyd;
      m.density_kg_m3 = 1010.0f;
      m.zero_shear_viscosity_pa_s = 1.85f * conc;
      m.inf_shear_viscosity_pa_s = 0.0085f;
      m.carreau_relaxation_s = 4.20f;
      m.power_law_index_n = 0.38f;
      m.surface_tension_n_m = 0.052f;
      m.skin_contact_angle_deg = 39.0f;
      m.adhesion_01 = 0.68f;
      m.cohesion_01 = 0.82f;
      m.spinnbarkeit_m = 0.070f;
      m.elastic_modulus_pa = 14.0f * conc;
      m.evaporation_rate_01 = 0.36f;
      m.ior = 1.351f;
      m.absorption_sigma_a_rgb = {1.5f, 5.8f, 26.0f};
      m.scattering_sigma_s_rgb = {3.2f, 4.0f, 5.2f};
      m.scattering_anisotropy_g = 0.88f;
      m.base_tint_rgb = {0.95f, 0.92f, 0.68f};
      m.pH = 7.38f;
      m.water_fraction_01 = 0.960f;
      m.solid_particulate_01 = 0.015f;
      return m;
    }

    case BioFluidKind::CerebrospinalFluid: {
      // Crystal-clear Newtonian choroid plexus filtrate (lowest protein/turbidity in human body)
      m.density_kg_m3 = 1007.0f;
      m.zero_shear_viscosity_pa_s = 0.00072f;
      m.inf_shear_viscosity_pa_s = 0.00072f;
      m.carreau_relaxation_s = 0.0f;
      m.power_law_index_n = 1.0f;
      m.surface_tension_n_m = 0.070f;
      m.skin_contact_angle_deg = 66.0f;
      m.adhesion_01 = 0.28f;
      m.cohesion_01 = 0.50f;
      m.spinnbarkeit_m = 0.003f;
      m.elastic_modulus_pa = 0.0f;
      m.evaporation_rate_01 = 0.86f;
      m.ior = 1.335f;
      m.absorption_sigma_a_rgb = {0.46f, 0.07f, 0.03f};
      m.scattering_sigma_s_rgb = {0.01f, 0.015f, 0.02f};
      m.scattering_anisotropy_g = 0.92f;
      m.base_tint_rgb = {0.97f, 0.99f, 1.00f};
      m.pH = 7.32f;
      m.water_fraction_01 = 0.994f;
      m.solid_particulate_01 = 0.001f;
      return m;
    }

    case BioFluidKind::ChymeFluid: {
      // Semi-liquid gastric/duodenal-jejunal emulsified digesta
      const float b_u = clamp01((bristol - 1.0f) / 6.0f);
      m.density_kg_m3 = lerpf(1042.0f, 1018.0f, b_u);
      m.zero_shear_viscosity_pa_s = lerpf(2.40f, 0.45f, b_u);
      m.inf_shear_viscosity_pa_s = lerpf(0.050f, 0.012f, b_u);
      m.carreau_relaxation_s = 2.80f;
      m.power_law_index_n = 0.42f;
      m.surface_tension_n_m = 0.046f;
      m.skin_contact_angle_deg = 44.0f;
      m.adhesion_01 = 0.66f;
      m.cohesion_01 = 0.58f;
      m.spinnbarkeit_m = 0.012f;
      m.elastic_modulus_pa = lerpf(18.0f, 3.0f, b_u);
      m.evaporation_rate_01 = lerpf(0.42f, 0.62f, b_u);
      m.ior = lerpf(1.375f, 1.352f, b_u);
      m.absorption_sigma_a_rgb = {42.0f, 68.0f, 195.0f};
      m.scattering_sigma_s_rgb = {380.0f, 410.0f, 440.0f};
      m.scattering_anisotropy_g = 0.68f;
      m.base_tint_rgb = {0.68f, 0.58f, 0.28f};
      m.pH = clampf(4.2f + 0.55f * (g_ph - 1.5f), 4.0f, 6.8f);
      m.water_fraction_01 = lerpf(0.80f, 0.91f, b_u);
      m.solid_particulate_01 = lerpf(0.20f, 0.09f, b_u);
      return m;
    }

    case BioFluidKind::FecalSlurryDiarrhea: {
      // Colonic luminal content & diarrheal slurry parameterized continuously across Bristol 1..7.
      // Bristol 1 = desiccated high-viscosity bolus; Bristol 4 = soft formed; Bristol 7 = watery liquid.
      const float b_u = clamp01((bristol - 1.0f) / 6.0f);
      const float log_mu0 = 4.22f - 1.25f * b_u - 6.66f * b_u * b_u;  // 68.0 -> ~6.9 -> 0.025 Pa*s
      const float mu0 = std::exp(log_mu0);
      const float mu_inf = std::exp(-0.20f - 2.30f * b_u - 3.38f * b_u * b_u);  // 0.82 -> 0.11 -> 0.0028 Pa*s

      m.density_kg_m3 = lerpf(1090.0f, 1012.0f, b_u);
      m.zero_shear_viscosity_pa_s = mu0;
      m.inf_shear_viscosity_pa_s = std::min(mu0, mu_inf);
      m.carreau_relaxation_s = lerpf(5.20f, 0.65f, b_u);
      m.power_law_index_n = lerpf(0.32f, 0.64f, b_u);
      m.surface_tension_n_m = lerpf(0.044f, 0.056f, b_u);
      m.skin_contact_angle_deg = lerpf(52.0f, 44.0f, b_u);
      m.adhesion_01 = lerpf(0.76f, 0.44f, b_u);
      m.cohesion_01 = lerpf(0.84f, 0.46f, b_u);
      m.spinnbarkeit_m = lerpf(0.005f, 0.006f, b_u);
      m.elastic_modulus_pa = std::exp(5.15f - 1.90f * b_u - 6.20f * b_u * b_u);
      m.evaporation_rate_01 = lerpf(0.24f, 0.72f, b_u);
      m.ior = lerpf(1.395f, 1.344f, b_u);

      // Stercobilin brown absorption decreases in optical density as water fraction increases
      m.absorption_sigma_a_rgb = lerp_rgb({195.0f, 340.0f, 680.0f}, {32.0f, 64.0f, 180.0f}, b_u);
      m.scattering_sigma_s_rgb = lerp_rgb({980.0f, 890.0f, 760.0f}, {165.0f, 185.0f, 205.0f}, b_u);
      m.scattering_anisotropy_g = lerpf(0.60f, 0.76f, b_u);
      m.base_tint_rgb = lerp_rgb({0.22f, 0.13f, 0.06f}, {0.54f, 0.42f, 0.18f}, b_u);
      m.pH = lerpf(6.90f, 6.25f, b_u);
      m.water_fraction_01 = clampf(0.58f + 0.37f * std::pow(b_u, 0.92f), 0.55f, 0.965f);
      m.solid_particulate_01 = clampf(1.0f - m.water_fraction_01, 0.035f, 0.45f);
      return m;
    }

    case BioFluidKind::SerousExudate: {
      // Pleural/peritoneal/blister serous ultrafiltrate
      m.density_kg_m3 = 1018.0f;
      m.zero_shear_viscosity_pa_s = 0.0020f;
      m.inf_shear_viscosity_pa_s = 0.0012f;
      m.carreau_relaxation_s = 0.08f;
      m.power_law_index_n = 0.92f;
      m.surface_tension_n_m = 0.059f;
      m.skin_contact_angle_deg = 50.0f;
      m.adhesion_01 = 0.46f;
      m.cohesion_01 = 0.54f;
      m.spinnbarkeit_m = 0.005f;
      m.elastic_modulus_pa = 0.04f;
      m.evaporation_rate_01 = 0.68f;
      m.ior = 1.345f;
      m.absorption_sigma_a_rgb = {1.6f, 6.5f, 28.0f};
      m.scattering_sigma_s_rgb = {2.4f, 3.0f, 3.8f};
      m.scattering_anisotropy_g = 0.86f;
      m.base_tint_rgb = {0.95f, 0.91f, 0.68f};
      m.pH = 7.35f;
      m.water_fraction_01 = 0.945f;
      m.solid_particulate_01 = 0.012f;
      return m;
    }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case BioFluidKind::CervicalMucus: {
      // Cycle- & estrogen-regulated cervical hydrogel (MUC5B):
      // Peak ovulatory phase (m_phase ~ 0.50) + high estrogen -> crystal-clear elastic ferning mucus
      // with clinical Spinnbarkeit 10-14 cm; luteal or postmenopausal -> thick tacky low-stretch mucus.
      const float phase_dist = (m_phase - 0.50f) / 0.14f;
      const float ovul_peak = std::exp(-0.5f * phase_dist * phase_dist) * estro;
      const float hyd_eff = clamp01(0.35f * hyd + 0.65f * ovul_peak);

      m.density_kg_m3 = lerpf(1015.0f, 1005.0f, ovul_peak);
      m.zero_shear_viscosity_pa_s = lerpf(2.80f, 0.28f, ovul_peak) * (0.85f + 0.35f * dehyd);
      m.inf_shear_viscosity_pa_s = lerpf(0.016f, 0.0042f, ovul_peak);
      m.carreau_relaxation_s = lerpf(5.20f, 3.40f, ovul_peak);
      m.power_law_index_n = lerpf(0.36f, 0.43f, ovul_peak);
      m.surface_tension_n_m = 0.050f;
      m.skin_contact_angle_deg = lerpf(40.0f, 32.0f, ovul_peak);
      m.adhesion_01 = lerpf(0.80f, 0.66f, ovul_peak);
      m.cohesion_01 = lerpf(0.84f, 0.92f, ovul_peak);
      // Spinnbarkeit: 0.018 m (postmenopausal/luteal) -> 0.135 m (peak ovulatory estrogen!)
      m.spinnbarkeit_m = clampf(0.018f + 0.117f * ovul_peak * (0.82f + 0.18f * hyd), 0.012f, 0.145f);
      m.elastic_modulus_pa = lerpf(18.0f, 5.2f, ovul_peak);
      m.evaporation_rate_01 = lerpf(0.30f, 0.44f, hyd_eff);
      m.ior = lerpf(1.354f, 1.341f, ovul_peak);
      m.absorption_sigma_a_rgb = lerp_rgb({3.2f, 3.4f, 5.0f}, {0.75f, 0.50f, 0.55f}, ovul_peak);
      m.scattering_sigma_s_rgb = lerp_rgb({145.0f, 160.0f, 185.0f}, {6.5f, 8.0f, 10.5f}, ovul_peak);
      m.scattering_anisotropy_g = lerpf(0.79f, 0.90f, ovul_peak);
      m.base_tint_rgb = lerp_rgb({0.93f, 0.92f, 0.87f}, {0.97f, 0.98f, 0.99f}, ovul_peak);
      m.pH = lerpf(6.50f, 7.35f, ovul_peak);
      m.water_fraction_01 = lerpf(0.905f, 0.980f, ovul_peak);
      m.solid_particulate_01 = lerpf(0.045f, 0.008f, ovul_peak);
      return m;
    }

    case BioFluidKind::VestibularLubrication: {
      // Vaginal capillary plasma transudate + Bartholin/Skene mucin secretion (Levin 2003).
      // Estrogen/menopause strongly controls epithelial hydration, pH, viscosity, and spinnbarkeit;
      // sustained arousal adds low-friction transudate while maintaining cohesive viscoelastic sheen.
      const float transudate_blend = clamp01(0.25f + 0.75f * arousal) * (0.35f + 0.65f * estro);
      const float low_estro = 1.0f - estro;

      m.density_kg_m3 = 1006.0f + 5.0f * low_estro;
      // Premenopausal aroused: ~0.18-0.28 Pa*s zero-shear, strongly shear-thinning to ~0.004 Pa*s.
      // Postmenopausal low estrogen: thicker, less hydrated, higher friction (~0.65-1.15 Pa*s zero-shear).
      const float base_mu0 = lerpf(0.92f, 0.22f, estro) * lerpf(1.25f, 0.78f, arousal);
      m.zero_shear_viscosity_pa_s = clampf(base_mu0 * (0.85f + 0.35f * dehyd), 0.12f, 1.80f);
      m.inf_shear_viscosity_pa_s = clampf(lerpf(0.0110f, 0.0040f, estro) * lerpf(1.15f, 0.88f, arousal),
                                          0.0032f, 0.016f);
      m.carreau_relaxation_s = lerpf(2.20f, 3.10f, estro);
      m.power_law_index_n = clampf(0.40f + 0.06f * transudate_blend, 0.36f, 0.50f);
      m.surface_tension_n_m = lerpf(0.052f, 0.045f, transudate_blend);
      m.skin_contact_angle_deg = lerpf(40.0f, 29.0f, transudate_blend);
      m.adhesion_01 = lerpf(0.58f, 0.76f, estro);
      m.cohesion_01 = lerpf(0.64f, 0.86f, estro);
      // Spinnbarkeit: ~0.085-0.120 m in premenopausal aroused; drops to ~0.032-0.050 m post-menopause!
      m.spinnbarkeit_m = clampf(
          (0.030f + 0.072f * estro + 0.022f * arousal * estro) * (0.84f + 0.16f * hyd),
          0.020f, 0.135f);
      m.elastic_modulus_pa = lerpf(6.8f, 3.2f, transudate_blend);
      m.evaporation_rate_01 = lerpf(0.36f, 0.48f, transudate_blend);
      m.ior = lerpf(1.350f, 1.341f, transudate_blend);
      m.absorption_sigma_a_rgb = lerp_rgb({1.8f, 1.6f, 2.2f}, {0.70f, 0.45f, 0.50f}, transudate_blend);
      m.scattering_sigma_s_rgb = lerp_rgb({42.0f, 48.0f, 58.0f}, {9.5f, 11.5f, 14.5f}, transudate_blend);
      m.scattering_anisotropy_g = lerpf(0.83f, 0.90f, transudate_blend);
      m.base_tint_rgb = lerp_rgb({0.95f, 0.94f, 0.91f}, {0.97f, 0.98f, 0.99f}, transudate_blend);
      // Lactobacillus lactic acid maintains pH ~4.2-4.6 pre-menopause; rises to ~5.8-6.6 post-menopause
      // and rises slightly (+0.4) during strong plasma transudate buffering!
      m.pH = clampf(lerpf(6.25f, 4.30f, estro) + 0.45f * arousal * estro, 3.90f, 6.80f);
      m.water_fraction_01 = clampf(lerpf(0.920f, 0.972f, estro) + 0.010f * arousal, 0.90f, 0.985f);
      m.solid_particulate_01 = clampf(lerpf(0.032f, 0.010f, estro), 0.006f, 0.045f);
      return m;
    }

    case BioFluidKind::PreEjaculate: {
      // Cowper's bulbourethral alkaline clear mucoprotein secretion (high spinnbarkeit ~10-12 cm)
      m.density_kg_m3 = 1006.0f;
      m.zero_shear_viscosity_pa_s = 0.30f * (0.85f + 0.30f * dehyd);
      m.inf_shear_viscosity_pa_s = 0.0042f;
      m.carreau_relaxation_s = 3.10f;
      m.power_law_index_n = 0.41f;
      m.surface_tension_n_m = 0.049f;
      m.skin_contact_angle_deg = 33.0f;
      m.adhesion_01 = 0.72f;
      m.cohesion_01 = 0.88f;
      m.spinnbarkeit_m = clampf(0.105f * (0.88f + 0.12f * hyd), 0.080f, 0.130f);
      m.elastic_modulus_pa = 4.2f;
      m.evaporation_rate_01 = 0.44f;
      m.ior = 1.342f;
      m.absorption_sigma_a_rgb = {0.75f, 0.50f, 0.55f};
      m.scattering_sigma_s_rgb = {7.5f, 9.0f, 11.5f};
      m.scattering_anisotropy_g = 0.89f;
      m.base_tint_rgb = {0.97f, 0.98f, 0.99f};
      m.pH = 8.00f;
      m.water_fraction_01 = 0.975f;
      m.solid_particulate_01 = 0.008f;
      return m;
    }

    case BioFluidKind::SeminalFluid: {
      // Prostatic + seminal vesicle + epididymal opalescent shear-thinning suspension (WHO 2021)
      const float conc = 0.86f + 0.28f * dehyd;
      m.density_kg_m3 = 1028.0f;
      m.zero_shear_viscosity_pa_s = 0.48f * conc;
      m.inf_shear_viscosity_pa_s = 0.0065f;
      m.carreau_relaxation_s = 3.40f;
      m.power_law_index_n = 0.43f;
      m.surface_tension_n_m = 0.052f;
      m.skin_contact_angle_deg = 37.0f;
      m.adhesion_01 = 0.74f;
      m.cohesion_01 = 0.82f;
      m.spinnbarkeit_m = 0.065f;
      m.elastic_modulus_pa = 7.5f * conc;
      m.evaporation_rate_01 = 0.40f;
      m.ior = 1.362f;
      m.absorption_sigma_a_rgb = {2.2f, 2.6f, 4.8f};
      m.scattering_sigma_s_rgb = {340.0f, 385.0f, 440.0f};
      m.scattering_anisotropy_g = 0.76f;
      m.base_tint_rgb = {0.93f, 0.92f, 0.88f};
      m.pH = 7.65f;
      m.water_fraction_01 = 0.920f;
      m.solid_particulate_01 = 0.055f;
      return m;
    }

    case BioFluidKind::MenstrualFluid: {
      // Fibrinolysed endometrial blood + cervical mucus + endometrial stroma (non-clotting plasmin fluid)
      // Oxidation increases for slower/late shedding (higher m_phase beyond peak day 2)
      const float ox_u = clamp01((m_phase - 0.10f) / 0.30f);
      const float eff_spo2 = clampf(spo2_in * lerpf(0.84f, 0.56f, ox_u), 0.35f, 0.90f);
      m.density_kg_m3 = 1050.0f;
      m.zero_shear_viscosity_pa_s = lerpf(0.24f, 0.48f, ox_u);
      m.inf_shear_viscosity_pa_s = lerpf(0.0052f, 0.0078f, ox_u);
      m.carreau_relaxation_s = 3.80f;
      m.power_law_index_n = 0.37f;
      m.surface_tension_n_m = 0.055f;
      m.skin_contact_angle_deg = 49.0f;
      m.adhesion_01 = 0.72f;
      m.cohesion_01 = 0.76f;
      m.spinnbarkeit_m = 0.032f;
      m.elastic_modulus_pa = lerpf(4.2f, 7.2f, ox_u);
      m.evaporation_rate_01 = 0.42f;
      m.ior = 1.384f;
      const float sigma_r = lerpf(580.0f, 1650.0f, 1.0f - eff_spo2);
      m.absorption_sigma_a_rgb = {sigma_r, 3800.0f, 4900.0f};
      m.scattering_sigma_s_rgb = {980.0f, 1180.0f, 1380.0f};
      m.scattering_anisotropy_g = 0.94f;
      m.base_tint_rgb = lerp_rgb({0.58f, 0.042f, 0.045f}, {0.24f, 0.038f, 0.032f}, ox_u);
      m.pH = 7.15f;
      m.water_fraction_01 = 0.82f;
      m.solid_particulate_01 = 0.28f;
      return m;
    }
#endif
  }

  // Neutral fallback for any out-of-range enum value (strictly safe in CENSORED builds)
  return make_water_props();
}

std::string_view biofluid_kind_name(BioFluidKind kind) noexcept {
  switch (kind) {
    case BioFluidKind::Water:               return "water";
    case BioFluidKind::Saliva:              return "saliva";
    case BioFluidKind::TearFilm:            return "tear_film";
    case BioFluidKind::EccrineSweat:        return "eccrine_sweat";
    case BioFluidKind::Sebum:               return "sebum";
    case BioFluidKind::BloodArterial:       return "blood_arterial";
    case BioFluidKind::BloodVenous:         return "blood_venous";
    case BioFluidKind::Plasma:              return "plasma";
    case BioFluidKind::LymphClear:          return "lymph_clear";
    case BioFluidKind::ChyleMilky:          return "chyle_milky";
    case BioFluidKind::Urine:               return "urine";
    case BioFluidKind::GastricJuice:        return "gastric_juice";
    case BioFluidKind::Bile:                return "bile";
    case BioFluidKind::PancreaticJuice:     return "pancreatic_juice";
    case BioFluidKind::NasalMucusWatery:    return "nasal_mucus_watery";
    case BioFluidKind::NasalMucusThick:     return "nasal_mucus_thick";
    case BioFluidKind::BronchialSputum:     return "bronchial_sputum";
    case BioFluidKind::SynovialFluid:       return "synovial_fluid";
    case BioFluidKind::CerebrospinalFluid:  return "cerebrospinal_fluid";
    case BioFluidKind::ChymeFluid:          return "chyme_fluid";
    case BioFluidKind::FecalSlurryDiarrhea: return "fecal_slurry_diarrhea";
    case BioFluidKind::SerousExudate:       return "serous_exudate";
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    case BioFluidKind::CervicalMucus:         return "cervical_mucus";
    case BioFluidKind::VestibularLubrication: return "vestibular_lubrication";
    case BioFluidKind::PreEjaculate:          return "pre_ejaculate";
    case BioFluidKind::SeminalFluid:          return "seminal_fluid";
    case BioFluidKind::MenstrualFluid:        return "menstrual_fluid";
#endif
  }
  return "water";
}

std::optional<BioFluidKind> parse_biofluid_kind(std::string_view slug) noexcept {
  const std::string s = normalize_slug(slug);
  if (s == "water" || s == "h2o") return BioFluidKind::Water;
  if (s == "saliva") return BioFluidKind::Saliva;
  if (s == "tear_film" || s == "tear" || s == "tears") return BioFluidKind::TearFilm;
  if (s == "eccrine_sweat" || s == "sweat") return BioFluidKind::EccrineSweat;
  if (s == "sebum" || s == "skin_oil") return BioFluidKind::Sebum;
  if (s == "blood_arterial" || s == "arterial_blood" || s == "blood") return BioFluidKind::BloodArterial;
  if (s == "blood_venous" || s == "venous_blood") return BioFluidKind::BloodVenous;
  if (s == "plasma" || s == "blood_plasma") return BioFluidKind::Plasma;
  if (s == "lymph_clear" || s == "lymph") return BioFluidKind::LymphClear;
  if (s == "chyle_milky" || s == "chyle") return BioFluidKind::ChyleMilky;
  if (s == "urine") return BioFluidKind::Urine;
  if (s == "gastric_juice" || s == "gastric_acid") return BioFluidKind::GastricJuice;
  if (s == "bile") return BioFluidKind::Bile;
  if (s == "pancreatic_juice" || s == "pancreatic") return BioFluidKind::PancreaticJuice;
  if (s == "nasal_mucus_watery" || s == "rhinorrhea" || s == "watery_mucus") return BioFluidKind::NasalMucusWatery;
  if (s == "nasal_mucus_thick" || s == "nasal_mucus" || s == "thick_mucus") return BioFluidKind::NasalMucusThick;
  if (s == "bronchial_sputum" || s == "sputum" || s == "phlegm") return BioFluidKind::BronchialSputum;
  if (s == "synovial_fluid" || s == "synovial") return BioFluidKind::SynovialFluid;
  if (s == "cerebrospinal_fluid" || s == "csf") return BioFluidKind::CerebrospinalFluid;
  if (s == "chyme_fluid" || s == "chyme") return BioFluidKind::ChymeFluid;
  if (s == "fecal_slurry_diarrhea" || s == "fecal_slurry" || s == "diarrhea") return BioFluidKind::FecalSlurryDiarrhea;
  if (s == "serous_exudate" || s == "serous") return BioFluidKind::SerousExudate;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (s == "cervical_mucus" || s == "cervical") return BioFluidKind::CervicalMucus;
  if (s == "vestibular_lubrication" || s == "vaginal_lubrication" || s == "lubrication") {
    return BioFluidKind::VestibularLubrication;
  }
  if (s == "pre_ejaculate" || s == "preejaculate" || s == "cowper") return BioFluidKind::PreEjaculate;
  if (s == "seminal_fluid" || s == "semen") return BioFluidKind::SeminalFluid;
  if (s == "menstrual_fluid" || s == "menstrual" || s == "menses") return BioFluidKind::MenstrualFluid;
#endif
  return std::nullopt;
}

bool parse_biofluid_kind(std::string_view slug, BioFluidKind& out) noexcept {
  const auto parsed = parse_biofluid_kind(slug);
  if (!parsed.has_value()) return false;
  out = *parsed;
  return true;
}

}  // namespace bs
