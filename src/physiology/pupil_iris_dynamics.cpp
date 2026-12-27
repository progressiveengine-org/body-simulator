// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/pupil_iris_dynamics.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace bs::physiology {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMinPupilMm = 1.35f;
constexpr float kMaxPupilMm = 8.60f;
constexpr float kMinRelR = 0.118f;
constexpr float kMaxRelR = 0.755f;

inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(v, lo, hi); }
inline float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

inline std::string lower_slug(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    if (c == '-' || c == ' ') out.push_back('_');
    else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

/// Populates one eye's complete Wyatt (2000) elastic iris biomechanics from physical pupil diameter (mm).
PupilEyeMetrics build_eye_metrics(
    float diam_mm,
    float limbus_mm,
    float lid_ptosis_01,
    float sphincter_override = -1.0f,
    float dilatator_override = -1.0f) noexcept {
  PupilEyeMetrics m{};
  m.limbus_diameter_mm = clampf(limbus_mm, 10.8f, 12.2f);
  m.diameter_mm = clampf(diam_mm, kMinPupilMm, std::min(kMaxPupilMm, m.limbus_diameter_mm * kMaxRelR));
  m.relative_radius_01 = clampf(m.diameter_mm / m.limbus_diameter_mm, kMinRelR, kMaxRelR);
  m.collarette_radius_01 = wyatt_live_radius_from_rest(kCanonicalCollaretteRefR, m.relative_radius_01, kCanonicalIrisRefPupilR);

  // Radial compression ratio of the ciliary/pupillary iris stroma relative to canonical r_0 = 0.28:
  //   miosis (0.14): 0.84 (smooth stretched radial collagen)
  //   studio (0.28): 1.00 (neutral)
  //   mydriasis (0.70): 2.40 (compressed accordion ring with deep concentric Schwalbe contraction furrows!)
  m.radial_compression_ratio = (1.0f - kCanonicalIrisRefPupilR) / std::max(0.18f, 1.0f - m.relative_radius_01);
  m.contraction_furrow_01 = clamp01((m.radial_compression_ratio - 0.90f) / 1.45f);

  // Pigmented pupillary ruff (ectropion uveae) thickens slightly when constricted and thins as margin stretches!
  m.ruff_visibility_01 = clamp01(1.15f - 0.92f * smoothstep01(0.20f, 0.72f, m.relative_radius_01));

  // Reciprocal autonomic sphincter (CN III) vs dilatator (sympathetic) muscle tone
  const float norm_dil = clamp01((m.diameter_mm - 1.5f) / 6.8f);
  m.sphincter_tone_01 = (sphincter_override >= 0.0f) ? clamp01(sphincter_override) : clamp01(1.0f - norm_dil * 0.92f);
  m.dilatator_tone_01 = (dilatator_override >= 0.0f) ? clamp01(dilatator_override) : clamp01(0.12f + norm_dil * 0.88f);
  m.lid_ptosis_01 = clamp01(lid_ptosis_01);
  return m;
}

}  // namespace

bool parse_pupil_clinical_preset(std::string_view slug, PupilClinicalPreset& out_preset) noexcept {
  const std::string s = lower_slug(slug);
  if (s == "studio" || s == "photopic" || s == "normal" || s == "default") {
    out_preset = PupilClinicalPreset::NormalPhotopic; return true;
  }
  if (s == "sunlight" || s == "bright" || s == "daylight") {
    out_preset = PupilClinicalPreset::BrightSunlight; return true;
  }
  if (s == "dim" || s == "indoor" || s == "evening" || s == "mesopic") {
    out_preset = PupilClinicalPreset::DimIndoor; return true;
  }
  if (s == "scotopic" || s == "dark" || s == "night" || s == "darkroom") {
    out_preset = PupilClinicalPreset::DarkScotopic; return true;
  }
  if (s == "adrenaline" || s == "sympathetic" || s == "fight_flight" || s == "arousal") {
    out_preset = PupilClinicalPreset::AdrenalineFightFlight; return true;
  }
  if (s == "near" || s == "reading" || s == "accommodation") {
    out_preset = PupilClinicalPreset::NearReading; return true;
  }
  if (s == "pinpoint" || s == "opioid" || s == "miosis" || s == "extreme_miosis") {
    out_preset = PupilClinicalPreset::OpioidPinpoint; return true;
  }
  if (s == "atropine" || s == "mydriasis" || s == "cycloplegia" || s == "dilated") {
    out_preset = PupilClinicalPreset::AtropineMydriasis; return true;
  }
  if (s == "horner_l" || s == "horner" || s == "horner_left" || s == "anisocoria_horner") {
    out_preset = PupilClinicalPreset::HornerLeft; return true;
  }
  if (s == "cn3_r" || s == "cn3" || s == "blown_r" || s == "oculomotor_r" || s == "anisocoria_cn3") {
    out_preset = PupilClinicalPreset::Cn3PalsyRight; return true;
  }
  return false;
}

float watson_yellott_pupil_diameter_mm(
    float luminance_cd_m2,
    float field_area_deg2,
    float age_years,
    bool binocular) noexcept {
  // Watson & Yellott (2012, Journal of Vision 12(10):12), Eqs. (1)-(16):
  //   F = L * a * M(e), where M(2 eyes) = 1.0, M(1 eye) = 0.1
  //   D_SD(F) = 7.75 - 5.75 * ( (F / 846)^0.41 / ((F / 846)^0.41 + 2.0) )
  //   S(D_SD) = 0.021323 - 0.0095623 * D_SD   (age slope in mm/year, negative for large pupils!)
  //   D_U(L, a, y, e) = D_SD + (y - y_0) * S(D_SD),  y_0 = 28.58 years
  const float L = std::max(1e-5f, luminance_cd_m2);
  const float a = clampf(field_area_deg2, 10.0f, 12000.0f);
  const float y = clampf(age_years, 18.0f, 95.0f);
  const float M = binocular ? 1.0f : 0.1f;

  const float F = L * a * M;
  const float x = std::pow(F / 846.0f, 0.41f);
  const float d_sd = 7.75f - 5.75f * (x / (x + 2.0f));

  // Age slope relative to Stanley-Davies reference age y0 = 28.58 y (Winn et al. 1994 fit):
  // Note: for very bright light where d_sd ~ 2.05 mm, S ~ +0.0017; clamp S <= 0 so aging never dilates photopic pupil!
  const float slope = std::min(0.0f, 0.021323f - 0.0095623f * d_sd);
  const float d_age = d_sd + (y - 28.58f) * slope;
  return clampf(d_age, 1.85f, 8.20f);
}

float wyatt_rest_radius_from_live(float r_live, float r_pupil, float r_ref) noexcept {
  const float rp = clampf(r_pupil, kMinRelR, kMaxRelR);
  const float r0 = clampf(r_ref, 0.14f, 0.45f);
  const float r = clampf(r_live, rp, 1.0f);
  const float denom = std::max(0.08f, 1.0f - rp * rp);
  const float u_area = clamp01((r * r - rp * rp) / denom);
  return std::sqrt(r0 * r0 + (1.0f - r0 * r0) * u_area);
}

float wyatt_live_radius_from_rest(float r_rest, float r_pupil, float r_ref) noexcept {
  const float rp = clampf(r_pupil, kMinRelR, kMaxRelR);
  const float r0 = clampf(r_ref, 0.14f, 0.45f);
  const float rr = clampf(r_rest, r0, 1.0f);
  const float denom = std::max(0.08f, 1.0f - r0 * r0);
  const float u_area = clamp01((rr * rr - r0 * r0) / denom);
  return std::sqrt(rp * rp + (1.0f - rp * rp) * u_area);
}

PupilDynamicsState evaluate_pupil_iris_dynamics(
    const BodyGenome& genome,
    const PupilDynamicsInput& input) noexcept {
  PupilDynamicsState st{};
  st.preset = input.preset;

  const float age_y = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float h_scale = clampf(static_cast<float>(genome.height_m) / 1.74f, 0.85f, 1.18f);
  const float limbus_mm = clampf(11.40f * (0.94f + 0.06f * h_scale), 10.9f, 12.0f);

  // Resolve preset environmental luminance, viewing distance & autonomic context
  float lum = input.ambient_luminance_cd_m2;
  float focus_m = input.focus_distance_m;
  float symp = clamp01(input.sympathetic_arousal_01);
  if (!input.override_luminance) {
    switch (input.preset) {
      case PupilClinicalPreset::NormalPhotopic:        lum = 120.0f; break;
      case PupilClinicalPreset::BrightSunlight:        lum = 6000.0f; break;
      case PupilClinicalPreset::DimIndoor:             lum = 4.5f; break;
      case PupilClinicalPreset::DarkScotopic:          lum = 0.004f; break;
      case PupilClinicalPreset::AdrenalineFightFlight: lum = 65.0f; symp = std::max(symp, 0.92f); break;
      case PupilClinicalPreset::NearReading:           lum = 140.0f; focus_m = std::min(focus_m, 0.28f); break;
      case PupilClinicalPreset::OpioidPinpoint:        lum = 120.0f; break;
      case PupilClinicalPreset::AtropineMydriasis:     lum = 120.0f; break;
      case PupilClinicalPreset::HornerLeft:            lum = 4.0f; break;  // Horner anisocoria maximizes in dim light!
      case PupilClinicalPreset::Cn3PalsyRight:         lum = 140.0f; break; // CN III blown pupil maximizes in bright light!
    }
  }
  st.effective_luminance_cd_m2 = std::max(1e-5f, lum);

  // 1. Base Watson & Yellott (2012) binocular light-adapted diameter (with senile miosis!)
  const float d_base = watson_yellott_pupil_diameter_mm(st.effective_luminance_cd_m2, input.field_area_deg2, age_y, true);
  const float d_dark_22 = watson_yellott_pupil_diameter_mm(0.004f, input.field_area_deg2, 22.0f, true);
  const float d_dark_age = watson_yellott_pupil_diameter_mm(0.004f, input.field_area_deg2, age_y, true);
  st.senile_miosis_factor_01 = clamp01((d_dark_22 - d_dark_age) / std::max(1.0f, d_dark_22 - 3.6f));

  // 2. Near-response accommodative triad miosis (Kasthurirangan & Glasser 2005; decreases with presbyopia 45-68y)
  const float near_diopters = std::max(0.0f, (1.0f / std::max(0.14f, focus_m)) - 0.5f);
  const float presbyopia_keep = 1.0f - 0.72f * smoothstep01(42.0f, 68.0f, age_y);
  st.accommodative_delta_mm = -clampf(near_diopters * 0.24f * presbyopia_keep, 0.0f, 1.15f);

  // 3. Sympathetic arousal dilation (pain, fear, adrenaline, cognitive load — capped by age-dependent max aperture)
  const float age_dil_cap = clampf(8.25f - 0.042f * std::max(0.0f, age_y - 22.0f), 4.6f, 8.25f);
  const float symp_boost = symp * std::max(0.0f, age_dil_cap - d_base) * 0.74f;

  // 4. Spontaneous autonomic pupillary hippus (~0.45 Hz + 0.27 Hz quasi-periodic micro-oscillation)
  st.hippus_delta_mm = input.enable_hippus
      ? (0.085f * std::sin(2.0f * kPi * 0.45f * input.time_s) + 0.042f * std::sin(2.0f * kPi * 0.27f * input.time_s + 1.3f))
      : 0.0f;

  float d_l = d_base + st.accommodative_delta_mm + symp_boost + st.hippus_delta_mm;
  float d_r = d_l;
  float ptosis_l = 0.0f, ptosis_r = 0.0f;
  float sph_l = -1.0f, dil_l = -1.0f, sph_r = -1.0f, dil_r = -1.0f;

  // 5. Clinical pharmacological & neuro-ophthalmological syndromes
  switch (input.preset) {
    case PupilClinicalPreset::OpioidPinpoint:
      // Extreme central Edinger-Westphal parasympathetic miosis (~1.45-1.75 mm, suppresses hippus)
      d_l = d_r = clampf(1.58f - 0.004f * std::max(0.0f, age_y - 25.0f), 1.38f, 1.75f);
      sph_l = sph_r = 0.98f;
      dil_l = dil_r = 0.04f;
      st.hippus_delta_mm = 0.0f;
      break;
    case PupilClinicalPreset::AtropineMydriasis:
      // Complete muscarinic M3 sphincter paralysis -> fixed wide mydriasis (~7.9-8.4 mm young, ~6.4 mm 90y)
      d_l = d_r = clampf(8.35f - 0.026f * std::max(0.0f, age_y - 22.0f), 6.20f, 8.45f);
      sph_l = sph_r = 0.02f;
      dil_l = dil_r = 0.96f;
      st.hippus_delta_mm = 0.0f;
      break;
    case PupilClinicalPreset::HornerLeft:
      // Left oculosympathetic denervation: intact parasympathetic sphincter unopposed -> miotic Left + mild ptosis!
      d_l = clampf(std::min(d_base * 0.48f, 2.35f), 1.75f, 2.55f);
      d_r = clampf(d_base + symp_boost * 0.4f, 4.10f, age_dil_cap);
      ptosis_l = 0.22f;  // Classic ~1.8 mm Müller's muscle sympathetic droop
      sph_l = 0.84f; dil_l = 0.05f;
      break;
    case PupilClinicalPreset::Cn3PalsyRight:
      // Right oculomotor nerve parasympathetic palsy: unopposed sympathetic dilatator -> blown Right pupil + ptosis!
      d_l = clampf(d_base + st.accommodative_delta_mm, 2.20f, 3.60f);
      d_r = clampf(std::max(d_base + 3.8f, 7.65f - 0.020f * std::max(0.0f, age_y - 22.0f)), 6.0f, 8.20f);
      ptosis_r = 0.28f;  // Partial levator palpebrae superioris paresis (leaves blown pupil clinically inspectable)
      sph_r = 0.03f; dil_r = 0.92f;
      break;
    default:
      break;
  }

  if (input.physiologic_anisocoria && std::fabs(d_l - d_r) < 0.05f) {
    d_l += 0.20f;
    d_r -= 0.20f;
  }

  // Explicit per-eye manual CLI/UI overrides (mm or relative limbal radius)
  if (input.override_diameter_l_mm > 0.0f) d_l = input.override_diameter_l_mm;
  if (input.override_diameter_r_mm > 0.0f) d_r = input.override_diameter_r_mm;
  if (input.override_rel_radius_l > 0.0f) d_l = clampf(input.override_rel_radius_l, kMinRelR, kMaxRelR) * limbus_mm;
  if (input.override_rel_radius_r > 0.0f) d_r = clampf(input.override_rel_radius_r, kMinRelR, kMaxRelR) * limbus_mm;

  st.left  = build_eye_metrics(d_l, limbus_mm, ptosis_l, sph_l, dil_l);
  st.right = build_eye_metrics(d_r, limbus_mm, ptosis_r, sph_r, dil_r);
  st.anisocoria_mm = std::fabs(st.left.diameter_mm - st.right.diameter_mm);

  // PLR latency & asymmetric sphincter/dilatator dynamics (Bergamin & Kardon 2003)
  st.plr_latency_ms = 210.0f + 0.65f * std::max(0.0f, age_y - 20.0f);
  st.constriction_tau_s = 0.13f + 0.0012f * std::max(0.0f, age_y - 20.0f);
  st.redilation_tau_s = (input.preset == PupilClinicalPreset::HornerLeft) ? 1.85f : (0.62f + 0.0045f * std::max(0.0f, age_y - 20.0f));

  // Coaxial choroidal fundus retroreflection ("red-eye" optical reflex) emerges strongly when pupil >= 5.2 mm!
  const float max_rel_r = std::max(st.left.relative_radius_01, st.right.relative_radius_01);
  const float auto_fundus = smoothstep01(0.46f, 0.72f, max_rel_r) * 0.28f;
  st.fundus_reflex_01 = clamp01(std::max(auto_fundus, clamp01(input.coaxial_flash_01) * smoothstep01(0.28f, 0.68f, max_rel_r)));

  // Pack GPU uniform `uPupilState = (pupil_r_left, pupil_r_right, furrow_relief_01, fundus_reflex_01)`
  const float furrow_relief = clamp01(0.30f + 0.70f * std::max(st.left.contraction_furrow_01, st.right.contraction_furrow_01));
  st.shader_pupil_state = {
      st.left.relative_radius_01,
      st.right.relative_radius_01,
      furrow_relief,
      st.fundus_reflex_01,
  };
  return st;
}

PupilDynamicsState step_pupil_light_reflex(
    PupilPlrStepState& step_state,
    const BodyGenome& genome,
    const PupilDynamicsInput& target_input,
    float dt_s) noexcept {
  const float dt = clampf(dt_s, 0.0f, 0.5f);
  step_state.time_s += dt;
  PupilDynamicsInput ti = target_input;
  ti.time_s = step_state.time_s;
  const PupilDynamicsState tgt = evaluate_pupil_iris_dynamics(genome, ti);

  // Asymmetric 1st-order biomechanical ODE: fast M. sphincter pupillae constriction vs slower sympathetic redilation!
  auto advance_eye = [&](float cur_mm, float tgt_mm, float tau_c, float tau_d) -> float {
    const float tau = (tgt_mm < cur_mm) ? std::max(0.04f, tau_c) : std::max(0.10f, tau_d);
    const float alpha = 1.0f - std::exp(-dt / tau);
    return cur_mm + (tgt_mm - cur_mm) * alpha;
  };
  step_state.current_l_mm = advance_eye(step_state.current_l_mm, tgt.left.diameter_mm, tgt.constriction_tau_s, tgt.redilation_tau_s);
  step_state.current_r_mm = advance_eye(step_state.current_r_mm, tgt.right.diameter_mm, tgt.constriction_tau_s, tgt.redilation_tau_s);

  PupilDynamicsInput live_in = ti;
  live_in.override_diameter_l_mm = step_state.current_l_mm;
  live_in.override_diameter_r_mm = step_state.current_r_mm;
  return evaluate_pupil_iris_dynamics(genome, live_in);
}

}  // namespace bs::physiology
