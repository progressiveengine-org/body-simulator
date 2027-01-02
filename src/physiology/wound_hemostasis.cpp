// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/wound_hemostasis.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kMmhgToPa = 133.3223874f;
constexpr float kMmhgToKpa = kMmhgToPa * 1.0e-3f;  // 0.1333223874 kPa per mmHg
constexpr float kHydrostaticMmhgPerM = 77.6f;      // rho = 1055 kg/m^3 at 1-G (matches systemic_hemodynamics.cpp)
constexpr float kPlasmaViscosity37PaS = 0.00125f;
constexpr float kSerousViscosityPaS = 0.00130f;

// Local 3D vector helper (explicitly omits unary negation per repo safety rules).
struct V3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

[[nodiscard]] inline float clampf(float v, float lo, float hi) noexcept {
  return std::clamp(v, lo, hi);
}

[[nodiscard]] inline float lerpf(float a, float b, float t) noexcept {
  const float u = clampf(t, 0.0f, 1.0f);
  return a + (b - a) * u;
}

[[nodiscard]] inline float smoothstepf(float edge0, float edge1, float x) noexcept {
  const float denom = edge1 - edge0;
  if (std::fabs(denom) < 1e-8f) {
    return (x >= edge1) ? 1.0f : 0.0f;
  }
  const float t = clampf((x - edge0) / denom, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

[[nodiscard]] inline std::array<float, 3> lerp_rgb(
    const std::array<float, 3>& a,
    const std::array<float, 3>& b,
    float t) noexcept {
  const float u = clampf(t, 0.0f, 1.0f);
  return {
      a[0] + (b[0] - a[0]) * u,
      a[1] + (b[1] - a[1]) * u,
      a[2] + (b[2] - a[2]) * u,
  };
}

[[nodiscard]] inline std::array<float, 3> normalize_dir(
    const std::array<float, 3>& raw) noexcept {
  const V3 v{raw[0], raw[1], raw[2]};
  const float len2 = v.x * v.x + v.y * v.y + v.z * v.z;
  if (!(len2 > 1e-12f) || !std::isfinite(len2)) {
    return {0.0f, 0.0f, 1.0f};
  }
  const float inv = 1.0f / std::sqrt(len2);
  return {v.x * inv, v.y * inv, v.z * inv};
}

// Physically calibrated Beer-Lambert linear RGB albedos across hemoglobin states:
// bright oxygenated arterial -> dermal capillary -> dark venous maroon -> polymerizing
// mahogany clot -> oxidized methemoglobin/hematin dried maroon-brown scab crust.
constexpr std::array<float, 3> kArterialBrightCrimson{0.46f, 0.018f, 0.015f};
constexpr std::array<float, 3> kCapillaryMediumCrimson{0.29f, 0.015f, 0.015f};
constexpr std::array<float, 3> kVenousDarkMaroon{0.135f, 0.011f, 0.017f};
constexpr std::array<float, 3> kClottingMahogany{0.070f, 0.011f, 0.010f};
constexpr std::array<float, 3> kDriedScabCrust{0.048f, 0.018f, 0.010f};
constexpr std::array<float, 3> kSerousPaleAmber{0.78f, 0.66f, 0.36f};

[[nodiscard]] inline std::array<float, 3> blood_albedo_from_spo2(float spo2_01) noexcept {
  const float s = clampf(spo2_01, 0.30f, 1.0f);
  if (s >= 0.84f) {
    return lerp_rgb(kCapillaryMediumCrimson, kArterialBrightCrimson, (s - 0.84f) / 0.13f);
  }
  if (s >= 0.68f) {
    return lerp_rgb(kVenousDarkMaroon, kCapillaryMediumCrimson, (s - 0.68f) / 0.16f);
  }
  return lerp_rgb(kClottingMahogany, kVenousDarkMaroon, (s - 0.35f) / 0.33f);
}

[[nodiscard]] inline float fibrin_gel_viscosity_pa_s(
    float base_blood_pa_s, float fibrin_01, float scab_dryness = 0.0f) noexcept {
  const float f = clampf(fibrin_01, 0.0f, 1.0f);
  const float dry = clampf(scab_dryness, 0.0f, 1.0f);
  // Exponential sol-gel polymerization (~0.004 Pa*s liquid blood -> ~28 Pa*s wet fibrin gel)
  // with further viscoelastic stiffening as outer fibrin desiccation concentrates the crust.
  return base_blood_pa_s * std::exp(8.85f * std::pow(f, 1.35f) + 1.45f * dry * f);
}

[[nodiscard]] inline float fibrin_extensional_relaxation_s(float fibrin_01, float scab_dryness) noexcept {
  const float f = clampf(fibrin_01, 0.0f, 1.0f);
  const float dry = clampf(scab_dryness, 0.0f, 1.0f);
  // Tacky fibrin spinnbarkeit peaks during wet/gel polymerization (tau_E ~ 0.28..0.34 s)
  // and diminishes as the outer crust hardens and desiccates.
  const float wet_tack = 0.004f + 0.32f * std::pow(f, 1.55f);
  return wet_tack * (1.0f - 0.72f * dry);
}

// 4-stratum cutaneous vascular depth model:
//   < 0.25 mm: avascular epidermis (scratches barely ooze unless papillary tips are grazed),
//   0.3..1.5 mm: papillary/reticular dermal capillary plexus (collagen-rich fast primary hemostasis),
//   1.4..5.0 mm: deep dermal / subcutaneous venous plexus (compliant steady dark-maroon flow),
//   >= 2.0 mm: subcutaneous / fascial muscular arterioles (high pulse transmission & jet spurt).
struct DepthStratumProfile {
  float perfusion_mult = 1.0f;
  float pulse_transmission = 0.88f;
  float tissue_turgor_mmhg = 0.0f;
  float collagen_tf_factor = 1.0f;
  float compression_trans = 1.0f;
};

[[nodiscard]] inline DepthStratumProfile evaluate_depth_stratum_profile(
    BleederVesselKind kind, float tissue_depth_mm) noexcept {
  DepthStratumProfile p{};
  const float d = clampf(tissue_depth_mm, 0.05f, 30.0f);
  // Boussinesq external compression transmission: ~100% through superficial dermis, attenuating in deep fascia.
  p.compression_trans = 1.0f / (1.0f + 0.015f * std::max(0.0f, d - 3.5f));
  // Mild interstitial fluid turgor counterpressure in intact dermis/subcutis (zero at epidermal nick).
  p.tissue_turgor_mmhg = 0.85f * smoothstepf(0.25f, 1.60f, d);

  if (kind == BleederVesselKind::Capillary) {
    // Epidermal scratch (< 0.25 mm) -> dermal papillary capillary ramp -> full plexus at 0.6..2.0 mm.
    const float epi_gate = 0.03f + 0.97f * smoothstepf(0.12f, 0.55f, d);
    const float deep_att = 1.0f - 0.18f * smoothstepf(2.5f, 8.0f, d);
    p.perfusion_mult = epi_gate * deep_att;
    p.collagen_tf_factor = 0.92f + 0.16f * smoothstepf(0.35f, 1.40f, d) * (1.0f - 0.45f * smoothstepf(2.2f, 6.0f, d));
    p.pulse_transmission = 0.022f;
  } else if (kind == BleederVesselKind::Venule) {
    // Superficial cuts (< 0.6 mm) rarely transect subcutaneous venules; deeper subcutis recruits larger veins.
    const float sub_gate = 0.05f + 0.95f * smoothstepf(0.18f, 1.05f, d);
    const float deep_gain = 1.0f + 0.22f * smoothstepf(2.4f, 9.0f, d);
    p.perfusion_mult = sub_gate * deep_gain;
    p.collagen_tf_factor = 1.0f - 0.12f * smoothstepf(2.8f, 10.0f, d);
    p.pulse_transmission = 0.012f;
  } else {
    // Cutaneous/subcutaneous muscular arterioles emerge past reticular dermis (>= 1.4 mm) and carry
    // progressively sharper pulsatile arterial spurt transmission at greater subcutaneous/fascial depth.
    const float art_gate = 0.06f + 0.94f * smoothstepf(0.25f, 1.45f, d);
    const float deep_gain = 1.0f + 0.24f * smoothstepf(3.2f, 12.0f, d);
    p.perfusion_mult = art_gate * deep_gain;
    p.collagen_tf_factor = 1.0f - 0.14f * smoothstepf(3.5f, 12.0f, d);
    p.pulse_transmission = lerpf(0.76f, 0.96f, smoothstepf(1.2f, 6.0f, d));
  }
  return p;
}

[[nodiscard]] inline float saturation_vapor_pressure_kpa(float temp_c) noexcept {
  const float tc = clampf(temp_c, -10.0f, 50.0f);
  return 0.61078f * std::exp((17.27f * tc) / (tc + 237.3f));
}

}  // namespace

const char* bleeder_vessel_kind_name(BleederVesselKind kind) noexcept {
  switch (kind) {
    case BleederVesselKind::Capillary:
      return "Capillary";
    case BleederVesselKind::Venule:
      return "Venule";
    case BleederVesselKind::Arteriole:
      return "Arteriole";
  }
  return "Capillary";
}

const char* wound_fluid_kind_name(WoundFluidKind kind) noexcept {
  switch (kind) {
    case WoundFluidKind::ArterialBlood:
      return "ArterialBlood";
    case WoundFluidKind::VenousBlood:
      return "VenousBlood";
    case WoundFluidKind::CapillaryBlood:
      return "CapillaryBlood";
    case WoundFluidKind::ClottingBlood:
      return "ClottingBlood";
    case WoundFluidKind::SerousExudate:
      return "SerousExudate";
  }
  return "CapillaryBlood";
}

const char* hemostasis_stage_name(HemostasisStage stage) noexcept {
  switch (stage) {
    case HemostasisStage::ActiveBleeding:
      return "ActiveBleeding";
    case HemostasisStage::Vasoconstriction:
      return "Vasoconstriction";
    case HemostasisStage::PlateletPlug:
      return "PlateletPlug";
    case HemostasisStage::FibrinClotting:
      return "FibrinClotting";
    case HemostasisStage::HemostasisAchieved:
      return "HemostasisAchieved";
    case HemostasisStage::ScabMaturing:
      return "ScabMaturing";
    case HemostasisStage::Rebleeding:
      return "Rebleeding";
  }
  return "ActiveBleeding";
}

float evaluate_arterial_pulse_waveform(float cardiac_phase_01) noexcept {
  if (!std::isfinite(cardiac_phase_01)) {
    return 0.0f;
  }
  float phi = cardiac_phase_01 - std::floor(cardiac_phase_01);
  if (phi < 0.0f) {
    phi += 1.0f;
  }

  // 1. Rapid systolic upstroke (0.00 -> 0.16): 0.0 -> 1.0
  if (phi < 0.16f) {
    const float u = phi / 0.16f;
    return std::pow(std::sin(0.5f * kPi * u), 1.45f);
  }
  // 2. Late systolic decline to aortic-valve dicrotic incisura (0.16 -> 0.34): 1.0 -> 0.36
  if (phi < 0.34f) {
    const float u = (phi - 0.16f) / 0.18f;
    return 0.36f + 0.64f * 0.5f * (1.0f + std::cos(kPi * u));
  }
  // 3. Dicrotic elastic recoil wave (0.34 -> 0.44): 0.36 -> peak ~0.48 -> 0.43
  if (phi < 0.44f) {
    const float u = (phi - 0.34f) / 0.10f;
    return 0.36f + 0.07f * u + 0.085f * std::sin(kPi * u);
  }
  // 4. Diastolic Windkessel exponential runoff (0.44 -> 1.00): 0.43 -> 0.00
  const float u = (phi - 0.44f) / 0.56f;
  const float exp_end = std::exp(-2.4f);
  const float num = std::exp(-2.4f * u) - exp_end;
  const float den = 1.0f - exp_end;
  return clampf(0.43f * (num / den), 0.0f, 1.0f);
}

float evaluate_blood_viscosity_pa_s(
    float hematocrit_01,
    float core_temp_c,
    float vessel_radius_mm) noexcept {
  const float hct = clampf(hematocrit_01, 0.15f, 0.65f);
  const float temp_c = clampf(core_temp_c, 28.0f, 42.0f);
  const float r_mm = std::max(0.004f, vessel_radius_mm);

  // Arrhenius-calibrated plasma temperature curve (~2.4%/C below 37 C) + Quemada/exponential hematocrit.
  const float inv_t_diff = (1.0f / (temp_c + 273.15f)) - (1.0f / 310.15f);
  const float temp_factor = clampf(std::exp(2250.0f * inv_t_diff), 0.80f, 1.48f);
  const float bulk_mu = kPlasmaViscosity37PaS * temp_factor * std::exp(2.71f * hct);

  // Pries-Secomb microvascular Fahraeus-Lindqvist apparent viscosity reduction (< 0.16 mm radius)
  // driven by the cell-free marginal plasma layer in dermal capillaries and arterioles.
  const float d_um = r_mm * 2000.0f;
  const float fl_cellfree = 0.68f + 0.32f * smoothstepf(14.0f, 300.0f, d_um);
  const float fl_factor = lerpf(1.0f, fl_cellfree, clampf(hct / 0.45f, 0.35f, 1.15f));
  return std::max(0.0012f, bulk_mu * fl_factor);
}

float evaluate_hagen_poiseuille_flow_ml_s(
    float delta_p_mmhg,
    float radius_mm,
    float viscosity_pa_s,
    float length_mm) noexcept {
  if (!(delta_p_mmhg > 0.0f) || !(radius_mm > 0.0f) || !(viscosity_pa_s > 0.0f) || !(length_mm > 0.0f)) {
    return 0.0f;
  }
  const double dp_pa = static_cast<double>(delta_p_mmhg) * static_cast<double>(kMmhgToPa);
  const double r_m = static_cast<double>(radius_mm) * 1.0e-3;
  const double l_m = static_cast<double>(length_mm) * 1.0e-3;
  const double mu = static_cast<double>(viscosity_pa_s);
  const double r2 = r_m * r_m;
  const double r4 = r2 * r2;
  const double q_m3_s = (static_cast<double>(kPi) * dp_pa * r4) / (8.0 * mu * l_m);
  return static_cast<float>(std::max(0.0, q_m3_s * 1.0e6));  // 1 m^3 = 1e6 mL
}

BleederSiteInput make_default_bleeder_site(
    BleederVesselKind kind,
    const std::array<float, 3>& position,
    const std::array<float, 3>& exit_direction,
    float elevation_above_heart_m) noexcept {
  BleederSiteInput out{};
  out.vessel_kind = kind;
  out.position = position;
  out.exit_direction = normalize_dir(exit_direction);
  out.elevation_above_heart_m = elevation_above_heart_m;
  out.local_perfusion_scale = 1.0f;

  switch (kind) {
    case BleederVesselKind::Capillary:
      out.vessel_radius_mm = 0.024f;
      out.segment_length_mm = 1.4f;
      out.microvessel_count = 20u;
      out.capillary_pressure_mmhg = 24.0f;
      out.tissue_depth_mm = 0.8f;
      break;
    case BleederVesselKind::Venule:
      out.vessel_radius_mm = 0.16f;
      out.segment_length_mm = 7.0f;
      out.microvessel_count = 1u;
      out.venous_pressure_mmhg = 12.0f;
      out.tissue_depth_mm = 1.8f;
      break;
    case BleederVesselKind::Arteriole:
      out.vessel_radius_mm = 0.11f;
      out.segment_length_mm = 8.0f;
      out.microvessel_count = 1u;
      out.arterial_pressure_ratio = 0.72f;
      out.tissue_depth_mm = 2.4f;
      break;
  }
  return out;
}

WoundHemostasisSolver::WoundHemostasisSolver(const WoundHemostasisConfig& config) noexcept
    : config_(config) {
  sanitize_config();
  update_baroreceptor_hemodynamics();
  refresh_coagulum_summary(evaluate_arterial_pulse_waveform(cardiac_phase_01_), 0.0f);
}

void WoundHemostasisSolver::sanitize_config() noexcept {
  config_.heart_rate_bpm = clampf(config_.heart_rate_bpm, 35.0f, 210.0f);
  config_.systolic_mmhg = clampf(config_.systolic_mmhg, 45.0f, 240.0f);
  config_.diastolic_mmhg = clampf(config_.diastolic_mmhg, 25.0f, config_.systolic_mmhg - 8.0f);
  if (!(config_.map_mmhg > 0.0f)) {
    config_.map_mmhg = config_.diastolic_mmhg + (config_.systolic_mmhg - config_.diastolic_mmhg) / 3.0f;
  } else {
    config_.map_mmhg = clampf(config_.map_mmhg, config_.diastolic_mmhg, config_.systolic_mmhg);
  }
  config_.central_venous_pressure_mmhg = clampf(config_.central_venous_pressure_mmhg, 0.5f, 22.0f);
  config_.total_blood_volume_ml = clampf(config_.total_blood_volume_ml, 2200.0f, 8000.0f);
  config_.hematocrit_01 = clampf(config_.hematocrit_01, 0.18f, 0.62f);
  config_.arterial_spo2_01 = clampf(config_.arterial_spo2_01, 0.65f, 1.0f);
  config_.venous_spo2_01 = clampf(config_.venous_spo2_01, 0.35f, config_.arterial_spo2_01 - 0.05f);
  config_.core_temp_c = clampf(config_.core_temp_c, 28.0f, 42.0f);

  config_.platelet_competency = clampf(config_.platelet_competency, 0.1f, 1.5f);
  config_.coagulation_factor = clampf(config_.coagulation_factor, 0.1f, 1.5f);
  config_.vasoconstriction_reactivity = clampf(config_.vasoconstriction_reactivity, 0.2f, 1.5f);

  config_.wound_cavity_volume_ml = clampf(config_.wound_cavity_volume_ml, 0.05f, 500.0f);
  config_.wound_surface_area_cm2 = clampf(config_.wound_surface_area_cm2, 0.05f, 400.0f);
  config_.ambient_humidity = clampf(config_.ambient_humidity, 0.05f, 1.0f);
  config_.ambient_temp_c = clampf(config_.ambient_temp_c, -10.0f, 50.0f);
  config_.gravity_g = clampf(config_.gravity_g, 0.0f, 3.0f);
  config_.external_compression_mmhg = clampf(config_.external_compression_mmhg, 0.0f, 350.0f);
  config_.elevation_offset_m = clampf(config_.elevation_offset_m, -2.0f, 2.0f);
  config_.max_substep_dt_s = clampf(config_.max_substep_dt_s, 0.005f, 1.0f);
}

void WoundHemostasisSolver::set_config(const WoundHemostasisConfig& config) noexcept {
  config_ = config;
  sanitize_config();
  update_baroreceptor_hemodynamics();
}

void WoundHemostasisSolver::set_external_compression_mmhg(float pressure_mmhg) noexcept {
  config_.external_compression_mmhg = clampf(pressure_mmhg, 0.0f, 350.0f);
}

void WoundHemostasisSolver::set_elevation_offset_m(float delta_h_m) noexcept {
  config_.elevation_offset_m = clampf(delta_h_m, -2.0f, 2.0f);
}

void WoundHemostasisSolver::set_systemic_hemodynamics(
    float heart_rate_bpm,
    float systolic_mmhg,
    float diastolic_mmhg,
    float cvp_mmhg) noexcept {
  config_.heart_rate_bpm = heart_rate_bpm;
  config_.systolic_mmhg = systolic_mmhg;
  config_.diastolic_mmhg = diastolic_mmhg;
  config_.map_mmhg = -1.0f;  // Recompute consistently from SBP/DBP
  config_.central_venous_pressure_mmhg = cvp_mmhg;
  sanitize_config();
  update_baroreceptor_hemodynamics();
}

void WoundHemostasisSolver::set_coagulation_profile(
    float platelet_competency,
    float coagulation_factor) noexcept {
  config_.platelet_competency = clampf(platelet_competency, 0.1f, 1.5f);
  config_.coagulation_factor = clampf(coagulation_factor, 0.1f, 1.5f);
}

void WoundHemostasisSolver::set_ambient_environment(
    float ambient_humidity,
    float ambient_temp_c) noexcept {
  config_.ambient_humidity = clampf(ambient_humidity, 0.05f, 1.0f);
  config_.ambient_temp_c = clampf(ambient_temp_c, -10.0f, 50.0f);
}

uint32_t WoundHemostasisSolver::add_bleeder_site(const BleederSiteInput& site) {
  VesselState v{};
  v.spec = site;
  if (v.spec.site_id == 0u) {
    v.spec.site_id = next_site_id_++;
  } else {
    next_site_id_ = std::max(next_site_id_, v.spec.site_id + 1u);
  }
  v.spec.exit_direction = normalize_dir(v.spec.exit_direction);
  v.spec.vessel_radius_mm = clampf(v.spec.vessel_radius_mm, 0.005f, 2.5f);
  v.spec.segment_length_mm = clampf(v.spec.segment_length_mm, 0.4f, 60.0f);
  v.spec.microvessel_count = std::max(1u, v.spec.microvessel_count);
  v.spec.local_perfusion_scale = clampf(v.spec.local_perfusion_scale, 0.1f, 3.0f);
  v.spec.elevation_above_heart_m = clampf(v.spec.elevation_above_heart_m, -2.0f, 2.0f);
  v.spec.arterial_pressure_ratio = clampf(v.spec.arterial_pressure_ratio, 0.35f, 0.98f);
  v.spec.venous_pressure_mmhg = clampf(v.spec.venous_pressure_mmhg, 3.0f, 40.0f);
  v.spec.capillary_pressure_mmhg = clampf(v.spec.capillary_pressure_mmhg, 10.0f, 45.0f);
  v.spec.tissue_depth_mm = clampf(v.spec.tissue_depth_mm, 0.1f, 30.0f);
  v.effective_radius_mm = v.spec.vessel_radius_mm;

  const float pulse = evaluate_arterial_pulse_waveform(cardiac_phase_01_);
  const VesselHydraulics h = evaluate_vessel_hydraulics(v, pulse);
  v.last_driving_pressure_mmhg = h.driving_pressure_mmhg;
  v.last_flow_ml_s = h.flow_rate_ml_s;
  v.last_exit_speed_m_s = h.exit_speed_m_s;
  v.initial_peak_flow_ml_s = std::max(1e-5f, h.flow_rate_ml_s);
  v.effective_radius_mm = h.effective_radius_mm;
  v.shear_washout_01 = h.shear_washout_01;

  vessels_.push_back(v);
  refresh_coagulum_summary(pulse, last_serous_flow_ml_s_);
  return v.spec.site_id;
}

void WoundHemostasisSolver::clear_bleeder_sites() noexcept {
  vessels_.clear();
  next_site_id_ = 1u;
  reset_simulation();
}

void WoundHemostasisSolver::reset_simulation() noexcept {
  sim_time_s_ = 0.0f;
  cardiac_phase_01_ = 0.0f;
  last_serous_flow_ml_s_ = 0.0f;
  coagulum_ = WoundCoagulumState{};
  update_baroreceptor_hemodynamics();

  const float pulse = evaluate_arterial_pulse_waveform(cardiac_phase_01_);
  for (auto& v : vessels_) {
    v.injury_age_s = 0.0f;
    v.vasoconstriction_01 = 0.0f;
    v.vc_reflex_gain = 1.0f;
    v.platelet_plug_01 = 0.0f;
    v.thrombin_activity_01 = 0.0f;
    v.fibrin_network_01 = 0.0f;
    v.effective_occlusion_01 = 0.0f;
    v.clot_tensile_strength_01 = 0.0f;
    v.rebleed_grace_s = 0.0f;
    v.bleeding_stopped = false;
    v.rebleeding_active = false;

    const VesselHydraulics h = evaluate_vessel_hydraulics(v, pulse);
    v.last_driving_pressure_mmhg = h.driving_pressure_mmhg;
    v.last_flow_ml_s = h.flow_rate_ml_s;
    v.last_exit_speed_m_s = h.exit_speed_m_s;
    v.initial_peak_flow_ml_s = std::max(1e-5f, h.flow_rate_ml_s);
    v.effective_radius_mm = h.effective_radius_mm;
    v.shear_washout_01 = h.shear_washout_01;
  }
  refresh_coagulum_summary(pulse, 0.0f);
}

void WoundHemostasisSolver::update_baroreceptor_hemodynamics() noexcept {
  const float tbv = std::max(2200.0f, config_.total_blood_volume_ml);
  const float loss_frac = clampf(coagulum_.total_blood_loss_ml / tbv, 0.0f, 0.65f);
  coagulum_.blood_loss_fraction_01 = loss_frac;

  // Baroreceptor compensation initiates above 10% total blood volume loss (ATLS Class I -> IV).
  float hr_delta = 0.0f;
  float map_delta = 0.0f;
  float sbp_drop_frac = 0.0f;
  float dbp_drop_frac = 0.0f;

  if (loss_frac > 0.10f) {
    const float excess_10 = clampf((loss_frac - 0.10f) / 0.35f, 0.0f, 1.0f);
    // Smooth baroreflex tachycardia (up to +68 bpm at 45% TBV loss).
    hr_delta = 68.0f * std::pow(excess_10, 0.92f);

    // Between 10% and 15%, sympathetic vasoconstriction nearly preserves MAP (-0..-2.5 mmHg).
    const float mild_comp = clampf((loss_frac - 0.10f) / 0.05f, 0.0f, 1.0f);
    map_delta = -2.5f * mild_comp;

    // Beyond 15% TBV loss, cardiac output falls and systolic/MAP progressively decompensate.
    if (loss_frac > 0.15f) {
      const float shock_u = clampf((loss_frac - 0.15f) / 0.30f, 0.0f, 1.0f);
      sbp_drop_frac = 0.52f * std::pow(shock_u, 1.15f);
      dbp_drop_frac = 0.42f * std::pow(shock_u, 1.20f);
    }
  }

  const float max_hr = 195.0f;
  const float eff_hr = clampf(config_.heart_rate_bpm + hr_delta, 35.0f, max_hr);
  const float eff_sbp = clampf(config_.systolic_mmhg * (1.0f - sbp_drop_frac) + map_delta * 0.9f, 42.0f, 240.0f);
  const float eff_dbp = clampf(
      config_.diastolic_mmhg * (1.0f - dbp_drop_frac) + map_delta * 0.8f,
      24.0f,
      std::max(26.0f, eff_sbp - 6.0f));
  const float eff_map = eff_dbp + (eff_sbp - eff_dbp) / 3.0f;

  coagulum_.hemodynamic_hr_delta_bpm = eff_hr - config_.heart_rate_bpm;
  coagulum_.hemodynamic_map_delta_mmhg = eff_map - config_.map_mmhg;
  coagulum_.effective_heart_rate_bpm = eff_hr;
  coagulum_.effective_systolic_mmhg = eff_sbp;
  coagulum_.effective_diastolic_mmhg = eff_dbp;
  coagulum_.effective_map_mmhg = eff_map;
}

WoundHemostasisSolver::VesselHydraulics WoundHemostasisSolver::evaluate_vessel_hydraulics(
    const VesselState& v,
    float pulse_01) const noexcept {
  VesselHydraulics out{};
  const DepthStratumProfile stratum = evaluate_depth_stratum_profile(v.spec.vessel_kind, v.spec.tissue_depth_mm);
  const float g_eff = config_.supine_posture ? 0.0f : config_.gravity_g;
  const float total_elev_m = clampf(v.spec.elevation_above_heart_m + config_.elevation_offset_m, -2.0f, 2.0f);
  // Negative elevation (below heart) increases local hydrostatic blood column pressure.
  const float hydro_mmhg = -kHydrostaticMmhgPerM * g_eff * total_elev_m;

  float p_in = 0.0f;
  float compliance_r_mult = 1.0f;

  if (v.spec.vessel_kind == BleederVesselKind::Arteriole) {
    const float pp = std::max(6.0f, coagulum_.effective_systolic_mmhg - coagulum_.effective_diastolic_mmhg);
    const float mean_local = coagulum_.effective_map_mmhg * v.spec.arterial_pressure_ratio;
    // Cutaneous/subcutaneous arterioles retain depth-dependent systemic pulse swing (systole vs diastole).
    const float local_pp = pp * v.spec.arterial_pressure_ratio * stratum.pulse_transmission;
    const float local_p_t = mean_local + (pulse_01 - 0.336f) * local_pp;
    p_in = std::max(10.0f, local_p_t + hydro_mmhg);
    // Elastic arteriolar distension during systolic pressure peak (~+4% lumen radius).
    compliance_r_mult = 1.0f + 0.042f * (pulse_01 - 0.336f);
  } else if (v.spec.vessel_kind == BleederVesselKind::Venule) {
    const float cvp_shift = config_.central_venous_pressure_mmhg - 4.5f;
    const float p_v0 = std::max(4.0f, v.spec.venous_pressure_mmhg + cvp_shift);
    const float ripple = 1.0f + stratum.pulse_transmission * (pulse_01 - 0.336f);
    if (hydro_mmhg >= 0.0f) {
      // Dependent limb: upright hydrostatic venous column distends compliant vein.
      p_in = (p_v0 + 0.92f * hydro_mmhg) * ripple;
      compliance_r_mult = 1.0f + 0.14f * clampf((p_in - p_v0) / 65.0f, 0.0f, 1.0f);
    } else {
      // Elevated limb: compliant-vein Starling waterfall collapse toward atmospheric pressure,
      // leaving only a low post-capillary residual driving pressure floor (~2 mmHg).
      const float drop = -hydro_mmhg;
      const float floor_p = 2.0f;
      p_in = (floor_p + (p_v0 - floor_p) / (1.0f + drop / std::max(4.0f, 0.65f * p_v0))) * ripple;
      const float collapse_u = clampf(drop / 40.0f, 0.0f, 1.0f);
      compliance_r_mult = 1.0f - 0.24f * collapse_u;
    }
  } else {
    // Dermal capillary bed: partial venoarteriolar myogenic autoregulation (dampens ~35% hydrostatic load).
    const float p_c0 = std::max(8.0f, v.spec.capillary_pressure_mmhg * clampf(coagulum_.effective_map_mmhg / 88.7f, 0.45f, 1.35f));
    const float ripple = 1.0f + stratum.pulse_transmission * (pulse_01 - 0.336f);
    const float eff_hydro = 0.65f * hydro_mmhg;
    if (eff_hydro >= 0.0f) {
      p_in = (p_c0 + eff_hydro) * ripple;
      compliance_r_mult = 1.0f + 0.05f * clampf(eff_hydro / 45.0f, 0.0f, 1.0f);
    } else {
      const float drop = -eff_hydro;
      const float floor_p = 4.5f;
      p_in = (floor_p + (p_c0 - floor_p) / (1.0f + drop / std::max(6.0f, 0.75f * p_c0))) * ripple;
      compliance_r_mult = 1.0f - 0.12f * clampf(drop / 35.0f, 0.0f, 1.0f);
    }
  }
  out.intraluminal_pressure_mmhg = p_in;

  // Direct manual pressure tamponade (explicit SI pressure_kPa -> Boussinesq depth transmission)
  // produces Starling collapsible-tube lumen buckling & transmural driving-pressure damping.
  const float pressure_kpa = config_.external_compression_mmhg * kMmhgToKpa;
  const float transmitted_kpa = pressure_kpa * stratum.compression_trans;
  const float p_ext_eff_mmhg = transmitted_kpa / kMmhgToKpa;
  float comp_r_mult = 1.0f;
  float dp_eff = std::max(0.0f, p_in - stratum.tissue_turgor_mmhg);
  if (p_ext_eff_mmhg > 0.0f) {
    const float ratio = p_ext_eff_mmhg / std::max(1.0f, p_in);
    if (v.spec.vessel_kind == BleederVesselKind::Arteriole) {
      // Muscular arteriolar wall resists low external pressure via Laplace hoop tension,
      // then collapses nonlinearly once transmitted pressure_kPa approaches mean arterial pressure.
      dp_eff = std::max(0.0f, p_in - 0.90f * p_ext_eff_mmhg - stratum.tissue_turgor_mmhg);
      const float art_buckle = std::pow(clampf(ratio, 0.0f, 1.25f), 1.15f);
      comp_r_mult = clampf(1.0f - 0.46f * art_buckle, 0.34f, 1.0f);
    } else {
      // Thin-walled capillaries and venules buckle readily under manual compression (50 mmHg ~ 6.67 kPa).
      dp_eff = std::max(0.0f, p_in - 0.96f * p_ext_eff_mmhg - stratum.tissue_turgor_mmhg);
      const float ven_buckle = std::pow(clampf(ratio, 0.0f, 1.15f), 0.92f);
      comp_r_mult = clampf(1.0f - 0.78f * ven_buckle, 0.10f, 1.0f);
    }
    out.tamponade_boost = 1.0f + 0.95f * clampf(ratio, 0.0f, 1.25f);
  }
  out.driving_pressure_mmhg = dp_eff;

  // Phase 1 reflex vasoconstriction radius reduction (strongest on muscular arterioles & precapillaries).
  float max_vc_frac = 0.28f;
  if (v.spec.vessel_kind == BleederVesselKind::Arteriole) {
    max_vc_frac = clampf(0.36f * config_.vasoconstriction_reactivity, 0.08f, 0.44f);
  } else if (v.spec.vessel_kind == BleederVesselKind::Capillary) {
    max_vc_frac = clampf(0.28f * config_.vasoconstriction_reactivity, 0.06f, 0.38f);
  } else {
    max_vc_frac = clampf(0.20f * config_.vasoconstriction_reactivity, 0.05f, 0.30f);
  }
  const float vc_r_mult = 1.0f - max_vc_frac * clampf(v.vasoconstriction_01, 0.0f, 1.0f);

  // Combined primary platelet plug (porous white thrombus) + secondary fibrin mesh (impermeable cross-linked seal).
  const float raw_occ = 0.36f * v.platelet_plug_01 + 0.84f * v.fibrin_network_01;
  const float eff_occ = v.bleeding_stopped ? 1.0f : clampf(raw_occ, 0.0f, 1.0f);

  const float r_eff_mm = (eff_occ >= 0.995f)
      ? 0.0f
      : std::max(0.0f, v.spec.vessel_radius_mm * compliance_r_mult * comp_r_mult * vc_r_mult * (1.0f - eff_occ));
  out.effective_radius_mm = r_eff_mm;

  const float base_mu = evaluate_blood_viscosity_pa_s(
      config_.hematocrit_01,
      config_.core_temp_c,
      std::max(0.005f, r_eff_mm > 0.0f ? r_eff_mm : v.spec.vessel_radius_mm));
  // Local intraluminal fibrin strands raise hydraulic drag progressively during Phase 3.
  const float lumen_mu = base_mu * (1.0f + 18.0f * v.fibrin_network_01 * v.fibrin_network_01);
  out.lumen_viscosity_pa_s = lumen_mu;

  if (r_eff_mm <= 1e-5f || dp_eff <= 1e-5f || v.bleeding_stopped) {
    out.flow_rate_ml_s = 0.0f;
    out.exit_speed_m_s = 0.0f;
    out.shear_washout_01 = 0.0f;
    return out;
  }

  const float single_q_ml_s = evaluate_hagen_poiseuille_flow_ml_s(
      dp_eff, r_eff_mm, lumen_mu, v.spec.segment_length_mm);
  const float eff_perf = v.spec.local_perfusion_scale * stratum.perfusion_mult;
  const float total_q_ml_s = single_q_ml_s * static_cast<float>(v.spec.microvessel_count) * eff_perf;
  out.flow_rate_ml_s = total_q_ml_s;

  // Orifice exit velocity v = Q_single / (pi * r_eff^2)
  const float r_m = r_eff_mm * 1.0e-3f;
  const float area_m2 = std::max(1e-12f, kPi * r_m * r_m);
  const float v_exit = (single_q_ml_s * 1.0e-6f * eff_perf) / area_m2;
  out.exit_speed_m_s = clampf(v_exit, 0.0f, 6.0f);

  // Hemodynamic washout index: large high-pressure arterial jets shear away nascent platelet plugs
  // unless damped by reflex vasoconstriction or direct manual tamponade.
  const float size_factor = clampf(v.spec.vessel_radius_mm / 0.14f, 0.15f, 3.5f);
  const float shear_metric = out.exit_speed_m_s * (0.35f + 0.65f * size_factor);
  out.shear_washout_01 = smoothstepf(0.45f, 2.20f, shear_metric);

  return out;
}

void WoundHemostasisSolver::substep_internal(float dt_s) noexcept {
  sim_time_s_ += dt_s;
  update_baroreceptor_hemodynamics();

  // Advance continuous cardiac phase cleanly without jumps when HR changes.
  const float beats_per_s = coagulum_.effective_heart_rate_bpm / 60.0f;
  cardiac_phase_01_ += dt_s * beats_per_s;
  cardiac_phase_01_ -= std::floor(cardiac_phase_01_);
  const float pulse_01 = evaluate_arterial_pulse_waveform(cardiac_phase_01_);

  const float plt_comp = config_.platelet_competency;
  const float coag_fac = config_.coagulation_factor;
  const float hypo_factor = clampf(1.0f - 0.09f * std::max(0.0f, 36.5f - config_.core_temp_c), 0.35f, 1.05f);
  const float hypo_plt = clampf(1.0f - 0.06f * std::max(0.0f, 36.5f - config_.core_temp_c), 0.45f, 1.02f);

  float step_blood_loss_ml = 0.0f;
  float step_clot_capture_ml = 0.0f;

  for (auto& v : vessels_) {
    v.injury_age_s += dt_s;
    if (v.rebleed_grace_s > 0.0f) {
      v.rebleed_grace_s = std::max(0.0f, v.rebleed_grace_s - dt_s);
    }

    const DepthStratumProfile stratum = evaluate_depth_stratum_profile(v.spec.vessel_kind, v.spec.tissue_depth_mm);
    const VesselHydraulics h = evaluate_vessel_hydraulics(v, pulse_01);
    v.last_driving_pressure_mmhg = h.driving_pressure_mmhg;
    v.last_flow_ml_s = h.flow_rate_ml_s;
    v.last_exit_speed_m_s = h.exit_speed_m_s;
    v.effective_radius_mm = h.effective_radius_mm;
    v.shear_washout_01 = h.shear_washout_01;
    v.initial_peak_flow_ml_s = std::max(v.initial_peak_flow_ml_s, h.flow_rate_ml_s);

    // Accumulate blood loss and wound-trough pooling/clot deposition for this substep.
    const float dv_ml = h.flow_rate_ml_s * dt_s;
    step_blood_loss_ml += dv_ml;
    const float current_fill = clampf(
        (coagulum_.clot_volume_ml + step_clot_capture_ml) / std::max(0.05f, config_.wound_cavity_volume_ml),
        0.0f,
        1.0f);
    const float cavity_capture = lerpf(0.84f, 0.25f, current_fill);
    const float clot_trap = 0.20f + 0.72f * (0.40f * v.platelet_plug_01 + 0.60f * v.fibrin_network_01);
    const float capture_frac = clampf(std::max(cavity_capture, clot_trap), 0.20f, 0.92f);
    step_clot_capture_ml += dv_ml * capture_frac;

    // --- Phase 1: Reflex Myogenic + Platelet TXA2/Serotonin Vasoconstriction (0..60 s peak) ---
    const float vc_onset = 1.0f - std::exp(-v.injury_age_s / 5.2f);
    const float vc_relax = 0.25f + 0.75f * std::exp(-std::max(0.0f, v.injury_age_s - 60.0f) / 145.0f);
    const float txa2_sustain = 0.14f * v.platelet_plug_01 * clampf(plt_comp, 0.2f, 1.2f) * vc_relax;
    const float vc_target = clampf(v.vc_reflex_gain * vc_onset * vc_relax + txa2_sustain, 0.0f, 1.0f);
    v.vasoconstriction_01 += (vc_target - v.vasoconstriction_01) * std::min(1.0f, dt_s / 2.5f);

    // --- Phase 2: Primary Hemostasis (vWF-GPIb adhesion & platelet plug, 15..240 s) ---
    float k_plt = 0.0140f;
    if (v.spec.vessel_kind == BleederVesselKind::Venule) {
      k_plt = 0.0115f;
    } else if (v.spec.vessel_kind == BleederVesselKind::Arteriole) {
      k_plt = 0.0095f;
    }
    const float plt_onset = v.rebleeding_active
        ? smoothstepf(2.0f, 10.0f, v.injury_age_s)
        : smoothstepf(5.0f, 18.0f, v.injury_age_s);
    // vWF catch-bond modestly boosts platelet capture at moderate dermal shear before severe washout strips it.
    const float vwf_catch = 1.0f + 0.14f * smoothstepf(0.08f, 0.36f, h.shear_washout_01) * (1.0f - smoothstepf(0.42f, 0.72f, h.shear_washout_01));
    const float plt_grow = k_plt * plt_comp * hypo_plt * stratum.collagen_tf_factor * vwf_catch * h.tamponade_boost *
                           plt_onset * (0.45f + 0.55f * v.platelet_plug_01) * (1.0f - v.platelet_plug_01) *
                           (1.0f - 0.88f * h.shear_washout_01);
    // Unstabilized platelet plugs erode under high shear or deficient secondary coagulation.
    const float coag_deficit = std::max(0.0f, 1.0f - coag_fac);
    const float plt_erode = (0.020f * h.shear_washout_01 + 0.0042f * coag_deficit) *
                            (1.0f - 0.88f * v.fibrin_network_01) * v.platelet_plug_01;
    v.platelet_plug_01 = clampf(v.platelet_plug_01 + dt_s * (plt_grow - plt_erode), 0.0f, 1.0f);

    // --- Phase 3: Secondary Hemostasis (TF-VIIa -> autocatalytic thrombin burst -> FXIIIa fibrin, 90..600 s) ---
    const float tf_onset = v.rebleeding_active
        ? smoothstepf(15.0f, 65.0f, v.injury_age_s)
        : smoothstepf(30.0f, 95.0f, v.injury_age_s);
    const float thrombin_burst = 1.0f + 0.24f * smoothstepf(0.14f, 0.52f, v.thrombin_activity_01) * v.platelet_plug_01;
    const float thrombin_target = clampf(
        tf_onset * stratum.collagen_tf_factor * thrombin_burst * (0.25f + 0.75f * v.platelet_plug_01) *
            std::pow(coag_fac, 1.25f) * hypo_factor * (1.0f - 0.70f * h.shear_washout_01),
        0.0f,
        1.28f);
    v.thrombin_activity_01 += (thrombin_target - v.thrombin_activity_01) * std::min(1.0f, dt_s / 38.0f);

    float k_fib = 0.0110f;
    if (v.spec.vessel_kind == BleederVesselKind::Venule) {
      k_fib = 0.0088f;
    } else if (v.spec.vessel_kind == BleederVesselKind::Arteriole) {
      k_fib = 0.0074f;
    }
    const float fib_grow = k_fib * v.thrombin_activity_01 * coag_fac * hypo_factor * h.tamponade_boost *
                           (0.35f + 0.65f * v.platelet_plug_01) * (1.0f - v.fibrin_network_01) *
                           (1.0f - 0.84f * h.shear_washout_01);
    const float fib_erode = 0.015f * h.shear_washout_01 * (1.0f - 0.65f * v.fibrin_network_01) * v.fibrin_network_01;
    v.fibrin_network_01 = clampf(v.fibrin_network_01 + dt_s * (fib_grow - fib_erode), 0.0f, 1.0f);

    // Combined hydraulic occlusion & definitive lumen sealing.
    v.effective_occlusion_01 = clampf(0.36f * v.platelet_plug_01 + 0.84f * v.fibrin_network_01, 0.0f, 1.0f);
    const bool seal_reached = (v.effective_occlusion_01 >= 0.992f) &&
                              (v.fibrin_network_01 >= 0.72f) &&
                              (h.shear_washout_01 < 0.45f);
    if (seal_reached) {
      v.bleeding_stopped = true;
      v.rebleeding_active = false;
      v.effective_occlusion_01 = 1.0f;
      v.last_flow_ml_s = 0.0f;
      v.last_exit_speed_m_s = 0.0f;
      v.effective_radius_mm = 0.0f;
    } else if (v.rebleeding_active && v.rebleed_grace_s <= 0.0f && v.fibrin_network_01 >= 0.42f) {
      // Transition cleanly from acute Rebleeding back into FibrinClotting as secondary repair takes hold.
      v.rebleeding_active = false;
    }

    // Mechanical clot tensile strength matures across FXIIIa cross-linking, retraction compaction & scab drying.
    const float surface_dry_contrib = 0.34f * coagulum_.scab_dryness * smoothstepf(0.4f, 4.0f, 4.5f - v.spec.tissue_depth_mm);
    const float retract_contrib = 0.08f * coagulum_.clot_retraction_01 * v.fibrin_network_01;
    v.clot_tensile_strength_01 = clampf(
        0.12f * v.platelet_plug_01 + 0.46f * std::pow(v.fibrin_network_01, 1.35f) + retract_contrib + surface_dry_contrib,
        0.0f,
        1.0f);
  }

  coagulum_.total_blood_loss_ml += step_blood_loss_ml;
  coagulum_.clot_volume_ml = std::min(
      config_.wound_cavity_volume_ml,
      coagulum_.clot_volume_ml + step_clot_capture_ml);

  // Aggregate wound fibrin maturity & active hemorrhagic flow for Phase 4 evolution.
  float mean_fibrin = 0.0f;
  float active_flow_ml_s = 0.0f;
  if (!vessels_.empty()) {
    for (const auto& v : vessels_) {
      mean_fibrin += v.fibrin_network_01;
      active_flow_ml_s += v.last_flow_ml_s;
    }
    mean_fibrin /= static_cast<float>(vessels_.size());
  }

  // --- Phase 4: Clot Retraction & Serous Exudate Weeping ---
  const float prev_retraction = coagulum_.clot_retraction_01;
  const float retract_drive = smoothstepf(0.45f, 0.80f, mean_fibrin) * clampf(plt_comp, 0.25f, 1.25f);
  const float retract_target = clampf(0.92f * retract_drive, 0.0f, 0.95f);
  if (retract_target > coagulum_.clot_retraction_01) {
    coagulum_.clot_retraction_01 += (retract_target - coagulum_.clot_retraction_01) * std::min(1.0f, dt_s / 240.0f);
  } else {
    coagulum_.clot_retraction_01 += (retract_target - coagulum_.clot_retraction_01) * std::min(1.0f, dt_s / 45.0f);
  }
  const float d_retract_dt = std::max(0.0f, (coagulum_.clot_retraction_01 - prev_retraction) / std::max(1e-5f, dt_s));

  // Contracting fibrin squeezes clear pale-amber serum out of the coagulum cavity.
  float serous_flow_ml_s = 0.0f;
  if (mean_fibrin >= 0.45f && coagulum_.scab_dryness < 0.88f) {
    const float squeeze_ml_s = d_retract_dt * std::max(0.05f, coagulum_.clot_volume_ml) * 0.30f;
    // Gentle inflammatory plasma transudate weeping around margins before full crust desiccation.
    const float edge_weep_ml_s = 0.00018f * std::min(config_.wound_surface_area_cm2, 12.0f) *
                                 smoothstepf(0.48f, 0.82f, mean_fibrin) *
                                 (0.35f + 0.65f * coagulum_.periwound_erythema) *
                                 (1.0f - coagulum_.scab_dryness);
    serous_flow_ml_s = squeeze_ml_s + edge_weep_ml_s;
    const float serous_dv = serous_flow_ml_s * dt_s;
    coagulum_.total_serous_exudate_ml += serous_dv;
    // Clot retraction slightly compacts clot volume as serum is expressed (capped to keep matrix intact).
    coagulum_.clot_volume_ml = std::max(0.0f, coagulum_.clot_volume_ml - squeeze_ml_s * dt_s * 0.45f);
  }

  // --- Phase 4: Tetens Vapor-Pressure Deficit (VPD) Scab Desiccation ---
  // Unperfused outer fibrin crust cools near ambient air (+2 C); evaporative drying scales with VPD.
  const float crust_temp_c = clampf(config_.ambient_temp_c + 2.0f, 12.0f, config_.core_temp_c);
  const float e_crust_kpa = saturation_vapor_pressure_kpa(crust_temp_c);
  const float e_air_kpa = config_.ambient_humidity * saturation_vapor_pressure_kpa(config_.ambient_temp_c);
  const float vpd = clampf((e_crust_kpa - e_air_kpa) / std::max(0.5f, e_crust_kpa), 0.08f, 1.0f);
  const float air_temp_mult = 0.72f + 0.28f * clampf((config_.ambient_temp_c - 10.0f) / 25.0f, 0.0f, 1.6f);
  const float wash_wetness = clampf(active_flow_ml_s / 0.0020f, 0.0f, 1.0f);
  if (wash_wetness > 0.25f) {
    // Active blood washout re-wets the surface crust.
    coagulum_.scab_dryness = std::max(0.0f, coagulum_.scab_dryness - dt_s * 0.04f * wash_wetness);
  } else if (mean_fibrin >= 0.35f) {
    const float area_factor = clampf(std::sqrt(config_.wound_surface_area_cm2 / 2.5f), 0.55f, 1.65f);
    const float dry_rate = 0.00160f * vpd * air_temp_mult * area_factor *
                           smoothstepf(0.35f, 0.78f, mean_fibrin) * (1.0f - wash_wetness);
    coagulum_.scab_dryness = clampf(coagulum_.scab_dryness + dt_s * dry_rate * (1.0f - coagulum_.scab_dryness), 0.0f, 1.0f);
  }

  // --- Phase 4: Periwound Inflammatory Response (Erythema Halo & Margin Edema) ---
  if (!vessels_.empty()) {
    const float trauma_scale = clampf(0.42f + 0.08f * static_cast<float>(vessels_.size()) +
                                      0.05f * std::min(coagulum_.total_blood_loss_ml, 6.0f),
                                      0.35f, 0.85f);
    const float inflamm_onset = smoothstepf(45.0f, 180.0f, sim_time_s_);
    const float ery_target = trauma_scale * inflamm_onset;
    const float edema_target_mm = (0.55f + 0.95f * trauma_scale) * smoothstepf(90.0f, 300.0f, sim_time_s_);
    coagulum_.periwound_erythema += (ery_target - coagulum_.periwound_erythema) * std::min(1.0f, dt_s / 360.0f);
    coagulum_.periwound_edema_mm += (edema_target_mm - coagulum_.periwound_edema_mm) * std::min(1.0f, dt_s / 480.0f);
  }

  last_serous_flow_ml_s_ = serous_flow_ml_s;
  update_baroreceptor_hemodynamics();
  refresh_coagulum_summary(pulse_01, serous_flow_ml_s);
}

void WoundHemostasisSolver::refresh_coagulum_summary(
    float pulse_01,
    float serous_flow_ml_s) noexcept {
  float inst_flow = 0.0f;
  float mean_vc = 0.0f;
  float mean_plt = 0.0f;
  float mean_fib = 0.0f;
  float mean_strength = 0.0f;
  float weighted_spo2 = 0.0f;
  float spo2_weight = 0.0f;
  bool any_rebleeding = false;
  bool all_sealed = !vessels_.empty();

  for (const auto& v : vessels_) {
    const VesselHydraulics h = evaluate_vessel_hydraulics(v, pulse_01);
    const float q = v.bleeding_stopped ? 0.0f : h.flow_rate_ml_s;
    inst_flow += q;
    mean_vc += v.vasoconstriction_01;
    mean_plt += v.platelet_plug_01;
    mean_fib += v.fibrin_network_01;
    mean_strength += v.clot_tensile_strength_01;

    float base_spo2 = 0.84f;
    if (v.spec.vessel_kind == BleederVesselKind::Arteriole) {
      base_spo2 = config_.arterial_spo2_01;
    } else if (v.spec.vessel_kind == BleederVesselKind::Venule) {
      base_spo2 = config_.venous_spo2_01;
    }
    const float w = std::max(1e-4f, q + 0.0005f);
    weighted_spo2 += base_spo2 * w;
    spo2_weight += w;

    if (v.rebleeding_active) {
      any_rebleeding = true;
    }
    if (!v.bleeding_stopped) {
      all_sealed = false;
    }
  }

  const float inv_n = vessels_.empty() ? 0.0f : (1.0f / static_cast<float>(vessels_.size()));
  mean_vc *= inv_n;
  mean_plt *= inv_n;
  mean_fib *= inv_n;
  mean_strength *= inv_n;

  coagulum_.instantaneous_flow_ml_s = inst_flow;
  coagulum_.serous_exudate_flow_ml_s = serous_flow_ml_s;
  coagulum_.clot_fill_fraction = clampf(
      coagulum_.clot_volume_ml / std::max(0.05f, config_.wound_cavity_volume_ml), 0.0f, 1.0f);
  coagulum_.fibrin_maturity = clampf(mean_fib, 0.0f, 1.0f);
  coagulum_.clot_tensile_strength_01 = clampf(mean_strength, 0.0f, 1.0f);
  coagulum_.all_vessels_sealed = vessels_.empty() ? true : all_sealed;

  const float base_mu = evaluate_blood_viscosity_pa_s(config_.hematocrit_01, config_.core_temp_c, 0.15f);
  coagulum_.pool_viscosity_pa_s = fibrin_gel_viscosity_pa_s(
      base_mu, coagulum_.fibrin_maturity, coagulum_.scab_dryness);
  coagulum_.pool_extensional_relaxation_s =
      fibrin_extensional_relaxation_s(coagulum_.fibrin_maturity, coagulum_.scab_dryness);

  // Coagulum optical color & surface roughness: wet glossy blood (~0.04) -> tacky gel (~0.17) -> matte maroon-brown scab (~0.70).
  const float avg_spo2 = (spo2_weight > 0.0f) ? (weighted_spo2 / spo2_weight) : 0.78f;
  const float aged_spo2 = lerpf(avg_spo2, 0.35f, clampf(0.65f * coagulum_.fibrin_maturity + 0.35f * coagulum_.scab_dryness, 0.0f, 1.0f));
  const auto wet_rgb = blood_albedo_from_spo2(aged_spo2);
  const float crust_blend = clampf(std::pow(coagulum_.scab_dryness, 0.85f), 0.0f, 1.0f);
  coagulum_.coagulum_albedo_rgb = lerp_rgb(wet_rgb, kDriedScabCrust, crust_blend);

  const float gel_roughness = 0.04f + 0.13f * std::pow(coagulum_.fibrin_maturity, 1.15f);
  coagulum_.coagulum_roughness = lerpf(gel_roughness, 0.70f, std::pow(coagulum_.scab_dryness, 0.85f));

  // Macroscopic hemostasis stage classification.
  if (vessels_.empty()) {
    coagulum_.hemostasis_stage = HemostasisStage::HemostasisAchieved;
  } else if (any_rebleeding && inst_flow > 1e-5f) {
    coagulum_.hemostasis_stage = HemostasisStage::Rebleeding;
  } else if (all_sealed) {
    if (coagulum_.scab_dryness >= 0.16f || coagulum_.clot_retraction_01 >= 0.38f) {
      coagulum_.hemostasis_stage = HemostasisStage::ScabMaturing;
    } else {
      coagulum_.hemostasis_stage = HemostasisStage::HemostasisAchieved;
    }
  } else if (mean_fib >= 0.24f) {
    coagulum_.hemostasis_stage = HemostasisStage::FibrinClotting;
  } else if (mean_plt >= 0.18f) {
    coagulum_.hemostasis_stage = HemostasisStage::PlateletPlug;
  } else if (mean_vc >= 0.20f) {
    coagulum_.hemostasis_stage = HemostasisStage::Vasoconstriction;
  } else {
    coagulum_.hemostasis_stage = HemostasisStage::ActiveBleeding;
  }
}

WoundFluidEmissionPacket WoundHemostasisSolver::build_emission_packet(
    const VesselState& v,
    float pulse_01,
    float site_serous_ml_s) const noexcept {
  WoundFluidEmissionPacket pkt{};
  pkt.site_id = v.spec.site_id;
  pkt.vessel_kind = v.spec.vessel_kind;
  pkt.position = v.spec.position;
  pkt.exit_direction = v.spec.exit_direction;
  pkt.bleeding_stopped = v.bleeding_stopped;

  const VesselHydraulics h = evaluate_vessel_hydraulics(v, pulse_01);
  pkt.driving_pressure_mmhg = h.driving_pressure_mmhg;

  // When active bleeding has ceased and clot retraction expresses serum, emit pale-amber SerousExudate.
  if (v.bleeding_stopped) {
    pkt.orifice_radius_m = v.spec.vessel_radius_mm * 1.0e-3f * 0.4f;
    if (site_serous_ml_s > 1e-7f) {
      pkt.fluid_kind = WoundFluidKind::SerousExudate;
      pkt.is_serous_exudate = true;
      pkt.flow_rate_ml_s = site_serous_ml_s;
      pkt.exit_speed_m_s = clampf(site_serous_ml_s * 0.08f, 0.0005f, 0.02f);
      pkt.effective_viscosity_pa_s = kSerousViscosityPaS;
      pkt.extensional_relaxation_s = 0.002f;
      pkt.oxygenation_spo2 = 0.0f;
      pkt.linear_albedo_rgb = kSerousPaleAmber;
      pkt.optical_roughness = 0.035f;
    } else {
      pkt.fluid_kind = WoundFluidKind::ClottingBlood;
      pkt.is_serous_exudate = false;
      pkt.flow_rate_ml_s = 0.0f;
      pkt.exit_speed_m_s = 0.0f;
      pkt.effective_viscosity_pa_s = coagulum_.pool_viscosity_pa_s;
      pkt.extensional_relaxation_s = coagulum_.pool_extensional_relaxation_s;
      pkt.oxygenation_spo2 = 0.35f;
      pkt.linear_albedo_rgb = coagulum_.coagulum_albedo_rgb;
      pkt.optical_roughness = coagulum_.coagulum_roughness;
    }
    return pkt;
  }

  pkt.orifice_radius_m = h.effective_radius_mm * 1.0e-3f;
  pkt.flow_rate_ml_s = h.flow_rate_ml_s;
  pkt.exit_speed_m_s = h.exit_speed_m_s;
  pkt.is_serous_exudate = false;

  float base_spo2 = 0.84f;
  WoundFluidKind fresh_kind = WoundFluidKind::CapillaryBlood;
  if (v.spec.vessel_kind == BleederVesselKind::Arteriole) {
    base_spo2 = config_.arterial_spo2_01;
    fresh_kind = WoundFluidKind::ArterialBlood;
  } else if (v.spec.vessel_kind == BleederVesselKind::Venule) {
    base_spo2 = config_.venous_spo2_01;
    fresh_kind = WoundFluidKind::VenousBlood;
  }

  const bool is_clotting = (v.fibrin_network_01 >= 0.34f);
  pkt.fluid_kind = is_clotting ? WoundFluidKind::ClottingBlood : fresh_kind;

  // Viscosity and viscoelastic tackiness track local fibrin polymerization & crust desiccation.
  const float base_mu = evaluate_blood_viscosity_pa_s(
      config_.hematocrit_01, config_.core_temp_c, std::max(0.01f, h.effective_radius_mm));
  pkt.effective_viscosity_pa_s = fibrin_gel_viscosity_pa_s(
      base_mu, v.fibrin_network_01, 0.35f * coagulum_.scab_dryness);
  pkt.extensional_relaxation_s = fibrin_extensional_relaxation_s(v.fibrin_network_01, coagulum_.scab_dryness);

  // Oxygenation shifts downward as blood slows and gels into dark clotting blood -> maroon-brown crust.
  const float deox_u = clampf(0.70f * v.fibrin_network_01 + 0.25f * coagulum_.scab_dryness, 0.0f, 1.0f);
  pkt.oxygenation_spo2 = lerpf(base_spo2, 0.35f, deox_u);
  const auto wet_rgb = blood_albedo_from_spo2(pkt.oxygenation_spo2);
  pkt.linear_albedo_rgb = lerp_rgb(wet_rgb, kDriedScabCrust, 0.45f * coagulum_.scab_dryness);

  const float gel_rough = 0.04f + 0.13f * std::pow(v.fibrin_network_01, 1.15f);
  pkt.optical_roughness = lerpf(gel_rough, 0.70f, 0.50f * coagulum_.scab_dryness);
  return pkt;
}

WoundHemostasisFrame WoundHemostasisSolver::step(float dt_s) {
  if (std::isfinite(dt_s) && dt_s > 0.0f) {
    const float max_sub = config_.max_substep_dt_s;
    const uint32_t n_steps = std::max(1u, static_cast<uint32_t>(std::ceil(dt_s / max_sub)));
    const float sub_dt = dt_s / static_cast<float>(n_steps);
    for (uint32_t i = 0u; i < n_steps; ++i) {
      substep_internal(sub_dt);
    }
  }
  return evaluate_current_frame();
}

WoundHemostasisFrame WoundHemostasisSolver::evaluate_current_frame() const {
  WoundHemostasisFrame frame{};
  frame.simulation_time_s = sim_time_s_;
  frame.cardiac_phase_01 = cardiac_phase_01_;
  frame.arterial_pulse_01 = evaluate_arterial_pulse_waveform(cardiac_phase_01_);
  frame.coagulum = coagulum_;
  frame.emissions.reserve(vessels_.size());

  size_t sealed_count = 0u;
  for (const auto& v : vessels_) {
    if (v.bleeding_stopped) {
      ++sealed_count;
    }
  }
  const float per_sealed_serous = (sealed_count > 0u)
      ? (last_serous_flow_ml_s_ / static_cast<float>(sealed_count))
      : 0.0f;

  for (const auto& v : vessels_) {
    frame.emissions.push_back(build_emission_packet(
        v, frame.arterial_pulse_01, v.bleeding_stopped ? per_sealed_serous : 0.0f));
  }
  return frame;
}

bool WoundHemostasisSolver::apply_mechanical_disruption(float strain_or_wipe_intensity) noexcept {
  const float stress = clampf(strain_or_wipe_intensity, 0.0f, 2.0f);
  if (stress <= 0.05f || vessels_.empty()) {
    return false;
  }

  bool disrupted_any = false;
  for (auto& v : vessels_) {
    // Yield threshold scales with current clot tensile strength (weak early, strong when mature/dried).
    const float yield_threshold = 0.20f + 0.72f * v.clot_tensile_strength_01;
    if (stress <= yield_threshold) {
      continue;
    }

    // Brittle-viscoelastic clot avulsion: once stress exceeds tensile yield, the plug tears open.
    const float over = clampf(
        (stress - yield_threshold) / std::max(0.12f, 1.0f - yield_threshold),
        0.0f,
        1.0f);
    const float tear_frac = clampf(0.45f + 0.50f * std::pow(over, 0.70f), 0.45f, 0.95f);
    const float fib_keep = clampf(1.0f - tear_frac, 0.04f, 0.55f);
    const float plt_keep = clampf(1.0f - 0.85f * tear_frac, 0.10f, 0.62f);

    v.fibrin_network_01 *= fib_keep;
    v.platelet_plug_01 *= plt_keep;
    v.thrombin_activity_01 *= clampf(1.0f - 0.50f * tear_frac, 0.25f, 0.80f);
    v.effective_occlusion_01 = clampf(0.36f * v.platelet_plug_01 + 0.84f * v.fibrin_network_01, 0.0f, 1.0f);

    // Secondary myogenic reflex is weaker than initial trauma reflex.
    v.injury_age_s = 0.0f;
    v.vc_reflex_gain = 0.55f;
    v.vasoconstriction_01 = std::min(v.vasoconstriction_01, 0.18f);

    v.bleeding_stopped = false;
    v.rebleeding_active = true;
    v.rebleed_grace_s = 35.0f;
    disrupted_any = true;
  }

  if (disrupted_any) {
    // Cracking/wiping disturbs outer scab crust and removes part of the surface coagulum.
    coagulum_.scab_dryness *= clampf(1.0f - 0.75f * std::min(stress, 1.0f), 0.10f, 0.85f);
    coagulum_.clot_retraction_01 *= 0.35f;
    coagulum_.clot_volume_ml *= clampf(1.0f - 0.40f * std::min(stress, 1.0f), 0.35f, 0.90f);
    last_serous_flow_ml_s_ = 0.0f;
    refresh_coagulum_summary(evaluate_arterial_pulse_waveform(cardiac_phase_01_), 0.0f);
  }
  return disrupted_any;
}

std::vector<VesselHemostasisSnapshot> WoundHemostasisSolver::vessel_snapshots() const {
  std::vector<VesselHemostasisSnapshot> out;
  out.reserve(vessels_.size());
  for (const auto& v : vessels_) {
    VesselHemostasisSnapshot s{};
    s.site_id = v.spec.site_id;
    s.vessel_kind = v.spec.vessel_kind;
    s.vasoconstriction_01 = v.vasoconstriction_01;
    s.platelet_plug_01 = v.platelet_plug_01;
    s.thrombin_activity_01 = v.thrombin_activity_01;
    s.fibrin_network_01 = v.fibrin_network_01;
    s.effective_occlusion_01 = v.effective_occlusion_01;
    s.clot_tensile_strength_01 = v.clot_tensile_strength_01;
    s.shear_washout_01 = v.shear_washout_01;
    s.effective_radius_mm = v.effective_radius_mm;
    s.flow_rate_ml_s = v.last_flow_ml_s;
    s.bleeding_stopped = v.bleeding_stopped;
    s.rebleeding_active = v.rebleeding_active;
    out.push_back(s);
  }
  return out;
}

}  // namespace bs::physiology
