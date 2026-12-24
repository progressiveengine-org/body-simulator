// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/respiratory_mechanics.h"

#include <algorithm>
#include <cmath>

#include "core/invariants.h"

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;

/// Severinghaus (1979) adult oxyhemoglobin dissociation curve with Bohr pH & temperature shift.
float severinghaus_sao2_pct(float pao2_mmhg, float ph, float temp_c) noexcept {
  const float p_safe = std::max(0.5f, pao2_mmhg);
  // Standard P50 = 26.8 mmHg at pH 7.40, 37 C; right-shift on acidosis or hyperthermia
  const float ph_factor = std::pow(10.0f, 0.48f * (ph - 7.40f));
  const float t_factor = std::pow(10.0f, -0.024f * (temp_c - 37.0f));
  const float p_eff = p_safe * ph_factor * t_factor;
  const float p3 = p_eff * p_eff * p_eff;
  const float denom = 23400.0f / (p3 + 150.0f * p_eff) + 1.0f;
  return std::clamp(100.0f / denom, 0.0f, 99.9f);
}

}  // namespace

const char* respiratory_phase_name(RespiratoryPhase p) noexcept {
  switch (p) {
    case RespiratoryPhase::EarlyInspiration:    return "Inspiration (Active Descent)";
    case RespiratoryPhase::PeakInspiration:     return "End-Inspiratory Peak";
    case RespiratoryPhase::EarlyExpiration:     return "Passive Elastic Expiration";
    case RespiratoryPhase::LateExpirationPause: return "End-Expiratory FRC Pause";
  }
  return "Inspiration (Active Descent)";
}

RespiratoryCycleState evaluate_respiratory_cycle(
    const BodyGenome& genome,
    const RespiratoryCycleInput& in) {
  RespiratoryCycleState st{};
  const float age = static_cast<float>(std::clamp(genome.age_years, kMinAdultAgeYears, kMaxAdultAgeYears));
  const float h_m = static_cast<float>(std::clamp(genome.height_m, 1.35, 2.25));
  const float h_cm = h_m * 100.0f;
  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age_01 = std::clamp((age - 23.0f) / 62.0f, 0.0f, 1.0f);

  // Normalized respiratory phase [0, 1) with physiological 1:1.7 I:E ratio (inspiration 0.00..0.37)
  float ph = std::fmod(in.respiration_phase_01, 1.0f);
  if (ph < 0.0f) ph += 1.0f;
  st.phase_01 = ph;

  // 1. GLI-2012 calibrated adult reference spirometry & static lung volumes
  //    Female 23y 1.74m -> FVC ~4.15 L, FEV1 ~3.55 L (85%), TLC ~5.35 L, FRC ~2.68 L, RV ~1.20 L
  //    Male   25y 1.78m -> FVC ~5.18 L, FEV1 ~4.35 L (84%), TLC ~6.60 L, FRC ~3.32 L, RV ~1.42 L
  //    Aging 23y -> 85y -> loss of elastic recoil raises RV (~+45%) while declining FVC & FEV1/FVC (~0.73)
  const float h_scale = std::pow(h_m / (is_male ? 1.78f : 1.74f), 2.35f);
  const float base_tlc = (is_male ? 6.55f : 5.25f) * h_scale;
  st.tlc_l = std::clamp(base_tlc * (1.0f - 0.055f * age_01), 2.8f, 9.5f);

  const float rv_frac = std::clamp((is_male ? 0.215f : 0.228f) + 0.145f * age_01, 0.18f, 0.44f);
  st.rv_l = st.tlc_l * rv_frac;
  st.fvc_l = std::max(1.2f, st.tlc_l - st.rv_l);

  const float ratio_base = (is_male ? 0.835f : 0.848f) - 0.115f * age_01;
  st.fev1_fvc_ratio = std::clamp(ratio_base, 0.58f, 0.92f);
  st.fev1_l = st.fvc_l * st.fev1_fvc_ratio;

  const float frc_frac = std::clamp(0.495f + 0.065f * age_01, 0.44f, 0.62f);
  st.frc_l = std::max(st.rv_l + 0.35f, st.tlc_l * frc_frac);
  st.ic_l = std::max(0.6f, st.tlc_l - st.frc_l);
  st.erv_l = std::max(0.25f, st.frc_l - st.rv_l);

  // Anatomical dead space ~2.2 mL/kg ideal lean body mass (calibrated to height & sex)
  const float ibw_kg = (is_male ? 50.0f : 45.5f) + 0.91f * std::max(0.0f, h_cm - 152.4f);
  st.anatomical_dead_space_ml = std::clamp(ibw_kg * 2.20f * (1.0f + 0.08f * age_01), 95.0f, 240.0f);

  // 2. Metabolic & voluntary effort coupling (rest 1.2 MET -> vigorous aerobic 14+ MET)
  const float mets = std::clamp(in.metabolic_mets, 0.8f, 18.0f);
  const float ex_01 = std::clamp((mets - 1.2f) / 12.0f, 0.0f, 1.0f);
  const float effort = std::clamp(in.breath_effort_01, 0.0f, 1.0f);

  const float rest_rr = is_male ? 13.0f : 14.0f;
  st.respiratory_rate_bpm = std::clamp(rest_rr + 28.0f * std::pow(ex_01, 0.85f) - 3.5f * effort, 6.0f, 52.0f);

  const float rest_vt_ml = (is_male ? 520.0f : 440.0f) * std::pow(h_m / (is_male ? 1.78f : 1.74f), 1.6f);
  const float max_vt_ml = st.ic_l * 1000.0f * 0.88f;
  const float ex_vt_ml = rest_vt_ml + (std::min(max_vt_ml, st.fvc_l * 560.0f) - rest_vt_ml) * std::pow(ex_01, 0.72f);
  st.tidal_volume_ml = std::clamp(ex_vt_ml + (max_vt_ml - ex_vt_ml) * effort, 220.0f, max_vt_ml);

  st.minute_ventilation_l_min = (st.respiratory_rate_bpm * st.tidal_volume_ml) * 0.001f;
  const float eff_vt_ml = std::max(60.0f, st.tidal_volume_ml - st.anatomical_dead_space_ml);
  st.alveolar_ventilation_l_min = (st.respiratory_rate_bpm * eff_vt_ml) * 0.001f;

  // 3. Smooth asymmetric tidal volume waveform V(phase) & instantaneous airflow dV/dt
  //    Inspiration: [0.00, 0.37] raised-cosine rise; Expiration: [0.37, 1.00] exponential elastic recoil!
  constexpr float kInspEnd = 0.37f;
  float vol_norm = 0.0f;   // 0 at FRC, 1 at peak inspiration
  float dvol_dph = 0.0f;   // dimensionless derivative d(vol_norm)/d(phase)
  if (ph < kInspEnd) {
    const float u = ph / kInspEnd;
    vol_norm = 0.5f - 0.5f * std::cos(kPi * u);
    dvol_dph = (0.5f * kPi / kInspEnd) * std::sin(kPi * u);
    st.phase = (u < 0.78f) ? RespiratoryPhase::EarlyInspiration : RespiratoryPhase::PeakInspiration;
  } else {
    const float u = (ph - kInspEnd) / (1.0f - kInspEnd);
    // Passive elastic recoil decays faster early then eases into end-expiratory FRC pause
    const float exp_curve = std::exp(-3.4f * u);
    const float e_end = std::exp(-3.4f);
    const float smooth_tail = 1.0f - u * u * (3.0f - 2.0f * u);
    vol_norm = std::clamp(((exp_curve - e_end) / (1.0f - e_end)) * 0.65f + smooth_tail * 0.35f, 0.0f, 1.0f);
    const float d_exp = (-3.4f * exp_curve / (1.0f - e_end)) / (1.0f - kInspEnd);
    const float d_sm = (-6.0f * u * (1.0f - u)) / (1.0f - kInspEnd);
    dvol_dph = d_exp * 0.65f + d_sm * 0.35f;
    st.phase = (u < 0.68f) ? RespiratoryPhase::EarlyExpiration : RespiratoryPhase::LateExpirationPause;
  }
  st.phase_name = respiratory_phase_name(st.phase);

  const float vt_l = st.tidal_volume_ml * 0.001f;
  const float cycle_sec = 60.0f / std::max(4.0f, st.respiratory_rate_bpm);
  st.current_lung_volume_l = std::clamp(st.frc_l + vt_l * vol_norm, st.rv_l, st.tlc_l);
  st.airflow_l_s = (vt_l * dvol_dph) / cycle_sec;

  // 4. Mechanical Compliance, Airway Resistance & Intrapleural/Alveolar Pressures (cmH2O)
  //    Static lung compliance increases slightly with age (~0.18 -> 0.25 L/cmH2O as elastin degrades)
  st.static_compliance_l_per_cmh2o =
      std::clamp((is_male ? 0.21f : 0.18f) * h_scale * (1.0f + 0.24f * age_01), 0.10f, 0.36f);
  st.airway_resistance_cmh2o_s_l =
      std::clamp((is_male ? 1.45f : 1.72f) * (1.0f + 0.18f * age_01) * (1.0f - 0.14f * vol_norm), 0.7f, 4.0f);

  st.alveolar_pressure_cmh2o = -st.airflow_l_s * st.airway_resistance_cmh2o_s_l;
  const float elastic_recoil_cmh2o = 4.8f + (vt_l * vol_norm) / std::max(0.08f, st.static_compliance_l_per_cmh2o);
  st.intrapleural_pressure_cmh2o = st.alveolar_pressure_cmh2o - elastic_recoil_cmh2o;
  st.transpulmonary_pressure_cmh2o = st.alveolar_pressure_cmh2o - st.intrapleural_pressure_cmh2o;

  // Peak diaphragm excursion (~15 mm quiet tidal -> ~58 mm deep vital capacity maneuver)
  const float vt_ratio = std::clamp(st.tidal_volume_ml / std::max(300.0f, rest_vt_ml), 0.4f, 4.5f);
  st.diaphragm_excursion_mm = std::clamp(15.0f * std::pow(vt_ratio, 0.88f), 6.0f, 65.0f);

  // 5. Alveolar Gas Equation & Severinghaus Arterial Oxygenation
  const float alt_m = std::clamp(in.altitude_m, -400.0f, 8850.0f);
  st.p_atm_mmhg = 760.0f * std::exp(-alt_m / 8434.0f);
  constexpr float kPh2oMmhg = 47.0f;
  const float fio2 = std::clamp(in.fio2_fraction, 0.12f, 1.0f);
  const float rq = 0.80f + 0.14f * ex_01;

  // Resting VCO2 ~200 mL/min scaled by METs; PaCO2 = (0.863 * VCO2_mL_min) / V_A_L_min
  const float vco2_ml_min = (is_male ? 215.0f : 185.0f) * (mets / 1.2f);
  st.paco2_arterial_mmhg = std::clamp((0.863f * vco2_ml_min) / std::max(1.2f, st.alveolar_ventilation_l_min), 18.0f, 75.0f);
  st.pao2_alveolar_mmhg = std::max(15.0f, fio2 * (st.p_atm_mmhg - kPh2oMmhg) - (st.paco2_arterial_mmhg / rq));

  // Clinical age-adjusted alveolar-arterial O2 gradient: normal upper bound ~(age/4 + 4), typical mean ~(age/5 + 3)
  st.aa_gradient_mmhg = std::clamp(3.2f + age * 0.21f + 4.0f * ex_01, 4.0f, 34.0f);
  st.pao2_arterial_mmhg = std::max(12.0f, st.pao2_alveolar_mmhg - st.aa_gradient_mmhg);

  st.sao2_pct = severinghaus_sao2_pct(st.pao2_arterial_mmhg, in.arterial_ph, in.body_temp_c);
  const float hb_g_dl = is_male ? (15.2f - 0.8f * age_01) : (13.6f - 0.5f * age_01);
  st.cao2_ml_per_dl = hb_g_dl * 1.34f * (st.sao2_pct * 0.01f) + 0.0031f * st.pao2_arterial_mmhg;

  const float q_l_min = std::max(1.5f, in.cardiac_output_l_min);
  st.vq_ratio = st.alveolar_ventilation_l_min / q_l_min;

  // 6. 3D Biomechanical Deformation Weights for Phase 4.2 Visceral Organ Engine
  const float amp_scale = std::clamp(std::pow(vt_ratio, 0.72f), 0.35f, 2.35f);
  st.lung_inflation_01 = vol_norm * amp_scale;
  st.diaphragm_descent_01 = vol_norm * std::clamp(st.diaphragm_excursion_mm / 16.0f, 0.4f, 2.5f);
  st.rib_pump_handle_01 = vol_norm * std::clamp(0.65f + 0.55f * ex_01 + 0.75f * effort, 0.0f, 2.2f);
  st.rib_bucket_handle_01 = vol_norm * std::clamp(0.75f + 0.50f * ex_01 + 0.80f * effort, 0.0f, 2.3f);
  st.bronchial_dilation_01 = std::clamp(vol_norm * (0.45f + 0.55f * effort), 0.0f, 1.5f);

  return st;
}

}  // namespace bs::physiology
