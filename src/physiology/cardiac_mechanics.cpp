// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/cardiac_mechanics.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

float smoothstep(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

float gauss(float x, float mu, float sigma) noexcept {
  const float d = (x - mu) / std::max(1e-5f, sigma);
  return std::exp(-0.5f * d * d);
}

}  // namespace

const char* wiggers_phase_name(WiggersPhase p) noexcept {
  switch (p) {
    case WiggersPhase::AtrialSystole: return "Atrial Systole";
    case WiggersPhase::IsovolumetricContraction: return "Isovolumetric Contraction";
    case WiggersPhase::RapidEjection: return "Rapid Ejection";
    case WiggersPhase::ReducedEjection: return "Reduced Ejection";
    case WiggersPhase::IsovolumetricRelaxation: return "Isovolumetric Relaxation";
    case WiggersPhase::RapidPassiveFilling: return "Rapid Passive Filling";
    case WiggersPhase::Diastasis: return "Diastasis";
  }
  return "Diastasis";
}

CardiacCycleState evaluate_cardiac_cycle(
    const BodyGenome& genome,
    const CardiacCycleInput& in) {
  CardiacCycleState out{};
  const float age = std::clamp(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float male_f = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float h_m = std::clamp(static_cast<float>(genome.height_m), 1.40f, 2.20f);
  const float age_01 = clamp01((age - 23.0f) / 62.0f);

  // Wrap phase cleanly to [0, 1)
  float ph = std::fmod(in.cardiac_phase_01, 1.0f);
  if (ph < 0.0f) ph += 1.0f;
  out.phase_01 = ph;

  // Couple directly with systemic hemodynamics / baroreflex / ATLS shock model
  const auto hemo = evaluate_hemodynamics_and_survival(genome, in.hemo);

  // Mild respiratory sinus arrhythmia (~+-3% HR modulation, stronger in young healthy adults)
  const float resp = std::fmod(std::max(0.0f, in.respiration_phase_01), 1.0f);
  const float insp_01 = std::sin(kPi * std::min(1.0f, resp * 2.0f));
  const float rsa_amp = 0.032f * (1.0f - 0.65f * age_01);
  const float hr = std::clamp(hemo.heart_rate_bpm * (1.0f + rsa_amp * (insp_01 - 0.35f)), 42.0f, 205.0f);
  out.heart_rate_bpm = hr;
  out.rr_interval_ms = 60000.0f / hr;
  out.systolic_bp_mmhg = hemo.systolic_bp_mmhg;
  out.diastolic_bp_mmhg = hemo.diastolic_bp_mmhg;

  // Clinical adult CMR-calibrated cardiac mass & EDV/ESV scaling (Salton JACC 2002, Kawel-Boehm JCMR 2015)
  const float smmi = static_cast<float>(genome.metabolic.skeletal_muscle_mass_index);
  const float bsa_scale = std::clamp(std::pow(h_m / 1.74f, 1.85f) * (0.94f + 0.06f * smmi / 7.5f),
                                     0.72f, 1.55f);
  out.lv_mass_g = (98.0f + 38.0f * male_f) * bsa_scale * (1.0f + 0.11f * age_01);
  out.total_heart_mass_g = (248.0f + 67.0f * male_f) * bsa_scale * (1.0f + 0.08f * age_01);

  // Compute physiologically consistent EDV, ESV, SV, EF, CO calibrated to Kawel-Boehm (JCMR 2015) CMR norms
  const float ex_01 = clamp01((in.hemo.activity_mets - 1.0f) / 9.0f);
  const float base_ef = std::clamp(0.642f - 0.032f * age_01 + 0.065f * ex_01 - 0.20f * hemo.blood_loss_fraction,
                                   0.42f, 0.76f);
  const float cmr_edv = (114.0f + 32.0f * male_f) * bsa_scale * (1.0f - 0.06f * age_01);
  const float preload_fac = std::clamp(1.0f - 0.68f * hemo.blood_loss_fraction + (in.hemo.supine_posture ? 0.05f : 0.0f),
                                       0.42f, 1.15f);
  out.lv_edv_ml = std::max(55.0f, cmr_edv * preload_fac);
  out.stroke_volume_ml = out.lv_edv_ml * base_ef;
  out.lv_esv_ml = std::max(18.0f, out.lv_edv_ml - out.stroke_volume_ml);
  out.ejection_fraction_pct = 100.0f * out.stroke_volume_ml / std::max(1e-3f, out.lv_edv_ml);
  out.cardiac_output_l_min = (out.stroke_volume_ml * out.heart_rate_bpm) * 0.001f;

  // Canonical 7 Wiggers phase boundaries (systolic fraction lengthens gently at higher HR!)
  const float hr_f = clamp01((hr - 60.0f) / 110.0f);
  const float t_as_end  = 0.11f;
  const float t_ivc_end = t_as_end + 0.055f - 0.010f * hr_f;
  const float t_rej_end = t_ivc_end + 0.140f + 0.035f * hr_f;
  const float t_red_end = t_rej_end + 0.130f + 0.030f * hr_f;
  const float t_ivr_end = t_red_end + 0.075f - 0.010f * hr_f;
  const float t_rpf_end = t_ivr_end + 0.200f - 0.055f * hr_f;

  if (ph < t_as_end)        out.phase = WiggersPhase::AtrialSystole;
  else if (ph < t_ivc_end)  out.phase = WiggersPhase::IsovolumetricContraction;
  else if (ph < t_rej_end)  out.phase = WiggersPhase::RapidEjection;
  else if (ph < t_red_end)  out.phase = WiggersPhase::ReducedEjection;
  else if (ph < t_ivr_end)  out.phase = WiggersPhase::IsovolumetricRelaxation;
  else if (ph < t_rpf_end)  out.phase = WiggersPhase::RapidPassiveFilling;
  else                      out.phase = WiggersPhase::Diastasis;
  out.phase_name = wiggers_phase_name(out.phase);

  // Atrial kick fraction increases with age (stiffer aged ventricle relies more on atrial systole: 18% -> 32%)
  const float atrial_kick_frac = 0.18f + 0.14f * age_01;
  const float pre_kick_vol = out.lv_edv_ml - out.stroke_volume_ml * atrial_kick_frac;

  // Instantaneous LV volume & ventricular contraction fraction [0 = EDV, 1 = ESV]
  float v_lv = out.lv_edv_ml;
  if (ph < t_as_end) {
    const float u = smoothstep(0.0f, t_as_end, ph);
    v_lv = pre_kick_vol + (out.lv_edv_ml - pre_kick_vol) * u;
  } else if (ph < t_ivc_end) {
    v_lv = out.lv_edv_ml;
  } else if (ph < t_rej_end) {
    const float u = smoothstep(t_ivc_end, t_rej_end, ph);
    v_lv = out.lv_edv_ml - out.stroke_volume_ml * 0.76f * u;
  } else if (ph < t_red_end) {
    const float u = smoothstep(t_rej_end, t_red_end, ph);
    v_lv = (out.lv_edv_ml - out.stroke_volume_ml * 0.76f) - out.stroke_volume_ml * 0.24f * u;
  } else if (ph < t_ivr_end) {
    v_lv = out.lv_esv_ml;
  } else if (ph < t_rpf_end) {
    const float u = smoothstep(t_ivr_end, t_rpf_end, ph);
    const float passive_fill = (pre_kick_vol - out.lv_esv_ml) * 0.84f;
    v_lv = out.lv_esv_ml + passive_fill * u;
  } else {
    const float u = smoothstep(t_rpf_end, 1.0f, ph);
    const float rpf_end_v = out.lv_esv_ml + (pre_kick_vol - out.lv_esv_ml) * 0.84f;
    v_lv = rpf_end_v + (pre_kick_vol - rpf_end_v) * u;
  }
  out.lv_volume_ml = v_lv;
  out.rv_volume_ml = v_lv * 1.04f;

  // Mechanical contraction scalars [0..1]
  const float vent_c = clamp01((out.lv_edv_ml - v_lv) / std::max(1.0f, out.stroke_volume_ml));
  const float ivc_tension = (ph >= t_as_end && ph < t_ivc_end)
                                ? 0.12f * smoothstep(t_as_end, t_ivc_end, ph)
                                : 0.0f;
  out.ventricular_contraction_01 = clamp01(std::max(vent_c, ivc_tension));
  out.atrial_contraction_01 = gauss(ph, t_as_end * 0.56f, 0.032f);

  const float base_la = (46.0f + 9.0f * male_f) * bsa_scale;
  out.la_volume_ml = base_la * (0.82f + 0.34f * vent_c - 0.24f * out.atrial_contraction_01);
  out.ra_volume_ml = out.la_volume_ml * 1.05f;

  // 6-compartment physiological pressures (mmHg)
  const float p_sys = out.systolic_bp_mmhg;
  const float p_dia = out.diastolic_bp_mmhg;
  const float p_edp = 7.5f + 2.5f * age_01;

  // Left Atrial pressure (a-wave at atrial systole, c-wave at AV valve bulge, v-wave venous filling before mitral open)
  out.la_pressure_mmhg = 5.5f + 6.5f * gauss(ph, t_as_end * 0.62f, 0.028f)
                              + 2.4f * gauss(ph, t_ivc_end * 0.92f, 0.018f)
                              + 5.2f * gauss(ph, t_ivr_end * 0.98f, 0.045f);
  out.ra_cvp_mmhg = std::max(1.5f, out.la_pressure_mmhg * 0.52f);

  // Left Ventricular pressure (peak LV pressure = P_sys + 2.5 mmHg physiological aortic gradient)
  const float p_lv_peak = p_sys + 2.5f;
  if (ph < t_as_end) {
    out.lv_pressure_mmhg = p_edp + 4.0f * gauss(ph, t_as_end * 0.68f, 0.028f);
  } else if (ph < t_ivc_end) {
    const float u = smoothstep(t_as_end, t_ivc_end, ph);
    out.lv_pressure_mmhg = p_edp + (p_dia - p_edp) * u;
  } else if (ph < t_rej_end) {
    const float u = (ph - t_ivc_end) / std::max(1e-5f, t_rej_end - t_ivc_end);
    out.lv_pressure_mmhg = p_dia + (p_lv_peak - p_dia) * std::sin(u * 0.5f * kPi);
  } else if (ph < t_red_end) {
    const float u = (ph - t_rej_end) / std::max(1e-5f, t_red_end - t_rej_end);
    const float p_close = p_dia + (p_sys - p_dia) * 0.58f;
    out.lv_pressure_mmhg = p_lv_peak - (p_lv_peak - p_close) * (u * u);
  } else if (ph < t_ivr_end) {
    const float u = smoothstep(t_red_end, t_ivr_end, ph);
    const float p_close = p_dia + (p_sys - p_dia) * 0.58f;
    out.lv_pressure_mmhg = p_close - (p_close - 4.0f) * u;
  } else {
    const float u = smoothstep(t_ivr_end, 1.0f, ph);
    out.lv_pressure_mmhg = 4.0f + (p_edp - 4.0f) * u;
  }

  // Aortic pressure with authentic incisura (dicrotic notch) at aortic valve closure `t_red_end`!
  const float p_dicrotic_base = p_dia + (p_sys - p_dia) * 0.58f;
  if (ph >= t_ivc_end && ph < t_red_end) {
    const float u = (ph - t_ivc_end) / std::max(1e-5f, t_red_end - t_ivc_end);
    const float arch = std::sin(std::pow(u, 0.72f) * kPi);
    out.aortic_pressure_mmhg = p_dia + (p_sys - p_dia) * std::max(0.55f * u, arch);
  } else {
    // Windkessel exponential diastolic runoff from dicrotic notch down to `p_dia` at `t_ivc_end`
    float dt = (ph >= t_red_end) ? (ph - t_red_end) : (ph + 1.0f - t_red_end);
    const float dia_len = std::max(0.15f, 1.0f - t_red_end + t_ivc_end);
    const float frac = clamp01(dt / dia_len);
    const float decay = std::exp(-1.55f * frac);
    const float d_norm = (decay - std::exp(-1.55f)) / (1.0f - std::exp(-1.55f));
    // Sharp physiological incisura dip followed by elastic aortic wall recoil peak
    const float incisura = -4.5f * gauss(ph, t_red_end + 0.010f, 0.008f)
                           + 3.2f * gauss(ph, t_red_end + 0.028f, 0.014f);
    out.aortic_pressure_mmhg = p_dia + (p_dicrotic_base - p_dia) * d_norm + incisura;
  }

  // Pulmonary arterial & Right Ventricular pressures (~22% of systemic circuit)
  const float pa_sys = 22.0f + 4.5f * age_01 + 3.0f * clamp01((in.hemo.activity_mets - 1.0f) / 10.0f);
  const float pa_dia = 9.5f + 2.0f * age_01;
  out.rv_pressure_mmhg = 2.5f + (pa_sys - 2.5f) * clamp01((out.lv_pressure_mmhg - 4.0f) / std::max(20.0f, p_lv_peak - 4.0f));
  out.pa_pressure_mmhg = pa_dia + (pa_sys - pa_dia) * clamp01((out.aortic_pressure_mmhg - p_dia) / std::max(10.0f, p_sys - p_dia));

  out.great_vessel_pulse_01 = clamp01((out.aortic_pressure_mmhg - p_dia) / std::max(10.0f, p_sys - p_dia));

  // Mutually exclusive 4-valve aperture kinematics (AV valves vs Semilunar valves!)
  if (ph >= t_ivc_end && ph < t_red_end) {
    // Ejection: Aortic & Pulmonary OPEN, Mitral & Tricuspid CLOSED
    const float open_u = smoothstep(t_ivc_end, t_ivc_end + 0.024f, ph) *
                         (1.0f - smoothstep(t_red_end - 0.028f, t_red_end, ph));
    out.aortic_open_01 = open_u;
    out.pulmonary_open_01 = open_u;
    out.mitral_open_01 = 0.0f;
    out.tricuspid_open_01 = 0.0f;
  } else if (ph >= t_as_end && ph < t_ivc_end) {
    // Isovolumetric Contraction: ALL 4 valves tightly shut
    out.mitral_open_01 = 0.0f;
    out.tricuspid_open_01 = 0.0f;
    out.aortic_open_01 = 0.0f;
    out.pulmonary_open_01 = 0.0f;
  } else if (ph >= t_red_end && ph < t_ivr_end) {
    // Isovolumetric Relaxation: ALL 4 valves tightly shut
    out.mitral_open_01 = 0.0f;
    out.tricuspid_open_01 = 0.0f;
    out.aortic_open_01 = 0.0f;
    out.pulmonary_open_01 = 0.0f;
  } else if (ph >= t_ivr_end) {
    // Passive Filling + Diastasis: Mitral & Tricuspid OPEN (E-wave wide opening, then gentle drift)
    const float e_wave = smoothstep(t_ivr_end, t_ivr_end + 0.025f, ph);
    const float diastasis_mod = 1.0f - 0.35f * smoothstep(t_rpf_end - 0.04f, t_rpf_end + 0.05f, ph);
    out.mitral_open_01 = e_wave * diastasis_mod;
    out.tricuspid_open_01 = out.mitral_open_01;
    out.aortic_open_01 = 0.0f;
    out.pulmonary_open_01 = 0.0f;
  } else {
    // Atrial Systole: A-wave wide re-opening of Mitral & Tricuspid, closing briskly at `t_as_end`
    const float a_open = 0.65f + 0.35f * std::sin(kPi * clamp01(ph / t_as_end));
    const float close_ramp = 1.0f - smoothstep(t_as_end - 0.015f, t_as_end, ph);
    out.mitral_open_01 = a_open * close_ramp;
    out.tricuspid_open_01 = out.mitral_open_01;
    out.aortic_open_01 = 0.0f;
    out.pulmonary_open_01 = 0.0f;
  }

  // Heart sounds (S1 "lub" at M1/T1 closure `t_as_end`, S2 "dub" at A2/P2 closure `t_red_end` + respiratory split!)
  out.s2_respiratory_split_ms = 14.0f + 28.0f * clamp01(insp_01);
  const float split_ph = (out.s2_respiratory_split_ms / out.rr_interval_ms);
  out.s1_lub_intensity_01 = clamp01(gauss(ph, t_as_end + 0.008f, 0.012f));
  out.s2_dub_intensity_01 = clamp01(0.78f * gauss(ph, t_red_end + 0.006f, 0.009f) +
                                    0.45f * gauss(ph, t_red_end + 0.006f + split_ph, 0.009f));

  // Synthesized clinical Lead II ECG (P wave, Q/R/S complex, T wave) + Bazett QTc
  out.pr_interval_ms = 148.0f + 16.0f * age_01 - 14.0f * hr_f;
  out.qrs_duration_ms = 84.0f + 8.0f * male_f + 5.0f * age_01;
  const float rr_sec = out.rr_interval_ms * 0.001f;
  out.qtc_bazett_ms = 408.0f - 10.0f * male_f + 12.0f * age_01;  // Normal adult QTc: Female ~410 ms, Male ~398 ms
  out.qt_interval_ms = out.qtc_bazett_ms * std::sqrt(std::max(0.25f, rr_sec));

  const float p_wave = +0.16f * gauss(ph, 0.042f, 0.018f);
  const float q_wave = -0.11f * gauss(ph, t_as_end - 0.008f, 0.0045f);
  const float r_wave = +1.18f * gauss(ph, t_as_end + 0.004f, 0.0055f);
  const float s_wave = -0.22f * gauss(ph, t_as_end + 0.016f, 0.0055f);
  const float t_peak = t_rej_end + 0.52f * (t_red_end - t_rej_end);
  const float t_wave = +0.32f * gauss(ph, t_peak, 0.036f);
  out.ecg_lead2_mv = p_wave + q_wave + r_wave + s_wave + t_wave;

  // Electrical activation wave progress along SA -> AV -> His -> Purkinje system
  if (ph < t_as_end) {
    out.electrical_wave_progress_01 = 0.35f * (ph / std::max(1e-4f, t_as_end));
  } else if (ph < t_ivc_end + 0.03f) {
    out.electrical_wave_progress_01 = 0.35f + 0.65f * ((ph - t_as_end) / std::max(1e-4f, t_ivc_end + 0.03f - t_as_end));
  } else {
    out.electrical_wave_progress_01 = 0.0f;
  }

  return out;
}

}  // namespace bs::physiology
