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

struct VentricularPvParams {
  float edv_ml = 114.0f;
  float esv_ml = 41.0f;
  float stroke_vol_ml = 73.0f;
  float ef_01 = 0.642f;
  float edp_mmhg = 7.5f;
  float p_lv_peak_mmhg = 115.0f;
  float atrial_kick_frac = 0.18f;
  float rpf_share = 0.84f;
};

/// Evaluates exercise chronotropy (vagal withdrawal + beta-1 drive), thermal tachycardia,
/// and age-dependent geriatric chronotropic blunting (Tanaka 2001; Lakatta 2003).
/// Strictly preserves young adult resting HR (zero drift when age <= 65 and METs <= 1.2).
float evaluate_chronotropic_hr(
    float hemo_hr_bpm,
    float age,
    float age_01,
    float senile_01,
    float activity_mets,
    float core_temp_c,
    float insp_01) noexcept {
  const float hr_max = std::max(112.0f, 208.0f - 0.7f * age);
  const float ex_above = clamp01((activity_mets - 1.20f) / 10.8f);
  const float temp_fever = std::max(0.0f, core_temp_c - 37.3f);

  // Two-phase chronotropic recruitment: rapid vagal withdrawal in moderate exertion (2-6 METs)
  // plus beta-1 sympathetic drive at high METs; beta-1 responsiveness blunts for age >= 65.
  const float vagal_withdrawal_bpm =
      10.5f * std::sin(kPi * std::min(1.0f, ex_above * 1.15f)) * (1.0f - 0.45f * senile_01);
  const float senile_beta_blunt_bpm = -12.0f * senile_01 * ex_above;
  const float thermal_tachy_bpm = 7.2f * temp_fever * (1.0f - 0.25f * senile_01);

  const float hr_mean = std::clamp(
      hemo_hr_bpm + vagal_withdrawal_bpm + senile_beta_blunt_bpm + thermal_tachy_bpm,
      44.0f, hr_max);

  // Respiratory sinus arrhythmia (~+-3.2% in young resting adults), attenuating with age & exercise
  const float rsa_amp = 0.032f * (1.0f - 0.65f * age_01) * (1.0f - 0.35f * senile_01) *
                        (1.0f - 0.75f * ex_above);
  return std::clamp(hr_mean * (1.0f + rsa_amp * (insp_01 - 0.35f)), 42.0f, 205.0f);
}

/// Evaluates geriatric isolated systolic augmentation & Windkessel diastolic runoff drop
/// for age >= 65 (Framingham Franklin 1997; Lakatta 2003). Zero drift for age <= 65.
void apply_geriatric_pulse_pressure_widening(
    float senile_01,
    float elastin_factor,
    float crosslink_factor,
    float blood_loss_fraction,
    float& sbp_mmhg,
    float& dbp_mmhg) noexcept {
  if (senile_01 <= 0.0f) return;
  const float elastin_loss = clamp01(1.0f - elastin_factor);
  const float crosslink_excess = clamp01(crosslink_factor - 1.0f);
  const float wall_stiff_mod = 0.45f * elastin_loss + 0.35f * crosslink_excess;

  // Proximal aortic stiffening speeds PWV -> reflected wave arrives in systole (higher central SBP),
  // while reduced aortic Windkessel capacitance mildly steepens diastolic runoff without double-counting
  // systemic hemodynamics DBP aging (keeps non-shock 90y DBP in physiological ~65-70 mmHg range).
  const float sbp_aug = (12.5f + 10.0f * wall_stiff_mod) * senile_01 * (1.0f - 0.60f * blood_loss_fraction);
  const float dbp_drop = (3.5f + 4.0f * wall_stiff_mod) * senile_01 * (1.0f - 0.50f * blood_loss_fraction);

  sbp_mmhg = std::clamp(sbp_mmhg + sbp_aug, 42.0f, 240.0f);
  dbp_mmhg = std::clamp(dbp_mmhg - dbp_drop, 25.0f, sbp_mmhg - 14.0f);
}

/// Evaluates Sagawa ESPVR/EDPVR ventricular pressure-volume loop & Frank-Starling preload coupling.
/// Preserves exact resting baseline for healthy young adults (age <= 65, resting METs <= 1.2,
/// hydration == 1.0, zero blood loss/stress).
VentricularPvParams evaluate_ventricular_pv_loop(
    float male_f,
    float bsa_scale,
    float age_01,
    float senile_01,
    float over85_01,
    float activity_mets,
    float acute_stress_01,
    float blood_loss_fraction,
    float hydration_fraction,
    bool supine_posture,
    float sbp_mmhg) noexcept {
  VentricularPvParams pv{};
  const float ex_01 = clamp01((activity_mets - 1.0f) / 9.0f);
  const float ex_above = clamp01((activity_mets - 1.20f) / 10.8f);
  const float hyd_delta = std::clamp(hydration_fraction - 1.0f, -0.45f, 0.20f);

  // Kawel-Boehm (JCMR 2015) CMR-calibrated resting EDV with mild geriatric concentric remodeling
  const float cmr_edv = (114.0f + 32.0f * male_f) * bsa_scale * (1.0f - 0.06f * age_01 - 0.035f * senile_01);

  // Frank-Starling venous return preload: skeletal muscle pump recruits EDV during exercise
  // (aged hearts rely even more on Frank-Starling dilation to offset blunted chronotropy).
  const float supine_preload = supine_posture ? (0.05f * (1.0f - 0.20f * senile_01)) : 0.0f;
  const float ex_venous_return = (0.11f + 0.05f * senile_01) * std::pow(ex_above, 0.72f) *
                                 (1.0f - 0.85f * blood_loss_fraction);
  const float hyd_preload = 0.24f * hyd_delta;
  const float preload_fac = std::clamp(
      1.0f - 0.68f * blood_loss_fraction + supine_preload + ex_venous_return + hyd_preload,
      0.40f, 1.24f);
  pv.edv_ml = std::max(55.0f, cmr_edv * preload_fac);

  // Exponential passive diastolic EDPVR stiffness (titin/collagen stiffening for age >= 65)
  const float edp_beta = 1.0f + 0.65f * senile_01 + 0.18f * over85_01;
  const float preload_excess = std::max(0.0f, preload_fac - 1.0f);
  const float edp_load_mmhg = 5.2f * (std::exp(edp_beta * preload_excess * 2.2f) - 1.0f);
  pv.edp_mmhg = std::clamp(
      7.5f + 2.5f * age_01 + 3.6f * senile_01 + 0.6f * over85_01 + edp_load_mmhg -
          3.5f * blood_loss_fraction,
      3.0f, 24.0f);

  // Coupled ESPVR / arterial elastance (Ees/Ea) ejection fraction with Frank-Starling ascending limb
  const float starling_mod = 0.10f * std::tanh((preload_fac - 1.0f) * 2.0f) * (1.0f - 0.30f * senile_01);
  const float inotropy_boost = (0.042f * ex_above + 0.032f * acute_stress_01) * (1.0f - 0.38f * senile_01);
  const float afterload_drag = 0.014f * senile_01 * clamp01((sbp_mmhg - 120.0f) / 45.0f);
  const float base_ef = std::clamp(
      0.642f - 0.032f * age_01 + 0.065f * ex_01 - 0.20f * blood_loss_fraction +
          starling_mod + inotropy_boost - afterload_drag,
      0.40f, 0.77f);

  const float raw_sv = pv.edv_ml * base_ef;
  pv.esv_ml = std::max(18.0f, pv.edv_ml - raw_sv);
  pv.stroke_vol_ml = std::max(1.0f, pv.edv_ml - pv.esv_ml);
  pv.ef_01 = pv.stroke_vol_ml / std::max(1e-3f, pv.edv_ml);

  // Peak LV pressure exceeds aortic systolic by transvalvular acceleration gradient (~2.5-4.0 mmHg)
  pv.p_lv_peak_mmhg = sbp_mmhg + 2.5f + 1.4f * ex_above + 0.8f * senile_01;

  // Age-related E/A filling inversion: stiffer 90y LV shifts filling from early passive E-wave
  // to late active atrial kick (18% at 22y -> ~39-40% at 90y).
  pv.atrial_kick_frac = 0.18f + 0.14f * age_01 + 0.08f * senile_01;
  pv.rpf_share = 0.84f - 0.10f * senile_01;
  return pv;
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
  // Geriatric cardiovascular stiffening coordinate: strictly 0.0 for age <= 65 (zero drift on 22y Hannah!)
  const float senile_01 = smoothstep(65.0f, 92.0f, age);
  const float over85_01 = clamp01((age - 85.0f) / 10.0f);
  const float elastin = std::clamp(static_cast<float>(genome.ecm.elastin_factor), 0.25f, 1.50f);
  const float crosslink = std::clamp(static_cast<float>(genome.ecm.crosslink_factor), 0.40f, 1.80f);
  const float hyd_frac = std::clamp(static_cast<float>(genome.metabolic.hydration_fraction), 0.55f, 1.20f);

  // Wrap phase cleanly to [0, 1)
  float ph = std::fmod(in.cardiac_phase_01, 1.0f);
  if (ph < 0.0f) ph += 1.0f;
  out.phase_01 = ph;

  // Couple directly with systemic hemodynamics / baroreflex / ATLS shock model
  const auto hemo = evaluate_hemodynamics_and_survival(genome, in.hemo);

  const float resp = std::fmod(std::max(0.0f, in.respiration_phase_01), 1.0f);
  const float insp_01 = std::sin(kPi * std::min(1.0f, resp * 2.0f));
  const float hr = evaluate_chronotropic_hr(
      hemo.heart_rate_bpm, age, age_01, senile_01,
      in.hemo.activity_mets, in.hemo.core_temp_c, insp_01);
  out.heart_rate_bpm = hr;
  out.rr_interval_ms = 60000.0f / hr;

  float p_sys = hemo.systolic_bp_mmhg;
  float p_dia = hemo.diastolic_bp_mmhg;
  apply_geriatric_pulse_pressure_widening(
      senile_01, elastin, crosslink, hemo.blood_loss_fraction, p_sys, p_dia);
  out.systolic_bp_mmhg = p_sys;
  out.diastolic_bp_mmhg = p_dia;

  // Clinical adult CMR-calibrated cardiac mass scaling (Salton JACC 2002; Kawel-Boehm JCMR 2015)
  const float smmi = static_cast<float>(genome.metabolic.skeletal_muscle_mass_index);
  const float bsa_scale = std::clamp(std::pow(h_m / 1.74f, 1.85f) * (0.94f + 0.06f * smmi / 7.5f),
                                     0.72f, 1.55f);
  out.lv_mass_g = (98.0f + 38.0f * male_f) * bsa_scale * (1.0f + 0.11f * age_01 + 0.045f * senile_01);
  out.total_heart_mass_g = (248.0f + 67.0f * male_f) * bsa_scale * (1.0f + 0.08f * age_01 + 0.030f * senile_01);

  // Ventricular P-V loop, Frank-Starling preload & ESPVR/EDPVR coupling
  const VentricularPvParams pv = evaluate_ventricular_pv_loop(
      male_f, bsa_scale, age_01, senile_01, over85_01,
      in.hemo.activity_mets, clamp01(in.hemo.acute_stress_01),
      hemo.blood_loss_fraction, hyd_frac, in.hemo.supine_posture, p_sys);
  out.lv_edv_ml = pv.edv_ml;
  out.lv_esv_ml = pv.esv_ml;
  out.stroke_volume_ml = pv.stroke_vol_ml;
  out.ejection_fraction_pct = 100.0f * pv.ef_01;
  out.cardiac_output_l_min = (out.stroke_volume_ml * out.heart_rate_bpm) * 0.001f;

  // Canonical 7 Wiggers phase boundaries (systolic fraction rises with HR; IVRT & atrial kick lengthen >= 65y)
  const float hr_f = clamp01((hr - 60.0f) / 110.0f);
  const float t_as_end  = 0.11f + 0.012f * senile_01;
  const float t_ivc_end = t_as_end + 0.055f - 0.010f * hr_f;
  const float t_rej_end = t_ivc_end + 0.140f + 0.035f * hr_f;
  const float t_red_end = t_rej_end + 0.130f + 0.030f * hr_f + 0.010f * senile_01;
  const float t_ivr_end = t_red_end + 0.075f - 0.010f * hr_f + 0.022f * senile_01;
  const float t_rpf_end = std::min(0.86f, t_ivr_end + 0.200f - 0.055f * hr_f - 0.025f * senile_01);

  if (ph < t_as_end)        out.phase = WiggersPhase::AtrialSystole;
  else if (ph < t_ivc_end)  out.phase = WiggersPhase::IsovolumetricContraction;
  else if (ph < t_rej_end)  out.phase = WiggersPhase::RapidEjection;
  else if (ph < t_red_end)  out.phase = WiggersPhase::ReducedEjection;
  else if (ph < t_ivr_end)  out.phase = WiggersPhase::IsovolumetricRelaxation;
  else if (ph < t_rpf_end)  out.phase = WiggersPhase::RapidPassiveFilling;
  else                      out.phase = WiggersPhase::Diastasis;
  out.phase_name = wiggers_phase_name(out.phase);

  // Instantaneous LV volume along the Wiggers P-V loop
  const float pre_kick_vol = out.lv_edv_ml - out.stroke_volume_ml * pv.atrial_kick_frac;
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
    const float passive_fill = (pre_kick_vol - out.lv_esv_ml) * pv.rpf_share;
    v_lv = out.lv_esv_ml + passive_fill * u;
  } else {
    const float u = smoothstep(t_rpf_end, 1.0f, ph);
    const float rpf_end_v = out.lv_esv_ml + (pre_kick_vol - out.lv_esv_ml) * pv.rpf_share;
    v_lv = rpf_end_v + (pre_kick_vol - rpf_end_v) * u;
  }
  out.lv_volume_ml = v_lv;
  // Inspiratory thoracic negative pressure transiently boosts RV venous return (physiological S2 split basis)
  const float rv_insp_mod = 1.0f + 0.030f * (insp_01 - 0.35f) * (1.0f - 0.30f * senile_01);
  out.rv_volume_ml = v_lv * 1.04f * rv_insp_mod;

  // Mechanical contraction scalars [0..1]
  const float vent_c = clamp01((out.lv_edv_ml - v_lv) / std::max(1.0f, out.stroke_volume_ml));
  const float ivc_tension = (ph >= t_as_end && ph < t_ivc_end)
                                ? 0.12f * smoothstep(t_as_end, t_ivc_end, ph)
                                : 0.0f;
  out.ventricular_contraction_01 = clamp01(std::max(vent_c, ivc_tension));
  out.atrial_contraction_01 = gauss(ph, t_as_end * 0.56f, 0.032f);

  const float base_la = (46.0f + 9.0f * male_f) * bsa_scale * (1.0f + 0.08f * senile_01);
  out.la_volume_ml = base_la * (0.82f + 0.34f * vent_c - 0.24f * out.atrial_contraction_01);
  out.ra_volume_ml = out.la_volume_ml * 1.05f;

  // 6-compartment physiological pressures (mmHg)
  const float p_edp = pv.edp_mmhg;
  const float p_lv_peak = pv.p_lv_peak_mmhg;
  const float p_lv_min = 4.0f + 1.8f * senile_01;  // Slightly elevated early-diastolic nadir in stiff 90y LV

  // Left Atrial pressure (a-wave strengthens with geriatric atrial kick, c-wave AV bulge, v-wave venous fill)
  const float la_base = 5.5f + 2.2f * senile_01;
  const float la_a_amp = 6.5f + 3.4f * senile_01;
  out.la_pressure_mmhg = la_base + la_a_amp * gauss(ph, t_as_end * 0.62f, 0.028f)
                                 + 2.4f * gauss(ph, t_ivc_end * 0.92f, 0.018f)
                                 + (5.2f + 1.6f * senile_01) * gauss(ph, t_ivr_end * 0.98f, 0.045f);
  out.ra_cvp_mmhg = std::max(1.5f, out.la_pressure_mmhg * 0.52f);

  // Left Ventricular pressure waveform coupled to EDPVR & arterial afterload
  const float p_close = p_dia + (p_sys - p_dia) * (0.58f - 0.04f * senile_01);
  if (ph < t_as_end) {
    out.lv_pressure_mmhg = p_edp + (4.0f + 2.2f * senile_01) * gauss(ph, t_as_end * 0.68f, 0.028f);
  } else if (ph < t_ivc_end) {
    const float u = smoothstep(t_as_end, t_ivc_end, ph);
    out.lv_pressure_mmhg = p_edp + (p_dia - p_edp) * u;
  } else if (ph < t_rej_end) {
    const float u = (ph - t_ivc_end) / std::max(1e-5f, t_rej_end - t_ivc_end);
    out.lv_pressure_mmhg = p_dia + (p_lv_peak - p_dia) * std::sin(u * 0.5f * kPi);
  } else if (ph < t_red_end) {
    const float u = (ph - t_rej_end) / std::max(1e-5f, t_red_end - t_rej_end);
    out.lv_pressure_mmhg = p_lv_peak - (p_lv_peak - p_close) * (u * u);
  } else if (ph < t_ivr_end) {
    const float u = smoothstep(t_red_end, t_ivr_end, ph);
    out.lv_pressure_mmhg = p_close - (p_close - p_lv_min) * u;
  } else {
    // Passive filling along curved exponential EDPVR (steeper late-diastolic rise in stiff 90y heart)
    const float u = smoothstep(t_ivr_end, 1.0f, ph);
    const float edp_curve = (senile_01 > 0.0f) ? std::pow(u, 1.0f + 0.35f * senile_01) : u;
    out.lv_pressure_mmhg = p_lv_min + (p_edp - p_lv_min) * edp_curve;
  }

  // Aortic pressure with authentic Windkessel diastolic decay & incisura (dicrotic notch) at `t_red_end`
  const float p_dicrotic_base = p_close;
  if (ph >= t_ivc_end && ph < t_red_end) {
    const float u = (ph - t_ivc_end) / std::max(1e-5f, t_red_end - t_ivc_end);
    const float arch = std::sin(std::pow(u, 0.72f) * kPi);
    // Late-systolic reflected pressure augmentation shoulder in stiff aged aorta (clamped <= p_sys)
    const float reflect = 0.08f * senile_01 * std::pow(u, 1.6f) * (1.0f - u);
    const float shape = std::min(1.0f, std::max(0.55f * u, arch) + reflect);
    out.aortic_pressure_mmhg = p_dia + (p_sys - p_dia) * shape;
  } else {
    // Windkessel exponential diastolic runoff (stiffer 90y aorta has faster runoff decay & softer recoil)
    const float dt = (ph >= t_red_end) ? (ph - t_red_end) : (ph + 1.0f - t_red_end);
    const float dia_len = std::max(0.15f, 1.0f - t_red_end + t_ivc_end);
    const float frac = clamp01(dt / dia_len);
    const float k_wk = 1.55f + 0.55f * senile_01;
    const float e_end = std::exp(-k_wk);
    const float d_norm = (std::exp(-k_wk * frac) - e_end) / std::max(1e-4f, 1.0f - e_end);
    const float recoil_scale = 1.0f - 0.35f * senile_01;
    const float incisura = -4.5f * gauss(ph, t_red_end + 0.010f, 0.008f)
                           + 3.2f * recoil_scale * gauss(ph, t_red_end + 0.028f, 0.014f);
    out.aortic_pressure_mmhg = p_dia + (p_dicrotic_base - p_dia) * d_norm + incisura;
  }

  // Pulmonary arterial & Right Ventricular pressures (~22% of systemic circuit; mild 90y PVR rise)
  const float pa_sys = 22.0f + 4.5f * age_01 + 2.5f * senile_01 +
                       3.0f * clamp01((in.hemo.activity_mets - 1.0f) / 10.0f);
  const float pa_dia = 9.5f + 2.0f * age_01 + 1.2f * senile_01;
  out.rv_pressure_mmhg = 2.5f + (pa_sys - 2.5f) *
                         clamp01((out.lv_pressure_mmhg - p_lv_min) / std::max(20.0f, p_lv_peak - p_lv_min));
  out.pa_pressure_mmhg = pa_dia + (pa_sys - pa_dia) *
                         clamp01((out.aortic_pressure_mmhg - p_dia) / std::max(10.0f, p_sys - p_dia));

  out.great_vessel_pulse_01 = clamp01((out.aortic_pressure_mmhg - p_dia) / std::max(10.0f, p_sys - p_dia));

  // Mutually exclusive 4-valve aperture kinematics (AV valves vs Semilunar valves)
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
    // Passive Filling + Diastasis: Mitral & Tricuspid OPEN (geriatric E-wave blunting reflected in aperture)
    const float e_wave = smoothstep(t_ivr_end, t_ivr_end + 0.025f, ph) * (1.0f - 0.16f * senile_01);
    const float diastasis_mod = 1.0f - 0.35f * smoothstep(t_rpf_end - 0.04f, t_rpf_end + 0.05f, ph);
    out.mitral_open_01 = e_wave * diastasis_mod;
    out.tricuspid_open_01 = out.mitral_open_01;
    out.aortic_open_01 = 0.0f;
    out.pulmonary_open_01 = 0.0f;
  } else {
    // Atrial Systole: A-wave wide re-opening of Mitral & Tricuspid (stronger in stiff 90y heart)
    const float a_open = std::min(1.0f, (0.65f + 0.12f * senile_01) +
                                        0.35f * std::sin(kPi * clamp01(ph / t_as_end)));
    const float close_ramp = 1.0f - smoothstep(t_as_end - 0.015f, t_as_end, ph);
    out.mitral_open_01 = a_open * close_ramp;
    out.tricuspid_open_01 = out.mitral_open_01;
    out.aortic_open_01 = 0.0f;
    out.pulmonary_open_01 = 0.0f;
  }

  // Heart sounds (S1 "lub" at M1/T1 closure `t_as_end`, S2 "dub" at A2/P2 closure `t_red_end` + respiratory split)
  out.s2_respiratory_split_ms = 14.0f + 28.0f * clamp01(insp_01) * (1.0f - 0.22f * senile_01);
  const float split_ph = (out.s2_respiratory_split_ms / out.rr_interval_ms);
  out.s1_lub_intensity_01 = clamp01(gauss(ph, t_as_end + 0.008f, 0.012f));
  out.s2_dub_intensity_01 = clamp01(0.78f * gauss(ph, t_red_end + 0.006f, 0.009f) +
                                    0.45f * gauss(ph, t_red_end + 0.006f + split_ph, 0.009f));

  // Synthesized clinical Lead II ECG (P wave, Q/R/S complex, T wave) + Bazett QTc
  // Mild first-degree AV nodal conduction slowing in 90y (PR ~148 ms -> ~172 ms)
  out.pr_interval_ms = 148.0f + 16.0f * age_01 + 8.0f * senile_01 - 14.0f * hr_f;
  out.qrs_duration_ms = 84.0f + 8.0f * male_f + 5.0f * age_01 + 3.0f * senile_01;
  const float rr_sec = out.rr_interval_ms * 0.001f;
  out.qtc_bazett_ms = 408.0f - 10.0f * male_f + 12.0f * age_01 + 6.0f * senile_01;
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
    out.electrical_wave_progress_01 = 0.35f + 0.65f *
        ((ph - t_as_end) / std::max(1e-4f, t_ivc_end + 0.03f - t_as_end));
  } else {
    out.electrical_wave_progress_01 = 0.0f;
  }

  return out;
}

}  // namespace bs::physiology
