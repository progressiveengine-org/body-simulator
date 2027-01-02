// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/respiratory_mechanics.h"

#include <algorithm>
#include <cmath>

#include "core/invariants.h"

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }

float smoothstep(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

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

struct ComplianceSplit {
  float c_lung_l_per_cmh2o = 0.19f;       // Parenchymal lung compliance C_L (rises with elastin loss)
  float c_chest_wall_l_per_cmh2o = 0.20f; // Thoracic cage compliance C_cw (falls with costal calcification)
  float c_total_rs_l_per_cmh2o = 0.097f;  // Coupled 1/C_rs = 1/C_L + 1/C_cw
  float chest_wall_mobility_01 = 1.0f;    // Relative rib-cage compliance factor (1.0 young -> ~0.70 at 90y)
};

/// Evaluates separated lung parenchymal vs chest-wall compliance (West; Janssens 1999).
/// Aging raises lung compliance (alveolar elastin breakdown) while stiffening the chest wall
/// (costal cartilage calcification & kyphosis), shifting mechanical work toward the chest wall.
ComplianceSplit evaluate_lung_and_chest_wall_compliance(
    bool is_male,
    float h_scale,
    float age_01,
    float geri_01,
    float over85_01,
    float elastin_factor,
    float crosslink_factor,
    float body_fat_fraction,
    bool is_supine,
    float bracing_01) noexcept {
  ComplianceSplit cs{};
  const float elastin_safe = std::clamp(elastin_factor, 0.55f, 1.40f);
  const float ref_cw = (is_male ? 0.22f : 0.19f) * h_scale;

  // Lung parenchymal compliance increases mildly with adult aging & low elastin
  cs.c_lung_l_per_cmh2o = std::clamp(
      (is_male ? 0.21f : 0.18f) * h_scale * (1.0f + 0.24f * age_01 + 0.05f * over85_01) / elastin_safe,
      0.10f, 0.36f);

  // Chest-wall compliance falls with geriatric costal calcification, obesity, supine loading & core bracing
  const float adipose_stiff = std::max(0.0f, body_fat_fraction - 0.26f) * 0.65f;
  const float crosslink_stiff = 0.15f * std::max(0.0f, crosslink_factor - 1.0f);
  const float posture_fac = is_supine ? 0.88f : 1.0f;
  const float brace_stiff = 1.0f + 0.45f * bracing_01;
  cs.c_chest_wall_l_per_cmh2o = std::clamp(
      ref_cw * (1.0f - 0.28f * geri_01 - 0.05f * over85_01) * posture_fac /
          ((1.0f + adipose_stiff + crosslink_stiff) * brace_stiff),
      0.06f, 0.34f);

  cs.c_total_rs_l_per_cmh2o =
      (cs.c_lung_l_per_cmh2o * cs.c_chest_wall_l_per_cmh2o) /
      std::max(1e-4f, cs.c_lung_l_per_cmh2o + cs.c_chest_wall_l_per_cmh2o);
  cs.chest_wall_mobility_01 = std::clamp(cs.c_chest_wall_l_per_cmh2o / std::max(0.08f, ref_cw), 0.50f, 1.15f);
  return cs;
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
  const float age_01 = clamp01((age - 23.0f) / 62.0f);
  // Geriatric respiratory mechanics coordinate (strictly 0.0 for age <= 65, continuous through 90y+)
  const float geri_01 = smoothstep(65.0f, 92.0f, age);
  const float over85_01 = clamp01((age - 85.0f) / 10.0f);
  const float elastin = std::clamp(static_cast<float>(genome.ecm.elastin_factor), 0.25f, 1.50f);
  const float crosslink = std::clamp(static_cast<float>(genome.ecm.crosslink_factor), 0.40f, 1.80f);
  const float bfp = std::clamp(static_cast<float>(genome.metabolic.body_fat_fraction), 0.06f, 0.55f);
  const bool is_supine =
      (genome.initial_pose == PosePreset::LyingSupine || genome.initial_pose == PosePreset::LyingProne);

  // Normalized respiratory phase [0, 1)
  float ph = std::fmod(in.respiration_phase_01, 1.0f);
  if (ph < 0.0f) ph += 1.0f;
  st.phase_01 = ph;

  // 1. GLI-2012 calibrated adult reference spirometry & static lung volumes (22y -> 85y -> 90y)
  //    Female 23y 1.74m -> FVC ~4.05 L, FEV1 ~3.44 L (85%), TLC ~5.25 L, FRC ~2.60 L, RV ~1.20 L
  //    Male   25y 1.78m -> FVC ~5.14 L, FEV1 ~4.29 L (83%), TLC ~6.55 L, FRC ~3.24 L, RV ~1.41 L
  //    Aging 23y -> 90y -> loss of elastic recoil raises RV/TLC (~0.39) while gently declining FVC & FEV1/FVC (~0.72)
  const float h_scale = std::pow(h_m / (is_male ? 1.78f : 1.74f), 2.35f);
  const float base_tlc = (is_male ? 6.55f : 5.25f) * h_scale;
  st.tlc_l = std::clamp(base_tlc * (1.0f - 0.055f * age_01 - 0.035f * over85_01), 2.8f, 9.5f);

  const float elastin_rv_boost = 0.035f * clamp01(1.0f - elastin);
  const float rv_frac = std::clamp(
      (is_male ? 0.215f : 0.228f) + 0.145f * age_01 + 0.024f * over85_01 + elastin_rv_boost,
      0.18f, 0.46f);
  st.rv_l = st.tlc_l * rv_frac;
  st.fvc_l = std::max(1.2f, st.tlc_l - st.rv_l);

  const float ratio_base = (is_male ? 0.835f : 0.848f) - 0.115f * age_01 - 0.018f * over85_01;
  st.fev1_fvc_ratio = std::clamp(ratio_base, 0.58f, 0.92f);
  st.fev1_l = st.fvc_l * st.fev1_fvc_ratio;

  // FRC equilibrium between inward lung recoil and outward chest-wall recoil (lowers mildly when supine)
  const float frc_posture_shift = is_supine ? -0.055f : 0.0f;
  const float frc_frac = std::clamp(0.495f + 0.065f * age_01 + 0.012f * over85_01 + frc_posture_shift, 0.40f, 0.63f);
  st.frc_l = std::max(st.rv_l + 0.35f, st.tlc_l * frc_frac);
  st.ic_l = std::max(0.6f, st.tlc_l - st.frc_l);
  st.erv_l = std::max(0.25f, st.frc_l - st.rv_l);

  // Anatomical dead space ~2.2 mL/kg ideal lean body mass (mild senescent bronchial dilation)
  const float ibw_kg = (is_male ? 50.0f : 45.5f) + 0.91f * std::max(0.0f, h_cm - 152.4f);
  st.anatomical_dead_space_ml = std::clamp(
      ibw_kg * 2.20f * (1.0f + 0.08f * age_01 + 0.03f * over85_01), 95.0f, 250.0f);

  // 2. Two-Phase Athletic Exertion (Hey Plot) & Vertical-Split / Squat Isometric Valsalva Bracing
  const float genome_exert_mets =
      (genome.physiology.metabolic_exertion_w > 140.0)
          ? static_cast<float>(genome.physiology.metabolic_exertion_w / 85.0)
          : 0.0f;
  const float mets = std::clamp(std::max(in.metabolic_mets, genome_exert_mets), 0.8f, 18.0f);
  const float ex_01 = clamp01((mets - 1.2f) / 12.0f);
  const float effort = clamp01(in.breath_effort_01);

  // Isometric Valsalva bracing engages when athletic load (squat/vertical split) coincides with active
  // inspiratory-glottic effort (strictly 0.0 at rest, pure aerobic exercise, or quiet vital-capacity tests).
  const float pose_brace_mult = (genome.initial_pose == PosePreset::CustomDynamic) ? 1.15f : 1.0f;
  const float bracing_01 = clamp01(
      smoothstep(2.6f, 6.5f, mets) * smoothstep(0.35f, 0.85f, effort) *
      pose_brace_mult * (1.0f - 0.22f * geri_01));

  // Hey plot ventilatory recruitment: tidal volume expands rapidly in light-moderate exercise (1.2-6 METs)
  // to minimize dead-space fraction, then plateaus while respiratory rate surges above ventilatory threshold.
  const float rest_rr = is_male ? 13.0f : 14.0f;
  const float rr_phase1 = 14.0f * std::pow(ex_01, 1.05f);
  const float rr_supra_u = clamp01((ex_01 - 0.35f) / 0.65f);
  const float rr_phase2 = 16.5f * std::pow(rr_supra_u, 1.35f) * (1.0f - 0.22f * geri_01);
  const float brace_rr_hold = -6.5f * bracing_01;
  st.respiratory_rate_bpm = std::clamp(
      rest_rr + rr_phase1 + rr_phase2 - 3.5f * effort + brace_rr_hold, 6.0f, 52.0f);

  const float rest_vt_ml = (is_male ? 520.0f : 440.0f) * std::pow(h_m / (is_male ? 1.78f : 1.74f), 1.6f);
  const float max_vt_ml = st.ic_l * 1000.0f * (0.88f - 0.05f * geri_01);
  // Exercise tidal volume saturates near ~51-54% FVC (diminished modestly by geriatric chest-wall stiffness)
  const float peak_ex_vt_ml = std::min(max_vt_ml, st.fvc_l * (515.0f - 35.0f * geri_01));
  const float vt_recruit_01 = std::pow(ex_01, 0.64f);
  const float ex_vt_ml = rest_vt_ml + (peak_ex_vt_ml - rest_vt_ml) * vt_recruit_01;
  // During isometric Valsalva bracing, spine-stabilizing breath holds at ~72% IC rather than full 100% max effort
  const float eff_vol_target = max_vt_ml * (1.0f - 0.24f * bracing_01);
  st.tidal_volume_ml = std::clamp(
      ex_vt_ml + (eff_vol_target - ex_vt_ml) * effort, 220.0f, max_vt_ml);

  st.minute_ventilation_l_min = (st.respiratory_rate_bpm * st.tidal_volume_ml) * 0.001f;
  const float eff_vt_ml = std::max(60.0f, st.tidal_volume_ml - st.anatomical_dead_space_ml);
  st.alveolar_ventilation_l_min = (st.respiratory_rate_bpm * eff_vt_ml) * 0.001f;

  // 3. Smooth asymmetric tidal volume waveform V(phase) & instantaneous airflow dV/dt
  //    Resting I:E = 1:1.7 (insp_end = 0.37); vigorous exercise shifts toward 1:1.2 via active abdominal expiration
  const float insp_end = std::clamp(0.37f + 0.08f * ex_01 - 0.04f * bracing_01, 0.32f, 0.46f);
  float vol_norm = 0.0f;   // 0 at FRC, 1 at peak inspiration
  float dvol_dph = 0.0f;   // dimensionless derivative d(vol_norm)/d(phase)
  if (ph < insp_end) {
    const float u = ph / insp_end;
    vol_norm = 0.5f - 0.5f * std::cos(kPi * u);
    dvol_dph = (0.5f * kPi / insp_end) * std::sin(kPi * u);
    st.phase = (u < 0.78f) ? RespiratoryPhase::EarlyInspiration : RespiratoryPhase::PeakInspiration;
  } else {
    const float u = (ph - insp_end) / (1.0f - insp_end);
    // Passive elastic recoil decays faster early (slower in aged low-recoil lung, faster with active ex expiration)
    const float k_exp = std::clamp(3.4f - 0.45f * geri_01 + 0.55f * ex_01 - 0.75f * bracing_01, 2.2f, 4.2f);
    const float exp_curve = std::exp(-k_exp * u);
    const float e_end = std::exp(-k_exp);
    const float smooth_tail = 1.0f - u * u * (3.0f - 2.0f * u);
    vol_norm = std::clamp(((exp_curve - e_end) / (1.0f - e_end)) * 0.65f + smooth_tail * 0.35f, 0.0f, 1.0f);
    const float d_exp = (-k_exp * exp_curve / (1.0f - e_end)) / (1.0f - insp_end);
    const float d_sm = (-6.0f * u * (1.0f - u)) / (1.0f - insp_end);
    dvol_dph = d_exp * 0.65f + d_sm * 0.35f;
    st.phase = (u < 0.68f) ? RespiratoryPhase::EarlyExpiration : RespiratoryPhase::LateExpirationPause;
  }
  st.phase_name = respiratory_phase_name(st.phase);

  const float vt_l = st.tidal_volume_ml * 0.001f;
  const float cycle_sec = 60.0f / std::max(4.0f, st.respiratory_rate_bpm);
  st.current_lung_volume_l = std::clamp(st.frc_l + vt_l * vol_norm, st.rv_l, st.tlc_l);
  st.airflow_l_s = (vt_l * dvol_dph) / cycle_sec;

  // 4. Separated Lung vs Chest-Wall Compliance, Nonlinear Upper-Volume Stiffening, Raw & Valsalva Pressures
  const ComplianceSplit comp = evaluate_lung_and_chest_wall_compliance(
      is_male, h_scale, age_01, geri_01, over85_01, elastin, crosslink, bfp, is_supine, bracing_01);

  // Salazar-Knowles upper-volume parenchymal stiffening as inflation approaches TLC
  const float vol_ic_frac = clamp01((vt_l * vol_norm) / std::max(0.5f, st.ic_l));
  const float nl_lung_stiff = 1.0f - 0.38f * vol_ic_frac * vol_ic_frac;
  st.static_compliance_l_per_cmh2o = std::clamp(comp.c_lung_l_per_cmh2o * nl_lung_stiff, 0.08f, 0.36f);

  const float mucosal_inf = clamp01(static_cast<float>(genome.physiology.mucosal_inflammation_index));
  const float valsalva_env = smoothstep(insp_end * 0.82f, insp_end + 0.08f, ph) *
                             (1.0f - smoothstep(0.78f, 0.98f, ph));
  const float valsalva_glottic_raw = 2.4f * bracing_01 * valsalva_env;
  st.airway_resistance_cmh2o_s_l = std::clamp(
      (is_male ? 1.45f : 1.72f) * (1.0f + 0.18f * age_01 + 0.06f * over85_01 + 0.45f * mucosal_inf) *
              (1.0f - 0.14f * vol_norm) +
          valsalva_glottic_raw,
      0.7f, 6.5f);

  // Positive thoracoabdominal bracing pressure during isometric Valsalva (0.0 during normal breathing)
  const float p_valsalva_cmh2o = 26.0f * bracing_01 * valsalva_env;
  st.alveolar_pressure_cmh2o = -st.airflow_l_s * st.airway_resistance_cmh2o_s_l + p_valsalva_cmh2o;

  // Transpulmonary elastic recoil (slightly lower FRC recoil in senile low-elastin lung)
  const float frc_recoil = 4.8f - 0.55f * geri_01;
  const float elastic_recoil_cmh2o =
      frc_recoil + (vt_l * vol_norm) / std::max(0.06f, st.static_compliance_l_per_cmh2o);
  st.intrapleural_pressure_cmh2o = st.alveolar_pressure_cmh2o - elastic_recoil_cmh2o;
  st.transpulmonary_pressure_cmh2o = st.alveolar_pressure_cmh2o - st.intrapleural_pressure_cmh2o;

  // Peak diaphragm excursion (~15 mm quiet tidal -> ~58 mm deep vital capacity; stabilized during bracing)
  const float vt_ratio = std::clamp(st.tidal_volume_ml / std::max(300.0f, rest_vt_ml), 0.4f, 4.5f);
  st.diaphragm_excursion_mm = std::clamp(
      15.0f * std::pow(vt_ratio, 0.88f) * (1.0f - 0.10f * geri_01) * (1.0f - 0.14f * bracing_01),
      6.0f, 65.0f);

  // 5. Alveolar Gas Equation & Severinghaus Arterial Oxygenation
  const float alt_m = std::clamp(in.altitude_m, -400.0f, 8850.0f);
  st.p_atm_mmhg = 760.0f * std::exp(-alt_m / 8434.0f);
  constexpr float kPh2oMmhg = 47.0f;
  const float fio2 = std::clamp(in.fio2_fraction, 0.12f, 1.0f);
  const float rq = 0.80f + 0.18f * ex_01;

  // Resting VCO2 ~185-215 mL/min scaled by METs & RQ shift (lactate buffering during heavy exercise)
  const float vco2_ml_min = (is_male ? 215.0f : 185.0f) * (mets / 1.2f) * (rq / 0.80f);
  st.paco2_arterial_mmhg = std::clamp(
      (0.863f * vco2_ml_min) / std::max(1.2f, st.alveolar_ventilation_l_min), 18.0f, 75.0f);
  st.pao2_alveolar_mmhg = std::max(
      15.0f, fio2 * (st.p_atm_mmhg - kPh2oMmhg) - (st.paco2_arterial_mmhg / rq));

  // Clinical age-adjusted alveolar-arterial O2 gradient: increases continuously through 90y (V/Q heterogeneity)
  st.aa_gradient_mmhg = std::clamp(
      3.2f + age * 0.21f + 1.8f * over85_01 + 4.0f * ex_01, 4.0f, 36.0f);
  st.pao2_arterial_mmhg = std::max(12.0f, st.pao2_alveolar_mmhg - st.aa_gradient_mmhg);

  st.sao2_pct = severinghaus_sao2_pct(st.pao2_arterial_mmhg, in.arterial_ph, in.body_temp_c);
  const float hb_g_dl = is_male ? (15.2f - 0.8f * age_01 - 0.3f * over85_01)
                                : (13.6f - 0.5f * age_01 - 0.2f * over85_01);
  st.cao2_ml_per_dl = hb_g_dl * 1.34f * (st.sao2_pct * 0.01f) + 0.0031f * st.pao2_arterial_mmhg;

  const float q_l_min = std::max(1.5f, in.cardiac_output_l_min);
  st.vq_ratio = st.alveolar_ventilation_l_min / q_l_min;

  // 6. 3D Biomechanical Deformation Weights for Phase 4.2 Visceral Organ Engine
  //    Chest-wall compliance modulates rib-cage pump/bucket-handle amplitude (stiffer 90y cage & core bracing)
  const float rib_cw_scale = (0.72f + 0.28f * comp.chest_wall_mobility_01) * (1.0f - 0.18f * bracing_01);
  const float amp_scale = std::clamp(std::pow(vt_ratio, 0.72f), 0.35f, 2.35f);
  st.lung_inflation_01 = vol_norm * amp_scale;
  st.diaphragm_descent_01 = vol_norm * std::clamp(st.diaphragm_excursion_mm / 16.0f, 0.4f, 2.5f);
  st.rib_pump_handle_01 = vol_norm * std::clamp((0.65f + 0.55f * ex_01 + 0.75f * effort) * rib_cw_scale, 0.0f, 2.2f);
  st.rib_bucket_handle_01 = vol_norm * std::clamp((0.75f + 0.50f * ex_01 + 0.80f * effort) * rib_cw_scale, 0.0f, 2.3f);
  st.bronchial_dilation_01 = std::clamp(vol_norm * (0.45f + 0.55f * effort) * (1.0f - 0.12f * geri_01), 0.0f, 1.5f);

  return st;
}

}  // namespace bs::physiology
