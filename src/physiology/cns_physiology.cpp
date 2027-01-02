// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/cns_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kLn10 = 2.30258509299404568402f;

inline float clampf(float v, float lo, float hi) noexcept {
  if (!std::isfinite(v)) return lo;
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return clampf(v, 0.0f, 1.0f);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

/// Age- and ECM-calibrated cerebrovascular compliance and Windkessel arterial state
/// (Mitchell et al. 2011; Zarrinkoob et al. 2016; Tarumi & Zhang 2018).
struct CerebrovascularCompliance {
  float compliance_01 = 1.0f;      // 1.0 at 22y elastic arteries -> ~0.48 at 90y arteriosclerotic stiffness
  float cpp_lla_mmhg = 52.0f;      // Lassen lower limit of autoregulation in CPP (~MAP 60 at 22y -> ~70 at 90y)
  float cpp_ula_mmhg = 140.0f;     // Lassen upper limit of autoregulation in CPP (~MAP 150 at 22y -> ~144 at 90y)
  float critical_closing_mmhg = 14.0f;  // Zero-flow closing pressure P_cr (rises with arteriolar stiffening)
  float plateau_slope_per_mmhg = 0.00022f;  // Residual myogenic pressure-passivity across plateau
  float co2_reactivity_reserve = 1.0f;      // Endothelial NO vasodilatory reserve to PaCO2
  float windkessel_pulse_gain = 1.0f;       // Systolic pulse transmission amplification into aqueduct/CSF
};

CerebrovascularCompliance evaluate_cerebrovascular_compliance(
    const BodyGenome& genome,
    float age_u,
    float age_sen) noexcept {
  const float elastin = clampf(static_cast<float>(genome.ecm.elastin_factor), 0.25f, 1.50f);
  const float col3 = clampf(static_cast<float>(genome.ecm.collagen_III_factor), 0.25f, 1.50f);
  const float fib1 = clampf(static_cast<float>(genome.ecm.fibrillin_1_factor), 0.25f, 1.50f);
  const float xlnk = clampf(static_cast<float>(genome.ecm.crosslink_factor), 0.40f, 1.80f);

  // Cerebral arterial media elastin/collagen-III matrix and AGE cross-linking stiffness.
  // Evaluates strictly to ~1.0f for a healthy 22y adult with default ECM factors,
  // declining smoothly to ~0.48f by age 90y as Windkessel damping weakens.
  const float ecm_wall_el = clampf(0.58f * elastin + 0.24f * col3 + 0.18f * fib1, 0.28f, 1.45f);
  const float xlnk_stiff = clampf(0.80f + 0.20f * xlnk, 0.65f, 1.40f);

  CerebrovascularCompliance cv{};
  cv.compliance_01 = clampf(
      ((1.0f - 0.28f * age_u - 0.24f * age_sen) * (0.62f + 0.38f * ecm_wall_el)) / xlnk_stiff,
      0.30f, 1.12f);

  const float stiffness_01 = clamp01(1.0f - cv.compliance_01);
  // Classic Lassen autoregulation spans MAP ~50-150 mmHg (CPP ~40-140 mmHg at normal ICP ~10 mmHg).
  // Healthy 22y LLA sits near CPP ~52 mmHg (MAP ~61 mmHg) and shifts rightward toward ~62 mmHg in 90y
  // arteriosclerotic vessels while ULA narrows modestly due to attenuated myogenic arteriolar reserve.
  cv.cpp_lla_mmhg = 52.0f + 10.5f * stiffness_01;
  cv.cpp_ula_mmhg = 140.0f - 8.5f * stiffness_01;
  cv.critical_closing_mmhg = 14.0f + 7.5f * stiffness_01;
  // Modern Brassard/Numan evidence: minimal plateau slope in elastic 22y vessels (~0.02%/mmHg),
  // widening toward ~0.12%/mmHg mild pressure-passivity in stiff 90y cerebral arterioles.
  cv.plateau_slope_per_mmhg = 0.00020f + 0.00105f * stiffness_01;
  cv.co2_reactivity_reserve = clampf(0.76f + 0.24f * cv.compliance_01, 0.72f, 1.04f);
  cv.windkessel_pulse_gain = 1.0f + 0.40f * stiffness_01;
  return cv;
}

/// Evaluates continuous Lassen-Ursino cerebral autoregulation multiplier across MAP 50..150 mmHg
/// (and hypoperfusion / breakthrough regimes outside the plateau).
float evaluate_lassen_autoregulation(
    float cpp_mmhg,
    const CerebrovascularCompliance& cv) noexcept {
  constexpr float kCppRef = 82.0f;
  const auto plateau_at = [&](float cpp_val) noexcept {
    return 1.0f + cv.plateau_slope_per_mmhg * (cpp_val - kCppRef);
  };

  if (cpp_mmhg < cv.cpp_lla_mmhg) {
    // Below Lassen lower limit: maximal arteriolar vasodilation exhausted; CBF falls steeply
    // toward zero-flow critical closing pressure P_cr with smooth C1 knee at LLA.
    const float span = std::max(12.0f, cv.cpp_lla_mmhg - cv.critical_closing_mmhg);
    const float u = clamp01((cpp_mmhg - cv.critical_closing_mmhg) / span);
    const float p_lla = plateau_at(cv.cpp_lla_mmhg);
    const float floor_mult = 0.14f;
    // Concave pressure-collapse curve matching Lassen (1959) & Paulson (1990) lower-knee drop.
    const float curve = u * (1.18f - 0.18f * u);
    return clampf(floor_mult + (p_lla - floor_mult) * curve, 0.14f, p_lla);
  }

  if (cpp_mmhg > cv.cpp_ula_mmhg) {
    // Above Lassen upper limit (~MAP 150 mmHg): myogenic autoregulatory breakthrough hyperperfusion.
    // Stiff 90y vessels exhibit steeper breakthrough transmission and BBB stress.
    const float excess = cpp_mmhg - cv.cpp_ula_mmhg;
    const float stiffness_01 = clamp01(1.0f - cv.compliance_01);
    const float gain = 0.0085f + 0.0050f * stiffness_01;
    const float p_ula = plateau_at(cv.cpp_ula_mmhg);
    return clampf(p_ula + gain * excess * (1.0f + 0.0035f * excess), p_ula, 2.25f);
  }

  return clampf(plateau_at(cpp_mmhg), 0.88f, 1.15f);
}

/// Evaluates asymmetric sigmoidal PaCO2 cerebrovascular reactivity (Kety & Schmidt 1948; Willie 2012).
float evaluate_paco2_vasoreactivity(
    float paco2_mmhg,
    const CerebrovascularCompliance& cv) noexcept {
  const float dco2 = paco2_mmhg - 40.0f;
  if (dco2 >= 0.0f) {
    // Hypercapnic vasodilation (~3.2%/mmHg near 40-55 mmHg, saturating near maximal pial dilation)
    return clampf(1.0f + 0.72f * cv.co2_reactivity_reserve * std::tanh(dco2 / 21.0f), 1.0f, 1.72f);
  }
  // Hypocapnic vasoconstriction (~2.2%/mmHg near 40-28 mmHg, saturating near 0.56 floor)
  return clampf(1.0f + 0.44f * cv.co2_reactivity_reserve * std::tanh(dco2 / 14.0f), 0.55f, 1.0f);
}

/// Sleep-stage EEG spectral state, extracellular adenosine clearance, and AQP4 glymphatic coupling
/// (Borbely two-process model; Madsen 1991; Xie et al. 2013; Mander 2017; Fultz et al. 2019).
struct SleepEegGlymphaticState {
  float sws_delta_power_01 = 0.0f;      // N3 slow-wave delta (0.5-4 Hz) power fraction
  float rem_light_theta_01 = 0.0f;      // N1/N2 theta & sleep-spindle transition weight
  float task_beta_gamma_01 = 0.0f;      // Active prefrontal beta/gamma (13-80 Hz) load
  float aqp4_glymphatic_eff_01 = 1.0f;  // Perivascular AQP4 convective clearance efficiency
  float adenosine_clearance_mult = 1.0f;// Relative interstitial adenosine/metabolite clearance drive
  float cmro2_stage_mult = 1.0f;        // Stage-dependent cortical O2 metabolism multiplier
  float cbf_stage_mult = 1.0f;          // Coupled neurovascular CBF multiplier (Fox & Raichle)
  float csf_secretion_sleep_mult = 1.0f;// Nocturnal/SWS choroid-plexus & glymphatic flux drive
  float csf_wave_pulse_boost = 1.0f;    // Slow-wave hemodynamic-CSF coupling boost (Fultz 2019)
};

SleepEegGlymphaticState evaluate_sleep_eeg_glymphatic(
    float cognitive_load_01,
    float age_u,
    float age_sen,
    const CerebrovascularCompliance& cv,
    PosePreset pose,
    float core_temp_c) noexcept {
  SleepEegGlymphaticState sg{};
  const float cog = clamp01(cognitive_load_01);

  // Continuum mapped over cognitive_load_01:
  //   0.00..0.12 -> N3 slow-wave delta sleep (deep restorative glymphatic window)
  //   0.12..0.20 -> N1/N2 light sleep / drowsy theta
  //   0.20..0.35 -> Quiet wakefulness (alpha 8-12 Hz; default 0.25 = exact resting awake baseline)
  //   0.35..1.00 -> Active cognitive task (beta/gamma neurovascular hyperemia)
  const float raw_sws = 1.0f - smoothstep01(0.02f, 0.16f, cog);
  const float raw_light = (1.0f - smoothstep01(0.10f, 0.22f, cog)) * (1.0f - raw_sws);
  sg.task_beta_gamma_01 = smoothstep01(0.25f, 0.95f, cog);

  // Prefrontal slow-wave delta amplitude declines ~50% from 22y to 90y (Mander et al. 2017).
  sg.sws_delta_power_01 = raw_sws * clampf(1.0f - 0.32f * age_u - 0.20f * age_sen, 0.42f, 1.0f);
  sg.rem_light_theta_01 = raw_light;

  // Perivascular AQP4 polarization and arterial-pulsation-driven glymphatic pumping decline with
  // cerebrovascular stiffening and age-related astrocytic endfoot depolarization (Nedergaard 2020).
  sg.aqp4_glymphatic_eff_01 = clampf(
      (1.0f - 0.22f * age_u - 0.22f * age_sen) * (0.68f + 0.32f * cv.compliance_01),
      0.34f, 1.04f);

  const bool is_recumbent = (pose == PosePreset::LyingSupine || pose == PosePreset::LyingProne);
  const float posture_glymph = is_recumbent ? 1.12f : 0.95f;
  // Xie et al. (2013): interstitial space expands up to ~60% during young N3 slow-wave sleep,
  // accelerating convective adenosine and metabolic-waste clearance along perivenous pathways.
  const float isf_expansion =
      1.0f + (0.56f * sg.sws_delta_power_01 + 0.14f * sg.rem_light_theta_01) * posture_glymph *
                 sg.aqp4_glymphatic_eff_01;
  sg.adenosine_clearance_mult = clampf(
      (0.32f + 0.68f * isf_expansion) * sg.aqp4_glymphatic_eff_01, 0.30f, 1.75f);

  // Q10 cerebral metabolic thermal scaling (~2.15 per 10 deg C; exact 1.0f at 37.0 C).
  const float temp_c = clampf(core_temp_c, 32.0f, 41.5f);
  const float q10_mult = std::pow(2.15f, (temp_c - 37.0f) / 10.0f);

  // Resting quiet wakefulness (cog = 0.25) anchored cleanly at 1.00x;
  // N3 slow-wave sleep drops CMRO2 by ~19% and CBF by ~15% (Madsen et al. 1991),
  // whereas intense beta/gamma task load raises CMRO2 +11% and CBF +14%.
  sg.cmro2_stage_mult = clampf(
      (1.0f - 0.19f * raw_sws - 0.07f * raw_light + 0.11f * sg.task_beta_gamma_01) * q10_mult,
      0.62f, 1.38f);
  sg.cbf_stage_mult = clampf(
      (1.0f - 0.15f * raw_sws - 0.05f * raw_light + 0.14f * sg.task_beta_gamma_01) *
          (0.65f + 0.35f * q10_mult),
      0.68f, 1.35f);

  // Slow-wave sleep augments convective CSF-ISF exchange and coupled macroscopic CSF waves (Fultz 2019).
  sg.csf_secretion_sleep_mult =
      1.0f + (0.18f * sg.sws_delta_power_01 + 0.05f * sg.rem_light_theta_01) * sg.aqp4_glymphatic_eff_01;
  sg.csf_wave_pulse_boost = 1.0f + 0.18f * sg.sws_delta_power_01 * sg.aqp4_glymphatic_eff_01;
  return sg;
}

float posture_icp_offset_mmhg(PosePreset pose) noexcept {
  // Hydrostatic jugular venous siphon effect on baseline ICP (Magnaes 1976; Petersen et al. 2016):
  // Standing/sitting lowers baseline ICP modestly relative to supine recumbency while staying in
  // normal physiological range; microgravity removes gravitational venous drainage.
  switch (pose) {
    case PosePreset::Standing:
      return -0.5f;
    case PosePreset::Sitting:
      return -0.3f;
    case PosePreset::LyingSupine:
    case PosePreset::LyingProne:
      return 1.1f;
    case PosePreset::Lithotomy:
      return 1.4f;
    case PosePreset::MicrogravityNeutral:
      return 2.4f;
    case PosePreset::CustomDynamic:
      return 0.0f;
  }
  return 0.0f;
}

}  // namespace

CnsPhysiologyState evaluate_cns_physiology(
    const BodyGenome& genome,
    const CnsPhysiologyInput& in) noexcept {
  CnsPhysiologyState s{};

  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float is_male = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float height_m = clampf(static_cast<float>(genome.height_m), 1.40f, 2.20f);
  const float h_ref = (is_male > 0.5f) ? 1.78f : 1.66f;
  const float h_scale = std::pow(height_m / h_ref, 0.55f);

  // Continuous adult aging ramps: strictly 0.0f at 22y young baseline, resolving 85y -> 90y -> 95y
  // nonagenarian cerebrovascular stiffening, parenchymal atrophy, and glymphatic senescence.
  const float age_u = clamp01((age - 22.0f) / 68.0f);
  const float age_sen = smoothstep01(60.0f, 92.0f, age);

  // 1. Adult Brain Volume & Senescence (Dekaban & Sadowsky 1978; Ruigrok et al. 2014; Fotenos 2005)
  // Young adult baseline: ~1260 cm^3 female (1.66m -> ~1293 cm^3 at 1.74m), ~1410 cm^3 male (1.78m).
  const float young_vol = (1260.0f + 150.0f * is_male) * h_scale;
  // Post-40 cortical & white-matter volume loss (~0.24%/yr from 40-65, accelerating to ~0.42%/yr >65,
  // with late-life nonagenarian white-matter leukoaraiosis/volume loss up to ~17.8% by 90-95y).
  const float yrs_40 = std::max(0.0f, age - 40.0f);
  const float yrs_65 = std::max(0.0f, age - 65.0f);
  const float atrophy = clampf(0.0024f * yrs_40 + 0.0018f * yrs_65 + 0.010f * age_sen, 0.0f, 0.185f);
  s.age_atrophy_fraction = atrophy;
  s.brain_volume_cm3 = young_vol * (1.0f - atrophy);
  s.brain_mass_g = s.brain_volume_cm3 * 1.036f;  // Clinical adult brain density ~1.036 g/cm^3

  // Cortical gray matter declines slightly faster early in aging; deep white matter accelerates >70y.
  const float gm_frac = clampf(0.555f - 0.052f * (atrophy / 0.15f) + 0.006f * age_sen, 0.48f, 0.57f);
  s.gray_matter_volume_cm3 = s.brain_volume_cm3 * gm_frac;
  s.white_matter_volume_cm3 = s.brain_volume_cm3 * (1.0f - gm_frac);

  // 2. Cerebrovascular Compliance & Sleep-Stage EEG / Adenosine Glymphatic Sub-Models
  const CerebrovascularCompliance cv = evaluate_cerebrovascular_compliance(genome, age_u, age_sen);
  const SleepEegGlymphaticState sg = evaluate_sleep_eeg_glymphatic(
      in.cognitive_load_01, age_u, age_sen, cv, genome.initial_pose,
      static_cast<float>(genome.physiology.core_temperature_c));

  // 3. Monro-Kellie Vault Compensation (CSF expands ex-vacuo as parenchyma shrinks with age)
  const float ex_vacuo_csf = young_vol * atrophy * 0.72f;
  const float mass_ml = std::max(0.0f, in.intracranial_mass_ml);
  // CSF & venous blood displace first (larger spatial buffer in aged ex-vacuo vault) before steep elastance rise.
  const float csf_buffer_cap = 38.0f + 16.0f * (atrophy / 0.15f);
  const float csf_displaced = std::min(mass_ml * 0.65f, csf_buffer_cap);
  s.csf_total_volume_ml = clampf(138.0f + 8.0f * is_male + ex_vacuo_csf - csf_displaced, 75.0f, 310.0f);
  s.ventricular_volume_ml = clampf(
      (22.0f + 4.0f * is_male) * (1.0f + 3.6f * atrophy) - csf_displaced * 0.25f, 14.0f, 105.0f);
  s.evans_index = clampf(0.242f + 0.068f * (atrophy / 0.14f), 0.22f, 0.35f);

  // Intracranial blood volume (~126-140 mL), coupled to PaCO2 arteriolar dilation & sleep/vascular compliance
  const float paco2 = clampf(in.paco2_mmhg, 20.0f, 75.0f);
  const float co2_vaso = evaluate_paco2_vasoreactivity(paco2, cv);
  const float venous_age_shrink = 1.0f - 0.05f * age_sen;
  s.intracranial_blood_ml = clampf(
      (126.0f + 12.0f * is_male) * venous_age_shrink * (0.85f + 0.15f * co2_vaso) - mass_ml * 0.20f,
      75.0f, 190.0f);

  // Marmarou exponential Pressure-Volume Index (PVI) curve for ICP (normal adult 7-15 mmHg)
  const float net_mass_stress = std::max(0.0f, mass_ml - 12.0f * (1.0f + 2.5f * atrophy));
  const float pvi_ml = clampf(
      (24.0f + 5.0f * (atrophy / 0.15f)) * (0.76f + 0.24f * cv.compliance_01), 16.0f, 34.0f);
  const float hypercapnia_icp = 0.032f * std::max(0.0f, paco2 - 40.0f) * cv.co2_reactivity_reserve;
  const float base_icp = clampf(
      10.1f + posture_icp_offset_mmhg(genome.initial_pose) + hypercapnia_icp - 1.15f * (atrophy / 0.14f),
      6.5f, 16.0f);
  const float marmarou_exp = (net_mass_stress * kLn10) / (2.0f * pvi_ml);
  s.icp_mmhg = clampf(base_icp * std::exp(marmarou_exp), 5.0f, 65.0f);

  const float map = clampf(in.map_mmhg, 35.0f, 200.0f);
  s.cpp_mmhg = std::max(5.0f, map - s.icp_mmhg);

  // 4. Lassen-Ursino Cerebral Autoregulation (MAP 50..150 mmHg), Neurovascular Coupling & CMRO2
  const float auto_mult = evaluate_lassen_autoregulation(s.cpp_mmhg, cv);
  // Healthy CBF declines ~18-20% across 22y -> 90y (Martin et al. 1991; Tarumi & Zhang 2018),
  // driven by microvascular rarefaction and reduced endothelial compliance.
  const float age_cbf_fac = clampf(1.0f - 0.13f * age_u - 0.065f * age_sen, 0.76f, 1.0f);
  const float base_cbf = 51.8f * age_cbf_fac * sg.cbf_stage_mult;
  s.cbf_ml_100g_min = clampf(base_cbf * auto_mult * co2_vaso, 10.0f, 115.0f);
  s.total_cbf_ml_min = s.cbf_ml_100g_min * (s.brain_mass_g / 100.0f);
  const float co_ml_min = std::max(1800.0f, in.cardiac_output_l_min * 1000.0f);
  s.cbf_co_fraction_pct = clampf(100.0f * s.total_cbf_ml_min / co_ml_min, 4.0f, 34.0f);

  // Cerebral Metabolic Rate of Oxygen (CMRO2) with O2-extraction-fraction (OEF) ischemic reserve:
  // mild hypoperfusion is partially buffered by OEF elevation before CMRO2 falls steeply.
  const float ischemia_o2_fac = clampf(std::min(1.0f, auto_mult * 1.18f), 0.35f, 1.0f);
  const float base_cmro2 = 3.36f - 0.28f * (atrophy / 0.15f) - 0.12f * age_sen;
  s.cmro2_ml_100g_min = clampf(base_cmro2 * sg.cmro2_stage_mult * ischemia_o2_fac, 1.2f, 5.0f);
  // 1 mL O2 consumed ~ 20.1 J -> /60s = 0.335 W per mL O2/min (~15-21 W resting adult brain)
  const float total_o2_ml_min = s.cmro2_ml_100g_min * (s.brain_mass_g / 100.0f);
  s.brain_power_w = total_o2_ml_min * 0.335f;

  // 5. Choroid Plexus CSF Secretion, Glymphatic Turnover & Windkessel-Coupled Aqueduct Pulsation
  // Choroid plexus epithelial atrophy reduces basal secretion ~0.36 mL/min (22y) -> ~0.23 mL/min (90y),
  // while slow-wave sleep adenosine-clearance cycles augment nocturnal CSF-ISF convective turnover
  // (Silverberg et al. 2001; Xie et al. 2013).
  const float basal_csf_sec = 0.36f * (1.0f - 0.20f * age_u - 0.14f * age_sen);
  const float icp_sec_brake = clampf(1.0f - 0.010f * std::max(0.0f, s.icp_mmhg - 15.0f), 0.60f, 1.0f);
  s.csf_production_ml_min = clampf(
      basal_csf_sec * sg.csf_secretion_sleep_mult * icp_sec_brake *
          (0.92f + 0.08f * clampf(sg.adenosine_clearance_mult, 0.40f, 1.50f)),
      0.18f, 0.46f);
  s.csf_daily_turnover = (s.csf_production_ml_min * 1440.0f) / std::max(60.0f, s.csf_total_volume_ml);

  // Cardiac-coupled ICP percussion (P1), tidal (P2), and dicrotic (P3) waveform:
  // reduced 90y cerebrovascular compliance and elevated ICP boost the P2 tidal reflection wave,
  // driving hyperdynamic aqueductal CSF stroke excursion (Greitz 1993; Bateman 2008).
  const float ph = in.cardiac_phase_01 - std::floor(in.cardiac_phase_01);
  const float icp_elastance_01 = clamp01((s.icp_mmhg - 10.0f) / 30.0f);
  const float stiffness_01 = clamp01(1.0f - cv.compliance_01);
  const float p2_tidal_weight = 0.30f + 0.22f * stiffness_01 + 0.28f * icp_elastance_01;
  const float p3_dicrotic_weight = 0.10f * cv.compliance_01;
  const float raw_pulse =
      std::sin(2.0f * kPi * (ph - 0.08f)) +
      p2_tidal_weight * std::sin(4.0f * kPi * (ph - 0.10f)) +
      p3_dicrotic_weight * std::sin(6.0f * kPi * (ph - 0.14f));
  const float norm_gain = 0.80f / (1.0f + 0.42f * (p2_tidal_weight - 0.30f));
  s.cortical_pulse_scale = clampf(raw_pulse * norm_gain, -1.0f, 1.0f);
  s.aqueduct_pulse_mm =
      0.38f * cv.windkessel_pulse_gain * sg.csf_wave_pulse_boost * (1.0f + 0.25f * icp_elastance_01) *
      s.cortical_pulse_scale;

  return s;
}

}  // namespace bs::physiology
