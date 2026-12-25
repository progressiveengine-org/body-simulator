// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/cns_physiology.h"

#include <algorithm>
#include <cmath>

namespace bs::physiology {

namespace {
constexpr float kPi = 3.14159265358979323846f;
}

CnsPhysiologyState evaluate_cns_physiology(
    const BodyGenome& genome,
    const CnsPhysiologyInput& in) noexcept {
  CnsPhysiologyState s{};

  const float age = static_cast<float>(std::clamp(genome.age_years, 18.0, 95.0));
  const float is_male = (genome.sex == BiologicalSex::Male) ? 1.0f : 0.0f;
  const float height_m = static_cast<float>(std::clamp(genome.height_m, 1.40, 2.20));
  const float h_ref = is_male > 0.5f ? 1.78f : 1.66f;
  const float h_scale = std::pow(height_m / h_ref, 0.55f);

  // 1. Adult Brain Volume & Senescence (Dekaban & Sadowsky 1978; Ruigrok et al. 2014; Fotenos 2005)
  // Young adult baseline: ~1260 cm^3 female (1.66m -> ~1290 cm^3 at 1.74m), ~1410 cm^3 male (1.78m).
  const float young_vol = (1260.0f + 150.0f * is_male) * h_scale;
  // Post-40 cortical & white-matter volume loss (~0.24%/yr from 40-65, accelerating to ~0.42%/yr after 65)
  const float yrs_40 = std::max(0.0f, age - 40.0f);
  const float yrs_65 = std::max(0.0f, age - 65.0f);
  const float atrophy = std::clamp(0.0024f * yrs_40 + 0.0018f * yrs_65, 0.0f, 0.165f);
  s.age_atrophy_fraction = atrophy;
  s.brain_volume_cm3 = young_vol * (1.0f - atrophy);
  s.brain_mass_g = s.brain_volume_cm3 * 1.036f;  // Clinical adult brain density ~1.036 g/cm^3

  // Cortical gray matter declines slightly faster than white matter across adult lifespan
  const float gm_frac = std::clamp(0.555f - 0.055f * (atrophy / 0.15f), 0.48f, 0.57f);
  s.gray_matter_volume_cm3 = s.brain_volume_cm3 * gm_frac;
  s.white_matter_volume_cm3 = s.brain_volume_cm3 * (1.0f - gm_frac);

  // 2. Monro-Kellie Vault Compensation (CSF expands ex-vacuo as parenchyma shrinks with age)
  const float ex_vacuo_csf = young_vol * atrophy * 0.72f;
  const float mass_ml = std::max(0.0f, in.intracranial_mass_ml);
  // CSF & venous blood displace first (~15 mL buffer) before steep exponential Elastance rise!
  const float csf_displaced = std::min(mass_ml * 0.65f, 38.0f);
  s.csf_total_volume_ml = std::clamp(138.0f + 8.0f * is_male + ex_vacuo_csf - csf_displaced, 75.0f, 290.0f);
  s.ventricular_volume_ml = std::clamp((22.0f + 4.0f * is_male) * (1.0f + 3.6f * atrophy) - csf_displaced * 0.25f, 14.0f, 95.0f);
  s.evans_index = std::clamp(0.242f + 0.068f * (atrophy / 0.14f), 0.22f, 0.34f);

  // Intracranial blood volume (~125-140 mL, modestly displaced under mass effect)
  const float paco2 = std::clamp(in.paco2_mmhg, 20.0f, 75.0f);
  const float co2_vaso = std::clamp(1.0f + 0.028f * (paco2 - 40.0f), 0.58f, 1.65f);
  s.intracranial_blood_ml = std::clamp((126.0f + 12.0f * is_male) * (0.85f + 0.15f * co2_vaso) - mass_ml * 0.20f, 75.0f, 185.0f);

  // Marmarou exponential pressure-volume curve for ICP (normal 7-15 mmHg supine)
  const float net_mass_stress = std::max(0.0f, mass_ml - 12.0f * (1.0f + 2.5f * atrophy));
  const float base_icp = 9.8f + 0.025f * std::max(0.0f, paco2 - 40.0f) - 1.2f * (atrophy / 0.14f);
  s.icp_mmhg = std::clamp(base_icp * std::exp(0.048f * net_mass_stress), 5.0f, 65.0f);

  const float map = std::clamp(in.map_mmhg, 35.0f, 200.0f);
  s.cpp_mmhg = std::max(5.0f, map - s.icp_mmhg);

  // 3. Lassen Autoregulatory CBF Curve (plateau across CPP 55-140 mmHg, steep drop below 55 mmHg)
  float auto_mult = 1.0f;
  if (s.cpp_mmhg < 55.0f) {
    auto_mult = std::clamp(s.cpp_mmhg / 55.0f, 0.15f, 1.0f);
  } else if (s.cpp_mmhg > 140.0f) {
    auto_mult = 1.0f + (s.cpp_mmhg - 140.0f) * 0.009f;  // Breakthrough hyperperfusion
  }
  const float cog = std::clamp(in.cognitive_load_01, 0.0f, 1.0f);
  const float age_cbf_fac = 1.0f - 0.14f * std::clamp((age - 25.0f) / 65.0f, 0.0f, 1.0f);
  const float base_cbf = 52.0f * age_cbf_fac * (0.94f + 0.12f * cog);
  s.cbf_ml_100g_min = std::clamp(base_cbf * auto_mult * co2_vaso, 12.0f, 110.0f);
  s.total_cbf_ml_min = s.cbf_ml_100g_min * (s.brain_mass_g / 100.0f);
  const float co_ml_min = std::max(1800.0f, in.cardiac_output_l_min * 1000.0f);
  s.cbf_co_fraction_pct = std::clamp(100.0f * s.total_cbf_ml_min / co_ml_min, 4.0f, 32.0f);

  // Cerebral metabolic rate of oxygen & metabolic power (~20 W resting adult brain)
  s.cmro2_ml_100g_min = std::clamp((3.32f - 0.30f * (atrophy / 0.15f)) * (0.93f + 0.14f * cog) * std::min(1.0f, auto_mult * 1.15f), 1.4f, 4.8f);
  // 1 mL O2 consumed ~ 20.1 J -> /60s = 0.335 W per mL O2/min
  const float total_o2_ml_min = s.cmro2_ml_100g_min * (s.brain_mass_g / 100.0f);
  s.brain_power_w = total_o2_ml_min * 0.335f;

  // 4. Choroid Plexus CSF Secretion (~0.35 mL/min = 504 mL/day) & Cardiac Systolic Pulsation
  s.csf_production_ml_min = std::clamp(0.36f - 0.06f * std::clamp((age - 25.0f) / 70.0f, 0.0f, 1.0f), 0.24f, 0.42f);
  s.csf_daily_turnover = (s.csf_production_ml_min * 1440.0f) / std::max(60.0f, s.csf_total_volume_ml);

  const float ph = in.cardiac_phase_01 - std::floor(in.cardiac_phase_01);
  // Systolic arterial pressure wave peaks at ph ~ 0.24, driving slight caudal brainstem/CSF pulse
  const float pulse = std::sin(2.0f * kPi * (ph - 0.08f)) + 0.32f * std::sin(4.0f * kPi * (ph - 0.08f));
  s.cortical_pulse_scale = std::clamp(pulse * 0.80f, -1.0f, 1.0f);
  s.aqueduct_pulse_mm = 0.38f * s.cortical_pulse_scale;

  return s;
}

}  // namespace bs::physiology
