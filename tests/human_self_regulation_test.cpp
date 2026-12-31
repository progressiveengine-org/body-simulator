// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone unit & closed-loop physiological verification suite for the Unified Whole-Body
 * Human Physiological & Behavioral Self-Regulation Engine (`human_self_regulation.h/.cpp`).
 *
 * Verifies BOTH editions (`BS_EDITION_FULL == 1` and `BS_EDITION_FULL == 0`) with Release-active
 * `require(...)` checks across all 10 coupled closed-loop self-regulation systems:
 *   1. Hypothalamic Thermoregulation (Hot 36 C + Workout vs Cold 8 C + Water Contact).
 *   2. Respiratory Chemoreflex (Voluntary Breath-Hold Breakpoint, Recovery Gasp, Alveolar Sigh
 *      & Conscious Slow 4-7-8 Vagal Paced Breathing).
 *   3. Carotid/Aortic Baroreflex (Supine -> Standing MAP Dip & HR Surge Recovery, Dehydrated &
 *      Post-Hemorrhage Orthostatic Dizziness, and Mammalian Diving Reflex Cold-Face Bradycardia).
 *   4. Ocular Tear-Film Evaporation, Periodic Blinking, Reflex Lacrimation & Pupillary Light Reflex.
 *   5. Fluid-Electrolyte Osmoregulation (Dehydrated vs 600 mL Water Bolus: Plasma Osmolality,
 *      ADH, Thirst, Renal Diuresis & Urine Osmolarity).
 *   6. Airway Protective Reflexes (Sneeze Phases, Cough Pressure Spike, Saliva Swallow),
 *      Postural Micro-Sway & Weight-Shift, Prolonged-Posture Stretch Relief, Nociception /
 *      Itch Self-Control, Borbely Two-Process Sleep Homeostasis (18 h Wake -> 8 h Sleep),
 *      Circadian Core Temp / Melatonin Light Suppression, Adult Age [18..95] Clamping,
 *      NaN Sanitization, and Cross-Module Coupling Adapters.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "physiology/human_self_regulation.h"

namespace {

int g_checks = 0;

void require(bool cond, const char* msg, int line) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "[FAIL] human_self_regulation_test:%d: %s\n", line, msg);
    std::exit(EXIT_FAILURE);
  }
}

#define BS_REQUIRE(cond, msg) require((cond), (msg), __LINE__)

void verify_all_finite(const bs::physiology::SelfRegulationSnapshot& s) {
  BS_REQUIRE(std::isfinite(s.evaluated_age_years), "evaluated_age_years finite");
  BS_REQUIRE(std::isfinite(s.elapsed_time_s), "elapsed_time_s finite");

  // Loop 1
  BS_REQUIRE(std::isfinite(s.thermo.core_temp_c), "core_temp_c finite");
  BS_REQUIRE(std::isfinite(s.thermo.core_setpoint_c), "core_setpoint_c finite");
  BS_REQUIRE(std::isfinite(s.thermo.mean_skin_temp_c), "mean_skin_temp_c finite");
  BS_REQUIRE(std::isfinite(s.thermo.skin_blood_flow_scale), "skin_blood_flow_scale finite");
  BS_REQUIRE(std::isfinite(s.thermo.sweat_rate_ml_min), "sweat_rate_ml_min finite");
  BS_REQUIRE(std::isfinite(s.thermo.skin_wetness_01), "skin_wetness_01 finite");
  BS_REQUIRE(std::isfinite(s.thermo.piloerection_01), "piloerection_01 finite");
  BS_REQUIRE(std::isfinite(s.thermo.shiver_intensity_01), "shiver_intensity_01 finite");
  BS_REQUIRE(std::isfinite(s.thermo.metabolic_heat_w), "metabolic_heat_w finite");

  // Loop 2
  BS_REQUIRE(std::isfinite(s.resp.paco2_mmhg), "paco2_mmhg finite");
  BS_REQUIRE(std::isfinite(s.resp.pao2_mmhg), "pao2_mmhg finite");
  BS_REQUIRE(std::isfinite(s.resp.spo2_01), "spo2_01 finite");
  BS_REQUIRE(std::isfinite(s.resp.resp_rate_bpm), "resp_rate_bpm finite");
  BS_REQUIRE(std::isfinite(s.resp.tidal_volume_l), "tidal_volume_l finite");

  // Loop 3
  BS_REQUIRE(std::isfinite(s.cardio.heart_rate_bpm), "heart_rate_bpm finite");
  BS_REQUIRE(std::isfinite(s.cardio.map_mmhg), "map_mmhg finite");
  BS_REQUIRE(std::isfinite(s.cardio.systolic_bp_mmhg), "systolic_bp_mmhg finite");
  BS_REQUIRE(std::isfinite(s.cardio.diastolic_bp_mmhg), "diastolic_bp_mmhg finite");
  BS_REQUIRE(std::isfinite(s.cardio.venous_pooling_ml), "venous_pooling_ml finite");
  BS_REQUIRE(std::isfinite(s.cardio.orthostatic_dizziness_01), "orthostatic_dizziness_01 finite");
  BS_REQUIRE(std::isfinite(s.cardio.diving_bradycardia_bpm), "diving_bradycardia_bpm finite");

  // Loop 4
  BS_REQUIRE(std::isfinite(s.ocular.tear_film_thickness_um), "tear_film_thickness_um finite");
  BS_REQUIRE(std::isfinite(s.ocular.reflex_tear_rate_ml_min), "reflex_tear_rate_ml_min finite");
  BS_REQUIRE(std::isfinite(s.ocular.pupil_diameter_mm), "pupil_diameter_mm finite");

  // Loop 5
  BS_REQUIRE(std::isfinite(s.airway.oral_saliva_pool_ml), "oral_saliva_pool_ml finite");
  BS_REQUIRE(std::isfinite(s.airway.intrathoracic_pressure_cmh2o), "intrathoracic_pressure finite");

  // Loop 6
  BS_REQUIRE(std::isfinite(s.osmo.hydration_01), "hydration_01 finite");
  BS_REQUIRE(std::isfinite(s.osmo.plasma_osmolality_mosm), "plasma_osmolality_mosm finite");
  BS_REQUIRE(std::isfinite(s.osmo.adh_level_01), "adh_level_01 finite");
  BS_REQUIRE(std::isfinite(s.osmo.thirst_drive_01), "thirst_drive_01 finite");
  BS_REQUIRE(std::isfinite(s.osmo.urine_production_ml_min), "urine_production_ml_min finite");
  BS_REQUIRE(std::isfinite(s.osmo.urine_osmolarity_mosm), "urine_osmolarity_mosm finite");

  // Loop 7-10
  BS_REQUIRE(std::isfinite(s.posture.sway_x_mm), "sway_x_mm finite");
  BS_REQUIRE(std::isfinite(s.posture.sway_z_mm), "sway_z_mm finite");
  BS_REQUIRE(std::isfinite(s.posture.stance_bias_lr), "stance_bias_lr finite");
  BS_REQUIRE(std::isfinite(s.nociception.wound_guarding_01), "wound_guarding_01 finite");
  BS_REQUIRE(std::isfinite(s.autonomic.sympathetic_tone_01), "sympathetic_tone_01 finite");
  BS_REQUIRE(std::isfinite(s.autonomic.parasympathetic_vagal_tone_01), "vagal_tone_01 finite");
  BS_REQUIRE(std::isfinite(s.autonomic.cortisol_01), "cortisol_01 finite");
  BS_REQUIRE(std::isfinite(s.autonomic.adrenaline_01), "adrenaline_01 finite");
  BS_REQUIRE(std::isfinite(s.sleep.adenosine_sleep_pressure_01), "adenosine finite");
  BS_REQUIRE(std::isfinite(s.sleep.melatonin_01), "melatonin finite");
  BS_REQUIRE(std::isfinite(s.sleep.eyelid_droop_01), "eyelid_droop finite");
}

// ================================================================================================
// Test 1: Hypothalamic Thermoregulation (Hot 36 C + Workout vs Cold 8 C + Water Contact)
// ================================================================================================
void test_thermoregulation_loop() {
  using namespace bs::physiology;

  // 1A. Hot 36 C + vigorous workout (7.5 MET) for 20 minutes
  HumanSelfRegulationEngine hot_eng;
  hot_eng.reset(0.70f, 14.0f, PostureMode::Standing);
  SelfRegulationInput hot_in{};
  hot_in.ambient_temp_c = 36.0f;
  hot_in.ambient_humidity_01 = 0.45f;
  hot_in.air_speed_m_s = 0.6f;
  hot_in.clothing_insulation_clo = 0.35f;
  hot_in.metabolic_met = 7.5f;
  hot_in.time_of_day_override_hours = 14.0f;

  for (int i = 0; i < 1200; ++i) {
    hot_eng.step(hot_in, 1.0f);
  }
  const auto& hs = hot_eng.state();
  verify_all_finite(hs);
  std::printf("[T1A Hot 36C Workout] core=%.2f C skin=%.2f C sweat=%.2f mL/min sbf=%.2fx heat_urge=%.2f\n",
              static_cast<double>(hs.thermo.core_temp_c),
              static_cast<double>(hs.thermo.mean_skin_temp_c),
              static_cast<double>(hs.thermo.sweat_rate_ml_min),
              static_cast<double>(hs.thermo.skin_blood_flow_scale),
              static_cast<double>(hs.thermo.heat_shed_urge_01));

  BS_REQUIRE(hs.thermo.sweat_rate_ml_min > 8.0f, "Hot workout must elevate sweating > 8 mL/min");
  BS_REQUIRE(hs.thermo.skin_blood_flow_scale > 2.5f, "Hot workout must trigger cutaneous vasodilation");
  BS_REQUIRE(hs.thermo.vasodilation_01 > 0.55f, "Hot workout vasodilation_01 > 0.55");
  BS_REQUIRE(hs.thermo.piloerection_01 < 0.20f, "Hot workout should not trigger cold goosebumps");
  BS_REQUIRE(hs.thermo.shiver_intensity_01 < 0.05f, "Hot workout should not shiver");
  BS_REQUIRE(hs.thermo.heat_shed_urge_01 > 0.55f, "Hot workout raises behavioral heat-shed urge");
  BS_REQUIRE(hs.thermo.core_temp_c > 37.0f && hs.thermo.core_temp_c < 39.5f,
             "Evaporative cooling keeps workout core temp bounded safely");

  // 1B. Cold 8 C light-clothed exposure for 20 minutes
  HumanSelfRegulationEngine cold_eng;
  cold_eng.reset(0.65f, 14.0f, PostureMode::Standing);
  SelfRegulationInput cold_in{};
  cold_in.ambient_temp_c = 8.0f;
  cold_in.ambient_humidity_01 = 0.50f;
  cold_in.air_speed_m_s = 0.5f;
  cold_in.clothing_insulation_clo = 0.45f;
  cold_in.metabolic_met = 1.15f;
  cold_in.time_of_day_override_hours = 14.0f;

  for (int i = 0; i < 1200; ++i) {
    cold_eng.step(cold_in, 1.0f);
  }
  const auto& cs = cold_eng.state();
  verify_all_finite(cs);
  std::printf("[T1B Cold 8C] core=%.2f C skin=%.2f C sbf=%.2fx pilo=%.2f shiver=%.2f heat_w=%.1f (BMR=%.1f)\n",
              static_cast<double>(cs.thermo.core_temp_c),
              static_cast<double>(cs.thermo.mean_skin_temp_c),
              static_cast<double>(cs.thermo.skin_blood_flow_scale),
              static_cast<double>(cs.thermo.piloerection_01),
              static_cast<double>(cs.thermo.shiver_intensity_01),
              static_cast<double>(cs.thermo.metabolic_heat_w),
              static_cast<double>(cs.thermo.basal_metabolic_w));

  BS_REQUIRE(cs.thermo.skin_blood_flow_scale < 0.45f, "Cold 8C activates cutaneous vasoconstriction");
  BS_REQUIRE(cs.thermo.vasoconstriction_01 > 0.65f, "Cold 8C vasoconstriction_01 > 0.65");
  BS_REQUIRE(cs.thermo.piloerection_01 > 0.60f, "Cold 8C activates goosebumps piloerection > 0.6");
  BS_REQUIRE(cs.thermo.shiver_intensity_01 > 0.50f, "Cold 8C activates shivering thermogenesis > 0.5");
  BS_REQUIRE(cs.thermo.metabolic_heat_w > cs.thermo.basal_metabolic_w * 2.0f,
             "Shivering strongly raises metabolic heat production");
  BS_REQUIRE(cs.thermo.core_temp_c >= 35.8f && cs.thermo.core_temp_c <= 37.2f,
             "Cold defense keeps core temperature bounded safely");
  BS_REQUIRE(cs.thermo.cold_seek_warmth_urge_01 > 0.60f, "Cold 8C triggers seek-clothing urge");

  // 1C. Cold water shower/splash rapidly cools skin faster than dry air
  HumanSelfRegulationEngine shower_eng;
  shower_eng.reset(0.65f, 14.0f, PostureMode::Standing);
  SelfRegulationInput shower_in = cold_in;
  shower_in.ambient_temp_c = 22.0f;
  shower_in.clothing_insulation_clo = 0.05f;
  shower_in.water_contact_active = true;
  shower_in.water_contact_temp_c = 12.0f;
  shower_in.water_contact_coverage_01 = 0.60f;
  shower_in.skin_wetness_01 = 0.90f;
  for (int i = 0; i < 60; ++i) {
    shower_eng.step(shower_in, 1.0f);
  }
  BS_REQUIRE(shower_eng.state().thermo.mean_skin_temp_c < 24.0f,
             "Cold 12C shower rapidly drops skin temperature");
  BS_REQUIRE(shower_eng.state().thermo.piloerection_01 > 0.60f,
             "Cold 12C shower triggers rapid piloerection");
}

// ================================================================================================
// Test 2: Breath-Hold Breakpoint, Recovery Gasp, Sigh & Conscious Slow 4-7-8 Vagal Breathing
// ================================================================================================
void test_respiratory_breath_hold_and_slow_breathing() {
  using namespace bs::physiology;

  // 2A. Voluntary Breath-Hold -> PaCO2 rises, SpO2 drops -> involuntary breakpoint + recovery gasp
  HumanSelfRegulationEngine bh_eng;
  bh_eng.reset(0.65f, 11.0f, PostureMode::Sitting);
  SelfRegulationInput in{};
  in.posture = PostureMode::Sitting;
  in.voluntary_breath_hold = true;

  const float init_paco2 = bh_eng.state().resp.paco2_mmhg;
  const float init_spo2 = bh_eng.state().resp.spo2_01;

  bool broke = false;
  float break_time_s = 0.0f;
  float peak_paco2 = init_paco2;
  float min_spo2 = init_spo2;
  float peak_gasp_vt = 0.0f;

  for (int i = 0; i < 480; ++i) {  // up to 120 s at 0.25 s
    const auto& s = bh_eng.step(in, 0.25f);
    peak_paco2 = std::max(peak_paco2, s.resp.paco2_mmhg);
    min_spo2 = std::min(min_spo2, s.resp.spo2_01);
    if (s.resp.breath_hold_broken && !broke) {
      broke = true;
      break_time_s = s.elapsed_time_s;
    }
    if (broke) {
      peak_gasp_vt = std::max(peak_gasp_vt, s.resp.tidal_volume_l);
    }
  }
  const auto& post_gasp = bh_eng.state();
  verify_all_finite(post_gasp);
  std::printf("[T2A Breath-Hold] break_t=%.1fs peak_PaCO2=%.1f min_SpO2=%.3f gasp_VT=%.2fL rec_PaCO2=%.1f rec_SpO2=%.3f\n",
              static_cast<double>(break_time_s),
              static_cast<double>(peak_paco2),
              static_cast<double>(min_spo2),
              static_cast<double>(peak_gasp_vt),
              static_cast<double>(post_gasp.resp.paco2_mmhg),
              static_cast<double>(post_gasp.resp.spo2_01));

  BS_REQUIRE(peak_paco2 >= 55.5f, "Breath-hold must raise PaCO2 toward breakpoint");
  BS_REQUIRE(min_spo2 < init_spo2 - 0.05f, "Breath-hold must lower SpO2 meaningfully");
  BS_REQUIRE(broke, "Involuntary breath-hold breakpoint must trigger");
  BS_REQUIRE(break_time_s >= 25.0f && break_time_s <= 115.0f, "Breath-hold breakpoint occurs in realistic window");
  BS_REQUIRE(peak_gasp_vt > 1.25f, "Breakpoint triggers deep recovery gasp tidal volume > 1.25 L");
  BS_REQUIRE(post_gasp.resp.paco2_mmhg < peak_paco2 - 8.0f, "Recovery breathing clears PaCO2");
  BS_REQUIRE(post_gasp.resp.spo2_01 > 0.95f, "Recovery breathing restores SpO2 > 0.95");

  // 2B. Conscious slow 4-7-8 breathing boosts parasympathetic vagal tone and lowers HR
  HumanSelfRegulationEngine pace_eng;
  pace_eng.reset(0.65f, 11.0f, PostureMode::Sitting);
  SelfRegulationInput base_in{};
  base_in.posture = PostureMode::Sitting;
  base_in.psychological_stress_01 = 0.35f;  // Mild everyday tension
  for (int i = 0; i < 60; ++i) {
    pace_eng.step(base_in, 1.0f);
  }
  const float base_hr = pace_eng.state().cardio.heart_rate_bpm;
  const float base_vagal = pace_eng.state().autonomic.parasympathetic_vagal_tone_01;
  const float base_rr = pace_eng.state().resp.resp_rate_bpm;

  SelfRegulationInput slow_in = base_in;
  slow_in.conscious_slow_breathing = true;
  for (int i = 0; i < 90; ++i) {
    pace_eng.step(slow_in, 1.0f);
  }
  const auto& ps = pace_eng.state();
  verify_all_finite(ps);
  std::printf("[T2B 4-7-8 Paced] RR %.1f -> %.1f bpm, vagal %.3f -> %.3f, HR %.1f -> %.1f bpm\n",
              static_cast<double>(base_rr),
              static_cast<double>(ps.resp.resp_rate_bpm),
              static_cast<double>(base_vagal),
              static_cast<double>(ps.autonomic.parasympathetic_vagal_tone_01),
              static_cast<double>(base_hr),
              static_cast<double>(ps.cardio.heart_rate_bpm));

  BS_REQUIRE(ps.resp.resp_rate_bpm < 6.0f, "4-7-8 breathing slows respiratory rate < 6 bpm");
  BS_REQUIRE(ps.resp.paced_breathing_vagal_boost_01 > 0.70f, "4-7-8 breathing activates vagal boost");
  BS_REQUIRE(ps.autonomic.parasympathetic_vagal_tone_01 > base_vagal + 0.15f,
             "4-7-8 breathing significantly raises parasympathetic vagal tone");
  BS_REQUIRE(ps.cardio.heart_rate_bpm < base_hr - 5.0f,
             "4-7-8 breathing measurably lowers heart rate");
  BS_REQUIRE(ps.resp.spo2_01 > 0.95f && ps.resp.paco2_mmhg >= 32.0f && ps.resp.paco2_mmhg <= 46.0f,
             "4-7-8 breathing maintains healthy eucapnic oxygenation");

  // 2C. Spontaneous alveolar sigh every ~280..360 s
  HumanSelfRegulationEngine sigh_eng;
  sigh_eng.reset(0.65f, 11.0f, PostureMode::Sitting);
  SelfRegulationInput quiet_in{};
  quiet_in.posture = PostureMode::Sitting;
  for (int i = 0; i < 400; ++i) {
    sigh_eng.step(quiet_in, 1.0f);
  }
  BS_REQUIRE(sigh_eng.state().resp.sigh_count >= 1u, "Spontaneous alveolar sigh fires within 400 s");
}

// ================================================================================================
// Test 3: Orthostatic Baroreflex (Euhydrated & Dehydrated) + Mammalian Diving Reflex
// ================================================================================================
void test_baroreflex_orthostasis_and_diving_reflex() {
  using namespace bs::physiology;

  // 3A. Rapid Supine -> Standing (euhydrated): transient MAP dip + HR spike (+10..30 bpm), settles by 15 s
  HumanSelfRegulationEngine baro_eng;
  baro_eng.reset(0.70f, 10.0f, PostureMode::LyingSupine);
  SelfRegulationInput sup_in{};
  sup_in.posture = PostureMode::LyingSupine;
  for (int i = 0; i < 200; ++i) {
    baro_eng.step(sup_in, 0.1f);
  }
  const float supine_hr = baro_eng.state().cardio.heart_rate_bpm;
  const float supine_map = baro_eng.state().cardio.map_mmhg;

  SelfRegulationInput stand_in = sup_in;
  stand_in.posture = PostureMode::Standing;
  float min_map_5s = supine_map;
  float peak_hr_10s = supine_hr;
  float map_at_15s = 0.0f;
  float hr_at_15s = 0.0f;

  for (int i = 1; i <= 160; ++i) {  // 16 s at 0.1 s
    const auto& s = baro_eng.step(stand_in, 0.1f);
    const float t = static_cast<float>(i) * 0.1f;
    if (t <= 6.0f) min_map_5s = std::min(min_map_5s, s.cardio.map_mmhg);
    if (t <= 10.0f) peak_hr_10s = std::max(peak_hr_10s, s.cardio.heart_rate_bpm);
    if (i == 150) {
      map_at_15s = s.cardio.map_mmhg;
      hr_at_15s = s.cardio.heart_rate_bpm;
    }
  }
  const float map_dip = supine_map - min_map_5s;
  const float hr_spike = peak_hr_10s - supine_hr;
  verify_all_finite(baro_eng.state());
  std::printf("[T3A Orthostatic Euhyd] supine HR=%.1f MAP=%.1f -> dip=%.1f mmHg, HR_spike=+%.1f bpm, 15s MAP=%.1f HR=%.1f\n",
              static_cast<double>(supine_hr),
              static_cast<double>(supine_map),
              static_cast<double>(map_dip),
              static_cast<double>(hr_spike),
              static_cast<double>(map_at_15s),
              static_cast<double>(hr_at_15s));

  BS_REQUIRE(map_dip >= 5.0f && map_dip <= 24.0f, "Supine->Standing triggers realistic transient MAP dip");
  BS_REQUIRE(hr_spike >= 10.0f && hr_spike <= 32.0f, "Baroreflex triggers +10..30 bpm compensatory HR spike");
  BS_REQUIRE(std::fabs(map_at_15s - supine_map) <= 6.0f, "Baroreflex restores MAP within 15 s");
  BS_REQUIRE(baro_eng.state().cardio.venous_pooling_ml > 450.0f, "Standing shifts > 450 mL to dependent veins");

  // 3B. Severely dehydrated Supine -> Standing triggers orthostatic_dizziness_01 > 0.3 & larger sway
  HumanSelfRegulationEngine dehyd_eng;
  dehyd_eng.reset(0.12f, 10.0f, PostureMode::LyingSupine);
  for (int i = 0; i < 100; ++i) {
    dehyd_eng.step(sup_in, 0.1f);
  }
  float peak_dizziness = 0.0f;
  float peak_sway_pause = 0.0f;
  for (int i = 0; i < 120; ++i) {
    const auto& s = dehyd_eng.step(stand_in, 0.1f);
    peak_dizziness = std::max(peak_dizziness, s.cardio.orthostatic_dizziness_01);
    peak_sway_pause = std::max(peak_sway_pause, s.posture.postural_sway_pause_01);
  }
  std::printf("[T3B Orthostatic Dehydrated] peak_dizziness=%.2f sway_pause=%.2f\n",
              static_cast<double>(peak_dizziness),
              static_cast<double>(peak_sway_pause));
  BS_REQUIRE(peak_dizziness > 0.30f, "Severely dehydrated standing triggers orthostatic_dizziness_01 > 0.3");
  BS_REQUIRE(peak_sway_pause > 0.10f, "Orthostatic dizziness triggers subtle postural sway pause");

  // 3C. Post-hemorrhage (> 450 mL blood loss) also triggers orthostatic dizziness
  HumanSelfRegulationEngine hemo_eng;
  hemo_eng.reset(0.65f, 10.0f, PostureMode::LyingSupine);
  SelfRegulationInput hemo_in = sup_in;
  hemo_in.acute_blood_loss_ml = 750.0f;
  for (int i = 0; i < 100; ++i) hemo_eng.step(hemo_in, 0.1f);
  hemo_in.posture = PostureMode::Standing;
  float hemo_dizz = 0.0f;
  for (int i = 0; i < 100; ++i) {
    hemo_dizz = std::max(hemo_dizz, hemo_eng.step(hemo_in, 0.1f).cardio.orthostatic_dizziness_01);
  }
  BS_REQUIRE(hemo_dizz > 0.30f, "Post-hemorrhage standing triggers orthostatic_dizziness_01 > 0.3");

  // 3D. Mammalian Diving Reflex: splashing cold 10 C water on face triggers bradycardia >= 8 bpm
  HumanSelfRegulationEngine dive_eng;
  dive_eng.reset(0.65f, 12.0f, PostureMode::Standing);
  SelfRegulationInput dive_in{};
  dive_in.posture = PostureMode::Standing;
  dive_in.psychological_stress_01 = 0.25f;
  for (int i = 0; i < 40; ++i) dive_eng.step(dive_in, 0.5f);
  const float pre_dive_hr = dive_eng.state().cardio.heart_rate_bpm;
  const float pre_dive_symp = dive_eng.state().autonomic.sympathetic_tone_01;

  dive_in.cold_water_on_face = true;
  dive_in.face_water_temp_c = 10.0f;
  for (int i = 0; i < 150; ++i) dive_eng.step(dive_in, 0.1f);
  const auto& ds = dive_eng.state();
  const float hr_drop = pre_dive_hr - ds.cardio.heart_rate_bpm;
  verify_all_finite(ds);
  std::printf("[T3D Diving Reflex 10C] HR %.1f -> %.1f bpm (drop=%.1f bpm), symp %.2f -> %.2f\n",
              static_cast<double>(pre_dive_hr),
              static_cast<double>(ds.cardio.heart_rate_bpm),
              static_cast<double>(hr_drop),
              static_cast<double>(pre_dive_symp),
              static_cast<double>(ds.autonomic.sympathetic_tone_01));

  BS_REQUIRE(ds.cardio.diving_reflex_01 > 0.75f, "10C facial water strongly activates diving reflex");
  BS_REQUIRE(hr_drop >= 8.0f, "Mammalian diving reflex drops HR by >= 8 bpm");
  BS_REQUIRE(ds.autonomic.sympathetic_tone_01 < pre_dive_symp, "Diving reflex calms sympathetic stress");
}

// ================================================================================================
// Test 4: Ocular Blink, Reflex Tearing & Pupillary Light Reflex (PLR)
// ================================================================================================
void test_ocular_blink_tearing_and_plr() {
  using namespace bs::physiology;

  // 4A. Dry air thins corneal tear film -> automatic periodic blinks (>= 3 over 20 s)
  HumanSelfRegulationEngine eye_eng;
  eye_eng.reset(0.65f, 12.0f, PostureMode::Sitting);
  SelfRegulationInput dry_in{};
  dry_in.ambient_humidity_01 = 0.12f;
  dry_in.air_speed_m_s = 1.2f;
  dry_in.ambient_illuminance_lux = 300.0f;

  float min_tear_um = 7.0f;
  float max_blink_pulse = 0.0f;
  for (int i = 0; i < 400; ++i) {  // 20 s at 0.05 s
    const auto& s = eye_eng.step(dry_in, 0.05f);
    min_tear_um = std::min(min_tear_um, s.ocular.tear_film_thickness_um);
    max_blink_pulse = std::max(max_blink_pulse, s.ocular.blink_pulse_01);
  }
  const uint32_t blinks_20s = eye_eng.state().ocular.blink_count;
  std::printf("[T4A Ocular Blink Dry Air] blinks_20s=%u min_tear=%.2f um max_pulse=%.2f\n",
              blinks_20s, static_cast<double>(min_tear_um), static_cast<double>(max_blink_pulse));

  BS_REQUIRE(blinks_20s >= 3u, "Dry air must trigger >= 3 automatic blinks over 20 s");
  BS_REQUIRE(min_tear_um < 4.0f, "Tear film must thin between blinks");
  BS_REQUIRE(max_blink_pulse > 0.8f, "Blink pulse must reach full lid closure");

  // 4B. Pupillary Light Reflex: bright 2000 lux (< 2.8 mm) vs dark 1 lux (> 6.2 mm)
  SelfRegulationInput bright_in = dry_in;
  bright_in.ambient_illuminance_lux = 2000.0f;
  for (int i = 0; i < 80; ++i) eye_eng.step(bright_in, 0.05f);  // 4 s
  const float pupil_bright_mm = eye_eng.state().ocular.pupil_diameter_mm;

  SelfRegulationInput dark_in = dry_in;
  dark_in.ambient_illuminance_lux = 1.0f;
  for (int i = 0; i < 200; ++i) eye_eng.step(dark_in, 0.05f);  // 10 s
  const float pupil_dark_mm = eye_eng.state().ocular.pupil_diameter_mm;

  // Verify asymmetric kinetics: constriction tau (~0.35 s) is faster than dilation tau (~1.2 s)
  HumanSelfRegulationEngine kin_c, kin_d;
  kin_c.reset(0.65f, 12.0f, PostureMode::Sitting);
  kin_d.reset(0.65f, 12.0f, PostureMode::Sitting);
  for (int i = 0; i < 160; ++i) kin_c.step(dark_in, 0.05f);    // start dilated
  for (int i = 0; i < 100; ++i) kin_d.step(bright_in, 0.05f);  // start constricted
  const float c0 = kin_c.state().ocular.pupil_diameter_mm;
  const float d0 = kin_d.state().ocular.pupil_diameter_mm;
  for (int i = 0; i < 10; ++i) {  // 0.5 s step
    kin_c.step(bright_in, 0.05f);
    kin_d.step(dark_in, 0.05f);
  }
  const float c_frac = std::fabs(kin_c.state().ocular.pupil_diameter_mm - c0) /
                       std::max(0.1f, std::fabs(kin_c.state().ocular.pupil_target_mm - c0));
  const float d_frac = std::fabs(kin_d.state().ocular.pupil_diameter_mm - d0) /
                       std::max(0.1f, std::fabs(kin_d.state().ocular.pupil_target_mm - d0));

  std::printf("[T4B PLR] bright_2000lux=%.2f mm, dark_1lux=%.2f mm, 0.5s_frac constrict=%.2f vs dilate=%.2f\n",
              static_cast<double>(pupil_bright_mm),
              static_cast<double>(pupil_dark_mm),
              static_cast<double>(c_frac),
              static_cast<double>(d_frac));

  BS_REQUIRE(pupil_bright_mm >= 2.0f && pupil_bright_mm < 2.8f, "Bright 2000 lux constricts pupil < 2.8 mm");
  BS_REQUIRE(pupil_dark_mm > 6.2f && pupil_dark_mm <= 7.8f, "Dark 1 lux dilates pupil > 6.2 mm");
  BS_REQUIRE(c_frac > d_frac, "PLR sphincter constriction must be faster than sympathetic dilation");

  // 4C. Ocular irritant triggers reflex tearing & cheek overflow
  const float basal_tear = eye_eng.state().ocular.reflex_tear_rate_ml_min;
  SelfRegulationInput irrit_in = dry_in;
  irrit_in.ocular_irritant_01 = 0.85f;
  for (int i = 0; i < 100; ++i) eye_eng.step(irrit_in, 0.1f);
  const auto& os = eye_eng.state();
  verify_all_finite(os);
  std::printf("[T4C Reflex Tears] basal=%.4f -> irritant=%.4f mL/min overflow=%.2f\n",
              static_cast<double>(basal_tear),
              static_cast<double>(os.ocular.reflex_tear_rate_ml_min),
              static_cast<double>(os.ocular.tear_overflow_01));

  BS_REQUIRE(os.ocular.reflex_tear_rate_ml_min > basal_tear * 25.0f,
             "Ocular irritant must dramatically elevate reflex lacrimation");
  BS_REQUIRE(os.ocular.tear_overflow_01 > 0.35f, "Strong reflex tearing produces epiphora overflow");
}

// ================================================================================================
// Test 5: Fluid-Electrolyte Osmoregulation (Dehydrated vs 600 mL Water Bolus)
// ================================================================================================
void test_osmoregulation_dehydrated_vs_water_bolus() {
  using namespace bs::physiology;

  // 5A. Dehydrated baseline (hydration_01 = 0.20)
  HumanSelfRegulationEngine dehyd_eng;
  dehyd_eng.reset(0.20f, 12.0f, PostureMode::Sitting);
  SelfRegulationInput rest_in{};
  rest_in.posture = PostureMode::Sitting;
  for (int i = 0; i < 20; ++i) {
    dehyd_eng.step(rest_in, 30.0f);  // 10 min settle
  }
  const auto ds = dehyd_eng.state();
  verify_all_finite(ds);

  // 5B. Euhydrated adult drinking a 600 mL water bolus -> water diuresis over 25 minutes
  HumanSelfRegulationEngine bolus_eng;
  bolus_eng.reset(0.65f, 12.0f, PostureMode::Sitting);
  SelfRegulationInput drink_in = rest_in;
  drink_in.water_ingested_ml = 600.0f;
  bolus_eng.step(drink_in, 1.0f);  // Consume bolus once

  float peak_urine_rate = 0.0f;
  float min_urine_osm = 1200.0f;
  float min_plasma_osm = 310.0f;
  float min_adh = 1.0f;
  for (int i = 0; i < 60; ++i) {  // 30 minutes at 30 s steps
    const auto& s = bolus_eng.step(rest_in, 30.0f);
    peak_urine_rate = std::max(peak_urine_rate, s.osmo.urine_production_ml_min);
    min_urine_osm = std::min(min_urine_osm, s.osmo.urine_osmolarity_mosm);
    min_plasma_osm = std::min(min_plasma_osm, s.osmo.plasma_osmolality_mosm);
    min_adh = std::min(min_adh, s.osmo.adh_level_01);
  }
  verify_all_finite(bolus_eng.state());

  std::printf("[T5 Osmoregulation] Dehyd: pOsm=%.1f ADH=%.2f uRate=%.2f mL/min uOsm=%.0f | +600mL: pOsm=%.1f ADH=%.2f uRate=%.2f mL/min uOsm=%.0f\n",
              static_cast<double>(ds.osmo.plasma_osmolality_mosm),
              static_cast<double>(ds.osmo.adh_level_01),
              static_cast<double>(ds.osmo.urine_production_ml_min),
              static_cast<double>(ds.osmo.urine_osmolarity_mosm),
              static_cast<double>(min_plasma_osm),
              static_cast<double>(min_adh),
              static_cast<double>(peak_urine_rate),
              static_cast<double>(min_urine_osm));

  BS_REQUIRE(ds.osmo.plasma_osmolality_mosm > 295.0f, "Dehydrated plasma osmolality > 295 mOsm/kg");
  BS_REQUIRE(ds.osmo.adh_level_01 > 0.80f, "Dehydrated ADH > 0.80");
  BS_REQUIRE(ds.osmo.thirst_drive_01 > 0.70f, "Dehydrated thirst drive > 0.70");
  BS_REQUIRE(ds.osmo.urine_osmolarity_mosm > 900.0f, "Dehydrated urine osmolarity > 900 mOsm/kg");
  BS_REQUIRE(ds.osmo.urine_production_ml_min < 0.70f, "Dehydrated urine production conserved (< 0.7 mL/min)");

  BS_REQUIRE(min_plasma_osm < ds.osmo.plasma_osmolality_mosm - 12.0f, "600 mL water lowers plasma osmolality");
  BS_REQUIRE(min_adh < 0.15f, "600 mL water suppresses pituitary ADH < 0.15");
  BS_REQUIRE(peak_urine_rate > ds.osmo.urine_production_ml_min * 3.0f,
             "600 mL water diuresis increases urine production > 3x dehydrated");
  BS_REQUIRE(min_urine_osm < 300.0f, "600 mL water drops urine osmolarity < 300 mOsm/kg");

  // 5C. Rehydrating the dehydrated engine directly with 600 mL also lowers osmolality, ADH & thirst
  dehyd_eng.ingest_water(600.0f);
  for (int i = 0; i < 40; ++i) dehyd_eng.step(rest_in, 30.0f);
  BS_REQUIRE(dehyd_eng.state().osmo.plasma_osmolality_mosm < ds.osmo.plasma_osmolality_mosm - 5.0f,
             "Rehydration bolus lowers dehydrated plasma osmolality");
  BS_REQUIRE(dehyd_eng.state().osmo.adh_level_01 < ds.osmo.adh_level_01 - 0.15f,
             "Rehydration bolus lowers dehydrated ADH");
  BS_REQUIRE(dehyd_eng.state().osmo.thirst_drive_01 < ds.osmo.thirst_drive_01 - 0.25f,
             "Rehydration bolus relieves thirst drive");
}

// ================================================================================================
// Test 6: Airway Reflexes, Postural Weight-Shift, Nociception & Two-Process Sleep Homeostasis
// ================================================================================================
void test_airway_posture_nociception_and_sleep_homeostasis() {
  using namespace bs::physiology;

  // 6A. Airway reflexes: nasal irritant -> sneeze phases; airway irritant -> cough + pressure spike; saliva swallow
  HumanSelfRegulationEngine air_eng;
  air_eng.reset(0.65f, 12.0f, PostureMode::Standing);
  SelfRegulationInput sneeze_in{};
  sneeze_in.nasal_irritant_01 = 0.90f;
  bool saw_prodrome = false;
  bool saw_expulsion = false;
  float peak_aerosol = 0.0f;
  for (int i = 0; i < 80; ++i) {  // 4 s at 0.05 s
    const auto& s = air_eng.step(sneeze_in, 0.05f);
    if (s.airway.sneeze_phase == SneezePhase::ProdromeInhale) saw_prodrome = true;
    if (s.airway.sneeze_phase == SneezePhase::ExplosiveExpulsion) {
      saw_expulsion = true;
      peak_aerosol = std::max(peak_aerosol, s.airway.sneeze_aerosol_burst_01);
    }
  }
  BS_REQUIRE(saw_prodrome && saw_expulsion, "Nasal irritant triggers sneeze prodrome -> explosive expulsion");
  BS_REQUIRE(air_eng.state().airway.sneeze_count >= 1u && peak_aerosol > 0.8f,
             "Sneeze increments sneeze_count and emits aerosol burst");

  SelfRegulationInput cough_in{};
  cough_in.airway_irritant_01 = 0.90f;
  float peak_thoracic_p = 0.0f;
  for (int i = 0; i < 100; ++i) {
    const auto& s = air_eng.step(cough_in, 0.05f);
    peak_thoracic_p = std::max(peak_thoracic_p, s.airway.intrathoracic_pressure_cmh2o);
  }
  BS_REQUIRE(air_eng.state().airway.cough_count >= 1u, "Airway irritant triggers cough reflex");
  BS_REQUIRE(peak_thoracic_p > 80.0f, "Cough produces sharp intrathoracic pressure spike (> 80 cmH2O)");

  // Subconscious saliva swallow over 3 minutes
  SelfRegulationInput quiet_in{};
  for (int i = 0; i < 180; ++i) air_eng.step(quiet_in, 1.0f);
  BS_REQUIRE(air_eng.state().airway.swallow_count >= 1u, "Saliva accumulation triggers automatic swallow");

  // 6B. Standing idle micro-sway, Left <-> Right weight-shift across 60 s & prolonged-posture stretch urge
  HumanSelfRegulationEngine pos_eng;
  pos_eng.reset(0.65f, 12.0f, PostureMode::Standing);
  SelfRegulationInput stand_in{};
  stand_in.posture = PostureMode::Standing;
  float min_bias = 1.0f;
  float max_bias = -1.0f;
  float sway_energy = 0.0f;
  for (int i = 0; i < 300; ++i) {  // 60 s at 0.2 s
    const auto& s = pos_eng.step(stand_in, 0.2f);
    min_bias = std::min(min_bias, s.posture.stance_bias_lr);
    max_bias = std::max(max_bias, s.posture.stance_bias_lr);
    sway_energy += s.posture.sway_x_mm * s.posture.sway_x_mm + s.posture.sway_z_mm * s.posture.sway_z_mm;
  }
  std::printf("[T6B Posture 60s] stance_bias_lr range=[%.2f, %.2f], sway_rms=%.2f mm\n",
              static_cast<double>(min_bias),
              static_cast<double>(max_bias),
              static_cast<double>(std::sqrt(sway_energy / 300.0f)));
  BS_REQUIRE(min_bias < -0.30f && max_bias > 0.30f, "Standing idle alternates stance_bias_lr Left <-> Right");
  BS_REQUIRE(sway_energy > 100.0f, "Standing idle maintains continuous COP micro-sway");

  // Prolonged static standing > 30 min raises stretch urge; voluntary stretch clears it
  for (int i = 0; i < 65; ++i) pos_eng.step(stand_in, 30.0f);  // +32.5 min
  BS_REQUIRE(pos_eng.state().posture.stretch_urge_01 > 0.55f, "Prolonged static posture raises stretch urge");
  SelfRegulationInput stretch_in = stand_in;
  stretch_in.voluntary_stretch_trigger = true;
  pos_eng.step(stretch_in, 1.0f);
  BS_REQUIRE(pos_eng.state().posture.stretch_urge_01 < 0.05f, "Voluntary stretch clears posture stiffness");

  // 6C. Nociception withdrawal flinch, wound guarding & itch self-control
  HumanSelfRegulationEngine noci_eng;
  noci_eng.reset(0.65f, 12.0f, PostureMode::Standing);
  SelfRegulationInput pain_in{};
  pain_in.pain_stimulus_01 = 0.80f;
  pain_in.wound_severity_01 = 0.65f;
  pain_in.itch_stimulus_01 = 0.70f;
  pain_in.scratch_self_control_01 = 0.90f;
  const auto& n1 = noci_eng.step(pain_in, 0.2f);
  BS_REQUIRE(n1.nociception.withdrawal_flinch_trigger && n1.nociception.flinch_count >= 1u,
             "Acute pain triggers spinal withdrawal flinch");
  for (int i = 0; i < 30; ++i) noci_eng.step(pain_in, 0.5f);
  BS_REQUIRE(noci_eng.state().nociception.wound_guarding_01 > 0.55f, "Pain/wound activates guarding posture");
  BS_REQUIRE(noci_eng.state().nociception.scratch_suppressed, "High self-control suppresses scratching");

  pain_in.scratch_self_control_01 = 0.05f;
  noci_eng.step(pain_in, 0.5f);
  BS_REQUIRE(!noci_eng.state().nociception.scratch_suppressed &&
                 noci_eng.state().nociception.scratch_impulse_01 > 0.50f,
             "Low self-control releases motor scratch impulse");

  // 6D. Two-Process Borbely Sleep Homeostasis: 18 h wakefulness -> 8 h sleep
  HumanSelfRegulationEngine sleep_eng;
  sleep_eng.reset(0.65f, 7.0f, PostureMode::Standing);  // Wake refreshed at 07:00
  const float wake0_adenosine = sleep_eng.state().sleep.adenosine_sleep_pressure_01;
  const float wake0_yawn_rate = sleep_eng.state().sleep.yawn_rate_per_hour;

  SelfRegulationInput wake_in{};
  wake_in.posture = PostureMode::Sitting;
  wake_in.ambient_illuminance_lux = 120.0f;
  // Simulate 18 hours of wakefulness (07:00 -> 01:00 next morning; dim lights after 22:00)
  for (int h = 0; h < 18; ++h) {
    wake_in.ambient_illuminance_lux = (h >= 15) ? 5.0f : 250.0f;
    for (int m = 0; m < 60; ++m) {
      sleep_eng.step(wake_in, 60.0f);
    }
  }
  const auto wake18 = sleep_eng.state();
  verify_all_finite(wake18);

  // Now sleep 8 hours (01:00 -> 09:00)
  SelfRegulationInput bed_in{};
  bed_in.posture = PostureMode::Sleeping;
  bed_in.is_sleeping = true;
  bed_in.ambient_illuminance_lux = 1.0f;
  for (int h = 0; h < 8; ++h) {
    for (int m = 0; m < 60; ++m) {
      sleep_eng.step(bed_in, 60.0f);
    }
  }
  // Wake up briefly at 09:00 in bright morning light to read refreshed awake eyelid droop & yawn rate
  SelfRegulationInput morning_in{};
  morning_in.posture = PostureMode::Standing;
  morning_in.ambient_illuminance_lux = 400.0f;
  for (int i = 0; i < 60; ++i) sleep_eng.step(morning_in, 1.0f);
  const auto post_sleep = sleep_eng.state();
  verify_all_finite(post_sleep);

  std::printf("[T6D Borbely Sleep] 0h aden=%.2f -> 18h aden=%.2f droop=%.2f yawnRate=%.1f/hr yawns=%u -> +8hSleep aden=%.2f droop=%.2f yawnRate=%.1f/hr\n",
              static_cast<double>(wake0_adenosine),
              static_cast<double>(wake18.sleep.adenosine_sleep_pressure_01),
              static_cast<double>(wake18.sleep.eyelid_droop_01),
              static_cast<double>(wake18.sleep.yawn_rate_per_hour),
              wake18.sleep.yawn_count,
              static_cast<double>(post_sleep.sleep.adenosine_sleep_pressure_01),
              static_cast<double>(post_sleep.sleep.eyelid_droop_01),
              static_cast<double>(post_sleep.sleep.yawn_rate_per_hour));

  BS_REQUIRE(wake18.sleep.adenosine_sleep_pressure_01 > 0.60f, "18h wakefulness raises adenosine > 0.60");
  BS_REQUIRE(wake18.sleep.eyelid_droop_01 > 0.45f, "18h wakefulness raises eyelid droop > 0.45");
  BS_REQUIRE(wake18.sleep.yawn_rate_per_hour > wake0_yawn_rate * 4.0f,
             "18h wakefulness strongly raises yawn rate");
  BS_REQUIRE(wake18.sleep.yawn_count >= 10u, "18h wakefulness accumulates spontaneous yawns");
  BS_REQUIRE(post_sleep.sleep.adenosine_sleep_pressure_01 < 0.22f, "8h sleep clears adenosine < 0.22");
  BS_REQUIRE(post_sleep.sleep.eyelid_droop_01 < 0.15f, "8h sleep clears eyelid droop upon waking");
  BS_REQUIRE(post_sleep.sleep.yawn_rate_per_hour < wake18.sleep.yawn_rate_per_hour * 0.30f,
             "8h sleep lowers yawn rate back to rested baseline");

  // 6E. Circadian core temp curve & bright evening light melatonin suppression
  const float off_04 = evaluate_circadian_core_temp_offset_c(4.0f);
  const float off_18 = evaluate_circadian_core_temp_offset_c(18.0f);
  BS_REQUIRE(off_04 < -0.40f && off_04 > -0.48f, "Circadian core temp offset ~ -0.45 C at 04:00");
  BS_REQUIRE(off_18 > 0.26f && off_18 < 0.33f, "Circadian core temp offset ~ +0.30 C at 18:00");

  HumanSelfRegulationEngine mel_dim, mel_bright;
  mel_dim.reset(0.65f, 3.0f, PostureMode::Sitting);
  mel_bright.reset(0.65f, 3.0f, PostureMode::Sitting);
  SelfRegulationInput m_dim{}, m_br{};
  m_dim.time_of_day_override_hours = 3.0f;
  m_dim.ambient_illuminance_lux = 2.0f;
  m_br.time_of_day_override_hours = 3.0f;
  m_br.ambient_illuminance_lux = 2000.0f;
  for (int i = 0; i < 60; ++i) {
    mel_dim.step(m_dim, 60.0f);
    mel_bright.step(m_br, 60.0f);
  }
  BS_REQUIRE(mel_dim.state().sleep.melatonin_01 > 0.75f, "03:00 dim light produces high melatonin");
  BS_REQUIRE(mel_bright.state().sleep.melatonin_01 < 0.25f, "03:00 bright light suppresses melatonin");
}

// ================================================================================================
// Test 7: Adult Age [18..95] Clamping, NaN Sanitization & Cross-Module Coupling Adapters
// ================================================================================================
void test_invariants_sanitization_and_coupling() {
  using namespace bs::physiology;

  HumanSelfRegulationEngine eng;
  bs::BodyGenome child_attempt{};
  child_attempt.age_years = 7.0;  // Must clamp strictly to 18.0
  eng.reset(child_attempt, 12.0f);
  SelfRegulationInput in{};
  const auto& s_young = eng.step(child_attempt, in, 1.0f);
  BS_REQUIRE(s_young.evaluated_age_years == 18.0f, "Ages below 18 strictly clamped to 18.0");

  bs::BodyGenome super_old{};
  super_old.age_years = 140.0;  // Must clamp strictly to 95.0
  const auto& s_old = eng.step(super_old, in, 1.0f);
  BS_REQUIRE(s_old.evaluated_age_years == 95.0f, "Ages above 95 strictly clamped to 95.0");

  // NaN / Inf sanitization
  SelfRegulationInput bad{};
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  bad.age_years = nan_v;
  bad.ambient_temp_c = nan_v;
  bad.ambient_humidity_01 = nan_v;
  bad.metabolic_met = std::numeric_limits<float>::infinity();
  bad.ambient_illuminance_lux = nan_v;
  bad.water_ingested_ml = nan_v;
  bad.pain_stimulus_01 = nan_v;
  const auto& s_bad = eng.step(bad, 0.5f);
  verify_all_finite(s_bad);
  BS_REQUIRE(s_bad.evaluated_age_years >= 18.0f && s_bad.evaluated_age_years <= 95.0f,
             "NaN age sanitized inside [18, 95]");

  // Coupling adapters: AutonomicArousalInput, BioFluidPhysiologyInput, SystemicVascularState, PhysiologicalState
  HumanSelfRegulationEngine cpl_eng;
  cpl_eng.reset(0.65f, 15.0f, PostureMode::Standing);
  SelfRegulationInput cpl_in{};
  cpl_in.ambient_temp_c = 34.0f;
  cpl_in.metabolic_met = 6.0f;
  cpl_in.nasal_irritant_01 = 0.5f;
  cpl_in.ocular_irritant_01 = 0.6f;
  cpl_in.autonomic_arousal_01 = 0.4f;
  for (int i = 0; i < 60; ++i) cpl_eng.step(cpl_in, 2.0f);
  const auto& cs = cpl_eng.state();

  const auto arousal_in = couple_to_autonomic_arousal_input(cpl_in, cs);
  BS_REQUIRE(arousal_in.age_years >= 18.0f && arousal_in.age_years <= 95.0f, "Coupled arousal age valid");
  BS_REQUIRE(std::fabs(arousal_in.hydration_01 - cs.osmo.hydration_01) < 1e-4f, "Coupled arousal hydration matches");

  const auto fluid_in = couple_to_biofluid_input(cpl_in, cs);
  BS_REQUIRE(fluid_in.exertion_01 > 0.35f, "Coupled biofluid exertion reflects workout");
  BS_REQUIRE(fluid_in.rhinitis_severity_01 >= 0.49f, "Coupled biofluid rhinitis reflects nasal irritant");
  BS_REQUIRE(fluid_in.crying_intensity_01 > 0.10f, "Coupled biofluid crying reflects ocular overflow");

  SystemicVascularState vasc{};
  apply_to_systemic_hemodynamics(cs, vasc);
  const float bed_sum = vasc.beds.cerebral_ml_min + vasc.beds.coronary_ml_min +
                        vasc.beds.splanchnic_hepatic_ml_min + vasc.beds.renal_ml_min +
                        vasc.beds.upper_limb_ml_min + vasc.beds.lower_limb_ml_min +
                        vasc.beds.pelvic_visceral_ml_min + vasc.beds.cutaneous_wall_ml_min;
  BS_REQUIRE(std::fabs(bed_sum - vasc.beds.total_flow_ml_min) < 1.0f,
             "Coupled systemic hemodynamics strictly conserves total cardiac output across all 8 beds");

  bs::PhysiologicalState gp{};
  sync_to_body_genome_physiology(cs, gp);
  BS_REQUIRE(std::fabs(gp.core_temperature_c - static_cast<double>(cs.thermo.core_temp_c)) < 1e-4,
             "Genome PhysiologicalState core temp synced");
  BS_REQUIRE(gp.sweat_rate_g_per_min > 1.0, "Genome PhysiologicalState sweat rate synced");
}

}  // namespace

int main() {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const char* edition_str = "FULL";
#else
  const char* edition_str = "CENSORED";
#endif
  std::printf("=== human_self_regulation_test (edition=%s) ===\n", edition_str);

  test_thermoregulation_loop();
  test_respiratory_breath_hold_and_slow_breathing();
  test_baroreflex_orthostasis_and_diving_reflex();
  test_ocular_blink_tearing_and_plr();
  test_osmoregulation_dehydrated_vs_water_bolus();
  test_airway_posture_nociception_and_sleep_homeostasis();
  test_invariants_sanitization_and_coupling();

  std::printf("[PASS] human_self_regulation_test (%s): %d checks passed!\n", edition_str, g_checks);
  return EXIT_SUCCESS;
}
