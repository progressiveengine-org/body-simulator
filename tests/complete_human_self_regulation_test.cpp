// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Standalone verification suite for CompleteHumanSelfRegulation (Loops 21-32):
 *   1. Organ Autoregulation Plateau (Cerebral CBF MAP 60..150, Renal GFR MAP 80..180,
 *      Active Muscle Hyperemia >10x vs Splanchnic Shunt >40%, HPV & Coronary Reserve).
 *   2. Somatic Pressure Defense (Cross-Legged Paresthesia -> UncrossAndShakeLimb +
 *      CalfVenousPump, 40-min Static Sleep -> RollOverInSleep, Warm Duvet -> Plantar
 *      AVA Foot-Out Cooling, Dehydrated Pointe Calf Cramp -> Golgi Counter-Stretch).
 *   3. Chemical Bio-Barriers (Skin Acid Mantle 5 h Post-Soap Recovery & Oral Salivary
 *      Bicarbonate 45 min Stephan Recovery) + Airway/Nasal/Eye-Rheum/Hiccup Clearing
 *      + GI Flatus Suppression/Private Release & Post-Meal Acid-Reflux Posture Defense.
 *   4. Sensory Adaptation (Retinal Dark/Light + Glare Squint, Cold-Shower 35 s Thermal
 *      Habituation, Olfactory Habituation vs Aversive Escape), Emotional Lacrimation +
 *      Post-Cry Vagal Rebound, Ultradian 90-min BRAC Focus Cycle & Proactive Allostasis.
 *   5. Edition Isolation (BS_EDITION_FULL == 1 vs BS_EDITION_FULL == 0), Adult Age
 *      Clamping [18..95], Coupling Helpers, and NaN/Inf Input Robustness.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

#include "physiology/complete_human_self_regulation.h"

namespace {

int g_checks = 0;

void require(bool cond, const char* msg, int line) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "[FAIL] complete_human_self_regulation_test:%d: %s\n", line, msg);
    std::exit(EXIT_FAILURE);
  }
}

#define BS_REQUIRE(cond, msg) require((cond), (msg), __LINE__)

using namespace bs;
using namespace bs::physiology;

bool all_snapshot_finite(const CompleteSelfRegulationSnapshot& s) {
  const float vals[] = {
      s.evaluated_age_years,
      s.elapsed_time_s,
      s.organ.cerebral_perfusion_pressure_mmhg,
      s.organ.cbf_ml_100g_min,
      s.organ.cerebral_blood_flow_ml_min,
      s.organ.renal_gfr_ml_min,
      s.organ.renal_blood_flow_ml_min,
      s.organ.muscle_flow_multiplier,
      s.organ.skeletal_muscle_flow_ml_min,
      s.organ.splanchnic_flow_ml_min,
      s.organ.hpv_vasoconstriction_01,
      s.organ.pulmonary_vascular_resistance_wood,
      s.organ.coronary_flow_ml_min,
      s.somatic.local_nerve_perfusion_01,
      s.somatic.paresthesia_01,
      s.somatic.skin_capillary_ischemia_01,
      s.somatic.foot_out_ava_cooling_01,
      s.somatic.ava_heat_dump_w,
      s.somatic.cramp.intensity_01,
      s.somatic.cramp.golgi_tendon_inhibition_01,
      s.clearing.mucociliary_clearance_ml_day,
      s.clearing.nasal_airflow_resistance_pa_s_l,
      s.clearing.eye_rheum_accumulation_01,
      s.clearing.hiccup_drive_01,
      s.gi.flatus_volume_ml,
      s.gi.colonic_gas_pressure_mmhg,
      s.gi.reflux_risk_01,
      s.sensory.retinal.dark_adaptation_01,
      s.sensory.thermal.thermal_habituation_01,
      s.sensory.olfactory.olfactory_habituation_01,
      s.bio_barriers.skin_surface_ph,
      s.bio_barriers.oral_ph,
      s.bio_barriers.vaginal_barrier.vaginal_ph,
      s.bio_barriers.autonomic_resolution.oxytocin_01,
      s.bio_barriers.autonomic_resolution.prolactin_01,
      s.lacrimation.emotional_tear_rate_ml_min,
      s.lacrimation.post_cry_vagal_rebound_01,
      s.ultradian.cognitive_alertness_01,
      s.allostasis.allostatic_readiness_01,
  };
  for (float v : vals) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  return true;
}

// =============================================================================
// Test 1: Local Organ Myogenic & Metabolic Autoregulation (Loops 21-22)
// =============================================================================
void test_organ_autoregulation_plateaus_and_shunt() {
  BodyGenome genome{};
  genome.age_years = 23.0;
  genome.sex = BiologicalSex::Female;

  OrganAutoregulationInput base{};
  base.icp_mmhg = 10.0f;
  base.paco2_mmhg = 40.0f;
  base.pao2_alveolar_mmhg = 100.0f;
  base.exercise_intensity_01 = 0.0f;
  base.metabolic_met = 1.15f;
  base.hydration_01 = 0.75f;

  float prev_cbf = 0.0f;
  float prev_gfr = 0.0f;
  float cbf_at_50 = 0.0f;
  float cbf_at_45 = 0.0f;
  float cbf_at_190 = 0.0f;
  float gfr_at_50 = 0.0f;

  for (int map_i = 45; map_i <= 190; map_i += 5) {
    OrganAutoregulationInput in = base;
    in.map_mmhg = static_cast<float>(map_i);
    const OrganAutoregulationState st = evaluate_organ_autoregulation(genome, in);

    BS_REQUIRE(std::isfinite(st.cbf_ml_100g_min), "CBF must be finite across MAP sweep");
    BS_REQUIRE(std::isfinite(st.renal_gfr_ml_min), "GFR must be finite across MAP sweep");
    BS_REQUIRE(st.cbf_ml_100g_min >= prev_cbf - 1e-4f, "CBF must be monotone non-decreasing with MAP");
    BS_REQUIRE(st.renal_gfr_ml_min >= prev_gfr - 1e-4f, "GFR must be monotone non-decreasing with MAP");

    // Cerebral plateau check: within +/-8% of 50 mL/100g/min across [65, 145] mmHg
    if (map_i >= 65 && map_i <= 145) {
      const float rel_err = std::fabs(st.cbf_ml_100g_min - 50.0f) / 50.0f;
      BS_REQUIRE(rel_err <= 0.08f, "CBF must stay within +/-8% of 50 mL/100g/min on [65, 145] mmHg");
      BS_REQUIRE(st.cerebral_autoreg_intact, "Cerebral autoregulation must report intact on [65, 145]");
    }

    // Renal TGF plateau check: flat across [85, 170] mmHg (within +/-6% of 105 mL/min)
    if (map_i >= 85 && map_i <= 170) {
      const float rel_err_gfr = std::fabs(st.renal_gfr_ml_min - 105.0f) / 105.0f;
      BS_REQUIRE(rel_err_gfr <= 0.06f, "GFR must stay flat within +/-6% of 105 mL/min on [85, 170] mmHg");
      BS_REQUIRE(st.renal_autoreg_intact, "Renal TGF autoregulation must report intact on [85, 170]");
    }

    if (map_i == 45) cbf_at_45 = st.cbf_ml_100g_min;
    if (map_i == 50) {
      cbf_at_50 = st.cbf_ml_100g_min;
      gfr_at_50 = st.renal_gfr_ml_min;
    }
    if (map_i == 190) cbf_at_190 = st.cbf_ml_100g_min;

    prev_cbf = st.cbf_ml_100g_min;
    prev_gfr = st.renal_gfr_ml_min;
  }

  BS_REQUIRE(cbf_at_50 < 45.5f, "CBF must drop below plateau when MAP < 55 mmHg (MAP=50)");
  BS_REQUIRE(cbf_at_45 < 39.0f, "CBF must drop markedly at MAP=45 mmHg");
  BS_REQUIRE(cbf_at_190 > 57.0f, "CBF must break through above upper limit at MAP=190 mmHg");
  BS_REQUIRE(gfr_at_50 < 50.0f, "GFR must fall sharply below renal autoregulatory floor at MAP=50");

  // Cerebral CO2 reactivity check
  OrganAutoregulationInput hypercap = base;
  hypercap.map_mmhg = 90.0f;
  hypercap.paco2_mmhg = 55.0f;
  OrganAutoregulationInput hypocap = base;
  hypocap.map_mmhg = 90.0f;
  hypocap.paco2_mmhg = 26.0f;
  const auto st_hyper = evaluate_organ_autoregulation(genome, hypercap);
  const auto st_hypo = evaluate_organ_autoregulation(genome, hypocap);
  BS_REQUIRE(st_hyper.cbf_ml_100g_min > 65.0f, "Hypercapnia (PaCO2=55) must vasodilate cerebral bed");
  BS_REQUIRE(st_hypo.cbf_ml_100g_min < 37.0f, "Hypocapnia (PaCO2=26) must vasoconstrict cerebral bed");

  // Active skeletal muscle hyperemia (>10x) vs GI splanchnic shunt (>40% drop)
  OrganAutoregulationInput rest_in = base;
  rest_in.map_mmhg = 90.0f;
  rest_in.prandial_state_01 = 0.20f;
  const auto st_rest = evaluate_organ_autoregulation(genome, rest_in);

  OrganAutoregulationInput work_in = rest_in;
  work_in.map_mmhg = 108.0f;
  work_in.exercise_intensity_01 = 0.95f;
  work_in.metabolic_met = 15.0f;
  work_in.heart_rate_bpm = 182.0f;
  work_in.systolic_bp_mmhg = 178.0f;
  const auto st_work = evaluate_organ_autoregulation(genome, work_in);

  const float muscle_ratio = st_work.skeletal_muscle_flow_ml_min / st_rest.skeletal_muscle_flow_ml_min;
  const float splanchnic_drop = 1.0f - (st_work.splanchnic_flow_ml_min / st_rest.splanchnic_flow_ml_min);
  BS_REQUIRE(st_work.muscle_flow_multiplier > 10.0f, "Intense workout must drive muscle multiplier >10x");
  BS_REQUIRE(muscle_ratio > 10.0f, "Intense workout must increase active skeletal muscle flow >10x");
  BS_REQUIRE(st_work.splanchnic_shunt_reduction_01 > 0.40f, "Intense workout must trigger >40% splanchnic shunt");
  BS_REQUIRE(splanchnic_drop > 0.40f, "Intense workout must reduce GI splanchnic blood flow >40%");
  BS_REQUIRE(st_work.coronary_flow_ml_min > 850.0f, "Intense workout must drive coronary metabolic vasodilation");
  BS_REQUIRE(st_work.coronary_flow_reserve_ratio > 3.5f, "Healthy young adult coronary reserve must exceed 3.5x");

  // Hypoxic pulmonary vasoconstriction (HPV)
  OrganAutoregulationInput hypoxia = base;
  hypoxia.pao2_alveolar_mmhg = 50.0f;
  const auto st_hpv = evaluate_organ_autoregulation(genome, hypoxia);
  BS_REQUIRE(st_hpv.hpv_vasoconstriction_01 > 0.65f, "Alveolar hypoxia (50 mmHg) must strongly trigger HPV");
  BS_REQUIRE(
      st_hpv.pulmonary_vascular_resistance_wood > st_rest.pulmonary_vascular_resistance_wood + 1.5f,
      "HPV must increase pulmonary vascular resistance");
  BS_REQUIRE(st_hpv.mean_pap_mmhg > st_rest.mean_pap_mmhg + 10.0f, "HPV must elevate mean PAP");

  // Verify vascular bed coupling helper
  SystemicVascularState vasc{};
  apply_organ_autoregulation_to_vascular(st_work, vasc);
  BS_REQUIRE(vasc.beds.splanchnic_hepatic_ml_min == st_work.splanchnic_flow_ml_min, "Vascular splanchnic synced");
  BS_REQUIRE(vasc.cardiac_output_l_min > 12.0f, "Coupled workout cardiac output must reflect muscle hyperemia");

  std::printf("[PASS] Test 1: Organ autoregulation plateaus (CBF=%.1f@50, %.1f@100, %.1f@190; "
              "muscle=%.1fx, splanchnic_drop=%.0f%%, HPV=%.2f)\n",
              cbf_at_50, st_rest.cbf_ml_100g_min, cbf_at_190,
              muscle_ratio, splanchnic_drop * 100.0f, st_hpv.hpv_vasoconstriction_01);
}

// =============================================================================
// Test 2: Somatic Pressure Defense (Paresthesia, Sleep Turning, AVA, Cramp)
// =============================================================================
void test_somatic_pressure_defense() {
  CompleteHumanSelfRegulation engine{};
  engine.reset(24.0f, BiologicalSex::Female);

  // 2a. Cross-legged sitting 20 min -> paresthesia > 0.6 -> UncrossAndShakeLimb restores perfusion
  CompleteSelfRegulationInput in{};
  in.age_years = 24.0f;
  in.limb_compression = LimbCompressionPosture::CrossLegged;
  bool saw_uncross_trigger = false;
  for (int m = 0; m < 20; ++m) {
    const auto& s = engine.step(in, 60.0f);
    if (s.somatic.uncross_and_shake_triggered) {
      saw_uncross_trigger = true;
    }
  }
  const auto after_20m = engine.state();
  BS_REQUIRE(after_20m.somatic.paresthesia_01 > 0.60f, "20 min cross-legged sitting must raise paresthesia_01 > 0.6");
  BS_REQUIRE(after_20m.somatic.local_nerve_perfusion_01 < 0.40f, "Cross-legged compression must reduce nerve perfusion");
  BS_REQUIRE(
      after_20m.somatic.recommended_action == SomaticReliefAction::UncrossAndShakeLimb,
      "High paresthesia must recommend UncrossAndShakeLimb");
  BS_REQUIRE(saw_uncross_trigger, "Crossing paresthesia threshold must fire uncross_and_shake_triggered");

  // Execute UncrossAndShakeLimb & uncross posture
  engine.apply_somatic_relief(SomaticReliefAction::UncrossAndShakeLimb);
  in.limb_compression = LimbCompressionPosture::None;
  const auto during_pump = engine.step(in, 5.0f);
  BS_REQUIRE(during_pump.somatic.calf_venous_pump_active, "UncrossAndShakeLimb must engage CalfVenousPump");
  BS_REQUIRE(during_pump.somatic.calf_venous_return_boost_ml_min > 100.0f, "Calf pump must boost venous return");
  const auto recovered = engine.step(in, 60.0f);
  BS_REQUIRE(recovered.somatic.local_nerve_perfusion_01 > 0.94f, "Uncrossing + shaking must restore nerve perfusion");
  BS_REQUIRE(recovered.somatic.paresthesia_01 < 0.08f, "Uncrossing + shaking must clear paresthesia");

  // 2b. Static sleep 40 min triggers RollOverInSleep
  engine.reset(24.0f, BiologicalSex::Female);
  const SleepDecubitusSide initial_side = engine.state().somatic.sleep_side;
  CompleteSelfRegulationInput sleep_in{};
  sleep_in.age_years = 24.0f;
  sleep_in.is_sleeping = true;
  sleep_in.under_duvet = true;
  sleep_in.duvet_microclimate_temp_c = 31.0f;
  sleep_in.core_temp_c = 36.70f;
  bool rolled = false;
  for (int m = 0; m < 40; ++m) {
    const auto& s = engine.step(sleep_in, 60.0f);
    if (s.somatic.roll_over_in_sleep_triggered) {
      rolled = true;
    }
  }
  BS_REQUIRE(rolled, "40 min static sleep must trigger subconscious RollOverInSleep");
  BS_REQUIRE(engine.state().somatic.sleep_roll_count >= 1u, "Sleep roll counter must increment");
  BS_REQUIRE(engine.state().somatic.sleep_side != initial_side, "RollOverInSleep must change decubitus side");

  // 2c. Warm under duvet triggers foot-out plantar AVA cooling
  sleep_in.duvet_microclimate_temp_c = 35.8f;
  sleep_in.core_temp_c = 37.18f;
  const auto warm_sleep = engine.step(sleep_in, 180.0f);
  BS_REQUIRE(warm_sleep.somatic.foot_out_ava_cooling_01 > 0.65f, "Warm duvet must trigger foot_out_ava_cooling_01");
  BS_REQUIRE(warm_sleep.somatic.foot_out_cooling_active, "Foot-out AVA cooling flag must be active");
  BS_REQUIRE(warm_sleep.somatic.ava_heat_dump_w > 14.0f, "Glabrous plantar AVA must dump heat (>14 W)");

  // 2d. Dehydrated extreme plantar pointe triggers calf cramp -> DorsiflexCounterStretchAndMassage clears it
  CompleteSelfRegulationInput cramp_in{};
  cramp_in.age_years = 24.0f;
  cramp_in.organ.hydration_01 = 0.24f;
  cramp_in.electrolyte_balance_01 = 0.28f;
  cramp_in.muscle_fatigue_01 = 0.78f;
  cramp_in.extreme_plantar_pointe_01 = 0.95f;
  const auto& cramped = engine.step(cramp_in, 5.0f);
  BS_REQUIRE(cramped.somatic.cramp.active, "Dehydrated extreme plantar pointe must trigger calf/foot cramp");
  BS_REQUIRE(cramped.somatic.cramp.intensity_01 > 0.65f, "Acute cramp intensity must be high");
  BS_REQUIRE(
      cramped.somatic.cramp.recommended_action == SomaticReliefAction::DorsiflexCounterStretchAndMassage,
      "Cramp must recommend DorsiflexCounterStretchAndMassage");

  engine.apply_somatic_relief(SomaticReliefAction::DorsiflexCounterStretchAndMassage);
  cramp_in.extreme_plantar_pointe_01 = 0.0f;
  cramp_in.active_somatic_relief = SomaticReliefAction::DorsiflexCounterStretchAndMassage;
  const auto& mid_stretch = engine.step(cramp_in, 8.0f);
  BS_REQUIRE(
      mid_stretch.somatic.cramp.golgi_tendon_inhibition_01 > 0.80f,
      "Counter-stretch must engage Golgi tendon Ib autogenic inhibition");
  const auto& cleared_cramp = engine.step(cramp_in, 24.0f);
  BS_REQUIRE(!cleared_cramp.somatic.cramp.active, "Dorsiflex counter-stretch + massage must clear cramp");
  BS_REQUIRE(cleared_cramp.somatic.cramp.intensity_01 < 0.05f, "Cleared cramp intensity must drop near zero");

  std::printf("[PASS] Test 2: Somatic defense (paresthesia=%.2f->%.2f, rolls=%u, AVA=%.1f W, cramp cleared)\n",
              after_20m.somatic.paresthesia_01, recovered.somatic.paresthesia_01,
              engine.state().somatic.sleep_roll_count, warm_sleep.somatic.ava_heat_dump_w);
}

// =============================================================================
// Test 3: Bio-Barriers (Skin & Oral pH) + Clearing Reflexes + GI Comfort
// =============================================================================
void test_bio_barriers_clearing_and_gi() {
  CompleteHumanSelfRegulation engine{};
  engine.reset(26.0f, BiologicalSex::Female);
  CompleteSelfRegulationInput in{};
  in.age_years = 26.0f;
  in.organ.hydration_01 = 0.78f;

  // 3a. Skin acid mantle: soap wash raises pH to ~6.8 -> recovers < 5.4 over 5 h
  BS_REQUIRE(
      engine.state().bio_barriers.skin_surface_ph >= 4.6f &&
          engine.state().bio_barriers.skin_surface_ph <= 5.4f,
      "Baseline adult skin acid mantle must lie in [4.6, 5.4]");
  engine.apply_alkaline_soap_wash(1.0f);
  const float ph_post_soap = engine.state().bio_barriers.skin_surface_ph;
  BS_REQUIRE(ph_post_soap >= 6.55f && ph_post_soap <= 7.05f, "Alkaline soap wash must raise skin pH to ~6.8");
  engine.step(in, 5.0f * 3600.0f);
  const float ph_after_5h = engine.state().bio_barriers.skin_surface_ph;
  BS_REQUIRE(ph_after_5h < 5.40f && ph_after_5h >= 4.60f, "Skin acid mantle must recover below 5.4 pH over 5 h");

  // 3b. Oral salivary bicarbonate buffer: acidic meal drops pH < 5.6 -> recovers > 6.6 in 45 min
  engine.apply_acidic_or_sugary_meal(1.0f);
  const float oral_post_meal = engine.state().bio_barriers.oral_ph;
  BS_REQUIRE(oral_post_meal < 5.60f, "Acidic/sugary meal must drop oral pH < 5.6");
  BS_REQUIRE(engine.state().bio_barriers.enamel_demineralization_risk_01 > 0.25f, "Low oral pH raises enamel risk");
  BS_REQUIRE(engine.state().bio_barriers.salivary_bicarbonate_mmol_l > 25.0f, "Acid stimulates salivary HCO3-");
  engine.step(in, 45.0f * 60.0f);
  const float oral_after_45m = engine.state().bio_barriers.oral_ph;
  BS_REQUIRE(oral_after_45m > 6.60f && oral_after_45m <= 7.20f, "Salivary bicarbonate must recover oral pH > 6.6 in 45 min");

  // 3c. Post-meal acid reflux posture regulation: flat supine -> TurnLeftLateralOrPropUp
  CompleteSelfRegulationInput reflux_in = in;
  reflux_in.post_meal_fullness_01 = 0.92f;
  reflux_in.minutes_since_meal = 10.0f;
  reflux_in.gi_posture = GiPostureKind::LyingSupineFlat;
  const auto flat_snap = engine.step(reflux_in, 90.0f);
  BS_REQUIRE(flat_snap.gi.reflux_risk_01 > 0.60f, "Lying flat supine right after big meal must raise reflux_risk_01");
  BS_REQUIRE(flat_snap.gi.reflux_correction_triggered, "High reflux risk must trigger reflux_correction_triggered");
  BS_REQUIRE(
      flat_snap.gi.recommended_action == GiComfortAction::TurnLeftLateralOrPropUp,
      "High supine reflux must recommend TurnLeftLateralOrPropUp");

  reflux_in.gi_posture = GiPostureKind::LyingLeftLateral;
  const auto left_lat_snap = engine.step(reflux_in, 120.0f);
  BS_REQUIRE(left_lat_snap.gi.reflux_risk_01 < 0.25f, "Left lateral posture must sharply relieve acid reflux risk");
  BS_REQUIRE(
      left_lat_snap.gi.les_barrier_pressure_mmhg > flat_snap.gi.les_barrier_pressure_mmhg + 4.0f,
      "Left lateral posture must improve effective LES barrier pressure");

  reflux_in.gi_posture = GiPostureKind::ProppedUp30Deg;
  const auto propped_snap = engine.step(reflux_in, 120.0f);
  BS_REQUIRE(propped_snap.gi.reflux_risk_01 < 0.28f, "Propped-up 30 deg posture must also relieve acid reflux");

  // 3d. Colonic flatus: social suppression vs private release
  CompleteSelfRegulationInput gas_in = in;
  gas_in.fermentable_meal_load_01 = 0.90f;
  gas_in.privacy_01 = 0.10f;  // Public social setting
  gas_in.allow_auto_private_flatus = true;
  const uint32_t rel_before = engine.state().gi.flatus_release_count;
  engine.step(gas_in, 90.0f * 60.0f);
  const auto held = engine.state().gi;
  BS_REQUIRE(held.flatus_release_count == rel_before, "Public low privacy must hold flatus via conscious EAS");
  BS_REQUIRE(held.eas_conscious_suppression_01 > 0.45f, "Conscious EAS tone must engage in social setting");
  BS_REQUIRE(held.flatus_volume_ml > 140.0f, "Fermentable meal must build colonic flatus volume");

  const float released_ml = engine.release_flatus_private(0.85f);
  BS_REQUIRE(released_ml > 80.0f, "Private flatus release must vent meaningful luminal gas volume");
  BS_REQUIRE(
      engine.state().gi.colonic_gas_pressure_mmhg < held.colonic_gas_pressure_mmhg - 5.0f,
      "Private flatus release must relieve colonic gas pressure");

  // 3e. Bronchial mucociliary escalator (~30 mL/day), nasal clearing, eye rheum & hiccups
  engine.reset(26.0f, BiologicalSex::Female);
  CompleteSelfRegulationInput clr_in{};
  clr_in.age_years = 26.0f;
  clr_in.airway_irritant_01 = 0.25f;
  clr_in.rhinitis_drive_01 = 0.85f;
  clr_in.tissue_available = true;
  bool blew_nose = false;
  float peak_res = 0.0f;
  for (int m = 0; m < 15; ++m) {
    const auto& s = engine.step(clr_in, 60.0f);
    if (s.clearing.nasal_airflow_resistance_pa_s_l > peak_res) {
      peak_res = s.clearing.nasal_airflow_resistance_pa_s_l;
    }
    if (s.clearing.blow_nose_triggered) {
      blew_nose = true;
    }
  }
  BS_REQUIRE(blew_nose && engine.state().clearing.blow_nose_count >= 1u, "High nasal mucus must trigger BlowNoseWithTissue");
  BS_REQUIRE(
      engine.state().clearing.mucociliary_clearance_ml_day >= 24.0f &&
          engine.state().clearing.mucociliary_clearance_ml_day <= 65.0f,
      "Mucociliary escalator rate must stay in physiological mL/day range");

  // Mild watery nasal buildup without tissue triggers SniffBack
  CompleteSelfRegulationInput sniff_in = clr_in;
  sniff_in.rhinitis_drive_01 = 0.30f;
  sniff_in.nasal_purulence_01 = 0.0f;
  sniff_in.tissue_available = false;
  engine.step(sniff_in, 20.0f * 60.0f);
  BS_REQUIRE(engine.state().clearing.sniff_back_count >= 1u, "Mild watery mucus without tissue must trigger SniffBack");

  // Prolonged awake run verifies mucociliary throat clear / phlegm swallow
  clr_in.rhinitis_drive_01 = 0.15f;
  engine.step(clr_in, 40.0f * 60.0f);
  BS_REQUIRE(
      engine.state().clearing.swallow_phlegm_count >= 1u || engine.state().clearing.clear_throat_count >= 1u,
      "Bronchial mucociliary escalator must trigger ClearThroat / SwallowPhlegm");

  // Overnight eye rheum -> morning wake triggers WipeMorningEyeRheum
  CompleteSelfRegulationInput night_in{};
  night_in.age_years = 26.0f;
  night_in.is_sleeping = true;
  engine.step(night_in, 7.5f * 3600.0f);
  BS_REQUIRE(engine.state().clearing.eye_rheum_accumulation_01 > 0.55f, "7.5 h sleep must accumulate medial eye rheum");
  night_in.is_sleeping = false;
  const auto& woke = engine.step(night_in, 10.0f);
  BS_REQUIRE(woke.clearing.wipe_eye_rheum_triggered, "Waking with eye rheum must trigger WipeMorningEyeRheum");
  BS_REQUIRE(woke.clearing.eye_rheum_accumulation_01 < 0.15f, "Wiping morning rheum must clear medial canthus crust");

  // Diaphragmatic hiccups -> HoldBreathOrSipWater clears them
  CompleteSelfRegulationInput hic_in{};
  hic_in.age_years = 26.0f;
  hic_in.rapid_swallow_event = true;
  hic_in.gastric_distension_01 = 0.80f;
  const auto& hic_start = engine.step(hic_in, 12.0f);
  BS_REQUIRE(hic_start.clearing.hiccup_active, "Rapid swallow + gastric distension must trigger hiccups");
  BS_REQUIRE(hic_start.clearing.hiccup_spasm_count >= 1u, "Active hiccups must fire rhythmic phrenic spasms");
  hic_in.rapid_swallow_event = false;
  hic_in.gastric_distension_01 = 0.20f;
  hic_in.active_clearing_action = ClearingAction::HoldBreathOrSipWater;
  const auto& hic_end = engine.step(hic_in, 25.0f);
  BS_REQUIRE(!hic_end.clearing.hiccup_active, "HoldBreathOrSipWater must resolve diaphragmatic hiccups");
  BS_REQUIRE(hic_end.clearing.hiccup_resolved_count >= 1u, "Hiccup resolution counter must increment");

  std::printf("[PASS] Test 3: Bio-barriers & clearing (skin pH %.2f->%.2f, oral pH %.2f->%.2f, "
              "reflux %.2f->%.2f, nose_blow=%u, hiccups resolved)\n",
              ph_post_soap, ph_after_5h, oral_post_meal, oral_after_45m,
              flat_snap.gi.reflux_risk_01, left_lat_snap.gi.reflux_risk_01,
              engine.state().clearing.blow_nose_count);
}

// =============================================================================
// Test 4: Sensory Adaptation, Emotional Crying, Ultradian BRAC & Allostasis
// =============================================================================
void test_sensory_emotional_ultradian_and_allostasis() {
  CompleteHumanSelfRegulation engine{};
  engine.reset(23.0f, BiologicalSex::Female, 15.0f);

  // 4a. Retinal dark adaptation & sudden bright glare SquintAndShieldEyes
  CompleteSelfRegulationInput sens_in{};
  sens_in.age_years = 23.0f;
  sens_in.ambient_illuminance_lux = 0.5f;
  const auto dark_snap = engine.step(sens_in, 20.0f * 60.0f);
  BS_REQUIRE(dark_snap.sensory.retinal.rhodopsin_unbleached_01 > 0.85f, "20 min dark room must regenerate rhodopsin");
  BS_REQUIRE(dark_snap.sensory.retinal.dark_adaptation_01 > 0.78f, "Dark room must strongly increase dark_adaptation_01");

  sens_in.ambient_illuminance_lux = 25000.0f;
  const auto glare_snap = engine.step(sens_in, 1.0f);
  BS_REQUIRE(glare_snap.sensory.retinal.squint_and_shield_triggered, "Sudden bright glare must trigger SquintAndShieldEyes");
  BS_REQUIRE(
      glare_snap.sensory.recommended_action == SensoryDefenseAction::SquintAndShieldEyes,
      "Glare must recommend SquintAndShieldEyes");
  const auto bleached_snap = engine.step(sens_in, 15.0f);
  BS_REQUIRE(
      bleached_snap.sensory.retinal.rhodopsin_unbleached_01 < 0.10f,
      "Bright light must rapidly bleach rod rhodopsin");

  // 4b. Cold shower thermal shock -> rapid 20..40 s thermoreceptor habituation
  sens_in.ambient_illuminance_lux = 300.0f;
  sens_in.water_contact_active = true;
  sens_in.water_temp_c = 13.0f;
  const auto shock_2s = engine.step(sens_in, 2.0f);
  BS_REQUIRE(shock_2s.sensory.thermal.perceived_thermal_shock_01 > 0.65f, "Initial cold shower must cause acute thermal shock");
  BS_REQUIRE(shock_2s.sensory.thermal.cold_gasp_reflex_01 > 0.65f, "Cold shower onset must evoke gasp reflex");
  const auto adapt_35s = engine.step(sens_in, 35.0f);
  BS_REQUIRE(adapt_35s.sensory.thermal.thermal_habituation_01 > 0.72f, "Thermoreceptors must habituate within 20..40 s");
  BS_REQUIRE(adapt_35s.sensory.thermal.perceived_thermal_shock_01 < 0.25f, "Habituation must drop perceived shock sharply");

  // 4c. Olfactory benign habituation vs aversive HoldBreathAndVentilate
  sens_in.water_contact_active = false;
  sens_in.ambient_odor_01 = 0.75f;
  const auto odor_0 = engine.step(sens_in, 1.0f);
  const auto odor_180 = engine.step(sens_in, 180.0f);
  BS_REQUIRE(odor_180.sensory.olfactory.olfactory_habituation_01 > 0.70f, "Benign odor must habituate over 3 min");
  BS_REQUIRE(
      odor_180.sensory.olfactory.perceived_benign_odor_01 < odor_0.sensory.olfactory.perceived_benign_odor_01 * 0.35f,
      "Perceived benign odor intensity must fall markedly after habituation");

  sens_in.aversive_odor_01 = 0.80f;
  const auto noxious = engine.step(sens_in, 2.0f);
  BS_REQUIRE(noxious.sensory.olfactory.hold_breath_and_ventilate_triggered, "Aversive odor must trigger HoldBreathAndVentilate");
  BS_REQUIRE(
      noxious.sensory.recommended_action == SensoryDefenseAction::HoldBreathAndVentilate,
      "Aversive odor must recommend HoldBreathAndVentilate");

  // 4d. Emotional crying vs reflex tearing + post-cry vagal parasympathetic rebound
  CompleteSelfRegulationInput emo_in{};
  emo_in.age_years = 23.0f;
  emo_in.emotional_stress_01 = 0.90f;
  emo_in.sadness_distress_01 = 0.88f;
  emo_in.crying_suppression_01 = 0.10f;
  const auto crying = engine.step(emo_in, 300.0f);
  BS_REQUIRE(crying.lacrimation.emotional_crying_active, "High prolonged distress must trigger emotional crying");
  BS_REQUIRE(crying.lacrimation.emotional_tear_rate_ml_min > 0.25f, "Emotional crying must produce high tear flow");
  BS_REQUIRE(crying.lacrimation.tear_protein_enrichment_factor > 1.15f, "Emotional tears must show protein enrichment");

  emo_in.emotional_stress_01 = 0.20f;
  emo_in.sadness_distress_01 = 0.15f;
  const auto post_cry = engine.step(emo_in, 180.0f);
  BS_REQUIRE(post_cry.lacrimation.post_cry_vagal_rebound_01 > 0.35f, "Crying must produce post-cry vagal calming rebound");
  BS_REQUIRE(post_cry.lacrimation.net_emotional_relief_01 > 0.30f, "Post-cry rebound must yield measurable emotional relief");

  // 4e. Ultradian 90-min BRAC focus cycle
  engine.reset(23.0f, BiologicalSex::Female, 15.0f);
  CompleteSelfRegulationInput focus_in{};
  focus_in.age_years = 23.0f;
  focus_in.active_cognitive_focus = true;
  float max_alert = 0.0f;
  float min_alert = 1.0f;
  bool prompted_break = false;
  for (int m = 0; m < 90; ++m) {
    const auto& s = engine.step(focus_in, 60.0f);
    if (s.ultradian.cognitive_alertness_01 > max_alert) max_alert = s.ultradian.cognitive_alertness_01;
    if (s.ultradian.cognitive_alertness_01 < min_alert) min_alert = s.ultradian.cognitive_alertness_01;
    if (s.ultradian.micro_break_recommended) prompted_break = true;
  }
  BS_REQUIRE(max_alert - min_alert > 0.25f, "Ultradian 90-min BRAC must cycle cognitive alertness");
  BS_REQUIRE(prompted_break, "90 min uninterrupted focus must prompt micro-break/stretch/hydrate");
  engine.apply_ultradian_micro_break(10.0f);
  BS_REQUIRE(!engine.state().ultradian.micro_break_recommended, "Micro-break must clear break urge");

  // 4f. Proactive Allostasis (evaluate_allostatic_actions BEFORE deficit occurs)
  BodyGenome genome{};
  genome.age_years = 23.0;
  genome.sex = BiologicalSex::Female;

  // Planned gymnastics splits/inversion with 180 mL bladder (>140 mL) -> PreActivityToiletVoid
  AllostasisPlanInput gym_plan_in{};
  gym_plan_in.upcoming_activity = UpcomingActivityKind::GymnasticsOrSplitsInversion;
  gym_plan_in.minutes_until_activity = 10.0f;
  gym_plan_in.bladder_volume_ml = 180.0f;
  gym_plan_in.hydration_01 = 0.62f;
  const AllostasisPlan gym_plan = AllostasisPlanner::evaluate_allostatic_actions(genome, gym_plan_in);
  BS_REQUIRE(
      gym_plan.has_action(AllostaticActionKind::PreActivityToiletVoid) && gym_plan.pre_activity_toilet_void,
      "Planned gymnastics split with 180 mL bladder must trigger proactive PreActivityToiletVoid");
  BS_REQUIRE(
      gym_plan.has_action(AllostaticActionKind::PreWorkoutHydration) && gym_plan.recommended_prehydrate_ml >= 180.0f,
      "Planned gymnastics with 0.62 hydration must trigger proactive PreWorkoutHydration");

  // Pre-sleep preventive toilet + teeth brushing + bedroom thermal adjustment
  AllostasisPlanInput sleep_plan_in{};
  sleep_plan_in.upcoming_activity = UpcomingActivityKind::GoingToSleep;
  sleep_plan_in.minutes_until_activity = 20.0f;
  sleep_plan_in.bladder_volume_ml = 155.0f;
  sleep_plan_in.oral_hygiene_hours_since_brush = 11.0f;
  sleep_plan_in.bedroom_temp_c = 23.5f;
  const AllostasisPlan sleep_plan = evaluate_allostatic_actions(genome, sleep_plan_in);
  BS_REQUIRE(sleep_plan.pre_sleep_preventive_toilet, "Pre-sleep plan must include preventive toilet void");
  BS_REQUIRE(sleep_plan.pre_sleep_brush_teeth, "Pre-sleep plan must include teeth brushing");
  BS_REQUIRE(sleep_plan.pre_sleep_thermal_adjustment, "Warm bedroom (23.5 C) must trigger pre-sleep thermal adjustment");

  // Pre-cold layering (put on hoodie BEFORE shivering starts)
  AllostasisPlanInput cold_plan_in{};
  cold_plan_in.upcoming_activity = UpcomingActivityKind::OutdoorColdExposure;
  cold_plan_in.minutes_until_activity = 15.0f;
  cold_plan_in.ambient_temp_c = 21.0f;
  cold_plan_in.forecast_ambient_temp_c = 9.0f;
  cold_plan_in.clothing_clo = 0.55f;
  const AllostasisPlan cold_plan = evaluate_allostatic_actions(genome, cold_plan_in);
  BS_REQUIRE(
      cold_plan.has_action(AllostaticActionKind::PutOnHoodieOrLayer) && cold_plan.put_on_hoodie_or_layer,
      "Upcoming cold exposure (21 -> 9 C) in 0.55 clo must trigger proactive PutOnHoodieOrLayer");
  BS_REQUIRE(cold_plan.recommended_target_clo > 1.10f, "Cold layering target clo must exceed current light clothing");

  std::printf("[PASS] Test 4: Sensory, crying, BRAC & allostasis (dark=%.2f, shower_hab=%.2f, "
              "post_cry_vagal=%.2f, gym_actions=%u)\n",
              dark_snap.sensory.retinal.dark_adaptation_01,
              adapt_35s.sensory.thermal.thermal_habituation_01,
              post_cry.lacrimation.post_cry_vagal_rebound_01,
              static_cast<unsigned>(gym_plan.action_count));
}

// =============================================================================
// Test 5: Edition Isolation (FULL=1 vs FULL=0), Age Clamping & Robustness
// =============================================================================
void test_edition_isolation_and_invariants() {
  CompleteHumanSelfRegulation engine{};

  // Adult age strict clamping [18.0, 95.0]
  engine.reset(10.0f, BiologicalSex::Female);
  BS_REQUIRE(engine.state().evaluated_age_years == 18.0f, "Underage input must strictly clamp to 18.0 years");
  engine.reset(135.0f, BiologicalSex::Female);
  BS_REQUIRE(engine.state().evaluated_age_years == 95.0f, "Over-max age must strictly clamp to 95.0 years");

  // NaN / Inf safety
  CompleteSelfRegulationInput nan_in{};
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  nan_in.age_years = qnan;
  nan_in.organ.map_mmhg = inf;
  nan_in.organ.paco2_mmhg = qnan;
  nan_in.ambient_illuminance_lux = -inf;
  nan_in.duvet_microclimate_temp_c = qnan;
  const auto& safe_snap = engine.step(nan_in, qnan);
  BS_REQUIRE(all_snapshot_finite(safe_snap), "NaN/Inf inputs and dt must produce strictly finite snapshot");
  BS_REQUIRE(safe_snap.evaluated_age_years >= 18.0f && safe_snap.evaluated_age_years <= 95.0f, "Age remains adult");

  // Edition isolation test
  engine.reset(23.0f, BiologicalSex::Female);
  CompleteSelfRegulationInput ed_in{};
  ed_in.age_years = 23.0f;
  ed_in.sex = BiologicalSex::Female;
  ed_in.privacy_01 = 0.95f;
  ed_in.autonomic_arousal_tension_01 = 0.88f;
  ed_in.requested_resolution_mode = AdultResolutionMode::Idle;
  engine.step(ed_in, 240.0f);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  BS_REQUIRE(is_complete_intimate_regulation_enabled(), "FULL edition must enable intimate regulation");
  BS_REQUIRE(engine.state().intimate_regulation_enabled, "Snapshot must report FULL intimate enabled");

  // Female vaginal Lactobacillus acid-pH barrier (3.8..4.5)
  const auto vb0 = engine.state().bio_barriers.vaginal_barrier;
  BS_REQUIRE(vb0.active, "FULL edition adult female must have active vaginal microbiome barrier");
  BS_REQUIRE(vb0.vaginal_ph >= 3.80f && vb0.vaginal_ph <= 4.50f, "Healthy 23y female vaginal pH must be in 3.8..4.5");
  BS_REQUIRE(vb0.lactobacillus_dominance_01 > 0.75f, "Reproductive-age female must have strong Lactobacillus dominance");

  // Perturbation + recovery into 3.8..4.5
  engine.apply_vaginal_ph_perturbation(1.25f);
  BS_REQUIRE(engine.state().bio_barriers.vaginal_barrier.vaginal_ph > 5.0f, "Perturbation raises vaginal pH");
  engine.step(ed_in, 10.0f * 3600.0f);
  const float vag_rec = engine.state().bio_barriers.vaginal_barrier.vaginal_ph;
  BS_REQUIRE(vag_rec >= 3.80f && vag_rec <= 4.50f, "Lactobacillus lactic acid must restore vaginal pH to 3.8..4.5");

  // Adult autonomic resolution cycle (private oxytocin/prolactin/endorphin release)
  ed_in.requested_resolution_mode = AdultResolutionMode::PrivateAutonomicResolution;
  const auto res_snap = engine.step(ed_in, 180.0f);
  const auto ar = res_snap.bio_barriers.autonomic_resolution;
  BS_REQUIRE(ar.active, "FULL edition autonomic resolution must be active");
  BS_REQUIRE(ar.mode == AdultResolutionMode::PrivateAutonomicResolution, "Private resolution mode must activate");
  BS_REQUIRE(ar.oxytocin_01 > 0.65f, "Private resolution must release oxytocin");
  BS_REQUIRE(ar.prolactin_01 > 0.65f, "Private resolution must release prolactin");
  BS_REQUIRE(ar.endorphin_01 > 0.60f, "Private resolution must release endorphins");
  BS_REQUIRE(ar.detumescence_progress_01 > 0.85f, "Private resolution must drive vasocongestive detumescence");
  BS_REQUIRE(ar.parasympathetic_rebound_01 > 0.60f, "Private resolution must produce deep parasympathetic calm");
  BS_REQUIRE(ar.cortisol_reduction_01 > 0.35f, "Private resolution must attenuate cortisol");
  BS_REQUIRE(ar.sleep_onset_benefit_01 > 0.55f, "Private resolution must improve sleep onset readiness");

  // Cognitive breath-down distraction pathway (without sharp prolactin surge)
  engine.reset(23.0f, BiologicalSex::Female);
  ed_in.requested_resolution_mode = AdultResolutionMode::Idle;
  engine.step(ed_in, 180.0f);
  ed_in.requested_resolution_mode = AdultResolutionMode::CognitiveBreathDownDistraction;
  const auto& cog_snap = engine.step(ed_in, 600.0f);
  BS_REQUIRE(
      cog_snap.bio_barriers.autonomic_resolution.prolactin_01 < 0.10f,
      "Cognitive breath-down must not spike prolactin");
  BS_REQUIRE(
      cog_snap.bio_barriers.autonomic_resolution.detumescence_progress_01 > 0.60f,
      "Cognitive breath-down must gradually resolve vasocongestion");

  // Male subject must not activate female vaginal barrier
  engine.reset(28.0f, BiologicalSex::Male);
  BS_REQUIRE(!engine.state().bio_barriers.vaginal_barrier.active, "Male subject must not activate vaginal barrier");
  BS_REQUIRE(engine.state().bio_barriers.vaginal_barrier.vaginal_ph == 0.0f, "Male vaginal_ph must stay 0.0");

  std::printf("[PASS] Test 5 (FULL): Vaginal pH=%.2f (recovered %.2f), Oxy=%.2f, Prl=%.2f, SleepBenefit=%.2f\n",
              vb0.vaginal_ph, vag_rec, ar.oxytocin_01, ar.prolactin_01, ar.sleep_onset_benefit_01);
#else
  BS_REQUIRE(!is_complete_intimate_regulation_enabled(), "CENSORED edition must disable intimate regulation");
  BS_REQUIRE(!engine.state().intimate_regulation_enabled, "Snapshot must report CENSORED intimate disabled");

  // Attempt perturbations and resolution triggers: must remain strictly no-op & zeroed
  engine.apply_vaginal_ph_perturbation(1.5f);
  engine.trigger_adult_autonomic_resolution(AdultResolutionMode::PrivateAutonomicResolution, 1.0f);
  ed_in.requested_resolution_mode = AdultResolutionMode::PrivateAutonomicResolution;
  const auto& cens_snap = engine.step(ed_in, 180.0f);

  const auto& vb = cens_snap.bio_barriers.vaginal_barrier;
  BS_REQUIRE(!vb.active, "CENSORED vaginal_barrier must be inactive");
  BS_REQUIRE(vb.vaginal_ph == 0.0f, "CENSORED vaginal_ph must be strictly 0.0");
  BS_REQUIRE(vb.target_baseline_ph == 0.0f, "CENSORED target_baseline_ph must be strictly 0.0");
  BS_REQUIRE(vb.lactobacillus_dominance_01 == 0.0f, "CENSORED lactobacillus_dominance must be strictly 0.0");
  BS_REQUIRE(vb.lactic_acid_buffering_01 == 0.0f, "CENSORED lactic_acid_buffering must be strictly 0.0");
  BS_REQUIRE(vb.estrogen_trophic_index_01 == 0.0f, "CENSORED estrogen_trophic_index must be strictly 0.0");

  const auto& ar = cens_snap.bio_barriers.autonomic_resolution;
  BS_REQUIRE(!ar.active, "CENSORED autonomic_resolution must be inactive");
  BS_REQUIRE(ar.mode == AdultResolutionMode::Disabled, "CENSORED mode must be Disabled");
  BS_REQUIRE(ar.autonomic_tension_01 == 0.0f, "CENSORED autonomic_tension_01 must be strictly 0.0");
  BS_REQUIRE(ar.vasocongestion_01 == 0.0f, "CENSORED vasocongestion_01 must be strictly 0.0");
  BS_REQUIRE(ar.detumescence_progress_01 == 0.0f, "CENSORED detumescence_progress_01 must be strictly 0.0");
  BS_REQUIRE(ar.oxytocin_01 == 0.0f, "CENSORED oxytocin_01 must be strictly 0.0");
  BS_REQUIRE(ar.prolactin_01 == 0.0f, "CENSORED prolactin_01 must be strictly 0.0");
  BS_REQUIRE(ar.endorphin_01 == 0.0f, "CENSORED endorphin_01 must be strictly 0.0");
  BS_REQUIRE(ar.parasympathetic_rebound_01 == 0.0f, "CENSORED parasympathetic_rebound_01 must be strictly 0.0");
  BS_REQUIRE(ar.cortisol_reduction_01 == 0.0f, "CENSORED cortisol_reduction_01 must be strictly 0.0");
  BS_REQUIRE(ar.sleep_onset_benefit_01 == 0.0f, "CENSORED sleep_onset_benefit_01 must be strictly 0.0");
  BS_REQUIRE(ar.resolution_cycle_count == 0u, "CENSORED resolution_cycle_count must be strictly 0");

  std::printf("[PASS] Test 5 (CENSORED): All intimate/vaginal/autonomic-resolution fields strictly disabled & zeroed\n");
#endif

  // Verify slug helper names are non-empty ASCII
  BS_REQUIRE(!somatic_relief_action_name(SomaticReliefAction::UncrossAndShakeLimb).empty(), "Somatic slug non-empty");
  BS_REQUIRE(!clearing_action_name(ClearingAction::BlowNoseWithTissue).empty(), "Clearing slug non-empty");
  BS_REQUIRE(!gi_comfort_action_name(GiComfortAction::TurnLeftLateralOrPropUp).empty(), "GI slug non-empty");
  BS_REQUIRE(!allostatic_action_name(AllostaticActionKind::PreActivityToiletVoid).empty(), "Allostasis slug non-empty");

  // Verify BioFluidStateMod coupling helper
  BioFluidStateMod bio_mod{};
  sync_complete_regulation_to_biofluid_mod(engine.state(), bio_mod);
  BS_REQUIRE(std::isfinite(bio_mod.rhinitis_purulence_01), "BioFluid coupling stays finite");
}

}  // namespace

int main() {
  test_organ_autoregulation_plateaus_and_shunt();
  test_somatic_pressure_defense();
  test_bio_barriers_clearing_and_gi();
  test_sensory_emotional_ultradian_and_allostasis();
  test_edition_isolation_and_invariants();

  std::printf("ALL %d CHECKS PASSED in complete_human_self_regulation_test (%s edition).\n",
              g_checks,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              "FULL"
#else
              "CENSORED"
#endif
  );
  return EXIT_SUCCESS;
}
