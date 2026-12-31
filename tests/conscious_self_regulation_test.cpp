// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#include "scene/apartment_life_interactions.h"
#include "scene/conscious_self_regulation.h"

namespace {

int g_checks_passed = 0;

void require(bool condition, const char* msg) {
  if (!condition) {
    std::fprintf(stderr, "[FAIL] conscious_self_regulation_test: %s\n", msg);
    std::exit(1);
  }
  ++g_checks_passed;
}

bool state_all_finite(const bs::scene::ConsciousSelfRegState& s) {
  const bool base_ok =
      std::isfinite(s.age_years) && s.age_years >= 18.0f && s.age_years <= 95.0f &&
      std::isfinite(s.height_m) && std::isfinite(s.time_of_day_hours) &&
      std::isfinite(s.sim_time_s) &&
      std::isfinite(s.env.room_temp_c) && std::isfinite(s.env.outdoor_temp_c) &&
      std::isfinite(s.env.thermostat_setpoint_c) && std::isfinite(s.env.room_co2_ppm) &&
      std::isfinite(s.env.room_odor_01) && std::isfinite(s.env.indoor_light_lux) &&
      std::isfinite(s.thermal.core_temp_c) && std::isfinite(s.thermal.skin_temp_c) &&
      std::isfinite(s.thermal.thermal_discomfort_signed) &&
      std::isfinite(s.thermal.garment_wetness_01) &&
      std::isfinite(s.body.posture_slouch_01) && std::isfinite(s.body.doms_01) &&
      std::isfinite(s.body.venous_leg_heaviness_01) &&
      std::isfinite(s.wound.bleeding_ml_s) && std::isfinite(s.wound.total_blood_loss_ml) &&
      std::isfinite(s.wound.manual_tamponade_mmhg) &&
      std::isfinite(s.wound.fibrin_clot_stability_01) &&
      std::isfinite(s.wound.gauze_absorption_ml) &&
      std::isfinite(s.grooming.oral_plaque_01) &&
      std::isfinite(s.grooming.forehead_sebum_ug_cm2) &&
      std::isfinite(s.grooming.skin_hydration_01) &&
      std::isfinite(s.grooming.lip_moisture_01) &&
      std::isfinite(s.grooming.intimate_cleanliness_01) &&
      std::isfinite(s.metabolic.hydration_01) && std::isfinite(s.metabolic.bladder_ml) &&
      std::isfinite(s.mental.heart_rate_bpm) &&
      std::isfinite(s.mental.sympathetic_stress_01) &&
      std::isfinite(s.mental.vagal_tone_01) && std::isfinite(s.mental.melatonin_01);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  return base_ok && std::isfinite(s.intimate.autonomic_arousal_01) &&
         std::isfinite(s.intimate.refractory_parasympathetic_rest_01);
#else
  return base_ok;
#endif
}

bool chain_contains(
    const std::vector<bs::scene::ConsciousActionOutcome>& chain,
    bs::scene::ConsciousActionId id) {
  for (const auto& step : chain) {
    if (step.action_id == id) return true;
  }
  return false;
}

// ============================================================================
// Test 1: Catalog Completeness, Slug Round-Trip, Adult Clamp & Edition Isolation
// ============================================================================

void test_catalog_completeness_and_edition_isolation() {
  using namespace bs::scene;

  const auto all_actions = list_conscious_actions();
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  require(all_actions.size() >= 52u, "FULL edition must have >= 52 distinct conscious actions");
  require(all_actions.size() == 65u, "FULL edition expected exact 65 conscious actions");
  require(kConsciousRegDomainCount == 10u, "FULL edition must expose 10 conscious domains");
#else
  require(all_actions.size() >= 49u, "CENSORED edition must have >= 49 distinct conscious actions");
  require(all_actions.size() == 62u, "CENSORED edition expected exact 62 conscious actions");
  require(kConsciousRegDomainCount == 9u, "CENSORED edition must expose 9 conscious domains");
#endif

  std::set<std::string> seen_slugs;
  for (size_t i = 0u; i < all_actions.size(); ++i) {
    const ConsciousActionId id = all_actions[i];
    const auto& meta = conscious_action_metadata(id);
    require(static_cast<size_t>(meta.id) == i, "catalog metadata id must match enum index 1:1");
    require(meta.slug != nullptr && meta.slug[0] != '\0', "action slug must be non-empty");
    require(meta.display_name != nullptr && meta.display_name[0] != '\0',
            "action display_name must be non-empty");
    require(seen_slugs.insert(meta.slug).second, "every action slug must be strictly unique");
    require(meta.default_duration_s > 0.0f && std::isfinite(meta.default_duration_s),
            "action default_duration_s must be positive finite");
    require(conscious_domain_name(meta.domain)[0] != '\0', "domain name valid");
    require(conscious_room_name(meta.target_room)[0] != '\0', "room name valid");
    require(conscious_fixture_name(meta.target_fixture)[0] != '\0', "fixture name valid");
    require(conscious_posture_name(meta.required_posture)[0] != '\0', "posture name valid");

    const auto roundtrip = find_conscious_action_by_slug(meta.slug);
    require(roundtrip.has_value() && *roundtrip == id,
            "find_conscious_action_by_slug must round-trip every catalog entry");
  }

  for (size_t d = 0u; d < kConsciousRegDomainCount; ++d) {
    const auto dom = static_cast<ConsciousRegDomain>(d);
    const auto by_dom = list_conscious_actions(dom);
    require(!by_dom.empty(), "every active domain must contain at least one conscious action");
  }

  // Edition isolation checks for adult private intimate actions.
  const auto slug_privacy = find_conscious_action_by_slug("verify_room_privacy_door_curtains");
  const auto slug_downreg = find_conscious_action_by_slug("private_arousal_down_regulate");
  const auto slug_resolve = find_conscious_action_by_slug("private_intimate_resolution_and_wash");
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  require(slug_privacy.has_value() && *slug_privacy == ConsciousActionId::VerifyRoomPrivacyDoorCurtains,
          "FULL edition must expose VerifyRoomPrivacyDoorCurtains");
  require(slug_downreg.has_value() && *slug_downreg == ConsciousActionId::PrivateArousalDownRegulate,
          "FULL edition must expose PrivateArousalDownRegulate");
  require(slug_resolve.has_value() && *slug_resolve == ConsciousActionId::PrivateIntimateResolutionAndWash,
          "FULL edition must expose PrivateIntimateResolutionAndWash");
#else
  require(!slug_privacy.has_value(), "CENSORED edition must exclude VerifyRoomPrivacyDoorCurtains");
  require(!slug_downreg.has_value(), "CENSORED edition must exclude PrivateArousalDownRegulate");
  require(!slug_resolve.has_value(), "CENSORED edition must exclude PrivateIntimateResolutionAndWash");
#endif

  // Strict adult age clamping [18.0 .. 95.0] years.
  ConsciousSelfRegConfig young_cfg{};
  young_cfg.genome.age_years = 10.0;
  ConsciousSelfRegulationEngine young_eng(young_cfg);
  require(std::fabs(young_eng.state().age_years - 18.0f) < 1e-4f,
          "age below 18 must strictly clamp to 18.0 years");

  ConsciousSelfRegConfig old_cfg{};
  old_cfg.genome.age_years = 135.0;
  ConsciousSelfRegulationEngine old_eng(old_cfg);
  require(std::fabs(old_eng.state().age_years - 95.0f) < 1e-4f,
          "age above 95 must strictly clamp to 95.0 years");

  // Direct manual execution smoke test across every single catalog action.
  ConsciousSelfRegulationEngine smoke_eng{};
  for (const auto id : all_actions) {
    const auto res = smoke_eng.execute_conscious_action(id, /*is_manual_trigger=*/true);
    require(res.executed && res.manual_trigger, "manual trigger must execute every catalog action");
    require(state_all_finite(smoke_eng.state()), "state must remain strictly finite after every action");
  }
  require(smoke_eng.history().size() == all_actions.size(),
          "history must record all executed manual actions");

  std::printf("[PASS] Test 1: Catalog completeness (%zu actions, %zu domains), slug round-trip, age clamp & edition isolation\n",
              all_actions.size(), kConsciousRegDomainCount);
}

// ============================================================================
// Test 2: Medical First-Aid Priority Override
// ============================================================================

void test_medical_first_aid_priority_override() {
  using namespace bs::scene;

  ConsciousSelfRegConfig cfg{};
  cfg.genome.age_years = 23.0;
  cfg.genome.sex = bs::BiologicalSex::Female;
  ConsciousSelfRegulationEngine eng(cfg);

  // Set strong leisure/gymnastics context plus active bleeding skin cut.
  eng.set_planned_activity(ConsciousPlannedActivity::Gymnastics);
  auto s = eng.state();
  s.metabolic.bladder_ml = 180.0f;
  s.metabolic.thirst_01 = 0.45f;
  s.mental.mood_valence_01 = 0.30f;
  s.wound.active_skin_cut = true;
  s.wound.wound_inspected = false;
  s.wound.bleeding_ml_s = 0.28f;
  s.wound.wound_debris_01 = 0.72f;
  s.wound.fibrin_clot_stability_01 = 0.12f;
  s.wound.clean_bandage_applied = false;
  s.wound.wound_posture_protected = false;
  s.wound.pain_01 = 0.65f;
  eng.set_state(s);

  // Verify high-stretch activities are blocked while wound is unprotected.
  const auto opts = eng.evaluate_conscious_options();
  bool warmup_blocked = false;
  for (const auto& o : opts) {
    if (o.action_id == ConsciousActionId::WarmupBeforeGymnastics) {
      warmup_blocked = !o.allowed_now;
    }
  }
  require(warmup_blocked, "WarmupBeforeGymnastics must be blocked during active unprotected skin cut");

  // First decision must be a medical override for ApplyDirectGauzePressure.
  const auto first_dec = eng.choose_next_conscious_action();
  require(first_dec.has_action && first_dec.medical_override,
          "active bleeding must trigger medical_override decision");
  require(first_dec.action_id == ConsciousActionId::ApplyDirectGauzePressure,
          "active bleeding > 0.1 mL/s must immediately select ApplyDirectGauzePressure");
  require(first_dec.reasoning_code == ConsciousReasonCode::ActiveBleedingEmergency,
          "reasoning_code must explain ActiveBleedingEmergency");
  require(!first_dec.explanation.empty(), "decision must provide non-empty explanation");

  // Run autonomous first-aid chain and verify exact clinical order.
  const auto chain = eng.run_autonomous_conscious_chain(4u);
  require(chain.size() == 4u, "expected 4-step medical first-aid stabilization chain");
  require(chain[0].action_id == ConsciousActionId::ApplyDirectGauzePressure,
          "Step 1 must be ApplyDirectGauzePressure");
  require(chain[1].action_id == ConsciousActionId::RinseWoundUnderTap,
          "Step 2 must be RinseWoundUnderTap");
  require(chain[2].action_id == ConsciousActionId::WrapCleanBandage,
          "Step 3 must be WrapCleanBandage");
  require(chain[3].action_id == ConsciousActionId::ProtectHealingWoundPosture,
          "Step 4 must be ProtectHealingWoundPosture");

  require(chain[0].delta_bleeding_ml_s < -0.18f,
          "direct 55 mmHg gauze pressure must sharply reduce bleeding flow");
  require(eng.state().wound.bleeding_ml_s < 0.02f,
          "final wound bleeding must be stabilized near zero after bandage");
  require(eng.state().wound.wound_debris_01 < 0.15f,
          "rinse under tap must clear wound debris");
  require(eng.state().wound.clean_bandage_applied,
          "clean sterile MedicalGauze bandage must be applied");
  require(eng.state().wound.gauze_absorption_ml > 0.5f,
          "sterile gauze must absorb blood and residual ooze");
  require(eng.state().wound.wound_posture_protected,
          "healing wound posture must be consciously protected");
  require(eng.state().wound.fibrin_clot_stability_01 >= 0.90f,
          "fibrin clot stability must reach >= 0.90 after first-aid chain");
  require(eng.state().planned_activity != ConsciousPlannedActivity::Gymnastics,
          "ProtectHealingWoundPosture must defer high-stretch gymnastics");

  std::printf("[PASS] Test 2: Medical First-Aid priority override (bleed 0.28 -> %.4f mL/s, clot=%.2f)\n",
              static_cast<double>(eng.state().wound.bleeding_ml_s),
              static_cast<double>(eng.state().wound.fibrin_clot_stability_01));
}

// ============================================================================
// Test 3: Proactive Pre-Gymnastics & Evening Wind-Down Chains
// ============================================================================

void test_proactive_pre_gymnastics_and_evening_wind_down() {
  using namespace bs::scene;

  // --- 3A: Pre-Gymnastics Preparation Chain ---
  {
    ConsciousSelfRegulationEngine eng{};
    eng.set_planned_activity(ConsciousPlannedActivity::Gymnastics);
    auto s = eng.state();
    s.time_of_day_hours = 15.0f;
    s.metabolic.bladder_ml = 175.0f;
    s.metabolic.hydration_01 = 0.62f;
    s.metabolic.thirst_01 = 0.35f;
    s.thermal.current_outfit = ConsciousOutfitKind::WarmHoodieLounge;
    s.thermal.wearing_warm_outer_layer = true;
    s.body.warmed_up_for_gymnastics = false;
    eng.set_state(s);

    const auto chain = eng.run_autonomous_conscious_chain(4u);
    require(chain.size() == 4u, "pre-gymnastics must run 4-step preparation chain");
    require(chain[0].action_id == ConsciousActionId::PreemptiveToiletBeforeActivity,
            "Gym Step 1 must be PreemptiveToiletBeforeActivity");
    require(chain[1].action_id == ConsciousActionId::PreemptiveDrinkWater,
            "Gym Step 2 must be PreemptiveDrinkWater");
    require(chain[2].action_id == ConsciousActionId::SelectActivityAppropriateOutfit,
            "Gym Step 3 must be SelectActivityAppropriateOutfit");
    require(chain[3].action_id == ConsciousActionId::WarmupBeforeGymnastics,
            "Gym Step 4 must be WarmupBeforeGymnastics");

    require(eng.state().metabolic.bladder_ml <= 15.0f,
            "preemptive toilet must empty bladder before gymnastics");
    require(eng.state().metabolic.hydration_01 >= 0.78f,
            "preemptive water must improve hydration before workout");
    require(eng.state().thermal.current_outfit == ConsciousOutfitKind::GymnasticsActivewear,
            "wardrobe selection must switch out of hoodie into GymnasticsActivewear");
    require(!eng.state().thermal.wearing_warm_outer_layer,
            "warm hoodie layer must be removed when changing to activewear");
    require(eng.state().body.warmed_up_for_gymnastics &&
                eng.state().body.warmup_readiness_01 >= 0.99f,
            "mobility warmup must complete before gymnastics");
  }

  // --- 3B: Evening Wind-Down & Sleep Hygiene Chain (22:30) ---
  {
    ConsciousSelfRegulationEngine eng{};
    auto s = eng.state();
    s.time_of_day_hours = 22.5f;  // 22:30
    s.env.indoor_light_lux = 480.0f;
    s.env.curtains_open = true;
    s.env.floor_clothes_count = 3u;
    s.grooming.brushed_teeth_this_period = false;
    s.grooming.oral_plaque_01 = 0.62f;
    s.grooming.flossed_today = false;
    s.grooming.interdental_debris_01 = 0.55f;
    s.mental.melatonin_01 = 0.12f;
    s.mental.sleep_pressure_01 = 0.68f;
    s.mental.in_bed_sleeping = false;
    eng.set_state(s);

    const auto chain = eng.run_autonomous_conscious_chain(6u);
    require(chain.size() == 6u, "evening wind-down must run complete 6-step bedtime chain");
    require(chain[0].action_id == ConsciousActionId::TidyFloorClothesAndRoom,
            "Evening Step 1 must be TidyFloorClothesAndRoom");
    require(chain[1].action_id == ConsciousActionId::DimLightsEveningWindDown,
            "Evening Step 2 must be DimLightsEveningWindDown");
    require(chain[2].action_id == ConsciousActionId::CloseCurtainsForPrivacyOrSleep,
            "Evening Step 3 must be CloseCurtainsForPrivacyOrSleep");
    require(chain[3].action_id == ConsciousActionId::BrushTeeth,
            "Evening Step 4 must be BrushTeeth");
    require(chain[4].action_id == ConsciousActionId::FlossInterdental,
            "Evening Step 5 must be FlossInterdental");
    require(chain[5].action_id == ConsciousActionId::SetAlarmAndGoToBed,
            "Evening Step 6 must be SetAlarmAndGoToBed");

    require(eng.state().env.floor_clothes_count == 0u, "floor clothes must be tidied");
    require(eng.state().env.indoor_light_lux <= 40.0f, "lights must be dimmed for melatonin");
    require(!eng.state().env.curtains_open, "curtains must be closed for sleep");
    require(eng.state().grooming.oral_plaque_01 < 0.08f, "oral plaque must be cleared");
    require(eng.state().grooming.interdental_debris_01 < 0.08f, "interdental debris cleared");
    require(eng.state().mental.melatonin_01 >= 0.50f, "melatonin must rise during wind-down");
    require(eng.state().env.alarm_set_for_morning && eng.state().mental.in_bed_sleeping,
            "alarm must be set and character in bed sleeping");
  }

  std::printf("[PASS] Test 3: Proactive Pre-Gymnastics (4-step) & Evening 22:30 Wind-Down (6-step) chains\n");
}

// ============================================================================
// Test 4: Grooming, Thermal Micro-Climate, Swimsuit, Stress & Recovery
// ============================================================================

void test_thermal_grooming_swimsuit_stress_and_recovery() {
  using namespace bs::scene;

  // --- 4A: Warm 28.5 C & Stuffy Room -> OpenWindowVentilate + RemoveOuterLayer ---
  {
    ConsciousSelfRegulationEngine eng{};
    auto s = eng.state();
    s.env.room_temp_c = 28.5f;
    s.env.outdoor_temp_c = 17.5f;
    s.env.room_co2_ppm = 1380.0f;
    s.env.room_odor_01 = 0.68f;
    s.env.window_open = false;
    s.thermal.wearing_warm_outer_layer = true;
    s.thermal.current_outfit = ConsciousOutfitKind::WarmHoodieLounge;
    s.thermal.skin_temp_c = 35.1f;
    s.thermal.thermal_discomfort_signed = 0.75f;
    eng.set_state(s);

    const auto chain = eng.run_autonomous_conscious_chain(3u);
    require(chain_contains(chain, ConsciousActionId::OpenWindowVentilate),
            "warm stuffy room must trigger OpenWindowVentilate");
    require(chain_contains(chain, ConsciousActionId::RemoveOuterLayer),
            "warm room with outer layer must trigger RemoveOuterLayer");
    require(eng.state().env.window_open, "window must be open");
    require(eng.state().env.room_temp_c < 25.0f, "room temperature must cool significantly");
    require(eng.state().env.room_co2_ppm < 680.0f, "room CO2 must refresh");
    require(!eng.state().thermal.wearing_warm_outer_layer, "outer layer must be removed");
    require(eng.state().thermal.skin_temp_c < 33.9f, "skin temperature must drop noticeably");
  }

  // --- 4B: High Forehead Sebum (230 ug/cm^2) + Dry Lips (0.2) -> Blot + Lip Balm ---
  {
    ConsciousSelfRegulationEngine eng{};
    auto s = eng.state();
    s.grooming.forehead_sebum_ug_cm2 = 230.0f;
    s.grooming.lip_moisture_01 = 0.20f;
    s.grooming.skin_sweat_residue_01 = 0.12f;
    eng.set_state(s);

    const auto chain = eng.run_autonomous_conscious_chain(3u);
    require(chain_contains(chain, ConsciousActionId::BlotOilyTZoneWithTissue),
            "230 ug/cm^2 midday sebum must trigger BlotOilyTZoneWithTissue");
    require(chain_contains(chain, ConsciousActionId::ApplyLipBalm),
            "0.20 dry lips must trigger ApplyLipBalm");
    require(eng.state().grooming.forehead_sebum_ug_cm2 <= 125.0f,
            "blotting must remove excess T-zone sebum");
    require(eng.state().grooming.lip_moisture_01 >= 0.85f,
            "lip balm must restore lip moisture barrier");

    // Verify full cleanser strips T-zone sebum by -85%.
    ConsciousSelfRegulationEngine wash_eng{};
    auto ws = wash_eng.state();
    ws.grooming.forehead_sebum_ug_cm2 = 280.0f;
    ws.grooming.skin_sweat_residue_01 = 0.55f;
    wash_eng.set_state(ws);
    const auto res = wash_eng.execute_conscious_action(ConsciousActionId::WashFaceWithCleanser, false);
    require(std::fabs(wash_eng.state().grooming.forehead_sebum_ug_cm2 - 42.0f) < 1.0f,
            "WashFaceWithCleanser must strip T-zone sebum by -85%");
    require(res.delta_sebum_ug_cm2 < -230.0f, "delta_sebum_ug_cm2 must report exact sebum drop");
  }

  // --- 4C: Damp Sweaty Swimsuit -> ChangeDampOrSweatyClothes + IntimateBidetWash ---
  {
    ConsciousSelfRegulationEngine eng{};
    auto s = eng.state();
    s.thermal.current_outfit = ConsciousOutfitKind::Swimsuit;
    s.thermal.garment_wetness_01 = 0.78f;
    s.thermal.garment_sweat_odor_01 = 0.65f;
    s.grooming.intimate_cleanliness_01 = 0.52f;
    s.grooming.intimate_moisture_residue_01 = 0.68f;
    eng.set_state(s);

    const auto chain = eng.run_autonomous_conscious_chain(3u);
    require(chain_contains(chain, ConsciousActionId::ChangeDampOrSweatyClothes),
            "damp sweaty swimsuit must trigger ChangeDampOrSweatyClothes");
    require(chain_contains(chain, ConsciousActionId::IntimateBidetWash),
            "post-swimsuit moisture/cleanliness deficit must trigger IntimateBidetWash");
    require(eng.state().thermal.garment_wetness_01 < 0.01f,
            "changed outfit must be dry");
    require(eng.state().thermal.current_outfit != ConsciousOutfitKind::Swimsuit,
            "wet swimsuit must be replaced with clean dry outfit");
    require(eng.state().grooming.intimate_cleanliness_01 >= 0.95f,
            "IntimateBidetWash must restore intimate cleanliness >= 0.95");
  }

  // --- 4D: High Stress & HR -> BoxBreathing4444 + SplashColdWaterFace ---
  {
    ConsciousSelfRegulationEngine eng{};
    auto s = eng.state();
    s.time_of_day_hours = 14.0f;
    s.mental.sympathetic_stress_01 = 0.85f;
    s.mental.heart_rate_bpm = 114.0f;
    s.mental.vagal_tone_01 = 0.28f;
    eng.set_state(s);

    const auto chain = eng.run_autonomous_conscious_chain(3u);
    require(chain_contains(chain, ConsciousActionId::BoxBreathing4444),
            "daytime high stress/HR must trigger BoxBreathing4444");
    require(chain_contains(chain, ConsciousActionId::SplashColdWaterFace),
            "residual elevated stress must chain SplashColdWaterFace vagal reset");
    require(eng.state().mental.heart_rate_bpm <= 90.0f,
            "breathing + cold water diving reflex must measurably lower HR");
    require(eng.state().mental.sympathetic_stress_01 <= 0.30f,
            "breathing + cold water must measurably lower sympathetic stress");
    require(eng.state().mental.vagal_tone_01 >= 0.60f,
            "vagal tone must rise noticeably");
  }

  // --- 4E: Post-Gymnastics DOMS, Desk Sitting, Screen Strain & Post-Meal Reflux ---
  {
    ConsciousSelfRegulationEngine eng{};
    auto s = eng.state();
    s.body.doms_01 = 0.72f;
    s.body.continuous_sitting_min = 55.0f;
    s.body.screen_focus_min = 32.0f;
    s.body.eye_strain_01 = 0.65f;
    s.metabolic.time_since_meal_min = 8.0f;
    s.metabolic.stomach_fullness_01 = 0.80f;
    s.metabolic.reflux_risk_01 = 0.68f;
    s.current_posture = ConsciousPostureTarget::SupineBed;
    eng.set_state(s);

    const auto chain = eng.run_autonomous_conscious_chain(6u);
    require(chain_contains(chain, ConsciousActionId::FoamRollRecovery),
            "high DOMS must trigger FoamRollRecovery");
    require(chain_contains(chain, ConsciousActionId::DeskBreakWalkAndStretch),
            "prolonged sitting must trigger DeskBreakWalkAndStretch");
    require(chain_contains(chain, ConsciousActionId::EyeRestWindowLook202020),
            "screen eye strain must trigger EyeRestWindowLook202020");
    require(chain_contains(chain, ConsciousActionId::SitUprightAfterMeal),
            "post-meal supine reflux risk must trigger SitUprightAfterMeal");
    require(eng.state().body.doms_01 < 0.35f, "foam rolling must relieve DOMS");
    require(eng.state().metabolic.reflux_risk_01 < 0.20f, "sitting upright must lower reflux risk");
  }

  std::printf("[PASS] Test 4: Thermal/micro-climate, sebum/lips, damp swimsuit, stress/HR & body recovery\n");
}

// ============================================================================
// Test 5: ApartmentLife POD Coupling, Passive Drift & FULL Intimate Privacy
// ============================================================================

void test_apartment_life_bridge_and_full_edition_privacy() {
  using namespace bs::scene;

  // --- 5A: Direct Bidirectional Bridge with ApartmentLifeController POD Structs ---
  LivingCharacterState living{};
  living.age_years = 23.0f;
  living.hydration_01 = 0.55f;
  living.bladder_volume_ml = 210.0f;
  living.bladder_urge_01 = 0.38f;
  living.heart_rate_bpm = 108.0f;
  living.vagal_tone_01 = 0.35f;

  SkinSurfaceBridgeState skin{};
  skin.skin_sebum_ug_cm2 = 240.0f;
  skin.skin_temp_c = 34.4f;

  OralSalivaBridgeState oral{};
  oral.oral_hydration_01 = 0.25f;

  ToiletInteractionSession toilet{};
  toilet.bowl.bowl_urine_ml = 180.0f;
  toilet.bowl.flush_active = false;

  ConsciousSelfRegulationEngine eng{};
  eng.sync_from_apartment_life(living, skin, oral, &toilet);
  require(std::fabs(eng.state().grooming.forehead_sebum_ug_cm2 - 240.0f) < 1e-3f,
          "sync_from_apartment_life must import skin sebum");
  require(eng.state().env.toilet_needs_flush_check,
          "sync_from_apartment_life must detect unflushed toilet bowl");

  const auto chain = eng.run_autonomous_conscious_chain(5u);
  require(chain_contains(chain, ConsciousActionId::FlushAndSanitizeCheck),
          "unflushed toilet from ApartmentLife must trigger FlushAndSanitizeCheck");
  require(chain_contains(chain, ConsciousActionId::BlotOilyTZoneWithTissue),
          "high sebum synced from ApartmentLife must trigger BlotOilyTZoneWithTissue");

  eng.apply_to_apartment_life(living, skin, oral, &toilet);
  require(skin.skin_sebum_ug_cm2 < 140.0f,
          "apply_to_apartment_life must write reduced sebum back to SkinSurfaceBridgeState");
  require(toilet.bowl.bowl_urine_ml < 1.0f,
          "apply_to_apartment_life must clear flushed toilet bowl state");
  require(oral.oral_hydration_01 > 0.50f,
          "apply_to_apartment_life must reflect improved hydration/lip care");

  // --- 5B: Passive Drift Time Progression ---
  const double t0 = eng.state().sim_time_s;
  const float b0 = eng.state().metabolic.bladder_ml;
  eng.advance_passive_drift_minutes(60.0f);
  require(eng.state().sim_time_s > t0 + 3500.0, "passive drift must advance sim_time_s");
  require(eng.state().metabolic.bladder_ml > b0 + 40.0f, "passive drift must fill bladder over 60 min");
  require(state_all_finite(eng.state()), "state finite after passive drift");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // --- 5C: FULL Edition Social Privacy Enforcement & Conscious Down-Regulation ---
  {
    ConsciousSelfRegulationEngine priv_eng{};
    auto s = priv_eng.state();
    s.others_present_or_visible = true;
    s.intimate.autonomic_arousal_01 = 0.82f;
    priv_eng.set_state(s);

    const auto opts = priv_eng.evaluate_conscious_options();
    bool res_blocked = false;
    for (const auto& o : opts) {
      if (o.action_id == ConsciousActionId::PrivateIntimateResolutionAndWash) {
        res_blocked = !o.allowed_now;
      }
    }
    require(res_blocked,
            "PrivateIntimateResolutionAndWash must be strictly blocked when others are present");

    const auto out = priv_eng.step_autonomous_conscious_action();
    require(out.executed && out.action_id == ConsciousActionId::PrivateArousalDownRegulate,
            "when others are present, high arousal must choose PrivateArousalDownRegulate");
    require(priv_eng.state().intimate.autonomic_arousal_01 < 0.25f,
            "PrivateArousalDownRegulate must consciously reduce arousal");
  }

  // --- 5D: FULL Edition Private Verification -> Resolution + Immediate Bidet Wash & Rest ---
  {
    ConsciousSelfRegulationEngine priv_eng{};
    auto s = priv_eng.state();
    s.others_present_or_visible = false;
    s.door_closed_private = false;
    s.env.curtains_open = true;
    s.privacy_verified = false;
    s.intimate.autonomic_arousal_01 = 0.85f;
    s.intimate.prefer_redirect_over_resolution = false;
    s.grooming.intimate_cleanliness_01 = 0.78f;
    s.mental.sympathetic_stress_01 = 0.40f;
    priv_eng.set_state(s);

    const auto chain = priv_eng.run_autonomous_conscious_chain(3u);
    require(chain.size() >= 2u, "private resolution flow must chain privacy verification then resolution");
    require(chain[0].action_id == ConsciousActionId::VerifyRoomPrivacyDoorCurtains,
            "Step 1 must verify closed door & curtains before private resolution");
    require(chain[1].action_id == ConsciousActionId::PrivateIntimateResolutionAndWash,
            "Step 2 must execute PrivateIntimateResolutionAndWash once privacy verified");
    require(priv_eng.state().privacy_verified && priv_eng.state().door_closed_private &&
                !priv_eng.state().env.curtains_open,
            "privacy door and curtains must be secured");
    require(priv_eng.state().intimate.private_resolution_completed,
            "private resolution flag must be set");
    require(priv_eng.state().intimate.autonomic_arousal_01 < 0.10f,
            "arousal must resolve calmly");
    require(priv_eng.state().grooming.intimate_cleanliness_01 >= 0.95f,
            "resolution must include immediate IntimateBidetWash hygiene");
    require(priv_eng.state().intimate.refractory_parasympathetic_rest_01 >= 0.80f,
            "resolution must enter parasympathetic rest");
    require(!chain[1].chained_followups.empty() &&
                chain[1].chained_followups[0] == ConsciousActionId::IntimateBidetWash,
            "PrivateIntimateResolutionAndWash must record IntimateBidetWash followup");
  }
#endif

  std::printf("[PASS] Test 5: ApartmentLife POD bridge, passive drift & edition-specific privacy checks\n");
}

}  // namespace

int main() {
  std::printf("=== ConsciousSelfRegulationEngine Verification Suite (Edition=%s) ===\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
              "FULL"
#else
              "CENSORED"
#endif
  );

  test_catalog_completeness_and_edition_isolation();
  test_medical_first_aid_priority_override();
  test_proactive_pre_gymnastics_and_evening_wind_down();
  test_thermal_grooming_swimsuit_stress_and_recovery();
  test_apartment_life_bridge_and_full_edition_privacy();

  std::printf("[ALL PASS] conscious_self_regulation_test: %d checks passed, 0 failures!\n",
              g_checks_passed);
  return 0;
}
