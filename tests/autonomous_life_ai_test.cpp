// SPDX-License-Identifier: AGPL-3.0-only
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "scene/autonomous_life_ai.h"

namespace {

int g_checks_passed = 0;

void require(bool condition, const char* msg) {
  if (!condition) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
  ++g_checks_passed;
}

bool all_finite(const bs::scene::AutonomousLifeEngine& eng) {
  const auto& d = eng.drives();
  const auto& sc = eng.self_control();
  const auto& cmd = eng.action_command();
  const auto& t = eng.telemetry();
  return std::isfinite(d.age_years) && std::isfinite(d.height_m) &&
         std::isfinite(d.time_of_day_s) && std::isfinite(d.fatigue_01) &&
         std::isfinite(d.stress_01) && std::isfinite(d.heart_rate_bpm) &&
         std::isfinite(d.core_temp_c) && std::isfinite(d.hydration_01) &&
         std::isfinite(d.bladder_ml) && std::isfinite(d.rectal_stool_ml) &&
         std::isfinite(d.oral_plaque_01) && std::isfinite(d.saliva_freshness_01) &&
         std::isfinite(d.skin_sebum_ug_cm2) && std::isfinite(d.body_sweat_residue_01) &&
         std::isfinite(d.dandruff_load_01) && std::isfinite(d.perineal_cleanliness_01) &&
         std::isfinite(d.perineal_residue_ml) && std::isfinite(sc.self_control_capacity_01) &&
         std::isfinite(sc.bladder_sphincter_effort_01) &&
         std::isfinite(sc.urgency_posture_fidget_01) &&
         std::isfinite(cmd.world_position_m[0]) && std::isfinite(cmd.world_position_m[1]) &&
         std::isfinite(cmd.world_position_m[2]) && std::isfinite(cmd.heading_rad) &&
         std::isfinite(cmd.walk_speed_m_s) && std::isfinite(t.total_sleep_hours) &&
         std::isfinite(t.involuntary_leaked_urine_ml);
}

void test_full_24h_autonomous_living_cycle() {
  using namespace bs::scene;

  AutonomousLifeConfig cfg{};
  cfg.genome.age_years = 23.0;
  cfg.genome.height_m = 1.72;
  cfg.genome.sex = bs::BiologicalSex::Female;
  cfg.initial_mode = LifeControlMode::AutonomousObserver;
  cfg.start_time_of_day_hours = 6.5f;  // 06:30 wake-up
  cfg.enable_post_urination_bidet = true;
  cfg.spawn_initial_dropped_garment = false;

  AutonomousLifeEngine eng(cfg);
  // Drop a worn top on the LivingStudio floor for Hannah to notice and tidy.
  const uint32_t gid = eng.drop_garment_on_floor({3.85f, 0.0f, 2.45f}, 0.78f, "StudioTop");
  require(gid >= 1u, "drop_garment_on_floor returns valid id");
  require(eng.pending_dropped_garment_count() == 1u, "1 dropped garment pending on floor");

  const auto t0 = std::chrono::steady_clock::now();
  eng.simulate_hours(24.0f, 1.0f);
  const auto t1 = std::chrono::steady_clock::now();
  const double sim_24h_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  const auto& tel = eng.telemetry();
  const auto& drv = eng.drives();
  const auto& log = eng.activity_log();

  std::printf(
      "[24h_test] Edition=%s wall_ms=%.2f log_entries=%zu toilet=%u (U:%u D:%u) "
      "bidet=%u flush=%u handwash_post_toilet=%u brush=%u water=%u meals=%u "
      "workouts=%u showers=%u tidied=%u sleep_h=%.2f min_hyd=%.3f max_plaque=%.3f "
      "min_post_brush_plaque=%.3f leaked_ml=%.3f walked_m=%.1f\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      "FULL",
#else
      "CENSORED",
#endif
      sim_24h_ms,
      log.size(),
      tel.toilet_total_visits,
      tel.toilet_urinate_count,
      tel.toilet_defecate_count,
      tel.intimate_bidet_wash_count,
      tel.toilet_flush_count,
      tel.post_toilet_handwash_count,
      tel.brush_teeth_count,
      tel.water_glasses_drunk,
      tel.meals_eaten,
      tel.workouts_completed,
      tel.shower_and_dry_count,
      tel.garments_tidied_count,
      tel.total_sleep_hours,
      tel.min_hydration_observed_01,
      tel.max_oral_plaque_observed_01,
      tel.min_oral_plaque_after_brush_01,
      tel.involuntary_leaked_urine_ml,
      tel.total_distance_walked_m);

  // Print concise chronological timeline for auditability.
  std::printf("[24h_timeline] (%zu events):\n", log.size());
  for (const auto& e : log) {
    std::printf(
        "  %s | %-28s | %-12s | bladder=%5.1fmL hyd=%.2f plaque=%.2f sebum=%5.1f perineal=%.2f fat=%.2f | %s\n",
        e.timestamp_hhmm.c_str(),
        self_care_activity_name(e.activity),
        life_room_name(e.room),
        e.bladder_ml,
        e.hydration_01,
        e.oral_plaque_01,
        e.sebum_ug_cm2,
        e.perineal_cleanliness_01,
        e.fatigue_01,
        e.reason.c_str());
  }

  require(all_finite(eng), "24h simulation maintains finite state with zero NaNs");
  require(sim_24h_ms < 250.0, "24h fast-forward finishes well within real-time budget (< 250 ms)");
  require(tel.toilet_total_visits >= 3u, "at least 3 autonomous toilet visits in 24h");
  require(tel.toilet_urinate_count >= 2u, "at least 2 urination visits in 24h");
  require(tel.toilet_defecate_count >= 1u, "at least 1 defecation visit in 24h");
  require(tel.intimate_bidet_wash_count >= 1u, "performs autonomous intimate bidet wash");
  require(tel.toilet_flush_count == tel.toilet_total_visits, "100% toilet flush compliance");
  require(tel.post_toilet_handwash_count == tel.toilet_total_visits, "100% post-toilet handwash compliance");
  require(tel.handwash_compliance_01 >= 0.999f, "handwash compliance ratio == 1.0");
  require(tel.brush_teeth_count >= 2u, "brushes teeth at least twice (morning & night)");
  require(tel.min_oral_plaque_after_brush_01 < 0.10f, "brushing reduces oral plaque below 0.10");
  require(tel.water_glasses_drunk >= 4u, "drinks at least 4 glasses of water in 24h");
  require(tel.meals_eaten >= 2u, "eats at least 2 meals in 24h");
  require(tel.min_hydration_observed_01 > 0.55f, "maintains healthy hydration > 0.55 all day");
  require(tel.workouts_completed >= 1u, "completes gymnastics workout session");
  require(tel.shower_and_dry_count >= 1u, "takes warm shower, dries, and changes into clean outfit");
  require(tel.garments_tidied_count >= 1u, "autonomously tidies dropped floor garment");
  require(eng.pending_dropped_garment_count() == 0u, "zero garments left on floor after tidying");
  require(tel.total_sleep_hours >= 6.0f && tel.total_sleep_hours <= 9.0f,
          "sleeps realistic 6..9 hours overnight");
  require(drv.fatigue_01 < 0.30f, "fatigue recovered after overnight sleep");
  require(tel.involuntary_leaked_urine_ml == 0.0f, "zero involuntary leakage in normal 24h autonomous living");
  require(eng.is_inside_apartment_bounds(eng.action_command().world_position_m),
          "final position inside 10.0 m x 7.5 m apartment bounds");

  // Real-time 60 Hz micro-benchmark (3600 steps = 60 simulated seconds).
  const auto rt0 = std::chrono::steady_clock::now();
  constexpr int kSteps60Hz = 3600;
  for (int i = 0; i < kSteps60Hz; ++i) {
    eng.step(1.0f / 60.0f);
  }
  const auto rt1 = std::chrono::steady_clock::now();
  const double us_per_step =
      std::chrono::duration<double, std::micro>(rt1 - rt0).count() / static_cast<double>(kSteps60Hz);
  std::printf("[60hz_perf] avg_step=%.3f us/step (budget < 50 us/step)\n", us_per_step);
  require(us_per_step < 50.0, "60 Hz step executes strictly under 0.05 ms/step");
}

void test_executive_self_control_and_continence_hold() {
  using namespace bs::scene;

  // Subtest 2A: 380 mL bladder mid-task -> voluntary hold -> calm walk -> clean void -> zero leak!
  AutonomousLifeConfig cfg{};
  cfg.start_time_of_day_hours = 11.0f;
  cfg.initial_bladder_ml = 110.0f;
  cfg.initial_rectal_stool_ml = 70.0f;
  cfg.initial_oral_plaque_01 = 0.12f;
  cfg.initial_hydration_01 = 0.80f;
  cfg.initial_hunger_01 = 0.20f;
  cfg.initial_fatigue_01 = 0.15f;

  AutonomousLifeEngine eng(cfg);
  // Step 30 s so Hannah is actively mid-task in LivingStudio.
  for (int i = 0; i < 30; ++i) {
    eng.step(1.0f);
  }

  // Inject 380 mL bladder load mid-task.
  eng.set_bladder_volume_ml(380.0f);
  eng.step(0.5f);

  require(eng.self_control().voluntary_bladder_hold,
          "voluntary_bladder_hold engages immediately at 380 mL");
  require(eng.self_control().bladder_sphincter_effort_01 > 0.40f,
          "external urethral sphincter effort active during 380 mL hold");
  require(eng.self_control().continence_alert >= ContinenceAlertLevel::StrongUrge,
          "continence alert escalates to StrongUrge at 380 mL");
  require(eng.telemetry().involuntary_leaked_urine_ml == 0.0f,
          "zero leakage while initiating voluntary bladder hold at 380 mL");

  bool observed_walking_while_holding = false;
  bool observed_sphincter_release = false;
  for (int s = 0; s < 180; ++s) {
    eng.step(0.5f);
    if (eng.action_command().micro_phase == SelfCareMicroPhase::NavigatingToFixture &&
        eng.action_command().active_activity == SelfCareActivityId::ToiletUrinate) {
      observed_walking_while_holding = true;
      require(eng.self_control().voluntary_bladder_hold,
              "voluntary_bladder_hold stays active while walking to toilet");
      require(eng.telemetry().involuntary_leaked_urine_ml == 0.0f,
              "zero leakage while walking calmly to toilet");
    }
    if (eng.action_command().relax_urinary_sphincter) {
      observed_sphincter_release = true;
      require(!eng.self_control().voluntary_bladder_hold,
              "voluntary_bladder_hold releases once seated and voiding");
    }
    if (eng.drives().bladder_ml < 15.0f && observed_sphincter_release) {
      break;
    }
  }

  require(observed_walking_while_holding, "Hannah navigated calmly to bathroom while holding continence");
  require(observed_sphincter_release, "Hannah released sphincter on reaching toilet");
  require(eng.drives().bladder_ml < 15.0f, "bladder emptied cleanly upon toilet voiding");
  require(eng.telemetry().involuntary_leaked_urine_ml == 0.0f,
          "exact 0.0 mL leakage across entire 380 mL hold-walk-void sequence");

  // Subtest 2B: Extreme overfill (620 mL) while forcibly blocking toilet in ManualPlayerControl!
  eng.set_control_mode(LifeControlMode::ManualPlayerControl);
  eng.set_toilet_access_blocked(true);
  const bool blocked_attempt = eng.trigger_manual_activity(SelfCareActivityId::ToiletUrinate, true);
  require(!blocked_attempt, "blocked toilet access rejects ToiletUrinate trigger");

  const float cap_before = eng.self_control().self_control_capacity_01;
  eng.set_bladder_volume_ml(620.0f);
  for (int i = 0; i < 180; ++i) {
    eng.step(1.0f);
  }
  const float cap_after = eng.self_control().self_control_capacity_01;
  std::printf(
      "[self_control_test] extreme_620mL_hold: cap %.3f -> %.3f alert=%s fidget=%.2f "
      "overflow_warn=%d leaked=%.2fmL\n",
      cap_before,
      cap_after,
      continence_alert_name(eng.self_control().continence_alert),
      eng.self_control().urgency_posture_fidget_01,
      eng.self_control().bladder_overflow_warning ? 1 : 0,
      eng.telemetry().involuntary_leaked_urine_ml);

  require(cap_after < cap_before - 0.15f,
          "extreme 620 mL blocked hold drains executive self_control_capacity_01");
  require(eng.self_control().bladder_overflow_warning,
          "physiological overflow warning active during 620 mL blocked hold");
  require(eng.self_control().urgency_posture_fidget_01 > 0.70f,
          "urgency posture fidgeting escalates strongly above 500 mL");
  require(eng.telemetry().involuntary_leaked_urine_ml > 0.0f,
          "forced extreme overfill past 600 mL triggers realistic physiological overflow");

  // Subtest 2C: Impulse resistance (itch) + 4-7-8 breath recovery.
  eng.set_toilet_access_blocked(false);
  eng.set_bladder_volume_ml(120.0f);
  eng.set_itch_impulse_01(0.75f);
  eng.step(1.0f);
  require(eng.self_control().scratch_inhibited, "executive control inhibits dry-skin scratching impulse");
  require(eng.telemetry().scratch_impulses_resisted >= 1u, "counts resisted scratch impulse");

  const float cap_pre_breath = eng.self_control().self_control_capacity_01;
  const float stress_pre_breath = eng.drives().stress_01;
  require(eng.trigger_manual_activity(SelfCareActivityId::SelfRegulateBreathAndPosture, false),
          "manual 4-7-8 breathing triggers cleanly");
  for (int i = 0; i < 95; ++i) {
    eng.step(1.0f);
  }
  require(eng.self_control().self_control_capacity_01 > cap_pre_breath + 0.10f,
          "4-7-8 breathing replenishes executive self-control capacity");
  require(eng.drives().stress_01 < stress_pre_breath, "4-7-8 breathing reduces autonomic stress");
  require(all_finite(eng), "self-control stress test ends with finite state");
}

void test_dual_mode_handover_and_manual_self_care() {
  using namespace bs::scene;

  AutonomousLifeConfig cfg{};
  cfg.start_time_of_day_hours = 7.0f;
  cfg.initial_bladder_ml = 330.0f;
  cfg.initial_mode = LifeControlMode::AutonomousObserver;

  AutonomousLifeEngine eng(cfg);
  // Step briefly until Hannah is actively walking autonomously toward bathroom.
  bool walking_auto = false;
  for (int i = 0; i < 15; ++i) {
    eng.step(0.5f);
    if (eng.action_command().walk_speed_m_s > 0.2f &&
        eng.action_command().micro_phase == SelfCareMicroPhase::NavigatingToFixture) {
      walking_auto = true;
      break;
    }
  }
  require(walking_auto, "Hannah starts walking autonomously before manual takeover");
  const auto pos_before_handover = eng.action_command().world_position_m;

  // Instant seamless takeover via live manual WASD input!
  ManualControlInput wasd{};
  wasd.move_forward = 1.0f;
  wasd.move_right = 0.25f;
  eng.override_with_manual_input(wasd);
  require(eng.control_mode() == LifeControlMode::ManualPlayerControl,
          "override_with_manual_input switches cleanly to ManualPlayerControl");

  const auto pos_at_handover = eng.action_command().world_position_m;
  const float jump_dist = std::hypot(
      pos_at_handover[0] - pos_before_handover[0],
      pos_at_handover[2] - pos_before_handover[2]);
  require(jump_dist < 0.01f, "mode switch preserves exact world position without teleporting");

  for (int i = 0; i < 40; ++i) {
    eng.step(0.05f);
  }
  const auto pos_after_wasd = eng.action_command().world_position_m;
  const float moved_wasd = std::hypot(
      pos_after_wasd[0] - pos_at_handover[0],
      pos_after_wasd[2] - pos_at_handover[2]);
  require(moved_wasd > 1.0f, "manual WASD input moves Hannah smoothly in apartment");
  require(eng.is_inside_apartment_bounds(pos_after_wasd), "manual WASD stays inside apartment bounds");

  // Clear WASD and trigger manual BrushTeethAndRinse + IntimateBidetWash.
  eng.override_with_manual_input(ManualControlInput{});
  eng.set_oral_plaque_01(0.85f);
  eng.set_perineal_state(0.64f, 3.4f);

  const float tap_before = eng.telemetry().tap_water_used_ml;
  require(eng.trigger_manual_activity(SelfCareActivityId::BrushTeethAndRinse, true),
          "manual BrushTeethAndRinse triggers cleanly");
  for (int i = 0; i < 160; ++i) {
    eng.step(1.0f);
    if (eng.action_command().active_activity == SelfCareActivityId::Idle) {
      break;
    }
  }
  require(eng.action_command().active_activity == SelfCareActivityId::Idle,
          "manual BrushTeethAndRinse completes and returns to Idle in ManualPlayerControl");
  require(eng.drives().oral_plaque_01 < 0.10f, "manual BrushTeethAndRinse drops oral_plaque_01 < 0.10");
  require(eng.drives().saliva_freshness_01 > 0.95f, "manual BrushTeethAndRinse restores saliva freshness");
  require((eng.telemetry().tap_water_used_ml - tap_before) >= 170.0f,
          "BrushTeethAndRinse consumes ~180 mL tap water");

  const float bidet_before = eng.telemetry().bidet_water_used_ml;
  require(eng.trigger_manual_activity(SelfCareActivityId::IntimateBidetWash, true),
          "manual IntimateBidetWash triggers cleanly");
  for (int i = 0; i < 100; ++i) {
    eng.step(1.0f);
    if (eng.action_command().active_activity == SelfCareActivityId::Idle) {
      break;
    }
  }
  require(eng.action_command().active_activity == SelfCareActivityId::Idle,
          "manual IntimateBidetWash completes cleanly");
  require(eng.drives().perineal_cleanliness_01 > 0.98f,
          "IntimateBidetWash raises perineal_cleanliness_01 > 0.98");
  require(eng.drives().perineal_residue_ml < 0.01f,
          "IntimateBidetWash clears perineal_residue_ml to 0.0");
  require((eng.telemetry().bidet_water_used_ml - bidet_before) >= 340.0f,
          "IntimateBidetWash applies ~350 mL warm bidet stream");
  require(eng.drives().bidet_towel_moisture_ml > 18.0f,
          "IntimateBidetWash pat-dry transfers moisture to dedicated bidet towel");
  require(all_finite(eng), "manual self-care routines produce zero NaNs");

  // Seamless handover back to AutonomousObserver without resetting hygiene state.
  const float plaque_before_return = eng.drives().oral_plaque_01;
  const float perineal_before_return = eng.drives().perineal_cleanliness_01;
  eng.set_control_mode(LifeControlMode::AutonomousObserver);
  require(eng.control_mode() == LifeControlMode::AutonomousObserver,
          "switches back to AutonomousObserver");
  require(std::fabs(eng.drives().oral_plaque_01 - plaque_before_return) < 1.0e-5f,
          "returning to autonomous preserves oral hygiene state");
  require(std::fabs(eng.drives().perineal_cleanliness_01 - perineal_before_return) < 1.0e-5f,
          "returning to autonomous preserves perineal hygiene state");

  eng.simulate_hours(0.5f, 1.0f);
  require(eng.telemetry().toilet_urinate_count >= 1u ||
              eng.action_command().active_activity != SelfCareActivityId::Idle,
          "autonomous AI resumes planning seamlessly after handover");
  require(all_finite(eng), "post-handover autonomous execution stays finite");
}

void test_metric_scale_age_clamp_and_edition_isolation() {
  using namespace bs::scene;

  // 1. Verify 1:1 metric floor plan (10.0 m x 7.5 m x 2.80 m) and every fixture coordinate.
  AutonomousLifeEngine eng{};
  const auto& fp = eng.floor_plan();
  require(std::fabs(fp.width_x_m - 10.0f) < 1.0e-4f, "apartment width == 10.0 m");
  require(std::fabs(fp.depth_z_m - 7.5f) < 1.0e-4f, "apartment depth == 7.5 m");
  require(std::fabs(fp.ceiling_height_y_m - 2.80f) < 1.0e-4f, "apartment ceiling == 2.80 m");

  const std::array<LifeFixtureId, 14> fixtures = {
      LifeFixtureId::BathroomSink,
      LifeFixtureId::WallMirror,
      LifeFixtureId::Toilet,
      LifeFixtureId::Shower,
      LifeFixtureId::TowelRack,
      LifeFixtureId::KitchenCounter,
      LifeFixtureId::DiningTable,
      LifeFixtureId::Sofa,
      LifeFixtureId::GymnasticsMat,
      LifeFixtureId::PullUpBar,
      LifeFixtureId::GymBall,
      LifeFixtureId::Bed,
      LifeFixtureId::Wardrobe,
      LifeFixtureId::LaundryHamper,
  };
  for (const LifeFixtureId f : fixtures) {
    const ApartmentNavTarget t = eng.resolve_fixture_target(f);
    require(eng.is_inside_apartment_bounds(t.stand_pos_m),
            "every apartment fixture lies strictly inside 10.0 m x 7.5 m x 2.80 m bounds");
    require(t.fixture_height_m >= 0.0f && t.fixture_height_m <= fp.ceiling_height_y_m,
            "fixture height lies within 0..2.80 m ceiling");
  }

  // 2. Verify strict [18..95] adult age clamping.
  AutonomousLifeConfig under_cfg{};
  under_cfg.genome.age_years = 9.0;
  AutonomousLifeEngine eng_young(under_cfg);
  require(std::fabs(eng_young.drives().age_years - 18.0f) < 1.0e-4f,
          "age below 18 strictly clamped to 18.0 years");
  require(std::fabs(eng_young.genome().age_years - 18.0) < 1.0e-4,
          "genome age strictly clamped to 18.0 years");

  AutonomousLifeConfig over_cfg{};
  over_cfg.genome.age_years = 142.0;
  AutonomousLifeEngine eng_elder(over_cfg);
  require(std::fabs(eng_elder.drives().age_years - 95.0f) < 1.0e-4f,
          "age above 95 strictly clamped to 95.0 years");
  eng_elder.simulate_hours(24.0f, 1.0f);
  require(all_finite(eng_elder), "95-year-old adult simulates 24h cleanly without NaNs");

  // 3. Verify edition-guarded shower clothing & FULL-only arousal/mucosal hygiene coupling.
  AutonomousLifeConfig shower_cfg{};
  shower_cfg.initial_mode = LifeControlMode::ManualPlayerControl;
  AutonomousLifeEngine eng_ed(shower_cfg);
  eng_ed.set_skin_hygiene_state(195.0f, 0.80f, 0.55f);
  require(eng_ed.trigger_manual_activity(SelfCareActivityId::TakeWarmShowerAndDry, true),
          "manual TakeWarmShowerAndDry triggers cleanly");

  bool observed_shower_clothing = false;
  for (int i = 0; i < 420; ++i) {
    eng_ed.step(1.0f);
    if (eng_ed.action_command().micro_phase == SelfCareMicroPhase::WarmShowerBodyAndHairWash) {
      observed_shower_clothing = true;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      require(eng_ed.action_command().effective_clothing_preset == bs::ClothingPreset::Unclothed,
              "FULL edition allows Unclothed during shower");
#else
      require(eng_ed.action_command().effective_clothing_preset == bs::ClothingPreset::UnderwearOnly,
              "CENSORED edition locks shower clothing to UnderwearOnly");
#endif
    }
    if (eng_ed.action_command().active_activity == SelfCareActivityId::Idle) {
      break;
    }
  }
  require(observed_shower_clothing, "observed active WarmShowerBodyAndHairWash phase");
  require(eng_ed.drives().skin_sebum_ug_cm2 < 30.0f, "shower strips sebum by ~88%");
  require(eng_ed.drives().dandruff_load_01 < 0.12f, "shower strips dandruff by ~85%");
  require(eng_ed.drives().body_sweat_residue_01 < 0.02f, "shower clears sweat residue");
  require(eng_ed.drives().worn_outfit == LifeOutfitKind::CasualHomewear,
          "dresses into clean CasualHomewear after shower");

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  eng_ed.set_autonomic_arousal_01(0.85f, 120.0f);
  eng_ed.set_mucosal_secretion_residue_ml(2.4f);
  require(eng_ed.trigger_manual_activity(SelfCareActivityId::SelfRegulateBreathAndPosture, false),
          "FULL breath-down regulation triggers cleanly");
  for (int i = 0; i < 95; ++i) {
    eng_ed.step(1.0f);
  }
  require(eng_ed.drives().arousal_01 < 0.55f,
          "FULL 4-7-8 composure breath-down dampens sustained autonomic arousal");
  require(eng_ed.trigger_manual_activity(SelfCareActivityId::IntimateBidetWash, true),
          "FULL IntimateBidetWash rinses mucosal secretion residue");
  for (int i = 0; i < 95; ++i) {
    eng_ed.step(1.0f);
    if (eng_ed.action_command().active_activity == SelfCareActivityId::Idle) {
      break;
    }
  }
  require(eng_ed.drives().mucosal_secretion_residue_ml < 0.01f,
          "FULL IntimateBidetWash clears mucosal secretion residue to 0.0");
#endif
}

}  // namespace

int main() {
  test_full_24h_autonomous_living_cycle();
  test_executive_self_control_and_continence_hold();
  test_dual_mode_handover_and_manual_self_care();
  test_metric_scale_age_clamp_and_edition_isolation();

  std::printf(
      "[PASS] autonomous_life_ai_test (%s): %d checks passed!\n",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      "FULL",
#else
      "CENSORED",
#endif
      g_checks_passed);
  return 0;
}
