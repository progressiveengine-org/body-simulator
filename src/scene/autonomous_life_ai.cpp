// SPDX-License-Identifier: AGPL-3.0-only
#include "scene/autonomous_life_ai.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bs::scene {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kSecPerMin = 60.0f;
constexpr float kSecPerHour = 3600.0f;
constexpr float kSecPerDay = 86400.0f;

[[nodiscard]] float clampf(float v, float lo, float hi) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}
[[nodiscard]] float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
[[nodiscard]] float dist_xz(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
  return std::hypot(b[0] - a[0], b[2] - a[2]);
}
[[nodiscard]] float wrap_time_of_day_s(float t) noexcept {
  if (!std::isfinite(t)) return 23400.0f;
  const float m = std::fmod(t, kSecPerDay);
  return (m < 0.0f) ? (m + kSecPerDay) : m;
}
[[nodiscard]] float smoothstep01(float e0, float e1, float x) noexcept {
  if (e1 <= e0) return (x >= e1) ? 1.0f : 0.0f;
  const float t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}
[[nodiscard]] size_t activity_index(SelfCareActivityId a) noexcept {
  const size_t idx = static_cast<size_t>(a);
  return (idx < kSelfCareActivityCount) ? idx : 0u;
}
[[nodiscard]] float evaluate_circadian_sleep_pressure(float h) noexcept {
  if (h >= 21.0f) return 0.14f + 0.80f * smoothstep01(21.0f, 23.25f, h);
  if (h < 5.0f) return 0.94f;
  if (h < 7.25f) return 0.94f - 0.84f * smoothstep01(5.0f, 7.25f, h);
  const float d = (h - 14.5f) * 0.5f;
  return 0.08f + 0.07f * std::exp(-(d * d));
}

struct AgePhysiologyFactors {
  float bladder_capacity_ml;
  float walk_speed_scale;
  float sebum_plateau_ug_cm2;
  float max_hr_bpm;
};

[[nodiscard]] AgePhysiologyFactors compute_age_factors(float age_years) noexcept {
  const float age = clampf(age_years, static_cast<float>(bs::kMinAdultAgeYears), static_cast<float>(bs::kMaxAdultAgeYears));
  const float f = (age - 18.0f) / (95.0f - 18.0f);
  return {
      490.0f - 110.0f * smoothstep01(0.35f, 1.0f, f),
      1.0f - 0.26f * smoothstep01(0.45f, 1.0f, f),
      168.0f - 82.0f * smoothstep01(0.40f, 1.0f, f),
      clampf(208.0f - 0.7f * age, 125.0f, 198.0f),
  };
}

template <size_t N>
[[nodiscard]] const char* lookup_name(const std::array<const char*, N>& tbl, size_t i) noexcept {
  return (i < N) ? tbl[i] : "Unknown";
}

}  // namespace

// ============================================================================
// String & Formatting Helpers
// ============================================================================

const char* life_control_mode_name(LifeControlMode m) noexcept {
  static constexpr std::array<const char*, 2> k{"AutonomousObserver", "ManualPlayerControl"};
  return lookup_name(k, static_cast<size_t>(m));
}
const char* life_room_name(LifeRoomId r) noexcept {
  static constexpr std::array<const char*, 5> k{"LivingStudio", "Kitchenette", "Bedroom", "Bathroom", "Hallway"};
  return lookup_name(k, static_cast<size_t>(r));
}
const char* life_fixture_name(LifeFixtureId f) noexcept {
  static constexpr std::array<const char*, 16> k{
      "None", "BathroomSink", "WallMirror", "Toilet", "Shower", "TowelRack", "KitchenCounter", "DiningTable",
      "Sofa", "GymnasticsMat", "PullUpBar", "GymBall", "Bed", "Wardrobe", "LaundryHamper", "FloorGarment"};
  return lookup_name(k, static_cast<size_t>(f));
}
const char* self_care_activity_name(SelfCareActivityId a) noexcept {
  static constexpr std::array<const char*, kSelfCareActivityCount> k{
      "Idle", "BrushTeethAndRinse", "IntimateBidetWash", "ToiletUrinate", "ToiletDefecate",
      "TakeWarmShowerAndDry", "WashFaceAndHands", "BrushAndStyleHair", "DrinkWaterGlass",
      "PrepareAndEatMeal", "GymnasticsWorkoutSession", "TidyDroppedClothes", "RestOnSofa",
      "SleepInBed", "SelfRegulateBreathAndPosture"};
  return lookup_name(k, static_cast<size_t>(a));
}
const char* micro_phase_name(SelfCareMicroPhase p) noexcept {
  static constexpr std::array<const char*, 33> k{
      "None", "NavigatingToFixture", "PickUpToothbrushAndPaste", "BrushUpperLowerQuadrants",
      "SpitMintFoam", "SipAndSwishRinseWater", "SpitRinseAndWipeLips", "LowerGarmentForHygiene",
      "ApplyWarmBidetStream", "PatDryWithBidetTowel", "AdjustGarmentAfterHygiene", "SitOnToiletSeat",
      "ValsalvaStrainAndEvacuate", "FlushToiletVortex", "UndressToHamper", "WarmShowerBodyAndHairWash",
      "TowelDryBodyAndHair", "DressCleanOutfitAtWardrobe", "LatherAndRinseHandsFace",
      "DryHandsFaceWithTowel", "DetangleAndStyleHair", "FillAndDrinkWaterGlass",
      "PrepareFoodAtKitchenette", "SitAndEatMeal", "ChangeIntoActivewear", "WarmupStretchesOnMat",
      "PullUpAndGymBallDrills", "VerticalSplitAndCooldown", "StoopAndPickUpGarment",
      "CarryGarmentToHamperOrWardrobe", "RelaxSeatedOnSofa", "NocturnalSleepCycle", "DiaphragmaticBreath478"};
  return lookup_name(k, static_cast<size_t>(p));
}
const char* continence_alert_name(ContinenceAlertLevel l) noexcept {
  static constexpr std::array<const char*, 5> k{"Calm", "FirstUrge", "StrongUrge", "UrgentHold", "CriticalOverflowRisk"};
  return lookup_name(k, static_cast<size_t>(l));
}
std::string format_time_hhmm(float time_of_day_s) {
  const int m = static_cast<int>(std::floor(wrap_time_of_day_s(time_of_day_s) / 60.0f));
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%02d:%02d", (m / 60) % 24, m % 60);
  return std::string(buf);
}

// ============================================================================
// Lifecycle, Modes & Direct Setters
// ============================================================================

AutonomousLifeEngine::AutonomousLifeEngine(const AutonomousLifeConfig& config) { reset(config); }

void AutonomousLifeEngine::reset(const AutonomousLifeConfig& config) {
  config_ = config;
  genome_ = config.genome;
  genome_.age_years = static_cast<double>(clampf(static_cast<float>(genome_.age_years),
      static_cast<float>(bs::kMinAdultAgeYears), static_cast<float>(bs::kMaxAdultAgeYears)));
  genome_.height_m = static_cast<double>(clampf(static_cast<float>(genome_.height_m), 1.35f, 2.25f));
  genome_.clothing = bs::enforce_edition_clothing(genome_.clothing);

  set_floor_plan(config.floor_plan);
  control_mode_ = config.initial_mode;

  const AgePhysiologyFactors age_fac = compute_age_factors(static_cast<float>(genome_.age_years));
  drives_ = HomeostaticDrives{};
  drives_.age_years = static_cast<float>(genome_.age_years);
  drives_.height_m = static_cast<float>(genome_.height_m);
  drives_.sex = genome_.sex;
  drives_.time_of_day_s = wrap_time_of_day_s(config.start_time_of_day_hours * kSecPerHour);
  drives_.circadian_sleep_pressure_01 = evaluate_circadian_sleep_pressure(drives_.time_of_day_s / kSecPerHour);
  drives_.fatigue_01 = clamp01(config.initial_fatigue_01);
  drives_.hydration_01 = clampf(config.initial_hydration_01, 0.20f, 1.0f);
  drives_.thirst_drive_01 = clamp01((0.82f - drives_.hydration_01) * 2.2f);
  drives_.bladder_capacity_ml = age_fac.bladder_capacity_ml;
  drives_.bladder_ml = clampf(config.initial_bladder_ml, 0.0f, 700.0f);
  drives_.rectal_stool_ml = clampf(config.initial_rectal_stool_ml, 0.0f, 320.0f);
  drives_.hunger_01 = clamp01(config.initial_hunger_01);
  drives_.oral_plaque_01 = clamp01(config.initial_oral_plaque_01);
  drives_.saliva_freshness_01 = clamp01(1.0f - drives_.oral_plaque_01 * 0.85f);
  drives_.skin_sebum_ug_cm2 = clampf(config.initial_skin_sebum_ug_cm2, 5.0f, 360.0f);
  drives_.worn_outfit = (drives_.time_of_day_s >= 21600.0f && drives_.time_of_day_s <= 27000.0f)
                            ? LifeOutfitKind::Sleepwear : LifeOutfitKind::CasualHomewear;

  self_control_ = ExecutiveSelfControlState{};
  self_control_.self_control_capacity_01 = clamp01(config.initial_self_control_01);
  self_control_.social_hygiene_enforced = (self_control_.self_control_capacity_01 > 0.30f);

  telemetry_ = SelfCareTelemetry{};
  telemetry_.min_hydration_observed_01 = drives_.hydration_01;
  telemetry_.max_oral_plaque_observed_01 = drives_.oral_plaque_01;
  telemetry_.min_oral_plaque_after_brush_01 = drives_.oral_plaque_01;
  telemetry_.max_perineal_cleanliness_observed_01 = drives_.perineal_cleanliness_01;
  telemetry_.peak_bladder_ml_observed = drives_.bladder_ml;

  active_activity_ = SelfCareActivityId::Idle;
  active_phase_ = SelfCareMicroPhase::None;
  active_fixture_ = LifeFixtureId::None;
  activity_elapsed_s_ = activity_target_duration_s_ = phase_elapsed_s_ = phase_target_duration_s_ = 0.0f;
  quick_handwash_mode_ = active_garment_lowered_ = active_evacuation_started_ = active_flush_triggered_ = false;
  active_workout_clothes_changed_ = active_shower_undressed_ = active_shower_dried_ = active_garment_picked_up_ = false;
  active_garment_index_ = -1;
  sleep_bout_elapsed_s_ = active_utility_score_ = planner_recheck_timer_s_ = 0.0f;
  pending_chain_.clear();
  activity_cooldowns_s_.fill(0.0f);

  world_pos_m_ = (drives_.time_of_day_s >= 20000.0f && drives_.time_of_day_s <= 27000.0f)
                     ? floor_plan_.bed.stand_pos_m : floor_plan_.gymnastics_mat.stand_pos_m;
  clamp_position_to_apartment(world_pos_m_);
  heading_rad_ = walk_speed_m_s_ = 0.0f;
  nav_waypoints_.clear();
  nav_waypoint_idx_ = 0u;
  nav_arrived_ = true;
  manual_input_ = ManualControlInput{};
  manual_input_active_ = toilet_access_blocked_ = false;
  next_garment_id_ = 1u;
  dropped_garments_.clear();
  activity_log_.clear();
  activity_log_.reserve(96u);
  if (config.spawn_initial_dropped_garment) drop_garment_on_floor({3.80f, 0.0f, 2.55f}, 0.72f, "WorkoutTop");
  update_executive_self_control(0.0f);
  emit_action_command_snapshot(0.0f);
}

void AutonomousLifeEngine::set_floor_plan(const ApartmentFloorPlan& plan) noexcept {
  floor_plan_ = plan;
  floor_plan_.width_x_m = clampf(floor_plan_.width_x_m, 4.0f, 30.0f);
  floor_plan_.depth_z_m = clampf(floor_plan_.depth_z_m, 4.0f, 30.0f);
  floor_plan_.ceiling_height_y_m = clampf(floor_plan_.ceiling_height_y_m, 2.2f, 5.0f);
  floor_plan_.wall_clearance_m = clampf(floor_plan_.wall_clearance_m, 0.15f, 0.60f);
  ApartmentNavTarget* targets[] = {
      &floor_plan_.bathroom_sink, &floor_plan_.wall_mirror, &floor_plan_.toilet, &floor_plan_.shower,
      &floor_plan_.towel_rack, &floor_plan_.kitchen_counter, &floor_plan_.dining_table, &floor_plan_.sofa,
      &floor_plan_.gymnastics_mat, &floor_plan_.pull_up_bar, &floor_plan_.gym_ball, &floor_plan_.bed,
      &floor_plan_.wardrobe, &floor_plan_.laundry_hamper};
  for (ApartmentNavTarget* t : targets) {
    clamp_position_to_apartment(t->stand_pos_m);
    t->fixture_height_m = clampf(t->fixture_height_m, 0.0f, floor_plan_.ceiling_height_y_m);
  }
}

void AutonomousLifeEngine::set_control_mode(LifeControlMode mode) noexcept {
  if (control_mode_ == mode) return;
  control_mode_ = mode;
  ++telemetry_.mode_switch_count;
  if (mode == LifeControlMode::ManualPlayerControl) {
    pending_chain_.clear();
    nav_waypoints_.clear();
    nav_waypoint_idx_ = 0u;
    nav_arrived_ = true;
    walk_speed_m_s_ = 0.0f;
    active_activity_ = SelfCareActivityId::Idle;
    active_phase_ = SelfCareMicroPhase::None;
    active_fixture_ = LifeFixtureId::None;
    active_garment_lowered_ = false;
  } else {
    manual_input_ = ManualControlInput{};
    manual_input_active_ = false;
    planner_recheck_timer_s_ = 0.0f;
  }
  emit_action_command_snapshot(0.0f);
}

void AutonomousLifeEngine::override_with_manual_input(const ManualControlInput& input) {
  manual_input_ = input;
  const bool has_loco = std::fabs(input.move_forward) > 0.02f ||
                        std::fabs(input.move_right) > 0.02f || std::fabs(input.turn_yaw_rad_s) > 0.02f;
  if ((has_loco || input.trigger_activity || input.cancel_activity) &&
      control_mode_ != LifeControlMode::ManualPlayerControl) {
    set_control_mode(LifeControlMode::ManualPlayerControl);
  }
  manual_input_active_ = (control_mode_ == LifeControlMode::ManualPlayerControl);
  if (control_mode_ == LifeControlMode::ManualPlayerControl) {
    if (input.cancel_activity || (has_loco && active_activity_ != SelfCareActivityId::Idle)) cancel_active_activity();
    if (input.trigger_activity && input.requested_activity != SelfCareActivityId::Idle) {
      trigger_manual_activity(input.requested_activity, input.auto_approach_fixture);
    }
  }
}

bool AutonomousLifeEngine::trigger_manual_activity(SelfCareActivityId activity, bool auto_approach) {
  if (activity == SelfCareActivityId::Idle) { cancel_active_activity(); return true; }
  if (toilet_access_blocked_ && (activity == SelfCareActivityId::ToiletUrinate ||
      activity == SelfCareActivityId::ToiletDefecate || activity == SelfCareActivityId::IntimateBidetWash)) {
    return false;
  }
  if (control_mode_ != LifeControlMode::ManualPlayerControl) set_control_mode(LifeControlMode::ManualPlayerControl);
  pending_chain_.clear();
  begin_activity(activity, "manual_trigger", false, auto_approach);
  return true;
}

void AutonomousLifeEngine::cancel_active_activity() noexcept {
  active_activity_ = SelfCareActivityId::Idle;
  active_phase_ = SelfCareMicroPhase::None;
  active_fixture_ = LifeFixtureId::None;
  activity_elapsed_s_ = activity_target_duration_s_ = phase_elapsed_s_ = phase_target_duration_s_ = 0.0f;
  active_garment_lowered_ = active_evacuation_started_ = active_flush_triggered_ = active_garment_picked_up_ = false;
  active_garment_index_ = -1;
  nav_waypoints_.clear();
  nav_waypoint_idx_ = 0u;
  nav_arrived_ = true;
  walk_speed_m_s_ = 0.0f;
  emit_action_command_snapshot(0.0f);
}

uint32_t AutonomousLifeEngine::drop_garment_on_floor(
    const std::array<float, 3>& world_pos_m, float soiled_01, std::string label) {
  DroppedGarmentRecord rec{next_garment_id_++, {world_pos_m[0], 0.0f, world_pos_m[2]},
                           LifeRoomId::LivingStudio, clamp01(soiled_01), false,
                           label.empty() ? "DroppedGarment" : std::move(label)};
  clamp_position_to_apartment(rec.world_pos_m);
  rec.room = classify_room(rec.world_pos_m);
  dropped_garments_.push_back(std::move(rec));
  return dropped_garments_.back().garment_id;
}

void AutonomousLifeEngine::set_bladder_volume_ml(float v) noexcept {
  drives_.bladder_ml = clampf(v, 0.0f, 750.0f);
  telemetry_.peak_bladder_ml_observed = std::max(telemetry_.peak_bladder_ml_observed, drives_.bladder_ml);
  update_executive_self_control(0.0f);
}
void AutonomousLifeEngine::set_rectal_stool_ml(float v) noexcept {
  drives_.rectal_stool_ml = clampf(v, 0.0f, 340.0f);
  update_executive_self_control(0.0f);
}
void AutonomousLifeEngine::set_oral_plaque_01(float p) noexcept {
  drives_.oral_plaque_01 = clamp01(p);
  drives_.saliva_freshness_01 = clamp01(1.0f - drives_.oral_plaque_01 * 0.85f);
  telemetry_.max_oral_plaque_observed_01 = std::max(telemetry_.max_oral_plaque_observed_01, drives_.oral_plaque_01);
}
void AutonomousLifeEngine::set_perineal_state(float clean, float res) noexcept {
  drives_.perineal_cleanliness_01 = clamp01(clean);
  drives_.perineal_residue_ml = clampf(res, 0.0f, 15.0f);
}
void AutonomousLifeEngine::set_skin_hygiene_state(float seb, float sweat, float dand) noexcept {
  drives_.skin_sebum_ug_cm2 = clampf(seb, 5.0f, 380.0f);
  drives_.body_sweat_residue_01 = clamp01(sweat);
  drives_.dandruff_load_01 = clamp01(dand);
}
void AutonomousLifeEngine::set_itch_impulse_01(float v) noexcept { self_control_.itch_impulse_01 = clamp01(v); }
void AutonomousLifeEngine::set_stress_01(float v) noexcept { drives_.stress_01 = clamp01(v); }
void AutonomousLifeEngine::set_fatigue_01(float v) noexcept { drives_.fatigue_01 = clamp01(v); }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
void AutonomousLifeEngine::set_autonomic_arousal_01(float a, float p) noexcept {
  drives_.arousal_01 = clamp01(a);
  drives_.sustained_arousal_plateau_s = clampf(p, 0.0f, 7200.0f);
}
void AutonomousLifeEngine::set_mucosal_secretion_residue_ml(float r) noexcept {
  drives_.mucosal_secretion_residue_ml = clampf(r, 0.0f, 10.0f);
}
#endif

LifeRoomId AutonomousLifeEngine::classify_room(const std::array<float, 3>& p) const noexcept {
  const bool twin_wing = (floor_plan_.width_x_m > 10.5f);
  if (twin_wing && p[0] >= 9.65f) {
    if (p[0] <= 10.45f && p[2] >= 2.70f && p[2] <= 4.45f) return LifeRoomId::Hallway;  // Wanddurchbruch archway
    return (p[2] < floor_plan_.north_partition_z_m) ? LifeRoomId::LivingStudio : LifeRoomId::Bedroom;
  }
  if (p[2] >= floor_plan_.north_partition_z_m) {
    return (p[0] < floor_plan_.bedroom_bathroom_split_x_m) ? LifeRoomId::Bedroom : LifeRoomId::Bathroom;
  }
  if (p[2] >= floor_plan_.north_partition_z_m - 0.55f && p[0] >= 2.0f && p[0] <= 7.2f) return LifeRoomId::Hallway;
  return (p[0] < floor_plan_.living_kitchen_split_x_m) ? LifeRoomId::LivingStudio : LifeRoomId::Kitchenette;
}

bool AutonomousLifeEngine::is_inside_apartment_bounds(const std::array<float, 3>& p) const noexcept {
  return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
         p[0] >= 0.0f && p[0] <= floor_plan_.width_x_m &&
         p[1] >= 0.0f && p[1] <= floor_plan_.ceiling_height_y_m &&
         p[2] >= 0.0f && p[2] <= floor_plan_.depth_z_m;
}

ApartmentNavTarget AutonomousLifeEngine::resolve_fixture_target(LifeFixtureId f) const noexcept {
  switch (f) {
    case LifeFixtureId::BathroomSink: return floor_plan_.bathroom_sink;
    case LifeFixtureId::WallMirror: return floor_plan_.wall_mirror;
    case LifeFixtureId::Toilet: return floor_plan_.toilet;
    case LifeFixtureId::Shower: return floor_plan_.shower;
    case LifeFixtureId::TowelRack: return floor_plan_.towel_rack;
    case LifeFixtureId::KitchenCounter: return floor_plan_.kitchen_counter;
    case LifeFixtureId::DiningTable: return floor_plan_.dining_table;
    case LifeFixtureId::Sofa: return floor_plan_.sofa;
    case LifeFixtureId::GymnasticsMat: return floor_plan_.gymnastics_mat;
    case LifeFixtureId::PullUpBar: return floor_plan_.pull_up_bar;
    case LifeFixtureId::GymBall: return floor_plan_.gym_ball;
    case LifeFixtureId::Bed: return floor_plan_.bed;
    case LifeFixtureId::Wardrobe: return floor_plan_.wardrobe;
    case LifeFixtureId::LaundryHamper: return floor_plan_.laundry_hamper;
    case LifeFixtureId::FloorGarment: {
      const int idx = (active_garment_index_ >= 0 && static_cast<size_t>(active_garment_index_) < dropped_garments_.size())
                          ? active_garment_index_ : find_nearest_uncollected_garment();
      if (idx >= 0) {
        const auto& g = dropped_garments_[static_cast<size_t>(idx)];
        return {LifeFixtureId::FloorGarment, g.room, g.world_pos_m, {0.0f, 0.0f, 1.0f}, 0.05f};
      }
      break;
    }
    case LifeFixtureId::None: break;
  }
  return {LifeFixtureId::None, classify_room(world_pos_m_), world_pos_m_, {0.0f, 0.0f, 1.0f}, 0.0f};
}

size_t AutonomousLifeEngine::pending_dropped_garment_count() const noexcept {
  size_t n = 0u;
  for (const auto& g : dropped_garments_) if (!g.collected) ++n;
  return n;
}

// ============================================================================
// Main Stepping, Homeostasis & Executive Self-Control
// ============================================================================

void AutonomousLifeEngine::step(float dt_s) {
  if (!std::isfinite(dt_s) || dt_s <= 0.0f) return;
  for (float rem = std::min(dt_s, 3600.0f); rem > 1.0e-5f;) {
    const float sub = std::min(rem, 2.0f);
    step_single(sub);
    rem -= sub;
  }
}

void AutonomousLifeEngine::simulate_hours(float hours, float dt_step_s) {
  if (!std::isfinite(hours) || hours <= 0.0f) return;
  const float step_dt = clampf(dt_step_s, 1.0f / 120.0f, 2.0f);
  for (double rem = static_cast<double>(hours) * static_cast<double>(kSecPerHour); rem > 1.0e-6;) {
    const float dt = static_cast<float>(std::min(rem, static_cast<double>(step_dt)));
    step_single(dt);
    rem -= static_cast<double>(dt);
  }
}

void AutonomousLifeEngine::step_single(float dt_s) {
  telemetry_.total_sim_time_s += static_cast<double>(dt_s);
  for (float& cd : activity_cooldowns_s_) if (cd > 0.0f) cd = std::max(0.0f, cd - dt_s);
  update_circadian_and_homeostasis(dt_s);

  if (control_mode_ == LifeControlMode::AutonomousObserver) {
    planner_recheck_timer_s_ -= dt_s;
    if (active_activity_ == SelfCareActivityId::Idle || planner_recheck_timer_s_ <= 0.0f) {
      evaluate_autonomous_planner();
      planner_recheck_timer_s_ = 2.0f;
    }
    if (active_activity_ != SelfCareActivityId::Idle) step_active_activity(dt_s);
    else walk_speed_m_s_ = 0.0f;
  } else {
    if (active_activity_ != SelfCareActivityId::Idle) step_active_activity(dt_s);
    else update_manual_locomotion(dt_s);
  }
  update_executive_self_control(dt_s);
  emit_action_command_snapshot(dt_s);
}

void AutonomousLifeEngine::update_circadian_and_homeostasis(float dt_s) noexcept {
  const float dt_min = dt_s / kSecPerMin;
  const float dt_hr = dt_s / kSecPerHour;
  const AgePhysiologyFactors age_fac = compute_age_factors(drives_.age_years);

  drives_.time_of_day_s += dt_s;
  if (drives_.time_of_day_s >= kSecPerDay) { drives_.time_of_day_s -= kSecPerDay; ++drives_.day_index; }
  const float hr = drives_.time_of_day_s / kSecPerHour;
  drives_.circadian_sleep_pressure_01 = evaluate_circadian_sleep_pressure(hr);

  const bool sleeping = (active_activity_ == SelfCareActivityId::SleepInBed && active_phase_ == SelfCareMicroPhase::NocturnalSleepCycle);
  const bool resting = (active_activity_ == SelfCareActivityId::RestOnSofa && active_phase_ == SelfCareMicroPhase::RelaxSeatedOnSofa);
  const bool exercising = (active_activity_ == SelfCareActivityId::GymnasticsWorkoutSession &&
      (active_phase_ == SelfCareMicroPhase::WarmupStretchesOnMat || active_phase_ == SelfCareMicroPhase::PullUpAndGymBallDrills ||
       active_phase_ == SelfCareMicroPhase::VerticalSplitAndCooldown));
  const bool breathing = (active_activity_ == SelfCareActivityId::SelfRegulateBreathAndPosture &&
                          active_phase_ == SelfCareMicroPhase::DiaphragmaticBreath478);

  float tgt_hr = 65.0f, tgt_temp = 36.85f, tgt_vagal = 0.74f, sweat_ml_min = 0.36f;
  if (sleeping) {
    tgt_hr = 56.0f + 3.0f * std::sin(sleep_bout_elapsed_s_ * (kTwoPi / 5400.0f));
    tgt_temp = 36.45f; tgt_vagal = 0.90f; sweat_ml_min = 0.20f;
    drives_.fatigue_01 = clamp01(drives_.fatigue_01 - 0.098f * dt_hr);
    drives_.stress_01 = clamp01(drives_.stress_01 - 0.18f * dt_hr);
    telemetry_.total_sleep_hours += dt_hr;
  } else if (exercising) {
    const bool peak = (active_phase_ == SelfCareMicroPhase::PullUpAndGymBallDrills);
    tgt_hr = std::min(age_fac.max_hr_bpm * 0.78f, peak ? 148.0f : 118.0f);
    tgt_temp = peak ? 37.75f : 37.35f; tgt_vagal = 0.26f; sweat_ml_min = peak ? 14.5f : 7.5f;
    drives_.fatigue_01 = clamp01(drives_.fatigue_01 + 0.34f * dt_hr);
    drives_.body_sweat_residue_01 = clamp01(drives_.body_sweat_residue_01 + 2.85f * dt_hr);
    drives_.outfit_soiled_01 = clamp01(drives_.outfit_soiled_01 + 2.40f * dt_hr);
    drives_.perineal_residue_ml = clampf(drives_.perineal_residue_ml + 0.85f * dt_hr, 0.0f, 12.0f);
    drives_.perineal_cleanliness_01 = clamp01(drives_.perineal_cleanliness_01 - 0.32f * dt_hr);
  } else if (resting) {
    tgt_hr = 61.0f; tgt_temp = 36.80f; tgt_vagal = 0.84f; sweat_ml_min = 0.28f;
    drives_.fatigue_01 = clamp01(drives_.fatigue_01 + 0.038f * dt_hr);
    drives_.stress_01 = clamp01(drives_.stress_01 - 0.14f * dt_hr);
  } else if (breathing) {
    tgt_hr = 59.0f; tgt_temp = 36.82f; tgt_vagal = 0.94f; sweat_ml_min = 0.25f;
    drives_.stress_01 = clamp01(drives_.stress_01 - 18.0f * dt_hr);
  } else {
    const float wf = clamp01(walk_speed_m_s_ / 1.4f);
    tgt_hr = 65.0f + 16.0f * wf + 18.0f * drives_.stress_01;
    tgt_temp = 36.88f + 0.15f * wf;
    tgt_vagal = clamp01(0.74f - 0.35f * drives_.stress_01);
    sweat_ml_min = 0.38f + 0.35f * wf;
    drives_.fatigue_01 = clamp01(drives_.fatigue_01 + 0.045f * dt_hr);
  }

  const float a_hr = 1.0f - std::exp(-dt_s / 18.0f);
  drives_.heart_rate_bpm += (tgt_hr - drives_.heart_rate_bpm) * a_hr;
  drives_.core_temp_c += (tgt_temp - drives_.core_temp_c) * (1.0f - std::exp(-dt_s / 120.0f));
  drives_.vagal_tone_01 += (tgt_vagal - drives_.vagal_tone_01) * a_hr;

  if (drives_.stomach_water_ml > 0.0f) {
    const float abs_ml = std::min(drives_.stomach_water_ml, 16.0f * dt_min);
    drives_.stomach_water_ml = std::max(0.0f, drives_.stomach_water_ml - abs_ml);
    drives_.hydration_01 = clamp01(drives_.hydration_01 + abs_ml / 1950.0f);
  }

  float u_rate = (0.48f + 0.92f * smoothstep01(0.35f, 0.90f, drives_.hydration_01)) *
                 (sleeping ? 0.52f : (exercising ? 0.65f : 1.0f));
  drives_.urine_production_ml_min = u_rate;
  drives_.urine_osmolarity_mosm_kg = clampf(1080.0f - 780.0f * drives_.hydration_01, 120.0f, 1150.0f);
  drives_.bladder_ml = clampf(drives_.bladder_ml + u_rate * dt_min, 0.0f, 750.0f);
  telemetry_.peak_bladder_ml_observed = std::max(telemetry_.peak_bladder_ml_observed, drives_.bladder_ml);
  drives_.hydration_01 = clampf(drives_.hydration_01 - (u_rate + sweat_ml_min) * dt_min / 2100.0f, 0.10f, 1.0f);
  drives_.thirst_drive_01 = clamp01((0.82f - drives_.hydration_01) * 2.4f);
  telemetry_.min_hydration_observed_01 = std::min(telemetry_.min_hydration_observed_01, drives_.hydration_01);

  drives_.time_since_meal_min += dt_min;
  drives_.hunger_01 = clamp01(drives_.hunger_01 + (sleeping ? 0.032f : (exercising ? 0.24f : 0.115f)) * dt_hr);
  if (drives_.stomach_food_g > 0.0f) {
    const float emp = std::min(drives_.stomach_food_g, 2.8f * dt_min);
    drives_.stomach_food_g = std::max(0.0f, drives_.stomach_food_g - emp);
    drives_.colonic_chyme_ml = clampf(drives_.colonic_chyme_ml + emp * 0.28f, 0.0f, 450.0f);
  }
  const float stool_in = std::min(drives_.colonic_chyme_ml,
      8.5f * ((drives_.time_since_meal_min < 65.0f && !sleeping) ? 2.4f : (sleeping ? 0.35f : 1.0f)) * dt_hr);
  drives_.colonic_chyme_ml = std::max(0.0f, drives_.colonic_chyme_ml - stool_in);
  drives_.rectal_stool_ml = clampf(drives_.rectal_stool_ml + stool_in, 0.0f, 340.0f);
  drives_.bladder_urge_01 = smoothstep01(170.0f, drives_.bladder_capacity_ml, drives_.bladder_ml);
  drives_.bowel_urge_01 = smoothstep01(90.0f, drives_.rectal_capacity_ml, drives_.rectal_stool_ml);

  drives_.oral_plaque_01 = clamp01(drives_.oral_plaque_01 + (sleeping ? 0.044f : 0.028f) * dt_hr);
  drives_.saliva_freshness_01 = clamp01(drives_.saliva_freshness_01 - (sleeping ? 0.055f : 0.045f) * dt_hr);
  drives_.saliva_flow_ml_min = clampf((sleeping ? 0.16f : 0.42f) * (0.45f + 0.65f * drives_.hydration_01), 0.10f, 3.50f);
  telemetry_.max_oral_plaque_observed_01 = std::max(telemetry_.max_oral_plaque_observed_01, drives_.oral_plaque_01);

  const float seb_def = std::max(0.0f, age_fac.sebum_plateau_ug_cm2 - drives_.skin_sebum_ug_cm2);
  drives_.skin_sebum_ug_cm2 = clampf(drives_.skin_sebum_ug_cm2 + seb_def * (1.0f - std::exp(-dt_hr / (exercising ? 2.5f : 7.0f))), 5.0f, 380.0f);
  drives_.dandruff_load_01 = clamp01(drives_.dandruff_load_01 + (sleeping ? 0.008f : 0.014f) * dt_hr);
  drives_.body_sweat_residue_01 = clamp01(drives_.body_sweat_residue_01 + (sleeping ? 0.006f : 0.012f) * dt_hr);
  drives_.hair_untidiness_01 = clamp01(drives_.hair_untidiness_01 + (sleeping ? 0.075f : 0.010f) * dt_hr);
  drives_.outfit_soiled_01 = clamp01(drives_.outfit_soiled_01 + (sleeping ? 0.006f : 0.012f) * dt_hr);
  drives_.perineal_residue_ml = clampf(drives_.perineal_residue_ml + (sleeping ? 0.03f : 0.06f) * dt_hr, 0.0f, 12.0f);
  drives_.perineal_cleanliness_01 = clamp01(drives_.perineal_cleanliness_01 - 0.008f * dt_hr);

  if (active_phase_ != SelfCareMicroPhase::WarmShowerBodyAndHairWash) {
    drives_.skin_wetness_01 = clamp01(drives_.skin_wetness_01 - 0.004f * dt_s);
    drives_.hair_wetness_01 = clamp01(drives_.hair_wetness_01 - 0.0012f * dt_s);
  }
  if (!drives_.worked_out_today && !sleeping && hr >= 8.5f && hr <= 19.0f) {
    drives_.exercise_need_01 = clamp01(drives_.exercise_need_01 + 0.14f * dt_hr);
  }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (drives_.arousal_01 > 0.05f) {
    drives_.sustained_arousal_plateau_s = clampf(drives_.sustained_arousal_plateau_s + dt_s, 0.0f, 7200.0f);
    drives_.mucosal_secretion_residue_ml = clampf(drives_.mucosal_secretion_residue_ml + 0.004f * drives_.arousal_01 * dt_s, 0.0f, 8.0f);
    drives_.arousal_01 = clamp01(drives_.arousal_01 - 0.0008f * dt_s);
  } else {
    drives_.sustained_arousal_plateau_s = std::max(0.0f, drives_.sustained_arousal_plateau_s - dt_s);
  }
#endif
}

void AutonomousLifeEngine::update_executive_self_control(float dt_s) noexcept {
  const float dt_min = dt_s / kSecPerMin;
  const float dt_hr = dt_s / kSecPerHour;
  const bool void_u = (active_phase_ == SelfCareMicroPhase::ValsalvaStrainAndEvacuate &&
                       (active_activity_ == SelfCareActivityId::ToiletUrinate ||
                        (active_activity_ == SelfCareActivityId::ToiletDefecate && drives_.bladder_ml > 110.0f)));
  const bool evac_b = (active_phase_ == SelfCareMicroPhase::ValsalvaStrainAndEvacuate &&
                       active_activity_ == SelfCareActivityId::ToiletDefecate);

  const bool hold_u = !void_u && (drives_.bladder_ml >= 245.0f || manual_input_.manual_hold_continence);
  const bool hold_b = !evac_b && (drives_.rectal_stool_ml >= 150.0f || manual_input_.manual_hold_continence);
  self_control_.voluntary_bladder_hold = hold_u;
  self_control_.voluntary_bowel_hold = hold_b;
  self_control_.bladder_sphincter_effort_01 = hold_u ? smoothstep01(230.0f, 540.0f, drives_.bladder_ml) : 0.0f;
  self_control_.bowel_sphincter_effort_01 = hold_b ? smoothstep01(145.0f, 265.0f, drives_.rectal_stool_ml) : 0.0f;

  ContinenceAlertLevel alert = ContinenceAlertLevel::Calm;
  if (drives_.bladder_ml >= 600.0f || drives_.rectal_stool_ml >= 285.0f) alert = ContinenceAlertLevel::CriticalOverflowRisk;
  else if (drives_.bladder_ml >= 480.0f || drives_.rectal_stool_ml >= 235.0f) alert = ContinenceAlertLevel::UrgentHold;
  else if (drives_.bladder_ml >= 360.0f || drives_.rectal_stool_ml >= 185.0f) alert = ContinenceAlertLevel::StrongUrge;
  else if (drives_.bladder_ml >= 250.0f || drives_.rectal_stool_ml >= 150.0f) alert = ContinenceAlertLevel::FirstUrge;
  self_control_.continence_alert = alert;
  self_control_.bladder_overflow_warning = (drives_.bladder_ml >= 575.0f && !void_u);
  self_control_.bowel_urgency_warning = (drives_.rectal_stool_ml >= 245.0f && !evac_b);
  self_control_.urgency_posture_fidget_01 = std::max(
      hold_u ? smoothstep01(445.0f, 610.0f, drives_.bladder_ml) : 0.0f,
      hold_b ? smoothstep01(210.0f, 285.0f, drives_.rectal_stool_ml) : 0.0f);

  const bool sleeping = (active_activity_ == SelfCareActivityId::SleepInBed && active_phase_ == SelfCareMicroPhase::NocturnalSleepCycle);
  const bool breathing = (active_activity_ == SelfCareActivityId::SelfRegulateBreathAndPosture &&
                          active_phase_ == SelfCareMicroPhase::DiaphragmaticBreath478);

  float delta = 0.0f;
  if (sleeping) delta += 0.16f * dt_hr;
  else if (breathing) delta += 0.15f * dt_min;
  else if (drives_.stress_01 < 0.25f && drives_.fatigue_01 < 0.55f && alert <= ContinenceAlertLevel::FirstUrge) delta += 0.045f * dt_hr;

  if (drives_.fatigue_01 > 0.65f && !sleeping) delta -= 0.055f * (drives_.fatigue_01 - 0.65f) * dt_hr;
  if (drives_.stress_01 > 0.35f) delta -= 0.06f * drives_.stress_01 * dt_hr;
  if (hold_u && drives_.bladder_ml > 450.0f) {
    const float ext = smoothstep01(450.0f, 620.0f, drives_.bladder_ml);
    delta -= (0.04f + 0.18f * ext) * dt_min;
    drives_.stress_01 = clamp01(drives_.stress_01 + 0.06f * ext * dt_min);
  }
  if (hold_b && drives_.rectal_stool_ml > 220.0f) delta -= (0.03f + 0.12f * smoothstep01(220.0f, 290.0f, drives_.rectal_stool_ml)) * dt_min;

  if (self_control_.itch_impulse_01 > 0.20f && self_control_.self_control_capacity_01 > 0.25f) {
    if (!self_control_.scratch_inhibited) ++telemetry_.scratch_impulses_resisted;
    self_control_.scratch_inhibited = true;
    delta -= 0.012f * self_control_.itch_impulse_01 * dt_min;
    self_control_.itch_impulse_01 = clamp01(self_control_.itch_impulse_01 - 0.08f * dt_min);
  } else {
    self_control_.scratch_inhibited = false;
  }

  self_control_.calm_breathing_engaged = breathing || (drives_.stress_01 > 0.40f && self_control_.self_control_capacity_01 > 0.25f);
  if (self_control_.calm_breathing_engaged && !breathing) drives_.stress_01 = clamp01(drives_.stress_01 - 0.04f * dt_min);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const bool want_bd = breathing || manual_input_.manual_arousal_breathdown ||
      (drives_.arousal_01 > 0.55f && self_control_.self_control_capacity_01 > 0.35f &&
       control_mode_ == LifeControlMode::AutonomousObserver);
  self_control_.voluntary_arousal_breathdown_active = want_bd && (drives_.arousal_01 > 0.05f);
  if (self_control_.voluntary_arousal_breathdown_active) {
    self_control_.arousal_composure_inhibition_01 = clamp01(0.45f + 0.55f * self_control_.self_control_capacity_01);
    drives_.arousal_01 = clamp01(drives_.arousal_01 - (breathing ? 0.0085f : 0.0030f) * self_control_.arousal_composure_inhibition_01 * dt_s);
    delta -= 0.015f * drives_.arousal_01 * dt_min;
  } else {
    self_control_.arousal_composure_inhibition_01 = 0.0f;
  }
#endif

  self_control_.self_control_capacity_01 = clamp01(self_control_.self_control_capacity_01 + delta);
  self_control_.social_hygiene_enforced = (self_control_.self_control_capacity_01 > 0.30f);

  if (hold_u && dt_s > 0.0f &&
      (drives_.bladder_ml >= 605.0f || (drives_.bladder_ml >= 565.0f && self_control_.self_control_capacity_01 < 0.08f))) {
    const float leaked = std::min(drives_.bladder_ml, clampf(0.18f + 0.012f * std::max(0.0f, drives_.bladder_ml - 595.0f), 0.15f, 3.5f) * dt_s);
    drives_.bladder_ml -= leaked;
    telemetry_.involuntary_leaked_urine_ml += leaked;
    drives_.perineal_residue_ml = clampf(drives_.perineal_residue_ml + leaked, 0.0f, 12.0f);
    drives_.perineal_cleanliness_01 = clamp01(drives_.perineal_cleanliness_01 - 0.04f * leaked);
  }
}

// ============================================================================
// Utility-Based Autonomous Planner with Hysteresis
// ============================================================================

float AutonomousLifeEngine::activity_cooldown_remaining_s(SelfCareActivityId a) const noexcept {
  return activity_cooldowns_s_[activity_index(a)];
}

int AutonomousLifeEngine::find_nearest_uncollected_garment() const noexcept {
  int best = -1;
  float best_d = 1.0e9f;
  for (size_t i = 0u; i < dropped_garments_.size(); ++i) {
    if (dropped_garments_[i].collected) continue;
    const float d = dist_xz(world_pos_m_, dropped_garments_[i].world_pos_m);
    if (d < best_d) { best_d = d; best = static_cast<int>(i); }
  }
  return best;
}

float AutonomousLifeEngine::score_activity_utility(SelfCareActivityId act, const char*& reason) const noexcept {
  reason = "";
  const float hr = drives_.time_of_day_s / kSecPerHour;
  const bool sleeping = (active_activity_ == SelfCareActivityId::SleepInBed && active_phase_ == SelfCareMicroPhase::NocturnalSleepCycle);
  const bool evening = (hr >= 21.0f || hr < 2.0f);
  const bool morning = (hr >= 5.0f && hr <= 10.5f);
  const LifeRoomId cur_room = classify_room(world_pos_m_);
  auto room_coherence = [&](LifeRoomId target_room) noexcept {
    return (cur_room == target_room) ? 0.032f : 0.0f;
  };

  switch (act) {
    case SelfCareActivityId::ToiletUrinate: {
      if (toilet_access_blocked_) return 0.0f;
      const float thr = sleeping ? 420.0f : (evening ? 185.0f : (morning ? 245.0f : 310.0f));
      if (drives_.bladder_ml < thr) return 0.0f;
      reason = (drives_.bladder_ml >= 375.0f) ? "urgent_bladder_pressure"
                                              : (evening ? "prebed_bladder_clearance" : "bladder_urge");
      const float morning_boost = (morning && drives_.bladder_ml >= 260.0f) ? 0.12f : 0.0f;
      return 0.78f + morning_boost + 0.65f * smoothstep01(thr, 480.0f, drives_.bladder_ml);
    }
    case SelfCareActivityId::ToiletDefecate: {
      if (toilet_access_blocked_) return 0.0f;
      const float thr = sleeping ? 245.0f : 172.0f;
      if (drives_.rectal_stool_ml < thr) return 0.0f;
      reason = "bowel_evacuation_urge";
      const float dual_void_bonus = (drives_.bladder_ml >= 245.0f) ? 0.16f : 0.0f;
      return 0.88f + dual_void_bonus + 0.56f * smoothstep01(thr, 240.0f, drives_.rectal_stool_ml);
    }
    case SelfCareActivityId::BrushTeethAndRinse:
      if (sleeping || activity_cooldown_remaining_s(act) > 0.0f) return 0.0f;
      if (morning && !drives_.brushed_teeth_morning && drives_.oral_plaque_01 >= 0.35f) {
        reason = "morning_oral_hygiene"; return 0.86f + room_coherence(LifeRoomId::Bathroom);
      }
      if (hr >= 20.5f && hr <= 23.85f && !drives_.brushed_teeth_evening && drives_.oral_plaque_01 >= 0.14f) {
        reason = "evening_prebed_oral_hygiene"; return 0.94f + room_coherence(LifeRoomId::Bathroom);
      }
      if (drives_.oral_plaque_01 >= 0.78f) { reason = "high_oral_plaque_biofilm"; return 0.80f; }
      return 0.0f;
    case SelfCareActivityId::IntimateBidetWash: {
      bool need_bidet = (drives_.perineal_cleanliness_01 < 0.74f || drives_.perineal_residue_ml >= 2.2f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      if (drives_.mucosal_secretion_residue_ml >= 1.2f) need_bidet = true;
#endif
      if (!sleeping && !toilet_access_blocked_ && activity_cooldown_remaining_s(act) <= 0.0f && need_bidet) {
        reason = "perineal_hygiene_refresh"; return 0.78f + room_coherence(LifeRoomId::Bathroom);
      }
      return 0.0f;
    }
    case SelfCareActivityId::DrinkWaterGlass:
      if (!sleeping && !(activity_cooldown_remaining_s(act) > 0.0f && drives_.hydration_01 > 0.60f) && drives_.hydration_01 < 0.74f) {
        const float deficit_u = 1.0f - smoothstep01(0.54f, 0.74f, drives_.hydration_01);
        reason = (drives_.hydration_01 < 0.62f) ? "strong_thirst_rehydration" : "routine_hydration";
        return 0.68f + 0.38f * deficit_u + room_coherence(LifeRoomId::Kitchenette);
      }
      return 0.0f;
    case SelfCareActivityId::TakeWarmShowerAndDry:
      if (sleeping) return 0.0f;
      if (drives_.body_sweat_residue_01 >= 0.48f) { reason = "post_workout_sweat_and_sebum_wash"; return 0.88f; }
      if (activity_cooldown_remaining_s(act) <= 0.0f && hr >= 7.0f && hr <= 21.5f &&
          (drives_.skin_sebum_ug_cm2 >= 158.0f || drives_.dandruff_load_01 >= 0.42f)) {
        reason = "daily_sebum_and_scalp_hygiene"; return 0.74f + room_coherence(LifeRoomId::Bathroom);
      }
      return 0.0f;
    case SelfCareActivityId::WashFaceAndHands:
      if (sleeping) return 0.0f;
      if (drives_.hands_need_wash && self_control_.social_hygiene_enforced) { reason = "mandatory_hand_hygiene"; return 0.96f; }
      if (activity_cooldown_remaining_s(act) <= 0.0f && (drives_.hand_residue_01 > 0.30f || drives_.skin_sebum_ug_cm2 >= 152.0f)) {
        reason = "facial_sebum_and_hand_cleanse"; return 0.62f + room_coherence(LifeRoomId::Bathroom);
      }
      return 0.0f;
    case SelfCareActivityId::BrushAndStyleHair:
      if (!sleeping && activity_cooldown_remaining_s(act) <= 0.0f && drives_.hair_untidiness_01 >= 0.48f && hr >= 6.5f && hr <= 21.0f) {
        reason = "detangle_and_style_hair"; return 0.68f + room_coherence(LifeRoomId::Bathroom);
      }
      return 0.0f;
    case SelfCareActivityId::PrepareAndEatMeal:
      if (!sleeping && activity_cooldown_remaining_s(act) <= 0.0f && drives_.hunger_01 >= 0.50f && hr >= 6.75f && hr <= 20.8f) {
        reason = "homeostatic_meal_hunger";
        return 0.70f + 0.24f * smoothstep01(0.50f, 0.88f, drives_.hunger_01) + room_coherence(LifeRoomId::Kitchenette);
      }
      return 0.0f;
    case SelfCareActivityId::GymnasticsWorkoutSession:
      if (!sleeping && !drives_.worked_out_today && hr >= 10.0f && hr <= 18.0f && drives_.fatigue_01 < 0.58f &&
          drives_.hunger_01 < 0.68f && drives_.time_since_meal_min >= 45.0f && drives_.hydration_01 >= 0.62f) {
        reason = "scheduled_daily_gymnastics_workout"; return 0.72f;
      }
      return 0.0f;
    case SelfCareActivityId::TidyDroppedClothes:
      if (!sleeping && find_nearest_uncollected_garment() >= 0 && hr >= 6.5f && hr <= 22.0f) {
        reason = "garment_noticed_on_floor"; return 0.69f;
      }
      return 0.0f;
    case SelfCareActivityId::SelfRegulateBreathAndPosture: {
      bool need_breath = (drives_.stress_01 >= 0.45f || self_control_.self_control_capacity_01 <= 0.62f);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      if (drives_.arousal_01 >= 0.62f && self_control_.self_control_capacity_01 > 0.35f) {
        need_breath = true;
        reason = "autonomic_arousal_composure_regulation";
      }
#endif
      if (!sleeping && activity_cooldown_remaining_s(act) <= 0.0f && need_breath) {
        if (reason[0] == '\0') reason = "executive_stress_and_breath_regulation";
        return 0.75f;
      }
      return 0.0f;
    }
    case SelfCareActivityId::SleepInBed:
      if (sleeping) {
        if ((sleep_bout_elapsed_s_ >= 7.3f * kSecPerHour && drives_.fatigue_01 <= 0.09f) ||
            sleep_bout_elapsed_s_ >= 7.9f * kSecPerHour) return 0.0f;
        reason = "continuing_nocturnal_sleep"; return 0.94f;
      }
      if ((hr >= 22.25f || hr < 4.5f) && (drives_.fatigue_01 >= 0.48f || drives_.circadian_sleep_pressure_01 >= 0.62f)) {
        reason = "circadian_nocturnal_sleep_onset"; return 0.86f + 0.07f * drives_.fatigue_01;
      }
      if (drives_.fatigue_01 >= 0.88f) { reason = "severe_fatigue_sleep_recovery"; return 0.90f; }
      return 0.0f;
    case SelfCareActivityId::RestOnSofa:
      if (sleeping) return 0.0f;
      reason = "relaxed_daytime_leisure_rest";
      return 0.28f + 0.18f * drives_.fatigue_01;
    case SelfCareActivityId::Idle: break;
  }
  return 0.0f;
}

bool AutonomousLifeEngine::can_preempt_current_activity(SelfCareActivityId cand, float cand_u) const noexcept {
  if (active_activity_ == SelfCareActivityId::Idle) return true;
  if (cand == active_activity_) return false;
  if (active_activity_ == SelfCareActivityId::SleepInBed) {
    return (cand == SelfCareActivityId::ToiletUrinate && drives_.bladder_ml >= 420.0f) ||
           (cand == SelfCareActivityId::ToiletDefecate && drives_.rectal_stool_ml >= 245.0f);
  }
  if (active_activity_ == SelfCareActivityId::RestOnSofa) {
    return cand_u > (active_utility_score_ + ((activity_elapsed_s_ < 180.0f) ? 0.24f : 0.12f));
  }
  if (active_activity_ == SelfCareActivityId::GymnasticsWorkoutSession ||
      active_activity_ == SelfCareActivityId::PrepareAndEatMeal) {
    const bool urg = (cand == SelfCareActivityId::ToiletUrinate && drives_.bladder_ml >= 365.0f) ||
                     (cand == SelfCareActivityId::ToiletDefecate && drives_.rectal_stool_ml >= 200.0f);
    return urg && (cand_u > active_utility_score_ + 0.18f);
  }
  return false;
}

void AutonomousLifeEngine::evaluate_autonomous_planner() {
  if (active_activity_ == SelfCareActivityId::Idle && !pending_chain_.empty()) {
    PendingChainEntry next = std::move(pending_chain_.front());
    pending_chain_.erase(pending_chain_.begin());
    begin_activity(next.activity, next.reason, next.quick_post_toilet_handwash, true);
    return;
  }
  if (active_activity_ != SelfCareActivityId::Idle) {
    const char* ar = "";
    active_utility_score_ = score_activity_utility(active_activity_, ar);
    if (active_activity_ == SelfCareActivityId::SleepInBed && active_utility_score_ <= 0.01f) finish_current_activity();
  }
  SelfCareActivityId best_act = SelfCareActivityId::Idle;
  float best_u = 0.0f;
  const char* best_reason = "";
  for (size_t i = 1u; i < kSelfCareActivityCount; ++i) {
    const auto cand = static_cast<SelfCareActivityId>(i);
    const char* r = "";
    const float u = score_activity_utility(cand, r);
    if (u > best_u) { best_u = u; best_act = cand; best_reason = r; }
  }
  if (best_act != SelfCareActivityId::Idle && can_preempt_current_activity(best_act, best_u)) {
    active_utility_score_ = best_u;
    begin_activity(best_act, best_reason, false, true);
  }
}

// ============================================================================
// Multi-Phase Self-Care Execution Engine
// ============================================================================

void AutonomousLifeEngine::enter_phase(SelfCareMicroPhase p, float dur_s) noexcept {
  active_phase_ = p;
  phase_elapsed_s_ = 0.0f;
  phase_target_duration_s_ = dur_s;
}

void AutonomousLifeEngine::navigate_to_fixture(LifeFixtureId fixture) {
  active_fixture_ = fixture;
  build_route_to_point(resolve_fixture_target(fixture).stand_pos_m);
  enter_phase(SelfCareMicroPhase::NavigatingToFixture, 1.0f);
}

void AutonomousLifeEngine::enter_arrival_phase() noexcept {
  switch (active_activity_) {
    case SelfCareActivityId::BrushTeethAndRinse: enter_phase(SelfCareMicroPhase::PickUpToothbrushAndPaste, 10.0f); break;
    case SelfCareActivityId::IntimateBidetWash:
      enter_phase(active_garment_lowered_ ? SelfCareMicroPhase::ApplyWarmBidetStream : SelfCareMicroPhase::LowerGarmentForHygiene,
                  active_garment_lowered_ ? 38.0f : 4.0f);
      break;
    case SelfCareActivityId::ToiletUrinate:
    case SelfCareActivityId::ToiletDefecate: enter_phase(SelfCareMicroPhase::LowerGarmentForHygiene, 3.0f); break;
    case SelfCareActivityId::TakeWarmShowerAndDry:
      if (!active_shower_undressed_) enter_phase(SelfCareMicroPhase::UndressToHamper, 20.0f);
      else if (active_fixture_ == LifeFixtureId::Shower) enter_phase(SelfCareMicroPhase::WarmShowerBodyAndHairWash, 230.0f);
      else if (active_fixture_ == LifeFixtureId::TowelRack) enter_phase(SelfCareMicroPhase::TowelDryBodyAndHair, 65.0f);
      else enter_phase(SelfCareMicroPhase::DressCleanOutfitAtWardrobe, 45.0f);
      break;
    case SelfCareActivityId::WashFaceAndHands: enter_phase(SelfCareMicroPhase::LatherAndRinseHandsFace, quick_handwash_mode_ ? 15.0f : 24.0f); break;
    case SelfCareActivityId::BrushAndStyleHair: enter_phase(SelfCareMicroPhase::DetangleAndStyleHair, 40.0f); break;
    case SelfCareActivityId::DrinkWaterGlass: enter_phase(SelfCareMicroPhase::FillAndDrinkWaterGlass, 20.0f); break;
    case SelfCareActivityId::PrepareAndEatMeal:
      enter_phase(active_fixture_ == LifeFixtureId::KitchenCounter ? SelfCareMicroPhase::PrepareFoodAtKitchenette : SelfCareMicroPhase::SitAndEatMeal,
                  active_fixture_ == LifeFixtureId::KitchenCounter ? 210.0f : 390.0f);
      break;
    case SelfCareActivityId::GymnasticsWorkoutSession:
      if (!active_workout_clothes_changed_) enter_phase(SelfCareMicroPhase::ChangeIntoActivewear, 35.0f);
      else if (active_fixture_ == LifeFixtureId::GymnasticsMat && activity_elapsed_s_ < 280.0f) enter_phase(SelfCareMicroPhase::WarmupStretchesOnMat, 210.0f);
      else if (active_fixture_ == LifeFixtureId::PullUpBar) enter_phase(SelfCareMicroPhase::PullUpAndGymBallDrills, 220.0f);
      else if (active_fixture_ == LifeFixtureId::GymBall) enter_phase(SelfCareMicroPhase::PullUpAndGymBallDrills, 195.0f);
      else enter_phase(SelfCareMicroPhase::VerticalSplitAndCooldown, 240.0f);
      break;
    case SelfCareActivityId::TidyDroppedClothes:
      enter_phase(active_garment_picked_up_ ? SelfCareMicroPhase::CarryGarmentToHamperOrWardrobe : SelfCareMicroPhase::StoopAndPickUpGarment,
                  active_garment_picked_up_ ? 6.0f : 8.0f);
      break;
    case SelfCareActivityId::RestOnSofa: enter_phase(SelfCareMicroPhase::RelaxSeatedOnSofa, 1200.0f); break;
    case SelfCareActivityId::SleepInBed:
      drives_.worn_outfit = LifeOutfitKind::Sleepwear;
      drives_.hair_style = HairStylingState::Loose;
      enter_phase(SelfCareMicroPhase::NocturnalSleepCycle, 7.5f * kSecPerHour);
      break;
    case SelfCareActivityId::SelfRegulateBreathAndPosture: enter_phase(SelfCareMicroPhase::DiaphragmaticBreath478, 90.0f); break;
    case SelfCareActivityId::Idle: enter_phase(SelfCareMicroPhase::None, 0.0f); break;
  }
}

void AutonomousLifeEngine::begin_activity(
    SelfCareActivityId act, const std::string& reason, bool quick_handwash, bool auto_approach) {
  const bool keep_lowered = (act == SelfCareActivityId::IntimateBidetWash && active_garment_lowered_);
  active_activity_ = act;
  activity_elapsed_s_ = phase_elapsed_s_ = sleep_bout_elapsed_s_ = 0.0f;
  quick_handwash_mode_ = quick_handwash;
  active_garment_lowered_ = keep_lowered;
  active_evacuation_started_ = active_flush_triggered_ = active_workout_clothes_changed_ = false;
  active_shower_undressed_ = active_shower_dried_ = active_garment_picked_up_ = false;
  active_garment_index_ = (act == SelfCareActivityId::TidyDroppedClothes) ? find_nearest_uncollected_garment() : -1;

  struct ActInit { LifeFixtureId fix; float dur; };
  static constexpr std::array<ActInit, kSelfCareActivityCount> kInit{{
      {LifeFixtureId::None, 0.0f}, {LifeFixtureId::BathroomSink, 120.0f}, {LifeFixtureId::Toilet, 60.0f},
      {LifeFixtureId::Toilet, 32.0f}, {LifeFixtureId::Toilet, 78.0f}, {LifeFixtureId::LaundryHamper, 360.0f},
      {LifeFixtureId::BathroomSink, 32.0f}, {LifeFixtureId::WallMirror, 40.0f}, {LifeFixtureId::KitchenCounter, 20.0f},
      {LifeFixtureId::KitchenCounter, 600.0f}, {LifeFixtureId::Wardrobe, 900.0f}, {LifeFixtureId::FloorGarment, 22.0f},
      {LifeFixtureId::Sofa, 1200.0f}, {LifeFixtureId::Bed, 27000.0f}, {LifeFixtureId::None, 90.0f},
  }};
  active_fixture_ = kInit[activity_index(act)].fix;
  activity_target_duration_s_ = (act == SelfCareActivityId::WashFaceAndHands && quick_handwash) ? 20.0f : kInit[activity_index(act)].dur;
  append_log_entry(act, reason);

  if (active_fixture_ != LifeFixtureId::None && auto_approach &&
      dist_xz(world_pos_m_, resolve_fixture_target(active_fixture_).stand_pos_m) > 0.22f) {
    navigate_to_fixture(active_fixture_);
    return;
  }
  nav_arrived_ = true;
  nav_waypoints_.clear();
  nav_waypoint_idx_ = 0u;
  enter_arrival_phase();
}

void AutonomousLifeEngine::step_active_activity(float dt_s) {
  const AgePhysiologyFactors age_fac = compute_age_factors(drives_.age_years);
  if (active_phase_ == SelfCareMicroPhase::NavigatingToFixture) {
    float spd = 1.25f * age_fac.walk_speed_scale;
    if (drives_.bladder_ml >= 410.0f || drives_.rectal_stool_ml >= 205.0f) spd = 1.55f * age_fac.walk_speed_scale;
    else if (drives_.fatigue_01 > 0.72f) spd = 0.95f * age_fac.walk_speed_scale;
    if (step_navigation_along_route(dt_s, spd)) enter_arrival_phase();
    return;
  }

  walk_speed_m_s_ = 0.0f;
  activity_elapsed_s_ += dt_s;
  phase_elapsed_s_ += dt_s;
  const bool done = (phase_elapsed_s_ >= phase_target_duration_s_);

  switch (active_phase_) {
    case SelfCareMicroPhase::PickUpToothbrushAndPaste: if (done) enter_phase(SelfCareMicroPhase::BrushUpperLowerQuadrants, 85.0f); break;
    case SelfCareMicroPhase::BrushUpperLowerQuadrants:
      drives_.oral_plaque_01 = std::max(0.042f, drives_.oral_plaque_01 * std::exp(-dt_s / 24.0f));
      drives_.saliva_freshness_01 = clamp01(drives_.saliva_freshness_01 + dt_s / 95.0f);
      drives_.saliva_flow_ml_min = 2.40f;
      if (done) enter_phase(SelfCareMicroPhase::SpitMintFoam, 7.0f);
      break;
    case SelfCareMicroPhase::SpitMintFoam: if (done) enter_phase(SelfCareMicroPhase::SipAndSwishRinseWater, 10.0f); break;
    case SelfCareMicroPhase::SipAndSwishRinseWater:
      telemetry_.tap_water_used_ml += 18.0f * dt_s;
      drives_.saliva_freshness_01 = clamp01(drives_.saliva_freshness_01 + 0.04f * dt_s);
      if (done) enter_phase(SelfCareMicroPhase::SpitRinseAndWipeLips, 8.0f);
      break;
    case SelfCareMicroPhase::SpitRinseAndWipeLips:
      drives_.oral_plaque_01 = std::min(drives_.oral_plaque_01, 0.05f);
      drives_.saliva_freshness_01 = 1.0f;
      if (done) finish_current_activity();
      break;

    case SelfCareMicroPhase::LowerGarmentForHygiene:
      active_garment_lowered_ = true;
      if (done) enter_phase(active_activity_ == SelfCareActivityId::IntimateBidetWash ? SelfCareMicroPhase::ApplyWarmBidetStream : SelfCareMicroPhase::SitOnToiletSeat,
                            active_activity_ == SelfCareActivityId::IntimateBidetWash ? 38.0f : 2.0f);
      break;
    case SelfCareMicroPhase::ApplyWarmBidetStream:
      telemetry_.bidet_water_used_ml += (350.0f / 38.0f) * dt_s;
      drives_.perineal_residue_ml = std::max(0.0f, drives_.perineal_residue_ml * std::exp(-dt_s / 6.0f));
      drives_.perineal_cleanliness_01 = clamp01(drives_.perineal_cleanliness_01 + (0.992f - drives_.perineal_cleanliness_01) * (1.0f - std::exp(-dt_s / 7.5f)));
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      drives_.mucosal_secretion_residue_ml = std::max(0.0f, drives_.mucosal_secretion_residue_ml * std::exp(-dt_s / 5.5f));
#endif
      if (done) {
        drives_.perineal_residue_ml = 0.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
        drives_.mucosal_secretion_residue_ml = 0.0f;
#endif
        enter_phase(SelfCareMicroPhase::PatDryWithBidetTowel, 14.0f);
      }
      break;
    case SelfCareMicroPhase::PatDryWithBidetTowel:
      drives_.bidet_towel_moisture_ml += (22.0f / 14.0f) * dt_s;
      drives_.perineal_cleanliness_01 = std::max(drives_.perineal_cleanliness_01, 0.993f);
      telemetry_.max_perineal_cleanliness_observed_01 = std::max(telemetry_.max_perineal_cleanliness_observed_01, drives_.perineal_cleanliness_01);
      if (done) enter_phase(SelfCareMicroPhase::AdjustGarmentAfterHygiene, 4.0f);
      break;
    case SelfCareMicroPhase::SitOnToiletSeat:
      if (done) {
        active_evacuation_started_ = true;
        enter_phase(SelfCareMicroPhase::ValsalvaStrainAndEvacuate, active_activity_ == SelfCareActivityId::ToiletDefecate ? 58.0f : 22.0f);
      }
      break;
    case SelfCareMicroPhase::ValsalvaStrainAndEvacuate:
      if (active_activity_ == SelfCareActivityId::ToiletUrinate) {
        const float voided = std::min(std::max(0.0f, drives_.bladder_ml - 4.0f), clampf(14.0f + 0.032f * drives_.bladder_ml, 8.0f, 26.0f) * dt_s);
        drives_.bladder_ml -= voided;
        telemetry_.total_urine_voided_ml += voided;
        if (drives_.bladder_ml <= 6.0f || done) {
          drives_.perineal_residue_ml = clampf(drives_.perineal_residue_ml + 1.4f, 0.0f, 12.0f);
          drives_.perineal_cleanliness_01 = std::min(drives_.perineal_cleanliness_01, 0.78f);
          drives_.toilet_needs_flush = drives_.hands_need_wash = true;
          drives_.hand_residue_01 = clamp01(drives_.hand_residue_01 + 0.26f);
          if (control_mode_ == LifeControlMode::AutonomousObserver && (config_.enable_post_urination_bidet || drives_.perineal_cleanliness_01 < 0.85f)) {
            finish_current_activity();
          } else {
            enter_phase(SelfCareMicroPhase::AdjustGarmentAfterHygiene, 3.0f);
          }
        }
      } else {
        const float evac = std::min(drives_.rectal_stool_ml, 5.2f * dt_s);
        drives_.rectal_stool_ml -= evac;
        telemetry_.total_stool_evacuated_ml += evac;
        if (drives_.bladder_ml > 10.0f && (phase_elapsed_s_ < 24.0f || drives_.bladder_ml > 110.0f)) {
          const float u = std::min(std::max(0.0f, drives_.bladder_ml - 4.0f), 19.0f * dt_s);
          drives_.bladder_ml -= u;
          telemetry_.total_urine_voided_ml += u;
        }
        if (drives_.rectal_stool_ml <= 1.0f || done) {
          drives_.rectal_stool_ml = 0.0f;
          drives_.perineal_residue_ml = clampf(drives_.perineal_residue_ml + 3.6f, 0.0f, 12.0f);
          drives_.perineal_cleanliness_01 = std::min(drives_.perineal_cleanliness_01, 0.62f);
          drives_.toilet_needs_flush = drives_.hands_need_wash = true;
          drives_.hand_residue_01 = clamp01(drives_.hand_residue_01 + 0.36f);
          if (control_mode_ == LifeControlMode::AutonomousObserver) finish_current_activity();
          else enter_phase(SelfCareMicroPhase::AdjustGarmentAfterHygiene, 3.0f);
        }
      }
      break;
    case SelfCareMicroPhase::AdjustGarmentAfterHygiene:
      active_garment_lowered_ = false;
      if (done) {
        if (drives_.toilet_needs_flush && self_control_.social_hygiene_enforced) { active_flush_triggered_ = true; enter_phase(SelfCareMicroPhase::FlushToiletVortex, 3.5f); }
        else finish_current_activity();
      }
      break;
    case SelfCareMicroPhase::FlushToiletVortex:
      if (done) { drives_.toilet_needs_flush = false; ++telemetry_.toilet_flush_count; telemetry_.tap_water_used_ml += 4500.0f; finish_current_activity(); }
      break;

    case SelfCareMicroPhase::UndressToHamper:
      drives_.worn_outfit = LifeOutfitKind::ShowerBareOrUnderwear;
      drives_.outfit_soiled_01 = 0.0f;
      if (done) { active_shower_undressed_ = true; navigate_to_fixture(LifeFixtureId::Shower); }
      break;
    case SelfCareMicroPhase::WarmShowerBodyAndHairWash:
      telemetry_.shower_water_used_l += (9.0f / 60.0f) * dt_s;
      drives_.skin_wetness_01 = clamp01(drives_.skin_wetness_01 + 0.08f * dt_s);
      drives_.hair_wetness_01 = clamp01(drives_.hair_wetness_01 + 0.06f * dt_s);
      drives_.skin_sebum_ug_cm2 = std::max(14.0f, drives_.skin_sebum_ug_cm2 * std::exp(-dt_s / 95.0f));
      drives_.dandruff_load_01 = std::max(0.02f, drives_.dandruff_load_01 * std::exp(-dt_s / 100.0f));
      drives_.body_sweat_residue_01 = std::max(0.0f, drives_.body_sweat_residue_01 * std::exp(-dt_s / 35.0f));
      drives_.hand_residue_01 = std::max(0.0f, drives_.hand_residue_01 * std::exp(-dt_s / 20.0f));
      drives_.hands_need_wash = false;
      drives_.perineal_residue_ml = std::max(0.0f, drives_.perineal_residue_ml * std::exp(-dt_s / 25.0f));
      drives_.perineal_cleanliness_01 = clamp01(drives_.perineal_cleanliness_01 + (0.992f - drives_.perineal_cleanliness_01) * (1.0f - std::exp(-dt_s / 40.0f)));
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      drives_.mucosal_secretion_residue_ml = std::max(0.0f, drives_.mucosal_secretion_residue_ml * std::exp(-dt_s / 20.0f));
#endif
      if (done) { drives_.body_sweat_residue_01 = drives_.perineal_residue_ml = drives_.hand_residue_01 = 0.0f; navigate_to_fixture(LifeFixtureId::TowelRack); }
      break;
    case SelfCareMicroPhase::TowelDryBodyAndHair:
      drives_.worn_outfit = LifeOutfitKind::TowelWrap;
      drives_.skin_wetness_01 = std::max(0.03f, drives_.skin_wetness_01 - (0.95f / 65.0f) * dt_s);
      drives_.hair_wetness_01 = std::max(0.18f, drives_.hair_wetness_01 - (0.78f / 65.0f) * dt_s);
      drives_.bath_towel_moisture_ml += (145.0f / 65.0f) * dt_s;
      if (done) { active_shower_dried_ = true; drives_.hair_untidiness_01 = std::max(drives_.hair_untidiness_01, 0.54f); navigate_to_fixture(LifeFixtureId::Wardrobe); }
      break;
    case SelfCareMicroPhase::DressCleanOutfitAtWardrobe:
      if (done) { drives_.worn_outfit = LifeOutfitKind::CasualHomewear; drives_.outfit_soiled_01 = 0.0f; finish_current_activity(); }
      break;

    case SelfCareMicroPhase::LatherAndRinseHandsFace:
      telemetry_.tap_water_used_ml += (quick_handwash_mode_ ? 28.0f : 32.0f) * dt_s;
      drives_.hand_residue_01 = std::max(0.0f, drives_.hand_residue_01 * std::exp(-dt_s / 4.0f));
      if (!quick_handwash_mode_) drives_.skin_sebum_ug_cm2 = std::max(16.0f, drives_.skin_sebum_ug_cm2 * std::exp(-dt_s / 11.5f));
      if (done) { drives_.hand_residue_01 = 0.0f; enter_phase(SelfCareMicroPhase::DryHandsFaceWithTowel, quick_handwash_mode_ ? 5.0f : 8.0f); }
      break;
    case SelfCareMicroPhase::DryHandsFaceWithTowel: if (done) finish_current_activity(); break;
    case SelfCareMicroPhase::DetangleAndStyleHair:
      drives_.hair_untidiness_01 = std::max(0.05f, drives_.hair_untidiness_01 * std::exp(-dt_s / 14.0f));
      drives_.dandruff_load_01 = std::max(0.03f, drives_.dandruff_load_01 * std::exp(-dt_s / 45.0f));
      if (done) {
        const float hr = drives_.time_of_day_s / kSecPerHour;
        drives_.hair_style = (hr >= 7.0f && hr < 20.0f) ? HairStylingState::Ponytail : HairStylingState::Loose;
        drives_.hair_untidiness_01 = 0.05f;
        finish_current_activity();
      }
      break;
    case SelfCareMicroPhase::FillAndDrinkWaterGlass: {
      const float sip = 14.0f * dt_s;
      drives_.stomach_water_ml += sip;
      telemetry_.total_water_drunk_ml += sip;
      telemetry_.tap_water_used_ml += sip;
      drives_.hydration_01 = clamp01(drives_.hydration_01 + sip / 5500.0f);
      if (done) finish_current_activity();
      break;
    }
    case SelfCareMicroPhase::PrepareFoodAtKitchenette: if (done) navigate_to_fixture(LifeFixtureId::DiningTable); break;
    case SelfCareMicroPhase::SitAndEatMeal: {
      const float f = dt_s / 390.0f;
      drives_.stomach_food_g += 360.0f * f;
      drives_.stomach_water_ml += 160.0f * f;
      drives_.hunger_01 = clamp01(drives_.hunger_01 - 0.72f * f);
      drives_.oral_plaque_01 = clamp01(drives_.oral_plaque_01 + 0.095f * f);
      drives_.saliva_flow_ml_min = 1.65f;
      if (done) { drives_.time_since_meal_min = 0.0f; finish_current_activity(); }
      break;
    }
    case SelfCareMicroPhase::ChangeIntoActivewear:
      if (done) { active_workout_clothes_changed_ = true; drives_.worn_outfit = LifeOutfitKind::ActivewearSwimsuit; drives_.hair_style = HairStylingState::Ponytail; navigate_to_fixture(LifeFixtureId::GymnasticsMat); }
      break;
    case SelfCareMicroPhase::WarmupStretchesOnMat:
      drives_.exercise_need_01 = clamp01(drives_.exercise_need_01 - dt_s / 900.0f);
      if (done) navigate_to_fixture(LifeFixtureId::PullUpBar);
      break;
    case SelfCareMicroPhase::PullUpAndGymBallDrills:
      drives_.exercise_need_01 = clamp01(drives_.exercise_need_01 - dt_s / 700.0f);
      if (done) navigate_to_fixture(active_fixture_ == LifeFixtureId::PullUpBar ? LifeFixtureId::GymBall : LifeFixtureId::GymnasticsMat);
      break;
    case SelfCareMicroPhase::VerticalSplitAndCooldown:
      drives_.exercise_need_01 = clamp01(drives_.exercise_need_01 - dt_s / 700.0f);
      if (done) finish_current_activity();
      break;
    case SelfCareMicroPhase::StoopAndPickUpGarment:
      if (done) {
        active_garment_picked_up_ = true;
        const bool soiled = (active_garment_index_ >= 0 && static_cast<size_t>(active_garment_index_) < dropped_garments_.size())
                                ? (dropped_garments_[static_cast<size_t>(active_garment_index_)].soiled_01 >= 0.35f) : true;
        navigate_to_fixture(soiled ? LifeFixtureId::LaundryHamper : LifeFixtureId::Wardrobe);
      }
      break;
    case SelfCareMicroPhase::CarryGarmentToHamperOrWardrobe:
      if (done) {
        if (active_garment_index_ >= 0 && static_cast<size_t>(active_garment_index_) < dropped_garments_.size()) {
          dropped_garments_[static_cast<size_t>(active_garment_index_)].collected = true;
        }
        finish_current_activity();
      }
      break;
    case SelfCareMicroPhase::RelaxSeatedOnSofa:
      if (control_mode_ == LifeControlMode::ManualPlayerControl && done) finish_current_activity();
      break;
    case SelfCareMicroPhase::NocturnalSleepCycle:
      sleep_bout_elapsed_s_ += dt_s;
      if (control_mode_ == LifeControlMode::ManualPlayerControl && sleep_bout_elapsed_s_ >= phase_target_duration_s_) finish_current_activity();
      break;
    case SelfCareMicroPhase::DiaphragmaticBreath478: if (done) finish_current_activity(); break;
    case SelfCareMicroPhase::None:
    case SelfCareMicroPhase::NavigatingToFixture: break;
  }
}

void AutonomousLifeEngine::finish_current_activity() {
  const SelfCareActivityId fin = active_activity_;
  const float hr = drives_.time_of_day_s / kSecPerHour;
  switch (fin) {
    case SelfCareActivityId::BrushTeethAndRinse:
      ++telemetry_.brush_teeth_count;
      telemetry_.min_oral_plaque_after_brush_01 = std::min(telemetry_.min_oral_plaque_after_brush_01, drives_.oral_plaque_01);
      if (hr < 14.0f) drives_.brushed_teeth_morning = true;
      else if (hr >= 20.0f) drives_.brushed_teeth_evening = true;
      activity_cooldowns_s_[activity_index(fin)] = 4.0f * kSecPerHour;
      break;
    case SelfCareActivityId::IntimateBidetWash:
      ++telemetry_.intimate_bidet_wash_count;
      activity_cooldowns_s_[activity_index(fin)] = 45.0f * kSecPerMin;
      break;
    case SelfCareActivityId::ToiletUrinate:
      ++telemetry_.toilet_urinate_count;
      ++telemetry_.toilet_total_visits;
      if (control_mode_ == LifeControlMode::AutonomousObserver) {
        if (config_.enable_post_urination_bidet || drives_.perineal_cleanliness_01 < 0.85f) {
          pending_chain_.push_back({SelfCareActivityId::IntimateBidetWash, false, "post_urination_bidet_hygiene"});
        }
        if (self_control_.social_hygiene_enforced) pending_chain_.push_back({SelfCareActivityId::WashFaceAndHands, true, "post_toilet_soap_handwash"});
      }
      break;
    case SelfCareActivityId::ToiletDefecate:
      ++telemetry_.toilet_defecate_count;
      ++telemetry_.toilet_total_visits;
      if (control_mode_ == LifeControlMode::AutonomousObserver) {
        pending_chain_.push_back({SelfCareActivityId::IntimateBidetWash, false, "post_defecation_bidet_hygiene"});
        if (self_control_.social_hygiene_enforced) pending_chain_.push_back({SelfCareActivityId::WashFaceAndHands, true, "post_toilet_soap_handwash"});
      }
      break;
    case SelfCareActivityId::TakeWarmShowerAndDry:
      ++telemetry_.shower_and_dry_count;
      drives_.core_temp_c = clampf(drives_.core_temp_c - 0.25f, 36.65f, 37.25f);
      drives_.fatigue_01 = clamp01(drives_.fatigue_01 - 0.035f);
      activity_cooldowns_s_[activity_index(fin)] = 8.0f * kSecPerHour;
      if (control_mode_ == LifeControlMode::AutonomousObserver && drives_.hair_untidiness_01 >= 0.45f) {
        pending_chain_.push_back({SelfCareActivityId::BrushAndStyleHair, false, "post_shower_hair_care"});
      }
      if (control_mode_ == LifeControlMode::AutonomousObserver && drives_.hydration_01 < 0.74f) {
        pending_chain_.push_back({SelfCareActivityId::DrinkWaterGlass, false, "post_shower_rehydration"});
      }
      break;
    case SelfCareActivityId::WashFaceAndHands:
      ++telemetry_.wash_face_and_hands_count;
      if (quick_handwash_mode_ || drives_.hands_need_wash) { ++telemetry_.post_toilet_handwash_count; drives_.hands_need_wash = false; }
      // Prevent back-to-back cosmetic sink wash immediately after mandatory post-toilet handwash.
      activity_cooldowns_s_[activity_index(fin)] = quick_handwash_mode_ ? (25.0f * kSecPerMin) : (3.0f * kSecPerHour);
      break;
    case SelfCareActivityId::BrushAndStyleHair: ++telemetry_.brush_and_style_hair_count; activity_cooldowns_s_[activity_index(fin)] = 5.0f * kSecPerHour; break;
    case SelfCareActivityId::DrinkWaterGlass: ++telemetry_.water_glasses_drunk; activity_cooldowns_s_[activity_index(fin)] = 30.0f * kSecPerMin; break;
    case SelfCareActivityId::PrepareAndEatMeal: ++telemetry_.meals_eaten; activity_cooldowns_s_[activity_index(fin)] = 3.2f * kSecPerHour; break;
    case SelfCareActivityId::GymnasticsWorkoutSession: ++telemetry_.workouts_completed; drives_.worked_out_today = true; drives_.exercise_need_01 = 0.0f; break;
    case SelfCareActivityId::TidyDroppedClothes: ++telemetry_.garments_tidied_count; break;
    case SelfCareActivityId::RestOnSofa: ++telemetry_.sofa_rest_sessions; break;
    case SelfCareActivityId::SleepInBed:
      ++telemetry_.sleep_sessions_completed;
      drives_.brushed_teeth_morning = drives_.brushed_teeth_evening = drives_.worked_out_today = false;
      drives_.worn_outfit = LifeOutfitKind::CasualHomewear;
      break;
    case SelfCareActivityId::SelfRegulateBreathAndPosture: ++telemetry_.breath_regulation_sessions; activity_cooldowns_s_[activity_index(fin)] = 2.0f * kSecPerHour; break;
    case SelfCareActivityId::Idle: break;
  }

  if (telemetry_.toilet_total_visits > 0u) {
    const float v = static_cast<float>(telemetry_.toilet_total_visits);
    telemetry_.handwash_compliance_01 = clamp01(static_cast<float>(telemetry_.post_toilet_handwash_count) / v);
    telemetry_.flush_compliance_01 = clamp01(static_cast<float>(telemetry_.toilet_flush_count) / v);
  }
  if (pending_chain_.empty() || pending_chain_.front().activity != SelfCareActivityId::IntimateBidetWash) active_garment_lowered_ = false;
  active_activity_ = SelfCareActivityId::Idle;
  active_phase_ = SelfCareMicroPhase::None;
  active_fixture_ = LifeFixtureId::None;
  activity_elapsed_s_ = phase_elapsed_s_ = planner_recheck_timer_s_ = 0.0f;
  active_garment_picked_up_ = false;
  active_garment_index_ = -1;
}

// ============================================================================
// Navigation, Manual Locomotion & 1:1 Command Export
// ============================================================================

void AutonomousLifeEngine::build_route_to_point(const std::array<float, 3>& dest_m) {
  std::array<float, 3> dst{dest_m[0], 0.0f, dest_m[2]};
  clamp_position_to_apartment(dst);
  nav_waypoints_.clear();
  nav_waypoint_idx_ = 0u;
  nav_arrived_ = false;

  const bool twin_wing = (floor_plan_.width_x_m > 10.5f);
  const bool src_east = twin_wing && (world_pos_m_[0] >= 10.0f);
  const bool dst_east = twin_wing && (dst[0] >= 10.0f);
  const bool src_guest = src_east && (world_pos_m_[2] >= floor_plan_.north_partition_z_m);
  const bool dst_guest = dst_east && (dst[2] >= floor_plan_.north_partition_z_m);
  const LifeRoomId sr = classify_room(world_pos_m_);
  const LifeRoomId dr = classify_room(dst);
  auto push = [this](const std::array<float, 3>& pt) {
    if (dist_xz(nav_waypoints_.empty() ? world_pos_m_ : nav_waypoints_.back(), pt) > 0.15f) nav_waypoints_.push_back(pt);
  };
  constexpr std::array<float, 3> kArchWest{9.55f, 0.0f, 3.60f};
  constexpr std::array<float, 3> kArchEast{10.45f, 0.0f, 3.60f};
  constexpr std::array<float, 3> kGuestDoorN{13.38f, 0.0f, 4.15f};
  constexpr std::array<float, 3> kGuestDoorS{13.38f, 0.0f, 4.85f};

  if (src_east != dst_east) {
    // Crossing Baunatal Union Brandwand party wall via framed Wanddurchbruch archway (z = 2.80..4.40).
    if (!src_east) {
      if (sr == LifeRoomId::Bedroom) push(floor_plan_.bedroom_door_m);
      else if (sr == LifeRoomId::Bathroom) push(floor_plan_.bathroom_door_m);
      push(kArchWest); push(kArchEast);
      if (dst_guest) { push(kGuestDoorN); push(kGuestDoorS); }
    } else {
      if (src_guest) { push(kGuestDoorS); push(kGuestDoorN); }
      push(kArchEast); push(kArchWest);
      if (dr == LifeRoomId::Bedroom) push(floor_plan_.bedroom_door_m);
      else if (dr == LifeRoomId::Bathroom) push(floor_plan_.bathroom_door_m);
    }
  } else if (src_east) {
    if (src_guest && !dst_guest) { push(kGuestDoorS); push(kGuestDoorN); }
    else if (!src_guest && dst_guest) { push(kGuestDoorN); push(kGuestDoorS); }
  } else {
    const bool sn = (sr == LifeRoomId::Bedroom || sr == LifeRoomId::Bathroom);
    const bool dn = (dr == LifeRoomId::Bedroom || dr == LifeRoomId::Bathroom);
    if (sr == LifeRoomId::Bedroom && dr == LifeRoomId::Bathroom) {
      push(floor_plan_.bedroom_door_m); push(floor_plan_.central_hall_hub_m); push(floor_plan_.bathroom_door_m);
    } else if (sr == LifeRoomId::Bathroom && dr == LifeRoomId::Bedroom) {
      push(floor_plan_.bathroom_door_m); push(floor_plan_.central_hall_hub_m); push(floor_plan_.bedroom_door_m);
    } else if ((!sn && dr == LifeRoomId::Bedroom) || (sr == LifeRoomId::Bedroom && !dn)) {
      push(floor_plan_.bedroom_door_m);
    } else if ((!sn && dr == LifeRoomId::Bathroom) || (sr == LifeRoomId::Bathroom && !dn)) {
      push(floor_plan_.bathroom_door_m);
    }
  }
  push(dst);
  if (nav_waypoints_.empty()) nav_arrived_ = true;
}

bool AutonomousLifeEngine::step_navigation_along_route(float dt_s, float speed_m_s) noexcept {
  if (nav_arrived_ || nav_waypoint_idx_ >= nav_waypoints_.size()) { nav_arrived_ = true; walk_speed_m_s_ = 0.0f; return true; }
  float budget = std::max(0.0f, speed_m_s * dt_s), moved = 0.0f;
  while (budget > 1.0e-5f && nav_waypoint_idx_ < nav_waypoints_.size()) {
    const auto& wp = nav_waypoints_[nav_waypoint_idx_];
    const float dx = wp[0] - world_pos_m_[0], dz = wp[2] - world_pos_m_[2];
    const float d = std::hypot(dx, dz);
    if (d <= 0.04f) { world_pos_m_[0] = wp[0]; world_pos_m_[2] = wp[2]; ++nav_waypoint_idx_; continue; }
    heading_rad_ = std::atan2(dx, dz);
    const float s = std::min(d, budget);
    world_pos_m_[0] += (dx / d) * s;
    world_pos_m_[2] += (dz / d) * s;
    world_pos_m_[1] = 0.0f;
    clamp_position_to_apartment(world_pos_m_);
    moved += s;
    budget -= s;
    if (s >= d - 1.0e-4f) ++nav_waypoint_idx_;
  }
  telemetry_.total_distance_walked_m += static_cast<double>(moved);
  walk_speed_m_s_ = (dt_s > 1.0e-5f) ? (moved / dt_s) : 0.0f;
  nav_arrived_ = (nav_waypoint_idx_ >= nav_waypoints_.size());
  return nav_arrived_;
}

void AutonomousLifeEngine::update_manual_locomotion(float dt_s) noexcept {
  heading_rad_ += clampf(manual_input_.turn_yaw_rad_s, -4.0f, 4.0f) * dt_s;
  if (heading_rad_ > kPi) heading_rad_ -= kTwoPi;
  else if (heading_rad_ < -kPi) heading_rad_ += kTwoPi;
  const float fwd = clampf(manual_input_.move_forward, -1.0f, 1.0f);
  const float right = clampf(manual_input_.move_right, -1.0f, 1.0f);
  const float mag = std::hypot(fwd, right);
  if (mag < 0.01f) { walk_speed_m_s_ = 0.0f; return; }
  const float scale = std::min(1.0f, mag) / mag;
  const float base = manual_input_.sprint ? 2.65f : ((manual_input_.crouch || manual_input_.walk_slow) ? 0.65f : 1.35f);
  const float spd = base * compute_age_factors(drives_.age_years).walk_speed_scale;
  const float sh = std::sin(heading_rad_), ch = std::cos(heading_rad_);
  const std::array<float, 3> prev = world_pos_m_;
  world_pos_m_[0] += (fwd * scale * sh + right * scale * ch) * spd * dt_s;
  world_pos_m_[2] += (fwd * scale * ch - right * scale * sh) * spd * dt_s;
  world_pos_m_[1] = 0.0f;
  clamp_position_to_apartment(world_pos_m_);
  const float moved = dist_xz(prev, world_pos_m_);
  telemetry_.total_distance_walked_m += static_cast<double>(moved);
  walk_speed_m_s_ = (dt_s > 1.0e-5f) ? (moved / dt_s) : 0.0f;
}

void AutonomousLifeEngine::clamp_position_to_apartment(std::array<float, 3>& p) const noexcept {
  const float m = floor_plan_.wall_clearance_m;
  p[0] = clampf(p[0], m, floor_plan_.width_x_m - m);
  p[1] = clampf(p[1], 0.0f, floor_plan_.ceiling_height_y_m);
  p[2] = clampf(p[2], m, floor_plan_.depth_z_m - m);
  // Keep merged Twin Apartment positions outside the open-sky Lichthof setback (x in [9.86..12.60], z > 4.44).
  if (floor_plan_.width_x_m > 10.5f && p[0] > 9.86f && p[0] < 12.60f + m && p[2] > floor_plan_.north_partition_z_m - m) {
    const float dz_north = std::fabs(p[2] - (floor_plan_.north_partition_z_m - m));
    const float dx_east = std::fabs((12.60f + m) - p[0]);
    if (dz_north <= dx_east) p[2] = floor_plan_.north_partition_z_m - m;
    else p[0] = std::min(floor_plan_.width_x_m - m, 12.60f + m);
  }
}

bs::ClothingPreset AutonomousLifeEngine::resolve_outfit_clothing(LifeOutfitKind outfit) const noexcept {
  static constexpr std::array<bs::ClothingPreset, 5> kPresets{
      bs::ClothingPreset::CasualTshirtPants, bs::ClothingPreset::UnderwearOnly,
      bs::ClothingPreset::CasualTshirtSkirt, bs::ClothingPreset::SurgicalDrape, bs::ClothingPreset::Unclothed};
  const size_t idx = static_cast<size_t>(outfit);
  return bs::enforce_edition_clothing((idx < kPresets.size()) ? kPresets[idx] : bs::ClothingPreset::CasualTshirtPants);
}

void AutonomousLifeEngine::emit_action_command_snapshot(float dt_s) noexcept {
  AutonomousActionCommand c{};
  c.control_mode = control_mode_;
  c.active_activity = active_activity_;
  c.micro_phase = active_phase_;
  c.activity_progress_01 = (activity_target_duration_s_ > 1.0e-3f) ? clamp01(activity_elapsed_s_ / activity_target_duration_s_) : 0.0f;
  c.phase_progress_01 = (phase_target_duration_s_ > 1.0e-3f) ? clamp01(phase_elapsed_s_ / phase_target_duration_s_) : 0.0f;
  const ApartmentNavTarget tgt = resolve_fixture_target(active_fixture_);
  c.current_room = classify_room(world_pos_m_);
  c.target_fixture = active_fixture_;
  c.target_room = tgt.room;
  c.world_position_m = world_pos_m_;
  c.target_position_m = tgt.stand_pos_m;
  c.heading_rad = heading_rad_;
  c.walk_speed_m_s = walk_speed_m_s_;
  c.urgency_fidget_weight_01 = self_control_.urgency_posture_fidget_01;
  c.desired_outfit = drives_.worn_outfit;
  c.effective_clothing_preset = resolve_outfit_clothing(drives_.worn_outfit);
  c.hair_style = drives_.hair_style;
  c.garment_lowered_for_toilet_or_bidet = active_garment_lowered_;
  c.carrying_dropped_garment = active_garment_picked_up_;

  if (control_mode_ == LifeControlMode::ManualPlayerControl && active_activity_ == SelfCareActivityId::Idle) {
    c.move_forward_01 = clampf(manual_input_.move_forward, -1.0f, 1.0f);
    c.move_right_01 = clampf(manual_input_.move_right, -1.0f, 1.0f);
    c.crouch = manual_input_.crouch;
    c.sprint = manual_input_.sprint;
    c.suggested_action_slug = (walk_speed_m_s_ > 0.05f) ? (manual_input_.sprint ? "sprint" : "walk_forward") : "idle_breathe";
  } else if (active_phase_ == SelfCareMicroPhase::NavigatingToFixture) {
    c.move_forward_01 = clamp01(walk_speed_m_s_ / 1.35f);
    c.suggested_action_slug = "walk_forward";
  }

  switch (active_phase_) {
    case SelfCareMicroPhase::BrushUpperLowerQuadrants:
      c.jaw_open_deg = 22.0f; c.saliva_stimulation_01 = 0.85f; c.mint_foam_active = true;
      c.wrist_brush_oscillation_hz = 4.2f;
      c.wrist_brush_phase_rad = std::fmod(command_.wrist_brush_phase_rad + kTwoPi * 4.2f * dt_s, kTwoPi);
      c.suggested_action_slug = "reach_grab";
      break;
    case SelfCareMicroPhase::SpitMintFoam:
    case SelfCareMicroPhase::SpitRinseAndWipeLips: c.jaw_open_deg = 16.0f; c.spit_pulse_active = c.sink_faucet_on = true; break;
    case SelfCareMicroPhase::SipAndSwishRinseWater: c.jaw_open_deg = 12.0f; c.sink_faucet_on = true; break;
    case SelfCareMicroPhase::ApplyWarmBidetStream:
      c.posture = bs::PosePreset::Sitting; c.sit_on_toilet = c.bidet_stream_active = true;
      c.bidet_water_temp_c = 37.0f; c.bidet_flow_ml_s = 350.0f / 38.0f; c.suggested_action_slug = "sit_chair";
      break;
    case SelfCareMicroPhase::PatDryWithBidetTowel:
      c.posture = bs::PosePreset::Sitting; c.sit_on_toilet = c.bidet_towel_pat_dry_active = true; c.suggested_action_slug = "sit_chair";
      break;
    case SelfCareMicroPhase::SitOnToiletSeat:
      c.posture = bs::PosePreset::Sitting; c.sit_on_toilet = true; c.suggested_action_slug = "sit_chair";
      break;
    case SelfCareMicroPhase::ValsalvaStrainAndEvacuate:
      c.posture = bs::PosePreset::Sitting; c.sit_on_toilet = true;
      c.relax_urinary_sphincter = (active_activity_ == SelfCareActivityId::ToiletUrinate || drives_.bladder_ml > 110.0f);
      c.relax_anal_sphincter = (active_activity_ == SelfCareActivityId::ToiletDefecate);
      c.valsalva_p_abd_cmh2o = (active_activity_ == SelfCareActivityId::ToiletDefecate) ? 46.0f : 14.0f;
      c.suggested_action_slug = "sit_chair";
      break;
    case SelfCareMicroPhase::FlushToiletVortex: c.trigger_toilet_flush = true; c.suggested_action_slug = "reach_grab"; break;
    case SelfCareMicroPhase::UndressToHamper: c.undress_to_hamper_active = true; c.suggested_action_slug = "garment_undress_pull_off"; break;
    case SelfCareMicroPhase::WarmShowerBodyAndHairWash:
      c.shower_water_on = c.apply_full_body_shower_wash = true; c.shower_water_temp_c = 38.5f;
      c.sebum_strip_rate_per_s = 0.011f; c.dandruff_strip_rate_per_s = 0.010f;
      break;
    case SelfCareMicroPhase::TowelDryBodyAndHair: c.bath_towel_drying_active = true; c.suggested_action_slug = "reach_grab"; break;
    case SelfCareMicroPhase::DressCleanOutfitAtWardrobe:
    case SelfCareMicroPhase::ChangeIntoActivewear: c.dress_clean_outfit_active = true; c.suggested_action_slug = "garment_put_on_wear"; break;
    case SelfCareMicroPhase::LatherAndRinseHandsFace:
      c.sink_faucet_on = true; c.apply_facial_surfactant_wash = !quick_handwash_mode_;
      c.sebum_strip_rate_per_s = quick_handwash_mode_ ? 0.0f : 0.085f; c.suggested_action_slug = "reach_grab";
      break;
    case SelfCareMicroPhase::DetangleAndStyleHair:
      c.apply_hair_brush_detangle = true; c.dandruff_strip_rate_per_s = 0.022f;
      c.suggested_action_slug = (phase_elapsed_s_ > 28.0f) ? "tie_ponytail" : "brush_hair";
      break;
    case SelfCareMicroPhase::FillAndDrinkWaterGlass: c.drinking_glass_active = c.swallow_pulse_active = true; c.jaw_open_deg = 10.0f; c.suggested_action_slug = "drink_cup"; break;
    case SelfCareMicroPhase::SitAndEatMeal:
      c.posture = bs::PosePreset::Sitting; c.eating_meal_active = c.swallow_pulse_active = true;
      c.jaw_open_deg = 18.0f; c.saliva_stimulation_01 = 0.72f; c.suggested_action_slug = "eat_bite";
      break;
    case SelfCareMicroPhase::WarmupStretchesOnMat: c.suggested_action_slug = "overhead_stretch"; break;
    case SelfCareMicroPhase::PullUpAndGymBallDrills:
      c.suggested_action_slug = (active_fixture_ == LifeFixtureId::GymBall) ? "backbend_bridge" : "pushup";
      break;
    case SelfCareMicroPhase::VerticalSplitAndCooldown: c.suggested_action_slug = "vertical_split"; break;
    case SelfCareMicroPhase::StoopAndPickUpGarment: c.crouch = true; c.suggested_action_slug = "garment_pick_up_floor"; break;
    case SelfCareMicroPhase::CarryGarmentToHamperOrWardrobe: c.suggested_action_slug = "garment_hold_carry"; break;
    case SelfCareMicroPhase::RelaxSeatedOnSofa: c.posture = bs::PosePreset::Sitting; c.suggested_action_slug = "sit_chair"; break;
    case SelfCareMicroPhase::NocturnalSleepCycle: c.posture = bs::PosePreset::LyingSupine; c.suggested_action_slug = "lie_supine"; break;
    case SelfCareMicroPhase::DiaphragmaticBreath478: c.suggested_action_slug = "deep_breath"; break;
    default: break;
  }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  c.arousal_composure_breathdown_01 = self_control_.arousal_composure_inhibition_01;
#endif
  command_ = c;
}

void AutonomousLifeEngine::append_log_entry(SelfCareActivityId act, const std::string& reason) {
  LifeRoomId room = (active_fixture_ != LifeFixtureId::None)
                             ? resolve_fixture_target(active_fixture_).room
                             : classify_room(world_pos_m_);
  if (act == SelfCareActivityId::GymnasticsWorkoutSession) room = LifeRoomId::LivingStudio;
  else if (act == SelfCareActivityId::TakeWarmShowerAndDry) room = LifeRoomId::Bathroom;
  activity_log_.push_back({
      telemetry_.total_sim_time_s, format_time_hhmm(drives_.time_of_day_s), act, room, control_mode_,
      reason, drives_.bladder_ml, drives_.hydration_01, drives_.oral_plaque_01, drives_.skin_sebum_ug_cm2,
      drives_.perineal_cleanliness_01, drives_.fatigue_01});
}

}  // namespace bs::scene
