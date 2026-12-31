// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Full 24-Hour Autonomous Living-Cycle AI, Self-Care Hygiene Mechanics & Executive
 * Self-Control / Inhibition Engine (`bs::scene`, C++20/C++23, strictly adults 18-95y).
 *
 * Self-contained module (STL + `core/body_params.h` only) exporting clean 1:1 POD
 * telemetry and action commands (`AutonomousActionCommand`, `SelfCareTelemetry`,
 * `HomeostaticDrives`, `ExecutiveSelfControlState`) designed to bind directly to
 * `ApartmentWorld`, `ApartmentLifeController`, `HumanActionController`, `WardrobeSystem`,
 * `OralSalivaSystem`, `PhysicalSebumField`, and `UrinaryFlowEngine`.
 *
 * Key subsystems:
 *   1. Dual Operating Modes (`LifeControlMode::AutonomousObserver` <->
 *      `LifeControlMode::ManualPlayerControl`) with seamless state-preserving handover.
 *   2. Real-World 1:1 Metric `10.0 m x 7.5 m x 2.80 m` Apartment Floor Plan &
 *      Doorway-Aware Room-to-Room Navigation (`ApartmentFloorPlan`).
 *   3. Complete Multi-Phase Daily-Life Self-Care Routine Catalog (`SelfCareActivityId`):
 *      - `BrushTeethAndRinse` (120 s quadrant brushing, mint foam, rinse, plaque -92%)
 *      - `IntimateBidetWash` (45-75 s warm 37 C directional rinse & dedicated towel dry)
 *      - `ToiletUrinate` & `ToiletDefecate` (Valsalva straining + chained bidet, flush & handwash)
 *      - `TakeWarmShowerAndDry` (undress to hamper, warm shower, towel dry, clean wardrobe outfit)
 *      - `WashFaceAndHands`, `BrushAndStyleHair`, `DrinkWaterGlass`, `PrepareAndEatMeal`,
 *        `GymnasticsWorkoutSession`, `TidyDroppedClothes`, `RestOnSofa`, `SleepInBed`,
 *        `SelfRegulateBreathAndPosture` (4-7-8 diaphragmatic breathing).
 *   4. Executive Self-Control & Inhibition (`ExecutiveSelfControlState`):
 *      - Voluntary bladder/bowel sphincter continence hold, urgency fidgeting, impulse
 *        resistance, social hygiene compliance, and (under BS_EDITION_FULL == 1)
 *        autonomic arousal composure breath-down regulation.
 *   5. Utility-Based Planner with Hysteresis + Fast 24-Hour Timeline Simulator.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/body_params.h"

namespace bs::scene {

// ============================================================================
// 1. Canonical Modes, Rooms, Fixtures, Activities & Micro-Phases
// ============================================================================

/// Dual control modes supporting autonomous observation and seamless manual player takeover.
enum class LifeControlMode : uint8_t {
  AutonomousObserver = 0u,
  ManualPlayerControl = 1u,
};

/// Canonical room zones within the 10.0 m x 7.5 m x 2.80 m residential apartment.
enum class LifeRoomId : uint8_t {
  LivingStudio = 0u,
  Kitchenette = 1u,
  Bedroom = 2u,
  Bathroom = 3u,
  Hallway = 4u,
};

/// Canonical apartment fixture targets used for autonomous navigation and self-care binding.
enum class LifeFixtureId : uint8_t {
  None = 0u,
  BathroomSink = 1u,
  WallMirror = 2u,
  Toilet = 3u,
  Shower = 4u,
  TowelRack = 5u,
  KitchenCounter = 6u,
  DiningTable = 7u,
  Sofa = 8u,
  GymnasticsMat = 9u,
  PullUpBar = 10u,
  GymBall = 11u,
  Bed = 12u,
  Wardrobe = 13u,
  LaundryHamper = 14u,
  FloorGarment = 15u,
};

/// Complete daily-life and self-care activity catalog.
enum class SelfCareActivityId : uint8_t {
  Idle = 0u,
  BrushTeethAndRinse = 1u,
  IntimateBidetWash = 2u,
  ToiletUrinate = 3u,
  ToiletDefecate = 4u,
  TakeWarmShowerAndDry = 5u,
  WashFaceAndHands = 6u,
  BrushAndStyleHair = 7u,
  DrinkWaterGlass = 8u,
  PrepareAndEatMeal = 9u,
  GymnasticsWorkoutSession = 10u,
  TidyDroppedClothes = 11u,
  RestOnSofa = 12u,
  SleepInBed = 13u,
  SelfRegulateBreathAndPosture = 14u,
};

inline constexpr size_t kSelfCareActivityCount = 15u;

/// Fine-grained biomechanical micro-phase inside an active self-care routine.
enum class SelfCareMicroPhase : uint8_t {
  None = 0u,
  NavigatingToFixture = 1u,
  PickUpToothbrushAndPaste = 2u,
  BrushUpperLowerQuadrants = 3u,
  SpitMintFoam = 4u,
  SipAndSwishRinseWater = 5u,
  SpitRinseAndWipeLips = 6u,
  LowerGarmentForHygiene = 7u,
  ApplyWarmBidetStream = 8u,
  PatDryWithBidetTowel = 9u,
  AdjustGarmentAfterHygiene = 10u,
  SitOnToiletSeat = 11u,
  ValsalvaStrainAndEvacuate = 12u,
  FlushToiletVortex = 13u,
  UndressToHamper = 14u,
  WarmShowerBodyAndHairWash = 15u,
  TowelDryBodyAndHair = 16u,
  DressCleanOutfitAtWardrobe = 17u,
  LatherAndRinseHandsFace = 18u,
  DryHandsFaceWithTowel = 19u,
  DetangleAndStyleHair = 20u,
  FillAndDrinkWaterGlass = 21u,
  PrepareFoodAtKitchenette = 22u,
  SitAndEatMeal = 23u,
  ChangeIntoActivewear = 24u,
  WarmupStretchesOnMat = 25u,
  PullUpAndGymBallDrills = 26u,
  VerticalSplitAndCooldown = 27u,
  StoopAndPickUpGarment = 28u,
  CarryGarmentToHamperOrWardrobe = 29u,
  RelaxSeatedOnSofa = 30u,
  NocturnalSleepCycle = 31u,
  DiaphragmaticBreath478 = 32u,
};

/// Escalating physiological continence alert levels driven by bladder and bowel distension.
enum class ContinenceAlertLevel : uint8_t {
  Calm = 0u,
  FirstUrge = 1u,
  StrongUrge = 2u,
  UrgentHold = 3u,
  CriticalOverflowRisk = 4u,
};

/// Semantic wardrobe outfit class mapped onto `bs::ClothingPreset` under edition rules.
enum class LifeOutfitKind : uint8_t {
  CasualHomewear = 0u,
  ActivewearSwimsuit = 1u,
  Sleepwear = 2u,
  TowelWrap = 3u,
  ShowerBareOrUnderwear = 4u,
};

/// Hair styling state synced with `BrushAndStyleHair` and workouts.
enum class HairStylingState : uint8_t {
  Loose = 0u,
  Ponytail = 1u,
};

// ============================================================================
// 2. Real-World 1:1 Metric Apartment Floor Plan (10.0 m x 7.5 m x 2.80 m)
// ============================================================================

/// Single navigable fixture station inside the apartment (Y-up meters).
struct ApartmentNavTarget {
  LifeFixtureId fixture = LifeFixtureId::None;
  LifeRoomId room = LifeRoomId::LivingStudio;
  std::array<float, 3> stand_pos_m{3.0f, 0.0f, 2.0f};
  std::array<float, 3> facing_dir{0.0f, 0.0f, 1.0f};
  float fixture_height_m = 0.85f;
};

/// Complete 1:1 metric `10.0 m x 7.5 m x 2.80 m` apartment floor plan and doorway anchors.
struct ApartmentFloorPlan {
  float width_x_m = 10.0f;
  float depth_z_m = 7.5f;
  float ceiling_height_y_m = 2.80f;
  float wall_clearance_m = 0.30f;

  // Room partition planes (X-Z floor plan):
  //   LivingStudio: X in [0.0, 6.2), Z in [0.0, 4.5)
  //   Kitchenette:  X in [6.2, 10.0], Z in [0.0, 4.5)
  //   Bedroom:      X in [0.0, 5.8), Z in [4.5, 7.5]
  //   Bathroom:     X in [5.8, 10.0], Z in [4.5, 7.5]
  float north_partition_z_m = 4.50f;
  float living_kitchen_split_x_m = 6.20f;
  float bedroom_bathroom_split_x_m = 5.80f;

  // Doorway waypoints preventing wall clipping during room transitions.
  std::array<float, 3> bedroom_door_m{2.60f, 0.0f, 4.50f};
  std::array<float, 3> bathroom_door_m{6.60f, 0.0f, 4.50f};
  std::array<float, 3> central_hall_hub_m{4.60f, 0.0f, 4.05f};

  // Fixture stations (all strictly inside [0.30..9.70] x [0.30..7.20] m).
  ApartmentNavTarget bathroom_sink{
      LifeFixtureId::BathroomSink, LifeRoomId::Bathroom, {7.60f, 0.0f, 6.45f}, {0.0f, 0.0f, 1.0f}, 0.85f};
  ApartmentNavTarget wall_mirror{
      LifeFixtureId::WallMirror, LifeRoomId::Bathroom, {7.60f, 0.0f, 6.40f}, {0.0f, 0.0f, 1.0f}, 1.45f};
  ApartmentNavTarget toilet{
      LifeFixtureId::Toilet, LifeRoomId::Bathroom, {9.05f, 0.0f, 6.55f}, {0.0f, 0.0f, -1.0f}, 0.42f};
  ApartmentNavTarget shower{
      LifeFixtureId::Shower, LifeRoomId::Bathroom, {9.05f, 0.0f, 5.25f}, {-1.0f, 0.0f, 0.0f}, 2.15f};
  ApartmentNavTarget towel_rack{
      LifeFixtureId::TowelRack, LifeRoomId::Bathroom, {8.15f, 0.0f, 5.35f}, {0.0f, 0.0f, 1.0f}, 1.35f};
  ApartmentNavTarget kitchen_counter{
      LifeFixtureId::KitchenCounter, LifeRoomId::Kitchenette, {8.75f, 0.0f, 1.35f}, {1.0f, 0.0f, 0.0f}, 0.90f};
  ApartmentNavTarget dining_table{
      LifeFixtureId::DiningTable, LifeRoomId::Kitchenette, {7.35f, 0.0f, 2.85f}, {1.0f, 0.0f, 0.0f}, 0.75f};
  ApartmentNavTarget sofa{
      LifeFixtureId::Sofa, LifeRoomId::LivingStudio, {1.75f, 0.0f, 1.35f}, {0.0f, 0.0f, 1.0f}, 0.46f};
  ApartmentNavTarget gymnastics_mat{
      LifeFixtureId::GymnasticsMat, LifeRoomId::LivingStudio, {3.35f, 0.0f, 2.25f}, {0.0f, 0.0f, 1.0f}, 0.02f};
  ApartmentNavTarget pull_up_bar{
      LifeFixtureId::PullUpBar, LifeRoomId::LivingStudio, {5.35f, 0.0f, 0.95f}, {0.0f, 0.0f, -1.0f}, 2.15f};
  ApartmentNavTarget gym_ball{
      LifeFixtureId::GymBall, LifeRoomId::LivingStudio, {4.20f, 0.0f, 3.05f}, {-1.0f, 0.0f, 0.0f}, 0.65f};
  ApartmentNavTarget bed{
      LifeFixtureId::Bed, LifeRoomId::Bedroom, {1.85f, 0.0f, 6.20f}, {0.0f, 0.0f, -1.0f}, 0.56f};
  ApartmentNavTarget wardrobe{
      LifeFixtureId::Wardrobe, LifeRoomId::Bedroom, {4.75f, 0.0f, 6.55f}, {0.0f, 0.0f, 1.0f}, 1.20f};
  ApartmentNavTarget laundry_hamper{
      LifeFixtureId::LaundryHamper, LifeRoomId::Bedroom, {5.20f, 0.0f, 5.15f}, {1.0f, 0.0f, 0.0f}, 0.62f};
};

/// Persistent garment item dropped onto the apartment floor awaiting autonomous/manual tidying.
struct DroppedGarmentRecord {
  uint32_t garment_id = 0u;
  std::array<float, 3> world_pos_m{3.60f, 0.0f, 2.40f};
  LifeRoomId room = LifeRoomId::LivingStudio;
  float soiled_01 = 0.70f;
  bool collected = false;
  std::string label = "CasualTop";
};

// ============================================================================
// 3. Homeostatic Drives, Executive Self-Control & Action Command Bridge
// ============================================================================

/// Live physiological homeostasis, fluid compartments, hygiene loads, and normalized drives.
struct HomeostaticDrives {
  // Adult anthropometrics (strictly clamped to [18.0, 95.0] years).
  float age_years = 23.0f;
  float height_m = 1.72f;
  bs::BiologicalSex sex = bs::BiologicalSex::Female;

  // Circadian clock and energy/sleep homeostasis.
  uint32_t day_index = 0u;
  float time_of_day_s = 23400.0f;          // 06:30 default morning start (0..86400 s)
  float circadian_sleep_pressure_01 = 0.12f;
  float fatigue_01 = 0.08f;                // [0..1] homeostatic sleep debt / physical tiredness
  float stress_01 = 0.10f;                 // [0..1] sympathetic autonomic stress load
  float heart_rate_bpm = 64.0f;            // Real-time HR (52..175 bpm)
  float core_temp_c = 36.85f;              // [36.2..38.8] C
  float vagal_tone_01 = 0.76f;             // [0..1] parasympathetic rest-and-digest tone

  // Hydration, renal ADH osmoregulation, and urinary bladder state.
  float hydration_01 = 0.70f;              // [0..1] systemic euhydration index
  float thirst_drive_01 = 0.28f;           // [0..1] normalized thirst drive
  float stomach_water_ml = 40.0f;          // Pending absorbed drinking water
  float urine_osmolarity_mosm_kg = 520.0f; // [120..1150] mOsm/kg
  float urine_production_ml_min = 0.95f;   // ADH-modulated renal production rate
  float bladder_capacity_ml = 480.0f;      // Functional adult capacity (age-modulated)
  float bladder_ml = 290.0f;               // Current intravesical volume (mL)
  float bladder_urge_01 = 0.42f;           // [0..1] normalized micturition urge

  // Nutrition, GI transit, and colonic/rectal stool state.
  float hunger_01 = 0.56f;                 // [0..1] normalized hunger drive
  float stomach_food_g = 0.0f;             // Current gastric solid meal load (g)
  float colonic_chyme_ml = 185.0f;         // Small-bowel / proximal colonic pool
  float rectal_capacity_ml = 260.0f;       // Adult rectal distension capacity (mL)
  float rectal_stool_ml = 155.0f;          // Current rectal stool bolus volume (mL)
  float bowel_urge_01 = 0.48f;             // [0..1] normalized defecation urge
  float time_since_meal_min = 480.0f;      // Minutes elapsed since last meal

  // Oral plaque biofilm, salivary freshness, and cutaneous/perineal hygiene.
  float oral_plaque_01 = 0.68f;            // [0..1] supragingival biofilm load
  float saliva_freshness_01 = 0.30f;       // [0..1] fresh mint/clean oral state
  float saliva_flow_ml_min = 0.42f;        // [0.15..3.2] mL/min salivary secretion rate
  float skin_sebum_ug_cm2 = 128.0f;        // T-zone / body lipid film mass (ug/cm^2)
  float body_sweat_residue_01 = 0.14f;     // [0..1] dried/wet eccrine sweat film
  float dandruff_load_01 = 0.22f;          // [0..1] scalp/hair corneocyte flake load
  float skin_wetness_01 = 0.0f;            // [0..1] surface water film (shower/sink)
  float hair_wetness_01 = 0.0f;            // [0..1] damp hair water retention
  float hair_untidiness_01 = 0.64f;        // [0..1] tangling / sleep disarray index
  float hand_residue_01 = 0.06f;           // [0..1] hand contact lipid/microbial residue
  float perineal_cleanliness_01 = 0.88f;   // [0..1] perineal surface cleanliness
  float perineal_residue_ml = 0.35f;       // [0..12] mL sweat/post-toilet surface residue
  float bath_towel_moisture_ml = 0.0f;     // Cumulative water transferred to bath towel
  float bidet_towel_moisture_ml = 0.0f;    // Cumulative water transferred to dedicated bidet towel

  // Wardrobe, tidiness, and exercise drives.
  LifeOutfitKind worn_outfit = LifeOutfitKind::Sleepwear;
  HairStylingState hair_style = HairStylingState::Loose;
  float outfit_soiled_01 = 0.18f;          // [0..1] garment sweat/wear soiling
  float exercise_need_01 = 0.35f;          // [0..1] daily physical activity drive
  bool toilet_needs_flush = false;
  bool hands_need_wash = false;
  bool brushed_teeth_morning = false;
  bool brushed_teeth_evening = false;
  bool worked_out_today = false;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // FULL-edition reproductive/autonomic arousal coupling & mucosal secretion state.
  float arousal_01 = 0.0f;                 // [0..1] autonomic sexual arousal intensity
  float sustained_arousal_plateau_s = 0.0f;// [0..7200] s sustained plateau duration
  float mucosal_secretion_residue_ml = 0.0f; // [0..8] mL external mucosal secretion rinsed by bidet/shower
#endif
};

/// Prefrontal executive self-control, continence inhibition, and impulse resistance state.
struct ExecutiveSelfControlState {
  float self_control_capacity_01 = 0.92f;  // [0..1] prefrontal executive reserve
  bool voluntary_bladder_hold = false;     // Active external urethral sphincter inhibition
  bool voluntary_bowel_hold = false;       // Active external anal sphincter inhibition
  float bladder_sphincter_effort_01 = 0.0f;// [0..1] voluntary pelvic floor contraction effort
  float bowel_sphincter_effort_01 = 0.0f;  // [0..1] voluntary anal sphincter effort
  float urgency_posture_fidget_01 = 0.0f;  // [0..1] visible leg-cross/pelvic fidgeting under high urge
  ContinenceAlertLevel continence_alert = ContinenceAlertLevel::Calm;
  bool bladder_overflow_warning = false;   // True when pushed past extreme physiological capacity
  bool bowel_urgency_warning = false;

  // Non-continence impulse inhibition and hygiene compliance.
  float itch_impulse_01 = 0.0f;            // [0..1] cutaneous dry-skin/incision itch drive
  bool scratch_inhibited = false;          // True when actively resisting scratching impulse
  bool calm_breathing_engaged = false;     // Automatic slow-breath composure during pain/cold/high HR
  bool social_hygiene_enforced = true;     // Guarantees flush & handwash when capacity > 0.30

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // FULL-edition voluntary autonomic arousal composure regulation.
  float arousal_composure_inhibition_01 = 0.0f; // [0..1] active breath-down damping effort
  bool voluntary_arousal_breathdown_active = false;
#endif
};

/// Live 1:1 per-frame command bridge exported for scene, action, wardrobe, saliva, sebum & urology.
struct AutonomousActionCommand {
  LifeControlMode control_mode = LifeControlMode::AutonomousObserver;
  SelfCareActivityId active_activity = SelfCareActivityId::Idle;
  SelfCareMicroPhase micro_phase = SelfCareMicroPhase::None;
  float activity_progress_01 = 0.0f;
  float phase_progress_01 = 0.0f;

  // Navigation & locomotion bridge (ApartmentWorld + HumanActionController).
  LifeRoomId current_room = LifeRoomId::Bedroom;
  LifeRoomId target_room = LifeRoomId::Bedroom;
  LifeFixtureId target_fixture = LifeFixtureId::None;
  std::array<float, 3> world_position_m{1.85f, 0.0f, 6.20f};
  std::array<float, 3> target_position_m{1.85f, 0.0f, 6.20f};
  float heading_rad = 0.0f;
  float walk_speed_m_s = 0.0f;
  float move_forward_01 = 0.0f;
  float move_right_01 = 0.0f;
  bool crouch = false;
  bool sprint = false;
  bs::PosePreset posture = bs::PosePreset::Standing;
  const char* suggested_action_slug = "idle_breathe";
  float urgency_fidget_weight_01 = 0.0f;

  // Toothbrush / hair / manual-dexterity kinematics.
  float wrist_brush_oscillation_hz = 0.0f;
  float wrist_brush_phase_rad = 0.0f;

  // Wardrobe & garment bridge (WardrobeSystem + GarmentInteractionController).
  LifeOutfitKind desired_outfit = LifeOutfitKind::Sleepwear;
  bs::ClothingPreset effective_clothing_preset = bs::ClothingPreset::CasualTshirtPants;
  HairStylingState hair_style = HairStylingState::Loose;
  bool garment_lowered_for_toilet_or_bidet = false;
  bool undress_to_hamper_active = false;
  bool dress_clean_outfit_active = false;
  bool carrying_dropped_garment = false;

  // Oral saliva bridge (OralSalivaSystem).
  float jaw_open_deg = 0.0f;
  float saliva_stimulation_01 = 0.15f;
  bool mint_foam_active = false;
  bool spit_pulse_active = false;
  bool swallow_pulse_active = false;

  // Skin sebum & dandruff bridge (PhysicalSebumField + DandruffFlakeSystem).
  bool apply_facial_surfactant_wash = false;
  bool apply_full_body_shower_wash = false;
  bool apply_hair_brush_detangle = false;
  float sebum_strip_rate_per_s = 0.0f;
  float dandruff_strip_rate_per_s = 0.0f;

  // Bathroom, urinary, GI & kitchen smart-fixture bridge (ApartmentLifeController + UrinaryFlowEngine).
  bool sit_on_toilet = false;
  bool relax_urinary_sphincter = false;
  bool relax_anal_sphincter = false;
  float valsalva_p_abd_cmh2o = 0.0f;
  bool trigger_toilet_flush = false;
  bool bidet_stream_active = false;
  float bidet_water_temp_c = 37.0f;
  float bidet_flow_ml_s = 0.0f;
  bool bidet_towel_pat_dry_active = false;
  bool shower_water_on = false;
  float shower_water_temp_c = 38.5f;
  bool sink_faucet_on = false;
  bool bath_towel_drying_active = false;
  bool drinking_glass_active = false;
  bool eating_meal_active = false;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float arousal_composure_breathdown_01 = 0.0f;
#endif
};

/// Cumulative self-care, hygiene, fluid, and compliance telemetry.
struct SelfCareTelemetry {
  double total_sim_time_s = 0.0;
  double total_distance_walked_m = 0.0;

  uint32_t toilet_urinate_count = 0u;
  uint32_t toilet_defecate_count = 0u;
  uint32_t toilet_total_visits = 0u;
  uint32_t toilet_flush_count = 0u;
  uint32_t intimate_bidet_wash_count = 0u;
  uint32_t wash_face_and_hands_count = 0u;
  uint32_t post_toilet_handwash_count = 0u;
  uint32_t brush_teeth_count = 0u;
  uint32_t shower_and_dry_count = 0u;
  uint32_t brush_and_style_hair_count = 0u;
  uint32_t water_glasses_drunk = 0u;
  uint32_t meals_eaten = 0u;
  uint32_t workouts_completed = 0u;
  uint32_t garments_tidied_count = 0u;
  uint32_t sofa_rest_sessions = 0u;
  uint32_t breath_regulation_sessions = 0u;
  uint32_t sleep_sessions_completed = 0u;
  uint32_t scratch_impulses_resisted = 0u;
  uint32_t mode_switch_count = 0u;

  float total_sleep_hours = 0.0f;
  float total_water_drunk_ml = 0.0f;
  float total_urine_voided_ml = 0.0f;
  float total_stool_evacuated_ml = 0.0f;
  float involuntary_leaked_urine_ml = 0.0f;
  float tap_water_used_ml = 0.0f;
  float bidet_water_used_ml = 0.0f;
  float shower_water_used_l = 0.0f;

  // Min/max tracking for clinical & behavioral verification.
  float min_hydration_observed_01 = 1.0f;
  float max_oral_plaque_observed_01 = 0.0f;
  float min_oral_plaque_after_brush_01 = 1.0f;
  float max_perineal_cleanliness_observed_01 = 0.0f;
  float peak_bladder_ml_observed = 0.0f;
  float handwash_compliance_01 = 1.0f;
  float flush_compliance_01 = 1.0f;
};

/// Chronological entry recorded whenever Hannah begins a new daily-life activity.
struct DailyActivityLogEntry {
  double sim_time_s = 0.0;
  std::string timestamp_hhmm = "06:30";
  SelfCareActivityId activity = SelfCareActivityId::Idle;
  LifeRoomId room = LifeRoomId::Bedroom;
  LifeControlMode control_mode = LifeControlMode::AutonomousObserver;
  std::string reason;
  float bladder_ml = 0.0f;
  float hydration_01 = 0.0f;
  float oral_plaque_01 = 0.0f;
  float sebum_ug_cm2 = 0.0f;
  float perineal_cleanliness_01 = 0.0f;
  float fatigue_01 = 0.0f;
};

/// Live manual WASD / hotkey / self-care override input packet.
struct ManualControlInput {
  float move_forward = 0.0f;               // [-1, +1] W/S
  float move_right = 0.0f;                 // [-1, +1] D/A
  float turn_yaw_rad_s = 0.0f;             // [-4, +4] rad/s yaw turn rate
  bool sprint = false;
  bool crouch = false;
  bool walk_slow = false;
  bool trigger_activity = false;
  SelfCareActivityId requested_activity = SelfCareActivityId::Idle;
  bool auto_approach_fixture = true;
  bool cancel_activity = false;
  bool manual_hold_continence = false;     // Explicit manual override to hold continence
  float manual_valsalva_effort_01 = 0.0f;  // [0..1] explicit manual straining assist
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  bool manual_arousal_breathdown = false;
#endif
};

/// Initialization configuration for `AutonomousLifeEngine`.
struct AutonomousLifeConfig {
  bs::BodyGenome genome{};
  ApartmentFloorPlan floor_plan{};
  LifeControlMode initial_mode = LifeControlMode::AutonomousObserver;
  float start_time_of_day_hours = 6.5f;    // 06:30 morning wake-up default
  bool enable_post_urination_bidet = true; // Routine warm bidet hygiene after toilet visits
  float initial_hydration_01 = 0.72f;
  float initial_bladder_ml = 285.0f;       // Natural morning bladder load on waking
  float initial_rectal_stool_ml = 155.0f;  // Natural morning bowel load on waking
  float initial_oral_plaque_01 = 0.68f;    // Overnight plaque buildup before morning brush
  float initial_skin_sebum_ug_cm2 = 128.0f;
  float initial_fatigue_01 = 0.08f;        // Freshly rested upon waking at 06:30
  float initial_hunger_01 = 0.56f;
  float initial_self_control_01 = 0.94f;
  bool spawn_initial_dropped_garment = false;
};

// ============================================================================
// 4. String & Formatting Helpers
// ============================================================================

[[nodiscard]] const char* life_control_mode_name(LifeControlMode mode) noexcept;
[[nodiscard]] const char* life_room_name(LifeRoomId room) noexcept;
[[nodiscard]] const char* life_fixture_name(LifeFixtureId fixture) noexcept;
[[nodiscard]] const char* self_care_activity_name(SelfCareActivityId activity) noexcept;
[[nodiscard]] const char* micro_phase_name(SelfCareMicroPhase phase) noexcept;
[[nodiscard]] const char* continence_alert_name(ContinenceAlertLevel level) noexcept;
[[nodiscard]] std::string format_time_hhmm(float time_of_day_s);

// ============================================================================
// 5. AutonomousLifeEngine
// ============================================================================

/// Full 24-hour autonomous living-cycle AI, self-care hygiene, and executive self-control engine.
class AutonomousLifeEngine {
 public:
  explicit AutonomousLifeEngine(const AutonomousLifeConfig& config = {});

  /// Resets all physiological, navigation, garment, self-control, and timeline state.
  void reset(const AutonomousLifeConfig& config);

  /// Replaces the active apartment floor plan (clamped safely inside 1:1 metric bounds).
  void set_floor_plan(const ApartmentFloorPlan& plan) noexcept;

  /// Seamlessly switches between `AutonomousObserver` and `ManualPlayerControl` without state reset.
  void set_control_mode(LifeControlMode mode) noexcept;

  /// Applies live WASD / hotkey input; auto-switches from autonomous to manual on active input.
  void override_with_manual_input(const ManualControlInput& input);

  /// Directly starts a self-care routine in manual mode (with optional auto-walk to target fixture).
  bool trigger_manual_activity(SelfCareActivityId activity, bool auto_approach_fixture = true);

  /// Cleanly cancels the currently active activity without resetting physiological state.
  void cancel_active_activity() noexcept;

  /// Advances physiology, executive self-control, planning, navigation, and self-care by `dt_s`.
  void step(float dt_s);

  /// Fast-forwards `hours` of simulated living time at `dt_step_s` resolution, recording the timeline.
  void simulate_hours(float hours, float dt_step_s = 1.0f);

  // --- World & Physiological State Injection / Synchronization Helpers ---

  /// Drops a garment onto the apartment floor (clamped to walkable interior) for tidying AI.
  uint32_t drop_garment_on_floor(
      const std::array<float, 3>& world_pos_m,
      float soiled_01 = 0.75f,
      std::string label = "CasualTop");

  /// Blocks or unblocks physical toilet access (e.g., locked bathroom or manual hold stress test).
  void set_toilet_access_blocked(bool blocked) noexcept { toilet_access_blocked_ = blocked; }
  [[nodiscard]] bool toilet_access_blocked() const noexcept { return toilet_access_blocked_; }

  /// Direct physiological setters for integration sync and deterministic testing.
  void set_bladder_volume_ml(float volume_ml) noexcept;
  void set_rectal_stool_ml(float volume_ml) noexcept;
  void set_oral_plaque_01(float plaque_01) noexcept;
  void set_perineal_state(float cleanliness_01, float residue_ml) noexcept;
  void set_skin_hygiene_state(float sebum_ug_cm2, float sweat_01, float dandruff_01) noexcept;
  void set_itch_impulse_01(float itch_01) noexcept;
  void set_stress_01(float stress_01) noexcept;
  void set_fatigue_01(float fatigue_01) noexcept;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  void set_autonomic_arousal_01(float arousal_01, float plateau_s = 0.0f) noexcept;
  void set_mucosal_secretion_residue_ml(float residue_ml) noexcept;
#endif

  /// Classifies any world `(x, z)` position into its enclosing `LifeRoomId`.
  [[nodiscard]] LifeRoomId classify_room(const std::array<float, 3>& pos_m) const noexcept;

  /// Returns true iff `pos_m` lies strictly inside the apartment floor bounds `[0..width_x] x [0..depth_z]`.
  [[nodiscard]] bool is_inside_apartment_bounds(const std::array<float, 3>& pos_m) const noexcept;

  /// Returns the canonical fixture navigation station for `fixture`.
  [[nodiscard]] ApartmentNavTarget resolve_fixture_target(LifeFixtureId fixture) const noexcept;

  // --- Read-Only State Accessors ---

  [[nodiscard]] LifeControlMode control_mode() const noexcept { return control_mode_; }
  [[nodiscard]] const bs::BodyGenome& genome() const noexcept { return genome_; }
  [[nodiscard]] const ApartmentFloorPlan& floor_plan() const noexcept { return floor_plan_; }
  [[nodiscard]] const HomeostaticDrives& drives() const noexcept { return drives_; }
  [[nodiscard]] const ExecutiveSelfControlState& self_control() const noexcept { return self_control_; }
  [[nodiscard]] const AutonomousActionCommand& action_command() const noexcept { return command_; }
  [[nodiscard]] const SelfCareTelemetry& telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] const std::vector<DailyActivityLogEntry>& activity_log() const noexcept {
    return activity_log_;
  }
  [[nodiscard]] const std::vector<DroppedGarmentRecord>& dropped_garments() const noexcept {
    return dropped_garments_;
  }
  [[nodiscard]] size_t pending_dropped_garment_count() const noexcept;

 private:
  struct PendingChainEntry {
    SelfCareActivityId activity = SelfCareActivityId::Idle;
    bool quick_post_toilet_handwash = false;
    std::string reason;
  };

  void step_single(float dt_s);
  void update_circadian_and_homeostasis(float dt_s) noexcept;
  void update_executive_self_control(float dt_s) noexcept;
  void update_manual_locomotion(float dt_s) noexcept;
  void evaluate_autonomous_planner();
  [[nodiscard]] float score_activity_utility(
      SelfCareActivityId activity,
      const char*& out_reason) const noexcept;
  [[nodiscard]] bool can_preempt_current_activity(
      SelfCareActivityId candidate,
      float candidate_utility) const noexcept;

  void begin_activity(
      SelfCareActivityId activity,
      const std::string& reason,
      bool quick_post_toilet_handwash = false,
      bool auto_approach = true);
  void enter_phase(SelfCareMicroPhase phase, float duration_s) noexcept;
  void navigate_to_fixture(LifeFixtureId fixture);
  void enter_arrival_phase() noexcept;
  void finish_current_activity();
  void step_active_activity(float dt_s);

  void build_route_to_point(const std::array<float, 3>& dest_m);
  bool step_navigation_along_route(float dt_s, float speed_m_s) noexcept;
  void clamp_position_to_apartment(std::array<float, 3>& pos_m) const noexcept;
  void emit_action_command_snapshot(float dt_s) noexcept;
  void append_log_entry(SelfCareActivityId activity, const std::string& reason);
  [[nodiscard]] float activity_cooldown_remaining_s(SelfCareActivityId activity) const noexcept;
  [[nodiscard]] int find_nearest_uncollected_garment() const noexcept;
  [[nodiscard]] bs::ClothingPreset resolve_outfit_clothing(LifeOutfitKind outfit) const noexcept;

  AutonomousLifeConfig config_{};
  bs::BodyGenome genome_{};
  ApartmentFloorPlan floor_plan_{};
  LifeControlMode control_mode_ = LifeControlMode::AutonomousObserver;

  HomeostaticDrives drives_{};
  ExecutiveSelfControlState self_control_{};
  AutonomousActionCommand command_{};
  SelfCareTelemetry telemetry_{};

  // Active routine execution state.
  SelfCareActivityId active_activity_ = SelfCareActivityId::Idle;
  SelfCareMicroPhase active_phase_ = SelfCareMicroPhase::None;
  LifeFixtureId active_fixture_ = LifeFixtureId::None;
  float activity_elapsed_s_ = 0.0f;
  float activity_target_duration_s_ = 0.0f;
  float phase_elapsed_s_ = 0.0f;
  float phase_target_duration_s_ = 0.0f;
  bool quick_handwash_mode_ = false;
  bool active_garment_lowered_ = false;
  bool active_evacuation_started_ = false;
  bool active_flush_triggered_ = false;
  bool active_workout_clothes_changed_ = false;
  bool active_shower_undressed_ = false;
  bool active_shower_dried_ = false;
  bool active_garment_picked_up_ = false;
  int active_garment_index_ = -1;
  float sleep_bout_elapsed_s_ = 0.0f;
  float active_utility_score_ = 0.0f;
  float planner_recheck_timer_s_ = 0.0f;

  // Deterministic follow-up hygiene chain (e.g., Toilet -> Bidet -> Handwash).
  std::vector<PendingChainEntry> pending_chain_;
  std::array<float, kSelfCareActivityCount> activity_cooldowns_s_{};

  // Navigation & world pose state.
  std::array<float, 3> world_pos_m_{1.85f, 0.0f, 6.20f};
  float heading_rad_ = 0.0f;
  float walk_speed_m_s_ = 0.0f;
  std::vector<std::array<float, 3>> nav_waypoints_;
  size_t nav_waypoint_idx_ = 0u;
  bool nav_arrived_ = true;

  // Manual input & environment flags.
  ManualControlInput manual_input_{};
  bool manual_input_active_ = false;
  bool toilet_access_blocked_ = false;

  // Dropped garments & chronological timeline.
  uint32_t next_garment_id_ = 1u;
  std::vector<DroppedGarmentRecord> dropped_garments_;
  std::vector<DailyActivityLogEntry> activity_log_;
};

}  // namespace bs::scene
