// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Conscious Volitional Human Self-Regulation & Deliberate Action Engine
 * (`bs::scene::ConsciousSelfRegulationEngine`, C++20/C++23, strictly adults 18-95y).
 *
 * Models the full spectrum of conscious, intentional actions an adult human deliberately
 * chooses to perform to regulate their body, thermal micro-climate, posture, wounds,
 * grooming, hygiene, hydration, nutrition, anticipatory elimination, emotion/focus,
 * sleep hygiene, wardrobe, and (in BS_EDITION_FULL == 1 only) adult privacy/intimate
 * self-regulation.
 *
 * Design highlights:
 *   - 62 universal conscious volitional actions across 9 domains in CENSORED builds,
 *     and 65 distinct actions across 10 domains in FULL builds (strictly guarding
 *     adult intimate privacy actions under `#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)`).
 *   - Transparent deliberate appraisal & utility planner (`evaluate_conscious_options`,
 *     `choose_next_conscious_action`) reporting exact `reasoning_code`, `utility_score`,
 *     `target_room`, `target_fixture`, `required_posture`, `duration_s`, and explanation.
 *   - Dual operating support: Autonomous Observer multi-step conscious chains AND
 *     Manual/Assisted direct action triggering (`execute_conscious_action`).
 *   - Strict 1:1 SI & clinical units (`m`, `mL`, `deg C`, `s`, `lux`, `ug/cm^2`, `mmHg`,
 *     `bpm`, `ppm`) with direct POD bridge sync to `bs::scene::LivingCharacterState`,
 *     `SkinSurfaceBridgeState`, `OralSalivaBridgeState`, and `ToiletInteractionSession`.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/body_params.h"
#include "scene/apartment_life_interactions.h"

namespace bs::scene {

// ============================================================================
// 1. Conscious Domains, Action Catalog, Rooms, Fixtures, Postures & Reasons
// ============================================================================

/// High-level human volitional self-regulation domains.
enum class ConsciousRegDomain : uint8_t {
  ThermalComfort = 0u,
  BodyRecovery = 1u,
  MedicalFirstAid = 2u,
  GroomingHygiene = 3u,
  NutritionHydration = 4u,
  EliminationPlanning = 5u,
  MentalEmotional = 6u,
  SleepHygiene = 7u,
  MirrorWardrobe = 8u,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  IntimatePrivacy = 9u,
  Count = 10u,
#else
  Count = 9u,
#endif
};

inline constexpr size_t kConsciousRegDomainCount =
    static_cast<size_t>(ConsciousRegDomain::Count);

/// Complete catalog of distinct conscious volitional self-regulation actions.
enum class ConsciousActionId : uint8_t {
  // 1. Conscious Thermoregulation & Micro-Climate (9)
  OpenWindowVentilate = 0u,
  CloseWindowDraft = 1u,
  AdjustThermostatUp = 2u,
  AdjustThermostatDown = 3u,
  PutOnWarmLayer = 4u,
  RemoveOuterLayer = 5u,
  SplashColdWaterFace = 6u,
  TakeWarmRelaxShower = 7u,
  AdjustBedDuvet = 8u,

  // 2. Conscious Posture, Ergonomics & Musculoskeletal Self-Care (6)
  CorrectSlouchedPosture = 9u,
  DeskBreakWalkAndStretch = 10u,
  SelfMassageNeckOrCalves = 11u,
  FoamRollRecovery = 12u,
  ElevateLegsAgainstWall = 13u,
  WarmupBeforeGymnastics = 14u,

  // 3. Conscious First-Aid, Wound & Pain Self-Care (6)
  InspectSkinCutOrBruise = 15u,
  RinseWoundUnderTap = 16u,
  ApplyDirectGauzePressure = 17u,
  WrapCleanBandage = 18u,
  ProtectHealingWoundPosture = 19u,
  HydrateAndRestRecovery = 20u,

  // 4. Conscious Grooming, Skin, Oral, Hair, Nail & Hygiene Self-Care (18)
  BrushTeeth = 21u,
  FlossInterdental = 22u,
  MouthwashRinse = 23u,
  WashFaceWithCleanser = 24u,
  BlotOilyTZoneWithTissue = 25u,
  ApplyFaceMoisturizer = 26u,
  ApplyLipBalm = 27u,
  WashAndConditionHair = 28u,
  TowelAndDryHair = 29u,
  CombAndTiePonytail = 30u,
  CleanOuterEarGently = 31u,
  BlowNoseWithTissue = 32u,
  WipeEyesMorning = 33u,
  TrimAndFileNails = 34u,
  GroomShaveOrTrimBodyHair = 35u,
  IntimateBidetWash = 36u,
  WashHandsWithSoap = 37u,
  ChangeDampOrSweatyClothes = 38u,

  // 5. Conscious Hydration, Nutrition & Digestion (5)
  PreemptiveDrinkWater = 39u,
  MakeWarmTeaOrHydrate = 40u,
  EatBalancedMeal = 41u,
  EatLightPreWorkoutSnack = 42u,
  SitUprightAfterMeal = 43u,

  // 6. Conscious Anticipatory Elimination & Continence (4)
  PreemptiveToiletBeforeActivity = 44u,
  ConsciousPelvicFloorHold = 45u,
  RelaxAndStrainOnToilet = 46u,
  FlushAndSanitizeCheck = 47u,

  // 7. Conscious Breathing, Stress, Emotional & Focus Self-Regulation (7)
  BoxBreathing4444 = 48u,
  Breathing478Calm = 49u,
  GuidedMatMeditation = 50u,
  EyeRestWindowLook202020 = 51u,
  MoodLiftDanceOrMusic = 52u,
  CognitiveReappraisalPause = 53u,
  TidyFloorClothesAndRoom = 54u,

  // 8. Conscious Sleep Hygiene & Circadian Control (4)
  OpenCurtainsMorningDaylight = 55u,
  DimLightsEveningWindDown = 56u,
  CloseCurtainsForPrivacyOrSleep = 57u,
  SetAlarmAndGoToBed = 58u,

  // 9. Conscious Appearance & Mirror Self-Check (3)
  MirrorPostureAndAppearanceCheck = 59u,
  AdjustSlippingStrapsOrHem = 60u,
  SelectActivityAppropriateOutfit = 61u,

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // 10. Conscious Adult Privacy & Intimate Self-Regulation (3, FULL edition ONLY)
  VerifyRoomPrivacyDoorCurtains = 62u,
  PrivateArousalDownRegulate = 63u,
  PrivateIntimateResolutionAndWash = 64u,
  Count = 65u,
#else
  Count = 62u,
#endif
};

inline constexpr size_t kConsciousActionCount =
    static_cast<size_t>(ConsciousActionId::Count);

/// Apartment room zone target for executing a conscious self-regulation action.
enum class ConsciousRoomZone : uint8_t {
  CurrentRoom = 0u,
  LivingStudio = 1u,
  Kitchenette = 2u,
  Bedroom = 3u,
  Bathroom = 4u,
};

/// Apartment fixture or prop target used during a conscious self-regulation action.
enum class ConsciousFixtureTarget : uint8_t {
  None = 0u,
  Window = 1u,
  Thermostat = 2u,
  Wardrobe = 3u,
  BathroomSink = 4u,
  Shower = 5u,
  Bed = 6u,
  DeskChair = 7u,
  YogaMat = 8u,
  FoamRoller = 9u,
  StudioWall = 10u,
  FirstAidKit = 11u,
  Toilet = 12u,
  BidetHandShower = 13u,
  KitchenCounter = 14u,
  DiningTable = 15u,
  WallMirror = 16u,
  LightSwitch = 17u,
  Curtains = 18u,
  LaundryHamper = 19u,
  AudioSpeaker = 20u,
  RoomDoor = 21u,
};

/// Required ergonomic body posture for a conscious self-regulation action.
enum class ConsciousPostureTarget : uint8_t {
  Standing = 0u,
  Walking = 1u,
  SeatedUpright = 2u,
  SeatedToilet = 3u,
  StoopedOverSink = 4u,
  SupineMat = 5u,
  SupineLegsElevated = 6u,
  SupineBed = 7u,
  DynamicStretch = 8u,
};

/// Semantic clothing outfit category selected for thermal comfort or activity context.
enum class ConsciousOutfitKind : uint8_t {
  CasualDaywear = 0u,
  GymnasticsActivewear = 1u,
  WarmHoodieLounge = 2u,
  EveningLoungewear = 3u,
  Sleepwear = 4u,
  Swimsuit = 5u,
  TowelWrap = 6u,
};

/// Upcoming or active planned activity used for proactive anticipatory self-regulation.
enum class ConsciousPlannedActivity : uint8_t {
  None = 0u,
  Gymnastics = 1u,
  DeskWork = 2u,
  Sleep = 3u,
  MealTime = 4u,
  Relaxation = 5u,
  MorningRoutine = 6u,
};

/// Operating control mode supporting autonomous chains and direct manual triggers.
enum class ConsciousOperatingMode : uint8_t {
  AutonomousObserver = 0u,
  ManualAssisted = 1u,
};

/// Transparent reasoning code explaining why a conscious action was selected.
enum class ConsciousReasonCode : uint8_t {
  None = 0u,
  ActiveBleedingEmergency = 1u,
  WoundDebrisContamination = 2u,
  WoundNeedsSterileDressing = 3u,
  WoundClotProtection = 4u,
  SkinInjuryInspection = 5u,
  AcuteDizzinessOrFeverRecovery = 6u,
  RoomWarmOrStuffyAir = 7u,
  RoomChillyDraft = 8u,
  ThermostatColdAdjustment = 9u,
  ThermostatWarmAdjustment = 10u,
  ThermalColdPreemptiveLayer = 11u,
  ThermalWarmRemoveLayer = 12u,
  ThermalHeatOrVagalColdSplash = 13u,
  MuscularStiffnessWarmShower = 14u,
  BedMicroclimateAdjustment = 15u,
  SlouchedPostureCorrection = 16u,
  ProlongedSittingDecompression = 17u,
  NeckOrCalfTensionRelief = 18u,
  PostWorkoutDomsRecovery = 19u,
  VenousLegHeavinessRelief = 20u,
  PreGymnasticsMobilityWarmup = 21u,
  OralPlaqueAndFreshness = 22u,
  InterdentalHygieneCare = 23u,
  OralRinseRefresh = 24u,
  FacialSebumDeepCleanse = 25u,
  FacialSebumQuickBlot = 26u,
  SkinBarrierDrynessCare = 27u,
  LipDrynessProtection = 28u,
  ScalpSebumOrDandruffWash = 29u,
  WetHairDryingCare = 30u,
  HairDetangleOrWorkoutTie = 31u,
  OuterEarHygieneCare = 32u,
  NasalCongestionClearance = 33u,
  MorningEyeCrustWipe = 34u,
  NailLengthMaintenance = 35u,
  BodyHairGroomingChoice = 36u,
  IntimateBidetHygiene = 37u,
  HandSanitationHygiene = 38u,
  DampOrSweatyGarmentSwap = 39u,
  PreemptiveHydrationCare = 40u,
  WarmSoothingHydration = 41u,
  NutritionalEnergyMeal = 42u,
  PreWorkoutLightFuel = 43u,
  PostMealRefluxPrevention = 44u,
  PreActivityBladderClearance = 45u,
  ContinencePelvicFloorHold = 46u,
  EliminationToiletRelease = 47u,
  PostToiletSanitationCheck = 48u,
  AcuteStressBoxBreathing = 49u,
  EveningOrAnxiety478Breathing = 50u,
  CortisolVagalMatMeditation = 51u,
  ScreenEyeStrain202020Rest = 52u,
  LowMoodMusicActivation = 53u,
  StartleFrustrationReappraisal = 54u,
  VisualClutterFloorTidying = 55u,
  MorningCircadianDaylight = 56u,
  EveningMelatoninLightDimming = 57u,
  PrivacyOrSleepCurtains = 58u,
  BedtimeSleepInitiation = 59u,
  AppearancePostureMirrorCheck = 60u,
  GarmentFitStrapHemFix = 61u,
  ActivityOutfitSelection = 62u,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  PrivacyDoorCurtainCheck = 63u,
  PrivateArousalConsciousRedirect = 64u,
  PrivateIntimateResolutionCare = 65u,
#endif
  ManualUserCommand = 66u,
};

/// Static catalog metadata describing one conscious volitional self-regulation action.
struct ConsciousActionMetadata {
  ConsciousActionId id = ConsciousActionId::OpenWindowVentilate;
  ConsciousRegDomain domain = ConsciousRegDomain::ThermalComfort;
  const char* slug = "";
  const char* display_name = "";
  ConsciousRoomZone target_room = ConsciousRoomZone::CurrentRoom;
  ConsciousFixtureTarget target_fixture = ConsciousFixtureTarget::None;
  ConsciousPostureTarget required_posture = ConsciousPostureTarget::Standing;
  float default_duration_s = 30.0f;
  float repeat_cooldown_s = 600.0f;
  bool requires_privacy = false;
  bool medical_safety_priority = false;
  bool high_mechanical_stretch = false;
};

// ============================================================================
// 2. Personality, Micro-Climate, Physiology, Wound & Context State Structs
// ============================================================================

/// Individual dispositional preferences modulating conscious utility weights.
struct ConsciousPersonalityProfile {
  float hygiene_conscientiousness = 0.85f;  // [0..1]
  float fitness_habit = 0.82f;              // [0..1]
  float orderliness = 0.80f;                // [0..1]
  float thermal_sensitivity = 0.72f;        // [0..1]
  float mindfulness_habit = 0.75f;          // [0..1]
  float sleep_discipline = 0.80f;           // [0..1]
  float modesty_privacy_pref = 0.85f;       // [0..1]
};

/// Living apartment indoor micro-climate, lighting, curtains, and clutter state.
struct ApartmentEnvironmentState {
  float room_temp_c = 22.0f;             // deg C
  float outdoor_temp_c = 16.5f;          // deg C
  float thermostat_setpoint_c = 21.5f;   // deg C
  float room_co2_ppm = 520.0f;           // ppm (>950 ppm stuffy)
  float room_odor_01 = 0.08f;            // [0..1]
  float room_humidity_01 = 0.45f;        // [0..1]
  bool window_open = false;
  bool cold_draft_active = false;
  float indoor_light_lux = 320.0f;       // lux
  float outdoor_daylight_lux = 6500.0f;  // lux
  bool curtains_open = true;
  bool bed_duvet_pulled_up = false;
  bool alarm_set_for_morning = false;
  uint32_t floor_clothes_count = 0u;
  bool toilet_needs_flush_check = false;
  bool music_playing = false;
};

/// Cutaneous thermal comfort and active garment/layer state.
struct ThermalWardrobeState {
  float core_temp_c = 36.9f;                 // deg C
  float skin_temp_c = 33.2f;                 // deg C
  float thermal_discomfort_signed = 0.0f;    // [-1.0 cold .. +1.0 hot]
  bool wearing_warm_outer_layer = false;
  ConsciousOutfitKind current_outfit = ConsciousOutfitKind::CasualDaywear;
  float garment_wetness_01 = 0.0f;           // [0..1]
  float garment_sweat_odor_01 = 0.0f;        // [0..1]
  bool garment_strap_or_hem_misaligned = false;
  bool appearance_checked_recently = false;
};

/// Ergonomic posture, sitting load, muscle tension, DOMS, and warmup readiness.
struct MusculoskeletalRecoveryState {
  float posture_slouch_01 = 0.08f;           // [0..1]
  float continuous_sitting_min = 0.0f;       // min
  float screen_focus_min = 0.0f;             // min
  float eye_strain_01 = 0.05f;               // [0..1]
  float neck_calf_tension_01 = 0.10f;        // [0..1]
  float doms_01 = 0.08f;                     // [0..1] post-gymnastics soreness
  float venous_leg_heaviness_01 = 0.05f;     // [0..1]
  bool warmed_up_for_gymnastics = false;
  float warmup_readiness_01 = 0.0f;          // [0..1]
};

/// Acute cutaneous wound, bleeding, sterile MedicalGauze dressing, and pain state.
struct WoundFirstAidState {
  bool active_skin_cut = false;
  bool wound_inspected = false;
  float bleeding_ml_s = 0.0f;                // mL/s (>0.1 triggers direct gauze pressure)
  float total_blood_loss_ml = 0.0f;          // mL
  float wound_debris_01 = 0.0f;              // [0..1]
  float manual_tamponade_mmhg = 0.0f;        // mmHg (55 mmHg sustained direct pressure)
  float fibrin_clot_stability_01 = 1.0f;     // [0..1]
  bool clean_bandage_applied = false;        // Sterile MedicalGauze dressing applied
  float gauze_absorption_ml = 0.0f;          // mL residual ooze absorbed by gauze
  bool wound_posture_protected = false;      // Deliberate guarding of injured limb
  float pain_01 = 0.0f;                      // [0..1]
  float dizziness_01 = 0.0f;                 // [0..1]
  float fever_c_above_37 = 0.0f;             // deg C above 37.0 C
};

/// Oral, dermatologic, trichologic, nail, hand, and intimate hygiene state.
struct GroomingHygieneState {
  float oral_plaque_01 = 0.18f;              // [0..1]
  float interdental_debris_01 = 0.15f;       // [0..1]
  float breath_staleness_01 = 0.15f;         // [0..1]
  bool brushed_teeth_this_period = false;
  bool flossed_today = false;
  float forehead_sebum_ug_cm2 = 120.0f;      // ug/cm^2
  float skin_hydration_01 = 0.72f;           // [0..1]
  float lip_moisture_01 = 0.75f;             // [0..1]
  float scalp_oil_dandruff_01 = 0.15f;       // [0..1]
  float hair_wetness_01 = 0.0f;              // [0..1]
  float hair_tangle_01 = 0.12f;              // [0..1]
  bool hair_tied_ponytail = false;
  float outer_ear_wax_01 = 0.10f;            // [0..1]
  float nasal_mucus_01 = 0.08f;              // [0..1]
  float morning_eye_crust_01 = 0.0f;         // [0..1]
  float nail_overgrowth_01 = 0.15f;          // [0..1]
  float body_hair_groom_need_01 = 0.10f;     // [0..1]
  float skin_sweat_residue_01 = 0.10f;       // [0..1]
  float skin_wetness_01 = 0.0f;              // [0..1]
  float hand_contamination_01 = 0.10f;       // [0..1]
  float intimate_cleanliness_01 = 0.92f;     // [0..1]
  float intimate_moisture_residue_01 = 0.05f;// [0..1]
};

/// Hydration, gastric fullness, reflux risk, bladder, and bowel continence state.
struct MetabolicEliminationState {
  float hydration_01 = 0.70f;                // [0..1]
  float thirst_01 = 0.18f;                   // [0..1]
  float hunger_01 = 0.22f;                   // [0..1]
  float stomach_fullness_01 = 0.20f;         // [0..1]
  float time_since_meal_min = 120.0f;        // min
  float reflux_risk_01 = 0.0f;               // [0..1]
  float bladder_ml = 80.0f;                  // mL
  float bladder_capacity_ml = 450.0f;        // mL
  float bladder_urge_01 = 0.10f;             // [0..1]
  float rectal_stool_ml = 70.0f;             // mL
  float bowel_urge_01 = 0.12f;               // [0..1]
  float pelvic_floor_hold_effort_01 = 0.0f;  // [0..1]
  bool seated_on_toilet = false;
  bool voided_before_planned_activity = false;
};

/// Autonomic cardiovascular stress, mood valence, focus, and circadian sleep state.
struct MentalCircadianState {
  float heart_rate_bpm = 66.0f;              // bpm
  float sympathetic_stress_01 = 0.18f;       // [0..1]
  float vagal_tone_01 = 0.74f;               // [0..1]
  float cortisol_01 = 0.22f;                 // [0..1]
  float mood_valence_01 = 0.72f;             // [0..1]
  float acute_startle_frustration_01 = 0.0f; // [0..1]
  float fatigue_01 = 0.20f;                  // [0..1]
  float sleep_pressure_01 = 0.18f;           // [0..1]
  float melatonin_01 = 0.10f;                // [0..1]
  float morning_alertness_01 = 0.72f;        // [0..1]
  bool in_bed_sleeping = false;
};

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
/// Adult private intimate self-regulation state (compiled ONLY in BS_EDITION_FULL == 1).
struct PrivateIntimateState {
  float autonomic_arousal_01 = 0.0f;                 // [0..1]
  bool prefer_redirect_over_resolution = false;
  bool private_resolution_completed = false;
  bool post_resolution_wash_pending = false;
  float refractory_parasympathetic_rest_01 = 0.0f;   // [0..1]
};
#endif

/// Unified input and live simulation state for `ConsciousSelfRegulationEngine`.
struct ConsciousSelfRegState {
  // Adult subject profile (strictly clamped to [18.0, 95.0] years).
  float age_years = 23.0f;
  bs::BiologicalSex sex = bs::BiologicalSex::Female;
  float height_m = 1.74f;

  // Operating mode, clock, spatial location, and social privacy context.
  ConsciousOperatingMode operating_mode = ConsciousOperatingMode::AutonomousObserver;
  float time_of_day_hours = 14.0f;           // [0.0 .. 24.0)
  double sim_time_s = 0.0;                   // monotonic simulation seconds
  ConsciousRoomZone current_room = ConsciousRoomZone::LivingStudio;
  ConsciousPostureTarget current_posture = ConsciousPostureTarget::Standing;
  ConsciousPlannedActivity planned_activity = ConsciousPlannedActivity::None;
  bool others_present_or_visible = false;
  bool door_closed_private = false;
  bool privacy_verified = false;

  ApartmentEnvironmentState env{};
  ThermalWardrobeState thermal{};
  MusculoskeletalRecoveryState body{};
  WoundFirstAidState wound{};
  GroomingHygieneState grooming{};
  MetabolicEliminationState metabolic{};
  MentalCircadianState mental{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  PrivateIntimateState intimate{};
#endif
};

/// Initialization configuration for `ConsciousSelfRegulationEngine`.
struct ConsciousSelfRegConfig {
  bs::BodyGenome genome{};
  ConsciousPersonalityProfile personality{};
  ConsciousSelfRegState initial_state{};
  bool sync_subject_from_genome = true;
};

// ============================================================================
// 3. Appraisal, Deliberate Decision & Execution Outcome Structs
// ============================================================================

/// Transparent utility appraisal for one candidate conscious action.
struct ConsciousOptionEvaluation {
  ConsciousActionId action_id = ConsciousActionId::OpenWindowVentilate;
  ConsciousRegDomain domain = ConsciousRegDomain::ThermalComfort;
  ConsciousReasonCode reasoning_code = ConsciousReasonCode::None;
  float utility_score = 0.0f;
  float urgency_01 = 0.0f;
  float safety_bonus = 0.0f;
  float anticipation_bonus = 0.0f;
  float personality_weight = 1.0f;
  bool allowed_now = true;
  const char* blocked_reason = "";
  ConsciousRoomZone target_room = ConsciousRoomZone::CurrentRoom;
  ConsciousFixtureTarget target_fixture = ConsciousFixtureTarget::None;
  ConsciousPostureTarget required_posture = ConsciousPostureTarget::Standing;
  float duration_s = 0.0f;
};

/// Selected conscious volitional decision with full human-legible reasoning.
struct ConsciousDecision {
  bool has_action = false;
  ConsciousActionId action_id = ConsciousActionId::OpenWindowVentilate;
  ConsciousRegDomain domain = ConsciousRegDomain::ThermalComfort;
  ConsciousReasonCode reasoning_code = ConsciousReasonCode::None;
  float utility_score = 0.0f;
  float urgency_01 = 0.0f;
  ConsciousRoomZone target_room = ConsciousRoomZone::CurrentRoom;
  ConsciousFixtureTarget target_fixture = ConsciousFixtureTarget::None;
  ConsciousPostureTarget required_posture = ConsciousPostureTarget::Standing;
  float duration_s = 0.0f;
  bool medical_override = false;
  bool proactive_anticipation = false;
  std::string explanation;
};

/// Quantitative physiological & environmental outcome of executing one conscious action.
struct ConsciousActionOutcome {
  bool executed = false;
  bool manual_trigger = false;
  ConsciousActionId action_id = ConsciousActionId::OpenWindowVentilate;
  ConsciousRegDomain domain = ConsciousRegDomain::ThermalComfort;
  ConsciousReasonCode reasoning_code = ConsciousReasonCode::None;
  ConsciousRoomZone target_room = ConsciousRoomZone::CurrentRoom;
  ConsciousFixtureTarget target_fixture = ConsciousFixtureTarget::None;
  ConsciousPostureTarget required_posture = ConsciousPostureTarget::Standing;
  float duration_s = 0.0f;
  float utility_score = 0.0f;

  // Exact measured physiological & micro-climate state deltas.
  float delta_room_temp_c = 0.0f;
  float delta_skin_temp_c = 0.0f;
  float delta_bleeding_ml_s = 0.0f;
  float delta_sebum_ug_cm2 = 0.0f;
  float delta_heart_rate_bpm = 0.0f;
  float delta_stress_01 = 0.0f;
  float delta_hydration_01 = 0.0f;
  float delta_bladder_ml = 0.0f;
  float delta_intimate_cleanliness_01 = 0.0f;
  float delta_melatonin_01 = 0.0f;

  std::vector<ConsciousActionId> chained_followups;
  std::string summary;
};

// ============================================================================
// 4. Catalog Introspection & Formatting Utilities
// ============================================================================

[[nodiscard]] const char* conscious_domain_name(ConsciousRegDomain domain) noexcept;
[[nodiscard]] const char* conscious_action_slug(ConsciousActionId id) noexcept;
[[nodiscard]] const char* conscious_action_display_name(ConsciousActionId id) noexcept;
[[nodiscard]] const char* conscious_room_name(ConsciousRoomZone room) noexcept;
[[nodiscard]] const char* conscious_fixture_name(ConsciousFixtureTarget fixture) noexcept;
[[nodiscard]] const char* conscious_posture_name(ConsciousPostureTarget posture) noexcept;
[[nodiscard]] const char* conscious_outfit_name(ConsciousOutfitKind outfit) noexcept;
[[nodiscard]] const char* conscious_reason_name(ConsciousReasonCode code) noexcept;

/// Returns static metadata record for `id`.
[[nodiscard]] const ConsciousActionMetadata& conscious_action_metadata(
    ConsciousActionId id) noexcept;

/// Round-trip slug lookup; returns `std::nullopt` for unknown or edition-excluded slugs.
[[nodiscard]] std::optional<ConsciousActionId> find_conscious_action_by_slug(
    std::string_view slug) noexcept;

/// Lists all available conscious actions in the active edition (optionally filtered by domain).
[[nodiscard]] std::vector<ConsciousActionId> list_conscious_actions(
    std::optional<ConsciousRegDomain> domain = std::nullopt);

// ============================================================================
// 5. ConsciousSelfRegulationEngine
// ============================================================================

/// Conscious volitional human self-regulation planner and state-transition engine.
class ConsciousSelfRegulationEngine {
 public:
  explicit ConsciousSelfRegulationEngine(const ConsciousSelfRegConfig& config = {});

  /// Resets engine state, personality, cooldowns, and execution history.
  void reset(const ConsciousSelfRegConfig& config);

  /// Switches between AutonomousObserver and ManualAssisted operating modes.
  void set_operating_mode(ConsciousOperatingMode mode) noexcept;

  /// Updates the personality profile (clamps all weights to [0.0, 1.0]).
  void set_personality(const ConsciousPersonalityProfile& personality) noexcept;

  /// Replaces the full conscious state snapshot (strictly clamping age [18..95] and bounds).
  void set_state(const ConsciousSelfRegState& state) noexcept;

  /// Sets upcoming planned activity (e.g., Gymnastics, Sleep) and resets per-activity flags.
  void set_planned_activity(ConsciousPlannedActivity activity) noexcept;

  /// Clears action repeat cooldowns (useful after major scenario context jumps).
  void clear_cooldowns() noexcept;

  /// Evaluates and ranks ALL available conscious self-regulation options for current state.
  [[nodiscard]] std::vector<ConsciousOptionEvaluation> evaluate_conscious_options() const;

  /// Selects the single highest-utility allowable conscious action above `min_utility_threshold`.
  [[nodiscard]] ConsciousDecision choose_next_conscious_action(
      float min_utility_threshold = 0.25f) const;

  /// Executes a specific conscious action (works in both ManualAssisted and Autonomous modes).
  ConsciousActionOutcome execute_conscious_action(
      ConsciousActionId id,
      bool is_manual_trigger = true);

  /// Autonomously appraises, chooses, and executes the next conscious self-regulation action.
  ConsciousActionOutcome step_autonomous_conscious_action(
      float min_utility_threshold = 0.25f);

  /// Runs a deliberate multi-step autonomous conscious chain until drives stabilize or `max_steps`.
  std::vector<ConsciousActionOutcome> run_autonomous_conscious_chain(
      uint32_t max_steps = 8u,
      float min_utility_threshold = 0.25f);

  /// Advances gradual passive physiological/environmental drift between conscious actions.
  void advance_passive_drift_minutes(float dt_min) noexcept;

  /// Couples live physiological state FROM `ApartmentLifeController` POD bridge structs.
  void sync_from_apartment_life(
      const LivingCharacterState& character,
      const SkinSurfaceBridgeState& skin,
      const OralSalivaBridgeState& oral,
      const ToiletInteractionSession* toilet = nullptr) noexcept;

  /// Applies conscious self-regulation outcomes BACK INTO `ApartmentLifeController` POD structs.
  void apply_to_apartment_life(
      LivingCharacterState& character,
      SkinSurfaceBridgeState& skin,
      OralSalivaBridgeState& oral,
      ToiletInteractionSession* toilet = nullptr) const noexcept;

  // --- Read-Only & Controlled Accessors ---

  [[nodiscard]] const ConsciousSelfRegState& state() const noexcept { return state_; }
  [[nodiscard]] ConsciousSelfRegState& mutable_state() noexcept { return state_; }
  [[nodiscard]] const ConsciousPersonalityProfile& personality() const noexcept {
    return personality_;
  }
  [[nodiscard]] const std::vector<ConsciousActionOutcome>& history() const noexcept {
    return history_;
  }
  [[nodiscard]] uint32_t action_execution_count(ConsciousActionId id) const noexcept;

 private:
  static ConsciousSelfRegState sanitized_copy(const ConsciousSelfRegState& raw) noexcept;
  static ConsciousPersonalityProfile sanitized_personality(
      const ConsciousPersonalityProfile& raw) noexcept;
  void sanitize_state() noexcept;
  [[nodiscard]] ConsciousOptionEvaluation evaluate_single_option(
      const ConsciousSelfRegState& s,
      ConsciousActionId id) const noexcept;
  [[nodiscard]] bool is_on_cooldown(const ConsciousSelfRegState& s, ConsciousActionId id) const noexcept;
  [[nodiscard]] std::string build_decision_explanation(
      const ConsciousSelfRegState& s,
      const ConsciousOptionEvaluation& eval) const;

  ConsciousPersonalityProfile personality_{};
  ConsciousSelfRegState state_{};
  std::array<double, kConsciousActionCount> last_executed_time_s_{};
  std::array<uint32_t, kConsciousActionCount> execution_counts_{};
  std::vector<ConsciousActionOutcome> history_;
};

}  // namespace bs::scene
