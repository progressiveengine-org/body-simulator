// SPDX-License-Identifier: AGPL-3.0-only
#include "scene/conscious_self_regulation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace bs::scene {
namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : lo;
}
inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float clamp_adult_age_f(double age_years) noexcept {
  return static_cast<float>(std::clamp(std::isfinite(age_years) ? age_years : 23.0, 18.0, 95.0));
}
inline float wrap_hours_24(float h) noexcept {
  if (!std::isfinite(h)) return 14.0f;
  float r = std::fmod(h, 24.0f);
  return (r < 0.0f) ? (r + 24.0f) : r;
}
inline size_t action_index(ConsciousActionId id) noexcept {
  const size_t idx = static_cast<size_t>(id);
  return (idx < kConsciousActionCount) ? idx : 0u;
}
inline bool is_evening_wind_down(const ConsciousSelfRegState& s) noexcept {
  return s.time_of_day_hours >= 20.5f || s.time_of_day_hours < 4.5f ||
         s.planned_activity == ConsciousPlannedActivity::Sleep;
}
inline bool is_morning_window(const ConsciousSelfRegState& s) noexcept {
  return (s.time_of_day_hours >= 5.5f && s.time_of_day_hours <= 9.5f) ||
         s.planned_activity == ConsciousPlannedActivity::MorningRoutine;
}
inline bool has_unprotected_wound(const ConsciousSelfRegState& s) noexcept {
  return s.wound.active_skin_cut &&
         (s.wound.bleeding_ml_s > 0.05f || !s.wound.clean_bandage_applied ||
          !s.wound.wound_posture_protected);
}
inline ConsciousOutfitKind desired_outfit_for_state(const ConsciousSelfRegState& s) noexcept {
  if (s.planned_activity == ConsciousPlannedActivity::Gymnastics) {
    return ConsciousOutfitKind::GymnasticsActivewear;
  }
  if (s.planned_activity == ConsciousPlannedActivity::Sleep ||
      s.time_of_day_hours >= 21.5f || s.time_of_day_hours < 5.5f) {
    return ConsciousOutfitKind::Sleepwear;
  }
  if (s.planned_activity == ConsciousPlannedActivity::Relaxation) {
    return (s.env.room_temp_c < 20.0f) ? ConsciousOutfitKind::WarmHoodieLounge
                                       : ConsciousOutfitKind::EveningLoungewear;
  }
  return ConsciousOutfitKind::CasualDaywear;
}

// ============================================================================
// Static Action Catalog (1:1 aligned with ConsciousActionId enum order)
// ============================================================================

constexpr ConsciousActionMetadata make_meta(
    ConsciousActionId id, ConsciousRegDomain dom, const char* slug, const char* name,
    ConsciousRoomZone room, ConsciousFixtureTarget fix, ConsciousPostureTarget pos,
    float dur_s, float cd_s, bool priv = false, bool med = false, bool stretch = false) noexcept {
  return {id, dom, slug, name, room, fix, pos, dur_s, cd_s, priv, med, stretch};
}

using A = ConsciousActionId;
using D = ConsciousRegDomain;
using R = ConsciousRoomZone;
using F = ConsciousFixtureTarget;
using P = ConsciousPostureTarget;
using RC = ConsciousReasonCode;

constexpr std::array<ConsciousActionMetadata, kConsciousActionCount> kActionCatalog{{
    // 1. ThermalComfort (9)
    make_meta(A::OpenWindowVentilate, D::ThermalComfort, "open_window_ventilate", "Open Window to Ventilate Room", R::LivingStudio, F::Window, P::Standing, 20.0f, 900.0f),
    make_meta(A::CloseWindowDraft, D::ThermalComfort, "close_window_draft", "Close Window Against Cold Draft", R::LivingStudio, F::Window, P::Standing, 15.0f, 900.0f),
    make_meta(A::AdjustThermostatUp, D::ThermalComfort, "adjust_thermostat_up", "Adjust Thermostat Warmer", R::LivingStudio, F::Thermostat, P::Standing, 12.0f, 1200.0f),
    make_meta(A::AdjustThermostatDown, D::ThermalComfort, "adjust_thermostat_down", "Adjust Thermostat Cooler", R::LivingStudio, F::Thermostat, P::Standing, 12.0f, 1200.0f),
    make_meta(A::PutOnWarmLayer, D::ThermalComfort, "put_on_warm_layer", "Put On Warm Hoodie or Robe Layer", R::Bedroom, F::Wardrobe, P::Standing, 35.0f, 900.0f),
    make_meta(A::RemoveOuterLayer, D::ThermalComfort, "remove_outer_layer", "Remove Warm Outer Layer", R::CurrentRoom, F::Wardrobe, P::Standing, 20.0f, 900.0f),
    make_meta(A::SplashColdWaterFace, D::ThermalComfort, "splash_cold_water_face", "Splash Cold Water on Face", R::Bathroom, F::BathroomSink, P::StoopedOverSink, 30.0f, 600.0f),
    make_meta(A::TakeWarmRelaxShower, D::ThermalComfort, "take_warm_relax_shower", "Take Warm Relaxing Shower", R::Bathroom, F::Shower, P::Standing, 480.0f, 3600.0f, true),
    make_meta(A::AdjustBedDuvet, D::ThermalComfort, "adjust_bed_duvet", "Adjust Bed Duvet Micro-Climate", R::Bedroom, F::Bed, P::SupineBed, 12.0f, 600.0f),
    // 2. BodyRecovery (6)
    make_meta(A::CorrectSlouchedPosture, D::BodyRecovery, "correct_slouched_posture", "Consciously Correct Slouched Posture", R::CurrentRoom, F::DeskChair, P::SeatedUpright, 10.0f, 600.0f),
    make_meta(A::DeskBreakWalkAndStretch, D::BodyRecovery, "desk_break_walk_and_stretch", "Take Desk Break Walk and Spinal Stretch", R::LivingStudio, F::YogaMat, P::DynamicStretch, 180.0f, 1800.0f, false, false, true),
    make_meta(A::SelfMassageNeckOrCalves, D::BodyRecovery, "self_massage_neck_or_calves", "Self-Massage Tense Neck or Calves", R::LivingStudio, F::DeskChair, P::SeatedUpright, 120.0f, 1200.0f),
    make_meta(A::FoamRollRecovery, D::BodyRecovery, "foam_roll_recovery", "Foam Roll Sore Muscles on Studio Mat", R::LivingStudio, F::FoamRoller, P::SupineMat, 300.0f, 2400.0f, false, false, true),
    make_meta(A::ElevateLegsAgainstWall, D::BodyRecovery, "elevate_legs_against_wall", "Elevate Legs Against Wall for Venous Relief", R::LivingStudio, F::StudioWall, P::SupineLegsElevated, 360.0f, 2400.0f),
    make_meta(A::WarmupBeforeGymnastics, D::BodyRecovery, "warmup_before_gymnastics", "Perform Dynamic Mobility Warmup Before Gymnastics", R::LivingStudio, F::YogaMat, P::DynamicStretch, 300.0f, 1800.0f, false, false, true),
    // 3. MedicalFirstAid (6)
    make_meta(A::InspectSkinCutOrBruise, D::MedicalFirstAid, "inspect_skin_cut_or_bruise", "Inspect Skin Cut or Bruise", R::Bathroom, F::WallMirror, P::Standing, 25.0f, 300.0f, false, true),
    make_meta(A::RinseWoundUnderTap, D::MedicalFirstAid, "rinse_wound_under_tap", "Rinse Wound Debris Under Cool Tap Water", R::Bathroom, F::BathroomSink, P::StoopedOverSink, 45.0f, 180.0f, false, true),
    make_meta(A::ApplyDirectGauzePressure, D::MedicalFirstAid, "apply_direct_gauze_pressure", "Apply Sustained 55 mmHg Direct Gauze Tamponade", R::Bathroom, F::FirstAidKit, P::SeatedUpright, 90.0f, 30.0f, false, true),
    make_meta(A::WrapCleanBandage, D::MedicalFirstAid, "wrap_clean_bandage", "Wrap Clean Sterile MedicalGauze Bandage", R::Bathroom, F::FirstAidKit, P::SeatedUpright, 60.0f, 300.0f, false, true),
    make_meta(A::ProtectHealingWoundPosture, D::MedicalFirstAid, "protect_healing_wound_posture", "Guard Injured Limb Posture to Protect Clot", R::LivingStudio, F::DeskChair, P::SeatedUpright, 20.0f, 600.0f, false, true),
    make_meta(A::HydrateAndRestRecovery, D::MedicalFirstAid, "hydrate_and_rest_recovery", "Hydrate with Electrolytes and Rest", R::Bedroom, F::Bed, P::SupineBed, 600.0f, 1200.0f, false, true),
    // 4. GroomingHygiene (18)
    make_meta(A::BrushTeeth, D::GroomingHygiene, "brush_teeth", "Brush Teeth Across All Four Quadrants", R::Bathroom, F::BathroomSink, P::Standing, 120.0f, 3600.0f),
    make_meta(A::FlossInterdental, D::GroomingHygiene, "floss_interdental", "Floss Interdental Spaces Carefully", R::Bathroom, F::WallMirror, P::Standing, 60.0f, 7200.0f),
    make_meta(A::MouthwashRinse, D::GroomingHygiene, "mouthwash_rinse", "Swish Antiseptic Mouthwash Rinse", R::Bathroom, F::BathroomSink, P::StoopedOverSink, 35.0f, 3600.0f),
    make_meta(A::WashFaceWithCleanser, D::GroomingHygiene, "wash_face_with_cleanser", "Wash Face with Gentle Cleanser", R::Bathroom, F::BathroomSink, P::StoopedOverSink, 75.0f, 3600.0f),
    make_meta(A::BlotOilyTZoneWithTissue, D::GroomingHygiene, "blot_oily_tzone_with_tissue", "Blot Oily Forehead T-Zone with Tissue", R::Bathroom, F::WallMirror, P::Standing, 25.0f, 1800.0f),
    make_meta(A::ApplyFaceMoisturizer, D::GroomingHygiene, "apply_face_moisturizer", "Apply Barrier-Repair Face Moisturizer", R::Bathroom, F::WallMirror, P::Standing, 30.0f, 3600.0f),
    make_meta(A::ApplyLipBalm, D::GroomingHygiene, "apply_lip_balm", "Apply Hydrating Lip Balm", R::CurrentRoom, F::WallMirror, P::Standing, 12.0f, 1800.0f),
    make_meta(A::WashAndConditionHair, D::GroomingHygiene, "wash_and_condition_hair", "Wash and Condition Hair in Shower", R::Bathroom, F::Shower, P::Standing, 360.0f, 7200.0f, true),
    make_meta(A::TowelAndDryHair, D::GroomingHygiene, "towel_and_dry_hair", "Towel Blot and Dry Wet Hair", R::Bathroom, F::WallMirror, P::Standing, 180.0f, 1800.0f),
    make_meta(A::CombAndTiePonytail, D::GroomingHygiene, "comb_and_tie_ponytail", "Comb Hair and Tie Secure Ponytail", R::Bathroom, F::WallMirror, P::Standing, 65.0f, 1800.0f),
    make_meta(A::CleanOuterEarGently, D::GroomingHygiene, "clean_outer_ear_gently", "Clean Outer Auricle Gently with Soft Cloth", R::Bathroom, F::WallMirror, P::Standing, 35.0f, 7200.0f),
    make_meta(A::BlowNoseWithTissue, D::GroomingHygiene, "blow_nose_with_tissue", "Blow Nose Gently with Soft Tissue", R::CurrentRoom, F::None, P::Standing, 15.0f, 600.0f),
    make_meta(A::WipeEyesMorning, D::GroomingHygiene, "wipe_eyes_morning", "Wipe Morning Crust from Inner Canthus", R::Bathroom, F::BathroomSink, P::Standing, 15.0f, 3600.0f),
    make_meta(A::TrimAndFileNails, D::GroomingHygiene, "trim_and_file_nails", "Trim and File Fingernails Smooth", R::Bathroom, F::BathroomSink, P::SeatedUpright, 180.0f, 14400.0f),
    make_meta(A::GroomShaveOrTrimBodyHair, D::GroomingHygiene, "groom_shave_or_trim_body_hair", "Groom Shave or Trim Body Hair", R::Bathroom, F::Shower, P::Standing, 300.0f, 14400.0f, true),
    make_meta(A::IntimateBidetWash, D::GroomingHygiene, "intimate_bidet_wash", "Warm Hygienic Intimate Bidet Rinse and Pat Dry", R::Bathroom, F::BidetHandShower, P::SeatedToilet, 60.0f, 900.0f, true),
    make_meta(A::WashHandsWithSoap, D::GroomingHygiene, "wash_hands_with_soap", "Wash Hands Thoroughly with Soap", R::Bathroom, F::BathroomSink, P::Standing, 30.0f, 300.0f),
    make_meta(A::ChangeDampOrSweatyClothes, D::GroomingHygiene, "change_damp_or_sweaty_clothes", "Change Damp or Sweaty Clothes for Dry Outfit", R::Bedroom, F::Wardrobe, P::Standing, 90.0f, 1200.0f, true),
    // 5. NutritionHydration (5)
    make_meta(A::PreemptiveDrinkWater, D::NutritionHydration, "preemptive_drink_water", "Drink Water Glass Preemptively", R::Kitchenette, F::KitchenCounter, P::Standing, 35.0f, 900.0f),
    make_meta(A::MakeWarmTeaOrHydrate, D::NutritionHydration, "make_warm_tea_or_hydrate", "Brew and Sip Warm Herbal Tea", R::Kitchenette, F::KitchenCounter, P::SeatedUpright, 240.0f, 2400.0f),
    make_meta(A::EatBalancedMeal, D::NutritionHydration, "eat_balanced_meal", "Prepare and Eat Balanced Meal", R::Kitchenette, F::DiningTable, P::SeatedUpright, 900.0f, 5400.0f),
    make_meta(A::EatLightPreWorkoutSnack, D::NutritionHydration, "eat_light_pre_workout_snack", "Eat Light Pre-Workout Carbohydrate Snack", R::Kitchenette, F::KitchenCounter, P::Standing, 180.0f, 2400.0f),
    make_meta(A::SitUprightAfterMeal, D::NutritionHydration, "sit_upright_after_meal", "Remain Seated Upright Post-Meal to Prevent Reflux", R::LivingStudio, F::DiningTable, P::SeatedUpright, 300.0f, 1800.0f),
    // 6. EliminationPlanning (4)
    make_meta(A::PreemptiveToiletBeforeActivity, D::EliminationPlanning, "preemptive_toilet_before_activity", "Preemptively Void Bladder Before Activity or Bed", R::Bathroom, F::Toilet, P::SeatedToilet, 90.0f, 1800.0f, true),
    make_meta(A::ConsciousPelvicFloorHold, D::EliminationPlanning, "conscious_pelvic_floor_hold", "Engage Conscious Pelvic Floor Hold En Route to Toilet", R::Bathroom, F::Toilet, P::Walking, 20.0f, 180.0f),
    make_meta(A::RelaxAndStrainOnToilet, D::EliminationPlanning, "relax_and_strain_on_toilet", "Relax Pelvic Floor and Complete Toilet Elimination", R::Bathroom, F::Toilet, P::SeatedToilet, 150.0f, 600.0f, true),
    make_meta(A::FlushAndSanitizeCheck, D::EliminationPlanning, "flush_and_sanitize_check", "Flush Toilet and Verify Clean Sanitary State", R::Bathroom, F::Toilet, P::Standing, 15.0f, 180.0f),
    // 7. MentalEmotional (7)
    make_meta(A::BoxBreathing4444, D::MentalEmotional, "box_breathing_4444", "Practice 4-4-4-4 Box Breathing for Stress Reset", R::CurrentRoom, F::DeskChair, P::SeatedUpright, 128.0f, 900.0f),
    make_meta(A::Breathing478Calm, D::MentalEmotional, "breathing_478_calm", "Practice Slow 4-7-8 Vagal Calming Breath", R::Bedroom, F::Bed, P::SeatedUpright, 152.0f, 900.0f),
    make_meta(A::GuidedMatMeditation, D::MentalEmotional, "guided_mat_meditation", "Practice Guided Vagal Mat Meditation", R::LivingStudio, F::YogaMat, P::SupineMat, 600.0f, 3600.0f),
    make_meta(A::EyeRestWindowLook202020, D::MentalEmotional, "eye_rest_window_look_202020", "Rest Eyes Looking Through Distant Window (20-20-20)", R::LivingStudio, F::Window, P::Standing, 25.0f, 900.0f),
    make_meta(A::MoodLiftDanceOrMusic, D::MentalEmotional, "mood_lift_dance_or_music", "Play Uplifting Music and Sway or Dance", R::LivingStudio, F::AudioSpeaker, P::DynamicStretch, 240.0f, 2400.0f, false, false, true),
    make_meta(A::CognitiveReappraisalPause, D::MentalEmotional, "cognitive_reappraisal_pause", "Pause for Deliberate Cognitive Reappraisal", R::CurrentRoom, F::None, P::Standing, 45.0f, 900.0f),
    make_meta(A::TidyFloorClothesAndRoom, D::MentalEmotional, "tidy_floor_clothes_and_room", "Pick Up Floor Garments into Hamper or Wardrobe", R::Bedroom, F::LaundryHamper, P::Walking, 90.0f, 1800.0f),
    // 8. SleepHygiene (4)
    make_meta(A::OpenCurtainsMorningDaylight, D::SleepHygiene, "open_curtains_morning_daylight", "Open Curtains for Morning Circadian Daylight", R::Bedroom, F::Curtains, P::Standing, 15.0f, 7200.0f),
    make_meta(A::DimLightsEveningWindDown, D::SleepHygiene, "dim_lights_evening_wind_down", "Dim Bright Apartment Lights for Melatonin Wind-Down", R::LivingStudio, F::LightSwitch, P::Standing, 12.0f, 3600.0f),
    make_meta(A::CloseCurtainsForPrivacyOrSleep, D::SleepHygiene, "close_curtains_for_privacy_or_sleep", "Close Curtains for Evening Privacy and Sleep", R::Bedroom, F::Curtains, P::Standing, 15.0f, 3600.0f),
    make_meta(A::SetAlarmAndGoToBed, D::SleepHygiene, "set_alarm_and_go_to_bed", "Set Morning Alarm and Get Into Bed to Sleep", R::Bedroom, F::Bed, P::SupineBed, 45.0f, 7200.0f),
    // 9. MirrorWardrobe (3)
    make_meta(A::MirrorPostureAndAppearanceCheck, D::MirrorWardrobe, "mirror_posture_and_appearance_check", "Check Posture and Appearance in Wall Mirror", R::Bathroom, F::WallMirror, P::Standing, 25.0f, 3600.0f),
    make_meta(A::AdjustSlippingStrapsOrHem, D::MirrorWardrobe, "adjust_slipping_straps_or_hem", "Adjust Slipping Garment Straps or Hem", R::CurrentRoom, F::None, P::Standing, 10.0f, 600.0f),
    make_meta(A::SelectActivityAppropriateOutfit, D::MirrorWardrobe, "select_activity_appropriate_outfit", "Select Activity-Appropriate Outfit from Wardrobe", R::Bedroom, F::Wardrobe, P::Standing, 120.0f, 1800.0f, true),
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    // 10. IntimatePrivacy (3, FULL edition ONLY)
    make_meta(A::VerifyRoomPrivacyDoorCurtains, D::IntimatePrivacy, "verify_room_privacy_door_curtains", "Verify Closed Door and Curtains for Adult Privacy", R::Bedroom, F::RoomDoor, P::Standing, 20.0f, 900.0f),
    make_meta(A::PrivateArousalDownRegulate, D::IntimatePrivacy, "private_arousal_down_regulate", "Consciously Down-Regulate Arousal via Breath and Reset", R::Bathroom, F::BathroomSink, P::Standing, 90.0f, 1200.0f),
    make_meta(A::PrivateIntimateResolutionAndWash, D::IntimatePrivacy, "private_intimate_resolution_and_wash", "Private Adult Resolution Followed by Bidet Wash and Rest", R::Bedroom, F::Bed, P::SupineBed, 420.0f, 3600.0f, true),
#endif
}};

constexpr std::array<const char*, kConsciousRegDomainCount> kDomainNames{{
    "ThermalComfort", "BodyRecovery", "MedicalFirstAid", "GroomingHygiene", "NutritionHydration",
    "EliminationPlanning", "MentalEmotional", "SleepHygiene", "MirrorWardrobe",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    "IntimatePrivacy",
#endif
}};
constexpr std::array<const char*, 5u> kRoomNames{{"CurrentRoom", "LivingStudio", "Kitchenette", "Bedroom", "Bathroom"}};
constexpr std::array<const char*, 22u> kFixtureNames{{
    "None", "Window", "Thermostat", "Wardrobe", "BathroomSink", "Shower", "Bed", "DeskChair",
    "YogaMat", "FoamRoller", "StudioWall", "FirstAidKit", "Toilet", "BidetHandShower",
    "KitchenCounter", "DiningTable", "WallMirror", "LightSwitch", "Curtains", "LaundryHamper",
    "AudioSpeaker", "RoomDoor",
}};
constexpr std::array<const char*, 9u> kPostureNames{{
    "Standing", "Walking", "SeatedUpright", "SeatedToilet", "StoopedOverSink",
    "SupineMat", "SupineLegsElevated", "SupineBed", "DynamicStretch",
}};
constexpr std::array<const char*, 7u> kOutfitNames{{
    "CasualDaywear", "GymnasticsActivewear", "WarmHoodieLounge",
    "EveningLoungewear", "Sleepwear", "Swimsuit", "TowelWrap",
}};
constexpr std::array<const char*,
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    66u
#else
    63u
#endif
> kReasonNames{{
    "None", "ActiveBleedingEmergency", "WoundDebrisContamination", "WoundNeedsSterileDressing",
    "WoundClotProtection", "SkinInjuryInspection", "AcuteDizzinessOrFeverRecovery",
    "RoomWarmOrStuffyAir", "RoomChillyDraft", "ThermostatColdAdjustment", "ThermostatWarmAdjustment",
    "ThermalColdPreemptiveLayer", "ThermalWarmRemoveLayer", "ThermalHeatOrVagalColdSplash",
    "MuscularStiffnessWarmShower", "BedMicroclimateAdjustment", "SlouchedPostureCorrection",
    "ProlongedSittingDecompression", "NeckOrCalfTensionRelief", "PostWorkoutDomsRecovery",
    "VenousLegHeavinessRelief", "PreGymnasticsMobilityWarmup", "OralPlaqueAndFreshness",
    "InterdentalHygieneCare", "OralRinseRefresh", "FacialSebumDeepCleanse", "FacialSebumQuickBlot",
    "SkinBarrierDrynessCare", "LipDrynessProtection", "ScalpSebumOrDandruffWash", "WetHairDryingCare",
    "HairDetangleOrWorkoutTie", "OuterEarHygieneCare", "NasalCongestionClearance",
    "MorningEyeCrustWipe", "NailLengthMaintenance", "BodyHairGroomingChoice", "IntimateBidetHygiene",
    "HandSanitationHygiene", "DampOrSweatyGarmentSwap", "PreemptiveHydrationCare",
    "WarmSoothingHydration", "NutritionalEnergyMeal", "PreWorkoutLightFuel", "PostMealRefluxPrevention",
    "PreActivityBladderClearance", "ContinencePelvicFloorHold", "EliminationToiletRelease",
    "PostToiletSanitationCheck", "AcuteStressBoxBreathing", "EveningOrAnxiety478Breathing",
    "CortisolVagalMatMeditation", "ScreenEyeStrain202020Rest", "LowMoodMusicActivation",
    "StartleFrustrationReappraisal", "VisualClutterFloorTidying", "MorningCircadianDaylight",
    "EveningMelatoninLightDimming", "PrivacyOrSleepCurtains", "BedtimeSleepInitiation",
    "AppearancePostureMirrorCheck", "GarmentFitStrapHemFix", "ActivityOutfitSelection",
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    "PrivacyDoorCurtainCheck", "PrivateArousalConsciousRedirect", "PrivateIntimateResolutionCare",
#endif
}};

}  // namespace

// ============================================================================
// Catalog Introspection & Formatting Utilities
// ============================================================================

const char* conscious_domain_name(ConsciousRegDomain d) noexcept {
  const size_t i = static_cast<size_t>(d);
  return (i < kDomainNames.size()) ? kDomainNames[i] : "UnknownDomain";
}
const ConsciousActionMetadata& conscious_action_metadata(ConsciousActionId id) noexcept {
  return kActionCatalog[action_index(id)];
}
const char* conscious_action_slug(ConsciousActionId id) noexcept { return conscious_action_metadata(id).slug; }
const char* conscious_action_display_name(ConsciousActionId id) noexcept { return conscious_action_metadata(id).display_name; }

std::optional<ConsciousActionId> find_conscious_action_by_slug(std::string_view slug) noexcept {
  for (const auto& meta : kActionCatalog) {
    if (slug == meta.slug) return meta.id;
  }
  return std::nullopt;
}

std::vector<ConsciousActionId> list_conscious_actions(std::optional<ConsciousRegDomain> domain) {
  std::vector<ConsciousActionId> out;
  out.reserve(kConsciousActionCount);
  for (const auto& meta : kActionCatalog) {
    if (!domain.has_value() || meta.domain == *domain) out.push_back(meta.id);
  }
  return out;
}

const char* conscious_room_name(ConsciousRoomZone r) noexcept {
  const size_t i = static_cast<size_t>(r);
  return (i < kRoomNames.size()) ? kRoomNames[i] : "UnknownRoom";
}
const char* conscious_fixture_name(ConsciousFixtureTarget f) noexcept {
  const size_t i = static_cast<size_t>(f);
  return (i < kFixtureNames.size()) ? kFixtureNames[i] : "UnknownFixture";
}
const char* conscious_posture_name(ConsciousPostureTarget p) noexcept {
  const size_t i = static_cast<size_t>(p);
  return (i < kPostureNames.size()) ? kPostureNames[i] : "UnknownPosture";
}
const char* conscious_outfit_name(ConsciousOutfitKind o) noexcept {
  const size_t i = static_cast<size_t>(o);
  return (i < kOutfitNames.size()) ? kOutfitNames[i] : "UnknownOutfit";
}
const char* conscious_reason_name(ConsciousReasonCode code) noexcept {
  if (code == ConsciousReasonCode::ManualUserCommand) return "ManualUserCommand";
  const size_t i = static_cast<size_t>(code);
  return (i < kReasonNames.size()) ? kReasonNames[i] : "UnknownReason";
}

// ============================================================================
// Engine Construction, Sanitization & Lifecycle
// ============================================================================

ConsciousSelfRegulationEngine::ConsciousSelfRegulationEngine(const ConsciousSelfRegConfig& config) {
  reset(config);
}

void ConsciousSelfRegulationEngine::reset(const ConsciousSelfRegConfig& config) {
  personality_ = sanitized_personality(config.personality);
  state_ = config.initial_state;
  if (config.sync_subject_from_genome) {
    state_.age_years = clamp_adult_age_f(config.genome.age_years);
    state_.sex = config.genome.sex;
    state_.height_m = clampf(static_cast<float>(config.genome.height_m), 1.35f, 2.25f);
  }
  sanitize_state();
  clear_cooldowns();
  execution_counts_.fill(0u);
  history_.clear();
}

void ConsciousSelfRegulationEngine::set_operating_mode(ConsciousOperatingMode mode) noexcept { state_.operating_mode = mode; }
void ConsciousSelfRegulationEngine::set_personality(const ConsciousPersonalityProfile& p) noexcept { personality_ = sanitized_personality(p); }
void ConsciousSelfRegulationEngine::set_state(const ConsciousSelfRegState& state) noexcept { state_ = sanitized_copy(state); }
void ConsciousSelfRegulationEngine::clear_cooldowns() noexcept { last_executed_time_s_.fill(-1.0e9); }
uint32_t ConsciousSelfRegulationEngine::action_execution_count(ConsciousActionId id) const noexcept { return execution_counts_[action_index(id)]; }

void ConsciousSelfRegulationEngine::set_planned_activity(ConsciousPlannedActivity activity) noexcept {
  if (state_.planned_activity != activity) {
    state_.planned_activity = activity;
    state_.metabolic.voided_before_planned_activity = false;
    if (activity == ConsciousPlannedActivity::Gymnastics) {
      state_.body.warmed_up_for_gymnastics = false;
      state_.body.warmup_readiness_01 = 0.0f;
    }
  }
}

ConsciousPersonalityProfile ConsciousSelfRegulationEngine::sanitized_personality(
    const ConsciousPersonalityProfile& raw) noexcept {
  ConsciousPersonalityProfile p = raw;
  p.hygiene_conscientiousness = clamp01(p.hygiene_conscientiousness);
  p.fitness_habit = clamp01(p.fitness_habit);
  p.orderliness = clamp01(p.orderliness);
  p.thermal_sensitivity = clamp01(p.thermal_sensitivity);
  p.mindfulness_habit = clamp01(p.mindfulness_habit);
  p.sleep_discipline = clamp01(p.sleep_discipline);
  p.modesty_privacy_pref = clamp01(p.modesty_privacy_pref);
  return p;
}

ConsciousSelfRegState ConsciousSelfRegulationEngine::sanitized_copy(
    const ConsciousSelfRegState& raw) noexcept {
  ConsciousSelfRegState s = raw;
  auto c01 = [](float& v) noexcept { v = clamp01(v); };
  auto cf = [](float& v, float lo, float hi) noexcept { v = clampf(v, lo, hi); };

  s.age_years = clamp_adult_age_f(static_cast<double>(s.age_years));
  cf(s.height_m, 1.35f, 2.25f);
  s.time_of_day_hours = wrap_hours_24(s.time_of_day_hours);
  s.sim_time_s = std::isfinite(s.sim_time_s) ? std::max(0.0, s.sim_time_s) : 0.0;

  cf(s.env.room_temp_c, 5.0f, 45.0f); cf(s.env.outdoor_temp_c, -30.0f, 48.0f);
  cf(s.env.thermostat_setpoint_c, 15.0f, 28.0f); cf(s.env.room_co2_ppm, 380.0f, 5000.0f);
  c01(s.env.room_odor_01); cf(s.env.room_humidity_01, 0.05f, 1.0f);
  cf(s.env.indoor_light_lux, 0.0f, 2000.0f); cf(s.env.outdoor_daylight_lux, 0.0f, 100000.0f);

  cf(s.thermal.core_temp_c, 34.0f, 41.5f); cf(s.thermal.skin_temp_c, 22.0f, 41.0f);
  cf(s.thermal.thermal_discomfort_signed, -1.0f, 1.0f);
  c01(s.thermal.garment_wetness_01); c01(s.thermal.garment_sweat_odor_01);

  c01(s.body.posture_slouch_01); cf(s.body.continuous_sitting_min, 0.0f, 720.0f);
  cf(s.body.screen_focus_min, 0.0f, 720.0f); c01(s.body.eye_strain_01);
  c01(s.body.neck_calf_tension_01); c01(s.body.doms_01);
  c01(s.body.venous_leg_heaviness_01); c01(s.body.warmup_readiness_01);

  cf(s.wound.bleeding_ml_s, 0.0f, 25.0f); cf(s.wound.total_blood_loss_ml, 0.0f, 2500.0f);
  c01(s.wound.wound_debris_01); cf(s.wound.manual_tamponade_mmhg, 0.0f, 180.0f);
  c01(s.wound.fibrin_clot_stability_01); cf(s.wound.gauze_absorption_ml, 0.0f, 500.0f);
  c01(s.wound.pain_01); c01(s.wound.dizziness_01); cf(s.wound.fever_c_above_37, 0.0f, 4.5f);

  c01(s.grooming.oral_plaque_01); c01(s.grooming.interdental_debris_01); c01(s.grooming.breath_staleness_01);
  cf(s.grooming.forehead_sebum_ug_cm2, 5.0f, 450.0f); c01(s.grooming.skin_hydration_01); c01(s.grooming.lip_moisture_01);
  c01(s.grooming.scalp_oil_dandruff_01); c01(s.grooming.hair_wetness_01); c01(s.grooming.hair_tangle_01);
  c01(s.grooming.outer_ear_wax_01); c01(s.grooming.nasal_mucus_01); c01(s.grooming.morning_eye_crust_01);
  c01(s.grooming.nail_overgrowth_01); c01(s.grooming.body_hair_groom_need_01); c01(s.grooming.skin_sweat_residue_01);
  c01(s.grooming.skin_wetness_01); c01(s.grooming.hand_contamination_01);
  c01(s.grooming.intimate_cleanliness_01); c01(s.grooming.intimate_moisture_residue_01);

  c01(s.metabolic.hydration_01); c01(s.metabolic.thirst_01); c01(s.metabolic.hunger_01);
  c01(s.metabolic.stomach_fullness_01); cf(s.metabolic.time_since_meal_min, 0.0f, 1440.0f); c01(s.metabolic.reflux_risk_01);
  cf(s.metabolic.bladder_capacity_ml, 250.0f, 750.0f); cf(s.metabolic.bladder_ml, 0.0f, s.metabolic.bladder_capacity_ml);
  c01(s.metabolic.bladder_urge_01); cf(s.metabolic.rectal_stool_ml, 0.0f, 400.0f);
  c01(s.metabolic.bowel_urge_01); c01(s.metabolic.pelvic_floor_hold_effort_01);

  cf(s.mental.heart_rate_bpm, 42.0f, 200.0f); c01(s.mental.sympathetic_stress_01); c01(s.mental.vagal_tone_01);
  c01(s.mental.cortisol_01); c01(s.mental.mood_valence_01); c01(s.mental.acute_startle_frustration_01);
  c01(s.mental.fatigue_01); c01(s.mental.sleep_pressure_01); c01(s.mental.melatonin_01); c01(s.mental.morning_alertness_01);

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  c01(s.intimate.autonomic_arousal_01); c01(s.intimate.refractory_parasympathetic_rest_01);
#endif
  return s;
}

void ConsciousSelfRegulationEngine::sanitize_state() noexcept { state_ = sanitized_copy(state_); }

bool ConsciousSelfRegulationEngine::is_on_cooldown(
    const ConsciousSelfRegState& s, ConsciousActionId id) const noexcept {
  const double elapsed = s.sim_time_s - last_executed_time_s_[action_index(id)];
  return elapsed >= 0.0 && elapsed < static_cast<double>(conscious_action_metadata(id).repeat_cooldown_s);
}

// ============================================================================
// Deliberate Appraisal & Utility Scoring Across All Conscious Domains
// ============================================================================

ConsciousOptionEvaluation ConsciousSelfRegulationEngine::evaluate_single_option(
    const ConsciousSelfRegState& s, ConsciousActionId id) const noexcept {
  const auto& meta = conscious_action_metadata(id);
  ConsciousOptionEvaluation e{};
  e.action_id = id;
  e.domain = meta.domain;
  e.target_room = meta.target_room;
  e.target_fixture = meta.target_fixture;
  e.required_posture = meta.required_posture;
  e.duration_s = meta.default_duration_s;

  if (meta.high_mechanical_stretch && has_unprotected_wound(s)) {
    e.allowed_now = false; e.blocked_reason = "unprotected_active_wound"; return e;
  }
  const bool active_bleed = s.wound.active_skin_cut && s.wound.bleeding_ml_s > 0.10f;
  if (is_on_cooldown(s, id) && !(id == A::ApplyDirectGauzePressure && active_bleed)) {
    e.allowed_now = false; e.blocked_reason = "recently_executed_cooldown"; return e;
  }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (id == A::PrivateIntimateResolutionAndWash && s.others_present_or_visible) {
    e.allowed_now = false; e.blocked_reason = "others_present_privacy_block"; return e;
  }
#endif

  const auto& p = personality_;
  const auto& env = s.env; const auto& th = s.thermal; const auto& bd = s.body;
  const auto& w = s.wound; const auto& gr = s.grooming; const auto& mb = s.metabolic;
  const auto& mn = s.mental;
  const bool evening = is_evening_wind_down(s);
  const bool morning = is_morning_window(s);
  const bool gym = (s.planned_activity == ConsciousPlannedActivity::Gymnastics);

  auto set_eval = [&](RC r, float urg, float base, float pw = 1.0f, float saf = 0.0f, float ant = 0.0f) {
    e.reasoning_code = r; e.urgency_01 = clamp01(urg); e.personality_weight = pw;
    e.safety_bonus = saf; e.anticipation_bonus = ant; e.utility_score = (base * pw) + saf + ant;
  };

  switch (id) {
    // 1. ThermalComfort
    case A::OpenWindowVentilate: if (!env.window_open) {
      const float heat = clamp01((env.room_temp_c - 24.5f) / 6.0f);
      const float co2 = clamp01((env.room_co2_ppm - 850.0f) / 700.0f);
      const float odor = clamp01((env.room_odor_01 - 0.35f) / 0.65f);
      const float cool = (env.outdoor_temp_c < env.room_temp_c - 1.0f) ? 1.0f : 0.45f;
      const float drv = std::max({heat * cool, co2, odor});
      if (drv > 0.12f) set_eval(RC::RoomWarmOrStuffyAir, 0.55f * heat + 0.45f * std::max(co2, odor),
          1.90f + 1.60f * drv + 0.55f * (heat * std::max(co2, odor)), 0.85f + 0.30f * p.thermal_sensitivity);
    } break;
    case A::CloseWindowDraft: if (env.window_open && (env.cold_draft_active || env.room_temp_c < 19.5f)) {
      const float u = std::max(clamp01((20.0f - env.room_temp_c) / 6.0f), env.cold_draft_active ? 0.65f : 0.0f);
      set_eval(RC::RoomChillyDraft, u, 2.00f + 1.35f * u, 0.85f + 0.30f * p.thermal_sensitivity);
    } break;
    case A::AdjustThermostatUp: if (env.room_temp_c < 19.5f && env.thermostat_setpoint_c < 22.0f && !env.window_open) {
      const float u = clamp01((20.0f - env.room_temp_c) / 6.0f);
      set_eval(RC::ThermostatColdAdjustment, u, 1.30f + 1.25f * u, 0.85f + 0.25f * p.thermal_sensitivity);
    } break;
    case A::AdjustThermostatDown: if (env.room_temp_c > 25.0f && env.thermostat_setpoint_c > 20.5f) {
      const float u = clamp01((env.room_temp_c - 24.5f) / 6.0f);
      set_eval(RC::ThermostatWarmAdjustment, u, 1.10f + 1.10f * u, 0.85f + 0.25f * p.thermal_sensitivity);
    } break;
    case A::PutOnWarmLayer: if (!th.wearing_warm_outer_layer && (env.room_temp_c < 19.5f || th.skin_temp_c < 32.1f || th.thermal_discomfort_signed < -0.30f)) {
      const float u = std::max({clamp01((20.0f - env.room_temp_c) / 5.5f), clamp01((32.5f - th.skin_temp_c) / 2.5f), clamp01(-th.thermal_discomfort_signed)});
      set_eval(RC::ThermalColdPreemptiveLayer, u, 1.75f + 1.40f * u, 0.85f + 0.30f * p.thermal_sensitivity);
    } break;
    case A::RemoveOuterLayer: if (th.wearing_warm_outer_layer && (env.room_temp_c >= 23.5f || th.skin_temp_c >= 34.1f || th.thermal_discomfort_signed >= 0.25f)) {
      const float u = std::max({clamp01((env.room_temp_c - 23.0f) / 6.0f), clamp01((th.skin_temp_c - 33.8f) / 2.2f), clamp01(th.thermal_discomfort_signed)});
      set_eval(RC::ThermalWarmRemoveLayer, u, 1.75f + 1.25f * u, 0.85f + 0.30f * p.thermal_sensitivity);
    } break;
    case A::SplashColdWaterFace: {
      const float drv = std::max({clamp01((th.skin_temp_c - 34.5f) / 2.0f), clamp01((mn.sympathetic_stress_01 - 0.38f) / 0.55f),
                                  morning ? clamp01((0.45f - mn.morning_alertness_01) / 0.45f) : 0.0f});
      if (drv > 0.14f) set_eval(RC::ThermalHeatOrVagalColdSplash, drv, 1.45f + 1.10f * drv, 0.85f + 0.25f * p.mindfulness_habit);
    } break;
    case A::TakeWarmRelaxShower: {
      const float drv = std::max(clamp01((gr.skin_sweat_residue_01 - 0.45f) / 0.55f), (th.skin_temp_c < 32.0f && bd.neck_calf_tension_01 >= 0.45f) ? 0.65f : 0.0f);
      if (drv > 0.20f) set_eval(RC::MuscularStiffnessWarmShower, drv, 1.40f + 1.25f * drv, 0.80f + 0.35f * p.hygiene_conscientiousness);
    } break;
    case A::AdjustBedDuvet: if ((s.current_room == R::Bedroom || mn.in_bed_sleeping) && std::fabs(th.thermal_discomfort_signed) >= 0.30f) {
      if ((th.thermal_discomfort_signed < -0.30f && !env.bed_duvet_pulled_up) || (th.thermal_discomfort_signed > 0.30f && env.bed_duvet_pulled_up)) {
        const float u = clamp01(std::fabs(th.thermal_discomfort_signed));
        set_eval(RC::BedMicroclimateAdjustment, u, 1.50f + 1.15f * u, 0.85f + 0.25f * p.thermal_sensitivity);
      }
    } break;

    // 2. BodyRecovery
    case A::CorrectSlouchedPosture:
      if (bd.posture_slouch_01 >= 0.40f) {
        set_eval(RC::SlouchedPostureCorrection, bd.posture_slouch_01, 1.15f + 1.10f * bd.posture_slouch_01, 0.85f + 0.25f * p.fitness_habit);
      }
      break;
    case A::DeskBreakWalkAndStretch: if (bd.continuous_sitting_min >= 40.0f) {
      const float u = clamp01((bd.continuous_sitting_min - 35.0f) / 60.0f);
      set_eval(RC::ProlongedSittingDecompression, u, 1.45f + 1.25f * u, 0.80f + 0.35f * p.fitness_habit);
    } break;
    case A::SelfMassageNeckOrCalves:
      if (bd.neck_calf_tension_01 >= 0.50f) {
        set_eval(RC::NeckOrCalfTensionRelief, bd.neck_calf_tension_01, 1.30f + 1.20f * bd.neck_calf_tension_01, 0.85f + 0.25f * p.fitness_habit);
      }
      break;
    case A::FoamRollRecovery:
      if (bd.doms_01 >= 0.45f) {
        set_eval(RC::PostWorkoutDomsRecovery, bd.doms_01, 1.45f + 1.35f * bd.doms_01, 0.80f + 0.40f * p.fitness_habit);
      }
      break;
    case A::ElevateLegsAgainstWall:
      if (bd.venous_leg_heaviness_01 >= 0.45f) {
        set_eval(RC::VenousLegHeavinessRelief, bd.venous_leg_heaviness_01, 1.30f + 1.20f * bd.venous_leg_heaviness_01, 0.85f + 0.25f * p.fitness_habit);
      }
      break;
    case A::WarmupBeforeGymnastics:
      if (gym && !bd.warmed_up_for_gymnastics) {
        set_eval(RC::PreGymnasticsMobilityWarmup, 0.65f, 1.25f, 0.85f + 0.30f * p.fitness_habit, 0.0f, 0.70f);
      }
      break;

    // 3. MedicalFirstAid (Emergency safety priority overrides)
    case A::ApplyDirectGauzePressure:
      if (w.active_skin_cut && w.bleeding_ml_s > 0.10f) {
        set_eval(RC::ActiveBleedingEmergency, 0.75f + w.bleeding_ml_s / 0.80f, 2.0f, 1.0f, 18.0f + 10.0f * clamp01(w.bleeding_ml_s / 0.50f));
      }
      break;
    case A::InspectSkinCutOrBruise:
      if (w.active_skin_cut && !w.wound_inspected && w.bleeding_ml_s <= 0.10f) {
        set_eval(RC::SkinInjuryInspection, 0.75f, 1.5f, 1.0f, 13.0f);
      }
      break;
    case A::RinseWoundUnderTap:
      if (w.active_skin_cut && w.bleeding_ml_s <= 0.10f && !w.clean_bandage_applied && w.wound_debris_01 > 0.20f) {
        set_eval(RC::WoundDebrisContamination, 0.65f + 0.35f * w.wound_debris_01, 1.5f, 1.0f, 14.5f + 2.0f * w.wound_debris_01);
      }
      break;
    case A::WrapCleanBandage:
      if (w.active_skin_cut && w.bleeding_ml_s <= 0.10f && w.wound_debris_01 <= 0.20f && !w.clean_bandage_applied) {
        set_eval(RC::WoundNeedsSterileDressing, 0.65f + 0.35f * (1.0f - w.fibrin_clot_stability_01), 1.5f, 1.0f, 12.5f + 1.5f * (1.0f - w.fibrin_clot_stability_01));
      }
      break;
    case A::ProtectHealingWoundPosture:
      if (w.active_skin_cut && w.clean_bandage_applied && !w.wound_posture_protected) {
        set_eval(RC::WoundClotProtection, 0.70f, 1.2f, 1.0f, 10.5f);
      }
      break;
    case A::HydrateAndRestRecovery: {
      const float drv = std::max({clamp01((w.dizziness_01 - 0.30f) / 0.70f), clamp01((w.fever_c_above_37 - 0.50f) / 2.0f),
                                  (w.total_blood_loss_ml > 120.0f && mb.hydration_01 < 0.65f) ? 0.65f : 0.0f});
      if (drv > 0.15f) set_eval(RC::AcuteDizzinessOrFeverRecovery, drv, 1.5f, 1.0f, 6.5f + 4.0f * drv);
    } break;

    // 4. GroomingHygiene
    case A::BrushTeeth:
      if (!gr.brushed_teeth_this_period &&
          (gr.oral_plaque_01 >= 0.35f || evening ||
           (morning && (gr.oral_plaque_01 >= 0.28f || s.planned_activity == ConsciousPlannedActivity::MorningRoutine)))) {
        set_eval(RC::OralPlaqueAndFreshness, 0.45f + 0.55f * gr.oral_plaque_01, 1.85f + 0.55f * gr.oral_plaque_01, 0.85f + 0.25f * p.hygiene_conscientiousness);
      }
      break;
    case A::FlossInterdental:
      if (!gr.flossed_today && (gr.interdental_debris_01 >= 0.30f || (gr.brushed_teeth_this_period && evening))) {
        set_eval(RC::InterdentalHygieneCare, 0.35f + 0.65f * gr.interdental_debris_01, 1.55f + 0.35f * gr.interdental_debris_01,
                 0.80f + 0.30f * p.hygiene_conscientiousness, 0.0f, (gr.brushed_teeth_this_period && evening) ? 0.18f : 0.0f);
      }
      break;
    case A::MouthwashRinse:
      if (gr.breath_staleness_01 >= 0.45f) {
        set_eval(RC::OralRinseRefresh, gr.breath_staleness_01, 1.15f + 0.60f * gr.breath_staleness_01, 0.80f + 0.25f * p.hygiene_conscientiousness);
      }
      break;
    case A::WashFaceWithCleanser: if (gr.forehead_sebum_ug_cm2 >= 270.0f || gr.skin_sweat_residue_01 >= 0.45f) {
      const float u = std::max(clamp01((gr.forehead_sebum_ug_cm2 - 150.0f) / 180.0f), gr.skin_sweat_residue_01);
      set_eval(RC::FacialSebumDeepCleanse, u, 1.65f + 1.25f * u, 0.85f + 0.30f * p.hygiene_conscientiousness);
    } break;
    case A::BlotOilyTZoneWithTissue: if (gr.forehead_sebum_ug_cm2 >= 180.0f && gr.skin_sweat_residue_01 < 0.45f) {
      const float u = clamp01((gr.forehead_sebum_ug_cm2 - 150.0f) / 140.0f);
      set_eval(RC::FacialSebumQuickBlot, u, 1.85f + 1.15f * u, 0.85f + 0.30f * p.hygiene_conscientiousness);
    } break;
    case A::ApplyFaceMoisturizer: if (gr.skin_hydration_01 < 0.48f) {
      const float u = clamp01((0.55f - gr.skin_hydration_01) / 0.55f);
      set_eval(RC::SkinBarrierDrynessCare, u, 1.45f + 1.15f * u, 0.80f + 0.30f * p.hygiene_conscientiousness);
    } break;
    case A::ApplyLipBalm: if (gr.lip_moisture_01 < 0.45f) {
      const float u = clamp01((0.55f - gr.lip_moisture_01) / 0.55f);
      set_eval(RC::LipDrynessProtection, u, 1.60f + 1.20f * u, 0.85f + 0.25f * p.hygiene_conscientiousness);
    } break;
    case A::WashAndConditionHair:
      if (gr.scalp_oil_dandruff_01 >= 0.50f) {
        set_eval(RC::ScalpSebumOrDandruffWash, gr.scalp_oil_dandruff_01, 1.40f + 1.15f * gr.scalp_oil_dandruff_01, 0.80f + 0.30f * p.hygiene_conscientiousness);
      }
      break;
    case A::TowelAndDryHair:
      if (gr.hair_wetness_01 >= 0.35f) {
        set_eval(RC::WetHairDryingCare, gr.hair_wetness_01, 1.70f + 1.25f * gr.hair_wetness_01, 0.85f + 0.25f * p.hygiene_conscientiousness);
      }
      break;
    case A::CombAndTiePonytail:
      if (gr.hair_tangle_01 >= 0.45f || (gym && !gr.hair_tied_ponytail && gr.hair_tangle_01 >= 0.25f)) {
        set_eval(RC::HairDetangleOrWorkoutTie, std::max(gr.hair_tangle_01, gym ? 0.35f : 0.0f), 1.10f + 0.80f * gr.hair_tangle_01, 0.85f + 0.25f * p.hygiene_conscientiousness);
      }
      break;
    case A::CleanOuterEarGently:
      if (gr.outer_ear_wax_01 >= 0.50f) {
        set_eval(RC::OuterEarHygieneCare, gr.outer_ear_wax_01, 1.15f + 0.90f * gr.outer_ear_wax_01, 0.80f + 0.25f * p.hygiene_conscientiousness);
      }
      break;
    case A::BlowNoseWithTissue:
      if (gr.nasal_mucus_01 >= 0.45f) {
        set_eval(RC::NasalCongestionClearance, gr.nasal_mucus_01, 1.65f + 1.20f * gr.nasal_mucus_01);
      }
      break;
    case A::WipeEyesMorning:
      if (gr.morning_eye_crust_01 >= 0.35f) {
        set_eval(RC::MorningEyeCrustWipe, gr.morning_eye_crust_01, 1.70f + 1.00f * gr.morning_eye_crust_01);
      }
      break;
    case A::TrimAndFileNails:
      if (gr.nail_overgrowth_01 >= 0.65f) {
        set_eval(RC::NailLengthMaintenance, gr.nail_overgrowth_01, 1.05f + 0.85f * gr.nail_overgrowth_01, 0.75f + 0.30f * p.hygiene_conscientiousness);
      }
      break;
    case A::GroomShaveOrTrimBodyHair:
      if (gr.body_hair_groom_need_01 >= 0.65f) {
        set_eval(RC::BodyHairGroomingChoice, gr.body_hair_groom_need_01, 1.00f + 0.85f * gr.body_hair_groom_need_01, 0.75f + 0.30f * p.hygiene_conscientiousness);
      }
      break;
    case A::IntimateBidetWash: {
      float u = std::max(clamp01((0.78f - gr.intimate_cleanliness_01) / 0.55f), clamp01((gr.intimate_moisture_residue_01 - 0.30f) / 0.70f));
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      if (s.intimate.post_resolution_wash_pending) u = 1.0f;
#endif
      if (u > 0.15f) set_eval(RC::IntimateBidetHygiene, u, 1.75f + 1.25f * u, 0.85f + 0.30f * p.hygiene_conscientiousness);
    } break;
    case A::WashHandsWithSoap:
      if (gr.hand_contamination_01 >= 0.40f) {
        set_eval(RC::HandSanitationHygiene, gr.hand_contamination_01, 1.65f + 1.30f * gr.hand_contamination_01, 0.85f + 0.30f * p.hygiene_conscientiousness);
      }
      break;
    case A::ChangeDampOrSweatyClothes: {
      const float u = std::max(clamp01((th.garment_wetness_01 - 0.25f) / 0.75f), clamp01((th.garment_sweat_odor_01 - 0.35f) / 0.65f));
      if (u > 0.15f) set_eval(RC::DampOrSweatyGarmentSwap, u, 1.95f + 1.35f * u, 0.85f + 0.30f * p.hygiene_conscientiousness);
    } break;

    // 5. NutritionHydration
    case A::PreemptiveDrinkWater: {
      const bool pre_gym = gym && (mb.thirst_01 >= 0.18f || mb.hydration_01 < 0.78f);
      if (pre_gym || mb.thirst_01 >= 0.35f || mb.hydration_01 < 0.60f) {
        const float u = std::max(mb.thirst_01, clamp01((0.80f - mb.hydration_01) / 0.55f));
        set_eval(RC::PreemptiveHydrationCare, u, 1.50f + 0.70f * u, 1.0f, 0.0f, pre_gym ? 1.15f : 0.0f);
      }
    } break;
    case A::MakeWarmTeaOrHydrate: if ((th.skin_temp_c < 32.5f || env.room_temp_c < 20.0f) && mb.thirst_01 >= 0.25f && !gym) {
      const float u = 0.50f * mb.thirst_01 + 0.50f * clamp01((20.5f - env.room_temp_c) / 4.0f);
      set_eval(RC::WarmSoothingHydration, u, 1.55f + 0.90f * u);
    } break;
    case A::EatBalancedMeal:
      if (mb.hunger_01 >= 0.55f && !gym) {
        set_eval(RC::NutritionalEnergyMeal, mb.hunger_01, 1.65f + 1.35f * mb.hunger_01);
      }
      break;
    case A::EatLightPreWorkoutSnack:
      if (gym && mb.hunger_01 >= 0.45f) {
        set_eval(RC::PreWorkoutLightFuel, mb.hunger_01, 1.30f + 0.70f * mb.hunger_01, 1.0f, 0.0f, 0.60f);
      }
      break;
    case A::SitUprightAfterMeal:
      if (mb.time_since_meal_min < 30.0f && mb.stomach_fullness_01 >= 0.55f &&
          (mb.reflux_risk_01 >= 0.40f || s.current_posture == P::SupineBed || s.current_posture == P::SupineMat)) {
        const float u = std::max(mb.reflux_risk_01, 0.55f);
        set_eval(RC::PostMealRefluxPrevention, u, 1.75f + 1.15f * u);
      }
      break;

    // 6. EliminationPlanning
    case A::PreemptiveToiletBeforeActivity:
      if ((gym || s.planned_activity == ConsciousPlannedActivity::Sleep) &&
          !mb.voided_before_planned_activity && mb.bladder_ml >= 120.0f) {
        const float fill = clamp01((mb.bladder_ml - 100.0f) / 250.0f);
        set_eval(RC::PreActivityBladderClearance, 0.45f + 0.55f * fill, 1.55f + 0.75f * fill, 1.0f, 0.0f, 1.45f);
      }
      break;
    case A::ConsciousPelvicFloorHold: {
      const float u = std::max(mb.bladder_urge_01, mb.bowel_urge_01);
      if (u >= 0.55f && !mb.seated_on_toilet && s.current_room != R::Bathroom)
        set_eval(RC::ContinencePelvicFloorHold, u, 2.00f + 1.20f * u, 1.0f, 1.80f * u);
    } break;
    case A::RelaxAndStrainOnToilet: {
      const float u = std::max({mb.bladder_urge_01, clamp01((mb.bladder_ml - 260.0f) / 180.0f),
                                mb.bowel_urge_01, clamp01((mb.rectal_stool_ml - 160.0f) / 120.0f)});
      if (u >= 0.50f && (s.current_room == R::Bathroom || mb.pelvic_floor_hold_effort_01 >= 0.40f))
        set_eval(RC::EliminationToiletRelease, u, 2.10f + 1.40f * u, 1.0f, 2.00f * u);
    } break;
    case A::FlushAndSanitizeCheck:
      if (env.toilet_needs_flush_check) {
        set_eval(RC::PostToiletSanitationCheck, 0.85f, 2.50f, 0.85f + 0.30f * p.orderliness);
      }
      break;

    // 7. MentalEmotional
    case A::BoxBreathing4444: if (!evening && (mn.sympathetic_stress_01 >= 0.45f || mn.heart_rate_bpm >= 95.0f)) {
      const float u = std::max(mn.sympathetic_stress_01, clamp01((mn.heart_rate_bpm - 85.0f) / 45.0f));
      set_eval(RC::AcuteStressBoxBreathing, u, 1.95f + 1.35f * u, 0.85f + 0.35f * p.mindfulness_habit);
    } break;
    case A::Breathing478Calm: if (evening && (mn.sympathetic_stress_01 >= 0.45f || mn.heart_rate_bpm >= 92.0f)) {
      const float u = std::max(mn.sympathetic_stress_01, clamp01((mn.heart_rate_bpm - 82.0f) / 45.0f));
      set_eval(RC::EveningOrAnxiety478Breathing, u, 1.90f + 1.30f * u, 0.85f + 0.35f * p.mindfulness_habit);
    } break;
    case A::GuidedMatMeditation:
      if (mn.cortisol_01 >= 0.58f) {
        set_eval(RC::CortisolVagalMatMeditation, mn.cortisol_01, 1.35f + 1.15f * mn.cortisol_01, 0.80f + 0.35f * p.mindfulness_habit);
      }
      break;
    case A::EyeRestWindowLook202020: if (bd.screen_focus_min >= 20.0f || bd.eye_strain_01 >= 0.45f) {
      const float u = std::max(clamp01((bd.screen_focus_min - 15.0f) / 30.0f), bd.eye_strain_01);
      set_eval(RC::ScreenEyeStrain202020Rest, u, 1.55f + 1.15f * u);
    } break;
    case A::MoodLiftDanceOrMusic: if (mn.mood_valence_01 < 0.46f && !evening) {
      const float u = clamp01((0.55f - mn.mood_valence_01) / 0.55f);
      set_eval(RC::LowMoodMusicActivation, u, 1.45f + 1.20f * u, 0.85f + 0.25f * p.fitness_habit);
    } break;
    case A::CognitiveReappraisalPause:
      if (mn.acute_startle_frustration_01 >= 0.45f) {
        set_eval(RC::StartleFrustrationReappraisal, mn.acute_startle_frustration_01, 1.85f + 1.25f * mn.acute_startle_frustration_01, 0.85f + 0.30f * p.mindfulness_habit);
      }
      break;
    case A::TidyFloorClothesAndRoom: if (env.floor_clothes_count > 0u) {
      const float cl = clamp01(static_cast<float>(env.floor_clothes_count) / 4.0f);
      set_eval(RC::VisualClutterFloorTidying, 0.45f + 0.55f * cl, 2.00f + 0.55f * cl, 0.85f + 0.35f * p.orderliness, 0.0f, evening ? 1.10f : 0.0f);
    } break;

    // 8. SleepHygiene
    case A::OpenCurtainsMorningDaylight:
      if (!env.curtains_open && morning && env.outdoor_daylight_lux >= 1000.0f) {
        set_eval(RC::MorningCircadianDaylight, 0.72f, 1.95f + 0.65f * (1.0f - mn.morning_alertness_01), 0.85f + 0.30f * p.sleep_discipline);
      }
      break;
    case A::DimLightsEveningWindDown: if (evening && env.indoor_light_lux > 80.0f) {
      const float br = clamp01((env.indoor_light_lux - 80.0f) / 400.0f);
      set_eval(RC::EveningMelatoninLightDimming, 0.55f + 0.45f * br, 2.20f + 0.35f * br, 0.85f + 0.30f * p.sleep_discipline, 0.0f, 0.35f);
    } break;
    case A::CloseCurtainsForPrivacyOrSleep:
      if (env.curtains_open && (evening || s.others_present_or_visible)) {
        set_eval(RC::PrivacyOrSleepCurtains, 0.70f, 2.40f, 0.85f + 0.30f * p.modesty_privacy_pref);
      }
      break;
    case A::SetAlarmAndGoToBed:
      if (!mn.in_bed_sleeping && (s.time_of_day_hours >= 22.0f || s.time_of_day_hours < 4.5f ||
          s.planned_activity == ConsciousPlannedActivity::Sleep || mn.sleep_pressure_01 >= 0.78f)) {
        set_eval(RC::BedtimeSleepInitiation, std::max(mn.sleep_pressure_01, 0.60f), 1.25f + 0.35f * mn.sleep_pressure_01, 0.85f + 0.25f * p.sleep_discipline);
      }
      break;

    // 9. MirrorWardrobe
    case A::MirrorPostureAndAppearanceCheck:
      if (!th.appearance_checked_recently && s.planned_activity == ConsciousPlannedActivity::MorningRoutine) {
        set_eval(RC::AppearancePostureMirrorCheck, 0.45f, 1.20f, 0.85f + 0.25f * p.hygiene_conscientiousness);
      }
      break;
    case A::AdjustSlippingStrapsOrHem:
      if (th.garment_strap_or_hem_misaligned) {
        set_eval(RC::GarmentFitStrapHemFix, 0.75f, 2.15f);
      }
      break;
    case A::SelectActivityAppropriateOutfit: {
      const ConsciousOutfitKind target = desired_outfit_for_state(s);
      const bool gym_mis = gym && (th.current_outfit != target);
      const bool bed_mis = (s.planned_activity == ConsciousPlannedActivity::Sleep) &&
                           (th.current_outfit == ConsciousOutfitKind::GymnasticsActivewear ||
                            th.current_outfit == ConsciousOutfitKind::Swimsuit ||
                            th.current_outfit == ConsciousOutfitKind::TowelWrap);
      if (gym_mis || bed_mis) set_eval(RC::ActivityOutfitSelection, 0.68f, 1.50f, 0.85f + 0.25f * p.fitness_habit, 0.0f, 0.90f);
    } break;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    // 10. IntimatePrivacy (FULL edition ONLY)
    case A::VerifyRoomPrivacyDoorCurtains:
      if (s.intimate.autonomic_arousal_01 >= 0.50f && !s.others_present_or_visible &&
          !s.intimate.prefer_redirect_over_resolution && (!s.door_closed_private || env.curtains_open || !s.privacy_verified))
        set_eval(RC::PrivacyDoorCurtainCheck, s.intimate.autonomic_arousal_01, 2.60f + 0.80f * s.intimate.autonomic_arousal_01, 0.85f + 0.30f * p.modesty_privacy_pref);
      break;
    case A::PrivateArousalDownRegulate:
      if (s.intimate.autonomic_arousal_01 >= 0.55f && (s.others_present_or_visible || s.intimate.prefer_redirect_over_resolution || gym || s.planned_activity == ConsciousPlannedActivity::DeskWork))
        set_eval(RC::PrivateArousalConsciousRedirect, s.intimate.autonomic_arousal_01, 2.05f + 1.15f * s.intimate.autonomic_arousal_01, 0.85f + 0.30f * p.mindfulness_habit);
      break;
    case A::PrivateIntimateResolutionAndWash:
      if (s.intimate.autonomic_arousal_01 >= 0.65f && !s.intimate.prefer_redirect_over_resolution) {
        if (!s.privacy_verified || !s.door_closed_private || env.curtains_open) {
          e.allowed_now = false; e.blocked_reason = "privacy_not_verified"; return e;
        }
        set_eval(RC::PrivateIntimateResolutionCare, s.intimate.autonomic_arousal_01, 2.15f + 1.25f * s.intimate.autonomic_arousal_01);
      }
      break;
#endif
    case A::Count: break;
  }
  return e;
}

std::vector<ConsciousOptionEvaluation>
ConsciousSelfRegulationEngine::evaluate_conscious_options() const {
  const ConsciousSelfRegState s = sanitized_copy(state_);
  std::vector<ConsciousOptionEvaluation> options;
  options.reserve(kConsciousActionCount);
  for (size_t i = 0u; i < kConsciousActionCount; ++i) {
    options.push_back(evaluate_single_option(s, static_cast<ConsciousActionId>(i)));
  }
  std::stable_sort(options.begin(), options.end(),
                   [](const ConsciousOptionEvaluation& a, const ConsciousOptionEvaluation& b) {
                     if (a.allowed_now != b.allowed_now) return a.allowed_now;
                     if (std::fabs(a.utility_score - b.utility_score) > 1.0e-5f) return a.utility_score > b.utility_score;
                     return static_cast<uint8_t>(a.action_id) < static_cast<uint8_t>(b.action_id);
                   });
  return options;
}

std::string ConsciousSelfRegulationEngine::build_decision_explanation(
    const ConsciousSelfRegState& s, const ConsciousOptionEvaluation& eval) const {
  char buf[256];
  std::snprintf(
      buf, sizeof(buf),
      "Selected %s (%s) in %s via %s [reason=%s, utility=%.2f, urgency=%.2f, room_t=%.1fC, hr=%.0fbpm]",
      conscious_action_display_name(eval.action_id), conscious_domain_name(eval.domain),
      conscious_room_name(eval.target_room), conscious_fixture_name(eval.target_fixture),
      conscious_reason_name(eval.reasoning_code), static_cast<double>(eval.utility_score),
      static_cast<double>(eval.urgency_01), static_cast<double>(s.env.room_temp_c),
      static_cast<double>(s.mental.heart_rate_bpm));
  return std::string(buf);
}

ConsciousDecision ConsciousSelfRegulationEngine::choose_next_conscious_action(
    float min_utility_threshold) const {
  const ConsciousSelfRegState s = sanitized_copy(state_);
  const float threshold = std::isfinite(min_utility_threshold) ? std::max(0.0f, min_utility_threshold) : 0.25f;
  ConsciousDecision dec{};
  for (const auto& opt : evaluate_conscious_options()) {
    if (!opt.allowed_now) continue;
    if (opt.utility_score < threshold) break;
    dec.has_action = true;
    dec.action_id = opt.action_id; dec.domain = opt.domain;
    dec.reasoning_code = opt.reasoning_code; dec.utility_score = opt.utility_score;
    dec.urgency_01 = opt.urgency_01; dec.target_room = opt.target_room;
    dec.target_fixture = opt.target_fixture; dec.required_posture = opt.required_posture;
    dec.duration_s = opt.duration_s; dec.medical_override = (opt.safety_bonus >= 6.0f);
    dec.proactive_anticipation = (opt.anticipation_bonus > 0.0f);
    dec.explanation = build_decision_explanation(s, opt);
    break;
  }
  return dec;
}

// ============================================================================
// Conscious Action Execution & Quantitative State Transitions
// ============================================================================

ConsciousActionOutcome ConsciousSelfRegulationEngine::execute_conscious_action(
    ConsciousActionId id, bool is_manual_trigger) {
  sanitize_state();
  const auto& meta = conscious_action_metadata(id);
  const ConsciousOptionEvaluation pre_eval = evaluate_single_option(state_, id);

  ConsciousActionOutcome out{};
  out.action_id = id; out.domain = meta.domain; out.manual_trigger = is_manual_trigger;
  out.reasoning_code = (pre_eval.reasoning_code != RC::None)
                           ? pre_eval.reasoning_code
                           : (is_manual_trigger ? RC::ManualUserCommand : RC::None);
  out.target_room = meta.target_room; out.target_fixture = meta.target_fixture;
  out.required_posture = meta.required_posture; out.duration_s = meta.default_duration_s;
  out.utility_score = pre_eval.utility_score;

  auto& env = state_.env; auto& th = state_.thermal; auto& bd = state_.body;
  auto& w = state_.wound; auto& gr = state_.grooming; auto& mb = state_.metabolic;
  auto& mn = state_.mental;

  const float room_t0 = env.room_temp_c, skin_t0 = th.skin_temp_c, bleed0 = w.bleeding_ml_s;
  const float sebum0 = gr.forehead_sebum_ug_cm2, hr0 = mn.heart_rate_bpm, stress0 = mn.sympathetic_stress_01;
  const float hyd0 = mb.hydration_01, bladder0 = mb.bladder_ml, intim0 = gr.intimate_cleanliness_01, mel0 = mn.melatonin_01;

  if (meta.target_room != R::CurrentRoom) state_.current_room = meta.target_room;
  state_.current_posture = meta.required_posture;

  switch (id) {
    // 1. ThermalComfort
    case A::OpenWindowVentilate: {
      env.window_open = true;
      const float diff = env.room_temp_c - env.outdoor_temp_c;
      if (diff > 0.0f) { env.room_temp_c -= clampf(diff * 0.42f, 0.5f, 5.5f); th.skin_temp_c -= clampf(diff * 0.06f, 0.25f, 0.85f); }
      else { env.cold_draft_active = (env.outdoor_temp_c < 15.0f); }
      env.room_co2_ppm = 440.0f + 0.18f * (env.room_co2_ppm - 440.0f);
      env.room_odor_01 *= 0.22f; th.thermal_discomfort_signed *= 0.55f;
      mn.morning_alertness_01 += 0.07f; mn.fatigue_01 -= 0.04f; mn.mood_valence_01 += 0.05f;
    } break;
    case A::CloseWindowDraft:
      env.window_open = false; env.cold_draft_active = false;
      env.room_temp_c += clampf((env.thermostat_setpoint_c - env.room_temp_c) * 0.30f, 0.0f, 1.5f);
      th.skin_temp_c += 0.35f; bd.neck_calf_tension_01 *= 0.88f;
      if (th.thermal_discomfort_signed < 0.0f) th.thermal_discomfort_signed *= 0.45f;
      break;
    case A::AdjustThermostatUp:
      env.thermostat_setpoint_c = clampf(env.thermostat_setpoint_c + 1.5f, 18.0f, 24.5f);
      env.room_temp_c += clampf((env.thermostat_setpoint_c - env.room_temp_c) * 0.55f, 0.4f, 2.5f);
      th.skin_temp_c += 0.40f; mn.sympathetic_stress_01 -= 0.04f;
      if (th.thermal_discomfort_signed < 0.0f) th.thermal_discomfort_signed *= 0.50f;
      break;
    case A::AdjustThermostatDown:
      env.thermostat_setpoint_c = clampf(env.thermostat_setpoint_c - 1.5f, 18.5f, 24.0f);
      env.room_temp_c -= clampf((env.room_temp_c - env.thermostat_setpoint_c) * 0.50f, 0.4f, 2.5f);
      th.skin_temp_c -= 0.35f; mn.heart_rate_bpm -= 2.0f;
      if (th.thermal_discomfort_signed > 0.0f) th.thermal_discomfort_signed *= 0.55f;
      break;
    case A::PutOnWarmLayer:
      th.wearing_warm_outer_layer = true;
      if (th.current_outfit == ConsciousOutfitKind::CasualDaywear || th.current_outfit == ConsciousOutfitKind::EveningLoungewear)
        th.current_outfit = ConsciousOutfitKind::WarmHoodieLounge;
      th.skin_temp_c += 0.95f; th.core_temp_c += (th.core_temp_c < 36.8f) ? 0.08f : 0.0f;
      bd.neck_calf_tension_01 *= 0.82f; mn.sympathetic_stress_01 -= 0.05f;
      th.thermal_discomfort_signed = clampf(th.thermal_discomfort_signed + 0.55f, -0.15f, 0.25f);
      break;
    case A::RemoveOuterLayer:
      th.wearing_warm_outer_layer = false;
      if (th.current_outfit == ConsciousOutfitKind::WarmHoodieLounge) th.current_outfit = ConsciousOutfitKind::CasualDaywear;
      th.skin_temp_c -= 0.85f; gr.skin_sweat_residue_01 *= 0.85f;
      mn.heart_rate_bpm -= 3.0f; mn.sympathetic_stress_01 -= 0.05f;
      th.thermal_discomfort_signed = clampf(th.thermal_discomfort_signed - 0.52f, -0.15f, 0.25f);
      break;
    case A::SplashColdWaterFace:
      th.skin_temp_c -= 0.75f; mn.heart_rate_bpm -= 11.0f; mn.sympathetic_stress_01 -= 0.24f;
      mn.vagal_tone_01 += 0.16f; mn.morning_alertness_01 += 0.22f;
      gr.skin_wetness_01 = std::max(gr.skin_wetness_01, 0.18f);
      if (th.thermal_discomfort_signed > 0.0f) th.thermal_discomfort_signed *= 0.50f;
      break;
    case A::TakeWarmRelaxShower:
      th.skin_temp_c = clampf(th.skin_temp_c + 1.20f, 33.4f, 35.8f);
      gr.skin_sweat_residue_01 *= 0.08f; gr.skin_wetness_01 = 0.72f;
      gr.hair_wetness_01 = std::max(gr.hair_wetness_01, 0.40f);
      gr.intimate_cleanliness_01 = std::max(gr.intimate_cleanliness_01, 0.94f);
      gr.intimate_moisture_residue_01 *= 0.15f;
      bd.neck_calf_tension_01 *= 0.55f; bd.doms_01 *= 0.78f;
      mn.sympathetic_stress_01 -= 0.18f; mn.vagal_tone_01 += 0.12f; mn.mood_valence_01 += 0.08f;
      break;
    case A::AdjustBedDuvet:
      env.bed_duvet_pulled_up = (th.thermal_discomfort_signed < 0.0f);
      th.skin_temp_c += env.bed_duvet_pulled_up ? 0.75f : -0.75f; th.thermal_discomfort_signed *= 0.25f;
      mn.sympathetic_stress_01 -= 0.06f; mn.heart_rate_bpm -= 3.0f;
      if (env.bed_duvet_pulled_up && is_evening_wind_down(state_)) mn.melatonin_01 += 0.05f;
      break;

    // 2. BodyRecovery
    case A::CorrectSlouchedPosture:
      bd.posture_slouch_01 *= 0.12f; bd.neck_calf_tension_01 *= 0.76f; bd.eye_strain_01 *= 0.92f;
      mn.vagal_tone_01 += 0.04f; mn.sympathetic_stress_01 -= 0.03f;
      break;
    case A::DeskBreakWalkAndStretch:
      bd.continuous_sitting_min = 0.0f; bd.posture_slouch_01 *= 0.25f; bd.venous_leg_heaviness_01 *= 0.50f;
      bd.neck_calf_tension_01 *= 0.62f; bd.eye_strain_01 *= 0.55f;
      th.skin_temp_c += 0.18f; mn.heart_rate_bpm += 6.0f; mn.fatigue_01 -= 0.05f; mn.mood_valence_01 += 0.05f;
      break;
    case A::SelfMassageNeckOrCalves:
      bd.neck_calf_tension_01 *= 0.32f; bd.doms_01 *= 0.85f; bd.venous_leg_heaviness_01 *= 0.78f;
      w.pain_01 *= 0.72f; mn.heart_rate_bpm -= 4.0f; mn.vagal_tone_01 += 0.08f; mn.sympathetic_stress_01 -= 0.10f;
      break;
    case A::FoamRollRecovery:
      bd.doms_01 *= 0.42f; bd.neck_calf_tension_01 *= 0.58f; bd.venous_leg_heaviness_01 *= 0.62f;
      w.pain_01 *= 0.78f; th.skin_temp_c += 0.22f; gr.skin_sweat_residue_01 += 0.04f; mn.mood_valence_01 += 0.05f;
      break;
    case A::ElevateLegsAgainstWall:
      bd.venous_leg_heaviness_01 *= 0.22f; bd.doms_01 *= 0.88f;
      mn.heart_rate_bpm -= 5.0f; mn.vagal_tone_01 += 0.10f; mn.cortisol_01 *= 0.88f;
      mn.sympathetic_stress_01 -= 0.08f; mn.fatigue_01 -= 0.08f;
      break;
    case A::WarmupBeforeGymnastics:
      bd.warmed_up_for_gymnastics = true; bd.warmup_readiness_01 = 1.0f;
      bd.posture_slouch_01 *= 0.20f; bd.neck_calf_tension_01 *= 0.55f; bd.doms_01 *= 0.84f;
      mn.heart_rate_bpm += 16.0f; th.core_temp_c += 0.20f; th.skin_temp_c += 0.40f;
      gr.skin_sweat_residue_01 += 0.08f; mn.morning_alertness_01 += 0.08f;
      break;

    // 3. MedicalFirstAid
    case A::InspectSkinCutOrBruise: w.wound_inspected = true; break;
    case A::RinseWoundUnderTap:
      w.wound_inspected = true; w.wound_debris_01 *= 0.12f; w.bleeding_ml_s *= 0.68f; gr.hand_contamination_01 *= 0.45f;
      break;
    case A::ApplyDirectGauzePressure: {
      w.wound_inspected = true; w.manual_tamponade_mmhg = 55.0f;
      const float loss_ml = w.bleeding_ml_s * 12.0f;
      w.total_blood_loss_ml += loss_ml; w.gauze_absorption_ml += loss_ml * 0.85f;
      w.bleeding_ml_s *= 0.14f; w.fibrin_clot_stability_01 = std::max(w.fibrin_clot_stability_01, 0.58f);
      w.pain_01 *= 0.85f; gr.hand_contamination_01 = std::max(gr.hand_contamination_01, 0.30f);
      if (w.wound_debris_01 > 0.20f) out.chained_followups.push_back(A::RinseWoundUnderTap);
      out.chained_followups.push_back(A::WrapCleanBandage);
    } break;
    case A::WrapCleanBandage:
      w.clean_bandage_applied = true; w.manual_tamponade_mmhg = 22.0f;
      w.gauze_absorption_ml += std::max(0.35f, w.bleeding_ml_s * 30.0f); w.bleeding_ml_s *= 0.15f;
      w.fibrin_clot_stability_01 = clamp01(w.fibrin_clot_stability_01 + 0.28f); w.pain_01 *= 0.80f;
      out.chained_followups.push_back(A::ProtectHealingWoundPosture);
      break;
    case A::ProtectHealingWoundPosture:
      w.wound_posture_protected = true; w.fibrin_clot_stability_01 = clamp01(w.fibrin_clot_stability_01 + 0.12f); w.pain_01 *= 0.75f;
      if (state_.planned_activity == ConsciousPlannedActivity::Gymnastics) state_.planned_activity = ConsciousPlannedActivity::Relaxation;
      break;
    case A::HydrateAndRestRecovery:
      mb.hydration_01 += 0.18f; mb.thirst_01 -= 0.35f; w.dizziness_01 *= 0.28f;
      w.fever_c_above_37 = std::max(0.0f, w.fever_c_above_37 - 0.35f);
      mn.fatigue_01 -= 0.22f; mn.heart_rate_bpm -= 10.0f; mn.sympathetic_stress_01 -= 0.18f;
      break;

    // 4. GroomingHygiene
    case A::BrushTeeth:
      gr.oral_plaque_01 *= 0.08f; gr.breath_staleness_01 *= 0.18f; gr.brushed_teeth_this_period = true;
      gr.hand_contamination_01 *= 0.65f; mn.mood_valence_01 += 0.04f;
      if (is_morning_window(state_)) mn.morning_alertness_01 += 0.06f;
      break;
    case A::FlossInterdental: gr.interdental_debris_01 *= 0.10f; gr.oral_plaque_01 *= 0.72f; gr.flossed_today = true; break;
    case A::MouthwashRinse: gr.breath_staleness_01 *= 0.14f; gr.oral_plaque_01 *= 0.75f; mn.morning_alertness_01 += 0.03f; break;
    case A::WashFaceWithCleanser: gr.forehead_sebum_ug_cm2 *= 0.15f; gr.skin_sweat_residue_01 *= 0.18f; gr.skin_hydration_01 -= 0.10f; break;
    case A::BlotOilyTZoneWithTissue: gr.forehead_sebum_ug_cm2 *= 0.50f; break;
    case A::ApplyFaceMoisturizer: gr.skin_hydration_01 = std::min(0.95f, gr.skin_hydration_01 + 0.36f); break;
    case A::ApplyLipBalm: gr.lip_moisture_01 = std::min(0.95f, gr.lip_moisture_01 + 0.72f); break;
    case A::WashAndConditionHair:
      gr.scalp_oil_dandruff_01 *= 0.10f; gr.hair_wetness_01 = 0.88f;
      gr.skin_wetness_01 = std::max(gr.skin_wetness_01, 0.55f); gr.hair_tangle_01 *= 0.55f;
      out.chained_followups.push_back(A::TowelAndDryHair);
      break;
    case A::TowelAndDryHair:
      gr.hair_wetness_01 *= 0.12f; gr.skin_wetness_01 *= 0.15f;
      if (th.skin_temp_c < 33.2f) th.skin_temp_c += 0.35f;
      th.thermal_discomfort_signed *= 0.65f;
      break;
    case A::CombAndTiePonytail:
      gr.hair_tangle_01 *= 0.12f; gr.hair_tied_ponytail = true; th.appearance_checked_recently = true;
      if (th.skin_temp_c > 33.6f) th.skin_temp_c -= 0.18f;
      mn.mood_valence_01 += 0.03f;
      break;
    case A::CleanOuterEarGently: gr.outer_ear_wax_01 *= 0.14f; break;
    case A::BlowNoseWithTissue: gr.nasal_mucus_01 *= 0.15f; gr.hand_contamination_01 += 0.16f; break;
    case A::WipeEyesMorning: gr.morning_eye_crust_01 = 0.0f; mn.morning_alertness_01 += 0.06f; break;
    case A::TrimAndFileNails: gr.nail_overgrowth_01 = 0.05f; break;
    case A::GroomShaveOrTrimBodyHair: gr.body_hair_groom_need_01 = 0.05f; gr.skin_hydration_01 -= 0.04f; break;
    case A::IntimateBidetWash:
      gr.intimate_cleanliness_01 = 0.98f; gr.intimate_moisture_residue_01 = 0.03f; gr.skin_sweat_residue_01 *= 0.65f;
      mb.pelvic_floor_hold_effort_01 *= 0.50f; mn.mood_valence_01 += 0.05f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      state_.intimate.post_resolution_wash_pending = false;
#endif
      break;
    case A::WashHandsWithSoap: gr.hand_contamination_01 = 0.02f; gr.skin_wetness_01 = std::max(gr.skin_wetness_01, 0.08f); break;
    case A::ChangeDampOrSweatyClothes:
      th.garment_wetness_01 = 0.0f; th.garment_sweat_odor_01 = 0.0f; th.wearing_warm_outer_layer = false;
      th.current_outfit = (state_.planned_activity == ConsciousPlannedActivity::Gymnastics)
                              ? ConsciousOutfitKind::GymnasticsActivewear : ConsciousOutfitKind::CasualDaywear;
      th.skin_temp_c += (th.skin_temp_c < 33.0f) ? 0.45f : -0.20f;
      th.thermal_discomfort_signed *= 0.45f; mn.mood_valence_01 += 0.04f;
      if (gr.intimate_cleanliness_01 < 0.78f || gr.intimate_moisture_residue_01 >= 0.35f) out.chained_followups.push_back(A::IntimateBidetWash);
      break;

    // 5. NutritionHydration
    case A::PreemptiveDrinkWater:
      mb.hydration_01 += 0.18f; mb.thirst_01 -= 0.38f;
      gr.lip_moisture_01 += 0.07f; gr.skin_hydration_01 += 0.03f;
      if (mn.heart_rate_bpm > 75.0f) mn.heart_rate_bpm -= 2.5f;
      mn.fatigue_01 -= 0.04f; w.dizziness_01 *= 0.70f;
      break;
    case A::MakeWarmTeaOrHydrate:
      mb.hydration_01 += 0.14f; mb.thirst_01 -= 0.32f; gr.lip_moisture_01 += 0.06f;
      th.core_temp_c += 0.09f; th.skin_temp_c += 0.38f; bd.neck_calf_tension_01 *= 0.85f;
      mn.sympathetic_stress_01 -= 0.12f; mn.cortisol_01 -= 0.06f; mn.mood_valence_01 += 0.07f;
      break;
    case A::EatBalancedMeal:
      mb.hunger_01 = 0.08f; mb.stomach_fullness_01 = 0.78f; mb.time_since_meal_min = 0.0f;
      mb.reflux_risk_01 = 0.52f; mb.hydration_01 += 0.06f;
      gr.oral_plaque_01 += 0.06f; gr.interdental_debris_01 += 0.08f; gr.breath_staleness_01 += 0.06f;
      mn.vagal_tone_01 += 0.06f; mn.fatigue_01 -= 0.08f; mn.mood_valence_01 += 0.08f;
      break;
    case A::EatLightPreWorkoutSnack:
      mb.hunger_01 *= 0.35f; mb.stomach_fullness_01 = std::min(0.45f, mb.stomach_fullness_01 + 0.22f);
      mb.time_since_meal_min = 0.0f; gr.oral_plaque_01 += 0.02f;
      bd.warmup_readiness_01 += 0.12f; mn.fatigue_01 -= 0.06f; mn.mood_valence_01 += 0.04f;
      break;
    case A::SitUprightAfterMeal:
      mb.reflux_risk_01 *= 0.18f; mb.stomach_fullness_01 *= 0.88f; mb.time_since_meal_min += 20.0f;
      mn.heart_rate_bpm -= 2.0f;
      break;

    // 6. EliminationPlanning
    case A::PreemptiveToiletBeforeActivity:
      mb.bladder_ml = std::min(mb.bladder_ml, 12.0f); mb.bladder_urge_01 = 0.01f;
      mb.pelvic_floor_hold_effort_01 = 0.0f; mb.seated_on_toilet = false; mb.voided_before_planned_activity = true;
      break;
    case A::ConsciousPelvicFloorHold:
      mb.pelvic_floor_hold_effort_01 = 0.80f; state_.current_room = R::Bathroom;
      out.chained_followups.push_back(A::RelaxAndStrainOnToilet);
      break;
    case A::RelaxAndStrainOnToilet:
      mb.seated_on_toilet = true; mb.bladder_ml = 10.0f; mb.bladder_urge_01 = 0.01f;
      if (mb.bowel_urge_01 >= 0.45f || mb.rectal_stool_ml >= 150.0f) {
        mb.rectal_stool_ml = 15.0f; mb.bowel_urge_01 = 0.02f;
        gr.intimate_cleanliness_01 = std::min(gr.intimate_cleanliness_01, 0.62f);
      }
      mb.pelvic_floor_hold_effort_01 = 0.0f; env.toilet_needs_flush_check = true;
      gr.hand_contamination_01 = std::max(gr.hand_contamination_01, 0.55f);
      out.chained_followups.push_back(A::FlushAndSanitizeCheck);
      out.chained_followups.push_back(A::WashHandsWithSoap);
      break;
    case A::FlushAndSanitizeCheck: env.toilet_needs_flush_check = false; mb.seated_on_toilet = false; env.room_odor_01 *= 0.60f; break;

    // 7. MentalEmotional
    case A::BoxBreathing4444:
      mn.sympathetic_stress_01 -= 0.38f; mn.heart_rate_bpm -= 16.0f; mn.vagal_tone_01 += 0.22f; mn.cortisol_01 -= 0.14f;
      bd.neck_calf_tension_01 *= 0.78f; bd.posture_slouch_01 *= 0.65f; w.pain_01 *= 0.86f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      state_.intimate.autonomic_arousal_01 *= 0.72f;
#endif
      break;
    case A::Breathing478Calm:
      mn.sympathetic_stress_01 -= 0.42f; mn.heart_rate_bpm -= 18.0f; mn.vagal_tone_01 += 0.25f; mn.cortisol_01 -= 0.16f;
      bd.neck_calf_tension_01 *= 0.76f; bd.posture_slouch_01 *= 0.65f; w.pain_01 *= 0.84f;
      if (is_evening_wind_down(state_)) mn.melatonin_01 += 0.08f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      state_.intimate.autonomic_arousal_01 *= 0.68f;
#endif
      break;
    case A::GuidedMatMeditation:
      mn.cortisol_01 *= 0.48f; mn.sympathetic_stress_01 *= 0.52f; mn.vagal_tone_01 += 0.24f;
      mn.heart_rate_bpm -= 12.0f; mn.mood_valence_01 += 0.12f; mn.fatigue_01 -= 0.08f;
      bd.neck_calf_tension_01 *= 0.65f; mn.acute_startle_frustration_01 *= 0.40f;
      break;
    case A::EyeRestWindowLook202020: bd.screen_focus_min = 0.0f; bd.eye_strain_01 *= 0.18f; mn.sympathetic_stress_01 -= 0.04f; break;
    case A::MoodLiftDanceOrMusic:
      env.music_playing = true; mn.mood_valence_01 += 0.30f; mn.sympathetic_stress_01 -= 0.14f; mn.heart_rate_bpm += 10.0f;
      th.skin_temp_c += 0.28f; bd.posture_slouch_01 *= 0.40f; bd.venous_leg_heaviness_01 *= 0.65f; gr.skin_sweat_residue_01 += 0.05f;
      break;
    case A::CognitiveReappraisalPause: mn.acute_startle_frustration_01 *= 0.18f; mn.sympathetic_stress_01 -= 0.20f; mn.heart_rate_bpm -= 8.0f; mn.mood_valence_01 += 0.10f; break;
    case A::TidyFloorClothesAndRoom: env.floor_clothes_count = 0u; mn.mood_valence_01 += 0.06f; mn.sympathetic_stress_01 -= 0.05f; break;

    // 8. SleepHygiene
    case A::OpenCurtainsMorningDaylight: env.curtains_open = true; env.indoor_light_lux = std::max(env.indoor_light_lux, 540.0f); mn.morning_alertness_01 += 0.28f; mn.melatonin_01 *= 0.30f; break;
    case A::DimLightsEveningWindDown: env.indoor_light_lux = std::min(env.indoor_light_lux, 35.0f); mn.melatonin_01 += 0.24f; mn.sympathetic_stress_01 -= 0.08f; break;
    case A::CloseCurtainsForPrivacyOrSleep:
      env.curtains_open = false;
      if (is_evening_wind_down(state_)) { env.indoor_light_lux = std::min(env.indoor_light_lux, 30.0f); mn.melatonin_01 += 0.08f; }
      break;
    case A::SetAlarmAndGoToBed:
      env.alarm_set_for_morning = true; mn.in_bed_sleeping = true;
      th.current_outfit = ConsciousOutfitKind::Sleepwear; th.wearing_warm_outer_layer = false;
      env.bed_duvet_pulled_up = (env.room_temp_c < 23.0f);
      mn.melatonin_01 += 0.14f; mn.heart_rate_bpm -= 6.0f; mn.sympathetic_stress_01 -= 0.12f;
      break;

    // 9. MirrorWardrobe
    case A::MirrorPostureAndAppearanceCheck: th.appearance_checked_recently = true; bd.posture_slouch_01 *= 0.45f; break;
    case A::AdjustSlippingStrapsOrHem: th.garment_strap_or_hem_misaligned = false; break;
    case A::SelectActivityAppropriateOutfit: {
      const ConsciousOutfitKind target = desired_outfit_for_state(state_);
      th.current_outfit = target; th.wearing_warm_outer_layer = (target == ConsciousOutfitKind::WarmHoodieLounge);
      th.garment_wetness_01 = 0.0f; th.garment_sweat_odor_01 = 0.0f;
    } break;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    // 10. IntimatePrivacy (FULL edition ONLY)
    case A::VerifyRoomPrivacyDoorCurtains:
      state_.door_closed_private = true; env.curtains_open = false; state_.privacy_verified = !state_.others_present_or_visible;
      if (state_.privacy_verified) mn.sympathetic_stress_01 -= 0.05f;
      break;
    case A::PrivateArousalDownRegulate:
      state_.intimate.autonomic_arousal_01 *= 0.22f;
      mn.heart_rate_bpm -= 10.0f; mn.sympathetic_stress_01 -= 0.16f; mn.vagal_tone_01 += 0.14f; mn.cortisol_01 -= 0.06f;
      th.skin_temp_c -= 0.30f; bd.neck_calf_tension_01 *= 0.82f;
      break;
    case A::PrivateIntimateResolutionAndWash:
      state_.intimate.autonomic_arousal_01 = 0.04f; state_.intimate.private_resolution_completed = true;
      state_.intimate.post_resolution_wash_pending = false; state_.intimate.refractory_parasympathetic_rest_01 = 0.88f;
      gr.intimate_cleanliness_01 = 0.98f; gr.intimate_moisture_residue_01 = 0.03f; gr.hand_contamination_01 = 0.02f;
      th.garment_wetness_01 = 0.0f; th.garment_sweat_odor_01 = 0.0f;
      mb.thirst_01 += 0.05f; bd.neck_calf_tension_01 *= 0.60f;
      mn.vagal_tone_01 += 0.22f; mn.sympathetic_stress_01 -= 0.26f; mn.cortisol_01 -= 0.16f;
      mn.heart_rate_bpm -= 12.0f; mn.mood_valence_01 += 0.14f;
      if (is_evening_wind_down(state_)) { mn.melatonin_01 += 0.06f; mn.sleep_pressure_01 += 0.06f; }
      out.chained_followups.push_back(A::IntimateBidetWash);
      out.chained_followups.push_back(A::WashHandsWithSoap);
      break;
#endif
    case A::Count: break;
  }

  state_.sim_time_s += static_cast<double>(meta.default_duration_s);
  state_.time_of_day_hours = wrap_hours_24(state_.time_of_day_hours + (meta.default_duration_s / 3600.0f));
  sanitize_state();

  last_executed_time_s_[action_index(id)] = state_.sim_time_s;
  execution_counts_[action_index(id)] += 1u;

  out.executed = true;
  out.delta_room_temp_c = state_.env.room_temp_c - room_t0;
  out.delta_skin_temp_c = state_.thermal.skin_temp_c - skin_t0;
  out.delta_bleeding_ml_s = state_.wound.bleeding_ml_s - bleed0;
  out.delta_sebum_ug_cm2 = state_.grooming.forehead_sebum_ug_cm2 - sebum0;
  out.delta_heart_rate_bpm = state_.mental.heart_rate_bpm - hr0;
  out.delta_stress_01 = state_.mental.sympathetic_stress_01 - stress0;
  out.delta_hydration_01 = state_.metabolic.hydration_01 - hyd0;
  out.delta_bladder_ml = state_.metabolic.bladder_ml - bladder0;
  out.delta_intimate_cleanliness_01 = state_.grooming.intimate_cleanliness_01 - intim0;
  out.delta_melatonin_01 = state_.mental.melatonin_01 - mel0;

  char summary_buf[256];
  std::snprintf(
      summary_buf, sizeof(summary_buf),
      "Executed %s (%s) dur=%.0fs dRoomT=%+.2fC dSkinT=%+.2fC dBleed=%+.3fmL/s dSebum=%+.1fug/cm2 dHR=%+.1fbpm",
      meta.slug, conscious_reason_name(out.reasoning_code), static_cast<double>(out.duration_s),
      static_cast<double>(out.delta_room_temp_c), static_cast<double>(out.delta_skin_temp_c),
      static_cast<double>(out.delta_bleeding_ml_s), static_cast<double>(out.delta_sebum_ug_cm2),
      static_cast<double>(out.delta_heart_rate_bpm));
  out.summary = summary_buf;
  history_.push_back(out);
  return out;
}

ConsciousActionOutcome ConsciousSelfRegulationEngine::step_autonomous_conscious_action(
    float min_utility_threshold) {
  const ConsciousDecision dec = choose_next_conscious_action(min_utility_threshold);
  return dec.has_action ? execute_conscious_action(dec.action_id, /*is_manual_trigger=*/false)
                        : ConsciousActionOutcome{};
}

std::vector<ConsciousActionOutcome> ConsciousSelfRegulationEngine::run_autonomous_conscious_chain(
    uint32_t max_steps, float min_utility_threshold) {
  std::vector<ConsciousActionOutcome> chain;
  const uint32_t limit = std::min(max_steps, 32u);
  chain.reserve(limit);
  for (uint32_t step = 0u; step < limit; ++step) {
    ConsciousActionOutcome outcome = step_autonomous_conscious_action(min_utility_threshold);
    if (!outcome.executed) break;
    chain.push_back(std::move(outcome));
  }
  return chain;
}

// ============================================================================
// Passive Drift & Direct POD Bridge to ApartmentLifeController
// ============================================================================

void ConsciousSelfRegulationEngine::advance_passive_drift_minutes(float dt_min) noexcept {
  if (!std::isfinite(dt_min) || dt_min <= 0.0f) return;
  const float mins = clampf(dt_min, 0.0f, 360.0f);
  const float hrs = mins / 60.0f;

  state_.sim_time_s += static_cast<double>(mins * 60.0f);
  state_.time_of_day_hours = wrap_hours_24(state_.time_of_day_hours + hrs);
  state_.metabolic.bladder_ml += 0.85f * mins;
  state_.metabolic.bladder_urge_01 = clamp01(
      (state_.metabolic.bladder_ml - 140.0f) / std::max(150.0f, state_.metabolic.bladder_capacity_ml - 140.0f));
  state_.metabolic.hydration_01 -= 0.025f * hrs;
  state_.metabolic.thirst_01 += 0.06f * hrs;
  state_.metabolic.hunger_01 += 0.08f * hrs;
  state_.metabolic.time_since_meal_min += mins;
  state_.grooming.oral_plaque_01 += 0.045f * hrs;
  state_.grooming.forehead_sebum_ug_cm2 += 9.0f * hrs;
  state_.env.room_co2_ppm = state_.env.window_open
      ? (state_.env.room_co2_ppm + (440.0f - state_.env.room_co2_ppm) * clamp01(mins / 20.0f))
      : (state_.env.room_co2_ppm + 45.0f * hrs);
  // Coupled micro-climate skin drift and evaporative drying of damp skin/hair/garments.
  const float insul_c = (state_.thermal.wearing_warm_outer_layer ? 1.4f : 0.0f) +
                        (state_.env.bed_duvet_pulled_up ? 1.6f : 0.0f) -
                        (1.1f * state_.grooming.skin_wetness_01 + 0.8f * state_.thermal.garment_wetness_01);
  const float target_skin_c = clampf(33.2f + 0.16f * (state_.env.room_temp_c - 22.0f) + 0.35f * insul_c, 28.0f, 36.8f);
  state_.thermal.skin_temp_c += (target_skin_c - state_.thermal.skin_temp_c) * clamp01(mins / 45.0f);
  state_.thermal.thermal_discomfort_signed = clampf((state_.thermal.skin_temp_c - 33.2f) / 2.2f, -1.0f, 1.0f);
  state_.grooming.skin_wetness_01 *= std::exp(-mins / 18.0f);
  state_.grooming.hair_wetness_01 *= std::exp(-mins / 45.0f);
  state_.thermal.garment_wetness_01 *= std::exp(-mins / 60.0f);
  if (state_.current_posture == P::SeatedUpright) {
    state_.body.continuous_sitting_min += mins;
    state_.body.posture_slouch_01 += 0.12f * hrs;
    state_.body.neck_calf_tension_01 += 0.08f * hrs;
    state_.body.venous_leg_heaviness_01 += 0.07f * hrs;
  }
  if (state_.mental.in_bed_sleeping) {
    state_.mental.sleep_pressure_01 -= 0.14f * hrs;
    state_.mental.fatigue_01 -= 0.12f * hrs;
    state_.body.doms_01 -= 0.08f * hrs;
  } else {
    state_.mental.sleep_pressure_01 += 0.055f * hrs;
  }
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  state_.intimate.refractory_parasympathetic_rest_01 -= 0.35f * hrs;
  state_.intimate.autonomic_arousal_01 -= 0.16f * hrs;
#endif
  sanitize_state();
}

void ConsciousSelfRegulationEngine::sync_from_apartment_life(
    const LivingCharacterState& character, const SkinSurfaceBridgeState& skin,
    const OralSalivaBridgeState& oral, const ToiletInteractionSession* toilet) noexcept {
  state_.age_years = clamp_adult_age_f(static_cast<double>(character.age_years));
  state_.sex = character.sex;
  state_.height_m = clampf(character.height_m, 1.35f, 2.25f);
  state_.metabolic.hydration_01 = clamp01(character.hydration_01);
  state_.metabolic.thirst_01 = clamp01(1.0f - character.hydration_01);
  state_.metabolic.bladder_capacity_ml = clampf(character.bladder_capacity_ml, 250.0f, 750.0f);
  state_.metabolic.bladder_ml = clampf(character.bladder_volume_ml, 0.0f, state_.metabolic.bladder_capacity_ml);
  state_.metabolic.bladder_urge_01 = clamp01(character.bladder_urge_01);
  state_.metabolic.rectal_stool_ml = clampf(character.rectal_stool_volume_ml, 0.0f, 400.0f);
  state_.metabolic.bowel_urge_01 = clamp01(character.bowel_urge_01);
  state_.metabolic.time_since_meal_min = clampf(character.time_since_meal_min, 0.0f, 1440.0f);
  state_.thermal.skin_temp_c = clampf(skin.skin_temp_c, 22.0f, 41.0f);
  state_.grooming.forehead_sebum_ug_cm2 = clampf(skin.skin_sebum_ug_cm2, 5.0f, 450.0f);
  state_.grooming.skin_wetness_01 = clamp01(skin.skin_wetness_01);
  state_.grooming.hair_wetness_01 = clamp01(skin.hair_wetness_01);
  state_.grooming.skin_sweat_residue_01 = clamp01(skin.surface_sweat_residue_01);
  state_.grooming.scalp_oil_dandruff_01 = clamp01(skin.surface_dandruff_residue_01);
  state_.grooming.lip_moisture_01 = clamp01(oral.oral_hydration_01);
  state_.mental.heart_rate_bpm = clampf(character.heart_rate_bpm, 42.0f, 200.0f);
  state_.mental.vagal_tone_01 = clamp01(character.vagal_tone_01);
  state_.mental.fatigue_01 = clamp01(character.fatigue_01);
  state_.mental.in_bed_sleeping = (character.activity == ActivityMode::Sleeping);
  if (character.activity == ActivityMode::YogaExercise && character.fatigue_01 > 0.45f) {
    state_.body.doms_01 = std::max(state_.body.doms_01, 0.35f * character.fatigue_01);
  }
  if (toilet != nullptr) {
    state_.metabolic.seated_on_toilet = toilet->seated_on_toilet;
    state_.env.toilet_needs_flush_check =
        (toilet->bowl.bowl_urine_ml > 5.0f || toilet->bowl.bowl_stool_volume_ml > 5.0f) && !toilet->bowl.flush_active;
  }
  sanitize_state();
}

void ConsciousSelfRegulationEngine::apply_to_apartment_life(
    LivingCharacterState& character, SkinSurfaceBridgeState& skin,
    OralSalivaBridgeState& oral, ToiletInteractionSession* toilet) const noexcept {
  const ConsciousSelfRegState s = sanitized_copy(state_);
  character.age_years = s.age_years; character.sex = s.sex; character.height_m = s.height_m;
  character.hydration_01 = s.metabolic.hydration_01;
  character.bladder_volume_ml = std::min(s.metabolic.bladder_ml, character.bladder_capacity_ml);
  character.bladder_urge_01 = s.metabolic.bladder_urge_01;
  character.rectal_stool_volume_ml = std::min(s.metabolic.rectal_stool_ml, character.rectal_capacity_ml);
  character.bowel_urge_01 = s.metabolic.bowel_urge_01;
  character.time_since_meal_min = s.metabolic.time_since_meal_min;
  skin.skin_temp_c = s.thermal.skin_temp_c; skin.skin_sebum_ug_cm2 = s.grooming.forehead_sebum_ug_cm2;
  skin.skin_wetness_01 = s.grooming.skin_wetness_01; skin.hair_wetness_01 = s.grooming.hair_wetness_01;
  skin.skin_water_ml = s.grooming.skin_wetness_01 * skin.skin_max_water_ml;
  skin.hair_water_ml = s.grooming.hair_wetness_01 * skin.hair_max_water_ml;
  skin.surface_sweat_residue_01 = s.grooming.skin_sweat_residue_01;
  skin.surface_dandruff_residue_01 = s.grooming.scalp_oil_dandruff_01;
  character.skin_temp_c = skin.skin_temp_c; character.skin_sebum_ug_cm2 = skin.skin_sebum_ug_cm2;
  character.skin_wetness_01 = skin.skin_wetness_01; character.hair_wetness_01 = skin.hair_wetness_01;
  oral.oral_hydration_01 = clamp01(0.50f * s.metabolic.hydration_01 + 0.50f * s.grooming.lip_moisture_01);
  character.heart_rate_bpm = s.mental.heart_rate_bpm;
  character.vagal_tone_01 = s.mental.vagal_tone_01;
  character.fatigue_01 = s.mental.fatigue_01;
  if (toilet != nullptr) {
    toilet->seated_on_toilet = s.metabolic.seated_on_toilet;
    if (!s.env.toilet_needs_flush_check) {
      toilet->bowl.bowl_urine_ml = 0.0f; toilet->bowl.bowl_stool_volume_ml = 0.0f; toilet->bowl.bowl_turbidity_01 = 0.0f;
    }
  }
}

}  // namespace bs::scene
