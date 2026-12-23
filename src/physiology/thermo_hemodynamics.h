// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 3.5 Regional Thermoregulation, Hemodynamics / Baroreflex, Trauma Injury Survival Triage,
 * and Adult Endocrine / Hormone Axis Engine (`bs_physiology`).
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "core/body_params.h"

namespace bs::physiology {

struct ThermalEnvironment {
  float ambient_temp_c = 22.0f;        // Air temperature (-40..+55 C)
  float wind_speed_mps = 0.25f;        // Convective wind speed (0..35 m/s)
  float relative_humidity_01 = 0.45f;  // [0.05..1.0] affects evaporative sweat cooling limit
  float clothing_clo = 0.65f;          // 0.05 unclothed, 0.65 casual indoor, 1.8 winter coat, 3.5 arctic
  float activity_mets = 1.15f;         // 1.0 quiet rest, 3.5 brisk walk, 8.0 run, 12.0 sprint
  float exposure_minutes = 30.0f;      // Duration of thermal exposure (minutes)
};

struct RegionalThermalState {
  float core_temp_c = 37.0f;
  float head_face_temp_c = 34.4f;
  float trunk_temp_c = 33.8f;
  float arms_temp_c = 33.0f;
  float hands_fingers_temp_c = 31.8f;  // Vasoconstricts dramatically first in cold!
  float legs_temp_c = 32.4f;
  float feet_toes_temp_c = 30.5f;

  float basal_metabolic_w = 78.0f;
  float exercise_heat_w = 12.0f;
  float shivering_heat_w = 0.0f;
  float total_heat_production_w = 90.0f;
  float heat_loss_w = 90.0f;
  float cutaneous_perfusion_mult = 1.0f; // 0.08 severe vasoconstriction .. 6.0 peak vasodilation
  float sweat_rate_ml_per_hr = 0.0f;
  float digit_frostbite_risk_01 = 0.0f;
  float hyperthermia_risk_01 = 0.0f;
  std::string thermal_status;
};

enum class MedicalCareSetting : uint8_t {
  Level1TraumaCenter = 0u,
  UrbanEMS15Min = 1u,
  RuralEMS60Min = 2u,
  WildernessRemote = 3u,
};

struct HemodynamicInput {
  float activity_mets = 1.1f;
  float acute_stress_01 = 0.0f;          // Sympathetic adrenaline surge [0..1]
  float blood_loss_ml = 0.0f;            // Acute hemorrhagic blood loss (0..3200 mL)
  float core_temp_c = 37.0f;             // Hypothermia impairs coagulopathy & survival
  bool supine_posture = false;
  std::array<uint8_t, 6> ais_regions{};  // Head, Face, Chest, Abdomen, Extremity, External [0..6]
  MedicalCareSetting care_setting = MedicalCareSetting::UrbanEMS15Min;
};

struct HemodynamicAndTriageResult {
  float blood_volume_ml = 4500.0f;
  float blood_loss_fraction = 0.0f;
  uint8_t shock_class_0_to_4 = 0u;       // ATLS Hemorrhagic Shock Class 0..4
  float systolic_bp_mmhg = 114.0f;
  float diastolic_bp_mmhg = 72.0f;
  float map_mmhg = 86.0f;
  float pulse_pressure_mmhg = 42.0f;
  float heart_rate_bpm = 66.0f;
  float stroke_volume_ml = 70.0f;
  float cardiac_output_l_min = 4.6f;
  float arterial_stiffness_index = 1.0f; // Rises with adult age 23 -> 85 & low elastin!

  uint32_t injury_severity_score = 0u;   // Canonical Baker ISS (0..75, sum of squares of top 3 AIS regions)
  float survival_probability_01 = 0.999f;// TRISS/ATLS-inspired conditional survival probability
  std::string triage_category;
};

struct EndocrineInput {
  float circadian_hour_0_24 = 9.0f;      // Local solar time (0..24 h): cortisol peaks ~8h, melatonin ~2h!
  float acute_stress_01 = 0.0f;          // HPA axis + adrenal medulla surge
  float exercise_01 = 0.0f;              // Endorphin + adrenaline + glucagon modulation
  float postprandial_glucose_01 = 0.35f; // [0 = fasted, 1 = post-meal peak] drives insulin vs glucagon
  float social_affection_01 = 0.25f;     // Oxytocin / serotonin / dopamine modulation
};

struct EndocrineProfile {
  float cortisol_nmol_l = 320.0f;
  float adrenaline_pmol_l = 180.0f;
  float noradrenaline_pmol_l = 1450.0f;
  float testosterone_nmol_l = 1.3f;      // Female ~0.5-2.4 nmol/L; Male ~10-32 nmol/L
  float estradiol_pmol_l = 380.0f;       // Female cycle-dependent ~120-1100 pmol/L; postmenopausal <90; Male ~60-150
  float progesterone_nmol_l = 8.0f;
  float insulin_pmol_l = 65.0f;
  float glucagon_ng_l = 68.0f;
  float free_t3_pmol_l = 5.1f;
  float free_t4_pmol_l = 15.8f;
  float melatonin_pg_ml = 8.0f;
  float beta_endorphin_pg_ml = 22.0f;
  float oxytocin_pg_ml = 18.0f;
  float dopamine_relative_01 = 0.50f;
  float serotonin_relative_01 = 0.55f;
};

/// Evaluates multi-node regional adult thermoregulation across 7 body zones.
[[nodiscard]] RegionalThermalState evaluate_regional_thermoregulation(
    const BodyGenome& genome,
    const ThermalEnvironment& env);

/// Evaluates systemic hemodynamics, baroreflex compensation, ATLS shock class, Baker ISS,
/// and context-dependent trauma survival probability.
[[nodiscard]] HemodynamicAndTriageResult evaluate_hemodynamics_and_survival(
    const BodyGenome& genome,
    const HemodynamicInput& in);

/// Evaluates adult sex-, age-, circadian-, metabolic-, and stress-coupled plasma hormone concentrations.
[[nodiscard]] EndocrineProfile evaluate_endocrine_profile(
    const BodyGenome& genome,
    const EndocrineInput& in) noexcept;

}  // namespace bs::physiology
