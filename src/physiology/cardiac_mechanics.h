// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 1 Wiggers Cardiac Cycle, 6-Compartment Hemodynamics, 4-Valve Aperture
 * Kinematics, Phonocardiogram (S1/S2), and Synthesized Lead II ECG Engine (`bs_physiology`).
 *
 * Couples directly with `BodyGenome` and `evaluate_hemodynamics_and_survival()` to drive
 * both physiological diagnostics and 3D real-time beating-heart mechanics (`morph=1, rig=1`).
 */
#pragma once

#include <cstdint>
#include <string>

#include "core/body_params.h"
#include "physiology/thermo_hemodynamics.h"

namespace bs::physiology {

enum class WiggersPhase : uint8_t {
  AtrialSystole = 0u,
  IsovolumetricContraction = 1u,
  RapidEjection = 2u,
  ReducedEjection = 3u,
  IsovolumetricRelaxation = 4u,
  RapidPassiveFilling = 5u,
  Diastasis = 6u,
};

struct CardiacCycleInput {
  float cardiac_phase_01 = 0.0f;    // Normalized cycle phase [0, 1); 0.0 = P-wave onset
  float respiration_phase_01 = 0.2f;// [0, 1): drives inspiratory physiological S2 split & sinus arrhythmia
  HemodynamicInput hemo{};
};

struct CardiacCycleState {
  WiggersPhase phase = WiggersPhase::Diastasis;
  std::string phase_name;
  float phase_01 = 0.0f;

  // Global cycle parameters (sex-, age-, BSA-, activity- & shock-coupled)
  float heart_rate_bpm = 66.0f;
  float rr_interval_ms = 909.0f;
  float total_heart_mass_g = 248.0f;
  float lv_mass_g = 98.0f;
  float lv_edv_ml = 128.0f;
  float lv_esv_ml = 45.0f;
  float stroke_volume_ml = 83.0f;
  float ejection_fraction_pct = 64.8f;
  float cardiac_output_l_min = 5.48f;
  float systolic_bp_mmhg = 114.0f;
  float diastolic_bp_mmhg = 72.0f;

  // Instantaneous 6-compartment pressures (mmHg)
  float lv_pressure_mmhg = 9.0f;
  float la_pressure_mmhg = 8.0f;
  float aortic_pressure_mmhg = 82.0f;
  float rv_pressure_mmhg = 4.0f;
  float pa_pressure_mmhg = 13.0f;
  float ra_cvp_mmhg = 4.0f;

  // Instantaneous 4-chamber blood volumes (mL)
  float lv_volume_ml = 118.0f;
  float rv_volume_ml = 122.0f;
  float la_volume_ml = 48.0f;
  float ra_volume_ml = 50.0f;

  // All 4 cardiac valve aperture states [0 = tightly closed, 1 = wide open]
  float mitral_open_01 = 0.6f;
  float tricuspid_open_01 = 0.6f;
  float aortic_open_01 = 0.0f;
  float pulmonary_open_01 = 0.0f;

  // Phonocardiogram heart sounds [0..1]
  float s1_lub_intensity_01 = 0.0f;
  float s2_dub_intensity_01 = 0.0f;
  float s2_respiratory_split_ms = 22.0f;

  // Synthesized Lead II ECG (mV) & clinical intervals (ms)
  float ecg_lead2_mv = 0.0f;
  float pr_interval_ms = 152.0f;
  float qrs_duration_ms = 86.0f;
  float qt_interval_ms = 392.0f;
  float qtc_bazett_ms = 411.0f;

  // 3D biomechanical coupling weights for Visceral Organ Engine
  float ventricular_contraction_01 = 0.0f;   // 0 = end-diastole relaxed, 1 = peak end-systole contracted
  float atrial_contraction_01 = 0.0f;        // 0 = relaxed/filled, 1 = peak atrial kick
  float great_vessel_pulse_01 = 0.0f;        // 0 = diastolic elastic recoil, 1 = peak systolic Windkessel dilation
  float electrical_wave_progress_01 = 0.0f;  // 0 = SA node, 0.25 = AV node, 0.45 = His, 0.70 = Purkinje apex
};

/// Evaluates the complete Wiggers cardiac cycle, 4-valve kinematics, phonocardiogram,
/// and Lead II ECG at any normalized phase `cardiac_phase_01 in [0, 1)`.
[[nodiscard]] CardiacCycleState evaluate_cardiac_cycle(
    const BodyGenome& genome,
    const CardiacCycleInput& in);

[[nodiscard]] const char* wiggers_phase_name(WiggersPhase p) noexcept;

}  // namespace bs::physiology
