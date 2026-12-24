// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 2 Clinical Adult Respiratory Mechanics, GLI-2012 Spirometry, Pleural/Alveolar
 * Pressures, Alveolar Gas Equation, & Severinghaus O2-Hb Dissociation Engine (`bs_physiology`).
 *
 * Strictly adult (18.0-95.0 years). Couples directly with `BodyGenome` and Wave 1
 * `CardiacCycleState` (cardiac output -> V/Q ratio) to drive real-time 3D 5-lobe lung
 * ventilation, bronchial traction dilation, and asymmetric diaphragm descent (`morph=1, rig=1`).
 */
#pragma once

#include <cstdint>
#include <string>

#include "core/body_params.h"

namespace bs::physiology {

enum class RespiratoryPhase : uint8_t {
  EarlyInspiration = 0u,
  PeakInspiration = 1u,
  EarlyExpiration = 2u,
  LateExpirationPause = 3u,
};

struct RespiratoryCycleInput {
  float respiration_phase_01 = 0.25f;  // [0, 1): 0.0 = end-expiratory FRC, ~0.37 = end-inspiratory peak
  float metabolic_mets = 1.2f;         // 1.0 (rest) .. 18.0 (peak aerobic exercise)
  float breath_effort_01 = 0.0f;       // 0.0 = quiet tidal breath, 1.0 = maximal vital capacity maneuver
  float fio2_fraction = 0.2093f;       // Inspired O2 fraction (0.2093 room air .. 1.00 supplemental O2)
  float altitude_m = 0.0f;             // Elevation above sea level (m) for barometric pressure
  float cardiac_output_l_min = 5.4f;   // Pulmonary perfusion Q (L/min) from Wave 1 CardiacCycleState
  float body_temp_c = 36.8f;           // Core temperature (C) for Bohr O2-Hb shift
  float arterial_ph = 7.40f;           // Arterial pH for Bohr shift
};

struct RespiratoryCycleState {
  RespiratoryPhase phase = RespiratoryPhase::EarlyInspiration;
  std::string phase_name;
  float phase_01 = 0.0f;

  // GLI-2012 Adult Static Lung Volumes & Spirometry (Liters)
  float tlc_l = 4.95f;                 // Total Lung Capacity
  float fvc_l = 3.85f;                 // Forced Vital Capacity
  float fev1_l = 3.22f;                // Forced Expiratory Volume in 1s
  float fev1_fvc_ratio = 0.836f;       // Tiffeneau-Pinelli index
  float frc_l = 2.48f;                 // Functional Residual Capacity (resting end-expiratory volume)
  float rv_l = 1.10f;                  // Residual Volume (increases with senescent loss of elastic recoil)
  float ic_l = 2.47f;                  // Inspiratory Capacity (TLC - FRC)
  float erv_l = 1.38f;                 // Expiratory Reserve Volume (FRC - RV)
  float anatomical_dead_space_ml = 138.0f;

  // Dynamic Cycle Ventilation
  float respiratory_rate_bpm = 13.5f;  // Breaths per minute
  float tidal_volume_ml = 480.0f;      // mL per breath
  float minute_ventilation_l_min = 6.48f;
  float alveolar_ventilation_l_min = 4.62f;
  float current_lung_volume_l = 2.72f; // Instantaneous thoracic gas volume (L)
  float airflow_l_s = 0.0f;            // +L/s inspiratory inflow, -L/s expiratory outflow

  // Pleural, Alveolar & Mechanical Properties
  float intrapleural_pressure_cmh2o = -5.5f;   // -5 cmH2O FRC -> -8 cmH2O quiet peak -> -24 cmH2O max effort
  float alveolar_pressure_cmh2o = 0.0f;        // -1 cmH2O mid-insp -> +1 cmH2O mid-exp
  float transpulmonary_pressure_cmh2o = 5.5f;  // P_alv - P_pl
  float static_compliance_l_per_cmh2o = 0.19f; // Lung compliance C_L (L/cmH2O)
  float airway_resistance_cmh2o_s_l = 1.6f;    // Raw (cmH2O*s/L)
  float diaphragm_excursion_mm = 15.0f;        // Peak dome descent (mm: ~15 rest -> ~58 maximal inspiration)

  // Alveolar Gas Equation & Arterial Oxygen Transport
  float p_atm_mmhg = 760.0f;
  float pao2_alveolar_mmhg = 102.0f;   // PAO2
  float pao2_arterial_mmhg = 95.0f;    // PaO2
  float paco2_arterial_mmhg = 39.5f;   // PaCO2
  float aa_gradient_mmhg = 7.0f;       // A-a O2 gradient (increases with adult age)
  float sao2_pct = 97.6f;              // Arterial oxyhemoglobin saturation (%)
  float cao2_ml_per_dl = 18.6f;        // Arterial O2 content (mL O2 / dL blood)
  float vq_ratio = 0.85f;              // Global alveolar ventilation / perfusion ratio (V_A / Q)

  // 3D Biomechanical Coupling Weights for Phase 4.2 Respiratory Organ Engine
  float lung_inflation_01 = 0.0f;      // 0 = FRC end-expiratory, 1 = quiet tidal peak (up to 2.2 on max effort)
  float diaphragm_descent_01 = 0.0f;   // 0 = relaxed high dome, 1 = peak quiet tidal descent (up to 2.4 max)
  float rib_pump_handle_01 = 0.0f;     // Superior-anterior sternal & upper-rib elevation
  float rib_bucket_handle_01 = 0.0f;   // Lateral lower-rib (ribs 7-10) transverse flaring
  float bronchial_dilation_01 = 0.0f;  // Radial traction bronchodilation during inspiration
};

/// Evaluates GLI-2012 adult spirometry, dynamic respiratory mechanics, pleural/alveolar pressures,
/// alveolar gas exchange, and Severinghaus O2-Hb saturation at normalized phase `respiration_phase_01`.
[[nodiscard]] RespiratoryCycleState evaluate_respiratory_cycle(
    const BodyGenome& genome,
    const RespiratoryCycleInput& in);

[[nodiscard]] const char* respiratory_phase_name(RespiratoryPhase p) noexcept;

}  // namespace bs::physiology
