// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 4: Clinical Gastrointestinal Tract Physiology Engine (`bs_physiology`).
 *
 * Models adult (18.0-95.0 years) GI morphometry (esophageal length, gastric capacity, small &
 * large intestinal length, mucosal absorptive area), regional luminal pH profile (esophageal,
 * gastric HCl/pepsin buffering, duodenal Brunner/bicarbonate neutralization, ileal & colonic
 * SCFA fermentation), motility slow-wave BER & sphincter pressures (LES, pylorus, ileocecal, IAS),
 * gastric emptying half-time (fat/volume-dependent CCK/ileal brake), small/colonic transit,
 * Guyton & Hall 9 L/day intestinal fluid-absorption balance, postprandial splanchnic hyperemia
 * (Celiac + SMA + IMA blood flow coupled to Wave 1 Cardiac Output), and live gastric distension
 * & peristaltic wave drivers for 3D GI organ animation.
 */
#pragma once

#include <string>

#include "core/body_params.h"

namespace bs::physiology {

struct GiPhysiologyInput {
  float prandial_state_01 = 0.0f;    // 0.0 = fasting (>6h MMC), 1.0 = full postprandial meal
  float meal_volume_ml = -1.0f;      // <0 = auto from prandial_state_01 (0..650 mL); else explicit [0..1200 mL]
  float meal_fat_fraction_01 = 0.25f;// [0, 1] lipid fraction (slows gastric emptying via CCK & ileal brake)
  float time_since_meal_min = 35.0f; // Minutes elapsed since meal ingestion (ignored if prandial_state_01 == 0)
  float peristalsis_phase_01 = 0.0f; // [0, 1) live cyclic phase for peristaltic & haustral wave animation
  float vagal_tone_01 = 0.70f;       // 0.0 = sympathetic GI inhibition (stress), 1.0 = parasympathetic rest-and-digest
  float cardiac_output_l_min = 5.4f; // Coupled total cardiac output from Wave 1 cardiac state
  float bristol_scale_1to7 = 3.8f;   // [1.0, 7.0] Bristol Stool Form Scale (3.8 = healthy smooth Type 4 baseline)
  float diarrhea_severity_01 = 0.0f; // [0.0, 1.0] osmotic/secretory malabsorption drive (0.0 = normal baseline)
};

struct GiPhysiologyState {
  // Adult GI Morphometry (height & sex scaled)
  float esophagus_length_cm = 25.0f;
  float gastric_resting_volume_ml = 55.0f;
  float gastric_current_volume_ml = 55.0f;
  float gastric_max_capacity_ml = 1350.0f;
  float small_intestine_length_m = 6.2f;     // Duodenum ~0.25 m + Jejunum ~2.45 m + Ileum ~3.50 m
  float large_intestine_length_m = 1.50f;    // Cecum + Ascending + Transverse + Descending + Sigmoid + Rectum
  float mucosal_absorptive_area_m2 = 34.0f;  // Effective absorptive area (plicae + villi + microvilli)

  // Regional Luminal pH Gradient
  float esophagus_ph = 6.9f;
  float gastric_ph = 1.7f;                   // Fasting ~1.6-2.0 -> buffered ~3.4-4.2 post-meal
  float duodenum_ph = 6.3f;                  // Neutralized by Brunner's glands + pancreatic bicarbonate
  float jejunum_ph = 6.8f;
  float ileum_ph = 7.4f;
  float colon_ph = 6.6f;                     // Slightly acidic due to bacterial SCFA fermentation

  // Motility, Slow-Wave Basic Electrical Rhythm (BER) & Sphincter Pressures
  float les_pressure_mmhg = 22.0f;           // Lower Esophageal Sphincter resting tone (normal 15-30 mmHg)
  float pyloric_tone_mmhg = 12.0f;
  float ileocecal_valve_tone_mmhg = 16.0f;
  float gastric_ber_cpm = 3.0f;              // Interstitial cells of Cajal: ~3 cycles/min
  float duodenal_ber_cpm = 11.5f;            // ~11-12 cycles/min
  float ileal_ber_cpm = 8.5f;                // ~8-9 cycles/min
  float gastric_emptying_t50_min = 82.0f;    // Half-emptying time (water ~42 min, solid/fatty 95-140 min)
  float small_bowel_transit_hr = 3.8f;       // Normal adult: 3.0-5.0 hr
  float colonic_transit_hr = 32.0f;          // Normal adult: 24-48 hr (lengthens mildly with age)

  // Secretion, Fluid Balance & Splanchnic Hemodynamics
  float gastric_acid_secretion_ml_day = 1850.0f;
  float total_gi_fluid_load_l_day = 8.8f;    // Oral + saliva + gastric + bile + pancreatic + succus entericus
  float small_bowel_fluid_absorbed_l_day = 7.4f;
  float colon_fluid_absorbed_l_day = 1.25f;
  float stool_water_output_ml_day = 150.0f;
  float bristol_scale_1to7 = 3.8f;            // Effective Bristol Stool Form Scale [1.0, 7.0]
  float diarrhea_severity_01 = 0.0f;          // Effective osmotic/secretory diarrhea severity [0.0, 1.0]
  float luminal_water_fraction_01 = 0.76f;    // Colonic luminal water fraction (0.58 Bristol 1 .. 0.95 Bristol 7)
  float colonic_fluid_viscosity_pa_s = 8.9f;  // Apparent colonic bolus/slurry viscosity (68 Pa*s -> 0.025 Pa*s)
  float splanchnic_gi_flow_ml_min = 980.0f;  // Celiac gastric + SMA + IMA arterial inflow
  float sma_blood_flow_ml_min = 520.0f;      // Superior mesenteric artery (~10% resting CO -> up to +70% postprandial!)
  float ima_blood_flow_ml_min = 160.0f;      // Inferior mesenteric artery

  // Intraluminal Gas (drives upright Magenblase gastric air bubble & bowel gas on abdominal X-ray!)
  float gastric_fundus_air_ml = 45.0f;
  float colonic_gas_ml = 125.0f;

  // Live 3D Morph Drivers for Visceral Attachment
  float gastric_distension_01 = 0.0f;        // [0, 1.15] drives live 3D stomach fundus/body receptive relaxation
  float peristaltic_wave_01 = 0.0f;          // [-1, +1] drives cyclic smooth-muscle peristalsis & haustration

  std::string digestive_phase_name;
};

/// Evaluates steady-state & phase-coupled adult gastrointestinal tract physiology.
[[nodiscard]] GiPhysiologyState evaluate_gi_physiology(
    const BodyGenome& genome,
    const GiPhysiologyInput& input = {});

}  // namespace bs::physiology
