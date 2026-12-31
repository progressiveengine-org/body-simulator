// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Multi-System Adult BioFluid Secretion & Compartment Physiology Engine (`bs_physiology`, ages 18-95y).
 *
 * Computes live volumetric secretion/production rates (mL/min), anatomical reservoir/cavity volumes
 * (mL), and synchronized `BioFluidStateMod` parameters across all adult human fluid compartments:
 *   - Salivary, lacrimal tear film, eccrine sweat, and cutaneous sebum glands.
 *   - Cardiovascular blood/plasma volume & hematocrit (Nadler adult scaling + acute blood loss).
 *   - Renal ADH osmoregulation, urine osmolarity (55-1200 mOsm/kg), diuresis, and bladder volume.
 *   - Gastrointestinal gastric acid, bile, pancreatic juice, chyme, and Bristol 1-7 diarrhea balance
 *     coupled directly to `evaluate_gi_physiology`.
 *   - Upper/lower airway mucus (watery/thick rhinitis + nasolacrimal crying rhinorrhea + sputum).
 *   - Choroid plexus CSF, thoracic/right lymphatic duct + postprandial lacteal chyle, synovial fluid,
 *     and serous cavity Starling turnover.
 *   - Under BS_EDITION_FULL == 1 ONLY: adult reproductive & sustained autonomic arousal physiology
 *     (pelvic vasocongestion ramp over `arousal_duration_s`, Starling vaginal plasma transudate +
 *     Bartholin/Skene mucin secretion rate 0.05..3.5 mL/min, cumulative vestibular volume 0..18 mL,
 *     cervical/menstrual cycling, male pre-ejaculate & seminal reserve, modulated by estradiol,
 *     adult aging, and menopause). Strictly excluded with clean neutral behavior in CENSORED builds.
 */
#pragma once

#include "core/biofluid_catalog.h"
#include "core/body_params.h"

namespace bs::physiology {

/// Physiological, environmental, metabolic, and clinical inputs driving whole-body biofluid output.
struct BioFluidPhysiologyInput {
  float exertion_01 = 0.0f;           // [0, 1] resting (0) -> maximal physical exertion (1)
  float hydration_01 = 0.60f;         // [0, 1] dehydrated (0) -> euhydrated (0.60) -> water-loaded (1)
  float ambient_temp_c = 22.0f;       // [-30, 55] ambient air temperature (C)
  float rhinitis_severity_01 = 0.0f;  // [0, 1] nasal mucosal inflammation, mucus & purulence drive
  float crying_intensity_01 = 0.0f;   // [0, 1] reflex/emotional lacrimal tear & rhinorrhea drive
  float oral_hydration_01 = 0.70f;    // [0, 1] local oral hydration & salivary gustatory/masticatory tone
  float meal_postprandial_01 = 0.0f;  // [0, 1] fasting (0) -> peak postprandial digestive phase (1)
  float meal_fat_01 = 0.25f;          // [0, 1] dietary lipid fraction (CCK bile + lacteal chyle surge)
  float diarrhea_severity_01 = 0.0f;  // [0, 1] osmotic/secretory GI malabsorption (Bristol 4 -> 7)
  float bladder_fill_01 = 0.35f;      // [0, 1.15] intravesical urinary bladder filling fraction
  float blood_loss_ml = 0.0f;         // [0, 3200] acute hemorrhagic blood loss volume (mL)
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float arousal_intensity_01 = 0.0f;  // [0, 1] autonomic parasympathetic/NO pelvic arousal drive
  float arousal_duration_s = 0.0f;    // [0, 7200] sustained arousal duration (s) driving ramp & pooling
  float ovulatory_phase_01 = 0.50f;   // [0, 1] periovulatory estradiol peak (0 = luteal .. 1 = ovulation)
  float menstrual_flow_01 = 0.0f;     // [0, 1] active menstrual shedding intensity (0 = inactive)
#endif
};

/// Live multi-system volumetric flow rates (mL/min), cavity volumes (mL), and material modulators.
struct BioFluidPhysiologySnapshot {
  // Adult physiological & coupled clinical summary (strictly 18.0-95.0 years)
  float evaluated_age_years = 23.0f;
  float body_surface_area_m2 = 1.75f;
  float effective_hydration_01 = 0.60f;
  float urine_osmolarity_mosm_kg = 580.0f;
  float bristol_scale_1to7 = 3.8f;
  float stool_water_output_ml_day = 150.0f;
  float gastric_ph = 1.70f;
  float hematocrit_01 = 0.41f;
  float arterial_spo2_01 = 0.98f;

  // Live volumetric secretion / production / flux rates (mL/min)
  float saliva_rate_ml_min = 0.40f;
  float tear_film_rate_ml_min = 0.0024f;
  float eccrine_sweat_rate_ml_min = 0.42f;
  float sebum_rate_ml_min = 0.0022f;
  float urine_production_rate_ml_min = 1.05f;
  float gastric_juice_rate_ml_min = 1.11f;
  float bile_rate_ml_min = 0.48f;
  float pancreatic_juice_rate_ml_min = 0.72f;
  float nasal_mucus_watery_rate_ml_min = 0.045f;
  float nasal_mucus_thick_rate_ml_min = 0.012f;
  float bronchial_sputum_rate_ml_min = 0.022f;
  float synovial_turnover_rate_ml_min = 0.045f;
  float csf_production_rate_ml_min = 0.35f;
  float lymph_flow_rate_ml_min = 2.05f;
  float chyle_flow_rate_ml_min = 0.55f;
  float chyme_flow_rate_ml_min = 6.15f;
  float fecal_water_rate_ml_min = 0.105f;
  float serous_exudate_rate_ml_min = 0.055f;

  // Live anatomical cavity & compartment fluid volumes (mL)
  float blood_volume_ml = 4200.0f;
  float plasma_volume_ml = 2480.0f;
  float oral_saliva_volume_ml = 0.95f;
  float tear_lake_volume_ml = 0.014f;
  float bladder_capacity_ml = 445.0f;
  float bladder_urine_volume_ml = 156.0f;
  float gastric_fluid_volume_ml = 55.0f;
  float gallbladder_bile_volume_ml = 28.0f;
  float colonic_fluid_volume_ml = 210.0f;
  float csf_volume_ml = 140.0f;
  float synovial_total_volume_ml = 20.0f;
  float nasal_mucus_volume_ml = 0.65f;

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  // Adult reproductive & sustained autonomic arousal physiology (FULL edition ONLY)
  bool is_postmenopausal = false;
  float estrogen_status_01 = 0.85f;            // [0, 1] adult estradiol trophic index (menopause drop ~51y)
  float pelvic_vasocongestion_01 = 0.0f;       // [0, 1] parasympathetic/NO vascular engorgement ramp
  float vaginal_transudate_rate_ml_min = 0.035f; // Starling epithelial plasma transudate (mL/min)
  float bartholin_skene_rate_ml_min = 0.015f;  // Bartholin + Skene mucin glandular secretion (mL/min)
  float vestibular_lubrication_rate_ml_min = 0.050f; // Combined rate: 0.05..3.5 mL/min premenopausal
  float vestibular_fluid_volume_ml = 0.70f;    // Cumulative accumulated fluid volume: 0..18 mL
  float vestibular_viscosity_pa_s = 0.24f;     // Zero-shear viscosity modulated by estrogen/age/arousal
  float vestibular_spinnbarkeit_m = 0.095f;    // Mucin stretch length modulated by estrogen/age/arousal
  float cervical_mucus_rate_ml_min = 0.0012f;  // Cervical crypt mucin secretion (mL/min)
  float cervical_mucus_volume_ml = 1.20f;      // Endocervical/fornix mucus pool (mL)
  float menstrual_flow_rate_ml_min = 0.0f;     // Active menstrual discharge rate (mL/min)
  float menstrual_cavity_volume_ml = 0.0f;     // Intrauterine/vaginal menstrual fluid volume (mL)
  float pre_ejaculate_rate_ml_min = 0.0f;      // Male Cowper's bulbourethral secretion rate (mL/min)
  float pre_ejaculate_volume_ml = 0.0f;        // Accumulated pre-ejaculate volume (mL)
  float seminal_reserve_volume_ml = 0.0f;      // Male seminal vesicle + prostate reserve volume (mL)
  float seminal_emission_rate_ml_min = 0.0f;   // Male accessory gland tonic secretion rate (mL/min)
#endif

  // Synchronized dynamic state modulator for `evaluate_biofluid_material(kind, snap.state_mod)`
  BioFluidStateMod state_mod{};
};

/// Evaluates unified adult multi-system biofluid secretion rates, cavity volumes, and material state
/// modulators for ages strictly clamped to [18.0, 95.0] years.
[[nodiscard]] BioFluidPhysiologySnapshot evaluate_biofluid_physiology(
    const BodyGenome& genome,
    const BioFluidPhysiologyInput& in = {}) noexcept;

/// Looks up the live volumetric production/secretion rate (mL/min) in `snap` for a given `BioFluidKind`.
/// Returns 0.0f for exogenous `Water` or any out-of-range fluid kind.
[[nodiscard]] float biofluid_rate_ml_min(
    const BioFluidPhysiologySnapshot& snap,
    BioFluidKind kind) noexcept;

/// Looks up the live anatomical reservoir/cavity volume (mL) in `snap` for a given `BioFluidKind`.
/// Returns 0.0f for exogenous `Water`, open-surface sweat/sebum, or any out-of-range fluid kind.
[[nodiscard]] float biofluid_cavity_volume_ml(
    const BioFluidPhysiologySnapshot& snap,
    BioFluidKind kind) noexcept;

}  // namespace bs::physiology
