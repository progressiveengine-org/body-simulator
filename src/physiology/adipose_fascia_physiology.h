// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 6A Clinical Adult Adipose Tissue, Mammary & Deep Fascial Biomechanics Engine (`bs_physiology`).
 *
 * Implements peer-reviewed adult body composition, regional SAT/VAT distribution, mammary
 * involution, deep fascial elasticity, and adipokine endocrinology across adult life (18-95y):
 *   - Whole-Body MRI SAT/VAT Sexual Dimorphism & Aging Shift (Shen et al. 2009; Lemieux 1993; Karastergiou 2012)
 *   - Regional Ultrasound/MRI Subcutaneous Adipose Thicknesses (mm) & Essential Structural Pads (Bichat, Hoffa, Heel)
 *   - Mammary Fibroglandular BIRADS Density, Cooper's Ligament Elasticity & Regnault Ptosis (Gefen 2007; Avsar 2010)
 *   - Deep Fascia Stiffness & Hyaluronan Interfacial Glide (Stecco 2011; Schleip 2012)
 *   - Adipokine Endocrinology (Leptin, Adiponectin, HOMA-IR) & Lipedema Disproportion Ratio
 */
#pragma once

#include <cstdint>

#include "core/body_params.h"

namespace bs::physiology {

struct AdiposeFasciaInput {
  float body_fat_override = -1.0f;      // <0 = derive from BodyGenome::metabolic.body_fat_fraction + sex default
  float visceral_bias_01 = 0.0f;        // [0..1] metabolic syndrome / central android VAT shift
  float lipedema_severity_01 = 0.0f;    // [0..1] disproportionate bilateral lower/upper-limb SAT sparing hands/feet
  float fascial_hydration_01 = 1.0f;    // [0..1] extracellular hyaluronan hydration governing fascial glide
  float bra_cup_scale = 1.0f;           // [0.55..1.85] individual adult female mammary morphometric variation
};

struct RegionalSatThicknessMm {
  float facial_malar_mm = 4.5f;
  float submental_neck_mm = 4.0f;
  float anterior_chest_mm = 6.2f;
  float anterior_abdomen_mm = 14.5f;
  float suprailiac_flank_mm = 13.0f;
  float posterior_upper_back_mm = 8.8f;
  float gluteal_mm = 22.0f;
  float trochanteric_hip_mm = 19.0f;
  float anterior_thigh_mm = 13.0f;
  float posterior_thigh_mm = 14.5f;
  float posterior_triceps_mm = 10.5f;
  float forearm_mm = 4.2f;
  float calf_mm = 7.0f;
  float plantar_heel_pad_mm = 17.5f;
};

struct AdiposeFasciaState {
  // Whole-body DEXA / MRI compartment decomposition
  float effective_body_fat_fraction = 0.22f;
  float estimated_body_mass_kg = 66.0f;
  float total_fat_mass_kg = 14.5f;
  float subcutaneous_fat_kg = 11.4f;
  float visceral_fat_kg = 1.6f;
  float essential_structural_fat_kg = 1.5f;
  float vat_to_sat_ratio = 0.14f;            // Female young ~0.10-0.16; Male young ~0.22-0.30; rises with age

  // Regional calibrated SAT thicknesses (mm) driving live conformal 3D shells
  RegionalSatThicknessMm sat_mm{};

  // Specialized pad & mammary morphometry
  float buccal_bichat_vol_cm3_side = 9.8f;
  float mammary_vol_cm3_side = 320.0f;       // Adult female ~220-520 cm3/side; male rudimentary ~12-22 cm3/side
  float mammary_fibroglandular_frac = 0.60f; // BIRADS glandular fraction (0.62 at 23y -> 0.20 at 85y)
  float cooper_ligament_elasticity_01 = 0.92f;
  float mammary_ptosis_mm = 6.0f;            // Gravity descent with age & lower Cooper elasticity
  float perirenal_fat_mm = 8.2f;
  float omental_thickness_mm = 9.0f;
  float epicardial_fat_mm = 4.2f;
  float hoffa_pad_vol_cm3_side = 23.5f;
  float heel_shock_attenuation_pct = 27.5f;

  // Deep fascia biomechanics (Stecco 2011; Schleip 2012)
  float deep_fascia_thickness_mm = 1.45f;
  float deep_fascia_stiffness_mpa = 68.0f;   // Collagen cross-linking stiffens fascia with adult aging
  float fascial_glide_index_01 = 0.94f;      // Hyaluronan interfacial glide

  // Adipokine endocrinology & metabolic profile
  float leptin_ng_ml = 14.5f;                // Scales with SAT mass & female sex
  float adiponectin_ug_ml = 11.2f;           // Inversely correlated with VAT
  float homa_ir_index = 1.25f;               // Insulin resistance index driven by VAT excess
  float lipedema_limb_trunk_ratio = 1.0f;    // > 1.35 indicates lipedematous limb disproportion
};

/// Evaluates clinical adult Adipose, Mammary & Deep Fascial Physiology (`18.0-95.0` years).
[[nodiscard]] AdiposeFasciaState evaluate_adipose_fascia_physiology(
    const BodyGenome& genome,
    const AdiposeFasciaInput& in = {}) noexcept;

}  // namespace bs::physiology
