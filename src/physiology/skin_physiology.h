// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 6B Clinical Adult Biological Skin Physiology, 18-Site Regional Thickness &
 * Multi-Layer Chromophore Optics Engine (`bs_physiology`, C++26, ages 18.0-95.0y).
 *
 * Peer-reviewed anatomical & optical ground truth:
 *   - Lee & Hwang (2002, Ann Plast Surg, PMID:12072688): 18-site adult epidermis + dermis thickness.
 *   - Shuster et al. (1975, Br J Dermatol, PMID:1191529): ~1%/yr adult dermal collagen loss & sex dimorphism.
 *   - Donner & Jensen (2005, EGSR) & Jacques (2013, Phys Med Biol, PMID:23629034): spectral chromophore
 *     absorption (eumelanin, pheomelanin, oxy/deoxy-hemoglobin, bilirubin) and wavelength-dependent SSS radii.
 *   - Del Bino & Bernerd (2013, Br J Dermatol, PMID:23909976): Fitzpatrick I-VI / ITA deg classification.
 *   - Direct clinical coupling to `SystemicDiseaseOutput`: anemia -> pallor, cirrhosis/pancreatitis -> jaundice,
 *     COPD/PE/HF hypoxemia -> cyanosis, sepsis/fever/exertion -> hyperemic flushing & diaphoresis!
 */
#pragma once

#include <array>
#include <cstdint>

#include "core/body_params.h"
#include "core/human_genotype.h"
#include "physiology/systemic_disease_engine.h"

namespace bs::physiology {

/// 18-site regional adult total skin thickness (epidermis + dermis, mm; Lee & Hwang 2002).
struct RegionalSkinThicknessMm {
  float eyelid_mm = 0.55f;
  float forehead_mm = 1.85f;
  float cheek_malar_mm = 1.95f;
  float neck_mm = 1.40f;
  float anterior_chest_mm = 2.15f;
  float upper_back_mm = 4.10f;
  float lower_back_mm = 3.80f;
  float abdomen_mm = 2.25f;
  float gluteal_mm = 2.85f;
  float upper_arm_mm = 1.90f;
  float forearm_mm = 1.55f;
  float dorsal_hand_mm = 1.25f;
  float palmar_hand_mm = 2.60f;
  float anterior_thigh_mm = 2.10f;
  float posterior_thigh_mm = 2.35f;
  float calf_shin_mm = 1.80f;
  float dorsal_foot_mm = 1.30f;
  float plantar_sole_mm = 3.40f;
};

/// Optional environmental, hydration, or clinical override inputs for skin physiology evaluation.
struct SkinPhysiologyInput {
  float melanin_override = -1.0f;          // >= 0 overrides genotype eumelanin [0.01..0.46]
  float freckle_override = -1.0f;          // >= 0 overrides genotype freckle density [0..1]
  float hemoglobin_override_g_dl = -1.0f;  // > 0 overrides systemic hemoglobin (g/dL)
  float bilirubin_override_mg_dl = -1.0f;  // >= 0 overrides systemic total bilirubin (mg/dL)
  float spo2_override_pct = -1.0f;         // > 0 overrides arterial SpO2 (%)
  float ambient_temp_c = 22.0f;            // Ambient air temperature (C)
  float exertion_01 = 0.0f;                // [0..1] exercise vasodilation & sweat drive
};

/// GPU-ready multi-layer skin optical & surface uniforms (1:1 native GLES 3.2 & WebGL2).
struct SkinShaderUniforms {
  // uSkinPigment: (eumelanin_01, pheomelanin_01, hemoglobin_01, bilirubin_jaundice_01)
  std::array<float, 4> pigment{0.056f, 0.040f, 0.42f, 0.0f};
  // uSkinSurface: (freckle_density_01, sebum_oil_01, cyanosis_01, age_elastosis_01)
  std::array<float, 4> surface{0.10f, 0.48f, 0.0f, 0.06f};
  // uSkinFlags:   (sex_01 [0=F,1=M], sweat_wetness_01, erythema_flush_01, enabled_flag)
  std::array<float, 4> flags{0.0f, 0.0f, 0.0f, 1.0f};
};

/// Complete evaluated adult biological skin physiological & optical state.
struct SkinPhysiologyState {
  GenotypePhenotype genotype_pheno{};
  RegionalSkinThicknessMm thickness_mm{};
  SkinShaderUniforms shader{};

  // Whole-body integumentary metrics
  float body_surface_area_m2 = 1.78f;          // Du Bois & Du Bois BSA (m^2)
  float total_skin_mass_kg = 3.85f;            // Epidermis + dermis mass (excluding SAT hypodermis)
  float mean_epidermis_um = 85.0f;             // Non-glabrous mean epidermal thickness (um)
  float mean_dermis_mm = 2.05f;                // Sex & age-modulated reticular+papillary dermis (mm)

  // Dermal ECM, barrier & thermoregulatory state
  float dermal_collagen_density_01 = 0.96f;    // Shuster 1975 age + ECM collagen_I
  float dermal_elastin_recoil_01 = 0.95f;      // Age solar + chronological elastosis
  float transepidermal_water_loss_g_m2_h = 6.2f; // Normal adult TEWL ~5-10 g/(m^2*h)
  float sebum_production_01 = 0.50f;           // Declines across adult age 20->85y
  float cutaneous_perfusion_ml_min = 320.0f;   // Resting ~250-400 mL/min, up to ~2800 mL/min in heat/exertion

  // Clinical dermatological signs derived from SystemicDiseaseOutput / overrides
  float clinical_pallor_01 = 0.0f;             // Anemia / vasoconstriction pallor [0..1]
  float clinical_jaundice_01 = 0.0f;           // Hyperbilirubinemia (>2.0 mg/dL) icterus [0..1]
  float clinical_cyanosis_01 = 0.0f;           // Deoxyhemoglobin (>5 g/dL / SpO2 < 88%) [0..1]
  float clinical_erythema_01 = 0.0f;           // Vasodilation / fever / exertion flushing [0..1]
};

/// Evaluates Phase 6B adult biological skin physiology, 18-site thickness & GPU chromophore state.
[[nodiscard]] SkinPhysiologyState evaluate_skin_physiology(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const ClinicalPanel* disease_opt = nullptr,
    const SkinPhysiologyInput& in = {}) noexcept;

}  // namespace bs::physiology
