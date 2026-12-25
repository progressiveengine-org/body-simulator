// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Phase 4 Wave 7 Clinical Adult Endocrine & Reproductive Physiology Engine (`bs_physiology`).
 *
 * Implements peer-reviewed adult endocrine axes and age/sex-dependent organ morphometry (18-95y):
 *   - HPT Axis (Hegedus 2004; Jonklaas 2014): TSH (0.4-4.0 mIU/L), Free T4, Free T3, adult
 *     thyroid volume (female ~14 cm^3, male ~17 cm^3), and basal metabolic thermogenic coupling.
 *   - Parathyroid Calcium Homeostasis (Brown 1991): intact PTH (15-65 pg/mL), ionized Ca2+
 *     (1.15-1.30 mmol/L), and calcitriol balance.
 *   - Thymic Senescent Fatty Involution (Steinmann et al. 1985): progressive replacement of
 *     lymphoid thymic parenchyma with golden adipose tissue from 23y (~26 cm^3, 58% lymphoid)
 *     to 85y (~11 cm^3, 5% lymphoid), driving both 3D volumetric shrinkage and optical shading.
 *   - HPG Axis & Adult Reproductive Physiology (Burger et al. 2002; Berry et al. 1984):
 *     - Female: 28-day follicular/ovulatory/luteal cycle hormones (E2, P4, LH, FSH), menopausal
 *       transition (~51y) with hypergonadotropic FSH rise and uterine/ovarian involution.
 *     - Male: adult serum total/free testosterone senescence (~1%/yr after 35y) and benign
 *       prostatic hyperplasia (BPH) volume trajectory (~21 cm^3 at 25y -> ~46 cm^3 at 85y).
 */
#pragma once

#include "core/body_params.h"

namespace bs::physiology {

struct EndocrineReproductiveInput {
  float menstrual_cycle_day = 14.0f;   // [1..28] adult pre-menopausal female cycle day (14 = ovulatory LH surge)
  float stress_cortisol_01 = 0.15f;    // [0..1] HPA axis stress drive modulating GnRH/TSH mildly
  float iodine_sufficiency_01 = 1.0f;  // [0..1] dietary iodine status (1.0 = euthyroid normal)
  float metabolic_demand_01 = 0.25f;   // [0..1] thermogenic/metabolic demand
};

struct EndocrineReproductiveState {
  // HPT Axis & Thyroid/Parathyroid
  float tsh_miu_l = 1.85f;               // Normal adult: 0.4 - 4.0 mIU/L
  float free_t4_pmol_l = 16.5f;          // Normal adult: 12.0 - 22.0 pmol/L
  float free_t3_pmol_l = 4.9f;           // Normal adult: 3.1 - 6.8 pmol/L
  float thyroid_volume_cm3 = 14.2f;      // Female ~14 cm^3, Male ~17 cm^3
  float intact_pth_pg_ml = 34.0f;        // Normal adult: 15 - 65 pg/mL
  float ionized_ca_mmol_l = 1.22f;       // Normal adult: 1.15 - 1.30 mmol/L
  float thyroid_bmr_multiplier = 1.0f;   // Basal metabolic rate multiplier

  // Thymus (Steinmann 1985 Involution)
  float thymus_volume_cm3 = 26.0f;       // ~26 cm^3 at 23y -> ~11 cm^3 at 85y
  float thymus_lymphoid_fraction = 0.58f;// 0.58 at 23y -> 0.05 at 85y (remainder = golden adipose)
  float thymus_scale_3d = 1.0f;          // Linear 3D geometric scale factor vs 23y baseline

  // HPG Axis & Dimorphic Adult Reproductive Physiology (strictly 18-95y)
  bool is_postmenopausal = false;
  float lh_iu_l = 6.5f;
  float fsh_iu_l = 6.0f;
  float estradiol_pg_ml = 115.0f;
  float progesterone_ng_ml = 1.2f;
  float total_testosterone_ng_dl = 38.0f;
  float uterus_volume_cm3 = 74.0f;       // Female: ~74 cm^3 at 23y -> ~36 cm^3 at 85y (0 in male)
  float bilateral_ovary_volume_cm3 = 13.8f; // Female: ~14 cm^3 at 23y -> ~3.8 cm^3 at 85y (0 in male)
  float prostate_volume_cm3 = 0.0f;      // Male: ~21 cm^3 at 25y -> ~46 cm^3 at 85y (Berry BPH curve; 0 in female)
  float seminal_vesicle_volume_cm3 = 0.0f; // Male bilateral SV volume (~10 -> 7 cm^3; 0 in female)
  float reproductive_age_scale_3d = 1.0f;  // Linear 3D scale multiplier (involution in F, BPH growth in M)
};

/// Evaluates clinical adult Endocrine (HPT/PTH/Thymus) and Reproductive (HPG) physiology (`18.0-95.0` years).
[[nodiscard]] EndocrineReproductiveState evaluate_endocrine_reproductive_physiology(
    const BodyGenome& genome,
    const EndocrineReproductiveInput& in = {}) noexcept;

}  // namespace bs::physiology
