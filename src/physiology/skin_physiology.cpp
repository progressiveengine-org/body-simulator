// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/skin_physiology.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace bs::physiology {
namespace {

inline float clampf(float v, float lo, float hi) noexcept {
  if (!std::isfinite(v)) return lo;
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return clampf(v, 0.0f, 1.0f);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float d = e1 - e0;
  const float t = (std::fabs(d) < 1e-6f) ? ((x >= e1) ? 1.0f : 0.0f) : clamp01((x - e0) / d);
  return t * t * (3.0f - 2.0f * t);
}

/// Regional stratum corneum & sebaceous-gland weighting across major anatomical surface zones
/// (Pochi et al. 1979; Wilhelm et al. 1991; Man et al. 2009; Luebberding et al. 2013).
struct RegionalSurfaceZone {
  float bsa_weight;         // Fractional body surface area weight (sums to 1.0)
  float sebum_rel_coeff;    // Relative sebaceous gland output (T-zone high, shin/limbs low)
  float roughness_xerosis;  // Relative xerotic stratum-corneum roughness / TEWL fragility
  float photo_exposure;     // Chronic solar exposure fraction (face/dorsal hand/forearm high)
};

constexpr std::array<RegionalSurfaceZone, 6> kRegionalSurfaceZones{{
    // Face T-zone (forehead/nose/chin)
    {0.035f, 1.85f, 0.72f, 1.00f},
    // Lateral face & neck (cheeks, anterior/lateral neck)
    {0.055f, 0.96f, 0.95f, 0.92f},
    // Upper trunk (chest, upper back, shoulders)
    {0.260f, 1.28f, 0.82f, 0.40f},
    // Lower trunk & gluteal (abdomen, flank, glutes)
    {0.230f, 0.84f, 0.92f, 0.20f},
    // Upper extremities (upper arm, forearm, dorsal hand)
    {0.180f, 0.46f, 1.22f, 0.78f},
    // Lower extremities (thigh, shin/calf, dorsal foot)
    {0.240f, 0.28f, 1.38f, 0.45f},
}};

struct RegionalSurfaceAggregate {
  float sebum_age_retention = 1.0f;  // Normalized to 1.0 at 22y baseline
  float xerosis_roughness_01 = 0.0f; // [0..1] xerotic micro-roughness & lipid depletion index
  float photo_weighted_load = 0.0f;  // BSA-weighted chronic photoaging exposure
};

RegionalSurfaceAggregate evaluate_regional_surface_profile(
    bool is_male,
    float age_frac,
    float meno_01,
    float sen_01,
    float photo_load,
    float hyd) noexcept {
  // Normalize baseline regional sebum density at age 22y so youthful baselines stay exact.
  float base_seb_norm = 0.0f;
  for (const auto& z : kRegionalSurfaceZones) {
    base_seb_norm += z.bsa_weight * z.sebum_rel_coeff;
  }

  // Females undergo steeper postmenopausal sebaceous gland involution (Pochi 1979; Jacobsen 1985),
  // whereas males retain higher mid-life androgenic sebum with gradual late-life senescence.
  const float global_seb_loss =
      is_male ? (0.42f * age_frac + 0.14f * sen_01)
              : (0.36f * age_frac + 0.34f * meno_01 + 0.08f * sen_01);

  float aged_seb_sum = 0.0f;
  float xerosis_sum = 0.0f;
  float photo_sum = 0.0f;
  const float dehyd_01 = clamp01(1.0f - hyd);

  for (const auto& z : kRegionalSurfaceZones) {
    // Sebum-poor extremity zones deplete slightly faster toward xerosis than sebaceous T-zone.
    const float zone_seb_drop =
        clampf(global_seb_loss * (1.06f - 0.10f * clamp01(z.sebum_rel_coeff / 1.85f)), 0.0f, 0.86f);
    const float zone_seb_ret = 1.0f - zone_seb_drop;
    aged_seb_sum += z.bsa_weight * z.sebum_rel_coeff * zone_seb_ret;

    // Xerotic micro-roughness rises with ceramide depletion (sen_01/meno_01), solar exposure & low hydration.
    const float zone_xer = clamp01(
        z.roughness_xerosis *
        (0.28f * age_frac + 0.24f * meno_01 + 0.34f * sen_01 +
         0.22f * photo_load * z.photo_exposure + 0.30f * dehyd_01));
    xerosis_sum += z.bsa_weight * zone_xer;
    photo_sum += z.bsa_weight * photo_load * z.photo_exposure;
  }

  RegionalSurfaceAggregate out{};
  out.sebum_age_retention = clampf(aged_seb_sum / std::max(1e-4f, base_seb_norm), 0.16f, 1.0f);
  out.xerosis_roughness_01 = clamp01(xerosis_sum);
  out.photo_weighted_load = clamp01(photo_sum);
  return out;
}

}  // namespace

SkinPhysiologyState evaluate_skin_physiology(
    const BodyGenome& genome,
    const HumanGenotype& genotype,
    const ClinicalPanel* disease_opt,
    const SkinPhysiologyInput& in) noexcept {
  SkinPhysiologyState st{};
  st.genotype_pheno = evaluate_human_genotype(genotype);

  const bool is_male = (genome.sex == BiologicalSex::Male);
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const float height_cm = clampf(static_cast<float>(genome.height_m) * 100.0f, 135.0f, 225.0f);
  const float age_frac = clamp01((age - 22.0f) / 68.0f);
  const float age_years_post25 = std::max(0.0f, age - 25.0f);

  // Smooth female menopausal hypoestrogenemia (centered ~51y, Brincat et al. 1987) and
  // geriatric nonagenarian senescence ramp (58..92y, Varani et al. 2006; Kaya & Saurat 2007).
  // Both evaluate to exact 0.0f for 22y-25y young adults so Hannah's youthful baseline is unperturbed.
  const float meno_01 = is_male ? 0.0f : smoothstep01(45.0f, 62.0f, age);
  const float sen_01 = smoothstep01(58.0f, 92.0f, age);

  // 1. Melanin-Phototype UV Shielding & Dermal Collagen-I/III + Elastin/Fibrillin Degradation (18..95y)
  const float col1 = clampf(static_cast<float>(genome.ecm.collagen_I_factor), 0.25f, 1.60f);
  const float col3 = clampf(static_cast<float>(genome.ecm.collagen_III_factor), 0.25f, 1.60f);
  const float col5 = clampf(static_cast<float>(genome.ecm.collagen_V_factor), 0.30f, 1.60f);
  const float elas = clampf(static_cast<float>(genome.ecm.elastin_factor), 0.20f, 1.60f);
  const float fib1 = clampf(static_cast<float>(genome.ecm.fibrillin_1_factor), 0.25f, 1.60f);
  const float xlnk = clampf(static_cast<float>(genome.ecm.crosslink_factor), 0.40f, 1.80f);

  const float mel_const = clampf(st.genotype_pheno.constitutive_eumelanin_01, 0.014f, 0.46f);
  const float pheo = clamp01(st.genotype_pheno.pheomelanin_01);
  const float uv_tan = clamp01(genotype.markings.uv_tan_01);

  // Intrinsic epidermal eumelanin photoprotection (Kaidbey et al. 1979; Del Bino & Bernerd 2013):
  // Fitzpatrick I-II fair skin transmits ~3-4x more dermal UVA/UVB than Fitzpatrick V-VI dark skin,
  // while pheomelanin adds mild ROS photo-sensitization under UV exposure.
  const float mel_uv_shield = clamp01(1.0f - std::exp(-5.8f * mel_const));
  const float uv_susceptibility = clampf((1.0f - 0.74f * mel_uv_shield) * (1.0f + 0.30f * pheo), 0.22f, 1.25f);
  const float photo_load = clamp01((age_years_post25 / 65.0f) * (0.20f + 0.80f * uv_tan) * uv_susceptibility);

  // Dermal Collagen-I (reticular tensile bundles, ~80%) & Collagen-III (papillary microfibrils, ~20%):
  // Chronological loss (~0.7%/yr post-25y, Shuster 1975) + postmenopausal estrogen-withdrawal drop
  // (~25-30% over first postmenopausal decade, Brincat 1987) + late-life fibroblast MMP-1 senescence
  // + phototype-coupled solar collagenolysis. Strictly 1.0f at age <= 25y with default ECM.
  const float col1_ret = clampf(
      1.0f - 0.0068f * age_years_post25 - 0.13f * meno_01 - 0.08f * sen_01 - 0.10f * photo_load,
      0.24f, 1.0f);
  const float col3_ret = clampf(
      1.0f - 0.0085f * age_years_post25 - 0.15f * meno_01 - 0.10f * sen_01 - 0.14f * photo_load,
      0.18f, 1.0f);
  const float col1_ecm = 0.52f + 0.48f * col1;
  const float col3_ecm = 0.52f + 0.48f * col3;
  st.dermal_collagen_density_01 = clampf(
      (0.80f * col1_ret * col1_ecm + 0.20f * col3_ret * col3_ecm) * (0.92f + 0.08f * col5),
      0.24f, 1.15f);

  // Dermal Elastin & Fibrillin-1 Oxytalan Recoil + Parchment Solar Elastosis:
  // Preserves exact (1 - 0.08 * uv_tan) youthful recoil at age <= 25y, then degrades progressively
  // via oxytalan fragmentation, postmenopausal tropoelastin decline, AGE pentosidine cross-linking,
  // and cumulative phototype-weighted solar elastosis down to ~0.12-0.16 at 90y parchment skin.
  const float ecm_elas_blend = 0.76f * elas + 0.24f * fib1;
  const float age_elast_loss =
      0.0082f * age_years_post25 + 0.09f * meno_01 + 0.16f * sen_01 + 0.22f * photo_load;
  const float age_glyc_pen = 0.04f * sen_01 * clampf(xlnk - 0.60f, 0.0f, 1.20f);
  st.dermal_elastin_recoil_01 = clampf(
      (1.0f - 0.08f * uv_tan - age_elast_loss - age_glyc_pen) * (0.50f + 0.50f * ecm_elas_blend),
      0.10f, 1.10f);

  // 2. 18-Site Regional Adult Skin Thickness (Lee & Hwang 2002; Male dermis ~16% thicker than Female)
  // Chronically photo-exposed distal sites (dorsal hand, forearm, neck, eyelid, face) experience
  // stronger senile dermatoporosis thinning (Kaya & Saurat 2007) than photoprotected trunk/gluteal sites.
  const float sex_thick = is_male ? 1.15f : 0.96f;
  const float age_thick = 0.64f + 0.36f * st.dermal_collagen_density_01;
  const float thick_scale = sex_thick * age_thick;
  const float photo_thin_full = 1.0f - 0.15f * sen_01 - 0.10f * photo_load;
  const float photo_thin_mod = 1.0f - 0.08f * sen_01 - 0.06f * photo_load;
  const float glabrous_age = 1.0f - 0.05f * sen_01;

  auto& t = st.thickness_mm;
  t.eyelid_mm = 0.55f * thick_scale * photo_thin_mod;
  t.forehead_mm = 1.85f * thick_scale * photo_thin_mod;
  t.cheek_malar_mm = 1.95f * thick_scale * photo_thin_mod;
  t.neck_mm = 1.40f * thick_scale * photo_thin_full;
  t.anterior_chest_mm = 2.15f * thick_scale;
  t.upper_back_mm = 4.10f * thick_scale;
  t.lower_back_mm = 3.80f * thick_scale;
  t.abdomen_mm = 2.25f * thick_scale;
  t.gluteal_mm = 2.85f * thick_scale;
  t.upper_arm_mm = 1.90f * thick_scale * photo_thin_mod;
  t.forearm_mm = 1.55f * thick_scale * photo_thin_full;
  t.dorsal_hand_mm = 1.25f * thick_scale * photo_thin_full;
  t.palmar_hand_mm = 2.60f * (0.88f + 0.12f * sex_thick) * glabrous_age;
  t.anterior_thigh_mm = 2.10f * thick_scale;
  t.posterior_thigh_mm = 2.35f * thick_scale;
  t.calf_shin_mm = 1.80f * thick_scale * photo_thin_mod;
  t.dorsal_foot_mm = 1.30f * thick_scale * photo_thin_full;
  t.plantar_sole_mm = 3.40f * (0.88f + 0.12f * sex_thick) * glabrous_age;

  // Epidermal atrophy & dermal-epidermal rete-ridge flattening across 22..95y (Branchet et al. 1990)
  st.mean_epidermis_um = clampf(
      (is_male ? 88.0f : 80.0f) * (1.0f - 0.16f * age_frac - 0.10f * sen_01 - 0.04f * photo_load),
      46.0f, 115.0f);
  st.mean_dermis_mm =
      (t.anterior_chest_mm + t.upper_back_mm + t.abdomen_mm + t.gluteal_mm + t.upper_arm_mm + t.forearm_mm +
       t.anterior_thigh_mm + t.calf_shin_mm) /
      8.0f;

  // 3. Whole-Body Surface Area (Du Bois & Du Bois 1916) & Total Integument Mass
  const float est_bmi =
      (is_male ? 21.8f : 20.4f) +
      static_cast<float>((genome.metabolic.body_fat_fraction - (is_male ? 0.16 : 0.22)) * 28.0);
  const float height_m = height_cm * 0.01f;
  const float est_mass_kg = clampf(est_bmi * height_m * height_m, 40.0f, 165.0f);
  st.body_surface_area_m2 =
      0.007184f * std::pow(est_mass_kg, 0.425f) * std::pow(height_cm, 0.725f);
  // Tissue density ~1.10 g/cm^3 -> mass(kg) = BSA(m^2) * mean_thick(mm) * 1.10
  st.total_skin_mass_kg = clampf(st.body_surface_area_m2 * st.mean_dermis_mm * 1.10f, 2.0f, 7.2f);

  // 4. Regional Sebum/Roughness Coupling, TEWL Xerosis Barrier & Cutaneous Vasomotor Perfusion
  const float hyd = clampf(static_cast<float>(genome.metabolic.hydration_fraction), 0.55f, 1.25f);
  const RegionalSurfaceAggregate surf_agg =
      evaluate_regional_surface_profile(is_male, age_frac, meno_01, sen_01, photo_load, hyd);

  // Sebum excretion rate: BSA-weighted regional involution + ambient lipid viscosity coupling
  // (Cunliffe et al. 1970: ~1.5%/deg C around 22 C). Preserves 0.44f exact for 22y Hannah at 22 C.
  const float temp_sebum_mult = clampf(1.0f + 0.015f * (in.ambient_temp_c - 22.0f), 0.72f, 1.25f);
  st.sebum_production_01 = clampf(
      (is_male ? 0.58f : 0.44f) * surf_agg.sebum_age_retention * temp_sebum_mult * (0.75f + 0.25f * hyd),
      0.08f, 0.88f);

  // Transepidermal Water Loss (TEWL) & Geriatric Xerosis Cutis (Ghadially 1995; Luebberding 2013):
  // Stratum corneum ceramide/lipid decline, low occlusive sebum film, cold dry ambient air,
  // and systemic dehydration raise TEWL from 6.0 g/(m^2*h) at 22y to ~16-19 g/(m^2*h) at 90y xerosis.
  const float sebum_deficit = clamp01((0.40f - st.sebum_production_01) / 0.32f);
  const float cold_dry_stress = clamp01((16.0f - in.ambient_temp_c) / 24.0f);
  const float warm_humid_tewl = clamp01((in.ambient_temp_c - 30.0f) / 15.0f);
  st.transepidermal_water_loss_g_m2_h = clampf(
      6.0f + 3.4f * age_frac + 2.2f * meno_01 + 3.0f * sen_01 +
          2.6f * surf_agg.xerosis_roughness_01 +
          1.8f * sebum_deficit * (0.30f + 0.70f * sen_01) +
          1.5f * surf_agg.photo_weighted_load +
          2.5f * cold_dry_stress + 1.6f * warm_humid_tewl +
          3.5f * (1.0f - clamp01(hyd)),
      4.0f, 24.0f);

  // Cutaneous vasomotor perfusion with cold vasoconstriction, active vasodilation & geriatric
  // NO/microvascular reserve attenuation (Kenney & Munce 2003; Holowatz & Kenney 2010).
  const float exert = clamp01(in.exertion_01);
  const float heat_drive = clamp01((in.ambient_temp_c - 22.0f) / 16.0f);
  const float cold_drive = clamp01((22.0f - in.ambient_temp_c) / 22.0f);
  const float fever_drive = clamp01((static_cast<float>(genome.physiology.core_temperature_c) - 37.2f) / 2.8f);
  const float vaso_reserve = clampf(1.0f - 0.14f * age_frac - 0.22f * sen_01, 0.56f, 1.0f);
  const float basal_perf = 310.0f * (1.0f - 0.18f * sen_01);
  const float cold_atten = 1.0f - 0.62f * cold_drive * vaso_reserve;
  const float active_perf = (1350.0f * exert + 650.0f * heat_drive + 480.0f * fever_drive) * vaso_reserve;
  st.cutaneous_perfusion_ml_min = clampf(basal_perf * cold_atten + active_perf, 95.0f, 2800.0f);

  // 5. Clinical Chromophore Coupling (Anemia, Jaundice, Cyanosis, Melanin-Coupled UV/Thermal Erythema)
  float hb_g_dl = is_male ? 15.0f : 13.5f;
  float bili_mg_dl = 0.65f;
  float spo2_pct = 98.5f;
  float disease_flush = 0.0f;

  if (disease_opt != nullptr) {
    hb_g_dl = disease_opt->hemoglobin_g_dl;
    bili_mg_dl = disease_opt->bilirubin_mg_dl;
    // Hill O2-hemoglobin dissociation curve from arterial PaO2 (P50 ~ 27 mmHg, n = 2.7)
    const float pao2 = std::max(20.0f, disease_opt->pao2_mmhg);
    spo2_pct = clampf(100.0f / (1.0f + std::pow(27.0f / pao2, 2.7f)), 55.0f, 99.5f);
    if (disease_opt->crp_mg_l > 15.0f || disease_opt->sofa_score >= 2) {
      disease_flush = std::max(disease_flush, clamp01((disease_opt->crp_mg_l - 15.0f) / 160.0f));
    }
  }
  if (in.hemoglobin_override_g_dl > 0.0f) hb_g_dl = in.hemoglobin_override_g_dl;
  if (in.bilirubin_override_mg_dl >= 0.0f) bili_mg_dl = in.bilirubin_override_mg_dl;
  if (in.spo2_override_pct > 0.0f) spo2_pct = in.spo2_override_pct;

  // Clinical pallor when Hb < 11.5 g/dL; icterus (jaundice) when total bilirubin > 2.0 mg/dL;
  // central/peripheral cyanosis when SpO2 < 91% (rising steeply < 86%).
  const float hb_ref = is_male ? 14.8f : 13.2f;
  const float cold_pallor = 0.16f * cold_drive * vaso_reserve;
  st.clinical_pallor_01 = clamp01((hb_ref - 1.5f - hb_g_dl) / 6.5f + cold_pallor);
  st.clinical_jaundice_01 = clamp01((bili_mg_dl - 1.8f) / 8.5f);
  st.clinical_cyanosis_01 = clamp01((91.5f - spo2_pct) / 16.5f);

  // Melanin-phototype UV erythemal coupling: under solar/thermal or exertion load, fair skin
  // (Fitzpatrick I-II, low mel_uv_shield) develops faster UV/neurogenic erythema than dark skin
  // (Fitzpatrick V-VI), while indoor rest (heat_drive == 0, exert == 0) remains strictly 0.0f.
  const float uv_erythema =
      clamp01(0.28f * uv_susceptibility * uv_tan * (0.65f * heat_drive + 0.35f * exert));
  const float erythema_mel_vis = clampf(1.0f - 0.45f * mel_uv_shield, 0.48f, 1.0f);
  st.clinical_erythema_01 = clamp01(
      ((0.45f * exert + 0.35f * heat_drive) * vaso_reserve +
       0.55f * std::max(fever_drive, disease_flush) + uv_erythema) *
      (0.78f + 0.22f * erythema_mel_vis));

  // 6. Pack GPU Multi-Layer Skin Shader Uniforms (1:1 shared by native GLES 3.2 & WebGL2)
  const float mel =
      (in.melanin_override >= 0.0f) ? clampf(in.melanin_override, 0.014f, 0.46f)
                                    : st.genotype_pheno.effective_eumelanin_01;
  const float freck =
      (in.freckle_override >= 0.0f) ? clamp01(in.freckle_override) : st.genotype_pheno.freckle_density_01;
  // Geriatric papillary capillary loop rarefaction subtly reduces resting dermal Hb visibility
  // strictly above 58y (`sen_01`), preserving 22y Hannah's exact healthy rosy micro-perfusion.
  const float hb_vis = clampf(
      st.genotype_pheno.dermal_hemoglobin_base_01 * clampf(hb_g_dl / hb_ref, 0.25f, 1.35f) *
          (1.0f - 0.16f * sen_01) * (1.0f + 0.55f * st.clinical_erythema_01),
      0.08f, 1.00f);
  const float sweat = clamp01(static_cast<float>(genome.physiology.sweat_rate_g_per_min) / 15.0f +
                              (0.65f * exert + 0.40f * heat_drive) * vaso_reserve);
  // Couple parchment xerosis micro-roughness gently into aged elastosis (zero at 22y baseline).
  const float elastosis =
      clamp01((1.0f - st.dermal_elastin_recoil_01) + 0.05f * sen_01 * surf_agg.xerosis_roughness_01);

  st.shader.pigment = {mel, st.genotype_pheno.pheomelanin_01, hb_vis, st.clinical_jaundice_01};
  st.shader.surface = {freck, st.sebum_production_01, st.clinical_cyanosis_01, elastosis};
  st.shader.flags = {is_male ? 1.0f : 0.0f, sweat, st.clinical_erythema_01, 1.0f};

  return st;
}

}  // namespace bs::physiology
