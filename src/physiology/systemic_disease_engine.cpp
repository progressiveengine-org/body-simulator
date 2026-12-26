// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/systemic_disease_engine.h"

#include <algorithm>
#include <cmath>

#include "physiology/cardiac_mechanics.h"
#include "physiology/endocrine_reproductive_physiology.h"
#include "physiology/gi_physiology.h"
#include "physiology/hepatobiliary_physiology.h"
#include "physiology/renal_physiology.h"
#include "physiology/respiratory_mechanics.h"
#include "physiology/systemic_hemodynamics.h"

namespace bs::physiology {

namespace {

using K = SystemicDiseaseKind;

constexpr size_t kKindCount = static_cast<size_t>(K::Count_);

inline float clampf(float v, float lo, float hi) noexcept { return std::min(hi, std::max(lo, v)); }
inline float clamp01f(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
inline float safe_pow(float base, float e) noexcept { return std::pow(std::max(0.0f, base), e); }
inline float safe_ln(float v) noexcept { return std::log(std::max(1e-3f, v)); }

struct KindInfo {
  const char* name;
  const char* icd11;
  float p_max;
  float age50;
  float age_w;
  float male_mult;
  float female_mult;
};

// Order MUST match SystemicDiseaseKind numeric values (index 0 = None).
constexpr std::array<KindInfo, kKindCount> kKindTable{{
    {"None", "None", 0.0f, 50.0f, 10.0f, 1.0f, 1.0f},
    {"Type 2 Diabetes Mellitus", "5A11", 0.28f, 60.0f, 13.0f, 1.15f, 0.90f},
    {"Arterial Hypertension", "BA00", 0.72f, 55.0f, 14.0f, 1.10f, 0.95f},
    {"Heart Failure with Reduced Ejection Fraction", "BD11", 0.07f, 76.0f, 9.0f, 1.40f, 0.70f},
    {"Heart Failure with Preserved Ejection Fraction", "BD11", 0.08f, 78.0f, 9.0f, 0.80f, 1.20f},
    {"Chronic Kidney Disease", "GB61", 0.38f, 74.0f, 10.0f, 0.90f, 1.10f},
    {"Chronic Obstructive Pulmonary Disease", "CA22", 0.22f, 70.0f, 10.0f, 1.15f, 0.90f},
    {"Asthma", "CA23", 0.10f, -20.0f, 40.0f, 0.80f, 1.20f},
    {"Idiopathic Pulmonary Fibrosis", "CB03.4", 0.012f, 75.0f, 8.0f, 1.50f, 0.60f},
    {"Liver Cirrhosis", "DB93", 0.020f, 62.0f, 9.0f, 1.40f, 0.70f},
    {"Metabolic Dysfunction-Associated Steatotic Liver Disease", "DB92", 0.32f, 55.0f, 16.0f, 1.15f, 0.90f},
    {"Hypothyroidism", "5A00", 0.08f, 60.0f, 18.0f, 0.40f, 1.60f},
    {"Hyperthyroidism", "5A02", 0.025f, 55.0f, 25.0f, 0.40f, 1.60f},
    {"Iron Deficiency Anemia", "3A00", 0.06f, 30.0f, 20.0f, 0.30f, 1.60f},
    {"Atrial Fibrillation", "BC81", 0.17f, 78.0f, 8.0f, 1.30f, 0.80f},
    {"Coronary Artery Disease", "BA80", 0.20f, 68.0f, 10.0f, 1.50f, 0.65f},
    {"Peripheral Artery Disease", "BD40", 0.15f, 74.0f, 9.0f, 1.10f, 0.90f},
    {"Aortic Stenosis", "BB40", 0.08f, 80.0f, 6.0f, 1.10f, 0.90f},
    {"Gastroesophageal Reflux Disease", "DA22", 0.20f, 50.0f, 25.0f, 1.00f, 1.00f},
}};

inline size_t kind_index(K k) noexcept { return static_cast<size_t>(k); }
inline bool kind_valid(K k) noexcept { return kind_index(k) > 0u && kind_index(k) < kKindCount; }

// splitmix64 deterministic RNG
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) noexcept : s(seed + 0x9E3779B97F4A7C15ull) {}
  uint64_t next() noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float u01() noexcept { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
};

}  // namespace

float ckd_epi_2021_egfr(float creatinine_mg_dl, float age_years, bool is_female) noexcept {
  const float scr = std::max(0.1f, creatinine_mg_dl);
  const float kappa = is_female ? 0.7f : 0.9f;
  const float alpha = is_female ? -0.241f : -0.302f;
  const float r = scr / kappa;
  const float egfr = 142.0f * std::pow(std::min(r, 1.0f), alpha) * std::pow(std::max(r, 1.0f), -1.200f) *
                     std::pow(0.9938f, std::max(0.0f, age_years)) * (is_female ? 1.012f : 1.0f);
  return std::max(1.0f, egfr);
}

bool add_systemic_disease(SystemicDiseaseStack& stack, SystemicDiseaseKind kind, float severity_01,
                          float duration_years) noexcept {
  if (!kind_valid(kind)) return false;
  const float sev = clamp01f(severity_01);
  const float dur = clampf(duration_years, 0.0f, 60.0f);
  for (uint8_t i = 0; i < stack.count; ++i) {
    if (stack.items[i].kind == kind) {
      stack.items[i].severity_01 = std::max(stack.items[i].severity_01, sev);
      stack.items[i].duration_years = std::max(stack.items[i].duration_years, dur);
      return true;
    }
  }
  if (stack.count >= kMaxSystemicDiseases) return false;
  stack.items[stack.count].kind = kind;
  stack.items[stack.count].severity_01 = sev;
  stack.items[stack.count].duration_years = dur;
  ++stack.count;
  return true;
}

const char* systemic_disease_name(SystemicDiseaseKind kind) noexcept {
  return kind_index(kind) < kKindCount ? kKindTable[kind_index(kind)].name : "Unknown";
}

const char* systemic_disease_icd11(SystemicDiseaseKind kind) noexcept {
  return kind_index(kind) < kKindCount ? kKindTable[kind_index(kind)].icd11 : "Unknown";
}

float systemic_disease_adult_prevalence(SystemicDiseaseKind kind, float age_years, bool is_male) noexcept {
  if (!kind_valid(kind)) return 0.0f;
  const float age = clampf(age_years, 18.0f, 95.0f);
  const KindInfo& ki = kKindTable[kind_index(kind)];
  float p = ki.p_max / (1.0f + std::exp(-(age - ki.age50) / ki.age_w));
  if (kind == K::IronDeficiencyAnemia) {
    // Menstruating-age women carry most of the burden; men only late in life.
    if (!is_male) {
      p = (age < 50.0f) ? 0.12f : 0.05f;
    } else {
      p = 0.012f + 0.04f / (1.0f + std::exp(-(age - 75.0f) / 8.0f));
    }
    return clampf(p, 0.0f, 0.95f);
  }
  p *= is_male ? ki.male_mult : ki.female_mult;
  return clampf(p, 0.0f, 0.95f);
}

SystemicDiseaseStack sample_adult_disease_stack(const BodyGenome& genome, uint64_t seed) noexcept {
  SystemicDiseaseStack st{};
  Rng rng(seed ^ 0xA5A5F00DCAFEull);
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool male = (genome.sex == BiologicalSex::Male);
  std::array<bool, kKindCount> has{};

  auto draw = [&](K k, float mult) {
    if (st.count >= kMaxSystemicDiseases) return;
    const float p = clampf(systemic_disease_adult_prevalence(k, age, male) * mult, 0.0f, 0.95f);
    if (rng.u01() < p) {
      const float u = rng.u01();
      const float sev = clampf(0.12f + 0.88f * std::pow(u, 1.5f), 0.0f, 1.0f);
      const float max_dur = std::max(1.0f, std::min(30.0f, age - 18.0f));
      const float dur = 0.5f + rng.u01() * max_dur;
      if (add_systemic_disease(st, k, sev, dur)) has[kind_index(k)] = true;
    }
  };
  auto h = [&](K k) { return has[kind_index(k)]; };

  draw(K::ArterialHypertension, 1.0f);
  draw(K::Type2Diabetes, h(K::ArterialHypertension) ? 1.8f : 1.0f);
  draw(K::Masld, h(K::Type2Diabetes) ? 2.2f : 1.0f);
  draw(K::ChronicKidneyDisease,
       (h(K::Type2Diabetes) ? 2.5f : 1.0f) * (h(K::ArterialHypertension) ? 2.0f : 1.0f));
  draw(K::CoronaryArteryDisease,
       (h(K::Type2Diabetes) ? 2.2f : 1.0f) * (h(K::ArterialHypertension) ? 1.8f : 1.0f) *
           (h(K::ChronicKidneyDisease) ? 1.6f : 1.0f));
  draw(K::PeripheralArteryDisease,
       (h(K::Type2Diabetes) ? 2.0f : 1.0f) * (h(K::CoronaryArteryDisease) ? 1.8f : 1.0f));
  draw(K::HeartFailureReducedEF, (h(K::CoronaryArteryDisease) ? 4.0f : 1.0f) * (h(K::ArterialHypertension) ? 1.8f : 1.0f));
  draw(K::HeartFailurePreservedEF,
       (h(K::ArterialHypertension) ? 2.2f : 1.0f) * (h(K::Type2Diabetes) ? 2.0f : 1.0f));
  draw(K::AtrialFibrillation,
       (h(K::HeartFailureReducedEF) || h(K::HeartFailurePreservedEF) ? 2.5f : 1.0f) *
           (h(K::ArterialHypertension) ? 1.5f : 1.0f));
  draw(K::AorticStenosis, 1.0f);
  draw(K::Copd, 1.0f);
  draw(K::Asthma, 1.0f);
  draw(K::PulmonaryFibrosisIpf, 1.0f);
  draw(K::LiverCirrhosis, h(K::Masld) ? 3.5f : 1.0f);
  draw(K::Hypothyroidism, 1.0f);
  draw(K::Hyperthyroidism, 1.0f);
  draw(K::IronDeficiencyAnemia, h(K::ChronicKidneyDisease) ? 1.5f : 1.0f);
  draw(K::Gerd, 1.0f);
  return st;
}

ClinicalPanel evaluate_disease_panel(const BodyGenome& genome, const SystemicDiseaseStack& stack) {
  ClinicalPanel p{};
  const float age = clampf(static_cast<float>(genome.age_years), 18.0f, 95.0f);
  const bool male = (genome.sex == BiologicalSex::Male);

  // ---- Healthy baseline from existing organ evaluators -------------------------------------
  const CardiacCycleState cs = evaluate_cardiac_cycle(genome, CardiacCycleInput{});
  const RespiratoryCycleState rs = evaluate_respiratory_cycle(genome, RespiratoryCycleInput{});
  const HepatobiliaryState hb = evaluate_hepatobiliary_physiology(genome);
  const RenalPhysiologyState rn = evaluate_renal_physiology(genome);
  const EndocrineReproductiveState en = evaluate_endocrine_reproductive_physiology(genome);
  const SystemicVascularState sy = evaluate_systemic_hemodynamics(genome);
  const GiPhysiologyState gi = evaluate_gi_physiology(genome);

  p.heart_rate_bpm = cs.heart_rate_bpm;
  p.systolic_bp_mmhg = cs.systolic_bp_mmhg;
  p.diastolic_bp_mmhg = cs.diastolic_bp_mmhg;
  p.cardiac_output_l_min = cs.cardiac_output_l_min;
  p.lv_ejection_fraction_pct = cs.ejection_fraction_pct;
  p.lv_mass_g = cs.lv_mass_g;
  p.lv_edv_ml = cs.lv_edv_ml;
  p.left_atrial_pressure_mmhg = 8.0f;
  p.bnp_pg_ml = clampf(18.0f + 0.45f * std::max(0.0f, age - 20.0f), 10.0f, 60.0f);
  p.pulse_wave_velocity_mps = sy.carotid_femoral_pwv_mps;
  p.ankle_brachial_index = sy.ankle_brachial_index;
  p.coronary_flow_reserve = 4.0f;
  p.aortic_valve_area_cm2 = 3.0f;
  p.mean_pulmonary_artery_pressure_mmhg = 14.0f;

  p.tlc_l = rs.tlc_l;
  p.fvc_l = rs.fvc_l;
  p.fev1_l = rs.fev1_l;
  p.fev1_fvc_ratio = rs.fev1_fvc_ratio;
  p.rv_l = rs.rv_l;
  p.pao2_mmhg = rs.pao2_arterial_mmhg;
  p.paco2_mmhg = rs.paco2_arterial_mmhg;

  p.alt_u_l = male ? 30.0f : 22.0f;
  p.ast_u_l = male ? 26.0f : 22.0f;
  p.bilirubin_mg_dl = 0.7f;
  p.albumin_g_l = clampf(static_cast<float>(genome.metabolic.serum_albumin_g_L), 20.0f, 55.0f);
  p.inr = 1.0f;
  p.platelets_g_l = male ? 230.0f : 260.0f;
  p.hvpg_mmhg = hb.hepatic_venous_pressure_gradient_mmhg;
  p.portal_pressure_mmhg = hb.portal_venous_pressure_mmhg;
  p.liver_fat_pct = 3.0f;
  p.liver_volume_ml = hb.standard_liver_volume_ml;
  p.spleen_volume_ml = hb.spleen_volume_ml;

  p.serum_creatinine_mg_dl = rn.serum_creatinine_mg_dl;
  p.potassium_mmol_l = 4.2f;
  p.kidney_length_cm = rn.left_kidney_length_cm;
  p.functional_nephrons_millions = rn.functional_nephrons_millions;

  p.fasting_glucose_mg_dl = hb.plasma_glucose_mg_dl;
  p.tsh_miu_l = en.tsh_miu_l;
  p.free_t4_pmol_l = en.free_t4_pmol_l;
  p.thyroid_volume_cm3 = en.thyroid_volume_cm3;
  p.pth_pg_ml = en.intact_pth_pg_ml;
  p.hemoglobin_g_dl = male ? 15.0f : 13.5f;
  p.ferritin_ug_l = male ? 120.0f : 55.0f;

  p.les_pressure_mmhg = gi.les_pressure_mmhg;
  p.esophageal_acid_exposure_pct = 1.5f;

  // Baselines retained for ratio-based, exactly-neutral-at-zero modifiers.
  const float hr0 = std::max(30.0f, p.heart_rate_bpm);
  const float co0 = std::max(1.0f, p.cardiac_output_l_min);
  const float ef0 = std::max(20.0f, p.lv_ejection_fraction_pct);
  const float edv0 = std::max(40.0f, p.lv_edv_ml);
  const float sv0 = edv0 * ef0 / 100.0f;
  const float tlc0 = std::max(1.0f, p.tlc_l);
  const float fev10 = std::max(0.5f, p.fev1_l);
  const float scr0 = std::max(0.3f, p.serum_creatinine_mg_dl);
  const float hvpg0 = p.hvpg_mmhg;
  const float portal0 = p.portal_pressure_mmhg;
  const float liver0 = std::max(500.0f, p.liver_volume_ml);
  const float spleen0 = std::max(50.0f, p.spleen_volume_ml);
  const float kidney0 = std::max(7.0f, p.kidney_length_cm);
  const float thy0 = std::max(4.0f, p.thyroid_volume_cm3);
  const float lvm0 = std::max(40.0f, p.lv_mass_g);
  const float abi0 = std::max(0.8f, p.ankle_brachial_index);
  const float glucose0 = p.fasting_glucose_mg_dl;

  // ---- Severity / duration lookup (order-independent pipeline) ------------------------------
  std::array<float, kKindCount> sev{};
  std::array<float, kKindCount> chronic{};
  for (size_t i = 0; i < kKindCount; ++i) chronic[i] = 0.6f;
  for (uint8_t i = 0; i < stack.count && i < kMaxSystemicDiseases; ++i) {
    const SystemicDiseaseSpec& sp = stack.items[i];
    if (!kind_valid(sp.kind)) continue;
    const size_t ix = kind_index(sp.kind);
    sev[ix] = std::max(sev[ix], clamp01f(sp.severity_01));
    chronic[ix] = std::max(chronic[ix], 0.6f + 0.4f * clamp01f(sp.duration_years / 15.0f));
  }
  auto S = [&](K k) { return sev[kind_index(k)]; };
  auto C = [&](K k) { return chronic[kind_index(k)]; };

  const float s_t2 = S(K::Type2Diabetes), s_htn = S(K::ArterialHypertension);
  const float s_hfr = S(K::HeartFailureReducedEF), s_hfp = S(K::HeartFailurePreservedEF);
  const float s_ckd = S(K::ChronicKidneyDisease), s_copd = S(K::Copd), s_asth = S(K::Asthma);
  const float s_ipf = S(K::PulmonaryFibrosisIpf), s_cir = S(K::LiverCirrhosis), s_mas = S(K::Masld);
  const float s_hyp = S(K::Hypothyroidism), s_hyr = S(K::Hyperthyroidism);
  const float s_ida = S(K::IronDeficiencyAnemia), s_af = S(K::AtrialFibrillation);
  const float s_cad = S(K::CoronaryArteryDisease), s_pad = S(K::PeripheralArteryDisease);
  const float s_as = S(K::AorticStenosis), s_gerd = S(K::Gerd);

  // ---- 1. Glucose metabolism ----------------------------------------------------------------
  float fasting = glucose0;
  if (s_t2 > 0.0f) fasting += 25.0f + 175.0f * s_t2;
  fasting += 8.0f * s_mas + 4.0f * s_hyr;
  p.fasting_glucose_mg_dl = fasting;
  p.hba1c_pct = (1.30f * fasting - 9.0f + 46.7f) / 28.7f;

  // ---- 2. Blood pressure, vessels, thyroid-driven hemodynamics ------------------------------
  float sbp = p.systolic_bp_mmhg, dbp = p.diastolic_bp_mmhg, hr = p.heart_rate_bpm;
  if (s_htn > 0.0f) {
    sbp += 16.0f + 60.0f * s_htn;
    dbp += 9.0f + 30.0f * s_htn;
  }
  sbp += 14.0f * s_hyr;
  dbp += -6.0f * s_hyr + 8.0f * s_hyp;
  hr += 40.0f * s_hyr - 15.0f * s_hyp + 22.0f * s_ida + 18.0f * s_af;
  float pwv = p.pulse_wave_velocity_mps;
  pwv += (1.2f + 4.5f * s_htn) * (s_htn > 0.0f ? 1.0f : 0.0f) + 1.0f * s_t2 + 1.5f * s_ckd + 0.8f * s_cad;
  p.pulse_wave_velocity_mps = pwv;

  // ---- 3. Left heart: remodeling, EF, filling pressures -------------------------------------
  float ef = ef0, edv = edv0, lvm = lvm0, lap = p.left_atrial_pressure_mmhg;
  float bnp = p.bnp_pg_ml;
  if (s_htn > 0.0f) {
    lvm *= 1.0f + (0.10f + 0.50f * s_htn) * C(K::ArterialHypertension);
    lap += 2.0f + 5.0f * s_htn;
  }
  if (s_as > 0.0f) {
    lvm *= 1.0f + 0.55f * s_as * C(K::AorticStenosis);
    lap += 10.0f * s_as * s_as;
    if (s_as > 0.9f) ef -= 14.0f * (s_as - 0.9f) / 0.1f;
    bnp += 30.0f + 600.0f * s_as * s_as;
  }
  if (s_cad > 0.6f) ef -= 14.0f * (s_cad - 0.6f) / 0.4f;
  if (s_af > 0.0f) {
    ef -= 4.0f * s_af;
    lap += 4.0f * s_af;
    bnp += 60.0f + 300.0f * s_af;
  }
  if (s_hfr > 0.0f) {
    ef = ef * (1.0f - 0.66f * s_hfr);
    edv *= 1.0f + 0.55f * s_hfr;
    lvm *= 1.0f + 0.35f * s_hfr;
    lap += 24.0f * s_hfr;
    hr += 22.0f * s_hfr;
    sbp -= 18.0f * s_hfr;
    dbp -= 6.0f * s_hfr;
    bnp += 150.0f + 2800.0f * s_hfr * s_hfr;
  }
  if (s_hfp > 0.0f) {
    ef -= 8.0f * s_hfp;
    edv *= 1.0f - 0.12f * s_hfp;
    lvm *= 1.0f + 0.38f * s_hfp;
    lap += 16.0f * s_hfp;
    hr += 6.0f * s_hfp;
    bnp += 80.0f + 700.0f * s_hfp;
  }
  ef = clampf(ef, 8.0f, 80.0f);
  edv = clampf(edv, 60.0f, 400.0f);
  hr = clampf(hr, 35.0f, 190.0f);
  sbp = clampf(sbp, 70.0f, 260.0f);
  dbp = clampf(dbp, 35.0f, 150.0f);
  p.lv_ejection_fraction_pct = ef;
  p.lv_edv_ml = edv;
  p.lv_mass_g = lvm;
  p.left_atrial_pressure_mmhg = lap;
  p.bnp_pg_ml = bnp;
  p.heart_rate_bpm = hr;
  p.systolic_bp_mmhg = sbp;
  p.diastolic_bp_mmhg = dbp;
  p.lv_wall_scale = std::cbrt(std::max(0.2f, lvm / lvm0));
  {
    const float sv = edv * ef / 100.0f;
    float co = co0 * (sv / sv0) * (hr / hr0);
    co *= 1.0f - 0.15f * s_af;
    co *= 1.0f + 0.15f * s_ida + 0.25f * s_hyr - 0.12f * s_hyp;
    p.cardiac_output_l_min = clampf(co, 1.2f, 16.0f);
  }
  p.atrial_fibrillation = (s_af > 0.0f);

  // ---- 4. Coronary, peripheral arterial, valve ---------------------------------------------
  if (s_cad > 0.0f) {
    p.coronary_stenosis_pct = 15.0f + 75.0f * s_cad;
    p.coronary_flow_reserve = 4.0f * (1.0f - 0.78f * s_cad);
  }
  if (s_pad > 0.0f) p.ankle_brachial_index = abi0 * (1.0f - 0.62f * s_pad);
  if (s_as > 0.0f) {
    p.aortic_valve_area_cm2 = 3.0f - 2.4f * s_as;
  }
  {
    const float sv = edv * ef / 100.0f;
    const float flow_ml_s = std::max(40.0f, sv) / 0.33f;
    const float g = flow_ml_s / (44.3f * std::max(0.3f, p.aortic_valve_area_cm2));
    p.aortic_mean_gradient_mmhg = g * g;
  }

  // ---- 5. Lung ------------------------------------------------------------------------------
  float fev1 = fev10, fvc = p.fvc_l, rv = p.rv_l, tlc = tlc0, pao2 = p.pao2_mmhg, paco2 = p.paco2_mmhg;
  float mpap = p.mean_pulmonary_artery_pressure_mmhg;
  if (s_copd > 0.0f) {
    fev1 *= 1.0f - 0.76f * s_copd;
    fvc *= 1.0f - 0.28f * s_copd;
    rv *= 1.0f + 1.30f * s_copd;
    tlc *= 1.0f + 0.22f * s_copd;
    pao2 -= 34.0f * safe_pow(s_copd, 1.4f);
    paco2 += 16.0f * s_copd * s_copd;
    mpap += 4.0f + 18.0f * s_copd;
  }
  if (s_asth > 0.0f) {
    fev1 *= 1.0f - 0.50f * s_asth;
    fvc *= 1.0f - 0.12f * s_asth;
    rv *= 1.0f + 0.50f * s_asth;
    pao2 -= 12.0f * s_asth;
    paco2 += 5.0f * s_asth * s_asth;
  }
  if (s_ipf > 0.0f) {
    fev1 *= 1.0f - 0.60f * s_ipf;
    fvc *= 1.0f - 0.68f * s_ipf;
    tlc *= 1.0f - 0.50f * s_ipf;
    rv *= 1.0f - 0.30f * s_ipf;
    pao2 -= 38.0f * s_ipf;
    mpap += 3.0f + 16.0f * s_ipf;
  }
  if (s_hfr > 0.0f || s_hfp > 0.0f) {
    pao2 -= 6.0f * std::max(s_hfr, s_hfp);
  }
  mpap += 0.45f * (lap - 8.0f);
  p.fev1_l = std::max(0.2f, fev1);
  p.fvc_l = std::max(0.3f, fvc);
  p.rv_l = std::max(0.3f, rv);
  p.tlc_l = std::max(1.2f, tlc);
  p.pao2_mmhg = clampf(pao2, 30.0f, 105.0f);
  p.paco2_mmhg = clampf(paco2, 25.0f, 90.0f);
  p.fev1_fvc_ratio = clampf(p.fev1_l / p.fvc_l, 0.2f, 1.0f);
  p.fev1_pct_predicted = 100.0f * p.fev1_l / fev10;
  p.lung_hyperinflation_scale = std::cbrt(p.tlc_l / tlc0);
  p.mean_pulmonary_artery_pressure_mmhg = clampf(mpap, 10.0f, 80.0f);

  // ---- 6. Liver / portal system -------------------------------------------------------------
  float alt = p.alt_u_l, ast = p.ast_u_l, bili = p.bilirubin_mg_dl, alb = p.albumin_g_l;
  float inr = p.inr, plt = p.platelets_g_l, liver = liver0, spleen = spleen0, fat = p.liver_fat_pct;
  float hvpg = hvpg0, portal = portal0;
  if (s_mas > 0.0f) {
    fat = 3.0f + 32.0f * s_mas;
    alt += 10.0f + 75.0f * s_mas;
    ast += 6.0f + 40.0f * s_mas;
    liver *= 1.0f + 0.25f * s_mas;
  }
  if (s_cir > 0.0f) {
    hvpg = hvpg0 + 18.0f * safe_pow(s_cir, 1.1f);
    portal = portal0 + 0.9f * (hvpg - hvpg0);
    plt *= 1.0f - 0.62f * s_cir;
    spleen *= 1.0f + 2.0f * s_cir;
    liver *= 1.0f - 0.32f * s_cir;
    alb -= 17.0f * safe_pow(s_cir, 1.5f);
    bili += 0.2f + 6.5f * safe_pow(s_cir, 2.2f);
    inr += 1.1f * safe_pow(s_cir, 1.8f);
    ast += 10.0f + 45.0f * s_cir;
    alt += 6.0f + 25.0f * s_cir;
    fat *= 1.0f - 0.6f * s_cir;
    p.ascites_grade = (s_cir > 0.85f) ? 3.0f : (s_cir > 0.70f) ? 2.0f : (s_cir > 0.55f) ? 1.0f : 0.0f;
  }
  {
    const float hf_c = std::max(s_hfr, 0.5f * s_hfp);
    if (hf_c > 0.0f) {  // congestive hepatopathy
      bili += 0.6f * hf_c;
      alt += 15.0f * hf_c;
      alb -= 3.0f * hf_c;
      portal += 3.0f * hf_c;
    }
  }
  p.alt_u_l = alt;
  p.ast_u_l = ast;
  p.bilirubin_mg_dl = bili;
  p.albumin_g_l = clampf(alb, 10.0f, 55.0f);
  p.inr = inr;
  p.platelets_g_l = std::max(15.0f, plt);
  p.hvpg_mmhg = hvpg;
  p.portal_pressure_mmhg = portal;
  p.liver_fat_pct = clampf(fat, 0.5f, 60.0f);
  p.liver_volume_ml = liver;
  p.spleen_volume_ml = spleen;
  p.liver_volume_scale = std::cbrt(std::max(0.2f, liver / liver0));
  p.spleen_volume_scale = std::cbrt(std::max(0.2f, spleen / spleen0));

  // ---- 7. Kidney (survival-product nephron loss with cross-organ interactions) --------------
  float surv = 1.0f;
  surv *= 1.0f - 0.93f * s_ckd;
  surv *= 1.0f - 0.20f * s_t2 * C(K::Type2Diabetes);
  surv *= 1.0f - 0.14f * s_htn * C(K::ArterialHypertension);
  surv *= 1.0f - 0.10f * s_t2 * s_htn;
  surv *= 1.0f - 0.25f * s_hfr - 0.10f * s_hfp;
  if (s_cir > 0.7f) surv *= 1.0f - 0.55f * (s_cir - 0.7f) / 0.3f;
  surv = clampf(surv, 0.03f, 1.0f);
  const float loss = 1.0f - surv;
  p.serum_creatinine_mg_dl = clampf(scr0 / surv, 0.3f, 15.0f);
  p.functional_nephrons_millions = rn.functional_nephrons_millions * surv;
  p.kidney_length_cm = kidney0 * (1.0f - 0.30f * loss);
  p.kidney_length_scale = p.kidney_length_cm / kidney0;
  p.potassium_mmol_l = 4.2f + 1.9f * std::max(0.0f, loss - 0.6f) / 0.4f;
  p.pth_pg_ml = p.pth_pg_ml * (1.0f + 5.0f * std::max(0.0f, loss - 0.55f) / 0.45f);
  p.egfr_ckd_epi_2021 = ckd_epi_2021_egfr(p.serum_creatinine_mg_dl, age, !male);

  // ---- 8. Thyroid, blood ----------------------------------------------------------------
  if (s_hyp > 0.0f) {
    p.tsh_miu_l = en.tsh_miu_l * (1.0f + 38.0f * safe_pow(s_hyp, 1.3f));
    p.free_t4_pmol_l = en.free_t4_pmol_l * (1.0f - 0.58f * s_hyp);
    p.thyroid_volume_cm3 = thy0 * (1.0f - 0.35f * s_hyp);
  }
  if (s_hyr > 0.0f) {
    p.tsh_miu_l = std::max(0.01f, en.tsh_miu_l * safe_pow(1.0f - s_hyr, 3.0f));
    p.free_t4_pmol_l = en.free_t4_pmol_l * (1.0f + 2.4f * s_hyr);
    p.thyroid_volume_cm3 = thy0 * (1.0f + 0.9f * s_hyr);
  }
  p.thyroid_volume_scale = std::cbrt(p.thyroid_volume_cm3 / thy0);
  {
    float hbv = p.hemoglobin_g_dl - 6.0f * s_ida - 4.5f * std::max(0.0f, loss - 0.6f) / 0.4f;
    p.hemoglobin_g_dl = clampf(hbv, 4.5f, 19.0f);
    p.ferritin_ug_l = p.ferritin_ug_l * (1.0f - 0.95f * s_ida);
  }

  // ---- 9. GI ----------------------------------------------------------------------------
  if (s_gerd > 0.0f) {
    p.les_pressure_mmhg = gi.les_pressure_mmhg * (1.0f - 0.65f * s_gerd);
    p.esophageal_acid_exposure_pct = 1.5f + 22.0f * s_gerd;
  }

  // ---- 10. Derived staging ------------------------------------------------------------------
  const float eg = p.egfr_ckd_epi_2021;
  p.ckd_g_stage = (eg >= 90.0f) ? 1 : (eg >= 60.0f) ? 2 : (eg >= 30.0f) ? 3 : (eg >= 15.0f) ? 4 : 5;

  if (p.fev1_fvc_ratio < 0.70f) {
    const float pc = p.fev1_pct_predicted;
    p.gold_grade = (pc >= 80.0f) ? 1 : (pc >= 50.0f) ? 2 : (pc >= 30.0f) ? 3 : 4;
  } else {
    p.gold_grade = 0;
  }

  {
    int pts = 0;
    pts += (p.bilirubin_mg_dl < 2.0f) ? 1 : (p.bilirubin_mg_dl <= 3.0f) ? 2 : 3;
    pts += (p.albumin_g_l > 35.0f) ? 1 : (p.albumin_g_l >= 28.0f) ? 2 : 3;
    pts += (p.inr < 1.7f) ? 1 : (p.inr <= 2.3f) ? 2 : 3;
    pts += (p.ascites_grade < 0.5f) ? 1 : (p.ascites_grade < 1.5f) ? 2 : 3;
    pts += (s_cir < 0.60f) ? 1 : (s_cir < 0.85f) ? 2 : 3;
    p.child_pugh_points = pts;
    p.child_pugh_class = (pts <= 6) ? 'A' : (pts <= 9) ? 'B' : 'C';
    const float bil_m = std::max(1.0f, p.bilirubin_mg_dl);
    const float inr_m = std::max(1.0f, p.inr);
    const float cr_m = clampf(p.serum_creatinine_mg_dl, 1.0f, 4.0f);
    const float meld = 3.78f * safe_ln(bil_m) + 11.2f * safe_ln(inr_m) + 9.57f * safe_ln(cr_m) + 6.43f;
    const float na = clampf(140.0f - 12.0f * std::max(0.0f, (s_cir - 0.6f) / 0.4f), 125.0f, 137.0f);
    const float m = std::max(6.0f, meld);
    p.meld_na = std::max(6.0f, m + 1.32f * (137.0f - na) - 0.033f * m * (137.0f - na));
  }

  const float s_hf = std::max(s_hfr, s_hfp);
  p.nyha_class = (s_hf < 0.20f) ? 1 : (s_hf < 0.45f) ? 2 : (s_hf < 0.75f) ? 3 : 4;
  if (s_hf > 0.0f) {
    p.hf_phenotype = (ef <= 40.0f) ? "HFrEF" : (ef < 50.0f) ? "HFmrEF" : "HFpEF";
  } else {
    p.hf_phenotype = "none";
  }

  if (sbp >= 180.0f || dbp >= 120.0f) p.bp_stage = 4;
  else if (sbp >= 140.0f || dbp >= 90.0f) p.bp_stage = 3;
  else if (sbp >= 130.0f || dbp >= 80.0f) p.bp_stage = 2;
  else if (sbp >= 120.0f) p.bp_stage = 1;
  else p.bp_stage = 0;

  if (s_as <= 0.0f) p.aortic_stenosis_grade = 0;
  else if (p.aortic_valve_area_cm2 >= 1.5f) p.aortic_stenosis_grade = 1;
  else if (p.aortic_valve_area_cm2 >= 1.0f) p.aortic_stenosis_grade = 2;
  else p.aortic_stenosis_grade = 3;

  p.diabetes_class = (p.hba1c_pct >= 6.5f || p.fasting_glucose_mg_dl >= 126.0f) ? 2
                     : (p.hba1c_pct >= 5.7f || p.fasting_glucose_mg_dl >= 100.0f) ? 1
                                                                                   : 0;

  {
    int cv = 0;
    if (s_hf >= 0.20f || (s_hf > 0.0f && ef < 40.0f)) cv += 1;
    if (s_htn >= 0.20f || p.bp_stage >= 3) cv += 1;
    if (age >= 75.0f) cv += 2;
    else if (age >= 65.0f) cv += 1;
    if (p.diabetes_class == 2) cv += 1;
    if (s_cad >= 0.20f || s_pad >= 0.20f) cv += 1;
    if (!male) cv += 1;
    p.cha2ds2_vasc = cv;
  }

  {
    std::string sum;
    for (uint8_t i = 0; i < stack.count && i < kMaxSystemicDiseases; ++i) {
      const SystemicDiseaseSpec& sp = stack.items[i];
      if (!kind_valid(sp.kind) || sp.severity_01 <= 0.0f) continue;
      if (!sum.empty()) sum += "; ";
      sum += systemic_disease_name(sp.kind);
      sum += (sp.severity_01 < 0.34f) ? " (mild)" : (sp.severity_01 < 0.67f) ? " (moderate)" : " (severe)";
    }
    p.summary = sum.empty() ? std::string("No chronic conditions") : sum;
  }

  return p;
}

}  // namespace bs::physiology
