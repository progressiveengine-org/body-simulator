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
    {"Ischemic Stroke / TIA", "8B11", 0.09f, 75.0f, 8.5f, 1.15f, 0.90f},
    {"Pulmonary Embolism / DVT", "BB00", 0.025f, 70.0f, 11.0f, 1.05f, 0.95f},
    {"Inflammatory Bowel Disease", "DD70", 0.012f, 26.0f, 16.0f, 0.95f, 1.05f},
    {"Chronic Pancreatitis", "DC32", 0.008f, 54.0f, 10.0f, 1.50f, 0.65f},
    {"Systemic Sepsis", "1G40", 0.014f, 76.0f, 9.0f, 1.10f, 0.95f},
    {"Vitamin B12 / Folate Deficiency Anemia", "3A01", 0.055f, 72.0f, 11.0f, 0.95f, 1.05f},
    {"CKD-Mineral and Bone Disorder", "GB61.Z", 0.10f, 76.0f, 9.0f, 0.95f, 1.05f},
    {"Systemic Osteoporosis", "FB83.1", 0.24f, 72.0f, 8.5f, 0.35f, 1.65f},
    {"Parkinson's Disease", "8A00", 0.032f, 78.0f, 7.0f, 1.40f, 0.75f},
    {"Alzheimer's Disease & Dementia", "8A20", 0.26f, 84.0f, 6.0f, 0.85f, 1.15f},
    {"Rheumatoid Arthritis", "FA20", 0.018f, 56.0f, 14.0f, 0.50f, 1.50f},
    {"Obstructive Sleep Apnea", "7A41", 0.22f, 54.0f, 12.0f, 1.50f, 0.65f},
    // Stage 4.23 (v126) 25 Additional Multi-System Adult ICD-11 Diseases (Total = 55)
    {"Hypertrophic Cardiomyopathy", "BC43.0", 0.004f, 40.0f, 18.0f, 1.25f, 0.80f},
    {"Mitral Regurgitation", "BB61", 0.095f, 75.0f, 9.0f, 1.00f, 1.00f},
    {"Pulmonary Arterial Hypertension", "BB01", 0.005f, 58.0f, 14.0f, 0.55f, 1.45f},
    {"Thoracic Aortic Aneurysm", "BD50.0", 0.016f, 72.0f, 9.5f, 1.50f, 0.60f},
    {"Acute Myocardial Infarction", "BA41", 0.032f, 70.0f, 10.0f, 1.55f, 0.60f},
    {"Community-Acquired Pneumonia", "CA40", 0.030f, 72.0f, 12.0f, 1.15f, 0.90f},
    {"Bronchiectasis", "CA27", 0.012f, 68.0f, 11.0f, 0.80f, 1.20f},
    {"Chronic Rhinosinusitis", "CA0A", 0.11f, 45.0f, 18.0f, 1.05f, 0.95f},
    {"Vocal Fold Nodules / Chronic Laryngitis", "CA05", 0.035f, 42.0f, 18.0f, 0.70f, 1.30f},
    {"Primary Open-Angle Glaucoma", "9C61.0", 0.090f, 74.0f, 9.0f, 1.05f, 0.95f},
    {"Dry Eye Syndrome / Sjogren Keratoconjunctivitis", "9A78.6", 0.18f, 62.0f, 14.0f, 0.55f, 1.45f},
    {"Sensorineural Presbycusis", "AB51", 0.58f, 70.0f, 9.5f, 1.25f, 0.85f},
    {"Cholelithiasis / Acute Cholecystitis", "DC11", 0.16f, 58.0f, 14.0f, 0.60f, 1.40f},
    {"Celiac Disease", "DA95", 0.012f, 32.0f, 22.0f, 0.70f, 1.30f},
    {"Nephrolithiasis", "GB70", 0.11f, 52.0f, 15.0f, 1.40f, 0.70f},
    {"Benign Prostatic Hyperplasia", "GA90", 0.62f, 64.0f, 10.5f, 1.00f, 0.00f},
    {"Type 1 Diabetes Mellitus", "5A10", 0.008f, 18.0f, 30.0f, 1.05f, 0.95f},
    {"Cushing's Syndrome", "5A70", 0.003f, 45.0f, 16.0f, 0.40f, 1.60f},
    {"Addison's Disease (Primary Adrenal Insufficiency)", "5A74", 0.002f, 44.0f, 18.0f, 0.80f, 1.20f},
    {"Polycystic Ovary Syndrome", "5A80.1", 0.10f, 22.0f, 14.0f, 0.00f, 1.00f},
    {"Systemic Lupus Erythematosus", "4A40", 0.006f, 34.0f, 18.0f, 0.18f, 1.80f},
    {"Gout & Hyperuricemia", "FA25", 0.095f, 64.0f, 11.0f, 1.65f, 0.45f},
    {"Multiple Sclerosis", "8A40", 0.005f, 36.0f, 14.0f, 0.45f, 1.55f},
    {"Migraine with Aura", "8A80.1", 0.14f, 28.0f, 16.0f, 0.50f, 1.50f},
    {"Psoriasis Vulgaris", "EA90", 0.032f, 42.0f, 20.0f, 1.05f, 0.95f},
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
    if (!is_male) {
      p = (age < 50.0f) ? 0.12f : 0.05f;
    } else {
      p = 0.012f + 0.04f / (1.0f + std::exp(-(age - 75.0f) / 8.0f));
    }
    return clampf(p, 0.0f, 0.95f);
  }
  if (kind == K::BenignProstaticHyperplasia && !is_male) return 0.0f;
  if (kind == K::PolycysticOvarySyndrome) {
    if (is_male) return 0.0f;
    return (age <= 48.0f) ? 0.085f : 0.018f;
  }
  if (kind == K::MigraineWithAura) {
    const float age_peak = std::exp(-std::pow((age - 36.0f) / 24.0f, 2.0f));
    return clampf(0.11f * age_peak * (is_male ? 0.50f : 1.50f), 0.0f, 0.95f);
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
  draw(K::ObstructiveSleepApnea, h(K::ArterialHypertension) ? 1.7f : 1.0f);
  draw(K::Type2Diabetes, (h(K::ArterialHypertension) ? 1.8f : 1.0f) * (h(K::ObstructiveSleepApnea) ? 1.4f : 1.0f));
  draw(K::Masld, h(K::Type2Diabetes) ? 2.2f : 1.0f);
  draw(K::ChronicKidneyDisease,
       (h(K::Type2Diabetes) ? 2.5f : 1.0f) * (h(K::ArterialHypertension) ? 2.0f : 1.0f));
  draw(K::ChronicKidneyDiseaseMbd, h(K::ChronicKidneyDisease) ? 3.5f : 0.05f);
  draw(K::CoronaryArteryDisease,
       (h(K::Type2Diabetes) ? 2.2f : 1.0f) * (h(K::ArterialHypertension) ? 1.8f : 1.0f) *
           (h(K::ChronicKidneyDisease) ? 1.6f : 1.0f));
  draw(K::PeripheralArteryDisease,
       (h(K::Type2Diabetes) ? 2.0f : 1.0f) * (h(K::CoronaryArteryDisease) ? 1.8f : 1.0f));
  draw(K::HeartFailureReducedEF,
       (h(K::CoronaryArteryDisease) ? 4.0f : 1.0f) * (h(K::ArterialHypertension) ? 1.8f : 1.0f));
  draw(K::HeartFailurePreservedEF,
       (h(K::ArterialHypertension) ? 2.2f : 1.0f) * (h(K::Type2Diabetes) ? 2.0f : 1.0f));
  draw(K::AtrialFibrillation,
       (h(K::HeartFailureReducedEF) || h(K::HeartFailurePreservedEF) ? 2.5f : 1.0f) *
           (h(K::ArterialHypertension) ? 1.5f : 1.0f) * (h(K::ObstructiveSleepApnea) ? 1.4f : 1.0f));
  draw(K::IschemicStrokeTia,
       (h(K::AtrialFibrillation) ? 2.8f : 1.0f) * (h(K::ArterialHypertension) ? 1.8f : 1.0f));
  draw(K::AorticStenosis, 1.0f);
  draw(K::Copd, 1.0f);
  draw(K::Asthma, 1.0f);
  draw(K::PulmonaryFibrosisIpf, 1.0f);
  draw(K::PulmonaryEmbolismDvt, h(K::HeartFailureReducedEF) ? 2.0f : 1.0f);
  draw(K::LiverCirrhosis, h(K::Masld) ? 3.5f : 1.0f);
  draw(K::ChronicPancreatitis, 1.0f);
  draw(K::InflammatoryBowelDisease, 1.0f);
  draw(K::Gerd, 1.0f);
  draw(K::Hypothyroidism, 1.0f);
  draw(K::Hyperthyroidism, 1.0f);
  draw(K::IronDeficiencyAnemia,
       (h(K::ChronicKidneyDisease) ? 1.5f : 1.0f) * (h(K::InflammatoryBowelDisease) ? 2.5f : 1.0f));
  draw(K::VitaminB12FolateAnemia, h(K::InflammatoryBowelDisease) ? 2.0f : 1.0f);
  draw(K::OsteoporosisSystemic,
       (h(K::ChronicKidneyDiseaseMbd) ? 2.0f : 1.0f) * (h(K::RheumatoidArthritis) ? 1.8f : 1.0f));
  draw(K::RheumatoidArthritis, 1.0f);
  draw(K::ParkinsonsDisease, 1.0f);
  draw(K::AlzheimersDementia, h(K::IschemicStrokeTia) ? 1.6f : 1.0f);
  draw(K::SystemicSepsis, (h(K::ChronicKidneyDisease) || h(K::LiverCirrhosis)) ? 1.6f : 0.4f);
  // Stage 4.23 comorbid sampling across the 25 expanded ICD-11 conditions
  draw(K::HypertrophicCardiomyopathy, 1.0f);
  draw(K::MitralRegurgitation, h(K::HeartFailureReducedEF) ? 2.2f : 1.0f);
  draw(K::PulmonaryArterialHypertension, h(K::Copd) ? 2.0f : 1.0f);
  draw(K::ThoracicAorticAneurysm, h(K::ArterialHypertension) ? 2.1f : 1.0f);
  draw(K::AcuteMyocardialInfarction, h(K::CoronaryArteryDisease) ? 3.0f : 0.35f);
  draw(K::CommunityAcquiredPneumonia, (h(K::Copd) || h(K::HeartFailureReducedEF)) ? 1.8f : 0.8f);
  draw(K::Bronchiectasis, 1.0f);
  draw(K::ChronicRhinosinusitis, h(K::Asthma) ? 2.0f : 1.0f);
  draw(K::VocalFoldNodulesLaryngitis, h(K::Gerd) ? 1.6f : 1.0f);
  draw(K::PrimaryOpenAngleGlaucoma, h(K::Type2Diabetes) ? 1.5f : 1.0f);
  draw(K::DryEyeSyndromeSjogren, h(K::RheumatoidArthritis) ? 2.5f : 1.0f);
  draw(K::SensorineuralPresbycusis, 1.0f);
  draw(K::CholelithiasisCholecystitis, h(K::Masld) ? 1.8f : 1.0f);
  draw(K::CeliacDisease, 1.0f);
  draw(K::Nephrolithiasis, h(K::Type2Diabetes) ? 1.5f : 1.0f);
  if (male) draw(K::BenignProstaticHyperplasia, 1.0f);
  draw(K::Type1Diabetes, 0.5f);
  draw(K::CushingsSyndrome, 1.0f);
  draw(K::AddisonsDisease, 1.0f);
  if (!male) draw(K::PolycysticOvarySyndrome, 1.0f);
  draw(K::SystemicLupusErythematosus, 1.0f);
  draw(K::GoutHyperuricemia, (h(K::ChronicKidneyDisease) ? 2.2f : 1.0f) * (h(K::ArterialHypertension) ? 1.4f : 1.0f));
  draw(K::MultipleSclerosis, 1.0f);
  draw(K::MigraineWithAura, 1.0f);
  draw(K::PsoriasisVulgaris, 1.0f);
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

  // Geriatric physiological reserve index (homeostenosis for age > 65y; strictly 0.0 for <= 65y!)
  // and euhydration/dehydration hemorheology + orthostatic coupling (strictly 0.0 at hydration_fraction == 1.0!).
  const float geri_01 = clamp01f((age - 65.0f) / 30.0f);
  const float max_hr_age = std::max(115.0f, 208.0f - 0.7f * age);
  const float chrono_gain = 1.0f - 0.26f * geri_01;
  const float hyd = clampf(static_cast<float>(genome.metabolic.hydration_fraction), 0.50f, 1.25f);
  const float dehyd_01 = clamp01f((0.96f - hyd) / 0.36f);
  const bool upright_pose =
      (genome.initial_pose == PosePreset::Standing || genome.initial_pose == PosePreset::Sitting);
  const float ortho_w = upright_pose ? 1.0f : 0.15f;
  // Whole-blood relative viscosity (Quemada / hematocrit hemoconcentration relation; 1.0 when euhydrated!)
  const float rel_blood_viscosity = 1.0f + 0.38f * dehyd_01 + 0.24f * dehyd_01 * dehyd_01;

  p.heart_rate_bpm = cs.heart_rate_bpm;
  p.systolic_bp_mmhg = cs.systolic_bp_mmhg;
  p.diastolic_bp_mmhg = cs.diastolic_bp_mmhg;
  p.cardiac_output_l_min = cs.cardiac_output_l_min;
  p.lv_ejection_fraction_pct = cs.ejection_fraction_pct;
  p.lv_mass_g = cs.lv_mass_g;
  p.lv_edv_ml = cs.lv_edv_ml;
  // Mild age-dependent diastolic filling stiffness (8.0 mmHg <= 65y -> ~9.8 mmHg at 90y)
  p.left_atrial_pressure_mmhg = 8.0f + 2.2f * geri_01;
  p.bnp_pg_ml = clampf(18.0f + 0.45f * std::max(0.0f, age - 20.0f) + 12.0f * geri_01, 10.0f, 75.0f);
  p.pulse_wave_velocity_mps = sy.carotid_femoral_pwv_mps;
  p.ankle_brachial_index = sy.ankle_brachial_index;
  p.coronary_flow_reserve = 4.0f - 0.35f * geri_01;
  // Mild senescent aortic valve sclerosis (3.0 cm^2 <= 65y -> ~2.77 cm^2 at 90y; non-stenotic!)
  p.aortic_valve_area_cm2 = 3.0f - 0.28f * geri_01;
  p.mean_pulmonary_artery_pressure_mmhg = 14.0f + 1.8f * geri_01;

  p.tlc_l = rs.tlc_l;
  p.fvc_l = rs.fvc_l;
  p.fev1_l = rs.fev1_l;
  p.fev1_fvc_ratio = rs.fev1_fvc_ratio;
  p.rv_l = rs.rv_l;
  p.pao2_mmhg = rs.pao2_arterial_mmhg;
  p.paco2_mmhg = rs.paco2_arterial_mmhg;
  p.ahi_events_hr = 1.5f;
  p.nadir_spo2_pct = 95.0f;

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
  p.les_pressure_mmhg = gi.les_pressure_mmhg;
  p.esophageal_acid_exposure_pct = 1.5f;
  p.fecal_calprotectin_ug_g = 28.0f;
  p.fecal_elastase_ug_g = 480.0f;

  p.serum_creatinine_mg_dl = rn.serum_creatinine_mg_dl;
  p.potassium_mmol_l = 4.2f;
  p.kidney_length_cm = rn.left_kidney_length_cm;
  p.functional_nephrons_millions = rn.functional_nephrons_millions;
  p.phosphate_mg_dl = 3.4f;
  p.ionized_ca_mmol_l = en.ionized_ca_mmol_l;
  // Physiological age/sex baseline BMD T-score (mild senescent loss; stays normal >-1.0 in young adults)
  const float postmeno_drop = (!male && age > 50.0f) ? (0.022f * (age - 50.0f)) : 0.0f;
  const float age_bmd_drop = 0.014f * std::max(0.0f, age - 35.0f);
  p.dexa_t_score = clampf(-0.05f - age_bmd_drop - postmeno_drop, -2.0f, 0.5f);
  p.frax_10y_pct = clampf(2.0f + 0.16f * std::max(0.0f, age - 40.0f) + (!male ? 1.5f : 0.0f), 1.5f, 14.0f);

  p.fasting_glucose_mg_dl = hb.plasma_glucose_mg_dl;
  p.tsh_miu_l = en.tsh_miu_l;
  p.free_t4_pmol_l = en.free_t4_pmol_l;
  p.thyroid_volume_cm3 = en.thyroid_volume_cm3;
  p.pth_pg_ml = en.intact_pth_pg_ml;
  p.hemoglobin_g_dl = male ? 15.0f : 13.5f;
  p.mcv_fl = 89.0f;
  p.ferritin_ug_l = male ? 120.0f : 55.0f;
  p.vitamin_b12_pg_ml = 480.0f;
  p.crp_mg_l = 1.2f;
  p.esr_mm_hr = male ? 8.0f : 11.0f;
  p.lactate_mmol_l = 1.0f;
  p.procalcitonin_ng_ml = 0.05f;
  p.d_dimer_ug_l = 220.0f;

  p.nihss_score = 0.0f;
  p.cerebral_perfusion_pct = 100.0f;
  p.updrs_motor_score = 0.0f;
  p.striatal_dopamine_pct = 100.0f;
  p.mmse_score = 30.0f;
  p.das28_score = 1.6f;
  p.hs_troponin_i_ng_l = male ? 4.8f : 3.2f;
  p.lvot_gradient_mmhg = 3.0f;
  p.ascending_aorta_diam_mm = (male ? 31.8f : 29.2f) + 0.08f * std::max(0.0f, age - 25.0f);
  p.iop_mmhg = 14.5f + 0.03f * std::max(0.0f, age - 40.0f);
  p.optic_cup_disc_ratio = 0.30f;
  p.tear_osmolarity_mosm_l = 294.0f + 0.14f * std::max(0.0f, age - 30.0f);
  p.hf_hearing_loss_db = clampf(8.0f + 0.18f * std::max(0.0f, age - 30.0f), 6.0f, 24.0f);
  p.sinus_lund_mackay_score = 0.0f;
  p.vocal_jitter_pct = 0.35f;
  p.serum_uric_acid_mg_dl = male ? 5.6f : 4.5f;
  p.morning_cortisol_ug_dl = 13.5f;
  p.serum_sodium_mmol_l = 140.0f;
  p.serum_ketones_mmol_l = 0.15f;
  p.prostate_volume_ml = male ? clampf(21.0f + 0.14f * std::max(0.0f, age - 25.0f), 18.0f, 32.0f) : 0.0f;
  p.ipss_score = 0.0f;
  p.edss_score = 0.0f;
  p.pasi_score = 0.0f;
  p.sle_malar_erythema_01 = 0.0f;
  p.marsh_villous_grade = 0;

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
  const float hb0 = p.hemoglobin_g_dl;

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
  const float s_str = S(K::IschemicStrokeTia), s_pe = S(K::PulmonaryEmbolismDvt);
  const float s_ibd = S(K::InflammatoryBowelDisease), s_pan = S(K::ChronicPancreatitis);
  const float s_sep = S(K::SystemicSepsis), s_b12 = S(K::VitaminB12FolateAnemia);
  const float s_mbd = S(K::ChronicKidneyDiseaseMbd), s_ost = S(K::OsteoporosisSystemic);
  const float s_pk = S(K::ParkinsonsDisease), s_alz = S(K::AlzheimersDementia);
  const float s_ra = S(K::RheumatoidArthritis), s_osa = S(K::ObstructiveSleepApnea);
  const float s_hcm = S(K::HypertrophicCardiomyopathy), s_mr = S(K::MitralRegurgitation);
  const float s_pah = S(K::PulmonaryArterialHypertension), s_taa = S(K::ThoracicAorticAneurysm);
  const float s_ami = S(K::AcuteMyocardialInfarction), s_cap = S(K::CommunityAcquiredPneumonia);
  const float s_brx = S(K::Bronchiectasis), s_crs = S(K::ChronicRhinosinusitis);
  const float s_vox = S(K::VocalFoldNodulesLaryngitis), s_glc = S(K::PrimaryOpenAngleGlaucoma);
  const float s_dry = S(K::DryEyeSyndromeSjogren), s_prs = S(K::SensorineuralPresbycusis);
  const float s_chl = S(K::CholelithiasisCholecystitis), s_cel = S(K::CeliacDisease);
  const float s_stn = S(K::Nephrolithiasis), s_bph = male ? S(K::BenignProstaticHyperplasia) : 0.0f;
  const float s_t1  = S(K::Type1Diabetes), s_csh = S(K::CushingsSyndrome);
  const float s_add = S(K::AddisonsDisease), s_pco = (!male) ? S(K::PolycysticOvarySyndrome) : 0.0f;
  const float s_sle = S(K::SystemicLupusErythematosus), s_gou = S(K::GoutHyperuricemia);
  const float s_ms  = S(K::MultipleSclerosis), s_mig = S(K::MigraineWithAura);
  const float s_pso = S(K::PsoriasisVulgaris);

  // ---- 1. Glucose metabolism (T2DM + T1DM + Cushing + PCOS + pancreatogenic Type 3c + sepsis) -
  float fasting = glucose0;
  if (s_t2 > 0.0f) fasting += 25.0f + 175.0f * s_t2;
  if (s_t1 > 0.0f) fasting += 45.0f + 295.0f * s_t1;
  if (s_pan > 0.0f) fasting += 12.0f + 78.0f * s_pan;
  if (s_csh > 0.0f) fasting += 18.0f + 62.0f * s_csh;
  if (s_pco > 0.0f) fasting += 10.0f + 26.0f * s_pco;
  if (s_add > 0.0f) fasting = std::max(46.0f, fasting - 22.0f * s_add);
  fasting += 8.0f * s_mas + 4.0f * s_hyr + 38.0f * s_sep;
  p.fasting_glucose_mg_dl = fasting;
  p.hba1c_pct = (1.30f * fasting - 9.0f + 46.7f) / 28.7f;
  if (s_t1 > 0.0f) p.serum_ketones_mmol_l = 0.15f + 7.2f * safe_pow(s_t1, 1.45f);

  // ---- 2. Blood pressure, vessels, OSA, PE, sepsis & thyroid hemodynamics -------------------
  float sbp = p.systolic_bp_mmhg, dbp = p.diastolic_bp_mmhg, hr = p.heart_rate_bpm;
  if (s_htn > 0.0f) {
    sbp += 16.0f + 60.0f * s_htn;
    dbp += 9.0f + 30.0f * s_htn;
  }
  sbp += 14.0f * s_hyr + 16.0f * s_osa + 28.0f * s_csh - 34.0f * s_add - 24.0f * s_ami;
  dbp += -6.0f * s_hyr + 8.0f * s_hyp + 10.0f * s_osa + 14.0f * s_csh - 20.0f * s_add - 12.0f * s_ami;
  if (s_sep > 0.0f) {
    sbp -= 44.0f * safe_pow(s_sep, 1.1f);
    dbp -= 28.0f * safe_pow(s_sep, 1.1f);
  }
  if (s_pe > 0.70f) {
    const float mass_pe = (s_pe - 0.70f) / 0.30f;
    sbp -= 30.0f * mass_pe;
    dbp -= 16.0f * mass_pe;
  }
  hr += (40.0f * s_hyr - 15.0f * s_hyp + 22.0f * s_ida + 16.0f * s_b12 + 18.0f * s_af + 32.0f * s_pe +
         48.0f * s_sep + 28.0f * s_ami + 22.0f * s_cap + 18.0f * s_pah + 14.0f * s_add) * chrono_gain;
  // Dehydration -> blood viscosity elevation & upright orthostatic baroreflex HR/BP response (0.0 when euhydrated!)
  const float vol_dep_01 = clamp01f(
      dehyd_01 + 0.28f * std::max(0.0f, s_t1 - 0.45f) + 0.22f * s_add + 0.16f * std::max(0.0f, s_ibd - 0.50f));
  if (dehyd_01 > 0.0f) {
    sbp -= 16.0f * dehyd_01 * ortho_w * (1.0f + 0.35f * geri_01);
    dbp -= 6.0f * dehyd_01 * ortho_w * (1.0f + 0.25f * geri_01);
    hr += 26.0f * dehyd_01 * ortho_w * chrono_gain;
  }
  float pwv = p.pulse_wave_velocity_mps;
  pwv += (1.2f + 4.5f * s_htn) * (s_htn > 0.0f ? 1.0f : 0.0f) + 1.0f * s_t2 + 1.5f * s_ckd +
         0.8f * s_cad + 0.9f * s_osa + 0.6f * s_mbd + 0.95f * (rel_blood_viscosity - 1.0f);
  p.pulse_wave_velocity_mps = pwv;

  // Hypertension & arterial stiffness -> reflected-wave systolic augmentation & cardiac afterload coupling!
  const float pwv_excess = std::max(0.0f, pwv - sy.carotid_femoral_pwv_mps);
  if (pwv_excess > 0.0f) {
    sbp += 4.5f * clamp01f(pwv_excess / 7.5f);
  }
  const float afterload_idx =
      clamp01f(0.62f * clamp01f((sbp - 128.0f) / 92.0f) + 0.38f * clamp01f(pwv_excess / 8.0f));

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
  if (s_pe > 0.0f) bnp += 45.0f + 420.0f * s_pe * s_pe;
  if (s_sep > 0.6f) ef -= 12.0f * (s_sep - 0.6f) / 0.4f;  // septic cardiomyopathy
  if (s_hcm > 0.0f) {
    lvm *= 1.0f + (0.28f + 0.78f * s_hcm);
    edv *= 1.0f - 0.18f * s_hcm;
    ef += 8.0f * s_hcm;
    lap += 12.0f * s_hcm;
    bnp += 120.0f + 780.0f * s_hcm * s_hcm;
    p.lvot_gradient_mmhg = 3.0f + 92.0f * safe_pow(s_hcm, 1.2f);
  }
  if (s_mr > 0.0f) {
    edv *= 1.0f + 0.42f * s_mr;
    lap += 18.0f * s_mr;
    bnp += 90.0f + 620.0f * s_mr * s_mr;
    if (s_mr > 0.65f) ef -= 12.0f * (s_mr - 0.65f) / 0.35f;
  }
  if (s_ami > 0.0f) {
    ef -= 26.0f * s_ami;
    lap += 14.0f * s_ami;
    bnp += 180.0f + 1400.0f * s_ami;
    p.hs_troponin_i_ng_l += 220.0f + 24000.0f * safe_pow(s_ami, 1.6f);
    p.coronary_stenosis_pct = std::max(p.coronary_stenosis_pct, 75.0f + 25.0f * s_ami);
  }
  if (s_taa > 0.0f) {
    const float a0 = p.ascending_aorta_diam_mm;
    p.ascending_aorta_diam_mm = a0 + 8.0f + 30.0f * s_taa;
    p.aortic_root_scale = clampf(p.ascending_aorta_diam_mm / std::max(24.0f, a0), 1.0f, 2.2f);
  }

  // Ventricular-arterial afterload coupling (arterial stiffness/HTN -> LV wall stress & filling pressure)
  if (afterload_idx > 0.0f) {
    lvm *= 1.0f + 0.07f * clamp01f(pwv_excess / 8.0f);
    lap += 3.0f * afterload_idx * (1.0f + 0.25f * geri_01);
    bnp += 22.0f * afterload_idx * afterload_idx;
    if (afterload_idx > 0.50f) ef -= 3.0f * (afterload_idx - 0.50f) / 0.50f;
  }
  // Dehydration / volume depletion reduces venous return preload (`EDV`) in upright posture!
  if (vol_dep_01 > 0.0f) {
    edv *= 1.0f - 0.16f * vol_dep_01 * ortho_w;
  }

  ef = clampf(ef, 8.0f, 80.0f);
  edv = clampf(edv, 60.0f, 400.0f);
  hr = clampf(hr, 35.0f, max_hr_age);
  sbp = clampf(sbp, 60.0f, 260.0f);
  dbp = clampf(dbp, 30.0f, 150.0f);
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
    co *= 1.0f + (0.15f * s_ida + 0.12f * s_b12 + 0.25f * s_hyr) * (1.0f - 0.20f * geri_01) - 0.12f * s_hyp;
    if (s_pe > 0.5f) co *= 1.0f - 0.35f * (s_pe - 0.5f) / 0.5f;
    if (dehyd_01 > 0.0f) co /= (1.0f + 0.20f * (rel_blood_viscosity - 1.0f));
    if (geri_01 > 0.0f && co < co0 * 0.95f) {
      co *= 1.0f - 0.10f * geri_01 * clamp01f((co0 - co) / std::max(1.0f, co0 * 0.45f));
    }
    p.cardiac_output_l_min = clampf(co, 1.2f, 16.0f);
  }
  p.atrial_fibrillation = (s_af > 0.0f);

  // ---- 4. Coronary, peripheral arterial, valve ---------------------------------------------
  if (s_cad > 0.0f) {
    p.coronary_stenosis_pct = 15.0f + 75.0f * s_cad;
    p.coronary_flow_reserve = p.coronary_flow_reserve * (1.0f - 0.78f * s_cad);
  }
  if (afterload_idx > 0.0f || p.lv_wall_scale > 1.001f) {
    p.coronary_flow_reserve = clampf(
        p.coronary_flow_reserve / (1.0f + 0.25f * std::max(0.0f, p.lv_wall_scale - 1.0f) + 0.14f * afterload_idx),
        0.35f, 4.5f);
  }
  if (s_pad > 0.0f) p.ankle_brachial_index = abi0 * (1.0f - 0.62f * s_pad);
  if (s_as > 0.0f) {
    p.aortic_valve_area_cm2 = std::max(0.40f, p.aortic_valve_area_cm2 - (p.aortic_valve_area_cm2 - 0.60f) * s_as);
  }
  {
    const float sv = edv * ef / 100.0f;
    const float flow_ml_s = std::max(40.0f, sv) / 0.33f;
    const float g = flow_ml_s / (44.3f * std::max(0.3f, p.aortic_valve_area_cm2));
    p.aortic_mean_gradient_mmhg = g * g;
  }

  // ---- 5. Lung, PE & Sleep Apnea ------------------------------------------------------------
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
  if (s_pe > 0.0f) {
    pao2 -= 34.0f * safe_pow(s_pe, 1.15f);
    paco2 -= 5.0f * s_pe;  // hyperventilation unless collapsing
    mpap += 6.0f + 32.0f * s_pe;
    p.d_dimer_ug_l += 650.0f + 4200.0f * safe_pow(s_pe, 1.2f);
  }
  if (s_sep > 0.0f) {
    pao2 -= 28.0f * safe_pow(s_sep, 1.2f);  // ARDS-like shunting
    p.d_dimer_ug_l += 1800.0f * s_sep;      // septic coagulopathy / DIC trend
  }
  if (s_osa > 0.0f) {
    p.ahi_events_hr = 1.5f + 66.5f * safe_pow(s_osa, 1.15f);
    p.nadir_spo2_pct = clampf(95.0f - 27.0f * s_osa, 62.0f, 96.0f);
    mpap += 12.0f * s_osa;
    paco2 += 4.5f * s_osa;
  }
  if (s_hfr > 0.0f || s_hfp > 0.0f) {
    pao2 -= 6.0f * std::max(s_hfr, s_hfp);
  }
  if (s_pah > 0.0f) {
    mpap += 14.0f + 48.0f * s_pah;
    pao2 -= 20.0f * s_pah;
    bnp += 140.0f + 920.0f * s_pah * s_pah;
    p.bnp_pg_ml = bnp;
  }
  if (s_cap > 0.0f) {
    pao2 -= 32.0f * safe_pow(s_cap, 1.15f);
    fvc *= 1.0f - 0.24f * s_cap;
  }
  if (s_brx > 0.0f) {
    fev1 *= 1.0f - 0.56f * s_brx;
    fvc *= 1.0f - 0.22f * s_brx;
    pao2 -= 18.0f * s_brx;
  }
  if (s_crs > 0.0f) p.sinus_lund_mackay_score = clampf(2.0f + 22.0f * s_crs, 0.0f, 24.0f);
  if (s_vox > 0.0f) p.vocal_jitter_pct = clampf(0.35f + 4.4f * safe_pow(s_vox, 1.1f), 0.2f, 6.0f);
  mpap += 0.45f * (lap - 8.0f);
  p.fev1_l = std::max(0.2f, fev1);
  p.fvc_l = std::max(0.3f, fvc);
  p.rv_l = std::max(0.3f, rv);
  p.tlc_l = std::max(1.2f, tlc);
  p.pao2_mmhg = clampf(pao2, 30.0f, 105.0f);
  p.paco2_mmhg = clampf(paco2, 22.0f, 90.0f);
  p.fev1_fvc_ratio = clampf(p.fev1_l / p.fvc_l, 0.2f, 1.0f);
  p.fev1_pct_predicted = 100.0f * p.fev1_l / fev10;
  p.lung_hyperinflation_scale = std::cbrt(p.tlc_l / tlc0);
  p.mean_pulmonary_artery_pressure_mmhg = clampf(mpap, 10.0f, 85.0f);

  // ---- 6. Liver / portal / pancreas / GI ----------------------------------------------------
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
    if (hf_c > 0.0f) {
      bili += 0.6f * hf_c;
      alt += 15.0f * hf_c;
      alb -= 3.0f * hf_c;
      portal += 3.0f * hf_c;
    }
  }
  if (s_sep > 0.0f) {
    bili += 2.6f * safe_pow(s_sep, 1.3f);
    plt *= 1.0f - 0.60f * s_sep;
    inr += 0.90f * safe_pow(s_sep, 1.3f);
    alb -= 8.0f * s_sep;
    alt += 65.0f * s_sep;
    ast += 75.0f * s_sep;
  }
  if (s_ibd > 0.0f) {
    p.fecal_calprotectin_ug_g = 28.0f + 1750.0f * safe_pow(s_ibd, 1.15f);
    alb -= 10.0f * s_ibd;
    plt *= 1.0f + 0.35f * s_ibd;  // reactive thrombocytosis in active IBD
  }
  if (s_pan > 0.0f) {
    p.fecal_elastase_ug_g = clampf(480.0f * (1.0f - 0.92f * safe_pow(s_pan, 0.9f)), 20.0f, 500.0f);
    alb -= 5.0f * s_pan;
  }
  if (s_b12 > 0.0f) {
    plt *= 1.0f - 0.28f * s_b12;  // megaloblastic pancytopenia trend
  }
  if (s_gerd > 0.0f) {
    p.les_pressure_mmhg = gi.les_pressure_mmhg * (1.0f - 0.65f * s_gerd);
    p.esophageal_acid_exposure_pct = 1.5f + 22.0f * s_gerd;
  }
  if (s_chl > 0.0f) {
    bili += 0.5f + 4.2f * s_chl;
    alt += 25.0f + 130.0f * s_chl;
    ast += 20.0f + 95.0f * s_chl;
  }
  if (s_cel > 0.0f) {
    p.marsh_villous_grade = (s_cel < 0.34f) ? 1 : (s_cel < 0.67f) ? 2 : 3;
    alb -= 7.0f * s_cel;
  }
  p.alt_u_l = alt;
  p.ast_u_l = ast;
  p.bilirubin_mg_dl = bili;
  p.albumin_g_l = clampf(alb * (1.0f + 0.10f * dehyd_01), 10.0f, 58.0f);
  p.inr = inr;
  p.platelets_g_l = clampf(plt, 15.0f, 750.0f);
  p.hvpg_mmhg = hvpg;
  p.portal_pressure_mmhg = portal;
  p.liver_fat_pct = clampf(fat, 0.5f, 60.0f);
  p.liver_volume_ml = liver;
  p.spleen_volume_ml = spleen;
  p.liver_volume_scale = std::cbrt(std::max(0.2f, liver / liver0));
  p.spleen_volume_scale = std::cbrt(std::max(0.2f, spleen / spleen0));

  // ---- 7. Kidney & CKD-MBD / Bone-Mineral Metabolism ----------------------------------------
  float surv = 1.0f;
  surv *= 1.0f - 0.93f * s_ckd;
  surv *= 1.0f - 0.20f * s_t2 * C(K::Type2Diabetes);
  surv *= 1.0f - 0.14f * s_htn * C(K::ArterialHypertension);
  surv *= 1.0f - 0.10f * s_t2 * s_htn;
  surv *= 1.0f - 0.25f * s_hfr - 0.10f * s_hfp;
  surv *= 1.0f - 0.58f * s_sep;  // septic AKI
  surv *= 1.0f - 0.42f * s_sle;  // lupus nephritis
  surv *= 1.0f - 0.28f * s_stn;  // obstructive uropathy from nephrolithiasis
  surv *= 1.0f - 0.14f * s_bph;  // chronic post-renal BPH retention
  if (s_cir > 0.7f) surv *= 1.0f - 0.55f * (s_cir - 0.7f) / 0.3f;
  surv = clampf(surv, 0.03f, 1.0f);
  const float loss = 1.0f - surv;
  // Cardiorenal-vascular hemodynamic GFR filtration coupling:
  // arterial stiffness / hypertensive barotrauma + hypoperfusion + venous congestion + pre-renal dehydration!
  const float map_cur = dbp + (sbp - dbp) / 3.0f;
  const float pp_cur = sbp - dbp;
  const float co_ratio = p.cardiac_output_l_min / co0;
  const float geri_renal_amp = 1.0f + 0.22f * geri_01;
  const float baro_hit = clamp01f(
      0.09f * clamp01f(pwv_excess / 7.5f) +
      0.08f * clamp01f((pp_cur - 54.0f) / 55.0f) * clamp01f((map_cur - 102.0f) / 45.0f));
  const float low_map_hit = clamp01f((72.0f - map_cur) / 32.0f) * 0.30f;
  const float low_co_hit = clamp01f((0.82f - co_ratio) / 0.45f) * 0.20f;
  const float cong_hit = clamp01f((lap - 18.0f) / 22.0f) * 0.14f;
  const float prerenal_dehyd = 1.0f - 0.24f * dehyd_01 * geri_renal_amp;
  const float hemodyn_gfr = clampf(
      (1.0f - baro_hit * geri_renal_amp) * (1.0f - low_map_hit * geri_renal_amp) *
          (1.0f - low_co_hit * geri_renal_amp) * (1.0f - cong_hit) * prerenal_dehyd,
      0.22f, 1.0f);
  const float eff_filt = clampf(surv * hemodyn_gfr, 0.03f, 1.0f);
  p.serum_creatinine_mg_dl = clampf(scr0 / eff_filt, 0.3f, 15.0f);
  p.functional_nephrons_millions = rn.functional_nephrons_millions * surv;
  p.kidney_length_cm = kidney0 * (1.0f - 0.30f * loss * (1.0f - 0.85f * s_sep));  // acute AKI/dehydration does not shrink kidneys
  p.kidney_length_scale = p.kidney_length_cm / kidney0;
  p.potassium_mmol_l = clampf(4.2f + 1.9f * std::max(0.0f, (1.0f - eff_filt) - 0.6f) / 0.4f + 1.6f * s_add - 0.75f * s_csh, 2.5f, 7.8f);
  p.egfr_ckd_epi_2021 = ckd_epi_2021_egfr(p.serum_creatinine_mg_dl, age, !male);
  if (s_bph > 0.0f) {
    const float pv0 = std::max(18.0f, p.prostate_volume_ml);
    p.prostate_volume_ml = pv0 + 18.0f + 92.0f * s_bph;
    p.ipss_score = clampf(6.0f + 29.0f * s_bph, 0.0f, 35.0f);
    p.bph_prostate_scale = clampf(std::cbrt(p.prostate_volume_ml / pv0), 1.0f, 1.95f);
  }

  // CKD-MBD mineral dysregulation + systemic osteoporosis DEXA T-score / FRAX coupling
  const float mbd_drive = std::max(s_mbd, std::max(0.0f, loss - 0.55f) / 0.45f);
  p.phosphate_mg_dl = clampf(3.4f + 4.2f * s_mbd + 2.2f * std::max(0.0f, loss - 0.65f) / 0.35f, 2.0f, 10.5f);
  p.ionized_ca_mmol_l = clampf(en.ionized_ca_mmol_l - 0.26f * s_mbd - 0.10f * std::max(0.0f, loss - 0.65f) / 0.35f,
                               0.75f, 1.55f);
  p.pth_pg_ml = p.pth_pg_ml * (1.0f + 5.0f * std::max(0.0f, loss - 0.55f) / 0.45f) + 520.0f * safe_pow(s_mbd, 1.15f);
  {
    float t_sc = p.dexa_t_score;
    if (s_ost > 0.0f) t_sc -= 1.5f + 2.6f * s_ost;
    t_sc -= 1.35f * s_mbd + 0.65f * s_ra + 0.55f * s_hyr + 0.45f * s_ibd + 0.35f * s_copd +
            1.15f * s_csh + 0.60f * s_cel + 0.45f * s_sle;
    p.dexa_t_score = clampf(t_sc, -5.2f, 1.0f);
    const float t_def = std::max(0.0f, -p.dexa_t_score - 1.0f);
    p.frax_10y_pct = clampf(p.frax_10y_pct * (1.0f + 1.45f * t_def + 0.55f * s_ra + 0.35f * s_mbd), 1.5f, 65.0f);
    (void)mbd_drive;
  }

  // ---- 8. Thyroid, hematology (anemia subtypes) & inflammation ------------------------------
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
    float hbv = hb0 - 6.0f * s_ida - 5.6f * s_b12 - 2.6f * s_ibd - 2.0f * s_ra - 2.4f * s_cel - 2.8f * s_sle -
                4.5f * std::max(0.0f, loss - 0.6f) / 0.4f + 1.5f * s_osa;
    // Dehydration plasma contraction raises measured Hb/hematocrit (hemoconcentration; 0% when euhydrated!)
    hbv *= (1.0f + 0.11f * dehyd_01);
    p.hemoglobin_g_dl = clampf(hbv, 4.5f, 20.5f);
    p.mcv_fl = clampf(89.0f - 25.0f * s_ida + 34.0f * s_b12 - 4.0f * s_ibd - 10.0f * s_cel, 58.0f, 132.0f);
    p.ferritin_ug_l = clampf(p.ferritin_ug_l * (1.0f - 0.95f * s_ida) * (1.0f - 0.45f * s_ibd) * (1.0f - 0.65f * s_cel) +
                                 180.0f * s_sep + 90.0f * s_ra + 110.0f * s_sle,
                             3.0f, 1200.0f);
    p.vitamin_b12_pg_ml = clampf(480.0f * (1.0f - 0.82f * s_b12) * (1.0f - 0.25f * s_ibd) * (1.0f - 0.35f * s_cel), 60.0f, 900.0f);
    if (s_sle > 0.0f) p.platelets_g_l = clampf(p.platelets_g_l * (1.0f - 0.45f * s_sle), 15.0f, 750.0f);
  }
  if (dehyd_01 > 0.0f) {
    p.serum_sodium_mmol_l = clampf(p.serum_sodium_mmol_l + 8.0f * dehyd_01, 118.0f, 160.0f);
  }

  // Systemic O2 delivery (DO2) & anemia/hypoxia -> compensatory chronotropy, anaerobic lactate & perfusion coupling
  const float sao2_01 = clampf(1.0f / (1.0f + std::pow(27.0f / std::max(18.0f, p.pao2_mmhg), 2.7f)), 0.45f, 0.995f);
  const float sao2_0  = clampf(1.0f / (1.0f + std::pow(27.0f / std::max(18.0f, rs.pao2_arterial_mmhg), 2.7f)), 0.45f, 0.995f);
  {
    const float uncomp_anemia = clamp01f((hb0 - p.hemoglobin_g_dl - 6.0f * s_ida - 5.6f * s_b12 - 0.8f) / 6.0f);
    const float hypox_drive = clamp01f((0.93f - sao2_01) / 0.23f);
    const float hr_comp_add = (14.0f * uncomp_anemia + 16.0f * hypox_drive) * chrono_gain;
    if (hr_comp_add > 1e-4f) {
      p.heart_rate_bpm = clampf(p.heart_rate_bpm + hr_comp_add, 35.0f, max_hr_age);
      p.cardiac_output_l_min = clampf(
          p.cardiac_output_l_min * (1.0f + (0.10f * uncomp_anemia + 0.08f * hypox_drive) * (1.0f - 0.25f * geri_01)),
          1.2f, 16.0f);
    }
  }
  const float do2_cur = p.cardiac_output_l_min * (13.4f * p.hemoglobin_g_dl * sao2_01 + 0.03f * p.pao2_mmhg);
  const float do2_ref = std::max(200.0f, co0 * (13.4f * hb0 * sao2_0 + 0.03f * rs.pao2_arterial_mmhg));
  const float do2_deficit_01 = clamp01f((0.92f - do2_cur / do2_ref) / 0.55f);

  // Systemic inflammation, adrenal/electrolyte, urate, sensory & dermatologic biomarkers
  p.crp_mg_l = 1.2f + 240.0f * safe_pow(s_sep, 1.15f) + 75.0f * s_ra + 68.0f * s_ibd + 22.0f * s_pe +
               135.0f * s_cap + 65.0f * s_chl + 85.0f * s_gou + 42.0f * s_sle + 26.0f * s_pso + 24.0f * s_brx;
  p.esr_mm_hr = clampf(p.esr_mm_hr + 82.0f * s_ra + 48.0f * s_ibd + 55.0f * s_sep + 68.0f * s_sle + 40.0f * s_cap + 35.0f * s_gou, 2.0f, 130.0f);
  p.lactate_mmol_l = 1.0f + 7.5f * safe_pow(s_sep, 1.3f) + 1.8f * std::max(0.0f, s_pe - 0.65f) / 0.35f +
                     2.4f * s_ami + 2.2f * safe_pow(do2_deficit_01, 1.35f);
  p.procalcitonin_ng_ml = 0.05f + 44.0f * safe_pow(s_sep, 1.6f) + 8.5f * safe_pow(s_cap, 1.4f);
  if (s_csh > 0.0f) p.morning_cortisol_ug_dl = 13.5f + 12.0f + 24.0f * s_csh;
  if (s_add > 0.0f) {
    p.morning_cortisol_ug_dl = clampf(p.morning_cortisol_ug_dl * (1.0f - 0.88f * s_add), 1.0f, 55.0f);
    p.serum_sodium_mmol_l = clampf(p.serum_sodium_mmol_l - 15.0f * s_add, 118.0f, 152.0f);
  }
  if (s_cir > 0.6f) p.serum_sodium_mmol_l = clampf(p.serum_sodium_mmol_l - 10.0f * (s_cir - 0.6f) / 0.4f, 118.0f, 152.0f);
  if (s_gou > 0.0f) p.serum_uric_acid_mg_dl += 2.2f + 5.2f * s_gou;
  p.serum_uric_acid_mg_dl += 1.6f * std::max(0.0f, loss - 0.5f) / 0.5f;
  if (s_glc > 0.0f) {
    p.iop_mmhg = clampf(p.iop_mmhg + 6.5f + 22.0f * s_glc, 10.0f, 50.0f);
    p.optic_cup_disc_ratio = clampf(0.30f + 0.64f * safe_pow(s_glc, 0.9f), 0.25f, 0.96f);
  }
  if (s_dry > 0.0f) p.tear_osmolarity_mosm_l = clampf(p.tear_osmolarity_mosm_l + 18.0f + 48.0f * s_dry, 285.0f, 380.0f);
  if (s_prs > 0.0f) p.hf_hearing_loss_db = clampf(p.hf_hearing_loss_db + 18.0f + 52.0f * s_prs, 6.0f, 95.0f);
  if (s_sle > 0.0f) p.sle_malar_erythema_01 = clamp01f(0.25f + 0.75f * s_sle);
  if (s_pso > 0.0f) p.pasi_score = clampf(4.0f + 46.0f * safe_pow(s_pso, 1.15f), 0.0f, 56.0f);
  if (s_ms > 0.0f) p.edss_score = clampf(1.5f + 7.5f * s_ms, 0.0f, 9.5f);
  if (s_mig > 0.0f) p.cerebral_perfusion_pct = std::min(p.cerebral_perfusion_pct, clampf(100.0f - 14.0f * s_mig, 78.0f, 100.0f));

  // ---- 9. Neurology & Rheumatology ----------------------------------------------------------
  if (s_str > 0.0f) {
    p.nihss_score = clampf(2.0f + 34.0f * safe_pow(s_str, 1.15f), 0.0f, 42.0f);
    p.cerebral_perfusion_pct = clampf(100.0f - 38.0f * s_str, 45.0f, 100.0f);
  }
  if (s_pk > 0.0f) {
    p.updrs_motor_score = clampf(12.0f + 86.0f * s_pk, 0.0f, 132.0f);
    p.striatal_dopamine_pct = clampf(100.0f - 88.0f * safe_pow(s_pk, 0.85f), 8.0f, 100.0f);
    p.hoehn_yahr_stage = (s_pk < 0.22f) ? 1 : (s_pk < 0.44f) ? 2 : (s_pk < 0.66f) ? 3 : (s_pk < 0.86f) ? 4 : 5;
  }
  if (s_alz > 0.0f) {
    p.mmse_score = clampf(28.0f - 24.0f * safe_pow(s_alz, 1.05f), 0.0f, 30.0f);
    p.cdr_stage = (s_alz < 0.35f) ? 1 : (s_alz < 0.72f) ? 2 : 3;
    p.hippocampal_volume_scale = clampf(1.0f - 0.28f * s_alz, 0.68f, 1.0f);
  }
  if (do2_deficit_01 > 0.0f) {
    p.cerebral_perfusion_pct = clampf(p.cerebral_perfusion_pct - 12.0f * do2_deficit_01, 42.0f, 100.0f);
  }
  if (s_ra > 0.0f) {
    p.das28_score = clampf(2.4f + 5.4f * s_ra, 1.6f, 8.5f);
  }

  // ---- 10. Derived Clinical Staging ---------------------------------------------------------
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

  // Sepsis-3 SOFA (6 organ subscores: Resp, Coag, Liver, Cardio MAP, CNS, Renal) + qSOFA
  {
    int sofa = 0;
    const float pf_ratio = p.pao2_mmhg / 0.21f;  // room air PaO2/FiO2
    sofa += (pf_ratio < 100.0f) ? 4 : (pf_ratio < 200.0f) ? 3 : (pf_ratio < 300.0f) ? 2 : (pf_ratio < 400.0f) ? 1 : 0;
    sofa += (p.platelets_g_l < 20.0f) ? 4 : (p.platelets_g_l < 50.0f) ? 3 : (p.platelets_g_l < 100.0f) ? 2 : (p.platelets_g_l < 150.0f) ? 1 : 0;
    sofa += (p.bilirubin_mg_dl >= 12.0f) ? 4 : (p.bilirubin_mg_dl >= 6.0f) ? 3 : (p.bilirubin_mg_dl >= 2.0f) ? 2 : (p.bilirubin_mg_dl >= 1.2f) ? 1 : 0;
    const float map = dbp + (sbp - dbp) / 3.0f;
    sofa += (map < 55.0f || s_sep > 0.80f) ? 4 : (map < 65.0f || s_sep > 0.60f) ? 3 : (map < 70.0f) ? 1 : 0;
    sofa += (s_sep > 0.75f || s_str > 0.75f) ? 3 : (s_sep > 0.45f || s_str > 0.45f) ? 2 : (s_sep > 0.20f || s_str > 0.20f) ? 1 : 0;
    sofa += (p.serum_creatinine_mg_dl >= 5.0f) ? 4 : (p.serum_creatinine_mg_dl >= 3.5f) ? 3 : (p.serum_creatinine_mg_dl >= 2.0f) ? 2 : (p.serum_creatinine_mg_dl >= 1.2f) ? 1 : 0;
    p.sofa_score = sofa;

    int qsofa = 0;
    if (sbp <= 100.0f) ++qsofa;
    if (s_sep >= 0.35f || s_pe >= 0.45f || p.pao2_mmhg < 75.0f) ++qsofa;  // tachypnea proxy >=22/min
    if (s_sep >= 0.40f || s_str >= 0.35f) ++qsofa;                         // altered mentation
    p.qsofa_score = qsofa;
  }

  // OSA grade (AASM) & WHO bone mineral density grade & anemia morphology
  p.osa_grade = (p.ahi_events_hr < 5.0f) ? 0 : (p.ahi_events_hr < 15.0f) ? 1 : (p.ahi_events_hr < 30.0f) ? 2 : 3;
  p.bone_density_grade = (p.dexa_t_score > -1.0f) ? 0 : (p.dexa_t_score > -2.5f) ? 1 : 2;
  {
    const float hb_cut = male ? 13.0f : 12.0f;
    if (p.hemoglobin_g_dl >= hb_cut) p.anemia_class = "none";
    else if (p.mcv_fl < 80.0f) p.anemia_class = "microcytic";
    else if (p.mcv_fl > 100.0f) p.anemia_class = "macrocytic";
    else p.anemia_class = "normocytic";
  }

  {
    int cv = 0;
    if (s_hf >= 0.20f || (s_hf > 0.0f && ef < 40.0f)) cv += 1;
    if (s_htn >= 0.20f || p.bp_stage >= 3) cv += 1;
    if (age >= 75.0f) cv += 2;
    else if (age >= 65.0f) cv += 1;
    if (p.diabetes_class == 2) cv += 1;
    if (s_str > 0.0f) cv += 2;  // Prior stroke / TIA adds 2 points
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

  // ---- 11. Stage 4.31 Mechanistic Living-Body Clinical Visual Phenotypes --------------------
  {
    auto& vis = p.visual;
    vis.sle_malar_rash_01 = clamp01f(std::max(p.sle_malar_erythema_01, s_sle * 0.95f));
    vis.psoriasis_plaque_01 = clamp01f(std::max(p.pasi_score / 40.0f, s_pso * 0.95f));
    // Bilirubin > 1.8 mg/dL drives scleral icterus first, rising to vivid cutaneous jaundice above 4.5 mg/dL
    vis.jaundice_icterus_01 = clamp01f((p.bilirubin_mg_dl - 1.6f) / 6.4f);
    // Central/acral cyanosis from arterial hypoxemia (PaO2/SpO2) & capillary deoxyhemoglobin concentration,
    // modulated by hemoglobin availability so severe anemia shifts skin sign toward pallor!
    const float cy_pao2 = clamp01f((78.0f - p.pao2_mmhg) / 28.0f);
    const float cy_spo2 = clamp01f((91.0f - p.nadir_spo2_pct) / 16.0f);
    const float cap_hypoperf_01 = clamp01f(
        0.50f * clamp01f((0.80f - p.cardiac_output_l_min / co0) / 0.42f) +
        0.45f * clamp01f((90.0f - p.systolic_bp_mmhg) / 30.0f) +
        0.28f * dehyd_01 + 0.20f * s_pad);
    const float deoxy_cap = p.hemoglobin_g_dl * (1.0f - sao2_01) +
                            1.8f * cap_hypoperf_01 * clamp01f(p.hemoglobin_g_dl / 13.0f);
    const float cy_deoxy = clamp01f((deoxy_cap - 1.4f) / 3.8f);
    const float hb_cy_scale = clampf(p.hemoglobin_g_dl / 9.0f, 0.55f, 1.0f);
    vis.cyanosis_01 = clamp01f(std::max({cy_pao2 * hb_cy_scale, cy_spo2 * 0.72f * hb_cy_scale,
                                         cy_deoxy * 0.85f, s_ipf * 0.55f, s_copd * 0.45f, s_pah * 0.62f, s_pe * 0.50f}));
    // Cutaneous & mucosal pallor from reduced hemoglobin AND cutaneous capillary hypoperfusion/vasoconstriction!
    const float hb_norm = male ? 13.8f : 12.6f;
    const float hb_pallor = clamp01f((hb_norm - p.hemoglobin_g_dl) / 5.5f);
    vis.pallor_anemia_01 = clamp01f(std::max(hb_pallor, hb_pallor * 0.78f + 0.52f * cap_hypoperf_01));
    // Graves' ophthalmopathy (proptosis + Dalrymple upper-lid retraction) driven by hyperthyroidism
    vis.graves_exophthalmos_01 = clamp01f(s_hyr * 0.95f);
    // Cushing's syndrome moon facies, plethora, dorsocervical buffalo hump & violaceous striae
    vis.cushing_habitus_01 = clamp01f(std::max(s_csh * 0.95f, clamp01f((p.morning_cortisol_ug_dl - 24.0f) / 22.0f)));
    // Addison's disease ACTH/MSH diffuse bronze hyperpigmentation
    vis.addison_hyperpigment_01 = clamp01f(s_add * 0.95f);
    // Parkinson's disease hypomimia (masked facies) & stooped camptocormia
    vis.parkinson_facies_01 = clamp01f(std::max(s_pk * 0.95f, static_cast<float>(p.hoehn_yahr_stage) / 4.5f));
    // Hippocratic digital clubbing (chronic pulmonary fibrosis, bronchiectasis, COPD, PAH, IBD, cirrhosis)
    vis.digital_clubbing_01 = clamp01f(std::max({
        s_ipf * 0.95f, s_brx * 0.90f, s_pah * 0.75f, s_copd * 0.65f, s_ibd * 0.55f, s_cir * 0.55f}));
    // Bilateral lower-limb pitting edema & venous stasis (HF, CKD, cirrhosis, DVT/PE)
    vis.lower_limb_edema_01 = clamp01f(std::max({
        s_hfr * 0.92f, s_hfp * 0.78f, s_ckd * 0.80f, s_cir * 0.72f, s_pe * 0.70f, p.ascites_grade * 0.30f}));
  }

  return p;
}

bool parse_systemic_disease_kind(std::string_view token, SystemicDiseaseKind& out) noexcept {
  std::string s;
  s.reserve(token.size());
  for (char c : token) {
    if (c >= 'A' && c <= 'Z') s.push_back(static_cast<char>(c - 'A' + 'a'));
    else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') s.push_back(c);
  }
  using K = SystemicDiseaseKind;
  if (s == "t2d" || s == "diabetes" || s == "type2diabetes") { out = K::Type2Diabetes; return true; }
  if (s == "htn" || s == "hypertension") { out = K::ArterialHypertension; return true; }
  if (s == "hf" || s == "hfref" || s == "heart_failure") { out = K::HeartFailureReducedEF; return true; }
  if (s == "hfpef") { out = K::HeartFailurePreservedEF; return true; }
  if (s == "ckd" || s == "kidney") { out = K::ChronicKidneyDisease; return true; }
  if (s == "copd" || s == "emphysema") { out = K::Copd; return true; }
  if (s == "asthma") { out = K::Asthma; return true; }
  if (s == "ipf" || s == "fibrosis" || s == "pulmonary_fibrosis") { out = K::PulmonaryFibrosisIpf; return true; }
  if (s == "cirrhosis" || s == "jaundice" || s == "liver_cirrhosis") { out = K::LiverCirrhosis; return true; }
  if (s == "masld" || s == "nafld") { out = K::Masld; return true; }
  if (s == "hypothyroidism" || s == "hypothyroid") { out = K::Hypothyroidism; return true; }
  if (s == "graves" || s == "hyperthyroidism" || s == "hyperthyroid") { out = K::Hyperthyroidism; return true; }
  if (s == "anemia" || s == "ida" || s == "iron_anemia") { out = K::IronDeficiencyAnemia; return true; }
  if (s == "afib" || s == "atrial_fibrillation") { out = K::AtrialFibrillation; return true; }
  if (s == "cad" || s == "coronary") { out = K::CoronaryArteryDisease; return true; }
  if (s == "pad") { out = K::PeripheralArteryDisease; return true; }
  if (s == "aortic_stenosis" || s == "as") { out = K::AorticStenosis; return true; }
  if (s == "gerd") { out = K::Gerd; return true; }
  if (s == "stroke" || s == "tia") { out = K::IschemicStrokeTia; return true; }
  if (s == "pe" || s == "dvt") { out = K::PulmonaryEmbolismDvt; return true; }
  if (s == "ibd" || s == "crohns") { out = K::InflammatoryBowelDisease; return true; }
  if (s == "pancreatitis") { out = K::ChronicPancreatitis; return true; }
  if (s == "sepsis") { out = K::SystemicSepsis; return true; }
  if (s == "b12" || s == "b12_anemia") { out = K::VitaminB12FolateAnemia; return true; }
  if (s == "ckd_mbd") { out = K::ChronicKidneyDiseaseMbd; return true; }
  if (s == "osteoporosis") { out = K::OsteoporosisSystemic; return true; }
  if (s == "parkinson" || s == "parkinsons") { out = K::ParkinsonsDisease; return true; }
  if (s == "alzheimer" || s == "alzheimers" || s == "dementia") { out = K::AlzheimersDementia; return true; }
  if (s == "ra" || s == "rheumatoid") { out = K::RheumatoidArthritis; return true; }
  if (s == "osa" || s == "sleep_apnea") { out = K::ObstructiveSleepApnea; return true; }
  if (s == "hcm") { out = K::HypertrophicCardiomyopathy; return true; }
  if (s == "mr" || s == "mitral_regurgitation") { out = K::MitralRegurgitation; return true; }
  if (s == "pah") { out = K::PulmonaryArterialHypertension; return true; }
  if (s == "taa" || s == "aneurysm") { out = K::ThoracicAorticAneurysm; return true; }
  if (s == "ami" || s == "mi" || s == "infarction") { out = K::AcuteMyocardialInfarction; return true; }
  if (s == "pneumonia" || s == "cap") { out = K::CommunityAcquiredPneumonia; return true; }
  if (s == "bronchiectasis") { out = K::Bronchiectasis; return true; }
  if (s == "sinusitis" || s == "rhinosinusitis") { out = K::ChronicRhinosinusitis; return true; }
  if (s == "laryngitis" || s == "nodules") { out = K::VocalFoldNodulesLaryngitis; return true; }
  if (s == "glaucoma" || s == "poag") { out = K::PrimaryOpenAngleGlaucoma; return true; }
  if (s == "dryeye" || s == "sjogren") { out = K::DryEyeSyndromeSjogren; return true; }
  if (s == "presbycusis") { out = K::SensorineuralPresbycusis; return true; }
  if (s == "cholecystitis" || s == "gallstones") { out = K::CholelithiasisCholecystitis; return true; }
  if (s == "celiac") { out = K::CeliacDisease; return true; }
  if (s == "nephrolithiasis" || s == "kidney_stone") { out = K::Nephrolithiasis; return true; }
  if (s == "bph") { out = K::BenignProstaticHyperplasia; return true; }
  if (s == "t1d" || s == "type1diabetes") { out = K::Type1Diabetes; return true; }
  if (s == "cushing" || s == "cushings") { out = K::CushingsSyndrome; return true; }
  if (s == "addison" || s == "addisons") { out = K::AddisonsDisease; return true; }
  if (s == "pcos") { out = K::PolycysticOvarySyndrome; return true; }
  if (s == "sle" || s == "lupus") { out = K::SystemicLupusErythematosus; return true; }
  if (s == "gout") { out = K::GoutHyperuricemia; return true; }
  if (s == "ms" || s == "multiple_sclerosis") { out = K::MultipleSclerosis; return true; }
  if (s == "migraine") { out = K::MigraineWithAura; return true; }
  if (s == "psoriasis") { out = K::PsoriasisVulgaris; return true; }
  return false;
}

}  // namespace bs::physiology
