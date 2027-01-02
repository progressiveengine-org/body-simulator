// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/menstrual_cycle_engine.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bs::physiology {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr double kSecondsPerDayD = 86400.0;
constexpr double kSecondsPerHourD = 3600.0;
constexpr double kMlToM3D = 1.0e-6;

// Hannah baseline 5-day menstrual fluid shedding profile (sum == 52.0 mL):
// Day 1: 10 mL, Day 2 (peak): 20 mL, Day 3: 13 mL, Day 4: 6 mL, Day 5 (spotting): 3 mL.
constexpr std::array<double, 5> kBaseDailyLossMl{10.0, 20.0, 13.0, 6.0, 3.0};
constexpr double kBaseTotalLossMl = 52.0;

// C0 continuous knot densities (mL per normalized bin) paired with exact-integral quadratic bubbles.
constexpr std::array<double, 6> kBaseKnotRates{4.5, 16.0, 18.0, 9.0, 4.0, 0.0};

// Species ID offset matching `bs::physics::kBioFluidCatalogSpeciesBase` (100u).
constexpr uint32_t kCatalogSpeciesOffset = 100u;

[[nodiscard]] inline float finite_or(float v, float fallback) noexcept { return std::isfinite(v) ? v : fallback; }
[[nodiscard]] inline double finite_or_d(double v, double fallback) noexcept { return std::isfinite(v) ? v : fallback; }
[[nodiscard]] inline float clampf(float v, float lo, float hi) noexcept { return std::clamp(finite_or(v, lo), lo, hi); }
[[nodiscard]] inline float clamp01(float v) noexcept { return clampf(v, 0.0f, 1.0f); }
[[nodiscard]] inline double clampd(double v, double lo, double hi) noexcept { return std::clamp(finite_or_d(v, lo), lo, hi); }
[[nodiscard]] inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
[[nodiscard]] inline float sqf(float x) noexcept { return x * x; }

[[nodiscard]] inline std::array<float, 3> lerp_rgb(
    const std::array<float, 3>& a, const std::array<float, 3>& b, float t) noexcept {
  const float u = clamp01(t);
  return {lerpf(a[0], b[0], u), lerpf(a[1], b[1], u), lerpf(a[2], b[2], u)};
}

[[nodiscard]] inline float smoothstep01(float edge0, float edge1, float x) noexcept {
  if (edge1 <= edge0) return (x >= edge1) ? 1.0f : 0.0f;
  const float t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3.0f - 2.0f * t);
}

[[nodiscard]] inline double wrap_cycle_elapsed_days(double elapsed_days, double cycle_len) noexcept {
  const double len = std::max(21.0, cycle_len);
  double r = std::fmod(finite_or_d(elapsed_days, 0.0), len);
  if (r < 0.0) r += len;
  return (r >= len) ? 0.0 : r;
}

[[nodiscard]] inline float circular_day_diff(float a, float b, float period) noexcept {
  const float p = std::max(1.0f, period);
  float d = std::fmod(a - b + 1.5f * p, p) - 0.5f * p;
  if (d < -0.5f * p) d += p;
  if (d > 0.5f * p) d -= p;
  return d;
}

[[nodiscard]] inline float gauss_cyclic_28(float d28, float center, float sigma) noexcept {
  const float x = circular_day_diff(d28, center, 28.0f) / std::max(0.05f, sigma);
  return std::exp(-0.5f * x * x);
}

struct SanitizedCycleParams {
  float age_years = 23.0f, cycle_len_days = 28.0f, ovulation_day = 14.0f, menses_days = 5.0f;
  float baseline_loss_ml = 52.0f, cramp_sens = 0.45f, stress = 0.12f, hydration = 0.65f;
  float meno_age = 53.0f, peri_start = 45.0f, peri_span = 8.0f;
};

[[nodiscard]] SanitizedCycleParams sanitize_params(const BodyGenome& genome, const MenstrualCycleConfig& cfg) noexcept {
  SanitizedCycleParams p{};
  p.age_years = clampf(static_cast<float>(genome.age_years),
                       static_cast<float>(bs::kMinAdultAgeYears), static_cast<float>(bs::kMaxAdultAgeYears));
  p.cycle_len_days = clampf(cfg.cycle_length_days, 21.0f, 35.0f);
  // Luteal phase is conserved clinically at ~14.0 days; follicular phase scales across 21..35-day cycles.
  p.ovulation_day = p.cycle_len_days - 14.0f;
  p.menses_days = clampf(cfg.menses_duration_days, 3.0f, std::min(7.0f, std::max(3.0f, p.ovulation_day - 1.5f)));
  p.baseline_loss_ml = clampf(cfg.baseline_cycle_loss_ml, 15.0f, 120.0f);
  p.cramp_sens = clamp01(cfg.cramp_sensitivity_01);
  p.stress = clamp01(cfg.stress_cortisol_01);
  const float g_hyd = clampf(static_cast<float>(genome.metabolic.hydration_fraction) * 0.65f, 0.0f, 1.0f);
  p.hydration = clamp01(std::isfinite(cfg.hydration_01) ? cfg.hydration_01 : g_hyd);
  p.meno_age = clampf(cfg.menopause_age_years, 45.0f, 60.0f);
  p.peri_span = clampf(cfg.perimenopause_span_years, 3.0f, 12.0f);
  p.peri_start = std::max(38.0f, p.meno_age - p.peri_span);
  return p;
}

/// Evaluates C0 piecewise-quadratic shedding rate per unit bin u in [0, 5].
[[nodiscard]] double eval_base_bin_rate(int k, double t) noexcept {
  const double tc = clampd(t, 0.0, 1.0);
  const double y0 = kBaseKnotRates[static_cast<size_t>(k)], y1 = kBaseKnotRates[static_cast<size_t>(k + 1)];
  const double b = kBaseDailyLossMl[static_cast<size_t>(k)] - 0.5 * (y0 + y1);
  return std::max(0.0, (1.0 - tc) * y0 + tc * y1 + 6.0 * b * tc * (1.0 - tc));
}

/// Exact analytical antiderivative of `eval_base_bin_rate(k, tau)` on [0, t].
[[nodiscard]] double eval_base_bin_integral(int k, double t) noexcept {
  const double tc = clampd(t, 0.0, 1.0);
  const double y0 = kBaseKnotRates[static_cast<size_t>(k)], y1 = kBaseKnotRates[static_cast<size_t>(k + 1)];
  const double b = kBaseDailyLossMl[static_cast<size_t>(k)] - 0.5 * (y0 + y1);
  return y0 * tc + 0.5 * (y1 - y0) * tc * tc + b * (3.0 * tc * tc - 2.0 * tc * tc * tc);
}

[[nodiscard]] double eval_instantaneous_shed_rate_ml_day(
    double day, double menses_days, double target_loss_ml) noexcept {
  if (target_loss_ml <= 0.0 || menses_days <= 0.0) return 0.0;
  const double x = day - 1.0;
  if (x < 0.0 || x >= menses_days) return 0.0;
  const double u = (x / menses_days) * 5.0;
  const int k = std::clamp(static_cast<int>(std::floor(u)), 0, 4);
  const double t = clampd(u - static_cast<double>(k), 0.0, 1.0);
  return (target_loss_ml / kBaseTotalLossMl) * (5.0 / menses_days) * eval_base_bin_rate(k, t);
}

[[nodiscard]] double eval_cumulative_shed_fraction_01(double day, double menses_days) noexcept {
  if (menses_days <= 0.0) return 1.0;
  const double x = day - 1.0;
  if (x <= 0.0) return 0.0;
  if (x >= menses_days) return 1.0;
  const double u = (x / menses_days) * 5.0;
  const int k = std::clamp(static_cast<int>(std::floor(u)), 0, 4);
  double sum = eval_base_bin_integral(k, clampd(u - static_cast<double>(k), 0.0, 1.0));
  for (int i = 0; i < k; ++i) sum += kBaseDailyLossMl[static_cast<size_t>(i)];
  return clampd(sum / kBaseTotalLossMl, 0.0, 1.0);
}

/// Exact analytical integration of endometrial shedding across `[e0_days, e1_days]` with zero drift.
[[nodiscard]] double integrate_shed_ml_exact(
    double e0_days, double e1_days, double cycle_len_days, double menses_days,
    double target_loss_ml, std::array<double, 5>* daily_bins_out = nullptr) noexcept {
  if (target_loss_ml <= 0.0 || e1_days <= e0_days || cycle_len_days <= 0.0 || menses_days <= 0.0) return 0.0;
  const double scale = target_loss_ml / kBaseTotalLossMl;
  const double bin_w = menses_days / 5.0;
  double total_ml = 0.0;
  double cur = e0_days;
  while (cur < e1_days - 1.0e-15) {
    const double cyc_start = std::floor(cur / cycle_len_days) * cycle_len_days;
    const double seg_end = std::min(e1_days, cyc_start + cycle_len_days);
    const double a = cur - cyc_start, b = seg_end - cyc_start;
    if (a < menses_days && b > 0.0) {
      const double lo = std::max(0.0, a), hi = std::min(menses_days, b);
      for (int k = 0; k < 5; ++k) {
        const double bk0 = static_cast<double>(k) * bin_w, bk1 = static_cast<double>(k + 1) * bin_w;
        const double ov0 = std::max(lo, bk0), ov1 = std::min(hi, bk1);
        if (ov1 > ov0) {
          const double t0 = clampd((ov0 - bk0) / bin_w, 0.0, 1.0);
          const double t1 = clampd((ov1 - bk0) / bin_w, 0.0, 1.0);
          const double dm = scale * (eval_base_bin_integral(k, t1) - eval_base_bin_integral(k, t0));
          if (dm > 0.0) {
            total_ml += dm;
            if (daily_bins_out != nullptr) (*daily_bins_out)[static_cast<size_t>(k)] += dm;
          }
        }
      }
    }
    cur = seg_end;
  }
  return total_ml;
}

[[nodiscard]] float map_to_canonical_28_day(float day, float cycle_len, float ovulation_day) noexcept {
  if (std::abs(cycle_len - 28.0f) < 1.0e-4f) return day;
  if (day <= ovulation_day) return 1.0f + (day - 1.0f) * (13.0f / std::max(1.0f, ovulation_day - 1.0f));
  return 14.0f + (day - ovulation_day);
}

[[nodiscard]] float baseline_day_oxidation(float day, float menses_days) noexcept {
  if (day < 1.0f || day >= 1.0f + menses_days) return 0.55f;
  const float u = clamp01((day - 1.0f) / std::max(1.0f, menses_days));
  if (u < 0.25f) return lerpf(0.24f, 0.05f, smoothstep01(0.0f, 0.25f, u));
  if (u < 0.48f) return lerpf(0.05f, 0.12f, smoothstep01(0.25f, 0.48f, u));
  return lerpf(0.12f, 0.64f, smoothstep01(0.48f, 1.0f, u));
}

[[nodiscard]] float default_product_capacity_ml(SanitaryProductKind kind) noexcept {
  switch (kind) {
    case SanitaryProductKind::None: return 0.0f;
    case SanitaryProductKind::SanitaryPad: return 18.0f;   // 12..25 mL
    case SanitaryProductKind::Tampon: return 12.0f;        // 9..15 mL
    case SanitaryProductKind::MenstrualCup: return 28.0f;  // 25..30 mL
  }
  return 0.0f;
}

[[nodiscard]] float clamp_product_capacity_ml(SanitaryProductKind kind, float requested) noexcept {
  const float val = (std::isfinite(requested) && requested > 0.0f) ? requested : default_product_capacity_ml(kind);
  switch (kind) {
    case SanitaryProductKind::None: return 0.0f;
    case SanitaryProductKind::SanitaryPad: return clampf(val, 12.0f, 25.0f);
    case SanitaryProductKind::Tampon: return clampf(val, 9.0f, 15.0f);
    case SanitaryProductKind::MenstrualCup: return clampf(val, 25.0f, 30.0f);
  }
  return 0.0f;
}

}  // namespace

// ============================================================================
// 1. Enum Name Helpers
// ============================================================================

std::string_view menstrual_status_name(MenstrualCycleStatus status) noexcept {
  switch (status) {
    case MenstrualCycleStatus::InactiveMale: return "inactive_male";
    case MenstrualCycleStatus::ReproductiveActive: return "reproductive_active";
    case MenstrualCycleStatus::Perimenopausal: return "perimenopausal";
    case MenstrualCycleStatus::Postmenopausal: return "postmenopausal";
    case MenstrualCycleStatus::PregnancyAmenorrhea: return "pregnancy_amenorrhea";
  }
  return "inactive_male";
}

std::string_view menstrual_phase_name(MenstrualCyclePhase phase) noexcept {
  switch (phase) {
    case MenstrualCyclePhase::Inactive: return "inactive";
    case MenstrualCyclePhase::Menstrual: return "menstrual";
    case MenstrualCyclePhase::Follicular: return "follicular";
    case MenstrualCyclePhase::Ovulatory: return "ovulatory";
    case MenstrualCyclePhase::Luteal: return "luteal";
  }
  return "inactive";
}

std::string_view menstrual_posture_name(MenstrualPosture posture) noexcept {
  switch (posture) {
    case MenstrualPosture::Standing: return "standing";
    case MenstrualPosture::Seated: return "seated";
    case MenstrualPosture::SupineSleeping: return "supine_sleeping";
    case MenstrualPosture::Squatting: return "squatting";
    case MenstrualPosture::InvertedSplit: return "inverted_split";
  }
  return "standing";
}

std::string_view sanitary_product_name(SanitaryProductKind kind) noexcept {
  switch (kind) {
    case SanitaryProductKind::None: return "none";
    case SanitaryProductKind::SanitaryPad: return "sanitary_pad";
    case SanitaryProductKind::Tampon: return "tampon";
    case SanitaryProductKind::MenstrualCup: return "menstrual_cup";
  }
  return "none";
}

std::string_view menstrual_hygiene_intent_name(MenstrualHygieneActionIntent intent) noexcept {
  switch (intent) {
    case MenstrualHygieneActionIntent::None: return "none";
    case MenstrualHygieneActionIntent::CheckProtection: return "check_protection";
    case MenstrualHygieneActionIntent::ChangePadOrTampon: return "change_pad_or_tampon";
    case MenstrualHygieneActionIntent::EmptyAndRinseCup: return "empty_and_rinse_cup";
    case MenstrualHygieneActionIntent::WashPerinealArea: return "wash_perineal_area";
    case MenstrualHygieneActionIntent::ChangeSoiledUnderwear: return "change_soiled_underwear";
    case MenstrualHygieneActionIntent::TakeRestForCramps: return "take_rest_for_cramps";
  }
  return "none";
}

// ============================================================================
// 2. Stateless HPO-Axis, Endometrial, Oxidation & Edition-Guarded Evaluators
// ============================================================================

float evaluate_menstrual_oxidation_from_hours(float exposure_hours, float baseline_day_oxidation_01) noexcept {
  const float h = std::max(0.0f, finite_or(exposure_hours, 0.0f));
  const float base = clamp01(baseline_day_oxidation_01);
  // First-order oxyHb -> metHb/hematin conversion (tau ~ 2.5 h -> ~91% oxidized at 6 h, ~96% at 8 h).
  const float time_ox = 1.0f - std::exp(-h / 2.5f);
  return clamp01(1.0f - (1.0f - base) * (1.0f - time_ox));
}

std::array<float, 3> evaluate_menstrual_oxidation_rgb(float oxidation_01) noexcept {
  const float ox = clamp01(oxidation_01);
  constexpr std::array<float, 3> kFreshCrimson{0.620f, 0.038f, 0.042f};
  constexpr std::array<float, 3> kDarkBurgundy{0.300f, 0.042f, 0.034f};
  constexpr std::array<float, 3> kOxidizedRust{0.155f, 0.056f, 0.026f};
  return (ox <= 0.45f)
      ? lerp_rgb(kFreshCrimson, kDarkBurgundy, ox / 0.45f)
      : lerp_rgb(kDarkBurgundy, kOxidizedRust, (ox - 0.45f) / 0.55f);
}

MenstrualCycleState evaluate_menstrual_cycle_state(
    const BodyGenome& genome, float cycle_day,
    const MenstrualCycleConfig& config, float contraction_phase_rad) noexcept {
  MenstrualCycleState st{};
  const SanitizedCycleParams p = sanitize_params(genome, config);
  st.evaluated_age_years = p.age_years;
  st.cycle_length_days = p.cycle_len_days;
  st.menses_duration_days = p.menses_days;
  st.ovulation_day = p.ovulation_day;
  st.biofluid_state_mod.hydration_01 = p.hydration;
  st.cycle_day = static_cast<float>(1.0 + wrap_cycle_elapsed_days(
      static_cast<double>(finite_or(cycle_day, 1.0f)) - 1.0, static_cast<double>(p.cycle_len_days)));

  // Automatic inactive no-op for biological males.
  if (genome.sex == BiologicalSex::Male) {
    st.status = MenstrualCycleStatus::InactiveMale;
    st.phase = MenstrualCyclePhase::Inactive;
    const float age_u = clamp01((p.age_years - 23.0f) / 62.0f);
    st.lh_iu_l = clampf(4.4f + 3.2f * age_u, 2.0f, 10.5f);
    st.fsh_iu_l = clampf(4.2f + 4.8f * age_u, 1.8f, 13.0f);
    st.estradiol_pg_ml = clampf(26.0f + 4.0f * age_u, 16.0f, 38.0f);
    st.progesterone_ng_ml = 0.35f;
    st.basal_body_temp_c = 36.45f;
    return st;
  }

  // Pregnancy amenorrhea: elevated gestational steroids, strictly zero menstrual shedding.
  if (std::isfinite(genome.physiology.pregnancy_weeks) && genome.physiology.pregnancy_weeks > 0.0) {
    const float pw = clampf(static_cast<float>(genome.physiology.pregnancy_weeks), 0.0f, 42.0f);
    st.status = MenstrualCycleStatus::PregnancyAmenorrhea;
    st.phase = MenstrualCyclePhase::Inactive;
    st.fsh_iu_l = 0.3f; st.lh_iu_l = 0.4f;
    st.estradiol_pg_ml = 220.0f + 380.0f * pw;
    st.progesterone_ng_ml = 18.0f + 4.2f * pw;
    st.endometrial_thickness_mm = 15.5f;
    st.basal_body_temp_c = 36.75f;
    st.breast_volume_gain_pct = 12.0f + 0.6f * pw;
    st.luteal_ecf_retention_kg = 0.9f;
    st.cervical_os_base_diameter_mm = 1.5f; st.cervical_os_total_diameter_mm = 1.5f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    st.biofluid_state_mod.menstrual_phase_01 = 0.85f;
    st.biofluid_state_mod.estrogen_status_01 = 1.0f;
#endif
    return st;
  }

  // Postmenopausal inactivity (>= 53y default): strictly zero menstrual shedding & flow.
  if (p.age_years >= p.meno_age) {
    st.status = MenstrualCycleStatus::Postmenopausal;
    st.phase = MenstrualCyclePhase::Inactive;
    const float stress_sup = 1.0f - 0.12f * p.stress;
    st.fsh_iu_l = 68.0f * stress_sup; st.lh_iu_l = 34.0f * stress_sup;
    st.estradiol_pg_ml = 14.0f; st.progesterone_ng_ml = 0.25f;
    st.pgf2a_pg_ml = 12.0f; st.pge2_pg_ml = 15.0f;
    st.endometrial_thickness_mm = 1.5f;
    st.cervical_os_base_diameter_mm = 1.1f; st.cervical_os_total_diameter_mm = 1.1f;
    st.basal_body_temp_c = 36.35f;
    st.cervical_mucus_spinnbarkeit_cm = 1.8f; st.cervical_mucus_viscosity_pa_s = 2.8f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    st.biofluid_state_mod.menstrual_phase_01 = 0.90f;
    st.biofluid_state_mod.estrogen_status_01 = 0.15f;
#endif
    return st;
  }

  // Active premenopausal (18..44.99y) or perimenopausal transition (45..52.99y).
  st.cycle_active = true;
  float peri_u = 0.0f;
  if (p.age_years >= p.peri_start) {
    st.status = MenstrualCycleStatus::Perimenopausal;
    peri_u = clamp01((p.age_years - p.peri_start) / std::max(1.0f, p.peri_span));
    const float s = smoothstep01(0.0f, 1.0f, peri_u);
    st.ovulatory_regularity_01 = clampf(1.0f - 0.88f * s, 0.10f, 1.0f);
    st.reproductive_activity_01 = clampf(1.0f - 0.82f * s, 0.15f, 1.0f);
  } else {
    st.status = MenstrualCycleStatus::ReproductiveActive;
    st.reproductive_activity_01 = 1.0f;
    st.ovulatory_regularity_01 = 1.0f - 0.08f * smoothstep01(38.0f, p.peri_start, p.age_years);
  }

  const float repro = st.reproductive_activity_01;
  const float ovul_reg = st.ovulatory_regularity_01;
  const float menses_end = 1.0f + p.menses_days;
  const float ovul_end = p.ovulation_day + 2.0f;

  // 4 anatomical cycle phases (28d/5d: Menstrual 1..5, Follicular 6..13, Ovulatory 14..15, Luteal 16..28).
  if (st.cycle_day < menses_end) {
    st.phase = MenstrualCyclePhase::Menstrual;
    st.is_menstruating = true;
  } else if (st.cycle_day < p.ovulation_day) {
    st.phase = MenstrualCyclePhase::Follicular;
  } else if (st.cycle_day < ovul_end) {
    st.phase = MenstrualCyclePhase::Ovulatory;
  } else {
    st.phase = MenstrualCyclePhase::Luteal;
  }

  const float d28 = map_to_canonical_28_day(st.cycle_day, p.cycle_len_days, p.ovulation_day);
  st.cycle_phase_01 = clamp01(d28 / 28.0f);

  // Coupled HPO-axis endocrine cascade (Stricker 2006; Reed & Carr 2018; Bull 2019):
  // 1) Dominant follicle maturation & asymmetric corpus luteum (CL) luteal plateau.
  const float stress_sup = 1.0f - 0.15f * p.stress;
  const float foll_dom = (0.35f + 0.65f * ovul_reg) * gauss_cyclic_28(d28, 12.8f, 1.52f);
  const float cl_rise = smoothstep01(13.6f, 17.8f, d28);
  const float cl_luteolysis = 1.0f - smoothstep01(23.8f, 28.2f, d28);
  const float cl_plateau = ovul_reg * cl_rise * cl_luteolysis * (0.78f + 0.22f * gauss_cyclic_28(d28, 21.0f, 2.55f));

  // 2) Biphasic Estradiol E2 (granulosa follicular peak day 12.8 ~280 pg/mL -> post-ovulatory dip
  //    day 15.5 -> CL secondary luteal plateau ~165 pg/mL) and luteal Progesterone P4 plateau (~16 ng/mL).
  const float pre_e2 = (36.0f + 252.0f * foll_dom
                        + 132.0f * cl_plateau * smoothstep01(15.2f, 18.8f, d28)) * stress_sup;
  const float pre_p4 = 0.42f + 16.0f * cl_plateau;

  // 3) Ovarian Inhibin-B (follicular FSH clamp for dominant follicle selection) and Inhibin-A
  //    (CL luteal FSH clamp whose luteolytic withdrawal triggers the intercycle FSH rise).
  const float inhibin_b = smoothstep01(4.5f, 10.5f, d28) * (1.0f - smoothstep01(13.2f, 15.8f, d28))
                          * (0.35f + 0.65f * ovul_reg);
  const float inhibin_a = cl_plateau;

  // 4) GnRH / pituitary feedback: sustained late-follicular E2 priming (~16 h lag) with low P4
  //    triggers the sharp day-13.5 LH & FSH ovulatory surge; luteal P4/Inhibin suppresses basal LH/FSH.
  const float d28_lag = d28 - 0.65f;
  const float e2_priming = (36.0f + 252.0f * (0.35f + 0.65f * ovul_reg) * gauss_cyclic_28(d28_lag, 12.8f, 1.52f)) * stress_sup;
  const float e2_pos_fb = smoothstep01(135.0f, 225.0f, e2_priming);
  const float p4_surge_gate = 1.0f - smoothstep01(1.6f, 4.8f, pre_p4);
  const float lh_p4_sup = 1.0f - 0.32f * clamp01(pre_p4 / 12.0f);
  const float pre_lh = (5.0f * lh_p4_sup
                        + 49.0f * ovul_reg * e2_pos_fb * p4_surge_gate * gauss_cyclic_28(d28, 13.5f, 0.72f)) * stress_sup;
  const float intercycle_fsh = 3.1f * gauss_cyclic_28(d28, 2.6f, 2.6f) * (1.0f - 0.85f * inhibin_a);
  const float fsh_basal = std::max(2.2f, 4.6f - 1.35f * inhibin_b - 1.45f * inhibin_a + intercycle_fsh);
  const float pre_fsh = (fsh_basal
                         + 13.2f * ovul_reg * e2_pos_fb * p4_surge_gate * gauss_cyclic_28(d28, 13.6f, 0.85f)) * stress_sup;

  const float peri_s = smoothstep01(0.0f, 1.0f, peri_u);
  st.lh_iu_l = lerpf(pre_lh, 28.0f * stress_sup, 0.55f * peri_s);
  st.fsh_iu_l = lerpf(pre_fsh, 54.0f * stress_sup, 0.65f * peri_s);
  st.estradiol_pg_ml = std::max(10.0f, lerpf(pre_e2, 24.0f, 0.55f * peri_s));
  st.progesterone_ng_ml = std::max(0.20f, lerpf(pre_p4, 0.30f, 0.60f * peri_s));

  // Prostaglandin PGF2a / PGE2 surge (Days 1-3 spiral arteriole vasoconstriction & cramping).
  const float mens_pg_env = (st.cycle_day < menses_end + 0.5f)
      ? std::exp(-0.5f * sqf((st.cycle_day - 1.80f) / 1.05f)) : 0.0f;
  const float pg_drive = clamp01((mens_pg_env + 0.25f * smoothstep01(27.4f, 28.9f, d28)) * repro);
  st.pgf2a_pg_ml = 18.0f + (165.0f + 135.0f * p.cramp_sens) * pg_drive;
  st.pge2_pg_ml = 22.0f + 98.0f * pg_drive + 22.0f * ovul_reg * gauss_cyclic_28(d28, 14.0f, 0.90f);
  st.spiral_arteriole_vasoconstriction_01 = clamp01(0.88f * pg_drive);
  st.uterine_contraction_wave_01 = st.is_menstruating ? (0.5f + 0.5f * std::sin(finite_or(contraction_phase_rad, 0.0f))) : 0.0f;
  st.cramping_intensity_01 = clamp01(
      pg_drive * (0.32f + 0.68f * p.cramp_sens) * (0.80f + 0.20f * st.uterine_contraction_wave_01));

  // Shedding loss targets & smooth instantaneous rate.
  st.effective_cycle_loss_target_ml = p.baseline_loss_ml * repro;
  const double loss_scale = static_cast<double>(st.effective_cycle_loss_target_ml) / kBaseTotalLossMl;
  for (size_t i = 0u; i < 5u; ++i) st.expected_daily_loss_ml[i] = static_cast<float>(kBaseDailyLossMl[i] * loss_scale);
  const double rate_ml_day = eval_instantaneous_shed_rate_ml_day(
      static_cast<double>(st.cycle_day), static_cast<double>(p.menses_days),
      static_cast<double>(st.effective_cycle_loss_target_ml));
  st.instantaneous_shed_rate_ml_day = static_cast<float>(rate_ml_day);
  st.instantaneous_shed_rate_ml_s = static_cast<float>(rate_ml_day / kSecondsPerDayD);

  // Hormone-coupled endometrial functionalis thickness:
  // 1.8 mm (end menses) -> E2-driven proliferation (~10.5 mm ovulation) -> P4 secretory edema
  // (~13.5 mm mid-luteal) -> pre-menstrual luteolytic compaction (~11.8 mm) -> Days 1-5 sloughing.
  float active_endo_mm = 1.8f;
  const float mid_luteal_day = p.ovulation_day + 7.0f;
  if (st.cycle_day <= menses_end) {
    const float sf = static_cast<float>(eval_cumulative_shed_fraction_01(st.cycle_day, p.menses_days));
    active_endo_mm = lerpf(11.8f, 1.8f, sf);
  } else if (st.cycle_day <= p.ovulation_day) {
    const float u = clamp01((st.cycle_day - menses_end) / std::max(1.0f, p.ovulation_day - menses_end));
    const float e2_trophic = 0.94f + 0.06f * clamp01((st.estradiol_pg_ml - 30.0f) / 220.0f);
    active_endo_mm = lerpf(1.8f, 10.5f, clamp01(smoothstep01(0.0f, 1.0f, std::pow(u, 0.85f)) * e2_trophic));
  } else if (st.cycle_day <= mid_luteal_day) {
    const float u = clamp01((st.cycle_day - p.ovulation_day) / 7.0f);
    const float p4_decid = clamp01(0.55f * smoothstep01(0.0f, 1.0f, u) + 0.45f * clamp01((st.progesterone_ng_ml - 0.8f) / 14.0f));
    active_endo_mm = lerpf(10.5f, 13.5f, p4_decid);
  } else {
    const float u = clamp01((st.cycle_day - mid_luteal_day) / std::max(1.0f, (1.0f + p.cycle_len_days) - mid_luteal_day));
    const float p4_ret = clamp01((st.progesterone_ng_ml - 0.5f) / 15.0f);
    active_endo_mm = lerpf(11.8f, 13.5f, clamp01(0.65f * (1.0f - smoothstep01(0.0f, 1.0f, u)) + 0.35f * p4_ret));
  }
  st.endometrial_thickness_mm = lerpf(1.5f, active_endo_mm, repro);

  // Equilibrium uterine cavity pool [0..12 mL] & cervical os dilation (+1.6..2.4 mm menses / ovulation).
  const float peak_ref = std::max(1.0f, st.effective_cycle_loss_target_ml * (21.5f / 52.0f));
  const float flow_norm = st.is_menstruating ? clamp01(st.instantaneous_shed_rate_ml_day / peak_ref) : 0.0f;
  st.equilibrium_uterine_cavity_fluid_ml = clampf(7.5f * flow_norm * repro, 0.0f, 12.0f);
  const float parity = clampf(static_cast<float>(genome.physiology.parity_count), 0.0f, 6.0f);
  st.cervical_os_base_diameter_mm = 1.50f + 0.18f * parity;
  const float mens_os = (st.cycle_day <= 4.5f)
      ? (2.05f * clamp01(0.35f + 0.65f * flow_norm) * std::exp(-0.5f * sqf((st.cycle_day - 2.1f) / 1.35f))) : 0.0f;
  const float ovul_os = 2.25f * ovul_reg * gauss_cyclic_28(d28, 14.0f, 1.15f);
  st.cervical_os_dilation_delta_mm = std::max(mens_os, ovul_os) * repro;
  st.cervical_os_total_diameter_mm = st.cervical_os_base_diameter_mm + st.cervical_os_dilation_delta_mm;

  // Basal body temperature: hypothalamic POA thermogenic Hill shift from Progesterone P4
  // (crosses +0.35 C in early luteal days 16-17, plateaus ~+0.42 C across mid-luteal days 19-24).
  const float bbt_nadir = 0.04f * ovul_reg * gauss_cyclic_28(d28, 13.2f, 0.75f);
  const float p4_therm = std::max(0.0f, st.progesterone_ng_ml - 0.50f);
  const float p4_therm_pow = std::pow(p4_therm, 1.75f);
  const float p4_hill = p4_therm_pow / (p4_therm_pow + std::pow(3.6f, 1.75f));
  st.basal_body_temp_c = 36.35f - bbt_nadir + 0.455f * p4_hill;

  // Hormone-coupled luteal breast lobuloalveolar fullness (+5..9%) & pelvic/systemic ECF retention (+0.4..0.9 kg).
  const float early_tail = (st.cycle_day < 3.0f) ? (0.35f * (1.0f - (st.cycle_day - 1.0f) * 0.5f) * ovul_reg * repro) : 0.0f;
  const float steroid_synergy = clamp01(0.45f + 0.55f * clamp01((st.progesterone_ng_ml / 11.0f)
                                        * (0.50f + 0.50f * clamp01(st.estradiol_pg_ml / 135.0f))));
  const float breast_u = clamp01(
      ovul_reg * repro * steroid_synergy * gauss_cyclic_28(d28, 23.8f, 3.1f) * smoothstep01(16.0f, 19.5f, d28) + early_tail);
  st.breast_volume_gain_pct = 7.6f * breast_u;
  st.breast_tenderness_01 = clamp01(0.74f * breast_u);
  const float ecf_u = clamp01(
      ovul_reg * repro * (0.65f + 0.35f * steroid_synergy) * gauss_cyclic_28(d28, 25.0f, 2.9f)
      * smoothstep01(17.5f, 21.0f, d28) + 0.45f * early_tail);
  st.luteal_ecf_retention_kg = 0.68f * ecf_u;

  // Billings / Odeblad 4-stage cervical mucus progression (tacky G -> creamy L -> fertile egg-white
  // ferning S/P hydrogel at ovulation -> progesterone-closed dry luteal G plug).
  const float p4_cerv_antag = 1.0f / (1.0f + sqf(std::max(0.0f, st.progesterone_ng_ml - 0.85f) / 2.25f));
  const float creamy_l = smoothstep01(7.2f, 10.2f, d28) * (1.0f - smoothstep01(12.2f, 14.0f, d28))
                         * p4_cerv_antag * (0.40f + 0.60f * ovul_reg);
  const float eggwhite_sp = gauss_cyclic_28(d28, 13.8f, 1.40f) * smoothstep01(85.0f, 185.0f, st.estradiol_pg_ml)
                            * p4_cerv_antag * ovul_reg;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const float estro_raw = clamp01((st.estradiol_pg_ml - 14.0f) / 195.0f);
  const float estro_status = clampf(0.15f + 0.85f * estro_raw * p4_cerv_antag, 0.15f, 1.0f);
  st.biofluid_state_mod.menstrual_phase_01 = st.cycle_phase_01;
  st.biofluid_state_mod.estrogen_status_01 = estro_status;
  const bs::BioFluidMaterialProps cm = bs::evaluate_biofluid_material(
      bs::BioFluidKind::CervicalMucus, st.biofluid_state_mod);
  // Layer Billings transitional creamy L-type & fertile egg-white S/P ferning refinement onto catalog CervicalMucus.
  st.cervical_mucus_spinnbarkeit_cm = clampf(
      cm.spinnbarkeit_m * 100.0f + (2.1f * creamy_l + 0.5f * eggwhite_sp) * (0.82f + 0.18f * p.hydration), 1.2f, 14.5f);
  st.cervical_mucus_viscosity_pa_s = clampf(
      cm.zero_shear_viscosity_pa_s * (1.0f - 0.34f * creamy_l - 0.06f * eggwhite_sp), 0.22f, 3.80f);
#else
  const float fertile_u = clamp01(eggwhite_sp + 0.28f * creamy_l);
  st.cervical_mucus_spinnbarkeit_cm = clampf(
      (0.018f + 0.114f * fertile_u * (0.82f + 0.18f * p.hydration)) * 100.0f, 1.2f, 14.5f);
  st.cervical_mucus_viscosity_pa_s = clampf(
      lerpf(2.85f, 0.28f, fertile_u) * (0.85f + 0.35f * (1.0f - p.hydration)), 0.22f, 3.80f);
#endif
  return st;
}

MenstrualCycleState evaluate_menstrual_cycle_state_from_genome(
    const BodyGenome& genome, const MenstrualCycleConfig& config, float contraction_phase_rad) noexcept {
  if (!std::isfinite(genome.physiology.menstrual_cycle_day) || genome.physiology.menstrual_cycle_day <= 0.0) {
    MenstrualCycleState st{};
    const SanitizedCycleParams p = sanitize_params(genome, config);
    st.evaluated_age_years = p.age_years;
    if (genome.sex == BiologicalSex::Male) st.status = MenstrualCycleStatus::InactiveMale;
    else if (std::isfinite(genome.physiology.pregnancy_weeks) && genome.physiology.pregnancy_weeks > 0.0)
      st.status = MenstrualCycleStatus::PregnancyAmenorrhea;
    else if (p.age_years >= p.meno_age) st.status = MenstrualCycleStatus::Postmenopausal;
    else if (p.age_years >= p.peri_start) st.status = MenstrualCycleStatus::Perimenopausal;
    else st.status = MenstrualCycleStatus::ReproductiveActive;
    st.phase = MenstrualCyclePhase::Inactive;
    return st;
  }
  return evaluate_menstrual_cycle_state(
      genome, static_cast<float>(genome.physiology.menstrual_cycle_day), config, contraction_phase_rad);
}

MenstrualOutflowAnatomyAnchor evaluate_menstrual_outflow_anatomy_anchor(
    const BodyGenome& genome, MenstrualPosture posture,
    const std::array<float, 3>& pelvis_world_offset_m) noexcept {
  MenstrualOutflowAnatomyAnchor anchor{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (genome.sex != BiologicalSex::Female) return anchor;
  const float h = clampf(static_cast<float>(genome.height_m / 1.74), 0.75f, 1.30f);
  // Standing pelvic frame aligned with `female_external_perineal_anatomy.h`.
  std::array<float, 3> intro{0.0f, 0.808f * h, -0.008f * h}, dir{0.0f, -0.960f, -0.280f};
  std::array<float, 3> fourch{0.0f, 0.802f * h, -0.026f * h}, thigh{0.022f * h, 0.742f * h, -0.012f * h};
  switch (posture) {
    case MenstrualPosture::Standing: break;
    case MenstrualPosture::Seated:
      intro = {0.0f, 0.455f * h, 0.018f * h}; dir = {0.0f, -0.820f, 0.572f};
      fourch = {0.0f, 0.450f * h, 0.002f * h}; thigh = {0.032f * h, 0.452f * h, 0.085f * h};
      break;
    case MenstrualPosture::SupineSleeping:
      intro = {0.0f, 0.145f * h, 0.000f}; dir = {0.0f, -0.350f, 0.937f};
      fourch = {0.0f, 0.128f * h, 0.006f * h}; thigh = {0.024f * h, 0.118f * h, 0.045f * h};
      break;
    case MenstrualPosture::Squatting:
      intro = {0.0f, 0.360f * h, -0.015f * h}; dir = {0.0f, -0.992f, -0.126f};
      fourch = {0.0f, 0.356f * h, -0.032f * h}; thigh = {0.038f * h, 0.320f * h, -0.010f * h};
      break;
    case MenstrualPosture::InvertedSplit:
      intro = {0.0f, 0.960f * h, 0.004f * h}; dir = {0.0f, 0.940f, 0.341f};
      fourch = {0.0f, 0.968f * h, -0.014f * h}; thigh = {0.025f * h, 1.030f * h, 0.008f * h};
      break;
  }
  for (size_t k = 0u; k < 3u; ++k) {
    const float off = finite_or(pelvis_world_offset_m[k], 0.0f);
    anchor.introitus_origin_m[k] = intro[k] + off;
    anchor.fourchette_pool_m[k] = fourch[k] + off;
    anchor.inner_thigh_drip_m[k] = thigh[k] + off;
  }
  anchor.outflow_direction = dir;
  anchor.valid = true;
#else
  (void)genome; (void)posture; (void)pelvis_world_offset_m;
#endif
  return anchor;
}

// ============================================================================
// 3. MenstrualCycleSession Implementation
// ============================================================================

MenstrualCycleSession::MenstrualCycleSession(
    const BodyGenome& genome, const MenstrualCycleConfig& config, float initial_cycle_day,
    SanitaryProductKind initial_product, float custom_product_capacity_ml)
    : genome_(genome), config_(config) {
  const SanitizedCycleParams p = sanitize_params(genome_, config_);
  cycle_elapsed_s_ = wrap_cycle_elapsed_days(
      static_cast<double>(finite_or(initial_cycle_day, 1.0f)) - 1.0,
      static_cast<double>(p.cycle_len_days)) * kSecondsPerDayD;
  configure_product_defaults(initial_product, custom_product_capacity_ml);
  refresh_all_derived_states();
}

void MenstrualCycleSession::set_genome(const BodyGenome& genome) noexcept {
  genome_ = genome; refresh_all_derived_states();
}

void MenstrualCycleSession::set_config(const MenstrualCycleConfig& config) noexcept {
  config_ = config; refresh_all_derived_states();
}

void MenstrualCycleSession::set_cycle_day(float cycle_day, bool reset_cycle_ledgers) noexcept {
  const SanitizedCycleParams p = sanitize_params(genome_, config_);
  cycle_elapsed_s_ = wrap_cycle_elapsed_days(
      static_cast<double>(finite_or(cycle_day, 1.0f)) - 1.0,
      static_cast<double>(p.cycle_len_days)) * kSecondsPerDayD;
  if (reset_cycle_ledgers) {
    total_shed_ml_d_ = uterine_cavity_ml_d_ = vaginal_fornix_pool_ml_d_ = perineal_surface_film_ml_d_ = 0.0;
    absorbed_active_ml_d_ = discarded_ml_d_ = washed_ml_d_ = leaked_cloth_ml_d_ = leaked_external_ml_d_ = 0.0;
    underwear_soiled_ml_d_ = vaginal_pool_age_h_d_ = product_fluid_age_h_d_ = wear_hours_d_ = 0.0;
    daily_shed_recorded_ml_.fill(0.0);
    gravity_gush_active_ = false;
    gravity_gush_remaining_s_ = peak_recent_gush_rate_ml_s_ = 0.0;
    last_uterine_expulsion_ml_s_ = last_vaginal_outflow_ml_s_ = last_external_leak_ml_s_ = 0.0;
  }
  refresh_all_derived_states();
}

void MenstrualCycleSession::set_posture(MenstrualPosture posture) noexcept {
  const MenstrualPosture prev = posture_;
  posture_ = posture;
  const bool was_retaining = (prev == MenstrualPosture::SupineSleeping || prev == MenstrualPosture::InvertedSplit);
  const bool now_upright = (posture == MenstrualPosture::Standing || posture == MenstrualPosture::Squatting);
  // Supine overnight pooling -> morning standing gravity gush (0.15..0.60 mL/s for 8..20 s).
  if (was_retaining && now_upright && vaginal_fornix_pool_ml_d_ > 1.2) {
    const double excess = std::max(0.0, vaginal_fornix_pool_ml_d_ - 0.55);
    gravity_gush_active_ = true;
    gravity_gush_remaining_s_ = clampd(8.0 + 1.55 * excess, 8.0, 20.0);
    peak_recent_gush_rate_ml_s_ = 0.0;
  } else if (posture == MenstrualPosture::SupineSleeping || posture == MenstrualPosture::InvertedSplit) {
    gravity_gush_active_ = false;
    gravity_gush_remaining_s_ = 0.0;
  }
  refresh_all_derived_states();
}

void MenstrualCycleSession::set_wearing_garment(bool wearing_underwear, bool wearing_swimsuit) noexcept {
  config_.wearing_underwear = wearing_underwear;
  config_.wearing_swimsuit = wearing_swimsuit;
  refresh_all_derived_states();
}

void MenstrualCycleSession::configure_product_defaults(SanitaryProductKind kind, float custom_capacity_ml) noexcept {
  protection_state_.product = kind;
  protection_state_.capacity_ml = clamp_product_capacity_ml(kind, custom_capacity_ml);
  protection_state_.has_hydrophobic_wings = (kind == SanitaryProductKind::SanitaryPad);
  protection_state_.is_internal = (kind == SanitaryProductKind::Tampon || kind == SanitaryProductKind::MenstrualCup);
  protection_state_.recommended_max_wear_hours = 0.0f;
  protection_state_.tss_max_wear_hours = 0.0f;
  protection_state_.leak_threshold_01 = 0.0f;
  protection_state_.rim_seal_integrity_01 = 0.0f;
  if (kind == SanitaryProductKind::SanitaryPad) {
    protection_state_.recommended_max_wear_hours = 5.0f; protection_state_.leak_threshold_01 = 0.92f;
  } else if (kind == SanitaryProductKind::Tampon) {
    protection_state_.recommended_max_wear_hours = 6.0f; protection_state_.tss_max_wear_hours = 8.0f;
    protection_state_.leak_threshold_01 = 0.90f;
  } else if (kind == SanitaryProductKind::MenstrualCup) {
    protection_state_.recommended_max_wear_hours = 10.0f; protection_state_.leak_threshold_01 = 0.95f;
    protection_state_.rim_seal_integrity_01 = 1.0f;
  }
}

void MenstrualCycleSession::equip_or_replace_product(SanitaryProductKind kind, float custom_capacity_ml) noexcept {
  if (absorbed_active_ml_d_ > 0.0) { discarded_ml_d_ += absorbed_active_ml_d_; absorbed_active_ml_d_ = 0.0; }
  product_fluid_age_h_d_ = 0.0;
  wear_hours_d_ = 0.0;
  configure_product_defaults(kind, custom_capacity_ml);
  refresh_all_derived_states();
}

void MenstrualCycleSession::empty_and_rinse_cup() noexcept {
  if (protection_state_.product != SanitaryProductKind::MenstrualCup) return;
  if (absorbed_active_ml_d_ > 0.0) { discarded_ml_d_ += absorbed_active_ml_d_; absorbed_active_ml_d_ = 0.0; }
  product_fluid_age_h_d_ = 0.0;
  wear_hours_d_ = 0.0;
  refresh_all_derived_states();
}

void MenstrualCycleSession::wash_perineal_area(float wash_efficiency_01) noexcept {
  const double removed = perineal_surface_film_ml_d_ * static_cast<double>(clamp01(wash_efficiency_01));
  perineal_surface_film_ml_d_ = std::max(0.0, perineal_surface_film_ml_d_ - removed);
  washed_ml_d_ += removed;
  refresh_all_derived_states();
}

void MenstrualCycleSession::change_soiled_underwear(
    bs::physics::ClothWettingSolver* wetting_solver, bs::physics::ClothResidueSoilingSystem* soiling_solver) {
  underwear_soiled_ml_d_ = 0.0;
  if (wetting_solver != nullptr) wetting_solver->reset_wetting_state();
  if (soiling_solver != nullptr) soiling_solver->reset_soiling_state();
  refresh_all_derived_states();
}

void MenstrualCycleSession::advance_substep_internal(
    double dt_s, double& cloth_leak_accum_ml, double& external_fluid_accum_ml,
    double& shed_accum_ml, double& absorbed_accum_ml) noexcept {
  if (dt_s <= 0.0 || !std::isfinite(dt_s)) return;
  const SanitizedCycleParams p = sanitize_params(genome_, config_);
  const double prev_days = cycle_elapsed_s_ / kSecondsPerDayD;
  cycle_elapsed_s_ += dt_s;
  total_sim_time_s_ += dt_s;
  const double next_days = cycle_elapsed_s_ / kSecondsPerDayD;

  const double contr_period = std::max(15.0, static_cast<double>(finite_or(config_.uterine_contraction_period_s, 180.0f)));
  contraction_phase_rad_ = std::fmod(contraction_phase_rad_ + (2.0 * kPiD / contr_period) * dt_s, 2.0 * kPiD);
  if (protection_state_.product != SanitaryProductKind::None) wear_hours_d_ += dt_s / kSecondsPerHourD;

  const double mid_off = wrap_cycle_elapsed_days(0.5 * (prev_days + next_days), static_cast<double>(p.cycle_len_days));
  const MenstrualCycleState mid_st = evaluate_menstrual_cycle_state(
      genome_, static_cast<float>(1.0 + mid_off), config_, static_cast<float>(contraction_phase_rad_));

  // 1. Exact analytical endometrial shedding into uterine cavity.
  double shed_ml = 0.0;
  if (mid_st.cycle_active && mid_st.effective_cycle_loss_target_ml > 0.0f) {
    shed_ml = integrate_shed_ml_exact(
        prev_days, next_days, p.cycle_len_days, p.menses_days,
        mid_st.effective_cycle_loss_target_ml, &daily_shed_recorded_ml_);
  }
  total_shed_ml_d_ += shed_ml;
  uterine_cavity_ml_d_ += shed_ml;
  shed_accum_ml += shed_ml;

  // 2. Pulsatile PGF2a myometrial expulsion through cervical os (capped cavity <= 12 mL).
  const double pg_wave = 1.0 + 0.55 * static_cast<double>(mid_st.cramping_intensity_01 * mid_st.uterine_contraction_wave_01);
  const double os_factor = 0.55 + 0.30 * static_cast<double>(mid_st.cervical_os_dilation_delta_mm);
  const double tau_ut = (posture_ == MenstrualPosture::InvertedSplit) ? 2800.0
      : ((posture_ == MenstrualPosture::SupineSleeping) ? 1050.0 : 650.0);
  double expel_ml = uterine_cavity_ml_d_ * (1.0 - std::exp(-(pg_wave * os_factor / tau_ut) * dt_s));
  if (uterine_cavity_ml_d_ - expel_ml > 12.0) expel_ml = uterine_cavity_ml_d_ - 12.0;
  expel_ml = clampd(expel_ml, 0.0, uterine_cavity_ml_d_);
  uterine_cavity_ml_d_ -= expel_ml;
  last_uterine_expulsion_ml_s_ = expel_ml / dt_s;

  // 3. Internal vs external routing across vaginal fornix and sanitary protection.
  const SanitaryProductKind prod = protection_state_.product;
  const double cap_ml = static_cast<double>(protection_state_.capacity_ml);
  double vaginal_outflow_ml = 0.0, external_leak_ml = 0.0;

  if (prod == SanitaryProductKind::MenstrualCup || prod == SanitaryProductKind::Tampon) {
    double incoming_ml = expel_ml;
    if (vaginal_fornix_pool_ml_d_ > 1.0e-9 && absorbed_active_ml_d_ < cap_ml * 0.90) {
      const double pickup = std::min(vaginal_fornix_pool_ml_d_,
          std::max(0.0, cap_ml * 0.90 - absorbed_active_ml_d_) * (1.0 - std::exp(-dt_s / 30.0)));
      vaginal_fornix_pool_ml_d_ -= pickup;
      incoming_ml += pickup;
    }
    const double sat_b = (cap_ml > 0.0) ? clampd(absorbed_active_ml_d_ / cap_ml, 0.0, 1.0) : 1.0;
    double abs_ml = 0.0;
    if (prod == SanitaryProductKind::MenstrualCup) {
      const double rim_safe = 0.95 * cap_ml;
      if (absorbed_active_ml_d_ + incoming_ml <= rim_safe) {
        abs_ml = incoming_ml;
      } else {
        const double free95 = std::max(0.0, rim_safe - absorbed_active_ml_d_);
        const double top_room = std::max(0.0, cap_ml - (absorbed_active_ml_d_ + free95));
        abs_ml = free95 + std::min(top_room, (incoming_ml - free95) * 0.35);
      }
    } else {
      const double max_in = 0.45 * dt_s, room = std::max(0.0, cap_ml - absorbed_active_ml_d_);
      if (sat_b <= 0.90) {
        const double free90 = std::max(0.0, 0.90 * cap_ml - absorbed_active_ml_d_);
        const double take_s = std::min({incoming_ml, free90, max_in});
        abs_ml = take_s + std::min(std::max(0.0, room - take_s), (incoming_ml - take_s) * 0.45);
      } else {
        const double lf = clampd((sat_b - 0.90) / 0.10, 0.0, 1.0);
        abs_ml = std::min({room, max_in, incoming_ml * (1.0 - lf)});
      }
    }
    const double bypass_ml = std::max(0.0, incoming_ml - abs_ml);
    if (abs_ml > 0.0) {
      const double old_v = absorbed_active_ml_d_;
      absorbed_active_ml_d_ += abs_ml;
      absorbed_accum_ml += abs_ml;
      product_fluid_age_h_d_ = (old_v * (product_fluid_age_h_d_ + dt_s / kSecondsPerHourD))
                               / std::max(1.0e-12, absorbed_active_ml_d_);
    } else if (absorbed_active_ml_d_ > 1.0e-9) {
      product_fluid_age_h_d_ += dt_s / kSecondsPerHourD;
    }
    vaginal_outflow_ml = bypass_ml;
    external_leak_ml = bypass_ml;
  } else {
    const double old_pool = vaginal_fornix_pool_ml_d_;
    vaginal_fornix_pool_ml_d_ += expel_ml;
    if (vaginal_fornix_pool_ml_d_ > 1.0e-12) {
      vaginal_pool_age_h_d_ = (old_pool * (vaginal_pool_age_h_d_ + dt_s / kSecondsPerHourD)) / vaginal_fornix_pool_ml_d_;
    }

    double drain_ml = 0.0;
    if (gravity_gush_active_ && (posture_ == MenstrualPosture::Standing || posture_ == MenstrualPosture::Squatting)) {
      const double excess = std::max(0.0, vaginal_fornix_pool_ml_d_ - 0.50);
      if (excess <= 0.05 || gravity_gush_remaining_s_ <= 1.0e-6) {
        gravity_gush_active_ = false; gravity_gush_remaining_s_ = 0.0;
      } else {
        const double gush_rate = clampd(excess / std::max(2.5, 0.58 * gravity_gush_remaining_s_), 0.15, 0.60);
        drain_ml = std::min(excess, gush_rate * dt_s);
        peak_recent_gush_rate_ml_s_ = std::max(peak_recent_gush_rate_ml_s_, drain_ml / dt_s);
        gravity_gush_remaining_s_ = std::max(0.0, gravity_gush_remaining_s_ - dt_s);
        if (gravity_gush_remaining_s_ <= 1.0e-6 || (vaginal_fornix_pool_ml_d_ - drain_ml) <= 0.55) {
          gravity_gush_active_ = false;
        }
      }
    } else {
      switch (posture_) {
        case MenstrualPosture::SupineSleeping: {
          const double slow = vaginal_fornix_pool_ml_d_ * (1.0 - std::exp(-1.0e-5 * dt_s));
          const double over = std::max(0.0, (vaginal_fornix_pool_ml_d_ - slow) - 11.5);
          drain_ml = slow + over * (1.0 - std::exp(-2.5e-3 * dt_s));
          if (vaginal_fornix_pool_ml_d_ - drain_ml > 14.0) drain_ml = vaginal_fornix_pool_ml_d_ - 14.0;
          break;
        }
        case MenstrualPosture::InvertedSplit:
          drain_ml = vaginal_fornix_pool_ml_d_ * (1.0 - std::exp(-4.0e-6 * dt_s));
          if (vaginal_fornix_pool_ml_d_ - drain_ml > 14.0) drain_ml = vaginal_fornix_pool_ml_d_ - 14.0;
          break;
        case MenstrualPosture::Seated: {
          const double ex = std::max(0.0, vaginal_fornix_pool_ml_d_ - 2.2);
          drain_ml = (vaginal_fornix_pool_ml_d_ - ex) * (1.0 - std::exp(-6.0e-4 * dt_s)) + ex * (1.0 - std::exp(-dt_s / 85.0));
          break;
        }
        case MenstrualPosture::Squatting: {
          const double ex = std::max(0.0, vaginal_fornix_pool_ml_d_ - 0.35);
          drain_ml = (vaginal_fornix_pool_ml_d_ - ex) * (1.0 - std::exp(-2.0e-3 * dt_s)) + ex * (1.0 - std::exp(-dt_s / 18.0));
          break;
        }
        case MenstrualPosture::Standing: {
          const double ex = std::max(0.0, vaginal_fornix_pool_ml_d_ - 0.55);
          drain_ml = (vaginal_fornix_pool_ml_d_ - ex) * (1.0 - std::exp(-1.2e-3 * dt_s)) + ex * (1.0 - std::exp(-dt_s / 35.0));
          break;
        }
      }
    }
    drain_ml = clampd(drain_ml, 0.0, vaginal_fornix_pool_ml_d_);
    vaginal_fornix_pool_ml_d_ -= drain_ml;
    vaginal_outflow_ml = drain_ml;

    if (prod == SanitaryProductKind::SanitaryPad) {
      const double sat_b = (cap_ml > 0.0) ? clampd(absorbed_active_ml_d_ / cap_ml, 0.0, 1.0) : 1.0;
      const double room = std::max(0.0, cap_ml - absorbed_active_ml_d_);
      const double max_in = (sat_b < 0.75 ? 0.55 : 0.32) * dt_s;
      double lf = (sat_b > 0.92) ? clampd((sat_b - 0.92) / 0.08, 0.0, 1.0) : 0.0;
      if (posture_ == MenstrualPosture::SupineSleeping && sat_b > 0.72) {
        lf = std::max(lf, 0.14 * clampd((sat_b - 0.72) / 0.28, 0.0, 1.0));
      }
      if (config_.wearing_swimsuit) lf = std::max(lf, 0.45);
      double abs_ml = 0.0;
      if (sat_b <= 0.92 && lf <= 0.0) {
        const double take_s = std::min({vaginal_outflow_ml, std::max(0.0, 0.92 * cap_ml - absorbed_active_ml_d_), max_in});
        abs_ml = take_s + std::min(std::max(0.0, room - take_s), (vaginal_outflow_ml - take_s) * 0.40);
      } else {
        abs_ml = std::min({room, max_in, vaginal_outflow_ml * (1.0 - lf)});
      }
      if (abs_ml > 0.0) {
        const double old_v = absorbed_active_ml_d_;
        absorbed_active_ml_d_ += abs_ml;
        absorbed_accum_ml += abs_ml;
        product_fluid_age_h_d_ = (old_v * (product_fluid_age_h_d_ + dt_s / kSecondsPerHourD)
                                  + abs_ml * vaginal_pool_age_h_d_) / std::max(1.0e-12, absorbed_active_ml_d_);
      } else if (absorbed_active_ml_d_ > 1.0e-9) {
        product_fluid_age_h_d_ += dt_s / kSecondsPerHourD;
      }
      external_leak_ml = std::max(0.0, vaginal_outflow_ml - abs_ml);
    } else {
      external_leak_ml = vaginal_outflow_ml;
    }
  }

  last_vaginal_outflow_ml_s_ = vaginal_outflow_ml / dt_s;
  last_external_leak_ml_s_ = external_leak_ml / dt_s;

  // 4. Route external leaks into thin perineal film, garment cloth, or external fluid drip solver.
  if (external_leak_ml > 0.0) {
    const double film_add = std::min(std::max(0.0, 0.65 - perineal_surface_film_ml_d_), external_leak_ml * 0.12);
    perineal_surface_film_ml_d_ += film_add;
    const double net_ext = std::max(0.0, external_leak_ml - film_add);
    if (config_.wearing_underwear || config_.wearing_swimsuit) {
      leaked_cloth_ml_d_ += net_ext;
      underwear_soiled_ml_d_ += net_ext;
      cloth_leak_accum_ml += net_ext;
    } else {
      leaked_external_ml_d_ += net_ext;
      external_fluid_accum_ml += net_ext;
    }
  }
}

void MenstrualCycleSession::refresh_all_derived_states() noexcept {
  const SanitizedCycleParams p = sanitize_params(genome_, config_);
  const double cur_off = wrap_cycle_elapsed_days(cycle_elapsed_s_ / kSecondsPerDayD, p.cycle_len_days);
  cycle_state_ = evaluate_menstrual_cycle_state(
      genome_, static_cast<float>(1.0 + cur_off), config_, static_cast<float>(contraction_phase_rad_));

  // Update outflow compartments, oxidation optics, clots, and Carreau-Yasuda viscosity.
  outflow_state_.posture = posture_;
  outflow_state_.uterine_cavity_fluid_ml = static_cast<float>(uterine_cavity_ml_d_);
  outflow_state_.vaginal_fornix_pool_ml = static_cast<float>(vaginal_fornix_pool_ml_d_);
  outflow_state_.perineal_surface_film_ml = static_cast<float>(perineal_surface_film_ml_d_);
  outflow_state_.uterine_expulsion_rate_ml_s = static_cast<float>(last_uterine_expulsion_ml_s_);
  outflow_state_.vaginal_outflow_rate_ml_s = static_cast<float>(last_vaginal_outflow_ml_s_);
  outflow_state_.external_leak_rate_ml_s = static_cast<float>(last_external_leak_ml_s_);
  outflow_state_.gravity_gush_active = gravity_gush_active_;
  outflow_state_.gravity_gush_remaining_s = static_cast<float>(gravity_gush_remaining_s_);
  outflow_state_.peak_recent_gush_rate_ml_s = static_cast<float>(peak_recent_gush_rate_ml_s_);

  const double active_age_h = (absorbed_active_ml_d_ > vaginal_fornix_pool_ml_d_) ? product_fluid_age_h_d_ : vaginal_pool_age_h_d_;
  outflow_state_.fluid_mean_age_hours = static_cast<float>(std::max(0.0, active_age_h));
  const float ox = evaluate_menstrual_oxidation_from_hours(
      outflow_state_.fluid_mean_age_hours, baseline_day_oxidation(cycle_state_.cycle_day, cycle_state_.menses_duration_days));
  outflow_state_.oxidation_01 = ox;
  outflow_state_.oxyhemoglobin_fraction_01 = clamp01(lerpf(0.78f, 0.12f, ox));
  outflow_state_.methemoglobin_fraction_01 = clamp01(lerpf(0.05f, 0.82f, ox));
  outflow_state_.fluid_linear_rgb = evaluate_menstrual_oxidation_rgb(ox);

  const float peak_ref = std::max(1.0f, cycle_state_.effective_cycle_loss_target_ml * (21.5f / 52.0f));
  const float flow_rel = cycle_state_.is_menstruating ? clamp01(cycle_state_.instantaneous_shed_rate_ml_day / peak_ref) : 0.0f;
  const float hyd_visc = 1.0f + 0.14f * (1.0f - clamp01(p.hydration));
  // Endometrial plasminogen-activator (tPA) fibrinolysis saturation: slow flow stays fully
  // fibrinolysed/unclotted; heavy peak shedding (days 1-3) or fornix pooling stasis overwhelms
  // local tPA and forms soft hemoglobin-fibrin-mucin clot flecks (2.2..7.8 mm) raising zero-shear gel viscosity.
  const float peak_gate = (cycle_state_.is_menstruating && cycle_state_.cycle_day < 3.5f) ? 1.0f : 0.0f;
  const float tpa_overwhelm = smoothstep01(0.24f, 0.92f, flow_rel) * peak_gate;
  const float pool_stasis = clamp01(static_cast<float>(vaginal_fornix_pool_ml_d_) / 10.0f);
  const float clot_p = clamp01(0.54f * tpa_overwhelm + (gravity_gush_active_ ? 0.22f : 0.0f) + 0.16f * pool_stasis)
                       * (cycle_state_.is_menstruating ? 1.0f : 0.0f);
  outflow_state_.clot_probability_01 = clot_p;
  outflow_state_.mean_clot_diameter_mm = (clot_p > 0.12f) ? lerpf(2.2f, 7.8f, clot_p) : 0.0f;
  outflow_state_.endometrial_stroma_fraction_01 = cycle_state_.is_menstruating
      ? clamp01(lerpf(0.10f, 0.28f, flow_rel) + 0.06f * clot_p) : 0.0f;
  outflow_state_.viscosity_high_shear_mpa_s = lerpf(4.45f, 7.95f, ox) * hyd_visc;
  outflow_state_.viscosity_zero_shear_pa_s = (lerpf(0.20f, 0.52f, ox) + 0.14f * clot_p) * hyd_visc;
  // Vaginal Lactobacillus acid buffering shifts menstrual fluid pH gently downward with residence/oxidation.
  outflow_state_.fluid_ph = clampf(lerpf(7.28f, 6.72f, ox) - 0.10f * pool_stasis, 6.50f, 7.35f);
  // Synchronize live oxyHb saturation into `biofluid_state_mod` for clean cloth/soiling/biofluid coupling.
  if (cycle_state_.is_menstruating) {
    cycle_state_.biofluid_state_mod.blood_spo2_01 = clampf(outflow_state_.oxyhemoglobin_fraction_01, 0.35f, 0.96f);
  }

  // Update sanitary protection saturation, radial expansion, TSS safety & hygiene intents.
  const SanitaryProductKind prod = protection_state_.product;
  const float cap = protection_state_.capacity_ml;
  protection_state_.absorbed_ml = static_cast<float>(absorbed_active_ml_d_);
  protection_state_.saturation_01 = (cap > 0.0f) ? clamp01(protection_state_.absorbed_ml / cap) : 0.0f;
  protection_state_.wear_hours = static_cast<float>(wear_hours_d_);
  protection_state_.external_leak_rate_ml_s = static_cast<float>(last_external_leak_ml_s_);
  protection_state_.is_leaking = (last_external_leak_ml_s_ > 1.0e-7);
  protection_state_.radial_expansion_01 = 0.0f;
  protection_state_.radial_expansion_mm = 0.0f;
  protection_state_.tss_risk_01 = 0.0f;
  protection_state_.tss_alert_active = false;

  const float sat = protection_state_.saturation_01;
  if (prod == SanitaryProductKind::Tampon) {
    protection_state_.radial_expansion_01 = std::pow(sat, 0.75f);
    protection_state_.radial_expansion_mm = lerpf(12.0f, 19.5f, protection_state_.radial_expansion_01);
    protection_state_.tss_risk_01 = clamp01(
        0.25f * smoothstep01(4.0f, 6.5f, protection_state_.wear_hours)
        + 0.75f * smoothstep01(6.5f, 8.2f, protection_state_.wear_hours));
    protection_state_.tss_alert_active = (protection_state_.wear_hours >= 7.5f);
    protection_state_.supine_back_leak_risk_01 = smoothstep01(0.88f, 1.0f, sat) * 0.45f;
    protection_state_.athletic_inversion_security_01 = 0.88f * (1.0f - 0.5f * smoothstep01(0.85f, 1.0f, sat));
  } else if (prod == SanitaryProductKind::MenstrualCup) {
    protection_state_.tss_risk_01 = 0.02f * smoothstep01(10.0f, 16.0f, protection_state_.wear_hours);
    protection_state_.rim_seal_integrity_01 = (sat < 0.95f) ? 1.0f : 0.45f;
    protection_state_.supine_back_leak_risk_01 = smoothstep01(0.95f, 1.0f, sat);
    protection_state_.athletic_inversion_security_01 = (sat < 0.95f) ? 0.99f : 0.35f;
  } else if (prod == SanitaryProductKind::SanitaryPad) {
    const float sup_w = (posture_ == MenstrualPosture::SupineSleeping) ? 1.0f : 0.25f;
    protection_state_.supine_back_leak_risk_01 = clamp01(sup_w * smoothstep01(0.70f, 0.96f, sat));
    protection_state_.athletic_inversion_security_01 = config_.wearing_swimsuit ? 0.12f : 0.42f;
  } else {
    protection_state_.supine_back_leak_risk_01 = cycle_state_.is_menstruating ? 0.85f : 0.0f;
    protection_state_.athletic_inversion_security_01 = 0.0f;
  }

  const float wear_frac = (protection_state_.recommended_max_wear_hours > 0.0f)
      ? clamp01(protection_state_.wear_hours / protection_state_.recommended_max_wear_hours) : 0.0f;
  const float cloth_u = clamp01(static_cast<float>(underwear_soiled_ml_d_) / 1.5f);
  const float film_u = clamp01(static_cast<float>(perineal_surface_film_ml_d_) / 0.5f);
  const float unprot = (prod == SanitaryProductKind::None && cycle_state_.is_menstruating) ? 0.78f : 0.0f;

  protection_state_.hygiene_discomfort_01 = clamp01(std::max({
      0.75f * sat * sat + 0.25f * wear_frac, 0.85f * cloth_u, 0.65f * film_u,
      unprot, protection_state_.tss_risk_01, 0.55f * cycle_state_.cramping_intensity_01}));
  protection_state_.change_urgency_01 = clamp01(std::max({
      smoothstep01(0.60f, 0.94f, sat), 0.88f * smoothstep01(0.75f, 1.10f, wear_frac),
      protection_state_.tss_alert_active ? 0.96f : protection_state_.tss_risk_01, 0.92f * cloth_u, unprot}));

  MenstrualHygieneActionIntent intent = MenstrualHygieneActionIntent::None;
  if (!cycle_state_.cycle_active && underwear_soiled_ml_d_ <= 0.05 && perineal_surface_film_ml_d_ <= 0.05) {
    intent = MenstrualHygieneActionIntent::None;
  } else if (prod == SanitaryProductKind::Tampon && (protection_state_.tss_alert_active || protection_state_.wear_hours >= 7.5f)) {
    intent = MenstrualHygieneActionIntent::ChangePadOrTampon;
  } else if (underwear_soiled_ml_d_ >= 0.35) {
    intent = MenstrualHygieneActionIntent::ChangeSoiledUnderwear;
  } else if (prod == SanitaryProductKind::MenstrualCup &&
             (sat >= 0.80f || protection_state_.wear_hours >= protection_state_.recommended_max_wear_hours)) {
    intent = MenstrualHygieneActionIntent::EmptyAndRinseCup;
  } else if ((prod == SanitaryProductKind::SanitaryPad || prod == SanitaryProductKind::Tampon) &&
             (sat >= 0.78f || protection_state_.wear_hours >= protection_state_.recommended_max_wear_hours || protection_state_.is_leaking)) {
    intent = MenstrualHygieneActionIntent::ChangePadOrTampon;
  } else if (prod == SanitaryProductKind::None && cycle_state_.is_menstruating && cycle_state_.instantaneous_shed_rate_ml_day > 0.5f) {
    intent = MenstrualHygieneActionIntent::ChangePadOrTampon;
  } else if (perineal_surface_film_ml_d_ >= 0.25) {
    intent = MenstrualHygieneActionIntent::WashPerinealArea;
  } else if (gravity_gush_active_ || sat >= 0.55f ||
             (cycle_state_.is_menstruating && prod != SanitaryProductKind::None && protection_state_.wear_hours >= 3.5f)) {
    intent = MenstrualHygieneActionIntent::CheckProtection;
  } else if (cycle_state_.cramping_intensity_01 >= 0.62f) {
    intent = MenstrualHygieneActionIntent::TakeRestForCramps;
  }
  protection_state_.recommended_intent = intent;
}

MenstrualStepBridgeReport MenstrualCycleSession::step(
    float dt_s, bs::physics::BioFluidSolver* fluid_solver, bs::physics::BioFluidEmitter* emitter_out,
    bs::physics::ClothWettingSolver* wetting_solver, bs::physics::ClothResidueSoilingSystem* soiling_solver,
    const std::array<float, 3>* custom_pelvis_world_offset_m) {
  MenstrualStepBridgeReport rep{};
  if (!std::isfinite(dt_s) || dt_s <= 0.0f) {
    rep.fluid_linear_rgb = outflow_state_.fluid_linear_rgb;
    rep.intent = protection_state_.recommended_intent;
    return rep;
  }

  const double total_dt = static_cast<double>(dt_s);
  double remaining = total_dt, cloth_leak_ml = 0.0, ext_fluid_ml = 0.0, shed_ml = 0.0, abs_ml = 0.0;
  const SanitizedCycleParams p = sanitize_params(genome_, config_);

  while (remaining > 1.0e-12) {
    const double cur_off = wrap_cycle_elapsed_days(cycle_elapsed_s_ / kSecondsPerDayD, p.cycle_len_days);
    const bool near_menses = (cur_off < static_cast<double>(p.menses_days) + 0.15) ||
                             (uterine_cavity_ml_d_ > 1.0e-5) || (vaginal_fornix_pool_ml_d_ > 1.0e-5);
    double max_sub = 3600.0;
    if (gravity_gush_active_) max_sub = 1.0;
    else if (near_menses) max_sub = (remaining <= 60.0) ? remaining : 600.0;
    const double sub = std::min(remaining, max_sub);
    advance_substep_internal(sub, cloth_leak_ml, ext_fluid_ml, shed_ml, abs_ml);
    remaining -= sub;
  }

  refresh_all_derived_states();
  rep.dt_s = dt_s;
  rep.shed_delta_ml = shed_ml;
  rep.absorbed_delta_ml = abs_ml;
  rep.leaked_to_cloth_delta_ml = cloth_leak_ml;
  rep.leaked_to_fluid_delta_ml = ext_fluid_ml;
  rep.fluid_linear_rgb = outflow_state_.fluid_linear_rgb;
  rep.intent = protection_state_.recommended_intent;

  // Couple cloth leaks into `ClothWettingSolver` and `ClothResidueSoilingSystem`.
  if (cloth_leak_ml > 1.0e-9) {
    const float vol_m3 = static_cast<float>(cloth_leak_ml * kMlToM3D);
    const float dep_r = std::max(0.005f, finite_or(config_.cloth_deposit_radius_m, 0.032f));
    const std::array<float, 3> target = config_.cloth_gusset_target_m;

    if (wetting_solver != nullptr && wetting_solver->vertex_count() > 0u) {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      const uint32_t sp_id = kCatalogSpeciesOffset + static_cast<uint32_t>(bs::BioFluidKind::MenstrualFluid);
      auto rheo = bs::physics::make_biofluid_rheology_from_kind(bs::BioFluidKind::MenstrualFluid, sp_id, cycle_state_.biofluid_state_mod);
#else
      const uint32_t sp_id = kCatalogSpeciesOffset + static_cast<uint32_t>(bs::BioFluidKind::BloodVenous);
      auto rheo = bs::physics::make_biofluid_rheology_from_kind(bs::BioFluidKind::BloodVenous, sp_id, cycle_state_.biofluid_state_mod);
#endif
      rheo.viscosity_zero_pa_s = outflow_state_.viscosity_zero_shear_pa_s;
      rheo.viscosity_inf_pa_s = outflow_state_.viscosity_high_shear_mpa_s * 1.0e-3f;
      rheo.carreau_lambda_s = lerpf(2.4f, 4.6f, clamp01(0.55f * outflow_state_.oxidation_01 + 0.45f * outflow_state_.clot_probability_01));
      rheo.carreau_power_n = lerpf(0.46f, 0.36f, outflow_state_.clot_probability_01);
      rheo.extensional_relaxation_s = clampf(0.08f + 0.18f * outflow_state_.clot_probability_01, 0.05f, 0.32f);
      bs::physics::ClothLiquidOpticsProps opt{1.384f, outflow_state_.fluid_linear_rgb};
      wetting_solver->register_rheology(rheo, opt);
      rep.deposited_to_wetting_solver = wetting_solver->deposit_at_point(target, dep_r, vol_m3, sp_id);
    }

    if (soiling_solver != nullptr && soiling_solver->vertex_count() > 0u) {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
      rep.deposited_to_soiling_solver = soiling_solver->deposit_biofluid_patch(
          target, dep_r, vol_m3, bs::BioFluidKind::MenstrualFluid, cycle_state_.biofluid_state_mod);
#else
      const float stroma = clamp01(outflow_state_.endometrial_stroma_fraction_01);
      const float hb_w = clampf(0.66f - 0.14f * stroma, 0.50f, 0.72f);
      const float muc_w = clampf(0.28f + 0.14f * stroma, 0.22f, 0.42f);
      const std::array<float, bs::physics::kClothResidueMassChannelCount> w{
          std::max(0.02f, 1.0f - hb_w - muc_w), 0.0f, muc_w, hb_w, 0.0f, 0.0f, 0.0f};
      rep.deposited_to_soiling_solver = soiling_solver->deposit_solution_patch(
          target, dep_r, vol_m3, 1050.0f, 0.175f + 0.040f * stroma, w, 0.56f, 0.45f);
#endif
    }
  } else if (soiling_solver != nullptr && soiling_solver->vertex_count() > 0u) {
    soiling_solver->advance_oxidation_hours(static_cast<float>(total_dt / kSecondsPerHourD));
  }

  // Edition-guarded intimate 3D `BioFluidEmitter` and `BioFluidSolver` emission bridge.
  const std::array<float, 3> pelvis_off = (custom_pelvis_world_offset_m != nullptr)
      ? *custom_pelvis_world_offset_m : std::array<float, 3>{0.0f, 0.0f, 0.0f};
  if (emitter_out != nullptr) {
    bs::physics::BioFluidRheology rheo{};
    if (populate_menstrual_biofluid_emitter(*this, *emitter_out, &rheo, pelvis_off) && fluid_solver != nullptr) {
      fluid_solver->register_rheology(rheo);
    }
  }

#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (fluid_solver != nullptr && ext_fluid_ml > 1.0e-9) {
    const MenstrualOutflowAnatomyAnchor anchor = evaluate_menstrual_outflow_anatomy_anchor(genome_, posture_, pelvis_off);
    if (anchor.valid) {
      const uint32_t sp_id = kCatalogSpeciesOffset + static_cast<uint32_t>(bs::BioFluidKind::MenstrualFluid);
      auto rheo = bs::physics::make_biofluid_rheology_from_kind(bs::BioFluidKind::MenstrualFluid, sp_id, cycle_state_.biofluid_state_mod);
      rheo.viscosity_zero_pa_s = outflow_state_.viscosity_zero_shear_pa_s;
      rheo.viscosity_inf_pa_s = outflow_state_.viscosity_high_shear_mpa_s * 1.0e-3f;
      rheo.carreau_lambda_s = lerpf(2.4f, 4.6f, clamp01(0.55f * outflow_state_.oxidation_01 + 0.45f * outflow_state_.clot_probability_01));
      rheo.carreau_power_n = lerpf(0.46f, 0.36f, outflow_state_.clot_probability_01);
      rheo.extensional_relaxation_s = clampf(0.08f + 0.18f * outflow_state_.clot_probability_01, 0.05f, 0.32f);
      fluid_solver->register_rheology(rheo);
      const float spd = outflow_state_.gravity_gush_active ? 0.14f : 0.04f;
      fluid_solver->add_particle(anchor.introitus_origin_m,
          {anchor.outflow_direction[0] * spd, anchor.outflow_direction[1] * spd, anchor.outflow_direction[2] * spd},
          static_cast<float>(ext_fluid_ml * kMlToM3D), sp_id);
      rep.emitted_to_biofluid_solver = true;
    }
  }
#else
  (void)fluid_solver;
#endif
  return rep;
}

MenstrualStepBridgeReport MenstrualCycleSession::fast_forward_hours(
    float hours, bs::physics::BioFluidSolver* fluid_solver, bs::physics::BioFluidEmitter* emitter_out,
    bs::physics::ClothWettingSolver* wetting_solver, bs::physics::ClothResidueSoilingSystem* soiling_solver,
    const std::array<float, 3>* custom_pelvis_world_offset_m) {
  if (!std::isfinite(hours) || hours <= 0.0f) {
    MenstrualStepBridgeReport rep{};
    rep.fluid_linear_rgb = outflow_state_.fluid_linear_rgb;
    rep.intent = protection_state_.recommended_intent;
    return rep;
  }
  return step(hours * 3600.0f, fluid_solver, emitter_out, wetting_solver, soiling_solver, custom_pelvis_world_offset_m);
}

void MenstrualCycleSession::sync_to_genome(BodyGenome& genome) const noexcept {
  if (!cycle_state_.cycle_active) { genome.physiology.menstrual_cycle_day = 0.0; return; }
  genome.physiology.menstrual_cycle_day = static_cast<double>(cycle_state_.cycle_day);
  genome.physiology.core_temperature_c = 36.85 + static_cast<double>(cycle_state_.basal_body_temp_c - 36.35f);
}

MenstrualMassLedger MenstrualCycleSession::mass_ledger() const noexcept {
  MenstrualMassLedger m{};
  m.total_shed_from_endometrium_ml = total_shed_ml_d_;
  m.uterine_cavity_ml = uterine_cavity_ml_d_;
  m.vaginal_fornix_pool_ml = vaginal_fornix_pool_ml_d_;
  m.perineal_surface_film_ml = perineal_surface_film_ml_d_;
  m.absorbed_in_active_product_ml = absorbed_active_ml_d_;
  m.discarded_with_changed_products_ml = discarded_ml_d_;
  m.washed_away_ml = washed_ml_d_;
  m.leaked_to_cloth_ml = leaked_cloth_ml_d_;
  m.leaked_to_external_fluid_ml = leaked_external_ml_d_;
  m.total_accounted_ml = m.uterine_cavity_ml + m.vaginal_fornix_pool_ml + m.perineal_surface_film_ml
      + m.absorbed_in_active_product_ml + m.discarded_with_changed_products_ml + m.washed_away_ml
      + m.leaked_to_cloth_ml + m.leaked_to_external_fluid_ml;
  m.conservation_error_ml = m.total_accounted_ml - m.total_shed_from_endometrium_ml;
  return m;
}

// ============================================================================
// 4. Live Free-Function Bridges
// ============================================================================

bool populate_menstrual_biofluid_emitter(
    const MenstrualCycleSession& session, bs::physics::BioFluidEmitter& emitter,
    bs::physics::BioFluidRheology* rheology_out, const std::array<float, 3>& pelvis_world_offset_m) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const MenstrualCycleState& cyc = session.cycle_state();
  const MenstrualOutflowState& out = session.outflow_state();
  const MenstrualOutflowAnatomyAnchor anchor =
      evaluate_menstrual_outflow_anatomy_anchor(session.genome(), out.posture, pelvis_world_offset_m);
  const uint32_t sp_id = kCatalogSpeciesOffset + static_cast<uint32_t>(bs::BioFluidKind::MenstrualFluid);
  emitter.species_id = sp_id;
  emitter.radius_m = 0.0028f;
  emitter.position = anchor.introitus_origin_m;
  emitter.direction = anchor.outflow_direction;
  if (!anchor.valid || !cyc.cycle_active || out.external_leak_rate_ml_s <= 1.0e-7f) {
    emitter.flow_rate_ml_s = 0.0f; emitter.initial_speed_m_s = 0.0f; emitter.active = false;
    return false;
  }
  emitter.flow_rate_ml_s = out.external_leak_rate_ml_s;
  emitter.initial_speed_m_s = out.gravity_gush_active ? 0.14f : 0.035f;
  emitter.active = true;
  if (rheology_out != nullptr) {
    *rheology_out = bs::physics::make_biofluid_rheology_from_kind(bs::BioFluidKind::MenstrualFluid, sp_id, cyc.biofluid_state_mod);
    rheology_out->viscosity_zero_pa_s = out.viscosity_zero_shear_pa_s;
    rheology_out->viscosity_inf_pa_s = out.viscosity_high_shear_mpa_s * 1.0e-3f;
    rheology_out->carreau_lambda_s = lerpf(2.4f, 4.6f, clamp01(0.55f * out.oxidation_01 + 0.45f * out.clot_probability_01));
    rheology_out->carreau_power_n = lerpf(0.46f, 0.36f, out.clot_probability_01);
    rheology_out->extensional_relaxation_s = clampf(0.08f + 0.18f * out.clot_probability_01, 0.05f, 0.32f);
  }
  return true;
#else
  (void)session; (void)rheology_out; (void)pelvis_world_offset_m;
  emitter.position = {0.0f, 0.0f, 0.0f}; emitter.direction = {0.0f, -1.0f, 0.0f};
  emitter.flow_rate_ml_s = 0.0f; emitter.initial_speed_m_s = 0.0f; emitter.active = false;
  return false;
#endif
}

MenstrualStepBridgeReport step_menstrual_outflow_and_cloth(
    MenstrualCycleSession& session, float dt_s, bs::physics::BioFluidSolver* fluid_solver,
    bs::physics::BioFluidEmitter* emitter_out, bs::physics::ClothWettingSolver* wetting_solver,
    bs::physics::ClothResidueSoilingSystem* soiling_solver,
    const std::array<float, 3>* custom_pelvis_world_offset_m) {
  return session.step(dt_s, fluid_solver, emitter_out, wetting_solver, soiling_solver, custom_pelvis_world_offset_m);
}

}  // namespace bs::physiology
