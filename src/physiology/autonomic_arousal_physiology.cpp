// SPDX-License-Identifier: AGPL-3.0-only
#include "physiology/autonomic_arousal_physiology.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#include "core/parallel_for.h"

namespace bs::physiology {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

// Note: Intentionally NO unary negation operator on Vec3 (repo convention).
inline Vec3 add3(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 sub3(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 scale3(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float len3(Vec3 a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(Vec3 a, Vec3 fallback) noexcept {
  const float l = len3(a);
  if (!std::isfinite(l) || l < 1e-8f) return fallback;
  return scale3(a, 1.0f / l);
}

inline bool is_finite3(Vec3 v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline Vec3 load3(const std::vector<float>& buf, size_t idx) noexcept {
  return {buf[idx * 3u + 0u], buf[idx * 3u + 1u], buf[idx * 3u + 2u]};
}
inline void store3(std::vector<float>& buf, size_t idx, Vec3 v) noexcept {
  buf[idx * 3u + 0u] = v.x;
  buf[idx * 3u + 1u] = v.y;
  buf[idx * 3u + 2u] = v.z;
}

inline float clampf(float v, float lo, float hi) noexcept {
  if (!std::isfinite(v)) return lo;
  return std::clamp(v, lo, hi);
}

inline float clamp01(float v) noexcept {
  return clampf(v, 0.0f, 1.0f);
}

inline float lerpf(float a, float b, float t) noexcept {
  return a + (b - a) * clamp01(t);
}

inline float smoothstep01(float e0, float e1, float x) noexcept {
  const float denom = (std::fabs(e1 - e0) < 1e-6f) ? ((e1 >= e0) ? 1e-6f : -1e-6f) : (e1 - e0);
  const float t = clamp01((x - e0) / denom);
  return t * t * (3.0f - 2.0f * t);
}

inline float step_exp_filter(float cur, float target, float dt_s, float tau_rise_s, float tau_decay_s) noexcept {
  if (dt_s <= 0.0f) return clamp01(cur);
  const float tau = (target >= cur) ? std::max(0.25f, tau_rise_s) : std::max(0.25f, tau_decay_s);
  const float alpha = 1.0f - std::exp(-dt_s / tau);
  return clamp01(cur + (target - cur) * alpha);
}

struct SanitizedInputs {
  float arousal = 0.0f;
  float duration_s = 0.0f;
  float decay_s = 0.0f;
  float ambient_c = 22.0f;
  float tactile_nipple = 0.0f;
  float age_years = 23.0f;
  float age_01 = 0.0f;
  float meno_01 = 0.0f;
  float estrogen_01 = 0.85f;
  float hydration_01 = 0.70f;
  bool is_male = false;
  float cold_target = 0.0f;
};

SanitizedInputs sanitize_inputs(const AutonomicArousalInput& in) noexcept {
  SanitizedInputs s{};
  s.arousal = clamp01(in.arousal_01);
  s.duration_s = clampf(in.arousal_duration_s, 0.0f, 7200.0f);
  s.decay_s = clampf(in.post_stimulus_decay_s, 0.0f, 7200.0f);
  s.ambient_c = clampf(in.ambient_temp_c, 5.0f, 40.0f);
  s.tactile_nipple = clamp01(in.tactile_nipple_stimulus_01);
  s.age_years = clampf(in.age_years, 18.0f, 95.0f);
  s.age_01 = clamp01((s.age_years - 22.0f) / 68.0f);
  s.hydration_01 = clamp01(in.hydration_01);
  s.is_male = (in.sex == BiologicalSex::Male);

  // Smooth logistic adult menopausal transition centered at 51.0y (Burger 2002; matches biofluid_secretion_physiology).
  s.meno_01 = s.is_male ? 0.0f : (1.0f / (1.0f + std::exp(-(s.age_years - 51.0f) / 2.2f)));

  if (std::isfinite(in.estrogen_level_01) && in.estrogen_level_01 >= 0.0f) {
    s.estrogen_01 = clamp01(in.estrogen_level_01);
  } else if (s.is_male) {
    s.estrogen_01 = clampf(0.18f * (1.0f - 0.16f * s.age_01), 0.10f, 0.22f);
  } else {
    const float pre_fade = 1.0f - 0.14f * clamp01((s.age_years - 32.0f) / 19.0f);
    const float pre_estro = clamp01(0.88f * pre_fade);
    const float post_estro = clampf(0.18f - 0.06f * clamp01((s.age_years - 55.0f) / 35.0f), 0.10f, 0.22f);
    s.estrogen_01 = lerpf(pre_estro, post_estro, s.meno_01);
  }

  // Ambient cold smooth-muscle & piloerection drive ramps smoothly below 21.0 C down to 7.0 C.
  const float u_cold = clamp01((21.0f - s.ambient_c) / 14.0f);
  s.cold_target = u_cold * u_cold * (3.0f - 2.0f * u_cold);
  return s;
}

AutonomicArousalInput resolve_genome_input(
    const BodyGenome& genome,
    const AutonomicArousalInput& in) noexcept {
  AutonomicArousalInput merged = in;
  merged.sex = genome.sex;
  // Use genome.age_years when caller left the default 23.0f in `in` while customizing `genome`.
  const bool in_is_default_age = (std::fabs(in.age_years - 23.0f) < 1e-4f);
  const bool genome_custom_age = (std::fabs(genome.age_years - 23.0) > 1e-4);
  if (in_is_default_age && genome_custom_age) {
    merged.age_years = static_cast<float>(genome.age_years);
  }
  merged.age_years = clampf(merged.age_years, 18.0f, 95.0f);
  return merged;
}

struct CompartmentLevels {
  float cold_reflex = 0.0f;
  float tactile_reflex = 0.0f;
  float arousal_nipple = 0.0f;
  float cardio_fast = 0.0f;
  float cardio_slow = 0.0f;
  float flush_fast = 0.0f;
  float flush_slow = 0.0f;
  float mammary_fast = 0.0f;
  float mammary_slow = 0.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  float pelvic_fast = 0.0f;
  float pelvic_slow = 0.0f;
#endif
};

// Coupled Masters & Johnson 4-phase (Excitement -> Plateau -> Orgasm -> Resolution) ODE derivative.
// Upstream arterial inflow accelerates downstream venous pooling during excitation/plateau and
// opens biphasic venous drainage once arterial drive collapses during resolution.
inline CompartmentLevels eval_cascade_rhs(
    const CompartmentLevels& c,
    const SanitizedInputs& s,
    float target_arousal) noexcept {
  auto rate = [](float cur, float tgt, float tau_r, float tau_d, float upstream) noexcept -> float {
    const float diff = tgt - cur;
    const float up = clamp01(upstream);
    if (diff >= 0.0f) {
      return diff / std::max(1.0f, tau_r / (0.88f + 0.24f * up));
    }
    return diff / std::max(1.0f, tau_d * (0.88f + 0.12f * up));
  };
  CompartmentLevels d{};
  d.arousal_nipple = rate(c.arousal_nipple, target_arousal, 35.0f, 110.0f, 0.50f);
  d.cardio_fast = rate(c.cardio_fast, target_arousal, 28.0f + 14.0f * s.age_01, 65.0f, 0.50f);
  d.cardio_slow = rate(c.cardio_slow, target_arousal, 420.0f + 120.0f * s.age_01, 220.0f, c.cardio_fast);
  d.flush_fast = rate(c.flush_fast, target_arousal, 75.0f + 25.0f * s.age_01, 120.0f, c.cardio_fast);
  d.flush_slow = rate(c.flush_slow, target_arousal, 540.0f + 140.0f * s.age_01, 300.0f, c.flush_fast);
  d.mammary_fast = rate(c.mammary_fast, target_arousal, 160.0f + 40.0f * s.age_01, 180.0f, c.cardio_fast);
  d.mammary_slow = rate(c.mammary_slow, target_arousal, 780.0f + 180.0f * s.age_01, 480.0f, c.mammary_fast);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  d.pelvic_fast = rate(c.pelvic_fast, target_arousal, 22.0f + 33.0f * s.meno_01, 150.0f, 0.50f);
  d.pelvic_slow = rate(c.pelvic_slow, target_arousal, 480.0f + 180.0f * s.meno_01, 420.0f, c.pelvic_fast);
#endif
  return d;
}

inline CompartmentLevels add_scaled_compartments(
    const CompartmentLevels& a,
    const CompartmentLevels& b,
    float s) noexcept {
  CompartmentLevels r = a;
  r.arousal_nipple += b.arousal_nipple * s;
  r.cardio_fast += b.cardio_fast * s;
  r.cardio_slow += b.cardio_slow * s;
  r.flush_fast += b.flush_fast * s;
  r.flush_slow += b.flush_slow * s;
  r.mammary_fast += b.mammary_fast * s;
  r.mammary_slow += b.mammary_slow * s;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  r.pelvic_fast += b.pelvic_fast * s;
  r.pelvic_slow += b.pelvic_slow * s;
#endif
  return r;
}

// Fast-forward adaptive-substep 4th-order Runge-Kutta (RK4) integrator shared identically by
// live `step(in, dt_s)` and stateless time-skip `evaluate_autonomic_arousal_physiology(in)`.
// Simulates 60-120 minutes of sustained arousal in < 0.05 ms with < 1e-6 trajectory parity.
void integrate_cascade_rk4(
    CompartmentLevels& c,
    const SanitizedInputs& s,
    float total_dt_s,
    float target_arousal) noexcept {
  if (total_dt_s <= 0.0f) return;
  const bool all_zero = (c.arousal_nipple <= 0.0f && c.cardio_fast <= 0.0f && c.cardio_slow <= 0.0f &&
                         c.flush_fast <= 0.0f && c.flush_slow <= 0.0f &&
                         c.mammary_fast <= 0.0f && c.mammary_slow <= 0.0f
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
                         && c.pelvic_fast <= 0.0f && c.pelvic_slow <= 0.0f
#endif
  );
  if (target_arousal <= 0.0f && all_zero) return;

  constexpr float kMaxRk4StepS = 2.5f;
  const int n_steps = std::max(1, static_cast<int>(std::ceil(total_dt_s / kMaxRk4StepS)));
  const float h = total_dt_s / static_cast<float>(n_steps);
  const float h_half = 0.5f * h;
  const float h_sixth = h / 6.0f;

  for (int step_i = 0; step_i < n_steps; ++step_i) {
    const CompartmentLevels k1 = eval_cascade_rhs(c, s, target_arousal);
    const CompartmentLevels k2 = eval_cascade_rhs(add_scaled_compartments(c, k1, h_half), s, target_arousal);
    const CompartmentLevels k3 = eval_cascade_rhs(add_scaled_compartments(c, k2, h_half), s, target_arousal);
    const CompartmentLevels k4 = eval_cascade_rhs(add_scaled_compartments(c, k3, h), s, target_arousal);

    auto adv = [&](float& x, float d1, float d2, float d3, float d4) noexcept {
      x = clamp01(x + h_sixth * (d1 + 2.0f * d2 + 2.0f * d3 + d4));
    };
    adv(c.arousal_nipple, k1.arousal_nipple, k2.arousal_nipple, k3.arousal_nipple, k4.arousal_nipple);
    adv(c.cardio_fast, k1.cardio_fast, k2.cardio_fast, k3.cardio_fast, k4.cardio_fast);
    adv(c.cardio_slow, k1.cardio_slow, k2.cardio_slow, k3.cardio_slow, k4.cardio_slow);
    adv(c.flush_fast, k1.flush_fast, k2.flush_fast, k3.flush_fast, k4.flush_fast);
    adv(c.flush_slow, k1.flush_slow, k2.flush_slow, k3.flush_slow, k4.flush_slow);
    adv(c.mammary_fast, k1.mammary_fast, k2.mammary_fast, k3.mammary_fast, k4.mammary_fast);
    adv(c.mammary_slow, k1.mammary_slow, k2.mammary_slow, k3.mammary_slow, k4.mammary_slow);
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    adv(c.pelvic_fast, k1.pelvic_fast, k2.pelvic_fast, k3.pelvic_fast, k4.pelvic_fast);
    adv(c.pelvic_slow, k1.pelvic_slow, k2.pelvic_slow, k3.pelvic_slow, k4.pelvic_slow);
#endif
  }
}

AutonomicArousalSnapshot compose_snapshot(
    const SanitizedInputs& s,
    const CompartmentLevels& c) noexcept {
  AutonomicArousalSnapshot out{};
  out.evaluated_age_years = s.age_years;
  out.resolved_estrogen_01 = s.estrogen_01;
  out.menopausal_index_01 = s.meno_01;
  out.effective_hydration_01 = s.hydration_01;

  const float hyd_gate = 0.72f + 0.28f * s.hydration_01;
  const float cardio_age = clampf(1.0f - 0.26f * s.age_01, 0.68f, 1.0f);
  const float sm_age = clampf(1.0f - 0.18f * s.age_01, 0.78f, 1.0f);
  const float warm_gate = smoothstep01(8.0f, 20.0f, s.ambient_c);

  // 1. Cardiovascular & Cutaneous Vasomotor Flush (BOTH editions)
  // Smooth continuous 4-phase Masters & Johnson orgasmic-peak surge emerging from sustained plateau.
  const float cardio_drive = clamp01(0.62f * c.cardio_fast + 0.38f * c.cardio_slow);
  const float flush_drive = clamp01(0.45f * c.flush_fast + 0.55f * c.flush_slow);
  const float plateau_depth = clamp01(0.50f * c.cardio_slow + 0.50f * c.flush_slow);
  const float orgasm_peak_01 =
      smoothstep01(0.72f, 0.95f, c.cardio_fast) * smoothstep01(0.52f, 0.84f, plateau_depth);
  const float cold_pressor = s.cold_target * (1.0f - 0.60f * cardio_drive);

  // Cold causes mild sympathetic vasoconstriction and slight pressor tone, NEVER sexual flush.
  out.vasomotor.cold_piloerection_01 = clamp01(c.cold_reflex * (1.0f - 0.25f * flush_drive));
  out.vasomotor.cutaneous_vasoconstriction_01 = clamp01(c.cold_reflex * (1.0f - 0.70f * flush_drive));

  out.vasomotor.hr_delta_bpm = clampf(
      (52.0f * std::pow(cardio_drive, 0.92f) + 3.5f * orgasm_peak_01) * cardio_age * (0.90f + 0.10f * hyd_gate) +
          3.0f * cold_pressor,
      0.0f, 55.0f);
  out.vasomotor.systolic_delta_mmhg = clampf(
      (37.5f * std::pow(cardio_drive, 0.95f) + 3.0f * orgasm_peak_01) * (0.92f + 0.08f * s.age_01) +
          4.0f * cold_pressor,
      0.0f, 40.0f);
  out.vasomotor.diastolic_delta_mmhg = clampf(
      20.5f * std::pow(cardio_drive, 0.98f) + 1.8f * orgasm_peak_01 + 2.5f * cold_pressor,
      0.0f, 22.0f);
  out.vasomotor.respiratory_rate_delta_bpm = clampf(
      (13.0f * std::pow(cardio_drive, 1.02f) + 1.2f * orgasm_peak_01) * (0.88f + 0.12f * cardio_age),
      0.0f, 14.0f);

  // Cutaneous vasomotor flush (epigastric -> anterior thoracic/decolletage -> neck -> malar cheek -> areola).
  // Estrogen sensitizes cutaneous vasodilatory reactivity; cold ambient vasoconstriction suppresses flush.
  const float flush_eff = clamp01(
      (flush_drive + 0.06f * orgasm_peak_01) * (0.56f + 0.44f * s.estrogen_01) * hyd_gate *
      (0.35f + 0.65f * warm_gate));
  out.vasomotor.chest_decolletage_flush_01 = clamp01(0.95f * std::pow(flush_eff, 0.92f));
  out.vasomotor.neck_flush_01 = clamp01(0.82f * std::pow(flush_eff, 1.02f));
  out.vasomotor.cheek_facial_flush_01 = clamp01(0.76f * std::pow(flush_eff, 1.04f));
  out.vasomotor.areola_hyperemia_01 = clamp01(
      0.94f * std::pow(flush_eff, 0.88f) + 0.14f * c.tactile_reflex * warm_gate);

  out.vasomotor.skin_temp_delta_c = clampf(
      0.90f * std::pow(flush_eff, 0.92f) * (0.65f + 0.35f * warm_gate),
      0.0f, 0.90f);

  const float sweat_temp_gate = smoothstep01(14.0f, 24.0f, s.ambient_c);
  const float heat_assist = clamp01((s.ambient_c - 24.0f) / 16.0f);
  out.vasomotor.eccrine_sweat_boost_01 = clamp01(
      ((0.76f * std::pow(flush_drive, 1.08f) + 0.10f * orgasm_peak_01) * sweat_temp_gate +
       0.20f * heat_assist * cardio_drive) *
      hyd_gate * (1.0f - 0.18f * s.age_01));

  // 2. Nipple-Areolar Smooth-Muscle Reflex & Sustained Mammary Venous Engorgement (BOTH editions)
  // Dual-pathway probabilistic union: ambient cold OR tactile stimulus OR autonomic arousal.
  const float p_cold = clamp01(0.96f * c.cold_reflex);
  const float p_tact = clamp01(0.94f * c.tactile_reflex);
  const float p_arous = clamp01(0.94f * c.arousal_nipple * (0.72f + 0.28f * s.estrogen_01));
  const float combined_erect = clamp01(
      (1.0f - (1.0f - p_cold) * (1.0f - p_tact) * (1.0f - p_arous)) * sm_age);

  const float mammary_drive = clamp01(0.30f * c.mammary_fast + 0.70f * c.mammary_slow);
  const float sex_mam_scale = s.is_male ? 0.06f : 1.0f;
  // Postmenopausal fibroglandular involution & reduced vascular compliance attenuate venous volume gain.
  const float estro_mam_scale = 0.28f + 0.72f * std::pow(s.estrogen_01, 0.85f);
  const float engorge_eff = clamp01(
      (mammary_drive + 0.05f * orgasm_peak_01) * estro_mam_scale * hyd_gate * sex_mam_scale);

  out.mammary.nipple_erection_01 = combined_erect;
  out.mammary.nipple_projection_delta_mm = clampf(5.5f * combined_erect, 0.0f, 5.5f);

  // Radial smooth-muscle firming narrows nipple diameter toward 0.88x in cold/acute contraction,
  // while prolonged subareolar venous engorgement nudges diameter gently fuller up to 1.02x.
  const float raw_nip_diam = 1.0f - 0.12f * combined_erect + 0.10f * engorge_eff;
  out.mammary.nipple_diameter_scale = clampf(raw_nip_diam, 0.88f, 1.02f);

  const float areola_contract = clamp01(0.96f * combined_erect);
  out.mammary.areola_diameter_scale = clampf(1.0f - 0.15f * areola_contract, 0.85f, 1.00f);
  out.mammary.areola_corrugation_01 = clamp01(0.95f * std::pow(areola_contract, 0.95f));
  out.mammary.montgomery_tubercle_prominence_01 = clamp01(
      0.72f * areola_contract + 0.28f * engorge_eff);
  out.mammary.nipple_stiffness_scale = clampf(
      1.0f + 1.80f * std::pow(combined_erect, 0.95f), 1.0f, 2.8f);

  // Mammary venous engorgement: strictly driven by sustained autonomic arousal (0.0 in pure cold!).
  out.mammary.breast_volume_gain_01 = clampf(0.18f * std::pow(engorge_eff, 0.80f), 0.0f, 0.18f);
  out.mammary.breast_turgor_scale = clampf(1.0f + 0.45f * std::pow(engorge_eff, 0.88f), 1.0f, 1.45f);
  out.mammary.superficial_vein_visibility_01 = clamp01(0.96f * std::pow(engorge_eff, 0.90f));

  // 3. Pelvic & Internal Vaginal Hemodynamics (STRICTLY BS_EDITION_FULL == 1)
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  out.pelvic_physiology_enabled = true;
  if (!s.is_male) {
    out.vaginal.active = true;
    out.perineal.active = true;

    // Proximal tenting rises briskly via VIP/eNOS; distal 1/3 orgasmic platform builds across plateau.
    const float tent_raw = clamp01(0.65f * c.pelvic_fast + 0.35f * c.pelvic_slow);
    const float plat_raw = clamp01(0.40f * c.pelvic_fast + 0.60f * c.pelvic_slow);
    const float estro_pelvic = 0.34f + 0.66f * std::pow(s.estrogen_01, 0.82f);
    const float age_elast = clampf(1.0f - 0.16f * s.age_01, 0.78f, 1.0f);

    const float tent_u = clamp01(tent_raw * estro_pelvic * hyd_gate);
    const float plat_u = clamp01(plat_raw * estro_pelvic * hyd_gate);

    // Proximal 2/3 vaginal tenting / ballooning & uterine elevation
    out.vaginal.canal_length_gain_01 = clampf(0.28f * std::pow(tent_u, 0.78f), 0.0f, 0.28f);
    out.vaginal.proximal_fornix_width_gain_01 = clampf(0.35f * std::pow(tent_u, 0.76f), 0.0f, 0.35f);
    out.vaginal.uterine_cervix_elevation_mm = clampf(
        24.0f * std::pow(tent_u, 0.82f) * (0.85f + 0.15f * age_elast), 0.0f, 24.0f);

    // Distal 1/3 orgasmic platform (circumvaginal venous plexus & bulbospongiosus engorgement)
    out.vaginal.distal_wall_swelling_mm = clampf(5.5f * std::pow(plat_u, 0.76f), 0.0f, 5.5f);
    out.vaginal.distal_lumen_constriction_01 = clampf(0.32f * std::pow(plat_u, 0.82f), 0.0f, 0.32f);
    out.vaginal.rugae_engorgement_01 = clamp01(
        std::pow(plat_u, 0.80f) * (0.42f + 0.58f * s.estrogen_01));

    // Mucosal perfusion surge, warming, venous color deepening & Starling transudation drive
    out.vaginal.wall_perfusion_multiplier = clampf(
        1.0f + 3.20f * std::pow(tent_u, 0.74f), 1.0f, 4.2f);
    out.vaginal.mucosal_temp_delta_c = clampf(0.70f * std::pow(tent_u, 0.82f), 0.0f, 0.70f);

    // Pale resting pink (paler in hypoestrogenic atrophy) -> deep venous burgundy-crimson
    const float base_r = lerpf(0.86f, 0.82f, s.estrogen_01);
    const float base_g = lerpf(0.66f, 0.55f, s.estrogen_01);
    const float base_b = lerpf(0.68f, 0.57f, s.estrogen_01);
    const float color_u = std::pow(tent_u, 0.82f);
    out.vaginal.mucosal_color_rgb = {
        clamp01(lerpf(base_r, 0.44f, color_u)),
        clamp01(lerpf(base_g, 0.12f, color_u)),
        clamp01(lerpf(base_b, 0.19f, color_u)),
    };

    // Capillary transudation scales steeply with mucosal estrogenization & Starling filtration gradient
    // driven directly by vaginal submucosal capillary perfusion excess (Levin 2003).
    const float perf_excess_01 = clamp01((out.vaginal.wall_perfusion_multiplier - 1.0f) / 3.20f);
    out.vaginal.capillary_transudate_drive_01 = clamp01(
        (0.55f * std::pow(tent_u, 0.88f) + 0.45f * perf_excess_01) *
        (0.24f + 0.76f * std::pow(s.estrogen_01, 0.85f)) * hyd_gate);
    // Pubococcygeus & bulbospongiosus rhythmic myotonic tone surges sharply in late plateau / orgasm.
    out.vaginal.pelvic_floor_rhythmic_tone_01 = clamp01(
        (std::pow(plat_u, 1.08f) + 0.16f * orgasm_peak_01) * (0.76f + 0.24f * age_elast));

    // External perineal & labial vasocongestion state (corpus cavernosum, vestibular bulbs & sex skin)
    const float bulb_engorge = clamp01(plat_u + 0.06f * orgasm_peak_01 * estro_pelvic);
    out.perineal.labia_majora_parting_mm = clampf(8.0f * std::pow(tent_u, 0.82f), 0.0f, 8.0f);
    out.perineal.labia_majora_flattening_01 = clamp01(
        std::pow(tent_u, 0.88f) * (0.58f + 0.42f * age_elast));
    out.perineal.labia_minora_thickness_gain_01 = clampf(
        0.65f * std::pow(bulb_engorge, 0.78f), 0.0f, 0.65f);

    const float lab_u = std::pow(bulb_engorge, 0.82f);
    out.perineal.labia_minora_vascular_rgb = {
        clamp01(lerpf(0.79f, 0.48f, lab_u)),
        clamp01(lerpf(0.52f, 0.13f, lab_u)),
        clamp01(lerpf(0.54f, 0.20f, lab_u)),
    };

    out.perineal.clitoral_glans_tumescence_01 = clamp01(
        std::pow(tent_u, 0.76f) + 0.06f * orgasm_peak_01 * estro_pelvic);
    out.perineal.clitoral_hood_retraction_01 = clamp01(
        std::pow(bulb_engorge, 0.90f) + 0.05f * orgasm_peak_01);
    out.perineal.perineal_turgor_multiplier = clampf(
        1.0f + 1.50f * std::pow(bulb_engorge, 0.84f), 1.0f, 2.5f);
  }
#else
  out.pelvic_physiology_enabled = false;
  out.vaginal = InternalVaginalArousalState{};
  out.perineal = ExternalPerinealArousalState{};
#endif

  return out;
}

// ================================================================================================
// Deterministic, Race-Free Parallel Unit Normal Recomputation (bs::parallel_for_range)
// ================================================================================================
void recompute_mesh_normals_parallel(anatomy::ProceduralBoneMesh& mesh) {
  const size_t nv = mesh.positions.size() / 3u;
  const size_t nt = mesh.indices.size() / 3u;
  if (nv == 0u) return;

  if (mesh.normals.size() != nv * 3u) {
    mesh.normals.assign(nv * 3u, 0.0f);
    for (size_t i = 0u; i < nv; ++i) mesh.normals[i * 3u + 2u] = 1.0f;
  }
  if (nt == 0u) {
    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) store3(mesh.normals, i, norm3(load3(mesh.normals, i), {0.0f, 0.0f, 1.0f}));
    }, 256u);
    return;
  }

  // 1. Compute per-triangle area-weighted face normals in parallel.
  std::vector<Vec3> face_nrms(nt);
  bs::parallel_for_range(0u, nt, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const uint32_t i0 = mesh.indices[t * 3u + 0u], i1 = mesh.indices[t * 3u + 1u], i2 = mesh.indices[t * 3u + 2u];
      if (i0 >= nv || i1 >= nv || i2 >= nv) {
        face_nrms[t] = {0.0f, 0.0f, 0.0f};
        continue;
      }
      const Vec3 fn = cross3(sub3(load3(mesh.positions, i1), load3(mesh.positions, i0)),
                             sub3(load3(mesh.positions, i2), load3(mesh.positions, i0)));
      face_nrms[t] = is_finite3(fn) ? fn : Vec3{0.0f, 0.0f, 0.0f};
    }
  }, 256u);

  // 2. Build linear O(V + T) vertex-to-triangle CSR adjacency so vertex normal sum is 100% race-free.
  std::vector<uint32_t> counts(nv, 0u);
  for (size_t t = 0u; t < nt; ++t) {
    for (size_t k = 0u; k < 3u; ++k) {
      const uint32_t vi = mesh.indices[t * 3u + k];
      if (vi < nv) ++counts[vi];
    }
  }
  std::vector<uint32_t> offsets(nv + 1u, 0u);
  for (size_t i = 0u; i < nv; ++i) offsets[i + 1u] = offsets[i] + counts[i];
  std::vector<uint32_t> adj(offsets[nv], 0u);
  std::vector<uint32_t> cursor = offsets;
  for (size_t t = 0u; t < nt; ++t) {
    for (size_t k = 0u; k < 3u; ++k) {
      const uint32_t vi = mesh.indices[t * 3u + k];
      if (vi < nv) adj[cursor[vi]++] = static_cast<uint32_t>(t);
    }
  }

  // 3. Accumulate incident face normals per vertex in parallel.
  bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      Vec3 sum{0.0f, 0.0f, 0.0f};
      for (uint32_t idx = offsets[i]; idx < offsets[i + 1u]; ++idx) sum = add3(sum, face_nrms[adj[idx]]);
      store3(mesh.normals, i, norm3(sum, norm3(load3(mesh.normals, i), {0.0f, 0.0f, 1.0f})));
    }
  }, 256u);
}

// ================================================================================================
// Mammary / Thoracic / Nipple Mesh Identification & Diffeomorphic Radial Mapping Helpers
// ================================================================================================
enum class MorphPartRole : uint8_t {
  Ignore = 0u,
  TorsoEnvelope = 1u,
  InternalMammary = 2u,
  DedicatedNipple = 3u,
  HeadFace = 4u,
};

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
  return s.size() >= prefix.size() && s.substr(0u, prefix.size()) == prefix;
}

bool contains_sv(std::string_view s, std::string_view needle) noexcept {
  return s.find(needle) != std::string_view::npos;
}

MorphPartRole classify_part_role(std::string_view name) noexcept {
  if (starts_with(name, "Nipple_") || starts_with(name, "Areola_") ||
      name == "Nipple" || name == "Areola") {
    return MorphPartRole::DedicatedNipple;
  }
  if (starts_with(name, "Adipose_Mammary") || contains_sv(name, "Mammary")) {
    return MorphPartRole::InternalMammary;
  }
  if (starts_with(name, "Subcutaneous_Body_Envelope") ||
      starts_with(name, "Skin_IntegumentTorso") ||
      name == "Skin_Torso" ||
      name == "Adipose_TorsoSubcutaneous") {
    return MorphPartRole::TorsoEnvelope;
  }
  if (name == "Skin_HeadFace" || name == "Skin_Face") {
    return MorphPartRole::HeadFace;
  }
  return MorphPartRole::Ignore;
}

/// Strictly monotone C1 diffeomorphism r -> r_new that scales r by `scale_a` in [0, r0],
/// transitions smoothly across [r0, 1.8 * r0], and is exact identity for r >= 1.8 * r0.
/// Since scale_a >= 0.85, dr_new/dr >= 0.85 > 0 everywhere (mathematically zero fold-over!).
inline float monotone_areola_radial_map(float r, float r0, float scale_a) noexcept {
  if (r <= 1e-7f || r0 <= 1e-6f || std::fabs(scale_a - 1.0f) < 1e-6f) return r;
  const float r1 = 1.8f * r0;
  if (r <= r0) return scale_a * r;
  if (r >= r1) return r;
  const float span = r1 - r0;
  const float t = (r - r0) / span;
  const float t2 = t * t;
  const float t3 = t2 * t;
  const float p0 = scale_a * r0;
  const float p1 = r1;
  const float m0 = scale_a * span;
  const float m1 = span;
  return (2.0f * t3 - 3.0f * t2 + 1.0f) * p0 +
         (t3 - 2.0f * t2 + t) * m0 +
         (-2.0f * t3 + 3.0f * t2) * p1 +
         (t3 - t2) * m1;
}

struct ResolvedMammaryAnchors {
  bool valid = false;
  Vec3 apex[2]{};  // 0 = Left (+X), 1 = Right (-X)
  Vec3 axis[2]{};
  float chest_base_z = 0.0f;
  float nipple_r = 0.006f;
  float areola_r = 0.021f;
  float breast_r = 0.075f;
};

ResolvedMammaryAnchors detect_mammary_anchors(
    const anatomy::ProceduralSkeleton& skel,
    const MammaryMorphConfig& cfg) noexcept {
  ResolvedMammaryAnchors out{};
  out.nipple_r = clampf(cfg.nipple_radius_m, 0.003f, 0.015f);
  out.areola_r = clampf(cfg.areola_radius_m, out.nipple_r * 2.0f, 0.042f);
  out.breast_r = clampf(cfg.breast_radius_m, out.areola_r * 2.0f, 0.140f);

  if (cfg.use_explicit_anchors) {
    out.valid = true;
    out.apex[0] = {cfg.left_nipple_apex_m[0], cfg.left_nipple_apex_m[1], cfg.left_nipple_apex_m[2]};
    out.apex[1] = {cfg.right_nipple_apex_m[0], cfg.right_nipple_apex_m[1], cfg.right_nipple_apex_m[2]};
    out.axis[0] = norm3({cfg.left_nipple_axis[0], cfg.left_nipple_axis[1], cfg.left_nipple_axis[2]},
                        {0.12f, -0.04f, 0.992f});
    out.axis[1] = norm3({cfg.right_nipple_axis[0], cfg.right_nipple_axis[1], cfg.right_nipple_axis[2]},
                        {-0.12f, -0.04f, 0.992f});
    out.chest_base_z = cfg.chest_base_z_m;
    return out;
  }

  // Shared helper to find anterior-most bilateral peak vertices for a role predicate and Y/X band.
  bool found_side[2] = {false, false};
  Vec3 sum_apex[2]{}, sum_nrm[2]{};
  size_t cnt_apex[2] = {0u, 0u};

  auto scan_bilateral_peaks = [&](auto role_ok, float y_lo, float y_hi, float x_lo, float x_hi, float z_tol) {
    float best_z[2] = {-1e9f, -1e9f};
    bool has_peak[2] = {false, false};
    for (const auto& pt : skel.parts) {
      if (!role_ok(classify_part_role(pt.name))) continue;
      const size_t nv = pt.positions.size() / 3u;
      for (size_t i = 0u; i < nv; ++i) {
        const Vec3 p = load3(pt.positions, i);
        if (!is_finite3(p) || p.y < y_lo || p.y > y_hi) continue;
        if (std::fabs(p.x) < x_lo || std::fabs(p.x) > x_hi) continue;
        const int si = (p.x >= 0.0f) ? 0 : 1;
        if (!found_side[si] && p.z > best_z[si]) {
          best_z[si] = p.z;
          has_peak[si] = true;
        }
      }
    }
    for (const auto& pt : skel.parts) {
      if (!role_ok(classify_part_role(pt.name))) continue;
      const size_t nv = pt.positions.size() / 3u;
      const bool has_n = (pt.normals.size() == nv * 3u);
      for (size_t i = 0u; i < nv; ++i) {
        const Vec3 p = load3(pt.positions, i);
        if (!is_finite3(p) || p.y < y_lo || p.y > y_hi) continue;
        if (std::fabs(p.x) < x_lo || std::fabs(p.x) > x_hi) continue;
        const int si = (p.x >= 0.0f) ? 0 : 1;
        if (!found_side[si] && has_peak[si] && p.z >= best_z[si] - z_tol) {
          sum_apex[si] = add3(sum_apex[si], p);
          if (has_n) sum_nrm[si] = add3(sum_nrm[si], load3(pt.normals, i));
          ++cnt_apex[si];
        }
      }
    }
    for (int si = 0; si < 2; ++si) {
      if (!found_side[si] && cnt_apex[si] > 0u) found_side[si] = true;
    }
  };

  // Pass 1: Prefer dedicated Nipple_* parts if present in skeleton.
  scan_bilateral_peaks([](MorphPartRole r) { return r == MorphPartRole::DedicatedNipple; },
                       -1e9f, 1e9f, 0.0f, 1e9f, 0.0025f);

  // Pass 2: Determine thoracic Y band on torso envelope / mammary meshes and fill any missing side.
  float env_y_min = 1e9f, env_y_max = -1e9f;
  bool has_env = false;
  for (const auto& pt : skel.parts) {
    const MorphPartRole role = classify_part_role(pt.name);
    if (role != MorphPartRole::TorsoEnvelope && role != MorphPartRole::InternalMammary) continue;
    for (size_t i = 0u; i < pt.positions.size() / 3u; ++i) {
      const float py = pt.positions[i * 3u + 1u];
      if (!std::isfinite(py)) continue;
      env_y_min = std::min(env_y_min, py);
      env_y_max = std::max(env_y_max, py);
      has_env = true;
    }
  }
  if (!has_env && !(found_side[0] || found_side[1])) return out;

  const float y_span = has_env ? std::max(0.05f, env_y_max - env_y_min) : 0.40f;
  const float band_y_lo = (y_span > 0.70f) ? (env_y_min + 0.56f * y_span) : env_y_min;
  const float band_y_hi = (y_span > 0.70f) ? (env_y_min + 0.80f * y_span) : env_y_max;
  if (!found_side[0] || !found_side[1]) {
    scan_bilateral_peaks(
        [](MorphPartRole r) { return r == MorphPartRole::TorsoEnvelope || r == MorphPartRole::InternalMammary; },
        band_y_lo, band_y_hi, 0.025f, 0.18f, 0.0035f);
  }

  if (!found_side[0] && !found_side[1]) return out;

  for (int si = 0; si < 2; ++si) {
    const float sgn = (si == 0) ? 1.0f : -1.0f;
    if (found_side[si] && cnt_apex[si] > 0u) {
      out.apex[si] = scale3(sum_apex[si], 1.0f / static_cast<float>(cnt_apex[si]));
      const Vec3 raw_ax = norm3(sum_nrm[si], {0.10f * sgn, -0.03f, 0.994f});
      // Ensure nipple axis always points predominantly anteriorly (+Z).
      out.axis[si] = (raw_ax.z > 0.35f) ? raw_ax : Vec3{0.10f * sgn, -0.03f, 0.994f};
    }
  }
  // Mirror across X if only one side was found.
  if (found_side[0] && !found_side[1]) {
    out.apex[1] = {-out.apex[0].x, out.apex[0].y, out.apex[0].z};
    out.axis[1] = {-out.axis[0].x, out.axis[0].y, out.axis[0].z};
  } else if (!found_side[0] && found_side[1]) {
    out.apex[0] = {-out.apex[1].x, out.apex[1].y, out.apex[1].z};
    out.axis[0] = {-out.axis[1].x, out.axis[1].y, out.axis[1].z};
  }

  // Estimate anterior chest wall Z baseline near sternal midline (|x| < 0.024 m) around breast height.
  const float mid_y = 0.5f * (out.apex[0].y + out.apex[1].y);
  const float mid_apex_z = 0.5f * (out.apex[0].z + out.apex[1].z);
  float stern_z_sum = 0.0f;
  size_t stern_cnt = 0u;
  for (const auto& pt : skel.parts) {
    if (classify_part_role(pt.name) != MorphPartRole::TorsoEnvelope) continue;
    const size_t nv = pt.positions.size() / 3u;
    for (size_t i = 0u; i < nv; ++i) {
      const float px = pt.positions[i * 3u + 0u];
      const float py = pt.positions[i * 3u + 1u];
      const float pz = pt.positions[i * 3u + 2u];
      if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
      if (std::fabs(px) <= 0.024f && std::fabs(py - mid_y) <= 0.045f && pz > mid_apex_z - 0.14f) {
        stern_z_sum += pz;
        ++stern_cnt;
      }
    }
  }
  out.chest_base_z = (stern_cnt > 0u)
      ? std::min(mid_apex_z - 0.018f, stern_z_sum / static_cast<float>(stern_cnt))
      : (mid_apex_z - 0.050f);
  out.valid = true;
  return out;
}

}  // namespace

// ================================================================================================
// AutonomicArousalPhysiology Continuous-Time Integrator
// ================================================================================================
void AutonomicArousalPhysiology::reset() noexcept {
  cold_reflex_ = 0.0f;
  tactile_reflex_ = 0.0f;
  arousal_nipple_ = 0.0f;
  cardio_fast_ = 0.0f;
  cardio_slow_ = 0.0f;
  flush_fast_ = 0.0f;
  flush_slow_ = 0.0f;
  mammary_fast_ = 0.0f;
  mammary_slow_ = 0.0f;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  pelvic_fast_ = 0.0f;
  pelvic_slow_ = 0.0f;
#endif
  elapsed_s_ = 0.0f;
  state_ = AutonomicArousalSnapshot{};
}

const AutonomicArousalSnapshot& AutonomicArousalPhysiology::step(
    const AutonomicArousalInput& in,
    float dt_s) noexcept {
  const SanitizedInputs s = sanitize_inputs(in);
  const float dt = clampf(dt_s, 0.0f, 7200.0f);
  elapsed_s_ += dt;

  // Fast local thermoreceptor & tactile nipple reflexes use exact closed-form exponential stepping.
  cold_reflex_ = step_exp_filter(cold_reflex_, s.cold_target, dt, 5.5f, 20.0f);
  tactile_reflex_ = step_exp_filter(tactile_reflex_, s.tactile_nipple, dt, 4.0f, 16.0f);

  // Coupled Masters & Johnson 4-phase hemodynamic cascade integrates via fast-forward RK4.
  CompartmentLevels c{};
  c.cold_reflex = cold_reflex_;
  c.tactile_reflex = tactile_reflex_;
  c.arousal_nipple = arousal_nipple_;
  c.cardio_fast = cardio_fast_;
  c.cardio_slow = cardio_slow_;
  c.flush_fast = flush_fast_;
  c.flush_slow = flush_slow_;
  c.mammary_fast = mammary_fast_;
  c.mammary_slow = mammary_slow_;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  c.pelvic_fast = pelvic_fast_;
  c.pelvic_slow = pelvic_slow_;
#endif

  integrate_cascade_rk4(c, s, dt, s.arousal);

  arousal_nipple_ = c.arousal_nipple;
  cardio_fast_ = c.cardio_fast;
  cardio_slow_ = c.cardio_slow;
  flush_fast_ = c.flush_fast;
  flush_slow_ = c.flush_slow;
  mammary_fast_ = c.mammary_fast;
  mammary_slow_ = c.mammary_slow;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  pelvic_fast_ = c.pelvic_fast;
  pelvic_slow_ = c.pelvic_slow;
#endif

  state_ = compose_snapshot(s, c);
  return state_;
}

const AutonomicArousalSnapshot& AutonomicArousalPhysiology::step(
    const BodyGenome& genome,
    const AutonomicArousalInput& in,
    float dt_s) noexcept {
  return step(resolve_genome_input(genome, in), dt_s);
}

// ================================================================================================
// Stateless Fast-Forward RK4 Excitation / Plateau / Orgasm / Resolution Evaluator
// ================================================================================================
AutonomicArousalSnapshot evaluate_autonomic_arousal_physiology(
    const AutonomicArousalInput& in) noexcept {
  const SanitizedInputs s = sanitize_inputs(in);

  CompartmentLevels c{};
  // Environmental cold & direct tactile stimuli operate immediately at quasi-steady reflex equilibrium.
  c.cold_reflex = s.cold_target;
  c.tactile_reflex = (s.decay_s > 0.0f)
      ? clamp01(s.tactile_nipple * std::exp(-s.decay_s / 16.0f))
      : s.tactile_nipple;

  if (s.arousal > 0.0f && s.duration_s > 0.0f) {
    // Phase 1 -> 2 -> 3 fast-forward RK4 integration across sustained excitation/plateau duration.
    integrate_cascade_rk4(c, s, s.duration_s, s.arousal);
    // Phase 4 post-stimulus resolution/detumescence integration when decay_s > 0.
    if (s.decay_s > 0.0f) {
      integrate_cascade_rk4(c, s, s.decay_s, 0.0f);
    }
  }

  return compose_snapshot(s, c);
}

AutonomicArousalSnapshot evaluate_autonomic_arousal_physiology(
    const BodyGenome& genome,
    const AutonomicArousalInput& in) noexcept {
  return evaluate_autonomic_arousal_physiology(resolve_genome_input(genome, in));
}

// ================================================================================================
// Cross-Subsystem Physiological Coupling Helpers
// ================================================================================================
BioFluidPhysiologyInput couple_to_biofluid_input(
    const AutonomicArousalInput& arousal_in,
    const AutonomicArousalSnapshot& snap,
    const BioFluidPhysiologyInput& base) noexcept {
  BioFluidPhysiologyInput out = base;
  out.ambient_temp_c = clampf(arousal_in.ambient_temp_c, -30.0f, 55.0f);
  out.hydration_01 = clamp01(arousal_in.hydration_01);
  // Couple autonomic sympathetic sudomotor boost modestly into exertion drive for eccrine sweat.
  out.exertion_01 = clamp01(std::max(base.exertion_01, 0.45f * snap.vasomotor.eccrine_sweat_boost_01));
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (snap.vaginal.active) {
    const float stim_decay = (arousal_in.post_stimulus_decay_s > 0.0f)
        ? std::exp(-clampf(arousal_in.post_stimulus_decay_s, 0.0f, 7200.0f) / 180.0f)
        : 1.0f;
    out.arousal_intensity_01 = clamp01(
        std::max(clamp01(arousal_in.arousal_01) * stim_decay, snap.vaginal.capillary_transudate_drive_01));
    out.arousal_duration_s = clampf(arousal_in.arousal_duration_s, 0.0f, 7200.0f);
  }
#endif
  return out;
}

void apply_to_systemic_hemodynamics(
    const AutonomicArousalSnapshot& snap,
    SystemicVascularState& vascular) noexcept {
  const float max_hr = std::max(115.0f, 208.0f - 0.7f * snap.evaluated_age_years);
  vascular.heart_rate_bpm = clampf(vascular.heart_rate_bpm + snap.vasomotor.hr_delta_bpm, 45.0f, max_hr);
  vascular.systolic_bp_mmhg = clampf(vascular.systolic_bp_mmhg + snap.vasomotor.systolic_delta_mmhg, 52.0f, 235.0f);
  vascular.diastolic_bp_mmhg = clampf(vascular.diastolic_bp_mmhg + snap.vasomotor.diastolic_delta_mmhg, 32.0f, 130.0f);
  vascular.map_mmhg = vascular.diastolic_bp_mmhg +
                      (vascular.systolic_bp_mmhg - vascular.diastolic_bp_mmhg) / 3.0f;

  // Cardiac output rises modestly with HR (partial stroke-volume compensation).
  const float hr_boost_frac = clampf(snap.vasomotor.hr_delta_bpm / 110.0f, 0.0f, 0.55f);
  vascular.cardiac_output_l_min = clampf(vascular.cardiac_output_l_min * (1.0f + 0.72f * hr_boost_frac), 1.4f, 22.0f);
  vascular.stroke_volume_ml = (vascular.cardiac_output_l_min * 1000.0f) / std::max(40.0f, vascular.heart_rate_bpm);
  vascular.systemic_vascular_resistance_wood =
      (vascular.map_mmhg - vascular.central_venous_pressure_mmhg) / std::max(0.5f, vascular.cardiac_output_l_min);

  // Redistribute regional cutaneous (and FULL-edition pelvic) perfusion while conserving total CO.
  const float cutan_mult = clampf(
      1.0f + 1.15f * snap.vasomotor.chest_decolletage_flush_01 -
          0.55f * snap.vasomotor.cutaneous_vasoconstriction_01,
      0.35f, 2.80f);
  vascular.beds.cutaneous_wall_ml_min *= cutan_mult;
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (snap.vaginal.active && snap.vaginal.wall_perfusion_multiplier > 1.0f) {
    vascular.beds.pelvic_visceral_ml_min *= clampf(snap.vaginal.wall_perfusion_multiplier, 1.0f, 4.2f);
  }
#endif
  float* bed_ptrs[8] = {
      &vascular.beds.cerebral_ml_min, &vascular.beds.coronary_ml_min,
      &vascular.beds.splanchnic_hepatic_ml_min, &vascular.beds.renal_ml_min,
      &vascular.beds.upper_limb_ml_min, &vascular.beds.lower_limb_ml_min,
      &vascular.beds.pelvic_visceral_ml_min, &vascular.beds.cutaneous_wall_ml_min,
  };
  float sum_beds = 0.0f;
  for (float* bp : bed_ptrs) sum_beds += *bp;
  const float target_co_ml = vascular.cardiac_output_l_min * 1000.0f;
  if (sum_beds > 1e-3f) {
    const float sc = target_co_ml / sum_beds;
    for (float* bp : bed_ptrs) *bp *= sc;
  }
  vascular.beds.total_flow_ml_min = target_co_ml;
}

void couple_to_perineal_options(
    const AutonomicArousalSnapshot& snap,
    anatomy::FemalePerinealOptions& opt) noexcept {
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (!snap.perineal.active) return;
  const float eff = clamp01(
      0.50f * snap.perineal.clitoral_glans_tumescence_01 +
      0.30f * clamp01(snap.perineal.labia_minora_thickness_gain_01 / 0.65f) +
      0.20f * snap.perineal.clitoral_hood_retraction_01);
  opt.arousal_01 = clamp01(std::max(opt.arousal_01, eff));
  // Subtle vascular labia minora protrusion gain (+0..+2.8 mm) and parting influence
  opt.phenotype.labia_minora_protrusion_mm = std::clamp(
      opt.phenotype.labia_minora_protrusion_mm +
          static_cast<double>(snap.perineal.labia_minora_thickness_gain_01 * 4.2f),
      -4.0, 24.0);
#else
  (void)snap;
  (void)opt;
#endif
}

PerinealXpbdCouplingHint build_perineal_xpbd_coupling_hint(
    const AutonomicArousalSnapshot& snap) noexcept {
  PerinealXpbdCouplingHint hint{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  if (!snap.perineal.active) return hint;
  hint.active = true;
  hint.effective_arousal_01 = clamp01(
      0.45f * snap.perineal.clitoral_glans_tumescence_01 +
      0.35f * clamp01(snap.perineal.labia_minora_thickness_gain_01 / 0.65f) +
      0.20f * snap.perineal.clitoral_hood_retraction_01);
  hint.perineal_turgor_multiplier = snap.perineal.perineal_turgor_multiplier;
  hint.clitoral_hood_retraction_01 = snap.perineal.clitoral_hood_retraction_01;
  hint.labia_majora_parting_mm = snap.perineal.labia_majora_parting_mm;
  hint.mucosal_wetness_drive_01 = snap.vaginal.capillary_transudate_drive_01;
  hint.pelvic_floor_tone_01 = snap.vaginal.pelvic_floor_rhythmic_tone_01;
#else
  (void)snap;
#endif
  return hint;
}

// ================================================================================================
// 3D Mesh Morph Applicator: Mammary / Nipple / Areola & Thoracic Cutaneous Flush (BOTH Editions)
// ================================================================================================
MammaryFlushMorphReport apply_mammary_and_flush_response_to_skeleton(
    anatomy::ProceduralSkeleton& skel,
    const AutonomicArousalSnapshot& snap,
    const MammaryMorphConfig& cfg,
    SkinFlushVertexField* out_flush_field) {
  MammaryFlushMorphReport rep{};
  if (out_flush_field) out_flush_field->parts.clear();

  const ResolvedMammaryAnchors anc = detect_mammary_anchors(skel, cfg);
  if (!anc.valid) return rep;

  const float nip_proj_m = clampf(snap.mammary.nipple_projection_delta_mm, 0.0f, 5.5f) * 0.001f;
  const float nip_diam_sc = clampf(snap.mammary.nipple_diameter_scale, 0.88f, 1.02f);
  const float areo_sc = clampf(snap.mammary.areola_diameter_scale, 0.85f, 1.00f);
  const float areo_corr = clamp01(snap.mammary.areola_corrugation_01);
  const float montg_prom = clamp01(snap.mammary.montgomery_tubercle_prominence_01);
  const float vol_gain = clampf(snap.mammary.breast_volume_gain_01, 0.0f, 0.18f);
  const float lin_vol_alpha = std::cbrt(1.0f + vol_gain) - 1.0f;
  const float vein_vis = clamp01(snap.mammary.superficial_vein_visibility_01);

  const float chest_flush = clamp01(snap.vasomotor.chest_decolletage_flush_01);
  const float neck_flush = clamp01(snap.vasomotor.neck_flush_01);
  const float cheek_flush = clamp01(snap.vasomotor.cheek_facial_flush_01);
  const float areo_hyper = clamp01(snap.vasomotor.areola_hyperemia_01);

  const float mid_apex_y = 0.5f * (anc.apex[0].y + anc.apex[1].y);

  bool has_dedicated_nipple = false;
  for (const auto& pt : skel.parts) {
    if (classify_part_role(pt.name) == MorphPartRole::DedicatedNipple && !pt.positions.empty()) {
      has_dedicated_nipple = true;
      break;
    }
  }

  // Accumulators for live geometric verification across modified parts
  double nip_proj_sum_mm = 0.0, areo_r_old_sum = 0.0, areo_r_new_sum = 0.0;
  double breast_h_old_sum = 0.0, breast_h_new_sum = 0.0, thor_flush_sum = 0.0;
  size_t nip_proj_cnt = 0u, thor_flush_cnt = 0u;

  for (auto& part : skel.parts) {
    const MorphPartRole role = classify_part_role(part.name);
    if (role == MorphPartRole::Ignore) continue;
    const size_t nv = part.positions.size() / 3u;
    if (nv == 0u) continue;

    float nip_h_min[2] = {0.0f, 0.0f};
    if (role == MorphPartRole::DedicatedNipple) {
      for (size_t i = 0u; i < nv; ++i) {
        const Vec3 p = load3(part.positions, i);
        if (!is_finite3(p)) continue;
        const int si = (p.x >= 0.0f) ? 0 : 1;
        nip_h_min[si] = std::min(nip_h_min[si], dot3(sub3(p, anc.apex[si]), anc.axis[si]));
      }
      for (int si = 0; si < 2; ++si) {
        if (nip_h_min[si] > -0.002f) nip_h_min[si] = -0.006f;
      }
    }

    SkinFlushPartField part_flush{};
    if (out_flush_field) {
      part_flush.part_name = part.name;
      part_flush.vertex_erythema_01.assign(nv, 0.0f);
      part_flush.vertex_blush_rgb.assign(nv, {1.0f, 1.0f, 1.0f});
    }

    struct MorphVertMetric {
      float nip_proj_mm = -1.0f, areo_rold = 0.0f, areo_rnew = 0.0f;
      float br_hold = 0.0f, br_hnew = 0.0f, ery = 0.0f;
      uint8_t disp = 0u, thor = 0u;
    };
    std::vector<MorphVertMetric> vm(nv);
    const bool has_ao = (cfg.modulate_vertex_ao && part.vertex_ao.size() == nv);

    bs::parallel_for_range(0u, nv, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) {
        const Vec3 p = load3(part.positions, i);
        if (!is_finite3(p)) continue;
        const int si = (p.x >= 0.0f) ? 0 : 1;
        const Vec3 apex = anc.apex[si], axis = anc.axis[si];
        const Vec3 rel = sub3(p, apex);
        const float h_ax = dot3(rel, axis);
        const Vec3 t_vec = sub3(rel, scale3(axis, h_ax));
        const float r_tan = len3(t_vec);
        const Vec3 r_hat = (r_tan > 1e-6f) ? scale3(t_vec, 1.0f / r_tan) : Vec3{1.0f, 0.0f, 0.0f};
        Vec3 p_new = p;
        float local_ery = 0.0f, local_vein = 0.0f;

        if (role == MorphPartRole::TorsoEnvelope) {
          const float h_chest = p.z - anc.chest_base_z;
          const bool is_anterior_breast = (h_chest > 0.0005f) && (r_tan < anc.breast_r * 1.18f);
          if (is_anterior_breast) {
            const float u_b = clamp01(r_tan / anc.breast_r);
            const float w_dome = 1.0f - smoothstep01(0.68f, 1.05f, u_b);
            const float dome_dz = vol_gain * h_chest * w_dome;
            const float lat_full = 0.16f * lin_vol_alpha * anc.breast_r * std::sin(kPi * u_b) *
                                   (1.0f - smoothstep01(0.85f, 1.05f, u_b));
            p_new = add3(add3(p_new, scale3(axis, dome_dz)), scale3(r_hat, lat_full));
            if (r_tan > anc.nipple_r * 1.45f && r_tan < anc.breast_r * 0.92f) {
              vm[i].br_hold = h_chest;
              vm[i].br_hnew = std::max(0.0f, p_new.z - anc.chest_base_z);
            }
            if (r_tan < anc.areola_r * 1.85f && h_ax > -0.030f) {
              const float r_after_areo = monotone_areola_radial_map(r_tan, anc.areola_r, areo_sc);
              const float r_final = (r_tan < anc.nipple_r * 1.5f)
                  ? monotone_areola_radial_map(r_after_areo, anc.nipple_r * areo_sc, nip_diam_sc)
                  : r_after_areo;
              p_new = add3(p_new, scale3(r_hat, r_final - r_tan));
              if (r_tan >= anc.areola_r * 0.38f && r_tan <= anc.areola_r * 0.96f) {
                vm[i].areo_rold = r_tan;
                vm[i].areo_rnew = std::max(1e-6f, r_after_areo);
              }
              const float u_ar = r_tan / anc.areola_r;
              if (u_ar > 0.28f && u_ar < 0.98f) {
                const float ring_env = std::sin(kPi * clamp01((u_ar - 0.28f) / 0.70f));
                const float phi = std::atan2(t_vec.y, t_vec.x);
                // Combined concentric smooth-muscle rugosity & fine radial purse-string corrugation
                const float corr_m = 0.00028f * areo_corr * ring_env *
                                     (0.74f * std::sin(u_ar * 26.0f) + 0.26f * std::cos(12.0f * phi));
                const float mont_ang = std::pow(0.5f + 0.5f * std::cos(8.0f * phi), 6.0f);
                const float mont_rad = std::exp(-std::pow((u_ar - 0.68f) / 0.14f, 2.0f));
                p_new = add3(p_new, scale3(axis, corr_m + 0.00038f * montg_prom * mont_ang * mont_rad));
              }
            }
            if (!has_dedicated_nipple && r_tan < anc.nipple_r * 1.65f && h_ax > -0.022f) {
              const float u_n = r_tan / anc.nipple_r;
              const float w_nip = 1.0f - smoothstep01(0.65f, 1.60f, u_n);
              p_new = add3(p_new, scale3(axis, nip_proj_m * w_nip));
              if (u_n <= 0.85f) {
                vm[i].nip_proj_mm = (dot3(sub3(p_new, p), axis) - dome_dz) * 1000.0f;
              }
            }
          }
          if (p.z >= anc.chest_base_z - 0.025f) {
            const float dy = p.y - mid_apex_y, ax = std::fabs(p.x);
            // Epigastric origin spreading cephalad across anterior chest/decolletage, neck & areola
            const float epi_y = smoothstep01(-0.22f, -0.14f, dy) * (1.0f - smoothstep01(-0.06f, 0.01f, dy));
            const float epi_x = 1.0f - smoothstep01(0.08f, 0.15f, ax);
            const float chest_y = (1.0f - smoothstep01(0.14f, 0.21f, dy)) * smoothstep01(-0.13f, -0.05f, dy);
            const float chest_x = 1.0f - smoothstep01(0.14f, 0.22f, ax);
            const float mottle = 0.78f + 0.22f * (0.5f + 0.5f * std::sin(p.x * 95.0f) * std::cos(p.y * 85.0f));
            const float e_epi = chest_flush * 0.88f * epi_y * epi_x * mottle;
            const float e_chest = chest_flush * chest_y * chest_x * mottle;
            const float neck_y = smoothstep01(0.14f, 0.20f, dy) * (1.0f - smoothstep01(0.27f, 0.34f, dy));
            const float e_neck = neck_flush * neck_y * (1.0f - smoothstep01(0.06f, 0.11f, ax));
            const float e_areo = areo_hyper * (1.0f - smoothstep01(0.75f, 1.25f, r_tan / anc.areola_r)) *
                                 (is_anterior_breast ? 1.0f : 0.0f);
            local_ery = clamp01(std::max({e_epi, e_chest, e_neck, e_areo}));
            if (chest_y * chest_x > 0.25f) vm[i].thor = 1u;
            if (is_anterior_breast && r_tan > anc.areola_r * 0.95f && r_tan < anc.breast_r * 0.95f) {
              const float v_pat = std::pow(0.5f + 0.5f * std::sin(p.x * 140.0f + p.y * 110.0f), 4.0f);
              local_vein = vein_vis * v_pat * smoothstep01(-0.02f, 0.05f, p.y - apex.y);
            }
          }
        } else if (role == MorphPartRole::DedicatedNipple) {
          const float apex_vol_shift = vol_gain * std::max(0.0f, apex.z - anc.chest_base_z);
          const float u_h = clamp01((h_ax - nip_h_min[si]) / std::max(0.0025f, -nip_h_min[si]));
          const float w_tip = smoothstep01(0.05f, 0.85f, u_h);
          const float r_scaled = r_tan * lerpf(areo_sc, nip_diam_sc, w_tip);
          p_new = add3(add3(p_new, scale3(r_hat, r_scaled - r_tan)), scale3(axis, apex_vol_shift + nip_proj_m * w_tip));
          if (u_h >= 0.72f) vm[i].nip_proj_mm = (dot3(sub3(p_new, p), axis) - apex_vol_shift) * 1000.0f;
          local_ery = areo_hyper;
        } else if (role == MorphPartRole::InternalMammary) {
          const Vec3 hub{apex.x, apex.y, anc.chest_base_z};
          p_new = add3(hub, scale3(sub3(p, hub), 1.0f + 0.82f * lin_vol_alpha));
        } else if (role == MorphPartRole::HeadFace) {
          const float ax = std::fabs(p.x), dy = p.y - mid_apex_y;
          const float malar_x = smoothstep01(0.015f, 0.032f, ax) * (1.0f - smoothstep01(0.068f, 0.095f, ax));
          const float malar_y = smoothstep01(0.28f, 0.36f, dy) * (1.0f - smoothstep01(0.46f, 0.54f, dy));
          local_ery = clamp01(cheek_flush * malar_x * malar_y *
                              smoothstep01(anc.chest_base_z - 0.04f, anc.chest_base_z + 0.02f, p.z));
        }

        if (is_finite3(p_new)) {
          if (len3(sub3(p_new, p)) > 1e-7f) vm[i].disp = 1u;
          store3(part.positions, i, p_new);
        }
        vm[i].ery = local_ery;
        if (out_flush_field) {
          part_flush.vertex_erythema_01[i] = local_ery;
          part_flush.vertex_blush_rgb[i] = {
              clampf(1.0f + 0.04f * local_ery - 0.06f * local_vein, 0.55f, 1.08f),
              clampf(1.0f - 0.26f * local_ery - 0.02f * local_vein, 0.55f, 1.04f),
              clampf(1.0f - 0.22f * local_ery + 0.04f * local_vein, 0.55f, 1.08f),
          };
        }
        if (has_ao && local_ery > 1e-4f) {
          const float ao_mod = clampf(static_cast<float>(part.vertex_ao[i]) * (1.0f - 0.08f * local_ery), 40.0f, 255.0f);
          part.vertex_ao[i] = static_cast<uint8_t>(std::lround(ao_mod));
        }
      }
    }, 256u);

    if (cfg.recompute_normals && role != MorphPartRole::HeadFace) {
      recompute_mesh_normals_parallel(part);
    }

    size_t part_disp = 0u;
    for (size_t i = 0u; i < nv; ++i) {
      if (!is_finite3(load3(part.positions, i))) ++rep.non_finite_count;
      if (part.normals.size() == nv * 3u && !is_finite3(load3(part.normals, i))) ++rep.non_finite_count;
      if (vm[i].disp != 0u) ++part_disp;
      if (vm[i].nip_proj_mm >= 0.0f) { nip_proj_sum_mm += static_cast<double>(vm[i].nip_proj_mm); ++nip_proj_cnt; }
      if (vm[i].areo_rold > 0.0f) {
        areo_r_old_sum += static_cast<double>(vm[i].areo_rold);
        areo_r_new_sum += static_cast<double>(vm[i].areo_rnew);
      }
      if (vm[i].br_hold > 0.0f) {
        breast_h_old_sum += static_cast<double>(vm[i].br_hold);
        breast_h_new_sum += static_cast<double>(vm[i].br_hnew);
      }
      rep.max_vertex_erythema_01 = std::max(rep.max_vertex_erythema_01, vm[i].ery);
      if (vm[i].thor != 0u) { thor_flush_sum += static_cast<double>(vm[i].ery); ++thor_flush_cnt; }
    }

    rep.vertices_displaced += part_disp;
    ++rep.parts_modified;
    if (out_flush_field) out_flush_field->parts.push_back(std::move(part_flush));
  }

  rep.applied = (rep.parts_modified > 0u);
  if (nip_proj_cnt > 0u) {
    rep.measured_nipple_projection_mm = static_cast<float>(nip_proj_sum_mm / static_cast<double>(nip_proj_cnt));
  }
  if (areo_r_old_sum > 1e-9) {
    rep.measured_areola_radius_scale = static_cast<float>(areo_r_new_sum / areo_r_old_sum);
  }
  if (breast_h_old_sum > 1e-9) {
    rep.measured_breast_volume_gain_01 = static_cast<float>((breast_h_new_sum - breast_h_old_sum) / breast_h_old_sum);
  }
  if (thor_flush_cnt > 0u) {
    rep.mean_thoracic_flush_01 = static_cast<float>(thor_flush_sum / static_cast<double>(thor_flush_cnt));
  }

  return rep;
}

// ================================================================================================
// 3D Internal Vaginal Tenting & Distal Orgasmic Platform Mesh Applicator (STRICTLY BS_EDITION_FULL)
// ================================================================================================
VaginalTentingMeshReport apply_internal_vaginal_tenting_to_mesh(
    anatomy::ProceduralBoneMesh& vagina_mesh,
    const InternalVaginalArousalState& state,
    const VaginalTentingMeshConfig& cfg) {
  VaginalTentingMeshReport rep{};
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  const size_t nv = vagina_mesh.positions.size() / 3u;
  if (!state.active || nv == 0u) return rep;

  float y_min = std::numeric_limits<float>::max();
  float y_max = std::numeric_limits<float>::lowest();
  for (size_t i = 0u; i < nv; ++i) {
    const float py = vagina_mesh.positions[i * 3u + 1u];
    if (!std::isfinite(py)) continue;
    y_min = std::min(y_min, py);
    y_max = std::max(y_max, py);
  }
  if (!(y_max > y_min + 1e-4f)) return rep;

  const bool has_uterus = contains_sv(vagina_mesh.name, "ReproductiveFemale");
  const float y_bot = cfg.use_explicit_bounds ? cfg.introitus_y_m : y_min;
  const float y_top = cfg.use_explicit_bounds
      ? cfg.fornix_y_m
      : (has_uterus ? (y_min + 0.52f * (y_max - y_min)) : y_max);
  const float canal_len_m = std::max(0.020f, y_top - y_bot);

  // 1. Estimate live curved centerline C(u) and detect single-wall vs double-wall hollow anatomy.
  constexpr size_t kSlices = 24u;
  std::array<Vec3, kSlices> slice_sum{};
  std::array<size_t, kSlices> slice_cnt{};
  for (size_t i = 0u; i < nv; ++i) {
    const Vec3 p = load3(vagina_mesh.positions, i);
    if (!is_finite3(p) || p.y > y_top + 0.002f) continue;
    const float u = clamp01((p.y - y_bot) / canal_len_m);
    const size_t k = std::min(kSlices - 1u, static_cast<size_t>(u * static_cast<float>(kSlices)));
    slice_sum[k] = add3(slice_sum[k], p);
    ++slice_cnt[k];
  }

  std::array<Vec3, kSlices> ctr{};
  for (size_t k = 0u; k < kSlices; ++k) {
    if (slice_cnt[k] > 0u) {
      ctr[k] = scale3(slice_sum[k], 1.0f / static_cast<float>(slice_cnt[k]));
    } else {
      const float u = (static_cast<float>(k) + 0.5f) / static_cast<float>(kSlices);
      ctr[k] = {0.0f, y_bot + u * canal_len_m, 0.0f};
    }
  }
  // Fill any sparse interior slice by nearest populated neighbors, then light 3-tap smooth.
  for (size_t k = 0u; k < kSlices; ++k) {
    if (slice_cnt[k] > 0u) continue;
    size_t lo = k;
    while (lo > 0u && slice_cnt[lo] == 0u) --lo;
    size_t hi = k;
    while (hi + 1u < kSlices && slice_cnt[hi] == 0u) ++hi;
    if (slice_cnt[lo] > 0u && slice_cnt[hi] > 0u && hi > lo) {
      const float t = static_cast<float>(k - lo) / static_cast<float>(hi - lo);
      ctr[k] = add3(scale3(ctr[lo], 1.0f - t), scale3(ctr[hi], t));
    } else if (slice_cnt[lo] > 0u) {
      ctr[k] = ctr[lo];
    } else if (slice_cnt[hi] > 0u) {
      ctr[k] = ctr[hi];
    }
  }
  std::array<Vec3, kSlices> ctr_sm = ctr;
  for (size_t k = 1u; k + 1u < kSlices; ++k) {
    ctr_sm[k] = scale3(add3(add3(ctr[k - 1u], scale3(ctr[k], 2.0f)), ctr[k + 1u]), 0.25f);
  }

  auto eval_center = [&](float u) noexcept -> Vec3 {
    const float f = clamp01(u) * static_cast<float>(kSlices - 1u);
    const size_t k0 = std::min(kSlices - 2u, static_cast<size_t>(f));
    const float t = clamp01(f - static_cast<float>(k0));
    return add3(scale3(ctr_sm[k0], 1.0f - t), scale3(ctr_sm[k0 + 1u], t));
  };
  auto eval_tangent = [&](float u) noexcept -> Vec3 {
    const Vec3 c0 = eval_center(std::max(0.0f, u - 0.04f));
    const Vec3 c1 = eval_center(std::min(1.0f, u + 0.04f));
    return norm3(sub3(c1, c0), {0.0f, 1.0f, 0.0f});
  };

  // Detect whether mesh is a double-walled hollow canal (both inward mucosal and outward serosal shells).
  const bool has_normals = (vagina_mesh.normals.size() == nv * 3u);
  size_t inward_cnt = 0u;
  size_t outward_cnt = 0u;
  float r_mid_min = 1e9f;
  float r_mid_max = 0.0f;
  for (size_t i = 0u; i < nv; ++i) {
    const Vec3 p = load3(vagina_mesh.positions, i);
    if (!is_finite3(p) || p.y > y_top) continue;
    const float u = clamp01((p.y - y_bot) / canal_len_m);
    if (u < 0.10f || u > 0.45f) continue;
    const Vec3 c_u = eval_center(u), t_u = eval_tangent(u);
    const Vec3 d = sub3(p, c_u);
    const Vec3 r_perp = sub3(d, scale3(t_u, dot3(d, t_u)));
    const float r = len3(r_perp);
    r_mid_min = std::min(r_mid_min, r);
    r_mid_max = std::max(r_mid_max, r);
    if (has_normals && r > 1e-5f) {
      const float nd = dot3(load3(vagina_mesh.normals, i), scale3(r_perp, 1.0f / r));
      if (nd < -0.15f) ++inward_cnt;
      else if (nd > 0.15f) ++outward_cnt;
    }
  }
  const bool is_double_wall = (inward_cnt > 12u && outward_cnt > 12u && (r_mid_max - r_mid_min) > 0.0020f);

  const float len_gain = clampf(state.canal_length_gain_01, 0.0f, 0.28f);
  const float prox_gain = clampf(state.proximal_fornix_width_gain_01, 0.0f, 0.35f);
  const float dist_constr = clampf(state.distal_lumen_constriction_01, 0.0f, 0.32f);
  const float dist_swell_m = clampf(state.distal_wall_swelling_mm, 0.0f, 5.5f) * 0.001f;
  const float rugae_u = clamp01(state.rugae_engorgement_01);
  const float total_axial_m = std::max(canal_len_m * len_gain, state.uterine_cervix_elevation_mm * 0.001f * (has_uterus ? 1.0f : 0.0f));
  const Vec3 top_tang = eval_tangent(1.0f);
  const Vec3 chord_dir = norm3(sub3(ctr_sm[kSlices - 1u], ctr_sm[0u]), {0.0f, 1.0f, 0.0f});

  // Per-vertex diagnostic scratch for deterministic serial reduction.
  std::vector<float> v_prox_rold(nv, 0.0f);
  std::vector<float> v_prox_rnew(nv, 0.0f);
  std::vector<float> v_dist_rold(nv, 0.0f);
  std::vector<float> v_dist_rnew(nv, 0.0f);
  std::vector<float> v_dist_outer_old(nv, 0.0f);
  std::vector<float> v_dist_outer_new(nv, 0.0f);
  std::vector<float> v_chord_old(nv, 0.0f);
  std::vector<float> v_chord_new(nv, 0.0f);
  std::vector<uint8_t> v_in_canal(nv, 0u);
  std::vector<uint8_t> v_mod_flag(nv, 0u);

  // 2. Parallel physical tenting & distal orgasmic platform vertex deformation.
  bs::parallel_for_range(
      0u, nv,
      [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
          const Vec3 p = load3(vagina_mesh.positions, i);
          if (!is_finite3(p)) continue;

          Vec3 p_new = p;
          if (has_uterus && p.y > y_top) {
            p_new = add3(p, scale3(top_tang, total_axial_m));
          } else {
            v_in_canal[i] = 1u;
            v_chord_old[i] = dot3(p, chord_dir);
            const float u = clamp01((p.y - y_bot) / canal_len_m);
            const Vec3 c_u = eval_center(u), t_u = eval_tangent(u);
            const Vec3 d = sub3(p, c_u);
            const float d_ax = dot3(d, t_u);
            const Vec3 r_perp = sub3(d, scale3(t_u, d_ax));
            const float r = len3(r_perp);
            const Vec3 r_hat = (r > 1e-6f) ? scale3(r_perp, 1.0f / r) : Vec3{1.0f, 0.0f, 0.0f};
            const bool is_outer_shell =
                (is_double_wall && has_normals && r > 1e-5f && dot3(load3(vagina_mesh.normals, i), r_hat) > 0.15f);

            // Smooth longitudinal zone envelopes:
            //   - Proximal 2/3 vaginal tenting / ballooning (`u >= 0.35`): radial expansion
            //   - Distal 1/3 orgasmic platform (`u in [0.06..0.36]`): mural swelling & lumen constriction
            const float w_prox = smoothstep01(0.32f, 0.68f, u);
            const float w_dist = smoothstep01(0.03f, 0.13f, u) * (1.0f - smoothstep01(0.28f, 0.42f, u));
            const float w_len = u * u * (3.0f - 2.0f * u);

            // Posterior fornix expands slightly more generously than anterior wall.
            const float post_bias = 0.94f + 0.12f * clamp01(-r_hat.z);
            const float dr_prox = r * prox_gain * w_prox * post_bias;

            float dr_dist = 0.0f;
            if (is_double_wall && is_outer_shell) {
              // Outer muscularis wall expands mildly outward so total mural thickness grows by dist_swell_m.
              const float inner_inward = r * dist_constr * 0.72f;
              const float outer_outward = std::max(0.0005f, dist_swell_m - inner_inward);
              dr_dist = outer_outward * w_dist;
            } else {
              // Inner lumen wall (or single-wall canal mesh) constricts gently inward without collapsing.
              const float max_inward = r * 0.45f;
              dr_dist = -std::min(max_inward, r * dist_constr * w_dist);
            }

            // Subtle transverse mucosal rugae turgor micro-relief along inner wall.
            const float w_rugae = smoothstep01(0.08f, 0.22f, u) * (1.0f - smoothstep01(0.60f, 0.80f, u));
            const float dr_rugae = (!is_outer_shell)
                ? (0.00028f * rugae_u * w_rugae * std::sin(u * 46.0f))
                : 0.0f;

            const float r_new = std::max(0.0025f, r + dr_prox + dr_dist + dr_rugae);
            const float axial_shift = (has_uterus ? total_axial_m : (canal_len_m * len_gain)) * w_len;

            p_new = add3(add3(c_u, scale3(t_u, d_ax + axial_shift)), scale3(r_hat, r_new));
            v_chord_new[i] = dot3(p_new, chord_dir);

            if (u >= 0.65f && u <= 0.95f && !is_outer_shell) {
              v_prox_rold[i] = r;
              v_prox_rnew[i] = r_new;
            }
            if (u >= 0.13f && u <= 0.28f) {
              if (is_outer_shell) {
                v_dist_outer_old[i] = r;
                v_dist_outer_new[i] = r_new;
              } else {
                v_dist_rold[i] = r;
                v_dist_rnew[i] = r_new;
              }
            }
          }

          if (is_finite3(p_new)) {
            if (len3(sub3(p_new, p)) > 1e-7f) v_mod_flag[i] = 1u;
            store3(vagina_mesh.positions, i, p_new);
          }
        }
      },
      256u);

  if (cfg.recompute_normals) {
    recompute_mesh_normals_parallel(vagina_mesh);
  }

  // 3. Deterministic reduction of pre- vs post-tenting geometric measurements & finiteness audit.
  float chord_old_min = std::numeric_limits<float>::max();
  float chord_old_max = std::numeric_limits<float>::lowest();
  float chord_new_min = std::numeric_limits<float>::max();
  float chord_new_max = std::numeric_limits<float>::lowest();
  double prox_old_sum = 0.0, prox_new_sum = 0.0;
  size_t prox_cnt = 0u;
  double dist_old_sum = 0.0, dist_new_sum = 0.0;
  size_t dist_cnt = 0u;
  double dist_out_old_sum = 0.0, dist_out_new_sum = 0.0;
  size_t dist_out_cnt = 0u;

  for (size_t i = 0u; i < nv; ++i) {
    if (!is_finite3(load3(vagina_mesh.positions, i))) {
      ++rep.non_finite_count;
      continue;
    }
    if (vagina_mesh.normals.size() == nv * 3u && !is_finite3(load3(vagina_mesh.normals, i))) {
      ++rep.non_finite_count;
    }
    if (v_in_canal[i] != 0u) {
      chord_old_min = std::min(chord_old_min, v_chord_old[i]);
      chord_old_max = std::max(chord_old_max, v_chord_old[i]);
      chord_new_min = std::min(chord_new_min, v_chord_new[i]);
      chord_new_max = std::max(chord_new_max, v_chord_new[i]);
    }
    if (v_mod_flag[i] != 0u) ++rep.vertices_modified;
    if (v_prox_rold[i] > 0.0f) {
      prox_old_sum += static_cast<double>(v_prox_rold[i]);
      prox_new_sum += static_cast<double>(v_prox_rnew[i]);
      ++prox_cnt;
    }
    if (v_dist_rold[i] > 0.0f) {
      dist_old_sum += static_cast<double>(v_dist_rold[i]);
      dist_new_sum += static_cast<double>(v_dist_rnew[i]);
      ++dist_cnt;
    }
    if (v_dist_outer_old[i] > 0.0f) {
      dist_out_old_sum += static_cast<double>(v_dist_outer_old[i]);
      dist_out_new_sum += static_cast<double>(v_dist_outer_new[i]);
      ++dist_out_cnt;
    }
  }

  rep.applied = true;
  const float init_chord_m = (chord_old_max > chord_old_min) ? (chord_old_max - chord_old_min) : canal_len_m;
  const float def_chord_m = (chord_new_max > chord_new_min) ? (chord_new_max - chord_new_min) : init_chord_m;
  rep.initial_length_mm = init_chord_m * 1000.0f;
  rep.deformed_length_mm = def_chord_m * 1000.0f;
  rep.measured_length_gain_01 = (rep.deformed_length_mm - rep.initial_length_mm) / std::max(1.0f, rep.initial_length_mm);

  if (prox_cnt > 0u && prox_old_sum > 1e-9) {
    rep.initial_proximal_radius_mm = static_cast<float>((prox_old_sum / static_cast<double>(prox_cnt)) * 1000.0);
    rep.deformed_proximal_radius_mm = static_cast<float>((prox_new_sum / static_cast<double>(prox_cnt)) * 1000.0);
    rep.measured_proximal_width_gain_01 = static_cast<float>((prox_new_sum - prox_old_sum) / prox_old_sum);
  }
  if (dist_cnt > 0u && dist_old_sum > 1e-9) {
    rep.initial_distal_lumen_radius_mm = static_cast<float>((dist_old_sum / static_cast<double>(dist_cnt)) * 1000.0);
    rep.deformed_distal_lumen_radius_mm = static_cast<float>((dist_new_sum / static_cast<double>(dist_cnt)) * 1000.0);
    rep.measured_distal_lumen_constriction_01 = static_cast<float>((dist_old_sum - dist_new_sum) / dist_old_sum);
    if (dist_out_cnt > 0u) {
      const float thick_old = static_cast<float>(
          (dist_out_old_sum / static_cast<double>(dist_out_cnt)) * 1000.0 - rep.initial_distal_lumen_radius_mm);
      const float thick_new = static_cast<float>(
          (dist_out_new_sum / static_cast<double>(dist_out_cnt)) * 1000.0 - rep.deformed_distal_lumen_radius_mm);
      rep.measured_distal_wall_swelling_mm = std::max(0.0f, thick_new - thick_old);
    } else {
      rep.measured_distal_wall_swelling_mm = std::max(0.0f, rep.initial_distal_lumen_radius_mm - rep.deformed_distal_lumen_radius_mm);
    }
  }
#else
  (void)vagina_mesh;
  (void)state;
  (void)cfg;
#endif
  return rep;
}

}  // namespace bs::physiology
